// W4 ExpertCache admission state machine: demand pinning, prediction-driven
// prefetch, protection + LRU victim selection and slot_map maintenance.
#include "expert_cache.hpp"

#include <algorithm>
#include <chrono>
#include <set>
#include <stdexcept>
#include <tuple>

namespace si {

std::vector<uint16_t> ExpertCache::dedup(const std::vector<uint16_t> & in) {
    std::vector<uint16_t> out;
    std::set<uint16_t> seen;
    out.reserve(in.size());
    for (uint16_t e : in)
        if (seen.insert(e).second) out.push_back(e);
    return out;
}

int ExpertCache::findFreeSlot(const LayerPool & p) const {
    for (int i = 0; i < cfg_.slots_per_layer; ++i)
        if (p.slots[static_cast<size_t>(i)].state == ExpertSlotState::Free &&
            p.slots[static_cast<size_t>(i)].expert < 0)
            return i;
    return -1;
}

int ExpertCache::countFreeSlots(const LayerPool & p) const {
    int n = 0;
    for (const ESlot & s : p.slots)
        if (s.state == ExpertSlotState::Free && s.expert < 0) ++n;
    return n;
}

// W9-09 forward-boundary detection.  poll(il) and planLayer(il) are both called
// once per MoE layer in ascending id order, with poll immediately before plan
// for the same layer.  A wrap edge is observed when the first (minimum) MoE
// layer is seen again after a higher layer was seen; feeding both call sites
// through one observer makes the edge idempotent for the poll+plan pair.
void ExpertCache::observeLayerCall(int layer) {
    if (layer == first_layer_id_) {
        if (saw_higher_layer_) {
            onForwardWrap();
            saw_higher_layer_ = false;
        }
    } else if (layer > first_layer_id_) {
        saw_higher_layer_ = true;
    }
    last_observed_layer_ = layer;
}

void ExpertCache::onForwardWrap() {
    ++forward_boundaries_;
    // W9-02: the global broker sweep may run once for the new forward.
    global_poll_done_this_forward_ = false;
    if (!phase_explicit_ && cfg_.prefill_steps > 0) {
        // forward index of the new forward equals forward_boundaries_ (the
        // first forward has index 0 and is prefill when prefill_steps > 0).
        prefill_mode_ =
            forward_boundaries_ < static_cast<uint64_t>(cfg_.prefill_steps);
    }
}

void ExpertCache::setPrefillMode(bool is_prefill) {
    phase_explicit_ = true;
    prefill_mode_ = is_prefill;
}

void ExpertCache::noteForwardBoundary(bool is_prefill) {
    ++forward_boundaries_;
    global_poll_done_this_forward_ = false;
    phase_explicit_ = true;
    prefill_mode_ = is_prefill;
}

int ExpertCache::chooseVictim(LayerPool & p, const std::vector<uint16_t> & current,
                              const std::vector<uint16_t> & predicted, bool demand) {
    std::set<uint16_t> cur_set(current.begin(), current.end());
    std::set<uint16_t> pred_set(predicted.begin(), predicted.end());

    std::vector<VictimCandidate> candidates;
    for (int i = 0; i < cfg_.slots_per_layer; ++i) {
        const ESlot & s = p.slots[static_cast<size_t>(i)];
        if (s.state != ExpertSlotState::Ready || s.pins != 0 || s.expert < 0) continue;
        const uint16_t e = static_cast<uint16_t>(s.expert);
        if (cur_set.count(e)) continue; // current working set is never evicted
        const bool is_pred = pred_set.count(e) != 0;
        if (is_pred && !demand) continue; // prefetch protects predicted set
        if (is_pred && demand && !cfg_.allow_evict_next_predicted) continue;
        candidates.push_back({i, s.expert, s.last_used_step, is_pred, false});
    }
    if (candidates.empty()) return -1;

    if (victim_policy_) {
        const int chosen = victim_policy_(candidates, demand, current, predicted);
        if (chosen < 0) return -1;
        for (const auto & c : candidates)
            if (c.slot == chosen) return chosen;
        return -1;
    }

    // Default: protected (predicted) victims last, then LRU, then slot index.
    int best = -1;
    std::tuple<int, uint64_t, int> best_key;
    for (const VictimCandidate & c : candidates) {
        const auto key = std::make_tuple(c.predicted ? 1 : 0, c.last_used_step, c.slot);
        if (best < 0 || key < best_key) {
            best = c.slot;
            best_key = key;
        }
    }
    return best;
}

LayerExpertPlan ExpertCache::planLayer(int layer, const std::vector<uint16_t> & current_in,
                                       const std::vector<uint16_t> * predicted_in) {
    LayerPool * p = pool(layer);
    if (!p) throw std::invalid_argument("ExpertCache: unknown layer " + std::to_string(layer));

    observeLayerCall(layer);
    if (prefill_mode_) ++prefill_plans_;
    else ++decode_plans_;

    ++step_;
    const uint64_t step = step_;
    const std::vector<uint16_t> cur = dedup(current_in);
    const std::vector<uint16_t> pred = predicted_in ? dedup(*predicted_in)
                                                    : std::vector<uint16_t>{};
    const std::set<uint16_t> cur_set(cur.begin(), cur.end());
    const std::set<uint16_t> pred_set(pred.begin(), pred.end());

    LayerExpertPlan plan;
    plan.layer = layer;
    plan.current = cur;
    plan.predicted = pred;

    auto evictSlot = [&](int slot, bool /*demand*/) {
        ESlot & vs = p->slots[static_cast<size_t>(slot)];
        if (vs.expert < 0) return;
        const int evict_e = vs.expert;
        p->resident.erase(evict_e);
        ++p->stats.evictions;
        ++plan.evictions;
        plan.evicted_experts.push_back(evict_e);
        if (pred_set.count(static_cast<uint16_t>(evict_e))) {
            ++p->stats.evicted_next;
            ++plan.evicted_next;
        }
        // Drop any stale completion events from the evicted generation.
        for (uint64_t ev : vs.events) be_->eventRelease(ev);
        vs.events.clear();
        // VRAM mode: the host expert tier is canonical, so an evicted GPU
        // slot is dropped (no writeback).  Cross-stream fence: the compute
        // stream may still be running the MoE kernels that read these weights.
        // Record a compute marker and make the copy stream wait for it before
        // the replacement H2D overwrites the slot; fence-gate the lease
        // releases with the same marker.  The slot is re-acquired immediately
        // by the load issued below, so drain the marker at this planning
        // boundary before re-acquiring (demand loads already host-drain their
        // H2D; this is one boundary wait per eviction, not a per-token sync).
        if (broker_.vram()) {
            // D async/v1 milestone timing for the ASYNC-002 eviction drain.
            // Stage 3 replaces the host sync/poll tail with an EVICTING
            // generation ring + copy-stream wait; until then every VRAM
            // eviction is counted here so the gate sees the true cost.
            const auto evict_t0 = std::chrono::steady_clock::now();
            uint64_t ev_syncs = 0, ev_polls = 0;
            const uint64_t compute_fence = be_->computeMarker();
            if (compute_fence && !be_->eventWaitCopy(compute_fence)) {
                // Fail closed: if the copy stream cannot be ordered behind the
                // compute marker, drain on the host instead of overwriting a
                // slot the kernel may still be reading (W7-08).
                if (!be_->eventSync(compute_fence))
                    throw std::runtime_error(
                        "ExpertCache: eviction compute fence wait failed");
                ++ev_syncs;
            }
            broker_.deactivate(vs.lease_gate);
            broker_.deactivate(vs.lease_up);
            broker_.deactivate(vs.lease_down);
            broker_.releaseSlot(vs.lease_gate, compute_fence);
            broker_.releaseSlot(vs.lease_up, compute_fence);
            broker_.releaseSlot(vs.lease_down, compute_fence);
            broker_.poll();
            ++ev_polls;
            if (compute_fence) {
                if (!be_->eventReady(compute_fence)) {
                    be_->eventSync(compute_fence);
                    ++ev_syncs;
                }
                broker_.poll(); // reap the fence-ready leases so hint alloc succeeds
                ++ev_polls;
                be_->eventRelease(compute_fence);
            }
            if (ev_syncs > 0) ++p->stats.evict_host_drained;
            p->stats.evict_host_drain_syncs += ev_syncs;
            p->stats.evict_host_drain_polls += ev_polls;
            p->stats.evict_host_drain_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - evict_t0).count());
            vs.lease_gate = vs.lease_up = vs.lease_down = 0;
        }
    };

    // 1) Demand path: pin current experts; load synchronously if missing.
    for (uint16_t e : cur) {
        auto it = p->resident.find(e);
        if (it != p->resident.end()) {
            const int slot = it->second;
            ESlot & s = p->slots[static_cast<size_t>(slot)];
            // Strict prefetch lifecycle hit: this resident generation was loaded
            // by the prefetch path (demand==false) and is now consumed by demand.
            // Count once, then flip provenance so later demand admissions of the
            // same resident expert are plain demand_hits only.
            const bool was_prefetch_origin = !s.demand;
            if (s.state == ExpertSlotState::Loading && cfg_.async_demand_loads) {
                // W9-B/A2: do not host-drain a loading resident (prefetch copy
                // or an earlier async demand).  Arm the step-owned async-demand
                // lifecycle; waitForCompute() at the end of this planLayer
                // enqueues the compute-stream wait and endStep()/
                // drainDemandLoads() finalizes after the compute fence.
                s.pins = 1;
                s.demand = true;
                s.demand_async = true;
                s.compute_wait_armed = false;
                s.last_used_step = step;
                if (was_prefetch_origin) {
                    ++p->stats.prefetch_hits;
                    ++plan.prefetch_hits;
                }
                ++p->stats.demand_hits;
                ++plan.demand_hits;
                plan.current_slots.push_back(slot);
                continue;
            }
            if (s.state == ExpertSlotState::Loading) {
                // Legacy pin-drain (ASYNC-001b); the async mode branch above
                // skips this host block entirely.  D async/v1 timing.
                const bool steady = inSteadyState();
                const auto drain_t0 = std::chrono::steady_clock::now();
                for (uint64_t ev : s.events) {
                    be_->eventSync(ev);
                    ++p->stats.demand_pin_drain_syncs;
                    be_->eventRelease(ev);
                }
                s.events.clear();
                broker_.poll();
                const uint64_t drain_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - drain_t0).count());
                p->stats.demand_pin_drain_wait_ns += drain_ns;
                recordDemandWait(p->stats, drain_ns, steady);
            }
            if (broker_.vram()) {
                broker_.activate(s.lease_gate);
                broker_.activate(s.lease_up);
                broker_.activate(s.lease_down);
            }
            // This covers a prefetch load that is still Loading and drained above.
            if (was_prefetch_origin) {
                ++p->stats.prefetch_hits;
                ++plan.prefetch_hits;
            }
            s.state = ExpertSlotState::InUse;
            s.pins = 1;
            s.demand = true;
            s.last_used_step = step;
            ++p->stats.demand_hits;
            ++plan.demand_hits;
            plan.current_slots.push_back(slot);
            continue;
        }

        int slot = findFreeSlot(*p);
        if (slot < 0) slot = chooseVictim(*p, cur, pred, /*demand=*/true);
        if (slot < 0) {
            // No evictable slot: W1 contract treats -1 as "skip this k".
            ++p->stats.skipped;
            ++plan.skipped;
            plan.current_slots.push_back(-1);
            continue;
        }
        evictSlot(slot, true);

        ESlot & s = p->slots[static_cast<size_t>(slot)];
        s.expert = e;
        s.generation++;
        s.last_used_step = step;
        s.pins = 0;
        p->resident[e] = slot;
        ++p->stats.demand_loads;
        ++plan.demand_loads;
        issueExpertLoad(*p, e, slot, /*demand=*/true, plan);
        plan.current_slots.push_back(slot);
    }

    // 2) Prefetch path: predicted experts outside the current working set.
    // Demand admission has priority under slot pressure; prefetch may use free
    // slots or evict only victims allowed by the prediction protection policy.
    //
    // W9 admission gates (all best-effort; they only suppress speculative
    // copies and never affect demand correctness):
    //   a. prefill phase cap/skip  (W9-09: keep prefill H2D out of the way);
    //   b. per-plan decode cap     (bound speculative loads per layer plan);
    //   c. free-slot watermark     (reserve slots for imminent demand loads).
    // A candidate rejected by a gate is counted as prefetch_throttled (a new
    // funnel term), never as prefetch_dropped (which means no evictable slot).
    const bool phase_prefill = prefill_mode_;
    const int phase_cap = phase_prefill ? cfg_.prefill_max_prefetch_per_plan
                                        : cfg_.decode_max_prefetch_per_plan;
    auto countThrottle = [&](const char * reason) {
        ++plan.prefetch_throttled;
        ++p->stats.prefetch_throttled;
        if (reason[0] == 'p') ++p->stats.throttled_prefill;
        else if (reason[0] == 'c') ++p->stats.throttled_cap;
        else ++p->stats.throttled_watermark;
    };
    for (uint16_t e : pred) {
        if (cur_set.count(e)) continue;
        // Funnel denominator: every deduped predicted non-current candidate.
        ++plan.prefetch_candidates;
        ++p->stats.prefetch_candidates;
        auto it = p->resident.find(e);
        if (it != p->resident.end()) {
            ESlot & s = p->slots[static_cast<size_t>(it->second)];
            s.last_used_step = step;
            // Planning-time prediction hit (residency overlap): the predicted
            // non-current expert is already resident, so no prefetch H2D is
            // needed.  This is deliberately NOT prefetch_hits (which counts a
            // prefetch-loaded generation later consumed by demand).
            ++p->stats.prediction_hits;
            ++plan.prediction_hits;
            continue;
        }

        // (a) Phase cap/skip.  -1 skips all speculative prefetch in this phase;
        // N>0 limits issued loads per plan (candidates are rank-ordered by the
        // predictor, so the highest-probability ones are admitted first).
        if (phase_cap < 0) {
            countThrottle(phase_prefill ? "prefill" : "cap");
            continue;
        }
        if (phase_cap > 0 &&
            static_cast<int>(plan.prefetch_loads) >= phase_cap) {
            countThrottle(phase_prefill ? "prefill" : "cap");
            continue;
        }
        // (c) Free-slot watermark: preserve headroom for demand admissions.
        if (cfg_.prefetch_min_free_slots > 0 &&
            countFreeSlots(*p) <= cfg_.prefetch_min_free_slots) {
            countThrottle("watermark");
            continue;
        }

        int slot = findFreeSlot(*p);
        if (slot < 0) slot = chooseVictim(*p, cur, pred, /*demand=*/false);
        if (slot < 0) {
            ++p->stats.prefetch_dropped;
            ++plan.prefetch_dropped;
            continue;
        }
        evictSlot(slot, false);

        ESlot & s = p->slots[static_cast<size_t>(slot)];
        s.expert = e;
        s.generation++;
        s.last_used_step = step;
        s.pins = 0;
        p->resident[e] = slot;
        // The only counter for real prefetch H2D submissions; issueExpertLoad
        // sets s.demand=false as the prefetch-origin provenance.
        ++p->stats.prefetch_loads;
        ++plan.prefetch_loads;
        issueExpertLoad(*p, e, slot, /*demand=*/false, plan);
    }

    // 3) Rebuild the host slot_map (device flush is an explicit boundary op
    //    so multiple layers can be uploaded back-to-back on the copy stream).
    std::fill(p->map_host.begin(), p->map_host.end(), -1);
    for (const auto & kv : p->resident)
        p->map_host[static_cast<size_t>(kv.first)] = kv.second;

    // 4) Cross-stream ordering for reloads: arm the compute stream wait for
    //    every still-loading (prefetch) expert H2D.  Demand loads were already
    //    host-drained in issueExpertLoad().  W5 must additionally call
    //    waitForCompute(layer) at the MoE launch boundary if it polled slots
    //    to Ready between planLayer and launch (the method is idempotent).
    waitForCompute(layer);

    return plan;
}

} // namespace si
