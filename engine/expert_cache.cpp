// W4 ExpertCache admission state machine: demand pinning, prediction-driven
// prefetch, protection + LRU victim selection and slot_map maintenance.
#include "expert_cache.hpp"

#include <algorithm>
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
            const uint64_t compute_fence = be_->computeMarker();
            if (compute_fence && !be_->eventWaitCopy(compute_fence)) {
                // Fail closed: if the copy stream cannot be ordered behind the
                // compute marker, drain on the host instead of overwriting a
                // slot the kernel may still be reading (W7-08).
                if (!be_->eventSync(compute_fence))
                    throw std::runtime_error(
                        "ExpertCache: eviction compute fence wait failed");
            }
            broker_.deactivate(vs.lease_gate);
            broker_.deactivate(vs.lease_up);
            broker_.deactivate(vs.lease_down);
            broker_.releaseSlot(vs.lease_gate, compute_fence);
            broker_.releaseSlot(vs.lease_up, compute_fence);
            broker_.releaseSlot(vs.lease_down, compute_fence);
            broker_.poll();
            if (compute_fence) {
                if (!be_->eventReady(compute_fence)) be_->eventSync(compute_fence);
                broker_.poll(); // reap the fence-ready leases so hint alloc succeeds
                be_->eventRelease(compute_fence);
            }
            vs.lease_gate = vs.lease_up = vs.lease_down = 0;
        }
    };

    // 1) Demand path: pin current experts; load synchronously if missing.
    for (uint16_t e : cur) {
        auto it = p->resident.find(e);
        if (it != p->resident.end()) {
            const int slot = it->second;
            ESlot & s = p->slots[static_cast<size_t>(slot)];
            if (s.state == ExpertSlotState::Loading) {
                for (uint64_t ev : s.events) {
                    be_->eventSync(ev);
                    be_->eventRelease(ev);
                }
                s.events.clear();
                broker_.poll();
            }
            if (broker_.vram()) {
                broker_.activate(s.lease_gate);
                broker_.activate(s.lease_up);
                broker_.activate(s.lease_down);
            }
            // Strict prefetch lifecycle hit: this resident generation was loaded
            // by the prefetch path (demand==false) and is now consumed by demand.
            // Count once, then flip provenance so later demand admissions of the
            // same resident expert are plain demand_hits only.  This covers a
            // prefetch load that is still Loading and drained just above.
            if (!s.demand) {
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
    for (uint16_t e : pred) {
        if (cur_set.count(e)) continue;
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
