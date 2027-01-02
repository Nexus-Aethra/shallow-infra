// Cross-request ExpertCache checkpoints (residency metadata + Mode A state).
//
// The checkpoint stores which experts occupy which slots and the Mode A EMA /
// admission state at a prefix boundary.  Expert weight bytes are NOT copied:
// restore resets the residency state and reloads the recorded resident
// experts synchronously from the registered host source (GGUF mmap).  The
// restored slot map / EMA / LRU metadata make the subsequent prefill chunk
// trajectory identical to an uninterrupted full prefill.
#include "expert/expert_cache.hpp"

#include <algorithm>
#include <stdexcept>

namespace si {

bool ExpertCache::captureCheckpoint(ExpertCacheCheckpoint & out) {
    out = ExpertCacheCheckpoint{};
    out.step = step_;
    out.forward_boundaries = forward_boundaries_;
    out.prefill_mode = prefill_mode_ ? 1 : 0;
    out.phase_explicit = phase_explicit_ ? 1 : 0;
    out.global_poll_done = global_poll_done_this_forward_ ? 1 : 0;
    out.layers.reserve(pools_.size());
    for (auto & kv : pools_) {
        LayerPool & p = *kv.second;
        ExpertLayerCheckpoint lc;
        lc.layer = p.layer;
        lc.slots.reserve(p.slots.size());
        for (const ESlot & s : p.slots) {
            // A mid-flight load has no stable Ready/Free residency; skip this
            // position (the caller treats capture as optional).
            if (s.state == ExpertSlotState::Loading || s.demand_async)
                return false;
            ExpertSlotSnapshot ss;
            ss.expert = s.expert;
            ss.state = static_cast<uint8_t>(s.state);
            ss.pins = s.pins;
            ss.generation = s.generation;
            ss.last_used_step = s.last_used_step;
            ss.demand = s.demand ? 1 : 0;
            lc.slots.push_back(ss);
        }
        const ModeAState & m = p.ma;
        lc.ma_initialized = m.initialized;
        lc.ema_seeded = m.ema_seeded;
        lc.alpha = m.alpha;
        lc.beta = m.beta;
        lc.loads_per_layer = m.loads_per_layer;
        lc.d2h_every = m.d2h_every;
        lc.prob_tick = m.prob_tick;
        lc.next_ring_seq = m.next_ring_seq;
        lc.steps = m.steps;
        lc.h2d_loads = m.h2d_loads;
        lc.evictions = m.evictions;
        lc.d2h_skips = m.d2h_skips;
        lc.ema = m.ema;
        out.layers.push_back(std::move(lc));
    }
    std::sort(out.layers.begin(), out.layers.end(),
              [](const ExpertLayerCheckpoint & a, const ExpertLayerCheckpoint & b) {
                  return a.layer < b.layer;
              });
    return true;
}

bool ExpertCache::restoreCheckpoint(const ExpertCacheCheckpoint & in) {
    if (in.layers.size() != pools_.size()) return false;
    for (const ExpertLayerCheckpoint & lc : in.layers) {
        LayerPool * p = pool(lc.layer);
        if (!p || lc.slots.size() != p->slots.size()) return false;
    }
    if (be_) {
        (void)be_->computeSync();
        if (!be_->copySync()) return false;
    }

    // Cold fallback: reset every slot/lease and reload all resident experts.
    auto cold_restore = [&]() -> bool {
        resetForNewGeneration();
        step_ = in.step;
        forward_boundaries_ = in.forward_boundaries;
        prefill_mode_ = in.prefill_mode != 0;
        phase_explicit_ = in.phase_explicit != 0;
        global_poll_done_this_forward_ = in.global_poll_done != 0;
        std::vector<std::pair<LayerPool *, int>> pending;
        for (const ExpertLayerCheckpoint & lc : in.layers) {
            LayerPool * p = pool(lc.layer);
            if (!p) return false;
            for (size_t i = 0; i < lc.slots.size(); ++i) {
                const ExpertSlotSnapshot & ss = lc.slots[i];
                ESlot & s = p->slots[i];
                const uint8_t st = ss.state;
                const bool ready_like =
                    st == static_cast<uint8_t>(ExpertSlotState::Ready) ||
                    st == static_cast<uint8_t>(ExpertSlotState::InUse) ||
                    st == static_cast<uint8_t>(ExpertSlotState::Loading);
                if (ss.expert >= 0 && ready_like) {
                    s.expert = ss.expert;
                    s.generation = ss.generation;
                    s.last_used_step = ss.last_used_step;
                    s.pins = ss.pins;
                    s.demand = ss.demand != 0;
                    s.state = ExpertSlotState::Ready;
                    LayerExpertPlan plan;
                    issueExpertLoad(*p, ss.expert, static_cast<int>(i), false, plan);
                    pending.push_back({p, static_cast<int>(i)});
                } else {
                    s = ESlot{};
                }
            }
        }
        if (!pending.empty() && be_) {
            if (!be_->copySync()) return false;
            for (const auto & it : pending) {
                ESlot & s = it.first->slots[static_cast<size_t>(it.second)];
                completeSlotLeases(s);
                for (uint64_t ev : s.events) {
                    (void)be_->eventSync(ev);
                    be_->eventRelease(ev);
                }
                s.events.clear();
            }
        }
        for (const ExpertLayerCheckpoint & lc : in.layers) {
            LayerPool * p = pool(lc.layer);
            if (!p) return false;
            for (size_t i = 0; i < lc.slots.size(); ++i) {
                const ExpertSlotSnapshot & ss = lc.slots[i];
                ESlot & s = p->slots[i];
                if (s.expert >= 0 && s.expert == ss.expert &&
                    (ss.state == static_cast<uint8_t>(ExpertSlotState::Ready) ||
                     ss.state == static_cast<uint8_t>(ExpertSlotState::InUse) ||
                     ss.state == static_cast<uint8_t>(ExpertSlotState::Loading))) {
                    s.state = ss.state == static_cast<uint8_t>(ExpertSlotState::InUse)
                                  ? ExpertSlotState::InUse
                                  : ExpertSlotState::Ready;
                    s.pins = ss.pins;
                    s.demand = ss.demand != 0;
                    s.demand_async = false;
                    s.demand_activated = false;
                    s.compute_wait_armed = false;
                    s.generation = ss.generation;
                    s.last_used_step = ss.last_used_step;
                }
            }
            p->pending_prom.clear();
            p->resident.clear();
            std::fill(p->map_host.begin(), p->map_host.end(), -1);
            for (size_t i = 0; i < p->slots.size(); ++i) {
                ESlot & s = p->slots[i];
                if (s.expert >= 0 && s.state != ExpertSlotState::Free) {
                    p->resident[s.expert] = static_cast<int>(i);
                    if (s.state == ExpertSlotState::Ready &&
                        s.expert < static_cast<int>(p->map_host.size()))
                        p->map_host[static_cast<size_t>(s.expert)] =
                            static_cast<int32_t>(i);
                }
            }
            ModeAState & m = p->ma;
            m.initialized = m.initialized || lc.ma_initialized;
            m.ema_seeded = lc.ema_seeded;
            m.alpha = lc.alpha;
            m.beta = lc.beta;
            m.loads_per_layer = lc.loads_per_layer;
            m.d2h_every = lc.d2h_every;
            m.prob_tick = lc.prob_tick;
            m.next_ring_seq = std::max<uint64_t>(1, lc.next_ring_seq);
            m.steps = lc.steps;
            m.h2d_loads = lc.h2d_loads;
            m.evictions = lc.evictions;
            m.d2h_skips = lc.d2h_skips;
            m.ema = lc.ema;
            if (m.ema.size() != static_cast<size_t>(cfg_.num_experts))
                m.ema.assign(static_cast<size_t>(cfg_.num_experts), 0.0f);
            m.res_flag.assign(static_cast<size_t>(cfg_.num_experts), 0);
            m.plan_sink = LayerExpertPlan{};
            for (int r = 0; r < ModeAState::kRingSlots; ++r) {
                m.ring_ev[r] = 0;
                m.ring_seq[r] = 0;
            }
        }
        broker_.poll();
        return true;
    };

    // Fast path: keep slots whose resident expert already matches the
    // checkpoint and only reload changed slots (slot leases are retained for
    // the slot lifetime in Mode A, so no reset/free-slot churn is needed).
    for (const auto & kv : pools_) {
        const LayerPool & p = *kv.second;
        for (const ESlot & s : p.slots)
            if (s.demand_async) return cold_restore();
    }

    // Settle any outstanding copy events/lease transitions from the previous
    // request while event handles are still live.
    for (auto & kv : pools_)
        for (ESlot & s : kv.second->slots)
            if (!s.events.empty()) completeSlotLeases(s);
    broker_.poll();
    for (auto & kv : pools_) {
        for (ESlot & s : kv.second->slots) {
            for (uint64_t ev : s.events) {
                (void)be_->eventSync(ev);
                be_->eventRelease(ev);
            }
            s.events.clear();
            // A Mode A prefetch admission from the final decode token may
            // still be Loading with its H2D event drained above; its bytes are
            // complete, so it is reusable as Ready.
            if (s.state == ExpertSlotState::Loading && !s.demand_async)
                s.state = ExpertSlotState::Ready;
            if (broker_.vram()) {
                auto deact = [&](uint64_t id) {
                    if (id && broker_.residency(id) == mem::ResidencyState::Active)
                        broker_.deactivate(id);
                };
                deact(s.lease_gate);
                deact(s.lease_up);
                deact(s.lease_down);
            }
        }
    }

    step_ = in.step;
    forward_boundaries_ = in.forward_boundaries;
    prefill_mode_ = in.prefill_mode != 0;
    phase_explicit_ = in.phase_explicit != 0;
    global_poll_done_this_forward_ = in.global_poll_done != 0;
    last_observed_layer_ = -1;
    saw_higher_layer_ = false;

    auto wants_weights = [](const ExpertSlotSnapshot & ss) {
        if (ss.expert < 0) return false;
        return ss.state == static_cast<uint8_t>(ExpertSlotState::Ready) ||
               ss.state == static_cast<uint8_t>(ExpertSlotState::InUse) ||
               ss.state == static_cast<uint8_t>(ExpertSlotState::Loading);
    };

    std::vector<std::pair<LayerPool *, int>> pending;
    for (const ExpertLayerCheckpoint & lc : in.layers) {
        LayerPool * p = pool(lc.layer);
        if (!p) return cold_restore();
        for (size_t i = 0; i < lc.slots.size(); ++i) {
            const ExpertSlotSnapshot & ss = lc.slots[i];
            if (!wants_weights(ss)) continue;
            ESlot & s = p->slots[i];
            bool reuse = (s.expert == ss.expert &&
                          s.state != ExpertSlotState::Free);
            if (reuse && broker_.vram()) {
                auto ready_lease = [&](uint64_t id) {
                    return id != 0 &&
                           broker_.residency(id) == mem::ResidencyState::Ready;
                };
                reuse = ready_lease(s.lease_gate) && ready_lease(s.lease_up) &&
                        ready_lease(s.lease_down);
            }
            if (reuse) continue;
            LayerExpertPlan plan;
            issueExpertLoad(*p, ss.expert, static_cast<int>(i), false, plan);
            pending.push_back({p, static_cast<int>(i)});
        }
    }
    if (!pending.empty() && be_) {
        if (!be_->copySync()) return cold_restore();
        for (const auto & it : pending) {
            ESlot & s = it.first->slots[static_cast<size_t>(it.second)];
            completeSlotLeases(s);
            for (uint64_t ev : s.events) {
                (void)be_->eventSync(ev);
                be_->eventRelease(ev);
            }
            s.events.clear();
        }
    }

    for (const ExpertLayerCheckpoint & lc : in.layers) {
        LayerPool * p = pool(lc.layer);
        if (!p) return false;
        // Reset per-layer transient upload rings/events (same as a fresh
        // generation, without touching slot leases or resident bytes).
        p->pending_prom.clear();
        for (int b = 0; b < 2; ++b) {
            if (p->map_event[b]) {
                (void)be_->eventSync(p->map_event[b]);
                be_->eventRelease(p->map_event[b]);
                p->map_event[b] = 0;
            }
            p->map_uploaded_valid[b] = false;
            p->map_uploaded[b].clear();
        }
        p->map_active = 0;
        if (p->map_stage_ev) {
            (void)be_->eventSync(p->map_stage_ev);
            be_->eventRelease(p->map_stage_ev);
            p->map_stage_ev = 0;
        }
        for (int r = 0; r < LayerPool::kSmRingN; ++r) {
            if (p->sm_ring_ev[r]) {
                (void)be_->eventSync(p->sm_ring_ev[r]);
                be_->eventRelease(p->sm_ring_ev[r]);
                p->sm_ring_ev[r] = 0;
            }
        }
        p->sm_cur_idx = -1;
        p->sm_ring_idx = 0;
        p->sm_ring_valid = false;
        p->sm_ring_last.clear();
        if (p->assign_event) {
            (void)be_->eventSync(p->assign_event);
            be_->eventRelease(p->assign_event);
            p->assign_event = 0;
        }

        std::fill(p->map_host.begin(), p->map_host.end(), -1);
        p->resident.clear();
        for (size_t i = 0; i < lc.slots.size(); ++i) {
            const ExpertSlotSnapshot & ss = lc.slots[i];
            ESlot & s = p->slots[i];
            const uint64_t lg = s.lease_gate, lu = s.lease_up, ld = s.lease_down;
            s = ESlot{};
            s.lease_gate = lg;
            s.lease_up = lu;
            s.lease_down = ld;
            if (!wants_weights(ss)) continue;
            s.expert = ss.expert;
            s.state = ss.state == static_cast<uint8_t>(ExpertSlotState::InUse)
                          ? ExpertSlotState::InUse
                          : ExpertSlotState::Ready;
            s.pins = ss.pins;
            s.demand = ss.demand != 0;
            s.generation = ss.generation;
            s.last_used_step = ss.last_used_step;
            p->resident[s.expert] = static_cast<int>(i);
            if (s.state == ExpertSlotState::Ready &&
                s.expert < static_cast<int>(p->map_host.size()))
                p->map_host[static_cast<size_t>(s.expert)] = static_cast<int32_t>(i);
        }

        ModeAState & m = p->ma;
        for (int r = 0; r < ModeAState::kRingSlots; ++r) {
            if (m.ring_ev[r]) {
                (void)be_->eventSync(m.ring_ev[r]);
                be_->eventRelease(m.ring_ev[r]);
                m.ring_ev[r] = 0;
            }
            m.ring_seq[r] = 0;
        }
        m.initialized = m.initialized || lc.ma_initialized;
        m.ema_seeded = lc.ema_seeded;
        m.alpha = lc.alpha;
        m.beta = lc.beta;
        m.loads_per_layer = lc.loads_per_layer;
        m.d2h_every = lc.d2h_every;
        m.prob_tick = lc.prob_tick;
        m.next_ring_seq = std::max<uint64_t>(1, lc.next_ring_seq);
        m.steps = lc.steps;
        m.h2d_loads = lc.h2d_loads;
        m.evictions = lc.evictions;
        m.d2h_skips = lc.d2h_skips;
        m.ema = lc.ema;
        if (m.ema.size() != static_cast<size_t>(cfg_.num_experts))
            m.ema.assign(static_cast<size_t>(cfg_.num_experts), 0.0f);
        m.res_flag.assign(static_cast<size_t>(cfg_.num_experts), 0);
        m.plan_sink = LayerExpertPlan{};
    }
    broker_.poll();
    return true;
}
} // namespace si
