// W4 ExpertCache module: expert load, completion, poll, async-demand drain and endStep
// Split from expert_slot_pool.cpp (C2 pure file split; no behavior change).
#include "expert/expert_cache.hpp"

#include "model/quant.hpp"
#include "session/vram_pool_names.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace si {

// ---------------------------------------------------------------------------
// Uploads / completion
// ---------------------------------------------------------------------------
void ExpertCache::issueExpertLoad(LayerPool & p, int expert, int slot, bool demand,
                                  LayerExpertPlan & plan) {
    if (!p.host.valid())
        throw std::runtime_error("ExpertCache: missing host source for layer " +
                                 std::to_string(p.layer));
    ESlot & s = p.slots[static_cast<size_t>(slot)];
    // Destination slot stride is layer-specific because GGUF quant types can
    // change by layer.  The pool is provisioned for the worst-case type, so
    // these strides always fit its slot capacity.
    const size_t strides[3] = {p.host.gate_stride, p.host.up_stride, p.host.down_stride};
    const uint8_t * bases[3] = {p.host.gate, p.host.up, p.host.down};
    const size_t src_strides[3] = {p.host.gate_stride, p.host.up_stride, p.host.down_stride};
    void * devs[3] = {p.gate_dev, p.up_dev, p.down_dev};
    const std::string pool_names[3] = {
        vram_pool::expertGate(p.layer),
        vram_pool::expertUp(p.layer),
        vram_pool::expertDown(p.layer)};
    uint64_t * lease_ids[3] = {&s.lease_gate, &s.lease_up, &s.lease_down};

    // VRAM mode: acquire the three matrix slot leases on first use (stable
    // cache slot == manager slot index).  Stage-3 deferred eviction retains
    // them for the slot lifetime and only refreshes tags on reload; the
    // per-admission content generation lives in ESlot::generation.
    if (broker_.vram()) {
        for (int m = 0; m < 3; ++m) {
            if (*lease_ids[m] == 0) {
                uint64_t id = 0;
                void * ptr = broker_.acquireSlot(pool_names[m], mem::Owner::ExpertCache, 0,
                                                 slot, &id,
                                                 static_cast<uint32_t>(p.layer), -1, expert);
                if (!ptr) throw std::runtime_error("ExpertCache: expert slot lease failed");
                *lease_ids[m] = id;
                if (ptr != static_cast<uint8_t *>(devs[m]) +
                             static_cast<size_t>(slot) * strides[m])
                    throw std::runtime_error("ExpertCache: lease pointer offset mismatch");
            }
            // Stage 3: leases are retained across evict/reload; refresh the tag.
            broker_.tag(*lease_ids[m], static_cast<uint32_t>(p.layer), -1, expert);
        }
    }

    s.events.clear();
    // One expert = gate/up/down tensors (3 independent H2D transfers).  Issue
    // them as a concurrent batch so the driver-blocking pageable staging copies
    // overlap on the backend's copy-worker streams instead of serializing
    // 3 x ~150us on the forward thread.  Events keep the exact single-copy
    // contract: recorded on a copy stream before this function returns.
    void * batch_dst[3] = {nullptr, nullptr, nullptr};
    const void * batch_src[3] = {nullptr, nullptr, nullptr};
    size_t batch_bytes[3] = {0, 0, 0};
    for (int m = 0; m < 3; ++m) {
        batch_bytes[m] = strides[m];
        batch_src[m] = bases[m] + static_cast<size_t>(expert) * src_strides[m];
        batch_dst[m] = static_cast<uint8_t *>(devs[m]) +
                       static_cast<size_t>(slot) * strides[m];
        if (std::getenv("SI_W5_EXPERT_DEBUG")) {
            std::fprintf(stderr,
                         "[w4-load] L%d e%d slot%d m%d demand=%d type=%d src=%p base=%p stride=%zu src_stride=%zu bytes=%zu dst=%p\n",
                         p.layer, expert, slot, m, demand ? 1 : 0,
                         m == 0 ? p.host.gate_type : (m == 1 ? p.host.up_type : p.host.down_type),
                         static_cast<const void *>(batch_src[m]),
                         static_cast<const void *>(bases[m]), batch_bytes[m],
                         src_strides[m], batch_bytes[m], batch_dst[m]);
        }
    }
    uint64_t batch_ev[3] = {0, 0, 0};
    // Fast path for page-locked host expert arrays: enqueue the three matrix
    // DMAs directly on the copy stream from the calling thread.  This skips the
    // worker-pool submission barrier (~100us/load) while preserving the copy
    // stream FIFO ordering contract with eviction compute-marker fences.
    static const bool direct_enabled = [] {
        const char * e = std::getenv("SI_W5_EXPERT_DIRECT_H2D");
        return !(e && e[0] == '0');
    }();
    const bool direct_pinned =
        direct_enabled && p.pin_ranges.size() >= 3 && be_->copyStream() != nullptr;
    bool single_event = false;
    if (direct_pinned) {
        // Issue the three matrix copies back-to-back on the copy stream and
        // record one shared completion event (stream FIFO covers all three).
        // This cuts per-load event creation/record and booking overhead 3x.
        for (int m = 0; m < 3; ++m) {
            if (!be_->h2dCopyOnly(batch_dst[m], batch_src[m], batch_bytes[m],
                                  be_->copyStream()))
                throw std::runtime_error("ExpertCache: H2D expert upload failed");
        }
        const uint64_t ev = be_->copyMarker();
        if (!ev) throw std::runtime_error("ExpertCache: H2D expert upload failed");
        batch_ev[0] = batch_ev[1] = batch_ev[2] = ev;
        single_event = true;
    } else if (!be_->h2dAsyncBatch(3, batch_dst, batch_src, batch_bytes, batch_ev)) {
        throw std::runtime_error("ExpertCache: H2D expert upload failed");
    }
    for (int m = 0; m < 3; ++m) {
        const size_t bytes = batch_bytes[m];
        const uint64_t ev = batch_ev[m];
        if (!ev) throw std::runtime_error("ExpertCache: H2D expert upload failed");
        if (!single_event || m == 0) s.events.push_back(ev);
        if (broker_.vram() && *lease_ids[m] != 0)
            broker_.beginLoad(*lease_ids[m], ev);
        ExpertCopyTask task;
        task.layer = p.layer;
        task.expert = expert;
        task.slot = slot;
        task.matrix = m;
        task.bytes = bytes;
        task.event = ev;
        task.demand = demand;
        plan.tasks.push_back(task);
        p.stats.h2d_bytes += bytes;
        // W9-09: tag expert-tier H2D by the phase in which it was issued so
        // prefill/decode copy volume can be compared without A-line changes.
        if (prefill_mode_) p.stats.h2d_bytes_prefill += bytes;
        else p.stats.h2d_bytes_decode += bytes;
    }
    s.demand = demand;
    if (demand && cfg_.async_demand_loads) {
        // W9-B/A2: non-blocking demand issue.  The three H2D copies stay in
        // flight on the copy stream; waitForCompute() enqueues compute-stream
        // event waits before the grouped MoE kernel, and endStep()/
        // drainDemandLoads() finalize the slot after the compute fence.
        // pins=1 + Loading keep the slot out of chooseVictim() while in flight.
        s.demand_async = true;
        s.compute_wait_armed = false;
        s.pins = 1;
        s.state = ExpertSlotState::Loading;
        ++p.stats.demand_async_loads;
        return;
    }
    // Legacy synchronous demand path (default) and the prefetch path.
    s.demand_async = false;
    s.compute_wait_armed = false;
    if (demand) {
        // Legacy synchronous demand path (default; A2 async path returns above).
        // D async/v1 milestone timing: host-blocked eventSync + targeted lease
        // completion (events stay live until the per-slot transitions finish).
        const bool steady = inSteadyState();
        const auto wait_t0 = std::chrono::steady_clock::now();
        for (uint64_t ev : s.events) {
            be_->eventSync(ev);
            ++p.stats.demand_blocking_syncs;
        }
        completeSlotLeases(s); // finish LOADING -> Ready transitions
        for (uint64_t ev : s.events) be_->eventRelease(ev);
        s.events.clear();
        const uint64_t wait_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wait_t0).count());
        ++p.stats.demand_blocking_loads;
        p.stats.demand_blocking_wait_ns += wait_ns;
        recordDemandWait(p.stats, wait_ns, steady);
        if (broker_.vram()) {
            broker_.activate(s.lease_gate);
            broker_.activate(s.lease_up);
            broker_.activate(s.lease_down);
        }
        s.state = ExpertSlotState::InUse;
        s.pins = 1;
    } else {
        s.state = ExpertSlotState::Loading;
    }
}

void ExpertCache::completeSlotLeases(ESlot & s) {
    if (!broker_.vram()) return;
    broker_.pollLease(s.lease_gate);
    broker_.pollLease(s.lease_up);
    broker_.pollLease(s.lease_down);
}

void ExpertCache::completeSlot(LayerPool & p, ESlot & s) {
    if (s.state != ExpertSlotState::Loading) return;
    // Targeted per-slot lease completion while the copy events are still live;
    // releasing them first would make eventReady() return false and leave the
    // LOADING tickets pending.
    completeSlotLeases(s);
    for (uint64_t ev : s.events) be_->eventRelease(ev);
    s.events.clear();
    s.state = ExpertSlotState::Ready;
    (void)p;
}

size_t ExpertCache::pollPoolSlots(LayerPool & p) {
    reapPromotedModeA(p);
    size_t completed = 0;
    for (ESlot & s : p.slots) {
        if (s.state != ExpertSlotState::Loading) continue;
        // W9-B/A2: step-owned async-demand slots are finalized by
        // endStep()/drainDemandLoads() after the compute fence; the prefetch
        // reaper must not release their events while the compute dependency
        // may still be enqueued.
        if (s.demand_async) continue;
        bool done = true;
        for (uint64_t ev : s.events)
            if (!be_->eventReady(ev)) { done = false; break; }
        if (done) {
            completeSlot(p, s);
            ++completed;
        }
    }
    return completed;
}

bool ExpertCache::poll(int layer) {
    ++layer_poll_calls_;
    observeLayerCall(layer);
    // W9-02: the global broker sweep is idempotent housekeeping (lease
    // transitions/reap).  Legacy behavior sweeps on every per-layer poll;
    // SI_W5_EXPERT_POLL_DEDUP=1 / cfg.poll_dedup_global collapses the 40
    // sweeps/forward to the first poll of each forward.  Per-slot LOADING
    // completion is handled targetedly by completeSlotLeases() followed by
    // completeSlot()'s own broker_.pollLease() calls, so event/lease handling
    // for finished copies no longer depends on this sweep.
    bool do_global = true;
    if (cfg_.poll_dedup_global) {
        do_global = !global_poll_done_this_forward_;
        if (do_global) global_poll_done_this_forward_ = true;
    }
    if (do_global && broker_.vram()) {
        const auto t0 = std::chrono::steady_clock::now();
        broker_.poll();
        global_poll_ns_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        ++global_poll_calls_;
    }
    auto hasLoading = [](const LayerPool & p) {
        for (const ESlot & s : p.slots)
            if (s.state == ExpertSlotState::Loading) return true;
        return false;
    };
    if (layer < 0) {
        for (auto & kv : pools_) pollPoolSlots(*kv.second);
        for (auto & kv : pools_)
            if (hasLoading(*kv.second)) return false;
        return true;
    }
    LayerPool * p = pool(layer);
    if (!p) return true;
    pollPoolSlots(*p);
    return !hasLoading(*p);
}

size_t ExpertCache::pollGlobal() {
    ++poll_all_calls_;
    // One global sweep (always, regardless of dedup flag) then every layer's
    // Loading slots.  This is the recommended token-boundary call for A line.
    size_t completed = 0;
    if (broker_.vram()) {
        const auto t0 = std::chrono::steady_clock::now();
        broker_.poll();
        global_poll_ns_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        ++global_poll_calls_;
        global_poll_done_this_forward_ = true;
    }
    for (auto & kv : pools_) completed += pollPoolSlots(*kv.second);
    return completed;
}

uint64_t ExpertCache::waitForCompute(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    uint64_t n = 0;
    for (ESlot & s : p->slots) {
        if (s.state != ExpertSlotState::Loading) continue;
        bool count_demand = s.demand_async && !s.compute_wait_armed;
        for (uint64_t ev : s.events) {
            if (be_->eventWaitCompute(ev)) {
                ++n;
                if (count_demand) ++p->stats.demand_async_wait_events;
                continue;
            }
            // Fail closed (W7-08): an event-wait failure must not silently let
            // compute read a slot whose H2D is still in flight.  Fall back to a
            // host sync of the same event; if the event is unknown, refuse.
            if (!be_->eventSync(ev))
                throw std::runtime_error(
                    "ExpertCache: prefetch event wait failed at layer " +
                    std::to_string(p->layer));
            ++n;
            if (count_demand) ++p->stats.demand_async_wait_events;
        }
        if (count_demand) s.compute_wait_armed = true;
    }
    return n;
}

size_t ExpertCache::drainDemandLoads(int layer) {
    // Default-off gate: with the legacy synchronous path there are no
    // demand_async slots, so return before any scan/poll to keep the old
    // endStep behaviour byte-for-byte equivalent (SI_W5_EXPERT_ASYNC_DEMAND=1
    // is the only mode that finalizes here).
    if (!cfg_.async_demand_loads) return 0;
    // Two phases so the VramBroker global sweep runs at most once per
    // boundary regardless of how many async-demand slots are pending (W9-02
    // sweep-storm avoidance).
    struct Pending {
        LayerPool * p;
        ESlot * s;
    };
    std::vector<Pending> pending;
    auto collect = [&](LayerPool & p) {
        for (ESlot & s : p.slots)
            if (s.demand_async) pending.push_back({&p, &s});
    };
    if (layer < 0) {
        for (auto & kv : pools_) collect(*kv.second);
    } else {
        LayerPool * p = pool(layer);
        if (!p) return 0;
        collect(*p);
    }
    if (pending.empty()) return 0;

    // Phase 1: fail-closed readiness drain.  The compute-stream fence
    // (gpu_compute_sync) precedes endStep on the normal path, so events are
    // normally already complete and the probe never host-blocks.  Events are
    // NOT released here: VramLeaseBroker::poll() queries the same event ids
    // through eventReady(), and gpu_event_ready() returns false for a released
    // (erased) handle, which would leave the leases stuck in LOADING.
    for (Pending & q : pending) {
        LayerPool & p = *q.p;
        ESlot & s = *q.s;
        bool waited = false;
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t ev : s.events) {
            if (!be_->eventReady(ev)) {
                waited = true;
                if (!be_->eventSync(ev))
                    throw std::runtime_error(
                        "ExpertCache: async demand H2D drain failed at layer " +
                        std::to_string(p.layer) + " expert " +
                        std::to_string(s.expert));
            }
        }
        if (waited) {
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            ++p.stats.demand_miss_wait_slots;
            p.stats.demand_miss_wait_ns += ns;
            recordDemandWait(p.stats, ns, inSteadyState());
        }
    }

    // Phase 2: exactly one broker sweep while every event handle is still
    // valid; poll_transitions() observes completion and moves all LOADING
    // leases to Ready.  This is the single token-boundary batch poll.
    if (broker_.vram()) {
        broker_.poll();
        ++batch_poll_calls_; // D async/v1 expert_broker_batch_poll
    }

    // Phase 3: release copy events, then mirror the legacy demand
    // activate/deactivate lease bookkeeping per slot (Ready -> Active ->
    // Ready; activate is fail-closed here because the phase-2 sweep had
    // every event live and complete).
    for (Pending & q : pending) {
        LayerPool & p = *q.p;
        ESlot & s = *q.s;
        for (uint64_t ev : s.events) be_->eventRelease(ev);
        s.events.clear();
        if (broker_.vram()) {
            if (!broker_.activate(s.lease_gate) ||
                !broker_.activate(s.lease_up) ||
                !broker_.activate(s.lease_down))
                throw std::runtime_error(
                    "ExpertCache: async demand lease activate failed at layer " +
                    std::to_string(p.layer));
            broker_.deactivate(s.lease_gate);
            broker_.deactivate(s.lease_up);
            broker_.deactivate(s.lease_down);
        }
        s.demand_async = false;
        s.compute_wait_armed = false;
        s.demand_activated = true;
        s.state = ExpertSlotState::Ready;
        s.pins = 0;
        ++p.stats.demand_async_finalized;
    }
    return pending.size();
}

void ExpertCache::endStep() {
    // Step-owned async-demand slots first (one batched broker sweep).
    drainDemandLoads(-1);
    for (auto & kv : pools_) {
        LayerPool & p = *kv.second;
        for (ESlot & s : p.slots) {
            if (s.state == ExpertSlotState::InUse) {
                if (broker_.vram()) {
                    broker_.deactivate(s.lease_gate);
                    broker_.deactivate(s.lease_up);
                    broker_.deactivate(s.lease_down);
                }
                s.state = ExpertSlotState::Ready;
                s.pins = 0;
            }
        }
    }
}

} // namespace si
