// W4 ExpertCache module: slot introspection and telemetry aggregation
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
// Introspection
// ---------------------------------------------------------------------------
ExpertSlotState ExpertCache::slotState(int layer, int slot) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return ExpertSlotState::Free;
    return p->slots[static_cast<size_t>(slot)].state;
}
int ExpertCache::residentExpert(int layer, int slot) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return -1;
    return p->slots[static_cast<size_t>(slot)].expert;
}
int ExpertCache::slotOfExpert(int layer, int expert) const {
    const LayerPool * p = pool(layer);
    if (!p) return -1;
    auto it = p->resident.find(expert);
    return it == p->resident.end() ? -1 : it->second;
}
ExpertLayerStats ExpertCache::layerStats(int layer) const {
    const LayerPool * p = pool(layer);
    if (!p) return ExpertLayerStats{};
    ExpertLayerStats s = p->stats;
    s.resident = p->resident.size();
    for (const ESlot & sl : p->slots) {
        switch (sl.state) {
            case ExpertSlotState::Free: ++s.slots_free; break;
            case ExpertSlotState::Loading: ++s.slots_loading; break;
            case ExpertSlotState::Ready: ++s.slots_ready; break;
            case ExpertSlotState::InUse: ++s.slots_in_use; break;
        }
    }
    return s;
}
uint64_t ExpertCache::slotLeaseId(int layer, int slot, int matrix) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return 0;
    const ESlot & s = p->slots[static_cast<size_t>(slot)];
    return matrix == 0 ? s.lease_gate : matrix == 1 ? s.lease_up : s.lease_down;
}

uint64_t ExpertCache::slotLeaseGeneration(int layer, int slot) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return 0;
    const ESlot & s = p->slots[static_cast<size_t>(slot)];
    if (broker_.vram() && s.lease_gate != 0)
        return broker_.manager()->generation(s.lease_gate);
    return s.generation;
}

ExpertCache::GlobalStats ExpertCache::globalStats() const {
    GlobalStats g;
    if (broker_.vram()) {
        mem::Stats st;
        broker_.manager()->stats(&st);
        g.device_bytes = st.used_bytes;
    } else {
        g.device_bytes = be_->bytesLive();
    }
    for (auto & kv : pools_) {
        const ExpertLayerStats & s = kv.second->stats;
        g.demand_hits += s.demand_hits;
        g.demand_loads += s.demand_loads;
        g.prefetch_hits += s.prefetch_hits;
        g.prefetch_loads += s.prefetch_loads;
        g.prediction_hits += s.prediction_hits;
        g.evictions += s.evictions;
        g.evicted_next += s.evicted_next;
        g.skipped += s.skipped;
        g.prefetch_dropped += s.prefetch_dropped;
        g.h2d_bytes += s.h2d_bytes;
        g.slot_map_uploads += s.slot_map_uploads;
        g.assignment_uploads += s.assignment_uploads;
        g.prefetch_candidates += s.prefetch_candidates;
        g.prefetch_throttled += s.prefetch_throttled;
        g.throttled_prefill += s.throttled_prefill;
        g.throttled_cap += s.throttled_cap;
        g.throttled_watermark += s.throttled_watermark;
        g.h2d_bytes_prefill += s.h2d_bytes_prefill;
        g.h2d_bytes_decode += s.h2d_bytes_decode;
        g.demand_async_loads += s.demand_async_loads;
        g.demand_async_wait_events += s.demand_async_wait_events;
        g.demand_async_finalized += s.demand_async_finalized;
        g.demand_miss_wait_slots += s.demand_miss_wait_slots;
        g.demand_miss_wait_ns += s.demand_miss_wait_ns;
        g.demand_blocking_loads += s.demand_blocking_loads;
        g.demand_blocking_syncs += s.demand_blocking_syncs;
        g.demand_blocking_wait_ns += s.demand_blocking_wait_ns;
        g.demand_pin_drain_syncs += s.demand_pin_drain_syncs;
        g.demand_pin_drain_wait_ns += s.demand_pin_drain_wait_ns;
        g.demand_wait_ns_max = std::max(g.demand_wait_ns_max, s.demand_wait_ns_max);
        g.demand_steady_blocking += s.demand_steady_blocking;
        g.demand_steady_wait_ns += s.demand_steady_wait_ns;
        g.evict_host_drained += s.evict_host_drained;
        g.evict_host_drain_syncs += s.evict_host_drain_syncs;
        g.evict_host_drain_polls += s.evict_host_drain_polls;
        g.evict_host_drain_ns += s.evict_host_drain_ns;
        g.evict_async_markers += s.evict_async_markers;
        g.slotmap_drain_syncs += s.slotmap_drain_syncs;
    }
    g.batch_poll_calls = batch_poll_calls_;
    g.layer_poll_calls = layer_poll_calls_;
    g.poll_all_calls = poll_all_calls_;
    g.global_poll_calls = global_poll_calls_;
    g.global_poll_ns = global_poll_ns_;
    g.forward_boundaries = forward_boundaries_;
    g.prefill_plans = prefill_plans_;
    g.decode_plans = decode_plans_;
    g.prefill_mode = prefill_mode_;
    g.poll_dedup_global = cfg_.poll_dedup_global;
    return g;
}

} // namespace si
