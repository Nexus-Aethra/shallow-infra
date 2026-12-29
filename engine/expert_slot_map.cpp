// W4 ExpertCache module: double-buffered slot_map uploads and polling
// Split from expert_slot_pool.cpp (C2 pure file split; no behavior change).
#include "expert_cache.hpp"

#include "quant.hpp"
#include "vram_pool_names.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

namespace si {

// ---------------------------------------------------------------------------
// slot_map double buffer
// ---------------------------------------------------------------------------
uint64_t ExpertCache::flushSlotMapAsync(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    const int target = 1 - p->map_active;
    if (p->map_event[target] != 0) {
        if (!be_->eventReady(p->map_event[target])) {
            be_->eventSync(p->map_event[target]);
            ++p->stats.slotmap_drain_syncs;
        }
        be_->eventRelease(p->map_event[target]);
        p->map_event[target] = 0;
    }
    const size_t bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
    const void * src_host = p->map_host.data();
    if (p->map_stage_pin[target] && p->map_stage_pin_bytes >= bytes) {
        // The existing map_event[target] drain above already proved the prior
        // H2D from this buffer completed reading it.
        std::memcpy(p->map_stage_pin[target], p->map_host.data(), bytes);
        src_host = p->map_stage_pin[target];
    }
    const uint64_t ev = be_->h2dAsync(p->map_dev[target], src_host, bytes);
    if (!ev) return 0;
    p->map_event[target] = ev;
    p->map_uploaded[target] = p->map_host;
    p->map_uploaded_valid[target] = true;
    p->map_active = target;
    ++p->stats.slot_map_uploads;
    return ev;
}

uint64_t ExpertCache::flushSlotMapAsyncFenced(int layer,
                                              uint64_t consumer_compute_event) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    const int target = 1 - p->map_active;
    if (p->map_event[target] != 0) {
        if (consumer_compute_event != 0) {
            // W9-B/A1: the target buffer is still the one a prior compute
            // kernel may be reading.  Order the copy stream behind that
            // kernel's marker instead of host-syncing the old upload event.
            // The old upload event is FIFO-before the wait on the same copy
            // stream, so releasing its host handle here cannot race the DMA.
            if (!be_->eventWaitCopy(consumer_compute_event)) {
                // Fail closed: without a copy-stream wait primitive we must
                // not overwrite a buffer the compute stream may still read.
                if (!be_->eventSync(consumer_compute_event))
                    throw std::runtime_error(
                        "ExpertCache: fenced slot_map consumer wait failed at layer " +
                        std::to_string(p->layer));
            }
            be_->eventRelease(p->map_event[target]);
            p->map_event[target] = 0;
        } else {
            // No consumer marker supplied: legacy host-drain semantics.
            if (!be_->eventReady(p->map_event[target])) {
                be_->eventSync(p->map_event[target]);
                ++p->stats.slotmap_drain_syncs;
            }
            be_->eventRelease(p->map_event[target]);
            p->map_event[target] = 0;
        }
    }
    const size_t bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
    const void * src_host = p->map_host.data();
    if (p->map_stage_pin[target] && p->map_stage_pin_bytes >= bytes) {
        // The existing map_event[target] drain above already proved the prior
        // H2D from this buffer completed reading it.
        std::memcpy(p->map_stage_pin[target], p->map_host.data(), bytes);
        src_host = p->map_stage_pin[target];
    }
    const uint64_t ev = be_->h2dAsync(p->map_dev[target], src_host, bytes);
    if (!ev) return 0;
    p->map_event[target] = ev;
    p->map_uploaded[target] = p->map_host;
    p->map_uploaded_valid[target] = true;
    p->map_active = target;
    ++p->stats.slot_map_uploads;
    return ev;
}

int ExpertCache::slotMapActive(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->map_active : 0;
}
uint64_t ExpertCache::slotMapBufferEvent(int layer, int buffer) const {
    const LayerPool * p = pool(layer);
    if (!p || buffer < 0 || buffer > 1) return 0;
    return p->map_event[buffer];
}

const int32_t * ExpertCache::slotMapDevice(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->map_dev[p->map_active] : nullptr;
}
uint64_t ExpertCache::slotMapEvent(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->map_event[p->map_active] : 0;
}
uint64_t ExpertCache::flushSlotMapIfUnchanged(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    const int cur = p->map_active;
    if (p->map_uploaded_valid[cur] && p->map_host == p->map_uploaded[cur]) {
        // Active device buffer already holds identical content; compute stream
        // was previously ordered behind its upload event (or DMA completed).
        return p->map_event[cur];
    }
    return flushSlotMapAsync(layer);
}

bool ExpertCache::pollSlotMap(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return false;
    bool ok = true;
    for (int b = 0; b < 2; ++b) {
        if (p->map_event[b] == 0) continue;
        if (be_->eventReady(p->map_event[b])) {
            be_->eventRelease(p->map_event[b]);
            p->map_event[b] = 0;
        } else {
            ok = false;
        }
    }
    return ok;
}
const std::vector<int32_t> & ExpertCache::slotMapHost(int layer) const {
    static const std::vector<int32_t> kEmpty;
    const LayerPool * p = pool(layer);
    return p ? p->map_host : kEmpty;
}

} // namespace si
