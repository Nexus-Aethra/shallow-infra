// W4 ExpertCache module: double-buffered slot_map uploads and polling
// Split from expert_slot_pool.cpp (C2 pure file split; no behavior change).
#include "expert/expert_cache.hpp"

#include "model/quant.hpp"
#include "session/vram_pool_names.hpp"

#include <algorithm>
#include <atomic>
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
    static const bool sm_ring_enabled = [] {
        const char * e = std::getenv("SI_W5_SM_COMPUTE_RING");
        return !(e && e[0] == '0');
    }();
    if (sm_ring_enabled && modeAEnabled() && !p->sm_ring_failed) {
        const size_t raw_bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
        const size_t stride = (raw_bytes + 4095u) & ~static_cast<size_t>(4095u);
        if (stride > 0) {
            if (!p->sm_ring_dev || !p->sm_ring_pin) {
                const size_t slab = stride * static_cast<size_t>(LayerPool::kSmRingN);
                uint64_t lease = 0;
                void * dptr = broker_.allocArena(vram_pool::kControl(), mem::Owner::ExpertCache,
                                                 static_cast<uint32_t>(p->layer), slab, &lease);
                void * hptr = nullptr;
                bool ok = (dptr != nullptr);
                if (ok && posix_memalign(&hptr, 4096, slab) == 0 && hptr) {
                    std::memset(hptr, 0, slab);
                    if (be_->hostRegister(hptr, slab) != 0) { std::free(hptr); hptr = nullptr; ok = false; }
                } else ok = false;
                if (ok) {
                    p->sm_ring_dev = static_cast<int32_t *>(dptr);
                    p->sm_ring_lease = lease;
                    p->sm_ring_pin = hptr;
                    p->sm_ring_stride = stride;
                } else {
                    if (dptr) broker_.freeArena(dptr, slab, lease, 0);
                    p->sm_ring_dev = nullptr; p->sm_ring_pin = nullptr;
                    // The control arena is fixed at init; retrying this large
                    // per-layer ring allocation on every flush only spams the
                    // log and adds host latency.  Fall back permanently.
                    p->sm_ring_failed = true;
                }
            }
            if (p->sm_ring_dev && p->sm_ring_pin) {
                const int r = p->sm_ring_idx;
                p->sm_ring_idx = (r + 1) % LayerPool::kSmRingN;
                if (p->sm_ring_ev[r]) {
                    if (!be_->eventReady(p->sm_ring_ev[r])) be_->eventSync(p->sm_ring_ev[r]);
                    be_->eventRelease(p->sm_ring_ev[r]);
                    p->sm_ring_ev[r] = 0;
                }
                const size_t elems = p->sm_ring_stride / sizeof(int32_t);
                uint8_t * hp = static_cast<uint8_t *>(p->sm_ring_pin) + static_cast<size_t>(r) * p->sm_ring_stride;
                std::memcpy(hp, p->map_host.data(), raw_bytes);
                const uint64_t ev = be_->h2dAsyncOnStream(
                    p->sm_ring_dev + static_cast<size_t>(r) * elems, hp, raw_bytes,
                    be_->computeStream());
                if (ev) {
                    p->sm_ring_ev[r] = ev;
                    p->sm_cur_idx = r;
                    const int cur = p->map_active;
                    p->sm_ring_last = p->map_host;
                    p->sm_ring_valid = true;
                    p->map_uploaded_valid[cur] = false;
                    ++p->stats.slot_map_uploads;
                    return ev;
                }
            }
        }
    }
    p->sm_cur_idx = -1;  // legacy double-buffer upload becomes authoritative
    const int target = 1 - p->map_active;
    // Prefer a compute-stream kernel copy from mapped host staging over the
    // copy-stream H2D: it is stream-ordered with MoE kernels and never queues
    // behind bulk expert H2D traffic.  The single staging buffer is reused
    // only after its previous copy-kernel marker completes (usually already
    // ready; the copy kernel precedes the window/layer compute in-stream).
    if (p->map_stage_host && p->map_stage_dev) {
        if (p->map_stage_ev) {
            if (!be_->eventReady(p->map_stage_ev) &&
                !be_->eventSync(p->map_stage_ev)) {
                (void)be_->computeSync();
                return 0;
            }
            be_->eventRelease(p->map_stage_ev);
            p->map_stage_ev = 0;
        }
        if (p->map_event[target] != 0) {
            if (!be_->eventReady(p->map_event[target])) {
                if (!be_->eventSync(p->map_event[target])) {
                    (void)be_->computeSync();
                    return 0;
                }
                ++p->stats.slotmap_drain_syncs;
            }
            be_->eventRelease(p->map_event[target]);
            p->map_event[target] = 0;
        }
        const size_t bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
        std::memcpy(p->map_stage_host, p->map_host.data(), bytes);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (be_->copyMappedToDeviceOnCompute(p->map_dev[target], p->map_stage_dev, bytes)) {
            const uint64_t ev = be_->computeMarker();
            p->map_stage_ev = ev;
            p->map_uploaded[target] = p->map_host;
            p->map_uploaded_valid[target] = true;
            p->map_active = target;
            p->map_event[target] = 0;
            ++p->stats.slot_map_uploads;
            return 0;  // compute-stream ordered; no cross-stream event wait
        }
        // Fall through to the legacy copy-stream upload on failure.
    }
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
    // Keep legacy map_host source on the Fenced path: its consumer_compute_event
    // branch uses stream-order waits rather than host-draining map_event[target],
    // so overwriting host staging immediately would race in-flight DMA reads.
    const size_t bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
    const uint64_t ev = be_->h2dAsync(p->map_dev[target], p->map_host.data(), bytes);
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
    if (!p) return nullptr;
    if (p->sm_ring_dev && p->sm_cur_idx >= 0)
        return p->sm_ring_dev + static_cast<size_t>(p->sm_cur_idx) * (p->sm_ring_stride / sizeof(int32_t));
    return p->map_dev[p->map_active];
}
uint64_t ExpertCache::slotMapEvent(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->map_event[p->map_active] : 0;
}
uint64_t ExpertCache::flushSlotMapIfUnchanged(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    if (p->sm_ring_dev && p->sm_cur_idx >= 0 && p->sm_ring_valid && p->map_host == p->sm_ring_last) {
        return 0;  // already uploaded to compute stream; same-stream FIFO ordered
    }
    const int cur = p->map_active;
    if (p->map_uploaded_valid[cur] && p->map_host == p->map_uploaded[cur]) {
        // Active device buffer already holds identical content; compute stream
        // was previously ordered behind its upload event (or DMA completed).
        return p->map_event[cur];
    }
    const uint64_t ev = flushSlotMapAsync(layer);
    // sm_ring uploads enqueue on the compute stream itself: FIFO already orders
    // later kernels after the upload, so callers need no stream-wait event.
    if (p->sm_ring_dev && p->sm_cur_idx >= 0) return 0;
    return ev;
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
