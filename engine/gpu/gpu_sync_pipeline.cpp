// Shallow Infra — W7-01 GpuSyncPipeline implementation.
//
// Thin orchestration over the pooled gpu_event_* C API in gpu_hip.cpp.  This
// translation unit owns no HIP symbols; every wait/sync goes through gpu.hpp.
#include "gpu/gpu_sync_pipeline.hpp"

#include <cstdio>
#include <cstdlib>

namespace si {

GpuSyncPipeline::GpuSyncPipeline(GpuHandle * h) : h_(h) {
    const char * env = std::getenv("SI_W7_SYNC");
    if (env && (env[0] == '0' || env[0] == 'f' || env[0] == 'F'))
        c_.enabled = false;
}

void GpuSyncPipeline::beginToken(int kind) {
    ++c_.tokens;
    ++c_.generation;
    last_kind_ = kind;
}

void GpuSyncPipeline::endToken() {
    // Token generation closes at the logits boundary.  All per-layer fences
    // were stream dependencies; no pipeline-owned host staging is retained.
}

bool GpuSyncPipeline::waitComputeFailClosed(uint64_t ev, const char * what) {
    if (!h_ || ev == 0) return true;
    ++c_.compute_waits;
    if (gpu_event_wait_compute(h_, ev)) return true;
    // Wait enqueue failed: do NOT launch compute past an unordered fence.
    ++c_.wait_fallbacks;
    SyncReasonScope scope(GPU_SYNC_MOE_ASSIGN);
    const bool ok = gpu_event_sync(h_, ev);
    if (!ok) {
        std::fprintf(stderr,
                     "[w7-sync] compute wait + fallback sync failed: %s ev=%llu\n",
                     what ? what : "?", static_cast<unsigned long long>(ev));
    }
    return ok;
}

bool GpuSyncPipeline::waitComputePreferred(uint64_t ev, const char * what) {
    if (!h_ || ev == 0) return true;
    if (c_.enabled) return waitComputeFailClosed(ev, what);
    SyncReasonScope scope(GPU_SYNC_MOE_ASSIGN);
    return gpu_event_sync(h_, ev);
}

bool GpuSyncPipeline::waitCopyFailClosed(uint64_t ev, const char * what) {
    if (!h_ || ev == 0) return true;
    ++c_.copy_waits;
    if (gpu_event_wait_copy(h_, ev)) return true;
    ++c_.wait_fallbacks;
    SyncReasonScope scope(GPU_SYNC_COPY);
    const bool ok = gpu_event_sync(h_, ev);
    if (!ok) {
        std::fprintf(stderr,
                     "[w7-sync] copy wait + fallback sync failed: %s ev=%llu\n",
                     what ? what : "?", static_cast<unsigned long long>(ev));
    }
    return ok;
}

void GpuSyncPipeline::reasonSnapshot(uint64_t out[GPU_SYNC_REASON_COUNT]) const {
    gpu_sync_reason_snapshot(h_, out, GPU_SYNC_REASON_COUNT);
}

}  // namespace si
