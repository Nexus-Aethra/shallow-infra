// Shallow Infra — W7-01 unified asynchronous synchronization pipeline.
//
// This header is the A-line (engine/chain ownership) surface for the unified
// sync pipeline.  It deliberately does NOT modify the frozen gpu.hpp C ABI:
// the event pool and reason-classified host-sync counters are implemented in
// gpu_hip.cpp next to the existing gpu_event_* wrappers, and the per-runner
// orchestration state lives in GpuSyncPipeline.
//
// Model:
//   * compute stream runs the whole token activation chain back-to-back;
//   * copy/prefetch stream runs expert H2D and async D2H;
//   * cross-stream ordering uses pooled events + stream waits only;
//   * a host event sync is permitted solely at a real host-visible boundary
//     (token sampling / logits, a chain download, or a fail-closed fallback);
//   * every host sync is classified by GpuSyncReason for the stats JSON and
//     the W7-01 acceptance assertions.
#pragma once

#include "gpu/gpu.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace si {

// Host-sync classification.  Indices are stable because gpu_hip.cpp stores a
// fixed-size reason_syncs[] array and the stats JSON exposes them by name.
enum GpuSyncReason : int {
    GPU_SYNC_OTHER = 0,          // unclassified / legacy gpu_*_sync call
    GPU_SYNC_CHAIN_BOUNDARY = 1, // per-stage activation D2H batch (downloadSync)
    GPU_SYNC_TOKEN_BOUNDARY = 2, // logits / sampling boundary (>=1 per token)
    GPU_SYNC_MOE_ASSIGN = 3,     // slot-map / assignment fence fallback
    GPU_SYNC_DEMAND_MISS = 4,    // B-line demand expert load blocking wait
    GPU_SYNC_INIT = 5,           // one-time init (zero-state / err readback)
    GPU_SYNC_TEARDOWN = 6,       // gpu_destroy stream drain
    GPU_SYNC_COPY = 7,           // explicit copy-stream sync / copy backend
    GPU_SYNC_REASON_COUNT = 8
};

// RAII scope that attributes every gpu_event_sync()/gpu_compute_sync()/...
// host sync on the calling thread to `reason` until the scope exits.  Nested
// scopes stack; the innermost reason wins (see gpu_sync_reason_current).
void gpu_sync_reason_push(int reason);
void gpu_sync_reason_pop();

// Snapshot the per-handle host-sync counters (n <= GPU_SYNC_REASON_COUNT).
void gpu_sync_reason_snapshot(const GpuHandle * h, uint64_t * out, int n);

// Event-pool telemetry.
uint64_t gpu_event_pool_created(const GpuHandle * h);
uint64_t gpu_event_pool_reused(const GpuHandle * h);
uint64_t gpu_event_pool_free(const GpuHandle * h);

class SyncReasonScope {
public:
    explicit SyncReasonScope(int reason) { gpu_sync_reason_push(reason); }
    ~SyncReasonScope() { gpu_sync_reason_pop(); }
    SyncReasonScope(const SyncReasonScope &) = delete;
    SyncReasonScope & operator=(const SyncReasonScope &) = delete;
};

struct SyncPipelineCounters {
    uint64_t tokens = 0;             // beginToken calls
    uint64_t compute_waits = 0;      // non-blocking compute-stream waits issued
    uint64_t copy_waits = 0;         // non-blocking copy-stream waits issued
    uint64_t wait_fallbacks = 0;     // wait API failed -> host event_sync fallback
    uint64_t boundary_syncs = 0;     // token-boundary host syncs observed
    uint64_t generation = 0;         // token generation counter
    bool enabled = true;             // SI_W7_SYNC=0 disables async path (rollback)
};

// Per-GpuChainRunner pipeline state.  The runner owns one instance; the MoE
// and forward code reach it through GpuChainRunner::pipe().
class GpuSyncPipeline {
public:
    explicit GpuSyncPipeline(GpuHandle * h);

    bool enabled() const { return c_.enabled; }
    GpuHandle * handle() const { return h_; }
    const SyncPipelineCounters & counters() const { return c_; }

    // Token boundary lifecycle.  beginToken increments the token generation and
    // opens a fresh slot-map/assignment double-buffer generation; endToken closes
    // it after the logits boundary.  (Slot-map double buffering itself lives in
    // the B-line ExpertCache; this generation is the A-line fence/audit token.)
    void beginToken(int kind);   // 0 decode, 1 prefill, 2 mtp, 3 first-miss
    void endToken();

    // Non-blocking stream dependencies.  A failed wait API is treated as a
    // correctness failure: we fall back to a host event sync of the same event
    // (fail-closed, W7-08); returns false only if that sync also fails so the
    // caller can throw rather than run on an unordered stream.
    bool waitComputeFailClosed(uint64_t ev, const char * what);
    bool waitCopyFailClosed(uint64_t ev, const char * what);
    // Preferred MoE-fence wait: async compute-stream dependency when enabled;
    // otherwise the legacy blocking gpu_event_sync (classified MOE_ASSIGN) so
    // SI_W7_SYNC=0 is a exact rollback switch.
    bool waitComputePreferred(uint64_t ev, const char * what);

    // Called by the runner when a TOKEN_BOUNDARY-classified downloadSync has
    // already performed the single host sync at the sampling/logits edge.
    void noteBoundarySynced() { ++c_.boundary_syncs; }

    void reasonSnapshot(uint64_t out[GPU_SYNC_REASON_COUNT]) const;

private:
    GpuHandle * h_ = nullptr;
    SyncPipelineCounters c_;
    int last_kind_ = -1;
};

}  // namespace si
