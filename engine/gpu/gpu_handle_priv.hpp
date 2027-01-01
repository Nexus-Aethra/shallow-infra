#pragma once
// Internal GPU handle state shared across engine H2D/event translation units.
#include "gpu/gpu.hpp"
#include "gpu/gpu_sync_pipeline.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace si {

// Pointer -> VramManager lease.  The manager owns physical memory; this map
// only lets gpu_free / gpu_destroy find the lease id and authoritative size.
struct LeaseRef {
    uint64_t id = 0;
    size_t bytes = 0;
};

// State for one concurrent H2D batch; stack-owned by gpu_h2d_async_batch and
// kept alive until every queued job has finished its submission.
struct CopyBatch {
    std::mutex m;
    std::condition_variable cv;
    int pending = 0;
    bool ok[8] = {};
};

struct CopyJob {
    void * dst = nullptr;
    const void * src = nullptr;
    size_t nbytes = 0;
    void * ev = nullptr;
    int idx = 0;
    CopyBatch * batch = nullptr;
    void * stage_dst = nullptr;
    int stage_idx = -1;
};

struct GpuHandle {
    // Opaque stream handles from the gfx906_memory C ABI.
    void * compute_stream = nullptr;
    void * copy_stream = nullptr;

    uint64_t next_event = 1;
    std::unordered_map<uint64_t, void *> events;
    std::unordered_map<void *, LeaseRef> leases;
    GpuBackendStats stats;

    // Growable device scratch for gpu_moe_grouped when ff*4 exceeds the
    // per-block shared-memory budget.  A WorkspaceActivations lease is
    // registered in `leases` for accounting and cleanup.  All use is
    // stream-ordered on compute_stream.
    void * moe_scratch = nullptr;
    size_t moe_scratch_cap = 0;
    // Deterministic MoE combine scratch: n_tokens*top_k*hidden floats.
    void * moe_assign_scratch = nullptr;
    size_t moe_assign_scratch_cap = 0;
    // Expert-sorted assignment metadata scratch for MoE weight locality.
    void * moe_sort_scratch = nullptr;
    size_t moe_sort_scratch_cap = 0;
    // Optional int8 activation-quantization scratch for the SI_MOE_V4Q path.
    void * moe_q_scratch = nullptr;
    size_t moe_q_scratch_cap = 0;
    // Bumped whenever any of the grouped-MoE scratch buffers above is
    // reallocated, so captured graphs that embedded those pointers can be
    // invalidated instead of replaying with freed addresses.
    uint64_t moe_scratch_gen = 0;

    // W7-01: recycled completed hipEvent handles (bounded pool).  The events
    // map keeps live-lease accounting (events_live); pooled handles are parked
    // here between leases and are NOT counted live.
    std::vector<void *> event_pool;
    // W7-01 event pool contract: a released handle is pooled into event_pool
    // ONLY if it has no stream_waited reference AND event_query()==1; otherwise
    // it is destroyed via hipEventDestroy (runtime defers until stream use
    // completes).  acquire_event_handle never calls eventSync on the host.
    // hipStreamWaitEvent captures event state at enqueue time, and
    // copy_fence_ev is re-recorded per batch only after all batch jobs have
    // been submitted by workers (batch.cv submission barrier).
    std::unordered_set<void *> stream_waited;
    uint64_t events_created_total = 0;
    uint64_t events_reused_total = 0;
    // W7-01: host_syncs split by GpuSyncReason (index matches enum).
    uint64_t reason_syncs[GPU_SYNC_REASON_COUNT] = {};

    // Dedicated H2D copy-worker pool (lazily created on the first batch H2D).
    // A pageable hipMemcpyAsync blocks the calling host thread for the whole
    // driver staging copy; independent tensors dispatched to separate workers
    // and streams overlap those blocking copies (measured aggregate pageable
    // H2D bandwidth: 1 thread 4.3 GB/s, 4 threads 11.4 GB/s).  Events stay
    // recorded on each worker stream, so GPU ordering semantics are identical
    // to the single copy_stream path.
    struct CopyWorker {
        std::thread th;
        void * stream = nullptr;
        // Per-worker double-buffered pinned staging slabs: pageable host
        // sources are memcpy'd into a reusable slab so the DMA is a true
        // non-blocking pinned H2D instead of driver pageable staging.
        static constexpr size_t kStageBytes = 2ull * 1024 * 1024;
        void * stage_host[2] = {nullptr, nullptr};
        void * stage_ev[2] = {nullptr, nullptr};
        bool stage_recorded[2] = {false, false};
        int stage_next = 0;
    };
    std::vector<CopyWorker> copy_workers;
    std::mutex copy_mtx;
    std::condition_variable copy_cv;
    std::deque<CopyJob> copy_queue;
    bool copy_pool_init = false;
    bool copy_stop = false;
    // One persistent fence event recorded on copy_stream before each batch;
    // workers enqueue a stream-wait on it before their copies, so worker H2D
    // stays FIFO-after every dependency previously enqueued on copy_stream
    // (evict compute fence waits, prior D2H/H2D ordering).  Re-recorded only
    // after the previous batch returned (all workers already enqueued their
    // waits), matching the existing stream-wait event reuse contract.
    void * copy_fence_ev = nullptr;

    // Non-blocking worker H2D bookkeeping: events pushed to workers are marked
    // pr_pending BEFORE jobs enter copy_queue and cleared once recorded on the
    // worker stream, so host queries never mistake an unrecorded event for done.
    std::mutex pr_mtx;  // guards pr_recycled only (rare early-release path)
    static constexpr size_t kPrCap = 32768;  // power of two; > max live hipEvents
    std::atomic<void *> pr_keys[kPrCap] = {};
    std::atomic<int> pr_states[kPrCap] = {};  // 0=ready/normal,1=pending,2=rel_early,3=failed
    std::vector<void *> pr_recycled, ev_deferred;
    // Dedicated pinned staging slabs (hipHostMalloc, bypasses mlock RLIMIT) and
    // per-slab persistent DMA fence events for non-blocking slab reuse checks.
    struct StageSlab { void * pin = nullptr; void * ev = nullptr; };
    std::vector<StageSlab> stage_slabs;
    size_t stage_bytes = 0;
    size_t stage_cursor = 0;
    bool stage_tried = false;
};

void * acquire_event_handle(GpuHandle * h);
// Returns false if a worker H2D failed before recording the event (fail-closed).
bool pr_wait_recorded(GpuHandle * h, void * hip_ev);
std::atomic<int> * pr_state_slot(GpuHandle * h, void * ev, bool create);

}  // namespace si
