// Shallow Infra — DeviceBackend v2 implementation for the gfx906 backend.
//
// W1 ownership (2026-12-27), standalone shallow-infra-memory integration:
//   * This file is a THIN wrapper.  It contains NO HIP runtime header and NO
//     direct hip* runtime calls: streams/events/copies/memset go through the
//     frozen gfx906_memory C ABI (implemented once in the helper plugin's
//     gfx906_memory.cpp, the sole physical resource site), and device memory
//     is obtained as leases from a si::memory::VramManager (top-level memory/
//     library, namespace si::memory).
//   * The memory library has no process singleton: EngineRuntime owns the
//     manager and injects it via gpu_set_vram_manager().  Production engine
//     and plugin builds must inject an initialised manager.  Standalone W1-W3
//     test binaries may link tests/gpu_test_vram_lane.cpp, which supplies a
//     test-only manager through the weak symbol below.
//   * Dedicated non-blocking compute stream (every W1 kernel launch takes it
//     explicitly) plus an independent non-blocking copy stream.
//   * Lifecycle / events / async copies / workspace arena / stats are maintained
//     for real; gpu_moe_grouped validates the frozen slot-pool layout and launches
//     the stream-aware grouped-MoE ABI (output zeroed via the memory C ABI).
//
// Compiled as C++17 with plain g++ (no HIP headers needed here); links the
// gfx906 kernel helper library and libshallow_infra_memory.a.
#include "gpu.hpp"
#include "gpu_sync_pipeline.hpp"

#include "quant.hpp"
#include "gpu_vram_inject.hpp"
#include "shallow_infra/memory/vram_manager.hpp"
#include "gfx906_moe_grouped_abi.h"
#include "gfx906_memory_abi.h"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace si {

namespace sm = ::si::memory;

// W7-01: per-thread stack classifying the host sync currently executing on the
// calling thread.  B-line code (expert_slot_pool / expert_cache) reaches
// gpu_event_sync on this same thread through its ICopyBackend, so an RAII
// scope installed by the A-line caller attributes those syncs too.
static thread_local std::vector<int> g_sync_reason_stack;

void gpu_sync_reason_push(int reason) {
    if (reason < 0 || reason >= GPU_SYNC_REASON_COUNT) reason = GPU_SYNC_OTHER;
    g_sync_reason_stack.push_back(reason);
}

void gpu_sync_reason_pop() {
    if (!g_sync_reason_stack.empty()) g_sync_reason_stack.pop_back();
}

int gpu_sync_reason_current() {
    return g_sync_reason_stack.empty() ? GPU_SYNC_OTHER : g_sync_reason_stack.back();
}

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

    // W7-01: recycled completed hipEvent handles (bounded pool).  The events
    // map keeps live-lease accounting (events_live); pooled handles are parked
    // here between leases and are NOT counted live.
    std::vector<void *> event_pool;
    // Hip handles that were used as a stream-wait dependency in EITHER
    // direction (compute stream waited on a copy event, or copy stream waited
    // on a compute marker).  Such an event is never recycled: a pending stream
    // wait may still reference the handle and re-recording it could race the
    // wait.  It is destroyed on release (runtime defers destruction until the
    // stream is done).  Events that were only recorded and host-synced/queried
    // (the batched D2H download events) are safe to pool once complete.
    // Exception: the persistent copy_fence_ev below is recorded once per batch
    // and then re-recorded on the next batch.  This is safe because
    // hipStreamWaitEvent captures the event state at enqueue time, and every
    // batch waits until all its worker stream-waits have been enqueued before
    // returning (gpu_h2d_async_batch waits for submission of every job).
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
};

struct GpuWorkspace {
    GpuHandle * h = nullptr;
    uint8_t * base = nullptr;
    size_t cap = 0;
    size_t used = 0;
};

namespace {

void gpu_copy_worker_loop(GpuHandle * h, void * stream) {
    for (;;) {
        CopyJob job;
        {
            std::unique_lock<std::mutex> lk(h->copy_mtx);
            h->copy_cv.wait(lk, [h] { return h->copy_stop || !h->copy_queue.empty(); });
            if (h->copy_stop && h->copy_queue.empty()) return;
            job = h->copy_queue.front();
            h->copy_queue.pop_front();
        }
        int rc = -1;
        if (h->copy_fence_ev)
            rc = si_hip_gfx906_stream_wait_event(stream, h->copy_fence_ev);
        if (rc == 0)
            rc = si_hip_gfx906_mem_h2d(job.dst, job.src, job.nbytes, stream);
        if (rc == 0) rc = si_hip_gfx906_event_record(job.ev, stream);
        if (job.batch) {
            std::lock_guard<std::mutex> lk(job.batch->m);
            job.batch->ok[job.idx] = (rc == 0);
            if (--job.batch->pending == 0) job.batch->cv.notify_all();
        }
    }
}

void ensure_copy_workers(GpuHandle * h) {
    if (h->copy_pool_init) return;
    h->copy_pool_init = true;
    int n = 3;
    if (const char * env = std::getenv("SI_H2D_COPY_WORKERS")) {
        const int v = std::atoi(env);
        if (v >= 0 && v <= 8) n = v;  // 0 disables the worker pool
    }
    if (n <= 0) return;  // explicit sequential fallback
    // Fail closed: without a valid fence event worker copies cannot be ordered
    // after copy_stream dependencies (evict compute-fence waits), so leave the
    // worker pool empty and let callers fall back to the sequential path.
    if (si_hip_gfx906_event_create(&h->copy_fence_ev, 0) != 0) {
        h->copy_fence_ev = nullptr;
        return;
    }
    for (int i = 0; i < n; ++i) {
        void * s = nullptr;
        if (si_hip_gfx906_stream_create(&s, 1) != 0 || !s) break;
        GpuHandle::CopyWorker w;
        w.stream = s;
        w.th = std::thread(gpu_copy_worker_loop, h, s);
        h->copy_workers.push_back(std::move(w));
    }
}

sm::VramManager * s_injected_vram = nullptr;

// Optional test-only provider.  Production link lines do not define it, so a
// missing EngineRuntime injection fails loudly instead of silently creating a
// process-global fallback manager.
extern "C" __attribute__((weak)) sm::VramManager * si_gpu_test_lane_manager();

inline void account_alloc(GpuHandle * h, void * ptr, uint64_t lease_id, size_t bytes) {
    h->leases.emplace(ptr, LeaseRef{lease_id, bytes});
    h->stats.device_bytes_live += bytes;
    if (h->stats.device_bytes_live > h->stats.device_bytes_peak)
        h->stats.device_bytes_peak = h->stats.device_bytes_live;
}

inline void note_host_sync(GpuHandle * h) {
    if (!h) return;
    ++h->stats.host_syncs;
    const int r = gpu_sync_reason_current();
    if (r >= 0 && r < GPU_SYNC_REASON_COUNT) ++h->reason_syncs[r];
}

bool ensure_vram_manager(char * err, size_t err_cap) {
    sm::VramManager * vm = gpu_get_vram_manager();
    if (vm == nullptr) {
        if (err && err_cap)
            std::snprintf(err, err_cap,
                          "no VramManager injected; EngineRuntime must call gpu_set_vram_manager() "
                          "(standalone tests may link tests/gpu_test_vram_lane.cpp)");
        return false;
    }
    if (vm->initialized()) {
        sm::Stats vs;
        vm->stats(&vs);
        std::fprintf(stderr, "[vram] using initialised VramManager: pools=%zu "
                             "pool_total=%zu B used=%zu B live_leases=%u\n",
                     vs.pools.size(), vs.pool_total_bytes, vs.used_bytes, vs.live_leases);
        return true;
    }
    if (err && err_cap)
        std::snprintf(err, err_cap, "injected VramManager is not initialised");
    return false;
}

}  // namespace

// Injection point declared in gpu_vram_inject.hpp (W5 / EngineRuntime).
void gpu_set_vram_manager(sm::VramManager * vm) { s_injected_vram = vm; }
sm::VramManager * gpu_get_vram_manager() {
    if (s_injected_vram != nullptr) return s_injected_vram;
    return si_gpu_test_lane_manager != nullptr ? si_gpu_test_lane_manager() : nullptr;
}

// Internal stats hook used by gpu_matmul_ops.cpp (compiled by g++ and cannot
// see the GpuHandle definition).  One compute_ops count per successful matmul /
// grouped / marker enqueue.
void gpu_w1_note_compute_enqueue(GpuHandle * h) {
    if (h) ++h->stats.compute_ops;
}

GpuHandle * gpu_create_hip(char * err, size_t err_cap) {
    // The helper runtime initialises the default device (device 0) on its first
    // resource call; the MI50 is the sole GPU in the target host.
    if (!ensure_vram_manager(err, err_cap)) return nullptr;

    GpuHandle * h = new GpuHandle();
    if (si_hip_gfx906_stream_create(&h->compute_stream, 1) != 0) {
        if (err && err_cap) std::snprintf(err, err_cap, "compute stream create failed");
        delete h;
        return nullptr;
    }
    // Dedicated non-blocking copy stream for async H2D/D2H (weight prefetch,
    // expert slots, KV page fills); never serializes with compute.
    if (si_hip_gfx906_stream_create(&h->copy_stream, 1) != 0)
        h->copy_stream = nullptr;

    // W7-01: pre-create a bounded event pool so steady-state assignment /
    // slot-map / download fences reuse handles instead of create+destroy per
    // boundary.  SI_EVENT_POOL_SIZE overrides (0 disables preallocation; the
    // pool still grows on demand and recycles completed handles).
    int pool_size = 64;
    if (const char * env = std::getenv("SI_EVENT_POOL_SIZE")) {
        const int v = std::atoi(env);
        if (v >= 0 && v <= 4096) pool_size = v;
    }
    for (int i = 0; i < pool_size; ++i) {
        void * ev = nullptr;
        if (si_hip_gfx906_event_create(&ev, 0) == 0) {
            h->event_pool.push_back(ev);
            ++h->events_created_total;
        }
    }
    return h;
}

size_t gpu_poll_reap_ready(GpuHandle * h) {
    sm::VramManager * vm = gpu_get_vram_manager();
    if (!h || vm == nullptr) return 0;
    return vm->poll_reap([h](uint64_t event) { return gpu_event_ready(h, event); });
}

void gpu_destroy(GpuHandle * h) {
    if (!h) return;
    // Stop the H2D copy-worker pool before tearing down streams/events.
    if (h->copy_pool_init) {
        {
            std::lock_guard<std::mutex> lk(h->copy_mtx);
            h->copy_stop = true;
        }
        h->copy_cv.notify_all();
        for (auto & w : h->copy_workers)
            if (w.th.joinable()) w.th.join();
        for (auto & w : h->copy_workers)
            if (w.stream) (void)si_hip_gfx906_stream_sync(w.stream);
        for (auto & w : h->copy_workers)
            if (w.stream) (void)si_hip_gfx906_stream_destroy(w.stream);
        h->copy_workers.clear();
        if (h->copy_fence_ev) {
            (void)si_hip_gfx906_event_destroy(h->copy_fence_ev);
            h->copy_fence_ev = nullptr;
        }
    }
    // Drain both streams before releasing leases.  The fence-aware poll below
    // still queries event completion; this makes shutdown deterministic without
    // bypassing the VramManager fence contract.
    if (h->compute_stream) (void)si_hip_gfx906_stream_sync(h->compute_stream);
    if (h->copy_stream) (void)si_hip_gfx906_stream_sync(h->copy_stream);

    // Release any leases still tracked by this handle (user buffers, workspace,
    // MoE scratch).  Streams are drained above, but reap through the same
    // event-ready predicate used by allocation-pressure paths.
    sm::VramManager * vm = gpu_get_vram_manager();
    if (vm != nullptr) {
        for (auto & kv : h->leases) vm->release(kv.second.id);
        gpu_poll_reap_ready(h);
        vm->reap_all();
    }
    h->leases.clear();
    h->moe_scratch = nullptr;
    h->moe_scratch_cap = 0;

    for (auto & kv : h->events) (void)si_hip_gfx906_event_destroy(kv.second);
    h->events.clear();
    h->stream_waited.clear();
    // Streams are drained above, so every parked (completed) pool event is
    // safe to destroy.
    for (void * ev : h->event_pool) (void)si_hip_gfx906_event_destroy(ev);
    h->event_pool.clear();

    if (h->copy_stream) (void)si_hip_gfx906_stream_destroy(h->copy_stream);
    if (h->compute_stream) (void)si_hip_gfx906_stream_destroy(h->compute_stream);
    delete h;
}

void * gpu_compute_stream(GpuHandle * h) { return h ? h->compute_stream : nullptr; }
void * gpu_copy_stream(GpuHandle * h) { return h ? h->copy_stream : nullptr; }

bool gpu_compute_sync(GpuHandle * h) {
    if (!h) return false;
    note_host_sync(h);
    return si_hip_gfx906_stream_sync(h->compute_stream) == 0;
}

bool gpu_copy_sync(GpuHandle * h) {
    if (!h || !h->copy_stream) return h != nullptr;
    note_host_sync(h);
    return si_hip_gfx906_stream_sync(h->copy_stream) == 0;
}

// Lease-backed allocation for a specific Purpose (workspace arena).  When
// pool_name is supplied, bind to that named formal pool; otherwise use the
// manager's first pool matching purpose.
static void * alloc_lease_purpose(GpuHandle * h, size_t nbytes, sm::Purpose purpose,
                                  const char * pool_name = nullptr) {
    if (!h || nbytes == 0) return nullptr;
    sm::VramManager * vm = gpu_get_vram_manager();
    if (vm == nullptr) return nullptr;

    auto allocate = [&](uint64_t & lease_id) -> bool {
        if (pool_name != nullptr) {
            const int pool_index = vm->find_pool(pool_name);
            if (pool_index < 0) return false;
            lease_id = vm->alloc_in_pool(static_cast<uint32_t>(pool_index),
                                         sm::Owner::DeviceBackend, purpose,
                                         0, nbytes, 256);
        } else {
            lease_id = vm->alloc(sm::Owner::DeviceBackend, purpose, 0, nbytes, 256);
        }
        return lease_id != 0;
    };

    uint64_t lease_id = 0;
    if (!allocate(lease_id)) {
        // Reclaim only fence-ready retired leases on allocation pressure.
        // Passing nullptr would treat a pending W4 copy/compute fence as ready
        // and could recycle memory still used by an in-flight kernel.
        gpu_poll_reap_ready(h);
        (void)allocate(lease_id);
    }
    if (lease_id == 0) return nullptr;
    sm::Lease lease;
    if (!vm->lease_info(lease_id, &lease) || lease.ptr == nullptr) {
        vm->release(lease_id);
        gpu_poll_reap_ready(h);
        return nullptr;
    }
    account_alloc(h, lease.ptr, lease_id, lease.bytes);
    return lease.ptr;
}

void * gpu_alloc(GpuHandle * h, size_t nbytes) {
    if (!h || nbytes == 0) return nullptr;
    // Production compatibility allocations use formal activation workspace /
    // upload-staging pools.  The memory test lane owns its separate test-only
    // purpose and is intentionally absent from the engine/plugin lane.
    // The ModelSpec plan also creates a small general workspace pool.  The
    // named w5_compat_scratch arena is the production compatibility lane for
    // the current host-staging runner; both are formal WorkspaceActivations
    // pools.  UploadStaging is the final formal fallback.
    void * dev = alloc_lease_purpose(h, nbytes, sm::Purpose::WorkspaceActivations,
                                     "w5_compat_scratch");
    if (dev == nullptr)
        dev = alloc_lease_purpose(h, nbytes, sm::Purpose::WorkspaceActivations);
    if (dev == nullptr)
        dev = alloc_lease_purpose(h, nbytes, sm::Purpose::UploadStaging);
    return dev;
}

void gpu_free(GpuHandle * h, void * dev, size_t nbytes) {
    if (!h || !dev) return;
    auto it = h->leases.find(dev);
    if (it == h->leases.end()) return;
    const uint64_t lease_id = it->second.id;
    const size_t bytes = it->second.bytes;
    (void)nbytes;  // the lease records the authoritative size
    sm::VramManager * vm = gpu_get_vram_manager();
    if (vm == nullptr) return;
    // Compatibility callers are synchronous and have drained the stream.  The
    // retired lease is reclaimed on the next allocation-pressure retry or by
    // EngineRuntime::poll(); fence-aware W4/W5 paths use release_after(fence).
    vm->release(lease_id);
    if (h->stats.device_bytes_live >= bytes) h->stats.device_bytes_live -= bytes;
    else h->stats.device_bytes_live = 0;
    h->leases.erase(it);
}

void * gpu_upload(GpuHandle * h, const void * host, size_t nbytes) {
    if (!h || !host || nbytes == 0) return nullptr;
    // Immutable uploaded weights prefer the StaticWeights pool.  Test lanes
    // and plans without that pool fall back to the compatibility arena.
    void * dev = alloc_lease_purpose(h, nbytes, sm::Purpose::StaticWeights);
    if (!dev) dev = gpu_alloc(h, nbytes);
    if (!dev) return nullptr;
    if (si_hip_gfx906_mem_h2d(dev, host, nbytes, nullptr) != 0) {
        gpu_free(h, dev, nbytes);
        return nullptr;
    }
    h->stats.h2d_bytes += nbytes;
    ++h->stats.copy_ops;
    ++h->stats.upload_count;
    return dev;
}

bool gpu_h2d_sync(GpuHandle * h, void * dst_dev, const void * src_host, size_t nbytes) {
    if (!h || !dst_dev || !src_host || nbytes == 0) return false;
    // Order against prior compute work that may read/write dst_dev.
    note_host_sync(h);
    if (si_hip_gfx906_stream_sync(h->compute_stream) != 0) return false;
    if (si_hip_gfx906_mem_h2d(dst_dev, src_host, nbytes, nullptr) != 0) return false;
    h->stats.h2d_bytes += nbytes;
    ++h->stats.copy_ops;
    return true;
}

bool gpu_d2h_sync(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes) {
    if (!h || !dst_host || !src_dev || nbytes == 0) return false;
    note_host_sync(h);
    if (si_hip_gfx906_stream_sync(h->compute_stream) != 0) return false;
    if (si_hip_gfx906_mem_d2h(dst_host, src_dev, nbytes, nullptr) != 0) return false;
    h->stats.d2h_bytes += nbytes;
    ++h->stats.copy_ops;
    return true;
}

bool gpu_d2d_sync(GpuHandle * h, void * dst_dev, const void * src_dev, size_t nbytes) {
    if (!h || !dst_dev || !src_dev || nbytes == 0) return false;
    note_host_sync(h);
    if (si_hip_gfx906_stream_sync(h->compute_stream) != 0) return false;
    if (si_hip_gfx906_mem_d2d(dst_dev, src_dev, nbytes, nullptr) != 0) return false;
    ++h->stats.copy_ops;
    return true;
}

static void * acquire_event_handle(GpuHandle * h) {
    if (!h) return nullptr;
    if (!h->event_pool.empty()) {
        void * ev = h->event_pool.back();
        h->event_pool.pop_back();
        ++h->events_reused_total;
        return ev;
    }
    void * ev = nullptr;
    if (si_hip_gfx906_event_create(&ev, 0) != 0) return nullptr;
    ++h->events_created_total;
    return ev;
}

static uint64_t record_event_on(GpuHandle * h, void * stream) {
    if (!h || !stream) return 0;
    void * ev = nullptr;
    // W7-01: reuse a parked completed handle when available; otherwise create.
    if (!h->event_pool.empty()) {
        ev = h->event_pool.back();
        h->event_pool.pop_back();
        ++h->events_reused_total;
    } else {
        if (si_hip_gfx906_event_create(&ev, 0) != 0) return 0;
        ++h->events_created_total;
    }
    if (si_hip_gfx906_event_record(ev, stream) != 0) {
        (void)si_hip_gfx906_event_destroy(ev);
        return 0;
    }
    const uint64_t id = h->next_event++;
    h->events.emplace(id, ev);
    h->stats.events_live = h->events.size();
    return id;
}

int gpu_host_register(void * host_ptr, size_t bytes) {
    return si_hip_gfx906_mem_host_register(host_ptr, bytes);
}

bool gpu_host_unregister(void * host_ptr) {
    return si_hip_gfx906_mem_host_unregister(host_ptr) == 0;
}

uint64_t gpu_h2d_async(GpuHandle * h, void * dst_dev, const void * src_host, size_t nbytes) {
    if (!h || !dst_dev || !src_host || nbytes == 0) return 0;
    if (!h->copy_stream) {
        if (si_hip_gfx906_mem_h2d(dst_dev, src_host, nbytes, nullptr) != 0) return 0;
        h->stats.h2d_bytes += nbytes;
        ++h->stats.copy_ops;
        return record_event_on(h, h->compute_stream);
    }
    if (si_hip_gfx906_mem_h2d(dst_dev, src_host, nbytes, h->copy_stream) != 0) return 0;
    h->stats.h2d_bytes += nbytes;
    ++h->stats.copy_ops;
    return record_event_on(h, h->copy_stream);
}

bool gpu_h2d_async_batch(GpuHandle * h, int count, void * const * dst_dev,
                         const void * const * src_host, const size_t * nbytes,
                         uint64_t * out_events) {
    if (!h || count <= 0 || count > 8 || !dst_dev || !src_host || !nbytes ||
        !out_events)
        return false;
    for (int i = 0; i < count; ++i) out_events[i] = 0;

    auto sequential = [&]() {
        for (int i = 0; i < count; ++i) {
            out_events[i] = gpu_h2d_async(h, dst_dev[i], src_host[i], nbytes[i]);
            if (!out_events[i]) {
                for (int j = 0; j < i; ++j) gpu_event_release(h, out_events[j]);
                for (int j = 0; j <= i; ++j) out_events[j] = 0;
                return false;
            }
        }
        return true;
    };
    if (!h->copy_stream) return sequential();
    for (int i = 0; i < count; ++i) {
        if (!dst_dev[i] || !src_host[i] || nbytes[i] == 0) return false;
    }

    ensure_copy_workers(h);
    if (h->copy_workers.empty()) return sequential();
    // Fail closed: order the worker copies after everything already enqueued
    // on the canonical copy_stream (eviction compute-fence waits etc.).  If the
    // fence cannot be recorded, fall back to the sequential copy_stream path
    // instead of running unordered worker copies.
    if (!h->copy_fence_ev ||
        si_hip_gfx906_event_record(h->copy_fence_ev, h->copy_stream) != 0)
        return sequential();

    CopyBatch batch;
    batch.pending = count;
    uint64_t ids[8] = {};
    void * evs[8] = {};
    for (int i = 0; i < count; ++i) {
        void * ev = acquire_event_handle(h);
        if (!ev) {
            for (int j = 0; j < i; ++j) gpu_event_release(h, ids[j]);
            return false;
        }
        const uint64_t id = h->next_event++;
        h->events.emplace(id, ev);
        h->stats.events_live = h->events.size();
        evs[i] = ev;
        ids[i] = id;
    }
    {
        std::lock_guard<std::mutex> lk(h->copy_mtx);
        for (int i = 0; i < count; ++i) {
            CopyJob job;
            job.dst = dst_dev[i];
            job.src = src_host[i];
            job.nbytes = nbytes[i];
            job.ev = evs[i];
            job.idx = i;
            job.batch = &batch;
            h->copy_queue.push_back(job);
        }
        h->copy_cv.notify_all();
    }
    {
        std::unique_lock<std::mutex> lk(batch.m);
        batch.cv.wait(lk, [&batch] { return batch.pending == 0; });
    }
    bool all_ok = true;
    for (int i = 0; i < count; ++i)
        if (!batch.ok[i]) all_ok = false;
    if (!all_ok) {
        for (int i = 0; i < count; ++i) gpu_event_release(h, ids[i]);
        return false;
    }
    for (int i = 0; i < count; ++i) {
        out_events[i] = ids[i];
        h->stats.h2d_bytes += nbytes[i];
        ++h->stats.copy_ops;
    }
    return true;
}

uint64_t gpu_d2h_async(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes, void * stream_override) {
    if (!h || !dst_host || !src_dev || nbytes == 0) return 0;
    void * st = stream_override ? stream_override : h->copy_stream;
    if (!st) {
        if (si_hip_gfx906_mem_d2h(dst_host, src_dev, nbytes, nullptr) != 0) return 0;
        h->stats.d2h_bytes += nbytes;
        ++h->stats.copy_ops;
        return record_event_on(h, h->compute_stream);
    }
    // Default path: caller orders copy after compute via gpu_event_wait_copy(marker).
    if (si_hip_gfx906_mem_d2h(dst_host, src_dev, nbytes, st) != 0) return 0;
    h->stats.d2h_bytes += nbytes;
    ++h->stats.copy_ops;
    return record_event_on(h, st);
}

uint64_t gpu_d2d_async(GpuHandle * h, void * dst_dev, const void * src_dev, size_t nbytes) {
    if (!h || !dst_dev || !src_dev || nbytes == 0) return 0;
    if (!h->copy_stream) {
        if (si_hip_gfx906_mem_d2d(dst_dev, src_dev, nbytes, nullptr) != 0) return 0;
        ++h->stats.copy_ops;
        return record_event_on(h, h->compute_stream);
    }
    if (si_hip_gfx906_mem_d2d(dst_dev, src_dev, nbytes, h->copy_stream) != 0) return 0;
    ++h->stats.copy_ops;
    return record_event_on(h, h->copy_stream);
}

uint64_t gpu_compute_marker(GpuHandle * h) {
    if (!h) return 0;
    ++h->stats.compute_ops;
    return record_event_on(h, h->compute_stream);
}

bool gpu_event_wait_compute(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    if (si_hip_gfx906_stream_wait_event(h->compute_stream, it->second) != 0)
        return false;
    h->stream_waited.insert(it->second);
    return true;
}

bool gpu_event_wait_copy(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0 || !h->copy_stream) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    if (si_hip_gfx906_stream_wait_event(h->copy_stream, it->second) != 0)
        return false;
    // A copy-stream wait (e.g. downloadSync ordering the D2H after a compute
    // marker, or the Stage-3 fenced slot_map flush) also references the handle;
    // never recycle it while that dependency may be pending.
    h->stream_waited.insert(it->second);
    return true;
}

bool gpu_event_ready(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    return si_hip_gfx906_event_query(it->second) == 1;
}

bool gpu_event_sync(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    note_host_sync(h);
    return si_hip_gfx906_event_sync(it->second) == 0;
}

void gpu_event_release(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return;
    void * hip_ev = it->second;
    h->events.erase(it);
    h->stats.events_live = h->events.size();
    const bool was_stream_waited = h->stream_waited.erase(hip_ev) > 0;
    // W7-01: recycle only a completed handle that no stream wait references.
    // An in-flight event is destroyed (hipEventDestroy is deferred by the
    // runtime); an event used as a compute- or copy-stream wait dependency is
    // never pooled, to avoid re-recording it while a pending wait may still
    // reference the handle.  The batched D2H download events are only recorded
    // and host-observed (stream FIFO completion via the final event), so they
    // remain pool candidates once query()==1.
    if (!was_stream_waited && si_hip_gfx906_event_query(hip_ev) == 1) {
        h->event_pool.push_back(hip_ev);
    } else {
        (void)si_hip_gfx906_event_destroy(hip_ev);
    }
}

// W7-01: reason + pool telemetry (definitions require the complete GpuHandle).
void gpu_sync_reason_snapshot(const GpuHandle * h, uint64_t * out, int n) {
    if (!out || n <= 0) return;
    for (int i = 0; i < n; ++i)
        out[i] = (h && i < GPU_SYNC_REASON_COUNT) ? h->reason_syncs[i] : 0;
}

uint64_t gpu_event_pool_created(const GpuHandle * h) {
    return h ? h->events_created_total : 0;
}

uint64_t gpu_event_pool_reused(const GpuHandle * h) {
    return h ? h->events_reused_total : 0;
}

uint64_t gpu_event_pool_free(const GpuHandle * h) {
    return h ? static_cast<uint64_t>(h->event_pool.size()) : 0;
}

GpuWorkspace * gpu_workspace_create(GpuHandle * h, size_t bytes) {
    if (!h || bytes == 0) return nullptr;
    // The workspace bump arena is a sub-range of a WorkspaceActivations lease.
    uint8_t * base = static_cast<uint8_t *>(
        alloc_lease_purpose(h, bytes, sm::Purpose::WorkspaceActivations));
    if (!base) return nullptr;
    GpuWorkspace * ws = new GpuWorkspace();
    ws->h = h;
    ws->base = base;
    ws->cap = bytes;
    ws->used = 0;
    return ws;
}

void gpu_workspace_reset(GpuWorkspace * ws) {
    if (ws) ws->used = 0;
}

void * gpu_workspace_alloc(GpuWorkspace * ws, size_t nbytes) {
    if (!ws || nbytes == 0) return nullptr;
    const size_t off = (ws->used + 255u) & ~size_t(255u);
    if (off > ws->cap || nbytes > ws->cap - off) return nullptr;
    ws->used = off + nbytes;
    return ws->base + off;
}

size_t gpu_workspace_capacity(const GpuWorkspace * ws) { return ws ? ws->cap : 0; }
size_t gpu_workspace_used(const GpuWorkspace * ws) { return ws ? ws->used : 0; }

void gpu_workspace_destroy(GpuWorkspace * ws) {
    if (!ws) return;
    gpu_free(ws->h, ws->base, ws->cap);
    delete ws;
}

// ---------------------------------------------------------------------------
// Grouped MoE expert GEMM (slot-pool layout from gpu.hpp)
// ---------------------------------------------------------------------------

bool gpu_moe_grouped(GpuHandle * h, const GpuMoeGroupedArgs & args) {
    if (!h || !h->compute_stream) return false;
    if (args.gate_slots == nullptr || args.up_slots == nullptr || args.down_slots == nullptr ||
        args.slot_map == nullptr || args.token_experts == nullptr || args.token_weights == nullptr ||
        args.x == nullptr || args.out == nullptr) {
        return false;
    }
    if (args.n_tokens <= 0 || args.top_k <= 0 || args.n_slots <= 0 || args.n_experts <= 0 ||
        args.hidden <= 0 || args.ff <= 0) {
        return false;
    }
    const int down_type = args.down_w_type > 0 ? args.down_w_type : args.w_type;
    if (args.w_type != 8 && args.w_type != 12 && args.w_type != 13 && args.w_type != 14)
        return false;
    if (down_type != 8 && down_type != 12 && down_type != 13 && down_type != 14)
        return false;

    // Strict GGUF layout validation: stride = quant_row_bytes(cols) * rows.
    size_t rb_gu = 0, rb_d = 0;
    try {
        rb_gu = type_row_bytes(static_cast<GgufType>(args.w_type), static_cast<size_t>(args.hidden));
        rb_d = type_row_bytes(static_cast<GgufType>(down_type), static_cast<size_t>(args.ff));
    } catch (...) {
        return false;
    }
    const size_t expect_gu = static_cast<size_t>(args.ff) * rb_gu;
    const size_t expect_d = static_cast<size_t>(args.hidden) * rb_d;
    if (args.slot_stride_gate_up != expect_gu || args.slot_stride_down != expect_d)
        return false;

    // Small per-assignment h[ff] scratch for the row-parallel grouped-MoE
    // path.  The backend falls back to the fused one-block kernel if this is
    // absent; the engine always supplies it so decode top-k assignments get a
    // grid covering all CUs instead of one block per assignment.
    SiGfxMoeGroupedArgs a{};
    a.gate_slots = args.gate_slots;
    a.up_slots = args.up_slots;
    a.down_slots = args.down_slots;
    a.slot_map = args.slot_map;
    a.token_experts = args.token_experts;
    a.token_weights = args.token_weights;
    a.w_type = args.w_type;
    a.down_w_type = down_type;
    a.n_tokens = args.n_tokens;
    a.top_k = args.top_k;
    a.n_slots = args.n_slots;
    a.n_experts = args.n_experts;
    a.hidden = args.hidden;
    a.ff = args.ff;
    a.slot_stride_gate_up = args.slot_stride_gate_up;
    a.slot_stride_down = args.slot_stride_down;
    a.x = args.x;
    a.out = args.out;

    const size_t h_bytes = static_cast<size_t>(args.ff) * sizeof(float);
    const size_t need = static_cast<size_t>(args.n_tokens) * args.top_k * h_bytes;
    if (need > h->moe_scratch_cap) {
        if (h->moe_scratch) {
            gpu_free(h, h->moe_scratch, h->moe_scratch_cap);
            h->moe_scratch = nullptr;
            h->moe_scratch_cap = 0;
        }
        void * p = gpu_alloc(h, need);
        if (!p) return false;
        h->moe_scratch = p;
        h->moe_scratch_cap = need;
    }
    a.scratch = h->moe_scratch;
    a.scratch_bytes = h->moe_scratch_cap;

    // The MoE kernel atomically accumulates into out; zero it on the same
    // compute stream before launch (stream ordering makes this race-free).
    const size_t out_bytes =
        static_cast<size_t>(args.n_tokens) * static_cast<size_t>(args.hidden) * sizeof(float);
    if (si_hip_gfx906_mem_memset(args.out, 0, out_bytes, h->compute_stream) != 0)
        return false;

    const int rc = si_hip_gfx906_moe_grouped_on_stream(h->compute_stream, &a);
    if (rc != 0) return false;
    ++h->stats.compute_ops;
    return true;
}

bool gpu_stats(const GpuHandle * h, GpuBackendStats * out) {
    if (!h || !out) return false;
    *out = h->stats;
    out->events_live = h->events.size();
    return true;
}

size_t gpu_bytes_used(const GpuHandle * h) { return h ? (size_t)h->stats.device_bytes_live : 0; }
int gpu_upload_count(const GpuHandle * h) { return h ? (int)h->stats.upload_count : 0; }

}  // namespace si
