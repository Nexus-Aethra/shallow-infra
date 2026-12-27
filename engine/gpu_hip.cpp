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

#include "quant.hpp"
#include "gpu_vram_inject.hpp"
#include "shallow_infra/memory/vram_manager.hpp"
#include "gfx906_moe_grouped_abi.h"
#include "gfx906_memory_abi.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>

namespace si {

namespace sm = ::si::memory;

// Pointer -> VramManager lease.  The manager owns physical memory; this map
// only lets gpu_free / gpu_destroy find the lease id and authoritative size.
struct LeaseRef {
    uint64_t id = 0;
    size_t bytes = 0;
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
};

struct GpuWorkspace {
    GpuHandle * h = nullptr;
    uint8_t * base = nullptr;
    size_t cap = 0;
    size_t used = 0;
};

namespace {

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
    if (h) ++h->stats.host_syncs;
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
    return h;
}

size_t gpu_poll_reap_ready(GpuHandle * h) {
    sm::VramManager * vm = gpu_get_vram_manager();
    if (!h || vm == nullptr) return 0;
    return vm->poll_reap([h](uint64_t event) { return gpu_event_ready(h, event); });
}

void gpu_destroy(GpuHandle * h) {
    if (!h) return;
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

static uint64_t record_event_on(GpuHandle * h, void * stream) {
    if (!h || !stream) return 0;
    void * ev = nullptr;
    if (si_hip_gfx906_event_create(&ev, 0) != 0) return 0;
    if (si_hip_gfx906_event_record(ev, stream) != 0) {
        (void)si_hip_gfx906_event_destroy(ev);
        return 0;
    }
    const uint64_t id = h->next_event++;
    h->events.emplace(id, ev);
    h->stats.events_live = h->events.size();
    return id;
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

uint64_t gpu_d2h_async(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes) {
    if (!h || !dst_host || !src_dev || nbytes == 0) return 0;
    if (!h->copy_stream) {
        if (si_hip_gfx906_mem_d2h(dst_host, src_dev, nbytes, nullptr) != 0) return 0;
        h->stats.d2h_bytes += nbytes;
        ++h->stats.copy_ops;
        return record_event_on(h, h->compute_stream);
    }
    // Caller orders this copy after compute via gpu_event_wait_copy(marker).
    if (si_hip_gfx906_mem_d2h(dst_host, src_dev, nbytes, h->copy_stream) != 0) return 0;
    h->stats.d2h_bytes += nbytes;
    ++h->stats.copy_ops;
    return record_event_on(h, h->copy_stream);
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
    return si_hip_gfx906_stream_wait_event(h->compute_stream, it->second) == 0;
}

bool gpu_event_wait_copy(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0 || !h->copy_stream) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    return si_hip_gfx906_stream_wait_event(h->copy_stream, it->second) == 0;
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
    (void)si_hip_gfx906_event_destroy(it->second);
    h->events.erase(it);
    h->stats.events_live = h->events.size();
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

    // Large-ff fallback scratch (per-assignment h[ff] vectors).  The common
    // case (ff*4 <= 32 KiB) uses dynamic shared memory inside the kernel.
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

    const size_t lds_bytes = static_cast<size_t>(args.ff) * sizeof(float);
    if (lds_bytes > 32u * 1024u) {
        const size_t need = static_cast<size_t>(args.n_tokens) * args.top_k * lds_bytes;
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
    }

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
