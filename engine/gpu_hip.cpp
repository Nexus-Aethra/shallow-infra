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
//     manager and injects it via gpu_set_vram_manager().  Until W5 wires that,
//     this TU uses a file-static default instance and self-initialises it with
//     a minimal 16 GB-basis plan on first gpu_create_hip().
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
    // per-block shared-memory budget.  A TestScratch lease registered in `leases`
    // for accounting and cleanup.  All use is stream-ordered on compute_stream.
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

constexpr size_t kGiB = 1024ull * 1024 * 1024;
// Corrected 16 GB-card conservative usable cap: 15.493 GiB.  The queried free
// value is capped by this number so an over-reported driver cannot blow the
// budget; the physical total is always taken from the backend memory_info().
constexpr size_t kVramUsableCapBytes = 15ull * kGiB + (493ull * kGiB) / 1000ull;  // 16,635,482,079
constexpr size_t kVramReserveBytes = 256ull * 1024 * 1024;                          // 256 MiB
// Minimal W1 test-lane pools (far below the 4 GiB test ceiling; measured W1
// handle peak is ~102 MiB).  W5 replaces this with the full ModelSpec plan.
constexpr size_t kTestScratchPoolBytes = 1024ull * 1024 * 1024;                     // 1 GiB
constexpr size_t kWorkspacePoolBytes = 128ull * 1024 * 1024;                        // 128 MiB

// Default manager for the W1 unit/test lane (W5 injects an engine-owned one).
sm::VramManager s_default_vram;
sm::VramManager * s_injected_vram = nullptr;

inline void account_alloc(GpuHandle * h, void * ptr, uint64_t lease_id, size_t bytes) {
    h->leases.emplace(ptr, LeaseRef{lease_id, bytes});
    h->stats.device_bytes_live += bytes;
    if (h->stats.device_bytes_live > h->stats.device_bytes_peak)
        h->stats.device_bytes_peak = h->stats.device_bytes_live;
}

inline void note_host_sync(GpuHandle * h) {
    if (h) ++h->stats.host_syncs;
}

// Initialise the manager with a minimal 16 GB-basis plan when the host has not
// already done so (W1 unit/test lane).  W5 startup calls init() with the full
// ModelSpec-derived plan first (or injects an initialised manager); then this
// is a no-op and gpu_create_hip never re-initialises or shuts the manager down.
bool ensure_vram_manager(char * err, size_t err_cap) {
    sm::VramManager & vm = *gpu_get_vram_manager();
    if (vm.initialized()) {
        sm::Stats vs;
        vm.stats(&vs);
        std::printf("[vram] using externally initialised VramManager: pools=%zu "
                    "pool_total=%zu B used=%zu B live_leases=%u\n",
                    vs.pools.size(), vs.pool_total_bytes, vs.used_bytes, vs.live_leases);
        return true;
    }

    auto * backend = reinterpret_cast<sm::IMemoryBackend *>(si_hip_gfx906_memory_backend());
    if (backend == nullptr) {
        if (err && err_cap) std::snprintf(err, err_cap, "si_hip_gfx906_memory_backend() returned null");
        return false;
    }

    sm::MemoryInfo mi;
    if (!backend->memory_info(&mi)) {
        if (err && err_cap) std::snprintf(err, err_cap, "IMemoryBackend::memory_info failed");
        return false;
    }
    const size_t free_bytes = mi.free_bytes;
    const size_t total_bytes = mi.total_bytes;

    const size_t capped_free =
        free_bytes < kVramUsableCapBytes ? free_bytes : kVramUsableCapBytes;
    const size_t usable_bytes =
        capped_free > kVramReserveBytes ? capped_free - kVramReserveBytes : 0;
    if (usable_bytes == 0) {
        if (err && err_cap)
            std::snprintf(err, err_cap, "VramManager usable budget computed as 0");
        return false;
    }

    sm::BudgetPlan plan;
    plan.usable_bytes = usable_bytes;
    plan.reserve_bytes = kVramReserveBytes;

    sm::PoolSpec scratch;
    scratch.name = "w1_test_scratch";
    scratch.purpose = sm::Purpose::TestScratch;
    scratch.kind = sm::PoolKind::Arena;
    scratch.bytes = kTestScratchPoolBytes;
    scratch.alignment = 256;
    plan.pools.push_back(scratch);

    sm::PoolSpec workspace;
    workspace.name = "w1_workspace_activations";
    workspace.purpose = sm::Purpose::WorkspaceActivations;
    workspace.kind = sm::PoolKind::Arena;
    workspace.bytes = kWorkspacePoolBytes;
    workspace.alignment = 256;
    plan.pools.push_back(workspace);

    std::string verr;
    if (!vm.init(plan, backend, &verr)) {
        if (err && err_cap) std::snprintf(err, err_cap, "VramManager init failed: %s", verr.c_str());
        return false;
    }

    sm::Stats vs;
    vm.stats(&vs);
    std::printf("[vram] self-init minimal plan (16 GB / 15.493 GiB basis): "
                "backend=%s total=%zu B (%.3f GiB) free=%zu B (%.3f GiB) cap=%.3f GiB "
                "reserve=%zu B usable=%zu B\n",
                backend->name(), total_bytes, total_bytes / 1073741824.0,
                free_bytes, free_bytes / 1073741824.0,
                kVramUsableCapBytes / 1073741824.0,
                kVramReserveBytes, usable_bytes);
    for (const sm::PoolStats & ps : vs.pools) {
        std::printf("[vram]   pool %-26s purpose=%u kind=%u capacity=%zu B (%.3f MiB)\n",
                    ps.name.c_str(), static_cast<unsigned>(ps.purpose),
                    static_cast<unsigned>(ps.kind), ps.capacity_bytes,
                    ps.capacity_bytes / 1048576.0);
    }
    return true;
}

}  // namespace

// Injection point declared in gpu_vram_inject.hpp (W5 / EngineRuntime).
void gpu_set_vram_manager(sm::VramManager * vm) { s_injected_vram = vm; }
sm::VramManager * gpu_get_vram_manager() {
    return s_injected_vram != nullptr ? s_injected_vram : &s_default_vram;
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

void gpu_destroy(GpuHandle * h) {
    if (!h) return;
    // Best-effort drain so in-flight work does not touch freed leases.
    if (h->compute_stream) (void)si_hip_gfx906_stream_sync(h->compute_stream);
    if (h->copy_stream) (void)si_hip_gfx906_stream_sync(h->copy_stream);
    for (auto & kv : h->events) (void)si_hip_gfx906_event_destroy(kv.second);
    h->events.clear();

    // Release any leases still tracked by this handle (user buffers, workspace,
    // MoE scratch).  Streams are drained above, so immediate reap is safe.
    // The process/engine-owned VramManager itself is NOT shut down here: W5 owns
    // its lifetime and other handles may still be alive.
    sm::VramManager & vm = *gpu_get_vram_manager();
    for (auto & kv : h->leases) vm.release(kv.second.id);
    vm.reap_all();
    h->leases.clear();
    h->moe_scratch = nullptr;
    h->moe_scratch_cap = 0;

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

// Lease-backed allocation for a specific Purpose (workspace arena).
static void * alloc_lease_purpose(GpuHandle * h, size_t nbytes, sm::Purpose purpose) {
    if (!h || nbytes == 0) return nullptr;
    sm::VramManager & vm = *gpu_get_vram_manager();
    const uint64_t lease_id =
        vm.alloc(sm::Owner::DeviceBackend, purpose, 0, nbytes, 256);
    if (lease_id == 0) return nullptr;
    sm::Lease lease;
    if (!vm.lease_info(lease_id, &lease) || lease.ptr == nullptr) {
        vm.release(lease_id);
        vm.reap_all();
        return nullptr;
    }
    account_alloc(h, lease.ptr, lease_id, lease.bytes);
    return lease.ptr;
}

void * gpu_alloc(GpuHandle * h, size_t nbytes) {
    if (!h || nbytes == 0) return nullptr;
    // Compatibility/test lane: every gpu_alloc buffer is a TestScratch lease
    // from the VramManager (no direct physical allocation here).
    sm::VramManager & vm = *gpu_get_vram_manager();
    const uint64_t lease_id =
        vm.alloc(sm::Owner::DeviceBackend, sm::Purpose::TestScratch, 0, nbytes, 256);
    if (lease_id == 0) return nullptr;
    sm::Lease lease;
    if (!vm.lease_info(lease_id, &lease) || lease.ptr == nullptr) {
        vm.release(lease_id);
        vm.reap_all();
        return nullptr;
    }
    account_alloc(h, lease.ptr, lease_id, lease.bytes);
    return lease.ptr;
}

void gpu_free(GpuHandle * h, void * dev, size_t nbytes) {
    if (!h || !dev) return;
    auto it = h->leases.find(dev);
    if (it == h->leases.end()) return;
    const uint64_t lease_id = it->second.id;
    const size_t bytes = it->second.bytes;
    (void)nbytes;  // the lease records the authoritative size
    sm::VramManager & vm = *gpu_get_vram_manager();
    vm.release(lease_id);
    // Compatibility lane reclaims immediately: W1 callers synchronize the
    // compute stream before freeing, and gpu_destroy drains both streams first.
    // Hot-path W5 code should instead use release_after(fence) + poll_reap.
    vm.reap_all();
    if (h->stats.device_bytes_live >= bytes) h->stats.device_bytes_live -= bytes;
    else h->stats.device_bytes_live = 0;
    h->leases.erase(it);
}

void * gpu_upload(GpuHandle * h, const void * host, size_t nbytes) {
    if (!h || !host || nbytes == 0) return nullptr;
    // Allocate the device buffer through the lease lane, then copy.
    void * dev = gpu_alloc(h, nbytes);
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
    if (args.w_type != 8 && args.w_type != 12 && args.w_type != 13 && args.w_type != 14)
        return false;

    // Strict GGUF layout validation: stride = quant_row_bytes(cols) * rows.
    size_t rb_gu = 0, rb_d = 0;
    try {
        rb_gu = type_row_bytes(static_cast<GgufType>(args.w_type), static_cast<size_t>(args.hidden));
        rb_d = type_row_bytes(static_cast<GgufType>(args.w_type), static_cast<size_t>(args.ff));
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
