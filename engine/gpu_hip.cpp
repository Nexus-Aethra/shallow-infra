// Shallow Infra — DeviceBackend v2 implementation for the gfx906 HIP backend.
//
// W1 ownership (2026-12-27):
//   * dedicated non-blocking compute stream (every W1 kernel launch takes
//     gpu_compute_stream(h) explicitly); copy stream stays independent;
//   * lifecycle / device memory / async copies + events / workspace arena /
//     stats are maintained for real, with accurate byte and sync counters;
//   * gpu_moe_grouped is implemented here (slot-pool validation + ABI launch
//     + optional large-ff scratch);
//   * gpu_matmul lives in gpu_matmul_ops.cpp and calls the stream-aware GEMM
//     ABI in the gfx906 helper library.
//
// Compiled with hipcc; links the gfx906 kernel helper library
// (libshallow_infra_hip_gfx906.so).
#include "gpu.hpp"

#include "quant.hpp"
#include "gfx906_moe_grouped_abi.h"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace si {

struct GpuHandle {
    // Dedicated non-blocking compute stream.  All matmul / grouped-MoE /
    // future W2/W3 kernel launches are enqueued here with an explicit stream
    // argument; the legacy null stream is never used by package code.
    hipStream_t compute_stream = nullptr;
    // Independent non-blocking copy stream for async H2D/D2H/D2D.
    hipStream_t copy_stream = nullptr;

    uint64_t next_event = 1;
    std::unordered_map<uint64_t, hipEvent_t> events;
    std::unordered_map<void *, size_t> allocs;
    GpuBackendStats stats;

    // Growable device scratch for gpu_moe_grouped when ff*4 exceeds the
    // per-block shared-memory budget.  Registered in `allocs` for accounting
    // and cleanup.  All use is stream-ordered on compute_stream.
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

inline void note_alloc(GpuHandle * h, void * p, size_t n) {
    h->allocs[p] = n;
    h->stats.device_bytes_live += n;
    if (h->stats.device_bytes_live > h->stats.device_bytes_peak)
        h->stats.device_bytes_peak = h->stats.device_bytes_live;
}

inline void note_free(GpuHandle * h, void * p) {
    auto it = h->allocs.find(p);
    if (it == h->allocs.end()) return;
    if (h->stats.device_bytes_live >= it->second) h->stats.device_bytes_live -= it->second;
    else h->stats.device_bytes_live = 0;
    h->allocs.erase(it);
}

inline void note_host_sync(GpuHandle * h) {
    if (h) ++h->stats.host_syncs;
}

}  // namespace

// Internal stats hook used by gpu_matmul_ops.cpp (which is compiled by g++ and
// cannot see the GpuHandle definition).  One compute_ops count per successful
// matmul / grouped / marker enqueue.
void gpu_w1_note_compute_enqueue(GpuHandle * h) {
    if (h) ++h->stats.compute_ops;
}

GpuHandle * gpu_create_hip(char * err, size_t err_cap) {
    int ndev = 0;
    hipError_t e = hipGetDeviceCount(&ndev);
    if (e != hipSuccess || ndev <= 0) {
        if (err && err_cap) std::snprintf(err, err_cap, "hipGetDeviceCount failed: %s", hipGetErrorString(e));
        return nullptr;
    }
    e = hipSetDevice(0);
    if (e != hipSuccess) {
        if (err && err_cap) std::snprintf(err, err_cap, "hipSetDevice failed: %s", hipGetErrorString(e));
        return nullptr;
    }
    GpuHandle * h = new GpuHandle();
    e = hipStreamCreateWithFlags(&h->compute_stream, hipStreamNonBlocking);
    if (e != hipSuccess) {
        if (err && err_cap)
            std::snprintf(err, err_cap, "hipStreamCreate(compute) failed: %s", hipGetErrorString(e));
        delete h;
        return nullptr;
    }
    // Dedicated copy stream for async H2D/D2H (weight prefetch, expert slots,
    // KV page fills).  Non-blocking so it never serializes with compute.
    if (hipStreamCreateWithFlags(&h->copy_stream, hipStreamNonBlocking) != hipSuccess)
        h->copy_stream = nullptr;
    return h;
}

void gpu_destroy(GpuHandle * h) {
    if (!h) return;
    // Best-effort drain so in-flight work does not touch freed allocations.
    if (h->compute_stream) (void)hipStreamSynchronize(h->compute_stream);
    if (h->copy_stream) (void)hipStreamSynchronize(h->copy_stream);
    for (auto & kv : h->events) (void)hipEventDestroy(kv.second);
    h->events.clear();
    // Release any allocations still tracked (user buffers, workspace, scratch).
    for (auto & kv : h->allocs) (void)hipFree(kv.first);
    h->allocs.clear();
    h->moe_scratch = nullptr;
    h->moe_scratch_cap = 0;
    if (h->copy_stream) (void)hipStreamDestroy(h->copy_stream);
    if (h->compute_stream) (void)hipStreamDestroy(h->compute_stream);
    delete h;
}

void * gpu_compute_stream(GpuHandle * h) { return h ? (void *)h->compute_stream : nullptr; }
void * gpu_copy_stream(GpuHandle * h) { return h ? (void *)h->copy_stream : nullptr; }

bool gpu_compute_sync(GpuHandle * h) {
    if (!h) return false;
    note_host_sync(h);
    return hipStreamSynchronize(h->compute_stream) == hipSuccess;
}

bool gpu_copy_sync(GpuHandle * h) {
    if (!h || !h->copy_stream) return h != nullptr;
    note_host_sync(h);
    return hipStreamSynchronize(h->copy_stream) == hipSuccess;
}

void * gpu_alloc(GpuHandle * h, size_t nbytes) {
    if (!h || nbytes == 0) return nullptr;
    void * dev = nullptr;
    if (hipMalloc(&dev, nbytes) != hipSuccess) return nullptr;
    note_alloc(h, dev, nbytes);
    return dev;
}

void gpu_free(GpuHandle * h, void * dev, size_t nbytes) {
    if (!h || !dev) return;
    (void)nbytes;
    hipError_t e = hipFree(dev);
    if (e == hipSuccess) note_free(h, dev);
}

void * gpu_upload(GpuHandle * h, const void * host, size_t nbytes) {
    if (!h || !host || nbytes == 0) return nullptr;
    void * dev = nullptr;
    if (hipMalloc(&dev, nbytes) != hipSuccess) return nullptr;
    if (hipMemcpy(dev, host, nbytes, hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(dev);
        return nullptr;
    }
    note_alloc(h, dev, nbytes);
    h->stats.h2d_bytes += nbytes;
    ++h->stats.copy_ops;
    ++h->stats.upload_count;
    return dev;
}

bool gpu_h2d_sync(GpuHandle * h, void * dst_dev, const void * src_host, size_t nbytes) {
    if (!h || !dst_dev || !src_host || nbytes == 0) return false;
    // Order against prior compute work that may read/write dst_dev.
    note_host_sync(h);
    if (hipStreamSynchronize(h->compute_stream) != hipSuccess) return false;
    if (hipMemcpy(dst_dev, src_host, nbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
    h->stats.h2d_bytes += nbytes;
    ++h->stats.copy_ops;
    return true;
}

bool gpu_d2h_sync(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes) {
    if (!h || !dst_host || !src_dev || nbytes == 0) return false;
    note_host_sync(h);
    if (hipStreamSynchronize(h->compute_stream) != hipSuccess) return false;
    if (hipMemcpy(dst_host, src_dev, nbytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
    h->stats.d2h_bytes += nbytes;
    ++h->stats.copy_ops;
    return true;
}

bool gpu_d2d_sync(GpuHandle * h, void * dst_dev, const void * src_dev, size_t nbytes) {
    if (!h || !dst_dev || !src_dev || nbytes == 0) return false;
    note_host_sync(h);
    if (hipStreamSynchronize(h->compute_stream) != hipSuccess) return false;
    if (hipMemcpy(dst_dev, src_dev, nbytes, hipMemcpyDeviceToDevice) != hipSuccess) return false;
    ++h->stats.copy_ops;
    return true;
}

static uint64_t record_event_on(GpuHandle * h, hipStream_t stream) {
    if (!h || !stream) return 0;
    hipEvent_t ev = nullptr;
    if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) return 0;
    if (hipEventRecord(ev, stream) != hipSuccess) {
        (void)hipEventDestroy(ev);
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
        if (hipMemcpy(dst_dev, src_host, nbytes, hipMemcpyHostToDevice) != hipSuccess) return 0;
        h->stats.h2d_bytes += nbytes;
        ++h->stats.copy_ops;
        return record_event_on(h, h->compute_stream);
    }
    if (hipMemcpyAsync(dst_dev, src_host, nbytes, hipMemcpyHostToDevice, h->copy_stream) != hipSuccess)
        return 0;
    h->stats.h2d_bytes += nbytes;
    ++h->stats.copy_ops;
    return record_event_on(h, h->copy_stream);
}

uint64_t gpu_d2h_async(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes) {
    if (!h || !dst_host || !src_dev || nbytes == 0) return 0;
    if (!h->copy_stream) {
        if (hipMemcpy(dst_host, src_dev, nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
        h->stats.d2h_bytes += nbytes;
        ++h->stats.copy_ops;
        return record_event_on(h, h->compute_stream);
    }
    // Caller orders this copy after compute via gpu_event_wait_copy(compute_marker).
    if (hipMemcpyAsync(dst_host, src_dev, nbytes, hipMemcpyDeviceToHost, h->copy_stream) != hipSuccess)
        return 0;
    h->stats.d2h_bytes += nbytes;
    ++h->stats.copy_ops;
    return record_event_on(h, h->copy_stream);
}

uint64_t gpu_d2d_async(GpuHandle * h, void * dst_dev, const void * src_dev, size_t nbytes) {
    if (!h || !dst_dev || !src_dev || nbytes == 0) return 0;
    if (!h->copy_stream) {
        if (hipMemcpy(dst_dev, src_dev, nbytes, hipMemcpyDeviceToDevice) != hipSuccess) return 0;
        ++h->stats.copy_ops;
        return record_event_on(h, h->compute_stream);
    }
    if (hipMemcpyAsync(dst_dev, src_dev, nbytes, hipMemcpyDeviceToDevice, h->copy_stream) != hipSuccess)
        return 0;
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
    return hipStreamWaitEvent(h->compute_stream, it->second, 0) == hipSuccess;
}

bool gpu_event_wait_copy(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0 || !h->copy_stream) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    return hipStreamWaitEvent(h->copy_stream, it->second, 0) == hipSuccess;
}

bool gpu_event_ready(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    return hipEventQuery(it->second) == hipSuccess;
}

bool gpu_event_sync(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return false;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return false;
    note_host_sync(h);
    return hipEventSynchronize(it->second) == hipSuccess;
}

void gpu_event_release(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return;
    (void)hipEventDestroy(it->second);
    h->events.erase(it);
    h->stats.events_live = h->events.size();
}

GpuWorkspace * gpu_workspace_create(GpuHandle * h, size_t bytes) {
    if (!h || bytes == 0) return nullptr;
    uint8_t * base = (uint8_t *)gpu_alloc(h, bytes);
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

} // namespace si
