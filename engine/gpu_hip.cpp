// Shallow Infra — DeviceBackend v2 implementation for the gfx906 HIP backend.
//
// Organizer scaffold (2026-12-27): lifecycle, streams, device memory, copy
// stream + event API, scratch workspace, stats, and the m==1 quantized GEMV
// dispatch needed by the first GPU packages.  W1 owns this file from here on:
// it extends gpu_matmul to m>1 GEMM and BF16/F32/F16 types, implements
// gpu_moe_grouped, and may promote the compute stream to a dedicated
// non-blocking stream (in which case all kernel launches in W1/W2/W3 kernel
// wrappers take gpu_compute_stream(h) as their explicit stream argument).
//
// Compiled with hipcc; links the gfx906 kernel helper library
// (libshallow_infra_hip_gfx906.so).
#include "gpu.hpp"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <unordered_map>

extern "C" {
int si_hip_gfx906_gemv_q8_0_f32(const void * w, const float * x, float * y, int rows, int cols);
int si_hip_gfx906_gemv_q4_K_f32(const void * w, const float * x, float * y, int rows, int cols);
int si_hip_gfx906_gemv_q5_K_f32(const void * w, const float * x, float * y, int rows, int cols);
int si_hip_gfx906_gemv_q6_K_f32(const void * w, const float * x, float * y, int rows, int cols);
}

namespace si {

struct GpuHandle {
    // compute_stream is the legacy default stream in the scaffold; W1 may move
    // it to a dedicated non-blocking stream and pass it to every kernel.
    hipStream_t compute_stream = nullptr;
    hipStream_t copy_stream = nullptr;
    uint64_t next_event = 1;
    std::unordered_map<uint64_t, hipEvent_t> events;
    std::unordered_map<void *, size_t> allocs;
    GpuBackendStats stats;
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

} // namespace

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
    // Dedicated copy stream for async H2D/D2H (weight prefetch, expert slots,
    // KV page fills).  Non-blocking so it never serializes with compute.
    if (hipStreamCreateWithFlags(&h->copy_stream, hipStreamNonBlocking) != hipSuccess)
        h->copy_stream = nullptr;
    return h;
}

void gpu_destroy(GpuHandle * h) {
    if (!h) return;
    for (auto & kv : h->events) hipEventDestroy(kv.second);
    h->events.clear();
    if (h->copy_stream) hipStreamDestroy(h->copy_stream);
    if (h->compute_stream) hipStreamDestroy(h->compute_stream);
    delete h;
}

void * gpu_compute_stream(GpuHandle * h) { return h ? (void *)h->compute_stream : nullptr; }
void * gpu_copy_stream(GpuHandle * h) { return h ? (void *)h->copy_stream : nullptr; }

bool gpu_compute_sync(GpuHandle * h) {
    if (!h) return false;
    ++h->stats.host_syncs;
    return hipStreamSynchronize(h->compute_stream) == hipSuccess;
}

bool gpu_copy_sync(GpuHandle * h) {
    if (!h || !h->copy_stream) return h != nullptr;
    ++h->stats.host_syncs;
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
        hipFree(dev);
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
    if (hipStreamSynchronize(h->compute_stream) != hipSuccess) return false;
    if (hipMemcpy(dst_dev, src_host, nbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
    h->stats.h2d_bytes += nbytes;
    ++h->stats.copy_ops;
    return true;
}

bool gpu_d2h_sync(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes) {
    if (!h || !dst_host || !src_dev || nbytes == 0) return false;
    if (hipStreamSynchronize(h->compute_stream) != hipSuccess) return false;
    if (hipMemcpy(dst_host, src_dev, nbytes, hipMemcpyDeviceToHost) != hipSuccess) return false;
    h->stats.d2h_bytes += nbytes;
    ++h->stats.copy_ops;
    return true;
}

bool gpu_d2d_sync(GpuHandle * h, void * dst_dev, const void * src_dev, size_t nbytes) {
    if (!h || !dst_dev || !src_dev || nbytes == 0) return false;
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
        hipEventDestroy(ev);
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
    ++h->stats.host_syncs;
    return hipEventSynchronize(it->second) == hipSuccess;
}

void gpu_event_release(GpuHandle * h, uint64_t ev) {
    if (!h || ev == 0) return;
    auto it = h->events.find(ev);
    if (it == h->events.end()) return;
    hipEventDestroy(it->second);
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

bool gpu_matmul(GpuHandle * h, const void * w_dev, int w_type, int rows, int cols,
                int m, const float * x_dev, float * y_dev) {
    if (!h || !w_dev || !x_dev || !y_dev || rows <= 0 || cols <= 0 || m <= 0) return false;
    // Scaffold: m == 1 decode GEMV for the four GGUF quant types already
    // implemented in gfx906_kernels.cpp.  W1 adds BF16/F32/F16, m > 1 GEMM and
    // stream-aware launches.
    if (m != 1) return false;
    int rc = -1;
    switch (w_type) {
        case 8: rc = si_hip_gfx906_gemv_q8_0_f32(w_dev, x_dev, y_dev, rows, cols); break;
        case 12: rc = si_hip_gfx906_gemv_q4_K_f32(w_dev, x_dev, y_dev, rows, cols); break;
        case 13: rc = si_hip_gfx906_gemv_q5_K_f32(w_dev, x_dev, y_dev, rows, cols); break;
        case 14: rc = si_hip_gfx906_gemv_q6_K_f32(w_dev, x_dev, y_dev, rows, cols); break;
        default: return false;
    }
    if (rc != 0) return false;
    ++h->stats.compute_ops;
    return true;
}

bool gpu_moe_grouped(GpuHandle *, const GpuMoeGroupedArgs &) {
    // W1 implements the grouped MoE GEMM (see gpu.hpp contract).
    return false;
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