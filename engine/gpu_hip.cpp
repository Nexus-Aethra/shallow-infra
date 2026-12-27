// gfx906 HIP offload backend for the Shallow Infra Qwen4 engine.
// Links against the Shallow Infra gfx906 kernel helper library.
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
    void * x_dev = nullptr;
    void * y_dev = nullptr;
    size_t x_cap_bytes = 0;
    size_t y_cap_bytes = 0;
    size_t bytes_used = 0;
    int upload_count = 0;
    hipStream_t copy_stream = nullptr;
    uint64_t next_event = 1;
    std::unordered_map<uint64_t, hipEvent_t> events;
};

static bool ensure_buf(void ** ptr, size_t * cap, size_t need) {
    if (*cap >= need) return true;
    if (*ptr) {
        hipError_t free_err = hipFree(*ptr);
        if (free_err != hipSuccess) return false;
    }
    *ptr = nullptr;
    *cap = 0;
    if (hipMalloc(ptr, need) != hipSuccess) return false;
    *cap = need;
    return true;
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
    if (!ensure_buf(&h->x_dev, &h->x_cap_bytes, 8192 * sizeof(float)) ||
        !ensure_buf(&h->y_dev, &h->y_cap_bytes, 260000 * sizeof(float))) {
        if (err && err_cap) std::snprintf(err, err_cap, "HIP buffer allocation failed");
        gpu_destroy(h);
        return nullptr;
    }
    // Optional dedicated copy stream for one-token-ahead expert prefetch.
    if (hipStreamCreateWithFlags(&h->copy_stream, hipStreamNonBlocking) != hipSuccess)
        h->copy_stream = nullptr;
    return h;
}

void gpu_destroy(GpuHandle * h) {
    if (!h) return;
    for (auto & kv : h->events) hipEventDestroy(kv.second);
    h->events.clear();
    if (h->copy_stream) hipStreamDestroy(h->copy_stream);
    if (h->x_dev) {
        hipError_t e = hipFree(h->x_dev);
        (void)e;
    }
    if (h->y_dev) {
        hipError_t e = hipFree(h->y_dev);
        (void)e;
    }
    delete h;
}

void gpu_free_weight(GpuHandle * h, void * weight, size_t nbytes) {
    if (!h || !weight) return;
    hipError_t e = hipFree(weight);
    if (e == hipSuccess && h->bytes_used >= nbytes) h->bytes_used -= nbytes;
}

void * gpu_alloc(GpuHandle * h, size_t nbytes) {
    if (!h || nbytes == 0) return nullptr;
    void * dev = nullptr;
    if (hipMalloc(&dev, nbytes) != hipSuccess) return nullptr;
    h->bytes_used += nbytes;
    return dev;
}

void * gpu_upload(GpuHandle * h, const void * host, size_t nbytes) {
    if (!h || !host || nbytes == 0) return nullptr;
    void * dev = nullptr;
    if (hipMalloc(&dev, nbytes) != hipSuccess) return nullptr;
    hipError_t e = hipMemcpy(dev, host, nbytes, hipMemcpyHostToDevice);
    if (e != hipSuccess) {
        hipError_t free_err = hipFree(dev);
        (void)free_err;
        return nullptr;
    }
    h->bytes_used += nbytes;
    ++h->upload_count;
    return dev;
}

uint64_t gpu_copy_async(GpuHandle * h, void * dst, const void * host, size_t nbytes) {
    if (!h || !dst || !host || nbytes == 0) return 0;
    const uint64_t id = h->next_event++;
    if (!h->copy_stream) {
        // No copy stream: synchronous fallback, event is trivially complete.
        if (hipMemcpy(dst, host, nbytes, hipMemcpyHostToDevice) != hipSuccess) return 0;
        return id;
    }
    hipEvent_t ev = nullptr;
    if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) return 0;
    if (hipMemcpyAsync(dst, host, nbytes, hipMemcpyHostToDevice, h->copy_stream) != hipSuccess) {
        hipEventDestroy(ev);
        return 0;
    }
    if (hipEventRecord(ev, h->copy_stream) != hipSuccess) {
        hipEventDestroy(ev);
        return 0;
    }
    h->events[id] = ev;
    return id;
}

bool gpu_copy_wait(GpuHandle * h, uint64_t event) {
    if (!h || event == 0) return false;
    auto it = h->events.find(event);
    if (it == h->events.end()) return true; // synchronous fallback event
    // Make the null/compute stream wait before any GEMV reads the slot.
    hipError_t e = hipStreamWaitEvent(nullptr, it->second, 0);
    if (e != hipSuccess) return false;
    e = hipEventSynchronize(it->second);
    return e == hipSuccess;
}

bool gpu_copy_ready(GpuHandle * h, uint64_t event) {
    if (!h || event == 0) return false;
    auto it = h->events.find(event);
    if (it == h->events.end()) return true; // synchronous fallback event
    return hipEventQuery(it->second) == hipSuccess;
}

void gpu_copy_release(GpuHandle * h, uint64_t event) {
    if (!h || event == 0) return;
    auto it = h->events.find(event);
    if (it == h->events.end()) return;
    hipEventDestroy(it->second);
    h->events.erase(it);
}

bool gpu_gemv(GpuHandle * h, void * weight, int type, int rows, int cols,
              const float * x, float * y) {
    if (!h || !weight || !x || !y || rows <= 0 || cols <= 0) return false;
    if (!ensure_buf(&h->x_dev, &h->x_cap_bytes, (size_t)cols * sizeof(float)) ||
        !ensure_buf(&h->y_dev, &h->y_cap_bytes, (size_t)rows * sizeof(float))) {
        return false;
    }
    if (hipMemcpy(h->x_dev, x, (size_t)cols * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    int rc = -1;
    switch (type) {
        case 8: rc = si_hip_gfx906_gemv_q8_0_f32(weight, (const float *)h->x_dev, (float *)h->y_dev, rows, cols); break;
        case 12: rc = si_hip_gfx906_gemv_q4_K_f32(weight, (const float *)h->x_dev, (float *)h->y_dev, rows, cols); break;
        case 13: rc = si_hip_gfx906_gemv_q5_K_f32(weight, (const float *)h->x_dev, (float *)h->y_dev, rows, cols); break;
        case 14: rc = si_hip_gfx906_gemv_q6_K_f32(weight, (const float *)h->x_dev, (float *)h->y_dev, rows, cols); break;
        default: return false;
    }
    if (rc != 0) return false;
    if (hipMemcpy(y, h->y_dev, (size_t)rows * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    return true;
}

size_t gpu_bytes_used(const GpuHandle * h) { return h ? h->bytes_used : 0; }
int gpu_upload_count(const GpuHandle * h) { return h ? h->upload_count : 0; }
} // namespace si
