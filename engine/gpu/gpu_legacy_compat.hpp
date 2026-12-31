// Thin compatibility shim for the pre-W5 qwen4.cpp reference engine.
//
// The production path is EngineRuntime + gpu.hpp DeviceBackend v2.  This header
// only maps the old one-shot copy/GEMV names used by the retained CPU-fallback
// reference engine onto the async, lease-aware v2 API.  It intentionally
// contains no model constants and no HIP calls.
#pragma once

#include "gpu/gpu.hpp"

#include <cstddef>
#include <cstdint>

namespace si {

inline void gpu_free_weight(GpuHandle * h, void * dev, size_t nbytes) {
    gpu_free(h, dev, nbytes);
}

inline uint64_t gpu_copy_async(GpuHandle * h, void * dst, const void * src, size_t nbytes) {
    return gpu_h2d_async(h, dst, src, nbytes);
}

inline void gpu_copy_release(GpuHandle * h, uint64_t event) {
    gpu_event_release(h, event);
}

inline bool gpu_copy_wait(GpuHandle * h, uint64_t event) {
    return gpu_event_sync(h, event);
}

inline bool gpu_copy_ready(GpuHandle * h, uint64_t event) {
    return gpu_event_ready(h, event);
}

inline bool gpu_gemv(GpuHandle * h, const void * weight, int weight_type,
                     int rows, int cols, const float * x, float * y) {
    if (!h || !weight || !x || !y || rows <= 0 || cols <= 0) return false;

    // The pre-W5 qwen4.cpp reference engine passes host vectors.  DeviceBackend
    // v2 matmul is device-to-device, so this compatibility boundary stages the
    // activations through leased device buffers.  New W5 runners must instead
    // keep activations resident and call gpu_matmul directly.
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
    void * x_dev = gpu_alloc(h, x_bytes);
    void * y_dev = gpu_alloc(h, y_bytes);
    if (!x_dev || !y_dev) {
        if (x_dev) gpu_free(h, x_dev, x_bytes);
        if (y_dev) gpu_free(h, y_dev, y_bytes);
        return false;
    }

    bool ok = gpu_h2d_sync(h, x_dev, x, x_bytes);
    if (ok) ok = gpu_matmul(h, weight, weight_type, rows, cols, 1,
                            static_cast<const float *>(x_dev),
                            static_cast<float *>(y_dev));
    if (ok) ok = gpu_d2h_sync(h, y, y_dev, y_bytes);

    gpu_free(h, x_dev, x_bytes);
    gpu_free(h, y_dev, y_bytes);
    return ok;
}

} // namespace si
