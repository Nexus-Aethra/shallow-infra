// Shallow Infra gfx906 — W1 matmul C ABI (stream-aware, device pointers).
//
// Every entry point:
//   * takes `void * stream` as its FIRST argument (an opaque hipStream_t,
//     always the handle's dedicated compute stream from gpu_compute_stream);
//   * takes only device pointers + runtime dims/strides;
//   * is asynchronous: it launches kernels on `stream` and never synchronizes
//     the host or the device;
//   * returns 0 on successful enqueue, a negative error code on validation or
//     launch failure (hipGetLastError is cleared on failure).
//
// Weight layout: rows are GGUF-quantized rows of `cols` elements with the
// exact GGML block layout (Q8_0 32 elems/block, K-quants 256 elems/block).
// `row_bytes` is the stored byte stride between consecutive weight rows.
// x is [m][cols] row-major f32, y is [m][rows] row-major f32.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// m == 1 decode GEMV for Q8_0(8) / Q4_K(12) / Q5_K(13) / Q6_K(14).
int si_hip_gfx906_qgemv_on_stream(
    void * stream, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, size_t row_bytes);

// m > 1 GEMM for the same four quantized types.  M is arbitrary positive; the
// kernel tiles tokens per warp and keeps a generic fallback for tail groups.
int si_hip_gfx906_qgemm_on_stream(
    void * stream, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes);

// Float GEMV/GEMM for F32(0) / F16(1) / BF16(30).  x/y are always f32.
// `row_bytes` is the stored weight-row stride (cols * element bytes).
int si_hip_gfx906_fgemm_on_stream(
    void * stream, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes);

// Runtime device memory query forwarded to the gfx906_memory C ABI
// (si_hip_gfx906_mem_info, the sole physical capacity-query site); used by
// tests/benchmarks to print the real VRAM budget.  Returns 0 on success.
int si_hip_gfx906_device_meminfo(size_t * free_bytes, size_t * total_bytes);

#ifdef __cplusplus
}
#endif
