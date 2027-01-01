// Shallow Infra gfx906 — small-M BF16 prefill GEMM fast path.
#include "gemm/gfx906_prefill_bf16_smallm.h"

#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float bf16sm_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

__global__ void __launch_bounds__(64) bf16_smallm_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, int m, size_t row_bytes) {
    const int idx = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const int total = rows * m;
    if (idx >= total) return;
    // Tokens of one row are adjacent lanes: same weight address (broadcast),
    // only m distinct x rows per k.
    const int row = idx / m;
    const int t = idx - row * m;
    const uint8_t * wr = w + static_cast<size_t>(row) * row_bytes;
    const float * xr = x + static_cast<size_t>(t) * cols;
    float acc = 0.0f;
    int k = 0;
    for (; k + 3 < cols; k += 4) {
        uint2 wp;
        __builtin_memcpy(&wp, wr + static_cast<size_t>(k) * 2, 8);
        float4 xv;
        __builtin_memcpy(&xv, xr + k, 16);
        acc = fmaf(xv.x, bf16sm_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu)), acc);
        acc = fmaf(xv.y, bf16sm_to_f32(static_cast<uint16_t>(wp.x >> 16)), acc);
        acc = fmaf(xv.z, bf16sm_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu)), acc);
        acc = fmaf(xv.w, bf16sm_to_f32(static_cast<uint16_t>(wp.y >> 16)), acc);
    }
    for (; k < cols; ++k) {
        uint16_t wb;
        __builtin_memcpy(&wb, wr + static_cast<size_t>(k) * 2, 2);
        acc = fmaf(xr[k], bf16sm_to_f32(wb), acc);
    }
    y[static_cast<size_t>(t) * rows + row] = acc;
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_bf16_smallm_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m < 2 || m > 4) return -1002;
    if (row_bytes != static_cast<size_t>(cols) * 2u) return -1003;
    if ((cols & 3) != 0) return -1004;
    if ((reinterpret_cast<uintptr_t>(w_dev) & 7u) != 0) return -1004;
    if ((reinterpret_cast<uintptr_t>(x_dev) & 15u) != 0) return -1004;
    const int total = rows * m;
    const unsigned grid = static_cast<unsigned>((total + 63) / 64);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    bf16_smallm_kernel<<<grid, 64, 0, s>>>(
        static_cast<const uint8_t *>(w_dev), x_dev, y_dev, rows, cols, m,
        row_bytes);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
