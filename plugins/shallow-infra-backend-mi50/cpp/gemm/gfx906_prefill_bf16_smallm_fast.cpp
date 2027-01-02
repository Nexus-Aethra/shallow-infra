// Shallow Infra gfx906 — BF16 small-M (m=2..4) weight-reuse GEMM.
//
// One 64-lane wave per weight row: each lane owns a strided set of 32-element
// column chunks, loads the BF16 weights once, and applies them to all m input
// rows.  A single shuffle reduction writes the m outputs for that row.  This
// replaces the token-tiled BM32/BN32 kernel for tiny batches (indexer q/k and
// PLE projections) where the tiled grid underfills the 60-CU gfx906.
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

template <int M>
__global__ void __launch_bounds__(64) bf16_smallm_row_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, size_t row_bytes) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const uint8_t * wr = w + static_cast<size_t>(row) * row_bytes;
    const int nchunks = cols >> 5;  // 32-column chunks
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int chunk = lane; chunk < nchunks; chunk += 64) {
        const int col0 = chunk << 5;
        const uint8_t * wc = wr + static_cast<size_t>(chunk) * 64u;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint4 wv4;
            __builtin_memcpy(&wv4, wc + sub * 16, sizeof(uint4));
            const uint32_t u[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
            float wf[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                wf[q * 2] = bf16_to_f32(static_cast<uint16_t>(u[q] & 0xFFFFu));
                wf[q * 2 + 1] = bf16_to_f32(static_cast<uint16_t>(u[q] >> 16));
            }
            const int c = col0 + sub * 8;
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float * xp = x + static_cast<size_t>(t) * cols + c;
                const float4 xa = *reinterpret_cast<const float4 *>(xp);
                const float4 xb = *reinterpret_cast<const float4 *>(xp + 4);
                float s = 0.0f;
                s = fmaf(wf[0], xa.x, s);
                s = fmaf(wf[1], xa.y, s);
                s = fmaf(wf[2], xa.z, s);
                s = fmaf(wf[3], xa.w, s);
                s = fmaf(wf[4], xb.x, s);
                s = fmaf(wf[5], xb.y, s);
                s = fmaf(wf[6], xb.z, s);
                s = fmaf(wf[7], xb.w, s);
                acc[t] += s;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < M; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1)
            v += __shfl_xor(v, off);
        if (lane == 0)
            y[static_cast<size_t>(t) * rows + row] = v;
    }
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_bf16_smallm_fast_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m < 2 || m > 4) return -1002;
    if ((cols & 31) != 0) return -1003;
    if (row_bytes != static_cast<size_t>(cols) * 2u) return -1003;
    if ((reinterpret_cast<uintptr_t>(w_dev) & 15u) != 0) return -1004;
    if ((reinterpret_cast<uintptr_t>(x_dev) & 15u) != 0) return -1004;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    if (m == 2)
        bf16_smallm_row_kernel<2><<<rows, 64, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes);
    else if (m == 3)
        bf16_smallm_row_kernel<3><<<rows, 64, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes);
    else
        bf16_smallm_row_kernel<4><<<rows, 64, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
