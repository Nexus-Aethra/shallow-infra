// Shallow Infra gfx906 — row-parallel F32 small-M GEMM for router weights.
//
// One 64-lane wave per output row; lane l walks float4 chunks with stride 64
// so both weight and activation loads are coalesced across the wave.  Weights
// are read once and reused across all m tokens.
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

namespace {

template <int M>
__global__ void __launch_bounds__(64) f32_row_smallm_kernel(
    const float * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const float * wr = w + static_cast<size_t>(row) * cols;
    const int nvec = cols >> 2;
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;
    for (int i = lane; i < nvec; i += 64) {
        const float4 wv = reinterpret_cast<const float4 *>(wr)[i];
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float4 xv = reinterpret_cast<const float4 *>(
                x + static_cast<size_t>(t) * cols)[i];
            acc[t] = fmaf(wv.x, xv.x, acc[t]);
            acc[t] = fmaf(wv.y, xv.y, acc[t]);
            acc[t] = fmaf(wv.z, xv.z, acc[t]);
            acc[t] = fmaf(wv.w, xv.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off);
        if (lane == 0) y[static_cast<size_t>(t) * rows + row] = v;
    }
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_f32_smallm_fast_on_stream(
    void * stream, const float * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m < 2 || m > 4) return -1002;
    if ((cols & 3) != 0) return -1003;
    if ((reinterpret_cast<uintptr_t>(w_dev) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(x_dev) & 15u) != 0)
        return -1004;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (m == 2)
        f32_row_smallm_kernel<2><<<rows, 64, 0, s>>>(w_dev, x_dev, y_dev, rows, cols);
    else if (m == 3)
        f32_row_smallm_kernel<3><<<rows, 64, 0, s>>>(w_dev, x_dev, y_dev, rows, cols);
    else
        f32_row_smallm_kernel<4><<<rows, 64, 0, s>>>(w_dev, x_dev, y_dev, rows, cols);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
