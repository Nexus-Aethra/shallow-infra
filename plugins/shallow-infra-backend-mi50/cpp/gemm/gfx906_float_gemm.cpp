// Shallow Infra gfx906 — W1 float GEMV/GEMM (F32 / F16 / BF16 weights).
//
// x and y are always f32 (the activation dtype of the DeviceBackend v2
// contract); only the stored weight dtype varies.  One warp serves one weight
// row for TM consecutive tokens, so each converted weight is reused across the
// token group.  Lane c owns columns c, c+64, ... which keeps weight and x
// loads coalesced.  The kernel is runtime-shape driven and has no model
// specific constants.

#include "gemm/gfx906_gemm_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_quant_common.h"  // fp16/bf16 conversions, warp reduce, kThreads

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

using namespace siw1;

// WType: 0 = F32, 1 = F16, 30 = BF16.
template <int WType, int TM>
__device__ inline void dot_float_row_multi(
    const uint8_t * row, const float * x, int cols, int lane, int mtok, float acc[TM]) {
#pragma unroll
    for (int j = 0; j < TM; ++j) acc[j] = 0.0f;
    for (int c = lane; c < cols; c += kWarp) {
        float wv;
        if constexpr (WType == 0) {
            wv = reinterpret_cast<const float *>(row)[c];
        } else {
            const uint16_t bits = reinterpret_cast<const uint16_t *>(row)[c];
            wv = (WType == 1) ? fp16_to_f32(bits) : bf16_to_f32(bits);
        }
        for (int j = 0; j < TM; ++j) {
            if (j >= mtok) break;
            acc[j] += wv * x[static_cast<size_t>(j) * cols + c];
        }
    }
}

template <int WType, int TM>
__global__ void __launch_bounds__(kThreads) fgemm_multi_kernel(
    const uint8_t * __restrict__ weights,
    const float * __restrict__ x,
    float * __restrict__ y,
    int rows,
    int cols,
    int m,
    size_t row_bytes) {
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int ngroups = (m + TM - 1) / TM;
    const int task = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (task >= rows * ngroups) return;
    const int row = task % rows;
    const int tg = task / rows;
    const int t0 = tg * TM;
    const int mtok = m - t0 < TM ? m - t0 : TM;

    const uint8_t * wrow = weights + static_cast<size_t>(row) * row_bytes;
    const float * xbase = x + static_cast<size_t>(t0) * cols;
    float acc[TM];
    dot_float_row_multi<WType, TM>(wrow, xbase, cols, lane, mtok, acc);

    for (int j = 0; j < TM; ++j) {
        if (j >= mtok) break;
        const float s = warp_allreduce_sum(acc[j]);
        if (lane == 0) y[static_cast<size_t>(t0 + j) * rows + row] = s;
    }
}

template <int WType, int TM>
inline int launch_float_tm(
    hipStream_t stream, const void * w, const float * x, float * y,
    int rows, int cols, int m, size_t row_bytes) {
    const int ngroups = (m + TM - 1) / TM;
    const int tasks = rows * ngroups;
    const int blocks = (tasks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    fgemm_multi_kernel<WType, TM><<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint8_t *>(w), x, y, rows, cols, m, row_bytes);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

template <int WType>
inline int dispatch_float_tm(
    hipStream_t stream, const void * w, const float * x, float * y,
    int rows, int cols, int m, size_t row_bytes) {
    if (m <= 1) return launch_float_tm<WType, 1>(stream, w, x, y, rows, cols, m, row_bytes);
    if (m <= 4) return launch_float_tm<WType, 4>(stream, w, x, y, rows, cols, m, row_bytes);
    if (m <= 8) return launch_float_tm<WType, 8>(stream, w, x, y, rows, cols, m, row_bytes);
    return launch_float_tm<WType, 8>(stream, w, x, y, rows, cols, m, row_bytes);
}

}  // namespace

extern "C" int si_hip_gfx906_fgemm_on_stream(
    void * stream_handle, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream_handle == nullptr || w_dev == nullptr || x_dev == nullptr || y_dev == nullptr)
        return -1001;
    if (rows <= 0 || cols <= 0 || m <= 0) return -1002;
    if (row_bytes == 0) return -1002;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    switch (w_type) {
        case 0:  return dispatch_float_tm<0>(stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
        case 1:  return dispatch_float_tm<1>(stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
        case 30: return dispatch_float_tm<30>(stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
        default: return -1003;
    }
}
