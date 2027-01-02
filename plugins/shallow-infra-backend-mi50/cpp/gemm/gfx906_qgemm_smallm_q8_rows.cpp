// Shallow Infra gfx906 — Q8_0 small-M GEMM for small row counts (HC down and
// GDN beta/alpha projections).  One block per weight row with 128 threads:
// groups of four threads split each 32-element Q8 block into 8-element
// quarters, giving 4x the thread/block parallelism of the 4-rows-per-block
// kernel while keeping all tokens in registers per output row.
#include "core/mi50_card_api.h"
#include "core/gfx906_quant_common.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

template <int M>
__global__ void __launch_bounds__(128) qgemm_q8_rows_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const int group = tid >> 2;  // 0..31
    const int sub = tid & 3;     // 0..3: 8-element quarter of a 32-element block
    const int nblocks = cols >> 5;
    const uint8_t * wrow = w + static_cast<size_t>(row) * row_bytes;
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int bi = group; bi < nblocks; bi += 32) {
        const uint8_t * blk = wrow + static_cast<size_t>(bi) * 34u;
        uint16_t sb;
        __builtin_memcpy(&sb, blk, 2);
        const float d = siw1::fp16_to_f32(sb);
        const uint8_t * qs = blk + 2 + sub * 8;
        uint64_t raw = 0;
        __builtin_memcpy(&raw, qs, 8);
        float wv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t q = static_cast<int8_t>((raw >> (j * 8)) & 0xFFu);
            wv[j] = d * static_cast<float>(q);
        }
        const int c = (bi << 5) + sub * 8;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float * xp = x + static_cast<size_t>(t) * x_row_stride + c;
            const float4 xa = *reinterpret_cast<const float4 *>(xp);
            const float4 xb = *reinterpret_cast<const float4 *>(xp + 4);
            float s = 0.0f;
            s = fmaf(wv[0], xa.x, s);
            s = fmaf(wv[1], xa.y, s);
            s = fmaf(wv[2], xa.z, s);
            s = fmaf(wv[3], xa.w, s);
            s = fmaf(wv[4], xb.x, s);
            s = fmaf(wv[5], xb.y, s);
            s = fmaf(wv[6], xb.z, s);
            s = fmaf(wv[7], xb.w, s);
            acc[t] += s;
        }
    }

    __shared__ float red[M][128];
#pragma unroll
    for (int t = 0; t < M; ++t) red[t][tid] = acc[t];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int t = 0; t < M; ++t) red[t][tid] += red[t][tid + s];
        }
        __syncthreads();
    }
    if (tid < M) {
        y[static_cast<size_t>(tid) * (size_t)y_row_stride + (size_t)row] =
            red[tid][0];
    }
}

}  // namespace

extern "C" int si_hip_gfx906_qgemm_smallm_q8_rows_fast_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m < 2 || m > 4) return -1002;
    if ((cols & 31) != 0 || row_bytes != static_cast<size_t>(cols / 32) * 34)
        return -1003;
    if (x_row_stride <= 0) x_row_stride = cols;
    if (y_row_stride <= 0) y_row_stride = rows;
    if (x_row_stride < cols || y_row_stride < rows) return -1004;
    if ((reinterpret_cast<uintptr_t>(x_dev) & 15u) != 0 ||
        (x_row_stride & 3) != 0)
        return -1004;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    if (m == 2)
        qgemm_q8_rows_kernel<2><<<rows, 128, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    else if (m == 3)
        qgemm_q8_rows_kernel<3><<<rows, 128, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    else
        qgemm_q8_rows_kernel<4><<<rows, 128, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
