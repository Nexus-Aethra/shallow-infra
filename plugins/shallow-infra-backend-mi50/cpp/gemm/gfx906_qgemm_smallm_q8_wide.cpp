// Shallow Infra gfx906 — Q8_0 small-M GEMM, 64-lane wave per row.
//
// Two adjacent lanes split each 32-byte Q8 block (16B uint4 each), matching
// the coalesced access pattern of the decode Q8 GEMV while sharing each
// block's activation vector across all M tokens.  A 1024-column activation
// tile is staged in LDS and reused by the 4 row waves in the block.
#include "core/mi50_card_api.h"
#include "core/gfx906_quant_common.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

constexpr int kTileCols = 1024;
constexpr int kThreads = 256;
constexpr int kLdsStride = 33;

template <int M>
__global__ void __launch_bounds__(kThreads) qgemm_q8_wide_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    __shared__ float xs[M][32][kLdsStride];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int p = lane >> 1;   // 0..31: Q8 block within tile
    const int h = lane & 1;    // 0/1: 16-byte half of the 32-byte block
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    const bool active = row < rows;
    const uint8_t * wrow = active ? w + static_cast<size_t>(row) * row_bytes : nullptr;
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int c0 = 0; c0 < cols; c0 += kTileCols) {
        const int tile_cols = (cols - c0) < kTileCols ? (cols - c0) : kTileCols;
        const int nb = tile_cols >> 5;
        const int nvec = tile_cols >> 2;
        for (int t = 0; t < M; ++t) {
            const float * src = x + static_cast<size_t>(t) * x_row_stride + c0;
            for (int i = tid; i < nvec; i += kThreads) {
                const float4 v = reinterpret_cast<const float4 *>(src)[i];
                const int e = i << 2;
                const int bb = e >> 5;
                const int j = e & 31;
                xs[t][j + 0][bb] = v.x;
                xs[t][j + 1][bb] = v.y;
                xs[t][j + 2][bb] = v.z;
                xs[t][j + 3][bb] = v.w;
            }
        }
        __syncthreads();
        if (active && p < nb) {
            const uint8_t * blk =
                wrow + (static_cast<size_t>(c0 >> 5) + static_cast<size_t>(p)) * 34u;
            uint16_t sb;
            __builtin_memcpy(&sb, blk, 2);
            const float d = siw1::fp16_to_f32(sb);
            uint4 qw;
            __builtin_memcpy(&qw, blk + 2 + h * 16, 16);
            const uint32_t qv[4] = {qw.x, qw.y, qw.z, qw.w};
            float wv[16];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int sb2 = 0; sb2 < 4; ++sb2) {
                    const int8_t q = static_cast<int8_t>(
                        (qv[w] >> (sb2 * 8)) & 0xFFu);
                    wv[w * 4 + sb2] = static_cast<float>(q);
                }
            }
            const int j0 = h * 16;
#pragma unroll
            for (int t = 0; t < M; ++t) {
                float s = 0.0f;
#pragma unroll
                for (int e = 0; e < 16; ++e)
                    s = fmaf(wv[e], xs[t][j0 + e][p], s);
                acc[t] = fmaf(d, s, acc[t]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < M; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1)
            v += __shfl_xor(v, off);
        if (lane == 0 && active)
            y[static_cast<size_t>(t) * (size_t)y_row_stride + (size_t)row] = v;
    }
}

}  // namespace

extern "C" int si_hip_gfx906_qgemm_smallm_q8_wide_on_stream(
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
    if ((x_row_stride & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(x_dev) & 15u) != 0)
        return -1004;
    const unsigned grid = static_cast<unsigned>((rows + 3) / 4);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    if (m == 2)
        qgemm_q8_wide_kernel<2><<<grid, kThreads, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    else if (m == 3)
        qgemm_q8_wide_kernel<3><<<grid, kThreads, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    else
        qgemm_q8_wide_kernel<4><<<grid, kThreads, 0, s>>>(wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
