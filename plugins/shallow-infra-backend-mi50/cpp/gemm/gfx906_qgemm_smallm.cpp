// Shallow Infra gfx906 — Q8_0 small-batch (m=2..4) GEMM with weight decode
// reuse across all M tokens.  Inputs are staged in LDS in 1024-column tiles
// with a transposed [token][j][block] layout so the per-lane 32-element dot
// products read conflict-free (half-warp broadcast).
//
// Two layouts cover both the large weight rows (8-warp blocks, 2 rows/warp)
// and the small-row / narrow-column HC shapes (2-warp blocks for more CTA
// parallelism when rows are short; an 8-lane-per-row variant for cols<=256).
#include "gemm/gfx906_qgemm_smallm.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_quant_common.h"

#include <hip/hip_runtime.h>

#include <cstdlib>

namespace {

constexpr int kTileCols = 1024;
constexpr int kTileBlocks = kTileCols / 32;  // 32
constexpr int kLdsStride = kTileBlocks + 1;  // 33 (bank-conflict padding)

template <int M, int WARPS>
__global__ void __launch_bounds__(WARPS * 64) qgemm_smallm_q8_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    constexpr int kBlockThreads = WARPS * 64;
    constexpr int kRowsPerBlock = WARPS * 2;
    __shared__ float xs[M][32][kLdsStride];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 6;
    const int lane = tid & 63;
    const int row_sel = lane >> 5;
    const int b = lane & 31;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp * 2 + row_sel;
    const bool active = row < rows;
    const uint8_t * wrow = active ? w + static_cast<size_t>(row) * row_bytes : nullptr;
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int c0 = 0; c0 < cols; c0 += kTileCols) {
        const int tile_cols = (cols - c0) < kTileCols ? (cols - c0) : kTileCols;
        const int nblocks_tile = tile_cols >> 5;
        const int nvec = tile_cols >> 2;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float * src = x + static_cast<size_t>(t) * x_row_stride + c0;
            for (int i = tid; i < nvec; i += kBlockThreads) {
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
        if (active && b < nblocks_tile) {
            const size_t bi = static_cast<size_t>(c0 >> 5) + static_cast<size_t>(b);
            const uint8_t * blk = wrow + bi * 34;
            const float d = siw1::fp16_to_f32(*reinterpret_cast<const uint16_t *>(blk));
            const uint8_t * qs = blk + 2;
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                float wv[16];
#pragma unroll
                for (int jh = 0; jh < 16; jh += 2) {
                    const uint16_t p = *reinterpret_cast<const uint16_t *>(
                        qs + half * 16 + jh);
                    wv[jh] = d * static_cast<float>(static_cast<int8_t>(p & 0xFFu));
                    wv[jh + 1] = d * static_cast<float>(static_cast<int8_t>(p >> 8));
                }
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    float s0 = 0.0f, s1 = 0.0f;
                    const int j0 = half * 16;
#pragma unroll
                    for (int jh = 0; jh < 16; jh += 2) {
                        s0 += wv[jh] * xs[t][j0 + jh][b];
                        s1 += wv[jh + 1] * xs[t][j0 + jh + 1][b];
                    }
                    acc[t] += s0 + s1;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < M; ++t) acc[t] += __shfl_xor(acc[t], off);
    }
    if ((lane & 31) == 0 && active) {
#pragma unroll
        for (int t = 0; t < M; ++t)
            y[static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) +
              static_cast<size_t>(row)] = acc[t];
    }
}

// Narrow-column path (cols <= 256, <= 8 Q8 blocks per row): 8 lanes per row,
// 8 rows per warp, 64 rows per 512-thread block.
template <int M>
__global__ void __launch_bounds__(512) qgemm_smallm_q8_col8_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    __shared__ float xs[M][32][kLdsStride];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 6;
    const int lane = tid & 63;
    const int row_sel = lane >> 3;
    const int b = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * 64 + warp * 8 + row_sel;
    const bool active = row < rows;
    const int nblocks = cols >> 5;
    const int nvec = cols >> 2;
    if (tid < M * nvec) {
        const int t = tid / nvec;
        const int i = tid % nvec;
        const float4 v = reinterpret_cast<const float4 *>(
            x + static_cast<size_t>(t) * x_row_stride)[i];
        const int e = i << 2;
        const int bb = e >> 5;
        const int j = e & 31;
        xs[t][j + 0][bb] = v.x;
        xs[t][j + 1][bb] = v.y;
        xs[t][j + 2][bb] = v.z;
        xs[t][j + 3][bb] = v.w;
    }
    __syncthreads();
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;
    if (active && b < nblocks) {
        const uint8_t * blk = w + static_cast<size_t>(row) * row_bytes + b * 34;
        const float d = siw1::fp16_to_f32(*reinterpret_cast<const uint16_t *>(blk));
        const uint8_t * qs = blk + 2;
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            float wv[16];
#pragma unroll
            for (int jh = 0; jh < 16; jh += 2) {
                const uint16_t p = *reinterpret_cast<const uint16_t *>(
                    qs + half * 16 + jh);
                wv[jh] = d * static_cast<float>(static_cast<int8_t>(p & 0xFFu));
                wv[jh + 1] = d * static_cast<float>(static_cast<int8_t>(p >> 8));
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                float s0 = 0.0f, s1 = 0.0f;
                const int j0 = half * 16;
#pragma unroll
                for (int jh = 0; jh < 16; jh += 2) {
                    s0 += wv[jh] * xs[t][j0 + jh][b];
                    s1 += wv[jh + 1] * xs[t][j0 + jh + 1][b];
                }
                acc[t] += s0 + s1;
            }
        }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < M; ++t) acc[t] += __shfl_xor(acc[t], off);
    }
    if ((lane & 7) == 0 && active) {
#pragma unroll
        for (int t = 0; t < M; ++t)
            y[static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) +
              static_cast<size_t>(row)] = acc[t];
    }
}

}  // namespace

extern "C" int si_hip_gfx906_qgemm_smallm_q8_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes) {
    return si_hip_gfx906_qgemm_smallm_q8_2d_on_stream(
        stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes, cols, rows);
}

extern "C" int si_hip_gfx906_qgemm_smallm_q8_2d_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev || rows <= 0 || cols <= 0)
        return -1001;
    if (m < 2 || m > 4) return -1002;
    if ((cols & 31) != 0 || row_bytes != static_cast<size_t>(cols / 32) * 34)
        return -1003;
    if (x_row_stride <= 0) x_row_stride = cols;
    if (y_row_stride <= 0) y_row_stride = rows;
    if (x_row_stride < cols || y_row_stride < rows) return -1004;
    if ((x_row_stride & 3) != 0) return -1004;
    // Int8 sdot4 kernel is the default Q8 small-M path (exact arithmetic,
    // faster weight streaming on gfx906).
    if ((size_t)rows * (size_t)cols >= 262144 &&
        si_hip_gfx906_qgemm_smallm_q8_sdot_try_on_stream(
            stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes,
            x_row_stride, y_row_stride) == 0)
        return 0;
    static const bool wide_fast_on = [] {
        const char * e = std::getenv("SI_Q8_SMALLM_WIDE_FAST");
        return e && e[0] == '1';
    }();
    if (wide_fast_on && rows >= 512 && cols >= 1024 &&
        si_hip_gfx906_qgemm_smallm_q8_wide_on_stream(
            stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes,
            x_row_stride, y_row_stride) == 0)
        return 0;
    // Narrow-row fast kernel is the default for rows < 512.
    if (rows < 512 && cols >= 1024 &&
        si_hip_gfx906_qgemm_smallm_q8_rows_fast_on_stream(
            stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes,
            x_row_stride, y_row_stride) == 0)
        return 0;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    if (cols <= 256) {
        const unsigned grid = static_cast<unsigned>((rows + 63) / 64);
        if (m == 2)
            qgemm_smallm_q8_col8_kernel<2><<<grid, 512, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
        else if (m == 3)
            qgemm_smallm_q8_col8_kernel<3><<<grid, 512, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
        else
            qgemm_smallm_q8_col8_kernel<4><<<grid, 512, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    } else if (rows < 512) {
        const unsigned grid = static_cast<unsigned>((rows + 3) / 4);
        if (m == 2)
            qgemm_smallm_q8_kernel<2, 2><<<grid, 128, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
        else if (m == 3)
            qgemm_smallm_q8_kernel<3, 2><<<grid, 128, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
        else
            qgemm_smallm_q8_kernel<4, 2><<<grid, 128, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    } else {
        const unsigned grid = static_cast<unsigned>((rows + 15) / 16);
        if (m == 2)
            qgemm_smallm_q8_kernel<2, 8><<<grid, 512, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
        else if (m == 3)
            qgemm_smallm_q8_kernel<3, 8><<<grid, 512, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
        else
            qgemm_smallm_q8_kernel<4, 8><<<grid, 512, 0, s>>>(
                wb, x_dev, y_dev, rows, cols, row_bytes, x_row_stride, y_row_stride);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
