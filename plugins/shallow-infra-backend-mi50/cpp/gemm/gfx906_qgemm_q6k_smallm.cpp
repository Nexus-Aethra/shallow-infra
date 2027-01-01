// Shallow Infra gfx906 — Q6_K small-batch (m=2..4) GEMM with weight decode
// reuse across all M tokens.  Each token's FMA/decode/reduction order is kept
// identical to the optimized m=1 Q6_K GEMV (q6k_pair_swar_gemv_kernel), so
// the result is bitwise equal to running M separate m=1 GEMVs.
#include "gemm/gfx906_qgemm_q6k_smallm.h"
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float q6k_sm_f16_to_f32(uint16_t h) {
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ uint32_t q6k_sm_swz_c4(uint32_t c) {
    return c ^ ((c >> 5) & 1u) ^ (((c >> 3) & 1u) << 1);
}

__device__ __forceinline__ float q6k_sm_b0(uint32_t v) { return (float)(v & 0xFFu); }
__device__ __forceinline__ float q6k_sm_b1(uint32_t v) { return (float)((v >> 8) & 0xFFu); }
__device__ __forceinline__ float q6k_sm_b2(uint32_t v) { return (float)((v >> 16) & 0xFFu); }
__device__ __forceinline__ float q6k_sm_b3(uint32_t v) { return (float)(v >> 24); }

template <int M, int R, int BLK_THREADS>
__global__ void __launch_bounds__(BLK_THREADS) q6k_smallm_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    extern __shared__ __align__(16) float4 sx4[];
    const int nchunk_f4 = cols >> 2;
    for (int t = 0; t < M; ++t) {
        const float * xt = x + static_cast<size_t>(t) * x_row_stride;
        float4 * dst = sx4 + static_cast<size_t>(t) * nchunk_f4;
        for (int idx = threadIdx.x; idx < nchunk_f4; idx += BLK_THREADS) {
            dst[(idx & ~63) + static_cast<int>(q6k_sm_swz_c4((uint32_t)(idx & 63)))] =
                reinterpret_cast<const float4 *>(xt)[idx];
        }
    }
    float * sh_xsum = reinterpret_cast<float *>(sx4) + static_cast<size_t>(M) * cols;
    const int nsum = cols >> 4;
    for (int t = 0; t < M; ++t) {
        const float * xt = x + static_cast<size_t>(t) * x_row_stride;
        for (int j = threadIdx.x; j < nsum; j += BLK_THREADS) {
            const float * p = xt + static_cast<size_t>(j) * 16;
            const float s0 = (p[0] + p[4]) + (p[8] + p[12]);
            const float s1 = (p[1] + p[5]) + (p[9] + p[13]);
            const float s2 = (p[2] + p[6]) + (p[10] + p[14]);
            const float s3 = (p[3] + p[7]) + (p[11] + p[15]);
            sh_xsum[static_cast<size_t>(t) * nsum + j] = (s0 + s1) + (s2 + s3);
        }
    }
    __syncthreads();

    const int nb = cols >> 8;
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int lir = lane & 7;
    const int sub = lane >> 3;
    const int half = lir >> 2, q = lir & 3;
    const int shA = (q >> 1) * 2, shB = shA + 4;
    const int scA = half * 8 + q, scB = scA + 4;
    const int ql_off = lir * 16;
    const int qh_off = 128 + half * 32 + (q & 1) * 16;
    const int sc_off_a = 192 + scA, sc_off_b = 192 + scB;
    const int sum_idx_a = half * 8 + q, sum_idx_b = sum_idx_a + 4;
    int xoff_a[4], xoff_b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xoff_a[i] = static_cast<int>(
            q6k_sm_swz_c4((uint32_t)((half * 8 + q) * 4 + i)));
        xoff_b[i] = static_cast<int>(
            q6k_sm_swz_c4((uint32_t)((half * 8 + 4 + q) * 4 + i)));
    }

    const size_t rows_per_warp = 8u * static_cast<size_t>(R);
    const size_t rows_per_block =
        static_cast<size_t>(BLK_THREADS / 64) * rows_per_warp;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * rows_per_block +
                        static_cast<size_t>(warp) * rows_per_warp;
    const size_t rstep = static_cast<size_t>(gridDim.x) * rows_per_block;
    const size_t last_row = static_cast<size_t>(rows - 1);

    for (size_t rb0 = row0; rb0 < static_cast<size_t>(rows); rb0 += rstep) {
        const uint8_t * rptr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            size_t rr = rb0 + static_cast<size_t>(sub) * R + static_cast<size_t>(r);
            if (rr > last_row) rr = last_row;
            rptr[r] = w + rr * row_bytes;
        }
        float acc_main[M][R], acc_min[M][R];
#pragma unroll
        for (int t = 0; t < M; ++t)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc_main[t][r] = 0.f;
                acc_min[t][r] = 0.f;
            }

#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const int lds_base = b * 64;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t * blk = rptr[r] + static_cast<size_t>(b) * 210;
                uint4 qlv, qhv;
                __builtin_memcpy(&qlv, blk + ql_off, 16);
                __builtin_memcpy(&qhv, blk + qh_off, 16);
                uint16_t dh;
                __builtin_memcpy(&dh, blk + 208, 2);
                int8_t sca, scb;
                __builtin_memcpy(&sca, blk + sc_off_a, 1);
                __builtin_memcpy(&scb, blk + sc_off_b, 1);
                const float d = q6k_sm_f16_to_f32(dh);
                const float dscA = d * static_cast<float>(sca);
                const float dscB = d * static_cast<float>(scb);
                uint32_t qa[4], qb[4];
                const uint32_t lw[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
                const uint32_t hw[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t l = lw[i], h = hw[i];
                    qa[i] = (l & 0x0F0F0F0Fu) |
                            (((h >> shA) & 0x03030303u) << 4);
                    qb[i] = ((l >> 4) & 0x0F0F0F0Fu) |
                            (((h >> shB) & 0x03030303u) << 4);
                }
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    const float4 * sxt =
                        sx4 + static_cast<size_t>(t) * nchunk_f4 + lds_base;
                    float4 xa[4], xb[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        xa[i] = sxt[xoff_a[i]];
                        xb[i] = sxt[xoff_b[i]];
                    }
                    float pa0 = 0.f, pa1 = 0.f, pa2 = 0.f, pa3 = 0.f;
                    float pb0 = 0.f, pb1 = 0.f, pb2 = 0.f, pb3 = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        pa0 += q6k_sm_b0(qa[i]) * xa[i].x;
                        pa1 += q6k_sm_b1(qa[i]) * xa[i].y;
                        pa2 += q6k_sm_b2(qa[i]) * xa[i].z;
                        pa3 += q6k_sm_b3(qa[i]) * xa[i].w;
                        pb0 += q6k_sm_b0(qb[i]) * xb[i].x;
                        pb1 += q6k_sm_b1(qb[i]) * xb[i].y;
                        pb2 += q6k_sm_b2(qb[i]) * xb[i].z;
                        pb3 += q6k_sm_b3(qb[i]) * xb[i].w;
                    }
                    const float sa = (pa0 + pa1) + (pa2 + pa3);
                    const float sb = (pb0 + pb1) + (pb2 + pb3);
                    const float * xs =
                        sh_xsum + static_cast<size_t>(t) * nsum + b * 16;
                    const float sxA = xs[sum_idx_a];
                    const float sxB = xs[sum_idx_b];
                    acc_main[t][r] =
                        fmaf(dscA, sa, fmaf(dscB, sb, acc_main[t][r]));
                    acc_min[t][r] = fmaf(dscA * 32.f, sxA,
                                         fmaf(dscB * 32.f, sxB, acc_min[t][r]));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float val = acc_main[t][r] - acc_min[t][r];
                val += __shfl_xor(val, 4, 8);
                val += __shfl_xor(val, 2, 8);
                val += __shfl_xor(val, 1, 8);
                const size_t rr =
                    rb0 + static_cast<size_t>(sub) * R + static_cast<size_t>(r);
                if (lir == 0 && rr < static_cast<size_t>(rows))
                    y[static_cast<size_t>(t) * y_row_stride + rr] = val;
            }
        }
    }
}

template <int M>
int launch_q6k_smallm(hipStream_t s, const uint8_t * w, const float * x,
                      float * y, int rows, int cols, size_t row_bytes,
                      int x_row_stride, int y_row_stride) {
    const size_t smem =
        static_cast<size_t>(M) * (static_cast<size_t>(cols) * 4 +
                                  static_cast<size_t>(cols >> 4) * 4);
    constexpr int THR = 256;
    static const int max_grid = [] {
        int dev = 0;
        int ncu = 0;
        if (hipGetDevice(&dev) != hipSuccess ||
            hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount,
                                  dev) != hipSuccess ||
            ncu <= 0)
            ncu = 60;
        return ncu * 24;
    }();
    if (M <= 2) {
        const size_t rpb = static_cast<size_t>(THR / 64) * 8 * 2;
        int grid = static_cast<int>((static_cast<size_t>(rows) + rpb - 1) / rpb);
        if (grid > max_grid) grid = max_grid;
        q6k_smallm_kernel<M, 2, THR><<<grid, THR, smem, s>>>(
            w, x, y, rows, cols, row_bytes, x_row_stride, y_row_stride);
    } else {
        const size_t rpb = static_cast<size_t>(THR / 64) * 8 * 1;
        int grid = static_cast<int>((static_cast<size_t>(rows) + rpb - 1) / rpb);
        if (grid > max_grid) grid = max_grid;
        q6k_smallm_kernel<M, 1, THR><<<grid, THR, smem, s>>>(
            w, x, y, rows, cols, row_bytes, x_row_stride, y_row_stride);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}

}  // namespace

extern "C" int si_hip_gfx906_qgemm_smallm_q6k_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev) return -1001;
    if (!si_hip_gfx906_qgemm_smallm_q6k_shape_ok(rows, cols, m)) return -1002;
    if (row_bytes != static_cast<size_t>(cols / 256) * 210u) return -1003;
    if (x_row_stride <= 0) x_row_stride = cols;
    if (y_row_stride <= 0) y_row_stride = rows;
    if (x_row_stride < cols || y_row_stride < rows) return -1004;
    if ((x_row_stride & 3) != 0) return -1004;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    if (m == 2)
        return launch_q6k_smallm<2>(s, wb, x_dev, y_dev, rows, cols, row_bytes,
                                    x_row_stride, y_row_stride);
    if (m == 3)
        return launch_q6k_smallm<3>(s, wb, x_dev, y_dev, rows, cols, row_bytes,
                                    x_row_stride, y_row_stride);
    return launch_q6k_smallm<4>(s, wb, x_dev, y_dev, rows, cols, row_bytes,
                                x_row_stride, y_row_stride);
}
