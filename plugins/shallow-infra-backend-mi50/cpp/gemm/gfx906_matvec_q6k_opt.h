#pragma once
// Bandwidth-oriented Q6_K GEMV (m == 1) for gfx906.
//
// Pure-equivalence algorithmic optimization (no approximations, no repacking):
//  * 8 lanes cooperate on one row; each lane owns one 16-byte ql chunk
//    (cc = lir in 0..7 -> half = lir >> 2, q = lir & 3) per 256-value Q6_K block
//    and iterates over all nb = cols/256 blocks. ql and qh are fetched with one
//    __builtin_memcpy uint4 each per (lane, block), which compiles to a single
//    global_load_dwordx4 even at 2-byte row-block alignment (PR #40 safe idiom).
//  * Pair-factorized SWAR decode: four 6-bit weights are packed into the four
//    bytes of one uint32 (qa from low nibbles, qb from high nibbles) and
//    multiplied by x without per-weight (-32) subtraction:
//      sum(d*sc*(q6-32)*x) = d*sc*sum(q6*x) - 32*d*sc*sum(x).
//    Per-16-value x sums are staged in LDS (sh_xsum) once per threadblock.
//  * x is staged once per threadblock in LDS with an invertible GF(2)-linear
//    XOR permutation on the 4-float chunk index within each 256-value block:
//      P(c) = c ^ ((c >> 5) & 1) ^ (((c >> 3) & 1) << 1).
//    This permutation makes the 8 distinct float4 addresses read by each warp
//    hit 8 distinct LDS bank-groups (zero bank conflicts); same-address lanes
//    across different rows are coalesced by hardware LDS broadcast.
//  * Grid-stride persistent-style launch sized from the runtime device CU
//    count; row indices for loads are clamped to rows-1 outside the inner loop
//    so partial tail tiles never issue out-of-bounds memory reads.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace si_q6k_matvec_opt {

__device__ __forceinline__ float q6k_opt_f16_to_f32(uint16_t h) {
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ uint32_t q6k_opt_swz_c4(uint32_t c) {
    return c ^ ((c >> 5) & 1u) ^ (((c >> 3) & 1u) << 1);
}

__device__ __forceinline__ float q6k_opt_b0(uint32_t v) { return (float)(v & 0xFFu); }
__device__ __forceinline__ float q6k_opt_b1(uint32_t v) { return (float)((v >> 8) & 0xFFu); }
__device__ __forceinline__ float q6k_opt_b2(uint32_t v) { return (float)((v >> 16) & 0xFFu); }
__device__ __forceinline__ float q6k_opt_b3(uint32_t v) { return (float)(v >> 24); }

template <int R, int BLK_THREADS>
__global__ void __launch_bounds__(BLK_THREADS) q6k_pair_swar_gemv_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int cols, size_t row_bytes) {
    extern __shared__ __align__(16) float4 sx4[];
    const int nchunk_f4 = cols >> 2;
    for (int idx = threadIdx.x; idx < nchunk_f4; idx += BLK_THREADS) {
        reinterpret_cast<float4*>(sx4)[(idx & ~63) + (int)q6k_opt_swz_c4((uint32_t)(idx & 63))] =
            reinterpret_cast<const float4*>(x)[idx];
    }
    float* sh_xsum = reinterpret_cast<float*>(sx4) + cols;
    const int nsum = cols >> 4;
    for (int j = threadIdx.x; j < nsum; j += BLK_THREADS) {
        const float* p = x + (size_t)j * 16;
        const float s0 = (p[0] + p[4]) + (p[8] + p[12]);
        const float s1 = (p[1] + p[5]) + (p[9] + p[13]);
        const float s2 = (p[2] + p[6]) + (p[10] + p[14]);
        const float s3 = (p[3] + p[7]) + (p[11] + p[15]);
        sh_xsum[j] = (s0 + s1) + (s2 + s3);
    }
    __syncthreads();

    const int nb = cols >> 8;
    constexpr int W = 8; // lanes per row (each covers one 16B ql chunk per block)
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

    // LDS float4 chunk indices within each 64-chunk (256-float) block.
    int xoff_a[4], xoff_b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        xoff_a[i] = (int)q6k_opt_swz_c4((uint32_t)((half * 8 + q) * 4 + i));
        xoff_b[i] = (int)q6k_opt_swz_c4((uint32_t)((half * 8 + 4 + q) * 4 + i));
    }

    const size_t rows_per_warp = 8u * (size_t)R;
    const size_t rows_per_block = (size_t)(BLK_THREADS / 64) * rows_per_warp;
    const size_t row0 = (size_t)blockIdx.x * rows_per_block + (size_t)warp * rows_per_warp;
    const size_t rstep = (size_t)gridDim.x * rows_per_block;
    const size_t last_row = (size_t)(rows - 1);

    for (size_t rb0 = row0; rb0 < (size_t)rows; rb0 += rstep) {
        const uint8_t* rptr[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            size_t rr = rb0 + (size_t)sub * R + (size_t)r;
            if (rr > last_row) rr = last_row;
            rptr[r] = w + rr * row_bytes;
        }

        float acc_main[R], acc_min[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) { acc_main[r] = 0.f; acc_min[r] = 0.f; }

        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const int lds_base = b * 64;
            float4 xa[4], xb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xa[i] = sx4[lds_base + xoff_a[i]];
                xb[i] = sx4[lds_base + xoff_b[i]];
            }
            const float sxA = sh_xsum[b * 16 + sum_idx_a];
            const float sxB = sh_xsum[b * 16 + sum_idx_b];

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = rptr[r] + (size_t)b * 210;
                uint4 qlv, qhv;
                __builtin_memcpy(&qlv, blk + ql_off, 16);
                __builtin_memcpy(&qhv, blk + qh_off, 16);
                uint16_t dh;
                __builtin_memcpy(&dh, blk + 208, 2);
                int8_t sca, scb;
                __builtin_memcpy(&sca, blk + sc_off_a, 1);
                __builtin_memcpy(&scb, blk + sc_off_b, 1);
                const float d = q6k_opt_f16_to_f32(dh);
                const float dscA = d * (float)sca, dscB = d * (float)scb;

                float pa0 = 0.f, pa1 = 0.f, pa2 = 0.f, pa3 = 0.f;
                float pb0 = 0.f, pb1 = 0.f, pb2 = 0.f, pb3 = 0.f;
                const uint32_t lw[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
                const uint32_t hw[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t l = lw[i], h = hw[i];
                    const uint32_t qa = (l & 0x0F0F0F0Fu) | (((h >> shA) & 0x03030303u) << 4);
                    const uint32_t qb = ((l >> 4) & 0x0F0F0F0Fu) | (((h >> shB) & 0x03030303u) << 4);
                    pa0 += q6k_opt_b0(qa) * xa[i].x;
                    pa1 += q6k_opt_b1(qa) * xa[i].y;
                    pa2 += q6k_opt_b2(qa) * xa[i].z;
                    pa3 += q6k_opt_b3(qa) * xa[i].w;
                    pb0 += q6k_opt_b0(qb) * xb[i].x;
                    pb1 += q6k_opt_b1(qb) * xb[i].y;
                    pb2 += q6k_opt_b2(qb) * xb[i].z;
                    pb3 += q6k_opt_b3(qb) * xb[i].w;
                }
                const float sa = (pa0 + pa1) + (pa2 + pa3);
                const float sb = (pb0 + pb1) + (pb2 + pb3);
                acc_main[r] = fmaf(dscA, sa, fmaf(dscB, sb, acc_main[r]));
                acc_min[r] = fmaf(dscA * 32.f, sxA, fmaf(dscB * 32.f, sxB, acc_min[r]));
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float val = acc_main[r] - acc_min[r];
            val += __shfl_xor(val, 4, 8);
            val += __shfl_xor(val, 2, 8);
            val += __shfl_xor(val, 1, 8);
            const size_t rr = rb0 + (size_t)sub * R + (size_t)r;
            if (lir == 0 && rr < (size_t)rows) y[rr] = val;
        }
    }
}

inline int q6k_opt_cu_count() {
    static const int cu = [] {
        int dev = 0;
        hipGetDevice(&dev);
        int n = 0;
        if (hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || n <= 0)
            return 60;
        return n;
    }();
    return cu;
}

// Dispatch to the bandwidth kernel only for shapes where it beats the baseline
// one-warp-per-row kernel. Returns true if a kernel was launched on stream.
inline bool try_launch(hipStream_t stream, const uint8_t* w, const float* x, float* y,
                       int rows, int cols, size_t row_bytes) {
    static const bool enabled = [] {
        const char* e = std::getenv("SI_Q6K_FAST_GEMV");
        return !(e && e[0] == '0');
    }();
    if (!enabled) return false;
    if (cols % 256 != 0 || row_bytes != (size_t)(cols >> 8) * 210u) return false;
    // LDS per block = cols*4 (sh_x) + (cols/16)*4 (sh_xsum) bytes.
    const size_t smem = (size_t)cols * 4 + (size_t)(cols >> 4) * 4;
    if (smem > 48u * 1024u) return false;
    // Pure runtime shape thresholds (chosen by microbenchmark sweep).
    if (rows < 4096 || cols < 1024) return false;

    constexpr int THR = 256;
    const size_t rpb2 = (size_t)(THR / 64) * 8 * 2; // R=2: 64 rows per block
    if (cols <= 4096) {
        const size_t rpb = rpb2;
        int grid = (int)(((size_t)rows + rpb - 1) / rpb);
        const int max_grid = q6k_opt_cu_count() * 24;
        if (grid > max_grid) grid = max_grid;
        q6k_pair_swar_gemv_kernel<2, THR><<<grid, THR, smem, stream>>>(
            w, x, y, rows, cols, row_bytes);
    } else {
        const size_t rpb = (size_t)(THR / 64) * 8 * 1;
        int grid = (int)(((size_t)rows + rpb - 1) / rpb);
        const int max_grid = q6k_opt_cu_count() * 16;
        if (grid > max_grid) grid = max_grid;
        q6k_pair_swar_gemv_kernel<1, THR><<<grid, THR, smem, stream>>>(
            w, x, y, rows, cols, row_bytes);
    }
    return true;
}

}  // namespace si_q6k_matvec_opt
