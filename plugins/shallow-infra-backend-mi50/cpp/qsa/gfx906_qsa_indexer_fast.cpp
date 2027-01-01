// Shallow Infra gfx906 QSA indexer fast kernels.
//
// Split out of gfx906_qsa_indexer.cpp so the indexer TU stays under the line
// cap.  All dims are runtime arguments; no model constants here.
//   * idx_score_k256_kernel: 256-thread LDS-tiled batched score kernel
//     (BN=256 pools, BQ=8 queries, NH=4 heads, DCH=16 dims) with 2 pools x
//     4 queries x NH accumulators per thread and coalesced query-tile loads;
//     bitwise identical accumulation order to the old tiled kernels.
//   * idx_select_fast2_kernel: same radix/cell semantics as the reference
//     selection, with warp-prefix radix bin scan (2 barrier pairs instead of
//     a 16-barrier Hillis-Steele scan) and a leaner chunked compaction scan.
#include "qsa/gfx906_qsa_indexer_abi.h"
#include "core/gfx906_graph_abi.h"
#include "qsa/gfx906_qsa_indexer_fast.h"
#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

using namespace qsa_dev;

namespace {

constexpr int kBlock = 256;
constexpr int kWarp = 64;
constexpr int kWarps = kBlock / kWarp;

__device__ __forceinline__ int warp_exclusive_prefix_fast(int v, int lane) {
    int inc = v;
#pragma unroll
    for (int off = 1; off < kWarp; off <<= 1) {
        const int n = __shfl_up(inc, off, kWarp);
        if (lane >= off) inc += n;
    }
    return inc - v;
}


// 256-thread LDS-tiled score kernel: BQ=8 queries x BN=256 pools x NH=4
// heads per block, DCH=16 dims/tile.  Each thread owns 2 pools x 4 queries x
// NH heads (32 accumulators), so a 256-thread block keeps 3 blocks (12
// waves) resident per CU instead of 6 waves for the 128-thread version, while
// preserving the exact per-(m,h,p) d-ascending accumulation order and the
// same LDS-reads-per-FMA ratio.  Query tile loads are coalesced float4.
template <int NH, int QHG>
__global__ void __launch_bounds__(128 * QHG) idx_score_k256_kernel(
    const float * __restrict__ q, const float * __restrict__ pools,
    float * __restrict__ scores, int64_t * __restrict__ stats,
    int M, int pos0, int n_heads, int idx_dim, int kpool,
    int max_n_pool, int n_pool_stride, float scale) {
    (void)n_heads;
    constexpr int BQ = 4 * QHG;          // queries per block (8 or 16)
    constexpr int THREADS = 128 * QHG;   // 256 or 512 threads
    constexpr int BN = 256;
    constexpr int DCH = 16;
    // QHG=4 (512 threads) uses a 258-float padded pool-tile row to spread
    // the scalar smem stores across banks; the old 256-thread path keeps the
    // exact original stride.
    constexpr int PS = (QHG == 4) ? (BN + 2) : BN;
    __shared__ __align__(16) float s_kt[DCH][PS];
    __shared__ __align__(16) float s_q[NH][DCH][BQ];
    const int tid = static_cast<int>(threadIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * BQ;
    const int p_base = static_cast<int>(blockIdx.x) * BN;
    const int pt = tid & 127;
    const int qh = tid >> 7;
    const int p0l = pt * 2;
    const int g0 = qh * 4;
    float acc[NH][4][2];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[h][g][r] = 0.0f;

    for (int d0 = 0; d0 < idx_dim; d0 += DCH) {
#pragma unroll
        for (int k = 0; k < 8 / QHG; ++k) {
            const int j = tid + k * THREADS;
            const int pl = j >> 2;
            const int d4 = (j & 3) << 2;
            const int pg = p_base + pl;
            const int d = d0 + d4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pg < max_n_pool) {
                if (d + 3 < idx_dim) {
                    v = *reinterpret_cast<const float4 *>(
                        pools + static_cast<size_t>(pg) * idx_dim + d);
                } else if (d < idx_dim) {
                    const float * src = pools + static_cast<size_t>(pg) * idx_dim + d;
                    v.x = src[0];
                    if (d + 1 < idx_dim) v.y = src[1];
                    if (d + 2 < idx_dim) v.z = src[2];
                }
            }
            s_kt[d4 + 0][pl] = v.x;
            s_kt[d4 + 1][pl] = v.y;
            s_kt[d4 + 2][pl] = v.z;
            s_kt[d4 + 3][pl] = v.w;
        }
        if (tid < 64 * QHG) {
            const int d4 = (tid & 3) << 2;
            const int g = (tid >> 2) & (BQ - 1);
            const int h = tid / (4 * BQ);
            const int m = m0 + g;
            const int d = d0 + d4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < M) {
                if (d + 3 < idx_dim) {
                    v = *reinterpret_cast<const float4 *>(
                        q + (static_cast<size_t>(m) * n_heads + h) * idx_dim + d);
                } else if (d < idx_dim) {
                    const float * src = q + (static_cast<size_t>(m) * n_heads + h) * idx_dim + d;
                    v.x = src[0];
                    if (d + 1 < idx_dim) v.y = src[1];
                    if (d + 2 < idx_dim) v.z = src[2];
                }
            }
            s_q[h][d4 + 0][g] = v.x;
            s_q[h][d4 + 1][g] = v.y;
            s_q[h][d4 + 2][g] = v.z;
            s_q[h][d4 + 3][g] = v.w;
        }
        __syncthreads();
#pragma unroll
        for (int dl = 0; dl < DCH; ++dl) {
            const float2 pv = *reinterpret_cast<const float2 *>(&s_kt[dl][p0l]);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float4 qv = *reinterpret_cast<const float4 *>(&s_q[h][dl][g0]);
                acc[h][0][0] += qv.x * pv.x;
                acc[h][0][1] += qv.x * pv.y;
                acc[h][1][0] += qv.y * pv.x;
                acc[h][1][1] += qv.y * pv.y;
                acc[h][2][0] += qv.z * pv.x;
                acc[h][2][1] += qv.z * pv.y;
                acc[h][3][0] += qv.w * pv.x;
                acc[h][3][1] += qv.w * pv.y;
            }
        }
        __syncthreads();
    }

    int wrote = 0;
    const bool align2 = ((n_pool_stride & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int m = m0 + g0 + g;
        const int np_m = (m < M) ? ((pos0 + m + 1) / kpool) : 0;
        const int p0 = p_base + p0l;
        if (p0 + 2 <= np_m && align2) {
            float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                sc0 += fmaxf(acc[h][g][0], 0.0f);
                sc1 += fmaxf(acc[h][g][1], 0.0f);
            }
            *reinterpret_cast<float2 *>(
                scores + static_cast<size_t>(m) * n_pool_stride + p0) =
                make_float2(sc0 * scale, sc1 * scale);
            wrote += 2;
        } else {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int p = p0 + r;
                if (p < np_m) {
                    float sc = 0.0f;
#pragma unroll
                    for (int h = 0; h < NH; ++h) sc += fmaxf(acc[h][g][r], 0.0f);
                    scores[static_cast<size_t>(m) * n_pool_stride + p] = sc * scale;
                    wrote++;
                }
            }
        }
    }
    const int wid = tid >> 6;
    const float wsum = wave_sum(static_cast<float>(wrote));
    __shared__ int s_wcnt[2 * QHG];
    if ((tid & 63) == 0) s_wcnt[wid] = static_cast<int>(wsum);
    __syncthreads();
    if (tid == 0 && stats) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 2 * QHG; ++w) tot += s_wcnt[w];
        if (tot > 0)
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]),
                      static_cast<unsigned long long>(tot));
    }
}

// FP16 dot2 variant of the score kernel: same tiling/thread mapping, but
// q and pool tiles are converted to half2 on the shared-memory store and the
// inner d loop accumulates d-pairs with v_dot2_f32_f16 (~2x FMA throughput,
// half the LDS traffic).  Operands are rounded to fp16, so scores are close
// to but not bit-identical with the F32 path; the F32 path stays available
// via SI_QSA_IDX_SCORE_F16=0.
template <int NH, int QHG>
__global__ void __launch_bounds__(128 * QHG) idx_score_f16_kernel(
    const float * __restrict__ q, const float * __restrict__ pools,
    float * __restrict__ scores, int64_t * __restrict__ stats,
    int M, int pos0, int n_heads, int idx_dim, int kpool,
    int max_n_pool, int n_pool_stride, float scale) {
    (void)n_heads;
    constexpr int BQ = 4 * QHG;
    constexpr int THREADS = 128 * QHG;
    constexpr int BN = 256;
    constexpr int DCH = 16;
    constexpr int DH = DCH / 2;
    constexpr int PS = (QHG == 4) ? (BN + 2) : BN;
    __shared__ __align__(16) __half2 s_kt[DH][PS];
    __shared__ __align__(16) __half2 s_q[NH][DH][BQ];
    const int tid = static_cast<int>(threadIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * BQ;
    const int p_base = static_cast<int>(blockIdx.x) * BN;
    const int pt = tid & 127;
    const int qh = tid >> 7;
    const int p0l = pt * 2;
    const int g0 = qh * 4;
    float acc[NH][4][2];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[h][g][r] = 0.0f;

    for (int d0 = 0; d0 < idx_dim; d0 += DCH) {
#pragma unroll
        for (int k = 0; k < 8 / QHG; ++k) {
            const int j = tid + k * THREADS;
            const int pl = j >> 2;
            const int d4 = (j & 3) << 2;
            const int pg = p_base + pl;
            const int d = d0 + d4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (pg < max_n_pool) {
                if (d + 3 < idx_dim) {
                    v = *reinterpret_cast<const float4 *>(
                        pools + static_cast<size_t>(pg) * idx_dim + d);
                } else if (d < idx_dim) {
                    const float * src = pools + static_cast<size_t>(pg) * idx_dim + d;
                    v.x = src[0];
                    if (d + 1 < idx_dim) v.y = src[1];
                    if (d + 2 < idx_dim) v.z = src[2];
                }
            }
            s_kt[(d4 >> 1) + 0][pl] = __floats2half2_rn(v.x, v.y);
            s_kt[(d4 >> 1) + 1][pl] = __floats2half2_rn(v.z, v.w);
        }
        if (tid < 64 * QHG) {
            const int d4 = (tid & 3) << 2;
            const int g = (tid >> 2) & (BQ - 1);
            const int h = tid / (4 * BQ);
            const int m = m0 + g;
            const int d = d0 + d4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < M) {
                if (d + 3 < idx_dim) {
                    v = *reinterpret_cast<const float4 *>(
                        q + (static_cast<size_t>(m) * n_heads + h) * idx_dim + d);
                } else if (d < idx_dim) {
                    const float * src = q + (static_cast<size_t>(m) * n_heads + h) * idx_dim + d;
                    v.x = src[0];
                    if (d + 1 < idx_dim) v.y = src[1];
                    if (d + 2 < idx_dim) v.z = src[2];
                }
            }
            s_q[h][(d4 >> 1) + 0][g] = __floats2half2_rn(v.x, v.y);
            s_q[h][(d4 >> 1) + 1][g] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
#pragma unroll
        for (int dl = 0; dl < DH; ++dl) {
            __half2 pv[2];
            __builtin_memcpy(pv, &s_kt[dl][p0l], sizeof(pv));
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                __half2 qv[4];
                __builtin_memcpy(qv, &s_q[h][dl][g0], sizeof(qv));
                acc[h][0][0] = __builtin_amdgcn_fdot2(qv[0], pv[0], acc[h][0][0], 0);
                acc[h][0][1] = __builtin_amdgcn_fdot2(qv[0], pv[1], acc[h][0][1], 0);
                acc[h][1][0] = __builtin_amdgcn_fdot2(qv[1], pv[0], acc[h][1][0], 0);
                acc[h][1][1] = __builtin_amdgcn_fdot2(qv[1], pv[1], acc[h][1][1], 0);
                acc[h][2][0] = __builtin_amdgcn_fdot2(qv[2], pv[0], acc[h][2][0], 0);
                acc[h][2][1] = __builtin_amdgcn_fdot2(qv[2], pv[1], acc[h][2][1], 0);
                acc[h][3][0] = __builtin_amdgcn_fdot2(qv[3], pv[0], acc[h][3][0], 0);
                acc[h][3][1] = __builtin_amdgcn_fdot2(qv[3], pv[1], acc[h][3][1], 0);
            }
        }
        __syncthreads();
    }

    int wrote = 0;
    const bool align2 = ((n_pool_stride & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int m = m0 + g0 + g;
        const int np_m = (m < M) ? ((pos0 + m + 1) / kpool) : 0;
        const int p0 = p_base + p0l;
        if (p0 + 2 <= np_m && align2) {
            float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                sc0 += fmaxf(acc[h][g][0], 0.0f);
                sc1 += fmaxf(acc[h][g][1], 0.0f);
            }
            *reinterpret_cast<float2 *>(
                scores + static_cast<size_t>(m) * n_pool_stride + p0) =
                make_float2(sc0 * scale, sc1 * scale);
            wrote += 2;
        } else {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int p = p0 + r;
                if (p < np_m) {
                    float sc = 0.0f;
#pragma unroll
                    for (int h = 0; h < NH; ++h) sc += fmaxf(acc[h][g][r], 0.0f);
                    scores[static_cast<size_t>(m) * n_pool_stride + p] = sc * scale;
                    wrote++;
                }
            }
        }
    }
    const int wid = tid >> 6;
    const float wsum = wave_sum(static_cast<float>(wrote));
    __shared__ int s_wcnt[2 * QHG];
    if ((tid & 63) == 0) s_wcnt[wid] = static_cast<int>(wsum);
    __syncthreads();
    if (tid == 0 && stats) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 2 * QHG; ++w) tot += s_wcnt[w];
        if (tot > 0)
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]),
                      static_cast<unsigned long long>(tot));
    }
}

__global__ void idx_select_fast2_kernel(
    const float * __restrict__ q, const float * __restrict__ pools,
    const float * __restrict__ scores, int32_t * __restrict__ sel_pools,
    int32_t * __restrict__ pools_count, int32_t * __restrict__ cells,
    int32_t * __restrict__ cells_count, int64_t * __restrict__ stats,
    int pos0, int n_heads, int idx_dim, int kpool, int top_k_cells,
    int n_pool_stride, int pools_stride, int cells_stride, int dense_mode,
    float scale, int32_t * __restrict__ err_code) {
    (void)q; (void)pools; (void)n_heads; (void)idx_dim; (void)scale;
    constexpr int kHistGroups = 8;
    constexpr int kHistStride = 257;
    __shared__ int hist[kHistGroups][kHistStride];
    __shared__ int warp_bin_tot[kWarps];
    __shared__ int wtot_eq[kWarps];
    __shared__ int wtot_sel[kWarps];
    __shared__ int s_prefix, s_rank;
    const int m = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarp - 1), wid = tid >> 6;
    const int n_cells = pos0 + m + 1, n_pool = n_cells / kpool;
    const int keep = min(n_pool, top_k_cells / kpool);
    const bool dense = (dense_mode != 0) || (n_cells <= top_k_cells);
    const int tail_start = n_pool * kpool;
    const int tail = n_cells - tail_start;
    const int total_cells = keep * kpool + tail;
    int32_t * sel = sel_pools + static_cast<size_t>(m) * pools_stride;
    int32_t * out = cells + static_cast<size_t>(m) * cells_stride;

    if ((dense ? n_cells : total_cells) > cells_stride) {
        if (tid == 0 && err_code) *err_code = SI_QSA_ERR_CAP;
        return;
    }
    if (dense || n_pool == 0 || keep == 0) {
        const int first = (dense || n_pool == 0) ? 0 : tail_start;
        const int cnt = (dense || n_pool == 0) ? n_cells : tail;
        for (int j = tid; j < cnt; j += kBlock) out[j] = first + j;
        if (tid == 0) {
            pools_count[m] = 0; cells_count[m] = cnt;
            if (stats) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&stats[0]), 1ULL);
                atomicAdd(reinterpret_cast<unsigned long long *>(&stats[2]), (unsigned long long)cnt);
            }
        }
        return;
    }
    if (keep > pools_stride) {
        if (tid == 0 && err_code) *err_code = SI_QSA_ERR_CAP;
        return;
    }

    // ---- radix select: exact keep-th largest score key ----
    const float * sm = scores + static_cast<size_t>(m) * n_pool_stride;
    uint32_t prefix = 0;
    int rank = keep;
    if (tid == 0) { s_prefix = 0; s_rank = keep; }
    __syncthreads();
    const int hgrp = (tid >> 4) & 7;  // 8 padded copies, 16-lane groups
    const int bin = 255 - tid;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = tid; i < kHistGroups * kHistStride; i += kBlock)
            hist[i / kHistStride][i % kHistStride] = 0;
        __syncthreads();
        // Issue 4 score loads per thread before the atomics so the global
        // latency of the row scan is overlapped.
        const int step4 = kBlock * 4;
        int p = tid;
        for (; p + 3 * kBlock < n_pool; p += step4) {
            const uint32_t k0 = f32_to_ordered(sm[p]);
            const uint32_t k1 = f32_to_ordered(sm[p + kBlock]);
            const uint32_t k2 = f32_to_ordered(sm[p + 2 * kBlock]);
            const uint32_t k3 = f32_to_ordered(sm[p + 3 * kBlock]);
            if (pass == 0 || (k0 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k0 >> shift) & 255u], 1);
            if (pass == 0 || (k1 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k1 >> shift) & 255u], 1);
            if (pass == 0 || (k2 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k2 >> shift) & 255u], 1);
            if (pass == 0 || (k3 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k3 >> shift) & 255u], 1);
        }
        for (; p < n_pool; p += kBlock) {
            const uint32_t key = f32_to_ordered(sm[p]);
            if (pass == 0 || (key >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(key >> shift) & 255u], 1);
        }
        __syncthreads();
        int bin_cnt = 0;
#pragma unroll
        for (int g = 0; g < kHistGroups; ++g) bin_cnt += hist[g][bin];
        const int ex = warp_exclusive_prefix_fast(bin_cnt, lane);
        if (lane == kWarp - 1) warp_bin_tot[wid] = ex + bin_cnt;
        __syncthreads();
        int before_w = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w < wid) before_w += warp_bin_tot[w];
        }
        const int before = before_w + ex;
        const int pass_rank = rank;
        if (bin_cnt > 0 && before < pass_rank && pass_rank <= before + bin_cnt) {
            s_prefix = static_cast<int>((prefix << 8) | static_cast<uint32_t>(bin));
            s_rank = pass_rank - before;
        }
        __syncthreads();
        prefix = static_cast<uint32_t>(s_prefix);
        rank = s_rank;
        __syncthreads();  // protect hist before next pass zeroes it
    }
    const uint32_t cut = prefix;
    const int need_eq = rank;

    // ---- ordered compaction: greater-than cut first, then first need_eq
    //      equal-cutoff pools by ascending pool index ----
    int eq_before = 0;
    int sel_base = 0;
    uint32_t key_next = 0;
    if (tid < n_pool) key_next = f32_to_ordered(sm[tid]);
    for (int base = 0; base < n_pool; base += kBlock) {
        const int p = base + tid;
        const uint32_t key = key_next;
        const int pnext = base + kBlock + tid;
        if (pnext < n_pool) key_next = f32_to_ordered(sm[pnext]);
        bool gt = false, eq = false;
        if (p < n_pool) {
            gt = key > cut;
            eq = key == cut;
        }
        const int eq_flag = eq ? 1 : 0;
        const int ex = warp_exclusive_prefix_fast(eq_flag, lane);
        if (lane == kWarp - 1) wtot_eq[wid] = ex + eq_flag;
        __syncthreads();
        int eq_off = 0, eq_total = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w == wid) eq_off = eq_total;
            eq_total += wtot_eq[w];
        }
        const int eq_excl = eq_off + ex;
        const bool selected = gt || (eq && (eq_before + eq_excl) < need_eq);
        const int sel_flag = selected ? 1 : 0;
        const int sx = warp_exclusive_prefix_fast(sel_flag, lane);
        if (lane == kWarp - 1) wtot_sel[wid] = sx + sel_flag;
        __syncthreads();
        int sel_off = 0, sel_total = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w == wid) sel_off = sel_total;
            sel_total += wtot_sel[w];
        }
        if (selected) sel[sel_base + sel_off + sx] = p;
        eq_before += eq_total;
        sel_base += sel_total;
    }

    // ---- expand selected pools (+ tail) into sorted unique cells ----
    for (int j = tid; j < keep; j += kBlock) {
        const int base_cell = sel[j] * kpool;
        const int dst = j * kpool;
        for (int c = 0; c < kpool; ++c) out[dst + c] = base_cell + c;
    }
    const int tail_dst = keep * kpool;
    for (int j = tid; j < tail; j += kBlock) out[tail_dst + j] = tail_start + j;

    if (tid == 0) {
        pools_count[m] = keep;
        cells_count[m] = total_cells;
        if (stats) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[0]), 1ULL);
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[2]),
                      static_cast<unsigned long long>(total_cells));
        }
    }
}


__global__ void idx_select_opt_kernel(
    const float * __restrict__ q, const float * __restrict__ pools,
    const float * __restrict__ scores, int32_t * __restrict__ sel_pools,
    int32_t * __restrict__ pools_count, int32_t * __restrict__ cells,
    int32_t * __restrict__ cells_count, int64_t * __restrict__ stats,
    int pos0, int n_heads, int idx_dim, int kpool, int top_k_cells,
    int n_pool_stride, int pools_stride, int cells_stride, int dense_mode,
    float scale, int32_t * __restrict__ err_code) {
    (void)q; (void)pools; (void)n_heads; (void)idx_dim; (void)scale;
    constexpr int kHistGroups = 8;
    constexpr int kHistStride = 257;
    __shared__ int hist[kHistGroups][kHistStride];
    __shared__ int warp_bin_tot[kWarps];
    __shared__ int wtot_eq[kWarps];
    __shared__ int wtot_sel[kWarps];
    __shared__ int s_prefix, s_rank;
    const int m = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarp - 1), wid = tid >> 6;
    const int n_cells = pos0 + m + 1, n_pool = n_cells / kpool;
    const int keep = min(n_pool, top_k_cells / kpool);
    const bool dense = (dense_mode != 0) || (n_cells <= top_k_cells);
    const int tail_start = n_pool * kpool;
    const int tail = n_cells - tail_start;
    const int total_cells = keep * kpool + tail;
    int32_t * sel = sel_pools + static_cast<size_t>(m) * pools_stride;
    int32_t * out = cells + static_cast<size_t>(m) * cells_stride;

    if ((dense ? n_cells : total_cells) > cells_stride) {
        if (tid == 0 && err_code) *err_code = SI_QSA_ERR_CAP;
        return;
    }
    if (dense || n_pool == 0 || keep == 0) {
        const int first = (dense || n_pool == 0) ? 0 : tail_start;
        const int cnt = (dense || n_pool == 0) ? n_cells : tail;
        for (int j = tid; j < cnt; j += kBlock) out[j] = first + j;
        if (tid == 0) {
            pools_count[m] = 0; cells_count[m] = cnt;
            if (stats) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&stats[0]), 1ULL);
                atomicAdd(reinterpret_cast<unsigned long long *>(&stats[2]), (unsigned long long)cnt);
            }
        }
        return;
    }
    if (keep > pools_stride) {
        if (tid == 0 && err_code) *err_code = SI_QSA_ERR_CAP;
        return;
    }

    // ---- radix select: exact keep-th largest score key ----
    const float * sm = scores + static_cast<size_t>(m) * n_pool_stride;
    uint32_t prefix = 0;
    int rank = keep;
    if (tid == 0) { s_prefix = 0; s_rank = keep; }
    __syncthreads();
    const int hgrp = (tid >> 4) & 7;  // 8 padded copies, 16-lane groups
    const int bin = 255 - tid;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = tid; i < kHistGroups * kHistStride; i += kBlock)
            hist[i / kHistStride][i % kHistStride] = 0;
        __syncthreads();
        // Issue 4 score loads per thread before the atomics so the global
        // latency of the row scan is overlapped.
        const int step4 = kBlock * 4;
        int p = tid;
        for (; p + 3 * kBlock < n_pool; p += step4) {
            const uint32_t k0 = f32_to_ordered(sm[p]);
            const uint32_t k1 = f32_to_ordered(sm[p + kBlock]);
            const uint32_t k2 = f32_to_ordered(sm[p + 2 * kBlock]);
            const uint32_t k3 = f32_to_ordered(sm[p + 3 * kBlock]);
            if (pass == 0 || (k0 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k0 >> shift) & 255u], 1);
            if (pass == 0 || (k1 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k1 >> shift) & 255u], 1);
            if (pass == 0 || (k2 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k2 >> shift) & 255u], 1);
            if (pass == 0 || (k3 >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(k3 >> shift) & 255u], 1);
        }
        for (; p < n_pool; p += kBlock) {
            const uint32_t key = f32_to_ordered(sm[p]);
            if (pass == 0 || (key >> (shift + 8)) == prefix)
                atomicAdd(&hist[hgrp][(key >> shift) & 255u], 1);
        }
        __syncthreads();
        int bin_cnt = 0;
#pragma unroll
        for (int g = 0; g < kHistGroups; ++g) bin_cnt += hist[g][bin];
        const int ex = warp_exclusive_prefix_fast(bin_cnt, lane);
        if (lane == kWarp - 1) warp_bin_tot[wid] = ex + bin_cnt;
        __syncthreads();
        int before_w = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w < wid) before_w += warp_bin_tot[w];
        }
        const int before = before_w + ex;
        const int pass_rank = rank;
        if (bin_cnt > 0 && before < pass_rank && pass_rank <= before + bin_cnt) {
            s_prefix = static_cast<int>((prefix << 8) | static_cast<uint32_t>(bin));
            s_rank = pass_rank - before;
        }
        __syncthreads();
        prefix = static_cast<uint32_t>(s_prefix);
        rank = s_rank;
        __syncthreads();  // protect hist before next pass zeroes it
    }
    const uint32_t cut = prefix;
    const int need_eq = rank;

    // ---- ordered compaction: greater-than cut first, then first need_eq
    //      equal-cutoff pools by ascending pool index ----
    // ---- ordered compaction: greater-than cut first, then first need_eq
    //      equal-cutoff pools by ascending pool index.  4 consecutive pools
    //      per thread (1024-pool chunks) cuts barrier/load overhead 4x while
    //      preserving the exact ascending order and tie semantics. ----
    int eq_before = 0;
    int sel_base = 0;
    const bool align4 = ((reinterpret_cast<uintptr_t>(sm) & 15u) == 0);
    for (int base = 0; base < n_pool; base += kBlock * 4) {
        const int p0 = base + tid * 4;
        bool gt[4] = {false, false, false, false};
        bool eq[4] = {false, false, false, false};
        if (p0 + 3 < n_pool && align4) {
            float4 f;
            __builtin_memcpy(&f, sm + p0, 16);
            const uint32_t k[4] = {f32_to_ordered(f.x), f32_to_ordered(f.y),
                                   f32_to_ordered(f.z), f32_to_ordered(f.w)};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                gt[u] = k[u] > cut;
                eq[u] = k[u] == cut;
            }
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (p0 + u < n_pool) {
                    const uint32_t k = f32_to_ordered(sm[p0 + u]);
                    gt[u] = k > cut;
                    eq[u] = k == cut;
                }
            }
        }
        int eq_local[4], eq_tot = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            eq_local[u] = eq_tot;
            eq_tot += eq[u] ? 1 : 0;
        }
        const int ex = warp_exclusive_prefix_fast(eq_tot, lane);
        if (lane == kWarp - 1) wtot_eq[wid] = ex + eq_tot;
        __syncthreads();
        int eq_off = 0, eq_total = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w == wid) eq_off = eq_total;
            eq_total += wtot_eq[w];
        }
        const int eq_base = eq_before + eq_off + ex;
        bool selected[4];
        int sel_local[4], sel_cnt = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const bool sl = eq[u] ? ((eq_base + eq_local[u]) < need_eq) : gt[u];
            selected[u] = sl;
            sel_local[u] = sel_cnt;
            sel_cnt += sl ? 1 : 0;
        }
        const int sx = warp_exclusive_prefix_fast(sel_cnt, lane);
        if (lane == kWarp - 1) wtot_sel[wid] = sx + sel_cnt;
        __syncthreads();
        int sel_off = 0, sel_total = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w == wid) sel_off = sel_total;
            sel_total += wtot_sel[w];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (selected[u])
                sel[sel_base + sel_off + sx + sel_local[u]] = p0 + u;
        }
        eq_before += eq_total;
        sel_base += sel_total;
    }

    __syncthreads();  // sel[] writes must be visible to expansion threads
    // ---- expand selected pools (+ tail) into sorted unique cells ----
    for (int j = tid; j < keep; j += kBlock) {
        const int base_cell = sel[j] * kpool;
        const int dst = j * kpool;
        for (int c = 0; c < kpool; ++c) out[dst + c] = base_cell + c;
    }
    const int tail_dst = keep * kpool;
    for (int j = tid; j < tail; j += kBlock) out[tail_dst + j] = tail_start + j;

    if (tid == 0) {
        pools_count[m] = keep;
        cells_count[m] = total_cells;
        if (stats) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[0]), 1ULL);
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[2]),
                      static_cast<unsigned long long>(total_cells));
        }
    }
}


}  // namespace


int si_gfx906_qsa_idx_score_k256_launch(
    void * stream, const float * q, const float * pools, float * scores,
    int64_t * stats, int M, int pos0, int n_heads, int idx_dim, int kpool,
    int max_n_pool, int n_pool_stride, float scale) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    static const int score512_env = [] {
        const char * e = std::getenv("SI_QSA_IDX_SCORE512");
        if (!e || !e[0]) return 1;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    static const int score_f16_env = [] {
        const char * e = std::getenv("SI_QSA_IDX_SCORE_F16");
        if (!e || !e[0]) return 1;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    // BQ16/512-thread wins once the pool grid is large enough to fill both
    // blocks per CU (~>= 8K pools); smaller contexts keep the 256-thread path.
    if (score512_env && M >= 16 && max_n_pool >= 8192) {
        dim3 grid((max_n_pool + 255) / 256, (M + 15) / 16);
        if (score_f16_env)
            idx_score_f16_kernel<4, 4><<<grid, 512, 0, s>>>(
                q, pools, scores, stats, M, pos0, n_heads, idx_dim, kpool,
                max_n_pool, n_pool_stride, scale);
        else
            idx_score_k256_kernel<4, 4><<<grid, 512, 0, s>>>(
                q, pools, scores, stats, M, pos0, n_heads, idx_dim, kpool,
                max_n_pool, n_pool_stride, scale);
    } else {
        dim3 grid((max_n_pool + 255) / 256, (M + 7) / 8);
        idx_score_k256_kernel<4, 2><<<grid, 256, 0, s>>>(
            q, pools, scores, stats, M, pos0, n_heads, idx_dim, kpool,
            max_n_pool, n_pool_stride, scale);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_OK : SI_QSA_ERR_LAUNCH - static_cast<int>(err);
}

int si_gfx906_qsa_idx_select_fast_launch(
    void * stream, const float * q, const float * pools, const float * scores,
    int32_t * sel_pools, int32_t * pools_count, int32_t * cells,
    int32_t * cells_count, int64_t * stats, int pos0, int n_heads,
    int idx_dim, int kpool, int top_k_cells, int n_pool_stride,
    int pools_stride, int cells_stride, int dense_mode, float scale,
    int32_t * err_code, int M) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    static const int selopt_env = [] {
        const char * e = std::getenv("SI_QSA_IDX_SELOPT");
        if (!e || !e[0]) return 1;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    si_hip_gfx906_graph_annotate_next_arg(19, 8, "pos0");
    if (selopt_env) {
        idx_select_opt_kernel<<<M, kBlock, 0, s>>>(
            q, pools, scores, sel_pools, pools_count, cells, cells_count, stats,
            pos0, n_heads, idx_dim, kpool, top_k_cells, n_pool_stride,
            pools_stride, cells_stride, dense_mode, scale, err_code);
    } else {
        idx_select_fast2_kernel<<<M, kBlock, 0, s>>>(
            q, pools, scores, sel_pools, pools_count, cells, cells_count, stats,
            pos0, n_heads, idx_dim, kpool, top_k_cells, n_pool_stride,
            pools_stride, cells_stride, dense_mode, scale, err_code);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_OK : SI_QSA_ERR_LAUNCH - static_cast<int>(err);
}
