// Shallow Infra gfx906 QSA indexer fast kernels.
//
// Split out of gfx906_qsa_indexer.cpp so the indexer TU stays under the line
// cap.  All dims are runtime arguments; no model constants here.
//   * idx_select_fast2_kernel: same radix/cell semantics as the reference
//     selection, with warp-prefix radix bin scan (2 barrier pairs instead of
//     a 16-barrier Hillis-Steele scan) and a leaner chunked compaction scan.
#include "gfx906_qsa_indexer_abi.h"
#include "gfx906_qsa_indexer_fast.h"
#include "gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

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


// NP=2 variant of the LDS-tiled score kernel: 128 threads x 2 pools/thread
// (BN=256) so each LDS query float4 is reused for two pools.  Accumulation
// order per (m,h,p) is identical to the BN=128 kernel (d ascending).
template <int NH, int BQ>
__global__ void __launch_bounds__(128) idx_score_tiled_np2_kernel(
    const float * __restrict__ q, const float * __restrict__ pools,
    float * __restrict__ scores, int64_t * __restrict__ stats,
    int M, int pos0, int n_heads, int idx_dim, int kpool,
    int max_n_pool, int n_pool_stride, float scale) {
    (void)n_heads;
    constexpr int BN = 256;
    constexpr int DCH = 16;
    __shared__ float s_kt[DCH][BN + 1];
    __shared__ __align__(16) float s_q[NH][DCH][BQ];
    const int tid = static_cast<int>(threadIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * BQ;
    const int p_base = static_cast<int>(blockIdx.x) * BN;
    const int p0 = p_base + tid;
    const int p1 = p0 + 128;
    float acc0[NH][BQ], acc1[NH][BQ];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int g = 0; g < BQ; ++g) { acc0[h][g] = 0.0f; acc1[h][g] = 0.0f; }

    for (int d0 = 0; d0 < idx_dim; d0 += DCH) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j = tid + k * 128;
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
#pragma unroll
        for (int k = 0; k < (NH * DCH * BQ) / 128; ++k) {
            const int j = tid + k * 128;
            const int g = j % BQ;
            const int rem = j / BQ;
            const int dl = rem % DCH;
            const int h = rem / DCH;
            const int m = m0 + g;
            const int d = d0 + dl;
            s_q[h][dl][g] = (m < M && d < idx_dim)
                ? q[(static_cast<size_t>(m) * n_heads + h) * idx_dim + d] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int dl = 0; dl < DCH; ++dl) {
            const float kv0 = s_kt[dl][tid];
            const float kv1 = s_kt[dl][tid + 128];
#pragma unroll
            for (int h = 0; h < NH; ++h) {
#pragma unroll
                for (int g = 0; g < BQ; g += 4) {
                    const float4 qv = *reinterpret_cast<const float4 *>(&s_q[h][dl][g]);
                    acc0[h][g + 0] += qv.x * kv0;
                    acc0[h][g + 1] += qv.y * kv0;
                    acc0[h][g + 2] += qv.z * kv0;
                    acc0[h][g + 3] += qv.w * kv0;
                    acc1[h][g + 0] += qv.x * kv1;
                    acc1[h][g + 1] += qv.y * kv1;
                    acc1[h][g + 2] += qv.z * kv1;
                    acc1[h][g + 3] += qv.w * kv1;
                }
            }
        }
        __syncthreads();
    }

    int wrote = 0;
#pragma unroll
    for (int g = 0; g < BQ; ++g) {
        const int m = m0 + g;
        const int np_m = (m < M) ? ((pos0 + m + 1) / kpool) : 0;
        if (p0 < np_m) {
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < NH; ++h) sc += fmaxf(acc0[h][g], 0.0f);
            scores[static_cast<size_t>(m) * n_pool_stride + p0] = sc * scale;
            wrote++;
        }
        if (p1 < np_m) {
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < NH; ++h) sc += fmaxf(acc1[h][g], 0.0f);
            scores[static_cast<size_t>(m) * n_pool_stride + p1] = sc * scale;
            wrote++;
        }
    }
    __shared__ int s_cnt[128];
    s_cnt[tid] = wrote;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0 && stats && s_cnt[0] > 0) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]),
                  static_cast<unsigned long long>(s_cnt[0]));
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

}  // namespace


int si_gfx906_qsa_idx_score_np2_launch(
    void * stream, const float * q, const float * pools, float * scores,
    int64_t * stats, int M, int pos0, int n_heads, int idx_dim, int kpool,
    int max_n_pool, int n_pool_stride, float scale) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    dim3 grid((max_n_pool + 255) / 256, (M + 7) / 8);
    idx_score_tiled_np2_kernel<4, 8><<<grid, 128, 0, s>>>(
        q, pools, scores, stats, M, pos0, n_heads, idx_dim, kpool,
        max_n_pool, n_pool_stride, scale);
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
    idx_select_fast2_kernel<<<M, kBlock, 0, s>>>(
        q, pools, scores, sel_pools, pools_count, cells, cells_count, stats,
        pos0, n_heads, idx_dim, kpool, top_k_cells, n_pool_stride,
        pools_stride, cells_stride, dense_mode, scale, err_code);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_OK : SI_QSA_ERR_LAUNCH - static_cast<int>(err);
}
