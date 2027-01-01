// Shallow Infra gfx906 QSA lightning indexer kernels (W2).
//
// Pure device computation for: raw idx_k append, kpool mean-pool + RMSNorm +
// partial RoPE, idx_q norm/RoPE, per-pool ReLU scoring, device radix top-k
// with reference-identical tie-break (score desc, pool index asc), and sorted
// cell expansion with the incomplete tail always retained.
//
// All dims are runtime arguments; there are no model constants here.
// Oracle semantics: engine/qsa_indexer.hpp (read-only reference).
#include "qsa/gfx906_qsa_indexer_abi.h"
#include "core/gfx906_graph_abi.h"
#include "qsa/gfx906_qsa_indexer_fast.h"
#include "core/mi50_card_api.h"

#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

using namespace qsa_dev;

namespace {

constexpr int kBlock = 256;
constexpr int kWarp = 64;
constexpr int kWarps = kBlock / kWarp;

// ---------------------------------------------------------------------------
// 1) Raw idx_k append
// ---------------------------------------------------------------------------
__global__ void idx_raw_append_kernel(const float * __restrict__ raw_new,
                                      float * __restrict__ raw_cache,
                                      int M, int pos0, int idx_dim,
                                      int raw_rows) {
    const size_t total = static_cast<size_t>(M) * idx_dim;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < total; e += stride) {
        const int i = static_cast<int>(e / static_cast<size_t>(idx_dim));
        const int d = static_cast<int>(e % static_cast<size_t>(idx_dim));
        const int row = raw_rows > 0 ? ((pos0 + i) % raw_rows) : (pos0 + i);
        raw_cache[static_cast<size_t>(row) * idx_dim + d] = raw_new[e];
    }
}

// ---------------------------------------------------------------------------
// 2) Mean-pool one completed block, then RMSNorm + partial RoPE.
//    One block per new pool b; pool index == block index b.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void rope_neox_qsa_indexer(float * row, int rope_dim,
                                                      int pos, float base) {
    if (rope_dim <= 0) return;
    const int half = rope_dim / 2;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= half) return;
    const float theta_scale = powf(base, -2.0f / static_cast<float>(rope_dim));
    for (int i = tid; i < half; i += static_cast<int>(blockDim.x)) {
        const float theta = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(i));
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = row[i];
        const float x1 = row[i + half];
        row[i] = x0 * c - x1 * s;
        row[i + half] = x0 * s + x1 * c;
    }
}

__global__ void idx_pool_blocks_kernel(float * __restrict__ raw_cache,
                                       float * __restrict__ pools,
                                       int b_first, int n_new,
                                       int kpool, int idx_dim,
                                       const float * __restrict__ norm_w,
                                       int rope_dim, float rope_base, float eps,
                                       int raw_rows) {
    const int local = static_cast<int>(blockIdx.x);
    if (local >= n_new) return;
    const int b = b_first + local;

    extern __shared__ float smem[];
    float * mean = smem;
    float * scratch = smem + idx_dim;

    const int src_block = raw_rows > 0 ? (b % (raw_rows / kpool)) : b;
    const float * src = raw_cache + static_cast<size_t>(src_block) * kpool * idx_dim;
    for (int d = static_cast<int>(threadIdx.x); d < idx_dim; d += kBlock) {
        float acc = 0.0f;
        for (int r = 0; r < kpool; ++r) acc += src[static_cast<size_t>(r) * idx_dim + d];
        mean[d] = acc / static_cast<float>(kpool);
    }
    __syncthreads();

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < idx_dim; d += kBlock) {
        const float v = mean[d];
        ss += v * v;
    }
    const float total = block_sum(ss, scratch);
    const float inv = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    for (int d = static_cast<int>(threadIdx.x); d < idx_dim; d += kBlock) {
        const float w = norm_w ? norm_w[d] : 1.0f;
        mean[d] = mean[d] * inv * w;
    }
    __syncthreads();

    rope_neox_qsa_indexer(mean, rope_dim, b * kpool, rope_base);
    __syncthreads();

    float * dst = pools + static_cast<size_t>(b) * idx_dim;
    for (int d = static_cast<int>(threadIdx.x); d < idx_dim; d += kBlock) dst[d] = mean[d];
}

// ---------------------------------------------------------------------------
// 3) idx_q per-head RMSNorm + partial RoPE (one block per (token, head)).
// ---------------------------------------------------------------------------
__global__ void idx_prepare_q_kernel(const float * __restrict__ q_in,
                                     float * __restrict__ q_out,
                                     int M, int pos0, int n_heads, int idx_dim,
                                     const float * __restrict__ norm_w,
                                     int rope_dim, float rope_base, float eps) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    extern __shared__ float scratch[];
    float * ctab = scratch + kWarps;
    const int half = rope_dim / 2;
    float * stab = ctab + half;
    if (rope_dim > 0 && tid < half) {
        const float theta_scale = powf(rope_base, -2.0f / static_cast<float>(rope_dim));
        const float pos = static_cast<float>(pos0 + m);
        for (int i = tid; i < half; i += static_cast<int>(blockDim.x)) {
            const float theta = pos * powf(theta_scale, static_cast<float>(i));
            ctab[i] = cosf(theta);
            stab[i] = sinf(theta);
        }
    }
    __syncthreads();
    for (int h = 0; h < n_heads; ++h) {
        const size_t off = (static_cast<size_t>(m) * n_heads + h) * idx_dim;
        float * rowp = q_out + off;
        if (q_in != q_out) {
            for (int d = tid; d < idx_dim; d += static_cast<int>(blockDim.x))
                rowp[d] = q_in[off + d];
            __syncthreads();
        }
        rmsnorm_row(rowp, idx_dim, norm_w, eps, scratch);
        __syncthreads();
        if (rope_dim > 0) {
            for (int i = tid; i < half; i += static_cast<int>(blockDim.x)) {
                const float theta_c = ctab[i];
                const float theta_s = stab[i];
                const float x0 = rowp[i];
                const float x1 = rowp[i + half];
                rowp[i] = x0 * theta_c - x1 * theta_s;
                rowp[i + half] = x0 * theta_s + x1 * theta_c;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4) Score every valid pool for every query. One wave per (query, pool).
// ---------------------------------------------------------------------------
__global__ void idx_score_kernel(const float * __restrict__ q,
                                 const float * __restrict__ pools,
                                 float * __restrict__ scores,
                                 int64_t * __restrict__ stats,
                                 int pos0, int n_heads, int idx_dim, int kpool,
                                 int n_pool_stride, float scale) {
    const int m = static_cast<int>(blockIdx.y);
    const int p = static_cast<int>(blockIdx.x);
    const int n_cells = pos0 + m + 1;
    const int n_pool = n_cells / kpool;
    if (p >= n_pool) return;

    const int lane = static_cast<int>(threadIdx.x);
    const float * qm = q + static_cast<size_t>(m) * n_heads * idx_dim;
    const float * pk = pools + static_cast<size_t>(p) * idx_dim;

    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float * qh = qm + static_cast<size_t>(h) * idx_dim;
        float dot = 0.0f;
        for (int d = lane; d < idx_dim; d += kWarp) dot += qh[d] * pk[d];
        dot = wave_sum(dot);
        if (lane == 0) score += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        scores[static_cast<size_t>(m) * n_pool_stride + p] = score * scale;
        if (stats) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]), 1ULL);
        }
    }
}

// Decode (M=1) score kernel with a fixed grid sized from pool capacity: each
// warp loops over pools with a grid stride so the launch grid does not depend
// on pos0 (required for graph replay with patched pos0).  The per-pool dot
// product and wave reduction order are identical to idx_score_kernel above.
__global__ void idx_score_m1_loop_kernel(const float * __restrict__ q,
                                         const float * __restrict__ pools,
                                         float * __restrict__ scores,
                                         int64_t * __restrict__ stats,
                                         int pos0, int n_heads, int idx_dim,
                                         int kpool, int n_pool_stride,
                                         float scale) {
    const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
    const int wid = static_cast<int>(threadIdx.x) / kWarp;
    const int nwarps = static_cast<int>(blockDim.x) / kWarp;
    const int n_pool = (pos0 + 1) / kpool;
    for (int p = static_cast<int>(blockIdx.x) * nwarps + wid; p < n_pool;
         p += static_cast<int>(gridDim.x) * nwarps) {
        const float * pk = pools + static_cast<size_t>(p) * idx_dim;
        float score = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float * qh = q + static_cast<size_t>(h) * idx_dim;
            float dot = 0.0f;
            for (int d = lane; d < idx_dim; d += kWarp) dot += qh[d] * pk[d];
            dot = wave_sum(dot);
            if (lane == 0) score += fmaxf(dot, 0.0f);
        }
        if (lane == 0) {
            scores[p] = score * scale;
            if (stats) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]), 1ULL);
            }
        }
    }
}

// Small-M (verify batches, M=2..15) score kernel with a fixed grid derived
// from pool capacity.  Each block owns 4 warps and grid-strides over pools;
// blockIdx.y selects the query row.  Per-pool arithmetic and reduction order
// match idx_score_kernel, but the launch grid is independent of pos0 so a
// captured graph can replay across positions with patched pos0.
__global__ void idx_score_mn_loop_kernel(const float * __restrict__ q,
                                         const float * __restrict__ pools,
                                         float * __restrict__ scores,
                                         int64_t * __restrict__ stats,
                                         int pos0, int n_heads, int idx_dim,
                                         int kpool, int n_pool_stride,
                                         float scale) {
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
    const int wid = static_cast<int>(threadIdx.x) / kWarp;
    const int nwarps = static_cast<int>(blockDim.x) / kWarp;
    const int n_pool = (pos0 + m + 1) / kpool;
    const float * qm = q + static_cast<size_t>(m) * n_heads * idx_dim;
    for (int p = static_cast<int>(blockIdx.x) * nwarps + wid; p < n_pool;
         p += static_cast<int>(gridDim.x) * nwarps) {
        const float * pk = pools + static_cast<size_t>(p) * idx_dim;
        float score = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float * qh = qm + static_cast<size_t>(h) * idx_dim;
            float dot = 0.0f;
            for (int d = lane; d < idx_dim; d += kWarp) dot += qh[d] * pk[d];
            dot = wave_sum(dot);
            if (lane == 0) score += fmaxf(dot, 0.0f);
        }
        if (lane == 0) {
            scores[static_cast<size_t>(m) * n_pool_stride + p] = score * scale;
            if (stats) {
                atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]), 1ULL);
            }
        }
    }
}

// Exclusive prefix of one warp's `v`; returns per-lane exclusive value.
__device__ __forceinline__ int warp_exclusive_prefix(int v, int lane) {
    int inc = v;
#pragma unroll
    for (int off = 1; off < kWarp; off <<= 1) {
        const int n = __shfl_up(inc, off, kWarp);
        if (lane >= off) inc += n;
    }
    return inc - v;
}

// ---------------------------------------------------------------------------
// 5) Per-query top-k (radix select on order-preserving float bits) + ordered
//    compaction + cell expansion + stats.  One block per query.
// ---------------------------------------------------------------------------
__device__ void idx_select_ref_body(const float * __restrict__ q,
                                  const float * __restrict__ pools,
                                  float * __restrict__ scores,
                                  int32_t * __restrict__ sel_pools,
                                  int32_t * __restrict__ pools_count,
                                  int32_t * __restrict__ cells,
                                  int32_t * __restrict__ cells_count,
                                  int64_t * __restrict__ stats,
                                  int pos0, int n_heads, int idx_dim, int kpool,
                                  int top_k_cells, int n_pool_stride,
                                  int pools_stride, int cells_stride,
                                  int dense_mode, float scale,
                                  int32_t * __restrict__ err_code) {
    (void)q;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarp - 1);
    const int wid = tid >> 6;

    const int n_cells = pos0 + m + 1;
    const int n_pool = n_cells / kpool;
    const int top_pools = top_k_cells / kpool;
    const int keep = min(n_pool, top_pools);
    const bool dense = (dense_mode != 0) || (n_cells <= top_k_cells);
    const int tail_start = n_pool * kpool;
    const int tail = n_cells - tail_start;
    const int total_cells = keep * kpool + tail;

    int32_t * sel_out = sel_pools + static_cast<size_t>(m) * pools_stride;
    int32_t * cell_out = cells + static_cast<size_t>(m) * cells_stride;

    __shared__ int hist[256];
    __shared__ int s_prefix;
    __shared__ int s_rank;
    __shared__ int s_eq_before;
    __shared__ int s_sel_base;
    __shared__ int s_chunk_sel;
    __shared__ int s_chunk_eq;
    __shared__ int warp_total[kWarps];
    __shared__ int warp_off[kWarps];
    __shared__ int scan_sel[kBlock];
    __shared__ int scan_eq[kBlock];

    int my_pools = 0;
    int my_cells = 0;

    // Kernel-side capacity guard (host wrapper validates the same bounds).
    const int worst_cells = dense ? n_cells : total_cells;
    if (worst_cells > cells_stride) {
        if (tid == 0 && err_code) *err_code = SI_QSA_ERR_CAP;
        return;
    }

    if (dense || n_pool == 0 || keep == 0) {
        // Dense cells 0..n_cells-1; when keep==0 with complete pools present,
        // only the incomplete tail is retained (reference semantics).
        const int first = (dense || n_pool == 0) ? 0 : tail_start;
        const int cnt = (dense || n_pool == 0) ? n_cells : tail;
        for (int j = tid; j < cnt; j += kBlock) cell_out[j] = first + j;
        my_pools = 0;
        my_cells = cnt;
    } else {
        if (keep > pools_stride || total_cells > cells_stride) {
            if (tid == 0 && err_code) *err_code = SI_QSA_ERR_CAP;
            return;
        }

        // ---- radix select: find the keep-th largest score key ----
        uint32_t prefix = 0;
        int rank = keep;  // 1-based rank within the candidate prefix
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            const float * sm = scores + static_cast<size_t>(m) * n_pool_stride;
            for (int p = tid; p < n_pool; p += kBlock) {
                const uint32_t key = f32_to_ordered(sm[p]);
                const bool match = (pass == 0) || ((key >> (shift + 8)) == prefix);
                if (match) atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                int chosen = 255;
                int rank_new = rank;
                for (int b = 255; b >= 0; --b) {
                    const int hb = hist[b];
                    if (cum + hb >= rank) {
                        chosen = b;
                        rank_new = rank - cum;
                        break;
                    }
                    cum += hb;
                }
                s_prefix = static_cast<int>((prefix << 8) | static_cast<uint32_t>(chosen));
                s_rank = rank_new;
            }
            __syncthreads();
            prefix = static_cast<uint32_t>(s_prefix);
            rank = s_rank;
        }
        const uint32_t cut = prefix;
        const int need_eq = rank;  // first `rank` equal-cutoff pools by index

        // ---- ordered compaction: greater-than cut first, then first need_eq
        //      equal-cutoff pools in ascending pool index.  Chunked block scan
        //      keeps output ascending without a global sort.
        if (tid == 0) {
            s_eq_before = 0;
            s_sel_base = 0;
        }
        __syncthreads();

        const float * sm = scores + static_cast<size_t>(m) * n_pool_stride;
        for (int base = 0; base < n_pool; base += kBlock) {
            const int p = base + tid;
            uint32_t key = 0;
            bool is_gt = false;
            bool is_eq = false;
            if (p < n_pool) {
                key = f32_to_ordered(sm[p]);
                is_gt = key > cut;
                is_eq = key == cut;
            }
            scan_eq[tid] = is_eq ? 1 : 0;
            __syncthreads();

            // block exclusive prefix of eq flags
            const int eq_excl_w = warp_exclusive_prefix(scan_eq[tid], lane);
            if (lane == kWarp - 1) warp_total[wid] = eq_excl_w + scan_eq[tid];
            __syncthreads();
            if (wid == 0 && lane < kWarps) {
                int off = 0;
                for (int w = 0; w < kWarps; ++w) {
                    warp_off[w] = off;
                    off += warp_total[w];
                }
                warp_total[0] = off;  // reuse: chunk eq total
            }
            __syncthreads();
            const int eq_excl = eq_excl_w + warp_off[wid];
            const int eq_total = warp_total[0];

            bool selected = is_gt;
            if (is_eq) {
                const int eq_rank_global = s_eq_before + eq_excl + 1;
                selected = (eq_rank_global <= need_eq);
            }
            scan_sel[tid] = selected ? 1 : 0;
            __syncthreads();

            const int sel_excl_w = warp_exclusive_prefix(scan_sel[tid], lane);
            if (lane == kWarp - 1) warp_total[wid] = sel_excl_w + scan_sel[tid];
            __syncthreads();
            if (wid == 0 && lane < kWarps) {
                int off = 0;
                for (int w = 0; w < kWarps; ++w) {
                    warp_off[w] = off;
                    off += warp_total[w];
                }
                warp_total[0] = off;  // reuse: chunk sel total
            }
            __syncthreads();
            const int sel_excl = sel_excl_w + warp_off[wid];
            const int sel_total = warp_total[0];

            if (selected) sel_out[s_sel_base + sel_excl] = p;
            __syncthreads();
            if (tid == 0) {
                s_sel_base += sel_total;
                s_eq_before += eq_total;
                s_chunk_sel = sel_total;
                s_chunk_eq = eq_total;
            }
            __syncthreads();
        }
        my_pools = keep;

        // ---- expand selected pools (+ tail) into sorted unique cells ----
        for (int q = tid; q < total_cells; q += kBlock) {
            int cell;
            if (q < keep * kpool) {
                const int j = q / kpool;
                const int c = q % kpool;
                cell = sel_out[j] * kpool + c;
            } else {
                cell = tail_start + (q - keep * kpool);
            }
            cell_out[q] = cell;
        }
        my_cells = total_cells;
    }

    if (tid == 0) {
        pools_count[m] = my_pools;
        cells_count[m] = my_cells;
        if (stats) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[0]), 1ULL);
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[2]),
                      static_cast<unsigned long long>(my_cells));
        }
    }
}

__global__ void idx_select_kernel(const float * __restrict__ q,
                                  const float * __restrict__ pools,
                                  float * __restrict__ scores,
                                  int32_t * __restrict__ sel_pools,
                                  int32_t * __restrict__ pools_count,
                                  int32_t * __restrict__ cells,
                                  int32_t * __restrict__ cells_count,
                                  int64_t * __restrict__ stats,
                                  int pos0, int n_heads, int idx_dim, int kpool,
                                  int top_k_cells, int n_pool_stride,
                                  int pools_stride, int cells_stride,
                                  int dense_mode, float scale,
                                  int32_t * __restrict__ err_code) {
    idx_select_ref_body(q, pools, scores, sel_pools, pools_count, cells,
                        cells_count, stats, pos0, n_heads, idx_dim, kpool,
                        top_k_cells, n_pool_stride, pools_stride, cells_stride,
                        dense_mode, scale, err_code);
}

// ---------------------------------------------------------------------------
// 5b) Batched prefill fast path (M > 1): LDS-tiled score reuse across
//     BQ=32 queries x BN=128 pools (DCH=16 dims/tile for multi-block CU
//     residency), and radix select with parallel 256-bin prefix scans.
//     Selection semantics match the reference path.
// ---------------------------------------------------------------------------
template <int NH>
__global__ void __launch_bounds__(128) idx_score_tiled_opt_kernel(
    const float * __restrict__ q, const float * __restrict__ pools,
    float * __restrict__ scores, int64_t * __restrict__ stats,
    int M, int pos0, int n_heads, int idx_dim, int kpool,
    int max_n_pool, int n_pool_stride, float scale) {
    // BQ=8 queries x BN=128 pools per block (128 threads, one pool/thread),
    // DCH=16 dims/tile.  d0 outer, head inner: each pool tile is loaded from
    // global once per d-chunk and reused across all NH heads; per-head partial
    // dots live in registers acc[NH][BQ] (no spills) and the ReLU head sum is
    // formed at the end.  Per-(head,query) dim accumulation runs d=0..idx_dim-1
    // in ascending order, bitwise matching the previous tiled kernel.
    (void)n_heads;
    constexpr int BQ = 8;
    constexpr int BN = 128;
    constexpr int DCH = 16;
    __shared__ float s_kt[DCH][BN + 1];
    __shared__ __align__(16) float s_q[NH][DCH][BQ];
    const int tid = static_cast<int>(threadIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * BQ;
    const int p_base = static_cast<int>(blockIdx.x) * BN;
    const int p = p_base + tid;
    float acc[NH][BQ];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int g = 0; g < BQ; ++g) acc[h][g] = 0.0f;

    for (int d0 = 0; d0 < idx_dim; d0 += DCH) {
        // Pool tile: 128 pools x DCH dims via float4 (4 loads/thread, coalesced).
#pragma unroll
        for (int k = 0; k < (BN * DCH) / (BN * 4); ++k) {
            const int j = tid + k * BN;       // float4 index within the tile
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
        // Query tile for all heads: NH*DCH*BQ floats.
#pragma unroll
        for (int k = 0; k < (NH * DCH * BQ) / BN; ++k) {
            const int j = tid + k * BN;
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
            const float kv = s_kt[dl][tid];
#pragma unroll
            for (int h = 0; h < NH; ++h) {
#pragma unroll
                for (int g = 0; g < BQ; g += 4) {
                    const float4 qv = *reinterpret_cast<const float4 *>(&s_q[h][dl][g]);
                    acc[h][g + 0] += qv.x * kv;
                    acc[h][g + 1] += qv.y * kv;
                    acc[h][g + 2] += qv.z * kv;
                    acc[h][g + 3] += qv.w * kv;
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
        if (p < np_m) {
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < NH; ++h) sc += fmaxf(acc[h][g], 0.0f);
            scores[static_cast<size_t>(m) * n_pool_stride + p] = sc * scale;
            wrote++;
        }
    }
    // Keep stats identical to the reference score kernel (valid pool count).
    __shared__ int s_cnt[BN];
    s_cnt[tid] = wrote;
    __syncthreads();
    for (int s = BN / 2; s > 0; s >>= 1) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0 && stats && s_cnt[0] > 0) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&stats[1]),
                  static_cast<unsigned long long>(s_cnt[0]));
    }
}

// ---------------------------------------------------------------------------
// 6) Dense cell lists 0..n_cells_m-1 (indexer off / within budget fast path).
// ---------------------------------------------------------------------------
__global__ void idx_dense_cells_kernel(int32_t * __restrict__ cells,
                                       int32_t * __restrict__ cells_count,
                                       int64_t * __restrict__ stats,
                                       int pos0, int cells_stride) {
    const int m = static_cast<int>(blockIdx.x);
    const int n_cells = pos0 + m + 1;
    int32_t * out = cells + static_cast<size_t>(m) * cells_stride;
    for (int j = static_cast<int>(threadIdx.x); j < n_cells; j += kBlock) out[j] = j;
    if (threadIdx.x == 0) {
        cells_count[m] = n_cells;
        if (stats) {
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[0]), 1ULL);
            atomicAdd(reinterpret_cast<unsigned long long *>(&stats[2]),
                      static_cast<unsigned long long>(n_cells));
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// C ABI wrappers
// ---------------------------------------------------------------------------
extern "C" int si_hip_gfx906_qsa_idx_append_pool(
    void * stream, const float * raw_new, float * raw_cache, float * pools,
    int M, int pos0, int cap_cells, int cap_pools, int idx_dim, int kpool,
    const float * norm_w, int rope_dim, float rope_base, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!raw_new || !raw_cache || !pools || M <= 0 || pos0 < 0 || cap_cells <= 0 ||
        cap_pools <= 0 || idx_dim <= 0 || kpool <= 0 || eps <= 0.0f || rope_base <= 0.0f) {
        return SI_QSA_ERR_ARG;
    }
    if (rope_dim < 0 || (rope_dim > 0 && (rope_dim & 1)) || rope_dim > idx_dim) {
        return SI_QSA_ERR_DIM;
    }
    const int64_t end_cells = static_cast<int64_t>(pos0) + M;
    if (end_cells > cap_cells) return SI_QSA_ERR_CAP;
    const int n_pool_total = static_cast<int>(end_cells / kpool);
    if (n_pool_total > cap_pools) return SI_QSA_ERR_CAP;
    const int b_first = pos0 / kpool;
    const int n_new = n_pool_total - b_first;

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const size_t elems = static_cast<size_t>(M) * idx_dim;
    int blocks = static_cast<int>((elems + kBlock - 1) / kBlock);
    blocks = std::min(blocks, 4096);
    si_hip_gfx906_graph_annotate_next_arg(6, 3, "pos0");
    idx_raw_append_kernel<<<blocks, kBlock, 0, s>>>(raw_new, raw_cache, M, pos0, idx_dim, 0);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return SI_QSA_ERR_LAUNCH - static_cast<int>(err);

    {
        const size_t smem = static_cast<size_t>(idx_dim + kWarps) * sizeof(float);
        const int launch_n = n_new > 0 ? n_new : 1;
        si_hip_gfx906_graph_annotate_next_arg(11, 2, "qsa_pool_b_first");
        si_hip_gfx906_graph_annotate_next_arg(11, 3, "qsa_pool_n_new");
        idx_pool_blocks_kernel<<<launch_n, kBlock, smem, s>>>(
            raw_cache, pools, b_first, n_new, kpool, idx_dim, norm_w,
            rope_dim, rope_base, eps, 0);
        err = hipGetLastError();
        if (err != hipSuccess) return SI_QSA_ERR_LAUNCH - static_cast<int>(err);
    }
    return SI_QSA_OK;
}

extern "C" int si_hip_gfx906_qsa_idx_append_pool_ring(
    void * stream, const float * raw_new, float * raw_cache, float * pools,
    int M, int pos0, int cap_cells, int cap_pools, int idx_dim, int kpool,
    const float * norm_w, int rope_dim, float rope_base, float eps,
    int raw_rows) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!raw_new || !raw_cache || !pools || M <= 0 || pos0 < 0 || cap_cells <= 0 ||
        cap_pools <= 0 || idx_dim <= 0 || kpool <= 0 || eps <= 0.0f ||
        rope_base <= 0.0f)
        return SI_QSA_ERR_ARG;
    if (rope_dim < 0 || (rope_dim > 0 && (rope_dim & 1)) || rope_dim > idx_dim)
        return SI_QSA_ERR_DIM;
    if (raw_rows <= 0 || (raw_rows % kpool) != 0 || raw_rows < M + kpool)
        return SI_QSA_ERR_DIM;
    const int64_t end_cells = static_cast<int64_t>(pos0) + M;
    if (end_cells > cap_cells) return SI_QSA_ERR_CAP;
    const int n_pool_total = static_cast<int>(end_cells / kpool);
    if (n_pool_total > cap_pools) return SI_QSA_ERR_CAP;
    const int b_first = pos0 / kpool;
    const int n_new = n_pool_total - b_first;

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const size_t elems = static_cast<size_t>(M) * idx_dim;
    int blocks = static_cast<int>((elems + kBlock - 1) / kBlock);
    blocks = std::min(blocks, 4096);
    si_hip_gfx906_graph_annotate_next_arg(6, 3, "pos0");
    idx_raw_append_kernel<<<blocks, kBlock, 0, s>>>(
        raw_new, raw_cache, M, pos0, idx_dim, raw_rows);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return SI_QSA_ERR_LAUNCH - static_cast<int>(err);
    {
        const size_t smem = static_cast<size_t>(idx_dim + kWarps) * sizeof(float);
        const int launch_n = n_new > 0 ? n_new : 1;
        si_hip_gfx906_graph_annotate_next_arg(11, 2, "qsa_pool_b_first");
        si_hip_gfx906_graph_annotate_next_arg(11, 3, "qsa_pool_n_new");
        idx_pool_blocks_kernel<<<launch_n, kBlock, smem, s>>>(
            raw_cache, pools, b_first, n_new, kpool, idx_dim, norm_w,
            rope_dim, rope_base, eps, raw_rows);
        err = hipGetLastError();
        if (err != hipSuccess) return SI_QSA_ERR_LAUNCH - static_cast<int>(err);
    }
    return SI_QSA_OK;
}

extern "C" int si_hip_gfx906_qsa_idx_prepare_q(
    void * stream, const float * q_in, float * q_out, int M, int pos0,
    int n_heads, int idx_dim, const float * norm_w, int rope_dim,
    float rope_base, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!q_in || !q_out || M <= 0 || pos0 < 0 || n_heads <= 0 || idx_dim <= 0 ||
        eps <= 0.0f || rope_base <= 0.0f) {
        return SI_QSA_ERR_ARG;
    }
    if (rope_dim < 0 || (rope_dim > 0 && (rope_dim & 1)) || rope_dim > idx_dim) {
        return SI_QSA_ERR_DIM;
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const size_t smem = static_cast<size_t>(kWarps + (rope_dim > 0 ? rope_dim : 0)) *
                        sizeof(float);
    si_hip_gfx906_graph_annotate_next_arg(10, 3, "pos0");
    idx_prepare_q_kernel<<<M, kBlock, smem, s>>>(
        q_in, q_out, M, pos0, n_heads, idx_dim, norm_w, rope_dim, rope_base, eps);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_OK : SI_QSA_ERR_LAUNCH - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_qsa_idx_select(
    void * stream, const float * q, const float * pools, float * scores_out,
    int32_t * sel_pools_out, int32_t * pools_count_out, int32_t * cells_out,
    int32_t * cells_count_out, int64_t * stats_dev, int M, int pos0,
    int n_heads, int idx_dim, int kpool, int top_k_cells, int n_pool_stride,
    int pools_stride, int cells_stride, int dense_mode, float scale,
    int32_t * err_code_dev) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!q || !pools || !scores_out || !sel_pools_out || !pools_count_out ||
        !cells_out || !cells_count_out || M <= 0 || pos0 < 0 || n_heads <= 0 ||
        idx_dim <= 0 || kpool <= 0 || top_k_cells <= 0 || n_pool_stride <= 0 ||
        pools_stride <= 0 || cells_stride <= 0 || scale <= 0.0f) {
        return SI_QSA_ERR_ARG;
    }
    const int max_n_pool = (pos0 + M) / kpool;
    if (n_pool_stride < max_n_pool) return SI_QSA_ERR_CAP;
    const int top_pools = top_k_cells / kpool;
    if (pools_stride < std::max(1, top_pools)) return SI_QSA_ERR_CAP;
    const int max_n_cells = pos0 + M;
    const bool all_dense = (dense_mode != 0) || (max_n_cells <= top_k_cells);
    const int need_cells = all_dense ? max_n_cells : (top_k_cells + kpool - 1);
    if (cells_stride < need_cells) return SI_QSA_ERR_CAP;

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    // Grid over actual max pools, not capacity stride: p >= n_pool returns early.
    const int max_n_pool_actual = (pos0 + M) / kpool;
    const char * opt_env = std::getenv("SI_QSA_IDX_OPT");
    const bool opt_enabled = !(opt_env && opt_env[0] == '0');
    const char * tiled_env = std::getenv("SI_QSA_IDX_TILED");
    const bool tiled_enabled = !(tiled_env && tiled_env[0] == '0');
    const bool use_opt = opt_enabled && M >= 1 && !all_dense &&
                         max_n_pool_actual > 0 &&
                         max_n_pool_actual <= 98304 && top_pools <= 2048;
    // The LDS-tiled score kernel (BQ=32, BN=128) wins once the pool prefix is
    // long enough (>= ~8K cells); shorter prefixes run faster on the
    // grid-trimmed warp-per-pool kernel.
    const bool use_tiled_score = use_opt && tiled_enabled && n_heads == 4 &&
                                 M >= 16 && max_n_pool_actual >= 512;

    if (M == 1) {
        // Fixed grid derived from pool capacity (not pos0): 4 warps/block,
        // capped so small contexts do not over-launch and long contexts get
        // enough warps to hide memory latency.
        int score_blocks = (n_pool_stride + 3) / 4;
        if (score_blocks < 1) score_blocks = 1;
        if (score_blocks > 512) score_blocks = 512;
        si_hip_gfx906_graph_annotate_next_arg(10, 4, "pos0");
        idx_score_m1_loop_kernel<<<score_blocks, kBlock, 0, s>>>(
            q, pools, scores_out, stats_dev, pos0, n_heads, idx_dim, kpool,
            n_pool_stride, scale);
    } else if (M < 16) {
        // Verify-batch small M: same capacity-fixed grid trick as M=1 so
        // sparse long-context verify graphs replay with patched pos0.
        int score_blocks = (n_pool_stride + 3) / 4;
        if (score_blocks < 1) score_blocks = 1;
        if (score_blocks > 512) score_blocks = 512;
        si_hip_gfx906_graph_annotate_next_arg(10, 4, "pos0");
        dim3 score_grid(score_blocks, M);
        idx_score_mn_loop_kernel<<<score_grid, kBlock, 0, s>>>(
            q, pools, scores_out, stats_dev, pos0, n_heads, idx_dim, kpool,
            n_pool_stride, scale);
    } else if (use_tiled_score) {
        const char * k256_env = std::getenv("SI_QSA_IDX_K256");
        const bool use_k256 = !(k256_env && k256_env[0] == '0');
        if (use_k256) {
            const int scorelaunch = si_gfx906_qsa_idx_score_k256_launch(
                s, q, pools, scores_out, stats_dev, M, pos0, n_heads,
                idx_dim, kpool, max_n_pool_actual, n_pool_stride, scale);
            if (scorelaunch != SI_QSA_OK) return scorelaunch;
        } else {
            dim3 score_grid((max_n_pool_actual + 127) / 128, (M + 7) / 8);
            idx_score_tiled_opt_kernel<4><<<score_grid, 128, 0, s>>>(
                q, pools, scores_out, stats_dev, M, pos0, n_heads, idx_dim, kpool,
                max_n_pool_actual, n_pool_stride, scale);
        }
    } else {
        dim3 score_grid(std::max(1, max_n_pool_actual), M);
        idx_score_kernel<<<score_grid, kWarp, 0, s>>>(
            q, pools, scores_out, stats_dev, pos0, n_heads, idx_dim, kpool,
            n_pool_stride, scale);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return SI_QSA_ERR_LAUNCH - static_cast<int>(err);

    if (use_opt) {
        const int selaunch = si_gfx906_qsa_idx_select_fast_launch(s, q, pools,
            scores_out, sel_pools_out, pools_count_out, cells_out,
            cells_count_out, stats_dev, pos0, n_heads, idx_dim, kpool,
            top_k_cells, n_pool_stride, pools_stride, cells_stride, dense_mode,
            scale, err_code_dev, M);
        if (selaunch != SI_QSA_OK) return selaunch;
    } else {
        si_hip_gfx906_graph_annotate_next_arg(19, 8, "pos0");
        idx_select_kernel<<<M, kBlock, 0, s>>>(
            q, pools, scores_out, sel_pools_out, pools_count_out, cells_out,
            cells_count_out, stats_dev, pos0, n_heads, idx_dim, kpool, top_k_cells,
            n_pool_stride, pools_stride, cells_stride, dense_mode, scale, err_code_dev);
    }
    err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_OK : SI_QSA_ERR_LAUNCH - static_cast<int>(err);
}

// Tiny zeroer so the backend TU only launches kernels (no hipMemset/copy
// runtime call); the stream is the caller-owned compute stream.
__global__ void idx_stats_zero_kernel(int64_t * stats) {
    if (threadIdx.x < 3) stats[threadIdx.x] = 0;
}

extern "C" int si_hip_gfx906_qsa_idx_stats_zero(void * stream, int64_t * stats_dev) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stats_dev) return SI_QSA_ERR_ARG;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    idx_stats_zero_kernel<<<1, 3, 0, s>>>(stats_dev);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_OK : SI_QSA_ERR_LAUNCH - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_qsa_idx_dense_cells(
    void * stream, int32_t * cells_out, int32_t * cells_count_out,
    int64_t * stats_dev, int M, int pos0, int cells_stride, int cap_cells) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!cells_out || !cells_count_out || M <= 0 || pos0 < 0 || cells_stride <= 0) {
        return SI_QSA_ERR_ARG;
    }
    const int max_n_cells = pos0 + M;
    if (cells_stride < max_n_cells || cap_cells < max_n_cells) return SI_QSA_ERR_CAP;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    si_hip_gfx906_graph_annotate_next_arg(5, 3, "pos0");
    idx_dense_cells_kernel<<<M, kBlock, 0, s>>>(
        cells_out, cells_count_out, stats_dev, pos0, cells_stride);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_OK : SI_QSA_ERR_LAUNCH - static_cast<int>(err);
}
