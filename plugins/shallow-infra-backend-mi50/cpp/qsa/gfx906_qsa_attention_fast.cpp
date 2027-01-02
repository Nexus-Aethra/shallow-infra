// Shallow Infra gfx906 QSA high-throughput split-K attention kernel.
//
// Designed for decode (M=1, few heads) on 60-CU gfx906 where the legacy
// kernel only launches M*n_heads blocks (16 of 60 CUs active) and keeps
// accumulators in LDS with software expf per token. This kernel:
//   * splits the visible KV list across S segments (grid = M*n_heads*S) to
//     occupy all CUs;
//   * keeps per-wave online-softmax accumulators in registers (DPL floats
//     per lane) with vectorized K/V loads (float4 / uint2 for half);
//   * merges S partials with a tiny deterministic reduce kernel (or writes
//     directly when S == 1).
#include "qsa/gfx906_qsa_attention_abi.h"
#include "qsa/gfx906_qsa_attention_group_split.hpp"
#include "core/gfx906_graph_abi.h"
#include "qsa/gfx906_qsa_attention_q2.h"
#include "qsa/gfx906_qsa_attention_q3.h"
#include "qsa/gfx906_qsa_attention_q4.h"
#include "core/mi50_card_api.h"
#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {
constexpr int kFastBlock = 256;       // 4 waves of 64 lanes
constexpr int kFastWarps = kFastBlock / 64;
constexpr int kMaxSplits = 16;

__device__ inline float warp_sum64(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

// 16-lane subgroup reduction with precomputed ds_bpermute byte addresses:
// xor masks < 16 stay inside each 16-lane subgroup, so all four query heads
// of a wave reduce in the same instructions.  Raw bpermute avoids the runtime
// width-clamp sequence the __shfl_xor intrinsic emits on gfx906.
__device__ inline float bpermute_f32(int addr, float v) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(addr, __float_as_int(v)));
}

template <typename T, int DPL>
__device__ inline void load_kv_vec(const T * __restrict__ base, float * v) {
    if constexpr (DPL == 1) {
        if constexpr (sizeof(T) == 4) {
            __builtin_memcpy(&v[0], base, sizeof(float));
        } else {
            __half h;
            __builtin_memcpy(&h, base, sizeof(__half));
            v[0] = __half2float(h);
        }
    } else if constexpr (DPL == 2) {
        if constexpr (sizeof(T) == 4) {
            float2 f;
            __builtin_memcpy(&f, base, sizeof(float2));
            v[0] = f.x; v[1] = f.y;
        } else {
            uint32_t u;
            __builtin_memcpy(&u, base, sizeof(uint32_t));
            __half2 h2;
            __builtin_memcpy(&h2, &u, sizeof(__half2));
            const float2 f = __half22float2(h2);
            v[0] = f.x; v[1] = f.y;
        }
    } else {
        if constexpr (sizeof(T) == 4) {
            float4 f;
            __builtin_memcpy(&f, base, sizeof(float4));
            v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
        } else {
            uint2 u;
            __builtin_memcpy(&u, base, sizeof(uint2));
            __half2 h0, h1;
            __builtin_memcpy(&h0, &u.x, sizeof(__half2));
            __builtin_memcpy(&h1, &u.y, sizeof(__half2));
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        }
    }
}

// Raw (unconverted) vector load for the quad kernel: keeping V in its
// storage type lets __fmaf_rn(p, v, acc) / __fmaf_rn(acc, alpha, v) lower to
// single v_fma_mix_f32 ops with f16 operands instead of separate converts.
template <typename T, int DPL>
__device__ inline void load_raw_vec(const T * __restrict__ base, T * out) {
    if constexpr (sizeof(T) == 4) {
#pragma unroll
        for (int c = 0; c < DPL; c += 4) {
            float4 f;
            __builtin_memcpy(&f, base + c, sizeof(float4));
            out[c + 0] = f.x; out[c + 1] = f.y; out[c + 2] = f.z; out[c + 3] = f.w;
        }
    } else {
#pragma unroll
        for (int c = 0; c < DPL; c += 4) {
            uint2 u;
            __builtin_memcpy(&u, base + c, sizeof(uint2));
            __builtin_memcpy(out + c, &u, sizeof(uint2));
        }
    }
}

__device__ inline float raw_to_f32(__half h) { return __half2float(h); }
__device__ inline float raw_to_f32(float f) { return f; }

template <typename T, int DPL>
__global__ void __launch_bounds__(kFastBlock) qsa_attn_split_kernel(
    const float * __restrict__ q,
    const T * __restrict__ k_pool,
    const T * __restrict__ v_pool,
    const int32_t * __restrict__ block_table,
    const int32_t * __restrict__ cells,
    const int32_t * __restrict__ cells_count,
    float * __restrict__ out,           // [M*n_heads*hd] when S==1
    float * __restrict__ part_out,      // [S][M*n_heads][hd] when S>1
    float * __restrict__ part_ml,       // [S][M*n_heads][2]
    int32_t * __restrict__ err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale, int num_splits) {
    constexpr int HD = DPL * 64;
    __shared__ float sq[HD];
    __shared__ float sm_acc[kFastWarps][HD];
    __shared__ float sm_m[kFastWarps];
    __shared__ float sm_l[kFastWarps];

    const int bid = static_cast<int>(blockIdx.x);
    const int s = bid % num_splits;
    const int mh = bid / num_splits;
    const int m = mh / n_heads;
    const int h = mh % n_heads;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wid = tid >> 6;

    const int qhs = has_gate ? 2 * hd : hd;
    const float * qh = q + static_cast<size_t>(m) * n_heads * qhs +
                       static_cast<size_t>(h) * qhs;
    for (int d = tid; d < HD; d += kFastBlock) sq[d] = qh[d];
    __syncthreads();

    const int qpos = pos0 + m;
    int nvis;
    const int32_t * cm = nullptr;
    if (dense) {
        nvis = qpos + 1;
    } else {
        nvis = cells_count[m];
        cm = cells + static_cast<size_t>(m) * cells_stride;
    }

    const int per = (nvis + num_splits - 1) / num_splits;
    const int i_begin = s * per;
    const int i_end = min((s + 1) * per, nvis);

    const int group = n_heads / n_kv_heads;
    const int kvh = h / group;
    const int kv_dim = n_kv_heads * hd;
    const size_t page_stride = page_stride_elems > 0
        ? static_cast<size_t>(page_stride_elems)
        : static_cast<size_t>(page_tokens) * static_cast<size_t>(kv_dim);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float acc[DPL];
#pragma unroll
    for (int k = 0; k < DPL; ++k) acc[k] = 0.0f;

    for (int idx = i_begin + wid; idx < i_end; idx += kFastWarps) {
        int t = dense ? idx : cm[idx];
        if (t < 0 || t > qpos) continue;
        const int lp = t / page_tokens;
        const int slot = t % page_tokens;
        if (lp >= n_logical_pages) {
            if (tid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            return;
        }
        const int phys = block_table[lp];
        if (phys < 0 || phys >= n_phys_pages) {
            if (tid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            return;
        }
        const size_t base_idx = static_cast<size_t>(phys) * page_stride +
                                static_cast<size_t>(slot) * kv_dim +
                                static_cast<size_t>(kvh) * hd + lane * DPL;
        float kv[DPL];
        load_kv_vec<T, DPL>(k_pool + base_idx, kv);
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; ++k) dot += sq[lane * DPL + k] * kv[k];
        dot = warp_sum64(dot);

        const float sc = dot * scale;
        const float m_new = fmaxf(m_run, sc);
        const float alpha = expf(m_run - m_new);
        const float p = expf(sc - m_new);
        l_run = l_run * alpha + p;

        float vv[DPL];
        load_kv_vec<T, DPL>(v_pool + base_idx, vv);
#pragma unroll
        for (int k = 0; k < DPL; ++k) acc[k] = acc[k] * alpha + p * vv[k];
        m_run = m_new;
    }

    // Merge the 4 waves of this block in LDS.
    if (lane == 0) {
        sm_m[wid] = m_run;
        sm_l[wid] = l_run;
    }
#pragma unroll
    for (int k = 0; k < DPL; ++k) sm_acc[wid][lane * DPL + k] = acc[k];
    __syncthreads();

    if (wid == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kFastWarps; ++w) mg = fmaxf(mg, sm_m[w]);
        float lg = 0.0f;
        float o[DPL];
#pragma unroll
        for (int k = 0; k < DPL; ++k) o[k] = 0.0f;
#pragma unroll
        for (int w = 0; w < kFastWarps; ++w) {
            const float beta = expf(sm_m[w] - mg);
            lg += sm_l[w] * beta;
#pragma unroll
            for (int k = 0; k < DPL; ++k) o[k] += sm_acc[w][lane * DPL + k] * beta;
        }
        if (mg == -INFINITY) {
            // Empty segment: write neutral partial (ml = -inf, 0) so reducer skips.
            if (num_splits == 1) {
                float * dst = out + static_cast<size_t>(m) * n_heads * hd + static_cast<size_t>(h) * hd + lane * DPL;
#pragma unroll
                for (int k = 0; k < DPL; ++k) dst[k] = 0.0f;
            } else {
                const size_t idx = static_cast<size_t>(s) * M * n_heads + static_cast<size_t>(m) * n_heads + h;
                if (lane == 0) { part_ml[idx * 2] = -INFINITY; part_ml[idx * 2 + 1] = 0.0f; }
                float * dst = part_out + idx * HD + lane * DPL;
#pragma unroll
                for (int k = 0; k < DPL; ++k) dst[k] = 0.0f;
            }
            return;
        }
        if (num_splits == 1) {
            float * dst = out + static_cast<size_t>(m) * n_heads * hd + static_cast<size_t>(h) * hd + lane * DPL;
#pragma unroll
            for (int k = 0; k < DPL; ++k) {
                float val = o[k] / lg;
                if (has_gate) val *= qsa_dev::sigmoid_stable(qh[hd + lane * DPL + k]);
                dst[k] = val;
            }
        } else {
            const size_t idx = static_cast<size_t>(s) * M * n_heads + static_cast<size_t>(m) * n_heads + h;
            if (lane == 0) { part_ml[idx * 2] = mg; part_ml[idx * 2 + 1] = lg; }
            float * dst = part_out + idx * HD + lane * DPL;
#pragma unroll
            for (int k = 0; k < DPL; ++k) dst[k] = o[k];
        }
    }
}

// Prefill (M > 1) GQA-grouped kernel: one block handles `H` query heads that
// share the same kv_head, so each visible cell's K/V is loaded once and reused
// across the H heads.  Per-(m,h) cell traversal, online-softmax ordering and
// merge order match qsa_attn_split_kernel (num_splits == 1) exactly.
template <typename T, int DPL, int H>
__global__ void __launch_bounds__(kFastBlock) qsa_attn_prefill_group_kernel(
    const float * __restrict__ q,
    const T * __restrict__ k_pool,
    const T * __restrict__ v_pool,
    const int32_t * __restrict__ block_table,
    const int32_t * __restrict__ cells,
    const int32_t * __restrict__ cells_count,
    float * __restrict__ out,
    int32_t * __restrict__ err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale) {
    constexpr int HD = DPL * 64;
    __shared__ float sm_acc[H][kFastWarps][DPL][64];
    __shared__ float sm_m[H][kFastWarps];
    __shared__ float sm_l[H][kFastWarps];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wid = tid >> 6;

    const int group = n_heads / n_kv_heads;
    const int ngroups = group / H;
    const int bid = static_cast<int>(blockIdx.x);
    const int hg = bid % ngroups;
    const int t1 = bid / ngroups;
    const int kvh = t1 % n_kv_heads;
    const int m = t1 / n_kv_heads;
    const int h0 = kvh * group + hg * H;

    const int qhs = has_gate ? 2 * hd : hd;
    const float * qbase = q + static_cast<size_t>(m) * n_heads * qhs +
                          static_cast<size_t>(h0) * qhs;
    float qv[H][DPL];
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            qv[hh][k] = qbase[static_cast<size_t>(hh) * qhs + lane * DPL + k];
        }
    }

    const int qpos = pos0 + m;
    int nvis;
    const int32_t * cm = nullptr;
    if (dense) {
        nvis = qpos + 1;
    } else {
        nvis = cells_count[m];
        cm = cells + static_cast<size_t>(m) * cells_stride;
    }

    const int kv_dim = n_kv_heads * hd;
    const size_t page_stride = page_stride_elems > 0
        ? static_cast<size_t>(page_stride_elems)
        : static_cast<size_t>(page_tokens) * static_cast<size_t>(kv_dim);
    const int page_mask = page_tokens - 1;

    float m_run[H];
    float l_run[H];
    float acc[H][DPL];
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
        m_run[hh] = -INFINITY;
        l_run[hh] = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; ++k) acc[hh][k] = 0.0f;
    }

    for (int idx = wid; idx < nvis; idx += kFastWarps) {
        const int t = dense ? idx : cm[idx];
        if (t < 0 || t > qpos) continue;
        int lp, slot;
        if (page_shift >= 0) {
            lp = t >> page_shift;
            slot = t & page_mask;
        } else {
            lp = t / page_tokens;
            slot = t - lp * page_tokens;
        }
        if (lp >= n_logical_pages) {
            if (tid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            continue;
        }
        const int phys = block_table[lp];
        if (phys < 0 || phys >= n_phys_pages) {
            if (tid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            continue;
        }
        const size_t base_idx = static_cast<size_t>(phys) * page_stride +
                                static_cast<size_t>(slot) * kv_dim +
                                static_cast<size_t>(kvh) * hd + lane * DPL;
        float kv[DPL];
        load_kv_vec<T, DPL>(k_pool + base_idx, kv);
        float vv[DPL];
        load_kv_vec<T, DPL>(v_pool + base_idx, vv);
        float dot[H];
#pragma unroll
        for (int hh = 0; hh < H; ++hh) {
            float d = 0.0f;
#pragma unroll
            for (int k = 0; k < DPL; ++k) d += qv[hh][k] * kv[k];
            dot[hh] = warp_sum64(d);
        }
#pragma unroll
        for (int hh = 0; hh < H; ++hh) {
            const float sc = dot[hh] * scale;
            // Uniform across the wave (all lanes hold the same dot): exactly
            // one expf per (cell, head) and bit-identical to the canonical
            // 2-expf form (expf(0) == 1.0f exactly).
            float alpha, p;
            if (sc > m_run[hh]) {
                alpha = expf(m_run[hh] - sc);
                p = 1.0f;
                m_run[hh] = sc;
            } else {
                alpha = 1.0f;
                p = expf(sc - m_run[hh]);
            }
            l_run[hh] = __fmaf_rn(l_run[hh], alpha, p);
#pragma unroll
            for (int k = 0; k < DPL; ++k) {
                acc[hh][k] = __fmaf_rn(acc[hh][k], alpha, __fmul_rn(p, vv[k]));
            }
        }
    }

#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
        if (lane == 0) {
            sm_m[hh][wid] = m_run[hh];
            sm_l[hh][wid] = l_run[hh];
        }
#pragma unroll
        for (int k = 0; k < DPL; ++k) sm_acc[hh][wid][k][lane] = acc[hh][k];
    }
    __syncthreads();

    if (wid == 0) {
#pragma unroll
        for (int hh = 0; hh < H; ++hh) {
            float mg = -INFINITY;
#pragma unroll
            for (int w = 0; w < kFastWarps; ++w) mg = fmaxf(mg, sm_m[hh][w]);
            float * dst = out + (static_cast<size_t>(m) * n_heads + h0 + hh) * hd +
                          lane * DPL;
            if (mg == -INFINITY) {
#pragma unroll
                for (int k = 0; k < DPL; ++k) dst[k] = 0.0f;
                continue;
            }
            float lg = 0.0f;
            float o[DPL];
#pragma unroll
            for (int k = 0; k < DPL; ++k) o[k] = 0.0f;
#pragma unroll
            for (int w = 0; w < kFastWarps; ++w) {
                const float beta = expf(sm_m[hh][w] - mg);
                lg += sm_l[hh][w] * beta;
#pragma unroll
                for (int k = 0; k < DPL; ++k) {
                    o[k] += sm_acc[hh][w][k][lane] * beta;
                }
            }
            const float * qh = qbase + static_cast<size_t>(hh) * qhs;
#pragma unroll
            for (int k = 0; k < DPL; ++k) {
                float val = o[k] / lg;
                if (has_gate) val *= qsa_dev::sigmoid_stable(qh[hd + lane * DPL + k]);
                dst[k] = val;
            }
        }
    }
}

// Prefill quad half-warp kernel: one warp handles 4 query heads via four
// 16-lane lane groups (DPL = hd/16 dims per lane).  Every cell's K/V is read
// once per warp (the four lane groups issue identical addresses, which the
// memory coalescer merges) and shared by its 4 heads; 16-lane reductions and
// a single branch/expf per cell per warp cut shuffle/exp issue cost, and the
// per-subgroup accumulator fits in registers (no LDS, no cross-warp merge).
// NWARPS warps per block cover 4*NWARPS heads; grid = M*n_heads/(4*NWARPS).
template <typename T, int DPL, int NWARPS>
__global__ void __launch_bounds__(64 * NWARPS) qsa_attn_prefill_quad_kernel(
    const float * __restrict__ q,
    const T * __restrict__ k_pool,
    const T * __restrict__ v_pool,
    const int32_t * __restrict__ block_table,
    const int32_t * __restrict__ cells,
    const int32_t * __restrict__ cells_count,
    float * __restrict__ out,
    int32_t * __restrict__ err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wid = tid >> 6;
    const int hsub = lane >> 4;    // 0..3: head within the warp
    const int slane = lane & 15;   // 0..15: dim slice within the head
    const int hpb = 4 * NWARPS;
    const int nhb = n_heads / hpb;
    const int bid = static_cast<int>(blockIdx.x);
    const int m = bid / nhb;
    const int h = (bid % nhb) * hpb + wid * 4 + hsub;

    const int group = n_heads / n_kv_heads;
    const int kvh = h / group;
    const int qhs = has_gate ? 2 * hd : hd;
    const float * qh = q + (static_cast<size_t>(m) * n_heads + h) * qhs +
                       slane * DPL;
    float qv[DPL];
#pragma unroll
    for (int k = 0; k < DPL; k += 4) {
        const float4 f = *reinterpret_cast<const float4 *>(qh + k);
        qv[k + 0] = f.x; qv[k + 1] = f.y; qv[k + 2] = f.z; qv[k + 3] = f.w;
    }

    const int qpos = pos0 + m;
    int nvis;
    const int32_t * cm = nullptr;
    if (dense) {
        nvis = qpos + 1;
    } else {
        nvis = cells_count[m];
        cm = cells + static_cast<size_t>(m) * cells_stride;
    }
    const int kv_dim = n_kv_heads * hd;
    const size_t page_stride = page_stride_elems > 0
        ? static_cast<size_t>(page_stride_elems)
        : static_cast<size_t>(page_tokens) * static_cast<size_t>(kv_dim);
    const int page_mask = page_tokens - 1;
    const size_t kvh_off = static_cast<size_t>(kvh) * hd + slane * DPL;
    const int b8 = (lane ^ 8) << 2, b4 = (lane ^ 4) << 2;
    const int b2 = (lane ^ 2) << 2, b1 = (lane ^ 1) << 2;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float acc[DPL];
#pragma unroll
    for (int k = 0; k < DPL; ++k) acc[k] = 0.0f;

    // Sorted cell lists keep consecutive cells in the same logical page and
    // mostly adjacent slots: cache the page translation and base offset, and
    // defer table errors to one post-loop flag store.
    int last_lp = -1, last_phys = 0, last_t = -2, bad = 0;
    size_t base = 0;
    auto step = [&](int t) {
        if (t < 0 || t > qpos) return;
        if (t == last_t + 1 && (t & page_mask) != 0) {
            base += static_cast<size_t>(kv_dim);
            last_t = t;
        } else {
            int lp, slot;
            if (page_shift >= 0) {
                lp = t >> page_shift;
                slot = t & page_mask;
            } else {
                lp = t / page_tokens;
                slot = t - lp * page_tokens;
            }
            if (lp >= n_logical_pages) { bad = 1; return; }
            int phys;
            if (lp == last_lp) {
                phys = last_phys;
            } else {
                phys = block_table[lp];
                last_lp = lp;
                last_phys = phys;
            }
            if (phys < 0 || phys >= n_phys_pages) { bad = 1; return; }
            base = static_cast<size_t>(phys) * page_stride +
                   static_cast<size_t>(slot) * kv_dim + kvh_off;
            last_t = t;
        }
        float kv[DPL];
#pragma unroll
        for (int c = 0; c < DPL; c += 4) load_kv_vec<T, 4>(k_pool + base + c, kv + c);
        T vraw[DPL];
        load_raw_vec<T, DPL>(v_pool + base, vraw);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; k += 4) {
            d0 += qv[k + 0] * kv[k + 0];
            d1 += qv[k + 1] * kv[k + 1];
            d2 += qv[k + 2] * kv[k + 2];
            d3 += qv[k + 3] * kv[k + 3];
        }
        float d = (d0 + d1) + (d2 + d3);
        d += bpermute_f32(b8, d);
        d += bpermute_f32(b4, d);
        d += bpermute_f32(b2, d);
        d += bpermute_f32(b1, d);
        const float sc = d * scale;
        // Single-exp branchless online softmax: e = exp(-|sc - m_run|) is
        // alpha when the max grows and p otherwise; selecting alpha/p keeps
        // one expf and avoids divergent paths / loop-carried register copies.
        const float diff = sc - m_run;
        const bool upd = diff > 0.0f;
        const float e = __expf(-fabsf(diff));
        const float alpha = upd ? e : 1.0f;
        const float p = upd ? 1.0f : e;
        if (upd) m_run = sc;
        l_run = __fmaf_rn(l_run, alpha, p);
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            acc[k] = __fmaf_rn(p, raw_to_f32(vraw[k]), __fmul_rn(acc[k], alpha));
        }
    };
    if (dense) {
        for (int idx = 0; idx < nvis; ++idx) step(idx);
    } else {
        for (int idx = 0; idx < nvis; ++idx) step(cm[idx]);
    }
    if (bad && tid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;

    float * dst = out + (static_cast<size_t>(m) * n_heads + h) * hd + slane * DPL;
    if (m_run == -INFINITY) {
#pragma unroll
        for (int k = 0; k < DPL; ++k) dst[k] = 0.0f;
        return;
    }
#pragma unroll
    for (int k = 0; k < DPL; ++k) {
        float val = acc[k] / l_run;
        if (has_gate) val *= qsa_dev::sigmoid_stable(qh[hd + k]);
        dst[k] = val;
    }
}

template <int DPL>
__global__ void __launch_bounds__(64) qsa_reduce_splits_kernel(
    const float * __restrict__ part_out, const float * __restrict__ part_ml,
    const float * __restrict__ q, float * __restrict__ out,
    int n_mh, int hd, int has_gate, int num_splits) {
    constexpr int HD = DPL * 64;
    const int h = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const float * qh = q + static_cast<size_t>(h) * (has_gate ? 2 * hd : hd);

    float mg = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float m = part_ml[(static_cast<size_t>(s) * n_mh + h) * 2];
        mg = fmaxf(mg, m);
    }
    float lg = 0.0f;
    float o[DPL];
#pragma unroll
    for (int k = 0; k < DPL; ++k) o[k] = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const size_t idx = static_cast<size_t>(s) * n_mh + h;
        const float beta = expf(part_ml[idx * 2] - mg);
        if (beta == 0.0f) continue;
        lg += part_ml[idx * 2 + 1] * beta;
        const float * po = part_out + idx * HD + lane * DPL;
#pragma unroll
        for (int k = 0; k < DPL; ++k) o[k] += po[k] * beta;
    }
    float * dst = out + static_cast<size_t>(h) * hd + lane * DPL;
    if (mg == -INFINITY) {
#pragma unroll
        for (int k = 0; k < DPL; ++k) dst[k] = 0.0f;
        return;
    }
#pragma unroll
    for (int k = 0; k < DPL; ++k) {
        float val = o[k] / lg;
        if (has_gate) val *= qsa_dev::sigmoid_stable(qh[hd + lane * DPL + k]);
        dst[k] = val;
    }
}

template <typename T, int DPL>
int launch_fast_typed(void * stream, const float * q, const T * k_pool, const T * v_pool,
                      const int32_t * block_table, const int32_t * cells,
                      const int32_t * cells_count, float * out, int32_t * err_code,
                      int M, int pos0, int n_heads, int n_kv_heads, int hd,
                      int page_tokens, int n_phys_pages, int n_logical_pages,
                      int page_stride_elems, int cells_stride, int dense, int has_gate,
                      float scale, int num_splits, float * part_out, float * part_ml) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (!part_out || !part_ml) num_splits = 1;

    // Batched prefill: group H query heads sharing a kv_head in one block so
    // K/V is loaded once per cell and reused across the GQA group.  Numerically
    // bit-identical to qsa_attn_split_kernel (same cell/warp traversal, merge
    // order and FMA contraction: acc = fma(acc, alpha, p*v)).  Default: H=4
    // when the GQA group is a multiple of 4 (H=2 otherwise); override with
    // SI_QSA_ATTN_GROUP=2|4|8, or 0/1 to force the per-head kernel.  Decode
    // (M==1) and split reductions never use the grouped path.
    const int group = n_heads / n_kv_heads;
    // Quad kernel default for batched prefill when the head count is a
    // multiple of 4; SI_QSA_ATTN_GROUP (explicit) or SI_QSA_ATTN_QUAD=0 falls
    // back to the grouped/legacy paths below.
    int page_shift = -1;
    if (page_tokens > 0 && (page_tokens & (page_tokens - 1)) == 0) {
        int sh = 0;
        while ((1 << sh) < page_tokens) ++sh;
        page_shift = sh;
    }
    const char * genv = std::getenv("SI_QSA_ATTN_GROUP");
    const char * qenv = std::getenv("SI_QSA_ATTN_QUAD");
    const int pstride_eff = page_stride_elems > 0 ? page_stride_elems
        : page_tokens * (n_kv_heads * hd);
    // Quad needs enough warps to fill the 60 CUs: at M=32 the group kernel
    // (4x more blocks) is faster; M*n_heads >= 2048 covers M>=128 at 16 heads.
    const bool quad_ok = M > 1 && num_splits == 1 && (n_heads % 4) == 0 &&
                         M * n_heads >= 2048 &&
                         (sizeof(T) != 2 || (pstride_eff % 8) == 0) &&
                         !(genv && genv[0]) && !(qenv && qenv[0] == '0');
    const char * q2env = std::getenv("SI_QSA_ATTN_Q2");
    const char * q3env = std::getenv("SI_QSA_ATTN_Q3");
    if (quad_ok && !(q2env && q2env[0] == '0') &&
        !(q3env && q3env[0] == '0')) {
        const char * d2env = std::getenv("SI_QSA_ATTN_Q3_DOT2");
        const char * q4env = std::getenv("SI_QSA_ATTN_Q4");
        const bool use_dot2 = !(d2env && d2env[0] == '0');
        if (sizeof(T) == 2 && use_dot2 && !(q4env && q4env[0] == '0'))
            return si_gfx906_qsa_attn_q4_launch(stream, q, k_pool, v_pool,
                block_table, cells, cells_count, out, err_code, M, pos0,
                n_heads, n_kv_heads, hd, page_tokens, page_shift,
                n_phys_pages, n_logical_pages, page_stride_elems,
                cells_stride, dense, has_gate, scale, 1);
        return si_gfx906_qsa_attn_q3_launch(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale, sizeof(T) == 2 ? 1 : 0, use_dot2);
    }
    if (quad_ok && !(q2env && q2env[0] == '0')) {
        return si_gfx906_qsa_attn_q2_launch(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale, sizeof(T) == 2 ? 1 : 0);
    }
    if (quad_ok) {
        const int nw = 1;
        const int grid = M * (n_heads / 4);
        if (hd == 64) {
            if (nw == 4) qsa_attn_prefill_quad_kernel<T, 4, 4><<<grid, 256, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
            else if (nw == 2) qsa_attn_prefill_quad_kernel<T, 4, 2><<<grid, 128, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
            else qsa_attn_prefill_quad_kernel<T, 4, 1><<<grid, 64, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
        } else if (hd == 128) {
            if (nw == 4) qsa_attn_prefill_quad_kernel<T, 8, 4><<<grid, 256, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
            else if (nw == 2) qsa_attn_prefill_quad_kernel<T, 8, 2><<<grid, 128, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
            else qsa_attn_prefill_quad_kernel<T, 8, 1><<<grid, 64, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
        } else {
            if (nw == 4) qsa_attn_prefill_quad_kernel<T, 16, 4><<<grid, 256, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
            else if (nw == 2) qsa_attn_prefill_quad_kernel<T, 16, 2><<<grid, 128, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
            else qsa_attn_prefill_quad_kernel<T, 16, 1><<<grid, 64, 0, s>>>(q, k_pool, v_pool, block_table, cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
        }
        const hipError_t qerr = hipGetLastError();
        return qerr == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(qerr);
    }
    int gh = 0;
    if (M > 1 && group >= 2) {
        int want = 0;
        const char * e = std::getenv("SI_QSA_ATTN_GROUP");
        if (e && e[0]) want = std::atoi(e);
        else want = (group % 4 == 0) ? 4 : 2;
        if (want == 2 || want == 4 || want == 8) {
            if (group % want == 0) gh = want;
            else if (want != 2 && (group % 2) == 0) gh = 2;
        }
    }
    if (gh > 0 && num_splits > 1) {
        const int rc = si_hip_gfx906_qsa_attn_prefill_group_split(
            stream, sizeof(T) == 2 ? 1 : 0, DPL, gh, q,
            static_cast<const void *>(k_pool), static_cast<const void *>(v_pool),
            block_table, cells, cells_count, out, err_code, part_out, part_ml,
            M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
            n_phys_pages, n_logical_pages, page_stride_elems, cells_stride,
            dense ? 1 : 0, has_gate ? 1 : 0, scale, num_splits);
        if (rc != SI_QSA_ATTN_OK) return rc;
        qsa_reduce_splits_kernel<DPL><<<M * n_heads, 64, 0, s>>>(
            part_out, part_ml, q, out, M * n_heads, hd, has_gate ? 1 : 0, num_splits);
        const hipError_t rerr = hipGetLastError();
        return rerr == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(rerr);
    }
    if (gh > 0) {
        const int grid = M * n_heads / gh;
        si_hip_gfx906_graph_annotate_next_arg(22, 9, "pos0");
        if (gh == 2)
            qsa_attn_prefill_group_kernel<T, DPL, 2><<<grid, kFastBlock, 0, s>>>(
                q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
                M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
                n_phys_pages, n_logical_pages, page_stride_elems, cells_stride,
                dense, has_gate, scale);
        else if (gh == 4)
            qsa_attn_prefill_group_kernel<T, DPL, 4><<<grid, kFastBlock, 0, s>>>(
                q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
                M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
                n_phys_pages, n_logical_pages, page_stride_elems, cells_stride,
                dense, has_gate, scale);
        else
            qsa_attn_prefill_group_kernel<T, DPL, 8><<<grid, kFastBlock, 0, s>>>(
                q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
                M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
                n_phys_pages, n_logical_pages, page_stride_elems, cells_stride,
                dense, has_gate, scale);
        const hipError_t err = hipGetLastError();
        return err == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
    }

    const int grid = M * n_heads * num_splits;
    si_hip_gfx906_graph_annotate_next_arg(24, 11, "pos0");
    qsa_attn_split_kernel<T, DPL><<<grid, kFastBlock, 0, s>>>(
        q, k_pool, v_pool, block_table, cells, cells_count, out, part_out, part_ml,
        err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens, n_phys_pages,
        n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale,
        num_splits);
    if (num_splits > 1) {
        qsa_reduce_splits_kernel<DPL><<<M * n_heads, 64, 0, s>>>(
            part_out, part_ml, q, out, M * n_heads, hd, has_gate, num_splits);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}
}  // namespace

template <typename T>
static int run_fast(void * stream, const float * q, const T * k_pool, const T * v_pool,
                    const int32_t * block_table, const int32_t * cells,
                    const int32_t * cells_count, float * out, int32_t * err_code,
                    int M, int pos0, int n_heads, int n_kv_heads, int hd,
                    int page_tokens, int n_phys_pages, int n_logical_pages,
                    int page_stride_elems, int cells_stride, int dense, int has_gate,
                    float scale, void * part_scratch, size_t part_scratch_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!q || !k_pool || !v_pool || !block_table || !out || M <= 0 || pos0 < 0 ||
        n_heads <= 0 || n_kv_heads <= 0 || hd <= 0 || page_tokens <= 0 ||
        n_phys_pages <= 0 || n_logical_pages <= 0 || scale <= 0.0f)
        return SI_QSA_ATTN_ERR_ARG;
    if (n_heads % n_kv_heads != 0) return SI_QSA_ATTN_ERR_DIM;
    if (!dense && (!cells || !cells_count || cells_stride <= 0)) return SI_QSA_ATTN_ERR_DIM;
    if (dense) cells_stride = 0;
    if (hd != 64 && hd != 128 && hd != 256) return SI_QSA_ATTN_ERR_DIM;
    const int kv_dim = n_kv_heads * hd;
    const int pstride = page_stride_elems > 0 ? page_stride_elems : page_tokens * kv_dim;
    if ((kv_dim % 4) != 0 || (pstride % 4) != 0) return SI_QSA_ATTN_ERR_DIM;

    const int nvis_max = dense ? (pos0 + 1) : std::min(pos0 + 1, page_tokens * n_logical_pages);
    int num_splits = 1;
    if (M == 1 && nvis_max >= 96) {
        int target = std::max(1, 64 / n_heads);
        int by_len = nvis_max / 32;
        num_splits = std::min(kMaxSplits, std::min(target, std::max(1, by_len)));
    } else if (M >= 2 && M <= 4) {
        const int group = n_heads / n_kv_heads;
        int gh = 0;
        if (group >= 2) {
            const char * e = std::getenv("SI_QSA_ATTN_GROUP");
            int want = (e && e[0]) ? std::atoi(e) : ((group % 4 == 0) ? 4 : 2);
            if (want == 2 || want == 4 || want == 8) {
                if (group % want == 0) gh = want;
                else if (want != 2 && (group % 2) == 0) gh = 2;
            }
        }
        if (gh > 0) {
            static const int target_blocks = [] {
                const char * e = std::getenv("SI_QSA_ATTN_M_GROUP_BLOCKS");
                int v = (e && e[0]) ? std::atoi(e) : 128;
                return std::max(1, v);
            }();
            const int base_blocks = M * n_heads / gh;
            num_splits = std::min(kMaxSplits, std::max(1, (target_blocks + base_blocks - 1) / base_blocks));
        }
    }
    float * po = static_cast<float *>(part_scratch);
    float * pm = nullptr;
    if (num_splits > 1) {
        const size_t max_nh = static_cast<size_t>(M) * n_heads;
        const size_t po_floats = static_cast<size_t>(kMaxSplits) * max_nh * hd;
        const size_t total_bytes = (po_floats + static_cast<size_t>(kMaxSplits) * max_nh * 2) * sizeof(float);
        if (!po || part_scratch_bytes < total_bytes) num_splits = 1;
        else pm = po + po_floats;
    }

    if (hd == 64)
        return launch_fast_typed<T, 1>(stream, q, k_pool, v_pool, block_table, cells,
            cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens,
            n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale, num_splits, po, pm);
    if (hd == 128)
        return launch_fast_typed<T, 2>(stream, q, k_pool, v_pool, block_table, cells,
            cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens,
            n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale, num_splits, po, pm);
    return launch_fast_typed<T, 4>(stream, q, k_pool, v_pool, block_table, cells,
        cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale, num_splits, po, pm);
}

extern "C" int si_hip_gfx906_qsa_attn_fast_fp16(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code_dev,
    int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate, float scale,
    void * part_scratch, size_t part_scratch_bytes) {
    return run_fast<__half>(stream, q, static_cast<const __half *>(k_pool),
        static_cast<const __half *>(v_pool), block_table, cells, cells_count, out,
        err_code_dev, M, pos0, n_heads, n_kv_heads, head_dim, page_tokens,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale,
        part_scratch, part_scratch_bytes);
}

extern "C" int si_hip_gfx906_qsa_attn_fast_f32(
    void * stream, const float * q, const float * k_pool, const float * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code_dev,
    int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate, float scale,
    void * part_scratch, size_t part_scratch_bytes) {
    return run_fast<float>(stream, q, k_pool, v_pool, block_table, cells, cells_count, out,
        err_code_dev, M, pos0, n_heads, n_kv_heads, head_dim, page_tokens,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale,
        part_scratch, part_scratch_bytes);
}
