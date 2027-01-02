// Cell-split variant of qsa_attn_prefill_group_kernel for M=2..4 verify.
//
// The unsplit group kernel launches only M*n_heads/H blocks (16 for M=4 at
// 16 query heads / 8 GQA group / H=4), leaving most of the 60-CU gfx906 idle
// on long sparse cell lists.  Splitting the visible cell list across S blocks
// keeps the same per-(query, head, cell) traversal order inside each segment
// and reuses the existing split reducer for the final merge.
#include "qsa/gfx906_qsa_attention_group_split.hpp"

#include "core/gfx906_graph_abi.h"
#include "core/mi50_card_api.h"
#include "qsa/gfx906_qsa_attention_abi.h"
#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr int kFastBlock = 256;
constexpr int kFastWarps = kFastBlock / 64;

__device__ inline float warp_sum64(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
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

template <typename T, int DPL, int H>
__global__ void __launch_bounds__(kFastBlock) qsa_attn_prefill_group_split_kernel(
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
    float scale, float * __restrict__ part_out,
    float * __restrict__ part_ml, int num_splits) {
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
    const int split = bid % num_splits;
    const int gbid = bid / num_splits;
    const int hg = gbid % ngroups;
    const int t1 = gbid / ngroups;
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
    const int per = (nvis + num_splits - 1) / num_splits;
    const int i_begin = split * per;
    const int i_end = ((split + 1) * per < nvis) ? (split + 1) * per : nvis;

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

    for (int idx = i_begin + wid; idx < i_end; idx += kFastWarps) {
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
        const size_t n_mh = static_cast<size_t>(M) * n_heads;
#pragma unroll
        for (int hh = 0; hh < H; ++hh) {
            float mg = -INFINITY;
#pragma unroll
            for (int w = 0; w < kFastWarps; ++w) mg = fmaxf(mg, sm_m[hh][w]);
            const size_t idxp = static_cast<size_t>(split) * n_mh +
                                static_cast<size_t>(m) * n_heads + (h0 + hh);
            if (mg == -INFINITY) {
                if (lane == 0) {
                    part_ml[idxp * 2] = -INFINITY;
                    part_ml[idxp * 2 + 1] = 0.0f;
                }
#pragma unroll
                for (int k = 0; k < DPL; ++k)
                    part_out[idxp * HD + lane * DPL + k] = 0.0f;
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
                for (int k = 0; k < DPL; ++k)
                    o[k] += sm_acc[hh][w][k][lane] * beta;
            }
            if (lane == 0) {
                part_ml[idxp * 2] = mg;
                part_ml[idxp * 2 + 1] = lg;
            }
#pragma unroll
            for (int k = 0; k < DPL; ++k)
                part_out[idxp * HD + lane * DPL + k] = o[k];
        }
    }
}

template <typename T, int DPL, int H>
int launch_split(void * stream, const float * q, const T * k_pool, const T * v_pool,
                 const int32_t * block_table, const int32_t * cells,
                 const int32_t * cells_count, float * out, int32_t * err_code,
                 float * part_out, float * part_ml, int M, int pos0, int n_heads,
                 int n_kv_heads, int hd, int page_tokens, int page_shift,
                 int n_phys_pages, int n_logical_pages, int page_stride_elems,
                 int cells_stride, int dense, int has_gate, float scale,
                 int num_splits) {
    const int grid = (M * n_heads / H) * num_splits;
    si_hip_gfx906_graph_annotate_next_arg(25, 9, "pos0");
    qsa_attn_prefill_group_split_kernel<T, DPL, H><<<grid, kFastBlock, 0,
                                                      reinterpret_cast<hipStream_t>(stream)>>>(
        q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
        M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
        n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale,
        part_out, part_ml, num_splits);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK
                             : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}

}  // namespace

#define SI_QSA_GROUP_H_DISPATCH(T, DPL, STREAM, ...)                    \
    switch (H) {                                                        \
        case 2: return launch_split<T, DPL, 2>(STREAM, __VA_ARGS__);    \
        case 4: return launch_split<T, DPL, 4>(STREAM, __VA_ARGS__);    \
        case 8: return launch_split<T, DPL, 8>(STREAM, __VA_ARGS__);    \
        default: return SI_QSA_ATTN_ERR_ARG;                            \
    }

extern "C" int si_hip_gfx906_qsa_attn_prefill_group_split(
    void * stream, int kv_is_fp16, int dpl, int H,
    const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code,
    float * part_out, float * part_ml,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale, int num_splits) {
    if (!stream || !q || !k_pool || !v_pool || !block_table || !out ||
        !part_out || !part_ml || M <= 0 || num_splits <= 1 || dpl <= 0 ||
        hd != dpl * 64 || (n_heads % H) != 0 || (n_heads % n_kv_heads) != 0)
        return SI_QSA_ATTN_ERR_ARG;
    auto * s = reinterpret_cast<hipStream_t>(stream);
    if (kv_is_fp16) {
        const auto * kp = static_cast<const __half *>(k_pool);
        const auto * vp = static_cast<const __half *>(v_pool);
        if (dpl == 1) {
            SI_QSA_GROUP_H_DISPATCH(__half, 1, s, q, kp, vp, block_table,
                cells, cells_count, out, err_code, part_out, part_ml, M, pos0,
                n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
                n_logical_pages, page_stride_elems, cells_stride, dense,
                has_gate, scale, num_splits)
        }
        if (dpl == 2) {
            SI_QSA_GROUP_H_DISPATCH(__half, 2, s, q, kp, vp, block_table,
                cells, cells_count, out, err_code, part_out, part_ml, M, pos0,
                n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
                n_logical_pages, page_stride_elems, cells_stride, dense,
                has_gate, scale, num_splits)
        }
        if (dpl == 4) {
            SI_QSA_GROUP_H_DISPATCH(__half, 4, s, q, kp, vp, block_table,
                cells, cells_count, out, err_code, part_out, part_ml, M, pos0,
                n_heads, n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
                n_logical_pages, page_stride_elems, cells_stride, dense,
                has_gate, scale, num_splits)
        }
        return SI_QSA_ATTN_ERR_ARG;
    }
    const auto * kp = static_cast<const float *>(k_pool);
    const auto * vp = static_cast<const float *>(v_pool);
    if (dpl == 1) {
        SI_QSA_GROUP_H_DISPATCH(float, 1, s, q, kp, vp, block_table, cells,
            cells_count, out, err_code, part_out, part_ml, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale, num_splits)
    }
    if (dpl == 2) {
        SI_QSA_GROUP_H_DISPATCH(float, 2, s, q, kp, vp, block_table, cells,
            cells_count, out, err_code, part_out, part_ml, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale, num_splits)
    }
    if (dpl == 4) {
        SI_QSA_GROUP_H_DISPATCH(float, 4, s, q, kp, vp, block_table, cells,
            cells_count, out, err_code, part_out, part_ml, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale, num_splits)
    }
    return SI_QSA_ATTN_ERR_ARG;
}
