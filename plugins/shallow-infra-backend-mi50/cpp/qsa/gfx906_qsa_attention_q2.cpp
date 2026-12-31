// Shallow Infra gfx906 QSA prefill attention: quad kernel + paired cells.
//
// Same 4-head/16-lane layout (DPL = hd/16) as qsa_attn_prefill_quad_kernel.
// The inner loop consumes two cells per iteration: both cells' K/V loads are
// issued together, their 16-lane bpermute reductions are interleaved, and the
// online softmax merges both cells with a single accumulator rescale
//   m' = max(m, sa, sb)
//   acc' = acc*exp(m-m') + exp(sa-m')*Va + exp(sb-m')*Vb
// which is algebraically identical to the sequential update but halves the
// per-cell accumulator scaling and exposes 2x ILP to hide load/shuffle
// latency.  Cells that are causally masked or table-invalid fall back to the
// exact single-cell branchless update.
#include "qsa/gfx906_qsa_attention_abi.h"
#include "qsa/gfx906_qsa_attention_q2.h"
#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace {

__device__ inline float bpermute_f32_q2(int addr, float v) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(addr, __float_as_int(v)));
}

// Load DPL consecutive K elements as floats using vector loads (same codegen
// shape as attention_fast's load_kv_vec<T, 4> loop).
template <typename T, int DPL>
__device__ __forceinline__ void load_k_vec(const T * __restrict__ base, float * v) {
    if constexpr (sizeof(T) == 2) {
        if constexpr (DPL >= 8) {
#pragma unroll
            for (int c = 0; c + 8 <= DPL; c += 8) {
                uint4 u;
                __builtin_memcpy(&u, base + c, sizeof(uint4));
                __half2 h0, h1, h2, h3;
                __builtin_memcpy(&h0, &u.x, sizeof(__half2));
                __builtin_memcpy(&h1, &u.y, sizeof(__half2));
                __builtin_memcpy(&h2, &u.z, sizeof(__half2));
                __builtin_memcpy(&h3, &u.w, sizeof(__half2));
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                v[c + 0] = f0.x; v[c + 1] = f0.y;
                v[c + 2] = f1.x; v[c + 3] = f1.y;
                v[c + 4] = f2.x; v[c + 5] = f2.y;
                v[c + 6] = f3.x; v[c + 7] = f3.y;
            }
        }
        if constexpr ((DPL % 8) != 0) {
            uint2 u;
            __builtin_memcpy(&u, base + (DPL - 4), sizeof(uint2));
            __half2 h0, h1;
            __builtin_memcpy(&h0, &u.x, sizeof(__half2));
            __builtin_memcpy(&h1, &u.y, sizeof(__half2));
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            v[DPL - 4] = f0.x; v[DPL - 3] = f0.y;
            v[DPL - 2] = f1.x; v[DPL - 1] = f1.y;
        }
    } else {
#pragma unroll
        for (int c = 0; c < DPL; c += 4) {
            float4 f;
            __builtin_memcpy(&f, base + c, sizeof(float4));
            v[c + 0] = f.x; v[c + 1] = f.y;
            v[c + 2] = f.z; v[c + 3] = f.w;
        }
    }
}

template <typename T, int DPL>
__device__ __forceinline__ void load_v_raw(const T * __restrict__ base, T * out) {
    if constexpr (sizeof(T) == 2) {
        if constexpr (DPL >= 8) {
#pragma unroll
            for (int c = 0; c + 8 <= DPL; c += 8) {
                uint4 u;
                __builtin_memcpy(&u, base + c, sizeof(uint4));
                __builtin_memcpy(out + c, &u, sizeof(uint4));
            }
        }
        if constexpr ((DPL % 8) != 0) {
            uint2 u;
            __builtin_memcpy(&u, base + (DPL - 4), sizeof(uint2));
            __builtin_memcpy(out + (DPL - 4), &u, sizeof(uint2));
        }
    } else {
#pragma unroll
        for (int c = 0; c < DPL; c += 4) {
            float4 f;
            __builtin_memcpy(&f, base + c, sizeof(float4));
            __builtin_memcpy(out + c, &f, sizeof(float4));
        }
    }
}

__device__ inline float raw_to_f32_q2(__half h) { return __half2float(h); }
__device__ inline float raw_to_f32_q2(float f) { return f; }

template <typename T, int DPL>
__global__ void __launch_bounds__(64) qsa_attn_prefill_q2_kernel(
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
    const int lane = static_cast<int>(threadIdx.x);
    const int hsub = lane >> 4;
    const int slane = lane & 15;
    const int nhb = n_heads >> 2;
    const int bid = static_cast<int>(blockIdx.x);
    const int m = bid / nhb;
    const int h = (bid % nhb) * 4 + hsub;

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

    int last_lp = -1, last_phys = 0, last_t = -2, bad = 0;
    size_t base_cache = 0;
    auto advance = [&](int idx, size_t & out_base) -> bool {
        const int t = dense ? idx : cm[idx];
        if (t < 0 || t > qpos) return false;
        if (t == last_t + 1 && (t & page_mask) != 0) {
            base_cache += static_cast<size_t>(kv_dim);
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
            if (lp >= n_logical_pages) { bad = 1; return false; }
            int phys;
            if (lp == last_lp) {
                phys = last_phys;
            } else {
                phys = block_table[lp];
                last_lp = lp;
                last_phys = phys;
            }
            if (phys < 0 || phys >= n_phys_pages) { bad = 1; return false; }
            base_cache = static_cast<size_t>(phys) * page_stride +
                         static_cast<size_t>(slot) * kv_dim + kvh_off;
            last_t = t;
        }
        out_base = base_cache;
        return true;
    };

    // Single-cell branchless update (exact quad kernel semantics).
    auto process_one = [&](size_t base) {
        float kv[DPL];
        load_k_vec<T, DPL>(k_pool + base, kv);
        T vraw[DPL];
        load_v_raw<T, DPL>(v_pool + base, vraw);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; k += 4) {
            d0 += qv[k + 0] * kv[k + 0];
            d1 += qv[k + 1] * kv[k + 1];
            d2 += qv[k + 2] * kv[k + 2];
            d3 += qv[k + 3] * kv[k + 3];
        }
        float d = (d0 + d1) + (d2 + d3);
        d += bpermute_f32_q2(b8, d);
        d += bpermute_f32_q2(b4, d);
        d += bpermute_f32_q2(b2, d);
        d += bpermute_f32_q2(b1, d);
        const float sc = d * scale;
        const float diff = sc - m_run;
        const bool upd = diff > 0.0f;
        const float e = __expf(-fabsf(diff));
        const float alpha = upd ? e : 1.0f;
        const float p = upd ? 1.0f : e;
        if (upd) m_run = sc;
        l_run = __fmaf_rn(l_run, alpha, p);
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            acc[k] = __fmaf_rn(p, raw_to_f32_q2(vraw[k]),
                               __fmul_rn(acc[k], alpha));
        }
    };

    for (int idx = 0; idx < nvis; idx += 2) {
        const bool has_b = (idx + 1 < nvis);
        size_t ba = 0, bb = 0;
        const bool va = advance(idx, ba);
        const bool vb = has_b ? advance(idx + 1, bb) : false;
        if (va && vb) {
            float ka[DPL], kb[DPL];
            load_k_vec<T, DPL>(k_pool + ba, ka);
            load_k_vec<T, DPL>(k_pool + bb, kb);
            T vra[DPL], vrb[DPL];
            load_v_raw<T, DPL>(v_pool + ba, vra);
            load_v_raw<T, DPL>(v_pool + bb, vrb);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
            for (int k = 0; k < DPL; k += 4) {
                a0 += qv[k + 0] * ka[k + 0];
                a1 += qv[k + 1] * ka[k + 1];
                a2 += qv[k + 2] * ka[k + 2];
                a3 += qv[k + 3] * ka[k + 3];
                c0 += qv[k + 0] * kb[k + 0];
                c1 += qv[k + 1] * kb[k + 1];
                c2 += qv[k + 2] * kb[k + 2];
                c3 += qv[k + 3] * kb[k + 3];
            }
            float da = (a0 + a1) + (a2 + a3);
            float db = (c0 + c1) + (c2 + c3);
            da += bpermute_f32_q2(b8, da);
            db += bpermute_f32_q2(b8, db);
            da += bpermute_f32_q2(b4, da);
            db += bpermute_f32_q2(b4, db);
            da += bpermute_f32_q2(b2, da);
            db += bpermute_f32_q2(b2, db);
            da += bpermute_f32_q2(b1, da);
            db += bpermute_f32_q2(b1, db);
            const float sa = da * scale;
            const float sb = db * scale;
            // Paired online-softmax merge: one accumulator rescale for both.
            const float m_new = fmaxf(m_run, fmaxf(sa, sb));
            const float alpha = __expf(m_run - m_new);
            const float pa = __expf(sa - m_new);
            const float pb = __expf(sb - m_new);
            m_run = m_new;
            l_run = __fmaf_rn(l_run, alpha, pa + pb);
#pragma unroll
            for (int k = 0; k < DPL; ++k) {
                const float scaled = __fmul_rn(acc[k], alpha);
                const float mid = __fmaf_rn(pa, raw_to_f32_q2(vra[k]), scaled);
                acc[k] = __fmaf_rn(pb, raw_to_f32_q2(vrb[k]), mid);
            }
        } else {
            if (va) process_one(ba);
            if (vb) process_one(bb);
        }
    }
    if (bad && lane == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;

    float * dst = out + (static_cast<size_t>(m) * n_heads + h) * hd +
                  slane * DPL;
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

template <typename T, int DPL>
int q2_launch_typed(void * stream, const float * q, const T * k_pool,
                 const T * v_pool, const int32_t * block_table,
                 const int32_t * cells, const int32_t * cells_count,
                 float * out, int32_t * err_code, int M, int pos0,
                 int n_heads, int n_kv_heads, int hd, int page_tokens,
                 int page_shift, int n_phys_pages, int n_logical_pages,
                 int page_stride_elems, int cells_stride, int dense,
                 int has_gate, float scale) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid = M * (n_heads >> 2);
    qsa_attn_prefill_q2_kernel<T, DPL><<<grid, 64, 0, s>>>(
        q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
        M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense,
        has_gate, scale);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK
                             : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}

template <typename T>
int q2_dispatch_dpl(void * stream, const float * q, const T * k_pool,
                 const T * v_pool, const int32_t * block_table,
                 const int32_t * cells, const int32_t * cells_count,
                 float * out, int32_t * err_code, int M, int pos0,
                 int n_heads, int n_kv_heads, int hd, int page_tokens,
                 int page_shift, int n_phys_pages, int n_logical_pages,
                 int page_stride_elems, int cells_stride, int dense,
                 int has_gate, float scale) {
    if (hd == 64)
        return q2_launch_typed<T, 4>(stream, q, k_pool, v_pool, block_table,
            cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads,
            hd, page_tokens, page_shift, n_phys_pages, n_logical_pages,
            page_stride_elems, cells_stride, dense, has_gate, scale);
    if (hd == 128)
        return q2_launch_typed<T, 8>(stream, q, k_pool, v_pool, block_table,
            cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads,
            hd, page_tokens, page_shift, n_phys_pages, n_logical_pages,
            page_stride_elems, cells_stride, dense, has_gate, scale);
    return q2_launch_typed<T, 16>(stream, q, k_pool, v_pool, block_table,
        cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd,
        page_tokens, page_shift, n_phys_pages, n_logical_pages,
        page_stride_elems, cells_stride, dense, has_gate, scale);
}

}  // namespace

int si_gfx906_qsa_attn_q2_launch(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale, int is_half) {
    if (is_half)
        return q2_dispatch_dpl<__half>(stream, q,
            static_cast<const __half *>(k_pool),
            static_cast<const __half *>(v_pool), block_table, cells,
            cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd,
            page_tokens, page_shift, n_phys_pages, n_logical_pages,
            page_stride_elems, cells_stride, dense, has_gate, scale);
    return q2_dispatch_dpl<float>(stream, q, static_cast<const float *>(k_pool),
        static_cast<const float *>(v_pool), block_table, cells, cells_count,
        out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens,
        page_shift, n_phys_pages, n_logical_pages, page_stride_elems,
        cells_stride, dense, has_gate, scale);
}
