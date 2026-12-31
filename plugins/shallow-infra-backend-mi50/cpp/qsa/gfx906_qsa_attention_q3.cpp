// Shallow Infra gfx906 QSA prefill attention (q3): q2 paired-cell kernel
// plus two inner-loop reductions:
//   * FP16 QK dot2: Q is rounded once to half2 outside the cell loop and the
//     half KV pool is consumed directly as half2 via v_dot2_f32_f16, replacing
//     16 mixed-precision FMAs per cell with 8 dot2 ops (no per-cell converts).
//     Softmax p/alpha and the PV accumulator remain float32.
//   * Rescale skip: the paired online-softmax merge only rescales acc when the
//     running max actually grows (m_new != m_old).  When m_new == m_old the
//     scale factor is exactly 1.0, so the 16 acc multiplies and the alpha exp
//     are skipped with bit-identical results; the max grows O(log n) times.
// Layout, dispatch contract and single-cell fallback match q2.
#include "qsa/gfx906_qsa_attention_abi.h"
#include "qsa/gfx906_qsa_attention_q3.h"
#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

namespace {

__device__ inline float bpermute_f32_q3(int addr, float v) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(addr, __float_as_int(v)));
}

// v_exp_f32 computes 2^x directly; folding log2(e) into the attention scale
// lets softmax use it without the extra per-score multiply __expf emits.
__device__ inline float exp2_hw_q3(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Load DPL consecutive K elements as floats (codegen folds half loads into
// v_fma_mix_f32 with f16 operands on gfx906).
template <typename T, int DPL>
__device__ __forceinline__ void load_k_vec_q3(const T * __restrict__ base, float * v) {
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

// Load DPL half elements as packed half2 pairs directly (no conversion).
template <int DPL>
__device__ __forceinline__ void load_k_half2_q3(const __half * __restrict__ base,
                                              __half2 * out) {
    static_assert((DPL % 8) == 0, "dot2 path requires DPL multiple of 8");
#pragma unroll
    for (int c = 0; c + 8 <= DPL; c += 8) {
        uint4 u;
        __builtin_memcpy(&u, base + c, sizeof(uint4));
        __builtin_memcpy(out + (c >> 1) + 0, &u.x, sizeof(__half2));
        __builtin_memcpy(out + (c >> 1) + 1, &u.y, sizeof(__half2));
        __builtin_memcpy(out + (c >> 1) + 2, &u.z, sizeof(__half2));
        __builtin_memcpy(out + (c >> 1) + 3, &u.w, sizeof(__half2));
    }
}

template <typename T, int DPL>
__device__ __forceinline__ void load_v_raw_q3(const T * __restrict__ base, T * out) {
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

__device__ inline float raw_to_f32_q3(__half h) { return __half2float(h); }
__device__ inline float raw_to_f32_q3(float f) { return f; }

// 8-way FP16 dot2 of DPL elements using 4 independent accumulators.
template <int DPL>
__device__ __forceinline__ float dot2_half2_q3(const __half2 * qh, const __half2 * kh) {
    static_assert((DPL % 8) == 0, "dot2 path requires DPL multiple of 8");
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int k = 0; k < (DPL >> 1); k += 2) {
        d0 = __builtin_amdgcn_fdot2(qh[k + 0], kh[k + 0], d0, 0);
        d1 = __builtin_amdgcn_fdot2(qh[k + 1], kh[k + 1], d1, 0);
    }
    return d0 + d1;
}

template <typename T, int DPL, bool DOT2>
__global__ void __launch_bounds__(64) qsa_attn_prefill_q3_kernel(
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
    __half2 qh2[DPL > 1 ? (DPL >> 1) : 1];
    if constexpr (DOT2 && sizeof(T) == 2) {
#pragma unroll
        for (int k = 0; k < DPL; k += 2)
            qh2[k >> 1] = __floats2half2_rn(qv[k], qv[k + 1]);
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

    const float scale_l2 = scale * 1.4426950408889634f;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float acc[DPL];
#pragma unroll
    for (int k = 0; k < DPL; ++k) acc[k] = 0.0f;

    int last_lp = -1, last_phys = 0, last_t = -2, bad = 0;
    size_t base_cache = 0;
    auto advance_t = [&](int t, size_t & out_base) -> bool {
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
                         static_cast<size_t>(slot) * kv_dim;
            last_t = t;
        }
        out_base = base_cache;
        return true;
    };

    auto dot_cell = [&](const T * kp) -> float {
        if constexpr (DOT2 && sizeof(T) == 2) {
            __half2 kh[DPL >> 1];
            load_k_half2_q3<DPL>(reinterpret_cast<const __half *>(kp), kh);
            return dot2_half2_q3<DPL>(qh2, kh);
        } else {
            float kv[DPL];
            load_k_vec_q3<T, DPL>(kp, kv);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int k = 0; k < DPL; k += 4) {
                d0 += qv[k + 0] * kv[k + 0];
                d1 += qv[k + 1] * kv[k + 1];
                d2 += qv[k + 2] * kv[k + 2];
                d3 += qv[k + 3] * kv[k + 3];
            }
            return (d0 + d1) + (d2 + d3);
        }
    };

    // Single-cell update with the same rescale-skip fast path as the pair loop.
    auto process_one = [&](size_t base) {
        float d = dot_cell(k_pool + base);
        T vraw[DPL];
        load_v_raw_q3<T, DPL>(v_pool + base, vraw);
        d += bpermute_f32_q3(b8, d);
        d += bpermute_f32_q3(b4, d);
        d += bpermute_f32_q3(b2, d);
        d += bpermute_f32_q3(b1, d);
        const float sc = d * scale_l2;
        if (sc > m_run) {
            const float alpha = exp2_hw_q3(m_run - sc);
            m_run = sc;
            l_run = __fmaf_rn(l_run, alpha, 1.0f);
#pragma unroll
            for (int k = 0; k < DPL; ++k)
                acc[k] = __fmaf_rn(1.0f, raw_to_f32_q3(vraw[k]),
                                   __fmul_rn(acc[k], alpha));
        } else {
            const float p = exp2_hw_q3(sc - m_run);
            l_run += p;
#pragma unroll
            for (int k = 0; k < DPL; ++k)
                acc[k] = __fmaf_rn(p, raw_to_f32_q3(vraw[k]), acc[k]);
        }
    };

    for (int idx = 0; idx < nvis; idx += 2) {
        const bool has_b = (idx + 1 < nvis);
        int ta = dense ? idx : cm[idx];
        int tb = has_b ? (dense ? idx + 1 : cm[idx + 1]) : -1;
        // Cell indices and causal/page checks are wave-uniform; force them
        // into SGPRs so the advance conditions compile to scalar branches
        // instead of per-lane exec-mask trees.
        ta = __builtin_amdgcn_readfirstlane(ta);
        tb = __builtin_amdgcn_readfirstlane(tb);
        const bool fa = ta >= 0 && ta <= qpos;
        const bool fb = has_b && tb >= 0 && tb <= qpos;
        size_t ba_off = 0, bb_off = 0;
        bool va = false, vb = false;
        bool paired = false;
        if (fa && fb && tb == ta + 1 && (ta & page_mask) != 0 &&
            (tb & page_mask) != 0) {
            if (ta == last_t + 1) {
                // Same-page consecutive pair continuing the cached run.
                base_cache += static_cast<size_t>(kv_dim);
                ba_off = base_cache;
                base_cache += static_cast<size_t>(kv_dim);
                bb_off = base_cache;
                last_t = tb;
                va = true;
                vb = true;
                paired = true;
            } else {
                // Pool-start pair: map ta once, tb shares its page/slot+1.
                int lp, slot;
                if (page_shift >= 0) {
                    lp = ta >> page_shift;
                    slot = ta & page_mask;
                } else {
                    lp = ta / page_tokens;
                    slot = ta - lp * page_tokens;
                }
                if (lp < n_logical_pages) {
                    int phys;
                    if (lp == last_lp) {
                        phys = last_phys;
                    } else {
                        phys = block_table[lp];
                        last_lp = lp;
                        last_phys = phys;
                    }
                    if (phys >= 0 && phys < n_phys_pages) {
                        base_cache = static_cast<size_t>(phys) * page_stride +
                                     static_cast<size_t>(slot) * kv_dim;
                        ba_off = base_cache;
                        base_cache += static_cast<size_t>(kv_dim);
                        bb_off = base_cache;
                        last_t = tb;
                        va = true;
                        vb = true;
                        paired = true;
                    } else {
                        bad = 1;
                    }
                }
            }
        }
        if (!paired) {
            va = fa ? advance_t(ta, ba_off) : false;
            vb = fb ? advance_t(tb, bb_off) : false;
        }
        const size_t ba = ba_off + kvh_off;
        const size_t bb = bb_off + kvh_off;
        if (va && vb) {
            float da, db;
            T vra[DPL], vrb[DPL];
            if constexpr (DOT2 && sizeof(T) == 2) {
                __half2 ka[DPL >> 1], kb[DPL >> 1];
                load_k_half2_q3<DPL>(reinterpret_cast<const __half *>(k_pool + ba), ka);
                load_k_half2_q3<DPL>(reinterpret_cast<const __half *>(k_pool + bb), kb);
                da = dot2_half2_q3<DPL>(qh2, ka);
                db = dot2_half2_q3<DPL>(qh2, kb);
                load_v_raw_q3<T, DPL>(v_pool + ba, vra);
                load_v_raw_q3<T, DPL>(v_pool + bb, vrb);
            } else {
                float ka[DPL], kb[DPL];
                load_k_vec_q3<T, DPL>(k_pool + ba, ka);
                load_k_vec_q3<T, DPL>(k_pool + bb, kb);
                load_v_raw_q3<T, DPL>(v_pool + ba, vra);
                load_v_raw_q3<T, DPL>(v_pool + bb, vrb);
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
                da = (a0 + a1) + (a2 + a3);
                db = (c0 + c1) + (c2 + c3);
            }
            da += bpermute_f32_q3(b8, da);
            db += bpermute_f32_q3(b8, db);
            da += bpermute_f32_q3(b4, da);
            db += bpermute_f32_q3(b4, db);
            da += bpermute_f32_q3(b2, da);
            db += bpermute_f32_q3(b2, db);
            da += bpermute_f32_q3(b1, da);
            db += bpermute_f32_q3(b1, db);
            const float sa = da * scale_l2;
            const float sb = db * scale_l2;
            const float old_m = m_run;
            const float m_new = fmaxf(old_m, fmaxf(sa, sb));
            const float pa = exp2_hw_q3(sa - m_new);
            const float pb = exp2_hw_q3(sb - m_new);
            m_run = m_new;
            if (m_new == old_m) {
                // alpha == 1 exactly: skip accumulator rescale and alpha exp.
                l_run += pa + pb;
#pragma unroll
                for (int k = 0; k < DPL; ++k) {
                    const float mid = __fmaf_rn(pa, raw_to_f32_q3(vra[k]), acc[k]);
                    acc[k] = __fmaf_rn(pb, raw_to_f32_q3(vrb[k]), mid);
                }
            } else {
                const float alpha = exp2_hw_q3(old_m - m_new);
                l_run = __fmaf_rn(l_run, alpha, pa + pb);
#pragma unroll
                for (int k = 0; k < DPL; ++k) {
                    const float scaled = __fmul_rn(acc[k], alpha);
                    const float mid = __fmaf_rn(pa, raw_to_f32_q3(vra[k]), scaled);
                    acc[k] = __fmaf_rn(pb, raw_to_f32_q3(vrb[k]), mid);
                }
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

template <typename T, int DPL, bool DOT2>
int q3_launch_typed(void * stream, const float * q, const T * k_pool,
                 const T * v_pool, const int32_t * block_table,
                 const int32_t * cells, const int32_t * cells_count,
                 float * out, int32_t * err_code, int M, int pos0,
                 int n_heads, int n_kv_heads, int hd, int page_tokens,
                 int page_shift, int n_phys_pages, int n_logical_pages,
                 int page_stride_elems, int cells_stride, int dense,
                 int has_gate, float scale) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid = M * (n_heads >> 2);
    qsa_attn_prefill_q3_kernel<T, DPL, DOT2><<<grid, 64, 0, s>>>(
        q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
        M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense,
        has_gate, scale);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK
                             : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}

template <typename T, bool DOT2>
int q3_dispatch_dpl(void * stream, const float * q, const T * k_pool,
                 const T * v_pool, const int32_t * block_table,
                 const int32_t * cells, const int32_t * cells_count,
                 float * out, int32_t * err_code, int M, int pos0,
                 int n_heads, int n_kv_heads, int hd, int page_tokens,
                 int page_shift, int n_phys_pages, int n_logical_pages,
                 int page_stride_elems, int cells_stride, int dense,
                 int has_gate, float scale) {
    if (hd == 64)
        return q3_launch_typed<T, 4, false>(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale);
    if (hd == 128)
        return q3_launch_typed<T, 8, DOT2>(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale);
    return q3_launch_typed<T, 16, DOT2>(stream, q, k_pool, v_pool,
        block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
        n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
        n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
        scale);
}

}  // namespace

int si_gfx906_qsa_attn_q3_launch(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale, int is_half, int use_dot2) {
    if (is_half) {
        if (use_dot2)
            return q3_dispatch_dpl<__half, true>(stream, q,
                static_cast<const __half *>(k_pool),
                static_cast<const __half *>(v_pool), block_table, cells,
                cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd,
                page_tokens, page_shift, n_phys_pages, n_logical_pages,
                page_stride_elems, cells_stride, dense, has_gate, scale);
        return q3_dispatch_dpl<__half, false>(stream, q,
            static_cast<const __half *>(k_pool),
            static_cast<const __half *>(v_pool), block_table, cells,
            cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd,
            page_tokens, page_shift, n_phys_pages, n_logical_pages,
            page_stride_elems, cells_stride, dense, has_gate, scale);
    }
    return q3_dispatch_dpl<float, false>(stream, q,
        static_cast<const float *>(k_pool),
        static_cast<const float *>(v_pool), block_table, cells, cells_count,
        out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens,
        page_shift, n_phys_pages, n_logical_pages, page_stride_elems,
        cells_stride, dense, has_gate, scale);
}
