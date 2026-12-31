// Shallow Infra gfx906 QSA prefill attention (q4): FP16 dot2 QK paired-cell
// kernel with a 4-cell contiguous-run fast path.
//
// The selected cell list is sorted and typically arrives in runs of 4
// (selected 4-token pools).  q4 loads the run's cell indices once, maps the
// run start through the page table once, and processes the two cell pairs
// back-to-back with no per-pair cell-index load or page/advance logic.  The
// online-softmax update order is identical to q3 (pair (0,1) then (2,3)), so
// results are bit-identical on the dot2 path.  Non-consecutive pairs and the
// tail fall back to the generic per-cell mapping.
#include "gfx906_qsa_attention_abi.h"
#include "gfx906_qsa_attention_q4.h"
#include "gfx906_qsa_attention_q3.h"
#include "gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdlib>

namespace {

__device__ inline float bpermute_f32_q4(int addr, float v) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(addr, __float_as_int(v)));
}

__device__ inline float exp2_hw_q4(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

template <int DPL>
__device__ __forceinline__ void load_k_half2_q4(const __half * __restrict__ base,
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

template <int DPL>
__device__ __forceinline__ void load_v_raw_q4(const __half * __restrict__ base,
                                              __half * out) {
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
}

__device__ inline float raw_to_f32_q4(__half h) { return __half2float(h); }

template <int DPL>
__device__ __forceinline__ float dot2_half2_q4(const __half2 * qh, const __half2 * kh) {
    static_assert((DPL % 8) == 0, "dot2 path requires DPL multiple of 8");
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int k = 0; k < (DPL >> 1); k += 2) {
        d0 = __builtin_amdgcn_fdot2(qh[k + 0], kh[k + 0], d0, 0);
        d1 = __builtin_amdgcn_fdot2(qh[k + 1], kh[k + 1], d1, 0);
    }
    return d0 + d1;
}

template <int DPL, bool POW2, int NW>
__global__ void __launch_bounds__(64 * NW) qsa_attn_prefill_q4_kernel(
    const float * __restrict__ q,
    const __half * __restrict__ k_pool,
    const __half * __restrict__ v_pool,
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
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int hsub = lane >> 4;
    const int slane = lane & 15;
    const int hpb = 4 * NW;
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
    __half2 qh2[DPL >> 1];
#pragma unroll
    for (int k = 0; k < DPL; k += 2)
        qh2[k >> 1] = __floats2half2_rn(qv[k], qv[k + 1]);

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

    auto map_at = [&](int t, int lp, int slot, size_t & out_base) -> bool {
        if (t == last_t + 1 && lp == last_lp) {
            base_cache += static_cast<size_t>(kv_dim);
            last_t = t;
            out_base = base_cache;
            return true;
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
        out_base = base_cache;
        return true;
    };
    auto page_slot = [&](int t, int & lp, int & slot) {
        if constexpr (POW2) {
            lp = t >> page_shift;
            slot = t & (page_tokens - 1);
        } else {
            lp = t / page_tokens;
            slot = t - lp * page_tokens;
        }
    };
    auto map_cell = [&](int t, size_t & out_base) -> bool {
        if (t < 0 || t > qpos) return false;
        int lp, slot;
        page_slot(t, lp, slot);
        return map_at(t, lp, slot, out_base);
    };

    auto process_one = [&](size_t off) {
        const __half * kp = k_pool + off;
        float d;
        {
            __half2 kh[DPL >> 1];
            load_k_half2_q4<DPL>(kp, kh);
            d = dot2_half2_q4<DPL>(qh2, kh);
        }
        __half vraw[DPL];
        load_v_raw_q4<DPL>(v_pool + off, vraw);
        d += bpermute_f32_q4(b8, d);
        d += bpermute_f32_q4(b4, d);
        d += bpermute_f32_q4(b2, d);
        d += bpermute_f32_q4(b1, d);
        const float sc = d * scale_l2;
        if (sc > m_run) {
            const float alpha = exp2_hw_q4(m_run - sc);
            m_run = sc;
            l_run = __fmaf_rn(l_run, alpha, 1.0f);
#pragma unroll
            for (int k = 0; k < DPL; ++k)
                acc[k] = __fmaf_rn(1.0f, raw_to_f32_q4(vraw[k]),
                                   __fmul_rn(acc[k], alpha));
        } else {
            const float p = exp2_hw_q4(sc - m_run);
            l_run += p;
#pragma unroll
            for (int k = 0; k < DPL; ++k)
                acc[k] = __fmaf_rn(p, raw_to_f32_q4(vraw[k]), acc[k]);
        }
    };

    auto process_pair = [&](size_t ba, size_t bb) {
        float da, db;
        {
            __half2 ka[DPL >> 1], kb[DPL >> 1];
            load_k_half2_q4<DPL>(k_pool + ba, ka);
            load_k_half2_q4<DPL>(k_pool + bb, kb);
            da = dot2_half2_q4<DPL>(qh2, ka);
            db = dot2_half2_q4<DPL>(qh2, kb);
        }
        __half vra[DPL], vrb[DPL];
        load_v_raw_q4<DPL>(v_pool + ba, vra);
        load_v_raw_q4<DPL>(v_pool + bb, vrb);
        da += bpermute_f32_q4(b8, da);
        db += bpermute_f32_q4(b8, db);
        da += bpermute_f32_q4(b4, da);
        db += bpermute_f32_q4(b4, db);
        da += bpermute_f32_q4(b2, da);
        db += bpermute_f32_q4(b2, db);
        da += bpermute_f32_q4(b1, da);
        db += bpermute_f32_q4(b1, db);
        const float sa = da * scale_l2;
        const float sb = db * scale_l2;
        // Branchless online-softmax pair update.  When the running max is
        // unchanged, alpha = exp2(0) = 1 exactly, so acc*1 is exact and this
        // performs the same f32 fma sequence as the former fast branch; it
        // also matches the max-changed path exactly.  Keeping one straight
        // path removes the divergent exec-masked branches (m_new differs
        // across the 4 heads in a wave) while preserving bitwise results.
        const float old_m = m_run;
        const float m_new = fmaxf(old_m, fmaxf(sa, sb));
        const float alpha = exp2_hw_q4(old_m - m_new);
        const float pa = exp2_hw_q4(sa - m_new);
        const float pb = exp2_hw_q4(sb - m_new);
        m_run = m_new;
        l_run = __fmaf_rn(l_run, alpha, pa + pb);
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const float scaled = __fmul_rn(acc[k], alpha);
            const float mid = __fmaf_rn(pa, raw_to_f32_q4(vra[k]), scaled);
            acc[k] = __fmaf_rn(pb, raw_to_f32_q4(vrb[k]), mid);
        }
    };

    int idx = 0;
    while (idx < nvis) {
        int ta = -1, tb = -1, tc = -1, td = -1;
        const bool has4 = (idx + 3 < nvis);
        if (has4) {
            if (dense) {
                ta = idx;
                tb = idx + 1;
                tc = idx + 2;
                td = idx + 3;
            } else {
                // Issue all four cell-index loads together so their latencies
                // overlap (and the compiler merges them into one dwordx4
                // load); readfirstlane only after the group is loaded.
                const int32_t r0 = cm[idx + 0];
                const int32_t r1 = cm[idx + 1];
                const int32_t r2 = cm[idx + 2];
                const int32_t r3 = cm[idx + 3];
                ta = __builtin_amdgcn_readfirstlane(r0);
                tb = __builtin_amdgcn_readfirstlane(r1);
                tc = __builtin_amdgcn_readfirstlane(r2);
                td = __builtin_amdgcn_readfirstlane(r3);
            }
        } else if (dense) {
            ta = idx;
        } else {
            ta = __builtin_amdgcn_readfirstlane(cm[idx]);
            if (idx + 1 < nvis) tb = __builtin_amdgcn_readfirstlane(cm[idx + 1]);
            if (idx + 2 < nvis) tc = __builtin_amdgcn_readfirstlane(cm[idx + 2]);
        }
        const bool fa = ta >= 0 && ta <= qpos;
        if (has4 && fa && tb == ta + 1 && tc == ta + 2 && td == ta + 3 &&
            td <= qpos) {
            int lp, slot;
            page_slot(ta, lp, slot);
            if (slot + 3 < page_tokens) {
                size_t b0 = 0;
                if (map_at(ta, lp, slot, b0)) {
                    // Run mapped: advance cache to the run end.
                    base_cache = b0 + static_cast<size_t>(3) * kv_dim;
                    last_t = td;
                    const size_t h0 = b0 + kvh_off;
                    const size_t dkv = static_cast<size_t>(kv_dim);
                    process_pair(h0, h0 + dkv);
                    process_pair(h0 + 2 * dkv, h0 + 3 * dkv);
                    idx += 4;
                    continue;
                }
            }
        }
        const bool fb = tb >= 0 && tb <= qpos;
        size_t ba_off = 0, bb_off = 0;
        bool va = false, vb = false;
        if (fa) va = map_cell(ta, ba_off);
        if (fb) vb = map_cell(tb, bb_off);
        if (va && vb) {
            process_pair(ba_off + kvh_off, bb_off + kvh_off);
        } else {
            if (va) process_one(ba_off + kvh_off);
            if (vb) process_one(bb_off + kvh_off);
        }
        idx += 2;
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


// LDS-staged K/V kernel: one block = 2 waves (8 heads) covering a full kv head
// for n_heads/n_kv_heads >= 8 (hpb=8).  Per batch of B cells the block loads
// K/V once into shared memory (1KB/cell global traffic, halved vs two separate
// 4-head blocks) and both warps consume it from LDS.  Cells are processed in
// the same four-cell-run / pair order as the default kernel, so results are
// bit-identical.
template <bool POW2, int B>
__global__ void __launch_bounds__(128) qsa_attn_prefill_q4_lds_kernel(
    const float * __restrict__ q,
    const __half * __restrict__ k_pool,
    const __half * __restrict__ v_pool,
    const int32_t * __restrict__ block_table,
    const int32_t * __restrict__ cells,
    const int32_t * __restrict__ cells_count,
    float * __restrict__ out,
    int32_t * __restrict__ err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale) {
    constexpr int DPL = 16;
    constexpr int HD = 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int hsub = lane >> 4;
    const int slane = lane & 15;
    const int nhb = n_heads / 8;
    const int bid = static_cast<int>(blockIdx.x);
    const int m = bid / nhb;
    const int hbase = (bid % nhb) * 8;
    const int h = hbase + wid * 4 + hsub;
    const int group = n_heads / n_kv_heads;
    const int kvh = hbase / group;
    const int qhs = has_gate ? 2 * hd : hd;
    const float * qh = q + (static_cast<size_t>(m) * n_heads + h) * qhs +
                       slane * DPL;
    float qv[DPL];
#pragma unroll
    for (int k = 0; k < DPL; k += 4) {
        const float4 f = *reinterpret_cast<const float4 *>(qh + k);
        qv[k + 0] = f.x; qv[k + 1] = f.y; qv[k + 2] = f.z; qv[k + 3] = f.w;
    }
    __half2 qh2[DPL >> 1];
#pragma unroll
    for (int k = 0; k < DPL; k += 2)
        qh2[k >> 1] = __floats2half2_rn(qv[k], qv[k + 1]);

    __shared__ __align__(16) __half sK[B * HD];
    __shared__ __align__(16) __half sV[B * HD];
    __shared__ size_t sBase[B];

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
    const size_t kvh_off = static_cast<size_t>(kvh) * hd + slane * DPL;
    const size_t kvh_base = static_cast<size_t>(kvh) * hd;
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
    auto map_at = [&](int t, int lp, int slot, size_t & out_base) -> bool {
        if (t == last_t + 1 && lp == last_lp) {
            base_cache += static_cast<size_t>(kv_dim);
            last_t = t;
            out_base = base_cache;
            return true;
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
        out_base = base_cache;
        return true;
    };
    auto page_slot = [&](int t, int & lp, int & slot) {
        if constexpr (POW2) {
            lp = t >> page_shift;
            slot = t & (page_tokens - 1);
        } else {
            lp = t / page_tokens;
            slot = t - lp * page_tokens;
        }
    };
    auto map_cell = [&](int t, size_t & out_base) -> bool {
        if (t < 0 || t > qpos) return false;
        int lp, slot;
        page_slot(t, lp, slot);
        return map_at(t, lp, slot, out_base);
    };

    auto process_one = [&](size_t off) {
        const __half * kp = k_pool + off;
        float d;
        {
            __half2 kh[DPL >> 1];
            load_k_half2_q4<DPL>(kp, kh);
            d = dot2_half2_q4<DPL>(qh2, kh);
        }
        __half vraw[DPL];
        load_v_raw_q4<DPL>(v_pool + off, vraw);
        d += bpermute_f32_q4(b8, d);
        d += bpermute_f32_q4(b4, d);
        d += bpermute_f32_q4(b2, d);
        d += bpermute_f32_q4(b1, d);
        const float sc = d * scale_l2;
        if (sc > m_run) {
            const float alpha = exp2_hw_q4(m_run - sc);
            m_run = sc;
            l_run = __fmaf_rn(l_run, alpha, 1.0f);
#pragma unroll
            for (int k = 0; k < DPL; ++k)
                acc[k] = __fmaf_rn(1.0f, raw_to_f32_q4(vraw[k]),
                                   __fmul_rn(acc[k], alpha));
        } else {
            const float p = exp2_hw_q4(sc - m_run);
            l_run += p;
#pragma unroll
            for (int k = 0; k < DPL; ++k)
                acc[k] = __fmaf_rn(p, raw_to_f32_q4(vraw[k]), acc[k]);
        }
    };

    auto process_pair = [&](size_t ba, size_t bb) {
        float da, db;
        {
            __half2 ka[DPL >> 1], kb[DPL >> 1];
            load_k_half2_q4<DPL>(k_pool + ba, ka);
            load_k_half2_q4<DPL>(k_pool + bb, kb);
            da = dot2_half2_q4<DPL>(qh2, ka);
            db = dot2_half2_q4<DPL>(qh2, kb);
        }
        __half vra[DPL], vrb[DPL];
        load_v_raw_q4<DPL>(v_pool + ba, vra);
        load_v_raw_q4<DPL>(v_pool + bb, vrb);
        da += bpermute_f32_q4(b8, da);
        db += bpermute_f32_q4(b8, db);
        da += bpermute_f32_q4(b4, da);
        db += bpermute_f32_q4(b4, db);
        da += bpermute_f32_q4(b2, da);
        db += bpermute_f32_q4(b2, db);
        da += bpermute_f32_q4(b1, da);
        db += bpermute_f32_q4(b1, db);
        const float sa = da * scale_l2;
        const float sb = db * scale_l2;
        const float old_m = m_run;
        const float m_new = fmaxf(old_m, fmaxf(sa, sb));
        const float alpha = exp2_hw_q4(old_m - m_new);
        const float pa = exp2_hw_q4(sa - m_new);
        const float pb = exp2_hw_q4(sb - m_new);
        m_run = m_new;
        l_run = __fmaf_rn(l_run, alpha, pa + pb);
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const float scaled = __fmul_rn(acc[k], alpha);
            const float mid = __fmaf_rn(pa, raw_to_f32_q4(vra[k]), scaled);
            acc[k] = __fmaf_rn(pb, raw_to_f32_q4(vrb[k]), mid);
        }
    };

    auto process_pair_lds = [&](int ca, int cb) {
        float da, db;
        {
            __half2 ka[DPL >> 1], kb[DPL >> 1];
            const __half * ska = sK + ca * HD + slane * DPL;
            const __half * skb = sK + cb * HD + slane * DPL;
            uint4 ua0, ua1, ub0, ub1;
            __builtin_memcpy(&ua0, ska, 16);
            __builtin_memcpy(&ua1, ska + 8, 16);
            __builtin_memcpy(&ub0, skb, 16);
            __builtin_memcpy(&ub1, skb + 8, 16);
            __builtin_memcpy(&ka[0], &ua0.x, 4);
            __builtin_memcpy(&ka[1], &ua0.y, 4);
            __builtin_memcpy(&ka[2], &ua0.z, 4);
            __builtin_memcpy(&ka[3], &ua0.w, 4);
            __builtin_memcpy(&ka[4], &ua1.x, 4);
            __builtin_memcpy(&ka[5], &ua1.y, 4);
            __builtin_memcpy(&ka[6], &ua1.z, 4);
            __builtin_memcpy(&ka[7], &ua1.w, 4);
            __builtin_memcpy(&kb[0], &ub0.x, 4);
            __builtin_memcpy(&kb[1], &ub0.y, 4);
            __builtin_memcpy(&kb[2], &ub0.z, 4);
            __builtin_memcpy(&kb[3], &ub0.w, 4);
            __builtin_memcpy(&kb[4], &ub1.x, 4);
            __builtin_memcpy(&kb[5], &ub1.y, 4);
            __builtin_memcpy(&kb[6], &ub1.z, 4);
            __builtin_memcpy(&kb[7], &ub1.w, 4);
            da = dot2_half2_q4<DPL>(qh2, ka);
            db = dot2_half2_q4<DPL>(qh2, kb);
        }
        __half vra[DPL], vrb[DPL];
        {
            const __half * sva = sV + ca * HD + slane * DPL;
            const __half * svb = sV + cb * HD + slane * DPL;
            uint4 ua0, ua1, ub0, ub1;
            __builtin_memcpy(&ua0, sva, 16);
            __builtin_memcpy(&ua1, sva + 8, 16);
            __builtin_memcpy(&ub0, svb, 16);
            __builtin_memcpy(&ub1, svb + 8, 16);
            __builtin_memcpy(vra, &ua0, 16);
            __builtin_memcpy(vra + 8, &ua1, 16);
            __builtin_memcpy(vrb, &ub0, 16);
            __builtin_memcpy(vrb + 8, &ub1, 16);
        }
        da += bpermute_f32_q4(b8, da);
        db += bpermute_f32_q4(b8, db);
        da += bpermute_f32_q4(b4, da);
        db += bpermute_f32_q4(b4, db);
        da += bpermute_f32_q4(b2, da);
        db += bpermute_f32_q4(b2, db);
        da += bpermute_f32_q4(b1, da);
        db += bpermute_f32_q4(b1, db);
        const float sa = da * scale_l2;
        const float sb = db * scale_l2;
        const float old_m = m_run;
        const float m_new = fmaxf(old_m, fmaxf(sa, sb));
        const float alpha = exp2_hw_q4(old_m - m_new);
        const float pa = exp2_hw_q4(sa - m_new);
        const float pb = exp2_hw_q4(sb - m_new);
        m_run = m_new;
        l_run = __fmaf_rn(l_run, alpha, pa + pb);
#pragma unroll
        for (int k = 0; k < DPL; ++k) {
            const float scaled = __fmul_rn(acc[k], alpha);
            const float mid = __fmaf_rn(pa, raw_to_f32_q4(vra[k]), scaled);
            acc[k] = __fmaf_rn(pb, raw_to_f32_q4(vrb[k]), mid);
        }
    };

    int idx = 0;
    while (idx < nvis) {
        if (idx + B <= nvis) {
            const int s_lp = last_lp, s_ph = last_phys, s_lt = last_t,
                      s_bad = bad;
            const size_t s_bc = base_cache;
            bool ok = true;
#pragma unroll
            for (int r = 0; r < B / 4; ++r) {
                int ta = -1, tb = -1, tc = -1, td = -1;
                if (dense) {
                    ta = idx + r * 4 + 0;
                    tb = idx + r * 4 + 1;
                    tc = idx + r * 4 + 2;
                    td = idx + r * 4 + 3;
                } else {
                    const int32_t * cp = cm + idx + r * 4;
                    const int32_t r0 = cp[0];
                    const int32_t r1 = cp[1];
                    const int32_t r2 = cp[2];
                    const int32_t r3 = cp[3];
                    ta = __builtin_amdgcn_readfirstlane(r0);
                    tb = __builtin_amdgcn_readfirstlane(r1);
                    tc = __builtin_amdgcn_readfirstlane(r2);
                    td = __builtin_amdgcn_readfirstlane(r3);
                }
                const bool fa = ta >= 0 && ta <= qpos;
                if (!(fa && tb == ta + 1 && tc == ta + 2 && td == ta + 3 &&
                      td <= qpos)) {
                    ok = false;
                    break;
                }
                int lp, slot;
                page_slot(ta, lp, slot);
                if (slot + 3 >= page_tokens) { ok = false; break; }
                size_t b0 = 0;
                if (!map_at(ta, lp, slot, b0)) { ok = false; break; }
                base_cache = b0 + static_cast<size_t>(3) * kv_dim;
                last_t = td;
                if (tid == 0) {
                    sBase[r * 4 + 0] = b0;
                    sBase[r * 4 + 1] = b0 + static_cast<size_t>(kv_dim);
                    sBase[r * 4 + 2] = b0 + 2 * static_cast<size_t>(kv_dim);
                    sBase[r * 4 + 3] = b0 + 3 * static_cast<size_t>(kv_dim);
                }
            }
            if (ok) {
                __syncthreads();
                constexpr int kVecPerCell = 64;  // 32 K + 32 V 16B chunks
                for (int j = tid; j < B * kVecPerCell; j += 128) {
                    const int c = j >> 6;
                    const int part = j & 63;
                    const size_t base = sBase[c];
                    if (part < 32) {
                        const uint4 u = *reinterpret_cast<const uint4 *>(
                            k_pool + base + kvh_base + part * 8);
                        *reinterpret_cast<uint4 *>(sK + c * HD + part * 8) = u;
                    } else {
                        const int p = part - 32;
                        const uint4 u = *reinterpret_cast<const uint4 *>(
                            v_pool + base + kvh_base + p * 8);
                        *reinterpret_cast<uint4 *>(sV + c * HD + p * 8) = u;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int r = 0; r < B; r += 2)
                    process_pair_lds(r, r + 1);
                __syncthreads();
                idx += B;
                continue;
            }
            last_lp = s_lp;
            last_phys = s_ph;
            last_t = s_lt;
            base_cache = s_bc;
            bad = s_bad;
        }
        int ta = -1, tb = -1, tc = -1, td = -1;
        const bool has4 = (idx + 3 < nvis);
        if (has4) {
            if (dense) {
                ta = idx;
                tb = idx + 1;
                tc = idx + 2;
                td = idx + 3;
            } else {
                const int32_t r0 = cm[idx + 0];
                const int32_t r1 = cm[idx + 1];
                const int32_t r2 = cm[idx + 2];
                const int32_t r3 = cm[idx + 3];
                ta = __builtin_amdgcn_readfirstlane(r0);
                tb = __builtin_amdgcn_readfirstlane(r1);
                tc = __builtin_amdgcn_readfirstlane(r2);
                td = __builtin_amdgcn_readfirstlane(r3);
            }
        } else if (dense) {
            ta = idx;
        } else {
            ta = __builtin_amdgcn_readfirstlane(cm[idx]);
            if (idx + 1 < nvis) tb = __builtin_amdgcn_readfirstlane(cm[idx + 1]);
            if (idx + 2 < nvis) tc = __builtin_amdgcn_readfirstlane(cm[idx + 2]);
        }
        const bool fa = ta >= 0 && ta <= qpos;
        if (has4 && fa && tb == ta + 1 && tc == ta + 2 && td == ta + 3 &&
            td <= qpos) {
            int lp, slot;
            page_slot(ta, lp, slot);
            if (slot + 3 < page_tokens) {
                size_t b0 = 0;
                if (map_at(ta, lp, slot, b0)) {
                    base_cache = b0 + static_cast<size_t>(3) * kv_dim;
                    last_t = td;
                    const size_t h0 = b0 + kvh_off;
                    const size_t dkv = static_cast<size_t>(kv_dim);
                    process_pair(h0, h0 + dkv);
                    process_pair(h0 + 2 * dkv, h0 + 3 * dkv);
                    idx += 4;
                    continue;
                }
            }
        }
        const bool fb = tb >= 0 && tb <= qpos;
        size_t ba_off = 0, bb_off = 0;
        bool va = false, vb = false;
        if (fa) va = map_cell(ta, ba_off);
        if (fb) vb = map_cell(tb, bb_off);
        if (va && vb) {
            process_pair(ba_off + kvh_off, bb_off + kvh_off);
        } else {
            if (va) process_one(ba_off + kvh_off);
            if (vb) process_one(bb_off + kvh_off);
        }
        idx += 2;
    }
    if (bad && lane == 0 && wid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;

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

template <bool POW2, int B>
int q4_lds_launch_impl(void * stream, const float * q, const __half * k_pool,
                       const __half * v_pool, const int32_t * block_table,
                       const int32_t * cells, const int32_t * cells_count,
                       float * out, int32_t * err_code, int M, int pos0,
                       int n_heads, int n_kv_heads, int hd, int page_tokens,
                       int page_shift, int n_phys_pages, int n_logical_pages,
                       int page_stride_elems, int cells_stride, int dense,
                       int has_gate, float scale) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid = M * (n_heads / 8);
    qsa_attn_prefill_q4_lds_kernel<POW2, B><<<grid, 128, 0, s>>>(
        q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
        M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense,
        has_gate, scale);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK
                             : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}
template <int DPL, bool POW2, int NW>
int q4_launch_dpl(void * stream, const float * q, const __half * k_pool,
                  const __half * v_pool, const int32_t * block_table,
                  const int32_t * cells, const int32_t * cells_count,
                  float * out, int32_t * err_code, int M, int pos0,
                  int n_heads, int n_kv_heads, int hd, int page_tokens,
                  int page_shift, int n_phys_pages, int n_logical_pages,
                  int page_stride_elems, int cells_stride, int dense,
                  int has_gate, float scale) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid = M * (n_heads / (4 * NW));
    qsa_attn_prefill_q4_kernel<DPL, POW2, NW><<<grid, 64 * NW, 0, s>>>(
        q, k_pool, v_pool, block_table, cells, cells_count, out, err_code,
        M, pos0, n_heads, n_kv_heads, hd, page_tokens, page_shift,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense,
        has_gate, scale);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK
                             : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}

template <bool POW2>
int q4_dispatch_dpl(void * stream, const float * q, const __half * k_pool,
                    const __half * v_pool, const int32_t * block_table,
                    const int32_t * cells, const int32_t * cells_count,
                    float * out, int32_t * err_code, int M, int pos0,
                    int n_heads, int n_kv_heads, int hd, int page_tokens,
                    int page_shift, int n_phys_pages, int n_logical_pages,
                    int page_stride_elems, int cells_stride, int dense,
                    int has_gate, float scale) {
    const char * hgenv = std::getenv("SI_QSA_ATTN_HG");
    int hg = (hgenv && hgenv[0]) ? std::atoi(hgenv) : 0;
    const int group = n_heads / n_kv_heads;
    const bool hg1_ok = (n_heads % 8) == 0 && (group % 8) == 0;
    const bool hg2_ok = (n_heads % 16) == 0;
    if (hg == 1 && !hg1_ok) hg = 0;
    if (hg == 2 && !hg2_ok) hg = 0;
    if (hd == 128) {
        if (hg == 2)
            return q4_launch_dpl<8, POW2, 4>(stream, q, k_pool, v_pool,
                block_table, cells, cells_count, out, err_code, M, pos0,
                n_heads, n_kv_heads, hd, page_tokens, page_shift,
                n_phys_pages, n_logical_pages, page_stride_elems,
                cells_stride, dense, has_gate, scale);
        if (hg == 1)
            return q4_launch_dpl<8, POW2, 2>(stream, q, k_pool, v_pool,
                block_table, cells, cells_count, out, err_code, M, pos0,
                n_heads, n_kv_heads, hd, page_tokens, page_shift,
                n_phys_pages, n_logical_pages, page_stride_elems,
                cells_stride, dense, has_gate, scale);
        return q4_launch_dpl<8, POW2, 1>(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale);
    }
    if (hd != 256)
        return si_gfx906_qsa_attn_q3_launch(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale, 1, 1);
    if (hg == 2)
        return q4_launch_dpl<16, POW2, 4>(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale);
    if (hg == 1)
        return q4_launch_dpl<16, POW2, 2>(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale);
    if ((n_heads % 8) == 0 && (group % 8) == 0 && page_shift >= 0)
        return q4_lds_launch_impl<POW2, 8>(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale);
    return q4_launch_dpl<16, POW2, 1>(stream, q, k_pool, v_pool, block_table,
        cells, cells_count, out, err_code, M, pos0, n_heads, n_kv_heads, hd,
        page_tokens, page_shift, n_phys_pages, n_logical_pages,
        page_stride_elems, cells_stride, dense, has_gate, scale);
}

}  // namespace

int si_gfx906_qsa_attn_q4_launch(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale, int is_half) {
    if (!is_half || page_shift < 0)
        return si_gfx906_qsa_attn_q3_launch(stream, q, k_pool, v_pool,
            block_table, cells, cells_count, out, err_code, M, pos0, n_heads,
            n_kv_heads, hd, page_tokens, page_shift, n_phys_pages,
            n_logical_pages, page_stride_elems, cells_stride, dense, has_gate,
            scale, is_half, is_half);
    return q4_dispatch_dpl<true>(stream, q, static_cast<const __half *>(k_pool),
        static_cast<const __half *>(v_pool), block_table, cells, cells_count,
        out, err_code, M, pos0, n_heads, n_kv_heads, hd, page_tokens,
        page_shift, n_phys_pages, n_logical_pages, page_stride_elems,
        cells_stride, dense, has_gate, scale);
}
