// Shallow Infra gfx906 — V4q int8 sdot4 expert-segment grouped MoE kernels.
//
// Default path for sorted expert segments (SI_MOE_V4Q=0 falls back to V4s/V3).
// Activations are
// quantized per token per 16-element block to a three-stage int8 decomposition
// (base 128): x ~= scale * (16384*q_hi + 128*q_mid + q_lo), with
// scale = maxabs/(127*16384), q_hi in [-127,127], q_mid/q_lo in [-64,64];
// the block sum stores 16384*sum_hi + 128*sum_mid + sum_lo.  Expert weights
// Q4_K/Q5_K/Q6_K are unpacked once per 16-element sub-block into packed int8
// words and dotted against all three int8 stages with gfx906 v_dot4_i32_i8
// (__builtin_amdgcn_sdot4, 4 MAC/instr), combining
// intdot = 16384*dot_hi + 128*dot_mid + dot_lo.  Per 16-element block the
// combined integer dot is scaled back to float with the same factorized
// algebra as V4s:
//   Q4_K/Q5_K: (d*sg)*scale*intdot(q,qx) - (dmin*mg)*scale*sum_qx
//   Q6_K:      d*sc*scale*intdot(q-32,qx)
// The quantized-activation scratch is supplied by the engine (see
// SiGfxMoeGroupedArgs q_x/q_h fields); runtime shapes only.

#pragma once

#include "moe/gfx906_moe_grouped_abi.h"
#include "moe/gfx906_moe_grouped_helpers.h"
#include "moe/gfx906_moe_grouped_v4.h"
#include "moe/gfx906_moe_grouped_v4q_dispatch.h"

#include <cstdlib>
#include <cstring>

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace siw1_v4q {
using namespace siw1;
using siw1_v4::v4_scale_min_words;
using siw1_v4::v4_read_scales12;

// ---------------------------------------------------------------------------
// Activation quantization: one thread per 16-element block, linear layout
// [rows][cols] int8 + scale[rows][cols/16] + sum[rows][cols/16].
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t v4q_pack4(int q0, int q1, int q2, int q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

template <int Stages = 3>
__global__ void __launch_bounds__(kThreads) v4q_quant16_kernel(
    const float * __restrict__ src, int8_t * __restrict__ qout,
    int8_t * __restrict__ qout_lo, float * __restrict__ scale,
    int32_t * __restrict__ bsum, int rows, int cols) {
    const int nblk = cols >> 4;
    const int total = rows * nblk;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int r = idx / nblk;
        const int b = idx - r * nblk;
        const float * p = src + static_cast<size_t>(r) * cols + (b << 4);
        float v[16];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = p[i];
            const float a = fabsf(v[i]);
            if (a > amax) amax = a;
        }
        // Base-128 decomposition; Stages 3 uses q_lo second half, 2 stops at q_mid.
        const float sc = amax > 0.f ? (amax / (Stages == 3 ? (127.f * 16384.f) : (127.f * 128.f))) : 0.f;
        const float inv = amax > 0.f ? (127.f / amax) : 0.f;
        int qhi[16], qmid[16], qlo[16];
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float t = v[i] * inv;
            int qh = __float2int_rn(t);
            qh = qh > 127 ? 127 : (qh < -127 ? -127 : qh);
            const float r1 = (t - static_cast<float>(qh)) * 128.f;
            int qm = __float2int_rn(r1);
            qm = qm > 127 ? 127 : (qm < -127 ? -127 : qm);
            qhi[i] = qh;
            qmid[i] = qm;
            if constexpr (Stages == 3) {
                int ql = __float2int_rn((r1 - static_cast<float>(qm)) * 128.f);
                ql = ql > 127 ? 127 : (ql < -127 ? -127 : ql);
                qlo[i] = ql;
                sum += qh * 16384 + qm * 128 + ql;
            } else {
                sum += qh * 128 + qm;
            }
        }
        uint4 packed_h, packed_m, packed_l;
        packed_h.x = v4q_pack4(qhi[0], qhi[1], qhi[2], qhi[3]);
        packed_h.y = v4q_pack4(qhi[4], qhi[5], qhi[6], qhi[7]);
        packed_h.z = v4q_pack4(qhi[8], qhi[9], qhi[10], qhi[11]);
        packed_h.w = v4q_pack4(qhi[12], qhi[13], qhi[14], qhi[15]);
        packed_m.x = v4q_pack4(qmid[0], qmid[1], qmid[2], qmid[3]);
        packed_m.y = v4q_pack4(qmid[4], qmid[5], qmid[6], qmid[7]);
        packed_m.z = v4q_pack4(qmid[8], qmid[9], qmid[10], qmid[11]);
        packed_m.w = v4q_pack4(qmid[12], qmid[13], qmid[14], qmid[15]);
        const size_t off = static_cast<size_t>(r) * cols + (b << 4);
        *reinterpret_cast<uint4 *>(qout + off) = packed_h;
        *reinterpret_cast<uint4 *>(qout_lo + off) = packed_m;
        if constexpr (Stages == 3) {
            packed_l.x = v4q_pack4(qlo[0], qlo[1], qlo[2], qlo[3]);
            packed_l.y = v4q_pack4(qlo[4], qlo[5], qlo[6], qlo[7]);
            packed_l.z = v4q_pack4(qlo[8], qlo[9], qlo[10], qlo[11]);
            packed_l.w = v4q_pack4(qlo[12], qlo[13], qlo[14], qlo[15]);
            *reinterpret_cast<uint4 *>(qout_lo + static_cast<size_t>(rows) * cols + off) = packed_l;
        }
        scale[idx] = sc;
        bsum[idx] = sum;
    }
}

// ---------------------------------------------------------------------------
// LDS block swizzles (16-byte blocks) + sdot4 helpers.
// ---------------------------------------------------------------------------
// GU 512-byte slice: logical block b = [b4 b3 b2 b1 b0] (b4 = 256B half,
// b3b2 = chunk, b1b0 = sub) -> physical bank groups spread across 16 lanes.
__device__ __forceinline__ int v4q_gu_q_phys(int b) {
    return ((b & 16) | (((b >> 1) & 1) << 3) | (((b >> 3) & 1) << 2) |
            (((b >> 2) & 1) << 1) | (b & 1));
}
__device__ __forceinline__ int v4q_gu_meta_phys(int b) {
    return (((b >> 1) & 1) << 4) | (((b >> 4) & 1) << 3) |
           (((b >> 3) & 1) << 2) | (((b >> 2) & 1) << 1) | (b & 1);
}
// Down 256-byte slice: Kind 2 (Q5_K) -> blocks [b1 b3 b2 b0];
// Kind 3 (Q6_K) -> blocks [b2 b3 b1 b0].  In both, lane lir's low block maps
// to phys == lir and its high block to phys == 8 + lir.
template <int KindDown>
__device__ __forceinline__ int v4q_dn_phys(int b) {
    if constexpr (KindDown == 2) {
        return (((b >> 1) & 1) << 3) | (((b >> 3) & 1) << 2) |
               (((b >> 2) & 1) << 1) | (b & 1);
    } else {
        return (((b >> 2) & 1) << 3) | (((b >> 3) & 1) << 2) |
               (((b >> 1) & 1) << 1) | (b & 1);
    }
}

__device__ __forceinline__ int v4q_sdot(uint32_t w, uint32_t q, int acc) {
    return __builtin_amdgcn_sdot4(static_cast<int>(w), static_cast<int>(q), acc, false);
}
__device__ __forceinline__ int v4q_dot4(const uint32_t (&w)[4], uint4 q) {
    int r = v4q_sdot(w[0], q.x, 0);
    r = v4q_sdot(w[1], q.y, r);
    r = v4q_sdot(w[2], q.z, r);
    r = v4q_sdot(w[3], q.w, r);
    return r;
}
// Three-stage int8 activation dot: 16384*dot(w,q_hi) + 128*dot(w,q_mid) + dot(w,q_lo).
__device__ __forceinline__ int v4q_dot4_3s(
    const uint32_t (&w)[4], uint4 qh, uint4 qm, uint4 ql) {
    const int rh = v4q_dot4(w, qh);
    const int rm = v4q_dot4(w, qm);
    const int rl = v4q_dot4(w, ql);
    return rh * 16384 + rm * 128 + rl;
}
__device__ __forceinline__ int v4q_dot4_2s(
    const uint32_t (&w)[4], uint4 qh, uint4 qm) {
    const int rh = v4q_dot4(w, qh);
    const int rm = v4q_dot4(w, qm);
    return rh * 128 + rm;
}

// Q4_K / Q5_K (KindDown/KindGu 1/2): unpack 4 qs bytes (+ Q5 high bits) to
// packed positive int8 weights for the low and high 16-element halves.
template <int Kind>
__device__ __forceinline__ void v4q_unpack_pair(
    uint32_t qw, uint32_t hw, int chunk, uint32_t &lo, uint32_t &hi) {
    if constexpr (Kind == 1) {
        lo = qw & 0x0F0F0F0Fu;
        hi = (qw >> 4) & 0x0F0F0F0Fu;
    } else {
        const int s = chunk * 2;
        lo = (qw & 0x0F0F0F0Fu) | (((hw >> s) & 0x01010101u) << 4);
        hi = ((qw >> 4) & 0x0F0F0F0Fu) | (((hw >> (s + 1)) & 0x01010101u) << 4);
    }
    (void)hw;
}

// Q6_K unsigned 0..63 byte -> signed int8 (q - 32) in [-32, 31].
__device__ __forceinline__ uint32_t v4q_s8_q6(uint32_t v) {
    return (v & 0x1F1F1F1Fu) | (((~v) & 0x20202020u) * 7u);
}

// ---------------------------------------------------------------------------
// LDS staging: quantized bytes + {scale, float(sum_qx)} metadata per token.
// ---------------------------------------------------------------------------
template <int T, int Stages = 3>
__device__ __forceinline__ void v4q_stage_gu(
    const int8_t * __restrict__ qx, const int8_t * __restrict__ qx_lo,
    const int8_t * __restrict__ qx_lo2,
    const float * __restrict__ qscale, const int32_t * __restrict__ qsum,
    const int * sh_tok, int tn, int hidden, int slice_off,
    uint8_t * sh_hi, uint8_t * sh_lo, uint8_t * sh_lo2, float2 * sh_meta) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int nblk = hidden >> 4;
    const int sblk = slice_off >> 4;
    for (int idx = tid; idx < tn * 32; idx += nthreads) {
        const int t = idx >> 5;
        const int b = idx & 31;
        const int tok = sh_tok[t];
        const size_t off = static_cast<size_t>(tok) * hidden + slice_off + (b << 4);
        const uint4 vh = *reinterpret_cast<const uint4 *>(qx + off);
        const uint4 vm = *reinterpret_cast<const uint4 *>(qx_lo + off);
        const int ph = v4q_gu_q_phys(b);
        reinterpret_cast<uint4 *>(sh_hi)[t * 32 + ph] = vh;
        reinterpret_cast<uint4 *>(sh_lo)[t * 32 + ph] = vm;
        if constexpr (Stages == 3) {
            const uint4 vl = *reinterpret_cast<const uint4 *>(qx_lo2 + off);
            reinterpret_cast<uint4 *>(sh_lo2)[t * 32 + ph] = vl;
        }
        const size_t mi = static_cast<size_t>(tok) * nblk + sblk + b;
        reinterpret_cast<float2 *>(sh_meta)[t * 32 + v4q_gu_meta_phys(b)] =
            make_float2(qscale[mi], static_cast<float>(qsum[mi]));
    }
    (void)T;
}

template <int KindDown, int T, int Stages = 3>
__device__ __forceinline__ void v4q_stage_down(
    const int8_t * __restrict__ qh, const int8_t * __restrict__ qh_lo,
    const int8_t * __restrict__ qh_lo2,
    const float * __restrict__ qscale, const int32_t * __restrict__ qsum,
    int base_pos, int tn, int ff, int blk_off,
    uint8_t * sh_hi, uint8_t * sh_lo, uint8_t * sh_lo2, float2 * sh_meta) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int nblk = ff >> 4;
    const int sblk = blk_off >> 4;
    for (int idx = tid; idx < tn * 16; idx += nthreads) {
        const int t = idx >> 4;
        const int b = idx & 15;
        const int pos = base_pos + t;  // q_h is indexed by sorted assignment pos
        const size_t off = static_cast<size_t>(pos) * ff + blk_off + (b << 4);
        const uint4 vh = *reinterpret_cast<const uint4 *>(qh + off);
        const uint4 vm = *reinterpret_cast<const uint4 *>(qh_lo + off);
        const int ph = v4q_dn_phys<KindDown>(b);
        reinterpret_cast<uint4 *>(sh_hi)[t * 16 + ph] = vh;
        reinterpret_cast<uint4 *>(sh_lo)[t * 16 + ph] = vm;
        if constexpr (Stages == 3) {
            const uint4 vl = *reinterpret_cast<const uint4 *>(qh_lo2 + off);
            reinterpret_cast<uint4 *>(sh_lo2)[t * 16 + ph] = vl;
        }
        const size_t mi = static_cast<size_t>(pos) * nblk + sblk + b;
        reinterpret_cast<float2 *>(sh_meta)[t * 16 + ph] =
            make_float2(qscale[mi], static_cast<float>(qsum[mi]));
    }
    (void)T;
}

// ---------------------------------------------------------------------------
// Gate/up kernel: 16 lanes/row, 4 rows/warp, 16 rows/block; T-token tiles.
// ---------------------------------------------------------------------------
template <int KindGu, int T, int MB, int Stages = 3>
__global__ void __launch_bounds__(kThreads, MB) moe_gu_grouped_v4q_kernel(
    const uint8_t * __restrict__ gate_slots,
    const uint8_t * __restrict__ up_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ assign_counts,
    const int32_t * __restrict__ assign_ends,
    const int32_t * __restrict__ active_experts,
    const int32_t * __restrict__ active_count,
    const int8_t * __restrict__ q_x,
    const int8_t * __restrict__ q_x_lo,
    const int8_t * __restrict__ q_x_lo2,
    const float * __restrict__ q_x_scale,
    const int32_t * __restrict__ q_x_sum,
    float * __restrict__ scratch,
    const int32_t * __restrict__ assign_token,
    int n_slots, int n_experts, int hidden, int ff,
    size_t stride_gu, size_t rb_gu) {
    const int expert = moe_v4q_active_expert(
        active_experts, active_count, n_experts, static_cast<int>(blockIdx.y));
    if (expert < 0) return;
    const int count = assign_counts[expert];
    if (count <= 0) return;
    const int end = assign_ends[expert];
    const int start = end - count;
    if (start < 0) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int lir = lane & 15;
    const int row = static_cast<int>(blockIdx.x) * 16 + warp_id * 4 + (lane >> 4);
    const int rc = row < ff ? row : ff - 1;
    const uint8_t * grow = gate_slots + static_cast<size_t>(slot) * stride_gu +
                           static_cast<size_t>(rc) * rb_gu;
    const uint8_t * urow = up_slots + static_cast<size_t>(slot) * stride_gu +
                           static_cast<size_t>(rc) * rb_gu;

    extern __shared__ __align__(16) uint8_t sh_mem[];
    uint8_t * sh_hi = sh_mem;
    uint8_t * sh_lo = sh_mem + T * 512;
    uint8_t * sh_lo2 = sh_mem + T * 1024;
    float2 * sh_meta = reinterpret_cast<float2 *>(sh_mem + T * (Stages == 3 ? 1536 : 1024));
    int * sh_tok = reinterpret_cast<int *>(sh_meta + T * 32);

    const int nb = hidden >> 8;
    const int niter = nb >> 1;
    const int b_group = lir >> 3;
    const int within = lir & 7;
    const int chunk = within >> 1;
    const int half = within & 1;
    const int qs_off = chunk * 32 + half * 16;
    // Swizzled physical LDS block indices for this lane (low/high halves).
    const int q_lo_blk = b_group * 16 + within;
    const int q_hi_blk = q_lo_blk + 8;
    const int m_lo_blk = lir;       // meta_gu_phys for low block
    const int m_hi_blk = lir + 16;  // meta_gu_phys for high block

    for (int base = start; base < end; base += T) {
        const int tn = (end - base) < T ? (end - base) : T;
        const bool full = (tn == T);
        if (threadIdx.x < tn) sh_tok[threadIdx.x] = assign_token[base + threadIdx.x];
        __syncthreads();

        float ga[T], ua[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { ga[t] = 0.f; ua[t] = 0.f; }

        for (int it = 0; it < niter; ++it) {
            const int b = (it << 1) + b_group;
            uint16_t hd_g, hm_g, hd_u, hm_u;
            uint32_t swg[3], swu[3];
            uint4 qvg, qvu, qhg, qhu;
            if constexpr (KindGu == 1) {
                const BlockQ4K & bg = reinterpret_cast<const BlockQ4K *>(grow)[b];
                const BlockQ4K & bu = reinterpret_cast<const BlockQ4K *>(urow)[b];
                __builtin_memcpy(&hd_g, &bg.d, 2); __builtin_memcpy(&hm_g, &bg.dmin, 2);
                __builtin_memcpy(&hd_u, &bu.d, 2); __builtin_memcpy(&hm_u, &bu.dmin, 2);
                v4_read_scales12(bg.scales, swg);
                v4_read_scales12(bu.scales, swu);
                __builtin_memcpy(&qvg, bg.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qvu, bu.qs + qs_off, sizeof(uint4));
            } else {
                const BlockQ5K & bg = reinterpret_cast<const BlockQ5K *>(grow)[b];
                const BlockQ5K & bu = reinterpret_cast<const BlockQ5K *>(urow)[b];
                __builtin_memcpy(&hd_g, &bg.d, 2); __builtin_memcpy(&hm_g, &bg.dmin, 2);
                __builtin_memcpy(&hd_u, &bu.d, 2); __builtin_memcpy(&hm_u, &bu.dmin, 2);
                v4_read_scales12(bg.scales, swg);
                v4_read_scales12(bu.scales, swu);
                __builtin_memcpy(&qvg, bg.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qvu, bu.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qhg, bg.qh + half * 16, sizeof(uint4));
                __builtin_memcpy(&qhu, bu.qh + half * 16, sizeof(uint4));
            }
            v4q_stage_gu<T, Stages>(q_x, q_x_lo, q_x_lo2, q_x_scale, q_x_sum, sh_tok, tn,
                            hidden, it * 512, sh_hi, sh_lo, sh_lo2, sh_meta);
            __syncthreads();

            const float dg = fp16_to_f32(hd_g), dgmin = fp16_to_f32(hm_g);
            const float du = fp16_to_f32(hd_u), dumin = fp16_to_f32(hm_u);
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            v4_scale_min_words(swg, chunk * 2 + 0, sg0, mg0);
            v4_scale_min_words(swg, chunk * 2 + 1, sg1, mg1);
            v4_scale_min_words(swu, chunk * 2 + 0, su0, mu0);
            v4_scale_min_words(swu, chunk * 2 + 1, su1, mu1);
            const float gs0 = dg * sg0, gm0 = -(dgmin * mg0);
            const float gs1 = dg * sg1, gm1 = -(dgmin * mg1);
            const float us0 = du * su0, um0 = -(dumin * mu0);
            const float us1 = du * su1, um1 = -(dumin * mu1);

            const uint4 * sh_hi_l = reinterpret_cast<const uint4 *>(sh_hi) + q_lo_blk;
            const uint4 * sh_lo_l = reinterpret_cast<const uint4 *>(sh_lo) + q_lo_blk;
            const uint4 * sh_hi_h = reinterpret_cast<const uint4 *>(sh_hi) + q_hi_blk;
            const uint4 * sh_lo_h = reinterpret_cast<const uint4 *>(sh_lo) + q_hi_blk;
            const uint4 * sh_lo2_l = reinterpret_cast<const uint4 *>(sh_lo2) + q_lo_blk;
            const uint4 * sh_lo2_h = reinterpret_cast<const uint4 *>(sh_lo2) + q_hi_blk;
            const float2 * sh_meta_l = sh_meta + m_lo_blk;
            const uint32_t gqw[4] = {qvg.x, qvg.y, qvg.z, qvg.w};
            const uint32_t uqw[4] = {qvu.x, qvu.y, qvu.z, qvu.w};
            uint32_t ghw[4], uhw[4];
            if constexpr (KindGu == 2) {
                ghw[0] = qhg.x; ghw[1] = qhg.y; ghw[2] = qhg.z; ghw[3] = qhg.w;
                uhw[0] = qhu.x; uhw[1] = qhu.y; uhw[2] = qhu.z; uhw[3] = qhu.w;
            } else {
                ghw[0] = ghw[1] = ghw[2] = ghw[3] = 0;
                uhw[0] = uhw[1] = uhw[2] = uhw[3] = 0;
            }
            uint32_t g_lo[4], g_hi[4], u_lo[4], u_hi[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v4q_unpack_pair<KindGu>(gqw[k], ghw[k], chunk, g_lo[k], g_hi[k]);
                v4q_unpack_pair<KindGu>(uqw[k], uhw[k], chunk, u_lo[k], u_hi[k]);
            }

#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (full || t < tn) {
                    const uint4 ql = sh_hi_l[t * 32];
                    const uint4 ql2 = sh_lo_l[t * 32];
                    const uint4 qhx = sh_hi_h[t * 32];
                    const uint4 qhx2 = sh_lo_h[t * 32];
                    const float2 ml = sh_meta_l[t * 32];
                    const float2 mh = sh_meta_l[t * 32 + 16];
                    int gdl, gdh, udl, udh;
                    if constexpr (Stages == 3) {
                        const uint4 ql3 = sh_lo2_l[t * 32];
                        const uint4 qhx3 = sh_lo2_h[t * 32];
                        gdl = v4q_dot4_3s(g_lo, ql, ql2, ql3);
                        gdh = v4q_dot4_3s(g_hi, qhx, qhx2, qhx3);
                        udl = v4q_dot4_3s(u_lo, ql, ql2, ql3);
                        udh = v4q_dot4_3s(u_hi, qhx, qhx2, qhx3);
                    } else {
                        gdl = v4q_dot4_2s(g_lo, ql, ql2);
                        gdh = v4q_dot4_2s(g_hi, qhx, qhx2);
                        udl = v4q_dot4_2s(u_lo, ql, ql2);
                        udh = v4q_dot4_2s(u_hi, qhx, qhx2);
                    }
                    const float sx_l = ml.x, sx_h = mh.x;
                    ga[t] = fmaf(gs0 * sx_l, static_cast<float>(gdl), ga[t]);
                    ga[t] = fmaf(gm0 * sx_l, ml.y, ga[t]);
                    ga[t] = fmaf(gs1 * sx_h, static_cast<float>(gdh), ga[t]);
                    ga[t] = fmaf(gm1 * sx_h, mh.y, ga[t]);
                    ua[t] = fmaf(us0 * sx_l, static_cast<float>(udl), ua[t]);
                    ua[t] = fmaf(um0 * sx_l, ml.y, ua[t]);
                    ua[t] = fmaf(us1 * sx_h, static_cast<float>(udh), ua[t]);
                    ua[t] = fmaf(um1 * sx_h, mh.y, ua[t]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float sg[T], su[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sg[t] = __shfl_xor(ga[t], off, 16);
                su[t] = __shfl_xor(ua[t], off, 16);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                ga[t] += sg[t];
                ua[t] += su[t];
            }
        }
        float gr_sel = 0.f, ur_sel = 0.f;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float g0 = __shfl(ga[t], 0, 16);
            const float u0 = __shfl(ua[t], 0, 16);
            if (lir == t) { gr_sel = g0; ur_sel = u0; }
        }
        if (lir < tn && row < ff) {
            float * hbuf = scratch + static_cast<size_t>(base + lir) * ff;
            hbuf[row] = (gr_sel / (1.0f + expf(-gr_sel))) * ur_sel;
        }
    }
}

// ---------------------------------------------------------------------------
// Down kernel: 8 lanes/row, 8 rows/warp, 32 rows/block; T-token tiles.
// ---------------------------------------------------------------------------
template <int KindDown, int T, int MB, int Stages = 3>
__global__ void __launch_bounds__(kThreads, MB) moe_down_grouped_v4q_kernel(
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ assign_counts,
    const int32_t * __restrict__ assign_ends,
    const int32_t * __restrict__ active_experts,
    const int32_t * __restrict__ active_count,
    const float * __restrict__ token_weights,
    const int8_t * __restrict__ q_h,
    const int8_t * __restrict__ q_h_lo,
    const int8_t * __restrict__ q_h_lo2,
    const float * __restrict__ q_h_scale,
    const int32_t * __restrict__ q_h_sum,
    float * __restrict__ out,
    float * __restrict__ assign_out,
    const int32_t * __restrict__ assign_token,
    int n_slots, int n_experts, int hidden, int ff,
    size_t stride_d, size_t rb_d) {
    const int expert = moe_v4q_active_expert(
        active_experts, active_count, n_experts, static_cast<int>(blockIdx.y));
    if (expert < 0) return;
    const int count = assign_counts[expert];
    if (count <= 0) return;
    const int end = assign_ends[expert];
    const int start = end - count;
    if (start < 0) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int lir = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * 32 + warp_id * 8 + (lane >> 3);
    const int rc = row < hidden ? row : hidden - 1;
    const uint8_t * drow = down_slots + static_cast<size_t>(slot) * stride_d +
                           static_cast<size_t>(rc) * rb_d;

    extern __shared__ __align__(16) uint8_t sh_mem[];
    uint8_t * sh_hi = sh_mem;
    uint8_t * sh_lo = sh_mem + T * 256;
    uint8_t * sh_lo2 = sh_mem + T * 512;
    float2 * sh_meta = reinterpret_cast<float2 *>(sh_mem + T * (Stages == 3 ? 768 : 512));

    const int nb = ff >> 8;
    const int chunk = lir >> 1;
    const int half = lir & 1;
    const int qs_off = chunk * 32 + half * 16;
    int half6 = 0, c6 = 0, ql_off = 0, qh_off = 0, shA = 0, shB = 0, sc_a = 0, sc_b = 0;
    if constexpr (KindDown == 3) {
        half6 = lir >> 2;
        c6 = lir & 3;
        ql_off = half6 * 64 + c6 * 16;
        qh_off = half6 * 32 + (c6 & 1) * 16;
        shA = (c6 >> 1) * 2;
        shB = shA + 4;
        sc_a = half6 * 8 + c6;
        sc_b = sc_a + 4;
    }
    (void)half6; (void)c6;

    for (int base = start; base < end; base += T) {
        const int tn = (end - base) < T ? (end - base) : T;
        const bool full = (tn == T);

        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;

        for (int b = 0; b < nb; ++b) {
            uint16_t hd = 0, hm = 0;
            uint32_t sw[3];
            uint4 qv, hv;
            int sca_i = 0, scb_i = 0;
            if constexpr (KindDown == 2) {
                const BlockQ5K & blk = reinterpret_cast<const BlockQ5K *>(drow)[b];
                __builtin_memcpy(&hd, &blk.d, 2);
                __builtin_memcpy(&hm, &blk.dmin, 2);
                v4_read_scales12(blk.scales, sw);
                __builtin_memcpy(&qv, blk.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&hv, blk.qh + half * 16, sizeof(uint4));
            } else {
                const BlockQ6K & blk = reinterpret_cast<const BlockQ6K *>(drow)[b];
                __builtin_memcpy(&hd, &blk.d, 2);
                __builtin_memcpy(&qv, blk.ql + ql_off, sizeof(uint4));
                __builtin_memcpy(&hv, blk.qh + qh_off, sizeof(uint4));
                sca_i = static_cast<int>(blk.scales[sc_a]);
                scb_i = static_cast<int>(blk.scales[sc_b]);
            }
            v4q_stage_down<KindDown, T, Stages>(q_h, q_h_lo, q_h_lo2, q_h_scale, q_h_sum,
                                        base, tn, ff, b << 8, sh_hi, sh_lo, sh_lo2, sh_meta);
            __syncthreads();

            if constexpr (KindDown == 2) {
                const float d = fp16_to_f32(hd);
                const float dmin = fp16_to_f32(hm);
                float s0, m0, s1, m1;
                v4_scale_min_words(sw, chunk * 2 + 0, s0, m0);
                v4_scale_min_words(sw, chunk * 2 + 1, s1, m1);
                const float ds0 = d * s0, nm0 = -(dmin * m0);
                const float ds1 = d * s1, nm1 = -(dmin * m1);
                const uint4 * sh_hi_l = reinterpret_cast<const uint4 *>(sh_hi) + lir;
                const uint4 * sh_lo_l = reinterpret_cast<const uint4 *>(sh_lo) + lir;
                const uint4 * sh_lo2_l = reinterpret_cast<const uint4 *>(sh_lo2) + lir;
                const float2 * sh_meta_l = sh_meta + lir;
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
                uint32_t w_lo[4], w_hi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    v4q_unpack_pair<2>(qw[k], hw[k], chunk, w_lo[k], w_hi[k]);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (full || t < tn) {
                        const uint4 ql = sh_hi_l[t * 16];
                        const uint4 ql2 = sh_lo_l[t * 16];
                        const uint4 qhx = sh_hi_l[t * 16 + 8];
                        const uint4 qhx2 = sh_lo_l[t * 16 + 8];
                        const float2 ml = sh_meta_l[t * 16];
                        const float2 mh = sh_meta_l[t * 16 + 8];
                        int dl, dh;
                        if constexpr (Stages == 3) {
                            const uint4 ql3 = sh_lo2_l[t * 16];
                            const uint4 qhx3 = sh_lo2_l[t * 16 + 8];
                            dl = v4q_dot4_3s(w_lo, ql, ql2, ql3);
                            dh = v4q_dot4_3s(w_hi, qhx, qhx2, qhx3);
                        } else {
                            dl = v4q_dot4_2s(w_lo, ql, ql2);
                            dh = v4q_dot4_2s(w_hi, qhx, qhx2);
                        }
                        acc[t] = fmaf(ds0 * ml.x, static_cast<float>(dl), acc[t]);
                        acc[t] = fmaf(nm0 * ml.x, ml.y, acc[t]);
                        acc[t] = fmaf(ds1 * mh.x, static_cast<float>(dh), acc[t]);
                        acc[t] = fmaf(nm1 * mh.x, mh.y, acc[t]);
                    }
                }
            } else {
                const float d = fp16_to_f32(hd);
                const float dsc_a = d * static_cast<float>(sca_i);
                const float dsc_b = d * static_cast<float>(scb_i);
                const uint4 * sh_hi_l = reinterpret_cast<const uint4 *>(sh_hi) + lir;
                const uint4 * sh_lo_l = reinterpret_cast<const uint4 *>(sh_lo) + lir;
                const uint4 * sh_lo2_l = reinterpret_cast<const uint4 *>(sh_lo2) + lir;
                const float2 * sh_meta_l = sh_meta + lir;
                const uint32_t lw[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint32_t hwv[4] = {hv.x, hv.y, hv.z, hv.w};
                uint32_t wa[4], wb[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t l = lw[i], h = hwv[i];
                    const uint32_t qa = (l & 0x0F0F0F0Fu) |
                                        (((h >> shA) & 0x03030303u) << 4);
                    const uint32_t qb = ((l >> 4) & 0x0F0F0F0Fu) |
                                        (((h >> shB) & 0x03030303u) << 4);
                    wa[i] = v4q_s8_q6(qa);
                    wb[i] = v4q_s8_q6(qb);
                }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (full || t < tn) {
                        const uint4 qa = sh_hi_l[t * 16];
                        const uint4 qa2 = sh_lo_l[t * 16];
                        const uint4 qb = sh_hi_l[t * 16 + 8];
                        const uint4 qb2 = sh_lo_l[t * 16 + 8];
                        const float2 ma = sh_meta_l[t * 16];
                        const float2 mb = sh_meta_l[t * 16 + 8];
                        int da, db;
                        if constexpr (Stages == 3) {
                            const uint4 qa3 = sh_lo2_l[t * 16];
                            const uint4 qb3 = sh_lo2_l[t * 16 + 8];
                            da = v4q_dot4_3s(wa, qa, qa2, qa3);
                            db = v4q_dot4_3s(wb, qb, qb2, qb3);
                        } else {
                            da = v4q_dot4_2s(wa, qa, qa2);
                            db = v4q_dot4_2s(wb, qb, qb2);
                        }
                        acc[t] = fmaf(dsc_a * ma.x, static_cast<float>(da), acc[t]);
                        acc[t] = fmaf(dsc_b * mb.x, static_cast<float>(db), acc[t]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float sg[T];
#pragma unroll
            for (int t = 0; t < T; ++t) sg[t] = __shfl_xor(acc[t], off, 8);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += sg[t];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn && lir == 0 && row < hidden) {
                const int pos = base + t;
                const float contrib = acc[t] * token_weights[pos];
                if (assign_out) {
                    assign_out[static_cast<size_t>(pos) * hidden + row] = contrib;
                } else {
                    const int tok = assign_token ? assign_token[pos] : 0;
                    atomicAdd(out + static_cast<size_t>(tok) * hidden + row, contrib);
                }
            }
        }
    }
}

}  // namespace siw1_v4q
#include "moe/gfx906_moe_grouped_v4q_down.h"
namespace siw1_v4q {

template <int KindGu, int KindDown, int TGu, int TDn, int DStages = 3, int GStages = 3>
inline void launch_v4q_t(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                         size_t rb_gu, size_t rb_d, float * assign_out) {
    const int n_assign = a.n_tokens * a.top_k;
    const unsigned qblocks_x =
        static_cast<unsigned>((static_cast<size_t>(a.n_tokens) *
                               static_cast<size_t>(a.hidden >> 4) + kThreads - 1) / kThreads);
    v4q_quant16_kernel<GStages><<<qblocks_x, kThreads, 0, stream>>>(
        a.x, a.q_x, a.q_x_lo, a.q_x_scale, a.q_x_sum, a.n_tokens, a.hidden);

    const size_t gu_qbytes = static_cast<size_t>(TGu) * (GStages == 3 ? 1536 : 1024);
    const size_t gu_meta = static_cast<size_t>(TGu) * 32 * sizeof(float2);
    const size_t gu_lds = ((gu_qbytes + gu_meta + TGu * sizeof(int)) + 15u) & ~size_t(15u);
    const unsigned gu_gx = static_cast<unsigned>((a.ff + 15) / 16);
    const int active_gy = (a.active_experts && a.active_count)
                              ? (a.n_experts < n_assign ? a.n_experts : n_assign)
                              : a.n_experts;
    const dim3 gg(gu_gx, static_cast<unsigned>(active_gy));
    moe_gu_grouped_v4q_kernel<KindGu, TGu, 2, GStages><<<gg, kThreads, gu_lds, stream>>>(
        static_cast<const uint8_t *>(a.gate_slots),
        static_cast<const uint8_t *>(a.up_slots),
        a.slot_map, a.assign_counts, a.assign_ends,
        a.active_experts, a.active_count,
        a.q_x, a.q_x_lo, a.q_x_lo + static_cast<size_t>(a.n_tokens) * a.hidden,
        a.q_x_scale, a.q_x_sum,
        static_cast<float *>(a.scratch), a.assign_token,
        a.n_slots, a.n_experts, a.hidden, a.ff,
        a.slot_stride_gate_up, rb_gu);

    const unsigned qblocks_h =
        static_cast<unsigned>((static_cast<size_t>(n_assign) *
                               static_cast<size_t>(a.ff >> 4) + kThreads - 1) / kThreads);
    v4q_quant16_kernel<DStages><<<qblocks_h, kThreads, 0, stream>>>(
        static_cast<const float *>(a.scratch), a.q_h, a.q_h_lo,
        a.q_h_scale, a.q_h_sum, n_assign, a.ff);

    const size_t dn_qbytes = static_cast<size_t>(TDn) * (DStages == 3 ? 768 : 512);
    const size_t dn_meta = static_cast<size_t>(TDn) * 16 * sizeof(float2);
    const size_t dn_lds = ((dn_qbytes + dn_meta) + 15u) & ~size_t(15u);
    static const int dn_lanes_env = []() -> int {
        const char * e = getenv("SI_MOE_V4Q_DN_LANES");
        return (!e || !e[0]) ? 2 : atoi(e);
    }();
    // Bit-exact multi-lane down kernel for both 2-stage down tile sizes
    // (TDn=16 for launch windows >=128 tokens, TDn=8 for shorter windows).
    if (dn_lanes_env != 0 && DStages == 2 && (TDn == 16 || TDn == 8)) {
        launch_v4q_down_fast<KindDown, TDn>(stream, a, rb_d, assign_out);
    } else {
        const unsigned dn_gx = static_cast<unsigned>((a.hidden + 31) / 32);
        const int dn_gy = (a.active_experts && a.active_count)
                              ? (a.n_experts < n_assign ? a.n_experts : n_assign)
                              : a.n_experts;
        const dim3 dg(dn_gx, static_cast<unsigned>(dn_gy));
        moe_down_grouped_v4q_kernel<KindDown, TDn, (TDn == 16 ? 3 : 2), DStages><<<dg, kThreads, dn_lds, stream>>>(
            static_cast<const uint8_t *>(a.down_slots),
            a.slot_map, a.assign_counts, a.assign_ends,
            a.active_experts, a.active_count, a.token_weights,
            a.q_h, a.q_h_lo, a.q_h_lo + static_cast<size_t>(n_assign) * a.ff,
            a.q_h_scale, a.q_h_sum,
            a.out, assign_out, a.assign_token,
            a.n_slots, a.n_experts, a.hidden, a.ff,
            a.slot_stride_down, rb_d);
    }
}

inline bool v4q_down2_layer_active(const SiGfxMoeGroupedArgs & a) {
    // Optional per-layer mask for down 2-stage: comma-separated layer list
    // ("0,2,4") or an integer/hex bitmask ("0x55"); unset/empty selects all
    // layers.  Unknown layer (-1) falls back to the unmasked behavior.
    const char * e = getenv("SI_MOE_V4Q_DOWN2_MASK");
    if (!e || !e[0]) return true;
    if (a.layer < 0) return true;
    if (strchr(e, ',') != nullptr) {
        const char * p = e;
        while (*p) {
            while (*p == ',' || *p == ' ' || *p == '\t') ++p;
            if (!*p) break;
            char * end = nullptr;
            const long v = strtol(p, &end, 0);
            if (end == p) return true;
            if (v == static_cast<long>(a.layer)) return true;
            p = end;
            while (*p && *p != ',') ++p;
        }
        return false;
    }
    char * end = nullptr;
    const unsigned long long mask = strtoull(e, &end, 0);
    if (end == e) return true;
    return a.layer < 64 && ((mask >> a.layer) & 1ULL) != 0ULL;
}

template <int KindGu, int KindDown>
inline bool launch_v4q_grouped(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                               size_t rb_gu, size_t rb_d, float * assign_out) {
    if constexpr (!((KindGu == 1 || KindGu == 2) &&
                    (KindDown == 2 || KindDown == 3))) {
        (void)stream; (void)a; (void)rb_gu; (void)rb_d; (void)assign_out;
        return false;
    } else {
        if (!a.assign_token || !a.assign_counts || !a.assign_ends || !assign_out)
            return false;
        if (!v4q_enabled(a)) return false;
        static const int t16mode = []() -> int {
            const char * e = getenv("SI_MOE_V4Q_T16");
            if (e == nullptr || !e[0]) return 0;   // auto: n_tokens >= 384
            if (e[0] == '0') return -1;             // disable auto/force
            if (e[0] == '1') return 1;              // force T16
            return 0;
        }();
        // GU T16 default from 128 tokens (env T16=0 disables, =1 forces);
        // microbench shows T16 beats T8 for n_tokens>=128, T8 wins at 64.
        const bool avg16 = (t16mode == 1) || (t16mode == 0 && a.n_tokens >= 128);
        const int tgu = v4q_env_int("SI_MOE_V4Q_T_GU", avg16 ? 16 : 8);
        // Down T16 lowers occupancy (VPR 82->90 drops 3->2 waves/SIMD); keep T8.
        const int tdn = v4q_env_int("SI_MOE_V4Q_T_DN", 8);
        // Down 2-stage is enabled by default for chunk>=128 (SI_MOE_V4Q_DOWN2=0
        // disables; "q" limits it to Q5_K); SI_MOE_V4Q_DOWN2_MASK selects layers.
        const char * d2e = getenv("SI_MOE_V4Q_DOWN2");
        const bool d2_req = !(d2e && d2e[0] == '0') &&
            (!d2e || !d2e[0] || d2e[0] == '1' ||
             (d2e[0] == 'q' && KindDown == 2));
        static const int chunk_env = []() -> int {
            const char * e = getenv("SI_PREFILL_CHUNK_TOKENS");
            return (e && e[0]) ? atoi(e) : 0;
        }();
        // Down2 follows the default GU2 activation gate so short chunk32 paths
        // keep the 3-stage + 3-stage kernels bit-for-bit.
        const bool d2_gate = (chunk_env >= 128) ? (a.n_tokens >= 16)
                                                : (a.n_tokens >= 128);
        const bool use_d2 = d2_req && d2_gate && v4q_down2_layer_active(a);
        const char * g2e = getenv("SI_MOE_V4Q_GU2");
        // GU2 is on for chunk>=128 (including tiny tail windows) and only for
        // n_tokens>=128 on short chunk paths, so chunk32 stays 3-stage+3-stage.
        const bool gu_gate = (chunk_env >= 128) ? true : (a.n_tokens >= 128);
        bool use_gu2;
        if (g2e && g2e[0] == '0') use_gu2 = false;
        else if (g2e && g2e[0] == '1') use_gu2 = gu_gate;
        else use_gu2 = gu_gate;
        // Single-token decode: T=1 tuning preserves the per-token arithmetic
        // and stage choice (DStages=3; GStages=2 only when the GU2 branch
        // below would be taken, i.e. use_gu2 && tdn>=8, else 3) while
        // dropping the T=8 register/LDS footprint and unrolled shuffle loops.
        if (a.n_tokens == 1) {
            if (use_gu2 && tdn >= 8)
                launch_v4q_t<KindGu, KindDown, 1, 1, 3, 2>(
                    stream, a, rb_gu, rb_d, assign_out);
            else
                launch_v4q_t<KindGu, KindDown, 1, 1, 3, 3>(
                    stream, a, rb_gu, rb_d, assign_out);
            return true;
        }
        // Explicit DOWN2=1 now combines with GU2 (instead of forcing GU2 off);
        // GU2=0 still selects the GU-3-stage + down2 path.
        if (use_gu2 && tdn >= 8) {
            // Down T16 halves weight/staging amortization; MB3 keeps 3 waves/SIMD
            // (Q5_K VPR 84 with 2 spills, Q6_K 73) for both down kinds.
            // T8 is faster for launch windows <128 tokens (split launches).
            // Optional 2-stage down (SI_MOE_V4Q_DOWN2) pairs with GU2.
            const bool dn16 = (a.n_tokens >= 128);
            if (tgu >= 16) {
                if (use_d2) {
                    if (dn16) launch_v4q_t<KindGu, KindDown, 16, 16, 2, 2>(stream, a, rb_gu, rb_d, assign_out);
                    else      launch_v4q_t<KindGu, KindDown, 16, 8, 2, 2>(stream, a, rb_gu, rb_d, assign_out);
                } else {
                    if (dn16) launch_v4q_t<KindGu, KindDown, 16, 16, 3, 2>(stream, a, rb_gu, rb_d, assign_out);
                    else      launch_v4q_t<KindGu, KindDown, 16, 8, 3, 2>(stream, a, rb_gu, rb_d, assign_out);
                }
            } else if (tgu >= 8) {
                if (use_d2) {
                    if (dn16) launch_v4q_t<KindGu, KindDown, 8, 16, 2, 2>(stream, a, rb_gu, rb_d, assign_out);
                    else      launch_v4q_t<KindGu, KindDown, 8, 8, 2, 2>(stream, a, rb_gu, rb_d, assign_out);
                } else {
                    if (dn16) launch_v4q_t<KindGu, KindDown, 8, 16, 3, 2>(stream, a, rb_gu, rb_d, assign_out);
                    else      launch_v4q_t<KindGu, KindDown, 8, 8, 3, 2>(stream, a, rb_gu, rb_d, assign_out);
                }
            } else {
                if (use_d2) {
                    if (dn16) launch_v4q_t<KindGu, KindDown, 4, 16, 2, 2>(stream, a, rb_gu, rb_d, assign_out);
                    else      launch_v4q_t<KindGu, KindDown, 4, 8, 2, 2>(stream, a, rb_gu, rb_d, assign_out);
                } else {
                    if (dn16) launch_v4q_t<KindGu, KindDown, 4, 16, 3, 2>(stream, a, rb_gu, rb_d, assign_out);
                    else      launch_v4q_t<KindGu, KindDown, 4, 8, 3, 2>(stream, a, rb_gu, rb_d, assign_out);
                }
            }
        } else if (tgu >= 16) {
            if (use_d2)
                launch_v4q_t<KindGu, KindDown, 16, 8, 2>(stream, a, rb_gu, rb_d, assign_out);
            else if (tdn >= 16)
                launch_v4q_t<KindGu, KindDown, 16, 16>(stream, a, rb_gu, rb_d, assign_out);
            else
                launch_v4q_t<KindGu, KindDown, 16, 8>(stream, a, rb_gu, rb_d, assign_out);
        } else if (tdn >= 16 && !use_d2) {
            launch_v4q_t<KindGu, KindDown, 8, 16>(stream, a, rb_gu, rb_d, assign_out);
        } else if (tgu >= 8 || (use_d2 && tdn >= 8)) {
            if (tdn >= 8) {
                if (use_d2)
                    launch_v4q_t<KindGu, KindDown, 8, 8, 2>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4q_t<KindGu, KindDown, 8, 8>(stream, a, rb_gu, rb_d, assign_out);
            } else {
                if (use_d2)
                    launch_v4q_t<KindGu, KindDown, 8, 4, 2>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4q_t<KindGu, KindDown, 8, 4>(stream, a, rb_gu, rb_d, assign_out);
            }
        } else {
            if (tdn >= 8) {
                if (use_d2)
                    launch_v4q_t<KindGu, KindDown, 4, 8, 2>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4q_t<KindGu, KindDown, 4, 8>(stream, a, rb_gu, rb_d, assign_out);
            } else {
                if (use_d2)
                    launch_v4q_t<KindGu, KindDown, 4, 4, 2>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4q_t<KindGu, KindDown, 4, 4>(stream, a, rb_gu, rb_d, assign_out);
            }
        }
        return true;
    }
}

}  // namespace siw1_v4q
