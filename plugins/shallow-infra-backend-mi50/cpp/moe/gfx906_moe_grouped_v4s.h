// Shallow Infra gfx906 — V4s prescaled expert-segment grouped MoE kernels.
//
// Same sorted expert segments as V4, but weights are pre-scaled once per
// 8-element weight group (w = d*s*q - dmin*m for Q4_K/Q5_K, w = d*sc*(q-32)
// for Q6_K) and applied to a tile of T tokens with a single accumulator per
// token.  Gate and up share the x LDS loads.  Decoding one 32-bit quant word
// at a time keeps only 16 scaled weights live (vs 32-64 in V4), and a
// branch-free full-tile path lets the scheduler interleave the T independent
// token accumulator chains.  Together these cut VGPR pressure (higher
// occupancy) and non-FMA instructions versus the bitwise-exact V4 path.
//
// Numerics: algebraically equivalent to the factorized V3/V4 path, but the
// per-element weight scale is folded before the token dot product, so results
// match V3/V4 to float rounding rather than bitwise.

#pragma once

#include "moe/gfx906_moe_grouped_abi.h"
#include "moe/gfx906_moe_grouped_helpers.h"
#include "moe/gfx906_moe_grouped_v4.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace siw1_v4s {
using namespace siw1;
using siw1_v4::v4_scale_min_words;
using siw1_v4::v4_read_scales12;

// LDS x swizzle: permute the 4 float4 chunks inside every 16-float group so
// the 16 lane groups of a wave spread across all 32 banks instead of hitting
// only two 4-bank sets (8-way conflict in the unswizzled layouts).  SwzMode 0
// matches the gate/up + down-Q5 group indexing; SwzMode 1 matches Q6_K down.
template <int SwzMode>
__device__ __forceinline__ int v4s_swz_g(int g) {
    if constexpr (SwzMode == 0) {
        return (g >> 2) & 3;
    } else {
        return ((g >> 1) & 1) | (((g >> 3) & 1) << 1);
    }
}
// Swizzled physical offset for logical LDS float index e in [0, 512).
// For SwzMode 0 g and g+16 share the same swizzle, so the 256-float high
// half stays at phys+256.
template <int SwzMode>
__device__ __forceinline__ int v4s_swz_phys(int e) {
    return e ^ (v4s_swz_g<SwzMode>(e >> 4) << 2);
}

// Swizzled staging of 512 floats per token (SwzMode 0).
template <int T>
__device__ __forceinline__ void v4s_stage_x512(
    const float * __restrict__ xsrc, const int * sh_tok, int tn,
    int hidden, int slice_off, float * sh_x) {
    const int e = static_cast<int>(threadIdx.x);
    const int phys = v4s_swz_phys<0>(e);
    int t = 0;
    for (; t + 4 <= tn; t += 4) {
        const float *p0 = xsrc + static_cast<size_t>(sh_tok[t + 0]) * hidden + slice_off;
        const float *p1 = xsrc + static_cast<size_t>(sh_tok[t + 1]) * hidden + slice_off;
        const float *p2 = xsrc + static_cast<size_t>(sh_tok[t + 2]) * hidden + slice_off;
        const float *p3 = xsrc + static_cast<size_t>(sh_tok[t + 3]) * hidden + slice_off;
        const float a0 = p0[e], b0 = p0[256 + e];
        const float a1 = p1[e], b1 = p1[256 + e];
        const float a2 = p2[e], b2 = p2[256 + e];
        const float a3 = p3[e], b3 = p3[256 + e];
        sh_x[(t + 0) * 512 + phys] = a0; sh_x[(t + 0) * 512 + 256 + phys] = b0;
        sh_x[(t + 1) * 512 + phys] = a1; sh_x[(t + 1) * 512 + 256 + phys] = b1;
        sh_x[(t + 2) * 512 + phys] = a2; sh_x[(t + 2) * 512 + 256 + phys] = b2;
        sh_x[(t + 3) * 512 + phys] = a3; sh_x[(t + 3) * 512 + 256 + phys] = b3;
    }
    for (; t < tn; ++t) {
        const float *p = xsrc + static_cast<size_t>(sh_tok[t]) * hidden + slice_off;
        sh_x[t * 512 + phys] = p[e];
        sh_x[t * 512 + 256 + phys] = p[256 + e];
    }
    (void)T;
}

// Swizzled staging of 256 floats per token (SwzMode 0 = Q5, 1 = Q6).
template <int SwzMode>
__device__ __forceinline__ void v4s_stage_x256(
    const float * __restrict__ scratch, int base, int tn, int ff, int b,
    float * sh_x) {
    const int e = static_cast<int>(threadIdx.x);
    const int phys = v4s_swz_phys<SwzMode>(e);
    const size_t row0 = static_cast<size_t>(base) * ff + (b << 8) + e;
    int t = 0;
    for (; t + 4 <= tn; t += 4) {
        const float v0 = scratch[row0 + static_cast<size_t>(t + 0) * ff];
        const float v1 = scratch[row0 + static_cast<size_t>(t + 1) * ff];
        const float v2 = scratch[row0 + static_cast<size_t>(t + 2) * ff];
        const float v3 = scratch[row0 + static_cast<size_t>(t + 3) * ff];
        sh_x[(t + 0) * 256 + phys] = v0;
        sh_x[(t + 1) * 256 + phys] = v1;
        sh_x[(t + 2) * 256 + phys] = v2;
        sh_x[(t + 3) * 256 + phys] = v3;
    }
    for (; t < tn; ++t) {
        sh_x[t * 256 + phys] = scratch[row0 + static_cast<size_t>(t) * ff];
    }
}

// Decode one 32-bit quant word (4 low + 4 high q values) for Kind 1/2.
template <int Kind>
__device__ __forceinline__ void v4s_decode_word(
    uint32_t w, uint32_t hw, uint32_t u1, uint32_t u2,
    float (&lo)[4], float (&hi)[4]) {
    uint32_t l0 = w & 0xFu, l1 = (w >> 8) & 0xFu;
    uint32_t l2 = (w >> 16) & 0xFu, l3 = (w >> 24) & 0xFu;
    uint32_t h0 = (w >> 4) & 0xFu, h1 = (w >> 12) & 0xFu;
    uint32_t h2 = (w >> 20) & 0xFu, h3 = w >> 28;
    if constexpr (Kind == 2) {
        const uint32_t a0 = hw & 0xFFu, a1 = (hw >> 8) & 0xFFu;
        const uint32_t a2 = (hw >> 16) & 0xFFu, a3 = hw >> 24;
        l0 |= (a0 & u1) ? 16u : 0u; l1 |= (a1 & u1) ? 16u : 0u;
        l2 |= (a2 & u1) ? 16u : 0u; l3 |= (a3 & u1) ? 16u : 0u;
        h0 |= (a0 & u2) ? 16u : 0u; h1 |= (a1 & u2) ? 16u : 0u;
        h2 |= (a2 & u2) ? 16u : 0u; h3 |= (a3 & u2) ? 16u : 0u;
    }
    lo[0] = static_cast<float>(l0);
    lo[1] = static_cast<float>(l1);
    lo[2] = static_cast<float>(l2);
    lo[3] = static_cast<float>(l3);
    hi[0] = static_cast<float>(h0);
    hi[1] = static_cast<float>(h1);
    hi[2] = static_cast<float>(h2);
    hi[3] = static_cast<float>(h3);
}

// Gate/up fused apply for one quant word k: x is loaded once for both
// matrices; full=true removes per-token branches so the scheduler can
// interleave the T accumulator chains.
template <int T>
__device__ __forceinline__ void v4s_gu_apply_k(
    const float (&gl)[4], const float (&gh)[4],
    const float (&ul)[4], const float (&uh)[4],
    const float * __restrict__ x_lane, int kp, int tn, bool full,
    float (&ga)[T], float (&ua)[T]) {
    if (full) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float *xb = x_lane + t * 512 + kp * 4;
            const float4 xl = *reinterpret_cast<const float4 *>(xb);
            const float4 xh = *reinterpret_cast<const float4 *>(xb + 32);
            ga[t] = fmaf(gl[0], xl.x, ga[t]); ga[t] = fmaf(gl[1], xl.y, ga[t]);
            ga[t] = fmaf(gl[2], xl.z, ga[t]); ga[t] = fmaf(gl[3], xl.w, ga[t]);
            ga[t] = fmaf(gh[0], xh.x, ga[t]); ga[t] = fmaf(gh[1], xh.y, ga[t]);
            ga[t] = fmaf(gh[2], xh.z, ga[t]); ga[t] = fmaf(gh[3], xh.w, ga[t]);
            ua[t] = fmaf(ul[0], xl.x, ua[t]); ua[t] = fmaf(ul[1], xl.y, ua[t]);
            ua[t] = fmaf(ul[2], xl.z, ua[t]); ua[t] = fmaf(ul[3], xl.w, ua[t]);
            ua[t] = fmaf(uh[0], xh.x, ua[t]); ua[t] = fmaf(uh[1], xh.y, ua[t]);
            ua[t] = fmaf(uh[2], xh.z, ua[t]); ua[t] = fmaf(uh[3], xh.w, ua[t]);
        }
    } else {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float *xb = x_lane + t * 512 + kp * 4;
                const float4 xl = *reinterpret_cast<const float4 *>(xb);
                const float4 xh = *reinterpret_cast<const float4 *>(xb + 32);
                ga[t] = fmaf(gl[0], xl.x, ga[t]); ga[t] = fmaf(gl[1], xl.y, ga[t]);
                ga[t] = fmaf(gl[2], xl.z, ga[t]); ga[t] = fmaf(gl[3], xl.w, ga[t]);
                ga[t] = fmaf(gh[0], xh.x, ga[t]); ga[t] = fmaf(gh[1], xh.y, ga[t]);
                ga[t] = fmaf(gh[2], xh.z, ga[t]); ga[t] = fmaf(gh[3], xh.w, ga[t]);
                ua[t] = fmaf(ul[0], xl.x, ua[t]); ua[t] = fmaf(ul[1], xl.y, ua[t]);
                ua[t] = fmaf(ul[2], xl.z, ua[t]); ua[t] = fmaf(ul[3], xl.w, ua[t]);
                ua[t] = fmaf(uh[0], xh.x, ua[t]); ua[t] = fmaf(uh[1], xh.y, ua[t]);
                ua[t] = fmaf(uh[2], xh.z, ua[t]); ua[t] = fmaf(uh[3], xh.w, ua[t]);
            }
        }
    }
}

template <int KindGu, int T, int MB>
__global__ void __launch_bounds__(kThreads, MB) moe_gu_grouped_v4s_kernel(
    const uint8_t * __restrict__ gate_slots,
    const uint8_t * __restrict__ up_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ assign_counts,
    const int32_t * __restrict__ assign_ends,
    const float * __restrict__ x,
    float * __restrict__ scratch,
    const int32_t * __restrict__ assign_token,
    int n_slots, int n_experts, int hidden, int ff,
    size_t stride_gu, size_t rb_gu) {
    const int expert = static_cast<int>(blockIdx.y);
    if (expert < 0 || expert >= n_experts) return;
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

    extern __shared__ __align__(16) float sh_x[];
    int * sh_tok = reinterpret_cast<int *>(sh_x + T * 512);

    const int nb = hidden >> 8;
    const int niter = nb >> 1;
    const int b_group = lir >> 3;
    const int within = lir & 7;
    const int chunk = within >> 1;
    const int half = within & 1;
    const int qs_off = chunk * 32 + half * 16;
    const int xoff = chunk * 64 + half * 16;
    const int loc = b_group * 256 + xoff;
    const uint32_t u1 = 1u << (2 * chunk);
    const uint32_t u2 = 1u << (2 * chunk + 1);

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
            uint4 qvg, qhg, qvu, qhu;
            if constexpr (KindGu == 1) {
                const BlockQ4K &bg = reinterpret_cast<const BlockQ4K *>(grow)[b];
                const BlockQ4K &bu = reinterpret_cast<const BlockQ4K *>(urow)[b];
                __builtin_memcpy(&hd_g, &bg.d, 2); __builtin_memcpy(&hm_g, &bg.dmin, 2);
                __builtin_memcpy(&hd_u, &bu.d, 2); __builtin_memcpy(&hm_u, &bu.dmin, 2);
                v4_read_scales12(bg.scales, swg);
                v4_read_scales12(bu.scales, swu);
                __builtin_memcpy(&qvg, bg.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qvu, bu.qs + qs_off, sizeof(uint4));
            } else {
                const BlockQ5K &bg = reinterpret_cast<const BlockQ5K *>(grow)[b];
                const BlockQ5K &bu = reinterpret_cast<const BlockQ5K *>(urow)[b];
                __builtin_memcpy(&hd_g, &bg.d, 2); __builtin_memcpy(&hm_g, &bg.dmin, 2);
                __builtin_memcpy(&hd_u, &bu.d, 2); __builtin_memcpy(&hm_u, &bu.dmin, 2);
                v4_read_scales12(bg.scales, swg);
                v4_read_scales12(bu.scales, swu);
                __builtin_memcpy(&qvg, bg.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qvu, bu.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qhg, bg.qh + half * 16, sizeof(uint4));
                __builtin_memcpy(&qhu, bu.qh + half * 16, sizeof(uint4));
            }

            v4s_stage_x512<T>(x, sh_tok, tn, hidden, it * 512, sh_x);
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

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float gl[4], gh[4], ul[4], uh[4];
                v4s_decode_word<KindGu>(gqw[k], ghw[k], u1, u2, gl, gh);
                v4s_decode_word<KindGu>(uqw[k], uhw[k], u1, u2, ul, uh);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gl[j] = fmaf(gs0, gl[j], gm0);
                    gh[j] = fmaf(gs1, gh[j], gm1);
                    ul[j] = fmaf(us0, ul[j], um0);
                    uh[j] = fmaf(us1, uh[j], um1);
                }
                v4s_gu_apply_k<T>(gl, gh, ul, uh, sh_x + loc, k ^ chunk, tn, full, ga, ua);
            }
            __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float gr = warp_allreduce_sum_width(ga[t], 16);
                const float ur = warp_allreduce_sum_width(ua[t], 16);
                if (lir == 0 && row < ff) {
                    float *hbuf = scratch + static_cast<size_t>(base + t) * ff;
                    hbuf[row] = (gr / (1.0f + expf(-gr))) * ur;
                }
            }
        }
    }
}

// Down apply for one 8-weight group (4 low at x offset k*4, 4 high at +32).
template <int T>
__device__ __forceinline__ void v4s_down_apply_k(
    const float (&wl)[4], const float (&wh)[4],
    const float * __restrict__ x_lane, int kp, int tn, bool full,
    float (&acc)[T]) {
    if (full) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float *xb = x_lane + t * 256 + kp * 4;
            const float4 xl = *reinterpret_cast<const float4 *>(xb);
            const float4 xh = *reinterpret_cast<const float4 *>(xb + 32);
            acc[t] = fmaf(wl[0], xl.x, acc[t]); acc[t] = fmaf(wl[1], xl.y, acc[t]);
            acc[t] = fmaf(wl[2], xl.z, acc[t]); acc[t] = fmaf(wl[3], xl.w, acc[t]);
            acc[t] = fmaf(wh[0], xh.x, acc[t]); acc[t] = fmaf(wh[1], xh.y, acc[t]);
            acc[t] = fmaf(wh[2], xh.z, acc[t]); acc[t] = fmaf(wh[3], xh.w, acc[t]);
        }
    } else {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float *xb = x_lane + t * 256 + kp * 4;
                const float4 xl = *reinterpret_cast<const float4 *>(xb);
                const float4 xh = *reinterpret_cast<const float4 *>(xb + 32);
                acc[t] = fmaf(wl[0], xl.x, acc[t]); acc[t] = fmaf(wl[1], xl.y, acc[t]);
                acc[t] = fmaf(wl[2], xl.z, acc[t]); acc[t] = fmaf(wl[3], xl.w, acc[t]);
                acc[t] = fmaf(wh[0], xh.x, acc[t]); acc[t] = fmaf(wh[1], xh.y, acc[t]);
                acc[t] = fmaf(wh[2], xh.z, acc[t]); acc[t] = fmaf(wh[3], xh.w, acc[t]);
            }
        }
    }
}

// Q6_K down apply for one 8-weight group (4 a at x offset i*4, 4 b at +64).
template <int T>
__device__ __forceinline__ void v4s_down_apply_q6_i(
    const float (&wa)[4], const float (&wb)[4],
    const float * __restrict__ x_lane, int ip, int tn, bool full,
    float (&acc)[T]) {
    if (full) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float *xb = x_lane + t * 256 + ip * 4;
            const float4 xa = *reinterpret_cast<const float4 *>(xb);
            const float4 xc = *reinterpret_cast<const float4 *>(xb + 64);
            acc[t] = fmaf(wa[0], xa.x, acc[t]); acc[t] = fmaf(wa[1], xa.y, acc[t]);
            acc[t] = fmaf(wa[2], xa.z, acc[t]); acc[t] = fmaf(wa[3], xa.w, acc[t]);
            acc[t] = fmaf(wb[0], xc.x, acc[t]); acc[t] = fmaf(wb[1], xc.y, acc[t]);
            acc[t] = fmaf(wb[2], xc.z, acc[t]); acc[t] = fmaf(wb[3], xc.w, acc[t]);
        }
    } else {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float *xb = x_lane + t * 256 + ip * 4;
                const float4 xa = *reinterpret_cast<const float4 *>(xb);
                const float4 xc = *reinterpret_cast<const float4 *>(xb + 64);
                acc[t] = fmaf(wa[0], xa.x, acc[t]); acc[t] = fmaf(wa[1], xa.y, acc[t]);
                acc[t] = fmaf(wa[2], xa.z, acc[t]); acc[t] = fmaf(wa[3], xa.w, acc[t]);
                acc[t] = fmaf(wb[0], xc.x, acc[t]); acc[t] = fmaf(wb[1], xc.y, acc[t]);
                acc[t] = fmaf(wb[2], xc.z, acc[t]); acc[t] = fmaf(wb[3], xc.w, acc[t]);
            }
        }
    }
}

template <int KindDown, int T, int MB>
__global__ void __launch_bounds__(kThreads, MB) moe_down_grouped_v4s_kernel(
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ assign_counts,
    const int32_t * __restrict__ assign_ends,
    const float * __restrict__ token_weights,
    const float * __restrict__ scratch,
    float * __restrict__ out,
    float * __restrict__ assign_out,
    const int32_t * __restrict__ assign_token,
    int n_slots, int n_experts, int hidden, int ff,
    size_t stride_d, size_t rb_d) {
    const int expert = static_cast<int>(blockIdx.y);
    if (expert < 0 || expert >= n_experts) return;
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

    extern __shared__ __align__(16) float sh_x[];

    const int nb = ff >> 8;
    const int chunk = lir >> 1;
    const int half = lir & 1;
    const int qs_off = chunk * 32 + half * 16;
    const int xoff = chunk * 64 + half * 16;
    const uint32_t u1 = 1u << (2 * chunk);
    const uint32_t u2 = 1u << (2 * chunk + 1);

    int half6 = 0, c6 = 0, ql_off = 0, qh_off = 0, x_off6 = 0, shA = 0, shB = 0;
    int sc_a = 0, sc_b = 0;
    if constexpr (KindDown == 3) {
        half6 = lir >> 2;
        c6 = lir & 3;
        ql_off = half6 * 64 + c6 * 16;
        qh_off = half6 * 32 + (c6 & 1) * 16;
        x_off6 = half6 * 128 + c6 * 16;
        shA = (c6 >> 1) * 2;
        shB = shA + 4;
        sc_a = half6 * 8 + c6;
        sc_b = sc_a + 4;
    }
    const int swz6 = ((c6 >> 1) & 1) | (half6 << 1);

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
            int dsc_a_i = 0, dsc_b_i = 0;
            if constexpr (KindDown == 2) {
                const BlockQ5K &blk = reinterpret_cast<const BlockQ5K *>(drow)[b];
                __builtin_memcpy(&hd, &blk.d, 2);
                __builtin_memcpy(&hm, &blk.dmin, 2);
                v4_read_scales12(blk.scales, sw);
                __builtin_memcpy(&qv, blk.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&hv, blk.qh + half * 16, sizeof(uint4));
            } else {
                const BlockQ6K &blk = reinterpret_cast<const BlockQ6K *>(drow)[b];
                __builtin_memcpy(&hd, &blk.d, 2);
                __builtin_memcpy(&qv, blk.ql + ql_off, sizeof(uint4));
                __builtin_memcpy(&hv, blk.qh + qh_off, sizeof(uint4));
                dsc_a_i = static_cast<int>(blk.scales[sc_a]);
                dsc_b_i = static_cast<int>(blk.scales[sc_b]);
            }

            if constexpr (KindDown == 2) {
                v4s_stage_x256<0>(scratch, base, tn, ff, b, sh_x);
            } else {
                v4s_stage_x256<1>(scratch, base, tn, ff, b, sh_x);
            }
            __syncthreads();

            if constexpr (KindDown == 2) {
                const float d = fp16_to_f32(hd);
                const float dmin = fp16_to_f32(hm);
                float s0, m0, s1, m1;
                v4_scale_min_words(sw, chunk * 2 + 0, s0, m0);
                v4_scale_min_words(sw, chunk * 2 + 1, s1, m1);
                const float ds0 = d * s0, nm0 = -(dmin * m0);
                const float ds1 = d * s1, nm1 = -(dmin * m1);
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float wl[4], wh[4];
                    v4s_decode_word<2>(qw[k], hw[k], u1, u2, wl, wh);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wl[j] = fmaf(ds0, wl[j], nm0);
                        wh[j] = fmaf(ds1, wh[j], nm1);
                    }
                    v4s_down_apply_k<T>(wl, wh, sh_x + xoff, k ^ chunk, tn, full, acc);
                }
            } else {
                const float d = fp16_to_f32(hd);
                const float dsc_a = d * static_cast<float>(dsc_a_i);
                const float dsc_b = d * static_cast<float>(dsc_b_i);
                const float neg32a = -(dsc_a * 32.f);
                const float neg32b = -(dsc_b * 32.f);
                const uint32_t lw[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint32_t hwv[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t l = lw[i], h = hwv[i];
                    const uint32_t qa = (l & 0x0F0F0F0Fu) |
                                        (((h >> shA) & 0x03030303u) << 4);
                    const uint32_t qb = ((l >> 4) & 0x0F0F0F0Fu) |
                                        (((h >> shB) & 0x03030303u) << 4);
                    float wa[4], wb[4];
                    wa[0] = fmaf(dsc_a, static_cast<float>(qa & 0xFFu), neg32a);
                    wa[1] = fmaf(dsc_a, static_cast<float>((qa >> 8) & 0xFFu), neg32a);
                    wa[2] = fmaf(dsc_a, static_cast<float>((qa >> 16) & 0xFFu), neg32a);
                    wa[3] = fmaf(dsc_a, static_cast<float>(qa >> 24), neg32a);
                    wb[0] = fmaf(dsc_b, static_cast<float>(qb & 0xFFu), neg32b);
                    wb[1] = fmaf(dsc_b, static_cast<float>((qb >> 8) & 0xFFu), neg32b);
                    wb[2] = fmaf(dsc_b, static_cast<float>((qb >> 16) & 0xFFu), neg32b);
                    wb[3] = fmaf(dsc_b, static_cast<float>(qb >> 24), neg32b);
                    v4s_down_apply_q6_i<T>(wa, wb, sh_x + x_off6, i ^ swz6, tn, full, acc);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float dr = warp_allreduce_sum_width(acc[t], 8);
                if (lir == 0 && row < hidden) {
                    const int pos = base + t;
                    const float contrib = dr * token_weights[pos];
                    if (assign_out) {
                        assign_out[static_cast<size_t>(pos) * hidden + row] = contrib;
                    } else {
                        const int tok = assign_token ? assign_token[pos] : 0;
                        atomicAdd(out + static_cast<size_t>(tok) * hidden + row,
                                  contrib);
                    }
                }
            }
        }
    }
}

inline int v4s_env_int(const char *name, int def) {
    const char *e = getenv(name);
    if (!e || !e[0]) return def;
    return atoi(e);
}

// SI_MOE_V4S: unset/2 = auto (on for multi-window calls n_tokens >= 64),
// 1 = force on, 0 = force off.
inline bool v4s_enabled(const SiGfxMoeGroupedArgs & a) {
    static const int mode = []() -> int {
        const char *e = getenv("SI_MOE_V4S");
        if (!e || !e[0]) return 2;
        if (e[0] == '0') return 0;
        if (e[0] == '1') return 1;
        return 2;
    }();
    if (mode == 0) return false;
    if (mode == 1) return true;
    if (a.n_tokens >= 64) return true;
    // Explicit large prefill chunks execute the fixed 32-token GEMV windows
    // through the prescaled grouped kernel; default/small chunks stay on V3.
    static const int chunk_env = []() -> int {
        const char *e = getenv("SI_PREFILL_CHUNK_TOKENS");
        return e && e[0] ? atoi(e) : 0;
    }();
    return chunk_env >= 128 && a.n_tokens >= 16;
}

template <int KindGu, int KindDown, int TGu, int TDn, int MB>
inline void launch_v4s_t(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                         size_t rb_gu, size_t rb_d, float * assign_out) {
    const size_t gu_lds_floats = static_cast<size_t>(TGu) * 512;
    const size_t gu_lds = ((gu_lds_floats * sizeof(float) + TGu * sizeof(int)) + 15u) & ~size_t(15u);
    const unsigned gu_gx = static_cast<unsigned>((a.ff + 15) / 16);
    const dim3 gg(gu_gx, static_cast<unsigned>(a.n_experts));
    moe_gu_grouped_v4s_kernel<KindGu, TGu, MB><<<gg, kThreads, gu_lds, stream>>>(
        static_cast<const uint8_t *>(a.gate_slots),
        static_cast<const uint8_t *>(a.up_slots),
        a.slot_map, a.assign_counts, a.assign_ends, a.x,
        static_cast<float *>(a.scratch), a.assign_token,
        a.n_slots, a.n_experts, a.hidden, a.ff,
        a.slot_stride_gate_up, rb_gu);

    const size_t dn_lds_floats = static_cast<size_t>(TDn) * 256;
    const size_t dn_lds = ((dn_lds_floats * sizeof(float)) + 15u) & ~size_t(15u);
    const unsigned dn_gx = static_cast<unsigned>((a.hidden + 31) / 32);
    const dim3 dg(dn_gx, static_cast<unsigned>(a.n_experts));
    moe_down_grouped_v4s_kernel<KindDown, TDn, MB><<<dg, kThreads, dn_lds, stream>>>(
        static_cast<const uint8_t *>(a.down_slots),
        a.slot_map, a.assign_counts, a.assign_ends, a.token_weights,
        static_cast<const float *>(a.scratch), a.out, assign_out,
        a.assign_token, a.n_slots, a.n_experts, a.hidden, a.ff,
        a.slot_stride_down, rb_d);
}

template <int KindGu, int KindDown>
inline bool launch_v4s_grouped(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                               size_t rb_gu, size_t rb_d, float * assign_out) {
    if constexpr (!((KindGu == 1 || KindGu == 2) &&
                    (KindDown == 2 || KindDown == 3))) {
        (void)stream; (void)a; (void)rb_gu; (void)rb_d; (void)assign_out;
        return false;
    } else {
        if ((a.hidden % 512) != 0 || (a.ff % 256) != 0) return false;
        if (!a.assign_token || !a.assign_counts || !a.assign_ends || !assign_out)
            return false;
        const int tgu = v4s_env_int("SI_MOE_V4S_T_GU", a.n_tokens <= 32 ? 4 : 8);
        const int tdn = v4s_env_int("SI_MOE_V4S_T_DN", a.n_tokens <= 32 ? 4 : 8);
        const int mb = v4s_env_int("SI_MOE_V4S_MB", 3);
        if (mb >= 3) {
            if (tgu >= 8) {
                if (tdn >= 8)
                    launch_v4s_t<KindGu, KindDown, 8, 8, 3>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4s_t<KindGu, KindDown, 8, 4, 3>(stream, a, rb_gu, rb_d, assign_out);
            } else {
                if (tdn >= 8)
                    launch_v4s_t<KindGu, KindDown, 4, 8, 3>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4s_t<KindGu, KindDown, 4, 4, 3>(stream, a, rb_gu, rb_d, assign_out);
            }
        } else {
            if (tgu >= 8) {
                if (tdn >= 8)
                    launch_v4s_t<KindGu, KindDown, 8, 8, 2>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4s_t<KindGu, KindDown, 8, 4, 2>(stream, a, rb_gu, rb_d, assign_out);
            } else {
                if (tdn >= 8)
                    launch_v4s_t<KindGu, KindDown, 4, 8, 2>(stream, a, rb_gu, rb_d, assign_out);
                else
                    launch_v4s_t<KindGu, KindDown, 4, 4, 2>(stream, a, rb_gu, rb_d, assign_out);
            }
        }
        return true;
    }
}

}  // namespace siw1_v4s
