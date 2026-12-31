// Shallow Infra gfx906 — V4 expert-segment grouped MoE kernels.
//
// Sorted assignments for one expert occupy a contiguous range
// [assign_ends[e] - assign_counts[e], assign_ends[e]).  A block owns a tile of
// output rows of one expert and processes the segment in tiles of T
// assignments: the quantized weights are loaded and unpacked to float ONCE per
// weight block and reused across all T tokens of the tile.
//
// Numerics: every per-token accumulation mirrors the validated V3 kernels
// exactly (same lane mapping, same per-block q*x float4 accumulation order,
// same scale/min update order, same sh_xsum summation order and same
// warp_allreduce width), so the grouped output is bitwise identical to the
// per-assignment V3 path while amortizing weight traffic and nibble unpacking.

#pragma once

#include "moe/gfx906_moe_grouped_abi.h"
#include "moe/gfx906_moe_grouped_helpers.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace siw1_v4 {
using namespace siw1;

__device__ __forceinline__ uint32_t v4_byte_at(const uint32_t *w, int i) {
    return (w[i >> 2] >> ((i & 3) << 3)) & 0xFFu;
}

__device__ __forceinline__ void v4_scale_min_words(
    const uint32_t *w, int j, float &d, float &m) {
    if (j < 4) {
        d = static_cast<float>(v4_byte_at(w, j) & 63u);
        m = static_cast<float>(v4_byte_at(w, j + 4) & 63u);
    } else {
        d = static_cast<float>((v4_byte_at(w, j + 4) & 0xFu) |
                               ((v4_byte_at(w, j - 4) >> 6) << 4));
        m = static_cast<float>((v4_byte_at(w, j + 4) >> 4) |
                               ((v4_byte_at(w, j) >> 6) << 4));
    }
}

__device__ __forceinline__ void v4_read_scales12(const uint8_t *sp, uint32_t (&w)[3]) {
    w[0] = *reinterpret_cast<const uint32_t *>(sp + 0);
    w[1] = *reinterpret_cast<const uint32_t *>(sp + 4);
    w[2] = *reinterpret_cast<const uint32_t *>(sp + 8);
}

// Unpack one 16-byte qs slice (4 words) to 16 low + 16 high float q values in
// the exact V3 lane order: index k*4+c corresponds to word k, byte c, matching
// the float4 x load at offset k*4.
template <int Kind>
__device__ __forceinline__ void v4_decode_q_weights(
    const uint32_t *qwords, const uint32_t *hwords,
    uint32_t u1, uint32_t u2, float (&wlo)[16], float (&whi)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = qwords[k];
        uint32_t l0 = w & 0xFu, l1 = (w >> 8) & 0xFu;
        uint32_t l2 = (w >> 16) & 0xFu, l3 = (w >> 24) & 0xFu;
        uint32_t h0 = (w >> 4) & 0xFu, h1 = (w >> 12) & 0xFu;
        uint32_t h2 = (w >> 20) & 0xFu, h3 = (w >> 28) & 0xFu;
        if constexpr (Kind == 2) {
            const uint32_t hw = hwords[k];
            const uint32_t a0 = hw & 0xFFu, a1 = (hw >> 8) & 0xFFu;
            const uint32_t a2 = (hw >> 16) & 0xFFu, a3 = hw >> 24;
            l0 |= (a0 & u1) ? 16u : 0u; l1 |= (a1 & u1) ? 16u : 0u;
            l2 |= (a2 & u1) ? 16u : 0u; l3 |= (a3 & u1) ? 16u : 0u;
            h0 |= (a0 & u2) ? 16u : 0u; h1 |= (a1 & u2) ? 16u : 0u;
            h2 |= (a2 & u2) ? 16u : 0u; h3 |= (a3 & u2) ? 16u : 0u;
        }
        wlo[k * 4 + 0] = static_cast<float>(l0);
        wlo[k * 4 + 1] = static_cast<float>(l1);
        wlo[k * 4 + 2] = static_cast<float>(l2);
        wlo[k * 4 + 3] = static_cast<float>(l3);
        whi[k * 4 + 0] = static_cast<float>(h0);
        whi[k * 4 + 1] = static_cast<float>(h1);
        whi[k * 4 + 2] = static_cast<float>(h2);
        whi[k * 4 + 3] = static_cast<float>(h3);
    }
}

// Batch-load 512 floats per token into sh_x for tokens [0, tn).
template <int T>
__device__ __forceinline__ void v4_stage_x512(
    const float * __restrict__ xsrc, const int * sh_tok, int tn,
    int hidden, int slice_off, float * sh_x) {
    const int e = static_cast<int>(threadIdx.x);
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
        sh_x[(t + 0) * 512 + e] = a0; sh_x[(t + 0) * 512 + 256 + e] = b0;
        sh_x[(t + 1) * 512 + e] = a1; sh_x[(t + 1) * 512 + 256 + e] = b1;
        sh_x[(t + 2) * 512 + e] = a2; sh_x[(t + 2) * 512 + 256 + e] = b2;
        sh_x[(t + 3) * 512 + e] = a3; sh_x[(t + 3) * 512 + 256 + e] = b3;
    }
    for (; t < tn; ++t) {
        const float *p = xsrc + static_cast<size_t>(sh_tok[t]) * hidden + slice_off;
        sh_x[t * 512 + e] = p[e];
        sh_x[t * 512 + 256 + e] = p[256 + e];
    }
    (void)T;
}

// One matrix's V3-exact contribution for a lane over its 32-element slice,
// applied to all tn tokens in the tile.
template <int T>
__device__ __forceinline__ void v4_gu_apply_matrix(
    const float (&wlo)[16], const float (&whi)[16],
    const float * __restrict__ x_lane,
    const float * __restrict__ xs_lo_ptr,
    const float * __restrict__ xs_hi_ptr,
    int tn,
    float d_s0, float dmin_m0, float d_s1, float dmin_m1,
    float (&acc_main)[T], float (&acc_min)[T]) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t < tn) {
            const float *xb = x_lane + t * 512;
            float4 gl = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 gh = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xl = *reinterpret_cast<const float4 *>(xb + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(xb + 32 + k * 4);
                gl.x += wlo[k * 4 + 0] * xl.x;
                gl.y += wlo[k * 4 + 1] * xl.y;
                gl.z += wlo[k * 4 + 2] * xl.z;
                gl.w += wlo[k * 4 + 3] * xl.w;
                gh.x += whi[k * 4 + 0] * xh.x;
                gh.y += whi[k * 4 + 1] * xh.y;
                gh.z += whi[k * 4 + 2] * xh.z;
                gh.w += whi[k * 4 + 3] * xh.w;
            }
            acc_main[t] = fmaf(d_s0, (gl.x + gl.y) + (gl.z + gl.w), acc_main[t]);
            acc_min[t] = fmaf(dmin_m0, xs_lo_ptr[t * 32], acc_min[t]);
            acc_main[t] = fmaf(d_s1, (gh.x + gh.y) + (gh.z + gh.w), acc_main[t]);
            acc_min[t] = fmaf(dmin_m1, xs_hi_ptr[t * 32], acc_min[t]);
        }
    }
}

template <int KindGu, int T>
__global__ void __launch_bounds__(kThreads, 2) moe_gu_grouped_v4_kernel(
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
    float * sh_xsum = sh_x + T * 512;
    int * sh_tok = reinterpret_cast<int *>(sh_xsum + T * 32);

    const int nb = hidden >> 8;
    const int niter = nb >> 1;
    const int b_group = lir >> 3;
    const int within = lir & 7;
    const int chunk = within >> 1;
    const int half = within & 1;
    const int qs_off = chunk * 32 + half * 16;
    const int xoff = chunk * 64 + half * 16;
    const int loc = b_group * 256 + xoff;
    const int xs_lo = loc >> 4;
    const int xs_hi = (loc + 32) >> 4;
    const uint32_t u1 = 1u << (2 * chunk);
    const uint32_t u2 = 1u << (2 * chunk + 1);

    for (int base = start; base < end; base += T) {
        const int tn = (end - base) < T ? (end - base) : T;
        if (threadIdx.x < tn) sh_tok[threadIdx.x] = assign_token[base + threadIdx.x];
        __syncthreads();

        float g_main[T], g_min[T], u_main[T], u_min[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            g_main[t] = 0.f; g_min[t] = 0.f;
            u_main[t] = 0.f; u_min[t] = 0.f;
        }

        for (int it = 0; it < niter; ++it) {
            const int b = (it << 1) + b_group;
            uint16_t hd_g, hm_g;
            uint32_t swg[3];
            uint4 qvg, qhg;
            if constexpr (KindGu == 1) {
                const BlockQ4K &bg = reinterpret_cast<const BlockQ4K *>(grow)[b];
                __builtin_memcpy(&hd_g, &bg.d, 2);
                __builtin_memcpy(&hm_g, &bg.dmin, 2);
                v4_read_scales12(bg.scales, swg);
                __builtin_memcpy(&qvg, bg.qs + qs_off, sizeof(uint4));
            } else {
                const BlockQ5K &bg = reinterpret_cast<const BlockQ5K *>(grow)[b];
                __builtin_memcpy(&hd_g, &bg.d, 2);
                __builtin_memcpy(&hm_g, &bg.dmin, 2);
                v4_read_scales12(bg.scales, swg);
                __builtin_memcpy(&qvg, bg.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qhg, bg.qh + half * 16, sizeof(uint4));
            }

            v4_stage_x512<T>(x, sh_tok, tn, hidden, it * 512, sh_x);
            __syncthreads();

            const int ngroups = tn * 32;
            for (int idx = static_cast<int>(threadIdx.x); idx < ngroups;
                 idx += static_cast<int>(blockDim.x)) {
                const int t = idx >> 5;
                const int g = idx & 31;
                const float *p = sh_x + t * 512 + g * 16;
                float s = 0.f;
#pragma unroll 4
                for (int k = 0; k < 16; ++k) s += p[k];
                sh_xsum[t * 32 + g] = s;
            }
            __syncthreads();

            const float dg = fp16_to_f32(hd_g);
            const float dgmin = fp16_to_f32(hm_g);
            float sg0, mg0, sg1, mg1;
            v4_scale_min_words(swg, chunk * 2 + 0, sg0, mg0);
            v4_scale_min_words(swg, chunk * 2 + 1, sg1, mg1);

            const uint32_t gq[4] = {qvg.x, qvg.y, qvg.z, qvg.w};
            uint32_t hg[4];
            if constexpr (KindGu == 2) {
                hg[0] = qhg.x; hg[1] = qhg.y; hg[2] = qhg.z; hg[3] = qhg.w;
            } else {
                hg[0] = hg[1] = hg[2] = hg[3] = 0;
            }
            const float *x_lane = sh_x + loc;
            const float *xs_lo_ptr = sh_xsum + xs_lo;
            const float *xs_hi_ptr = sh_xsum + xs_hi;
            float wlo[16], whi[16];
            v4_decode_q_weights<KindGu>(gq, hg, u1, u2, wlo, whi);
            v4_gu_apply_matrix<T>(wlo, whi, x_lane, xs_lo_ptr, xs_hi_ptr,
                                  tn, dg * sg0, dgmin * mg0, dg * sg1,
                                  dgmin * mg1, g_main, g_min);

            // Load the up matrix only after the gate token loop so its raw
            // quant block is not live simultaneously with the gate weights.
            uint16_t hd_u, hm_u;
            uint32_t swu[3];
            uint4 qvu, qhu;
            if constexpr (KindGu == 1) {
                const BlockQ4K &bu = reinterpret_cast<const BlockQ4K *>(urow)[b];
                __builtin_memcpy(&hd_u, &bu.d, 2);
                __builtin_memcpy(&hm_u, &bu.dmin, 2);
                v4_read_scales12(bu.scales, swu);
                __builtin_memcpy(&qvu, bu.qs + qs_off, sizeof(uint4));
            } else {
                const BlockQ5K &bu = reinterpret_cast<const BlockQ5K *>(urow)[b];
                __builtin_memcpy(&hd_u, &bu.d, 2);
                __builtin_memcpy(&hm_u, &bu.dmin, 2);
                v4_read_scales12(bu.scales, swu);
                __builtin_memcpy(&qvu, bu.qs + qs_off, sizeof(uint4));
                __builtin_memcpy(&qhu, bu.qh + half * 16, sizeof(uint4));
            }
            const float du = fp16_to_f32(hd_u);
            const float dumin = fp16_to_f32(hm_u);
            float su0, mu0, su1, mu1;
            v4_scale_min_words(swu, chunk * 2 + 0, su0, mu0);
            v4_scale_min_words(swu, chunk * 2 + 1, su1, mu1);
            const uint32_t uq[4] = {qvu.x, qvu.y, qvu.z, qvu.w};
            uint32_t hu[4];
            if constexpr (KindGu == 2) {
                hu[0] = qhu.x; hu[1] = qhu.y; hu[2] = qhu.z; hu[3] = qhu.w;
            } else {
                hu[0] = hu[1] = hu[2] = hu[3] = 0;
            }
            v4_decode_q_weights<KindGu>(uq, hu, u1, u2, wlo, whi);
            v4_gu_apply_matrix<T>(wlo, whi, x_lane, xs_lo_ptr, xs_hi_ptr,
                                  tn, du * su0, dumin * mu0, du * su1,
                                  dumin * mu1, u_main, u_min);
            __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float gr = warp_allreduce_sum_width(g_main[t] - g_min[t], 16);
                const float ur = warp_allreduce_sum_width(u_main[t] - u_min[t], 16);
                if (lir == 0 && row < ff) {
                    float *hbuf = scratch + static_cast<size_t>(base + t) * ff;
                    hbuf[row] = (gr / (1.0f + expf(-gr))) * ur;
                }
            }
        }
    }
}

// Stage 256 floats per token for the down kernels (batch 4 token loads).
__device__ __forceinline__ void v4_stage_x256_scratch(
    const float * __restrict__ scratch, int base, int tn, int ff, int b,
    float * sh_x) {
    const int e = static_cast<int>(threadIdx.x);
    const size_t row0 = static_cast<size_t>(base) * ff + (b << 8) + e;
    int t = 0;
    for (; t + 4 <= tn; t += 4) {
        const float v0 = scratch[row0 + static_cast<size_t>(t + 0) * ff];
        const float v1 = scratch[row0 + static_cast<size_t>(t + 1) * ff];
        const float v2 = scratch[row0 + static_cast<size_t>(t + 2) * ff];
        const float v3 = scratch[row0 + static_cast<size_t>(t + 3) * ff];
        sh_x[(t + 0) * 256 + e] = v0;
        sh_x[(t + 1) * 256 + e] = v1;
        sh_x[(t + 2) * 256 + e] = v2;
        sh_x[(t + 3) * 256 + e] = v3;
    }
    for (; t < tn; ++t) {
        sh_x[t * 256 + e] = scratch[row0 + static_cast<size_t>(t) * ff];
    }
}

// Down Q5_K: 8 lanes/row, 32 rows/block, exact moe_down_q5_v3_kernel arithmetic.
template <int T>
__device__ __forceinline__ void v4_down_apply_q5(
    const float (&wlo)[16], const float (&whi)[16],
    const float * __restrict__ x_lane,
    const float * __restrict__ xs_lo_ptr,
    const float * __restrict__ xs_hi_ptr,
    int tn,
    float d_s0, float dmin_m0, float d_s1, float dmin_m1,
    float (&acc_main)[T], float (&acc_min)[T]) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t < tn) {
            const float *xb = x_lane + t * 256;
            float4 sl = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 sh = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xl = *reinterpret_cast<const float4 *>(xb + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(xb + 32 + k * 4);
                sl.x += wlo[k * 4 + 0] * xl.x;
                sl.y += wlo[k * 4 + 1] * xl.y;
                sl.z += wlo[k * 4 + 2] * xl.z;
                sl.w += wlo[k * 4 + 3] * xl.w;
                sh.x += whi[k * 4 + 0] * xh.x;
                sh.y += whi[k * 4 + 1] * xh.y;
                sh.z += whi[k * 4 + 2] * xh.z;
                sh.w += whi[k * 4 + 3] * xh.w;
            }
            acc_main[t] = fmaf(d_s0, (sl.x + sl.y) + (sl.z + sl.w), acc_main[t]);
            acc_min[t] = fmaf(dmin_m0, xs_lo_ptr[t * 16], acc_min[t]);
            acc_main[t] = fmaf(d_s1, (sh.x + sh.y) + (sh.z + sh.w), acc_main[t]);
            acc_min[t] = fmaf(dmin_m1, xs_hi_ptr[t * 16], acc_min[t]);
        }
    }
}

// Down Q6_K: 8 lanes/row, 32 rows/block, exact moe_down_q6k_pair_kernel arithmetic.
template <int T>
__device__ __forceinline__ void v4_down_apply_q6(
    const float (&wa)[16], const float (&wb)[16],
    const float * __restrict__ x_lane,
    const float * __restrict__ xs_a_ptr,
    const float * __restrict__ xs_b_ptr,
    int tn,
    float dsc_a, float dsc_b,
    float (&acc_main)[T], float (&acc_min)[T]) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t < tn) {
            const float *xb = x_lane + t * 256;
            float4 pa = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 pb = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xa = *reinterpret_cast<const float4 *>(xb + i * 4);
                const float4 xc = *reinterpret_cast<const float4 *>(xb + 64 + i * 4);
                pa.x += wa[i * 4 + 0] * xa.x;
                pa.y += wa[i * 4 + 1] * xa.y;
                pa.z += wa[i * 4 + 2] * xa.z;
                pa.w += wa[i * 4 + 3] * xa.w;
                pb.x += wb[i * 4 + 0] * xc.x;
                pb.y += wb[i * 4 + 1] * xc.y;
                pb.z += wb[i * 4 + 2] * xc.z;
                pb.w += wb[i * 4 + 3] * xc.w;
            }
            const float sa = (pa.x + pa.y) + (pa.z + pa.w);
            const float sb = (pb.x + pb.y) + (pb.z + pb.w);
            acc_main[t] = fmaf(dsc_a, sa, fmaf(dsc_b, sb, acc_main[t]));
            acc_min[t] = fmaf(dsc_a * 32.f, xs_a_ptr[t * 16],
                              fmaf(dsc_b * 32.f, xs_b_ptr[t * 16], acc_min[t]));
        }
    }
}

template <int KindDown, int T>
__global__ void __launch_bounds__(kThreads, 2) moe_down_grouped_v4_kernel(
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
    float * sh_xsum = sh_x + T * 256;

    const int nb = ff >> 8;
    const int chunk = lir >> 1;
    const int half = lir & 1;
    const int qs_off = chunk * 32 + half * 16;
    const int xoff = chunk * 64 + half * 16;
    const int xs_lo = xoff >> 4;
    const int xs_hi = (xoff + 32) >> 4;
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

    for (int base = start; base < end; base += T) {
        const int tn = (end - base) < T ? (end - base) : T;
        float acc_main[T], acc_min[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc_main[t] = 0.f;
            acc_min[t] = 0.f;
        }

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

            v4_stage_x256_scratch(scratch, base, tn, ff, b, sh_x);
            __syncthreads();

            if constexpr (KindDown == 2) {
                const int ngroups = tn * 16;
                for (int idx = static_cast<int>(threadIdx.x); idx < ngroups;
                     idx += static_cast<int>(blockDim.x)) {
                    const int t = idx >> 4;
                    const int g = idx & 15;
                    const float *p = sh_x + t * 256 + g * 16;
                    float s = 0.f;
#pragma unroll 4
                    for (int k = 0; k < 16; ++k) s += p[k];
                    sh_xsum[t * 16 + g] = s;
                }
            } else {
                const int ngroups = tn * 16;
                for (int idx = static_cast<int>(threadIdx.x); idx < ngroups;
                     idx += static_cast<int>(blockDim.x)) {
                    const int t = idx >> 4;
                    const int g = idx & 15;
                    const float *p = sh_x + t * 256 + g * 16;
                    const float s0 = (p[0] + p[4]) + (p[8] + p[12]);
                    const float s1 = (p[1] + p[5]) + (p[9] + p[13]);
                    const float s2 = (p[2] + p[6]) + (p[10] + p[14]);
                    const float s3 = (p[3] + p[7]) + (p[11] + p[15]);
                    sh_xsum[t * 16 + g] = (s0 + s1) + (s2 + s3);
                }
            }
            __syncthreads();

            if constexpr (KindDown == 2) {
                const float d = fp16_to_f32(hd);
                const float dmin = fp16_to_f32(hm);
                float s0, m0, s1, m1;
                v4_scale_min_words(sw, chunk * 2 + 0, s0, m0);
                v4_scale_min_words(sw, chunk * 2 + 1, s1, m1);
                const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
                float wlo[16], whi[16];
                v4_decode_q_weights<2>(qw, hw, u1, u2, wlo, whi);
                v4_down_apply_q5<T>(wlo, whi, sh_x + xoff, sh_xsum + xs_lo,
                                    sh_xsum + xs_hi, tn, d * s0, dmin * m0,
                                    d * s1, dmin * m1, acc_main, acc_min);
            } else {
                const float d = fp16_to_f32(hd);
                const float dsc_a = d * static_cast<float>(dsc_a_i);
                const float dsc_b = d * static_cast<float>(dsc_b_i);
                const uint32_t lw[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint32_t hwv[4] = {hv.x, hv.y, hv.z, hv.w};
                float wa[16], wb[16];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t l = lw[i], h = hwv[i];
                    const uint32_t qa = (l & 0x0F0F0F0Fu) |
                                        (((h >> shA) & 0x03030303u) << 4);
                    const uint32_t qb = ((l >> 4) & 0x0F0F0F0Fu) |
                                        (((h >> shB) & 0x03030303u) << 4);
                    wa[i * 4 + 0] = static_cast<float>(qa & 0xFFu);
                    wa[i * 4 + 1] = static_cast<float>((qa >> 8) & 0xFFu);
                    wa[i * 4 + 2] = static_cast<float>((qa >> 16) & 0xFFu);
                    wa[i * 4 + 3] = static_cast<float>(qa >> 24);
                    wb[i * 4 + 0] = static_cast<float>(qb & 0xFFu);
                    wb[i * 4 + 1] = static_cast<float>((qb >> 8) & 0xFFu);
                    wb[i * 4 + 2] = static_cast<float>((qb >> 16) & 0xFFu);
                    wb[i * 4 + 3] = static_cast<float>(qb >> 24);
                }
                v4_down_apply_q6<T>(wa, wb, sh_x + x_off6,
                                    sh_xsum + (x_off6 >> 4),
                                    sh_xsum + ((x_off6 + 64) >> 4), tn,
                                    dsc_a, dsc_b, acc_main, acc_min);
            }
            __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float dr = warp_allreduce_sum_width(acc_main[t] - acc_min[t], 8);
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

inline int v4_env_int(const char *name, int def) {
    const char *e = getenv(name);
    if (!e) return def;
    const int v = atoi(e);
    return v > 0 ? v : def;
}

inline int v4_gu_tokens_choice() {
    static const int t = []() -> int {
        const int v = v4_env_int("SI_MOE_V4_T_GU", 8);
        return (v == 12) ? 12 : 8;
    }();
    return t;
}

inline int v4_down_tokens_choice() {
    static const int t = []() -> int {
        const int v = v4_env_int("SI_MOE_V4_T_DN", 12);
        return (v == 16) ? 16 : 12;
    }();
    return t;
}

template <int KindGu, int KindDown, int TGu, int TDn>
inline void launch_v4_t(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                        size_t rb_gu, size_t rb_d, float * assign_out) {
    const size_t gu_lds_floats = static_cast<size_t>(TGu) * (512 + 32) + TGu;
    const size_t gu_lds = ((gu_lds_floats * sizeof(float)) + 15u) & ~size_t(15u);
    const unsigned gu_gx = static_cast<unsigned>((a.ff + 15) / 16);
    const dim3 gg(gu_gx, static_cast<unsigned>(a.n_experts));
    moe_gu_grouped_v4_kernel<KindGu, TGu><<<gg, kThreads, gu_lds, stream>>>(
        static_cast<const uint8_t *>(a.gate_slots),
        static_cast<const uint8_t *>(a.up_slots),
        a.slot_map, a.assign_counts, a.assign_ends, a.x,
        static_cast<float *>(a.scratch), a.assign_token,
        a.n_slots, a.n_experts, a.hidden, a.ff,
        a.slot_stride_gate_up, rb_gu);

    const size_t dn_lds_floats = static_cast<size_t>(TDn) * (256 + 16);
    const size_t dn_lds = ((dn_lds_floats * sizeof(float)) + 15u) & ~size_t(15u);
    const unsigned dn_gx = static_cast<unsigned>((a.hidden + 31) / 32);
    const dim3 dg(dn_gx, static_cast<unsigned>(a.n_experts));
    moe_down_grouped_v4_kernel<KindDown, TDn><<<dg, kThreads, dn_lds, stream>>>(
        static_cast<const uint8_t *>(a.down_slots),
        a.slot_map, a.assign_counts, a.assign_ends, a.token_weights,
        static_cast<const float *>(a.scratch), a.out, assign_out,
        a.assign_token, a.n_slots, a.n_experts, a.hidden, a.ff,
        a.slot_stride_down, rb_d);
}

template <int KindGu, int KindDown, int TGu>
inline void launch_v4_dn(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                         size_t rb_gu, size_t rb_d, float * assign_out) {
    if (v4_down_tokens_choice() == 16) {
        launch_v4_t<KindGu, KindDown, TGu, 16>(stream, a, rb_gu, rb_d, assign_out);
    } else {
        launch_v4_t<KindGu, KindDown, TGu, 12>(stream, a, rb_gu, rb_d, assign_out);
    }
}

template <int KindGu, int KindDown>
inline bool launch_v4_grouped(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                              size_t rb_gu, size_t rb_d, float * assign_out) {
    if constexpr (!((KindGu == 1 || KindGu == 2) &&
                    (KindDown == 2 || KindDown == 3))) {
        (void)stream; (void)a; (void)rb_gu; (void)rb_d; (void)assign_out;
        return false;
    } else {
        if ((a.hidden % 512) != 0 || (a.ff % 256) != 0) return false;
        if (!a.assign_token || !a.assign_counts || !a.assign_ends || !assign_out)
            return false;
        if (v4_gu_tokens_choice() == 12) {
            launch_v4_dn<KindGu, KindDown, 12>(stream, a, rb_gu, rb_d, assign_out);
        } else {
            launch_v4_dn<KindGu, KindDown, 8>(stream, a, rb_gu, rb_d, assign_out);
        }
        return true;
    }
}

// Opt-in: the bitwise-exact grouped kernels measured parity with the V3
// per-assignment path on chunk=128 (moe_group ~213ms vs ~211ms) because the
// extra LDS staging/barriers offset the amortized unpacking, so default stays
// on V3.  Set SI_MOE_GROUPED_V4=1 to enable the grouped path.
inline bool v4_env_enabled(const SiGfxMoeGroupedArgs & a) {
    (void)a;
    const char * v = getenv("SI_MOE_GROUPED_V4");
    return v != nullptr && v[0] == '1';
}

}  // namespace siw1_v4
