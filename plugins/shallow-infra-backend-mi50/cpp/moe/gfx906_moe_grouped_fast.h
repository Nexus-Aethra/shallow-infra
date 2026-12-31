// Shallow Infra gfx906 — factorized LDS-staged MoE gate/up & down GEMV kernels.
//
// Pure operator-level optimization (no routing or precision policy change):
//   - Gate/up supports KindGu in {1 (Q4_K), 2 (Q5_K)} with shared gate/up x loads
//     and joint reduction, 4 rows per warp (16 lanes per row).
//   - Down supports KindDown in {2 (Q5_K), 3 (Q6_K)}; Q6_K uses 4x uint4 vector
//     loads instead of 32 scalar uint16_t loads.
//   - Algebra: sum((d*s - dmin*m) * x) == d*s*sum(q*x) - dmin*m*sum(x).  Integer
//     nibble weights multiply LDS-staged x directly, corrected once per
//     16-element sub-block using LDS-staged 16-element sums of x.
//   - Runtime shapes only: dispatch requires hidden/ff multiples of 256 and LDS
//     under 48 KiB; other types/shapes or SI_MOE_FAST_GEMV=0 use baseline kernels.

#pragma once

#include "moe/gfx906_moe_grouped_abi.h"
#include "moe/gfx906_moe_grouped_helpers.h"
#include "moe/gfx906_moe_grouped_v3.h"
#include "moe/gfx906_moe_grouped_v4.h"
#include "moe/gfx906_moe_grouped_v4s.h"
#include "moe/gfx906_moe_grouped_v4t.h"
#include "moe/gfx906_moe_grouped_v4q.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace siw1_fast {
using namespace siw1;

__device__ __forceinline__ uint32_t byte_at(const uint32_t *w, int idx) {
    return (w[idx >> 2] >> ((idx & 3) << 3)) & 0xFFu;
}

__device__ __forceinline__ void scale_min_words(const uint32_t *w, int j, float &d, float &m) {
    if (j < 4) {
        d = static_cast<float>(byte_at(w, j) & 63u);
        m = static_cast<float>(byte_at(w, j + 4) & 63u);
    } else {
        d = static_cast<float>((byte_at(w, j + 4) & 0xFu) | ((byte_at(w, j - 4) >> 6) << 4));
        m = static_cast<float>((byte_at(w, j + 4) >> 4) | ((byte_at(w, j) >> 6) << 4));
    }
}

__device__ __forceinline__ void load_scale_min(const uint8_t *sp, int j, float &d, float &m) {
    uint32_t w[3];
    w[0] = *reinterpret_cast<const uint32_t *>(sp + 0);
    w[1] = *reinterpret_cast<const uint32_t *>(sp + 4);
    w[2] = *reinterpret_cast<const uint32_t *>(sp + 8);
    scale_min_words(w, j, d, m);
}

template <int Kind, int RPW>
__device__ __forceinline__ void gu_dots_qk(
    const uint8_t *grow, const uint8_t *urow, int nb, int lane_in_row,
    const float * __restrict__ sh_x, const float * __restrict__ sh_xsum,
    float &g_out, float &u_out) {
    constexpr int row_width = 64 / RPW;
    const int b_group = lane_in_row >> 3;
    const int within = lane_in_row & 7;
    const int chunk = within >> 1;
    const int half = within & 1;
    constexpr int b_step = row_width >> 3;

    float g_main = 0.f, g_min = 0.f, u_main = 0.f, u_min = 0.f;
    if constexpr (Kind == 1) {
        const BlockQ4K *gb = reinterpret_cast<const BlockQ4K *>(grow);
        const BlockQ4K *ub = reinterpret_cast<const BlockQ4K *>(urow);
        for (int b = b_group; b < nb; b += b_step) {
            const BlockQ4K &bg = gb[b];
            const BlockQ4K &bu = ub[b];
            const float dg = fp16_to_f32(bg.d), dgmin = fp16_to_f32(bg.dmin);
            const float du = fp16_to_f32(bu.d), dumin = fp16_to_f32(bu.dmin);
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            load_scale_min(bg.scales, chunk * 2 + 0, sg0, mg0);
            load_scale_min(bg.scales, chunk * 2 + 1, sg1, mg1);
            load_scale_min(bu.scales, chunk * 2 + 0, su0, mu0);
            load_scale_min(bu.scales, chunk * 2 + 1, su1, mu1);
            const uint4 qvg = *reinterpret_cast<const uint4 *>(bg.qs + chunk * 32 + half * 16);
            const uint4 qvu = *reinterpret_cast<const uint4 *>(bu.qs + chunk * 32 + half * 16);
            const uint32_t qg[4] = {qvg.x, qvg.y, qvg.z, qvg.w};
            const uint32_t qu[4] = {qvu.x, qvu.y, qvu.z, qvu.w};
            const int bl = b * 256 + chunk * 64 + half * 16;
            const int bh = bl + 32;
            float4 gl = make_float4(0.f,0.f,0.f,0.f), gh = make_float4(0.f,0.f,0.f,0.f);
            float4 ul = make_float4(0.f,0.f,0.f,0.f), uh = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t wg = qg[k], wu = qu[k];
                const float4 xl = *reinterpret_cast<const float4 *>(sh_x + bl + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(sh_x + bh + k * 4);
                gl.x += static_cast<float>(wg & 0xFu) * xl.x;
                gl.y += static_cast<float>((wg >> 8) & 0xFu) * xl.y;
                gl.z += static_cast<float>((wg >> 16) & 0xFu) * xl.z;
                gl.w += static_cast<float>((wg >> 24) & 0xFu) * xl.w;
                gh.x += static_cast<float>((wg >> 4) & 0xFu) * xh.x;
                gh.y += static_cast<float>((wg >> 12) & 0xFu) * xh.y;
                gh.z += static_cast<float>((wg >> 20) & 0xFu) * xh.z;
                gh.w += static_cast<float>(wg >> 28) * xh.w;
                ul.x += static_cast<float>(wu & 0xFu) * xl.x;
                ul.y += static_cast<float>((wu >> 8) & 0xFu) * xl.y;
                ul.z += static_cast<float>((wu >> 16) & 0xFu) * xl.z;
                ul.w += static_cast<float>((wu >> 24) & 0xFu) * xl.w;
                uh.x += static_cast<float>((wu >> 4) & 0xFu) * xh.x;
                uh.y += static_cast<float>((wu >> 12) & 0xFu) * xh.y;
                uh.z += static_cast<float>((wu >> 20) & 0xFu) * xh.z;
                uh.w += static_cast<float>(wu >> 28) * xh.w;
            }
            const float gsl = (gl.x + gl.y) + (gl.z + gl.w), gsh = (gh.x + gh.y) + (gh.z + gh.w);
            const float usl = (ul.x + ul.y) + (ul.z + ul.w), ush = (uh.x + uh.y) + (uh.z + uh.w);
            const float xs0 = sh_xsum[bl >> 4], xs1 = sh_xsum[((bl) + 32) >> 4];
            g_main = fmaf(dg * sg0, gsl, g_main); g_min = fmaf(dgmin * mg0, xs0, g_min);
            g_main = fmaf(dg * sg1, gsh, g_main); g_min = fmaf(dgmin * mg1, xs1, g_min);
            u_main = fmaf(du * su0, usl, u_main); u_min = fmaf(dumin * mu0, xs0, u_min);
            u_main = fmaf(du * su1, ush, u_main); u_min = fmaf(dumin * mu1, xs1, u_min);
        }
        g_out = g_main - g_min;
        u_out = u_main - u_min;
    } else {
        const BlockQ5K *gb = reinterpret_cast<const BlockQ5K *>(grow);
        const BlockQ5K *ub = reinterpret_cast<const BlockQ5K *>(urow);
        const uint32_t u1 = 1u << (2 * chunk), u2 = 1u << (2 * chunk + 1);
        for (int b = b_group; b < nb; b += b_step) {
            const BlockQ5K &bg = gb[b];
            const BlockQ5K &bu = ub[b];
            const float dg = fp16_to_f32(bg.d), dgmin = fp16_to_f32(bg.dmin);
            const float du = fp16_to_f32(bu.d), dumin = fp16_to_f32(bu.dmin);
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            load_scale_min(bg.scales, chunk * 2 + 0, sg0, mg0);
            load_scale_min(bg.scales, chunk * 2 + 1, sg1, mg1);
            load_scale_min(bu.scales, chunk * 2 + 0, su0, mu0);
            load_scale_min(bu.scales, chunk * 2 + 1, su1, mu1);
            const uint4 qvg = *reinterpret_cast<const uint4 *>(bg.qs + chunk * 32 + half * 16);
            const uint4 qvu = *reinterpret_cast<const uint4 *>(bu.qs + chunk * 32 + half * 16);
            const uint4 qhg = *reinterpret_cast<const uint4 *>(bg.qh + half * 16);
            const uint4 qhu = *reinterpret_cast<const uint4 *>(bu.qh + half * 16);
            const uint32_t qg[4] = {qvg.x, qvg.y, qvg.z, qvg.w};
            const uint32_t qu[4] = {qvu.x, qvu.y, qvu.z, qvu.w};
            const uint32_t hg[4] = {qhg.x, qhg.y, qhg.z, qhg.w};
            const uint32_t hu[4] = {qhu.x, qhu.y, qhu.z, qhu.w};
            const int bl = b * 256 + chunk * 64 + half * 16;
            const int bh = bl + 32;
            float4 gl = make_float4(0.f,0.f,0.f,0.f), gh = make_float4(0.f,0.f,0.f,0.f);
            float4 ul = make_float4(0.f,0.f,0.f,0.f), uh = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t wg = qg[k], wu = qu[k], ag = hg[k], au = hu[k];
                const float4 xl = *reinterpret_cast<const float4 *>(sh_x + bl + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(sh_x + bh + k * 4);
                const uint32_t ag0 = ag & 0xFFu, ag1 = (ag >> 8) & 0xFFu, ag2 = (ag >> 16) & 0xFFu, ag3 = ag >> 24;
                const uint32_t au0 = au & 0xFFu, au1 = (au >> 8) & 0xFFu, au2 = (au >> 16) & 0xFFu, au3 = au >> 24;
                gl.x += static_cast<float>((wg & 0xFu) | ((ag0 & u1) ? 16u : 0u)) * xl.x;
                gl.y += static_cast<float>(((wg >> 8) & 0xFu) | ((ag1 & u1) ? 16u : 0u)) * xl.y;
                gl.z += static_cast<float>(((wg >> 16) & 0xFu) | ((ag2 & u1) ? 16u : 0u)) * xl.z;
                gl.w += static_cast<float>(((wg >> 24) & 0xFu) | ((ag3 & u1) ? 16u : 0u)) * xl.w;
                gh.x += static_cast<float>(((wg >> 4) & 0xFu) | ((ag0 & u2) ? 16u : 0u)) * xh.x;
                gh.y += static_cast<float>(((wg >> 12) & 0xFu) | ((ag1 & u2) ? 16u : 0u)) * xh.y;
                gh.z += static_cast<float>(((wg >> 20) & 0xFu) | ((ag2 & u2) ? 16u : 0u)) * xh.z;
                gh.w += static_cast<float>(((wg >> 28) & 0xFu) | ((ag3 & u2) ? 16u : 0u)) * xh.w;
                ul.x += static_cast<float>((wu & 0xFu) | ((au0 & u1) ? 16u : 0u)) * xl.x;
                ul.y += static_cast<float>(((wu >> 8) & 0xFu) | ((au1 & u1) ? 16u : 0u)) * xl.y;
                ul.z += static_cast<float>(((wu >> 16) & 0xFu) | ((au2 & u1) ? 16u : 0u)) * xl.z;
                ul.w += static_cast<float>(((wu >> 24) & 0xFu) | ((au3 & u1) ? 16u : 0u)) * xl.w;
                uh.x += static_cast<float>(((wu >> 4) & 0xFu) | ((au0 & u2) ? 16u : 0u)) * xh.x;
                uh.y += static_cast<float>(((wu >> 12) & 0xFu) | ((au1 & u2) ? 16u : 0u)) * xh.y;
                uh.z += static_cast<float>(((wu >> 20) & 0xFu) | ((au2 & u2) ? 16u : 0u)) * xh.z;
                uh.w += static_cast<float>(((wu >> 28) & 0xFu) | ((au3 & u2) ? 16u : 0u)) * xh.w;
            }
            const float gsl = (gl.x + gl.y) + (gl.z + gl.w), gsh = (gh.x + gh.y) + (gh.z + gh.w);
            const float usl = (ul.x + ul.y) + (ul.z + ul.w), ush = (uh.x + uh.y) + (uh.z + uh.w);
            const float xs0 = sh_xsum[bl >> 4], xs1 = sh_xsum[((bl) + 32) >> 4];
            g_main = fmaf(dg * sg0, gsl, g_main); g_min = fmaf(dgmin * mg0, xs0, g_min);
            g_main = fmaf(dg * sg1, gsh, g_main); g_min = fmaf(dgmin * mg1, xs1, g_min);
            u_main = fmaf(du * su0, usl, u_main); u_min = fmaf(dumin * mu0, xs0, u_min);
            u_main = fmaf(du * su1, ush, u_main); u_min = fmaf(dumin * mu1, xs1, u_min);
        }
        g_out = g_main - g_min;
        u_out = u_main - u_min;
    }
}

template <int Kind, int RPW>
__device__ __forceinline__ float down_dot_qk(
    const uint8_t *drow, int nb, int lane_in_row,
    const float * __restrict__ sh_x, const float * __restrict__ sh_xsum) {
    constexpr int row_width = 64 / RPW;
    const int b_group = lane_in_row >> 3;
    const int within = lane_in_row & 7;
    constexpr int b_step = row_width >> 3;

    if constexpr (Kind == 3) {
        const int half = within >> 2;
        const int quarter = within & 3;
        const int shift = quarter * 2;
        const BlockQ6K *blocks = reinterpret_cast<const BlockQ6K *>(drow);
        float acc = 0.0f;
        for (int b = b_group; b < nb; b += b_step) {
            const BlockQ6K &blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const uint8_t *qlptr = blk.ql + half * 64 + ((quarter & 1) ? 32 : 0);
            const uint8_t *qhptr = blk.qh + half * 32;
            // BlockQ6K size is 210 B (2 B aligned only); memcpy 16 B chunks is
            // UB-free and lowers to a single global_load_dwordx4 on gfx906.
            uint4 qlv0, qlv1, qhv0, qhv1;
            __builtin_memcpy(&qlv0, qlptr, sizeof(uint4));
            __builtin_memcpy(&qlv1, qlptr + 16, sizeof(uint4));
            __builtin_memcpy(&qhv0, qhptr, sizeof(uint4));
            __builtin_memcpy(&qhv1, qhptr + 16, sizeof(uint4));
            const uint32_t qlw[8] = {qlv0.x, qlv0.y, qlv0.z, qlv0.w, qlv1.x, qlv1.y, qlv1.z, qlv1.w};
            const uint32_t qhw[8] = {qhv0.x, qhv0.y, qhv0.z, qhv0.w, qhv1.x, qhv1.y, qhv1.z, qhv1.w};
            const float ds0 = d * static_cast<float>(blk.scales[half * 8 + quarter * 2 + 0]);
            const float ds1 = d * static_cast<float>(blk.scales[half * 8 + quarter * 2 + 1]);
            const int base = b * 256 + half * 128 + quarter * 32;
            float acc_a = 0.f, acc_b = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t l = qlw[k], h = qhw[k];
                const float4 xv = *reinterpret_cast<const float4 *>(sh_x + base + k * 4);
                const float ds = (k < 4) ? ds0 : ds1;
                const uint32_t b0 = l & 0xFFu, b1 = (l >> 8) & 0xFFu;
                const uint32_t b2 = (l >> 16) & 0xFFu, b3 = (l >> 24);
                const uint32_t h0 = h & 0xFFu, h1 = (h >> 8) & 0xFFu;
                const uint32_t h2 = (h >> 16) & 0xFFu, h3 = h >> 24;
                const int n0 = (int)((quarter >= 2 ? (b0 >> 4) : (b0 & 0xFu)) | (((h0 >> shift) & 3u) << 4)) - 32;
                const int n1 = (int)((quarter >= 2 ? (b1 >> 4) : (b1 & 0xFu)) | (((h1 >> shift) & 3u) << 4)) - 32;
                const int n2 = (int)((quarter >= 2 ? (b2 >> 4) : (b2 & 0xFu)) | (((h2 >> shift) & 3u) << 4)) - 32;
                const int n3 = (int)((quarter >= 2 ? (b3 >> 4) : (b3 & 0xFu)) | (((h3 >> shift) & 3u) << 4)) - 32;
                acc_a = fmaf(ds * static_cast<float>(n0), xv.x, acc_a);
                acc_b = fmaf(ds * static_cast<float>(n1), xv.y, acc_b);
                acc_a = fmaf(ds * static_cast<float>(n2), xv.z, acc_a);
                acc_b = fmaf(ds * static_cast<float>(n3), xv.w, acc_b);
            }
            acc += acc_a + acc_b;
        }
        return acc;
    } else {
        const int chunk = within >> 1;
        const int half = within & 1;
        const uint32_t u1 = 1u << (2 * chunk), u2 = 1u << (2 * chunk + 1);
        const BlockQ5K *blocks = reinterpret_cast<const BlockQ5K *>(drow);
        float acc_main = 0.f, acc_min = 0.f;
        for (int b = b_group; b < nb; b += b_step) {
            const BlockQ5K &blk = blocks[b];
            const float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
            float s0, m0, s1, m1;
            load_scale_min(blk.scales, chunk * 2 + 0, s0, m0);
            load_scale_min(blk.scales, chunk * 2 + 1, s1, m1);
            const uint4 qv = *reinterpret_cast<const uint4 *>(blk.qs + chunk * 32 + half * 16);
            const uint4 hv = *reinterpret_cast<const uint4 *>(blk.qh + half * 16);
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
            const int bl = b * 256 + chunk * 64 + half * 16;
            const int bh = bl + 32;
            float4 sl = make_float4(0.f,0.f,0.f,0.f), sh = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w = qw[k], hb = hw[k];
                const float4 xl = *reinterpret_cast<const float4 *>(sh_x + bl + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(sh_x + bh + k * 4);
                const uint32_t h0 = hb & 0xFFu, h1 = (hb >> 8) & 0xFFu;
                const uint32_t h2 = (hb >> 16) & 0xFFu, h3 = hb >> 24;
                sl.x += static_cast<float>((w & 0xFu) | ((h0 & u1) ? 16u : 0u)) * xl.x;
                sl.y += static_cast<float>(((w >> 8) & 0xFu) | ((h1 & u1) ? 16u : 0u)) * xl.y;
                sl.z += static_cast<float>(((w >> 16) & 0xFu) | ((h2 & u1) ? 16u : 0u)) * xl.z;
                sl.w += static_cast<float>(((w >> 24) & 0xFu) | ((h3 & u1) ? 16u : 0u)) * xl.w;
                sh.x += static_cast<float>(((w >> 4) & 0xFu) | ((h0 & u2) ? 16u : 0u)) * xh.x;
                sh.y += static_cast<float>(((w >> 12) & 0xFu) | ((h1 & u2) ? 16u : 0u)) * xh.y;
                sh.z += static_cast<float>(((w >> 20) & 0xFu) | ((h2 & u2) ? 16u : 0u)) * xh.z;
                sh.w += static_cast<float>(((w >> 28) & 0xFu) | ((h3 & u2) ? 16u : 0u)) * xh.w;
            }
            const float sum_l = (sl.x + sl.y) + (sl.z + sl.w);
            const float sum_h = (sh.x + sh.y) + (sh.z + sh.w);
            acc_main = fmaf(d * s0, sum_l, acc_main);
            acc_min = fmaf(dmin * m0, sh_xsum[bl >> 4], acc_min);
            acc_main = fmaf(d * s1, sum_h, acc_main);
            acc_min = fmaf(dmin * m1, sh_xsum[((bl) + 32) >> 4], acc_min);
        }
        return acc_main - acc_min;
    }
}

template <bool NeedSum>
__device__ __forceinline__ void stage_x_lds(const float *vec, int cols, float *sh_x, float *sh_xsum) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    for (int i = tid; i < cols; i += nthreads) sh_x[i] = vec[i];
    if constexpr (NeedSum) {
        __syncthreads();
        const int nsum = cols >> 4;
        for (int j = tid; j < nsum; j += nthreads) {
            float s = 0.f;
#pragma unroll 4
            for (int k = 0; k < 16; ++k) s += sh_x[j * 16 + k];
            sh_xsum[j] = s;
        }
    }
    __syncthreads();
}

template <int KindGu, int RPW>
__global__ void __launch_bounds__(kThreads) moe_gu_v2_kernel(
    const uint8_t * __restrict__ gate_slots, const uint8_t * __restrict__ up_slots,
    const int32_t * __restrict__ slot_map, const int32_t * __restrict__ token_experts,
    const float * __restrict__ x, float * __restrict__ scratch,
    const int32_t * __restrict__ assign_token,
    int top_k, int n_slots, int n_experts, int hidden, int ff, size_t stride_gu, size_t rb_gu) {
    const int assign = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    constexpr int width = 64 / RPW;

    const int expert = token_experts[assign];
    const int slot = (expert >= 0 && expert < n_experts) ? slot_map[expert] : -1;
    if (slot < 0 || slot >= n_slots) return;
    extern __shared__ __align__(16) float sh_x[];
    float *sh_xsum = sh_x + hidden;
    const int tok = assign_token ? assign_token[assign] : (assign / top_k);
    stage_x_lds<true>(x + static_cast<size_t>(tok) * hidden, hidden, sh_x, sh_xsum);

    const uint8_t *grow_base = gate_slots + static_cast<size_t>(slot) * stride_gu;
    const uint8_t *urow_base = up_slots + static_cast<size_t>(slot) * stride_gu;
    float *hbuf = scratch + static_cast<size_t>(assign) * ff;
    const int nb = hidden >> 8;

    const int sub_row = lane / width;
    const int lane_in_row = lane % width;
    const int row = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * RPW + sub_row;
    const int rc = row < ff ? row : ff - 1;
    float g, u;
    gu_dots_qk<KindGu, RPW>(grow_base + static_cast<size_t>(rc) * rb_gu,
                            urow_base + static_cast<size_t>(rc) * rb_gu,
                            nb, lane_in_row, sh_x, sh_xsum, g, u);
    const float gr = warp_allreduce_sum_width(g, width);
    const float ur = warp_allreduce_sum_width(u, width);
    if (lane_in_row == 0 && row < ff) {
        hbuf[row] = (gr / (1.0f + expf(-gr))) * ur;
    }
}

template <int KindDown, int RPW>
__global__ void __launch_bounds__(kThreads) moe_down_v2_kernel(
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map, const int32_t * __restrict__ token_experts,
    const float * __restrict__ token_weights, const float * __restrict__ scratch,
    float * __restrict__ out, float * __restrict__ assign_out,
    const int32_t * __restrict__ assign_token,
    int top_k, int n_slots, int n_experts, int hidden, int ff,
    size_t stride_d, size_t rb_d) {
    const int assign = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    constexpr int width = 64 / RPW;

    const int expert = token_experts[assign];
    const int slot = (expert >= 0 && expert < n_experts) ? slot_map[expert] : -1;
    if (slot < 0 || slot >= n_slots) return;
    const float weight = token_weights[assign];
    const int tok = assign_token ? assign_token[assign] : (assign / top_k);
    float *out_t = out + static_cast<size_t>(tok) * hidden;
    const float *hbuf = scratch + static_cast<size_t>(assign) * ff;

    extern __shared__ __align__(16) float sh_x[];
    float *sh_xsum = sh_x + ff;
    stage_x_lds<KindDown != 3>(hbuf, ff, sh_x, sh_xsum);

    const uint8_t *drow_base = down_slots + static_cast<size_t>(slot) * stride_d;
    const int nb = ff >> 8;
    const int sub_row = lane / width;
    const int lane_in_row = lane % width;
    const int row = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * RPW + sub_row;
    const int rc = row < hidden ? row : hidden - 1;
    const float d = down_dot_qk<KindDown, RPW>(drow_base + static_cast<size_t>(rc) * rb_d, nb, lane_in_row, sh_x, sh_xsum);
    const float dr = warp_allreduce_sum_width(d, width);
    if (lane_in_row == 0 && row < hidden) {
        if (assign_out)
            assign_out[static_cast<size_t>(assign) * hidden + row] = dr * weight;
        else
            atomicAdd(out_t + row, dr * weight);
    }
}



// Q6_K down V2 (pair-factorized, 8 lanes/row): each pair covers 16 low-nibble
// elements and the matching 16 high-nibble elements of the same 16B ql chunk,
// sharing one ql uint4 and one qh uint4 load.  Identity per 16-element group g:
//   sum(d*sc*(q6 - 32)*x) == d*sc*sum(q6*x) - 32*d*sc*sum(x),
// with sum(x) precomputed in LDS sh_xsum.  Pure math rearrangement, no approx.
__device__ __forceinline__ float q6k_pair_down_dot(
    const uint8_t *drow, int nb, int lir,
    const float * __restrict__ sh_x, const float * __restrict__ sh_xsum) {
    const BlockQ6K *blocks = reinterpret_cast<const BlockQ6K *>(drow);
    const int half = lir >> 2;          // lir in 0..7 -> half 0/1
    const int c = lir & 3;              // pair column 0..3
    const int ql_off = half * 64 + c * 16;
    const int qh_off = half * 32 + (c & 1) * 16;
    const int x_off = half * 128 + c * 16;
    const int shA = (c >> 1) * 2, shB = shA + 4;
    const int scA = half * 8 + c, scB = scA + 4;
    float acc_main = 0.f, acc_min = 0.f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ6K &blk = blocks[b];
        const float d = fp16_to_f32(blk.d);
        uint4 qlv, qhv;
        __builtin_memcpy(&qlv, blk.ql + ql_off, sizeof(uint4));
        __builtin_memcpy(&qhv, blk.qh + qh_off, sizeof(uint4));
        const uint32_t lw[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
        const uint32_t hw[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
        float4 pa = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 pb = make_float4(0.f, 0.f, 0.f, 0.f);
        const int xbase = b * 256 + x_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t l = lw[i], h = hw[i];
            const uint32_t qa = (l & 0x0F0F0F0Fu) | (((h >> shA) & 0x03030303u) << 4);
            const uint32_t qb = ((l >> 4) & 0x0F0F0F0Fu) | (((h >> shB) & 0x03030303u) << 4);
            const float4 xa = *reinterpret_cast<const float4 *>(sh_x + xbase + i * 4);
            const float4 xb = *reinterpret_cast<const float4 *>(sh_x + xbase + 64 + i * 4);
            pa.x += static_cast<float>(qa & 0xFFu) * xa.x;
            pa.y += static_cast<float>((qa >> 8) & 0xFFu) * xa.y;
            pa.z += static_cast<float>((qa >> 16) & 0xFFu) * xa.z;
            pa.w += static_cast<float>(qa >> 24) * xa.w;
            pb.x += static_cast<float>(qb & 0xFFu) * xb.x;
            pb.y += static_cast<float>((qb >> 8) & 0xFFu) * xb.y;
            pb.z += static_cast<float>((qb >> 16) & 0xFFu) * xb.z;
            pb.w += static_cast<float>(qb >> 24) * xb.w;
        }
        const float sa = (pa.x + pa.y) + (pa.z + pa.w);
        const float sb = (pb.x + pb.y) + (pb.z + pb.w);
        const float dscA = d * static_cast<float>(blk.scales[scA]);
        const float dscB = d * static_cast<float>(blk.scales[scB]);
        acc_main = fmaf(dscA, sa, fmaf(dscB, sb, acc_main));
        acc_min = fmaf(dscA * 32.f, sh_xsum[(xbase) >> 4],
                       fmaf(dscB * 32.f, sh_xsum[(xbase + 64) >> 4], acc_min));
    }
    return acc_main - acc_min;
}

__global__ __launch_bounds__(kThreads) void moe_down_q6k_pair_kernel(
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map, const int32_t * __restrict__ token_experts,
    const float * __restrict__ token_weights, const float * __restrict__ scratch,
    float * __restrict__ out, float * __restrict__ assign_out,
    const int32_t * __restrict__ assign_token,
    int top_k, int n_slots, int n_experts, int hidden, int ff,
    size_t stride_d, size_t rb_d) {
    const int assign = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int expert = token_experts[assign];
    const int slot = (expert >= 0 && expert < n_experts) ? slot_map[expert] : -1;
    if (slot < 0 || slot >= n_slots) return;

    extern __shared__ __align__(16) float sh_x[];
    float *sh_xsum = sh_x + ff;
    const float *hbuf = scratch + static_cast<size_t>(assign) * ff;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) sh_x[i] = hbuf[i];
    __syncthreads();
    const int nsum = ff >> 4;
    for (int j = threadIdx.x; j < nsum; j += blockDim.x) {
        const float *p = sh_x + j * 16;
        const float s0 = (p[0] + p[4]) + (p[8] + p[12]);
        const float s1 = (p[1] + p[5]) + (p[9] + p[13]);
        const float s2 = (p[2] + p[6]) + (p[10] + p[14]);
        const float s3 = (p[3] + p[7]) + (p[11] + p[15]);
        sh_xsum[j] = (s0 + s1) + (s2 + s3);
    }
    __syncthreads();

    // 8 lanes per row (DW=8), 8 rows per warp -> kWarpsPerBlock*8 rows per block.
    constexpr int width = 8, rpw = 64 / width;
    const int row = static_cast<int>(blockIdx.x) * (kWarpsPerBlock * rpw)
                  + warp_id * rpw + (lane >> 3);
    const int lir = lane & 7;
    const int rc = row < hidden ? row : hidden - 1;
    const uint8_t *drow = down_slots + static_cast<size_t>(slot) * stride_d
                        + static_cast<size_t>(rc) * rb_d;
    const float dval = q6k_pair_down_dot(drow, ff >> 8, lir, sh_x, sh_xsum);
    const float dr = warp_allreduce_sum_width(dval, width);
    if (lir == 0 && row < hidden) {
        const float contrib = dr * token_weights[assign];
        if (assign_out)
            assign_out[static_cast<size_t>(assign) * hidden + row] = contrib;
        else {
            const int tok = assign_token ? assign_token[assign] : (assign / top_k);
            float *out_t = out + static_cast<size_t>(tok) * hidden;
            atomicAdd(out_t + row, contrib);
        }
    }
}

inline bool q6k_pair_env_enabled() {
    static const int enabled = []() -> int {
        const char *v = getenv("SI_MOE_Q6K_PAIR");
        return (v != nullptr && v[0] == '0') ? 0 : 1;
    }();
    return enabled != 0;
}

inline bool fast_pair_env_enabled() {
    static const int enabled = []() -> int {
        const char *v = getenv("SI_MOE_FAST_GEMV");
        return (v != nullptr && v[0] == '0') ? 0 : 1;
    }();
    return enabled != 0;
}

// Expert-segment grouped kernels are opt-in: the chunk-32 per-expert segment
// is short (~2.5 tokens on average), and on gfx906 the register/LDS cost of
// multi-token register tiling outweighed the reduced weight traffic in
// measurements, so the default path stays on the validated V3 kernels.
inline bool grouped_env_enabled() {
    const char *v = getenv("SI_MOE_GROUPED");
    return v != nullptr && v[0] == '1';
}
inline bool grouped_sub_env_enabled(const char *name) {
    const char *v = getenv(name);
    return !(v != nullptr && v[0] == '0');
}

template <int KindGu, int KindDown>
bool launch_fast_pair(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                      size_t rb_gu, size_t rb_d) {
    constexpr bool gu_ok = (KindGu == 1 || KindGu == 2);
    constexpr bool d_ok = (KindDown == 2 || KindDown == 3);
    if constexpr (!(gu_ok && d_ok)) {
        (void)stream; (void)a; (void)rb_gu; (void)rb_d;
        return false;
    } else {
        if (!fast_pair_env_enabled()) return false;
        constexpr size_t kMaxLds = 48u * 1024u;
        if ((a.hidden % 256) != 0 || (a.ff % 256) != 0) return false;
        const bool use_q6k_pair = (KindDown == 3) && q6k_pair_env_enabled() &&
            ((static_cast<size_t>(a.ff) + a.ff / 16) * sizeof(float) <= kMaxLds);
        const size_t gu_lds = (static_cast<size_t>(a.hidden) + a.hidden / 16) * sizeof(float);
        const size_t d_lds = (KindDown == 3 && !use_q6k_pair)
            ? (static_cast<size_t>(a.ff)) * sizeof(float)
            : (static_cast<size_t>(a.ff) + a.ff / 16) * sizeof(float);
        if (gu_lds > kMaxLds || d_lds > kMaxLds) return false;

        // V3 barrier-free kernels (opt-out via SI_MOE_V3_GEMV=0 -> exact V2 path).
        float * assign_out = (a.deterministic && a.assign_out &&
                              a.assign_out_bytes >=
                                  static_cast<size_t>(a.n_tokens) * a.top_k *
                                      a.hidden * sizeof(float))
                                 ? a.assign_out : nullptr;

        constexpr int kRowsPerBlock = kWarpsPerBlock * 4;  // RPW = 4 rows per warp
        const int n_assign = a.n_tokens * a.top_k;

        // Expert-segment grouped path: sorted assignments for one expert are
        // contiguous, so each block reuses every decoded weight block across a
        // tile of T tokens instead of re-decoding per assignment.
        const bool grouped_ok = a.sorted_assign && assign_out &&
                                a.assign_token && a.assign_counts && a.assign_ends;
        if (grouped_ok && siw1_v4q::v4q_enabled(a)) {
            if (siw1_v4q::launch_v4q_grouped<KindGu, KindDown>(
                    stream, a, rb_gu, rb_d, assign_out))
                return true;
        }
        if (grouped_ok && siw1_v4::v4_env_enabled(a)) {
            if (siw1_v4::launch_v4_grouped<KindGu, KindDown>(
                    stream, a, rb_gu, rb_d, assign_out))
                return true;
        }
        if (grouped_ok && siw1_v4t::v4t_enabled(a)) {
            if (siw1_v4t::launch_v4t_grouped<KindGu, KindDown>(
                    stream, a, rb_gu, rb_d, assign_out))
                return true;
        }
        if (grouped_ok && siw1_v4s::v4s_enabled(a)) {
            if (siw1_v4s::launch_v4s_grouped<KindGu, KindDown>(
                    stream, a, rb_gu, rb_d, assign_out))
                return true;
        }
        constexpr int kTGu = 2;
        constexpr int kTDown = 4;
        const size_t gu_lds_g =
            static_cast<size_t>(kTGu) * (a.hidden + a.hidden / 16) * sizeof(float);
        const size_t d_lds_g =
            static_cast<size_t>(kTDown) * (a.ff + a.ff / 16) * sizeof(float);
        const bool do_gu = grouped_ok && grouped_env_enabled() &&
                           grouped_sub_env_enabled("SI_MOE_GROUPED_GU") &&
                           gu_lds_g <= kMaxLds;
        const bool do_down = grouped_ok && grouped_env_enabled() &&
                             grouped_sub_env_enabled("SI_MOE_GROUPED_DOWN") &&
                             d_lds_g <= kMaxLds;
        if (do_gu) {
            const dim3 gg(static_cast<unsigned>((a.ff + kRowsPerBlock - 1) / kRowsPerBlock),
                          static_cast<unsigned>(a.n_experts));
            siw1_v3::moe_gu_grouped_kernel<KindGu, kTGu>
                <<<gg, kThreads, gu_lds_g, stream>>>(
                    static_cast<const uint8_t *>(a.gate_slots),
                    static_cast<const uint8_t *>(a.up_slots),
                    a.slot_map, a.assign_counts, a.assign_ends,
                    a.x, static_cast<float *>(a.scratch), a.assign_token,
                    a.n_slots, a.n_experts, a.hidden, a.ff,
                    a.slot_stride_gate_up, rb_gu);
        }
        if (do_down) {
            constexpr int kRowsDownG = kWarpsPerBlock * 8;  // 8 lanes/row
            const dim3 dg(static_cast<unsigned>((a.hidden + kRowsDownG - 1) / kRowsDownG),
                          static_cast<unsigned>(a.n_experts));
            siw1_v3::moe_down_grouped_kernel<KindDown, kTDown>
                <<<dg, kThreads, d_lds_g, stream>>>(
                    static_cast<const uint8_t *>(a.down_slots), a.slot_map,
                    a.assign_counts, a.assign_ends, a.token_weights,
                    static_cast<const float *>(a.scratch), a.out, assign_out,
                    a.assign_token, a.n_slots, a.n_experts, a.hidden, a.ff,
                    a.slot_stride_down, rb_d);
        }
        if (do_gu && do_down) return true;

        const dim3 gu_grid(static_cast<unsigned>((a.ff + kRowsPerBlock - 1) / kRowsPerBlock),
                           static_cast<unsigned>(n_assign));
        const bool use_v3 = siw1_v3::v3_env_enabled();
        if (use_v3) {
            siw1_v3::moe_gu_v3_kernel<KindGu><<<gu_grid, kThreads, gu_lds, stream>>>(
                static_cast<const uint8_t *>(a.gate_slots),
                static_cast<const uint8_t *>(a.up_slots),
                a.slot_map, a.token_experts, a.x, static_cast<float *>(a.scratch),
                a.sorted_assign ? a.assign_token : nullptr,
                a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                a.slot_stride_gate_up, rb_gu);
        } else {
            moe_gu_v2_kernel<KindGu, 4><<<gu_grid, kThreads, gu_lds, stream>>>(
                static_cast<const uint8_t *>(a.gate_slots),
                static_cast<const uint8_t *>(a.up_slots),
                a.slot_map, a.token_experts, a.x, static_cast<float *>(a.scratch),
                a.sorted_assign ? a.assign_token : nullptr,
                a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                a.slot_stride_gate_up, rb_gu);
        }
        if (use_v3 && KindDown == 2) {
            constexpr int kRowsQ5V3 = kWarpsPerBlock * 8;  // RPW = 8 rows per warp
            const dim3 dq5_grid(static_cast<unsigned>((a.hidden + kRowsQ5V3 - 1) / kRowsQ5V3),
                                static_cast<unsigned>(n_assign));
            siw1_v3::moe_down_q5_v3_kernel<<<dq5_grid, kThreads, d_lds, stream>>>(
                static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts,
                a.token_weights, static_cast<const float *>(a.scratch), a.out, assign_out,
                a.sorted_assign ? a.assign_token : nullptr,
                a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                a.slot_stride_down, rb_d);
            return true;
        }

        if constexpr (KindDown == 3) {
            if (use_q6k_pair) {
                constexpr int kRowsPerBlockQ6 = kWarpsPerBlock * 8;  // 8 rows/warp
                const dim3 d_grid(static_cast<unsigned>((a.hidden + kRowsPerBlockQ6 - 1) / kRowsPerBlockQ6),
                                  static_cast<unsigned>(n_assign));
                moe_down_q6k_pair_kernel<<<d_grid, kThreads, d_lds, stream>>>(
                    static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts,
                    a.token_weights, static_cast<const float *>(a.scratch), a.out, assign_out,
                    a.sorted_assign ? a.assign_token : nullptr,
                    a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                    a.slot_stride_down, rb_d);
                return true;
            }
        }
        const dim3 d_grid(static_cast<unsigned>((a.hidden + kRowsPerBlock - 1) / kRowsPerBlock),
                          static_cast<unsigned>(n_assign));
        moe_down_v2_kernel<KindDown, 4><<<d_grid, kThreads, d_lds, stream>>>(
            static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts,
            a.token_weights, static_cast<const float *>(a.scratch), a.out, assign_out,
            a.sorted_assign ? a.assign_token : nullptr,
            a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
            a.slot_stride_down, rb_d);
        return true;
    }
}

} // namespace siw1_fast
