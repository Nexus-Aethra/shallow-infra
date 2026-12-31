// Shallow Infra gfx906 — V3 batch-loaded MoE GEMV kernels (pure math equivalent to V2).
//
// Optimization over V2:
//   - In V2's inner loop, loads of d/dmin (fp16), 12B scales (3x u32) and qs/qh
//     (uint4) are interleaved with fp16 conversion and scale-unpack arithmetic,
//     splitting HBM fetches into several serialized s_waitcnt waves on in-order
//     GCN wavefronts. V3 issues ALL global loads of a superblock at the very top
//     of the loop body so they share one memory wait and overlap in flight.
//   - Loops stay #pragma unroll 1 (unroll 2 increased VGPR pressure and regressed).
//   - Q5_K down uses RPW=8 (8 lanes/row, b_step=1, full 256-element superblock per
//     8-lane group), which outperforms RPW=4 for nb=ff/256=2.
// LDS staging of x and sh_xsum, factorized algebra, shuffle reduction width for GU,
// slot_map skipping and atomic output combine are unchanged from V2.
#pragma once

#include "moe/gfx906_moe_grouped_abi.h"
#include "moe/gfx906_moe_grouped_helpers.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace siw1_v3 {
using namespace siw1;
__device__ __forceinline__ uint32_t v3_bat(const uint32_t *w, int i) { return (w[i >> 2] >> ((i & 3) << 3)) & 0xFFu; }
__device__ __forceinline__ void scale_min_words(const uint32_t *w, int j, float &d, float &m) {
    if (j < 4) { d = static_cast<float>(v3_bat(w, j) & 63u); m = static_cast<float>(v3_bat(w, j + 4) & 63u); }
    else { d = static_cast<float>((v3_bat(w, j + 4) & 0xFu) | ((v3_bat(w, j - 4) >> 6) << 4)); m = static_cast<float>((v3_bat(w, j + 4) >> 4) | ((v3_bat(w, j) >> 6) << 4)); }
}

inline bool v3_env_enabled() {
    static const int enabled = []() -> int {
        const char *v = getenv("SI_MOE_V3_GEMV");
        return (v != nullptr && v[0] == '0') ? 0 : 1;
    }();
    return enabled != 0;
}

__device__ __forceinline__ void read_scales12(const uint8_t *sp, uint32_t (&w)[3]) {
    w[0] = *reinterpret_cast<const uint32_t *>(sp + 0);
    w[1] = *reinterpret_cast<const uint32_t *>(sp + 4);
    w[2] = *reinterpret_cast<const uint32_t *>(sp + 8);
}

// Gate/up dot for Kind (1=Q4_K, 2=Q5_K), 16 lanes per row (lir in 0..15).
template <int Kind>
__device__ __forceinline__ void gu_dot_batch_v3(
    const uint8_t *grow, const uint8_t *urow, int nb, int lir,
    const float * __restrict__ sh_x, const float * __restrict__ sh_xsum,
    float &g_out, float &u_out) {
    const int b_group = lir >> 3;
    const int chunk = (lir & 7) >> 1;
    const int half = lir & 1;
    const int qs_off = chunk * 32 + half * 16;
    const int xoff = chunk * 64 + half * 16;
    float g_main = 0.f, g_min = 0.f, u_main = 0.f, u_min = 0.f;

    if constexpr (Kind == 1) {
        const BlockQ4K *gb = reinterpret_cast<const BlockQ4K *>(grow);
        const BlockQ4K *ub = reinterpret_cast<const BlockQ4K *>(urow);
#pragma unroll 1
        for (int b = b_group; b < nb; b += 2) {
            // Issue every global load for this iteration up front.
            uint16_t hd_g, hm_g, hd_u, hm_u;
            __builtin_memcpy(&hd_g, &gb[b].d, 2);
            __builtin_memcpy(&hm_g, &gb[b].dmin, 2);
            __builtin_memcpy(&hd_u, &ub[b].d, 2);
            __builtin_memcpy(&hm_u, &ub[b].dmin, 2);
            uint32_t swg[3], swu[3];
            read_scales12(gb[b].scales, swg);
            read_scales12(ub[b].scales, swu);
            uint4 qvg, qvu;
            __builtin_memcpy(&qvg, gb[b].qs + qs_off, sizeof(uint4));
            __builtin_memcpy(&qvu, ub[b].qs + qs_off, sizeof(uint4));

            const float dg = fp16_to_f32(hd_g), dgmin = fp16_to_f32(hm_g);
            const float du = fp16_to_f32(hd_u), dumin = fp16_to_f32(hm_u);
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            scale_min_words(swg, chunk * 2 + 0, sg0, mg0);
            scale_min_words(swg, chunk * 2 + 1, sg1, mg1);
            scale_min_words(swu, chunk * 2 + 0, su0, mu0);
            scale_min_words(swu, chunk * 2 + 1, su1, mu1);
            const uint32_t qg[4] = {qvg.x, qvg.y, qvg.z, qvg.w};
            const uint32_t qu[4] = {qvu.x, qvu.y, qvu.z, qvu.w};
            const int bl = b * 256 + xoff, bh = bl + 32;
            float4 gl = make_float4(0.f,0.f,0.f,0.f), gh = make_float4(0.f,0.f,0.f,0.f);
            float4 ul = make_float4(0.f,0.f,0.f,0.f), uh = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w1 = qg[k], w2 = qu[k];
                const float4 xl = *reinterpret_cast<const float4 *>(sh_x + bl + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(sh_x + bh + k * 4);
                gl.x += static_cast<float>(w1 & 0xFu) * xl.x;
                gl.y += static_cast<float>((w1 >> 8) & 0xFu) * xl.y;
                gl.z += static_cast<float>((w1 >> 16) & 0xFu) * xl.z;
                gl.w += static_cast<float>((w1 >> 24) & 0xFu) * xl.w;
                gh.x += static_cast<float>((w1 >> 4) & 0xFu) * xh.x;
                gh.y += static_cast<float>((w1 >> 12) & 0xFu) * xh.y;
                gh.z += static_cast<float>((w1 >> 20) & 0xFu) * xh.z;
                gh.w += static_cast<float>(w1 >> 28) * xh.w;
                ul.x += static_cast<float>(w2 & 0xFu) * xl.x;
                ul.y += static_cast<float>((w2 >> 8) & 0xFu) * xl.y;
                ul.z += static_cast<float>((w2 >> 16) & 0xFu) * xl.z;
                ul.w += static_cast<float>((w2 >> 24) & 0xFu) * xl.w;
                uh.x += static_cast<float>((w2 >> 4) & 0xFu) * xh.x;
                uh.y += static_cast<float>((w2 >> 12) & 0xFu) * xh.y;
                uh.z += static_cast<float>((w2 >> 20) & 0xFu) * xh.z;
                uh.w += static_cast<float>(w2 >> 28) * xh.w;
            }
            g_main = fmaf(dg * sg0, (gl.x + gl.y) + (gl.z + gl.w), g_main);
            g_min = fmaf(dgmin * mg0, sh_xsum[bl >> 4], g_min);
            g_main = fmaf(dg * sg1, (gh.x + gh.y) + (gh.z + gh.w), g_main);
            g_min = fmaf(dgmin * mg1, sh_xsum[bh >> 4], g_min);
            u_main = fmaf(du * su0, (ul.x + ul.y) + (ul.z + ul.w), u_main);
            u_min = fmaf(dumin * mu0, sh_xsum[bl >> 4], u_min);
            u_main = fmaf(du * su1, (uh.x + uh.y) + (uh.z + uh.w), u_main);
            u_min = fmaf(dumin * mu1, sh_xsum[bh >> 4], u_min);
        }
        g_out = g_main - g_min;
        u_out = u_main - u_min;
    } else {
        const BlockQ5K *gb = reinterpret_cast<const BlockQ5K *>(grow);
        const BlockQ5K *ub = reinterpret_cast<const BlockQ5K *>(urow);
        const uint32_t u1 = 1u << (2 * chunk), u2 = 1u << (2 * chunk + 1);
#pragma unroll 1
        for (int b = b_group; b < nb; b += 2) {
            uint16_t hd_g, hm_g, hd_u, hm_u;
            __builtin_memcpy(&hd_g, &gb[b].d, 2);
            __builtin_memcpy(&hm_g, &gb[b].dmin, 2);
            __builtin_memcpy(&hd_u, &ub[b].d, 2);
            __builtin_memcpy(&hm_u, &ub[b].dmin, 2);
            uint32_t swg[3], swu[3];
            read_scales12(gb[b].scales, swg);
            read_scales12(ub[b].scales, swu);
            uint4 qvg, qvu, qhg, qhu;
            __builtin_memcpy(&qvg, gb[b].qs + qs_off, sizeof(uint4));
            __builtin_memcpy(&qvu, ub[b].qs + qs_off, sizeof(uint4));
            __builtin_memcpy(&qhg, gb[b].qh + half * 16, sizeof(uint4));
            __builtin_memcpy(&qhu, ub[b].qh + half * 16, sizeof(uint4));

            const float dg = fp16_to_f32(hd_g), dgmin = fp16_to_f32(hm_g);
            const float du = fp16_to_f32(hd_u), dumin = fp16_to_f32(hm_u);
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            scale_min_words(swg, chunk * 2 + 0, sg0, mg0);
            scale_min_words(swg, chunk * 2 + 1, sg1, mg1);
            scale_min_words(swu, chunk * 2 + 0, su0, mu0);
            scale_min_words(swu, chunk * 2 + 1, su1, mu1);
            const uint32_t qg[4] = {qvg.x, qvg.y, qvg.z, qvg.w};
            const uint32_t qu[4] = {qvu.x, qvu.y, qvu.z, qvu.w};
            const uint32_t hg[4] = {qhg.x, qhg.y, qhg.z, qhg.w};
            const uint32_t hu[4] = {qhu.x, qhu.y, qhu.z, qhu.w};
            const int bl = b * 256 + xoff, bh = bl + 32;
            float4 gl = make_float4(0.f,0.f,0.f,0.f), gh = make_float4(0.f,0.f,0.f,0.f);
            float4 ul = make_float4(0.f,0.f,0.f,0.f), uh = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w1 = qg[k], w2 = qu[k], ag = hg[k], au = hu[k];
                const float4 xl = *reinterpret_cast<const float4 *>(sh_x + bl + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(sh_x + bh + k * 4);
                const uint32_t a0 = ag & 0xFFu, a1 = (ag >> 8) & 0xFFu, a2 = (ag >> 16) & 0xFFu, a3 = ag >> 24;
                const uint32_t b0 = au & 0xFFu, b1 = (au >> 8) & 0xFFu, b2 = (au >> 16) & 0xFFu, b3 = au >> 24;
                gl.x += static_cast<float>((w1 & 0xFu) | ((a0 & u1) ? 16u : 0u)) * xl.x;
                gl.y += static_cast<float>(((w1 >> 8) & 0xFu) | ((a1 & u1) ? 16u : 0u)) * xl.y;
                gl.z += static_cast<float>(((w1 >> 16) & 0xFu) | ((a2 & u1) ? 16u : 0u)) * xl.z;
                gl.w += static_cast<float>(((w1 >> 24) & 0xFu) | ((a3 & u1) ? 16u : 0u)) * xl.w;
                gh.x += static_cast<float>(((w1 >> 4) & 0xFu) | ((a0 & u2) ? 16u : 0u)) * xh.x;
                gh.y += static_cast<float>(((w1 >> 12) & 0xFu) | ((a1 & u2) ? 16u : 0u)) * xh.y;
                gh.z += static_cast<float>(((w1 >> 20) & 0xFu) | ((a2 & u2) ? 16u : 0u)) * xh.z;
                gh.w += static_cast<float>(((w1 >> 28) & 0xFu) | ((a3 & u2) ? 16u : 0u)) * xh.w;
                ul.x += static_cast<float>((w2 & 0xFu) | ((b0 & u1) ? 16u : 0u)) * xl.x;
                ul.y += static_cast<float>(((w2 >> 8) & 0xFu) | ((b1 & u1) ? 16u : 0u)) * xl.y;
                ul.z += static_cast<float>(((w2 >> 16) & 0xFu) | ((b2 & u1) ? 16u : 0u)) * xl.z;
                ul.w += static_cast<float>(((w2 >> 24) & 0xFu) | ((b3 & u1) ? 16u : 0u)) * xl.w;
                uh.x += static_cast<float>(((w2 >> 4) & 0xFu) | ((b0 & u2) ? 16u : 0u)) * xh.x;
                uh.y += static_cast<float>(((w2 >> 12) & 0xFu) | ((b1 & u2) ? 16u : 0u)) * xh.y;
                uh.z += static_cast<float>(((w2 >> 20) & 0xFu) | ((b2 & u2) ? 16u : 0u)) * xh.z;
                uh.w += static_cast<float>(((w2 >> 28) & 0xFu) | ((b3 & u2) ? 16u : 0u)) * xh.w;
            }
            g_main = fmaf(dg * sg0, (gl.x + gl.y) + (gl.z + gl.w), g_main);
            g_min = fmaf(dgmin * mg0, sh_xsum[bl >> 4], g_min);
            g_main = fmaf(dg * sg1, (gh.x + gh.y) + (gh.z + gh.w), g_main);
            g_min = fmaf(dgmin * mg1, sh_xsum[bh >> 4], g_min);
            u_main = fmaf(du * su0, (ul.x + ul.y) + (ul.z + ul.w), u_main);
            u_min = fmaf(dumin * mu0, sh_xsum[bl >> 4], u_min);
            u_main = fmaf(du * su1, (uh.x + uh.y) + (uh.z + uh.w), u_main);
            u_min = fmaf(dumin * mu1, sh_xsum[bh >> 4], u_min);
        }
        g_out = g_main - g_min;
        u_out = u_main - u_min;
    }
}

template <int KindGu>
__global__ void __launch_bounds__(kThreads) moe_gu_v3_kernel(
    const uint8_t * __restrict__ gate_slots, const uint8_t * __restrict__ up_slots,
    const int32_t * __restrict__ slot_map, const int32_t * __restrict__ token_experts,
    const float * __restrict__ x, float * __restrict__ scratch,
    const int32_t * __restrict__ assign_token,
    int top_k, int n_slots, int n_experts, int hidden, int ff, size_t stride_gu, size_t rb_gu) {
    const int assign = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int expert = token_experts[assign];
    const int slot = (expert >= 0 && expert < n_experts) ? slot_map[expert] : -1;
    if (slot < 0 || slot >= n_slots) return;
    extern __shared__ __align__(16) float sh_x[];
    float *sh_xsum = sh_x + hidden;
    const int tok = assign_token ? assign_token[assign] : (assign / top_k);
    const float *src = x + static_cast<size_t>(tok) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) sh_x[i] = src[i];
    __syncthreads();
    const int nsum = hidden >> 4;
    for (int j = threadIdx.x; j < nsum; j += blockDim.x) {
        float s = 0.f;
#pragma unroll 4
        for (int k = 0; k < 16; ++k) s += sh_x[j * 16 + k];
        sh_xsum[j] = s;
    }
    __syncthreads();

    const uint8_t *gb = gate_slots + static_cast<size_t>(slot) * stride_gu;
    const uint8_t *ub = up_slots + static_cast<size_t>(slot) * stride_gu;
    float *hbuf = scratch + static_cast<size_t>(assign) * ff;
    const int row = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 4 + (lane >> 4);
    const int lir = lane & 15;
    const int rc = row < ff ? row : ff - 1;
    float g, u;
    gu_dot_batch_v3<KindGu>(gb + static_cast<size_t>(rc) * rb_gu,
                            ub + static_cast<size_t>(rc) * rb_gu,
                            hidden >> 8, lir, sh_x, sh_xsum, g, u);
    const float gr = warp_allreduce_sum_width(g, 16);
    const float ur = warp_allreduce_sum_width(u, 16);
    if (lir == 0 && row < ff) hbuf[row] = (gr / (1.0f + expf(-gr))) * ur;
}

// Q5_K down with RPW=8 (width=8, b_step=1): batch-loaded loop.
__global__ void __launch_bounds__(kThreads) moe_down_q5_v3_kernel(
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
    const float weight = token_weights[assign];
    const int tok = assign_token ? assign_token[assign] : (assign / top_k);
    float *out_t = out + static_cast<size_t>(tok) * hidden;
    const float *hbuf = scratch + static_cast<size_t>(assign) * ff;
    extern __shared__ __align__(16) float sh_x[];
    float *sh_xsum = sh_x + ff;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) sh_x[i] = hbuf[i];
    __syncthreads();
    for (int j = threadIdx.x; j < (ff >> 4); j += blockDim.x) {
        float s = 0.f;
#pragma unroll 4
        for (int k = 0; k < 16; ++k) s += sh_x[j * 16 + k];
        sh_xsum[j] = s;
    }
    __syncthreads();

    constexpr int width = 8;
    const int row = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 8 + (lane >> 3);
    const int lir = lane & 7;               // within = lir (0..7), b_group = 0
    const int chunk = lir >> 1, half = lir & 1;
    const int xoff = chunk * 64 + half * 16, qs_off = chunk * 32 + half * 16;
    const uint32_t u1 = 1u << (2 * chunk), u2 = 1u << (2 * chunk + 1);
    const int rc = row < hidden ? row : hidden - 1;
    const BlockQ5K *blocks = reinterpret_cast<const BlockQ5K *>(
        down_slots + static_cast<size_t>(slot) * stride_d + static_cast<size_t>(rc) * rb_d);
    const int nb = ff >> 8;
    float acc_main = 0.f, acc_min = 0.f;
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        uint16_t hd, hm;
        __builtin_memcpy(&hd, &blocks[b].d, 2);
        __builtin_memcpy(&hm, &blocks[b].dmin, 2);
        uint32_t sw[3];
        read_scales12(blocks[b].scales, sw);
        uint4 qv, hv;
        __builtin_memcpy(&qv, blocks[b].qs + qs_off, sizeof(uint4));
        __builtin_memcpy(&hv, blocks[b].qh + half * 16, sizeof(uint4));

        const float d = fp16_to_f32(hd), dmin = fp16_to_f32(hm);
        float s0, m0, s1, m1;
        scale_min_words(sw, chunk * 2 + 0, s0, m0);
        scale_min_words(sw, chunk * 2 + 1, s1, m1);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
        const int bl = b * 256 + xoff, bh = bl + 32;
        float4 sl = make_float4(0.f,0.f,0.f,0.f), sh = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = qw[k], hb = hw[k];
            const float4 xl = *reinterpret_cast<const float4 *>(sh_x + bl + k * 4);
            const float4 xh = *reinterpret_cast<const float4 *>(sh_x + bh + k * 4);
            const uint32_t h0 = hb & 0xFFu, h1 = (hb >> 8) & 0xFFu, h2 = (hb >> 16) & 0xFFu, h3 = hb >> 24;
            sl.x += static_cast<float>((w & 0xFu) | ((h0 & u1) ? 16u : 0u)) * xl.x;
            sl.y += static_cast<float>(((w >> 8) & 0xFu) | ((h1 & u1) ? 16u : 0u)) * xl.y;
            sl.z += static_cast<float>(((w >> 16) & 0xFu) | ((h2 & u1) ? 16u : 0u)) * xl.z;
            sl.w += static_cast<float>(((w >> 24) & 0xFu) | ((h3 & u1) ? 16u : 0u)) * xl.w;
            sh.x += static_cast<float>(((w >> 4) & 0xFu) | ((h0 & u2) ? 16u : 0u)) * xh.x;
            sh.y += static_cast<float>(((w >> 12) & 0xFu) | ((h1 & u2) ? 16u : 0u)) * xh.y;
            sh.z += static_cast<float>(((w >> 20) & 0xFu) | ((h2 & u2) ? 16u : 0u)) * xh.z;
            sh.w += static_cast<float>(((w >> 28) & 0xFu) | ((h3 & u2) ? 16u : 0u)) * xh.w;
        }
        acc_main = fmaf(d * s0, (sl.x + sl.y) + (sl.z + sl.w), acc_main);
        acc_min = fmaf(dmin * m0, sh_xsum[bl >> 4], acc_min);
        acc_main = fmaf(d * s1, (sh.x + sh.y) + (sh.z + sh.w), acc_main);
        acc_min = fmaf(dmin * m1, sh_xsum[bh >> 4], acc_min);
    }
    const float dr = warp_allreduce_sum_width(acc_main - acc_min, width);
    if (lir == 0 && row < hidden) {
        if (assign_out)
            assign_out[static_cast<size_t>(assign) * hidden + row] = dr * weight;
        else
            atomicAdd(out_t + row, dr * weight);
    }
}

// ---------------------------------------------------------------------------
// Expert-segment grouped kernels (multi-token weight reuse).
//
// Sorted assignments for one expert occupy a contiguous range
// [assign_ends[e] - assign_counts[e], assign_ends[e]).  A block owns a tile of
// output rows for one expert and processes that segment in tiles of T tokens:
// each decoded weight block is multiplied against all T token activations in
// registers, so quantized weights are fetched/unpacked once per tile instead
// of once per assignment, while every assignment still gets its own row dot
// and deterministic per-sorted-position output.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void unpack_q4_word(
    uint32_t w, float &l0, float &l1, float &l2, float &l3,
    float &h0, float &h1, float &h2, float &h3) {
    l0 = static_cast<float>(w & 0xFu);
    l1 = static_cast<float>((w >> 8) & 0xFu);
    l2 = static_cast<float>((w >> 16) & 0xFu);
    l3 = static_cast<float>((w >> 24) & 0xFu);
    h0 = static_cast<float>((w >> 4) & 0xFu);
    h1 = static_cast<float>((w >> 12) & 0xFu);
    h2 = static_cast<float>((w >> 20) & 0xFu);
    h3 = static_cast<float>(w >> 28);
}

__device__ __forceinline__ void unpack_q5_word(
    uint32_t w, uint32_t hw, uint32_t u1, uint32_t u2,
    float &l0, float &l1, float &l2, float &l3,
    float &h0, float &h1, float &h2, float &h3) {
    const uint32_t a0 = hw & 0xFFu, a1 = (hw >> 8) & 0xFFu;
    const uint32_t a2 = (hw >> 16) & 0xFFu, a3 = hw >> 24;
    l0 = static_cast<float>((w & 0xFu) | ((a0 & u1) ? 16u : 0u));
    l1 = static_cast<float>(((w >> 8) & 0xFu) | ((a1 & u1) ? 16u : 0u));
    l2 = static_cast<float>(((w >> 16) & 0xFu) | ((a2 & u1) ? 16u : 0u));
    l3 = static_cast<float>(((w >> 24) & 0xFu) | ((a3 & u1) ? 16u : 0u));
    h0 = static_cast<float>(((w >> 4) & 0xFu) | ((a0 & u2) ? 16u : 0u));
    h1 = static_cast<float>(((w >> 12) & 0xFu) | ((a1 & u2) ? 16u : 0u));
    h2 = static_cast<float>(((w >> 20) & 0xFu) | ((a2 & u2) ? 16u : 0u));
    h3 = static_cast<float>(((w >> 28) & 0xFu) | ((a3 & u2) ? 16u : 0u));
}

// Combined gate/up row dot over a fixed pair of tokens.  The gate weight
// nibbles are unpacked and applied first, then the same float registers are
// reused for the up weights, keeping VGPR pressure close to the single-token
// kernel while sharing every weight load across both tokens.
template <int Kind>
__device__ __forceinline__ void gu_pair2_dots(
    const uint8_t *grow, const uint8_t *urow, int nb, int lir,
    const float * __restrict__ sh_x, const float * __restrict__ sh_xsum,
    float (&g_out)[2], float (&u_out)[2]) {
    const int b_group = lir >> 3;
    const int chunk = (lir & 7) >> 1;
    const int half = lir & 1;
    const int qs_off = chunk * 32 + half * 16;
    const int xoff = chunk * 64 + half * 16;
    const int x_stride = nb * 256;
    const int xs_stride = nb * 16;

    float g_main0 = 0.f, g_main1 = 0.f, g_min0 = 0.f, g_min1 = 0.f;
    float u_main0 = 0.f, u_main1 = 0.f, u_min0 = 0.f, u_min1 = 0.f;

    if constexpr (Kind == 1) {
        const BlockQ4K *gb = reinterpret_cast<const BlockQ4K *>(grow);
        const BlockQ4K *ub = reinterpret_cast<const BlockQ4K *>(urow);
#pragma unroll 1
        for (int b = b_group; b < nb; b += 2) {
            uint16_t hd_g, hm_g, hd_u, hm_u;
            __builtin_memcpy(&hd_g, &gb[b].d, 2);
            __builtin_memcpy(&hm_g, &gb[b].dmin, 2);
            __builtin_memcpy(&hd_u, &ub[b].d, 2);
            __builtin_memcpy(&hm_u, &ub[b].dmin, 2);
            uint32_t swg[3], swu[3];
            read_scales12(gb[b].scales, swg);
            read_scales12(ub[b].scales, swu);
            const float dg = fp16_to_f32(hd_g), dgmin = fp16_to_f32(hm_g);
            const float du = fp16_to_f32(hd_u), dumin = fp16_to_f32(hm_u);
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            scale_min_words(swg, chunk * 2 + 0, sg0, mg0);
            scale_min_words(swg, chunk * 2 + 1, sg1, mg1);
            scale_min_words(swu, chunk * 2 + 0, su0, mu0);
            scale_min_words(swu, chunk * 2 + 1, su1, mu1);
            float gl0 = 0.f, gl1 = 0.f, gh0 = 0.f, gh1 = 0.f;
            float ul0 = 0.f, ul1 = 0.f, uh0 = 0.f, uh1 = 0.f;
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int xbl = b * 256 + xoff + k * 4;
                const float *xb0 = sh_x, *xb1 = sh_x + x_stride;
                const float4 xl0 = *reinterpret_cast<const float4 *>(xb0 + xbl);
                const float4 xh0 = *reinterpret_cast<const float4 *>(xb0 + xbl + 32);
                const float4 xl1 = *reinterpret_cast<const float4 *>(xb1 + xbl);
                const float4 xh1 = *reinterpret_cast<const float4 *>(xb1 + xbl + 32);
                const int qoff = qs_off + k * 4;
                float w0, w1, w2, w3, w4, w5, w6, w7;
                __builtin_memcpy(&swg[0], gb[b].qs + qoff, 4);
                unpack_q4_word(swg[0], w0, w1, w2, w3, w4, w5, w6, w7);
                gl0 += (w0 * xl0.x + w1 * xl0.y) + (w2 * xl0.z + w3 * xl0.w);
                gh0 += (w4 * xh0.x + w5 * xh0.y) + (w6 * xh0.z + w7 * xh0.w);
                gl1 += (w0 * xl1.x + w1 * xl1.y) + (w2 * xl1.z + w3 * xl1.w);
                gh1 += (w4 * xh1.x + w5 * xh1.y) + (w6 * xh1.z + w7 * xh1.w);
                __builtin_memcpy(&swu[0], ub[b].qs + qoff, 4);
                unpack_q4_word(swu[0], w0, w1, w2, w3, w4, w5, w6, w7);
                ul0 += (w0 * xl0.x + w1 * xl0.y) + (w2 * xl0.z + w3 * xl0.w);
                uh0 += (w4 * xh0.x + w5 * xh0.y) + (w6 * xh0.z + w7 * xh0.w);
                ul1 += (w0 * xl1.x + w1 * xl1.y) + (w2 * xl1.z + w3 * xl1.w);
                uh1 += (w4 * xh1.x + w5 * xh1.y) + (w6 * xh1.z + w7 * xh1.w);
            }
            const int bl0 = b * 256 + xoff, bh0 = bl0 + 32;
            const float *xs0 = sh_xsum, *xs1 = sh_xsum + xs_stride;
            const float xsb0 = xs0[bl0 >> 4], xsb1 = xs1[bl0 >> 4];
            const float xsh0 = xs0[bh0 >> 4], xsh1 = xs1[bh0 >> 4];
            g_main0 = fmaf(dg * sg0, gl0, g_main0);
            g_min0 = fmaf(dgmin * mg0, xsb0, g_min0);
            g_main0 = fmaf(dg * sg1, gh0, g_main0);
            g_min0 = fmaf(dgmin * mg1, xsh0, g_min0);
            g_main1 = fmaf(dg * sg0, gl1, g_main1);
            g_min1 = fmaf(dgmin * mg0, xsb1, g_min1);
            g_main1 = fmaf(dg * sg1, gh1, g_main1);
            g_min1 = fmaf(dgmin * mg1, xsh1, g_min1);
            u_main0 = fmaf(du * su0, ul0, u_main0);
            u_min0 = fmaf(dumin * mu0, xsb0, u_min0);
            u_main0 = fmaf(du * su1, uh0, u_main0);
            u_min0 = fmaf(dumin * mu1, xsh0, u_min0);
            u_main1 = fmaf(du * su0, ul1, u_main1);
            u_min1 = fmaf(dumin * mu0, xsb1, u_min1);
            u_main1 = fmaf(du * su1, uh1, u_main1);
            u_min1 = fmaf(dumin * mu1, xsh1, u_min1);
        }
    } else {
        const BlockQ5K *gb = reinterpret_cast<const BlockQ5K *>(grow);
        const BlockQ5K *ub = reinterpret_cast<const BlockQ5K *>(urow);
        const uint32_t u1 = 1u << (2 * chunk), u2 = 1u << (2 * chunk + 1);
#pragma unroll 1
        for (int b = b_group; b < nb; b += 2) {
            uint16_t hd_g, hm_g, hd_u, hm_u;
            __builtin_memcpy(&hd_g, &gb[b].d, 2);
            __builtin_memcpy(&hm_g, &gb[b].dmin, 2);
            __builtin_memcpy(&hd_u, &ub[b].d, 2);
            __builtin_memcpy(&hm_u, &ub[b].dmin, 2);
            uint32_t swg[3], swu[3];
            read_scales12(gb[b].scales, swg);
            read_scales12(ub[b].scales, swu);
            const float dg = fp16_to_f32(hd_g), dgmin = fp16_to_f32(hm_g);
            const float du = fp16_to_f32(hd_u), dumin = fp16_to_f32(hm_u);
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            scale_min_words(swg, chunk * 2 + 0, sg0, mg0);
            scale_min_words(swg, chunk * 2 + 1, sg1, mg1);
            scale_min_words(swu, chunk * 2 + 0, su0, mu0);
            scale_min_words(swu, chunk * 2 + 1, su1, mu1);
            float gl0 = 0.f, gl1 = 0.f, gh0 = 0.f, gh1 = 0.f;
            float ul0 = 0.f, ul1 = 0.f, uh0 = 0.f, uh1 = 0.f;
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int xbl = b * 256 + xoff + k * 4;
                const float *xb0 = sh_x, *xb1 = sh_x + x_stride;
                const float4 xl0 = *reinterpret_cast<const float4 *>(xb0 + xbl);
                const float4 xh0 = *reinterpret_cast<const float4 *>(xb0 + xbl + 32);
                const float4 xl1 = *reinterpret_cast<const float4 *>(xb1 + xbl);
                const float4 xh1 = *reinterpret_cast<const float4 *>(xb1 + xbl + 32);
                const int qoff = qs_off + k * 4;
                float w0, w1, w2, w3, w4, w5, w6, w7;
                __builtin_memcpy(&swg[0], gb[b].qs + qoff, 4);
                __builtin_memcpy(&swg[1], gb[b].qh + half * 16 + k * 4, 4);
                unpack_q5_word(swg[0], swg[1], u1, u2, w0, w1, w2, w3, w4, w5, w6, w7);
                gl0 += (w0 * xl0.x + w1 * xl0.y) + (w2 * xl0.z + w3 * xl0.w);
                gh0 += (w4 * xh0.x + w5 * xh0.y) + (w6 * xh0.z + w7 * xh0.w);
                gl1 += (w0 * xl1.x + w1 * xl1.y) + (w2 * xl1.z + w3 * xl1.w);
                gh1 += (w4 * xh1.x + w5 * xh1.y) + (w6 * xh1.z + w7 * xh1.w);
                __builtin_memcpy(&swu[0], ub[b].qs + qoff, 4);
                __builtin_memcpy(&swu[1], ub[b].qh + half * 16 + k * 4, 4);
                unpack_q5_word(swu[0], swu[1], u1, u2, w0, w1, w2, w3, w4, w5, w6, w7);
                ul0 += (w0 * xl0.x + w1 * xl0.y) + (w2 * xl0.z + w3 * xl0.w);
                uh0 += (w4 * xh0.x + w5 * xh0.y) + (w6 * xh0.z + w7 * xh0.w);
                ul1 += (w0 * xl1.x + w1 * xl1.y) + (w2 * xl1.z + w3 * xl1.w);
                uh1 += (w4 * xh1.x + w5 * xh1.y) + (w6 * xh1.z + w7 * xh1.w);
            }
            const int bl0 = b * 256 + xoff, bh0 = bl0 + 32;
            const float *xs0 = sh_xsum, *xs1 = sh_xsum + xs_stride;
            const float xsb0 = xs0[bl0 >> 4], xsb1 = xs1[bl0 >> 4];
            const float xsh0 = xs0[bh0 >> 4], xsh1 = xs1[bh0 >> 4];
            g_main0 = fmaf(dg * sg0, gl0, g_main0);
            g_min0 = fmaf(dgmin * mg0, xsb0, g_min0);
            g_main0 = fmaf(dg * sg1, gh0, g_main0);
            g_min0 = fmaf(dgmin * mg1, xsh0, g_min0);
            g_main1 = fmaf(dg * sg0, gl1, g_main1);
            g_min1 = fmaf(dgmin * mg0, xsb1, g_min1);
            g_main1 = fmaf(dg * sg1, gh1, g_main1);
            g_min1 = fmaf(dgmin * mg1, xsh1, g_min1);
            u_main0 = fmaf(du * su0, ul0, u_main0);
            u_min0 = fmaf(dumin * mu0, xsb0, u_min0);
            u_main0 = fmaf(du * su1, uh0, u_main0);
            u_min0 = fmaf(dumin * mu1, xsh0, u_min0);
            u_main1 = fmaf(du * su0, ul1, u_main1);
            u_min1 = fmaf(dumin * mu0, xsb1, u_min1);
            u_main1 = fmaf(du * su1, uh1, u_main1);
            u_min1 = fmaf(dumin * mu1, xsh1, u_min1);
        }
    }
    g_out[0] = g_main0 - g_min0;
    g_out[1] = g_main1 - g_min1;
    u_out[0] = u_main0 - u_min0;
    u_out[1] = u_main1 - u_min1;
}

template <int KindGu, int T>
__global__ void __launch_bounds__(kThreads, 2) moe_gu_grouped_kernel(
    const uint8_t * __restrict__ gate_slots, const uint8_t * __restrict__ up_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ assign_counts,
    const int32_t * __restrict__ assign_ends,
    const float * __restrict__ x, float * __restrict__ scratch,
    const int32_t * __restrict__ assign_token,
    int n_slots, int n_experts, int hidden, int ff, size_t stride_gu, size_t rb_gu) {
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
    const int row = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 4 + (lane >> 4);
    const int rc = row < ff ? row : ff - 1;
    const uint8_t *grow = gate_slots + static_cast<size_t>(slot) * stride_gu +
                          static_cast<size_t>(rc) * rb_gu;
    const uint8_t *urow = up_slots + static_cast<size_t>(slot) * stride_gu +
                          static_cast<size_t>(rc) * rb_gu;

    extern __shared__ __align__(16) float sh_x[];
    const int nsum = hidden >> 4;
    float *sh_xsum = sh_x + 2 * hidden;
    const int nb = hidden >> 8;

    for (int pos = start; pos < end; ) {
        const int tn = (end - pos >= 2) ? 2 : 1;
        for (int j = 0; j < tn; ++j) {
            const int tok = assign_token[pos + j];
            const float *src = x + static_cast<size_t>(tok) * hidden;
            float *dst = sh_x + j * hidden;
            for (int i = threadIdx.x; i < hidden; i += blockDim.x) dst[i] = src[i];
        }
        __syncthreads();
        for (int j = 0; j < tn; ++j) {
            const float *dst = sh_x + j * hidden;
            float *sums = sh_xsum + j * nsum;
            for (int q = threadIdx.x; q < nsum; q += blockDim.x) {
                float s = 0.f;
#pragma unroll 4
                for (int k = 0; k < 16; ++k) s += dst[q * 16 + k];
                sums[q] = s;
            }
        }
        __syncthreads();
        if (tn == 2) {
            float g[2], u[2];
            gu_pair2_dots<KindGu>(grow, urow, nb, lir, sh_x, sh_xsum, g, u);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float gr = warp_allreduce_sum_width(g[j], 16);
                const float ur = warp_allreduce_sum_width(u[j], 16);
                if (lir == 0 && row < ff) {
                    float *hbuf = scratch + static_cast<size_t>(pos + j) * ff;
                    hbuf[row] = (gr / (1.0f + expf(-gr))) * ur;
                }
            }
        } else {
            float g, u;
            gu_dot_batch_v3<KindGu>(grow, urow, nb, lir, sh_x, sh_xsum, g, u);
            const float gr = warp_allreduce_sum_width(g, 16);
            const float ur = warp_allreduce_sum_width(u, 16);
            if (lir == 0 && row < ff) {
                float *hbuf = scratch + static_cast<size_t>(pos) * ff;
                hbuf[row] = (gr / (1.0f + expf(-gr))) * ur;
            }
        }
        __syncthreads();
        pos += tn;
    }
}

// Down grouped dot over up to T tokens (Kind 2 = Q5_K, 3 = Q6_K), 8 lanes/row.
template <int Kind, int T>
__device__ __forceinline__ void down_grouped_dot(
    const uint8_t *drow, int nb, int lir, int tn,
    const float * __restrict__ sh_x, const float * __restrict__ sh_xsum,
    float (&out)[T]) {
    const int x_stride = nb * 256;
    const int xs_stride = nb * 16;
    float acc_main[T], acc_min[T];
#pragma unroll
    for (int j = 0; j < T; ++j) { acc_main[j] = 0.f; acc_min[j] = 0.f; }
    if constexpr (Kind == 2) {
        const int chunk = lir >> 1, half = lir & 1;
        const int xoff = chunk * 64 + half * 16;
        const int qs_off = chunk * 32 + half * 16;
        const uint32_t u1 = 1u << (2 * chunk), u2 = 1u << (2 * chunk + 1);
        const BlockQ5K *blocks = reinterpret_cast<const BlockQ5K *>(drow);
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            uint16_t hd, hm;
            __builtin_memcpy(&hd, &blocks[b].d, 2);
            __builtin_memcpy(&hm, &blocks[b].dmin, 2);
            uint32_t sw[3];
            read_scales12(blocks[b].scales, sw);
            uint4 qv, hv;
            __builtin_memcpy(&qv, blocks[b].qs + qs_off, sizeof(uint4));
            __builtin_memcpy(&hv, blocks[b].qh + half * 16, sizeof(uint4));
            const float d = fp16_to_f32(hd), dmin = fp16_to_f32(hm);
            float s0, m0, s1, m1;
            scale_min_words(sw, chunk * 2 + 0, s0, m0);
            scale_min_words(sw, chunk * 2 + 1, s1, m1);
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
            const int bl = b * 256 + xoff, bh = bl + 32;
            float sl[T], sh[T];
#pragma unroll
            for (int j = 0; j < T; ++j) { sl[j] = 0.f; sh[j] = 0.f; }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float w0, w1, w2, w3, w4, w5, w6, w7;
                unpack_q5_word(qw[k], hw[k], u1, u2, w0, w1, w2, w3, w4, w5, w6, w7);
                const int xbl = bl + k * 4, xbh = bh + k * 4;
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j < tn) {
                        const float *xb = sh_x + j * x_stride;
                        const float4 xl = *reinterpret_cast<const float4 *>(xb + xbl);
                        const float4 xh = *reinterpret_cast<const float4 *>(xb + xbh);
                        sl[j] += (w0 * xl.x + w1 * xl.y) + (w2 * xl.z + w3 * xl.w);
                        sh[j] += (w4 * xh.x + w5 * xh.y) + (w6 * xh.z + w7 * xh.w);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                if (j < tn) {
                    const float *xs = sh_xsum + j * xs_stride;
                    acc_main[j] = fmaf(d * s0, sl[j], acc_main[j]);
                    acc_min[j] = fmaf(dmin * m0, xs[bl >> 4], acc_min[j]);
                    acc_main[j] = fmaf(d * s1, sh[j], acc_main[j]);
                    acc_min[j] = fmaf(dmin * m1, xs[bh >> 4], acc_min[j]);
                }
            }
        }
    } else {
        const int half = lir >> 2;
        const int c = lir & 3;
        const int ql_off = half * 64 + c * 16;
        const int qh_off = half * 32 + (c & 1) * 16;
        const int x_off = half * 128 + c * 16;
        const int shA = (c >> 1) * 2, shB = shA + 4;
        const int scA = half * 8 + c, scB = scA + 4;
        const BlockQ6K *blocks = reinterpret_cast<const BlockQ6K *>(drow);
        for (int b = 0; b < nb; ++b) {
            const BlockQ6K &blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            uint4 qlv, qhv;
            __builtin_memcpy(&qlv, blk.ql + ql_off, sizeof(uint4));
            __builtin_memcpy(&qhv, blk.qh + qh_off, sizeof(uint4));
            const uint32_t lw[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
            const uint32_t hw[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
            const float dscA = d * static_cast<float>(blk.scales[scA]);
            const float dscB = d * static_cast<float>(blk.scales[scB]);
            float pa[T], pb[T];
#pragma unroll
            for (int j = 0; j < T; ++j) { pa[j] = 0.f; pb[j] = 0.f; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t l = lw[i], h = hw[i];
                const uint32_t qa = (l & 0x0F0F0F0Fu) | (((h >> shA) & 0x03030303u) << 4);
                const uint32_t qb = ((l >> 4) & 0x0F0F0F0Fu) | (((h >> shB) & 0x03030303u) << 4);
                const float a0 = static_cast<float>(qa & 0xFFu);
                const float a1 = static_cast<float>((qa >> 8) & 0xFFu);
                const float a2 = static_cast<float>((qa >> 16) & 0xFFu);
                const float a3 = static_cast<float>(qa >> 24);
                const float b0 = static_cast<float>(qb & 0xFFu);
                const float b1 = static_cast<float>((qb >> 8) & 0xFFu);
                const float b2 = static_cast<float>((qb >> 16) & 0xFFu);
                const float b3 = static_cast<float>(qb >> 24);
                const int xb0 = b * 256 + x_off + i * 4;
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j < tn) {
                        const float *xb = sh_x + j * x_stride;
                        const float4 xa = *reinterpret_cast<const float4 *>(xb + xb0);
                        const float4 xc = *reinterpret_cast<const float4 *>(xb + xb0 + 64);
                        pa[j] += (a0 * xa.x + a1 * xa.y) + (a2 * xa.z + a3 * xa.w);
                        pb[j] += (b0 * xc.x + b1 * xc.y) + (b2 * xc.z + b3 * xc.w);
                    }
                }
            }
            const int xbase = b * 256 + x_off;
#pragma unroll
            for (int j = 0; j < T; ++j) {
                if (j < tn) {
                    const float *xs = sh_xsum + j * xs_stride;
                    acc_main[j] = fmaf(dscA, pa[j], fmaf(dscB, pb[j], acc_main[j]));
                    acc_min[j] = fmaf(dscA * 32.f, xs[xbase >> 4],
                                      fmaf(dscB * 32.f, xs[(xbase + 64) >> 4], acc_min[j]));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) out[j] = acc_main[j] - acc_min[j];
}

template <int KindDown, int T>
__global__ void __launch_bounds__(kThreads) moe_down_grouped_kernel(
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ assign_counts,
    const int32_t * __restrict__ assign_ends,
    const float * __restrict__ token_weights, const float * __restrict__ scratch,
    float * __restrict__ out, float * __restrict__ assign_out,
    const int32_t * __restrict__ assign_token,
    int n_slots, int n_experts, int hidden, int ff, size_t stride_d, size_t rb_d) {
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
    constexpr int width = 8;
    constexpr int rpw = 64 / width;
    const int row = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * rpw +
                    (lane >> 3);
    const int lir = lane & 7;
    const int rc = row < hidden ? row : hidden - 1;
    const uint8_t *drow = down_slots + static_cast<size_t>(slot) * stride_d +
                          static_cast<size_t>(rc) * rb_d;

    extern __shared__ __align__(16) float sh_x[];
    const int nsum = ff >> 4;
    float *sh_xsum = sh_x + T * ff;
    const int nb = ff >> 8;

    for (int tpos = start; tpos < end; tpos += T) {
        const int tn = (end - tpos) < T ? (end - tpos) : T;
        for (int j = 0; j < tn; ++j) {
            const float *src = scratch + static_cast<size_t>(tpos + j) * ff;
            float *dst = sh_x + j * ff;
            for (int i = threadIdx.x; i < ff; i += blockDim.x) dst[i] = src[i];
        }
        __syncthreads();
        for (int j = 0; j < tn; ++j) {
            const float *dst = sh_x + j * ff;
            float *sums = sh_xsum + j * nsum;
            for (int q = threadIdx.x; q < nsum; q += blockDim.x) {
                float s = 0.f;
#pragma unroll 4
                for (int k = 0; k < 16; ++k) s += dst[q * 16 + k];
                sums[q] = s;
            }
        }
        __syncthreads();
        float vals[T];
        down_grouped_dot<KindDown, T>(drow, nb, lir, tn, sh_x, sh_xsum, vals);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            if (j < tn) {
                const float dr = warp_allreduce_sum_width(vals[j], width);
                if (lir == 0 && row < hidden) {
                    const int pos = tpos + j;
                    const float contrib = dr * token_weights[pos];
                    if (assign_out) {
                        assign_out[static_cast<size_t>(pos) * hidden + row] = contrib;
                    } else {
                        const int tok = assign_token[pos];
                        atomicAdd(out + static_cast<size_t>(tok) * hidden + row, contrib);
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace siw1_v3
