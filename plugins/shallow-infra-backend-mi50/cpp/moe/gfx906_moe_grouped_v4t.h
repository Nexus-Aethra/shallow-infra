// Shallow Infra gfx906 — V4t tuned expert-segment grouped MoE kernels.
//
// Same algebra and sorted-segment contract as V4s, with three changes aimed
// at the small-T (32-token window, ~2.75 tokens/expert) and large-T paths:
//   1. Branch-free scale/min decode: the per-lane chunk index no longer
//      triggers divergent exec-mask branches or 4-way cndmask chains.
//   2. Vectorized float4 x staging (swizzle preserves float4 alignment),
//      with per-thread token offsets precomputed once per token tile.
//   3. Configurable lanes-per-row (LR=16/8/4 -> 16/32/64 rows per block),
//      amortizing x staging and block barriers across 2-4x more output rows.
//
// Numerics: algebraically identical to V4s (same prescaled weights, same
// per-lane weight/x pairing and reduction order per row).  Only the row
// width changes when LR != 16 for gate/up or LR != 8 for down, which changes
// the partial-sum reduction tree to float rounding, exactly like V4s vs V3.

#pragma once

#include "moe/gfx906_moe_grouped_abi.h"
#include "moe/gfx906_moe_grouped_helpers.h"
#include "moe/gfx906_moe_grouped_v4.h"
#include "moe/gfx906_moe_grouped_v4s.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace siw1_v4t {
using namespace siw1;
using siw1_v4::v4_read_scales12;
using siw1_v4s::v4s_swz_phys;
using siw1_v4s::v4s_decode_word;
using siw1_v4s::v4s_gu_apply_k;
using siw1_v4s::v4s_down_apply_k;
using siw1_v4s::v4s_down_apply_q6_i;

// Branch-free scale/min extraction for the two 32-weight groups belonging to
// chunk c (groups j=2c and 2c+1 of a K-quant 256-weight block).  w[0..2] are
// the 12 scale bytes.  Exactly matches v4_scale_min_words for all c, without
// the divergent j<4 branch or per-byte index muxing.
__device__ __forceinline__ void v4t_scale_min_pair(
    const uint32_t *w, int c, float &s0, float &m0, float &s1, float &m1) {
    const int sh = (c & 1) * 16;
    const uint32_t a_s0 = (w[0] >> sh) & 63u;
    const uint32_t a_s1 = (w[0] >> (sh + 8)) & 63u;
    const uint32_t a_m0 = (w[1] >> sh) & 63u;
    const uint32_t a_m1 = (w[1] >> (sh + 8)) & 63u;
    const uint32_t b_s0 = ((w[2] >> sh) & 15u) |
                          (((w[0] >> (sh + 6)) & 3u) << 4);
    const uint32_t b_s1 = ((w[2] >> (sh + 8)) & 15u) |
                          (((w[0] >> (sh + 14)) & 3u) << 4);
    const uint32_t b_m0 = ((w[2] >> (sh + 4)) & 15u) |
                          (((w[1] >> (sh + 6)) & 3u) << 4);
    const uint32_t b_m1 = ((w[2] >> (sh + 12)) & 15u) |
                          (((w[1] >> (sh + 14)) & 3u) << 4);
    const uint32_t mask = 0u - static_cast<uint32_t>(c >> 1);
    s0 = static_cast<float>((a_s0 & ~mask) | (b_s0 & mask));
    s1 = static_cast<float>((a_s1 & ~mask) | (b_s1 & mask));
    m0 = static_cast<float>((a_m0 & ~mask) | (b_m0 & mask));
    m1 = static_cast<float>((a_m1 & ~mask) | (b_m1 & mask));
}

// Packed decode of one 32-bit quant word into 8 float weights (4 low nibble,
// 4 high nibble).  Q4_K unpacks nibbles directly into bytes; Q5_K merges the
// per-weight high bit from qh with packed shifts/masks, which lowers to
// v_cvt_f32_ubyte0..3 instead of four per-weight select chains.
template <int Kind>
__device__ __forceinline__ void v4t_decode_word(
    uint32_t w, uint32_t hw, int chunk, float (&lo)[4], float (&hi)[4]) {
    uint32_t lw, hwv;
    if constexpr (Kind == 1) {
        lw = w & 0x0F0F0F0Fu;
        hwv = (w >> 4) & 0x0F0F0F0Fu;
    } else {
        const int p = 2 * chunk;
        const uint32_t lo_hi = ((hw >> p) & 0x01010101u) << 4;
        const uint32_t hi_hi = ((hw >> (p + 1)) & 0x01010101u) << 4;
        lw = (w & 0x0F0F0F0Fu) | lo_hi;
        hwv = ((w >> 4) & 0x0F0F0F0Fu) | hi_hi;
    }
    lo[0] = static_cast<float>(lw & 0xFFu);
    lo[1] = static_cast<float>((lw >> 8) & 0xFFu);
    lo[2] = static_cast<float>((lw >> 16) & 0xFFu);
    lo[3] = static_cast<float>((lw >> 24) & 0xFFu);
    hi[0] = static_cast<float>(hwv & 0xFFu);
    hi[1] = static_cast<float>((hwv >> 8) & 0xFFu);
    hi[2] = static_cast<float>((hwv >> 16) & 0xFFu);
    hi[3] = static_cast<float>((hwv >> 24) & 0xFFu);
}

// Vectorized swizzled staging of 512 floats per token (GU path).  Two warps
// cover one token's 128 float4 chunks; thread tbase = tid>>7 handles tokens
// tbase, tbase+2, ...  Swizzle only permutes bits 2..3 of the float index, so
// float4 stores stay contiguous.
template <int T, int SwzMode>
__device__ __forceinline__ void v4t_load_x512(
    const float * __restrict__ xsrc, const int * __restrict__ toff,
    int tbase, int tn, int slice_off,
    float4 (&vbuf)[(T + 1) >> 1]) {
    constexpr int NT = (T + 1) >> 1;
    const int j = static_cast<int>(threadIdx.x) & 127;
    const int e = j << 2;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int t = tbase + 2 * i;
        if (t < tn) {
            vbuf[i] = *reinterpret_cast<const float4 *>(
                xsrc + static_cast<size_t>(toff[i]) + slice_off + e);
        }
    }
}

template <int T, int SwzMode>
__device__ __forceinline__ void v4t_store_x512(
    const float4 (&vbuf)[(T + 1) >> 1], int tbase, int tn, float * sh_x) {
    constexpr int NT = (T + 1) >> 1;
    const int j = static_cast<int>(threadIdx.x) & 127;
    const int e = j << 2;
    const int phys = v4s_swz_phys<SwzMode>(e);
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int t = tbase + 2 * i;
        if (t < tn) *reinterpret_cast<float4 *>(sh_x + t * 512 + phys) = vbuf[i];
    }
}

// Vectorized swizzled staging of 256 floats per token (down path).  Four
// warps cover 4 tokens at once (64 float4 per token); thread tbase=tid>>6
// handles tokens tbase, tbase+4, ...
template <int T, int SwzMode>
__device__ __forceinline__ void v4t_load_x256(
    const float * __restrict__ scratch, int base, int tbase, int tn,
    int ff, int b, float4 (&vbuf)[(T + 3) >> 2]) {
    constexpr int NT = (T + 3) >> 2;
    const int j = static_cast<int>(threadIdx.x) & 63;
    const int e = j << 2;
    const size_t col0 = static_cast<size_t>(b << 8) + e;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int t = tbase + 4 * i;
        if (t < tn) {
            vbuf[i] = *reinterpret_cast<const float4 *>(
                scratch + static_cast<size_t>(base + t) * ff + col0);
        }
    }
}

template <int T, int SwzMode>
__device__ __forceinline__ void v4t_store_x256(
    const float4 (&vbuf)[(T + 3) >> 2], int tbase, int tn, float * sh_x) {
    constexpr int NT = (T + 3) >> 2;
    const int j = static_cast<int>(threadIdx.x) & 63;
    const int e = j << 2;
    const int phys = v4s_swz_phys<SwzMode>(e);
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int t = tbase + 4 * i;
        if (t < tn) *reinterpret_cast<float4 *>(sh_x + t * 256 + phys) = vbuf[i];
    }
}

template <int KindGu, int T, int MB, int LR>
__global__ void __launch_bounds__(kThreads, MB) moe_gu_grouped_v4t_kernel(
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
    static_assert(LR == 16 || LR == 8 || LR == 4, "LR");
    constexpr int kRowsPerWarp = 64 / LR;
    constexpr int kRowsPerBlock = kWarpsPerBlock * kRowsPerWarp;
    constexpr int kBgN = (LR == 16) ? 1 : 2;
    constexpr int kHalfN = (LR == 4) ? 2 : 1;
    constexpr int kTokN = (T + 1) >> 1;

    const int expert = static_cast<int>(blockIdx.y);
    if (expert < 0 || expert >= n_experts) return;
    const int count = assign_counts[expert];
    if (count <= 0) return;
    const int end = assign_ends[expert];
    const int start = end - count;
    if (start < 0) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int lir = lane & (LR - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock +
                    warp_id * kRowsPerWarp + (lane / LR);
    const int rc = row < ff ? row : ff - 1;

    int bg0 = 0, chunk, half0;
    if constexpr (LR == 16) {
        bg0 = lir >> 3;
        const int w = lir & 7;
        chunk = w >> 1;
        half0 = w & 1;
    } else if constexpr (LR == 8) {
        const int w = lir & 7;
        chunk = w >> 1;
        half0 = w & 1;
    } else {
        chunk = lir;
        half0 = 0;
    }
    const int tbase = tid >> 7;  // 0 or 1

    const uint8_t * grow = gate_slots + static_cast<size_t>(slot) * stride_gu +
                           static_cast<size_t>(rc) * rb_gu;
    const uint8_t * urow = up_slots + static_cast<size_t>(slot) * stride_gu +
                           static_cast<size_t>(rc) * rb_gu;

    extern __shared__ __align__(16) float sh_x[];

    const int nb = hidden >> 8;
    const int niter = nb >> 1;

    for (int base = start; base < end; base += T) {
        const int tn = (end - base) < T ? (end - base) : T;
        const bool full = (tn == T);

        int toff[kTokN];
#pragma unroll
        for (int i = 0; i < kTokN; ++i) {
            const int t = tbase + 2 * i;
            const int tok = (t < tn) ? assign_token[base + t] : 0;
            toff[i] = tok * hidden;
        }

        float ga[T], ua[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { ga[t] = 0.f; ua[t] = 0.f; }

        for (int it = 0; it < niter; ++it) {
            {
                float4 vx[kTokN];
                v4t_load_x512<T, 0>(x, toff, tbase, tn, it * 512, vx);
                v4t_store_x512<T, 0>(vx, tbase, tn, sh_x);
                __syncthreads();
            }
            const float *xl_buf = sh_x;

#pragma unroll
            for (int bgi = 0; bgi < kBgN; ++bgi) {
                const int bg = (LR == 16) ? bg0 : bgi;
                const int b = (it << 1) + bg;
                // First 16 bytes of a Q4_K/Q5_K block are d, dmin and the
                // 12 scale bytes; one aligned uint4 load replaces five scalar
                // loads (block sizes 144/176 B are multiples of 16 B and the
                // launch guard keeps every row/block base 16 B aligned).
                uint4 hg, hu;
                __builtin_memcpy(&hg, grow + static_cast<size_t>(b) *
                    (KindGu == 1 ? sizeof(BlockQ4K) : sizeof(BlockQ5K)), sizeof(uint4));
                __builtin_memcpy(&hu, urow + static_cast<size_t>(b) *
                    (KindGu == 1 ? sizeof(BlockQ4K) : sizeof(BlockQ5K)), sizeof(uint4));
                // Preload the first half's quant words together with the
                // header so the header-dependent scale decode does not
                // serialize a second global-load round trip.
                const int half_f = (LR == 4) ? 0 : half0;
                const int qs_off_f = chunk * 32 + half_f * 16;
                uint4 qvg0 = make_uint4(0, 0, 0, 0), qvu0 = make_uint4(0, 0, 0, 0);
                uint4 qhg0 = make_uint4(0, 0, 0, 0), qhu0 = make_uint4(0, 0, 0, 0);
                if constexpr (KindGu == 1) {
                    const BlockQ4K &bgp = reinterpret_cast<const BlockQ4K *>(grow)[b];
                    const BlockQ4K &bup = reinterpret_cast<const BlockQ4K *>(urow)[b];
                    __builtin_memcpy(&qvg0, bgp.qs + qs_off_f, sizeof(uint4));
                    __builtin_memcpy(&qvu0, bup.qs + qs_off_f, sizeof(uint4));
                } else {
                    const BlockQ5K &bgp = reinterpret_cast<const BlockQ5K *>(grow)[b];
                    const BlockQ5K &bup = reinterpret_cast<const BlockQ5K *>(urow)[b];
                    __builtin_memcpy(&qvg0, bgp.qs + qs_off_f, sizeof(uint4));
                    __builtin_memcpy(&qvu0, bup.qs + qs_off_f, sizeof(uint4));
                    __builtin_memcpy(&qhg0, bgp.qh + half_f * 16, sizeof(uint4));
                    __builtin_memcpy(&qhu0, bup.qh + half_f * 16, sizeof(uint4));
                }
                const uint32_t swg[3] = {hg.y, hg.z, hg.w};
                const uint32_t swu[3] = {hu.y, hu.z, hu.w};
                const float dg = fp16_to_f32(static_cast<uint16_t>(hg.x & 0xFFFFu));
                const float dgmin = fp16_to_f32(static_cast<uint16_t>(hg.x >> 16));
                const float du = fp16_to_f32(static_cast<uint16_t>(hu.x & 0xFFFFu));
                const float dumin = fp16_to_f32(static_cast<uint16_t>(hu.x >> 16));
                float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
                v4t_scale_min_pair(swg, chunk, sg0, mg0, sg1, mg1);
                v4t_scale_min_pair(swu, chunk, su0, mu0, su1, mu1);
                const float gs0 = dg * sg0, gm0 = -(dgmin * mg0);
                const float gs1 = dg * sg1, gm1 = -(dgmin * mg1);
                const float us0 = du * su0, um0 = -(dumin * mu0);
                const float us1 = du * su1, um1 = -(dumin * mu1);

#pragma unroll
                for (int hi = 0; hi < kHalfN; ++hi) {
                    const int half = (LR == 4) ? hi : half0;
                    const int qs_off = chunk * 32 + half * 16;
                    const int xoff = chunk * 64 + half * 16;
                    uint4 qvg, qvu, qhg, qhu;
                    if (hi == 0) {
                        qvg = qvg0; qvu = qvu0; qhg = qhg0; qhu = qhu0;
                    } else if constexpr (KindGu == 1) {
                        const BlockQ4K &bgp = reinterpret_cast<const BlockQ4K *>(grow)[b];
                        const BlockQ4K &bup = reinterpret_cast<const BlockQ4K *>(urow)[b];
                        __builtin_memcpy(&qvg, bgp.qs + qs_off, sizeof(uint4));
                        __builtin_memcpy(&qvu, bup.qs + qs_off, sizeof(uint4));
                    } else {
                        const BlockQ5K &bgp = reinterpret_cast<const BlockQ5K *>(grow)[b];
                        const BlockQ5K &bup = reinterpret_cast<const BlockQ5K *>(urow)[b];
                        __builtin_memcpy(&qvg, bgp.qs + qs_off, sizeof(uint4));
                        __builtin_memcpy(&qvu, bup.qs + qs_off, sizeof(uint4));
                        __builtin_memcpy(&qhg, bgp.qh + half * 16, sizeof(uint4));
                        __builtin_memcpy(&qhu, bup.qh + half * 16, sizeof(uint4));
                    }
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
                    const float *xlane = xl_buf + bg * 256 + xoff;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float gl[4], gh[4], ul[4], uh[4];
                        v4t_decode_word<KindGu>(gqw[k], ghw[k], chunk, gl, gh);
                        v4t_decode_word<KindGu>(uqw[k], uhw[k], chunk, ul, uh);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            gl[j] = fmaf(gs0, gl[j], gm0);
                            gh[j] = fmaf(gs1, gh[j], gm1);
                            ul[j] = fmaf(us0, ul[j], um0);
                            uh[j] = fmaf(us1, uh[j], um1);
                        }
                        v4s_gu_apply_k<T>(gl, gh, ul, uh, xlane, k ^ chunk,
                                          tn, full, ga, ua);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float gr = warp_allreduce_sum_width(ga[t], LR);
                const float ur = warp_allreduce_sum_width(ua[t], LR);
                if (lir == 0 && row < ff) {
                    float *hbuf = scratch + static_cast<size_t>(base + t) * ff;
                    hbuf[row] = (gr / (1.0f + expf(-gr))) * ur;
                }
            }
        }
    }
}

template <int KindDown, int T, int MB, int LR>
__global__ void __launch_bounds__(kThreads, MB) moe_down_grouped_v4t_kernel(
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
    static_assert(LR == 8 || LR == 4, "LR");
    constexpr int kRowsPerWarp = 64 / LR;
    constexpr int kRowsPerBlock = kWarpsPerBlock * kRowsPerWarp;
    constexpr int kHalfN = (LR == 4) ? 2 : 1;

    const int expert = static_cast<int>(blockIdx.y);
    if (expert < 0 || expert >= n_experts) return;
    const int count = assign_counts[expert];
    if (count <= 0) return;
    const int end = assign_ends[expert];
    const int start = end - count;
    if (start < 0) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int lir = lane & (LR - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock +
                    warp_id * kRowsPerWarp + (lane / LR);
    const int rc = row < hidden ? row : hidden - 1;

    const uint8_t * drow = down_slots + static_cast<size_t>(slot) * stride_d +
                           static_cast<size_t>(rc) * rb_d;
    extern __shared__ __align__(16) float sh_x[];

    const int nb = ff >> 8;
    int chunk = 0, half = 0, half6 = 0, c6 = 0;
    if constexpr (KindDown == 2) {
        if constexpr (LR == 8) {
            chunk = lir >> 1;
            half = lir & 1;
        } else {
            chunk = lir;
        }
    } else {
        if constexpr (LR == 8) {
            half6 = lir >> 2;
            c6 = lir & 3;
        } else {
            c6 = lir;
        }
    }
    const int tbase = tid >> 6;  // 0..3

    for (int base = start; base < end; base += T) {
        const int tn = (end - base) < T ? (end - base) : T;
        const bool full = (tn == T);
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;

        for (int b = 0; b < nb; ++b) {
            uint16_t hd = 0, hm = 0;
            uint32_t sw[3];
            uint4 qvs[kHalfN], hvs[kHalfN];
            int8_t sca[kHalfN], scb[kHalfN];
            if constexpr (KindDown == 2) {
                uint4 hdr;
                __builtin_memcpy(&hdr, drow + static_cast<size_t>(b) * sizeof(BlockQ5K), sizeof(uint4));
                hd = static_cast<uint16_t>(hdr.x & 0xFFFFu);
                hm = static_cast<uint16_t>(hdr.x >> 16);
                sw[0] = hdr.y; sw[1] = hdr.z; sw[2] = hdr.w;
                const BlockQ5K &blk = reinterpret_cast<const BlockQ5K *>(drow)[b];
#pragma unroll
                for (int hi = 0; hi < kHalfN; ++hi) {
                    const int hf = (LR == 4) ? hi : half;
                    __builtin_memcpy(&qvs[hi], blk.qs + chunk * 32 + hf * 16, sizeof(uint4));
                    __builtin_memcpy(&hvs[hi], blk.qh + hf * 16, sizeof(uint4));
                }
            } else {
                const BlockQ6K &blk = reinterpret_cast<const BlockQ6K *>(drow)[b];
                __builtin_memcpy(&hd, &blk.d, 2);
#pragma unroll
                for (int hi = 0; hi < kHalfN; ++hi) {
                    const int hf = (LR == 4) ? hi : half6;
                    __builtin_memcpy(&qvs[hi], blk.ql + hf * 64 + c6 * 16, sizeof(uint4));
                    __builtin_memcpy(&hvs[hi], blk.qh + hf * 32 + (c6 & 1) * 16, sizeof(uint4));
                    sca[hi] = blk.scales[hf * 8 + c6];
                    scb[hi] = blk.scales[hf * 8 + c6 + 4];
                }
            }
            // Issue x staging after the weight loads so the weight fetch
            // latency overlaps the x fetch + barrier.
            {
                constexpr int kSwz = (KindDown == 2) ? 0 : 1;
                float4 vx[(T + 3) >> 2];
                v4t_load_x256<T, kSwz>(scratch, base, tbase, tn, ff, b, vx);
                v4t_store_x256<T, kSwz>(vx, tbase, tn, sh_x);
            }
            __syncthreads();
            const float *xl_buf = sh_x;

            if constexpr (KindDown == 2) {
                const float d = fp16_to_f32(hd);
                const float dmin = fp16_to_f32(hm);
                float s0, m0, s1, m1;
                v4t_scale_min_pair(sw, chunk, s0, m0, s1, m1);
                const float ds0 = d * s0, nm0 = -(dmin * m0);
                const float ds1 = d * s1, nm1 = -(dmin * m1);
#pragma unroll
                for (int hi = 0; hi < kHalfN; ++hi) {
                    const int hf = (LR == 4) ? hi : half;
                    const int xoff = chunk * 64 + hf * 16;
                    const uint4 qv = qvs[hi], hv = hvs[hi];
                    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                    const uint32_t hw4[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float wl[4], wh[4];
                        v4t_decode_word<2>(qw[k], hw4[k], chunk, wl, wh);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            wl[j] = fmaf(ds0, wl[j], nm0);
                            wh[j] = fmaf(ds1, wh[j], nm1);
                        }
                        v4s_down_apply_k<T>(wl, wh, xl_buf + xoff, k ^ chunk,
                                            tn, full, acc);
                    }
                }
            } else {
                const float d = fp16_to_f32(hd);
#pragma unroll
                for (int hi = 0; hi < kHalfN; ++hi) {
                    const int hf = (LR == 4) ? hi : half6;
                    const int x_off6 = hf * 128 + c6 * 16;
                    const int shA = (c6 >> 1) * 2;
                    const int shB = shA + 4;
                    const int swz6 = ((c6 >> 1) & 1) | (hf << 1);
                    const uint4 qv = qvs[hi], hv = hvs[hi];
                    const float dsc_a = d * static_cast<float>(sca[hi]);
                    const float dsc_b = d * static_cast<float>(scb[hi]);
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
                        v4s_down_apply_q6_i<T>(wa, wb, xl_buf + x_off6, i ^ swz6,
                                               tn, full, acc);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn) {
                const float dr = warp_allreduce_sum_width(acc[t], LR);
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

inline int v4t_env_int(const char *name, int def) {
    const char *e = getenv(name);
    if (!e || !e[0]) return def;
    return atoi(e);
}

// SI_MOE_V4T: unset = follow V4s enable heuristic (auto), 0 = disable,
// 1 = force on.
inline bool v4t_enabled(const SiGfxMoeGroupedArgs & a) {
    static const int mode = []() -> int {
        const char *e = getenv("SI_MOE_V4T");
        if (!e || !e[0]) return 2;
        if (e[0] == '0') return 0;
        if (e[0] == '1') return 1;
        return 2;
    }();
    if (mode == 0) return false;
    if (mode == 1) return true;
    return siw1_v4s::v4s_enabled(a);
}

template <int KindGu, int KindDown, int TGu, int TDn, int MB, int LRGu, int LRDn>
inline void launch_v4t_t(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                         size_t rb_gu, size_t rb_d, float * assign_out) {
    const size_t gu_lds_floats = static_cast<size_t>(TGu) * 512;
    const size_t gu_lds = (gu_lds_floats * sizeof(float) + 15u) & ~size_t(15u);
    const unsigned gu_gx = static_cast<unsigned>((a.ff + (256 / LRGu) - 1) /
                                                 (256 / LRGu));
    const dim3 gg(gu_gx, static_cast<unsigned>(a.n_experts));
    moe_gu_grouped_v4t_kernel<KindGu, TGu, MB, LRGu>
        <<<gg, kThreads, gu_lds, stream>>>(
            static_cast<const uint8_t *>(a.gate_slots),
            static_cast<const uint8_t *>(a.up_slots),
            a.slot_map, a.assign_counts, a.assign_ends, a.x,
            static_cast<float *>(a.scratch), a.assign_token,
            a.n_slots, a.n_experts, a.hidden, a.ff,
            a.slot_stride_gate_up, rb_gu);

    const size_t dn_lds_floats = static_cast<size_t>(TDn) * 256;
    const size_t dn_lds = (dn_lds_floats * sizeof(float) + 15u) & ~size_t(15u);
    const unsigned dn_gx = static_cast<unsigned>((a.hidden + (256 / LRDn) - 1) /
                                                 (256 / LRDn));
    const dim3 dg(dn_gx, static_cast<unsigned>(a.n_experts));
    moe_down_grouped_v4t_kernel<KindDown, TDn, MB, LRDn>
        <<<dg, kThreads, dn_lds, stream>>>(
            static_cast<const uint8_t *>(a.down_slots),
            a.slot_map, a.assign_counts, a.assign_ends, a.token_weights,
            static_cast<const float *>(a.scratch), a.out, assign_out,
            a.assign_token, a.n_slots, a.n_experts, a.hidden, a.ff,
            a.slot_stride_down, rb_d);
}

template <int KindGu, int KindDown>
inline bool launch_v4t_grouped(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                               size_t rb_gu, size_t rb_d, float * assign_out) {
    if constexpr (!((KindGu == 1 || KindGu == 2) &&
                    (KindDown == 2 || KindDown == 3))) {
        (void)stream; (void)a; (void)rb_gu; (void)rb_d; (void)assign_out;
        return false;
    } else {
        if ((a.hidden % 512) != 0 || (a.ff % 256) != 0) return false;
        if (static_cast<int64_t>(a.n_tokens) * a.hidden >= 2147483647LL)
            return false;
        if (!a.assign_token || !a.assign_counts || !a.assign_ends || !assign_out)
            return false;
        const int tgu = v4t_env_int("SI_MOE_V4T_T_GU", a.n_tokens <= 32 ? 4 : 8);
        const int tdn = v4t_env_int("SI_MOE_V4T_T_DN", a.n_tokens <= 32 ? 4 : 8);
        // MB=2 / LR=4 microbench optimum (MB=3 spills at the 84-VGPR cap).
        if (tgu <= 4 && tdn <= 4)
            launch_v4t_t<KindGu, KindDown, 4, 4, 2, 4, 4>(stream, a, rb_gu, rb_d, assign_out);
        else if (tgu >= 8 && tdn >= 8)
            launch_v4t_t<KindGu, KindDown, 8, 8, 2, 4, 4>(stream, a, rb_gu, rb_d, assign_out);
        else if (tgu <= 4)
            launch_v4t_t<KindGu, KindDown, 4, 8, 2, 4, 4>(stream, a, rb_gu, rb_d, assign_out);
        else
            launch_v4t_t<KindGu, KindDown, 8, 4, 2, 4, 4>(stream, a, rb_gu, rb_d, assign_out);
        return true;
    }
}

}  // namespace siw1_v4t
