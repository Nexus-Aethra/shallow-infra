// Shallow Infra gfx906 — int8 sdot4 Q8_0 prefill GEMM.
//
// BM=32 tokens x BN=64 rows x BK=32 K-block tile, 128 threads, 4x4 register
// microtile (4 tokens strided by 8, 4 weight rows strided by 16).  Q8_0
// weights stay in their native int8 form: each 32-byte row slice is staged
// directly into LDS (row stride 40 B, 8 B aligned) and its fp16 scale is
// converted to fp32 once per block.  Activations are quantized per (token,
// 32-column block):
//   s1 = maxabs/127, q_hi = round(x/s1) in [-127,127], r = x - s1*q_hi,
//   q_lo = round(r * 254/s1) in [-127,127]
// so x ~= s1*(q_hi + q_lo/254).  The 32-wide int8 dots use 8 sdot4 each; per
// block the sums fold as (sh*254 + sl) and scale once by d_row * s1/254 into
// FP32 accumulators.  Quantization uses 4 threads per token (8 columns each,
// two width-4 shuffles for maxabs) with exact normalized IEEE division and
// round-to-nearest conversion (same rounding order as the q8s path).
//
// When workspace is available, activations are quantized once per GEMM by a
// small helper kernel into scratch laid out after the split-K region, and the
// GEMM blocks only copy the packed int8 bytes into LDS; otherwise they quantize
// on the fly (and reuse the same code for small-row shapes where the extra
// launch would not pay off).
//
// LDS is double buffered so only one __syncthreads is needed per K block.
// For long-K large-row shapes (reff=1, cols>=1024, rows>=8192, m aligned)
// a BM=64 / 256-thread variant is used: token tiles halve, halving weight
// re-reads while keeping the same 512 resident threads/CU.  The prequant
// scale layout is block-major [kblock][token] for coalesced staging reads;
// per-block int sums fold with a single v_mad_i32_i24 (254*sh + sl).
// Split-K is deterministic into caller workspace with a fixed-order
// vectorised reduce kernel (no atomics, no memset) and the same split rule as
// the FP32 tile kernel.  All shapes/masks are runtime parameters; 34 B Q8_0
// blocks are read via __builtin_memcpy.

#include "gemm/gfx906_prefill_gemm_sdot4.h"

#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>

#ifndef SDOT_PQ_MIN_ROWS
#define SDOT_PQ_MIN_ROWS 128
#endif

namespace {

constexpr int kThreads = 128;
constexpr int kTY = 8;
constexpr int kBM = 32;
constexpr int kBN = 64;
constexpr int kBK = 32;
constexpr int kAS = 40;  // bytes per token row (32 data + 8 pad, 8 B aligned)
constexpr int kBS = 40;  // bytes per weight row
constexpr int kABuf = kBM * kAS;
constexpr int kBBuf = kBN * kBS;

__device__ __forceinline__ float q8_scale_bits(uint16_t hb) {
    __half h;
    __builtin_memcpy(&h, &hb, 2);
    return __half2float(h);
}

__device__ __forceinline__ uint32_t pack_i8x4(int a, int b, int c, int d) {
    const uint32_t lo = __byte_perm(static_cast<uint32_t>(a),
                                    static_cast<uint32_t>(b), 0x0040u);
    const uint32_t hi = __byte_perm(static_cast<uint32_t>(c),
                                    static_cast<uint32_t>(d), 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
}

// Normalized two-segment quantization of one token's 32-column block:
//   s = x * (127/maxabs) in [-127, 127], q_hi = round(s),
//   q_lo = round((s - q_hi) * 254) in [-127, 127]
// so x ~= (mx/127) * (q_hi + q_lo/254).  Using exact IEEE division avoids
// the approximate-reciprocal bias and mirrors the q8s rounding order.
template <bool TwoLevel>
__device__ __forceinline__ void sdot_quant_values(
    const float4 & v0, const float4 & v1, float mx, uint2 & ph, uint2 & pl,
    float & sscale) {
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    const float s1 = mx * (1.0f / 127.0f);
    const float s0 = v0.x * inv, s1v = v0.y * inv;
    const float s2 = v0.z * inv, s3 = v0.w * inv;
    const float s4 = v1.x * inv, s5 = v1.y * inv;
    const float s6 = v1.z * inv, s7 = v1.w * inv;
    const int h0 = __float2int_rn(s0), h1 = __float2int_rn(s1v);
    const int h2 = __float2int_rn(s2), h3 = __float2int_rn(s3);
    const int h4 = __float2int_rn(s4), h5 = __float2int_rn(s5);
    const int h6 = __float2int_rn(s6), h7 = __float2int_rn(s7);
    ph = make_uint2(pack_i8x4(h0, h1, h2, h3), pack_i8x4(h4, h5, h6, h7));
    if constexpr (TwoLevel) {
        const int l0 = __float2int_rn((s0 - __int2float_rn(h0)) * 254.0f);
        const int l1 = __float2int_rn((s1v - __int2float_rn(h1)) * 254.0f);
        const int l2 = __float2int_rn((s2 - __int2float_rn(h2)) * 254.0f);
        const int l3 = __float2int_rn((s3 - __int2float_rn(h3)) * 254.0f);
        const int l4 = __float2int_rn((s4 - __int2float_rn(h4)) * 254.0f);
        const int l5 = __float2int_rn((s5 - __int2float_rn(h5)) * 254.0f);
        const int l6 = __float2int_rn((s6 - __int2float_rn(h6)) * 254.0f);
        const int l7 = __float2int_rn((s7 - __int2float_rn(h7)) * 254.0f);
        pl = make_uint2(pack_i8x4(l0, l1, l2, l3), pack_i8x4(l4, l5, l6, l7));
        sscale = s1 * (1.0f / 254.0f);
    } else {
        pl = make_uint2(0u, 0u);
        sscale = s1;
    }
}

// Quantize 8 consecutive floats of one token into q_hi / q_lo bytes (4 lanes
// cooperate per token) and store the per-block scale.  All four lanes hold the
// same bitwise s1 after the two width-4 max reductions, so the scale store is
// a benign same-value write.
template <bool TwoLevel>
__device__ __forceinline__ void sdot_quant_8(
    const float4 & v0, const float4 & v1, int t, int kl,
    uint8_t * __restrict__ ahi, uint8_t * __restrict__ alo,
    float * __restrict__ s1h, int stride) {
    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)),
                     fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)),
                         fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, __shfl_xor(mx, 1, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 2, 64));
    uint2 ph, pl;
    float sscale = 0.0f;
    sdot_quant_values<TwoLevel>(v0, v1, mx, ph, pl, sscale);
    __builtin_memcpy(&ahi[t * stride + kl], &ph, 8);
    if constexpr (TwoLevel) __builtin_memcpy(&alo[t * stride + kl], &pl, 8);
    s1h[t] = sscale;
}

// Prequantize x[m][cols] into q_hi/m*cols, q_lo/m*cols and per-block scales
// s1h[m][cols/32].  One block handles 32 token-block groups of 32 columns.
template <bool TwoLevel>
__global__ void prefill_q8_sdot_quant_kernel(
    const float * __restrict__ x, uint8_t * __restrict__ qhi,
    uint8_t * __restrict__ qlo, float * __restrict__ s1h, int cols, int nb,
    int m) {
    const int tid = static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.x) * 32 + (tid >> 2);
    if (b >= nb) return;
    const int c = tid & 3;
    const int kl = c * 8;
    const size_t xoff = static_cast<size_t>(t) * cols +
                        static_cast<size_t>(b) * 32 + kl;
    float4 v0, v1;
    __builtin_memcpy(&v0, x + xoff, 16);
    __builtin_memcpy(&v1, x + xoff + 4, 16);
    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)),
                     fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)),
                         fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, __shfl_xor(mx, 1, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 2, 64));
    uint2 ph, pl;
    float sscale = 0.0f;
    sdot_quant_values<TwoLevel>(v0, v1, mx, ph, pl, sscale);
    __builtin_memcpy(qhi + xoff, &ph, 8);
    if constexpr (TwoLevel) __builtin_memcpy(qlo + xoff, &pl, 8);
    if (c == 0) s1h[static_cast<size_t>(b) * m + t] = sscale;
}

struct SdotStage {
    float4 a0[2];  // raw x (on-the-fly) or prequantized bytes/scale (pre)
    float4 w;
    uint16_t hb;
};

__device__ __forceinline__ void sdot_stage_load_onfly(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, int rows, int m, int cols, int row0,
    int tok0, int k0, int tid, SdotStage & s) {
    // 4 threads per token, 8 columns each; clamp out-of-range tokens/rows so
    // staging stays branchless (their outputs are masked at store time).
    const int t = tid >> 2;
    const int kl = (tid & 3) * 8;
    const int gt = min(tok0 + t, m - 1);
    const float * xp = x + static_cast<size_t>(gt) * cols + k0 + kl;
    float4 v0, v1;
    __builtin_memcpy(&v0, xp, 16);
    __builtin_memcpy(&v1, xp + 4, 16);
    s.a0[0] = v0;
    s.a0[1] = v1;
    s.hb = 0;
    s.w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128) {
        const int rl = tid >> 1;
        const int half = tid & 1;
        const int r = min(row0 + rl, rows - 1);
        const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes +
                              static_cast<size_t>(k0 >> 5) * 34;
        __builtin_memcpy(&s.hb, blk, 2);
        __builtin_memcpy(&s.w, blk + 2 + half * 16, 16);
    }
}

__device__ __forceinline__ void sdot_stage_load_pre(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const uint8_t * __restrict__ qhi, const uint8_t * __restrict__ qlo,
    const float * __restrict__ qs1, int rows, int m, int cols, int row0,
    int tok0, int k0, int tid, SdotStage & s) {
    const int t = tid >> 2;
    const int kl = (tid & 3) * 8;
    const int gt = min(tok0 + t, m - 1);
    const size_t xoff = static_cast<size_t>(gt) * cols + k0 + kl;
    uint2 h, l;
    __builtin_memcpy(&h, qhi + xoff, 8);
    __builtin_memcpy(&l, qlo + xoff, 8);
    s.a0[0] = make_float4(__uint_as_float(h.x), __uint_as_float(h.y),
                          __uint_as_float(l.x), __uint_as_float(l.y));
    s.a0[1].x = qs1[static_cast<size_t>(k0 >> 5) * m + gt];
    s.hb = 0;
    s.w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128) {
        const int rl = tid >> 1;
        const int half = tid & 1;
        const int r = min(row0 + rl, rows - 1);
        const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes +
                              static_cast<size_t>(k0 >> 5) * 34;
        __builtin_memcpy(&s.hb, blk, 2);
        __builtin_memcpy(&s.w, blk + 2 + half * 16, 16);
    }
}

template <bool TwoLevel>
__device__ __forceinline__ void sdot_stage_store_onfly(
    uint8_t * __restrict__ ahi, uint8_t * __restrict__ alo,
    float * __restrict__ s1h, uint8_t * __restrict__ bs,
    float * __restrict__ bd, int tid, const SdotStage & s) {
    const int t = tid >> 2;
    const int kl = (tid & 3) * 8;
    sdot_quant_8<TwoLevel>(s.a0[0], s.a0[1], t, kl, ahi, alo, s1h, kAS);
    if (tid < 128) {
        const int rl = tid >> 1;
        const int half = tid & 1;
        const uint2 w0 = make_uint2(__float_as_uint(s.w.x),
                                    __float_as_uint(s.w.y));
        const uint2 w1 = make_uint2(__float_as_uint(s.w.z),
                                    __float_as_uint(s.w.w));
        uint8_t * brow = bs + rl * kBS + half * 16;
        __builtin_memcpy(brow + 0, &w0, 8);
        __builtin_memcpy(brow + 8, &w1, 8);
        bd[rl] = q8_scale_bits(s.hb);
    }
}

template <bool TwoLevel>
__device__ __forceinline__ void sdot_stage_store_pre(
    uint8_t * __restrict__ ahi, uint8_t * __restrict__ alo,
    float * __restrict__ s1h, uint8_t * __restrict__ bs,
    float * __restrict__ bd, int tid, const SdotStage & s) {
    const int t = tid >> 2;
    const int kl = (tid & 3) * 8;
    const uint2 h = make_uint2(__float_as_uint(s.a0[0].x),
                               __float_as_uint(s.a0[0].y));
    __builtin_memcpy(&ahi[t * kAS + kl], &h, 8);
    if constexpr (TwoLevel) {
        const uint2 l = make_uint2(__float_as_uint(s.a0[0].z),
                                   __float_as_uint(s.a0[0].w));
        __builtin_memcpy(&alo[t * kAS + kl], &l, 8);
    }
    s1h[t] = s.a0[1].x;
    if (tid < 128) {
        const int rl = tid >> 1;
        const int half = tid & 1;
        const uint2 w0 = make_uint2(__float_as_uint(s.w.x),
                                    __float_as_uint(s.w.y));
        const uint2 w1 = make_uint2(__float_as_uint(s.w.z),
                                    __float_as_uint(s.w.w));
        uint8_t * brow = bs + rl * kBS + half * 16;
        __builtin_memcpy(brow + 0, &w0, 8);
        __builtin_memcpy(brow + 8, &w1, 8);
        bd[rl] = q8_scale_bits(s.hb);
    }
}

template <bool TwoLevel, int TY_>
__device__ __forceinline__ void sdot_compute(
    float acc[4][4], const uint8_t * __restrict__ ahi,
    const uint8_t * __restrict__ alo, const float * __restrict__ s1h,
    const uint8_t * __restrict__ bs, const float * __restrict__ bd,
    int c_tx, int c_ty) {
    const int tok[4] = {4 * c_ty, 4 * c_ty + 1, 4 * c_ty + 2, 4 * c_ty + 3};
    const int row[4] = {c_tx, c_tx + 16, c_tx + 32, c_tx + 48};
    int32_t sh[4][4];
    int32_t sl[4][4];
    #pragma unroll
    for (int kw2 = 0; kw2 < 4; ++kw2) {
        int32_t b[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            __builtin_memcpy(&b[j][0], &bs[row[j] * kBS + kw2 * 8], 8);
        int32_t ah[4][2];
        int32_t al[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __builtin_memcpy(&ah[i][0], &ahi[tok[i] * kAS + kw2 * 8], 8);
            if constexpr (TwoLevel)
                __builtin_memcpy(&al[i][0], &alo[tok[i] * kAS + kw2 * 8], 8);
        }
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            if (kw2 == 0 && w == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sh[i][j] = __builtin_amdgcn_sdot4(ah[i][w], b[j][w], 0, 0);
                        if constexpr (TwoLevel)
                            sl[i][j] = __builtin_amdgcn_sdot4(al[i][w], b[j][w], 0, 0);
                    }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sh[i][j] = __builtin_amdgcn_sdot4(ah[i][w], b[j][w], sh[i][j], 0);
                        if constexpr (TwoLevel)
                            sl[i][j] = __builtin_amdgcn_sdot4(al[i][w], b[j][w], sl[i][j], 0);
                    }
            }
        }
    }
    float s1[4], d[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s1[i] = s1h[tok[i]];
    #pragma unroll
    for (int j = 0; j < 4; ++j) d[j] = bd[row[j]];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t comb = sh[i][j];
            if constexpr (TwoLevel) {
                const int32_t k254 = 254;
                asm("v_mad_i32_i24 %0, %1, %2, %3"
                    : "=v"(comb) : "v"(comb), "s"(k254), "v"(sl[i][j]));
            }
            acc[i][j] = fmaf(d[j] * s1[i], static_cast<float>(comb), acc[i][j]);
        }
    }
}

template <int TY_>
__device__ __forceinline__ void sdot_store_out(
    const float acc[4][4], float * __restrict__ dst, int rows, int m,
    int row0, int tok0, bool full_row, bool full_tok, int c_tx, int c_ty) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty * 4 + i;
        if (!full_tok && gt >= m) continue;
        float * rowp = dst + static_cast<size_t>(gt) * rows + row0 + c_tx;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gr = row0 + c_tx + j * 16;
            if (full_row || gr < rows) rowp[j * 16] = acc[i][j];
        }
    }
}

template <bool TwoLevel, bool PreQuant, int BM_>
__global__ __launch_bounds__(BM_ == 64 ? 256 : 128) void prefill_q8_sdot_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    float * __restrict__ ws, const uint8_t * __restrict__ qhi,
    const uint8_t * __restrict__ qlo, const float * __restrict__ qs1,
    int rows, int cols, int m, int k_per_split, int n_split) {
    constexpr int TY_ = BM_ / 4;
    constexpr int kABufB = BM_ * kAS;
    constexpr int kLoSize = TwoLevel ? 2 * kABufB : 1;
    __shared__ __align__(16) uint8_t s_ahi[2 * kABufB];
    __shared__ __align__(16) uint8_t s_alo[kLoSize];
    __shared__ __align__(16) float s_s1h[2 * BM_];
    __shared__ __align__(16) uint8_t s_bs[2 * kBBuf];
    __shared__ __align__(16) float s_bd[2 * kBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int tok0 = static_cast<int>(blockIdx.z) * BM_;
    const int k_start = split * k_per_split;
    const int k_end = min(cols, k_start + k_per_split);
    const bool full_row = (row0 + kBN <= rows);
    const bool full_tok = (tok0 + BM_ <= m);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int c_tx = tid & 15;
    const int c_ty = tid >> 4;
    if (k_start < k_end) {
        SdotStage regs;
        if constexpr (PreQuant) {
            sdot_stage_load_pre(wb, row_bytes, qhi, qlo, qs1, rows, m, cols,
                                row0, tok0, k_start, tid, regs);
            sdot_stage_store_pre<TwoLevel>(&s_ahi[0], &s_alo[0], &s_s1h[0],
                                           &s_bs[0], &s_bd[0], tid, regs);
        } else {
            sdot_stage_load_onfly(wb, row_bytes, x, rows, m, cols, row0, tok0,
                                  k_start, tid, regs);
            sdot_stage_store_onfly<TwoLevel>(&s_ahi[0], &s_alo[0], &s_s1h[0],
                                             &s_bs[0], &s_bd[0], tid, regs);
        }
        __syncthreads();
        int buf = 0;
        for (int k0 = k_start; k0 < k_end; k0 += kBK) {
            const int kn = k0 + kBK;
            const bool more = (kn < k_end);
            if constexpr (PreQuant) {
                if (more)
                    sdot_stage_load_pre(wb, row_bytes, qhi, qlo, qs1, rows, m,
                                        cols, row0, tok0, kn, tid, regs);
                sdot_compute<TwoLevel, TY_>(
                    acc, &s_ahi[buf * kABufB], &s_alo[buf * kABufB],
                    &s_s1h[buf * BM_], &s_bs[buf * kBBuf],
                    &s_bd[buf * kBN], c_tx, c_ty);
                if (more) {
                    const int nb = buf ^ 1;
                    sdot_stage_store_pre<TwoLevel>(
                        &s_ahi[nb * kABufB], &s_alo[nb * kABufB],
                        &s_s1h[nb * BM_], &s_bs[nb * kBBuf],
                        &s_bd[nb * kBN], tid, regs);
                    __syncthreads();
                    buf = nb;
                }
            } else {
                sdot_compute<TwoLevel, TY_>(
                    acc, &s_ahi[buf * kABufB], &s_alo[buf * kABufB],
                    &s_s1h[buf * BM_], &s_bs[buf * kBBuf],
                    &s_bd[buf * kBN], c_tx, c_ty);
                if (more) {
                    const int nb = buf ^ 1;
                    sdot_stage_load_onfly(wb, row_bytes, x, rows, m, cols,
                                          row0, tok0, kn, tid, regs);
                    sdot_stage_store_onfly<TwoLevel>(
                        &s_ahi[nb * kABufB], &s_alo[nb * kABufB],
                        &s_s1h[nb * BM_], &s_bs[nb * kBBuf],
                        &s_bd[nb * kBN], tid, regs);
                    __syncthreads();
                    buf = nb;
                }
            }
        }
    }
    float * out = (n_split > 1)
        ? ws + static_cast<size_t>(split) * m * rows
        : y;
    sdot_store_out<TY_>(acc, out, rows, m, row0, tok0, full_row, full_tok,
                        c_tx, c_ty);
}

__global__ void prefill_q8_sdot_reduce_kernel(
    const float * __restrict__ ws, float * __restrict__ y,
    size_t total, int n_split) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t total4 = total >> 2;
        if (i4 >= total4) return;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_split; ++k) {
            float4 v;
            __builtin_memcpy(&v, ws + static_cast<size_t>(k) * total +
                                  i4 * 4, 16);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        __builtin_memcpy(y + i4 * 4, &s, 16);
        return;
    }
    if (i4 >= total) return;
    float s = 0.0f;
    for (int k = 0; k < n_split; ++k)
        s += ws[static_cast<size_t>(k) * total + i4];
    y[i4] = s;
}

struct SdotSplit {
    int reff;
    int kps;
};

template <bool TwoLevel>
SdotSplit sdot_choose_split(int rows, int cols, int m, float * ws,
                            size_t ws_floats) {
    // Same split rule as the FP32 tile kernel so chunked prefill accumulates
    // in an identical fixed order.
    int n_split = 1;
    const int nbq = cols >> 5;
    const size_t qfl =
        (static_cast<size_t>(TwoLevel ? 2 : 1) * m * cols + 3) / 4 +
        static_cast<size_t>(m) * nbq;
    const bool need_pq = (ws != nullptr && rows >= SDOT_PQ_MIN_ROWS);
    static const int split_target = []() -> int {
        const char * e = std::getenv("SI_PREFILL_Q8_SDOT_BLOCKS");
        if (!e || !e[0]) return 2048;  // target output tiles at m=512 ref (~34/CU)
        return std::atoi(e);
    }();
    // Prefer at least this many columns per split (kps) once the shape has
    // enough K to split: avoids tiny K-slices for narrow-row large-K shapes
    // (e.g. 260x8192 prefers split16 over split32).  0 disables the cap.
    static const int min_kps = []() -> int {
        const char * e = std::getenv("SI_PREFILL_Q8_SDOT_MIN_KPS");
        if (!e || !e[0]) return 512;
        return std::atoi(e);
    }();
    if (cols >= 512) {
        const int bb = (rows + 63) / 64;
        if (bb < 160) {
            // Fixed reference token-block count (m=512 at BM=32) keeps the
            // split independent of m so chunk sizes accumulate in identical
            // order (chunked prefill stays bit-identical across chunk sizes).
            constexpr int kTokBlocksRef = 512 / 32;
            const int blocks = std::max(1, bb * kTokBlocksRef);
            const int target = split_target > 0
                ? split_target : ((bb <= 32) ? 512 : 256);
            int s = split_target > 0
                ? (target + blocks - 1) / blocks
                : target / std::max(1, bb);
            const int max_s = std::min(32, cols / 128);
            if (s > max_s) s = max_s;
            if (s < 1) s = 1;
            int p = 1;
            if (split_target > 0) {
                while (p < s && p < max_s) p <<= 1;
                if (p > max_s) p = max_s;
                if (min_kps > 0 && cols >= 2 * min_kps) {
                    const int cap = std::max(1, cols / min_kps);
                    while (p > cap && p > 1) p >>= 1;
                }
            } else {
                while (p * 2 <= s) p *= 2;
            }
            // Reserve prequant scratch in the workspace budget so splits are
            // chosen with prequantization enabled; halve the split if the
            // target split plus quant scratch would not fit.
            while (p >= 1) {
                const int kps_t = (cols / p + 31) / 32 * 32;
                const int reff_t = std::max(1, (cols + kps_t - 1) / kps_t);
                const size_t need = static_cast<size_t>(reff_t) *
                                    static_cast<size_t>(m) * rows;
                const size_t qneed = (reff_t > 1 && need_pq) ? qfl : 0;
                if (ws != nullptr && ws_floats >= need + qneed) {
                    n_split = reff_t;
                    break;
                }
                if (p == 1) break;
                p >>= 1;
            }
        }
    }
    int kps = cols;
    int reff = n_split;
    if (n_split > 1) {
        kps = (cols / n_split + 31) / 32 * 32;
        reff = std::max(1, (cols + kps - 1) / kps);
    }
    return {reff, kps};
}

template <bool TwoLevel>
int launch_sdot(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                const float * x, float * y, float * ws, size_t ws_floats,
                int rows, int cols, int m) {
    SdotSplit sp = sdot_choose_split<TwoLevel>(rows, cols, m, ws, ws_floats);
    const int reff = sp.reff;
    const int kps = (reff > 1) ? sp.kps : cols;

    // Scratch floats needed for the prequantized activations (hi, lo, scales).
    const int nb = cols >> 5;
    const size_t quant_floats =
        (static_cast<size_t>(TwoLevel ? 2 : 1) * m * cols + 3) / 4 +
        static_cast<size_t>(m) * nb;
    const size_t split_floats =
        (reff > 1) ? static_cast<size_t>(reff) * m * rows : 0;
    const bool use_pq = ws != nullptr && rows >= SDOT_PQ_MIN_ROWS &&
                        ws_floats >= split_floats + quant_floats;
    uint8_t * qhi = nullptr;
    uint8_t * qlo = nullptr;
    float * qs1 = nullptr;
    if (use_pq) {
        float * base = ws + split_floats;
        qhi = reinterpret_cast<uint8_t *>(base);
        qlo = qhi + static_cast<size_t>(m) * cols;
        qs1 = reinterpret_cast<float *>(
            qlo + (TwoLevel ? static_cast<size_t>(m) * cols : 0));
        const dim3 qgrid(static_cast<unsigned>((nb + 31) / 32),
                         static_cast<unsigned>(m));
        prefill_q8_sdot_quant_kernel<TwoLevel><<<qgrid, kThreads, 0, stream>>>(
            x, qhi, qlo, qs1, cols, nb, m);
    }
    const bool bm64_ok =
        (((m + 63) / 64) * 64 <= ((m + 31) / 32) * 32) && reff == 1 &&
        cols >= 1024 && rows >= 8192;
    const int bm_use = bm64_ok ? 64 : 32;
    const unsigned rowb = static_cast<unsigned>((rows + kBN - 1) / kBN);
    const dim3 grid32(rowb, static_cast<unsigned>(reff),
                      static_cast<unsigned>((m + kBM - 1) / kBM));
    const dim3 grid64(rowb, static_cast<unsigned>(reff),
                      static_cast<unsigned>((m + 63) / 64));
    if (bm_use == 64) {
        if (use_pq)
            prefill_q8_sdot_kernel<TwoLevel, true, 64>
                <<<grid64, 256, 0, stream>>>(
                    wb, row_bytes, x, y, ws, qhi, qlo, qs1, rows, cols, m, kps,
                    reff);
        else
            prefill_q8_sdot_kernel<TwoLevel, false, 64>
                <<<grid64, 256, 0, stream>>>(
                    wb, row_bytes, x, y, ws, qhi, qlo, qs1, rows, cols, m, kps,
                    reff);
    } else if (use_pq) {
        prefill_q8_sdot_kernel<TwoLevel, true, 32><<<grid32, 128, 0, stream>>>(
            wb, row_bytes, x, y, ws, qhi, qlo, qs1, rows, cols, m, kps, reff);
    } else {
        prefill_q8_sdot_kernel<TwoLevel, false, 32><<<grid32, 128, 0, stream>>>(
            wb, row_bytes, x, y, ws, qhi, qlo, qs1, rows, cols, m, kps, reff);
    }
    if (reff > 1) {
        const size_t total = static_cast<size_t>(m) * rows;
        const unsigned rblocks = static_cast<unsigned>((total + 255) / 256);
        prefill_q8_sdot_reduce_kernel<<<rblocks, 256, 0, stream>>>(
            ws, y, total, reff);
    }
    const hipError_t lerr = hipGetLastError();
    return lerr == hipSuccess ? 0 : -1000 - static_cast<int>(lerr);
}

template <bool TwoLevel>
int entry_sdot(void * stream_handle, const void * w_dev, const float * x_dev,
               float * y_dev, float * ws_dev, size_t ws_floats, int rows,
               int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    return launch_sdot<TwoLevel>(stream, wb, row_bytes, x_dev, y_dev, ws_dev,
                                 ws_floats, rows, cols, m);
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_q8_gemm_sdot4_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    return entry_sdot<true>(stream_handle, w_dev, x_dev, y_dev, ws_dev,
                            ws_floats, rows, cols, m, row_bytes);
}

extern "C" int si_hip_gfx906_prefill_q8_gemm_sdot4_1lvl_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    return entry_sdot<false>(stream_handle, w_dev, x_dev, y_dev, ws_dev,
                             ws_floats, rows, cols, m, row_bytes);
}
