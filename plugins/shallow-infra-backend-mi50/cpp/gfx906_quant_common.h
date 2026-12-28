// Shallow Infra gfx906 — shared GGUF-quant device helpers for the W1 GEMM and
// grouped-MoE kernels.  This header is internal to the helper library: it is
// included by gfx906_gemm_kernels.cpp and gfx906_moe_grouped.cpp only.
//
// The block layouts are the exact GGML/GGUF layouts used by the Qwen4 GGUF
// (Q8_0 34 B / Q4_K 144 B / Q5_K 176 B / Q6_K 210 B per block).  Weight rows
// are stored back-to-back with no per-row padding beyond the block alignment.
//
// All device routines here are warp-collective: every lane must call them with
// the same `lane` (0..63); the caller performs the final warp reduction.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstddef>

namespace siw1 {

constexpr int kThreads = 256;
constexpr int kWarp = 64;
constexpr int kWarpsPerBlock = kThreads / kWarp;  // 4

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct BlockQ5K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "unexpected Q8_0 block size");
static_assert(sizeof(BlockQ4K) == 144, "unexpected Q4_K block size");
static_assert(sizeof(BlockQ5K) == 176, "unexpected Q5_K block size");
static_assert(sizeof(BlockQ6K) == 210, "unexpected Q6_K block size");

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    union {
        uint32_t u;
        float f;
    } bits{};
    if (exp == 0) {
        if (mant == 0) {
            bits.u = sign;
            return bits.f;
        }
        const float subnormal = static_cast<float>(mant) * 5.9604644775390625e-8f;
        return sign ? -subnormal : subnormal;
    }
    if (exp == 31) {
        bits.u = sign | 0x7F800000u | (mant << 13);
        return bits.f;
    }
    bits.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return bits.f;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    union {
        uint32_t u;
        float f;
    } v{};
    v.u = static_cast<uint32_t>(b) << 16;
    return v.f;
}

__device__ __forceinline__ float warp_allreduce_sum(float value) {
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        value += __shfl_xor(value, offset, kWarp);
    }
    return value;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

union U32x4Bytes {
    uint4 v;
    uint8_t b[16];
};

// GGUF numeric w_type -> internal kind.  Returns -1 for unsupported types.
inline int kind_from_wtype(int w_type) {
    switch (w_type) {
        case 8:  return 0;  // Q8_0
        case 12: return 1;  // Q4_K
        case 13: return 2;  // Q5_K
        case 14: return 3;  // Q6_K
        default: return -1;
    }
}

inline int quant_block_elems(int kind) {
    return kind == 0 ? 32 : 256;
}

inline size_t quant_block_bytes(int kind) {
    switch (kind) {
        case 0:  return sizeof(BlockQ8_0);
        case 1:  return sizeof(BlockQ4K);
        case 2:  return sizeof(BlockQ5K);
        case 3:  return sizeof(BlockQ6K);
        default: return 0;
    }
}

inline size_t row_bytes_for_kind(int kind, int cols) {
    const int be = quant_block_elems(kind);
    return static_cast<size_t>(cols / be) * quant_block_bytes(kind);
}

// Per-lane partial dot product of one quantized weight row with a single
// float vector x[cols].  Ported from the validated gfx906_kernels.cpp GEMV.
template <int Kind>
__device__ inline float dot_quant_row(const uint8_t * row, const float * x, int cols, int lane) {
    float acc = 0.0f;
    if constexpr (Kind == 0) {
        const BlockQ8_0 * blocks = reinterpret_cast<const BlockQ8_0 *>(row);
        const int nblocks = cols / 32;
        const int group = lane >> 1;
        const int sub = lane & 1;
        for (int b = group; b < nblocks; b += 32) {
            const float d = fp16_to_f32(blocks[b].d);
            const int base = b * 32 + sub * 16;
            const uint8_t * qptr = reinterpret_cast<const uint8_t *>(blocks[b].qs) + sub * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + base + k * 4);
                const uint16_t lo = *reinterpret_cast<const uint16_t *>(qptr + k * 4);
                const uint16_t hi = *reinterpret_cast<const uint16_t *>(qptr + k * 4 + 2);
                const uint32_t packed = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                const float w0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
                const float w1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu));
                const float w2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu));
                const float w3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu));
                acc += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
            }
        }
    } else if constexpr (Kind == 1) {
        const BlockQ4K * blocks = reinterpret_cast<const BlockQ4K *>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;
        const int within = lane & 7;
        const int chunk = within >> 1;
        const int half = within & 1;
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        for (int b = block_group; b < nblocks; b += 8) {
            const BlockQ4K & blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const float dmin = fp16_to_f32(blk.dmin);
            get_scale_min_k4(chunk * 2 + 0, blk.scales, sc0, m0);
            get_scale_min_k4(chunk * 2 + 1, blk.scales, sc1, m1);
            const float d1 = d * static_cast<float>(sc0);
            const float min1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(sc1);
            const float min2 = dmin * static_cast<float>(m1);
            union U32x4Bytes qbytes;
            qbytes.v = *reinterpret_cast<const uint4 *>(blk.qs + chunk * 32 + half * 16);
            const int base_low = b * 256 + chunk * 64 + half * 16;
            const int base_high = base_low + 32;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xl = *reinterpret_cast<const float4 *>(x + base_low + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(x + base_high + k * 4);
                const uint8_t q0 = qbytes.b[k * 4 + 0];
                const uint8_t q1 = qbytes.b[k * 4 + 1];
                const uint8_t q2 = qbytes.b[k * 4 + 2];
                const uint8_t q3 = qbytes.b[k * 4 + 3];
                acc += (d1 * static_cast<float>(q0 & 0x0F) - min1) * xl.x;
                acc += (d1 * static_cast<float>(q1 & 0x0F) - min1) * xl.y;
                acc += (d1 * static_cast<float>(q2 & 0x0F) - min1) * xl.z;
                acc += (d1 * static_cast<float>(q3 & 0x0F) - min1) * xl.w;
                acc += (d2 * static_cast<float>(q0 >> 4) - min2) * xh.x;
                acc += (d2 * static_cast<float>(q1 >> 4) - min2) * xh.y;
                acc += (d2 * static_cast<float>(q2 >> 4) - min2) * xh.z;
                acc += (d2 * static_cast<float>(q3 >> 4) - min2) * xh.w;
            }
        }
    } else if constexpr (Kind == 2) {
        const BlockQ5K * blocks = reinterpret_cast<const BlockQ5K *>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;
        const int within = lane & 7;
        const int chunk = within >> 1;
        const int half = within & 1;
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * chunk));
        const uint8_t u2 = static_cast<uint8_t>(1u << (2 * chunk + 1));
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        for (int b = block_group; b < nblocks; b += 8) {
            const BlockQ5K & blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const float dmin = fp16_to_f32(blk.dmin);
            get_scale_min_k4(chunk * 2 + 0, blk.scales, sc0, m0);
            get_scale_min_k4(chunk * 2 + 1, blk.scales, sc1, m1);
            const float d1 = d * static_cast<float>(sc0);
            const float min1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(sc1);
            const float min2 = dmin * static_cast<float>(m1);
            union U32x4Bytes qbytes, hbytes;
            qbytes.v = *reinterpret_cast<const uint4 *>(blk.qs + chunk * 32 + half * 16);
            hbytes.v = *reinterpret_cast<const uint4 *>(blk.qh + half * 16);
            const int base_low = b * 256 + chunk * 64 + half * 16;
            const int base_high = base_low + 32;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xl = *reinterpret_cast<const float4 *>(x + base_low + k * 4);
                const float4 xh = *reinterpret_cast<const float4 *>(x + base_high + k * 4);
                const uint8_t q0 = qbytes.b[k * 4 + 0];
                const uint8_t q1 = qbytes.b[k * 4 + 1];
                const uint8_t q2 = qbytes.b[k * 4 + 2];
                const uint8_t q3 = qbytes.b[k * 4 + 3];
                const uint8_t h0 = hbytes.b[k * 4 + 0];
                const uint8_t h1 = hbytes.b[k * 4 + 1];
                const uint8_t h2 = hbytes.b[k * 4 + 2];
                const uint8_t h3 = hbytes.b[k * 4 + 3];
                acc += (d1 * static_cast<float>((q0 & 0x0F) + ((h0 & u1) ? 16 : 0)) - min1) * xl.x;
                acc += (d1 * static_cast<float>((q1 & 0x0F) + ((h1 & u1) ? 16 : 0)) - min1) * xl.y;
                acc += (d1 * static_cast<float>((q2 & 0x0F) + ((h2 & u1) ? 16 : 0)) - min1) * xl.z;
                acc += (d1 * static_cast<float>((q3 & 0x0F) + ((h3 & u1) ? 16 : 0)) - min1) * xl.w;
                acc += (d2 * static_cast<float>((q0 >> 4) + ((h0 & u2) ? 16 : 0)) - min2) * xh.x;
                acc += (d2 * static_cast<float>((q1 >> 4) + ((h1 & u2) ? 16 : 0)) - min2) * xh.y;
                acc += (d2 * static_cast<float>((q2 >> 4) + ((h2 & u2) ? 16 : 0)) - min2) * xh.z;
                acc += (d2 * static_cast<float>((q3 >> 4) + ((h3 & u2) ? 16 : 0)) - min2) * xh.w;
            }
        }
    } else {
        const BlockQ6K * blocks = reinterpret_cast<const BlockQ6K *>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;
        const int within = lane & 7;
        const int half = within >> 2;
        const int quarter = within & 3;
        const int shift = quarter * 2;
        for (int b = block_group; b < nblocks; b += 8) {
            const BlockQ6K & blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const uint8_t * qlptr = blk.ql + half * 64 + ((quarter & 1) ? 32 : 0);
            const uint8_t * qhptr = blk.qh + half * 32;
            const int8_t s0 = blk.scales[half * 8 + quarter * 2 + 0];
            const int8_t s1 = blk.scales[half * 8 + quarter * 2 + 1];
            const int base = b * 256 + half * 128 + quarter * 32;
            uint16_t ql_words[16], qh_words[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                ql_words[i] = *reinterpret_cast<const uint16_t *>(qlptr + i * 2);
                qh_words[i] = *reinterpret_cast<const uint16_t *>(qhptr + i * 2);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 xv = *reinterpret_cast<const float4 *>(x + base + k * 4);
                const uint16_t ql0w = ql_words[k * 2 + 0];
                const uint16_t ql1w = ql_words[k * 2 + 1];
                const uint16_t qh0w = qh_words[k * 2 + 0];
                const uint16_t qh1w = qh_words[k * 2 + 1];
                const uint8_t ql0 = static_cast<uint8_t>(ql0w & 0xFFu);
                const uint8_t ql1 = static_cast<uint8_t>(ql0w >> 8);
                const uint8_t ql2 = static_cast<uint8_t>(ql1w & 0xFFu);
                const uint8_t ql3 = static_cast<uint8_t>(ql1w >> 8);
                const uint8_t qh0 = static_cast<uint8_t>(qh0w & 0xFFu);
                const uint8_t qh1 = static_cast<uint8_t>(qh0w >> 8);
                const uint8_t qh2 = static_cast<uint8_t>(qh1w & 0xFFu);
                const uint8_t qh3 = static_cast<uint8_t>(qh1w >> 8);
                const bool use_high_nibble = (quarter >= 2);
                const int n0 = (use_high_nibble ? (ql0 >> 4) : (ql0 & 0x0F)) | (((qh0 >> shift) & 3) << 4);
                const int n1 = (use_high_nibble ? (ql1 >> 4) : (ql1 & 0x0F)) | (((qh1 >> shift) & 3) << 4);
                const int n2 = (use_high_nibble ? (ql2 >> 4) : (ql2 & 0x0F)) | (((qh2 >> shift) & 3) << 4);
                const int n3 = (use_high_nibble ? (ql3 >> 4) : (ql3 & 0x0F)) | (((qh3 >> shift) & 3) << 4);
                const float sc = static_cast<float>(k < 4 ? s0 : s1);
                acc += d * sc * static_cast<float>(n0 - 32) * xv.x;
                acc += d * sc * static_cast<float>(n1 - 32) * xv.y;
                acc += d * sc * static_cast<float>(n2 - 32) * xv.z;
                acc += d * sc * static_cast<float>(n3 - 32) * xv.w;
            }
        }
    }
    return acc;
}

// Multi-token variant: one warp serves one weight row for TM consecutive
// tokens.  Quant bytes are decoded once and reused across the TM x vectors,
// which amortizes the weight traffic for prefill / MTP-verify GEMM (m > 1).
// x points at token t0; token j lives at x[j * cols].  mtok is the number of
// valid tokens in this group (1..TM); the caller reduces acc[0..mtok-1].
template <int Kind, int TM>
__device__ inline void dot_quant_row_multi(
    const uint8_t * row, const float * x, int cols, int lane, int mtok, float acc[TM]) {
#pragma unroll
    for (int j = 0; j < TM; ++j) acc[j] = 0.0f;

    if constexpr (Kind == 0) {
        const BlockQ8_0 * blocks = reinterpret_cast<const BlockQ8_0 *>(row);
        const int nblocks = cols / 32;
        const int group = lane >> 1;
        const int sub = lane & 1;
        for (int b = group; b < nblocks; b += 32) {
            const float d = fp16_to_f32(blocks[b].d);
            const int base = b * 32 + sub * 16;
            const uint8_t * qptr = reinterpret_cast<const uint8_t *>(blocks[b].qs) + sub * 16;
            float wv[16];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t lo = *reinterpret_cast<const uint16_t *>(qptr + k * 4);
                const uint16_t hi = *reinterpret_cast<const uint16_t *>(qptr + k * 4 + 2);
                const uint32_t packed = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                wv[k * 4 + 0] = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * d;
                wv[k * 4 + 1] = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * d;
                wv[k * 4 + 2] = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * d;
                wv[k * 4 + 3] = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu)) * d;
            }
            for (int j = 0; j < TM; ++j) {
                if (j >= mtok) break;
                const float * xj = x + static_cast<size_t>(j) * cols + base;
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 xv = *reinterpret_cast<const float4 *>(xj + k * 4);
                    s += wv[k * 4 + 0] * xv.x + wv[k * 4 + 1] * xv.y +
                         wv[k * 4 + 2] * xv.z + wv[k * 4 + 3] * xv.w;
                }
                acc[j] += s;
            }
        }
    } else if constexpr (Kind == 1 || Kind == 2) {
        const BlockQ4K * b4 = reinterpret_cast<const BlockQ4K *>(row);
        const BlockQ5K * b5 = reinterpret_cast<const BlockQ5K *>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;
        const int within = lane & 7;
        const int chunk = within >> 1;
        const int half = within & 1;
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * chunk));
        const uint8_t u2 = static_cast<uint8_t>(1u << (2 * chunk + 1));
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        for (int b = block_group; b < nblocks; b += 8) {
            float d, min1, d2, min2;
            union U32x4Bytes qbytes, hbytes;
            if constexpr (Kind == 1) {
                const BlockQ4K & blk = b4[b];
                d = fp16_to_f32(blk.d);
                const float dmin = fp16_to_f32(blk.dmin);
                get_scale_min_k4(chunk * 2 + 0, blk.scales, sc0, m0);
                get_scale_min_k4(chunk * 2 + 1, blk.scales, sc1, m1);
                d2 = d * static_cast<float>(sc1);
                min2 = dmin * static_cast<float>(m1);
                d = d * static_cast<float>(sc0);
                min1 = dmin * static_cast<float>(m0);
                qbytes.v = *reinterpret_cast<const uint4 *>(blk.qs + chunk * 32 + half * 16);
            } else {
                const BlockQ5K & blk = b5[b];
                d = fp16_to_f32(blk.d);
                const float dmin = fp16_to_f32(blk.dmin);
                get_scale_min_k4(chunk * 2 + 0, blk.scales, sc0, m0);
                get_scale_min_k4(chunk * 2 + 1, blk.scales, sc1, m1);
                d2 = d * static_cast<float>(sc1);
                min2 = dmin * static_cast<float>(m1);
                d = d * static_cast<float>(sc0);
                min1 = dmin * static_cast<float>(m0);
                qbytes.v = *reinterpret_cast<const uint4 *>(blk.qs + chunk * 32 + half * 16);
                hbytes.v = *reinterpret_cast<const uint4 *>(blk.qh + half * 16);
            }
            const int base_low = b * 256 + chunk * 64 + half * 16;
            const int base_high = base_low + 32;
            float wl[16], wh[16];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t q0 = qbytes.b[k * 4 + 0];
                const uint8_t q1 = qbytes.b[k * 4 + 1];
                const uint8_t q2 = qbytes.b[k * 4 + 2];
                const uint8_t q3 = qbytes.b[k * 4 + 3];
                if constexpr (Kind == 1) {
                    wl[k * 4 + 0] = d * static_cast<float>(q0 & 0x0F) - min1;
                    wl[k * 4 + 1] = d * static_cast<float>(q1 & 0x0F) - min1;
                    wl[k * 4 + 2] = d * static_cast<float>(q2 & 0x0F) - min1;
                    wl[k * 4 + 3] = d * static_cast<float>(q3 & 0x0F) - min1;
                    wh[k * 4 + 0] = d2 * static_cast<float>(q0 >> 4) - min2;
                    wh[k * 4 + 1] = d2 * static_cast<float>(q1 >> 4) - min2;
                    wh[k * 4 + 2] = d2 * static_cast<float>(q2 >> 4) - min2;
                    wh[k * 4 + 3] = d2 * static_cast<float>(q3 >> 4) - min2;
                } else {
                    const uint8_t h0 = hbytes.b[k * 4 + 0];
                    const uint8_t h1 = hbytes.b[k * 4 + 1];
                    const uint8_t h2 = hbytes.b[k * 4 + 2];
                    const uint8_t h3 = hbytes.b[k * 4 + 3];
                    wl[k * 4 + 0] = d * static_cast<float>((q0 & 0x0F) + ((h0 & u1) ? 16 : 0)) - min1;
                    wl[k * 4 + 1] = d * static_cast<float>((q1 & 0x0F) + ((h1 & u1) ? 16 : 0)) - min1;
                    wl[k * 4 + 2] = d * static_cast<float>((q2 & 0x0F) + ((h2 & u1) ? 16 : 0)) - min1;
                    wl[k * 4 + 3] = d * static_cast<float>((q3 & 0x0F) + ((h3 & u1) ? 16 : 0)) - min1;
                    wh[k * 4 + 0] = d2 * static_cast<float>((q0 >> 4) + ((h0 & u2) ? 16 : 0)) - min2;
                    wh[k * 4 + 1] = d2 * static_cast<float>((q1 >> 4) + ((h1 & u2) ? 16 : 0)) - min2;
                    wh[k * 4 + 2] = d2 * static_cast<float>((q2 >> 4) + ((h2 & u2) ? 16 : 0)) - min2;
                    wh[k * 4 + 3] = d2 * static_cast<float>((q3 >> 4) + ((h3 & u2) ? 16 : 0)) - min2;
                }
            }
            for (int j = 0; j < TM; ++j) {
                if (j >= mtok) break;
                const float * xj = x + static_cast<size_t>(j) * cols;
                float sl = 0.0f, sh = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 xl = *reinterpret_cast<const float4 *>(xj + base_low + k * 4);
                    const float4 xh = *reinterpret_cast<const float4 *>(xj + base_high + k * 4);
                    sl += wl[k * 4 + 0] * xl.x + wl[k * 4 + 1] * xl.y +
                          wl[k * 4 + 2] * xl.z + wl[k * 4 + 3] * xl.w;
                    sh += wh[k * 4 + 0] * xh.x + wh[k * 4 + 1] * xh.y +
                          wh[k * 4 + 2] * xh.z + wh[k * 4 + 3] * xh.w;
                }
                acc[j] += sl + sh;
            }
        }
    } else {
        const BlockQ6K * blocks = reinterpret_cast<const BlockQ6K *>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;
        const int within = lane & 7;
        const int half = within >> 2;
        const int quarter = within & 3;
        const int shift = quarter * 2;
        for (int b = block_group; b < nblocks; b += 8) {
            const BlockQ6K & blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const uint8_t * qlptr = blk.ql + half * 64 + ((quarter & 1) ? 32 : 0);
            const uint8_t * qhptr = blk.qh + half * 32;
            const int8_t s0 = blk.scales[half * 8 + quarter * 2 + 0];
            const int8_t s1 = blk.scales[half * 8 + quarter * 2 + 1];
            const int base = b * 256 + half * 128 + quarter * 32;
            uint16_t ql_words[16], qh_words[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                ql_words[i] = *reinterpret_cast<const uint16_t *>(qlptr + i * 2);
                qh_words[i] = *reinterpret_cast<const uint16_t *>(qhptr + i * 2);
            }
            float wv[32];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint16_t ql0w = ql_words[k * 2 + 0];
                const uint16_t ql1w = ql_words[k * 2 + 1];
                const uint16_t qh0w = qh_words[k * 2 + 0];
                const uint16_t qh1w = qh_words[k * 2 + 1];
                const uint8_t ql0 = static_cast<uint8_t>(ql0w & 0xFFu);
                const uint8_t ql1 = static_cast<uint8_t>(ql0w >> 8);
                const uint8_t ql2 = static_cast<uint8_t>(ql1w & 0xFFu);
                const uint8_t ql3 = static_cast<uint8_t>(ql1w >> 8);
                const uint8_t qh0 = static_cast<uint8_t>(qh0w & 0xFFu);
                const uint8_t qh1 = static_cast<uint8_t>(qh0w >> 8);
                const uint8_t qh2 = static_cast<uint8_t>(qh1w & 0xFFu);
                const uint8_t qh3 = static_cast<uint8_t>(qh1w >> 8);
                const bool use_high_nibble = (quarter >= 2);
                const int n0 = (use_high_nibble ? (ql0 >> 4) : (ql0 & 0x0F)) | (((qh0 >> shift) & 3) << 4);
                const int n1 = (use_high_nibble ? (ql1 >> 4) : (ql1 & 0x0F)) | (((qh1 >> shift) & 3) << 4);
                const int n2 = (use_high_nibble ? (ql2 >> 4) : (ql2 & 0x0F)) | (((qh2 >> shift) & 3) << 4);
                const int n3 = (use_high_nibble ? (ql3 >> 4) : (ql3 & 0x0F)) | (((qh3 >> shift) & 3) << 4);
                const float sc = static_cast<float>(k < 4 ? s0 : s1);
                wv[k * 4 + 0] = d * sc * static_cast<float>(n0 - 32);
                wv[k * 4 + 1] = d * sc * static_cast<float>(n1 - 32);
                wv[k * 4 + 2] = d * sc * static_cast<float>(n2 - 32);
                wv[k * 4 + 3] = d * sc * static_cast<float>(n3 - 32);
            }
            for (int j = 0; j < TM; ++j) {
                if (j >= mtok) break;
                const float * xj = x + static_cast<size_t>(j) * cols + base;
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 xv = *reinterpret_cast<const float4 *>(xj + k * 4);
                    s += wv[k * 4 + 0] * xv.x + wv[k * 4 + 1] * xv.y +
                         wv[k * 4 + 2] * xv.z + wv[k * 4 + 3] * xv.w;
                }
                acc[j] += s;
            }
        }
    }
}

}  // namespace siw1
