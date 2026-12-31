// Shallow Infra gfx906 — lane-width-aware quantized row dot helpers for the
// grouped MoE kernels.
//
// The original dot_quant_row() always maps a full 64-lane wave to one weight
// row and lets lanes without a block accumulate zero.  For an expert down
// projection with ff=512, Q4_K/Q5_K have only two 256-element blocks, so only
// 16 of 64 lanes do useful work (25% lane utilization).  The helpers here
// generalize the same block/lane arithmetic to a configurable row width so a
// 64-lane wave can process multiple rows concurrently while preserving the
// accumulation order of the full-width path.
#pragma once

#include "core/gfx906_quant_common.h"

namespace siw1 {

__device__ __forceinline__ float warp_allreduce_sum_width(float value, int width) {
    for (int offset = width >> 1; offset > 0; offset >>= 1) {
        value += __shfl_xor(value, offset, width);
    }
    return value;
}

// Number of 64-lane wave lanes assigned to one weight row for `cols` and
// quant kind.  Returns a value in {8,16,32,64}; a non-power-of-two/oversize
// block count falls back to 64 (legacy full-wave mapping).
__host__ __device__ inline int quant_row_width_for(int kind, int cols) {
    const int block_elems = (kind == 0) ? 32 : 256;
    const int lanes_per_block = (kind == 0) ? 2 : 8;
    const int nblocks = cols / block_elems;
    const int width = lanes_per_block * nblocks;
    if (width <= 64 && width > 0 && (64 % width) == 0) return width;
    return 64;
}

// Width-aware version of dot_quant_row().  lane_in_row is in [0, row_width);
// row_width must divide 64.  With lane_in_row == lane and row_width == 64 the
// arithmetic is identical to dot_quant_row().
template <int Kind>
__device__ inline float dot_quant_row_width(
    const uint8_t * row, const float * x, int cols, int lane_in_row, int row_width) {
    float acc = 0.0f;
    if constexpr (Kind == 0) {
        const BlockQ8_0 * blocks = reinterpret_cast<const BlockQ8_0 *>(row);
        const int nblocks = cols / 32;
        const int group = lane_in_row >> 1;
        const int sub = lane_in_row & 1;
        const int blocks_per_wave = row_width >> 1;
        for (int b = group; b < nblocks; b += blocks_per_wave) {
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
        const int block_group = lane_in_row >> 3;
        const int within = lane_in_row & 7;
        const int chunk = within >> 1;
        const int half = within & 1;
        const int blocks_per_wave = row_width >> 3;
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        for (int b = block_group; b < nblocks; b += blocks_per_wave) {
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
        const int block_group = lane_in_row >> 3;
        const int within = lane_in_row & 7;
        const int chunk = within >> 1;
        const int half = within & 1;
        const int blocks_per_wave = row_width >> 3;
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * chunk));
        const uint8_t u2 = static_cast<uint8_t>(1u << (2 * chunk + 1));
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        for (int b = block_group; b < nblocks; b += blocks_per_wave) {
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
        const int block_group = lane_in_row >> 3;
        const int within = lane_in_row & 7;
        const int half = within >> 2;
        const int quarter = within & 3;
        const int shift = quarter * 2;
        const int blocks_per_wave = row_width >> 3;
        for (int b = block_group; b < nblocks; b += blocks_per_wave) {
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

// Q4_K gate/up row pair: share every x float4 load between the gate and up
// matrices of the same expert row.  Accumulation order per accumulator is the
// same as dot_quant_row_width<1>(..., lane, 64).
__device__ inline void dot_quant_row_pair_q4k_lanes64(
    const uint8_t * row_a, const uint8_t * row_b, const float * x, int cols,
    int lane, float & acc_a, float & acc_b) {
    const BlockQ4K * blocks_a = reinterpret_cast<const BlockQ4K *>(row_a);
    const BlockQ4K * blocks_b = reinterpret_cast<const BlockQ4K *>(row_b);
    const int nblocks = cols / 256;
    const int block_group = lane >> 3;
    const int within = lane & 7;
    const int chunk = within >> 1;
    const int half = within & 1;
    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
    for (int b = block_group; b < nblocks; b += 8) {
        const BlockQ4K & blk_a = blocks_a[b];
        const BlockQ4K & blk_b = blocks_b[b];
        const float d_a = fp16_to_f32(blk_a.d);
        const float dmin_a = fp16_to_f32(blk_a.dmin);
        const float d_b = fp16_to_f32(blk_b.d);
        const float dmin_b = fp16_to_f32(blk_b.dmin);
        get_scale_min_k4(chunk * 2 + 0, blk_a.scales, sc0, m0);
        get_scale_min_k4(chunk * 2 + 1, blk_a.scales, sc1, m1);
        const float d1a = d_a * static_cast<float>(sc0);
        const float min1a = dmin_a * static_cast<float>(m0);
        const float d2a = d_a * static_cast<float>(sc1);
        const float min2a = dmin_a * static_cast<float>(m1);
        get_scale_min_k4(chunk * 2 + 0, blk_b.scales, sc0, m0);
        get_scale_min_k4(chunk * 2 + 1, blk_b.scales, sc1, m1);
        const float d1b = d_b * static_cast<float>(sc0);
        const float min1b = dmin_b * static_cast<float>(m0);
        const float d2b = d_b * static_cast<float>(sc1);
        const float min2b = dmin_b * static_cast<float>(m1);
        union U32x4Bytes qa, qb;
        qa.v = *reinterpret_cast<const uint4 *>(blk_a.qs + chunk * 32 + half * 16);
        qb.v = *reinterpret_cast<const uint4 *>(blk_b.qs + chunk * 32 + half * 16);
        const int base_low = b * 256 + chunk * 64 + half * 16;
        const int base_high = base_low + 32;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xl = *reinterpret_cast<const float4 *>(x + base_low + k * 4);
            const float4 xh = *reinterpret_cast<const float4 *>(x + base_high + k * 4);
            const uint8_t a0 = qa.b[k * 4 + 0];
            const uint8_t a1 = qa.b[k * 4 + 1];
            const uint8_t a2 = qa.b[k * 4 + 2];
            const uint8_t a3 = qa.b[k * 4 + 3];
            const uint8_t b0 = qb.b[k * 4 + 0];
            const uint8_t b1 = qb.b[k * 4 + 1];
            const uint8_t b2 = qb.b[k * 4 + 2];
            const uint8_t b3 = qb.b[k * 4 + 3];
            acc_a += (d1a * static_cast<float>(a0 & 0x0F) - min1a) * xl.x;
            acc_a += (d1a * static_cast<float>(a1 & 0x0F) - min1a) * xl.y;
            acc_a += (d1a * static_cast<float>(a2 & 0x0F) - min1a) * xl.z;
            acc_a += (d1a * static_cast<float>(a3 & 0x0F) - min1a) * xl.w;
            acc_a += (d2a * static_cast<float>(a0 >> 4) - min2a) * xh.x;
            acc_a += (d2a * static_cast<float>(a1 >> 4) - min2a) * xh.y;
            acc_a += (d2a * static_cast<float>(a2 >> 4) - min2a) * xh.z;
            acc_a += (d2a * static_cast<float>(a3 >> 4) - min2a) * xh.w;
            acc_b += (d1b * static_cast<float>(b0 & 0x0F) - min1b) * xl.x;
            acc_b += (d1b * static_cast<float>(b1 & 0x0F) - min1b) * xl.y;
            acc_b += (d1b * static_cast<float>(b2 & 0x0F) - min1b) * xl.z;
            acc_b += (d1b * static_cast<float>(b3 & 0x0F) - min1b) * xl.w;
            acc_b += (d2b * static_cast<float>(b0 >> 4) - min2b) * xh.x;
            acc_b += (d2b * static_cast<float>(b1 >> 4) - min2b) * xh.y;
            acc_b += (d2b * static_cast<float>(b2 >> 4) - min2b) * xh.z;
            acc_b += (d2b * static_cast<float>(b3 >> 4) - min2b) * xh.w;
        }
    }
}

}  // namespace siw1