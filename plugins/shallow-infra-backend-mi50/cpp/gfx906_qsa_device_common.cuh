// Shallow Infra gfx906 QSA kernels — shared device-side helpers.
//
// Pure HIP device utilities used by both gfx906_qsa_indexer.cpp and
// gfx906_qsa_attention.cpp.  All dimensions are runtime values; nothing here
// is model-specific.  Target is gfx906 (wavefront = 64 lanes).
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace qsa_dev {

constexpr int kWave = 64;

// Full-wavefront xor reduction (sum).  All 64 lanes must call it.
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, kWave);
    }
    return v;
}

// Block-wide sum.  `scratch` must point to at least (blockDim.x / 64) floats
// of shared memory.  Returns the total on every thread.
__device__ __forceinline__ float block_sum(float v, float * scratch) {
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wid = static_cast<int>(threadIdx.x) >> 6;
    const int nwarps = static_cast<int>(blockDim.x) >> 6;
    v = wave_sum(v);
    if (lane == 0) scratch[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nwarps) ? scratch[lane] : 0.0f;
        x = wave_sum(x);
        if (lane == 0) scratch[0] = x;
    }
    __syncthreads();
    return scratch[0];
}

// In-place RMSNorm over n elements of one row.  `weight` may be null (scale
// only).  `scratch` needs (blockDim.x / 64) floats of shared memory.
__device__ __forceinline__ void rmsnorm_row(float * row, int n, const float * weight,
                                            float eps, float * scratch) {
    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
        const float v = row[i];
        ss += v * v;
    }
    const float total = block_sum(ss, scratch);
    const float inv = rsqrtf(total / static_cast<float>(n) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
        const float w = weight ? weight[i] : 1.0f;
        row[i] = row[i] * inv * w;
    }
}

// NeoX partial RoPE over the first rope_dim elements of a row, contiguous
// half-pair layout (x[i], x[i + rope_dim/2]).  Matches engine idx_rope().
__device__ __forceinline__ void rope_neox(float * row, int rope_dim, int pos, float base) {
    if (rope_dim <= 0) return;  // RoPE disabled for this layer
    const int half = rope_dim / 2;
    const float theta_scale = powf(base, -2.0f / static_cast<float>(rope_dim));
    for (int i = static_cast<int>(threadIdx.x); i < half; i += static_cast<int>(blockDim.x)) {
        // theta_i = pos * theta_scale^i (iterative recurrence in the oracle).
        const float theta = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(i));
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = row[i];
        const float x1 = row[i + half];
        row[i] = x0 * c - x1 * s;
        row[i + half] = x0 * s + x1 * c;
    }
}

// Stable sigmoid (matches the reference's sign-branched evaluation).
__device__ __forceinline__ float sigmoid_stable(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

// Order-preserving map f32 -> uint32 so unsigned integer order equals float
// order (used by the device radix top-k selection).
__device__ __forceinline__ uint32_t f32_to_ordered(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_to_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace qsa_dev
