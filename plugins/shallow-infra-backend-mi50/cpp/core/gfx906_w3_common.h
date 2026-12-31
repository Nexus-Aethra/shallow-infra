// Shared device helpers for W3 f32 vector/GDN/MoE/PLE kernels.
// This header is internal to the HIP helper library; public ABI headers are
// gfx906_<topic>_abi.h.  All reductions use runtime lengths.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace w3 {

constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * 64;

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 32; off > 0; off >>= 1)
        v += __shfl_down(v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    for (int off = 32; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down(v, off));
    return v;
}

constexpr int kMaxWarpsPerBlock = 16;  // supports up to 1024 threads/block

__device__ __forceinline__ float block_sum_f32(float v) {
    __shared__ float warp_part[kMaxWarpsPerBlock];
    const int lane = threadIdx.x & 63;
    const int wid = threadIdx.x >> 6;
    const int nwarps = (static_cast<int>(blockDim.x) + 63) / 64;
    v = warp_sum_f32(v);
    if (lane == 0) warp_part[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < nwarps) ? warp_part[lane] : 0.0f;
        v = warp_sum_f32(v);
    }
    __shared__ float result;
    if (threadIdx.x == 0) result = v;
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_max_f32(float v) {
    __shared__ float warp_part[kWarpsPerBlock];
    const int lane = threadIdx.x & 63;
    const int wid = threadIdx.x >> 6;
    v = warp_max_f32(v);
    if (lane == 0) warp_part[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = (lane < kWarpsPerBlock) ? warp_part[lane] : -INFINITY;
        v = warp_max_f32(v);
    }
    __shared__ float result;
    if (threadIdx.x == 0) result = v;
    __syncthreads();
    return result;
}

__device__ __forceinline__ void block_argmax_f32(
    float value, int index, float * best_value, int * best_index) {
    __shared__ float warp_best_val[kWarpsPerBlock];
    __shared__ int warp_best_idx[kWarpsPerBlock];
    const int lane = threadIdx.x & 63;
    const int wid = threadIdx.x >> 6;

    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_down(value, off);
        const int oi = __shfl_down(index, off);
        if (ov > value || (ov == value && oi < index)) {
            value = ov;
            index = oi;
        }
    }
    if (lane == 0) {
        warp_best_val[wid] = value;
        warp_best_idx[wid] = index;
    }
    __syncthreads();
    if (wid == 0) {
        if (lane < kWarpsPerBlock) {
            value = warp_best_val[lane];
            index = warp_best_idx[lane];
        } else {
            value = -INFINITY;
            index = INT32_MAX;
        }
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_down(value, off);
            const int oi = __shfl_down(index, off);
            if (ov > value || (ov == value && oi < index)) {
                value = ov;
                index = oi;
            }
        }
    }
    __shared__ float out_val;
    __shared__ int out_idx;
    if (threadIdx.x == 0) {
        out_val = value;
        out_idx = index;
    }
    __syncthreads();
    *best_value = out_val;
    *best_index = out_idx;
}

__device__ __forceinline__ float sigmoid_stable_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float silu_stable_f32(float x) {
    return x * sigmoid_stable_f32(x);
}

__device__ __forceinline__ float softplus_stable_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

}  // namespace w3
