#include "moe/gfx906_moe_ops_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdlib>

namespace {
__device__ __forceinline__ unsigned long long router_argmax_key(float v, int e) {
    if (v == -INFINITY) return 0ULL;
    return (static_cast<unsigned long long>(__float_as_uint(v)) << 32) |
           static_cast<uint32_t>(0xFFFFFFFFu - static_cast<uint32_t>(e));
}

__global__ void __launch_bounds__(64) moe_router_topk_wave_kernel(
    const float * __restrict__ logits, float * __restrict__ probs,
    int32_t * __restrict__ topk_ids, float * __restrict__ topk_weights,
    int n_experts, int top_k, float renorm_floor, int renorm) {
    const int t = blockIdx.x;
    const size_t off = static_cast<size_t>(t) * n_experts;
    const float * lr = logits + off;
    float * pr = probs + off;
    int32_t * ids = topk_ids + static_cast<size_t>(t) * top_k;
    float * wts = topk_weights + static_cast<size_t>(t) * top_k;
    const int lane = threadIdx.x;

    float mx = -INFINITY;
    for (int e = lane; e < n_experts; e += 64) mx = fmaxf(mx, lr[e]);
    #pragma unroll
    for (int d = 32; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float sum = 0.0f;
    for (int e = lane; e < n_experts; e += 64) {
        const float v = expf(lr[e] - mx);
        pr[e] = v;
        sum += v;
    }
    #pragma unroll
    for (int d = 32; d > 0; d >>= 1) sum += __shfl_xor(sum, d, 64);
    const float inv = 1.0f / sum;
    const int e0 = lane, e1 = lane + 64, e2 = lane + 128, e3 = lane + 192;
    float v0 = (e0 < n_experts) ? (pr[e0] * inv) : -INFINITY;
    float v1 = (e1 < n_experts) ? (pr[e1] * inv) : -INFINITY;
    float v2 = (e2 < n_experts) ? (pr[e2] * inv) : -INFINITY;
    float v3 = (e3 < n_experts) ? (pr[e3] * inv) : -INFINITY;
    if (e0 < n_experts) pr[e0] = v0;
    if (e1 < n_experts) pr[e1] = v1;
    if (e2 < n_experts) pr[e2] = v2;
    if (e3 < n_experts) pr[e3] = v3;

    double wsum = 0.0;
    for (int k = 0; k < top_k; ++k) {
        const float bv = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        int be = INT32_MAX;
        if (v3 == bv) be = e3;
        if (v2 == bv && e2 < be) be = e2;
        if (v1 == bv && e1 < be) be = e1;
        if (v0 == bv && e0 < be) be = e0;
        unsigned long long bestk = router_argmax_key(bv, be);
        #pragma unroll
        for (int d = 32; d > 0; d >>= 1) {
            const unsigned long long o = __shfl_xor(bestk, d, 64);
            if (o > bestk) bestk = o;
        }
        const int cid = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(bestk & 0xFFFFFFFFu));
        const float cw = __uint_as_float(static_cast<uint32_t>(bestk >> 32));
        if (cid == e0) v0 = -INFINITY;
        if (cid == e1) v1 = -INFINITY;
        if (cid == e2) v2 = -INFINITY;
        if (cid == e3) v3 = -INFINITY;
        if (lane == 0) {
            ids[k] = cid;
            wts[k] = cw;
        }
        wsum += static_cast<double>(cw);
    }
    if (renorm) {
        const double d = wsum < static_cast<double>(renorm_floor) ? static_cast<double>(renorm_floor) : wsum;
        const float denom = static_cast<float>(d);
        for (int k = lane; k < top_k; k += 64) wts[k] /= denom;
    }
}


__global__ void moe_softmax_f32_kernel(
    const float * __restrict__ logits, float * __restrict__ probs,
    int n_experts) {
    const int t = blockIdx.x;
    const size_t off = static_cast<size_t>(t) * n_experts;
    const float * lr = logits + off;
    float * pr = probs + off;

    float mx = -INFINITY;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) mx = fmaxf(mx, lr[e]);
    mx = w3::block_max_f32(mx);

    float sum = 0.0f;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        const float v = expf(lr[e] - mx);
        pr[e] = v;
        sum += v;
    }
    sum = w3::block_sum_f32(sum);
    const float inv = 1.0f / sum;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) pr[e] *= inv;
}

__device__ __forceinline__ void moe_topk_renorm_block_f32(
    const float * pr, int32_t * ids, float * wts, int n_experts, int top_k,
    float renorm_floor, int renorm) {
    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best = INT32_MAX;
        for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
            bool used = false;
            for (int j = 0; j < k; ++j) {
                if (ids[j] == e) { used = true; break; }
            }
            if (used) continue;
            const float v = pr[e];
            if (v > best_v || (v == best_v && e < best)) {
                best_v = v;
                best = e;
            }
        }
        float out_v = -INFINITY;
        int out_i = INT32_MAX;
        w3::block_argmax_f32(best_v, best, &out_v, &out_i);
        if (threadIdx.x == 0) {
            ids[k] = out_i;
            wts[k] = out_v;
        }
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    if (renorm) {
        double wsum = 0.0;
        for (int k = 0; k < top_k; ++k) wsum += wts[k];
        const float denom = static_cast<float>(
            wsum < static_cast<double>(renorm_floor) ? renorm_floor : wsum);
        for (int k = 0; k < top_k; ++k) wts[k] /= denom;
    }
}

__global__ void moe_topk_renorm_f32_kernel(
    const float * __restrict__ probs, int32_t * __restrict__ topk_ids,
    float * __restrict__ topk_weights, int n_experts, int top_k,
    float renorm_floor, int renorm) {
    const int t = blockIdx.x;
    const float * pr = probs + static_cast<size_t>(t) * n_experts;
    int32_t * ids = topk_ids + static_cast<size_t>(t) * top_k;
    float * wts = topk_weights + static_cast<size_t>(t) * top_k;
    moe_topk_renorm_block_f32(pr, ids, wts, n_experts, top_k, renorm_floor,
                              renorm);
}

__global__ void moe_router_softmax_topk_f32_kernel(
    const float * __restrict__ logits, float * __restrict__ probs,
    int32_t * __restrict__ topk_ids, float * __restrict__ topk_weights,
    int n_experts, int top_k, float renorm_floor, int renorm) {
    const int t = blockIdx.x;
    const size_t off = static_cast<size_t>(t) * n_experts;
    const float * lr = logits + off;
    float * pr = probs + off;

    // Same block reductions and loop order as moe_softmax_f32_kernel so the
    // fused path produces numerics identical to the separate launches.
    float mx = -INFINITY;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) mx = fmaxf(mx, lr[e]);
    mx = w3::block_max_f32(mx);

    float sum = 0.0f;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        const float v = expf(lr[e] - mx);
        pr[e] = v;
        sum += v;
    }
    sum = w3::block_sum_f32(sum);
    const float inv = 1.0f / sum;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) pr[e] *= inv;
    __syncthreads();

    int32_t * ids = topk_ids + static_cast<size_t>(t) * top_k;
    float * wts = topk_weights + static_cast<size_t>(t) * top_k;
    moe_topk_renorm_block_f32(pr, ids, wts, n_experts, top_k, renorm_floor,
                              renorm);
}

__global__ void moe_shared_gate_f32_kernel(
    const float * __restrict__ x, const float * __restrict__ gate_inp,
    float * __restrict__ shared_gate, int hidden) {
    const int t = blockIdx.x;
    const float * xr = x + static_cast<size_t>(t) * hidden;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) dot += xr[d] * gate_inp[d];
    dot = w3::block_sum_f32(dot);
    if (threadIdx.x == 0) shared_gate[t] = w3::sigmoid_stable_f32(dot);
}

__global__ void moe_shared_scale_add_f32_kernel(
    float * __restrict__ out, const float * __restrict__ shared_down,
    const float * __restrict__ shared_gate, int hidden) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    const size_t idx = static_cast<size_t>(t) * hidden + d;
    out[idx] += shared_down[idx] * shared_gate[t];
}

__global__ void moe_weighted_combine_f32_kernel(
    float * __restrict__ out, const float * __restrict__ expert_down,
    const float * __restrict__ weights, int top_k, int hidden, int initialize) {
    const int t = blockIdx.x;
    const size_t out_off = static_cast<size_t>(t) * hidden;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = initialize ? 0.0f : out[out_off + d];
        for (int k = 0; k < top_k; ++k) {
            const size_t down_idx = (static_cast<size_t>(t) * top_k + k) * hidden + d;
            acc += weights[static_cast<size_t>(t) * top_k + k] * expert_down[down_idx];
        }
        out[out_off + d] = acc;
    }
}

int launch_error(hipError_t err) {
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

}  // namespace

extern "C" int si_hip_gfx906_moe_softmax_f32(
    void * stream, const float * logits, float * probs, int tokens, int n_experts) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!logits || !probs || tokens <= 0 || n_experts <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    moe_softmax_f32_kernel<<<tokens, w3::kBlockThreads, 0, s>>>(logits, probs, n_experts);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_moe_topk_renorm_f32(
    void * stream, const float * probs, int32_t * topk_ids, float * topk_weights,
    int tokens, int n_experts, int top_k, float renorm_floor, int renorm) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!probs || !topk_ids || !topk_weights || tokens <= 0 || n_experts <= 0 ||
        top_k <= 0 || top_k > n_experts || renorm_floor <= 0.0f) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    moe_topk_renorm_f32_kernel<<<tokens, w3::kBlockThreads, 0, s>>>(
        probs, topk_ids, topk_weights, n_experts, top_k, renorm_floor, renorm);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_moe_router_softmax_topk_f32(
    void * stream, const float * logits, float * probs,
    int32_t * topk_ids, float * topk_weights, int tokens, int n_experts,
    int top_k, float renorm_floor, int renorm) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!logits || !probs || !topk_ids || !topk_weights || tokens <= 0 ||
        n_experts <= 0 || top_k <= 0 || top_k > n_experts ||
        renorm_floor <= 0.0f) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    static const bool wave_topk = [] {
        const char * e = std::getenv("SI_FAST_TOPK");
        return !(e && e[0] == '0');
    }();
    if (wave_topk && n_experts <= 256) {
        moe_router_topk_wave_kernel<<<tokens, 64, 0, s>>>(
            logits, probs, topk_ids, topk_weights, n_experts, top_k, renorm_floor,
            renorm);
    } else {
        moe_router_softmax_topk_f32_kernel<<<tokens, w3::kBlockThreads, 0, s>>>(
            logits, probs, topk_ids, topk_weights, n_experts, top_k, renorm_floor,
            renorm);
    }
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_moe_shared_gate_f32(
    void * stream, const float * x, const float * gate_inp, float * shared_gate,
    int tokens, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || !gate_inp || !shared_gate || tokens <= 0 || hidden <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    moe_shared_gate_f32_kernel<<<tokens, w3::kBlockThreads, 0, s>>>(
        x, gate_inp, shared_gate, hidden);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_moe_shared_scale_add_f32(
    void * stream, float * out, const float * shared_down, const float * shared_gate,
    int tokens, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!out || !shared_down || !shared_gate || tokens <= 0 || hidden <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    dim3 grid((hidden + w3::kBlockThreads - 1) / w3::kBlockThreads, tokens);
    moe_shared_scale_add_f32_kernel<<<grid, w3::kBlockThreads, 0, s>>>(
        out, shared_down, shared_gate, hidden);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_moe_weighted_combine_f32(
    void * stream, float * out, const float * expert_down, const float * weights,
    int tokens, int top_k, int hidden, int initialize) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!out || !expert_down || !weights || tokens <= 0 || top_k <= 0 || hidden <= 0)
        return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    moe_weighted_combine_f32_kernel<<<tokens, w3::kBlockThreads, 0, s>>>(
        out, expert_down, weights, top_k, hidden, initialize);
    return launch_error(hipGetLastError());
}
