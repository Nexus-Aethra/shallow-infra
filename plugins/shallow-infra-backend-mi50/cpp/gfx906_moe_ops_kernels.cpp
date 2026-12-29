#include "gfx906_moe_ops_abi.h"
#include "mi50_card_api.h"
#include "gfx906_w3_common.h"

#include <hip/hip_runtime.h>
#include <cmath>

namespace {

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

__global__ void moe_topk_renorm_f32_kernel(
    const float * __restrict__ probs, int32_t * __restrict__ topk_ids,
    float * __restrict__ topk_weights, int n_experts, int top_k,
    float renorm_floor, int renorm) {
    const int t = blockIdx.x;
    const float * pr = probs + static_cast<size_t>(t) * n_experts;
    int32_t * ids = topk_ids + static_cast<size_t>(t) * top_k;
    float * wts = topk_weights + static_cast<size_t>(t) * top_k;

    if (threadIdx.x != 0) return;
    // Selection is deterministic and O(k*E); router expert counts are small
    // enough for the decode path and this avoids a second global sorting buffer.
    for (int k = 0; k < top_k; ++k) {
        int best = -1;
        float best_v = -INFINITY;
        for (int e = 0; e < n_experts; ++e) {
            bool used = false;
            for (int j = 0; j < k; ++j) {
                if (ids[j] == e) { used = true; break; }
            }
            if (used) continue;
            const float v = pr[e];
            if (v > best_v || (v == best_v && (best < 0 || e < best))) {
                best_v = v;
                best = e;
            }
        }
        ids[k] = best;
        wts[k] = best_v;
    }

    if (renorm) {
        double wsum = 0.0;
        for (int k = 0; k < top_k; ++k) wsum += wts[k];
        const float denom = static_cast<float>(
            wsum < static_cast<double>(renorm_floor) ? renorm_floor : wsum);
        for (int k = 0; k < top_k; ++k) wts[k] /= denom;
    }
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

    if (threadIdx.x != 0) return;
    int32_t * ids = topk_ids + static_cast<size_t>(t) * top_k;
    float * wts = topk_weights + static_cast<size_t>(t) * top_k;
    // Same deterministic O(k*E) selection and tie-breaking as the separate
    // top-k kernel.
    for (int k = 0; k < top_k; ++k) {
        int best = -1;
        float best_v = -INFINITY;
        for (int e = 0; e < n_experts; ++e) {
            bool used = false;
            for (int j = 0; j < k; ++j) {
                if (ids[j] == e) { used = true; break; }
            }
            if (used) continue;
            const float v = pr[e];
            if (v > best_v || (v == best_v && (best < 0 || e < best))) {
                best_v = v;
                best = e;
            }
        }
        ids[k] = best;
        wts[k] = best_v;
    }
    if (renorm) {
        double wsum = 0.0;
        for (int k = 0; k < top_k; ++k) wsum += wts[k];
        const float denom = static_cast<float>(
            wsum < static_cast<double>(renorm_floor) ? renorm_floor : wsum);
        for (int k = 0; k < top_k; ++k) wts[k] /= denom;
    }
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
    moe_topk_renorm_f32_kernel<<<tokens, 1, 0, s>>>(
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
    moe_router_softmax_topk_f32_kernel<<<tokens, w3::kBlockThreads, 0, s>>>(
        logits, probs, topk_ids, topk_weights, n_experts, top_k, renorm_floor,
        renorm);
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
