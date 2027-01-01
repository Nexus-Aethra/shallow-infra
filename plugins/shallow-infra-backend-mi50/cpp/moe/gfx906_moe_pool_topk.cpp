// Mode A pool-masked top-k kernel: selects top-k router probabilities strictly
// among experts mapped in the resident slot_map (slot_map[e] >= 0), renormalizes
// their weights, and writes expert ids + weights directly to device assignment
// buffers so grouped MoE consumes them on the same compute stream with zero D2H.
#include "moe/gfx906_moe_ops_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kMaxPoolTopK = 64;
constexpr float kNegInfPool = -INFINITY;

__device__ __forceinline__ unsigned long long pool_argmax_key(float v, int e) {
    if (v == kNegInfPool) return 0ULL;
    return (static_cast<unsigned long long>(__float_as_uint(v)) << 32) |
           static_cast<uint32_t>(0xFFFFFFFFu - static_cast<uint32_t>(e));
}

// Single-wavefront (64 lanes) pool top-k for n_experts <= 256. Each lane owns
// four experts in registers and clears chosen registers in place. All lanes
// track the same weights locally so renorm needs zero block synchronization.
__global__ void __launch_bounds__(64) moe_pool_topk_wave_kernel(
    const float * __restrict__ probs, const int32_t * __restrict__ slot_map,
    int32_t * __restrict__ topk_ids, float * __restrict__ topk_weights,
    int n_experts, int top_k, float renorm_floor, int renorm) {
    const int t = blockIdx.x;
    const float * pr = probs + static_cast<size_t>(t) * n_experts;
    int32_t * ids = topk_ids + static_cast<size_t>(t) * top_k;
    float * wts = topk_weights + static_cast<size_t>(t) * top_k;
    const int lane = threadIdx.x;
    const int e0 = lane, e1 = lane + 64, e2 = lane + 128, e3 = lane + 192;
    float v0 = (e0 < n_experts && slot_map[e0] >= 0) ? pr[e0] : kNegInfPool;
    float v1 = (e1 < n_experts && slot_map[e1] >= 0) ? pr[e1] : kNegInfPool;
    float v2 = (e2 < n_experts && slot_map[e2] >= 0) ? pr[e2] : kNegInfPool;
    float v3 = (e3 < n_experts && slot_map[e3] >= 0) ? pr[e3] : kNegInfPool;

    double wsum = 0.0;
    int first_id = 0;
    for (int k = 0; k < top_k; ++k) {
        const float bv = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        int be = INT32_MAX;
        if (v3 == bv) be = e3;
        if (v2 == bv && e2 < be) be = e2;
        if (v1 == bv && e1 < be) be = e1;
        if (v0 == bv && e0 < be) be = e0;
        unsigned long long bestk = pool_argmax_key(bv, be);
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_xor(bestk, off, 64);
            if (o > bestk) bestk = o;
        }
        const bool valid = (bestk != 0ULL);
        int chosen_id = valid ? static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(bestk & 0xFFFFFFFFu)) : 0;
        float chosen_w = valid ? __uint_as_float(static_cast<uint32_t>(bestk >> 32)) : 0.0f;
        if (chosen_id == e0) v0 = kNegInfPool;
        if (chosen_id == e1) v1 = kNegInfPool;
        if (chosen_id == e2) v2 = kNegInfPool;
        if (chosen_id == e3) v3 = kNegInfPool;
        if (!valid || chosen_id >= n_experts) {
            chosen_id = (k > 0) ? first_id : 0;
            chosen_w = 0.0f;
        }
        if (k == 0) first_id = chosen_id;
        if (lane == 0) {
            ids[k] = chosen_id;
            wts[k] = chosen_w;
        }
        wsum += static_cast<double>(chosen_w);
    }
    if (renorm) {
        const double d = wsum < static_cast<double>(renorm_floor) ? static_cast<double>(renorm_floor) : wsum;
        const float denom = static_cast<float>(d);
        for (int k = lane; k < top_k; k += 64) wts[k] /= denom;
    }
}



// Fused router softmax + pool-masked top-k for n_experts <= 256.  Softmax
// arithmetic matches moe_router_topk_wave_kernel bit-for-bit; pool selection
// matches moe_pool_topk_wave_kernel bit-for-bit.
__global__ void __launch_bounds__(64) moe_router_pool_topk_wave_kernel(
    const float * __restrict__ logits, float * __restrict__ probs,
    const int32_t * __restrict__ slot_map,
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
    float n0 = (e0 < n_experts) ? (pr[e0] * inv) : -INFINITY;
    float n1 = (e1 < n_experts) ? (pr[e1] * inv) : -INFINITY;
    float n2 = (e2 < n_experts) ? (pr[e2] * inv) : -INFINITY;
    float n3 = (e3 < n_experts) ? (pr[e3] * inv) : -INFINITY;
    if (e0 < n_experts) pr[e0] = n0;
    if (e1 < n_experts) pr[e1] = n1;
    if (e2 < n_experts) pr[e2] = n2;
    if (e3 < n_experts) pr[e3] = n3;
    float v0 = (e0 < n_experts && slot_map[e0] >= 0) ? n0 : kNegInfPool;
    float v1 = (e1 < n_experts && slot_map[e1] >= 0) ? n1 : kNegInfPool;
    float v2 = (e2 < n_experts && slot_map[e2] >= 0) ? n2 : kNegInfPool;
    float v3 = (e3 < n_experts && slot_map[e3] >= 0) ? n3 : kNegInfPool;

    double wsum = 0.0;
    int first_id = 0;
    for (int k = 0; k < top_k; ++k) {
        const float bv = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        int be = INT32_MAX;
        if (v3 == bv) be = e3;
        if (v2 == bv && e2 < be) be = e2;
        if (v1 == bv && e1 < be) be = e1;
        if (v0 == bv && e0 < be) be = e0;
        unsigned long long bestk = pool_argmax_key(bv, be);
#pragma unroll
        for (int d = 32; d > 0; d >>= 1) {
            const unsigned long long o = __shfl_xor(bestk, d, 64);
            if (o > bestk) bestk = o;
        }
        const bool valid = (bestk != 0ULL);
        int chosen_id = valid
                            ? static_cast<int>(0xFFFFFFFFu -
                                               static_cast<uint32_t>(bestk & 0xFFFFFFFFu))
                            : 0;
        float chosen_w =
            valid ? __uint_as_float(static_cast<uint32_t>(bestk >> 32)) : 0.0f;
        if (chosen_id == e0) v0 = kNegInfPool;
        if (chosen_id == e1) v1 = kNegInfPool;
        if (chosen_id == e2) v2 = kNegInfPool;
        if (chosen_id == e3) v3 = kNegInfPool;
        if (!valid || chosen_id >= n_experts) {
            chosen_id = (k > 0) ? first_id : 0;
            chosen_w = 0.0f;
        }
        if (k == 0) first_id = chosen_id;
        if (lane == 0) {
            ids[k] = chosen_id;
            wts[k] = chosen_w;
        }
        wsum += static_cast<double>(chosen_w);
    }
    if (renorm) {
        const double d = wsum < static_cast<double>(renorm_floor)
                             ? static_cast<double>(renorm_floor)
                             : wsum;
        const float denom = static_cast<float>(d);
        for (int k = lane; k < top_k; k += 64) wts[k] /= denom;
    }
}

__global__ void moe_pool_topk_f32_kernel(
    const float * __restrict__ probs, const int32_t * __restrict__ slot_map,
    int32_t * __restrict__ topk_ids, float * __restrict__ topk_weights,
    int n_experts, int top_k, float renorm_floor, int renorm) {
    const int t = blockIdx.x;
    const float * pr = probs + static_cast<size_t>(t) * n_experts;
    int32_t * ids = topk_ids + static_cast<size_t>(t) * top_k;
    float * wts = topk_weights + static_cast<size_t>(t) * top_k;

    __shared__ int32_t s_ids[kMaxPoolTopK];

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int best = INT32_MAX;
        for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
            if (slot_map[e] < 0) continue;
            bool used = false;
            for (int j = 0; j < k; ++j) {
                if (s_ids[j] == e) { used = true; break; }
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
            int32_t chosen = 0;
            float w = 0.0f;
            if (out_i < n_experts && out_v > -INFINITY) {
                chosen = static_cast<int32_t>(out_i);
                w = out_v;
            } else if (k > 0) {
                // Fewer than k+1 mapped experts: pad with an already-mapped id
                // at zero weight so grouped MoE never reads an unmapped slot.
                chosen = s_ids[0];
                w = 0.0f;
            }
            s_ids[k] = chosen;
            ids[k] = chosen;
            wts[k] = w;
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

}  // namespace

extern "C" int si_hip_gfx906_moe_pool_topk_f32(
    void * stream, const float * probs, const int32_t * slot_map,
    int32_t * topk_ids, float * topk_weights,
    int tokens, int n_experts, int top_k, float renorm_floor, int renorm) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!probs || !slot_map || !topk_ids || !topk_weights || tokens <= 0 ||
        n_experts <= 0 || top_k <= 0 || top_k > n_experts || top_k > kMaxPoolTopK ||
        renorm_floor <= 0.0f) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    static const bool wave_topk = [] {
        const char * e = std::getenv("SI_FAST_TOPK");
        return !(e && e[0] == '0');
    }();
    if (wave_topk && n_experts <= 256) {
        moe_pool_topk_wave_kernel<<<tokens, 64, 0, s>>>(
            probs, slot_map, topk_ids, topk_weights, n_experts, top_k,
            renorm_floor, renorm);
    } else {
        moe_pool_topk_f32_kernel<<<tokens, w3::kBlockThreads, 0, s>>>(
            probs, slot_map, topk_ids, topk_weights, n_experts, top_k,
            renorm_floor, renorm);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int si_hip_gfx906_moe_router_pool_topk_f32(
    void * stream, const float * logits, float * probs,
    const int32_t * slot_map, int32_t * topk_ids, float * topk_weights,
    int tokens, int n_experts, int top_k, float renorm_floor, int renorm) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!logits || !probs || !slot_map || !topk_ids || !topk_weights ||
        tokens <= 0 || n_experts <= 0 || top_k <= 0 || top_k > n_experts ||
        top_k > kMaxPoolTopK || renorm_floor <= 0.0f)
        return -1001;
    static const bool wave_topk = [] {
        const char * e = std::getenv("SI_FAST_TOPK");
        return !(e && e[0] == '0');
    }();
    if (!wave_topk || n_experts > 256) return -1002;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    moe_router_pool_topk_wave_kernel<<<tokens, 64, 0, s>>>(
        logits, probs, slot_map, topk_ids, topk_weights, n_experts, top_k,
        renorm_floor, renorm);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
