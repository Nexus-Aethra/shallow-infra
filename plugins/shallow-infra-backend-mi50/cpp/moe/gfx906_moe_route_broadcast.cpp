// Shallow Infra gfx906 — broadcast row-0 MoE routing (ids + weights) to M rows.
// Approximate batched verify option: all candidate rows share the first row's
// top-k experts/weights so grouped expert kernels reuse each expert's weights
// across the batch.
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__global__ void moe_route_broadcast_kernel(
    int32_t * __restrict__ token_experts, float * __restrict__ token_weights,
    int topk, int M) {
    const int total = (M - 1) * topk;
    for (int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         e < total; e += static_cast<int>(gridDim.x * blockDim.x)) {
        const int r = 1 + e / topk;
        const int j = e % topk;
        token_experts[static_cast<size_t>(r) * topk + j] = token_experts[j];
        token_weights[static_cast<size_t>(r) * topk + j] = token_weights[j];
    }
}

}  // namespace

extern "C" int si_hip_gfx906_moe_route_broadcast(
    void * stream, int32_t * token_experts, float * token_weights,
    int topk, int M) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !token_experts || !token_weights || topk <= 0 || M < 2)
        return -1001;
    const int total = (M - 1) * topk;
    int blocks = (total + 127) / 128;
    if (blocks < 1) blocks = 1;
    moe_route_broadcast_kernel<<<blocks, 128, 0,
                                 reinterpret_cast<hipStream_t>(stream)>>>(
        token_experts, token_weights, topk, M);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
