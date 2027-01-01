// W3 MoE router, top-k, combine and shared-expert device ops.
//
// Grouped expert GEMM itself is W1's frozen gpu_moe_grouped() entry point.
// This module owns the surrounding router/softmax/top-k/renorm, generic
// weighted combine for tests or a non-grouped fallback, and the dense shared
// expert gate/SwiGLU/down path.  Every function is asynchronous and uses
// device pointers only.
#pragma once

#include "gpu/gpu.hpp"

#include <cstdint>

namespace si {

// Stable softmax from device logits to device probs.  logits may alias probs.
bool gpu_moe_softmax_f32(GpuHandle * h, const float * logits, float * probs,
                         int tokens, int n_experts);

// Deterministic top-k + optional renorm.  Ties use the smaller expert id.
// topk_ids is [tokens][top_k] int32; topk_weights is [tokens][top_k] f32.
bool gpu_moe_topk_renorm_f32(GpuHandle * h, const float * probs,
                             int32_t * topk_ids, float * topk_weights,
                             int tokens, int n_experts, int top_k,
                             float renorm_floor, bool renorm);

// Fused softmax + top-k + optional renorm in a single launch.  logits may
// alias probs; probs is always written.  Numerics match calling
// gpu_moe_softmax_f32 followed by gpu_moe_topk_renorm_f32.
bool gpu_moe_router_softmax_topk_f32(GpuHandle * h, const float * logits,
                                     float * probs, int32_t * topk_ids,
                                     float * topk_weights, int tokens,
                                     int n_experts, int top_k,
                                     float renorm_floor, bool renorm);

// Full router projection + fused softmax/top-k.  router_weight is
// [n_experts][hidden] using the numeric gpu_matmul weight type.  gpu_matmul
// currently supports m=1 quantized types only; F32/BF16 and m>1 are W1 deps.
// using the numeric gpu_matmul weight type.  gpu_matmul currently supports
// m=1 quantized types only; F32/BF16 and m>1 are W1 dependencies.
bool gpu_moe_router_f32(GpuHandle * h, const float * x,
                        const void * router_weight, int router_weight_type,
                        int tokens, int hidden, int n_experts,
                        float * logits, float * probs,
                        int32_t * topk_ids, float * topk_weights,
                        int top_k, float renorm_floor, bool renorm);

// Router projection only (logits written) so a caller can overlap the
// subsequent slot-map copy and then run one fused softmax+pool-topk launch.
bool gpu_moe_router_project_f32(GpuHandle * h, const float * x,
                                const void * router_weight,
                                int router_weight_type, int tokens,
                                int hidden, int n_experts, float * logits);

// Fused router-prob softmax + Mode-A pool-masked top-k (+ renorm).  Writes
// normalized probs exactly like gpu_moe_router_softmax_topk_f32 and pool ids,
// weights like gpu_moe_pool_topk_f32; falls back internally when the backend
// wave kernel is unavailable (n_experts > 256 / SI_FAST_TOPK=0).
bool gpu_moe_router_pool_topk_f32(GpuHandle * h, const float * logits,
                                  float * probs, const int32_t * slot_map,
                                  int32_t * topk_ids, float * topk_weights,
                                  int tokens, int n_experts, int top_k,
                                  float renorm_floor, bool renorm);

// shared_gate[t] = sigmoid(dot(gate_inp, x[t])).
bool gpu_moe_shared_gate_f32(GpuHandle * h, const float * x,
                             const float * gate_inp, float * shared_gate,
                             int tokens, int hidden);

// out[t,d] += shared_down[t,d] * shared_gate[t].  Use after W1 grouped GEMM,
// which has already zeroed and accumulated routed experts into out.
bool gpu_moe_shared_scale_add_f32(GpuHandle * h, float * out,
                                  const float * shared_down,
                                  const float * shared_gate,
                                  int tokens, int hidden);

// Generic weighted combine for [tokens][top_k][hidden] expert_down.
// initialize != 0 zeroes out before accumulation; otherwise accumulates.
bool gpu_moe_weighted_combine_f32(GpuHandle * h, float * out,
                                   const float * expert_down,
                                   const float * topk_weights,
                                   int tokens, int top_k, int hidden,
                                   bool initialize);

// Dense shared expert:
//   h = silu(gate*x) * (up*x)
//   down = down*h
//   out += sigmoid(gate_inp dot x) * down
// gate/up/down device scratch: gate_up_h can hold [tokens][expert_ff] and
// shared_down [tokens][hidden].  All matmuls go through gpu_matmul.
bool gpu_moe_shared_expert_f32(GpuHandle * h, const float * x,
                               const void * gate_weight, int gate_weight_type,
                               const void * up_weight, int up_weight_type,
                               const void * down_weight, int down_weight_type,
                               const float * gate_inp,
                               int tokens, int hidden, int expert_ff,
                               float * gate, float * up, float * hidden_ff,
                               float * shared_down, float * shared_gate,
                               float * out);

// Mode A pool-masked top-k over device router probs and device slot_map.
bool gpu_moe_pool_topk_f32(GpuHandle * h, const float * probs,
                           const int32_t * slot_map, int32_t * out_ids,
                           float * out_weights, int tokens, int n_experts,
                           int top_k, float renorm_floor, bool renorm);

}  // namespace si
