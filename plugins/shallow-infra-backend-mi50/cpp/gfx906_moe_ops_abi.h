// C ABI for W3 MoE router / top-k / combine / shared-expert device kernels.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Stable row-wise softmax. logits may alias probs; the normalized result is
// always written to probs.  The original logits are left untouched when they
// are separate.
int si_hip_gfx906_moe_softmax_f32(
    void * stream, const float * logits, float * probs, int tokens, int n_experts);

// Deterministic top-k over probs [tokens][n_experts].  Ties choose the smaller
// expert id.  Selected weights are renormalized over the selected probability
// sum; if that sum is below renorm_floor it is replaced by the floor.
int si_hip_gfx906_moe_topk_renorm_f32(
    void * stream, const float * probs, int32_t * topk_ids, float * topk_weights,
    int tokens, int n_experts, int top_k, float renorm_floor, int renorm);

// Fused softmax + top-k + renorm in one launch (identical numerics to calling
// si_hip_gfx906_moe_softmax_f32 then si_hip_gfx906_moe_topk_renorm_f32).
// logits may alias probs; probs is always written with normalized values.
int si_hip_gfx906_moe_router_softmax_topk_f32(
    void * stream, const float * logits, float * probs,
    int32_t * topk_ids, float * topk_weights,
    int tokens, int n_experts, int top_k, float renorm_floor, int renorm);

// shared_gate[t] = sigmoid(dot(gate_inp, x[t])).
int si_hip_gfx906_moe_shared_gate_f32(
    void * stream, const float * x, const float * gate_inp, float * shared_gate,
    int tokens, int hidden);

// out[t,d] += shared_down[t,d] * shared_gate[t].  out must already contain the
// grouped-expert result when this is used as the shared-expert add.
int si_hip_gfx906_moe_shared_scale_add_f32(
    void * stream, float * out, const float * shared_down, const float * shared_gate,
    int tokens, int hidden);

// Generic weighted combine for tests / non-grouped fallback:
// out[t,d] = (initialize ? 0 : out[t,d]) + sum_k weights[t,k] * down[t,k,d].
// expert_down layout is [tokens][top_k][hidden].
int si_hip_gfx906_moe_weighted_combine_f32(
    void * stream, float * out, const float * expert_down, const float * weights,
    int tokens, int top_k, int hidden, int initialize);

#ifdef __cplusplus
}
#endif
