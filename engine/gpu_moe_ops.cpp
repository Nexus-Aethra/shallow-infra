#include "gpu_moe_ops.hpp"
#include "gpu_vec.hpp"

#include "gfx906_moe_ops_abi.h"
#include "gfx906_vec_abi.h"

namespace si {

namespace {
bool rc_ok(int rc) { return rc == 0; }
}  // namespace

bool gpu_moe_softmax_f32(GpuHandle * h, const float * logits, float * probs,
                         int tokens, int n_experts) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_moe_softmax_f32(
        gpu_compute_stream(h), logits, probs, tokens, n_experts));
}

bool gpu_moe_topk_renorm_f32(GpuHandle * h, const float * probs,
                             int32_t * topk_ids, float * topk_weights,
                             int tokens, int n_experts, int top_k,
                             float renorm_floor, bool renorm) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_moe_topk_renorm_f32(
        gpu_compute_stream(h), probs, topk_ids, topk_weights, tokens,
        n_experts, top_k, renorm_floor, renorm ? 1 : 0));
}

bool gpu_moe_router_softmax_topk_f32(GpuHandle * h, const float * logits,
                                     float * probs, int32_t * topk_ids,
                                     float * topk_weights, int tokens,
                                     int n_experts, int top_k,
                                     float renorm_floor, bool renorm) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_moe_router_softmax_topk_f32(
        gpu_compute_stream(h), logits, probs, topk_ids, topk_weights, tokens,
        n_experts, top_k, renorm_floor, renorm ? 1 : 0));
}

bool gpu_moe_router_f32(GpuHandle * h, const float * x,
                        const void * router_weight, int router_weight_type,
                        int tokens, int hidden, int n_experts,
                        float * logits, float * probs,
                        int32_t * topk_ids, float * topk_weights,
                        int top_k, float renorm_floor, bool renorm) {
    if (!h || !x || !router_weight || !logits || !probs || !topk_ids ||
        !topk_weights || tokens <= 0 || hidden <= 0 || n_experts <= 0 ||
        top_k <= 0 || top_k > n_experts) return false;

    if (!gpu_matmul(h, router_weight, router_weight_type, n_experts, hidden,
                    tokens, x, logits))
        return false;
    return gpu_moe_router_softmax_topk_f32(h, logits, probs, topk_ids,
                                           topk_weights, tokens, n_experts, top_k,
                                           renorm_floor, renorm);
}

bool gpu_moe_shared_gate_f32(GpuHandle * h, const float * x,
                             const float * gate_inp, float * shared_gate,
                             int tokens, int hidden) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_moe_shared_gate_f32(
        gpu_compute_stream(h), x, gate_inp, shared_gate, tokens, hidden));
}

bool gpu_moe_shared_scale_add_f32(GpuHandle * h, float * out,
                                   const float * shared_down,
                                   const float * shared_gate,
                                   int tokens, int hidden) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_moe_shared_scale_add_f32(
        gpu_compute_stream(h), out, shared_down, shared_gate, tokens, hidden));
}

bool gpu_moe_weighted_combine_f32(GpuHandle * h, float * out,
                                   const float * expert_down,
                                   const float * topk_weights,
                                   int tokens, int top_k, int hidden,
                                   bool initialize) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_moe_weighted_combine_f32(
        gpu_compute_stream(h), out, expert_down, topk_weights, tokens,
        top_k, hidden, initialize ? 1 : 0));
}

bool gpu_moe_shared_expert_f32(GpuHandle * h, const float * x,
                               const void * gate_weight, int gate_weight_type,
                               const void * up_weight, int up_weight_type,
                               const void * down_weight, int down_weight_type,
                               const float * gate_inp,
                               int tokens, int hidden, int expert_ff,
                               float * gate, float * up, float * hidden_ff,
                               float * shared_down, float * shared_gate,
                               float * out) {
    if (!h || !x || !gate_weight || !up_weight || !down_weight || !gate_inp ||
        !gate || !up || !hidden_ff || !shared_down || !shared_gate || !out ||
        tokens <= 0 || hidden <= 0 || expert_ff <= 0) return false;

    if (!gpu_matmul(h, gate_weight, gate_weight_type, expert_ff, hidden,
                    tokens, x, gate))
        return false;
    if (!gpu_matmul(h, up_weight, up_weight_type, expert_ff, hidden,
                    tokens, x, up))
        return false;
    if (!gpu_swiglu_f32(h, gate, up, hidden_ff, tokens * expert_ff)) return false;
    if (!gpu_matmul(h, down_weight, down_weight_type, hidden, expert_ff,
                    tokens, hidden_ff, shared_down))
        return false;
    if (!gpu_moe_shared_gate_f32(h, x, gate_inp, shared_gate, tokens, hidden))
        return false;
    return gpu_moe_shared_scale_add_f32(h, out, shared_down, shared_gate,
                                         tokens, hidden);
}

}  // namespace si
