#include "gpu/gpu_moe_ops.hpp"
#include "gpu/gpu_vec.hpp"

#include "moe/gfx906_moe_ops_abi.h"
#include "moe/gfx906_moe_shared_expert_abi.h"
#include "gemm/gfx906_vec_abi.h"
#include "gemm/gfx906_prefill_gemm_opt.h"

#include <mutex>
#include <unordered_map>

namespace si {

namespace {
bool rc_ok(int rc) { return rc == 0; }

// Per-handle split-K workspace for the batched F32 router GEMM.  The backend
// reports the exact split-K workspace for the shape (S * tokens * n_experts);
// the buffer starts at 256 Ki floats and grows once if a larger chunk needs it.
struct RouterWsEntry {
    float * ptr = nullptr;
    size_t cap = 0;
};
std::mutex g_router_ws_mu;
std::unordered_map<GpuHandle *, RouterWsEntry> g_router_ws;

float * router_ws_for(GpuHandle * h, size_t need, size_t * cap_out) {
    std::lock_guard<std::mutex> lk(g_router_ws_mu);
    RouterWsEntry & e = g_router_ws[h];
    if (e.cap < need) {
        size_t want = need > 262144 ? need : 262144;
        if (e.ptr != nullptr) {
            // Rare growth path: drain compute before releasing the old buffer.
            gpu_compute_sync(h);
            gpu_free(h, e.ptr, e.cap * sizeof(float));
            e.ptr = nullptr;
            e.cap = 0;
        }
        e.ptr = static_cast<float *>(gpu_alloc(h, want * sizeof(float)));
        e.cap = e.ptr ? want : 0;
    }
    *cap_out = e.cap;
    return e.ptr;
}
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

bool gpu_moe_router_project_f32(GpuHandle * h, const float * x,
                                const void * router_weight,
                                int router_weight_type, int tokens,
                                int hidden, int n_experts, float * logits) {
    if (!h || !x || !router_weight || !logits || tokens <= 0 || hidden <= 0 ||
        n_experts <= 0)
        return false;
    bool projected = false;
    if (tokens > 1 && router_weight_type == 0) {
        const size_t need =
            si_hip_gfx906_prefill_gemm_f32_ws_floats(n_experts, hidden, tokens);
        size_t ws_cap = 0;
        float * ws = router_ws_for(h, need, &ws_cap);
        projected = si_hip_gfx906_prefill_gemm_f32_ws_on_stream(
            gpu_compute_stream(h), router_weight, x, logits, ws, ws_cap,
            n_experts, hidden, tokens) == 0;
    }
    if (!projected && !gpu_matmul(h, router_weight, router_weight_type, n_experts,
                                  hidden, tokens, x, logits))
        return false;
    return true;
}

bool gpu_moe_router_pool_topk_f32(GpuHandle * h, const float * logits,
                                  float * probs, const int32_t * slot_map,
                                  int32_t * topk_ids, float * topk_weights,
                                  int tokens, int n_experts, int top_k,
                                  float renorm_floor, bool renorm) {
    if (!h || !logits || !probs || !slot_map || !topk_ids || !topk_weights ||
        tokens <= 0 || n_experts <= 0 || top_k <= 0 || top_k > n_experts)
        return false;
    if (si_hip_gfx906_moe_router_pool_topk_f32(
            gpu_compute_stream(h), logits, probs, slot_map, topk_ids,
            topk_weights, tokens, n_experts, top_k, renorm_floor,
            renorm ? 1 : 0) == 0)
        return true;
    // Fallback: two-kernel path (also writes raw top-k then overwrites with
    // pool-masked selected ids/weights).
    if (!gpu_moe_router_softmax_topk_f32(h, logits, probs, topk_ids,
                                         topk_weights, tokens, n_experts, top_k,
                                         renorm_floor, renorm))
        return false;
    return gpu_moe_pool_topk_f32(h, probs, slot_map, topk_ids, topk_weights,
                                 tokens, n_experts, top_k, renorm_floor, renorm);
}

bool gpu_moe_router_f32(GpuHandle * h, const float * x,
                        const void * router_weight, int router_weight_type,
                        int tokens, int hidden, int n_experts,
                        float * logits, float * probs,
                        int32_t * topk_ids, float * topk_weights,
                        int top_k, float renorm_floor, bool renorm) {
    if (!h || !probs || !topk_ids || !topk_weights || top_k <= 0 ||
        top_k > n_experts)
        return false;
    if (!gpu_moe_router_project_f32(h, x, router_weight, router_weight_type,
                                    tokens, hidden, n_experts, logits))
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

    // Fused dense shared-expert path: one shared_gate launch + two row-parallel
    // kernels (gate/up+SwiGLU, down*shared_gate+out).  Used when gate/up share
    // a quant kind supported by the fused kernels; otherwise keep the generic
    // six-op fallback below.
    if (gate_weight_type == up_weight_type) {
        if (!gpu_moe_shared_gate_f32(h, x, gate_inp, shared_gate, tokens, hidden))
            return false;
        SiGfxMoeSharedExpertArgs sa{};
        sa.x = x;
        sa.gate_weight = gate_weight;
        sa.up_weight = up_weight;
        sa.down_weight = down_weight;
        sa.shared_gate = shared_gate;
        sa.hidden_ff = hidden_ff;
        sa.out = out;
        sa.gate_w_type = gate_weight_type;
        sa.down_w_type = down_weight_type;
        sa.tokens = tokens;
        sa.hidden = hidden;
        sa.ff = expert_ff;
        const int frc = si_hip_gfx906_moe_shared_expert_on_stream(
            gpu_compute_stream(h), &sa);
        if (frc == 0) return true;
    }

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

bool gpu_moe_pool_topk_f32(GpuHandle * h, const float * probs,
                           const int32_t * slot_map, int32_t * out_ids,
                           float * out_weights, int tokens, int n_experts,
                           int top_k, float renorm_floor, bool renorm) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_moe_pool_topk_f32(
        gpu_compute_stream(h), probs, slot_map, out_ids, out_weights, tokens,
        n_experts, top_k, renorm_floor, renorm ? 1 : 0));
}

}  // namespace si
