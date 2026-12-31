// MI50 backend automation ops: fused MoE router softmax + top-k + renorm.
#include "automation/gfx906_automation_common.hpp"
#include "automation/gfx906_automation_internal.hpp"

#include "moe/gfx906_moe_ops_abi.h"

#include <limits>
#include <string>

namespace si {
namespace mi50 {
namespace detail {
namespace {

struct RouterSoftmaxTopkBinding {
    const float * logits = nullptr;
    float * probs = nullptr;
    int32_t * ids = nullptr;
    float * weights = nullptr;
    int tokens = 0;
    int n_experts = 0;
    int top_k = 0;
    float renorm_floor = 0.0f;
    int renorm = 1;
};

bool prepareRouterSoftmaxTopk(void *, const BackendOpPrepareContext & ctx,
                              void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 1, err) || !expectedOutputs(op, 3, err)) return false;
    int tokens = 0, n_experts = 0, top_k = 0, renorm = 1;
    float renorm_floor = 1e-6f;
    if (!getInt(op, "tokens", &tokens, err) ||
        !getInt(op, "n_experts", &n_experts, err) ||
        !getInt(op, "top_k", &top_k, err) ||
        !getOptF32(op, "renorm_floor", &renorm_floor, 1e-6f, err) ||
        !getOptInt(op, "renorm", &renorm, 1, err)) {
        return false;
    }
    if (tokens <= 0 || n_experts <= 0 || top_k <= 0 || top_k > n_experts) {
        return fail(err, "moe.router_softmax_topk invalid dimensions");
    }
    if (!(renorm_floor > 0.0f)) {
        return fail(err, "moe.router_softmax_topk requires renorm_floor > 0");
    }
    const uint64_t t = static_cast<uint64_t>(tokens);
    const uint64_t e = static_cast<uint64_t>(n_experts);
    const uint64_t k = static_cast<uint64_t>(top_k);
    if (t > UINT64_MAX / e || t > UINT64_MAX / k) {
        return fail(err, "moe.router_softmax_topk element count overflow");
    }
    uint64_t prob_bytes = 0, sel_bytes = 0;
    if (!mulBytes(t * e, sizeof(float), &prob_bytes) ||
        !mulBytes(t * k, sizeof(float), &sel_bytes)) {
        return fail(err, "moe.router_softmax_topk byte size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], prob_bytes, "logits", err) ||
        !refMinBytes(&ctx.outputs[0], prob_bytes, "probs", err) ||
        !refMinBytes(&ctx.outputs[1], sel_bytes, "topk_ids", err) ||
        !refMinBytes(&ctx.outputs[2], sel_bytes, "topk_weights", err)) {
        return false;
    }
    auto * b = new RouterSoftmaxTopkBinding();
    b->logits = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->probs = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->ids = static_cast<int32_t *>(ctx.outputs[1].device_ptr);
    b->weights = static_cast<float *>(ctx.outputs[2].device_ptr);
    b->tokens = tokens;
    b->n_experts = n_experts;
    b->top_k = top_k;
    b->renorm_floor = renorm_floor;
    b->renorm = renorm != 0 ? 1 : 0;
    *out_binding = b;
    return true;
}

bool launchRouterSoftmaxTopk(void *, void * binding,
                             const BackendOpLaunchContext & ctx,
                             std::string * err) {
    const auto * b = static_cast<const RouterSoftmaxTopkBinding *>(binding);
    if (!b) return fail(err, "moe.router_softmax_topk binding null");
    const int rc = si_hip_gfx906_moe_router_softmax_topk_f32(
        ctx.run->stream, b->logits, b->probs, b->ids, b->weights, b->tokens,
        b->n_experts, b->top_k, b->renorm_floor, b->renorm);
    return rc == 0 ? true
                   : fail(err, "moe.router_softmax_topk launch failed: " +
                                   std::to_string(rc));
}

void destroyRouterSoftmaxTopk(void *, void * binding) {
    delete static_cast<RouterSoftmaxTopkBinding *>(binding);
}

} // namespace

bool registerMoeRouterOps(BackendOpRegistry & reg, std::string * err) {
    return reg.registerOp("moe.router_softmax_topk", nullptr,
                          &prepareRouterSoftmaxTopk, &launchRouterSoftmaxTopk,
                          &destroyRouterSoftmaxTopk, err);
}

} // namespace detail
} // namespace mi50
} // namespace si