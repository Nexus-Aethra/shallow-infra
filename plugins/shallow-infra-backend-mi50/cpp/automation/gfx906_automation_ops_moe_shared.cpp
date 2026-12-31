// MI50 backend automation ops: MoE shared-expert gate/scale-add and generic
// weighted combine (wrappers over gfx906_moe_ops_abi.h; no allocation/sync).
#include "automation/gfx906_automation_common.hpp"
#include "automation/gfx906_automation_internal.hpp"

#include "moe/gfx906_moe_ops_abi.h"

#include <limits>
#include <string>

namespace si {
namespace mi50 {
namespace detail {
namespace {

bool checkedTokenElems(int tokens, int width, uint64_t * out, const char * what,
                       std::string * err) {
    if (tokens <= 0 || width <= 0) {
        return fail(err, std::string(what) + " requires tokens>0 and positive width");
    }
    const uint64_t t = static_cast<uint64_t>(tokens);
    const uint64_t w = static_cast<uint64_t>(width);
    if (t > UINT64_MAX / w) return fail(err, std::string(what) + " element count overflow");
    *out = t * w;
    return true;
}

// ---- op: moe.shared_gate ---------------------------------------------------

struct SharedGateBinding {
    const float * x = nullptr;
    const float * gate_inp = nullptr;
    float * shared_gate = nullptr;
    int tokens = 0;
    int hidden = 0;
};

bool prepareSharedGate(void *, const BackendOpPrepareContext & ctx,
                       void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 2, 2, err) || !expectedOutputs(op, 1, err)) return false;
    int tokens = 0, hidden = 0;
    if (!getInt(op, "tokens", &tokens, err) || !getInt(op, "hidden", &hidden, err)) return false;
    uint64_t x_elems = 0;
    if (!checkedTokenElems(tokens, hidden, &x_elems, "moe.shared_gate", err)) return false;
    uint64_t x_bytes = 0, gate_bytes = 0, out_bytes = 0;
    if (!mulBytes(x_elems, sizeof(float), &x_bytes) ||
        !mulBytes(static_cast<uint64_t>(hidden), sizeof(float), &gate_bytes) ||
        !mulBytes(static_cast<uint64_t>(tokens), sizeof(float), &out_bytes)) {
        return fail(err, "moe.shared_gate byte size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], x_bytes, "x", err) ||
        !refMinBytes(&ctx.inputs[1], gate_bytes, "gate_inp", err) ||
        !refMinBytes(&ctx.outputs[0], out_bytes, "shared_gate", err)) {
        return false;
    }
    auto * b = new SharedGateBinding();
    b->x = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->gate_inp = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->shared_gate = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->tokens = tokens;
    b->hidden = hidden;
    *out_binding = b;
    return true;
}

bool launchSharedGate(void *, void * binding, const BackendOpLaunchContext & ctx,
                      std::string * err) {
    const auto * b = static_cast<const SharedGateBinding *>(binding);
    if (!b) return fail(err, "moe.shared_gate binding null");
    const int rc = si_hip_gfx906_moe_shared_gate_f32(
        ctx.run->stream, b->x, b->gate_inp, b->shared_gate, b->tokens, b->hidden);
    return rc == 0 ? true : fail(err, "moe.shared_gate launch failed: " + std::to_string(rc));
}

void destroySharedGate(void *, void * binding) { delete static_cast<SharedGateBinding *>(binding); }

// ---- op: moe.shared_scale_add ----------------------------------------------

struct SharedScaleAddBinding {
    float * out = nullptr;
    const float * shared_down = nullptr;
    const float * shared_gate = nullptr;
    int tokens = 0;
    int hidden = 0;
};

bool prepareSharedScaleAdd(void *, const BackendOpPrepareContext & ctx,
                           void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 3, err) || !expectedOutputs(op, 1, err)) return false;
    int tokens = 0, hidden = 0;
    if (!getInt(op, "tokens", &tokens, err) || !getInt(op, "hidden", &hidden, err)) return false;
    uint64_t elems = 0;
    if (!checkedTokenElems(tokens, hidden, &elems, "moe.shared_scale_add", err)) return false;
    uint64_t matrix_bytes = 0, gate_bytes = 0;
    if (!mulBytes(elems, sizeof(float), &matrix_bytes) ||
        !mulBytes(static_cast<uint64_t>(tokens), sizeof(float), &gate_bytes)) {
        return fail(err, "moe.shared_scale_add byte size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], matrix_bytes, "out", err) ||
        !refMinBytes(&ctx.inputs[1], matrix_bytes, "shared_down", err) ||
        !refMinBytes(&ctx.inputs[2], gate_bytes, "shared_gate", err) ||
        !refMinBytes(&ctx.outputs[0], matrix_bytes, "out", err)) {
        return false;
    }
    if (ctx.inputs[0].device_ptr != ctx.outputs[0].device_ptr) {
        return fail(err, "moe.shared_scale_add requires in-place out input/output alias");
    }
    auto * b = new SharedScaleAddBinding();
    b->out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->shared_down = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->shared_gate = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->tokens = tokens;
    b->hidden = hidden;
    *out_binding = b;
    return true;
}

bool launchSharedScaleAdd(void *, void * binding, const BackendOpLaunchContext & ctx,
                          std::string * err) {
    const auto * b = static_cast<const SharedScaleAddBinding *>(binding);
    if (!b) return fail(err, "moe.shared_scale_add binding null");
    const int rc = si_hip_gfx906_moe_shared_scale_add_f32(
        ctx.run->stream, b->out, b->shared_down, b->shared_gate, b->tokens, b->hidden);
    return rc == 0 ? true : fail(err, "moe.shared_scale_add launch failed: " + std::to_string(rc));
}

void destroySharedScaleAdd(void *, void * binding) {
    delete static_cast<SharedScaleAddBinding *>(binding);
}

// ---- op: moe.weighted_combine ----------------------------------------------

struct WeightedCombineBinding {
    float * out = nullptr;
    const float * expert_down = nullptr;
    const float * weights = nullptr;
    int tokens = 0;
    int top_k = 0;
    int hidden = 0;
    int initialize = 0;
};

bool prepareWeightedCombine(void *, const BackendOpPrepareContext & ctx,
                            void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 3, err) || !expectedOutputs(op, 1, err)) return false;
    int tokens = 0, top_k = 0, hidden = 0, initialize = 0;
    if (!getInt(op, "tokens", &tokens, err) || !getInt(op, "top_k", &top_k, err) ||
        !getInt(op, "hidden", &hidden, err) ||
        !getOptInt(op, "initialize", &initialize, 0, err)) {
        return false;
    }
    if (initialize != 0 && initialize != 1) {
        return fail(err, "moe.weighted_combine initialize must be 0 or 1");
    }
    uint64_t tk_elems = 0, out_elems = 0;
    if (!checkedTokenElems(tokens, top_k, &tk_elems, "moe.weighted_combine", err) ||
        !checkedTokenElems(tokens, hidden, &out_elems, "moe.weighted_combine", err)) {
        return false;
    }
    if (tk_elems > UINT64_MAX / static_cast<uint64_t>(hidden)) {
        return fail(err, "moe.weighted_combine expert_down element count overflow");
    }
    const uint64_t down_elems = tk_elems * static_cast<uint64_t>(hidden);
    uint64_t out_bytes = 0, down_bytes = 0, weight_bytes = 0;
    if (!mulBytes(out_elems, sizeof(float), &out_bytes) ||
        !mulBytes(down_elems, sizeof(float), &down_bytes) ||
        !mulBytes(tk_elems, sizeof(float), &weight_bytes)) {
        return fail(err, "moe.weighted_combine byte size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], out_bytes, "out", err) ||
        !refMinBytes(&ctx.inputs[1], down_bytes, "expert_down", err) ||
        !refMinBytes(&ctx.inputs[2], weight_bytes, "weights", err) ||
        !refMinBytes(&ctx.outputs[0], out_bytes, "out", err)) {
        return false;
    }
    if (ctx.inputs[0].device_ptr != ctx.outputs[0].device_ptr) {
        return fail(err, "moe.weighted_combine requires in-place out input/output alias");
    }
    auto * b = new WeightedCombineBinding();
    b->out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->expert_down = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->weights = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->tokens = tokens;
    b->top_k = top_k;
    b->hidden = hidden;
    b->initialize = initialize;
    *out_binding = b;
    return true;
}

bool launchWeightedCombine(void *, void * binding, const BackendOpLaunchContext & ctx,
                           std::string * err) {
    const auto * b = static_cast<const WeightedCombineBinding *>(binding);
    if (!b) return fail(err, "moe.weighted_combine binding null");
    const int rc = si_hip_gfx906_moe_weighted_combine_f32(
        ctx.run->stream, b->out, b->expert_down, b->weights, b->tokens, b->top_k,
        b->hidden, b->initialize);
    return rc == 0 ? true
                   : fail(err, "moe.weighted_combine launch failed: " + std::to_string(rc));
}

void destroyWeightedCombine(void *, void * binding) {
    delete static_cast<WeightedCombineBinding *>(binding);
}

} // namespace

bool registerMoeSharedOps(BackendOpRegistry & reg, std::string * err) {
    if (!reg.registerOp("moe.shared_gate", nullptr, &prepareSharedGate, &launchSharedGate,
                        &destroySharedGate, err)) return false;
    if (!reg.registerOp("moe.shared_scale_add", nullptr, &prepareSharedScaleAdd,
                        &launchSharedScaleAdd, &destroySharedScaleAdd, err)) return false;
    if (!reg.registerOp("moe.weighted_combine", nullptr, &prepareWeightedCombine,
                        &launchWeightedCombine, &destroyWeightedCombine, err)) return false;
    return true;
}

} // namespace detail
} // namespace mi50
} // namespace si
