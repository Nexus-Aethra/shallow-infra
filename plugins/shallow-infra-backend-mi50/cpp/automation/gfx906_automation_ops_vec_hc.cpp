// MI50 backend automation ops: vector fusion and hyper-connection (HC).
#include "automation/gfx906_automation_common.hpp"
#include "automation/gfx906_automation_internal.hpp"

#include "gemm/gfx906_hc_abi.h"
#include "gemm/gfx906_vec_abi.h"

#include <string>

namespace si {
namespace mi50 {
namespace detail {
namespace {


struct SwiGLUBinding {
    const float * gate = nullptr;
    const float * up = nullptr;
    float * out = nullptr;
    int n = 0;
};

bool prepareSwiGLU(void *, const BackendOpPrepareContext & ctx,
                   void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 2, 2, err) || !expectedOutputs(op, 1, err)) return false;
    int n = 0;
    if (!getInt(op, "n", &n, err)) return false;
    if (n <= 0) return fail(err, "vec.swiglu requires n > 0");
    uint64_t bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(n), sizeof(float), &bytes)) {
        return fail(err, "vec.swiglu size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "gate", err) ||
        !refMinBytes(&ctx.inputs[1], bytes, "up", err) ||
        !refMinBytes(&ctx.outputs[0], bytes, "out", err)) {
        return false;
    }
    auto * b = new SwiGLUBinding();
    b->gate = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->up = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->n = n;
    *out_binding = b;
    return true;
}

bool launchSwiGLU(void *, void * binding, const BackendOpLaunchContext & ctx,
                  std::string * err) {
    const auto * b = static_cast<const SwiGLUBinding *>(binding);
    if (!b) return fail(err, "vec.swiglu binding null");
    const int rc = si_hip_gfx906_vec_swiglu_f32(
        ctx.run->stream, b->gate, b->up, b->out, b->n);
    return rc == 0 ? true : fail(err, "vec.swiglu launch failed: " + std::to_string(rc));
}
void destroySwiGLU(void *, void * binding) { delete static_cast<SwiGLUBinding *>(binding); }

struct FillZeroBinding {
    float * x = nullptr;
    int n = 0;
};

bool prepareFillZero(void *, const BackendOpPrepareContext & ctx,
                     void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 1, err) || !expectedOutputs(op, 0, err)) {
        return fail(err, "vec.fill_zero expects zero outputs");
    }
    int n = 0;
    if (!getInt(op, "n", &n, err)) return false;
    if (n <= 0) return fail(err, "vec.fill_zero requires n > 0");
    uint64_t bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(n), sizeof(float), &bytes)) {
        return fail(err, "vec.fill_zero size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "x", err)) return false;
    auto * b = new FillZeroBinding();
    b->x = static_cast<float *>(ctx.inputs[0].device_ptr);
    b->n = n;
    *out_binding = b;
    return true;
}

bool launchFillZero(void *, void * binding, const BackendOpLaunchContext & ctx,
                    std::string * err) {
    const auto * b = static_cast<const FillZeroBinding *>(binding);
    if (!b) return fail(err, "vec.fill_zero binding null");
    const int rc = si_hip_gfx906_vec_fill_zero_f32(ctx.run->stream, b->x, b->n);
    return rc == 0 ? true : fail(err, "vec.fill_zero launch failed: " + std::to_string(rc));
}
void destroyFillZero(void *, void * binding) { delete static_cast<FillZeroBinding *>(binding); }

struct RopeBinding {
    float * x = nullptr;
    const int32_t * pos = nullptr;
    int pos_base = 0;
    int rows = 0, heads = 0, head_dim = 0, rope_dim = 0;
    float freq_base = 0.0f;
};

bool prepareRope(void *, const BackendOpPrepareContext & ctx,
                 void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 2, err) || !expectedOutputs(op, 0, err)) {
        return fail(err, "vec.rope_partial expects in-place input and zero outputs");
    }
    int pos_base = 0, rows = 0, heads = 0, head_dim = 0, rope_dim = 0;
    float freq_base = 0.0f;
    if (!getInt(op, "pos_base", &pos_base, err) || !getInt(op, "rows", &rows, err) ||
        !getInt(op, "heads", &heads, err) || !getInt(op, "head_dim", &head_dim, err) ||
        !getInt(op, "rope_dim", &rope_dim, err) ||
        !getF32(op, "freq_base", &freq_base, err)) {
        return false;
    }
    if (rows <= 0 || heads <= 0 || head_dim <= 0 || rope_dim <= 0 ||
        rope_dim > head_dim || (rope_dim & 1) != 0 || !(freq_base > 0.0f)) {
        return fail(err, "vec.rope_partial invalid dimensions/freq_base");
    }
    uint64_t elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(heads);
    if (elems > UINT64_MAX / static_cast<uint64_t>(head_dim)) {
        return fail(err, "vec.rope_partial size overflow");
    }
    elems *= static_cast<uint64_t>(head_dim);
    uint64_t bytes = 0;
    if (!mulBytes(elems, sizeof(float), &bytes)) {
        return fail(err, "vec.rope_partial size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "x", err)) return false;
    const int32_t * pos = nullptr;
    if (ctx.input_count == 2) {
        uint64_t pos_bytes = 0;
        if (!mulBytes(static_cast<uint64_t>(rows), sizeof(int32_t), &pos_bytes) ||
            !refMinBytes(&ctx.inputs[1], pos_bytes, "pos", err)) {
            return false;
        }
        pos = static_cast<const int32_t *>(ctx.inputs[1].device_ptr);
    }
    auto * b = new RopeBinding();
    b->x = static_cast<float *>(ctx.inputs[0].device_ptr);
    b->pos = pos;
    b->pos_base = pos_base;
    b->rows = rows; b->heads = heads; b->head_dim = head_dim; b->rope_dim = rope_dim;
    b->freq_base = freq_base;
    *out_binding = b;
    return true;
}

bool launchRope(void *, void * binding, const BackendOpLaunchContext & ctx,
                std::string * err) {
    const auto * b = static_cast<const RopeBinding *>(binding);
    if (!b) return fail(err, "vec.rope_partial binding null");
    const int rc = si_hip_gfx906_vec_rope_partial_f32(
        ctx.run->stream, b->x, b->pos, b->pos_base, b->rows, b->heads,
        b->head_dim, b->rope_dim, b->freq_base);
    return rc == 0 ? true : fail(err, "vec.rope_partial launch failed: " + std::to_string(rc));
}
void destroyRope(void *, void * binding) { delete static_cast<RopeBinding *>(binding); }

struct HcPrepareBinding {
    const float * li = nullptr;
    float * lo = nullptr;
    float * inject = nullptr;
    int low_rank = 0, hc = 0, has_inject = 0;
    float inv_hc = 0.0f;
};

bool prepareHcPrepare(void *, const BackendOpPrepareContext & ctx,
                      void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 1, err) || !expectedOutputs(op, 2, err)) return false;
    int low_rank = 0, hc = 0, has_inject = 1;
    float inv_hc = 0.0f;
    if (!getInt(op, "low_rank", &low_rank, err) || !getInt(op, "hc", &hc, err) ||
        !getF32(op, "inv_hc", &inv_hc, err) ||
        !getOptInt(op, "has_inject", &has_inject, 1, err)) {
        return false;
    }
    if (low_rank <= 0 || hc <= 0 || !(inv_hc > 0.0f)) {
        return fail(err, "hc.prepare requires low_rank/hc/inv_hc > 0");
    }
    const uint64_t li_n = static_cast<uint64_t>(low_rank) +
                          (has_inject ? static_cast<uint64_t>(hc) : 0);
    uint64_t li_bytes = 0, lo_bytes = 0, inj_bytes = 0;
    if (!mulBytes(li_n, sizeof(float), &li_bytes) ||
        !mulBytes(static_cast<uint64_t>(low_rank), sizeof(float), &lo_bytes) ||
        !mulBytes(static_cast<uint64_t>(hc), sizeof(float), &inj_bytes)) {
        return fail(err, "hc.prepare size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], li_bytes, "li", err) ||
        !refMinBytes(&ctx.outputs[0], lo_bytes, "lo", err) ||
        !refMinBytes(&ctx.outputs[1], inj_bytes, "inject", err)) {
        return false;
    }
    auto * b = new HcPrepareBinding();
    b->li = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->lo = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->inject = static_cast<float *>(ctx.outputs[1].device_ptr);
    b->low_rank = low_rank; b->hc = hc; b->inv_hc = inv_hc;
    b->has_inject = has_inject != 0 ? 1 : 0;
    *out_binding = b;
    return true;
}

bool launchHcPrepare(void *, void * binding, const BackendOpLaunchContext & ctx,
                     std::string * err) {
    const auto * b = static_cast<const HcPrepareBinding *>(binding);
    if (!b) return fail(err, "hc.prepare binding null");
    const int rc = si_hip_gfx906_hc_prepare_f32(
        ctx.run->stream, b->li, b->lo, b->inject, b->low_rank, b->hc,
        b->inv_hc, b->has_inject);
    return rc == 0 ? true : fail(err, "hc.prepare launch failed: " + std::to_string(rc));
}
void destroyHcPrepare(void *, void * binding) { delete static_cast<HcPrepareBinding *>(binding); }

struct HcMixBinding {
    const float * xn = nullptr;
    const float * gate = nullptr;
    float * mixed = nullptr;
    int hc = 0, hidden = 0;
};

bool prepareHcMix(void *, const BackendOpPrepareContext & ctx,
                  void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 2, 2, err) || !expectedOutputs(op, 1, err)) return false;
    int hc = 0, hidden = 0;
    if (!getInt(op, "hc", &hc, err) || !getInt(op, "hidden", &hidden, err)) return false;
    if (hc <= 0 || hidden <= 0) return fail(err, "hc.mix requires hc/hidden > 0");
    uint64_t wide_bytes = 0, hidden_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(hc) * static_cast<uint64_t>(hidden),
                  sizeof(float), &wide_bytes) ||
        !mulBytes(static_cast<uint64_t>(hidden), sizeof(float), &hidden_bytes)) {
        return fail(err, "hc.mix size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], wide_bytes, "xn", err) ||
        !refMinBytes(&ctx.inputs[1], wide_bytes, "gate", err) ||
        !refMinBytes(&ctx.outputs[0], hidden_bytes, "mixed", err)) {
        return false;
    }
    auto * b = new HcMixBinding();
    b->xn = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->gate = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->mixed = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->hc = hc; b->hidden = hidden;
    *out_binding = b;
    return true;
}

bool launchHcMix(void *, void * binding, const BackendOpLaunchContext & ctx,
                 std::string * err) {
    const auto * b = static_cast<const HcMixBinding *>(binding);
    if (!b) return fail(err, "hc.mix binding null");
    const int rc = si_hip_gfx906_hc_mix_f32(
        ctx.run->stream, b->xn, b->gate, b->mixed, b->hc, b->hidden);
    return rc == 0 ? true : fail(err, "hc.mix launch failed: " + std::to_string(rc));
}
void destroyHcMix(void *, void * binding) { delete static_cast<HcMixBinding *>(binding); }

struct HcCombineBinding {
    float * res = nullptr;
    const float * block = nullptr;
    const float * inject = nullptr;
    int hc = 0, hidden = 0;
};

bool prepareHcCombine(void *, const BackendOpPrepareContext & ctx,
                      void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 3, err) || !expectedOutputs(op, 1, err)) return false;
    int hc = 0, hidden = 0;
    if (!getInt(op, "hc", &hc, err) || !getInt(op, "hidden", &hidden, err)) return false;
    if (hc <= 0 || hidden <= 0) return fail(err, "hc.combine requires hc/hidden > 0");
    uint64_t wide_bytes = 0, hidden_bytes = 0, inj_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(hc) * static_cast<uint64_t>(hidden),
                  sizeof(float), &wide_bytes) ||
        !mulBytes(static_cast<uint64_t>(hidden), sizeof(float), &hidden_bytes) ||
        !mulBytes(static_cast<uint64_t>(hc), sizeof(float), &inj_bytes)) {
        return fail(err, "hc.combine size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], wide_bytes, "res", err) ||
        !refMinBytes(&ctx.inputs[1], hidden_bytes, "block", err) ||
        !refMinBytes(&ctx.inputs[2], inj_bytes, "inject", err) ||
        !refMinBytes(&ctx.outputs[0], wide_bytes, "out_res", err)) {
        return false;
    }
    if (ctx.outputs[0].device_ptr != ctx.inputs[0].device_ptr) {
        return fail(err, "hc.combine output must alias res input (in-place)");
    }
    auto * b = new HcCombineBinding();
    b->res = static_cast<float *>(ctx.inputs[0].device_ptr);
    b->block = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->inject = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->hc = hc; b->hidden = hidden;
    *out_binding = b;
    return true;
}

bool launchHcCombine(void *, void * binding, const BackendOpLaunchContext & ctx,
                     std::string * err) {
    const auto * b = static_cast<const HcCombineBinding *>(binding);
    if (!b) return fail(err, "hc.combine binding null");
    const int rc = si_hip_gfx906_hc_combine_f32(
        ctx.run->stream, b->res, b->block, b->inject, b->hc, b->hidden);
    return rc == 0 ? true : fail(err, "hc.combine launch failed: " + std::to_string(rc));
}
void destroyHcCombine(void *, void * binding) { delete static_cast<HcCombineBinding *>(binding); }

} // namespace

bool registerVecHcOps(BackendOpRegistry & reg, std::string * err) {
    if (!reg.registerOp("vec.swiglu", nullptr, &prepareSwiGLU, &launchSwiGLU,
                         &destroySwiGLU, err)) return false;
    if (!reg.registerOp("vec.fill_zero", nullptr, &prepareFillZero, &launchFillZero,
                         &destroyFillZero, err)) return false;
    if (!reg.registerOp("vec.rope_partial", nullptr, &prepareRope, &launchRope,
                         &destroyRope, err)) return false;
    if (!reg.registerOp("hc.prepare", nullptr, &prepareHcPrepare, &launchHcPrepare,
                         &destroyHcPrepare, err)) return false;
    if (!reg.registerOp("hc.mix", nullptr, &prepareHcMix, &launchHcMix,
                         &destroyHcMix, err)) return false;
    if (!reg.registerOp("hc.combine", nullptr, &prepareHcCombine, &launchHcCombine,
                         &destroyHcCombine, err)) return false;
    return true;
}

} // namespace detail
} // namespace mi50
} // namespace si
