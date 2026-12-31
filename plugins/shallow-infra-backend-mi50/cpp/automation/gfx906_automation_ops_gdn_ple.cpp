// MI50 backend automation ops: GDN state updates and PLE kernels.
#include "automation/gfx906_automation_common.hpp"
#include "automation/gfx906_automation_internal.hpp"

#include "gdn/gfx906_gdn_abi.h"
#include "ple/gfx906_ple_abi.h"

#include <string>

namespace si {
namespace mi50 {
namespace detail {
namespace {

struct GdnGateBinding {
    const float * ba = nullptr, * dt_bias = nullptr, * ssm_a = nullptr;
    float * beta = nullptr, * decay = nullptr;
    int rows = 0, n_v_heads = 0, ba_row_stride = 0;
};

bool prepareGdnGate(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 3, err) || !expectedOutputs(op, 2, err)) return false;
    int rows = 0, n_v_heads = 0, ba_row_stride = 0;
    if (!getInt(op, "rows", &rows, err) || !getInt(op, "n_v_heads", &n_v_heads, err) ||
        !getInt(op, "ba_row_stride", &ba_row_stride, err)) {
        return false;
    }
    if (rows <= 0 || n_v_heads <= 0 ||
        n_v_heads > std::numeric_limits<int>::max() / 2 ||
        ba_row_stride < 2 * n_v_heads) {
        return fail(err, "gdn.gate invalid dims");
    }
    uint64_t ba_bytes = 0, vec_bytes = 0, out_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(rows) * static_cast<uint64_t>(ba_row_stride),
                  sizeof(float), &ba_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_v_heads), sizeof(float), &vec_bytes) ||
        !mulBytes(static_cast<uint64_t>(rows) * static_cast<uint64_t>(n_v_heads),
                  sizeof(float), &out_bytes)) {
        return fail(err, "gdn.gate size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], ba_bytes, "ba", err) ||
        !refMinBytes(&ctx.inputs[1], vec_bytes, "dt_bias", err) ||
        !refMinBytes(&ctx.inputs[2], vec_bytes, "ssm_a", err) ||
        !refMinBytes(&ctx.outputs[0], out_bytes, "beta", err) ||
        !refMinBytes(&ctx.outputs[1], out_bytes, "decay", err)) {
        return false;
    }
    auto * b = new GdnGateBinding();
    b->ba = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->dt_bias = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->ssm_a = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->beta = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->decay = static_cast<float *>(ctx.outputs[1].device_ptr);
    b->rows = rows; b->n_v_heads = n_v_heads; b->ba_row_stride = ba_row_stride;
    *out_binding = b;
    return true;
}

bool launchGdnGate(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const GdnGateBinding *>(binding);
    if (!b) return fail(err, "gdn.gate binding null");
    const int rc = si_hip_gfx906_gdn_gate_f32(
        ctx.run->stream, b->ba, b->dt_bias, b->ssm_a, b->beta, b->decay,
        b->rows, b->n_v_heads, b->ba_row_stride);
    return rc == 0 ? true : fail(err, "gdn.gate launch failed: " + std::to_string(rc));
}
void destroyGdnGate(void *, void * binding) { delete static_cast<GdnGateBinding *>(binding); }

struct GdnConvBinding {
    const float * x = nullptr, * conv_w = nullptr;
    float * hist = nullptr, * out = nullptr;
    int x_row_stride = 0, out_row_stride = 0, T = 0, channels = 0, conv_k = 0,
        hist_len = 0;
};

bool prepareGdnConv(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 3, err) || !expectedOutputs(op, 1, err)) return false;
    int x_row_stride = 0, out_row_stride = 0, T = 0, channels = 0, conv_k = 0,
        hist_len = 0;
    if (!getInt(op, "x_row_stride", &x_row_stride, err) ||
        !getInt(op, "out_row_stride", &out_row_stride, err) ||
        !getInt(op, "T", &T, err) || !getInt(op, "channels", &channels, err) ||
        !getInt(op, "conv_k", &conv_k, err) || !getInt(op, "hist_len", &hist_len, err)) {
        return false;
    }
    if (T <= 0 || channels <= 0 || conv_k <= 1 || hist_len != conv_k - 1 ||
        x_row_stride < channels || out_row_stride < channels) {
        return fail(err, "gdn.conv1d_silu invalid dims (requires conv_k>1 and hist_len==conv_k-1)");
    }
    uint64_t x_bytes = 0, w_bytes = 0, hist_bytes = 0, out_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(T) * static_cast<uint64_t>(x_row_stride),
                  sizeof(float), &x_bytes) ||
        !mulBytes(static_cast<uint64_t>(channels) * static_cast<uint64_t>(conv_k),
                  sizeof(float), &w_bytes) ||
        !mulBytes(static_cast<uint64_t>(channels) * static_cast<uint64_t>(hist_len),
                  sizeof(float), &hist_bytes) ||
        !mulBytes(static_cast<uint64_t>(T) * static_cast<uint64_t>(out_row_stride),
                  sizeof(float), &out_bytes)) {
        return fail(err, "gdn.conv1d_silu size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], x_bytes, "x", err) ||
        !refMinBytes(&ctx.inputs[1], w_bytes, "conv_w", err) ||
        !refMinBytes(&ctx.inputs[2], hist_bytes, "hist", err) ||
        !refMinBytes(&ctx.outputs[0], out_bytes, "out", err)) {
        return false;
    }
    auto * b = new GdnConvBinding();
    b->x = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->conv_w = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->hist = static_cast<float *>(ctx.inputs[2].device_ptr);
    b->out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->x_row_stride = x_row_stride; b->out_row_stride = out_row_stride;
    b->T = T; b->channels = channels; b->conv_k = conv_k; b->hist_len = hist_len;
    *out_binding = b;
    return true;
}

bool launchGdnConv(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const GdnConvBinding *>(binding);
    if (!b) return fail(err, "gdn.conv1d_silu binding null");
    const int rc = si_hip_gfx906_gdn_conv1d_silu_f32(
        ctx.run->stream, b->x, b->x_row_stride, b->conv_w, b->hist, b->out,
        b->out_row_stride, b->T, b->channels, b->conv_k, b->hist_len);
    return rc == 0 ? true : fail(err, "gdn.conv1d_silu launch failed: " + std::to_string(rc));
}
void destroyGdnConv(void *, void * binding) { delete static_cast<GdnConvBinding *>(binding); }

struct GdnDeltaBinding {
    const float * q = nullptr, * k = nullptr, * v = nullptr;
    const float * beta = nullptr, * decay = nullptr;
    float * state = nullptr, * delta_out = nullptr;
    int n_v_heads = 0, n_k_heads = 0, qk_dim = 0, v_dim = 0;
    int state_rows = 0, state_cols = 0;
    float attn_scale = 0.0f;
};

bool prepareGdnDelta(void *, const BackendOpPrepareContext & ctx,
                     void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 6, 6, err) || !expectedOutputs(op, 1, err)) return false;
    int n_v_heads = 0, n_k_heads = 0, qk_dim = 0, v_dim = 0, state_rows = 0,
        state_cols = 0;
    float attn_scale = 0.0f;
    if (!getInt(op, "n_v_heads", &n_v_heads, err) || !getInt(op, "n_k_heads", &n_k_heads, err) ||
        !getInt(op, "qk_dim", &qk_dim, err) || !getInt(op, "v_dim", &v_dim, err) ||
        !getInt(op, "state_rows", &state_rows, err) ||
        !getInt(op, "state_cols", &state_cols, err) ||
        !getF32(op, "attn_scale", &attn_scale, err)) {
        return false;
    }
    if (n_v_heads <= 0 || n_k_heads <= 0 || qk_dim <= 0 || v_dim <= 0 ||
        state_rows <= 0 || state_cols <= 0 ||
        state_rows != v_dim || state_cols != qk_dim ||
        n_v_heads % n_k_heads != 0 || !std::isfinite(attn_scale)) {
        return fail(err, "gdn.delta invalid dims/state geometry/attn_scale");
    }
    uint64_t q_bytes = 0, v_bytes = 0, gate_bytes = 0, state_bytes = 0;
    uint64_t state_elems = static_cast<uint64_t>(n_v_heads);
    if (state_elems > UINT64_MAX / static_cast<uint64_t>(state_rows)) {
        return fail(err, "gdn.delta state size overflow");
    }
    state_elems *= static_cast<uint64_t>(state_rows);
    if (state_elems > UINT64_MAX / static_cast<uint64_t>(state_cols)) {
        return fail(err, "gdn.delta state size overflow");
    }
    state_elems *= static_cast<uint64_t>(state_cols);
    if (!mulBytes(static_cast<uint64_t>(n_k_heads) * static_cast<uint64_t>(qk_dim),
                  sizeof(float), &q_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_v_heads) * static_cast<uint64_t>(v_dim),
                  sizeof(float), &v_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_v_heads), sizeof(float), &gate_bytes) ||
        !mulBytes(state_elems, sizeof(float), &state_bytes)) {
        return fail(err, "gdn.delta size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], q_bytes, "q", err) ||
        !refMinBytes(&ctx.inputs[1], q_bytes, "k", err) ||
        !refMinBytes(&ctx.inputs[2], v_bytes, "v", err) ||
        !refMinBytes(&ctx.inputs[3], gate_bytes, "beta", err) ||
        !refMinBytes(&ctx.inputs[4], gate_bytes, "decay", err) ||
        !refMinBytes(&ctx.inputs[5], state_bytes, "state", err) ||
        !refMinBytes(&ctx.outputs[0], v_bytes, "delta_out", err)) {
        return false;
    }
    auto * b = new GdnDeltaBinding();
    b->q = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->k = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->v = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->beta = static_cast<const float *>(ctx.inputs[3].device_ptr);
    b->decay = static_cast<const float *>(ctx.inputs[4].device_ptr);
    b->state = static_cast<float *>(ctx.inputs[5].device_ptr);
    b->delta_out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->n_v_heads = n_v_heads; b->n_k_heads = n_k_heads;
    b->qk_dim = qk_dim; b->v_dim = v_dim;
    b->state_rows = state_rows; b->state_cols = state_cols;
    b->attn_scale = attn_scale;
    *out_binding = b;
    return true;
}

bool launchGdnDelta(void *, void * binding, const BackendOpLaunchContext & ctx,
                    std::string * err) {
    const auto * b = static_cast<const GdnDeltaBinding *>(binding);
    if (!b) return fail(err, "gdn.delta binding null");
    const int rc = si_hip_gfx906_gdn_delta_f32(
        ctx.run->stream, b->q, b->k, b->v, b->beta, b->decay, b->state,
        b->delta_out, b->n_v_heads, b->n_k_heads, b->qk_dim, b->v_dim,
        b->state_rows, b->state_cols, b->attn_scale);
    return rc == 0 ? true : fail(err, "gdn.delta launch failed: " + std::to_string(rc));
}
void destroyGdnDelta(void *, void * binding) { delete static_cast<GdnDeltaBinding *>(binding); }

struct GdnNormBinding {
    const float * delta = nullptr, * z = nullptr, * w = nullptr;
    float * y = nullptr;
    int n_v_heads = 0, v_dim = 0, w_row_stride = 0;
    float eps = 0.0f;
};

bool prepareGdnNorm(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 3, err) || !expectedOutputs(op, 1, err)) return false;
    int n_v_heads = 0, v_dim = 0, w_row_stride = 0;
    float eps = 0.0f;
    if (!getInt(op, "n_v_heads", &n_v_heads, err) || !getInt(op, "v_dim", &v_dim, err) ||
        !getF32(op, "eps", &eps, err) ||
        !getOptInt(op, "w_row_stride", &w_row_stride, 0, err)) {
        return false;
    }
    if (n_v_heads <= 0 || v_dim <= 0 || !(eps > 0.0f) || w_row_stride < 0 ||
        (w_row_stride > 0 && w_row_stride < v_dim)) {
        return fail(err, "gdn.gated_rmsnorm invalid dims/eps/w_row_stride");
    }
    uint64_t bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(n_v_heads) * static_cast<uint64_t>(v_dim),
                  sizeof(float), &bytes)) {
        return fail(err, "gdn.gated_rmsnorm size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "delta", err) ||
        !refMinBytes(&ctx.inputs[1], bytes, "z", err) ||
        !refMinBytes(&ctx.outputs[0], bytes, "y", err)) {
        return false;
    }
    if (!refNonZero(&ctx.inputs[2], "norm_w", err)) return false;
    uint64_t w_elems = 0;
    if (w_row_stride == 0) {
        w_elems = static_cast<uint64_t>(v_dim);
    } else {
        if (static_cast<uint64_t>(n_v_heads) > UINT64_MAX / static_cast<uint64_t>(w_row_stride)) {
            return fail(err, "gdn.gated_rmsnorm norm_w size overflow");
        }
        w_elems = static_cast<uint64_t>(n_v_heads) * static_cast<uint64_t>(w_row_stride);
    }
    uint64_t w_bytes = 0;
    if (!mulBytes(w_elems, sizeof(float), &w_bytes) ||
        !refMinBytes(&ctx.inputs[2], w_bytes, "norm_w", err)) {
        return false;
    }
    const float * w = static_cast<const float *>(ctx.inputs[2].device_ptr);
    auto * b = new GdnNormBinding();
    b->delta = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->z = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->w = w;
    b->y = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->n_v_heads = n_v_heads; b->v_dim = v_dim; b->eps = eps;
    b->w_row_stride = w_row_stride;
    *out_binding = b;
    return true;
}

bool launchGdnNorm(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const GdnNormBinding *>(binding);
    if (!b) return fail(err, "gdn.gated_rmsnorm binding null");
    const int rc = si_hip_gfx906_gdn_gated_rmsnorm_f32(
        ctx.run->stream, b->delta, b->z, b->w, b->y, b->n_v_heads, b->v_dim,
        b->eps, b->w_row_stride);
    return rc == 0 ? true : fail(err, "gdn.gated_rmsnorm launch failed: " + std::to_string(rc));
}
void destroyGdnNorm(void *, void * binding) { delete static_cast<GdnNormBinding *>(binding); }

struct PleGateBinding {
    const float * key = nullptr, * qnorm = nullptr, * value = nullptr;
    float * gated = nullptr, * gate_vals = nullptr;
    int hc = 0, hidden = 0;
};

bool preparePleGate(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 3, err)) return false;
    if (op.outputs.size() < 1 || op.outputs.size() > 2) {
        return fail(err, "ple.gate expects 1..2 outputs");
    }
    int hc = 0, hidden = 0;
    if (!getInt(op, "hc", &hc, err) || !getInt(op, "hidden", &hidden, err)) return false;
    if (hc <= 0 || hidden <= 0) return fail(err, "ple.gate requires hc/hidden > 0");
    uint64_t bytes = 0, gate_bytes = 0, value_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(hc) * static_cast<uint64_t>(hidden),
                  sizeof(float), &bytes) ||
        !mulBytes(static_cast<uint64_t>(hc), sizeof(float), &gate_bytes) ||
        !mulBytes(static_cast<uint64_t>(hidden), sizeof(float), &value_bytes)) {
        return fail(err, "ple.gate size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "key", err) ||
        !refMinBytes(&ctx.inputs[1], bytes, "qnorm", err) ||
        !refMinBytes(&ctx.inputs[2], value_bytes, "value", err) ||
        !refMinBytes(&ctx.outputs[0], bytes, "gated", err)) {
        return false;
    }
    float * gate_vals = nullptr;
    if (ctx.output_count == 2) {
        if (!refMinBytes(&ctx.outputs[1], gate_bytes, "gate_vals", err)) return false;
        gate_vals = static_cast<float *>(ctx.outputs[1].device_ptr);
    }
    auto * b = new PleGateBinding();
    b->key = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->qnorm = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->value = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->gated = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->gate_vals = gate_vals;
    b->hc = hc; b->hidden = hidden;
    *out_binding = b;
    return true;
}

bool launchPleGate(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const PleGateBinding *>(binding);
    if (!b) return fail(err, "ple.gate binding null");
    const int rc = si_hip_gfx906_ple_gate_f32(
        ctx.run->stream, b->key, b->qnorm, b->value, b->gated, b->gate_vals,
        b->hc, b->hidden);
    return rc == 0 ? true : fail(err, "ple.gate launch failed: " + std::to_string(rc));
}
void destroyPleGate(void *, void * binding) { delete static_cast<PleGateBinding *>(binding); }

struct PleConvBinding {
    const float * xnorm = nullptr, * gated = nullptr, * conv_w = nullptr;
    float * hist = nullptr, * res = nullptr, * conv_out = nullptr;
    int hc_dim = 0, conv_k = 0, ngram = 0, hist_len = 0;
};

bool preparePleConv(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 5, 5, err) || !expectedOutputs(op, 2, err)) return false;
    int hc_dim = 0, conv_k = 0, ngram = 0, hist_len = 0;
    if (!getInt(op, "hc_dim", &hc_dim, err) || !getInt(op, "conv_k", &conv_k, err) ||
        !getInt(op, "ngram", &ngram, err) || !getInt(op, "hist_len", &hist_len, err)) {
        return false;
    }
    if (hc_dim <= 0 || conv_k <= 1 || ngram <= 0 ||
        static_cast<uint64_t>(conv_k - 1) * static_cast<uint64_t>(ngram) !=
            static_cast<uint64_t>(hist_len)) {
        return fail(err, "ple.conv_residual requires conv_k>1 and hist_len==(conv_k-1)*ngram");
    }
    uint64_t vec_bytes = 0, w_bytes = 0, hist_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(hc_dim), sizeof(float), &vec_bytes) ||
        !mulBytes(static_cast<uint64_t>(hc_dim) * static_cast<uint64_t>(conv_k),
                  sizeof(float), &w_bytes) ||
        !mulBytes(static_cast<uint64_t>(hc_dim) * static_cast<uint64_t>(hist_len),
                  sizeof(float), &hist_bytes)) {
        return fail(err, "ple.conv_residual size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], vec_bytes, "xnorm", err) ||
        !refMinBytes(&ctx.inputs[1], vec_bytes, "gated", err) ||
        !refMinBytes(&ctx.inputs[2], w_bytes, "conv_w", err) ||
        !refMinBytes(&ctx.inputs[3], hist_bytes, "hist", err) ||
        !refMinBytes(&ctx.inputs[4], vec_bytes, "res", err) ||
        !refMinBytes(&ctx.outputs[0], vec_bytes, "res_out", err) ||
        !refMinBytes(&ctx.outputs[1], vec_bytes, "conv_out", err)) {
        return false;
    }
    if (ctx.outputs[0].device_ptr != ctx.inputs[4].device_ptr) {
        return fail(err, "ple.conv_residual res output must alias res input (in-place)");
    }
    auto * b = new PleConvBinding();
    b->xnorm = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->gated = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->conv_w = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->hist = static_cast<float *>(ctx.inputs[3].device_ptr);
    b->res = static_cast<float *>(ctx.inputs[4].device_ptr);
    b->conv_out = static_cast<float *>(ctx.outputs[1].device_ptr);
    b->hc_dim = hc_dim; b->conv_k = conv_k; b->ngram = ngram; b->hist_len = hist_len;
    *out_binding = b;
    return true;
}

bool launchPleConv(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const PleConvBinding *>(binding);
    if (!b) return fail(err, "ple.conv_residual binding null");
    const int rc = si_hip_gfx906_ple_conv_residual_f32(
        ctx.run->stream, b->xnorm, b->gated, b->conv_w, b->hist, b->res,
        b->conv_out, b->hc_dim, b->conv_k, b->ngram, b->hist_len);
    return rc == 0 ? true : fail(err, "ple.conv_residual launch failed: " + std::to_string(rc));
}
void destroyPleConv(void *, void * binding) { delete static_cast<PleConvBinding *>(binding); }

} // namespace

bool registerGdnOps(BackendOpRegistry & reg, std::string * err) {
    if (!reg.registerOp("gdn.gate", nullptr, &prepareGdnGate, &launchGdnGate,
                         &destroyGdnGate, err)) return false;
    if (!reg.registerOp("gdn.conv1d_silu", nullptr, &prepareGdnConv, &launchGdnConv,
                         &destroyGdnConv, err)) return false;
    if (!reg.registerOp("gdn.delta", nullptr, &prepareGdnDelta, &launchGdnDelta,
                         &destroyGdnDelta, err)) return false;
    if (!reg.registerOp("gdn.gated_rmsnorm", nullptr, &prepareGdnNorm, &launchGdnNorm,
                         &destroyGdnNorm, err)) return false;
    if (!reg.registerOp("ple.gate", nullptr, &preparePleGate, &launchPleGate,
                         &destroyPleGate, err)) return false;
    if (!reg.registerOp("ple.conv_residual", nullptr, &preparePleConv, &launchPleConv,
                         &destroyPleConv, err)) return false;
    return true;
}

} // namespace detail
} // namespace mi50
} // namespace si
