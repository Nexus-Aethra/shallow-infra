// Shallow Infra MI50/gfx906 backend automation adapter implementation.
#include "automation/gfx906_automation.hpp"
#include "automation/gfx906_automation_common.hpp"
#include "automation/gfx906_automation_internal.hpp"

#include "gemm/gfx906_gemm_abi.h"
#include "moe/gfx906_moe_grouped_abi.h"
#include "moe/gfx906_moe_ops_abi.h"
#include "gemm/gfx906_vec_abi.h"

#include <string>

namespace si {
namespace mi50 {
namespace {

using namespace detail;

// ---- op: vec.add -----------------------------------------------------------

struct VecAddBinding {
    const float * a = nullptr;
    const float * b = nullptr;
    float * out = nullptr;
    int n = 0;
};

bool prepareVecAdd(void *, const BackendOpPrepareContext & ctx,
                   void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 2, 2, err) || !expectedOutputs(op, 1, err)) return false;
    int n = 0;
    if (!getInt(op, "n", &n, err)) return false;
    if (n <= 0) return fail(err, "vec.add requires n > 0");
    uint64_t bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(n), sizeof(float), &bytes)) {
        return fail(err, "vec.add byte size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "a", err) ||
        !refMinBytes(&ctx.inputs[1], bytes, "b", err) ||
        !refMinBytes(&ctx.outputs[0], bytes, "out", err)) {
        return false;
    }
    auto * b = new VecAddBinding();
    b->a = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->b = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->n = n;
    *out_binding = b;
    return true;
}

bool launchVecAdd(void *, void * binding, const BackendOpLaunchContext & ctx,
                  std::string * err) {
    const auto * b = static_cast<const VecAddBinding *>(binding);
    if (!b) return fail(err, "vec.add binding null");
    const int rc = si_hip_gfx906_vec_add_f32(ctx.run->stream, b->out, b->a, b->b, b->n);
    return rc == 0 ? true : fail(err, "vec.add launch failed: " + std::to_string(rc));
}

void destroyVecAdd(void *, void * binding) {
    delete static_cast<VecAddBinding *>(binding);
}

// ---- op: vec.rmsnorm -------------------------------------------------------

struct RmsNormBinding {
    const float * x = nullptr;
    const float * w = nullptr;
    float * y = nullptr;
    int rows = 0;
    int n = 0;
    float eps = 0.0f;
    int w_row_stride = 0;
};

bool prepareRmsNorm(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 2, err) || !expectedOutputs(op, 1, err)) return false;
    int rows = 0, n = 0, w_row_stride = 0;
    float eps = 0.0f;
    if (!getInt(op, "rows", &rows, err) || !getInt(op, "n", &n, err) ||
        !getF32(op, "eps", &eps, err) ||
        !getOptInt(op, "w_row_stride", &w_row_stride, 0, err)) {
        return false;
    }
    if (rows <= 0 || n <= 0) return fail(err, "vec.rmsnorm requires rows>0 and n>0");
    if (!(eps > 0.0f)) return fail(err, "vec.rmsnorm requires eps > 0");
    if (w_row_stride < 0 || (w_row_stride > 0 && w_row_stride < n)) {
        return fail(err, "vec.rmsnorm requires w_row_stride == 0 or >= n");
    }
    uint64_t elems = 0;
    if (static_cast<uint64_t>(rows) > UINT64_MAX / static_cast<uint64_t>(n)) {
        return fail(err, "vec.rmsnorm element count overflow");
    }
    elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(n);
    uint64_t bytes = 0;
    if (!mulBytes(elems, sizeof(float), &bytes)) {
        return fail(err, "vec.rmsnorm byte size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "x", err) ||
        !refMinBytes(&ctx.outputs[0], bytes, "y", err)) {
        return false;
    }
    const float * w = nullptr;
    if (ctx.input_count == 2) {
        if (!refNonZero(&ctx.inputs[1], "w", err)) return false;
        uint64_t w_elems = 0;
        if (w_row_stride == 0) {
            w_elems = static_cast<uint64_t>(n);
        } else {
            if (static_cast<uint64_t>(rows) > UINT64_MAX / static_cast<uint64_t>(w_row_stride)) {
                return fail(err, "vec.rmsnorm weight size overflow");
            }
            w_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(w_row_stride);
        }
        uint64_t w_bytes = 0;
        if (!mulBytes(w_elems, sizeof(float), &w_bytes) ||
            !refMinBytes(&ctx.inputs[1], w_bytes, "w", err)) {
            return false;
        }
        w = static_cast<const float *>(ctx.inputs[1].device_ptr);
    }
    auto * b = new RmsNormBinding();
    b->x = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->w = w;
    b->y = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->rows = rows;
    b->n = n;
    b->eps = eps;
    b->w_row_stride = w_row_stride;
    *out_binding = b;
    return true;
}

bool launchRmsNorm(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const RmsNormBinding *>(binding);
    if (!b) return fail(err, "vec.rmsnorm binding null");
    const int rc = si_hip_gfx906_vec_rmsnorm_f32(
        ctx.run->stream, b->x, b->w, b->y, b->rows, b->n, b->eps, b->w_row_stride);
    return rc == 0 ? true : fail(err, "vec.rmsnorm launch failed: " + std::to_string(rc));
}

void destroyRmsNorm(void *, void * binding) {
    delete static_cast<RmsNormBinding *>(binding);
}

// ---- op: vec.argmax --------------------------------------------------------

struct ArgmaxBinding {
    const float * x = nullptr;
    int32_t * out = nullptr;
    int rows = 0;
    int n = 0;
};

bool prepareArgmax(void *, const BackendOpPrepareContext & ctx,
                   void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 1, err) || !expectedOutputs(op, 1, err)) return false;
    int rows = 0, n = 0;
    if (!getInt(op, "rows", &rows, err) || !getInt(op, "n", &n, err)) return false;
    if (rows <= 0 || n <= 0) return fail(err, "vec.argmax requires rows>0 and n>0");
    uint64_t x_bytes = 0, out_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(rows) * static_cast<uint64_t>(n),
                  sizeof(float), &x_bytes) ||
        !mulBytes(static_cast<uint64_t>(rows), sizeof(int32_t), &out_bytes)) {
        return fail(err, "vec.argmax size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], x_bytes, "x", err) ||
        !refMinBytes(&ctx.outputs[0], out_bytes, "idx", err)) {
        return false;
    }
    auto * b = new ArgmaxBinding();
    b->x = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->out = static_cast<int32_t *>(ctx.outputs[0].device_ptr);
    b->rows = rows;
    b->n = n;
    *out_binding = b;
    return true;
}

bool launchArgmax(void *, void * binding, const BackendOpLaunchContext & ctx,
                  std::string * err) {
    const auto * b = static_cast<const ArgmaxBinding *>(binding);
    if (!b) return fail(err, "vec.argmax binding null");
    const int rc = si_hip_gfx906_vec_argmax_f32(
        ctx.run->stream, b->x, b->out, b->rows, b->n);
    return rc == 0 ? true : fail(err, "vec.argmax launch failed: " + std::to_string(rc));
}

void destroyArgmax(void *, void * binding) {
    delete static_cast<ArgmaxBinding *>(binding);
}

// ---- op: gemm --------------------------------------------------------------

struct GemmBinding {
    const void * w = nullptr;
    const float * x = nullptr;
    float * y = nullptr;
    int w_type = 0;
    int rows = 0;
    int cols = 0;
    int m = 0;
    size_t row_bytes = 0;
};

bool gemmRowBytes(int w_type, int cols, uint64_t * out) {
    switch (w_type) {
        case 0:
            *out = static_cast<uint64_t>(cols) * 4ull;
            return true;
        case 1:
        case 30:
            *out = static_cast<uint64_t>(cols) * 2ull;
            return true;
        case 8:
            if (cols <= 0 || cols % 32 != 0) return false;
            *out = static_cast<uint64_t>(cols / 32) * 34ull;
            return true;
        case 12:
            if (cols <= 0 || cols % 256 != 0) return false;
            *out = static_cast<uint64_t>(cols / 256) * 144ull;
            return true;
        case 13:
            if (cols <= 0 || cols % 256 != 0) return false;
            *out = static_cast<uint64_t>(cols / 256) * 176ull;
            return true;
        case 14:
            if (cols <= 0 || cols % 256 != 0) return false;
            *out = static_cast<uint64_t>(cols / 256) * 210ull;
            return true;
        default:
            return false;
    }
}

bool prepareGemm(void *, const BackendOpPrepareContext & ctx,
                 void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 2, 2, err) || !expectedOutputs(op, 1, err)) return false;
    int w_type = 0, rows = 0, cols = 0, m = 0;
    uint64_t row_bytes = 0;
    if (!getInt(op, "w_type", &w_type, err) || !getInt(op, "rows", &rows, err) ||
        !getInt(op, "cols", &cols, err) || !getInt(op, "m", &m, err) ||
        !getU64(op, "row_bytes", &row_bytes, err)) {
        return false;
    }
    if (!validQuantType(w_type)) return fail(err, "gemm unsupported w_type");
    if (rows <= 0 || cols <= 0 || m <= 0 || row_bytes == 0) {
        return fail(err, "gemm requires rows/cols/m/row_bytes > 0");
    }
    uint64_t expected_row_bytes = 0;
    if (!gemmRowBytes(w_type, cols, &expected_row_bytes) ||
        row_bytes != expected_row_bytes) {
        return fail(err, "gemm row_bytes/cols do not match w_type geometry");
    }
    if (row_bytes > std::numeric_limits<size_t>::max()) {
        return fail(err, "gemm row_bytes out of range");
    }
    uint64_t x_bytes = 0, y_bytes = 0, w_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(m) * static_cast<uint64_t>(cols),
                  sizeof(float), &x_bytes) ||
        !mulBytes(static_cast<uint64_t>(m) * static_cast<uint64_t>(rows),
                  sizeof(float), &y_bytes) ||
        !mulBytes(static_cast<uint64_t>(rows), row_bytes, &w_bytes)) {
        return fail(err, "gemm byte size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], w_bytes, "w", err) ||
        !refMinBytes(&ctx.inputs[1], x_bytes, "x", err) ||
        !refMinBytes(&ctx.outputs[0], y_bytes, "y", err)) {
        return false;
    }
    auto * b = new GemmBinding();
    b->w = ctx.inputs[0].device_ptr;
    b->x = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->y = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->w_type = w_type;
    b->rows = rows;
    b->cols = cols;
    b->m = m;
    b->row_bytes = static_cast<size_t>(row_bytes);
    *out_binding = b;
    return true;
}

bool launchGemm(void *, void * binding, const BackendOpLaunchContext & ctx,
                std::string * err) {
    const auto * b = static_cast<const GemmBinding *>(binding);
    if (!b) return fail(err, "gemm binding null");
    if (!ctx.run || !ctx.run->stream) {
        return fail(err, "gemm requires a non-null stream");
    }
    int rc = 0;
    const bool quant = (b->w_type == 8 || b->w_type == 12 || b->w_type == 13 ||
                        b->w_type == 14);
    if (quant && b->m == 1) {
        rc = si_hip_gfx906_qgemv_on_stream(ctx.run->stream, b->w_type, b->w,
                                           b->x, b->y, b->rows, b->cols, b->row_bytes);
    } else if (quant) {
        rc = si_hip_gfx906_qgemm_on_stream(ctx.run->stream, b->w_type, b->w,
                                           b->x, b->y, b->rows, b->cols, b->m,
                                           b->row_bytes);
    } else {
        rc = si_hip_gfx906_fgemm_on_stream(ctx.run->stream, b->w_type, b->w,
                                           b->x, b->y, b->rows, b->cols, b->m,
                                           b->row_bytes);
    }
    return rc == 0 ? true : fail(err, "gemm launch failed: " + std::to_string(rc));
}

void destroyGemm(void *, void * binding) {
    delete static_cast<GemmBinding *>(binding);
}

// ---- op: moe.softmax -------------------------------------------------------

struct SoftmaxBinding {
    const float * logits = nullptr;
    float * probs = nullptr;
    int tokens = 0;
    int n_experts = 0;
};

bool prepareSoftmax(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 1, err) || !expectedOutputs(op, 1, err)) return false;
    int tokens = 0, n_experts = 0;
    if (!getInt(op, "tokens", &tokens, err) ||
        !getInt(op, "n_experts", &n_experts, err)) {
        return false;
    }
    if (tokens <= 0 || n_experts <= 0) return fail(err, "moe.softmax requires positive dims");
    uint64_t bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(tokens) * static_cast<uint64_t>(n_experts),
                  sizeof(float), &bytes)) {
        return fail(err, "moe.softmax size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], bytes, "logits", err) ||
        !refMinBytes(&ctx.outputs[0], bytes, "probs", err)) {
        return false;
    }
    auto * b = new SoftmaxBinding();
    b->logits = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->probs = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->tokens = tokens;
    b->n_experts = n_experts;
    *out_binding = b;
    return true;
}

bool launchSoftmax(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const SoftmaxBinding *>(binding);
    if (!b) return fail(err, "moe.softmax binding null");
    const int rc = si_hip_gfx906_moe_softmax_f32(
        ctx.run->stream, b->logits, b->probs, b->tokens, b->n_experts);
    return rc == 0 ? true : fail(err, "moe.softmax launch failed: " + std::to_string(rc));
}

void destroySoftmax(void *, void * binding) {
    delete static_cast<SoftmaxBinding *>(binding);
}

// ---- op: moe.topk ----------------------------------------------------------

struct TopkBinding {
    const float * probs = nullptr;
    int32_t * ids = nullptr;
    float * weights = nullptr;
    int tokens = 0;
    int n_experts = 0;
    int top_k = 0;
    float renorm_floor = 0.0f;
    int renorm = 1;
};

bool prepareTopk(void *, const BackendOpPrepareContext & ctx,
                 void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 1, err) || !expectedOutputs(op, 2, err)) return false;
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
        return fail(err, "moe.topk invalid dimensions");
    }
    if (!(renorm_floor > 0.0f)) {
        return fail(err, "moe.topk requires renorm_floor > 0");
    }
    uint64_t prob_bytes = 0, sel_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(tokens) * static_cast<uint64_t>(n_experts),
                  sizeof(float), &prob_bytes) ||
        !mulBytes(static_cast<uint64_t>(tokens) * static_cast<uint64_t>(top_k),
                  sizeof(float), &sel_bytes)) {
        return fail(err, "moe.topk size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], prob_bytes, "probs", err) ||
        !refMinBytes(&ctx.outputs[0], sel_bytes, "topk_ids", err) ||
        !refMinBytes(&ctx.outputs[1], sel_bytes, "topk_weights", err)) {
        return false;
    }
    auto * b = new TopkBinding();
    b->probs = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->ids = static_cast<int32_t *>(ctx.outputs[0].device_ptr);
    b->weights = static_cast<float *>(ctx.outputs[1].device_ptr);
    b->tokens = tokens;
    b->n_experts = n_experts;
    b->top_k = top_k;
    b->renorm_floor = renorm_floor;
    b->renorm = renorm != 0 ? 1 : 0;
    *out_binding = b;
    return true;
}

bool launchTopk(void *, void * binding, const BackendOpLaunchContext & ctx,
                std::string * err) {
    const auto * b = static_cast<const TopkBinding *>(binding);
    if (!b) return fail(err, "moe.topk binding null");
    const int rc = si_hip_gfx906_moe_topk_renorm_f32(
        ctx.run->stream, b->probs, b->ids, b->weights, b->tokens, b->n_experts,
        b->top_k, b->renorm_floor, b->renorm);
    return rc == 0 ? true : fail(err, "moe.topk launch failed: " + std::to_string(rc));
}

void destroyTopk(void *, void * binding) {
    delete static_cast<TopkBinding *>(binding);
}

// ---- op: moe.grouped -------------------------------------------------------

struct GroupedBinding {
    SiGfxMoeGroupedArgs args{};
};

bool groupedRowBytes(int w_type, int cols, uint64_t * out) {
    int block_elems = 0, block_bytes = 0;
    switch (w_type) {
        case 8: block_elems = 32; block_bytes = 34; break;
        case 12: block_elems = 256; block_bytes = 144; break;
        case 13: block_elems = 256; block_bytes = 176; break;
        case 14: block_elems = 256; block_bytes = 210; break;
        default: return false;
    }
    if (cols <= 0 || cols % block_elems != 0) return false;
    *out = static_cast<uint64_t>(cols / block_elems) * static_cast<uint64_t>(block_bytes);
    return true;
}

bool prepareGrouped(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 7, 8, err) || !expectedOutputs(op, 1, err)) return false;
    int w_type = 0, down_w_type = 0, n_tokens = 0, top_k = 0, n_slots = 0;
    int n_experts = 0, hidden = 0, ff = 0;
    uint64_t stride_gu = 0, stride_down = 0, scratch_bytes = 0;
    if (!getInt(op, "w_type", &w_type, err) ||
        !getOptInt(op, "down_w_type", &down_w_type, 0, err) ||
        !getInt(op, "n_tokens", &n_tokens, err) ||
        !getInt(op, "top_k", &top_k, err) ||
        !getInt(op, "n_slots", &n_slots, err) ||
        !getInt(op, "n_experts", &n_experts, err) ||
        !getInt(op, "hidden", &hidden, err) ||
        !getInt(op, "ff", &ff, err) ||
        !getU64(op, "slot_stride_gate_up", &stride_gu, err) ||
        !getU64(op, "slot_stride_down", &stride_down, err) ||
        !getOptU64(op, "scratch_bytes", &scratch_bytes, 0, err)) {
        return false;
    }
    const int down_type = down_w_type == 0 ? w_type : down_w_type;
    uint64_t row_bytes_gu = 0, row_bytes_down = 0;
    if (!groupedRowBytes(w_type, hidden, &row_bytes_gu) ||
        !groupedRowBytes(down_type, ff, &row_bytes_down)) {
        return fail(err, "moe.grouped unsupported quant type or non-block-aligned dims");
    }
    if (n_tokens <= 0 || top_k <= 0 || n_slots <= 0 || n_experts <= 0 ||
        hidden <= 0 || ff <= 0 || stride_gu == 0 || stride_down == 0) {
        return fail(err, "moe.grouped invalid dimensions/strides");
    }
    if (static_cast<uint64_t>(n_tokens) >
        static_cast<uint64_t>(std::numeric_limits<int>::max()) / static_cast<uint64_t>(top_k)) {
        return fail(err, "moe.grouped assignment count overflow");
    }
    if (static_cast<uint64_t>(ff) > UINT64_MAX / row_bytes_gu ||
        static_cast<uint64_t>(hidden) > UINT64_MAX / row_bytes_down) {
        return fail(err, "moe.grouped expected stride overflow");
    }
    if (stride_gu != static_cast<uint64_t>(ff) * row_bytes_gu ||
        stride_down != static_cast<uint64_t>(hidden) * row_bytes_down) {
        return fail(err, "moe.grouped slot strides do not match quant geometry");
    }
    if (static_cast<uint64_t>(n_slots) > UINT64_MAX / stride_gu ||
        static_cast<uint64_t>(n_slots) > UINT64_MAX / stride_down) {
        return fail(err, "moe.grouped slot size overflow");
    }
    const uint64_t gu_bytes = static_cast<uint64_t>(n_slots) * stride_gu;
    const uint64_t down_bytes = static_cast<uint64_t>(n_slots) * stride_down;
    uint64_t x_bytes = 0, out_bytes = 0;
    uint64_t map_bytes = 0, assign_bytes = 0;
    if (!mulBytes(static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(hidden),
                  sizeof(float), &x_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_experts), sizeof(int32_t), &map_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k),
                  sizeof(int32_t), &assign_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(hidden),
                  sizeof(float), &out_bytes)) {
        return fail(err, "moe.grouped tensor size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], gu_bytes, "gate_slots", err) ||
        !refMinBytes(&ctx.inputs[1], gu_bytes, "up_slots", err) ||
        !refMinBytes(&ctx.inputs[2], down_bytes, "down_slots", err) ||
        !refMinBytes(&ctx.inputs[3], map_bytes, "slot_map", err) ||
        !refMinBytes(&ctx.inputs[4], assign_bytes, "token_experts", err) ||
        !refMinBytes(&ctx.inputs[5], assign_bytes, "token_weights", err) ||
        !refMinBytes(&ctx.inputs[6], x_bytes, "x", err) ||
        !refMinBytes(&ctx.outputs[0], out_bytes, "out", err)) {
        return false;
    }
    const uint64_t lds_bytes = static_cast<uint64_t>(ff) * sizeof(float);
    const bool use_lds = lds_bytes <= 32u * 1024u;
    if (use_lds) {
        if (scratch_bytes != 0 && ctx.input_count == 8 &&
            !refMinBytes(&ctx.inputs[7], scratch_bytes, "scratch", err)) {
            return false;
        }
    } else {
        const uint64_t assignments = static_cast<uint64_t>(n_tokens) *
                                     static_cast<uint64_t>(top_k);
        if (assignments > UINT64_MAX / lds_bytes) {
            return fail(err, "moe.grouped scratch requirement overflow");
        }
        const uint64_t need = assignments * lds_bytes;
        if (ctx.input_count != 8 || scratch_bytes < need) {
            return fail(err, "moe.grouped requires scratch_bytes >= n_tokens*top_k*ff*4");
        }
        if (!refMinBytes(&ctx.inputs[7], scratch_bytes, "scratch", err)) return false;
    }
    void * scratch = nullptr;
    if (ctx.input_count == 8) scratch = ctx.inputs[7].device_ptr;

    auto * b = new GroupedBinding();
    SiGfxMoeGroupedArgs & a = b->args;
    a.gate_slots = ctx.inputs[0].device_ptr;
    a.up_slots = ctx.inputs[1].device_ptr;
    a.down_slots = ctx.inputs[2].device_ptr;
    a.slot_map = static_cast<const int32_t *>(ctx.inputs[3].device_ptr);
    a.token_experts = static_cast<const int32_t *>(ctx.inputs[4].device_ptr);
    a.token_weights = static_cast<const float *>(ctx.inputs[5].device_ptr);
    a.w_type = w_type;
    a.down_w_type = down_type;
    a.n_tokens = n_tokens;
    a.top_k = top_k;
    a.n_slots = n_slots;
    a.n_experts = n_experts;
    a.hidden = hidden;
    a.ff = ff;
    a.slot_stride_gate_up = static_cast<size_t>(stride_gu);
    a.slot_stride_down = static_cast<size_t>(stride_down);
    a.x = static_cast<const float *>(ctx.inputs[6].device_ptr);
    a.out = static_cast<float *>(ctx.outputs[0].device_ptr);
    a.scratch = scratch;
    a.scratch_bytes = static_cast<size_t>(scratch_bytes);
    *out_binding = b;
    return true;
}

bool launchGrouped(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const GroupedBinding *>(binding);
    if (!b) return fail(err, "moe.grouped binding null");
    if (!ctx.run || !ctx.run->stream) {
        return fail(err, "moe.grouped requires a non-null stream");
    }
    const int rc = si_hip_gfx906_moe_grouped_on_stream(ctx.run->stream, &b->args);
    return rc == 0 ? true : fail(err, "moe.grouped launch failed: " + std::to_string(rc));
}

void destroyGrouped(void *, void * binding) {
    delete static_cast<GroupedBinding *>(binding);
}

BackendOpRegistry & registry() {
    static BackendOpRegistry reg = []() {
        BackendOpRegistry r;
        std::string err;
        auto add = [&](const char * name, BackendOpPrepareFn prep,
                       BackendOpLaunchFn launch, BackendOpDestroyFn destroy) {
            if (!r.registerOp(name, nullptr, prep, launch, destroy, &err)) {
                std::abort();
            }
        };
        add("vec.add", &prepareVecAdd, &launchVecAdd, &destroyVecAdd);
        add("vec.rmsnorm", &prepareRmsNorm, &launchRmsNorm, &destroyRmsNorm);
        add("vec.argmax", &prepareArgmax, &launchArgmax, &destroyArgmax);
        add("gemm", &prepareGemm, &launchGemm, &destroyGemm);
        add("moe.softmax", &prepareSoftmax, &launchSoftmax, &destroySoftmax);
        add("moe.topk", &prepareTopk, &launchTopk, &destroyTopk);
        add("moe.grouped", &prepareGrouped, &launchGrouped, &destroyGrouped);
        if (!detail::registerVecHcOps(r, &err) ||
            !detail::registerMoeSharedOps(r, &err) ||
            !detail::registerMoeRouterOps(r, &err) ||
            !detail::registerGdnOps(r, &err) ||
            !detail::registerQsaOps(r, &err) ||
            !detail::registerQsaIndexerOps(r, &err)) {
            std::abort();
        }
        return r;
    }();
    return reg;
}

} // namespace

Mi50BackendSlotPlugin::Mi50BackendSlotPlugin()
    : AutomatedBackendSlotPlugin(&registry()) {}

} // namespace mi50
} // namespace si

extern "C" void * si_mi50_backend_slot_plugin_create(void) {
    try {
        auto * p = new si::mi50::Mi50BackendSlotPlugin();
        return static_cast<void *>(p);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void si_mi50_backend_slot_plugin_destroy(void * plugin) {
    try {
        delete static_cast<si::mi50::Mi50BackendSlotPlugin *>(plugin);
    } catch (...) {
        // C ABI must not throw across the boundary.
    }
}