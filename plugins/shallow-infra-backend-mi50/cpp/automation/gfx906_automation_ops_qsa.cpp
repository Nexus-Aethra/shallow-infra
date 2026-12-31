// MI50 backend automation ops: QSA paged attention primitives.
#include "automation/gfx906_automation_common.hpp"
#include "automation/gfx906_automation_internal.hpp"

#include "qsa/gfx906_qsa_attention_abi.h"

#include <string>

namespace si {
namespace mi50 {
namespace detail {
namespace {

bool mulU64(uint64_t a, uint64_t b, uint64_t * out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

bool validatePageStride(int page_stride_elems, int page_tokens, int kv_dim,
                        std::string * err) {
    if (page_stride_elems <= 0) return true;
    const uint64_t min_stride = static_cast<uint64_t>(page_tokens) *
                                static_cast<uint64_t>(kv_dim);
    if (static_cast<uint64_t>(page_stride_elems) < min_stride) {
        return fail(err, "QSA page_stride_elems must be 0 or >= page_tokens*kv_dim");
    }
    return true;
}

bool posRangeFits(int pos0, int M, std::string * err) {
    if (static_cast<int64_t>(pos0) + static_cast<int64_t>(M) - 1 >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return fail(err, "QSA pos0 + M - 1 exceeds int range");
    }
    return true;
}

bool qsaPoolBytes(int n_phys_pages, int page_tokens, int kv_dim, int page_stride_elems,
                  uint64_t * out) {
    const uint64_t elems_per_page = page_stride_elems > 0
        ? static_cast<uint64_t>(page_stride_elems)
        : static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(kv_dim);
    if (static_cast<uint64_t>(n_phys_pages) > UINT64_MAX / elems_per_page) return false;
    const uint64_t elems = static_cast<uint64_t>(n_phys_pages) * elems_per_page;
    return mulBytes(elems, sizeof(float), out);
}

struct QsaPreprocessBinding {
    float * q = nullptr, * k = nullptr;
    const float * q_norm_w = nullptr, * k_norm_w = nullptr;
    int M = 0, pos0 = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    int has_gate = 0, rope_dim = 0;
    float rope_base = 0.0f, eps = 0.0f;
};

bool prepareQsaPreprocess(void *, const BackendOpPrepareContext & ctx,
                          void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 2, 4, err) || !expectedOutputs(op, 0, err)) {
        return fail(err, "qsa.qk_preprocess expects 2..4 in-place inputs and zero outputs");
    }
    int M = 0, pos0 = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    int has_gate = 0, rope_dim = 0;
    float rope_base = 0.0f, eps = 0.0f;
    if (!getInt(op, "M", &M, err) || !getInt(op, "pos0", &pos0, err) ||
        !getInt(op, "n_heads", &n_heads, err) || !getInt(op, "n_kv_heads", &n_kv_heads, err) ||
        !getInt(op, "head_dim", &head_dim, err) || !getInt(op, "has_gate", &has_gate, err) ||
        !getInt(op, "rope_dim", &rope_dim, err) ||
        !getF32(op, "rope_base", &rope_base, err) || !getF32(op, "eps", &eps, err)) {
        return false;
    }
    if (M <= 0 || pos0 < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        n_heads % n_kv_heads != 0 || rope_dim < 0 || rope_dim > head_dim ||
        (rope_dim & 1) != 0 || rope_base <= 0.0f || eps <= 0.0f) {
        return fail(err, "qsa.qk_preprocess invalid dims/attrs");
    }
    if (!posRangeFits(pos0, M, err)) return false;
    if (static_cast<uint64_t>(n_heads) + static_cast<uint64_t>(n_kv_heads) >
            static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        static_cast<uint64_t>(M) >
            static_cast<uint64_t>(std::numeric_limits<int>::max()) /
                (static_cast<uint64_t>(n_heads) + static_cast<uint64_t>(n_kv_heads))) {
        return fail(err, "qsa.qk_preprocess row count overflow");
    }
    const uint64_t head_eff = has_gate ? 2ull * static_cast<uint64_t>(head_dim)
                                       : static_cast<uint64_t>(head_dim);
    uint64_t q_elems = 0, k_elems = 0, q_bytes = 0, k_bytes = 0, norm_bytes = 0;
    if (!mulU64(static_cast<uint64_t>(M) * static_cast<uint64_t>(n_heads), head_eff, &q_elems) ||
        !mulU64(static_cast<uint64_t>(M) * static_cast<uint64_t>(n_kv_heads),
                static_cast<uint64_t>(head_dim), &k_elems) ||
        !mulBytes(q_elems, sizeof(float), &q_bytes) ||
        !mulBytes(k_elems, sizeof(float), &k_bytes) ||
        !mulBytes(static_cast<uint64_t>(head_dim), sizeof(float), &norm_bytes)) {
        return fail(err, "qsa.qk_preprocess size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], q_bytes, "q", err) ||
        !refMinBytes(&ctx.inputs[1], k_bytes, "k", err)) {
        return false;
    }
    const float * qw = nullptr, * kw = nullptr;
    if (ctx.input_count == 4) {
        if (!refMinBytes(&ctx.inputs[2], norm_bytes, "q_norm_w", err) ||
            !refMinBytes(&ctx.inputs[3], norm_bytes, "k_norm_w", err)) {
            return false;
        }
        qw = static_cast<const float *>(ctx.inputs[2].device_ptr);
        kw = static_cast<const float *>(ctx.inputs[3].device_ptr);
    } else if (ctx.input_count == 3) {
        return fail(err, "qsa.qk_preprocess requires both norm weights or neither");
    }
    auto * b = new QsaPreprocessBinding();
    b->q = static_cast<float *>(ctx.inputs[0].device_ptr);
    b->k = static_cast<float *>(ctx.inputs[1].device_ptr);
    b->q_norm_w = qw; b->k_norm_w = kw;
    b->M = M; b->pos0 = pos0; b->n_heads = n_heads; b->n_kv_heads = n_kv_heads;
    b->head_dim = head_dim; b->has_gate = has_gate != 0 ? 1 : 0;
    b->rope_dim = rope_dim; b->rope_base = rope_base; b->eps = eps;
    *out_binding = b;
    return true;
}

bool launchQsaPreprocess(void *, void * binding, const BackendOpLaunchContext & ctx,
                         std::string * err) {
    const auto * b = static_cast<const QsaPreprocessBinding *>(binding);
    if (!b) return fail(err, "qsa.qk_preprocess binding null");
    const int rc = si_hip_gfx906_qsa_attn_qk_preprocess(
        ctx.run->stream, b->q, b->k, b->q_norm_w, b->k_norm_w, b->M, b->pos0,
        b->n_heads, b->n_kv_heads, b->head_dim, b->has_gate, b->rope_dim,
        b->rope_base, b->eps);
    return rc == 0 ? true : fail(err, "qsa.qk_preprocess launch failed: " + std::to_string(rc));
}
void destroyQsaPreprocess(void *, void * binding) { delete static_cast<QsaPreprocessBinding *>(binding); }

struct QsaAppendBinding {
    const float * k_new = nullptr, * v_new = nullptr;
    float * k_pool = nullptr, * v_pool = nullptr;
    const int32_t * block_table = nullptr;
    int32_t * err_code = nullptr;
    int M = 0, pos0 = 0, page_tokens = 0, kv_dim = 0;
    int n_phys_pages = 0, n_logical_pages = 0, page_stride_elems = 0;
};

bool prepareQsaAppend(void *, const BackendOpPrepareContext & ctx,
                      void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 5, 6, err) || !expectedOutputs(op, 0, err)) {
        return fail(err, "qsa.kv_append expects 5..6 in-place inputs and zero outputs");
    }
    int M = 0, pos0 = 0, page_tokens = 0, kv_dim = 0;
    int n_phys_pages = 0, n_logical_pages = 0, page_stride_elems = 0;
    if (!getInt(op, "M", &M, err) || !getInt(op, "pos0", &pos0, err) ||
        !getInt(op, "page_tokens", &page_tokens, err) ||
        !getInt(op, "kv_dim", &kv_dim, err) ||
        !getInt(op, "n_phys_pages", &n_phys_pages, err) ||
        !getInt(op, "n_logical_pages", &n_logical_pages, err) ||
        !getOptInt(op, "page_stride_elems", &page_stride_elems, 0, err)) {
        return false;
    }
    if (M <= 0 || pos0 < 0 || page_tokens <= 0 || kv_dim <= 0 ||
        n_phys_pages <= 0 || n_logical_pages <= 0 || page_stride_elems < 0) {
        return fail(err, "qsa.kv_append invalid dims");
    }
    if (!posRangeFits(pos0, M, err)) return false;
    if (!validatePageStride(page_stride_elems, page_tokens, kv_dim, err)) return false;
    const int64_t last_lp_wide =
        (static_cast<int64_t>(pos0) + static_cast<int64_t>(M) - 1) / page_tokens;
    if (last_lp_wide >= n_logical_pages) {
        return fail(err, "qsa.kv_append position exceeds logical pages");
    }
    uint64_t row_elems = 0, row_bytes = 0, table_bytes = 0, pool_bytes = 0;
    if (!mulU64(static_cast<uint64_t>(M), static_cast<uint64_t>(kv_dim), &row_elems) ||
        !mulBytes(row_elems, sizeof(float), &row_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_logical_pages), sizeof(int32_t), &table_bytes) ||
        !qsaPoolBytes(n_phys_pages, page_tokens, kv_dim, page_stride_elems, &pool_bytes)) {
        return fail(err, "qsa.kv_append size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], row_bytes, "k_new", err) ||
        !refMinBytes(&ctx.inputs[1], row_bytes, "v_new", err) ||
        !refMinBytes(&ctx.inputs[2], pool_bytes, "k_pool", err) ||
        !refMinBytes(&ctx.inputs[3], pool_bytes, "v_pool", err) ||
        !refMinBytes(&ctx.inputs[4], table_bytes, "block_table", err)) {
        return false;
    }
    int32_t * err_code = nullptr;
    if (ctx.input_count == 6) {
        if (!refMinBytes(&ctx.inputs[5], sizeof(int32_t), "err_code", err)) return false;
        err_code = static_cast<int32_t *>(ctx.inputs[5].device_ptr);
    }
    auto * b = new QsaAppendBinding();
    b->k_new = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->v_new = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->k_pool = static_cast<float *>(ctx.inputs[2].device_ptr);
    b->v_pool = static_cast<float *>(ctx.inputs[3].device_ptr);
    b->block_table = static_cast<const int32_t *>(ctx.inputs[4].device_ptr);
    b->err_code = err_code;
    b->M = M; b->pos0 = pos0; b->page_tokens = page_tokens; b->kv_dim = kv_dim;
    b->n_phys_pages = n_phys_pages; b->n_logical_pages = n_logical_pages;
    b->page_stride_elems = page_stride_elems;
    *out_binding = b;
    return true;
}

bool launchQsaAppend(void *, void * binding, const BackendOpLaunchContext & ctx,
                     std::string * err) {
    const auto * b = static_cast<const QsaAppendBinding *>(binding);
    if (!b) return fail(err, "qsa.kv_append binding null");
    const int rc = si_hip_gfx906_qsa_attn_kv_append(
        ctx.run->stream, b->k_new, b->v_new, b->k_pool, b->v_pool, b->block_table,
        b->M, b->pos0, b->page_tokens, b->kv_dim, b->n_phys_pages,
        b->n_logical_pages, b->page_stride_elems, b->err_code);
    return rc == 0 ? true : fail(err, "qsa.kv_append launch failed: " + std::to_string(rc));
}
void destroyQsaAppend(void *, void * binding) { delete static_cast<QsaAppendBinding *>(binding); }

struct QsaAttnBinding {
    const float * q = nullptr, * k_pool = nullptr, * v_pool = nullptr;
    const int32_t * block_table = nullptr, * cells = nullptr, * cells_count = nullptr;
    float * out = nullptr;
    int M = 0, pos0 = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    int page_tokens = 0, n_phys_pages = 0, n_logical_pages = 0;
    int page_stride_elems = 0, cells_stride = 0, dense = 1, has_gate = 0;
    float scale = 0.0f;
};

bool prepareQsaAttn(void *, const BackendOpPrepareContext & ctx,
                    void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 4, 7, err) || !expectedOutputs(op, 1, err)) return false;
    int M = 0, pos0 = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    int page_tokens = 0, n_phys_pages = 0, n_logical_pages = 0;
    int page_stride_elems = 0, cells_stride = 0, dense = 1, has_gate = 0;
    float scale = 0.0f;
    if (!getInt(op, "M", &M, err) || !getInt(op, "pos0", &pos0, err) ||
        !getInt(op, "n_heads", &n_heads, err) ||
        !getInt(op, "n_kv_heads", &n_kv_heads, err) ||
        !getInt(op, "head_dim", &head_dim, err) ||
        !getInt(op, "page_tokens", &page_tokens, err) ||
        !getInt(op, "n_phys_pages", &n_phys_pages, err) ||
        !getInt(op, "n_logical_pages", &n_logical_pages, err) ||
        !getOptInt(op, "page_stride_elems", &page_stride_elems, 0, err) ||
        !getOptInt(op, "cells_stride", &cells_stride, 0, err) ||
        !getOptInt(op, "dense", &dense, 1, err) ||
        !getOptInt(op, "has_gate", &has_gate, 0, err) ||
        !getF32(op, "scale", &scale, err)) {
        return false;
    }
    if (M <= 0 || pos0 < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        n_heads % n_kv_heads != 0 || page_tokens <= 0 || n_phys_pages <= 0 ||
        n_logical_pages <= 0 || page_stride_elems < 0 || cells_stride < 0 ||
        scale <= 0.0f || n_kv_heads > std::numeric_limits<int>::max() / head_dim) {
        return fail(err, "qsa.attn invalid dims/attrs");
    }
    if (!posRangeFits(pos0, M, err)) return false;
    const int kv_dim = head_dim * n_kv_heads;
    if (!validatePageStride(page_stride_elems, page_tokens, kv_dim, err)) return false;
    if (static_cast<uint64_t>(M) >
        static_cast<uint64_t>(std::numeric_limits<int>::max()) /
            static_cast<uint64_t>(n_heads)) {
        return fail(err, "qsa.attn grid size overflow");
    }
    const uint64_t kv_heads_per_token = static_cast<uint64_t>(n_kv_heads);
    const uint64_t smem_floats = static_cast<uint64_t>(head_dim) * 17ull + 32ull;
    if (kv_heads_per_token == 0 || smem_floats > 15360ull) {
        return fail(err, "qsa.attn dynamic shared memory exceeds 60 KiB");
    }
    const bool is_dense = dense != 0;
    if (!is_dense) {
        if (ctx.input_count < 6 || cells_stride <= 0) {
            return fail(err, "qsa.attn sparse mode requires cells, cells_count and cells_stride");
        }
    }
    const uint64_t head_eff = has_gate ? 2ull * static_cast<uint64_t>(head_dim)
                                       : static_cast<uint64_t>(head_dim);
    uint64_t q_elems = 0, out_elems = 0, q_bytes = 0, out_bytes = 0, table_bytes = 0,
             pool_bytes = 0;
    if (!mulU64(static_cast<uint64_t>(M) * static_cast<uint64_t>(n_heads), head_eff, &q_elems) ||
        !mulU64(static_cast<uint64_t>(M) * static_cast<uint64_t>(n_heads),
                static_cast<uint64_t>(head_dim), &out_elems) ||
        !mulBytes(q_elems, sizeof(float), &q_bytes) ||
        !mulBytes(out_elems, sizeof(float), &out_bytes) ||
        !mulBytes(static_cast<uint64_t>(n_logical_pages), sizeof(int32_t), &table_bytes) ||
        !qsaPoolBytes(n_phys_pages, page_tokens, kv_dim, page_stride_elems, &pool_bytes)) {
        return fail(err, "qsa.attn size overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], q_bytes, "q", err) ||
        !refMinBytes(&ctx.inputs[1], pool_bytes, "k_pool", err) ||
        !refMinBytes(&ctx.inputs[2], pool_bytes, "v_pool", err) ||
        !refMinBytes(&ctx.inputs[3], table_bytes, "block_table", err) ||
        !refMinBytes(&ctx.outputs[0], out_bytes, "out", err)) {
        return false;
    }
    const int32_t * cells = nullptr, * counts = nullptr;
    if (!is_dense) {
        uint64_t cells_bytes = 0, count_bytes = 0;
        if (!mulBytes(static_cast<uint64_t>(M) * static_cast<uint64_t>(cells_stride),
                      sizeof(int32_t), &cells_bytes) ||
            !mulBytes(static_cast<uint64_t>(M), sizeof(int32_t), &count_bytes) ||
            !refMinBytes(&ctx.inputs[4], cells_bytes, "cells", err) ||
            !refMinBytes(&ctx.inputs[5], count_bytes, "cells_count", err)) {
            return false;
        }
        cells = static_cast<const int32_t *>(ctx.inputs[4].device_ptr);
        counts = static_cast<const int32_t *>(ctx.inputs[5].device_ptr);
    }
    auto * b = new QsaAttnBinding();
    b->q = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->k_pool = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->v_pool = static_cast<const float *>(ctx.inputs[2].device_ptr);
    b->block_table = static_cast<const int32_t *>(ctx.inputs[3].device_ptr);
    b->cells = cells; b->cells_count = counts;
    b->out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->M = M; b->pos0 = pos0; b->n_heads = n_heads; b->n_kv_heads = n_kv_heads;
    b->head_dim = head_dim; b->page_tokens = page_tokens;
    b->n_phys_pages = n_phys_pages; b->n_logical_pages = n_logical_pages;
    b->page_stride_elems = page_stride_elems; b->cells_stride = is_dense ? 0 : cells_stride;
    b->dense = is_dense ? 1 : 0; b->has_gate = has_gate != 0 ? 1 : 0;
    b->scale = scale;
    *out_binding = b;
    return true;
}

bool launchQsaAttn(void *, void * binding, const BackendOpLaunchContext & ctx,
                   std::string * err) {
    const auto * b = static_cast<const QsaAttnBinding *>(binding);
    if (!b) return fail(err, "qsa.attn binding null");
    const int rc = si_hip_gfx906_qsa_attn_f32(
        ctx.run->stream, b->q, b->k_pool, b->v_pool, b->block_table, b->cells,
        b->cells_count, b->out, nullptr, b->M, b->pos0, b->n_heads, b->n_kv_heads,
        b->head_dim, b->page_tokens, b->n_phys_pages, b->n_logical_pages,
        b->page_stride_elems, b->cells_stride, b->dense, b->has_gate, b->scale);
    return rc == 0 ? true : fail(err, "qsa.attn launch failed: " + std::to_string(rc));
}
void destroyQsaAttn(void *, void * binding) { delete static_cast<QsaAttnBinding *>(binding); }

} // namespace

bool registerQsaOps(BackendOpRegistry & reg, std::string * err) {
    if (!reg.registerOp("qsa.qk_preprocess", nullptr, &prepareQsaPreprocess,
                         &launchQsaPreprocess, &destroyQsaPreprocess, err)) return false;
    if (!reg.registerOp("qsa.kv_append", nullptr, &prepareQsaAppend,
                         &launchQsaAppend, &destroyQsaAppend, err)) return false;
    if (!reg.registerOp("qsa.attn", nullptr, &prepareQsaAttn, &launchQsaAttn,
                         &destroyQsaAttn, err)) return false;
    return true;
}

} // namespace detail
} // namespace mi50
} // namespace si
