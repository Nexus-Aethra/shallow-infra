// MI50 backend automation ops: QSA lightning indexer primitives.
#include "automation/gfx906_automation_common.hpp"
#include "automation/gfx906_automation_internal.hpp"

#include "qsa/gfx906_qsa_indexer_abi.h"

#include <limits>
#include <string>

namespace si {
namespace mi50 {
namespace detail {
namespace {

// gfx906 LDS budget used by the existing QSA attention adapter (60 KiB).
constexpr uint64_t kMaxDynamicSmemFloats = 15360ull;

bool checkedMulU64(uint64_t a, uint64_t b, uint64_t * out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

bool checkedPosEnd(int pos0, int M, int * out, std::string * err) {
    const int64_t end = static_cast<int64_t>(pos0) + static_cast<int64_t>(M);
    if (end > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return fail(err, "QSA indexer pos0 + M exceeds int range");
    }
    *out = static_cast<int>(end);
    return true;
}

bool checkedRope(int rope_dim, int idx_dim, std::string * err) {
    if (rope_dim < 0 || rope_dim > idx_dim || (rope_dim & 1) != 0) {
        return fail(err, "QSA indexer invalid rope_dim");
    }
    return true;
}

bool checkedMatrixBytes(uint64_t rows, uint64_t cols, uint64_t * elems,
                        uint64_t * bytes, const char * what, std::string * err) {
    if (!checkedMulU64(rows, cols, elems) ||
        !mulBytes(*elems, sizeof(float), bytes)) {
        return fail(err, std::string(what) + " element/byte count overflow");
    }
    return true;
}

bool checkedI32Bytes(uint64_t elems, uint64_t * bytes, const char * what,
                     std::string * err) {
    if (!mulBytes(elems, sizeof(int32_t), bytes)) {
        return fail(err, std::string(what) + " byte count overflow");
    }
    return true;
}

// ---- op: qsa.idx_append_pool -----------------------------------------------

struct QsaIdxAppendBinding {
    const float * raw_new = nullptr;
    float * raw_cache = nullptr;
    float * pools = nullptr;
    const float * norm_w = nullptr;
    int M = 0, pos0 = 0, cap_cells = 0, cap_pools = 0;
    int idx_dim = 0, kpool = 0, rope_dim = 0;
    float rope_base = 0.0f, eps = 0.0f;
};

bool prepareQsaIdxAppendPool(void *, const BackendOpPrepareContext & ctx,
                             void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 3, 4, err) || !expectedOutputs(op, 0, err)) {
        return fail(err, "qsa.idx_append_pool expects 3..4 inputs and zero outputs");
    }
    int M = 0, pos0 = 0, cap_cells = 0, cap_pools = 0;
    int idx_dim = 0, kpool = 0, rope_dim = 0;
    float rope_base = 0.0f, eps = 0.0f;
    if (!getInt(op, "M", &M, err) || !getInt(op, "pos0", &pos0, err) ||
        !getInt(op, "cap_cells", &cap_cells, err) ||
        !getInt(op, "cap_pools", &cap_pools, err) ||
        !getInt(op, "idx_dim", &idx_dim, err) ||
        !getInt(op, "kpool", &kpool, err) ||
        !getInt(op, "rope_dim", &rope_dim, err) ||
        !getF32(op, "rope_base", &rope_base, err) ||
        !getF32(op, "eps", &eps, err)) {
        return false;
    }
    if (M <= 0 || pos0 < 0 || cap_cells <= 0 || cap_pools <= 0 || idx_dim <= 0 ||
        kpool <= 0 || rope_base <= 0.0f || eps <= 0.0f) {
        return fail(err, "qsa.idx_append_pool invalid dims/attrs");
    }
    if (!checkedRope(rope_dim, idx_dim, err)) return false;
    if (static_cast<uint64_t>(idx_dim) + 4ull > kMaxDynamicSmemFloats) {
        return fail(err, "qsa.idx_append_pool dynamic shared memory exceeds 60 KiB");
    }
    int end_cells = 0;
    if (!checkedPosEnd(pos0, M, &end_cells, err)) return false;
    if (end_cells > cap_cells) {
        return fail(err, "qsa.idx_append_pool pos0 + M exceeds cap_cells");
    }
    const int n_pool_total = end_cells / kpool;
    if (n_pool_total > cap_pools) {
        return fail(err, "qsa.idx_append_pool pooled blocks exceed cap_pools");
    }
    uint64_t elems = 0, raw_new_bytes = 0, cache_bytes = 0, pools_bytes = 0;
    uint64_t norm_bytes = 0;
    if (!checkedMatrixBytes(static_cast<uint64_t>(M), static_cast<uint64_t>(idx_dim),
                            &elems, &raw_new_bytes, "qsa.idx_append_pool raw_new", err) ||
        !checkedMatrixBytes(static_cast<uint64_t>(cap_cells),
                            static_cast<uint64_t>(idx_dim), &elems, &cache_bytes,
                            "qsa.idx_append_pool raw_cache", err) ||
        !checkedMatrixBytes(static_cast<uint64_t>(cap_pools),
                            static_cast<uint64_t>(idx_dim), &elems, &pools_bytes,
                            "qsa.idx_append_pool pools", err) ||
        !mulBytes(static_cast<uint64_t>(idx_dim), sizeof(float), &norm_bytes)) {
        return false;
    }
    if (!refMinBytes(&ctx.inputs[0], raw_new_bytes, "raw_new", err) ||
        !refMinBytes(&ctx.inputs[1], cache_bytes, "raw_cache", err) ||
        !refMinBytes(&ctx.inputs[2], pools_bytes, "pools", err)) {
        return false;
    }
    const float * norm_w = nullptr;
    if (ctx.input_count == 4) {
        if (!refMinBytes(&ctx.inputs[3], norm_bytes, "norm_w", err)) return false;
        norm_w = static_cast<const float *>(ctx.inputs[3].device_ptr);
    }
    auto * b = new QsaIdxAppendBinding();
    b->raw_new = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->raw_cache = static_cast<float *>(ctx.inputs[1].device_ptr);
    b->pools = static_cast<float *>(ctx.inputs[2].device_ptr);
    b->norm_w = norm_w;
    b->M = M; b->pos0 = pos0; b->cap_cells = cap_cells; b->cap_pools = cap_pools;
    b->idx_dim = idx_dim; b->kpool = kpool; b->rope_dim = rope_dim;
    b->rope_base = rope_base; b->eps = eps;
    *out_binding = b;
    return true;
}

bool launchQsaIdxAppendPool(void *, void * binding, const BackendOpLaunchContext & ctx,
                            std::string * err) {
    const auto * b = static_cast<const QsaIdxAppendBinding *>(binding);
    if (!b) return fail(err, "qsa.idx_append_pool binding null");
    const int rc = si_hip_gfx906_qsa_idx_append_pool(
        ctx.run->stream, b->raw_new, b->raw_cache, b->pools, b->M, b->pos0,
        b->cap_cells, b->cap_pools, b->idx_dim, b->kpool, b->norm_w, b->rope_dim,
        b->rope_base, b->eps);
    return rc == 0 ? true
                   : fail(err, "qsa.idx_append_pool launch failed: " + std::to_string(rc));
}

void destroyQsaIdxAppendPool(void *, void * binding) {
    delete static_cast<QsaIdxAppendBinding *>(binding);
}

// ---- op: qsa.idx_prepare_q -------------------------------------------------

struct QsaIdxPrepareQBinding {
    const float * q_in = nullptr;
    float * q_out = nullptr;
    const float * norm_w = nullptr;
    int M = 0, pos0 = 0, n_heads = 0, idx_dim = 0, rope_dim = 0;
    float rope_base = 0.0f, eps = 0.0f;
};

bool prepareQsaIdxPrepareQ(void *, const BackendOpPrepareContext & ctx,
                           void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 2, err) || !expectedOutputs(op, 1, err)) return false;
    int M = 0, pos0 = 0, n_heads = 0, idx_dim = 0, rope_dim = 0;
    float rope_base = 0.0f, eps = 0.0f;
    if (!getInt(op, "M", &M, err) || !getInt(op, "pos0", &pos0, err) ||
        !getInt(op, "n_heads", &n_heads, err) ||
        !getInt(op, "idx_dim", &idx_dim, err) ||
        !getInt(op, "rope_dim", &rope_dim, err) ||
        !getF32(op, "rope_base", &rope_base, err) ||
        !getF32(op, "eps", &eps, err)) {
        return false;
    }
    if (M <= 0 || pos0 < 0 || n_heads <= 0 || idx_dim <= 0 ||
        rope_base <= 0.0f || eps <= 0.0f) {
        return fail(err, "qsa.idx_prepare_q invalid dims/attrs");
    }
    if (!checkedRope(rope_dim, idx_dim, err)) return false;
    if (static_cast<int64_t>(pos0) + static_cast<int64_t>(M) - 1 >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return fail(err, "qsa.idx_prepare_q pos0 + M exceeds int range");
    }
    uint64_t rows = 0, q_elems = 0, q_bytes = 0, norm_bytes = 0;
    if (!checkedMulU64(static_cast<uint64_t>(M), static_cast<uint64_t>(n_heads), &rows) ||
        !checkedMatrixBytes(rows, static_cast<uint64_t>(idx_dim), &q_elems, &q_bytes,
                            "qsa.idx_prepare_q", err) ||
        !mulBytes(static_cast<uint64_t>(idx_dim), sizeof(float), &norm_bytes)) {
        return false;
    }
    if (rows > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        return fail(err, "qsa.idx_prepare_q M * n_heads exceeds int range");
    }
    if (!refMinBytes(&ctx.inputs[0], q_bytes, "q_in", err) ||
        !refMinBytes(&ctx.outputs[0], q_bytes, "q_out", err)) {
        return false;
    }
    const float * norm_w = nullptr;
    if (ctx.input_count == 2) {
        if (!refMinBytes(&ctx.inputs[1], norm_bytes, "norm_w", err)) return false;
        norm_w = static_cast<const float *>(ctx.inputs[1].device_ptr);
    }
    auto * b = new QsaIdxPrepareQBinding();
    b->q_in = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->q_out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->norm_w = norm_w;
    b->M = M; b->pos0 = pos0; b->n_heads = n_heads; b->idx_dim = idx_dim;
    b->rope_dim = rope_dim; b->rope_base = rope_base; b->eps = eps;
    *out_binding = b;
    return true;
}

bool launchQsaIdxPrepareQ(void *, void * binding, const BackendOpLaunchContext & ctx,
                          std::string * err) {
    const auto * b = static_cast<const QsaIdxPrepareQBinding *>(binding);
    if (!b) return fail(err, "qsa.idx_prepare_q binding null");
    const int rc = si_hip_gfx906_qsa_idx_prepare_q(
        ctx.run->stream, b->q_in, b->q_out, b->M, b->pos0, b->n_heads, b->idx_dim,
        b->norm_w, b->rope_dim, b->rope_base, b->eps);
    return rc == 0 ? true
                   : fail(err, "qsa.idx_prepare_q launch failed: " + std::to_string(rc));
}

void destroyQsaIdxPrepareQ(void *, void * binding) {
    delete static_cast<QsaIdxPrepareQBinding *>(binding);
}

// ---- op: qsa.idx_select ----------------------------------------------------

struct QsaIdxSelectBinding {
    const float * q = nullptr, * pools = nullptr;
    float * scores_out = nullptr;
    int32_t * sel_pools_out = nullptr, * pools_count_out = nullptr;
    int32_t * cells_out = nullptr, * cells_count_out = nullptr;
    int64_t * stats_dev = nullptr;
    int32_t * err_code_dev = nullptr;
    int M = 0, pos0 = 0, n_heads = 0, idx_dim = 0, kpool = 0, top_k_cells = 0;
    int n_pool_stride = 0, pools_stride = 0, cells_stride = 0;
    int dense_mode = 0;
    float scale = 0.0f;
};

bool prepareQsaIdxSelect(void *, const BackendOpPrepareContext & ctx,
                         void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 2, 4, err) || !expectedOutputs(op, 5, err)) {
        return fail(err, "qsa.idx_select expects 2..4 inputs and 5 outputs");
    }
    int M = 0, pos0 = 0, n_heads = 0, idx_dim = 0, kpool = 0, top_k_cells = 0;
    int n_pool_stride = 0, pools_stride = 0, cells_stride = 0, dense = 0;
    float scale = 0.0f;
    if (!getInt(op, "M", &M, err) || !getInt(op, "pos0", &pos0, err) ||
        !getInt(op, "n_heads", &n_heads, err) ||
        !getInt(op, "idx_dim", &idx_dim, err) ||
        !getInt(op, "kpool", &kpool, err) ||
        !getInt(op, "top_k_cells", &top_k_cells, err) ||
        !getInt(op, "n_pool_stride", &n_pool_stride, err) ||
        !getInt(op, "pools_stride", &pools_stride, err) ||
        !getInt(op, "cells_stride", &cells_stride, err) ||
        !getOptInt(op, "dense", &dense, 0, err) ||
        !getF32(op, "scale", &scale, err)) {
        return false;
    }
    if (M <= 0 || pos0 < 0 || n_heads <= 0 || idx_dim <= 0 || kpool <= 0 ||
        top_k_cells <= 0 || n_pool_stride <= 0 || pools_stride <= 0 ||
        cells_stride <= 0 || scale <= 0.0f) {
        return fail(err, "qsa.idx_select invalid dims/attrs");
    }
    int max_n_cells = 0;
    if (!checkedPosEnd(pos0, M, &max_n_cells, err)) return false;
    const int max_n_pool = max_n_cells / kpool;
    if (n_pool_stride < max_n_pool) {
        return fail(err, "qsa.idx_select n_pool_stride below (pos0 + M) / kpool");
    }
    const int top_pools = top_k_cells / kpool;
    if (pools_stride < (top_pools > 1 ? top_pools : 1)) {
        return fail(err, "qsa.idx_select pools_stride below top_k_cells / kpool");
    }
    const bool all_dense = dense != 0 || max_n_cells <= top_k_cells;
    int64_t need_cells = max_n_cells;
    if (!all_dense) {
        need_cells = static_cast<int64_t>(top_k_cells) + static_cast<int64_t>(kpool) - 1;
    }
    if (need_cells > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        return fail(err, "qsa.idx_select need_cells exceeds int range");
    }
    if (cells_stride < need_cells) {
        return fail(err, "qsa.idx_select cells_stride below required cells");
    }

    uint64_t q_rows = 0, q_elems = 0, q_bytes = 0;
    uint64_t pool_elems = 0, pools_bytes = 0;
    uint64_t score_elems = 0, scores_bytes = 0;
    uint64_t sel_elems = 0, sel_bytes = 0, count_bytes = 0;
    uint64_t cell_elems = 0, cells_bytes = 0, stats_bytes = 0;
    if (!checkedMulU64(static_cast<uint64_t>(M), static_cast<uint64_t>(n_heads), &q_rows) ||
        !checkedMatrixBytes(q_rows, static_cast<uint64_t>(idx_dim), &q_elems, &q_bytes,
                            "qsa.idx_select q", err) ||
        !checkedMatrixBytes(static_cast<uint64_t>(n_pool_stride),
                            static_cast<uint64_t>(idx_dim), &pool_elems, &pools_bytes,
                            "qsa.idx_select pools", err) ||
        !checkedMatrixBytes(static_cast<uint64_t>(M),
                            static_cast<uint64_t>(n_pool_stride), &score_elems,
                            &scores_bytes, "qsa.idx_select scores", err) ||
        !checkedMulU64(static_cast<uint64_t>(M), static_cast<uint64_t>(pools_stride),
                       &sel_elems) ||
        !checkedI32Bytes(sel_elems, &sel_bytes, "qsa.idx_select sel_pools", err) ||
        !mulBytes(static_cast<uint64_t>(M), sizeof(int32_t), &count_bytes) ||
        !checkedMulU64(static_cast<uint64_t>(M), static_cast<uint64_t>(cells_stride),
                       &cell_elems) ||
        !checkedI32Bytes(cell_elems, &cells_bytes, "qsa.idx_select cells", err) ||
        !mulBytes(3ull, sizeof(int64_t), &stats_bytes)) {
        return false;
    }
    if (!refMinBytes(&ctx.inputs[0], q_bytes, "q", err) ||
        !refMinBytes(&ctx.inputs[1], pools_bytes, "pools", err) ||
        !refMinBytes(&ctx.outputs[0], scores_bytes, "scores_out", err) ||
        !refMinBytes(&ctx.outputs[1], sel_bytes, "sel_pools_out", err) ||
        !refMinBytes(&ctx.outputs[2], count_bytes, "pools_count_out", err) ||
        !refMinBytes(&ctx.outputs[3], cells_bytes, "cells_out", err) ||
        !refMinBytes(&ctx.outputs[4], count_bytes, "cells_count_out", err)) {
        return false;
    }
    int64_t * stats_dev = nullptr;
    int32_t * err_code_dev = nullptr;
    if (ctx.input_count >= 3) {
        if (!refMinBytes(&ctx.inputs[2], stats_bytes, "stats_dev", err)) return false;
        stats_dev = static_cast<int64_t *>(ctx.inputs[2].device_ptr);
    }
    if (ctx.input_count == 4) {
        if (!refMinBytes(&ctx.inputs[3], sizeof(int32_t), "err_code_dev", err)) {
            return false;
        }
        err_code_dev = static_cast<int32_t *>(ctx.inputs[3].device_ptr);
    }
    auto * b = new QsaIdxSelectBinding();
    b->q = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->pools = static_cast<const float *>(ctx.inputs[1].device_ptr);
    b->scores_out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->sel_pools_out = static_cast<int32_t *>(ctx.outputs[1].device_ptr);
    b->pools_count_out = static_cast<int32_t *>(ctx.outputs[2].device_ptr);
    b->cells_out = static_cast<int32_t *>(ctx.outputs[3].device_ptr);
    b->cells_count_out = static_cast<int32_t *>(ctx.outputs[4].device_ptr);
    b->stats_dev = stats_dev;
    b->err_code_dev = err_code_dev;
    b->M = M; b->pos0 = pos0; b->n_heads = n_heads; b->idx_dim = idx_dim;
    b->kpool = kpool; b->top_k_cells = top_k_cells;
    b->n_pool_stride = n_pool_stride; b->pools_stride = pools_stride;
    b->cells_stride = cells_stride; b->dense_mode = dense != 0 ? 1 : 0;
    b->scale = scale;
    *out_binding = b;
    return true;
}

bool launchQsaIdxSelect(void *, void * binding, const BackendOpLaunchContext & ctx,
                        std::string * err) {
    const auto * b = static_cast<const QsaIdxSelectBinding *>(binding);
    if (!b) return fail(err, "qsa.idx_select binding null");
    const int rc = si_hip_gfx906_qsa_idx_select(
        ctx.run->stream, b->q, b->pools, b->scores_out, b->sel_pools_out,
        b->pools_count_out, b->cells_out, b->cells_count_out, b->stats_dev, b->M,
        b->pos0, b->n_heads, b->idx_dim, b->kpool, b->top_k_cells, b->n_pool_stride,
        b->pools_stride, b->cells_stride, b->dense_mode, b->scale, b->err_code_dev);
    return rc == 0 ? true
                   : fail(err, "qsa.idx_select launch failed: " + std::to_string(rc));
}

void destroyQsaIdxSelect(void *, void * binding) {
    delete static_cast<QsaIdxSelectBinding *>(binding);
}

// ---- op: qsa.idx_stats_zero ------------------------------------------------

struct QsaIdxStatsZeroBinding {
    int64_t * stats_dev = nullptr;
};

bool prepareQsaIdxStatsZero(void *, const BackendOpPrepareContext & ctx,
                            void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 1, 1, err) || !expectedOutputs(op, 0, err)) return false;
    uint64_t stats_bytes = 0;
    if (!mulBytes(3ull, sizeof(int64_t), &stats_bytes)) {
        return fail(err, "qsa.idx_stats_zero byte count overflow");
    }
    if (!refMinBytes(&ctx.inputs[0], stats_bytes, "stats_dev", err)) return false;
    auto * b = new QsaIdxStatsZeroBinding();
    b->stats_dev = static_cast<int64_t *>(ctx.inputs[0].device_ptr);
    *out_binding = b;
    return true;
}

bool launchQsaIdxStatsZero(void *, void * binding, const BackendOpLaunchContext & ctx,
                           std::string * err) {
    const auto * b = static_cast<const QsaIdxStatsZeroBinding *>(binding);
    if (!b) return fail(err, "qsa.idx_stats_zero binding null");
    const int rc = si_hip_gfx906_qsa_idx_stats_zero(ctx.run->stream, b->stats_dev);
    return rc == 0 ? true
                   : fail(err, "qsa.idx_stats_zero launch failed: " + std::to_string(rc));
}

void destroyQsaIdxStatsZero(void *, void * binding) {
    delete static_cast<QsaIdxStatsZeroBinding *>(binding);
}

// ---- op: qsa.idx_dense_cells -----------------------------------------------

struct QsaIdxDenseCellsBinding {
    int32_t * cells_out = nullptr, * cells_count_out = nullptr;
    int64_t * stats_dev = nullptr;
    int M = 0, pos0 = 0, cells_stride = 0, cap_cells = 0;
};

bool prepareQsaIdxDenseCells(void *, const BackendOpPrepareContext & ctx,
                             void ** out_binding, std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (!expectedInputs(op, 0, 1, err) || !expectedOutputs(op, 2, err)) return false;
    int M = 0, pos0 = 0, cells_stride = 0, cap_cells = 0;
    if (!getInt(op, "M", &M, err) || !getInt(op, "pos0", &pos0, err) ||
        !getInt(op, "cells_stride", &cells_stride, err) ||
        !getInt(op, "cap_cells", &cap_cells, err)) {
        return false;
    }
    if (M <= 0 || pos0 < 0 || cells_stride <= 0 || cap_cells <= 0) {
        return fail(err, "qsa.idx_dense_cells invalid dims");
    }
    int max_n_cells = 0;
    if (!checkedPosEnd(pos0, M, &max_n_cells, err)) return false;
    if (cells_stride < max_n_cells) {
        return fail(err, "qsa.idx_dense_cells cells_stride below pos0 + M");
    }
    if (cap_cells < max_n_cells) {
        return fail(err, "qsa.idx_dense_cells cap_cells below pos0 + M");
    }
    uint64_t cells_elems = 0, cells_bytes = 0, count_bytes = 0, stats_bytes = 0;
    if (!checkedMulU64(static_cast<uint64_t>(M), static_cast<uint64_t>(cells_stride),
                       &cells_elems) ||
        !checkedI32Bytes(cells_elems, &cells_bytes, "qsa.idx_dense_cells cells", err) ||
        !mulBytes(static_cast<uint64_t>(M), sizeof(int32_t), &count_bytes) ||
        !mulBytes(3ull, sizeof(int64_t), &stats_bytes)) {
        return false;
    }
    if (!refMinBytes(&ctx.outputs[0], cells_bytes, "cells_out", err) ||
        !refMinBytes(&ctx.outputs[1], count_bytes, "cells_count_out", err)) {
        return false;
    }
    int64_t * stats_dev = nullptr;
    if (ctx.input_count == 1) {
        if (!refMinBytes(&ctx.inputs[0], stats_bytes, "stats_dev", err)) return false;
        stats_dev = static_cast<int64_t *>(ctx.inputs[0].device_ptr);
    }
    auto * b = new QsaIdxDenseCellsBinding();
    b->cells_out = static_cast<int32_t *>(ctx.outputs[0].device_ptr);
    b->cells_count_out = static_cast<int32_t *>(ctx.outputs[1].device_ptr);
    b->stats_dev = stats_dev;
    b->M = M; b->pos0 = pos0; b->cells_stride = cells_stride; b->cap_cells = cap_cells;
    *out_binding = b;
    return true;
}

bool launchQsaIdxDenseCells(void *, void * binding, const BackendOpLaunchContext & ctx,
                            std::string * err) {
    const auto * b = static_cast<const QsaIdxDenseCellsBinding *>(binding);
    if (!b) return fail(err, "qsa.idx_dense_cells binding null");
    const int rc = si_hip_gfx906_qsa_idx_dense_cells(
        ctx.run->stream, b->cells_out, b->cells_count_out, b->stats_dev, b->M,
        b->pos0, b->cells_stride, b->cap_cells);
    return rc == 0 ? true
                   : fail(err, "qsa.idx_dense_cells launch failed: " + std::to_string(rc));
}

void destroyQsaIdxDenseCells(void *, void * binding) {
    delete static_cast<QsaIdxDenseCellsBinding *>(binding);
}

} // namespace

bool registerQsaIndexerOps(BackendOpRegistry & reg, std::string * err) {
    if (!reg.registerOp("qsa.idx_append_pool", nullptr, &prepareQsaIdxAppendPool,
                        &launchQsaIdxAppendPool, &destroyQsaIdxAppendPool, err)) {
        return false;
    }
    if (!reg.registerOp("qsa.idx_prepare_q", nullptr, &prepareQsaIdxPrepareQ,
                        &launchQsaIdxPrepareQ, &destroyQsaIdxPrepareQ, err)) {
        return false;
    }
    if (!reg.registerOp("qsa.idx_select", nullptr, &prepareQsaIdxSelect,
                        &launchQsaIdxSelect, &destroyQsaIdxSelect, err)) {
        return false;
    }
    if (!reg.registerOp("qsa.idx_stats_zero", nullptr, &prepareQsaIdxStatsZero,
                        &launchQsaIdxStatsZero, &destroyQsaIdxStatsZero, err)) {
        return false;
    }
    if (!reg.registerOp("qsa.idx_dense_cells", nullptr, &prepareQsaIdxDenseCells,
                        &launchQsaIdxDenseCells, &destroyQsaIdxDenseCells, err)) {
        return false;
    }
    return true;
}

} // namespace detail
} // namespace mi50
} // namespace si
