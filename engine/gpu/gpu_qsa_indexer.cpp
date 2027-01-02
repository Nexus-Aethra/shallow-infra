// Shallow Infra W2 — GPU QSA indexer wrappers (see gpu_qsa_indexer.hpp).
#include "gpu/gpu_qsa_indexer.hpp"

#include <algorithm>

extern "C" int si_hip_gfx906_qsa_idx_broadcast_cells(
    void * stream, int32_t * cells, int32_t * cells_count,
    int cells_stride, int M);

namespace si {

namespace {

inline void * stream_of(GpuHandle * h) { return gpu_compute_stream(h); }

}  // namespace

int gpu_qsa_idx_append_pool(GpuHandle * h, const QsaIdxAppendArgs & a) {
    if (!h) return QSA_ERR_ARG;
    if (a.M <= 0 || a.pos0 < 0 || a.idx_dim <= 0 || a.kpool <= 0) return QSA_ERR_ARG;
    const int rc_rope = qsa_validate_rope(a.rope_dim, a.idx_dim);
    if (rc_rope != QSA_OK) return rc_rope;
    if (a.raw_rows > 0)
        return si_hip_gfx906_qsa_idx_append_pool_ring(
            stream_of(h), a.raw_new, a.raw_cache, a.pools, a.M, a.pos0,
            a.cap_cells, a.cap_pools, a.idx_dim, a.kpool, a.norm_w,
            a.rope_dim, a.rope_base, a.eps, a.raw_rows);
    return si_hip_gfx906_qsa_idx_append_pool(
        stream_of(h), a.raw_new, a.raw_cache, a.pools, a.M, a.pos0,
        a.cap_cells, a.cap_pools, a.idx_dim, a.kpool, a.norm_w,
        a.rope_dim, a.rope_base, a.eps);
}

int gpu_qsa_idx_prepare_q(GpuHandle * h, const QsaIdxPrepareQArgs & a) {
    if (!h) return QSA_ERR_ARG;
    if (a.M <= 0 || a.pos0 < 0 || a.n_heads <= 0 || a.idx_dim <= 0) return QSA_ERR_ARG;
    const int rc_rope = qsa_validate_rope(a.rope_dim, a.idx_dim);
    if (rc_rope != QSA_OK) return rc_rope;
    return si_hip_gfx906_qsa_idx_prepare_q(
        stream_of(h), a.q_in, a.q_out, a.M, a.pos0, a.n_heads, a.idx_dim,
        a.norm_w, a.rope_dim, a.rope_base, a.eps);
}

int gpu_qsa_idx_select(GpuHandle * h, const QsaIdxSelectArgs & a) {
    if (!h) return QSA_ERR_ARG;
    if (a.M <= 0 || a.pos0 < 0 || a.n_heads <= 0 || a.idx_dim <= 0 ||
        a.kpool <= 0 || a.top_k_cells <= 0) {
        return QSA_ERR_ARG;
    }
    const float scale = a.scale > 0.0f ? a.scale : a.n_heads > 0
                                              ? 1.0f / std::sqrt(static_cast<float>(a.idx_dim))
                                              : 0.0f;
    if (scale <= 0.0f) return QSA_ERR_ARG;
    return si_hip_gfx906_qsa_idx_select(
        stream_of(h), a.q, a.pools, a.scores, a.sel_pools, a.pools_count,
        a.cells, a.cells_count, a.stats, a.M, a.pos0, a.n_heads, a.idx_dim,
        a.kpool, a.top_k_cells, a.n_pool_stride, a.pools_stride,
        a.cells_stride, a.dense ? 1 : 0, scale, a.err_dev);
}

int gpu_qsa_idx_dense_cells(GpuHandle * h, int32_t * cells, int32_t * cells_count,
                            int64_t * stats, int M, int pos0,
                            int cells_stride, int cap_cells) {
    if (!h) return QSA_ERR_ARG;
    return si_hip_gfx906_qsa_idx_dense_cells(
        stream_of(h), cells, cells_count, stats, M, pos0, cells_stride, cap_cells);
}

int gpu_qsa_idx_broadcast_cells(GpuHandle * h, int32_t * cells,
                                int32_t * cells_count, int cells_stride, int M) {
    if (!h || !cells || !cells_count || cells_stride <= 0 || M < 2)
        return QSA_ERR_ARG;
    return si_hip_gfx906_qsa_idx_broadcast_cells(
        stream_of(h), cells, cells_count, cells_stride, M);
}

int gpu_qsa_idx_stats_zero(GpuHandle * h, int64_t * stats) {
    if (!h) return QSA_ERR_ARG;
    return si_hip_gfx906_qsa_idx_stats_zero(stream_of(h), stats);
}

int gpu_qsa_indexer_forward_projected(GpuHandle * h, const QsaIndexerForwardArgs & a) {
    if (!h) return QSA_ERR_ARG;
    const QsaIndexerDims & d = a.dims;
    if (a.M <= 0 || a.pos0 < 0 || d.n_heads <= 0 || d.head_dim <= 0 || d.kpool <= 0) {
        return QSA_ERR_ARG;
    }
    if (a.pos_dev || a.parent_dev || a.tree_mask) return QSA_ERR_ARG;

    // 1) append raw k + pool completed blocks (cache maintenance always runs).
    QsaIdxAppendArgs ap;
    ap.raw_new = a.k_proj;
    ap.raw_cache = a.raw_cache;
    ap.raw_rows = a.raw_rows;
    ap.pools = a.pools;
    ap.M = a.M;
    ap.pos0 = a.pos0;
    ap.cap_cells = a.cap_cells;
    ap.cap_pools = a.cap_pools;
    ap.idx_dim = d.head_dim;
    ap.kpool = d.kpool;
    ap.norm_w = a.idx_k_norm_w;
    ap.rope_dim = d.rope_dim;
    ap.rope_base = d.rope_base;
    ap.eps = d.rms_eps;
    int rc = gpu_qsa_idx_append_pool(h, ap);
    if (rc != QSA_OK) return rc;

    const int max_n_cells = a.pos0 + a.M;
    const bool dense_fast = !a.indexer_enabled || (max_n_cells <= d.top_k_cells);
    if (dense_fast) {
        return gpu_qsa_idx_dense_cells(h, a.cells, a.cells_count, a.stats,
                                       a.M, a.pos0, a.cells_stride, a.cap_cells);
    }

    // 2) prepare q.
    QsaIdxPrepareQArgs pq;
    pq.q_in = a.q_proj;
    pq.q_out = a.q_prepared ? a.q_prepared : a.q_proj;  // in-place when null
    pq.M = a.M;
    pq.pos0 = a.pos0;
    pq.n_heads = d.n_heads;
    pq.idx_dim = d.head_dim;
    pq.norm_w = a.idx_q_norm_w;
    pq.rope_dim = d.rope_dim;
    pq.rope_base = d.rope_base;
    pq.eps = d.rms_eps;
    rc = gpu_qsa_idx_prepare_q(h, pq);
    if (rc != QSA_OK) return rc;

    // 3) score + select + expand.
    QsaIdxSelectArgs sel;
    sel.q = pq.q_out;
    sel.pools = a.pools;
    sel.scores = a.scores;
    sel.sel_pools = a.sel_pools;
    sel.pools_count = a.pools_count;
    sel.cells = a.cells;
    sel.cells_count = a.cells_count;
    sel.stats = a.stats;
    sel.err_dev = a.err_dev;
    sel.M = a.M;
    sel.pos0 = a.pos0;
    sel.n_heads = d.n_heads;
    sel.idx_dim = d.head_dim;
    sel.kpool = d.kpool;
    sel.top_k_cells = d.top_k_cells;
    sel.n_pool_stride = a.n_pool_stride;
    sel.pools_stride = a.pools_stride;
    sel.cells_stride = a.cells_stride;
    sel.dense = false;
    sel.scale = d.score_scale();
    return gpu_qsa_idx_select(h, sel);
}

int gpu_qsa_indexer_forward_weights(GpuHandle * h, const QsaIndexerWeightArgs & a) {
    if (!h) return QSA_ERR_ARG;
    if (!a.idx_k_w || !a.idx_q_w || !a.x || !a.k_proj || !a.q_proj || a.hidden <= 0) {
        return QSA_ERR_ARG;
    }
    const QsaIndexerDims & d = a.forward.dims;
    if (d.head_dim <= 0 || d.n_heads <= 0) return QSA_ERR_ARG;

    // idx_k: [M][hidden] x W_k[idx_dim][hidden]^T -> [M][idx_dim]
    if (!gpu_matmul(h, a.idx_k_w, a.idx_k_w_type, d.head_dim, a.hidden,
                    a.forward.M, a.x, a.k_proj)) {
        return QSA_ERR_LAUNCH;
    }
    // idx_q: rows = n_heads * idx_dim
    const int q_rows = d.n_heads * d.head_dim;
    if (!gpu_matmul(h, a.idx_q_w, a.idx_q_w_type, q_rows, a.hidden,
                    a.forward.M, a.x, a.q_proj)) {
        return QSA_ERR_LAUNCH;
    }

    QsaIndexerForwardArgs f = a.forward;
    f.k_proj = a.k_proj;
    f.q_proj = a.q_proj;
    if (!f.q_prepared) f.q_prepared = a.q_proj;
    return gpu_qsa_indexer_forward_projected(h, f);
}

}  // namespace si
