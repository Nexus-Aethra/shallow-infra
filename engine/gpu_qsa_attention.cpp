// Shallow Infra W2 — GPU paged attention wrappers (see gpu_qsa_attention.hpp).
#include "gpu_qsa_attention.hpp"

namespace si {

namespace {
inline void * stream_of(GpuHandle * h) { return gpu_compute_stream(h); }
}  // namespace

int gpu_qsa_qk_preprocess(GpuHandle * h, const QsaQkPreprocessArgs & a) {
    if (!h || !a.q || !a.k) return QSA_ERR_ARG;
    if (a.M <= 0 || a.pos0 < 0 || a.head_dim <= 0 || a.eps <= 0.0f || a.rope_base <= 0.0f) {
        return QSA_ERR_ARG;
    }
    const int rc_gqa = qsa_validate_gqa(a.n_heads, a.n_kv_heads);
    if (rc_gqa != QSA_OK) return rc_gqa;
    const int rc_rope = qsa_validate_rope(a.rope_dim, a.head_dim);
    if (rc_rope != QSA_OK) return rc_rope;
    return si_hip_gfx906_qsa_attn_qk_preprocess(
        stream_of(h), a.q, a.k, a.q_norm_w, a.k_norm_w, a.M, a.pos0,
        a.n_heads, a.n_kv_heads, a.head_dim, a.has_gate ? 1 : 0,
        a.rope_dim, a.rope_base, a.eps);
}

int gpu_qsa_kv_append(GpuHandle * h, const QsaKvAppendArgs & a) {
    if (!h || !a.k_new || !a.v_new || !a.k_pool || !a.v_pool || !a.block_table) {
        return QSA_ERR_ARG;
    }
    if (a.M <= 0 || a.pos0 < 0 || a.page_tokens <= 0 || a.kv_dim <= 0 ||
        a.n_phys_pages <= 0 || a.n_logical_pages <= 0) {
        return QSA_ERR_ARG;
    }
    return si_hip_gfx906_qsa_attn_kv_append(
        stream_of(h), a.k_new, a.v_new, a.k_pool, a.v_pool, a.block_table,
        a.M, a.pos0, a.page_tokens, a.kv_dim, a.n_phys_pages,
        a.n_logical_pages, a.page_stride_elems, a.err_dev);
}

int gpu_qsa_attention(GpuHandle * h, const QsaAttentionArgs & a) {
    if (!h || !a.q || !a.k_pool || !a.v_pool || !a.block_table || !a.out) {
        return QSA_ERR_ARG;
    }
    if (a.M <= 0 || a.pos0 < 0 || a.head_dim <= 0 || a.page_tokens <= 0 ||
        a.n_phys_pages <= 0 || a.n_logical_pages <= 0) {
        return QSA_ERR_ARG;
    }
    const int rc_gqa = qsa_validate_gqa(a.n_heads, a.n_kv_heads);
    if (rc_gqa != QSA_OK) return rc_gqa;
    if (!a.dense && (!a.cells || !a.cells_count || a.cells_stride <= 0)) {
        return QSA_ERR_ARG;
    }
    const float scale = a.scale > 0.0f
                            ? a.scale
                            : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    return si_hip_gfx906_qsa_attn_f32(
        stream_of(h), a.q, a.k_pool, a.v_pool, a.block_table, a.cells,
        a.cells_count, a.out, a.err_dev, a.M, a.pos0, a.n_heads, a.n_kv_heads,
        a.head_dim, a.page_tokens, a.n_phys_pages, a.n_logical_pages,
        a.page_stride_elems, a.cells_stride, a.dense ? 1 : 0,
        a.has_gate ? 1 : 0, scale);
}

}  // namespace si
