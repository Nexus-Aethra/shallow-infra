// Shallow Infra W2 — GPU paged attention wrappers (see gpu_qsa_attention.hpp).
#include "gpu/gpu_qsa_attention.hpp"
#include "core/gfx906_mtp_fast_abi.h"
#include <cstdlib>

extern "C" {
int si_hip_gfx906_qsa_attn_kv_append_fp16(
    void * stream, const float * k_new, const float * v_new, void * k_pool,
    void * v_pool, const int32_t * block_table, int M, int pos0,
    int page_tokens, int kv_dim, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int32_t * err_code_dev);
int si_hip_gfx906_qsa_attn_fast_fp16(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code_dev,
    int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate, float scale,
    void * part_scratch, size_t part_scratch_bytes);
int si_hip_gfx906_qsa_attn_fast_f32(
    void * stream, const float * q, const float * k_pool, const float * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code_dev,
    int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate, float scale,
    void * part_scratch, size_t part_scratch_bytes);
int si_hip_gfx906_qsa_attn_fp16(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code_dev,
    int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate, float scale);
}

namespace {
inline bool qsaFastEnvOn() {
    static const bool v = []() {
        const char * e = std::getenv("SI_QSA_FAST");
        return e && e[0] == '1';
    }();
    return v;
}
}  // namespace

namespace si {

namespace {
inline void * stream_of(GpuHandle * h) { return gpu_compute_stream(h); }
}  // namespace

int gpu_qsa_qk_preprocess(GpuHandle * h, const QsaQkPreprocessArgs & a) {
    if (!h || !a.q || !a.k) return QSA_ERR_ARG;
    if (a.M <= 0 || a.pos0 < 0 || a.head_dim <= 0 || a.eps <= 0.0f || a.rope_base <= 0.0f) {
        return QSA_ERR_ARG;
    }
    if (a.pos_dev || a.parent_dev || a.tree_mask) return QSA_ERR_ARG;
    const int rc_gqa = qsa_validate_gqa(a.n_heads, a.n_kv_heads);
    if (rc_gqa != QSA_OK) return rc_gqa;
    const int rc_rope = qsa_validate_rope(a.rope_dim, a.head_dim);
    if (rc_rope != QSA_OK) return rc_rope;
    return si_hip_gfx906_qsa_attn_qk_preprocess(
        stream_of(h), a.q, a.k, a.q_norm_w, a.k_norm_w, a.M, a.pos0,
        a.n_heads, a.n_kv_heads, a.head_dim, a.has_gate ? 1 : 0,
        a.rope_dim, a.rope_base, a.eps);
}

int gpu_qsa_k_preprocess_f32(GpuHandle * h, float * k, const float * k_norm_w,
                             int M, int pos0, int n_kv_heads, int head_dim,
                             int rope_dim, float rope_base, float eps) {
    if (!h || !k) return QSA_ERR_ARG;
    return si_hip_gfx906_qsa_k_preprocess_f32(
        stream_of(h), k, k_norm_w, M, pos0, n_kv_heads, head_dim, rope_dim,
        rope_base, eps);
}

int gpu_qsa_kv_append(GpuHandle * h, const QsaKvAppendArgs & a) {
    if (!h || !a.k_new || !a.v_new || !a.k_pool || !a.v_pool || !a.block_table) {
        return QSA_ERR_ARG;
    }
    if (a.M <= 0 || a.pos0 < 0 || a.page_tokens <= 0 || a.kv_dim <= 0 ||
        a.n_phys_pages <= 0 || a.n_logical_pages <= 0) {
        return QSA_ERR_ARG;
    }
    if (a.pos_dev || a.parent_dev) return QSA_ERR_ARG;
    if (a.kv_elem_bytes == 2) {
        return si_hip_gfx906_qsa_attn_kv_append_fp16(
            stream_of(h), a.k_new, a.v_new, a.k_pool, a.v_pool, a.block_table,
            a.M, a.pos0, a.page_tokens, a.kv_dim, a.n_phys_pages,
            a.n_logical_pages, a.page_stride_elems, a.err_dev);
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
    if (a.pos_dev || a.parent_dev || a.tree_mask) return QSA_ERR_ARG;
    const int rc_gqa = qsa_validate_gqa(a.n_heads, a.n_kv_heads);
    if (rc_gqa != QSA_OK) return rc_gqa;
    if (!a.dense && (!a.cells || !a.cells_count || a.cells_stride <= 0)) {
        return QSA_ERR_ARG;
    }
    const float scale = a.scale > 0.0f
                            ? a.scale
                            : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    static const bool fast_off = []() {
        const char * e = std::getenv("SI_QSA_FAST");
        return e && e[0] == '0';
    }();
    const int kv_dim = a.n_kv_heads * a.head_dim;
    const int pstride = a.page_stride_elems > 0 ? a.page_stride_elems : a.page_tokens * kv_dim;
    const bool shape_ok = (a.head_dim == 64 || a.head_dim == 128 || a.head_dim == 256) &&
                          (kv_dim % 4 == 0) && (pstride % 4 == 0);
    if (a.kv_elem_bytes == 2) {
        if (!fast_off && shape_ok) {
            return si_hip_gfx906_qsa_attn_fast_fp16(
                stream_of(h), a.q, a.k_pool, a.v_pool, a.block_table, a.cells,
                a.cells_count, a.out, a.err_dev, a.M, a.pos0, a.n_heads, a.n_kv_heads,
                a.head_dim, a.page_tokens, a.n_phys_pages, a.n_logical_pages,
                a.page_stride_elems, a.cells_stride, a.dense ? 1 : 0,
                a.has_gate ? 1 : 0, scale, a.part_scratch, a.part_scratch_bytes);
        }
        return si_hip_gfx906_qsa_attn_fp16(
            stream_of(h), a.q, a.k_pool, a.v_pool, a.block_table, a.cells,
            a.cells_count, a.out, a.err_dev, a.M, a.pos0, a.n_heads, a.n_kv_heads,
            a.head_dim, a.page_tokens, a.n_phys_pages, a.n_logical_pages,
            a.page_stride_elems, a.cells_stride, a.dense ? 1 : 0,
            a.has_gate ? 1 : 0, scale);
    }
    if (!fast_off && (qsaFastEnvOn() || a.prefer_fast_f32) && shape_ok) {
        return si_hip_gfx906_qsa_attn_fast_f32(
            stream_of(h), a.q, a.k_pool, a.v_pool, a.block_table, a.cells,
            a.cells_count, a.out, a.err_dev, a.M, a.pos0, a.n_heads, a.n_kv_heads,
            a.head_dim, a.page_tokens, a.n_phys_pages, a.n_logical_pages,
            a.page_stride_elems, a.cells_stride, a.dense ? 1 : 0,
            a.has_gate ? 1 : 0, scale, a.part_scratch, a.part_scratch_bytes);
    }
    return si_hip_gfx906_qsa_attn_f32(
        stream_of(h), a.q, a.k_pool, a.v_pool, a.block_table, a.cells,
        a.cells_count, a.out, a.err_dev, a.M, a.pos0, a.n_heads, a.n_kv_heads,
        a.head_dim, a.page_tokens, a.n_phys_pages, a.n_logical_pages,
        a.page_stride_elems, a.cells_stride, a.dense ? 1 : 0,
        a.has_gate ? 1 : 0, scale);
}

}  // namespace si
