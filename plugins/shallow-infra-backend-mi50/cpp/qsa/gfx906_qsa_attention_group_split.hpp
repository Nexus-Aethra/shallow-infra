// Shallow Infra gfx906 — cell-split QSA prefill/group attention for small M.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Grid = (M * n_heads / H) * num_splits.  Writes unnormalized split partials
// (part_out/part_ml, layout [num_splits][M*n_heads][...]) when num_splits > 1;
// caller merges them with qsa_reduce_splits_kernel.  Returns an SI_QSA_ATTN_*
// code.
int si_hip_gfx906_qsa_attn_prefill_group_split(
    void * stream, int kv_is_fp16, int dpl, int H,
    const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code,
    float * part_out, float * part_ml,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale, int num_splits);

#ifdef __cplusplus
}
#endif
