// gfx906 QSA prefill attention: q2 paired-cell kernel with FP16 dot2 QK and
// branch-skipped accumulator rescale when the online max does not grow.
#pragma once

// is_half != 0 selects __half KV pools, 0 selects float pools.
// use_dot2 != 0 (half pools only) rounds Q to half2 and uses v_dot2_f32_f16.
int si_gfx906_qsa_attn_q3_launch(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int page_shift, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate,
    float scale, int is_half, int use_dot2);
