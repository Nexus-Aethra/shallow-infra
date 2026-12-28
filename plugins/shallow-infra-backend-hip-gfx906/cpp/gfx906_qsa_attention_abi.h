// Shallow Infra gfx906 QSA paged attention — C ABI (W2).
//
// All entry points:
//   * first argument `stream` is the opaque hipStream_t from
//     si::gpu_compute_stream(h) (nullptr = legacy default stream);
//   * every other pointer is a DEVICE pointer;
//   * asynchronous on `stream`, no synchronization, no implicit H2D/D2H;
//   * every dimension / stride / flag is runtime — no Qwen4 constants.
//
// Paged KV geometry (f32 only in W2; kv_dtype==0):
//   * logical page size `page_tokens` (runtime, e.g. 8 or 16);
//   * K/V pools are token-major per PHYSICAL page:
//       K[p][slot][kv_dim],  kv_dim = n_kv_heads * head_dim
//     i.e. element (phys, slot, d) lives at
//       (phys * page_stride_elems + slot * kv_dim + d).
//     page_stride_elems=0 selects the split-pool stride page_tokens*kv_dim.
//     W4 PageManager uses an interleaved page with K region followed by V
//     region: pass page_stride_elems=page_tokens*2*kv_dim, k_pool=page base,
//     and v_pool=page base + page_tokens*kv_dim.
//   * block_table[n_logical_pages] int32 maps logical page t/page_tokens to a
//     physical page index in [0, n_phys_pages); -1 = unassigned (must not be
//     referenced by a visible cell);
//   * cell t -> logical page t/page_tokens, slot t%page_tokens.
//
// The same attention entry covers decode (M=1), chunk prefill (M>1 contiguous
// positions pos0..pos0+M-1) and MTP verify (same semantics as chunk prefill;
// COW/rollback is W4/W5 and intentionally absent).
#ifndef SHALLOW_INFRA_GFX906_QSA_ATTENTION_ABI_H
#define SHALLOW_INFRA_GFX906_QSA_ATTENTION_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SI_QSA_ATTN_OK 0
#define SI_QSA_ATTN_ERR_ARG (-1001)
#define SI_QSA_ATTN_ERR_DIM (-1002)
#define SI_QSA_ATTN_ERR_CAP (-1003)
#define SI_QSA_ATTN_ERR_TABLE (-1004)
#define SI_QSA_ATTN_ERR_LAUNCH (-1005)

// ---------------------------------------------------------------------------
// 1) Q/K RMSNorm + partial RoPE preprocessing (in-place allowed).
//
// q layout [M][n_heads * q_head_stride], q_head_stride =
//   has_gate ? 2*head_dim : head_dim; each head's first head_dim elements are
//   normalized+rotated, the gate half (if present) is left untouched.
// k layout [M][n_kv_heads * head_dim], each kv head normalized+rotated.
// Position for token m is pos0 + m.  q_norm_w / k_norm_w may be NULL.
int si_hip_gfx906_qsa_attn_qk_preprocess(
    void * stream,
    float * q,
    float * k,
    const float * q_norm_w,
    const float * k_norm_w,
    int M,
    int pos0,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int has_gate,
    int rope_dim,
    float rope_base,
    float eps);

// ---------------------------------------------------------------------------
// 2) Append M contiguous (already normed + RoPEd) K/V rows at global positions
//    pos0..pos0+M-1 into the paged pools through block_table.
//
// k_new / v_new are [M][kv_dim] row-major.  Every logical page touched by the
// range must have a valid physical mapping.  On a bad table entry the device
// err_code (if non-NULL) is set to SI_QSA_ATTN_ERR_TABLE and the launch returns
// OK (the error is asynchronous and visible after the caller's stream sync).
int si_hip_gfx906_qsa_attn_kv_append(
    void * stream,
    const float * k_new,
    const float * v_new,
    float * k_pool,
    float * v_pool,
    const int32_t * block_table,
    int M,
    int pos0,
    int page_tokens,
    int kv_dim,
    int n_phys_pages,
    int n_logical_pages,
    int page_stride_elems,
    int32_t * err_code_dev);

// ---------------------------------------------------------------------------
// 3) Unified paged GQA attention (decode / prefill / verify).
//
// q       [M][n_heads * q_head_stride] preprocessed queries.
// K/V     paged f32 pools (see geometry above).
// cells   [M][cells_stride] int32 ascending sorted cell lists (sparse mode);
//         ignored when dense != 0.  For chunk prefill the caller may pass the
//         union of the chunk's candidate cells; the kernel applies causal
//         masking per query i: only cell t <= pos0 + i is visible.
// counts  [M] int32 number of entries in each cell list (sparse mode).
// out     [M][n_heads * head_dim] f32.
// dense   != 0: implicit cells 0..(pos0+m) (full history, causal).
// has_gate!= 0: q packs [head_dim q | head_dim gate] per head; output is
//         multiplied elementwise by sigmoid(gate).  When 0 the gate half is
//         not read.
// scale   attention scale, typically 1/sqrt(head_dim) (runtime).
//
// Online softmax runs in f32 with -inf skipping; GQA group = n_heads/n_kv_heads.
// One kernel launch covers all M queries x n_heads heads (one block per
// (query, head)); no per-head launches and no host sync.
int si_hip_gfx906_qsa_attn_f32(
    void * stream,
    const float * q,
    const float * k_pool,
    const float * v_pool,
    const int32_t * block_table,
    const int32_t * cells,
    const int32_t * cells_count,
    float * out,
    int32_t * err_code_dev,
    int M,
    int pos0,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int n_phys_pages,
    int n_logical_pages,
    int page_stride_elems,
    int cells_stride,
    int dense,
    int has_gate,
    float scale);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SHALLOW_INFRA_GFX906_QSA_ATTENTION_ABI_H
