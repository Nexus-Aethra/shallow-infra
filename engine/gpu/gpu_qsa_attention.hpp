// Shallow Infra W2 — GPU paged GQA attention wrapper (device pointers only).
//
// Thin asynchronous adapter over gfx906_qsa_attention_abi.h.  No host sync and
// no implicit copies; all launches go on gpu_compute_stream(h).
//
// Paged KV geometry (f32, kv_dtype == 0):
//   K/V pools: [n_phys_pages][page_tokens][n_kv_heads*head_dim] token-major;
//   block_table[n_logical_pages] int32: logical page t/page_tokens -> physical
//   page index; cell t maps to (phys=block_table[t/page_tokens],
//   slot=t%page_tokens).  W4 PageManager owns allocation and the table; W2
//   only reads it and appends rows through it.
//
// Call order per token/chunk:
//   1. gpu_qsa_qk_preprocess()  norm+RoPE the projected q and k (in place);
//   2. gpu_qsa_kv_append()      write k/v into the paged pools;
//   3. gpu_qsa_attention()      decode (M=1) / prefill / verify (M>1), with
//                              cells from gpu_qsa_idx_select() or dense=true.
#pragma once

#include <cstdint>

#include "gpu/gpu_qsa_common.hpp"

namespace si {

// ---------------------------------------------------------------------------
// 1) Q/K RMSNorm + partial RoPE preprocessing.
// ---------------------------------------------------------------------------
struct QsaQkPreprocessArgs {
    float * q = nullptr;   // [M][n_heads*q_head_stride] (q|gate per head)
    float * k = nullptr;   // [M][n_kv_heads*head_dim]
    const float * q_norm_w = nullptr;  // [head_dim], may be null
    const float * k_norm_w = nullptr;  // [head_dim], may be null
    int M = 0;
    int pos0 = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    bool has_gate = false;
    int rope_dim = 0;
    float rope_base = 0.0f;
    float eps = 1e-6f;
    // Reserved row-batch/tree metadata (tree MTP).  When non-null the kernel
    // must use per-row positions/parents/visibility mask instead of the
    // implicit chain pos0 + row; wrappers reject these until wired to a
    // tree-aware backend kernel so a caller cannot get silent chain results.
    const int32_t * pos_dev = nullptr;    // [M] absolute positions
    const int32_t * parent_dev = nullptr; // [M] parent row (-1 root)
    const uint32_t * tree_mask = nullptr; // optional [M][tree_mask_stride]
    int tree_mask_stride = 0;
    int grid_rows = 0;
    int grid_cols = 0;
};
int gpu_qsa_qk_preprocess(GpuHandle * h, const QsaQkPreprocessArgs & a);
// K-only RMSNorm + partial RoPE (same numerics as the k branch of
// qk_preprocess).  Used by MTP seed/restore where q is never consumed.
int gpu_qsa_k_preprocess_f32(GpuHandle * h, float * k, const float * k_norm_w,
                             int M, int pos0, int n_kv_heads, int head_dim,
                             int rope_dim, float rope_base, float eps);

// ---------------------------------------------------------------------------
// 2) Append contiguous K/V rows into the paged pools via block_table.
// ---------------------------------------------------------------------------
struct QsaKvAppendArgs {
    const float * k_new = nullptr;  // [M][kv_dim]
    const float * v_new = nullptr;  // [M][kv_dim]
    float * k_pool = nullptr;
    float * v_pool = nullptr;
    const int32_t * block_table = nullptr;  // [n_logical_pages]
    int M = 0;
    int pos0 = 0;
    int page_tokens = 0;
    int kv_dim = 0;
    int n_phys_pages = 0;
    int n_logical_pages = 0;
    // 0 means split K/V pools with stride page_tokens*kv_dim.  W4 interleaved
    // pages pass page_tokens*2*kv_dim with v_pool offset to the V half.
    int page_stride_elems = 0;
    int32_t * err_dev = nullptr;  // optional device int32
    int kv_elem_bytes = 4;         // 4 = f32 KV pool, 2 = f16 KV pool
    // Reserved tree/row-batch metadata (see QsaQkPreprocessArgs).
    const int32_t * pos_dev = nullptr;
    const int32_t * parent_dev = nullptr;
    int grid_rows = 0;
    int grid_cols = 0;
};
int gpu_qsa_kv_append(GpuHandle * h, const QsaKvAppendArgs & a);

// ---------------------------------------------------------------------------
// 3) Unified paged attention.
//
// sparse mode (dense=false): cells [M][cells_stride] ascending + counts[M];
//   the kernel applies causal masking t <= pos0+m per query.
// dense mode (dense=true): implicit cells 0..pos0+m; cells/counts may be null.
// has_gate=true reads the second half of each packed q head and applies
// sigmoid(gate) to the output; false never reads it.
// ---------------------------------------------------------------------------
struct QsaAttentionArgs {
    const float * q = nullptr;
    const float * k_pool = nullptr;
    const float * v_pool = nullptr;
    const int32_t * block_table = nullptr;
    const int32_t * cells = nullptr;
    const int32_t * cells_count = nullptr;
    float * out = nullptr;  // [M][n_heads*head_dim]
    int32_t * err_dev = nullptr;

    int M = 0;
    int pos0 = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int page_tokens = 0;
    int n_phys_pages = 0;
    int n_logical_pages = 0;
    int page_stride_elems = 0;
    int cells_stride = 0;
    bool dense = false;
    bool has_gate = false;
    float scale = 0.0f;  // 0 -> 1/sqrt(head_dim)
    int kv_elem_bytes = 4;        // 4 = f32 KV pool, 2 = f16 KV pool
    bool prefer_fast_f32 = false; // opt-in fast split-K path for f32 KV
    void * part_scratch = nullptr; // per-layer split-K scratch (multi-instance safe)
    size_t part_scratch_bytes = 0;
    // Reserved row-batch/tree metadata (see QsaQkPreprocessArgs).
    const int32_t * pos_dev = nullptr;
    const int32_t * parent_dev = nullptr;
    const uint32_t * tree_mask = nullptr;
    int tree_mask_stride = 0;
    int grid_rows = 0;
    int grid_cols = 0;
};
int gpu_qsa_attention(GpuHandle * h, const QsaAttentionArgs & a);

}  // namespace si
