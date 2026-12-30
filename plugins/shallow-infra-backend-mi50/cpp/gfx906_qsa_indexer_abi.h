// Shallow Infra gfx906 QSA lightning indexer — C ABI (W2).
//
// All entry points:
//   * first argument `stream` is the opaque hipStream_t from
//     si::gpu_compute_stream(h) (nullptr = legacy default stream);
//   * every other pointer is a DEVICE pointer;
//   * launch is asynchronous on `stream`, never synchronizes and never performs
//     implicit H2D/D2H;
//   * all dimensions / strides are runtime arguments — there are NO model
//     constants here (heads, dims, kpool, top_k, rope, ... all passed in);
//   * return 0 on enqueue success, negative SI_QSA_ERR_* on validation/launch.
//
// Semantic reference (CPU oracle, do not modify): engine/qsa_indexer.hpp
//   idx_rmsnorm / idx_rope / pool_index_block / score_index_pools /
//   select_top_pools / build_selected_cells.
//
// Indexer state lives in caller-owned device buffers (W4 SessionState):
//   raw_cache [cap_cells][idx_dim]  : appended raw idx_k projections, one row
//                                     per global cell position t;
//   pools     [cap_pools][idx_dim]  : one mean-pooled+normed+roped key per
//                                     completed kpool-cell block, pool index
//                                     == block index b (covers cells
//                                     [b*kpool, (b+1)*kpool)).
#ifndef SHALLOW_INFRA_GFX906_QSA_INDEXER_ABI_H
#define SHALLOW_INFRA_GFX906_QSA_INDEXER_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SI_QSA_OK 0
#define SI_QSA_ERR_ARG (-1001)   // null pointer / non-positive dims
#define SI_QSA_ERR_DIM (-1002)   // unsupported dimension / divisibility
#define SI_QSA_ERR_CAP (-1003)   // capacity overflow (no out-of-bounds write)
#define SI_QSA_ERR_LAUNCH (-1005) // HIP launch error

// ---------------------------------------------------------------------------
// 1) Append raw idx_k rows and pool newly completed blocks.
//
// Appends raw_new[M][idx_dim] to raw_cache at global cell positions
// pos0 .. pos0+M-1.  Afterwards every block b with
//   floor(pos0/kpool) <= b < (pos0+M)/kpool
// is pooled from raw_cache block rows [b*kpool, b*kpool+kpool) into
// pools[b] via mean -> RMSNorm(norm_w) -> partial RoPE at first position
// b*kpool.  Blocks already pooled (b < pos0/kpool) are not recomputed.
// Enqueues append then pool on the same stream (ordering guaranteed).
//
// Capacity checks: pos0+M <= cap_cells; (pos0+M)/kpool <= cap_pools.
// norm_w may be NULL (RMSNorm without affine weight).
int si_hip_gfx906_qsa_idx_append_pool(
    void * stream,
    const float * raw_new,
    float * raw_cache,
    float * pools,
    int M,
    int pos0,
    int cap_cells,
    int cap_pools,
    int idx_dim,
    int kpool,
    const float * norm_w,
    int rope_dim,
    float rope_base,
    float eps);

// Ring-buffered variant: raw_cache holds only raw_rows rows (raw_rows must be
// a positive multiple of kpool and >= M + kpool).  Rows are written/read modulo
// raw_rows, so the 8-byte row store never needs a context-sized allocation.
// Validation of pos0+M <= cap_cells and pools capacity is unchanged.
int si_hip_gfx906_qsa_idx_append_pool_ring(
    void * stream,
    const float * raw_new,
    float * raw_cache,
    float * pools,
    int M,
    int pos0,
    int cap_cells,
    int cap_pools,
    int idx_dim,
    int kpool,
    const float * norm_w,
    int rope_dim,
    float rope_base,
    float eps,
    int raw_rows);

// ---------------------------------------------------------------------------
// 2) Prepare idx_q projections: per-head RMSNorm + partial RoPE.
//
// q_in / q_out layout [M][n_heads * idx_dim], head h of token m at
// m*(n_heads*idx_dim) + h*idx_dim.  RoPE position is pos0 + m.
// q_out may alias q_in (in-place).  norm_w may be NULL.
int si_hip_gfx906_qsa_idx_prepare_q(
    void * stream,
    const float * q_in,
    float * q_out,
    int M,
    int pos0,
    int n_heads,
    int idx_dim,
    const float * norm_w,
    int rope_dim,
    float rope_base,
    float eps);

// ---------------------------------------------------------------------------
// 3) Score pools, select top pools, expand to cells (one launch per query).
//
// For query m (global position pos0+m, n_cells_m = pos0+m+1):
//   n_pool_m = n_cells_m / kpool
//   score_p  = scale * sum_h ReLU(q_h . pools[p])   for p in [0, n_pool_m)
//   keep     = min(n_pool_m, top_k_cells / kpool)
//   selected pools: keep largest scores, ties -> smaller pool index, output
//                    ascending;
//   cells    = union over selected pools of their kpool cells + the incomplete
//              tail cells [n_pool_m*kpool, n_cells_m), sorted ascending unique.
//
// When dense_mode != 0, or n_cells_m <= top_k_cells for a query, that query
// emits the contiguous cells 0..n_cells_m-1 and no selection is performed.
//
// Arrays (all device):
//   q               [M][n_heads*idx_dim] prepared query rows
//   pools           [n_pool_stride][idx_dim] shared pool prefix
//   scores_out      [M][n_pool_stride] f32 device scratch for scores (also the
//                   optional dump; always required by this ABI)
//   sel_pools_out   [M][pools_stride] int32 ascending selected pool indices
//   pools_count_out[M] int32
//   cells_out       [M][cells_stride] int32 ascending unique cell indices
//   cells_count_out [M] int32
//   stats_dev       int64[3] = {queries, pools_scored, cells_selected},
//                   atomically accumulated; NULL to skip.  Zero it first with
//                   si_hip_gfx906_qsa_idx_stats_zero() (or hipMemsetAsync).
//
// Capacity: pools_stride >= top_k_cells/kpool (or n_pool_stride),
// cells_stride >= top_k_cells + kpool - 1 (dense: >= max n_cells_m).
// Returns SI_QSA_ERR_CAP if any output would overflow; in that case no
// out-of-bounds write occurs and err_code_dev (if non-NULL) receives a
// negative code.
int si_hip_gfx906_qsa_idx_select(
    void * stream,
    const float * q,
    const float * pools,
    float * scores_out,
    int32_t * sel_pools_out,
    int32_t * pools_count_out,
    int32_t * cells_out,
    int32_t * cells_count_out,
    int64_t * stats_dev,
    int M,
    int pos0,
    int n_heads,
    int idx_dim,
    int kpool,
    int top_k_cells,
    int n_pool_stride,
    int pools_stride,
    int cells_stride,
    int dense_mode,
    float scale,
    int32_t * err_code_dev);

// Async zero of the int64[3] stats array on `stream` (hipMemsetAsync).
int si_hip_gfx906_qsa_idx_stats_zero(void * stream, int64_t * stats_dev);

// ---------------------------------------------------------------------------
// 4) Dense cell lists only: query m gets cells 0..(pos0+m) inclusive.
//
// Used when the indexer is disabled or the context is within the budget.
// cells_out [M][cells_stride], cells_count_out [M].  No q/pools needed.
// stats_dev may be NULL; otherwise {queries, 0, cells_selected} is accumulated.
int si_hip_gfx906_qsa_idx_dense_cells(
    void * stream,
    int32_t * cells_out,
    int32_t * cells_count_out,
    int64_t * stats_dev,
    int M,
    int pos0,
    int cells_stride,
    int cap_cells);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SHALLOW_INFRA_GFX906_QSA_INDEXER_ABI_H
