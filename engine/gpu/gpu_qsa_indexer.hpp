// Shallow Infra W2 — GPU QSA lightning indexer wrapper (device pointers only).
//
// Thin asynchronous C++ adapter over gfx906_qsa_indexer_abi.h.  It does NOT
// synchronize, does NOT copy between host/device, and launches everything on
// gpu_compute_stream(h).  All shapes are runtime values (typically from
// si::resolved_attention()).
//
// Device state owned by the caller (W4 SessionState), per QSA layer:
//   raw_cache [cap_cells][idx_dim]  appended raw idx_k rows, cell position t
//   pools     [cap_pools][idx_dim]  pooled keys, pool index == block index
//
// Typical call order for one chunk of M contiguous tokens starting at pos0:
//   1. (optional) gpu_matmul idx_k/idx_q projections, or pass projected rows;
//   2. gpu_qsa_idx_append_pool()           append k + pool completed blocks;
//   3. if dense fast path: gpu_qsa_idx_dense_cells()  (indexer off / small n);
//      otherwise gpu_qsa_idx_prepare_q() then gpu_qsa_idx_select();
//   4. hand cells/counts to gpu_qsa_attention() (see gpu_qsa_attention.hpp).
//
// Stats: int64[3] = {queries, pools_scored, cells_selected}; zero with
// gpu_qsa_idx_stats_zero() at session/segment start.  Device atomics accumulate
// across chunks; read only after a boundary sync (gpu_compute_sync).
#pragma once

#include <cstdint>

#include "gpu/gpu_qsa_common.hpp"

namespace si {

// ---------------------------------------------------------------------------
// 1) Append M raw idx_k rows at pos0 and pool newly completed kpool blocks.
// ---------------------------------------------------------------------------
struct QsaIdxAppendArgs {
    const float * raw_new = nullptr;  // [M][idx_dim]
    float * raw_cache = nullptr;      // [cap_cells][idx_dim]
    float * pools = nullptr;          // [cap_pools][idx_dim]
    int M = 0;
    int pos0 = 0;
    int cap_cells = 0;
    int cap_pools = 0;
    int idx_dim = 0;
    int kpool = 0;
    const float * norm_w = nullptr;   // [idx_dim] or null
    int rope_dim = 0;
    float rope_base = 0.0f;
    float eps = 1e-6f;
    int raw_rows = 0;  // >0: ring-buffered raw_cache of raw_rows token rows
};
int gpu_qsa_idx_append_pool(GpuHandle * h, const QsaIdxAppendArgs & a);

// ---------------------------------------------------------------------------
// 2) Per-head RMSNorm + partial RoPE of projected idx_q rows.
//    q_in/q_out [M][n_heads*idx_dim]; q_out may alias q_in.
// ---------------------------------------------------------------------------
struct QsaIdxPrepareQArgs {
    const float * q_in = nullptr;
    float * q_out = nullptr;
    int M = 0;
    int pos0 = 0;
    int n_heads = 0;
    int idx_dim = 0;
    const float * norm_w = nullptr;
    int rope_dim = 0;
    float rope_base = 0.0f;
    float eps = 1e-6f;
};
int gpu_qsa_idx_prepare_q(GpuHandle * h, const QsaIdxPrepareQArgs & a);

// ---------------------------------------------------------------------------
// 3) Score + top-k + cell expansion for M queries.
//
// scores is required device scratch [M][n_pool_stride] (it also holds the
// optional score dump).  sel_pools [M][pools_stride], cells [M][cells_stride]
// with per-query counts.  err_dev is an optional device int32 that receives a
// negative code on a kernel-side capacity/table fault.
// ---------------------------------------------------------------------------
struct QsaIdxSelectArgs {
    const float * q = nullptr;
    const float * pools = nullptr;
    float * scores = nullptr;
    int32_t * sel_pools = nullptr;
    int32_t * pools_count = nullptr;
    int32_t * cells = nullptr;
    int32_t * cells_count = nullptr;
    int64_t * stats = nullptr;
    int32_t * err_dev = nullptr;

    int M = 0;
    int pos0 = 0;
    int n_heads = 0;
    int idx_dim = 0;
    int kpool = 0;
    int top_k_cells = 0;
    int n_pool_stride = 0;
    int pools_stride = 0;
    int cells_stride = 0;
    bool dense = false;       // force contiguous 0..pos0+m cells
    float scale = 0.0f;       // 0 -> 1/sqrt(idx_dim)
};
int gpu_qsa_idx_select(GpuHandle * h, const QsaIdxSelectArgs & a);

// ---------------------------------------------------------------------------
// 4) Dense cell lists only (indexer disabled / within budget fast path).
// ---------------------------------------------------------------------------
int gpu_qsa_idx_dense_cells(GpuHandle * h, int32_t * cells, int32_t * cells_count,
                            int64_t * stats, int M, int pos0,
                            int cells_stride, int cap_cells);
int gpu_qsa_idx_broadcast_cells(GpuHandle * h, int32_t * cells,
                                int32_t * cells_count, int cells_stride, int M);

// Async zero of the int64[3] stats buffer on the compute stream.
int gpu_qsa_idx_stats_zero(GpuHandle * h, int64_t * stats);

// ---------------------------------------------------------------------------
// Convenience: one projected-indexer chunk.
//
// k_proj [M][idx_dim] and q_proj [M][n_heads*idx_dim] are already projected
// (caller uses gpu_matmul, or a test feeds synthetic projections).  The call
// enqueues append_pool, then either dense_cells (indexer_enabled=false or the
// whole chunk is within top_k_cells) or prepare_q + select.  q_prepared may
// alias q_proj.  Output arrays/strides are the same as QsaIdxSelectArgs.
// ---------------------------------------------------------------------------
struct QsaIndexerForwardArgs {
    const float * k_proj = nullptr;
    float * q_proj = nullptr;       // may be modified in place if q_prepared null
    float * q_prepared = nullptr;   // optional separate output; may alias q_proj

    float * raw_cache = nullptr;
    int raw_rows = 0;  // >0: ring-buffered raw_cache capacity in token rows
    float * pools = nullptr;
    int cap_cells = 0;
    int cap_pools = 0;
    const float * idx_k_norm_w = nullptr;  // pool RMSNorm weight [idx_dim]
    const float * idx_q_norm_w = nullptr; // query RMSNorm weight [idx_dim]

    float * scores = nullptr;
    int32_t * sel_pools = nullptr;
    int32_t * pools_count = nullptr;
    int32_t * cells = nullptr;
    int32_t * cells_count = nullptr;
    int64_t * stats = nullptr;
    int32_t * err_dev = nullptr;

    int M = 0;
    int pos0 = 0;
    QsaIndexerDims dims;
    int n_pool_stride = 0;
    int pools_stride = 0;
    int cells_stride = 0;
    bool indexer_enabled = true;
    // Reserved row-batch/tree metadata (tree MTP); rejected until wired.
    const int32_t * pos_dev = nullptr;
    const int32_t * parent_dev = nullptr;
    const uint32_t * tree_mask = nullptr;
    int tree_mask_stride = 0;
    int grid_rows = 0;
    int grid_cols = 0;
};
int gpu_qsa_indexer_forward_projected(GpuHandle * h, const QsaIndexerForwardArgs & a);

// ---------------------------------------------------------------------------
// Optional weight-projection variant: runs gpu_matmul for idx_k and idx_q
// (W1 DeviceBackend; on the frozen baseline gpu_matmul supports m==1 quantized
// GEMV only — chunk m>1 / f32 weights arrive with W1) into k_proj/q_proj
// scratch, then gpu_qsa_indexer_forward_projected().  All pointers device.
// ---------------------------------------------------------------------------
struct QsaIndexerWeightArgs {
    const void * idx_k_w = nullptr;
    int idx_k_w_type = 0;   // si::GgufType numeric
    const void * idx_q_w = nullptr;
    int idx_q_w_type = 0;
    int hidden = 0;
    const float * x = nullptr;          // [M][hidden]
    float * k_proj = nullptr;           // [M][idx_dim]
    float * q_proj = nullptr;           // [M][n_heads*idx_dim]
    QsaIndexerForwardArgs forward;      // dims/outputs; k/q proj filled here
};
int gpu_qsa_indexer_forward_weights(GpuHandle * h, const QsaIndexerWeightArgs & a);

}  // namespace si
