// gfx906 QSA indexer fast-path kernel launcher (radix top-k select).
#pragma once

#include <stdint.h>

// Batched 256-thread LDS-tiled score kernel: 2 pools x 4 queries x NH heads
// per thread (BN=256, BQ=8, NH=4).  Bitwise identical to the previous
// BQ=8 tiled kernels; faster across short and long pool prefixes.
int si_gfx906_qsa_idx_score_k256_launch(
    void * stream, const float * q, const float * pools,
    float * scores, int64_t * stats, int M, int pos0, int n_heads,
    int idx_dim, int kpool, int max_n_pool, int n_pool_stride, float scale);

// Fast batched radix top-k + ordered compaction + cell expansion.  Selection
// (sel_pools/cells/counts/stats) is identical to the reference path.
int si_gfx906_qsa_idx_select_fast_launch(
    void * stream, const float * q, const float * pools,
    const float * scores, int32_t * sel_pools, int32_t * pools_count,
    int32_t * cells, int32_t * cells_count, int64_t * stats,
    int pos0, int n_heads, int idx_dim, int kpool, int top_k_cells,
    int n_pool_stride, int pools_stride, int cells_stride, int dense_mode,
    float scale, int32_t * err_code, int M);
