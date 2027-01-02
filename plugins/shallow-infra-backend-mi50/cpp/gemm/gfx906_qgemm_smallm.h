// Shallow Infra gfx906 — Q8_0 small-batch (m=2..4) weight-reuse GEMM.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[t][row] = sum_c x[t][c] * dequant(W[row][c]) for t in [0, m), m in 2..4.
// w is Q8_0 with row_bytes == (cols/32)*34; cols must be a multiple of 32 and
// both rows/cols handled by the caller's size gate.  Returns 0 on success.
int si_hip_gfx906_qgemm_smallm_q8_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes);

// 2D/strided row-batch variant reserved for tree MTP verify layouts:
// x_dev is [m][cols] with row stride x_row_stride (floats; 0 => cols) and
// y_dev is [m][rows] with row stride y_row_stride (floats; 0 => rows).
// Row metadata (tree parent/mask) is carried separately by the caller; this
// operator treats every row independently so a candidate tree can feed
// non-contiguous [rows][cols] views without repacking.
int si_hip_gfx906_qgemm_smallm_q8_2d_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride);
int si_hip_gfx906_qgemm_smallm_q8_rows_fast_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride);
int si_hip_gfx906_qgemm_smallm_q8_wide_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride);
// Two-level int8 sdot4 fast path (requires cols%256==0 and 16B-aligned w/x).
// Returns nonzero without launching when the shape/layout is unsupported.
int si_hip_gfx906_qgemm_smallm_q8_sdot_try_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride);

#ifdef __cplusplus
}

// Pure shape gate (kept in one header so verify dispatch and backend dispatch
// stay identical).  Based on gfx906 microbenchmarks of small-M weight-reuse
// vs m=1 GEMV: m=4 excludes small-row/wide-col shapes where LDS x-staging
// loses; m=3 excludes them too; m=2 only enables the two shapes that win.
static inline bool si_hip_gfx906_qgemm_smallm_q8_shape_ok(
    int rows, int cols, int m) {
    if (rows <= 0 || cols <= 0 || m < 2 || m > 4) return false;
    if ((cols & 31) != 0) return false;
    const bool small_row_wide_col = (cols >= 4096 && rows < 512);
    if (m == 2)
        return (cols <= 256 && rows >= 1024) || (rows <= 128 && cols >= 1024);
    if (m == 3)
        return !small_row_wide_col &&
               (rows >= 512 || cols <= 256 || rows <= 128);
    // m=4: use the weight-reuse small-M kernel for every shape (including the
    // HC down 260x8192 / 256x8192 shapes where the single launch is within a
    // few percent of 4x GEMV and saves three kernel launches per HC mix).
    (void)small_row_wide_col;
    return true;
}
#endif
