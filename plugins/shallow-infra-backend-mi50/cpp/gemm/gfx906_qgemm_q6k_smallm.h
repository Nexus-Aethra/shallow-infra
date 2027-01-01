// Shallow Infra gfx906 — Q6_K small-batch (m=2..4) weight-reuse GEMM.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[t][row] = sum_c x[t][c] * dequant(W[row][c]) for t in [0, m), m in 2..4.
// Q6_K rows (210 bytes per 256 values), cols%256==0.  Per-token arithmetic
// order matches the m=1 optimized GEMV (gfx906_matvec_q6k_opt.h), so outputs
// are bitwise identical to m separate m=1 GEMVs.  x/y row strides are in
// floats (0 => cols/rows) for 2D/tree verify views.
int si_hip_gfx906_qgemm_smallm_q6k_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes,
    int x_row_stride, int y_row_stride);

#ifdef __cplusplus
}

static inline bool si_hip_gfx906_qgemm_smallm_q6k_shape_ok(
    int rows, int cols, int m) {
    if (rows <= 0 || cols <= 0 || m < 2 || m > 4) return false;
    if (cols < 1024 || (cols & 255) != 0 || rows < 4096) return false;
    const size_t smem = (size_t)m *
        ((size_t)cols * 4 + (size_t)(cols >> 4) * 4);
    return smem <= 48u * 1024u;
}
#endif
