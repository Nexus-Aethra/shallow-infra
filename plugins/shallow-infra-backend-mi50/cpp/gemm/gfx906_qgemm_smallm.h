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

#ifdef __cplusplus
}
#endif
