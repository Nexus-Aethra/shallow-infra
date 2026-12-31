// Shallow Infra gfx906 — tiled BF16 (w_type=30) prefill GEMM.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[m][rows] = x[m][cols] * dequant(W[rows][cols])^T for row-major BF16
// weights (w_type=30) with FP32 activations/accumulation.  Tiled BM=32 x
// BN=64 x BK=32 over LDS; supports arbitrary rows/cols/m>1 (cols may be
// unaligned; tail elements are masked).  Async on the caller's stream.
int si_hip_gfx906_prefill_bf16_gemm_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes);

#ifdef __cplusplus
}
#endif
