// Shallow Infra gfx906 — small-M (m=2..4) BF16 weight-reuse GEMM.
// Each output element is accumulated in ascending K order with fmaf(x, w, acc)
// exactly like the BM32 tiled BF16 kernel, so results are bitwise identical
// while eliminating 32-token tile padding waste on small verify batches.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int si_hip_gfx906_prefill_bf16_smallm_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes);
int si_hip_gfx906_prefill_bf16_smallm_fast_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes);

#ifdef __cplusplus
}
#endif
