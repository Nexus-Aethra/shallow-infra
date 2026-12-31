// Shallow Infra gfx906 — int8 sdot4 Q8_0 prefill GEMM (two-level / one-level).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[m][rows] = x[m][cols] * dequant(W[rows][cols])^T for Q8_0 weights using
// v_dot4_i32_i8 (__builtin_amdgcn_sdot4).  Activations are quantized per
// 32-column K block into two int8 levels (hi + lo/128), giving ~14-bit
// effective input precision.  Deterministic split-K into caller workspace
// with the same split rule as the FP32 tile kernel.
int si_hip_gfx906_prefill_q8_gemm_sdot4_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

// Single-level variant (q_hi only): faster but lower precision, for A/B.
int si_hip_gfx906_prefill_q8_gemm_sdot4_1lvl_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

#ifdef __cplusplus
}
#endif
