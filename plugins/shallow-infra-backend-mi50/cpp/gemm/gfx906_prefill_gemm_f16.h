// Shallow Infra gfx906 — packed FP16 (v_dot2_f32_f16) Q8_0 prefill GEMM.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[m][rows] = x[m][cols] * dequant(W[rows][cols])^T for Q8_0 weights (w_type=8)
// using packed FP16 dot products (v_dot2_f32_f16) with FP32 accumulation.
// Only cols%32==0 and m>1 are supported; returns -1003 when unsupported so the
// caller can fall back to the FP32 tile kernel.  Deterministic split-K into
// caller workspace ws_dev [S*m*rows] floats (no atomics), identical policy to
// the FP32 tile kernel.
int si_hip_gfx906_prefill_q8_gemm_f16_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

// Exact-int8-weight variant: weights are staged in LDS as exact int8->half
// values and each 32-element Q8_0 block dot product is accumulated in FP32,
// then multiplied by the row/block FP32 scale before entering the main
// accumulator.  This removes the weight rounding error of the plain f16
// kernel; only the activation FP16 rounding remains.
int si_hip_gfx906_prefill_q8_gemm_f16i_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

#ifdef __cplusplus
}
#endif
