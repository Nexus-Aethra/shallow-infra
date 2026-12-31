// Shallow Infra gfx906 — int8 sdot4 Q8_0 prefill GEMM with two-segment
// activation decomposition (exact int8 weights, ~14-bit activations).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[m][rows] = x[m][cols] * dequant(W[rows][cols])^T for Q8_0 weights.
// Weights stay exact int8; each 32-element activation block is decomposed as
// x ~ s_x * (q_hi + q_lo/127) (two int8 segments) and multiplied with the
// exact int8 weight via v_dot4_i32_i8 (sdot4).  Per-block int32 dot products
// are converted to FP32 and scaled by s_x * d_w before entering the FP32
// accumulator.  Only cols%32==0 and m>1 are supported; returns -1003 when
// unsupported.  Deterministic split-K uses caller workspace (no atomics).
int si_hip_gfx906_prefill_q8_gemm_q8s_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

#ifdef __cplusplus
}
#endif
