// Shallow Infra gfx906 — tuned Q8_0 tiled prefill GEMM (tile variants + split-K).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[m][rows] = x[m][cols] * dequant(W[rows][cols])^T for Q8_0 weights.
// Selects a register-tiled kernel variant by m (BM=32/64/128) with
// deterministic split-K into ws when profitable.  Returns 0 on success,
// -1003 for unsupported geometry.
int si_hip_gfx906_prefill_q8_gemm_tile_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

// BN=128 wide-row variant (same BM=32/BK=32/split-K rule, bit-identical sums).
int si_hip_gfx906_prefill_q8_gemm_tile128_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

// BM=64 / BN=64 and BM=64 / BN=128 variants (same split-K rule).
int si_hip_gfx906_prefill_q8_gemm_tilebm64_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

int si_hip_gfx906_prefill_q8_gemm_tilebm64bn128_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m,
    size_t row_bytes);

#ifdef __cplusplus
}
#endif
