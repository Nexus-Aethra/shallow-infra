// Shallow Infra gfx906 — packed FP16 weight, FP32 activation GEMM.
// Used by the MTP prefix seed path where projection weights are cached as
// FP16 and v_dot2_f32_f16 doubles the inner-loop throughput over scalar BF16.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int si_hip_gfx906_prefill_f16_direct_gemm_on_stream(
    void * stream, const void * w_f16_dev, const float * x_dev,
    float * y_dev, int rows, int cols, int m, size_t row_bytes);

#ifdef __cplusplus
}
#endif
