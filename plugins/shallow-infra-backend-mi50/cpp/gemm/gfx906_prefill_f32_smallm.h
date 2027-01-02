// Shallow Infra gfx906 — small-M (m=2..4) F32 tiled GEMM (router path).
// Keeps the exact per-output K accumulation order and split-K reduce order of
// the generic F32 tile kernel so results are bitwise identical, while avoiding
// the BM32/BM64 token-tile padding waste for MTP verify batches.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

int si_hip_gfx906_prefill_f32_smallm_on_stream(
    void * stream, const float * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, int rows, int cols, int m, int kps, int n_split);
int si_hip_gfx906_prefill_f32_smallm_fast_on_stream(
    void * stream, const float * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m);

#ifdef __cplusplus
}
#endif
