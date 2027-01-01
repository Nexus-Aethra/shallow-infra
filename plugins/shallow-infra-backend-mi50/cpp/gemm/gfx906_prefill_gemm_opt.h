// Shallow Infra gfx906 — batch-prefill Q8_0 tiled GEMM and batched HC helpers.
// All entry points are asynchronous on the caller's stream and device-only.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Tiled Q8_0 GEMM (S=1, no workspace) for m > 1:
//   y[m][rows] = x[m][cols] * dequant(W[rows][cols])^T
// Only w_type=8 (34B per 32 cols) and cols%32==0 are supported.
// Returns 0 on success, -1003 when unsupported (caller falls back to legacy).
int si_hip_gfx906_prefill_gemm_opt_on_stream(
    void * stream, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes);

// Tiled F32 GEMM (row-major W [rows][cols], x [m][cols], y [m][rows]) with
// runtime deterministic split-K into ws [S*m*rows] floats (no atomics; falls
// back to S=1 when ws is null/too small).  Async on stream, device-only.
int si_hip_gfx906_prefill_gemm_f32_ws_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m);

// Workspace floats required by the F32 tiled GEMM for this shape (0 when
// split-K is not used / not profitable).
size_t si_hip_gfx906_prefill_gemm_f32_ws_floats(int rows, int cols, int m);

// Q8_0 GEMM with runtime-chosen deterministic split-K for narrow-row shapes.
// Uses ws_dev [S*m*rows] floats (no atomics/memset) and a reduce kernel when
// split-K is profitable; otherwise writes y_dev directly. Falls back to S=1 if
// the supplied workspace is too small. ws_dev may be null for S=1 shapes.
int si_hip_gfx906_prefill_gemm_ws_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats,
    int rows, int cols, int m, size_t row_bytes);

int si_hip_gfx906_prefill_hc_norm_batch_f32(
    void * stream, const float * res, const float * norm_w, float * xn,
    int m, int hc, int hidden, float eps);

int si_hip_gfx906_prefill_hc_prepare_batch_f32(
    void * stream, const float * li, float * lo, float * inject,
    int m, int low_rank, int hc, float inv_hc, int has_inject);

int si_hip_gfx906_prefill_hc_mix_batch_f32(
    void * stream, const float * xn, const float * gate, float * mixed,
    int m, int hc, int hidden);

int si_hip_gfx906_prefill_hc_combine_batch_f32(
    void * stream, float * res, const float * block, const float * inject,
    int m, int hc, int hidden);

// Fused HC combine + next RMSNorm: updates res += block * 2*sigmoid(inject)
// and writes xn = rmsnorm(updated res) * norm_w in one launch.  Computes the
// exact same per-element update and 64-lane reduction order as the separate
// combine + norm pair (verify fast path).
int si_hip_gfx906_prefill_hc_combine_norm_batch_f32(
    void * stream, float * res, const float * block, const float * inject,
    const float * norm_w, float * xn, int m, int hc, int hidden, float eps);

int si_hip_gfx906_prefill_mean_rows_f32(
    void * stream, const float * src, float * dst, int m, int n);

int si_hip_gfx906_prefill_prob_mean_update_f32(
    void * stream, const float * rows, float * state,
    int m, int n, int start_count);

int si_hip_gfx906_prefill_expand_hc_f32(
    void * stream, const float * emb, float * res, int m, int hidden, int hc);

// Fused Q8_0 shared-expert prefill kernels (gate/up+SwiGLU and down).
int si_hip_gfx906_prefill_shared_gate_up_f32(
    void * stream, const float * x, const void * gate_w, const void * up_w,
    float * hidden_ff, float * ws, size_t ws_floats,
    int hidden, int ff, int m, size_t row_bytes);

int si_hip_gfx906_prefill_shared_down_f32(
    void * stream, const void * down_w, const float * hidden_ff, float * out,
    float * ws, size_t ws_floats, int hidden, int ff, int m, size_t row_bytes);

#ifdef __cplusplus
}
int si_hip_gfx906_event_elapsed_ms(void * start_ev, void * end_ev, float * ms_out);
#endif
