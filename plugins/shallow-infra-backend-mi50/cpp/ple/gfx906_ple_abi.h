// C ABI for W3 PLE (position-wise linear embedding) device fusion kernels.
//
// The CPU remains responsible for hash-table lookup and row dequantization to
// produce emb; these kernels consume an f32 device embedding and keep all
// key/query/value/conv/residual state on the GPU.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Per HC stream c:
//   s = dot(key[c], qnorm[c]) / sqrt(hidden)
//   g = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//   gated[c,d] = value[d] * g
// gate_vals may be NULL.
int si_hip_gfx906_ple_gate_f32(
    void * stream, const float * key, const float * qnorm, const float * value,
    float * gated, float * gate_vals, int hc, int hidden);

// Depthwise PLE conv + SiLU + residual update for every channel.
// xnorm/gated/res/conv_out are [hc*hidden]; conv_w is [hc*hidden][conv_k];
// hist is [hc*hidden][(conv_k-1)*ngram] and is updated in place.
// res[ch] += gated[ch] + silu(conv_y[ch]).
int si_hip_gfx906_ple_conv_residual_f32(
    void * stream, const float * xnorm, const float * gated,
    const float * conv_w, float * hist, float * res, float * conv_out,
    int hc_dim, int conv_k, int ngram, int hist_len);

// Batched float-weight projection: y[m][rows] = x[m][cols] * W[rows][cols]^T.
// w_type is F32(0) / F16(1) / BF16(30); x and y are f32 row-major.
int si_hip_gfx906_ple_proj_batch_f32(
    void * stream, int w_type, const void * w_dev, const float * x,
    float * y, int rows, int cols, int m, size_t row_bytes);

// Batched PLE paths: process M tokens per launch.
// x/y are [M][hc][hidden]; w is [hc][hidden] (row c used by every token).
// y[t,c,:] = x[t,c,:] * rsqrt(mean(x[t,c,:]^2)+eps) * w[c,:].
int si_hip_gfx906_ple_rmsnorm_batch_f32(
    void * stream, const float * x, const float * w, float * y,
    int m, int hc, int hidden, float eps);

// key/qnorm/gated are [M][hc][hidden]; value is [M][hidden]; gate_vals
// (optional) is [M][hc].  Per token t and stream c:
//   s = dot(key[t,c], qnorm[t,c]) / sqrt(hidden)
//   g = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//   gated[t,c,d] = value[t,d] * g
int si_hip_gfx906_ple_gate_batch_f32(
    void * stream, const float * key, const float * qnorm,
    const float * value, float * gated, float * gate_vals,
    int m, int hc, int hidden);

// Batched depthwise PLE conv + SiLU + residual update across M tokens in
// order.  xnorm/gated/res (and optional conv_out) are [M][hc_dim]; hist is
// [hc_dim][hist_len] and is updated in place sequentially by token.
int si_hip_gfx906_ple_conv_residual_batch_f32(
    void * stream, const float * xnorm, const float * gated,
    const float * conv_w, float * hist, float * res, float * conv_out,
    int m, int hc_dim, int conv_k, int ngram, int hist_len);

#ifdef __cplusplus
}
#endif
