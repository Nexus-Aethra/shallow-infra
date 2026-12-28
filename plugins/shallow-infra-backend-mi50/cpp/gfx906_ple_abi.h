// C ABI for W3 PLE (position-wise linear embedding) device fusion kernels.
//
// The CPU remains responsible for hash-table lookup and row dequantization to
// produce emb; these kernels consume an f32 device embedding and keep all
// key/query/value/conv/residual state on the GPU.
#pragma once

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

#ifdef __cplusplus
}
#endif
