// C ABI for W3 GDN (gated delta-rule linear attention) device kernels.
//
// The state layout is [n_v_heads][state_rows][state_cols] f32.  The reference
// delta rule treats state_rows as the value/output axis and state_cols as the
// query/key axis:
//   decay = exp(gate_a[hv]); beta = sigmoid(ba[hv])
//   M[j,i] *= decay
//   d[j] = beta * (v[hv,j] - sum_i M[j,i] * k[qk_head,i])
//   M[j,i] += d[j] * k[qk_head,i]
//   out[hv,j] = attn_scale * sum_i M[j,i] * q[qk_head,i]
// For square GDN heads state_rows == state_cols; rectangular synthetic configs
// are supported as long as state_rows == v_dim and state_cols == qk_dim.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// beta/decay for each token row. ba is [rows][2*n_v_heads] (beta logits then
// alpha logits); dt_bias and ssm_a are shared [n_v_heads].
int si_hip_gfx906_gdn_gate_f32(
    void * stream, const float * ba, const float * dt_bias, const float * ssm_a,
    float * beta, float * decay, int rows, int n_v_heads, int ba_row_stride);

// Depthwise conv1d + SiLU. x is [T][x_row_stride] with the first `channels`
// elements of each row consumed; out is [T][out_row_stride] and usually compact.
// conv_w is [channels][conv_k] f32; hist is [channels][conv_k-1] and is updated
// in place across all T steps.
int si_hip_gfx906_gdn_conv1d_silu_f32(
    void * stream, const float * x, int x_row_stride,
    const float * conv_w, float * hist, float * out, int out_row_stride,
    int T, int channels, int conv_k, int hist_len);

// One delta-rule update for one token. q/k have n_k_heads*qk_dim contiguous
// elements; v/delta_out have n_v_heads*v_dim; state has n_v_heads*state_rows*state_cols.
int si_hip_gfx906_gdn_delta_f32(
    void * stream, const float * q, const float * k, const float * v,
    const float * beta, const float * decay, float * state, float * delta_out,
    int n_v_heads, int n_k_heads, int qk_dim, int v_dim,
    int state_rows, int state_cols, float attn_scale);

// Per-v-head gated RMSNorm:
// y[hv,j] = rmsnorm(delta[hv,:])[j] * norm_w[j] * sigmoid(z[hv,j]).
// w_row_stride == 0: one shared [v_dim] weight; otherwise [n_v_heads][v_dim].
int si_hip_gfx906_gdn_gated_rmsnorm_f32(
    void * stream, const float * delta, const float * z, const float * norm_w,
    float * y, int n_v_heads, int v_dim, float eps, int w_row_stride);


int si_hip_gfx906_gdn_prefill_chunk_f32(
    void * stream, const float * qkvz, int qkvz_stride,
    const float * ba, int ba_stride, const float * dt_bias, const float * ssm_a,
    const float * conv_w, const float * ssm_norm, float * state,
    float * conv_hist, float * beta, float * decay, float * conv_out,
    float * delta_out, float * gated, int T, int n_v_heads, int n_k_heads,
    int qk_dim, int v_dim, int conv_k, int channels, float eps,
    float attn_scale);

#ifdef __cplusplus
}
#endif
