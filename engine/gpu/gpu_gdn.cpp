#include "gpu/gpu_gdn.hpp"

#include "gdn/gfx906_gdn_abi.h"
#include "gemm/gfx906_vec_abi.h"

#include <cmath>

namespace si {

namespace {

bool rc_ok(int rc) { return rc == 0; }

}  // namespace

GdnDims make_gdn_dims(const RecurrentSpec & spec) {
    GdnDims d;
    d.n_v_heads = spec.n_v_heads;
    d.n_k_heads = spec.n_k_heads;
    d.group_count = spec.group_count > 0 ? spec.group_count : spec.n_k_heads;
    d.qk_dim = spec.head_dim;
    d.v_dim = spec.state_dim > 0 ? spec.state_dim : spec.head_dim;
    d.state_rows = d.v_dim;
    d.state_cols = d.qk_dim;
    d.conv_k = spec.conv_k;
    d.eps = spec.rms_eps;
    d.attn_scale = spec.scale();
    return d;
}

int gdn_conv_channels(const GdnDims & d) {
    return 2 * d.n_k_heads * d.qk_dim + d.n_v_heads * d.v_dim;
}

int gdn_qkvz_width(const GdnDims & d) {
    return gdn_conv_channels(d) + d.n_v_heads * d.v_dim;
}

int gdn_gated_width(const GdnDims & d) {
    return d.n_v_heads * d.v_dim;
}

size_t gdn_state_elements(const GdnDims & d) {
    return static_cast<size_t>(d.n_v_heads) * d.state_rows * d.state_cols;
}

size_t gdn_state_bytes(const GdnDims & d) {
    return gdn_state_elements(d) * sizeof(float);
}

size_t gdn_conv_hist_elements(const GdnDims & d) {
    return static_cast<size_t>(gdn_conv_channels(d)) * (d.conv_k - 1);
}

size_t gdn_conv_hist_bytes(const GdnDims & d) {
    return gdn_conv_hist_elements(d) * sizeof(float);
}

bool gpu_gdn_gate_f32(GpuHandle * h, const float * ba, const float * dt_bias,
                      const float * ssm_a, float * beta, float * decay,
                      int tokens, const GdnDims & d, int ba_row_stride) {
    if (!h || tokens <= 0 || ba_row_stride < 2 * d.n_v_heads) return false;
    return rc_ok(si_hip_gfx906_gdn_gate_f32(
        gpu_compute_stream(h), ba, dt_bias, ssm_a, beta, decay, tokens,
        d.n_v_heads, ba_row_stride));
}

bool gpu_gdn_conv1d_silu_f32(GpuHandle * h, const float * qkvz,
                             int qkvz_row_stride, const float * conv_w,
                             float * conv_hist, float * conv_out,
                             int tokens, const GdnDims & d) {
    if (!h || tokens <= 0 || d.conv_k <= 1) return false;
    const int channels = gdn_conv_channels(d);
    return rc_ok(si_hip_gfx906_gdn_conv1d_silu_f32(
        gpu_compute_stream(h), qkvz, qkvz_row_stride, conv_w, conv_hist,
        conv_out, channels, tokens, channels, d.conv_k, d.conv_k - 1));
}

bool gpu_gdn_delta_f32(GpuHandle * h, const float * q, const float * k,
                       const float * v, const float * beta, const float * decay,
                       float * state, float * delta_out, const GdnDims & d) {
    if (!h) return false;
    const float scale = d.attn_scale > 0.0f
        ? d.attn_scale
        : 1.0f / std::sqrt(static_cast<float>(d.state_cols > 0 ? d.state_cols : 1));
    return rc_ok(si_hip_gfx906_gdn_delta_f32(
        gpu_compute_stream(h), q, k, v, beta, decay, state, delta_out,
        d.n_v_heads, d.n_k_heads, d.qk_dim, d.v_dim, d.state_rows, d.state_cols,
        scale));
}

bool gpu_gdn_gated_rmsnorm_f32(GpuHandle * h, const float * delta_out,
                                const float * z, const float * ssm_norm,
                                float * gated, const GdnDims & d,
                                int norm_w_row_stride) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_gdn_gated_rmsnorm_f32(
        gpu_compute_stream(h), delta_out, z, ssm_norm, gated,
        d.n_v_heads, d.v_dim, d.eps, norm_w_row_stride));
}

bool gpu_gdn_step_f32(GpuHandle * h,
                      const float * qkvz, const float * ba,
                      const float * dt_bias, const float * ssm_a,
                      const float * conv_w, const float * ssm_norm,
                      float * state, float * conv_hist,
                      float * beta, float * decay, float * conv_out,
                      float * delta_out, float * gated, const GdnDims & d) {
    if (!h || !qkvz || !ba || !dt_bias || !ssm_a || !conv_w || !ssm_norm ||
        !state || !conv_hist || !beta || !decay || !conv_out || !delta_out || !gated)
        return false;

    if (!gpu_gdn_gate_f32(h, ba, dt_bias, ssm_a, beta, decay, 1, d, 2 * d.n_v_heads))
        return false;
    if (!gpu_gdn_conv1d_silu_f32(h, qkvz, gdn_qkvz_width(d), conv_w, conv_hist,
                                 conv_out, 1, d))
        return false;

    const int qk_dim_total = d.n_k_heads * d.qk_dim;
    if (!rc_ok(si_hip_gfx906_vec_l2norm_inplace_f32(
            gpu_compute_stream(h), conv_out, d.n_k_heads, d.qk_dim, d.eps)))
        return false;
    if (!rc_ok(si_hip_gfx906_vec_l2norm_inplace_f32(
            gpu_compute_stream(h), conv_out + qk_dim_total, d.n_k_heads,
            d.qk_dim, d.eps)))
        return false;

    const int v_off = 2 * qk_dim_total;
    if (!gpu_gdn_delta_f32(h, conv_out, conv_out + qk_dim_total,
                           conv_out + v_off, beta, decay, state, delta_out, d))
        return false;

    const int z_off = gdn_conv_channels(d);
    return gpu_gdn_gated_rmsnorm_f32(h, delta_out, qkvz + z_off, ssm_norm, gated, d);
}

bool gpu_gdn_prefill_chunk_f32(GpuHandle * h,
                               const float * qkvz, int qkvz_stride,
                               const float * ba, int ba_stride,
                               const float * dt_bias, const float * ssm_a,
                               const float * conv_w, const float * ssm_norm,
                               float * state, float * conv_hist,
                               float * beta, float * decay, float * conv_out,
                               float * delta_out, float * gated,
                               int tokens, const GdnDims & d) {
    if (!h || tokens <= 0 || qkvz_stride < gdn_qkvz_width(d) ||
        ba_stride < 2 * d.n_v_heads) return false;
    return rc_ok(si_hip_gfx906_gdn_prefill_chunk_f32(
        gpu_compute_stream(h), qkvz, qkvz_stride, ba, ba_stride, dt_bias,
        ssm_a, conv_w, ssm_norm, state, conv_hist, beta, decay, conv_out,
        delta_out, gated, tokens, d.n_v_heads, d.n_k_heads, d.qk_dim, d.v_dim,
        d.conv_k, gdn_conv_channels(d), d.eps, d.attn_scale));
}

bool gpu_gdn_chunk_f32(GpuHandle * h,
                        const float * qkvz, int qkvz_stride,
                        const float * ba, int ba_stride,
                        const float * dt_bias, const float * ssm_a,
                        const float * conv_w, const float * ssm_norm,
                        float * state, float * conv_hist,
                        float * beta, float * decay, float * conv_out,
                        float * delta_out, float * gated,
                        int tokens, const GdnDims & d) {
    if (!h || tokens <= 0 || qkvz_stride < gdn_qkvz_width(d) ||
        ba_stride < 2 * d.n_v_heads) return false;
    if (!gpu_gdn_gate_f32(h, ba, dt_bias, ssm_a, beta, decay, tokens, d, ba_stride))
        return false;
    if (!gpu_gdn_conv1d_silu_f32(h, qkvz, qkvz_stride, conv_w, conv_hist,
                                 conv_out, tokens, d))
        return false;

    const int qk_dim_total = d.n_k_heads * d.qk_dim;
    const int channels = gdn_conv_channels(d);
    const int gated_width = gdn_gated_width(d);
    for (int t = 0; t < tokens; ++t) {
        float * conv_t = conv_out + static_cast<size_t>(t) * channels;
        float * beta_t = beta + static_cast<size_t>(t) * d.n_v_heads;
        float * decay_t = decay + static_cast<size_t>(t) * d.n_v_heads;
        float * delta_t = delta_out + static_cast<size_t>(t) * gated_width;
        float * gated_t = gated + static_cast<size_t>(t) * gated_width;
        const float * z_t = qkvz + static_cast<size_t>(t) * qkvz_stride + channels;

        if (!rc_ok(si_hip_gfx906_vec_l2norm_inplace_f32(
                gpu_compute_stream(h), conv_t, d.n_k_heads, d.qk_dim, d.eps)))
            return false;
        if (!rc_ok(si_hip_gfx906_vec_l2norm_inplace_f32(
                gpu_compute_stream(h), conv_t + qk_dim_total, d.n_k_heads,
                d.qk_dim, d.eps)))
            return false;
        if (!gpu_gdn_delta_f32(h, conv_t, conv_t + qk_dim_total,
                               conv_t + 2 * qk_dim_total, beta_t, decay_t,
                               state, delta_t, d))
            return false;
        if (!gpu_gdn_gated_rmsnorm_f32(h, delta_t, z_t, ssm_norm, gated_t, d))
            return false;
    }
    return true;
}

bool gpu_gdn_forward_f32(GpuHandle * h,
                         const float * x, int tokens, int hidden,
                         const void * qkv_weight, int qkv_weight_type,
                         const void * ba_weight, int ba_weight_type,
                         const void * ssm_out_weight, int ssm_out_weight_type,
                         const float * dt_bias, const float * ssm_a,
                         const float * conv_w, const float * ssm_norm,
                         float * state, float * conv_hist,
                         float * qkvz, float * ba, float * beta, float * decay,
                         float * conv_out, float * delta_out, float * gated,
                         float * out, const GdnDims & d) {
    if (!h || tokens <= 0 || hidden <= 0) return false;
    const int qkv_rows = gdn_qkvz_width(d);
    const int ba_rows = 2 * d.n_v_heads;
    const int gated_width = gdn_gated_width(d);

    if (!gpu_matmul(h, qkv_weight, qkv_weight_type, qkv_rows, hidden,
                    tokens, x, qkvz))
        return false;
    if (!gpu_matmul(h, ba_weight, ba_weight_type, ba_rows, hidden,
                    tokens, x, ba))
        return false;

    if (tokens == 1) {
        if (!gpu_gdn_step_f32(h, qkvz, ba, dt_bias, ssm_a, conv_w, ssm_norm,
                              state, conv_hist, beta, decay, conv_out,
                              delta_out, gated, d))
            return false;
    } else {
        if (!gpu_gdn_chunk_f32(h, qkvz, qkv_rows, ba, ba_rows, dt_bias, ssm_a,
                               conv_w, ssm_norm, state, conv_hist, beta, decay,
                               conv_out, delta_out, gated, tokens, d))
            return false;
    }

    return gpu_matmul(h, ssm_out_weight, ssm_out_weight_type, hidden,
                      gated_width, tokens, gated, out);
}

}  // namespace si
