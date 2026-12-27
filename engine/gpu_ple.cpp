#include "gpu_ple.hpp"

#include "gfx906_ple_abi.h"
#include "gfx906_vec_abi.h"

namespace si {

namespace {
bool rc_ok(int rc) { return rc == 0; }
}  // namespace

int ple_hc_dim(const PleDims & d) { return d.hc * d.hidden; }
int ple_hist_len(const PleDims & d) { return (d.conv_k - 1) * d.ngram; }

size_t ple_hist_elements(const PleDims & d) {
    return static_cast<size_t>(ple_hc_dim(d)) * ple_hist_len(d);
}

size_t ple_hist_bytes(const PleDims & d) {
    return ple_hist_elements(d) * sizeof(float);
}

bool gpu_ple_gate_f32(GpuHandle * h, const float * key, const float * qnorm,
                      const float * value, float * gated, float * gate_vals,
                      const PleDims & d) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_ple_gate_f32(
        gpu_compute_stream(h), key, qnorm, value, gated, gate_vals,
        d.hc, d.hidden));
}

bool gpu_ple_conv_residual_f32(GpuHandle * h, const float * xnorm,
                                const float * gated, const float * conv_w,
                                float * hist, float * res, float * conv_out,
                                const PleDims & d) {
    if (!h) return false;
    return rc_ok(si_hip_gfx906_ple_conv_residual_f32(
        gpu_compute_stream(h), xnorm, gated, conv_w, hist, res, conv_out,
        ple_hc_dim(d), d.conv_k, d.ngram, ple_hist_len(d)));
}

bool gpu_ple_apply_f32(GpuHandle * h,
                       const float * emb,
                       const void * key_weight, int key_weight_type,
                       const void * value_weight, int value_weight_type,
                       const float * ple_norm_key,
                       const float * ple_norm_query,
                       const float * ple_norm_conv,
                       const float * conv_w,
                       float * hist, float * res,
                       float * key, float * value, float * qnorm,
                       float * gated, float * xnorm, float * conv_out,
                       float * gate_vals, const PleDims & d) {
    if (!h || !emb || !key_weight || !value_weight || !ple_norm_key ||
        !ple_norm_query || !ple_norm_conv || !conv_w || !hist || !res ||
        !key || !value || !qnorm || !gated || !xnorm || d.hc <= 0 ||
        d.hidden <= 0 || d.emb_dim <= 0 || d.conv_k <= 1 || d.ngram <= 0)
        return false;

    const int hc_dim = ple_hc_dim(d);
    if (!gpu_matmul(h, key_weight, key_weight_type, hc_dim, d.emb_dim, 1, emb, key))
        return false;
    if (!gpu_matmul(h, value_weight, value_weight_type, d.hidden, d.emb_dim, 1,
                    emb, value))
        return false;

    if (!rc_ok(si_hip_gfx906_vec_rmsnorm_f32(
            gpu_compute_stream(h), key, ple_norm_key, key, d.hc, d.hidden,
            d.eps, d.hidden)))
        return false;
    if (!rc_ok(si_hip_gfx906_vec_rmsnorm_f32(
            gpu_compute_stream(h), res, ple_norm_query, qnorm, d.hc, d.hidden,
            d.eps, d.hidden)))
        return false;
    if (!gpu_ple_gate_f32(h, key, qnorm, value, gated, gate_vals, d))
        return false;
    if (!rc_ok(si_hip_gfx906_vec_rmsnorm_f32(
            gpu_compute_stream(h), gated, ple_norm_conv, xnorm, d.hc, d.hidden,
            d.eps, d.hidden)))
        return false;
    return gpu_ple_conv_residual_f32(h, xnorm, gated, conv_w, hist, res,
                                    conv_out, d);
}

}  // namespace si
