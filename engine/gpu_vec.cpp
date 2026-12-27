#include "gpu_vec.hpp"

#include "gfx906_vec_abi.h"
#include "gfx906_hc_abi.h"

namespace si {

namespace {

bool ok(int rc) { return rc == 0; }

}  // namespace

bool gpu_rmsnorm_f32(GpuHandle * h, const float * x, const float * w, float * y,
                     int rows, int n, float eps, int w_row_stride) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_rmsnorm_f32(
        gpu_compute_stream(h), x, w, y, rows, n, eps, w_row_stride));
}

bool gpu_l2norm_inplace_f32(GpuHandle * h, float * x, int rows, int n, float eps) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_l2norm_inplace_f32(
        gpu_compute_stream(h), x, rows, n, eps));
}

bool gpu_swiglu_f32(GpuHandle * h, const float * gate, const float * up,
                    float * out, int n) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_swiglu_f32(
        gpu_compute_stream(h), gate, up, out, n));
}

bool gpu_gated_rmsnorm_f32(GpuHandle * h, const float * x, const float * z,
                           const float * w, float * y, int heads, int head_dim,
                           float eps, int w_row_stride) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_gated_rmsnorm_f32(
        gpu_compute_stream(h), x, z, w, y, heads, head_dim, eps, w_row_stride));
}

bool gpu_rope_partial_f32(GpuHandle * h, float * x, const int32_t * pos_dev,
                          int pos_base, int rows, int heads, int head_dim,
                          int rope_dim, float freq_base) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_rope_partial_f32(
        gpu_compute_stream(h), x, pos_dev, pos_base, rows, heads, head_dim,
        rope_dim, freq_base));
}

bool gpu_residual_add_f32(GpuHandle * h, float * out, const float * a,
                          const float * b, int n) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_add_f32(gpu_compute_stream(h), out, a, b, n));
}

bool gpu_fill_zero_f32(GpuHandle * h, float * x, int n) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_fill_zero_f32(gpu_compute_stream(h), x, n));
}

bool gpu_argmax_f32(GpuHandle * h, const float * x, int32_t * out_idx,
                    int rows, int n) {
    if (!h) return false;
    return ok(si_hip_gfx906_vec_argmax_f32(
        gpu_compute_stream(h), x, out_idx, rows, n));
}

bool gpu_hc_norm_f32(GpuHandle * h, const float * res, const float * norm_w,
                     float * xn, const HcDims & dims) {
    if (!h || dims.count <= 0 || dims.hidden <= 0) return false;
    return gpu_rmsnorm_f32(h, res, norm_w, xn, dims.count, dims.hidden,
                           dims.eps, dims.hidden);
}

bool gpu_hc_prepare_f32(GpuHandle * h, const float * li, float * lo,
                        float * inject, const HcDims & dims,
                        bool has_down_inject) {
    if (!h || dims.count <= 0 || dims.low_rank <= 0) return false;
    const float inv_hc = 1.0f / static_cast<float>(dims.count);
    return ok(si_hip_gfx906_hc_prepare_f32(
        gpu_compute_stream(h), li, lo, inject, dims.low_rank, dims.count,
        inv_hc, has_down_inject ? 1 : 0));
}

bool gpu_hc_mix_from_gate_f32(GpuHandle * h, const float * xn,
                              const float * gate, float * mixed,
                              const HcDims & dims) {
    if (!h || dims.count <= 0 || dims.hidden <= 0) return false;
    return ok(si_hip_gfx906_hc_mix_f32(
        gpu_compute_stream(h), xn, gate, mixed, dims.count, dims.hidden));
}

bool gpu_hc_combine_f32(GpuHandle * h, float * res, const float * block,
                        const float * inject, const HcDims & dims) {
    if (!h || dims.count <= 0 || dims.hidden <= 0) return false;
    return ok(si_hip_gfx906_hc_combine_f32(
        gpu_compute_stream(h), res, block, inject, dims.count, dims.hidden));
}

bool gpu_hc_mix_f32(GpuHandle * h,
                    const float * res, const float * hc_norm_w,
                    const void * down_weight, int down_weight_type,
                    bool has_down_inject,
                    const void * up_weight, int up_weight_type,
                    float * xn, float * li, float * lo, float * gate,
                    float * inject, float * mixed, const HcDims & dims) {
    if (!h || !res || !hc_norm_w || !down_weight || !up_weight || !xn || !li ||
        !lo || !gate || !inject || !mixed || dims.count <= 0 ||
        dims.hidden <= 0 || dims.low_rank <= 0) return false;

    if (!gpu_hc_norm_f32(h, res, hc_norm_w, xn, dims)) return false;

    const int hc_dim = dims.count * dims.hidden;
    const int down_rows = dims.low_rank + (has_down_inject ? dims.count : 0);
    if (!gpu_matmul(h, down_weight, down_weight_type, down_rows, hc_dim, 1, xn, li))
        return false;
    if (!gpu_hc_prepare_f32(h, li, lo, inject, dims, has_down_inject)) return false;

    if (!gpu_matmul(h, up_weight, up_weight_type, hc_dim, dims.low_rank, 1, lo, gate))
        return false;
    return gpu_hc_mix_from_gate_f32(h, xn, gate, mixed, dims);
}

}  // namespace si
