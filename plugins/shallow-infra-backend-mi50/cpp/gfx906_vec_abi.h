// C ABI for W3 generic vector kernels.
//
// Every entry takes the compute stream as its first argument (hipStream_t
// opaque handle).  Pointers are device pointers.  No entry synchronizes the
// stream or performs host<->device copies.  All lengths/strides are runtime
// values; there are no model-shape constants in the ABI.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[row, :] = x[row, :] * rsqrt(mean(x[row,:]^2) + eps) * w.
// w_row_stride == 0: w is one shared [n] vector.  Otherwise w is [rows][w_row_stride]
// and row r uses w[r * w_row_stride + i].  w may be NULL for unweighted RMSNorm.
int si_hip_gfx906_vec_rmsnorm_f32(
    void * stream, const float * x, const float * w, float * y,
    int rows, int n, float eps, int w_row_stride);

// In-place L2 normalization: x[row,:] *= rsqrt(sum(x^2) + eps).
int si_hip_gfx906_vec_l2norm_inplace_f32(
    void * stream, float * x, int rows, int n, float eps);

// out[i] = silu(gate[i]) * up[i], elementwise over n elements.
int si_hip_gfx906_vec_swiglu_f32(
    void * stream, const float * gate, const float * up, float * out, int n);

// Per-head gated RMSNorm:
// y[h,i] = x[h,i] * rsqrt(mean(x[h]^2)+eps) * w[h,i] * sigmoid(z[h,i]).
// w_row_stride == 0 means one shared [head_dim] weight; otherwise [heads][head_dim].
int si_hip_gfx906_vec_gated_rmsnorm_f32(
    void * stream, const float * x, const float * z, const float * w, float * y,
    int heads, int head_dim, float eps, int w_row_stride);

// Partial NeoX RoPE on contiguous [rows][heads][head_dim] rows.
// Only the first rope_dim elements are rotated; elements after it are untouched.
// If pos_dev is NULL, row r uses pos_base + r.  Otherwise pos_dev[r] is used.
int si_hip_gfx906_vec_rope_partial_f32(
    void * stream, float * x, const int32_t * pos_dev, int pos_base,
    int rows, int heads, int head_dim, int rope_dim, float freq_base);

// out[i] = a[i] + b[i].  b may alias out.
int si_hip_gfx906_vec_add_f32(
    void * stream, float * out, const float * a, const float * b, int n);

// Fill n floats with zero asynchronously.
int si_hip_gfx906_vec_fill_zero_f32(void * stream, float * x, int n);

// For each of rows rows of length n, write the smallest index attaining the
// maximum value to out_idx[row].  Ties resolve to the smaller index.
int si_hip_gfx906_vec_argmax_f32(
    void * stream, const float * x, int32_t * out_idx, int rows, int n);

#ifdef __cplusplus
}
#endif
