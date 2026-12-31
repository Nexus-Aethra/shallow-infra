// W3 PLE GPU application API.
//
// Hash-table lookup and row dequantization remain CPU responsibilities.  This
// module consumes an f32 device embedding and performs key/value projection,
// per-stream normalization/gating, depthwise conv history, and residual update
// entirely on the compute stream.
#pragma once

#include "gpu/gpu.hpp"

#include <cstddef>

namespace si {

struct PleDims {
    int hc = 0;             // number of HC streams
    int hidden = 0;         // width per stream
    int emb_dim = 0;        // PLE embedding width (PleSpec.heads * head_dim)
    int conv_k = 0;
    int ngram = 0;
    float eps = 1e-6f;
};

int ple_hc_dim(const PleDims & d);
int ple_hist_len(const PleDims & d);
size_t ple_hist_elements(const PleDims & d);
size_t ple_hist_bytes(const PleDims & d);

bool gpu_ple_gate_f32(GpuHandle * h, const float * key, const float * qnorm,
                      const float * value, float * gated, float * gate_vals,
                      const PleDims & d);

bool gpu_ple_conv_residual_f32(GpuHandle * h, const float * xnorm,
                                const float * gated, const float * conv_w,
                                float * hist, float * res, float * conv_out,
                                const PleDims & d);

// Full PLE apply.  All pointers are device pointers.  Projection weights use
// gpu_matmul weight types.  Scratch layout:
//   key[C*D], value[D], qnorm[C*D], gated[C*D], xnorm[C*D].
// res is [C*D] and is updated in place.  hist is [C*D][(conv_k-1)*ngram].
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
                       float * gate_vals, const PleDims & d);

// Batched full PLE apply for m tokens.  emb_batch is [m][emb_dim], res_batch
// is [m][C*D] and is updated in place in token order against the shared hist
// state.  Scratch (all device pointers):
//   key[m][C*D], value[m][D], qnorm[m][C*D], gated[m][C*D], xnorm[m][C*D],
//   gate_vals[m][C] (may be null).
bool gpu_ple_apply_batch_f32(GpuHandle * h,
                             const float * emb_batch,
                             const void * key_weight, int key_weight_type,
                             const void * value_weight, int value_weight_type,
                             const float * ple_norm_key,
                             const float * ple_norm_query,
                             const float * ple_norm_conv,
                             const float * conv_w,
                             float * hist, float * res_batch,
                             float * key, float * value, float * qnorm,
                             float * gated, float * xnorm, float * gate_vals,
                             int m, const PleDims & d);

}  // namespace si
