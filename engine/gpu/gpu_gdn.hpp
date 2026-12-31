// W3 GDN fused recurrent-layer device API.
//
// The API is device-pointer-only and asynchronous on gpu_compute_stream(h).
// It covers gate creation, depthwise conv+SiLU, q/k L2 normalization, the
// delta-rule state update, and per-v-head gated RMSNorm.  Projections
// (qkv_gate, beta_alpha, ssm_out) are issued through gpu_matmul by
// gpu_gdn_forward_f32 when the caller supplies weights, or by the caller when
// it wants to schedule them around other work.
#pragma once

#include "gpu/gpu.hpp"
#include "model/model_spec.hpp"

#include <cstddef>
#include <cstdint>

namespace si {

struct GdnDims {
    int n_v_heads = 0;
    int n_k_heads = 0;
    int group_count = 0;
    int qk_dim = 0;          // q/k width per q/k head
    int v_dim = 0;           // v/output width per v head
    int state_rows = 0;      // state [v head][state_rows][state_cols]
    int state_cols = 0;
    int conv_k = 0;
    float eps = 1e-6f;
    float attn_scale = 0.0f; // 0 means wrapper resolves 1/sqrt(state_cols)
};

// Build runtime dims from a layer-independent RecurrentSpec.  The frozen spec
// has one head_dim and one state_dim.  For square GDN heads they are equal.
// For a rectangular synthetic config this wrapper uses head_dim as q/k width
// and state_dim as v/output/state-row width; see W3 report limitations.
GdnDims make_gdn_dims(const RecurrentSpec & spec);

int gdn_conv_channels(const GdnDims & d);
int gdn_qkvz_width(const GdnDims & d);
int gdn_gated_width(const GdnDims & d);
size_t gdn_state_bytes(const GdnDims & d);
size_t gdn_conv_hist_bytes(const GdnDims & d);
size_t gdn_state_elements(const GdnDims & d);
size_t gdn_conv_hist_elements(const GdnDims & d);

bool gpu_gdn_gate_f32(GpuHandle * h, const float * ba, const float * dt_bias,
                      const float * ssm_a, float * beta, float * decay,
                      int tokens, const GdnDims & d, int ba_row_stride);

bool gpu_gdn_conv1d_silu_f32(GpuHandle * h, const float * qkvz,
                             int qkvz_row_stride, const float * conv_w,
                             float * conv_hist, float * conv_out,
                             int tokens, const GdnDims & d);

bool gpu_gdn_delta_f32(GpuHandle * h, const float * q, const float * k,
                       const float * v, const float * beta, const float * decay,
                       float * state, float * delta_out, const GdnDims & d);

bool gpu_gdn_gated_rmsnorm_f32(GpuHandle * h, const float * delta_out,
                                const float * z, const float * ssm_norm,
                                float * gated, const GdnDims & d,
                                int norm_w_row_stride = 0);

// T=1 fused kernel chain.  qkvz has gdn_qkvz_width() floats; ba has 2*nv.
// conv_hist is [channels][conv_k-1], state is gdn_state_elements().
// conv_out/delta_out/gated are caller-owned scratch/output buffers.
bool gpu_gdn_step_f32(GpuHandle * h,
                      const float * qkvz, const float * ba,
                      const float * dt_bias, const float * ssm_a,
                      const float * conv_w, const float * ssm_norm,
                      float * state, float * conv_hist,
                      float * beta, float * decay, float * conv_out,
                      float * delta_out, float * gated, const GdnDims & d);

// T>1 chunk scan.  qkvz is [T][qkvz_stride], ba is [T][ba_stride].  State and
// conv history are updated in place for every token; every token's state is
// written back before the next token is enqueued.  The host only enqueues.
bool gpu_gdn_chunk_f32(GpuHandle * h,
                        const float * qkvz, int qkvz_stride,
                        const float * ba, int ba_stride,
                        const float * dt_bias, const float * ssm_a,
                        const float * conv_w, const float * ssm_norm,
                        float * state, float * conv_hist,
                        float * beta, float * decay, float * conv_out,
                        float * delta_out, float * gated,
                        int tokens, const GdnDims & d);

bool gpu_gdn_prefill_chunk_f32(GpuHandle * h,
                               const float * qkvz, int qkvz_stride,
                               const float * ba, int ba_stride,
                               const float * dt_bias, const float * ssm_a,
                               const float * conv_w, const float * ssm_norm,
                               float * state, float * conv_hist,
                               float * beta, float * decay, float * conv_out,
                               float * delta_out, float * gated,
                               int tokens, const GdnDims & d);

// Full projection + step/chunk wrapper.  All x/qkv/ba/ssm weights are device
// pointers.  The frozen gpu_matmul currently supports only m=1 quantized types;
// F32/BF16 and m>1 return false and are tracked as W1 dependencies.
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
                         float * out, const GdnDims & d);

}  // namespace si
