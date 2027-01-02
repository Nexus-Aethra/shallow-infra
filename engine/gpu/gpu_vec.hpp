// W3 device-pointer vector and hyper-connection (HC) ops.
//
// All functions enqueue work on gpu_compute_stream(h), accept device pointers,
// and never perform host synchronization or implicit H2D/D2H copies.  Shapes
// and strides are runtime values.  Unless noted, f32 tensors are row-major.
#pragma once

#include "gpu/gpu.hpp"

#include <cstdint>
#include <cstddef>

namespace si {

struct HcDims {
    int count = 0;       // number of HC streams, C
    int hidden = 0;      // width of one stream, D
    int low_rank = 0;    // HC bottleneck rank, L
    float eps = 1e-6f;
};

// y[row,:] = rmsnorm(x[row,:]) * w.  w may be null (unweighted).
// w_row_stride == 0: shared [n] weight; otherwise [rows][w_row_stride].
bool gpu_rmsnorm_f32(GpuHandle * h, const float * x, const float * w, float * y,
                     int rows, int n, float eps, int w_row_stride = 0);

// In-place row-wise L2 normalization.
bool gpu_l2norm_inplace_f32(GpuHandle * h, float * x, int rows, int n, float eps);

// out[i] = silu(gate[i]) * up[i].
bool gpu_swiglu_f32(GpuHandle * h, const float * gate, const float * up,
                    float * out, int n);

// Per-head gated RMSNorm.  w_row_stride == 0 means shared [head_dim].
bool gpu_gated_rmsnorm_f32(GpuHandle * h, const float * x, const float * z,
                           const float * w, float * y, int heads, int head_dim,
                           float eps, int w_row_stride = 0);

// Partial NeoX RoPE on [rows][heads][head_dim].  pos_dev may be null for
// contiguous positions pos_base + row; otherwise it holds one int32 per row.
bool gpu_rope_partial_f32(GpuHandle * h, float * x, const int32_t * pos_dev,
                          int pos_base, int rows, int heads, int head_dim,
                          int rope_dim, float freq_base);

// out = a + b elementwise.
bool gpu_residual_add_f32(GpuHandle * h, float * out, const float * a,
                          const float * b, int n);

// Asynchronously zero n floats.
bool gpu_fill_zero_f32(GpuHandle * h, float * x, int n);

// Device argmax: out_idx[row] is the smallest max index.  No host read.
bool gpu_argmax_f32(GpuHandle * h, const float * x, int32_t * out_idx,
                    int rows, int n);

// Async float copy src -> dst on the compute stream (device or mapped-host
// pointers; both are device-addressable).
bool gpu_copy_f32(GpuHandle * h, const float * src, float * dst, int n);

// MTP eh_prepare pack: eh[c*2*hidden..] = [e_norm, h_norm[c*hidden..]].
// e_norm may be a mapped-host pointer.
bool gpu_mtp_pack_eh_f32(GpuHandle * h, const float * e_norm,
                         const float * h_norm, float * eh, int hc, int hidden);

// Batched MTP seed pack: eh[(i*hc+c)*2*hidden..] = [en[i], hn[i*hc+c]].
bool gpu_mtp_pack_eh_batch_f32(GpuHandle * h, const float * en,
                               const float * hn, float * eh, int n, int hc,
                               int hidden);

// ---------------------------------------------------------------------------
// HC stages
// ---------------------------------------------------------------------------

// xn[c*D+d] = RMSNorm(res[c*D+d], norm_w[c*D+d]).
bool gpu_hc_norm_f32(GpuHandle * h, const float * res, const float * norm_w,
                     float * xn, const HcDims & dims);

// Device-only HC preparation after the down/head_down projection.
// has_down_inject != 0: li has L+C values and inject receives the last C.
// has_down_inject == 0: li has L values; inject is zeroed if non-null.
bool gpu_hc_prepare_f32(GpuHandle * h, const float * li, float * lo,
                        float * inject, const HcDims & dims,
                        bool has_down_inject);

// mixed[d] = mean_c(xn[c*D+d] * sigmoid(gate[c*D+d])).
bool gpu_hc_mix_from_gate_f32(GpuHandle * h, const float * xn,
                              const float * gate, float * mixed,
                              const HcDims & dims);

// res[c*D+d] += block[d] * 2*sigmoid(inject[c]).
bool gpu_hc_combine_f32(GpuHandle * h, float * res, const float * block,
                        const float * inject, const HcDims & dims);

// Batch-prefill multi-token HC helpers (x/m rows of shape [m][...]).
// All asynchronous on gpu_compute_stream(h), no host sync.
bool gpu_prefill_hc_norm_batch_f32(GpuHandle * h, const float * res,
                                   const float * norm_w, float * xn,
                                   int m, int hc, int hidden, float eps);
bool gpu_prefill_hc_prepare_batch_f32(GpuHandle * h, const float * li,
                                      float * lo, float * inject, int m,
                                      int low_rank, int hc,
                                      bool has_down_inject);
bool gpu_prefill_hc_mix_batch_f32(GpuHandle * h, const float * xn,
                                  const float * gate, float * mixed,
                                  int m, int hc, int hidden);
bool gpu_prefill_hc_combine_batch_f32(GpuHandle * h, float * res,
                                      const float * block,
                                      const float * inject,
                                      int m, int hc, int hidden);
bool gpu_prefill_hc_combine_norm_batch_f32(
    GpuHandle * h, float * res, const float * block, const float * inject,
    const float * norm_w, float * xn, int m, int hc, int hidden, float eps);
bool gpu_prefill_mean_rows_f32(GpuHandle * h, const float * src, float * dst,
                              int m, int n);
bool gpu_prefill_prob_mean_update_f32(GpuHandle * h, const float * rows,
                                      float * state, int m, int n,
                                      int start_count);
bool gpu_prefill_expand_hc_f32(GpuHandle * h, const float * emb, float * res,
                              int m, int hidden, int hc);

// Full HC mix with matmuls issued through the frozen gpu_matmul interface.
//
// down_inject_weight: [L+C][C*D] if has_down_inject, otherwise head_down is
// [L][C*D].  up_weight is [C*D][L].  Weight type uses si::GgufType numeric
// values (F32=0, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, BF16=30).
//
// Device scratch: xn[C*D], li[L+C], lo[L], gate[C*D], inject[C].
// Current W1 scaffold only implements m=1 quantized gpu_matmul; F32/BF16 and
// m>1 return false until W1 lands that support.  The device stages above are
// independently testable with precomputed projections.
bool gpu_hc_mix_f32(GpuHandle * h,
                    const float * res, const float * hc_norm_w,
                    const void * down_weight, int down_weight_type,
                    bool has_down_inject,
                    const void * up_weight, int up_weight_type,
                    float * xn, float * li, float * lo, float * gate,
                    float * inject, float * mixed, const HcDims & dims);


// Batch-prefill Q8_0 weight-reuse GEMM (m > 1).  Optional caller workspace ws
// enables deterministic split-K on narrow-row shapes without extra host sync.
// Falls back or returns false cleanly on unsupported shape/type.
bool gpu_prefill_shared_gate_up_f32(GpuHandle * h, const float * x,
                                    const void * gate_w, const void * up_w,
                                    float * hidden_ff, float * ws,
                                    size_t ws_floats, int hidden, int ff, int m);
bool gpu_prefill_shared_down_f32(GpuHandle * h, const void * down_w,
                                 const float * hidden_ff, float * out,
                                 float * ws, size_t ws_floats, int hidden,
                                 int ff, int m);
bool gpu_prefill_gemm_q8(GpuHandle * h, const void * w_dev, const float * x,
                         float * y, float * ws, size_t ws_floats,
                         int rows, int cols, int m);
bool gpu_seed_f16_gemm(GpuHandle * h, const void * w_f16_dev, const float * x,
                       float * y, int rows, int cols, int m);
bool gpu_moe_route_broadcast(GpuHandle * h, int32_t * token_experts,
                             float * token_weights, int topk, int m);

}  // namespace si

namespace si { bool gpu_h2d_on_compute_async(GpuHandle * h, void * dst_dev, const void * src_host, size_t bytes); }
