#include "core/gfx906_memory_abi.h"
#include "gpu/gpu_vec.hpp"
#include <cstdlib>

#include "gemm/gfx906_vec_abi.h"
#include "gemm/gfx906_hc_abi.h"
#include "gemm/gfx906_prefill_gemm_opt.h"
#include "gemm/gfx906_prefill_f16_direct.h"
#include "core/gfx906_mtp_fast_abi.h"

extern "C" int si_hip_gfx906_moe_route_broadcast(
    void * stream, int32_t * token_experts, float * token_weights,
    int topk, int M);
extern "C" int si_hip_gfx906_vec_argmax_f32_chunked(
    void * stream, const float * x, int32_t * out_idx, int rows, int n);
extern "C" int si_hip_gfx906_vec_mtp_pack_eh_batch_f32(
    void * stream, const float * en, const float * hn, float * eh, int n,
    int hc, int hidden);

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
    if (n >= 8192 && rows * 64 <= 524288 &&
        si_hip_gfx906_vec_argmax_f32_chunked(
            gpu_compute_stream(h), x, out_idx, rows, n) == 0)
        return true;
    return ok(si_hip_gfx906_vec_argmax_f32(
        gpu_compute_stream(h), x, out_idx, rows, n));
}

bool gpu_copy_f32(GpuHandle * h, const float * src, float * dst, int n) {
    if (!h || !src || !dst || n <= 0) return false;
    return ok(si_hip_gfx906_vec_copy_f32(gpu_compute_stream(h), src, dst, n));
}

bool gpu_mtp_pack_eh_f32(GpuHandle * h, const float * e_norm,
                         const float * h_norm, float * eh, int hc, int hidden) {
    if (!h || !e_norm || !h_norm || !eh || hc <= 0 || hidden <= 0) return false;
    return ok(si_hip_gfx906_vec_mtp_pack_eh_f32(
        gpu_compute_stream(h), e_norm, h_norm, eh, hc, hidden));
}

bool gpu_mtp_pack_eh_batch_f32(GpuHandle * h, const float * en,
                               const float * hn, float * eh, int n, int hc,
                               int hidden) {
    if (!h || !en || !hn || !eh || n <= 0 || hc <= 0 || hidden <= 0)
        return false;
    return ok(si_hip_gfx906_vec_mtp_pack_eh_batch_f32(
        gpu_compute_stream(h), en, hn, eh, n, hc, hidden));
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

bool gpu_prefill_hc_norm_batch_f32(GpuHandle * h, const float * res,
                                   const float * norm_w, float * xn,
                                   int m, int hc, int hidden, float eps) {
    if (!h || !res || !norm_w || !xn || m <= 0 || hc <= 0 || hidden <= 0) return false;
    return ok(si_hip_gfx906_prefill_hc_norm_batch_f32(
        gpu_compute_stream(h), res, norm_w, xn, m, hc, hidden, eps));
}

bool gpu_prefill_hc_prepare_batch_f32(GpuHandle * h, const float * li,
                                      float * lo, float * inject, int m,
                                      int low_rank, int hc,
                                      bool has_down_inject) {
    if (!h || !li || !lo || m <= 0 || low_rank <= 0 || hc <= 0) return false;
    return ok(si_hip_gfx906_prefill_hc_prepare_batch_f32(
        gpu_compute_stream(h), li, lo, inject, m, low_rank, hc,
        1.0f / static_cast<float>(hc), has_down_inject ? 1 : 0));
}

bool gpu_prefill_hc_combine_norm_batch_f32(
    GpuHandle * h, float * res, const float * block, const float * inject,
    const float * norm_w, float * xn, int m, int hc, int hidden, float eps) {
    if (!h || !res || !block || !inject || !norm_w || !xn || m <= 0 || hc <= 0 ||
        hidden <= 0)
        return false;
    return ok(si_hip_gfx906_prefill_hc_combine_norm_batch_f32(
        gpu_compute_stream(h), res, block, inject, norm_w, xn, m, hc, hidden,
        eps));
}

bool gpu_prefill_hc_mix_batch_f32(GpuHandle * h, const float * xn,
                                  const float * gate, float * mixed,
                                  int m, int hc, int hidden) {
    if (!h || !xn || !gate || !mixed || m <= 0 || hc <= 0 || hidden <= 0) return false;
    return ok(si_hip_gfx906_prefill_hc_mix_batch_f32(
        gpu_compute_stream(h), xn, gate, mixed, m, hc, hidden));
}

bool gpu_prefill_hc_combine_batch_f32(GpuHandle * h, float * res,
                                      const float * block,
                                      const float * inject,
                                      int m, int hc, int hidden) {
    if (!h || !res || !block || !inject || m <= 0 || hc <= 0 || hidden <= 0) return false;
    return ok(si_hip_gfx906_prefill_hc_combine_batch_f32(
        gpu_compute_stream(h), res, block, inject, m, hc, hidden));
}

bool gpu_prefill_prob_mean_update_f32(GpuHandle * h, const float * rows,
                                      float * state, int m, int n,
                                      int start_count) {
    if (!h || !rows || !state || m <= 0 || n <= 0 || start_count < 0) return false;
    return ok(si_hip_gfx906_prefill_prob_mean_update_f32(
        gpu_compute_stream(h), rows, state, m, n, start_count));
}

bool gpu_prefill_mean_rows_f32(GpuHandle * h, const float * src, float * dst,
                              int m, int n) {
    if (!h || !src || !dst || m <= 0 || n <= 0) return false;
    return ok(si_hip_gfx906_prefill_mean_rows_f32(
        gpu_compute_stream(h), src, dst, m, n));
}

bool gpu_prefill_expand_hc_f32(GpuHandle * h, const float * emb, float * res,
                              int m, int hidden, int hc) {
    if (!h || !emb || !res || m <= 0 || hidden <= 0 || hc <= 0) return false;
    return ok(si_hip_gfx906_prefill_expand_hc_f32(
        gpu_compute_stream(h), emb, res, m, hidden, hc));
}



bool gpu_prefill_shared_gate_up_f32(GpuHandle * h, const float * x,
                                    const void * gate_w, const void * up_w,
                                    float * hidden_ff, float * ws,
                                    size_t ws_floats, int hidden, int ff, int m) {
    if (!h || !x || !gate_w || !up_w || !hidden_ff || hidden <= 0 || ff <= 0 ||
        m <= 0 || (hidden & 31) != 0 || (ff & 31) != 0)
        return false;
    const size_t row_bytes = static_cast<size_t>(hidden / 32) * 34;
    return ok(si_hip_gfx906_prefill_shared_gate_up_f32(
        gpu_compute_stream(h), x, gate_w, up_w, hidden_ff, ws, ws_floats,
        hidden, ff, m, row_bytes));
}

bool gpu_prefill_shared_down_f32(GpuHandle * h, const void * down_w,
                                 const float * hidden_ff, float * out,
                                 float * ws, size_t ws_floats, int hidden,
                                 int ff, int m) {
    if (!h || !down_w || !hidden_ff || !out || hidden <= 0 || ff <= 0 ||
        m <= 0 || (ff & 31) != 0)
        return false;
    const size_t row_bytes = static_cast<size_t>(ff / 32) * 34;
    return ok(si_hip_gfx906_prefill_shared_down_f32(
        gpu_compute_stream(h), down_w, hidden_ff, out, ws, ws_floats, hidden,
        ff, m, row_bytes));
}


bool gpu_prefill_gemm_q8(GpuHandle * h, const void * w_dev, const float * x,
                         float * y, float * ws, size_t ws_floats,
                         int rows, int cols, int m) {
    if (!h || !w_dev || !x || !y || m <= 1) return false;
    static const bool gemm_on = [] {
        const char * e = std::getenv("SI_PREFILL_GEMM");
        return !(e && e[0] == '0');
    }();
    if (!gemm_on)
        return gpu_matmul(h, w_dev, 8, rows, cols, m, x, y);
    return ok(si_hip_gfx906_prefill_gemm_ws_on_stream(
        gpu_compute_stream(h), w_dev, x, y, ws, ws_floats, rows, cols, m,
        static_cast<size_t>(cols / 32) * 34));
}

bool gpu_seed_f16_gemm(GpuHandle * h, const void * w_f16_dev, const float * x,
                       float * y, int rows, int cols, int m) {
    if (!h || !w_f16_dev || !x || !y || rows <= 0 || cols <= 0 || m <= 0 ||
        (cols & 31) != 0)
        return false;
    return ok(si_hip_gfx906_prefill_f16_direct_gemm_on_stream(
        gpu_compute_stream(h), w_f16_dev, x, y, rows, cols, m,
        static_cast<size_t>(cols) * 2));
}

bool gpu_moe_route_broadcast(GpuHandle * h, int32_t * token_experts,
                             float * token_weights, int topk, int m) {
    if (!h || !token_experts || !token_weights || topk <= 0 || m < 2)
        return false;
    return si_hip_gfx906_moe_route_broadcast(
               gpu_compute_stream(h), token_experts, token_weights, topk, m) == 0;
}

}  // namespace si

namespace si {
bool gpu_h2d_on_compute_async(GpuHandle * h, void * dst_dev, const void * src_host, size_t bytes) {
    if (!h || !dst_dev || !src_host || bytes == 0) return false;
    return si_hip_gfx906_mem_h2d(dst_dev, src_host, bytes, gpu_compute_stream(h)) == 0;
}
}  // namespace si
