// Batched prefill GDN recurrence: L2-norm, delta recurrence (state kept in
// registers across all T tokens) and gated RMSNorm in 3 launches instead of
// 4*T launches, eliminating T-fold HBM state read/write traffic.  Numerics
// follow sequential single-token fast kernels.
#include "gfx906_gdn_abi.h"
#include "gfx906_vec_abi.h"
#include "mi50_card_api.h"
#include "gfx906_w3_common.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdlib>

namespace {

__device__ __forceinline__ float wave_sum64_c(float v) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

__global__ void __launch_bounds__(64) l2norm_chunk_wave_kernel(
    float * __restrict__ conv_out, int conv_stride, int heads_per_row, int n,
    float eps) {
    const int r = blockIdx.x % heads_per_row;
    const int t = blockIdx.x / heads_per_row;
    float * xr = conv_out + (size_t)t * conv_stride + (size_t)r * n;
    float sum = 0.0f;
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        if (i + 3 < n) {
            const float4 v = *reinterpret_cast<const float4 *>(xr + i);
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    const float inv = rsqrtf(wave_sum64_c(sum) + eps);
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        if (i + 3 < n) {
            float4 v = *reinterpret_cast<const float4 *>(xr + i);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            *reinterpret_cast<float4 *>(xr + i) = v;
        }
    }
}

__global__ void __launch_bounds__(256) delta_recur_chunk128_kernel(
    const float * __restrict__ conv_out, int conv_stride, int qk_total,
    const float * __restrict__ beta, const float * __restrict__ decay,
    float * __restrict__ state, float * __restrict__ delta_out,
    int n_v_heads, int n_k_heads, int v_dim, float attn_scale, int T) {
    const int lane = threadIdx.x & 63;
    const int wid = threadIdx.x >> 6;
    const int task = blockIdx.x * 4 + wid;
    const int total = n_v_heads * v_dim;
    if (task >= total) return;
    const int hv = task / v_dim;
    const int j = task - hv * v_dim;
    const int qk_head = hv % n_k_heads;
    float2 * __restrict__ row2 = reinterpret_cast<float2 *>(
        state + (static_cast<size_t>(hv) * v_dim + j) * 128);
    float2 r = row2[lane];
    const size_t v_off = (size_t)hv * v_dim + j;
    const size_t out_stride = (size_t)n_v_heads * v_dim;
    for (int t = 0; t < T; ++t) {
        const float * ct = conv_out + (size_t)t * conv_stride;
        const float2 * q2 = reinterpret_cast<const float2 *>(ct + (size_t)qk_head * 128);
        const float2 * k2 = reinterpret_cast<const float2 *>(
            ct + (size_t)qk_total + (size_t)qk_head * 128);
        const float dcy = decay[(size_t)t * n_v_heads + hv];
        const float b = beta[(size_t)t * n_v_heads + hv];
        const float vk = ct[(size_t)2 * qk_total + v_off];
        const float2 kv = k2[lane];
        const float2 qv = q2[lane];
        float2 rs = make_float2(r.x * dcy, r.y * dcy);
        const float dot = wave_sum64_c(rs.x * kv.x + rs.y * kv.y);
        const float d = (vk - dot) * b;
        rs.x += d * kv.x;
        rs.y += d * kv.y;
        r = rs;
        const float outv = wave_sum64_c(rs.x * qv.x + rs.y * qv.y) * attn_scale;
        if (lane == 0) delta_out[(size_t)t * out_stride + v_off] = outv;
    }
    row2[lane] = r;
}

__global__ void __launch_bounds__(64) gated_rmsnorm_chunk128_kernel(
    const float * __restrict__ delta, int delta_stride,
    const float * __restrict__ qkvz, int qkvz_stride, int z_off,
    const float * __restrict__ norm_w, float * __restrict__ y, float eps) {
    const int hv = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t off = (size_t)t * delta_stride + (size_t)hv * 128;
    const float2 * x2 = reinterpret_cast<const float2 *>(delta + off);
    const float2 * z2 = reinterpret_cast<const float2 *>(
        qkvz + (size_t)t * qkvz_stride + z_off + (size_t)hv * 128);
    const float2 * w2 = reinterpret_cast<const float2 *>(norm_w);
    float2 * y2 = reinterpret_cast<float2 *>(y + off);
    const float2 xv = x2[lane], zv = z2[lane], wv = w2[lane];
    const float sum = wave_sum64_c(xv.x * xv.x + xv.y * xv.y);
    const float inv = rsqrtf(sum / 128.0f + eps);
    const float y0 = xv.x * inv * wv.x * w3::sigmoid_stable_f32(zv.x);
    const float y1 = xv.y * inv * wv.y * w3::sigmoid_stable_f32(zv.y);
    y2[lane] = make_float2(y0, y1);
}

}  // namespace

extern "C" int si_hip_gfx906_gdn_prefill_chunk_f32(
    void * stream, const float * qkvz, int qkvz_stride,
    const float * ba, int ba_stride, const float * dt_bias, const float * ssm_a,
    const float * conv_w, const float * ssm_norm, float * state,
    float * conv_hist, float * beta, float * decay, float * conv_out,
    float * delta_out, float * gated, int T, int n_v_heads, int n_k_heads,
    int qk_dim, int v_dim, int conv_k, int channels, float eps,
    float attn_scale) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !qkvz || !ba || !state || !conv_out || T <= 0 ||
        n_v_heads <= 0 || n_k_heads <= 0 || qk_dim <= 0 || v_dim <= 0 ||
        n_v_heads % n_k_heads != 0 || conv_k <= 1 || channels < 2 * n_k_heads * qk_dim + n_v_heads * v_dim)
        return -1001;
    if (si_hip_gfx906_gdn_gate_f32(stream, ba, dt_bias, ssm_a, beta, decay, T,
                                   n_v_heads, ba_stride) != 0)
        return -2;
    if (si_hip_gfx906_gdn_conv1d_silu_f32(stream, qkvz, qkvz_stride, conv_w,
                                          conv_hist, conv_out, channels, T,
                                          channels, conv_k, conv_k - 1) != 0)
        return -3;

    const int qk_total = n_k_heads * qk_dim;
    const int heads_qk = 2 * n_k_heads;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const bool force_canonical = std::getenv("SI_PREFILL_GDN_CANONICAL") != nullptr;
    const bool aligned = !force_canonical && ((reinterpret_cast<uintptr_t>(qkvz) |
                           reinterpret_cast<uintptr_t>(conv_out) |
                           reinterpret_cast<uintptr_t>(state) |
                           reinterpret_cast<uintptr_t>(gated) |
                           reinterpret_cast<uintptr_t>(ssm_norm)) & 7u) == 0 &&
                         (channels & 1) == 0;

    if (qk_dim == 128 && aligned) {
        l2norm_chunk_wave_kernel<<<T * heads_qk, 64, 0, s>>>(
            conv_out, channels, heads_qk, qk_dim, eps);
    } else {
        for (int t = 0; t < T; ++t) {
            float * ct = conv_out + (size_t)t * channels;
            if (si_hip_gfx906_vec_l2norm_inplace_f32(s, ct, n_k_heads, qk_dim, eps) != 0 ||
                si_hip_gfx906_vec_l2norm_inplace_f32(s, ct + qk_total, n_k_heads, qk_dim, eps) != 0)
                return -4;
        }
    }

    if (qk_dim == 128 && v_dim == 128 && aligned) {
        const int total = n_v_heads * v_dim;
        delta_recur_chunk128_kernel<<<(total + 3) / 4, 256, 0, s>>>(
            conv_out, channels, qk_total, beta, decay, state, delta_out,
            n_v_heads, n_k_heads, v_dim, attn_scale, T);
    } else {
        for (int t = 0; t < T; ++t) {
            float * ct = conv_out + (size_t)t * channels;
            if (si_hip_gfx906_gdn_delta_f32(
                    s, ct, ct + qk_total, ct + 2 * qk_total,
                    beta + (size_t)t * n_v_heads, decay + (size_t)t * n_v_heads,
                    state, delta_out + (size_t)t * (n_v_heads * v_dim),
                    n_v_heads, n_k_heads, qk_dim, v_dim, v_dim, qk_dim,
                    attn_scale) != 0)
                return -5;
        }
    }

    if (v_dim == 128 && aligned) {
        dim3 grid((unsigned)n_v_heads, (unsigned)T);
        gated_rmsnorm_chunk128_kernel<<<grid, 64, 0, s>>>(
            delta_out, n_v_heads * v_dim, qkvz, qkvz_stride, channels,
            ssm_norm, gated, eps);
    } else {
        for (int t = 0; t < T; ++t) {
            if (si_hip_gfx906_gdn_gated_rmsnorm_f32(
                    s, delta_out + (size_t)t * (n_v_heads * v_dim),
                    qkvz + (size_t)t * qkvz_stride + channels, ssm_norm,
                    gated + (size_t)t * (n_v_heads * v_dim),
                    n_v_heads, v_dim, eps, 0) != 0)
                return -6;
        }
    }
    return hipGetLastError() == hipSuccess ? 0 : -7;
}
