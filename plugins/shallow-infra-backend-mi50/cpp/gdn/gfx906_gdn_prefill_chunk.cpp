// Batched prefill GDN recurrence: L2-norm, delta recurrence (state kept in
// registers across all T tokens) and gated RMSNorm in 3 launches instead of
// 4*T launches, eliminating T-fold HBM state read/write traffic.  Numerics
// follow sequential single-token fast kernels.
#include "gdn/gfx906_gdn_abi.h"
#include "gemm/gfx906_vec_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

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

// L2-norm q/k for qk_dim==128 in one pass and precompute <k,q> per token and
// k-head for the multi-row delta kernel.  Each 32-lane group owns one (t, head)
// pair: 128 floats per row as 32 float4 loads.  kq is written to a caller
// scratch buffer of at least T*n_k_heads floats (reuses the gated buffer before
// gated_rmsnorm overwrites it).
__global__ void __launch_bounds__(128) l2norm_qk128_kq_kernel(
    float * __restrict__ conv_out, int conv_stride, int qk_total,
    float * __restrict__ kq, int n_k_heads, int T, float eps,
    const float * __restrict__ ba, int ba_stride,
    const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
    float * __restrict__ beta, float * __restrict__ decay, int n_v_heads) {
    const int lane = threadIdx.x & 31;
    const int grp = (blockIdx.x << 2) + (threadIdx.x >> 5);
    const int total = T * n_k_heads;
    if (grp >= total) return;
    const int t = grp / n_k_heads;
    const int h = grp - t * n_k_heads;
    float * ct = conv_out + static_cast<size_t>(t) * conv_stride;
    float4 * qrow = reinterpret_cast<float4 *>(ct + static_cast<size_t>(h) * 128);
    float4 * krow = reinterpret_cast<float4 *>(
        ct + qk_total + static_cast<size_t>(h) * 128);
    const float4 qv = qrow[lane];
    const float4 kv = krow[lane];
    float sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    float sk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
    float sqk = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sq += __shfl_xor(sq, o, 32);
        sk += __shfl_xor(sk, o, 32);
        sqk += __shfl_xor(sqk, o, 32);
    }
    const float invq = rsqrtf(sq + eps);
    const float invk = rsqrtf(sk + eps);
    qrow[lane] = make_float4(qv.x * invq, qv.y * invq, qv.z * invq, qv.w * invq);
    krow[lane] = make_float4(kv.x * invk, kv.y * invk, kv.z * invk, kv.w * invk);
    if (lane == 0)
        kq[static_cast<size_t>(grp)] = sqk * invq * invk;
    if (h == 0) {
        const float * bar = ba + static_cast<size_t>(t) * ba_stride;
        for (int hv = lane; hv < n_v_heads; hv += 32) {
            const float b = w3::sigmoid_stable_f32(bar[hv]);
            const float alpha =
                w3::softplus_stable_f32(bar[n_v_heads + hv] + dt_bias[hv]) *
                ssm_a[hv];
            beta[static_cast<size_t>(t) * n_v_heads + hv] = b;
            decay[static_cast<size_t>(t) * n_v_heads + hv] = expf(alpha);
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

// Multi-row-per-warp delta recurrence for qk_dim==v_dim==128.
// Each row's 128 state columns are split across kLanes lanes (kElems
// contiguous f32 per lane, float4-vectorized). A warp holds 64/kLanes rows
// (one row per lane group), so one shuffle stream reduces all rows of the warp
// in parallel and log2(kLanes) butterfly steps replace the 6-step wave-wide
// reduction. All rows of a warp share the same v-head, so q/k loads are reused
// across the warp's rows. Using r_t = decay_t*r_{t-1} + d_t*k_t:
//   out_t = <r_t, q_t> = <decay_t*r_{t-1}, q_t> + d_t * <k_t, q_t>
// where <k_t, q_t> is precomputed by l2norm_qk128_kq_kernel.  Both dot
// products depend only on the scaled pre-update state, so their 4-step
// butterfly reductions interleave and the output no longer sits on the
// token-to-token dependency chain.  State is loaded once and stored once; q/k
// loads are shared across the warp's rows.
template <int kLanes, int kRPW>
__global__ void __launch_bounds__(64) delta_recur_chunk128_pipe_kernel(
    const float * __restrict__ conv_out, int conv_stride, int qk_total,
    const float * __restrict__ beta, const float * __restrict__ decay,
    const float * __restrict__ kq, int n_k_heads,
    float * __restrict__ state, float * __restrict__ delta_out,
    int n_v_heads, float attn_scale, int T) {
    constexpr int kRows = 64 / kLanes;
    constexpr int kElems = 128 / kLanes;
    constexpr int kVec = kElems / 4;
    constexpr int kRowsW = kRows * kRPW;
    const int lane = threadIdx.x & 63;
    const int warps_per_head = 128 / kRowsW;
    const int task = static_cast<int>(blockIdx.x);
    const int total_warps = n_v_heads * warps_per_head;
    if (task >= total_warps) return;
    const int hv = task / warps_per_head;
    const int jb = (task - hv * warps_per_head) * kRowsW;
    const int g = lane / kLanes;
    const int s = lane - g * kLanes;
    const int qk_head = hv % n_k_heads;
    const int col = s * kElems;
    float4 * row4[kRPW];
    float4 rv[kRPW][kVec];
    #pragma unroll
    for (int r = 0; r < kRPW; ++r) {
        row4[r] = reinterpret_cast<float4 *>(
            state + (static_cast<size_t>(hv) * 128 + jb + r * kRows + g) * 128);
        #pragma unroll
        for (int i = 0; i < kVec; ++i) rv[r][i] = row4[r][s * kVec + i];
    }
    const size_t out_stride = static_cast<size_t>(n_v_heads) * 128;
    const size_t v_off = static_cast<size_t>(hv) * 128 + jb + g;
    const float * qp = conv_out + static_cast<size_t>(qk_head) * 128 + col;
    const float * kp = qp + qk_total;
    const float * vp = conv_out + static_cast<size_t>(2) * qk_total + v_off;
    const float * bp = beta + hv;
    const float * dp = decay + hv;
    const float * kqp = kq + qk_head;
    float * op = delta_out + v_off;
    for (int t = 0; t < T; ++t) {
        const float4 * q4 = reinterpret_cast<const float4 *>(qp);
        const float4 * k4 = reinterpret_cast<const float4 *>(kp);
        float4 kv[kVec];
        float4 qv[kVec];
        #pragma unroll
        for (int i = 0; i < kVec; ++i) {
            kv[i] = k4[i];
            qv[i] = q4[i];
        }
        const float dcy = *dp;
        const float b = *bp;
        float vk[kRPW];
        #pragma unroll
        for (int r = 0; r < kRPW; ++r) vk[r] = vp[r * kRows];
        const float kqdot = *kqp;
        float dotk[kRPW], dotq[kRPW];
        #pragma unroll
        for (int r = 0; r < kRPW; ++r) {
            float pd0 = 0.0f, pd1 = 0.0f, po0 = 0.0f, po1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < kVec; ++i) {
                rv[r][i].x *= dcy; rv[r][i].y *= dcy;
                rv[r][i].z *= dcy; rv[r][i].w *= dcy;
                pd0 = fmaf(rv[r][i].x, kv[i].x, pd0);
                pd1 = fmaf(rv[r][i].y, kv[i].y, pd1);
                pd0 = fmaf(rv[r][i].z, kv[i].z, pd0);
                pd1 = fmaf(rv[r][i].w, kv[i].w, pd1);
                po0 = fmaf(rv[r][i].x, qv[i].x, po0);
                po1 = fmaf(rv[r][i].y, qv[i].y, po1);
                po0 = fmaf(rv[r][i].z, qv[i].z, po0);
                po1 = fmaf(rv[r][i].w, qv[i].w, po1);
            }
            dotk[r] = pd0 + pd1;
            dotq[r] = po0 + po1;
        }
        #pragma unroll
        for (int o = kLanes / 2; o > 0; o >>= 1) {
            #pragma unroll
            for (int r = 0; r < kRPW; ++r) {
                dotk[r] += __shfl_xor(dotk[r], o, kLanes);
                dotq[r] += __shfl_xor(dotq[r], o, kLanes);
            }
        }
        float dlt[kRPW];
        #pragma unroll
        for (int r = 0; r < kRPW; ++r) {
            dlt[r] = (vk[r] - dotk[r]) * b;
            const float outv = (dotq[r] + dlt[r] * kqdot) * attn_scale;
            if (s == 0) op[r * kRows] = outv;
        }
        #pragma unroll
        for (int r = 0; r < kRPW; ++r)
            #pragma unroll
            for (int i = 0; i < kVec; ++i) {
                rv[r][i].x = fmaf(dlt[r], kv[i].x, rv[r][i].x);
                rv[r][i].y = fmaf(dlt[r], kv[i].y, rv[r][i].y);
                rv[r][i].z = fmaf(dlt[r], kv[i].z, rv[r][i].z);
                rv[r][i].w = fmaf(dlt[r], kv[i].w, rv[r][i].w);
            }
        qp += conv_stride;
        kp += conv_stride;
        vp += conv_stride;
        bp += n_v_heads;
        dp += n_v_heads;
        kqp += n_k_heads;
        op += out_stride;
    }
    #pragma unroll
    for (int r = 0; r < kRPW; ++r)
        #pragma unroll
        for (int i = 0; i < kVec; ++i) row4[r][s * kVec + i] = rv[r][i];
}

// Fused fast-path front end: conv1d+SiLU + history + q/k L2-norm + kq +
// gate for qk_dim==v_dim==128.  Block layout mirrors the separate conv and
// l2norm kernels so results are bit-identical:
//   * grid.x < n_k_heads: one block owns q head h and k head h (256 channels)
//     for 8 tokens; silu(conv) values are staged in shared memory and then
//     8 token groups of 32 lanes run the exact l2norm_qk butterfly.
//   * remaining grid.x: 256-channel v tiles (conv+SiLU+history only).
//   * block h==0/y==0 also computes gate beta/decay and history updates.
__global__ void __launch_bounds__(256) gdn_conv_l2norm_fused_kernel(
    const float * __restrict__ x, int x_row_stride,
    const float * __restrict__ conv_w, float * __restrict__ hist,
    const float * __restrict__ ba, int ba_stride,
    const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
    float * __restrict__ conv_out, int out_row_stride,
    float * __restrict__ kq, float * __restrict__ beta,
    float * __restrict__ decay, int T, int n_v_heads, int n_k_heads,
    int channels, float eps) {
    constexpr int kToks = 8;
    const int qk_total = n_k_heads * 128;
    const int tid = static_cast<int>(threadIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * kToks;
    const bool is_qk = static_cast<int>(blockIdx.x) < n_k_heads;
    const int ch = is_qk
        ? ((tid < 128) ? static_cast<int>(blockIdx.x) * 128 + tid
                       : qk_total + static_cast<int>(blockIdx.x) * 128 +
                             (tid - 128))
        : 2 * qk_total + (static_cast<int>(blockIdx.x) - n_k_heads) * 256 + tid;
    const bool active = is_qk || (ch < channels);
    float cv[kToks];
#pragma unroll
    for (int j = 0; j < kToks; ++j) cv[j] = 0.0f;
    float ho0 = 0.0f, ho1 = 0.0f, ho2 = 0.0f;
    if (active) {
        if (blockIdx.y == 0) {
            const float * h = hist + static_cast<size_t>(ch) * 3;
            ho0 = h[0]; ho1 = h[1]; ho2 = h[2];
        }
        const float * w = conv_w + static_cast<size_t>(ch) * 4;
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        float buf[kToks + 3];
        if (t0 >= 3 && t0 + kToks <= T) {
#pragma unroll
            for (int i = 0; i < kToks + 3; ++i)
                buf[i] = x[static_cast<size_t>(t0 - 3 + i) * x_row_stride + ch];
        } else if (t0 >= 3) {
#pragma unroll
            for (int i = 0; i < kToks + 3; ++i) {
                const int ti = t0 - 3 + i;
                buf[i] = (ti < T)
                    ? x[static_cast<size_t>(ti) * x_row_stride + ch] : 0.0f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < kToks + 3; ++i) {
                const int ti = t0 - 3 + i;
                if (ti < 0)
                    buf[i] = ti == -3 ? ho0 : (ti == -2 ? ho1 : ho2);
                else if (ti < T)
                    buf[i] = x[static_cast<size_t>(ti) * x_row_stride + ch];
                else
                    buf[i] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < kToks; ++j) {
            const int t = t0 + j;
            if (t < T) {
                const float y = w0 * buf[j] + w1 * buf[j + 1] +
                                w2 * buf[j + 2] + w3 * buf[j + 3];
                cv[j] = w3::silu_stable_f32(y);
            }
        }
        if (blockIdx.y == 0) {
            float * h = hist + static_cast<size_t>(ch) * 3;
            if (T >= 3) {
                h[0] = x[static_cast<size_t>(T - 3) * x_row_stride + ch];
                h[1] = x[static_cast<size_t>(T - 2) * x_row_stride + ch];
                h[2] = x[static_cast<size_t>(T - 1) * x_row_stride + ch];
            } else if (T == 2) {
                h[0] = ho2;
                h[1] = x[ch];
                h[2] = x[static_cast<size_t>(x_row_stride) + ch];
            } else {
                h[0] = ho1;
                h[1] = ho2;
                h[2] = x[ch];
            }
        }
    }
    if (!is_qk) {
        if (active) {
#pragma unroll
            for (int j = 0; j < kToks; ++j) {
                const int t = t0 + j;
                if (t < T)
                    conv_out[static_cast<size_t>(t) * out_row_stride + ch] = cv[j];
            }
        }
        return;
    }
    __shared__ __align__(16) float s_q[kToks][128];
    __shared__ __align__(16) float s_k[kToks][128];
    if (tid < 128) {
#pragma unroll
        for (int j = 0; j < kToks; ++j) s_q[j][tid] = cv[j];
    } else {
#pragma unroll
        for (int j = 0; j < kToks; ++j) s_k[j][tid - 128] = cv[j];
    }
    __syncthreads();
    const int j = tid >> 5;
    const int lane = tid & 31;
    const int t = t0 + j;
    if (t < T) {
        const int h = static_cast<int>(blockIdx.x);
        const float4 qv = reinterpret_cast<const float4 *>(s_q[j])[lane];
        const float4 kv = reinterpret_cast<const float4 *>(s_k[j])[lane];
        float sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float sk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        float sqk = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor(sq, o, 32);
            sk += __shfl_xor(sk, o, 32);
            sqk += __shfl_xor(sqk, o, 32);
        }
        const float invq = rsqrtf(sq + eps);
        const float invk = rsqrtf(sk + eps);
        float4 * qrow = reinterpret_cast<float4 *>(
            conv_out + static_cast<size_t>(t) * out_row_stride +
            static_cast<size_t>(h) * 128);
        float4 * krow = reinterpret_cast<float4 *>(
            conv_out + static_cast<size_t>(t) * out_row_stride + qk_total +
            static_cast<size_t>(h) * 128);
        qrow[lane] = make_float4(qv.x * invq, qv.y * invq, qv.z * invq, qv.w * invq);
        krow[lane] = make_float4(kv.x * invk, kv.y * invk, kv.z * invk, kv.w * invk);
        if (lane == 0)
            kq[static_cast<size_t>(t) * n_k_heads + h] = sqk * invq * invk;
    }
    if (blockIdx.x == 0) {
        const int nent = kToks * n_v_heads;
        for (int idx = tid; idx < nent; idx += 256) {
            const int jj = idx / n_v_heads;
            const int hv = idx - jj * n_v_heads;
            const int tt = t0 + jj;
            if (tt < T) {
                const float * bar = ba + static_cast<size_t>(tt) * ba_stride;
                const float b = w3::sigmoid_stable_f32(bar[hv]);
                const float alpha =
                    w3::softplus_stable_f32(bar[n_v_heads + hv] + dt_bias[hv]) *
                    ssm_a[hv];
                beta[static_cast<size_t>(tt) * n_v_heads + hv] = b;
                decay[static_cast<size_t>(tt) * n_v_heads + hv] = expf(alpha);
            }
        }
    }
}

__global__ void __launch_bounds__(256) gated_rmsnorm_chunk128_kernel(
    const float * __restrict__ delta, int delta_stride,
    const float * __restrict__ qkvz, int qkvz_stride, int z_off,
    const float * __restrict__ norm_w, float * __restrict__ y, float eps,
    int total_rows) {
    const int wid = static_cast<int>(threadIdx.x) >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int row = static_cast<int>(blockIdx.x) * 4 + wid;
    if (row >= total_rows) return;
    const int nvh = delta_stride >> 7;
    const int t = row / nvh;
    const int hv = row - t * nvh;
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
    const bool aligned16 = aligned &&
        ((reinterpret_cast<uintptr_t>(conv_out) |
          reinterpret_cast<uintptr_t>(state) |
          reinterpret_cast<uintptr_t>(delta_out)) & 15u) == 0 &&
        (channels & 3) == 0;
    const bool fast_chunk = qk_dim == 128 && v_dim == 128 && aligned16 &&
                            static_cast<size_t>(T) * n_k_heads <=
                                static_cast<size_t>(T) * n_v_heads * v_dim;
    if (fast_chunk) {
        const int vchan = n_v_heads * v_dim;
        const int vblocks = (vchan + 255) / 256;
        const dim3 grid(static_cast<unsigned>(n_k_heads + vblocks),
                        static_cast<unsigned>((T + 7) / 8));
        gdn_conv_l2norm_fused_kernel<<<grid, 256, 0, s>>>(
            qkvz, qkvz_stride, conv_w, conv_hist, ba, ba_stride, dt_bias,
            ssm_a, conv_out, channels, gated, beta, decay, T, n_v_heads,
            n_k_heads, channels, eps);
    } else if (si_hip_gfx906_gdn_gate_f32(
                   stream, ba, dt_bias, ssm_a, beta, decay, T, n_v_heads,
                   ba_stride) != 0) {
        return -2;
    } else if (si_hip_gfx906_gdn_conv1d_silu_f32(
                   stream, qkvz, qkvz_stride, conv_w, conv_hist, conv_out,
                   channels, T, channels, conv_k, conv_k - 1) != 0) {
        return -3;
    } else if (qk_dim == 128 && aligned) {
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

    if (fast_chunk) {
        constexpr int kLanes = 16;
        static const bool fallback_rpw1 = [] {
            const char * e = std::getenv("SI_PREFILL_GDN_PIPE");
            return e && e[0] == '0';
        }();
        if (fallback_rpw1) {
            const int total_warps = n_v_heads * (v_dim / (64 / kLanes));
            delta_recur_chunk128_pipe_kernel<kLanes, 1>
                <<<total_warps, 64, 0, s>>>(
                    conv_out, channels, qk_total, beta, decay, gated, n_k_heads,
                    state, delta_out, n_v_heads, attn_scale, T);
        } else {
            constexpr int kRPW = 2;
            const int total_warps = n_v_heads * (v_dim / ((64 / kLanes) * kRPW));
            delta_recur_chunk128_pipe_kernel<kLanes, kRPW>
                <<<total_warps, 64, 0, s>>>(
                    conv_out, channels, qk_total, beta, decay, gated, n_k_heads,
                    state, delta_out, n_v_heads, attn_scale, T);
        }
    } else if (qk_dim == 128 && v_dim == 128 && aligned) {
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
        const int rows = T * n_v_heads;
        const unsigned g = static_cast<unsigned>((rows + 3) / 4);
        gated_rmsnorm_chunk128_kernel<<<g, 256, 0, s>>>(
            delta_out, n_v_heads * v_dim, qkvz, qkvz_stride, channels,
            ssm_norm, gated, eps, rows);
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
