#include "gdn/gfx906_gdn_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdlib>

namespace {

__global__ void gdn_gate_f32_kernel(
    const float * __restrict__ ba, const float * __restrict__ dt_bias,
    const float * __restrict__ ssm_a, float * __restrict__ beta,
    float * __restrict__ decay, int n_v_heads, int ba_row_stride) {
    const int row = blockIdx.x;
    const int h = threadIdx.x;
    if (h >= n_v_heads) return;
    const float * bar = ba + static_cast<size_t>(row) * ba_row_stride;
    const float b = w3::sigmoid_stable_f32(bar[h]);
    const float alpha = w3::softplus_stable_f32(bar[n_v_heads + h] + dt_bias[h]) * ssm_a[h];
    beta[static_cast<size_t>(row) * n_v_heads + h] = b;
    decay[static_cast<size_t>(row) * n_v_heads + h] = expf(alpha);
}

__global__ void gdn_conv1d_silu_f32_kernel(
    const float * __restrict__ x, int x_row_stride,
    const float * __restrict__ conv_w,
    float * __restrict__ hist, float * __restrict__ out, int out_row_stride,
    int T, int channels, int conv_k, int hist_len) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float * h = hist + static_cast<size_t>(ch) * hist_len;
    const float * w = conv_w + static_cast<size_t>(ch) * conv_k;
    for (int t = 0; t < T; ++t) {
        const float cur = x[static_cast<size_t>(t) * x_row_stride + ch];
        float y = w[conv_k - 1] * cur;
        for (int k = 0; k + 1 < conv_k; ++k) y += w[k] * h[k];
        for (int i = 0; i + 1 < hist_len; ++i) h[i] = h[i + 1];
        if (hist_len > 0) h[hist_len - 1] = cur;
        out[static_cast<size_t>(t) * out_row_stride + ch] = w3::silu_stable_f32(y);
    }
}

// Parallel depthwise conv1d + SiLU specialized for conv_k == 4 (hist_len == 3).
// The convolution is causal but not recurrent: each output token only depends
// on x[t-3..t] (negative indices come from the incoming history), so tokens
// are distributed across blocks and each thread computes kToks consecutive
// tokens of one channel reusing the overlapping input window.  A tiny second
// kernel commits the trailing history after the conv has finished reading it.
template <int kToks>
__global__ void gdn_conv1d4_silu_par_kernel(
    const float * __restrict__ x, int x_row_stride,
    const float * __restrict__ conv_w,
    float * __restrict__ hist, float * __restrict__ out,
    int out_row_stride, int T, int channels) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    const int t0 = blockIdx.y * kToks;
    const float * w = conv_w + static_cast<size_t>(ch) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float buf[kToks + 3];
    float ho0 = 0.0f, ho1 = 0.0f, ho2 = 0.0f;
    if (blockIdx.y == 0) {
        const float * h = hist + static_cast<size_t>(ch) * 3;
        ho0 = h[0]; ho1 = h[1]; ho2 = h[2];
    }
    if (t0 >= 3 && t0 + kToks <= T) {
        #pragma unroll
        for (int i = 0; i < kToks + 3; ++i)
            buf[i] = x[static_cast<size_t>(t0 - 3 + i) * x_row_stride + ch];
    } else if (t0 >= 3) {
        #pragma unroll
        for (int i = 0; i < kToks + 3; ++i) {
            const int ti = t0 - 3 + i;
            buf[i] = (ti < T) ? x[static_cast<size_t>(ti) * x_row_stride + ch]
                              : 0.0f;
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
            out[static_cast<size_t>(t) * out_row_stride + ch] =
                w3::silu_stable_f32(y);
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

__global__ void gdn_conv1d4_hist_update_kernel(
    const float * __restrict__ x, int x_row_stride,
    float * __restrict__ hist, int T, int channels) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float * h = hist + static_cast<size_t>(ch) * 3;
    const float o0 = h[0], o1 = h[1], o2 = h[2];
    if (T >= 3) {
        h[0] = x[static_cast<size_t>(T - 3) * x_row_stride + ch];
        h[1] = x[static_cast<size_t>(T - 2) * x_row_stride + ch];
        h[2] = x[static_cast<size_t>(T - 1) * x_row_stride + ch];
    } else if (T == 2) {
        h[0] = o2;
        h[1] = x[ch];
        h[2] = x[static_cast<size_t>(x_row_stride) + ch];
    } else {
        h[0] = o1;
        h[1] = o2;
        h[2] = x[ch];
    }
}

__global__ void gdn_delta_f32_kernel(
    const float * __restrict__ q, const float * __restrict__ k,
    const float * __restrict__ v, const float * __restrict__ beta,
    const float * __restrict__ decay, float * __restrict__ state,
    float * __restrict__ delta_out, int n_v_heads, int n_k_heads,
    int qk_dim, int v_dim, int state_rows, int state_cols, float attn_scale) {
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int task = blockIdx.x * w3::kWarpsPerBlock + warp_id;
    const int total = n_v_heads * v_dim;
    const bool active = task < total;
    __shared__ float s_dot[w3::kWarpsPerBlock];

    int hv = 0, j = 0, qk_head = 0;
    const float * qh = nullptr;
    const float * kh = nullptr;
    const float * vh = nullptr;
    float * row = nullptr;
    float b = 0.0f, dcy = 0.0f;
    float dot_partial = 0.0f;
    if (active) {
        hv = task / v_dim;
        j = task - hv * v_dim;
        qk_head = hv % n_k_heads;
        qh = q + static_cast<size_t>(qk_head) * qk_dim;
        kh = k + static_cast<size_t>(qk_head) * qk_dim;
        row = state + (static_cast<size_t>(hv) * state_rows + j) * state_cols;
        vh = v + static_cast<size_t>(hv) * v_dim;
        b = beta[hv];
        dcy = decay[hv];
        for (int i = lane; i < qk_dim; i += 64) {
            const float scaled = row[i] * dcy;
            row[i] = scaled;
            dot_partial += scaled * kh[i];
        }
        dot_partial = w3::warp_sum_f32(dot_partial);
        if (lane == 0) s_dot[warp_id] = dot_partial;
    }
    __syncthreads();
    if (!active) return;

    const float dot = s_dot[warp_id];
    const float d = (vh[j] - dot) * b;
    float out_partial = 0.0f;
    for (int i = lane; i < qk_dim; i += 64) {
        const float nr = row[i] + d * kh[i];
        row[i] = nr;
        out_partial += nr * qh[i];
    }
    out_partial = w3::warp_sum_f32(out_partial);
    if (lane == 0)
        delta_out[static_cast<size_t>(hv) * v_dim + j] = out_partial * attn_scale;
}

__device__ __forceinline__ float warp_xor_sum64(float v) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

// Fast GDN delta step for qk_dim==128 (64 lanes * float2). Keeps scaled state row
// and k/q vectors in registers across both passes: state is read once & written
// once (vs 2R+2W in baseline), and uses warp shuffle reduction with zero
// __syncthreads() / shared memory. Per-row math is identical to baseline.
__global__ void __launch_bounds__(256) gdn_delta_fast128_kernel(
    const float * __restrict__ q, const float * __restrict__ k,
    const float * __restrict__ v, const float * __restrict__ beta,
    const float * __restrict__ decay, float * __restrict__ state,
    float * __restrict__ delta_out, int n_v_heads, int n_k_heads,
    int v_dim, float attn_scale) {
    const int lane = threadIdx.x & 63;
    const int wid = threadIdx.x >> 6;
    const int task = blockIdx.x * 4 + wid; // 4 rows per 256-thread block, independent waves
    const int total = n_v_heads * v_dim;
    if (task >= total) return;
    const int hv = task / v_dim;
    const int j = task - hv * v_dim;
    const int qk_head = hv % n_k_heads;
    const float2 * __restrict__ k2 = reinterpret_cast<const float2 *>(k + static_cast<size_t>(qk_head) * 128);
    const float2 * __restrict__ q2 = reinterpret_cast<const float2 *>(q + static_cast<size_t>(qk_head) * 128);
    float2 * __restrict__ row2 = reinterpret_cast<float2 *>(state + (static_cast<size_t>(hv) * v_dim + j) * 128);

    const float dcy = decay[hv];
    const float b = beta[hv];
    const float vk = v[static_cast<size_t>(hv) * v_dim + j];
    const float2 kv = k2[lane];
    const float2 qv = q2[lane];
    float2 r = row2[lane];
    float2 rs = make_float2(r.x * dcy, r.y * dcy);
    const float dot = warp_xor_sum64(rs.x * kv.x + rs.y * kv.y);
    const float d = (vk - dot) * b;
    rs.x += d * kv.x;
    rs.y += d * kv.y;
    row2[lane] = rs;
    const float outv = warp_xor_sum64(rs.x * qv.x + rs.y * qv.y) * attn_scale;
    if (lane == 0) delta_out[static_cast<size_t>(hv) * v_dim + j] = outv;
}

// Fast single-wave gated rmsnorm for v_dim==128 (zero block barriers).
__global__ void __launch_bounds__(64) gdn_gated_rmsnorm_fast128_kernel(
    const float * __restrict__ delta, const float * __restrict__ z,
    const float * __restrict__ norm_w, float * __restrict__ y,
    float eps, int w_row_stride) {
    const int hv = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t off = static_cast<size_t>(hv) * 128;
    const float2 * __restrict__ x2 = reinterpret_cast<const float2 *>(delta + off);
    const float2 * __restrict__ z2 = reinterpret_cast<const float2 *>(z + off);
    const float2 * __restrict__ w2 = reinterpret_cast<const float2 *>(norm_w + (w_row_stride ? static_cast<size_t>(hv) * w_row_stride : 0));
    float2 * __restrict__ y2 = reinterpret_cast<float2 *>(y + off);
    const float2 xv = x2[lane], zv = z2[lane], wv = w2[lane];
    const float sum = warp_xor_sum64(xv.x * xv.x + xv.y * xv.y);
    const float inv = rsqrtf(sum / 128.0f + eps);
    const float y0 = xv.x * inv * wv.x * w3::sigmoid_stable_f32(zv.x);
    const float y1 = xv.y * inv * wv.y * w3::sigmoid_stable_f32(zv.y);
    y2[lane] = make_float2(y0, y1);
}

__global__ void gdn_gated_rmsnorm_f32_kernel(
    const float * __restrict__ delta, const float * __restrict__ z,
    const float * __restrict__ norm_w, float * __restrict__ y,
    int v_dim, float eps, int w_row_stride) {
    const int hv = blockIdx.x;
    const size_t off = static_cast<size_t>(hv) * v_dim;
    const float * x = delta + off;
    const float * zz = z + off;
    float * yy = y + off;
    const float * ww = norm_w + (w_row_stride ? static_cast<size_t>(hv) * w_row_stride : 0);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < v_dim; i += blockDim.x) {
        const float v = x[i];
        sum += v * v;
    }
    sum = w3::block_sum_f32(sum);
    const float inv = rsqrtf(sum / static_cast<float>(v_dim) + eps);
    for (int i = threadIdx.x; i < v_dim; i += blockDim.x) {
        yy[i] = x[i] * inv * ww[i] * w3::sigmoid_stable_f32(zz[i]);
    }
}

int launch_error(hipError_t err) {
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

bool gdn_fast_enabled() {
    static const bool v = [] {
        const char * e = std::getenv("SI_GDN_FAST");
        return !(e && e[0] == '0');
    }();
    return v;
}

}  // namespace

extern "C" int si_hip_gfx906_gdn_gate_f32(
    void * stream, const float * ba, const float * dt_bias, const float * ssm_a,
    float * beta, float * decay, int rows, int n_v_heads, int ba_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!ba || !dt_bias || !ssm_a || !beta || !decay || rows <= 0 || n_v_heads <= 0 ||
        ba_row_stride < 2 * n_v_heads) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    gdn_gate_f32_kernel<<<rows, w3::kBlockThreads, 0, s>>>(
        ba, dt_bias, ssm_a, beta, decay, n_v_heads, ba_row_stride);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_gdn_conv1d_silu_f32(
    void * stream, const float * x, int x_row_stride,
    const float * conv_w, float * hist, float * out, int out_row_stride,
    int T, int channels, int conv_k, int hist_len) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || !conv_w || !hist || !out || T <= 0 || channels <= 0 || conv_k <= 1 ||
        hist_len != conv_k - 1 || x_row_stride < channels || out_row_stride < channels)
        return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = (channels - 1) / w3::kBlockThreads + 1;
    if (conv_k == 4 && hist_len == 3 && T >= 2 && hist != out &&
        hist != x && hist != conv_w) {
        constexpr int kToks = 8;
        const dim3 grid(static_cast<unsigned>(blocks),
                        static_cast<unsigned>((T + kToks - 1) / kToks));
        gdn_conv1d4_silu_par_kernel<kToks><<<grid, w3::kBlockThreads, 0, s>>>(
            x, x_row_stride, conv_w, hist, out, out_row_stride, T, channels);
        return launch_error(hipGetLastError());
    }
    gdn_conv1d_silu_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(
        x, x_row_stride, conv_w, hist, out, out_row_stride, T, channels, conv_k, hist_len);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_gdn_delta_f32(
    void * stream, const float * q, const float * k, const float * v,
    const float * beta, const float * decay, float * state, float * delta_out,
    int n_v_heads, int n_k_heads, int qk_dim, int v_dim,
    int state_rows, int state_cols, float attn_scale) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!q || !k || !v || !beta || !decay || !state || !delta_out ||
        n_v_heads <= 0 || n_k_heads <= 0 || qk_dim <= 0 || v_dim <= 0 ||
        state_rows != v_dim || state_cols != qk_dim || n_v_heads % n_k_heads != 0 ||
        !std::isfinite(attn_scale)) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int total = n_v_heads * v_dim;
    if (gdn_fast_enabled() && qk_dim == 128 && state_cols == 128 && state_rows == v_dim &&
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
          reinterpret_cast<uintptr_t>(state)) & 7u) == 0) {
        const int fblocks = (total + 3) / 4;
        gdn_delta_fast128_kernel<<<fblocks, 256, 0, s>>>(
            q, k, v, beta, decay, state, delta_out, n_v_heads, n_k_heads, v_dim, attn_scale);
        return launch_error(hipGetLastError());
    }
    const int blocks = (total - 1) / w3::kWarpsPerBlock + 1;
    gdn_delta_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(
        q, k, v, beta, decay, state, delta_out, n_v_heads, n_k_heads,
        qk_dim, v_dim, state_rows, state_cols, attn_scale);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_gdn_gated_rmsnorm_f32(
    void * stream, const float * delta, const float * z, const float * norm_w,
    float * y, int n_v_heads, int v_dim, float eps, int w_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!delta || !z || !norm_w || !y || n_v_heads <= 0 || v_dim <= 0 || eps <= 0.0f ||
        (w_row_stride != 0 && w_row_stride < v_dim)) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (gdn_fast_enabled() && v_dim == 128 &&
        ((reinterpret_cast<uintptr_t>(delta) | reinterpret_cast<uintptr_t>(z) |
          reinterpret_cast<uintptr_t>(norm_w) | reinterpret_cast<uintptr_t>(y)) & 7u) == 0 &&
        (w_row_stride % 2 == 0)) {
        gdn_gated_rmsnorm_fast128_kernel<<<n_v_heads, 64, 0, s>>>(
            delta, z, norm_w, y, eps, w_row_stride);
        return launch_error(hipGetLastError());
    }
    gdn_gated_rmsnorm_f32_kernel<<<n_v_heads, w3::kBlockThreads, 0, s>>>(
        delta, z, norm_w, y, v_dim, eps, w_row_stride);
    return launch_error(hipGetLastError());
}
