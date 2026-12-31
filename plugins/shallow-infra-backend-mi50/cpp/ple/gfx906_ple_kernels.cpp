#include "ple/gfx906_ple_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_quant_common.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>
#include <cmath>

namespace {

__global__ void ple_gate_f32_kernel(
    const float * __restrict__ key, const float * __restrict__ qnorm,
    const float * __restrict__ value, float * __restrict__ gated,
    float * __restrict__ gate_vals, int hidden) {
    const int c = blockIdx.x;
    const size_t off = static_cast<size_t>(c) * hidden;
    const float * kr = key + off;
    const float * qr = qnorm + off;
    float * gr = gated + off;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) dot += kr[d] * qr[d];
    dot = w3::block_sum_f32(dot);

    __shared__ float gate_shared;
    if (threadIdx.x == 0) {
        const float s = dot / sqrtf(static_cast<float>(hidden));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float g = w3::sigmoid_stable_f32(sign * mag);
        gate_shared = g;
        if (gate_vals) gate_vals[c] = g;
    }
    __syncthreads();
    const float gate = gate_shared;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) gr[d] = value[d] * gate;
}

__global__ void ple_conv_residual_f32_kernel(
    const float * __restrict__ xnorm, const float * __restrict__ gated,
    const float * __restrict__ conv_w, float * __restrict__ hist,
    float * __restrict__ res, float * __restrict__ conv_out,
    int hc_dim, int conv_k, int ngram, int hist_len) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    float * h = hist + static_cast<size_t>(ch) * hist_len;
    const float * w = conv_w + static_cast<size_t>(ch) * conv_k;
    const float cur = xnorm[ch];
    float y = w[conv_k - 1] * cur;
    for (int k = 0; k + 1 < conv_k; ++k) {
        const int hi = k * ngram;
        y += w[k] * h[hi];
    }
    for (int i = 0; i + 1 < hist_len; ++i) h[i] = h[i + 1];
    if (hist_len > 0) h[hist_len - 1] = cur;
    const float cv = w3::silu_stable_f32(y);
    if (conv_out) conv_out[ch] = cv;
    res[ch] += gated[ch] + cv;
}

__device__ __forceinline__ float ple_wave_sum64(float v) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

__global__ void __launch_bounds__(64) ple_rmsnorm_wave_batch_kernel(
    const float * __restrict__ x, const float * __restrict__ w,
    float * __restrict__ y, int hc, int n, float eps) {
    const int row = blockIdx.x;
    const int c = row % hc;
    const size_t off = static_cast<size_t>(row) * n;
    const float * xr = x + off;
    float * yr = y + off;
    const float * wr = w + static_cast<size_t>(c) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        float4 v = *reinterpret_cast<const float4 *>(xr + i);
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = rsqrtf(ple_wave_sum64(sum) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        float4 v = *reinterpret_cast<const float4 *>(xr + i);
        float4 ww = *reinterpret_cast<const float4 *>(wr + i);
        v.x *= inv * ww.x; v.y *= inv * ww.y; v.z *= inv * ww.z; v.w *= inv * ww.w;
        *reinterpret_cast<float4 *>(yr + i) = v;
    }
}

__global__ void ple_rmsnorm_batch_kernel(
    const float * __restrict__ x, const float * __restrict__ w,
    float * __restrict__ y, int hc, int n, float eps) {
    const int row = blockIdx.x;
    const int c = row % hc;
    const size_t off = static_cast<size_t>(row) * n;
    const float * xr = x + off;
    float * yr = y + off;
    const float * wr = w + static_cast<size_t>(c) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    sum = w3::block_sum_f32(sum);
    const float inv = rsqrtf(sum / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        yr[i] = xr[i] * inv * wr[i];
}

__global__ void ple_gate_batch_f32_kernel(
    const float * __restrict__ key, const float * __restrict__ qnorm,
    const float * __restrict__ value, float * __restrict__ gated,
    float * __restrict__ gate_vals, int hc, int hidden) {
    const int row = blockIdx.x;
    const int t = row / hc;
    const size_t off = static_cast<size_t>(row) * hidden;
    const float * kr = key + off;
    const float * qr = qnorm + off;
    const float * vr = value + static_cast<size_t>(t) * hidden;
    float * gr = gated + off;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) dot += kr[d] * qr[d];
    dot = w3::block_sum_f32(dot);

    __shared__ float gate_shared;
    if (threadIdx.x == 0) {
        const float s = dot / sqrtf(static_cast<float>(hidden));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float g = w3::sigmoid_stable_f32(sign * mag);
        gate_shared = g;
        if (gate_vals) gate_vals[row] = g;
    }
    __syncthreads();
    const float gate = gate_shared;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) gr[d] = vr[d] * gate;
}

// Depthwise causal conv with stride ngram: output (t, ch) only depends on
// xnorm at t, t-ngram, ..., t-hist_len (plus old history for t<hist_len).
// Parallelize over every (t, ch) instead of one serial thread per channel so
// the whole grid fills the GPU and the arithmetic order matches the former
// serial kernel bit-for-bit.  hist is read here and updated afterwards by
// ple_conv_hist_update_kernel.
__global__ void ple_conv_residual_batch_f32_kernel(
    const float * __restrict__ xnorm, const float * __restrict__ gated,
    const float * __restrict__ conv_w, const float * __restrict__ hist,
    float * __restrict__ res, float * __restrict__ conv_out,
    int m, int hc_dim, int conv_k, int ngram, int hist_len) {
    const int t = static_cast<int>(blockIdx.y);
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= hc_dim || t >= m) return;
    const size_t off = static_cast<size_t>(t) * hc_dim + ch;
    const float * w = conv_w + static_cast<size_t>(ch) * conv_k;
    const float cur = xnorm[off];
    float y = w[conv_k - 1] * cur;
    for (int k = 0; k + 1 < conv_k; ++k) {
        const int pos = t - hist_len + k * ngram;
        const float tap = (pos >= 0)
            ? xnorm[static_cast<size_t>(pos) * hc_dim + ch]
            : hist[static_cast<size_t>(ch) * hist_len + (pos + hist_len)];
        y += w[k] * tap;
    }
    const float cv = w3::silu_stable_f32(y);
    if (conv_out) conv_out[off] = cv;
    res[off] = res[off] + (gated[off] + cv);
}

__global__ void ple_conv_hist_update_kernel(
    const float * __restrict__ xnorm, float * __restrict__ hist,
    int m, int hc_dim, int hist_len) {
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= hc_dim) return;
    float * h = hist + static_cast<size_t>(ch) * hist_len;
    if (m >= hist_len) {
        for (int i = 0; i < hist_len; ++i)
            h[i] = xnorm[static_cast<size_t>(m - hist_len + i) * hc_dim + ch];
    } else {
        const int keep = hist_len - m;
        for (int i = 0; i < keep; ++i) h[i] = h[i + m];
        for (int i = keep; i < hist_len; ++i)
            h[i] = xnorm[static_cast<size_t>(i - keep) * hc_dim + ch];
    }
}

// PLE projection: 8 warps per block each own one output row; a shared x tile
// [TM][KT] is loaded once and reused by all eight rows, so the BF16 weight row
// is read once and x traffic drops 8x versus a warp-per-row GEMV.
constexpr int kPleWarp = 64;
constexpr int kPleWarps = 8;
constexpr int kPleThreads = kPleWarp * kPleWarps;

template <int WType>
__global__ void __launch_bounds__(kPleThreads) ple_proj_batch_kernel(
    const uint8_t * __restrict__ weights, const float * __restrict__ x,
    float * __restrict__ y, int rows, int cols, int m, size_t row_bytes) {
    constexpr int TM = 32;
    constexpr int KT = 128;
    __shared__ float sh_x[TM * KT];
    const int tid = threadIdx.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;
    const int row_blocks = (rows + kPleWarps - 1) / kPleWarps;
    const int blk = static_cast<int>(blockIdx.x);
    const int tg = blk / row_blocks;
    const int rb = blk - tg * row_blocks;
    const int row = rb * kPleWarps + warp;
    const int t0 = tg * TM;
    const int mtok = (m - t0 < TM) ? (m - t0) : TM;
    const bool valid = row < rows;
    const uint8_t * wrow = valid ? weights + static_cast<size_t>(row) * row_bytes : nullptr;
    float acc[TM];
    #pragma unroll
    for (int j = 0; j < TM; ++j) acc[j] = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += KT) {
        if ((cols & 3) == 0) {
            for (int vidx = tid; vidx < (TM * KT) / 4; vidx += kPleThreads) {
                const int f = vidx * 4;
                const int j = f / KT;
                const int k = f - j * KT;
                const int kk = k0 + k;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (j < mtok && kk + 3 < cols)
                    v = *reinterpret_cast<const float4 *>(
                        x + static_cast<size_t>(t0 + j) * cols + kk);
                *reinterpret_cast<float4 *>(&sh_x[f]) = v;
            }
        } else {
            for (int idx = tid; idx < TM * KT; idx += kPleThreads) {
                const int j = idx / KT;
                const int k = idx - j * KT;
                const int kk = k0 + k;
                sh_x[idx] = (j < mtok && kk < cols)
                                ? x[static_cast<size_t>(t0 + j) * cols + kk]
                                : 0.0f;
            }
        }
        __syncthreads();
        if (valid) {
            const int klim = (cols - k0 < KT) ? (cols - k0) : KT;
            for (int c = lane; c < klim; c += kPleWarp) {
                float wv;
                if constexpr (WType == 0) {
                    wv = reinterpret_cast<const float *>(wrow)[k0 + c];
                } else {
                    const uint16_t bits = reinterpret_cast<const uint16_t *>(wrow)[k0 + c];
                    wv = (WType == 1) ? siw1::fp16_to_f32(bits)
                                      : siw1::bf16_to_f32(bits);
                }
                #pragma unroll
                for (int j = 0; j < TM; ++j)
                    acc[j] += wv * sh_x[j * KT + c];
            }
        }
        __syncthreads();
    }
    if (valid) {
        #pragma unroll
        for (int j = 0; j < TM; ++j) {
            if (j < mtok) {
                const float s = siw1::warp_allreduce_sum(acc[j]);
                if (lane == 0) y[static_cast<size_t>(t0 + j) * rows + row] = s;
            }
        }
    }
}

template <int WType>
int launch_ple_proj(void * stream, const void * w_dev, const float * x,
                    float * y, int rows, int cols, int m, size_t row_bytes) {
    const int row_blocks = (rows + kPleWarps - 1) / kPleWarps;
    const int ngroups = (m + 31) / 32;
    ple_proj_batch_kernel<WType><<<row_blocks * ngroups, kPleThreads, 0,
        reinterpret_cast<hipStream_t>(stream)>>>(
        static_cast<const uint8_t *>(w_dev), x, y, rows, cols, m, row_bytes);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}

int launch_error(hipError_t err) {
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

}  // namespace

extern "C" int si_hip_gfx906_ple_gate_f32(
    void * stream, const float * key, const float * qnorm, const float * value,
    float * gated, float * gate_vals, int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!key || !qnorm || !value || !gated || hc <= 0 || hidden <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int threads = (hidden >= 1024) ? 1024 : ((hidden >= 256) ? 256 : 64);
    ple_gate_f32_kernel<<<hc, threads, 0, s>>>(
        key, qnorm, value, gated, gate_vals, hidden);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_ple_conv_residual_f32(
    void * stream, const float * xnorm, const float * gated,
    const float * conv_w, float * hist, float * res, float * conv_out,
    int hc_dim, int conv_k, int ngram, int hist_len) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!xnorm || !gated || !conv_w || !hist || !res || hc_dim <= 0 ||
        conv_k <= 1 || ngram <= 0 || hist_len != (conv_k - 1) * ngram) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = (hc_dim - 1) / w3::kBlockThreads + 1;
    ple_conv_residual_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(
        xnorm, gated, conv_w, hist, res, conv_out, hc_dim, conv_k, ngram, hist_len);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_ple_proj_batch_f32(
    void * stream, int w_type, const void * w_dev, const float * x,
    float * y, int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x || !y || rows <= 0 || cols <= 0 || m <= 0 ||
        row_bytes == 0)
        return -1001;
    switch (w_type) {
        case 0: return launch_ple_proj<0>(stream, w_dev, x, y, rows, cols, m, row_bytes);
        case 1: return launch_ple_proj<1>(stream, w_dev, x, y, rows, cols, m, row_bytes);
        case 30: return launch_ple_proj<30>(stream, w_dev, x, y, rows, cols, m, row_bytes);
        default: return -1003;
    }
}

extern "C" int si_hip_gfx906_ple_rmsnorm_batch_f32(
    void * stream, const float * x, const float * w, float * y,
    int m, int hc, int hidden, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || !w || !y || m <= 0 || hc <= 0 || hidden <= 0 || eps <= 0.0f)
        return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int rows = m * hc;
    if (hidden <= 16384 && (hidden & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
          reinterpret_cast<uintptr_t>(w)) & 15u) == 0) {
        ple_rmsnorm_wave_batch_kernel<<<rows, 64, 0, s>>>(x, w, y, hc, hidden, eps);
    } else {
        const int threads = (hidden >= 1024) ? 1024 : ((hidden >= 256) ? 256 : 64);
        ple_rmsnorm_batch_kernel<<<rows, threads, 0, s>>>(x, w, y, hc, hidden, eps);
    }
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_ple_gate_batch_f32(
    void * stream, const float * key, const float * qnorm,
    const float * value, float * gated, float * gate_vals,
    int m, int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!key || !qnorm || !value || !gated || m <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int threads = (hidden >= 1024) ? 1024 : ((hidden >= 256) ? 256 : 64);
    ple_gate_batch_f32_kernel<<<m * hc, threads, 0, s>>>(
        key, qnorm, value, gated, gate_vals, hc, hidden);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_ple_conv_residual_batch_f32(
    void * stream, const float * xnorm, const float * gated,
    const float * conv_w, float * hist, float * res, float * conv_out,
    int m, int hc_dim, int conv_k, int ngram, int hist_len) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!xnorm || !gated || !conv_w || !hist || !res || m <= 0 || hc_dim <= 0 ||
        conv_k <= 1 || ngram <= 0 || hist_len != (conv_k - 1) * ngram) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = (hc_dim - 1) / w3::kBlockThreads + 1;
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(m));
    ple_conv_residual_batch_f32_kernel<<<grid, w3::kBlockThreads, 0, s>>>(
        xnorm, gated, conv_w, hist, res, conv_out, m, hc_dim, conv_k, ngram,
        hist_len);
    int err = launch_error(hipGetLastError());
    if (err != 0) return err;
    ple_conv_hist_update_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(
        xnorm, hist, m, hc_dim, hist_len);
    return launch_error(hipGetLastError());
}
