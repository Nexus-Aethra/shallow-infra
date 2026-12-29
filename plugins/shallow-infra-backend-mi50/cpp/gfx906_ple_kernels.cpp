#include "gfx906_ple_abi.h"
#include "mi50_card_api.h"
#include "gfx906_w3_common.h"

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
