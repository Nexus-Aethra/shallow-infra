#include "gemm/gfx906_hc_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>

namespace {

__global__ void hc_prepare_f32_kernel(
    const float * __restrict__ li, float * __restrict__ lo,
    float * __restrict__ inject, int low_rank, int hc,
    float inv_hc, int has_inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < low_rank) lo[i] = w3::silu_stable_f32(li[i] * inv_hc);
    if (i < hc && inject) {
        if (has_inject) inject[i] = li[low_rank + i] * inv_hc;
        else inject[i] = 0.0f;
    }
}

__global__ void hc_mix_f32_kernel(
    const float * __restrict__ xn, const float * __restrict__ gate,
    float * __restrict__ mixed, int hc, int hidden) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = static_cast<size_t>(c) * hidden + d;
        sum += xn[idx] * w3::sigmoid_stable_f32(gate[idx]);
    }
    mixed[d] = sum / static_cast<float>(hc);
}

__global__ void hc_combine_f32_kernel(
    float * __restrict__ res, const float * __restrict__ block,
    const float * __restrict__ inject, int hc, int hidden) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(hc) * hidden;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / hidden);
    const int d = static_cast<int>(idx - static_cast<size_t>(c) * hidden);
    const float gain = 2.0f * w3::sigmoid_stable_f32(inject[c]);
    res[idx] += block[d] * gain;
}

int launch_error(hipError_t err) {
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

}  // namespace

extern "C" int si_hip_gfx906_hc_prepare_f32(
    void * stream, const float * li, float * lo, float * inject,
    int low_rank, int hc, float inv_hc, int has_inject) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!li || !lo || low_rank <= 0 || hc <= 0 || inv_hc <= 0.0f ||
        (has_inject && !inject)) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int n = low_rank > hc ? low_rank : hc;
    const int blocks = (n + w3::kBlockThreads - 1) / w3::kBlockThreads;
    hc_prepare_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(
        li, lo, inject, low_rank, hc, inv_hc, has_inject);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_hc_mix_f32(
    void * stream, const float * xn, const float * gate, float * mixed,
    int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!xn || !gate || !mixed || hc <= 0 || hidden <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = (hidden + w3::kBlockThreads - 1) / w3::kBlockThreads;
    hc_mix_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(xn, gate, mixed, hc, hidden);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_hc_combine_f32(
    void * stream, float * res, const float * block, const float * inject,
    int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!res || !block || !inject || hc <= 0 || hidden <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const size_t total = static_cast<size_t>(hc) * hidden;
    const int blocks = static_cast<int>((total + w3::kBlockThreads - 1) / w3::kBlockThreads);
    hc_combine_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(res, block, inject, hc, hidden);
    return launch_error(hipGetLastError());
}
