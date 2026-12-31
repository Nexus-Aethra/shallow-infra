#include "gemm/gfx906_vec_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

bool use_wave_norm() {
    static const bool v = [] {
        const char * e = std::getenv("SI_FAST_NORM");
        return !(e && e[0] == '0');
    }();
    return v;
}
int row_threads(int n) {
    if (n >= 2048) return 1024;
    if (n >= 1024) return 512;
    if (n >= 256) return 256;
    return (n <= 64) ? 64 : ((n + 63) / 64) * 64;
}

__device__ __forceinline__ float wave_sum64(float v) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

__global__ void __launch_bounds__(64) rmsnorm_wave_kernel(
    const float * __restrict__ x, const float * __restrict__ w,
    float * __restrict__ y, int n, float eps, int w_row_stride) {
    const int row = blockIdx.x;
    const size_t off = static_cast<size_t>(row) * n;
    const float * xr = x + off;
    float * yr = y + off;
    const float * wr = w ? w + (w_row_stride ? static_cast<size_t>(row) * w_row_stride : 0) : nullptr;
    float sum = 0.0f;
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        float4 v = *reinterpret_cast<const float4 *>(xr + i);
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = rsqrtf(wave_sum64(sum) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        float4 v = *reinterpret_cast<const float4 *>(xr + i);
        if (wr) {
            float4 ww = *reinterpret_cast<const float4 *>(wr + i);
            v.x *= inv * ww.x; v.y *= inv * ww.y; v.z *= inv * ww.z; v.w *= inv * ww.w;
        } else {
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        }
        *reinterpret_cast<float4 *>(yr + i) = v;
    }
}

__global__ void __launch_bounds__(64) l2norm_wave_kernel(float * x, int n, float eps) {
    const int row = blockIdx.x;
    float * xr = x + static_cast<size_t>(row) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        float4 v = *reinterpret_cast<const float4 *>(xr + i);
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = rsqrtf(wave_sum64(sum) + eps);
    for (int i = threadIdx.x * 4; i < n; i += 256) {
        float4 v = *reinterpret_cast<const float4 *>(xr + i);
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        *reinterpret_cast<float4 *>(xr + i) = v;
    }
}

__global__ void rmsnorm_f32_kernel(
    const float * __restrict__ x, const float * __restrict__ w,
    float * __restrict__ y, int n, float eps, int w_row_stride) {
    const int row = blockIdx.x;
    const size_t off = static_cast<size_t>(row) * n;
    const float * xr = x + off;
    float * yr = y + off;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    sum = w3::block_sum_f32(sum);
    const float inv = rsqrtf(sum / static_cast<float>(n) + eps);
    const float * wr = w ? w + (w_row_stride ? static_cast<size_t>(row) * w_row_stride : 0) : nullptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * inv;
        yr[i] = wr ? v * wr[i] : v;
    }
}

__global__ void l2norm_inplace_f32_kernel(float * x, int n, float eps) {
    const int row = blockIdx.x;
    float * xr = x + static_cast<size_t>(row) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    sum = w3::block_sum_f32(sum);
    const float inv = rsqrtf(sum + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] *= inv;
}

__global__ void swiglu_f32_kernel(
    const float * __restrict__ gate, const float * __restrict__ up,
    float * __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = w3::silu_stable_f32(gate[i]) * up[i];
}

__global__ void gated_rmsnorm_f32_kernel(
    const float * __restrict__ x, const float * __restrict__ z,
    const float * __restrict__ w, float * __restrict__ y,
    int head_dim, float eps, int w_row_stride) {
    const int head = blockIdx.x;
    const size_t off = static_cast<size_t>(head) * head_dim;
    const float * xr = x + off;
    const float * zr = z + off;
    float * yr = y + off;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    sum = w3::block_sum_f32(sum);
    const float inv = rsqrtf(sum / static_cast<float>(head_dim) + eps);
    const float * wr = w ? w + (w_row_stride ? static_cast<size_t>(head) * w_row_stride : 0) : nullptr;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float normed = xr[i] * inv * (wr ? wr[i] : 1.0f);
        yr[i] = normed * w3::sigmoid_stable_f32(zr[i]);
    }
}

__global__ void rope_partial_f32_kernel(
    float * __restrict__ x, const int32_t * __restrict__ pos_dev, int pos_base,
    int heads, int head_dim, int rope_dim, float freq_base) {
    const int row_head = blockIdx.x;
    const int row = row_head / heads;
    const int head = row_head - row * heads;
    const int half = rope_dim / 2;
    const int pos = pos_dev ? pos_dev[row] : pos_base + row;
    float * base = x + (static_cast<size_t>(row) * heads + head) * head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float theta = static_cast<float>(pos) *
            powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = base[i];
        const float x1 = base[i + half];
        base[i] = x0 * c - x1 * s;
        base[i + half] = x0 * s + x1 * c;
    }
}

__global__ void add_f32_kernel(float * out, const float * a, const float * b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void fill_zero_f32_kernel(float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

__global__ void argmax_f32_kernel(
    const float * __restrict__ x, int32_t * __restrict__ out_idx, int n) {
    const int row = blockIdx.x;
    const float * xr = x + static_cast<size_t>(row) * n;
    float best_value = -INFINITY;
    int best_index = INT32_MAX;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        if (v > best_value || (v == best_value && i < best_index)) {
            best_value = v;
            best_index = i;
        }
    }
    w3::block_argmax_f32(best_value, best_index, &best_value, &best_index);
    if (threadIdx.x == 0) out_idx[row] = best_index;
}

int launch_error(hipError_t err) {
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

}  // namespace

extern "C" int si_hip_gfx906_vec_rmsnorm_f32(
    void * stream, const float * x, const float * w, float * y,
    int rows, int n, float eps, int w_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || !y || rows <= 0 || n <= 0 || eps <= 0.0f || w_row_stride < 0 ||
        (w && w_row_stride > 0 && w_row_stride < n)) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const bool wave_norm = use_wave_norm();
    if (wave_norm && n <= 16384 && (n & 3) == 0 && w != nullptr && (w_row_stride & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0) {
        rmsnorm_wave_kernel<<<rows, 64, 0, s>>>(x, w, y, n, eps, w_row_stride);
    } else {
        rmsnorm_f32_kernel<<<rows, row_threads(n), 0, s>>>(x, w, y, n, eps, w_row_stride);
    }
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_l2norm_inplace_f32(
    void * stream, float * x, int rows, int n, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || rows <= 0 || n <= 0 || eps <= 0.0f) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (use_wave_norm() && n <= 16384 && (n & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        l2norm_wave_kernel<<<rows, 64, 0, s>>>(x, n, eps);
    } else {
        l2norm_inplace_f32_kernel<<<rows, row_threads(n), 0, s>>>(x, n, eps);
    }
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_swiglu_f32(
    void * stream, const float * gate, const float * up, float * out, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!gate || !up || !out || n <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = (n + w3::kBlockThreads - 1) / w3::kBlockThreads;
    swiglu_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(gate, up, out, n);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_gated_rmsnorm_f32(
    void * stream, const float * x, const float * z, const float * w, float * y,
    int heads, int head_dim, float eps, int w_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || !z || !y || heads <= 0 || head_dim <= 0 || eps <= 0.0f ||
        w_row_stride < 0 || (w && w_row_stride > 0 && w_row_stride < head_dim)) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    gated_rmsnorm_f32_kernel<<<heads, w3::kBlockThreads, 0, s>>>(
        x, z, w, y, head_dim, eps, w_row_stride);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_rope_partial_f32(
    void * stream, float * x, const int32_t * pos_dev, int pos_base,
    int rows, int heads, int head_dim, int rope_dim, float freq_base) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || rows <= 0 || heads <= 0 || head_dim <= 0 || rope_dim <= 0 ||
        rope_dim > head_dim || (rope_dim & 1) != 0 || freq_base <= 0.0f) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = rows * heads;
    rope_partial_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(
        x, pos_dev, pos_base, heads, head_dim, rope_dim, freq_base);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_add_f32(
    void * stream, float * out, const float * a, const float * b, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!out || !a || !b || n <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = (n + w3::kBlockThreads - 1) / w3::kBlockThreads;
    add_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(out, a, b, n);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_fill_zero_f32(void * stream, float * x, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || n <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int blocks = (n + w3::kBlockThreads - 1) / w3::kBlockThreads;
    fill_zero_f32_kernel<<<blocks, w3::kBlockThreads, 0, s>>>(x, n);
    return launch_error(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_argmax_f32(
    void * stream, const float * x, int32_t * out_idx, int rows, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!x || !out_idx || rows <= 0 || n <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    argmax_f32_kernel<<<rows, w3::kBlockThreads, 0, s>>>(x, out_idx, n);
    return launch_error(hipGetLastError());
}
