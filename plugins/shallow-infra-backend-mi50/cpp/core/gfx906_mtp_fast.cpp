// Shallow Infra gfx906 — MTP fast-path helper kernels (mapped-host streaming).
#include "core/gfx906_mtp_fast_abi.h"
#include "core/mi50_card_api.h"
#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>

namespace {

int launch_rc(hipError_t err) {
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

__global__ void vec_copy_u32_kernel(const uint32_t * __restrict__ src,
                                    uint32_t * __restrict__ dst, int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = src[i];
}

__global__ void vec_copy_u32x4_kernel(const uint32_t * __restrict__ src,
                                      uint32_t * __restrict__ dst, int n4) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i < n4) {
        const uint4 v = reinterpret_cast<const uint4 *>(src)[i];
        reinterpret_cast<uint4 *>(dst)[i] = v;
    }
}

__global__ void mtp_pack_eh_kernel(const float * __restrict__ e_norm,
                                   const float * __restrict__ h_norm,
                                   float * __restrict__ eh, int hc, int hidden) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= hc) return;
    float * dst = eh + static_cast<size_t>(c) * static_cast<size_t>(2 * hidden);
    const float * hc_src = h_norm + static_cast<size_t>(c) * static_cast<size_t>(hidden);
    for (int i = static_cast<int>(threadIdx.x); i < hidden;
         i += static_cast<int>(blockDim.x)) {
        dst[i] = e_norm[i];
        dst[hidden + i] = hc_src[i];
    }
}

__global__ void qsa_k_preprocess_kernel(float * __restrict__ k,
                                        const float * __restrict__ k_norm_w,
                                        int M, int pos0, int n_kv_heads,
                                        int head_dim, int rope_dim,
                                        float rope_base, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M * n_kv_heads) return;
    const int m = row / n_kv_heads;
    const int kh = row % n_kv_heads;
    float * rp = k + static_cast<size_t>(m) * n_kv_heads * head_dim +
                 static_cast<size_t>(kh) * head_dim;
    extern __shared__ float scratch[];
    qsa_dev::rmsnorm_row(rp, head_dim, k_norm_w, eps, scratch);
    __syncthreads();
    qsa_dev::rope_neox(rp, rope_dim, pos0 + m, rope_base);
}

}  // namespace

extern "C" int si_hip_gfx906_vec_copy_f32(void * stream, const float * src,
                                          float * dst, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (src == nullptr || dst == nullptr || n <= 0) return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const uintptr_t align_mask = 15u;
    if ((n & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & align_mask) == 0) {
        const int n4 = n >> 2;
        const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
        vec_copy_u32x4_kernel<<<blocks, 256, 0, s>>>(
            reinterpret_cast<const uint32_t *>(src),
            reinterpret_cast<uint32_t *>(dst), n4);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        vec_copy_u32_kernel<<<blocks, 256, 0, s>>>(
            reinterpret_cast<const uint32_t *>(src),
            reinterpret_cast<uint32_t *>(dst), n);
    }
    return launch_rc(hipGetLastError());
}

extern "C" int si_hip_gfx906_vec_mtp_pack_eh_f32(void * stream,
                                                 const float * e_norm,
                                                 const float * h_norm, float * eh,
                                                 int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (e_norm == nullptr || h_norm == nullptr || eh == nullptr ||
        hc <= 0 || hidden <= 0)
        return -1001;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    mtp_pack_eh_kernel<<<static_cast<unsigned>(hc), 256, 0, s>>>(
        e_norm, h_norm, eh, hc, hidden);
    return launch_rc(hipGetLastError());
}

extern "C" int si_hip_gfx906_qsa_k_preprocess_f32(
    void * stream, float * k, const float * k_norm_w, int M, int pos0,
    int n_kv_heads, int head_dim, int rope_dim, float rope_base, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (k == nullptr || M <= 0 || pos0 < 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        eps <= 0.0f || rope_base <= 0.0f)
        return -1001;
    if (rope_dim < 0 || (rope_dim > 0 && (rope_dim & 1)) || rope_dim > head_dim)
        return -1002;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    constexpr int kPreBlock = 256;
    constexpr int kPreWarps = kPreBlock / 64;
    const size_t smem = kPreWarps * sizeof(float);
    qsa_k_preprocess_kernel<<<static_cast<unsigned>(M * n_kv_heads), kPreBlock,
                              smem, s>>>(
        k, k_norm_w, M, pos0, n_kv_heads, head_dim, rope_dim, rope_base, eps);
    return launch_rc(hipGetLastError());
}
