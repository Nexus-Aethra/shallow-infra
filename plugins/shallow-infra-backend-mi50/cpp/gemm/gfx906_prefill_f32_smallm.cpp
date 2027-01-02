// Shallow Infra gfx906 — small-M F32 router GEMM.
#include "gemm/gfx906_prefill_f32_smallm.h"

#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <cstdlib>

namespace {

constexpr int kS = 33;
constexpr int kBK = 32;
constexpr int kBN = 32;

template <int M>
__global__ void __launch_bounds__(128) f32_smallm_kernel(
    const float * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, float * __restrict__ ws,
    int rows, int cols, int kps, int nsplit) {
    __shared__ float Xs[M][kBK];
    __shared__ float Ws[kBK][kS];
    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int k_start = split * kps;
    const int k_end = (cols < k_start + kps) ? cols : (k_start + kps);
    const int wrow_local = tid & 31;
    const int tok = tid >> 5;
    const int gr = row0 + wrow_local;
    float acc = 0.f;
    for (int k0 = k_start; k0 < k_end; k0 += kBK) {
        if (tid < M * 8) {
            const int t = tid >> 3;
            const int kl = (tid & 7) * 4;
            if (k0 + kl + 4 <= cols) {
                float4 v;
                __builtin_memcpy(&v, x + static_cast<size_t>(t) * cols + k0 + kl, 16);
                Xs[t][kl + 0] = v.x;
                Xs[t][kl + 1] = v.y;
                Xs[t][kl + 2] = v.z;
                Xs[t][kl + 3] = v.w;
            } else {
                for (int j = 0; j < 4; ++j)
                    Xs[t][kl + j] = (k0 + kl + j < cols)
                                        ? x[static_cast<size_t>(t) * cols + k0 + kl + j]
                                        : 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int p = tid + u * 128;
            const int r = p >> 3;
            const int kl = (p & 7) * 4;
            const int g = row0 + r;
            if (g < rows) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (k0 + kl + 4 <= cols) {
                    __builtin_memcpy(
                        &v, w + static_cast<size_t>(g) * cols + k0 + kl, 16);
                } else {
                    for (int j = 0; j < 4; ++j)
                        if (k0 + kl + j < cols)
                            (&v.x)[j] =
                                w[static_cast<size_t>(g) * cols + k0 + kl + j];
                }
                Ws[kl + 0][r] = v.x;
                Ws[kl + 1][r] = v.y;
                Ws[kl + 2][r] = v.z;
                Ws[kl + 3][r] = v.w;
            }
        }
        __syncthreads();
        if (tok < M && gr < rows) {
            const int lim = (k_end - k0 < kBK) ? (k_end - k0) : kBK;
            for (int kk = 0; kk < lim; ++kk)
                acc = fmaf(Xs[tok][kk], Ws[kk][wrow_local], acc);
        }
        __syncthreads();
    }
    if (tok < M && gr < rows) {
        if (nsplit > 1)
            ws[static_cast<size_t>(split) * M * rows +
               static_cast<size_t>(tok) * rows + gr] = acc;
        else
            y[static_cast<size_t>(tok) * rows + gr] = acc;
    }
}

__global__ void f32_smallm_reduce(
    const float * __restrict__ ws, float * __restrict__ y,
    size_t total, int nsplit) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t t4 = total >> 2;
    if (i4 >= t4) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < nsplit; ++k) {
        float4 v;
        __builtin_memcpy(&v, ws + static_cast<size_t>(k) * total + i4 * 4, 16);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    __builtin_memcpy(y + i4 * 4, &s, 16);
}

template <int M>
int launch_sm(hipStream_t s, const float * w, const float * x, float * y,
              float * ws, int rows, int cols, int kps, int nsplit) {
    const int rblocks = (rows + kBN - 1) / kBN;
    dim3 grid(static_cast<unsigned>(rblocks), static_cast<unsigned>(nsplit), 1);
    f32_smallm_kernel<M><<<grid, 128, 0, s>>>(w, x, y, ws, rows, cols, kps, nsplit);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return -1000 - static_cast<int>(err);
    if (nsplit > 1) {
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(rows);
        const unsigned rblocks2 =
            static_cast<unsigned>(((total >> 2) + 255) / 256);
        f32_smallm_reduce<<<rblocks2, 256, 0, s>>>(ws, y, total, nsplit);
        const hipError_t e2 = hipGetLastError();
        if (e2 != hipSuccess) return -1000 - static_cast<int>(e2);
    }
    return 0;
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_f32_smallm_on_stream(
    void * stream, const float * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, int rows, int cols, int m, int kps, int n_split) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev || rows <= 0 || cols <= 0)
        return -1001;
    if (m < 2 || m > 4) return -1002;
    if (kps <= 0 || n_split <= 0) return -1002;
    if (n_split > 1 && !ws_dev) return -1003;
    if ((cols & 3) != 0) return -1004;
    static const bool fast_on = [] {
        const char * e = std::getenv("SI_F32_SMALLM_FAST");
        return !(e && e[0] == '0');
    }();
    if (fast_on && rows <= 1024 &&
        si_hip_gfx906_prefill_f32_smallm_fast_on_stream(
            stream, w_dev, x_dev, y_dev, rows, cols, m) == 0)
        return 0;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (m == 2) return launch_sm<2>(s, w_dev, x_dev, y_dev, ws_dev, rows, cols, kps, n_split);
    if (m == 3) return launch_sm<3>(s, w_dev, x_dev, y_dev, ws_dev, rows, cols, kps, n_split);
    return launch_sm<4>(s, w_dev, x_dev, y_dev, ws_dev, rows, cols, kps, n_split);
}
