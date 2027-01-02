// Shallow Infra gfx906 — direct FP16-weight / FP32-activation GEMM.
//
// Same BM=32 x BN=64 x BK=32 tiling and LDS layouts as the Q8 f16-dot2
// prefill kernel, but weights are already FP16 and are staged with simple
// vector copies (no dequantization).  The inner loop uses v_dot2_f32_f16
// with FP32 accumulators.
#include "gemm/gfx906_prefill_f16_direct.h"

#include "core/mi50_card_api.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kBN = 64;
constexpr int kBM = 32;
constexpr int kBK = 32;
constexpr int kThreads = 128;
constexpr int kTX = 16;
constexpr int kTY = 8;
constexpr int kTC = kBN / kTX;  // 4
constexpr int kASH = 36;
constexpr int kBNS = 66;

__device__ __forceinline__ float fdot2_acc(__half2 a, __half2 b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, 0);
}

__device__ __forceinline__ void stage_as(
    float * __restrict__ As_out, __half * __restrict__ As,
    const float * __restrict__ x, int m, int cols, int tok0, int k0,
    bool full_tok, int tid) {
    (void)As_out;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kThreads;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const int gt = tok0 + t;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (full_tok || gt < m)
            __builtin_memcpy(&v, x + static_cast<size_t>(gt) * cols + k0 + kl,
                             16);
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        __half * dst = As + t * kASH + kl;
        __builtin_memcpy(dst, &h0, 4);
        __builtin_memcpy(dst + 2, &h1, 4);
    }
}

__device__ __forceinline__ void stage_bs(const uint8_t * __restrict__ wb,
                                         size_t row_bytes, __half2 * __restrict__ Bs,
                                         int rows, int row0, int k0,
                                         bool full_row, int tid) {
    const int rl = tid >> 1;
    const int half = tid & 1;
    const int r = row0 + rl;
    if (full_row || r < rows) {
        const uint8_t * wr = wb + static_cast<size_t>(r) * row_bytes +
                             static_cast<size_t>(k0 + half * 16) * 2u;
        uint4 q0, q1;
        __builtin_memcpy(&q0, wr, 16);
        __builtin_memcpy(&q1, wr + 16, 16);
        const uint32_t qv[8] = {q0.x, q0.y, q0.z, q0.w,
                                q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            __half2 h;
            __builtin_memcpy(&h, &qv[j], 4);
            Bs[(half * 8 + j) * kBNS + rl] = h;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            __half2 h;
            const uint32_t z = 0;
            __builtin_memcpy(&h, &z, 4);
            Bs[(half * 8 + j) * kBNS + rl] = h;
        }
    }
}

__device__ __forceinline__ void compute_tile(
    float acc[4][kTC], const __half * __restrict__ As,
    const __half2 * __restrict__ Bs, int c_tx, int c_ty) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        __half2 a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = c_ty + i * kTY;
            __builtin_memcpy(&a[i], &As[tok * kASH + j * 2], 4);
        }
        __half2 b[kTC];
#pragma unroll
        for (int g = 0; g < kTC; ++g) {
            const int row = c_tx + g * kTX;
            b[g] = Bs[j * kBNS + row];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int g = 0; g < kTC; ++g)
                acc[i][g] = fdot2_acc(a[i], b[g], acc[i][g]);
        }
    }
}

__global__ void __launch_bounds__(kThreads) f16_direct_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    int rows, int cols, int m) {
    __shared__ __align__(16) __half As[kBM * kASH];
    __shared__ __align__(16) __half2 Bs[16 * kBNS];
    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int tok0 = static_cast<int>(blockIdx.y) * kBM;
    const bool full_row = (row0 + kBN <= rows);
    const bool full_tok = (tok0 + kBM <= m);
    const int c_tx = tid & 15;
    const int c_ty = tid >> 4;
    float acc[4][kTC];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int g = 0; g < kTC; ++g) acc[i][g] = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += kBK) {
        stage_as(nullptr, As, x, m, cols, tok0, k0, full_tok, tid);
        stage_bs(wb, row_bytes, Bs, rows, row0, k0, full_row, tid);
        __syncthreads();
        compute_tile(acc, As, Bs, c_tx, c_ty);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty + i * kTY;
        if (!full_tok && gt >= m) continue;
        float * rowp = y + static_cast<size_t>(gt) * rows;
#pragma unroll
        for (int g = 0; g < kTC; ++g) {
            const int gr = row0 + c_tx + g * kTX;
            if (full_row || gr < rows) rowp[gr] = acc[i][g];
        }
    }
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_f16_direct_gemm_on_stream(
    void * stream, const void * w_f16_dev, const float * x_dev,
    float * y_dev, int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_f16_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 0) return -1002;
    if ((cols & 31) != 0) return -1003;
    if (row_bytes != static_cast<size_t>(cols) * 2u) return -1003;
    const dim3 grid(static_cast<unsigned>((rows + kBN - 1) / kBN),
                    static_cast<unsigned>((m + kBM - 1) / kBM), 1);
    f16_direct_kernel<<<grid, kThreads, 0,
                        reinterpret_cast<hipStream_t>(stream)>>>(
        static_cast<const uint8_t *>(w_f16_dev), row_bytes, x_dev, y_dev,
        rows, cols, m);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
