// Shallow Infra gfx906 — Q8_0 M=2..4 small-batch GEMM using v_dot4_i32_i8.
//
// Matches the two-level activation quantization used by the prefill sdot4
// kernel (x ~= s1*(q_hi + q_lo/254), per 32-column block), so verify arithmetic
// stays consistent with the large-batch prefill path.  Weights are staged into
// LDS in 256-column tiles via aligned uint4 loads; each lane owns one Q8 block
// of one output row and accumulates FP32 across K.  For small row counts,
// split-K over 256-column tiles raises the CTA count and a deterministic reduce
// kernel folds the partials.
#include "gemm/gfx906_qgemm_smallm.h"

#include "core/mi50_card_api.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

// Fixed 4 MiB device scratch: avoids hipMalloc during HIP graph capture (the
// graph verify path captures small-M GEMMs) and keeps graph capture/special
// pointer arguments stable across replays.
__device__ float g_smallm_q8_sdot_scratch[1024 * 1024];

__device__ __forceinline__ uint32_t pack_i8x4(int a, int b, int c, int d) {
    const uint32_t lo = __byte_perm(static_cast<uint32_t>(a),
                                    static_cast<uint32_t>(b), 0x0040u);
    const uint32_t hi = __byte_perm(static_cast<uint32_t>(c),
                                    static_cast<uint32_t>(d), 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
}

template <int M>
__global__ void __launch_bounds__(256) smallm_q8_sdot_kernel(
    const uint8_t * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, float * __restrict__ part, int rows, int cols,
    size_t row_bytes, int x_row_stride, int y_row_stride, int split,
    int tiles_per_split) {
    constexpr int kRpc = 32;           // output rows per CTA
    constexpr int kThreads = kRpc * 8; // 8 lanes per row
    constexpr int kBlocksPerTile = 8;  // 256 columns
    constexpr int kTileBytes = 272;    // 8 * 34
    constexpr int kRowStride = 272;    // 16B aligned, bank-friendly
    constexpr int kActStride = 19;     // 16 packed words + scale + pad
    __shared__ __align__(16) uint8_t wraw_buf[kRpc * kRowStride + 16];
    __shared__ uint32_t act[M][kBlocksPerTile][kActStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kRpc;
    const int rloc = tid >> 3;
    const int j = tid & 7;
    const int grow = row0 + rloc;
    const bool active_row = grow < rows;
    const int ntiles = cols >> 8;
    const int tstart = sp * tiles_per_split;
    int tend = tstart + tiles_per_split;
    if (tend > ntiles) tend = ntiles;

    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0.0f;

    for (int tile = tstart; tile < tend; ++tile) {
        const int c0 = tile * 256;
        // Cooperative aligned uint4 weight staging: 32 rows x 17 uint4.
        for (int idx = tid; idx < kRpc * 17; idx += kThreads) {
            const int rr = idx / 17;
            const int u = idx - rr * 17;
            const int gr = row0 + rr;
            if (gr < rows) {
                const uint8_t * src = w + static_cast<size_t>(gr) * row_bytes +
                                      static_cast<size_t>(tile) * kTileBytes + u * 16;
                *reinterpret_cast<uint4 *>(&wraw_buf[rr * kRowStride + u * 16]) =
                    *reinterpret_cast<const uint4 *>(src);
            }
        }
        // Quantize activations: 4 threads per (token, 32-column block).
        if (tid < M * kBlocksPerTile * 4) {
            const int pair = tid >> 2;
            const int sub = tid & 3;
            const int t = pair >> 3;
            const int bj = pair & 7;
            const float * src = x + static_cast<size_t>(t) * x_row_stride + c0 +
                                bj * 32 + sub * 8;
            const float4 v0 = *reinterpret_cast<const float4 *>(src);
            const float4 v1 = *reinterpret_cast<const float4 *>(src + 4);
            float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)),
                             fmaxf(fabsf(v0.z), fabsf(v0.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)),
                                 fmaxf(fabsf(v1.z), fabsf(v1.w))));
            mx = fmaxf(mx, __shfl_xor(mx, 1, 64));
            mx = fmaxf(mx, __shfl_xor(mx, 2, 64));
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            const float s1 = mx * (1.0f / 127.0f);
            const float s0 = v0.x * inv, s1v = v0.y * inv;
            const float s2 = v0.z * inv, s3 = v0.w * inv;
            const float s4 = v1.x * inv, s5 = v1.y * inv;
            const float s6 = v1.z * inv, s7 = v1.w * inv;
            const int h0 = __float2int_rn(s0), h1 = __float2int_rn(s1v);
            const int h2 = __float2int_rn(s2), h3 = __float2int_rn(s3);
            const int h4 = __float2int_rn(s4), h5 = __float2int_rn(s5);
            const int h6 = __float2int_rn(s6), h7 = __float2int_rn(s7);
            const uint32_t ph0 = pack_i8x4(h0, h1, h2, h3);
            const uint32_t ph1 = pack_i8x4(h4, h5, h6, h7);
            const int l0 = __float2int_rn((s0 - __int2float_rn(h0)) * 254.0f);
            const int l1 = __float2int_rn((s1v - __int2float_rn(h1)) * 254.0f);
            const int l2 = __float2int_rn((s2 - __int2float_rn(h2)) * 254.0f);
            const int l3 = __float2int_rn((s3 - __int2float_rn(h3)) * 254.0f);
            const int l4 = __float2int_rn((s4 - __int2float_rn(h4)) * 254.0f);
            const int l5 = __float2int_rn((s5 - __int2float_rn(h5)) * 254.0f);
            const int l6 = __float2int_rn((s6 - __int2float_rn(h6)) * 254.0f);
            const int l7 = __float2int_rn((s7 - __int2float_rn(h7)) * 254.0f);
            const uint32_t pl0 = pack_i8x4(l0, l1, l2, l3);
            const uint32_t pl1 = pack_i8x4(l4, l5, l6, l7);
            act[t][bj][sub * 2 + 0] = ph0;
            act[t][bj][sub * 2 + 1] = ph1;
            act[t][bj][8 + sub * 2 + 0] = pl0;
            act[t][bj][8 + sub * 2 + 1] = pl1;
            if (sub == 0)
                act[t][bj][16] = __float_as_uint(s1 * (1.0f / 254.0f));
        }
        __syncthreads();
        if (active_row) {
            // Q8 block starts at S = rloc*272 + j*34 (4B aligned only for
            // even j); read 9 aligned words and funnel-shift the data bytes.
            const int S = rloc * kRowStride + j * 34;
            const uint16_t hbits = *reinterpret_cast<const uint16_t *>(wraw_buf + S);
            __half hh;
            __builtin_memcpy(&hh, &hbits, 2);
            const float dscale = __half2float(hh);
            const int data_off = S + 2;
            const int start = data_off & ~3;
            const uint32_t sh = static_cast<uint32_t>(data_off & 3) * 8u;
            const uint32_t * wp = reinterpret_cast<const uint32_t *>(wraw_buf + start);
            uint32_t w9[9];
#pragma unroll
            for (int k = 0; k < 8; ++k) w9[k] = wp[k];
            w9[8] = sh ? wp[8] : 0u;
            uint32_t wd[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                wd[k] = __funnelshift_r(w9[k], w9[k + 1], sh);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float sc = dscale * __uint_as_float(act[t][j][16]);
                int32_t shi = 0, slo = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t ah = act[t][j][k];
                    const uint32_t al = act[t][j][8 + k];
                    shi = __builtin_amdgcn_sdot4(ah, wd[k], shi, 0);
                    slo = __builtin_amdgcn_sdot4(al, wd[k], slo, 0);
                }
                int32_t comb = shi;
                const int32_t k254 = 254;
                asm("v_mad_i32_i24 %0, %1, %2, %3"
                    : "=v"(comb) : "v"(comb), "s"(k254), "v"(slo));
                acc[t] = fmaf(sc, static_cast<float>(comb), acc[t]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
#pragma unroll
        for (int t = 0; t < M; ++t) acc[t] += __shfl_xor(acc[t], off, 8);
    if (j == 0 && active_row) {
        if (split <= 1) {
#pragma unroll
            for (int t = 0; t < M; ++t)
                y[static_cast<size_t>(t) * y_row_stride + grow] = acc[t];
        } else {
            float * dst = part + static_cast<size_t>(sp) * M * rows;
#pragma unroll
            for (int t = 0; t < M; ++t)
                dst[static_cast<size_t>(t) * rows + grow] = acc[t];
        }
    }
}

__global__ void smallm_q8_sdot_reduce_kernel(
    const float * __restrict__ part, float * __restrict__ y, int m, int rows,
    int split, int y_row_stride) {
    const size_t total = static_cast<size_t>(m) * rows;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = static_cast<int>(i / rows);
    const int r = static_cast<int>(i - static_cast<size_t>(t) * rows);
    float s = 0.0f;
    for (int sp = 0; sp < split; ++sp)
        s += part[(static_cast<size_t>(sp) * m + t) * rows + r];
    y[static_cast<size_t>(t) * y_row_stride + r] = s;
}

}  // namespace

extern "C" int si_hip_gfx906_qgemm_smallm_q8_sdot_try_on_stream(
    void * stream, const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes, int x_row_stride,
    int y_row_stride) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m < 2 || m > 4) return -1002;
    if ((cols & 255) != 0) return -1003;
    if (row_bytes != static_cast<size_t>(cols / 32) * 34) return -1003;
    if ((row_bytes & 15) != 0) return -1003;
    if (x_row_stride < cols || y_row_stride < rows) return -1004;
    if ((x_row_stride & 3) != 0) return -1004;
    if ((reinterpret_cast<uintptr_t>(w_dev) & 15) != 0) return -1005;
    if ((reinterpret_cast<uintptr_t>(x_dev) & 15) != 0) return -1005;

    const int tiles = cols >> 8;
    const int base_ctas = (rows + 31) / 32;
    int split = (240 + base_ctas - 1) / base_ctas;
    if (split < 1) split = 1;
    if (split > tiles) split = tiles;
    const int tiles_per_split = (tiles + split - 1) / split;
    const int actual_split = (tiles + tiles_per_split - 1) / tiles_per_split;

    float * part = nullptr;
    if (actual_split > 1) {
        const size_t need = static_cast<size_t>(actual_split) * (size_t)m *
                            (size_t)rows;
        constexpr size_t kScratchFloats = 1024 * 1024;  // 4 MiB
        if (need > kScratchFloats) return -1006;
        static float * g_scratch_ptr = nullptr;
        if (!g_scratch_ptr) {
            void * p = nullptr;
            if (hipGetSymbolAddress(&p, g_smallm_q8_sdot_scratch) != hipSuccess ||
                !p)
                return -1007;
            g_scratch_ptr = static_cast<float *>(p);
        }
        part = g_scratch_ptr;
    }

    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    const dim3 grid(static_cast<unsigned>((rows + 31) / 32),
                    static_cast<unsigned>(actual_split));
    if (m == 4)
        smallm_q8_sdot_kernel<4><<<grid, 256, 0, s>>>(
            wb, x_dev, y_dev, part, rows, cols, row_bytes, x_row_stride,
            y_row_stride, actual_split, tiles_per_split);
    else if (m == 3)
        smallm_q8_sdot_kernel<3><<<grid, 256, 0, s>>>(
            wb, x_dev, y_dev, part, rows, cols, row_bytes, x_row_stride,
            y_row_stride, actual_split, tiles_per_split);
    else
        smallm_q8_sdot_kernel<2><<<grid, 256, 0, s>>>(
            wb, x_dev, y_dev, part, rows, cols, row_bytes, x_row_stride,
            y_row_stride, actual_split, tiles_per_split);
    if (actual_split > 1) {
        const size_t total = static_cast<size_t>(m) * (size_t)rows;
        const unsigned rb = static_cast<unsigned>((total + 255) / 256);
        smallm_q8_sdot_reduce_kernel<<<rb, 256, 0, s>>>(
            part, y_dev, m, rows, actual_split, y_row_stride);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
