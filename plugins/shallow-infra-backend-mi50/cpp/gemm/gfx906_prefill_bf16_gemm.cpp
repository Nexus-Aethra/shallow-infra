// Shallow Infra gfx906 — tiled BF16 (w_type=30) prefill GEMM.
//
// y[m][rows] = x[m][cols] * dequant(W[rows][cols])^T for row-major BF16
// weights and FP32 x/y.  One 128-thread block computes a BM=32 token x BN row
// tile (BN=32 or 64) with 4x(BN/16) fp32 register accumulators over BK=32
// K-slices staged in LDS (As [tok][k] stride 36 floats, Bs [k][row] stride
// BN floats).  Each thread loads its BF16 weights per slice with 16 B vector
// loads on the fast path and expands them to FP32 by a 16-bit left shift, so
// the old one-warp-per-row kernel's repeated activation re-reads disappear.
//
// The BN=32 variant doubles block parallelism for narrow-row / small-m
// projections (e.g. indexer weights) where BN=64 leaves most CUs idle; the
// dispatcher picks BN=32 when the BN=64 grid is too small to fill the GPU.
//
// Deterministic (fixed K order per output), no atomics, no workspace.
// All shapes/strides are runtime parameters.

#include "gemm/gfx906_prefill_bf16_gemm.h"
#include "gemm/gfx906_prefill_bf16_smallm.h"

#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kBK = 32;
constexpr int kAS = 36;

template <int BN_, int BM_>
struct Bf16Cfg {
    static constexpr int BN = BN_;
    static constexpr int BM = BM_;
    static constexpr int THREADS = BM_ * 4;
    static constexpr int TC = BN / 16;                // rows/thread: 2 or 4
    static constexpr int kBNs = BN;
    // For the 256-thread BM64 tile, keep the 128-thread B-loader mapping so
    // each B thread still loads a full 32 B (2x16 B) sector per row.
    static constexpr int B_THREADS =
        (BN == 64 && BM_ >= 64) ? 128 : THREADS;
    static constexpr int COLS = BN * kBK / B_THREADS; // bf16 per B thread
    static constexpr int NW = COLS / 2;               // packed u32 (2 bf16)
    static constexpr int NVEC = COLS / 8;             // 16 B vectors: 1 or 2
    static constexpr int BN_LOG = (BN == 64) ? 6 : 5;
    static constexpr int TOK_STRIDE = BM_ / 4;
};

using CfgBN64 = Bf16Cfg<64, 32>;
using CfgBN64M64 = Bf16Cfg<64, 64>;
using CfgBN32 = Bf16Cfg<32, 32>;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

template <class C>
struct Bf16StageRegs {
    float4 a[2];
    uint32_t w[C::NW];
};

template <class C>
__device__ __forceinline__ void bf16_stage_load(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, int rows, int cols, int m, int row0,
    int tok0, int k0, bool full_row, bool full_tok, bool fast_load, int tid,
    Bf16StageRegs<C> & s) {
    // As: 32 tokens x 32 cols = 256 float4 tasks, 2 per thread.
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * C::THREADS;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const int gt = tok0 + t;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gt < m && k0 + kl < cols) {
            if (fast_load && (k0 + kl + 4 <= cols)) {
                __builtin_memcpy(&v,
                                 x + static_cast<size_t>(gt) * cols + k0 + kl,
                                 16);
            } else {
                const int rem = cols - (k0 + kl);
                float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int j = 0; j < 4 && j < rem; ++j)
                    tmp[j] = x[static_cast<size_t>(gt) * cols + k0 + kl + j];
                v = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        s.a[u] = v;
    }
    // Bs: BN rows x 32 cols; thread handles row rl and COLS columns.
    const int rl = tid & (C::BN - 1);
    const int cgrp = tid >> C::BN_LOG;
    const int r = row0 + rl;
    const int cbase = k0 + cgrp * C::COLS;
    #pragma unroll
    for (int j = 0; j < C::NW; ++j) s.w[j] = 0u;
    if ((C::B_THREADS == C::THREADS || tid < C::B_THREADS) &&
        (full_row || r < rows)) {
        const uint8_t * rowp = wb + static_cast<size_t>(r) * row_bytes;
        if (fast_load && cbase + C::COLS <= cols &&
            (reinterpret_cast<uintptr_t>(rowp) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            const uint4 * wp =
                reinterpret_cast<const uint4 *>(rowp + cbase * 2);
            #pragma unroll
            for (int v = 0; v < C::NVEC; ++v) {
                const uint4 q = wp[v];
                s.w[v * 4 + 0] = q.x;
                s.w[v * 4 + 1] = q.y;
                s.w[v * 4 + 2] = q.z;
                s.w[v * 4 + 3] = q.w;
            }
        } else {
            const uint8_t * colp = rowp + static_cast<size_t>(cbase) * 2;
            const int rem = cols - cbase;
            uint16_t tmp[C::COLS];
            #pragma unroll
            for (int j = 0; j < C::COLS; ++j) tmp[j] = 0;
            for (int j = 0; j < C::COLS && j < rem; ++j)
                __builtin_memcpy(&tmp[j], colp + j * 2, 2);
            #pragma unroll
            for (int j = 0; j < C::NW; ++j)
                s.w[j] = static_cast<uint32_t>(tmp[2 * j]) |
                         (static_cast<uint32_t>(tmp[2 * j + 1]) << 16);
        }
    }
}

template <class C>
__device__ __forceinline__ void bf16_stage_store(
    float * __restrict__ As, float * __restrict__ Bs, int tid,
    const Bf16StageRegs<C> & s) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * C::THREADS;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        __builtin_memcpy(&As[t * kAS + kl], &s.a[u], 16);
    }
    if (C::B_THREADS != C::THREADS && tid >= C::B_THREADS) return;
    const int rl = tid & (C::BN - 1);
    const int cgrp = tid >> C::BN_LOG;
    const int kb = cgrp * C::COLS;
    #pragma unroll
    for (int j = 0; j < C::NW; ++j) {
        const uint32_t w = s.w[j];
        Bs[(kb + 2 * j) * C::kBNs + rl] = bf16_bits_to_f32(w & 0xFFFFu);
        Bs[(kb + 2 * j + 1) * C::kBNs + rl] =
            bf16_bits_to_f32(static_cast<uint16_t>(w >> 16));
    }
}

template <class C>
__device__ __forceinline__ void bf16_compute(
    float acc[4][C::TC], const float * __restrict__ As,
    const float * __restrict__ Bs, int c_tx, int c_ty) {
    #pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 4) {
        float a[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = c_ty + i * C::TOK_STRIDE;
            __builtin_memcpy(&a[i][0], &As[tok * kAS + k0], 16);
        }
        auto load_b = [&](float b[C::TC], int kk) {
            __builtin_memcpy(&b[0],
                             &Bs[(k0 + kk) * C::kBNs + c_tx * C::TC],
                             sizeof(float) * C::TC);
        };
        auto fma_k = [&](const float b[C::TC], int kk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float av = a[i][kk];
                #pragma unroll
                for (int j = 0; j < C::TC; ++j)
                    acc[i][j] = fmaf(av, b[j], acc[i][j]);
            }
        };
        float b0[C::TC], b1[C::TC];
        load_b(b0, 0);
        load_b(b1, 1);
        fma_k(b0, 0);
        load_b(b0, 2);
        fma_k(b1, 1);
        load_b(b1, 3);
        fma_k(b0, 2);
        fma_k(b1, 3);
    }
}

template <class C>
__device__ __forceinline__ void bf16_store_out(
    const float acc[4][C::TC], float * __restrict__ dst, int rows, int m,
    int row0, int tok0, bool full_row, bool full_tok, int c_tx, int c_ty) {
    const bool vec = full_row && ((rows & (C::TC - 1)) == 0) &&
                     (tok0 + c_ty + 24 < m);
    if (vec) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gt = tok0 + c_ty + i * C::TOK_STRIDE;
            __builtin_memcpy(dst + static_cast<size_t>(gt) * rows + row0 +
                                 c_tx * C::TC,
                             &acc[i][0], sizeof(float) * C::TC);
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty + i * C::TOK_STRIDE;
        if (!full_tok && gt >= m) continue;
        float * rowp = dst + static_cast<size_t>(gt) * rows;
        #pragma unroll
        for (int j = 0; j < C::TC; ++j) {
            const int gr = row0 + c_tx * C::TC + j;
            if (full_row || gr < rows) rowp[gr] = acc[i][j];
        }
    }
}

template <class C>
__global__ __launch_bounds__(C::THREADS, 2) void prefill_bf16_gemm_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    int rows, int cols, int m) {
    __shared__ __align__(16) float As[C::BM * kAS];
    __shared__ __align__(16) float Bs[kBK * C::kBNs];

    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.x) * C::BN;
    const int tok0 = static_cast<int>(blockIdx.z) * C::BM;
    const bool full_row = (row0 + C::BN <= rows);
    const bool full_tok = (tok0 + C::BM <= m);
    const bool fast_load = ((cols & 3) == 0) && ((cols & 15) == 0);

    float acc[4][C::TC];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < C::TC; ++j) acc[i][j] = 0.0f;

    Bf16StageRegs<C> regs;
    bf16_stage_load<C>(wb, row_bytes, x, rows, cols, m, row0, tok0, 0,
                       full_row, full_tok, fast_load, tid, regs);
    bf16_stage_store<C>(As, Bs, tid, regs);
    __syncthreads();
    for (int k0 = 0; k0 < cols; k0 += kBK) {
        const int kn = k0 + kBK;
        const bool more = (kn < cols);
        if (more)
            bf16_stage_load<C>(wb, row_bytes, x, rows, cols, m, row0, tok0,
                               kn, full_row, full_tok, fast_load, tid, regs);
        const int c_tx = tid & 15;
        const int c_ty = tid >> 4;
        bf16_compute<C>(acc, As, Bs, c_tx, c_ty);
        if (more) {
            __syncthreads();
            bf16_stage_store<C>(As, Bs, tid, regs);
            __syncthreads();
        }
    }
    bf16_store_out<C>(acc, y, rows, m, row0, tok0, full_row, full_tok,
                      tid & 15, tid >> 4);
}

template <class C>
int launch_bf16(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                const float * x, float * y, int rows, int cols, int m) {
    const dim3 grid(static_cast<unsigned>((rows + C::BN - 1) / C::BN), 1,
                    static_cast<unsigned>((m + C::BM - 1) / C::BM));
    prefill_bf16_gemm_kernel<C><<<grid, C::THREADS, 0, stream>>>(
        wb, row_bytes, x, y, rows, cols, m);
    const hipError_t lerr = hipGetLastError();
    return lerr == hipSuccess ? 0 : -1000 - static_cast<int>(lerr);
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_bf16_gemm_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 0) return -1002;
    if (row_bytes < static_cast<size_t>(cols) * 2) return -1002;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    static const bool fast_smallm_on = [] {
        const char * e = std::getenv("SI_BF16_SMALLM_FAST");
        return !(e && e[0] == '0');
    }();
    if (fast_smallm_on && m >= 2 && m <= 4 && rows <= 1024 &&
        (cols & 31) == 0 &&
        si_hip_gfx906_prefill_bf16_smallm_fast_on_stream(
            stream_handle, w_dev, x_dev, y_dev, rows, cols, m, row_bytes) == 0)
        return 0;
    // The naive small-M kernel is slower than the tiled path for m=2..4 on
    // gfx906 (about 3 ms/verify round in MTP), so keep it opt-in.
    static const bool smallm_on = [] {
        const char * e = std::getenv("SI_BF16_SMALLM");
        return e && e[0] == '1';
    }();
    if (smallm_on && m >= 2 && m <= 4 &&
        si_hip_gfx906_prefill_bf16_smallm_on_stream(
            stream_handle, w_dev, x_dev, y_dev, rows, cols, m, row_bytes) == 0)
        return 0;
    // BN=32 doubles block parallelism when the BN=64 grid would underfill the
    // GPU (small rows or small token batches).
    const long blocks64 =
        static_cast<long>((rows + 63) / 64) * static_cast<long>((m + 31) / 32);
    const bool use32 = blocks64 < 128;
    const bool force64 = [] {
        const char * e = std::getenv("SI_PREFILL_BF16_BN64");
        return e && e[0] == '1';
    }();
    if (use32 && !force64)
        return launch_bf16<CfgBN32>(stream, wb, row_bytes, x_dev, y_dev, rows,
                                    cols, m);
    // BM64/256-thread tile: halves weight re-reads across token blocks with
    // identical per-output K order (bit-identical results).  Only used when
    // m is a multiple of 64 (full token tiles) and large enough to fill the
    // GPU; chunk32/odd tail chunks stay on the BM32 tile.
    static const bool force_bm32 = [] {
        const char * e = std::getenv("SI_PREFILL_BF16_BM32");
        return e && e[0] == '1';
    }();
    if (!force_bm32 && m >= 128 && (m & 63) == 0)
        return launch_bf16<CfgBN64M64>(stream, wb, row_bytes, x_dev, y_dev,
                                       rows, cols, m);
    return launch_bf16<CfgBN64>(stream, wb, row_bytes, x_dev, y_dev, rows, cols,
                                m);
}
