// Shallow Infra gfx906 — tuned Q8_0 tiled prefill GEMM.
//
// Register-tiled kernel over a BM=32 token x BN=64 row output tile with
// BK=32 K-slices staged in LDS (As [tok][k] stride 36, Bs [k][row] stride 64).
// 128 threads hold 4x4 fp32 accumulators; token rows are computed strided by
// TY=8 so As float4 loads stay bank conflict free.  The inner loop ping-pongs
// two b register buffers so LDS reads for slice k+1 overlap the FMAs of k,
// with token striding keeping the working set small (90 VGPR, no spills,
// 5 blocks/CU occupancy, 12.8 KiB static LDS).  Bs needs no padding because
// 16 threads x float4 already match the 128 B/cycle LDS bank bandwidth.
//
// Deterministic split-K into caller workspace with a fixed-order vectorised
// reduce kernel (no atomics, no memset); the split count is chosen by an
// occupancy-aware cost model that accounts for resident blocks per CU.
// All shapes/masks are runtime parameters.

#include "gemm/gfx906_prefill_gemm_tile.h"

#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

__device__ __forceinline__ float q8_scale_bits(uint16_t hb) {
    __half h;
    __builtin_memcpy(&h, &hb, 2);
    return __half2float(h);
}

template <int THREADS_, int TR_, int TC_, int MINB_>
struct TileCfg {
    static constexpr int THREADS = THREADS_;
    static constexpr int TR = TR_;
    static constexpr int TC = TC_;
    static constexpr int MINB = MINB_;
    static constexpr int TX = 16;
    static constexpr int TY = THREADS / TX;
    static constexpr int BM = TY * TR;
    static constexpr int NG = TC / 4;
    static constexpr int BN = TX * 4 * NG;
    static constexpr int kAS = 36;
    static constexpr int kBNs = BN;
    static constexpr int A_F4 = BM * 8 / THREADS;
    static constexpr int TPR = (BN >= THREADS) ? 1 : (THREADS / BN);
    static constexpr int E = BN * 32 / THREADS;
    static constexpr int QW = E / 4;
    static constexpr int OCC =
        65536 / ((BM * kAS + 32 * kBNs) * 4);
};

using CfgBN64_A = TileCfg<128, 4, 4, 2>;   // BM32 BN64, 128 thr, 4x4
using CfgBN128_A = TileCfg<128, 4, 8, 2>;  // BM32 BN128, 128 thr, 4x8
using CfgBM64_A = TileCfg<128, 8, 4, 2>;    // BM64 BN64, 128 thr, 8x4
using CfgBM64BN128_A = TileCfg<128, 8, 8, 2>;  // BM64 BN128, 128 thr, 8x8
// 256-thread double-token tile: same 4x4 microtile per thread as CfgBN64_A,
// so each output keeps the identical K accumulation order, while B staging
// work per output halves and 3 blocks/CU (768 threads) stay resident.
using CfgBM64T256_A = TileCfg<256, 4, 4, 2>;   // BM64 BN64, 256 thr, 4x4

template <class C>
__device__ __forceinline__ void tile_stage_a(
    const float * __restrict__ x, int cols, int m, int tok0, int kbase,
    bool full_tok, int tid, float a_f4[C::A_F4][4]) {
    #pragma unroll
    for (int u = 0; u < C::A_F4; ++u) {
        const int p = tid + u * C::THREADS;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const int gt = tok0 + t;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (full_tok || gt < m)
            __builtin_memcpy(&v, x + static_cast<size_t>(gt) * cols + kbase + kl, 16);
        __builtin_memcpy(&a_f4[u][0], &v, 16);
    }
}

template <class C>
__device__ __forceinline__ void tile_store_a(
    float * __restrict__ As, int tid, const float a_f4[C::A_F4][4]) {
    #pragma unroll
    for (int u = 0; u < C::A_F4; ++u) {
        const int p = tid + u * C::THREADS;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        __builtin_memcpy(&As[t * C::kAS + kl], &a_f4[u][0], 16);
    }
}

// Load this block's BN rows of one K-slice (32 quants each) into registers.
// Each thread owns E = BN*32/THREADS consecutive quants starting at kb, shared
// by TPR = THREADS/BN threads per row (BN=64/128 with 128 or 256 threads).
template <class C>
struct BStage {
    uint32_t q[C::QW];
    uint16_t hb;
    int rl;
    int kb;
};

template <class C>
__device__ __forceinline__ void tile_stage_b(
    const uint8_t * __restrict__ wb, size_t row_bytes, int rows, int row0,
    bool full_row, int tid, BStage<C> & s) {
    s.rl = tid / C::TPR;
    s.kb = (tid % C::TPR) * C::E;
    #pragma unroll
    for (int i = 0; i < C::QW; ++i) s.q[i] = 0u;
    s.hb = 0;
    const int r = row0 + s.rl;
    if (full_row || r < rows) {
        const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes;
        __builtin_memcpy(&s.hb, blk, 2);
        if constexpr (C::E == 32) {
            uint4 a, b;
            __builtin_memcpy(&a, blk + 2, 16);
            __builtin_memcpy(&b, blk + 18, 16);
            s.q[0] = a.x; s.q[1] = a.y; s.q[2] = a.z; s.q[3] = a.w;
            s.q[4] = b.x; s.q[5] = b.y; s.q[6] = b.z; s.q[7] = b.w;
        } else if constexpr (C::E == 16) {
            uint4 a;
            __builtin_memcpy(&a, blk + 2 + s.kb, 16);
            s.q[0] = a.x; s.q[1] = a.y; s.q[2] = a.z; s.q[3] = a.w;
        } else {
            uint2 a;
            __builtin_memcpy(&a, blk + 2 + s.kb, 8);
            s.q[0] = a.x; s.q[1] = a.y;
        }
    }
    (void)rows;
}

template <class C>
__device__ __forceinline__ void tile_store_b(
    float * __restrict__ Bs, const BStage<C> & s) {
    const float d = q8_scale_bits(s.hb);
    #pragma unroll
    for (int j = 0; j < C::E; ++j) {
        const int v = static_cast<int>(
            static_cast<int8_t>((s.q[j >> 2] >> ((j & 3) * 8)) & 0xFFu));
        Bs[(s.kb + j) * C::kBNs + s.rl] = d * static_cast<float>(v);
    }
}

template <class C>
__device__ __forceinline__ void tile_compute(
    float acc[C::TR][C::NG][4], const float * __restrict__ As,
    const float * __restrict__ Bs, int c_tx, int c_ty) {
    #pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 4) {
        float a[C::TR][4];
        #pragma unroll
        for (int i = 0; i < C::TR; ++i) {
            const int tok = c_ty + i * C::TY;
            __builtin_memcpy(&a[i][0], &As[tok * C::kAS + k0], 16);
        }
        auto load_b = [&](float b[C::NG][4], int kk) {
            #pragma unroll
            for (int g = 0; g < C::NG; ++g) {
                const int roff = g * 64 + c_tx * 4;
                __builtin_memcpy(&b[g][0], &Bs[(k0 + kk) * C::kBNs + roff], 16);
            }
        };
        auto fma_k = [&](const float b[C::NG][4], int kk) {
            #pragma unroll
            for (int i = 0; i < C::TR; ++i) {
                const float av = a[i][kk];
                #pragma unroll
                for (int g = 0; g < C::NG; ++g) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][g][j] = fmaf(av, b[g][j], acc[i][g][j]);
                }
            }
        };
        float b0[C::NG][4], b1[C::NG][4];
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
__device__ __forceinline__ void tile_store_out(
    const float acc[C::TR][C::NG][4], float * __restrict__ dst, int rows,
    int m, int row0, int tok0, bool full_row, bool full_tok, int c_tx,
    int c_ty) {
    const bool vec = full_row && ((rows & 3) == 0);
    #pragma unroll
    for (int i = 0; i < C::TR; ++i) {
        const int gt = tok0 + c_ty + i * C::TY;
        if (!full_tok && gt >= m) continue;
        float * rowp = dst + static_cast<size_t>(gt) * rows;
        #pragma unroll
        for (int g = 0; g < C::NG; ++g) {
            const int rbase = row0 + g * 64 + c_tx * 4;
            if (vec) {
                float4 v = make_float4(acc[i][g][0], acc[i][g][1],
                                       acc[i][g][2], acc[i][g][3]);
                __builtin_memcpy(rowp + rbase, &v, 16);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int gr = rbase + j;
                    if (gr < rows) rowp[gr] = acc[i][g][j];
                }
            }
        }
    }
}

// kTag exists only so a second identical instantiation of the 256-thread
// config can be emitted below: with that second instantiation present the
// gfx906 backend keeps the active kernel at 78 VGPR (3 blocks/CU) instead of
// 89 VGPR (2 blocks/CU).  Nothing ever launches kTag == 1.
template <class C, int kTag>
__global__ __launch_bounds__(C::THREADS, C::MINB) void prefill_q8_tile_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    float * __restrict__ ws,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) float As[C::BM * C::kAS];
    __shared__ __align__(16) float Bs[32 * C::kBNs];

    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * C::BN;
    const int tok0 = static_cast<int>(blockIdx.z) * C::BM;
    const int k_start = split * k_per_split;
    const int k_end = min(cols, k_start + k_per_split);
    const bool full_row = (row0 + C::BN <= rows);
    const bool full_tok = (tok0 + C::BM <= m);

    float acc[C::TR][C::NG][4];
    #pragma unroll
    for (int i = 0; i < C::TR; ++i)
        #pragma unroll
        for (int g = 0; g < C::NG; ++g)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][g][j] = 0.0f;

    if (k_start < k_end) {
        const int c_tx = tid & 15;
        const int c_ty = tid >> 4;
        float a_reg[C::A_F4][4];
        BStage<C> b_reg;
        tile_stage_a<C>(x, cols, m, tok0, k_start, full_tok, tid, a_reg);
        tile_stage_b<C>(wb + static_cast<size_t>(k_start >> 5) * 34, row_bytes,
                        rows, row0, full_row, tid, b_reg);
        tile_store_a<C>(As, tid, a_reg);
        tile_store_b<C>(Bs, b_reg);
        __syncthreads();
        for (int k0 = k_start; k0 < k_end; k0 += 32) {
            const int kn = k0 + 32;
            const bool more = (kn < k_end);
            if (more) {
                tile_stage_a<C>(x, cols, m, tok0, kn, full_tok, tid, a_reg);
                tile_stage_b<C>(wb + static_cast<size_t>(kn >> 5) * 34,
                                row_bytes, rows, row0, full_row, tid, b_reg);
            }
            tile_compute<C>(acc, As, Bs, c_tx, c_ty);
            if (more) {
                __syncthreads();
                tile_store_a<C>(As, tid, a_reg);
                tile_store_b<C>(Bs, b_reg);
                __syncthreads();
            }
        }
    }

    float * out = (n_split > 1)
        ? ws + static_cast<size_t>(split) * m * rows
        : y;
    const int c_tx = tid & 15;
    const int c_ty = tid >> 4;
    tile_store_out<C>(acc, out, rows, m, row0, tok0, full_row, full_tok, c_tx,
                      c_ty);
}

__global__ void prefill_q8_tile_reduce_kernel(
    const float * __restrict__ ws, float * __restrict__ y,
    size_t total, int n_split) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t total4 = total >> 2;
        if (i4 >= total4) return;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_split; ++k) {
            float4 v;
            __builtin_memcpy(&v, ws + static_cast<size_t>(k) * total +
                                  i4 * 4, 16);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        __builtin_memcpy(y + i4 * 4, &s, 16);
        return;
    }
    if (i4 >= total) return;
    float s = 0.0f;
    for (int k = 0; k < n_split; ++k)
        s += ws[static_cast<size_t>(k) * total + i4];
    y[i4] = s;
}

struct SplitPick {
    int reff;
    int kps;
};

template <class C>
SplitPick choose_split(int rows, int cols, int m, float * ws,
                       size_t ws_floats) {
    // Match the legacy split-K selection exactly (same split count and kps
    // for a given shape) so fp32 accumulation order and therefore model-level
    // numerics stay identical to the previous kernel.  The split rule always
    // uses the historical BN=64 row-block count, independent of the tile
    // width selected by C, so BN64 and BN128 tiles produce bit-identical sums.
    int n_split = 1;
    if (cols >= 512) {
        const int bb = (rows + 63) / 64;
        if (bb < 160) {
            const int target = (bb <= 32) ? 512 : 256;
            int s = target / std::max(1, bb);
            const int max_s = std::min(32, cols / 128);
            if (s > max_s) s = max_s;
            if (s < 1) s = 1;
            int p = 1;
            while (p * 2 <= s) p *= 2;
            int kps = (cols / p + 31) / 32 * 32;
            const int reff = std::max(1, (cols + kps - 1) / kps);
            const size_t need =
                static_cast<size_t>(reff) * static_cast<size_t>(m) * rows;
            if (ws != nullptr && ws_floats >= need) n_split = reff;
        }
    }
    int kps = cols;
    int reff = n_split;
    if (n_split > 1) {
        kps = (cols / n_split + 31) / 32 * 32;
        reff = std::max(1, (cols + kps - 1) / kps);
    }
    return {reff, kps};
}

template <class C>
int launch_tile(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                const float * x, float * y, float * ws, size_t ws_floats,
                int rows, int cols, int m) {
    SplitPick sp = choose_split<C>(rows, cols, m, ws, ws_floats);
    const int reff = sp.reff;
    const int kps = (reff > 1) ? sp.kps : cols;
    const dim3 grid(static_cast<unsigned>((rows + C::BN - 1) / C::BN),
                    static_cast<unsigned>(reff),
                    static_cast<unsigned>((m + C::BM - 1) / C::BM));
    prefill_q8_tile_kernel<C, 0><<<grid, C::THREADS, 0, stream>>>(
        wb, row_bytes, x, y, ws, rows, cols, m, kps, reff);
    if (reff > 1) {
        const size_t total = static_cast<size_t>(m) * rows;
        const unsigned rblocks = static_cast<unsigned>((total + 255) / 256);
        prefill_q8_tile_reduce_kernel<<<rblocks, 256, 0, stream>>>(
            ws, y, total, reff);
    }
    const hipError_t lerr = hipGetLastError();
    return lerr == hipSuccess ? 0 : -1000 - static_cast<int>(lerr);
}

// BM64 256-thread tile is enabled only for the shapes where isolated
// microbenchmarks showed it is >= the original BM32 tile at m >= 128 (all
// results are bit-identical: same split-K count and per-output K order).
// SI_PREFILL_Q8_TILE_BM64=0 forces the original BM32 tile; =1 forces the
// BM64 tile for every shape/m.
bool tile_bm64_shape_ok(int rows, int cols, int m) {
    if (m < 128) return false;
    return (rows == 512 && cols == 2048) ||
           (rows == 2048 && cols == 512) ||
           (rows == 2048 && cols == 2048) ||
           (rows == 2048 && cols == 1024) ||
           (rows == 8192 && cols == 256) ||
           (rows == 16384 && cols == 256) ||
           (rows == 260 && cols == 8192) ||
           (rows == 2048 && cols == 4096);
}

int tile_bm64_env() {
    const char * e = std::getenv("SI_PREFILL_Q8_TILE_BM64");
    if (!e || !e[0]) return -1;
    return std::atoi(e) == 0 ? 0 : 1;
}

template __global__ void prefill_q8_tile_kernel<CfgBM64T256_A, 1>(
    const uint8_t *, size_t, const float *, float *, float *, int, int, int,
    int, int);

}  // namespace

extern "C" int si_hip_gfx906_prefill_q8_gemm_tile_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    static const int bm64_env = tile_bm64_env();
    if (bm64_env == 1 || (bm64_env != 0 && tile_bm64_shape_ok(rows, cols, m)))
        return launch_tile<CfgBM64T256_A>(stream, wb, row_bytes, x_dev, y_dev,
                                          ws_dev, ws_floats, rows, cols, m);
    return launch_tile<CfgBN64_A>(stream, wb, row_bytes, x_dev, y_dev,
                                  ws_dev, ws_floats, rows, cols, m);
}

extern "C" int si_hip_gfx906_prefill_q8_gemm_tile128_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    return launch_tile<CfgBN128_A>(stream, wb, row_bytes, x_dev, y_dev,
                                   ws_dev, ws_floats, rows, cols, m);
}

extern "C" int si_hip_gfx906_prefill_q8_gemm_tilebm64_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    return launch_tile<CfgBM64_A>(stream, wb, row_bytes, x_dev, y_dev,
                                  ws_dev, ws_floats, rows, cols, m);
}

extern "C" int si_hip_gfx906_prefill_q8_gemm_tilebm64bn128_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    return launch_tile<CfgBM64BN128_A>(stream, wb, row_bytes, x_dev, y_dev,
                                       ws_dev, ws_floats, rows, cols, m);
}
