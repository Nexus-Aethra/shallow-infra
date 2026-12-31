// Shallow Infra gfx906 — fused Q8_0 shared-expert prefill kernels.
//
// Two entry points keep the shared expert within the prefill fast path while
// avoiding separate gate/up reduce + SwiGLU passes and redundant split-K
// workspace traffic:
//   * gate/up: one Q8_0 tiled partial kernel per projection into caller
//     workspace, followed by a single fused reduce+SwiGLU kernel.
//   * down:    Q8_0 tiled kernel with an occupancy-aware split choice (split=1
//     writes directly to the output, no workspace/reduce launch).
// Per-output accumulation order is identical to the generic Q8_0 tile kernel
// for the same split, so with the historical split counts results are
// bit-identical; callers may tune the split via environment.
#include "gemm/gfx906_prefill_gemm_opt.h"

#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kSBN = 64;
constexpr int kSBK = 32;

template <int THREADS_, int TR_, int TC_>
struct SConfig {
    static constexpr int THREADS = THREADS_;
    static constexpr int TR = TR_;
    static constexpr int TC = TC_;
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
};
using SCfgBM32 = SConfig<128, 4, 4>;  // historical BM32 BN64 128-thread path
using SCfgBM64 = SConfig<256, 4, 4>;  // BM64 BN64 256-thread double-token path

__device__ __forceinline__ float sq8_scale_bits(uint16_t hb) {
    __half h;
    __builtin_memcpy(&h, &hb, 2);
    return __half2float(h);
}

template <class C>
__device__ __forceinline__ void s_tile_stage_a(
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
__device__ __forceinline__ void s_tile_store_a(
    float * __restrict__ As, int tid, const float a_f4[C::A_F4][4]) {
#pragma unroll
    for (int u = 0; u < C::A_F4; ++u) {
        const int p = tid + u * C::THREADS;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        __builtin_memcpy(&As[t * C::kAS + kl], &a_f4[u][0], 16);
    }
}

template <class C>
struct SStageB {
    uint32_t q[C::QW];
    uint16_t hb;
    int rl;
    int kb;
};

template <class C>
__device__ __forceinline__ void s_tile_stage_b(
    const uint8_t * __restrict__ wb, size_t row_bytes, int rows, int row0,
    bool full_row, int tid, SStageB<C> & s) {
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
}

template <class C>
__device__ __forceinline__ void s_tile_store_b(
    float * __restrict__ Bs, const SStageB<C> & s) {
    const float d = sq8_scale_bits(s.hb);
#pragma unroll
    for (int j = 0; j < C::E; ++j) {
        const int v = static_cast<int>(
            static_cast<int8_t>((s.q[j >> 2] >> ((j & 3) * 8)) & 0xFFu));
        Bs[(s.kb + j) * C::kBNs + s.rl] = d * static_cast<float>(v);
    }
}

template <class C>
__device__ __forceinline__ void s_tile_compute(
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
                for (int g = 0; g < C::NG; ++g)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][g][j] = fmaf(av, b[g][j], acc[i][g][j]);
            }
        };
        float b0[C::NG][4], b1[C::NG][4];
        load_b(b0, 0);
        load_b(b1, 1);
        fma_k(b0, 0);
        fma_k(b1, 1);
        load_b(b0, 2);
        load_b(b1, 3);
        fma_k(b0, 2);
        fma_k(b1, 3);
    }
}

template <class C>
__device__ __forceinline__ void s_tile_store_out(
    const float acc[C::TR][C::NG][4], float * __restrict__ dst, int rows, int m,
    int row0, int tok0, bool full_row, bool full_tok, int c_tx, int c_ty) {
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

// Always writes partial sums to dst + split*m*rows; callers pass dst=y for
// split==1 output or a workspace otherwise.
// kTag exists only so a second identical instantiation of the 256-thread
// config can be emitted below: with that second instantiation present the
// gfx906 backend keeps the active kernel at 79 VGPR (3 blocks/CU) instead of
// 90 VGPR (2 blocks/CU).  Nothing ever launches kTag == 1.
template <class C, int kTag>
__global__ __launch_bounds__(C::THREADS, 2) void shared_q8_tile_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ dst,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) float As[C::BM * C::kAS];
    __shared__ __align__(16) float Bs[kSBK * C::kBNs];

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
        SStageB<C> b_reg;
        s_tile_stage_a<C>(x, cols, m, tok0, k_start, full_tok, tid, a_reg);
        s_tile_stage_b<C>(wb + static_cast<size_t>(k_start >> 5) * 34, row_bytes,
                          rows, row0, full_row, tid, b_reg);
        s_tile_store_a<C>(As, tid, a_reg);
        s_tile_store_b<C>(Bs, b_reg);
        __syncthreads();
        for (int k0 = k_start; k0 < k_end; k0 += kSBK) {
            const int kn = k0 + kSBK;
            const bool more = (kn < k_end);
            if (more) {
                s_tile_stage_a<C>(x, cols, m, tok0, kn, full_tok, tid, a_reg);
                s_tile_stage_b<C>(wb + static_cast<size_t>(kn >> 5) * 34,
                                  row_bytes, rows, row0, full_row, tid, b_reg);
            }
            s_tile_compute<C>(acc, As, Bs, c_tx, c_ty);
            if (more) {
                __syncthreads();
                s_tile_store_a<C>(As, tid, a_reg);
                s_tile_store_b<C>(Bs, b_reg);
                __syncthreads();
            }
        }
    }
    s_tile_store_out<C>(acc, dst + static_cast<size_t>(split) * m * rows, rows,
                        m, row0, tok0, full_row, full_tok, tid & 15, tid >> 4);
}

__global__ void shared_swiglu_reduce_kernel(
    const float * __restrict__ wg, const float * __restrict__ wu,
    float * __restrict__ out, size_t total, int n_split) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t total4 = total >> 2;
        if (i4 >= total4) return;
        float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 u = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_split; ++k) {
            float4 vg, vu;
            __builtin_memcpy(&vg, wg + static_cast<size_t>(k) * total + i4 * 4, 16);
            __builtin_memcpy(&vu, wu + static_cast<size_t>(k) * total + i4 * 4, 16);
            g.x += vg.x; g.y += vg.y; g.z += vg.z; g.w += vg.w;
            u.x += vu.x; u.y += vu.y; u.z += vu.z; u.w += vu.w;
        }
        float4 r = make_float4(w3::silu_stable_f32(g.x) * u.x,
                               w3::silu_stable_f32(g.y) * u.y,
                               w3::silu_stable_f32(g.z) * u.z,
                               w3::silu_stable_f32(g.w) * u.w);
        __builtin_memcpy(out + i4 * 4, &r, 16);
        return;
    }
    if (i4 >= total) return;
    float g = 0.0f, u = 0.0f;
    for (int k = 0; k < n_split; ++k) {
        g += wg[static_cast<size_t>(k) * total + i4];
        u += wu[static_cast<size_t>(k) * total + i4];
    }
    out[i4] = w3::silu_stable_f32(g) * u;
}

__global__ void shared_reduce_kernel(
    const float * __restrict__ ws, float * __restrict__ y,
    size_t total, int n_split) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t total4 = total >> 2;
        if (i4 >= total4) return;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_split; ++k) {
            float4 v;
            __builtin_memcpy(&v, ws + static_cast<size_t>(k) * total + i4 * 4, 16);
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

int env_split(const char * name, int def) {
    const char * e = std::getenv(name);
    if (!e || !e[0]) return def;
    const int v = std::atoi(e);
    return v > 0 ? v : def;
}

// Split rule of the generic Q8_0 tile path, evaluated with BN=64 row blocks.
// m >= 128 uses a fixed m=512 reference tile count (independent of the actual
// chunk m); m < 128 keeps the historical split for the exact small-chunk path.
int shared_default_split(int rows, int cols, int m, int target_blocks) {
    (void)target_blocks;
    static const bool legacy_env = []() {
        const char * e = std::getenv("SI_PREFILL_SHARED_SPLIT_OLD");
        return e && e[0] == '1';
    }();
    // m < 128 is the exact small-chunk path (sdot is disabled there too);
    // keep its historical split so chunk32 parity is unchanged.  m >= 128
    // uses a fixed reference token-block count independent of m so chunked
    // prefill accumulates in an identical order across chunk sizes.
    const bool legacy = legacy_env || m < 128;
    int n_split = 1;
    if (cols >= 512) {
        const int bb = (rows + kSBN - 1) / kSBN;
        if (bb < 160) {
            int s;
            const int max_s = std::min(32, cols / 128);
            if (legacy) {
                const int target = (bb <= 32) ? 512 : 256;
                s = target / std::max(1, bb);
            } else {
                // Fixed reference token-block count (m=512 at BM=64).
                constexpr int kTokBlocksRef = 512 / 64;
                const int blocks = std::max(1, bb * kTokBlocksRef);
                s = (512 + blocks - 1) / blocks;
            }
            if (s > max_s) s = max_s;
            if (s < 1) s = 1;
            int p = 1;
            if (legacy) {
                while (p * 2 <= s) p *= 2;
            } else {
                while (p < s && p < max_s) p <<= 1;
                if (p > max_s) p = max_s;
            }
            const int kps = ((cols / p) + kSBK - 1) / kSBK * kSBK;
            const int reff = std::max(1, (cols + kps - 1) / kps);
            if (reff > 1) n_split = reff;
        }
    }
    return n_split;
}

// BM64 256-thread tile is bit-identical to the historical BM32 tile (same
// split count and per-output K order) and only used for shapes/m where it
// benchmarks faster.  SI_PREFILL_SHARED_TILE_BM64=0 forces the historical
// BM32 tile, =1 forces the BM64 tile for all shapes/m.
bool shared_bm64_shape_ok(int rows, int cols, int m) {
    if (m < 128) return false;
    return (rows == 512 && cols == 2048) ||
           (rows == 2048 && cols == 512) ||
           (rows == 2048 && cols == 2048) ||
           (rows == 2048 && cols == 1024) ||
           (rows == 8192 && cols == 256) ||
           (rows == 16384 && cols == 256) ||
           (rows == 260 && cols == 8192);
}

int shared_bm64_env() {
    const char * e = std::getenv("SI_PREFILL_SHARED_TILE_BM64");
    if (!e || !e[0]) return -1;
    return std::atoi(e) == 0 ? 0 : 1;
}

template <class C>
int shared_launch_cfg(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                      const float * x, float * dst, int rows, int cols, int m,
                      int n_split, int kps) {
    const dim3 grid(static_cast<unsigned>((rows + C::BN - 1) / C::BN),
                    static_cast<unsigned>(n_split),
                    static_cast<unsigned>((m + C::BM - 1) / C::BM));
    shared_q8_tile_kernel<C, 0><<<grid, C::THREADS, 0, stream>>>(
        wb, row_bytes, x, dst, rows, cols, m, kps, n_split);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}

int shared_launch_tile(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                       const float * x, float * dst, int rows, int cols, int m,
                       int want_split, int * out_reff) {
    int n_split = 1;
    int kps = cols;
    if (cols >= 64 && want_split > 1) {
        kps = ((cols / want_split) + kSBK - 1) / kSBK * kSBK;
        if (kps < kSBK) kps = kSBK;
        n_split = std::max(1, (cols + kps - 1) / kps);
    }
    if (out_reff) *out_reff = n_split;
    static const int bm64_env = shared_bm64_env();
    if (bm64_env == 1 || (bm64_env != 0 && shared_bm64_shape_ok(rows, cols, m)))
        return shared_launch_cfg<SCfgBM64>(stream, wb, row_bytes, x, dst, rows,
                                           cols, m, n_split, kps);
    return shared_launch_cfg<SCfgBM32>(stream, wb, row_bytes, x, dst, rows,
                                       cols, m, n_split, kps);
}

template __global__ void shared_q8_tile_kernel<SCfgBM64, 1>(
    const uint8_t *, size_t, const float *, float *, int, int, int, int, int);

}  // namespace

extern "C" int si_hip_gfx906_prefill_shared_gate_up_f32(
    void * stream_handle, const float * x, const void * gate_w,
    const void * up_w, float * hidden_ff, float * ws, size_t ws_floats,
    int hidden, int ff, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !x || !gate_w || !up_w || !hidden_ff) return -1001;
    if (hidden <= 0 || ff <= 0 || m <= 0 || (hidden & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(hidden / 32) * 34;
    if (row_bytes != expect) return -1003;
    if (!ws) return -1004;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const int def_s = shared_default_split(ff, hidden, m, 256);
    int want = env_split("SI_PREFILL_SHARED_SPLIT_GU", def_s);
    const size_t total = static_cast<size_t>(m) * ff;
    // Ensure workspace can hold both projections for the chosen split.
    while (want > 1) {
        int kps = ((hidden / want) + kSBK - 1) / kSBK * kSBK;
        const int reff = std::max(1, (hidden + kps - 1) / kps);
        if (2ull * static_cast<size_t>(reff) * total <= ws_floats) break;
        want >>= 1;
    }
    int reff = 1;
    float * wg = ws;
    int rc = shared_launch_tile(stream, static_cast<const uint8_t *>(gate_w),
                                row_bytes, x, wg, ff, hidden, m, want, &reff);
    if (rc != 0) return rc;
    float * wu = ws + static_cast<size_t>(reff) * total;
    if (2ull * static_cast<size_t>(reff) * total > ws_floats) return -1004;
    int reff_u = 1;
    rc = shared_launch_tile(stream, static_cast<const uint8_t *>(up_w),
                            row_bytes, x, wu, ff, hidden, m, want, &reff_u);
    if (rc != 0 || reff_u != reff) return rc != 0 ? rc : -1005;
    const unsigned blocks =
        static_cast<unsigned>((total + 255) / 256);
    shared_swiglu_reduce_kernel<<<blocks, 256, 0, stream>>>(
        wg, wu, hidden_ff, total, reff);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_prefill_shared_down_f32(
    void * stream_handle, const void * down_w, const float * hidden_ff,
    float * out, float * ws, size_t ws_floats, int hidden, int ff, int m,
    size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !down_w || !hidden_ff || !out) return -1001;
    if (hidden <= 0 || ff <= 0 || m <= 0 || (ff & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(ff / 32) * 34;
    if (row_bytes != expect) return -1003;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const size_t total = static_cast<size_t>(m) * hidden;
    const int def_s = shared_default_split(hidden, ff, m, 256);
    int want = env_split("SI_PREFILL_SHARED_SPLIT_DOWN", def_s);
    if (want <= 1 || !ws) {
        int reff = 1;
        return shared_launch_tile(stream, static_cast<const uint8_t *>(down_w),
                                  row_bytes, hidden_ff, out, hidden, ff, m, 1,
                                  &reff);
    }
    int kps = ((ff / want) + kSBK - 1) / kSBK * kSBK;
    int reff = std::max(1, (ff + kps - 1) / kps);
    while (reff > 1 && static_cast<size_t>(reff) * total > ws_floats) {
        want >>= 1;
        if (want < 2) { reff = 1; break; }
        kps = ((ff / want) + kSBK - 1) / kSBK * kSBK;
        reff = std::max(1, (ff + kps - 1) / kps);
    }
    if (reff <= 1) {
        int r1 = 1;
        return shared_launch_tile(stream, static_cast<const uint8_t *>(down_w),
                                  row_bytes, hidden_ff, out, hidden, ff, m, 1,
                                  &r1);
    }
    int r_eff = 1;
    int rc = shared_launch_tile(stream, static_cast<const uint8_t *>(down_w),
                                row_bytes, hidden_ff, ws, hidden, ff, m, want,
                                &r_eff);
    if (rc != 0) return rc;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    shared_reduce_kernel<<<blocks, 256, 0, stream>>>(ws, out, total, r_eff);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
