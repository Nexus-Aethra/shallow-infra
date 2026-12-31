// Shallow Infra gfx906 — packed FP16 (v_dot2_f32_f16) Q8_0 prefill GEMM.
//
// Same BM=32 token x BN=64/128 row x BK=32 K-slice tiling as the FP32 tile
// kernel, but activations and dequantized weights are staged in LDS as FP16
// (half the LDS footprint/bandwidth) and the inner loop uses the gfx906
// packed half2 dot product instruction (v_dot2_f32_f16) which performs two
// half multiplies into an FP32 accumulator per instruction.
//
// Layout details that keep the LDS reads bank-conflict free:
//   * As[tok][k] uses a 36-half stride (72 B, 8 B aligned) so token rows are
//     staggered across banks and 4-half groups store as one 8 B packet.
//   * Bs[kpair][row] stores a half2 (b[2j],b[2j+1]) per row; threads own rows
//     strided by 16 (c_tx + g*16) so the 16 tx lanes read 16 consecutive
//     half2 words (distinct banks) for each g; the BN=64 padding of 2 half2
//     separates the two staging half-rows.
//   * Every accumulator is FP32 and the K reduction order is fixed, so the
//     kernel is deterministic.  Split-K uses caller workspace + reduce kernel,
//     no atomics and no memset.
//
// All shapes are runtime parameters; Q8_0 34 B blocks are read with
// __builtin_memcpy (never unaligned typed loads).

#include "gemm/gfx906_prefill_gemm_f16.h"

#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

__device__ __forceinline__ float q8_scale_bits(uint16_t hb) {
    __half h;
    __builtin_memcpy(&h, &hb, 2);
    return __half2float(h);
}

__device__ __forceinline__ float fdot2_acc(__half2 a, __half2 b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, 0);
}

template <int BN_, int MINB_>
struct F16Cfg {
    static constexpr int THREADS = 128;
    static constexpr int TX = 16;
    static constexpr int TY = THREADS / TX;  // 8
    static constexpr int BM = 32;
    static constexpr int TR = 4;              // tokens per thread: TY*TR=32
    static constexpr int BN = BN_;
    static constexpr int TC = BN / TX;        // 4 (BN64) or 8 (BN128)
    static constexpr int MINB = MINB_;
    static constexpr int kASH = 36;           // halfs per token row (32+4 pad)
    static constexpr int kBNS = (BN == 64) ? 66 : BN;  // half2 per k-pair
    static constexpr int A_F4 = 2;            // 32*32 floats / (128*4)
};

using CfgBN64 = F16Cfg<64, 2>;
using CfgBN128 = F16Cfg<128, 2>;

struct F16StageRegs {
    float4 a[2];
    uint4 q[2];
    uint16_t hb;
};

template <class C>
__device__ __forceinline__ void f16_stage_load(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, int rows, int m, int cols, int row0,
    int tok0, int k0, bool full_row, bool full_tok, int tid,
    F16StageRegs & s) {
    // As: 32 tokens x 32 cols = 256 float4 tasks, 2 per thread.
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * C::THREADS;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const int gt = tok0 + t;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (full_tok || gt < m)
            __builtin_memcpy(&v, x + static_cast<size_t>(gt) * cols + k0 + kl, 16);
        s.a[u] = v;
    }
    if constexpr (C::BN == 128) {
        const int r = row0 + tid;
        s.q[0] = make_uint4(0u, 0u, 0u, 0u);
        s.q[1] = make_uint4(0u, 0u, 0u, 0u);
        s.hb = 0;
        if (full_row || r < rows) {
            const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes +
                                  static_cast<size_t>(k0 >> 5) * 34;
            __builtin_memcpy(&s.hb, blk, 2);
            __builtin_memcpy(&s.q[0], blk + 2, 16);
            __builtin_memcpy(&s.q[1], blk + 18, 16);
        }
    } else {
        const int rl = tid >> 1;
        const int half = tid & 1;
        const int r = row0 + rl;
        s.q[0] = make_uint4(0u, 0u, 0u, 0u);
        s.hb = 0;
        if (full_row || r < rows) {
            const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes +
                                  static_cast<size_t>(k0 >> 5) * 34;
            __builtin_memcpy(&s.hb, blk, 2);
            __builtin_memcpy(&s.q[0], blk + 2 + half * 16, 16);
        }
    }
}

template <class C, bool EXACT>
__device__ __forceinline__ void f16_stage_store(
    __half * __restrict__ As, __half2 * __restrict__ Bs,
    float * __restrict__ Ds, int tid, const F16StageRegs & s) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * C::THREADS;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const __half2 h0 = __floats2half2_rn(s.a[u].x, s.a[u].y);
        const __half2 h1 = __floats2half2_rn(s.a[u].z, s.a[u].w);
        __half * dst = As + t * C::kASH + kl;
        __builtin_memcpy(dst, &h0, 4);
        __builtin_memcpy(dst + 2, &h1, 4);
    }
    const float d = q8_scale_bits(s.hb);
    if constexpr (C::BN == 128) {
        if constexpr (EXACT) Ds[tid] = d;
        const uint32_t qv[8] = {s.q[0].x, s.q[0].y, s.q[0].z, s.q[0].w,
                                s.q[1].x, s.q[1].y, s.q[1].z, s.q[1].w};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t w = qv[j >> 1];
            const int sft = (j & 1) * 16;
            const int b0 = static_cast<int>(
                static_cast<int8_t>((w >> sft) & 0xFFu));
            const int b1 = static_cast<int>(
                static_cast<int8_t>((w >> (sft + 8)) & 0xFFu));
            const float w0 = EXACT ? static_cast<float>(b0)
                                   : d * static_cast<float>(b0);
            const float w1 = EXACT ? static_cast<float>(b1)
                                   : d * static_cast<float>(b1);
            Bs[j * C::kBNS + tid] = __floats2half2_rn(w0, w1);
        }
    } else {
        const int rl = tid >> 1;
        const int half = tid & 1;
        if constexpr (EXACT) {
            if (half == 0) Ds[rl] = d;
        }
        const uint32_t qv[4] = {s.q[0].x, s.q[0].y, s.q[0].z, s.q[0].w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = qv[j >> 1];
            const int sft = (j & 1) * 16;
            const int b0 = static_cast<int>(
                static_cast<int8_t>((w >> sft) & 0xFFu));
            const int b1 = static_cast<int>(
                static_cast<int8_t>((w >> (sft + 8)) & 0xFFu));
            const float w0 = EXACT ? static_cast<float>(b0)
                                   : d * static_cast<float>(b0);
            const float w1 = EXACT ? static_cast<float>(b1)
                                   : d * static_cast<float>(b1);
            Bs[(half * 8 + j) * C::kBNS + rl] = __floats2half2_rn(w0, w1);
        }
    }
}

template <class C, bool EXACT>
__device__ __forceinline__ void f16_compute(
    float acc[4][C::TC], const __half * __restrict__ As,
    const __half2 * __restrict__ Bs, const float * __restrict__ Ds,
    int c_tx, int c_ty) {
    if constexpr (!EXACT) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            __half2 a[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = c_ty + i * C::TY;
                __builtin_memcpy(&a[i], &As[tok * C::kASH + j * 2], 4);
            }
            __half2 b[C::TC];
            #pragma unroll
            for (int g = 0; g < C::TC; ++g) {
                const int row = c_tx + g * C::TX;
                b[g] = Bs[j * C::kBNS + row];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int g = 0; g < C::TC; ++g)
                    acc[i][g] = fdot2_acc(a[i], b[g], acc[i][g]);
            }
        }
        return;
    }
    // Exact-int8 path: weights are staged as exact int8 values in half; the
    // 32-element block dot product accumulates in FP32 and is then scaled by
    // the row's FP32 block scale (one Q8_0 block == BK == 32) before being
    // folded into the main accumulator.
    float loc[4][C::TC];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        __half2 a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = c_ty + i * C::TY;
            __builtin_memcpy(&a[i], &As[tok * C::kASH + j * 2], 4);
        }
        __half2 b[C::TC];
        #pragma unroll
        for (int g = 0; g < C::TC; ++g) {
            const int row = c_tx + g * C::TX;
            b[g] = Bs[j * C::kBNS + row];
        }
        if (j == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int g = 0; g < C::TC; ++g)
                    loc[i][g] = fdot2_acc(a[i], b[g], 0.0f);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int g = 0; g < C::TC; ++g)
                    loc[i][g] = fdot2_acc(a[i], b[g], loc[i][g]);
        }
    }
    float d[C::TC];
    #pragma unroll
    for (int g = 0; g < C::TC; ++g) d[g] = Ds[c_tx + g * C::TX];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int g = 0; g < C::TC; ++g)
            acc[i][g] = fmaf(d[g], loc[i][g], acc[i][g]);
}

template <class C>
__device__ __forceinline__ void f16_store_out(
    const float acc[4][C::TC], float * __restrict__ dst, int rows, int m,
    int row0, int tok0, bool full_row, bool full_tok, int c_tx, int c_ty) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty + i * C::TY;
        if (!full_tok && gt >= m) continue;
        float * rowp = dst + static_cast<size_t>(gt) * rows;
        #pragma unroll
        for (int g = 0; g < C::TC; ++g) {
            const int gr = row0 + c_tx + g * C::TX;
            if (full_row || gr < rows) rowp[gr] = acc[i][g];
        }
    }
}

template <class C, bool EXACT>
__global__ __launch_bounds__(C::THREADS, C::MINB) void prefill_q8_f16_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    float * __restrict__ ws,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) __half As[C::BM * C::kASH];
    __shared__ __align__(16) __half2 Bs[16 * C::kBNS];
    __shared__ __align__(16) float Ds[EXACT ? C::BN : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * C::BN;
    const int tok0 = static_cast<int>(blockIdx.z) * C::BM;
    const int k_start = split * k_per_split;
    const int k_end = min(cols, k_start + k_per_split);
    const bool full_row = (row0 + C::BN <= rows);
    const bool full_tok = (tok0 + C::BM <= m);

    float acc[4][C::TC];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int g = 0; g < C::TC; ++g) acc[i][g] = 0.0f;

    if (k_start < k_end) {
        const int c_tx = tid & 15;
        const int c_ty = tid >> 4;
        F16StageRegs regs;
        f16_stage_load<C>(wb, row_bytes, x, rows, m, cols, row0, tok0, k_start,
                          full_row, full_tok, tid, regs);
        f16_stage_store<C, EXACT>(As, Bs, Ds, tid, regs);
        __syncthreads();
        for (int k0 = k_start; k0 < k_end; k0 += 32) {
            const int kn = k0 + 32;
            const bool more = (kn < k_end);
            if (more)
                f16_stage_load<C>(wb, row_bytes, x, rows, m, cols, row0, tok0,
                                  kn, full_row, full_tok, tid, regs);
            f16_compute<C, EXACT>(acc, As, Bs, Ds, c_tx, c_ty);
            if (more) {
                __syncthreads();
                f16_stage_store<C, EXACT>(As, Bs, Ds, tid, regs);
                __syncthreads();
            }
        }
    }

    const int c_tx = tid & 15;
    const int c_ty = tid >> 4;
    float * out = (n_split > 1)
        ? ws + static_cast<size_t>(split) * m * rows
        : y;
    f16_store_out<C>(acc, out, rows, m, row0, tok0, full_row, full_tok,
                     c_tx, c_ty);
}

__global__ void prefill_q8_f16_reduce_kernel(
    const float * __restrict__ ws, float * __restrict__ y,
    size_t total, int n_split) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((total & 3) == 0) {
        const size_t total4 = total >> 2;
        if (i4 >= total4) return;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_split; ++k) {
            float4 v;
            __builtin_memcpy(&v, ws + static_cast<size_t>(k) * total + i4 * 4,
                             16);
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
    int n_split = 1;
    if (cols >= 512) {
        const int bb = (rows + C::BN - 1) / C::BN;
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

template <class C, bool EXACT>
int launch_f16(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
               const float * x, float * y, float * ws, size_t ws_floats,
               int rows, int cols, int m) {
    SplitPick sp = choose_split<C>(rows, cols, m, ws, ws_floats);
    const int reff = sp.reff;
    const int kps = (reff > 1) ? sp.kps : cols;
    const dim3 grid(static_cast<unsigned>((rows + C::BN - 1) / C::BN),
                    static_cast<unsigned>(reff),
                    static_cast<unsigned>((m + C::BM - 1) / C::BM));
    prefill_q8_f16_kernel<C, EXACT><<<grid, C::THREADS, 0, stream>>>(
        wb, row_bytes, x, y, ws, rows, cols, m, kps, reff);
    if (reff > 1) {
        const size_t total = static_cast<size_t>(m) * rows;
        const unsigned rblocks = static_cast<unsigned>((total + 255) / 256);
        prefill_q8_f16_reduce_kernel<<<rblocks, 256, 0, stream>>>(
            ws, y, total, reff);
    }
    const hipError_t lerr = hipGetLastError();
    return lerr == hipSuccess ? 0 : -1000 - static_cast<int>(lerr);
}

int dispatch_f16(bool exact, void * stream_handle, const void * w_dev,
                 const float * x_dev, float * y_dev, float * ws_dev,
                 size_t ws_floats, int rows, int cols, int m,
                 size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    const uint8_t * wb = static_cast<const uint8_t *>(w_dev);
    // BN=64 is the default (faster on most shapes and lower register
    // pressure); SI_PREFILL_Q8_F16_BN128 opts into the wider variant.
    const bool bn128 = [] {
        const char * e = std::getenv("SI_PREFILL_Q8_F16_BN128");
        return e && e[0] == '1';
    }();
    if (exact) {
        if (bn128)
            return launch_f16<CfgBN128, true>(stream, wb, row_bytes, x_dev,
                                              y_dev, ws_dev, ws_floats, rows,
                                              cols, m);
        return launch_f16<CfgBN64, true>(stream, wb, row_bytes, x_dev, y_dev,
                                         ws_dev, ws_floats, rows, cols, m);
    }
    if (bn128)
        return launch_f16<CfgBN128, false>(stream, wb, row_bytes, x_dev, y_dev,
                                           ws_dev, ws_floats, rows, cols, m);
    return launch_f16<CfgBN64, false>(stream, wb, row_bytes, x_dev, y_dev,
                                      ws_dev, ws_floats, rows, cols, m);
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_q8_gemm_f16_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    return dispatch_f16(false, stream_handle, w_dev, x_dev, y_dev, ws_dev,
                        ws_floats, rows, cols, m, row_bytes);
}

extern "C" int si_hip_gfx906_prefill_q8_gemm_f16i_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev,
    float * y_dev, float * ws_dev, size_t ws_floats, int rows, int cols,
    int m, size_t row_bytes) {
    return dispatch_f16(true, stream_handle, w_dev, x_dev, y_dev, ws_dev,
                        ws_floats, rows, cols, m, row_bytes);
}
