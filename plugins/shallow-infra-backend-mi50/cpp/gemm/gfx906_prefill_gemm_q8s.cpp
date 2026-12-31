// Shallow Infra gfx906 — sdot4 (v_dot4_i32_i8) Q8_0 prefill GEMM.
//
// Same BM=32 x BN=64 x BK=32 tiling/microtile as the FP16 dot2 kernel, but
// weights are kept as exact int8 in LDS and each 32-element activation block
// is decomposed into two int8 segments (s_x * (q_hi + q_lo/127), ~14-bit):
//   * exact signed int8 weight x int8 activation via sdot4 into int32,
//   * per-block int32 sums converted to FP32 and scaled by s_x * d_w.
// This removes both the weight half rounding and reduces activation rounding
// by ~7x vs the FP16 dot2 path, at fewer LDS bytes (1 B/element).
//
// Layouts are chosen for bank-conflict-free LDS reads:
//   * AsHi/AsLo[tok][quad] stride 9 int32 (36 B) so the 4 c_ty groups in a
//     wavefront read distinct banks and 16 tx lanes broadcast.
//   * Bs[quad][row] stride 66 int32: 16 tx lanes read 16 consecutive rows.
//
// Deterministic split-K uses caller workspace and the same reduce kernel
// policy as the FP16/FP32 tile paths (no atomics, no memset).  All shapes are
// runtime parameters; Q8_0 34 B blocks are read via __builtin_memcpy.

#include "gemm/gfx906_prefill_gemm_q8s.h"

#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kThreads = 128;
constexpr int kBM = 32;
constexpr int kBN = 64;
constexpr int kBK = 32;
constexpr int kAS = 9;       // int32 words per token (8 quads + 1 pad)
constexpr int kBNS = 66;     // int32 words per quad (64 rows + 2 pad)
constexpr float kInv127 = 1.0f / 127.0f;

__device__ __forceinline__ float q8_scale_bits(uint16_t hb) {
    __half h;
    __builtin_memcpy(&h, &hb, 2);
    return __half2float(h);
}

__device__ __forceinline__ int sdot4_acc(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, 0);
}

__device__ __forceinline__ float max4_abs(float4 v) {
    float m = fabsf(v.x);
    m = fmaxf(m, fabsf(v.y));
    m = fmaxf(m, fabsf(v.z));
    m = fmaxf(m, fabsf(v.w));
    return m;
}

__device__ __forceinline__ int quant_clamp(float v) {
    int q = __float2int_rn(v);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return q;
}

struct Q8SRegs {
    float4 a[2];
    uint4 q;
    uint16_t hb;
};

__device__ __forceinline__ void q8s_stage_load(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, int rows, int m, int cols, int row0,
    int tok0, int k0, bool full_row, bool full_tok, int tid,
    Q8SRegs & s) {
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
        s.a[u] = v;
    }
    const int rl = tid >> 1;
    const int half = tid & 1;
    const int r = row0 + rl;
    s.q = make_uint4(0u, 0u, 0u, 0u);
    s.hb = 0;
    if (full_row || r < rows) {
        const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes +
                              static_cast<size_t>(k0 >> 5) * 34;
        __builtin_memcpy(&s.hb, blk, 2);
        __builtin_memcpy(&s.q, blk + 2 + half * 16, 16);
    }
}

__device__ __forceinline__ void q8s_stage_store(
    uint32_t * __restrict__ AsHi, uint32_t * __restrict__ AsLo,
    float * __restrict__ Sx, uint32_t * __restrict__ Bs,
    float * __restrict__ Ds, int tid, const Q8SRegs & s) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kThreads;
        const int t = p >> 3;
        const int kc = p & 7;
        const float4 v = s.a[u];
        float mx = max4_abs(v);
        mx = fmaxf(mx, __shfl_xor(mx, 1, 64));
        mx = fmaxf(mx, __shfl_xor(mx, 2, 64));
        mx = fmaxf(mx, __shfl_xor(mx, 4, 64));
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        if (kc == 0) Sx[t] = (mx > 0.0f) ? (mx * kInv127) : 0.0f;
        const float s0 = v.x * inv, s1 = v.y * inv;
        const float s2 = v.z * inv, s3 = v.w * inv;
        const int h0 = quant_clamp(s0), h1 = quant_clamp(s1);
        const int h2 = quant_clamp(s2), h3 = quant_clamp(s3);
        const int l0 = quant_clamp((s0 - static_cast<float>(h0)) * 127.0f);
        const int l1 = quant_clamp((s1 - static_cast<float>(h1)) * 127.0f);
        const int l2 = quant_clamp((s2 - static_cast<float>(h2)) * 127.0f);
        const int l3 = quant_clamp((s3 - static_cast<float>(h3)) * 127.0f);
        const uint32_t wh = static_cast<uint32_t>(h0 & 0xFF) |
                            (static_cast<uint32_t>(h1 & 0xFF) << 8) |
                            (static_cast<uint32_t>(h2 & 0xFF) << 16) |
                            (static_cast<uint32_t>(h3 & 0xFF) << 24);
        const uint32_t wl = static_cast<uint32_t>(l0 & 0xFF) |
                            (static_cast<uint32_t>(l1 & 0xFF) << 8) |
                            (static_cast<uint32_t>(l2 & 0xFF) << 16) |
                            (static_cast<uint32_t>(l3 & 0xFF) << 24);
        AsHi[t * kAS + kc] = wh;
        AsLo[t * kAS + kc] = wl;
    }
    const int rl = tid >> 1;
    const int half = tid & 1;
    const float d = q8_scale_bits(s.hb);
    if (half == 0) Ds[rl] = d;
    const uint32_t qv[4] = {s.q.x, s.q.y, s.q.z, s.q.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        Bs[(half * 4 + j) * kBNS + rl] = qv[j];
}

__device__ __forceinline__ void q8s_compute(
    float acc[4][4], const uint32_t * __restrict__ AsHi,
    const uint32_t * __restrict__ AsLo, const float * __restrict__ Sx,
    const uint32_t * __restrict__ Bs, const float * __restrict__ Ds,
    int c_tx, int c_ty) {
    int loc_hi[4][4];
    int loc_lo[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            loc_hi[i][g] = 0;
            loc_lo[i][g] = 0;
        }
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        int ah[4], al[4], bw[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = c_ty + i * 8;
            ah[i] = static_cast<int>(AsHi[tok * kAS + q]);
            al[i] = static_cast<int>(AsLo[tok * kAS + q]);
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int row = c_tx + g * 16;
            bw[g] = static_cast<int>(Bs[q * kBNS + row]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                loc_hi[i][g] = sdot4_acc(bw[g], ah[i], loc_hi[i][g]);
                loc_lo[i][g] = sdot4_acc(bw[g], al[i], loc_lo[i][g]);
            }
    }
    float sx[4], dw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) sx[i] = Sx[c_ty + i * 8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) dw[g] = Ds[c_tx + g * 16];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float r = static_cast<float>(loc_hi[i][g]) +
                            kInv127 * static_cast<float>(loc_lo[i][g]);
            acc[i][g] = fmaf(sx[i] * dw[g], r, acc[i][g]);
        }
}

__device__ __forceinline__ void q8s_store_out(
    const float acc[4][4], float * __restrict__ dst, int rows, int m,
    int row0, int tok0, bool full_row, bool full_tok, int c_tx, int c_ty) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty + i * 8;
        if (!full_tok && gt >= m) continue;
        float * rowp = dst + static_cast<size_t>(gt) * rows;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int gr = row0 + c_tx + g * 16;
            if (full_row || gr < rows) rowp[gr] = acc[i][g];
        }
    }
}

__global__ __launch_bounds__(kThreads, 2) void prefill_q8s_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    float * __restrict__ ws,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) uint32_t AsHi[kBM * kAS];
    __shared__ __align__(16) uint32_t AsLo[kBM * kAS];
    __shared__ __align__(16) uint32_t Bs[8 * kBNS];
    __shared__ __align__(16) float Sx[kBM];
    __shared__ __align__(16) float Ds[kBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int tok0 = static_cast<int>(blockIdx.z) * kBM;
    const int k_start = split * k_per_split;
    const int k_end = min(cols, k_start + k_per_split);
    const bool full_row = (row0 + kBN <= rows);
    const bool full_tok = (tok0 + kBM <= m);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int g = 0; g < 4; ++g) acc[i][g] = 0.0f;

    if (k_start < k_end) {
        Q8SRegs regs;
        q8s_stage_load(wb, row_bytes, x, rows, m, cols, row0, tok0, k_start,
                       full_row, full_tok, tid, regs);
        q8s_stage_store(AsHi, AsLo, Sx, Bs, Ds, tid, regs);
        __syncthreads();
        for (int k0 = k_start; k0 < k_end; k0 += kBK) {
            const int kn = k0 + kBK;
            const bool more = (kn < k_end);
            if (more)
                q8s_stage_load(wb, row_bytes, x, rows, m, cols, row0, tok0,
                               kn, full_row, full_tok, tid, regs);
            q8s_compute(acc, AsHi, AsLo, Sx, Bs, Ds, tid & 15, tid >> 4);
            if (more) {
                __syncthreads();
                q8s_stage_store(AsHi, AsLo, Sx, Bs, Ds, tid, regs);
                __syncthreads();
            }
        }
    }

    float * out = (n_split > 1)
        ? ws + static_cast<size_t>(split) * m * rows
        : y;
    q8s_store_out(acc, out, rows, m, row0, tok0, full_row, full_tok,
                  tid & 15, tid >> 4);
}

__global__ void prefill_q8s_reduce_kernel(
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

SplitPick choose_split(int rows, int cols, int m, float * ws,
                       size_t ws_floats) {
    int n_split = 1;
    if (cols >= 512) {
        const int bb = (rows + kBN - 1) / kBN;
        if (bb < 160) {
            const int target = (bb <= 32) ? 512 : 256;
            int s = target / std::max(1, bb);
            const int max_s = std::min(32, cols / 128);
            if (s > max_s) s = max_s;
            if (s < 1) s = 1;
            int p = 1;
            while (p * 2 <= s) p *= 2;
            int kps = (cols / p + kBK - 1) / kBK * kBK;
            const int reff = std::max(1, (cols + kps - 1) / kps);
            const size_t need =
                static_cast<size_t>(reff) * static_cast<size_t>(m) * rows;
            if (ws != nullptr && ws_floats >= need) n_split = reff;
        }
    }
    int kps = cols;
    int reff = n_split;
    if (n_split > 1) {
        kps = (cols / n_split + kBK - 1) / kBK * kBK;
        reff = std::max(1, (cols + kps - 1) / kps);
    }
    return {reff, kps};
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_q8_gemm_q8s_on_stream(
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
    SplitPick sp = choose_split(rows, cols, m, ws_dev, ws_floats);
    const int reff = sp.reff;
    const int kps = (reff > 1) ? sp.kps : cols;
    const dim3 grid(static_cast<unsigned>((rows + kBN - 1) / kBN),
                    static_cast<unsigned>(reff),
                    static_cast<unsigned>((m + kBM - 1) / kBM));
    prefill_q8s_kernel<<<grid, kThreads, 0, stream>>>(
        wb, row_bytes, x_dev, y_dev, ws_dev, rows, cols, m, kps, reff);
    if (reff > 1) {
        const size_t total = static_cast<size_t>(m) * rows;
        const unsigned rblocks = static_cast<unsigned>((total + 255) / 256);
        prefill_q8s_reduce_kernel<<<rblocks, 256, 0, stream>>>(
            ws_dev, y_dev, total, reff);
    }
    const hipError_t lerr = hipGetLastError();
    return lerr == hipSuccess ? 0 : -1000 - static_cast<int>(lerr);
}
