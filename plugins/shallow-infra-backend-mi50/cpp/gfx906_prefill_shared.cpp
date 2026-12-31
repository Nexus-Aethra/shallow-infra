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
#include "gfx906_prefill_gemm_opt.h"

#include "mi50_card_api.h"
#include "gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kSThreads = 128;
constexpr int kSBM = 32;
constexpr int kSBN = 64;
constexpr int kSBK = 32;
constexpr int kSAS = 36;
constexpr int kSBNS = 64;

__device__ __forceinline__ float sq8_scale_bits(uint16_t hb) {
    __half h;
    __builtin_memcpy(&h, &hb, 2);
    return __half2float(h);
}

__device__ __forceinline__ void s_tile_stage_a(
    const float * __restrict__ x, int cols, int m, int tok0, int kbase,
    bool full_tok, int tid, float a_f4[2][4]) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kSThreads;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const int gt = tok0 + t;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (full_tok || gt < m)
            __builtin_memcpy(&v, x + static_cast<size_t>(gt) * cols + kbase + kl, 16);
        __builtin_memcpy(&a_f4[u][0], &v, 16);
    }
}

__device__ __forceinline__ void s_tile_store_a(
    float * __restrict__ As, int tid, const float a_f4[2][4]) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kSThreads;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        __builtin_memcpy(&As[t * kSAS + kl], &a_f4[u][0], 16);
    }
}

struct SStageB {
    uint4 q;
    uint16_t hb;
    int rl;
    int kb;
};

__device__ __forceinline__ void s_tile_stage_b(
    const uint8_t * __restrict__ wb, size_t row_bytes, int rows, int row0,
    bool full_row, int tid, SStageB & s) {
    s.rl = tid >> 1;
    s.kb = (tid & 1) * 16;
    s.q = make_uint4(0u, 0u, 0u, 0u);
    s.hb = 0;
    const int r = row0 + s.rl;
    if (full_row || r < rows) {
        const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes;
        __builtin_memcpy(&s.hb, blk, 2);
        __builtin_memcpy(&s.q, blk + 2 + s.kb, 16);
    }
}

__device__ __forceinline__ void s_tile_store_b(
    float * __restrict__ Bs, const SStageB & s) {
    const float d = sq8_scale_bits(s.hb);
    const uint32_t qv[4] = {s.q.x, s.q.y, s.q.z, s.q.w};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int v = static_cast<int>(
            static_cast<int8_t>((qv[j >> 2] >> ((j & 3) * 8)) & 0xFFu));
        Bs[(s.kb + j) * kSBNS + s.rl] = d * static_cast<float>(v);
    }
}

__device__ __forceinline__ void s_tile_compute(
    float acc[4][4], const float * __restrict__ As,
    const float * __restrict__ Bs, int c_tx, int c_ty) {
#pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 4) {
        float a[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = c_ty + i * 8;
            __builtin_memcpy(&a[i][0], &As[tok * kSAS + k0], 16);
        }
        float b0[4], b1[4];
        __builtin_memcpy(b0, &Bs[(k0 + 0) * kSBNS + c_tx * 4], 16);
        __builtin_memcpy(b1, &Bs[(k0 + 1) * kSBNS + c_tx * 4], 16);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const float * bb = (kk == 0) ? b0 : b1;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i][kk], bb[j], acc[i][j]);
        }
        __builtin_memcpy(b0, &Bs[(k0 + 2) * kSBNS + c_tx * 4], 16);
        __builtin_memcpy(b1, &Bs[(k0 + 3) * kSBNS + c_tx * 4], 16);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const float * bb = (kk == 0) ? b0 : b1;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i][kk + 2], bb[j], acc[i][j]);
        }
    }
}

__device__ __forceinline__ void s_tile_store_out(
    const float acc[4][4], float * __restrict__ dst, int rows, int m,
    int row0, int tok0, bool full_row, bool full_tok, int c_tx, int c_ty) {
    const bool vec = full_row && ((rows & 3) == 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty + i * 8;
        if (!full_tok && gt >= m) continue;
        float * rowp = dst + static_cast<size_t>(gt) * rows;
        const int rbase = row0 + c_tx * 4;
        if (vec) {
            float4 v = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            __builtin_memcpy(rowp + rbase, &v, 16);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gr = rbase + j;
                if (gr < rows) rowp[gr] = acc[i][j];
            }
        }
    }
}

// Always writes partial sums to dst + split*m*rows; callers pass dst=y for
// split==1 output or a workspace otherwise.
__global__ __launch_bounds__(kSThreads, 2) void shared_q8_tile_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ dst,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) float As[kSBM * kSAS];
    __shared__ __align__(16) float Bs[kSBK * kSBNS];

    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kSBN;
    const int tok0 = static_cast<int>(blockIdx.z) * kSBM;
    const int k_start = split * k_per_split;
    const int k_end = min(cols, k_start + k_per_split);
    const bool full_row = (row0 + kSBN <= rows);
    const bool full_tok = (tok0 + kSBM <= m);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (k_start < k_end) {
        const int c_tx = tid & 15;
        const int c_ty = tid >> 4;
        float a_reg[2][4];
        SStageB b_reg;
        s_tile_stage_a(x, cols, m, tok0, k_start, full_tok, tid, a_reg);
        s_tile_stage_b(wb + static_cast<size_t>(k_start >> 5) * 34, row_bytes,
                       rows, row0, full_row, tid, b_reg);
        s_tile_store_a(As, tid, a_reg);
        s_tile_store_b(Bs, b_reg);
        __syncthreads();
        for (int k0 = k_start; k0 < k_end; k0 += 32) {
            const int kn = k0 + 32;
            const bool more = (kn < k_end);
            if (more) {
                s_tile_stage_a(x, cols, m, tok0, kn, full_tok, tid, a_reg);
                s_tile_stage_b(wb + static_cast<size_t>(kn >> 5) * 34,
                               row_bytes, rows, row0, full_row, tid, b_reg);
            }
            s_tile_compute(acc, As, Bs, c_tx, c_ty);
            if (more) {
                __syncthreads();
                s_tile_store_a(As, tid, a_reg);
                s_tile_store_b(Bs, b_reg);
                __syncthreads();
            }
        }
    }
    s_tile_store_out(acc, dst + static_cast<size_t>(split) * m * rows, rows, m,
                     row0, tok0, full_row, full_tok, tid & 15, tid >> 4);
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

// Historical split rule of the generic Q8_0 tile path, evaluated with BN=64
// row blocks and independent of m. Keeping the same split preserves the exact
// per-output K accumulation order (bit-identical to the separate GEMM path).
int shared_default_split(int rows, int cols, int m, int target_blocks) {
    (void)m; (void)target_blocks;
    int n_split = 1;
    if (cols >= 512) {
        const int bb = (rows + kSBN - 1) / kSBN;
        if (bb < 160) {
            const int target = (bb <= 32) ? 512 : 256;
            int s = target / std::max(1, bb);
            const int max_s = std::min(32, cols / 128);
            if (s > max_s) s = max_s;
            if (s < 1) s = 1;
            int p = 1;
            while (p * 2 <= s) p *= 2;
            const int kps = ((cols / p) + kSBK - 1) / kSBK * kSBK;
            const int reff = std::max(1, (cols + kps - 1) / kps);
            if (reff > 1) n_split = reff;
        }
    }
    return n_split;
}

int shared_launch_tile(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                       const float * x, float * dst, int rows, int cols, int m,
                       int want_split, int * out_reff) {
    int n_split = 1;
    if (cols >= 64 && want_split > 1) {
        int kps = ((cols / want_split) + kSBK - 1) / kSBK * kSBK;
        if (kps < kSBK) kps = kSBK;
        const int reff = std::max(1, (cols + kps - 1) / kps);
        n_split = reff;
        const int k_per = kps;
        const dim3 grid(static_cast<unsigned>((rows + kSBN - 1) / kSBN),
                        static_cast<unsigned>(n_split),
                        static_cast<unsigned>((m + kSBM - 1) / kSBM));
        shared_q8_tile_kernel<<<grid, kSThreads, 0, stream>>>(
            wb, row_bytes, x, dst, rows, cols, m, k_per, n_split);
        if (out_reff) *out_reff = n_split;
        return hipGetLastError() == hipSuccess ? 0 : -1000;
    }
    const dim3 grid(static_cast<unsigned>((rows + kSBN - 1) / kSBN),
                    1u, static_cast<unsigned>((m + kSBM - 1) / kSBM));
    shared_q8_tile_kernel<<<grid, kSThreads, 0, stream>>>(
        wb, row_bytes, x, dst, rows, cols, m, cols, 1);
    if (out_reff) *out_reff = 1;
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}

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
