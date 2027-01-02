// Shallow Infra gfx906 — batched prefill HC vector + prob helpers.
//
// Moved out of gfx906_prefill_gemm_opt.cpp to keep both TUs under the line
// budget.  All shapes are runtime parameters.

#include "gemm/gfx906_prefill_gemm_opt.h"

#include "core/mi50_card_api.h"
#include "core/gfx906_w3_common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

// Bit-identical to w3::sigmoid_stable_f32 with a single expf call and a
// select, avoiding divergent branch execution in vector kernels.
__device__ __forceinline__ float hc_sigmoid_stable(float x) {
    const float e = expf(-fabsf(x));
    const float num = (x >= 0.0f) ? 1.0f : e;
    return num / (1.0f + e);
}

__global__ void __launch_bounds__(64) prefill_hc_norm_kernel(
    const float * __restrict__ res, const float * __restrict__ norm_w,
    float * __restrict__ xn, int m, int hc, int hidden, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m * hc) return;
    const int c = row % hc;
    const float * xr = res + static_cast<size_t>(row) * hidden;
    const float * wr = norm_w + static_cast<size_t>(c) * hidden;
    float * yr = xn + static_cast<size_t>(row) * hidden;
    const int tid = static_cast<int>(threadIdx.x);
    if (hidden <= 2048) {
        float xv[32];
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = tid + j * 64;
            const float v = (i < hidden) ? xr[i] : 0.0f;
            if (i < hidden) sum += v * v;
            xv[j] = v;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
        const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = tid + j * 64;
            if (i < hidden) yr[i] = xv[j] * inv * wr[i];
        }
        return;
    }
    float sum = 0.0f;
    int i = tid;
    for (; i + 3 * 64 < hidden; i += 4 * 64) {
        const float v0 = xr[i];
        const float v1 = xr[i + 64];
        const float v2 = xr[i + 128];
        const float v3 = xr[i + 192];
        sum += v0 * v0;
        sum += v1 * v1;
        sum += v2 * v2;
        sum += v3 * v3;
    }
    for (; i < hidden; i += 64) {
        const float v = xr[i];
        sum += v * v;
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
    i = tid;
    for (; i + 3 * 64 < hidden; i += 4 * 64) {
        yr[i] = xr[i] * inv * wr[i];
        yr[i + 64] = xr[i + 64] * inv * wr[i + 64];
        yr[i + 128] = xr[i + 128] * inv * wr[i + 128];
        yr[i + 192] = xr[i + 192] * inv * wr[i + 192];
    }
    for (; i < hidden; i += 64)
        yr[i] = xr[i] * inv * wr[i];
}
// Four rows per block (one independent 64-lane wave per row).  Each wave
// performs the exact same 64-lane reduction order as the 1-row kernel.
__global__ void __launch_bounds__(256) prefill_hc_norm_4row_kernel(
    const float * __restrict__ res, const float * __restrict__ norm_w,
    float * __restrict__ xn, int m, int hc, int hidden, float eps) {
    const int lane = static_cast<int>(threadIdx.x & 63);
    const int wid = static_cast<int>(threadIdx.x >> 6);
    const int row = static_cast<int>(blockIdx.x) * 4 + wid;
    if (row >= m * hc) return;
    const int c = row % hc;
    const float * xr = res + static_cast<size_t>(row) * hidden;
    const float * wr = norm_w + static_cast<size_t>(c) * hidden;
    float * yr = xn + static_cast<size_t>(row) * hidden;
    if (hidden <= 2048) {
        float xv[32];
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = lane + j * 64;
            const float v = (i < hidden) ? xr[i] : 0.0f;
            if (i < hidden) sum += v * v;
            xv[j] = v;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
        const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = lane + j * 64;
            if (i < hidden) yr[i] = xv[j] * inv * wr[i];
        }
        return;
    }
    float sum = 0.0f;
    int i = lane;
    for (; i + 3 * 64 < hidden; i += 4 * 64) {
        const float v0 = xr[i];
        const float v1 = xr[i + 64];
        const float v2 = xr[i + 128];
        const float v3 = xr[i + 192];
        sum += v0 * v0;
        sum += v1 * v1;
        sum += v2 * v2;
        sum += v3 * v3;
    }
    for (; i < hidden; i += 64) {
        const float v = xr[i];
        sum += v * v;
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
    i = lane;
    for (; i + 3 * 64 < hidden; i += 4 * 64) {
        yr[i] = xr[i] * inv * wr[i];
        yr[i + 64] = xr[i + 64] * inv * wr[i + 64];
        yr[i + 128] = xr[i + 128] * inv * wr[i + 128];
        yr[i + 192] = xr[i + 192] * inv * wr[i + 192];
    }
    for (; i < hidden; i += 64)
        yr[i] = xr[i] * inv * wr[i];
}
__global__ void prefill_hc_prepare_kernel(
    const float * __restrict__ li, float * __restrict__ lo,
    float * __restrict__ inject, int m, int low_rank, int hc,
    float inv_hc, int has_inject) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t span = static_cast<size_t>(low_rank > hc ? low_rank : hc);
    if (idx >= static_cast<size_t>(m) * span) return;
    const int t = static_cast<int>(idx / span);
    const int i = static_cast<int>(idx % span);
    const float * li_t = li + static_cast<size_t>(t) * (low_rank + (has_inject ? hc : 0));
    if (i < low_rank)
        lo[static_cast<size_t>(t) * low_rank + i] =
            w3::silu_stable_f32(li_t[i] * inv_hc);
    if (i < hc && inject) {
        float * inj_t = inject + static_cast<size_t>(t) * hc;
        inj_t[i] = has_inject ? (li_t[low_rank + i] * inv_hc) : 0.0f;
    }
}
__global__ void prefill_hc_mix_kernel(
    const float * __restrict__ xn, const float * __restrict__ gate,
    float * __restrict__ mixed, int m, int hc, int hidden) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((hidden & 3) == 0) {
        const int hv = hidden >> 2;
        const size_t nv = static_cast<size_t>(m) * hv;
        if (idx >= nv) return;
        const int t = static_cast<int>(idx / hv);
        const int d = static_cast<int>(idx % hv) * 4;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t off = (static_cast<size_t>(t) * hc + c) * hidden + d;
            float4 x, g;
            __builtin_memcpy(&x, xn + off, 16);
            __builtin_memcpy(&g, gate + off, 16);
            s0 += x.x * hc_sigmoid_stable(g.x);
            s1 += x.y * hc_sigmoid_stable(g.y);
            s2 += x.z * hc_sigmoid_stable(g.z);
            s3 += x.w * hc_sigmoid_stable(g.w);
        }
        const float hcf = static_cast<float>(hc);
        float4 o = make_float4(s0 / hcf, s1 / hcf, s2 / hcf, s3 / hcf);
        __builtin_memcpy(mixed + static_cast<size_t>(t) * hidden + d, &o, 16);
        return;
    }
    if (idx >= static_cast<size_t>(m) * hidden) return;
    const int t = static_cast<int>(idx / hidden);
    const int d = static_cast<int>(idx % hidden);
    const size_t off = static_cast<size_t>(t) * hc * hidden + d;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t k = off + static_cast<size_t>(c) * hidden;
        sum += xn[k] * hc_sigmoid_stable(gate[k]);
    }
    mixed[idx] = sum / static_cast<float>(hc);
}
__global__ void __launch_bounds__(256) prefill_hc_combine_kernel(
    float * __restrict__ res, const float * __restrict__ block,
    const float * __restrict__ inject, int m, int hc, int hidden) {
    const int row = static_cast<int>(blockIdx.x);  // t * hc + c
    if (row >= m * hc) return;
    const int t = row / hc;
    const int c = row - t * hc;
    __shared__ float gain_s;
    if (threadIdx.x == 0)
        gain_s = 2.0f * w3::sigmoid_stable_f32(inject[static_cast<size_t>(t) * hc + c]);
    __syncthreads();
    const float gain = gain_s;
    float * rr = res + static_cast<size_t>(row) * hidden;
    const float * br = block + static_cast<size_t>(t) * hidden;
    const int tid = static_cast<int>(threadIdx.x);
    if ((hidden & 3) == 0) {
        const int hv = hidden >> 2;
        for (int i = tid; i < hv; i += 256) {
            float4 r, b;
            __builtin_memcpy(&r, rr + static_cast<size_t>(i) * 4, 16);
            __builtin_memcpy(&b, br + static_cast<size_t>(i) * 4, 16);
            r.x += b.x * gain;
            r.y += b.y * gain;
            r.z += b.z * gain;
            r.w += b.w * gain;
            __builtin_memcpy(rr + static_cast<size_t>(i) * 4, &r, 16);
        }
        return;
    }
    for (int d = tid; d < hidden; d += 256)
        rr[d] += br[d] * gain;
}
// One block per token (512 threads = 8 waves) keeps full occupancy while the
// block row is loaded once and reused across all hc channels.
__global__ void __launch_bounds__(512) prefill_hc_combine_t512_kernel(
    float * __restrict__ res, const float * __restrict__ block,
    const float * __restrict__ inject, int m, int hc, int hidden) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= m) return;
    extern __shared__ float gain_s[];
    const int tid = static_cast<int>(threadIdx.x);
    for (int c = tid; c < hc; c += 512)
        gain_s[c] = 2.0f *
            w3::sigmoid_stable_f32(inject[static_cast<size_t>(t) * hc + c]);
    __syncthreads();
    const float * br = block + static_cast<size_t>(t) * hidden;
    if ((hidden & 3) == 0) {
        const int hv = hidden >> 2;
        for (int i = tid; i < hv; i += 512) {
            float4 b;
            __builtin_memcpy(&b, br + static_cast<size_t>(i) * 4, 16);
            for (int c = 0; c < hc; ++c) {
                float * rr = res + (static_cast<size_t>(t) * hc + c) * hidden +
                             static_cast<size_t>(i) * 4;
                float4 r;
                __builtin_memcpy(&r, rr, 16);
                const float g = gain_s[c];
                r.x += b.x * g;
                r.y += b.y * g;
                r.z += b.z * g;
                r.w += b.w * g;
                __builtin_memcpy(rr, &r, 16);
            }
        }
        return;
    }
    for (int d = tid; d < hidden; d += 512) {
        const float b = br[d];
        for (int c = 0; c < hc; ++c) {
            float * rr = res + (static_cast<size_t>(t) * hc + c) * hidden + d;
            *rr += b * gain_s[c];
        }
    }
}

// Fused combine + next-row RMSNorm: exactly the same element update
// (res += block * 2*sigmoid(inject)) and 64-lane reduction order as
// prefill_hc_combine_* followed by prefill_hc_norm_*.
__global__ void __launch_bounds__(64) prefill_hc_combine_norm_kernel(
    float * __restrict__ res, const float * __restrict__ block,
    const float * __restrict__ inject, const float * __restrict__ norm_w,
    float * __restrict__ xn, int m, int hc, int hidden, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m * hc) return;
    const int t = row / hc;
    const int c = row - t * hc;
    const float gain =
        2.0f * w3::sigmoid_stable_f32(inject[static_cast<size_t>(t) * hc + c]);
    const int lane = static_cast<int>(threadIdx.x);
    float * rr = res + static_cast<size_t>(row) * hidden;
    const float * br = block + static_cast<size_t>(t) * hidden;
    const float * wr = norm_w + static_cast<size_t>(c) * hidden;
    float * yr = xn + static_cast<size_t>(row) * hidden;
    if (hidden <= 2048) {
        float xv[32];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = lane + j * 64;
            if (i < hidden) {
                float v = rr[i];
                v += br[i] * gain;
                rr[i] = v;
                xv[j] = v;
                sum += v * v;
            } else {
                xv[j] = 0.0f;
            }
        }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
        const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = lane + j * 64;
            if (i < hidden) yr[i] = xv[j] * inv * wr[i];
        }
        return;
    }
    float sum = 0.0f;
    int i = lane;
    for (; i + 3 * 64 < hidden; i += 4 * 64) {
        float v0 = rr[i];
        v0 += br[i] * gain;
        rr[i] = v0;
        sum += v0 * v0;
        float v1 = rr[i + 64];
        v1 += br[i + 64] * gain;
        rr[i + 64] = v1;
        sum += v1 * v1;
        float v2 = rr[i + 128];
        v2 += br[i + 128] * gain;
        rr[i + 128] = v2;
        sum += v2 * v2;
        float v3 = rr[i + 192];
        v3 += br[i + 192] * gain;
        rr[i + 192] = v3;
        sum += v3 * v3;
    }
    for (; i < hidden; i += 64) {
        float v = rr[i];
        v += br[i] * gain;
        rr[i] = v;
        sum += v * v;
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
    i = lane;
    for (; i + 3 * 64 < hidden; i += 4 * 64) {
        yr[i] = rr[i] * inv * wr[i];
        yr[i + 64] = rr[i + 64] * inv * wr[i + 64];
        yr[i + 128] = rr[i + 128] * inv * wr[i + 128];
        yr[i + 192] = rr[i + 192] * inv * wr[i + 192];
    }
    for (; i < hidden; i += 64)
        yr[i] = rr[i] * inv * wr[i];
}


// Vectorized combine + norm for small hidden (<=2048, multiple of 4).  One
// 256-thread block per (token, stream) row: 8 floats per thread held in
// registers across the FP32 reduction, so the combine/norm pair is a single
// pass over res/block/norm/xn.  Matches the exact element update
// res += block * 2*sigmoid(inject) and RMSNorm math (different sum order).
__global__ void __launch_bounds__(256) prefill_hc_combine_norm_fast_kernel(
    float * __restrict__ res, const float * __restrict__ block,
    const float * __restrict__ inject, const float * __restrict__ norm_w,
    float * __restrict__ xn, int m, int hc, int hidden, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m * hc) return;
    const int t = row / hc;
    const int c = row - t * hc;
    const float gain =
        2.0f * w3::sigmoid_stable_f32(inject[static_cast<size_t>(t) * hc + c]);
    const int tid = static_cast<int>(threadIdx.x);
    float * rr = res + static_cast<size_t>(row) * hidden;
    const float * br = block + static_cast<size_t>(t) * hidden;
    const float * wr = norm_w + static_cast<size_t>(c) * hidden;
    float * yr = xn + static_cast<size_t>(row) * hidden;
    const int hv = hidden >> 2;
    float v[8];
    float sum = 0.0f;
    int nv = 0;
    for (int i = tid; i < hv; i += 256) {
        float4 b;
        __builtin_memcpy(&b, br + static_cast<size_t>(i) * 4, 16);
        float4 r;
        __builtin_memcpy(&r, rr + static_cast<size_t>(i) * 4, 16);
        r.x += b.x * gain;
        r.y += b.y * gain;
        r.z += b.z * gain;
        r.w += b.w * gain;
        __builtin_memcpy(rr + static_cast<size_t>(i) * 4, &r, 16);
        v[nv * 4 + 0] = r.x;
        v[nv * 4 + 1] = r.y;
        v[nv * 4 + 2] = r.z;
        v[nv * 4 + 3] = r.w;
        sum += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ++nv;
    }
    __shared__ float wsum[4];
    __shared__ float inv_s;
    const int lane = tid & 63;
    const int wid = tid >> 6;
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    if (lane == 0) wsum[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? wsum[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_xor(s, off);
        if (lane == 0)
            inv_s = rsqrtf(s / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv = inv_s;
    int nv2 = 0;
    for (int i = tid; i < hv; i += 256) {
        float4 w;
        __builtin_memcpy(&w, wr + static_cast<size_t>(i) * 4, 16);
        float4 o;
        o.x = v[nv2 * 4 + 0] * inv * w.x;
        o.y = v[nv2 * 4 + 1] * inv * w.y;
        o.z = v[nv2 * 4 + 2] * inv * w.z;
        o.w = v[nv2 * 4 + 3] * inv * w.w;
        __builtin_memcpy(yr + static_cast<size_t>(i) * 4, &o, 16);
        ++nv2;
    }
}

// Deterministic per-row running mean used to build a chunk-level router-prob
// aggregate shared by the canonical and batched prefill paths.  Canonical
// calls it with m=1, start_count=pos%C; batched calls it with m=chunk rows and
// start_count=0.  Both execute the exact same per-element operation order:
//   row 0                -> s = rows[0]
//   row t (1-based count k) -> s += (rows[t] - s) / k
// so the resulting aggregate is bit-identical across the two paths.
__global__ void prefill_prob_mean_update_kernel(
    const float * __restrict__ rows, float * __restrict__ state,
    int m, int n, int start_count) {
    const int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float s;
    int t = 0;
    if (start_count == 0) {
        s = rows[j];
        t = 1;
    } else {
        s = state[j];
    }
    for (; t < m; ++t) {
        const float x = rows[static_cast<size_t>(t) * n + j];
        const float k = static_cast<float>(start_count + t + 1);
        s += (x - s) / k;
    }
    state[j] = s;
}
__global__ void prefill_mean_rows_kernel(
    const float * __restrict__ src, float * __restrict__ dst, int m, int n) {
    const int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float sum = 0.0f;
    for (int t = 0; t < m; ++t) sum += src[static_cast<size_t>(t) * n + j];
    dst[j] = sum / static_cast<float>(m);
}
__global__ void prefill_expand_hc_kernel(
    const float * __restrict__ emb, float * __restrict__ res,
    int m, int hidden, int hc) {
    const size_t total = static_cast<size_t>(m) * hc * hidden;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t t = idx / (static_cast<size_t>(hc) * hidden);
    const int d = static_cast<int>(idx % hidden);
    res[idx] = emb[t * hidden + d];
}

}  // namespace

extern "C" int si_hip_gfx906_prefill_hc_norm_batch_f32(
    void * stream, const float * res, const float * norm_w, float * xn,
    int m, int hc, int hidden, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !res || !norm_w || !xn || m <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    const unsigned rows = static_cast<unsigned>(m * hc);
    if (hidden > 2048 || rows <= 64) {
        // One row per CTA spreads small verify batches across more CUs while
        // preserving the exact 64-lane per-row reduction order.
        prefill_hc_norm_kernel<<<rows, 64, 0,
            reinterpret_cast<hipStream_t>(stream)>>>(
            res, norm_w, xn, m, hc, hidden, eps);
    } else {
        prefill_hc_norm_4row_kernel<<<(rows + 3) / 4, 256, 0,
            reinterpret_cast<hipStream_t>(stream)>>>(
            res, norm_w, xn, m, hc, hidden, eps);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
extern "C" int si_hip_gfx906_prefill_hc_prepare_batch_f32(
    void * stream, const float * li, float * lo, float * inject,
    int m, int low_rank, int hc, float inv_hc, int has_inject) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !li || !lo || m <= 0 || low_rank <= 0 || hc <= 0) return -1001;
    if (has_inject && !inject) return -1001;
    const size_t n = static_cast<size_t>(m) * (low_rank > hc ? low_rank : hc);
    const int threads = n >= 8192 ? 256 : 64;
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    prefill_hc_prepare_kernel<<<blocks, threads, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        li, lo, inject, m, low_rank, hc, inv_hc, has_inject);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
extern "C" int si_hip_gfx906_prefill_hc_mix_batch_f32(
    void * stream, const float * xn, const float * gate, float * mixed,
    int m, int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !xn || !gate || !mixed || m <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    size_t n = static_cast<size_t>(m) * hidden;
    if ((hidden & 3) == 0) n >>= 2;
    const int threads = n >= 16384 ? 256 : 64;
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    prefill_hc_mix_kernel<<<blocks, threads, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        xn, gate, mixed, m, hc, hidden);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
extern "C" int si_hip_gfx906_prefill_hc_combine_batch_f32(
    void * stream, float * res, const float * block, const float * inject,
    int m, int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !res || !block || !inject || m <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    if (hc <= 4096) {
        prefill_hc_combine_t512_kernel<<<m, 512, (size_t)hc * sizeof(float),
            reinterpret_cast<hipStream_t>(stream)>>>(
            res, block, inject, m, hc, hidden);
    } else {
        const unsigned blocks = static_cast<unsigned>(m * hc);
        prefill_hc_combine_kernel<<<blocks, 256, 0,
            reinterpret_cast<hipStream_t>(stream)>>>(
            res, block, inject, m, hc, hidden);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
extern "C" int si_hip_gfx906_prefill_hc_combine_norm_batch_f32(
    void * stream, float * res, const float * block, const float * inject,
    const float * norm_w, float * xn, int m, int hc, int hidden, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !res || !block || !inject || !norm_w || !xn || m <= 0 ||
        hc <= 0 || hidden <= 0)
        return -1001;
    const unsigned rows = static_cast<unsigned>(m * hc);
    if (hidden <= 2048 && (hidden & 3) == 0) {
        prefill_hc_combine_norm_fast_kernel<<<rows, 256, 0,
            reinterpret_cast<hipStream_t>(stream)>>>(
            res, block, inject, norm_w, xn, m, hc, hidden, eps);
    } else {
        prefill_hc_combine_norm_kernel<<<rows, 64, 0,
            reinterpret_cast<hipStream_t>(stream)>>>(
            res, block, inject, norm_w, xn, m, hc, hidden, eps);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
extern "C" int si_hip_gfx906_prefill_prob_mean_update_f32(
    void * stream, const float * rows, float * state,
    int m, int n, int start_count) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !rows || !state || m <= 0 || n <= 0 || start_count < 0)
        return -1001;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    prefill_prob_mean_update_kernel<<<blocks, 256, 0,
        reinterpret_cast<hipStream_t>(stream)>>>(rows, state, m, n, start_count);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
extern "C" int si_hip_gfx906_prefill_mean_rows_f32(
    void * stream, const float * src, float * dst, int m, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !src || !dst || m <= 0 || n <= 0) return -1001;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    prefill_mean_rows_kernel<<<blocks, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        src, dst, m, n);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
extern "C" int si_hip_gfx906_prefill_expand_hc_f32(
    void * stream, const float * emb, float * res, int m, int hidden, int hc) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !emb || !res || m <= 0 || hidden <= 0 || hc <= 0) return -1001;
    const size_t n = static_cast<size_t>(m) * hc * hidden;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    prefill_expand_hc_kernel<<<blocks, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        emb, res, m, hidden, hc);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}
