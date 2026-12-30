// Shallow Infra gfx906 — batch-prefill Q8_0 LDS tiled GEMM + batched HC ops.
//
// A 128-thread block computes a BM=32 token x BN=64 row tile with 4x4 register
// microtiles over BK=32 K-slices staged in LDS (As [tok][k] stride 36, Bs [k][row]
// stride 68).  Each Q8_0 weight block is read from HBM once per 32 tokens and
// reused from LDS with 16 register accumulators per thread.  Narrow-row shapes
// optionally use deterministic split-K into caller workspace (no atomics).
//
// All shapes/strides are runtime parameters.  Q8_0 34B blocks are read via
// __builtin_memcpy (never unaligned pointer casts).  Static LDS = 13 KiB/block.

#include "gfx906_prefill_gemm_opt.h"

#include "mi50_card_api.h"
#include "gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 128;
constexpr int kBM = 32;
constexpr int kBK = 32;
constexpr int kBN = 64;
constexpr int kBNs = 68;

__device__ __forceinline__ float q8_scale_from_bits(uint16_t hbits) {
    __half h;
    __builtin_memcpy(&h, &hbits, 2);
    return __half2float(h);
}

__global__ __launch_bounds__(kThreads, 4) void prefill_q8_gemm_k32_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    float * __restrict__ ws,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) float As[kBM * 36];
    __shared__ __align__(16) float Bs[kBK * kBNs];

    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int tok0 = static_cast<int>(blockIdx.z) * kBM;
    const int k_start = split * k_per_split;
    const int k_end = min(cols, k_start + k_per_split);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = k_start; k0 < k_end; k0 += kBK) {
        // As[t][kl]: 32 tokens x 32 k -> 256 float4 tasks over 128 threads.
        #pragma unroll
        for (int p = tid; p < 256; p += kThreads) {
            const int t = p >> 3;
            const int kl = (p & 7) * 4;
            const int gt = tok0 + t;
            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gt < m && k0 + kl < k_end) {
                const int rem = k_end - (k0 + kl);
                if (rem >= 4) {
                    float4 v;
                    __builtin_memcpy(&v, x + static_cast<size_t>(gt) * cols + k0 + kl, 16);
                    tmp[0] = v.x; tmp[1] = v.y; tmp[2] = v.z; tmp[3] = v.w;
                } else {
                    for (int j = 0; j < rem; ++j)
                        tmp[j] = x[static_cast<size_t>(gt) * cols + k0 + kl + j];
                }
            }
            __builtin_memcpy(&As[t * 36 + kl], tmp, 16);
        }
        // Bs[kl][rl]: 64 weight rows -> 128 half-block tasks of 16 quants.
        {
            const int t = tid;
            const int rl = t >> 1;
            const int half = t & 1;
            const int r = row0 + rl;
            const int kb = half * 16;
            if (r < rows && k0 + kb < cols) {
                const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes +
                                      static_cast<size_t>(k0 >> 5) * 34;
                uint16_t hb = 0;
                __builtin_memcpy(&hb, blk, 2);
                const float d = q8_scale_from_bits(hb);
                uint32_t q[4];
                __builtin_memcpy(q, blk + 2 + half * 16, 16);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int v = static_cast<int>(
                        static_cast<int8_t>((q[j >> 2] >> ((j & 3) * 8)) & 0xFFu));
                    Bs[(kb + j) * kBNs + rl] = d * static_cast<float>(v);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    Bs[(kb + j) * kBNs + rl] = 0.0f;
            }
        }
        __syncthreads();

        const int c_tx = tid & 15;
        const int c_ty = tid >> 4;
        #pragma unroll 4
        for (int k = 0; k < 32; k += 2) {
            float2 a[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                __builtin_memcpy(&a[i], &As[(c_ty * 4 + i) * 36 + k], 8);
            float4 b0, b1;
            __builtin_memcpy(&b0, &Bs[(k + 0) * kBNs + c_tx * 4], 16);
            __builtin_memcpy(&b1, &Bs[(k + 1) * kBNs + c_tx * 4], 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][0] += a[i].x * b0.x; acc[i][1] += a[i].x * b0.y;
                acc[i][2] += a[i].x * b0.z; acc[i][3] += a[i].x * b0.w;
                acc[i][0] += a[i].y * b1.x; acc[i][1] += a[i].y * b1.y;
                acc[i][2] += a[i].y * b1.z; acc[i][3] += a[i].y * b1.w;
            }
        }
        __syncthreads();
    }

    const int c_tx = tid & 15;
    const int c_ty = tid >> 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty * 4 + i;
        if (gt >= m) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gr = row0 + c_tx * 4 + j;
            if (gr >= rows) continue;
            if (n_split > 1)
                ws[(static_cast<size_t>(split) * m + gt) * rows + gr] = acc[i][j];
            else
                y[static_cast<size_t>(gt) * rows + gr] = acc[i][j];
        }
    }
}

__global__ void prefill_gemm_reduce_ws_kernel(
    const float * __restrict__ ws, float * __restrict__ y,
    size_t total, int n_split) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float s = 0.0f;
    for (int k = 0; k < n_split; ++k) s += ws[static_cast<size_t>(k) * total + i];
    y[i] = s;
}

int launch_q8_tiled(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                    const float * x, float * y, float * ws, size_t ws_floats,
                    int rows, int cols, int m, bool allow_splitk) {
    int n_split = 1;
    if (allow_splitk && cols >= 512) {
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
            const size_t need = static_cast<size_t>(reff) * m * rows;
            if (ws != nullptr && ws_floats >= need) {
                n_split = reff;
            }
        }
    }

    int kps = cols;
    int reff = n_split;
    if (n_split > 1) {
        kps = (cols / n_split + kBK - 1) / kBK * kBK;
        reff = std::max(1, (cols + kps - 1) / kps);
    }
    const dim3 grid(static_cast<unsigned>((rows + kBN - 1) / kBN),
                    static_cast<unsigned>(reff),
                    static_cast<unsigned>((m + kBM - 1) / kBM));
    prefill_q8_gemm_k32_kernel<<<grid, kThreads, 0, stream>>>(
        wb, row_bytes, x, y, ws, rows, cols, m, kps, reff);
    if (reff > 1) {
        const size_t total = static_cast<size_t>(m) * rows;
        const unsigned rblocks = static_cast<unsigned>((total + 255) / 256);
        prefill_gemm_reduce_ws_kernel<<<rblocks, 256, 0, stream>>>(ws, y, total, reff);
    }
    const hipError_t lerr = hipGetLastError();
    return lerr == hipSuccess ? 0 : -1000 - static_cast<int>(lerr);
}

// ---------------- Batched HC vector kernels ----------------

__global__ void __launch_bounds__(64) prefill_hc_norm_kernel(
    const float * __restrict__ res, const float * __restrict__ norm_w,
    float * __restrict__ xn, int m, int hc, int hidden, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m * hc) return;
    const int c = row % hc;
    const float * xr = res + static_cast<size_t>(row) * hidden;
    float * yr = xn + static_cast<size_t>(row) * hidden;
    const float * wr = norm_w + static_cast<size_t>(c) * hidden;
    float sum = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 64) {
        const float v = xr[i];
        sum += v * v;
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 64)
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
    if (idx >= static_cast<size_t>(m) * hidden) return;
    const int t = static_cast<int>(idx / hidden);
    const int d = static_cast<int>(idx % hidden);
    const size_t off = static_cast<size_t>(t) * hc * hidden + d;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t k = off + static_cast<size_t>(c) * hidden;
        sum += xn[k] * w3::sigmoid_stable_f32(gate[k]);
    }
    mixed[idx] = sum / static_cast<float>(hc);
}

__global__ void prefill_hc_combine_kernel(
    float * __restrict__ res, const float * __restrict__ block,
    const float * __restrict__ inject, int m, int hc, int hidden) {
    const size_t total = static_cast<size_t>(m) * hc * hidden;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t t = idx / (static_cast<size_t>(hc) * hidden);
    const size_t rem = idx % (static_cast<size_t>(hc) * hidden);
    const int c = static_cast<int>(rem / hidden);
    const int d = static_cast<int>(rem % hidden);
    const float gain = 2.0f * w3::sigmoid_stable_f32(
        inject[t * hc + c]);
    res[idx] += block[t * hidden + d] * gain;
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

extern "C" int si_hip_gfx906_prefill_gemm_opt_on_stream(
    void * stream_handle, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (w_type != 8 || rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0)
        return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    return launch_q8_tiled(reinterpret_cast<hipStream_t>(stream_handle),
                           static_cast<const uint8_t *>(w_dev), row_bytes,
                           x_dev, y_dev, nullptr, 0, rows, cols, m, false);
}

extern "C" int si_hip_gfx906_prefill_gemm_ws_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats,
    int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 1 || (cols & 31) != 0) return -1003;
    const size_t expect = static_cast<size_t>(cols / 32) * 34;
    if (row_bytes != expect) return -1003;
    return launch_q8_tiled(reinterpret_cast<hipStream_t>(stream_handle),
                           static_cast<const uint8_t *>(w_dev), row_bytes,
                           x_dev, y_dev, ws_dev, ws_floats, rows, cols, m, true);
}

extern "C" int si_hip_gfx906_prefill_hc_norm_batch_f32(
    void * stream, const float * res, const float * norm_w, float * xn,
    int m, int hc, int hidden, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !res || !norm_w || !xn || m <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    prefill_hc_norm_kernel<<<m * hc, 64, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        res, norm_w, xn, m, hc, hidden, eps);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}

extern "C" int si_hip_gfx906_prefill_hc_prepare_batch_f32(
    void * stream, const float * li, float * lo, float * inject,
    int m, int low_rank, int hc, float inv_hc, int has_inject) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !li || !lo || m <= 0 || low_rank <= 0 || hc <= 0) return -1001;
    if (has_inject && !inject) return -1001;
    const size_t n = static_cast<size_t>(m) * (low_rank > hc ? low_rank : hc);
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    prefill_hc_prepare_kernel<<<blocks, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        li, lo, inject, m, low_rank, hc, inv_hc, has_inject);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}

extern "C" int si_hip_gfx906_prefill_hc_mix_batch_f32(
    void * stream, const float * xn, const float * gate, float * mixed,
    int m, int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !xn || !gate || !mixed || m <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    const size_t n = static_cast<size_t>(m) * hidden;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    prefill_hc_mix_kernel<<<blocks, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        xn, gate, mixed, m, hc, hidden);
    return hipGetLastError() == hipSuccess ? 0 : -1000;
}

extern "C" int si_hip_gfx906_prefill_hc_combine_batch_f32(
    void * stream, float * res, const float * block, const float * inject,
    int m, int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !res || !block || !inject || m <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    const size_t n = static_cast<size_t>(m) * hc * hidden;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    prefill_hc_combine_kernel<<<blocks, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        res, block, inject, m, hc, hidden);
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

int si_hip_gfx906_event_elapsed_ms(void * start_ev, void * end_ev, float * ms_out) {
    if (!start_ev || !end_ev || !ms_out) return 1;
    return hipEventElapsedTime(ms_out, (hipEvent_t)start_ev, (hipEvent_t)end_ev) == hipSuccess ? 0 : 1;
}
