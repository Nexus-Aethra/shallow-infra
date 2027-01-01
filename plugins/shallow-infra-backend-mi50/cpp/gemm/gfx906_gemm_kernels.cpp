// Shallow Infra gfx906 — W1 stream-aware quantized GEMV/GEMM kernels.
//
// This is a NEW file (W1 ownership).  It deliberately does not modify
// gfx906_kernels.cpp: the m==1 GEMV here is a stream-aware re-implementation
// of the validated algorithm (same per-lane block mapping), and the m>1 GEMM
// adds token tiling with weight decode reuse across TM tokens per warp.
//
// Grid mapping:
//   * GEMV: one warp per weight row; block = 4 warps (256 threads).
//   * GEMM: one warp per (weight row, token group of TM); task id maps to
//     (row, token group).  Arbitrary m is handled by a masked tail group.
//
// All launches are enqueued on the caller-provided compute stream; no host
// or device synchronization is performed.

#include "gemm/gfx906_gemm_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_quant_common.h"
#include "gemm/gfx906_matvec_q6k_opt.h"
#include "gemm/gfx906_matvec_q8_opt.h"
#include "core/gfx906_memory_abi.h"
#include "gemm/gfx906_prefill_gemm_opt.h"
#include "gemm/gfx906_qgemm_smallm.h"
#include "gemm/gfx906_qgemm_q6k_smallm.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdlib>

#include <cstdint>
#include <cstdio>

namespace {

using namespace siw1;

// ---------------------------------------------------------------------------
// m == 1 decode GEMV
// ---------------------------------------------------------------------------
template <int Kind>
__global__ void __launch_bounds__(kThreads) qgemv_kernel(
    const uint8_t * __restrict__ weights,
    const float * __restrict__ x,
    float * __restrict__ y,
    int rows,
    int cols,
    size_t row_bytes) {
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;
    const uint8_t * wrow = weights + static_cast<size_t>(row) * row_bytes;
    float sum = dot_quant_row<Kind>(wrow, x, cols, lane);
    sum = warp_allreduce_sum(sum);
    if (lane == 0) y[row] = sum;
}

// Coalesced Q8_0 decode GEMV: LPR lanes per row, SUBS lanes cooperating on each
// 32-value Q8_0 block so adjacent lanes read contiguous float4 of x.  Operates
// directly on the original packed 34-byte BlockQ8_0 rows (no weight repack).
__device__ __forceinline__ float q8_hw_scale(uint16_t h) {
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
}

template <int LPR, int SUBS>
__global__ void __launch_bounds__(kThreads) qgemv_q8_fast_kernel(
    const uint8_t * __restrict__ weights,
    const float * __restrict__ x,
    float * __restrict__ y,
    int rows,
    int cols,
    size_t row_bytes) {
    const int groups_per_block = kThreads / LPR;
    const int row = static_cast<int>(blockIdx.x) * groups_per_block +
                    static_cast<int>(threadIdx.x) / LPR;
    const int gl = static_cast<int>(threadIdx.x) % LPR;
    const int bi = gl / SUBS;
    const int si = gl % SUBS;
    constexpr int kSlice = 32 / SUBS;
    if (row >= rows) return;
    const uint8_t * wrow = weights + static_cast<size_t>(row) * row_bytes;
    const int nblocks = cols >> 5;
    const int bstep = LPR / SUBS;
    float acc0 = 0.0f, acc1 = 0.0f;
    int it = 0;
    for (int b0 = 0; b0 < nblocks; b0 += bstep, ++it) {
        const int b = b0 + bi;
        if (b < nblocks) {
            const uint8_t * blk = wrow + static_cast<size_t>(b) * 34;
            const float d = q8_hw_scale(*reinterpret_cast<const uint16_t *>(blk));
            const uint8_t * qp = blk + 2 + si * kSlice;
            const int col0 = b * 32 + si * kSlice;
            float part = 0.0f;
            #pragma unroll
            for (int k = 0; k < kSlice / 4; ++k) {
                const uint32_t pk =
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(qp + k * 4)) |
                    (static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(qp + k * 4 + 2)) << 16);
                const float4 xv = *reinterpret_cast<const float4 *>(x + col0 + k * 4);
                part += static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * xv.x +
                        static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * xv.y +
                        static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * xv.z +
                        static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * xv.w;
            }
            if (it & 1) acc1 += d * part; else acc0 += d * part;
        }
    }
    float acc = acc0 + acc1;
    #pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 64);
    if (gl == 0) y[row] = acc;
}

template <int LPR, int SUBS>
inline void launch_q8_variant(hipStream_t stream, int blocks_rows,
                              const uint8_t * wb, const float * x, float * y,
                              int rows, int cols, size_t row_bytes) {
    const int gpb = kThreads / LPR;
    const int blocks = (rows + gpb - 1) / gpb;
    (void)blocks_rows;
    qgemv_q8_fast_kernel<LPR, SUBS><<<blocks, kThreads, 0, stream>>>(wb, x, y, rows, cols, row_bytes);
}

// ---------------------------------------------------------------------------
// m > 1 GEMM: TM tokens per warp, weight bytes decoded once per token group
// ---------------------------------------------------------------------------
template <int Kind, int TM>
__global__ void __launch_bounds__(kThreads) qgemm_multi_kernel(
    const uint8_t * __restrict__ weights,
    const float * __restrict__ x,
    float * __restrict__ y,
    int rows,
    int cols,
    int m,
    size_t row_bytes) {
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int ngroups = (m + TM - 1) / TM;
    const int task = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (task >= rows * ngroups) return;
    const int row = task % rows;
    const int tg = task / rows;
    const int t0 = tg * TM;
    const int mtok = m - t0 < TM ? m - t0 : TM;

    const uint8_t * wrow = weights + static_cast<size_t>(row) * row_bytes;
    const float * xbase = x + static_cast<size_t>(t0) * cols;
    float acc[TM];
    dot_quant_row_multi<Kind, TM>(wrow, xbase, cols, lane, mtok, acc);

    for (int j = 0; j < TM; ++j) {
        if (j >= mtok) break;
        float s = warp_allreduce_sum(acc[j]);
        if (lane == 0) {
            y[static_cast<size_t>(t0 + j) * rows + row] = s;
        }
    }
}

inline int launch_gemv_on(
    hipStream_t stream, int kind,
    const void * w, const float * x, float * y,
    int rows, int cols, size_t row_bytes) {
    const int blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const uint8_t * wb = static_cast<const uint8_t *>(w);
    switch (kind) {
        case 0: {
            static const bool q8_fast = [] {
                const char * e = std::getenv("SI_Q8_FAST_GEMV");
                return !(e && e[0] == '0');
            }();
            if (q8_fast && (cols & 31) == 0) {
                if (si_q8_matvec_opt::try_launch(stream, wb, x, y, rows, cols, row_bytes)) {
                    break;
                }
                // Pure shape-driven tile selection (no model constants):
                if (cols <= 512) {
                    launch_q8_variant<8, 8>(stream, blocks, wb, x, y, rows, cols, row_bytes);
                } else if (cols >= 6144) {
                    launch_q8_variant<64, 4>(stream, blocks, wb, x, y, rows, cols, row_bytes);
                } else if (cols <= 2560) {
                    launch_q8_variant<64, 8>(stream, blocks, wb, x, y, rows, cols, row_bytes);
                } else {
                    launch_q8_variant<32, 8>(stream, blocks, wb, x, y, rows, cols, row_bytes);
                }
            } else {
                qgemv_kernel<0><<<blocks, kThreads, 0, stream>>>(wb, x, y, rows, cols, row_bytes);
            }
            break;
        }
        case 1:
            qgemv_kernel<1><<<blocks, kThreads, 0, stream>>>(wb, x, y, rows, cols, row_bytes);
            break;
        case 2:
            qgemv_kernel<2><<<blocks, kThreads, 0, stream>>>(wb, x, y, rows, cols, row_bytes);
            break;
        case 3:
            if (!si_q6k_matvec_opt::try_launch(stream, wb, x, y, rows, cols, row_bytes)) {
                qgemv_kernel<3><<<blocks, kThreads, 0, stream>>>(wb, x, y, rows, cols, row_bytes);
            }
            break;
        default:
            return -1003;
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

template <int Kind, int TM>
inline int launch_gemm_tm(
    hipStream_t stream,
    const void * w, const float * x, float * y,
    int rows, int cols, int m, size_t row_bytes) {
    const int ngroups = (m + TM - 1) / TM;
    const int tasks = rows * ngroups;
    const int blocks = (tasks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    qgemm_multi_kernel<Kind, TM><<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint8_t *>(w), x, y, rows, cols, m, row_bytes);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

inline int launch_gemm_on(
    hipStream_t stream, int kind,
    const void * w, const float * x, float * y,
    int rows, int cols, int m, size_t row_bytes) {
    // Generic token tiling chosen only from the runtime m (no model constants).
    // TM=2 for tiny m, TM=4 for small batches, TM=8 for prefill/verify batches.
    int rc = -1003;
    if (m <= 2) {
        switch (kind) {
            case 0: rc = launch_gemm_tm<0, 2>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 1: rc = launch_gemm_tm<1, 2>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 2: rc = launch_gemm_tm<2, 2>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 3: rc = launch_gemm_tm<3, 2>(stream, w, x, y, rows, cols, m, row_bytes); break;
        }
    } else if (m <= 8) {
        switch (kind) {
            case 0: rc = launch_gemm_tm<0, 4>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 1: rc = launch_gemm_tm<1, 4>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 2: rc = launch_gemm_tm<2, 4>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 3: rc = launch_gemm_tm<3, 4>(stream, w, x, y, rows, cols, m, row_bytes); break;
        }
    } else {
        switch (kind) {
            case 0: rc = launch_gemm_tm<0, 8>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 1: rc = launch_gemm_tm<1, 8>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 2: rc = launch_gemm_tm<2, 8>(stream, w, x, y, rows, cols, m, row_bytes); break;
            case 3: rc = launch_gemm_tm<3, 8>(stream, w, x, y, rows, cols, m, row_bytes); break;
        }
    }
    return rc;
}

inline bool validate_quant(int kind, int rows, int cols, int m, size_t row_bytes) {
    if (kind < 0 || rows <= 0 || cols <= 0 || m <= 0) return false;
    const int align = quant_block_elems(kind);
    if (cols % align != 0) return false;
    if (row_bytes != row_bytes_for_kind(kind, cols)) return false;
    return true;
}

}  // namespace

extern "C" int si_hip_gfx906_qgemv_on_stream(
    void * stream_handle, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream_handle == nullptr || w_dev == nullptr || x_dev == nullptr || y_dev == nullptr)
        return -1001;
    const int kind = kind_from_wtype(w_type);
    if (!validate_quant(kind, rows, cols, 1, row_bytes)) return -1002;
    return launch_gemv_on(reinterpret_cast<hipStream_t>(stream_handle), kind,
                          w_dev, x_dev, y_dev, rows, cols, row_bytes);
}

extern "C" int si_hip_gfx906_qgemm_on_stream(
    void * stream_handle, int w_type,
    const void * w_dev, const float * x_dev, float * y_dev,
    int rows, int cols, int m, size_t row_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream_handle == nullptr || w_dev == nullptr || x_dev == nullptr || y_dev == nullptr)
        return -1001;
    const int kind = kind_from_wtype(w_type);
    if (!validate_quant(kind, rows, cols, m, row_bytes)) return -1002;
    if (m == 1) {
        return launch_gemv_on(reinterpret_cast<hipStream_t>(stream_handle), kind,
                              w_dev, x_dev, y_dev, rows, cols, row_bytes);
    }
    if (kind == 0 && w_type == 8 && m >= 2 && m <= 4) {
        if (si_hip_gfx906_qgemm_smallm_q8_shape_ok(rows, cols, m)) {
            if (si_hip_gfx906_qgemm_smallm_q8_on_stream(
                    stream_handle, w_dev, x_dev, y_dev, rows, cols, m, row_bytes) == 0)
                return 0;
        }
        // Non-weight-reuse small shapes: keep the decode GEMV per token; it is
        // faster than the generic token-tiled GEMM for small-row m <= 4.
        hipStream_t s = reinterpret_cast<hipStream_t>(stream_handle);
        for (int t = 0; t < m; ++t) {
            const int rc = launch_gemv_on(
                s, kind, w_dev, x_dev + static_cast<size_t>(t) * cols,
                y_dev + static_cast<size_t>(t) * rows, rows, cols, row_bytes);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (kind == 3 && w_type == 14 && m >= 2 && m <= 4 &&
        si_hip_gfx906_qgemm_smallm_q6k_shape_ok(rows, cols, m)) {
        if (si_hip_gfx906_qgemm_smallm_q6k_on_stream(
                stream_handle, w_dev, x_dev, y_dev, rows, cols, m, row_bytes,
                cols, rows) == 0)
            return 0;
    }
    if (kind == 0 && w_type == 8 && rows >= 4096) {
        static const bool prefill_gemm_on = [] {
            const char * e = std::getenv("SI_PREFILL_GEMM");
            return !(e && e[0] == '0');
        }();
        if (prefill_gemm_on) {
            if (si_hip_gfx906_prefill_gemm_opt_on_stream(
                    stream_handle, w_type, w_dev, x_dev, y_dev, rows, cols, m,
                    row_bytes) == 0)
                return 0;
        }
    }
    return launch_gemm_on(reinterpret_cast<hipStream_t>(stream_handle), kind,
                          w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
}

extern "C" int si_hip_gfx906_device_meminfo(size_t * free_bytes, size_t * total_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (free_bytes == nullptr || total_bytes == nullptr) return -1001;
    // Read-only query forwarded to the single physical-layer implementation
    // (gfx906_memory.cpp); this kernel translation unit never calls the
    // HIP allocation/query runtime directly.
    return si_hip_gfx906_mem_info(free_bytes, total_bytes);
}
