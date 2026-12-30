#pragma once
// Bandwidth-oriented Q8_0 GEMV (m == 1, GGUF w_type = 8, kind = 0) for gfx906.
//
// Scope: non-expert matvec dispatched from launch_gemv_on case 0 only.  Expert
// GEMV goes through gfx906_moe_grouped* and never calls into this header.
// Pure-equivalence algorithmic optimization (no approximation, no repack):
//  * 2 adjacent lanes cooperate on one 32-value Q8_0 block (p = gl >> 1 selects
//    the 16-block pair within the LPR-lane row group, h = gl & 1 selects the
//    16-byte half).  Each lane loads one 16B uint4 of qs via __builtin_memcpy
//    (unaligned safe on 34B block stride) plus one 2B fp16 scale shared by the
//    lane pair.  Consecutive lane pairs read consecutive 32B qs chunks with
//    uniform stride 34B, covering 32/34 = 94% of each DRAM sector with pure
//    coalesced loads.
//  * x is staged once per threadblock in LDS (cols * 4 bytes, <= 32 KiB for
//    cols = 8192) using an invertible XOR permutation on float4 chunk indices:
//      swz4(c) = c ^ ((c >> 3) & 3)
//    Only bits 0..1 change, and bits 3..4 of the source index lie inside the
//    same 8-float4 group, so the permutation never crosses group boundaries
//    and never indexes past NB*8 chunks.  Under our 2-lanes-per-block mapping,
//    each 8-lane group touches 8 distinct bank groups (conflict-free).
//  * Compile-time NB = cols/32 with NB % (LPR/2) == 0 lets every lane process
//    exactly 16 values per inner iteration with zero `b < nb` guards and
//    immediate LDS offsets; the b0 loop is unrolled by UNR.  Partial tail row
//    tiles clamp load pointers to row rows-1 outside the loop and predicate
//    stores with row0 + r < rows, so non-multiple row counts never read out of
//    bounds and produce exact results.
//  * Signed int8 dot products use unsigned-byte conversion after XOR 0x80:
//      u = q ^ 0x80808080u  ->  (unsigned char)u = (int8)q + 128
//    which maps to single-instruction v_cvt_f32_ubyte0..3 conversions, then
//    subtracts 128 * sum(x_chunk16) computed in registers from the same LDS
//    values (algebraic identity: sum(q*x) = sum((q+128)*x) - 128*sum(x)).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>

namespace si_q8_matvec_opt {

__device__ __forceinline__ float q8_opt_f16_to_f32(uint16_t h) {
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ uint32_t q8_opt_swz4(uint32_t c) {
    return c ^ ((c >> 3) & 3u);
}

__device__ __forceinline__ float q8_opt_dot16_u8(
    uint4 qv, float4 x0, float4 x1, float4 x2, float4 x3, float xs16) {
    const uint32_t w0 = qv.x ^ 0x80808080u;
    const uint32_t w1 = qv.y ^ 0x80808080u;
    const uint32_t w2 = qv.z ^ 0x80808080u;
    const uint32_t w3 = qv.w ^ 0x80808080u;
    const float s = (float)(unsigned char)w0 * x0.x +
                    (float)(unsigned char)(w0 >> 8) * x0.y +
                    (float)(unsigned char)(w0 >> 16) * x0.z +
                    (float)(unsigned char)(w0 >> 24) * x0.w;
    const float t = (float)(unsigned char)w1 * x1.x +
                    (float)(unsigned char)(w1 >> 8) * x1.y +
                    (float)(unsigned char)(w1 >> 16) * x1.z +
                    (float)(unsigned char)(w1 >> 24) * x1.w;
    const float u = (float)(unsigned char)w2 * x2.x +
                    (float)(unsigned char)(w2 >> 8) * x2.y +
                    (float)(unsigned char)(w2 >> 16) * x2.z +
                    (float)(unsigned char)(w2 >> 24) * x2.w;
    const float v = (float)(unsigned char)w3 * x3.x +
                    (float)(unsigned char)(w3 >> 8) * x3.y +
                    (float)(unsigned char)(w3 >> 16) * x3.z +
                    (float)(unsigned char)(w3 >> 24) * x3.w;
    return ((s + t) + (u + v)) - 128.0f * xs16;
}

template <int R, int LPR, int NB, int BLK, int UNR>
__global__ void __launch_bounds__(BLK) q8_opt_gemv_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, size_t row_bytes) {
    static_assert(NB % (LPR / 2) == 0, "NB must be a multiple of blocks per pass");
    static_assert(BLK % LPR == 0, "block threads must contain whole row groups");
    extern __shared__ __align__(16) float4 sx4[];
    for (int idx = static_cast<int>(threadIdx.x); idx < NB * 8; idx += BLK) {
        sx4[q8_opt_swz4(static_cast<uint32_t>(idx))] =
            reinterpret_cast<const float4*>(x)[idx];
    }
    __syncthreads();

    constexpr int bstep = LPR / 2;
    const int gid = static_cast<int>(threadIdx.x) / LPR;
    const int gl = static_cast<int>(threadIdx.x) % LPR;
    const int p = gl >> 1;
    const int h = gl & 1;
    const size_t row0 = static_cast<size_t>(blockIdx.x) * (BLK / LPR) * R +
                        static_cast<size_t>(gid) * R;
    const size_t last_row = static_cast<size_t>(rows - 1);
    const uint8_t* rp[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        size_t rr = row0 + r;
        if (rr > last_row) rr = last_row;
        rp[r] = w + rr * row_bytes + static_cast<size_t>(p) * 34;
    }
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const int xo = h * 4;

    #pragma unroll UNR
    for (int b0 = 0; b0 < NB; b0 += bstep) {
        uint4 qv[R];
        uint16_t dh[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = rp[r] + static_cast<size_t>(b0) * 34;
            __builtin_memcpy(&qv[r], blk + 2 + h * 16, 16);
            __builtin_memcpy(&dh[r], blk, 2);
        }
        float4 xv[4];
        const int c0 = (b0 + p) * 8 + xo;
        #pragma unroll
        for (int i = 0; i < 4; ++i) xv[i] = sx4[q8_opt_swz4(static_cast<uint32_t>(c0 + i))];
        const float xs16 =
            ((xv[0].x + xv[0].y) + (xv[0].z + xv[0].w)) +
            ((xv[1].x + xv[1].y) + (xv[1].z + xv[1].w)) +
            ((xv[2].x + xv[2].y) + (xv[2].z + xv[2].w)) +
            ((xv[3].x + xv[3].y) + (xv[3].z + xv[3].w));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(q8_opt_f16_to_f32(dh[r]),
                          q8_opt_dot16_u8(qv[r], xv[0], xv[1], xv[2], xv[3], xs16),
                          acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1) {
            acc[r] += __shfl_xor(acc[r], off, LPR);
        }
        if (gl == 0 && row0 + static_cast<size_t>(r) < static_cast<size_t>(rows)) {
            y[row0 + static_cast<size_t>(r)] = acc[r];
        }
    }
}

template <int R, int LPR, int NB, int BLK, int UNR>
inline bool launch_one(hipStream_t stream, const uint8_t* w, const float* x,
                       float* y, int rows, size_t row_bytes) {
    const int rpb = (BLK / LPR) * R;
    const long long g64 = (static_cast<long long>(rows) + rpb - 1) / rpb;
    if (g64 <= 0 || g64 > 2147483647LL) return false;
    // LDS footprint: NB * 8 float4 chunks = NB * 128 bytes = cols * 4 bytes.
    q8_opt_gemv_kernel<R, LPR, NB, BLK, UNR>
        <<<static_cast<int>(g64), BLK, static_cast<size_t>(NB) * 128, stream>>>(
            w, x, y, rows, row_bytes);
    return true;
}

// Shape-driven dispatch with runtime row-count thresholds.  Non-target shapes
// return false so the caller falls back to the pre-existing case-0 kernel.
// SI_Q8_FAST_GEMV=0 disables this header completely and preserves the exact
// original case-0 dispatch path.
inline bool try_launch(hipStream_t stream, const uint8_t* w, const float* x,
                       float* y, int rows, int cols, size_t row_bytes) {
    static const bool enabled = [] {
        const char* e = std::getenv("SI_Q8_FAST_GEMV");
        return !(e && e[0] == '0');
    }();
    if (!enabled || !w || !x || !y || rows <= 0 || (cols & 31) != 0) return false;
    if (row_bytes != static_cast<size_t>(cols >> 5) * 34) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) return false;

    switch (cols) {
        case 2048:
            if (rows < 256) {
                return launch_one<1, 64, 64, 256, 16>(stream, w, x, y, rows, row_bytes);
            }
            if (rows < 1024) {
                return launch_one<1, 32, 64, 512, 16>(stream, w, x, y, rows, row_bytes);
            }
            return launch_one<1, 32, 64, 256, 16>(stream, w, x, y, rows, row_bytes);
        case 4096:
            if (rows < 4096) {
                return launch_one<1, 64, 128, 512, 4>(stream, w, x, y, rows, row_bytes);
            }
            return launch_one<2, 32, 128, 256, 4>(stream, w, x, y, rows, row_bytes);
        case 8192:
            if (rows < 4096) {
                return launch_one<1, 64, 256, 512, 4>(stream, w, x, y, rows, row_bytes);
            }
            return launch_one<2, 64, 256, 512, 4>(stream, w, x, y, rows, row_bytes);
        case 256:
            if (rows >= 128) {
                // Narrow-column projection: LPR=8, R=2, BLK=128 spreads rows over ~4x more blocks
                // than LPR=16, R=2, BLK=256 and cuts per-lane column chains, improving latency hiding.
                return launch_one<2, 8, 8, 128, 16>(stream, w, x, y, rows, row_bytes);
            }
            return false;
        case 512:
            if (rows >= 1024) {
                // <1,32,16,256,16> exhibits a driver/hardware launch-grid stall for grid in [505,514]
                // (rows 4033..4112): dispatch that window to R=2,LPR=16,BLK=128 which is stall-free.
                const int grid_256 = (rows + 7) >> 3;
                if (grid_256 >= 505 && grid_256 <= 514) {
                    return launch_one<2, 16, 16, 128, 16>(stream, w, x, y, rows, row_bytes);
                }
                return launch_one<1, 32, 16, 256, 16>(stream, w, x, y, rows, row_bytes);
            }
            return false;
        default:
            return false;
    }
}

}  // namespace si_q8_matvec_opt
