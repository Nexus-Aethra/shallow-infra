// Shallow Infra gfx906 — chunked argmax for large rows-n (vocab head).
//
// Single-block argmax serializes the whole row over the stride loop; for
// vocab-sized rows this is latency-bound.  Split each row into <=64 chunks,
// reduce per-chunk (float,index) into an order-preserving uint64 key, then
// reduce the keys deterministically (larger value, then smaller index).
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__device__ uint64_t g_argmax_scratch[512 * 1024];  // 4 MiB fixed device scratch

__device__ __forceinline__ uint32_t order_key(float v) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &v, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t argmax_key(float v, int idx) {
    return (static_cast<uint64_t>(order_key(v)) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu ^ static_cast<uint32_t>(idx));
}

__global__ void argmax_stage1_kernel(
    const float * __restrict__ x, uint64_t * __restrict__ part, int rows,
    int n, int chunks, int csz) {
    const int c = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int start = c * csz;
    if (start >= n) {
        if (threadIdx.x == 0)
            part[static_cast<size_t>(row) * chunks + c] = 0ull;
        return;
    }
    int end = start + csz;
    if (end > n) end = n;
    const float * xr = x + static_cast<size_t>(row) * n;
    float bv = -INFINITY;
    int bi = INT32_MAX;
    for (int i = start + static_cast<int>(threadIdx.x); i < end;
         i += static_cast<int>(blockDim.x)) {
        const float v = xr[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    __shared__ float sv[8];
    __shared__ int sidx[8];
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int wid = static_cast<int>(threadIdx.x) >> 6;
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off);
        const int oi = __shfl_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[wid] = bv;
        sidx[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
        const int nw = static_cast<int>(blockDim.x) >> 6;
        float v = (lane < nw) ? sv[lane] : -INFINITY;
        int idx = (lane < nw) ? sidx[lane] : INT32_MAX;
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_down(v, off);
            const int oi = __shfl_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0)
            part[static_cast<size_t>(row) * chunks + c] = argmax_key(v, idx);
    }
}

__global__ void argmax_stage2_kernel(
    const uint64_t * __restrict__ part, int32_t * __restrict__ out_idx,
    int rows, int chunks) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    uint64_t key = (lane < chunks)
        ? part[static_cast<size_t>(row) * chunks + lane] : 0ull;
    for (int off = 32; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_down(key, off);
        if (ok > key) key = ok;
    }
    if (lane == 0) {
        const uint32_t low = static_cast<uint32_t>(key);
        out_idx[row] = static_cast<int32_t>(0xFFFFFFFFu ^ low);
    }
}

}  // namespace

extern "C" int si_hip_gfx906_vec_argmax_f32_chunked(
    void * stream, const float * x, int32_t * out_idx, int rows, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !x || !out_idx || rows <= 0 || n <= 0) return -1001;
    if (n < 8192) return -1002;  // small rows stay on the single-block kernel
    constexpr int kMaxChunks = 64;
    int chunks = kMaxChunks;
    if (chunks > n) chunks = n;
    const int csz = (n + chunks - 1) / chunks;
    const size_t part_n = static_cast<size_t>(rows) * static_cast<size_t>(chunks);
    constexpr size_t kScratchKeys = 512 * 1024;  // 4 MiB
    if (part_n > kScratchKeys) return -1003;
    static uint64_t * g_scratch_ptr = nullptr;
    if (!g_scratch_ptr) {
        void * p = nullptr;
        if (hipGetSymbolAddress(&p, g_argmax_scratch) != hipSuccess || !p)
            return -1004;
        g_scratch_ptr = static_cast<uint64_t *>(p);
    }
    uint64_t * part = g_scratch_ptr;
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid1(static_cast<unsigned>(chunks), static_cast<unsigned>(rows));
    argmax_stage1_kernel<<<grid1, 256, 0, s>>>(x, part, rows, n, chunks, csz);
    argmax_stage2_kernel<<<static_cast<unsigned>(rows), 64, 0, s>>>(
        part, out_idx, rows, chunks);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
