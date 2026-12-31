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
#include "gfx906_prefill_gemm_f16.h"
#include "gfx906_prefill_gemm_q8s.h"
#include "gfx906_prefill_gemm_tile.h"
#include "gfx906_prefill_gemm_sdot4.h"

#include "mi50_card_api.h"
#include "gfx906_w3_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kThreads = 128;
constexpr int kBM = 32;
constexpr int kBK = 32;
constexpr int kBN = 64;
constexpr int kBNs = 68;
constexpr int kAS = 36;

__device__ __forceinline__ float q8_scale_from_bits(uint16_t hbits) {
    __half h;
    __builtin_memcpy(&h, &hbits, 2);
    return __half2float(h);
}

// One K-slice staged from HBM into registers so the next slice's global loads
// can overlap the current slice's FMA loop (single LDS buffer stays 13 KiB).
struct Q8StageRegs {
    float4 a[2];
    uint4 q;
    uint16_t hb;
};

__device__ __forceinline__ void q8_stage_load(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, int rows, int m, int cols, int row0,
    int tok0, int k0, bool full_row, bool full_tok, int tid,
    Q8StageRegs & s) {
    // As: 32 tokens x 32 k = 256 float4 tasks, 2 per thread.
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kThreads;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const int gt = tok0 + t;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (full_tok || gt < m)
            __builtin_memcpy(&v, x + static_cast<size_t>(gt) * cols + k0 + kl, 16);
        s.a[u] = v;
    }
    // Bs: 64 weight rows x 32 quants = 128 half-block tasks of 16 quants.
    const int rl = tid >> 1;
    const int half = tid & 1;
    const int r = row0 + rl;
    if (full_row || r < rows) {
        const uint8_t * blk = wb + static_cast<size_t>(r) * row_bytes +
                              static_cast<size_t>(k0 >> 5) * 34;
        __builtin_memcpy(&s.hb, blk, 2);
        __builtin_memcpy(&s.q, blk + 2 + half * 16, 16);
    } else {
        s.hb = 0;
        s.q = make_uint4(0u, 0u, 0u, 0u);
    }
}
__device__ __forceinline__ void q8_stage_store(
    float * __restrict__ As, float * __restrict__ Bs, int tid,
    const Q8StageRegs & s) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kThreads;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        __builtin_memcpy(&As[t * kAS + kl], &s.a[u], 16);
    }
    const int rl = tid >> 1;
    const int kb = (tid & 1) * 16;
    const float d = q8_scale_from_bits(s.hb);
    const uint32_t q[4] = {s.q.x, s.q.y, s.q.z, s.q.w};
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int v = static_cast<int>(
            static_cast<int8_t>((q[j >> 2] >> ((j & 3) * 8)) & 0xFFu));
        Bs[(kb + j) * kBNs + rl] = d * static_cast<float>(v);
    }
}
__device__ __forceinline__ void q8_compute_tile(
    float acc[4][4], const float * __restrict__ As,
    const float * __restrict__ Bs, int tid) {
    const int c_tx = tid & 15;
    const int c_ty = tid >> 4;
    #pragma unroll
    for (int k = 0; k < kBK; k += 2) {
        float2 a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            __builtin_memcpy(&a[i], &As[(c_ty * 4 + i) * kAS + k], 8);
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
}
__device__ __forceinline__ void q8_store_tile(
    const float acc[4][4], float * __restrict__ dst, int rows, int m,
    int row0, int tok0, bool full_row, bool full_tok, int tid) {
    const int c_tx = tid & 15;
    const int c_ty = tid >> 4;
    const int rbase = c_tx * 4;
    if (full_row && ((rows & 3) == 0)) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gt = tok0 + c_ty * 4 + i;
            if (full_tok || gt < m) {
                float4 v = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                __builtin_memcpy(dst + static_cast<size_t>(gt) * rows + row0 + rbase,
                                 &v, 16);
            }
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = tok0 + c_ty * 4 + i;
        if (!full_tok && gt >= m) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gr = row0 + rbase + j;
            if (!full_row && gr >= rows) continue;
            dst[static_cast<size_t>(gt) * rows + gr] = acc[i][j];
        }
    }
}
__global__ __launch_bounds__(kThreads, 2) void prefill_q8_gemm_kernel(
    const uint8_t * __restrict__ wb, size_t row_bytes,
    const float * __restrict__ x, float * __restrict__ y,
    float * __restrict__ ws,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) float As[kBM * kAS];
    __shared__ __align__(16) float Bs[kBK * kBNs];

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
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (k_start < k_end) {
        Q8StageRegs regs;
        q8_stage_load(wb, row_bytes, x, rows, m, cols, row0, tok0, k_start,
                      full_row, full_tok, tid, regs);
        q8_stage_store(As, Bs, tid, regs);
        __syncthreads();
        for (int k0 = k_start; k0 < k_end; k0 += kBK) {
            const int kn = k0 + kBK;
            Q8StageRegs next;
            if (kn < k_end)
                q8_stage_load(wb, row_bytes, x, rows, m, cols, row0, tok0, kn,
                              full_row, full_tok, tid, next);
            q8_compute_tile(acc, As, Bs, tid);
            if (kn < k_end) {
                __syncthreads();
                q8_stage_store(As, Bs, tid, next);
                __syncthreads();
            }
        }
    }

    if (n_split > 1) {
        q8_store_tile(acc, ws + static_cast<size_t>(split) * m * rows, rows, m,
                      row0, tok0, full_row, full_tok, tid);
    } else {
        q8_store_tile(acc, y, rows, m, row0, tok0, full_row, full_tok, tid);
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
// Shape-category filter for the int8 sdot4 Q8 path.  Categories are keyed
// by the model's Q8_0 projection geometries so subsets can be enabled or
// skipped independently for accuracy/benefit gating.
unsigned sdot_shape_cat(int rows, int cols) {
    if (rows == 12288 && cols == 2048) return 1u << 0;  // gdn_proj qkv_gate
    if (rows == 2048 && cols == 4096) return 1u << 1;   // gdn_out / wo
    if (rows == 8192 && cols == 2048) return 1u << 2;   // attn_q
    if (rows == 512 && cols == 2048) return 1u << 3;    // attn_kv / shared gate+up
    if (rows == 2048 && cols == 512) return 1u << 4;    // shared down
    if (rows == 260 && cols == 8192) return 1u << 5;    // hc_mix down
    if (rows == 8192 && cols == 256) return 1u << 6;    // hc_mix up
    return 1u << 7;                                     // other
}
bool sdot_env_has(const char * list, const char * name) {
    if (!list || !list[0]) return false;
    const size_t n = std::strlen(name);
    const char * p = list;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        const char * q = p;
        while (*q && *q != ',') ++q;
        if (static_cast<size_t>(q - p) == n && std::strncmp(p, name, n) == 0)
            return true;
        p = q;
    }
    return false;
}
unsigned sdot_parse_mask(const char * env_name) {
    const char * e = std::getenv(env_name);
    if (!e || !e[0]) return 0;
    unsigned m = 0;
    if (sdot_env_has(e, "all")) m = 0xFFFFFFFFu;
    if (sdot_env_has(e, "gdn_proj")) m |= 1u << 0;
    if (sdot_env_has(e, "out")) m |= 1u << 1;
    if (sdot_env_has(e, "attn_q")) m |= 1u << 2;
    if (sdot_env_has(e, "attn_kv")) m |= 1u << 3;
    if (sdot_env_has(e, "shared_down")) m |= 1u << 4;
    if (sdot_env_has(e, "hc_down")) m |= 1u << 5;
    if (sdot_env_has(e, "hc_up")) m |= 1u << 6;
    if (sdot_env_has(e, "other")) m |= 1u << 7;
    if (sdot_env_has(e, "hc")) m |= (1u << 5) | (1u << 6);
    if (sdot_env_has(e, "shared")) m |= (1u << 3) | (1u << 4);
    if (sdot_env_has(e, "gdn")) m |= (1u << 0) | (1u << 1);
    if (sdot_env_has(e, "qkv")) m |= (1u << 2) | (1u << 3);
    return m;
}
int launch_q8_tiled(hipStream_t stream, const uint8_t * wb, size_t row_bytes,
                    const float * x, float * y, float * ws, size_t ws_floats,
                    int rows, int cols, int m, bool allow_splitk) {
    static const bool use_tile = [] {
        const char * e = std::getenv("SI_PREFILL_Q8_OLD");
        return !(e && e[0] == '1');
    }();
    // Approximate dot-product paths are opt-in (the default FP32 tile kernel
    // stays bit-close to the canonical matvec path):
    //   SI_PREFILL_Q8_FP16=1  packed FP16 fdot2 (dequant weights rounded to FP16)
    //   SI_PREFILL_Q8_FP16=2  exact-int8 weights in FP16 + per-block FP32 scale
    //   SI_PREFILL_Q8_FP16=3  sdot4 int8 with two-segment int8 activations
    //                         (~14-bit, exact int8 weights, ~7x lower error)
    static const int dot_mode = [] {
        const char * e = std::getenv("SI_PREFILL_Q8_FP16");
        if (!e) return 0;
        if (e[0] == '2') return 2;
        if (e[0] == '3') return 3;
        return e[0] == '1' ? 1 : 0;
    }();
    if (use_tile) {
        // int8 sdot4 Q8 path: env 0=off, 1=single-level, 2=two-level.
        // When unset, default to two-level only for the validated gdn_proj
        // category with m >= 128; the short chunk32 A/B path and the other
        // categories stay on the FP32 tile kernel.  An explicit
        // SI_PREFILL_Q8_FP16 (dot_mode != 0) keeps priority over this default.
        static const int q8_sdot_env = [] {
            const char * e = std::getenv("SI_PREFILL_Q8_SDOT");
            if (!e || !e[0]) return -1;
            const int v = std::atoi(e);
            return (v == 0 || v == 1 || v == 2) ? v : -1;
        }();
        // Default stays off (opt-in via SI_PREFILL_Q8_SDOT=2) until the
        // two-level accuracy gate is validated on full-model A/B.
        static const unsigned sdot_only_mask =
            sdot_parse_mask("SI_PREFILL_Q8_SDOT_ONLY");
        static const unsigned sdot_skip_mask =
            sdot_parse_mask("SI_PREFILL_Q8_SDOT_SKIP");
        const unsigned sdot_cat = sdot_shape_cat(rows, cols);
        const bool sdot_shape_ok =
            (sdot_only_mask == 0 || (sdot_only_mask & sdot_cat) != 0) &&
            (sdot_skip_mask & sdot_cat) == 0;
        // Default enables only the validated gdn_proj (12288x2048) category;
        // other shapes stay on the FP32 tile kernel (router-tie gate), and
        // SI_PREFILL_Q8_SDOT=2 opts in the full set.
        constexpr unsigned kSdotDefaultMask = 1u << 0;
        const int q8_sdot = (q8_sdot_env >= 0)
            ? (sdot_shape_ok ? q8_sdot_env : 0)
            : ((m >= 128 && sdot_shape_ok &&
                (kSdotDefaultMask & sdot_cat) != 0) ? 2 : 0);
        if (dot_mode != 0) {
            int rc;
            if (dot_mode == 2)
                rc = si_hip_gfx906_prefill_q8_gemm_f16i_on_stream(
                    reinterpret_cast<void *>(stream), wb, x, y,
                    allow_splitk ? ws : nullptr, allow_splitk ? ws_floats : 0,
                    rows, cols, m, row_bytes);
            else if (dot_mode == 3)
                rc = si_hip_gfx906_prefill_q8_gemm_q8s_on_stream(
                    reinterpret_cast<void *>(stream), wb, x, y,
                    allow_splitk ? ws : nullptr, allow_splitk ? ws_floats : 0,
                    rows, cols, m, row_bytes);
            else
                rc = si_hip_gfx906_prefill_q8_gemm_f16_on_stream(
                    reinterpret_cast<void *>(stream), wb, x, y,
                    allow_splitk ? ws : nullptr, allow_splitk ? ws_floats : 0,
                    rows, cols, m, row_bytes);
            if (rc == 0) return 0;
        } else if (q8_sdot != 0) {
            void * sh = reinterpret_cast<void *>(stream);
            float * wsp = allow_splitk ? ws : nullptr;
            const size_t wsf = allow_splitk ? ws_floats : 0;
            const int rc = (q8_sdot == 1)
                ? si_hip_gfx906_prefill_q8_gemm_sdot4_1lvl_on_stream(
                      sh, wb, x, y, wsp, wsf, rows, cols, m, row_bytes)
                : si_hip_gfx906_prefill_q8_gemm_sdot4_on_stream(
                      sh, wb, x, y, wsp, wsf, rows, cols, m, row_bytes);
            if (rc == 0) return 0;
        }
        static const int tile_variant = [] {
            const char * e = std::getenv("SI_PREFILL_Q8_TILE");
            if (!e) return 0;
            if (std::strcmp(e, "bn128") == 0) return 1;
            if (std::strcmp(e, "bm64") == 0) return 2;
            if (std::strcmp(e, "bm64bn128") == 0) return 3;
            return 0;
        }();
        void * sh = reinterpret_cast<void *>(stream);
        float * wsp = allow_splitk ? ws : nullptr;
        const size_t wsf = allow_splitk ? ws_floats : 0;
        int rc = -1003;
        if (tile_variant == 1)
            rc = si_hip_gfx906_prefill_q8_gemm_tile128_on_stream(
                sh, wb, x, y, wsp, wsf, rows, cols, m, row_bytes);
        else if (tile_variant == 2)
            rc = si_hip_gfx906_prefill_q8_gemm_tilebm64_on_stream(
                sh, wb, x, y, wsp, wsf, rows, cols, m, row_bytes);
        else if (tile_variant == 3)
            rc = si_hip_gfx906_prefill_q8_gemm_tilebm64bn128_on_stream(
                sh, wb, x, y, wsp, wsf, rows, cols, m, row_bytes);
        if (rc == 0) return 0;
        return si_hip_gfx906_prefill_q8_gemm_tile_on_stream(
            sh, wb, x, y, wsp, wsf, rows, cols, m, row_bytes);
    }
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
    prefill_q8_gemm_kernel<<<grid, kThreads, 0, stream>>>(
        wb, row_bytes, x, y, ws, rows, cols, m, kps, reff);
    if (reff > 1) {
        const size_t total = static_cast<size_t>(m) * rows;
        const unsigned rblocks = static_cast<unsigned>((total + 255) / 256);
        prefill_gemm_reduce_ws_kernel<<<rblocks, 256, 0, stream>>>(ws, y, total, reff);
    }
    const hipError_t lerr = hipGetLastError();
    return lerr == hipSuccess ? 0 : -1000 - static_cast<int>(lerr);
}

// ---------------- F32 tiled GEMM (router M>1) ----------------
//
// y[m][rows] = x[m][cols] * W[rows][cols]^T for row-major f32 W.
// BM=32 tokens x BN=64 rows, BK=32 K-slices staged in LDS as row-major
// float4 tiles (Xs [tok][k] stride 36, Ws [row][k] stride 36).  Both global
// loads and LDS stores are coalesced 16 B vector transactions; the inner loop
// holds a 4x4 register microtile (16 accumulators) mirroring the Q8 tile
// kernel.  Split-K uses the historical 32-row-block rule evaluated per
// 32-token tile so the split count and per-output K accumulation order are
// independent of the chunk size (bit-identical across chunk32/128/256 and to
// the previous BN=32 kernel).

constexpr int kF32Threads = 128;
constexpr int kF32BM = 32;
constexpr int kF32BN = 64;
constexpr int kF32BK = 32;
constexpr int kF32S = 36;

struct F32Stage {
    float4 x[2];
    float4 w[4];
};

__device__ __forceinline__ void f32_stage_load(
    const float * __restrict__ w, const float * __restrict__ x,
    int rows, int cols, int m, int row0, int tok0, int k0,
    bool full_tok, bool full_row, int tid, F32Stage & s) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kF32Threads;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        const int gt = tok0 + t;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if ((full_tok || gt < m) && k0 + kl < cols) {
            if (k0 + kl + 4 <= cols) {
                __builtin_memcpy(&v, x + static_cast<size_t>(gt) * cols + k0 + kl, 16);
            } else {
                const int rem = cols - (k0 + kl);
                float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int j = 0; j < rem; ++j)
                    tmp[j] = x[static_cast<size_t>(gt) * cols + k0 + kl + j];
                v = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        s.x[u] = v;
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int p = tid + u * kF32Threads;
        const int r = p >> 3;
        const int kl = (p & 7) * 4;
        const int gr = row0 + r;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if ((full_row || gr < rows) && k0 + kl < cols) {
            if (k0 + kl + 4 <= cols) {
                __builtin_memcpy(&v, w + static_cast<size_t>(gr) * cols + k0 + kl, 16);
            } else {
                const int rem = cols - (k0 + kl);
                float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int j = 0; j < rem; ++j)
                    tmp[j] = w[static_cast<size_t>(gr) * cols + k0 + kl + j];
                v = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        s.w[u] = v;
    }
}
__device__ __forceinline__ void f32_stage_store(
    float * __restrict__ Xs, float * __restrict__ Ws, int tid,
    const F32Stage & s) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int p = tid + u * kF32Threads;
        const int t = p >> 3;
        const int kl = (p & 7) * 4;
        __builtin_memcpy(&Xs[t * kF32S + kl], &s.x[u], 16);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int p = tid + u * kF32Threads;
        const int r = p >> 3;
        const int kl = (p & 7) * 4;
        __builtin_memcpy(&Ws[r * kF32S + kl], &s.w[u], 16);
    }
}
__device__ __forceinline__ void f32_compute_tile(
    float acc[4][4], const float * __restrict__ Xs,
    const float * __restrict__ Ws, int c_tx, int c_ty) {
    #pragma unroll
    for (int k0 = 0; k0 < kF32BK; k0 += 4) {
        float a[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = c_ty + i * 8;
            __builtin_memcpy(&a[i][0], &Xs[tok * kF32S + k0], 16);
        }
        float b[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = c_tx * 4 + j;
            __builtin_memcpy(&b[j][0], &Ws[row * kF32S + k0], 16);
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i][kk], b[j][kk], acc[i][j]);
    }
}
__device__ __forceinline__ void f32_store_tile(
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
__global__ __launch_bounds__(kF32Threads, 2) void prefill_f32_gemm_kernel(
    const float * __restrict__ w, const float * __restrict__ x,
    float * __restrict__ y, float * __restrict__ ws,
    int rows, int cols, int m, int k_per_split, int n_split) {
    __shared__ __align__(16) float Xs[kF32BM * kF32S];
    __shared__ __align__(16) float Ws[kF32BN * kF32S];

    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int row0 = static_cast<int>(blockIdx.x) * kF32BN;
    const int tok0 = static_cast<int>(blockIdx.z) * kF32BM;
    const int k_start = split * k_per_split;
    const int k_end = min(cols, k_start + k_per_split);
    const bool full_row = (row0 + kF32BN <= rows);
    const bool full_tok = (tok0 + kF32BM <= m);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (k_start < k_end) {
        const int c_tx = tid & 15;
        const int c_ty = tid >> 4;
        F32Stage cur;
        f32_stage_load(w, x, rows, cols, m, row0, tok0, k_start, full_tok,
                       full_row, tid, cur);
        f32_stage_store(Xs, Ws, tid, cur);
        __syncthreads();
        for (int k0 = k_start; k0 < k_end; k0 += kF32BK) {
            const bool more = (k0 + kF32BK < k_end);
            F32Stage nxt;
            if (more)
                f32_stage_load(w, x, rows, cols, m, row0, tok0, k0 + kF32BK,
                               full_tok, full_row, tid, nxt);
            f32_compute_tile(acc, Xs, Ws, c_tx, c_ty);
            if (more) {
                __syncthreads();
                f32_stage_store(Xs, Ws, tid, nxt);
                __syncthreads();
            }
        }
    }
    if (n_split > 1) {
        f32_store_tile(acc, ws + static_cast<size_t>(split) * m * rows, rows, m,
                       row0, tok0, full_row, full_tok, tid & 15, tid >> 4);
    } else {
        f32_store_tile(acc, y, rows, m, row0, tok0, full_row, full_tok,
                       tid & 15, tid >> 4);
    }
}
__global__ void prefill_f32_reduce_ws_kernel(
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
struct F32Pick {
    int reff;
    int kps;
};

// Historical 32-row-block split rule (kF32BN was 32 in the previous kernel),
// evaluated independently of m so every 32-token tile uses the same split
// count as the canonical 32-token router sub-batch.
F32Pick pick_f32_split(int rows, int cols) {
    const int rb = (rows + 31) / 32;
    int n_split = 1;
    if (cols >= 128 && rb < 128) {
        int s = (128 + rb - 1) / rb;
        const int max_s = std::max(1, cols / 128);
        if (s > max_s) s = max_s;
        if (s > 1) {
            const int kps = ((cols + s - 1) / s + kF32BK - 1) / kF32BK * kF32BK;
            const int reff = (cols + kps - 1) / kps;
            if (reff > 1) n_split = reff;
        }
    }
    F32Pick p{1, cols};
    if (n_split > 1) {
        p.kps = ((cols + n_split - 1) / n_split + kF32BK - 1) / kF32BK * kF32BK;
        p.reff = (cols + p.kps - 1) / p.kps;
    }
    return p;
}
int launch_f32_tiled(hipStream_t stream, const float * w, const float * x,
                     float * y, float * ws, size_t ws_floats,
                     int rows, int cols, int m) {
    F32Pick sp = pick_f32_split(rows, cols);
    if (sp.reff > 1) {
        const size_t need = static_cast<size_t>(sp.reff) * m * rows;
        if (ws == nullptr || ws_floats < need) {
            sp.reff = 1;
            sp.kps = cols;
        }
    }
    const int rb = (rows + kF32BN - 1) / kF32BN;
    const int tb = (m + kF32BM - 1) / kF32BM;
    const dim3 grid(static_cast<unsigned>(rb),
                    static_cast<unsigned>(sp.reff),
                    static_cast<unsigned>(tb));
    prefill_f32_gemm_kernel<<<grid, kF32Threads, 0, stream>>>(
        w, x, y, ws, rows, cols, m, sp.kps, sp.reff);
    if (sp.reff > 1) {
        const size_t total = static_cast<size_t>(m) * rows;
        const unsigned rblocks = static_cast<unsigned>((total + 255) / 256);
        prefill_f32_reduce_ws_kernel<<<rblocks, 256, 0, stream>>>(ws, y, total, sp.reff);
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
    const float * wr = norm_w + static_cast<size_t>(c) * hidden;
    float * yr = xn + static_cast<size_t>(row) * hidden;
    const int tid = static_cast<int>(threadIdx.x);
    // Single-pass fast path: keep the row in registers so HBM is read once,
    // while preserving the original scalar accumulation order bit-for-bit.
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
    for (int i = tid; i < hidden; i += 64) {
        const float v = xr[i];
        sum += v * v;
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    const float inv = rsqrtf(sum / static_cast<float>(hidden) + eps);
    for (int i = tid; i < hidden; i += 64)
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
            s0 += x.x * w3::sigmoid_stable_f32(g.x);
            s1 += x.y * w3::sigmoid_stable_f32(g.y);
            s2 += x.z * w3::sigmoid_stable_f32(g.z);
            s3 += x.w * w3::sigmoid_stable_f32(g.w);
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
        sum += xn[k] * w3::sigmoid_stable_f32(gate[k]);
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
extern "C" size_t si_hip_gfx906_prefill_gemm_f32_ws_floats(
    int rows, int cols, int m) {
    if (rows <= 0 || cols <= 0 || m <= 0) return 0;
    F32Pick p = pick_f32_split(rows, cols);
    return p.reff > 1 ? static_cast<size_t>(p.reff) * m * rows : 0;
}
extern "C" int si_hip_gfx906_prefill_gemm_f32_ws_on_stream(
    void * stream_handle, const void * w_dev, const float * x_dev, float * y_dev,
    float * ws_dev, size_t ws_floats, int rows, int cols, int m) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream_handle || !w_dev || !x_dev || !y_dev) return -1001;
    if (rows <= 0 || cols <= 0 || m <= 0) return -1003;
    return launch_f32_tiled(reinterpret_cast<hipStream_t>(stream_handle),
                            static_cast<const float *>(w_dev), x_dev, y_dev,
                            ws_dev, ws_floats, rows, cols, m);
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
    size_t n = static_cast<size_t>(m) * hidden;
    if ((hidden & 3) == 0) n >>= 2;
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
    const unsigned blocks = static_cast<unsigned>(m * hc);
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
