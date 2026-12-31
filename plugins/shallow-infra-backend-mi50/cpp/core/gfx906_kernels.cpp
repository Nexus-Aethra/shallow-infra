// Shallow Infra gfx906-specific P1 kernel pack and microbenchmark.
//
// Built with hipcc --offload-arch=gfx906.  This file contains real device
// kernels (not dry-run plans):
//   - RMSNorm F32
//   - SwiGLU F32
//   - GGUF-native quantized GEMV: Q8_0 / Q4_K / Q5_K / Q6_K
//   - grouped expert GEMV (slot-map indirection) for Q8_0
//   - Qwen4 GDN single-token gated delta-rule step (state_dim=128)
//
// The exported C ABI functions take device pointers and launch on the default
// stream (0).  The JSON microbench entry point creates deterministic synthetic
// weights, verifies kernels against CPU references, measures timing, and
// returns a compact JSON report.  No layout conversion is performed: quantized
// weights use the exact GGML/GGUF block layout used by the Qwen4 GGUF.

#include <hip/hip_runtime.h>
#include "core/mi50_card_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 64;
constexpr int kWarpsPerBlock = kThreads / kWarp;
constexpr int kQwen4GdnStateDim = 128;
constexpr float kQwen4GdnScale = 0.08838834764831845f;  // 1/sqrt(128)

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct BlockQ5K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "unexpected Q8_0 block size");
static_assert(sizeof(BlockQ4K) == 144, "unexpected Q4_K block size");
static_assert(sizeof(BlockQ5K) == 176, "unexpected Q5_K block size");
static_assert(sizeof(BlockQ6K) == 210, "unexpected Q6_K block size");

// ---------------------------------------------------------------------------
// Small host/device helpers
// ---------------------------------------------------------------------------

__host__ __device__ inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    union {
        uint32_t u;
        float f;
    } bits{};
    if (exp == 0) {
        if (mant == 0) {
            bits.u = sign;
            return bits.f;
        }
        const float subnormal = static_cast<float>(mant) * 5.9604644775390625e-8f;
        return sign ? -subnormal : subnormal;
    }
    if (exp == 31) {
        bits.u = sign | 0x7F800000u | (mant << 13);
        return bits.f;
    }
    bits.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return bits.f;
}

inline uint16_t f32_to_fp16_host(float value) {
    union {
        float f;
        uint32_t u;
    } v{};
    v.f = value;
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int exp = static_cast<int>((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline std::string hip_error_string(hipError_t err) {
    const char* name = hipGetErrorName(err);
    const char* text = hipGetErrorString(err);
    std::string out = name ? name : "HIP_ERROR";
    if (text != nullptr && *text != '\0') {
        out += ": ";
        out += text;
    }
    return out;
}

bool check_gfx906(std::string& error) {
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        error = "hipGetDeviceCount failed: " + hip_error_string(err);
        return false;
    }
    if (count <= 0) {
        error = "no HIP device found";
        return false;
    }
    const int card_index = si_hip_gfx906_device_index();
    err = hipSetDevice(card_index);
    if (err != hipSuccess) {
        error = "hipSetDevice(" + std::to_string(card_index) + ") failed: " + hip_error_string(err);
        return false;
    }
    hipDeviceProp_t prop{};
    err = hipGetDeviceProperties(&prop, card_index);
    if (err != hipSuccess) {
        error = "hipGetDeviceProperties(" + std::to_string(card_index) + ") failed: " + hip_error_string(err);
        return false;
    }
    if (prop.warpSize != 64 || std::strstr(prop.gcnArchName, "gfx906") == nullptr) {
        error = std::string("target must be gfx906 with warpSize=64, got ") + prop.gcnArchName +
                " warpSize=" + std::to_string(prop.warpSize);
        return false;
    }
    return true;
}

int write_text(char* out, size_t cap, const std::string& text) {
    if (out == nullptr || cap == 0) {
        return -2;
    }
    if (text.size() + 1 > cap) {
        out[0] = '\0';
        return -2;
    }
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = '\0';
    return static_cast<int>(text.size());
}

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

__device__ inline float warp_allreduce_sum(float value) {
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        value += __shfl_xor(value, offset, 64);
    }
    return value;
}

__device__ inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

union U32x4Bytes {
    uint4 v;
    uint8_t b[16];
};

// Kind: 0=Q8_0, 1=Q4_K, 2=Q5_K, 3=Q6_K.
//
// Each lane consumes a contiguous 16/32-weight slice so byte/x loads are
// vectorized (uint4 for K-block qs and float4 for x).  For cols=2048:
//   - Q4_K/Q5_K: 8 lanes per 256-weight block x 8 blocks = one warp pass per row
//   - Q8_0: 2 lanes per 32-weight block, 32 blocks per pass, 2 passes per row
//   - Q6_K: 8 lanes per 256-weight block x 8 blocks = one warp pass per row
template <int Kind>
__device__ inline float dot_quant_row(const uint8_t* row, const float* x, int cols, int lane) {
    float acc = 0.0f;
    if constexpr (Kind == 0) {
        const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(row);
        const int nblocks = cols / 32;
        const int group = lane >> 1;   // 0..31 blocks per warp pass
        const int sub = lane & 1;      // 16 weights per lane per block
        for (int b = group; b < nblocks; b += 32) {
            const float d = fp16_to_f32(blocks[b].d);
            const int base = b * 32 + sub * 16;
            const uint8_t* qptr = reinterpret_cast<const uint8_t*>(blocks[b].qs) + sub * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xv = *reinterpret_cast<const float4*>(x + base + k * 4);
                const uint16_t lo = *reinterpret_cast<const uint16_t*>(qptr + k * 4);
                const uint16_t hi = *reinterpret_cast<const uint16_t*>(qptr + k * 4 + 2);
                const uint32_t packed = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                const float w0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
                const float w1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu));
                const float w2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu));
                const float w3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu));
                acc += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
            }
        }
    } else if constexpr (Kind == 1) {
        const BlockQ4K* blocks = reinterpret_cast<const BlockQ4K*>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;  // 0..7 blocks per warp pass
        const int within = lane & 7;
        const int chunk = within >> 1;      // 0..3, 64-weight chunk
        const int half = within & 1;        // 16 q bytes per lane
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        for (int b = block_group; b < nblocks; b += 8) {
            const BlockQ4K& blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const float dmin = fp16_to_f32(blk.dmin);
            get_scale_min_k4(chunk * 2 + 0, blk.scales, sc0, m0);
            get_scale_min_k4(chunk * 2 + 1, blk.scales, sc1, m1);
            const float d1 = d * static_cast<float>(sc0);
            const float min1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(sc1);
            const float min2 = dmin * static_cast<float>(m1);
            union U32x4Bytes qbytes;
            qbytes.v = *reinterpret_cast<const uint4*>(blk.qs + chunk * 32 + half * 16);
            const int base_low = b * 256 + chunk * 64 + half * 16;
            const int base_high = base_low + 32;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xl = *reinterpret_cast<const float4*>(x + base_low + k * 4);
                const float4 xh = *reinterpret_cast<const float4*>(x + base_high + k * 4);
                const uint8_t q0 = qbytes.b[k * 4 + 0];
                const uint8_t q1 = qbytes.b[k * 4 + 1];
                const uint8_t q2 = qbytes.b[k * 4 + 2];
                const uint8_t q3 = qbytes.b[k * 4 + 3];
                acc += (d1 * static_cast<float>(q0 & 0x0F) - min1) * xl.x;
                acc += (d1 * static_cast<float>(q1 & 0x0F) - min1) * xl.y;
                acc += (d1 * static_cast<float>(q2 & 0x0F) - min1) * xl.z;
                acc += (d1 * static_cast<float>(q3 & 0x0F) - min1) * xl.w;
                acc += (d2 * static_cast<float>(q0 >> 4) - min2) * xh.x;
                acc += (d2 * static_cast<float>(q1 >> 4) - min2) * xh.y;
                acc += (d2 * static_cast<float>(q2 >> 4) - min2) * xh.z;
                acc += (d2 * static_cast<float>(q3 >> 4) - min2) * xh.w;
            }
        }
    } else if constexpr (Kind == 2) {
        const BlockQ5K* blocks = reinterpret_cast<const BlockQ5K*>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;
        const int within = lane & 7;
        const int chunk = within >> 1;
        const int half = within & 1;
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * chunk));
        const uint8_t u2 = static_cast<uint8_t>(1u << (2 * chunk + 1));
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        for (int b = block_group; b < nblocks; b += 8) {
            const BlockQ5K& blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const float dmin = fp16_to_f32(blk.dmin);
            get_scale_min_k4(chunk * 2 + 0, blk.scales, sc0, m0);
            get_scale_min_k4(chunk * 2 + 1, blk.scales, sc1, m1);
            const float d1 = d * static_cast<float>(sc0);
            const float min1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(sc1);
            const float min2 = dmin * static_cast<float>(m1);
            union U32x4Bytes qbytes, hbytes;
            qbytes.v = *reinterpret_cast<const uint4*>(blk.qs + chunk * 32 + half * 16);
            hbytes.v = *reinterpret_cast<const uint4*>(blk.qh + half * 16);
            const int base_low = b * 256 + chunk * 64 + half * 16;
            const int base_high = base_low + 32;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 xl = *reinterpret_cast<const float4*>(x + base_low + k * 4);
                const float4 xh = *reinterpret_cast<const float4*>(x + base_high + k * 4);
                const uint8_t q0 = qbytes.b[k * 4 + 0];
                const uint8_t q1 = qbytes.b[k * 4 + 1];
                const uint8_t q2 = qbytes.b[k * 4 + 2];
                const uint8_t q3 = qbytes.b[k * 4 + 3];
                const uint8_t h0 = hbytes.b[k * 4 + 0];
                const uint8_t h1 = hbytes.b[k * 4 + 1];
                const uint8_t h2 = hbytes.b[k * 4 + 2];
                const uint8_t h3 = hbytes.b[k * 4 + 3];
                acc += (d1 * static_cast<float>((q0 & 0x0F) + ((h0 & u1) ? 16 : 0)) - min1) * xl.x;
                acc += (d1 * static_cast<float>((q1 & 0x0F) + ((h1 & u1) ? 16 : 0)) - min1) * xl.y;
                acc += (d1 * static_cast<float>((q2 & 0x0F) + ((h2 & u1) ? 16 : 0)) - min1) * xl.z;
                acc += (d1 * static_cast<float>((q3 & 0x0F) + ((h3 & u1) ? 16 : 0)) - min1) * xl.w;
                acc += (d2 * static_cast<float>((q0 >> 4) + ((h0 & u2) ? 16 : 0)) - min2) * xh.x;
                acc += (d2 * static_cast<float>((q1 >> 4) + ((h1 & u2) ? 16 : 0)) - min2) * xh.y;
                acc += (d2 * static_cast<float>((q2 >> 4) + ((h2 & u2) ? 16 : 0)) - min2) * xh.z;
                acc += (d2 * static_cast<float>((q3 >> 4) + ((h3 & u2) ? 16 : 0)) - min2) * xh.w;
            }
        }
    } else {
        const BlockQ6K* blocks = reinterpret_cast<const BlockQ6K*>(row);
        const int nblocks = cols / 256;
        const int block_group = lane >> 3;
        const int within = lane & 7;
        const int half = within >> 2;    // 0/1, 128-weight half
        const int quarter = within & 3;  // 0..3, 32-weight quarter
        const int shift = quarter * 2;   // qh bits: 0/2/4/6
        for (int b = block_group; b < nblocks; b += 8) {
            const BlockQ6K& blk = blocks[b];
            const float d = fp16_to_f32(blk.d);
            const uint8_t* qlptr = blk.ql + half * 64 + ((quarter & 1) ? 32 : 0);
            const uint8_t* qhptr = blk.qh + half * 32;
            const int8_t s0 = blk.scales[half * 8 + quarter * 2 + 0];
            const int8_t s1 = blk.scales[half * 8 + quarter * 2 + 1];
            const int base = b * 256 + half * 128 + quarter * 32;
            // ql/qh addresses are 2-byte aligned (block stride is 210 bytes).
            uint16_t ql_words[16], qh_words[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                ql_words[i] = *reinterpret_cast<const uint16_t*>(qlptr + i * 2);
                qh_words[i] = *reinterpret_cast<const uint16_t*>(qhptr + i * 2);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 xv = *reinterpret_cast<const float4*>(x + base + k * 4);
                const uint16_t ql0w = ql_words[k * 2 + 0];
                const uint16_t ql1w = ql_words[k * 2 + 1];
                const uint16_t qh0w = qh_words[k * 2 + 0];
                const uint16_t qh1w = qh_words[k * 2 + 1];
                const int l0 = k * 4 + 0;
                const int l1 = k * 4 + 1;
                const int l2 = k * 4 + 2;
                const int l3 = k * 4 + 3;
                const uint8_t ql0 = static_cast<uint8_t>(ql0w & 0xFFu);
                const uint8_t ql1 = static_cast<uint8_t>(ql0w >> 8);
                const uint8_t ql2 = static_cast<uint8_t>(ql1w & 0xFFu);
                const uint8_t ql3 = static_cast<uint8_t>(ql1w >> 8);
                const uint8_t qh0 = static_cast<uint8_t>(qh0w & 0xFFu);
                const uint8_t qh1 = static_cast<uint8_t>(qh0w >> 8);
                const uint8_t qh2 = static_cast<uint8_t>(qh1w & 0xFFu);
                const uint8_t qh3 = static_cast<uint8_t>(qh1w >> 8);
                const bool use_high_nibble = (quarter >= 2);
                const int n0 = (use_high_nibble ? (ql0 >> 4) : (ql0 & 0x0F)) | (((qh0 >> shift) & 3) << 4);
                const int n1 = (use_high_nibble ? (ql1 >> 4) : (ql1 & 0x0F)) | (((qh1 >> shift) & 3) << 4);
                const int n2 = (use_high_nibble ? (ql2 >> 4) : (ql2 & 0x0F)) | (((qh2 >> shift) & 3) << 4);
                const int n3 = (use_high_nibble ? (ql3 >> 4) : (ql3 & 0x0F)) | (((qh3 >> shift) & 3) << 4);
                const float sc0 = static_cast<float>(l0 < 16 ? s0 : s1);
                const float sc1 = static_cast<float>(l1 < 16 ? s0 : s1);
                const float sc2 = static_cast<float>(l2 < 16 ? s0 : s1);
                const float sc3 = static_cast<float>(l3 < 16 ? s0 : s1);
                acc += d * sc0 * static_cast<float>(n0 - 32) * xv.x;
                acc += d * sc1 * static_cast<float>(n1 - 32) * xv.y;
                acc += d * sc2 * static_cast<float>(n2 - 32) * xv.z;
                acc += d * sc3 * static_cast<float>(n3 - 32) * xv.w;
            }
        }
    }
    return acc;
}

template <int Kind>
__global__ void __launch_bounds__(kThreads) gemv_quant_kernel(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    size_t row_bytes) {
    const int warp = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) {
        return;
    }
    const uint8_t* wrow = weights + static_cast<size_t>(row) * row_bytes;
    float sum = dot_quant_row<Kind>(wrow, x, cols, lane);
    sum = warp_allreduce_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

__global__ void __launch_bounds__(kThreads) grouped_gemv_q8_0_kernel(
    const uint8_t* __restrict__ weight_slots,
    const int32_t* __restrict__ slot_map,
    const int32_t* __restrict__ assignments,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    size_t row_bytes,
    size_t slot_stride_bytes) {
    const int global_warp = static_cast<int>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const int total_tasks = n_tokens * top_k * rows;
    if (global_warp >= total_tasks) {
        return;
    }
    const int row = global_warp % rows;
    const int assign = global_warp / rows;
    const int token = assign / top_k;
    const int expert = assignments[assign];
    const int slot = slot_map[expert];
    float sum = 0.0f;
    if (slot >= 0) {
        const uint8_t* wrow = weight_slots + static_cast<size_t>(slot) * slot_stride_bytes +
                              static_cast<size_t>(row) * row_bytes;
        sum = dot_quant_row<0>(wrow, x + static_cast<size_t>(token) * cols, cols, lane);
        sum = warp_allreduce_sum(sum);
    }
    if (lane == 0) {
        y[static_cast<size_t>(assign) * rows + row] = sum;
    }
}

__global__ void __launch_bounds__(kThreads) rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ y,
    int n,
    float eps) {
    __shared__ float partial[kWarpsPerBlock];
    __shared__ float inv_rms;
    const int row = static_cast<int>(blockIdx.x);
    const float* xr = x + static_cast<size_t>(row) * n;
    float* yr = y + static_cast<size_t>(row) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    sum = warp_allreduce_sum(sum);
    const int lane = threadIdx.x & 63;
    const int warp = threadIdx.x >> 6;
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            total += partial[i];
        }
        inv_rms = rsqrtf(total / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float scale = inv_rms;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * scale * weight[i];
    }
}

__global__ void __launch_bounds__(kThreads) swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void __launch_bounds__(kThreads) gdn_step_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    int n_v_heads,
    int n_k_heads) {
    constexpr int S = kQwen4GdnStateDim;
    constexpr int kRowsPerBlock = kWarpsPerBlock;
    const int rows_blocks = S / kRowsPerBlock;  // 32
    const int h = static_cast<int>(blockIdx.x) / rows_blocks;
    const int row = (static_cast<int>(blockIdx.x) % rows_blocks) * kRowsPerBlock + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (h >= n_v_heads || row >= S) {
        return;
    }
    const int kh = h % n_k_heads;
    const float* qh = q + static_cast<size_t>(kh) * S;
    const float* khp = k + static_cast<size_t>(kh) * S;
    const float decay = expf(g[h]);
    const float beta_h = beta[h];
    float* srow = state + (static_cast<size_t>(h) * S + row) * S;
    float m0 = srow[lane] * decay;
    float m1 = srow[lane + 64] * decay;
    float dot = m0 * khp[lane] + m1 * khp[lane + 64];
    dot = warp_allreduce_sum(dot);
    const float delta = (v[static_cast<size_t>(h) * S + row] - dot) * beta_h;
    m0 += delta * khp[lane];
    m1 += delta * khp[lane + 64];
    srow[lane] = m0;
    srow[lane + 64] = m1;
    float o = m0 * qh[lane] + m1 * qh[lane + 64];
    o = warp_allreduce_sum(o);
    if (lane == 0) {
        out[static_cast<size_t>(h) * S + row] = o * kQwen4GdnScale;
    }
}

// ---------------------------------------------------------------------------
// C ABI kernel launch wrappers (device pointers, default stream 0)
// ---------------------------------------------------------------------------

inline size_t row_bytes_for_kind(int kind, int cols) {
    switch (kind) {
        case 0:
            return static_cast<size_t>(cols / 32) * sizeof(BlockQ8_0);
        case 1:
            return static_cast<size_t>(cols / 256) * sizeof(BlockQ4K);
        case 2:
            return static_cast<size_t>(cols / 256) * sizeof(BlockQ5K);
        case 3:
            return static_cast<size_t>(cols / 256) * sizeof(BlockQ6K);
        default:
            return 0;
    }
}

int launch_gemv(int kind, const void* w, const float* x, float* y, int rows, int cols) {
    if (w == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0) {
        return -1001;
    }
    const int align = (kind == 0) ? 32 : 256;
    if (cols % align != 0) {
        return -1002;
    }
    const size_t row_bytes = row_bytes_for_kind(kind, cols);
    const int blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    switch (kind) {
        case 0:
            gemv_quant_kernel<0><<<blocks, kThreads>>>(
                static_cast<const uint8_t*>(w), x, y, rows, cols, row_bytes);
            break;
        case 1:
            gemv_quant_kernel<1><<<blocks, kThreads>>>(
                static_cast<const uint8_t*>(w), x, y, rows, cols, row_bytes);
            break;
        case 2:
            gemv_quant_kernel<2><<<blocks, kThreads>>>(
                static_cast<const uint8_t*>(w), x, y, rows, cols, row_bytes);
            break;
        case 3:
            gemv_quant_kernel<3><<<blocks, kThreads>>>(
                static_cast<const uint8_t*>(w), x, y, rows, cols, row_bytes);
            break;
        default:
            return -1003;
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

}  // namespace

extern "C" int si_hip_gfx906_rmsnorm_f32(
    const float* x, const float* weight, float* y, int rows, int n, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (x == nullptr || weight == nullptr || y == nullptr || rows <= 0 || n <= 0) {
        return -1001;
    }
    rmsnorm_f32_kernel<<<rows, kThreads>>>(x, weight, y, n, eps);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_swiglu_f32(
    const float* gate, const float* up, float* out, int n) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (gate == nullptr || up == nullptr || out == nullptr || n <= 0) {
        return -1001;
    }
    const int blocks = (n + kThreads - 1) / kThreads;
    swiglu_f32_kernel<<<blocks, kThreads>>>(gate, up, out, n);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_gemv_q8_0_f32(
    const void* w, const float* x, float* y, int rows, int cols) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    return launch_gemv(0, w, x, y, rows, cols);
}

extern "C" int si_hip_gfx906_gemv_q4_K_f32(
    const void* w, const float* x, float* y, int rows, int cols) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    return launch_gemv(1, w, x, y, rows, cols);
}

extern "C" int si_hip_gfx906_gemv_q5_K_f32(
    const void* w, const float* x, float* y, int rows, int cols) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    return launch_gemv(2, w, x, y, rows, cols);
}

extern "C" int si_hip_gfx906_gemv_q6_K_f32(
    const void* w, const float* x, float* y, int rows, int cols) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    return launch_gemv(3, w, x, y, rows, cols);
}

extern "C" int si_hip_gfx906_gemv_grouped_q8_0_f32(
    const void* weight_slots,
    const int32_t* slot_map,
    const int32_t* assignments,
    const float* x,
    float* y,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int n_experts,
    size_t slot_stride_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (weight_slots == nullptr || slot_map == nullptr || assignments == nullptr || x == nullptr || y == nullptr ||
        n_tokens <= 0 || top_k <= 0 || rows <= 0 || cols <= 0 || cols % 32 != 0 || n_experts <= 0) {
        return -1001;
    }
    const size_t row_bytes = row_bytes_for_kind(0, cols);
    const int total_tasks = n_tokens * top_k * rows;
    const int blocks = (total_tasks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    grouped_gemv_q8_0_kernel<<<blocks, kThreads>>>(
        static_cast<const uint8_t*>(weight_slots), slot_map, assignments, x, y, n_tokens, top_k, rows, cols, row_bytes,
        slot_stride_bytes);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

// Stream-aware launch used by the native executor.  Kept as a raw void*
// stream handle in the C ABI so Rust callers do not depend on HIP headers.
extern "C" int si_hip_gfx906_grouped_q8_0_on_stream(
    void* stream_handle,
    const void* weight_slots,
    const int32_t* slot_map,
    const int32_t* assignments,
    const float* x,
    float* y,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int n_experts,
    size_t slot_stride_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream_handle == nullptr || weight_slots == nullptr || slot_map == nullptr || assignments == nullptr ||
        x == nullptr || y == nullptr || n_tokens <= 0 || top_k <= 0 || rows <= 0 || cols <= 0 || cols % 32 != 0 ||
        n_experts <= 0) {
        return -1001;
    }
    const size_t row_bytes = row_bytes_for_kind(0, cols);
    const int total_tasks = n_tokens * top_k * rows;
    const int blocks = (total_tasks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    grouped_gemv_q8_0_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(weight_slots), slot_map, assignments, x, y, n_tokens, top_k, rows, cols, row_bytes,
        slot_stride_bytes);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_gdn_step_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* state,
    float* out,
    int n_v_heads,
    int n_k_heads) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr || state == nullptr ||
        out == nullptr || n_v_heads <= 0 || n_k_heads <= 0) {
        return -1001;
    }
    const int blocks = n_v_heads * (kQwen4GdnStateDim / kWarpsPerBlock);
    gdn_step_f32_kernel<<<blocks, kThreads>>>(q, k, v, g, beta, state, out, n_v_heads, n_k_heads);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

// ---------------------------------------------------------------------------
// Microbenchmark + CPU reference verification
// ---------------------------------------------------------------------------

namespace {

struct DevBuffer {
    void* ptr = nullptr;
    ~DevBuffer() {
        if (ptr != nullptr) {
            hipFree(ptr);
        }
    }
    bool alloc(size_t bytes) {
        if (ptr != nullptr) {
            hipFree(ptr);
            ptr = nullptr;
        }
        const hipError_t err = hipMalloc(&ptr, bytes);
        return err == hipSuccess;
    }
};

struct HipEvents {
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    bool create() {
        return hipEventCreate(&start) == hipSuccess && hipEventCreate(&stop) == hipSuccess;
    }
    ~HipEvents() {
        if (start != nullptr) hipEventDestroy(start);
        if (stop != nullptr) hipEventDestroy(stop);
    }
};

struct Rng {
    uint32_t state = 0x13579BDFu;
    uint32_t next() {
        state = state * 1664525u + 1013904223u;
        return state;
    }
    float uniform_signed() {
        return static_cast<float>(next() >> 8) * (2.0f / 16777216.0f) - 1.0f;
    }
    int8_t random_i8() {
        return static_cast<int8_t>(next() >> 24);
    }
    uint8_t random_u8() {
        return static_cast<uint8_t>(next() >> 24);
    }
};

void write_u16(std::vector<uint8_t>& buffer, size_t offset, uint16_t value) {
    std::memcpy(buffer.data() + offset, &value, sizeof(value));
}

void write_i8(std::vector<uint8_t>& buffer, size_t offset, int8_t value) {
    std::memcpy(buffer.data() + offset, &value, sizeof(value));
}

void fill_quant_weights(int kind, int rows, int cols, std::vector<uint8_t>& buffer, Rng& rng) {
    const size_t row_bytes = row_bytes_for_kind(kind, cols);
    buffer.assign(static_cast<size_t>(rows) * row_bytes, 0);
    if (kind == 0) {
        const int total_blocks = static_cast<int>(buffer.size() / sizeof(BlockQ8_0));
        for (int b = 0; b < total_blocks; ++b) {
            BlockQ8_0* blk = reinterpret_cast<BlockQ8_0*>(buffer.data()) + b;
            blk->d = f32_to_fp16_host(0.01f);
            for (int j = 0; j < 32; ++j) {
                blk->qs[j] = rng.random_i8();
            }
        }
        return;
    }
    if (kind == 1) {
        const int total_blocks = static_cast<int>(buffer.size() / sizeof(BlockQ4K));
        for (int b = 0; b < total_blocks; ++b) {
            BlockQ4K* blk = reinterpret_cast<BlockQ4K*>(buffer.data()) + b;
            blk->d = f32_to_fp16_host(0.02f);
            blk->dmin = f32_to_fp16_host(0.005f);
            for (int j = 0; j < 12; ++j) blk->scales[j] = rng.random_u8();
            for (int j = 0; j < 128; ++j) blk->qs[j] = rng.random_u8();
        }
        return;
    }
    if (kind == 2) {
        const int total_blocks = static_cast<int>(buffer.size() / sizeof(BlockQ5K));
        for (int b = 0; b < total_blocks; ++b) {
            BlockQ5K* blk = reinterpret_cast<BlockQ5K*>(buffer.data()) + b;
            blk->d = f32_to_fp16_host(0.02f);
            blk->dmin = f32_to_fp16_host(0.005f);
            for (int j = 0; j < 12; ++j) blk->scales[j] = rng.random_u8();
            for (int j = 0; j < 32; ++j) blk->qh[j] = rng.random_u8();
            for (int j = 0; j < 128; ++j) blk->qs[j] = rng.random_u8();
        }
        return;
    }
    const int total_blocks = static_cast<int>(buffer.size() / sizeof(BlockQ6K));
    for (int b = 0; b < total_blocks; ++b) {
        BlockQ6K* blk = reinterpret_cast<BlockQ6K*>(buffer.data()) + b;
        for (int j = 0; j < 128; ++j) blk->ql[j] = rng.random_u8();
        for (int j = 0; j < 64; ++j) blk->qh[j] = rng.random_u8();
        for (int j = 0; j < 16; ++j) blk->scales[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 33u) - 16);
        blk->d = f32_to_fp16_host(0.005f);
    }
}

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63u);
        *m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

double ref_dot_quant(int kind, const uint8_t* row, const float* x, int cols) {
    double acc = 0.0;
    if (kind == 0) {
        const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(row);
        const int nblocks = cols / 32;
        for (int b = 0; b < nblocks; ++b) {
            const double d = fp16_to_f32(blocks[b].d);
            for (int j = 0; j < 32; ++j) {
                acc += d * static_cast<double>(blocks[b].qs[j]) * static_cast<double>(x[b * 32 + j]);
            }
        }
        return acc;
    }
    const int nblocks = cols / 256;
    if (kind == 1) {
        const BlockQ4K* blocks = reinterpret_cast<const BlockQ4K*>(row);
        for (int b = 0; b < nblocks; ++b) {
            const BlockQ4K& blk = blocks[b];
            const double d = fp16_to_f32(blk.d);
            const double dmin = fp16_to_f32(blk.dmin);
            for (int j = 0, is = 0; j < 256; j += 64, is += 2) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_host(is, blk.scales, &sc0, &m0);
                get_scale_min_k4_host(is + 1, blk.scales, &sc1, &m1);
                const double d1 = d * sc0;
                const double n1 = dmin * m0;
                const double d2 = d * sc1;
                const double n2 = dmin * m1;
                const uint8_t* q = blk.qs + (j / 64) * 32;
                for (int l = 0; l < 32; ++l) {
                    acc += (d1 * (q[l] & 0x0F) - n1) * x[b * 256 + j + l];
                    acc += (d2 * (q[l] >> 4) - n2) * x[b * 256 + j + 32 + l];
                }
            }
        }
        return acc;
    }
    if (kind == 2) {
        const BlockQ5K* blocks = reinterpret_cast<const BlockQ5K*>(row);
        for (int b = 0; b < nblocks; ++b) {
            const BlockQ5K& blk = blocks[b];
            const double d = fp16_to_f32(blk.d);
            const double dmin = fp16_to_f32(blk.dmin);
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64, ++is, ++is) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_host(is, blk.scales, &sc0, &m0);
                get_scale_min_k4_host(is + 1, blk.scales, &sc1, &m1);
                const double d1 = d * sc0;
                const double n1 = dmin * m0;
                const double d2 = d * sc1;
                const double n2 = dmin * m1;
                const uint8_t* q = blk.qs + (j / 64) * 32;
                for (int l = 0; l < 32; ++l) {
                    const int q0 = (q[l] & 0x0F) + ((blk.qh[l] & u1) ? 16 : 0);
                    const int q1 = (q[l] >> 4) + ((blk.qh[l] & u2) ? 16 : 0);
                    acc += (d1 * q0 - n1) * x[b * 256 + j + l];
                    acc += (d2 * q1 - n2) * x[b * 256 + j + 32 + l];
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        return acc;
    }
    const BlockQ6K* blocks = reinterpret_cast<const BlockQ6K*>(row);
    for (int b = 0; b < nblocks; ++b) {
        const BlockQ6K& blk = blocks[b];
        const double d = fp16_to_f32(blk.d);
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* ql = blk.ql + (n / 128) * 64;
            const uint8_t* qh = blk.qh + (n / 128) * 32;
            const int8_t* sc = blk.scales + (n / 128) * 8;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                acc += d * sc[is + 0] * q1 * x[b * 256 + n + l];
                acc += d * sc[is + 2] * q2 * x[b * 256 + n + 32 + l];
                acc += d * sc[is + 4] * q3 * x[b * 256 + n + 64 + l];
                acc += d * sc[is + 6] * q4 * x[b * 256 + n + 96 + l];
            }
        }
    }
    return acc;
}

void ref_gdn_step(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& g,
    const std::vector<float>& beta,
    std::vector<float>& state,
    std::vector<float>& out,
    int n_v_heads,
    int n_k_heads) {
    constexpr int S = kQwen4GdnStateDim;
    for (int h = 0; h < n_v_heads; ++h) {
        const int kh = h % n_k_heads;
        const float decay = std::exp(g[h]);
        const float beta_h = beta[h];
        for (int j = 0; j < S; ++j) {
            float* row = state.data() + (static_cast<size_t>(h) * S + j) * S;
            double dot = 0.0;
            for (int i = 0; i < S; ++i) {
                row[i] *= decay;
                dot += static_cast<double>(row[i]) * k[kh * S + i];
            }
            const float delta = (v[h * S + j] - static_cast<float>(dot)) * beta_h;
            double o = 0.0;
            for (int i = 0; i < S; ++i) {
                row[i] += delta * k[kh * S + i];
                o += static_cast<double>(row[i]) * q[kh * S + i];
            }
            out[h * S + j] = static_cast<float>(o) * kQwen4GdnScale;
        }
    }
}

std::string kind_name(int kind) {
    switch (kind) {
        case 0: return "q8_0";
        case 1: return "q4_K";
        case 2: return "q5_K";
        default: return "q6_K";
    }
}

}  // namespace

extern "C" int si_hip_gfx906_microbench_json(const char* payload, char* out, size_t cap) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    (void)payload;
    std::string error;
    if (!check_gfx906(error)) {
        std::ostringstream oss;
        oss << "{\"ok\":false,\"backend\":\"hip-gfx906\",\"compiled_for\":\"gfx906\",\"error\":\"" << error << "\"}";
        return write_text(out, cap, oss.str());
    }

    hipDeviceProp_t prop{};
    hipGetDeviceProperties(&prop, si_hip_gfx906_device_index());
    const int iters = 50;
    const int gemv_rows = 2048;
    const int gemv_cols = 2048;
    const int norm_rows = 4;
    const int norm_n = 2048;
    const int swiglu_n = 4096;
    const int gdn_v_heads = 32;
    const int gdn_k_heads = 16;
    const int gdn_elems = gdn_v_heads * kQwen4GdnStateDim * kQwen4GdnStateDim;
    const int group_tokens = 4;
    const int group_topk = 8;
    const int group_rows = 512;
    const int group_cols = 2048;
    const int group_slots = 16;
    const int group_experts = 256;

    bool all_passed = true;
    std::ostringstream results;

    Rng rng;
    auto fail_json = [&](const std::string& stage, const std::string& message) {
        std::ostringstream oss;
        oss << "{\"ok\":false,\"backend\":\"hip-gfx906\",\"compiled_for\":\"gfx906\",\"stage\":\"" << stage
            << "\",\"error\":\"" << message << "\"}";
        return write_text(out, cap, oss.str());
    };

    // ---- RMSNorm ----
    {
        std::vector<float> hx(norm_rows * norm_n), hw(norm_n), hy(norm_rows * norm_n, 0.0f), ref(norm_rows * norm_n);
        for (auto& v : hx) v = rng.uniform_signed();
        for (auto& v : hw) v = 0.5f + 0.5f * rng.uniform_signed();
        for (int r = 0; r < norm_rows; ++r) {
            double sumsq = 0.0;
            for (int i = 0; i < norm_n; ++i) sumsq += static_cast<double>(hx[r * norm_n + i]) * hx[r * norm_n + i];
            const float inv = 1.0f / std::sqrt(static_cast<float>(sumsq / norm_n) + 1.0e-6f);
            for (int i = 0; i < norm_n; ++i) ref[r * norm_n + i] = hx[r * norm_n + i] * inv * hw[i];
        }
        DevBuffer dx, dw, dy;
        if (!dx.alloc(hx.size() * 4) || !dw.alloc(hw.size() * 4) || !dy.alloc(hy.size() * 4)) {
            return fail_json("rmsnorm.alloc", "hipMalloc failed");
        }
        if (hipMemcpy(dx.ptr, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dw.ptr, hw.data(), hw.size() * 4, hipMemcpyHostToDevice) != hipSuccess) {
            return fail_json("rmsnorm.h2d", "hipMemcpy H2D failed");
        }
        const int rc = si_hip_gfx906_rmsnorm_f32(
            static_cast<const float*>(dx.ptr), static_cast<const float*>(dw.ptr), static_cast<float*>(dy.ptr), norm_rows,
            norm_n, 1.0e-6f);
        if (rc != 0 || hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(hy.data(), dy.ptr, hy.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            return fail_json("rmsnorm.exec", "kernel or copy failed rc=" + std::to_string(rc));
        }
        float max_abs = 0.0f, max_rel = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            const float diff = std::fabs(hy[i] - ref[i]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0e-6f, std::fabs(ref[i])));
        }
        HipEvents ev;
        if (!ev.create()) return fail_json("rmsnorm.events", "hipEventCreate failed");
        hipEventRecord(ev.start, 0);
        for (int i = 0; i < 200; ++i) {
            si_hip_gfx906_rmsnorm_f32(
                static_cast<const float*>(dx.ptr), static_cast<const float*>(dw.ptr), static_cast<float*>(dy.ptr),
                norm_rows, norm_n, 1.0e-6f);
        }
        hipEventRecord(ev.stop, 0);
        hipEventSynchronize(ev.stop);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev.start, ev.stop);
        const double us = static_cast<double>(ms) * 1000.0 / 200.0;
        const bool passed = max_abs <= 1.0e-4f && max_rel <= 2.0e-4f;
        all_passed = all_passed && passed;
        results << "\"rmsnorm_f32\":{\"ok\":" << (passed ? "true" : "false") << ",\"rows\":" << norm_rows
                << ",\"cols\":" << norm_n << ",\"us_per_iter\":" << us << ",\"max_abs_error\":" << max_abs
                << ",\"max_rel_error\":" << max_rel << "},";
    }

    // ---- SwiGLU ----
    {
        std::vector<float> hg(swiglu_n), hu(swiglu_n), hy(swiglu_n), ref(swiglu_n);
        for (int i = 0; i < swiglu_n; ++i) {
            hg[i] = 3.0f * rng.uniform_signed();
            hu[i] = rng.uniform_signed();
            const float g = hg[i];
            ref[i] = (g / (1.0f + std::exp(-g))) * hu[i];
        }
        DevBuffer dg, du, dy;
        if (!dg.alloc(swiglu_n * 4) || !du.alloc(swiglu_n * 4) || !dy.alloc(swiglu_n * 4)) {
            return fail_json("swiglu.alloc", "hipMalloc failed");
        }
        if (hipMemcpy(dg.ptr, hg.data(), swiglu_n * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(du.ptr, hu.data(), swiglu_n * 4, hipMemcpyHostToDevice) != hipSuccess) {
            return fail_json("swiglu.h2d", "hipMemcpy H2D failed");
        }
        const int rc = si_hip_gfx906_swiglu_f32(
            static_cast<const float*>(dg.ptr), static_cast<const float*>(du.ptr), static_cast<float*>(dy.ptr), swiglu_n);
        if (rc != 0 || hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(hy.data(), dy.ptr, swiglu_n * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            return fail_json("swiglu.exec", "kernel or copy failed");
        }
        float max_abs = 0.0f;
        for (int i = 0; i < swiglu_n; ++i) max_abs = std::max(max_abs, std::fabs(hy[i] - ref[i]));
        HipEvents ev;
        ev.create();
        hipEventRecord(ev.start, 0);
        for (int i = 0; i < 500; ++i) {
            si_hip_gfx906_swiglu_f32(
                static_cast<const float*>(dg.ptr), static_cast<const float*>(du.ptr), static_cast<float*>(dy.ptr),
                swiglu_n);
        }
        hipEventRecord(ev.stop, 0);
        hipEventSynchronize(ev.stop);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev.start, ev.stop);
        const bool passed = max_abs <= 2.0e-5f;
        all_passed = all_passed && passed;
        results << "\"swiglu_f32\":{\"ok\":" << (passed ? "true" : "false") << ",\"n\":" << swiglu_n
                << ",\"us_per_iter\":" << (static_cast<double>(ms) * 1000.0 / 500.0)
                << ",\"max_abs_error\":" << max_abs << "},";
    }

    // ---- GEMV Q8_0 / Q4_K / Q5_K / Q6_K ----
    for (int kind = 0; kind < 4; ++kind) {
        std::vector<uint8_t> hw;
        fill_quant_weights(kind, gemv_rows, gemv_cols, hw, rng);
        std::vector<float> hx(gemv_cols), hy(gemv_rows, 0.0f), ref(gemv_rows);
        for (auto& v : hx) v = rng.uniform_signed();
        const size_t row_bytes = row_bytes_for_kind(kind, gemv_cols);
        for (int r = 0; r < gemv_rows; ++r) {
            ref[r] = static_cast<float>(ref_dot_quant(kind, hw.data() + static_cast<size_t>(r) * row_bytes, hx.data(), gemv_cols));
        }
        DevBuffer dw, dx, dy;
        if (!dw.alloc(hw.size()) || !dx.alloc(hx.size() * 4) || !dy.alloc(hy.size() * 4)) {
            return fail_json("gemv." + kind_name(kind) + ".alloc", "hipMalloc failed");
        }
        if (hipMemcpy(dw.ptr, hw.data(), hw.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dx.ptr, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) != hipSuccess) {
            return fail_json("gemv." + kind_name(kind) + ".h2d", "hipMemcpy H2D failed");
        }
        auto launch = [&]() {
            switch (kind) {
                case 0:
                    return si_hip_gfx906_gemv_q8_0_f32(dw.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr), gemv_rows, gemv_cols);
                case 1:
                    return si_hip_gfx906_gemv_q4_K_f32(dw.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr), gemv_rows, gemv_cols);
                case 2:
                    return si_hip_gfx906_gemv_q5_K_f32(dw.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr), gemv_rows, gemv_cols);
                default:
                    return si_hip_gfx906_gemv_q6_K_f32(dw.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr), gemv_rows, gemv_cols);
            }
        };
        const int rc = launch();
        if (rc != 0 || hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(hy.data(), dy.ptr, hy.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            return fail_json("gemv." + kind_name(kind) + ".exec", "kernel or copy failed rc=" + std::to_string(rc));
        }
        float max_abs = 0.0f, max_rel = 0.0f;
        for (int r = 0; r < gemv_rows; ++r) {
            const float diff = std::fabs(hy[r] - ref[r]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0e-6f, std::fabs(ref[r])));
        }
        HipEvents ev;
        ev.create();
        hipEventRecord(ev.start, 0);
        for (int i = 0; i < iters; ++i) launch();
        hipEventRecord(ev.stop, 0);
        hipEventSynchronize(ev.stop);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev.start, ev.stop);
        const double ms_per_iter = static_cast<double>(ms) / iters;
        const double bytes = static_cast<double>(hw.size() + hx.size() * 4 + hy.size() * 4);
        const double gbps = bytes / (ms_per_iter * 1.0e6);
        const bool passed = max_abs <= 2.0e-3f;
        all_passed = all_passed && passed;
        results << "\"gemv_" << kind_name(kind) << "_f32\":{\"ok\":" << (passed ? "true" : "false")
                << ",\"rows\":" << gemv_rows << ",\"cols\":" << gemv_cols << ",\"iters\":" << iters
                << ",\"ms_per_iter\":" << ms_per_iter << ",\"effective_gbps\":" << gbps
                << ",\"bytes_basis\":\"weights+x+y\",\"max_abs_error\":" << max_abs
                << ",\"max_rel_error\":" << max_rel << "},";
    }

    // ---- Grouped expert GEMV Q8_0 with slot map ----
    {
        const int n_assign = group_tokens * group_topk;
        const size_t row_bytes = row_bytes_for_kind(0, group_cols);
        const size_t slot_stride = static_cast<size_t>(group_rows) * row_bytes;
        std::vector<uint8_t> hw(slot_stride * group_slots);
        // Each slot is a contiguous [rows, cols] Q8_0 matrix with independent random blocks.
        Rng slot_rng;
        for (int s = 0; s < group_slots; ++s) {
            std::vector<uint8_t> tmp;
            fill_quant_weights(0, group_rows, group_cols, tmp, slot_rng);
            std::memcpy(hw.data() + static_cast<size_t>(s) * slot_stride, tmp.data(), tmp.size());
        }
        std::vector<int32_t> hslot_map(group_experts), hassign(n_assign);
        std::vector<float> hx(group_tokens * group_cols);
        for (int e = 0; e < group_experts; ++e) hslot_map[e] = (e * 7 + 3) % group_slots;
        for (int a = 0; a < n_assign; ++a) hassign[a] = (a * 37 + 11) % group_experts;
        for (auto& v : hx) v = rng.uniform_signed();
        std::vector<float> hy(static_cast<size_t>(n_assign) * group_rows, 0.0f), ref(hy.size());
        for (int a = 0; a < n_assign; ++a) {
            const int token = a / group_topk;
            const int slot = hslot_map[hassign[a]];
            const uint8_t* base = hw.data() + static_cast<size_t>(slot) * slot_stride;
            for (int r = 0; r < group_rows; ++r) {
                ref[static_cast<size_t>(a) * group_rows + r] = static_cast<float>(ref_dot_quant(
                    0, base + static_cast<size_t>(r) * row_bytes, hx.data() + static_cast<size_t>(token) * group_cols,
                    group_cols));
            }
        }
        DevBuffer dw, dmap, dassign, dx, dy;
        if (!dw.alloc(hw.size()) || !dmap.alloc(hslot_map.size() * 4) || !dassign.alloc(hassign.size() * 4) ||
            !dx.alloc(hx.size() * 4) || !dy.alloc(hy.size() * 4)) {
            return fail_json("grouped_q8_0.alloc", "hipMalloc failed");
        }
        if (hipMemcpy(dw.ptr, hw.data(), hw.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dmap.ptr, hslot_map.data(), hslot_map.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dassign.ptr, hassign.data(), hassign.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dx.ptr, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) != hipSuccess) {
            return fail_json("grouped_q8_0.h2d", "hipMemcpy H2D failed");
        }
        const int rc = si_hip_gfx906_gemv_grouped_q8_0_f32(
            dw.ptr, static_cast<const int32_t*>(dmap.ptr), static_cast<const int32_t*>(dassign.ptr),
            static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr), group_tokens, group_topk, group_rows,
            group_cols, group_experts, slot_stride);
        if (rc != 0 || hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(hy.data(), dy.ptr, hy.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            return fail_json("grouped_q8_0.exec", "kernel or copy failed rc=" + std::to_string(rc));
        }
        float max_abs = 0.0f, max_rel = 0.0f;
        for (size_t i = 0; i < hy.size(); ++i) {
            const float diff = std::fabs(hy[i] - ref[i]);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0e-6f, std::fabs(ref[i])));
        }
        HipEvents ev;
        ev.create();
        hipEventRecord(ev.start, 0);
        for (int i = 0; i < iters; ++i) {
            si_hip_gfx906_gemv_grouped_q8_0_f32(
                dw.ptr, static_cast<const int32_t*>(dmap.ptr), static_cast<const int32_t*>(dassign.ptr),
                static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr), group_tokens, group_topk, group_rows,
                group_cols, group_experts, slot_stride);
        }
        hipEventRecord(ev.stop, 0);
        hipEventSynchronize(ev.stop);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev.start, ev.stop);
        const double ms_per_iter = static_cast<double>(ms) / iters;
        const double bytes = static_cast<double>(n_assign) * slot_stride;
        const bool passed = max_abs <= 2.0e-3f;
        all_passed = all_passed && passed;
        results << "\"grouped_gemv_q8_0_f32\":{\"ok\":" << (passed ? "true" : "false")
                << ",\"tokens\":" << group_tokens << ",\"top_k\":" << group_topk << ",\"rows\":" << group_rows
                << ",\"cols\":" << group_cols << ",\"slots\":" << group_slots
                << ",\"iters\":" << iters << ",\"ms_per_iter\":" << ms_per_iter
                << ",\"effective_gbps\":" << bytes / (ms_per_iter * 1.0e6)
                << ",\"bytes_basis\":\"assigned_slot_weights\",\"max_abs_error\":" << max_abs
                << ",\"max_rel_error\":" << max_rel << "},";
    }

    // ---- GDN single-token step ----
    {
        constexpr int S = kQwen4GdnStateDim;
        const int qk_elems = gdn_k_heads * S;
        std::vector<float> hq(qk_elems), hk(qk_elems), hv(gdn_v_heads * S), hg(gdn_v_heads), hbeta(gdn_v_heads);
        std::vector<float> hstate(gdn_elems), hstate_ref;
        for (auto& v : hq) v = 0.1f * rng.uniform_signed();
        for (auto& v : hk) v = 0.1f * rng.uniform_signed();
        for (auto& v : hv) v = 0.1f * rng.uniform_signed();
        for (auto& v : hg) v = -0.05f - 0.05f * std::fabs(rng.uniform_signed());
        for (auto& v : hbeta) v = 0.1f + 0.1f * std::fabs(rng.uniform_signed());
        for (auto& v : hstate) v = 0.05f * rng.uniform_signed();
        hstate_ref = hstate;
        std::vector<float> ref_out(gdn_v_heads * S, 0.0f);
        ref_gdn_step(hq, hk, hv, hg, hbeta, hstate_ref, ref_out, gdn_v_heads, gdn_k_heads);
        DevBuffer dq, dk, dv, dg, dbeta, dst, dout;
        if (!dq.alloc(hq.size() * 4) || !dk.alloc(hk.size() * 4) || !dv.alloc(hv.size() * 4) ||
            !dg.alloc(hg.size() * 4) || !dbeta.alloc(hbeta.size() * 4) || !dst.alloc(hstate.size() * 4) ||
            !dout.alloc(ref_out.size() * 4)) {
            return fail_json("gdn_step.alloc", "hipMalloc failed");
        }
        if (hipMemcpy(dq.ptr, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dk.ptr, hk.data(), hk.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dv.ptr, hv.data(), hv.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dg.ptr, hg.data(), hg.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dbeta.ptr, hbeta.data(), hbeta.size() * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dst.ptr, hstate.data(), hstate.size() * 4, hipMemcpyHostToDevice) != hipSuccess) {
            return fail_json("gdn_step.h2d", "hipMemcpy H2D failed");
        }
        const int rc = si_hip_gfx906_gdn_step_f32(
            static_cast<const float*>(dq.ptr), static_cast<const float*>(dk.ptr), static_cast<const float*>(dv.ptr),
            static_cast<const float*>(dg.ptr), static_cast<const float*>(dbeta.ptr), static_cast<float*>(dst.ptr),
            static_cast<float*>(dout.ptr), gdn_v_heads, gdn_k_heads);
        std::vector<float> dev_out(ref_out.size(), 0.0f), dev_state(hstate.size(), 0.0f);
        if (rc != 0 || hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(dev_out.data(), dout.ptr, dev_out.size() * 4, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(dev_state.data(), dst.ptr, dev_state.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            return fail_json("gdn_step.exec", "kernel or copy failed rc=" + std::to_string(rc));
        }
        float max_abs_out = 0.0f, max_rel_out = 0.0f, max_abs_state = 0.0f;
        for (size_t i = 0; i < dev_out.size(); ++i) {
            const float diff = std::fabs(dev_out[i] - ref_out[i]);
            max_abs_out = std::max(max_abs_out, diff);
            max_rel_out = std::max(max_rel_out, diff / std::max(1.0e-6f, std::fabs(ref_out[i])));
        }
        for (size_t i = 0; i < dev_state.size(); ++i) {
            max_abs_state = std::max(max_abs_state, std::fabs(dev_state[i] - hstate_ref[i]));
        }
        HipEvents ev;
        ev.create();
        hipEventRecord(ev.start, 0);
        for (int i = 0; i < iters; ++i) {
            si_hip_gfx906_gdn_step_f32(
                static_cast<const float*>(dq.ptr), static_cast<const float*>(dk.ptr), static_cast<const float*>(dv.ptr),
                static_cast<const float*>(dg.ptr), static_cast<const float*>(dbeta.ptr), static_cast<float*>(dst.ptr),
                static_cast<float*>(dout.ptr), gdn_v_heads, gdn_k_heads);
        }
        hipEventRecord(ev.stop, 0);
        hipEventSynchronize(ev.stop);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev.start, ev.stop);
        const double ms_per_iter = static_cast<double>(ms) / iters;
        const double bytes = static_cast<double>(hstate.size() * 4 * 2 + hq.size() * 4 * 2 + hv.size() * 4 * 2);
        const bool passed = max_abs_out <= 1.0e-4f && max_abs_state <= 1.0e-4f;
        all_passed = all_passed && passed;
        results << "\"gdn_step_f32\":{\"ok\":" << (passed ? "true" : "false")
                << ",\"n_v_heads\":" << gdn_v_heads << ",\"n_k_heads\":" << gdn_k_heads
                << ",\"state_dim\":" << S << ",\"iters\":" << iters << ",\"ms_per_iter\":" << ms_per_iter
                << ",\"effective_gbps\":" << bytes / (ms_per_iter * 1.0e6)
                << ",\"bytes_basis\":\"state_rw+qk+vo\",\"max_abs_out_error\":" << max_abs_out
                << ",\"max_rel_out_error\":" << max_rel_out << ",\"max_abs_state_error\":" << max_abs_state
                << "},";
    }

    std::string kernels = results.str();
    if (!kernels.empty() && kernels.back() == ',') {
        kernels.pop_back();
    }
    std::ostringstream oss;
    oss << "{\"ok\":true,\"backend\":\"hip-gfx906\",\"compiled_for\":\"gfx906\",\"device\":\""
        << prop.name << "\",\"gfx906_target\":true,\"passed\":" << (all_passed ? "true" : "false")
        << ",\"kernels\":{" << kernels << "}}";
    return write_text(out, cap, oss.str());
}