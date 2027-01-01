// Shallow Infra gfx906 QSA paged attention kernels (W2).
//
//   * Q/K RMSNorm + partial RoPE preprocessing (q packed with optional gate);
//   * paged KV append through an int32 logical->physical block table;
//   * unified decode / chunk-prefill / MTP-verify GQA attention with causal
//     masking, sparse cell lists or dense implicit cells, online f32 softmax,
//     PV accumulation and the optional output sigmoid gate.
//
// One attention launch covers M queries x n_heads heads (one 4-wave block per
// (query, head)); warps split the cell list and merge online-softmax states.
// All dims are runtime; no model constants.
#include "qsa/gfx906_qsa_attention_abi.h"
#include "core/gfx906_graph_abi.h"
#include "core/mi50_card_api.h"

#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

using namespace qsa_dev;

namespace {

// 16 waves/block: decode has only M*n_heads blocks (16 for M=1, qwen4 dims),
// so wider blocks put more independent cell-chains on each active CU and hide
// the online-softmax serial latency.  The cross-warp merge below is generic
// in kWarps; dynamic smem stays under the 64 KiB gfx906 limit for hd<=256.
constexpr int kBlock = 1024;
constexpr int kWarp = 64;
constexpr int kWarps = kBlock / kWarp;

// ---------------------------------------------------------------------------
// Q/K norm + RoPE.  Block row id: [0, M*n_heads) q rows, then M*n_kv_heads k.
// ---------------------------------------------------------------------------
__global__ void qk_preprocess_kernel(float * __restrict__ q,
                                     float * __restrict__ k,
                                     const float * __restrict__ q_norm_w,
                                     const float * __restrict__ k_norm_w,
                                     int M, int pos0, int n_heads, int n_kv_heads,
                                     int hd, int has_gate, int rope_dim,
                                     float rope_base, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int n_q_rows = M * n_heads;
    extern __shared__ float scratch[];

    if (row < n_q_rows) {
        const int m = row / n_heads;
        const int h = row % n_heads;
        const int qhs = has_gate ? 2 * hd : hd;
        float * rp = q + static_cast<size_t>(m) * n_heads * qhs +
                     static_cast<size_t>(h) * qhs;
        rmsnorm_row(rp, hd, q_norm_w, eps, scratch);
        __syncthreads();
        rope_neox(rp, rope_dim, pos0 + m, rope_base);
    } else {
        const int rr = row - n_q_rows;
        const int m = rr / n_kv_heads;
        const int kh = rr % n_kv_heads;
        float * rp = k + static_cast<size_t>(m) * n_kv_heads * hd +
                     static_cast<size_t>(kh) * hd;
        rmsnorm_row(rp, hd, k_norm_w, eps, scratch);
        __syncthreads();
        rope_neox(rp, rope_dim, pos0 + m, rope_base);
    }
}

// ---------------------------------------------------------------------------
// Paged KV append.  One thread per (token, kv_dim element).
// ---------------------------------------------------------------------------
__global__ void kv_append_kernel(const float * __restrict__ k_new,
                                 const float * __restrict__ v_new,
                                 float * __restrict__ k_pool,
                                 float * __restrict__ v_pool,
                                 const int32_t * __restrict__ block_table,
                                 int M, int pos0, int page_tokens, int kv_dim,
                                 int n_phys_pages, int n_logical_pages,
                                 int page_stride_elems,
                                 int32_t * __restrict__ err_code) {
    const size_t total = static_cast<size_t>(M) * kv_dim;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < total; e += stride) {
        const int i = static_cast<int>(e / static_cast<size_t>(kv_dim));
        const int d = static_cast<int>(e % static_cast<size_t>(kv_dim));
        const int t = pos0 + i;
        const int lp = t / page_tokens;
        const int slot = t % page_tokens;
        if (lp >= n_logical_pages) {
            if (err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            return;
        }
        const int phys = block_table[lp];
        if (phys < 0 || phys >= n_phys_pages) {
            if (err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            return;
        }
        const size_t page_stride = page_stride_elems > 0
            ? static_cast<size_t>(page_stride_elems)
            : static_cast<size_t>(page_tokens) * static_cast<size_t>(kv_dim);
        const size_t dst = static_cast<size_t>(phys) * page_stride +
                           static_cast<size_t>(slot) * kv_dim + d;
        k_pool[dst] = k_new[e];
        v_pool[dst] = v_new[e];
    }
}

// ---------------------------------------------------------------------------
// Unified attention kernel.  Grid = M * n_heads; block = kBlock (kWarps waves).
// ---------------------------------------------------------------------------
__global__ void qsa_attn_f32_kernel(
    const float * __restrict__ q,
    const float * __restrict__ k_pool,
    const float * __restrict__ v_pool,
    const int32_t * __restrict__ block_table,
    const int32_t * __restrict__ cells,
    const int32_t * __restrict__ cells_count,
    float * __restrict__ out,
    int32_t * __restrict__ err_code,
    int M, int pos0, int n_heads, int n_kv_heads, int hd,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate, float scale) {
    extern __shared__ float smem[];
    float * sq = smem;                                  // hd
    float * sm_acc = smem + hd;                         // kWarps * hd
    float * sm_m = sm_acc + static_cast<size_t>(kWarps) * hd;  // kWarps
    float * sm_l = sm_m + kWarps;                       // kWarps

    const int mh = static_cast<int>(blockIdx.x);
    const int m = mh / n_heads;
    const int h = mh % n_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarp - 1);
    const int wid = tid >> 6;

    const int group = n_heads / n_kv_heads;
    const int kvh = h / group;
    const int qhs = has_gate ? 2 * hd : hd;
    const float * qh = q + static_cast<size_t>(m) * n_heads * qhs +
                       static_cast<size_t>(h) * qhs;

    for (int d = tid; d < hd; d += kBlock) sq[d] = qh[d];
    for (int i = tid; i < kWarps * hd; i += kBlock) sm_acc[i] = 0.0f;
    __syncthreads();

    const int qpos = pos0 + m;
    int nvis;
    const int32_t * cm = nullptr;
    if (dense) {
        nvis = qpos + 1;  // cells 0..qpos
    } else {
        nvis = cells_count[m];
        cm = cells + static_cast<size_t>(m) * cells_stride;
    }

    const int kv_dim = n_kv_heads * hd;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float * accw = sm_acc + static_cast<size_t>(wid) * hd;

    for (int j = wid; j < nvis; j += kWarps) {
        int t;
        if (dense) {
            t = j;
        } else {
            t = cm[j];
            if (t < 0) continue;
            if (t > qpos) continue;  // causal mask (list may be the chunk union)
        }

        const int lp = t / page_tokens;
        const int slot = t % page_tokens;
        if (lp >= n_logical_pages) {
            if (tid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            return;
        }
        const int phys = block_table[lp];
        if (phys < 0 || phys >= n_phys_pages) {
            if (tid == 0 && err_code) *err_code = SI_QSA_ATTN_ERR_TABLE;
            return;
        }
        const size_t page_stride = page_stride_elems > 0
            ? static_cast<size_t>(page_stride_elems)
            : static_cast<size_t>(page_tokens) * static_cast<size_t>(kv_dim);
        const size_t row = static_cast<size_t>(phys) * page_stride +
                           static_cast<size_t>(slot) * kv_dim +
                           static_cast<size_t>(kvh) * hd;
        const float * kr = k_pool + row;
        const float * vr = v_pool + row;

        float dot = 0.0f;
        for (int d = lane; d < hd; d += kWarp) dot += sq[d] * kr[d];
        dot = wave_sum(dot);
        const float s = dot * scale;

        const float m_new = fmaxf(m_run, s);
        const float alpha = expf(m_run - m_new);  // 0 on the first valid cell
        const float p = expf(s - m_new);
        l_run = l_run * alpha + p;
        for (int d = lane; d < hd; d += kWarp) {
            accw[d] = accw[d] * alpha + p * vr[d];
        }
        m_run = m_new;
    }

    if (lane == 0) {
        sm_m[wid] = m_run;
        sm_l[wid] = l_run;
    }
    __syncthreads();

    float mg = -INFINITY;
    for (int w = 0; w < kWarps; ++w) mg = fmaxf(mg, sm_m[w]);

    float * oh = out + static_cast<size_t>(m) * n_heads * hd +
                 static_cast<size_t>(h) * hd;

    if (mg == -INFINITY) {
        for (int d = tid; d < hd; d += kBlock) oh[d] = 0.0f;
        return;
    }

    // Merge the kWarps online-softmax states and write this head's output.
    for (int d = tid; d < hd; d += kBlock) {
        float acc = 0.0f;
        float lsum = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            const float beta = expf(sm_m[w] - mg);
            acc += sm_acc[static_cast<size_t>(w) * hd + d] * beta;
            lsum += sm_l[w] * beta;
        }
        float o = acc / lsum;
        if (has_gate) o *= sigmoid_stable(qh[hd + d]);
        oh[d] = o;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// C ABI wrappers
// ---------------------------------------------------------------------------
extern "C" int si_hip_gfx906_qsa_attn_qk_preprocess(
    void * stream, float * q, float * k, const float * q_norm_w,
    const float * k_norm_w, int M, int pos0, int n_heads, int n_kv_heads,
    int head_dim, int has_gate, int rope_dim, float rope_base, float eps) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!q || !k || M <= 0 || pos0 < 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        head_dim <= 0 || eps <= 0.0f || rope_base <= 0.0f) {
        return SI_QSA_ATTN_ERR_ARG;
    }
    if (n_heads % n_kv_heads != 0) return SI_QSA_ATTN_ERR_DIM;
    if (rope_dim < 0 || (rope_dim > 0 && (rope_dim & 1)) || rope_dim > head_dim) {
        return SI_QSA_ATTN_ERR_DIM;
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int rows = M * (n_heads + n_kv_heads);
    // One row is only head_dim (<=256) elements; a 256-thread block covers a
    // row without 3/4 of a 1024-thread block idling and cuts sync cost.
    constexpr int kPreBlock = 256;
    constexpr int kPreWarps = kPreBlock / 64;
    const size_t smem = kPreWarps * sizeof(float);
    si_hip_gfx906_graph_annotate_next_arg(13, 5, "pos0");
    qk_preprocess_kernel<<<rows, kPreBlock, smem, s>>>(
        q, k, q_norm_w, k_norm_w, M, pos0, n_heads, n_kv_heads, head_dim,
        has_gate, rope_dim, rope_base, eps);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_qsa_attn_kv_append(
    void * stream, const float * k_new, const float * v_new, float * k_pool,
    float * v_pool, const int32_t * block_table, int M, int pos0,
    int page_tokens, int kv_dim, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int32_t * err_code_dev) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!k_new || !v_new || !k_pool || !v_pool || !block_table || M <= 0 ||
        pos0 < 0 || page_tokens <= 0 || kv_dim <= 0 || n_phys_pages <= 0 ||
        n_logical_pages <= 0) {
        return SI_QSA_ATTN_ERR_ARG;
    }
    const int last_lp = (pos0 + M - 1) / page_tokens;
    if (last_lp >= n_logical_pages) return SI_QSA_ATTN_ERR_CAP;

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const size_t elems = static_cast<size_t>(M) * kv_dim;
    int blocks = static_cast<int>((elems + kBlock - 1) / kBlock);
    blocks = std::min(blocks, 4096);
    si_hip_gfx906_graph_annotate_next_arg(13, 6, "pos0");
    kv_append_kernel<<<blocks, kBlock, 0, s>>>(
        k_new, v_new, k_pool, v_pool, block_table, M, pos0, page_tokens, kv_dim,
        n_phys_pages, n_logical_pages, page_stride_elems, err_code_dev);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_qsa_attn_f32(
    void * stream, const float * q, const float * k_pool, const float * v_pool,
    const int32_t * block_table, const int32_t * cells,
    const int32_t * cells_count, float * out, int32_t * err_code_dev,
    int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    int page_tokens, int n_phys_pages, int n_logical_pages,
    int page_stride_elems, int cells_stride, int dense, int has_gate, float scale) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!q || !k_pool || !v_pool || !block_table || !out || M <= 0 || pos0 < 0 ||
        n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || page_tokens <= 0 ||
        n_phys_pages <= 0 || n_logical_pages <= 0 || scale <= 0.0f) {
        return SI_QSA_ATTN_ERR_ARG;
    }
    if (n_heads % n_kv_heads != 0) return SI_QSA_ATTN_ERR_DIM;
    if (!dense && (!cells || !cells_count || cells_stride <= 0)) {
        return SI_QSA_ATTN_ERR_ARG;
    }
    if (dense) cells_stride = 0;

    // Dynamic shared: sq + kWarps*hd accumulators + 2*kWarps scalars.
    const size_t smem_floats = static_cast<size_t>(head_dim) * (kWarps + 1) + 2 * kWarps;
    const size_t smem_bytes = smem_floats * sizeof(float);
    if (smem_bytes > 60u * 1024u) return SI_QSA_ATTN_ERR_DIM;

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid = M * n_heads;
    si_hip_gfx906_graph_annotate_next_arg(21, 9, "pos0");
    qsa_attn_f32_kernel<<<grid, kBlock, smem_bytes, s>>>(
        q, k_pool, v_pool, block_table, cells, cells_count, out, err_code_dev,
        M, pos0, n_heads, n_kv_heads, head_dim, page_tokens, n_phys_pages,
        n_logical_pages, page_stride_elems, cells_stride, dense, has_gate, scale);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}
