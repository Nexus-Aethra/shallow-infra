// Shallow Infra gfx906 QSA FP16 paged KV kernels (SI_KV_FP16=1 runtime switch).
// Math, block/wave mapping and online softmax order are identical to the f32
// kernels; only the KV pool storage element is __half while all accumulation
// stays f32. New C ABI entry points keep the legacy f32 ABI untouched.
#include "qsa/gfx906_qsa_attention_abi.h"
#include "core/gfx906_graph_abi.h"
#include "core/mi50_card_api.h"
#include "qsa/gfx906_qsa_device_common.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>

using namespace qsa_dev;

namespace {
constexpr int kBlock = 1024;
constexpr int kWarp = 64;
constexpr int kWarps = kBlock / kWarp;

__global__ void kv_append_fp16_kernel(const float * __restrict__ k_new,
                                 const float * __restrict__ v_new,
                                 __half * __restrict__ k_pool,
                                 __half * __restrict__ v_pool,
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
        k_pool[dst] = __float2half(k_new[e]);
        v_pool[dst] = __float2half(v_new[e]);
    }
}

__global__ void qsa_attn_fp16_kernel(
    const float * __restrict__ q,
    const __half * __restrict__ k_pool,
    const __half * __restrict__ v_pool,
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
        const __half * kr = k_pool + row;
        const __half * vr = v_pool + row;

        float dot = 0.0f;
        for (int d = lane; d < hd; d += kWarp) dot += sq[d] * __half2float(kr[d]);
        dot = wave_sum(dot);
        const float s = dot * scale;

        const float m_new = fmaxf(m_run, s);
        const float alpha = expf(m_run - m_new);  // 0 on the first valid cell
        const float p = expf(s - m_new);
        l_run = l_run * alpha + p;
        for (int d = lane; d < hd; d += kWarp) {
            accw[d] = accw[d] * alpha + p * __half2float(vr[d]);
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

extern "C" int si_hip_gfx906_qsa_attn_kv_append_fp16(
    void * stream, const float * k_new, const float * v_new, void * k_pool,
    void * v_pool, const int32_t * block_table, int M, int pos0,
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
    kv_append_fp16_kernel<<<blocks, kBlock, 0, s>>>(
        k_new, v_new, reinterpret_cast<__half *>(k_pool),
        reinterpret_cast<__half *>(v_pool), block_table, M, pos0, page_tokens,
        kv_dim, n_phys_pages, n_logical_pages, page_stride_elems, err_code_dev);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}

extern "C" int si_hip_gfx906_qsa_attn_fp16(
    void * stream, const float * q, const void * k_pool, const void * v_pool,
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

    const size_t smem_floats = static_cast<size_t>(head_dim) * (kWarps + 1) + 2 * kWarps;
    const size_t smem_bytes = smem_floats * sizeof(float);
    if (smem_bytes > 60u * 1024u) return SI_QSA_ATTN_ERR_DIM;

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int grid = M * n_heads;
    si_hip_gfx906_graph_annotate_next_arg(21, 9, "pos0");
    qsa_attn_fp16_kernel<<<grid, kBlock, smem_bytes, s>>>(
        q, reinterpret_cast<const __half *>(k_pool),
        reinterpret_cast<const __half *>(v_pool), block_table, cells, cells_count,
        out, err_code_dev, M, pos0, n_heads, n_kv_heads, head_dim, page_tokens,
        n_phys_pages, n_logical_pages, page_stride_elems, cells_stride, dense,
        has_gate, scale);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? SI_QSA_ATTN_OK : SI_QSA_ATTN_ERR_LAUNCH - static_cast<int>(err);
}
