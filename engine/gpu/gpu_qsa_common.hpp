// Shallow Infra W2 — shared host-side definitions for QSA indexer + paged
// attention GPU wrappers.
//
// The wrappers in gpu_qsa_indexer.* / gpu_qsa_attention.* are thin, asynchronous
// adapters over the C ABI in plugins/shallow-infra-backend-mi50/cpp/
// gfx906_qsa_*_abi.h.  They take the frozen si::GpuHandle, pass
// gpu_compute_stream(h) as the opaque stream, and never synchronize or perform
// implicit H2D/D2H.  Every shape comes from runtime arguments (typically
// si::resolved_attention(spec, layer) / si::ModelSpec); no model constants.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstddef>

#include "gpu/gpu.hpp"

// ABI headers (include path adds the backend cpp/ directory).
#include "qsa/gfx906_qsa_indexer_abi.h"
#include "qsa/gfx906_qsa_attention_abi.h"

namespace si {

// Mirror of the kernel ABI error codes (0 == success, negative == failure).
enum QsaStatus {
    QSA_OK = 0,
    QSA_ERR_ARG = -1001,
    QSA_ERR_DIM = -1002,
    QSA_ERR_CAP = -1003,
    QSA_ERR_TABLE = -1004,
    QSA_ERR_LAUNCH = -1005,
};

// Runtime geometry of one QSA indexer (from AttentionSpec / resolved layer).
struct QsaIndexerDims {
    int n_heads = 0;       // indexer query heads
    int head_dim = 0;      // indexer key/query dim (idx_dim)
    int kpool = 1;         // cells pooled into one block
    int top_k_cells = 0;   // selection budget in main-KV cells
    int rope_dim = 0;      // partial RoPE width for indexer q/k
    float rope_base = 0.0f;
    float rms_eps = 1e-6f;

    int top_pools() const { return kpool > 0 ? top_k_cells / kpool : 0; }
    float score_scale() const {
        return head_dim > 0 ? 1.0f / std::sqrt(static_cast<float>(head_dim)) : 0.0f;
    }
};

// Runtime geometry of one paged GQA attention layer.
struct QsaAttentionDims {
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int page_tokens = 16;
    int rope_dim = 0;
    float rope_base = 0.0f;
    float rms_eps = 1e-6f;
    bool output_gate = false;
    float attn_scale = 0.0f;  // 0 -> 1/sqrt(head_dim)

    int group_size() const { return n_kv_heads > 0 ? n_heads / n_kv_heads : 0; }
    int kv_dim() const { return n_kv_heads * head_dim; }
    int q_head_stride() const { return head_dim * (output_gate ? 2 : 1); }
    float scale() const {
        return attn_scale > 0.0f ? attn_scale
                                 : (head_dim > 0 ? 1.0f / std::sqrt(static_cast<float>(head_dim)) : 0.0f);
    }
};

// Bytes of one f32 paged K or V pool: n_phys_pages * page_tokens * kv_dim.
inline size_t qsa_paged_pool_bytes(int n_phys_pages, int page_tokens, int kv_dim) {
    return static_cast<size_t>(n_phys_pages) * static_cast<size_t>(page_tokens) *
           static_cast<size_t>(kv_dim) * sizeof(float);
}

// Host-side validation shared by the wrappers.  Returns QSA_OK or a negative
// code; does not touch the device.
inline int qsa_validate_rope(int rope_dim, int head_dim) {
    if (rope_dim < 0) return QSA_ERR_DIM;
    if (rope_dim > 0 && (rope_dim & 1)) return QSA_ERR_DIM;
    if (rope_dim > head_dim) return QSA_ERR_DIM;
    return QSA_OK;
}

inline int qsa_validate_gqa(int n_heads, int n_kv_heads) {
    if (n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0) return QSA_ERR_DIM;
    return QSA_OK;
}

}  // namespace si
