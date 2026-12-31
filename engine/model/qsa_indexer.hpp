// Shallow Infra — QSA (Qwen4 sparse attention) block indexer pure logic.
//
// Implements the qwen4exp "lightning indexer" selection described in
// /home/wpp/llama-src/src/models/qwen4exp.cpp (build_qsa_sel / build_qsa_mask):
//
//   * every compress_ratio (=4) raw indexer keys are mean-pooled into one block
//     key, RMSNormed and RoPEd at the block's first position;
//   * each query has indexer_n_head (=4) heads of key_length (=128); the block
//     score is  scale * sum_h ReLU(q_h . k_block), scale = 1/sqrt(key_length);
//   * the top indexer_top_k/kpool (=2048/4 = 512) complete blocks are kept, and
//     the incomplete trailing block's cells are always retained;
//   * the main GQA attention then reads only the selected K/V cells.
//
// The selection math is kept here free of GGUF/HIP so it can be unit tested
// against a brute-force oracle.  At <= indexer_top_k cells every complete block
// is selected, so the resulting cell list is exactly 0..n-1 and attention is
// numerically the old dense path.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace si {

struct QsaIndexerSpec {
    int n_heads = 4;          // qwen4exp.attention.indexer.head_count
    int head_dim = 128;       // qwen4exp.attention.indexer.key_length
    int kpool = 4;            // qwen4exp.attention.compress_ratios[qsa layer]
    int top_k_cells = 2048;   // qwen4exp.attention.indexer.top_k
    int rope_dim = 64;        // qwen4exp.rope.dimension_count
    float rms_eps = 1e-6f;

    int top_pools() const { return top_k_cells / kpool; }
    float score_scale() const { return 1.0f / std::sqrt(static_cast<float>(head_dim)); }
};

inline void idx_rmsnorm(float * x, const float * w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
    for (int i = 0; i < n; ++i) x[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

// NeoX partial RoPE: rotates the first rope_dim elements of a head_dim vector
// in contiguous half pairs, matching the engine's dense attention RoPE.
inline void idx_rope(float * x, int head_dim, int pos, int rope_dim, float freq_base) {
    (void)head_dim;
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dim));
    float theta = float(pos);
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

// Mean-pool kpool raw keys into one block key, then RMSNorm + RoPE at first_pos.
// raw_block points to kpool*dim contiguous floats (row-major).
inline void pool_index_block(const float * raw_block, int kpool, int dim,
                             const float * norm_w, int first_pos,
                             int rope_dim, float freq_base, float eps,
                             float * out) {
    for (int d = 0; d < dim; ++d) out[d] = 0.0f;
    for (int b = 0; b < kpool; ++b) {
        const float * row = raw_block + static_cast<size_t>(b) * dim;
        for (int d = 0; d < dim; ++d) out[d] += row[d];
    }
    const float inv = 1.0f / float(kpool);
    for (int d = 0; d < dim; ++d) out[d] *= inv;
    idx_rmsnorm(out, norm_w, dim, eps);
    idx_rope(out, dim, first_pos, rope_dim, freq_base);
}

// Score every pooled block for one indexer query.
// q is head-major [n_heads*dim] (normed + RoPEd); pools is [n_pool*dim].
inline void score_index_pools(const float * q, int n_heads, int dim,
                              const float * pools, int n_pool, float scale,
                              std::vector<float> & scores) {
    scores.assign(static_cast<size_t>(n_pool), 0.0f);
    for (int p = 0; p < n_pool; ++p) {
        const float * pk = pools + static_cast<size_t>(p) * dim;
        float score = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float * qh = q + static_cast<size_t>(h) * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += qh[d] * pk[d];
            score += std::max(dot, 0.0f) * scale;
        }
        scores[static_cast<size_t>(p)] = score;
    }
}

// Return up to n_top pool indices with the largest scores, ascending.
// Ties are broken by smaller pool index for determinism.
inline std::vector<int> select_top_pools(const std::vector<float> & scores, int n_top) {
    const int n_pool = static_cast<int>(scores.size());
    const int keep = std::min(n_top, n_pool);
    std::vector<int> order(n_pool);
    for (int i = 0; i < n_pool; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                      [&](int a, int b) {
                          if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)])
                              return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
                          return a < b;
                      });
    std::vector<int> out(order.begin(), order.begin() + keep);
    std::sort(out.begin(), out.end());
    return out;
}

// Expand selected complete pools into main-KV cell indices and append the
// incomplete trailing block's cells. Returns sorted unique cell indices.
inline std::vector<int> build_selected_cells(int n_cells, int kpool,
                                             const std::vector<int> & selected_pools) {
    std::vector<int> cells;
    cells.reserve(selected_pools.size() * kpool + kpool);
    const int n_pool = n_cells / kpool;
    for (int p : selected_pools) {
        if (p < 0 || p >= n_pool) continue;
        for (int c = 0; c < kpool; ++c) {
            const int cell = p * kpool + c;
            if (cell < n_cells) cells.push_back(cell);
        }
    }
    const int tail_start = n_pool * kpool;
    for (int c = tail_start; c < n_cells; ++c) cells.push_back(c);
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    return cells;
}

// Softmax attention for one query head over an explicit sorted cell list,
// followed by the QSA output gate sigmoid(gate[d]).  Mirrors the dense loop in
// qwen4.cpp so the sparse and all-cells paths share identical numerics.
inline void attend_head_sparse(const float * q,
                               const float * k_cache, const float * v_cache,
                               int kv_dim, int kv_head,
                               const std::vector<int> & cells,
                               int head_dim, float scale,
                               const float * gate, float * out) {
    const int m = static_cast<int>(cells.size());
    std::vector<float> scores(m);
    float mx = -INFINITY;
    for (int i = 0; i < m; ++i) {
        const int t = cells[static_cast<size_t>(i)];
        const float * k = k_cache + static_cast<size_t>(t) * kv_dim +
                          static_cast<size_t>(kv_head) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q[d] * k[d];
        scores[static_cast<size_t>(i)] = dot * scale;
        mx = std::max(mx, scores[static_cast<size_t>(i)]);
    }
    float sum = 0.0f;
    for (int i = 0; i < m; ++i) {
        scores[static_cast<size_t>(i)] = std::exp(scores[static_cast<size_t>(i)] - mx);
        sum += scores[static_cast<size_t>(i)];
    }
    const float inv = 1.0f / sum;
    std::fill(out, out + head_dim, 0.0f);
    for (int i = 0; i < m; ++i) {
        const float p = scores[static_cast<size_t>(i)] * inv;
        if (p == 0.0f) continue;
        const int t = cells[static_cast<size_t>(i)];
        const float * v = v_cache + static_cast<size_t>(t) * kv_dim +
                          static_cast<size_t>(kv_head) * head_dim;
        for (int d = 0; d < head_dim; ++d) out[d] += p * v[d];
    }
    if (gate) {
        for (int d = 0; d < head_dim; ++d) {
            const float g = gate[d];
            out[d] *= 1.0f / (1.0f + std::exp(-g));
        }
    }
}

} // namespace si
