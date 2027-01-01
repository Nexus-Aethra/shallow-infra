// W4 ModelLayout derivation: every per-layer byte size and capacity used by
// SessionManager / PageManager / ExpertCache is computed here from a runtime
// ModelSpec.  No model-specific constants live in this file.
#include "session/session_state.hpp"

#include <algorithm>
#include <cmath>

namespace si {

namespace {

int kvElemBytes(int kv_dtype) {
    // AttentionSpec.kv_dtype / QuantLayout.kv_dtype: 0=f32, 1=f16, 2=int8.
    switch (kv_dtype) {
        case 1: return 2;
        case 2: return 1;
        case 0:
        default: return 4;
    }
}

size_t indexerBytes(int head_dim, int cells) {
    if (head_dim <= 0 || cells <= 0) return 0;
    return static_cast<size_t>(head_dim) * static_cast<size_t>(cells) * sizeof(float);
}

} // namespace

const LayerLayout * ModelLayout::find(int trunk_layer) const {
    if (trunk_layer < 0 || trunk_layer >= static_cast<int>(layers.size())) return nullptr;
    return &layers[static_cast<size_t>(trunk_layer)];
}

const LayerLayout * ModelLayout::attentionAtOrdinal(int ordinal) const {
    if (ordinal < 0 || ordinal >= static_cast<int>(attention_layers.size())) return nullptr;
    return find(attention_layers[static_cast<size_t>(ordinal)]);
}

size_t ModelLayout::bytesPerSessionDevice() const {
    size_t total = 0;
    for (const LayerLayout & l : layers) {
        total += l.gdn_state_bytes + l.gdn_conv_bytes;
        total += l.indexer_total_bytes; // paged KV pages live in PageManager pool
    }
    total += ple.bytes;
    for (int b = 0; b < mtp.n_blocks; ++b) {
        total += mtp.indexer_total_bytes;
        total += mtp.h_next_bytes;
        total += mtp.res_hist_bytes;
        (void)b;
    }
    return total;
}

size_t ModelLayout::kvBytesForPages(int trunk_layer, int n_pages) const {
    const LayerLayout * l = find(trunk_layer);
    if (!l || n_pages <= 0) return 0;
    return l->kv_page_bytes * static_cast<size_t>(n_pages);
}

ModelLayout buildModelLayout(const ModelSpec & spec, int max_positions_override,
                             std::string * err) {
    ModelLayout out;
    out.spec = spec;
    out.max_positions = max_positions_override > 0 ? max_positions_override : spec.max_seq;
    if (out.max_positions <= 0) {
        if (err) *err = "buildModelLayout: max_positions unset (spec.max_seq=0 and no override)";
        return out;
    }
    if (spec.n_layers <= 0 || static_cast<int>(spec.layers.size()) != spec.n_layers) {
        if (err) *err = "buildModelLayout: spec.layers size != n_layers";
        return out;
    }

    int max_logical = 0;
    out.layers.reserve(spec.n_layers);
    for (int li = 0; li < spec.n_layers; ++li) {
        const LayerSpec & ls = spec.layers[static_cast<size_t>(li)];
        LayerLayout L;
        L.layer_index = li;
        L.kind = ls.kind;
        L.is_moe = resolved_has_moe(spec, ls);
        L.moe_top_k = resolved_moe_top_k(spec, ls);
        L.expert_ff = resolved_expert_ff(spec, ls);

        if (ls.kind == LayerKind::Attention) {
            L.is_attention = true;
            L.attn = resolved_attention(spec, ls);
            const int elem = kvElemBytes(resolveKvDtype(L.attn.kv_dtype));
            L.kv_token_bytes = 2 * L.attn.kv_dim() * elem;
            L.kv_page_bytes = static_cast<size_t>(L.attn.page_tokens) *
                              static_cast<size_t>(L.kv_token_bytes);
            max_logical = std::max(max_logical,
                                   (out.max_positions + L.attn.page_tokens - 1) /
                                       L.attn.page_tokens);
            if (resolved_indexer(spec, ls) && L.attn.indexer) {
                const int ratio = std::max(1, L.attn.compress_ratio);
                L.indexer_raw_tail_cells = ratio;
                L.indexer_raw_tail_bytes =
                    indexerBytes(L.attn.indexer_head_dim, ratio);
                L.indexer_pool_capacity =
                    (out.max_positions + ratio - 1) / ratio;
                L.indexer_pool_bytes =
                    indexerBytes(L.attn.indexer_head_dim, L.indexer_pool_capacity);
                L.indexer_total_bytes =
                    L.indexer_raw_tail_bytes + L.indexer_pool_bytes;
            }
            out.attention_layers.push_back(li);
        } else if (ls.kind == LayerKind::Recurrent) {
            L.is_recurrent = true;
            L.rec = resolved_recurrent(spec, ls);
            L.gdn_state_bytes = static_cast<size_t>(L.rec.n_v_heads) *
                                static_cast<size_t>(L.rec.state_dim) *
                                static_cast<size_t>(L.rec.head_dim) * sizeof(float);
            L.gdn_conv_bytes = static_cast<size_t>(L.rec.conv_channels()) *
                               static_cast<size_t>(std::max(0, L.rec.conv_k - 1)) *
                               sizeof(float);
            out.recurrent_layers.push_back(li);
        }
        if (L.is_moe) out.moe_layers.push_back(li);
        out.layers.push_back(std::move(L));
    }
    out.max_logical_pages = max_logical;

    // PLE history: [hc.count * hidden][(conv_k-1) * ngram] f32.
    if (spec.ple.enabled) {
        out.ple.enabled = true;
        out.ple.layer = spec.ple.layer;
        out.ple.hist_rows = spec.hc.count * spec.hidden;
        out.ple.hist_cols = (spec.ple.conv_k - 1) * spec.ple.ngram;
        if (out.ple.hist_rows > 0 && out.ple.hist_cols > 0)
            out.ple.bytes = static_cast<size_t>(out.ple.hist_rows) *
                            static_cast<size_t>(out.ple.hist_cols) * sizeof(float);
    }

    // MTP draft blocks: private attention geometry + indexer + h_next +
    // residual-history ring.  The draft block is an attention layer whose
    // dimensions follow the model-wide AttentionSpec (LayerSpec covers trunk
    // only and validation forbids MtpDraft entries in the trunk array).
    if (spec.mtp.enabled && spec.mtp.n_blocks > 0) {
        out.mtp.enabled = true;
        out.mtp.n_blocks = spec.mtp.n_blocks;
        out.mtp.first_block = spec.mtp.first_block;
        out.mtp.attn = spec.attention;
        const int elem = kvElemBytes(0);  // MTP draft keeps private f32 KV
        const int kv_token_bytes = 2 * spec.attention.kv_dim() * elem;
        const int mtp_page_tokens =
            spec.attention.page_tokens > 0 ? spec.attention.page_tokens : 16;
        out.mtp.kv_page_bytes = static_cast<size_t>(mtp_page_tokens) *
                                static_cast<size_t>(kv_token_bytes);
        out.mtp.kv_max_logical_pages =
            (out.max_positions + mtp_page_tokens - 1) / mtp_page_tokens;
        out.mtp.kv_active_pages = out.mtp.kv_max_logical_pages + 2;
        if (spec.attention.indexer) {
            const int ratio = std::max(1, spec.attention.compress_ratio);
            out.mtp.indexer_raw_tail_cells = ratio;
            out.mtp.indexer_raw_tail_bytes =
                indexerBytes(spec.attention.indexer_head_dim, ratio);
            out.mtp.indexer_pool_capacity =
                (out.max_positions + ratio - 1) / ratio;
            out.mtp.indexer_pool_bytes =
                indexerBytes(spec.attention.indexer_head_dim,
                             out.mtp.indexer_pool_capacity);
            out.mtp.indexer_total_bytes =
                out.mtp.indexer_raw_tail_bytes + out.mtp.indexer_pool_bytes;
        }
        const int streams = spec.mtp.eh_proj_streams > 0
                                ? spec.mtp.eh_proj_streams
                                : std::max(1, spec.hc.count);
        out.mtp.h_next_rows = spec.hidden * streams;
        out.mtp.h_next_bytes =
            static_cast<size_t>(out.mtp.h_next_rows) * sizeof(float);
        out.mtp.res_hist_capacity = 1; // default overwrite-per-step ring
        out.mtp.res_hist_row_bytes =
            static_cast<size_t>(spec.hc.count * spec.hidden) * sizeof(float);
        out.mtp.res_hist_bytes =
            out.mtp.res_hist_row_bytes * static_cast<size_t>(out.mtp.res_hist_capacity);
    }

    if (err) err->clear();
    return out;
}

} // namespace si
