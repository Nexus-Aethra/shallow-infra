// Cross-request prefix state checkpoints for Qwen4.
//
// Stage 1 keeps one active sequence state in the existing SessionManager /
// PageManager pool and snapshots the non-paged mutable state at full-prefill
// chunk boundaries.  A later request whose token prefix covers a checkpoint
// restores that checkpoint (KV pages are truncated in place, GDN/PLE state is
// copied back from host RAM, ExpertCache residency/EMA is restored) and
// continues the same batch-prefill chunk grid.  The chunk-grid alignment is
// what keeps the reused path bitwise equivalent to a full prefill.
#pragma once

#include "expert/expert_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace si {

struct PrefixQsaSnapshot {
    int64_t w2_kv_pos = -1;
    uint64_t idx_queries = 0;
    uint64_t idx_selected_cells_total = 0;
    uint64_t idx_pools_total = 0;
    uint64_t idx_pools_available_total = 0;
    uint64_t idx_dense_fast_queries = 0;
    uint64_t idx_sparse_select_queries = 0;
};

struct PrefixCheckpoint {
    uint64_t id = 0;             // unique registry id
    uint64_t token_hash = 0;     // hash of token prefix [0,pos)
    int kv_branch_id = 0;        // PageManager branch-table id (all layers)
    int pos = 0;
    uint64_t moe_mode_a_seq = 0;
    // Host copies of device-authoritative recurrent / PLE history state.
    std::vector<std::vector<uint8_t>> gdn_state;
    std::vector<std::vector<uint8_t>> gdn_conv;
    std::vector<uint8_t> ple_hist;
    // QSA indexer pooled-key prefix bytes, indexed by qsa layer ordinal.
    std::vector<std::vector<uint8_t>> idx_pools;
    std::vector<PrefixQsaSnapshot> qsa;
    ExpertCacheCheckpoint experts;
    // Host ModeAProbHost trailing aggregates at this chunk boundary
    // (chunk_cap > 32 host-prebound prefill path).
    int prob_n_layer = 0;
    int prob_n_exp = 0;
    std::vector<float> prob_prev2;
    std::vector<float> prob_prev1;
    std::vector<uint8_t> prob_has2;
    std::vector<uint8_t> prob_has1;
    // Device prefill_prob_state[n_layer][n_exp] snapshot (canonical tail
    // continuation reads it when no post-checkpoint chunk runs).
    std::vector<float> prob_state;

    size_t bytes() const;
};

// Inbox used to seed the next prefill call's ModeAProbHost after restore.
struct PrefixRestoreSeed {
    bool valid = false;
    int n_layer = 0;
    int n_exp = 0;
    std::vector<float> prev2;
    std::vector<float> prev1;
    std::vector<uint8_t> has2;
    std::vector<uint8_t> has1;
};

} // namespace si
