// Cross-request prefix reuse with a multi-branch prefix cache.
//
// Each cached checkpoint is a full state snapshot for one token prefix:
//   * KV pages are represented by a PageManager branch table (ref-counted
//     shared physical pages; branch refs pin them across session resets);
//   * QSA indexer pooled keys and GDN/PLE device state are copied to host RAM;
//   * ExpertCache residency/EMA and the Mode A prefill aggregates are saved.
// Branches keep token history + shared residual rows so different fork points
// can be restored later.  Restoring a different branch rebinds the active
// page table to the checkpoint's branch table (shared pages + COW on write)
// and re-seeds the private MTP cache from the restored residual prefix.
#include "core/qwen4_impl.hpp"

#include "mtp/qwen4_mtp_gpu.hpp"
#include "prefill/qwen4_prefill_util.hpp"
#include "runtime/qwen4_graph.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace si {

namespace {

int prefix_env_int(const char * name, int fallback) {
    const char * raw = std::getenv(name);
    if (!raw || !raw[0]) return fallback;
    char * end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') return fallback;
    return static_cast<int>(v);
}

bool prefix_env_disabled() {
    const char * raw = std::getenv("SI_PREFIX_CACHE");
    if (!raw || !raw[0]) return false;
    return std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 ||
           std::strcmp(raw, "off") == 0 || std::strcmp(raw, "no") == 0;
}

int prefix_log_level() {
    static const int lv = prefix_env_int("SI_PREFIX_LOG", 1);
    return lv;
}

void prefix_skip(const char * reason, int a = -1, int b = -1) {
    if (prefix_log_level() < 2) return;
    if (a >= 0 && b >= 0)
        std::fprintf(stderr, "[prefix] skip reason=%s a=%d b=%d\n", reason, a, b);
    else if (a >= 0)
        std::fprintf(stderr, "[prefix] skip reason=%s a=%d\n", reason, a);
    else
        std::fprintf(stderr, "[prefix] skip reason=%s\n", reason);
}

int prefix_stride(int chunk_tokens) {
    const int chunk = std::max(1, chunk_tokens);
    int stride = prefix_env_int("SI_PREFIX_CHECKPOINT_STRIDE", 1024);
    if (stride < chunk) stride = chunk;
    stride = (stride / chunk) * chunk;
    if (stride < chunk) stride = chunk;
    return stride;
}

int prefix_max_checkpoints() {
    const int v = prefix_env_int("SI_PREFIX_MAX_CHECKPOINTS", 160);
    return v > 0 ? v : 160;
}

size_t prefix_cache_max_bytes() {
    const long long mb = prefix_env_int("SI_PREFIX_CACHE_MAX_MB", 24576);
    if (mb <= 0) return 0;
    return static_cast<size_t>(mb) * 1024ULL * 1024ULL;
}

int prefix_max_branches() {
    const int v = prefix_env_int("SI_PREFIX_MAX_BRANCHES", 8);
    return v > 0 ? v : 8;
}

uint64_t prefix_token_hash(const std::vector<int> & tokens, int n) {
    uint64_t h = 1469598103934665603ULL;
    const int lim = std::min<int>(n, static_cast<int>(tokens.size()));
    for (int i = 0; i < lim; ++i) {
        h ^= static_cast<uint32_t>(tokens[static_cast<size_t>(i)]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(lim);
    h *= 1099511628211ULL;
    return h;
}

size_t prefix_common_prefix(const std::vector<int> & a,
                            const std::vector<int> & b) {
    const size_t nmax = std::min(a.size(), b.size());
    size_t common = 0;
    while (common < nmax && a[common] == b[common]) ++common;
    return common;
}

} // namespace

size_t PrefixCheckpoint::bytes() const {
    size_t n = 0;
    for (const auto & v : gdn_state) n += v.size();
    for (const auto & v : gdn_conv) n += v.size();
    n += ple_hist.size();
    for (const auto & v : idx_pools) n += v.size();
    n += qsa.size() * sizeof(PrefixQsaSnapshot);
    n += prob_prev2.size() * sizeof(float) + prob_prev1.size() * sizeof(float);
    n += prob_has2.size() + prob_has1.size();
    n += prob_state.size() * sizeof(float);
    n += experts.layers.size() * sizeof(ExpertLayerCheckpoint);
    for (const auto & l : experts.layers) {
        n += l.slots.size() * sizeof(ExpertSlotSnapshot);
        n += l.ema.size() * sizeof(float);
    }
    return n;
}

bool Qwen4Engine::Impl::prefix_cache_enabled() const {
    if (prefix_env_disabled()) return false;
    if (const char * mode = std::getenv("SI_MTP_GPU")) {
        if (std::string(mode) == "ab") return false;
    }
    if (dump_enabled || !device_activation_enabled()) return false;
    if (!use_gpu || !gpu || !chain || !runtime_ || !runtime_->sessions() ||
        !runtime_->experts() || runtime_->sessionId() < 0)
        return false;
    if (pfutil::env_chunk_tokens() <= 32) return false;
    return true;
}

void Qwen4Engine::Impl::prefix_cache_clear_active() {
    prefix_checkpoints.clear();
    prefix_seed = PrefixRestoreSeed{};
    prefix_seed_pending = false;
    prefix_last_reuse_tokens = 0;
    prefix_last_prefill_done = 0;
}

void Qwen4Engine::Impl::prefix_destroy_checkpoint(
        const std::shared_ptr<PrefixCheckpoint> & ck) {
    if (!ck || ck->kv_branch_id <= 0 || !runtime_) return;
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        PageManager * pm = runtime_->pageManagerForLayer(il);
        if (pm && pm->branchExists(ck->kv_branch_id))
            (void)pm->destroyBranch(ck->kv_branch_id);
    }
}

void Qwen4Engine::Impl::prefix_cache_clear() {
    for (auto & kv : prefix_registry)
        prefix_destroy_checkpoint(kv.second);
    prefix_registry.clear();
    prefix_branches.clear();
    prefix_checkpoints.clear();
    prefix_cache_bytes = 0;
    prefix_seed = PrefixRestoreSeed{};
    prefix_seed_pending = false;
    prefix_last_reuse_tokens = 0;
    prefix_last_prefill_done = 0;
}

void Qwen4Engine::Impl::prefix_collect_garbage() {
    for (auto it = prefix_registry.begin(); it != prefix_registry.end();) {
        if (it->second.use_count() <= 1) {
            const auto ck = it->second;
            const size_t b = ck->bytes();
            prefix_destroy_checkpoint(ck);
            prefix_cache_bytes = prefix_cache_bytes >= b ? prefix_cache_bytes - b : 0;
            it = prefix_registry.erase(it);
        } else {
            ++it;
        }
    }
}

void Qwen4Engine::Impl::prefix_prune_branches() {
    const int max_br = prefix_max_branches();
    while (!prefix_branches.empty() &&
           static_cast<int>(prefix_branches.size()) > max_br) {
        auto victim = prefix_branches.end();
        uint64_t oldest = UINT64_MAX;
        for (auto it = prefix_branches.begin(); it != prefix_branches.end(); ++it) {
            if (it->second->last_used < oldest) {
                oldest = it->second->last_used;
                victim = it;
            }
        }
        if (victim == prefix_branches.end()) break;
        prefix_branches.erase(victim);
    }
    prefix_collect_garbage();
}

void Qwen4Engine::Impl::prefix_gc_budget() {
    const int max_cp = prefix_max_checkpoints();
    const size_t max_bytes = prefix_cache_max_bytes();
    while (!prefix_registry.empty() &&
           (static_cast<int>(prefix_registry.size()) > max_cp ||
            (max_bytes > 0 && prefix_cache_bytes > max_bytes &&
             prefix_registry.size() > 1))) {
        auto victim = prefix_registry.end();
        int lowest_pos = INT32_MAX;
        for (auto it = prefix_registry.begin(); it != prefix_registry.end(); ++it) {
            if (it->second->pos < lowest_pos ||
                (it->second->pos == lowest_pos &&
                 (victim == prefix_registry.end() ||
                  it->first < victim->first))) {
                lowest_pos = it->second->pos;
                victim = it;
            }
        }
        if (victim == prefix_registry.end()) break;
        const auto ck = victim->second;
        const size_t b = ck->bytes();
        for (auto it = prefix_checkpoints.begin(); it != prefix_checkpoints.end();) {
            if (it->second == ck) it = prefix_checkpoints.erase(it);
            else ++it;
        }
        for (auto & brkv : prefix_branches) {
            auto & m = brkv.second->checkpoints;
            for (auto it = m.begin(); it != m.end();) {
                if (it->second == ck) it = m.erase(it);
                else ++it;
            }
        }
        prefix_registry.erase(victim);
        prefix_destroy_checkpoint(ck);
        prefix_cache_bytes = prefix_cache_bytes >= b ? prefix_cache_bytes - b : 0;
    }
    prefix_collect_garbage();
}

bool Qwen4Engine::Impl::prefix_archive_active_branch() {
    if (prefix_checkpoints.empty() || history.empty()) return false;
    if (history.size() != trunk_res_hist.size()) return false;
    auto br = std::make_shared<PrefixBranch>();
    br->id = prefix_next_branch_id++;
    br->tokens = history;
    br->residuals = trunk_res_hist;
    br->checkpoints = prefix_checkpoints;
    br->last_used = prefix_use_clock++;
    prefix_branches[br->id] = br;
    prefix_prune_branches();
    return true;
}

bool Qwen4Engine::Impl::prefix_capture_checkpoint(int position, const float * prev2,
                                                  const float * prev1,
                                                  const uint8_t * has2,
                                                  const uint8_t * has1, int n_layer,
                                                  int n_exp) {
    if (!prefix_cache_enabled() || !mtp.ok || !mtp_gpu) {
        prefix_skip("cap_gate", position);
        return false;
    }
    if (!prev2 || !prev1 || !has2 || !has1) {
        prefix_skip("cap_probptr", position);
        return false;
    }
    if (n_layer != cfg.n_layer || n_exp != cfg.n_experts) {
        prefix_skip("cap_dims", position);
        return false;
    }
    if (cfg.n_layer <= 0 || cfg.n_experts <= 0) {
        prefix_skip("cap_cfg", position);
        return false;
    }
    if (position <= 0 || static_cast<int>(history.size()) < position) {
        prefix_skip("cap_history", position, static_cast<int>(history.size()));
        return false;
    }
    auto * sessions = runtime_->sessions();
    const int sid = runtime_->sessionId();
    if (!sessions || sid < 0) return false;

    const uint64_t thash = prefix_token_hash(history, position);
    auto existing = prefix_checkpoints.find(position);
    if (existing != prefix_checkpoints.end() && existing->second &&
        existing->second->token_hash == thash) {
        if (prefix_log_level() >= 2)
            std::fprintf(stderr, "[prefix] capture skip existing pos=%d\n", position);
        return true;
    }

    if (!gpu_compute_sync(gpu)) {
        prefix_skip("cap_compute_sync", position);
        return false;
    }
    if (!gpu_copy_sync(gpu)) {
        prefix_skip("cap_copy_sync", position);
        return false;
    }
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        if (PageManager * pm = runtime_->pageManagerForLayer(il))
            (void)pm->pollCopies();
    }

    auto ck = std::make_shared<PrefixCheckpoint>();
    ck->id = prefix_next_checkpoint_id++;
    ck->token_hash = thash;
    ck->kv_branch_id = static_cast<int>(prefix_next_branch_table_id++);
    ck->pos = position;
    ck->moe_mode_a_seq = moe_mode_a_seq;
    const ModelLayout & layout = sessions->layout();

    ck->gdn_state.resize(gdn_states.size());
    ck->gdn_conv.resize(gdn_states.size());
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (!L.recr) continue;
        if (L.gdn_idx < 0 || L.gdn_idx >= static_cast<int>(gdn_states.size())) {
            prefix_skip("cap_gdn_idx", il);
            return false;
        }
        const LayerLayout * ll = layout.find(il);
        if (!ll) { prefix_skip("cap_gdn_layout", il); return false; }
        void * state = sessions->gdnStateDev(sid, il);
        void * conv = sessions->gdnConvDev(sid, il);
        if (!state || !conv) { prefix_skip("cap_gdn_dev", il); return false; }
        auto & sv = ck->gdn_state[static_cast<size_t>(L.gdn_idx)];
        auto & cv = ck->gdn_conv[static_cast<size_t>(L.gdn_idx)];
        sv.resize(ll->gdn_state_bytes);
        cv.resize(ll->gdn_conv_bytes);
        if (ll->gdn_state_bytes &&
            !gpu_d2h_sync(gpu, sv.data(), state, ll->gdn_state_bytes)) {
            prefix_skip("cap_gdn_state_d2h", il);
            return false;
        }
        if (ll->gdn_conv_bytes &&
            !gpu_d2h_sync(gpu, cv.data(), conv, ll->gdn_conv_bytes)) {
            prefix_skip("cap_gdn_conv_d2h", il);
            return false;
        }
    }

    if (layout.ple.enabled && layout.ple.bytes > 0) {
        void * hist = sessions->pleHistoryDev(sid);
        if (!hist) return false;
        ck->ple_hist.resize(layout.ple.bytes);
        if (!gpu_d2h_sync(gpu, ck->ple_hist.data(), hist, layout.ple.bytes))
            return false;
    }

    ck->qsa.resize(qsa_states.size());
    ck->idx_pools.resize(qsa_states.size());
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        const LayerLayout * ll = layout.find(il);
        if (!ll) return false;
        const int qidx = L.qsa_idx;
        if (qidx < 0 || qidx >= static_cast<int>(qsa_states.size())) return false;
        QsaState & q = qsa_states[static_cast<size_t>(qidx)];
        PrefixQsaSnapshot & s = ck->qsa[static_cast<size_t>(qidx)];
        s.w2_kv_pos = q.w2_kv_pos;
        s.idx_queries = q.idx_queries;
        s.idx_selected_cells_total = q.idx_selected_cells_total;
        s.idx_pools_total = q.idx_pools_total;
        s.idx_pools_available_total = q.idx_pools_available_total;
        s.idx_dense_fast_queries = q.idx_dense_fast_queries;
        s.idx_sparse_select_queries = q.idx_sparse_select_queries;
        if (ll->indexer_pool_bytes > 0) {
            const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
            if (kp <= 0 || (position % kp) != 0) {
                prefix_skip("cap_pos_kp", position, kp);
                return false;
            }
            const int idim = cfg.indexer_head_dim;
            const int n_pools = position / kp;
            const size_t bytes = static_cast<size_t>(n_pools) *
                                 static_cast<size_t>(idim) * sizeof(float);
            auto & pv = ck->idx_pools[static_cast<size_t>(qidx)];
            pv.resize(bytes);
            if (bytes > 0) {
                void * pools = sessions->qsaIndexerPoolsDev(sid, il);
                if (!pools) { prefix_skip("cap_idx_pools_null", il); return false; }
                if (!gpu_d2h_sync(gpu, pv.data(), pools, bytes)) {
                    prefix_skip("cap_idx_pools_d2h", il);
                    return false;
                }
            }
        }
    }

    if (!runtime_->experts()->captureCheckpoint(ck->experts)) {
        prefix_skip("cap_experts", position);
        return false;
    }

    const size_t prob_floats = static_cast<size_t>(n_layer) * static_cast<size_t>(n_exp);
    ck->prob_n_layer = n_layer;
    ck->prob_n_exp = n_exp;
    ck->prob_prev2.assign(prev2, prev2 + prob_floats);
    ck->prob_prev1.assign(prev1, prev1 + prob_floats);
    ck->prob_has2.assign(has2, has2 + static_cast<size_t>(n_layer));
    ck->prob_has1.assign(has1, has1 + static_cast<size_t>(n_layer));
    if (static_cast<int>(prefill_prob_state.size()) != n_layer) {
        prefix_skip("cap_prob_state_size", position);
        return false;
    }
    ck->prob_state.assign(prob_floats, 0.0f);
    for (int il = 0; il < n_layer; ++il) {
        if (!prefill_prob_state[static_cast<size_t>(il)]) {
            prefix_skip("cap_prob_state_null", il);
            return false;
        }
        if (!gpu_d2h_sync(gpu,
                          ck->prob_state.data() +
                              static_cast<size_t>(il) * static_cast<size_t>(n_exp),
                          prefill_prob_state[static_cast<size_t>(il)],
                          static_cast<size_t>(n_exp) * sizeof(float)))
            return false;
    }

    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        PageManager * pm = runtime_->pageManagerForLayer(il);
        if (!pm) {
            prefix_skip("cap_no_pm", il);
            prefix_destroy_checkpoint(ck);
            return false;
        }
        if (!pm->createBranch(ck->kv_branch_id, sid, position)) {
            prefix_skip("cap_create_branch", il, position);
            prefix_destroy_checkpoint(ck);
            return false;
        }
    }

    const size_t ck_bytes = ck->bytes();
    prefix_registry[ck->id] = ck;
    prefix_cache_bytes += ck_bytes;
    prefix_checkpoints[position] = ck;
    prefix_gc_budget();
    if (prefix_log_level() >= 2)
        std::fprintf(stderr,
                     "[prefix] capture pos=%d ckpt_mb=%.1f cache_mb=%.1f "
                     "branches=%zu\n",
                     position, static_cast<double>(ck_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(prefix_cache_bytes) / (1024.0 * 1024.0),
                     prefix_branches.size());
    return true;
}

void Qwen4Engine::Impl::prefix_maybe_capture(int position, bool full_chunk,
                                             const float * prev2, const float * prev1,
                                             const uint8_t * has2,
                                             const uint8_t * has1, int n_layer,
                                             int n_exp) {
    if (!full_chunk || !prefix_cache_enabled() || !prefill_capture_residuals) {
        if (prefix_log_level() >= 2)
            prefix_skip("maybe_cond", position, full_chunk ? 1 : 0);
        return;
    }
    if (!mtp.ok || !mtp_gpu) { prefix_skip("maybe_mtp", position); return; }
    const int chunk = pfutil::env_chunk_tokens();
    const int stride = prefix_stride(chunk);
    if (prefill_warm < 0 || position < prefill_warm) {
        prefix_skip("maybe_warm", position);
        return;
    }
    if (((position - prefill_warm) % stride) != 0) return;
    (void)prefix_capture_checkpoint(position, prev2, prev1, has2, has1, n_layer,
                                    n_exp);
}

bool Qwen4Engine::Impl::prefix_restore_checkpoint(const PrefixCheckpoint & ck,
                                                  bool branch_switch) {
    if (!prefix_cache_enabled()) return false;
    if (!mtp.ok || !mtp_gpu || !mtp_gpu->sessionValid()) return false;
    if (ck.pos <= 0) return false;
    if (static_cast<int>(history.size()) < ck.pos ||
        static_cast<int>(trunk_res_hist.size()) < ck.pos)
        return false;
    auto * sessions = runtime_->sessions();
    const int sid = runtime_->sessionId();
    if (!sessions || sid < 0) return false;

    const auto tp0 = std::chrono::steady_clock::now();
    auto tms = [&]() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - tp0).count();
    };
    qwen4_graph_reset(*this);
    if (!gpu_compute_sync(gpu)) return false;
    if (!gpu_copy_sync(gpu)) return false;
    const double t_sync = tms();
    pending_mode_a_k = 0;
    pending_mode_a_layer = 0;

    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        PageManager * pm = runtime_->pageManagerForLayer(il);
        if (!pm) return false;
        if (branch_switch) {
            if (!pm->branchExists(ck.kv_branch_id)) return false;
            if (!pm->restoreBranch(sid, ck.kv_branch_id, ck.pos)) return false;
            PageTable * tbl = pm->table(sid);
            if (!tbl) return false;
            tbl->tokens_valid = ck.pos;
            continue;
        }
        if (!pm->truncate(sid, ck.pos)) return false;
        PageTable * tbl = pm->table(sid);
        if (!tbl) return false;
        const int pt = pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
        const int pages = (ck.pos + pt - 1) / pt;
        std::vector<int> missing;
        for (int lp = 0; lp < pages; ++lp)
            if (pm->physicalPage(sid, lp) < 0) missing.push_back(lp);
        if (!missing.empty()) {
            auto ops = pm->prefetchPlan(sid, missing);
            if (ops.empty()) return false;
            auto executed = pm->applyCopies(std::move(ops));
            (void)executed;
            if (!pm->waitCopies()) return false;
            for (int lp = 0; lp < pages; ++lp)
                if (pm->physicalPage(sid, lp) < 0) return false;
        }
        tbl->tokens_valid = ck.pos;
    }

    const double t_pages = tms();
    const ModelLayout & layout = sessions->layout();
    if (ck.gdn_state.size() != gdn_states.size() ||
        ck.gdn_conv.size() != gdn_states.size())
        return false;
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (!L.recr) continue;
        if (L.gdn_idx < 0 || L.gdn_idx >= static_cast<int>(gdn_states.size()))
            return false;
        const LayerLayout * ll = layout.find(il);
        if (!ll) return false;
        void * state = sessions->gdnStateDev(sid, il);
        void * conv = sessions->gdnConvDev(sid, il);
        if (!state || !conv) return false;
        const auto & sv = ck.gdn_state[static_cast<size_t>(L.gdn_idx)];
        const auto & cv = ck.gdn_conv[static_cast<size_t>(L.gdn_idx)];
        if (sv.size() != ll->gdn_state_bytes || cv.size() != ll->gdn_conv_bytes)
            return false;
        if (ll->gdn_state_bytes &&
            !gpu_h2d_sync(gpu, state, sv.data(), ll->gdn_state_bytes))
            return false;
        if (ll->gdn_conv_bytes &&
            !gpu_h2d_sync(gpu, conv, cv.data(), ll->gdn_conv_bytes))
            return false;
    }

    if (layout.ple.enabled && layout.ple.bytes > 0) {
        if (ck.ple_hist.size() != layout.ple.bytes) return false;
        void * hist = sessions->pleHistoryDev(sid);
        if (!hist) return false;
        if (!gpu_h2d_sync(gpu, hist, ck.ple_hist.data(), layout.ple.bytes))
            return false;
    }

    if (ck.qsa.size() != qsa_states.size()) return false;
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        const LayerLayout * ll = layout.find(il);
        if (!ll) return false;
        const int qidx = L.qsa_idx;
        if (qidx < 0 || qidx >= static_cast<int>(qsa_states.size())) return false;
        if (ll->indexer_pool_bytes > 0) {
            const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
            if (kp <= 0 || (ck.pos % kp) != 0) return false;
            const int idim = cfg.indexer_head_dim;
            const size_t bytes = static_cast<size_t>(ck.pos / kp) *
                                 static_cast<size_t>(idim) * sizeof(float);
            if (qidx >= static_cast<int>(ck.idx_pools.size())) return false;
            const auto & pv = ck.idx_pools[static_cast<size_t>(qidx)];
            if (pv.size() != bytes) return false;
            if (bytes > 0) {
                void * pools = sessions->qsaIndexerPoolsDev(sid, il);
                if (!pools) return false;
                if (!gpu_h2d_sync(gpu, pools, pv.data(), bytes)) return false;
            }
        }
    }
    const double t_gdn = tms();

    for (size_t i = 0; i < qsa_states.size(); ++i) {
        QsaState & q = qsa_states[i];
        q.k_cache.clear();
        q.v_cache.clear();
        q.idx_raw.clear();
        q.idx_pools.clear();
        q.w2_kv_pos = ck.pos;
        const PrefixQsaSnapshot & s = ck.qsa[i];
        q.idx_queries = s.idx_queries;
        q.idx_selected_cells_total = s.idx_selected_cells_total;
        q.idx_pools_total = s.idx_pools_total;
        q.idx_pools_available_total = s.idx_pools_available_total;
        q.idx_dense_fast_queries = s.idx_dense_fast_queries;
        q.idx_sparse_select_queries = s.idx_sparse_select_queries;
    }

    if (!runtime_->experts()->restoreCheckpoint(ck.experts)) return false;
    const double t_experts = tms();

    if (prefill_prob_state.empty() && !ensure_prefill_prob_state()) return false;
    if (static_cast<int>(prefill_prob_state.size()) != cfg.n_layer) return false;
    if (ck.prob_state.size() !=
        static_cast<size_t>(cfg.n_layer) * static_cast<size_t>(cfg.n_experts))
        return false;
    for (int il = 0; il < cfg.n_layer; ++il) {
        float * dst = prefill_prob_state[static_cast<size_t>(il)];
        if (!dst) return false;
        if (!gpu_h2d_sync(gpu, dst,
                          ck.prob_state.data() +
                              static_cast<size_t>(il) * static_cast<size_t>(cfg.n_experts),
                          static_cast<size_t>(cfg.n_experts) * sizeof(float)))
            return false;
    }

    moe_mode_a_seq = ck.moe_mode_a_seq;
    history.resize(static_cast<size_t>(ck.pos));
    trunk_res_hist.resize(static_cast<size_t>(ck.pos));
    pos = ck.pos;
    logits.clear();
    prefill_n_prompt = 0;
    prefill_chunk = 0;
    prefill_warm = 0;
    if (SessionState * st = sessions->get(sid)) {
        st->pos = ck.pos;
        st->token_history.assign(history.begin(), history.end());
    }

    const double t_probs = tms();
    if (branch_switch) {
        mtp_gpu->truncate_to(0);
        mtp_pos = 0;
        mtp_qsa = QsaState{};
        mtp_h.clear();
        mtp_logits.clear();
    }
    (void)mtp_seed_to(ck.pos);
    if (mtp_pos != ck.pos) return false;

    prefix_seed = PrefixRestoreSeed{};
    prefix_seed.valid = (ck.prob_n_layer == cfg.n_layer &&
                         ck.prob_n_exp == cfg.n_experts &&
                         ck.prob_prev2.size() ==
                             static_cast<size_t>(cfg.n_layer) * cfg.n_experts &&
                         ck.prob_prev1.size() ==
                             static_cast<size_t>(cfg.n_layer) * cfg.n_experts &&
                         ck.prob_has2.size() == static_cast<size_t>(cfg.n_layer) &&
                         ck.prob_has1.size() == static_cast<size_t>(cfg.n_layer));
    if (!prefix_seed.valid) return false;
    prefix_seed.n_layer = ck.prob_n_layer;
    prefix_seed.n_exp = ck.prob_n_exp;
    prefix_seed.prev2 = ck.prob_prev2;
    prefix_seed.prev1 = ck.prob_prev1;
    prefix_seed.has2 = ck.prob_has2;
    prefix_seed.has1 = ck.prob_has1;
    prefix_seed_pending = true;
    if (prefix_log_level() >= 2)
        std::fprintf(stderr,
                     "[prefix] restore phases ms sync=%.1f pages=%.1f gdn=%.1f "
                     "experts=%.1f probs=%.1f mtp=%.1f branch=%d\n",
                     t_sync, t_pages - t_sync, t_gdn - t_pages,
                     t_experts - t_gdn, t_probs - t_experts, tms() - t_probs,
                     branch_switch ? 1 : 0);
    return true;
}

bool Qwen4Engine::Impl::prefix_prepare_request(const std::vector<int> & prompt_ids,
                                               bool for_mtp) {
    if (!for_mtp || !prefix_cache_enabled()) { prefix_skip("gate"); return false; }
    if (!mtp.ok || !mtp_gpu || !mtp_gpu->sessionValid()) {
        prefix_skip("mtp_gate");
        return false;
    }
    if (prompt_ids.size() < 64) {
        prefix_skip("prompt_short", static_cast<int>(prompt_ids.size()));
        return false;
    }

    struct Candidate {
        bool active = true;
        std::shared_ptr<PrefixBranch> branch;
        int common = 0;
        int ckpt_pos = 0;
        std::shared_ptr<PrefixCheckpoint> ck;
    };
    Candidate best;
    best.ckpt_pos = 0;

    auto consider = [&](const std::vector<int> & tokens,
                        const std::vector<ResidualRow> & residuals,
                        const std::map<int, std::shared_ptr<PrefixCheckpoint>> & cps,
                        bool active, const std::shared_ptr<PrefixBranch> & br) {
        if (cps.empty() || tokens.empty()) return;
        const int common = static_cast<int>(prefix_common_prefix(tokens, prompt_ids));
        if (common < 64) return;
        const int upper = static_cast<int>(std::min<size_t>(
            static_cast<size_t>(common), prompt_ids.size() - 1));
        auto it = cps.upper_bound(upper);
        while (it != cps.begin()) {
            --it;
            const int pos = it->first;
            if (pos <= 0 || pos > upper || !it->second) continue;
            if (static_cast<int>(tokens.size()) < pos) continue;
            if (static_cast<int>(residuals.size()) < pos) continue;
            // A branch's checkpoint map can retain entries from another fork
            // (copied on branch switch); only a checkpoint whose token prefix
            // hash matches this branch's history is valid for it.
            if (prefix_token_hash(tokens, pos) != it->second->token_hash)
                continue;
            if (pos > best.ckpt_pos ||
                (pos == best.ckpt_pos && active && !best.active)) {
                best.active = active;
                best.branch = br;
                best.common = common;
                best.ckpt_pos = pos;
                best.ck = it->second;
            }
            break;
        }
    };

    consider(history, trunk_res_hist, prefix_checkpoints, true, nullptr);
    for (auto & kv : prefix_branches) {
        if (kv.second->tokens.size() != kv.second->residuals.size()) continue;
        consider(kv.second->tokens, kv.second->residuals, kv.second->checkpoints,
                 false, kv.second);
    }

    if (!best.ck) {
        if (prefix_log_level() >= 2) {
            int active_ck = prefix_checkpoints.empty() ? 0 : 1;
            prefix_skip("no_candidate", active_ck,
                        static_cast<int>(prefix_branches.size()));
        }
        return false;
    }

    const bool branch_switch = !best.active;
    if (branch_switch && best.branch) best.branch->last_used = prefix_use_clock++;
    // Preserve the old live branch before the active state is overwritten.
    if (!prefix_checkpoints.empty()) (void)prefix_archive_active_branch();
    if (branch_switch) {
        if (!best.branch) return false;
        if (best.branch->tokens.size() != best.branch->residuals.size())
            return false;
        history = best.branch->tokens;
        trunk_res_hist = best.branch->residuals;
        prefix_checkpoints = best.branch->checkpoints;
    }

    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    try {
        ok = prefix_restore_checkpoint(*best.ck, branch_switch);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[prefix] restore failed at pos=%d: %s\n",
                     best.ckpt_pos, ex.what());
        ok = false;
    } catch (...) {
        std::fprintf(stderr, "[prefix] restore failed at pos=%d: unknown\n",
                     best.ckpt_pos);
        ok = false;
    }
    if (!ok) {
        prefix_cache_clear_active();
        history.clear();
        trunk_res_hist.clear();
        return false;
    }
    prefix_last_reuse_tokens = best.common;
    prefix_last_prefill_done = best.ckpt_pos;
    if (prefix_log_level() >= 1) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        std::fprintf(stderr,
                     "[prefix] reuse common=%d ckpt=%d recompute=%d total=%zu "
                     "restore_ms=%.1f cache_mb=%.1f branch_switch=%d branches=%zu\n",
                     best.common, best.ckpt_pos, best.common - best.ckpt_pos,
                     prompt_ids.size(), ms,
                     static_cast<double>(prefix_cache_bytes) / (1024.0 * 1024.0),
                     branch_switch ? 1 : 0, prefix_branches.size());
    }
    return true;
}

void Qwen4Engine::Impl::prefix_reset_for_fresh_request() {
    (void)prefix_archive_active_branch();
    if (runtime_ && runtime_->experts())
        runtime_->experts()->resetForNewGeneration();
    reset_state();
    if (runtime_ && runtime_->sessions() && runtime_->sessionId() >= 0)
        runtime_->sessions()->resetSession(runtime_->sessionId());
    prefix_collect_garbage();
}

} // namespace si
