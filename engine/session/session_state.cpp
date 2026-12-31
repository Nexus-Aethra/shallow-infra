// W4 SessionManager lifecycle, layout-driven state skeleton and accessors.
// Device allocation / tentative transactions live in session_state_alloc.cpp.
#include "session/session_state.hpp"

#include <stdexcept>

namespace si {

// ---------------------------------------------------------------------------
// SessionState lookups
// ---------------------------------------------------------------------------
QsaLayerState * SessionState::qsaForLayer(int trunk_layer) {
    for (auto & q : qsa)
        if (q.layer_index == trunk_layer) return &q;
    return nullptr;
}
const QsaLayerState * SessionState::qsaForLayer(int trunk_layer) const {
    for (const auto & q : qsa)
        if (q.layer_index == trunk_layer) return &q;
    return nullptr;
}
GdnLayerState * SessionState::gdnForLayer(int trunk_layer) {
    for (auto & g : gdn)
        if (g.layer_index == trunk_layer) return &g;
    return nullptr;
}
const GdnLayerState * SessionState::gdnForLayer(int trunk_layer) const {
    for (const auto & g : gdn)
        if (g.layer_index == trunk_layer) return &g;
    return nullptr;
}
MtpDraftState * SessionState::mtpBlock(int block_index) {
    for (auto & m : mtp)
        if (m.block_index == block_index) return &m;
    return nullptr;
}
const MtpDraftState * SessionState::mtpBlock(int block_index) const {
    for (const auto & m : mtp)
        if (m.block_index == block_index) return &m;
    return nullptr;
}

void SessionState::appendToken(int token_id) {
    ++pos;
    token_history.push_back(token_id);
}

void SessionState::resetPositionAndHistory() {
    pos = 0;
    token_history.clear();
}

// ---------------------------------------------------------------------------
// SessionManager construction
// ---------------------------------------------------------------------------
SessionManager::SessionManager(const ModelSpec & spec, GpuHandle * gpu,
                               SessionManagerConfig cfg, mem::VramManager * vram)
    : cfg_(std::move(cfg)),
      be_(make_default_copy_backend(gpu)),
      broker_(vram, be_.get()),
      host_backing_(std::make_unique<VramHostBacking>(vram, be_.get())) {
    init(spec);
}

SessionManager::SessionManager(const ModelSpec & spec,
                               std::shared_ptr<ICopyBackend> shared_backend,
                               SessionManagerConfig cfg, mem::VramManager * vram)
    : cfg_(std::move(cfg)),
      be_(std::move(shared_backend)),
      broker_(vram, be_.get()),
      host_backing_(std::make_unique<VramHostBacking>(vram, be_.get())) {
    if (!be_) throw std::invalid_argument("SessionManager: null shared backend");
    init(spec);
}

void SessionManager::init(const ModelSpec & spec) {
    std::string err;
    layout_ = buildModelLayout(spec, cfg_.max_positions, &err);
    if (!err.empty()) throw std::runtime_error("SessionManager: " + err);

    // Optional indexer pool capacity override (e.g. bounded ring for long
    // contexts); recompute the derived byte sizes.
    if (cfg_.indexer_pool_capacity_override > 0) {
        const int cap = cfg_.indexer_pool_capacity_override;
        for (LayerLayout & l : layout_.layers) {
            if (l.indexer_pool_capacity <= 0) continue;
            const int dim = l.attn.indexer_head_dim;
            l.indexer_pool_capacity = cap;
            l.indexer_pool_bytes =
                static_cast<size_t>(dim) * static_cast<size_t>(cap) * sizeof(float);
            l.indexer_total_bytes = l.indexer_raw_tail_bytes + l.indexer_pool_bytes;
        }
        if (layout_.mtp.enabled && layout_.mtp.indexer_pool_capacity > 0) {
            const int dim = layout_.mtp.attn.indexer_head_dim;
            layout_.mtp.indexer_pool_capacity = cap;
            layout_.mtp.indexer_pool_bytes =
                static_cast<size_t>(dim) * static_cast<size_t>(cap) * sizeof(float);
            layout_.mtp.indexer_total_bytes =
                layout_.mtp.indexer_raw_tail_bytes + layout_.mtp.indexer_pool_bytes;
        }
    }
    if (cfg_.res_hist_capacity > 0 && layout_.mtp.enabled) {
        layout_.mtp.res_hist_capacity = cfg_.res_hist_capacity;
        layout_.mtp.res_hist_bytes =
            layout_.mtp.res_hist_row_bytes *
            static_cast<size_t>(layout_.mtp.res_hist_capacity);
    }

    for (int ord = 0; ord < static_cast<int>(layout_.attention_layers.size()); ++ord)
        layer_to_ordinal_[layout_.attention_layers[static_cast<size_t>(ord)]] = ord;
    pm_by_ordinal_.assign(layout_.attention_layers.size(), nullptr);
    sessions_.resize(static_cast<size_t>(cfg_.max_sessions));
    active_.assign(static_cast<size_t>(cfg_.max_sessions), false);
}

SessionManager::~SessionManager() {
    for (int id = 0; id < capacity(); ++id)
        if (active_[static_cast<size_t>(id)]) destroySession(id);
}

void SessionManager::buildStateSkeleton(SessionState & st) {
    st.layout_ = &layout_;
    st.qsa.clear();
    st.gdn.clear();
    st.mtp.clear();
    st.ple.reset();

    for (const LayerLayout & L : layout_.layers) {
        if (L.is_attention) {
            QsaLayerState q;
            q.layer_index = L.layer_index;
            q.attention_ordinal = layer_to_ordinal_.at(L.layer_index);
            q.idx_raw_bytes = L.indexer_raw_tail_bytes;
            q.idx_pools_bytes = L.indexer_pool_bytes;
            st.qsa.push_back(std::move(q));
        } else if (L.is_recurrent) {
            GdnLayerState g;
            g.layer_index = L.layer_index;
            g.state_bytes = L.gdn_state_bytes;
            g.conv_bytes = L.gdn_conv_bytes;
            st.gdn.push_back(std::move(g));
        }
    }

    if (layout_.ple.enabled) {
        auto p = std::make_unique<PleState>();
        p->rows = layout_.ple.hist_rows;
        p->cols = layout_.ple.hist_cols;
        p->bytes = layout_.ple.bytes;
        st.ple = std::move(p);
    }

    if (layout_.mtp.enabled) {
        for (int b = 0; b < layout_.mtp.n_blocks; ++b) {
            MtpDraftState m;
            m.block_index = b;
            m.layer_index = layout_.mtp.first_block + b;
            m.idx_raw_bytes = layout_.mtp.indexer_raw_tail_bytes;
            m.idx_pools_bytes = layout_.mtp.indexer_pool_bytes;
            m.h_next_bytes = layout_.mtp.h_next_bytes;
            m.res_hist_bytes = layout_.mtp.res_hist_bytes;
            m.res_hist_capacity = layout_.mtp.res_hist_capacity;
            st.mtp.push_back(std::move(m));
        }
    }
}

void SessionManager::bindTables(SessionState & st) {
    for (QsaLayerState & q : st.qsa) {
        if (q.attention_ordinal < 0 ||
            q.attention_ordinal >= static_cast<int>(pm_by_ordinal_.size())) {
            q.table = nullptr;
            continue;
        }
        PageManager * pm = pm_by_ordinal_[static_cast<size_t>(q.attention_ordinal)];
        if (!pm) {
            q.table = nullptr;
            continue;
        }
        pm->createTable(st.id); // idempotent
        q.table = pm->table(st.id);
    }
}

// ---------------------------------------------------------------------------
// PageManager attachment
// ---------------------------------------------------------------------------
bool SessionManager::attachPageManager(int attention_ordinal, PageManager * pm) {
    if (attention_ordinal < 0 ||
        attention_ordinal >= static_cast<int>(pm_by_ordinal_.size()))
        return false;
    pm_by_ordinal_[static_cast<size_t>(attention_ordinal)] = pm;
    for (int id = 0; id < capacity(); ++id) {
        if (!active_[static_cast<size_t>(id)]) continue;
        SessionState & st = *sessions_[static_cast<size_t>(id)];
        if (auto * q = st.qsaForLayer(layout_.attention_layers[
                static_cast<size_t>(attention_ordinal)])) {
            pm->createTable(id);
            q->table = pm->table(id);
        }
    }
    return true;
}

bool SessionManager::attachPageManagerForLayer(int trunk_layer, PageManager * pm) {
    auto it = layer_to_ordinal_.find(trunk_layer);
    if (it == layer_to_ordinal_.end()) return false;
    return attachPageManager(it->second, pm);
}

PageManager * SessionManager::pageManagerForLayer(int trunk_layer) {
    auto it = layer_to_ordinal_.find(trunk_layer);
    if (it == layer_to_ordinal_.end()) return nullptr;
    return pm_by_ordinal_[static_cast<size_t>(it->second)];
}

int SessionManager::attachedPageManagerCount() const {
    int n = 0;
    for (PageManager * pm : pm_by_ordinal_)
        if (pm) ++n;
    return n;
}

// ---------------------------------------------------------------------------
// Session lifecycle
// ---------------------------------------------------------------------------
int SessionManager::createSession() {
    int id = -1;
    for (int i = 0; i < capacity(); ++i)
        if (!active_[static_cast<size_t>(i)]) { id = i; break; }
    if (id < 0) return -1;
    auto st = std::make_unique<SessionState>();
    st->id = id;
    st->slot = id;
    buildStateSkeleton(*st);
    bindTables(*st);
    if (cfg_.allocate_device_on_create && !allocOne(*st)) return -1;
    sessions_[static_cast<size_t>(id)] = std::move(st);
    active_[static_cast<size_t>(id)] = true;
    return id;
}

bool SessionManager::resetSession(int id) {
    SessionState * st = get(id);
    if (!st) return false;
    if (st->snapshot_) rollbackTentative(id);

    st->resetPositionAndHistory();
    for (QsaLayerState & q : st->qsa) {
        q.pools_written = 0;
        q.raw_cells_written = 0;
        q.idx_queries = q.idx_selected_cells = q.idx_pools_total = 0;
    }
    for (MtpDraftState & m : st->mtp) {
        m.draft_pos = 0;
        m.pools_written = m.raw_cells_written = 0;
        m.idx_queries = m.idx_selected_cells = m.idx_pools_total = 0;
        m.res_hist_head = m.res_hist_count = 0;
    }
    if (st->device_allocated) {
        for (QsaLayerState & q : st->qsa) {
            zeroBuffer(q.idx_raw_dev, q.idx_raw_bytes);
            zeroBuffer(q.idx_pools_dev, q.idx_pools_bytes);
        }
        for (GdnLayerState & g : st->gdn) {
            zeroBuffer(g.state_dev, g.state_bytes);
            zeroBuffer(g.conv_dev, g.conv_bytes);
        }
        if (st->ple) zeroBuffer(st->ple->hist_dev, st->ple->bytes);
        for (MtpDraftState & m : st->mtp) {
            zeroBuffer(m.idx_raw_dev, m.idx_raw_bytes);
            zeroBuffer(m.idx_pools_dev, m.idx_pools_bytes);
            zeroBuffer(m.h_next_dev, m.h_next_bytes);
            zeroBuffer(m.res_hist_dev, m.res_hist_bytes);
        }
    }
    // Fresh page tables: drop all mappings and recreate empty tables.
    for (int ord = 0; ord < static_cast<int>(pm_by_ordinal_.size()); ++ord) {
        PageManager * pm = pm_by_ordinal_[static_cast<size_t>(ord)];
        if (!pm) continue;
        pm->destroyTable(id);
        pm->createTable(id);
    }
    bindTables(*st);
    return true;
}

bool SessionManager::destroySession(int id) {
    SessionState * st = get(id);
    if (!st) return false;
    if (st->snapshot_) rollbackTentative(id);
    freeOne(*st);
    for (PageManager * pm : pm_by_ordinal_)
        if (pm) pm->destroyTable(id);
    active_[static_cast<size_t>(id)] = false;
    sessions_[static_cast<size_t>(id)].reset();
    return true;
}

SessionState * SessionManager::get(int id) {
    if (id < 0 || id >= capacity() || !active_[static_cast<size_t>(id)]) return nullptr;
    return sessions_[static_cast<size_t>(id)].get();
}

const SessionState * SessionManager::get(int id) const {
    if (id < 0 || id >= capacity() || !active_[static_cast<size_t>(id)]) return nullptr;
    return sessions_[static_cast<size_t>(id)].get();
}

std::vector<int> SessionManager::activeIds() const {
    std::vector<int> out;
    for (int i = 0; i < capacity(); ++i)
        if (active_[static_cast<size_t>(i)]) out.push_back(i);
    return out;
}

int SessionManager::activeCount() const {
    int n = 0;
    for (bool a : active_) if (a) ++n;
    return n;
}

} // namespace si
