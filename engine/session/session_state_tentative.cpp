// W4 SessionManager MTP verify transactions: device-shadow COW for mutable
// state buffers, commit/rollback through the VramManager SpeculativeState
// state machine, plus attached PageManager COW transactions.
//
// Split from session_state_alloc.cpp to keep allocation/spill and tentative
// transaction responsibilities in separate translation units.
#include "session/session_state.hpp"

#include "session/vram_pool_names.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace si {

// ---------------------------------------------------------------------------
// Tentative / rollback transactions
// ---------------------------------------------------------------------------
namespace {

// Collect every mutable device buffer owned by the session.
std::vector<std::pair<void *, size_t>> collectBuffers(const SessionState & st) {
    std::vector<std::pair<void *, size_t>> out;
    for (const QsaLayerState & q : st.qsa) {
        if (q.idx_raw_dev && q.idx_raw_bytes) out.emplace_back(q.idx_raw_dev, q.idx_raw_bytes);
        if (q.idx_pools_dev && q.idx_pools_bytes) out.emplace_back(q.idx_pools_dev, q.idx_pools_bytes);
    }
    for (const GdnLayerState & g : st.gdn) {
        if (g.state_dev && g.state_bytes) out.emplace_back(g.state_dev, g.state_bytes);
        if (g.conv_dev && g.conv_bytes) out.emplace_back(g.conv_dev, g.conv_bytes);
    }
    if (st.ple && st.ple->hist_dev && st.ple->bytes)
        out.emplace_back(st.ple->hist_dev, st.ple->bytes);
    for (const MtpDraftState & m : st.mtp) {
        if (m.idx_raw_dev && m.idx_raw_bytes) out.emplace_back(m.idx_raw_dev, m.idx_raw_bytes);
        if (m.idx_pools_dev && m.idx_pools_bytes) out.emplace_back(m.idx_pools_dev, m.idx_pools_bytes);
        if (m.h_next_dev && m.h_next_bytes) out.emplace_back(m.h_next_dev, m.h_next_bytes);
        if (m.res_hist_dev && m.res_hist_bytes) out.emplace_back(m.res_hist_dev, m.res_hist_bytes);
    }
    return out;
}

} // namespace

bool SessionManager::beginTentative(int id) {
    SessionState * st = get(id);
    if (!st || st->snapshot_) return false;

    auto snap = std::make_unique<SessionState::Snapshot>();
    snap->pos = st->pos;
    snap->token_history = st->token_history;
    snap->qsa_pools.reserve(st->qsa.size());
    snap->qsa_raw.reserve(st->qsa.size());
    snap->qsa_queries.reserve(st->qsa.size());
    snap->qsa_selected.reserve(st->qsa.size());
    snap->qsa_pools_total.reserve(st->qsa.size());
    for (const QsaLayerState & q : st->qsa) {
        snap->qsa_pools.push_back(q.pools_written);
        snap->qsa_raw.push_back(q.raw_cells_written);
        snap->qsa_queries.push_back(q.idx_queries);
        snap->qsa_selected.push_back(q.idx_selected_cells);
        snap->qsa_pools_total.push_back(q.idx_pools_total);
    }
    snap->mtp_pos.reserve(st->mtp.size());
    snap->mtp_pools.reserve(st->mtp.size());
    snap->mtp_raw.reserve(st->mtp.size());
    snap->mtp_queries.reserve(st->mtp.size());
    snap->mtp_selected.reserve(st->mtp.size());
    snap->mtp_pools_total.reserve(st->mtp.size());
    snap->mtp_res_head.reserve(st->mtp.size());
    snap->mtp_res_count.reserve(st->mtp.size());
    for (const MtpDraftState & m : st->mtp) {
        snap->mtp_pos.push_back(m.draft_pos);
        snap->mtp_pools.push_back(m.pools_written);
        snap->mtp_raw.push_back(m.raw_cells_written);
        snap->mtp_queries.push_back(m.idx_queries);
        snap->mtp_selected.push_back(m.idx_selected_cells);
        snap->mtp_pools_total.push_back(m.idx_pools_total);
        snap->mtp_res_head.push_back(m.res_hist_head);
        snap->mtp_res_count.push_back(m.res_hist_count);
    }

    // Page-table COW transaction on every attached layer manager.
    for (PageManager * pm : pm_by_ordinal_)
        if (pm) pm->beginTentative(id);

    // Device shadows of all mutable state buffers.  Order the copy stream
    // after prior compute work, then snapshot with D2D async copies.  In
    // VRAM mode shadows are leases from the pre-sized w4_mtp_tentative Arena
    // (SpeculativeState); mock mode uses host-memory allocations.
    const uint64_t marker = be_->computeMarker();
    if (marker) be_->eventWaitCopy(marker);
    std::vector<uint64_t> events;
    for (auto [live, bytes] : collectBuffers(*st)) {
        uint64_t slease = 0;
        void * shadow = broker_.allocArena(vram_pool::kTentative(),
                                          mem::Owner::Speculative,
                                          static_cast<uint32_t>(id), bytes, &slease,
                                          mem::Purpose::SpeculativeState);
        if (!shadow) {
            be_->copySync();
            for (auto & s : snap->shadows) {
                broker_.freeArena(s.dev, s.bytes, s.lease, 0);
                if (s.copy_event) be_->eventRelease(s.copy_event);
            }
            snap.reset();
            for (PageManager * pm : pm_by_ordinal_)
                if (pm) pm->rollbackTentative(id);
            return false;
        }
        const uint64_t ev = be_->d2dAsync(shadow, live, bytes);
        if (!ev) {
            be_->copySync();
            broker_.freeArena(shadow, bytes, slease, 0);
            for (auto & s : snap->shadows) {
                broker_.freeArena(s.dev, s.bytes, s.lease, 0);
                if (s.copy_event) be_->eventRelease(s.copy_event);
            }
            snap.reset();
            for (PageManager * pm : pm_by_ordinal_)
                if (pm) pm->rollbackTentative(id);
            return false;
        }
        snap->shadows.push_back({shadow, bytes, live, slease, ev});
        events.push_back(ev);
    }
    // Order the verify compute stream after every shadow copy; no per-page
    // host sync on the hot path (the verify block boundary is a stream
    // dependency, not a host wait).
    for (uint64_t ev : events)
        be_->eventWaitCompute(ev);
    if (marker) be_->eventRelease(marker);

    st->snapshot_ = std::move(snap);
    return true;
}

bool SessionManager::commitTentative(int id) {
    SessionState * st = get(id);
    if (!st || !st->snapshot_) return false;
    for (PageManager * pm : pm_by_ordinal_)
        if (pm) pm->commitTentative(id);
    for (auto & s : st->snapshot_->shadows) {
        if (broker_.vram() && s.lease != 0) {
            // Shadow snapshots are discarded: commit_speculative clears dirty
            // and bumps generation, then the Arena lease is released.  The
            // release is fence-gated by the shadow D2D event (never fence 0):
            // at the verify-block boundary drain that copy so the fence is
            // immediately reapable, then release the event token.
            broker_.commitSpeculative(s.lease);
            if (s.copy_event) be_->eventSync(s.copy_event);
            broker_.freeArena(s.dev, s.bytes, s.lease, s.copy_event);
            broker_.poll();
            if (s.copy_event) be_->eventRelease(s.copy_event);
        } else {
            broker_.freeArena(s.dev, s.bytes, 0, 0);
            if (s.copy_event) be_->eventRelease(s.copy_event);
        }
    }
    broker_.poll();
    st->snapshot_.reset();
    return true;
}

bool SessionManager::rollbackTentative(int id) {
    SessionState * st = get(id);
    if (!st || !st->snapshot_) return false;
    auto snap = std::move(st->snapshot_);

    // Page-table mapping rollback first (recycles tentative pages).
    for (PageManager * pm : pm_by_ordinal_)
        if (pm) pm->rollbackTentative(id);

    st->pos = snap->pos;
    st->token_history = snap->token_history;
    for (size_t i = 0; i < st->qsa.size() && i < snap->qsa_pools.size(); ++i) {
        st->qsa[i].pools_written = snap->qsa_pools[i];
        st->qsa[i].raw_cells_written = snap->qsa_raw[i];
        st->qsa[i].idx_queries = snap->qsa_queries[i];
        st->qsa[i].idx_selected_cells = snap->qsa_selected[i];
        st->qsa[i].idx_pools_total = snap->qsa_pools_total[i];
    }
    for (size_t i = 0; i < st->mtp.size() && i < snap->mtp_pos.size(); ++i) {
        st->mtp[i].draft_pos = snap->mtp_pos[i];
        st->mtp[i].pools_written = snap->mtp_pools[i];
        st->mtp[i].raw_cells_written = snap->mtp_raw[i];
        st->mtp[i].idx_queries = snap->mtp_queries[i];
        st->mtp[i].idx_selected_cells = snap->mtp_selected[i];
        st->mtp[i].idx_pools_total = snap->mtp_pools_total[i];
        st->mtp[i].res_hist_head = snap->mtp_res_head[i];
        st->mtp[i].res_hist_count = snap->mtp_res_count[i];
    }

    // Restore device buffers from shadows on the copy stream, ordering the
    // compute stream after the restores.  VRAM shadow leases are retired with
    // the restore event as fence (no UAF if the copy is still in flight);
    // mock copies are synchronous so they can be freed immediately.
    std::vector<uint64_t> restore_events(snap->shadows.size(), 0);
    for (size_t i = 0; i < snap->shadows.size(); ++i) {
        auto & s = snap->shadows[i];
        const uint64_t ev = be_->d2dAsync(s.live, s.dev, s.bytes);
        restore_events[i] = ev;
        if (ev) be_->eventWaitCompute(ev);
    }
    // Verify-block boundary drain: the restore D2D must complete before the
    // shadow Arena lease is reaped and its event token released.  The fence
    // is still passed to rollbackSpeculative so the release path is
    // event-gated (no fence=0); the sync only makes the fence ready now.
    for (uint64_t ev : restore_events)
        if (ev) be_->eventSync(ev);
    for (size_t i = 0; i < snap->shadows.size(); ++i) {
        auto & s = snap->shadows[i];
        const uint64_t fence = restore_events[i];
        if (broker_.vram() && s.lease != 0) {
            broker_.rollbackSpeculative(s.lease, fence);
        } else {
            broker_.freeArena(s.dev, s.bytes, 0, 0);
        }
    }
    broker_.poll();
    for (size_t i = 0; i < snap->shadows.size(); ++i) {
        if (restore_events[i]) be_->eventRelease(restore_events[i]);
        if (snap->shadows[i].copy_event) be_->eventRelease(snap->shadows[i].copy_event);
    }
    return true;
}

} // namespace si
