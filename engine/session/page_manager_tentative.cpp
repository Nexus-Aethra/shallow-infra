// W4 PageManager MTP tentative / copy-on-write transactions, split from
// page_manager.cpp to keep each translation unit focused and under the
// file-size guideline.  All methods are PageManager members.
#include "session/page_manager.hpp"

#include "session/vram_pool_names.hpp"

#include <algorithm>

namespace si {

// ---------------------------------------------------------------------------
// Tentative / COW
// ---------------------------------------------------------------------------
bool PageManager::beginTentative(int session_id) {
    PageTable * t = requireTable(session_id);
    if (!t || t->cow_active) return false;
    t->cow_active = true;
    t->cow_snapshot_phys = t->phys;
    t->cow_snapshot_logical_pages = t->logical_pages;
    t->cow_new_phys.clear();
    t->cow_shadow_phys.clear();
    tentative_sessions_.insert(session_id);
    stats_.tentative_begins++;
    return true;
}

int PageManager::cowTouchPage(int session_id, int logical_page) {
    PageTable * t = requireTable(session_id);
    if (!t || logical_page < 0 || logical_page >= t->max_logical_pages)
        return -1;
    const int old_p = t->phys[logical_page];
    // -2: logical page not mapped yet (caller will appendTokens()); -1 is
    // reserved for an actual COW allocation/copy failure.
    if (old_p < 0) return -2;
    const bool in_tx = t->cow_active;
    if (!in_tx) {
        // Outside a tentative transaction only shared/branch-pinned pages
        // need COW; an exclusive page is already writable in place.
        const PhysPage & op = phys_[old_p];
        if (op.refcount <= 1 && op.branch_refs == 0) return old_p;
    } else {
        for (int q : t->cow_new_phys)
            if (q == old_p) return old_p; // already COW-copied this transaction
    }

    const int new_p = allocPhysical(session_id, logical_page);
    if (new_p < 0) return -1;
    const size_t off_old = static_cast<size_t>(old_p) * page_bytes_;
    const size_t off_new = static_cast<size_t>(new_p) * page_bytes_;

    // Stream ordering without a per-page host sync: the copy stream must wait
    // for prior compute-stream writes to the old page, and the compute stream
    // must wait for the COW D2D before W2 writes the new page.
    const uint64_t marker = be_->computeMarker();
    if (marker) be_->eventWaitCopy(marker);
    uint64_t ev = be_->d2dAsync(static_cast<uint8_t *>(pool_dev_) + off_new,
                                 static_cast<const uint8_t *>(pool_dev_) + off_old,
                                 page_bytes_);
    if (!ev) {
        if (marker) be_->eventRelease(marker);
        dropPageRef(new_p, false, false);
        return -1;
    }
    be_->eventWaitCompute(ev);
    if (marker) be_->eventRelease(marker);
    {
        PhysPage & np = phys_[new_p];
        np.event = ev;
        np.state = PhysState::Loading;
        np.copy_to_host = false;
    }

    if (in_tx) {
        // The old page stays intact as a shadow for rollback.  Its refcount is
        // left unchanged: the table reference is conceptually transferred to
        // the shadow reference (branch/other-table references remain counted).
        PhysPage & old_pp = phys_[old_p];
        old_pp.owner_session = -2;
        old_pp.logical_page = -1;
        t->cow_shadow_phys.push_back(old_p);
    } else {
        // Shared page outside a transaction: drop only this table's reference;
        // other tables/branch snapshots keep the original bytes alive.
        dropPageRef(old_p, false, false);
        stats_.shared_cow_pages++;
    }

    t->phys[logical_page] = new_p;
    t->bt_dirty = true;
    if (in_tx) t->cow_new_phys.push_back(new_p);
    // State stays Loading until pollCopies() observes the D2D event and flips
    // it to Active (stream ordering already protects the compute stream).
    if (broker_.vram() && phys_[new_p].lease_id != 0) {
        broker_.tag(phys_[new_p].lease_id,
                    static_cast<uint32_t>(std::max(0, cfg_.layer_id)),
                    logical_page, -1);
        broker_.markDirty(phys_[new_p].lease_id, true);
    }
    stats_.cow_pages++;
    return new_p;
}

bool PageManager::commitTentative(int session_id) {
    PageTable * t = requireTable(session_id);
    if (!t || !t->cow_active) return false;
    // Verify-block boundary: ensure all COW D2D copies completed before the
    // speculative leases are committed (single boundary drain, not per page).
    waitCopies();
    // Tentative COW pages become canonical: clear dirty and bump generation.
    for (int p : t->cow_new_phys) {
        if (p >= 0 && broker_.vram() && phys_[p].lease_id != 0)
            broker_.commitSpeculative(phys_[p].lease_id);
    }
    // COW originals lose their shadow reference; pages still referenced by
    // branch snapshots or another table stay alive.
    bool dropped = false;
    for (int p : t->cow_shadow_phys) {
        if (p >= 0 && phys_[p].owner_session == -2) {
            dropPageRef(p, false, true);
            dropped = true;
        }
    }
    if (dropped) reapRetired();
    t->cow_shadow_phys.clear();
    t->cow_new_phys.clear();
    t->cow_snapshot_phys.clear();
    t->cow_active = false;
    tentative_sessions_.erase(session_id);
    return true;
}

bool PageManager::rollbackTentative(int session_id) {
    PageTable * t = requireTable(session_id);
    if (!t || !t->cow_active) return false;
    waitCopies();

    // Pages allocated or COW-copied during the transaction are discarded.
    // Speculative rollback drops dirty data without writeback and retires the
    // lease after the fence (fence 0 here: waitCopies() already synced).
    for (int p : t->cow_new_phys) {
        if (p < 0) continue;
        PhysPage & pp = phys_[p];
        if (pp.host_slot >= 0) {
            host_store_.freeSlot(pp.host_slot);
            pp.host_slot = -1;
        }
        pp.refcount = 0;
        pp.branch_refs = 0;
        if (broker_.vram() && pp.lease_id != 0) {
            broker_.rollbackSpeculative(pp.lease_id, 0);
            pp.state = PhysState::Retiring;
        } else {
            releasePhysical(p);
        }
    }
    if (broker_.vram()) reapRetired();
    // Restore the pre-transaction mapping; shadow originals become owned
    // again and stay allocated.
    t->phys = t->cow_snapshot_phys;
    t->logical_pages = t->cow_snapshot_logical_pages;
    for (int p : t->cow_shadow_phys) {
        if (p >= 0 && phys_[p].owner_session == -2) {
            phys_[p].owner_session = session_id;
            // Recover logical index from the restored mapping.
            for (int lp = 0; lp < t->max_logical_pages; ++lp)
                if (t->phys[lp] == p) {
                    phys_[p].logical_page = lp;
                    break;
                }
            phys_[p].state = PhysState::Active;
        }
    }
    t->cow_shadow_phys.clear();
    t->cow_new_phys.clear();
    t->cow_snapshot_phys.clear();
    t->cow_active = false;
    t->bt_dirty = true;
    tentative_sessions_.erase(session_id);
    stats_.tentative_rollbacks++;
    return true;
}

} // namespace si
