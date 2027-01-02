// W4 PageManager multi-branch tables and shared-page refcount API.
#include "session/page_manager.hpp"

#include <algorithm>
#include <vector>

namespace si {

namespace {
constexpr int32_t kInvalidPage = -1;
}

// ---------------------------------------------------------------------------
// Branch tables / shared-page refcount API
// ---------------------------------------------------------------------------
bool PageManager::createBranch(int branch_id, int session_id, int n_tokens) {
    if (branch_id <= 0 || branches_.count(branch_id)) return false;
    PageTable * t = requireTable(session_id);
    if (!t || n_tokens < 0) return false;
    const int keep = (n_tokens + cfg_.page_tokens - 1) / cfg_.page_tokens;
    if (keep > t->max_logical_pages || keep > t->logical_pages) return false;
    if (n_tokens > t->tokens_valid) return false;
    auto b = std::make_unique<BranchTable>();
    b->id = branch_id;
    b->source_session = session_id;
    b->logical_pages = keep;
    b->tokens_valid = n_tokens;
    b->phys.assign(static_cast<size_t>(cfg_.max_logical_pages), kInvalidPage);
    for (int lp = 0; lp < keep; ++lp) {
        const int p = t->phys[static_cast<size_t>(lp)];
        if (p < 0 || p >= cfg_.active_pool_pages) return false;
        const PhysPage & pp = phys_[static_cast<size_t>(p)];
        if (pp.state != PhysState::Active && pp.state != PhysState::Loading)
            return false;
        b->phys[static_cast<size_t>(lp)] = p;
    }
    for (int lp = 0; lp < keep; ++lp) {
        const int p = b->phys[static_cast<size_t>(lp)];
        phys_[static_cast<size_t>(p)].refcount++;
        phys_[static_cast<size_t>(p)].branch_refs++;
    }
    branches_[branch_id] = std::move(b);
    stats_.branches_created++;
    return true;
}

bool PageManager::restoreBranch(int session_id, int branch_id, int n_tokens) {
    auto bit = branches_.find(branch_id);
    if (bit == branches_.end()) return false;
    const BranchTable & b = *bit->second;
    if (n_tokens < 0) n_tokens = b.tokens_valid;
    if (n_tokens < 0 || n_tokens > b.tokens_valid) return false;
    const int keep = (n_tokens + cfg_.page_tokens - 1) / cfg_.page_tokens;
    if (keep > b.logical_pages) return false;
    PageTable * t = requireTable(session_id);
    if (!t || t->cow_active) return false;
    waitCopies();
    for (int lp = 0; lp < keep; ++lp) {
        const int p = b.phys[static_cast<size_t>(lp)];
        if (p < 0 || p >= cfg_.active_pool_pages) return false;
        const PhysPage & pp = phys_[static_cast<size_t>(p)];
        if (pp.state != PhysState::Active && pp.state != PhysState::Loading)
            return false;
    }
    // Acquire new active-table references before dropping old mappings so a
    // page present in both mappings never passes through refcount 0.
    for (int lp = 0; lp < keep; ++lp) {
        const int p = b.phys[static_cast<size_t>(lp)];
        PhysPage & pp = phys_[static_cast<size_t>(p)];
        pp.refcount++;
        pp.owner_session = session_id;
        pp.logical_page = lp;
        pp.lru_step = lru_clock_++;
    }
    bool dropped = false;
    for (size_t lp = 0; lp < t->phys.size(); ++lp) {
        const int p = t->phys[lp];
        if (p >= 0) {
            dropPageRef(p, false, true);
            dropped = true;
        }
    }
    freeSessionCold(session_id);
    std::fill(t->phys.begin(), t->phys.end(), kInvalidPage);
    for (int lp = 0; lp < keep; ++lp)
        t->phys[static_cast<size_t>(lp)] = b.phys[static_cast<size_t>(lp)];
    t->logical_pages = keep;
    t->tokens_valid = n_tokens;
    t->bt_dirty = true;
    if (dropped) reapRetired();
    stats_.branches_restored++;
    return true;
}

bool PageManager::destroyBranch(int branch_id) {
    auto it = branches_.find(branch_id);
    if (it == branches_.end()) return false;
    const BranchTable & b = *it->second;
    bool dropped = false;
    for (int lp = 0; lp < b.logical_pages; ++lp) {
        const int p = b.phys[static_cast<size_t>(lp)];
        if (p >= 0) {
            dropPageRef(p, true, true);
            dropped = true;
        }
    }
    branches_.erase(it);
    if (dropped) reapRetired();
    stats_.branches_destroyed++;
    return true;
}

bool PageManager::branchExists(int branch_id) const {
    return branches_.count(branch_id) != 0;
}

int PageManager::branchTokensValid(int branch_id) const {
    auto it = branches_.find(branch_id);
    return it == branches_.end() ? -1 : it->second->tokens_valid;
}

int PageManager::branchLogicalPages(int branch_id) const {
    auto it = branches_.find(branch_id);
    return it == branches_.end() ? -1 : it->second->logical_pages;
}

int32_t PageManager::branchPhysicalPage(int branch_id, int logical_page) const {
    auto it = branches_.find(branch_id);
    if (it == branches_.end() || logical_page < 0 ||
        logical_page >= it->second->logical_pages)
        return kInvalidPage;
    return it->second->phys[static_cast<size_t>(logical_page)];
}

size_t PageManager::branchCount() const { return branches_.size(); }

int PageManager::physicalPageRefCount(int phys) const {
    if (phys < 0 || phys >= cfg_.active_pool_pages) return 0;
    return phys_[static_cast<size_t>(phys)].refcount;
}

int PageManager::physicalPageBranchRefCount(int phys) const {
    if (phys < 0 || phys >= cfg_.active_pool_pages) return 0;
    return phys_[static_cast<size_t>(phys)].branch_refs;
}

bool PageManager::logicalPageShared(int session_id, int logical_page) const {
    const PageTable * t = table(session_id);
    if (!t || logical_page < 0 ||
        logical_page >= static_cast<int>(t->phys.size()))
        return false;
    const int p = t->phys[static_cast<size_t>(logical_page)];
    if (p < 0 || p >= cfg_.active_pool_pages) return false;
    const PhysPage & pp = phys_[static_cast<size_t>(p)];
    return pp.refcount > 1 || pp.branch_refs > 0;
}

} // namespace si
