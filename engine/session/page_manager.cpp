// W4 PageManager implementation: physical HBM page pool, per-session logical
// tables, LRU eviction to the host cold tier, async prefetch copies,
// double-buffered device block tables and MTP copy-on-write transactions.
#include "session/page_manager.hpp"

#include "session/vram_pool_names.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace si {

namespace {
constexpr int32_t kInvalidPage = -1;
}

PageManager::PageManager(PageManagerConfig cfg, GpuHandle * gpu,
                         mem::VramManager * vram)
    : cfg_(std::move(cfg)),
      be_(make_default_copy_backend(gpu)),
      broker_(vram, be_.get()) {
    init();
}

PageManager::PageManager(PageManagerConfig cfg, std::shared_ptr<ICopyBackend> backend,
                         mem::VramManager * vram)
    : cfg_(std::move(cfg)),
      be_(std::move(backend)),
      broker_(vram, be_.get()) {
    if (!be_) throw std::invalid_argument("PageManager: null backend");
    init();
}

void PageManager::init() {
    if (cfg_.page_tokens <= 0 || cfg_.kv_dim <= 0 || cfg_.kv_elem_bytes <= 0)
        throw std::invalid_argument("PageManager: page_tokens/kv_dim/kv_elem_bytes must be > 0");
    if (cfg_.max_logical_pages <= 0 || cfg_.active_pool_pages <= 0)
        throw std::invalid_argument("PageManager: page capacities must be > 0");
    page_bytes_ = static_cast<size_t>(cfg_.page_tokens) * 2u *
                  static_cast<size_t>(cfg_.kv_dim) *
                  static_cast<size_t>(cfg_.kv_elem_bytes);
    host_store_ = HostPageStore(cfg_.host_cold_pages, page_bytes_);
    pool_bytes_ = page_bytes_ * static_cast<size_t>(cfg_.active_pool_pages);

    if (broker_.vram()) {
        if (cfg_.layer_id < 0)
            throw std::invalid_argument("PageManager VRAM mode requires config.layer_id");
        pool_name_ = vram_pool::kvPages(cfg_.layer_id);
        const int idx = broker_.poolIndex(pool_name_);
        if (idx < 0)
            throw std::runtime_error("PageManager: missing VramManager pool '" +
                                     pool_name_ + "' (build the plan with buildVramBudgetPlan)");
        const mem::PoolSpec & spec = broker_.manager()->plan().pools[static_cast<size_t>(idx)];
        if (spec.slot_bytes != page_bytes_ || spec.bytes != pool_bytes_) {
            throw std::runtime_error("PageManager: pool '" + pool_name_ +
                                     "' geometry mismatch (slot=" +
                                     std::to_string(spec.slot_bytes) + " want " +
                                     std::to_string(page_bytes_) + ", bytes=" +
                                     std::to_string(spec.bytes) + " want " +
                                     std::to_string(pool_bytes_) + ")");
        }
        pool_dev_ = broker_.slotPoolBase(pool_name_);
        if (!pool_dev_) throw std::runtime_error("PageManager: pool base null");
    } else {
        pool_dev_ = be_->alloc(pool_bytes_);
        if (!pool_dev_) throw std::runtime_error("PageManager: HBM pool allocation failed");
    }
    phys_.resize(cfg_.active_pool_pages);
    free_list_.reserve(cfg_.active_pool_pages);
    for (int p = cfg_.active_pool_pages - 1; p >= 0; --p) free_list_.push_back(p);
}

PageManager::~PageManager() {
    for (auto & kv : tables_) {
        if (kv.second->cow_active) rollbackTentative(kv.first);
        destroyTableResources(*kv.second);
    }
    tables_.clear();
    for (auto & kv : branches_) {
        BranchTable & b = *kv.second;
        for (int lp = 0; lp < static_cast<int>(b.phys.size()); ++lp) {
            const int p = b.phys[static_cast<size_t>(lp)];
            if (p >= 0) dropPageRef(p, true, true);
        }
    }
    branches_.clear();
    reapRetired();
    // VRAM pool is owned by VramManager (freed at shutdown); only the mock
    // slab is released through the copy backend.
    if (!broker_.vram() && pool_dev_) be_->free_buf(pool_dev_, pool_bytes_);
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------
bool PageManager::createTable(int session_id) {
    if (tables_.count(session_id)) return false;
    auto t = std::make_unique<PageTable>();
    t->session_id = session_id;
    t->max_logical_pages = cfg_.max_logical_pages;
    t->phys.assign(cfg_.max_logical_pages, kInvalidPage);
    t->bt_host.assign(cfg_.max_logical_pages, kInvalidPage);
    t->pin_tail_pages = cfg_.pin_tail_pages;
    const size_t bt_bytes = static_cast<size_t>(cfg_.max_logical_pages) * sizeof(int32_t);
    for (int b = 0; b < 2; ++b) {
        uint64_t lease = 0;
        t->bt_dev[b] = static_cast<int32_t *>(
            broker_.allocArena(vram_pool::kControl(), mem::Owner::PageManager,
                               session_id, bt_bytes, &lease));
        t->bt_lease[b] = lease;
        if (!t->bt_dev[b]) throw std::runtime_error("PageManager: block table alloc failed");
    }
    // Initial upload of the all--1 table to buffer 0.
    t->bt_event[0] = be_->h2dAsync(t->bt_dev[0], t->bt_host.data(), bt_bytes);
    t->bt_active = 0;
    t->bt_dirty = true;
    tables_[session_id] = std::move(t);
    return true;
}

PageTable * PageManager::requireTable(int session_id) {
    auto it = tables_.find(session_id);
    return it == tables_.end() ? nullptr : it->second.get();
}

PageTable * PageManager::table(int session_id) { return requireTable(session_id); }
const PageTable * PageManager::table(int session_id) const {
    auto it = tables_.find(session_id);
    return it == tables_.end() ? nullptr : it->second.get();
}

std::vector<int> PageManager::session_ids() const {
    std::vector<int> out;
    out.reserve(tables_.size());
    for (auto & kv : tables_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

void PageManager::destroyTableResources(PageTable & t) {
    for (int b = 0; b < 2; ++b) {
        if (t.bt_event[b]) {
            be_->eventSync(t.bt_event[b]);
            be_->eventRelease(t.bt_event[b]);
            t.bt_event[b] = 0;
        }
        if (t.bt_dev[b]) {
            broker_.freeArena(t.bt_dev[b],
                              static_cast<size_t>(cfg_.max_logical_pages) * sizeof(int32_t),
                              t.bt_lease[b], 0);
            t.bt_dev[b] = nullptr;
            t.bt_lease[b] = 0;
        }
    }
    for (int r = 0; r < PageTable::kBtRingN; ++r) {
        if (t.bt_ring_ev[r]) {
            be_->eventSync(t.bt_ring_ev[r]);
            be_->eventRelease(t.bt_ring_ev[r]);
            t.bt_ring_ev[r] = 0;
        }
    }
    if (t.bt_ring_dev) {
        broker_.freeArena(t.bt_ring_dev, t.bt_ring_stride * static_cast<size_t>(PageTable::kBtRingN),
                          t.bt_ring_lease, 0);
        t.bt_ring_dev = nullptr;
        t.bt_ring_lease = 0;
    }
    if (t.bt_ring_pin) {
        be_->hostUnregister(t.bt_ring_pin);
        std::free(t.bt_ring_pin);
        t.bt_ring_pin = nullptr;
    }
    t.bt_cur_dev = nullptr;
    // Release every physical page mapping still held by this table.  Pages
    // shared with branch tables / other sessions stay alive via refcount until
    // their last mapping is dropped.
    bool dropped = false;
    for (size_t lp = 0; lp < t.phys.size(); ++lp) {
        const int p = t.phys[lp];
        if (p >= 0) {
            dropPageRef(p, false, true);
            t.phys[lp] = kInvalidPage;
            dropped = true;
        }
    }
    if (dropped) reapRetired();
    // Release cold-tier slots indexed for this session.
    freeSessionCold(t.session_id);
    tentative_sessions_.erase(t.session_id);
}

bool PageManager::destroyTable(int session_id) {
    auto it = tables_.find(session_id);
    if (it == tables_.end()) return false;
    if (it->second->cow_active) rollbackTentative(session_id);
    waitCopies();
    destroyTableResources(*it->second);
    tables_.erase(it);
    return true;
}

// ---------------------------------------------------------------------------
// Physical pool / eviction
// ---------------------------------------------------------------------------
void PageManager::acquirePageLease(int phys, int session_id, int logical_page) {
    if (!broker_.vram()) return;
    PhysPage & pp = phys_[phys];
    if (pp.lease_id != 0) return;
    uint64_t id = 0;
    void * ptr = broker_.acquireSlot(pool_name_, mem::Owner::PageManager,
                                     static_cast<uint32_t>(session_id), phys, &id,
                                     static_cast<uint32_t>(std::max(0, cfg_.layer_id)),
                                     logical_page, -1);
    if (!ptr) throw std::runtime_error("PageManager: KV page lease acquisition failed");
    pp.lease_id = id;
}

size_t PageManager::reapRetired() {
    if (!broker_.vram()) return 0;
    broker_.poll(); // complete spill/load tickets + reap fence-ready leases
    size_t n = 0;
    for (int p = 0; p < cfg_.active_pool_pages; ++p) {
        PhysPage & pp = phys_[p];
        if (pp.lease_id == 0) continue;
        if (broker_.leaseReaped(pp.lease_id)) {
            pp = PhysPage{};
            free_list_.push_back(p);
            ++n;
        }
    }
    return n;
}

size_t PageManager::reapLeases() { return reapRetired(); }

uint64_t PageManager::physicalLeaseId(int phys) const {
    if (phys < 0 || phys >= cfg_.active_pool_pages) return 0;
    return phys_[phys].lease_id;
}

void PageManager::releasePhysical(int phys, uint64_t fence_event) {
    if (phys < 0 || phys >= cfg_.active_pool_pages) return;
    PhysPage & p = phys_[phys];
    p.refcount = 0;
    p.branch_refs = 0;
    if (p.state == PhysState::Loading && p.event) {
        be_->eventSync(p.event);
        be_->eventRelease(p.event);
        p.event = 0;
    }
    if (broker_.vram() && p.lease_id != 0) {
        broker_.deactivate(p.lease_id);
        broker_.releaseSlot(p.lease_id, fence_event);
        p.state = PhysState::Retiring;
        reapRetired(); // fence 0 (synchronised) reaps immediately
        return;
    }
    p = PhysPage{};
    free_list_.push_back(phys);
}

void PageManager::dropPageRef(int phys, bool branch, bool defer_reap) {
    if (phys < 0 || phys >= cfg_.active_pool_pages) return;
    PhysPage & p = phys_[phys];
    if (branch && p.branch_refs > 0) --p.branch_refs;
    if (p.refcount > 0) --p.refcount;
    if (p.refcount > 0) return;
    if (p.branch_refs > 0) p.branch_refs = 0;
    if (p.state == PhysState::Free) return;
    if (p.state == PhysState::Loading && p.event) {
        be_->eventSync(p.event);
        be_->eventRelease(p.event);
        p.event = 0;
    }
    if (p.host_slot >= 0) {
        host_store_.freeSlot(p.host_slot);
        p.host_slot = -1;
    }
    if (broker_.vram() && p.lease_id != 0) {
        broker_.deactivate(p.lease_id);
        broker_.releaseSlot(p.lease_id, 0);
        p.state = PhysState::Retiring;
        if (!defer_reap) reapRetired();
        return;
    }
    p = PhysPage{};
    free_list_.push_back(phys);
}

void PageManager::freeSessionCold(int session_id) {
    for (auto it = cold_index_.begin(); it != cold_index_.end();) {
        if (static_cast<int>(it->first >> 32) == session_id) {
            host_store_.freeSlot(it->second);
            it = cold_index_.erase(it);
        } else {
            ++it;
        }
    }
}

PageTable * PageManager::findTableMapping(int phys, int * logical_out) const {
    if (phys < 0 || phys >= cfg_.active_pool_pages) return nullptr;
    for (const auto & kv : tables_) {
        const PageTable * t = kv.second.get();
        for (size_t lp = 0; lp < t->phys.size(); ++lp) {
            if (t->phys[lp] == phys) {
                if (logical_out) *logical_out = static_cast<int>(lp);
                return const_cast<PageTable *>(t);
            }
        }
    }
    return nullptr;
}

int PageManager::evictVictim(int protected_session) {
    int best = -1;
    uint64_t best_key = UINT64_MAX;
    for (int p = 0; p < cfg_.active_pool_pages; ++p) {
        PhysPage & pp = phys_[p];
        if (pp.state != PhysState::Active) continue;
        // Shared pages / branch-pinned pages are never evicted: another table
        // still relies on their bytes.
        if (pp.refcount != 1 || pp.branch_refs != 0) continue;
        int logical = -1;
        PageTable * owner_t = findTableMapping(p, &logical);
        if (!owner_t || logical < 0) continue;
        if (owner_t->session_id == protected_session &&
            tentative_sessions_.count(protected_session))
            continue; // pages of a tentative transaction are protected
        if (owner_t->pin_tail_pages > 0) {
            const int tail_start = owner_t->logical_pages - owner_t->pin_tail_pages;
            if (logical >= tail_start) continue;
        }
        const uint64_t key = pp.lru_step;
        if (key < best_key || (key == best_key && (best < 0 || p < best))) {
            best = p;
            best_key = key;
        }
    }
    if (best < 0) return -1;

    PhysPage & vp = phys_[best];
    int logical = -1;
    PageTable * vt = findTableMapping(best, &logical);
    if (!vt || logical < 0) return -1;
    const int owner = vt->session_id;
    vp.owner_session = owner;
    vp.logical_page = logical;

    int host_slot = host_store_.allocSlot();
    if (host_slot >= 0) {
        // Offload D2H; the physical page is recycled only after completion.
        // Cross-stream ordering: the copy stream must not read the page until
        // all prior compute-stream writes (attention/KV kernels) have been
        // recorded past the compute marker.  The marker wait is enqueued on
        // the copy stream before the D2H itself.
        const size_t off = static_cast<size_t>(best) * page_bytes_;
        const uint64_t marker = be_->computeMarker();
        if (marker) be_->eventWaitCopy(marker);
        uint64_t ev = be_->d2hAsync(host_store_.data(host_slot),
                                   static_cast<uint8_t *>(pool_dev_) + off, page_bytes_);
        if (marker) be_->eventRelease(marker); // wait is retained by the copy stream
        if (!ev) {
            host_store_.freeSlot(host_slot);
            return -1;
        }
        vp.state = PhysState::Loading;
        vp.copy_to_host = true;
        vp.event = ev;
        vp.host_slot = host_slot;
        if (broker_.vram() && vp.lease_id != 0) {
            // KV pages are mutable: mark dirty and open a SPILL migration
            // ticket; pollCopies() completes it before release_after.
            broker_.markDirty(vp.lease_id, true);
            broker_.beginSpill(vp.lease_id, ev);
        }
        stats_.evictions_to_host++;
        stats_.d2h_bytes += page_bytes_;
        // Logical mapping is cleared immediately; cold_index is inserted when
        // the D2H copy completes (host bytes are only valid then).
        vt->phys[static_cast<size_t>(logical)] = kInvalidPage;
        vt->bt_dirty = true;
        vp.refcount = 0;
        vp.branch_refs = 0;
        return best; // caller must not reuse until pollCopies() completes
    }

    // No host tier / full: drop the page and recycle immediately.
    vt->phys[static_cast<size_t>(logical)] = kInvalidPage;
    vt->bt_dirty = true;
    stats_.evictions_dropped++;
    releasePhysical(best);
    return best;
}
int PageManager::allocPhysical(int session_id, int logical_page) {
    if (!free_list_.empty()) {
        const int p = free_list_.back();
        free_list_.pop_back();
        PhysPage & pp = phys_[p];
        pp = PhysPage{};
        pp.state = PhysState::Active;
        pp.owner_session = session_id;
        pp.logical_page = logical_page;
        pp.lru_step = lru_clock_++;
        pp.refcount = 1;
        pp.branch_refs = 0;
        acquirePageLease(p, session_id, logical_page);
        return p;
    }
    // Pool full: evict an LRU victim.  An eviction may be asynchronous (D2H);
    // poll once, then apply bounded backpressure wait before retrying.
    int victim = evictVictim(session_id);
    if (victim < 0) {
        pollCopies();
        victim = evictVictim(session_id);
    }
    if (victim < 0) {
        waitCopies();
        victim = evictVictim(session_id);
    }
    if (victim < 0) {
        stats_.alloc_failures++;
        return -1;
    }
    // An async D2H eviction may still be in flight; drain this one page.
    if (phys_[victim].state == PhysState::Loading) {
        if (phys_[victim].event) be_->eventSync(phys_[victim].event);
        pollCopies();
    }
    if (phys_[victim].state != PhysState::Free) {
        stats_.alloc_failures++;
        return -1;
    }
    // pollCopies() pushed the recycled page onto free_list_; remove the
    // specific entry so the list never contains a stale duplicate.
    auto it = std::find(free_list_.begin(), free_list_.end(), victim);
    if (it != free_list_.end()) free_list_.erase(it);
    const int p = victim;
    PhysPage & pp = phys_[p];
    pp = PhysPage{};
    pp.state = PhysState::Active;
    pp.owner_session = session_id;
    pp.logical_page = logical_page;
    pp.lru_step = lru_clock_++;
    pp.refcount = 1;
    pp.branch_refs = 0;
    acquirePageLease(p, session_id, logical_page);
    return p;
}

// ---------------------------------------------------------------------------
// Growth / append / truncate
// ---------------------------------------------------------------------------
int PageManager::ensureTokens(int session_id, int n_tokens) {
    PageTable * t = requireTable(session_id);
    if (!t) return -1;
    if (n_tokens < 0) return -1;
    int need = (n_tokens + cfg_.page_tokens - 1) / cfg_.page_tokens;
    if (need > t->max_logical_pages) {
        stats_.alloc_failures++;
        return -1;
    }
    for (int lp = t->logical_pages; lp < need; ++lp) {
        if (t->phys[lp] != kInvalidPage) continue;
        const int p = allocPhysical(session_id, lp);
        if (p < 0) return -1;
        t->phys[lp] = p;
        t->bt_dirty = true;
        if (t->cow_active) t->cow_new_phys.push_back(p);
    }
    if (need > t->logical_pages) t->logical_pages = need;
    return t->logical_pages;
}

int PageManager::appendTokens(int session_id, int n_tokens) {
    PageTable * t = requireTable(session_id);
    if (!t) return -1;
    const int pages = ensureTokens(session_id, n_tokens);
    if (pages < 0) return -1;
    t->tokens_valid = std::max(t->tokens_valid, n_tokens);
    return pages;
}

bool PageManager::truncate(int session_id, int n_tokens) {
    PageTable * t = requireTable(session_id);
    if (!t || n_tokens < 0) return false;
    waitCopies();
    int keep = (n_tokens + cfg_.page_tokens - 1) / cfg_.page_tokens;
    keep = std::clamp(keep, 0, t->max_logical_pages);
    bool dropped = false;
    for (int lp = keep; lp < t->logical_pages; ++lp) {
        const int p = t->phys[lp];
        if (p >= 0) {
            dropPageRef(p, false, true);
            dropped = true;
        }
        t->phys[lp] = kInvalidPage;
        auto ci = cold_index_.find(coldKey(session_id, lp));
        if (ci != cold_index_.end()) {
            host_store_.freeSlot(ci->second);
            cold_index_.erase(ci);
        }
    }
    if (dropped) reapRetired();
    t->logical_pages = keep;
    t->tokens_valid = std::min(t->tokens_valid, n_tokens);
    t->bt_dirty = true;
    stats_.truncations++;
    return true;
}

int32_t PageManager::physicalPage(int session_id, int logical_page) const {
    const PageTable * t = table(session_id);
    if (!t || logical_page < 0 || logical_page >= t->max_logical_pages) return kInvalidPage;
    return t->phys[logical_page];
}

void PageManager::touch(int session_id, int logical_page) {
    PageTable * t = requireTable(session_id);
    if (!t || logical_page < 0 || logical_page >= t->max_logical_pages) return;
    const int p = t->phys[logical_page];
    if (p >= 0 && phys_[p].state == PhysState::Active)
        phys_[p].lru_step = lru_clock_++;
}

void PageManager::setPinTail(int session_id, int n_pages) {
    PageTable * t = requireTable(session_id);
    if (t) t->pin_tail_pages = std::max(0, n_pages);
}

// ---------------------------------------------------------------------------
// Block table
// ---------------------------------------------------------------------------
void PageManager::syncBlockTableHost(PageTable & t) {
    for (int i = 0; i < t.max_logical_pages; ++i)
        t.bt_host[i] = (i < static_cast<int>(t.phys.size())) ? t.phys[i] : kInvalidPage;
}

uint64_t PageManager::flushBlockTableAsync(int session_id, bool only_dirty) {
    PageTable * t = requireTable(session_id);
    if (!t) return 0;
    syncBlockTableHost(*t);
    if (only_dirty && !t->bt_dirty) return 0;
    static const bool bt_ring_enabled = [] {
        const char * e = std::getenv("SI_W5_BT_COMPUTE_RING");
        return e && e[0] == '1';
    }();
    if (bt_ring_enabled) {
        const size_t raw_bytes = static_cast<size_t>(t->max_logical_pages) * sizeof(int32_t);
        const size_t stride = (raw_bytes + 4095u) & ~static_cast<size_t>(4095u);
        if (stride > 0) {
            if (!t->bt_ring_dev || !t->bt_ring_pin) {
                const size_t slab = stride * static_cast<size_t>(PageTable::kBtRingN);
                uint64_t lease = 0;
                void * dptr = broker_.allocArena(vram_pool::kControl(), mem::Owner::PageManager,
                                                 t->session_id, slab, &lease);
                void * hptr = nullptr;
                bool ok = (dptr != nullptr);
                if (ok && posix_memalign(&hptr, 4096, slab) == 0 && hptr) {
                    std::memset(hptr, 0, slab);
                    if (be_->hostRegister(hptr, slab) != 0) { std::free(hptr); hptr = nullptr; ok = false; }
                } else ok = false;
                if (ok) {
                    t->bt_ring_dev = static_cast<int32_t *>(dptr);
                    t->bt_ring_lease = lease;
                    t->bt_ring_pin = hptr;
                    t->bt_ring_stride = stride;
                } else {
                    if (dptr) broker_.freeArena(dptr, slab, lease, 0);
                    t->bt_ring_dev = nullptr; t->bt_ring_pin = nullptr;
                }
            }
            if (t->bt_ring_dev && t->bt_ring_pin) {
                const int r = t->bt_ring_idx;
                t->bt_ring_idx = (r + 1) % PageTable::kBtRingN;
                if (t->bt_ring_ev[r]) {
                    if (!be_->eventReady(t->bt_ring_ev[r])) be_->eventSync(t->bt_ring_ev[r]);
                    be_->eventRelease(t->bt_ring_ev[r]);
                    t->bt_ring_ev[r] = 0;
                }
                const size_t elems = t->bt_ring_stride / sizeof(int32_t);
                uint8_t * hp = static_cast<uint8_t *>(t->bt_ring_pin) + static_cast<size_t>(r) * t->bt_ring_stride;
                std::memcpy(hp, t->bt_host.data(), raw_bytes);
                const uint64_t ev = be_->h2dAsyncOnStream(
                    t->bt_ring_dev + static_cast<size_t>(r) * elems, hp, raw_bytes,
                    be_->computeStream());
                if (ev) {
                    t->bt_ring_ev[r] = ev;
                    t->bt_cur_dev = t->bt_ring_dev + static_cast<size_t>(r) * elems;
                    t->bt_dirty = false;
                    stats_.block_table_uploads++;
                    return ev;
                }
            }
        }
    }
    const int target = 1 - t->bt_active;
    // Never overwrite a buffer whose previous upload is still in flight.
    if (t->bt_event[target] != 0) {
        if (!be_->eventReady(t->bt_event[target])) be_->eventSync(t->bt_event[target]);
        be_->eventRelease(t->bt_event[target]);
        t->bt_event[target] = 0;
    }
    const size_t bytes = static_cast<size_t>(t->max_logical_pages) * sizeof(int32_t);
    const uint64_t ev = be_->h2dAsync(t->bt_dev[target], t->bt_host.data(), bytes);
    if (!ev) return 0;
    t->bt_event[target] = ev;
    t->bt_active = target;
    t->bt_dirty = false;
    t->bt_cur_dev = nullptr;
    stats_.block_table_uploads++;
    return ev;
}

const int32_t * PageManager::blockTableDevice(int session_id) const {
    const PageTable * t = table(session_id);
    if (!t) return nullptr;
    return t->bt_cur_dev ? t->bt_cur_dev : t->bt_dev[t->bt_active];
}

uint64_t PageManager::blockTableEvent(int session_id) const {
    const PageTable * t = table(session_id);
    return t ? t->bt_event[t->bt_active] : 0;
}

bool PageManager::pollBlockTable(int session_id) {
    PageTable * t = requireTable(session_id);
    if (!t) return false;
    bool all_ready = true;
    for (int b = 0; b < 2; ++b) {
        if (t->bt_event[b] == 0) continue;
        if (be_->eventReady(t->bt_event[b])) {
            be_->eventRelease(t->bt_event[b]);
            t->bt_event[b] = 0;
        } else {
            all_ready = false;
        }
    }
    return all_ready;
}

const std::vector<int32_t> & PageManager::blockTableHost(int session_id) {
    static const std::vector<int32_t> kEmpty;
    PageTable * t = requireTable(session_id);
    if (!t) return kEmpty;
    syncBlockTableHost(*t);
    return t->bt_host;
}

// ---------------------------------------------------------------------------
// Prefetch copies
// ---------------------------------------------------------------------------
std::vector<PageCopyOp> PageManager::prefetchPlan(int session_id,
                                                   const std::vector<int> & logical_pages) {
    PageTable * t = requireTable(session_id);
    std::vector<PageCopyOp> ops;
    if (!t) return ops;
    for (int lp : logical_pages) {
        if (lp < 0 || lp >= t->max_logical_pages) continue;
        PageCopyOp op;
        op.session = session_id;
        op.logical_page = lp;
        op.bytes = page_bytes_;
        const int p = t->phys[lp];
        if (p >= 0) {
            // Resident hit: nothing to copy; just refresh LRU.
            touch(session_id, lp);
            stats_.prefetch_hits++;
            continue;
        }
        auto ci = cold_index_.find(coldKey(session_id, lp));
        if (ci == cold_index_.end()) {
            op.kind = PageCopyKind::MISS;
            stats_.prefetch_misses++;
            ops.push_back(std::move(op));
            continue;
        }
        if (!cfg_.prefetch_may_evict && freePhysicalPages() == 0) {
            op.kind = PageCopyKind::MISS;
            stats_.prefetch_misses++;
            ops.push_back(std::move(op));
            continue;
        }
        const int host_slot = ci->second;
        const int np = allocPhysical(session_id, lp);
        if (np < 0) {
            op.kind = PageCopyKind::MISS;
            stats_.prefetch_misses++;
            ops.push_back(std::move(op));
            continue;
        }
        // allocPhysical() may complete an eviction and insert into cold_index_,
        // rehashing and invalidating `ci`; erase by key instead.
        cold_index_.erase(coldKey(session_id, lp));
        t->phys[lp] = np;
        t->bt_dirty = true;
        PhysPage & pp = phys_[np];
        pp.state = PhysState::Loading;
        pp.copy_to_host = false;
        pp.host_slot = host_slot;
        op.kind = PageCopyKind::H2D;
        op.phys_page = np;
        op.host_slot = host_slot;
        op.dev_dst = static_cast<uint8_t *>(pool_dev_) +
                     static_cast<size_t>(np) * page_bytes_;
        op.host_src = host_store_.data(host_slot);
        stats_.prefetch_loads++;
        ops.push_back(std::move(op));
    }
    return ops;
}

std::vector<PageCopyOp> PageManager::applyCopies(std::vector<PageCopyOp> ops) {
    for (PageCopyOp & op : ops) {
        if (op.executed) continue;
        if (op.kind == PageCopyKind::H2D && op.host_src && op.dev_dst) {
            op.event = be_->h2dAsync(op.dev_dst, op.host_src, op.bytes);
            // The compute stream must not read this page until the H2D lands.
            if (op.event) be_->eventWaitCompute(op.event);
            stats_.h2d_bytes += op.bytes;
            if (op.phys_page >= 0) {
                PhysPage & pp = phys_[op.phys_page];
                pp.event = op.event;
                pp.state = PhysState::Loading;
                pp.copy_to_host = false;
                if (broker_.vram() && pp.lease_id)
                    broker_.beginLoad(pp.lease_id, op.event);
            }
        } else if (op.kind == PageCopyKind::D2H && op.dev_src && op.host_dst) {
            // Same compute -> copy ordering as the LRU eviction path.
            const uint64_t marker = be_->computeMarker();
            if (marker) be_->eventWaitCopy(marker);
            op.event = be_->d2hAsync(op.host_dst, op.dev_src, op.bytes);
            if (marker) be_->eventRelease(marker);
            stats_.d2h_bytes += op.bytes;
            if (op.phys_page >= 0) {
                PhysPage & pp = phys_[op.phys_page];
                pp.event = op.event;
                pp.state = PhysState::Loading;
                pp.copy_to_host = true;
            }
        } else if (op.kind == PageCopyKind::D2D_COW && op.dev_src && op.dev_dst) {
            op.event = be_->d2dAsync(op.dev_dst, op.dev_src, op.bytes);
            // COW destination is read by compute after the copy completes.
            if (op.event) be_->eventWaitCompute(op.event);
            if (op.phys_page >= 0) {
                PhysPage & pp = phys_[op.phys_page];
                pp.event = op.event;
                pp.state = PhysState::Loading;
                pp.copy_to_host = false;
            }
        }
        op.executed = op.event != 0 || op.kind == PageCopyKind::MISS;
    }
    return ops;
}

bool PageManager::pollCopies() {
    // Advance VramManager migration tickets (LOADING/SPILLING) and reap
    // fence-ready retired leases before touching page state.
    if (broker_.vram()) broker_.poll();
    bool all_ready = true;
    for (int p = 0; p < cfg_.active_pool_pages; ++p) {
        PhysPage & pp = phys_[p];
        if (pp.state != PhysState::Loading || pp.event == 0) continue;
        if (!be_->eventReady(pp.event)) {
            all_ready = false;
            continue;
        }
        const uint64_t ev = pp.event;
        pp.event = 0;
        if (pp.copy_to_host) {
            // D2H eviction finished: cold copy is valid; recycle physical page.
            if (pp.owner_session >= 0 && pp.logical_page >= 0 && pp.host_slot >= 0)
                cold_index_[coldKey(pp.owner_session, pp.logical_page)] = pp.host_slot;
            if (broker_.vram() && pp.lease_id != 0) {
                // SPILL ticket completed above (dirty cleared).  The D2H event
                // is the release fence: release_after records it and poll()
                // reaps only because eventReady(ev) was observed at the top of
                // this loop; the event token stays alive until the reap.  The
                // slot then returns with a fresh generation.
                const uint64_t lid = pp.lease_id;
                broker_.releaseSlot(lid, ev);
                broker_.poll();
                be_->eventRelease(ev);
                pp = PhysPage{};
            } else {
                be_->eventRelease(ev);
                const int host_slot = pp.host_slot;
                pp = PhysPage{};
                pp.host_slot = host_slot; // host slot remains owned by cold tier
                pp.state = PhysState::Free;
            }
            free_list_.push_back(p);
        } else {
            // H2D prefetch or D2D COW finished.  Arm the compute-stream wait at
            // the completion boundary as well (the wait was also enqueued when
            // the copy was issued), so no kernel can read the page before the
            // copy event signals.
            be_->eventWaitCompute(ev);
            be_->eventRelease(ev);
            if (pp.host_slot >= 0) {
                host_store_.freeSlot(pp.host_slot);
                pp.host_slot = -1;
            }
            pp.state = PhysState::Active;
        }
    }
    return all_ready;
}

bool PageManager::drainCopiesOnComputeStream() {
    bool ok = true;
    for (int p = 0; p < cfg_.active_pool_pages; ++p) {
        PhysPage & pp = phys_[p];
        if (pp.state != PhysState::Loading || pp.event == 0) continue;
        if (!be_->eventWaitCompute(pp.event)) ok = false;
    }
    // Non-blocking state-machine progress (hipEventQuery level); pages still in
    // flight stay Loading and are already fenced on the compute stream above.
    pollCopies();
    return ok;
}

bool PageManager::waitCopies() {
    // Drain by event to avoid busy polling in real mode.
    for (int p = 0; p < cfg_.active_pool_pages; ++p) {
        PhysPage & pp = phys_[p];
        if (pp.state == PhysState::Loading && pp.event) be_->eventSync(pp.event);
    }
    return pollCopies();
}

// ---------------------------------------------------------------------------
// Introspection
// ---------------------------------------------------------------------------
uint8_t * PageManager::hostPageData(int host_slot) { return host_store_.data(host_slot); }

int PageManager::freePhysicalPages() const {
    int n = 0;
    for (const PhysPage & p : phys_)
        if (p.state == PhysState::Free) ++n;
    return n;
}

void PageManager::resetStats() {
    stats_ = Stats{};
}

void PageManager::statsRefresh() const {
    stats_.free_pages = 0;
    stats_.active_pages = 0;
    stats_.loading_pages = 0;
    for (const PhysPage & p : phys_) {
        switch (p.state) {
            case PhysState::Free: ++stats_.free_pages; break;
            case PhysState::Active: ++stats_.active_pages; break;
            case PhysState::Loading: ++stats_.loading_pages; break;
            case PhysState::Retiring: ++stats_.loading_pages; break;
            case PhysState::HostCold: break;
        }
    }
    stats_.host_cold_pages = static_cast<uint64_t>(host_store_.used());
}

const PageManager::Stats & PageManager::stats() const {
    statsRefresh();
    return stats_;
}

} // namespace si
