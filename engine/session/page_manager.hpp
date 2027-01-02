// Shallow Infra W4 — paged KV manager (per attention layer).
//
// One PageManager instance owns the paged KV geometry of ONE attention layer
// and all sessions sharing that layer's physical HBM page pool.  The engine
// creates one instance per trunk Attention layer (and one per MTP draft
// block if desired); SessionManager attaches them by layer index.  This
// per-layer choice keeps kv_dim / page_bytes / page_tokens fixed inside an
// instance and matches the W2 paged-attention kernel's single block table.
//
// Layout / geometry (all runtime parameters from ModelSpec + constructor):
//   * A logical page holds page_tokens tokens of K and V:
//       page_bytes = page_tokens * 2 * kv_dim * kv_elem_bytes
//     with K region first [page_tokens][kv_dim], then V region.
//   * The HBM active pool is one contiguous device allocation of
//     active_pool_pages physical pages; physical page p starts at
//     pool_base + p * page_bytes.  Physical ids are NOT identity-mapped to
//     logical pages; the per-session block table is the indirection.
//   * The host cold tier is a HostPageStore of host_cold_pages slots.  Pages
//     evicted from the HBM pool are D2H-copied there (or dropped when the
//     cold tier is disabled / full) and can be H2D-prefetched back.
//
// Block table for W2:
//   PageTable::bt_dev[2] are two device int32 arrays of max_logical_pages
//   entries (logical page -> physical page, -1 = unmapped).  They are
//   double-buffered so an asynchronous upload of the next table never
//   overwrites a table still in flight on the copy stream.  W2 kernels read
//   block_table_device() and must order themselves after block_table_event()
//   via gpu_event_wait_compute() when the event is nonzero.
//
// Copy semantics: every H2D/D2H/D2D move goes through ICopyBackend async calls
// and returns an event; PageManager never performs a per-token host sync.
// poll_copies()/poll_block_table() advance completion state at token / verify
// boundaries (W5 controls the boundary).
//
// MTP verify transactions:
//   begin_tentative(session) snapshots the logical->physical mapping and
//   enters copy-on-write mode for that session.  Before W2 writes a
//   pre-existing tail page during a verify block, W5 calls cow_touch_page();
//   the page is D2D-copied to a fresh physical page and the table is remapped,
//   leaving the pre-tentative page untouched.  rollback_tentative() restores
//   the mapping and recycles every page allocated / COW-copied during the
//   transaction; commit_tentative() keeps them.  Pages of a tentative session
//   are protected from LRU eviction for the transaction's duration.
#pragma once

#include "session/kv_page_store.hpp"
#include "session/vram_lease.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace si {

struct PageManagerConfig {
    int page_tokens = 16;        // AttentionSpec.page_tokens
    int kv_dim = 0;              // AttentionSpec.kv_dim() = n_kv_heads * head_dim
    int kv_elem_bytes = 4;       // 4 = f32, 2 = f16 (AttentionSpec.kv_dtype)
    int max_logical_pages = 0;   // per-session cap; ceil(max_positions / page_tokens)
    int active_pool_pages = 0;   // shared HBM physical pages (hot + prefetch)
    int host_cold_pages = 0;     // host cold slots; 0 = evict-and-drop
    int pin_tail_pages = 0;      // always-pinned newest logical pages per session
    // Trunk layer index used to name the w4_kv_L<layer> FixedSlot pool in
    // VramManager mode.  Ignored by the mock backend.
    int layer_id = -1;
    // When true, prefetch allocations are allowed to evict LRU pages even if
    // the pool is fully busy (default true); false makes prefetch_plan return
    // Miss ops instead of evicting.
    bool prefetch_may_evict = true;
};

enum class PageCopyKind : uint8_t {
    H2D = 0,     // host cold slot -> HBM physical page (prefetch)
    D2H = 1,     // HBM physical page -> host cold slot (eviction)
    D2D_COW = 2, // HBM page -> fresh HBM page (tentative copy-on-write)
    MISS = 3,    // no resident/host copy; caller (NexusDB adapter) must fill
};

struct PageCopyOp {
    PageCopyKind kind = PageCopyKind::MISS;
    int session = -1;
    int logical_page = -1;
    int phys_page = -1;
    int host_slot = -1;
    size_t bytes = 0;
    void * dev_dst = nullptr;
    const void * dev_src = nullptr;
    void * host_dst = nullptr;
    const void * host_src = nullptr;
    uint64_t event = 0;
    bool executed = false;
};

// Per-session logical page table + double-buffered device block table.
// Owned by PageManager; SessionState holds a non-owning pointer.
struct PageTable {
    int session_id = -1;
    int max_logical_pages = 0;
    std::vector<int32_t> phys;       // logical page -> physical page, -1 unmapped
    int logical_pages = 0;           // high-water count of logical pages
    int tokens_valid = 0;            // valid tokens represented in the table
    int pin_tail_pages = 0;

    // Device block-table double buffer.
    int32_t * bt_dev[2] = {nullptr, nullptr};
    // Compute-stream pinned ring for block_table uploads (avoids copy_stream H2D backlog).
    static constexpr int kBtRingN = 32;
    int32_t * bt_ring_dev = nullptr;
    uint64_t bt_ring_lease = 0;
    void * bt_ring_pin = nullptr;
    size_t bt_ring_stride = 0;
    uint64_t bt_ring_ev[kBtRingN] = {0};
    int bt_ring_idx = 0;
    int32_t * bt_cur_dev = nullptr;
    uint64_t bt_lease[2] = {0, 0};   // VramManager arena leases (0 = mock)
    std::vector<int32_t> bt_host;
    int bt_active = 0;               // buffer currently returned to kernels
    uint64_t bt_event[2] = {0, 0};   // upload event per buffer (0 = none)
    bool bt_dirty = true;

    // Tentative / COW bookkeeping.
    bool cow_active = false;
    std::vector<int32_t> cow_snapshot_phys;
    int cow_snapshot_logical_pages = 0;
    std::vector<int> cow_new_phys;    // pages allocated or COW-copied in transaction
    std::vector<int> cow_shadow_phys; // original pages replaced by COW copies
};

class PageManager {
public:
    // gpu == nullptr -> mock host-memory backend (CPU tests / planning mode).
    // vram == nullptr -> mock mode (no VramManager leases); otherwise every
    // physical page / block table is leased from the named w4_kv_L<layer>
    // FixedSlot pool + w4_control Arena.
    PageManager(PageManagerConfig cfg, GpuHandle * gpu = nullptr,
                mem::VramManager * vram = nullptr);
    // Share a backend (SessionManager creates one shared backend and hands the
    // same shared_ptr to every PageManager / ExpertCache / PredictorBridge).
    PageManager(PageManagerConfig cfg, std::shared_ptr<ICopyBackend> backend,
                mem::VramManager * vram = nullptr);
    ~PageManager();

    PageManager(const PageManager &) = delete;
    PageManager & operator=(const PageManager &) = delete;

    const PageManagerConfig & config() const { return cfg_; }
    size_t pageBytes() const { return page_bytes_; }
    ICopyBackend & backend() { return *be_; }
    const ICopyBackend & backend() const { return *be_; }

    // ---- table lifecycle (one table per session) ----
    bool createTable(int session_id);
    bool destroyTable(int session_id);
    PageTable * table(int session_id);
    const PageTable * table(int session_id) const;
    std::vector<int> session_ids() const;

    // ---- growth / append / truncate ----
    // Ensure the table maps enough logical pages to hold n_tokens tokens.
    // Returns the number of logical pages (>=0), or -1 on pool exhaustion.
    int ensureTokens(int session_id, int n_tokens);
    // Same as ensureTokens but also records tokens_valid = n_tokens.
    int appendTokens(int session_id, int n_tokens);
    // Truncate to n_tokens: logical pages strictly beyond
    // ceil(n_tokens/page_tokens) are unmapped and their physical pages are
    // recycled (data dropped).  The partial tail page is retained.  Returns
    // false for an unknown session.
    bool truncate(int session_id, int n_tokens);

    // Mapping accessor (host metadata; -1 if unmapped).
    int32_t physicalPage(int session_id, int logical_page) const;
    // LRU touch for a mapped logical page.
    void touch(int session_id, int logical_page);
    // Pin the newest n logical pages of a session (LRU victim skip).
    void setPinTail(int session_id, int n_pages);

    // ---- shared pages / branch tables (cross-session prefix reuse) --------
    // Physical pages carry a reference count over all table mappings.  A
    // branch table is an immutable snapshot of a session table's prefix
    // mapping (logical page -> physical page); its references pin those
    // physical pages so another session can truncate/overwrite its own table
    // without corrupting the cached prefix.  Writing a page with refcount>1
    // or branch refs through cowTouchPage() transparently copy-on-writes.
    bool createBranch(int branch_id, int session_id, int n_tokens);
    // Replace the session table's mapping with the branch snapshot truncated
    // to n_tokens (n_tokens < 0 uses the branch's captured token count).
    bool restoreBranch(int session_id, int branch_id, int n_tokens = -1);
    bool destroyBranch(int branch_id);
    bool branchExists(int branch_id) const;
    int branchTokensValid(int branch_id) const;
    int branchLogicalPages(int branch_id) const;
    int32_t branchPhysicalPage(int branch_id, int logical_page) const;
    size_t branchCount() const;
    int physicalPageRefCount(int phys) const;
    int physicalPageBranchRefCount(int phys) const;
    bool logicalPageShared(int session_id, int logical_page) const;

    // ---- device block table (W2 contract) ----
    // Upload bt_host to the inactive device buffer asynchronously.  Returns
    // the copy event (0 on failure); the kernel must wait it before reading
    // block_table_device().  The active buffer index switches immediately so
    // a second flush targets the other buffer (in-flight safety).
    // Upload the logical->physical block table asynchronously.  When only_dirty
    // is true and no logical->physical mapping has changed since the last upload,
    // returns 0 without uploading: the current device block table is already up
    // to date and prior compute-stream work is already ordered after its upload.
    uint64_t flushBlockTableAsync(int session_id, bool only_dirty = false);
    // Device int32[max_logical_pages] pointer for the latest flushed buffer.
    const int32_t * blockTableDevice(int session_id) const;
    uint64_t blockTableEvent(int session_id) const;
    // Non-blocking completion poll; releases finished upload events.
    bool pollBlockTable(int session_id);
    // Host-side mirror of the block table (tests / metadata); refreshed from
    // the current logical mapping on every call.
    const std::vector<int32_t> & blockTableHost(int session_id);

    // ---- prefetch / eviction copies ----
    // Plan H2D ops for the given logical pages.  Resident pages are hits
    // (touched); host-cold pages become H2D ops; never-allocated pages become
    // MISS ops (caller fills from the NexusDB/host tier).  Does not execute.
    std::vector<PageCopyOp> prefetchPlan(int session_id,
                                        const std::vector<int> & logical_pages);
    // Execute ops produced by prefetchPlan() (or eviction ops) on the backend;
    // fills op.event.  D2H eviction ops are generated internally by allocation.
    std::vector<PageCopyOp> applyCopies(std::vector<PageCopyOp> ops);
    // Poll all in-flight physical-page copies and transition page states.
    // Returns true when every copy has completed.
    bool pollCopies();
    // Wait (host boundary) for all in-flight page copies.
    bool waitCopies();
    // Non-blocking copy fence for decode/compute consumers: enqueues compute-stream
    // waits (eventWaitCompute) for any in-flight Loading page copies so subsequent
    // compute-stream kernels cannot race them, then advances page state machines via
    // non-blocking pollCopies().  Never calls eventSync / blocks the host.  Returns
    // false only if an API call failed, NOT when copies are still in flight.
    bool drainCopiesOnComputeStream();

    // ---- tentative / COW transaction (MTP verify) ----
    bool beginTentative(int session_id);
    bool commitTentative(int session_id);
    bool rollbackTentative(int session_id);
    // Before W2 writes a pre-existing mapped page inside a tentative
    // transaction (and for shared/branch-pinned pages outside a transaction):
    // COW-copy it to a fresh physical page and remap.  Exclusive pages outside
    // a transaction are a no-op.  Returns the backing physical page (>= 0),
    // -2 when the logical page is not mapped yet (safe before appendTokens),
    // or -1 on COW allocation/copy failure (caller must not write the page).
    int cowTouchPage(int session_id, int logical_page);

    // ---- host cold tier access (tests / W5 host tier) ----
    uint8_t * hostPageData(int host_slot);
    int hostColdUsed() const { return host_store_.used(); }
    int hostColdCapacity() const { return host_store_.capacity(); }

    // ---- pool introspection ----
    void * poolDevicePtr() const { return pool_dev_; }
    size_t poolBytes() const { return pool_bytes_; }
    int activePoolPages() const { return cfg_.active_pool_pages; }
    int freePhysicalPages() const;
    // VramManager lease id backing physical page p (0 in mock mode / free).
    uint64_t physicalLeaseId(int phys) const;
    // Boundary poll: complete spill/load tickets and reap fence-ready leases
    // (also called internally at copy completion).  Returns recycled pages.
    size_t reapLeases();
    bool vramMode() const { return broker_.vram(); }

    struct Stats {
        uint64_t active_pages = 0;
        uint64_t free_pages = 0;
        uint64_t loading_pages = 0;
        uint64_t host_cold_pages = 0;
        uint64_t evictions_to_host = 0;
        uint64_t evictions_dropped = 0;
        uint64_t prefetch_hits = 0;
        uint64_t prefetch_loads = 0;
        uint64_t prefetch_misses = 0;
        uint64_t h2d_bytes = 0;
        uint64_t d2h_bytes = 0;
        uint64_t cow_pages = 0;
        uint64_t tentative_begins = 0;
        uint64_t tentative_rollbacks = 0;
        uint64_t truncations = 0;
        uint64_t block_table_uploads = 0;
        uint64_t alloc_failures = 0;
        uint64_t branches_created = 0;
        uint64_t branches_restored = 0;
        uint64_t branches_destroyed = 0;
        uint64_t shared_cow_pages = 0;
    };
    const Stats & stats() const;
    void resetStats();

private:
    enum class PhysState : uint8_t {
        Free = 0, Active = 1, Loading = 2, HostCold = 3, Retiring = 4
    };

    struct PhysPage {
        PhysState state = PhysState::Free;
        int owner_session = -1;
        int logical_page = -1;
        int host_slot = -1;
        uint64_t lru_step = 0;
        uint64_t event = 0;
        bool copy_to_host = false; // Loading: D2H eviction (vs H2D prefetch)
        uint64_t lease_id = 0;     // VramManager slot lease (0 = mock)
        bool retiring = false;     // lease retired, awaiting fence/reap
        int refcount = 0;          // table mappings referencing this page
        int branch_refs = 0;       // branch-table references (pin; no evict)
    };

    struct BranchTable {
        int id = -1;
        int source_session = -1;
        int logical_pages = 0;
        int tokens_valid = 0;
        std::vector<int32_t> phys;
    };

    PageManagerConfig cfg_;
    size_t page_bytes_ = 0;
    std::shared_ptr<ICopyBackend> be_;
    VramLeaseBroker broker_;
    std::string pool_name_;
    HostPageStore host_store_;
    void * pool_dev_ = nullptr;
    size_t pool_bytes_ = 0;

    std::unordered_map<int, std::unique_ptr<PageTable>> tables_;
    std::unordered_map<int, std::unique_ptr<BranchTable>> branches_;
    std::vector<PhysPage> phys_;
    std::vector<int> free_list_;
    // (session, logical_page) -> host cold slot for evicted pages.
    std::unordered_map<uint64_t, int> cold_index_;
    uint64_t lru_clock_ = 1;
    mutable Stats stats_;
    std::unordered_set<int> tentative_sessions_;

    static uint64_t coldKey(int session, int logical_page) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(session)) << 32) |
               static_cast<uint32_t>(logical_page);
    }

    PageTable * requireTable(int session_id);
    void init();
    int allocPhysical(int session_id, int logical_page); // may evict; -1 fail
    int evictVictim(int protected_session);
    void releasePhysical(int phys, uint64_t fence_event = 0);
    // Drop one mapping reference (branch_refs too when branch==true); when
    // the last reference goes away the physical page is released (batched by
    // callers that drop many references via defer_reap).
    void dropPageRef(int phys, bool branch, bool defer_reap = false);
    void freeSessionCold(int session_id);
    PageTable * findTableMapping(int phys, int * logical_out = nullptr) const;
    void acquirePageLease(int phys, int session_id, int logical_page);
    size_t reapRetired();
    void syncBlockTableHost(PageTable & t);
    void destroyTableResources(PageTable & t);
    void statsRefresh() const;
};

} // namespace si
