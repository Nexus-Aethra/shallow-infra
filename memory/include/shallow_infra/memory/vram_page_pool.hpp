// shallow-infra-memory — VramPagePool: fixed-size physical page pool for
// runtime state (KV / indexer / GDN / PLE / MTP), model- and backend-agnostic.
//
// The pool owns one contiguous device arena of `num_pages` identical pages and
// a device-side physical-page generation array used by kernels to reject stale
// page-table entries (ABA guard, see page_types.hpp::deviceLookup).
//
// Semantics (design: docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md §4.3/§5):
//   * page states FREE/RESERVED/LOADING/READY/IN_USE/PINNED/SPILLING/EVICTING
//     map 1:1 onto si::memory::ResidencyState;
//   * every allocation/reuse bumps the page generation monotonically and
//     publishes the 4-byte generation word on the copy stream (FIFO-ordered
//     before any later PTE publish on the same stream);
//   * only READY && refcount == 0 && !pinned && !session_protected &&
//     !dirty && no event/fence pages are eligible as eviction victims;
//     IN_USE / LOADING / SPILLING / PINNED / EVICTING pages are never
//     overwritten;
//   * dirty pages are fail-closed: allocPage/retire/releaseAfter refuse to
//     recycle or evict a dirty page (dirty_victims_skipped /
//     dirty_retire_rejected).  The caller must writeback first:
//     beginSpill -> poll (dirty cleared) -> retire/releaseAfter -> poll;
//   * all H2D/D2H copies run asynchronously on the copy stream and complete in
//     poll() at token boundaries; releaseAfter()/retire() retire a page behind
//     a fence event that the pool never frees itself (caller owns fences);
//   * stats().live_bytes counts the reserved arena + generation table and must
//     be reconciled with VramManager lease bytes by the owner (instance layer).
#pragma once

#include "backend.hpp"
#include "page_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace si::memory {

struct PagePoolConfig {
    uint32_t num_pages = 0;
    size_t page_bytes = 0;
    uint32_t alignment = 256;
};

struct PageInfo {
    uint32_t phys = kInvalidPage;
    PageState state = PageState::Free;
    PageKey key;
    uint32_t generation = 0;   // bumped on every alloc/reuse
    uint32_t refcount = 0;     // acquire/release leases
    bool pinned = false;       // pin protection
    bool dirty = false;        // mutable state needs writeback before drop
    uint64_t lru_step = 0;     // last use clock (LRU victim selection)
};

struct PagePoolStats {
    uint32_t free_pages = 0;
    uint32_t reserved_pages = 0;
    uint32_t loading_pages = 0;
    uint32_t ready_pages = 0;
    uint32_t in_use_pages = 0;
    uint32_t pinned_pages = 0;
    uint32_t spilling_pages = 0;
    uint32_t evicting_pages = 0;
    uint64_t alloc_calls = 0;
    uint64_t evict_calls = 0;
    uint64_t dirty_victims_skipped = 0;
    uint64_t dirty_retire_rejected = 0;
    uint64_t generation_bumps = 0;
    uint64_t load_calls = 0;
    uint64_t spill_calls = 0;
    uint64_t retire_calls = 0;
    size_t live_bytes = 0;
    uint32_t owned_events = 0;  // pool-created in-flight copy events
};

struct EvictedPage {
    PageKey key;
    uint32_t generation = 0;
};

class VramPagePool {
public:
    VramPagePool() = default;
    ~VramPagePool();
    VramPagePool(const VramPagePool &) = delete;
    VramPagePool & operator=(const VramPagePool &) = delete;

    // Allocate the contiguous page arena + device generation array through
    // the abstract IMemoryBackend (the only physical allocation surface).
    bool init(const PagePoolConfig & cfg, IMemoryBackend * backend,
              void * copy_stream, std::string * err);
    void shutdown();
    bool initialized() const { return backend_ != nullptr && num_pages_ > 0; }

    uint32_t numPages() const { return num_pages_; }
    size_t pageBytes() const { return page_bytes_; }
    void * deviceBase() const { return arena_; }
    void * pagePtr(uint32_t phys) const;
    // Device pointer to uint32_t[num_pages]: generation of each physical page.
    const uint32_t * deviceGenerationTable() const { return gen_dev_; }

    // ---- allocation / eviction -------------------------------------------
    // Allocate a page for `key`.  Prefers a FREE page; otherwise evicts the
    // LRU clean READY page that is not protected.  Returns kInvalidPage when
    // no legal victim exists (dirty / IN_USE / PINNED / LOADING / SPILLING /
    // EVICTING / session-protected pages are never stolen).  On eviction
    // *out_evicted (if non-null) receives the victim identity.
    uint32_t allocPage(const PageKey & key, EvictedPage * out_evicted = nullptr);
    // Find the physical page currently bound to `key` (linear scan; POC only).
    uint32_t findPage(const PageKey & key) const;

    // ---- async load / spill (copy stream) --------------------------------
    // RESERVED/READY -> LOADING; H2D host_src -> page on the copy stream.
    bool beginLoad(uint32_t phys, const void * host_src, size_t bytes);
    // READY (refcount 0, unpinned) -> SPILLING; D2H page -> host_dst.
    bool beginSpill(uint32_t phys, void * host_dst, size_t bytes);

    // ---- leases (IN_USE protection) --------------------------------------
    bool acquire(uint32_t phys);              // READY -> IN_USE (refcount++)
    bool release(uint32_t phys);              // refcount--; 0 -> READY/PINNED
    // refcount--; when the last reference drops the page is retired behind
    // `fence_event` (EVICTING) and returns to FREE only when poll() observes
    // the fence ready.  A dirty page is fail-closed: the final release is
    // rejected (dirty_retire_rejected) until writeback cleared dirty.  The
    // pool does not destroy fence_event (caller owns it).
    bool releaseAfter(uint32_t phys, void * fence_event);
    // Explicit recycle of an unprotected CLEAN READY page behind a fence.
    bool retire(uint32_t phys, void * fence_event);

    // ---- protection -------------------------------------------------------
    bool markDirty(uint32_t phys);  // READY/IN_USE -> dirty=true (needs writeback)
    bool pin(uint32_t phys);
    bool unpin(uint32_t phys);
    void setSessionProtected(uint32_t session_id, bool on);
    bool sessionProtected(uint32_t session_id) const;

    // ---- boundary completion ----------------------------------------------
    // Completes LOADING -> READY, SPILLING -> READY (dirty cleared),
    // EVICTING -> FREE for pages whose copy/fence event is ready.
    size_t poll();
    // Number of pages with an in-flight owned copy event.
    uint32_t inFlightCopies() const;

    // ---- introspection ----------------------------------------------------
    bool pageInfo(uint32_t phys, PageInfo * out) const;
    PageState pageState(uint32_t phys) const;
    PagePoolStats stats() const;
    // Victim chosen by the eviction rule (also used by tests).
    bool chooseVictim(uint32_t * out_phys) const;

private:
    void setGeneration(uint32_t phys, uint32_t gen);
    void resetPageForAlloc(uint32_t phys, const PageKey & key);

    IMemoryBackend * backend_ = nullptr;
    void * copy_stream_ = nullptr;
    void * arena_ = nullptr;
    uint32_t * gen_dev_ = nullptr;
    std::vector<uint32_t> gen_host_;
    uint32_t num_pages_ = 0;
    size_t page_bytes_ = 0;
    size_t arena_bytes_ = 0;
    uint64_t clock_ = 1;

    struct Slot {
        PageState state = PageState::Free;
        PageKey key;
        uint32_t generation = 0;
        uint32_t refcount = 0;
        bool pinned = false;
        bool dirty = false;
        uint64_t lru_step = 0;
        void * event = nullptr;   // owned copy event (Loading/Spilling)
        void * fence = nullptr;   // caller-owned fence (Evicting)
        bool event_owned = false;
    };
    std::vector<Slot> slots_;
    std::vector<uint32_t> protected_sessions_;
    PagePoolStats stats_;

    bool eventReady(void * ev) const;
    void releaseOwnedEvent(Slot & s);
};

}  // namespace si::memory