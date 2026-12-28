// shallow-infra-memory — VramPagePool: physical HBM page pool for runtime
// state (model/backend/storage agnostic).
//
// ARCHITECTURE (single authority, docs/design/09_MEMORY_CORE_ABI_V0.md):
//   * The NexusDB vram-engine (Rust C ABI include/nexusdb_vram_engine.h) is
//     the ONLY authority for logical pages (session/layer/kind/logical_page),
//     tier placement, eviction victims, leases, COW/savepoints and quotas.
//   * VramPagePool owns ONLY physical HBM pages: an anonymous fixed-size page
//     arena + a device-side uint32 generation array (ABA guard).  It holds NO
//     PageKey map and performs NO victim/LRU selection; the authority decides
//     which physical page is retired, in which order, and when a page is
//     spilled back to the Host-RAM/Store tiers.
//   * Physical memory is NOT allocated from the backend directly: init()
//     carves the arena + generation table from the process-wide single
//     VramManager owned by MemoryInstance (one lease, pool 0 "device_arena"),
//     so every HBM byte is accounted in exactly one ledger.
//
// Physical page semantics (docs/design/01 §4.2/§4.3):
//   * states FREE/RESERVED/LOADING/READY/IN_USE/PINNED/SPILLING/EVICTING;
//   * allocPage() hands out a FREE page only (Reserved) and bumps its
//     generation monotonically; the new 4-byte generation word is published
//     on the copy stream (checked H2D; failure rolls back and fails closed);
//   * dirty pages are fail-closed: retire()/final releaseAfter() refuse a
//     dirty page until beginSpill -> poll clears dirty;
//   * every async copy creates its event BEFORE issuing the copy and records
//     it AFTER, so a failure never leaves an untracked in-flight copy;
//     event_query() < 0 is counted (event_errors) and fails closed:
//     Loading -> Reserved, Spilling -> Ready (dirty kept), Evicting stays
//     Evicting until the caller resolves the fence;
//   * busy() is true while any page is not FREE (destroy guard: C ABI
//     returns BUSY instead of freeing memory the GPU may still reference).
#pragma once

#include "backend.hpp"
#include "page_types.hpp"
#include "status.hpp"
#include "vram_manager.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace si::memory {

struct PagePoolConfig {
    uint32_t num_pages = 0;
    size_t page_bytes = 0;    // must be a multiple of alignment
    uint32_t alignment = 256; // power of two; pages are aligned within arena
};

struct PageInfo {
    uint32_t phys = kInvalidPage;
    PageState state = PageState::Free;
    uint32_t generation = 0;   // bumped on every alloc/reuse
    uint32_t refcount = 0;     // acquire/release compute leases
    bool pinned = false;
    bool dirty = false;        // mutable state needing writeback before retire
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
    uint32_t owned_events = 0;  // pool-created in-flight copy events
    uint32_t reserved0 = 0;
    uint64_t alloc_calls = 0;
    uint64_t dirty_retire_rejected = 0;
    uint64_t generation_bumps = 0;
    uint64_t load_calls = 0;
    uint64_t spill_calls = 0;
    uint64_t retire_calls = 0;
    uint64_t copy_failures = 0;  // h2d/d2h/memset failed
    uint64_t event_errors = 0;   // event_create/record/query failed
    uint64_t live_bytes = 0;     // arena + generation table lease bytes
};

class VramPagePool {
public:
    VramPagePool() = default;
    ~VramPagePool();
    VramPagePool(const VramPagePool &) = delete;
    VramPagePool & operator=(const VramPagePool &) = delete;

    // Allocate the arena + generation table from `mgr` (pool 0, single lease)
    // and zero the generation table through backend->memset_device on
    // `copy_stream` (never by writing the device pointer from the CPU).
    MemoryStatus init(const PagePoolConfig & cfg, VramManager * mgr,
                      IMemoryBackend * backend, void * copy_stream,
                      std::string * err);
    // Destroys owned copy events and returns the lease to VramManager.
    // Callers should check busy() first; C ABI destroy returns BUSY.
    void shutdown();
    bool initialized() const { return backend_ != nullptr && num_pages_ > 0; }

    uint32_t numPages() const { return num_pages_; }
    size_t pageBytes() const { return page_bytes_; }
    void * deviceBase() const { return arena_; }
    void * pagePtr(uint32_t phys) const;
    // Device pointer to uint32_t[num_pages]: generation of each physical page.
    const uint32_t * deviceGenerationTable() const { return gen_dev_; }

    // ---- physical page allocation (no key, no eviction policy) -----------
    // FREE -> RESERVED; bumps generation and publishes the word on the copy
    // stream.  Returns kInvalidPage when no FREE page exists or the checked
    // generation H2D fails (the slot stays FREE / unchanged on failure).
    uint32_t allocPage();

    // ---- async load / spill (copy stream, event created first) ------------
    // RESERVED/clean READY -> LOADING; H2D host_src -> page.  Dirty READY
    // pages are fail-closed (refused): the authority must first beginSpill()
    // to write them back, or explicitly discard() them.
    bool beginLoad(uint32_t phys, const void * host_src, size_t bytes);
    // READY (refcount 0, unpinned) -> SPILLING; D2H page -> host_dst.
    bool beginSpill(uint32_t phys, void * host_dst, size_t bytes);
    // Explicit UlaCache swap interface names (no autonomous policy):
    //   promote == beginLoad  (Host RAM -> HBM, async H2D, clean/Reserved only)
    //   demote  == beginSpill (HBM -> Host RAM, async D2H writeback, dirty ok)
    // Only the caller/authority decides when to swap a page; unmapped/FREE,
    // borrowed (InUse/Pinned), dirty-on-promote and tainted pages fail closed.
    bool promote(uint32_t phys, const void * host_src, size_t bytes) {
        return beginLoad(phys, host_src, bytes);
    }
    bool demote(uint32_t phys, void * host_dst, size_t bytes) {
        return beginSpill(phys, host_dst, bytes);
    }

    // ---- compute leases (IN_USE protection) -------------------------------
    bool acquire(uint32_t phys);  // READY -> IN_USE (refcount++); IN_USE ++
    bool release(uint32_t phys);  // refcount--; 0 -> READY/PINNED
    // refcount--; when the last reference drops the page is retired behind
    // `fence_event` (EVICTING) and returns to FREE only when poll() observes
    // the fence ready.  Dirty page: final release refused (fail-closed).
    // The pool never destroys fence_event (caller owns it); nullptr fence
    // means the caller already synchronised (reaped at next poll()).
    bool releaseAfter(uint32_t phys, void * fence_event);
    // Explicit recycle of an unprotected, clean READY page behind a fence.
    bool retire(uint32_t phys, void * fence_event);
    // Explicit authority-driven drop of an unprotected READY/clean-or-dirty
    // page straight back to FREE (dirty content discarded; bypasses
    // writeback).  Refuses InUse/Pinned/Loading/Spilling/Evicting/tainted or
    // pending event/fence.  This is the ONLY way to drop dirty content, and
    // only the NexusDB vram-engine / authority may call it.
    bool discard(uint32_t phys);

    // ---- protection -------------------------------------------------------
    bool markDirty(uint32_t phys);  // READY/IN_USE -> dirty=true
    bool pin(uint32_t phys);
    bool unpin(uint32_t phys);

    // ---- boundary completion ----------------------------------------------
    // Completes LOADING->READY, SPILLING->READY (dirty cleared),
    // EVICTING->FREE where the event/fence is ready; event_query()<0 is
    // counted and fails closed.  Returns transitions completed this call;
    // *out_errors (optional) receives the number of event errors observed.
    uint32_t poll(uint32_t * out_errors = nullptr);
    uint32_t inFlightCopies() const;

    // ---- lifecycle guard / introspection ----------------------------------
    // True while any page is not FREE (or an owned event/fence is pending):
    // C ABI destroy refuses with BUSY until every page is retired and polled.
    bool busy() const;
    bool pageInfo(uint32_t phys, PageInfo * out) const;
    PageState pageState(uint32_t phys) const;
    PagePoolStats stats() const;

private:
    struct Slot {
        PageState state = PageState::Free;
        uint32_t generation = 0;
        uint32_t refcount = 0;
        bool pinned = false;
        bool dirty = false;
        bool tainted = false;     // untracked copy + failed stream_sync
        void * event = nullptr;   // owned copy event (Loading/Spilling)
        bool event_owned = false;
        void * fence = nullptr;   // caller-owned fence (Evicting)
    };

    bool publishGeneration(uint32_t phys, uint32_t generation);
    void releaseOwnedEvent(Slot & s);
    bool quiesceStream() noexcept;
    void resetState();

    VramManager * mgr_ = nullptr;
    uint64_t lease_id_ = 0;
    IMemoryBackend * backend_ = nullptr;
    void * copy_stream_ = nullptr;
    void * arena_ = nullptr;
    uint32_t * gen_dev_ = nullptr;
    std::vector<uint32_t> gen_host_;
    uint32_t num_pages_ = 0;
    size_t page_bytes_ = 0;
    size_t arena_span_ = 0;   // aligned arena bytes inside lease
    size_t gen_bytes_ = 0;
    size_t lease_bytes_ = 0;
    std::vector<Slot> slots_;
    PagePoolStats stats_;
};

}  // namespace si::memory
