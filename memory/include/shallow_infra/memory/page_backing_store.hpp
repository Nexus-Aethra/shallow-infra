// shallow-infra-memory — IPageBackingStore: storage-agnostic boundary between
// the HBM page/table core and the logical-page authority.
//
// Layering (docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md §2A, §4.7):
//   * shallow-infra-memory owns ONLY the HBM physical tier:
//       VramPagePool  — physical HBM pages, 8-state machine, copy events,
//                       fences, dirty fail-closed, page generations;
//       DevicePageTable / SegmentTable — device-side active mapping tables
//                       (double-buffered PTE publish / commit / fence);
//       VramManager   — logical lease ledger (unchanged single instance).
//   * IPageBackingStore (THIS interface) is the logical-page authority:
//       logical page ids / extents, host backing & pinned pointers,
//       load/store/spill/evict, savepoint / COW metadata, quotas & stats.
//     It is implemented OUTSIDE this library, by the embedded NexusDB adapter
//     (shallow-infra-store / NexusDB via its C ABI): logical page structure,
//     host tier, NVMe extension and persistence live there.  The memory
//     library defines the interface ONLY — it never implements persistence,
//     WAL, prefix cache or file page storage itself.
//   * DevicePageTable is an HBM active PTE snapshot (phys_page + generation);
//     the logical-page identity authority for a key is the backing store.
//
// Hot-path rule: every method here is CONTROL PLANE.  It is called at token
// boundaries / batch commits / CPU predictor scheduling — never inside the
// per-token GPU kernel path, never once per token.  No per-token SQL, JSON,
// Vec deserialization or WAL fsync is allowed through this interface.
//
// Thread-safety: control-plane single-threaded (same owner as VramManager);
// adapters may internally synchronize with their async I/O threads.  `poll()`
// is the only callback expected from boundary loops.
#pragma once

#include "page_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace si::memory {

// Interface revision implemented by adapters (major must match).
constexpr uint32_t kPageBackingStoreApiVersion = 0;

// Per-extent metadata returned by the authority.  `host_ptr` is only valid
// while the extent is pinned through pinHost(); it is the pinned host backing
// pointer (CPU-visible memory managed by the adapter/NexusDB host tier).
struct PageBackingInfo {
    uint64_t extent_id = 0;
    size_t bytes = 0;
    uint32_t generation = 0;   // authority generation (stale detection)
    bool resident = false;     // host backing present (RAM / NVMe mapped)
    bool dirty = false;        // modified vs persistent authority bytes
    bool pinned = false;       // host backing pinned (host_ptr valid)
    bool persistent = false;   // durable copy exists in the authority store
    void * host_ptr = nullptr; // pinned host backing pointer (else nullptr)
};

struct PageBackingQuota {
    size_t host_bytes_limit = 0;        // pinned/resident host tier budget (0 = unlimited)
    size_t persistent_bytes_limit = 0;  // store tier budget (0 = unlimited)
};

struct PageBackingStats {
    uint64_t extents = 0;
    uint64_t resident_extents = 0;
    uint64_t pinned_extents = 0;
    uint64_t dirty_extents = 0;
    uint64_t load_calls = 0;
    uint64_t store_calls = 0;
    uint64_t spill_calls = 0;
    uint64_t evict_calls = 0;
    uint64_t savepoint_calls = 0;
    uint64_t cow_clone_calls = 0;
    uint64_t generation_bumps = 0;
    size_t resident_bytes = 0;
    size_t persistent_bytes = 0;
};

// Logical page authority abstraction.  Implemented by the embedded NexusDB
// adapter (shallow-infra-store); the memory library ships only this contract
// (plus a test mock under memory/tests/).
class IPageBackingStore {
public:
    virtual ~IPageBackingStore() = default;

    // Adapter identity / ABI revision (must equal kPageBackingStoreApiVersion).
    virtual const char * name() const = 0;
    virtual uint32_t apiVersion() const { return kPageBackingStoreApiVersion; }

    // ---- extent identity (authority-owned logical page ids) ---------------
    // Create (or return existing) extent for a logical PageKey with `bytes`
    // capacity.  `*out_extent_id` must be non-zero on success.
    virtual bool createExtent(const PageKey & key, size_t bytes,
                              uint64_t * out_extent_id, std::string * err) = 0;
    virtual bool findExtent(const PageKey & key,
                            uint64_t * out_extent_id) const = 0;
    virtual bool dropExtent(uint64_t extent_id, std::string * err) = 0;
    virtual bool extentInfo(uint64_t extent_id, PageBackingInfo * out) const = 0;

    // ---- host backing / pinned pointers -----------------------------------
    // Pins the host backing of `extent_id` and returns its CPU-visible
    // pointer (loads from the authority store if needed).  Valid until
    // unpinHost() / evict().  On failure *out_ptr stays nullptr.
    virtual bool pinHost(uint64_t extent_id, void ** out_ptr, size_t * out_bytes,
                         std::string * err) = 0;
    virtual bool unpinHost(uint64_t extent_id) = 0;

    // ---- load / store / spill / evict -------------------------------------
    // load: make the extent resident in host backing (no-op if resident).
    virtual bool load(uint64_t extent_id, std::string * err) = 0;
    // store: write `bytes` of host data into the authority for the extent
    // (marks dirty; durability / WAL batching / transaction policy is the
    // adapter's business, never forced per call unless the adapter chooses).
    virtual bool store(uint64_t extent_id, const void * host_src, size_t bytes,
                       std::string * err) = 0;
    // spill: writeback of a dirty HBM page into the host backing tier
    // (keeps the extent resident; adapter may stage to RAM or NVMe).
    virtual bool spill(uint64_t extent_id, const void * host_src, size_t bytes,
                       std::string * err) = 0;
    // evict: the HBM copy of the extent is being released (page returns
    // FREE); authority may drop HBM residency accounting and/or host cache.
    virtual bool evict(uint64_t extent_id, std::string * err) = 0;

    // ---- savepoint / COW metadata -----------------------------------------
    // Savepoints scope speculative state (draft verify / COW) in the
    // authority; rollback restores metadata/backing visibility, release
    // discards the savepoint.
    virtual bool createSavepoint(uint64_t * out_savepoint_id,
                                 std::string * err) = 0;
    virtual bool rollbackToSavepoint(uint64_t savepoint_id,
                                     std::string * err) = 0;
    virtual bool releaseSavepoint(uint64_t savepoint_id,
                                  std::string * err) = 0;
    // COW clone: new extent sharing bytes with `src_extent_id` until either
    // side is modified.  Returns the clone extent id (authority-assigned).
    virtual bool cowCloneExtent(uint64_t src_extent_id, uint64_t * out_extent_id,
                                std::string * err) = 0;

    // ---- quota / stats / completion ---------------------------------------
    virtual bool quota(PageBackingQuota * out) const = 0;
    virtual bool setQuota(const PageBackingQuota & quota,
                          std::string * err) = 0;
    virtual void stats(PageBackingStats * out) const = 0;
    // Async completions (adapter-optional).  Returns number of completed ops.
    virtual size_t poll() { return 0; }
};

}  // namespace si::memory