// shallow-infra-memory — VramManager: logical ownership ledger, pool/slab
// allocator, Block/Lease/generation tracking, quotas, migration tickets,
// residency state machine and statistics.
//
// DEPRECATION / COMPATIBILITY BOUNDARY: VramManager is no longer a public
// static-link target; processes must dynamically link the single
// libshallow_infra_memory.so.0 (MemoryInstance/MemoryInstance C ABI owns the
// process-wide ledger).  The residency/migration methods below are legacy
// compatibility only (used by the old VramManager unit tests) and MUST NOT be
// used by new production paths: logical-page residency/eviction authority is
// NexusDB vram-engine (Rust).  Only init/shutdown/pool allocation/lease
// inspection/release_now remain used by the HBM adapter internals.
//
// This is a standalone, model-agnostic and backend-agnostic library target
// (`shallow-infra-memory`) linked as the single shared library:
//   * depends ONLY on IMemoryBackend (alloc/free/copy/event/mem_info) and
//     PoolSpec/StateLayout descriptors — no model constants, no HIP headers;
//   * physical HBM allocation lives in the backend implementation
//     (e.g. plugins/shallow-infra-backend-mi50/cpp/core/gfx906_memory.cpp);
//   * same-process direct calls, zero RPC, zero hot-path overhead;
//   * ONE VramManager may exist per process: MemoryInstance owns the single
//     instance and injects it into the device adapters (VramPagePool /
//     DevicePageTable / SegmentSlotPool / SegmentTable / NexusDB backend
//     adapter); constructing a second live VramManager throws
//     std::logic_error (fail-fast).  Legacy engine code migrates to the
//     MemoryInstance-held manager.
//
// Design & migration semantics: docs/GPU_VRAM_MANAGER_20261227.md.
// Budget baseline: MI50 16 GB card = 17163091968 B total (15.984 GiB), about
// 15.493 GiB usable, measured through IMemoryBackend::memory_info(); never
// derived from a product-name/SKU string.
#pragma once

#include "backend.hpp"
#include "types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace si::memory {

// ---------------------------------------------------------------------------
// VramManager — one instance per engine/process (engine coordinator thread).
// Control-plane only; NOT thread-safe unless noted.  Hot path uses lease.ptr.
// ---------------------------------------------------------------------------
class VramManager {
public:
    VramManager();
    ~VramManager();
    VramManager(const VramManager &) = delete;
    VramManager & operator=(const VramManager &) = delete;

    // Initialise with a budget plan + physical backend.  Eagerly allocates
    // every declared pool through IMemoryBackend::device_alloc().  Returns
    // false + *err on validation failure or allocation failure (zero allocs
    // happen on invalid plans).
    bool init(const BudgetPlan & plan, IMemoryBackend * backend, std::string * err);
    // Convenience: build a plan from a runtime StateLayout (PoolSpec list from
    // layout.to_pool_specs()) with the given device budget/reserve.
    [[deprecated("legacy VramManager compatibility only; authority is NexusDB vram-engine")]]
    bool init_from_layout(const StateLayout & layout, size_t usable_bytes, size_t reserve_bytes,
                          IMemoryBackend * backend, std::string * err);
    // Release all pools (all leases must already be released; tests).
    void shutdown();
    // Process-wide live VramManager count (0 or 1; a second construction throws).
    static uint32_t live_count();
    bool initialized() const;
    const BudgetPlan & plan() const;
    IMemoryBackend * backend() const;

    // --- Control plane: low-frequency allocation ---------------------------
    // Allocate `bytes` from the first pool matching `purpose`, or from an
    // explicit pool index.  FixedSlot pools round up to slot multiples (a
    // lease takes exactly one slot; use alloc_slot for explicit slot control).
    // Returns 0 on failure.  New leases start in ResidencyState::Ready.
    uint64_t alloc(Owner owner, Purpose purpose, uint32_t session_id,
                   size_t bytes, size_t alignment = 0);
    uint64_t alloc_in_pool(uint32_t pool_index, Owner owner, Purpose purpose,
                           uint32_t session_id, size_t bytes, size_t alignment = 0);
    // FixedSlot convenience: allocate one slot by index (-1 = first free).
    uint64_t alloc_slot(uint32_t pool_index, Owner owner, uint32_t session_id,
                        int32_t slot_index = -1);

    // --- Lifetime / fencing ------------------------------------------------
    void retain(uint64_t lease_id);        // refcount++
    // refcount--; at 0 the lease is retired (still counted as used) until
    // reaped.  PINNED / ACTIVE leases are rejected (deactivate/unpin first).
    bool release(uint64_t lease_id);
    // refcount-- bound to a GPU completion fence (event token from
    // DeviceBackend / backend event API); reclaimed only after poll_reap()
    // observes the fence ready (retire_after_event, prevents UAF).
    bool release_after(uint64_t lease_id, uint64_t fence_event);
    // Reap retired leases whose fence completed.  `event_ready` is typically
    // [h](uint64_t ev){ return gpu_event_ready(h, ev); }; fence_event == 0
    // means immediately reapable (caller already synchronised).
    size_t poll_reap(const std::function<bool(uint64_t)> & event_ready);
    size_t reap_all();
    // Immediately release + free a lease whose owner already drained every
    // in-flight copy (adapter teardown).  Refuses live refcount>1 / pinned /
    // Active / non-live leases.
    bool release_now(uint64_t lease_id);

    // --- Residency state machine + migration tickets -----------------------
    // Control-plane host-side calls: set tags / dirty, start async load or
    // spill bound to a copy-stream event token, complete transitions at token
    // / verify-block boundaries.  Never called per token on the hot path.
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool set_tag(uint64_t lease_id, uint32_t layer, int32_t block_id, int32_t expert_id);
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool mark_dirty(uint64_t lease_id, bool dirty = true);
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool is_dirty(uint64_t lease_id) const;
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    ResidencyState residency(uint64_t lease_id) const;

    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool activate(uint64_t lease_id);    // Ready -> Active (current compute step)
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool deactivate(uint64_t lease_id);  // Active -> Ready
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool begin_load(uint64_t lease_id, uint64_t dma_event);   // Ready/Reserved -> Loading -> Ready
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool begin_spill(uint64_t lease_id, uint64_t dma_event);  // Ready -> Spilling -> Ready (clears dirty)
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    size_t poll_transitions(const std::function<bool(uint64_t)> & event_ready);
    // Targeted variant: complete only this lease's pending migration ticket
    // if its bound event is ready (or the lease has no event).  O(log N)
    // instead of the full-ledger scan in poll_transitions(); used on the
    // per-slot expert load completion hot path.  Returns true when a pending
    // transition was completed.
    bool poll_transition(uint64_t lease_id,
                         const std::function<bool(uint64_t)> & event_ready);
    // Speculative (draft verify / COW) generation management.
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    uint64_t commit_speculative(uint64_t lease_id);                     // keep lease, clear dirty, new generation
    [[deprecated("legacy VramManager compatibility API; authority is NexusDB vram-engine")]]
    bool rollback_speculative(uint64_t lease_id, uint64_t fence_event); // drop dirty data, retire after fence

    // --- Introspection -----------------------------------------------------
    bool lease_info(uint64_t lease_id, Lease * out) const; // live or retired
    bool lease_valid(uint64_t lease_id) const;             // live (not retired)
    int32_t refcount(uint64_t lease_id) const;
    bool pin(uint64_t lease_id);      // Ready/Active -> Pinned (blocks spill/release)
    bool unpin(uint64_t lease_id);    // Pinned -> Ready
    bool pinned(uint64_t lease_id) const;
    uint64_t generation(uint64_t lease_id) const;

    // Direct data-plane accessors (called once when wiring kernels).
    void * pool_base(uint32_t pool_index) const;
    size_t pool_bytes(uint32_t pool_index) const;
    int find_pool(const std::string & name) const;

    void stats(Stats * out) const;
    uint32_t live_leases() const;

private:
    struct Impl;
    Impl * impl_;
};

} // namespace si::memory