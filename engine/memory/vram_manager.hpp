// Shallow Infra engine — memory module: logical VramManager (host-side ledger).
//
// FROZEN INTERFACE (Organizer, 2026-12-27, branch gpu/execution-chain).
//
// Two-layer VRAM architecture (user decision, 2026-12-27):
//   1) LOGICAL manager (this module, engine/memory/): ownership ledger, pools /
//      slabs, Block/Lease/generation, quotas, migration tickets, residency
//      state machine, stats, integration surface for ExpertSlotManager /
//      PageManager / SessionManager.  Model-agnostic engine-core code; it is
//      statically compiled into the standalone engine AND into the
//      shallow-infra-qwen4-core plugin (its EngineRuntime owns the instance).
//   2) PHYSICAL backend (plugins/shallow-infra-backend-hip-gfx906/cpp/
//      gfx906_memory.cpp, C ABI in gfx906_memory_abi.h): the ONLY code that
//      calls hipMalloc / hipFree / hipMemGetInfo and performs copy-stream /
//      event / H2D / D2H / D2D transfers.  engine/gpu_hip.cpp is a thin
//      wrapper over that C ABI; engine/memory/vram_platform_helper.cpp binds
//      VramPlatform hooks to it.  No other module may call hipMalloc/hipFree.
//
// Bundle keeps exactly the two existing plugins (backend-hip-gfx906 and
// qwen4-core); no third memory plugin is added.  RPC (later) stays control
// plane (stats / config query) only; the hot path passes device pointers
// obtained from resident leases directly to kernels.
//
// Budget baseline: MI50 16 GB card = 17163091968 B total (15.984 GiB), about
// 15.493 GiB usable, measured via hipMemGetInfo (never from
// `rocm-smi --showproductname`; the "32GB" series string is a ROCm mislabel).
#pragma once

#include "vram_types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace si {

// ---------------------------------------------------------------------------
// VramManager — process-wide singleton (engine primary process).
// NOT thread-safe unless noted; all control-plane calls happen on the engine
// coordinator thread at session/page/expert-load boundaries.
// ---------------------------------------------------------------------------
class VramManager {
public:
    static VramManager & instance();

    // Initialise with a budget plan + platform hooks.  Allocates every pool
    // eagerly (one physical allocation per pool).  Returns false + *err on
    // validation failure or allocation failure.
    bool init(const VramBudgetPlan & plan, const VramPlatform & platform, std::string * err);
    // Release all pools.  All leases must already be released (tests).
    void shutdown();
    bool initialized() const;
    const VramBudgetPlan & plan() const;

    // --- Control plane: low-frequency allocation ---------------------------
    // Allocate `bytes` from the pool matching `purpose` (first pool declared
    // for that purpose) or from an explicit pool index.  For FixedSlot pools
    // `bytes` is rounded up to slot multiples; the lease records slot_index
    // and offset = slot_index * slot_bytes.  Returns 0 on failure.
    uint64_t alloc(VramOwner owner, VramPurpose purpose, uint32_t session_id,
                   size_t bytes, size_t alignment = 0);
    uint64_t alloc_in_pool(uint32_t pool_index, VramOwner owner, VramPurpose purpose,
                           uint32_t session_id, size_t bytes, size_t alignment = 0);

    // FixedSlot convenience: allocate one slot by index (-1 = first free).
    // Returns 0 on failure.  Used by ExpertCache (slot pools), PageManager
    // (KV pages), GDN state slots.
    uint64_t alloc_slot(uint32_t pool_index, VramOwner owner, uint32_t session_id,
                        int32_t slot_index);

    // --- Lifetime / fencing ------------------------------------------------
    void retain(uint64_t lease_id);        // refcount++
    // refcount--; at 0 the lease moves to retired (still counted as used)
    // until reaped.  Returns true when the lease reached refcount 0.
    bool release(uint64_t lease_id);
    // refcount-- bound to a GPU completion fence (event id from gpu.cpp /
    // gpu_event_*).  Reclaimed only after poll_reap() reports the fence ready.
    bool release_after(uint64_t lease_id, uint64_t fence_event);
    // Reap retired leases whose fence completed.  `event_ready` is typically
    // [h](uint64_t ev){ return gpu_event_ready(h, ev); }; a fence_event of 0
    // means "immediately reapable" (used only when the caller already
    // synchronised).  Returns number of leases reclaimed.
    size_t poll_reap(const std::function<bool(uint64_t)> & event_ready);
    // Reap everything ignoring fences (shutdown / tests only).
    size_t reap_all();

    // --- Residency state machine + migration tickets -----------------------
    // All of these are control-plane, host-side, low-frequency calls.  The
    // hot path only reads lease.ptr (resident device pointer) after the state
    // has reached Ready/Active; it never calls the manager per token.
    bool set_tag(uint64_t lease_id, uint32_t layer, int32_t block_id, int32_t expert_id);
    bool mark_dirty(uint64_t lease_id, bool dirty = true);
    bool is_dirty(uint64_t lease_id) const;
    ResidencyState residency(uint64_t lease_id) const;

    bool activate(uint64_t lease_id);    // Ready -> Active (current compute step)
    bool deactivate(uint64_t lease_id);  // Active -> Ready
    // Start an async load (H2D) / spill (D2H writeback).  The lease enters
    // Loading / Spilling and completes in poll_transitions() once dma_event
    // reports ready (event id from DeviceBackend copy-stream API).  Pinned or
    // Active leases cannot be spilled.  A completed spill clears `dirty`.
    bool begin_load(uint64_t lease_id, uint64_t dma_event);
    bool begin_spill(uint64_t lease_id, uint64_t dma_event);
    // Complete ready Loading/Spilling transitions.  Returns number completed.
    size_t poll_transitions(const std::function<bool(uint64_t)> & event_ready);
    // Speculative (MTP tentative / COW) generation management.
    uint64_t commit_speculative(uint64_t lease_id);                    // keep lease, clear dirty, new generation
    bool rollback_speculative(uint64_t lease_id, uint64_t fence_event); // drop dirty data, retire after fence

    // --- Introspection (host-side, no data-plane call) ---------------------
    bool lease_info(uint64_t lease_id, VramLease * out) const; // also matches retired
    bool lease_valid(uint64_t lease_id) const;                 // live (not retired)
    int32_t refcount(uint64_t lease_id) const;
    bool pin(uint64_t lease_id);      // Ready/Active -> Pinned (blocks spill/release)
    bool unpin(uint64_t lease_id);    // Pinned -> Ready
    bool pinned(uint64_t lease_id) const;
    uint64_t generation(uint64_t lease_id) const;

    // Direct data-plane accessors (called once when wiring kernels, never per token).
    void * pool_base(uint32_t pool_index) const;
    size_t pool_bytes(uint32_t pool_index) const;
    int find_pool(const std::string & name) const; // -1 if absent

    void stats(VramStats * out) const;
    uint32_t live_leases() const;

    // Non-copyable
    VramManager(const VramManager &) = delete;
    VramManager & operator=(const VramManager &) = delete;

private:
    VramManager();
    ~VramManager();
    struct Impl;
    Impl * impl_;
};

} // namespace si