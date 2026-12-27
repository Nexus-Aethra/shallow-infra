// Shallow Infra engine — VramManager v1 public contract.
//
// FROZEN INTERFACE (Organizer, 2026-12-27, branch gpu/execution-chain).
// Implementation: engine/vram_manager.cpp (host-side core, no HIP dependency)
//               + engine/vram_manager_hip.cpp (the ONLY file in the new engine
//                 that calls hipMalloc / hipFree / hipMemGetInfo).
//
// Unified VRAM ownership rule (see docs/GPU_VRAM_MANAGER_20261227.md):
//  * Exactly ONE VramManager exists in the engine primary process.
//  * Only VramManager (through its VramPlatform hooks, implemented in
//    vram_manager_hip.cpp) may call hipMalloc / hipFree.  Modules, plugins,
//    kernels and tests MUST NOT call hipMalloc / hipFree directly; they obtain
//    memory as leases from VramManager and use the returned device pointer.
//  * Control plane == host-side metadata only: lease create / tag / pin /
//    refcount / generation / deferred retire.  Allocation and free happen at
//    low-frequency points (startup prealloc, session create, page alloc,
//    expert slot load), NEVER per token / per layer.
//  * Data plane is direct: kernels receive `lease.ptr` (device pointer) and
//    read/write it with no further VramManager call and no RPC.
//  * Physical pools / quotas / lifetime / stats belong to VramManager.
//    Admission & eviction policy belong to ExpertSlotManager / PageManager /
//    SessionManager; they decide *what* to cache, then request/free leases.
//  * Deferred free: a lease released while the GPU may still read it enters
//    the retired list bound to a completion fence (event id from the
//    DeviceBackend event API).  The manager reclaims it only after
//    poll_reap() observes the fence ready.  Reuse bumps `generation` so
//    stale handles / stale slot_map entries can be detected.
//  * Cross-process plugin groups do NOT share this HBM by default.  v1 GPU hot
//    path stays in the engine primary process (single plugin group).  Any
//    future cross-group split needs an explicit static partition + IPC
//    verification; a per-step central VRAM service process is forbidden.
//
// Memory accounting baseline (2026-12-27 corrected): MI50 has 17163091968 B
// = 15.984 GiB total VRAM (16 GB card), ~15.493 GiB usable; never derive a
// budget from `rocm-smi --showproductname` ("32GB" series string is a ROCm
// SKU mislabel).  Query with hipMemGetInfo() (VramPlatform::query).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace si {

// ---------------------------------------------------------------------------
// Tags
// ---------------------------------------------------------------------------
enum class VramPurpose : uint8_t {
    StaticWeights = 0,   // model weights (mmap/H2D resident, immutable)
    ExpertSlotPool,      // fixed-size MoE expert slots (gate/up/down)
    QsaKvPages,          // QSA paged KV pool (per layer or shared slab)
    GdnStateSlots,       // GDN recurrent state + conv history slots
    IndexerCache,        // QSA indexer raw tail / pooled key cache
    WorkspaceActivations,// per-step scratch / activations (bump arena inside a pool)
    MtpTentative,        // MTP draft verify tentative state / COW pages
    UploadStaging,       // host-visible staging / pinned buffers (mapped, not HBM-leased)
    TestScratch,         // test-only / legacy gpu_alloc compatibility lane
    Custom,              // module-specific, still inside a declared pool
    Count
};

enum class VramOwner : uint8_t {
    Engine = 0,
    DeviceBackend,
    ExpertCache,
    PageManager,
    SessionManager,
    QsaIndexer,
    QsaAttention,
    Vec,
    Gdn,
    Ple,
    Mtp,
    Plugin,
    Test,
    Count
};

enum class VramPoolKind : uint8_t {
    Arena = 0,       // bump / free-list arena; leases are sub-ranges
    FixedSlot = 1,   // fixed-size slots (expert slots, KV pages, GDN state slots)
};

// ---------------------------------------------------------------------------
// Platform hooks: the ONLY place where physical HIP memory is touched.
// Implemented by engine/vram_manager_hip.cpp (HIP) or a fake in CPU tests.
// ---------------------------------------------------------------------------
struct VramPlatform {
    void * ctx = nullptr;
    // Allocate one physical pool block (hipMalloc in the HIP implementation).
    void * (*alloc)(void * ctx, size_t bytes) = nullptr;
    // Free a physical pool block (hipFree).
    void (*free)(void * ctx, void * ptr, size_t bytes) = nullptr;
    // Query device VRAM: free/total bytes (hipMemGetInfo). Optional for tests.
    bool (*query)(void * ctx, size_t * free_bytes, size_t * total_bytes) = nullptr;
};

// HIP platform hooks (defined in engine/vram_manager_hip.cpp).
VramPlatform vram_platform_hip();

// ---------------------------------------------------------------------------
// Budget plan: number/size of pools is derived from ModelSpec + measured
// device VRAM at engine startup.  No model constants live in this header.
// ---------------------------------------------------------------------------
struct VramPoolSpec {
    std::string name;
    VramPurpose purpose = VramPurpose::Custom;
    VramPoolKind kind = VramPoolKind::Arena;
    size_t bytes = 0;       // total pool capacity
    size_t slot_bytes = 0;  // FixedSlot only: bytes per slot (bytes % slot_bytes == 0)
    uint32_t alignment = 256;
};

struct VramBudgetPlan {
    // Measured device usable budget, e.g. min(hipMemGetInfo free, 15.493 GiB)
    // minus reserve_bytes.  Pools' bytes must sum <= usable_bytes.
    size_t usable_bytes = 0;
    size_t reserve_bytes = 0;
    std::vector<VramPoolSpec> pools;
};

// ---------------------------------------------------------------------------
// Lease: control-plane handle + direct data-plane pointer.
// ---------------------------------------------------------------------------
struct VramLease {
    uint64_t id = 0;             // 0 = invalid
    uint32_t pool_index = 0;
    int32_t slot_index = -1;     // FixedSlot: slot index; Arena: -1
    size_t offset = 0;           // bytes from pool base
    size_t bytes = 0;
    void * ptr = nullptr;        // pool base + offset (device pointer on HIP)
    uint64_t generation = 0;     // bumped when the same slot/range is reused
    VramPurpose purpose = VramPurpose::Custom;
    VramOwner owner = VramOwner::Engine;
    uint32_t session_id = 0;     // 0 = process/global
};

struct VramPoolStats {
    std::string name;
    VramPurpose purpose = VramPurpose::Custom;
    VramPoolKind kind = VramPoolKind::Arena;
    size_t capacity_bytes = 0;
    size_t used_bytes = 0;        // leased + retired-but-unreaped
    size_t retired_bytes = 0;
    size_t peak_bytes = 0;
    uint32_t live_leases = 0;
    uint32_t live_slots = 0;      // FixedSlot pools
};

struct VramStats {
    size_t usable_bytes = 0;
    size_t reserve_bytes = 0;
    size_t pool_total_bytes = 0;
    size_t used_bytes = 0;
    size_t peak_bytes = 0;
    size_t retired_bytes = 0;
    uint64_t alloc_calls = 0;     // low-frequency control-plane calls only
    uint64_t release_calls = 0;
    uint64_t reap_calls = 0;
    uint64_t generation_bumps = 0;
    uint32_t live_leases = 0;
    uint32_t retired_leases = 0;
    std::vector<VramPoolStats> pools;
};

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

    // --- Introspection (host-side, no data-plane call) ---------------------
    bool lease_info(uint64_t lease_id, VramLease * out) const; // also matches retired
    bool lease_valid(uint64_t lease_id) const;                 // live (not retired)
    int32_t refcount(uint64_t lease_id) const;
    bool pin(uint64_t lease_id);      // mark pinned (expert cache / COW protection)
    bool unpin(uint64_t lease_id);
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