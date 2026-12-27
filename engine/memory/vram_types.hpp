// Shallow Infra engine — memory module: VramManager shared types.
//
// Model-agnostic engine-core memory types (compiled into the standalone
// engine and the shallow-infra-qwen4-core plugin).  No HIP dependency here.
// Design: docs/GPU_VRAM_MANAGER_20261227.md.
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

// Residency state machine for a leased region (HBM side; host backing lives
// in the HostBacking / Store implementation owned by the policy modules).
//   Free     : not owned by any lease / reclaimed
//   Reserved : lease allocated, physical range reserved, not loaded yet
//   Loading  : async H2D (load) in flight on copy stream; completes via
//              poll_transitions() when the bound event is ready
//   Ready    : resident, contents valid, not currently being computed on
//   Active   : resident and in use by the current compute step (must not be
//              spilled/evicted until deactivated)
//   Pinned   : protected from eviction (e.g. resident expert in current/predicted
//              set, COW-protected page, indexer hot cache); must be unpinned
//              before spill/release
//   Evicting : deferred retire / eviction waiting for a fence (retire_after_event)
//   Spilling : async D2H writeback in flight; completes via poll_transitions()
enum class ResidencyState : uint8_t {
    Free = 0,
    Reserved,
    Loading,
    Ready,
    Active,
    Pinned,
    Evicting,
    Spilling,
    Count
};
inline uint32_t residency_state_index(ResidencyState s) { return static_cast<uint32_t>(s); }
const char * residency_state_name(ResidencyState s);

// Host backing contract (host page / host expert tier canonical copies).
// Policy modules (PageManager / ExpertCache / SessionManager) implement this
// over pinned host memory; VramManager only tracks the HBM side and the
// migration tickets.  All transfers are asynchronous on the copy stream and
// return an event id (0 = failed / immediate).
class HostBacking {
public:
    virtual ~HostBacking() = default;
    virtual const char * name() const = 0;             // "host-page-store" / "expert-host-tier" / "mock"
    virtual void * alloc_host(size_t bytes, bool pinned) = 0;
    virtual void free_host(void * ptr, size_t bytes) = 0;
    // Enqueue H2D into a resident lease at [dst_offset, dst_offset+bytes);
    // returns copy-stream event id usable with begin_load()/poll_transitions().
    virtual uint64_t load_to_device(uint64_t dst_lease_id, size_t dst_offset,
                                    const void * host_ptr, size_t bytes) = 0;
    // Enqueue D2H writeback from a lease at [src_offset, src_offset+bytes);
    // returns copy-stream event id usable with begin_spill()/poll_transitions().
    virtual uint64_t store_from_device(void * host_ptr, uint64_t src_lease_id,
                                       size_t src_offset, size_t bytes) = 0;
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
                               // (and on commit_speculative)
    VramPurpose purpose = VramPurpose::Custom;
    VramOwner owner = VramOwner::Engine;
    uint32_t session_id = 0;     // 0 = process/global
    // --- migration / residency metadata (set via set_tag / mark_dirty) -----
    uint32_t layer = 0;          // model layer index (0 = n/a)
    int32_t block_id = -1;       // KV logical page / block id (-1 = n/a)
    int32_t expert_id = -1;      // expert id for slot pools (-1 = n/a)
    ResidencyState state = ResidencyState::Ready;
    bool dirty = false;          // mutable state (KV/GDN/indexer) needs writeback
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
    uint32_t state_counts[static_cast<uint32_t>(ResidencyState::Count)] = {};
};


} // namespace si
