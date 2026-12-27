// shallow-infra-memory — model-agnostic, backend-agnostic GPU memory library.
//
// Shared value types: ownership tags, pool/state-layout descriptors, leases
// (Block/Lease/generation), residency states, stats, and the HostBacking
// contract used by policy modules (KV page store, expert host tier, ...).
//
// Rules:
//  * No model constants (no Qwen4 layer/head/expert numbers); geometry arrives
//    at runtime via PoolSpec / StateLayout built from a model config.
//  * No backend/GPU headers here (no HIP, no CUDA).  Physical capabilities come
//    from IMemoryBackend (backend.hpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace si::memory {

// ---------------------------------------------------------------------------
// Tags
// ---------------------------------------------------------------------------
enum class Purpose : uint8_t {
    StaticWeights = 0,   // immutable weights resident in HBM
    ExpertSlotPool,      // fixed-size MoE expert slots (gate/up/down)
    KVCachePages,        // paged KV cache pool (QSA / any attention)
    RecurrentStateSlots, // recurrent state + conv history slots (GDN / SSM)
    IndexerCache,        // sparse-attention indexer raw tail / pooled keys
    WorkspaceActivations,// per-step scratch / activations
    SpeculativeState,    // MTP / draft verify tentative state + COW pages
    UploadStaging,       // host-visible staging / pinned buffers
    TestScratch,         // test-only / legacy compatibility lane
    Custom,
    Count
};

enum class Owner : uint8_t {
    Engine = 0,
    DeviceBackend,
    ExpertCache,
    PageManager,
    SessionManager,
    Indexer,
    Attention,
    VectorOps,
    RecurrentOps,
    EmbeddingOps,
    Speculative,
    Plugin,
    Test,
    Count
};

enum class PoolKind : uint8_t {
    Arena = 0,       // free-list arena; leases are sub-ranges
    FixedSlot = 1,   // fixed-size slots (expert slots, KV pages, state slots)
};

// Residency state machine for a leased region on the device (HBM) side.
//   Free     : not owned by any lease / reclaimed
//   Reserved : lease allocated, physical range reserved, not loaded yet
//   Loading  : async H2D load in flight; completed by poll_transitions()
//   Ready    : resident, contents valid, not being computed on
//   Active   : resident and in use by the current compute step
//   Pinned   : protected from eviction; must be unpinned before spill/release
//   Evicting : deferred retire waiting for a fence (retire_after_event)
//   Spilling : async D2H writeback in flight; completes and clears dirty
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

// ---------------------------------------------------------------------------
// Pool / state-layout descriptors (built at runtime from the model config)
// ---------------------------------------------------------------------------
struct PoolSpec {
    std::string name;                 // unique pool name, e.g. "kv_pages.layer07"
    Purpose purpose = Purpose::Custom;
    PoolKind kind = PoolKind::Arena;
    size_t bytes = 0;                 // total pool capacity
    size_t slot_bytes = 0;            // FixedSlot only: bytes per slot
    uint32_t alignment = 256;
};

struct BudgetPlan {
    // Device usable budget: measured via IMemoryBackend::memory_info(), minus
    // reserve_bytes.  Pool bytes + reserve must be <= usable_bytes.
    size_t usable_bytes = 0;
    size_t reserve_bytes = 0;
    std::vector<PoolSpec> pools;
};

// One runtime state-layout entry (derived from ModelConfig + runtime params:
// e.g. one KV page, one recurrent-state slot, one expert slot, per layer).
struct StateLayoutEntry {
    std::string name;
    Purpose purpose = Purpose::Custom;
    size_t element_bytes = 0;         // bytes per slot/page/state element
    size_t element_count = 0;         // number of slots/pages
    uint32_t layer = 0;               // model layer index (0 = n/a)
    uint32_t alignment = 256;
    bool slab = false;                // true = Arena slab, false = FixedSlot pool
};

struct StateLayout {
    std::string model_name;           // e.g. "qwen4-35b-a3b", "tiny-synth"
    std::string model_family;         // adapter/family tag (informational)
    std::vector<StateLayoutEntry> entries;

    size_t total_bytes() const {
        size_t t = 0;
        for (const auto & e : entries) t += e.element_bytes * e.element_count;
        return t;
    }
    // Convert this layout into PoolSpec list (one pool per entry; names made
    // unique with ".layer<layer>" when layer != 0 and duplicates exist).
    std::vector<PoolSpec> to_pool_specs() const;
};

// ---------------------------------------------------------------------------
// Lease: control-plane handle + direct data-plane pointer
// ---------------------------------------------------------------------------
struct Lease {
    uint64_t id = 0;             // 0 = invalid
    uint32_t pool_index = 0;
    int32_t slot_index = -1;     // FixedSlot: slot index; Arena: -1
    size_t offset = 0;           // bytes from pool base
    size_t bytes = 0;
    void * ptr = nullptr;        // device pointer (pool base + offset)
    uint64_t generation = 0;     // bumped on reuse and commit_speculative
    Purpose purpose = Purpose::Custom;
    Owner owner = Owner::Engine;
    uint32_t session_id = 0;     // 0 = process/global
    uint32_t layer = 0;          // model layer index (0 = n/a)
    int32_t block_id = -1;       // KV logical page / block id (-1 = n/a)
    int32_t expert_id = -1;      // expert id for slot pools (-1 = n/a)
    ResidencyState state = ResidencyState::Ready;
    bool dirty = false;          // mutable state (KV/recurrent/indexer) needs writeback
};

struct PoolStats {
    std::string name;
    Purpose purpose = Purpose::Custom;
    PoolKind kind = PoolKind::Arena;
    size_t capacity_bytes = 0;
    size_t used_bytes = 0;
    size_t retired_bytes = 0;
    size_t peak_bytes = 0;
    uint32_t live_leases = 0;
    uint32_t live_slots = 0;
};

struct Stats {
    size_t usable_bytes = 0;
    size_t reserve_bytes = 0;
    size_t pool_total_bytes = 0;
    size_t used_bytes = 0;
    size_t peak_bytes = 0;
    size_t retired_bytes = 0;
    uint64_t alloc_calls = 0;
    uint64_t release_calls = 0;
    uint64_t reap_calls = 0;
    uint64_t generation_bumps = 0;
    uint32_t live_leases = 0;
    uint32_t retired_leases = 0;
    std::vector<PoolStats> pools;
    uint32_t state_counts[static_cast<uint32_t>(ResidencyState::Count)] = {};
};

// ---------------------------------------------------------------------------
// HostBacking: host-side canonical/state storage contract (policy modules
// implement it: host page store, host expert tier, session state store...).
// Transfers run on the device copy stream and return an opaque event token
// usable with VramManager::begin_load / begin_spill / poll_transitions.
// ---------------------------------------------------------------------------
class HostBacking {
public:
    virtual ~HostBacking() = default;
    virtual const char * name() const = 0;
    virtual void * alloc_host(size_t bytes, bool pinned) = 0;
    virtual void free_host(void * ptr, size_t bytes) = 0;
    virtual uint64_t load_to_device(uint64_t dst_lease_id, size_t dst_offset,
                                    const void * host_ptr, size_t bytes) = 0;
    virtual uint64_t store_from_device(void * host_ptr, uint64_t src_lease_id,
                                       size_t src_offset, size_t bytes) = 0;
};

} // namespace si::memory