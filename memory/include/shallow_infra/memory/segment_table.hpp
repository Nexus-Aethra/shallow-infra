// shallow-infra-memory — generic expert segment abstraction.
//
// Two model/backend-agnostic pieces:
//
//   * SegmentSlotPool: a contiguous device arena of fixed-size expert segment
//     slots plus a device-side uint32 generation array (one word per slot)
//     used by kernels to reject stale table entries (ABA guard).  The pool is
//     ONLY a physical-slot state machine: FREE/RESERVED/LOADING/READY/IN_USE/
//     PINNED/EVICTING, async H2D loads on the copy stream and fence-deferred
//     retirement.  It performs NO autonomous victim/LRU selection: when no
//     FREE slot exists allocSlot() fails (BUSY); the NexusDB vram-engine /
//     predictor authority decides the victim explicitly and calls
//     retire(slot, expected_generation, fence) before allocating again.
//
//   * SegmentTable: one double-buffered generation table per layer.  Each
//     entry is a 16-byte POD {slot, generation, flags, expert_id}; the
//     publish/commit/fence state machine is the shared
//     internal::DoubleBufferTable<SegmentEntry>.  Kernels only read
//     activeTable() + activeGeneration(); the active device buffer is frozen
//     for the whole token and flipped only at a token boundary after the
//     upload event and the caller's compute fence (previous active generation)
//     are ready.
//
// Semantics notes:
//   * Expert segments are a host-canonical cache: eviction drops the device
//     copy and the segment is reloaded from the host tier.  There is NO
//     Spilling / dirty writeback state (unlike runtime state pages).
//   * The slot pool stores no expert key; it only tracks slot generations.
//     The segment table owns the expert_id -> (slot, generation) mapping.
//   * This is intentionally independent from the runtime page pool / page
//     table: expert segments and KV/GDN/indexer pages have different
//     granularity, lifetimes and eviction rules; they must not share page
//     semantics or types.
//
// Physical memory is carved from the process-wide single VramManager (pool 0
// lease) — never backend->device_alloc directly; device buffers are zeroed
// through backend->memset_device; async copies create their event BEFORE the
// copy and record it AFTER; event_query()<0 is counted and fails closed.
// Depends only on IMemoryBackend + VramManager; no HIP headers and no model
// constants.  Geometry arrives at runtime.
#pragma once

#include "backend.hpp"
#include "internal/double_buffer_table.hpp"
#include "status.hpp"
#include "vram_manager.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace si::memory {

// Invalid physical slot marker (also the default SegmentEntry.slot / hole).
constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

// SegmentEntry.flags bits.
constexpr uint32_t kSegValid      = 1u << 0;  // entry maps an expert to a slot
constexpr uint32_t kSegLoading   = 1u << 1;  // referenced slot H2D still in flight
constexpr uint32_t kSegInUse      = 1u << 2;  // referenced slot is held by compute
constexpr uint32_t kSegProtected = 1u << 3;  // referenced slot is pin-protected

// 16-byte device-side mapping record consumed by kernels.  Field order is
// fixed so the device struct is exactly one 16-byte vector load.
struct alignas(16) SegmentEntry {
    uint32_t slot = kInvalidSlot;
    uint32_t generation = 0;
    uint32_t flags = 0;
    uint32_t expert_id = 0;
};
static_assert(sizeof(SegmentEntry) == 16, "SegmentEntry must be a 16-byte POD");

inline SegmentEntry makeSegmentEntry(uint32_t slot, uint32_t generation,
                                     uint32_t expert_id, uint32_t flags) {
    SegmentEntry e;
    e.slot = slot;
    e.generation = generation;
    e.flags = flags;
    e.expert_id = expert_id;
    return e;
}

// Device-side fail-closed lookup.  Returns the physical slot for expert_id or
// kInvalidSlot (a hole) whenever the mapping cannot be proven valid:
//   * null table / expert_id out of range;
//   * entry slot out of [0, num_slots);
//   * missing kSegValid or kSegLoading set (segment not ready);
//   * entry.expert_id does not match the queried expert (corruption guard);
//   * slot_generation != null and the slot's current generation differs from
//     the entry generation (stale mapping after slot reuse / ABA).
// kSegInUse / kSegProtected do NOT invalidate a mapping: they are advisory
// state bits, and the generation + fence rules protect the contents.
//
// The function performs no host calls and never dereferences an out-of-range
// slot_generation index.
inline uint32_t deviceSegmentLookup(const SegmentEntry * table,
                                    uint32_t num_experts,
                                    uint32_t expert_id,
                                    const uint32_t * slot_generation,
                                    uint32_t num_slots) {
    if (table == nullptr) return kInvalidSlot;
    if (expert_id >= num_experts) return kInvalidSlot;

    const SegmentEntry & e = table[expert_id];
    if (e.slot >= num_slots) return kInvalidSlot;
    if ((e.flags & kSegValid) == 0) return kInvalidSlot;
    if ((e.flags & kSegLoading) != 0) return kInvalidSlot;
    if (e.expert_id != expert_id) return kInvalidSlot;
    if (slot_generation != nullptr &&
        slot_generation[e.slot] != e.generation) {
        return kInvalidSlot;
    }
    return e.slot;
}

// ---------------------------------------------------------------------------
// SegmentSlotPool — physical fixed-size slot arena + generation array.
// ---------------------------------------------------------------------------

enum class SegmentSlotState : uint8_t {
    Free = 0,      // not owned; eligible for allocation
    Reserved,      // allocated, physical range reserved, no load yet
    Loading,       // async H2D in flight; completed by poll()
    Ready,         // resident and valid; refcount 0 and unpinned => evictable
    InUse,         // held by compute (refcount > 0)
    Pinned,        // Ready slot protected from eviction (pin/unpin)
    Evicting,      // retired behind a caller-owned fence; reaped by poll()
    Count
};

const char * segmentSlotStateName(SegmentSlotState state);

struct SegmentPoolConfig {
    uint32_t num_slots = 0;
    size_t slot_bytes = 0;
    uint32_t alignment = 256;  // slot_bytes must be a multiple of alignment
};

struct SegmentSlotInfo {
    uint32_t slot = kInvalidSlot;
    SegmentSlotState state = SegmentSlotState::Free;
    uint32_t generation = 0;   // bumped on every alloc/reuse
    uint32_t refcount = 0;     // acquire/release leases
    bool pinned = false;
};

struct SegmentPoolStats {
    uint32_t free_slots = 0;
    uint32_t reserved_slots = 0;
    uint32_t loading_slots = 0;
    uint32_t ready_slots = 0;
    uint32_t in_use_slots = 0;
    uint32_t pinned_slots = 0;
    uint32_t evicting_slots = 0;

    uint64_t alloc_calls = 0;
    uint64_t alloc_full_rejected = 0;  // allocSlot failed: no FREE slot
    uint64_t generation_bumps = 0;
    uint64_t load_calls = 0;
    uint64_t retire_calls = 0;
    uint64_t copy_failures = 0;  // h2d / memset_device failed
    uint64_t event_errors = 0;   // event_create/record/query failed

    size_t live_bytes = 0;     // arena + device generation array lease bytes
    uint32_t owned_events = 0; // pool-created in-flight copy events
};

class SegmentSlotPool {
public:
    SegmentSlotPool() = default;
    ~SegmentSlotPool();
    SegmentSlotPool(const SegmentSlotPool &) = delete;
    SegmentSlotPool & operator=(const SegmentSlotPool &) = delete;

    // Allocate the arena + generation array as one lease from `mgr`
    // (pool 0) and zero the generation table through backend->memset_device.
    MemoryStatus init(const SegmentPoolConfig & cfg, VramManager * mgr,
                      IMemoryBackend * backend, void * copy_stream,
                      std::string * err);
    // Release owned copy events and both device allocations.  Caller-owned
    // fences are NOT destroyed here.
    void shutdown();

    bool initialized() const { return backend_ != nullptr && num_slots_ > 0; }
    uint32_t numSlots() const { return num_slots_; }
    size_t slotBytes() const { return slot_bytes_; }
    void * deviceBase() const { return arena_; }
    void * slotPtr(uint32_t slot) const;
    // Device pointer to uint32_t[num_slots]: current generation of each slot.
    const uint32_t * deviceGenerationTable() const { return gen_dev_; }

    // Allocate a FREE slot only.  When no FREE slot exists this returns
    // kInvalidSlot (C ABI: BUSY) and performs NO eviction/LRU selection:
    // the NexusDB vram-engine / predictor authority must explicitly pick a
    // victim and call retire(slot, expected_generation, fence), then poll()
    // until the slot is FREE again.  Every successful allocation bumps the
    // slot generation and publishes the new word to the device table.
    uint32_t allocSlot();

    // Reserved/Ready -> Loading; async H2D host_src -> slot on copy_stream,
    // tracked by an owned event.  bytes must be in (0, slot_bytes].
    bool beginLoad(uint32_t slot, const void * host_src, size_t bytes);

    // Leases / protection.
    bool acquire(uint32_t slot);  // Ready -> InUse (refcount 1); InUse ++
    bool release(uint32_t slot);   // InUse refcount--; at 0 -> Ready/Pinned
    // refcount--; at 0 retire behind caller-owned fence (Evicting).  A
    // pinned slot is held as Pinned instead.  The pool never destroys fence.
    bool releaseAfter(uint32_t slot, void * fence_event);
    // Explicit authority-driven retirement of an unprotected Ready slot
    // behind a caller-owned fence.  `expected_generation` must match the
    // slot's current generation (ABA guard: the authority names the exact
    // slot generation it selected as victim).  The slot is reaped to FREE by
    // poll() once the fence is ready; the pool never chooses victims itself.
    bool retire(uint32_t slot, uint32_t expected_generation, void * fence_event);
    bool pin(uint32_t slot);
    bool unpin(uint32_t slot);

    // Complete LOADING -> Ready and Evicting -> Free for slots whose owned
    // copy event / caller fence is ready; event_query()<0 is counted and
    // fails closed (Loading -> Reserved, Evicting stays Evicting).  Returns
    // the number of transitions; *out_errors receives event errors observed.
    uint32_t poll(uint32_t * out_errors = nullptr);
    // Destroy guard: any slot not FREE or any owned event/fence pending.
    bool busy() const;
    // Slots with an owned copy event still in flight (or in Loading state).
    uint32_t inFlightCopies() const;

    bool slotInfo(uint32_t slot, SegmentSlotInfo * out) const;
    SegmentSlotState slotState(uint32_t slot) const;
    SegmentPoolStats stats() const;

private:
    struct Slot {
        SegmentSlotState state = SegmentSlotState::Free;
        uint32_t generation = 0;
        uint32_t refcount = 0;
        bool pinned = false;
        bool tainted = false;      // untracked copy + failed stream_sync (fail-closed)
        void * event = nullptr;    // owned copy event (Loading)
        bool event_owned = false;
        void * fence = nullptr;     // caller-owned fence (Evicting)
    };

    bool publishGeneration(uint32_t slot, uint32_t generation);
    bool resetSlotForAlloc(uint32_t slot);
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
    std::vector<Slot> slots_;
    uint32_t num_slots_ = 0;
    size_t slot_bytes_ = 0;
    size_t arena_bytes_ = 0;
    size_t arena_span_ = 0;
    size_t gen_bytes_ = 0;
    size_t lease_bytes_ = 0;
    SegmentPoolStats stats_;
};

// ---------------------------------------------------------------------------
// SegmentTable — per-layer double-buffered expert_id -> (slot, generation).
// ---------------------------------------------------------------------------

struct SegmentTableConfig {
    uint32_t layer = 0;         // runtime geometry; informational isolation key
    uint32_t num_experts = 0;   // entries per generation table
};

using SegmentTableStats = internal::TableBufferStats;

class SegmentTable {
public:
    SegmentTable() = default;
    ~SegmentTable() = default;
    SegmentTable(const SegmentTable &) = delete;
    SegmentTable & operator=(const SegmentTable &) = delete;

    MemoryStatus init(const SegmentTableConfig & cfg, VramManager * mgr,
                      IMemoryBackend * backend, void * copy_stream,
                      std::string * err);
    void shutdown();
    bool initialized() const { return core_.initialized(); }

    const SegmentTableConfig & config() const { return cfg_; }
    uint32_t layer() const { return cfg_.layer; }
    uint32_t numExperts() const { return cfg_.num_experts; }

    // ---- device-side view (what a kernel receives) ------------------------
    const SegmentEntry * activeTable() const { return core_.activeTable(); }
    uint32_t activeGeneration() const { return core_.activeGeneration(); }
    uint32_t activeBufferIndex() const { return core_.activeBufferIndex(); }
    const SegmentEntry * deviceBuffer(uint32_t idx) const {
        return core_.deviceBuffer(idx);
    }

    // ---- host-side update of the inactive buffer --------------------------
    bool beginUpdate(std::string * err = nullptr);
    bool setEntry(uint32_t expert_id, const SegmentEntry & entry);
    bool clearEntry(uint32_t expert_id);
    bool publishAsync(void ** out_event = nullptr, std::string * err = nullptr);
    bool commitGeneration(void * compute_fence_event, std::string * err = nullptr);
    bool poll(uint32_t * out_errors = nullptr) { return core_.poll(out_errors); }

    // ---- state / introspection --------------------------------------------
    bool uploadInFlight() const { return core_.uploadInFlight(); }
    void * uploadEvent() const { return core_.uploadEvent(); }
    bool pendingCommit() const { return core_.pendingCommit(); }
    bool busy() const { return core_.busy(); }
    uint32_t publishGeneration() const { return core_.publishGeneration(); }
    uint32_t committedPublishCount() const { return core_.committedPublishCount(); }
    bool hostEntry(uint32_t buffer, uint32_t expert_id, SegmentEntry * out) const {
        return core_.hostEntry(buffer, expert_id, out);
    }
    const SegmentTableStats & stats() const { return core_.stats(); }

private:
    SegmentTableConfig cfg_;
    internal::DoubleBufferTable<SegmentEntry> core_;
};

}  // namespace si::memory
