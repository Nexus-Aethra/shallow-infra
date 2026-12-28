// shallow-infra-memory — C ABI v0 surface for the HBM / device adapter:
// VramPagePool (physical pages), DevicePageTable (device PTE snapshot),
// SegmentSlotPool / SegmentTable (expert segments), pure device lookup
// helpers.
//
// See abi.h for versioning/status/header rules and the pure-C backend ops.
// Handles are opaque registry tokens; using/destroying a stale or duplicate
// handle returns SI_MEMORY_ERR_INVALID_ARGUMENT (never a dereference).
//
// Scope (docs/design/09_MEMORY_CORE_ABI_V0.md):
//   * this ABI is ONLY the HBM/device adapter.  Logical pages, tier
//     placement (HBM/HostRam/Store), eviction victims, leases, COW/savepoints
//     and the residency catalog are owned by the NexusDB vram-engine Rust C
//     ABI (include/nexusdb_vram_engine.h) — the single authority;
//   * the legacy C++ VramManager is NOT wrapped by the C ABI (it is being
//     superseded by si_vram_engine_*); the single VramManager is owned by
//     MemoryInstance and injected into every handle below;
//   * destroy functions return SI_MEMORY_ERR_BUSY while in-flight copies,
//     unpolled fences or allocated pages/slots remain.
//
// Valid C11 and C++17.  No model constants; no backend/HIP headers.
#ifndef SHALLOW_INFRA_MEMORY_C_API_H
#define SHALLOW_INFRA_MEMORY_C_API_H

#include "abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SI_MEMORY_INVALID_PAGE 0xFFFFFFFFu
#define SI_MEMORY_INVALID_SLOT 0xFFFFFFFFu

// PageKind values (frozen; identical to SI_VRAM_PAGE_KIND_* in
// nexusdb_vram_engine.h).
#define SI_PAGE_KIND_KV 0u
#define SI_PAGE_KIND_INDEXER 1u
#define SI_PAGE_KIND_GDN 2u
#define SI_PAGE_KIND_PLE 3u
#define SI_PAGE_KIND_MTP 4u

// Physical PageState values (frozen).
#define SI_PAGE_STATE_FREE 0u
#define SI_PAGE_STATE_RESERVED 1u
#define SI_PAGE_STATE_LOADING 2u
#define SI_PAGE_STATE_READY 3u
#define SI_PAGE_STATE_IN_USE 4u
#define SI_PAGE_STATE_PINNED 5u
#define SI_PAGE_STATE_SPILLING 6u
#define SI_PAGE_STATE_EVICTING 7u

// PTE flags (frozen; identical to SI_VRAM_PTE_*).
#define SI_PTE_VALID (1u << 0)
#define SI_PTE_DIRTY (1u << 1)
#define SI_PTE_LOADING (1u << 2)
#define SI_PTE_PINNED (1u << 3)

// Segment entry flags (frozen).
#define SI_SEG_VALID (1u << 0)
#define SI_SEG_LOADING (1u << 1)
#define SI_SEG_IN_USE (1u << 2)
#define SI_SEG_PROTECTED (1u << 3)

// 16-byte device PTE (layout identical to si_vram_pte_t / si::memory::Pte).
typedef struct si_pte {
    uint32_t phys_page;
    uint32_t generation;
    uint32_t flags;         // SI_PTE_* bitfield
    uint32_t kind;          // SI_PAGE_KIND_*
} si_pte_t;

// 16-byte device segment entry (layout identical to si::memory::SegmentEntry).
typedef struct si_segment_entry {
    uint32_t slot;
    uint32_t generation;
    uint32_t flags;         // SI_SEG_* bitfield
    uint32_t expert_id;
} si_segment_entry_t;

// ---- VramPagePool (physical HBM pages only; no key, no eviction policy) ----
typedef struct si_page_pool_config {
    si_memory_struct_header_t header;
    uint32_t num_pages;
    uint32_t alignment;     // power of two; 0 -> 256; page_bytes % alignment == 0
    uint64_t page_bytes;
} si_page_pool_config_t;

typedef struct si_page_info {
    uint32_t phys;
    uint32_t state;         // SI_PAGE_STATE_*
    uint32_t generation;
    uint32_t refcount;
    uint32_t pinned;
    uint32_t dirty;
} si_page_info_t;

typedef struct si_page_pool_stats {
    uint32_t free_pages;
    uint32_t reserved_pages;
    uint32_t loading_pages;
    uint32_t ready_pages;
    uint32_t in_use_pages;
    uint32_t pinned_pages;
    uint32_t spilling_pages;
    uint32_t evicting_pages;
    uint32_t owned_events;
    uint32_t reserved0;
    uint64_t alloc_calls;
    uint64_t dirty_retire_rejected;
    uint64_t generation_bumps;
    uint64_t load_calls;
    uint64_t spill_calls;
    uint64_t retire_calls;
    uint64_t copy_failures;
    uint64_t event_errors;
    uint64_t live_bytes;
} si_page_pool_stats_t;

SI_MEMORY_API si_memory_status_t
si_page_pool_create(si_memory_instance_t * instance,
                    const si_page_pool_config_t * config,
                    si_page_pool_t ** out_pool);
// BUSY while any page is not FREE or an owned event/fence is pending.
SI_MEMORY_API si_memory_status_t si_page_pool_destroy(si_page_pool_t * pool);
// Allocates a FREE physical page (RESERVED); out_phys = SI_MEMORY_INVALID_PAGE
// and BUSY when no FREE page exists or the generation H2D failed.
SI_MEMORY_API si_memory_status_t si_page_pool_alloc(si_page_pool_t * pool,
                                                    uint32_t * out_phys);
SI_MEMORY_API si_memory_status_t si_page_pool_begin_load(
    si_page_pool_t * pool, uint32_t phys, const void * host_src, uint64_t bytes);
SI_MEMORY_API si_memory_status_t si_page_pool_begin_spill(
    si_page_pool_t * pool, uint32_t phys, void * host_dst, uint64_t bytes);
// Explicit page swap (UlaCache 显存<->内存互换接口, no autonomous policy):
//   promote: Host RAM -> HBM (async H2D; Reserved/clean READY only; dirty
//            READY fails closed; unmapped/FREE/tainted fails closed)
//   demote : HBM -> Host RAM (async D2H writeback; READY refcount0 unpinned;
//            dirty allowed and cleared after poll completes)
// Fence/generation: LOADING/SPILLING events are recorded after the copy;
// poll() completes them and the generation table/PTE stay authoritative.
SI_MEMORY_API si_memory_status_t si_page_pool_promote(
    si_page_pool_t * pool, uint32_t phys, const void * host_src, uint64_t bytes);
SI_MEMORY_API si_memory_status_t si_page_pool_demote(
    si_page_pool_t * pool, uint32_t phys, void * host_dst, uint64_t bytes);
SI_MEMORY_API si_memory_status_t si_page_pool_acquire(si_page_pool_t * pool,
                                                      uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_release(si_page_pool_t * pool,
                                                      uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_release_after(
    si_page_pool_t * pool, uint32_t phys, si_memory_event_t fence);
SI_MEMORY_API si_memory_status_t si_page_pool_retire(si_page_pool_t * pool,
                                                     uint32_t phys,
                                                     si_memory_event_t fence);
// Explicit authority discard: unprotected READY page -> FREE (dirty content
// discarded without writeback).  The only way to drop dirty content.
SI_MEMORY_API si_memory_status_t si_page_pool_discard(si_page_pool_t * pool,
                                                      uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_mark_dirty(si_page_pool_t * pool,
                                                         uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_pin(si_page_pool_t * pool,
                                                  uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_unpin(si_page_pool_t * pool,
                                                    uint32_t phys);
// Completes/aborts in-flight transitions; event errors are reported in
// *out_errors (and counted in stats.event_errors).
SI_MEMORY_API si_memory_status_t si_page_pool_poll(si_page_pool_t * pool,
                                                   uint64_t * out_completed,
                                                   uint32_t * out_errors);
SI_MEMORY_API si_memory_status_t si_page_pool_in_flight_copies(
    si_page_pool_t * pool, uint32_t * out_count);
SI_MEMORY_API si_memory_status_t si_page_pool_busy(si_page_pool_t * pool,
                                                   uint32_t * out_busy);
SI_MEMORY_API si_memory_status_t si_page_pool_page_info(
    si_page_pool_t * pool, uint32_t phys, si_page_info_t * out);
SI_MEMORY_API si_memory_status_t si_page_pool_page_state(
    si_page_pool_t * pool, uint32_t phys, uint32_t * out_state);
SI_MEMORY_API si_memory_status_t si_page_pool_stats(si_page_pool_t * pool,
                                                    si_page_pool_stats_t * out);
// Hot-path direct pointers (device memory; validity = pool lifetime).
SI_MEMORY_API si_memory_status_t si_page_pool_device_base(
    si_page_pool_t * pool, void ** out_ptr);
SI_MEMORY_API si_memory_status_t si_page_pool_page_ptr(
    si_page_pool_t * pool, uint32_t phys, void ** out_ptr);
SI_MEMORY_API si_memory_status_t si_page_pool_generation_table(
    si_page_pool_t * pool, const uint32_t ** out_table);

// ---- DevicePageTable -------------------------------------------------------
typedef struct si_page_table_config {
    si_memory_struct_header_t header;
    uint32_t session_id;
    uint32_t layer;
    uint32_t kind;               // SI_PAGE_KIND_*
    uint32_t num_logical_pages;
} si_page_table_config_t;

typedef struct si_page_table_stats {
    uint64_t publish_count;
    uint64_t commit_count;
    uint64_t begin_update_calls;
    uint64_t rejected_update_inflight;
    uint64_t rejected_update_pending_commit;
    uint64_t rejected_commit_not_ready;
    uint64_t rejected_commit_fence_pending;
    uint64_t rejected_commit_no_pending;
    uint64_t copy_failures;
    uint64_t event_errors;
} si_page_table_stats_t;

SI_MEMORY_API si_memory_status_t
si_page_table_create(si_memory_instance_t * instance,
                     const si_page_table_config_t * config,
                     si_page_table_t ** out_table);
// BUSY while an upload is in flight or a publish is awaiting commit.
SI_MEMORY_API si_memory_status_t si_page_table_destroy(si_page_table_t * table);
SI_MEMORY_API si_memory_status_t si_page_table_active_generation(
    si_page_table_t * table, uint32_t * out_generation);
SI_MEMORY_API si_memory_status_t si_page_table_active_buffer_index(
    si_page_table_t * table, uint32_t * out_index);
SI_MEMORY_API si_memory_status_t si_page_table_active_table(
    si_page_table_t * table, const si_pte_t ** out_table);
SI_MEMORY_API si_memory_status_t si_page_table_device_buffer(
    si_page_table_t * table, uint32_t buffer_index, const si_pte_t ** out_table);
SI_MEMORY_API si_memory_status_t si_page_table_begin_update(
    si_page_table_t * table);
SI_MEMORY_API si_memory_status_t si_page_table_set_pte(si_page_table_t * table,
                                                       uint32_t logical_page,
                                                       const si_pte_t * pte);
SI_MEMORY_API si_memory_status_t si_page_table_clear_pte(
    si_page_table_t * table, uint32_t logical_page);
SI_MEMORY_API si_memory_status_t si_page_table_publish_async(
    si_page_table_t * table, si_memory_event_t * out_event);
SI_MEMORY_API si_memory_status_t si_page_table_commit_generation(
    si_page_table_t * table, si_memory_event_t compute_fence);
SI_MEMORY_API si_memory_status_t si_page_table_poll(si_page_table_t * table,
                                                    uint32_t * out_any,
                                                    uint32_t * out_errors);
SI_MEMORY_API si_memory_status_t si_page_table_publish_generation(
    si_page_table_t * table, uint32_t * out_generation);
SI_MEMORY_API si_memory_status_t si_page_table_committed_publish_count(
    si_page_table_t * table, uint32_t * out_count);
SI_MEMORY_API si_memory_status_t si_page_table_stats(
    si_page_table_t * table, si_page_table_stats_t * out);

// ---- SegmentSlotPool / SegmentTable (physical expert segments) -------------
typedef struct si_segment_pool_config {
    si_memory_struct_header_t header;
    uint32_t num_slots;
    uint32_t alignment;         // power of two; 0 -> 256
    uint64_t slot_bytes;
} si_segment_pool_config_t;

typedef struct si_segment_slot_info {
    uint32_t slot;
    uint32_t state;             // 0 Free .. 6 Evicting
    uint32_t generation;
    uint32_t refcount;
    uint32_t pinned;
    uint32_t reserved0;
    uint64_t reserved1;         // was lru_step; reserved (no pool LRU)
} si_segment_slot_info_t;

typedef struct si_segment_pool_stats {
    uint32_t free_slots;
    uint32_t reserved_slots;
    uint32_t loading_slots;
    uint32_t ready_slots;
    uint32_t in_use_slots;
    uint32_t pinned_slots;
    uint32_t evicting_slots;
    uint32_t owned_events;
    uint64_t alloc_calls;
    uint64_t alloc_full_rejected;
    uint64_t generation_bumps;
    uint64_t load_calls;
    uint64_t retire_calls;
    uint64_t copy_failures;
    uint64_t event_errors;
    uint64_t live_bytes;
} si_segment_pool_stats_t;

typedef struct si_segment_table_config {
    si_memory_struct_header_t header;
    uint32_t layer;
    uint32_t num_experts;
} si_segment_table_config_t;

typedef struct si_segment_table_stats {
    uint64_t publish_count;
    uint64_t commit_count;
    uint64_t begin_update_calls;
    uint64_t rejected_update_inflight;
    uint64_t rejected_update_pending_commit;
    uint64_t rejected_commit_not_ready;
    uint64_t rejected_commit_fence_pending;
    uint64_t rejected_commit_no_pending;
    uint64_t copy_failures;
    uint64_t event_errors;
} si_segment_table_stats_t;

SI_MEMORY_API si_memory_status_t
si_segment_pool_create(si_memory_instance_t * instance,
                       const si_segment_pool_config_t * config,
                       si_segment_pool_t ** out_pool);
SI_MEMORY_API si_memory_status_t
si_segment_pool_destroy(si_segment_pool_t * pool);
// Allocates a FREE slot only.  Returns BUSY and *out_slot = INVALID_SLOT
// when no FREE slot exists; the pool NEVER evicts autonomously.  The
// authority explicitly picks a victim and calls si_segment_pool_retire(
// pool, slot, expected_generation, fence) then si_segment_pool_poll().
SI_MEMORY_API si_memory_status_t si_segment_pool_alloc(
    si_segment_pool_t * pool, uint32_t * out_slot);
SI_MEMORY_API si_memory_status_t si_segment_pool_begin_load(
    si_segment_pool_t * pool, uint32_t slot, const void * host_src,
    uint64_t bytes);
SI_MEMORY_API si_memory_status_t si_segment_pool_acquire(
    si_segment_pool_t * pool, uint32_t slot);
SI_MEMORY_API si_memory_status_t si_segment_pool_release(
    si_segment_pool_t * pool, uint32_t slot);
SI_MEMORY_API si_memory_status_t si_segment_pool_release_after(
    si_segment_pool_t * pool, uint32_t slot, si_memory_event_t fence);
// Explicit authority-driven retire with ABA generation guard + caller fence.
// The pool never chooses victims; slot must be Ready, refcount 0, unpinned,
// current generation == expected_generation.  poll() reaps Evicting -> Free.
SI_MEMORY_API si_memory_status_t si_segment_pool_retire(
    si_segment_pool_t * pool, uint32_t slot, uint32_t expected_generation,
    si_memory_event_t fence);
SI_MEMORY_API si_memory_status_t si_segment_pool_pin(si_segment_pool_t * pool,
                                                     uint32_t slot);
SI_MEMORY_API si_memory_status_t si_segment_pool_unpin(si_segment_pool_t * pool,
                                                       uint32_t slot);
SI_MEMORY_API si_memory_status_t si_segment_pool_poll(
    si_segment_pool_t * pool, uint64_t * out_transitions,
    uint32_t * out_errors);
SI_MEMORY_API si_memory_status_t si_segment_pool_in_flight_copies(
    si_segment_pool_t * pool, uint32_t * out_count);
SI_MEMORY_API si_memory_status_t si_segment_pool_slot_info(
    si_segment_pool_t * pool, uint32_t slot, si_segment_slot_info_t * out);
SI_MEMORY_API si_memory_status_t si_segment_pool_stats(
    si_segment_pool_t * pool, si_segment_pool_stats_t * out);
SI_MEMORY_API si_memory_status_t si_segment_pool_device_base(
    si_segment_pool_t * pool, void ** out_ptr);
SI_MEMORY_API si_memory_status_t si_segment_pool_slot_ptr(
    si_segment_pool_t * pool, uint32_t slot, void ** out_ptr);
SI_MEMORY_API si_memory_status_t si_segment_pool_generation_table(
    si_segment_pool_t * pool, const uint32_t ** out_table);

SI_MEMORY_API si_memory_status_t
si_segment_table_create(si_memory_instance_t * instance,
                        const si_segment_table_config_t * config,
                        si_segment_table_t ** out_table);
SI_MEMORY_API si_memory_status_t
si_segment_table_destroy(si_segment_table_t * table);
SI_MEMORY_API si_memory_status_t
si_segment_table_begin_update(si_segment_table_t * table);
SI_MEMORY_API si_memory_status_t si_segment_table_set_entry(
    si_segment_table_t * table, uint32_t expert_id,
    const si_segment_entry_t * entry);
SI_MEMORY_API si_memory_status_t si_segment_table_clear_entry(
    si_segment_table_t * table, uint32_t expert_id);
SI_MEMORY_API si_memory_status_t si_segment_table_publish_async(
    si_segment_table_t * table, si_memory_event_t * out_event);
SI_MEMORY_API si_memory_status_t si_segment_table_commit_generation(
    si_segment_table_t * table, si_memory_event_t compute_fence);
SI_MEMORY_API si_memory_status_t si_segment_table_poll(
    si_segment_table_t * table, uint32_t * out_any, uint32_t * out_errors);
SI_MEMORY_API si_memory_status_t si_segment_table_active_generation(
    si_segment_table_t * table, uint32_t * out_generation);
SI_MEMORY_API si_memory_status_t si_segment_table_active_buffer_index(
    si_segment_table_t * table, uint32_t * out_index);
SI_MEMORY_API si_memory_status_t si_segment_table_active_table(
    si_segment_table_t * table, const si_segment_entry_t ** out_table);
SI_MEMORY_API si_memory_status_t si_segment_table_device_buffer(
    si_segment_table_t * table, uint32_t buffer_index,
    const si_segment_entry_t ** out_table);
SI_MEMORY_API si_memory_status_t si_segment_table_stats(
    si_segment_table_t * table, si_segment_table_stats_t * out);

// ---- pure device-side helpers (safe from kernels and CPU mocks) ------------
SI_MEMORY_API uint32_t si_device_page_lookup(
    const si_pte_t * table, uint32_t num_logical_pages, uint32_t logical_page,
    const uint32_t * page_generation, uint32_t num_phys_pages,
    uint32_t expected_kind, uint32_t check_kind);
SI_MEMORY_API si_pte_t si_make_pte(uint32_t phys_page, uint32_t generation,
                                   uint32_t kind, uint32_t flags);
SI_MEMORY_API uint32_t si_device_segment_lookup(
    const si_segment_entry_t * table, uint32_t num_experts, uint32_t expert_id,
    const uint32_t * slot_generation, uint32_t num_slots);
SI_MEMORY_API si_segment_entry_t si_make_segment_entry(
    uint32_t slot, uint32_t generation, uint32_t expert_id, uint32_t flags);

SI_MEMORY_STATIC_ASSERT(sizeof(si_pte_t) == 16, "si_pte_t must stay 16 bytes");
SI_MEMORY_STATIC_ASSERT(sizeof(si_segment_entry_t) == 16,
                        "si_segment_entry_t must stay 16 bytes");
SI_MEMORY_STATIC_ASSERT(offsetof(si_pte_t, kind) == 12,
                        "si_pte_t.kind offset frozen");
SI_MEMORY_STATIC_ASSERT(offsetof(si_segment_entry_t, expert_id) == 12,
                        "si_segment_entry_t.expert_id offset frozen");
SI_MEMORY_STATIC_ASSERT(sizeof(si_page_pool_config_t) == 24,
                        "si_page_pool_config_t must stay 24 bytes");
SI_MEMORY_STATIC_ASSERT(offsetof(si_page_pool_config_t, page_bytes) == 16,
                        "si_page_pool_config_t.page_bytes offset frozen");
SI_MEMORY_STATIC_ASSERT(sizeof(si_page_info_t) == 24,
                        "si_page_info_t must stay 24 bytes");
SI_MEMORY_STATIC_ASSERT(sizeof(si_page_pool_stats_t) == 112,
                        "si_page_pool_stats_t must stay 112 bytes");
SI_MEMORY_STATIC_ASSERT(offsetof(si_page_pool_stats_t, live_bytes) == 104,
                        "si_page_pool_stats_t.live_bytes offset frozen");
SI_MEMORY_STATIC_ASSERT(sizeof(si_page_table_config_t) == 24,
                        "si_page_table_config_t must stay 24 bytes");
SI_MEMORY_STATIC_ASSERT(sizeof(si_page_table_stats_t) == 80,
                        "si_page_table_stats_t must stay 80 bytes");
SI_MEMORY_STATIC_ASSERT(sizeof(si_segment_pool_config_t) == 24,
                        "si_segment_pool_config_t must stay 24 bytes");
SI_MEMORY_STATIC_ASSERT(sizeof(si_segment_slot_info_t) == 32,
                        "si_segment_slot_info_t must stay 32 bytes");
SI_MEMORY_STATIC_ASSERT(offsetof(si_segment_slot_info_t, reserved1) == 24,
                        "si_segment_slot_info_t.reserved1 offset frozen");
SI_MEMORY_STATIC_ASSERT(sizeof(si_segment_pool_stats_t) == 96,
                        "si_segment_pool_stats_t must stay 96 bytes");
SI_MEMORY_STATIC_ASSERT(offsetof(si_segment_pool_stats_t, alloc_full_rejected) == 40,
                        "si_segment_pool_stats_t.alloc_full_rejected offset frozen");
SI_MEMORY_STATIC_ASSERT(sizeof(si_segment_table_config_t) == 16,
                        "si_segment_table_config_t must stay 16 bytes");
SI_MEMORY_STATIC_ASSERT(sizeof(si_segment_table_stats_t) == 80,
                        "si_segment_table_stats_t must stay 80 bytes");

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SHALLOW_INFRA_MEMORY_C_API_H */
