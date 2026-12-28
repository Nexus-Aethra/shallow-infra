// shallow-infra-memory — C ABI v0 surface for the HBM page tier:
// VramPagePool, DevicePageTable, pure device lookup helpers.
//
// See abi.h for versioning/status/header rules and instance.hpp for the
// single-instance ownership contract.  Every handle is created from the
// process-wide si_memory_instance_t and must be destroyed exactly once;
// si_memory_instance_destroy fails BUSY while any handle is alive.
//
// Status mapping (C++ bool API -> C status):
//   null / bad argument            -> SI_MEMORY_ERR_INVALID_ARGUMENT
//   pool/table not initialized     -> SI_MEMORY_ERR_NOT_INITIALIZED
//   bad index / out of range       -> SI_MEMORY_ERR_OUT_OF_RANGE
//   allocPage() == kInvalidPage    -> SI_MEMORY_ERR_BUSY (no legal victim)
//   state-machine refusal          -> SI_MEMORY_ERR_BAD_STATE
//   commitGeneration() rejection   -> SI_MEMORY_ERR_NOT_READY
//     (upload not ready / compute fence pending / no pending publish)
//
// Scope: this C ABI is the HBM/device-adapter surface only (physical pages,
// active device PTE publish).  Logical-page authority, RAM tier and eviction
// policy belong to the NexusDB vram-engine (ITierStore, tier_store.hpp) and
// are deliberately NOT part of this ABI.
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

// PageKind values (frozen, docs/design/01 §4.2).
#define SI_PAGE_KIND_KV 0u
#define SI_PAGE_KIND_INDEXER 1u
#define SI_PAGE_KIND_GDN 2u
#define SI_PAGE_KIND_PLE 3u
#define SI_PAGE_KIND_MTP 4u

// PageState values (frozen, docs/design/01 §4.2).
#define SI_PAGE_STATE_FREE 0u
#define SI_PAGE_STATE_RESERVED 1u
#define SI_PAGE_STATE_LOADING 2u
#define SI_PAGE_STATE_READY 3u
#define SI_PAGE_STATE_IN_USE 4u
#define SI_PAGE_STATE_PINNED 5u
#define SI_PAGE_STATE_SPILLING 6u
#define SI_PAGE_STATE_EVICTING 7u

// PTE flags (frozen, docs/design/01 §4.4).
#define SI_PTE_VALID (1u << 0)
#define SI_PTE_DIRTY (1u << 1)
#define SI_PTE_LOADING (1u << 2)
#define SI_PTE_PINNED (1u << 3)

typedef struct si_page_key {
    uint32_t session_id;
    uint32_t layer;
    uint32_t kind;          // SI_PAGE_KIND_*
    uint32_t logical_page;
} si_page_key_t;

typedef struct si_pte {
    uint32_t phys_page;
    uint32_t generation;
    uint32_t flags;         // SI_PTE_* bitfield
    uint32_t kind;          // SI_PAGE_KIND_*
} si_pte_t;

// ---- VramPagePool ----------------------------------------------------------
typedef struct si_page_pool_config {
    si_memory_struct_header_t header;
    uint32_t num_pages;
    uint32_t alignment;     // 0 -> 256
    uint64_t page_bytes;
} si_page_pool_config_t;

typedef struct si_evicted_page {
    si_page_key_t key;
    uint32_t generation;
    uint32_t reserved0;
} si_evicted_page_t;

typedef struct si_page_info {
    uint32_t phys;
    uint32_t state;         // SI_PAGE_STATE_*
    si_page_key_t key;
    uint32_t generation;
    uint32_t refcount;
    uint32_t pinned;        // 0/1
    uint32_t dirty;         // 0/1
    uint64_t lru_step;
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
    uint64_t evict_calls;
    uint64_t dirty_victims_skipped;
    uint64_t dirty_retire_rejected;
    uint64_t generation_bumps;
    uint64_t load_calls;
    uint64_t spill_calls;
    uint64_t retire_calls;
    uint64_t live_bytes;
} si_page_pool_stats_t;

SI_MEMORY_API si_memory_status_t
si_page_pool_create(si_memory_instance_t * instance,
                    const si_page_pool_config_t * config,
                    si_page_pool_t ** out_pool);
SI_MEMORY_API si_memory_status_t si_page_pool_destroy(si_page_pool_t * pool);
SI_MEMORY_API si_memory_status_t si_page_pool_alloc(
    si_page_pool_t * pool, const si_page_key_t * key, uint32_t * out_phys,
    si_evicted_page_t * out_evicted);
SI_MEMORY_API si_memory_status_t si_page_pool_find_page(
    si_page_pool_t * pool, const si_page_key_t * key, uint32_t * out_phys,
    uint32_t * out_found);
SI_MEMORY_API si_memory_status_t si_page_pool_begin_load(
    si_page_pool_t * pool, uint32_t phys, const void * host_src,
    uint64_t bytes);
SI_MEMORY_API si_memory_status_t si_page_pool_begin_spill(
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
SI_MEMORY_API si_memory_status_t si_page_pool_mark_dirty(si_page_pool_t * pool,
                                                         uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_pin(si_page_pool_t * pool,
                                                  uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_unpin(si_page_pool_t * pool,
                                                    uint32_t phys);
SI_MEMORY_API si_memory_status_t si_page_pool_set_session_protected(
    si_page_pool_t * pool, uint32_t session_id, uint32_t on);
SI_MEMORY_API si_memory_status_t si_page_pool_poll(si_page_pool_t * pool,
                                                   uint64_t * out_transitions);
SI_MEMORY_API si_memory_status_t si_page_pool_in_flight_copies(
    si_page_pool_t * pool, uint32_t * out_count);
SI_MEMORY_API si_memory_status_t si_page_pool_page_info(
    si_page_pool_t * pool, uint32_t phys, si_page_info_t * out);
SI_MEMORY_API si_memory_status_t si_page_pool_page_state(
    si_page_pool_t * pool, uint32_t phys, uint32_t * out_state);
SI_MEMORY_API si_memory_status_t si_page_pool_stats(si_page_pool_t * pool,
                                                    si_page_pool_stats_t * out);
SI_MEMORY_API si_memory_status_t si_page_pool_choose_victim(
    si_page_pool_t * pool, uint32_t * out_phys, uint32_t * out_found);
// Hot-path direct pointers (device memory; validity = pool lifetime).
SI_MEMORY_API si_memory_status_t si_page_pool_device_base(
    si_page_pool_t * pool, void ** out_ptr);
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
} si_page_table_stats_t;

SI_MEMORY_API si_memory_status_t
si_page_table_create(si_memory_instance_t * instance,
                     const si_page_table_config_t * config,
                     si_page_table_t ** out_table);
SI_MEMORY_API si_memory_status_t si_page_table_destroy(si_page_table_t * table);
SI_MEMORY_API si_memory_status_t si_page_table_active_generation(
    si_page_table_t * table, uint32_t * out_generation);
SI_MEMORY_API si_memory_status_t si_page_table_active_buffer_index(
    si_page_table_t * table, uint32_t * out_index);
// Device pointer to the active PTE array (hot path: kernels read this).
SI_MEMORY_API si_memory_status_t si_page_table_active_table(
    si_page_table_t * table, const si_pte_t ** out_table);
SI_MEMORY_API si_memory_status_t si_page_table_device_buffer(
    si_page_table_t * table, uint32_t buffer_index,
    const si_pte_t ** out_table);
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
                                                    uint32_t * out_any);
SI_MEMORY_API si_memory_status_t si_page_table_publish_generation(
    si_page_table_t * table, uint32_t * out_generation);
SI_MEMORY_API si_memory_status_t si_page_table_committed_publish_count(
    si_page_table_t * table, uint32_t * out_count);
SI_MEMORY_API si_memory_status_t si_page_table_stats(
    si_page_table_t * table, si_page_table_stats_t * out);

// Pure device-side lookup helpers (same semantics as page_types.hpp
// deviceLookup / makePte; safe from kernels and from CPU mocks).
SI_MEMORY_API uint32_t si_device_page_lookup(
    const si_pte_t * table, uint32_t num_logical_pages, uint32_t logical_page,
    const uint32_t * page_generation, uint32_t num_phys_pages,
    uint32_t expected_kind, uint32_t check_kind);
SI_MEMORY_API si_pte_t si_make_pte(uint32_t phys_page, uint32_t generation,
                                   uint32_t kind, uint32_t flags);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SHALLOW_INFRA_MEMORY_C_API_H */