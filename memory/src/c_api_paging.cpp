// C ABI v0 — VramPagePool / DevicePageTable handles + pure device helpers.
#include "shallow_infra/memory/c_api.h"

#include "shallow_infra/memory/device_page_table.hpp"
#include "shallow_infra/memory/instance.hpp"
#include "shallow_infra/memory/page_types.hpp"
#include "shallow_infra/memory/vram_page_pool.hpp"

#include <string>

using si::memory::DevicePageTable;
using si::memory::IMemoryBackend;
using si::memory::MemoryInstance;
using si::memory::PageKey;
using si::memory::PageKind;
using si::memory::PagePoolConfig;
using si::memory::PageState;
using si::memory::PageTableConfig;
using si::memory::Pte;
using si::memory::VramPagePool;

namespace {

constexpr uint32_t kMagicPagePool = 0x53495050u;   // "SIPP"
constexpr uint32_t kMagicPageTable = 0x53495054u;  // "SIPT"

bool headerValid(const si_memory_struct_header_t * h, uint32_t min_size,
                 si_memory_status_t * out) {
    if (!h) {
        *out = SI_MEMORY_ERR_INVALID_ARGUMENT;
        return false;
    }
    if ((h->abi_version >> 16) != SI_MEMORY_ABI_MAJOR) {
        *out = SI_MEMORY_ERR_UNSUPPORTED_VERSION;
        return false;
    }
    if (h->struct_size < min_size) {
        *out = SI_MEMORY_ERR_INVALID_ARGUMENT;
        return false;
    }
    return true;
}

bool instanceAlive(si_memory_instance_t * inst) {
    return inst == reinterpret_cast<si_memory_instance_t *>(&MemoryInstance::global()) &&
           MemoryInstance::global().created();
}

PageKey toKey(const si_page_key_t & k) {
    PageKey key;
    key.session_id = k.session_id;
    key.layer = k.layer;
    key.kind = static_cast<PageKind>(k.kind);
    key.logical_page = k.logical_page;
    return key;
}

}  // namespace

struct si_page_pool_s {
    uint32_t magic = kMagicPagePool;
    MemoryInstance * inst = nullptr;
    VramPagePool pool;
};

struct si_page_table_s {
    uint32_t magic = kMagicPageTable;
    MemoryInstance * inst = nullptr;
    DevicePageTable table;
};

namespace {

bool poolValid(si_page_pool_t * pool) {
    return pool && pool->magic == kMagicPagePool && pool->inst &&
           pool->inst->created();
}
bool tableValid(si_page_table_t * table) {
    return table && table->magic == kMagicPageTable && table->inst &&
           table->inst->created();
}

}  // namespace

extern "C" {

// ---- VramPagePool ----------------------------------------------------------
SI_MEMORY_API si_memory_status_t
si_page_pool_create(si_memory_instance_t * instance,
                    const si_page_pool_config_t * config,
                    si_page_pool_t ** out_pool) {
    if (!out_pool) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    *out_pool = nullptr;
    if (!config) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!headerValid(&config->header, sizeof(si_page_pool_config_t), &st))
        return st;
    if (!instanceAlive(instance)) return SI_MEMORY_ERR_NO_INSTANCE;
    PagePoolConfig cfg;
    cfg.num_pages = config->num_pages;
    cfg.page_bytes = static_cast<size_t>(config->page_bytes);
    cfg.alignment = config->alignment ? config->alignment : 256;
    auto * pool = new si_page_pool_s();
    pool->inst = &MemoryInstance::global();
    std::string err;
    if (!pool->pool.init(cfg, pool->inst->backend(),
                         /*copy_stream=*/nullptr, &err)) {
        delete pool;
        return (err.find("device_alloc") != std::string::npos)
                   ? SI_MEMORY_ERR_ALLOC_FAILED
                   : SI_MEMORY_ERR_INVALID_ARGUMENT;
    }
    pool->inst->addHandle();
    *out_pool = pool;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_destroy(si_page_pool_t * pool) {
    if (!pool || pool->magic != kMagicPagePool) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    MemoryInstance * inst = pool->inst;
    pool->magic = 0;
    pool->pool.shutdown();
    if (inst) inst->removeHandle();
    delete pool;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_alloc(
    si_page_pool_t * pool, const si_page_key_t * key, uint32_t * out_phys,
    si_evicted_page_t * out_evicted) {
    if (!poolValid(pool) || !key || !out_phys)
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    si::memory::EvictedPage ev;
    const uint32_t phys = pool->pool.allocPage(toKey(*key), &ev);
    if (phys == si::memory::kInvalidPage) {
        *out_phys = SI_MEMORY_INVALID_PAGE;
        return SI_MEMORY_ERR_BUSY;  // no legal clean victim
    }
    *out_phys = phys;
    if (out_evicted) {
        out_evicted->key.session_id = ev.key.session_id;
        out_evicted->key.layer = ev.key.layer;
        out_evicted->key.kind = static_cast<uint32_t>(ev.key.kind);
        out_evicted->key.logical_page = ev.key.logical_page;
        out_evicted->generation = ev.generation;
        out_evicted->reserved0 = 0;
    }
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_find_page(
    si_page_pool_t * pool, const si_page_key_t * key, uint32_t * out_phys,
    uint32_t * out_found) {
    if (!poolValid(pool) || !key || !out_phys) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    const uint32_t phys = pool->pool.findPage(toKey(*key));
    *out_phys = phys;
    if (out_found) *out_found = phys != si::memory::kInvalidPage ? 1u : 0u;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_begin_load(
    si_page_pool_t * pool, uint32_t phys, const void * host_src,
    uint64_t bytes) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    if (!pool->pool.beginLoad(phys, host_src, static_cast<size_t>(bytes)))
        return SI_MEMORY_ERR_BAD_STATE;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_begin_spill(
    si_page_pool_t * pool, uint32_t phys, void * host_dst, uint64_t bytes) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    if (!pool->pool.beginSpill(phys, host_dst, static_cast<size_t>(bytes)))
        return SI_MEMORY_ERR_BAD_STATE;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_acquire(si_page_pool_t * pool,
                                                      uint32_t phys) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return pool->pool.acquire(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_pool_release(si_page_pool_t * pool,
                                                      uint32_t phys) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return pool->pool.release(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_pool_release_after(
    si_page_pool_t * pool, uint32_t phys, si_memory_event_t fence) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return pool->pool.releaseAfter(phys, fence) ? SI_MEMORY_OK
                                                : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_pool_retire(si_page_pool_t * pool,
                                                     uint32_t phys,
                                                     si_memory_event_t fence) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return pool->pool.retire(phys, fence) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_pool_mark_dirty(si_page_pool_t * pool,
                                                         uint32_t phys) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return pool->pool.markDirty(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_pool_pin(si_page_pool_t * pool,
                                                  uint32_t phys) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return pool->pool.pin(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_pool_unpin(si_page_pool_t * pool,
                                                    uint32_t phys) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return pool->pool.unpin(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_pool_set_session_protected(
    si_page_pool_t * pool, uint32_t session_id, uint32_t on) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    pool->pool.setSessionProtected(session_id, on != 0);
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_poll(si_page_pool_t * pool,
                                                   uint64_t * out_transitions) {
    if (!poolValid(pool)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    const size_t n = pool->pool.poll();
    if (out_transitions) *out_transitions = static_cast<uint64_t>(n);
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_in_flight_copies(
    si_page_pool_t * pool, uint32_t * out_count) {
    if (!poolValid(pool) || !out_count) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_count = pool->pool.inFlightCopies();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_page_info(
    si_page_pool_t * pool, uint32_t phys, si_page_info_t * out) {
    if (!poolValid(pool) || !out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    si::memory::PageInfo info;
    if (!pool->pool.pageInfo(phys, &info)) return SI_MEMORY_ERR_BAD_STATE;
    *out = si_page_info_t{};
    out->phys = info.phys;
    out->state = static_cast<uint32_t>(info.state);
    out->key.session_id = info.key.session_id;
    out->key.layer = info.key.layer;
    out->key.kind = static_cast<uint32_t>(info.key.kind);
    out->key.logical_page = info.key.logical_page;
    out->generation = info.generation;
    out->refcount = info.refcount;
    out->pinned = info.pinned ? 1u : 0u;
    out->dirty = info.dirty ? 1u : 0u;
    out->lru_step = info.lru_step;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_page_state(
    si_page_pool_t * pool, uint32_t phys, uint32_t * out_state) {
    if (!poolValid(pool) || !out_state) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (phys >= pool->pool.numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    *out_state = static_cast<uint32_t>(pool->pool.pageState(phys));
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_stats(si_page_pool_t * pool,
                                                    si_page_pool_stats_t * out) {
    if (!poolValid(pool) || !out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    const si::memory::PagePoolStats st = pool->pool.stats();
    *out = si_page_pool_stats_t{};
    out->free_pages = st.free_pages;
    out->reserved_pages = st.reserved_pages;
    out->loading_pages = st.loading_pages;
    out->ready_pages = st.ready_pages;
    out->in_use_pages = st.in_use_pages;
    out->pinned_pages = st.pinned_pages;
    out->spilling_pages = st.spilling_pages;
    out->evicting_pages = st.evicting_pages;
    out->owned_events = st.owned_events;
    out->alloc_calls = st.alloc_calls;
    out->evict_calls = st.evict_calls;
    out->dirty_victims_skipped = st.dirty_victims_skipped;
    out->dirty_retire_rejected = st.dirty_retire_rejected;
    out->generation_bumps = st.generation_bumps;
    out->load_calls = st.load_calls;
    out->spill_calls = st.spill_calls;
    out->retire_calls = st.retire_calls;
    out->live_bytes = static_cast<uint64_t>(st.live_bytes);
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_choose_victim(
    si_page_pool_t * pool, uint32_t * out_phys, uint32_t * out_found) {
    if (!poolValid(pool) || !out_phys) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    uint32_t phys = SI_MEMORY_INVALID_PAGE;
    const bool found = pool->pool.chooseVictim(&phys);
    *out_phys = phys;
    if (out_found) *out_found = found ? 1u : 0u;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_device_base(
    si_page_pool_t * pool, void ** out_ptr) {
    if (!poolValid(pool) || !out_ptr) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_ptr = pool->pool.deviceBase();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_pool_generation_table(
    si_page_pool_t * pool, const uint32_t ** out_table) {
    if (!poolValid(pool) || !out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!pool->pool.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_table = pool->pool.deviceGenerationTable();
    return SI_MEMORY_OK;
}

// ---- DevicePageTable -------------------------------------------------------
SI_MEMORY_API si_memory_status_t
si_page_table_create(si_memory_instance_t * instance,
                     const si_page_table_config_t * config,
                     si_page_table_t ** out_table) {
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    *out_table = nullptr;
    if (!config) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!headerValid(&config->header, sizeof(si_page_table_config_t), &st))
        return st;
    if (!instanceAlive(instance)) return SI_MEMORY_ERR_NO_INSTANCE;
    PageTableConfig cfg;
    cfg.session_id = config->session_id;
    cfg.layer = config->layer;
    cfg.kind = static_cast<PageKind>(config->kind);
    cfg.num_logical_pages = config->num_logical_pages;
    auto * table = new si_page_table_s();
    table->inst = &MemoryInstance::global();
    std::string err;
    if (!table->table.init(cfg, table->inst->backend(),
                           /*copy_stream=*/nullptr, &err)) {
        delete table;
        return (err.find("device_alloc") != std::string::npos)
                   ? SI_MEMORY_ERR_ALLOC_FAILED
                   : SI_MEMORY_ERR_INVALID_ARGUMENT;
    }
    table->inst->addHandle();
    *out_table = table;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_destroy(si_page_table_t * table) {
    if (!table || table->magic != kMagicPageTable)
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    MemoryInstance * inst = table->inst;
    table->magic = 0;
    table->table.shutdown();
    if (inst) inst->removeHandle();
    delete table;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_active_generation(
    si_page_table_t * table, uint32_t * out_generation) {
    if (!tableValid(table) || !out_generation) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_generation = table->table.activeGeneration();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_active_buffer_index(
    si_page_table_t * table, uint32_t * out_index) {
    if (!tableValid(table) || !out_index) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_index = table->table.activeBufferIndex();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_active_table(
    si_page_table_t * table, const si_pte_t ** out_table_ptr) {
    if (!tableValid(table) || !out_table_ptr) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_table_ptr = reinterpret_cast<const si_pte_t *>(table->table.activeTable());
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_device_buffer(
    si_page_table_t * table, uint32_t buffer_index,
    const si_pte_t ** out_table_ptr) {
    if (!tableValid(table) || !out_table_ptr) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (buffer_index >= 2) return SI_MEMORY_ERR_OUT_OF_RANGE;
    *out_table_ptr =
        reinterpret_cast<const si_pte_t *>(table->table.deviceBuffer(buffer_index));
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_begin_update(
    si_page_table_t * table) {
    if (!tableValid(table)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    return table->table.beginUpdate() ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_table_set_pte(
    si_page_table_t * table, uint32_t logical_page, const si_pte_t * pte) {
    if (!tableValid(table) || !pte) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (logical_page >= table->table.numLogicalPages())
        return SI_MEMORY_ERR_OUT_OF_RANGE;
    Pte p;
    p.phys_page = pte->phys_page;
    p.generation = pte->generation;
    p.flags = pte->flags;
    p.kind = pte->kind;
    return table->table.setPte(logical_page, p) ? SI_MEMORY_OK
                                                : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_table_clear_pte(
    si_page_table_t * table, uint32_t logical_page) {
    if (!tableValid(table)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    if (logical_page >= table->table.numLogicalPages())
        return SI_MEMORY_ERR_OUT_OF_RANGE;
    return table->table.clearPte(logical_page) ? SI_MEMORY_OK
                                               : SI_MEMORY_ERR_BAD_STATE;
}

SI_MEMORY_API si_memory_status_t si_page_table_publish_async(
    si_page_table_t * table, si_memory_event_t * out_event) {
    if (!tableValid(table)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    void * ev = nullptr;
    if (!table->table.publishAsync(&ev)) return SI_MEMORY_ERR_BAD_STATE;
    if (out_event) *out_event = ev;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_commit_generation(
    si_page_table_t * table, si_memory_event_t compute_fence) {
    if (!tableValid(table)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    return table->table.commitGeneration(compute_fence) ? SI_MEMORY_OK
                                                        : SI_MEMORY_ERR_NOT_READY;
}

SI_MEMORY_API si_memory_status_t si_page_table_poll(si_page_table_t * table,
                                                    uint32_t * out_any) {
    if (!tableValid(table)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    const bool any = table->table.poll();
    if (out_any) *out_any = any ? 1u : 0u;
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_publish_generation(
    si_page_table_t * table, uint32_t * out_generation) {
    if (!tableValid(table) || !out_generation) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_generation = table->table.publishGeneration();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_committed_publish_count(
    si_page_table_t * table, uint32_t * out_count) {
    if (!tableValid(table) || !out_count) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_count = table->table.committedPublishCount();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t si_page_table_stats(
    si_page_table_t * table, si_page_table_stats_t * out) {
    if (!tableValid(table) || !out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!table->table.initialized()) return SI_MEMORY_ERR_NOT_INITIALIZED;
    const si::memory::PageTableStats & st = table->table.stats();
    *out = si_page_table_stats_t{};
    out->publish_count = st.publish_count;
    out->commit_count = st.commit_count;
    out->begin_update_calls = st.begin_update_calls;
    out->rejected_update_inflight = st.rejected_update_inflight;
    out->rejected_update_pending_commit = st.rejected_update_pending_commit;
    out->rejected_commit_not_ready = st.rejected_commit_not_ready;
    out->rejected_commit_fence_pending = st.rejected_commit_fence_pending;
    out->rejected_commit_no_pending = st.rejected_commit_no_pending;
    return SI_MEMORY_OK;
}

// ---- pure device helpers ---------------------------------------------------
SI_MEMORY_API uint32_t si_device_page_lookup(const si_pte_t * table,
                                             uint32_t num_logical_pages,
                                             uint32_t logical_page,
                                             const uint32_t * page_generation,
                                             uint32_t num_phys_pages,
                                             uint32_t expected_kind,
                                             uint32_t check_kind) {
    if (!table || logical_page >= num_logical_pages)
        return SI_MEMORY_INVALID_PAGE;
    const si_pte_t pte = table[logical_page];
    if ((pte.flags & SI_PTE_VALID) == 0) return SI_MEMORY_INVALID_PAGE;
    if ((pte.flags & SI_PTE_LOADING) != 0) return SI_MEMORY_INVALID_PAGE;
    if (pte.phys_page >= num_phys_pages) return SI_MEMORY_INVALID_PAGE;
    if (check_kind && pte.kind != expected_kind) return SI_MEMORY_INVALID_PAGE;
    if (page_generation && page_generation[pte.phys_page] != pte.generation)
        return SI_MEMORY_INVALID_PAGE;
    return pte.phys_page;
}

SI_MEMORY_API si_pte_t si_make_pte(uint32_t phys_page, uint32_t generation,
                                   uint32_t kind, uint32_t flags) {
    si_pte_t pte;
    pte.phys_page = phys_page;
    pte.generation = generation;
    pte.kind = kind;
    pte.flags = flags;
    return pte;
}

}  // extern "C"