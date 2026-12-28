// C ABI v0 — VramPagePool / DevicePageTable handles + pure device helpers.
#include "c_api_internal.hpp"

#include "shallow_infra/memory/device_page_table.hpp"
#include "shallow_infra/memory/instance.hpp"
#include "shallow_infra/memory/page_types.hpp"
#include "shallow_infra/memory/vram_page_pool.hpp"

#include <limits>

using si::memory::DevicePageTable;
using si::memory::HandleKind;
using si::memory::MemoryInstance;
using si::memory::MemoryStatus;
using si::memory::PageKind;
using si::memory::PagePoolConfig;
using si::memory::PageTableConfig;
using si::memory::Pte;
using si::memory::VramPagePool;
using si::memory::kInvalidPage;

namespace {

template <typename T>
T * liveHandle(uint64_t token, HandleKind kind) {
    MemoryInstance & inst = MemoryInstance::global();
    if (!inst.created()) return nullptr;
    return static_cast<T *>(inst.lookupHandle(token, kind));
}

bool kindValid(uint32_t kind) { return kind <= static_cast<uint32_t>(PageKind::Mtp); }

}  // namespace

extern "C" {

// ---- VramPagePool ----------------------------------------------------------
SI_MEMORY_API si_memory_status_t
si_page_pool_create(si_memory_instance_t * instance,
                    const si_page_pool_config_t * config,
                    si_page_pool_t ** out_pool) {
    SI_MEMORY_CAPI_TRY
    if (!out_pool) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    *out_pool = nullptr;
    if (!config) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!si::memory::capi::headerValid(&config->header,
                                       sizeof(si_page_pool_config_t), &st))
        return st;
    if (!si::memory::capi::instanceAlive(instance))
        return si::memory::capi::currentInstance() ? SI_MEMORY_ERR_INVALID_ARGUMENT
                                                   : SI_MEMORY_ERR_NO_INSTANCE;
    if (config->num_pages == 0 || config->page_bytes == 0)
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (config->page_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        return SI_MEMORY_ERR_OUT_OF_RANGE;
    PagePoolConfig cfg;
    cfg.num_pages = config->num_pages;
    cfg.page_bytes = static_cast<size_t>(config->page_bytes);
    cfg.alignment = config->alignment;
    MemoryInstance & inst = MemoryInstance::global();
    VramPagePool * p = new VramPagePool();
    std::string err;
    const MemoryStatus ist = p->init(cfg, &inst.manager(), inst.backend(),
                                     /*copy_stream=*/nullptr, &err);
    if (ist != MemoryStatus::Ok) {
        delete p;
        return si::memory::capi::toStatus(ist);
    }
    const uint64_t token = inst.addHandle(p, HandleKind::PagePool);
    if (token == 0) {
        delete p;
        return SI_MEMORY_ERR_BUSY;
    }
    *out_pool = reinterpret_cast<si_page_pool_t *>(static_cast<uintptr_t>(token));
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_destroy(si_page_pool_t * pool) {
    SI_MEMORY_CAPI_TRY
    const uint64_t token = si::memory::capi::tokenOf(pool);
    VramPagePool * p = liveHandle<VramPagePool>(token, HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (p->busy()) return SI_MEMORY_ERR_BUSY;
    void * raw = nullptr;
    if (!MemoryInstance::global().removeHandle(token, HandleKind::PagePool, &raw))
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    delete static_cast<VramPagePool *>(raw);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_alloc(si_page_pool_t * pool,
                                                    uint32_t * out_phys) {
    SI_MEMORY_CAPI_TRY
    if (!out_phys) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const uint32_t phys = p->allocPage();
    if (phys == kInvalidPage) {
        *out_phys = SI_MEMORY_INVALID_PAGE;
        return SI_MEMORY_ERR_BUSY;
    }
    *out_phys = phys;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_begin_load(
    si_page_pool_t * pool, uint32_t phys, const void * host_src,
    uint64_t bytes) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (!host_src) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    if (bytes == 0 || bytes > static_cast<uint64_t>(p->pageBytes()))
        return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->beginLoad(phys, host_src, static_cast<size_t>(bytes))
               ? SI_MEMORY_OK
               : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_begin_spill(
    si_page_pool_t * pool, uint32_t phys, void * host_dst, uint64_t bytes) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (!host_dst) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    if (bytes == 0 || bytes > static_cast<uint64_t>(p->pageBytes()))
        return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->beginSpill(phys, host_dst, static_cast<size_t>(bytes))
               ? SI_MEMORY_OK
               : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_promote(
    si_page_pool_t * pool, uint32_t phys, const void * host_src,
    uint64_t bytes) {
    return si_page_pool_begin_load(pool, phys, host_src, bytes);
}

SI_MEMORY_API si_memory_status_t si_page_pool_demote(
    si_page_pool_t * pool, uint32_t phys, void * host_dst, uint64_t bytes) {
    return si_page_pool_begin_spill(pool, phys, host_dst, bytes);
}

SI_MEMORY_API si_memory_status_t si_page_pool_acquire(si_page_pool_t * pool,
                                                      uint32_t phys) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->acquire(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_release(si_page_pool_t * pool,
                                                      uint32_t phys) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->release(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_release_after(
    si_page_pool_t * pool, uint32_t phys, si_memory_event_t fence) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->releaseAfter(phys, fence) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_retire(si_page_pool_t * pool,
                                                     uint32_t phys,
                                                     si_memory_event_t fence) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->retire(phys, fence) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_discard(si_page_pool_t * pool,
                                                      uint32_t phys) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->discard(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_mark_dirty(si_page_pool_t * pool,
                                                         uint32_t phys) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->markDirty(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_pin(si_page_pool_t * pool,
                                                  uint32_t phys) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->pin(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_unpin(si_page_pool_t * pool,
                                                    uint32_t phys) {
    SI_MEMORY_CAPI_TRY
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->unpin(phys) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_poll(si_page_pool_t * pool,
                                                   uint64_t * out_completed,
                                                   uint32_t * out_errors) {
    SI_MEMORY_CAPI_TRY
    if (!out_completed) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    uint32_t errors = 0;
    const uint32_t completed = p->poll(&errors);
    *out_completed = completed;
    if (out_errors) *out_errors = errors;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_in_flight_copies(
    si_page_pool_t * pool, uint32_t * out_count) {
    SI_MEMORY_CAPI_TRY
    if (!out_count) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_count = p->inFlightCopies();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_busy(si_page_pool_t * pool,
                                                   uint32_t * out_busy) {
    SI_MEMORY_CAPI_TRY
    if (!out_busy) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_busy = p->busy() ? 1u : 0u;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_page_info(
    si_page_pool_t * pool, uint32_t phys, si_page_info_t * out) {
    SI_MEMORY_CAPI_TRY
    if (!out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    si::memory::PageInfo info;
    if (!p->pageInfo(phys, &info)) return SI_MEMORY_ERR_BAD_STATE;
    out->phys = info.phys;
    out->state = static_cast<uint32_t>(info.state);
    out->generation = info.generation;
    out->refcount = info.refcount;
    out->pinned = info.pinned ? 1u : 0u;
    out->dirty = info.dirty ? 1u : 0u;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_page_state(
    si_page_pool_t * pool, uint32_t phys, uint32_t * out_state) {
    SI_MEMORY_CAPI_TRY
    if (!out_state) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    *out_state = static_cast<uint32_t>(p->pageState(phys));
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_stats(si_page_pool_t * pool,
                                                    si_page_pool_stats_t * out) {
    SI_MEMORY_CAPI_TRY
    if (!out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const si::memory::PagePoolStats s = p->stats();
    out->free_pages = s.free_pages;
    out->reserved_pages = s.reserved_pages;
    out->loading_pages = s.loading_pages;
    out->ready_pages = s.ready_pages;
    out->in_use_pages = s.in_use_pages;
    out->pinned_pages = s.pinned_pages;
    out->spilling_pages = s.spilling_pages;
    out->evicting_pages = s.evicting_pages;
    out->owned_events = s.owned_events;
    out->reserved0 = 0;
    out->alloc_calls = s.alloc_calls;
    out->dirty_retire_rejected = s.dirty_retire_rejected;
    out->generation_bumps = s.generation_bumps;
    out->load_calls = s.load_calls;
    out->spill_calls = s.spill_calls;
    out->retire_calls = s.retire_calls;
    out->copy_failures = s.copy_failures;
    out->event_errors = s.event_errors;
    out->live_bytes = static_cast<uint64_t>(s.live_bytes);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_device_base(
    si_page_pool_t * pool, void ** out_ptr) {
    SI_MEMORY_CAPI_TRY
    if (!out_ptr) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_ptr = p->deviceBase();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_page_ptr(
    si_page_pool_t * pool, uint32_t phys, void ** out_ptr) {
    SI_MEMORY_CAPI_TRY
    if (!out_ptr) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (phys >= p->numPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    *out_ptr = p->pagePtr(phys);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_pool_generation_table(
    si_page_pool_t * pool, const uint32_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    VramPagePool * p = liveHandle<VramPagePool>(
        si::memory::capi::tokenOf(pool), HandleKind::PagePool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_table = p->deviceGenerationTable();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

// ---- DevicePageTable -------------------------------------------------------
SI_MEMORY_API si_memory_status_t
si_page_table_create(si_memory_instance_t * instance,
                     const si_page_table_config_t * config,
                     si_page_table_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    *out_table = nullptr;
    if (!config) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!si::memory::capi::headerValid(&config->header,
                                       sizeof(si_page_table_config_t), &st))
        return st;
    if (!si::memory::capi::instanceAlive(instance))
        return si::memory::capi::currentInstance() ? SI_MEMORY_ERR_INVALID_ARGUMENT
                                                   : SI_MEMORY_ERR_NO_INSTANCE;
    if (!kindValid(config->kind)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (config->num_logical_pages == 0) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    PageTableConfig cfg;
    cfg.session_id = config->session_id;
    cfg.layer = config->layer;
    cfg.kind = static_cast<PageKind>(config->kind);
    cfg.num_logical_pages = config->num_logical_pages;
    MemoryInstance & inst = MemoryInstance::global();
    DevicePageTable * t = new DevicePageTable();
    std::string err;
    const MemoryStatus ist = t->init(cfg, &inst.manager(), inst.backend(),
                                     /*copy_stream=*/nullptr, &err);
    if (ist != MemoryStatus::Ok) {
        delete t;
        return si::memory::capi::toStatus(ist);
    }
    const uint64_t token = inst.addHandle(t, HandleKind::PageTable);
    if (token == 0) {
        delete t;
        return SI_MEMORY_ERR_BUSY;
    }
    *out_table = reinterpret_cast<si_page_table_t *>(static_cast<uintptr_t>(token));
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_destroy(si_page_table_t * table) {
    SI_MEMORY_CAPI_TRY
    const uint64_t token = si::memory::capi::tokenOf(table);
    DevicePageTable * t = liveHandle<DevicePageTable>(token, HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (t->busy()) return SI_MEMORY_ERR_BUSY;
    void * raw = nullptr;
    if (!MemoryInstance::global().removeHandle(token, HandleKind::PageTable, &raw))
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    delete static_cast<DevicePageTable *>(raw);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_active_generation(
    si_page_table_t * table, uint32_t * out_generation) {
    SI_MEMORY_CAPI_TRY
    if (!out_generation) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_generation = t->activeGeneration();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_active_buffer_index(
    si_page_table_t * table, uint32_t * out_index) {
    SI_MEMORY_CAPI_TRY
    if (!out_index) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_index = t->activeBufferIndex();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_active_table(
    si_page_table_t * table, const si_pte_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const Pte * p = t->activeTable();
    if (!p) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_table = reinterpret_cast<const si_pte_t *>(p);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_device_buffer(
    si_page_table_t * table, uint32_t buffer_index, const si_pte_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (buffer_index > 1) return SI_MEMORY_ERR_OUT_OF_RANGE;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const Pte * p = t->deviceBuffer(buffer_index);
    if (!p) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_table = reinterpret_cast<const si_pte_t *>(p);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_begin_update(
    si_page_table_t * table) {
    SI_MEMORY_CAPI_TRY
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    std::string err;
    return t->beginUpdate(&err) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_set_pte(si_page_table_t * table,
                                                       uint32_t logical_page,
                                                       const si_pte_t * pte) {
    SI_MEMORY_CAPI_TRY
    if (!pte) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!kindValid(pte->kind)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (logical_page >= t->numLogicalPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    Pte p;
    p.phys_page = pte->phys_page;
    p.generation = pte->generation;
    p.flags = pte->flags;
    p.kind = pte->kind;
    return t->setPte(logical_page, p) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_clear_pte(
    si_page_table_t * table, uint32_t logical_page) {
    SI_MEMORY_CAPI_TRY
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (logical_page >= t->numLogicalPages()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return t->clearPte(logical_page) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_publish_async(
    si_page_table_t * table, si_memory_event_t * out_event) {
    SI_MEMORY_CAPI_TRY
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    void * ev = nullptr;
    std::string err;
    if (!t->publishAsync(&ev, &err)) return SI_MEMORY_ERR_BAD_STATE;
    if (out_event) *out_event = ev;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_commit_generation(
    si_page_table_t * table, si_memory_event_t compute_fence) {
    SI_MEMORY_CAPI_TRY
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    std::string err;
    return t->commitGeneration(compute_fence, &err) ? SI_MEMORY_OK
                                                    : SI_MEMORY_ERR_NOT_READY;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_poll(si_page_table_t * table,
                                                    uint32_t * out_any,
                                                    uint32_t * out_errors) {
    SI_MEMORY_CAPI_TRY
    if (!out_any) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    uint32_t errors = 0;
    const bool any = t->poll(&errors);
    *out_any = any ? 1u : 0u;
    if (out_errors) *out_errors = errors;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_publish_generation(
    si_page_table_t * table, uint32_t * out_generation) {
    SI_MEMORY_CAPI_TRY
    if (!out_generation) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_generation = t->publishGeneration();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_committed_publish_count(
    si_page_table_t * table, uint32_t * out_count) {
    SI_MEMORY_CAPI_TRY
    if (!out_count) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_count = t->committedPublishCount();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_page_table_stats(
    si_page_table_t * table, si_page_table_stats_t * out) {
    SI_MEMORY_CAPI_TRY
    if (!out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    DevicePageTable * t = liveHandle<DevicePageTable>(
        si::memory::capi::tokenOf(table), HandleKind::PageTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const si::memory::PageTableStats & s = t->stats();
    out->publish_count = s.publish_count;
    out->commit_count = s.commit_count;
    out->begin_update_calls = s.begin_update_calls;
    out->rejected_update_inflight = s.rejected_update_inflight;
    out->rejected_update_pending_commit = s.rejected_update_pending_commit;
    out->rejected_commit_not_ready = s.rejected_commit_not_ready;
    out->rejected_commit_fence_pending = s.rejected_commit_fence_pending;
    out->rejected_commit_no_pending = s.rejected_commit_no_pending;
    out->copy_failures = s.copy_failures;
    out->event_errors = s.event_errors;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

// ---- pure device helpers ---------------------------------------------------
SI_MEMORY_API uint32_t si_device_page_lookup(
    const si_pte_t * table, uint32_t num_logical_pages, uint32_t logical_page,
    const uint32_t * page_generation, uint32_t num_phys_pages,
    uint32_t expected_kind, uint32_t check_kind) {
    return si::memory::deviceLookup(
        reinterpret_cast<const Pte *>(table), num_logical_pages, logical_page,
        page_generation, num_phys_pages, expected_kind, check_kind != 0);
}

SI_MEMORY_API si_pte_t si_make_pte(uint32_t phys_page, uint32_t generation,
                                   uint32_t kind, uint32_t flags) {
    si_pte_t p;
    p.phys_page = phys_page;
    p.generation = generation;
    p.flags = flags;
    p.kind = kind;
    return p;
}

}  /* extern "C" */
