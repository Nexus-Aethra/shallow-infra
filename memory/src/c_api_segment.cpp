// C ABI v0 — SegmentSlotPool / SegmentTable handles + pure device helpers.
#include "c_api_internal.hpp"

#include "shallow_infra/memory/instance.hpp"
#include "shallow_infra/memory/segment_table.hpp"

#include <limits>

using si::memory::HandleKind;
using si::memory::MemoryInstance;
using si::memory::MemoryStatus;
using si::memory::SegmentEntry;
using si::memory::SegmentPoolConfig;
using si::memory::SegmentSlotPool;
using si::memory::SegmentTable;
using si::memory::SegmentTableConfig;
using si::memory::EvictedSlot;
using si::memory::kInvalidSlot;

namespace {

template <typename T>
T * liveHandle(uint64_t token, HandleKind kind) {
    MemoryInstance & inst = MemoryInstance::global();
    if (!inst.created()) return nullptr;
    return static_cast<T *>(inst.lookupHandle(token, kind));
}

}  // namespace

extern "C" {

// ---- SegmentSlotPool -------------------------------------------------------
SI_MEMORY_API si_memory_status_t
si_segment_pool_create(si_memory_instance_t * instance,
                       const si_segment_pool_config_t * config,
                       si_segment_pool_t ** out_pool) {
    SI_MEMORY_CAPI_TRY
    if (!out_pool) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    *out_pool = nullptr;
    if (!config) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!si::memory::capi::headerValid(&config->header,
                                       sizeof(si_segment_pool_config_t), &st))
        return st;
    if (!si::memory::capi::instanceAlive(instance))
        return si::memory::capi::currentInstance() ? SI_MEMORY_ERR_INVALID_ARGUMENT
                                                   : SI_MEMORY_ERR_NO_INSTANCE;
    if (config->num_slots == 0 || config->slot_bytes == 0)
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (config->slot_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        return SI_MEMORY_ERR_OUT_OF_RANGE;
    SegmentPoolConfig cfg;
    cfg.num_slots = config->num_slots;
    cfg.slot_bytes = static_cast<size_t>(config->slot_bytes);
    cfg.alignment = config->alignment;
    MemoryInstance & inst = MemoryInstance::global();
    SegmentSlotPool * p = new SegmentSlotPool();
    std::string err;
    const MemoryStatus ist = p->init(cfg, &inst.manager(), inst.backend(),
                                     /*copy_stream=*/nullptr, &err);
    if (ist != MemoryStatus::Ok) {
        delete p;
        return si::memory::capi::toStatus(ist);
    }
    const uint64_t token = inst.addHandle(p, HandleKind::SegmentPool);
    if (token == 0) {
        delete p;
        return SI_MEMORY_ERR_BUSY;
    }
    *out_pool = reinterpret_cast<si_segment_pool_t *>(static_cast<uintptr_t>(token));
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t
si_segment_pool_destroy(si_segment_pool_t * pool) {
    SI_MEMORY_CAPI_TRY
    const uint64_t token = si::memory::capi::tokenOf(pool);
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(token, HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (p->busy()) return SI_MEMORY_ERR_BUSY;
    void * raw = nullptr;
    if (!MemoryInstance::global().removeHandle(token, HandleKind::SegmentPool, &raw))
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    delete static_cast<SegmentSlotPool *>(raw);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_alloc(
    si_segment_pool_t * pool, uint32_t * out_slot,
    uint32_t * out_evicted_slot, uint32_t * out_evicted_generation) {
    SI_MEMORY_CAPI_TRY
    if (!out_slot) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    EvictedSlot ev;
    const uint32_t slot = p->allocSlot(&ev);
    if (slot == kInvalidSlot) {
        *out_slot = SI_MEMORY_INVALID_SLOT;
        return SI_MEMORY_ERR_BUSY;
    }
    *out_slot = slot;
    if (out_evicted_slot) *out_evicted_slot = ev.slot;
    if (out_evicted_generation) *out_evicted_generation = ev.generation;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_begin_load(
    si_segment_pool_t * pool, uint32_t slot, const void * host_src,
    uint64_t bytes) {
    SI_MEMORY_CAPI_TRY
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (!host_src) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    if (bytes == 0 || bytes > static_cast<uint64_t>(p->slotBytes()))
        return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->beginLoad(slot, host_src, static_cast<size_t>(bytes))
               ? SI_MEMORY_OK
               : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_acquire(
    si_segment_pool_t * pool, uint32_t slot) {
    SI_MEMORY_CAPI_TRY
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->acquire(slot) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_release(
    si_segment_pool_t * pool, uint32_t slot) {
    SI_MEMORY_CAPI_TRY
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->release(slot) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_release_after(
    si_segment_pool_t * pool, uint32_t slot, si_memory_event_t fence) {
    SI_MEMORY_CAPI_TRY
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->releaseAfter(slot, fence) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_retire(
    si_segment_pool_t * pool, uint32_t slot, si_memory_event_t fence) {
    SI_MEMORY_CAPI_TRY
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->retire(slot, fence) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_pin(si_segment_pool_t * pool,
                                                     uint32_t slot) {
    SI_MEMORY_CAPI_TRY
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->pin(slot) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_unpin(si_segment_pool_t * pool,
                                                       uint32_t slot) {
    SI_MEMORY_CAPI_TRY
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return p->unpin(slot) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_poll(
    si_segment_pool_t * pool, uint64_t * out_transitions,
    uint32_t * out_errors) {
    SI_MEMORY_CAPI_TRY
    if (!out_transitions) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    uint32_t errors = 0;
    *out_transitions = p->poll(&errors);
    if (out_errors) *out_errors = errors;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_in_flight_copies(
    si_segment_pool_t * pool, uint32_t * out_count) {
    SI_MEMORY_CAPI_TRY
    if (!out_count) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_count = p->inFlightCopies();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_slot_info(
    si_segment_pool_t * pool, uint32_t slot, si_segment_slot_info_t * out) {
    SI_MEMORY_CAPI_TRY
    if (!out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    si::memory::SegmentSlotInfo info;
    if (!p->slotInfo(slot, &info)) return SI_MEMORY_ERR_BAD_STATE;
    out->slot = info.slot;
    out->state = static_cast<uint32_t>(info.state);
    out->generation = info.generation;
    out->refcount = info.refcount;
    out->pinned = info.pinned ? 1u : 0u;
    out->reserved0 = 0;
    out->lru_step = info.lru_step;
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_stats(
    si_segment_pool_t * pool, si_segment_pool_stats_t * out) {
    SI_MEMORY_CAPI_TRY
    if (!out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const si::memory::SegmentPoolStats s = p->stats();
    out->free_slots = s.free_slots;
    out->reserved_slots = s.reserved_slots;
    out->loading_slots = s.loading_slots;
    out->ready_slots = s.ready_slots;
    out->in_use_slots = s.in_use_slots;
    out->pinned_slots = s.pinned_slots;
    out->evicting_slots = s.evicting_slots;
    out->owned_events = s.owned_events;
    out->alloc_calls = s.alloc_calls;
    out->evict_calls = s.evict_calls;
    out->generation_bumps = s.generation_bumps;
    out->load_calls = s.load_calls;
    out->retire_calls = s.retire_calls;
    out->copy_failures = s.copy_failures;
    out->event_errors = s.event_errors;
    out->live_bytes = static_cast<uint64_t>(s.live_bytes);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_device_base(
    si_segment_pool_t * pool, void ** out_ptr) {
    SI_MEMORY_CAPI_TRY
    if (!out_ptr) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_ptr = p->deviceBase();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_slot_ptr(
    si_segment_pool_t * pool, uint32_t slot, void ** out_ptr) {
    SI_MEMORY_CAPI_TRY
    if (!out_ptr) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (slot >= p->numSlots()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    *out_ptr = p->slotPtr(slot);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_pool_generation_table(
    si_segment_pool_t * pool, const uint32_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentSlotPool * p = liveHandle<SegmentSlotPool>(
        si::memory::capi::tokenOf(pool), HandleKind::SegmentPool);
    if (!p) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_table = p->deviceGenerationTable();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

// ---- SegmentTable ----------------------------------------------------------
SI_MEMORY_API si_memory_status_t
si_segment_table_create(si_memory_instance_t * instance,
                        const si_segment_table_config_t * config,
                        si_segment_table_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    *out_table = nullptr;
    if (!config) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!si::memory::capi::headerValid(&config->header,
                                       sizeof(si_segment_table_config_t), &st))
        return st;
    if (!si::memory::capi::instanceAlive(instance))
        return si::memory::capi::currentInstance() ? SI_MEMORY_ERR_INVALID_ARGUMENT
                                                   : SI_MEMORY_ERR_NO_INSTANCE;
    if (config->num_experts == 0) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentTableConfig cfg;
    cfg.layer = config->layer;
    cfg.num_experts = config->num_experts;
    MemoryInstance & inst = MemoryInstance::global();
    SegmentTable * t = new SegmentTable();
    std::string err;
    const MemoryStatus ist = t->init(cfg, &inst.manager(), inst.backend(),
                                     /*copy_stream=*/nullptr, &err);
    if (ist != MemoryStatus::Ok) {
        delete t;
        return si::memory::capi::toStatus(ist);
    }
    const uint64_t token = inst.addHandle(t, HandleKind::SegmentTable);
    if (token == 0) {
        delete t;
        return SI_MEMORY_ERR_BUSY;
    }
    *out_table = reinterpret_cast<si_segment_table_t *>(static_cast<uintptr_t>(token));
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t
si_segment_table_destroy(si_segment_table_t * table) {
    SI_MEMORY_CAPI_TRY
    const uint64_t token = si::memory::capi::tokenOf(table);
    SegmentTable * t = liveHandle<SegmentTable>(token, HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (t->busy()) return SI_MEMORY_ERR_BUSY;
    void * raw = nullptr;
    if (!MemoryInstance::global().removeHandle(token, HandleKind::SegmentTable, &raw))
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    delete static_cast<SegmentTable *>(raw);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t
si_segment_table_begin_update(si_segment_table_t * table) {
    SI_MEMORY_CAPI_TRY
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    std::string err;
    return t->beginUpdate(&err) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_set_entry(
    si_segment_table_t * table, uint32_t expert_id,
    const si_segment_entry_t * entry) {
    SI_MEMORY_CAPI_TRY
    if (!entry) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (expert_id >= t->numExperts()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    SegmentEntry e;
    e.slot = entry->slot;
    e.generation = entry->generation;
    e.flags = entry->flags;
    e.expert_id = entry->expert_id;
    return t->setEntry(expert_id, e) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_clear_entry(
    si_segment_table_t * table, uint32_t expert_id) {
    SI_MEMORY_CAPI_TRY
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    if (expert_id >= t->numExperts()) return SI_MEMORY_ERR_OUT_OF_RANGE;
    return t->clearEntry(expert_id) ? SI_MEMORY_OK : SI_MEMORY_ERR_BAD_STATE;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_publish_async(
    si_segment_table_t * table, si_memory_event_t * out_event) {
    SI_MEMORY_CAPI_TRY
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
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

SI_MEMORY_API si_memory_status_t si_segment_table_commit_generation(
    si_segment_table_t * table, si_memory_event_t compute_fence) {
    SI_MEMORY_CAPI_TRY
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    std::string err;
    return t->commitGeneration(compute_fence, &err) ? SI_MEMORY_OK
                                                    : SI_MEMORY_ERR_NOT_READY;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_poll(
    si_segment_table_t * table, uint32_t * out_any, uint32_t * out_errors) {
    SI_MEMORY_CAPI_TRY
    if (!out_any) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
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

SI_MEMORY_API si_memory_status_t si_segment_table_active_generation(
    si_segment_table_t * table, uint32_t * out_generation) {
    SI_MEMORY_CAPI_TRY
    if (!out_generation) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_generation = t->activeGeneration();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_active_buffer_index(
    si_segment_table_t * table, uint32_t * out_index) {
    SI_MEMORY_CAPI_TRY
    if (!out_index) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    *out_index = t->activeBufferIndex();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_active_table(
    si_segment_table_t * table, const si_segment_entry_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const SegmentEntry * p = t->activeTable();
    if (!p) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_table = reinterpret_cast<const si_segment_entry_t *>(p);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_device_buffer(
    si_segment_table_t * table, uint32_t buffer_index,
    const si_segment_entry_t ** out_table) {
    SI_MEMORY_CAPI_TRY
    if (!out_table) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (buffer_index > 1) return SI_MEMORY_ERR_OUT_OF_RANGE;
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const SegmentEntry * p = t->deviceBuffer(buffer_index);
    if (!p) return SI_MEMORY_ERR_NOT_INITIALIZED;
    *out_table = reinterpret_cast<const si_segment_entry_t *>(p);
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t si_segment_table_stats(
    si_segment_table_t * table, si_segment_table_stats_t * out) {
    SI_MEMORY_CAPI_TRY
    if (!out) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    SegmentTable * t = liveHandle<SegmentTable>(
        si::memory::capi::tokenOf(table), HandleKind::SegmentTable);
    if (!t) return MemoryInstance::global().created()
                        ? SI_MEMORY_ERR_INVALID_ARGUMENT
                        : SI_MEMORY_ERR_NO_INSTANCE;
    const si::memory::SegmentTableStats & s = t->stats();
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
SI_MEMORY_API uint32_t si_device_segment_lookup(
    const si_segment_entry_t * table, uint32_t num_experts, uint32_t expert_id,
    const uint32_t * slot_generation, uint32_t num_slots) {
    return si::memory::deviceSegmentLookup(
        reinterpret_cast<const SegmentEntry *>(table), num_experts, expert_id,
        slot_generation, num_slots);
}

SI_MEMORY_API si_segment_entry_t si_make_segment_entry(
    uint32_t slot, uint32_t generation, uint32_t expert_id, uint32_t flags) {
    si_segment_entry_t e;
    e.slot = slot;
    e.generation = generation;
    e.flags = flags;
    e.expert_id = expert_id;
    return e;
}

}  /* extern "C" */
