#include "memory/nexusdb_model_slot_authority.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace si {

namespace {

uint32_t quantToVram(uint32_t q) {
    return q <= SI_VRAM_QUANT_OTHER ? q : SI_VRAM_QUANT_OTHER;
}

void initObjectDesc(si_vram_object_desc_t * d, uint64_t object_id,
                    uint16_t object_class, uint8_t mapping_kind,
                    uint32_t layer, uint32_t alignment, uint64_t logical_bytes,
                    uint32_t tier_mask) {
    std::memset(d, 0, sizeof(*d));
    d->object_id = object_id;
    d->session_id = 0;
    d->layer = layer;
    d->expert = 0xFFFFu;
    d->object_class = object_class;
    d->policy = 0;
    d->mapping_kind = mapping_kind;
    d->quant = SI_VRAM_QUANT_NONE;
    d->alignment = alignment;
    d->element_bytes = 0;
    d->logical_bytes = logical_bytes;
    d->generation = 1;
    d->ulacache_group = 0;
    d->tier_mask = tier_mask;
    d->hbm.tier = SI_VRAM_TIER_HBM;
    d->host_ram.tier = SI_VRAM_TIER_HOST_RAM;
    d->store.tier = SI_VRAM_TIER_STORE;
}

bool isPow2(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

uint64_t alignUp(uint64_t v, uint32_t a) {
    if (a <= 1) return v;
    const uint64_t mask = static_cast<uint64_t>(a) - 1u;
    return (v + mask) & ~mask;
}

} // namespace

NexusDbModelSlotAuthority::~NexusDbModelSlotAuthority() { shutdown(); }

std::string NexusDbModelSlotAuthority::lastError() const {
    if (!engine_ || !api_.engine_last_error) return {};
    char buf[256] = {};
    api_.engine_last_error(engine_, buf, sizeof(buf));
    return std::string(buf);
}

bool NexusDbModelSlotAuthority::init(ModelMemoryService * memory,
                                     const std::string & nexusdb_lib_path,
                                     const NexusDbAuthorityConfig & config,
                                     std::string * err) {
    auto fail = [&](const std::string & msg) {
        if (err) *err = "NexusDbModelSlotAuthority::init: " + msg;
        return false;
    };
    if (engine_) return fail("already initialized");
    if (!memory || !memory->initialized() || !memory->adapter() ||
        !memory->adapter()->ops()) {
        return fail("ModelMemoryService not initialized");
    }
    std::string path = nexusdb_lib_path;
    if (path.empty()) {
        const char * e = std::getenv("NEXUSDB_LIB");
        if (!e || !*e) e = std::getenv("NEXUSDB_SO");
        if (e && *e) path = e;
    }
    if (path.empty()) return fail("nexusdb lib path missing (set NEXUSDB_LIB)");
    std::string api_err;
    if (!api_.load(path, &api_err)) return fail(api_err);

    si_vram_config_t cfg{};
    cfg.page_bytes = config.page_bytes ? config.page_bytes : 4096;
    cfg.hbm_bytes_limit = config.hbm_bytes_limit;
    cfg.host_ram_bytes_limit = config.host_ram_bytes_limit;
    cfg.store_bytes_limit = 0;
    cfg.pinned_staging_bytes = config.pinned_staging_bytes;
    cfg.backend = memory->adapter()->ops();
    cfg.store.enabled = config.enable_store ? 1u : 0u;
    cfg.store.durability = config.store_durability;
    cfg.store.capacity_pages = config.store_capacity_pages;
    si_vram_engine_t * eng = nullptr;
    const int rc = api_.engine_create(&cfg, &eng);
    if (rc != SI_VRAM_OK || !eng) {
        std::string detail;
        if (eng) {
            char buf[256] = {};
            api_.engine_last_error(eng, buf, sizeof(buf));
            detail = buf;
        }
        if (eng) api_.engine_destroy(eng);
        api_.unload();
        return fail("si_vram_engine_create failed rc=" + std::to_string(rc) +
                    (detail.empty() ? "" : " (" + detail + ")"));
    }
    memory_ = memory;
    engine_ = eng;
    next_reservation_id_ = 1;
    reservations_.clear();
    if (err) err->clear();
    return true;
}

void NexusDbModelSlotAuthority::shutdown() {
    for (auto & kv : reservations_) releaseState(kv.second);
    reservations_.clear();
    if (engine_ && api_.engine_destroy) {
        api_.engine_destroy(engine_);
    }
    engine_ = nullptr;
    memory_ = nullptr;
    api_.unload();
}

bool NexusDbModelSlotAuthority::catalogStats(si_vram_catalog_stats_t * out,
                                             std::string * err) const {
    if (!out || !engine_ || !api_.catalog_stats) {
        if (err) *err = "catalogStats: not initialized";
        return false;
    }
    std::memset(out, 0, sizeof(*out));
    const int rc = api_.catalog_stats(engine_, out);
    if (rc != SI_VRAM_OK) {
        if (err) *err = "catalogStats rc=" + std::to_string(rc) + " " + lastError();
        return false;
    }
    if (err) err->clear();
    return true;
}

bool NexusDbModelSlotAuthority::allocateLease(ReservationState & st,
                                              mem::Purpose purpose,
                                              uint64_t bytes,
                                              uint32_t alignment,
                                              uint64_t * out_lease,
                                              void ** out_ptr,
                                              std::string * err) {
    if (bytes == 0 || !out_lease || !out_ptr) {
        if (err) *err = "allocateLease: invalid argument";
        return false;
    }
    if (alignment == 0) alignment = 256;
    if (!isPow2(alignment)) {
        if (err) *err = "allocateLease: alignment not power of two";
        return false;
    }
    auto * mgr = memory_->vramManager();
    const uint64_t lease = mgr->alloc_in_pool(0, mem::Owner::Engine, purpose, 0,
                                              static_cast<size_t>(bytes), alignment);
    if (lease == 0) {
        if (err) *err = "VramManager HBM lease allocation failed (out of memory?)";
        return false;
    }
    mem::Lease info;
    if (!mgr->lease_info(lease, &info) || !info.ptr) {
        (void)mgr->release_now(lease);
        if (err) *err = "VramManager lease_info failed";
        return false;
    }
    st.lease_ids.push_back(lease);
    *out_lease = lease;
    *out_ptr = info.ptr;
    return true;
}

bool NexusDbModelSlotAuthority::registerObject(ReservationState & st,
                                               si_vram_object_desc_t desc,
                                               uint64_t * out_id,
                                               std::string * err) {
    uint64_t id = 0;
    const int rc = api_.register_object(engine_, &desc, &id);
    if (rc != SI_VRAM_OK) {
        if (err) *err = "si_vram_register_object failed rc=" + std::to_string(rc) +
                        " " + lastError();
        return false;
    }
    if (id == 0) id = desc.object_id;
    st.object_ids.push_back(id);
    st.objects[id] = desc;
    if (out_id) *out_id = id;
    return true;
}

void NexusDbModelSlotAuthority::releaseState(ReservationState & st) {
    if (engine_ && api_.remove_object) {
        for (uint64_t id : st.object_ids) (void)api_.remove_object(engine_, id);
    }
    if (memory_ && memory_->vramManager()) {
        auto * mgr = memory_->vramManager();
        for (uint64_t lease : st.lease_ids) {
            if (!mgr->release_now(lease)) (void)mgr->release(lease);
        }
    }
    st.object_ids.clear();
    st.lease_ids.clear();
    st.objects.clear();
    st.object_lease.clear();
    st.hbm_bytes = 0;
}

bool NexusDbModelSlotAuthority::reserve(ModelSlotId slot_id,
                                        const ModelMountPlan & plan,
                                        SlotReservationLedger * out,
                                        std::string * err) {
    if (!out) { if (err) *err = "reserve: null out"; return false; }
    if (!initialized()) { if (err) *err = "reserve: authority not initialized"; return false; }
    ReservationState st;
    st.id = next_reservation_id_++;
    const uint64_t base = (static_cast<uint64_t>(slot_id) + 1ull) << 32;
    auto rollback = [&]() {
        releaseState(st);
        return false;
    };

    // 1) Non-expert resident parameter HBM regions + catalog objects.
    std::vector<NonExpertParamRegion> regions;
    regions.reserve(plan.non_expert.size());
    for (size_t i = 0; i < plan.non_expert.size(); ++i) {
        const auto & p = plan.non_expert[i];
        const uint32_t align = p.alignment ? p.alignment : 256;
        uint64_t lease = 0;
        void * ptr = nullptr;
        if (!allocateLease(st, mem::Purpose::StaticWeights, p.bytes, align,
                           &lease, &ptr, err)) return rollback();
        const uint64_t oid = base + 1 + i;
        si_vram_object_desc_t d;
        initObjectDesc(&d, oid, SI_VRAM_OBJECT_MODEL_PARAM_RESIDENT,
                       SI_VRAM_MAPPING_EXTENT_MAP, p.layer, align, p.bytes,
                       1u << SI_VRAM_TIER_HBM);
        d.quant = static_cast<uint8_t>(quantToVram(p.quant));
        d.hbm.present = 0; // published after prefill updates HBM placement
        d.hbm.tier = SI_VRAM_TIER_HBM;
        d.hbm.bytes = 0;
        uint64_t rid = 0;
        if (!registerObject(st, d, &rid, err)) return rollback();
        st.object_lease[rid] = lease;
        NonExpertParamRegion r;
        r.name = p.name;
        r.object_id = rid;
        r.device_ptr = ptr;
        r.bytes = p.bytes;
        r.alignment = align;
        r.quant = p.quant;
        r.layer = p.layer;
        r.resident = false;
        regions.push_back(r);
        st.hbm_bytes += alignUp(p.bytes, align);
    }

    // 2) Expert reserved segment arenas + generation tables + catalog objects.
    std::vector<ExpertLayerRuntime> experts;
    experts.reserve(plan.expert_layers.size());
    for (size_t i = 0; i < plan.expert_layers.size(); ++i) {
        const auto & e = plan.expert_layers[i];
        const uint64_t arena_bytes = static_cast<uint64_t>(e.reserved_slots) * e.segment_bytes;
        if (arena_bytes == 0) {
            if (err) *err = "reserve: empty expert arena";
            return rollback();
        }
        uint64_t arena_lease = 0;
        void * arena_ptr = nullptr;
        if (!allocateLease(st, mem::Purpose::ExpertSlotPool, arena_bytes, 256,
                           &arena_lease, &arena_ptr, err)) return rollback();
        const uint64_t gen_bytes = std::max<uint64_t>(256, static_cast<uint64_t>(e.reserved_slots) * 4ull);
        uint64_t gen_lease = 0;
        void * gen_ptr = nullptr;
        if (!allocateLease(st, mem::Purpose::ExpertSlotPool, gen_bytes, 256,
                           &gen_lease, &gen_ptr, err)) return rollback();
        if (!memory_->memsetDevice(gen_ptr, 0, static_cast<size_t>(gen_bytes))) {
            if (err) *err = "reserve: zero generation table failed";
            return rollback();
        }
        const uint64_t oid = base + 0x10000ull + i;
        si_vram_object_desc_t d;
        initObjectDesc(&d, oid, SI_VRAM_OBJECT_EXPERT_PARAM,
                       SI_VRAM_MAPPING_SEGMENT_TABLE, e.layer, 256, arena_bytes,
                       (1u << SI_VRAM_TIER_HBM) | (1u << SI_VRAM_TIER_HOST_RAM));
        d.hbm.present = 1;
        d.hbm.tier = SI_VRAM_TIER_HBM;
        d.hbm.slot = static_cast<uint32_t>(arena_lease & 0xffffffffu);
        d.hbm.offset = 0;
        d.hbm.bytes = arena_bytes;
        uint64_t rid = 0;
        if (!registerObject(st, d, &rid, err)) return rollback();
        st.object_lease[rid] = arena_lease;
        ExpertLayerRuntime er;
        er.layer = e.layer;
        er.num_experts = e.num_experts;
        er.reserved_slots = e.reserved_slots;
        er.segment_bytes = e.segment_bytes;
        er.object_id_base = rid;
        er.slot_arena = arena_ptr;
        er.generation_table = static_cast<const uint32_t *>(gen_ptr);
        experts.push_back(er);
        st.hbm_bytes += arena_bytes + gen_bytes;
    }

    // 3) Runtime state namespace placeholders (catalog only; no HBM pre-alloc).
    StateNamespaceReservation state;
    state.layouts = plan.state_layouts;
    state.reserved_bytes_hint = 0;
    for (size_t i = 0; i < plan.state_layouts.size(); ++i) {
        const auto & s = plan.state_layouts[i];
        const uint64_t bytes = s.page_bytes ? s.page_bytes
                              : (s.reserved_hint_bytes ? s.reserved_hint_bytes : 4096ull);
        const uint32_t align = s.alignment && isPow2(s.alignment) ? s.alignment
                                                                 : 256u;
        const uint64_t oid = base + 0x20000ull + i;
        si_vram_object_desc_t d;
        initObjectDesc(&d, oid, SI_VRAM_OBJECT_RUNTIME_STATE,
                       SI_VRAM_MAPPING_PAGE_TABLE, s.kind, align, bytes,
                       (1u << SI_VRAM_TIER_HBM) | (1u << SI_VRAM_TIER_HOST_RAM));
        d.hbm.present = 0;
        d.host_ram.present = 0;
        uint64_t rid = 0;
        if (!registerObject(st, d, &rid, err)) return rollback();
        if (i == 0) state.object_id_base = rid;
        state.reserved_bytes_hint += s.reserved_hint_bytes;
    }

    reservations_[st.id] = st;

    SlotReservationLedger ledger;
    ledger.valid = true;
    ledger.reservation_id = st.id;
    ledger.object_id_base = base + 1;
    ledger.hbm_bytes_reserved = st.hbm_bytes;
    ledger.object_ids = st.object_ids;
    ledger.lease_ids = st.lease_ids;
    ledger.non_expert_regions = std::move(regions);
    ledger.expert_layers = std::move(experts);
    ledger.state = std::move(state);
    *out = std::move(ledger);
    if (err) err->clear();
    return true;
}

bool NexusDbModelSlotAuthority::prefillNonExpert(SlotReservationLedger & ledger,
                                                 const ModelMountPlan & plan,
                                                 std::string * err) {
    (void)plan;
    if (!initialized() || !ledger.valid) {
        if (err) *err = "prefillNonExpert: invalid ledger";
        return false;
    }
    auto it = reservations_.find(ledger.reservation_id);
    if (it == reservations_.end()) {
        if (err) *err = "prefillNonExpert: reservation not found";
        return false;
    }
    ReservationState & st = it->second;
    for (auto & r : ledger.non_expert_regions) {
        if (!r.device_ptr || r.bytes == 0) {
            if (err) *err = "prefillNonExpert: invalid region";
            return false;
        }
        if (!memory_->memsetDevice(r.device_ptr, 0, static_cast<size_t>(r.bytes))) {
            if (err) *err = "prefillNonExpert: device memset failed";
            return false;
        }
        auto oit = st.objects.find(r.object_id);
        if (oit == st.objects.end()) {
            if (err) *err = "prefillNonExpert: catalog object not found";
            return false;
        }
        auto lit = st.object_lease.find(r.object_id);
        const uint64_t lease = lit != st.object_lease.end() ? lit->second : 0;
        si_vram_object_desc_t d = oit->second;
        d.hbm.present = 1;
        d.hbm.tier = SI_VRAM_TIER_HBM;
        d.hbm.slot = static_cast<uint32_t>(lease & 0xffffffffu);
        d.hbm.offset = 0;
        d.hbm.bytes = r.bytes;
        d.generation = d.generation ? d.generation + 1 : 1;
        const int rc = api_.update_object(engine_, &d);
        if (rc != SI_VRAM_OK) {
            if (err) *err = "prefillNonExpert: si_vram_update_object rc=" +
                            std::to_string(rc) + " " + lastError();
            return false;
        }
        oit->second = d;
        r.resident = true;
    }
    if (err) err->clear();
    return true;
}

bool NexusDbModelSlotAuthority::commit(SlotReservationLedger & ledger,
                                       std::string * err) {
    if (!initialized() || !ledger.valid) {
        if (err) *err = "commit: invalid ledger";
        return false;
    }
    auto it = reservations_.find(ledger.reservation_id);
    if (it == reservations_.end()) {
        if (err) *err = "commit: reservation not found";
        return false;
    }
    for (const auto & r : ledger.non_expert_regions) {
        if (!r.resident || !r.device_ptr) {
            if (err) *err = "commit: non-expert region not resident";
            return false;
        }
    }
    if (err) err->clear();
    return true;
}

void NexusDbModelSlotAuthority::release(SlotReservationLedger & ledger) {
    auto it = reservations_.find(ledger.reservation_id);
    if (it != reservations_.end()) {
        releaseState(it->second);
        reservations_.erase(it);
    }
    ledger.valid = false;
    ledger.reservation_id = 0;
    ledger.object_ids.clear();
    ledger.lease_ids.clear();
    ledger.non_expert_regions.clear();
    ledger.expert_layers.clear();
    ledger.state = StateNamespaceReservation{};
    ledger.hbm_bytes_reserved = 0;
}

} // namespace si
