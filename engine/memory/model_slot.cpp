// ModelSlot / ModelSlotManager implementation — see model_slot.hpp.
#include "memory/model_slot.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <set>
#include <sstream>

namespace si {

namespace {

const char * kErrNull = "null argument";
const char * kErrBusy = "model slot busy (active session/run or occupied)";
const char * kErrNoFree = "no free model slot (single-model stage: unmount first)";
const char * kErrGeneration = "stale or invalid model slot generation";
const char * kErrState = "model slot is not Ready";

uint64_t alignUp(uint64_t v, uint32_t a) {
    if (a <= 1) return v;
    const uint64_t mask = static_cast<uint64_t>(a) - 1u;
    return (v + mask) & ~mask;
}

bool isPow2(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

void setErr(std::string * err, const std::string & msg) {
    if (err) *err = msg;
}

uint64_t nowMs() {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

uint64_t planHash(const ModelMountPlan & plan) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const std::string & s) {
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    };
    auto mixU = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v >> (i * 8)) & 0xffu; h *= 1099511628211ull; }
    };
    mix(plan.model_id); mix(plan.model_family); mix(plan.spec_hash);
    for (const auto & p : plan.non_expert) {
        mix(p.name); mixU(p.bytes); mixU(p.alignment); mixU(p.layer); mixU(p.quant);
    }
    for (const auto & e : plan.expert_layers) {
        mixU(e.layer); mixU(e.num_experts); mixU(e.segment_bytes); mixU(e.reserved_slots);
    }
    for (const auto & s : plan.state_layouts) {
        mixU(s.kind); mixU(s.page_bytes); mixU(s.reserved_hint_bytes);
    }
    for (const auto & t : plan.tensors) {
        mix(t.name); mix(t.region); mixU(t.offset); mixU(t.bytes);
        mixU(t.quant); mixU(t.layer); mixU(t.flags);
    }
    for (const auto & o : plan.operations) {
        mix(o.name); mix(o.op); mixU(o.layer);
        for (const auto & in : o.inputs) mix(in);
        for (const auto & out : o.outputs) mix(out);
        for (const auto & kv : o.attrs) { mix(kv.first); mix(kv.second); }
    }
    return h ? h : 1;
}

} // namespace

const char * modelSlotStateName(ModelSlotState state) {
    switch (state) {
        case ModelSlotState::Empty: return "EMPTY";
        case ModelSlotState::Planning: return "PLANNING";
        case ModelSlotState::Reserving: return "RESERVING";
        case ModelSlotState::Prefilling: return "PREFILLING";
        case ModelSlotState::Binding: return "BINDING";
        case ModelSlotState::Ready: return "READY";
        case ModelSlotState::Unmounting: return "UNMOUNTING";
        case ModelSlotState::Failed: return "FAILED";
    }
    return "UNKNOWN";
}

// ---- InMemoryModelSlotParameterService ------------------------------------

bool InMemoryModelSlotParameterService::stage(const ParameterImportRequest & req,
                                               ParameterSetId * out_id,
                                               std::string * err) {
    if (!out_id) { setErr(err, kErrNull); return false; }
    if (req.source.empty() || req.format.empty()) {
        setErr(err, "parameter import requires source and format");
        return false;
    }
    const ParameterSetId id = next_id_++;
    Entry e;
    e.set.id = id;
    e.set.version = next_version_++;
    e.set.source = req.source;
    e.set.format = req.format;
    e.set.namespace_id = req.namespace_id;
    e.set.raw_payload = req.payload;
    e.set.fields = req.fields;
    sets_[id] = std::move(e);
    *out_id = id;
    if (err) err->clear();
    return true;
}

bool InMemoryModelSlotParameterService::get(ParameterSetId id,
                                             ResolvedParameterSet * out,
                                             std::string * err) const {
    if (!out) { setErr(err, kErrNull); return false; }
    if (id == kEmptyParameterSetId) {
        *out = ResolvedParameterSet{};
        out->id = 0;
        if (err) err->clear();
        return true;
    }
    auto it = sets_.find(id);
    if (it == sets_.end()) { setErr(err, "parameter set not found"); return false; }
    if (!it->second.committed) {
        setErr(err, "parameter set is staged but not committed");
        return false;
    }
    *out = it->second.set;
    if (err) err->clear();
    return true;
}

bool InMemoryModelSlotParameterService::commit(ParameterSetId id, std::string * err) {
    auto it = sets_.find(id);
    if (it == sets_.end()) { setErr(err, "parameter set not found"); return false; }
    if (it->second.committed) { setErr(err, "parameter set already committed"); return false; }
    it->second.committed = true;
    if (err) err->clear();
    return true;
}

void InMemoryModelSlotParameterService::discard(ParameterSetId id) {
    sets_.erase(id);
}

// ---- ModelSlotManager ------------------------------------------------------

ModelSlotManager::ModelSlotManager(const ModelSlotManagerConfig & config,
                                   IModelSlotMemoryAuthority * authority,
                                   IModelSlotPlugin * model_plugin,
                                   IBackendSlotPlugin * backend_plugin,
                                   IModelSlotParameterService * params)
    : config_(config), authority_(authority), model_plugin_(model_plugin),
      backend_plugin_(backend_plugin), params_(params) {
    const uint32_t n = config_.max_slots == 0 ? 1u : config_.max_slots;
    slots_.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        auto s = std::make_unique<ModelSlot>();
        s->slot_id = i;
        slots_.push_back(std::move(s));
    }
}

ModelSlotManager::~ModelSlotManager() {
    for (auto & sp : slots_) {
        ModelSlot & slot = *sp;
        if (slot.backend_script && backend_plugin_)
            backend_plugin_->destroyScript(slot.backend_script);
        if (slot.model_context && model_plugin_)
            model_plugin_->unbindMountedSlot(slot.model_context);
        if (authority_ && (slot.ledger.valid || slot.ledger.reservation_id != 0 ||
                           !slot.ledger.object_ids.empty())) {
            authority_->release(slot.ledger);
        }
        slot.backend_script = nullptr;
        slot.model_context = nullptr;
        slot.ledger = SlotReservationLedger{};
        slot.state = ModelSlotState::Empty;
    }
}

ModelSlot * ModelSlotManager::findSlot(ModelSlotId slot_id) {
    if (slot_id >= slots_.size()) return nullptr;
    return slots_[slot_id].get();
}

const ModelSlot * ModelSlotManager::findSlot(ModelSlotId slot_id) const {
    if (slot_id >= slots_.size()) return nullptr;
    return slots_[slot_id].get();
}

ModelSlot * ModelSlotManager::reserveFreeSlot() {
    for (auto & sp : slots_) {
        if (sp->state == ModelSlotState::Empty) return sp.get();
    }
    return nullptr;
}

ModelSlotView ModelSlotManager::makeView(const ModelSlot & slot) const {
    ModelSlotView v;
    v.slot_id = slot.slot_id;
    v.generation = slot.generation;
    v.model_id = slot.model_id.empty() ? nullptr : slot.model_id.c_str();
    v.non_expert_regions = slot.ledger.non_expert_regions.empty()
                               ? nullptr : slot.ledger.non_expert_regions.data();
    v.non_expert_count = slot.ledger.non_expert_regions.size();
    v.expert_layers = slot.ledger.expert_layers.empty()
                          ? nullptr : slot.ledger.expert_layers.data();
    v.expert_layer_count = slot.ledger.expert_layers.size();
    v.state = &slot.ledger.state;
    return v;
}

bool ModelSlotManager::normalizePlan(ModelMountPlan * plan, std::string * err) {
    if (!plan) { setErr(err, kErrNull); return false; }
    if (plan->model_id.empty()) { setErr(err, "mount plan missing model_id"); return false; }
    uint64_t non_expert_bytes = 0;
    for (auto & p : plan->non_expert) {
        if (p.name.empty() || p.bytes == 0) {
            setErr(err, "non-expert param object requires name and non-zero bytes");
            return false;
        }
        if (p.alignment == 0) p.alignment = 256;
        if (!isPow2(p.alignment)) {
            setErr(err, "non-expert param alignment must be power of two");
            return false;
        }
        non_expert_bytes += alignUp(p.bytes, p.alignment);
    }
    uint64_t expert_bytes = 0;
    for (auto & e : plan->expert_layers) {
        if (e.num_experts == 0 || e.segment_bytes == 0) {
            setErr(err, "expert layer requires num_experts>0 and segment_bytes>0");
            return false;
        }
        if (e.reserved_slots < e.min_reserved_slots)
            e.reserved_slots = e.min_reserved_slots;
        if (e.reserved_slots == 0) {
            setErr(err, "expert layer requires reserved_slots>0");
            return false;
        }
        expert_bytes += static_cast<uint64_t>(e.reserved_slots) * e.segment_bytes;
    }
    std::set<std::string> tensor_names;
    for (const auto & t : plan->tensors) {
        if (t.name.empty() || t.region.empty() || t.bytes == 0) {
            setErr(err, "tensor descriptor requires name, region and non-zero bytes");
            return false;
        }
        if (!tensor_names.insert(t.name).second) {
            setErr(err, "duplicate tensor name in mount plan: " + t.name);
            return false;
        }
    }
    std::set<std::string> op_names;
    for (const auto & o : plan->operations) {
        if (o.name.empty() || o.op.empty()) {
            setErr(err, "operation descriptor requires name and op key");
            return false;
        }
        if (!op_names.insert(o.name).second) {
            setErr(err, "duplicate operation name in mount plan: " + o.name);
            return false;
        }
        for (const auto & in : o.inputs) {
            if (!tensor_names.count(in)) {
                setErr(err, "operation " + o.name + " references unknown input tensor: " + in);
                return false;
            }
        }
        for (const auto & out : o.outputs) {
            if (!tensor_names.count(out)) {
                setErr(err, "operation " + o.name + " references unknown output tensor: " + out);
                return false;
            }
        }
    }
    const uint64_t computed = non_expert_bytes + expert_bytes;
    if (plan->total_required_bytes == 0) plan->total_required_bytes = computed;
    if (plan->total_required_bytes < computed) {
        setErr(err, "mount plan total_required_bytes smaller than descriptor sum");
        return false;
    }
    bool numeric = !plan->plan_hash.empty();
    for (unsigned char c : plan->plan_hash) {
        if (!std::isdigit(c)) { numeric = false; break; }
    }
    if (!numeric) plan->plan_hash = std::to_string(planHash(*plan));
    return true;
}

bool ModelSlotManager::rollback(ModelSlot & slot, std::string * err) {
    (void)err;
    if (slot.backend_script) {
        if (backend_plugin_) backend_plugin_->destroyScript(slot.backend_script);
        slot.backend_script = nullptr;
    }
    if (slot.model_context) {
        if (model_plugin_) model_plugin_->unbindMountedSlot(slot.model_context);
        slot.model_context = nullptr;
    }
    if (authority_ && (slot.ledger.valid || slot.ledger.reservation_id != 0 ||
                       !slot.ledger.object_ids.empty())) {
        authority_->release(slot.ledger);
    }
    slot.ledger = SlotReservationLedger{};
    slot.plan = ModelMountPlan{};
    slot.backend_options.clear();
    slot.model_id.clear();
    slot.model_family.clear();
    slot.spec_hash.clear();
    slot.parameter_set_id = kEmptyParameterSetId;
    slot.plan_hash = 0;
    slot.active_sessions = 0;
    slot.active_runs = 0;
    slot.backend_script_generation = 0;
    slot.generation += 1;
    slot.state = ModelSlotState::Empty;
    return true;
}

bool ModelSlotManager::mount(const ModelMountRequest & req,
                             ModelMountResult * out, std::string * err) {
    if (!out) { setErr(err, kErrNull); return false; }
    if (!authority_ || !model_plugin_ || !backend_plugin_) {
        setErr(err, "ModelSlotManager: authority/model/backend plugin not configured");
        return false;
    }
    ModelSlot * slot = reserveFreeSlot();
    if (!slot) {
        setErr(err, kErrNoFree);
        return false;
    }
    // Clean record, keeping stable slot_id/generation history.
    const ModelSlotId sid = slot->slot_id;
    const ModelSlotGeneration gen = slot->generation;
    *slot = ModelSlot{};
    slot->slot_id = sid;
    slot->generation = gen + 1;
    if (slot->generation == 0) slot->generation = 1;
    slot->state = ModelSlotState::Planning;
    slot->last_error_code = 0;
    slot->last_error.clear();

    auto fail = [&](const std::string & msg) -> bool {
        slot->last_error = msg;
        slot->last_error_code = 1;
        rollback(*slot, nullptr);
        if (slot->state == ModelSlotState::Empty) stats_.failed_mounts++;
        setErr(err, msg);
        return false;
    };

    ResolvedParameterSet params;
    if (req.parameter_set_id != kEmptyParameterSetId) {
        if (!params_) return fail("mount requested parameter set without parameter service");
        if (!params_->get(req.parameter_set_id, &params, err))
            return fail(err && !err->empty() ? *err : "parameter set not available");
    } else {
        params = ResolvedParameterSet{};
        params.id = kEmptyParameterSetId;
    }

    slot->parameter_set_id = params.id;
    if (!model_plugin_->resolveMountPlan(req.model_dir, params, &slot->plan, err))
        return fail(err && !err->empty() ? *err : "model plugin resolveMountPlan failed");
    if (!normalizePlan(&slot->plan, err))
        return fail(err && !err->empty() ? *err : "invalid ModelMountPlan");

    slot->model_id = slot->plan.model_id;
    slot->model_family = slot->plan.model_family;
    slot->spec_hash = slot->plan.spec_hash;
    slot->plan_hash = std::strtoull(slot->plan.plan_hash.c_str(), nullptr, 10);
    slot->state = ModelSlotState::Reserving;

    if (!authority_->reserve(slot->slot_id, slot->plan, &slot->ledger, err))
        return fail(err && !err->empty() ? *err : "NexusDB/memory authority reserve failed");
    if (!slot->ledger.valid) return fail("memory authority returned invalid reservation ledger");
    if (slot->ledger.non_expert_regions.size() != slot->plan.non_expert.size())
        return fail("reservation non-expert region count does not match MountPlan");
    if (slot->ledger.expert_layers.size() != slot->plan.expert_layers.size())
        return fail("reservation expert layer count does not match MountPlan");

    slot->state = ModelSlotState::Prefilling;
    if (!authority_->prefillNonExpert(slot->ledger, slot->plan, err))
        return fail(err && !err->empty() ? *err : "non-expert parameter prefill failed");
    for (const auto & r : slot->ledger.non_expert_regions) {
        if (!r.resident || r.device_ptr == nullptr)
            return fail("non-expert parameter region not resident after prefill");
    }

    slot->state = ModelSlotState::Binding;
    const ModelSlotView bind_view = makeView(*slot);
    if (!model_plugin_->bindMountedSlot(bind_view, params, &slot->model_context, err))
        return fail(err && !err->empty() ? *err : "model plugin bindMountedSlot failed");
    if (!slot->model_context) return fail("model plugin returned null bound context");

    slot->backend_options = req.backend_options;
    if (!backend_plugin_->generateScript(bind_view, slot->plan,
                                         slot->backend_options.empty() ? nullptr
                                                                       : slot->backend_options.data(),
                                         slot->backend_options.size(),
                                         &slot->backend_script, err))
        return fail(err && !err->empty() ? *err : "backend plugin generateScript failed");
    if (!slot->backend_script) return fail("backend plugin returned null inference script");

    if (!authority_->commit(slot->ledger, err))
        return fail(err && !err->empty() ? *err : "memory authority commit failed");

    slot->backend_script_generation = slot->generation;
    slot->mounted_at_ms = nowMs();
    slot->state = ModelSlotState::Ready;
    stats_.mounts++;
    stats_.script_generations++;
    out->slot_id = slot->slot_id;
    out->generation = slot->generation;
    out->view = makeView(*slot);
    if (err) err->clear();
    return true;
}

bool ModelSlotManager::unmount(ModelSlotId slot_id, ModelSlotGeneration generation,
                               std::string * err) {
    ModelSlot * slot = findSlot(slot_id);
    if (!slot) { setErr(err, "model slot not found"); return false; }
    if (slot->generation != generation) { setErr(err, kErrGeneration); return false; }
    if (slot->state != ModelSlotState::Ready) { setErr(err, kErrState); return false; }
    if (slot->active_sessions != 0 || slot->active_runs != 0) {
        setErr(err, kErrBusy);
        return false;
    }
    slot->state = ModelSlotState::Unmounting;
    if (slot->backend_script) {
        backend_plugin_->destroyScript(slot->backend_script);
        slot->backend_script = nullptr;
    }
    if (slot->model_context) {
        model_plugin_->unbindMountedSlot(slot->model_context);
        slot->model_context = nullptr;
    }
    const uint64_t released = slot->ledger.hbm_bytes_reserved;
    authority_->release(slot->ledger);
    stats_.unmounts++;
    stats_.released_bytes += released;
    slot->ledger = SlotReservationLedger{};
    slot->plan = ModelMountPlan{};
    slot->backend_options.clear();
    slot->model_id.clear();
    slot->model_family.clear();
    slot->spec_hash.clear();
    slot->parameter_set_id = kEmptyParameterSetId;
    slot->plan_hash = 0;
    slot->backend_script_generation = 0;
    slot->active_sessions = 0;
    slot->active_runs = 0;
    slot->generation += 1;
    if (slot->generation == 0) slot->generation = 1;
    slot->state = ModelSlotState::Empty;
    if (err) err->clear();
    return true;
}

bool ModelSlotManager::retainSession(ModelSlotId slot_id, ModelSlotGeneration generation,
                                     std::string * err) {
    ModelSlot * slot = findSlot(slot_id);
    if (!slot || slot->generation != generation) { setErr(err, kErrGeneration); return false; }
    if (slot->state != ModelSlotState::Ready) { setErr(err, kErrState); return false; }
    slot->active_sessions++;
    if (err) err->clear();
    return true;
}

bool ModelSlotManager::releaseSession(ModelSlotId slot_id, ModelSlotGeneration generation,
                                      std::string * err) {
    ModelSlot * slot = findSlot(slot_id);
    if (!slot || slot->generation != generation) { setErr(err, kErrGeneration); return false; }
    if (slot->active_sessions == 0) { setErr(err, "session refcount underflow"); return false; }
    slot->active_sessions--;
    if (err) err->clear();
    return true;
}

bool ModelSlotManager::retainRun(ModelSlotId slot_id, ModelSlotGeneration generation,
                                 std::string * err) {
    ModelSlot * slot = findSlot(slot_id);
    if (!slot || slot->generation != generation) { setErr(err, kErrGeneration); return false; }
    if (slot->state != ModelSlotState::Ready) { setErr(err, kErrState); return false; }
    slot->active_runs++;
    if (err) err->clear();
    return true;
}

bool ModelSlotManager::releaseRun(ModelSlotId slot_id, ModelSlotGeneration generation,
                                  std::string * err) {
    ModelSlot * slot = findSlot(slot_id);
    if (!slot || slot->generation != generation) { setErr(err, kErrGeneration); return false; }
    if (slot->active_runs == 0) { setErr(err, "run refcount underflow"); return false; }
    slot->active_runs--;
    if (err) err->clear();
    return true;
}

bool ModelSlotManager::getView(ModelSlotId slot_id, ModelSlotGeneration generation,
                               ModelSlotView * out, std::string * err) const {
    if (!out) { setErr(err, kErrNull); return false; }
    const ModelSlot * slot = findSlot(slot_id);
    if (!slot || slot->generation != generation) { setErr(err, kErrGeneration); return false; }
    if (slot->state != ModelSlotState::Ready) { setErr(err, kErrState); return false; }
    *out = makeView(*slot);
    if (err) err->clear();
    return true;
}

const ModelSlot * ModelSlotManager::slot(ModelSlotId slot_id) const {
    return findSlot(slot_id);
}

std::string ModelSlotManager::statsJson() const {
    std::ostringstream os;
    os << "{\"max_slots\":" << slots_.size()
       << ",\"mounts\":" << stats_.mounts
       << ",\"unmounts\":" << stats_.unmounts
       << ",\"failed_mounts\":" << stats_.failed_mounts
       << ",\"rollback_failures\":" << stats_.rollback_failures
       << ",\"released_bytes\":" << stats_.released_bytes
       << ",\"script_generations\":" << stats_.script_generations
       << ",\"slots\":[";
    for (size_t i = 0; i < slots_.size(); ++i) {
        const ModelSlot & s = *slots_[i];
        if (i) os << ",";
        os << "{\"slot_id\":" << s.slot_id
           << ",\"state\":\"" << modelSlotStateName(s.state) << "\""
           << ",\"generation\":" << s.generation
           << ",\"active_sessions\":" << s.active_sessions
           << ",\"active_runs\":" << s.active_runs
           << ",\"hbm_bytes_reserved\":" << s.ledger.hbm_bytes_reserved
           << "}";
    }
    os << "]}";
    return os.str();
}

} // namespace si
