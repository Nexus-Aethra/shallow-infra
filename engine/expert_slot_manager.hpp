// Shallow Infra — Qwen4 expert slot / residency state machine (C++17).
//
// Faithful, dependency-free port of the qwen4-core Rust `ParameterManager`
// (plugins/shallow-infra-qwen4-core/src/param.rs).  It is the *policy* layer for
// the GPU expert slot pool:
//
//   Free -> Loading -> Ready -> InUse -> Ready
//
// and implements prediction-driven admission:
//   * `current` experts are demanded and pinned for the compute step;
//   * `next_predicted` experts are prefetched on the copy line (one-token-ahead
//     CPU sidecar prediction; the built-in recency predictor is only a
//     fallback driver);
//   * prefetch may only evict Ready, unpinned slots OUTSIDE current ∪ next;
//   * demand may evict a next-predicted non-current slot only when no slot
//     outside the protected working set exists;
//   * among evictable slots the victim is chosen by (protected priority,
//     last_used_step, slot index) — i.e. LRU is the tie-break / no-prediction
//     fallback baseline, never the primary policy;
//   * an in-flight prefetch demanded by compute is waited on via its event
//     without issuing a duplicate copy;
//   * the configured MTP draft layer is static GPU resident and uses no
//     dynamic slots.
//
// The class emits copy ops and event ids but performs no HIP calls; a backend
// (the engine's gpu_hip.cpp or a Clevis plugin) executes them.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace si {

// Model geometry (trunk/MTP layer counts, expert count, slot/cache sizing) is
// injected explicitly by the caller from the parsed Qwen4Config or the runtime
// ModelSpec; this policy header deliberately defines no Qwen4-specific
// constants.  The MTP draft layer is passed as `mtp_layer` (or -1 when absent).

enum class SlotState { Free, Loading, Ready, InUse };
enum class CopyReason { Demand, Prefetch };
enum class HostExpertState { PinnedHostRam, NexusFullMapped };

inline const char * slot_state_str(SlotState s) {
    switch (s) {
        case SlotState::Free: return "free";
        case SlotState::Loading: return "loading";
        case SlotState::Ready: return "ready";
        case SlotState::InUse: return "in_use";
    }
    return "unknown";
}
inline const char * copy_reason_str(CopyReason r) {
    return r == CopyReason::Demand ? "demand" : "prefetch";
}

struct ExpertSlotRef {
    uint16_t expert_id = 0;
    int slot = 0;
    SlotState state = SlotState::Free;
    uint64_t generation = 0;
};

struct ExpertCopyOp {
    int layer = 0;
    uint16_t expert_id = 0;
    int slot = 0;
    uint64_t destination_generation = 0;
    CopyReason reason = CopyReason::Demand;
    uint64_t bytes = 0;
    std::string source_memory_mode = "host_ram_pinned";
    bool wait_before_compute = true;
    bool overlap_with_compute = false;
    uint64_t event_id = 0;
};

struct InflightUpload {
    uint64_t event_id = 0;
    int layer = 0;
    uint16_t expert_id = 0;
    int slot = 0;
    uint64_t destination_generation = 0;
    uint64_t bytes = 0;
    uint64_t step_id = 0;
    CopyReason reason = CopyReason::Prefetch;
};

struct UploadCompleteReport {
    uint64_t event_id = 0;
    int layer = -1;
    int expert_id = -1;
    int slot = -1;
    uint64_t destination_generation = 0;
    bool promoted_to_ready = false;
    bool already_completed = false;
    size_t inflight_remaining = 0;
};

struct EvictionRecord {
    int layer = 0;
    int slot = 0;
    uint16_t evicted_expert = 0;
    uint16_t replaced_by = 0;
    CopyReason reason = CopyReason::Demand;
    bool evicted_was_next_predicted = false;
};

struct DroppedPrefetch {
    uint16_t expert_id = 0;
    std::string reason;
};

struct LayerExpertStep {
    int layer = 0;
    bool static_gpu_resident = false;
    std::vector<uint16_t> current;
    std::vector<uint16_t> next_predicted;
    std::vector<uint16_t> overlap_current_next;
    std::vector<uint16_t> pinned;
    std::vector<ExpertSlotRef> pinned_slots;
    std::vector<ExpertSlotRef> next_slot_map;
    size_t resident_count_before = 0;
    size_t resident_count_after = 0;
    size_t demand_hits = 0, demand_loads = 0;
    size_t prefetch_hits = 0, prefetch_loads = 0;
    std::vector<DroppedPrefetch> prefetch_dropped;
    std::vector<EvictionRecord> evictions;
    size_t evicted_next_predicted = 0;
    std::vector<uint64_t> inflight_demand_waits;
};

struct ExpertStepReport {
    uint64_t step_id = 0;
    uint64_t active_slot_map_generation = 1;
    uint64_t next_slot_map_generation = 2;
    size_t total_layers_reported = 0;
    size_t current_experts_total = 0;
    size_t overlap_current_next_total = 0;
    size_t demand_hits_total = 0, demand_loads_total = 0;
    size_t prefetch_hits_total = 0, prefetch_loads_total = 0;
    size_t prefetch_dropped_total = 0;
    size_t evictions_total = 0, evicted_next_predicted_total = 0;
    size_t demand_inflight_waits_total = 0;
    std::string host_tier_mapping = "host_ram_pinned";
    bool working_set_guard_passed = true;
    std::vector<ExpertCopyOp> copy_ops;
    std::vector<LayerExpertStep> layers;
};

struct ExpertEndReport {
    uint64_t step_id = 0;
    uint64_t active_slot_map_generation = 1;
    uint64_t next_slot_map_generation = 2;
    size_t free_slots = 0, loading_slots = 0, ready_slots = 0, in_use_slots = 0;
    size_t resident_experts = 0;
    size_t inflight_prefetch_uploads = 0;
    uint64_t inflight_prefetch_bytes = 0;
    uint64_t completed_uploads_total = 0;
};

struct ParamManagerState {
    int dynamic_layers = 0;
    int slots_per_layer = 0;
    size_t total_slots = 0;
    size_t free_slots = 0, loading_slots = 0, ready_slots = 0, in_use_slots = 0;
    size_t resident_experts = 0;
    size_t host_experts = 0, host_pinned_experts = 0;
    std::string host_tier_mapping = "host_ram_pinned";
    std::string host_mapped_file;
    uint64_t host_mapped_bytes = 0;
    size_t host_mapped_experts = 0;
    std::string dual_line_mode = "gpu_compute_line+host_prefetch_line";
    size_t inflight_prefetch_uploads = 0;
    uint64_t inflight_prefetch_bytes = 0;
    std::vector<uint64_t> inflight_upload_events;
    uint64_t completed_uploads_total = 0;
    uint64_t gpu_expert_cache_mib = 0;
    uint64_t slot_bytes_approx = 0;
    uint64_t active_slot_map_generation = 1;
    uint64_t next_slot_map_generation = 2;
    uint64_t pending_step = 0;
    bool has_pending_step = false;
    uint64_t last_step_id = 0;
    bool has_last_step = false;
    size_t last_step_overlap_total = 0;
    size_t last_step_demand_loads = 0;
    size_t last_step_prefetch_loads = 0;
    size_t last_step_evictions = 0;
    size_t last_step_prefetch_dropped = 0;
    bool last_step_working_set_guard_passed = true;
};

using ExpertLayerMap = std::map<int, std::vector<uint16_t>>;

namespace detail {
struct ExpertSlot {
    int expert_id = -1; // -1 == none
    SlotState state = SlotState::Free;
    uint32_t pin_count = 0;
    uint64_t generation = 0;
    uint64_t last_used_step = 0;
};
struct LayerExpertCache {
    std::vector<ExpertSlot> slots;
    std::unordered_map<uint16_t, int> resident; // expert -> slot index
    explicit LayerExpertCache(int n) : slots(n) {}
};

inline std::vector<uint16_t> normalized(const std::vector<uint16_t> * in) {
    std::vector<uint16_t> out;
    if (!in) return out;
    std::set<uint16_t> seen;
    for (uint16_t v : *in)
        if (seen.insert(v).second) out.push_back(v);
    return out;
}
} // namespace detail

class ExpertSlotManager {
public:
    // All geometry is explicit: slots_per_layer/dynamic_layers/num_layers/
    // num_experts come from the model config, cache_mib is the host-tier budget
    // for the slot_bytes_approx estimate, and mtp_layer is the static-resident
    // draft block index (-1 when the model has no MTP block).
    ExpertSlotManager(int slots_per_layer,
                      int dynamic_layers,
                      int num_layers,
                      int num_experts,
                      uint64_t cache_mib = 0,
                      int mtp_layer = -1)
        : slots_per_layer_(std::max(1, slots_per_layer)),
          dynamic_layers_(dynamic_layers), num_layers_(num_layers),
          num_experts_(num_experts), mtp_layer_(mtp_layer),
          cache_mib_(cache_mib),
          slot_bytes_approx_((cache_mib * 1024ULL * 1024ULL) /
                             (uint64_t(std::max(1, dynamic_layers)) *
                              uint64_t(std::max(1, slots_per_layer)))) {
        for (int l = 0; l < dynamic_layers_; ++l)
            layers_.emplace_back(slots_per_layer_);
        host_experts_ = size_t(dynamic_layers_) * num_experts_;
    }

    int slots_per_layer() const { return slots_per_layer_; }
    int dynamic_layers() const { return dynamic_layers_; }
    int num_layers() const { return num_layers_; }
    int num_experts() const { return num_experts_; }
    uint64_t slot_bytes_approx() const { return slot_bytes_approx_; }

    void set_nexus_full_mapped(const std::string & path, uint64_t bytes) {
        host_mapped_ = true;
        host_mapping_file_ = path;
        host_mapping_bytes_ = bytes;
    }
    void clear_nexus_full_mapped() {
        host_mapped_ = false;
        host_mapping_file_.clear();
        host_mapping_bytes_ = 0;
    }
    bool nexus_mapped() const { return host_mapped_; }

    // ---- Batch API (parity with qwen4-core begin_step) ----
    ExpertStepReport begin_step(const ExpertLayerMap & current, const ExpertLayerMap & next) {
        validate(current);
        validate(next);
        begin_token(next);
        for (int layer = 0; layer < num_layers_; ++layer) {
            const std::vector<uint16_t> * cur = nullptr;
            auto it = current.find(layer);
            if (it != current.end()) cur = &it->second;
            plan_layer(layer, detail::normalized(cur));
        }
        report_.total_layers_reported = report_.layers.size();
        last_report_ = report_;
        return report_;
    }

    // ---- Streaming API for the engine (routers reveal current per layer) ----
    void begin_token(const ExpertLayerMap & next_predicted) {
        if (pending_)
            throw std::runtime_error("STEP_ALREADY_PENDING: end_step must be called before begin_step");
        validate(next_predicted);
        ++step_counter_;
        const uint64_t step_id = step_counter_;
        next_map_ = next_predicted;
        report_ = ExpertStepReport{};
        report_.step_id = step_id;
        report_.active_slot_map_generation = active_generation_;
        report_.next_slot_map_generation = next_generation_;
        report_.host_tier_mapping = host_mapped_ ? "nexus_full_mapped" : "host_ram_pinned";
        report_.working_set_guard_passed = true;
        pending_ = true;
        pending_step_id_ = step_id;
        (void)step_id;
    }

    struct LayerPlanResult {
        LayerExpertStep layer;
        std::vector<ExpertCopyOp> new_ops;
    };

    // Streaming entry.  `predicted_override`, when non-null, is the per-layer
    // one-token-ahead prediction (t+1) supplied by the CPU async sidecar or by
    // the engine's online recency fallback.  When null, the map captured by
    // begin_token() is used (batch API parity).
    LayerPlanResult plan_layer(int layer, const std::vector<uint16_t> & current_in,
                               const std::vector<uint16_t> * predicted_override = nullptr) {
        if (!pending_)
            throw std::runtime_error("NO_PENDING_STEP: begin_token must be called first");
        if (layer < 0 || layer >= num_layers_)
            throw std::runtime_error("INVALID_LAYER: " + std::to_string(layer));
        std::vector<uint16_t> current = detail::normalized(&current_in);
        std::vector<uint16_t> predicted;
        if (predicted_override) {
            predicted = detail::normalized(predicted_override);
        } else {
            ExpertLayerMap::const_iterator nit = next_map_.find(layer);
            predicted =
                detail::normalized(nit == next_map_.end() ? nullptr : &nit->second);
        }

        LayerExpertStep ls;
        ls.layer = layer;
        ls.current = current;
        ls.next_predicted = predicted;
        const std::set<uint16_t> cur_set(current.begin(), current.end());
        const std::set<uint16_t> pred_set(predicted.begin(), predicted.end());
        for (uint16_t e : current)
            if (pred_set.count(e)) ls.overlap_current_next.push_back(e);

        LayerPlanResult out;

        if (mtp_layer_ >= 0 && layer == mtp_layer_) {
            // MTP draft layer is static GPU resident; no dynamic slots / copies.
            ls.static_gpu_resident = true;
            ls.pinned = current;
            std::set<uint16_t> union_set;
            union_set.insert(current.begin(), current.end());
            union_set.insert(predicted.begin(), predicted.end());
            for (uint16_t e : union_set)
                ls.next_slot_map.push_back({e, 0, SlotState::Ready, 0});
            ls.resident_count_before = num_experts_;
            ls.resident_count_after = num_experts_;
            report_.layers.push_back(ls);
            out.layer = ls;
            return out;
        }

        if (layer >= dynamic_layers_) {
            // Defensive: layers beyond the dynamic pool are treated static.
            ls.static_gpu_resident = true;
            report_.layers.push_back(ls);
            out.layer = ls;
            return out;
        }

        detail::LayerExpertCache & cache = layers_[layer];
        const size_t resident_before = cache.resident.size();
        std::vector<ExpertCopyOp> ops;
        std::vector<ExpertSlotRef> pinned_slots;
        std::vector<uint64_t> inflight_waits;
        size_t demand_hits = 0, demand_loads = 0;
        size_t prefetch_hits = 0, prefetch_loads = 0;
        size_t evicted_next = 0;
        std::vector<DroppedPrefetch> dropped;
        std::vector<EvictionRecord> evictions;

        if (current.size() > cache.slots.size())
            throw std::runtime_error("EXPERT_SLOT_EXHAUSTED: layer " + std::to_string(layer) +
                                     " current set has " + std::to_string(current.size()) +
                                     " experts but only " + std::to_string(cache.slots.size()) + " slots");

        // 1) Demand path: pin current; never evict current.
        for (uint16_t e : current) {
            auto rit = cache.resident.find(e);
            if (rit != cache.resident.end()) {
                const int si = rit->second;
                detail::ExpertSlot & slot = cache.slots[si];
                if (slot.state == SlotState::Loading) {
                    uint64_t event_id = 0;
                    for (const auto & kv : inflight_) {
                        const InflightUpload & up = kv.second;
                        if (up.layer == layer && up.expert_id == e && up.slot == si &&
                            up.destination_generation == slot.generation) {
                            event_id = kv.first;
                            break;
                        }
                    }
                    if (event_id == 0)
                        throw std::runtime_error("EXPERT_LOADING_WITHOUT_EVENT: layer " +
                                                 std::to_string(layer) + " expert " +
                                                 std::to_string(e) + " slot " + std::to_string(si));
                    inflight_.erase(event_id);
                    completed_events_.insert(event_id);
                    inflight_waits.push_back(event_id);
                    slot.state = SlotState::InUse;
                    slot.pin_count = 1;
                    slot.last_used_step = step_counter_;
                    ++demand_hits;
                    pinned_slots.push_back({e, si, slot.state, slot.generation});
                    continue;
                }
                slot.state = SlotState::InUse;
                slot.pin_count = 1;
                slot.last_used_step = step_counter_;
                ++demand_hits;
                pinned_slots.push_back({e, si, slot.state, slot.generation});
                continue;
            }

            int si = find_free_slot(cache);
            if (si < 0) si = find_eviction_slot(cache, cur_set, pred_set, true);
            if (si < 0)
                throw std::runtime_error("EXPERT_SLOT_EXHAUSTED: layer " + std::to_string(layer) +
                                         " has no evictable slot for demand expert " + std::to_string(e));

            if (cache.slots[si].expert_id >= 0) {
                uint16_t ev = static_cast<uint16_t>(cache.slots[si].expert_id);
                const bool was_next = pred_set.count(ev) != 0;
                if (was_next) ++evicted_next;
                cache.resident.erase(ev);
                evictions.push_back({layer, si, ev, e, CopyReason::Demand, was_next});
            }

            ++demand_loads;
            ++event_counter_;
            detail::ExpertSlot & slot = cache.slots[si];
            slot.generation += 1;
            slot.expert_id = e;
            slot.state = SlotState::InUse;
            slot.pin_count = 1;
            slot.last_used_step = step_counter_;
            const uint64_t gen = slot.generation;
            cache.resident[e] = si;
            ExpertCopyOp op;
            op.layer = layer; op.expert_id = e; op.slot = si;
            op.destination_generation = gen; op.reason = CopyReason::Demand;
            op.bytes = slot_bytes_approx_; op.source_memory_mode = report_.host_tier_mapping;
            op.wait_before_compute = true; op.overlap_with_compute = false;
            op.event_id = event_counter_;
            ops.push_back(op);
            pinned_slots.push_back({e, si, SlotState::InUse, gen});
        }

        // 2) Prefetch path: free slots or Ready slots outside current∪next.
        std::map<uint16_t, ExpertSlotRef> next_map;
        for (uint16_t e : current) {
            auto rit = cache.resident.find(e);
            if (rit != cache.resident.end()) {
                const detail::ExpertSlot & slot = cache.slots[rit->second];
                next_map[e] = {e, rit->second, slot.state, slot.generation};
            }
        }
        for (uint16_t e : predicted) {
            if (cur_set.count(e)) { ++prefetch_hits; continue; }
            auto rit = cache.resident.find(e);
            if (rit != cache.resident.end()) {
                detail::ExpertSlot & slot = cache.slots[rit->second];
                slot.last_used_step = step_counter_;
                ++prefetch_hits;
                next_map[e] = {e, rit->second, slot.state, slot.generation};
                continue;
            }

            int si = find_free_slot(cache);
            if (si < 0) si = find_eviction_slot(cache, cur_set, pred_set, false);
            if (si < 0) {
                dropped.push_back({e, "NO_SLOT_OUTSIDE_PROTECTED_WORKING_SET"});
                continue;
            }

            if (cache.slots[si].expert_id >= 0) {
                uint16_t ev = static_cast<uint16_t>(cache.slots[si].expert_id);
                const bool was_next = pred_set.count(ev) != 0;
                if (was_next) {
                    report_.working_set_guard_passed = false;
                    ++evicted_next;
                }
                cache.resident.erase(ev);
                evictions.push_back({layer, si, ev, e, CopyReason::Prefetch, was_next});
            }

            ++prefetch_loads;
            ++event_counter_;
            detail::ExpertSlot & slot = cache.slots[si];
            slot.generation += 1;
            slot.expert_id = e;
            slot.state = SlotState::Loading;
            slot.pin_count = 0;
            slot.last_used_step = step_counter_;
            const uint64_t gen = slot.generation;
            cache.resident[e] = si;

            InflightUpload up;
            up.event_id = event_counter_; up.layer = layer; up.expert_id = e; up.slot = si;
            up.destination_generation = gen; up.bytes = slot_bytes_approx_;
            up.step_id = step_counter_; up.reason = CopyReason::Prefetch;
            inflight_[event_counter_] = up;

            ExpertCopyOp op;
            op.layer = layer; op.expert_id = e; op.slot = si;
            op.destination_generation = gen; op.reason = CopyReason::Prefetch;
            op.bytes = slot_bytes_approx_; op.source_memory_mode = report_.host_tier_mapping;
            op.wait_before_compute = false; op.overlap_with_compute = true;
            op.event_id = event_counter_;
            ops.push_back(op);
            next_map[e] = {e, si, SlotState::Loading, gen};
        }

        const size_t resident_after = cache.resident.size();
        std::vector<uint16_t> pinned;
        pinned.reserve(pinned_slots.size());
        for (const auto & ps : pinned_slots) pinned.push_back(ps.expert_id);
        std::vector<ExpertSlotRef> next_slot_map;
        next_slot_map.reserve(next_map.size());
        for (auto & kv : next_map) next_slot_map.push_back(kv.second);

        if (std::any_of(evictions.begin(), evictions.end(),
                        [&](const EvictionRecord & r) { return cur_set.count(r.evicted_expert) != 0; }))
            report_.working_set_guard_passed = false;

        ls.resident_count_before = resident_before;
        ls.resident_count_after = resident_after;
        ls.demand_hits = demand_hits;
        ls.demand_loads = demand_loads;
        ls.prefetch_hits = prefetch_hits;
        ls.prefetch_loads = prefetch_loads;
        ls.prefetch_dropped = dropped;
        ls.evictions = evictions;
        ls.evicted_next_predicted = evicted_next;
        ls.inflight_demand_waits = inflight_waits;
        ls.pinned = pinned;
        ls.pinned_slots = pinned_slots;
        ls.next_slot_map = next_slot_map;

        // Accumulate into the step report.
        report_.current_experts_total += current.size();
        report_.overlap_current_next_total += ls.overlap_current_next.size();
        report_.demand_hits_total += demand_hits;
        report_.demand_loads_total += demand_loads;
        report_.prefetch_hits_total += prefetch_hits;
        report_.prefetch_loads_total += prefetch_loads;
        report_.prefetch_dropped_total += dropped.size();
        report_.evictions_total += evictions.size();
        report_.evicted_next_predicted_total += evicted_next;
        report_.demand_inflight_waits_total += inflight_waits.size();
        for (const auto & op : ops) report_.copy_ops.push_back(op);
        report_.layers.push_back(ls);

        out.layer = ls;
        out.new_ops = std::move(ops);
        return out;
    }

    ExpertEndReport end_step() {
        if (!pending_)
            throw std::runtime_error("NO_PENDING_STEP: begin_step must be called first");
        const uint64_t step_id = pending_step_id_;
        for (auto & cache : layers_)
            for (auto & slot : cache.slots)
                if (slot.state == SlotState::InUse) {
                    slot.state = SlotState::Ready;
                    slot.pin_count = 0;
                }
        active_generation_ = next_generation_;
        ++next_generation_;

        ExpertEndReport end;
        end.step_id = step_id;
        end.active_slot_map_generation = active_generation_;
        end.next_slot_map_generation = next_generation_;
        auto c = slot_counts();
        end.free_slots = c[0]; end.loading_slots = c[1]; end.ready_slots = c[2]; end.in_use_slots = c[3];
        end.resident_experts = total_resident();
        auto infl = inflight_summary();
        end.inflight_prefetch_uploads = infl.first;
        end.inflight_prefetch_bytes = infl.second;
        end.completed_uploads_total = completed_uploads_total_;

        last_report_ = report_;
        last_report_.total_layers_reported = report_.layers.size();
        pending_ = false;
        return end;
    }

    UploadCompleteReport complete_upload(uint64_t event_id) {
        auto it = inflight_.find(event_id);
        if (it != inflight_.end()) {
            InflightUpload up = it->second;
            inflight_.erase(it);
            completed_events_.insert(event_id);
            bool promoted = false;
            if (up.layer >= 0 && up.layer < (int)layers_.size()) {
                auto & cache = layers_[up.layer];
                auto rit = cache.resident.find(up.expert_id);
                if (rit != cache.resident.end()) {
                    detail::ExpertSlot & slot = cache.slots[rit->second];
                    if (slot.generation == up.destination_generation &&
                        slot.state == SlotState::Loading) {
                        slot.state = SlotState::Ready;
                        promoted = true;
                        ++completed_uploads_total_;
                    }
                }
            }
            return {event_id, up.layer, up.expert_id, up.slot,
                    up.destination_generation, promoted, false, inflight_.size()};
        }
        if (completed_events_.count(event_id))
            return {event_id, -1, -1, -1, 0, false, true, inflight_.size()};
        throw std::runtime_error("UNKNOWN_UPLOAD_EVENT: " + std::to_string(event_id));
    }

    std::vector<UploadCompleteReport> complete_all_uploads() {
        std::vector<uint64_t> ids;
        ids.reserve(inflight_.size());
        for (auto & kv : inflight_) ids.push_back(kv.first);
        std::vector<UploadCompleteReport> out;
        out.reserve(ids.size());
        for (uint64_t id : ids) out.push_back(complete_upload(id));
        return out;
    }

    const ExpertStepReport & last_report() const { return last_report_; }
    const ExpertStepReport & current_report() const { return report_; }

    ParamManagerState state() const {
        ParamManagerState s;
        s.dynamic_layers = dynamic_layers_;
        s.slots_per_layer = slots_per_layer_;
        auto c = slot_counts();
        s.total_slots = c[0] + c[1] + c[2] + c[3];
        s.free_slots = c[0]; s.loading_slots = c[1]; s.ready_slots = c[2]; s.in_use_slots = c[3];
        s.resident_experts = total_resident();
        s.host_experts = host_experts_;
        s.host_pinned_experts = host_mapped_ ? 0 : host_experts_;
        s.host_mapped_experts = host_mapped_ ? host_experts_ : 0;
        s.host_tier_mapping = host_mapped_ ? "nexus_full_mapped" : "host_ram_pinned";
        s.host_mapped_file = host_mapping_file_;
        s.host_mapped_bytes = host_mapping_bytes_;
        auto infl = inflight_summary();
        s.inflight_prefetch_uploads = infl.first;
        s.inflight_prefetch_bytes = infl.second;
        for (auto & kv : inflight_) s.inflight_upload_events.push_back(kv.first);
        s.completed_uploads_total = completed_uploads_total_;
        s.gpu_expert_cache_mib = cache_mib_;
        s.slot_bytes_approx = slot_bytes_approx_;
        s.active_slot_map_generation = active_generation_;
        s.next_slot_map_generation = next_generation_;
        s.has_pending_step = pending_;
        s.pending_step = pending_step_id_;
        const ExpertStepReport & lr = pending_ ? report_ : last_report_;
        if (lr.step_id != 0) {
            s.has_last_step = true;
            s.last_step_id = lr.step_id;
            s.last_step_overlap_total = lr.overlap_current_next_total;
            s.last_step_demand_loads = lr.demand_loads_total;
            s.last_step_prefetch_loads = lr.prefetch_loads_total;
            s.last_step_evictions = lr.evictions_total;
            s.last_step_prefetch_dropped = lr.prefetch_dropped_total;
            s.last_step_working_set_guard_passed = lr.working_set_guard_passed;
        }
        return s;
    }

private:
    int slots_per_layer_, dynamic_layers_, num_layers_, num_experts_;
    int mtp_layer_ = -1;
    uint64_t cache_mib_, slot_bytes_approx_;
    size_t host_experts_ = 0;
    bool host_mapped_ = false;
    std::string host_mapping_file_;
    uint64_t host_mapping_bytes_ = 0;

    std::vector<detail::LayerExpertCache> layers_;
    uint64_t active_generation_ = 1;
    uint64_t next_generation_ = 2;
    uint64_t event_counter_ = 100;
    uint64_t step_counter_ = 0;
    bool pending_ = false;
    uint64_t pending_step_id_ = 0;
    ExpertLayerMap next_map_;
    ExpertStepReport report_;
    ExpertStepReport last_report_;
    std::unordered_map<uint64_t, InflightUpload> inflight_;
    std::set<uint64_t> completed_events_;
    uint64_t completed_uploads_total_ = 0;

    void validate(const ExpertLayerMap & m) const {
        for (auto & kv : m) {
            const int layer = kv.first;
            if (layer < 0 || layer >= num_layers_)
                throw std::runtime_error("INVALID_LAYER: " + std::to_string(layer) +
                                         " out of range 0.." + std::to_string(num_layers_ - 1));
            for (uint16_t e : kv.second)
                if (e >= num_experts_)
                    throw std::runtime_error("INVALID_EXPERT: layer " + std::to_string(layer) +
                                             " expert " + std::to_string(e) + " out of range 0.." +
                                             std::to_string(num_experts_ - 1));
        }
    }

    static int find_free_slot(const detail::LayerExpertCache & cache) {
        for (int i = 0; i < (int)cache.slots.size(); ++i)
            if (cache.slots[i].state == SlotState::Free && cache.slots[i].expert_id < 0) return i;
        return -1;
    }

    // Protected-working-set first, then LRU (last_used_step) tie-break.
    // allow_next_predicted=false for prefetch: never evict a predicted expert.
    static int find_eviction_slot(const detail::LayerExpertCache & cache,
                                  const std::set<uint16_t> & current_set,
                                  const std::set<uint16_t> & predicted_set,
                                  bool allow_next_predicted) {
        int best = -1;
        std::tuple<int, uint64_t, int> best_key;
        for (int i = 0; i < (int)cache.slots.size(); ++i) {
            const detail::ExpertSlot & s = cache.slots[i];
            if (s.state != SlotState::Ready || s.pin_count != 0 || s.expert_id < 0) continue;
            const uint16_t e = static_cast<uint16_t>(s.expert_id);
            if (current_set.count(e)) continue;
            int priority = 0;
            if (predicted_set.count(e)) {
                if (!allow_next_predicted) continue;
                priority = 1;
            }
            std::tuple<int, uint64_t, int> key{priority, s.last_used_step, i};
            if (best < 0 || key < best_key) { best = i; best_key = key; }
        }
        return best;
    }

    std::array<size_t, 4> slot_counts() const {
        std::array<size_t, 4> c{0, 0, 0, 0};
        for (auto & cache : layers_)
            for (auto & s : cache.slots)
                c[(int)s.state]++;
        return c;
    }
    size_t total_resident() const {
        size_t n = 0;
        for (auto & cache : layers_) n += cache.resident.size();
        return n;
    }
    std::pair<size_t, uint64_t> inflight_summary() const {
        uint64_t bytes = 0;
        for (auto & kv : inflight_) bytes += kv.second.bytes;
        return {inflight_.size(), bytes};
    }
};

} // namespace si
