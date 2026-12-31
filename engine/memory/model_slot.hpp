// Shallow Infra — ModelSlot abstraction and lifecycle owner.
//
// ModelSlot is the engine-owned control-plane representation of one mounted
// model: parameter set -> model-plugin MountPlan -> NexusDB reservation ledger
// -> prefilled non-expert parameter regions + expert reserved segments ->
// model binding -> backend-generated continuous-inference script.
//
// Ownership boundary:
//   * model plugin: parameter schema/sizes, ModelMountPlan, slot binding;
//   * backend plugin: continuous-inference script generation + operator code;
//   * ModelMemoryService / NexusDB: physical/logical VRAM reservation;
//   * ModelSlotManager: slot table, mount/unmount state machine, rollback,
//     generation guards, session/run refcounts and parameter-import staging.
//
// This file is model/backend/hardware agnostic: no Qwen4 or HIP constants.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace si {

using ModelSlotId = uint32_t;
using ModelSlotGeneration = uint64_t;
using ParameterSetId = uint64_t;
constexpr ModelSlotId kInvalidModelSlotId = 0xFFFFFFFFu;
constexpr ParameterSetId kEmptyParameterSetId = 0u;

enum class ModelSlotState : uint8_t {
    Empty = 0,
    Planning,
    Reserving,
    Prefilling,
    Binding,
    Ready,
    Unmounting,
    Failed,
};
const char * modelSlotStateName(ModelSlotState state);

struct ModelParamObjectDesc {
    std::string name;
    uint64_t bytes = 0;
    uint32_t alignment = 256;
    uint32_t quant = 0;       // opaque model/quant code; engine only aligns bytes
    uint32_t layer = 0;
    uint32_t object_class = 0; // e.g. resident non-expert parameter
};

struct ModelExpertLayerDesc {
    uint32_t layer = 0;
    uint32_t num_experts = 0;
    uint64_t segment_bytes = 0;        // one expert segment (gate/up/down + pad)
    uint32_t reserved_slots = 0;       // slots reserved in HBM at mount time
    uint32_t min_reserved_slots = 0;
};

struct ModelStateLayoutDesc {
    uint32_t kind = 0;        // KV / INDEXER / GDN / PLE / MTP namespace tag
    uint32_t alignment = 256;
    uint64_t page_bytes = 0;
    uint64_t reserved_hint_bytes = 0; // budget hint only; not force-allocated
};

// Declarative tensor view described by the model plugin.  `region` selects a
// slot-owned allocation resolved by engine/backend automation:
//   * "workspace"             -> ModelSlotView::workspace + offset
//   * "non_expert:<name>"     -> matching NonExpertParamRegion + offset
//   * "expert:<layer>"        -> matching ExpertLayerRuntime slot arena + offset
// The model plugin owns layout semantics; engine only validates bounds and
// exposes device pointers.  State pages are intentionally not addressable
// here until the state-paging API exposes a device base pointer.
struct ModelTensorDesc {
    std::string name;
    std::string region;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t quant = 0;
    uint32_t layer = 0;
    uint32_t flags = 0;
};

// One linear command in the model's per-token execution graph.  `inputs` and
// `outputs` reference ModelTensorDesc names.  Operations execute in vector
// order; the model plugin emits a dependency-ordered list.  `op` is an opaque
// backend op key; engine never interprets model-specific semantics.
struct ModelOpDesc {
    std::string name;
    std::string op;
    uint32_t layer = 0;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::map<std::string, std::string> attrs;
};

struct ModelMountPlan {
    std::string model_id;
    std::string model_family;
    std::string spec_hash;
    std::string plan_hash;
    std::vector<ModelParamObjectDesc> non_expert;
    std::vector<ModelExpertLayerDesc> expert_layers;
    std::vector<ModelStateLayoutDesc> state_layouts;
    std::vector<ModelTensorDesc> tensors;
    std::vector<ModelOpDesc> operations;
    uint64_t total_required_bytes = 0; // normalized by ModelSlotManager
};

struct ResolvedParameterSet {
    ParameterSetId id = kEmptyParameterSetId;
    uint64_t version = 0;
    std::string source;
    std::string format;
    std::string namespace_id;
    std::vector<uint8_t> raw_payload;
    // Optional typed fields produced by a model plugin's own parameter parser.
    std::map<std::string, std::string> fields;
};

struct ParameterImportRequest {
    ModelSlotId target_slot = kInvalidModelSlotId;
    std::string source;       // "cli" / "rpc" / "module" / "file"
    std::string format;       // "json" / "cbor" / "tensor-descriptor" / "binary"
    std::string namespace_id; // "model" / "adapter" / "mtp" / ...
    std::vector<uint8_t> payload;
    std::map<std::string, std::string> fields; // optional decoded key/values
};

struct NonExpertParamRegion {
    std::string name;
    uint64_t object_id = 0;
    void * device_ptr = nullptr;
    uint64_t bytes = 0;
    uint32_t alignment = 256;
    uint32_t quant = 0;
    uint32_t layer = 0;
    bool resident = false;
};

struct ExpertLayerRuntime {
    uint32_t layer = 0;
    uint32_t num_experts = 0;
    uint32_t reserved_slots = 0;
    uint64_t segment_bytes = 0;
    uint64_t object_id_base = 0;
    void * slot_arena = nullptr;
    const uint32_t * generation_table = nullptr;
};

struct StateNamespaceReservation {
    uint64_t object_id_base = 0;
    uint64_t reserved_bytes_hint = 0;
    std::vector<ModelStateLayoutDesc> layouts;
};

struct SlotReservationLedger {
    bool valid = false;
    uint64_t reservation_id = 0;
    uint64_t object_id_base = 0;
    uint64_t hbm_bytes_reserved = 0;
    std::vector<uint64_t> object_ids;
    std::vector<uint64_t> lease_ids; // VramManager leases held by the authority
    std::vector<NonExpertParamRegion> non_expert_regions;
    std::vector<ExpertLayerRuntime> expert_layers;
    StateNamespaceReservation state;
};

struct ModelSlotView {
    ModelSlotId slot_id = kInvalidModelSlotId;
    ModelSlotGeneration generation = 0;
    const char * model_id = nullptr;
    const NonExpertParamRegion * non_expert_regions = nullptr;
    size_t non_expert_count = 0;
    const ExpertLayerRuntime * expert_layers = nullptr;
    size_t expert_layer_count = 0;
    const StateNamespaceReservation * state = nullptr;
    // Optional engine-owned scratch allocation for activation/scratch tensors.
    // It is not part of the parameter/expert reservation ledger.
    void * workspace = nullptr;
    uint64_t workspace_bytes = 0;
};

struct ModelSlotStats {
    uint64_t mounts = 0;
    uint64_t unmounts = 0;
    uint64_t failed_mounts = 0;
    uint64_t rollback_failures = 0;
    uint64_t released_bytes = 0;
    uint64_t script_generations = 0;
};

// ---- Plugin / authority interfaces (implemented by adapters/tests) --------

class IModelSlotPlugin {
public:
    virtual ~IModelSlotPlugin() = default;
    // Resolve structure/size/geometry from model metadata + imported params.
    virtual bool resolveMountPlan(const std::string & model_dir,
                                  const ResolvedParameterSet & params,
                                  ModelMountPlan * out_plan,
                                  std::string * err) = 0;
    // Bind to already-reserved/prefilled memory.  MUST NOT allocate VRAM.
    virtual bool bindMountedSlot(const ModelSlotView & view,
                                 const ResolvedParameterSet & params,
                                 void ** out_ctx, std::string * err) = 0;
    virtual void unbindMountedSlot(void * ctx) = 0;
};

class IBackendSlotPlugin {
public:
    virtual ~IBackendSlotPlugin() = default;
    // Generate the continuous-inference script using backend-owned ops/kernels.
    virtual bool generateScript(const ModelSlotView & view,
                                const ModelMountPlan & plan,
                                const uint8_t * options, size_t options_len,
                                void ** out_script, std::string * err) = 0;
    virtual void destroyScript(void * script) = 0;
};

class IModelSlotMemoryAuthority {
public:
    virtual ~IModelSlotMemoryAuthority() = default;
    virtual bool reserve(ModelSlotId slot_id, const ModelMountPlan & plan,
                         SlotReservationLedger * out, std::string * err) = 0;
    virtual bool prefillNonExpert(SlotReservationLedger & ledger,
                                  const ModelMountPlan & plan,
                                  std::string * err) = 0;
    virtual bool commit(SlotReservationLedger & ledger, std::string * err) = 0;
    virtual void release(SlotReservationLedger & ledger) = 0;
};

class IModelSlotParameterService {
public:
    virtual ~IModelSlotParameterService() = default;
    virtual bool stage(const ParameterImportRequest & req,
                       ParameterSetId * out_id, std::string * err) = 0;
    virtual bool get(ParameterSetId id, ResolvedParameterSet * out,
                     std::string * err) const = 0;
    virtual bool commit(ParameterSetId id, std::string * err) = 0;
    virtual void discard(ParameterSetId id) = 0;
};

// Simple engine-side staging/commit parameter service.  It does not parse
// model-specific payloads; model plugin resolves them into ModelMountPlan.
class InMemoryModelSlotParameterService final : public IModelSlotParameterService {
public:
    bool stage(const ParameterImportRequest & req, ParameterSetId * out_id,
               std::string * err) override;
    bool get(ParameterSetId id, ResolvedParameterSet * out, std::string * err) const override;
    bool commit(ParameterSetId id, std::string * err) override;
    void discard(ParameterSetId id) override;

private:
    struct Entry {
        ResolvedParameterSet set;
        bool committed = false;
    };
    std::map<ParameterSetId, Entry> sets_;
    ParameterSetId next_id_ = 1;
    uint64_t next_version_ = 1;
};

// ---- Slot record and manager ---------------------------------------------

struct ModelSlot {
    ModelSlotId slot_id = kInvalidModelSlotId;
    ModelSlotGeneration generation = 0;
    ModelSlotState state = ModelSlotState::Empty;

    std::string model_id;
    std::string model_family;
    std::string spec_hash;
    ParameterSetId parameter_set_id = kEmptyParameterSetId;
    uint64_t plan_hash = 0;

    ModelMountPlan plan;
    SlotReservationLedger ledger;

    void * model_context = nullptr;
    void * backend_script = nullptr;
    uint64_t backend_script_generation = 0;
    std::vector<uint8_t> backend_options;

    uint32_t active_sessions = 0;
    uint32_t active_runs = 0;
    uint64_t mounted_at_ms = 0;
    int last_error_code = 0;
    std::string last_error;
};

struct ModelSlotManagerConfig {
    uint32_t max_slots = 1; // single-model stage default
    bool auto_evict = false;
};

struct ModelMountRequest {
    std::string model_dir;
    ParameterSetId parameter_set_id = kEmptyParameterSetId;
    std::vector<uint8_t> backend_options;
};

struct ModelMountResult {
    ModelSlotId slot_id = kInvalidModelSlotId;
    ModelSlotGeneration generation = 0;
    ModelSlotView view{};
};

class ModelSlotManager {
public:
    ModelSlotManager(const ModelSlotManagerConfig & config,
                     IModelSlotMemoryAuthority * authority,
                     IModelSlotPlugin * model_plugin,
                     IBackendSlotPlugin * backend_plugin,
                     IModelSlotParameterService * params = nullptr);
    ~ModelSlotManager();

    ModelSlotManager(const ModelSlotManager &) = delete;
    ModelSlotManager & operator=(const ModelSlotManager &) = delete;

    bool mount(const ModelMountRequest & req, ModelMountResult * out,
               std::string * err);
    bool unmount(ModelSlotId slot_id, ModelSlotGeneration generation,
                 std::string * err);

    bool retainSession(ModelSlotId slot_id, ModelSlotGeneration generation,
                       std::string * err);
    bool releaseSession(ModelSlotId slot_id, ModelSlotGeneration generation,
                        std::string * err);
    bool retainRun(ModelSlotId slot_id, ModelSlotGeneration generation,
                   std::string * err);
    bool releaseRun(ModelSlotId slot_id, ModelSlotGeneration generation,
                    std::string * err);

    bool getView(ModelSlotId slot_id, ModelSlotGeneration generation,
                 ModelSlotView * out, std::string * err) const;
    const ModelSlot * slot(ModelSlotId slot_id) const;
    uint32_t slotCount() const { return static_cast<uint32_t>(slots_.size()); }
    ModelSlotStats stats() const { return stats_; }
    std::string statsJson() const;

private:
    ModelSlot * findSlot(ModelSlotId slot_id);
    const ModelSlot * findSlot(ModelSlotId slot_id) const;
    ModelSlot * reserveFreeSlot();
    ModelSlotView makeView(const ModelSlot & slot) const;
    bool rollback(ModelSlot & slot, std::string * err);
    static bool normalizePlan(ModelMountPlan * plan, std::string * err);

    ModelSlotManagerConfig config_;
    IModelSlotMemoryAuthority * authority_ = nullptr;
    IModelSlotPlugin * model_plugin_ = nullptr;
    IBackendSlotPlugin * backend_plugin_ = nullptr;
    IModelSlotParameterService * params_ = nullptr;
    std::vector<std::unique_ptr<ModelSlot>> slots_;
    ModelSlotStats stats_{};
};

} // namespace si
