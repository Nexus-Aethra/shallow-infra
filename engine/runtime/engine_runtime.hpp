// Shallow Infra W5 — process-wide EngineRuntime composition root.
//
// One EngineRuntime owns:
//   * the single si::memory::VramManager used by standalone engine and the
//     qwen4-core Clevis plugin;
//   * the gfx906 IMemoryBackend factory result (physical HIP allocation stays
//     inside plugins/shallow-infra-backend-mi50);
//   * the DeviceBackend v2 GpuHandle and shared ICopyBackend;
//   * W4 PageManagers / SessionManager / ExpertCache / PredictorBridge.
//
// The runtime is ModelSpec-driven.  It contains no Qwen4 layer/hidden/expert
// constants; capacity policy knobs are either derived from the resolved spec or
// supplied through runtime options / SI_W5_* environment variables.
#pragma once

#include "expert/expert_cache.hpp"
#include "gpu/gpu.hpp"
#include "session/kv_page_store.hpp"
#include "shallow_infra/memory/vram_manager.hpp"
#include "model/model_spec.hpp"
#include "session/page_manager.hpp"
#include "predictor/predictor_bridge.hpp"
#include "session/session_state.hpp"
#include "session/vram_plan_builder.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace si {

struct GgufModel;

struct EngineRuntimeOptions {
    std::string spec_path;
    size_t static_weights_bytes = 0;

    int max_sessions = 1;
    int max_positions = 0;       // 0 -> runtime default capacity policy
    int kv_pages_per_layer = 0;  // 0 -> derive from positions/page_tokens
    int expert_slots_per_layer = 0; // 0 -> derive from top_k
    int expert_w_type = 0;          // 0 -> ModelSpec quant type
    int expert_down_w_type = 0;     // 0 -> same as expert_w_type
    std::vector<int> expert_gate_types_by_layer;
    std::vector<int> expert_down_types_by_layer;
    int mtp_expert_gate_type = 0;   // 0 -> trunk expert_w_type
    int mtp_expert_down_type = 0;   // 0 -> trunk expert_down_w_type
    int mtp_expert_slots = 0;       // 0 -> spec.moe.n_experts (full resident)
    size_t compat_scratch_bytes = 0; // 0 -> derive from remaining VRAM

    size_t reserve_bytes = 512ULL * 1024ULL * 1024ULL;
    size_t workspace_bytes = 128ULL * 1024ULL * 1024ULL;
    size_t staging_bytes = 32ULL * 1024ULL * 1024ULL;

    bool init_w4_infra = true;
    bool start_predictor = true;
    bool verbose = false;
};

class EngineRuntime {
public:
    EngineRuntime();
    ~EngineRuntime();

    EngineRuntime(const EngineRuntime &) = delete;
    EngineRuntime & operator=(const EngineRuntime &) = delete;

    // Resolve configs/*.json for a model directory.  Explicit path and
    // SI_W5_SPEC take precedence; otherwise the runtime searches the build
    // tree and matches a GGUF general.architecture string when available.
    static std::string resolveSpecPath(const std::string & model_dir,
                                       const std::string & explicit_path = "",
                                       const GgufModel * model = nullptr);
    static bool loadSpecFile(const std::string & path, ModelSpec & out, std::string * err);

    // Sum quantized immutable tensors that the legacy reference loader uploads
    // to HBM.  Expert slices are excluded because ExpertCache owns that tier.
    // When spec is supplied, configured MTP draft blocks are excluded as well.
    static size_t scanStaticWeightBytes(const GgufModel & model,
                                       const ModelSpec * spec = nullptr);

    // Derive worst-case and per-layer expert GGUF quant types for ExpertCache
    // pool geometry.  Shared by standalone main and the Clevis plugin entry.
    static void scanExpertQuantTypes(const GgufModel & model, int n_layers,
                                     int * gate_type, int * down_type,
                                     std::vector<int> * gate_by_layer,
                                     std::vector<int> * down_by_layer);
    // MTP draft block expert GGUF types (blk.<first_block> ffn_{gate,up,down}_exps).
    static void scanMtpExpertQuantTypes(const GgufModel & model, int mtp_block,
                                        int * gate_type, int * down_type);

    // C ABI backend metadata without including HIP headers.
    static std::string backendInfoJson();

    bool initializeFromSpec(const std::string & spec_path,
                             const EngineRuntimeOptions & options,
                             std::string * err);
    bool initialize(const ModelSpec & spec,
                     const EngineRuntimeOptions & options,
                     std::string * err);
    void shutdown();

    bool initialized() const { return initialized_; }
    const ModelSpec & spec() const { return spec_; }
    const VramPlanResult & planResult() const { return plan_; }
    mem::VramManager & manager() { return manager_; }
    GpuHandle * gpu() { return gpu_; }
    std::shared_ptr<ICopyBackend> copyBackend() const { return copy_backend_; }

    SessionManager * sessions() { return sessions_.get(); }
    int sessionId() const { return session_id_; }
    ExpertCache * experts() { return experts_.get(); }
    PredictorBridge * predictor() { return predictor_.get(); }
    PageManager * pageManagerForLayer(int trunk_layer);
    const std::vector<std::unique_ptr<PageManager>> & pageManagers() const {
        return page_managers_;
    }

    int createSession();
    bool destroySession(int id);

    // Boundary polling: copy/transition completion and fence-ready leases.
    size_t poll();

    std::string poolLayoutText() const;
    std::string statsJson() const;

private:
    bool initW4Infra(std::string * err);
    void destroyW4Infra();
    size_t eventReady(size_t event) const;

    bool initialized_ = false;
    ModelSpec spec_;
    EngineRuntimeOptions options_;
    VramPlanResult plan_;
    mem::VramManager manager_;

    GpuHandle * gpu_ = nullptr;
    std::shared_ptr<ICopyBackend> copy_backend_;

    std::vector<std::unique_ptr<PageManager>> page_managers_;
    int session_id_ = -1;
    std::unique_ptr<SessionManager> sessions_;
    std::unique_ptr<ExpertCache> experts_;
    std::unique_ptr<PredictorBridge> predictor_;
};

} // namespace si
