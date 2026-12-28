#include "engine_runtime.hpp"

#include "gguf.hpp"
#include "gpu_vram_inject.hpp"
#include "gfx906_memory_abi.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <system_error>
#include <unistd.h>

namespace si {

namespace fs = std::filesystem;
namespace mem = ::si::memory;

namespace {

size_t envSizeMB(const char * name, size_t fallback_mb) {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback_mb * 1024ULL * 1024ULL;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw || *end != '\0' || v == 0) return fallback_mb * 1024ULL * 1024ULL;
    return static_cast<size_t>(v) * 1024ULL * 1024ULL;
}

int envInt(const char * name, int fallback) {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char * end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') return fallback;
    return static_cast<int>(v);
}

std::string lowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string exeDir() {
    std::array<char, 4096> buf{};
    const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (n <= 0) return {};
    buf[static_cast<size_t>(n)] = '\0';
    return fs::path(buf.data()).parent_path().string();
}

std::vector<fs::path> configDirCandidates() {
    std::vector<fs::path> dirs;
    auto add = [&](const std::string & p) {
        if (!p.empty()) dirs.emplace_back(p);
    };
    if (const char * env = std::getenv("SI_W5_CONFIG_DIR")) add(env);
    const std::string exe = exeDir();
    if (!exe.empty()) add((fs::path(exe) / ".." / "configs").string());
    add("configs");
#ifdef SI_W5_REPO_ROOT
    add(std::string(SI_W5_REPO_ROOT) + "/configs");
#endif
    // No machine-specific absolute worktree path: configs are resolved via
    // SI_W5_CONFIG_DIR, <exe>/../configs, <cwd>/configs or SI_W5_REPO_ROOT.

    std::vector<fs::path> out;
    for (const auto & d : dirs) {
        std::error_code ec;
        const fs::path abs = fs::weakly_canonical(d, ec);
        if (!ec && fs::is_directory(abs, ec) &&
            std::find(out.begin(), out.end(), abs) == out.end()) {
            out.push_back(abs);
        }
    }
    return out;
}

bool isExpertTensorName(const std::string & name) {
    return name.find("_exps.weight") != std::string::npos ||
           name.find(".experts.") != std::string::npos;
}

bool isMtpTensorName(const std::string & name, const ModelSpec * spec) {
    if (!spec || !spec->mtp.enabled || spec->mtp.n_blocks <= 0) return false;
    for (int b = 0; b < spec->mtp.n_blocks; ++b) {
        const int layer = spec->mtp.first_block + b;
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        if (name.rfind(prefix, 0) == 0) return true;
    }
    return false;
}

bool isUploadedQuantType(GgufType type) {
    return type == GgufType::Q8_0 || type == GgufType::Q4_K ||
           type == GgufType::Q5_K || type == GgufType::Q6_K;
}

int selectExpertWeightType(const ModelSpec & spec) {
    const int requested = spec.quant.weight_type > 0 ? spec.quant.weight_type : 8;
    const int hidden = spec.hidden;
    const int ff = spec.moe.expert_ff > 0 ? spec.moe.expert_ff : spec.attention.head_dim;
    // The W1 quantized GEMM path requires row widths aligned to the quant block.
    if ((hidden % 256 != 0) || (ff % 256 != 0)) return 8; // Q8_0 has 32-element blocks.
    return requested;
}

std::string jsonEscape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c);
        }
    }
    return out;
}

} // namespace

EngineRuntime::EngineRuntime() = default;

EngineRuntime::~EngineRuntime() {
    shutdown();
}

std::string EngineRuntime::resolveSpecPath(const std::string & model_dir,
                                          const std::string & explicit_path,
                                          const GgufModel * model) {
    if (!explicit_path.empty() && fs::is_regular_file(explicit_path)) return explicit_path;
    if (const char * env = std::getenv("SI_W5_SPEC"); env && *env && fs::is_regular_file(env))
        return env;

    if (!model_dir.empty()) {
        const fs::path local = fs::path(model_dir) / "model_spec.json";
        if (fs::is_regular_file(local)) return local.string();
    }

    std::string arch;
    if (model) {
        const auto & meta = model->meta();
        auto it = meta.find("general.architecture");
        if (it != meta.end() && it->second.kind == MetaVal::STRING)
            arch = lowerCopy(it->second.as_str());
    }
    const std::string model_lower = lowerCopy(model_dir);

    std::vector<fs::path> candidates;
    for (const auto & dir : configDirCandidates()) {
        std::error_code ec;
        for (const auto & entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (entry.is_regular_file(ec) && entry.path().extension() == ".json")
                candidates.push_back(entry.path());
        }
    }
    std::sort(candidates.begin(), candidates.end());

    auto matchSpec = [&](const fs::path & path, bool require_arch) -> bool {
        ModelSpec candidate;
        std::string err;
        if (!load_model_spec_file(path.string(), candidate, &err)) return false;
        if (require_arch) {
            const std::string family = lowerCopy(candidate.family);
            const std::string name = lowerCopy(candidate.name);
            return !arch.empty() &&
                   (family == arch || name.find(arch) != std::string::npos ||
                    arch.find(family) != std::string::npos);
        }
        if (!arch.empty()) {
            const std::string family = lowerCopy(candidate.family);
            const std::string name = lowerCopy(candidate.name);
            return family == arch || name.find(arch) != std::string::npos ||
                   arch.find(family) != std::string::npos;
        }
        if (model_lower.find("qwen4") != std::string::npos)
            return lowerCopy(candidate.name).find("qwen4") != std::string::npos;
        if (model_lower.find("tiny") != std::string::npos)
            return lowerCopy(candidate.name).find("tiny") != std::string::npos;
        return false;
    };

    for (const auto & path : candidates) {
        if (matchSpec(path, !arch.empty())) return path.string();
    }
    if (!arch.empty()) {
        for (const auto & path : candidates)
            if (matchSpec(path, false)) return path.string();
    }
    for (const auto & path : candidates) {
        if (lowerCopy(path.filename().string()).find("qwen4") != std::string::npos)
            return path.string();
    }
    if (!candidates.empty()) return candidates.front().string();
    return {};
}

bool EngineRuntime::loadSpecFile(const std::string & path, ModelSpec & out, std::string * err) {
    return load_model_spec_file(path, out, err);
}

size_t EngineRuntime::scanStaticWeightBytes(const GgufModel & model, const ModelSpec * spec) {
    size_t total = 0;
    for (const Tensor * tp : model.all_tensors()) {
        const Tensor & t = *tp;
        if (isExpertTensorName(t.name) || isMtpTensorName(t.name, spec)) continue;
        if (!isUploadedQuantType(t.type)) continue;
        if (t.nbytes < 64ULL * 1024ULL) continue;
        total += static_cast<size_t>(t.nbytes);
    }
    return total;
}

void EngineRuntime::scanExpertQuantTypes(const GgufModel & model, int n_layers,
                                         int * gate_type, int * down_type,
                                         std::vector<int> * gate_by_layer,
                                         std::vector<int> * down_by_layer) {
    if (!gate_type || !down_type) return;
    if (gate_by_layer)
        gate_by_layer->assign(static_cast<size_t>(std::max(0, n_layers)), 0);
    if (down_by_layer)
        down_by_layer->assign(static_cast<size_t>(std::max(0, n_layers)), 0);

    // Pool geometry must fit the worst layer.  Qwen4 uses Q4_K/Q5_K gate/up in
    // early layers and Q5_K later, while down is Q5_K then Q6_K.  GGUF type
    // enum values are ordered by increasing quant family for these K types.
    for (const Tensor * t : model.all_tensors()) {
        if (!t) continue;
        const int ty = static_cast<int>(t->type);
        int layer = -1;
        if (const auto pos = t->name.find("blk."); pos != std::string::npos) {
            try {
                layer = std::stoi(t->name.substr(pos + 4));
            } catch (...) {
                layer = -1;
            }
        }
        const bool gu =
            t->name.find("ffn_gate_exps.weight") != std::string::npos ||
            t->name.find("ffn_up_exps.weight") != std::string::npos;
        const bool down =
            t->name.find("ffn_down_exps.weight") != std::string::npos;
        if (gu) {
            *gate_type = std::max(*gate_type, ty);
            if (gate_by_layer && layer >= 0 && layer < n_layers)
                (*gate_by_layer)[static_cast<size_t>(layer)] =
                    std::max((*gate_by_layer)[static_cast<size_t>(layer)], ty);
        }
        if (down) {
            *down_type = std::max(*down_type, ty);
            if (down_by_layer && layer >= 0 && layer < n_layers)
                (*down_by_layer)[static_cast<size_t>(layer)] =
                    std::max((*down_by_layer)[static_cast<size_t>(layer)], ty);
        }
    }
}

std::string EngineRuntime::backendInfoJson() {
    void * raw = si_hip_gfx906_memory_backend();
    if (!raw) return "{\"backend\":null,\"available\":false}";
    auto * backend = static_cast<mem::IMemoryBackend *>(raw);
    mem::MemoryInfo info{};
    const bool ok = backend->memory_info(&info);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"backend\":\"%s\",\"available\":true,\"memory_info_ok\":%s,"
                  "\"free_bytes\":%zu,\"total_bytes\":%zu}",
                  backend->name() ? backend->name() : "unknown",
                  ok ? "true" : "false", info.free_bytes, info.total_bytes);
    return std::string(buf);
}

bool EngineRuntime::initializeFromSpec(const std::string & spec_path,
                                       const EngineRuntimeOptions & options,
                                       std::string * err) {
    ModelSpec spec;
    std::string load_err;
    if (!load_model_spec_file(spec_path, spec, &load_err)) {
        if (err) *err = "failed to load ModelSpec " + spec_path + ": " + load_err;
        return false;
    }
    EngineRuntimeOptions opts = options;
    opts.spec_path = spec_path;
    return initialize(spec, opts, err);
}

bool EngineRuntime::initialize(const ModelSpec & spec,
                               const EngineRuntimeOptions & options,
                               std::string * err) {
    if (initialized_) shutdown();
    spec_ = spec;
    options_ = options;
    if (options_.max_sessions <= 0)
        options_.max_sessions = envInt("SI_W5_SESSIONS", 1);
    if (options_.max_positions <= 0)
        options_.max_positions = envInt("SI_W5_POSITIONS", 64);
    if (options_.reserve_bytes == 512ULL * 1024ULL * 1024ULL)
        options_.reserve_bytes = envSizeMB("SI_W5_RESERVE_MB", 512);
    if (options_.workspace_bytes == 128ULL * 1024ULL * 1024ULL)
        options_.workspace_bytes = envSizeMB("SI_W5_WORKSPACE_MB", 128);
    if (options_.staging_bytes == 32ULL * 1024ULL * 1024ULL)
        options_.staging_bytes = envSizeMB("SI_W5_STAGING_MB", 32);

    void * backend_raw = si_hip_gfx906_memory_backend();
    if (!backend_raw) {
        if (err) *err = "si_hip_gfx906_memory_backend() returned null";
        return false;
    }
    auto * backend = static_cast<mem::IMemoryBackend *>(backend_raw);
    mem::MemoryInfo mi{};
    if (!backend->memory_info(&mi) || mi.total_bytes == 0) {
        if (err) *err = "IMemoryBackend::memory_info() failed";
        return false;
    }

    VramPlanParams params;
    params.usable_bytes = planningUsableBytes(mi.free_bytes, mi.total_bytes);
    params.reserve_bytes = options_.reserve_bytes;
    params.static_weights_bytes = options_.static_weights_bytes;
    params.max_sessions = options_.max_sessions;
    params.max_positions = options_.max_positions;
    params.workspace_bytes = options_.workspace_bytes;
    params.staging_bytes = options_.staging_bytes;
    params.include_workspace = true;
    params.include_staging = true;
    params.include_mtp_tentative = true;
    params.expert_w_type = options_.expert_w_type > 0
                               ? options_.expert_w_type
                               : selectExpertWeightType(spec_);
    params.expert_down_w_type = options_.expert_down_w_type > 0
                                    ? options_.expert_down_w_type
                                    : params.expert_w_type;
    params.expert_gate_types_by_layer = options_.expert_gate_types_by_layer;
    params.expert_down_types_by_layer = options_.expert_down_types_by_layer;

    std::string plan_err;
    if (!buildVramBudgetPlan(spec_, params, &plan_, &plan_err)) {
        if (err) *err = "buildVramBudgetPlan failed: " + plan_err;
        return false;
    }

    if (options_.kv_pages_per_layer <= 0) {
        options_.kv_pages_per_layer = std::max(2, 2 * plan_.layout.max_logical_pages);
    }
    // Expert slot count: 0 keeps the VramPlanBuilder automatic budget
    // (min(remaining * 45%, 8 GiB) spread over all MoE layers).  The previous
    // forced max(top_k*2, 4) = 16 slots/layer threw that budget away and pinned
    // the whole expert tier at ~1.25 GiB while a mostly-idle compat workspace
    // held 5.66 GiB; the W7 audit measured 54% demand hit rate and 6.1 GiB of
    // expert H2D traffic per 20 forwards as a direct result.  SI_W5_EXPERT_SLOTS
    // remains as an explicit sweep/test override.
    if (options_.expert_slots_per_layer <= 0 && !plan_.layout.moe_layers.empty()) {
        const char * env_slots = std::getenv("SI_W5_EXPERT_SLOTS");
        if (env_slots != nullptr) {
            char * end = nullptr;
            const long n = std::strtol(env_slots, &end, 10);
            if (end != env_slots && *end == '\0' && n > 0)
                options_.expert_slots_per_layer = static_cast<int>(n);
        }
    }
    // Rebuild once when an explicit override (CLI/env) disagrees with the
    // builder's automatic choice, so PageManager/ExpertCache geometry and pool
    // counts agree.  An automatic (0) request needs no rebuild.
    if (plan_.kv_pages_per_layer != options_.kv_pages_per_layer ||
        (options_.expert_slots_per_layer > 0 &&
         plan_.expert_slots_per_layer != options_.expert_slots_per_layer)) {
        params.kv_pages_per_layer = options_.kv_pages_per_layer;
        params.expert_slots_per_layer = options_.expert_slots_per_layer;
        params.expert_w_type = options_.expert_w_type > 0
                               ? options_.expert_w_type
                               : selectExpertWeightType(spec_);
    params.expert_down_w_type = options_.expert_down_w_type > 0
                                    ? options_.expert_down_w_type
                                    : params.expert_w_type;
    params.expert_gate_types_by_layer = options_.expert_gate_types_by_layer;
    params.expert_down_types_by_layer = options_.expert_down_types_by_layer;
        if (!buildVramBudgetPlan(spec_, params, &plan_, &plan_err)) {
            if (err) *err = "rebuildVramBudgetPlan failed: " + plan_err;
            return false;
        }
    }
    params.expert_w_type = options_.expert_w_type > 0
                               ? options_.expert_w_type
                               : selectExpertWeightType(spec_);
    params.expert_down_w_type = options_.expert_down_w_type > 0
                                    ? options_.expert_down_w_type
                                    : params.expert_w_type;
    params.expert_gate_types_by_layer = options_.expert_gate_types_by_layer;
    params.expert_down_types_by_layer = options_.expert_down_types_by_layer;

    // Compatibility activation-workspace arena for transient qwen4 chain buffers.
    // It uses the production WorkspaceActivations purpose; the separate
    // memory-test purpose remains exclusive to test lanes.  Size only remaining headroom
    // after ModelSpec-derived pools and reserve.
    size_t base_pool_bytes = 0;
    for (const auto & pool : plan_.plan.pools) base_pool_bytes += pool.bytes;
    const size_t reserved_total = plan_.plan.reserve_bytes;
    const size_t room = plan_.plan.usable_bytes > reserved_total + base_pool_bytes
                            ? plan_.plan.usable_bytes - reserved_total - base_pool_bytes
                            : 0;
    size_t compat_bytes = options_.compat_scratch_bytes;
    if (compat_bytes == 0) {
        const char * env = std::getenv("SI_W5_COMPAT_WORKSPACE_MB");
        if (env == nullptr) env = std::getenv("SI_W5_COMPAT_SCRATCH_MB");
        if (env != nullptr) {
            char * end = nullptr;
            const unsigned long long mb = std::strtoull(env, &end, 10);
            compat_bytes = (end != env && *end == '\0')
                               ? static_cast<size_t>(mb) * 1024ULL * 1024ULL
                               : 0;
        } else {
            // The chain's compatibility arena only holds transient activation
            // slots (measured < 200 MiB live).  Hoarding half of the remaining
            // VRAM here starved the expert tier; keep a 512 MiB default with
            // 2.5x headroom and let SI_W5_COMPAT_WORKSPACE_MB grow it.
            compat_bytes = std::min<size_t>(512ULL * 1024ULL * 1024ULL,
                                            room * 5 / 10);
        }
    }
    const size_t compat_headroom = 256ULL * 1024ULL * 1024ULL;
    if (room > compat_headroom)
        compat_bytes = std::min(compat_bytes, room - compat_headroom);
    else
        compat_bytes = 0;
    if (compat_bytes >= 4ULL * 1024ULL * 1024ULL) {
        mem::PoolSpec scratch;
        scratch.name = "w5_compat_scratch";
        scratch.purpose = mem::Purpose::WorkspaceActivations;
        scratch.kind = mem::PoolKind::Arena;
        scratch.bytes = compat_bytes;
        scratch.alignment = 256;
        plan_.plan.pools.push_back(scratch);
    }

    std::string init_err;
    if (!manager_.init(plan_.plan, backend, &init_err)) {
        if (err) *err = "VramManager::init failed: " + init_err;
        return false;
    }

    gpu_set_vram_manager(&manager_);
    char gpu_err[256] = {0};
    gpu_ = gpu_create_hip(gpu_err, sizeof(gpu_err));
    if (!gpu_) {
        if (err) *err = std::string("gpu_create_hip failed: ") + gpu_err;
        gpu_set_vram_manager(nullptr);
        manager_.shutdown();
        return false;
    }
    copy_backend_ = make_gpu_copy_backend(gpu_, &manager_);
    if (!copy_backend_) {
        if (err) *err = "make_gpu_copy_backend returned null";
        gpu_destroy(gpu_);
        gpu_ = nullptr;
        gpu_set_vram_manager(nullptr);
        manager_.shutdown();
        return false;
    }

    if (options_.init_w4_infra) {
        std::string w4_err;
        if (!initW4Infra(&w4_err)) {
            if (err) *err = w4_err;
            shutdown();
            return false;
        }
    }

    initialized_ = true;
    std::fprintf(stderr, "[w5-runtime] spec=%s family=%s layers=%d hidden=%d\n",
                 spec_.name.c_str(), spec_.family.c_str(), spec_.n_layers, spec_.hidden);
    std::fprintf(stderr, "[w5-runtime] backend=%s free=%zu total=%zu usable_plan=%zu reserve=%zu\n",
                 backend->name() ? backend->name() : "unknown", mi.free_bytes, mi.total_bytes,
                 plan_.plan.usable_bytes, plan_.plan.reserve_bytes);
    std::fprintf(stderr, "%s\n", poolLayoutText().c_str());
    return true;
}

bool EngineRuntime::initW4Infra(std::string * err) {
    for (int ordinal = 0; ordinal < static_cast<int>(plan_.layout.attention_layers.size()); ++ordinal) {
        const int layer = plan_.layout.attention_layers[ordinal];
        const LayerLayout * ll = plan_.layout.find(layer);
        if (!ll || !ll->is_attention) continue;

        PageManagerConfig pc;
        pc.page_tokens = ll->attn.page_tokens;
        pc.kv_dim = ll->attn.kv_dim();
        pc.kv_elem_bytes = ll->attn.kv_dtype == 1 ? 2 : 4;
        pc.max_logical_pages = plan_.layout.max_logical_pages;
        pc.active_pool_pages = plan_.kv_pages_per_layer;
        pc.host_cold_pages = plan_.kv_pages_per_layer;
        pc.layer_id = layer;
        auto pm = std::make_unique<PageManager>(pc, copy_backend_, &manager_);
        page_managers_.push_back(std::move(pm));
    }

    SessionManagerConfig sc;
    sc.max_sessions = plan_.max_sessions;
    sc.max_positions = plan_.layout.max_positions;
    sc.allocate_device_on_create = false;
    sessions_ = std::make_unique<SessionManager>(spec_, copy_backend_, sc, &manager_);
    for (int ordinal = 0; ordinal < static_cast<int>(page_managers_.size()); ++ordinal) {
        const int layer = plan_.layout.attention_layers[ordinal];
        if (!sessions_->attachPageManagerForLayer(layer, page_managers_[ordinal].get())) {
            if (err) *err = "failed to attach PageManager for layer " + std::to_string(layer);
            return false;
        }
    }
    const int sid = sessions_->createSession();
    if (sid < 0 || !sessions_->allocDeviceStates(sid)) {
        if (err) *err = "failed to create/allocate W4 session state";
        return false;
    }
    session_id_ = sid;

    if (!plan_.layout.moe_layers.empty()) {
        ExpertCacheConfig ec;
        ec.layer_ids = plan_.layout.moe_layers;
        ec.num_experts = spec_.moe.n_experts;
        ec.top_k = spec_.moe.top_k;
        ec.hidden = spec_.hidden;
        ec.expert_ff = spec_.moe.expert_ff > 0 ? spec_.moe.expert_ff : spec_.attention.head_dim;
        ec.w_type = options_.expert_w_type > 0
                        ? options_.expert_w_type
                        : selectExpertWeightType(spec_);
        ec.down_w_type = options_.expert_down_w_type > 0
                             ? options_.expert_down_w_type
                             : ec.w_type;
        ec.gate_types_by_layer = options_.expert_gate_types_by_layer;
        ec.down_types_by_layer = options_.expert_down_types_by_layer;
        ec.slots_per_layer = plan_.expert_slots_per_layer;
        ec.assignment_capacity_tokens = std::max(64, plan_.layout.max_positions);
        experts_ = std::make_unique<ExpertCache>(ec, copy_backend_, &manager_);

        PredictorConfig pc;
        pc.max_experts = spec_.moe.n_experts;
        // The router's current top_k set is already demand-resident after a
        // token.  Keep a conservative wider candidate set (2*top_k, bounded by
        // the expert count) so the sidecar can admit likely next-token experts
        // before demand.  This is a model-derived prefetch width, not a fixed
        // Qwen4 layer/expert constant.
        pc.predict_k = std::min(spec_.moe.n_experts,
                                std::max(1, spec_.moe.top_k * 2));
        predictor_ = std::make_unique<PredictorBridge>(pc, copy_backend_);
        if (options_.start_predictor) predictor_->start();
    }
    return true;
}

void EngineRuntime::destroyW4Infra() {
    if (predictor_) predictor_->stop();
    predictor_.reset();
    experts_.reset();
    sessions_.reset();
    page_managers_.clear();
}

PageManager * EngineRuntime::pageManagerForLayer(int trunk_layer) {
    for (auto & pm : page_managers_) {
        if (pm && pm->config().layer_id == trunk_layer) return pm.get();
    }
    return nullptr;
}

int EngineRuntime::createSession() {
    if (!sessions_) return -1;
    const int id = sessions_->createSession();
    if (id >= 0) sessions_->allocDeviceStates(id);
    return id;
}

bool EngineRuntime::destroySession(int id) {
    if (!sessions_) return false;
    return sessions_->destroySession(id);
}

size_t EngineRuntime::poll() {
    if (!initialized_) return 0;
    size_t work = 0;
    for (auto & pm : page_managers_) {
        if (pm && pm->pollCopies()) ++work;
        if (pm) work += pm->reapLeases();
    }
    if (experts_) {
        if (experts_->poll()) ++work;
    }
    auto event_ready = [this](uint64_t event) -> bool {
        return gpu_ && gpu_event_ready(gpu_, event);
    };
    work += manager_.poll_reap(event_ready);
    work += manager_.poll_transitions(event_ready);
    if (copy_backend_) work += copy_backend_->pollRetired();
    return work;
}

std::string EngineRuntime::poolLayoutText() const {
    mem::Stats stats;
    manager_.stats(&stats);
    std::ostringstream out;
    out << "[w5-runtime] pool layout (name purpose kind bytes used live):\n";
    for (const auto & p : stats.pools) {
        out << "  - " << p.name << " purpose=" << static_cast<int>(p.purpose)
            << " kind=" << static_cast<int>(p.kind)
            << " bytes=" << p.capacity_bytes
            << " used=" << p.used_bytes
            << " live=" << p.live_leases << "\n";
    }
    out << "[w5-runtime] manager used=" << stats.used_bytes
        << " peak=" << stats.peak_bytes
        << " live_leases=" << stats.live_leases
        << " retired=" << stats.retired_leases;
    return out.str();
}

std::string EngineRuntime::statsJson() const {
    mem::Stats ms;
    manager_.stats(&ms);
    GpuBackendStats gs{};
    if (gpu_) gpu_stats(gpu_, &gs);
    std::ostringstream out;
    out << "{\"memory\":{\"usable_bytes\":" << ms.usable_bytes
        << ",\"reserve_bytes\":" << ms.reserve_bytes
        << ",\"pool_total_bytes\":" << ms.pool_total_bytes
        << ",\"used_bytes\":" << ms.used_bytes
        << ",\"peak_bytes\":" << ms.peak_bytes
        << ",\"live_leases\":" << ms.live_leases
        << ",\"retired_leases\":" << ms.retired_leases
        << ",\"alloc_calls\":" << ms.alloc_calls
        << ",\"release_calls\":" << ms.release_calls
        << ",\"reap_calls\":" << ms.reap_calls
        << ",\"pools\":[";
    for (size_t i = 0; i < ms.pools.size(); ++i) {
        const auto & p = ms.pools[i];
        if (i) out << ',';
        out << "{\"name\":\"" << jsonEscape(p.name) << "\",\"purpose\":"
            << static_cast<int>(p.purpose) << ",\"kind\":" << static_cast<int>(p.kind)
            << ",\"capacity_bytes\":" << p.capacity_bytes
            << ",\"used_bytes\":" << p.used_bytes
            << ",\"live_leases\":" << p.live_leases << "}";
    }
    out << "]},\"gpu\":{\"device_bytes_live\":" << gs.device_bytes_live
        << ",\"device_bytes_peak\":" << gs.device_bytes_peak
        << ",\"h2d_bytes\":" << gs.h2d_bytes
        << ",\"d2h_bytes\":" << gs.d2h_bytes
        << ",\"copy_ops\":" << gs.copy_ops
        << ",\"compute_ops\":" << gs.compute_ops
        << ",\"host_syncs\":" << gs.host_syncs
        << ",\"events_live\":" << gs.events_live
        << ",\"upload_count\":" << gs.upload_count << "}";
    uint64_t expert_prefetch_hits = 0;
    uint64_t expert_prefetch_loads = 0;
    if (experts_) {
        const auto es = experts_->globalStats();
        expert_prefetch_hits = es.prefetch_hits;
        expert_prefetch_loads = es.prefetch_loads;
    }
    if (predictor_) {
        const auto ps = predictor_->stats();
        out << ",\"predictor\":{\"submitted\":" << ps.submitted
            << ",\"consumed\":" << ps.consumed
            << ",\"published\":" << ps.published
            << ",\"hits\":" << ps.hits
            << ",\"compared\":" << ps.compared
            << ",\"prefetch_hits\":" << expert_prefetch_hits
            << ",\"prefetch_loads\":" << expert_prefetch_loads
            << ",\"thread_running\":" << (ps.thread_running ? "true" : "false") << "}";
    }
    if (experts_) {
        const auto es = experts_->globalStats();
        out << ",\"expert_cache\":{\"demand_hits\":" << es.demand_hits
            << ",\"demand_loads\":" << es.demand_loads
            << ",\"prefetch_hits\":" << es.prefetch_hits
            << ",\"prefetch_loads\":" << es.prefetch_loads
            << ",\"evictions\":" << es.evictions
            << ",\"evicted_next\":" << es.evicted_next
            << ",\"skipped\":" << es.skipped
            << ",\"prefetch_dropped\":" << es.prefetch_dropped
            << ",\"h2d_bytes\":" << es.h2d_bytes
            << ",\"slot_map_uploads\":" << es.slot_map_uploads
            << ",\"assignment_uploads\":" << es.assignment_uploads
            << ",\"device_bytes\":" << es.device_bytes << "}";
    }
    uint64_t pm_cow_pages = 0, pm_begins = 0, pm_rollbacks = 0;
    uint64_t pm_h2d = 0, pm_d2h = 0, pm_truncations = 0;
    for (const auto & pm : page_managers_) {
        if (!pm) continue;
        const auto & ps = pm->stats();
        pm_cow_pages += ps.cow_pages;
        pm_begins += ps.tentative_begins;
        pm_rollbacks += ps.tentative_rollbacks;
        pm_h2d += ps.h2d_bytes;
        pm_d2h += ps.d2h_bytes;
        pm_truncations += ps.truncations;
    }
    out << ",\"page_cache\":{\"cow_pages\":" << pm_cow_pages
        << ",\"tentative_begins\":" << pm_begins
        << ",\"tentative_rollbacks\":" << pm_rollbacks
        << ",\"h2d_bytes\":" << pm_h2d
        << ",\"d2h_bytes\":" << pm_d2h
        << ",\"truncations\":" << pm_truncations << "}";
    out << '}';
    return out.str();
}

void EngineRuntime::shutdown() {
    if (!initialized_ && !gpu_ && !manager_.initialized()) return;
    destroyW4Infra();
    if (gpu_) {
        gpu_destroy(gpu_);
        gpu_ = nullptr;
    }
    copy_backend_.reset();
    gpu_set_vram_manager(nullptr);
    if (manager_.initialized()) manager_.shutdown();
    session_id_ = -1;
    initialized_ = false;
}

} // namespace si
