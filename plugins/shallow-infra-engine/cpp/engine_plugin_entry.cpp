// shallow-infra-engine — single engine plugin.
//
// Owns the one EngineRuntime (including the unique memory service / legacy
// VramManager boundary), session/expert/KV/GDN/indexer scheduling, and
// orchestrates two independent executor plugins through pure C ABI:
//   * model plugin:  shallow-infra-model-qwen4  (loaded via dlopen, si_model_qwen4_*)
//   * backend plugin: shallow-infra-backend-mi50 (per-card gfx906 raw device/kernel C ABI)
// The engine never lets model/backend plugins create EngineRuntime/VramManager.
#include "shallow_infra_engine.hpp"

#include "../../common/cpp/clevis_plugin.hpp"
#include "../../shallow-infra-model-qwen4/cpp/plugin/model_qwen4_api.h"
#include "../../shallow-infra-backend-mi50/cpp/core/mi50_card_api.h"
#include "tuning_config_json.hpp"
#include "runtime/engine_runtime.hpp"
#include "runtime/timeline_trace_c.h"
#include "gpu/gpu.hpp"
#include "model/gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace sdk = clevis::sdk::shallow_infra_engine;

namespace {

clevis::plugin::RpcFailure rpc_fail(const std::string & code,
                                    const std::string & message) {
  return clevis::plugin::RpcFailure(clevis::plugin::RpcError(code, message));
}

constexpr const char * kDefaultModelDir =
    "/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL";

std::string json_escape(const std::string & s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else out.push_back(c);
    }
  }
  return out;
}

std::string json_raw_value(const std::string & j, const std::string & key) {
  const std::string needle = "\"" + key + "\"";
  size_t k = j.find(needle);
  if (k == std::string::npos) return {};
  size_t p = k + needle.size();
  while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' ||
                          j[p] == '\r' || j[p] == ':')) ++p;
  if (p >= j.size()) return {};
  if (j[p] == '"') {
    ++p;
    std::string out;
    while (p < j.size()) {
      char c = j[p++];
      if (c == '"') break;
      if (c == '\\' && p < j.size()) {
        char e = j[p++];
        switch (e) {
          case 'n': out.push_back('\n'); break;
          case 't': out.push_back('\t'); break;
          case 'r': out.push_back('\r'); break;
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          default: out.push_back(e); break;
        }
      } else out.push_back(c);
    }
    return out;
  }
  if (j[p] == '{' || j[p] == '[') {
    const char open = j[p];
    const char close = open == '{' ? '}' : ']';
    size_t depth = 0;
    bool in_str = false;
    for (size_t q = p; q < j.size(); ++q) {
      const char c = j[q];
      if (in_str) {
        if (c == '\\') ++q;
        else if (c == '"') in_str = false;
        continue;
      }
      if (c == '"') { in_str = true; continue; }
      if (c == open) ++depth;
      else if (c == close) {
        if (--depth == 0) return j.substr(p, q - p + 1);
      }
    }
    return j.substr(p);
  }
  size_t q = p;
  while (q < j.size() && j[q] != ',' && j[q] != '}' && j[q] != ']') ++q;
  return j.substr(p, q - p);
}

bool json_has(const std::string & j, const std::string & key) {
  return j.find("\"" + key + "\"") != std::string::npos;
}

std::string json_string(const std::string & j, const std::string & key,
                        const std::string & fallback) {
  if (!json_has(j, key)) return fallback;
  const std::string v = json_raw_value(j, key);
  return v.empty() ? fallback : v;
}

long long json_int(const std::string & j, const std::string & key,
                   long long fallback) {
  if (!json_has(j, key)) return fallback;
  const std::string raw = json_raw_value(j, key);
  if (raw.empty()) return fallback;
  try { return std::stoll(raw, nullptr, 10); } catch (...) { return fallback; }
}

bool json_bool(const std::string & j, const std::string & key, bool fallback) {
  if (!json_has(j, key)) return fallback;
  const std::string raw = json_raw_value(j, key);
  if (raw == "true") return true;
  if (raw == "false") return false;
  try { return std::stoll(raw) != 0; } catch (...) { return fallback; }
}

std::vector<int> json_int_array(const std::string & j, const std::string & key) {
  std::vector<int> out;
  if (!json_has(j, key)) return out;
  const size_t k = j.find("\"" + key + "\"");
  const size_t lb = j.find('[', k);
  if (lb == std::string::npos) return out;
  const size_t rb = j.find(']', lb);
  if (rb == std::string::npos) return out;
  const std::string body = j.substr(lb + 1, rb - lb - 1);
  size_t p = 0;
  while (p < body.size()) {
    while (p < body.size() && (body[p] == ',' || body[p] == ' ')) ++p;
    if (p >= body.size()) break;
    try {
      size_t used = 0;
      out.push_back(std::stoi(body.substr(p), &used, 10));
      p += used;
    } catch (...) { break; }
  }
  return out;
}

std::string ids_to_json(const std::vector<int> & ids) {
  std::string out = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  out += "]";
  return out;
}

std::vector<std::string> discover_shards(const std::string & model_dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(model_dir, ec))
    throw std::runtime_error("model-dir is not a directory: " + model_dir);
  std::vector<std::string> files;
  for (const auto & entry : fs::directory_iterator(model_dir, ec)) {
    if (ec) break;
    if (entry.is_regular_file(ec)) files.push_back(entry.path().string());
  }
  if (ec) throw std::runtime_error("cannot list model-dir: " + ec.message());
  std::sort(files.begin(), files.end());
  std::vector<std::string> shards;
  for (int i = 1; i <= 2; ++i) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "-0000%d-of-00002.gguf", i);
    const std::string suffix(buf);
    bool found = false;
    for (const std::string & path : files) {
      if (path.size() >= suffix.size() &&
          path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
        shards.push_back(path);
        found = true;
        break;
      }
    }
    if (!found)
      throw std::runtime_error("missing GGUF shard *" + suffix + " in " + model_dir);
  }
  return shards;
}

bool file_exists(const std::string & p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

std::string resolve_model_plugin_path(const std::string & configured) {
  if (!configured.empty() && file_exists(configured)) return configured;
  if (const char * env = std::getenv("SI_MODEL_PLUGIN_PATH")) {
    if (*env && file_exists(env)) return env;
  }
  const std::string name = "libclevis_shallow_infra_model_qwen4.so";
  std::vector<std::string> candidates;
#ifdef SI_REPO_ROOT
  candidates.push_back(std::string(SI_REPO_ROOT) + "/build/plugins/" + name);
  candidates.push_back(std::string(SI_REPO_ROOT) +
                       "/plugins/shallow-infra-model-qwen4/build/clevis-plugin/" + name);
#endif
  candidates.push_back("build/plugins/" + name);
  for (const auto & c : candidates) {
    if (file_exists(c)) return c;
  }
  throw std::runtime_error("model plugin not found (set SI_MODEL_PLUGIN_PATH or build it): " +
                           configured);
}

struct ModelApi {
  using AbiVersionFn = uint32_t (*)();
  using DescriptorFn = const char * (*)();
  using CreateFn = int (*)(void *, const char *, int, int,
                           si_model_qwen4_handle_t *, char *, size_t);
  using DestroyFn = void (*)(si_model_qwen4_handle_t);
  using ResetFn = int (*)(si_model_qwen4_handle_t, char *, size_t);
  using SeqLenFn = int (*)(si_model_qwen4_handle_t);
  using EosFn = int (*)(si_model_qwen4_handle_t);
  using LoadMsFn = double (*)(si_model_qwen4_handle_t);
  using ForwardFn = int (*)(si_model_qwen4_handle_t, int, int *, int *, char *, size_t);
  using EncodeFn = int (*)(si_model_qwen4_handle_t, const char *, int *, int, int *, char *, size_t);
  using TokenTextFn = int (*)(si_model_qwen4_handle_t, int, char *, size_t);
  using GenerateFn = int (*)(si_model_qwen4_handle_t, const int *, int, int,
                             int *, int, int *, double *, int *, char *, size_t);
  using GenerateMtpFn = int (*)(si_model_qwen4_handle_t, const int *, int, int,
                                int, int *, int, int *, double *, int *,
                                si_model_qwen4_mtp_stats_t *, char *, size_t);
  using StatsFn = int (*)(si_model_qwen4_handle_t, char *, size_t);
  using ConfigGetFn = int (*)(si_model_qwen4_config_t *);
  using ConfigSetFn = int (*)(const si_model_qwen4_config_t *, char *, size_t);

  void * lib = nullptr;
  AbiVersionFn abi_version = nullptr;
  DescriptorFn descriptor = nullptr;
  CreateFn create = nullptr;
  DestroyFn destroy = nullptr;
  ResetFn reset = nullptr;
  SeqLenFn seq_len = nullptr;
  EosFn eos_id = nullptr;
  LoadMsFn load_ms = nullptr;
  ForwardFn forward = nullptr;
  EncodeFn encode = nullptr;
  TokenTextFn token_text = nullptr;
  GenerateFn generate = nullptr;
  GenerateMtpFn generate_mtp = nullptr;
  StatsFn stats = nullptr;
  ConfigGetFn config_get = nullptr;
  ConfigSetFn config_set = nullptr;

  template <typename T>
  bool bind_optional(const char * name, T & out) {
    void * p = dlsym(lib, name);
    if (!p) return false;
    out = reinterpret_cast<T>(p);
    return true;
  }

  template <typename T>
  void bind(const char * name, T & out) {
    dlerror();
    void * p = dlsym(lib, name);
    const char * err = dlerror();
    if (!p || err) {
      throw std::runtime_error(std::string("model plugin missing symbol ") + name +
                               (err ? ": " + std::string(err) : ""));
    }
    out = reinterpret_cast<T>(p);
  }

  void load(const std::string & path) {
    lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      const char * err = dlerror();
      throw std::runtime_error("dlopen model plugin failed: " +
                               std::string(err ? err : "unknown"));
    }
    bind("si_model_qwen4_abi_version", abi_version);
    bind("si_model_qwen4_descriptor_json", descriptor);
    bind("si_model_qwen4_create", create);
    bind("si_model_qwen4_destroy", destroy);
    bind("si_model_qwen4_reset", reset);
    bind("si_model_qwen4_seq_len", seq_len);
    bind("si_model_qwen4_eos_id", eos_id);
    bind("si_model_qwen4_load_ms", load_ms);
    bind("si_model_qwen4_forward", forward);
    bind("si_model_qwen4_encode", encode);
    bind("si_model_qwen4_token_text", token_text);
    bind("si_model_qwen4_generate", generate);
    bind("si_model_qwen4_generate_mtp", generate_mtp);
    bind("si_model_qwen4_stats_json", stats);
    // Optional so an engine plugin can still load older model plugins.
    bind_optional("si_model_qwen4_config_get", config_get);
    bind_optional("si_model_qwen4_config_set", config_set);
    if (abi_version() != SI_MODEL_QWEN4_ABI_VERSION) {
      throw std::runtime_error("model plugin ABI version mismatch");
    }
  }

  void unload() {
    if (lib) { dlclose(lib); lib = nullptr; }
  }
};

class EngineHandler final : public clevis::plugin::Plugin {
 public:
  EngineHandler(clevis::plugin::HostContext host,
                const std::vector<uint8_t> & config)
      : clevis::plugin::Plugin(std::move(host)),
        config_(config.begin(), config.end()) {}

  ~EngineHandler() override {
    if (model_handle_ && model_api_.destroy) {
      try { model_api_.destroy(model_handle_); } catch (...) {}
      model_handle_ = nullptr;
    }
    model_api_.unload();
    runtime_.reset();
  }

  std::vector<uint8_t> handle(const std::string & service,
                              const std::string & method,
                              const std::vector<uint8_t> & payload) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (service != sdk::PROVIDE_SHALLOW_INFRA_ENGINE_PATH) {
      throw rpc_fail("NOT_FOUND", "unknown service path: " + service);
    }
    if (runtime_ && si_hip_gfx906_apply_device() != 0) {
      throw rpc_fail("BACKEND_ERROR", "failed to select bound MI50 card on worker thread");
    }
    const std::string text(payload.begin(), payload.end());
    if (method == "info") return json_bytes(info_json());
    if (method == "config" || method == "set_config")
      return json_bytes(model_config_json(method, text));
    if (method == "hip_info") return json_bytes(hip_info_json());
    if (method == "state") return json_bytes(state_json());
    if (method == "reset") {
      ensure_loaded(text);
      char err[512] = {0};
      if (model_api_.reset(model_handle_, err, sizeof(err)) != 0)
        throw rpc_fail("ENGINE_ERROR", std::string("model reset failed: ") + err);
      return json_bytes("{\"ok\":true,\"seq_len\":0,\"reset\":true}");
    }
    if (method == "begin_step") {
      ensure_loaded(text);
      return json_bytes("{\"ok\":true,\"step\":\"begin\",\"seq_len\":" +
                        std::to_string(model_api_.seq_len(model_handle_)) +
                        ",\"scheduling\":\"engine-internal-per-forward\","
                        "\"note\":\"begin_step is a compatibility ack; expert slot state is driven inside forward()\"}");
    }
    if (method == "end_step") {
      ensure_loaded(text);
      const std::string stats = model_stats();
      return json_bytes("{\"ok\":true,\"step\":\"end\",\"seq_len\":" +
                        std::to_string(model_api_.seq_len(model_handle_)) +
                        ",\"expert\":" + section(stats, "expert") +
                        ",\"qsa\":" + section(stats, "qsa") + "}");
    }
    if (method == "step") return json_bytes(step_json(text));
    if (method == "kv_tentative") return json_bytes(kv_json());
    if (method == "nexus_map_attach") return json_bytes(nexus_attach_json(text));
    if (method == "nexus_map_detach") return json_bytes(nexus_detach_json());
    if (method == "upload_complete") return json_bytes(upload_complete_json(text));
    if (method == "timeline_trace") return json_bytes(timeline_trace_json(text));
    throw rpc_fail("NOT_FOUND", "unknown engine method: " + method);
  }

 private:
  void ensure_model_lib() {
    if (model_api_.lib) return;
    const std::string configured = json_string(config_, "model_plugin", "");
    try {
      model_api_.load(resolve_model_plugin_path(configured));
    } catch (const std::exception & e) {
      model_api_.unload();
      throw rpc_fail("ENGINE_LOAD_FAILED", e.what());
    }
  }

  std::string model_config_json(const std::string & method,
                                const std::string & text) {
    ensure_model_lib();
    if (!model_api_.config_get || !model_api_.config_set)
      throw rpc_fail("NOT_SUPPORTED", "model plugin lacks tuning config ABI");
    si_model_qwen4_config_t cfg{};
    cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
    cfg.version = SI_MODEL_QWEN4_CONFIG_VERSION;
    if (model_api_.config_get(&cfg) != 0)
      throw rpc_fail("ENGINE_ERROR", "model config get failed");
    if (method == "set_config") {
      std::string err;
      if (!si_engine_tuning::parse_config_patch(text, cfg, &err))
        throw rpc_fail("INVALID_ARGUMENT", err);
      char cerr[256] = {0};
      if (model_api_.config_set(&cfg, cerr, sizeof(cerr)) != 0)
        throw rpc_fail("INVALID_ARGUMENT", cerr);
      if (model_api_.config_get(&cfg) != 0)
        throw rpc_fail("ENGINE_ERROR", "model config get failed");
    }
    return "{\"ok\":true,\"config\":" +
           si_engine_tuning::format_config(cfg) + "}";
  }

  std::string timeline_trace_json(const std::string & payload) {
    auto jbool = [&](const char * key, bool def) -> bool {
      if (!json_has(payload, key)) return def;
      return json_bool(payload, key, def);
    };
    auto jstr = [&](const char * key, const std::string & def) -> std::string {
      const std::string needle = std::string("\"") + key + "\"";
      size_t p = payload.find(needle);
      if (p == std::string::npos) return def;
      p = payload.find(':', p + needle.size());
      if (p == std::string::npos) return def;
      p = payload.find('"', p + 1);
      if (p == std::string::npos) return def;
      std::string out;
      for (size_t i = p + 1; i < payload.size(); ++i) {
        char c = payload[i];
        if (c == '\\' && i + 1 < payload.size()) {
          char n = payload[++i];
          if (n == 'n') out.push_back('\n');
          else out.push_back(n);
        } else if (c == '"') {
          return out;
        } else {
          out.push_back(c);
        }
      }
      return def;
    };
    auto jesc = [](const std::string & in) -> std::string {
      std::string out;
      for (char c : in) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (static_cast<unsigned char>(c) >= 0x20) out.push_back(c);
      }
      return out;
    };
    const bool enable = jbool("enable", false);
    const bool start = jbool("start", false);
    const std::string path = jstr("path", "/tmp/shallow_infra_timeline.json");
    if (runtime_ && runtime_->gpu()) {
      si_timeline_register_stream(gpu_compute_stream(runtime_->gpu()), "GPU compute_stream");
      si_timeline_register_stream(gpu_copy_stream(runtime_->gpu()), "GPU copy_stream");
    }
    int rc = 0;
    if (!enable && !start) {
      si_timeline_stop();
    } else if (start) {
      const long long tok = std::max(0LL, json_int(payload, "tokens", 12));
      const int gk = json_int(payload, "gpu_kernels", 1) ? 1 : 0;
      const int gc = json_int(payload, "gpu_copies", 1) ? 1 : 0;
      rc = si_timeline_start(path.c_str(), static_cast<int>(tok), gk, gc);
    } else {
      const long long spos = std::max(0LL, json_int(payload, "start_pos", 0));
      const long long tok = std::max(0LL, json_int(payload, "tokens", 12));
      const int gk = json_int(payload, "gpu_kernels", 1) ? 1 : 0;
      const int gc = json_int(payload, "gpu_copies", 1) ? 1 : 0;
      rc = si_timeline_arm(path.c_str(), static_cast<int>(spos),
                           static_cast<int>(tok), gk, gc);
    }
    return std::string("{\"ok\":") + (rc == 0 ? "true" : "false") +
           ",\"rc\":" + std::to_string(rc) +
           ",\"enabled\":" + (si_timeline_is_enabled() ? "true" : "false") +
           ",\"path\":\"" + jesc(path) + "\"}";
  }

  static std::vector<uint8_t> json_bytes(const std::string & s) {
    return std::vector<uint8_t>(s.begin(), s.end());
  }

  std::string section(const std::string & stats, const char * key) const {
    std::string v = json_raw_value(stats, key);
    return v.empty() ? "{}" : v;
  }

  std::string model_stats() {
    std::vector<char> buf(65536, '\0');
    int n = model_api_.stats(model_handle_, buf.data(), buf.size());
    if (n < 0) throw rpc_fail("ENGINE_ERROR", "model stats failed");
    if (static_cast<size_t>(n) >= buf.size()) {
      buf.assign(static_cast<size_t>(n) + 1, '\0');
      n = model_api_.stats(model_handle_, buf.data(), buf.size());
      if (n < 0) throw rpc_fail("ENGINE_ERROR", "model stats failed");
    }
    return std::string(buf.data(), static_cast<size_t>(n));
  }

  void ensure_loaded(const std::string & payload) {
    if (model_handle_) return;
    std::string cfg = config_;
    std::string cfg_model = json_string(cfg, "model_dir", "");
    const long long cfg_threads = json_int(cfg, "threads", 0);
    bool cfg_gpu = true;
    if (json_has(cfg, "gpu")) cfg_gpu = json_bool(cfg, "gpu", true);
    std::string model_dir = json_string(payload, "model_dir", "");
    if (model_dir.empty()) model_dir = cfg_model;
    if (model_dir.empty()) {
      if (const char * e = std::getenv("SHALLOW_INFRA_MODEL_DIR")) model_dir = e;
    }
    if (model_dir.empty()) model_dir = kDefaultModelDir;

    int threads = static_cast<int>(json_int(payload, "threads", cfg_threads));
    if (threads <= 0) {
      if (const char * e = std::getenv("SI_THREADS")) threads = std::atoi(e);
    }
    if (threads <= 0) threads = 10;
    bool use_gpu = cfg_gpu;
    if (json_has(payload, "gpu")) use_gpu = json_bool(payload, "gpu", use_gpu);
    if (const char * e = std::getenv("SI_Q4CORE_GPU"))
      use_gpu = (std::string(e) != "0" && std::string(e) != "false");

    // Bind the per-card MI50 backend plugin (one card per engine/vkernel
    // process).  An empty config preserves a card already configured by the
    // Clevis backend plugin instance; a conflicting explicit card is rejected.
    std::string card_cfg;
    if (json_has(cfg, "card")) {
      card_cfg = "card=" + std::to_string(json_int(cfg, "card", 0));
    } else if (json_has(cfg, "card_index")) {
      card_cfg = "card=" + std::to_string(json_int(cfg, "card_index", 0));
    } else if (const char * e = std::getenv("SI_MI50_CARD_INDEX")) {
      if (*e) card_cfg = std::string("card=") + e;
    }
    if (si_mi50_card_configure(card_cfg.c_str()) != 0) {
      throw rpc_fail("BACKEND_ERROR",
                     "invalid or conflicting MI50 card config: " +
                         (card_cfg.empty() ? std::string("<preserve existing>") : card_cfg));
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (use_gpu) {
      try {
        const std::vector<std::string> shards = discover_shards(model_dir);
        auto model = std::make_unique<si::GgufModel>(shards);
        const std::string spec_path =
            si::EngineRuntime::resolveSpecPath(model_dir, "", model.get());
        si::ModelSpec spec;
        std::string spec_err;
        if (spec_path.empty() ||
            !si::EngineRuntime::loadSpecFile(spec_path, spec, &spec_err)) {
          throw std::runtime_error("failed to load GPU ModelSpec: " + spec_err);
        }
        si::EngineRuntimeOptions ropts;
        ropts.spec_path = spec_path;
        ropts.static_weights_bytes =
            si::EngineRuntime::scanStaticWeightBytes(*model, &spec);
        si::EngineRuntime::scanExpertQuantTypes(
            *model, spec.n_layers, &ropts.expert_w_type,
            &ropts.expert_down_w_type, &ropts.expert_gate_types_by_layer,
            &ropts.expert_down_types_by_layer);
        if (ropts.expert_w_type > 0 && ropts.expert_down_w_type == 0)
          ropts.expert_down_w_type = ropts.expert_w_type;
        if (spec.mtp.enabled && spec.mtp.n_blocks > 0) {
          si::EngineRuntime::scanMtpExpertQuantTypes(
              *model, spec.mtp.first_block, &ropts.mtp_expert_gate_type,
              &ropts.mtp_expert_down_type);
        }
        ropts.verbose = false;
        runtime_ = std::make_unique<si::EngineRuntime>();
        std::string runtime_err;
        if (!runtime_->initialize(spec, ropts, &runtime_err)) {
          throw std::runtime_error("EngineRuntime init failed: " + runtime_err);
        }
      } catch (const std::exception & e) {
        runtime_.reset();
        throw rpc_fail("ENGINE_LOAD_FAILED", e.what());
      }
    }

    try {
      ensure_model_lib();
      char err[512] = {0};
      const int rc = model_api_.create(
          use_gpu ? static_cast<void *>(runtime_.get()) : nullptr,
          model_dir.c_str(), threads, use_gpu ? 1 : 0, &model_handle_, err,
          sizeof(err));
      if (rc != 0) {
        model_api_.unload();
        runtime_.reset();
        throw std::runtime_error(std::string("model create failed: ") + err);
      }
      model_dir_ = model_dir;
      load_ms_ = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    } catch (const clevis::plugin::RpcFailure &) {
      throw;
    } catch (const std::exception & e) {
      model_api_.unload();
      runtime_.reset();
      throw rpc_fail("ENGINE_LOAD_FAILED", e.what());
    }
  }

  std::string info_json() const {
    std::ostringstream o;
    o << "{\"ok\":true,\"plugin\":\"" << sdk::PLUGIN_ID
      << "\",\"version\":\"" << sdk::PLUGIN_VERSION
      << "\",\"interface_hash\":\"0x" << std::hex << sdk::INTERFACE_HASH
      << std::dec << "\",\"role\":\"engine-owner\","
      << "\"engine\":\"shallow-infra-self-qwen4exp\","
      << "\"ggml_linked\":false,\"loaded\":" << (model_handle_ ? "true" : "false")
      << ",\"memory_owner\":true,\"model_plugin\":\"shallow-infra-model-qwen4\","
      << "\"backend_plugin\":\"shallow-infra-backend-mi50\","
      << "\"backend_identity\":" << si_mi50_card_identity_json()
      << ",\"default_model_dir\":\"" << json_escape(kDefaultModelDir) << "\","
      << "\"methods\":[\"info\",\"state\",\"reset\",\"begin_step\",\"end_step\","
         "\"step\",\"kv_tentative\",\"hip_info\",\"nexus_map_attach\","
         "\"nexus_map_detach\",\"upload_complete\"],"
      << "\"sampling\":\"greedy (temp>0 falls back to greedy in this build)\","
      << "\"scheduling\":\"engine-internal per-forward expert state machine\"}";
    return o.str();
  }

  std::string hip_info_json() const {
    return "{\"ok\":true,\"device\":0,\"card\":" + std::string(si_mi50_card_identity_json()) +
           "," + si::EngineRuntime::backendInfoJson() +
           ",\"engine_loaded\":" + (model_handle_ ? "true" : "false") + "}";
  }

  std::string state_json() {
    if (!model_handle_) {
      return "{\"ok\":true,\"loaded\":false,\"seq_len\":0,"
             "\"note\":\"call begin_step or step to load the engine\"}";
    }
    const std::string stats = model_stats();
    std::string js = "{\"ok\":true,\"loaded\":true,\"model_dir\":\"" +
                     json_escape(model_dir_) + "\",\"seq_len\":" +
                     std::to_string(model_api_.seq_len(model_handle_)) +
                     ",\"load_ms\":" + std::to_string(load_ms_) +
                     ",\"model_load_ms\":" +
                     std::to_string(model_api_.load_ms(model_handle_)) +
                     ",\"expert\":" + section(stats, "expert") +
                     ",\"qsa\":" + section(stats, "qsa") +
                     ",\"gpu_chain\":" + section(stats, "gpu_chain") +
                     ",\"mtp_gpu\":" + section(stats, "mtp_gpu");
    if (runtime_) js += ",\"runtime\":" + runtime_->statsJson();
    js += "}";
    return js;
  }

  std::string kv_json() {
    const int seq = model_handle_ ? model_api_.seq_len(model_handle_) : 0;
    int trunk_layers = 0, mtp_layers = 0, qsa_layers = 0;
    std::string layout_note =
        "in-engine per-layer KV cache + GDN conv/ssm state + QSA indexer key cache";
    if (runtime_) {
      const auto & spec = runtime_->spec();
      trunk_layers = spec.n_layers;
      mtp_layers = spec.mtp.enabled ? spec.mtp.n_blocks : 0;
      qsa_layers = spec.count_kind(si::LayerKind::Attention);
      layout_note += " (top_k=" + std::to_string(spec.attention.indexer_top_k) + ")";
    }
    return "{\"ok\":true,\"seq_len\":" + std::to_string(seq) +
           ",\"trunk_layers\":" + std::to_string(trunk_layers) +
           ",\"mtp_layers\":" + std::to_string(mtp_layers) +
           ",\"qsa_layers\":" + std::to_string(qsa_layers) +
           ",\"kv_layout\":\"" + json_escape(layout_note) + "\","
           "\"nexus_map\":false,\"external_shm\":false,"
           "\"note\":\"KV/GDN/SSM/PLE state is resident in the engine process; "
           "NexusDB shared-memory map attachment is not yet wired\"}";
  }

  std::string nexus_attach_json(const std::string & payload) const {
    const std::string path = json_string(payload, "path", "");
    return "{\"ok\":false,\"code\":\"NOT_SUPPORTED\",\"implemented\":false,"
           "\"attached\":false,\"requested_path\":\"" + json_escape(path) +
           "\",\"mode\":\"in_engine_memory\","
           "\"note\":\"engine keeps KV/SSM/PLE in process; NexusDB mmap/shared-memory "
           "map attach is not wired in this build\"}";
  }

  static std::string nexus_detach_json() {
    return "{\"ok\":true,\"detached\":false,\"attached\":false,"
           "\"implemented\":false,\"mode\":\"in_engine_memory\","
           "\"note\":\"nothing was attached; detach is an idempotent ack\"}";
  }

  static std::string upload_complete_json(const std::string & payload) {
    const long long event = json_int(payload, "event", -1);
    return "{\"ok\":true,\"accepted\":true,\"external_event\":" +
           std::to_string(event) +
           ",\"external_events\":false,"
           "\"note\":\"expert prefetch copies are driven by the engine internal "
           "copy-stream/events; no external upload event registry exists\"}";
  }

  std::string step_json(const std::string & payload) {
    ensure_loaded(payload);
    const bool want_generate =
        json_has(payload, "prompt") || json_has(payload, "max_tokens") ||
        json_has(payload, "ids") || json_bool(payload, "generate", false);
    if (want_generate) return generate_json(payload);
    if (!json_has(payload, "token_id"))
      throw rpc_fail("BAD_REQUEST",
                     "step requires token_id, or prompt/ids for generation");
    const int token_id = static_cast<int>(json_int(payload, "token_id", -1));
    if (token_id < 0) throw rpc_fail("BAD_REQUEST", "invalid token_id");
    char err[512] = {0};
    int next = -1, seq = 0;
    if (model_api_.forward(model_handle_, token_id, &next, &seq, err,
                           sizeof(err)) != 0)
      throw rpc_fail("ENGINE_ERROR", std::string("forward failed: ") + err);
    char tokbuf[1024] = {0};
    const std::string next_text =
        model_api_.token_text(model_handle_, next, tokbuf, sizeof(tokbuf)) >= 0
            ? std::string(tokbuf) : std::string();
    const std::string stats = model_stats();
    std::ostringstream o;
    o << "{\"ok\":true,\"mode\":\"forward\",\"token_id\":" << token_id
      << ",\"next_token\":" << next
      << ",\"next_text\":\"" << json_escape(next_text) << "\""
      << ",\"seq_len\":" << seq
      << ",\"expert\":" << section(stats, "expert")
      << ",\"qsa\":" << section(stats, "qsa")
      << ",\"gpu_chain\":" << section(stats, "gpu_chain")
      << ",\"mtp_gpu\":" << section(stats, "mtp_gpu");
    if (runtime_) o << ",\"runtime\":" << runtime_->statsJson();
    o << "}";
    return o.str();
  }

  std::string generate_json(const std::string & payload) {
    std::vector<int> prompt_ids = json_int_array(payload, "ids");
    if (prompt_ids.empty()) {
      const std::string prompt = json_string(payload, "prompt", "");
      if (prompt.empty())
        throw rpc_fail("BAD_REQUEST", "generate needs prompt or ids");
      std::vector<int> ids(16384);
      int n = 0;
      char err[512] = {0};
      const int rc = model_api_.encode(model_handle_, prompt.c_str(), ids.data(),
                                       static_cast<int>(ids.size()), &n, err,
                                       sizeof(err));
      if (rc == -2) {
        ids.resize(static_cast<size_t>(n));
        if (model_api_.encode(model_handle_, prompt.c_str(), ids.data(),
                              static_cast<int>(ids.size()), &n, err,
                              sizeof(err)) != 0)
          throw rpc_fail("ENGINE_ERROR", std::string("encode failed: ") + err);
      } else if (rc != 0) {
        throw rpc_fail("ENGINE_ERROR", std::string("encode failed: ") + err);
      }
      prompt_ids.assign(ids.begin(), ids.begin() + n);
    }
    if (prompt_ids.empty())
      throw rpc_fail("BAD_REQUEST", "empty prompt after tokenization");
    long long max_tokens = json_int(payload, "max_tokens", 16);
    if (max_tokens <= 0) max_tokens = 16;
    if (max_tokens > 8192) max_tokens = 8192;
    long long draft_d = json_int(payload, "mtp", 0);
    if (draft_d <= 0) draft_d = json_int(payload, "draft_d", 0);
    if (draft_d < 0) draft_d = 0;
    if (draft_d > 16) draft_d = 16;
    const long long requested = max_tokens;
    std::vector<int> generated(static_cast<size_t>(max_tokens));
    int out_n = 0, seq = 0;
    double elapsed_ms = 0.0;
    char err[512] = {0};
    si_model_qwen4_mtp_stats_t mtp_st{};
    const int gen_rc = draft_d > 0
        ? model_api_.generate_mtp(model_handle_, prompt_ids.data(),
                                  static_cast<int>(prompt_ids.size()),
                                  static_cast<int>(max_tokens),
                                  static_cast<int>(draft_d), generated.data(),
                                  static_cast<int>(generated.size()), &out_n,
                                  &elapsed_ms, &seq, &mtp_st, err, sizeof(err))
        : model_api_.generate(model_handle_, prompt_ids.data(),
                              static_cast<int>(prompt_ids.size()),
                              static_cast<int>(max_tokens), generated.data(),
                              static_cast<int>(generated.size()), &out_n,
                              &elapsed_ms, &seq, err, sizeof(err));
    if (gen_rc != 0)
      throw rpc_fail("ENGINE_ERROR", std::string("generate failed: ") + err);
    generated.resize(static_cast<size_t>(out_n));
    std::string text;
    for (int id : generated) {
      char tokbuf[1024] = {0};
      if (model_api_.token_text(model_handle_, id, tokbuf, sizeof(tokbuf)) >= 0)
        text += tokbuf;
    }
    const double gen_ms =
        generated.empty() ? 0.0 : elapsed_ms / static_cast<double>(generated.size());
    const std::string stats = model_stats();
    std::ostringstream o;
    o << "{\"ok\":true,\"mode\":\"generate\",\"sampling\":\"greedy\","
      << "\"prompt_ids\":" << ids_to_json(prompt_ids)
      << ",\"ids\":" << ids_to_json(generated)
      << ",\"text\":\"" << json_escape(text) << "\","
      << "\"generated_tokens\":" << generated.size()
      << ",\"requested_max_tokens\":" << requested
      << ",\"seq_len\":" << seq
      << ",\"elapsed_ms\":" << elapsed_ms
      << ",\"ms_per_generated_token\":" << gen_ms;
    if (draft_d > 0) {
      o << ",\"mtp\":{\"enabled\":" << mtp_st.enabled
        << ",\"draft_d\":" << mtp_st.draft_d
        << ",\"rounds\":" << mtp_st.rounds
        << ",\"drafts_proposed\":" << mtp_st.drafts_proposed
        << ",\"drafts_accepted\":" << mtp_st.drafts_accepted
        << ",\"acceptance_rate\":" << mtp_st.acceptance_rate
        << ",\"mtp_forwards\":" << mtp_st.mtp_forwards
        << ",\"target_forwards\":" << mtp_st.target_forwards
        << ",\"seed_forwards\":" << mtp_st.seed_forwards
        << ",\"gpu_enabled\":" << mtp_st.gpu_enabled
        << ",\"mtp_ms\":" << mtp_st.mtp_ms
        << ",\"target_ms\":" << mtp_st.target_ms << "}";
    }
    o << ",\"expert\":" << section(stats, "expert")
      << ",\"qsa\":" << section(stats, "qsa")
      << ",\"gpu_chain\":" << section(stats, "gpu_chain")
      << ",\"mtp_gpu\":" << section(stats, "mtp_gpu");
    if (runtime_) o << ",\"runtime\":" << runtime_->statsJson();
    o << "}";
    return o.str();
  }

  std::string config_;
  bool loaded_ = false;
  std::string model_dir_;
  double load_ms_ = 0.0;
  std::unique_ptr<si::EngineRuntime> runtime_;
  ModelApi model_api_;
  si_model_qwen4_handle_t model_handle_ = nullptr;
  std::mutex mu_;
};

}  // namespace

CLEVIS_PLUGIN_ENTRY(EngineHandler, sdk::PLUGIN_ID, sdk::PLUGIN_VERSION,
                    sdk::INTERFACE_HASH, sdk::STATE_SCHEMA,
                    clevis::plugin::CAP_SYNC)
