// shallow-infra-qwen4-core — pure C++17 Clevis plugin.
//
// This replaces the legacy Rust cdylib plugin.  It embeds the self-developed
// Qwen4-35B-A3B engine (engine/qwen4.cpp, no ggml/llama.cpp) and exposes the
// same 11 RPC methods declared in plugin.clevis over the Clevis in-process
// bincode transport:
//   info state reset begin_step end_step step kv_tentative hip_info
//   nexus_map_attach nexus_map_detach upload_complete
//
// The engine drives its own per-forward expert slot state machine
// (begin_token_experts / end_token_experts inside Qwen4Engine::forward); the
// begin_step/end_step RPCs are compatibility acks and do not double-drive it.
//
// Threading: Clevis may invoke concurrently (manifest concurrency=2); the
// engine is single-threaded, so every call is serialized by a mutex.
//
// The ABI v6 descriptor + bincode runtime is the canonical Clevis C++ plugin
// runtime, vendored verbatim from
// clevis-codegen/templates/clevis_plugin.hpp (HostApi v11-only, Option tags
// encoded as one u8).  Do not hand-edit plugins/common/cpp/clevis_plugin.hpp;
// regenerate it with `clevis sdk generate --lang cpp`.

#include "shallow_infra_qwen4_core.hpp"

#include "../../common/cpp/clevis_plugin.hpp"
#include "engine_runtime.hpp"
#include "gguf.hpp"
#include "qwen4.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace sdk = clevis::sdk::shallow_infra_qwen4_core;

namespace {

// Builds the canonical v11 RpcFailure (the runtime encodes RpcResponse.error
// as Option<RpcError> with a one-byte u8 Some/None tag).
clevis::plugin::RpcFailure rpc_fail(const std::string& code,
                                   const std::string& message) {
  return clevis::plugin::RpcFailure(
      clevis::plugin::RpcError(code, message));
}

constexpr const char* kDefaultModelDir =
    "/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL";

// ---------------------------------------------------------------------------
// Minimal JSON helpers (payloads are small JSON objects; no external dep).
// ---------------------------------------------------------------------------

std::string json_escape(const std::string& s) {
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
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

// Find `"key"` then ':' and return the raw substring up to the next ','/'}'
// for scalars; for strings return the unescaped value.
std::string json_raw_value(const std::string& j, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  size_t k = j.find(needle);
  if (k == std::string::npos) return {};
  size_t p = k + needle.size();
  while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' ||
                          j[p] == '\r' || j[p] == ':'))
    ++p;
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
          case '/': out.push_back('/'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return out;
  }
  size_t q = p;
  while (q < j.size() && j[q] != ',' && j[q] != '}' && j[q] != ']') ++q;
  return j.substr(p, q - p);
}

bool json_has(const std::string& j, const std::string& key) {
  return j.find("\"" + key + "\"") != std::string::npos;
}

std::string json_string(const std::string& j, const std::string& key,
                        const std::string& fallback) {
  if (!json_has(j, key)) return fallback;
  std::string v = json_raw_value(j, key);
  return v.empty() ? fallback : v;
}

long long json_int(const std::string& j, const std::string& key,
                   long long fallback) {
  if (!json_has(j, key)) return fallback;
  const std::string raw = json_raw_value(j, key);
  if (raw.empty()) return fallback;
  try {
    size_t pos = 0;
    long long v = std::stoll(raw, &pos, 10);
    return v;
  } catch (...) {
    return fallback;
  }
}

bool json_bool(const std::string& j, const std::string& key, bool fallback) {
  if (!json_has(j, key)) return fallback;
  const std::string raw = json_raw_value(j, key);
  if (raw == "true") return true;
  if (raw == "false") return false;
  try {
    return std::stoll(raw) != 0;
  } catch (...) {
    return fallback;
  }
}

std::vector<int> json_int_array(const std::string& j, const std::string& key) {
  std::vector<int> out;
  if (!json_has(j, key)) return out;
  size_t k = j.find("\"" + key + "\"");
  size_t lb = j.find('[', k);
  if (lb == std::string::npos) return out;
  size_t rb = j.find(']', lb);
  if (rb == std::string::npos) return out;
  std::string body = j.substr(lb + 1, rb - lb - 1);
  size_t p = 0;
  while (p < body.size()) {
    while (p < body.size() && (body[p] == ',' || body[p] == ' ')) ++p;
    if (p >= body.size()) break;
    try {
      size_t used = 0;
      int v = std::stoi(body.substr(p), &used, 10);
      out.push_back(v);
      p += used;
    } catch (...) {
      break;
    }
  }
  return out;
}

std::string ids_to_json(const std::vector<int>& ids) {
  std::string out = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(ids[i]);
  }
  out += "]";
  return out;
}

std::vector<std::string> discover_shards(const std::string& model_dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(model_dir, ec))
    throw std::runtime_error("model-dir is not a directory: " + model_dir);
  std::vector<std::string> files;
  for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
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
    for (const std::string& path : files) {
      if (path.size() >= suffix.size() &&
          path.compare(path.size() - suffix.size(), suffix.size(), suffix) ==
              0) {
        shards.push_back(path);
        found = true;
        break;
      }
    }
    if (!found)
      throw std::runtime_error("missing GGUF shard *" + suffix + " in " +
                               model_dir);
  }
  return shards;
}

int argmax_logits(const std::vector<float>& v) {
  int best = 0;
  for (int i = 1; i < static_cast<int>(v.size()); ++i)
    if (v[static_cast<size_t>(i)] > v[static_cast<size_t>(best)]) best = i;
  return best;
}

}  // namespace

class Qwen4CoreHandler final : public clevis::plugin::Plugin {
 public:
  // Constructed by the canonical CLEVIS_PLUGIN_ENTRY macro.
  Qwen4CoreHandler(clevis::plugin::HostContext host,
                   const std::vector<uint8_t>& config)
      : clevis::plugin::Plugin(std::move(host)),
        config_(config.begin(), config.end()) {}

  std::vector<uint8_t> handle(const std::string& service,
                              const std::string& method,
                              const std::vector<uint8_t>& payload) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (service != sdk::PROVIDE_SHALLOW_INFRA_QWEN4_CORE_PATH)
      throw rpc_fail("NOT_FOUND", "unknown service path: " + service);

    const std::string text(payload.begin(), payload.end());

    if (method == "info") return json_bytes(info_json());
    if (method == "hip_info") return json_bytes(hip_info_json());
    if (method == "state") return json_bytes(state_json());
    if (method == "reset") {
      ensure_loaded(text);
      engine_->reset();
      return json_bytes("{\"ok\":true,\"seq_len\":0,\"reset\":true}");
    }
    if (method == "begin_step") {
      ensure_loaded(text);
      return json_bytes("{\"ok\":true,\"step\":\"begin\",\"seq_len\":" +
                        std::to_string(engine_->seq_len()) +
                        ",\"scheduling\":\"engine-internal-per-forward\","
                        "\"note\":\"begin_step is a compatibility ack; the "
                        "expert slot state machine is driven inside forward()\"}");
    }
    if (method == "end_step") {
      ensure_loaded(text);
      return json_bytes("{\"ok\":true,\"step\":\"end\",\"seq_len\":" +
                        std::to_string(engine_->seq_len()) +
                        ",\"expert\":" + engine_->expert_stats_json() +
                        ",\"qsa\":" + engine_->qsa_stats_json() + "}");
    }
    if (method == "step") return json_bytes(step_json(text));
    if (method == "kv_tentative") return json_bytes(kv_json());
    if (method == "nexus_map_attach") return json_bytes(nexus_attach_json(text));
    if (method == "nexus_map_detach") return json_bytes(nexus_detach_json());
    if (method == "upload_complete") return json_bytes(upload_complete_json(text));

    throw rpc_fail("NOT_FOUND",
                           "unknown qwen4-core method: " + method);
  }

 private:
  static std::vector<uint8_t> json_bytes(const std::string& s) {
    return std::vector<uint8_t>(s.begin(), s.end());
  }

  // -------------------------------------------------------------------------
  // Lazy engine lifecycle
  // -------------------------------------------------------------------------
  void ensure_loaded(const std::string& payload) {
    if (engine_) return;

    std::string cfg = config_;
    std::string cfg_model;
    long long cfg_threads = 0;
    bool cfg_gpu = true;
    if (!cfg.empty() && cfg.front() == '{') {
      cfg_model = json_string(cfg, "model_dir", "");
      cfg_threads = json_int(cfg, "threads", 0);
      if (json_has(cfg, "gpu")) cfg_gpu = json_bool(cfg, "gpu", true);
    }

    std::string model_dir = json_string(payload, "model_dir", "");
    if (model_dir.empty()) model_dir = cfg_model;
    if (model_dir.empty()) {
      if (const char* e = std::getenv("SHALLOW_INFRA_MODEL_DIR")) model_dir = e;
    }
    if (model_dir.empty()) model_dir = kDefaultModelDir;

    int threads = static_cast<int>(json_int(payload, "threads", cfg_threads));
    if (threads <= 0) {
      if (const char* e = std::getenv("SI_THREADS")) threads = std::atoi(e);
    }
    if (threads <= 0) threads = 10;

    bool use_gpu = cfg_gpu;
    if (json_has(payload, "gpu")) use_gpu = json_bool(payload, "gpu", use_gpu);
    if (const char* e = std::getenv("SI_Q4CORE_GPU"))
      use_gpu = (std::string(e) != "0" && std::string(e) != "false");

    model_dir_ = model_dir;
    const auto t0 = std::chrono::steady_clock::now();
    shards_ = discover_shards(model_dir);
    model_ = std::make_unique<si::GgufModel>(shards_);
    tok_ = std::make_unique<si::Tokenizer>(*model_);

    if (use_gpu) {
      const std::string spec_path =
          si::EngineRuntime::resolveSpecPath(model_dir, "", model_.get());
      si::ModelSpec spec;
      std::string spec_err;
      if (spec_path.empty() || !si::EngineRuntime::loadSpecFile(spec_path, spec, &spec_err)) {
        throw std::runtime_error("failed to load GPU ModelSpec: " + spec_err);
      }
      si::EngineRuntimeOptions ropts;
      ropts.spec_path = spec_path;
      ropts.static_weights_bytes = si::EngineRuntime::scanStaticWeightBytes(*model_, &spec);
      si::EngineRuntime::scanExpertQuantTypes(
          *model_, spec.n_layers, &ropts.expert_w_type,
          &ropts.expert_down_w_type, &ropts.expert_gate_types_by_layer,
          &ropts.expert_down_types_by_layer);
      if (ropts.expert_w_type > 0 && ropts.expert_down_w_type == 0)
        ropts.expert_down_w_type = ropts.expert_w_type;
      ropts.verbose = false;
      runtime_ = std::make_unique<si::EngineRuntime>();
      std::string runtime_err;
      if (!runtime_->initialize(spec, ropts, &runtime_err)) {
        throw std::runtime_error("EngineRuntime init failed: " + runtime_err);
      }
    }

    engine_ = std::make_unique<si::Qwen4Engine>(
        *model_, *tok_, threads, /*verbose=*/false, use_gpu,
        use_gpu ? runtime_.get() : nullptr);
    load_ms_ = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
    loaded_ = true;
  }

  // -------------------------------------------------------------------------
  // RPC payloads
  // -------------------------------------------------------------------------
  std::string info_json() const {
    std::ostringstream o;
    o << "{\"ok\":true,\"plugin\":\"" << sdk::PLUGIN_ID
      << "\",\"version\":\"" << sdk::PLUGIN_VERSION
      << "\",\"interface_hash\":\"0x" << std::hex << sdk::INTERFACE_HASH
      << std::dec << "\",\"engine\":\"shallow-infra-self-qwen4exp\","
      << "\"ggml_linked\":false,\"loaded\":" << (loaded_ ? "true" : "false")
      << ",\"default_model_dir\":\"" << json_escape(kDefaultModelDir) << "\","
      << "\"methods\":[\"info\",\"state\",\"reset\",\"begin_step\",\"end_step\","
         "\"step\",\"kv_tentative\",\"hip_info\",\"nexus_map_attach\","
         "\"nexus_map_detach\",\"upload_complete\"],"
      << "\"sampling\":\"greedy (temp>0 falls back to greedy in this build)\","
      << "\"scheduling\":\"engine-internal per-forward expert state machine\","
      << "\"note\":\"C++ replacement for the legacy Rust qwen4-core plugin; "
         "params/slot/KV/GDN semantics ported; NexusDB shm map tier not wired\"}";
    return o.str();
  }

  std::string hip_info_json() {
    // Device discovery/query goes through the frozen memory C ABI.  The plugin
    // remains a host-side control-plane translation unit.
    return "{\"ok\":true,\"device\":0," +
           si::EngineRuntime::backendInfoJson() +
           ",\"engine_loaded\":" + (loaded_ ? "true" : "false") + "}";
  }

  std::string state_json() {
    if (!loaded_)
      return "{\"ok\":true,\"loaded\":false,\"seq_len\":0,"
             "\"note\":\"call begin_step or step to load the engine\"}";
    std::string js = "{\"ok\":true,\"loaded\":true,\"model_dir\":\"" +
           json_escape(model_dir_) + "\",\"seq_len\":" +
           std::to_string(engine_->seq_len()) +
           ",\"load_ms\":" + std::to_string(load_ms_) +
           ",\"expert\":" + engine_->expert_stats_json() +
           ",\"qsa\":" + engine_->qsa_stats_json();
    if (runtime_) js += ",\"runtime\":" + runtime_->statsJson();
    js += "}";
    return js;
  }

  std::string kv_json() {
    const int seq = loaded_ ? engine_->seq_len() : 0;
    int trunk_layers = 0, mtp_layers = 0, qsa_layers = 0;
    std::string layout_note =
        "in-engine per-layer KV cache + GDN conv/ssm state + QSA indexer key cache";
    if (runtime_) {
      const auto& spec = runtime_->spec();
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
           "\"note\":\"KV/GDN/SSM/PLE state is resident in the engine process "
           "in this build; the Rust plugin's NexusDB shared-memory map "
           "attachment is not yet wired to the self-engine\"}";
  }

  std::string nexus_attach_json(const std::string& payload) {
    const std::string path = json_string(payload, "path", "");
    return "{\"ok\":false,\"code\":\"NOT_SUPPORTED\",\"implemented\":false,"
           "\"attached\":false,\"requested_path\":\"" + json_escape(path) +
           "\",\"mode\":\"in_engine_memory\","
           "\"note\":\"C++ self-engine keeps KV/SSM/PLE in process; NexusDB "
           "mmap/shared-memory map attach is not wired in this build. "
           "Compatibility RPC preserved; no state is mapped.\"}";
  }

  std::string nexus_detach_json() {
    return "{\"ok\":true,\"detached\":false,\"attached\":false,"
           "\"implemented\":false,\"mode\":\"in_engine_memory\","
           "\"note\":\"nothing was attached; detach is an idempotent ack\"}";
  }

  std::string upload_complete_json(const std::string& payload) {
    const long long event = json_int(payload, "event", -1);
    return "{\"ok\":true,\"accepted\":true,\"external_event\":" +
           std::to_string(event) +
           ",\"external_events\":false,"
           "\"note\":\"expert prefetch copies are driven by the engine's "
           "internal copy-stream/events and completed automatically; no "
           "external upload event registry exists in the consolidated plugin\"}";
  }

  std::string step_json(const std::string& payload) {
    ensure_loaded(payload);

    // Generation mode: prompt (or ids) + optional max_tokens.
    const bool want_generate =
        json_has(payload, "prompt") || json_has(payload, "max_tokens") ||
        json_has(payload, "ids") || json_bool(payload, "generate", false);
    if (want_generate) return generate_json(payload);

    // Single-token forward mode.
    if (!json_has(payload, "token_id"))
      throw rpc_fail("BAD_REQUEST",
                            "step requires token_id, or prompt/ids for generation");
    const int token_id = static_cast<int>(json_int(payload, "token_id", -1));
    if (token_id < 0) throw rpc_fail("BAD_REQUEST", "invalid token_id");
    const std::vector<float>& logits = engine_->forward(token_id);
    const int next = argmax_logits(logits);
    std::ostringstream o;
    o << "{\"ok\":true,\"mode\":\"forward\",\"token_id\":" << token_id
      << ",\"next_token\":" << next
      << ",\"next_text\":\"" << json_escape(tok_->token_text(next)) << "\""
      << ",\"seq_len\":" << engine_->seq_len()
      << ",\"expert\":" << engine_->expert_stats_json()
      << ",\"qsa\":" << engine_->qsa_stats_json()
      << ",\"gpu_chain\":" << engine_->gpu_chain_stats_json();
    if (runtime_) o << ",\"runtime\":" << runtime_->statsJson();
    o << "}";
    return o.str();
  }

  std::string generate_json(const std::string& payload) {
    std::vector<int> prompt_ids = json_int_array(payload, "ids");
    if (prompt_ids.empty()) {
      const std::string prompt = json_string(payload, "prompt", "");
      if (prompt.empty())
        throw rpc_fail("BAD_REQUEST", "generate needs prompt or ids");
      prompt_ids = tok_->encode(prompt);
    }
    if (prompt_ids.empty())
      throw rpc_fail("BAD_REQUEST", "empty prompt after tokenization");

    long long max_tokens = json_int(payload, "max_tokens", 16);
    if (max_tokens <= 0) max_tokens = 16;
    if (max_tokens > 512) max_tokens = 512;  // bound for RPC calls
    const long long requested = max_tokens;

    const auto t0 = std::chrono::steady_clock::now();
    // A generate request carries a full prompt and performs its own prefill,
    // so it is self-contained: clear any prior KV/SSM/QSA state first.  Use
    // single-token `step` (token_id) for stateful incremental continuation.
    engine_->reset();
    const std::vector<float>* last_logits = nullptr;
    for (int id : prompt_ids) last_logits = &engine_->forward(id);

    std::vector<int> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    for (long long step = 0; step < max_tokens; ++step) {
      const int next = argmax_logits(*last_logits);
      if (next == tok_->eos_id()) break;
      generated.push_back(next);
      if (step + 1 < max_tokens) last_logits = &engine_->forward(next);
    }
    const auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    const double gen_ms = generated.empty()
                              ? 0.0
                              : ms / static_cast<double>(generated.size());

    std::string text;
    for (int id : generated) text += tok_->token_text(id);

    std::ostringstream o;
    o << "{\"ok\":true,\"mode\":\"generate\",\"sampling\":\"greedy\","
      << "\"prompt_ids\":" << ids_to_json(prompt_ids)
      << ",\"ids\":" << ids_to_json(generated)
      << ",\"text\":\"" << json_escape(text) << "\","
      << "\"generated_tokens\":" << generated.size()
      << ",\"requested_max_tokens\":" << requested
      << ",\"seq_len\":" << engine_->seq_len()
      << ",\"elapsed_ms\":" << ms
      << ",\"ms_per_generated_token\":" << gen_ms
      << ",\"expert\":" << engine_->expert_stats_json()
      << ",\"qsa\":" << engine_->qsa_stats_json()
      << ",\"gpu_chain\":" << engine_->gpu_chain_stats_json();
    if (runtime_) o << ",\"runtime\":" << runtime_->statsJson();
    o << "}";
    return o.str();
  }

  std::string config_;
  bool loaded_ = false;
  std::string model_dir_;
  double load_ms_ = 0.0;
  std::vector<std::string> shards_;
  // Declared before model/tokenizer/engine so those objects are destroyed
  // before the VramManager/GpuHandle owned by the runtime.
  std::unique_ptr<si::EngineRuntime> runtime_;
  std::unique_ptr<si::GgufModel> model_;
  std::unique_ptr<si::Tokenizer> tok_;
  std::unique_ptr<si::Qwen4Engine> engine_;
  std::mutex mu_;
};

CLEVIS_PLUGIN_ENTRY(Qwen4CoreHandler, sdk::PLUGIN_ID, sdk::PLUGIN_VERSION,
                    sdk::INTERFACE_HASH, sdk::STATE_SCHEMA,
                    clevis::plugin::CAP_SYNC)
