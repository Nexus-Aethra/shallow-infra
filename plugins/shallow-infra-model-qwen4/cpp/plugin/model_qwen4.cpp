// Qwen4 model plugin implementation (pure C ABI over Qwen4Engine).
#include "plugin/model_qwen4_api.h"

#include "runtime/engine_runtime.hpp"
#include "model/gguf.hpp"
#include "core/qwen4.hpp"
#include "core/qwen4_tuning.hpp"
#include "model/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

constexpr const char * kModelName = "Qwen4-35B-A3B";
constexpr const char * kDefaultModelDir =
    "/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL";

void set_err(char * err, size_t cap, const std::string & msg) {
  if (!err || cap == 0) return;
  std::snprintf(err, cap, "%s", msg.c_str());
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

int argmax_logits(const std::vector<float> & v) {
  int best = 0;
  for (int i = 1; i < static_cast<int>(v.size()); ++i)
    if (v[static_cast<size_t>(i)] > v[static_cast<size_t>(best)]) best = i;
  return best;
}

struct ModelCtx {
  std::vector<std::string> shards;
  // Member destruction is reverse declaration order: engine (declared last)
  // is destroyed first, while model/tokenizer are still alive.
  std::unique_ptr<si::GgufModel> model;
  std::unique_ptr<si::Tokenizer> tok;
  std::unique_ptr<si::Qwen4Engine> engine;
  std::string model_dir;
  double load_ms = 0.0;
};

std::string descriptor_json() {
  std::ostringstream o;
  o << "{\"ok\":true,\"model\":\"" << kModelName << "\","
    << "\"architecture\":\"qwen4exp\",\"self_implemented\":true,"
    << "\"ggml_linked\":false,"
    << "\"scope\":\"model implementation/layer graph/state layout/quant layout\","
    << "\"owner_constraints\":{\"creates_engine_runtime\":false,"
    << "\"creates_vram_manager\":false,\"owns_device_memory\":false},"
    << "\"layer_kinds\":[\"linear_attention_gdn\",\"full_attention_qsa\"],"
    << "\"state_layout\":[\"gdn_state\",\"gdn_conv_hist\",\"qsa_kv_cache\","
    << "\"qsa_indexer_raw_cache\",\"ple_table\",\"mtp_state\"],"
    << "\"quant_layout\":\"GGUF Q4_K/Q5_K/Q6_K/Q8_0 block-aligned rows\","
    << "\"default_model_dir\":\"" << kDefaultModelDir << "\"}";
  return o.str();
}

}  // namespace

extern "C" uint32_t si_model_qwen4_abi_version(void) {
  return SI_MODEL_QWEN4_ABI_VERSION;
}

extern "C" const char * si_model_qwen4_descriptor_json(void) {
  static const std::string kDesc = descriptor_json();
  return kDesc.c_str();
}

extern "C" int si_model_qwen4_create(
    void * engine_runtime, const char * model_dir, int threads, int use_gpu,
    si_model_qwen4_handle_t * out_handle, char * err, size_t err_cap) {
  if (!out_handle) {
    set_err(err, err_cap, "out_handle is null");
    return -1;
  }
  *out_handle = nullptr;
  try {
    std::string dir = (model_dir && *model_dir) ? model_dir : kDefaultModelDir;
    auto ctx = std::make_unique<ModelCtx>();
    ctx->model_dir = dir;
    const auto t0 = std::chrono::steady_clock::now();
    ctx->shards = discover_shards(dir);
    ctx->model = std::make_unique<si::GgufModel>(ctx->shards);
    ctx->tok = std::make_unique<si::Tokenizer>(*ctx->model);
    ctx->engine = std::make_unique<si::Qwen4Engine>(
        *ctx->model, *ctx->tok, threads > 0 ? threads : 10, /*verbose=*/false,
        use_gpu != 0, static_cast<si::EngineRuntime *>(engine_runtime));
    // Preload the MTP GPU draft tier during model init when GPU MTP is enabled
    // (no-op for CPU/auto-AB modes); keeps first-token latency predictable.
    ctx->engine->mtp_preinit();
    ctx->load_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
    *out_handle = static_cast<si_model_qwen4_handle_t>(ctx.release());
    return 0;
  } catch (const std::exception & e) {
    set_err(err, err_cap, e.what());
    return -1;
  } catch (...) {
    set_err(err, err_cap, "unknown exception in si_model_qwen4_create");
    return -1;
  }
}

extern "C" void si_model_qwen4_destroy(si_model_qwen4_handle_t h) {
  try {
    delete static_cast<ModelCtx *>(h);
  } catch (...) {
    // C ABI must not throw across the boundary.
  }
}

extern "C" int si_model_qwen4_reset(si_model_qwen4_handle_t h, char * err,
                                    size_t err_cap) {
  if (!h) { set_err(err, err_cap, "null model handle"); return -1; }
  try {
    static_cast<ModelCtx *>(h)->engine->reset();
    return 0;
  } catch (const std::exception & e) {
    set_err(err, err_cap, e.what());
    return -1;
  } catch (...) {
    set_err(err, err_cap, "unknown exception in si_model_qwen4_reset");
    return -1;
  }
}

extern "C" int si_model_qwen4_seq_len(si_model_qwen4_handle_t h) {
  if (!h) return -1;
  try { return static_cast<ModelCtx *>(h)->engine->seq_len(); } catch (...) { return -1; }
}

extern "C" int si_model_qwen4_eos_id(si_model_qwen4_handle_t h) {
  if (!h) return -1;
  try { return static_cast<ModelCtx *>(h)->tok->eos_id(); } catch (...) { return -1; }
}

extern "C" double si_model_qwen4_load_ms(si_model_qwen4_handle_t h) {
  if (!h) return 0.0;
  return static_cast<ModelCtx *>(h)->load_ms;
}

extern "C" int si_model_qwen4_forward(
    si_model_qwen4_handle_t h, int token_id, int * out_next_token,
    int * out_seq_len, char * err, size_t err_cap) {
  if (!h || token_id < 0) {
    set_err(err, err_cap, "invalid handle or token_id");
    return -1;
  }
  try {
    auto * ctx = static_cast<ModelCtx *>(h);
    const std::vector<float> & logits = ctx->engine->forward(token_id);
    if (out_next_token) *out_next_token = argmax_logits(logits);
    if (out_seq_len) *out_seq_len = ctx->engine->seq_len();
    return 0;
  } catch (const std::exception & e) {
    set_err(err, err_cap, e.what());
    return -1;
  } catch (...) {
    set_err(err, err_cap, "unknown exception in si_model_qwen4_forward");
    return -1;
  }
}

extern "C" int si_model_qwen4_encode(
    si_model_qwen4_handle_t h, const char * text, int * out_ids, int cap,
    int * out_n, char * err, size_t err_cap) {
  if (!h || !text || !out_n) {
    set_err(err, err_cap, "invalid encode argument");
    return -1;
  }
  try {
    auto * ctx = static_cast<ModelCtx *>(h);
    const std::vector<int> ids = ctx->tok->encode(text);
    *out_n = static_cast<int>(ids.size());
    if (!out_ids || cap < static_cast<int>(ids.size())) {
      set_err(err, err_cap, "output token buffer too small");
      return -2;
    }
    std::copy(ids.begin(), ids.end(), out_ids);
    return 0;
  } catch (const std::exception & e) {
    set_err(err, err_cap, e.what());
    return -1;
  } catch (...) {
    set_err(err, err_cap, "unknown exception in si_model_qwen4_encode");
    return -1;
  }
}

extern "C" int si_model_qwen4_token_text(
    si_model_qwen4_handle_t h, int token_id, char * out, size_t cap) {
  if (!h || !out || cap == 0) return -1;
  try {
    const std::string text =
        static_cast<ModelCtx *>(h)->tok->token_text(token_id);
    if (text.size() + 1 > cap) {
      out[0] = '\0';
      return -2;
    }
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = '\0';
    return static_cast<int>(text.size());
  } catch (...) {
    out[0] = '\0';
    return -1;
  }
}

extern "C" int si_model_qwen4_generate(
    si_model_qwen4_handle_t h, const int * prompt_ids, int n_prompt,
    int max_tokens, int * out_ids, int out_cap, int * out_n,
    double * elapsed_ms, int * out_seq_len, char * err, size_t err_cap) {
  if (!h || !prompt_ids || n_prompt <= 0 || max_tokens <= 0 || !out_ids ||
      !out_n) {
    set_err(err, err_cap, "invalid generate argument");
    return -1;
  }
  if (max_tokens > out_cap) max_tokens = out_cap;
  if (max_tokens > 8192) max_tokens = 8192;
  try {
    auto * ctx = static_cast<ModelCtx *>(h);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> prompt(prompt_ids, prompt_ids + n_prompt);
    ctx->engine->prepare_request(prompt, /*for_mtp=*/false);
    const std::vector<float> * last_logits = nullptr;
    const int prefill_done = ctx->engine->prefill_batch(prompt);
    for (int i = prefill_done; i < n_prompt; ++i)
      last_logits = &ctx->engine->forward(prompt_ids[i]);
    if (const char * ldump = std::getenv("SI_PREFILL_LOGITS_DUMP")) {
      if (ldump[0] && last_logits && !last_logits->empty()) {
        FILE * lf = std::fopen(ldump, "wb");
        if (lf) {
          std::fwrite(last_logits->data(), sizeof(float), last_logits->size(), lf);
          std::fclose(lf);
        }
      }
    }
    int count = 0;
    const int eos = ctx->tok->eos_id();
    for (int step = 0; step < max_tokens; ++step) {
      const int next = argmax_logits(*last_logits);
      if (next == eos) break;
      out_ids[count++] = next;
      if (step + 1 < max_tokens) last_logits = &ctx->engine->forward(next);
    }
    *out_n = count;
    if (elapsed_ms) {
      *elapsed_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    }
    if (out_seq_len) *out_seq_len = ctx->engine->seq_len();
    return 0;
  } catch (const std::exception & e) {
    set_err(err, err_cap, e.what());
    return -1;
  } catch (...) {
    set_err(err, err_cap, "unknown exception in si_model_qwen4_generate");
    return -1;
  }
}

extern "C" int si_model_qwen4_generate_mtp(
    si_model_qwen4_handle_t h, const int * prompt_ids, int n_prompt,
    int max_tokens, int draft_d, int * out_ids, int out_cap, int * out_n,
    double * elapsed_ms, int * out_seq_len,
    si_model_qwen4_mtp_stats_t * out_stats, char * err, size_t err_cap) {
  if (!h || !prompt_ids || n_prompt <= 0 || max_tokens <= 0 || !out_ids ||
      !out_n || draft_d <= 0) {
    set_err(err, err_cap, "invalid generate_mtp argument");
    return -1;
  }
  if (max_tokens > out_cap) max_tokens = out_cap;
  if (max_tokens > 8192) max_tokens = 8192;
  if (draft_d > 16) draft_d = 16;
  try {
    auto * ctx = static_cast<ModelCtx *>(h);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> prompt(prompt_ids, prompt_ids + n_prompt);
    ctx->engine->prepare_request(prompt, /*for_mtp=*/true);
    si::MtpStats st{};
    std::vector<int> generated =
        ctx->engine->generate_greedy_mtp(prompt, max_tokens, draft_d, &st);
    const int count = std::min<int>(static_cast<int>(generated.size()), max_tokens);
    for (int i = 0; i < count; ++i) out_ids[i] = generated[static_cast<size_t>(i)];
    *out_n = count;
    if (elapsed_ms) {
      *elapsed_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    }
    if (out_seq_len) *out_seq_len = ctx->engine->seq_len();
    if (out_stats) {
      out_stats->enabled = st.enabled;
      out_stats->draft_d = st.draft_d;
      out_stats->rounds = st.rounds;
      out_stats->drafts_proposed = static_cast<int>(st.drafts_proposed);
      out_stats->drafts_accepted = static_cast<int>(st.drafts_accepted);
      out_stats->mtp_forwards = static_cast<int>(st.mtp_forwards);
      out_stats->target_forwards = static_cast<int>(st.target_forwards);
      out_stats->seed_forwards = static_cast<int>(st.seed_forwards);
      out_stats->gpu_enabled = st.gpu_enabled;
      out_stats->acceptance_rate = st.acceptance_rate;
      out_stats->mtp_ms = st.mtp_ms;
      out_stats->target_ms = st.target_ms;
    }
    return 0;
  } catch (const std::exception & e) {
    set_err(err, err_cap, e.what());
    return -1;
  } catch (...) {
    set_err(err, err_cap, "unknown exception in si_model_qwen4_generate_mtp");
    return -1;
  }
}

namespace {

void write_config_struct(si_model_qwen4_config_t * out,
                         const si::Qwen4TuningConfig & t) {
  std::memset(out, 0, sizeof(*out));
  out->struct_size = static_cast<uint32_t>(sizeof(*out));
  out->version = SI_MODEL_QWEN4_CONFIG_VERSION;
  out->mtp_verify_share_experts = t.verify_share_experts;
  out->mtp_verify_cell_reuse = t.verify_cell_reuse;
  out->mtp_seed_f16 = t.seed_f16;
  out->mtp_seed_bf16 = t.seed_bf16;
  out->mtp_seed_threads = t.seed_threads;
}

}  // namespace

extern "C" int si_model_qwen4_config_defaults(si_model_qwen4_config_t * out) {
  if (!out) return -1;
  try {
    write_config_struct(out, si::qwen4_tuning_defaults());
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" int si_model_qwen4_config_get(si_model_qwen4_config_t * out) {
  if (!out) return -1;
  try {
    write_config_struct(out, si::qwen4_tuning_get());
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" int si_model_qwen4_config_set(
    const si_model_qwen4_config_t * cfg, char * err, size_t err_cap) {
  if (!cfg) {
    set_err(err, err_cap, "config is null");
    return -1;
  }
  const uint32_t struct_size =
      cfg->struct_size ? cfg->struct_size
                       : static_cast<uint32_t>(sizeof(*cfg));
  const uint32_t base_size = static_cast<uint32_t>(
      offsetof(si_model_qwen4_config_t, reserved));
  if (struct_size < base_size) {
    set_err(err, err_cap, "config struct_size too small");
    return -1;
  }
  if (cfg->version != 0 && cfg->version != SI_MODEL_QWEN4_CONFIG_VERSION) {
    set_err(err, err_cap, "unsupported config version");
    return -1;
  }
  const int32_t flags[] = {cfg->mtp_verify_share_experts,
                           cfg->mtp_verify_cell_reuse, cfg->mtp_seed_f16,
                           cfg->mtp_seed_bf16};
  for (int32_t v : flags) {
    if (v != 0 && v != 1) {
      set_err(err, err_cap, "boolean config fields must be 0 or 1");
      return -1;
    }
  }
  if (cfg->mtp_seed_threads < 0 || cfg->mtp_seed_threads > 64) {
    set_err(err, err_cap, "mtp_seed_threads must be in 0..64");
    return -1;
  }
  si::Qwen4TuningConfig t;
  t.verify_share_experts = cfg->mtp_verify_share_experts;
  t.verify_cell_reuse = cfg->mtp_verify_cell_reuse;
  t.seed_f16 = cfg->mtp_seed_f16;
  t.seed_bf16 = cfg->mtp_seed_bf16;
  t.seed_threads = cfg->mtp_seed_threads == 0 ? 8 : cfg->mtp_seed_threads;
  si::qwen4_tuning_set(t);
  return 0;
}

extern "C" int si_model_qwen4_stats_json(
    si_model_qwen4_handle_t h, char * out, size_t cap) {
  if (!h || !out || cap == 0) return -1;
  try {
    auto * ctx = static_cast<ModelCtx *>(h);
    std::ostringstream o;
    o << "{\"expert\":" << ctx->engine->expert_stats_json()
      << ",\"qsa\":" << ctx->engine->qsa_stats_json()
      << ",\"gpu_chain\":" << ctx->engine->gpu_chain_stats_json()
      << ",\"mtp_gpu\":" << ctx->engine->mtp_gpu_stats_json() << "}";
    const std::string s = o.str();
    if (s.size() + 1 > cap) {
      return static_cast<int>(s.size() + 1);
    }
    std::memcpy(out, s.data(), s.size());
    out[s.size()] = '\0';
    return static_cast<int>(s.size());
  } catch (...) {
    return -1;
  }
}
