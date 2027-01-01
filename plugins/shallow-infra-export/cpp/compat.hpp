// OpenAI / Anthropic compatible request mapping for shallow-infra-export.
// Turns HTTP/RPC request payloads into ChatML prompts and engine `step`
// payloads, and formats engine generation results (or SSE streams) back.
#ifndef SI_EXPORT_COMPAT_HPP
#define SI_EXPORT_COMPAT_HPP

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace si_export {

struct Config {
  std::string listen = "127.0.0.1:18080";
  std::string api_key;
  std::string model = "qwen4-35b-a3b";
  std::string engine_service = "/shallow-infra/engine";
  bool has_model_dir = false;
  std::string model_dir;
  bool has_gpu = false;
  bool gpu = true;
  bool has_threads = false;
  int threads = 0;
  bool has_mtp = false;
  int mtp = 0;
  // Thinking-mode defaults (request fields override these). The export
  // default is non-thinking (reasoning_effort "off") for backward
  // compatibility; set enable_thinking or reasoning_effort in config/env or
  // per request to opt in.
  bool has_enable_thinking = false;
  bool enable_thinking = false;
  bool has_reasoning_effort = false;
  std::string reasoning_effort;
  bool has_preserve_thinking = false;
  bool preserve_thinking = true;
};

// Normalizes reasoning_effort spellings to the Qwen4 template values
// (xhigh/high/low/off). Returns false for unsupported values.
bool normalize_reasoning_effort(const std::string& raw, std::string* out);

struct ApiError : std::runtime_error {
  int status;
  std::string type;
  ApiError(int status_, std::string type_, const std::string& message)
      : std::runtime_error(message), status(status_), type(std::move(type_)) {}
};

using EngineInvoke =
    std::function<std::string(const std::string& method,
                              const std::vector<std::uint8_t>& payload)>;

struct SseOrJson {
  std::string body;
  bool sse = false;
};

// Handlers throw ApiError for invalid requests and propagate RpcFailure from
// the engine callback on engine failures.
SseOrJson handle_chat_completions(const std::string& body, const Config& cfg,
                                  const EngineInvoke& invoke);
SseOrJson handle_completions(const std::string& body, const Config& cfg,
                             const EngineInvoke& invoke);
SseOrJson handle_messages(const std::string& body, const Config& cfg,
                          const EngineInvoke& invoke);
std::string models_json(const Config& cfg);

// Builds the engine step payload for a prompt (merges configured defaults and
// request mtp/draft_d options). Public for tests / reuse.
std::string build_step_payload(const Config& cfg, const std::string& prompt,
                               const std::string& request_json,
                               int max_tokens);

}  // namespace si_export

#endif  // SI_EXPORT_COMPAT_HPP
