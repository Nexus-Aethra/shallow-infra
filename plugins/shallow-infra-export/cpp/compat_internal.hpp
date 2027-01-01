// Internal helpers shared between compat.cpp (request/prompt/parsing helpers)
// and compat_handlers.cpp (OpenAI/Anthropic response handlers).
#ifndef SI_EXPORT_COMPAT_INTERNAL_HPP
#define SI_EXPORT_COMPAT_INTERNAL_HPP

#include "compat.hpp"
#include "json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace si_export {
namespace detail {

constexpr int kDefaultMaxTokens = 16;
constexpr int kMinMaxTokens = 1;
constexpr int kMaxMaxTokens = 512;

[[noreturn]] void fail(int status, const std::string& type,
                       const std::string& message);

Json parse_body_object(const std::string& body);
Json parse_optional_object(const std::string& text);
std::string resolve_model(const Json& req, const Config& cfg);
int parse_max_tokens(const Json& req, bool allow_completion_alias = false);
bool parse_stream(const Json& req);
void validate_temperature(const Json& req);
void validate_stop_sequences(const Json& req);
void extract_text_content(const Json& content, const std::string& where,
                          std::string& out);
struct ThinkingFields {
  bool has_enable = false;
  bool enable = false;
  bool has_effort = false;
  std::string effort;
  bool has_preserve = false;
  bool preserve = true;
};

struct ThinkingSettings {
  bool enabled = false;
  std::string effort = "off";
  bool preserve_thinking = true;
};

void read_thinking_fields(const Json& obj, ThinkingFields& f,
                          const std::string& where);
ThinkingSettings resolve_thinking(const ThinkingFields& tf, const Config& cfg);

struct Message {
  std::string role;
  std::string content;
  std::string reasoning;
};

std::vector<Message> parse_messages(const Json& req, bool anthropic);
std::string build_qwen4_prompt(const ThinkingSettings& th,
                               const std::string& system_text,
                               const std::vector<Message>& messages);

struct AssistantOutput {
  std::string reasoning;
  std::string content;
};

AssistantOutput split_assistant_output(const std::string& raw,
                                       const ThinkingSettings& th);
std::string make_step_payload(const Config& cfg, const std::string& prompt,
                              const Json& req, int max_tokens);

struct EngineResult {
  std::string text;
  long long prompt_tokens = 0;
  long long completion_tokens = 0;
};

EngineResult call_engine_step(const EngineInvoke& invoke,
                              const std::string& step_payload,
                              const std::string& prompt);
long long unix_now();
std::string make_id(const char* prefix);
std::string sse_data(const std::string& data);
std::string sse_event(const char* event, const std::string& data);
Json usage_json(long long prompt_tokens, long long completion_tokens);
Json anthropic_usage_json(long long input_tokens, long long output_tokens);
std::string chat_chunk_json(const std::string& id, long long created,
                            const std::string& model,
                            const std::string& delta_json,
                            const std::string& finish_reason_json);
std::string text_completion_chunk_json(const std::string& id, long long created,
                                       const std::string& model,
                                       const std::string& text,
                                       const char* finish_reason_json);
ThinkingFields parse_thinking_request(const Json& req, bool anthropic);

}  // namespace detail
}  // namespace si_export

#endif  // SI_EXPORT_COMPAT_INTERNAL_HPP
