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
constexpr int kMaxMaxTokens = 8192;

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

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments;  // canonical JSON object string
};

struct ToolOptions {
  std::vector<std::string> definitions;  // normalized {"type":"function","function":{...}}
  std::vector<std::string> names;
  bool tools_present = false;
  bool enabled = false;
  bool require_call = false;
  std::string forced_name;
  bool parallel_tool_calls = true;
};

struct Message {
  std::string role;
  std::string content;
  std::string reasoning;
  bool content_null = false;
  std::string tool_call_id;
  std::vector<ToolCall> tool_calls;
};

struct ParsedAssistantOutput {
  std::string content;
  std::vector<ToolCall> tool_calls;
};

std::vector<Message> parse_messages(const Json& req, bool anthropic);
std::string build_qwen4_prompt(const ThinkingSettings& th,
                               const std::string& system_text,
                               const std::vector<Message>& messages,
                               const ToolOptions* tools = nullptr,
                               const std::string& extra_system = "");
std::string trim_ws_copy(const std::string& s);

// ---- OpenAI tool calling / request option helpers (compat_tools.cpp) ----
void validate_sampling_params(const Json& req);
std::vector<std::string> parse_stop_sequences(const Json& req,
                                              const char* key);
bool parse_stream_include_usage(const Json& req);
std::string parse_response_format_instruction(const Json& req);
ToolOptions parse_tool_options(const Json& req);
std::string render_tools_prompt_block(const ToolOptions& tools);
std::string render_tool_calls_prompt(const std::vector<ToolCall>& calls);
void parse_tool_calls_field(const Json& item, std::vector<ToolCall>& out,
                            const std::string& at);
void reorder_tool_messages(std::vector<Message>& messages);
ParsedAssistantOutput parse_assistant_tool_calls(const std::string& content);
bool truncate_at_stop(std::string& text,
                      const std::vector<std::string>& stops,
                      std::string* matched);
std::string tool_calls_json(const std::vector<ToolCall>& calls);
std::string tool_calls_delta_json(const std::vector<ToolCall>& calls);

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
                                       const char* finish_reason_json,
                                       int index = 0);
ThinkingFields parse_thinking_request(const Json& req, bool anthropic);

}  // namespace detail
}  // namespace si_export

#endif  // SI_EXPORT_COMPAT_INTERNAL_HPP
