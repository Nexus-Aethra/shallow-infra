#include "compat.hpp"
#include "compat_internal.hpp"

#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace si_export {

namespace detail {

[[noreturn]] void fail(int status, const std::string& type,
                       const std::string& message) {
  throw ApiError(status, type, message);
}

Json parse_body_object(const std::string& body) {
  Json root;
  std::string err;
  if (!json_parse(body, root, &err)) {
    fail(400, "invalid_request_error", "invalid JSON body: " + err);
  }
  if (!root.is_object()) {
    fail(400, "invalid_request_error", "request body must be a JSON object");
  }
  return root;
}

Json parse_optional_object(const std::string& text) {
  if (text.empty()) return Json::object();
  return parse_body_object(text);
}

std::string resolve_model(const Json& req, const Config& cfg) {
  if (req.has("model")) {
    const Json* model = req.find("model");
    if (!model->is_string()) {
      fail(400, "invalid_request_error", "'model' must be a string");
    }
    if (!model->string_value.empty()) return model->string_value;
  }
  return cfg.model;
}

int parse_max_tokens(const Json& req, bool allow_completion_alias) {
  const char* key = "max_tokens";
  if (!req.has(key)) {
    if (!allow_completion_alias || !req.has("max_completion_tokens")) {
      return kDefaultMaxTokens;
    }
    key = "max_completion_tokens";
  }
  const Json* v = req.find(key);
  if (!v->is_number()) {
    fail(400, "invalid_request_error",
         std::string("'") + key + "' must be a number");
  }
  long long value = v->as_int(kDefaultMaxTokens);
  if (value < kMinMaxTokens) value = kMinMaxTokens;
  if (value > kMaxMaxTokens) value = kMaxMaxTokens;
  return static_cast<int>(value);
}

bool parse_stream(const Json& req) {
  if (!req.has("stream")) return false;
  const Json* v = req.find("stream");
  if (!v->is_bool()) {
    fail(400, "invalid_request_error", "'stream' must be a boolean");
  }
  return v->bool_value;
}

void validate_temperature(const Json& req) {
  if (!req.has("temperature")) return;
  if (!req.find("temperature")->is_number()) {
    fail(400, "invalid_request_error", "'temperature' must be a number");
  }
}

void validate_stop_sequences(const Json& req) {
  if (!req.has("stop_sequences")) return;
  const Json* v = req.find("stop_sequences");
  if (!v->is_array()) {
    fail(400, "invalid_request_error", "'stop_sequences' must be an array");
  }
  for (const Json& item : v->array_value) {
    if (!item.is_string()) {
      fail(400, "invalid_request_error",
           "'stop_sequences' entries must be strings");
    }
  }
}

void extract_text_content(const Json& content, const std::string& where,
                          std::string& out) {
  out.clear();
  if (content.is_string()) {
    out = content.string_value;
    return;
  }
  if (!content.is_array()) {
    fail(400, "invalid_request_error",
         where + " must be a string or an array of text content blocks");
  }
  for (size_t i = 0; i < content.array_value.size(); ++i) {
    const Json& part = content.array_value[i];
    const std::string at = where + "[" + std::to_string(i) + "]";
    if (!part.is_object()) {
      fail(400, "invalid_request_error", at + " must be an object");
    }
    const Json* type = part.find("type");
    if (!type || !type->is_string()) {
      fail(400, "invalid_request_error",
           at + " requires a string 'type' field");
    }
    if (type->string_value != "text" && type->string_value != "input_text") {
      fail(400, "invalid_request_error",
           "unsupported content block type '" + type->string_value +
               "' at " + at);
    }
    const Json* text = part.find("text");
    if (!text || !text->is_string()) {
      fail(400, "invalid_request_error",
           at + " text content requires a string 'text' field");
    }
    out += text->string_value;
  }
}

std::string trim_ws_copy(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n'))
    ++b;
  while (e > b &&
         (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
          s[e - 1] == '\n'))
    --e;
  return s.substr(b, e - b);
}

void read_thinking_fields(const Json& obj, ThinkingFields& f,
                          const std::string& where) {
  if (obj.has("enable_thinking")) {
    const Json* v = obj.find("enable_thinking");
    if (!v->is_null()) {
      if (!v->is_bool()) {
        fail(400, "invalid_request_error",
             where + ".enable_thinking must be a boolean");
      }
      f.has_enable = true;
      f.enable = v->bool_value;
    }
  }
  if (obj.has("reasoning_effort")) {
    const Json* v = obj.find("reasoning_effort");
    if (!v->is_null()) {
      if (!v->is_string()) {
        fail(400, "invalid_request_error",
             where + ".reasoning_effort must be a string");
      }
      std::string effort;
      if (!normalize_reasoning_effort(v->string_value, &effort)) {
        fail(400, "invalid_request_error",
             where +
                 ".reasoning_effort must be one of xhigh, high, low, off");
      }
      f.has_effort = true;
      f.effort = effort;
    }
  }
  if (obj.has("preserve_thinking")) {
    const Json* v = obj.find("preserve_thinking");
    if (!v->is_null()) {
      if (!v->is_bool()) {
        fail(400, "invalid_request_error",
             where + ".preserve_thinking must be a boolean");
      }
      f.has_preserve = true;
      f.preserve = v->bool_value;
    }
  }
}

ThinkingSettings resolve_thinking(const ThinkingFields& tf, const Config& cfg) {
  std::string cfg_effort;
  bool cfg_has_effort = false;
  if (cfg.has_reasoning_effort) {
    if (!normalize_reasoning_effort(cfg.reasoning_effort, &cfg_effort)) {
      throw std::runtime_error("invalid config reasoning_effort: " +
                               cfg.reasoning_effort);
    }
    cfg_has_effort = true;
  }
  if (cfg.has_enable_thinking && cfg_has_effort) {
    if (!cfg.enable_thinking && cfg_effort != "off")
      throw std::runtime_error(
          "conflicting config thinking settings: enable_thinking=false with "
          "reasoning_effort=" + cfg_effort);
    if (cfg.enable_thinking && cfg_effort == "off")
      throw std::runtime_error(
          "conflicting config thinking settings: enable_thinking=true with "
          "reasoning_effort=off");
  }
  ThinkingSettings th;
  if (tf.has_enable) {
    if (!tf.enable) {
      if (tf.has_effort && tf.effort != "off") {
        fail(400, "invalid_request_error",
             "conflicting thinking settings: enable_thinking=false with "
             "reasoning_effort=" + tf.effort);
      }
      th.effort = "off";
    } else {
      if (tf.has_effort) {
        if (tf.effort == "off") {
          fail(400, "invalid_request_error",
               "conflicting thinking settings: enable_thinking=true with "
               "reasoning_effort=off");
        }
        th.effort = tf.effort;
      } else if (cfg_has_effort && cfg_effort != "off") {
        th.effort = cfg_effort;
      } else {
        th.effort = "high";
      }
    }
  } else if (tf.has_effort) {
    th.effort = tf.effort;
  } else if (cfg_has_effort) {
    th.effort = cfg_effort;
  } else if (cfg.has_enable_thinking) {
    th.effort = cfg.enable_thinking ? "high" : "off";
  } else {
    // Export default: non-thinking for backward compatibility.
    th.effort = "off";
  }
  th.enabled = th.effort != "off";
  th.preserve_thinking =
      tf.has_preserve ? tf.preserve
                      : (cfg.has_preserve_thinking ? cfg.preserve_thinking
                                                   : true);
  return th;
}

bool valid_openai_role(const std::string& role) {
  return role == "system" || role == "user" || role == "assistant" ||
         role == "tool" || role == "developer";
}

std::vector<Message> parse_messages(const Json& req, bool anthropic) {
  const Json* msgs = req.find("messages");
  if (!msgs || !msgs->is_array()) {
    fail(400, "invalid_request_error",
         "'messages' is required and must be an array");
  }
  if (msgs->array_value.empty()) {
    fail(400, "invalid_request_error", "'messages' must not be empty");
  }
  std::vector<Message> out;
  out.reserve(msgs->array_value.size());
  for (size_t i = 0; i < msgs->array_value.size(); ++i) {
    const Json& item = msgs->array_value[i];
    const std::string at = "messages[" + std::to_string(i) + "]";
    if (!item.is_object()) {
      fail(400, "invalid_request_error", at + " must be an object");
    }
    const Json* role = item.find("role");
    if (!role || !role->is_string() || role->string_value.empty()) {
      fail(400, "invalid_request_error",
           at + " requires a non-empty string 'role'");
    }
    if (anthropic) {
      if (role->string_value != "user" && role->string_value != "assistant") {
        fail(400, "invalid_request_error",
             at + ".role must be 'user' or 'assistant'");
      }
    } else if (!valid_openai_role(role->string_value)) {
      fail(400, "invalid_request_error",
           at + ".role is not supported: " + role->string_value);
    }
    Message message;
    message.role = role->string_value;
    if (!anthropic && message.role == "assistant") {
      parse_tool_calls_field(item, message.tool_calls, at);
    }
    if (!anthropic && message.role == "tool") {
      const Json* cid = item.find("tool_call_id");
      if (cid && !cid->is_null()) {
        if (!cid->is_string()) {
          fail(400, "invalid_request_error",
               at + ".tool_call_id must be a string");
        }
        message.tool_call_id = cid->string_value;
      }
    }
    const Json* content = item.find("content");
    const bool assistant_can_omit =
        !anthropic && message.role == "assistant" &&
        !message.tool_calls.empty();
    if (!content) {
      if (!assistant_can_omit) {
        fail(400, "invalid_request_error", at + " requires a 'content' field");
      }
      message.content_null = true;
    } else if (content->is_null()) {
      if (!assistant_can_omit) {
        fail(400, "invalid_request_error",
             at + ".content must be a string or an array of text content blocks");
      }
      message.content_null = true;
    } else if (anthropic && message.role == "assistant" && content->is_array()) {
      for (size_t j = 0; j < content->array_value.size(); ++j) {
        const Json& part = content->array_value[j];
        const std::string pat = at + ".content[" + std::to_string(j) + "]";
        if (!part.is_object()) {
          fail(400, "invalid_request_error", pat + " must be an object");
        }
        const Json* type = part.find("type");
        if (!type || !type->is_string()) {
          fail(400, "invalid_request_error",
               pat + " requires a string 'type' field");
        }
        if (type->string_value == "text" ||
            type->string_value == "input_text") {
          const Json* text = part.find("text");
          if (!text || !text->is_string()) {
            fail(400, "invalid_request_error",
                 pat + " text content requires a string 'text' field");
          }
          message.content += text->string_value;
        } else if (type->string_value == "thinking" ||
                   type->string_value == "redacted_thinking") {
          const Json* thinking = part.find("thinking");
          if (type->string_value == "thinking" && thinking &&
              thinking->is_string()) {
            message.reasoning += thinking->string_value;
          } else if (type->string_value == "thinking" && !thinking) {
            fail(400, "invalid_request_error",
                 pat + " thinking block requires a string 'thinking' field");
          }
        } else {
          fail(400, "invalid_request_error",
               "unsupported content block type '" + type->string_value +
                   "' at " + pat);
        }
      }
    } else {
      extract_text_content(*content, at + ".content", message.content);
    }
    if (!anthropic && message.role == "assistant") {
      for (const char* key : {"reasoning_content", "reasoning"}) {
        if (!item.has(key)) continue;
        const Json* r = item.find(key);
        if (r->is_null()) continue;
        if (!r->is_string()) {
          fail(400, "invalid_request_error",
               at + "." + key + " must be a string");
        }
        if (!r->string_value.empty()) message.reasoning = r->string_value;
        break;
      }
    }
    out.push_back(std::move(message));
  }
  if (!anthropic) reorder_tool_messages(out);
  return out;
}

std::string build_qwen4_prompt(const ThinkingSettings& th,
                               const std::string& system_text,
                               const std::vector<Message>& messages,
                               const ToolOptions* tools,
                               const std::string& extra_system) {
  std::string prompt;
  prompt += "<|im_start|>system\nReasoning effort is set to " + th.effort + ".";
  if (tools && tools->enabled) {
    prompt += "\n\n" + render_tools_prompt_block(*tools);
  }
  prompt += "<|im_end|>\n";
  if (!system_text.empty()) {
    prompt += "<|im_start|>system\n" + system_text + "<|im_end|>\n";
  }
  if (!extra_system.empty()) {
    prompt += "<|im_start|>system\n" + extra_system + "<|im_end|>\n";
  }
  int last_user = -1;
  if (!th.preserve_thinking) {
    for (size_t i = 0; i < messages.size(); ++i) {
      if (messages[i].role == "user") last_user = static_cast<int>(i);
    }
  }
  for (size_t i = 0; i < messages.size(); ++i) {
    const Message& m = messages[i];
    const std::string role = m.role == "developer" ? "system" : m.role;
    if (role == "system" || role == "user") {
      prompt += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
    } else if (role == "assistant") {
      std::string reasoning =
          (!th.preserve_thinking && static_cast<int>(i) < last_user)
              ? std::string()
              : trim_ws_copy(m.reasoning);
      std::string content = trim_ws_copy(m.content);
      prompt += "<|im_start|>assistant\n<think>" + reasoning + "</think>" +
                content;
      if (!m.tool_calls.empty()) {
        prompt += render_tool_calls_prompt(m.tool_calls);
      }
      prompt += "<|im_end|>\n";
    } else if (role == "tool") {
      prompt += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
    } else {
      fail(400, "invalid_request_error",
           "unsupported message role '" + m.role + "'");
    }
  }
  prompt += "<|im_start|>assistant\n<think>";
  if (th.effort == "off") prompt += "</think>";
  return prompt;
}

AssistantOutput split_assistant_output(const std::string& raw,
                                       const ThinkingSettings& th) {
  AssistantOutput out;
  std::string text = raw;
  if (text.compare(0, 7, "<think>") == 0) text.erase(0, 7);
  const std::string close = "</think>";
  const size_t pos = text.find(close);
  if (pos != std::string::npos) {
    out.reasoning = trim_ws_copy(text.substr(0, pos));
    std::string rest = text.substr(pos + close.size());
    while (!rest.empty() && (rest[0] == '\n' || rest[0] == '\r')) {
      rest.erase(rest.begin());
    }
    out.content = std::move(rest);
  } else if (th.enabled) {
    // Generation stopped while still inside <think> (e.g. max_tokens cap).
    out.reasoning = trim_ws_copy(text);
  } else {
    out.content = std::move(text);
  }
  return out;
}

long long number_field(const Json& req, const char* key) {
  const Json* v = req.find(key);
  if (!v) return 0;
  if (!v->is_number()) {
    fail(400, "invalid_request_error",
         std::string("'") + key + "' must be a number");
  }
  return v->as_int(0);
}

std::string make_step_payload(const Config& cfg, const std::string& prompt,
                              const Json& req, int max_tokens) {
  Json payload = Json::object();
  if (cfg.has_model_dir) payload.set("model_dir", Json::string(cfg.model_dir));
  if (cfg.has_gpu) payload.set("gpu", Json::boolean(cfg.gpu));
  if (cfg.has_threads) payload.set("threads", Json::integer(cfg.threads));
  const bool req_has_mtp = req.has("mtp") || req.has("draft_d");
  if (req_has_mtp) {
    if (req.has("mtp")) {
      const long long v = number_field(req, "mtp");
      if (v > 0) payload.set("mtp", Json::integer(v));
    }
    if (req.has("draft_d")) {
      const long long v = number_field(req, "draft_d");
      if (v > 0) payload.set("draft_d", Json::integer(v));
    }
  } else if (cfg.has_mtp && cfg.mtp > 0) {
    payload.set("mtp", Json::integer(cfg.mtp));
  }
  payload.set("prompt", Json::string(prompt));
  payload.set("max_tokens", Json::integer(max_tokens));
  return json_dump(payload);
}

EngineResult call_engine_step(const EngineInvoke& invoke,
                              const std::string& step_payload,
                              const std::string& prompt) {
  if (!invoke) {
    fail(500, "api_error", "engine invocation callback is not configured");
  }
  std::vector<std::uint8_t> bytes(step_payload.begin(), step_payload.end());
  const std::string raw = invoke("step", bytes);
  Json j;
  std::string err;
  if (!json_parse(raw, j, &err) || !j.is_object()) {
    fail(502, "api_error",
         "engine returned an invalid JSON object" +
             (err.empty() ? std::string() : (": " + err)));
  }
  if (j.has("ok")) {
    const Json* ok = j.find("ok");
    if (!ok->is_bool() || !ok->bool_value) {
      const std::string message =
          j.get_string("error", j.get_string("message", "engine returned ok=false"));
      fail(502, "api_error", "engine step failed: " + message);
    }
  }
  EngineResult result;
  result.text = j.get_string("text", "");
  const Json* prompt_ids = j.find("prompt_ids");
  if (prompt_ids && prompt_ids->is_array()) {
    result.prompt_tokens = static_cast<long long>(prompt_ids->array_value.size());
  } else {
    result.prompt_tokens =
        std::max<long long>(1, static_cast<long long>(prompt.size() / 4));
  }
  const Json* generated = j.find("generated_tokens");
  if (generated && generated->is_number()) {
    result.completion_tokens = std::max<long long>(0, generated->as_int(0));
  } else {
    const Json* ids = j.find("ids");
    if (ids && ids->is_array()) {
      result.completion_tokens = static_cast<long long>(ids->array_value.size());
    } else {
      result.completion_tokens =
          result.text.empty()
              ? 0
              : std::max<long long>(1,
                                    static_cast<long long>(result.text.size() / 4));
    }
  }
  return result;
}

long long unix_now() {
  using namespace std::chrono;
  return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

std::string make_id(const char* prefix) {
  static std::atomic<std::uint64_t> counter{0};
  const std::uint64_t seq = ++counter;
  const std::uint64_t stamp = static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%s%llx%llx", prefix,
                static_cast<unsigned long long>(stamp),
                static_cast<unsigned long long>(seq));
  return std::string(buf);
}

std::string sse_data(const std::string& data) {
  return "data: " + data + "\n\n";
}

std::string sse_event(const char* event, const std::string& data) {
  return std::string("event: ") + event + "\ndata: " + data + "\n\n";
}

Json usage_json(long long prompt_tokens, long long completion_tokens) {
  Json usage = Json::object();
  usage.set("prompt_tokens", Json::integer(prompt_tokens));
  usage.set("completion_tokens", Json::integer(completion_tokens));
  usage.set("total_tokens", Json::integer(prompt_tokens + completion_tokens));
  return usage;
}

Json anthropic_usage_json(long long input_tokens, long long output_tokens) {
  Json usage = Json::object();
  usage.set("input_tokens", Json::integer(input_tokens));
  usage.set("output_tokens", Json::integer(output_tokens));
  return usage;
}

std::string chat_chunk_json(const std::string& id, long long created,
                            const std::string& model,
                            const std::string& delta_json,
                            const std::string& finish_reason_json) {
  return "{\"id\":\"" + json_escape(id) + "\",\"object\":\"chat.completion.chunk\"" +
         ",\"created\":" + std::to_string(created) +
         ",\"model\":\"" + json_escape(model) + "\"" +
         ",\"choices\":[{\"index\":0,\"delta\":" + delta_json +
         ",\"finish_reason\":" + finish_reason_json + "}]}";
}

std::string text_completion_chunk_json(const std::string& id, long long created,
                                       const std::string& model,
                                       const std::string& text,
                                       const char* finish_reason_json,
                                       int index) {
  return "{\"id\":\"" + json_escape(id) +
         "\",\"object\":\"text_completion\",\"created\":" +
         std::to_string(created) + ",\"model\":\"" + json_escape(model) +
         "\",\"choices\":[{\"text\":\"" + json_escape(text) +
         "\",\"index\":" + std::to_string(index) +
         ",\"logprobs\":null,\"finish_reason\":" +
         finish_reason_json + "}]}";
}

ThinkingFields parse_thinking_request(const Json& req, bool anthropic) {
  ThinkingFields tf;
  if (req.has("chat_template_kwargs")) {
    const Json* kw = req.find("chat_template_kwargs");
    if (!kw->is_null()) {
      if (!kw->is_object()) {
        fail(400, "invalid_request_error",
             "'chat_template_kwargs' must be an object");
      }
      read_thinking_fields(*kw, tf, "chat_template_kwargs");
    }
  }
  if (anthropic && req.has("thinking")) {
    const Json* th = req.find("thinking");
    if (!th->is_null()) {
      if (!th->is_object()) {
        fail(400, "invalid_request_error", "'thinking' must be an object");
      }
      const Json* type = th->find("type");
      if (!type || !type->is_string()) {
        fail(400, "invalid_request_error",
             "'thinking.type' is required and must be a string");
      }
      if (type->string_value == "enabled") {
        tf.has_enable = true;
        tf.enable = true;
      } else if (type->string_value == "disabled") {
        tf.has_enable = true;
        tf.enable = false;
      } else {
        fail(400, "invalid_request_error",
             "'thinking.type' must be 'enabled' or 'disabled'");
      }
      if (th->has("budget_tokens")) {
        const Json* budget = th->find("budget_tokens");
        if (!budget->is_number() || budget->as_int(0) <= 0) {
          fail(400, "invalid_request_error",
               "'thinking.budget_tokens' must be a positive number");
        }
      }
    }
  }
  read_thinking_fields(req, tf, "request");
  return tf;
}

}  // namespace detail

bool normalize_reasoning_effort(const std::string& raw, std::string* out) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) {
    if (c >= 'A' && c <= 'Z') {
      s.push_back(static_cast<char>(c - 'A' + 'a'));
    } else if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
      s.push_back(c);
    }
  }
  std::string v;
  if (s == "xhigh" || s == "high" || s == "low" || s == "off") {
    v = s;
  } else if (s == "none") {
    v = "off";
  } else if (s == "minimal") {
    v = "low";
  } else if (s == "medium") {
    v = "high";
  } else {
    return false;
  }
  if (out) *out = v;
  return true;
}

}  // namespace si_export
