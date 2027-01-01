#include "compat.hpp"
#include "compat_internal.hpp"

#include <string>
#include <utility>
#include <vector>

namespace si_export {

using namespace detail;

std::string build_step_payload(const Config& cfg, const std::string& prompt,
                               const std::string& request_json,
                               int max_tokens) {
  Json req = parse_optional_object(request_json);
  return make_step_payload(cfg, prompt, req, max_tokens);
}

SseOrJson handle_chat_completions(const std::string& body, const Config& cfg,
                                  const EngineInvoke& invoke) {
  Json req = parse_body_object(body);
  const bool stream = parse_stream(req);
  const int max_tokens = parse_max_tokens(req, true);
  validate_temperature(req);
  const ThinkingFields tf = parse_thinking_request(req, false);
  const ThinkingSettings th = resolve_thinking(tf, cfg);
  const std::string model = resolve_model(req, cfg);
  const std::vector<Message> messages = parse_messages(req, false);
  const std::string prompt = build_qwen4_prompt(th, "", messages);
  const std::string step_payload =
      make_step_payload(cfg, prompt, req, max_tokens);
  const EngineResult result = call_engine_step(invoke, step_payload, prompt);
  const AssistantOutput parts = split_assistant_output(result.text, th);
  const std::string id = make_id("chatcmpl-");
  const long long created = unix_now();

  SseOrJson out;
  if (stream) {
    out.sse = true;
    std::string sse;
    sse += sse_data(chat_chunk_json(id, created, model,
                                    "{\"role\":\"assistant\",\"content\":\"\"}",
                                    "null"));
    if (!parts.reasoning.empty()) {
      sse += sse_data(chat_chunk_json(
          id, created, model,
          "{\"reasoning_content\":\"" + json_escape(parts.reasoning) + "\"}",
          "null"));
    }
    sse += sse_data(chat_chunk_json(
        id, created, model,
        "{\"content\":\"" + json_escape(parts.content) + "\"}", "null"));
    sse += sse_data(chat_chunk_json(id, created, model, "{}", "\"stop\""));
    sse += sse_data("[DONE]");
    out.body = std::move(sse);
    return out;
  }

  Json message = Json::object();
  message.set("role", Json::string("assistant"));
  message.set("content", Json::string(parts.content));
  if (th.enabled || !parts.reasoning.empty()) {
    message.set("reasoning_content", Json::string(parts.reasoning));
  }
  Json choice = Json::object();
  choice.set("index", Json::integer(0));
  choice.set("message", std::move(message));
  choice.set("finish_reason", Json::string("stop"));
  Json choices = Json::array();
  choices.push(std::move(choice));
  Json resp = Json::object();
  resp.set("id", Json::string(id));
  resp.set("object", Json::string("chat.completion"));
  resp.set("created", Json::integer(created));
  resp.set("model", Json::string(model));
  resp.set("choices", std::move(choices));
  resp.set("usage", usage_json(result.prompt_tokens, result.completion_tokens));
  out.body = json_dump(resp);
  return out;
}

SseOrJson handle_completions(const std::string& body, const Config& cfg,
                             const EngineInvoke& invoke) {
  Json req = parse_body_object(body);
  const bool stream = parse_stream(req);
  const int max_tokens = parse_max_tokens(req);
  validate_temperature(req);
  const std::string model = resolve_model(req, cfg);
  const Json* prompt_value = req.find("prompt");
  if (!prompt_value || !prompt_value->is_string()) {
    fail(400, "invalid_request_error",
         "'prompt' is required and must be a string");
  }
  const std::string prompt = prompt_value->string_value;
  const std::string step_payload =
      make_step_payload(cfg, prompt, req, max_tokens);
  const EngineResult result = call_engine_step(invoke, step_payload, prompt);
  const std::string id = make_id("cmpl-");
  const long long created = unix_now();

  SseOrJson out;
  if (stream) {
    out.sse = true;
    std::string sse;
    sse += sse_data(text_completion_chunk_json(id, created, model, result.text,
                                               "null"));
    sse += sse_data(
        text_completion_chunk_json(id, created, model, "", "\"stop\""));
    sse += sse_data("[DONE]");
    out.body = std::move(sse);
    return out;
  }

  Json choice = Json::object();
  choice.set("text", Json::string(result.text));
  choice.set("index", Json::integer(0));
  choice.set("logprobs", Json::null());
  choice.set("finish_reason", Json::string("stop"));
  Json choices = Json::array();
  choices.push(std::move(choice));
  Json resp = Json::object();
  resp.set("id", Json::string(id));
  resp.set("object", Json::string("text_completion"));
  resp.set("created", Json::integer(created));
  resp.set("model", Json::string(model));
  resp.set("choices", std::move(choices));
  resp.set("usage", usage_json(result.prompt_tokens, result.completion_tokens));
  out.body = json_dump(resp);
  return out;
}

SseOrJson handle_messages(const std::string& body, const Config& cfg,
                          const EngineInvoke& invoke) {
  Json req = parse_body_object(body);
  const bool stream = parse_stream(req);
  const int max_tokens = parse_max_tokens(req);
  validate_temperature(req);
  validate_stop_sequences(req);
  const ThinkingFields tf = parse_thinking_request(req, true);
  const ThinkingSettings th = resolve_thinking(tf, cfg);
  const std::string model = resolve_model(req, cfg);

  std::string system_text;
  if (req.has("system")) {
    const Json* system = req.find("system");
    if (!system->is_null()) {
      extract_text_content(*system, "system", system_text);
    }
  }
  const std::vector<Message> messages = parse_messages(req, true);
  const std::string prompt = build_qwen4_prompt(th, system_text, messages);
  const std::string step_payload =
      make_step_payload(cfg, prompt, req, max_tokens);
  const EngineResult result = call_engine_step(invoke, step_payload, prompt);
  const AssistantOutput parts = split_assistant_output(result.text, th);
  const std::string id = make_id("msg_");

  SseOrJson out;
  if (stream) {
    out.sse = true;
    std::string sse;

    Json start_message = Json::object();
    start_message.set("id", Json::string(id));
    start_message.set("type", Json::string("message"));
    start_message.set("role", Json::string("assistant"));
    start_message.set("model", Json::string(model));
    start_message.set("content", Json::array());
    start_message.set("stop_reason", Json::null());
    start_message.set("stop_sequence", Json::null());
    start_message.set("usage", anthropic_usage_json(result.prompt_tokens, 0));
    Json start = Json::object();
    start.set("type", Json::string("message_start"));
    start.set("message", std::move(start_message));
    sse += sse_event("message_start", json_dump(start));

    int block_index = 0;
    if (!parts.reasoning.empty()) {
      Json thinking_block = Json::object();
      thinking_block.set("type", Json::string("thinking"));
      thinking_block.set("thinking", Json::string(""));
      thinking_block.set("signature", Json::string(""));
      Json cb_start = Json::object();
      cb_start.set("type", Json::string("content_block_start"));
      cb_start.set("index", Json::integer(block_index));
      cb_start.set("content_block", std::move(thinking_block));
      sse += sse_event("content_block_start", json_dump(cb_start));

      Json thinking_delta = Json::object();
      thinking_delta.set("type", Json::string("thinking_delta"));
      thinking_delta.set("thinking", Json::string(parts.reasoning));
      Json cb_delta = Json::object();
      cb_delta.set("type", Json::string("content_block_delta"));
      cb_delta.set("index", Json::integer(block_index));
      cb_delta.set("delta", std::move(thinking_delta));
      sse += sse_event("content_block_delta", json_dump(cb_delta));

      Json cb_stop = Json::object();
      cb_stop.set("type", Json::string("content_block_stop"));
      cb_stop.set("index", Json::integer(block_index));
      sse += sse_event("content_block_stop", json_dump(cb_stop));
      ++block_index;
    }

    Json block = Json::object();
    block.set("type", Json::string("text"));
    block.set("text", Json::string(""));
    Json block_start = Json::object();
    block_start.set("type", Json::string("content_block_start"));
    block_start.set("index", Json::integer(block_index));
    block_start.set("content_block", std::move(block));
    sse += sse_event("content_block_start", json_dump(block_start));

    Json delta = Json::object();
    delta.set("type", Json::string("text_delta"));
    delta.set("text", Json::string(parts.content));
    Json block_delta = Json::object();
    block_delta.set("type", Json::string("content_block_delta"));
    block_delta.set("index", Json::integer(block_index));
    block_delta.set("delta", std::move(delta));
    sse += sse_event("content_block_delta", json_dump(block_delta));

    Json block_stop = Json::object();
    block_stop.set("type", Json::string("content_block_stop"));
    block_stop.set("index", Json::integer(block_index));
    sse += sse_event("content_block_stop", json_dump(block_stop));

    Json message_delta_data = Json::object();
    message_delta_data.set("stop_reason", Json::string("end_turn"));
    message_delta_data.set("stop_sequence", Json::null());
    Json message_delta = Json::object();
    message_delta.set("type", Json::string("message_delta"));
    message_delta.set("delta", std::move(message_delta_data));
    message_delta.set("usage",
                      anthropic_usage_json(0, result.completion_tokens));
    sse += sse_event("message_delta", json_dump(message_delta));

    Json message_stop = Json::object();
    message_stop.set("type", Json::string("message_stop"));
    sse += sse_event("message_stop", json_dump(message_stop));

    out.body = std::move(sse);
    return out;
  }

  Json content = Json::array();
  if (!parts.reasoning.empty()) {
    Json thinking_block = Json::object();
    thinking_block.set("type", Json::string("thinking"));
    thinking_block.set("thinking", Json::string(parts.reasoning));
    thinking_block.set("signature", Json::string(""));
    content.push(std::move(thinking_block));
  }
  Json text_block = Json::object();
  text_block.set("type", Json::string("text"));
  text_block.set("text", Json::string(parts.content));
  content.push(std::move(text_block));
  Json resp = Json::object();
  resp.set("id", Json::string(id));
  resp.set("type", Json::string("message"));
  resp.set("role", Json::string("assistant"));
  resp.set("model", Json::string(model));
  resp.set("content", std::move(content));
  resp.set("stop_reason", Json::string("end_turn"));
  resp.set("stop_sequence", Json::null());
  resp.set("usage", anthropic_usage_json(result.prompt_tokens,
                                         result.completion_tokens));
  out.body = json_dump(resp);
  return out;
}

std::string models_json(const Config& cfg) {
  Json model = Json::object();
  model.set("id", Json::string(cfg.model));
  model.set("object", Json::string("model"));
  model.set("created", Json::integer(0));
  model.set("owned_by", Json::string("shallow-infra"));
  Json data = Json::array();
  data.push(std::move(model));
  Json resp = Json::object();
  resp.set("object", Json::string("list"));
  resp.set("data", std::move(data));
  return json_dump(resp);
}

}  // namespace si_export
