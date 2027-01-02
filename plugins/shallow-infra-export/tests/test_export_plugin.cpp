// CPU-only contract + HTTP integration test for shallow-infra-export.
// dlopen()s the real plugin, fakes HostApi::invoke to emulate /shallow-infra/engine,
// binds 127.0.0.1:0, discovers the port via the plugin RPC `info`, and drives
// real POSIX-socket HTTP requests through every export frontend.
#include "test_support.hpp"

#include <dlfcn.h>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <libclevis_shallow_infra_export.so>\n",
                 argv[0]);
    return 2;
  }
  void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 2;
  }
  auto entry = reinterpret_cast<cp::PluginApi (*)()>(
      dlsym(handle, "clevis_plugin_entry"));
  auto descriptor = reinterpret_cast<cp::PluginDescriptor* (*)()>(
      dlsym(handle, "clevis_plugin_descriptor"));
  check(entry != nullptr, "exports clevis_plugin_entry");
  check(descriptor != nullptr, "exports clevis_plugin_descriptor");
  if (!entry || !descriptor) return 1;
  cp::PluginDescriptor* desc = descriptor();
  check(desc != nullptr && desc->abi_version == cp::ABI_VERSION,
        "descriptor ABI version");
  check(desc != nullptr && desc->state_schema_version == 1,
        "descriptor state schema 1");
  check(desc != nullptr &&
            std::string(reinterpret_cast<const char*>(desc->plugin_id_ptr),
                        desc->plugin_id_len) == "shallow-infra-export",
        "descriptor plugin id");
  check(desc != nullptr && (desc->capabilities & cp::CAP_SYNC) != 0,
        "descriptor CAP_SYNC capability");

  cp::PluginApi api = entry();
  check(api.create && api.invoke && api.health && api.destroy,
        "PluginApi callbacks present");

  cp::HostApi host{};
  host.abi_version = cp::ABI_VERSION;
  host.invoke = &fake_invoke;

  auto create_instance = [&](const std::string& config) -> void* {
    return api.create(&host, nullptr,
                      reinterpret_cast<const std::uint8_t*>(config.data()),
                      config.size());
  };

  const std::string config =
      R"({"listen":"127.0.0.1:0","api_key":"test-secret","model":"test-model","engine_service":"/shallow-infra/engine","model_dir":"/tmp/fake-model","gpu":false,"threads":2,"mtp":3})";
  void* instance = create_instance(config);
  if (instance == nullptr) {
    std::fprintf(stderr, "plugin create failed\n");
    return 1;
  }
  check(api.health(instance) == cp::STATUS_OK, "plugin health OK");

  std::uint64_t rpc_id = 1;
  auto rpc = [&](const std::string& method,
                 const std::string& payload = "{}") -> RpcResult {
    return invoke_plugin(api, instance, rpc_id++, "/shallow-infra/export",
                         method, payload);
  };

  // ---- RPC info / port discovery -----------------------------------------
  RpcResult info = rpc("info");
  check(info.ok, "RPC info ok");
  Json info_j = parse_json(info.body, "RPC info");
  const int port = static_cast<int>(info_j.get_int("port", 0));
  check(port > 0, "RPC info reports ephemeral bound port");
  check(info_j.get_bool("http", false), "RPC info http=true");
  check(info_j.get_string("model") == "test-model", "RPC info model");
  check(info_j.get_bool("api_key_configured", false),
        "RPC info api_key_configured");
  check(info_j.get_string("engine_service") == "/shallow-infra/engine",
        "RPC info engine_service");
  if (port <= 0) return 1;

  // ---- health + api_key auth ---------------------------------------------
  HttpReply health = http_request(port, "GET", "/health");
  check(health.status == 200, "GET /health 200 without auth");
  Json health_j = parse_json(health.body, "/health");
  check(health_j.get_bool("ok", false) && health_j.get_int("port", 0) == port,
        "/health ok and port");

  HttpReply models_unauth = http_request(port, "GET", "/v1/models");
  check(models_unauth.status == 401, "GET /v1/models rejected without api key");
  Json unauth_j = parse_json(models_unauth.body, "401 body");
  const Json* unauth_err = unauth_j.find("error");
  check(unauth_err && unauth_err->get_string("type") == "invalid_request_error" &&
            !unauth_err->get_string("message").empty(),
        "401 OpenAI-style error shape");
  HttpReply models_wrong = http_request(
      port, "GET", "/v1/models", "",
      {{"Authorization", "Bearer wrong-secret"}});
  check(models_wrong.status == 401, "GET /v1/models rejected wrong bearer");
  HttpReply models_xkey_wrong =
      http_request(port, "GET", "/v1/models", "", {{"x-api-key", "wrong"}});
  check(models_xkey_wrong.status == 401, "GET /v1/models rejected wrong x-api-key");

  HttpReply models = http_request(port, "GET", "/v1/models", "", bearer());
  check(models.status == 200, "GET /v1/models accepted with bearer");
  Json models_j = parse_json(models.body, "/v1/models");
  check(models_j.get_string("object") == "list", "models object=list");
  const Json* model_data = models_j.find("data");
  check(model_data && model_data->is_array() &&
            model_data->array_value.size() == 1 &&
            model_data->array_value[0].get_string("id") == "test-model",
        "models lists configured model");
  HttpReply models_alias =
      http_request(port, "GET", "/models", "", x_api_key());
  check(models_alias.status == 200, "GET /models alias accepted with x-api-key");

  HttpReply anth_unauth = http_request(port, "POST", "/v1/messages", "{}");
  check(anth_unauth.status == 401, "/v1/messages rejected without auth");
  Json anth_unauth_j = parse_json(anth_unauth.body, "anthropic 401 body");
  check(anth_unauth_j.get_string("type") == "error" &&
            anth_unauth_j.find("error") &&
            anth_unauth_j.find("error")->get_string("type") ==
                "authentication_error",
        "Anthropic 401 error shape");

  // ---- OpenAI chat completions non-stream --------------------------------
  const std::string chat_body =
      R"({"model":"req-model","messages":[{"role":"system","content":"be nice"},{"role":"user","content":"hello"},{"role":"user","content":[{"type":"text","text":" world"}]}],"max_tokens":7,"mtp":2,"draft_d":3,"temperature":0.7})";
  HttpReply chat =
      http_request(port, "POST", "/v1/chat/completions", chat_body, bearer());
  check(chat.status == 200, "POST /v1/chat/completions non-stream 200");
  check(chat.headers["content-type"] == "application/json",
        "chat non-stream content-type json");
  Json chat_j = parse_json(chat.body, "chat response");
  check(chat_j.get_string("object") == "chat.completion",
        "chat object=chat.completion");
  check(chat_j.get_string("model") == "req-model", "chat echoes request model");
  const Json* choices = chat_j.find("choices");
  if (choices && choices->is_array() && !choices->array_value.empty()) {
    const Json& c0 = choices->array_value[0];
    const Json* msg = c0.find("message");
    check(c0.get_string("finish_reason") == "stop", "chat finish_reason=stop");
    check(msg && msg->get_string("role") == "assistant" &&
              msg->get_string("content") == "fake-answer",
          "chat assistant content=fake-answer");
  } else {
    check(false, "chat choices present");
  }
  const Json* usage = chat_j.find("usage");
  check(usage && usage->get_int("prompt_tokens", 0) == 3 &&
            usage->get_int("completion_tokens", 0) == 2 &&
            usage->get_int("total_tokens", 0) == 5,
        "chat usage prompt/completion/total tokens");
  EngineSnapshot snap = engine_snapshot();
  check(snap.service == "/shallow-infra/engine" && snap.method == "step",
        "engine invoked with /shallow-infra/engine step");
  Json step_j = parse_json(snap.payload, "engine step payload");
  const std::string expected_prompt =
      "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
      "<|im_start|>system\nbe nice<|im_end|>\n"
      "<|im_start|>user\nhello<|im_end|>\n"
      "<|im_start|>user\n world<|im_end|>\n"
      "<|im_start|>assistant\n<think></think>";
  check(step_j.get_string("prompt") == expected_prompt,
        "chat messages mapped to ChatML prompt");
  check(step_j.get_int("max_tokens", 0) == 7, "chat max_tokens passed");
  check(step_j.get_string("model_dir") == "/tmp/fake-model",
        "config model_dir merged into step payload");
  check(step_j.has("gpu") && step_j.find("gpu")->is_bool() &&
            !step_j.find("gpu")->bool_value,
        "config gpu merged into step payload");
  check(step_j.get_int("threads", 0) == 2,
        "config threads merged into step payload");
  check(step_j.get_int("mtp", -1) == 2 &&
            step_j.get_int("draft_d", -1) == 3,
        "request mtp/draft_d passed through");

  // ---- max_tokens clamp / defaults / config mtp --------------------------
  HttpReply chat_clamp = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":99999})",
      bearer());
  check(chat_clamp.status == 200, "chat max_tokens clamp request ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "clamp payload");
  check(step_j.get_int("max_tokens", 0) == 8192, "max_tokens clamped to 8192");
  check(step_j.get_int("mtp", -1) == 3, "config mtp default merged");
  HttpReply chat_default = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"mtp":0})", bearer());
  check(chat_default.status == 200, "chat default request ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "default payload");
  check(step_j.get_int("max_tokens", 0) == 16, "max_tokens default is 16");
  check(!step_j.has("mtp") && !step_j.has("draft_d"),
        "explicit mtp=0 disables config mtp default");
  HttpReply chat_mct = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":5})",
      bearer());
  check(chat_mct.status == 200, "chat max_completion_tokens request ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "max_completion_tokens payload");
  check(step_j.get_int("max_tokens", 0) == 5,
        "max_completion_tokens alias maps to engine max_tokens");
  HttpReply chat_mct_bad = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":"x"})",
      bearer());
  check(chat_mct_bad.status == 400,
        "non-numeric max_completion_tokens rejected");
  HttpReply anth_mct = http_request(
      port, "POST", "/v1/messages",
      R"({"max_tokens":4,"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":9})",
      bearer());
  check(anth_mct.status == 200, "Anthropic ignores max_completion_tokens alias");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "anthropic max_tokens payload");
  check(step_j.get_int("max_tokens", 0) == 4,
        "Anthropic uses max_tokens only");

  // ---- Thinking mode: OpenAI enable_thinking / reasoning_effort -----------
  engine_set_reply_text("Let me think.\n2+2=4.</think>\n\n4");
  HttpReply chat_think = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"think-model","messages":[{"role":"user","content":"2+2?"}],"max_tokens":64,"enable_thinking":true})",
      bearer());
  check(chat_think.status == 200, "chat thinking request ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "think payload");
  const std::string expected_think_prompt =
      "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\n2+2?<|im_end|>\n"
      "<|im_start|>assistant\n<think>";
  check(step_j.get_string("prompt") == expected_think_prompt,
        "enable_thinking=true renders Qwen4 high-effort template");
  Json chat_think_j = parse_json(chat_think.body, "chat think response");
  const Json* tc_choices = chat_think_j.find("choices");
  check(tc_choices && tc_choices->is_array() &&
            !tc_choices->array_value.empty(),
        "chat think choices present");
  if (tc_choices && tc_choices->is_array() && !tc_choices->array_value.empty()) {
    const Json* msg = tc_choices->array_value[0].find("message");
    check(msg && msg->get_string("content") == "4",
          "chat think content after </think>");
    check(msg && msg->get_string("reasoning_content") ==
                     "Let me think.\n2+2=4.",
          "chat think reasoning_content before </think>");
  }

  HttpReply chat_effort = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":32,"reasoning_effort":"low"})",
      bearer());
  check(chat_effort.status == 200, "reasoning_effort low request ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "effort low payload");
  const std::string expected_low_prompt =
      "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
      "<|im_start|>user\nhi<|im_end|>\n"
      "<|im_start|>assistant\n<think>";
  check(step_j.get_string("prompt") == expected_low_prompt,
        "reasoning_effort=low renders low system prompt and open think tag");

  HttpReply chat_effort_off = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":32,"reasoning_effort":"none"})",
      bearer());
  check(chat_effort_off.status == 200, "reasoning_effort none alias ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "effort none payload");
  check(step_j.get_string("prompt").find(
            "Reasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>") != std::string::npos,
        "reasoning_effort=none aliases to off");

  HttpReply chat_conflict = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":32,"enable_thinking":false,"reasoning_effort":"high"})",
      bearer());
  check(chat_conflict.status == 400,
        "conflicting enable_thinking=false + reasoning_effort=high -> 400");
  HttpReply chat_conflict2 = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":32,"enable_thinking":true,"reasoning_effort":"off"})",
      bearer());
  check(chat_conflict2.status == 400,
        "conflicting enable_thinking=true + reasoning_effort=off -> 400");

  HttpReply chat_kwargs = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"user","content":"q2"}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":false}})",
      bearer());
  check(chat_kwargs.status == 200, "chat_template_kwargs thinking request ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "kwargs payload");
  const std::string expected_kwargs_prompt =
      "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\nq1<|im_end|>\n"
      "<|im_start|>assistant\n<think></think>a1<|im_end|>\n"
      "<|im_start|>user\nq2<|im_end|>\n"
      "<|im_start|>assistant\n<think>";
  check(step_j.get_string("prompt") == expected_kwargs_prompt,
        "preserve_thinking=false drops reasoning before last user turn");

  HttpReply chat_keep_reasoning = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":" r1 "},{"role":"user","content":"q2"}],"max_tokens":32})",
      bearer());
  check(chat_keep_reasoning.status == 200, "assistant reasoning_content history ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "keep reasoning payload");
  check(step_j.get_string("prompt").find(
            "<|im_start|>assistant\n<think>r1</think>a1<|im_end|>\n") !=
            std::string::npos,
        "assistant reasoning_content rendered inside think block");

  engine_set_reply_text("fake-answer");
  engine_set_reply_text("reasoning text</think>answer");
  HttpReply chat_think_stream = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"think-stream","messages":[{"role":"user","content":"hi"}],"max_tokens":32,"enable_thinking":true,"stream":true})",
      bearer());
  check(chat_think_stream.status == 200 &&
            chat_think_stream.headers["content-type"].find("text/event-stream") !=
                std::string::npos,
        "chat thinking stream SSE content-type");
  std::vector<SseEvent> think_events = parse_sse(chat_think_stream.body);
  std::string think_reasoning;
  std::string think_content;
  bool think_done = false;
  for (const SseEvent& ev : think_events) {
    if (ev.data == "[DONE]") { think_done = true; continue; }
    Json j;
    std::string err;
    if (!si_export::json_parse(ev.data, j, &err)) continue;
    const Json* ch = j.find("choices");
    if (ch && ch->is_array() && !ch->array_value.empty()) {
      const Json* delta = ch->array_value[0].find("delta");
      if (delta) {
        think_reasoning += delta->get_string("reasoning_content", "");
        think_content += delta->get_string("content", "");
      }
    }
  }
  check(think_reasoning == "reasoning text" && think_content == "answer" &&
            think_done,
        "chat thinking stream emits reasoning_content then content");
  engine_set_reply_text("fake-answer");

  // ---- OpenAI chat completions stream SSE --------------------------------
  HttpReply chat_stream = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"model":"stream-model","messages":[{"role":"user","content":"stream"}],"max_tokens":4,"stream":true})",
      bearer());
  check(chat_stream.status == 200, "chat stream 200");
  check(chat_stream.headers["content-type"].find("text/event-stream") !=
            std::string::npos,
        "chat stream content-type text/event-stream");
  std::vector<SseEvent> chat_events = parse_sse(chat_stream.body);
  bool chat_done = false;
  bool chat_stop = false;
  bool chat_chunks_ok = !chat_events.empty();
  std::string chat_text;
  for (const SseEvent& ev : chat_events) {
    if (ev.data == "[DONE]") {
      chat_done = true;
      continue;
    }
    Json j;
    std::string err;
    if (!si_export::json_parse(ev.data, j, &err)) {
      chat_chunks_ok = false;
      continue;
    }
    if (j.get_string("object") != "chat.completion.chunk" ||
        j.get_string("model") != "stream-model") {
      chat_chunks_ok = false;
    }
    const Json* ch = j.find("choices");
    if (ch && ch->is_array() && !ch->array_value.empty()) {
      const Json& c0 = ch->array_value[0];
      const Json* delta = c0.find("delta");
      if (delta && delta->has("content")) {
        chat_text += delta->get_string("content");
      }
      const Json* fr = c0.find("finish_reason");
      if (fr && fr->is_string() && fr->string_value == "stop") chat_stop = true;
    }
  }
  check(chat_chunks_ok, "chat stream chunks are chat.completion.chunk");
  check(chat_text == "fake-answer",
        "chat stream content delta concatenates to fake-answer");
  check(chat_stop, "chat stream emits finish_reason stop");
  check(chat_done, "chat stream ends with data: [DONE]");

  // ---- OpenAI completions ------------------------------------------------
  HttpReply comp = http_request(
      port, "POST", "/v1/completions",
      R"({"prompt":"raw prompt","max_tokens":4,"model":"comp-model"})",
      bearer());
  check(comp.status == 200, "POST /v1/completions non-stream 200");
  Json comp_j = parse_json(comp.body, "completions response");
  check(comp_j.get_string("object") == "text_completion" &&
            comp_j.get_string("model") == "comp-model",
        "completions object/model");
  const Json* comp_choices = comp_j.find("choices");
  check(comp_choices && comp_choices->is_array() &&
            !comp_choices->array_value.empty() &&
            comp_choices->array_value[0].get_string("text") == "fake-answer" &&
            comp_choices->array_value[0].get_string("finish_reason") == "stop",
        "completions text and finish_reason");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "completions payload");
  check(step_j.get_string("prompt") == "raw prompt",
        "completions prompt passed raw (no ChatML)");
  HttpReply comp_stream = http_request(
      port, "POST", "/v1/completions",
      R"({"prompt":"raw stream","stream":true})", bearer());
  check(comp_stream.status == 200 &&
            comp_stream.headers["content-type"].find("text/event-stream") !=
                std::string::npos,
        "completions stream SSE content-type");
  std::vector<SseEvent> comp_events = parse_sse(comp_stream.body);
  bool comp_done = false;
  bool comp_ok = !comp_events.empty();
  std::string comp_text;
  for (const SseEvent& ev : comp_events) {
    if (ev.data == "[DONE]") {
      comp_done = true;
      continue;
    }
    Json j;
    std::string err;
    if (!si_export::json_parse(ev.data, j, &err)) {
      comp_ok = false;
      continue;
    }
    if (j.get_string("object") != "text_completion") comp_ok = false;
    const Json* ch = j.find("choices");
    if (ch && ch->is_array() && !ch->array_value.empty()) {
      comp_text += ch->array_value[0].get_string("text");
    }
  }
  check(comp_ok && comp_text == "fake-answer" && comp_done,
        "completions stream chunks + [DONE]");

  // ---- Anthropic messages non-stream -------------------------------------
  const std::string msg_body =
      R"({"model":"claude-test","max_tokens":9,"system":"sys prompt","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"text","text":"ok"}]},{"role":"user","content":"again"}],"stop_sequences":["END"],"temperature":0.2})";
  HttpReply msg = http_request(
      port, "POST", "/v1/messages", msg_body,
      {{"x-api-key", "test-secret"}, {"anthropic-version", "2023-06-01"}});
  check(msg.status == 200, "POST /v1/messages non-stream 200");
  Json msg_j = parse_json(msg.body, "messages response");
  check(msg_j.get_string("type") == "message" &&
            msg_j.get_string("role") == "assistant" &&
            msg_j.get_string("model") == "claude-test",
        "messages type/role/model");
  const Json* content = msg_j.find("content");
  check(content && content->is_array() &&
            content->array_value.size() == 1 &&
            content->array_value[0].get_string("type") == "text" &&
            content->array_value[0].get_string("text") == "fake-answer",
        "messages text content");
  check(msg_j.get_string("stop_reason") == "end_turn",
        "messages stop_reason=end_turn");
  const Json* musage = msg_j.find("usage");
  check(musage && musage->get_int("input_tokens", 0) == 3 &&
            musage->get_int("output_tokens", 0) == 2,
        "messages usage input/output tokens");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "messages payload");
  const std::string expected_msg_prompt =
      "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
      "<|im_start|>system\nsys prompt<|im_end|>\n"
      "<|im_start|>user\nhi<|im_end|>\n"
      "<|im_start|>assistant\n<think></think>ok<|im_end|>\n"
      "<|im_start|>user\nagain<|im_end|>\n"
      "<|im_start|>assistant\n<think></think>";
  check(step_j.get_string("prompt") == expected_msg_prompt,
        "messages mapped to ChatML with system prefix");

  // ---- Anthropic messages stream SSE (/messages alias, system blocks) ----
  const std::string msg_stream_body =
      R"({"model":"claude-stream","max_tokens":5,"stream":true,"system":[{"type":"text","text":"sys "},{"type":"text","text":"array"}],"messages":[{"role":"user","content":"go"}]})";
  HttpReply msg_stream =
      http_request(port, "POST", "/messages", msg_stream_body, x_api_key());
  check(msg_stream.status == 200 &&
            msg_stream.headers["content-type"].find("text/event-stream") !=
                std::string::npos,
        "/messages alias stream SSE");
  std::vector<SseEvent> msg_events = parse_sse(msg_stream.body);
  const std::vector<std::string> expected_events = {
      "message_start", "content_block_start", "content_block_delta",
      "content_block_stop", "message_delta", "message_stop"};
  std::vector<std::string> event_names;
  for (const SseEvent& ev : msg_events) event_names.push_back(ev.event);
  check(event_names == expected_events,
        "Anthropic SSE event order (message_start..message_stop)");
  bool anthropic_ok = msg_events.size() == expected_events.size();
  std::string anthropic_text;
  for (const SseEvent& ev : msg_events) {
    Json j;
    std::string err;
    if (!si_export::json_parse(ev.data, j, &err)) {
      anthropic_ok = false;
      continue;
    }
    if (j.get_string("type") != ev.event) anthropic_ok = false;
    if (ev.event == "message_start") {
      const Json* m = j.find("message");
      if (!m || m->get_string("role") != "assistant" ||
          m->get_string("model") != "claude-stream" ||
          m->get_string("type") != "message") {
        anthropic_ok = false;
      }
    } else if (ev.event == "content_block_start") {
      const Json* cb = j.find("content_block");
      if (j.get_int("index", -1) != 0 || !cb ||
          cb->get_string("type") != "text") {
        anthropic_ok = false;
      }
    } else if (ev.event == "content_block_delta") {
      const Json* d = j.find("delta");
      if (j.get_int("index", -1) != 0 || !d ||
          d->get_string("type") != "text_delta") {
        anthropic_ok = false;
      } else {
        anthropic_text += d->get_string("text");
      }
    } else if (ev.event == "content_block_stop") {
      if (j.get_int("index", -1) != 0) anthropic_ok = false;
    } else if (ev.event == "message_delta") {
      const Json* d = j.find("delta");
      const Json* u = j.find("usage");
      if (!d || d->get_string("stop_reason") != "end_turn" || !u ||
          u->get_int("output_tokens", 0) != 2) {
        anthropic_ok = false;
      }
    }
  }
  check(anthropic_ok, "Anthropic SSE event payload types/usage");
  check(anthropic_text == "fake-answer",
        "Anthropic SSE content_block_delta text concatenates");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "messages stream payload");
  const std::string expected_stream_prompt =
      "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
      "<|im_start|>system\nsys array<|im_end|>\n"
      "<|im_start|>user\ngo<|im_end|>\n"
      "<|im_start|>assistant\n<think></think>";
  check(step_j.get_string("prompt") == expected_stream_prompt,
        "Anthropic system content blocks mapped to system prefix");

  // ---- Anthropic Messages thinking mode ----------------------------------
  engine_set_reply_text("step1</think>\nfinal");
  const std::string anth_think_body =
      R"({"model":"claude-think","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":128},"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"thinking","thinking":"old"},{"type":"text","text":"ok"}]},{"role":"user","content":"again"}]})";
  HttpReply anth_think = http_request(
      port, "POST", "/v1/messages", anth_think_body, x_api_key());
  check(anth_think.status == 200, "Anthropic thinking request ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "anthropic think payload");
  const std::string expected_anth_think_prompt =
      "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
      "<|im_start|>user\nhi<|im_end|>\n"
      "<|im_start|>assistant\n<think>old</think>ok<|im_end|>\n"
      "<|im_start|>user\nagain<|im_end|>\n"
      "<|im_start|>assistant\n<think>";
  check(step_j.get_string("prompt") == expected_anth_think_prompt,
        "Anthropic thinking enabled maps to high-effort template");
  Json anth_think_j = parse_json(anth_think.body, "anthropic think response");
  const Json* ac = anth_think_j.find("content");
  check(ac && ac->is_array() && ac->array_value.size() == 2 &&
            ac->array_value[0].get_string("type") == "thinking" &&
            ac->array_value[0].get_string("thinking") == "step1" &&
            ac->array_value[1].get_string("type") == "text" &&
            ac->array_value[1].get_string("text") == "final",
        "Anthropic response includes thinking block then text block");

  HttpReply anth_think_stream = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"claude-think-stream","max_tokens":64,"stream":true,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]})",
      x_api_key());
  check(anth_think_stream.status == 200, "Anthropic thinking stream ok");
  std::vector<SseEvent> ath_events = parse_sse(anth_think_stream.body);
  const std::vector<std::string> expected_think_events = {
      "message_start", "content_block_start", "content_block_delta",
      "content_block_stop", "content_block_start", "content_block_delta",
      "content_block_stop", "message_delta", "message_stop"};
  std::vector<std::string> ath_names;
  for (const SseEvent& ev : ath_events) ath_names.push_back(ev.event);
  check(ath_names == expected_think_events,
        "Anthropic thinking SSE event order (thinking + text blocks)");
  std::string ath_thinking_text;
  std::string ath_text_text;
  bool ath_ok = ath_events.size() == expected_think_events.size();
  for (const SseEvent& ev : ath_events) {
    Json j;
    std::string err;
    if (!si_export::json_parse(ev.data, j, &err)) { ath_ok = false; continue; }
    if (ev.event == "content_block_start") {
      const Json* cb = j.find("content_block");
      const int idx = static_cast<int>(j.get_int("index", -1));
      if (!cb) { ath_ok = false; continue; }
      if (idx == 0 && (cb->get_string("type") != "thinking" ||
                       !cb->has("signature"))) ath_ok = false;
      if (idx == 1 && cb->get_string("type") != "text") ath_ok = false;
    } else if (ev.event == "content_block_delta") {
      const Json* d = j.find("delta");
      const int idx = static_cast<int>(j.get_int("index", -1));
      if (!d) { ath_ok = false; continue; }
      if (idx == 0 && d->get_string("type") == "thinking_delta")
        ath_thinking_text += d->get_string("thinking", "");
      else if (idx == 1 && d->get_string("type") == "text_delta")
        ath_text_text += d->get_string("text", "");
      else ath_ok = false;
    }
  }
  check(ath_ok && ath_thinking_text == "step1" && ath_text_text == "final",
        "Anthropic thinking SSE thinking_delta + text_delta contents");

  HttpReply anth_think_off = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"claude-off","max_tokens":32,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]})",
      x_api_key());
  check(anth_think_off.status == 200, "Anthropic thinking disabled ok");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "anthropic thinking off payload");
  check(step_j.get_string("prompt") ==
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        "Anthropic thinking disabled renders off template");
  HttpReply anth_think_bad = http_request(
      port, "POST", "/v1/messages",
      R"({"model":"claude-bad","max_tokens":32,"thinking":{"type":"bogus"},"messages":[{"role":"user","content":"hi"}]})",
      x_api_key());
  check(anth_think_bad.status == 400, "invalid Anthropic thinking.type -> 400");
  engine_set_reply_text("fake-answer");

  // ---- Native engine passthrough -----------------------------------------
  const std::string native_step =
      R"({"prompt":"native-step","max_tokens":3,"token_id":7})";
  HttpReply eng_step =
      http_request(port, "POST", "/v1/engine/step", native_step, bearer());
  check(eng_step.status == 200, "POST /v1/engine/step 200");
  Json eng_step_j = parse_json(eng_step.body, "engine step passthrough");
  check(eng_step_j.get_string("mode") == "generate" &&
            eng_step_j.get_string("text") == "fake-answer",
        "engine raw JSON returned unchanged");
  snap = engine_snapshot();
  check(snap.method == "step" && snap.payload == native_step,
        "POST /v1/engine/step forwards raw body");
  HttpReply eng_info =
      http_request(port, "GET", "/v1/engine/info", "", bearer());
  check(eng_info.status == 200 &&
            parse_json(eng_info.body, "engine info").get_string("plugin") ==
                "fake-engine",
        "GET /v1/engine/info passthrough");
  snap = engine_snapshot();
  check(snap.method == "info" && snap.payload.empty(),
        "GET /v1/engine/info sends empty payload");
  HttpReply eng_state =
      http_request(port, "GET", "/v1/engine/state", "", bearer());
  check(eng_state.status == 200 &&
            parse_json(eng_state.body, "engine state").get_bool("loaded", false),
        "GET /v1/engine/state passthrough");
  HttpReply eng_call = http_request(
      port, "POST", "/v1/engine", R"({"method":"state","payload":{}})", bearer());
  check(eng_call.status == 200, "POST /v1/engine method/payload 200");
  snap = engine_snapshot();
  check(snap.method == "state" && snap.payload == "{}",
        "POST /v1/engine forwards payload object");
  HttpReply eng_call_step = http_request(
      port, "POST", "/v1/engine",
      R"({"method":"step","payload":{"prompt":"rpc-engine","max_tokens":1}})",
      bearer());
  check(eng_call_step.status == 200, "POST /v1/engine step 200");
  snap = engine_snapshot();
  step_j = parse_json(snap.payload, "engine call step payload");
  check(snap.method == "step" &&
            step_j.get_string("prompt") == "rpc-engine" &&
            step_j.get_int("max_tokens", 0) == 1,
        "POST /v1/engine serializes payload object");

  // ---- Clevis RPC provide methods ----------------------------------------
  RpcResult rpc_models = rpc("models", "");
  check(rpc_models.ok &&
            parse_json(rpc_models.body, "rpc models").get_string("object") ==
                "list",
        "RPC models");
  RpcResult rpc_chat = rpc(
      "chat_completions",
      R"({"messages":[{"role":"user","content":"rpc chat"}],"max_tokens":2})");
  check(rpc_chat.ok &&
            parse_json(rpc_chat.body, "rpc chat").get_string("object") ==
                "chat.completion",
        "RPC chat_completions non-stream JSON");
  RpcResult rpc_chat_stream = rpc(
      "chat_completions",
      R"({"messages":[{"role":"user","content":"rpc stream"}],"stream":true})");
  check(rpc_chat_stream.ok &&
            rpc_chat_stream.body.find("chat.completion.chunk") !=
                std::string::npos &&
            rpc_chat_stream.body.find("data: [DONE]") != std::string::npos,
        "RPC chat_completions stream returns OpenAI SSE text");
  RpcResult rpc_comp =
      rpc("completions", R"({"prompt":"rpc prompt","max_tokens":2})");
  check(rpc_comp.ok &&
            parse_json(rpc_comp.body, "rpc comp").get_string("object") ==
                "text_completion",
        "RPC completions non-stream JSON");
  RpcResult rpc_msg = rpc(
      "messages",
      R"({"messages":[{"role":"user","content":"rpc msg"}],"max_tokens":3})");
  check(rpc_msg.ok &&
            parse_json(rpc_msg.body, "rpc msg").get_string("type") == "message",
        "RPC messages non-stream JSON");
  RpcResult rpc_msg_stream = rpc(
      "messages",
      R"({"messages":[{"role":"user","content":"rpc msg stream"}],"stream":true})");
  check(rpc_msg_stream.ok &&
            rpc_msg_stream.body.find("event: message_start") !=
                std::string::npos &&
            rpc_msg_stream.body.find("event: message_stop") !=
                std::string::npos,
        "RPC messages stream returns Anthropic SSE text");
  RpcResult rpc_eng = rpc("engine", R"({"method":"info","payload":{}})");
  check(rpc_eng.ok &&
            parse_json(rpc_eng.body, "rpc engine").get_string("plugin") ==
                "fake-engine",
        "RPC engine passthrough");
  RpcResult rpc_bad_json = rpc("chat_completions", "{bad");
  check(!rpc_bad_json.ok && rpc_bad_json.code == "INVALID_ARGUMENT",
        "RPC chat_completions invalid JSON -> INVALID_ARGUMENT");
  RpcResult rpc_bad_method = rpc("nope", "");
  check(!rpc_bad_method.ok && rpc_bad_method.code == "NOT_FOUND",
        "RPC unknown method -> NOT_FOUND");
  RpcResult rpc_health = rpc("health", "");
  check(rpc_health.ok &&
            parse_json(rpc_health.body, "rpc health").get_bool("ok", false),
        "RPC health");

  // ---- Error formats ------------------------------------------------------
  HttpReply bad_json =
      http_request(port, "POST", "/v1/chat/completions", "{bad", bearer());
  check(bad_json.status == 400, "invalid JSON body -> 400");
  Json bad_json_j = parse_json(bad_json.body, "400 body");
  const Json* bad_err = bad_json_j.find("error");
  check(bad_err &&
            bad_err->get_string("type") == "invalid_request_error" &&
            !bad_err->get_string("message").empty() &&
            bad_err->has("param") && bad_err->has("code"),
        "OpenAI-style 400 error JSON");
  HttpReply missing_msgs = http_request(
      port, "POST", "/v1/chat/completions", R"({"model":"x"})", bearer());
  check(missing_msgs.status == 400, "missing messages -> 400");
  HttpReply bad_role = http_request(
      port, "POST", "/v1/messages",
      R"({"messages":[{"role":"system","content":"x"}]})", bearer());
  check(bad_role.status == 400, "Anthropic invalid role -> 400");
  Json bad_role_j = parse_json(bad_role.body, "anthropic 400 body");
  check(bad_role_j.get_string("type") == "error" &&
            bad_role_j.find("error") &&
            bad_role_j.find("error")->get_string("type") ==
                "invalid_request_error",
        "Anthropic-style error JSON");
  HttpReply wrong_method =
      http_request(port, "GET", "/v1/chat/completions", "", bearer());
  check(wrong_method.status == 405, "GET /v1/chat/completions -> 405");
  HttpReply unknown =
      http_request(port, "GET", "/does-not-exist", "", bearer());
  check(unknown.status == 404, "unknown endpoint -> 404");
  HttpReply engine_unauth = http_request(port, "GET", "/v1/engine/info");
  check(engine_unauth.status == 401, "GET /v1/engine/info requires auth");

  // ---- Engine error propagation ------------------------------------------
  engine_set_fail(true, "BAD_REQUEST", "synthetic bad request");
  HttpReply eng_err = http_request(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"trigger"}]})", bearer());
  check(eng_err.status == 400, "engine BAD_REQUEST mapped to HTTP 400");
  Json eng_err_j = parse_json(eng_err.body, "engine error body");
  const Json* eng_err_obj = eng_err_j.find("error");
  check(eng_err_obj &&
            eng_err_obj->get_string("message").find("synthetic bad request") !=
                std::string::npos,
        "engine error message propagated");

  // ---- destroy closes the listener ---------------------------------------
  api.destroy(instance);
  check(wait_port_closed(port), "port closed after api.destroy()");

  // ---- listen:"off" disables HTTP ----------------------------------------
  void* off_instance =
      create_instance(R"({"listen":"off","model":"off-model"})");
  check(off_instance != nullptr, "create with listen=off");
  if (off_instance != nullptr) {
    RpcResult off_info = invoke_plugin(api, off_instance, 1000,
                                       "/shallow-infra/export", "info", "{}");
    check(off_info.ok, "listen off RPC info ok");
    Json off_j = parse_json(off_info.body, "off info");
    check(!off_j.get_bool("http", true) && off_j.get_int("port", -1) == 0 &&
              off_j.get_string("listen") == "off",
          "listen=off starts no HTTP thread/port");
    check(api.health(off_instance) == cp::STATUS_OK, "listen off health OK");
    api.destroy(off_instance);
  }

  // ---- thinking defaults from plugin config ------------------------------
  engine_set_reply_text("ok</think>done");
  void* think_cfg_instance = create_instance(
      R"({"listen":"off","model":"think-cfg","enable_thinking":true,"reasoning_effort":"low"})");
  check(think_cfg_instance != nullptr, "create with thinking config defaults");
  if (think_cfg_instance != nullptr) {
    RpcResult tc_rpc = invoke_plugin(
        api, think_cfg_instance, 1500, "/shallow-infra/export",
        "chat_completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":8})");
    check(tc_rpc.ok, "config thinking default RPC ok");
    snap = engine_snapshot();
    Json tc_payload = parse_json(snap.payload, "config thinking payload");
    check(tc_payload.get_string("prompt") ==
              "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
              "<|im_start|>user\nhi<|im_end|>\n"
              "<|im_start|>assistant\n<think>",
          "config enable_thinking/reasoning_effort defaults applied");
    Json tc_resp = parse_json(tc_rpc.body, "config thinking response");
    const Json* tc_choice = tc_resp.find("choices");
    if (tc_choice && tc_choice->is_array() && !tc_choice->array_value.empty()) {
      const Json* m = tc_choice->array_value[0].find("message");
      check(m && m->get_string("content") == "done" &&
                m->get_string("reasoning_content") == "ok",
            "config thinking default response reasoning split");
    } else {
      check(false, "config thinking response choices present");
    }
    api.destroy(think_cfg_instance);
  }
  engine_set_reply_text("fake-answer");

  // ---- env fallback when config omits fields -----------------------------
  ::setenv("SI_EXPORT_LISTEN", "off", 1);
  ::setenv("SI_EXPORT_API_KEY", "env-secret", 1);
  ::setenv("SI_EXPORT_MODEL", "env-model", 1);
  ::setenv("SI_EXPORT_ENABLE_THINKING", "true", 1);
  ::setenv("SI_EXPORT_REASONING_EFFORT", "medium", 1);
  void* env_instance = create_instance("{}");
  check(env_instance != nullptr, "create with empty config + env fallback");
  if (env_instance != nullptr) {
    RpcResult env_info = invoke_plugin(api, env_instance, 2000,
                                       "/shallow-infra/export", "info", "{}");
    check(env_info.ok, "env fallback RPC info ok");
    Json env_j = parse_json(env_info.body, "env info");
    check(!env_j.get_bool("http", true) && env_j.get_int("port", -1) == 0 &&
              env_j.get_string("model") == "env-model" &&
              env_j.get_bool("api_key_configured", false),
          "SI_EXPORT_LISTEN/API_KEY/MODEL env fallbacks applied");
    RpcResult env_chat = invoke_plugin(
        api, env_instance, 2001, "/shallow-infra/export",
        "chat_completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4})");
    check(env_chat.ok, "env thinking RPC call ok");
    snap = engine_snapshot();
    Json env_payload = parse_json(snap.payload, "env thinking payload");
    check(env_payload.get_string("prompt").find(
              "Reasoning effort is set to high.<|im_end|>") !=
              std::string::npos &&
              env_payload.get_string("prompt").size() >= 7 &&
              env_payload.get_string("prompt").compare(
                  env_payload.get_string("prompt").size() - 7, 7,
                  "<think>") == 0,
          "SI_EXPORT_ENABLE_THINKING/REASONING_EFFORT env fallbacks applied");
    api.destroy(env_instance);
  }
  ::unsetenv("SI_EXPORT_LISTEN");
  ::unsetenv("SI_EXPORT_API_KEY");
  ::unsetenv("SI_EXPORT_MODEL");
  ::unsetenv("SI_EXPORT_ENABLE_THINKING");
  ::unsetenv("SI_EXPORT_REASONING_EFFORT");

  dlclose(handle);
  std::printf("test_export_plugin: %s (%d failures)\n",
              g_fails == 0 ? "OK" : "FAIL", g_fails);
  return g_fails == 0 ? 0 : 1;
}
