// CPU-only contract test for OpenAI-compatible tool calling, stop sequences,
// response_format, stream_options and /v1/openai aliases.
#include "test_support.hpp"

#include <dlfcn.h>

#define ZWSP "\xE2\x80\x8B"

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
  check(entry != nullptr, "exports clevis_plugin_entry");
  if (!entry) return 1;
  cp::PluginApi api = entry();
  cp::HostApi host{};
  host.abi_version = cp::ABI_VERSION;
  host.invoke = &fake_invoke;
  const std::string config =
      R"({"listen":"127.0.0.1:0","api_key":"test-secret","model":"test-model","engine_service":"/shallow-infra/engine","model_dir":"/tmp/fake-model","gpu":false,"threads":2})";
  void* instance = api.create(&host, nullptr,
                              reinterpret_cast<const std::uint8_t*>(config.data()),
                              config.size());
  if (!instance) {
    std::fprintf(stderr, "plugin create failed\n");
    return 1;
  }
  std::uint64_t rpc_id = 1;
  RpcResult info =
      invoke_plugin(api, instance, rpc_id++, "/shallow-infra/export", "info", "{}");
  Json info_j = parse_json(info.body, "RPC info");
  const int port = static_cast<int>(info_j.get_int("port", 0));
  if (port <= 0) {
    check(false, "ephemeral port");
    return 1;
  }
  auto post = [&](const std::string& path, const std::string& body) {
    return http_request(port, "POST", path, body, bearer());
  };
  auto engine_payload = [&]() {
    EngineSnapshot snap = engine_snapshot();
    return parse_json(snap.payload, "engine step payload");
  };

  const std::string tools_json =
      R"([{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},{"type":"function","function":{"name":"get_time","description":"Get time","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}])";

  // ---- tool definitions render into the Qwen4 system prompt ----------------
  engine_set_reply_text("It is sunny.");
  {
    const std::string body =
        std::string(R"({"model":"test-model","messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"tools":)") +
        tools_json + "}";
    HttpReply reply = post("/v1/chat/completions", body);
    check(reply.status == 200, "tools request 200");
    Json j = parse_json(reply.body, "tools plain response");
    const Json* choices = j.find("choices");
    check(choices && choices->is_array() && !choices->array_value.empty() &&
              choices->array_value[0].get_string("finish_reason") == "stop" &&
              choices->array_value[0].find("message")->get_string("content") ==
                  "It is sunny.",
          "tools request returns normal content");
    Json step = engine_payload();
    const std::string prompt = step.get_string("prompt", "");
    check(prompt.find("# Tools\n\nYou may call one or more functions to assist "
                      "with the user query.") != std::string::npos,
          "tools header rendered");
    check(prompt.find("<tools>\n{\"type\":\"function\",\"function\":") !=
              std::string::npos,
          "tool definition JSON rendered with <tools> wrapper");
    check(prompt.find("\"name\":\"get_weather\"") != std::string::npos &&
              prompt.find("\"name\":\"get_time\"") != std::string::npos,
          "both tool definitions rendered");
    check(prompt.find(std::string("<" ZWSP "tool_call>\n<function={function-name}>\n"
                                  "<parameter={parameter-name}>")) !=
              std::string::npos,
          "tool call format instruction rendered with special token");
    check(prompt.find("<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n"
                      "<|im_start|>assistant\n<think></think>") !=
              std::string::npos,
          "tools prompt ends with user + assistant generation prefix");
  }

  // ---- non-stream tool call parsing --------------------------------------
  const std::string weather_call =
      std::string("<" ZWSP "tool_call>\n<function=get_weather>\n"
                  "<parameter=city>\nParis\n</parameter>\n"
                  "<parameter=days>\n2\n</parameter>\n"
                  "</function>\n</" ZWSP "tool_call>");
  engine_set_reply_text(weather_call);
  {
    const std::string body =
        std::string(R"({"messages":[{"role":"user","content":"weather"}],"max_tokens":32,"tools":)") +
        tools_json + "}";
    HttpReply reply = post("/v1/chat/completions", body);
    check(reply.status == 200, "tool call response 200");
    Json j = parse_json(reply.body, "tool call response");
    const Json* choices = j.find("choices");
    check(choices && choices->is_array() && !choices->array_value.empty(),
          "tool call choices present");
    if (choices && !choices->array_value.empty()) {
      const Json& c0 = choices->array_value[0];
      check(c0.get_string("finish_reason") == "tool_calls",
            "tool call finish_reason=tool_calls");
      const Json* msg = c0.find("message");
      check(msg && msg->find("content") && msg->find("content")->is_null(),
            "tool call message content=null");
      const Json* calls = msg ? msg->find("tool_calls") : nullptr;
      check(calls && calls->is_array() && calls->array_value.size() == 1,
            "one tool_call parsed");
      if (calls && calls->array_value.size() == 1) {
        const Json& tc = calls->array_value[0];
        check(tc.get_string("type") == "function" &&
                  !tc.get_string("id").empty(),
              "tool_call has id/type");
        const Json* fn = tc.find("function");
        check(fn && fn->get_string("name") == "get_weather",
              "tool_call function name");
        Json args = parse_json(fn ? fn->get_string("arguments") : "",
                               "tool call arguments");
        check(args.get_string("city") == "Paris" &&
                  args.get_int("days", 0) == 2,
              "tool_call arguments parsed with JSON type coercion");
      }
    }
  }

  // ---- multiple tool calls + parallel_tool_calls=false --------------------
  const std::string two_calls =
      std::string("<" ZWSP "tool_call>\n<function=get_time>\n"
                  "<parameter=tz>\nUTC\n</parameter>\n</function>\n</" ZWSP "tool_call>") +
      std::string("<" ZWSP "tool_call>\n<function=get_weather>\n"
                  "<parameter=city>\nRome\n</parameter>\n</function>\n</" ZWSP "tool_call>") +
      "tail text";
  engine_set_reply_text(two_calls);
  {
    const std::string body =
        std::string(R"({"messages":[{"role":"user","content":"both"}],"max_tokens":32,"tools":)") +
        tools_json + "}";
    HttpReply reply = post("/v1/chat/completions", body);
    Json j = parse_json(reply.body, "multi tool call response");
    const Json* choices = j.find("choices");
    const Json* msg =
        choices && !choices->array_value.empty()
            ? choices->array_value[0].find("message")
            : nullptr;
    const Json* calls = msg ? msg->find("tool_calls") : nullptr;
    check(calls && calls->array_value.size() == 2,
          "two parallel tool calls parsed");
    check(msg && msg->get_string("content") == "tail text",
          "text around tool calls preserved as content");
    if (calls && calls->array_value.size() == 2) {
      check(calls->array_value[0].get_string("id") !=
                calls->array_value[1].get_string("id"),
            "tool call ids are distinct");
    }
    const std::string limited_body =
        std::string(R"({"messages":[{"role":"user","content":"both"}],"max_tokens":32,"parallel_tool_calls":false,"tools":)") +
        tools_json + "}";
    HttpReply limited = post("/v1/chat/completions", limited_body);
    Json lj = parse_json(limited.body, "parallel false response");
    const Json* lchoices = lj.find("choices");
    const Json* lmsg =
        lchoices && !lchoices->array_value.empty()
            ? lchoices->array_value[0].find("message")
            : nullptr;
    const Json* lcalls = lmsg ? lmsg->find("tool_calls") : nullptr;
    check(lcalls && lcalls->array_value.size() == 1,
          "parallel_tool_calls=false limits to one call");
  }

  // ---- assistant tool_calls history + tool result ordering ----------------
  engine_set_reply_text("ok");
  {
    const Json tool_args_a = parse_json(R"({"x":"1"})", "args a");
    const Json tool_args_b = parse_json(R"({"y":2})", "args b");
    (void)tool_args_a;
    (void)tool_args_b;
    const std::string body = R"({"messages":[{"role":"user","content":"check both"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_a","type":"function","function":{"name":"fa","arguments":"{\"x\":\"1\"}"}},{"id":"call_b","type":"function","function":{"name":"fb","arguments":"{\"y\":2}"}}]},{"role":"tool","tool_call_id":"call_b","content":"B result"},{"role":"tool","tool_call_id":"call_a","content":"A result"}],"max_tokens":16})";
    HttpReply reply = post("/v1/chat/completions", body);
    check(reply.status == 200, "tool history request 200");
    const std::string prompt = engine_payload().get_string("prompt", "");
    const std::string expected_assistant =
        "<|im_start|>assistant\n<think></think>" +
        std::string("<" ZWSP "tool_call>\n<function=fa>\n<parameter=x>\n1\n</parameter>\n</function>\n</" ZWSP "tool_call>") +
        std::string("<" ZWSP "tool_call>\n<function=fb>\n<parameter=y>\n2\n</parameter>\n</function>\n</" ZWSP "tool_call>") +
        "<|im_end|>\n";
    check(prompt.find(expected_assistant) != std::string::npos,
          "assistant tool_calls history rendered per Qwen4 template");
    const std::string expected_tools =
        "<|im_start|>tool\nA result\n<|im_end|>\n"
        "<|im_start|>tool\nB result\n<|im_end|>\n";
    check(prompt.find(expected_tools) != std::string::npos,
          "tool results reordered by preceding tool_call ids");
  }

  // ---- tool_choice modes --------------------------------------------------
  engine_set_reply_text("done");
  {
    const std::string base =
        std::string(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":16,"tools":)") +
        tools_json;
    HttpReply none_reply =
        post("/v1/chat/completions", base + R"(,"tool_choice":"none"})");
    check(none_reply.status == 200, "tool_choice none 200");
    const std::string none_prompt = engine_payload().get_string("prompt", "");
    check(none_prompt.find("# Tools") == std::string::npos,
          "tool_choice none omits tools block");

    HttpReply req_reply =
        post("/v1/chat/completions", base + R"(,"tool_choice":"required"})");
    check(req_reply.status == 200, "tool_choice required 200");
    check(engine_payload().get_string("prompt", "").find(
              "You must call one of the provided functions.") !=
              std::string::npos,
          "tool_choice required injects instruction");

    HttpReply named_reply = post(
        "/v1/chat/completions",
        base + R"(,"tool_choice":{"type":"function","function":{"name":"get_time"}}})");
    check(named_reply.status == 200, "named tool_choice 200");
    const std::string named_prompt = engine_payload().get_string("prompt", "");
    check(named_prompt.find("\"name\":\"get_time\"") != std::string::npos &&
              named_prompt.find("\"name\":\"get_weather\"") == std::string::npos &&
              named_prompt.find("You must call the function named get_time.") !=
                  std::string::npos,
          "named tool_choice filters tools and injects instruction");

    HttpReply bad_reply = post(
        "/v1/chat/completions",
        base + R"(,"tool_choice":{"type":"function","function":{"name":"nope"}}})");
    check(bad_reply.status == 400, "unknown tool_choice function -> 400");
  }

  // ---- streaming tool call ------------------------------------------------
  engine_set_reply_text(weather_call);
  {
    const std::string body =
        std::string(R"({"messages":[{"role":"user","content":"weather"}],"max_tokens":32,"stream":true,"tools":)") +
        tools_json + "}";
    HttpReply reply = post("/v1/chat/completions", body);
    check(reply.status == 200 &&
              reply.headers["content-type"].find("text/event-stream") !=
                  std::string::npos,
          "tool call stream SSE");
    std::vector<SseEvent> events = parse_sse(reply.body);
    bool saw_tool_delta = false;
    bool saw_finish_tool = false;
    bool saw_done = false;
    for (const SseEvent& ev : events) {
      if (ev.data == "[DONE]") {
        saw_done = true;
        continue;
      }
      Json j = parse_json(ev.data, "tool stream chunk");
      const Json* ch = j.find("choices");
      if (!ch || !ch->is_array() || ch->array_value.empty()) continue;
      const Json& c0 = ch->array_value[0];
      const Json* delta = c0.find("delta");
      if (delta && delta->find("tool_calls")) {
        const Json* tcs = delta->find("tool_calls");
        if (tcs->is_array() && !tcs->array_value.empty()) {
          const Json& tc = tcs->array_value[0];
          const Json* fn = tc.find("function");
          if (fn && fn->get_string("name") == "get_weather" &&
              tc.get_int("index", -1) == 0) {
            saw_tool_delta = true;
          }
        }
      }
      const Json* fr = c0.find("finish_reason");
      if (fr && fr->is_string() && fr->string_value == "tool_calls") {
        saw_finish_tool = true;
      }
    }
    check(saw_tool_delta, "stream emits tool_calls delta chunk");
    check(saw_finish_tool, "stream finish_reason=tool_calls");
    check(saw_done, "tool stream ends with [DONE]");
  }

  // ---- stop sequences (OpenAI chat/completions) ---------------------------
  engine_set_reply_text("hello world END extra");
  {
    HttpReply reply = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stop":["END"]})");
    check(reply.status == 200, "stop request 200");
    Json j = parse_json(reply.body, "stop response");
    const Json& c0 = j.find("choices")->array_value[0];
    check(c0.find("message")->get_string("content") == "hello world " &&
              c0.get_string("finish_reason") == "stop",
          "stop sequence truncates content");
    HttpReply comp = post(
        "/v1/completions",
        R"({"prompt":"raw","max_tokens":16,"stop":"END"})");
    Json cj = parse_json(comp.body, "completions stop response");
    check(comp.status == 200 &&
              cj.find("choices")->array_value[0].get_string("text") ==
                  "hello world ",
          "completions stop string truncates text");
  }

  // ---- response_format ----------------------------------------------------
  engine_set_reply_text(R"({"ok":true})");
  {
    HttpReply reply = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"json"}],"max_tokens":16,"response_format":{"type":"json_object"}})");
    check(reply.status == 200, "response_format json_object 200");
    check(engine_payload().get_string("prompt", "").find(
              "Respond with a single valid JSON object only.") !=
              std::string::npos,
          "json_object adds system instruction");
    HttpReply schema = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"json"}],"max_tokens":16,"response_format":{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}})");
    check(schema.status == 200, "response_format json_schema 200");
    const std::string sprompt = engine_payload().get_string("prompt", "");
    check(sprompt.find("Schema name: answer") != std::string::npos &&
              sprompt.find("\"properties\":{\"ok\":{\"type\":\"boolean\"}}") !=
                  std::string::npos,
          "json_schema injects schema instruction");
    HttpReply bad = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"json"}],"max_tokens":16,"response_format":{"type":"bogus"}})");
    check(bad.status == 400, "unknown response_format type -> 400");
  }

  // ---- stream_options include_usage --------------------------------------
  engine_set_reply_text("fake-answer");
  {
    HttpReply reply = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":true,"stream_options":{"include_usage":true}})");
    check(reply.status == 200, "stream include_usage 200");
    std::vector<SseEvent> events = parse_sse(reply.body);
    bool saw_usage = false;
    for (const SseEvent& ev : events) {
      if (ev.data == "[DONE]") continue;
      Json j = parse_json(ev.data, "usage chunk");
      const Json* u = j.find("usage");
      if (u && u->is_object()) {
        const Json* ch = j.find("choices");
        if (ch && ch->is_array() && ch->array_value.empty() &&
            u->get_int("prompt_tokens", 0) == 3 &&
            u->get_int("completion_tokens", 0) == 2) {
          saw_usage = true;
        }
      }
    }
    check(saw_usage, "include_usage emits final usage chunk");
  }

  // ---- finish_reason=length and max_tokens clamp --------------------------
  engine_set_reply_text("abcd");
  {
    HttpReply reply = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2})");
    Json j = parse_json(reply.body, "length response");
    check(reply.status == 200 &&
              j.find("choices")->array_value[0].get_string("finish_reason") ==
                  "length",
          "finish_reason=length when completion reaches max_tokens");
    HttpReply clamp = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":99999})");
    check(clamp.status == 200,
          "max_tokens clamp request ok");
    check(engine_payload().get_int("max_tokens", 0) == 8192,
          "max_tokens clamped to 8192");
  }

  // ---- /v1/openai aliases -------------------------------------------------
  engine_set_reply_text("alias-ok");
  {
    HttpReply reply = post(
        "/v1/openai/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4})");
    check(reply.status == 200, "/v1/openai/chat/completions alias 200");
    Json j = parse_json(reply.body, "alias response");
    check(j.find("choices")->array_value[0].find("message")->get_string(
              "content") == "alias-ok",
          "alias chat response content");
    HttpReply models =
        http_request(port, "GET", "/v1/openai/models", "", bearer());
    check(models.status == 200, "/v1/openai/models alias 200");
  }

  // ---- completions array prompt ------------------------------------------
  engine_set_reply_text("same");
  {
    HttpReply reply = post(
        "/v1/completions",
        R"({"prompt":["p1","p2"],"max_tokens":4})");
    check(reply.status == 200, "completions array prompt 200");
    Json j = parse_json(reply.body, "completions array response");
    const Json* ch = j.find("choices");
    check(ch && ch->is_array() && ch->array_value.size() == 2 &&
              ch->array_value[1].get_int("index", -1) == 1 &&
              ch->array_value[1].get_string("text") == "same",
          "completions array prompt returns indexed choices");
  }

  // ---- Anthropic stop_sequences matched ----------------------------------
  engine_set_reply_text("abcSTOPxyz");
  {
    HttpReply reply = post(
        "/v1/messages",
        R"({"model":"claude","max_tokens":16,"stop_sequences":["STOP"],"messages":[{"role":"user","content":"hi"}]})");
    check(reply.status == 200, "anthropic stop_sequences request 200");
    Json j = parse_json(reply.body, "anthropic stop response");
    const Json* content = j.find("content");
    bool text_ok = false;
    if (content && content->is_array() && !content->array_value.empty()) {
      const Json* first = content->array_value[0].find("text");
      if (first && first->is_string() && first->string_value == "abc") {
        text_ok = true;
      }
    }
    check(text_ok && j.get_string("stop_reason") == "stop_sequence" &&
              j.get_string("stop_sequence") == "STOP",
          "anthropic stop_sequences truncates and reports stop_sequence");
  }

  // ---- invalid tool inputs ------------------------------------------------
  {
    HttpReply bad_tools = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"tools":"nope"})");
    check(bad_tools.status == 400, "tools non-array -> 400");
    HttpReply bad_name = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"tools":[{"type":"function","function":{"description":"no name"}}]})");
    check(bad_name.status == 400, "tool without name -> 400");
    HttpReply bad_args = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{bad"}}]}],"max_tokens":4})");
    check(bad_args.status == 400, "assistant tool_calls invalid arguments -> 400");
    HttpReply bad_n = post(
        "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"n":2})");
    check(bad_n.status == 400, "n>1 rejected explicitly");
  }

  api.destroy(instance);
  dlclose(handle);
  std::printf("test_export_tools: %s (%d failures)\n",
              g_fails ? "FAIL" : "OK", g_fails);
  return g_fails ? 1 : 0;
}
