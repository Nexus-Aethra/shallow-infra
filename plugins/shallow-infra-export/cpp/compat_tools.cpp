// OpenAI-compatible tool calling, stop sequences, response_format and
// sampling/parameter validation helpers for shallow-infra-export.
#include "compat_internal.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace si_export {
namespace detail {

namespace {

// Qwen4's chat template emits the tool-call open/close markers using the
// model's dedicated special tokens, which contain a zero-width space.
const std::string kToolOpen = std::string("<\xE2\x80\x8B") + "tool_call>";
const std::string kToolClose = std::string("</\xE2\x80\x8B") + "tool_call>";
const std::string kPlainToolOpen = "<" "tool_call>";
const std::string kPlainToolClose = "</" "tool_call>";

std::string strip_param_value(std::string v) {
  return trim_ws_copy(v);
}

std::string normalize_tool_definition(const Json& entry,
                                      const std::string& at,
                                      std::string* name_out) {
  const Json* fn = entry.find("function");
  const Json* fn_obj = nullptr;
  if (fn != nullptr) {
    if (!fn->is_object()) {
      fail(400, "invalid_request_error", at + ".function must be an object");
    }
    fn_obj = fn;
  } else {
    fn_obj = &entry;
  }
  if (!fn_obj->is_object()) {
    fail(400, "invalid_request_error", at + " must be an object");
  }
  const Json* name = fn_obj->find("name");
  if (!name || !name->is_string() || name->string_value.empty()) {
    fail(400, "invalid_request_error",
         at + " requires a non-empty function name");
  }
  *name_out = name->string_value;
  return "{\"type\":\"function\",\"function\":" + json_dump(*fn_obj) + "}";
}

void parse_tool_arguments(const Json* args, const std::string& at,
                          std::string* out) {
  if (args == nullptr || args->is_null()) {
    *out = "{}";
    return;
  }
  if (args->is_string()) {
    const std::string s = trim_ws_copy(args->string_value);
    if (s.empty()) {
      *out = "{}";
      return;
    }
    Json parsed;
    std::string err;
    if (!json_parse(s, parsed, &err) || !parsed.is_object()) {
      fail(400, "invalid_request_error",
           at + ".arguments must be a JSON object string");
    }
    *out = json_dump(parsed);
    return;
  }
  if (args->is_object()) {
    *out = json_dump(*args);
    return;
  }
  fail(400, "invalid_request_error",
       at + ".arguments must be a JSON object or object string");
}

bool parse_tool_call_block(const std::string& raw, ToolCall* call) {
  const std::string b = trim_ws_copy(raw);
  const std::string prefix = "<function=";
  if (b.rfind(prefix, 0) != 0) return false;
  const size_t name_end = b.find('>', prefix.size());
  if (name_end == std::string::npos) return false;
  const std::string name =
      trim_ws_copy(b.substr(prefix.size(), name_end - prefix.size()));
  if (name.empty()) return false;
  const std::string fn_close = "</function>";
  const size_t fn_end = b.find(fn_close, name_end + 1);
  if (fn_end == std::string::npos) return false;
  const std::string body = b.substr(name_end + 1, fn_end - (name_end + 1));
  Json args = Json::object();
  size_t pos = 0;
  const std::string p_open = "<parameter=";
  const std::string p_close = "</parameter>";
  while (pos < body.size()) {
    const size_t q = body.find(p_open, pos);
    if (q == std::string::npos) {
      if (!trim_ws_copy(body.substr(pos)).empty()) return false;
      break;
    }
    if (!trim_ws_copy(body.substr(pos, q - pos)).empty()) return false;
    const size_t key_end = body.find('>', q + p_open.size());
    if (key_end == std::string::npos) return false;
    const std::string key = trim_ws_copy(
        body.substr(q + p_open.size(), key_end - (q + p_open.size())));
    if (key.empty()) return false;
    const size_t value_end = body.find(p_close, key_end + 1);
    if (value_end == std::string::npos) return false;
    const std::string value = strip_param_value(
        body.substr(key_end + 1, value_end - (key_end + 1)));
    Json parsed;
    std::string err;
    if (!value.empty() && json_parse(value, parsed, &err)) {
      args.set(key, std::move(parsed));
    } else {
      args.set(key, Json::string(value));
    }
    pos = value_end + p_close.size();
  }
  call->name = name;
  call->arguments = json_dump(args);
  return true;
}

}  // namespace

void validate_sampling_params(const Json& req) {
  auto check_number = [&](const char* key, bool allow_null) -> const Json* {
    const Json* v = req.find(key);
    if (!v) return nullptr;
    if (v->is_null()) {
      if (allow_null) return nullptr;
      fail(400, "invalid_request_error",
           std::string("'") + key + "' must be a number");
    }
    if (!v->is_number()) {
      fail(400, "invalid_request_error",
           std::string("'") + key + "' must be a number");
    }
    return v;
  };
  check_number("temperature", true);
  const Json* top_p = check_number("top_p", true);
  if (top_p && (top_p->as_double(0.0) < 0.0 || top_p->as_double(0.0) > 1.0)) {
    fail(400, "invalid_request_error", "'top_p' must be in 0..1");
  }
  const Json* top_k = check_number("top_k", true);
  if (top_k && top_k->as_int(0) < 0) {
    fail(400, "invalid_request_error", "'top_k' must be >= 0");
  }
  check_number("seed", true);
  check_number("presence_penalty", true);
  check_number("frequency_penalty", true);
  check_number("repetition_penalty", true);
  if (const Json* n = req.find("n"); n && !n->is_null()) {
    if (!n->is_number() || n->as_int(0) < 1) {
      fail(400, "invalid_request_error", "'n' must be a positive integer");
    }
    if (n->as_int(1) != 1) {
      fail(400, "invalid_request_error", "'n' > 1 is not supported");
    }
  }
  if (const Json* lp = req.find("logprobs"); lp && !lp->is_null()) {
    if (!lp->is_bool()) {
      fail(400, "invalid_request_error", "'logprobs' must be a boolean");
    }
  }
  if (const Json* tlp = req.find("top_logprobs"); tlp && !tlp->is_null()) {
    if (!tlp->is_number() || tlp->as_int(0) < 0 || tlp->as_int(0) > 20) {
      fail(400, "invalid_request_error",
           "'top_logprobs' must be an integer in 0..20");
    }
  }
}

std::vector<std::string> parse_stop_sequences(const Json& req,
                                              const char* key) {
  std::vector<std::string> out;
  const Json* v = req.find(key);
  if (!v || v->is_null()) return out;
  auto add = [&](const Json& item, const std::string& where) {
    if (!item.is_string()) {
      fail(400, "invalid_request_error", where + " entries must be strings");
    }
    if (item.string_value.empty()) {
      fail(400, "invalid_request_error", where + " entries must be non-empty");
    }
    out.push_back(item.string_value);
  };
  if (v->is_string()) {
    add(*v, key);
  } else if (v->is_array()) {
    for (size_t i = 0; i < v->array_value.size(); ++i) {
      add(v->array_value[i],
          std::string(key) + "[" + std::to_string(i) + "]");
    }
  } else {
    fail(400, "invalid_request_error",
         std::string("'") + key + "' must be a string or an array of strings");
  }
  return out;
}

bool parse_stream_include_usage(const Json& req) {
  const Json* v = req.find("stream_options");
  if (!v || v->is_null()) return false;
  if (!v->is_object()) {
    fail(400, "invalid_request_error", "'stream_options' must be an object");
  }
  const Json* iu = v->find("include_usage");
  if (!iu || iu->is_null()) return false;
  if (!iu->is_bool()) {
    fail(400, "invalid_request_error",
         "'stream_options.include_usage' must be a boolean");
  }
  return iu->bool_value;
}

std::string parse_response_format_instruction(const Json& req) {
  const Json* rf = req.find("response_format");
  if (!rf || rf->is_null()) return "";
  if (!rf->is_object()) {
    fail(400, "invalid_request_error", "'response_format' must be an object");
  }
  const Json* type = rf->find("type");
  if (!type || !type->is_string() || type->string_value.empty()) {
    fail(400, "invalid_request_error",
         "'response_format.type' is required and must be a string");
  }
  if (type->string_value == "text") return "";
  if (type->string_value == "json_object") {
    return "Respond with a single valid JSON object only. Do not wrap it in "
           "markdown code fences or include any text outside the JSON object.";
  }
  if (type->string_value == "json_schema") {
    const Json* js = rf->find("json_schema");
    if (!js || !js->is_object()) {
      fail(400, "invalid_request_error",
           "'response_format.json_schema' must be an object");
    }
    const Json* schema = js->find("schema");
    if (!schema || !schema->is_object()) {
      fail(400, "invalid_request_error",
           "'response_format.json_schema.schema' must be an object");
    }
    std::string instruction =
        "Respond with a single valid JSON value that conforms to this JSON "
        "schema:\n" +
        json_dump(*schema);
    const std::string name = js->get_string("name", "");
    if (!name.empty()) instruction += "\nSchema name: " + name;
    instruction +=
        "\nOutput only the JSON value with no markdown code fences or extra text.";
    return instruction;
  }
  fail(400, "invalid_request_error",
       "unsupported response_format.type: " + type->string_value);
}

ToolOptions parse_tool_options(const Json& req) {
  ToolOptions opt;
  const Json* tools = req.find("tools");
  const Json* funcs = req.find("functions");
  if (tools && !tools->is_null()) {
    if (!tools->is_array()) {
      fail(400, "invalid_request_error", "'tools' must be an array");
    }
    opt.tools_present = true;
    for (size_t i = 0; i < tools->array_value.size(); ++i) {
      const Json& entry = tools->array_value[i];
      const std::string at = "tools[" + std::to_string(i) + "]";
      if (!entry.is_object()) {
        fail(400, "invalid_request_error", at + " must be an object");
      }
      std::string name;
      opt.definitions.push_back(normalize_tool_definition(entry, at, &name));
      opt.names.push_back(name);
    }
  } else if (funcs && !funcs->is_null()) {
    if (!funcs->is_array()) {
      fail(400, "invalid_request_error", "'functions' must be an array");
    }
    opt.tools_present = true;
    for (size_t i = 0; i < funcs->array_value.size(); ++i) {
      const Json& entry = funcs->array_value[i];
      const std::string at = "functions[" + std::to_string(i) + "]";
      if (!entry.is_object()) {
        fail(400, "invalid_request_error", at + " must be an object");
      }
      std::string name;
      opt.definitions.push_back(normalize_tool_definition(entry, at, &name));
      opt.names.push_back(name);
    }
  }
  if (req.has("parallel_tool_calls")) {
    const Json* p = req.find("parallel_tool_calls");
    if (!p->is_null()) {
      if (!p->is_bool()) {
        fail(400, "invalid_request_error",
             "'parallel_tool_calls' must be a boolean");
      }
      opt.parallel_tool_calls = p->bool_value;
    }
  }
  bool has_choice = false;
  std::string choice_str = "auto";
  std::string choice_name;
  auto read_choice_obj = [&](const Json& tc, const std::string& where) {
    if (tc.has("type")) {
      const Json* t = tc.find("type");
      if (!t->is_string() || (t->string_value != "function" &&
                              t->string_value != "auto")) {
        fail(400, "invalid_request_error",
             where + ".type must be 'function'");
      }
      if (t->string_value == "auto") return;
    }
    const Json* fn = tc.find("function");
    const Json* nm = nullptr;
    if (fn) {
      if (!fn->is_object()) {
        fail(400, "invalid_request_error",
             where + ".function must be an object");
      }
      nm = fn->find("name");
    } else {
      nm = tc.find("name");
    }
    if (!nm || !nm->is_string() || nm->string_value.empty()) {
      fail(400, "invalid_request_error",
           where + " requires a non-empty function name");
    }
    choice_name = nm->string_value;
  };
  const Json* tc = req.find("tool_choice");
  if (tc && !tc->is_null()) {
    has_choice = true;
    if (tc->is_string()) {
      choice_str = tc->string_value;
    } else if (tc->is_object()) {
      read_choice_obj(*tc, "tool_choice");
    } else {
      fail(400, "invalid_request_error",
           "'tool_choice' must be a string or an object");
    }
  } else {
    const Json* fc = req.find("function_call");
    if (fc && !fc->is_null()) {
      has_choice = true;
      if (fc->is_string()) {
        choice_str = fc->string_value;
      } else if (fc->is_object()) {
        read_choice_obj(*fc, "function_call");
      } else {
        fail(400, "invalid_request_error",
             "'function_call' must be a string or an object");
      }
    }
  }
  if (has_choice) {
    if (choice_str != "auto" && choice_str != "none" &&
        choice_str != "required") {
      fail(400, "invalid_request_error",
           "'tool_choice' must be auto, none, required, or an object");
    }
  }
  if (!opt.tools_present) {
    if (choice_str == "required" && has_choice) {
      fail(400, "invalid_request_error",
           "'tool_choice' is 'required' but no tools were provided");
    }
    if (!choice_name.empty()) {
      fail(400, "invalid_request_error",
           "tool_choice references a function but no tools were provided");
    }
    opt.enabled = false;
    return opt;
  }
  if (has_choice && choice_str == "none") {
    opt.enabled = false;
    opt.definitions.clear();
    opt.names.clear();
    return opt;
  }
  if (!choice_name.empty()) {
    size_t keep = opt.names.size();
    for (size_t i = 0; i < opt.names.size(); ++i) {
      if (opt.names[i] == choice_name) {
        keep = i;
        break;
      }
    }
    if (keep == opt.names.size()) {
      fail(400, "invalid_request_error",
           "tool_choice references unknown function: " + choice_name);
    }
    const std::string def = opt.definitions[keep];
    opt.definitions.clear();
    opt.definitions.push_back(def);
    opt.names.clear();
    opt.names.push_back(choice_name);
    opt.forced_name = choice_name;
    opt.enabled = true;
    return opt;
  }
  if (has_choice && choice_str == "required") opt.require_call = true;
  opt.enabled = true;
  return opt;
}

std::string render_tools_prompt_block(const ToolOptions& tools) {
  std::string out =
      "# Tools\n\nYou may call one or more functions to assist with the user "
      "query.\n\nYou are provided with function signatures within "
      "<tools></tools> XML tags:\n<tools>\n";
  for (const std::string& def : tools.definitions) {
    out += def;
    out += "\n";
  }
  out +=
      "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
  out += kToolOpen;
  out +=
      "\n<function={function-name}>\n<parameter={parameter-name}>\n"
      "{parameter-value}\n</parameter>\n</function>\n";
  out += kToolClose;
  if (tools.require_call) {
    out += "\n\nYou must call one of the provided functions.";
  }
  if (!tools.forced_name.empty()) {
    out += "\n\nYou must call the function named " + tools.forced_name + ".";
  }
  return out;
}

std::string render_tool_calls_prompt(const std::vector<ToolCall>& calls) {
  std::string out;
  for (const ToolCall& call : calls) {
    out += kToolOpen;
    out += "\n<function=" + call.name + ">\n";
    Json args;
    std::string err;
    if (json_parse(call.arguments, args, &err) && args.is_object()) {
      for (const auto& kv : args.object_value) {
        out += "<parameter=" + kv.first + ">\n";
        if (kv.second.is_string()) {
          out += kv.second.string_value;
        } else {
          out += json_dump(kv.second);
        }
        out += "\n</parameter>\n";
      }
    }
    out += "</function>\n";
    out += kToolClose;
  }
  return out;
}

void parse_tool_calls_field(const Json& item, std::vector<ToolCall>& out,
                            const std::string& at) {
  const Json* tcs = item.find("tool_calls");
  if (tcs && !tcs->is_null()) {
    if (!tcs->is_array()) {
      fail(400, "invalid_request_error", at + ".tool_calls must be an array");
    }
    for (size_t i = 0; i < tcs->array_value.size(); ++i) {
      const Json& tc = tcs->array_value[i];
      const std::string where = at + ".tool_calls[" + std::to_string(i) + "]";
      if (!tc.is_object()) {
        fail(400, "invalid_request_error", where + " must be an object");
      }
      ToolCall call;
      const Json* id = tc.find("id");
      if (id && !id->is_null()) {
        if (!id->is_string()) {
          fail(400, "invalid_request_error", where + ".id must be a string");
        }
        call.id = id->string_value;
      }
      const Json* fn = tc.find("function");
      if (fn) {
        if (!fn->is_object()) {
          fail(400, "invalid_request_error",
               where + ".function must be an object");
        }
        const Json* name = fn->find("name");
        if (!name || !name->is_string() || name->string_value.empty()) {
          fail(400, "invalid_request_error",
               where + ".function.name must be a non-empty string");
        }
        call.name = name->string_value;
        parse_tool_arguments(fn->find("arguments"), where + ".function",
                             &call.arguments);
      } else {
        const Json* name = tc.find("name");
        if (!name || !name->is_string() || name->string_value.empty()) {
          fail(400, "invalid_request_error",
               where + " requires a non-empty function name");
        }
        call.name = name->string_value;
        parse_tool_arguments(tc.find("arguments"), where, &call.arguments);
      }
      out.push_back(std::move(call));
    }
  }
  const Json* fc = item.find("function_call");
  if (fc && !fc->is_null()) {
    if (!fc->is_object()) {
      fail(400, "invalid_request_error", at + ".function_call must be an object");
    }
    ToolCall call;
    const Json* name = fc->find("name");
    if (!name || !name->is_string() || name->string_value.empty()) {
      fail(400, "invalid_request_error",
           at + ".function_call.name must be a non-empty string");
    }
    call.name = name->string_value;
    parse_tool_arguments(fc->find("arguments"), at + ".function_call",
                         &call.arguments);
    out.push_back(std::move(call));
  }
}

void reorder_tool_messages(std::vector<Message>& messages) {
  size_t i = 0;
  while (i < messages.size()) {
    if (messages[i].role != "tool") {
      ++i;
      continue;
    }
    const size_t start = i;
    while (i < messages.size() && messages[i].role == "tool") ++i;
    const size_t end = i;
    if (start == 0) continue;
    const Message& prev = messages[start - 1];
    if (prev.role != "assistant" || prev.tool_calls.empty()) continue;
    std::map<std::string, size_t> pos;
    for (size_t j = 0; j < prev.tool_calls.size(); ++j) {
      const std::string& id = prev.tool_calls[j].id;
      if (!id.empty() && pos.find(id) == pos.end()) pos[id] = j;
    }
    bool all_resolved = true;
    for (size_t k = start; k < end; ++k) {
      if (messages[k].tool_call_id.empty() ||
          pos.find(messages[k].tool_call_id) == pos.end()) {
        all_resolved = false;
        break;
      }
    }
    if (!all_resolved) continue;
    std::stable_sort(messages.begin() + static_cast<long>(start),
                     messages.begin() + static_cast<long>(end),
                     [&](const Message& a, const Message& b) {
                       return pos[a.tool_call_id] < pos[b.tool_call_id];
                     });
  }
}

ParsedAssistantOutput parse_assistant_tool_calls(const std::string& content) {
  ParsedAssistantOutput out;
  if (content.find("tool_call>") == std::string::npos) {
    out.content = content;
    return out;
  }
  std::string text;
  size_t pos = 0;
  while (pos < content.size()) {
    const size_t o1 = content.find(kToolOpen, pos);
    const size_t o2 = content.find(kPlainToolOpen, pos);
    size_t open_pos = std::string::npos;
    size_t open_len = 0;
    if (o1 != std::string::npos && (o2 == std::string::npos || o1 <= o2)) {
      open_pos = o1;
      open_len = kToolOpen.size();
    } else if (o2 != std::string::npos) {
      open_pos = o2;
      open_len = kPlainToolOpen.size();
    }
    if (open_pos == std::string::npos) {
      text += content.substr(pos);
      break;
    }
    text += content.substr(pos, open_pos - pos);
    const size_t c1 = content.find(kToolClose, open_pos + open_len);
    const size_t c2 = content.find(kPlainToolClose, open_pos + open_len);
    size_t close_pos = std::string::npos;
    size_t close_len = 0;
    if (c1 != std::string::npos && (c2 == std::string::npos || c1 <= c2)) {
      close_pos = c1;
      close_len = kToolClose.size();
    } else if (c2 != std::string::npos) {
      close_pos = c2;
      close_len = kPlainToolClose.size();
    }
    if (close_pos == std::string::npos) {
      text += content.substr(open_pos);
      break;
    }
    const std::string body =
        content.substr(open_pos + open_len, close_pos - (open_pos + open_len));
    ToolCall call;
    if (parse_tool_call_block(body, &call)) {
      call.id = make_id("call_");
      out.tool_calls.push_back(std::move(call));
    } else {
      text += content.substr(open_pos, close_pos + close_len - open_pos);
    }
    pos = close_pos + close_len;
  }
  if (out.tool_calls.empty()) {
    out.content = content;
    return out;
  }
  out.content = trim_ws_copy(text);
  return out;
}

bool truncate_at_stop(std::string& text,
                      const std::vector<std::string>& stops,
                      std::string* matched) {
  size_t best = std::string::npos;
  const std::string* best_stop = nullptr;
  for (const std::string& stop : stops) {
    if (stop.empty()) continue;
    const size_t p = text.find(stop);
    if (p != std::string::npos &&
        (best == std::string::npos || p < best)) {
      best = p;
      best_stop = &stop;
    }
  }
  if (best == std::string::npos || !best_stop) return false;
  text.resize(best);
  if (matched) *matched = *best_stop;
  return true;
}

std::string tool_calls_json(const std::vector<ToolCall>& calls) {
  Json arr = Json::array();
  for (const ToolCall& call : calls) {
    Json obj = Json::object();
    obj.set("id", Json::string(call.id));
    obj.set("type", Json::string("function"));
    Json fn = Json::object();
    fn.set("name", Json::string(call.name));
    fn.set("arguments", Json::string(call.arguments));
    obj.set("function", std::move(fn));
    arr.push(std::move(obj));
  }
  return json_dump(arr);
}

std::string tool_calls_delta_json(const std::vector<ToolCall>& calls) {
  Json arr = Json::array();
  for (size_t i = 0; i < calls.size(); ++i) {
    const ToolCall& call = calls[i];
    Json obj = Json::object();
    obj.set("index", Json::integer(static_cast<long long>(i)));
    obj.set("id", Json::string(call.id));
    obj.set("type", Json::string("function"));
    Json fn = Json::object();
    fn.set("name", Json::string(call.name));
    fn.set("arguments", Json::string(call.arguments));
    obj.set("function", std::move(fn));
    arr.push(std::move(obj));
  }
  Json delta = Json::object();
  delta.set("tool_calls", std::move(arr));
  return json_dump(delta);
}

}  // namespace detail
}  // namespace si_export
