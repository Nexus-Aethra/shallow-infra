// shallow-infra-export — HTTP/SSE (+ Clevis RPC) export plugin.
//
// Exposes three frontends on top of the single /shallow-infra/engine plugin:
//   1. OpenAI-compatible HTTP/SSE (/v1/chat/completions, /v1/completions)
//   2. Anthropic Messages-compatible HTTP/SSE (/v1/messages)
//   3. native /shallow-infra/engine passthrough (/v1/engine/<method>)
// It owns no model/memory/runtime state; engine calls go through the host
// invoke callback using bincode RpcRequest/RpcResponse frames.
#include "shallow_infra_export.hpp"

#include "../../common/cpp/clevis_plugin.hpp"
#include "compat.hpp"
#include "http_server.hpp"
#include "json.hpp"

#include <atomic>
#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sdk = clevis::sdk::shallow_infra_export;
namespace cp = clevis::plugin;
namespace sx = si_export;
using si_export::Json;

namespace {

std::string to_lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

std::string trim_ws(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                   s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

std::string env_string(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

bool parse_bool_text(const std::string& raw, bool& out) {
  const std::string v = to_lower(trim_ws(raw));
  if (v == "1" || v == "true" || v == "yes" || v == "on") {
    out = true;
    return true;
  }
  if (v == "0" || v == "false" || v == "no" || v == "off") {
    out = false;
    return true;
  }
  return false;
}

std::string normalize_api_path(const std::string& path) {
  const std::string p1 = "/v1/openai/";
  if (path.compare(0, p1.size(), p1) == 0) return "/v1/" + path.substr(p1.size());
  const std::string p2 = "/openai/v1/";
  if (path.compare(0, p2.size(), p2) == 0) return "/v1/" + path.substr(p2.size());
  return path;
}

bool listen_disabled(const std::string& listen) {
  const std::string v = to_lower(trim_ws(listen));
  return v == "off" || v == "disabled" || v == "none" || v == "false";
}

std::pair<std::string, int> parse_listen_address(const std::string& raw) {
  const std::string s = trim_ws(raw);
  const size_t colon = s.rfind(':');
  if (colon == std::string::npos) {
    throw std::runtime_error(
        "invalid listen address (expected host:port or off): " + raw);
  }
  std::string host = trim_ws(s.substr(0, colon));
  const std::string port_text = trim_ws(s.substr(colon + 1));
  if (host.empty() || host == "*") host = "0.0.0.0";
  if (host == "localhost") host = "127.0.0.1";
  if (port_text.empty()) {
    throw std::runtime_error("missing port in listen address: " + raw);
  }
  errno = 0;
  char* end = nullptr;
  const long port = std::strtol(port_text.c_str(), &end, 10);
  if (errno != 0 || end == nullptr || *end != '\0' || port < 0 || port > 65535) {
    throw std::runtime_error("invalid port in listen address: " + raw);
  }
  return {host, static_cast<int>(port)};
}

sx::Config parse_config(const std::vector<std::uint8_t>& raw) {
  sx::Config cfg;
  Json root;
  bool have_object = false;
  if (!raw.empty()) {
    const std::string text(raw.begin(), raw.end());
    std::string err;
    if (json_parse(text, root, &err) && root.is_object()) {
      have_object = true;
    } else {
      std::fprintf(stderr,
                   "shallow-infra-export: ignoring invalid config JSON: %s\n",
                   err.empty() ? "expected object" : err.c_str());
    }
  }
  const Json* cj = have_object ? &root : nullptr;
  auto has = [&](const char* key) { return cj != nullptr && cj->has(key); };
  auto string_field = [&](const char* key, std::string& out) -> bool {
    if (!has(key)) return false;
    const Json* v = cj->find(key);
    if (!v->is_string()) return false;
    out = v->string_value;
    return true;
  };

  std::string value;
  if (string_field("listen", value) && !value.empty()) {
    cfg.listen = value;
  } else {
    const std::string env = env_string("SI_EXPORT_LISTEN");
    cfg.listen = env.empty() ? "127.0.0.1:18080" : env;
  }
  if (has("api_key")) {
    const Json* v = cj->find("api_key");
    cfg.api_key = v->is_string() ? v->string_value : std::string();
  } else {
    cfg.api_key = env_string("SI_EXPORT_API_KEY");
  }
  if (string_field("model", value) && !value.empty()) {
    cfg.model = value;
  } else {
    const std::string env = env_string("SI_EXPORT_MODEL");
    cfg.model = env.empty() ? "qwen4-35b-a3b" : env;
  }
  if (string_field("engine_service", value) && !value.empty()) {
    cfg.engine_service = value;
  } else {
    cfg.engine_service = "/shallow-infra/engine";
  }
  if (string_field("model_dir", value) && !value.empty()) {
    cfg.has_model_dir = true;
    cfg.model_dir = value;
  } else {
    const std::string env = env_string("SI_EXPORT_MODEL_DIR");
    if (!env.empty()) {
      cfg.has_model_dir = true;
      cfg.model_dir = env;
    }
  }
  if (has("gpu")) {
    const Json* v = cj->find("gpu");
    if (v->is_bool()) {
      cfg.has_gpu = true;
      cfg.gpu = v->bool_value;
    } else if (v->is_number()) {
      cfg.has_gpu = true;
      cfg.gpu = v->as_int(0) != 0;
    }
  } else {
    bool parsed = false;
    if (parse_bool_text(env_string("SI_EXPORT_GPU"), parsed)) {
      cfg.has_gpu = true;
      cfg.gpu = parsed;
    }
  }
  if (has("threads")) {
    const Json* v = cj->find("threads");
    if (v->is_number()) {
      const long long threads = v->as_int(0);
      if (threads > 0) {
        cfg.has_threads = true;
        cfg.threads = static_cast<int>(threads);
      }
    }
  } else {
    const std::string env = env_string("SI_EXPORT_THREADS");
    if (!env.empty()) {
      const long threads = std::strtol(env.c_str(), nullptr, 10);
      if (threads > 0) {
        cfg.has_threads = true;
        cfg.threads = static_cast<int>(threads);
      }
    }
  }
  const char* mtp_key = has("mtp") ? "mtp" : (has("draft_d") ? "draft_d" : nullptr);
  if (mtp_key != nullptr) {
    const Json* v = cj->find(mtp_key);
    if (v->is_number()) {
      cfg.has_mtp = true;
      cfg.mtp = static_cast<int>(v->as_int(0));
    }
  } else {
    std::string env = env_string("SI_EXPORT_MTP");
    if (env.empty()) env = env_string("SI_EXPORT_DRAFT_D");
    if (!env.empty()) {
      const long mtp = std::strtol(env.c_str(), nullptr, 10);
      if (mtp >= 0) {
        cfg.has_mtp = true;
        cfg.mtp = static_cast<int>(mtp);
      }
    }
  }
  if (has("enable_thinking")) {
    const Json* v = cj->find("enable_thinking");
    if (v->is_bool()) {
      cfg.has_enable_thinking = true;
      cfg.enable_thinking = v->bool_value;
    } else if (v->is_number()) {
      cfg.has_enable_thinking = true;
      cfg.enable_thinking = v->as_int(0) != 0;
    }
  } else {
    bool parsed = false;
    if (parse_bool_text(env_string("SI_EXPORT_ENABLE_THINKING"), parsed)) {
      cfg.has_enable_thinking = true;
      cfg.enable_thinking = parsed;
    }
  }
  value.clear();
  if (string_field("reasoning_effort", value) && !value.empty()) {
    cfg.has_reasoning_effort = true;
    cfg.reasoning_effort = value;
  } else {
    const std::string env = env_string("SI_EXPORT_REASONING_EFFORT");
    if (!env.empty()) {
      cfg.has_reasoning_effort = true;
      cfg.reasoning_effort = env;
    }
  }
  if (cfg.has_reasoning_effort) {
    std::string normalized;
    if (!sx::normalize_reasoning_effort(cfg.reasoning_effort, &normalized)) {
      throw std::runtime_error("invalid reasoning_effort in export config: " +
                               cfg.reasoning_effort);
    }
    cfg.reasoning_effort = normalized;
  }
  if (has("preserve_thinking")) {
    const Json* v = cj->find("preserve_thinking");
    if (v->is_bool()) {
      cfg.has_preserve_thinking = true;
      cfg.preserve_thinking = v->bool_value;
    } else if (v->is_number()) {
      cfg.has_preserve_thinking = true;
      cfg.preserve_thinking = v->as_int(0) != 0;
    }
  } else {
    bool parsed = false;
    if (parse_bool_text(env_string("SI_EXPORT_PRESERVE_THINKING"), parsed)) {
      cfg.has_preserve_thinking = true;
      cfg.preserve_thinking = parsed;
    }
  }
  return cfg;
}

bool parse_engine_call(const std::string& body, std::string& method,
                       std::vector<std::uint8_t>& payload, std::string& error) {
  Json root;
  std::string err;
  if (!json_parse(body, root, &err) || !root.is_object()) {
    error = "invalid JSON body for /v1/engine: " +
            (err.empty() ? std::string("expected an object") : err);
    return false;
  }
  const Json* m = root.find("method");
  if (!m || !m->is_string() || m->string_value.empty()) {
    error = "'method' is required and must be a non-empty string";
    return false;
  }
  method = m->string_value;
  payload.clear();
  const Json* p = root.find("payload");
  if (p != nullptr && !p->is_null()) {
    if (p->is_string()) {
      payload.assign(p->string_value.begin(), p->string_value.end());
    } else {
      const std::string dumped = json_dump(*p);
      payload.assign(dumped.begin(), dumped.end());
    }
  }
  return true;
}

std::string anthropic_error_type(int status) {
  switch (status) {
    case 400: return "invalid_request_error";
    case 401: return "authentication_error";
    case 403: return "permission_error";
    case 404: return "not_found_error";
    case 413: return "request_too_large";
    case 429: return "rate_limit_error";
    default: return status >= 500 ? "api_error" : "invalid_request_error";
  }
}

std::string openai_error_type(int status) {
  if (status >= 500) return "server_error";
  return "invalid_request_error";
}

int http_status_for_rpc(const std::string& code) {
  if (code == "BAD_REQUEST" || code == "INVALID_ARGUMENT") return 400;
  if (code == "PERMISSION_DENIED") return 403;
  if (code == "NOT_FOUND") return 404;
  if (code == "NOT_SUPPORTED") return 501;
  if (code == "UNAVAILABLE") return 503;
  if (code == "TIMEOUT") return 504;
  if (code == "INTERNAL" || code == "PANIC" || code == "DECODE") return 500;
  return 502;
}

std::string rpc_code_for_status(int status) {
  if (status == 401 || status == 403) return "PERMISSION_DENIED";
  if (status == 404) return "NOT_FOUND";
  if (status == 405 || status == 413 || status == 400) return "INVALID_ARGUMENT";
  if (status == 501) return "NOT_SUPPORTED";
  if (status == 504) return "TIMEOUT";
  if (status >= 500) return "INTERNAL";
  return "INVALID_ARGUMENT";
}

std::vector<std::uint8_t> to_bytes(const std::string& s) {
  return std::vector<std::uint8_t>(s.begin(), s.end());
}

std::string from_bytes(const std::vector<std::uint8_t>& b) {
  return std::string(b.begin(), b.end());
}

}  // namespace

class ExportHandler final : public cp::Plugin {
 public:
  ExportHandler(cp::HostContext host, const std::vector<std::uint8_t>& config)
      : cp::Plugin(std::move(host)), cfg_(parse_config(config)) {
    if (!listen_disabled(cfg_.listen)) {
      const auto addr = parse_listen_address(cfg_.listen);
      server_.start(addr.first, addr.second, [this](const sx::HttpRequest& req) {
        return handle_http(req);
      });
    }
  }

  ~ExportHandler() override { server_.stop(); }

  std::vector<std::uint8_t> handle(
      const std::string& service, const std::string& method,
      const std::vector<std::uint8_t>& payload) override {
    if (service != sdk::PROVIDE_SHALLOW_INFRA_EXPORT_PATH) {
      throw cp::RpcFailure::not_found("unknown service: " + service);
    }
    try {
      if (method == "info") return to_bytes(info_json());
      if (method == "health") return to_bytes(health_json());
      if (method == "models") return to_bytes(sx::models_json(cfg_));
      if (method == "chat_completions") {
        return to_bytes(
            sx::handle_chat_completions(from_bytes(payload), cfg_,
                                        engine_callback())
                .body);
      }
      if (method == "completions") {
        return to_bytes(sx::handle_completions(from_bytes(payload), cfg_,
                                               engine_callback())
                            .body);
      }
      if (method == "messages") {
        return to_bytes(
            sx::handle_messages(from_bytes(payload), cfg_, engine_callback())
                .body);
      }
      if (method == "engine") {
        const std::string text = from_bytes(payload);
        if (text.empty()) {
          throw cp::RpcFailure::invalid(
              "engine RPC requires JSON payload {\"method\":...,\"payload\":{...}}");
        }
        std::string engine_method;
        std::vector<std::uint8_t> engine_payload;
        std::string error;
        if (!parse_engine_call(text, engine_method, engine_payload, error)) {
          throw cp::RpcFailure::invalid(error);
        }
        return to_bytes(invoke_engine(engine_method, engine_payload));
      }
      throw cp::RpcFailure::not_found("no route for " + service + " / " + method);
    } catch (const sx::ApiError& e) {
      throw cp::RpcFailure(
          cp::RpcError(rpc_code_for_status(e.status), e.what()));
    }
  }

  int health() override { return cp::STATUS_OK; }

 private:
  sx::EngineInvoke engine_callback() {
    return [this](const std::string& method,
                  const std::vector<std::uint8_t>& payload) {
      return invoke_engine(method, payload);
    };
  }

  std::string invoke_engine(const std::string& method,
                            const std::vector<std::uint8_t>& payload) {
    if (method.empty() || method.size() > 128) {
      throw cp::RpcFailure::invalid("engine method is required");
    }
    for (char c : method) {
      if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
        throw cp::RpcFailure::invalid("invalid engine method: " + method);
      }
    }
    std::lock_guard<std::mutex> lock(engine_mu_);
    cp::Writer writer;
    writer.u32(cp::RPC_VERSION);
    writer.u64(++next_request_id_);
    writer.string(cfg_.engine_service);
    writer.string(method);
    writer.bytes(payload);

    int status = cp::STATUS_OK;
    const std::vector<std::uint8_t> response =
        host_.invoke_raw(writer.out, &status);
    if (status != cp::STATUS_OK) {
      std::string code = "INTERNAL";
      if (status == cp::STATUS_PERMISSION_DENIED) code = "PERMISSION_DENIED";
      else if (status == cp::STATUS_NOT_FOUND) code = "NOT_FOUND";
      else if (status == cp::STATUS_NOT_SUPPORTED) code = "NOT_SUPPORTED";
      else if (status == cp::STATUS_UNAVAILABLE) code = "UNAVAILABLE";
      else if (status == cp::STATUS_TIMEOUT) code = "TIMEOUT";
      throw cp::RpcFailure(cp::RpcError(
          code, "host invoke failed with status " + std::to_string(status) +
                    " for " + cfg_.engine_service + "/" + method));
    }
    if (response.empty()) {
      throw cp::RpcFailure(cp::RpcError("ENGINE_ERROR", "empty engine response"));
    }
    try {
      cp::Reader reader(response.data(), response.size());
      const std::uint32_t version = reader.u32();
      const std::uint64_t response_id = reader.u64();
      (void)response_id;
      const bool ok = reader.u8() != 0;
      const std::vector<std::uint8_t> body = reader.bytes();
      const std::uint8_t error_tag = reader.u8();
      std::string code;
      std::string message;
      if (error_tag != 0) {
        code = reader.string();
        message = reader.string();
      }
      if (version != cp::RPC_VERSION) {
        throw std::runtime_error("rpc version mismatch");
      }
      if (!ok || error_tag != 0) {
        throw cp::RpcFailure(cp::RpcError(
            code.empty() ? "ENGINE_ERROR" : code,
            message.empty() ? "engine call failed" : message));
      }
      return std::string(body.begin(), body.end());
    } catch (const cp::RpcFailure&) {
      throw;
    } catch (const std::exception& e) {
      throw cp::RpcFailure(cp::RpcError(
          "DECODE", std::string("failed to decode engine response: ") + e.what()));
    }
  }

  bool authorized(const sx::HttpRequest& req) const {
    auto auth = req.headers.find("authorization");
    if (auth != req.headers.end()) {
      const std::string& value = auth->second;
      if (value.size() > 7) {
        const std::string prefix = to_lower(value.substr(0, 7));
        if (prefix == "bearer ") {
          const std::string token = trim_ws(value.substr(7));
          if (token == cfg_.api_key) return true;
        }
      }
    }
    auto key = req.headers.find("x-api-key");
    if (key != req.headers.end() && key->second == cfg_.api_key) return true;
    return false;
  }

  sx::HttpResponse json_response(int status, const std::string& body) const {
    sx::HttpResponse resp;
    resp.status = status;
    resp.content_type = "application/json";
    resp.body = body;
    return resp;
  }

  sx::HttpResponse api_response(const sx::SseOrJson& result) const {
    sx::HttpResponse resp;
    resp.status = 200;
    resp.content_type = result.sse ? "text/event-stream" : "application/json";
    resp.body = result.body;
    if (result.sse) resp.headers.emplace_back("Cache-Control", "no-cache");
    return resp;
  }

  sx::HttpResponse error_response(bool anthropic, int status,
                                  const std::string& type,
                                  const std::string& message,
                                  const std::string& code) const {
    Json root = Json::object();
    if (anthropic) {
      Json err = Json::object();
      err.set("type", Json::string(anthropic_error_type(status)));
      err.set("message", Json::string(message));
      root.set("type", Json::string("error"));
      root.set("error", std::move(err));
    } else {
      Json err = Json::object();
      err.set("message", Json::string(message));
      err.set("type", Json::string(type.empty() ? openai_error_type(status) : type));
      err.set("param", Json::null());
      if (code.empty()) {
        err.set("code", Json::null());
      } else {
        err.set("code", Json::string(code));
      }
      root.set("error", std::move(err));
    }
    return json_response(status, json_dump(root));
  }

  std::string health_json() const {
    Json j = Json::object();
    j.set("ok", Json::boolean(true));
    j.set("status", Json::string("ok"));
    j.set("plugin", Json::string(sdk::PLUGIN_ID));
    j.set("version", Json::string(sdk::PLUGIN_VERSION));
    j.set("http", Json::boolean(server_.running()));
    j.set("port", Json::integer(server_.port()));
    j.set("model", Json::string(cfg_.model));
    return json_dump(j);
  }

  std::string info_json() const {
    const bool http = server_.running();
    Json endpoints = Json::object();
    endpoints.set("health", Json::string("/health"));
    Json models = Json::array();
    models.push(Json::string("/v1/models"));
    models.push(Json::string("/models"));
    endpoints.set("models", std::move(models));
    endpoints.set("chat_completions", Json::string("/v1/chat/completions"));
    endpoints.set("completions", Json::string("/v1/completions"));
    Json messages = Json::array();
    messages.push(Json::string("/v1/messages"));
    messages.push(Json::string("/messages"));
    endpoints.set("messages", std::move(messages));
    endpoints.set("engine", Json::string("/v1/engine/<method>"));
    endpoints.set("engine_call", Json::string("/v1/engine"));
    endpoints.set("openai_base", Json::string("/v1/openai"));
    Json rpc_methods = Json::array();
    for (const char* m : {"info", "health", "models", "chat_completions",
                          "completions", "messages", "engine"}) {
      rpc_methods.push(Json::string(m));
    }
    Json j = Json::object();
    j.set("ok", Json::boolean(true));
    j.set("plugin", Json::string(sdk::PLUGIN_ID));
    j.set("version", Json::string(sdk::PLUGIN_VERSION));
    char hash_buf[32];
    std::snprintf(hash_buf, sizeof(hash_buf), "0x%016llx",
                  static_cast<unsigned long long>(sdk::INTERFACE_HASH));
    j.set("interface_hash", Json::string(hash_buf));
    j.set("http", Json::boolean(http));
    j.set("listen",
          Json::string(http ? server_.host() + ":" + std::to_string(server_.port())
                            : "off"));
    j.set("port", Json::integer(server_.port()));
    j.set("model", Json::string(cfg_.model));
    j.set("engine_service", Json::string(cfg_.engine_service));
    j.set("api_key_configured", Json::boolean(!cfg_.api_key.empty()));
    j.set("endpoints", std::move(endpoints));
    j.set("rpc_methods", std::move(rpc_methods));
    return json_dump(j);
  }

  sx::HttpResponse handle_http(const sx::HttpRequest& req) {
    const std::string path = normalize_api_path(req.path);
    const std::string& method = req.method;
    const bool anthropic = (path == "/v1/messages" || path == "/messages");
    try {
      if (path == "/health") {
        if (method != "GET") {
          throw sx::ApiError(405, "invalid_request_error",
                             "method not allowed: " + method + " " + path);
        }
        return json_response(200, health_json());
      }
      if (!cfg_.api_key.empty() && !authorized(req)) {
        throw sx::ApiError(401, "invalid_request_error", "invalid api key");
      }
      if (path == "/v1/models" || path == "/models") {
        if (method != "GET") {
          throw sx::ApiError(405, "invalid_request_error",
                             "method not allowed: " + method + " " + path);
        }
        return json_response(200, sx::models_json(cfg_));
      }
      if (path == "/v1/chat/completions" || path == "/chat/completions") {
        if (method != "POST") {
          throw sx::ApiError(405, "invalid_request_error",
                             "method not allowed: " + method + " " + path);
        }
        return api_response(sx::handle_chat_completions(
            req.body, cfg_, engine_callback()));
      }
      if (path == "/v1/completions" || path == "/completions") {
        if (method != "POST") {
          throw sx::ApiError(405, "invalid_request_error",
                             "method not allowed: " + method + " " + path);
        }
        return api_response(
            sx::handle_completions(req.body, cfg_, engine_callback()));
      }
      if (path == "/v1/messages" || path == "/messages") {
        if (method != "POST") {
          throw sx::ApiError(405, "invalid_request_error",
                             "method not allowed: " + method + " " + path);
        }
        return api_response(
            sx::handle_messages(req.body, cfg_, engine_callback()));
      }
      if (path == "/v1/engine") {
        if (method != "POST") {
          throw sx::ApiError(405, "invalid_request_error",
                             "method not allowed: " + method + " " + path);
        }
        std::string engine_method;
        std::vector<std::uint8_t> payload;
        std::string error;
        if (!parse_engine_call(req.body, engine_method, payload, error)) {
          throw sx::ApiError(400, "invalid_request_error", error);
        }
        return json_response(200, invoke_engine(engine_method, payload));
      }
      const std::string engine_prefix = "/v1/engine/";
      if (path.compare(0, engine_prefix.size(), engine_prefix) == 0) {
        const std::string engine_method = path.substr(engine_prefix.size());
        if (engine_method.empty() ||
            engine_method.find('/') != std::string::npos) {
          throw sx::ApiError(404, "invalid_request_error",
                             "unknown endpoint: " + method + " " + path);
        }
        if (method != "GET" && method != "POST") {
          throw sx::ApiError(405, "invalid_request_error",
                             "method not allowed: " + method + " " + path);
        }
        std::vector<std::uint8_t> payload;
        if (method == "POST") payload.assign(req.body.begin(), req.body.end());
        return json_response(200, invoke_engine(engine_method, payload));
      }
      throw sx::ApiError(404, "invalid_request_error",
                         "unknown endpoint: " + method + " " + path);
    } catch (const sx::ApiError& e) {
      return error_response(anthropic, e.status, e.type, e.what(), "");
    } catch (const cp::RpcFailure& e) {
      const int status = http_status_for_rpc(e.error.code);
      const std::string type =
          status == 400 ? "invalid_request_error"
                        : (status >= 500 ? "api_error" : "invalid_request_error");
      return error_response(anthropic, status, type,
                            e.error.code + ": " + e.error.message,
                            e.error.code);
    } catch (const std::exception& e) {
      return error_response(anthropic, 500, "api_error", e.what(), "internal_error");
    }
  }

  sx::Config cfg_;
  sx::HttpServer server_;
  std::mutex engine_mu_;
  std::atomic<std::uint64_t> next_request_id_{0};
};

CLEVIS_PLUGIN_ENTRY(ExportHandler, sdk::PLUGIN_ID, sdk::PLUGIN_VERSION,
                    sdk::INTERFACE_HASH, sdk::STATE_SCHEMA,
                    clevis::plugin::CAP_SYNC)
