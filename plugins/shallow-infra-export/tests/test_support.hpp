// Shared CPU-only test support: fake engine HostApi::invoke, plugin RPC
// helpers, POSIX HTTP client and SSE parser for test_export_plugin.cpp.
#ifndef SI_EXPORT_TEST_SUPPORT_HPP
#define SI_EXPORT_TEST_SUPPORT_HPP

// CPU-only contract + HTTP integration test for shallow-infra-export.
// dlopen()s the real plugin, fakes HostApi::invoke to emulate /shallow-infra/engine,
// binds 127.0.0.1:0, discovers the port via the plugin RPC `info`, and drives
// real POSIX-socket HTTP requests through every export frontend.
#include "../../common/cpp/clevis_plugin.hpp"
#include "../cpp/json.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cp = clevis::plugin;
using si_export::Json;

namespace {

int g_fails = 0;

void check(bool ok, const std::string& what) {
  std::printf("%s: %s\n", ok ? "OK" : "FAIL", what.c_str());
  if (!ok) ++g_fails;
}

struct FakeEngine {
  std::mutex mu;
  std::string service;
  std::string method;
  std::string payload;
  int calls = 0;
  bool fail_next = false;
  std::string fail_code;
  std::string fail_message;
  std::string reply_text = "fake-answer";
} g_engine;

void engine_set_reply_text(const std::string& text) {
  std::lock_guard<std::mutex> lock(g_engine.mu);
  g_engine.reply_text = text;
}

struct EngineSnapshot {
  std::string service;
  std::string method;
  std::string payload;
  int calls = 0;
};

EngineSnapshot engine_snapshot() {
  std::lock_guard<std::mutex> lock(g_engine.mu);
  return {g_engine.service, g_engine.method, g_engine.payload, g_engine.calls};
}

void engine_set_fail(bool fail, const std::string& code,
                     const std::string& message) {
  std::lock_guard<std::mutex> lock(g_engine.mu);
  g_engine.fail_next = fail;
  g_engine.fail_code = code;
  g_engine.fail_message = message;
}

int fake_invoke(void*, const std::uint8_t* in, std::size_t in_len,
                std::uint8_t* out, std::size_t out_cap, std::size_t* out_len) {
  if (out_len == nullptr) return cp::STATUS_ERROR;
  cp::RpcRequest req;
  try {
    req = cp::decode_request(in, in_len);
  } catch (...) {
    *out_len = 0;
    return cp::STATUS_ERROR;
  }
  bool ok = true;
  std::string err_code;
  std::string err_msg;
  std::string reply_text = "fake-answer";
  {
    std::lock_guard<std::mutex> lock(g_engine.mu);
    g_engine.service = req.service;
    g_engine.method = req.method;
    g_engine.payload.assign(req.payload.begin(), req.payload.end());
    ++g_engine.calls;
    reply_text = g_engine.reply_text;
    if (g_engine.fail_next) {
      g_engine.fail_next = false;
      ok = false;
      err_code = g_engine.fail_code;
      err_msg = g_engine.fail_message;
    }
  }
  std::vector<std::uint8_t> payload;
  if (ok) {
    std::string json;
    if (req.service != "/shallow-infra/engine") {
      ok = false;
      err_code = "NOT_FOUND";
      err_msg = "unknown service " + req.service;
    } else if (req.method == "info") {
      json = "{\"ok\":true,\"plugin\":\"fake-engine\","
             "\"methods\":[\"info\",\"state\",\"step\"]}";
    } else if (req.method == "state") {
      json = "{\"ok\":true,\"loaded\":true,\"seq_len\":0}";
    } else if (req.method == "step") {
      json = "{\"ok\":true,\"mode\":\"generate\",\"sampling\":\"greedy\","
             "\"prompt_ids\":[101,102,103],\"ids\":[201,202],"
             "\"text\":\"" + si_export::json_escape(reply_text) + "\","
             "\"generated_tokens\":2,"
             "\"requested_max_tokens\":16,\"seq_len\":6}";
    } else {
      ok = false;
      err_code = "NOT_FOUND";
      err_msg = "unknown method " + req.method;
    }
    if (ok) payload.assign(json.begin(), json.end());
  }
  cp::Writer w;
  w.u32(cp::RPC_VERSION);
  w.u64(req.id);
  w.u8(ok ? 1 : 0);
  w.bytes(payload);
  if (ok) {
    w.option_tag(0);
  } else {
    w.option_tag(1);
    w.string(err_code);
    w.string(err_msg);
  }
  return cp::write_bytes(w.out, out, out_cap, out_len);
}

struct RpcResult {
  bool ok = false;
  std::string body;
  std::string code;
  std::string message;
};

RpcResult invoke_plugin(cp::PluginApi& api, void* instance, std::uint64_t id,
                        const std::string& service, const std::string& method,
                        const std::string& payload) {
  cp::Writer w;
  w.u32(cp::RPC_VERSION);
  w.u64(id);
  w.string(service);
  w.string(method);
  std::vector<std::uint8_t> p(payload.begin(), payload.end());
  w.bytes(p);
  std::vector<std::uint8_t> resp(8u * 1024u * 1024u);
  std::size_t len = resp.size();
  const int rc = api.invoke(instance, w.out.data(), w.out.size(), resp.data(),
                            resp.size(), &len);
  if (rc != cp::STATUS_OK) {
    check(false, "plugin invoke rc=" + std::to_string(rc));
    return {};
  }
  resp.resize(len);
  RpcResult result;
  try {
    cp::Reader r(resp.data(), resp.size());
    const std::uint32_t version = r.u32();
    const std::uint64_t rid = r.u64();
    const bool ok = r.u8() != 0;
    const std::vector<std::uint8_t> body = r.bytes();
    const std::uint8_t err_tag = r.u8();
    (void)version;
    (void)rid;
    result.ok = ok && err_tag == 0;
    result.body.assign(body.begin(), body.end());
    if (err_tag != 0) {
      result.code = r.string();
      result.message = r.string();
    }
  } catch (const std::exception& e) {
    check(false, std::string("decode plugin response: ") + e.what());
  }
  return result;
}

Json parse_json(const std::string& text, const std::string& what) {
  Json j;
  std::string err;
  if (!si_export::json_parse(text, j, &err)) {
    check(false, what + ": invalid JSON: " + err + " body=" + text);
    return Json::object();
  }
  return j;
}

bool send_all(int fd, const std::string& data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

struct HttpReply {
  int status = 0;
  bool connected = false;
  std::map<std::string, std::string> headers;
  std::string body;
};

HttpReply http_request(
    int port, const std::string& method, const std::string& path,
    const std::string& body = std::string(),
    const std::vector<std::pair<std::string, std::string>>& headers = {}) {
  HttpReply reply;
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return reply;
  struct timeval tv {};
  tv.tv_sec = 10;
  tv.tv_usec = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<std::uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return reply;
  }
  reply.connected = true;
  std::string request = method + " " + path + " HTTP/1.1\r\n";
  request += "Host: 127.0.0.1\r\nConnection: close\r\n";
  if (method == "POST" || !body.empty()) {
    request += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  }
  for (const auto& kv : headers) {
    request += kv.first + ": " + kv.second + "\r\n";
  }
  request += "\r\n";
  request += body;
  send_all(fd, request);
  std::string raw;
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      raw.append(buf, static_cast<std::size_t>(n));
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  ::close(fd);

  const std::size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) return reply;
  const std::string head = raw.substr(0, sep);
  reply.body = raw.substr(sep + 4);
  const std::size_t line_end = head.find("\r\n");
  const std::string status_line =
      line_end == std::string::npos ? head : head.substr(0, line_end);
  const std::size_t sp = status_line.find(' ');
  if (sp != std::string::npos) {
    reply.status = std::atoi(status_line.c_str() + sp + 1);
  }
  std::size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
  while (pos < head.size()) {
    std::size_t end = head.find("\r\n", pos);
    if (end == std::string::npos) end = head.size();
    const std::string line = head.substr(pos, end - pos);
    pos = end + 2;
    const std::size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string key = line.substr(0, colon);
    for (char& c : key) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    std::string value = line.substr(colon + 1);
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
      value.erase(value.begin());
    }
    reply.headers[key] = value;
  }
  return reply;
}

bool can_connect(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<std::uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  const bool ok =
      ::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0;
  ::close(fd);
  return ok;
}

bool wait_port_closed(int port) {
  for (int i = 0; i < 100; ++i) {
    if (!can_connect(port)) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

struct SseEvent {
  std::string event;
  std::string data;
};

std::vector<SseEvent> parse_sse(const std::string& body) {
  std::vector<SseEvent> events;
  std::size_t pos = 0;
  while (pos < body.size()) {
    std::size_t sep = body.find("\n\n", pos);
    if (sep == std::string::npos) sep = body.size();
    const std::string block = body.substr(pos, sep - pos);
    pos = sep + 2;
    SseEvent ev;
    std::size_t p = 0;
    while (p < block.size()) {
      std::size_t nl = block.find('\n', p);
      if (nl == std::string::npos) nl = block.size();
      const std::string line = block.substr(p, nl - p);
      p = nl + 1;
      if (line.compare(0, 7, "event: ") == 0) {
        ev.event = line.substr(7);
      } else if (line.compare(0, 6, "data: ") == 0) {
        if (!ev.data.empty()) ev.data += "\n";
        ev.data += line.substr(6);
      }
    }
    if (!ev.event.empty() || !ev.data.empty()) events.push_back(std::move(ev));
  }
  return events;
}

std::vector<std::pair<std::string, std::string>> bearer() {
  return {{"Authorization", "Bearer test-secret"}};
}

std::vector<std::pair<std::string, std::string>> x_api_key() {
  return {{"x-api-key", "test-secret"}};
}

}  // namespace

#endif  // SI_EXPORT_TEST_SUPPORT_HPP
