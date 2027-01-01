#include "http_server.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace si_export {

namespace {

constexpr std::size_t kMaxHeaderBytes = 64u * 1024u;

std::string trim(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                   s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

std::string lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

const char* reason_phrase(int status) {
  switch (status) {
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
    case 504: return "Gateway Timeout";
    default: return "OK";
  }
}

bool send_all(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

HttpResponse simple_error(int status, const std::string& message) {
  HttpResponse resp;
  resp.status = status;
  resp.content_type = "application/json";
  resp.body = std::string("{\"error\":{\"message\":\"") + message +
              "\",\"type\":\"invalid_request_error\"}}";
  return resp;
}

bool parse_http_request(const std::string& raw_head, const std::string& body,
                        HttpRequest& out) {
  const size_t line_end = raw_head.find("\r\n");
  const std::string request_line =
      line_end == std::string::npos ? raw_head : raw_head.substr(0, line_end);
  size_t sp1 = request_line.find(' ');
  if (sp1 == std::string::npos) return false;
  size_t sp2 = request_line.find(' ', sp1 + 1);
  if (sp2 == std::string::npos) return false;
  out.method = request_line.substr(0, sp1);
  std::string target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
  if (out.method.empty() || target.empty()) return false;
  const size_t q = target.find('?');
  if (q == std::string::npos) {
    out.path = target;
  } else {
    out.path = target.substr(0, q);
    out.query = target.substr(q + 1);
  }
  if (line_end != std::string::npos) {
    size_t pos = line_end + 2;
    while (pos < raw_head.size()) {
      size_t end = raw_head.find("\r\n", pos);
      if (end == std::string::npos) end = raw_head.size();
      if (end == pos) break;
      const std::string line = raw_head.substr(pos, end - pos);
      pos = end + 2;
      const size_t colon = line.find(':');
      if (colon == std::string::npos) continue;
      std::string key = lower_ascii(trim(line.substr(0, colon)));
      std::string value = trim(line.substr(colon + 1));
      if (key.empty()) continue;
      auto it = out.headers.find(key);
      if (it == out.headers.end()) {
        out.headers.emplace(std::move(key), std::move(value));
      } else {
        it->second += ", " + value;
      }
    }
  }
  out.body = body;
  return true;
}

}  // namespace

HttpServer::~HttpServer() { stop(); }

void HttpServer::start(const std::string& host, int port, Handler handler) {
  if (listen_fd_ >= 0) throw std::runtime_error("HTTP server already started");
  if (port < 0 || port > 65535) throw std::runtime_error("invalid HTTP port");

  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "*" || host == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (host == "localhost") {
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    throw std::runtime_error("invalid HTTP listen host: " + host);
  }

  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error(std::string("socket() failed: ") + std::strerror(errno));
  }
  int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string err = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("bind(" + host + ":" + std::to_string(port) +
                             ") failed: " + err);
  }
  if (::listen(fd, 128) != 0) {
    const std::string err = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error(std::string("listen() failed: ") + err);
  }

  struct sockaddr_in bound{};
  socklen_t bound_len = sizeof(bound);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &bound_len) != 0) {
    const std::string err = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error(std::string("getsockname() failed: ") + err);
  }

  host_ = host;
  port_ = static_cast<int>(ntohs(bound.sin_port));
  listen_fd_ = fd;
  handler_ = std::move(handler);
  stopping_.store(false);
  accept_thread_ = std::thread([this] { accept_loop(); });
}

void HttpServer::close_listen_fd() {
  if (listen_fd_ >= 0) {
    const int fd = listen_fd_;
    listen_fd_ = -1;
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
  }
}

void HttpServer::stop() {
  stopping_.store(true);
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
  }
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
  close_listen_fd();
  wait_for_workers();
}

void HttpServer::wait_for_workers() {
  std::unique_lock<std::mutex> lock(mu_);
  for (int fd : client_fds_) {
    ::shutdown(fd, SHUT_RDWR);
  }
  cv_.wait(lock, [this] { return active_ == 0; });
}

void HttpServer::accept_loop() {
  while (!stopping_.load()) {
    int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (stopping_.load()) break;
      if (errno == EINTR) continue;
      if (errno == EINVAL || errno == EBADF) break;
      continue;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stopping_.load()) {
        ::close(fd);
        break;
      }
      client_fds_.insert(fd);
      ++active_;
    }
    std::thread([this, fd] {
      handle_client(fd);
      ::close(fd);
    }).detach();
  }
}

void HttpServer::handle_client(int fd) {
  std::string buffer;
  buffer.reserve(8192);
  char chunk[8192];
  size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR && !stopping_.load()) continue;
      goto finish;
    }
    buffer.append(chunk, static_cast<size_t>(n));
    header_end = buffer.find("\r\n\r\n");
    if (header_end == std::string::npos && buffer.size() > kMaxHeaderBytes) {
      HttpResponse resp = simple_error(431, "request headers too large");
      const std::string reason = reason_phrase(resp.status);
      std::string out = "HTTP/1.1 " + std::to_string(resp.status) + " " + reason +
                        "\r\nContent-Type: application/json\r\nContent-Length: " +
                        std::to_string(resp.body.size()) +
                        "\r\nConnection: close\r\n\r\n" + resp.body;
      send_all(fd, out.data(), out.size());
      goto finish;
    }
  }
  {
    const std::string head = buffer.substr(0, header_end);
    std::string body = buffer.substr(header_end + 4);

    // Extract Content-Length (case-insensitive key already lowercased in
    // the parse below, so scan head for the header).
    std::string head_lower = head;
    for (char& c : head_lower) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    const size_t cl_key = head_lower.find("\r\ncontent-length:");
    size_t content_length = 0;
    if (cl_key != std::string::npos) {
      size_t value_start = cl_key + std::strlen("\r\ncontent-length:");
      size_t value_end = head.find("\r\n", value_start);
      if (value_end == std::string::npos) value_end = head.size();
      const std::string raw_len = trim(head.substr(value_start, value_end - value_start));
      if (raw_len.empty()) {
        HttpResponse resp = simple_error(400, "invalid Content-Length header");
        const std::string out =
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(resp.body.size()) +
            "\r\nConnection: close\r\n\r\n" + resp.body;
        send_all(fd, out.data(), out.size());
        goto finish;
      }
      char* end = nullptr;
      errno = 0;
      unsigned long long parsed = std::strtoull(raw_len.c_str(), &end, 10);
      if (errno != 0 || end == nullptr || *end != '\0' ||
          parsed > static_cast<unsigned long long>(kMaxBodyBytes)) {
        const int status = parsed > static_cast<unsigned long long>(kMaxBodyBytes)
                               ? 413
                               : 400;
        HttpResponse resp = simple_error(status, status == 413
                                                     ? "request body too large"
                                                     : "invalid Content-Length header");
        const std::string out = "HTTP/1.1 " + std::to_string(status) + " " +
                                reason_phrase(status) +
                                "\r\nContent-Type: application/json\r\n"
                                "Content-Length: " +
                                std::to_string(resp.body.size()) +
                                "\r\nConnection: close\r\n\r\n" + resp.body;
        send_all(fd, out.data(), out.size());
        goto finish;
      }
      content_length = static_cast<size_t>(parsed);
    }
    if (head_lower.find("\r\ntransfer-encoding:") != std::string::npos &&
        head_lower.find("chunked") != std::string::npos) {
      HttpResponse resp =
          simple_error(400, "chunked request bodies are not supported");
      const std::string out =
          "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
          "Content-Length: " + std::to_string(resp.body.size()) +
          "\r\nConnection: close\r\n\r\n" + resp.body;
      send_all(fd, out.data(), out.size());
      goto finish;
    }
    if (head_lower.find("\r\nexpect:") != std::string::npos &&
        head_lower.find("100-continue") != std::string::npos &&
        body.size() < content_length) {
      const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
      send_all(fd, cont, std::strlen(cont));
    }
    while (body.size() < content_length) {
      ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR && !stopping_.load()) continue;
        goto finish;
      }
      body.append(chunk, static_cast<size_t>(n));
      if (body.size() > kMaxBodyBytes) {
        HttpResponse resp = simple_error(413, "request body too large");
        const std::string out =
            "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(resp.body.size()) +
            "\r\nConnection: close\r\n\r\n" + resp.body;
        send_all(fd, out.data(), out.size());
        goto finish;
      }
    }
    if (body.size() > content_length) body.resize(content_length);

    HttpRequest request;
    if (!parse_http_request(head, body, request)) {
      HttpResponse resp = simple_error(400, "malformed HTTP request");
      const std::string out =
          "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
          "Content-Length: " + std::to_string(resp.body.size()) +
          "\r\nConnection: close\r\n\r\n" + resp.body;
      send_all(fd, out.data(), out.size());
      goto finish;
    }

    HttpResponse response;
    try {
      response = handler_ ? handler_(request)
                          : simple_error(500, "no HTTP handler configured");
    } catch (const std::exception& e) {
      response = simple_error(500, std::string("internal error: ") + e.what());
    } catch (...) {
      response = simple_error(500, "internal error");
    }
    std::string out = "HTTP/1.1 " + std::to_string(response.status) + " " +
                      reason_phrase(response.status) + "\r\n";
    if (!response.content_type.empty()) {
      out += "Content-Type: " + response.content_type + "\r\n";
    }
    out += "Content-Length: " + std::to_string(response.body.size()) + "\r\n";
    out += "Connection: close\r\n";
    for (const auto& kv : response.headers) {
      out += kv.first + ": " + kv.second + "\r\n";
    }
    out += "\r\n";
    out += response.body;
    send_all(fd, out.data(), out.size());
  }

finish:
  {
    std::lock_guard<std::mutex> lock(mu_);
    client_fds_.erase(fd);
    --active_;
    cv_.notify_all();
  }
}

}  // namespace si_export
