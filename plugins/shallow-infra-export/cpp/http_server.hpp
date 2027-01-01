// Small self-contained POSIX-socket HTTP/1.1 server used by the
// shallow-infra-export plugin. One accept thread, one detached worker thread
// per connection, graceful stop() that unblocks and joins all work.
#ifndef SI_EXPORT_HTTP_SERVER_HPP
#define SI_EXPORT_HTTP_SERVER_HPP

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace si_export {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::map<std::string, std::string> headers;  // lowercase header names
  std::string body;

  std::string header(const std::string& name) const {
    auto it = headers.find(name);
    return it == headers.end() ? std::string() : it->second;
  }
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
};

class HttpServer {
 public:
  using Handler = std::function<HttpResponse(const HttpRequest&)>;

  static constexpr std::size_t kMaxBodyBytes = 16u * 1024u * 1024u;

  HttpServer() = default;
  ~HttpServer();
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  // Binds host:port (port 0 picks an ephemeral port) and starts the accept
  // thread. Throws std::runtime_error on socket/bind/listen failure.
  void start(const std::string& host, int port, Handler handler);
  // Stops accepting, shuts down active connections and waits for workers.
  // Idempotent.
  void stop();

  bool running() const { return port_ > 0 && !stopping_.load(); }
  int port() const { return port_; }
  std::string host() const { return host_; }

 private:
  void accept_loop();
  void handle_client(int fd);
  void wait_for_workers();
  void close_listen_fd();

  std::string host_;
  int port_ = 0;
  int listen_fd_ = -1;
  Handler handler_;
  std::thread accept_thread_;
  std::atomic<bool> stopping_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::set<int> client_fds_;
  int active_ = 0;
};

}  // namespace si_export

#endif  // SI_EXPORT_HTTP_SERVER_HPP
