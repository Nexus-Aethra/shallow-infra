// Pure C++17 Clevis plugin entry for the gfx906 HIP backend.
//
// This file replaces the former Rust cdylib shell and the earlier hand-rolled
// ABI/bincode runtime.  It uses the canonical Clevis C++ plugin runtime
// vendored verbatim at plugins/common/cpp/clevis_plugin.hpp (HostApi
// v11-only, ABI v6, Option tags encoded as one u8) and lazily loads
// libshallow_infra_hip_gfx906.so only when an RPC actually uses the GPU.
// Plugin load and health checks therefore never require ROCm libraries.

#include "shallow_infra_backend_hip_gfx906.hpp"

#include "../../common/cpp/clevis_plugin.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <utility>
#include <vector>

namespace sdk = clevis::sdk::shallow_infra_backend_hip_gfx906;

namespace {

constexpr const char* kEnvironmentLib = "SHALLOW_INFRA_HIP_GFX906_LIB";
constexpr const char* kDefaultLib = "libshallow_infra_hip_gfx906.so";
constexpr std::size_t kOutputCapacity = 65536;

clevis::plugin::RpcFailure rpc_fail(const std::string& code,
                                    const std::string& message) {
  return clevis::plugin::RpcFailure(
      clevis::plugin::RpcError(code, message));
}

std::string trim_ascii(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

// ---------------------------------------------------------------------------
// Native HIP helper (lazy, dlopen)
// ---------------------------------------------------------------------------

using InfoJsonFn = int (*)(char*, std::size_t);
using PayloadJsonFn = int (*)(const char*, char*, std::size_t);

struct NativeApi {
  void* handle = nullptr;
  InfoJsonFn info_json = nullptr;
  PayloadJsonFn smoke_json = nullptr;
  PayloadJsonFn microbench_json = nullptr;
  PayloadJsonFn executor_selftest_json = nullptr;
};

class BackendHandler final : public clevis::plugin::Plugin {
 public:
  // Constructed by the canonical CLEVIS_PLUGIN_ENTRY macro.  The plugin config
  // is the optional helper path: "path=/abs/lib.so", a bare absolute path, or
  // empty (then env / default soname are used at first GPU RPC).
  BackendHandler(clevis::plugin::HostContext host,
                 const std::vector<uint8_t>& config)
      : clevis::plugin::Plugin(std::move(host)) {
    std::string raw(config.begin(), config.end());
    const std::string text = trim_ascii(raw);
    if (!text.empty()) {
      if (text.rfind("path=", 0) == 0) {
        config_path_ = trim_ascii(text.substr(5));
      } else if (text[0] == '/') {
        config_path_ = text;
      }
    }
  }

  ~BackendHandler() override {
    if (native_.handle != nullptr) {
      dlclose(native_.handle);
    }
  }

  std::vector<uint8_t> handle(
      const std::string& service, const std::string& method,
      const std::vector<uint8_t>& payload) override {
    if (service != sdk::PROVIDE_SHALLOW_INFRA_BACKEND_HIP_GFX906_PATH) {
      throw rpc_fail("NOT_FOUND", "unknown service path");
    }
    if (method != "info" && method != "smoke" && method != "microbench" &&
        method != "executor_selftest") {
      throw rpc_fail("NOT_FOUND",
                     "unknown backend-hip-gfx906 method: " + method);
    }
    ensure_native();
    std::vector<char> output(kOutputCapacity, '\0');
    int rc = -1;
    if (method == "info") {
      rc = native_.info_json(output.data(), output.size());
    } else {
      if (std::find(payload.begin(), payload.end(), 0) != payload.end()) {
        throw rpc_fail("BAD_REQUEST", method + " payload contains NUL");
      }
      std::string text(payload.begin(), payload.end());
      PayloadJsonFn fn = method == "smoke"       ? native_.smoke_json
                         : method == "microbench" ? native_.microbench_json
                                                  : native_.executor_selftest_json;
      rc = fn(text.c_str(), output.data(), output.size());
    }
    if (rc < 0) {
      throw rpc_fail("HIP_PROBE_FAILED",
                     "native HIP gfx906 helper returned " +
                         std::to_string(rc));
    }
    const std::size_t len = strnlen(output.data(), output.size());
    if (len == 0) {
      throw rpc_fail("HIP_PROBE_FAILED",
                     "native HIP gfx906 helper returned empty output");
    }
    if (len == output.size()) {
      throw rpc_fail("HIP_PROBE_FAILED",
                     "native HIP gfx906 helper output was not terminated");
    }
    return std::vector<uint8_t>(output.begin(), output.begin() + len);
  }

 private:
  void ensure_native() {
    if (native_.handle != nullptr) return;
    std::string path;
    if (!config_path_.empty()) {
      path = config_path_;
    } else if (const char* env = std::getenv(kEnvironmentLib);
               env != nullptr && trim_ascii(env).size() > 0) {
      path = trim_ascii(env);
    } else {
      path = kDefaultLib;
    }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      const char* error = dlerror();
      throw rpc_fail("HIP_LIB_UNAVAILABLE",
                     "failed to load HIP gfx906 library '" + path + "': " +
                         (error != nullptr ? error : "unknown dlopen error"));
    }
    auto lookup = [&](const char* symbol) -> void* {
      dlerror();
      void* ptr = dlsym(handle, symbol);
      if (ptr == nullptr) {
        const char* error = dlerror();
        dlclose(handle);
        throw rpc_fail("HIP_LIB_UNAVAILABLE",
                       std::string("missing ") + symbol + " in '" + path +
                           "': " +
                           (error != nullptr ? error : "unknown dlsym error"));
      }
      return ptr;
    };
    native_.info_json = reinterpret_cast<InfoJsonFn>(
        lookup("si_hip_gfx906_info_json"));
    native_.smoke_json = reinterpret_cast<PayloadJsonFn>(
        lookup("si_hip_gfx906_smoke_json"));
    native_.microbench_json = reinterpret_cast<PayloadJsonFn>(
        lookup("si_hip_gfx906_microbench_json"));
    native_.executor_selftest_json = reinterpret_cast<PayloadJsonFn>(
        lookup("si_hip_gfx906_executor_selftest_json"));
    native_.handle = handle;
  }

  std::string config_path_;
  NativeApi native_;
};

}  // namespace

CLEVIS_PLUGIN_ENTRY(BackendHandler, sdk::PLUGIN_ID, sdk::PLUGIN_VERSION,
                    sdk::INTERFACE_HASH, sdk::STATE_SCHEMA,
                    clevis::plugin::CAP_SYNC)
