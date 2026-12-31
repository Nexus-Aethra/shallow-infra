// shallow-infra-backend-mi50 — pure C++17 Clevis plugin entry.
//
// One plugin instance is bound to one MI50/gfx906 physical card (config
// "card=<n>" or SI_MI50_CARD_INDEX).  The plugin compiles the gfx906 raw
// device/kernel C ABI into itself so it is the backend owner; it does NOT
// link shallow-infra-memory, instantiate VramManager/MemoryInstance, or hold
// logical page/eviction policy.
#include "shallow_infra_backend_mi50.hpp"
#include "../../../common/cpp/clevis_plugin.hpp"
#include "core/mi50_card_api.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sdk = clevis::sdk::shallow_infra_backend_mi50;

namespace {

clevis::plugin::RpcFailure rpc_fail(const std::string & code,
                                    const std::string & message) {
  return clevis::plugin::RpcFailure(clevis::plugin::RpcError(code, message));
}

std::string trim_ascii(const std::string & value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

class Mi50BackendHandler final : public clevis::plugin::Plugin {
 public:
  Mi50BackendHandler(clevis::plugin::HostContext host,
                     const std::vector<uint8_t> & config)
      : clevis::plugin::Plugin(std::move(host)) {
    const std::string cfg(config.begin(), config.end());
    const std::string text = trim_ascii(cfg);
    if (text.rfind("path=", 0) == 0) {
      throw rpc_fail("BAD_REQUEST",
                     "MI50 backend plugin no longer uses an external helper path; "
                     "use config card=<n> (one instance per card)");
    }
    if (si_mi50_card_configure(text.c_str()) != 0) {
      throw rpc_fail("BAD_REQUEST",
                     "invalid MI50 card config (expected card=<n> or SI_MI50_CARD_INDEX): " +
                         text);
    }
  }

  std::vector<uint8_t> handle(
      const std::string & service, const std::string & method,
      const std::vector<uint8_t> & payload) override {
    if (service != sdk::PROVIDE_SHALLOW_INFRA_BACKEND_MI50_PATH) {
      throw rpc_fail("NOT_FOUND", "unknown service path");
    }
    if (method != "info" && method != "smoke" && method != "microbench" &&
        method != "executor_selftest") {
      throw rpc_fail("NOT_FOUND", "unknown backend-mi50 method: " + method);
    }
    if (method != "info" &&
        std::find(payload.begin(), payload.end(), 0) != payload.end()) {
      throw rpc_fail("BAD_REQUEST", method + " payload contains NUL");
    }
    const std::string text(payload.begin(), payload.end());
    std::vector<char> output(65536, '\0');
    int rc = -1;
    if (method == "info") {
      rc = si_hip_gfx906_info_json(output.data(), output.size());
    } else if (method == "smoke") {
      rc = si_hip_gfx906_smoke_json(text.c_str(), output.data(), output.size());
    } else if (method == "microbench") {
      rc = si_hip_gfx906_microbench_json(text.c_str(), output.data(), output.size());
    } else {
      rc = si_hip_gfx906_executor_selftest_json(text.c_str(), output.data(),
                                                output.size());
    }
    if (rc < 0) {
      throw rpc_fail("BACKEND_ERROR", std::string(output.data()));
    }
    const std::size_t len = strnlen(output.data(), output.size());
    if (len == 0 || len == output.size()) {
      throw rpc_fail("BACKEND_ERROR", "backend-mi50 returned invalid output");
    }
    return std::vector<uint8_t>(output.begin(), output.begin() + len);
  }
};

}  // namespace

CLEVIS_PLUGIN_ENTRY(Mi50BackendHandler, sdk::PLUGIN_ID, sdk::PLUGIN_VERSION,
                    sdk::INTERFACE_HASH, sdk::STATE_SCHEMA,
                    clevis::plugin::CAP_SYNC)
