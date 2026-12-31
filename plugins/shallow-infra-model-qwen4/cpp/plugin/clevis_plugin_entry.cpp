// shallow-infra-model-qwen4 — Clevis control-plane shell for the Qwen4 model
// plugin.  The engine plugin calls the pure C ABI si_model_qwen4_* directly
// for the hot path; this Clevis entry only serves model info/descriptor RPCs
// and never creates EngineRuntime/VramManager/MemoryInstance or owns memory.
#include "shallow_infra_model_qwen4.hpp"

#include "../../../common/cpp/clevis_plugin.hpp"
#include "plugin/model_qwen4_api.h"

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sdk = clevis::sdk::shallow_infra_model_qwen4;

namespace {

clevis::plugin::RpcFailure rpc_fail(const std::string & code,
                                    const std::string & message) {
  return clevis::plugin::RpcFailure(clevis::plugin::RpcError(code, message));
}

class ModelQwen4Handler final : public clevis::plugin::Plugin {
 public:
  ModelQwen4Handler(clevis::plugin::HostContext host,
                    const std::vector<uint8_t> & /*config*/)
      : clevis::plugin::Plugin(std::move(host)) {}

  std::vector<uint8_t> handle(const std::string & service,
                              const std::string & method,
                              const std::vector<uint8_t> & /*payload*/) override {
    if (service != sdk::PROVIDE_SHALLOW_INFRA_MODEL_QWEN4_PATH) {
      throw rpc_fail("NOT_FOUND", "unknown service path");
    }
    if (method == "info") {
      std::ostringstream hash;
      hash << "0x" << std::hex << sdk::INTERFACE_HASH;
      const std::string out =
          std::string("{\"ok\":true,\"plugin\":\"") + sdk::PLUGIN_ID +
          "\",\"version\":\"" + sdk::PLUGIN_VERSION +
          "\",\"interface_hash\":\"" + hash.str() +
          "\",\"role\":\"model-executor\",\"abi_version\":1,"
          "\"memory_owner\":false}";
      return std::vector<uint8_t>(out.begin(), out.end());
    }
    if (method == "describe") {
      const char * d = si_model_qwen4_descriptor_json();
      const std::string out = d ? d : "{}";
      return std::vector<uint8_t>(out.begin(), out.end());
    }
    throw rpc_fail("NOT_FOUND", "unknown model-qwen4 method: " + method);
  }
};

}  // namespace

CLEVIS_PLUGIN_ENTRY(ModelQwen4Handler, sdk::PLUGIN_ID, sdk::PLUGIN_VERSION,
                    sdk::INTERFACE_HASH, sdk::STATE_SCHEMA,
                    clevis::plugin::CAP_SYNC)
