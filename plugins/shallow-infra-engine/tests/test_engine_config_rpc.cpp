// CPU-only contract test for the engine plugin config/set_config RPCs and the
// model plugin tuning config C ABI (no model weights/GPU required).
#include "../../common/cpp/clevis_plugin.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace cp = clevis::plugin;

namespace {

int fails = 0;

void check(bool ok, const std::string & what) {
  std::printf("%s: %s\n", ok ? "OK" : "FAIL", what.c_str());
  if (!ok) ++fails;
}

struct RpcResult {
  bool ok = false;
  std::string body;
  std::string code;
  std::string message;
};

RpcResult invoke(cp::PluginApi & api, void * instance, std::uint64_t id,
                 const std::string & service, const std::string & method,
                 const std::string & payload) {
  cp::Writer w;
  w.u32(cp::RPC_VERSION);
  w.u64(id);
  w.string(service);
  w.string(method);
  std::vector<std::uint8_t> p(payload.begin(), payload.end());
  w.bytes(p);
  std::vector<std::uint8_t> resp(1u << 20);
  std::size_t len = resp.size();
  RpcResult result;
  const int rc = api.invoke(instance, w.out.data(), w.out.size(), resp.data(),
                            resp.size(), &len);
  if (rc != cp::STATUS_OK) {
    result.code = "INVOKE_RC_" + std::to_string(rc);
    return result;
  }
  try {
    cp::Reader r(resp.data(), len);
    (void)r.u32();
    (void)r.u64();
    const bool ok = r.u8() != 0;
    const std::vector<std::uint8_t> body = r.bytes();
    const std::uint8_t err_tag = r.u8();
    result.ok = ok && err_tag == 0;
    result.body.assign(body.begin(), body.end());
    if (err_tag != 0) {
      result.code = r.string();
      result.message = r.string();
    }
  } catch (const std::exception & e) {
    result.code = "DECODE";
    result.message = e.what();
  }
  return result;
}

bool has(const std::string & body, const std::string & needle) {
  return body.find(needle) != std::string::npos;
}

}  // namespace

int main(int argc, char ** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <engine.so> <model.so>\n", argv[0]);
    return 2;
  }
  // Deterministic compiled defaults for the model plugin tuning state.
  unsetenv("SI_MTP_VERIFY_SHARE_EXPERTS");
  unsetenv("SI_MTP_VERIFY_CELL_REUSE");
  unsetenv("SI_MTP_SEED_F16");
  unsetenv("SI_MTP_SEED_BF16");
  unsetenv("SI_MTP_SEED_THREADS");

  void * lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  check(lib != nullptr, "engine plugin dlopen");
  if (!lib) return 1;
  auto entry = reinterpret_cast<cp::PluginApi (*)()>(
      dlsym(lib, "clevis_plugin_entry"));
  check(entry != nullptr, "engine exports clevis_plugin_entry");
  if (!entry) return 1;
  cp::PluginApi api = entry();
  cp::HostApi host{};
  host.abi_version = cp::ABI_VERSION;
  const std::string config =
      std::string("{\"model_plugin\":\"") + argv[2] +
      "\",\"gpu\":false,\"threads\":1}";
  void * instance = api.create(
      &host, nullptr, reinterpret_cast<const std::uint8_t *>(config.data()),
      config.size());
  check(instance != nullptr, "engine plugin create with model plugin path");
  if (!instance) return 1;

  const std::string svc = "/shallow-infra/engine";
  RpcResult r = invoke(api, instance, 1, svc, "config", "");
  check(r.ok, "config RPC succeeds");
  check(has(r.body, "\"mtp_verify_share_experts\":0") &&
            has(r.body, "\"mtp_verify_cell_reuse\":0") &&
            has(r.body, "\"mtp_seed_f16\":0") &&
            has(r.body, "\"mtp_seed_bf16\":1") &&
            has(r.body, "\"mtp_seed_threads\":8"),
        "config RPC returns exact defaults");

  r = invoke(api, instance, 2, svc, "set_config",
             "{\"mtp_verify_share_experts\":1,"
             "\"mtp_verify_cell_reuse\":true,"
             "\"mtp_seed_threads\":4}");
  check(r.ok && has(r.body, "\"mtp_verify_share_experts\":1") &&
            has(r.body, "\"mtp_verify_cell_reuse\":1") &&
            has(r.body, "\"mtp_seed_bf16\":1") &&
            has(r.body, "\"mtp_seed_threads\":4"),
        "set_config applies flag/bool/thread fields");

  r = invoke(api, instance, 3, svc, "config", "{}");
  check(r.ok && has(r.body, "\"mtp_verify_share_experts\":1") &&
            has(r.body, "\"mtp_verify_cell_reuse\":1") &&
            has(r.body, "\"mtp_seed_threads\":4"),
        "config RPC reads back persisted values");

  r = invoke(api, instance, 4, svc, "set_config",
             "{\"config\":{\"mtp_verify_share_experts\":0}}");
  check(r.ok && has(r.body, "\"mtp_verify_share_experts\":0") &&
            has(r.body, "\"mtp_verify_cell_reuse\":1"),
        "set_config accepts nested config object partial patch");

  r = invoke(api, instance, 5, svc, "set_config",
             "{\"mtp_seed_threads\":99}");
  check(!r.ok && r.code == "INVALID_ARGUMENT" && has(r.message, "0..64"),
        "set_config rejects out-of-range threads");
  r = invoke(api, instance, 6, svc, "set_config", "{\"mtp_bogus\":1}");
  check(!r.ok && r.code == "INVALID_ARGUMENT",
        "set_config rejects unknown fields");
  r = invoke(api, instance, 7, svc, "set_config",
             "{\"mtp_seed_f16\":2}");
  check(!r.ok && r.code == "INVALID_ARGUMENT",
        "set_config rejects non-boolean flag values");
  r = invoke(api, instance, 8, svc, "config", "");
  check(r.ok && has(r.body, "\"mtp_verify_cell_reuse\":1") &&
            has(r.body, "\"mtp_seed_threads\":4"),
        "failed set_config leaves previous values intact");

  r = invoke(api, instance, 9, svc, "set_config",
             "{\"mtp_verify_share_experts\":0,"
             "\"mtp_verify_cell_reuse\":0,"
             "\"mtp_seed_threads\":0}");
  check(r.ok && has(r.body, "\"mtp_verify_share_experts\":0") &&
            has(r.body, "\"mtp_verify_cell_reuse\":0") &&
            has(r.body, "\"mtp_seed_threads\":8"),
        "set_config restores defaults (0 threads maps to default 8)");

  api.destroy(instance);
  dlclose(lib);
  std::printf("test_engine_config_rpc: %s (%d failures)\n",
              fails ? "FAIL" : "OK", fails);
  return fails ? 1 : 0;
}
