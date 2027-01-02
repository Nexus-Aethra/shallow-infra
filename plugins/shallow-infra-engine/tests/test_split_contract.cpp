// CPU-only contract probe for the three-plugin split:
// engine (single runtime/memory owner) + Qwen4 model + per-card MI50 backend.
#include "../../shallow-infra-model-qwen4/cpp/plugin/model_qwen4_api.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const char * what) {
  std::printf("%s: %s\n", ok ? "OK" : "FAIL", what);
  if (!ok) ++fails;
}
template <typename T>
T sym(void * lib, const char * name) {
  return reinterpret_cast<T>(dlsym(lib, name));
}
}  // namespace

int main(int argc, char ** argv) {
  if (argc == 3 && std::strcmp(argv[1], "env-probe") == 0) {
    void * lib = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    check(lib != nullptr, "env-probe backend dlopen");
    if (!lib) return 1;
    auto cfg = sym<int (*)(const char *)>(lib, "si_mi50_card_configure");
    auto dev_idx = sym<int (*)()>(lib, "si_hip_gfx906_device_index");
    check(cfg && cfg("") == 0, "env-probe empty config uses SI_MI50_CARD_INDEX");
    check(dev_idx && dev_idx() == 1, "env-probe bound card index is 1");
    dlclose(lib);
    return fails ? 1 : 0;
  }
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s <engine.so> <model.so> <backend.so>\n", argv[0]);
    return 2;
  }
  void * engine = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  check(engine != nullptr, "engine plugin dlopen");
  if (engine) {
    check(sym<void *>(engine, "clevis_plugin_entry") != nullptr,
          "engine exports clevis_plugin_entry");
    check(sym<void *>(engine, "clevis_plugin_descriptor") != nullptr,
          "engine exports clevis_plugin_descriptor");
    check(sym<void *>(engine, "si_model_qwen4_create") == nullptr,
          "engine does not embed model implementation");
  }
  void * model = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  check(model != nullptr, "model plugin dlopen");
  if (model) {
    auto abi = sym<unsigned int (*)()>(model, "si_model_qwen4_abi_version");
    auto desc = sym<const char * (*)()>(model, "si_model_qwen4_descriptor_json");
    auto create = sym<int (*)(void *, const char *, int, int, void **, char *, size_t)>(
        model, "si_model_qwen4_create");
    auto destroy = sym<void (*)(void *)>(model, "si_model_qwen4_destroy");
    check(abi && abi() == 1u, "model plugin ABI v1");
    check(desc && std::string(desc()).find("Qwen4") != std::string::npos,
          "model plugin descriptor reports Qwen4");
    check(create != nullptr && destroy != nullptr, "model C ABI create/destroy present");
    auto cfg_defaults = sym<int (*)(si_model_qwen4_config_t *)>(
        model, "si_model_qwen4_config_defaults");
    auto cfg_get = sym<int (*)(si_model_qwen4_config_t *)>(
        model, "si_model_qwen4_config_get");
    auto cfg_set = sym<int (*)(const si_model_qwen4_config_t *, char *, size_t)>(
        model, "si_model_qwen4_config_set");
    check(cfg_defaults && cfg_get && cfg_set,
          "model C ABI tuning config present");
    if (cfg_defaults && cfg_get && cfg_set) {
      si_model_qwen4_config_t c{};
      char err[128] = {0};
      check(cfg_defaults(&c) == 0 && c.struct_size == sizeof(c) &&
                c.version == SI_MODEL_QWEN4_CONFIG_VERSION,
            "config defaults populate struct header");
      const int32_t saved = c.mtp_verify_share_experts;
      c.mtp_verify_share_experts = saved ? 0 : 1;
      check(cfg_set(&c, err, sizeof(err)) == 0,
            "config set accepts valid struct");
      si_model_qwen4_config_t got{};
      check(cfg_get(&got) == 0 &&
                got.mtp_verify_share_experts == c.mtp_verify_share_experts,
            "config get returns applied value");
      c.mtp_seed_threads = 99;
      err[0] = '\0';
      check(cfg_set(&c, err, sizeof(err)) != 0 && err[0] != '\0',
            "config set rejects out-of-range threads");
      check(cfg_defaults(&c) == 0 && cfg_set(&c, err, sizeof(err)) == 0,
            "config defaults restore succeeds");
    }
    check(sym<void *>(model, "MemoryInstance") == nullptr &&
              sym<void *>(model, "VramManager") == nullptr,
          "model plugin does not expose memory owner symbols");
    if (create) {
      void * handle = reinterpret_cast<void *>(0x1);
      char err[256] = {0};
      const int rc = create(nullptr, "/definitely/not/a/model/dir", 1, 0,
                            &handle, err, sizeof(err));
      check(rc != 0 && handle == nullptr, "model create fails cleanly on missing model");
      check(std::strlen(err) > 0, "model create reports error text");
    }
    if (destroy) destroy(nullptr);
  }
  void * backend = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
  check(backend != nullptr, "backend plugin dlopen");
  if (backend) {
    auto abi = sym<unsigned int (*)()>(backend, "si_mi50_card_abi_version");
    auto cfg = sym<int (*)(const char *)>(backend, "si_mi50_card_configure");
    auto ident = sym<const char * (*)()>(backend, "si_mi50_card_identity_json");
    auto dev_idx = sym<int (*)()>(backend, "si_hip_gfx906_device_index");
    auto apply_dev = sym<int (*)()>(backend, "si_hip_gfx906_apply_device");
    auto mem_alloc = sym<void *>(backend, "si_hip_gfx906_mem_alloc");
    check(abi && abi() == 1u, "MI50 backend card ABI v1");
    check(cfg && cfg("card=1") == 0, "MI50 backend accepts card=1 config");
    check(cfg && cfg("") == 0 && dev_idx && dev_idx() == 1,
          "empty config preserves per-card binding");
    check(cfg && cfg("card=0") != 0 && dev_idx && dev_idx() == 1,
          "conflicting per-card config is rejected (one card per process)");
    check(ident && std::string(ident()).find("\"card_index\":1") != std::string::npos,
          "MI50 backend reports bound card identity");
    check(apply_dev != nullptr, "MI50 backend exposes per-thread device apply");
    check(mem_alloc != nullptr, "MI50 backend owns raw device ABI");
    check(sym<void *>(backend, "MemoryInstance") == nullptr &&
              sym<void *>(backend, "VramManager") == nullptr &&
              sym<void *>(backend, "si_memory_instance_create") == nullptr,
          "MI50 backend does not embed engine memory service");
  }
  if (engine) dlclose(engine);
  if (model) dlclose(model);
  if (backend) dlclose(backend);
  std::printf("test_split_contract: %s (%d failures)\n", fails ? "FAIL" : "OK", fails);
  return fails ? 1 : 0;
}
