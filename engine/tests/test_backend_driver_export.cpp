// Backend plugin export contract check (CPU-only; does not touch GPU memory).
#include "shallow_infra/memory/backend_driver_api.h"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>

namespace {
int g_fails = 0;
void check(bool ok, const char *msg) {
    if (!ok) { std::printf("FAIL: %s\n", msg); ++g_fails; }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) { std::printf("usage: %s <backend-plugin.so>\n", argv[0]); return 2; }
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("FAIL: dlopen: %s\n", dlerror()); return 1; }
    auto get_api = reinterpret_cast<const si_backend_driver_api_t *(*)()>(
        dlsym(lib, "si_backend_driver_api"));
    auto get_ver = reinterpret_cast<uint32_t (*)()>(
        dlsym(lib, "si_backend_driver_contract_version"));
    check(get_api != nullptr, "si_backend_driver_api exported");
    check(get_ver != nullptr, "si_backend_driver_contract_version exported");
    if (!get_api || !get_ver) { dlclose(lib); return 1; }
    check(get_ver() == SI_BACKEND_DRIVER_ABI_VERSION, "contract version matches header");
    const si_backend_driver_api_t *api = get_api();
    check(si_backend_driver_validate(api, 0) == 0, "exported driver table passes validation");
    check(api && api->backend_family == SI_BACKEND_FAMILY_MI50_GFX906,
          "driver reports MI50/gfx906 family");
    si_backend_probe_info_t probe{};
    check(api && api->probe(&probe) == 0 && probe.abi_version == SI_BACKEND_DRIVER_ABI_VERSION,
          "driver probe succeeds with ABI version");
    check((probe.capabilities & SI_BACKEND_CAP_ASYNC_COPY) != 0,
          "driver advertises async copy");
    si_backend_card_t *card = nullptr;
    check(api && api->open_card(0, &card) == 0 && card != nullptr,
          "driver opens card 0 with bound card config");
    if (card) api->close_card(card);
    dlclose(lib);
    if (g_fails == 0) std::printf("test_backend_driver_export: OK\n");
    return g_fails == 0 ? 0 : 1;
}
