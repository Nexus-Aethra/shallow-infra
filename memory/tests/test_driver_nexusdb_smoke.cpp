// End-to-end kernel/driver smoke: backend driver contract -> DriverMemoryBackend
// -> VramManager -> VramBackendAdapter -> real libnexusdb.so si_vram_*.
// Requires NEXUSDB_LIB (built libnexusdb.so); CPU-only.
#include "shallow_infra/memory/driver_memory_backend.hpp"
#include "shallow_infra/memory/nexusdb_adapter.hpp"
#include "shallow_infra/memory/vram_manager.hpp"
#include "fake_driver.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace si::memory;

namespace {
int g_fails = 0;
void check(bool ok, const char *msg) {
    if (!ok) { std::printf("FAIL: %s\n", msg); ++g_fails; }
}
template <typename Fn>
bool sym(void *h, const char *name, Fn &out) {
    void *p = dlsym(h, name);
    std::memcpy(&out, &p, sizeof(out));
    return p != nullptr;
}
} // namespace

int main() {
    const char *path = std::getenv("NEXUSDB_LIB");
    if (!path || !*path) { std::printf("SKIP test_driver_nexusdb_smoke\n"); return 77; }
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::printf("FAIL dlopen: %s\n", dlerror()); return 1; }

    int (*create)(const si_vram_config_t *, si_vram_engine_t **) = nullptr;
    int (*destroy)(si_vram_engine_t *) = nullptr;
    int (*last_err)(si_vram_engine_t *, char *, size_t) = nullptr;
    int (*ensure)(si_vram_engine_t *, const si_vram_page_key_t *, uint64_t,
                  si_vram_page_info_t *) = nullptr;
    int (*write)(si_vram_engine_t *, uint64_t, uint32_t, uint32_t, const void *,
                 uint64_t, si_vram_page_info_t *) = nullptr;
    int (*read)(si_vram_engine_t *, uint64_t, uint32_t, uint32_t, void *, uint64_t) = nullptr;
    int (*drop)(si_vram_engine_t *, uint64_t) = nullptr;
    check(sym(h, "si_vram_engine_create", create) && sym(h, "si_vram_engine_destroy", destroy) &&
          sym(h, "si_vram_engine_last_error", last_err) && sym(h, "si_vram_ensure_page", ensure) &&
          sym(h, "si_vram_write_page", write) && sym(h, "si_vram_read_page", read) &&
          sym(h, "si_vram_drop_page", drop), "resolve NexusDB C ABI symbols");
    if (g_fails) { dlclose(h); return 1; }

    fake_driver::reset();
    const si_backend_driver_api_t *drv = fake_driver::api();
    check(si_backend_driver_validate(drv, 0) == 0, "driver contract valid");
    si_backend_card_t *card = nullptr;
    check(drv->open_card(0, &card) == 0 && card, "driver open_card");

    DriverMemoryBackend backend(drv, card);
    VramManager mgr;
    BudgetPlan plan;
    plan.usable_bytes = 8ull << 20;
    plan.reserve_bytes = 0;
    PoolSpec spec;
    spec.name = "device_arena"; spec.kind = PoolKind::Arena;
    spec.bytes = 4ull << 20; spec.alignment = 256;
    plan.pools.push_back(spec);
    std::string err;
    check(mgr.init(plan, &backend, &err), "VramManager init over driver backend");
    VramBackendAdapter adapter;
    check(adapter.init(&mgr, drv, card, nullptr, &err) == MemoryStatus::Ok,
          "adapter init from driver contract");

    si_vram_config_t cfg{};
    cfg.page_bytes = 4096;
    cfg.hbm_bytes_limit = 4ull << 20;
    cfg.host_ram_bytes_limit = 4ull << 20;
    cfg.backend = adapter.ops();
    si_vram_engine_t *engine = nullptr;
    check(create(&cfg, &engine) == SI_VRAM_OK && engine != nullptr,
          "si_vram_engine_create with driver-backed adapter ops");
    if (!engine) { adapter.shutdown(); mgr.shutdown(); drv->close_card(card); dlclose(h); return 1; }

    si_vram_page_key_t key{1, 0, SI_VRAM_PAGE_KIND_KV, 0};
    si_vram_page_info_t info{};
    check(ensure(engine, &key, 4096, &info) == SI_VRAM_OK, "ensure logical page");
    std::vector<uint8_t> payload(4096), out(4096, 0);
    for (size_t i = 0; i < payload.size(); ++i)
        payload[i] = static_cast<uint8_t>((i * 7 + 11) & 0xff);
    check(write(engine, info.page_id, 0, 0, payload.data(), payload.size(), &info) == SI_VRAM_OK,
          "write page through driver/backend adapter");
    check(read(engine, info.page_id, 0, 0, out.data(), out.size()) == SI_VRAM_OK &&
          out == payload, "read page round-trip via driver");
    check(drop(engine, info.page_id) == SI_VRAM_OK, "drop page");
    check(destroy(engine) == SI_VRAM_OK, "destroy NexusDB engine");
    check(adapter.shutdown(), "shutdown adapter");
    mgr.shutdown();
    drv->close_card(card);
    check(fake_driver::state()->card.live_allocations == 0, "no driver allocations leaked");
    dlclose(h);
    if (g_fails == 0) std::printf("test_driver_nexusdb_smoke: OK\n");
    return g_fails == 0 ? 0 : 1;
}
