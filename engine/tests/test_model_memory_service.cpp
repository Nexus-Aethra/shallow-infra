// ModelMemoryService composition-root tests: backend driver -> VramManager ->
// VramBackendAdapter (NexusDB si_vram_backend_ops_t).  CPU-only fake driver.
#include "model_memory_service.hpp"
#include "fake_driver.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace si;

namespace {
int g_fails = 0;
void check(bool ok, const char *msg) {
    if (!ok) { std::printf("FAIL: %s\n", msg); ++g_fails; }
}
} // namespace

int main() {
    fake_driver::reset();
    const si_backend_driver_api_t *drv = fake_driver::api();

    // Invalid driver contract fails fast.
    si_backend_driver_api_t broken = *drv;
    broken.begin_copy = nullptr;
    ModelMemoryConfig cfg;
    cfg.arena_bytes = 1ull << 20;
    cfg.reserve_bytes = 64ull << 10;
    std::string err;
    {
        ModelMemoryService bad;
        check(!bad.init(&broken, 0, cfg, &err), "missing mandatory driver op rejected");
        check(!bad.initialized(), "failed init leaves service uninitialized");
    }

    // Missing required capability fails fast.
    fake_driver::reset();
    fake_driver::state()->capabilities = SI_BACKEND_CAP_PINNED_HOST;
    {
        ModelMemoryService bad;
        check(!bad.init(drv, 0, cfg, &err), "missing async-copy capability rejected");
    }

    // Valid fake driver -> service + adapter ops work end-to-end.
    fake_driver::reset();
    {
        ModelMemoryService svc;
        check(svc.init(drv, 0, cfg, &err), "ModelMemoryService init via fake driver");
        check(svc.vramManager() != nullptr && svc.adapter() != nullptr && svc.card() != nullptr,
              "service exposes manager/adapter/card");
        check(svc.probe().backend_family == 0xFA7Eu, "probe metadata retained");
        const si_vram_backend_ops_t *ops = svc.adapter()->ops();
        check(ops && ops->abi_version == SI_VRAM_BACKEND_ABI_VERSION,
              "adapter supplies NexusDB backend ops");
        uint32_t slot = 0;
        check(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &slot) == 0,
              "adapter allocate HBM via driver/VramManager");
        const char msg[12] = "slot-memory";
        char back[12] = {};
        check(ops->write_slot(ops->user_data, SI_VRAM_TIER_HBM, slot, msg, sizeof(msg)) == 0,
              "adapter write_slot");
        check(ops->read_slot(ops->user_data, SI_VRAM_TIER_HBM, slot, back, sizeof(back)) == 0 &&
              std::memcmp(msg, back, sizeof(msg)) == 0, "adapter read_slot round-trip");
        check(ops->deallocate(ops->user_data, SI_VRAM_TIER_HBM, slot) == 0,
              "adapter deallocate HBM");
        svc.shutdown();
        check(!svc.initialized(), "shutdown clears service");
        check(fake_driver::state()->card.live_allocations == 0, "no HBM allocation leaked");
        check(fake_driver::state()->card.stream_count == 0 &&
              fake_driver::state()->card.event_count == 0, "no stream/event leaked");
    }

    // Driver mem_info failure fails init and releases card state.
    fake_driver::reset();
    fake_driver::state()->card.fail_mem_info = true;
    {
        ModelMemoryService bad;
        check(!bad.init(drv, 0, cfg, &err), "mem_info failure rejects init");
    }
    fake_driver::reset();
    // Card index beyond max rejected.
    {
        ModelMemoryService bad;
        check(!bad.init(drv, 99, cfg, &err), "card index beyond max rejected");
    }

    if (g_fails == 0) std::printf("test_model_memory_service: OK\n");
    return g_fails == 0 ? 0 : 1;
}
