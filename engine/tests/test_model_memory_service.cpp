// ModelMemoryService composition-root tests: backend driver -> VramManager ->
// VramBackendAdapter (NexusDB si_vram_backend_ops_t).  CPU-only fake driver.
#include "memory/model_memory_service.hpp"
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
        // memsetDevice is synchronous fail-closed: enqueue + stream_sync.
        void *raw = drv->hbm_alloc(svc.card(), 64, 256);
        check(raw != nullptr, "raw alloc for memsetDevice sync test");
        const uint32_t sync_before = fake_driver::state()->stream_sync_calls;
        check(svc.memsetDevice(raw, 0x5A, 64), "memsetDevice succeeds");
        check(fake_driver::state()->stream_sync_calls == sync_before + 1,
              "memsetDevice waits on copy stream before returning");
        fake_driver::state()->fail_stream_sync = true;
        check(!svc.memsetDevice(raw, 0, 64), "memsetDevice fails closed when stream sync fails");
        fake_driver::state()->fail_stream_sync = false;
        (void)drv->hbm_free(svc.card(), raw, 64);
        svc.shutdown();
        check(!svc.initialized(), "shutdown clears service");
        check(fake_driver::state()->card.live_allocations == 0, "no HBM allocation leaked");
        check(fake_driver::state()->card.stream_count == 0 &&
              fake_driver::state()->card.event_count == 0, "no stream/event leaked");
    }

    // Driver mem_info failure fails init AND closes the opened card.
    fake_driver::reset();
    fake_driver::state()->card.fail_mem_info = true;
    {
        ModelMemoryService bad;
        check(!bad.init(drv, 0, cfg, &err), "mem_info failure rejects init");
        check(fake_driver::state()->open_calls == 1 && fake_driver::state()->close_calls == 1,
              "mem_info failure closes opened card");
    }
    fake_driver::reset();

    // Fail-closed shutdown: stream_sync failure keeps resources intact and
    // shutdown can be retried after the stream recovers.
    {
        ModelMemoryService svc;
        check(svc.init(drv, 0, cfg, &err), "init for fail-closed shutdown test");
        si_vram_backend_ops_t *ops = const_cast<si_vram_backend_ops_t *>(svc.adapter()->ops());
        uint32_t slot = 0;
        check(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &slot) == 0,
              "allocate before failed shutdown");
        fake_driver::state()->fail_stream_sync = true;
        check(!svc.shutdown(), "shutdown returns false when stream_sync fails");
        check(svc.initialized(), "failed shutdown keeps service initialized for retry");
        check(fake_driver::state()->open_calls == 1 && fake_driver::state()->close_calls == 0,
              "failed shutdown keeps card open");
        check(fake_driver::state()->card.live_allocations >= 1,
              "failed shutdown keeps HBM allocation alive");
        fake_driver::state()->fail_stream_sync = false;
        check(svc.shutdown(), "retry shutdown succeeds after stream recovers");
        check(!svc.initialized(), "retry shutdown clears service");
        check(fake_driver::state()->card.live_allocations == 0,
              "retry shutdown releases HBM allocations");
        check(fake_driver::state()->card.stream_count == 0 &&
              fake_driver::state()->card.event_count == 0,
              "retry shutdown releases stream/events");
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
