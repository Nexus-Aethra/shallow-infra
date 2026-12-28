// Pure-C backend driver contract + adapter driver-path tests (CPU-only).
#include "shallow_infra/memory/backend_driver_api.h"
#include "shallow_infra/memory/driver_memory_backend.hpp"
#include "shallow_infra/memory/nexusdb_adapter.hpp"
#include "shallow_infra/memory/vram_manager.hpp"
#include "fake_driver.hpp"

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
} // namespace

int main() {
    fake_driver::reset();
    const si_backend_driver_api_t *drv = fake_driver::api();
    check(si_backend_driver_validate(drv, 0) == 0, "valid fake driver accepted");
    check(si_backend_driver_validate(drv, SI_BACKEND_CAP_ASYNC_COPY | SI_BACKEND_CAP_DEVICE_SYNC) == 0,
          "required capabilities checked via probe");
    check(si_backend_driver_validate(drv, 0x80000000u) < 0,
          "missing required capability rejected by validate");

    si_backend_driver_api_t broken = *drv;
    broken.copy_d2h = nullptr;
    check(si_backend_driver_validate(&broken, 0) < 0, "missing mandatory op rejected");
    broken = *drv;
    broken.abi_version = 99;
    check(si_backend_driver_validate(&broken, 0) < 0, "bad abi version rejected");
    broken = *drv;
    broken.struct_size = 4;
    check(si_backend_driver_validate(&broken, 0) < 0, "small struct_size rejected");

    si_backend_probe_info_t probe{};
    check(drv->probe(&probe) == 0 && probe.abi_version == SI_BACKEND_DRIVER_ABI_VERSION,
          "probe returns contract version");
    check((probe.capabilities & SI_BACKEND_CAP_ASYNC_COPY) != 0,
          "probe advertises async copy capability");

    si_backend_card_t *card = nullptr;
    check(drv->open_card(0, &card) == 0 && card != nullptr, "open_card(0)");
    DriverMemoryBackend mem(drv, card);
    MemoryInfo info{};
    check(mem.memory_info(&info) && info.total_bytes == (8ull << 20),
          "DriverMemoryBackend memory_info via driver");

    // Driver copy request/fence contract smoke.
    std::vector<uint8_t> host_src(64, 0x5A), host_dst(64, 0);
    void *hbm = mem.device_alloc(64);
    check(hbm != nullptr, "driver hbm_alloc");
    si_backend_copy_request_t req{};
    req.direction = SI_BACKEND_COPY_H2D;
    req.dst = hbm;
    req.src = host_src.data();
    req.bytes = 64;
    req.stream = nullptr;
    uint64_t fence = 0;
    check(drv->begin_copy(card, &req, &fence) == 0 && fence != 0, "driver begin_copy");
    int ready = 0;
    check(drv->poll_fence(card, fence, &ready) == 0 && ready == 1, "driver poll_fence ready");
    check(drv->release_fence(card, fence) == 0, "driver release_fence");
    si_backend_copy_request_t back = req;
    back.direction = SI_BACKEND_COPY_D2H;
    back.dst = host_dst.data();
    back.src = hbm;
    check(drv->copy_d2h(card, back.dst, back.src, 64, nullptr) == 0, "driver copy_d2h");
    check(host_dst == host_src, "driver async H2D + D2H round-trip");
    check(mem.device_free(hbm, 64), "driver hbm_free");

    // VramBackendAdapter driver-contract path over the single VramManager.
    VramManager mgr;
    BudgetPlan plan;
    plan.usable_bytes = 8ull << 20;
    plan.reserve_bytes = 0;
    PoolSpec spec;
    spec.name = "device_arena";
    spec.kind = PoolKind::Arena;
    spec.bytes = 4ull << 20;
    spec.alignment = 256;
    plan.pools.push_back(spec);
    std::string err;
    check(mgr.init(plan, &mem, &err), "VramManager init over driver wrapper");
    VramBackendAdapter adapter;
    check(adapter.init(&mgr, drv, card, nullptr, &err) == MemoryStatus::Ok,
          "VramBackendAdapter driver-contract init");
    const si_vram_backend_ops_t *ops = adapter.ops();
    check(ops && ops->abi_version == SI_VRAM_BACKEND_ABI_VERSION &&
          ops->allocate && ops->begin_copy && ops->poll_fence,
          "adapter exposes complete NexusDB si_vram_backend_ops_t");
    uint32_t slot = 0;
    check(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 1024, &slot) == 0,
          "NexusDB op allocate via driver -> VramManager lease");
    const char payload[16] = "driver-contract";
    check(ops->write_slot(ops->user_data, SI_VRAM_TIER_HBM, slot, payload, 16) == 0,
          "NexusDB op write_slot via driver");
    char readback[16] = {};
    check(ops->read_slot(ops->user_data, SI_VRAM_TIER_HBM, slot, readback, 16) == 0 &&
          std::memcmp(payload, readback, 16) == 0,
          "NexusDB op read_slot via driver round-trip");
    check(ops->deallocate(ops->user_data, SI_VRAM_TIER_HBM, slot) == 0,
          "NexusDB op deallocate via driver");
    check(adapter.shutdown(), "adapter shutdown");
    mgr.shutdown();
    drv->close_card(card);
    check(fake_driver::state()->card.live_allocations == 0, "no driver allocations leaked");
    check(fake_driver::state()->card.stream_count == 0 && fake_driver::state()->card.event_count == 0,
          "no stream/event handles leaked");

    // Invalid driver rejected by adapter init.
    VramBackendAdapter bad;
    check(bad.init(&mgr, &broken, card, nullptr, &err) != MemoryStatus::Ok,
          "adapter rejects invalid driver contract");

    if (g_fails == 0) std::printf("test_driver_contract: OK\n");
    return g_fails == 0 ? 0 : 1;
}
