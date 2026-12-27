// CPU-only unit test for VramManager (fake platform hooks, no GPU needed).
//
// Covers: budget validation, arena alignment/free-list coalescing, FixedSlot
// slot leases + generation bump on reuse, owner/purpose/session tags, pin,
// refcount, fence-bound release_after + poll_reap, pool stats/peak.
#include "../memory/vram_manager.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace si;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char * what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

struct FakeDevice {
    std::vector<void *> blocks;
    size_t live_bytes = 0;
    int alloc_calls = 0;
};

void * fake_alloc(void * ctx, size_t bytes) {
    FakeDevice * d = static_cast<FakeDevice *>(ctx);
    ++d->alloc_calls;
    void * p = std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
    if (p) {
        ++g_checks;
        std::memset(p, 0, bytes);
        d->blocks.push_back(p);
        d->live_bytes += bytes;
    }
    return p;
}

void fake_free(void * ctx, void * ptr, size_t bytes) {
    FakeDevice * d = static_cast<FakeDevice *>(ctx);
    std::free(ptr);
    d->live_bytes -= bytes;
}

VramPoolSpec arena(const char * name, VramPurpose purpose, size_t bytes) {
    VramPoolSpec s;
    s.name = name;
    s.purpose = purpose;
    s.kind = VramPoolKind::Arena;
    s.bytes = bytes;
    s.alignment = 256;
    return s;
}

VramPoolSpec slots(const char * name, VramPurpose purpose, size_t bytes, size_t slot_bytes) {
    VramPoolSpec s;
    s.name = name;
    s.purpose = purpose;
    s.kind = VramPoolKind::FixedSlot;
    s.bytes = bytes;
    s.slot_bytes = slot_bytes;
    s.alignment = 256;
    return s;
}

} // namespace

int main() {
    VramManager & vm = VramManager::instance();
    FakeDevice dev;
    VramPlatform plat;
    plat.ctx = &dev;
    plat.alloc = &fake_alloc;
    plat.free = &fake_free;
    plat.query = nullptr;

    // --- 1. Invalid plan rejected before any allocation --------------------
    {
        VramBudgetPlan plan;
        plan.usable_bytes = 1000;
        plan.reserve_bytes = 200;
        plan.pools.push_back(arena("w", VramPurpose::StaticWeights, 900));
        std::string err;
        check(!vm.init(plan, plat, &err), "plan exceeding usable_bytes rejected");
        check(dev.alloc_calls == 0, "rejected plan performs no physical alloc");
    }
    {
        VramBudgetPlan plan;
        plan.usable_bytes = 1000;
        plan.pools.push_back(slots("bad", VramPurpose::ExpertSlotPool, 100, 30));
        std::string err;
        check(!vm.init(plan, plat, &err), "FixedSlot bytes % slot_bytes != 0 rejected");
    }

    // --- 2. Valid plan: arena + two FixedSlot pools ------------------------
    VramBudgetPlan plan;
    plan.usable_bytes = 1 << 20; // 1 MiB
    plan.reserve_bytes = 1 << 18;
    plan.pools.push_back(arena("static_weights", VramPurpose::StaticWeights, 256 << 10));
    plan.pools.push_back(arena("workspace", VramPurpose::WorkspaceActivations, 128 << 10));
    plan.pools.push_back(slots("expert_slots", VramPurpose::ExpertSlotPool, 64 << 10, 1 << 10)); // 64 slots x 1 KiB
    plan.pools.push_back(slots("qsa_kv_pages", VramPurpose::QsaKvPages, 64 << 10, 4 << 10));    // 16 pages x 4 KiB
    std::string err;
    check(vm.init(plan, plat, &err), "valid plan init");
    if (g_failures) return 1;
    check(dev.alloc_calls == 4, "one physical alloc per pool");
    check(vm.initialized(), "initialized()");
    const int p_ws = vm.find_pool("workspace");
    const int p_ex = vm.find_pool("expert_slots");
    const int p_kv = vm.find_pool("qsa_kv_pages");
    check(p_ws == 1 && p_ex == 2 && p_kv == 3, "find_pool by name");
    check(vm.pool_base(static_cast<uint32_t>(p_ex)) != nullptr, "pool_base non-null");

    // --- 3. Arena alloc: alignment, tags, no overlap -----------------------
    uint64_t a1 = vm.alloc(VramOwner::Engine, VramPurpose::StaticWeights, 0, 100, 256);
    uint64_t a2 = vm.alloc(VramOwner::DeviceBackend, VramPurpose::StaticWeights, 7, 1, 256);
    check(a1 != 0 && a2 != 0, "arena alloc");
    VramLease l1{}, l2{};
    check(vm.lease_info(a1, &l1) && vm.lease_info(a2, &l2), "lease_info");
    check(l1.offset == 0 && l1.bytes == 100, "first arena lease at offset 0");
    check(l2.offset == 256, "second arena lease 256-aligned");
    check(l1.purpose == VramPurpose::StaticWeights && l2.session_id == 7, "purpose/session tags");
    check(l1.owner == VramOwner::Engine && l2.owner == VramOwner::DeviceBackend, "owner tag");
    check(static_cast<char *>(l2.ptr) == static_cast<char *>(l1.ptr) + 256, "ptr = base + offset");
    check(l1.generation < l2.generation, "generation increases per allocation");

    // OOM in arena returns 0.
    uint64_t big = vm.alloc(VramOwner::Test, VramPurpose::WorkspaceActivations, 0, 1 << 20);
    check(big == 0, "OOM in arena returns 0");

    // --- 4. Pin / refcount / release / coalescing --------------------------
    check(vm.pin(a1) && vm.pinned(a1), "pin");
    check(vm.unpin(a1) && !vm.pinned(a1), "unpin");
    vm.retain(a1);
    check(vm.refcount(a1) == 2, "retain bumps refcount");
    check(!vm.release(a1), "release with refcount>1 does not retire");
    check(vm.lease_valid(a1) && vm.refcount(a1) == 1, "still live after partial release");
    check(vm.release(a1), "final release retires");
    check(!vm.lease_valid(a1), "retired lease not live");
    check(vm.lease_info(a1, &l1), "retired lease info still queryable");
    check(!vm.release(a1), "double release rejected");
    // Retired-without-fence is immediately reapable.
    size_t reaped = vm.poll_reap([](uint64_t) { return false; });
    check(reaped == 1, "reap of fence-less retired lease");
    check(!vm.lease_info(a1, nullptr), "reaped lease discarded");
    // Freeing a2 coalesces back to the full arena; re-alloc at offset 0.
    check(vm.release(a2), "release a2");
    vm.poll_reap(nullptr);
    uint64_t a3 = vm.alloc(VramOwner::Engine, VramPurpose::StaticWeights, 0, 100, 256);
    VramLease l3{};
    vm.lease_info(a3, &l3);
    check(l3.offset == 0 && l3.bytes == 100, "coalesced arena reuses offset 0");
    vm.release(a3);
    vm.poll_reap(nullptr);

    // --- 5. FixedSlot: alloc_slot, reuse generation bump, fence reap -------
    uint64_t s1 = vm.alloc_slot(static_cast<uint32_t>(p_ex), VramOwner::ExpertCache, 11, -1);
    uint64_t s2 = vm.alloc_slot(static_cast<uint32_t>(p_ex), VramOwner::ExpertCache, 11, -1);
    VramLease sl1{}, sl2{};
    check(s1 && s2 && vm.lease_info(s1, &sl1) && vm.lease_info(s2, &sl2), "slot lease");
    check(sl1.slot_index == 0 && sl2.slot_index == 1, "sequential slots");
    check(sl1.bytes == 1024 && sl2.ptr == static_cast<char *>(sl1.ptr) + 1024, "slot stride");
    // Explicit slot index; occupied slot rejected.
    uint64_t s3 = vm.alloc_slot(static_cast<uint32_t>(p_kv), VramOwner::PageManager, 22, 5);
    VramLease sl3{};
    check(s3 && vm.lease_info(s3, &sl3) && sl3.slot_index == 5, "explicit slot index");
    check(vm.alloc_slot(static_cast<uint32_t>(p_kv), VramOwner::PageManager, 22, 5) == 0,
          "occupied slot rejected");

    // Fence-bound release: not reaped while fence pending, reaped once ready.
    std::map<uint64_t, bool> fence_ready;
    fence_ready[42] = false;
    check(vm.release_after(s1, 42), "release_after retires with fence");
    check(!vm.lease_valid(s1), "fence-retired lease not live");
    auto ready = [&](uint64_t ev) { return fence_ready[ev]; };
    check(vm.poll_reap(ready) == 0, "fence-pending lease NOT reaped");
    check(vm.alloc_slot(static_cast<uint32_t>(p_ex), VramOwner::ExpertCache, 11, 0) == 0,
          "slot still occupied while retired pending fence");
    fence_ready[42] = true;
    check(vm.poll_reap(ready) == 1, "fence-ready lease reaped");
    uint64_t s4 = vm.alloc_slot(static_cast<uint32_t>(p_ex), VramOwner::ExpertCache, 11, 0);
    VramLease sl4{};
    check(s4 && vm.lease_info(s4, &sl4), "slot 0 reusable after reap");
    check(sl4.generation > sl1.generation, "generation bumped on slot reuse");
    check(sl4.slot_index == 0 && sl4.offset == 0, "reused slot index 0");

    // --- 6. Stats ----------------------------------------------------------
    VramStats st;
    vm.stats(&st);
    check(st.live_leases == 3, "stats live leases (s2,s3,s4)");
    check(st.pool_total_bytes == plan.pools[0].bytes + plan.pools[1].bytes + plan.pools[2].bytes + plan.pools[3].bytes,
          "pool_total_bytes");
    check(st.used_bytes >= 2048 + 4096, "used bytes accounts slots");
    check(st.alloc_calls >= 8 && st.release_calls >= 5, "alloc/release counters");
    check(st.generation_bumps >= 2, "generation_bumps after reaps");
    bool ex_pool_ok = false;
    for (const VramPoolStats & ps : st.pools) {
        if (ps.name == "expert_slots") {
            ex_pool_ok = (ps.capacity_bytes == (64 << 10) && ps.live_slots == 2 &&
                          ps.kind == VramPoolKind::FixedSlot);
        }
    }
    check(ex_pool_ok, "expert_slots pool stats");

    // --- 7. Shutdown frees everything --------------------------------------
    vm.shutdown();
    check(!vm.initialized(), "shutdown clears initialized");
    check(dev.live_bytes == 0, "shutdown frees all physical pools");
    check(vm.alloc(VramOwner::Test, VramPurpose::TestScratch, 0, 16) == 0, "alloc after shutdown fails");

    if (g_failures == 0) {
        std::printf("test_vram_manager: OK (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("test_vram_manager: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}