// CPU-only unit test for shallow-infra-memory VramManager (fake backend).
// Covers: budget validation, StateLayout -> PoolSpec, arena alignment/free-list
// coalescing, FixedSlot leases + generation bump on reuse, owner/purpose/
// session tags, pin, refcount, fence-bound release_after + poll_reap, stats.
#include "shallow_infra/memory/vram_manager.hpp"
#include "fake_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

using namespace si::memory;
using si::memory::test::FakeBackend;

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
PoolSpec arena(const char * name, Purpose purpose, size_t bytes) {
    PoolSpec s;
    s.name = name;
    s.purpose = purpose;
    s.kind = PoolKind::Arena;
    s.bytes = bytes;
    s.alignment = 256;
    return s;
}
PoolSpec slots(const char * name, Purpose purpose, size_t bytes, size_t slot_bytes) {
    PoolSpec s;
    s.name = name;
    s.purpose = purpose;
    s.kind = PoolKind::FixedSlot;
    s.bytes = bytes;
    s.slot_bytes = slot_bytes;
    s.alignment = 256;
    return s;
}
} // namespace

int main() {
    VramManager vm;
    FakeBackend backend;

    // --- 1. Invalid plans rejected before any physical allocation ----------
    {
        BudgetPlan plan;
        plan.usable_bytes = 1000;
        plan.reserve_bytes = 200;
        plan.pools.push_back(arena("w", Purpose::StaticWeights, 900));
        std::string err;
        check(!vm.init(plan, &backend, &err), "plan exceeding usable_bytes rejected");
        check(backend.alloc_calls == 0, "rejected plan performs no physical alloc");
    }
    {
        BudgetPlan plan;
        plan.usable_bytes = 1000;
        plan.pools.push_back(slots("bad", Purpose::ExpertSlotPool, 100, 30));
        std::string err;
        check(!vm.init(plan, &backend, &err), "FixedSlot bytes % slot_bytes != 0 rejected");
    }
    {
        std::string err;
        check(!vm.init(BudgetPlan{}, nullptr, &err), "null backend rejected");
    }

    // --- 2. Valid plan: arena + FixedSlot pools ----------------------------
    BudgetPlan plan;
    plan.usable_bytes = 1 << 20; // 1 MiB
    plan.reserve_bytes = 1 << 18;
    plan.pools.push_back(arena("static_weights", Purpose::StaticWeights, 256 << 10));
    plan.pools.push_back(arena("workspace", Purpose::WorkspaceActivations, 128 << 10));
    plan.pools.push_back(slots("expert_slots", Purpose::ExpertSlotPool, 64 << 10, 1 << 10)); // 64 x 1 KiB
    plan.pools.push_back(slots("kv_pages", Purpose::KVCachePages, 64 << 10, 4 << 10));       // 16 x 4 KiB
    std::string err;
    check(vm.init(plan, &backend, &err), "valid plan init");
    if (g_failures) return 1;
    check(backend.alloc_calls == 4, "one physical alloc per pool");
    check(vm.initialized() && vm.backend() == &backend, "initialized + backend()");
    const int p_ex = vm.find_pool("expert_slots");
    const int p_kv = vm.find_pool("kv_pages");
    check(p_ex == 2 && p_kv == 3, "find_pool by name");
    check(vm.pool_base(static_cast<uint32_t>(p_ex)) != nullptr, "pool_base non-null");

    // --- 3. Arena alloc: alignment, tags, no overlap -----------------------
    uint64_t a1 = vm.alloc(Owner::Engine, Purpose::StaticWeights, 0, 100, 256);
    uint64_t a2 = vm.alloc(Owner::DeviceBackend, Purpose::StaticWeights, 7, 1, 256);
    check(a1 != 0 && a2 != 0, "arena alloc");
    Lease l1{}, l2{};
    check(vm.lease_info(a1, &l1) && vm.lease_info(a2, &l2), "lease_info");
    check(l1.offset == 0 && l1.bytes == 100, "first arena lease at offset 0");
    check(l2.offset == 256, "second arena lease 256-aligned");
    check(l1.purpose == Purpose::StaticWeights && l2.session_id == 7, "purpose/session tags");
    check(l1.owner == Owner::Engine && l2.owner == Owner::DeviceBackend, "owner tag");
    check(static_cast<char *>(l2.ptr) == static_cast<char *>(l1.ptr) + 256, "ptr = base + offset");
    check(l1.generation < l2.generation, "generation increases per allocation");
    uint64_t big = vm.alloc(Owner::Test, Purpose::WorkspaceActivations, 0, 1 << 20);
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
    check(vm.poll_reap([](uint64_t) { return false; }) == 1, "reap of fence-less retired lease");
    check(!vm.lease_info(a1, nullptr), "reaped lease discarded");
    check(vm.release(a2), "release a2");
    vm.poll_reap(nullptr);
    uint64_t a3 = vm.alloc(Owner::Engine, Purpose::StaticWeights, 0, 100, 256);
    Lease l3{};
    vm.lease_info(a3, &l3);
    check(l3.offset == 0 && l3.bytes == 100, "coalesced arena reuses offset 0");
    vm.release(a3);
    vm.poll_reap(nullptr);

    // --- 5. FixedSlot: alloc_slot, reuse generation bump, fence reap -------
    // Regression: a live arena lease immediately before alloc_slot must not
    // have its id reused.  alloc_in_pool() keeps next_lease_id as the last
    // allocated id (allocates next+1), while alloc_slot() used to post-increment
    // it, colliding with the live arena lease and returning its ptr/pool.
    uint64_t live_arena = vm.alloc(Owner::Engine, Purpose::StaticWeights, 0, 64, 256);
    Lease la{};
    check(live_arena && vm.lease_info(live_arena, &la), "live arena lease before slot alloc");
    uint64_t s1 = vm.alloc_slot(static_cast<uint32_t>(p_ex), Owner::ExpertCache, 11, -1);
    uint64_t s2 = vm.alloc_slot(static_cast<uint32_t>(p_ex), Owner::ExpertCache, 11, -1);
    Lease sl1{}, sl2{};
    check(s1 && s2 && vm.lease_info(s1, &sl1) && vm.lease_info(s2, &sl2), "slot lease");
    check(s1 != live_arena && s2 != live_arena && s1 != s2,
          "slot lease ids unique vs live arena lease");
    check(sl1.pool_index == static_cast<uint32_t>(p_ex) && sl1.slot_index == 0 &&
              sl1.ptr == static_cast<char *>(vm.pool_base(static_cast<uint32_t>(p_ex))) + sl1.offset,
          "slot lease_info reports FixedSlot pool/slot/ptr");
    check(sl1.slot_index == 0 && sl2.slot_index == 1, "sequential slots");
    check(sl1.bytes == 1024 && sl2.ptr == static_cast<char *>(sl1.ptr) + 1024, "slot stride");
    uint64_t s3 = vm.alloc_slot(static_cast<uint32_t>(p_kv), Owner::PageManager, 22, 5);
    Lease sl3{};
    check(s3 && vm.lease_info(s3, &sl3) && sl3.slot_index == 5, "explicit slot index");
    check(vm.alloc_slot(static_cast<uint32_t>(p_kv), Owner::PageManager, 22, 5) == 0,
          "occupied slot rejected");
    vm.release(live_arena);
    vm.poll_reap(nullptr);

    std::map<uint64_t, bool> fence_ready;
    fence_ready[42] = false;
    check(vm.release_after(s1, 42), "release_after retires with fence");
    check(!vm.lease_valid(s1), "fence-retired lease not live");
    auto ready = [&](uint64_t ev) { return fence_ready[ev]; };
    check(vm.poll_reap(ready) == 0, "fence-pending lease NOT reaped");
    check(vm.alloc_slot(static_cast<uint32_t>(p_ex), Owner::ExpertCache, 11, 0) == 0,
          "slot still occupied while retired pending fence");
    fence_ready[42] = true;
    check(vm.poll_reap(ready) == 1, "fence-ready lease reaped");
    uint64_t s4 = vm.alloc_slot(static_cast<uint32_t>(p_ex), Owner::ExpertCache, 11, 0);
    Lease sl4{};
    check(s4 && vm.lease_info(s4, &sl4), "slot 0 reusable after reap");
    check(sl4.generation > sl1.generation, "generation bumped on slot reuse");
    check(sl4.slot_index == 0 && sl4.offset == 0, "reused slot index 0");

    // --- 6. Stats ----------------------------------------------------------
    Stats st;
    vm.stats(&st);
    check(st.live_leases == 3, "stats live leases (s2,s3,s4)");
    check(st.pool_total_bytes == (256u << 10) + (128u << 10) + (64u << 10) + (64u << 10),
          "pool_total_bytes");
    check(st.used_bytes >= 2048 + 4096, "used bytes accounts slots");
    check(st.alloc_calls >= 8 && st.release_calls >= 5, "alloc/release counters");
    check(st.generation_bumps >= 2, "generation_bumps after reaps");
    bool ex_pool_ok = false;
    for (const PoolStats & ps : st.pools) {
        if (ps.name == "expert_slots") {
            ex_pool_ok = (ps.capacity_bytes == (64u << 10) && ps.live_slots == 2 &&
                          ps.kind == PoolKind::FixedSlot);
        }
    }
    check(ex_pool_ok, "expert_slots pool stats");

    // --- 7. Shutdown frees everything --------------------------------------
    vm.shutdown();
    check(!vm.initialized(), "shutdown clears initialized");
    check(backend.live_bytes == 0, "shutdown frees all physical pools");
    check(vm.alloc(Owner::Test, Purpose::TestScratch, 0, 16) == 0, "alloc after shutdown fails");

    // --- 8. StateLayout -> PoolSpec list + init_from_layout ----------------
    StateLayout layout;
    layout.model_name = "tiny-synth";
    StateLayoutEntry e1;
    e1.name = "kv";
    e1.purpose = Purpose::KVCachePages;
    e1.element_bytes = 4096;
    e1.element_count = 8;
    e1.layer = 3;
    layout.entries.push_back(e1);
    StateLayoutEntry e2;
    e2.name = "state";
    e2.purpose = Purpose::RecurrentStateSlots;
    e2.element_bytes = 2048;
    e2.element_count = 4;
    e2.slab = true;
    layout.entries.push_back(e2);
    check(layout.total_bytes() == 8 * 4096 + 4 * 2048, "StateLayout::total_bytes");
    std::vector<PoolSpec> specs = layout.to_pool_specs();
    check(specs.size() == 2 && specs[0].name == "kv.layer3" && specs[0].kind == PoolKind::FixedSlot &&
              specs[0].slot_bytes == 4096 && specs[0].bytes == 8 * 4096,
          "to_pool_specs: FixedSlot entry with layer suffix");
    check(specs[1].kind == PoolKind::Arena && specs[1].slot_bytes == 0 &&
              specs[1].bytes == 4 * 2048,
          "to_pool_specs: Arena slab entry");
    check(vm.init_from_layout(layout, 1 << 20, 1 << 16, &backend, &err), "init_from_layout");
    check(vm.find_pool("kv.layer3") == 0 && vm.find_pool("state") == 1, "layout pools registered");
    vm.shutdown();
    check(backend.live_bytes == 0, "layout shutdown frees all pools");

    if (g_failures == 0) {
        std::printf("test_vram_manager: OK (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("test_vram_manager: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}