// CPU-only unit test for VramManager residency / migration semantics
// (ResidencyState, begin_load/begin_spill/poll_transitions, pin, dirty,
//  speculative commit/rollback, tags, stats).  Fake platform, no GPU needed.
#include "shallow_infra/memory/vram_manager.hpp"
#include "fake_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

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

    BudgetPlan plan;
    plan.usable_bytes = 1 << 20;
    plan.reserve_bytes = 1 << 16;
    plan.pools.push_back(slots("kv_pages", Purpose::KVCachePages, 64 << 10, 4 << 10));     // 16 pages
    plan.pools.push_back(slots("expert_slots", Purpose::ExpertSlotPool, 64 << 10, 1 << 10)); // 64 slots
    plan.pools.push_back(arena("workspace", Purpose::WorkspaceActivations, 128 << 10));
    const int p_kv = 0, p_ex = 1;
    std::string err;
    check(vm.init(plan, &backend, &err), "init");

    std::map<uint64_t, bool> events;
    auto event_ready = [&](uint64_t ev) {
        auto it = events.find(ev);
        return it != events.end() && it->second;
    };

    // --- KV page lifecycle: alloc -> tag -> load -> Ready -> Active ---
    uint64_t page = vm.alloc_slot(static_cast<uint32_t>(p_kv), Owner::PageManager, 5, 3);
    check(page != 0, "page lease");
    check(vm.residency(page) == ResidencyState::Ready, "fresh lease is READY");
    check(vm.set_tag(page, 7, 42, -1), "set_tag(layer=7, block=42)");
    Lease info{};
    vm.lease_info(page, &info);
    check(info.layer == 7 && info.block_id == 42 && info.expert_id == -1 && info.session_id == 5,
          "lease carries tag + session");
    check(vm.mark_dirty(page) && vm.is_dirty(page), "mark_dirty KV page");
    check(vm.begin_load(page, 101), "begin_load starts");
    check(vm.residency(page) == ResidencyState::Loading, "LOADING while event pending");
    check(vm.poll_transitions(event_ready) == 0, "poll while DMA pending -> 0");
    events[101] = true;
    check(vm.poll_transitions(event_ready) == 1, "poll after DMA ready -> 1");
    check(vm.residency(page) == ResidencyState::Ready, "LOADING -> READY");
    check(vm.activate(page) && vm.residency(page) == ResidencyState::Active, "READY -> ACTIVE");
    check(!vm.begin_spill(page, 102), "ACTIVE cannot spill/evict");
    check(!vm.release(page), "ACTIVE cannot release");
    check(vm.deactivate(page) && vm.residency(page) == ResidencyState::Ready, "ACTIVE -> READY");

    // --- Spill (D2H writeback) clears dirty on completion ---
    events[102] = false;
    check(vm.begin_spill(page, 102), "READY -> SPILLING");
    check(vm.residency(page) == ResidencyState::Spilling, "SPILLING while pending");
    check(vm.is_dirty(page), "still dirty while writeback in flight");
    check(vm.poll_transitions(event_ready) == 0, "spill pending -> not complete");
    events[102] = true;
    check(vm.poll_transitions(event_ready) == 1, "spill complete");
    check(vm.residency(page) == ResidencyState::Ready, "SPILLING -> READY");
    check(!vm.is_dirty(page), "dirty cleared after spill");
    // Re-load the page again (page replacement round trip).
    events[103] = true;
    check(vm.begin_load(page, 103) && vm.poll_transitions(event_ready) == 1 &&
              vm.residency(page) == ResidencyState::Ready,
          "reload after spill");

    // --- Pinned: blocks spill and release; unpin restores READY ---
    check(vm.pin(page) && vm.residency(page) == ResidencyState::Pinned, "READY -> PINNED");
    check(!vm.begin_spill(page, 104), "PINNED cannot spill");
    check(!vm.release(page), "PINNED cannot release");
    check(vm.unpin(page) && vm.residency(page) == ResidencyState::Ready, "PINNED -> READY");
    check(vm.pin(page) && vm.unpin(page), "pin again then unpin");

    // --- Speculative (MTP tentative / COW) commit & rollback ---
    uint64_t tent = vm.alloc_slot(static_cast<uint32_t>(p_kv), Owner::SessionManager, 5, -1);
    check(tent != 0, "tentative page lease");
    check(vm.mark_dirty(tent), "tentative page dirty");
    Lease before{};
    vm.lease_info(tent, &before);
    uint64_t g_commit = vm.commit_speculative(tent);
    Lease after{};
    vm.lease_info(tent, &after);
    check(g_commit != 0 && after.generation == g_commit && g_commit > before.generation,
          "commit_speculative bumps generation");
    check(!after.dirty && vm.residency(tent) == ResidencyState::Ready,
          "commit clears dirty and keeps lease");

    uint64_t tent2 = vm.alloc_slot(static_cast<uint32_t>(p_kv), Owner::SessionManager, 5, -1);
    check(tent2 != 0, "second tentative page");
    check(vm.mark_dirty(tent2), "tentative2 dirty");
    events[105] = false;
    check(vm.rollback_speculative(tent2, 105), "rollback retires tentative page after fence");
    check(!vm.lease_valid(tent2), "rolled-back page not live");
    check(vm.residency(tent2) == ResidencyState::Evicting, "EVICTING until fence ready");
    check(!vm.is_dirty(tent2), "rollback drops dirty flag (no writeback)");
    check(vm.poll_reap(event_ready) == 0, "rollback slot not reaped before fence");
    events[105] = true;
    check(vm.poll_reap(event_ready) == 1, "rollback slot reaped after fence");

    // --- Expert slot eviction + reload consistency ---
    uint64_t slot = vm.alloc_slot(static_cast<uint32_t>(p_ex), Owner::ExpertCache, 0, 7);
    check(slot != 0 && vm.set_tag(slot, 2, -1, 33), "expert slot tag(expert=33)");
    Lease e1{};
    vm.lease_info(slot, &e1);
    // drop immutable expert (no dirty writeback): release after compute fence
    events[106] = true;
    check(vm.mark_dirty(slot, false), "expert slot not dirty");
    check(vm.pin(slot) && !vm.release_after(slot, 106), "pinned expert slot cannot be evicted");
    check(vm.unpin(slot) && vm.release_after(slot, 106), "unpinned expert slot evicted after fence");
    check(vm.poll_reap(event_ready) == 1, "expert slot reaped");
    // reload same expert into (possibly different) slot: new lease, bumped generation
    uint64_t slot2 = vm.alloc_slot(static_cast<uint32_t>(p_ex), Owner::ExpertCache, 0, 7);
    Lease e2{};
    check(slot2 != 0 && vm.lease_info(slot2, &e2), "expert slot reloaded");
    check(e2.generation > e1.generation && e2.slot_index == 7 && e2.offset == e1.offset,
          "reloaded expert reuses slot 7 with newer generation (stale map detectable)");
    events[107] = false;
    check(vm.begin_load(slot2, 107), "expert slot reload LOADING");
    check(!vm.poll_transition(slot2, event_ready), "targeted poll pending -> false");
    events[107] = true;
    check(vm.poll_transition(slot2, event_ready) &&
              vm.residency(slot2) == ResidencyState::Ready,
          "targeted poll completes LOADING -> READY");
    check(!vm.poll_transition(slot2, event_ready),
          "targeted poll on non-pending lease -> false");
    check(!vm.poll_transition(0, event_ready) && !vm.poll_transition(999999, event_ready),
          "targeted poll invalid lease -> false");
    // Full sweep still works alongside the targeted path.
    events[109] = true;
    check(vm.begin_load(slot2, 109) && vm.poll_transitions(event_ready) == 1 &&
              vm.residency(slot2) == ResidencyState::Ready,
          "full poll_transitions path unchanged");

    // --- Stats: state counts + no leak on shutdown ---
    check(vm.mark_dirty(page, false) && vm.release(page), "release KV page");
    check(vm.release(slot2), "release expert slot");
    vm.poll_reap(nullptr);
    Stats st;
    vm.stats(&st);
    check(st.live_leases == 1, "only committed tentative page remains live");
    check(st.state_counts[static_cast<uint32_t>(ResidencyState::Ready)] == 1, "state_counts READY=1");
    check(st.state_counts[static_cast<uint32_t>(ResidencyState::Evicting)] == 0, "no EVICTING left");
    check(vm.rollback_speculative(tent, 108) && vm.poll_reap(nullptr) == 1, "cleanup tentative");
    vm.shutdown();
    check(backend.live_bytes == 0, "shutdown frees all pools (no leak)");

    if (g_failures == 0) {
        std::printf("test_vram_residency: OK (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("test_vram_residency: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}