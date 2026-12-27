// CPU-only unit test for VramManager residency / migration semantics
// (ResidencyState, begin_load/begin_spill/poll_transitions, pin, dirty,
//  speculative commit/rollback, tags, stats).  Fake platform, no GPU needed.
#include "../memory/vram_manager.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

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
struct Fake {
    size_t live = 0;
    int allocs = 0;
};
void * f_alloc(void * ctx, size_t bytes) {
    Fake * f = static_cast<Fake *>(ctx);
    ++f->allocs;
    void * p = std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
    if (p) f->live += bytes;
    return p;
}
void f_free(void * ctx, void * p, size_t bytes) {
    Fake * f = static_cast<Fake *>(ctx);
    std::free(p);
    f->live -= bytes;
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
    Fake fake;
    VramPlatform plat;
    plat.ctx = &fake;
    plat.alloc = &f_alloc;
    plat.free = &f_free;

    VramBudgetPlan plan;
    plan.usable_bytes = 1 << 20;
    plan.reserve_bytes = 1 << 16;
    plan.pools.push_back(slots("kv_pages", VramPurpose::QsaKvPages, 64 << 10, 4 << 10));     // 16 pages
    plan.pools.push_back(slots("expert_slots", VramPurpose::ExpertSlotPool, 64 << 10, 1 << 10)); // 64 slots
    plan.pools.push_back(arena("workspace", VramPurpose::WorkspaceActivations, 128 << 10));
    const int p_kv = 0, p_ex = 1;
    std::string err;
    check(vm.init(plan, plat, &err), "init");

    std::map<uint64_t, bool> events;
    auto event_ready = [&](uint64_t ev) {
        auto it = events.find(ev);
        return it != events.end() && it->second;
    };

    // --- KV page lifecycle: alloc -> tag -> load -> Ready -> Active ---
    uint64_t page = vm.alloc_slot(static_cast<uint32_t>(p_kv), VramOwner::PageManager, 5, 3);
    check(page != 0, "page lease");
    check(vm.residency(page) == ResidencyState::Ready, "fresh lease is READY");
    check(vm.set_tag(page, 7, 42, -1), "set_tag(layer=7, block=42)");
    VramLease info{};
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
    uint64_t tent = vm.alloc_slot(static_cast<uint32_t>(p_kv), VramOwner::SessionManager, 5, -1);
    check(tent != 0, "tentative page lease");
    check(vm.mark_dirty(tent), "tentative page dirty");
    VramLease before{};
    vm.lease_info(tent, &before);
    uint64_t g_commit = vm.commit_speculative(tent);
    VramLease after{};
    vm.lease_info(tent, &after);
    check(g_commit != 0 && after.generation == g_commit && g_commit > before.generation,
          "commit_speculative bumps generation");
    check(!after.dirty && vm.residency(tent) == ResidencyState::Ready,
          "commit clears dirty and keeps lease");

    uint64_t tent2 = vm.alloc_slot(static_cast<uint32_t>(p_kv), VramOwner::SessionManager, 5, -1);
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
    uint64_t slot = vm.alloc_slot(static_cast<uint32_t>(p_ex), VramOwner::ExpertCache, 0, 7);
    check(slot != 0 && vm.set_tag(slot, 2, -1, 33), "expert slot tag(expert=33)");
    VramLease e1{};
    vm.lease_info(slot, &e1);
    // drop immutable expert (no dirty writeback): release after compute fence
    events[106] = true;
    check(vm.mark_dirty(slot, false), "expert slot not dirty");
    check(vm.pin(slot) && !vm.release_after(slot, 106), "pinned expert slot cannot be evicted");
    check(vm.unpin(slot) && vm.release_after(slot, 106), "unpinned expert slot evicted after fence");
    check(vm.poll_reap(event_ready) == 1, "expert slot reaped");
    // reload same expert into (possibly different) slot: new lease, bumped generation
    uint64_t slot2 = vm.alloc_slot(static_cast<uint32_t>(p_ex), VramOwner::ExpertCache, 0, 7);
    VramLease e2{};
    check(slot2 != 0 && vm.lease_info(slot2, &e2), "expert slot reloaded");
    check(e2.generation > e1.generation && e2.slot_index == 7 && e2.offset == e1.offset,
          "reloaded expert reuses slot 7 with newer generation (stale map detectable)");
    events[107] = true;
    check(vm.begin_load(slot2, 107) && vm.poll_transitions(event_ready) == 1,
          "expert slot reload completes LOADING -> READY");

    // --- Stats: state counts + no leak on shutdown ---
    check(vm.mark_dirty(page, false) && vm.release(page), "release KV page");
    check(vm.release(slot2), "release expert slot");
    vm.poll_reap(nullptr);
    VramStats st;
    vm.stats(&st);
    check(st.live_leases == 1, "only committed tentative page remains live");
    check(st.state_counts[static_cast<uint32_t>(ResidencyState::Ready)] == 1, "state_counts READY=1");
    check(st.state_counts[static_cast<uint32_t>(ResidencyState::Evicting)] == 0, "no EVICTING left");
    check(vm.rollback_speculative(tent, 108) && vm.poll_reap(nullptr) == 1, "cleanup tentative");
    vm.shutdown();
    check(fake.live == 0, "shutdown frees all pools (no leak)");

    if (g_failures == 0) {
        std::printf("test_vram_residency: OK (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("test_vram_residency: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}