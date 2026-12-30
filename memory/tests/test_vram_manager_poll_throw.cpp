// OOM (std::bad_alloc) fault-injection regression tests for VramManager's
// incremental poll indexes (pending_ids / dead_ids).  Verifies the same P0-2
// strong exception safety standard as test_vram_adapter_throw.cpp:
//   - begin_load / begin_spill / release / release_after / rollback_speculative
//     and poll_transitions never let std::bad_alloc escape;
//   - a failed operation leaves all lease fields, pending_event, refcount and
//     pool accounting untouched and remains fully retryable;
//   - subsequent polls never mark an unconfirmed DMA lease Ready prematurely.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
#include "shallow_infra/memory/vram_manager.hpp"
#include "fake_backend.hpp"
#include "test_util.hpp"

#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

namespace {
int g_throw_countdown = -1;   // -1 disarmed; 0 throws next new (one-shot)
int g_threw = 0;

void * raw_alloc(size_t n) {
    void * p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void * raw_alloc_aligned(size_t n, std::align_val_t a) {
    const size_t align = static_cast<size_t>(a);
    const size_t sz = ((n ? n : 1) + align - 1) / align * align;
    void * p = std::aligned_alloc(align, sz ? sz : align);
    if (!p) throw std::bad_alloc();
    return p;
}
bool should_throw() {
    if (g_throw_countdown == 0) {
        g_throw_countdown = -1;
        g_threw = 1;
        return true;
    }
    if (g_throw_countdown > 0) --g_throw_countdown;
    return false;
}
} // namespace

void * operator new(std::size_t n) { if (should_throw()) throw std::bad_alloc(); return raw_alloc(n); }
void * operator new[](std::size_t n) { if (should_throw()) throw std::bad_alloc(); return raw_alloc(n); }
void * operator new(std::size_t n, std::align_val_t a) { if (should_throw()) throw std::bad_alloc(); return raw_alloc_aligned(n, a); }
void * operator new[](std::size_t n, std::align_val_t a) { if (should_throw()) throw std::bad_alloc(); return raw_alloc_aligned(n, a); }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }
void operator delete(void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void * p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {
using namespace si::memory;

BudgetPlan makePlan() {
    BudgetPlan plan;
    plan.usable_bytes = 256ull * 1024 * 1024;
    plan.reserve_bytes = 16ull * 1024 * 1024;
    PoolSpec ps;
    ps.name = "slots";
    ps.kind = PoolKind::FixedSlot;
    ps.slot_bytes = 65536;
    ps.bytes = 65536ull * 128;
    ps.alignment = 256;
    ps.purpose = Purpose::ExpertSlotPool;
    plan.pools.push_back(ps);
    return plan;
}

bool sameLease(const Lease & a, const Lease & b) {
    return a.id == b.id && a.pool_index == b.pool_index && a.slot_index == b.slot_index &&
           a.offset == b.offset && a.bytes == b.bytes && a.state == b.state &&
           a.generation == b.generation && a.dirty == b.dirty && a.ptr == b.ptr;
}

bool allReadyTrue(uint64_t) { return true; }

void testBeginTransitionFaults() {
    for (int op = 0; op < 2; ++op) { // 0=begin_load, 1=begin_spill
        int failures_seen = 0;
        for (int k = 0; k < 32; ++k) {
            si::memory::test::FakeBackend fake;
            VramManager vm;
            std::string err;
            CHECK(vm.init(makePlan(), &fake, &err));
            uint64_t id = vm.alloc_in_pool(0, Owner::ExpertCache, Purpose::ExpertSlotPool, 0, 65536, 256);
            CHECK(id != 0);
            (void)op; // newly allocated lease starts in Reserved/Ready, both accepted by begin_load
            Lease before{};
            CHECK(vm.lease_info(id, &before));

            g_threw = 0;
            g_throw_countdown = k;
            bool ok = (op == 0) ? vm.begin_load(id, 777) : vm.begin_spill(id, 778);
            g_throw_countdown = -1;

            if (g_threw) {
                ++failures_seen;
                CHECK(!ok); // must report false, never throw
                Lease after{};
                CHECK(vm.lease_info(id, &after));
                CHECK(sameLease(before, after)); // state & pending untouched

                // Must NOT prematurely transition via poll_transition when event_ready is false
                CHECK(!vm.poll_transition(id, [](uint64_t) { return false; }));
                CHECK(vm.poll_transitions([](uint64_t) { return false; }) == 0);

                // Retry without OOM must succeed and complete normally
                bool retry = (op == 0) ? vm.begin_load(id, 999) : vm.begin_spill(id, 1000);
                CHECK(retry);
                CHECK(vm.poll_transitions(allReadyTrue) == 1);
                Lease done{};
                CHECK(vm.lease_info(id, &done));
                CHECK(done.state == ResidencyState::Ready);
            } else {
                CHECK(ok); // allocation succeeded -> operation succeeded
                break;
            }
            vm.shutdown();
        }
        CHECK(failures_seen >= 1);
    }
}

void testRetireFaults() {
    // op: 0=release, 1=release_after, 2=rollback_speculative (with dirty=true)
    for (int op = 0; op < 3; ++op) {
        int failures_seen = 0;
        for (int k = 0; k < 32; ++k) {
            si::memory::test::FakeBackend fake;
            VramManager vm;
            std::string err;
            CHECK(vm.init(makePlan(), &fake, &err));
            uint64_t id = vm.alloc_in_pool(0, Owner::ExpertCache, Purpose::ExpertSlotPool, 0, 65536, 256);
            CHECK(id != 0);
            if (op == 2) { CHECK(vm.mark_dirty(id, true)); }
            const size_t bytes_before = vm.pool_bytes(0);
            Lease before{};
            CHECK(vm.lease_info(id, &before));

            g_threw = 0;
            g_throw_countdown = k;
            bool ok = false;
            if (op == 0) ok = vm.release(id);
            else if (op == 1) ok = vm.release_after(id, 555);
            else ok = vm.rollback_speculative(id, 0);
            g_throw_countdown = -1;

            if (g_threw) {
                ++failures_seen;
                CHECK(!ok);
                CHECK(vm.lease_valid(id));
                Lease after{};
                CHECK(vm.lease_info(id, &after));
                CHECK(sameLease(before, after)); // live/dirty/state unchanged
                CHECK_EQ(vm.pool_bytes(0), bytes_before); // no double-count / leak

                // Clean retry must retire and reap exactly once
                bool retry = (op == 0) ? vm.release(id) : (op == 1 ? vm.release_after(id, 556) : vm.rollback_speculative(id, 0));
                CHECK(retry);
                CHECK(vm.poll_reap(allReadyTrue) == 1);
                CHECK(!vm.lease_valid(id));
                CHECK_EQ(vm.poll_reap(allReadyTrue), size_t(0));
            } else {
                CHECK(ok);
                break;
            }
            vm.shutdown();
        }
        CHECK(failures_seen >= 1);
    }
}

void testPollTransitionsFault() {
    int failures_seen = 0;
    for (int k = 0; k < 64; ++k) {
        si::memory::test::FakeBackend fake;
        VramManager vm;
        std::string err;
        CHECK(vm.init(makePlan(), &fake, &err));
        std::vector<uint64_t> ids;
        for (int i = 0; i < 8; ++i) {
            uint64_t id = vm.alloc_in_pool(0, Owner::ExpertCache, Purpose::ExpertSlotPool, 0, 65536, 256);
            CHECK(id != 0 && vm.begin_load(id, 1000 + i));
            ids.push_back(id);
        }
        g_threw = 0;
        g_throw_countdown = k;
        size_t n = 0;
        bool escaped = false;
        try { n = vm.poll_transitions(allReadyTrue); } catch (...) { escaped = true; }
        g_throw_countdown = -1;

        if (escaped) { CHECK(false && "bad_alloc escaped poll_transitions"); break; }
        if (g_threw) {
            ++failures_seen;
            CHECK_EQ(n, size_t(0));
            for (uint64_t id : ids) {
                Lease li{};
                CHECK(vm.lease_info(id, &li));
                CHECK(li.state == ResidencyState::Loading);
            }
            // Retry without OOM completes all 8
            CHECK_EQ(vm.poll_transitions(allReadyTrue), size_t(8));
        } else {
            CHECK_EQ(n, size_t(8));
            break;
        }
        vm.shutdown();
    }
    CHECK(failures_seen >= 1);
}

} // namespace

int main() {
    testBeginTransitionFaults();
    testRetireFaults();
    testPollTransitionsFault();
    return si::memory::test::finishTest("test_vram_manager_poll_throw");
}
