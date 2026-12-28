// SegmentSlotPool + SegmentTable unit tests: physical expert segment slots
// carved from the single VramManager lease, generation H2D, NO autonomous
// eviction (alloc BUSY when full; authority retires explicitly with
// generation+fence), async load + event failure paths, fence retirement, poll
// event_query()<0, guarded device memory, double-buffered per-layer segment
// table publish/commit/fence + deviceSegmentLookup fail-closed branches.
#include "shallow_infra/memory/segment_table.hpp"
#include "test_util.hpp"

using namespace si::memory;
using namespace si::memory::test;

static SegmentPoolConfig scfg(uint32_t n, size_t bytes) {
    SegmentPoolConfig c;
    c.num_slots = n;
    c.slot_bytes = bytes;
    c.alignment = 256;
    return c;
}

static SegmentTableConfig tcfg(uint32_t layer, uint32_t experts) {
    SegmentTableConfig c;
    c.layer = layer;
    c.num_experts = experts;
    return c;
}

static SegmentEntry ent(uint32_t slot, uint32_t gen, uint32_t expert, uint32_t flags) {
    return makeSegmentEntry(slot, gen, expert, flags);
}

static void testSegmentPoolLifecycle() {
    ManagerFixture f;
    CHECK(f.init());
    SegmentSlotPool p;
    std::string err;
    // validation failures
    CHECK(p.init(scfg(0, 1024), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::InvalidArgument);
    CHECK(p.init(scfg(4, 0), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::InvalidArgument);
    CHECK(p.init(scfg(4, 100), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::InvalidArgument);
    CHECK(p.init(scfg(4, 1024), nullptr, &f.backend, f.stream, &err) == MemoryStatus::InvalidArgument);
    // memset failure rolls back lease
    f.backend.fail_memset_times = 1;
    const uint32_t leases = f.mgr.live_leases();
    CHECK(p.init(scfg(4, 1024), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::AllocFailed);
    CHECK(f.mgr.live_leases() == leases);
    // success
    f.backend.fail_memset_times = 0;
    CHECK(p.init(scfg(3, 1024), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    CHECK(p.initialized());
    CHECK(p.numSlots() == 3);
    CHECK(p.slotBytes() == 1024);
    CHECK(f.mgr.live_leases() == leases + 1);
    CHECK(!p.busy());
    CHECK(p.stats().free_slots == 3);
    // generation array zeroed via memset_device
    f.backend.delay_events = false;
    uint32_t gens[3] = {9, 9, 9};
    CHECK(f.backend.readDev(p.deviceGenerationTable(), gens, sizeof(gens)));
    for (int i = 0; i < 3; ++i) CHECK(gens[i] == 0);

    // alloc a FREE slot -> Reserved, generation 1 published via H2D
    uint32_t s0 = p.allocSlot();
    CHECK(s0 == 0);
    SegmentSlotInfo info;
    CHECK(p.slotInfo(s0, &info));
    CHECK(info.state == SegmentSlotState::Reserved && info.generation == 1);
    CHECK(f.backend.readDev(p.deviceGenerationTable(), gens, sizeof(gens)));
    CHECK(gens[0] == 1);
    CHECK(f.backend.memset_calls == 1);  // only init memset; alloc uses H2D

    // beginLoad -> Loading -> poll -> Ready; payload lands in guarded memory
    uint8_t src[1024];
    for (int i = 0; i < 1024; ++i) src[i] = static_cast<uint8_t>(i * 3 + 5);
    CHECK(p.beginLoad(s0, src, sizeof(src)));
    CHECK(p.slotState(s0) == SegmentSlotState::Loading);
    CHECK(p.inFlightCopies() == 1);
    CHECK(p.stats().owned_events == 1);
    CHECK(p.poll() == 1);
    CHECK(p.slotState(s0) == SegmentSlotState::Ready);
    CHECK(p.stats().owned_events == 0);
    uint8_t got[1024];
    CHECK(f.backend.readDev(p.slotPtr(s0), got, sizeof(got)));
    for (int i = 0; i < 1024; ++i) CHECK(got[i] == src[i]);

    // acquire -> InUse; release -> Ready; no LRU clock
    CHECK(p.acquire(s0));
    CHECK(p.slotState(s0) == SegmentSlotState::InUse);
    CHECK(p.release(s0));
    CHECK(p.slotState(s0) == SegmentSlotState::Ready);

    // fill remaining slots (s1, s2) to Ready
    uint32_t s1 = p.allocSlot();
    uint32_t s2 = p.allocSlot();
    CHECK(s1 == 1 && s2 == 2);
    CHECK(p.beginLoad(s1, src, sizeof(src)));
    CHECK(p.poll() == 1);
    CHECK(p.beginLoad(s2, src, sizeof(src)));
    CHECK(p.poll() == 1);
    // protect s2 (pin), hold s1 (InUse), s0 Ready: pool must NOT evict on its
    // own; alloc returns kInvalidSlot and increments alloc_full_rejected.
    CHECK(p.pin(s2));
    CHECK(p.acquire(s1));
    const uint64_t rejected0 = p.stats().alloc_full_rejected;
    CHECK(p.allocSlot() == kInvalidSlot);
    CHECK(p.stats().alloc_full_rejected == rejected0 + 1);
    CHECK(p.slotState(s0) == SegmentSlotState::Ready);   // untouched
    CHECK(p.slotState(s1) == SegmentSlotState::InUse);   // untouched
    CHECK(p.slotState(s2) == SegmentSlotState::Pinned);  // untouched
    // authority explicitly retires victim s0 with expected generation + fence
    CHECK(p.slotInfo(s0, &info) && info.generation == 1);
    CHECK(!p.retire(s0, info.generation + 7, nullptr));  // stale gen rejected
    CHECK(p.slotState(s0) == SegmentSlotState::Ready);
    CHECK(p.retire(s0, info.generation, nullptr));
    CHECK(p.slotState(s0) == SegmentSlotState::Evicting);
    CHECK(p.poll() == 1);
    CHECK(p.slotState(s0) == SegmentSlotState::Free);
    uint32_t s3 = p.allocSlot();
    CHECK(s3 == s0);
    CHECK(p.slotInfo(s0, &info) && info.generation == 2);
    CHECK(p.slotState(s0) == SegmentSlotState::Reserved);
    CHECK(f.backend.readDev(p.deviceGenerationTable(), gens, sizeof(gens)));
    CHECK(gens[s0] == 2);

    // full again: s0 Reserved, s1 InUse, s2 Pinned -> alloc fails
    CHECK(p.allocSlot() == kInvalidSlot);
    // release s1, unpin s2 -> s1/s2 Ready, but alloc still fails until the
    // authority explicitly retires a victim.
    CHECK(p.release(s1));
    CHECK(p.unpin(s2));
    CHECK(p.allocSlot() == kInvalidSlot);
    CHECK(p.retire(s1, 1, nullptr));  // explicit victim with generation guard
    CHECK(p.poll() == 1);
    uint32_t s4 = p.allocSlot();
    CHECK(s4 == s1);
    const uint32_t other = (s4 == s1) ? s2 : s1;
    // releases/fences: pin + releaseAfter keeps Pinned
    CHECK(p.acquire(other));
    CHECK(p.pin(other));
    CHECK(p.releaseAfter(other, nullptr));
    CHECK(p.slotState(other) == SegmentSlotState::Pinned);
    CHECK(p.unpin(other));
    CHECK(p.slotState(other) == SegmentSlotState::Ready);
    // releaseAfter with caller fence -> Evicting -> poll -> Free
    f.backend.delay_events = true;
    void * fence = f.backend.event_create(false);
    CHECK(p.acquire(other));
    CHECK(p.releaseAfter(other, fence));
    CHECK(p.slotState(other) == SegmentSlotState::Evicting);
    CHECK(p.busy());
    CHECK(p.poll() == 0);
    f.backend.completeAll();
    CHECK(p.poll() == 1);
    CHECK(p.slotState(other) == SegmentSlotState::Free);
    CHECK(f.backend.event_destroy(fence));
    // retire with nullptr fence reaps on next poll (slot must first be Ready)
    f.backend.delay_events = false;
    CHECK(p.beginLoad(s4, src, sizeof(src)));
    CHECK(p.poll() == 1);
    CHECK(p.slotInfo(s4, &info));
    CHECK(p.retire(s4, info.generation, nullptr));
    CHECK(p.slotState(s4) == SegmentSlotState::Evicting);
    CHECK(p.poll() == 1);
    CHECK(p.slotState(s4) == SegmentSlotState::Free);
    // shutdown while some slots busy still releases lease + owned events
    p.shutdown();
    CHECK(f.mgr.live_leases() == leases);
    CHECK(!p.busy());
}

static void testSegmentPoolFailuresAndGuarded() {
    ManagerFixture f;
    CHECK(f.init(1u << 20, /*guard=*/true));  // device memory PROT_NONE
    SegmentSlotPool p;
    std::string err;
    CHECK(p.init(scfg(2, 512), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    // generation H2D failure: alloc returns no slot, stays FREE
    f.backend.fail_h2d_times = 1;
    CHECK(p.allocSlot() == kInvalidSlot);
    CHECK(p.stats().copy_failures == 1);
    CHECK(p.stats().free_slots == 2);
    uint32_t s = p.allocSlot();
    CHECK(s == 0);
    // event_create failure on beginLoad: no copy, state stays Reserved
    uint8_t src[512] = {0x42};
    f.backend.fail_event_create_times = 1;
    const uint64_t h2d_before = f.backend.h2d_bytes;
    CHECK(!p.beginLoad(s, src, sizeof(src)));
    CHECK(f.backend.h2d_bytes == h2d_before);
    CHECK(p.slotState(s) == SegmentSlotState::Reserved);
    CHECK(p.stats().event_errors == 1);
    // event_record failure: destroy event, stream_sync, no owned event leak
    f.backend.fail_event_record_times = 1;
    const int live_ev = f.backend.events_live;
    const int sync_before = f.backend.stream_sync_calls;
    CHECK(!p.beginLoad(s, src, sizeof(src)));
    CHECK(f.backend.events_live == live_ev);
    CHECK(f.backend.stream_sync_calls > sync_before);
    CHECK(p.slotState(s) == SegmentSlotState::Reserved);
    CHECK(p.stats().event_errors == 2);
    CHECK(p.stats().owned_events == 0);
    // delay -> Loading -> event_query<0 -> fail closed back to Reserved
    f.backend.delay_events = true;
    CHECK(p.beginLoad(s, src, sizeof(src)));
    CHECK(p.slotState(s) == SegmentSlotState::Loading);
    f.backend.fail_event_query_negative_times = 1;
    uint32_t errors = 0;
    CHECK(p.poll(&errors) == 0 && errors == 1);
    CHECK(p.slotState(s) == SegmentSlotState::Reserved);
    CHECK(p.stats().event_errors == 3);
    CHECK(f.backend.events_live == live_ev);
    // h2d failure on beginLoad with delay off
    f.backend.delay_events = false;
    f.backend.fail_h2d_times = 1;
    CHECK(!p.beginLoad(s, src, sizeof(src)));
    CHECK(p.slotState(s) == SegmentSlotState::Reserved);
    CHECK(p.stats().copy_failures == 2);
    // healthy load + guarded readback of payload
    CHECK(p.beginLoad(s, src, sizeof(src)));
    CHECK(p.poll() == 1);
    uint8_t got[512];
    CHECK(f.backend.readDev(p.slotPtr(s), got, sizeof(got)));
    CHECK(got[0] == 0x42 && got[511] == 0);
    uint32_t gen = 0;
    CHECK(f.backend.readDev(p.deviceGenerationTable(), &gen, sizeof(gen)));
    CHECK(gen == 1);
    // Evicting fence with event_query<0 stays Evicting until resolved
    f.backend.delay_events = true;
    void * fence = f.backend.event_create(false);
    SegmentSlotInfo sinfo;
    CHECK(p.slotInfo(s, &sinfo));
    CHECK(p.retire(s, sinfo.generation, fence));
    f.backend.fail_event_query_negative_times = 1;
    CHECK(p.poll(&errors) == 0 && errors == 1);
    CHECK(p.slotState(s) == SegmentSlotState::Evicting);
    f.backend.completeAll();
    CHECK(p.poll() == 1);
    CHECK(p.slotState(s) == SegmentSlotState::Free);
    CHECK(f.backend.event_destroy(fence));
    // shutdown with in-flight owned event drains/destroys it (no event leak)
    f.backend.delay_events = true;
    uint32_t s2 = p.allocSlot();
    CHECK(p.beginLoad(s2, src, sizeof(src)));
    CHECK(p.stats().owned_events == 1);
    p.shutdown();
    CHECK(f.backend.events_live == live_ev);
    CHECK(!p.busy());
}

static void testSegmentTable() {
    ManagerFixture f;
    CHECK(f.init(1u << 20, /*guard=*/true));
    SegmentTable t;
    std::string err;
    CHECK(t.init(tcfg(0, 0), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::InvalidArgument);
    f.backend.fail_memset_times = 1;
    const uint32_t leases = f.mgr.live_leases();
    CHECK(t.init(tcfg(4, 8), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::AllocFailed);
    CHECK(f.mgr.live_leases() == leases);
    f.backend.fail_memset_times = 0;
    CHECK(t.init(tcfg(4, 8), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    CHECK(t.layer() == 4 && t.numExperts() == 8);
    CHECK(f.mgr.live_leases() == leases + 1);
    CHECK(t.activeGeneration() == 0);
    // device buffers zeroed via memset_device (guarded: CPU store would fault)
    SegmentEntry dev[8];
    CHECK(f.backend.readDev(t.activeTable(), dev, sizeof(dev)));
    for (int i = 0; i < 8; ++i) CHECK(dev[i].slot == 0 && dev[i].flags == 0);

    // publish entry for expert 2 -> slot 0 gen 1 valid
    CHECK(!t.setEntry(0, ent(0, 1, 0, kSegValid)));
    CHECK(t.beginUpdate(&err));
    CHECK(!t.setEntry(8, ent(0, 1, 8, kSegValid)));  // out of range
    CHECK(t.setEntry(2, ent(0, 1, 2, kSegValid)));
    f.backend.delay_events = true;
    void * ev = nullptr;
    CHECK(t.publishAsync(&ev, &err));
    CHECK(ev != nullptr && t.uploadInFlight() && t.pendingCommit() && t.busy());
    // uncommitted publish: old active gen still visible
    CHECK(t.activeGeneration() == 0);
    CHECK(f.backend.readDev(t.activeTable(), dev, sizeof(dev)));
    CHECK(dev[2].slot == 0 && dev[2].flags == 0);
    // second beginUpdate rejected; commit refused while upload pending
    CHECK(!t.beginUpdate(&err));
    CHECK(t.stats().rejected_update_pending_commit == 1);
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(t.stats().rejected_commit_not_ready >= 1);
    // complete upload; compute fence pending => reject fail-closed
    f.backend.completeAll();
    void * fev = f.backend.event_create(false);
    f.backend.event_record(fev, f.stream);
    // reset delay? delay_events true means fev recorded pending
    CHECK(!t.commitGeneration(fev, &err));
    CHECK(t.stats().rejected_commit_fence_pending == 1);
    CHECK(t.activeGeneration() == 0);
    f.backend.completeAll();
    CHECK(t.commitGeneration(fev, &err));
    CHECK(t.activeGeneration() == 1);
    CHECK(t.activeBufferIndex() == 1);
    CHECK(!t.busy());
    CHECK(t.committedPublishCount() == 1);
    CHECK(f.backend.readDev(t.activeTable(), dev, sizeof(dev)));
    CHECK(dev[2].slot == 0 && dev[2].generation == 1 && dev[2].expert_id == 2 &&
          dev[2].flags == kSegValid);
    CHECK(dev[0].flags == 0);
    CHECK(f.backend.event_destroy(fev));

    // deviceSegmentLookup: valid, loading, hole, expert mismatch, out of range,
    // stale slot generation, null table
    // deviceSegmentLookup is a device-side helper: use the host readback copy
    // of the published device table (guarded device memory is PROT_NONE on CPU).
    uint32_t slot_gen[4] = {1, 0, 0, 0};
    CHECK(deviceSegmentLookup(dev, 8, 2, slot_gen, 4) == 0);
    CHECK(deviceSegmentLookup(dev, 8, 0, slot_gen, 4) == kInvalidSlot);
    CHECK(deviceSegmentLookup(dev, 8, 8, slot_gen, 4) == kInvalidSlot);
    CHECK(deviceSegmentLookup(nullptr, 8, 2, slot_gen, 4) == kInvalidSlot);
    CHECK(deviceSegmentLookup(dev, 8, 2, nullptr, 4) == 0);  // gen table optional
    slot_gen[0] = 2;  // stale generation (slot reused)
    CHECK(deviceSegmentLookup(dev, 8, 2, slot_gen, 4) == kInvalidSlot);
    slot_gen[0] = 1;
    CHECK(deviceSegmentLookup(dev, 8, 2, slot_gen, 1) == 0);
    // entry pointing at out-of-range slot / wrong expert_id / Loading flag
    SegmentEntry tab[3];
    tab[0] = ent(9, 1, 0, kSegValid);   // slot out of range
    tab[1] = ent(0, 1, 5, kSegValid);   // expert_id mismatch (corruption)
    tab[2] = ent(0, 1, 2, kSegValid | kSegLoading);
    uint32_t og[4] = {1, 0, 0, 0};
    CHECK(deviceSegmentLookup(tab, 3, 0, og, 4) == kInvalidSlot);
    CHECK(deviceSegmentLookup(tab, 3, 1, og, 4) == kInvalidSlot);
    CHECK(deviceSegmentLookup(tab, 3, 2, og, 4) == kInvalidSlot);
    tab[2].flags = kSegValid | kSegInUse | kSegProtected;
    CHECK(deviceSegmentLookup(tab, 3, 2, og, 4) == 0);  // advisory bits don't block

    // failure injection on publish: event_create / h2d / event_record
    f.backend.delay_events = false;
    CHECK(t.beginUpdate(&err));
    CHECK(t.setEntry(1, ent(1, 4, 1, kSegValid)));
    f.backend.fail_event_create_times = 1;
    void * ev2 = nullptr;
    CHECK(!t.publishAsync(&ev2, &err));
    CHECK(t.stats().event_errors == 1);
    f.backend.fail_h2d_times = 1;
    const int live_ev = f.backend.events_live;
    CHECK(!t.publishAsync(&ev2, &err));
    CHECK(f.backend.events_live == live_ev);
    CHECK(t.stats().copy_failures == 1);
    f.backend.fail_event_record_times = 1;
    const int sync_before = f.backend.stream_sync_calls;
    CHECK(!t.publishAsync(&ev2, &err));
    CHECK(f.backend.events_live == live_ev);
    CHECK(f.backend.stream_sync_calls > sync_before);
    CHECK(t.stats().event_errors == 2);
    // retry succeeds; event_query<0 at commit aborts publish, old active stays
    CHECK(t.publishAsync(&ev2, &err));
    f.backend.fail_event_query_negative_times = 1;
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(t.activeGeneration() == 1);
    CHECK(!t.busy());
    CHECK(t.stats().event_errors == 3);
    CHECK(f.backend.events_live == live_ev);
    // poll() observing event_query<0 aborts and reports errors
    CHECK(t.beginUpdate(&err));
    CHECK(t.setEntry(1, ent(1, 4, 1, kSegValid)));
    CHECK(t.publishAsync(&ev2, &err));
    f.backend.fail_event_query_negative_times = 1;
    uint32_t errors = 0;
    CHECK(t.poll(&errors) && errors == 1);
    CHECK(!t.pendingCommit() && !t.busy());
    CHECK(t.stats().event_errors == 4);
    // commit with no pending publish rejected
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(t.stats().rejected_commit_no_pending == 1);
    // clean publish -> commit rotates active buffer back to 0, clears entry
    CHECK(t.beginUpdate(&err));
    CHECK(t.setEntry(1, ent(2, 7, 1, kSegValid)));
    CHECK(t.clearEntry(2));
    CHECK(t.publishAsync(&ev2, &err));
    CHECK(t.commitGeneration(nullptr, &err));
    CHECK(t.activeGeneration() == 4);  // 3 aborted publishes + the committed one
    CHECK(t.activeBufferIndex() == 0);
    CHECK(f.backend.readDev(t.activeTable(), dev, sizeof(dev)));
    CHECK(dev[1].slot == 2 && dev[1].generation == 7 && dev[1].expert_id == 1);
    CHECK(dev[2].flags == 0);  // cleared hole
    t.shutdown();
    CHECK(f.mgr.live_leases() == leases);
}

int main() {
    testSegmentPoolLifecycle();
    testSegmentPoolFailuresAndGuarded();
    testSegmentTable();
    return finishTest("test_segment_table");
}
