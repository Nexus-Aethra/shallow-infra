// CPU-only unit test for the generic expert segment abstraction:
//   * deviceSegmentLookup() fail-closed pure function;
//   * SegmentSlotPool allocation / generation / LRU eviction / protection /
//     async load / fence retirement / shutdown accounting;
//   * SegmentTable double-buffered publish/commit state machine, rejection
//     counters, hole semantics, stale-generation guard and layer isolation.
//
// Uses the in-memory MockBackend (no GPU, no HIP headers).
#include "shallow_infra/memory/segment_table.hpp"
#include "mock_backend.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using si::memory::EvictedSlot;
using si::memory::kInvalidSlot;
using si::memory::kSegLoading;
using si::memory::kSegValid;
using si::memory::makeSegmentEntry;
using si::memory::SegmentEntry;
using si::memory::SegmentPoolConfig;
using si::memory::SegmentPoolStats;
using si::memory::SegmentSlotInfo;
using si::memory::SegmentSlotPool;
using si::memory::SegmentSlotState;
using si::memory::SegmentTable;
using si::memory::SegmentTableConfig;
using si::memory::deviceSegmentLookup;
using si::memory::segmentSlotStateName;
using si::memory::test::MockBackend;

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

void checkPrefix(const std::string & err, const char * prefix, const char * what) {
    check(err.rfind(prefix, 0) == 0, what);
}

// Lookup against a table with a generous slot universe; the generation array
// is optional per call.
uint32_t lookup(const SegmentTable & t, uint32_t expert,
                const uint32_t * gens = nullptr, uint32_t num_slots = 8) {
    return deviceSegmentLookup(t.activeTable(), t.numExperts(), expert,
                               gens, num_slots);
}

// Load `slot` and drive its owned copy event to Ready.  The mock records copy
// events as immediately ready while delay_events == false, so one poll
// transitions exactly this slot; caller-owned fences stay under explicit
// control and are never completed here.
bool loadReady(SegmentSlotPool & p, MockBackend & be, uint32_t slot,
               size_t bytes, uint8_t seed) {
    (void)be;
    std::vector<uint8_t> buf(bytes);
    for (size_t i = 0; i < bytes; ++i)
        buf[i] = static_cast<uint8_t>((i * 13u + seed) & 0xFFu);
    if (!p.beginLoad(slot, buf.data(), bytes)) return false;
    return p.poll() == 1 && p.slotState(slot) == SegmentSlotState::Ready;
}

bool publishCommit(SegmentTable & t, uint32_t expert, const SegmentEntry & e) {
    return t.beginUpdate() && t.setEntry(expert, e) &&
           t.publishAsync(nullptr, nullptr) &&
           t.commitGeneration(nullptr, nullptr);
}

// ---------------------------------------------------------------------------
// 1. deviceSegmentLookup pure function
// ---------------------------------------------------------------------------
void testLookupPure() {
    SegmentEntry arr[4] = {};
    uint32_t gens[8] = {};

    check(deviceSegmentLookup(nullptr, 4, 0, gens, 8) == kInvalidSlot,
          "lookup: null table -> hole");
    check(deviceSegmentLookup(arr, 4, 9, gens, 8) == kInvalidSlot,
          "lookup: expert out of range -> hole");
    check(deviceSegmentLookup(arr, 4, 0, gens, 8) == kInvalidSlot,
          "lookup: zeroed entry (no Valid) -> hole");
    check(deviceSegmentLookup(arr, 4, 0, nullptr, 0) == kInvalidSlot,
          "lookup: zero slot universe -> hole");

    arr[0] = makeSegmentEntry(0, 1, 0, kSegValid);
    gens[0] = 1;
    check(deviceSegmentLookup(arr, 4, 0, gens, 8) == 0,
          "lookup: valid entry hits slot");
    check(deviceSegmentLookup(arr, 4, 0, nullptr, 8) == 0,
          "lookup: null generation table skips generation check");

    arr[0].flags = kSegValid | si::memory::kSegInUse |
                   si::memory::kSegProtected;
    check(deviceSegmentLookup(arr, 4, 0, gens, 8) == 0,
          "lookup: InUse/Protected bits do not invalidate");

    arr[0].flags = kSegValid | kSegLoading;
    check(deviceSegmentLookup(arr, 4, 0, gens, 8) == kInvalidSlot,
          "lookup: Loading flag -> hole");
    arr[0].flags = kSegValid;

    // Expert id mismatch (table corruption / wrong index).
    arr[1] = makeSegmentEntry(1, 2, 7, kSegValid);
    gens[1] = 2;
    check(deviceSegmentLookup(arr, 4, 1, gens, 8) == kInvalidSlot,
          "lookup: expert_id mismatch -> hole");

    // Slot out of range (must not index the generation array).
    arr[2] = makeSegmentEntry(99, 3, 2, kSegValid);
    check(deviceSegmentLookup(arr, 4, 2, gens, 8) == kInvalidSlot,
          "lookup: slot out of range -> hole");

    // Stale generation.
    arr[3] = makeSegmentEntry(3, 5, 3, kSegValid);
    gens[3] = 4;
    check(deviceSegmentLookup(arr, 4, 3, gens, 8) == kInvalidSlot,
          "lookup: generation mismatch -> hole");
    gens[3] = 5;
    check(deviceSegmentLookup(arr, 4, 3, gens, 8) == 3,
          "lookup: matching generation hits");

    check(std::string(segmentSlotStateName(SegmentSlotState::Ready)) == "Ready",
          "state name Ready");
    check(std::string(segmentSlotStateName(static_cast<SegmentSlotState>(99))) ==
              "Unknown",
          "state name unknown");
}

// ---------------------------------------------------------------------------
// 2. SegmentSlotPool lifecycle, eviction protection, fences, bytes, stats
// ---------------------------------------------------------------------------
void testSlotPool() {
    MockBackend be;
    SegmentSlotPool p;
    std::string err;

    SegmentPoolConfig cfg;
    cfg.num_slots = 5;
    cfg.slot_bytes = 256;
    cfg.alignment = 256;
    check(p.init(cfg, &be, nullptr, &err), "pool init");
    check(err.empty(), "pool init clears err");
    check(p.numSlots() == 5 && p.slotBytes() == 256, "pool geometry");
    check(p.deviceBase() != nullptr && p.deviceGenerationTable() != nullptr,
          "pool device pointers");
    SegmentPoolStats st0 = p.stats();
    check(st0.free_slots == 5 && st0.alloc_calls == 0, "pool initial stats");
    check(st0.live_bytes == 5u * 256u + 5u * sizeof(uint32_t),
          "pool live_bytes logical arena + gen table");
    check(p.slotPtr(5) == nullptr, "slotPtr out of range null");
    SegmentSlotInfo info;
    check(!p.slotInfo(5, &info), "slotInfo out of range false");
    check(p.slotState(5) == SegmentSlotState::Free, "slotState oob Free");

    // Allocation walks Free slots and bumps generation to 1.
    uint32_t slots[5] = {};
    for (uint32_t i = 0; i < 5; ++i) {
        slots[i] = p.allocSlot();
        check(slots[i] == i, "allocSlot sequential free slot");
        check(p.slotInfo(i, &info) && info.generation == 1,
              "fresh allocation generation 1");
        check(p.deviceGenerationTable()[i] == 1,
              "device generation table published");
    }
    check(p.stats().reserved_slots == 5, "all slots Reserved after alloc");
    check(p.stats().alloc_calls == 5 && p.stats().generation_bumps == 5,
          "alloc/generation counters");

    // Negative load arguments.
    std::vector<uint8_t> buf(256);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i);
    check(!p.beginLoad(99, buf.data(), 256), "load bad slot rejected");
    check(!p.beginLoad(0, nullptr, 256), "load null src rejected");
    check(!p.beginLoad(0, buf.data(), 0), "load zero bytes rejected");
    check(!p.beginLoad(0, buf.data(), 257), "load oversize rejected");

    // Byte-exact H2D round trip + loading state / event accounting.
    check(p.beginLoad(0, buf.data(), 256), "beginLoad s0");
    check(p.slotState(0) == SegmentSlotState::Loading, "s0 Loading");
    check(p.inFlightCopies() == 1, "one in-flight copy");
    check(p.stats().loading_slots == 1 && p.stats().owned_events == 1 &&
              p.stats().load_calls == 1,
          "loading stats");
    check(!p.beginLoad(0, buf.data(), 256), "double beginLoad rejected");
    // Mock copy events are immediate with delay_events=false: poll completes.
    check(p.poll() == 1, "poll completes s0 Loading -> Ready");
    check(p.slotState(0) == SegmentSlotState::Ready, "s0 Ready");
    check(p.inFlightCopies() == 0 && p.stats().owned_events == 0,
          "owned copy event released");
    check(be.events_live == 0, "copy event destroyed after completion");
    check(std::memcmp(p.slotPtr(0), buf.data(), 256) == 0,
          "loaded bytes round-trip verbatim");

    // Build the protected-state grid without sweeping a pending Loading slot:
    //   0 InUse, 2 Pinned, 3 Evicting(fence), 4 Ready, then 1 Loading last.
    check(p.acquire(0), "acquire s0 -> InUse");

    check(loadReady(p, be, 2, 256, 2), "load s2");
    check(p.pin(2), "pin s2 -> Pinned");
    check(p.slotState(2) == SegmentSlotState::Pinned, "s2 Pinned");
    check(p.stats().pinned_slots == 1, "pinned count");

    check(loadReady(p, be, 3, 256, 3), "load s3");
    void * fence3 = be.event_create(false);  // caller-owned, unrecorded => pending
    check(p.retire(3, fence3), "retire s3 behind pending fence");
    check(p.slotState(3) == SegmentSlotState::Evicting, "s3 Evicting");
    check(p.stats().evicting_slots == 1 && p.stats().retire_calls == 1,
          "evicting/retire stats");
    check(!p.retire(3, fence3), "retire Evicting rejected");
    check(!p.retire(0, nullptr), "retire InUse rejected");
    check(!p.release(2), "release Pinned rejected");

    check(loadReady(p, be, 4, 256, 4), "load s4");

    // s1 Loading with a genuinely pending copy event.
    be.delay_events = true;
    std::vector<uint8_t> buf1(256, 11);
    check(p.beginLoad(1, buf1.data(), 256), "beginLoad s1 pending");
    check(p.slotState(1) == SegmentSlotState::Loading, "s1 Loading");
    check(p.inFlightCopies() == 1, "s1 copy in flight");
    check(p.poll() == 0, "pending copy + pending fence block poll");
    check(!p.retire(1, nullptr), "retire Loading rejected");
    check(!p.pin(1), "pin Loading rejected");
    be.delay_events = false;

    // Only s4 is a legal victim; LRU picks it.
    uint32_t victim = kInvalidSlot;
    check(p.chooseVictim(&victim) && victim == 4, "sole legal victim is s4");
    EvictedSlot ev{};
    uint32_t got = p.allocSlot(&ev);
    check(got == 4, "allocSlot evicts Ready LRU s4");
    check(ev.slot == 4 && ev.generation == 1, "evicted identity reported");
    check(p.stats().evict_calls == 1, "evict_calls=1");
    check(p.slotState(4) == SegmentSlotState::Reserved, "victim re-reserved");
    check(p.slotInfo(4, &info) && info.generation == 2,
          "reused slot generation bumps to 2");
    check(p.deviceGenerationTable()[4] == 2,
          "device gen table tracks reuse");

    // No legal victim left: never steal InUse/Loading/Pinned/Evicting/Reserved.
    check(p.chooseVictim(&victim) == false, "no victim with protected grid");
    check(p.allocSlot() == kInvalidSlot, "allocSlot fails closed");
    check(p.stats().evict_calls == 1, "failed alloc does not evict");

    // completeAll finishes the s1 copy event and the caller fence together;
    // both transitions complete in one poll.
    be.completeAll();
    size_t moved = p.poll();
    check(moved == 2, "poll reaps s1 load and s3 fence (2 transitions)");
    check(p.slotState(1) == SegmentSlotState::Ready, "s1 Ready");
    check(p.slotState(3) == SegmentSlotState::Free, "s3 Free after fence");
    check(p.slotInfo(3, &info) && info.refcount == 0 && !info.pinned,
          "reaped slot cleared refcount/pinned");
    be.event_destroy(fence3);  // caller owns the fence

    check(p.release(0), "release s0 -> Ready");
    check(p.unpin(2), "unpin s2 -> Ready");
    check(p.stats().pinned_slots == 0, "pinned count cleared");

    p.shutdown();
    check(be.live_bytes == 0, "pool shutdown frees arena + gen table");
    check(be.events_live == 0, "pool shutdown leaves no events");
}

// ---------------------------------------------------------------------------
// 3. LRU ordering, refcount fan-out, releaseAfter fence, null-fence retire
// ---------------------------------------------------------------------------
void testSlotPoolLruAndFences() {
    MockBackend be;
    SegmentSlotPool p;
    SegmentPoolConfig cfg;
    cfg.num_slots = 3;
    cfg.slot_bytes = 256;
    check(p.init(cfg, &be, nullptr, nullptr), "pool2 init");

    for (uint32_t i = 0; i < 3; ++i) check(p.allocSlot() == i, "alloc");
    for (uint32_t i = 0; i < 3; ++i)
        check(loadReady(p, be, i, 256, static_cast<uint8_t>(i + 1)),
              "load ready");

    uint32_t victim = kInvalidSlot;
    check(p.chooseVictim(&victim) && victim == 0, "LRU victim oldest s0");
    EvictedSlot ev{};
    check(p.allocSlot(&ev) == 0 && ev.generation == 1, "evict LRU s0");
    SegmentSlotInfo info{};
    check(p.slotInfo(0, &info) && info.generation == 2, "s0 gen2");
    check(loadReady(p, be, 0, 256, 9), "reload reused s0");

    // pin/unpin on Ready.
    check(p.pin(1), "pin s1");
    check(p.slotState(1) == SegmentSlotState::Pinned, "s1 Pinned");
    check(p.unpin(1), "unpin s1");
    check(p.slotState(1) == SegmentSlotState::Ready, "s1 Ready again");

    // pin while InUse: state stays InUse, release lands on Pinned.
    check(p.acquire(2), "acquire s2");
    check(p.pin(2), "pin InUse s2");
    check(p.slotState(2) == SegmentSlotState::InUse, "InUse state preserved");
    check(p.release(2), "release pinned InUse");
    check(p.slotState(2) == SegmentSlotState::Pinned, "lands Pinned");
    check(p.unpin(2), "unpin s2");
    check(p.slotState(2) == SegmentSlotState::Ready, "s2 Ready");

    // releaseAfter with refcount fan-out: first release keeps InUse.
    check(p.acquire(1), "acquire s1 #1");
    check(p.acquire(1), "acquire s1 #2");
    void * fenceA = be.event_create(false);
    check(p.releaseAfter(1, fenceA), "releaseAfter #1");
    check(p.slotState(1) == SegmentSlotState::InUse, "still InUse (ref 1)");
    check(p.poll() == 0, "no transition while refcount held");
    check(p.releaseAfter(1, fenceA), "releaseAfter #2 retires");
    check(p.slotState(1) == SegmentSlotState::Evicting, "s1 Evicting");
    check(p.stats().retire_calls == 1, "one retire call");
    check(p.poll() == 0, "fenceA pending blocks reap");
    check(p.chooseVictim(&victim) && victim != 1, "Evicting s1 never victim");
    be.event_sync(fenceA);
    check(p.poll() == 1, "s1 reaped after fenceA");
    check(p.slotState(1) == SegmentSlotState::Free, "s1 Free");
    be.event_destroy(fenceA);

    // retire() Ready behind fence B, then immediate reap with null fence.
    void * fenceB = be.event_create(false);
    check(p.retire(2, fenceB), "retire s2");
    check(p.poll() == 0, "fenceB pending");
    be.event_sync(fenceB);
    check(p.poll() == 1, "s2 reaped");
    be.event_destroy(fenceB);

    check(p.retire(0, nullptr), "retire s0 with null fence");
    check(p.poll() == 1, "null fence reaped immediately");
    check(p.slotState(0) == SegmentSlotState::Free, "s0 Free");

    p.shutdown();
    check(be.live_bytes == 0 && be.events_live == 0, "pool2 clean shutdown");
}

// ---------------------------------------------------------------------------
// 4. Shutdown leak accounting, including an in-flight owned copy event
// ---------------------------------------------------------------------------
void testPoolShutdownLeak() {
    MockBackend be;

    {
        SegmentSlotPool p;
        SegmentPoolConfig cfg;
        cfg.num_slots = 2;
        cfg.slot_bytes = 256;
        check(p.init(cfg, &be, nullptr, nullptr), "leak pool init");
        check(p.allocSlot() == 0, "alloc s0");
        std::vector<uint8_t> b(256, 7);
        check(p.beginLoad(0, b.data(), 256), "load s0");
        be.completeAll();
        check(p.poll() == 1, "s0 ready");

        check(p.allocSlot() == 1, "alloc s1");
        check(p.beginLoad(1, b.data(), 256), "load s1");
        be.completeAll();
        check(p.poll() == 1, "s1 ready");

        void * fence = be.event_create(false);  // caller-owned
        check(p.retire(1, fence), "retire s1");
        p.shutdown();  // must not destroy caller fence
        check(be.live_bytes == 0, "shutdown frees all device memory");
        check(be.events_live == 1, "caller fence survives pool shutdown");
        be.event_destroy(fence);
        check(be.events_live == 0, "caller fence destroyed by test");
    }

    {
        SegmentSlotPool p;
        SegmentPoolConfig cfg;
        cfg.num_slots = 1;
        cfg.slot_bytes = 256;
        check(p.init(cfg, &be, nullptr, nullptr), "leak pool2 init");
        check(p.allocSlot() == 0, "alloc");
        be.delay_events = true;  // copy event stays pending
        std::vector<uint8_t> b(256, 3);
        check(p.beginLoad(0, b.data(), 256), "pending load");
        check(be.events_live == 1, "one owned event live");
        p.shutdown();  // must destroy the in-flight owned event
        check(be.live_bytes == 0, "in-flight shutdown frees memory");
        check(be.events_live == 0, "in-flight owned event destroyed");
        be.delay_events = false;
    }
}

// ---------------------------------------------------------------------------
// 5. SegmentTable double buffering / commit state machine / holes
// ---------------------------------------------------------------------------
void testSegmentTable() {
    MockBackend be;
    SegmentTable t;
    std::string err;

    // Validation + error prefixes.
    SegmentTable bad;
    check(!bad.init(SegmentTableConfig{0, 0}, &be, nullptr, &err),
          "init rejects zero experts");
    checkPrefix(err, "SegmentTable::init: ", "init error prefix");
    check(!bad.init(SegmentTableConfig{1, 8}, nullptr, nullptr, &err),
          "init rejects null backend");
    checkPrefix(err, "SegmentTable::init: ", "init null backend prefix");

    check(t.init(SegmentTableConfig{7, 8}, &be, nullptr, &err),
          "table init layer 7 / 8 experts");
    check(err.empty(), "table init clears err");
    check(t.layer() == 7 && t.numExperts() == 8, "layer/experts accessors");
    check(t.config().layer == 7 && t.config().num_experts == 8, "config()");
    check(t.activeGeneration() == 0 && t.activeBufferIndex() == 0,
          "initial generation 0 / buffer 0");
    check(t.activeTable() != nullptr, "active table pointer");
    check(t.deviceBuffer(0) != nullptr && t.deviceBuffer(1) != nullptr,
          "both device buffers");
    check(t.deviceBuffer(2) == nullptr, "deviceBuffer out of range");
    for (uint32_t e = 0; e < 8; ++e)
        check(lookup(t, e) == kInvalidSlot, "initial table is all holes");
    check(!t.pendingCommit() && !t.uploadInFlight(), "no pending state");

    // --- Generation 1: delayed upload, frozen active table ---------------
    be.delay_events = true;
    check(t.beginUpdate(&err), "beginUpdate g1");
    check(err.empty(), "beginUpdate clears err");
    check(t.setEntry(0, makeSegmentEntry(0, 1, 0, kSegValid)), "set e0 g1");
    check(t.setEntry(2, makeSegmentEntry(3, 7, 2, kSegValid)), "set e2 g1");
    check(lookup(t, 0) == kInvalidSlot, "active table frozen during update");

    void * ev1 = nullptr;
    check(t.publishAsync(&ev1, &err), "publish g1");
    check(t.uploadInFlight() && t.uploadEvent() == ev1 && t.pendingCommit(),
          "publish in-flight/pending");
    check(t.publishGeneration() == 1 && t.stats().publish_count == 1,
          "publish generation/counter");

    check(!t.beginUpdate(&err), "beginUpdate rejected while pending");
    checkPrefix(err, "SegmentTable::beginUpdate: ", "beginUpdate prefix");
    check(t.stats().rejected_update_pending_commit == 1,
          "rejected_update_pending_commit=1");

    check(!t.commitGeneration(nullptr, &err), "commit before upload ready");
    checkPrefix(err, "SegmentTable::commitGeneration: ", "commit prefix");
    check(t.stats().rejected_commit_not_ready == 1,
          "rejected_commit_not_ready=1");
    check(t.activeGeneration() == 0, "active gen still 0");
    check(lookup(t, 0) == kInvalidSlot, "still hole before commit");

    be.completeAll();
    check(t.poll(), "poll completes g1 upload");
    check(!t.uploadInFlight() && t.uploadEvent() == nullptr,
          "upload event cleared");
    check(t.commitGeneration(nullptr, &err), "commit g1");
    check(t.activeGeneration() == 1 && t.activeBufferIndex() == 1,
          "active flips to gen1 buffer1");
    check(t.committedPublishCount() == 1 && t.stats().commit_count == 1,
          "committed count 1");
    check(lookup(t, 0) == 0 && lookup(t, 2) == 3, "g1 lookups hit");
    check(lookup(t, 1) == kInvalidSlot && lookup(t, 7) == kInvalidSlot,
          "unmapped experts stay holes");

    SegmentEntry he{};
    check(t.hostEntry(1, 0, &he) && he.slot == 0 && he.generation == 1 &&
              he.expert_id == 0,
          "hostEntry reads committed buffer");

    // --- Generation 2: double buffering, compute fence rejection ----------
    check(t.beginUpdate(&err), "beginUpdate g2");
    check(t.setEntry(0, makeSegmentEntry(1, 2, 0, kSegValid)), "e0 -> s1 g2");
    check(t.setEntry(1, makeSegmentEntry(4, 2, 1, kSegValid)), "e1 -> s4 g2");
    void * ev2 = nullptr;
    check(t.publishAsync(&ev2, &err), "publish g2");

    check(t.activeBufferIndex() == 1, "active buffer stays 1 during g2");
    check(t.activeTable() == t.deviceBuffer(1), "active pointer is buffer1");
    check(t.activeTable()[0].slot == 0 && t.activeTable()[0].generation == 1,
          "active content not torn/overwritten");
    check(t.deviceBuffer(0)[0].slot == 1 && t.deviceBuffer(0)[1].slot == 4,
          "staging buffer0 holds g2");

    void * fence = be.event_create(false);  // pending compute fence
    check(!t.commitGeneration(fence, &err), "g2 commit blocked by upload");
    check(t.stats().rejected_commit_not_ready == 2, "not_ready=2");

    be.event_sync(t.uploadEvent());  // upload done; compute fence still pending
    check(!t.commitGeneration(fence, &err), "g2 commit blocked by fence");
    checkPrefix(err, "SegmentTable::commitGeneration: ", "fence err prefix");
    check(t.stats().rejected_commit_fence_pending == 1,
          "rejected_commit_fence_pending=1");
    check(t.activeGeneration() == 1 && t.activeBufferIndex() == 1,
          "active stays gen1 after fence rejection");

    be.event_sync(fence);
    check(t.commitGeneration(fence, &err), "g2 commit after fence ready");
    check(t.activeGeneration() == 2 && t.activeBufferIndex() == 0,
          "active flips to gen2 buffer0");
    check(lookup(t, 0) == 1 && lookup(t, 1) == 4 && lookup(t, 2) == 3,
          "g2 lookups; e2 inherited via snapshot");
    check(t.hostEntry(1, 0, &he) && he.slot == 0 && he.generation == 1,
          "old buffer1 host shadow preserved");
    be.event_destroy(fence);

    // --- Generation 3: clearEntry creates a hole --------------------------
    check(t.beginUpdate(), "beginUpdate g3");
    check(t.clearEntry(0), "clear expert0");
    check(t.publishAsync(nullptr, &err), "publish g3");
    be.completeAll();
    check(t.poll(), "poll g3");
    check(t.commitGeneration(nullptr, &err), "commit g3");
    check(t.activeGeneration() == 3, "active gen3");
    check(lookup(t, 0) == kInvalidSlot, "cleared expert is a hole");
    check(lookup(t, 1) == 4, "expert1 still mapped");
    check(lookup(t, 2) == 3, "expert2 still mapped");

    // No pending generation: commit rejected with its own counter.
    check(!t.commitGeneration(nullptr, nullptr), "commit with no pending");
    check(t.stats().rejected_commit_no_pending == 1,
          "rejected_commit_no_pending=1");
    // publishAsync without beginUpdate carries the error prefix.
    check(!t.publishAsync(nullptr, &err), "publish without beginUpdate");
    checkPrefix(err, "SegmentTable::publishAsync: ", "publish error prefix");
    check(!t.poll(), "poll with nothing in flight returns false");

    t.shutdown();
    check(be.live_bytes == 0, "table shutdown frees both buffers");
    check(be.events_live == 0, "table shutdown leaves no events");
    be.delay_events = false;
}

// ---------------------------------------------------------------------------
// 6. Layer isolation: two tables on one backend never cross
// ---------------------------------------------------------------------------
void testLayerIsolation() {
    MockBackend be;
    SegmentTable t0, t1;
    check(t0.init(SegmentTableConfig{0, 4}, &be, nullptr, nullptr), "t0 init");
    check(t1.init(SegmentTableConfig{1, 4}, &be, nullptr, nullptr), "t1 init");
    be.delay_events = false;

    check(publishCommit(t0, 0, makeSegmentEntry(0, 1, 0, kSegValid)),
          "t0 publish");
    check(publishCommit(t1, 0, makeSegmentEntry(5, 9, 0, kSegValid)),
          "t1 publish");

    check(t0.layer() == 0 && t1.layer() == 1, "layer fields isolated");
    check(t0.activeTable() != t1.activeTable(), "distinct device buffers");
    check(t0.activeGeneration() == 1 && t1.activeGeneration() == 1,
          "independent generations");
    check(deviceSegmentLookup(t0.activeTable(), 4, 0, nullptr, 8) == 0,
          "layer0 mapping");
    check(deviceSegmentLookup(t1.activeTable(), 4, 0, nullptr, 8) == 5,
          "layer1 mapping");
    check(deviceSegmentLookup(t0.activeTable(), 4, 0, nullptr, 8) !=
              deviceSegmentLookup(t1.activeTable(), 4, 0, nullptr, 8),
          "layers never alias");

    t0.shutdown();
    t1.shutdown();
    check(be.live_bytes == 0 && be.events_live == 0, "isolated tables clean");
}

// ---------------------------------------------------------------------------
// 7. Pool + table integration: stale generation after slot reuse, republish
// ---------------------------------------------------------------------------
void testStaleGenerationIntegration() {
    MockBackend be;
    SegmentSlotPool pool;
    SegmentPoolConfig pcfg;
    pcfg.num_slots = 2;
    pcfg.slot_bytes = 256;
    check(pool.init(pcfg, &be, nullptr, nullptr), "integration pool init");

    uint32_t s0 = pool.allocSlot();
    check(s0 == 0, "alloc slot0");
    std::vector<uint8_t> data(256);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<uint8_t>(i ^ 0x5A);
    check(pool.beginLoad(0, data.data(), 256), "load slot0");
    be.completeAll();
    check(pool.poll() == 1, "slot0 ready");

    SegmentTable table;
    check(table.init(SegmentTableConfig{3, 8}, &be, nullptr, nullptr),
          "integration table init");
    be.delay_events = true;

    auto publishMap = [&](uint32_t expert, uint32_t slot, uint32_t gen) {
        if (!table.beginUpdate()) return false;
        if (!table.setEntry(
                expert, makeSegmentEntry(slot, gen, expert, kSegValid)))
            return false;
        void * ev = nullptr;
        if (!table.publishAsync(&ev)) return false;
        be.completeAll();
        if (!table.poll()) return false;
        return table.commitGeneration(nullptr);
    };

    check(publishMap(5, 0, 1), "publish expert5 -> slot0 gen1");
    const uint32_t * gens = pool.deviceGenerationTable();
    check(deviceSegmentLookup(table.activeTable(), 8, 5, gens, 2) == 0,
          "integrated lookup hits slot0");

    // Retire behind a pending compute fence; the mapping stays valid until
    // the fence completes (the slot is not reused yet).
    void * fence = be.event_create(false);
    check(pool.retire(0, fence), "retire slot0");
    check(pool.poll() == 0, "fence pending: no reap");
    check(deviceSegmentLookup(table.activeTable(), 8, 5, gens, 2) == 0,
          "old mapping still resolves before reuse");

    be.event_sync(fence);
    check(pool.poll() == 1, "fence ready: reap slot0");
    check(pool.slotState(0) == SegmentSlotState::Free, "slot0 Free");

    uint32_t reused = pool.allocSlot();
    check(reused == 0, "slot0 reused");
    SegmentSlotInfo info{};
    check(pool.slotInfo(0, &info) && info.generation == 2,
          "reused slot generation 2");
    check(gens[0] == 2, "device generation array updated");

    check(deviceSegmentLookup(table.activeTable(), 8, 5, gens, 2) ==
              kInvalidSlot,
          "stale gen1 table entry rejected after reuse (ABA guard)");

    check(publishMap(5, 0, 2), "republish with generation 2");
    check(deviceSegmentLookup(table.activeTable(), 8, 5, gens, 2) == 0,
          "mapping restored with new generation");

    be.event_destroy(fence);
    table.shutdown();
    pool.shutdown();
    check(be.live_bytes == 0 && be.events_live == 0,
          "integration shutdown no leak");
    be.delay_events = false;
}

}  // namespace

int main() {
    testLookupPure();
    testSlotPool();
    testSlotPoolLruAndFences();
    testPoolShutdownLeak();
    testSegmentTable();
    testLayerIsolation();
    testStaleGenerationIntegration();

    if (g_failures == 0) {
        std::printf("test_segment_table: OK (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("test_segment_table: %d/%d checks FAILED\n",
                g_failures, g_checks);
    return 1;
}
