// CPU/mock unit tests for si::memory::DevicePageTable.
// Covers: unmapped fail-closed, async publish/commit generations, double
// buffering without torn reads, rejection counters (inflight / pending commit
// / upload not ready / fence pending / no pending), PTE flags, stale
// generation (ABA) rejection through deviceLookup, clearPte holes, shutdown.
#include "shallow_infra/memory/device_page_table.hpp"

#include "mock_backend.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace si::memory;
using si::memory::test::MockBackend;

static int g_checks = 0;
static int g_fail = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_fail;                                                        \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                    \
    } while (0)

static constexpr uint32_t kNumLogical = 8;
static constexpr uint32_t kNumPhys = 4;
static constexpr uint32_t kKvKind = static_cast<uint32_t>(PageKind::Kv);
static constexpr uint32_t kGdnKind = static_cast<uint32_t>(PageKind::Gdn);

static uint32_t lookup(const DevicePageTable & t, uint32_t logical,
                       const uint32_t * gen_table, uint32_t expected_kind,
                       bool check_kind) {
    return deviceLookup(t.activeTable(), t.numLogicalPages(), logical, gen_table,
                        kNumPhys, expected_kind, check_kind);
}

static void testInitValidation() {
    MockBackend be;
    DevicePageTable t;
    PageTableConfig cfg;
    cfg.session_id = 1;
    cfg.layer = 2;
    cfg.kind = PageKind::Kv;
    cfg.num_logical_pages = 0;
    std::string err;
    CHECK(!t.init(cfg, &be, nullptr, &err));
    CHECK(err.find("DevicePageTable::init") == 0);
    cfg.num_logical_pages = kNumLogical;
    CHECK(!t.init(cfg, nullptr, nullptr, &err));
    CHECK(be.live_bytes == 0);
    CHECK(t.init(cfg, &be, nullptr, &err));
    CHECK(t.initialized());
    CHECK(t.numLogicalPages() == kNumLogical);
    CHECK(t.config().session_id == 1 && t.config().layer == 2);
    CHECK(!t.init(cfg, &be, nullptr, &err));  // double init rejected
    CHECK(err.find("already initialized") != std::string::npos);
    CHECK(t.activeGeneration() == 0);
    CHECK(t.activeTable() != nullptr);
    CHECK(t.deviceBuffer(0) != nullptr && t.deviceBuffer(1) != nullptr);
    CHECK(t.deviceBuffer(2) == nullptr);
    const uint32_t * gen = nullptr;
    CHECK(lookup(t, 0, gen, kKvKind, true) == kInvalidPage);  // unmapped fail-closed
    t.shutdown();
    CHECK(!t.initialized());
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

static void testPublishCommitAndDoubleBuffer() {
    MockBackend be;
    be.delay_events = true;
    DevicePageTable t;
    PageTableConfig cfg;
    cfg.session_id = 5;
    cfg.layer = 3;
    cfg.kind = PageKind::Kv;
    cfg.num_logical_pages = kNumLogical;
    CHECK(t.init(cfg, &be, nullptr, nullptr));

    uint32_t page_gen[kNumPhys] = {1, 1, 1, 1};
    // Gen 1: map logical 0 -> phys 1 (kv, valid), logical 1 -> phys 2 loading.
    CHECK(t.beginUpdate());
    CHECK(t.setPte(0, makePte(1, page_gen[1], kKvKind, kPteValid)));
    CHECK(t.setPte(1, makePte(2, page_gen[2], kKvKind, kPteValid | kPteLoading)));
    CHECK(!t.setPte(kNumLogical, makePte(0, 1, kKvKind, kPteValid)));  // oob
    void * ev1 = nullptr;
    CHECK(t.publishAsync(&ev1));
    CHECK(ev1 == t.uploadEvent());
    CHECK(t.uploadInFlight());
    CHECK(t.pendingCommit());
    CHECK(t.publishGeneration() == 1);
    CHECK(t.activeGeneration() == 0);  // not active before commit
    CHECK(lookup(t, 0, nullptr, kKvKind, true) == kInvalidPage);

    // Commit before upload event ready is rejected (fail-closed).
    std::string err;
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(err.find("DevicePageTable::commitGeneration") == 0);
    CHECK(t.stats().rejected_commit_not_ready == 1);
    CHECK(t.activeGeneration() == 0);
    // beginUpdate while publish uncommitted is rejected.
    CHECK(!t.beginUpdate(&err));
    CHECK(t.stats().rejected_update_pending_commit == 1);
    // publishAsync without beginUpdate rejected.
    CHECK(!t.publishAsync(nullptr, &err));

    be.completeAll();
    CHECK(t.poll());  // upload event reaped (still pending commit)
    CHECK(!t.uploadInFlight());
    CHECK(t.pendingCommit());
    CHECK(t.commitGeneration(nullptr, &err));
    CHECK(t.activeGeneration() == 1);
    CHECK(t.activeBufferIndex() == 1);
    CHECK(t.committedPublishCount() == 1);
    CHECK(t.stats().publish_count == 1 && t.stats().commit_count == 1);

    // Lookup: mapped valid entry resolves; loading entry fail-closed.
    CHECK(lookup(t, 0, page_gen, kKvKind, true) == 1);
    CHECK(lookup(t, 0, page_gen, kGdnKind, true) == kInvalidPage);
    CHECK(lookup(t, 0, page_gen, kGdnKind, false) == 1);  // kind check optional
    CHECK(lookup(t, 1, page_gen, kKvKind, true) == kInvalidPage);  // LOADING
    CHECK(lookup(t, 2, page_gen, kKvKind, true) == kInvalidPage);  // unmapped
    CHECK(lookup(t, kNumLogical, page_gen, kKvKind, true) == kInvalidPage);
    CHECK(lookup(t, 0, nullptr, kKvKind, true) == 1);  // gen table optional
    // Stale mapping (phys page recycled, generation bumped) is rejected.
    const Pte * active0 = t.activeTable();
    uint32_t bumped[kNumPhys] = {1, 2, 1, 1};
    CHECK(lookup(t, 0, bumped, kKvKind, true) == kInvalidPage);

    // Gen 2: while active buffer is 1, beginUpdate targets buffer 0, which is
    // not active: active pointer and content must stay stable until commit.
    CHECK(t.beginUpdate());
    CHECK(t.setPte(2, makePte(0, page_gen[0], kKvKind, kPteValid | kPteDirty)));
    CHECK(t.clearPte(0));
    void * ev2 = nullptr;
    CHECK(t.publishAsync(&ev2));
    CHECK(t.activeTable() == active0);  // active device buffer untouched
    CHECK(t.activeGeneration() == 1);
    CHECK(lookup(t, 0, page_gen, kKvKind, true) == 1);  // old mapping still live
    CHECK(lookup(t, 2, page_gen, kKvKind, true) == kInvalidPage);

    // Upload in flight blocks a new update without pending commit?  Commit
    // path first: upload ready, but compute fence for gen 1 is still pending.
    void * fence = be.event_create(true);  // not ready (delay_events)
    CHECK(be.event_sync(ev2));             // upload copy done; fence not ready
    CHECK(!t.commitGeneration(fence, &err));
    CHECK(t.stats().rejected_commit_fence_pending == 1);
    CHECK(t.activeGeneration() == 1);
    CHECK(t.pendingCommit());
    CHECK(be.event_sync(fence));
    CHECK(t.commitGeneration(fence, &err));
    CHECK(t.activeGeneration() == 2);
    CHECK(t.activeBufferIndex() == 0);
    CHECK(t.activeTable() == t.deviceBuffer(0));
    CHECK(t.activeTable() != active0);  // pointer alternated to the other buffer
    CHECK(lookup(t, 0, page_gen, kKvKind, true) == kInvalidPage);  // cleared hole
    CHECK(lookup(t, 2, page_gen, kKvKind, true) == 0);
    Pte p2{};
    CHECK(t.hostPte(t.activeBufferIndex(), 2, &p2));
    CHECK((p2.flags & kPteDirty) != 0);
    CHECK(t.commitGeneration(nullptr, &err) == false);  // nothing pending
    CHECK(t.stats().rejected_commit_no_pending == 1);

    // Gen 3: new mapping for logical 0; commit with null fence allowed.
    CHECK(t.beginUpdate());
    CHECK(t.setPte(0, makePte(3, page_gen[3], kKvKind, kPteValid)));
    CHECK(t.publishAsync(nullptr, &err));
    be.completeAll();
    CHECK(t.poll());
    CHECK(t.commitGeneration(nullptr, &err));
    CHECK(t.activeGeneration() == 3);
    CHECK(lookup(t, 0, page_gen, kKvKind, true) == 3);
    CHECK(t.stats().commit_count == 3);

    CHECK(be.event_destroy(fence));
    t.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
    CHECK(t.activeTable() == nullptr);
}

static void testInflightRejectedUpdate() {
    MockBackend be;
    be.delay_events = true;
    DevicePageTable t;
    PageTableConfig cfg;
    cfg.num_logical_pages = 2;
    CHECK(t.init(cfg, &be, nullptr, nullptr));

    CHECK(t.beginUpdate());
    CHECK(t.setPte(0, makePte(0, 1, kKvKind, kPteValid)));
    void * ev = nullptr;
    CHECK(t.publishAsync(&ev));
    // publish consumed the update session; no new update is possible until commit.
    CHECK(!t.setPte(1, makePte(1, 1, kKvKind, kPteValid)));
    CHECK(!t.beginUpdate());
    CHECK(t.stats().rejected_update_pending_commit == 1);
    // Direct in-flight state: publish upload never completed -> commit rejected.
    CHECK(!t.commitGeneration(nullptr));
    CHECK(t.stats().rejected_commit_not_ready == 1);
    CHECK(t.activeGeneration() == 0);

    // A second table shares nothing with the first.
    DevicePageTable other;
    PageTableConfig cfg2;
    cfg2.session_id = 9;
    cfg2.layer = 7;
    cfg2.kind = PageKind::Gdn;
    cfg2.num_logical_pages = 4;
    CHECK(other.init(cfg2, &be, nullptr, nullptr));
    CHECK(other.activeGeneration() == 0);
    CHECK(other.activeTable() != t.activeTable());
    CHECK(other.numLogicalPages() == 4);
    be.completeAll();
    CHECK(t.poll());
    CHECK(t.commitGeneration(nullptr));
    CHECK(t.activeGeneration() == 1);
    CHECK(lookup(t, 0, nullptr, kKvKind, true) == 0);
    CHECK(deviceLookup(other.activeTable(), other.numLogicalPages(), 0, nullptr,
                       kNumPhys, kGdnKind, true) == kInvalidPage);
    other.shutdown();
    t.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

static void testErrorsAndBadArgs() {
    DevicePageTable t;
    std::string err;
    CHECK(!t.beginUpdate(&err));
    CHECK(err.find("not initialized") != std::string::npos);
    CHECK(!t.setPte(0, Pte{}));
    CHECK(!t.clearPte(0));
    void * ev = nullptr;
    CHECK(!t.publishAsync(&ev, &err));
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(!t.poll());
    CHECK(t.activeTable() == nullptr);
    CHECK(t.activeGeneration() == 0);
    Pte out{};
    CHECK(!t.hostPte(0, 0, &out));
    t.shutdown();
    t.shutdown();  // idempotent
}

int main() {
    testInitValidation();
    testPublishCommitAndDoubleBuffer();
    testInflightRejectedUpdate();
    testErrorsAndBadArgs();
    if (g_fail == 0)
        std::printf("test_page_table: OK (%d checks)\n", g_checks);
    else
        std::printf("test_page_table: FAILED (%d of %d checks)\n", g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}