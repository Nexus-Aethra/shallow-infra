// DevicePageTable unit tests: double-buffered device PTE table carved from
// the single VramManager lease, zeroed via backend->memset_device (guarded
// device memory), publish/commit/fence state machine, event failure paths and
// event_query()<0 fail-closed handling.  Also checks page.lookup semantics
// (stale generation / wrong kind / holes fail closed).
#include "shallow_infra/memory/device_page_table.hpp"
#include "shallow_infra/memory/page_types.hpp"
#include "test_util.hpp"

using namespace si::memory;
using namespace si::memory::test;

static PageTableConfig tc(uint32_t n, uint32_t layer = 3, PageKind k = PageKind::Kv) {
    PageTableConfig c;
    c.session_id = 7;
    c.layer = layer;
    c.kind = k;
    c.num_logical_pages = n;
    return c;
}

static Pte mk(uint32_t phys, uint32_t gen, uint32_t kind, uint32_t flags) {
    Pte p;
    p.phys_page = phys;
    p.generation = gen;
    p.flags = flags;
    p.kind = kind;
    return p;
}

static void testInitAndGuardedZero() {
    ManagerFixture f;
    CHECK(f.init(1u << 20, /*guard=*/true));  // PROT_NONE device memory
    DevicePageTable t;
    std::string err;
    CHECK(t.init(tc(0), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::InvalidArgument);
    CHECK(t.init(tc(8), nullptr, &f.backend, f.stream, &err) == MemoryStatus::InvalidArgument);
    CHECK(t.init(tc(8), &f.mgr, nullptr, f.stream, &err) == MemoryStatus::InvalidArgument);
    // memset failure rolls back the lease
    f.backend.fail_memset_times = 1;
    const uint32_t leases_before = f.mgr.live_leases();
    CHECK(t.init(tc(8), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::AllocFailed);
    CHECK(f.mgr.live_leases() == leases_before);
    CHECK(!t.initialized());
    // success: both device buffers zeroed via memset_device (not CPU writes;
    // if the code wrote device pointers from the CPU this test would segfault
    // under guard_device).  Packed lease: 8 pages * 16B * 2 = 256 bytes.
    f.backend.fail_memset_times = 0;
    CHECK(t.init(tc(8), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    CHECK(t.initialized());
    CHECK(f.mgr.live_leases() == leases_before + 1);
    CHECK(t.numLogicalPages() == 8);
    CHECK(t.activeGeneration() == 0);
    CHECK(t.activeBufferIndex() == 0);
    CHECK(t.activeTable() != nullptr);
    Pte ptes[8];
    CHECK(f.backend.readDev(t.activeTable(), ptes, sizeof(ptes)));
    for (int i = 0; i < 8; ++i) {
        CHECK(ptes[i].phys_page == 0 && ptes[i].flags == 0 &&
              ptes[i].kind == 0 && ptes[i].generation == 0);
    }
    // double init rejected
    CHECK(t.init(tc(8), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::AlreadyExists);
    CHECK(!t.busy());
    t.shutdown();
    CHECK(f.mgr.live_leases() == leases_before);
    CHECK(!t.initialized());
}

static void testPublishCommitFence() {
    ManagerFixture f;
    CHECK(f.init());
    DevicePageTable t;
    std::string err;
    CHECK(t.init(tc(4), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);

    // setPte before beginUpdate refused
    CHECK(!t.setPte(0, mk(1, 2, static_cast<uint32_t>(PageKind::Kv), kPteValid)));
    // beginUpdate + setPte + clearPte; out-of-range refused
    CHECK(t.beginUpdate(&err));
    CHECK(!t.setPte(4, mk(0, 1, 0, kPteValid)));  // out of range
    CHECK(t.setPte(0, mk(1, 2, static_cast<uint32_t>(PageKind::Kv), kPteValid)));
    CHECK(t.setPte(2, mk(3, 5, static_cast<uint32_t>(PageKind::Kv), kPteValid | kPteDirty)));
    CHECK(t.clearPte(1));  // hole stays zero
    // publish while events are delayed: upload in flight
    f.backend.delay_events = true;
    void * ev = nullptr;
    CHECK(t.publishAsync(&ev, &err));
    CHECK(ev != nullptr);
    CHECK(t.uploadInFlight());
    CHECK(t.pendingCommit());
    CHECK(t.busy());
    CHECK(t.publishGeneration() == 1);
    // active device buffer untouched while publish is uncommitted
    CHECK(t.activeGeneration() == 0);
    Pte dev[4];
    CHECK(f.backend.readDev(t.activeTable(), dev, sizeof(dev)));
    CHECK(dev[0].phys_page == 0 && dev[2].phys_page == 0);
    // second beginUpdate rejected while uncommitted
    CHECK(!t.beginUpdate(&err));
    CHECK(t.stats().rejected_update_pending_commit == 1);
    // commit rejected while upload not ready
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(t.stats().rejected_commit_not_ready >= 1);
    CHECK(t.activeGeneration() == 0);
    // upload completes -> staging buffer ready; commit still needs no fence
    f.backend.completeAll();
    void * fence = f.backend.event_create(false);
    CHECK(fence != nullptr);
    // simulate compute fence still pending: commit rejected fail-closed
    f.backend.delay_events = true;
    void * fev = f.backend.event_create(false);
    f.backend.event_record(fev, f.stream);
    CHECK(!t.commitGeneration(fev, &err));
    CHECK(t.stats().rejected_commit_fence_pending == 1);
    CHECK(t.activeGeneration() == 0);
    // complete compute fence -> commit succeeds, active flips to buffer 1
    f.backend.completeAll();
    CHECK(t.commitGeneration(fev, &err));
    CHECK(t.activeGeneration() == 1);
    CHECK(t.activeBufferIndex() == 1);
    CHECK(t.committedPublishCount() == 1);
    CHECK(t.stats().commit_count == 1);
    CHECK(!t.pendingCommit());
    CHECK(!t.busy());
    // verify device-visible contents through guarded memory
    CHECK(f.backend.readDev(t.activeTable(), dev, sizeof(dev)));
    CHECK(dev[0].phys_page == 1 && dev[0].generation == 2 && dev[0].flags == kPteValid);
    CHECK(dev[1].phys_page == kInvalidPage && dev[1].flags == 0);  // cleared hole
    CHECK(dev[2].phys_page == 3 && dev[2].generation == 5 && dev[2].flags == (kPteValid | kPteDirty));
    CHECK(dev[2].kind == static_cast<uint32_t>(PageKind::Kv));
    CHECK(f.backend.event_destroy(fev));
    CHECK(f.backend.event_destroy(fence));
    // device lookup on the published snapshot (stale generation rejected)
    uint32_t gen_table[8] = {0};
    gen_table[1] = 7;  // pte[0] maps phys 1; generation mismatch
    CHECK(deviceLookup(t.activeTable(), 4, 0, gen_table, 8, static_cast<uint32_t>(PageKind::Kv), true) == kInvalidPage);
    gen_table[1] = 2;
    CHECK(deviceLookup(t.activeTable(), 4, 0, gen_table, 8,
                           static_cast<uint32_t>(PageKind::Kv), true) == 1);
    // wrong kind
    CHECK(deviceLookup(t.activeTable(), 4, 0, gen_table, 8,
                           static_cast<uint32_t>(PageKind::Gdn), true) == kInvalidPage);
    // hole / null
    CHECK(deviceLookup(t.activeTable(), 4, 1, gen_table, 8,
                           static_cast<uint32_t>(PageKind::Kv), true) == kInvalidPage);
    CHECK(deviceLookup(nullptr, 4, 0, gen_table, 8,
                           static_cast<uint32_t>(PageKind::Kv), true) == kInvalidPage);

    // second publish: buffer rotation (0 is now inactive); changing the model
    // while the old active is still in use is forbidden until fence ready
    f.backend.delay_events = false;
    CHECK(t.beginUpdate(&err));
    CHECK(t.setPte(1, mk(6, 9, static_cast<uint32_t>(PageKind::Kv), kPteValid)));
    void * ev2 = nullptr;
    CHECK(t.publishAsync(&ev2, &err));
    CHECK(t.publishGeneration() == 2);
    CHECK(t.commitGeneration(nullptr, &err));
    CHECK(t.activeGeneration() == 2);
    CHECK(t.activeBufferIndex() == 0);  // rotated back to buffer 0
    CHECK(f.backend.readDev(t.activeTable(), dev, sizeof(dev)));
    CHECK(dev[0].phys_page == 1 && dev[1].phys_page == 6 && dev[2].phys_page == 3);

    // poll on idle table returns false and zero errors
    uint32_t errors = 99;
    CHECK(!t.poll(&errors));
    CHECK(errors == 0);
    t.shutdown();
}

static void testFailureInjection() {
    ManagerFixture f;
    CHECK(f.init());
    DevicePageTable t;
    std::string err;
    CHECK(t.init(tc(4), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);

    // event_create failure on publishAsync: no copy issued, updating_ stays so
    // caller can retry
    CHECK(t.beginUpdate(&err));
    CHECK(t.setPte(0, mk(1, 1, 0, kPteValid)));
    f.backend.fail_event_create_times = 1;
    const uint64_t h2d_before = f.backend.h2d_bytes;
    void * ev = nullptr;
    CHECK(!t.publishAsync(&ev, &err));
    CHECK(f.backend.h2d_bytes == h2d_before);
    CHECK(t.stats().event_errors == 1);
    CHECK(!t.uploadInFlight());
    CHECK(!t.pendingCommit());
    // h2d failure: event destroyed, copy_failures counted, still updatable
    f.backend.fail_h2d_times = 1;
    const int live_ev = f.backend.events_live;
    CHECK(!t.publishAsync(&ev, &err));
    CHECK(f.backend.events_live == live_ev);
    CHECK(t.stats().copy_failures == 1);
    CHECK(!t.pendingCommit());
    // event_record failure: destroy + stream_sync quiesce, no untracked copy
    f.backend.fail_event_record_times = 1;
    const int sync_before = f.backend.stream_sync_calls;
    CHECK(!t.publishAsync(&ev, &err));
    CHECK(f.backend.events_live == live_ev);
    CHECK(f.backend.stream_sync_calls > sync_before);
    CHECK(t.stats().event_errors == 2);
    // retry succeeds (updating_ still true)
    CHECK(t.publishAsync(&ev, &err));
    CHECK(t.pendingCommit());

    // event_query<0 during commit => abort publish, old active gen stays,
    // event destroyed, errors counted, not busy anymore
    f.backend.fail_event_query_negative_times = 1;
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(t.activeGeneration() == 0);
    CHECK(!t.pendingCommit());
    CHECK(!t.uploadInFlight());
    CHECK(!t.busy());
    CHECK(t.stats().event_errors == 3);
    CHECK(f.backend.events_live == live_ev);

    // poll() observing event_query<0 aborts the publish and reports errors
    CHECK(t.beginUpdate(&err));
    CHECK(t.setPte(0, mk(2, 3, 0, kPteValid)));
    CHECK(t.publishAsync(&ev, &err));
    f.backend.fail_event_query_negative_times = 1;
    uint32_t errors = 0;
    CHECK(t.poll(&errors));
    CHECK(errors == 1);
    CHECK(!t.pendingCommit());
    CHECK(!t.uploadInFlight());
    CHECK(t.activeGeneration() == 0);
    CHECK(t.stats().event_errors == 4);
    CHECK(f.backend.events_live == live_ev);

    // commit without pending publish rejected
    CHECK(!t.commitGeneration(nullptr, &err));
    CHECK(t.stats().rejected_commit_no_pending == 1);

    // healthy publish -> delayed upload -> poll() completes without flipping
    // active generation; commit still needs explicit call
    f.backend.delay_events = true;
    CHECK(t.beginUpdate(&err));
    CHECK(t.setPte(3, mk(4, 6, 0, kPteValid)));
    CHECK(t.publishAsync(&ev, &err));
    CHECK(t.uploadInFlight());
    CHECK(t.busy());
    errors = 0;
    CHECK(!t.poll(&errors));  // still pending
    f.backend.completeAll();
    CHECK(t.poll(&errors));   // upload event destroyed, still pending commit
    CHECK(errors == 0);
    CHECK(t.pendingCommit());
    CHECK(!t.uploadInFlight());
    CHECK(t.commitGeneration(nullptr, &err));
    CHECK(t.activeGeneration() == 3);  // 2 aborted publishes + this one
    CHECK(!t.busy());
    t.shutdown();
}

int main() {
    testInitAndGuardedZero();
    testPublishCommitFence();
    testFailureInjection();
    return finishTest("test_page_table");
}
