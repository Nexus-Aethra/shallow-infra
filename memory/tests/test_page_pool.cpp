// VramPagePool unit tests (physical HBM pages only; no PageKey / no eviction
// policy).  Covers: init from the single VramManager lease, alloc/generation
// checked H2D, load/spill/acquire/release/releaseAfter/retire state machine,
// dirty fail-closed, pin/unpin, poll error handling (event_query<0),
// event_create/record/h2d failure injection, guarded (PROT_NONE) device
// memory (P0-2), busy()/shutdown, legacy PageKey/LRU API absence is compile
// evidence.
#include "shallow_infra/memory/vram_page_pool.hpp"
#include "test_util.hpp"

using namespace si::memory;
using namespace si::memory::test;

static PagePoolConfig cfg(uint32_t n, size_t page_bytes) {
    PagePoolConfig c;
    c.num_pages = n;
    c.page_bytes = page_bytes;
    c.alignment = 256;
    return c;
}

static void testInitFailures() {
    MockBackend b;
    VramManager m;
    BudgetPlan plan;
    plan.usable_bytes = 1u << 20;
    PoolSpec p;
    p.name = "device_arena";
    p.bytes = 1u << 20;
    plan.pools.push_back(p);
    std::string err;
    CHECK(m.init(plan, &b, &err));
    VramPagePool pool;
    // null manager/backend
    CHECK(pool.init(cfg(4, 4096), nullptr, &b, nullptr, &err) == MemoryStatus::InvalidArgument);
    CHECK(pool.init(cfg(4, 4096), &m, nullptr, nullptr, &err) == MemoryStatus::InvalidArgument);
    // zero pages / zero page bytes / non-aligned page bytes
    CHECK(pool.init(cfg(0, 4096), &m, &b, nullptr, &err) == MemoryStatus::InvalidArgument);
    CHECK(pool.init(cfg(4, 0), &m, &b, nullptr, &err) == MemoryStatus::InvalidArgument);
    CHECK(pool.init(cfg(4, 100), &m, &b, nullptr, &err) == MemoryStatus::InvalidArgument);
    // too large for pool 0 (alloc_in_pool fails -> AllocFailed)
    CHECK(pool.init(cfg(1024, 4096), &m, &b, nullptr, &err) == MemoryStatus::AllocFailed);
    // memset_device failure during init rolls back the lease
    b.fail_memset_times = 1;
    const uint32_t before = m.live_leases();
    CHECK(pool.init(cfg(4, 4096), &m, &b, nullptr, &err) == MemoryStatus::AllocFailed);
    CHECK(m.live_leases() == before);
    CHECK(!pool.initialized());
    // success: exactly one lease from pool 0, one memset_device zeroing gen table
    b.fail_memset_times = 0;
    const int memset_before = b.memset_calls;
    CHECK(pool.init(cfg(4, 4096), &m, &b, nullptr, &err) == MemoryStatus::Ok);
    CHECK(pool.initialized());
    CHECK(m.live_leases() == before + 1);
    CHECK(b.memset_calls == memset_before + 1);
    // double init rejected
    CHECK(pool.init(cfg(4, 4096), &m, &b, nullptr, &err) == MemoryStatus::AlreadyExists);
    // generation table was zeroed on the device (device memory uses 0xCD garbage
    // fill before init — only memset_device can have cleared it)
    uint32_t gens[4] = {7, 7, 7, 7};
    CHECK(b.readDev(pool.deviceGenerationTable(), gens, sizeof(gens)));
    for (int i = 0; i < 4; ++i) CHECK(gens[i] == 0);
    pool.shutdown();
    CHECK(m.live_leases() == before);
    CHECK(!pool.initialized());
    CHECK(!pool.busy());
    m.shutdown();
}

static void testAllocLoadLeaseCycle() {
    ManagerFixture f;
    CHECK(f.init());
    VramPagePool pool;
    std::string err;
    CHECK(pool.init(cfg(3, 4096), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    CHECK(pool.numPages() == 3);
    CHECK(pool.pageBytes() == 4096);
    CHECK(!pool.busy());
    CHECK(pool.stats().free_pages == 3);

    const uint32_t p0 = pool.allocPage();
    CHECK(p0 < 3);
    PageInfo info;
    CHECK(pool.pageInfo(p0, &info));
    CHECK(info.state == PageState::Reserved);
    CHECK(info.generation == 1);
    CHECK(f.backend.memset_calls == 1);  // init memset only: alloc uses H2D
    // alloc bumped generation word via checked H2D (not a CPU store)
    uint32_t gens[3] = {0, 0, 0};
    CHECK(f.backend.readDev(pool.deviceGenerationTable(), gens, sizeof(gens)));
    CHECK(gens[p0] == 1);
    CHECK(f.backend.h2d_bytes >= 4);

    // Load host bytes into p0
    uint8_t src[4096];
    for (int i = 0; i < 4096; ++i) src[i] = static_cast<uint8_t>(i * 7 + 1);
    CHECK(pool.beginLoad(p0, src, sizeof(src)));
    CHECK(pool.pageState(p0) == PageState::Loading);
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p0) == PageState::Ready);
    uint8_t got[4096];
    CHECK(f.backend.readDev(pool.pagePtr(p0), got, sizeof(got)));
    for (int i = 0; i < 4096; ++i) CHECK(got[i] == src[i]);
    CHECK(pool.stats().owned_events == 0);

    // acquire -> InUse; cannot beginSpill while InUse
    CHECK(pool.acquire(p0));
    CHECK(pool.pageState(p0) == PageState::InUse);
    CHECK(!pool.beginSpill(p0, got, sizeof(got)));
    CHECK(pool.busy());
    // markDirty on InUse allowed; dirty blocks retire and final release
    CHECK(pool.markDirty(p0));
    CHECK(pool.pageState(p0) == PageState::InUse);
    CHECK(pool.pin(p0));  // pin while InUse ok
    CHECK(pool.pageInfo(p0, &info) && info.pinned);
    CHECK(pool.unpin(p0));
    // release with dirty: refcount drops to 0 but page stays dirty; release()
    // transitions to Ready while keeping dirty flag
    CHECK(pool.release(p0));
    CHECK(pool.pageState(p0) == PageState::Ready);
    CHECK(pool.pageInfo(p0, &info) && info.dirty);
    CHECK(!pool.retire(p0, nullptr));  // dirty retire rejected
    CHECK(pool.stats().dirty_retire_rejected >= 1);
    // spill clears dirty via D2H
    uint8_t spill_dst[4096];
    CHECK(pool.beginSpill(p0, spill_dst, sizeof(spill_dst)));
    CHECK(pool.pageState(p0) == PageState::Spilling);
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p0) == PageState::Ready);
    CHECK(pool.pageInfo(p0, &info) && !info.dirty);
    for (int i = 0; i < 4096; ++i) CHECK(spill_dst[i] == src[i]);
    // retire clean page behind a caller fence event
    void * fence = f.backend.event_create(false);
    CHECK(fence != nullptr);
    f.backend.delay_events = true;
    CHECK(pool.retire(p0, fence));
    CHECK(pool.pageState(p0) == PageState::Evicting);
    CHECK(pool.busy());
    CHECK(pool.poll() == 0);
    f.backend.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p0) == PageState::Free);
    CHECK(!pool.busy());
    CHECK(f.backend.event_destroy(fence));

    // reuse bumps generation (2) and publishes via H2D
    uint32_t p0b = pool.allocPage();
    CHECK(p0b == p0);
    CHECK(pool.pageInfo(p0b, &info));
    CHECK(info.generation == 2);
    CHECK(f.backend.readDev(pool.deviceGenerationTable(), gens, sizeof(gens)));
    CHECK(gens[p0] == 2);

    // Exhaust pool
    uint32_t pa = pool.allocPage();
    uint32_t pb = pool.allocPage();
    CHECK(pa < 3 && pb < 3);
    CHECK(pool.allocPage() == kInvalidPage);  // no FREE page: never evicts
    CHECK(pool.stats().alloc_calls >= 4);
    // bring pa/pb to Ready through the normal async load path
    f.backend.delay_events = false;
    uint8_t tmp[4096] = {0};
    CHECK(pool.beginLoad(pa, tmp, sizeof(tmp)));
    CHECK(pool.poll() == 1);
    CHECK(pool.beginLoad(pb, tmp, sizeof(tmp)));
    CHECK(pool.poll() == 1);

    // releaseAfter with in-flight compute fence -> Evicting -> poll reaps
    CHECK(pool.acquire(pa));
    void * fence2 = f.backend.event_create(false);
    CHECK(pool.releaseAfter(pa, fence2));  // refcount 1 -> 0, retires behind fence
    CHECK(pool.pageState(pa) == PageState::Evicting);
    f.backend.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(pa) == PageState::Free);
    CHECK(f.backend.event_destroy(fence2));

    // releaseAfter on pinned slot keeps it Pinned instead of Evicting
    CHECK(pool.acquire(pb));
    CHECK(pool.pin(pb));
    CHECK(pool.releaseAfter(pb, nullptr));
    CHECK(pool.pageState(pb) == PageState::Pinned);
    CHECK(pool.unpin(pb));
    CHECK(pool.pageState(pb) == PageState::Ready);

    // releaseAfter with nullptr fence reaps on next poll
    CHECK(pool.acquire(pb));
    CHECK(pool.releaseAfter(pb, nullptr));
    CHECK(pool.pageState(pb) == PageState::Evicting);
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(pb) == PageState::Free);

    // destroy guard: the remaining Reserved page keeps busy() true
    CHECK(pool.busy());
    // recycle p0b explicitly to make pool idle
    CHECK(pool.beginLoad(p0b, tmp, sizeof(tmp)));
    CHECK(pool.poll() == 1);
    CHECK(pool.retire(p0b, nullptr));
    CHECK(pool.poll() == 1);
    CHECK(!pool.busy());
    pool.shutdown();
    CHECK(!pool.busy());
}

static void testFailurePaths() {
    ManagerFixture f;
    CHECK(f.init());

    // generation H2D failure on alloc rolls back to FREE and decrements nothing
    VramPagePool pool;
    std::string err;
    CHECK(pool.init(cfg(4, 4096), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    f.backend.fail_h2d_times = 1;
    CHECK(pool.allocPage() == kInvalidPage);
    CHECK(pool.stats().free_pages == 4);
    CHECK(pool.stats().copy_failures == 1);
    CHECK(!pool.busy());
    CHECK(pool.pageState(0) == PageState::Free);

    // h2d failure on beginLoad: page back to Reserved, failure counted
    const uint32_t p = pool.allocPage();
    CHECK(p < 4);
    uint8_t src[4096] = {1};
    f.backend.fail_h2d_times = 1;
    CHECK(!pool.beginLoad(p, src, sizeof(src)));
    CHECK(pool.pageState(p) == PageState::Reserved);
    CHECK(pool.stats().copy_failures == 2);
    CHECK(pool.stats().owned_events == 0);

    // event_create failure on beginLoad: state unchanged, no untracked copy
    f.backend.fail_event_create_times = 1;
    const uint64_t h2d_before = f.backend.h2d_bytes;
    CHECK(!pool.beginLoad(p, src, sizeof(src)));
    CHECK(f.backend.h2d_bytes == h2d_before);
    CHECK(pool.pageState(p) == PageState::Reserved);
    CHECK(pool.stats().event_errors == 1);

    // event_record failure on beginLoad: event destroyed, stream_sync quiesce,
    // state back to Reserved, no owned event leaked
    f.backend.fail_event_record_times = 1;
    const int live_ev_before = f.backend.events_live;
    const int sync_before = f.backend.stream_sync_calls;
    CHECK(!pool.beginLoad(p, src, sizeof(src)));
    CHECK(f.backend.events_live == live_ev_before);
    CHECK(f.backend.stream_sync_calls > sync_before);
    CHECK(pool.pageState(p) == PageState::Reserved);
    CHECK(pool.stats().owned_events == 0);
    CHECK(pool.stats().event_errors == 2);

    // pending beginLoad + event_query<0 => fail closed back to Reserved,
    // errors counted, owned event destroyed
    f.backend.delay_events = true;
    CHECK(pool.beginLoad(p, src, sizeof(src)));
    CHECK(pool.pageState(p) == PageState::Loading);
    CHECK(pool.stats().owned_events == 1);
    CHECK(pool.inFlightCopies() == 1);
    f.backend.fail_event_query_negative_times = 1;
    uint32_t errors = 0;
    CHECK(pool.poll(&errors) == 0);
    CHECK(errors == 1);
    CHECK(pool.pageState(p) == PageState::Reserved);
    CHECK(pool.stats().event_errors == 3);
    CHECK(pool.stats().owned_events == 0);
    CHECK(f.backend.events_live == live_ev_before);

    // pending spill + event_query<0 => back to Ready with dirty preserved
    f.backend.delay_events = false;
    CHECK(pool.beginLoad(p, src, sizeof(src)));
    CHECK(pool.pageState(p) == PageState::Loading);
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p) == PageState::Ready);
    CHECK(pool.markDirty(p));
    f.backend.delay_events = true;
    uint8_t dst[4096];
    CHECK(pool.beginSpill(p, dst, sizeof(dst)));
    CHECK(pool.pageState(p) == PageState::Spilling);
    f.backend.fail_event_query_negative_times = 1;
    CHECK(pool.poll(&errors) == 0 && errors == 1);
    CHECK(pool.pageState(p) == PageState::Ready);
    PageInfo info;
    CHECK(pool.pageInfo(p, &info) && info.dirty);
    CHECK(pool.stats().event_errors == 4);

    // pending Evicting fence with event_query<0 stays Evicting (caller resolves)
    CHECK(pool.beginSpill(p, dst, sizeof(dst)));  // in flight (delay_events=true)
    f.backend.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.pageInfo(p, &info) && !info.dirty);
    void * fence = f.backend.event_create(false);
    CHECK(pool.retire(p, fence));
    f.backend.fail_event_query_negative_times = 1;
    CHECK(pool.poll(&errors) == 0 && errors == 1);
    CHECK(pool.pageState(p) == PageState::Evicting);
    f.backend.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p) == PageState::Free);
    CHECK(f.backend.event_destroy(fence));

    // d2h failure on beginSpill
    f.backend.delay_events = false;
    const uint32_t q = pool.allocPage();
    CHECK(q < 4);
    CHECK(pool.beginLoad(q, src, sizeof(src)));
    CHECK(pool.poll() == 1);
    CHECK(pool.markDirty(q));
    f.backend.fail_d2h_times = 1;
    CHECK(!pool.beginSpill(q, dst, sizeof(dst)));
    CHECK(pool.pageState(q) == PageState::Ready);
    CHECK(pool.stats().copy_failures >= 3);

    pool.shutdown();
}

static void testDirtyLoadDiscardAndSyncFailures() {
    ManagerFixture f;
    CHECK(f.init());
    VramPagePool pool;
    std::string err;
    CHECK(pool.init(cfg(4, 4096), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    uint8_t src[4096], src2[4096];
    for (int i = 0; i < 4096; ++i) {
        src[i] = static_cast<uint8_t>(i * 3 + 1);
        src2[i] = static_cast<uint8_t>(~src[i]);
    }
    const uint32_t p = pool.allocPage();
    CHECK(p < 4);
    CHECK(pool.beginLoad(p, src, sizeof(src)));
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p) == PageState::Ready);
    CHECK(pool.markDirty(p));
    PageInfo info;
    CHECK(pool.pageInfo(p, &info) && info.dirty && info.state == PageState::Ready);

    // P1-4: beginLoad on a dirty READY page is fail-closed (never overwrite)
    const uint64_t h2d_before = f.backend.h2d_bytes;
    CHECK(!pool.beginLoad(p, src2, sizeof(src2)));
    CHECK(f.backend.h2d_bytes == h2d_before);
    CHECK(pool.pageState(p) == PageState::Ready);
    CHECK(pool.pageInfo(p, &info) && info.dirty);
    uint8_t got[4096];
    CHECK(f.backend.readDev(pool.pagePtr(p), got, sizeof(got)));
    for (int i = 0; i < 4096; ++i) CHECK(got[i] == src[i]);

    // explicit authority discard is the ONLY way to drop dirty content
    CHECK(!pool.retire(p, nullptr));  // still rejected (dirty)
    CHECK(pool.discard(p));
    CHECK(pool.pageState(p) == PageState::Free);
    CHECK(pool.pageInfo(p, &info) && !info.dirty);
    uint32_t p2 = pool.allocPage();
    CHECK(p2 == p);
    CHECK(pool.pageState(p2) == PageState::Reserved);
    CHECK(pool.pageInfo(p2, &info) && info.generation == 2 && !info.dirty);

    // P2-2: owned_events tracked across load and spill
    f.backend.delay_events = true;
    CHECK(pool.beginLoad(p2, src, sizeof(src)));
    CHECK(pool.stats().owned_events == 1);
    f.backend.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.stats().owned_events == 0);
    CHECK(pool.markDirty(p2));
    CHECK(pool.beginSpill(p2, got, sizeof(got)));
    CHECK(pool.stats().owned_events == 1);
    f.backend.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.stats().owned_events == 0);
    CHECK(pool.pageInfo(p2, &info) && !info.dirty);

    // P2-3: event_record fail + stream_sync fail => tainted slot, fail-closed
    f.backend.delay_events = false;
    CHECK(pool.retire(p2, nullptr));
    CHECK(pool.poll() == 1);
    uint32_t p3 = pool.allocPage();
    CHECK(p3 < 4);
    f.backend.fail_event_record_times = 1;
    f.backend.fail_stream_sync_times = 1;
    const uint64_t event_errors_before = pool.stats().event_errors;
    CHECK(!pool.beginLoad(p3, src, sizeof(src)));
    CHECK(pool.stats().event_errors == event_errors_before + 2);  // record + sync
    CHECK(pool.pageState(p3) == PageState::Reserved);
    CHECK(!pool.beginLoad(p3, src, sizeof(src)));  // tainted: no retry
    CHECK(!pool.discard(p3));                      // tainted: not discarded
    CHECK(pool.pageState(p3) == PageState::Reserved);
    pool.shutdown();
    CHECK(f.backend.events_live == 0);
}

static void testGuardedDeviceMemory() {
    // P0-2: device memory mapped PROT_NONE outside backend ops.  If any code
    // path writes device pointers from the CPU (generation table, page arena)
    // this test segfaults instead of silently passing.
    ManagerFixture f;
    CHECK(f.init(1u << 20, /*guard=*/true));
    VramPagePool pool;
    std::string err;
    CHECK(pool.init(cfg(2, 4096), &f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    const uint32_t p = pool.allocPage();
    CHECK(p < 2);
    uint8_t src[4096];
    for (int i = 0; i < 4096; ++i) src[i] = static_cast<uint8_t>(i ^ 0x5A);
    CHECK(pool.beginLoad(p, src, sizeof(src)));
    CHECK(pool.poll() == 1);
    uint8_t got[4096];
    CHECK(f.backend.readDev(pool.pagePtr(p), got, sizeof(got)));
    CHECK(got[0] == (0 ^ 0x5A) && got[4095] == ((4095 & 0xFF) ^ 0x5A));
    uint32_t gen = 0;
    CHECK(f.backend.readDev(pool.deviceGenerationTable(), &gen, sizeof(gen)));
    CHECK(gen == 1 || p != 0);  // readDev on the p-th word checked below
    uint32_t gens[2] = {0, 0};
    CHECK(f.backend.readDev(pool.deviceGenerationTable(), gens, sizeof(gens)));
    CHECK(gens[p] == 1);
    // free the page again so shutdown works
    CHECK(pool.retire(p, nullptr));
    CHECK(pool.poll() == 1);
    CHECK(!pool.busy());
    pool.shutdown();
}

int main() {
    testInitFailures();
    testAllocLoadLeaseCycle();
    testFailurePaths();
    testDirtyLoadDiscardAndSyncFailures();
    testGuardedDeviceMemory();
    return finishTest("test_page_pool");
}
