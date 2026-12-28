// CPU-only unit tests for the state-paging POC (VramPagePool + DevicePageTable).
// No GPU, no HIP, no model constants.  Build/run: pocs/state_paging/run_tests.sh
#include "si_state_paging/device_page_table.hpp"
#include "si_state_paging/vram_page_pool.hpp"
#include "mock_backend.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using si::state_paging::DevicePageTable;
using si::state_paging::deviceLookup;
using si::state_paging::Pte;
using si::state_paging::PageInfo;
using si::state_paging::PageKey;
using si::state_paging::PageKind;
using si::state_paging::PagePoolConfig;
using si::state_paging::PageState;
using si::state_paging::VramPagePool;
using si::state_paging::kInvalidPage;
using si::state_paging::kPteDirty;
using si::state_paging::kPteValid;
using si::state_paging::makePte;
using si::state_paging::PageTableConfig;
using si::state_paging::test::MockBackend;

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

PageKey key(uint32_t s, uint32_t layer, PageKind k, uint32_t lp) {
    PageKey x;
    x.session_id = s;
    x.layer = layer;
    x.kind = k;
    x.logical_page = lp;
    return x;
}

PagePoolConfig poolCfg(uint32_t n, size_t bytes) {
    PagePoolConfig c;
    c.num_pages = n;
    c.page_bytes = bytes;
    c.alignment = 256;
    return c;
}

void fillPattern(std::vector<uint8_t> & buf, uint8_t seed) {
    for (size_t i = 0; i < buf.size(); ++i)
        buf[i] = static_cast<uint8_t>(seed + i * 7u);
}

// --- test 1: alloc / free-list reuse bumps generation ----------------------
void testAllocReuseGeneration() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(3, 256), &be, nullptr, &err), "pool init 3x256");
    check(pool.numPages() == 3 && pool.pageBytes() == 256, "pool geometry");
    check(pool.stats().free_pages == 3, "3 free pages after init");
    check(pool.stats().live_bytes == 3 * 256 + 3 * sizeof(uint32_t),
          "live_bytes == arena + generation table");

    const uint32_t p0 = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    const uint32_t p1 = pool.allocPage(key(0, 0, PageKind::Kv, 1));
    const uint32_t p2 = pool.allocPage(key(1, 0, PageKind::Kv, 0));
    check(p0 == 0 && p1 == 1 && p2 == 2, "first three allocations take pages 0..2");
    PageInfo info;
    check(pool.pageInfo(p0, &info) && info.generation == 1 &&
              info.state == PageState::Reserved,
          "new page generation starts at 1");
    check(pool.deviceGenerationTable()[0] == 1 &&
              pool.deviceGenerationTable()[1] == 1 &&
              pool.deviceGenerationTable()[2] == 1,
          "device generation table published on alloc");
    check(pool.findPage(key(0, 0, PageKind::Kv, 0)) == 0, "findPage(k0) == 0");

    // Pool full: alloc must evict a READY victim; Reserved pages are not eligible.
    check(pool.allocPage(key(2, 0, PageKind::Kv, 0)) == kInvalidPage,
          "no victim while all pages RESERVED");
    check(pool.retire(p1, nullptr) == false, "retire requires READY state");
}

void testReuseAfterRetire() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(3, 256), &be, nullptr, &err), "pool init 3x256");

    uint32_t phys[3];
    for (uint32_t i = 0; i < 3; ++i)
        phys[i] = pool.allocPage(key(0, 0, PageKind::Kv, i));
    // Load page 0 to READY then retire behind an already-ready (null) fence.
    check(pool.beginLoad(phys[0], pool.pagePtr(phys[0]), 0) == false,
          "beginLoad rejects bytes == 0");
    std::vector<uint8_t> src(256, 0xAB);
    check(pool.beginLoad(phys[0], src.data(), 256), "beginLoad p0");
    check(pool.poll() == 1, "poll completes immediate load");
    check(pool.pageState(phys[0]) == PageState::Ready, "p0 READY after load");
    check(pool.retire(phys[0], nullptr), "retire READY p0");
    check(pool.pageState(phys[0]) == PageState::Evicting, "p0 EVICTING after retire");
    check(pool.poll() == 1, "poll reaps ready (null) fence");
    check(pool.pageState(phys[0]) == PageState::Free, "p0 FREE after reap");

    si::state_paging::EvictedPage ev;
    const uint32_t again = pool.allocPage(key(0, 0, PageKind::Kv, 9), &ev);
    check(again == phys[0], "free page reused");
    PageInfo info;
    check(pool.pageInfo(again, &info) && info.generation == 2, "generation bumped on reuse");
    check(info.key == key(0, 0, PageKind::Kv, 9), "page key rebound");
    check(pool.deviceGenerationTable()[again] == 2, "device generation table updated");
    check(pool.findPage(key(0, 0, PageKind::Kv, 0)) == kInvalidPage,
          "old key no longer resolves");
    check(pool.findPage(key(0, 0, PageKind::Kv, 9)) == again, "new key resolves");
    check(pool.stats().generation_bumps == 4, "4 generation bumps (3 + 1 reuse)");
}

// --- test 2: eviction rules (IN_USE / LOADING / session protection) --------
void testEvictionRules() {
    MockBackend be;
    be.delay_events = true;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(2, 256), &be, nullptr, &err), "pool init 2x256");

    std::vector<uint8_t> src(256, 0x11);
    const uint32_t p0 = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    const uint32_t p1 = pool.allocPage(key(0, 0, PageKind::Kv, 1));
    check(pool.beginLoad(p0, src.data(), 256), "beginLoad p0 (delayed)");
    check(pool.beginLoad(p1, src.data(), 256), "beginLoad p1 (delayed)");
    check(pool.pageState(p0) == PageState::Loading, "p0 LOADING");

    // LOADING pages are not eviction victims: pool must refuse.
    check(pool.allocPage(key(0, 0, PageKind::Kv, 2)) == kInvalidPage,
          "LOADING pages are not evictable");
    check(pool.stats().evict_calls == 0, "no eviction attempted while LOADING");

    be.completeAll();
    check(pool.poll() == 2, "both loads complete");
    check(pool.pageState(p0) == PageState::Ready, "p0 READY");

    // IN_USE page is immune; the other READY page is evicted instead.
    check(pool.acquire(p0), "acquire p0 -> IN_USE");
    check(pool.pageState(p0) == PageState::InUse, "p0 IN_USE");
    si::state_paging::EvictedPage ev;
    const uint32_t p2 = pool.allocPage(key(0, 0, PageKind::Kv, 2), &ev);
    check(p2 == p1, "victim is the unprotected READY page p1");
    check(ev.key == key(0, 0, PageKind::Kv, 1), "evicted key reported");
    check(ev.generation == 1 && !ev.was_dirty, "evicted generation/dirty reported");
    check(pool.pageState(p0) == PageState::InUse &&
              pool.findPage(key(0, 0, PageKind::Kv, 0)) == p0,
          "IN_USE page untouched");

    // Only page left eligible is p0 (IN_USE) -> refuse.
    check(pool.allocPage(key(0, 0, PageKind::Kv, 3)) == kInvalidPage,
          "IN_USE page never evicted");

    // Release p0, protect its session -> still refuse.
    check(pool.release(p0), "release p0");
    check(pool.pageState(p0) == PageState::Ready, "p0 READY after release");
    pool.setSessionProtected(0, true);
    check(pool.sessionProtected(0), "session 0 protected");
    const uint64_t evicts_before = pool.stats().evict_calls;
    check(pool.allocPage(key(1, 0, PageKind::Kv, 0)) == kInvalidPage,
          "protected session pages are not evicted");
    check(pool.stats().evict_calls == evicts_before, "no eviction under protection");

    pool.setSessionProtected(0, false);
    const uint32_t p3 = pool.allocPage(key(1, 0, PageKind::Kv, 0), &ev);
    check(p3 == p0 && ev.key == key(0, 0, PageKind::Kv, 0),
          "unprotected READY page evicted");

    // Dirty eviction is counted (cache drop) and reported.
    check(pool.beginLoad(p3, src.data(), 256), "reload p3");
    be.completeAll();
    pool.poll();
    check(pool.markDirty(p3), "markDirty p3");
    const uint32_t p4 = pool.allocPage(key(2, 0, PageKind::Kv, 0), &ev);
    check(p4 == p3 && ev.was_dirty, "dirty page evicted and reported dirty");
    check(pool.stats().evicted_dirty_drops == 1, "dirty drop counter incremented");
    (void)p2;
}

// --- test 3: fence-protected release (releaseAfter) ------------------------
void testFenceRelease() {
    MockBackend be;
    be.delay_events = true;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(1, 256), &be, nullptr, &err), "pool init 1x256");

    std::vector<uint8_t> src(256, 0x22);
    const uint32_t p0 = pool.allocPage(key(0, 0, PageKind::Gdn, 0));
    check(pool.beginLoad(p0, src.data(), 256), "beginLoad gdn page");
    be.completeAll();
    pool.poll();
    check(pool.acquire(p0), "acquire gdn page");

    void * fence = be.event_create(false);  // caller-owned compute fence
    check(fence != nullptr && be.event_query(fence) == 0, "fence starts pending");
    check(pool.releaseAfter(p0, fence), "releaseAfter p0");
    check(pool.pageState(p0) == PageState::Evicting, "p0 EVICTING behind fence");
    check(pool.stats().evicting_pages == 1, "evicting counter == 1");
    check(pool.allocPage(key(1, 0, PageKind::Gdn, 0)) == kInvalidPage,
          "fenced page not reusable before fence ready");
    check(pool.poll() == 0, "poll with pending fence reaps nothing");
    check(pool.pageState(p0) == PageState::Evicting, "still EVICTING");
    check(be.events_live >= 1, "fence event still live");

    be.completeAll();
    check(pool.poll() == 1, "poll reaps after fence ready");
    check(pool.pageState(p0) == PageState::Free, "p0 FREE after fence ready");
    check(pool.allocPage(key(1, 0, PageKind::Gdn, 0)) == 0, "page reusable after reap");
    check(be.event_destroy(fence), "caller destroys its fence event");
    check(be.events_live == 0, "no leaked events");
}

// --- test 4: pin/unpin protection -----------------------------------------
void testPinProtection() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(2, 256), &be, nullptr, &err), "pool init 2x256");
    const uint32_t p0 = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    const uint32_t p1 = pool.allocPage(key(0, 0, PageKind::Kv, 1));
    std::vector<uint8_t> src(256, 0x33);
    pool.beginLoad(p0, src.data(), 256);
    pool.beginLoad(p1, src.data(), 256);
    pool.poll();
    check(pool.pageState(p0) == PageState::Ready && pool.pageState(p1) == PageState::Ready,
          "both pages READY");

    check(pool.pin(p0), "pin p0");
    check(pool.pageState(p0) == PageState::Pinned, "p0 PINNED");
    si::state_paging::EvictedPage ev;
    const uint32_t p2 = pool.allocPage(key(0, 0, PageKind::Kv, 2), &ev);
    check(p2 == p1 && ev.key == key(0, 0, PageKind::Kv, 1), "pinned page skipped");
    check(pool.allocPage(key(0, 0, PageKind::Kv, 3)) == kInvalidPage,
          "no victim when only PINNED/RESERVED remain");
    check(pool.unpin(p0), "unpin p0");
    check(pool.pageState(p0) == PageState::Ready, "p0 READY after unpin");
    check(pool.allocPage(key(0, 0, PageKind::Kv, 3)) == p0, "unpinned page evictable");
}

// --- test 5: spill/load byte roundtrip + dirty clear ----------------------
void testSpillLoadRoundtrip() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(1, 256), &be, nullptr, &err), "pool init 1x256");

    std::vector<uint8_t> src(256), spill(256, 0);
    fillPattern(src, 0x5A);
    const uint32_t p0 = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    check(pool.beginLoad(p0, src.data(), 256), "beginLoad pattern");
    be.completeAll();
    pool.poll();
    check(std::memcmp(pool.pagePtr(p0), src.data(), 256) == 0, "H2D content landed");

    check(pool.markDirty(p0), "markDirty before spill");
    check(pool.beginSpill(p0, spill.data(), 256), "beginSpill");
    check(pool.pageState(p0) == PageState::Spilling, "p0 SPILLING");
    be.completeAll();
    check(pool.poll() == 1, "spill completes");
    PageInfo info;
    pool.pageInfo(p0, &info);
    check(info.state == PageState::Ready && !info.dirty, "spill completion clears dirty");
    check(std::memcmp(spill.data(), src.data(), 256) == 0, "D2H bytes match");

    // Recycle and reload the spilled bytes into a fresh logical page.
    check(pool.retire(p0, nullptr), "retire p0");
    pool.poll();
    check(pool.allocPage(key(0, 0, PageKind::Kv, 7)) == p0, "page recycled");
    std::memset(pool.pagePtr(p0), 0, 256);
    check(pool.beginLoad(p0, spill.data(), 256), "reload from spilled host bytes");
    be.completeAll();
    pool.poll();
    check(std::memcmp(pool.pagePtr(p0), src.data(), 256) == 0,
          "reloaded page bytes identical to original");
}

// --- test 6/7: page table publish -> commit, double buffer isolation ------
void testPageTablePublishCommit() {
    MockBackend be;
    be.delay_events = true;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(2, 256), &be, nullptr, &err), "pool init for table test");

    std::vector<uint8_t> src(256, 0x44);
    const uint32_t p0 = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    const uint32_t p1 = pool.allocPage(key(0, 0, PageKind::Kv, 1));
    check(pool.beginLoad(p0, src.data(), 256) && pool.beginLoad(p1, src.data(), 256),
          "load kv pages");
    be.completeAll();
    pool.poll();

    PageTableConfig tc;
    tc.session_id = 0;
    tc.layer = 0;
    tc.kind = PageKind::Kv;
    tc.num_logical_pages = 4;
    DevicePageTable table;
    check(table.init(tc, &be, nullptr, &err), "table init (4 logical pages)");
    check(table.activeGeneration() == 0, "no committed generation yet");
    check(deviceLookup(table.activeTable(), 4, 0, pool.deviceGenerationTable(),
                       pool.numPages(), static_cast<uint32_t>(PageKind::Kv), true) ==
              kInvalidPage,
          "unmapped logical page returns invalid");

    check(table.publishAsync(nullptr) == false, "publishAsync without beginUpdate fails");
    check(table.beginUpdate(&err), "beginUpdate #1");
    PageInfo i0;
    pool.pageInfo(p0, &i0);
    check(table.setPte(0, makePte(p0, i0.generation, static_cast<uint32_t>(PageKind::Kv),
                                  kPteValid)),
          "setPte logical 0 -> p0");
    void * up_ev = nullptr;
    check(table.publishAsync(&up_ev, &err), "publishAsync gen 1");
    check(up_ev != nullptr && table.uploadInFlight(), "upload in flight");
    check(table.activeBufferIndex() == 0 && table.activeGeneration() == 0,
          "active buffer unchanged before commit");
    check(table.commitGeneration(nullptr, &err) == false, "commit fails while upload pending");
    check(table.stats().rejected_commit_not_ready == 1, "rejected_commit_not_ready counted");

    be.completeAll();
    check(table.poll(), "poll retires upload event");
    check(table.commitGeneration(nullptr, &err), "commit gen 1");
    check(table.activeGeneration() == 1 && table.activeBufferIndex() == 1,
          "active switched to buffer 1 with generation 1");
    check(deviceLookup(table.activeTable(), 4, 0, pool.deviceGenerationTable(),
                       pool.numPages(), static_cast<uint32_t>(PageKind::Kv), true) == p0,
          "device lookup resolves logical 0 -> p0");
    check(deviceLookup(table.activeTable(), 4, 1, pool.deviceGenerationTable(),
                       pool.numPages()) == kInvalidPage,
          "logical 1 still unmapped");

    // --- double buffer: update the inactive buffer while gen 1 stays active.
    const Pte * active_before = table.activeTable();
    const Pte * staging_before = table.deviceBuffer(table.activeBufferIndex() == 0 ? 1 : 0);
    check(table.beginUpdate(&err), "beginUpdate #2 (inactive buffer)");
    check(table.setPte(1, makePte(p1, 1, static_cast<uint32_t>(PageKind::Kv), kPteValid)),
          "setPte logical 1 -> p1");
    check(table.publishAsync(&up_ev, &err), "publishAsync gen 2 (delayed)");
    check(table.deviceBuffer(table.activeBufferIndex()) == active_before,
          "active buffer pointer unchanged during gen 2 upload");
    check(deviceLookup(table.activeTable(), 4, 1, pool.deviceGenerationTable(),
                       pool.numPages()) == kInvalidPage,
          "gen 1 table still active (logical 1 unmapped) while gen 2 uploads");
    check(table.beginUpdate(&err) == false, "beginUpdate blocked by uncommitted publish");
    check(table.stats().rejected_update_pending_commit >= 1,
          "rejected_update_pending_commit counted");
    // The staging buffer is written by the upload; the active buffer is not.
    check(active_before != staging_before, "two distinct device tables");
    be.completeAll();
    table.poll();
    void * fence = be.event_create(false);
    be.event_sync(fence);  // fence already ready (compute finished)
    check(table.commitGeneration(fence, &err), "commit gen 2");
    be.event_destroy(fence);
    check(table.activeGeneration() == 2, "active generation == 2");
    check(deviceLookup(table.activeTable(), 4, 0, pool.deviceGenerationTable(),
                       pool.numPages()) == p0,
          "snapshot kept logical 0 -> p0");
    check(deviceLookup(table.activeTable(), 4, 1, pool.deviceGenerationTable(),
                       pool.numPages()) == p1,
          "logical 1 -> p1 after gen 2 commit");
    // Old active buffer is now the staging buffer and still holds gen 1 content
    // (no torn write into it before its next publish).
    const uint32_t old_buf = table.activeBufferIndex() == 0 ? 1 : 0;
    check(table.deviceBuffer(old_buf)[1].flags == 0,
          "old active buffer content not torn by gen 2");

    // Publish fence not ready -> commit refused, active unchanged.
    check(table.beginUpdate(&err), "beginUpdate #3");
    check(table.publishAsync(&up_ev, &err), "publishAsync gen 3");
    be.completeAll();
    table.poll();
    void * pending_fence = be.event_create(false);
    check(table.commitGeneration(pending_fence, &err) == false,
          "commit refused while compute fence pending");
    check(table.stats().rejected_commit_fence_pending == 1,
          "rejected_commit_fence_pending counted");
    check(table.activeGeneration() == 2, "active generation still 2");
    be.event_sync(pending_fence);
    check(table.commitGeneration(pending_fence, &err), "commit gen 3 after fence");
    be.event_destroy(pending_fence);
    check(table.activeGeneration() == 3, "active generation == 3");

    table.shutdown();
    pool.shutdown();
    check(be.live_bytes == 0, "no leaked device bytes after shutdown");
    check(be.events_live == 0, "no leaked events after shutdown");
}

// --- test 8: stale PTE lookup after physical page reuse (ABA guard) -------
void testStaleLookupAfterRecycle() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(1, 256), &be, nullptr, &err), "pool init 1x256");
    std::vector<uint8_t> src(256, 0x55);
    const uint32_t p0 = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    pool.beginLoad(p0, src.data(), 256);
    pool.poll();

    PageTableConfig tc;
    tc.num_logical_pages = 2;
    DevicePageTable table;
    check(table.init(tc, &be, nullptr, &err), "table init");
    PageInfo i0;
    pool.pageInfo(p0, &i0);
    check(table.beginUpdate(&err) &&
              table.setPte(0, makePte(p0, i0.generation, static_cast<uint32_t>(PageKind::Kv),
                                      kPteValid)),
          "map logical 0 -> p0");
    void * ev = nullptr;
    check(table.publishAsync(&ev, &err), "publish gen 1");
    be.completeAll();
    table.poll();
    check(table.commitGeneration(nullptr, &err), "commit gen 1");
    check(deviceLookup(table.activeTable(), 2, 0, pool.deviceGenerationTable(),
                       pool.numPages()) == p0,
          "lookup valid before recycle");

    // Recycle p0 for another session while the old PTE is still published.
    check(pool.retire(p0, nullptr), "retire p0");
    pool.poll();
    check(pool.allocPage(key(5, 0, PageKind::Kv, 0)) == p0, "p0 reused by session 5");
    check(pool.deviceGenerationTable()[p0] == 2, "physical generation now 2");
    check(deviceLookup(table.activeTable(), 2, 0, pool.deviceGenerationTable(),
                       pool.numPages()) == kInvalidPage,
          "stale PTE rejected after physical page reuse");

    // Republish the mapping with the new generation -> valid again.
    check(table.beginUpdate(&err), "beginUpdate republish");
    check(table.setPte(0, makePte(p0, 2, static_cast<uint32_t>(PageKind::Kv), kPteValid)),
          "setPte with new generation");
    check(table.publishAsync(&ev, &err), "publish gen 2");
    be.completeAll();
    table.poll();
    check(table.commitGeneration(nullptr, &err), "commit gen 2");
    check(deviceLookup(table.activeTable(), 2, 0, pool.deviceGenerationTable(),
                       pool.numPages()) == p0,
          "lookup valid again after republish");

    table.shutdown();
    pool.shutdown();
    check(be.live_bytes == 0 && be.events_live == 0, "clean teardown");
}

// --- test 9: multi-session / multi-layer / kind isolation ------------------
void testSessionLayerKindIsolation() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(4, 256), &be, nullptr, &err), "pool init 4x256");
    std::vector<uint8_t> src(256, 0x66);

    const uint32_t kv_a = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    const uint32_t kv_b = pool.allocPage(key(1, 0, PageKind::Kv, 0));
    const uint32_t idx_a = pool.allocPage(key(0, 1, PageKind::Indexer, 0));
    const uint32_t gdn_a = pool.allocPage(key(0, 0, PageKind::Gdn, 0));
    for (uint32_t p : {kv_a, kv_b, idx_a, gdn_a})
        check(pool.beginLoad(p, src.data(), 256), "load isolated page");
    be.completeAll();
    pool.poll();
    check(kv_a != kv_b && kv_a != idx_a && kv_a != gdn_a && idx_a != gdn_a,
          "distinct keys get distinct physical pages");
    check(pool.findPage(key(0, 0, PageKind::Kv, 0)) == kv_a &&
              pool.findPage(key(1, 0, PageKind::Kv, 0)) == kv_b &&
              pool.findPage(key(0, 1, PageKind::Indexer, 0)) == idx_a &&
              pool.findPage(key(0, 0, PageKind::Gdn, 0)) == gdn_a,
          "PageKey -> phys binding exact");

    PageTableConfig tca;
    tca.session_id = 0;
    tca.layer = 0;
    tca.num_logical_pages = 2;
    PageTableConfig tcb = tca;
    tcb.session_id = 1;
    DevicePageTable ta, tb;
    check(ta.init(tca, &be, nullptr, &err) && tb.init(tcb, &be, nullptr, &err),
          "two session tables init");
    check(ta.beginUpdate(&err) &&
              ta.setPte(0, makePte(kv_a, 1, static_cast<uint32_t>(PageKind::Kv), kPteValid)),
          "ta maps session0 logical0");
    check(tb.beginUpdate(&err) &&
              tb.setPte(0, makePte(kv_b, 1, static_cast<uint32_t>(PageKind::Kv), kPteValid)),
          "tb maps session1 logical0");
    void * ev = nullptr;
    check(ta.publishAsync(&ev, &err) && tb.publishAsync(&ev, &err), "publish both tables");
    be.completeAll();
    ta.poll();
    tb.poll();
    check(ta.commitGeneration(nullptr, &err) && tb.commitGeneration(nullptr, &err),
          "commit both tables");
    check(deviceLookup(ta.activeTable(), 1, 0, pool.deviceGenerationTable(),
                       pool.numPages(), static_cast<uint32_t>(PageKind::Kv), true) == kv_a,
          "session 0 lookup -> kv_a");
    check(deviceLookup(tb.activeTable(), 1, 0, pool.deviceGenerationTable(),
                       pool.numPages(), static_cast<uint32_t>(PageKind::Kv), true) == kv_b,
          "session 1 lookup -> kv_b");
    // Wrong kind check rejects (e.g. indexer table queried as KV).
    check(deviceLookup(ta.activeTable(), 1, 0, pool.deviceGenerationTable(),
                       pool.numPages(), static_cast<uint32_t>(PageKind::Gdn), true) ==
              kInvalidPage,
          "kind mismatch rejected by deviceLookup");
    ta.shutdown();
    tb.shutdown();
    pool.shutdown();
    check(be.live_bytes == 0 && be.events_live == 0, "clean teardown");
}

// --- test 10: KV <-> indexer co-lifecycle (generation guard linkage) ------
void testKvIndexerCoLifecycle() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(2, 256), &be, nullptr, &err), "pool init 2x256");
    std::vector<uint8_t> src(256, 0x77);

    const uint32_t kv_p = pool.allocPage(key(0, 0, PageKind::Kv, 0));
    const uint32_t idx_p = pool.allocPage(key(0, 0, PageKind::Indexer, 0));
    pool.beginLoad(kv_p, src.data(), 256);
    pool.beginLoad(idx_p, src.data(), 256);
    be.completeAll();
    pool.poll();
    const uint32_t kv_gen = pool.deviceGenerationTable()[kv_p];
    const uint32_t idx_gen = pool.deviceGenerationTable()[idx_p];

    PageTableConfig kvc;
    kvc.session_id = 0;
    kvc.layer = 0;
    kvc.kind = PageKind::Kv;
    kvc.num_logical_pages = 2;
    PageTableConfig idxc = kvc;
    idxc.kind = PageKind::Indexer;
    DevicePageTable kv_table, idx_table;
    check(kv_table.init(kvc, &be, nullptr, &err), "kv table init");
    check(idx_table.init(idxc, &be, nullptr, &err), "indexer table init");
    void * ev = nullptr;
    check(kv_table.beginUpdate(&err) &&
              kv_table.setPte(0, makePte(kv_p, kv_gen, static_cast<uint32_t>(PageKind::Kv),
                                         kPteValid)),
          "kv table maps logical0 -> kv_p");
    // Indexer table: logical 0 -> own pooled-key page; logical 1 aliases kv_p
    // (simulating a pooled-key cache cell referencing the KV physical page).
    check(idx_table.beginUpdate(&err) &&
              idx_table.setPte(0, makePte(idx_p, idx_gen,
                                          static_cast<uint32_t>(PageKind::Indexer), kPteValid)) &&
              idx_table.setPte(1, makePte(kv_p, kv_gen,
                                          static_cast<uint32_t>(PageKind::Indexer), kPteValid)),
          "indexer table maps logical0 -> idx_p, logical1 -> kv_p");
    check(kv_table.publishAsync(&ev, &err) && idx_table.publishAsync(&ev, &err),
          "publish kv + indexer tables");
    be.completeAll();
    kv_table.poll();
    idx_table.poll();
    check(kv_table.commitGeneration(nullptr, &err) &&
              idx_table.commitGeneration(nullptr, &err),
          "commit kv + indexer tables gen 1");
    check(deviceLookup(idx_table.activeTable(), 2, 1, pool.deviceGenerationTable(),
                       pool.numPages()) == kv_p,
          "indexer alias resolves to kv_p before eviction");

    // Evict + recycle the KV page into another session.
    check(pool.retire(kv_p, nullptr), "retire KV page");
    pool.poll();
    check(pool.allocPage(key(1, 0, PageKind::Kv, 0)) == kv_p, "KV page reused");
    check(deviceLookup(idx_table.activeTable(), 2, 1, pool.deviceGenerationTable(),
                       pool.numPages()) == kInvalidPage,
          "indexer alias to recycled KV page is rejected (stale)");
    check(deviceLookup(idx_table.activeTable(), 2, 0, pool.deviceGenerationTable(),
                       pool.numPages()) == idx_p,
          "indexer's own pooled-key page still valid");
    check(deviceLookup(kv_table.activeTable(), 2, 0, pool.deviceGenerationTable(),
                       pool.numPages()) == kInvalidPage,
          "old KV table entry stale until republished");

    // Co-lifecycle policy: clear the indexer alias, republish KV table.
    check(idx_table.beginUpdate(&err) && idx_table.clearPte(1), "drop stale indexer alias");
    check(kv_table.beginUpdate(&err) &&
              kv_table.setPte(0, makePte(kv_p, 2, static_cast<uint32_t>(PageKind::Kv),
                                         kPteValid)),
          "kv table updated with reused page generation");
    check(idx_table.publishAsync(&ev, &err) && kv_table.publishAsync(&ev, &err),
          "republish both tables");
    be.completeAll();
    idx_table.poll();
    kv_table.poll();
    check(idx_table.commitGeneration(nullptr, &err) && kv_table.commitGeneration(nullptr, &err),
          "commit gen 2 for both");
    check(deviceLookup(idx_table.activeTable(), 2, 1, pool.deviceGenerationTable(),
                       pool.numPages()) == kInvalidPage,
          "indexer alias stays unmapped after policy clear");
    check(deviceLookup(kv_table.activeTable(), 2, 0, pool.deviceGenerationTable(),
                       pool.numPages()) == kv_p,
          "kv mapping valid with new generation");

    kv_table.shutdown();
    idx_table.shutdown();
    pool.shutdown();
    check(be.live_bytes == 0, "no leaked device bytes");
    check(be.events_live == 0, "no leaked events");
}

// --- test 11: GDN active-session state is leased, never evicted -----------
void testGdnLeaseProtection() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    check(pool.init(poolCfg(2, 256), &be, nullptr, &err), "pool init 2x256");
    std::vector<uint8_t> src(256, 0x88);
    const uint32_t active_s = pool.allocPage(key(0, 0, PageKind::Gdn, 0));
    const uint32_t cold_s = pool.allocPage(key(1, 0, PageKind::Gdn, 0));
    pool.beginLoad(active_s, src.data(), 256);
    pool.beginLoad(cold_s, src.data(), 256);
    be.completeAll();
    pool.poll();
    check(pool.acquire(active_s), "active session GDN page IN_USE for the step");
    si::state_paging::EvictedPage ev;
    const uint32_t np = pool.allocPage(key(2, 0, PageKind::Gdn, 0), &ev);
    check(np == cold_s && ev.key.session_id == 1, "cold session GDN page evicted, not active");
    check(pool.findPage(key(0, 0, PageKind::Gdn, 0)) == active_s,
          "active GDN state untouched");
    // releaseAfter behind a fence keeps it out of the victim set until fenced.
    void * fence = be.event_create(false);
    check(pool.releaseAfter(active_s, fence), "releaseAfter active GDN page");
    check(pool.pageState(active_s) == PageState::Evicting, "EVICTING behind fence");
    check(pool.allocPage(key(3, 0, PageKind::Gdn, 0)) == kInvalidPage,
          "fenced GDN page not reused");
    be.completeAll();
    pool.poll();
    check(pool.pageState(active_s) == PageState::Free, "fenced GDN page freed at boundary");
    be.event_destroy(fence);
    pool.shutdown();
    check(be.live_bytes == 0 && be.events_live == 0, "clean teardown");
}

}  // namespace

int main() {
    testAllocReuseGeneration();
    testReuseAfterRetire();
    testEvictionRules();
    testFenceRelease();
    testPinProtection();
    testSpillLoadRoundtrip();
    testPageTablePublishCommit();
    testStaleLookupAfterRecycle();
    testSessionLayerKindIsolation();
    testKvIndexerCoLifecycle();
    testGdnLeaseProtection();
    if (g_failures == 0) {
        std::printf("test_state_paging: OK (%d checks)\n", g_checks);
        return 0;
    }
    std::printf("test_state_paging: FAILED (%d/%d checks failed)\n", g_failures, g_checks);
    return 1;
}