// CPU/mock unit tests for si::memory::VramPagePool.
// Covers: allocation, LRU eviction, protection (IN_USE/LOADING/PINNED/
// session/EVICTING), async load/spill, dirty fail-closed (spill -> fence ->
// reap), generation bump + device generation table, shutdown with no leaks.
#include "shallow_infra/memory/vram_page_pool.hpp"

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

static constexpr size_t kPageBytes = 4096;

static PageKey keyOf(uint32_t session, uint32_t layer, uint32_t page) {
    PageKey k;
    k.session_id = session;
    k.layer = layer;
    k.kind = PageKind::Kv;
    k.logical_page = page;
    return k;
}

static void testInitValidation() {
    MockBackend be;
    VramPagePool pool;
    std::string err;
    PagePoolConfig cfg;
    cfg.num_pages = 4;
    cfg.page_bytes = kPageBytes;
    CHECK(!pool.init(cfg, nullptr, nullptr, &err));
    CHECK(err.find("VramPagePool::init") == 0);
    cfg.num_pages = 0;
    CHECK(!pool.init(cfg, &be, nullptr, &err));
    cfg.num_pages = 4;
    cfg.page_bytes = 0;
    CHECK(!pool.init(cfg, &be, nullptr, &err));
    cfg.page_bytes = 100;
    CHECK(!pool.init(cfg, &be, nullptr, &err));
    CHECK(be.live_bytes == 0);
    cfg.page_bytes = kPageBytes;
    CHECK(pool.init(cfg, &be, nullptr, &err));
    CHECK(pool.initialized());
    CHECK(!pool.init(cfg, &be, nullptr, &err));  // double init rejected
    CHECK(err.find("already initialized") != std::string::npos);
    CHECK(pool.numPages() == 4);
    CHECK(pool.pageBytes() == kPageBytes);
    CHECK(pool.deviceGenerationTable() != nullptr);
    CHECK(pool.pagePtr(0) != nullptr && pool.pagePtr(4) == nullptr);
    const size_t expected = 4 * kPageBytes + 4 * sizeof(uint32_t);
    CHECK(pool.stats().live_bytes == expected);
    pool.shutdown();
    CHECK(!pool.initialized());
    CHECK(be.live_bytes == 0);
    CHECK(be.events_live == 0);
}

static void testAllocGenerationAndLoad() {
    MockBackend be;
    be.delay_events = true;
    VramPagePool pool;
    PagePoolConfig cfg;
    cfg.num_pages = 4;
    cfg.page_bytes = kPageBytes;
    CHECK(pool.init(cfg, &be, nullptr, nullptr));

    uint32_t phys[4];
    for (uint32_t i = 0; i < 4; ++i) {
        phys[i] = pool.allocPage(keyOf(1, 0, i));
        CHECK(phys[i] < 4);
        CHECK(pool.pageState(phys[i]) == PageState::Reserved);
        CHECK(pool.deviceGenerationTable()[phys[i]] == 1);
    }
    CHECK(pool.findPage(keyOf(1, 0, 2)) == phys[2]);
    CHECK(pool.findPage(keyOf(1, 0, 9)) == kInvalidPage);
    PageInfo info;
    CHECK(pool.pageInfo(phys[0], &info));
    CHECK(info.generation == 1 && info.key == keyOf(1, 0, 0));
    CHECK(!pool.pageInfo(99, &info));
    CHECK(pool.pageState(99) == PageState::Free);

    // Async load: content visible only after copy event completes + poll().
    std::vector<uint8_t> src(kPageBytes);
    for (size_t i = 0; i < kPageBytes; ++i) src[i] = static_cast<uint8_t>(i * 7 + 3);
    CHECK(pool.beginLoad(phys[0], src.data(), kPageBytes));
    CHECK(pool.pageState(phys[0]) == PageState::Loading);
    CHECK(pool.inFlightCopies() == 1);
    CHECK(pool.stats().owned_events == 1);
    CHECK(pool.stats().load_calls == 1);
    CHECK(!pool.acquire(phys[0]));  // LOADING is not borrowable
    CHECK(pool.poll() == 0);        // copy event not ready yet
    CHECK(pool.pageState(phys[0]) == PageState::Loading);
    be.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(phys[0]) == PageState::Ready);
    CHECK(pool.inFlightCopies() == 0);
    CHECK(pool.stats().owned_events == 0);
    CHECK(std::memcmp(pool.pagePtr(phys[0]), src.data(), kPageBytes) == 0);

    // Reload into LOADING cannot overwrite; invalid args rejected.
    CHECK(!pool.beginLoad(phys[0], nullptr, kPageBytes));
    CHECK(!pool.beginLoad(phys[0], src.data(), 0));
    CHECK(!pool.beginLoad(phys[0], src.data(), kPageBytes + 1));
    CHECK(!pool.beginLoad(99, src.data(), kPageBytes));
    pool.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

static void testLeasesAndProtection() {
    MockBackend be;
    VramPagePool pool;
    PagePoolConfig cfg;
    cfg.num_pages = 3;
    cfg.page_bytes = kPageBytes;
    CHECK(pool.init(cfg, &be, nullptr, nullptr));

    const uint32_t p0 = pool.allocPage(keyOf(7, 1, 0));
    const uint32_t p1 = pool.allocPage(keyOf(7, 1, 1));
    const uint32_t p2 = pool.allocPage(keyOf(7, 1, 2));
    CHECK(pool.allocPage(keyOf(7, 1, 3)) == kInvalidPage);  // no READY victim

    // Load all three pages to READY (copy events stay pending until poll).
    be.delay_events = true;
    std::vector<uint8_t> src(kPageBytes, 0x5A);
    for (uint32_t p : {p0, p1, p2}) {
        CHECK(pool.beginLoad(p, src.data(), kPageBytes));
    }
    CHECK(pool.inFlightCopies() == 3);
    be.completeAll();
    CHECK(pool.poll() == 3);
    CHECK(pool.pageState(p0) == PageState::Ready);
    CHECK(pool.pageState(p1) == PageState::Ready);
    CHECK(pool.pageState(p2) == PageState::Ready);

    // Acquire twice -> refcount 2; IN_USE pages are never evicted.
    CHECK(pool.acquire(p0));
    CHECK(pool.acquire(p0));
    PageInfo info;
    CHECK(pool.pageInfo(p0, &info));
    CHECK(info.state == PageState::InUse && info.refcount == 2);
    CHECK(pool.release(p0));
    CHECK(pool.pageState(p0) == PageState::InUse);
    CHECK(pool.release(p0));
    CHECK(pool.pageState(p0) == PageState::Ready);
    CHECK(!pool.release(p0));  // refcount already 0

    // Pin protection: p0 was just touched, so p2 is the LRU READY page.
    CHECK(pool.pin(p1));
    CHECK(pool.pageState(p1) == PageState::Pinned);
    uint32_t victim = kInvalidPage;
    CHECK(pool.chooseVictim(&victim));
    CHECK(victim == p2);
    CHECK(pool.acquire(p2));
    CHECK(pool.acquire(p0));
    CHECK(!pool.chooseVictim(nullptr));  // p0/p2 IN_USE, p1 PINNED
    CHECK(pool.allocPage(keyOf(7, 1, 4)) == kInvalidPage);
    CHECK(pool.unpin(p1));
    CHECK(pool.pageState(p1) == PageState::Ready);
    CHECK(pool.chooseVictim(&victim) && victim == p1);

    // Session protection.
    pool.setSessionProtected(7, true);
    CHECK(pool.sessionProtected(7));
    CHECK(!pool.chooseVictim(nullptr));
    pool.setSessionProtected(7, false);
    CHECK(!pool.sessionProtected(7));
    CHECK(pool.chooseVictim(&victim) && victim == p1);

    // LOADING page immune to eviction: nothing else is a legal victim.
    be.delay_events = true;
    CHECK(pool.release(p2));
    CHECK(pool.release(p0));
    CHECK(pool.acquire(p2));
    CHECK(pool.acquire(p0));
    CHECK(pool.beginLoad(p1, src.data(), kPageBytes));
    CHECK(pool.pageState(p1) == PageState::Loading);
    CHECK(!pool.chooseVictim(nullptr));  // p0/p2 IN_USE, p1 LOADING
    be.completeAll();
    CHECK(pool.poll() >= 1);
    CHECK(pool.pageState(p1) == PageState::Ready);
    pool.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

static void testEvictionLruAndRetire() {
    MockBackend be;
    be.delay_events = true;
    VramPagePool pool;
    PagePoolConfig cfg;
    cfg.num_pages = 2;
    cfg.page_bytes = kPageBytes;
    CHECK(pool.init(cfg, &be, nullptr, nullptr));

    const uint32_t p0 = pool.allocPage(keyOf(1, 0, 0));
    const uint32_t p1 = pool.allocPage(keyOf(1, 0, 1));
    std::vector<uint8_t> src(kPageBytes, 0x33);
    CHECK(pool.beginLoad(p0, src.data(), kPageBytes));
    CHECK(pool.beginLoad(p1, src.data(), kPageBytes));
    be.completeAll();
    CHECK(pool.poll() == 2);
    // Touch p0 so p1 is LRU.
    CHECK(pool.acquire(p0));
    CHECK(pool.release(p0));
    uint32_t victim = kInvalidPage;
    CHECK(pool.chooseVictim(&victim) && victim == p1);

    EvictedPage ev;
    const uint32_t p2 = pool.allocPage(keyOf(1, 0, 2), &ev);
    CHECK(p2 == p1);
    CHECK(ev.key == keyOf(1, 0, 1));
    CHECK(ev.generation == 1);
    PageInfo info;
    CHECK(pool.pageInfo(p2, &info));
    CHECK(info.generation == 2);  // reuse bumps generation
    CHECK(pool.deviceGenerationTable()[p2] == 2);
    CHECK(pool.stats().evict_calls == 1);

    // Explicit retire behind a caller-owned fence.
    CHECK(!pool.retire(p2, nullptr));  // RESERVED not retirable
    CHECK(pool.beginLoad(p2, src.data(), kPageBytes));
    be.completeAll();
    pool.poll();
    CHECK(pool.pageState(p1) == PageState::Ready);
    void * fence = be.event_create(true);  // created after completeAll: pending
    CHECK(fence != nullptr);
    CHECK(pool.retire(p1, fence));
    CHECK(pool.pageState(p1) == PageState::Evicting);
    CHECK(pool.poll() == 0);  // fence pending (not ready yet)
    CHECK(pool.pageState(p1) == PageState::Evicting);
    // p0 is READY and clean, so chooseVictim must pick p0, never EVICTING p1.
    CHECK(pool.chooseVictim(&victim) && victim == p0);
    CHECK(be.event_sync(fence));
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p1) == PageState::Free);
    CHECK(!pool.retire(p1, fence));
    CHECK(be.event_destroy(fence));

    // releaseAfter with an already-ready fence: last lease drops -> EVICTING.
    CHECK(pool.acquire(p0));
    void * fence2 = be.event_create(true);
    CHECK(be.event_sync(fence2));
    CHECK(pool.releaseAfter(p0, fence2));
    CHECK(pool.pageState(p0) == PageState::Evicting);
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p0) == PageState::Free);
    CHECK(be.event_destroy(fence2));

    pool.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

static void testDirtyFailClosed() {
    MockBackend be;
    be.delay_events = true;
    VramPagePool pool;
    PagePoolConfig cfg;
    cfg.num_pages = 1;
    cfg.page_bytes = kPageBytes;
    CHECK(pool.init(cfg, &be, nullptr, nullptr));

    const uint32_t p = pool.allocPage(keyOf(3, 2, 0));
    CHECK(p == 0);
    std::vector<uint8_t> src(kPageBytes, 0x11);
    CHECK(pool.beginLoad(p, src.data(), kPageBytes));
    be.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p) == PageState::Ready);

    // Simulate in-place mutation by the compute kernel.
    std::memset(pool.pagePtr(p), 0x77, 64);
    CHECK(pool.markDirty(p));
    PageInfo info;
    CHECK(pool.pageInfo(p, &info) && info.dirty);

    // Dirty page must NOT be evicted implicitly nor retired directly.
    CHECK(!pool.chooseVictim(nullptr));
    CHECK(pool.allocPage(keyOf(3, 2, 1)) == kInvalidPage);
    CHECK(pool.stats().dirty_victims_skipped == 1);
    CHECK(!pool.retire(p, nullptr));
    CHECK(pool.stats().dirty_retire_rejected == 1);
    CHECK(pool.pageState(p) == PageState::Ready);

    // releaseAfter on the last lease of a dirty page is fail-closed.
    CHECK(pool.acquire(p));
    CHECK(pool.markDirty(p));
    CHECK(!pool.releaseAfter(p, nullptr));
    CHECK(pool.stats().dirty_retire_rejected == 2);
    CHECK(pool.pageState(p) == PageState::InUse);
    CHECK(pool.release(p));
    CHECK(pool.pageState(p) == PageState::Ready);

    // Writeback: beginSpill -> poll (dirty cleared) -> retire(fence) -> poll.
    std::vector<uint8_t> dst(kPageBytes, 0);
    CHECK(pool.beginSpill(p, dst.data(), kPageBytes));
    CHECK(pool.pageState(p) == PageState::Spilling);
    CHECK(pool.inFlightCopies() == 1);
    CHECK(pool.stats().spill_calls == 1);
    CHECK(pool.allocPage(keyOf(3, 2, 1)) == kInvalidPage);  // SPILLING immune
    CHECK(pool.poll() == 0);
    be.completeAll();
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p) == PageState::Ready);
    CHECK(pool.pageInfo(p, &info) && !info.dirty);
    CHECK(std::memcmp(dst.data(), pool.pagePtr(p), kPageBytes) == 0);
    CHECK(dst[0] == 0x77);

    void * fence = be.event_create(true);  // not recorded -> pending
    CHECK(fence != nullptr);
    CHECK(pool.retire(p, fence));
    CHECK(pool.pageState(p) == PageState::Evicting);
    CHECK(pool.poll() == 0);  // fence still pending
    CHECK(pool.allocPage(keyOf(3, 2, 1)) == kInvalidPage);  // EVICTING immune
    CHECK(be.event_sync(fence));
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(p) == PageState::Free);

    // Reuse: generation bumped, stale references detectable.
    const uint32_t p2 = pool.allocPage(keyOf(3, 2, 1));
    CHECK(p2 == 0);
    PageInfo info2;
    CHECK(pool.pageInfo(p2, &info2) && info2.generation == 2);
    CHECK(pool.deviceGenerationTable()[p2] == 2);
    CHECK(be.event_destroy(fence));
    pool.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

static void testStatsAccounting() {
    MockBackend be;
    VramPagePool pool;
    PagePoolConfig cfg;
    cfg.num_pages = 4;
    cfg.page_bytes = kPageBytes;
    CHECK(pool.init(cfg, &be, nullptr, nullptr));
    const uint32_t a = pool.allocPage(keyOf(1, 0, 0));
    const uint32_t b = pool.allocPage(keyOf(1, 0, 1));
    std::vector<uint8_t> src(kPageBytes, 0x22);
    CHECK(pool.beginLoad(a, src.data(), kPageBytes));
    CHECK(pool.beginLoad(b, src.data(), kPageBytes));
    CHECK(pool.poll() == 2);  // immediate events in default mock mode
    CHECK(pool.acquire(b));
    CHECK(pool.pin(a));
    PagePoolStats st = pool.stats();
    CHECK(st.pinned_pages == 1);
    CHECK(st.in_use_pages == 1);
    CHECK(st.free_pages == 2);
    CHECK(st.alloc_calls == 2);
    CHECK(st.generation_bumps == 2);
    CHECK(st.free_pages + st.pinned_pages + st.in_use_pages +
              st.reserved_pages + st.ready_pages + st.loading_pages +
              st.spilling_pages + st.evicting_pages == 4);
    pool.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

int main() {
    testInitValidation();
    testAllocGenerationAndLoad();
    testLeasesAndProtection();
    testEvictionLruAndRetire();
    testDirtyFailClosed();
    testStatsAccounting();
    if (g_fail == 0)
        std::printf("test_page_pool: OK (%d checks)\n", g_checks);
    else
        std::printf("test_page_pool: FAILED (%d of %d checks)\n", g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}