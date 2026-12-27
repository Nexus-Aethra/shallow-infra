// W4 PageManager CPU unit tests (mock host-memory backend):
// geometry, multi-session isolation, LRU eviction to host cold tier, async
// prefetch round-trip with byte verification, truncate, double-buffered block
// table and MTP copy-on-write tentative transactions.
#include "../page_manager.hpp"

#include "w4_test_util.hpp"

#include <cstring>
#include <vector>

using namespace si;

namespace {

// Deterministic per-(logical-page, byte) pattern; encodes the logical page so
// a copy that lands in the wrong slot is detected.
void fillPagePattern(PageManager & pm, int sess, int lp, uint8_t tag) {
    const int32_t p = pm.physicalPage(sess, lp);
    W4_CHECK(p >= 0);
    auto * base = static_cast<uint8_t *>(pm.poolDevicePtr()) +
                  static_cast<size_t>(p) * pm.pageBytes();
    for (size_t i = 0; i < pm.pageBytes(); ++i)
        base[i] = static_cast<uint8_t>((lp * 7 + i * 13 + tag) & 0xFF);
}

bool checkPagePattern(PageManager & pm, int sess, int lp, uint8_t tag) {
    const int32_t p = pm.physicalPage(sess, lp);
    if (p < 0) return false;
    const auto * base = static_cast<const uint8_t *>(pm.poolDevicePtr()) +
                        static_cast<size_t>(p) * pm.pageBytes();
    for (size_t i = 0; i < pm.pageBytes(); ++i)
        if (base[i] != static_cast<uint8_t>((lp * 7 + i * 13 + tag) & 0xFF)) return false;
    return true;
}

PageManagerConfig makeCfg(int active, int host) {
    PageManagerConfig c;
    c.page_tokens = 8;
    c.kv_dim = 128; // n_kv_heads=2 * head_dim=64 (tiny layer 2)
    c.kv_elem_bytes = 4;
    c.max_logical_pages = 64;
    c.active_pool_pages = active;
    c.host_cold_pages = host;
    c.pin_tail_pages = 0;
    return c;
}

void test_geometry_and_isolation() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManager pm(makeCfg(8, 16), be);
    W4_CHECK_EQ(pm.pageBytes(), size_t(8 * 2 * 128 * 4)); // 8192
    W4_CHECK_EQ(pm.poolBytes(), size_t(8 * 8192));

    W4_CHECK(pm.createTable(0));
    W4_CHECK(pm.createTable(1));
    W4_CHECK(!pm.createTable(0)); // idempotent false

    // Session 1 owns 2 pages and is fully pinned so session 0's growth cannot
    // evict it.
    pm.setPinTail(1, 64);
    W4_CHECK_EQ(pm.appendTokens(1, 10), 2); // ceil(10/8)=2
    const int32_t s1_p0 = pm.physicalPage(1, 0);
    const int32_t s1_p1 = pm.physicalPage(1, 1);
    W4_CHECK(s1_p0 >= 0 && s1_p1 >= 0);
    fillPagePattern(pm, 1, 0, 1);
    fillPagePattern(pm, 1, 1, 2);

    W4_CHECK_EQ(pm.appendTokens(0, 20), 3); // ceil(20/8)=3
    W4_CHECK_EQ(pm.table(0)->tokens_valid, 20);
    W4_CHECK_EQ(pm.table(0)->logical_pages, 3);
    W4_CHECK_EQ(pm.table(1)->logical_pages, 2);

    // Block table upload + host mirror.
    const uint64_t ev = pm.flushBlockTableAsync(0);
    W4_CHECK(ev != 0);
    W4_CHECK(pm.blockTableDevice(0) != nullptr);
    W4_CHECK_EQ(pm.blockTableEvent(0), ev);
    W4_CHECK(pm.pollBlockTable(0));
    const auto & host = pm.blockTableHost(0);
    W4_CHECK_EQ(host.size(), size_t(64));
    for (int lp = 0; lp < 3; ++lp) W4_CHECK_EQ(host[lp], pm.physicalPage(0, lp));
    for (int lp = 3; lp < 64; ++lp) W4_CHECK_EQ(host[lp], int32_t(-1));

    // Session 1 untouched.
    W4_CHECK_EQ(pm.physicalPage(1, 0), s1_p0);
    W4_CHECK_EQ(pm.physicalPage(1, 1), s1_p1);
    W4_CHECK(checkPagePattern(pm, 1, 0, 1));
    W4_CHECK(checkPagePattern(pm, 1, 1, 2));
    W4_CHECK_EQ(pm.stats().active_pages, 5);
}

void test_evict_prefetch_roundtrip() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManager pm(makeCfg(8, 16), be);
    pm.createTable(0);
    pm.createTable(1);
    pm.setPinTail(1, 64);
    pm.appendTokens(1, 8); // one resident page
    fillPagePattern(pm, 1, 0, 1);

    // 5 pages for session 0 (40 tokens), then write payload before pressure.
    W4_CHECK_EQ(pm.ensureTokens(0, 40), 5);
    for (int lp = 0; lp < 5; ++lp) fillPagePattern(pm, 0, lp, 7);

    // Grow to 80 tokens = 10 logical pages. Pool: 8 physical, s1 holds 1,
    // so 3 of the oldest s0 pages (lp0..2) are evicted to host cold slots.
    W4_CHECK_EQ(pm.ensureTokens(0, 80), 10);
    pm.waitCopies();
    const auto & st = pm.stats();
    W4_CHECK_EQ(st.evictions_to_host, 3);
    W4_CHECK_EQ(pm.hostColdUsed(), 3);
    int cold = 0;
    for (int lp = 0; lp < 10; ++lp)
        if (pm.physicalPage(0, lp) < 0) ++cold;
    W4_CHECK_EQ(cold, 3);

    // Prefetch the cold pages.  Pool is full, so each prefetch allocation
    // may evict another LRU page (lp3..5); those become H2D ops too.
    // lp10 was never allocated -> MISS.
    std::vector<int> want = {0, 1, 2, 3, 10};
    auto ops = pm.prefetchPlan(0, want);
    int h2d = 0, miss = 0;
    for (const auto & op : ops) {
        if (op.kind == PageCopyKind::H2D) ++h2d;
        if (op.kind == PageCopyKind::MISS) ++miss;
    }
    W4_CHECK_EQ(h2d, 4); // lp0..3 (lp3 evicted during planning then reloaded)
    W4_CHECK_EQ(miss, 1);
    W4_CHECK_EQ(ops.size(), size_t(5));
    W4_CHECK_EQ(pm.stats().prefetch_misses, 1);

    auto executed = pm.applyCopies(std::move(ops));
    W4_CHECK(pm.waitCopies());
    for (const auto & op : executed)
        if (op.kind == PageCopyKind::H2D) W4_CHECK(op.event != 0);

    // Every prefetched page must carry its original bytes at the new physical
    // location (D2H eviction + H2D prefetch round-trip).
    for (int lp = 0; lp < 4; ++lp) W4_CHECK(checkPagePattern(pm, 0, lp, 7));

    // Flush and verify device block table mirrors host mapping.
    pm.flushBlockTableAsync(0);
    pm.pollBlockTable(0);
    const int32_t * dev = pm.blockTableDevice(0);
    const auto & host = pm.blockTableHost(0);
    W4_CHECK(dev != nullptr);
    for (int lp = 0; lp < 64; ++lp) {
        int32_t v = 0;
        std::memcpy(&v, dev + lp, sizeof(v)); // mock backend: host memory
        W4_CHECK_EQ(v, host[lp]);
    }

    // Truncate to 16 tokens -> 2 pages; higher mappings released.
    W4_CHECK(pm.truncate(0, 16));
    W4_CHECK_EQ(pm.table(0)->logical_pages, 2);
    W4_CHECK_EQ(pm.physicalPage(0, 2), int32_t(-1));
    W4_CHECK_EQ(pm.physicalPage(0, 9), int32_t(-1));
    W4_CHECK_EQ(pm.stats().truncations, 1);

    // Session 1 page still intact.
    W4_CHECK(checkPagePattern(pm, 1, 0, 1));
}

void test_cow_rollback_and_commit() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManager pm(makeCfg(4, 4), be);
    pm.createTable(0);
    W4_CHECK_EQ(pm.ensureTokens(0, 16), 2);
    fillPagePattern(pm, 0, 0, 3);
    const int32_t old_p = pm.physicalPage(0, 0);

    // ---- rollback path ----
    W4_CHECK(pm.beginTentative(0));
    const int cow_p = pm.cowTouchPage(0, 0);
    W4_CHECK(cow_p >= 0);
    W4_CHECK(cow_p != old_p);
    // Simulate W2 overwriting the COW page.
    auto * cow_base = static_cast<uint8_t *>(pm.poolDevicePtr()) +
                       static_cast<size_t>(cow_p) * pm.pageBytes();
    std::memset(cow_base, 0xAB, pm.pageBytes());
    // A newly grown page inside the transaction is also discarded.
    W4_CHECK_EQ(pm.ensureTokens(0, 24), 3);
    W4_CHECK(pm.rollbackTentative(0));

    W4_CHECK_EQ(pm.physicalPage(0, 0), old_p);
    W4_CHECK_EQ(pm.table(0)->logical_pages, 2);
    W4_CHECK(checkPagePattern(pm, 0, 0, 3)); // original shadow untouched
    W4_CHECK_EQ(pm.stats().tentative_rollbacks, 1);
    W4_CHECK_EQ(pm.freePhysicalPages(), 2); // 2 logical pages remain mapped

    // ---- commit path ----
    W4_CHECK(pm.beginTentative(0));
    const int cow2 = pm.cowTouchPage(0, 0);
    W4_CHECK(cow2 >= 0 && cow2 != old_p);
    auto * cow2_base = static_cast<uint8_t *>(pm.poolDevicePtr()) +
                       static_cast<size_t>(cow2) * pm.pageBytes();
    std::memset(cow2_base, 0xCD, pm.pageBytes());
    W4_CHECK(pm.commitTentative(0));
    W4_CHECK_EQ(pm.physicalPage(0, 0), cow2);
    W4_CHECK(cow2_base[0] == 0xCD);
    // Original shadow recycled on commit; 2 logical pages remain mapped.
    W4_CHECK_EQ(pm.freePhysicalPages(), 2);

    // ---- block table double buffer: distinct pointers, event ordering ----
    const uint64_t e1 = pm.flushBlockTableAsync(0);
    const int32_t * p1 = pm.blockTableDevice(0);
    W4_CHECK(e1 != 0 && p1 != nullptr);
    const uint64_t e2 = pm.flushBlockTableAsync(0);
    const int32_t * p2 = pm.blockTableDevice(0);
    W4_CHECK(e2 != 0 && p2 != nullptr && p1 != p2);
    W4_CHECK(pm.pollBlockTable(0));
}

void test_prefetch_miss_when_no_cold_tier() {
    // host_cold_pages=0: evicted pages are dropped, so prefetch is MISS.
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManagerConfig c = makeCfg(2, 0);
    PageManager pm(c, be);
    pm.createTable(0);
    W4_CHECK_EQ(pm.ensureTokens(0, 24), 3); // 3 pages > pool 2 -> drop eviction
    pm.waitCopies();
    W4_CHECK(pm.stats().evictions_dropped >= 1);
    std::vector<int> lp;
    for (int i = 0; i < 3; ++i)
        if (pm.physicalPage(0, i) < 0) lp.push_back(i);
    W4_CHECK(!lp.empty());
    auto ops = pm.prefetchPlan(0, lp);
    for (const auto & op : ops) W4_CHECK(op.kind == PageCopyKind::MISS);
}

} // namespace

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;
    test_geometry_and_isolation();
    test_evict_prefetch_roundtrip();
    test_cow_rollback_and_commit();
    test_prefetch_miss_when_no_cold_tier();
    return w4test::finish("test_page_manager");
}
