// W4 PageManager CPU unit tests (mock host-memory backend):
// geometry, multi-session isolation, LRU eviction to host cold tier, async
// prefetch round-trip with byte verification, truncate, double-buffered block
// table and MTP copy-on-write tentative transactions.
#include "../session/page_manager.hpp"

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

bool checkPhysLpPattern(PageManager & pm, int phys, int lp, uint8_t tag) {
    if (phys < 0) return false;
    const auto * base = static_cast<const uint8_t *>(pm.poolDevicePtr()) +
                        static_cast<size_t>(phys) * pm.pageBytes();
    for (size_t i = 0; i < pm.pageBytes(); ++i)
        if (base[i] != static_cast<uint8_t>((lp * 7 + i * 13 + tag) & 0xFF))
            return false;
    return true;
}

void test_branch_refcount_and_shared_cow() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManager pm(makeCfg(8, 16), be);
    pm.createTable(0);
    W4_CHECK_EQ(pm.appendTokens(0, 24), 3);
    for (int lp = 0; lp < 3; ++lp) fillPagePattern(pm, 0, lp, static_cast<uint8_t>(lp + 1));
    const int p0 = pm.physicalPage(0, 0);
    const int p1 = pm.physicalPage(0, 1);
    const int p2 = pm.physicalPage(0, 2);
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 1);
    W4_CHECK(!pm.logicalPageShared(0, 0));

    // Branch snapshot pins all 3 pages: refcount 2 (active + branch).
    W4_CHECK(pm.createBranch(100, 0, 24));
    W4_CHECK(pm.branchExists(100));
    W4_CHECK_EQ(pm.branchCount(), size_t(1));
    W4_CHECK_EQ(pm.branchTokensValid(100), 24);
    W4_CHECK_EQ(pm.branchLogicalPages(100), 3);
    for (int lp = 0; lp < 3; ++lp) {
        const int p = pm.physicalPage(0, lp);
        W4_CHECK_EQ(pm.physicalPageRefCount(p), 2);
        W4_CHECK_EQ(pm.physicalPageBranchRefCount(p), 1);
        W4_CHECK_EQ(pm.branchPhysicalPage(100, lp), p);
        W4_CHECK(pm.logicalPageShared(0, lp));
    }

    // Exclusive page outside a tentative transaction is writable in place.
    // (Temporarily release page 2's branch pin via a smaller branch is not
    // possible; check via a fresh table/page below.)

    // Writing a shared prefix page must COW: branch keeps original bytes,
    // active table maps a fresh physical page with refcount 1.
    const int cow = pm.cowTouchPage(0, 0);
    W4_CHECK(cow >= 0 && cow != p0);
    W4_CHECK_EQ(pm.physicalPage(0, 0), cow);
    W4_CHECK_EQ(pm.branchPhysicalPage(100, 0), p0);
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 1);       // branch only
    W4_CHECK_EQ(pm.physicalPageBranchRefCount(p0), 1);
    W4_CHECK_EQ(pm.physicalPageRefCount(cow), 1);
    W4_CHECK(!pm.logicalPageShared(0, 0)); // active mapping is now exclusive
    W4_CHECK(checkPhysLpPattern(pm, p0, 0, 1));
    W4_CHECK(pm.stats().shared_cow_pages >= 1);
    // Overwrite COW page and verify branch original unchanged.
    auto * cow_base = static_cast<uint8_t *>(pm.poolDevicePtr()) +
                      static_cast<size_t>(cow) * pm.pageBytes();
    std::memset(cow_base, 0x5A, pm.pageBytes());
    W4_CHECK(checkPhysLpPattern(pm, p0, 0, 1));

    // Restore branch: active remaps original prefix pages and increments refs
    // before dropping old mappings.
    W4_CHECK(pm.restoreBranch(0, 100));
    W4_CHECK_EQ(pm.physicalPage(0, 0), p0);
    W4_CHECK_EQ(pm.physicalPage(0, 1), p1);
    W4_CHECK_EQ(pm.physicalPage(0, 2), p2);
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 2);
    W4_CHECK_EQ(pm.physicalPageRefCount(cow), 0);
    W4_CHECK(checkPhysLpPattern(pm, p0, 0, 1));
    W4_CHECK(checkPhysLpPattern(pm, p1, 1, 2));

    // Destroy branch releases branch pins; active still holds ref1 each.
    W4_CHECK(pm.destroyBranch(100));
    W4_CHECK(!pm.branchExists(100));
    W4_CHECK_EQ(pm.branchCount(), size_t(0));
    for (int lp = 0; lp < 3; ++lp) {
        const int p = pm.physicalPage(0, lp);
        W4_CHECK_EQ(pm.physicalPageRefCount(p), 1);
        W4_CHECK_EQ(pm.physicalPageBranchRefCount(p), 0);
        W4_CHECK(!pm.logicalPageShared(0, lp));
    }
    // Exclusive page now COW no-op (returns same physical).
    W4_CHECK_EQ(pm.cowTouchPage(0, 1), p1);
    W4_CHECK_EQ(pm.physicalPage(0, 1), p1);
}

void test_shared_pages_pinned_and_eviction_skip() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManager pm(makeCfg(4, 0), be); // 4 physical pages, no cold tier
    pm.createTable(0);
    pm.createTable(1);
    pm.createTable(2);
    W4_CHECK_EQ(pm.appendTokens(0, 16), 2);
    fillPagePattern(pm, 0, 0, 1);
    fillPagePattern(pm, 0, 1, 1);
    W4_CHECK(pm.createBranch(7, 0, 16));
    // Restore same branch into session 1: pages 0,1 shared (session0 +
    // session1 + branch7).  Session 2 maps the other two physical pages and a
    // second branch pins them.
    W4_CHECK(pm.restoreBranch(1, 7));
    W4_CHECK_EQ(pm.appendTokens(2, 16), 2);
    fillPagePattern(pm, 2, 0, 2);
    fillPagePattern(pm, 2, 1, 2);
    W4_CHECK(pm.createBranch(8, 2, 16));
    const int s00 = pm.physicalPage(0, 0);
    const int s10 = pm.physicalPage(1, 0);
    W4_CHECK_EQ(s00, s10);
    W4_CHECK_EQ(pm.physicalPageRefCount(s00), 3);
    // No free physical page can be allocated, and all resident pages are
    // shared/pinned -> eviction must skip them and allocation fail cleanly.
    W4_CHECK_EQ(pm.appendTokens(1, 24), -1);
    W4_CHECK_EQ(pm.physicalPage(0, 0), s00);
    W4_CHECK(checkPhysLpPattern(pm, s00, 0, 1));
    W4_CHECK(pm.branchExists(7));

    // A shared page written by one table COWs only that table; with no free
    // page and all pages pinned the allocation fails without corrupting data.
    W4_CHECK_EQ(pm.cowTouchPage(1, 0), -1);
    W4_CHECK_EQ(pm.physicalPage(1, 0), s00);
    W4_CHECK(checkPhysLpPattern(pm, s00, 0, 1));

    // Drop session 1 and branch7; pages remain shared by session 0 and branch
    // until both release.
    W4_CHECK(pm.destroyTable(1));
    W4_CHECK_EQ(pm.physicalPageRefCount(s00), 2);
    W4_CHECK(pm.destroyBranch(7));
    W4_CHECK_EQ(pm.physicalPageRefCount(s00), 1);
    W4_CHECK(!pm.logicalPageShared(0, 0));
    W4_CHECK(pm.destroyBranch(8));
}

void test_tentative_cow_on_shared_pages() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManager pm(makeCfg(8, 16), be);
    pm.createTable(0);
    W4_CHECK_EQ(pm.appendTokens(0, 16), 2);
    fillPagePattern(pm, 0, 0, 3);
    const int p0 = pm.physicalPage(0, 0);
    W4_CHECK(pm.createBranch(11, 0, 16));
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 2);
    // Unmapped logical pages need no COW before appendTokens().
    W4_CHECK_EQ(pm.cowTouchPage(0, 2), -2);

    // ---- rollback path on a shared page ----
    W4_CHECK(pm.beginTentative(0));
    const int cow = pm.cowTouchPage(0, 0);
    W4_CHECK(cow >= 0 && cow != p0);
    W4_CHECK_EQ(pm.physicalPage(0, 0), cow);
    W4_CHECK_EQ(pm.branchPhysicalPage(11, 0), p0);
    // old page still counted for branch + tentative shadow
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 2);
    auto * cow_base = static_cast<uint8_t *>(pm.poolDevicePtr()) +
                      static_cast<size_t>(cow) * pm.pageBytes();
    std::memset(cow_base, 0xAB, pm.pageBytes());
    W4_CHECK_EQ(pm.ensureTokens(0, 24), 3);
    W4_CHECK(pm.rollbackTentative(0));
    W4_CHECK_EQ(pm.physicalPage(0, 0), p0);
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 2);
    W4_CHECK(pm.table(0)->logical_pages == 2);
    W4_CHECK(checkPhysLpPattern(pm, p0, 0, 3));
    W4_CHECK_EQ(pm.physicalPageRefCount(cow), 0);

    // ---- commit path on a shared page ----
    W4_CHECK(pm.beginTentative(0));
    const int cow2 = pm.cowTouchPage(0, 0);
    W4_CHECK(cow2 >= 0 && cow2 != p0);
    auto * cow2_base = static_cast<uint8_t *>(pm.poolDevicePtr()) +
                       static_cast<size_t>(cow2) * pm.pageBytes();
    std::memset(cow2_base, 0xCD, pm.pageBytes());
    W4_CHECK(pm.commitTentative(0));
    W4_CHECK_EQ(pm.physicalPage(0, 0), cow2);
    W4_CHECK_EQ(pm.physicalPageRefCount(cow2), 1);
    // Branch still owns the original page and its bytes.
    W4_CHECK_EQ(pm.branchPhysicalPage(11, 0), p0);
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 1);
    W4_CHECK_EQ(pm.physicalPageBranchRefCount(p0), 1);
    W4_CHECK(checkPhysLpPattern(pm, p0, 0, 3));
    W4_CHECK(pm.destroyBranch(11));
    W4_CHECK_EQ(pm.physicalPageRefCount(p0), 0);
    W4_CHECK_EQ(pm.physicalPage(0, 0), cow2);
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


// Test backend wrapper that can gate eventReady and counts host-blocking eventSync.
class GateCountBackend final : public ICopyBackend {
public:
    explicit GateCountBackend(std::unique_ptr<ICopyBackend> inner)
        : inner_(std::move(inner)) {}
    void setGated(bool g) { gated_ = g; }
    const char * name() const override { return inner_->name(); }
    void * alloc(size_t n) override { return inner_->alloc(n); }
    void * allocZero(size_t n) override { return inner_->allocZero(n); }
    void free_buf(void * p, size_t n) override { inner_->free_buf(p, n); }
    uint64_t h2dAsync(void * d, const void * s, size_t n) override { return inner_->h2dAsync(d, s, n); }
    uint64_t d2hAsync(void * d, const void * s, size_t n) override { return inner_->d2hAsync(d, s, n); }
    uint64_t d2dAsync(void * d, const void * s, size_t n) override { return inner_->d2dAsync(d, s, n); }
    bool eventReady(uint64_t e) override { return gated_ ? false : inner_->eventReady(e); }
    bool eventSync(uint64_t e) override { ++sync_calls; return inner_->eventSync(e); }
    void eventRelease(uint64_t e) override { inner_->eventRelease(e); }
    bool eventWaitCompute(uint64_t e) override { ++wait_compute_calls; return inner_->eventWaitCompute(e); }
    bool eventWaitCopy(uint64_t e) override { return inner_->eventWaitCopy(e); }
    bool copySync() override { return inner_->copySync(); }
    bool computeSync() override { return inner_->computeSync(); }
    uint64_t computeMarker() override { return inner_->computeMarker(); }
    void * computeStream() override { return inner_->computeStream(); }
    void * copyStream() override { return inner_->copyStream(); }
    uint64_t bytesLive() const override { return inner_->bytesLive(); }
    uint64_t h2dBytes() const override { return inner_->h2dBytes(); }
    uint64_t d2hBytes() const override { return inner_->d2hBytes(); }
    uint64_t copyOps() const override { return inner_->copyOps(); }
    int sync_calls = 0;
    int wait_compute_calls = 0;
private:
    std::unique_ptr<ICopyBackend> inner_;
    bool gated_ = false;
};

void test_block_table_only_dirty() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    PageManager pm(makeCfg(8, 16), be);
    pm.createTable(0);
    // makeCfg sets page_tokens=8 (2nd arg is host_cold_pages).
    W4_CHECK(pm.appendTokens(0, 4) == 1); // page 0 partially filled -> dirty
    const uint64_t e1 = pm.flushBlockTableAsync(0, true);
    W4_CHECK(e1 != 0);
    W4_CHECK(pm.pollBlockTable(0));
    const int32_t * d1 = pm.blockTableDevice(0);
    W4_CHECK(d1 != nullptr);

    // Still inside page 0 (tokens 4..6 -> 7 total < 8): mapping unchanged.
    W4_CHECK(pm.appendTokens(0, 7) == 1);
    const uint64_t e2 = pm.flushBlockTableAsync(0, /*only_dirty=*/true);
    W4_CHECK_EQ(e2, uint64_t(0)); // skipped upload
    W4_CHECK(pm.blockTableDevice(0) == d1); // same buffer still active

    // Default call (only_dirty=false) keeps legacy always-upload contract.
    const uint64_t e_legacy = pm.flushBlockTableAsync(0);
    W4_CHECK(e_legacy != 0);
    W4_CHECK(pm.pollBlockTable(0));

    // Crossing into logical page 1 dirties the table again.
    W4_CHECK(pm.appendTokens(0, 9) == 2); // 9th token enters logical page 1
    const uint64_t e3 = pm.flushBlockTableAsync(0, true);
    W4_CHECK(e3 != 0);
    W4_CHECK(pm.pollBlockTable(0));
    const auto & bt = pm.blockTableHost(0);
    W4_CHECK(bt[0] >= 0 && bt[1] >= 0 && bt[0] != bt[1]);
}

void test_drain_copies_on_compute_stream_nonblocking() {
    auto gate = std::make_unique<GateCountBackend>(make_mock_copy_backend());
    GateCountBackend * g = gate.get();
    std::shared_ptr<ICopyBackend> be(std::move(gate));
    PageManager pm(makeCfg(4, 8), be);
    pm.createTable(0);
    W4_CHECK(pm.ensureTokens(0, 32) == 4);
    // Grow one extra page to evict page 0 into host cold tier, then drain.
    W4_CHECK(pm.ensureTokens(0, 40) == 5);
    pm.waitCopies();
    // Remove page 0 from residency so prefetchPlan sees a cold page.
    // Evict until page 0 is cold (or reuse any logical page that is currently cold).
    int cold_lp = -1;
    for (int lp = 0; lp < 5; ++lp) {
        if (pm.physicalPage(0, lp) < 0) { cold_lp = lp; break; }
    }
    if (cold_lp < 0) {
        // Force page 0 cold by growing with pool pressure after shrinking via truncate? Use touch LRU order: touch pages 1..4 then allocate.
        pm.touch(0, 0); // make page 0 least recently touched
        W4_CHECK(pm.ensureTokens(0, 40) == 5);
        pm.truncate(0, 40); // no-op ensures truncate path safe
        W4_CHECK(pm.ensureTokens(0, 48) == 6);
        pm.waitCopies();
        for (int lp = 0; lp < 6; ++lp) {
            if (pm.physicalPage(0, lp) < 0) { cold_lp = lp; break; }
        }
    }
    W4_CHECK(cold_lp >= 0);
    auto ops = pm.prefetchPlan(0, std::vector<int>{cold_lp});
    W4_CHECK(!ops.empty() && ops[0].kind == PageCopyKind::H2D);
    ops = pm.applyCopies(ops);
    W4_CHECK(!ops.empty());

    g->setGated(true); // simulate device DMA still in flight
    const int sync_before = g->sync_calls;
    const int wc_before = g->wait_compute_calls;
    W4_CHECK(pm.drainCopiesOnComputeStream()); // must not throw / must not block host
    W4_CHECK_EQ(g->sync_calls, sync_before); // zero host eventSync calls
    W4_CHECK(g->wait_compute_calls > wc_before); // compute-stream wait enqueued for Loading page
    W4_CHECK(!pm.pollCopies()); // copy still Loading while gated

    g->setGated(false);
    W4_CHECK(pm.drainCopiesOnComputeStream()); // completes and advances Loading -> Active
    W4_CHECK(pm.pollCopies());
    W4_CHECK(pm.physicalPage(0, cold_lp) >= 0);
}

} // namespace

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;
    test_geometry_and_isolation();
    test_evict_prefetch_roundtrip();
    test_cow_rollback_and_commit();
    test_branch_refcount_and_shared_cow();
    test_shared_pages_pinned_and_eviction_skip();
    test_tentative_cow_on_shared_pages();
    test_prefetch_miss_when_no_cold_tier();
    test_block_table_only_dirty();
    test_drain_copies_on_compute_stream_nonblocking();
    return w4test::finish("test_page_manager");
}
