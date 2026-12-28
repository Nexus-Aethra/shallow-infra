// Boundary contract tests for si::memory::IPageBackingStore + the HBM tier.
//
// Verifies the layering:
//   * IPageBackingStore is the logical-page authority (extent ids, host
//     backing pin, load/store/spill/evict, savepoint/COW metadata, quota);
//   * VramPagePool owns only HBM pages and does the D2H/H2D copies through
//     IMemoryBackend, never persists anything itself;
//   * DevicePageTable is an HBM active PTE snapshot validated by page
//     generation; authority metadata stays in the backing store.
#include "shallow_infra/memory/device_page_table.hpp"
#include "shallow_infra/memory/page_backing_store.hpp"
#include "shallow_infra/memory/vram_page_pool.hpp"

#include "mock_backend.hpp"
#include "mock_backing_store.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace si::memory;
using si::memory::test::MockBackend;
using si::memory::test::MockBackingStore;

static int g_checks = 0;
static int g_fail = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        ++g_checks;                                                       \
        if (!(cond)) {                                                    \
            ++g_fail;                                                     \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

static constexpr size_t kPageBytes = 4096;

static PageKey kvKey(uint32_t session, uint32_t layer, uint32_t page) {
    PageKey k;
    k.session_id = session;
    k.layer = layer;
    k.kind = PageKind::Kv;
    k.logical_page = page;
    return k;
}

static void testAuthorityContract() {
    MockBackingStore store;
    IPageBackingStore * auth = &store;
    CHECK(auth->apiVersion() == kPageBackingStoreApiVersion);
    CHECK(std::strcmp(auth->name(), "mock-backing-store") == 0);

    uint64_t id = 0;
    std::string err;
    CHECK(auth->createExtent(kvKey(1, 0, 0), kPageBytes, &id, &err));
    CHECK(id != 0);
    uint64_t same = 0;
    CHECK(auth->createExtent(kvKey(1, 0, 0), kPageBytes, &same, &err));
    CHECK(same == id);  // idempotent key -> extent
    uint64_t found = 0;
    CHECK(auth->findExtent(kvKey(1, 0, 0), &found) && found == id);
    CHECK(!auth->findExtent(kvKey(1, 0, 1), &found));
    CHECK(auth->createExtent(kvKey(1, 0, 0), kPageBytes, nullptr, &err));

    // Store / load / pin host backing.
    std::vector<uint8_t> data(kPageBytes);
    for (size_t i = 0; i < kPageBytes; ++i) data[i] = static_cast<uint8_t>(i ^ 0x5A);
    CHECK(auth->store(id, data.data(), kPageBytes, &err));
    PageBackingInfo info;
    CHECK(auth->extentInfo(id, &info));
    CHECK(info.resident && info.dirty && info.persistent);
    CHECK(info.dirty && info.bytes == kPageBytes);
    CHECK(info.host_ptr == nullptr);  // not pinned yet
    void * pinned = nullptr;
    size_t pinned_bytes = 0;
    CHECK(auth->pinHost(id, &pinned, &pinned_bytes, &err));
    CHECK(pinned != nullptr && pinned_bytes == kPageBytes);
    CHECK(std::memcmp(pinned, data.data(), kPageBytes) == 0);
    CHECK(auth->extentInfo(id, &info) && info.pinned && info.host_ptr == pinned);

    // Spill (host-tier writeback, still dirty) then evict (drops residency).
    std::vector<uint8_t> modified = data;
    modified[10] = 0xEE;
    CHECK(auth->spill(id, modified.data(), kPageBytes, &err));
    CHECK(auth->unpinHost(id));
    CHECK(!auth->unpinHost(id));  // double unpin rejected
    CHECK(auth->evict(id, &err)); // evict allowed after unpin
    CHECK(auth->extentInfo(id, &info) && !info.resident);
    CHECK(auth->load(id, &err));
    CHECK(auth->extentInfo(id, &info) && info.resident);
    CHECK(auth->pinHost(id, &pinned, &pinned_bytes, &err));
    CHECK(static_cast<uint8_t *>(pinned)[10] == 0xEE);
    CHECK(auth->unpinHost(id));

    // Savepoint / rollback / release metadata.
    uint64_t sp = 0;
    CHECK(auth->createSavepoint(&sp, &err) && sp != 0);
    std::vector<uint8_t> speculative(kPageBytes, 0x99);
    CHECK(auth->store(id, speculative.data(), kPageBytes, &err));
    CHECK(auth->pinHost(id, &pinned, &pinned_bytes, &err));
    CHECK(static_cast<uint8_t *>(pinned)[0] == 0x99);
    CHECK(auth->unpinHost(id));
    CHECK(auth->rollbackToSavepoint(sp, &err));
    CHECK(auth->pinHost(id, &pinned, &pinned_bytes, &err));
    CHECK(static_cast<uint8_t *>(pinned)[10] == 0xEE);
    CHECK(auth->unpinHost(id));
    CHECK(auth->releaseSavepoint(sp, &err));
    CHECK(!auth->releaseSavepoint(sp, &err));  // already released

    // COW clone: independent until modified.
    uint64_t clone = 0;
    CHECK(auth->cowCloneExtent(id, &clone, &err) && clone != 0 && clone != id);
    CHECK(auth->pinHost(clone, &pinned, &pinned_bytes, &err));
    CHECK(static_cast<uint8_t *>(pinned)[10] == 0xEE);  // shared bytes
    CHECK(auth->unpinHost(clone));
    std::vector<uint8_t> cloned_new(kPageBytes, 0x42);
    CHECK(auth->store(clone, cloned_new.data(), kPageBytes, &err));
    CHECK(auth->pinHost(id, &pinned, &pinned_bytes, &err));
    CHECK(static_cast<uint8_t *>(pinned)[10] == 0xEE);  // src untouched
    CHECK(auth->unpinHost(id));

    // Quota / stats.
    PageBackingQuota q;
    q.host_bytes_limit = kPageBytes * 2;
    CHECK(auth->setQuota(q, &err));
    PageBackingQuota got;
    CHECK(auth->quota(&got) && got.host_bytes_limit == kPageBytes * 2);
    PageBackingStats st;
    auth->stats(&st);
    CHECK(st.extents >= 2);
    CHECK(st.store_calls >= 3);
    CHECK(st.spill_calls == 1);
    CHECK(st.evict_calls == 1);
    CHECK(st.load_calls == 1);
    CHECK(st.savepoint_calls == 1);
    CHECK(st.cow_clone_calls == 1);
    CHECK(st.resident_bytes == st.resident_extents * kPageBytes);

    // Dropping a pinned extent is rejected.
    CHECK(auth->pinHost(id, &pinned, &pinned_bytes, &err));
    CHECK(!auth->dropExtent(id, &err));
    CHECK(auth->unpinHost(id));
    CHECK(auth->dropExtent(clone, &err));
}

static void testHbmTierIntegration() {
    MockBackend be;
    MockBackingStore store;
    IPageBackingStore * auth = &store;
    VramPagePool pool;
    DevicePageTable table;
    std::string err;

    PagePoolConfig pcfg;
    pcfg.num_pages = 2;
    pcfg.page_bytes = kPageBytes;
    CHECK(pool.init(pcfg, &be, nullptr, &err));
    PageTableConfig tcfg;
    tcfg.session_id = 1;
    tcfg.layer = 0;
    tcfg.kind = PageKind::Kv;
    tcfg.num_logical_pages = 4;
    CHECK(table.init(tcfg, &be, nullptr, &err));

    // 1) Authority creates the logical extent + its host backing.
    const PageKey key = kvKey(1, 0, 3);
    uint64_t extent = 0;
    CHECK(auth->createExtent(key, kPageBytes, &extent, &err));
    std::vector<uint8_t> initial(kPageBytes, 0x2A);
    CHECK(auth->store(extent, initial.data(), kPageBytes, &err));

    // 2) HBM tier: allocate a physical page, H2D from pinned host backing.
    void * host_ptr = nullptr;
    size_t host_bytes = 0;
    CHECK(auth->pinHost(extent, &host_ptr, &host_bytes, &err));
    const uint32_t phys = pool.allocPage(key);
    CHECK(phys < 2);
    CHECK(pool.beginLoad(phys, host_ptr, host_bytes));
    CHECK(pool.poll() == 1);  // mock events immediate by default
    CHECK(pool.pageState(phys) == PageState::Ready);
    CHECK(auth->unpinHost(extent));

    // 3) DevicePageTable is the active PTE snapshot (phys + page generation).
    PageInfo pinfo;
    CHECK(pool.pageInfo(phys, &pinfo));
    CHECK(table.beginUpdate(&err));
    CHECK(table.setPte(3, makePte(phys, pinfo.generation,
                                  static_cast<uint32_t>(PageKind::Kv), kPteValid)));
    CHECK(table.publishAsync(nullptr, &err));
    CHECK(table.commitGeneration(nullptr, &err));
    CHECK(table.activeGeneration() == 1);
    CHECK(deviceLookup(table.activeTable(), table.numLogicalPages(), 3,
                       pool.deviceGenerationTable(), pool.numPages(),
                       static_cast<uint32_t>(PageKind::Kv), true) == phys);
    // Unmapped logical page fails closed even though the authority has an
    // extent for a different logical page.
    CHECK(deviceLookup(table.activeTable(), table.numLogicalPages(), 0,
                       pool.deviceGenerationTable(), pool.numPages(),
                       static_cast<uint32_t>(PageKind::Kv), true) == kInvalidPage);

    // 4) Compute mutates the HBM page; dirty is fail-closed until writeback.
    std::memset(pool.pagePtr(phys), 0xCC, 32);
    CHECK(pool.markDirty(phys));
    CHECK(!pool.retire(phys, nullptr));  // dirty cannot be dropped
    std::vector<uint8_t> scratch(kPageBytes, 0);
    CHECK(pool.beginSpill(phys, scratch.data(), kPageBytes));
    CHECK(pool.poll() == 1);
    CHECK(pool.retire(phys, nullptr));  // free retire (ready-to-reap path)
    CHECK(pool.poll() == 1);
    CHECK(pool.pageState(phys) == PageState::Free);

    // 5) Authority receives the writeback bytes + evict notification, then
    //    can serve them again from host/persistent backing.
    CHECK(auth->store(extent, scratch.data(), kPageBytes, &err));
    CHECK(auth->evict(extent, &err));
    CHECK(auth->load(extent, &err));
    CHECK(auth->pinHost(extent, &host_ptr, &host_bytes, &err));
    CHECK(static_cast<uint8_t *>(host_ptr)[0] == 0xCC);
    CHECK(auth->unpinHost(extent));

    // 6) Cleanup: handles do not leak HBM or backend events.
    table.shutdown();
    pool.shutdown();
    CHECK(be.live_bytes == 0 && be.events_live == 0);
}

int main() {
    testAuthorityContract();
    testHbmTierIntegration();
    if (g_fail == 0)
        std::printf("test_backing_store: OK (%d checks)\n", g_checks);
    else
        std::printf("test_backing_store: FAILED (%d of %d checks)\n", g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}