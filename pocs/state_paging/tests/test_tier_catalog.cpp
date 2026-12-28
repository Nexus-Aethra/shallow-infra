// POC phase-1 prototype: ResidencyCatalog/ObjectDesc descriptors + HBM<->host
// RAM two-tier path (pageable RAM backing + small pinned staging ring).
//
// Demonstrates the boundary:
//   * NexusDB vram-engine side = ObjectDesc/catalog policy (this file only
//     exercises the descriptor contract and a CPU two-tier state machine);
//   * device adapter prototype = POC VramPagePool/DevicePageTable (HBM phys
//     pages, active PTE publish, generations, fences);
//   * host RAM tier = pageable backing (never mlocked as one block) + a small
//     bounded pinned staging ring for H2D/D2H bounce copies (ulimit -l ~8MiB).
// No NVMe hot path, no per-token scheduling, no model constants.
#include "si_state_paging/device_page_table.hpp"
#include "si_state_paging/vram_page_pool.hpp"
#include "shallow_infra/memory/residency_catalog.hpp"
#include "shallow_infra/memory/tier_store.hpp"
#include "mock_backend.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using si::memory::ObjectDesc;
using si::memory::ObjectClass;
using si::memory::MappingKind;
using si::memory::QuantLayout;
using si::memory::MemoryTier;
using si::memory::TierStoreQuota;
using si::memory::kDefaultStagingPinBudgetBytes;
using si::memory::tierBit;
using si::memory::defaultMappingKind;
using si::memory::defaultPolicy;
using si::memory::objectDescCoherent;
using si::memory::policyAllowsEviction;
using si::memory::policyNeedsPrefetch;
using si::memory::kPolicyPinned;
using si::memory::kPolicySegmentPrefetch;
using si::memory::kPolicyPageLru;
using si::memory::kPolicyUlaCacheLinked;
using si::memory::kPolicyHostMmapCached;
using si::memory::kPolicyPersistent;
using si::state_paging::DevicePageTable;
using si::state_paging::PageKey;
using si::state_paging::PageKind;
using si::state_paging::PagePoolConfig;
using si::state_paging::PageInfo;
using si::state_paging::PageState;
using si::state_paging::PageTableConfig;
using si::state_paging::Pte;
using si::state_paging::VramPagePool;
using si::state_paging::kInvalidPage;
using si::state_paging::kPteValid;
using si::state_paging::makePte;
using si::state_paging::test::MockBackend;

namespace {

int g_checks = 0;
int g_fail = 0;
void check(bool ok, const char * what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    }
}

ObjectDesc makeDesc(ObjectClass cls) {
    ObjectDesc d;
    d.object_class = cls;
    d.mapping_kind = defaultMappingKind(cls);
    d.policy = defaultPolicy(cls);
    d.alignment = 256;
    d.logical_bytes = 1u << 20;
    d.tier_mask = tierBit(MemoryTier::Hbm) | tierBit(MemoryTier::HostRam);
    if (cls == ObjectClass::RuntimeState) {
        d.session_id = 1;
        d.layer = 3;
        d.ulacache_group = 7;
        d.tier_mask |= tierBit(MemoryTier::Store);
        d.policy |= kPolicyPersistent;
    } else if (cls == ObjectClass::LookupTable) {
        d.ulacache_group = 9;
        d.policy = kPolicyHostMmapCached;  // not forced into HBM
        d.tier_mask = tierBit(MemoryTier::HostRam);
    } else if (cls == ObjectClass::ExpertParam) {
        d.expert = 5;
        d.quant = QuantLayout::Q4_K;
        d.element_bytes = 256;
    }
    return d;
}

void testCatalogDescriptors() {
    // 1) Non-expert params: ExtentMap + pinned, fixed resident region.
    ObjectDesc resident = makeDesc(ObjectClass::ModelParamResident);
    std::string err;
    check(resident.mapping_kind == MappingKind::ExtentMap, "resident -> ExtentMap");
    check(resident.policy == kPolicyPinned, "resident -> pinned");
    check(objectDescCoherent(resident, &err), "resident desc coherent");
    check(!policyAllowsEviction(resident.policy), "pinned never evicted");
    check(!policyNeedsPrefetch(resident.policy), "resident no prefetch");

    // 2) Experts: SegmentTable + segment prefetch, quant-aligned.
    ObjectDesc expert = makeDesc(ObjectClass::ExpertParam);
    check(expert.mapping_kind == MappingKind::SegmentTable, "expert -> SegmentTable");
    check(expert.policy == kPolicySegmentPrefetch, "expert -> segment prefetch");
    check(objectDescCoherent(expert, &err), "expert desc coherent");
    ObjectDesc bad_expert = expert;
    bad_expert.logical_bytes = 1000;  // not a multiple of element_bytes(256)
    check(!objectDescCoherent(bad_expert, &err), "expert quant alignment enforced");
    bad_expert = expert;
    bad_expert.mapping_kind = MappingKind::PageTable;
    check(!objectDescCoherent(bad_expert, &err), "expert cannot be PageTable");

    // 3) Runtime state: PageTable + page LRU + UlaCache link, HBM/RAM/Store.
    ObjectDesc state = makeDesc(ObjectClass::RuntimeState);
    check(state.mapping_kind == MappingKind::PageTable, "state -> PageTable");
    check((state.policy & kPolicyPageLru) != 0, "state -> page LRU");
    check((state.policy & kPolicyUlaCacheLinked) != 0, "state -> UlaCache linked");
    check(state.tier_mask == (tierBit(MemoryTier::Hbm) | tierBit(MemoryTier::HostRam) |
                              tierBit(MemoryTier::Store)),
          "state -> three tiers");
    check(objectDescCoherent(state, &err), "state desc coherent");
    check(policyAllowsEviction(state.policy), "state evictable");
    check(policyNeedsPrefetch(state.policy), "state prefetch/lru");
    ObjectDesc bad_state = state;
    bad_state.ulacache_group = 0;
    check(!objectDescCoherent(bad_state, &err), "UlaCache link needs group id");
    bad_state = state;
    bad_state.mapping_kind = MappingKind::SegmentTable;
    check(!objectDescCoherent(bad_state, &err), "state cannot be SegmentTable");
    ObjectDesc store_wo_persist = state;
    store_wo_persist.policy &= ~kPolicyPersistent;
    check(!objectDescCoherent(store_wo_persist, &err),
          "Store tier requires persistent policy");

    // 4) Lookup table (PLE): HostMmap/page cache, not forced into HBM.
    ObjectDesc lookup = makeDesc(ObjectClass::LookupTable);
    check(lookup.mapping_kind == MappingKind::HostMmap, "PLE -> HostMmap");
    check((lookup.policy & kPolicyHostMmapCached) != 0, "PLE -> host mmap cached");
    check((lookup.tier_mask & tierBit(MemoryTier::Hbm)) == 0, "PLE not forced to HBM");
    check(objectDescCoherent(lookup, &err), "PLE desc coherent");
    ObjectDesc bad_lookup = lookup;
    bad_lookup.policy |= kPolicyPinned;
    check(!objectDescCoherent(bad_lookup, &err), "PLE pinned HBM incoherent");
}

void testPinnedStagingBudget() {
    // ulimit -l is about 8 MiB on the target host: the large host RAM backing
    // is pageable (not mlocked); only a small staging ring is pinned.
    const size_t memlock_limit = 8u << 20;
    const size_t staging_budget = kDefaultStagingPinBudgetBytes;
    check(staging_budget <= memlock_limit, "staging budget under 8MiB memlock");
    const size_t slot_bytes = 64 * 1024;
    const size_t slots = staging_budget / slot_bytes;
    check(slots == 64, "4MiB ring / 64KiB slots = 64 slots");
    const size_t page_bytes = 4096;
    // A 4 GiB pageable RAM tier needs 1M pages; pinned = 4MiB << 4GiB.
    const size_t ram_bytes = 4ull << 30;
    check(staging_budget * 64 < ram_bytes, "pinned ring is tiny vs pageable RAM");
    check(ram_bytes / page_bytes == (1u << 20), "pageable RAM page count");
    TierStoreQuota q;
    check(q.pinned_staging_bytes == staging_budget, "default quota staging");
}

void testHbmRamTwoTierPath() {
    MockBackend be;
    be.delay_events = true;
    const uint32_t page_size = 4096;
    VramPagePool pool;
    PagePoolConfig pcfg;
    pcfg.num_pages = 3;
    pcfg.page_bytes = page_size;
    pcfg.alignment = 256;
    check(pool.init(pcfg, &be, nullptr, nullptr), "pool init");
    DevicePageTable table;
    PageTableConfig tcfg;
    tcfg.session_id = 1;
    tcfg.layer = 3;
    tcfg.kind = PageKind::Kv;
    tcfg.num_logical_pages = 6;
    check(table.init(tcfg, &be, nullptr, nullptr), "table init");

    // vram-engine host RAM tier (pageable) + small pinned staging ring.
    std::vector<uint8_t> ram(3 * page_size, 0);
    std::vector<uint8_t> ring(page_size, 0);  // staging slot (pinned in prod)
    for (size_t i = 0; i < page_size; ++i) ram[i] = static_cast<uint8_t>(i * 13 + 7);

    PageKey key;
    key.session_id = 1;
    key.layer = 3;
    key.kind = PageKind::Kv;
    key.logical_page = 2;

    // 1) HBM<-RAM promote: RAM page -> staging ring -> H2D into HBM page.
    const uint32_t phys = pool.allocPage(key);
    check(phys < 3, "alloc hbm page");
    std::memcpy(ring.data(), ram.data(), page_size);
    check(pool.beginLoad(phys, ring.data(), page_size), "beginLoad from staging");
    be.completeAll();
    check(pool.poll() == 1, "load completed at boundary");
    check(pool.pageState(phys) == PageState::Ready, "hbm page ready");

    // 2) Publish active PTE snapshot (device PTE layer).
    PageInfo pinfo;
    check(pool.pageInfo(phys, &pinfo), "page info");
    check(table.beginUpdate(), "beginUpdate");
    check(table.setPte(2, makePte(phys, pinfo.generation,
                                  static_cast<uint32_t>(PageKind::Kv), kPteValid)),
          "setPte");
    check(table.publishAsync(nullptr), "publishAsync");
    be.completeAll();
    check(table.poll(), "upload poll");
    check(table.commitGeneration(nullptr), "commitGeneration");
    check(table.activeGeneration() == 1, "generation 1");
    check(deviceLookup(table.activeTable(), table.numLogicalPages(), 2,
                       pool.deviceGenerationTable(), pool.numPages(),
                       static_cast<uint32_t>(PageKind::Kv), true) == phys,
          "lookup resolves phys");

    // 3) Compute mutates HBM page -> dirty; demote HBM->RAM needs spill.
    std::memset(pool.pagePtr(phys), 0xA5, 128);
    check(pool.markDirty(phys), "markDirty");
    // POC prototype allows explicit writeback path; production memory core
    // tightens this further (dirty retire/evict is fail-closed).
    check(pool.beginSpill(phys, ring.data(), page_size), "beginSpill to staging");
    check(pool.poll() == 0, "spill pending");
    be.completeAll();
    check(pool.poll() == 1, "spill completed");
    std::memcpy(ram.data(), ring.data(), page_size);  // staging -> pageable RAM
    check(ram[0] == 0xA5, "RAM tier received writeback");

    // 4) Demote/evict HBM copy behind fence; HBM page returns FREE.
    void * fence = be.event_create(true);
    check(pool.retire(phys, fence), "retire behind fence");
    check(pool.pageState(phys) == PageState::Evicting, "evicting state");
    check(pool.poll() == 0, "fence pending keeps page protected");
    check(be.event_sync(fence), "fence ready");
    check(pool.poll() == 1, "reap after fence");
    check(pool.pageState(phys) == PageState::Free, "hbm page free");

    // 5) Reload from RAM tier into a recycled HBM page: generation bumps, and
    //    a stale PTE published with the old generation fails closed.
    std::memcpy(ring.data(), ram.data(), page_size);
    const uint32_t phys2 = pool.allocPage(key);
    check(phys2 == phys, "reused hbm page");
    PageInfo info2;
    check(pool.pageInfo(phys2, &info2) && info2.generation == pinfo.generation + 1,
          "generation bumped on reuse");
    check(deviceLookup(table.activeTable(), table.numLogicalPages(), 2,
                       pool.deviceGenerationTable(), pool.numPages(),
                       static_cast<uint32_t>(PageKind::Kv), true) == kInvalidPage,
          "old PTE stale -> fail-closed kInvalidPage");
    check(pool.beginLoad(phys2, ring.data(), page_size), "reload from RAM");
    be.completeAll();
    check(pool.poll() == 1, "reload completed");
    check(pool.pageState(phys2) == PageState::Ready, "hbm ready again");
    // Re-publish with the new generation.
    check(table.beginUpdate(), "beginUpdate gen2");
    check(table.setPte(2, makePte(phys2, info2.generation,
                                  static_cast<uint32_t>(PageKind::Kv), kPteValid)),
          "setPte gen2");
    check(table.publishAsync(nullptr), "publish gen2");
    be.completeAll();
    check(table.poll(), "poll gen2");
    check(table.commitGeneration(nullptr), "commit gen2");
    check(deviceLookup(table.activeTable(), table.numLogicalPages(), 2,
                       pool.deviceGenerationTable(), pool.numPages(),
                       static_cast<uint32_t>(PageKind::Kv), true) == phys2,
          "lookup resolves new generation");
    std::memcmp(pool.pagePtr(phys2), ram.data(), 128);
    check(std::memcmp(pool.pagePtr(phys2), ram.data(), 128) == 0,
          "reloaded content matches RAM tier");
    check(be.event_destroy(fence), "destroy fence");

    table.shutdown();
    pool.shutdown();
    check(be.live_bytes == 0 && be.events_live == 0, "no backend leaks");
}

}  // namespace

int main() {
    testCatalogDescriptors();
    testPinnedStagingBudget();
    testHbmRamTwoTierPath();
    if (g_fail == 0)
        std::printf("test_tier_catalog: OK (%d checks)\n", g_checks);
    else
        std::printf("test_tier_catalog: FAILED (%d of %d checks)\n", g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}