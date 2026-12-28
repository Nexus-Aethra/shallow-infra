// C++ layout parity checks: C++ core types vs the frozen C ABI / NexusDB
// authority ABI.  Compile-time static_asserts + a tiny runtime no-op test so
// the gate is visible in the test log.
#include "shallow_infra/memory/abi.h"
#include "shallow_infra/memory/c_api.h"
#include "shallow_infra/memory/nexusdb_vram_engine.h"
#include "shallow_infra/memory/page_types.hpp"
#include "shallow_infra/memory/segment_table.hpp"
#include "shallow_infra/memory/status.hpp"
#include "shallow_infra/memory/backend.hpp"
#include <cstdio>

using namespace si::memory;

static_assert(sizeof(si::memory::MemoryStatus) == sizeof(si_memory_status_t), "status size");
static_assert(static_cast<int32_t>(MemoryStatus::Ok) == SI_MEMORY_OK, "status Ok");
static_assert(static_cast<int32_t>(MemoryStatus::InvalidArgument) == SI_MEMORY_ERR_INVALID_ARGUMENT, "status IA");
static_assert(static_cast<int32_t>(MemoryStatus::Busy) == SI_MEMORY_ERR_BUSY, "status Busy");
static_assert(static_cast<int32_t>(MemoryStatus::Internal) == SI_MEMORY_ERR_INTERNAL, "status Internal");

static_assert(sizeof(si::memory::Pte) == sizeof(si_pte_t), "Pte size");
static_assert(sizeof(si::memory::Pte) == sizeof(si_vram_pte_t), "Pte vs NexusDB");
static_assert(offsetof(si::memory::Pte, phys_page) == offsetof(si_pte_t, phys_page), "Pte.phys");
static_assert(offsetof(si::memory::Pte, generation) == offsetof(si_pte_t, generation), "Pte.gen");
static_assert(offsetof(si::memory::Pte, flags) == offsetof(si_pte_t, flags), "Pte.flags");
static_assert(offsetof(si::memory::Pte, kind) == offsetof(si_pte_t, kind), "Pte.kind");

static_assert(static_cast<uint32_t>(PageKind::Kv) == SI_PAGE_KIND_KV, "kind Kv");
static_assert(static_cast<uint32_t>(PageKind::Indexer) == SI_PAGE_KIND_INDEXER, "kind Indexer");
static_assert(static_cast<uint32_t>(PageKind::Gdn) == SI_PAGE_KIND_GDN, "kind Gdn");
static_assert(static_cast<uint32_t>(PageKind::Ple) == SI_PAGE_KIND_PLE, "kind Ple");
static_assert(static_cast<uint32_t>(PageKind::Mtp) == SI_PAGE_KIND_MTP, "kind Mtp");
static_assert(kPteValid == SI_PTE_VALID && kPteDirty == SI_PTE_DIRTY &&
              kPteLoading == SI_PTE_LOADING && kPtePinned == SI_PTE_PINNED, "pte flags");
static_assert(static_cast<uint32_t>(PageKind::Kv) == SI_VRAM_PAGE_KIND_KV, "vs NexusDB kind");
static_assert(kPteValid == SI_VRAM_PTE_VALID && kPteDirty == SI_VRAM_PTE_DIRTY &&
              kPteLoading == SI_VRAM_PTE_LOADING && kPtePinned == SI_VRAM_PTE_PINNED,
              "vs NexusDB flags");

static_assert(sizeof(SegmentEntry) == sizeof(si_segment_entry_t), "SegmentEntry size");
static_assert(offsetof(SegmentEntry, slot) == offsetof(si_segment_entry_t, slot), "se.slot");
static_assert(offsetof(SegmentEntry, generation) == offsetof(si_segment_entry_t, generation), "se.gen");
static_assert(offsetof(SegmentEntry, flags) == offsetof(si_segment_entry_t, flags), "se.flags");
static_assert(offsetof(SegmentEntry, expert_id) == offsetof(si_segment_entry_t, expert_id), "se.expert");
static_assert(kSegValid == SI_SEG_VALID && kSegLoading == SI_SEG_LOADING &&
              kSegInUse == SI_SEG_IN_USE && kSegProtected == SI_SEG_PROTECTED, "seg flags");
static_assert(kInvalidPage == SI_MEMORY_INVALID_PAGE, "invalid page");
static_assert(kInvalidSlot == SI_MEMORY_INVALID_SLOT, "invalid slot");
static_assert(static_cast<uint32_t>(PageState::Free) == SI_PAGE_STATE_FREE &&
              static_cast<uint32_t>(PageState::Evicting) == SI_PAGE_STATE_EVICTING, "page states");

static_assert(sizeof(si_vram_page_key_t) == 16, "page key ABI");
static_assert(sizeof(si_vram_page_info_t) == 80, "page info 80B ABI");
static_assert(offsetof(si_vram_page_info_t, retiring) == 56, "page info retiring off");
static_assert(offsetof(si_vram_page_info_t, bytes) == 64, "page info bytes off");
static_assert(offsetof(si_vram_page_info_t, host_ram_ptr) == 72, "page info host_ram_ptr off");
static_assert(SI_VRAM_OK == 0 && SI_VRAM_ERR_BACKEND == 14 && SI_VRAM_ERR_STORE == 15 &&
              SI_VRAM_ERR_INTERNAL == 16 && SI_VRAM_ERR_BUSY == 9, "vram status codes");
static_assert(SI_VRAM_ERR_BUSY != SI_MEMORY_ERR_BUSY, "distinct status namespaces");
static_assert(sizeof(si_vram_pte_table_stats_t) == 64, "pte stats 64B ABI");
static_assert(sizeof(si_vram_config_t) == 88, "config 88B ABI");
static_assert(offsetof(si_vram_config_t, backend) == 40, "cfg backend off");
static_assert(offsetof(si_vram_config_t, store) == 48, "cfg store off");
static_assert(sizeof(si_vram_copy_req_t) == 24, "copy req ABI");
static_assert(sizeof(si_vram_backend_ops_t) == 64, "backend ops ABI");
static_assert(sizeof(si_vram_tier_placement_t) == 32, "tier placement ABI");
static_assert(sizeof(si_vram_object_desc_t) == 168, "object desc ABI");

int main() {
    // Probe the pure-C helpers from C++ too.
    si_pte_t p = si_make_pte(3, 7, SI_PAGE_KIND_KV, SI_PTE_VALID);
    if (p.phys_page != 3 || p.generation != 7) return 1;
    si_segment_entry_t e = si_make_segment_entry(2, 4, 9, SI_SEG_VALID);
    if (e.slot != 2 || e.expert_id != 9) return 2;
    std::printf("test_layout_cpp: OK (static_assert layout parity)\n");
    return 0;
}
