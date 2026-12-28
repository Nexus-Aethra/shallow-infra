/* Pure C11 compile check for the shallow-infra-memory public C headers and the
 * vendored NexusDB vram-engine C ABI header (single authority).  Not linked:
 * proves the headers are valid C (no C++ constructs), POD layouts are usable
 * from C, and the frozen ABI layouts / cross-ABI enum values agree via
 * _Static_assert (compile-time gate). */
#include "shallow_infra/memory/abi.h"
#include "shallow_infra/memory/c_api.h"
#include "shallow_infra/memory/backend_driver_api.h"
_Static_assert(sizeof(si_backend_driver_api_t) == 232, "driver api ABI size");
_Static_assert(SI_BACKEND_DRIVER_ABI_VERSION == 1u, "driver ABI version");
#include "shallow_infra/memory/nexusdb_vram_engine.h"

#include <stddef.h>

/* ---- shallow-infra-memory ABI header layout ----------------------------- */
_Static_assert(sizeof(si_memory_struct_header_t) == 8, "header 8B");
_Static_assert(sizeof(si_memory_instance_desc_t) == 24, "instance desc 24B");
_Static_assert(offsetof(si_memory_instance_desc_t, backend_ops) == 8, "ops offset");
_Static_assert(offsetof(si_memory_instance_desc_t, hbm_budget_bytes) == 16, "budget offset");
_Static_assert(SI_MEMORY_ABI_MAJOR == 0 && SI_MEMORY_ABI_MINOR == 1, "ABI 0.1");
_Static_assert(SI_MEMORY_ERR_BUSY == 12 && SI_MEMORY_ERR_INTERNAL == 13, "status values");

/* page pool / table / segment POD layouts */
_Static_assert(sizeof(si_page_pool_config_t) == 24, "page pool cfg 24B");
_Static_assert(offsetof(si_page_pool_config_t, page_bytes) == 16, "page_bytes off");
_Static_assert(sizeof(si_page_info_t) == 24, "page info 24B");
_Static_assert(sizeof(si_page_table_config_t) == 24, "page table cfg 24B");
_Static_assert(sizeof(si_segment_pool_config_t) == 24, "seg pool cfg 24B");
_Static_assert(sizeof(si_segment_slot_info_t) == 32, "seg slot info 32B");
_Static_assert(sizeof(si_segment_table_config_t) == 16, "seg table cfg 16B");
_Static_assert(sizeof(si_pte_t) == 16, "si_pte_t 16B");
_Static_assert(sizeof(si_segment_entry_t) == 16, "si_segment_entry_t 16B");
_Static_assert(offsetof(si_pte_t, kind) == 12, "pte.kind off 12");
_Static_assert(offsetof(si_segment_entry_t, expert_id) == 12, "seg.expert_id off 12");

/* ---- cross-ABI agreement with NexusDB vram-engine (single authority) ---- */
_Static_assert(sizeof(si_pte_t) == sizeof(si_vram_pte_t), "PTE size parity");
_Static_assert(offsetof(si_pte_t, phys_page) == offsetof(si_vram_pte_t, phys_page), "phys off");
_Static_assert(offsetof(si_pte_t, generation) == offsetof(si_vram_pte_t, generation), "gen off");
_Static_assert(offsetof(si_pte_t, flags) == offsetof(si_vram_pte_t, flags), "flags off");
_Static_assert(offsetof(si_pte_t, kind) == offsetof(si_vram_pte_t, kind), "kind off");
_Static_assert(SI_PAGE_KIND_KV == SI_VRAM_PAGE_KIND_KV, "KV kind");
_Static_assert(SI_PAGE_KIND_INDEXER == SI_VRAM_PAGE_KIND_INDEXER, "INDEXER kind");
_Static_assert(SI_PAGE_KIND_GDN == SI_VRAM_PAGE_KIND_GDN, "GDN kind");
_Static_assert(SI_PAGE_KIND_PLE == SI_VRAM_PAGE_KIND_PLE, "PLE kind");
_Static_assert(SI_PAGE_KIND_MTP == SI_VRAM_PAGE_KIND_MTP, "MTP kind");
_Static_assert(SI_PTE_VALID == SI_VRAM_PTE_VALID, "VALID flag");
_Static_assert(SI_PTE_DIRTY == SI_VRAM_PTE_DIRTY, "DIRTY flag");
_Static_assert(SI_PTE_LOADING == SI_VRAM_PTE_LOADING, "LOADING flag");
_Static_assert(SI_PTE_PINNED == SI_VRAM_PTE_PINNED, "PINNED flag");

/* tier numbers in the authority ABI */
_Static_assert(SI_VRAM_TIER_HBM == 0u, "tier HBM");
_Static_assert(SI_VRAM_TIER_HOST_RAM == 1u, "tier HostRam");
_Static_assert(SI_VRAM_TIER_STORE == 2u, "tier Store");

/* NexusDB status-code namespace is distinct from si_memory_status_t */
_Static_assert(SI_VRAM_OK == 0, "vram OK");
_Static_assert(SI_VRAM_ERR_INVALID_ARGUMENT == 1, "vram IA");
_Static_assert(SI_VRAM_ERR_BACKEND == 14 && SI_VRAM_ERR_STORE == 15 &&
               SI_VRAM_ERR_INTERNAL == 16, "vram backend/store/internal");
_Static_assert(SI_VRAM_ERR_BUSY == 9 && SI_MEMORY_ERR_BUSY == 12,
               "namespaces differ: never pass raw status across the boundary");

/* NexusDB si_vram_page_info_t is 80 bytes with retiring at offset 56 */
_Static_assert(sizeof(si_vram_page_key_t) == 16, "page key 16B");
_Static_assert(sizeof(si_vram_page_info_t) == 80, "page info 80B");
_Static_assert(offsetof(si_vram_page_info_t, key) == 0, "pi.key");
_Static_assert(offsetof(si_vram_page_info_t, page_id) == 16, "pi.page_id");
_Static_assert(offsetof(si_vram_page_info_t, tier) == 24, "pi.tier");
_Static_assert(offsetof(si_vram_page_info_t, resident) == 28, "pi.resident");
_Static_assert(offsetof(si_vram_page_info_t, generation) == 32, "pi.generation");
_Static_assert(offsetof(si_vram_page_info_t, hbm_generation) == 36, "pi.hbm_gen");
_Static_assert(offsetof(si_vram_page_info_t, hbm_phys) == 40, "pi.hbm_phys");
_Static_assert(offsetof(si_vram_page_info_t, dirty) == 44, "pi.dirty");
_Static_assert(offsetof(si_vram_page_info_t, pinned) == 48, "pi.pinned");
_Static_assert(offsetof(si_vram_page_info_t, leased) == 52, "pi.leased");
_Static_assert(offsetof(si_vram_page_info_t, retiring) == 56, "pi.retiring");
_Static_assert(offsetof(si_vram_page_info_t, bytes) == 64, "pi.bytes");
_Static_assert(offsetof(si_vram_page_info_t, host_ram_ptr) == 72, "pi.host_ram_ptr");
_Static_assert(sizeof(si_vram_pte_table_stats_t) == 64, "pte stats 64B");
_Static_assert(sizeof(si_vram_config_t) == 88, "config 88B");
_Static_assert(offsetof(si_vram_config_t, backend) == 40, "cfg.backend off");
_Static_assert(offsetof(si_vram_config_t, store) == 48, "cfg.store off");

/* NexusDB vtable + copy req + tier placement / object desc layout frozen */
_Static_assert(sizeof(si_vram_copy_req_t) == 24, "copy req 24B");
_Static_assert(offsetof(si_vram_copy_req_t, bytes) == 16, "copy req bytes off");
_Static_assert(sizeof(si_vram_backend_ops_t) == 64, "backend ops 64B");
_Static_assert(offsetof(si_vram_backend_ops_t, user_data) == 8, "user_data off");
_Static_assert(offsetof(si_vram_backend_ops_t, allocate) == 16, "allocate off");
_Static_assert(offsetof(si_vram_backend_ops_t, poll_fence) == 56, "poll_fence off");
_Static_assert(sizeof(si_vram_tier_placement_t) == 32, "tier placement 32B");
_Static_assert(offsetof(si_vram_tier_placement_t, tier) == 0, "tp.tier");
_Static_assert(offsetof(si_vram_tier_placement_t, slot) == 8, "tp.slot");
_Static_assert(offsetof(si_vram_tier_placement_t, offset) == 16, "tp.offset");
_Static_assert(offsetof(si_vram_tier_placement_t, bytes) == 24, "tp.bytes");
_Static_assert(sizeof(si_vram_object_desc_t) == 168, "object desc 168B");
_Static_assert(offsetof(si_vram_object_desc_t, object_id) == 0, "od.object_id");
_Static_assert(offsetof(si_vram_object_desc_t, session_id) == 8, "od.session");
_Static_assert(offsetof(si_vram_object_desc_t, layer) == 12, "od.layer");
_Static_assert(offsetof(si_vram_object_desc_t, expert) == 16, "od.expert");
_Static_assert(offsetof(si_vram_object_desc_t, object_class) == 18, "od.class");
_Static_assert(offsetof(si_vram_object_desc_t, mapping_kind) == 24, "od.mapping");
_Static_assert(offsetof(si_vram_object_desc_t, alignment) == 28, "od.align");
_Static_assert(offsetof(si_vram_object_desc_t, element_bytes) == 32, "od.elem");
_Static_assert(offsetof(si_vram_object_desc_t, logical_bytes) == 40, "od.logical");
_Static_assert(offsetof(si_vram_object_desc_t, ulacache_group) == 56, "od.ula");
_Static_assert(offsetof(si_vram_object_desc_t, tier_mask) == 64, "od.mask");
_Static_assert(offsetof(si_vram_object_desc_t, hbm) == 72, "od.hbm");
_Static_assert(offsetof(si_vram_object_desc_t, host_ram) == 104, "od.host_ram");
_Static_assert(offsetof(si_vram_object_desc_t, store) == 136, "od.store");

int si_memory_c_header_probe(void) {
    si_memory_instance_desc_t desc;
    si_memory_backend_ops_t ops;
    si_page_pool_config_t pcfg;
    si_page_table_config_t tcfg;
    si_page_info_t info;
    si_page_pool_stats_t pstats;
    si_page_table_stats_t tstats;
    si_segment_pool_config_t scfg;
    si_segment_table_config_t stcfg;
    si_segment_slot_info_t sinfo;
    si_vram_backend_ops_t vops;
    si_vram_tier_placement_t tp;
    si_pte_t pte;
    si_segment_entry_t se;

    si_memory_fill_header(&desc.header, (uint32_t)sizeof(desc));
    desc.backend_ops = &ops;
    desc.hbm_budget_bytes = 0;
    si_memory_fill_header(&ops.header, (uint32_t)sizeof(ops));
    ops.user_data = 0;
    si_memory_fill_header(&pcfg.header, (uint32_t)sizeof(pcfg));
    pcfg.num_pages = 4;
    pcfg.page_bytes = 4096;
    pcfg.alignment = 256;
    si_memory_fill_header(&tcfg.header, (uint32_t)sizeof(tcfg));
    tcfg.session_id = 0;
    tcfg.layer = 0;
    tcfg.kind = SI_PAGE_KIND_KV;
    tcfg.num_logical_pages = 8;
    si_memory_fill_header(&scfg.header, (uint32_t)sizeof(scfg));
    scfg.num_slots = 4;
    scfg.slot_bytes = 512;
    scfg.alignment = 256;
    si_memory_fill_header(&stcfg.header, (uint32_t)sizeof(stcfg));
    stcfg.layer = 0;
    stcfg.num_experts = 8;
    pte = si_make_pte(0, 1, SI_PAGE_KIND_KV, SI_PTE_VALID);
    se = si_make_segment_entry(0, 1, 0, SI_SEG_VALID);
    info.phys = pte.phys_page;
    sinfo.slot = se.slot;
    pstats.alloc_calls = 0;
    tstats.publish_count = 0;
    vops.abi_version = SI_VRAM_BACKEND_ABI_VERSION;
    tp.tier = SI_VRAM_TIER_HBM;
    (void)desc;
    (void)ops;
    (void)info;
    (void)sinfo;
    (void)pstats;
    (void)tstats;
    (void)vops;
    (void)tp;
    if (si_memory_abi_version() != ((uint32_t)SI_MEMORY_ABI_VERSION)) return 1;
    if (si_device_page_lookup(&pte, 1, 0, 0, 1, SI_PAGE_KIND_KV, 1) != 0) return 2;
    if (si_device_segment_lookup(&se, 1, 0, 0, 1) != 0u) return 3;
    return 0;
}
