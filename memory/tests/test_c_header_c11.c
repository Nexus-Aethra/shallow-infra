/* Pure C11 compile check for the shallow-infra-memory public C headers.
 * Not linked/run: it only proves abi.h + c_api.h are valid C (no C++
 * constructs) and that the POD ABI structs can be initialized from C. */
#include "shallow_infra/memory/abi.h"
#include "shallow_infra/memory/c_api.h"

int si_memory_c_header_probe(void) {
    si_memory_instance_desc_t desc;
    si_memory_struct_header_t hdr;
    si_page_pool_config_t pcfg;
    si_page_table_config_t tcfg;
    si_page_key_t key;
    si_pte_t pte;
    si_page_info_t info;
    si_page_pool_stats_t pstats;
    si_page_table_stats_t tstats;
    si_memory_fill_header(&hdr, (uint32_t)sizeof(hdr));
    si_memory_fill_header(&desc.header, (uint32_t)sizeof(desc));
    desc.backend = 0;
    desc.page_backing_store = 0;
    si_memory_fill_header(&pcfg.header, (uint32_t)sizeof(pcfg));
    pcfg.num_pages = 4;
    pcfg.page_bytes = 4096;
    pcfg.alignment = 256;
    si_memory_fill_header(&tcfg.header, (uint32_t)sizeof(tcfg));
    tcfg.session_id = 0;
    tcfg.layer = 0;
    tcfg.kind = SI_PAGE_KIND_KV;
    tcfg.num_logical_pages = 8;
    key.session_id = 0;
    key.layer = 0;
    key.kind = SI_PAGE_KIND_KV;
    key.logical_page = 0;
    pte = si_make_pte(0, 1, SI_PAGE_KIND_KV, SI_PTE_VALID);
    info.phys = pte.phys_page;
    pstats.alloc_calls = 0;
    tstats.publish_count = 0;
    (void)key;
    (void)info;
    (void)pstats;
    (void)tstats;
    if (si_memory_abi_version() != ((uint32_t)SI_MEMORY_ABI_VERSION)) return 1;
    if (si_device_page_lookup(&pte, 1, 0, 0, 1, SI_PAGE_KIND_KV, 1) != 0) return 2;
    return 0;
}