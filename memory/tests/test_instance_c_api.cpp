// CPU/mock tests for the frozen C ABI v0: version helpers, struct header
// validation, single-instance ownership contract, VramPagePool /
// DevicePageTable handles and pure device lookup helpers.
#include "shallow_infra/memory/abi.h"
#include "shallow_infra/memory/c_api.h"

#include "mock_backend.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using si::memory::test::MockBackend;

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

static bool statusIs(si_memory_status_t got, si_memory_status_t want) {
    return got == want;
}

static si_page_key_t keyOf(uint32_t session, uint32_t layer, uint32_t kind,
                           uint32_t page) {
    si_page_key_t k;
    k.session_id = session;
    k.layer = layer;
    k.kind = kind;
    k.logical_page = page;
    return k;
}

int main() {
    // ---- version / helpers -------------------------------------------------
    CHECK(si_memory_abi_version() == SI_MEMORY_ABI_VERSION);
    CHECK((si_memory_abi_version() >> 16) == SI_MEMORY_ABI_MAJOR);
    CHECK(std::strcmp(si_memory_abi_version_string(), SI_MEMORY_ABI_VERSION_STRING) == 0);
    CHECK(std::strstr(si_memory_library_version(), "abi0") != nullptr);
    CHECK(std::strcmp(si_memory_status_string(SI_MEMORY_OK), "OK") == 0);
    CHECK(std::strcmp(si_memory_status_string(SI_MEMORY_ERR_BUSY), "BUSY") == 0);
    si_memory_struct_header_t hdr{};
    si_memory_fill_header(&hdr, sizeof(hdr));
    CHECK(hdr.struct_size == sizeof(hdr) && hdr.abi_version == SI_MEMORY_ABI_VERSION);

    // ---- no instance -------------------------------------------------------
    si_memory_instance_t * inst = nullptr;
    CHECK(statusIs(si_memory_instance_get(&inst), SI_MEMORY_ERR_NO_INSTANCE));
    CHECK(inst == nullptr);
    CHECK(statusIs(si_memory_instance_destroy(nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT));

    // ---- create / singleton / header validation ----------------------------
    MockBackend be;
    si_memory_instance_desc_t desc{};
    si_memory_fill_header(&desc.header, sizeof(desc));
    desc.backend = &be;
    CHECK(statusIs(si_memory_instance_create(nullptr, &inst), SI_MEMORY_ERR_INVALID_ARGUMENT));
    CHECK(statusIs(si_memory_instance_create(&desc, nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT));
    si_memory_instance_desc_t bad_ver = desc;
    bad_ver.header.abi_version = ((SI_MEMORY_ABI_MAJOR + 1u) << 16);
    CHECK(statusIs(si_memory_instance_create(&bad_ver, &inst),
                   SI_MEMORY_ERR_UNSUPPORTED_VERSION));
    bad_ver = desc;
    bad_ver.header.struct_size = sizeof(si_memory_struct_header_t);
    CHECK(statusIs(si_memory_instance_create(&bad_ver, &inst),
                   SI_MEMORY_ERR_INVALID_ARGUMENT));
    si_memory_instance_desc_t no_backend = desc;
    no_backend.backend = nullptr;
    CHECK(statusIs(si_memory_instance_create(&no_backend, &inst),
                   SI_MEMORY_ERR_INVALID_ARGUMENT));
    CHECK(statusIs(si_memory_instance_create(&desc, &inst), SI_MEMORY_OK));
    CHECK(inst != nullptr);
    si_memory_instance_t * inst2 = nullptr;
    CHECK(statusIs(si_memory_instance_create(&desc, &inst2), SI_MEMORY_ERR_ALREADY_EXISTS));
    CHECK(inst2 == nullptr);
    CHECK(statusIs(si_memory_instance_get(&inst2), SI_MEMORY_OK));
    CHECK(inst2 == inst);

    uint32_t handles = 99;
    CHECK(statusIs(si_memory_instance_live_handles(inst, &handles), SI_MEMORY_OK));
    CHECK(handles == 0);

    // ---- page pool handle ---------------------------------------------------
    si_page_pool_config_t pcfg{};
    si_memory_fill_header(&pcfg.header, sizeof(pcfg));
    pcfg.num_pages = 2;
    pcfg.page_bytes = 4096;
    pcfg.alignment = 256;
    si_page_pool_t * pool = nullptr;
    CHECK(statusIs(si_page_pool_create(nullptr, &pcfg, &pool), SI_MEMORY_ERR_NO_INSTANCE));
    CHECK(statusIs(si_page_pool_create(inst, &pcfg, &pool), SI_MEMORY_OK));
    CHECK(pool != nullptr);
    CHECK(statusIs(si_memory_instance_live_handles(inst, &handles), SI_MEMORY_OK));
    CHECK(handles == 1);

    // Header validation on pool create (use a second instance? current one
    // exists, so validate via bad header on live instance).
    si_page_pool_config_t bad_hdr = pcfg;
    bad_hdr.header.abi_version = ((SI_MEMORY_ABI_MAJOR + 1u) << 16);
    si_page_pool_t * bad_pool = nullptr;
    CHECK(statusIs(si_page_pool_create(inst, &bad_hdr, &bad_pool),
                   SI_MEMORY_ERR_UNSUPPORTED_VERSION));
    bad_hdr = pcfg;
    bad_hdr.header.struct_size = sizeof(si_memory_struct_header_t);
    CHECK(statusIs(si_page_pool_create(inst, &bad_hdr, &bad_pool),
                   SI_MEMORY_ERR_INVALID_ARGUMENT));
    CHECK(bad_pool == nullptr);

    si_page_key_t key = keyOf(1, 2, SI_PAGE_KIND_KV, 5);
    uint32_t phys = 0;
    si_evicted_page_t evicted{};
    CHECK(statusIs(si_page_pool_alloc(pool, &key, &phys, &evicted), SI_MEMORY_OK));
    CHECK(phys < 2);
    CHECK(statusIs(si_page_pool_alloc(nullptr, &key, &phys, &evicted),
                   SI_MEMORY_ERR_INVALID_ARGUMENT));
    CHECK(statusIs(si_page_pool_acquire(pool, 99), SI_MEMORY_ERR_OUT_OF_RANGE));

    uint32_t found = 0;
    uint32_t found_phys = 0;
    CHECK(statusIs(si_page_pool_find_page(pool, &key, &found_phys, &found), SI_MEMORY_OK));
    CHECK(found == 1 && found_phys == phys);

    si_page_info_t info{};
    CHECK(statusIs(si_page_pool_page_info(pool, phys, &info), SI_MEMORY_OK));
    CHECK(info.phys == phys && info.state == SI_PAGE_STATE_RESERVED);
    CHECK(info.key.logical_page == 5 && info.key.kind == SI_PAGE_KIND_KV);
    const uint32_t gen0 = info.generation;
    CHECK(gen0 == 1);

    std::vector<uint8_t> src(4096, 0x3C);
    CHECK(statusIs(si_page_pool_begin_load(pool, phys, src.data(), 4096), SI_MEMORY_OK));
    uint32_t in_flight = 0;
    CHECK(statusIs(si_page_pool_in_flight_copies(pool, &in_flight), SI_MEMORY_OK));
    CHECK(in_flight == 1);
    uint64_t transitions = 0;
    CHECK(statusIs(si_page_pool_poll(pool, &transitions), SI_MEMORY_OK));
    CHECK(transitions == 1);
    CHECK(statusIs(si_page_pool_page_state(pool, phys, &info.state), SI_MEMORY_OK));
    CHECK(info.state == SI_PAGE_STATE_READY);

    // Hot-path direct pointers.
    void * base_ptr = nullptr;
    CHECK(statusIs(si_page_pool_device_base(pool, &base_ptr), SI_MEMORY_OK));
    CHECK(base_ptr != nullptr);
    const uint32_t * gen_table = nullptr;
    CHECK(statusIs(si_page_pool_generation_table(pool, &gen_table), SI_MEMORY_OK));
    CHECK(gen_table != nullptr && gen_table[phys] == gen0);
    CHECK(std::memcmp(static_cast<uint8_t *>(base_ptr) + phys * 4096, src.data(), 64) == 0);

    // Dirty fail-closed through C ABI: retire rejected, spill -> poll -> retire.
    CHECK(statusIs(si_page_pool_mark_dirty(pool, phys), SI_MEMORY_OK));
    CHECK(statusIs(si_page_pool_retire(pool, phys, nullptr), SI_MEMORY_ERR_BAD_STATE));
    std::vector<uint8_t> dst(4096, 0);
    CHECK(statusIs(si_page_pool_begin_spill(pool, phys, dst.data(), 4096), SI_MEMORY_OK));
    CHECK(statusIs(si_page_pool_poll(pool, &transitions), SI_MEMORY_OK));
    CHECK(transitions == 1);
    CHECK(statusIs(si_page_pool_retire(pool, phys, nullptr), SI_MEMORY_OK));
    CHECK(statusIs(si_page_pool_poll(pool, &transitions), SI_MEMORY_OK));
    CHECK(statusIs(si_page_pool_page_state(pool, phys, &info.state), SI_MEMORY_OK));
    CHECK(info.state == SI_PAGE_STATE_FREE);

    si_page_pool_stats_t pstats{};
    CHECK(statusIs(si_page_pool_stats(pool, &pstats), SI_MEMORY_OK));
    CHECK(pstats.alloc_calls == 1);
    CHECK(pstats.dirty_retire_rejected == 1);
    CHECK(pstats.spill_calls == 1 && pstats.retire_calls == 1);
    CHECK(pstats.generation_bumps == 1);

    // ---- page table handle --------------------------------------------------
    si_page_table_config_t tcfg{};
    si_memory_fill_header(&tcfg.header, sizeof(tcfg));
    tcfg.session_id = 1;
    tcfg.layer = 2;
    tcfg.kind = SI_PAGE_KIND_KV;
    tcfg.num_logical_pages = 4;
    si_page_table_t * table = nullptr;
    CHECK(statusIs(si_page_table_create(inst, &tcfg, &table), SI_MEMORY_OK));
    CHECK(statusIs(si_memory_instance_live_handles(inst, &handles), SI_MEMORY_OK));
    CHECK(handles == 2);

    uint32_t gen = 99;
    CHECK(statusIs(si_page_table_active_generation(table, &gen), SI_MEMORY_OK));
    CHECK(gen == 0);
    const si_pte_t * active = nullptr;
    CHECK(statusIs(si_page_table_active_table(table, &active), SI_MEMORY_OK));
    CHECK(active != nullptr);
    CHECK(si_device_page_lookup(active, 4, 0, gen_table, 2, SI_PAGE_KIND_KV, 1) ==
          SI_MEMORY_INVALID_PAGE);

    CHECK(statusIs(si_page_table_begin_update(table), SI_MEMORY_OK));
    si_pte_t pte = si_make_pte(phys, gen0, SI_PAGE_KIND_KV, SI_PTE_VALID);
    CHECK(statusIs(si_page_table_set_pte(table, 2, &pte), SI_MEMORY_OK));
    CHECK(statusIs(si_page_table_set_pte(table, 99, &pte), SI_MEMORY_ERR_OUT_OF_RANGE));
    CHECK(statusIs(si_page_table_clear_pte(table, 3), SI_MEMORY_OK));
    si_memory_event_t ev = nullptr;
    CHECK(statusIs(si_page_table_publish_async(table, &ev), SI_MEMORY_OK));
    CHECK(ev != nullptr);
    // Mock immediate events: upload already ready, commit succeeds with no fence.
    CHECK(statusIs(si_page_table_commit_generation(table, nullptr), SI_MEMORY_OK));
    CHECK(statusIs(si_page_table_active_generation(table, &gen), SI_MEMORY_OK));
    CHECK(gen == 1);
    CHECK(statusIs(si_page_table_active_table(table, &active), SI_MEMORY_OK));
    CHECK(si_device_page_lookup(active, 4, 2, gen_table, 2, SI_PAGE_KIND_KV, 1) == phys);
    CHECK(si_device_page_lookup(active, 4, 2, gen_table, 2, SI_PAGE_KIND_GDN, 1) ==
          SI_MEMORY_INVALID_PAGE);
    CHECK(si_device_page_lookup(active, 4, 0, gen_table, 2, SI_PAGE_KIND_KV, 1) ==
          SI_MEMORY_INVALID_PAGE);
    uint32_t stale_gen[2] = {gen0 + 5, 1};
    CHECK(si_device_page_lookup(active, 4, 2, stale_gen, 2, SI_PAGE_KIND_KV, 1) ==
          SI_MEMORY_INVALID_PAGE);

    si_page_table_stats_t tstats{};
    CHECK(statusIs(si_page_table_stats(table, &tstats), SI_MEMORY_OK));
    CHECK(tstats.publish_count == 1 && tstats.commit_count == 1);
    uint32_t buf_idx = 99;
    CHECK(statusIs(si_page_table_active_buffer_index(table, &buf_idx), SI_MEMORY_OK));
    CHECK(buf_idx == 1);
    const si_pte_t * dev0 = nullptr;
    CHECK(statusIs(si_page_table_device_buffer(table, 0, &dev0), SI_MEMORY_OK));
    CHECK(dev0 != nullptr && dev0 != active);

    // ---- destroy order: instance BUSY while handles live -------------------
    CHECK(statusIs(si_memory_instance_destroy(inst), SI_MEMORY_ERR_BUSY));
    CHECK(statusIs(si_page_table_destroy(table), SI_MEMORY_OK));
    CHECK(statusIs(si_page_table_destroy(table), SI_MEMORY_ERR_INVALID_ARGUMENT));
    CHECK(statusIs(si_page_pool_destroy(pool), SI_MEMORY_OK));
    CHECK(statusIs(si_page_pool_destroy(pool), SI_MEMORY_ERR_INVALID_ARGUMENT));
    CHECK(statusIs(si_memory_instance_live_handles(inst, &handles), SI_MEMORY_OK));
    CHECK(handles == 0);
    CHECK(statusIs(si_memory_instance_destroy(inst), SI_MEMORY_OK));
    CHECK(statusIs(si_memory_instance_get(&inst2), SI_MEMORY_ERR_NO_INSTANCE));
    CHECK(statusIs(si_memory_instance_destroy(inst), SI_MEMORY_ERR_NO_INSTANCE));
    CHECK(be.live_bytes == 0 && be.events_live == 0);

    // ---- second lifecycle after destroy works ------------------------------
    desc.backend = &be;
    CHECK(statusIs(si_memory_instance_create(&desc, &inst), SI_MEMORY_OK));
    CHECK(statusIs(si_page_pool_create(inst, &pcfg, &pool), SI_MEMORY_OK));
    CHECK(statusIs(si_page_pool_destroy(pool), SI_MEMORY_OK));
    CHECK(statusIs(si_memory_instance_destroy(inst), SI_MEMORY_OK));
    CHECK(be.live_bytes == 0 && be.events_live == 0);

    if (g_fail == 0)
        std::printf("test_instance_c_api: OK (%d checks)\n", g_checks);
    else
        std::printf("test_instance_c_api: FAILED (%d of %d checks)\n", g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}