// Real NexusDB cdylib smoke: dlopen(libnexusdb.so) and exercise the authority
// C ABI (si_vram_*) with shallow-infra's VramBackendAdapter as the injected
// device vtable.  Covers: engine create/destroy, ensure/lookup page, write/read
// through backend copies, stale-generation error + last_error, promote/poll,
// fence-bound lease retirement (retiring=1 -> poll_fence -> 0), PTE table
// publish/commit/device_lookup, drop page and leak checks.
//
// The library path comes from NEXUSDB_LIB (or NEXUSDB_SO); the test is only
// built/run when the lib is present.  Header/layout contract tests always run.
#include "shallow_infra/memory/nexusdb_adapter.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "test_util.hpp"

using namespace si::memory;
using namespace si::memory::test;

namespace {

template <typename Fn>
bool loadSym(void * h, const char * name, Fn & out) {
    void * p = dlsym(h, name);
    std::memcpy(&out, &p, sizeof(out));
    if (!p) std::fprintf(stderr, "missing symbol: %s\n", name);
    return p != nullptr;
}

struct VramApi {
    int (*engine_create)(const si_vram_config_t *, si_vram_engine_t **);
    int (*engine_destroy)(si_vram_engine_t *);
    int (*engine_last_error)(si_vram_engine_t *, char *, size_t);
    int (*ensure_page)(si_vram_engine_t *, const si_vram_page_key_t *, uint64_t,
                       si_vram_page_info_t *);
    int (*lookup_page)(si_vram_engine_t *, const si_vram_page_key_t *,
                       si_vram_page_info_t *);
    int (*page_info)(si_vram_engine_t *, uint64_t, si_vram_page_info_t *);
    int (*drop_page)(si_vram_engine_t *, uint64_t);
    int (*write_page)(si_vram_engine_t *, uint64_t, uint32_t, uint32_t,
                      const void *, uint64_t, si_vram_page_info_t *);
    int (*read_page)(si_vram_engine_t *, uint64_t, uint32_t, uint32_t, void *,
                     uint64_t);
    int (*promote_page)(si_vram_engine_t *, uint64_t, uint32_t,
                        si_vram_page_info_t *);
    int (*demote_page)(si_vram_engine_t *, uint64_t, uint32_t,
                       si_vram_page_info_t *);
    int (*poll)(si_vram_engine_t *, uint64_t *);
    int (*acquire_lease)(si_vram_engine_t *, uint64_t, uint32_t *);
    int (*release_lease)(si_vram_engine_t *, uint64_t, uint32_t, uint32_t,
                         uint64_t);
    int (*stats)(si_vram_engine_t *, si_vram_stats_t *);
    int (*pte_create)(uint32_t, si_vram_pte_table_t **);
    int (*pte_destroy)(si_vram_pte_table_t *);
    int (*pte_begin_update)(si_vram_pte_table_t *);
    int (*pte_set)(si_vram_pte_table_t *, uint32_t, const si_vram_pte_t *);
    int (*pte_publish)(si_vram_pte_table_t *);
    int (*pte_commit)(si_vram_pte_table_t *, uint32_t, uint32_t *);
    int (*pte_active_gen)(si_vram_pte_table_t *, uint32_t *);
    int (*pte_active_table)(si_vram_pte_table_t *, const si_vram_pte_t **,
                            uint32_t *);
    uint32_t (*device_lookup)(const si_vram_pte_t *, uint32_t, uint32_t,
                              const uint32_t *, uint32_t, uint32_t, uint32_t);
    si_vram_pte_t (*make_pte)(uint32_t, uint32_t, uint32_t, uint32_t);
    bool load(void * h) {
        return loadSym(h, "si_vram_engine_create", engine_create) &&
               loadSym(h, "si_vram_engine_destroy", engine_destroy) &&
               loadSym(h, "si_vram_engine_last_error", engine_last_error) &&
               loadSym(h, "si_vram_ensure_page", ensure_page) &&
               loadSym(h, "si_vram_lookup_page", lookup_page) &&
               loadSym(h, "si_vram_page_info", page_info) &&
               loadSym(h, "si_vram_drop_page", drop_page) &&
               loadSym(h, "si_vram_write_page", write_page) &&
               loadSym(h, "si_vram_read_page", read_page) &&
               loadSym(h, "si_vram_promote_page", promote_page) &&
               loadSym(h, "si_vram_demote_page", demote_page) &&
               loadSym(h, "si_vram_poll", poll) &&
               loadSym(h, "si_vram_acquire_lease", acquire_lease) &&
               loadSym(h, "si_vram_release_lease", release_lease) &&
               loadSym(h, "si_vram_stats", stats) &&
               loadSym(h, "si_vram_pte_table_create", pte_create) &&
               loadSym(h, "si_vram_pte_table_destroy", pte_destroy) &&
               loadSym(h, "si_vram_pte_table_begin_update", pte_begin_update) &&
               loadSym(h, "si_vram_pte_table_set_pte", pte_set) &&
               loadSym(h, "si_vram_pte_table_publish", pte_publish) &&
               loadSym(h, "si_vram_pte_table_commit_generation", pte_commit) &&
               loadSym(h, "si_vram_pte_table_active_generation", pte_active_gen) &&
               loadSym(h, "si_vram_pte_table_active_table", pte_active_table) &&
               loadSym(h, "si_vram_device_lookup", device_lookup) &&
               loadSym(h, "si_vram_make_pte", make_pte);
    }
};

}  // namespace

int main() {
    const char * path = std::getenv("NEXUSDB_LIB");
    if (!path || !*path) path = std::getenv("NEXUSDB_SO");
    if (!path || !*path) {
        std::printf("SKIP test_nexusdb_lib_smoke: NEXUSDB_LIB not set\n");
        return 77;
    }
    void * h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        return 1;
    }
    VramApi api;
    if (!api.load(h)) {
        std::fprintf(stderr, "symbol load failed from %s\n", path);
        return 1;
    }
    CHECK(sizeof(si_vram_page_info_t) == 80);

    ManagerFixture f;
    CHECK(f.init(4u << 20));
    VramBackendAdapter adapter;
    std::string err;
    CHECK(adapter.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    const uint32_t leases_base = f.mgr.live_leases();

    si_vram_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.page_bytes = 4096;
    cfg.pinned_staging_bytes = 0;
    cfg.backend = adapter.ops();
    cfg.store.enabled = 1;
    cfg.store.durability = 0;
    cfg.store.capacity_pages = 16;
    cfg.store.data_dir = nullptr;
    cfg.store.namespace_name = nullptr;
    cfg.store.space_name = nullptr;
    si_vram_engine_t * eng = nullptr;
    int rc = api.engine_create(&cfg, &eng);
    if (rc != SI_VRAM_OK) {
        char msg[256] = {0};
        if (eng) api.engine_last_error(eng, msg, sizeof(msg));
        std::fprintf(stderr, "si_vram_engine_create rc=%d last_error=%s\n", rc, msg);
    }
    CHECK(rc == SI_VRAM_OK);
    CHECK(eng != nullptr);
    if (!eng) return finishTest("test_nexusdb_lib_smoke");

    // ---- ensure page + identity/info ----
    si_vram_page_key_t key;
    key.session_id = 3;
    key.layer = 4;
    key.kind = SI_VRAM_PAGE_KIND_KV;
    key.logical_page = 0;
    si_vram_page_info_t info;
    std::memset(&info, 0, sizeof(info));
    CHECK(api.ensure_page(eng, &key, 4096, &info) == SI_VRAM_OK);
    const uint64_t pid = info.page_id;
    CHECK(pid != 0);
    CHECK(info.key.session_id == 3 && info.key.layer == 4 &&
          info.key.kind == SI_VRAM_PAGE_KIND_KV && info.key.logical_page == 0);
    CHECK(info.resident == 0);
    CHECK(info.bytes == 4096);
    CHECK(info.retiring == 0);
    // ---- write/read through backend copies (Host-RAM path) ----
    uint8_t data[4096];
    for (int i = 0; i < 4096; ++i) data[i] = static_cast<uint8_t>(i * 7 + 11);
    std::memset(&info, 0, sizeof(info));
    CHECK(api.write_page(eng, pid, 0, 0, data, sizeof(data), &info) == SI_VRAM_OK);
    CHECK(info.dirty == 1);
    const uint32_t gen0 = info.generation;
    CHECK(gen0 != 0);
    CHECK(info.retiring == 0);
    // stale generation fails closed and records last_error
    CHECK(api.write_page(eng, pid, gen0 - 1, 1, data, sizeof(data), &info) ==
          SI_VRAM_ERR_STALE_GENERATION);
    char lerr[256] = {0};
    CHECK(api.engine_last_error(eng, lerr, sizeof(lerr)) == SI_VRAM_OK);
    CHECK(std::strstr(lerr, "generation") != nullptr);
    // lookup by key
    si_vram_page_info_t out;
    std::memset(&out, 0, sizeof(out));
    CHECK(api.lookup_page(eng, &key, &out) == SI_VRAM_OK);
    CHECK(out.page_id == pid);

    // ---- promote to HBM: async copy via adapter begin_copy/poll_fence ----
    std::memset(&info, 0, sizeof(info));
    CHECK(api.promote_page(eng, pid, SI_VRAM_TIER_HBM, &info) == SI_VRAM_OK);
    CHECK(info.resident == 1);
    uint64_t completed = 0;
    CHECK(api.poll(eng, &completed) == SI_VRAM_OK);
    CHECK(api.page_info(eng, pid, &out) == SI_VRAM_OK);
    CHECK(out.tier == SI_VRAM_TIER_HBM);
    CHECK(out.hbm_phys != SI_VRAM_INVALID_PAGE);
    const uint32_t hbm_phys = out.hbm_phys;
    const uint32_t hbm_gen = out.hbm_generation;
    CHECK(hbm_gen != 0);
    CHECK(out.retiring == 0);
    CHECK(adapter.copyCalls() >= 1);
    // read back through engine (HBM -> Host -> caller)
    std::vector<uint8_t> rb(4096, 0);
    CHECK(api.read_page(eng, pid, 0, 0, rb.data(), rb.size()) == SI_VRAM_OK);
    CHECK(std::memcmp(rb.data(), data, sizeof(data)) == 0);

    // ---- lease + fence-bound retirement (retiring 80B field semantics) ----
    uint32_t lease_gen = 0;
    CHECK(api.acquire_lease(eng, pid, &lease_gen) == SI_VRAM_OK);
    CHECK(api.page_info(eng, pid, &out) == SI_VRAM_OK);
    CHECK(out.leased == 1);
    CHECK(api.demote_page(eng, pid, SI_VRAM_TIER_HBM, &info) ==
          SI_VRAM_ERR_LEASE_CONFLICT);
    CHECK(api.release_lease(eng, pid, lease_gen + 1, 0, 0) ==
          SI_VRAM_ERR_STALE_GENERATION);
    // register compute fence 4242 as ready via the adapter helper ONLY after
    // observing retiring=1
    adapter.markFenceReady(4242);
    CHECK(api.release_lease(eng, pid, lease_gen, 1, 4242) == SI_VRAM_OK);
    CHECK(api.page_info(eng, pid, &out) == SI_VRAM_OK);
    CHECK(out.retiring == 1);  // fence-bound HBM retirement awaited by poll()
    CHECK(out.leased == 0);
    CHECK(api.poll(eng, &completed) == SI_VRAM_OK);
    CHECK(api.page_info(eng, pid, &out) == SI_VRAM_OK);
    CHECK(out.retiring == 0);
    CHECK(out.tier == SI_VRAM_TIER_HOST_RAM);

    // ---- double-buffered PTE table + pure device lookup ----
    si_vram_pte_table_t * tab = nullptr;
    CHECK(api.pte_create(8, &tab) == SI_VRAM_OK);
    CHECK(tab != nullptr);
    CHECK(api.pte_begin_update(tab) == SI_VRAM_OK);
    const si_vram_pte_t pte = api.make_pte(hbm_phys, hbm_gen, SI_VRAM_PAGE_KIND_KV,
                                           SI_VRAM_PTE_VALID);
    CHECK(pte.phys_page == hbm_phys && pte.generation == hbm_gen &&
          pte.kind == SI_VRAM_PAGE_KIND_KV && pte.flags == SI_VRAM_PTE_VALID);
    CHECK(api.pte_set(tab, 0, &pte) == SI_VRAM_OK);
    CHECK(api.pte_publish(tab) == SI_VRAM_OK);
    uint32_t table_gen = 0;
    CHECK(api.pte_commit(tab, 1, &table_gen) == SI_VRAM_OK);
    CHECK(table_gen == 1);
    uint32_t active_gen = 0;
    CHECK(api.pte_active_gen(tab, &active_gen) == SI_VRAM_OK);
    CHECK(active_gen == 1);
    const si_vram_pte_t * active = nullptr;
    uint32_t active_len = 0;
    CHECK(api.pte_active_table(tab, &active, &active_len) == SI_VRAM_OK);
    CHECK(active != nullptr && active_len == 8);
    CHECK(active[0].phys_page == hbm_phys && active[0].generation == hbm_gen &&
          active[0].kind == SI_VRAM_PAGE_KIND_KV &&
          active[0].flags == SI_VRAM_PTE_VALID);
    CHECK(active[1].flags == 0);
    std::vector<uint32_t> gens(static_cast<size_t>(hbm_phys) + 1, 0);
    gens[hbm_phys] = hbm_gen;
    CHECK(api.device_lookup(active, 8, 0, gens.data(),
                            static_cast<uint32_t>(gens.size()),
                            SI_VRAM_PAGE_KIND_KV, 1) == hbm_phys);
    CHECK(api.device_lookup(active, 8, 0, gens.data(),
                            static_cast<uint32_t>(gens.size()),
                            SI_VRAM_PAGE_KIND_GDN, 1) == SI_VRAM_INVALID_PAGE);
    CHECK(api.device_lookup(active, 8, 1, gens.data(),
                            static_cast<uint32_t>(gens.size()),
                            SI_VRAM_PAGE_KIND_KV, 1) == SI_VRAM_INVALID_PAGE);
    CHECK(api.pte_destroy(tab) == SI_VRAM_OK);

    // ---- stats + drop + teardown + leak checks ----
    si_vram_stats_t stats;
    std::memset(&stats, 0, sizeof(stats));
    CHECK(api.stats(eng, &stats) == SI_VRAM_OK);
    CHECK(stats.pages == 1);
    CHECK(stats.lease_calls >= 1);
    CHECK(api.drop_page(eng, pid) == SI_VRAM_OK);
    std::memset(&stats, 0, sizeof(stats));
    CHECK(api.stats(eng, &stats) == SI_VRAM_OK);
    CHECK(stats.pages == 0);
    CHECK(api.engine_destroy(eng) == SI_VRAM_OK);
    adapter.shutdown();
    CHECK(adapter.liveSlots() == 0);
    CHECK(adapter.liveBytes() == 0);
    CHECK(f.backend.host_live_bytes == 0);
    CHECK(f.backend.events_live == 0);
    CHECK(f.mgr.live_leases() == leases_base);
    dlclose(h);
    return finishTest("test_nexusdb_lib_smoke");
}
