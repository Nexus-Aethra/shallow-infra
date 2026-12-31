// Real NexusDB-backed ModelSlot authority test: driver -> ModelMemoryService
// -> VramBackendAdapter -> si_vram_engine catalog + VramManager leases ->
// ModelSlotManager mount/unmount/rollback.  CPU-only, requires NEXUSDB_LIB.
#include "memory/nexusdb_model_slot_authority.hpp"
#include "memory/model_slot.hpp"
#include "fake_driver.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace si;

namespace {
int g_fails = 0;
void check(bool ok, const char *msg) {
    if (!ok) { std::printf("FAIL: %s\n", msg); ++g_fails; }
}

struct FakeModel : IModelSlotPlugin {
    bool resolveMountPlan(const std::string &dir, const ResolvedParameterSet &,
                          ModelMountPlan *out, std::string *) override {
        *out = ModelMountPlan{};
        out->model_id = dir.empty() ? "nexus-model" : dir;
        out->model_family = "fake-moe";
        ModelParamObjectDesc a; a.name = "embed"; a.bytes = 64; a.alignment = 256; a.layer = 0;
        ModelParamObjectDesc b; b.name = "norm"; b.bytes = 64; b.alignment = 256; b.layer = 1;
        out->non_expert = {a, b};
        ModelExpertLayerDesc e; e.layer = 0; e.num_experts = 4; e.segment_bytes = 128;
        e.reserved_slots = 2; e.min_reserved_slots = 1;
        out->expert_layers = {e};
        ModelStateLayoutDesc s; s.kind = 0; s.page_bytes = 216; s.alignment = 256;
        s.reserved_hint_bytes = 4096;
        out->state_layouts = {s};
        return true;
    }
    bool bindMountedSlot(const ModelSlotView &v, const ResolvedParameterSet &,
                         void **ctx, std::string *) override {
        if (!v.non_expert_regions || v.non_expert_count != 2) return false;
        *ctx = new int(1);
        return true;
    }
    void unbindMountedSlot(void *ctx) override { delete static_cast<int *>(ctx); }
};

struct FakeBackend : IBackendSlotPlugin {
    bool generateScript(const ModelSlotView &, const ModelMountPlan &,
                        const uint8_t *, size_t, void **script, std::string *) override {
        *script = new int(2);
        return true;
    }
    void destroyScript(void *script) override { delete static_cast<int *>(script); }
};

} // namespace

int main() {
    const char *lib = std::getenv("NEXUSDB_LIB");
    if (!lib || !*lib) { std::printf("SKIP test_nexusdb_model_slot_authority\n"); return 77; }
    std::string err;

    // 1) Full mount/unmount through real NexusDB catalog + VramManager leases.
    {
        fake_driver::reset();
        const si_backend_driver_api_t *drv = fake_driver::api();
        ModelMemoryConfig mcfg;
        mcfg.arena_bytes = 1ull << 20;
        ModelMemoryService mem;
        check(mem.init(drv, 0, mcfg, &err), "ModelMemoryService init via fake driver");
        {
            NexusDbModelSlotAuthority auth;
            NexusDbAuthorityConfig acfg;
            check(auth.init(&mem, lib, acfg, &err), "NexusDbModelSlotAuthority init with real libnexusdb");
            check(auth.initialized() && auth.activeReservations() == 0, "authority initially empty");
            si_vram_catalog_stats_t stats{};
            check(auth.catalogStats(&stats, &err) && stats.objects == 0, "catalog initially empty");

            FakeModel model; FakeBackend backend;
            ModelSlotManagerConfig cfg; cfg.max_slots = 1;
            ModelSlotManager mgr(cfg, &auth, &model, &backend, nullptr);
            ModelMountRequest req; req.model_dir = "qwen-fake";
            ModelMountResult res{};
            const bool mount_ok = mgr.mount(req, &res, &err);
            if (!mount_ok) std::printf("mount err: %s\n", err.c_str());
            check(mount_ok, "ModelSlot mount through NexusDB authority");
            if (g_fails == 0) {
                const ModelSlot *slot = mgr.slot(0);
                check(slot && slot->state == ModelSlotState::Ready, "slot Ready");
                check(slot->ledger.object_ids.size() == 4, "catalog objects registered (2 params + expert + state)");
                check(auth.activeReservations() == 1, "authority tracks reservation");
                check(auth.catalogStats(&stats, &err) && stats.objects == 4,
                      "NexusDB catalog has 4 objects");
                check(stats.resident_hbm == 3 && stats.hbm_bytes == 64 + 64 + 256,
                      "catalog HBM placements published after prefill/expert reserve");
                check(slot->ledger.hbm_bytes_reserved == 1024,
                      "ledger hbm bytes counts aligned params + expert arena + gen table");
                check(slot->ledger.non_expert_regions.size() == 2 &&
                      slot->ledger.non_expert_regions[0].resident &&
                      slot->ledger.non_expert_regions[1].resident,
                      "non-expert regions prefetched/zeroed and resident");
                check(slot->ledger.expert_layers.size() == 1 &&
                      slot->ledger.expert_layers[0].slot_arena != nullptr &&
                      slot->ledger.expert_layers[0].generation_table != nullptr,
                      "expert reserved segment arena + generation table present");
                check(slot->ledger.lease_ids.size() == 4,
                      "leases tracked for 2 params + expert arena + generation table");
                check(mgr.unmount(0, res.generation, &err), "unmount releases NexusDB authority");
                check(auth.activeReservations() == 0, "authority reservation removed");
                check(auth.catalogStats(&stats, &err) && stats.objects == 0,
                      "catalog empty after unmount");
                mem::Stats mst{};
                mem.vramManager()->stats(&mst);
                check(mst.used_bytes == 0, "VramManager leases all released");
            }
            auth.shutdown();
        }
        check(mem.shutdown(), "ModelMemoryService shutdown after authority");
        check(fake_driver::state()->card.live_allocations == 0, "driver allocations freed");
    }

    // 2) Reserve failure rolls back catalog objects + leases cleanly.
    {
        fake_driver::reset();
        const si_backend_driver_api_t *drv = fake_driver::api();
        ModelMemoryConfig mcfg;
        mcfg.arena_bytes = 256ull * 1024; // small pool
        ModelMemoryService mem;
        check(mem.init(drv, 0, mcfg, &err), "small-pool ModelMemoryService init");
        {
            NexusDbModelSlotAuthority auth;
            check(auth.init(&mem, lib, NexusDbAuthorityConfig{}, &err), "authority init small pool");
            ModelMountPlan plan;
            plan.model_id = "too-big";
            ModelParamObjectDesc small; small.name = "small"; small.bytes = 64; small.alignment = 256;
            ModelParamObjectDesc p; p.name = "huge"; p.bytes = 1ull << 20; p.alignment = 256;
            plan.non_expert = {small, p};
            SlotReservationLedger ledger;
            check(!auth.reserve(0, plan, &ledger, &err),
                  "reserve fails mid-way when second region exceeds HBM pool");
            si_vram_catalog_stats_t stats{};
            check(auth.catalogStats(&stats, &err) && stats.objects == 0,
                  "failed reserve rolls back earlier catalog objects");
            check(auth.activeReservations() == 0, "failed reserve leaves no reservation");
            mem::Stats mst{};
            mem.vramManager()->stats(&mst);
            check(mst.used_bytes == 0, "failed reserve releases earlier leases");

            // Partial prefill failure: reserve succeeds, memset fails -> caller
            // releases and leaves no catalog objects/leases.
            ModelMountPlan good;
            good.model_id = "prefill-fail";
            ModelParamObjectDesc a; a.name = "a"; a.bytes = 64; a.alignment = 256;
            good.non_expert = {a};
            SlotReservationLedger good_ledger;
            check(auth.reserve(0, good, &good_ledger, &err), "reserve for prefill failure test");
            fake_driver::state()->fail_memset = true;
            check(!auth.prefillNonExpert(good_ledger, good, &err),
                  "prefill fails when device memset fails");
            fake_driver::state()->fail_memset = false;
            auth.release(good_ledger);
            check(auth.catalogStats(&stats, &err) && stats.objects == 0,
                  "release after failed prefill removes catalog objects");
            mem.vramManager()->stats(&mst);
            check(mst.used_bytes == 0, "release after failed prefill returns leases");
            auth.shutdown();
        }
        check(mem.shutdown(), "small-pool service shutdown");
    }

    if (g_fails == 0) std::printf("test_nexusdb_model_slot_authority: OK\n");
    return g_fails == 0 ? 0 : 1;
}
