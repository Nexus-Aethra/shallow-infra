// ModelSlotManager lifecycle / rollback / parameter-import / multi-slot tests.
#include "memory/model_slot.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace si;

namespace {
int g_fails = 0;
void check(bool ok, const char *msg) {
    if (!ok) { std::printf("FAIL: %s\n", msg); ++g_fails; }
}

struct FakeAuthority : IModelSlotMemoryAuthority {
    int reserve_calls = 0, prefill_calls = 0, commit_calls = 0, release_calls = 0;
    bool fail_reserve = false, fail_prefill = false, fail_commit = false;
    bool fail_partial_reserve = false;
    SlotReservationLedger last_released{};

    bool reserve(ModelSlotId slot_id, const ModelMountPlan &plan,
                 SlotReservationLedger *out, std::string *err) override {
        (void)slot_id;
        reserve_calls++;
        if (fail_reserve) { if (err) *err = "fake reserve failure"; return false; }
        if (fail_partial_reserve) {
            out->valid = true;
            out->reservation_id = 77;
            out->object_ids.push_back(1);
            if (err) *err = "fake partial reserve failure";
            return false;
        }
        out->valid = true;
        out->reservation_id = 100 + reserve_calls;
        out->object_id_base = 1000;
        out->hbm_bytes_reserved = plan.total_required_bytes;
        uint64_t oid = 1;
        for (const auto &p : plan.non_expert) {
            NonExpertParamRegion r;
            r.name = p.name; r.object_id = oid++; r.bytes = p.bytes;
            r.alignment = p.alignment; r.quant = p.quant; r.layer = p.layer;
            r.resident = false;
            r.device_ptr = reinterpret_cast<void *>(0x10000 + oid * 256);
            out->non_expert_regions.push_back(r);
            out->object_ids.push_back(r.object_id);
        }
        uint64_t ebase = 5000;
        for (const auto &e : plan.expert_layers) {
            ExpertLayerRuntime er;
            er.layer = e.layer; er.num_experts = e.num_experts;
            er.reserved_slots = e.reserved_slots; er.segment_bytes = e.segment_bytes;
            er.object_id_base = ebase; ebase += 100;
            er.slot_arena = reinterpret_cast<void *>(0x20000);
            static uint32_t dummy_gen[8] = {};
            er.generation_table = dummy_gen;
            out->expert_layers.push_back(er);
        }
        out->state.object_id_base = 9000;
        out->state.reserved_bytes_hint = 4096;
        out->state.layouts = plan.state_layouts;
        if (err) err->clear();
        return true;
    }
    bool prefillNonExpert(SlotReservationLedger &ledger, const ModelMountPlan &plan,
                          std::string *err) override {
        (void)plan;
        prefill_calls++;
        if (fail_prefill) { if (err) *err = "fake prefill failure"; return false; }
        for (auto &r : ledger.non_expert_regions) r.resident = true;
        if (err) err->clear();
        return true;
    }
    bool commit(SlotReservationLedger &ledger, std::string *err) override {
        (void)ledger;
        commit_calls++;
        if (fail_commit) { if (err) *err = "fake commit failure"; return false; }
        if (err) err->clear();
        return true;
    }
    void release(SlotReservationLedger &ledger) override {
        release_calls++;
        last_released = ledger;
        ledger = SlotReservationLedger{};
    }
};

struct FakeModelPlugin : IModelSlotPlugin {
    bool fail_resolve = false, fail_bind = false;
    int bound = 0, unbound = 0, resolve_calls = 0;
    ResolvedParameterSet last_params;
    uint32_t last_view_regions = 0;

    bool resolveMountPlan(const std::string &model_dir,
                          const ResolvedParameterSet &params,
                          ModelMountPlan *out, std::string *err) override {
        resolve_calls++;
        last_params = params;
        if (fail_resolve) { if (err) *err = "fake resolve failure"; return false; }
        *out = ModelMountPlan{};
        auto it = params.fields.find("model_id");
        out->model_id = it != params.fields.end() ? it->second
                                                  : (model_dir.empty() ? "fake-model" : model_dir);
        out->model_family = "fake-family";
        out->spec_hash = "spec-1";
        ModelParamObjectDesc p;
        p.name = "embed"; p.bytes = 64; p.alignment = 256; p.layer = 0;
        out->non_expert.push_back(p);
        if (params.fields.count("adapter")) {
            ModelParamObjectDesc a;
            a.name = "adapter"; a.bytes = 512; a.alignment = 256; a.layer = 0;
            out->non_expert.push_back(a);
        }
        ModelExpertLayerDesc e;
        e.layer = 0; e.num_experts = 4; e.segment_bytes = 128;
        e.reserved_slots = 2; e.min_reserved_slots = 1;
        out->expert_layers.push_back(e);
        ModelStateLayoutDesc s;
        s.kind = 0; s.page_bytes = 216; s.alignment = 256; s.reserved_hint_bytes = 4096;
        out->state_layouts.push_back(s);
        if (err) err->clear();
        return true;
    }
    bool bindMountedSlot(const ModelSlotView &view, const ResolvedParameterSet &params,
                         void **out_ctx, std::string *err) override {
        (void)params;
        last_view_regions = static_cast<uint32_t>(view.non_expert_count);
        if (fail_bind) { if (err) *err = "fake bind failure"; return false; }
        *out_ctx = new int(42);
        bound++;
        if (err) err->clear();
        return true;
    }
    void unbindMountedSlot(void *ctx) override {
        delete static_cast<int *>(ctx);
        unbound++;
    }
};

struct FakeBackend : IBackendSlotPlugin {
    bool fail_generate = false;
    int generated = 0, destroyed = 0;
    uint64_t last_gen = 0;

    bool generateScript(const ModelSlotView &view, const ModelMountPlan &plan,
                        const uint8_t *options, size_t options_len,
                        void **out_script, std::string *err) override {
        (void)options; (void)options_len; (void)plan;
        if (fail_generate) { if (err) *err = "fake generate failure"; return false; }
        if (!view.model_id || view.generation == 0) {
            if (err) *err = "bad slot view";
            return false;
        }
        last_gen = view.generation;
        *out_script = new int(7);
        generated++;
        if (err) err->clear();
        return true;
    }
    void destroyScript(void *script) override {
        delete static_cast<int *>(script);
        destroyed++;
    }
};

} // namespace

int main() {
    // 1) Full single-slot mount/unmount + generation/session guards.
    {
        FakeAuthority auth; FakeModelPlugin model; FakeBackend backend;
        InMemoryModelSlotParameterService params;
        ModelSlotManagerConfig cfg; cfg.max_slots = 1;
        ModelSlotManager mgr(cfg, &auth, &model, &backend, &params);
        std::string err;
        ModelMountRequest req; req.model_dir = "model-a"; req.backend_options = {1, 2, 3};
        ModelMountResult res{};
        check(mgr.mount(req, &res, &err), "mount succeeds with default empty params");
        check(res.slot_id == 0 && res.generation != 0, "mount returns slot 0 + generation");
        check(res.view.model_id && std::strcmp(res.view.model_id, "model-a") == 0,
              "slot view carries model_id");
        check(res.view.non_expert_count == 1 && res.view.expert_layer_count == 1,
              "slot view exposes regions/expert layers");
        const ModelSlot *slot = mgr.slot(0);
        check(slot && slot->state == ModelSlotState::Ready, "slot state READY");
        check(slot->plan.total_required_bytes == 256 + 256, "plan bytes normalized (256+2*128)");
        check(auth.reserve_calls == 1 && auth.prefill_calls == 1 && auth.commit_calls == 1,
              "authority reserve/prefill/commit called once");
        check(auth.last_released.hbm_bytes_reserved == 0, "not released before unmount");
        check(model.bound == 1 && backend.generated == 1, "model bound + backend script generated");
        check(slot->backend_script_generation == res.generation, "script generation bound to slot");
        check(mgr.stats().mounts == 1 && mgr.stats().script_generations == 1, "stats mounts");

        ModelMountResult second{};
        check(!mgr.mount(req, &second, &err), "second mount rejected while single slot occupied");
        check(err.find("no free model slot") != std::string::npos, "second mount reports no free slot");

        check(!mgr.unmount(0, res.generation + 99, &err), "stale generation unmount rejected");
        check(mgr.retainSession(0, res.generation, &err), "retain session");
        check(!mgr.unmount(0, res.generation, &err), "unmount rejected with active session");
        check(err.find("busy") != std::string::npos, "unmount busy error mentions busy");
        check(mgr.releaseSession(0, res.generation, &err), "release session");
        check(!mgr.releaseSession(0, res.generation, &err), "session release underflow rejected");
        check(mgr.retainRun(0, res.generation, &err), "retain run");
        check(mgr.releaseRun(0, res.generation, &err), "release run");
        check(mgr.unmount(0, res.generation, &err), "unmount succeeds after drain");
        check(mgr.slot(0)->state == ModelSlotState::Empty, "slot Empty after unmount");
        check(auth.release_calls == 1 && model.unbound == 1 && backend.destroyed == 1,
              "unmount releases ledger/model/script");
        check(mgr.stats().released_bytes == 512, "unmount tracks released bytes");
        ModelSlotView stale{};
        check(!mgr.getView(0, res.generation, &stale, &err), "stale view rejected after unmount");
        ModelMountResult remount{};
        check(mgr.mount(req, &remount, &err) && remount.slot_id == 0,
              "remount after unmount reuses slot 0");
        check(remount.generation > res.generation, "remount bumps generation");
        check(mgr.unmount(0, remount.generation, &err), "unmount remounted slot");
        check(mgr.stats().unmounts == 2 && auth.release_calls == 2, "stats unmounts/releases");
    }

    // 2) Parameter import staging/commit + model plugin receives params.
    {
        FakeAuthority auth; FakeModelPlugin model; FakeBackend backend;
        InMemoryModelSlotParameterService params;
        ModelSlotManagerConfig cfg; cfg.max_slots = 2;
        ModelSlotManager mgr(cfg, &auth, &model, &backend, &params);
        std::string err;
        ParameterImportRequest pr;
        pr.source = "cli"; pr.format = "json"; pr.namespace_id = "model";
        pr.payload = {'{', '}'};
        pr.fields["model_id"] = "adapter-model";
        pr.fields["adapter"] = "1";
        ParameterSetId pid = 0;
        check(params.stage(pr, &pid, &err) && pid != 0, "stage parameter set");
        ResolvedParameterSet rs;
        check(!params.get(pid, &rs, &err), "staged parameter set not usable before commit");
        check(params.commit(pid, &err), "commit parameter set");
        check(params.get(pid, &rs, &err) && rs.fields["adapter"] == "1", "committed set retrievable");
        check(!params.commit(pid, &err), "double commit rejected");
        ModelMountRequest req; req.model_dir = "ignored"; req.parameter_set_id = pid;
        ModelMountResult res{};
        check(mgr.mount(req, &res, &err), "mount with imported parameter set");
        check(res.view.model_id && std::strcmp(res.view.model_id, "adapter-model") == 0,
              "model plugin received imported model_id");
        check(res.view.non_expert_count == 2, "adapter param added second non-expert object");
        check(model.last_params.id == pid && model.last_params.fields["adapter"] == "1",
              "model plugin saw resolved parameter set");
        check(mgr.unmount(0, res.generation, &err), "unmount param mount");
        params.discard(pid);
        check(!params.get(pid, &rs, &err), "discarded parameter set gone");
    }

    // 3) Rollback paths: plan/bind/script/commit failures clean up evidence.
    for (int mode = 0; mode < 7; ++mode) {
        FakeAuthority auth; FakeModelPlugin model; FakeBackend backend;
        InMemoryModelSlotParameterService params;
        ModelSlotManagerConfig cfg; cfg.max_slots = 1;
        ModelSlotManager mgr(cfg, &auth, &model, &backend, &params);
        std::string err;
        if (mode == 0) model.fail_resolve = true;
        if (mode == 1) auth.fail_reserve = true;
        if (mode == 2) auth.fail_partial_reserve = true;
        if (mode == 3) auth.fail_prefill = true;
        if (mode == 4) model.fail_bind = true;
        if (mode == 5) backend.fail_generate = true;
        if (mode == 6) auth.fail_commit = true;
        ModelMountRequest req; req.model_dir = "rollback-model";
        ModelMountResult res{};
        check(!mgr.mount(req, &res, &err), "failure mode mount fails");
        const ModelSlot *slot = mgr.slot(0);
        check(slot && slot->state == ModelSlotState::Empty, "failed mount rolls back to Empty");
        check(mgr.stats().failed_mounts == 1, "failure count incremented");
        if (mode == 1) check(auth.release_calls == 0, "clean reserve failure does not release");
        if (mode >= 2) check(auth.release_calls >= 1, "partial/after-reserve failure releases ledger");
        if (mode == 5) check(model.unbound == 1 && backend.destroyed == 0,
                             "generate failure unbinds model, no script to destroy");
        if (mode == 6) check(model.unbound == 1 && backend.destroyed == 1,
                             "commit failure destroys script + unbinds model");
        // Slot is reusable after rollback.
        model.fail_resolve = false; auth.fail_reserve = false; auth.fail_partial_reserve = false;
        auth.fail_prefill = false; model.fail_bind = false; backend.fail_generate = false;
        auth.fail_commit = false;
        ModelMountResult retry{};
        check(mgr.mount(req, &retry, &err), "retry mount succeeds after rollback");
        check(mgr.unmount(0, retry.generation, &err), "cleanup retry mount");
    }

    // 4) Plan validation + multi-slot first-fit + busy behavior.
    {
        struct BadPlanPlugin : IModelSlotPlugin {
            ModelMountPlan plan;
            bool resolveMountPlan(const std::string &, const ResolvedParameterSet &,
                                  ModelMountPlan *out, std::string *) override {
                *out = plan; return true;
            }
            bool bindMountedSlot(const ModelSlotView &, const ResolvedParameterSet &,
                                 void **ctx, std::string *) override {
                *ctx = new int(1); return true;
            }
            void unbindMountedSlot(void *ctx) override { delete static_cast<int *>(ctx); }
        } bad;
        FakeAuthority auth; FakeBackend backend;
        ModelSlotManagerConfig cfg; cfg.max_slots = 1;
        ModelSlotManager mgr(cfg, &auth, &bad, &backend, nullptr);
        std::string err; ModelMountResult res{};
        bad.plan = ModelMountPlan{};
        bad.plan.model_id = "bad";
        ModelParamObjectDesc p; p.name = "x"; p.bytes = 32; p.alignment = 300;
        bad.plan.non_expert.push_back(p);
        check(!mgr.mount({}, &res, &err), "non-power-of-two alignment rejected");
        bad.plan.non_expert[0].alignment = 256;
        bad.plan.total_required_bytes = 1;
        check(!mgr.mount({}, &res, &err), "too-small total_required_bytes rejected");
        bad.plan.total_required_bytes = 0;
        ModelExpertLayerDesc e; e.layer = 0; e.num_experts = 0; e.segment_bytes = 64;
        bad.plan.expert_layers.push_back(e);
        check(!mgr.mount({}, &res, &err), "expert layer zero experts rejected");
    }
    {
        FakeAuthority auth; FakeModelPlugin model; FakeBackend backend;
        ModelSlotManagerConfig cfg; cfg.max_slots = 2;
        ModelSlotManager mgr(cfg, &auth, &model, &backend, nullptr);
        std::string err;
        ModelMountResult a{}, b{}, c{};
        ModelMountRequest reqa; reqa.model_dir = "m-a";
        ModelMountRequest reqb; reqb.model_dir = "m-b";
        ModelMountRequest reqc; reqc.model_dir = "m-c";
        check(mgr.mount(reqa, &a, &err) && a.slot_id == 0, "multi-slot first mount -> 0");
        check(mgr.mount(reqb, &b, &err) && b.slot_id == 1, "multi-slot second mount -> 1");
        check(!mgr.mount(reqc, &c, &err), "multi-slot full returns BUSY");
        check(mgr.unmount(0, a.generation, &err), "unmount slot 0");
        check(mgr.mount(reqc, &c, &err) && c.slot_id == 0, "first-fit reuses slot 0");
        check(mgr.unmount(0, c.generation, &err) && mgr.unmount(1, b.generation, &err),
              "cleanup multi slots");
    }

    if (g_fails == 0) std::printf("test_model_slots: OK\n");
    return g_fails == 0 ? 0 : 1;
}
