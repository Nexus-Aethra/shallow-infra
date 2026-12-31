// CPU-only tests for backend automation: declarative op graph -> resolved
// script -> ordered async dispatch, rollback/generation guards, and
// ModelSlotManager integration.
#include "runtime/backend_automation.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace si;

namespace {

int g_fails = 0;
void check(bool ok, const char * msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fails;
    }
}

struct PrepBinding {
    std::string op;
    const float * in0 = nullptr;
    const float * in1 = nullptr;
    float * out = nullptr;
    int n = 0;
};

struct FakeState {
    std::vector<PrepBinding> prepared;
    std::vector<std::string> launches;
    std::vector<std::string> destroys;
    std::vector<void *> streams;
    bool fail_prepare_op = false;
    bool fail_launch_op = false;
    int fail_prepare_at = 0;
};

FakeState g_state;

bool fakePrepare(void *, const BackendOpPrepareContext & ctx, void ** out,
                 std::string * err) {
    const ModelOpDesc & op = *ctx.op;
    if (g_state.fail_prepare_op ||
        (g_state.fail_prepare_at > 0 &&
         static_cast<int>(g_state.prepared.size()) + 1 == g_state.fail_prepare_at)) {
        if (err) *err = "injected prepare failure";
        return false;
    }
    if (ctx.output_count != 1 || ctx.input_count < 1) {
        if (err) *err = "fake op expects >=1 input and 1 output";
        return false;
    }
    auto * b = new PrepBinding();
    b->op = op.name;
    b->in0 = static_cast<const float *>(ctx.inputs[0].device_ptr);
    b->in1 = ctx.input_count > 1 ? static_cast<const float *>(ctx.inputs[1].device_ptr)
                                 : nullptr;
    b->out = static_cast<float *>(ctx.outputs[0].device_ptr);
    b->n = 1;
    g_state.prepared.push_back(*b);
    *out = b;
    return true;
}

bool fakeLaunch(void *, void * binding, const BackendOpLaunchContext & ctx,
                std::string * err) {
    const auto * b = static_cast<const PrepBinding *>(binding);
    if (g_state.fail_launch_op) {
        if (err) *err = "injected launch failure";
        return false;
    }
    if (!b || !ctx.run->stream) {
        if (err) *err = "missing binding or stream";
        return false;
    }
    g_state.launches.push_back(ctx.op->name);
    g_state.streams.push_back(ctx.run->stream);
    if (b->out == nullptr) {
        if (err) *err = "null output binding";
        return false;
    }
    return true;
}

void fakeDestroy(void *, void * binding) {
    auto * b = static_cast<PrepBinding *>(binding);
    if (b) g_state.destroys.push_back(b->op);
    delete b;
}

struct Fixture {
    std::vector<uint8_t> a_buf = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> b_buf = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> out_buf = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> ws_buf = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> expert_buf = std::vector<uint8_t>(128, 0);
    uint32_t generation_table[2] = {0, 0};
    NonExpertParamRegion regions[3];
    ExpertLayerRuntime expert{};
    ModelSlotView view{};
    ModelMountPlan plan{};
    BackendOpRegistry reg;

    Fixture() {
        regions[0].name = "a";
        regions[0].bytes = a_buf.size();
        regions[0].device_ptr = a_buf.data();
        regions[0].resident = true;
        regions[1].name = "b";
        regions[1].bytes = b_buf.size();
        regions[1].device_ptr = b_buf.data();
        regions[1].resident = true;
        regions[2].name = "out";
        regions[2].bytes = out_buf.size();
        regions[2].device_ptr = out_buf.data();
        regions[2].resident = true;

        expert.layer = 0;
        expert.num_experts = 2;
        expert.reserved_slots = 2;
        expert.segment_bytes = 64;
        expert.slot_arena = expert_buf.data();
        expert.generation_table = generation_table;

        view.slot_id = 0;
        view.generation = 7;
        view.model_id = "demo-model";
        view.non_expert_regions = regions;
        view.non_expert_count = 3;
        view.expert_layers = &expert;
        view.expert_layer_count = 1;
        view.workspace = ws_buf.data();
        view.workspace_bytes = ws_buf.size();

        plan.model_id = "demo-model";
        plan.model_family = "fake";
        plan.tensors = {
            {"x", "non_expert:a", 0, 32, 0, 0, 0},
            {"y", "non_expert:b", 0, 32, 0, 0, 0},
            {"out", "non_expert:out", 0, 32, 0, 0, 0},
            {"ws", "workspace", 0, 64, 0, 0, 0},
            {"arena", "expert:0", 8, 16, 0, 0, 0},
        };
        ModelOpDesc op1;
        op1.name = "scale";
        op1.op = "fake.op";
        op1.inputs = {"x", "y"};
        op1.outputs = {"out"};
        op1.attrs["n"] = "8";
        ModelOpDesc op2;
        op2.name = "add";
        op2.op = "fake.op";
        op2.inputs = {"out", "ws"};
        op2.outputs = {"out"};
        op2.attrs["n"] = "8";
        plan.operations = {op1, op2};

        std::string err;
        check(reg.registerOp("fake.op", nullptr, &fakePrepare, &fakeLaunch,
                             &fakeDestroy, &err),
              "register fake op");
    }
};

void resetState() {
    g_state.prepared.clear();
    g_state.launches.clear();
    g_state.destroys.clear();
    g_state.streams.clear();
    g_state.fail_prepare_op = false;
    g_state.fail_launch_op = false;
    g_state.fail_prepare_at = 0;
}

void testHappyPathAndGuards() {
    resetState();
    Fixture f;
    AutomatedBackendSlotPlugin plugin(&f.reg);
    void * script = nullptr;
    std::string err;
    check(plugin.generateScript(f.view, f.plan, nullptr, 0, &script, &err),
          "generateScript succeeds");
    check(script != nullptr, "script non-null");
    check(plugin.opCount(script) == 2, "script has two ops");
    check(plugin.generation(script) == 7, "script records slot generation");
    check(g_state.prepared.size() == 2, "two ops prepared");
    check(g_state.prepared[0].in0 == reinterpret_cast<float *>(f.a_buf.data()) &&
              g_state.prepared[0].in1 == reinterpret_cast<float *>(f.b_buf.data()) &&
              g_state.prepared[0].out == reinterpret_cast<float *>(f.out_buf.data()),
          "tensor refs resolved to region device pointers");
    check(g_state.prepared[1].in1 == reinterpret_cast<float *>(f.ws_buf.data()),
          "workspace tensor resolved");

    BackendRunRequest req;
    req.stream = reinterpret_cast<void *>(0x1234);
    req.session_id = 3;
    req.token_id = 42;
    req.position = 9;
    req.expected_generation = 7;
    check(plugin.runToken(script, req, &err), "runToken succeeds");
    check(g_state.launches.size() == 2 && g_state.launches[0] == "scale" &&
              g_state.launches[1] == "add",
          "ops dispatched in dependency order");
    check(g_state.streams.size() == 2 && g_state.streams[0] == req.stream &&
              g_state.streams[1] == req.stream,
          "stream forwarded to every launch");
    check(plugin.stats().tokens_launched == 1 && plugin.stats().op_launches == 2,
          "run stats updated");

    BackendRunRequest stale = req;
    stale.expected_generation = 8;
    check(!plugin.runToken(script, stale, &err),
          "stale expected_generation rejected");
    check(err.find("stale") != std::string::npos, "stale error mentions stale");
    check(g_state.launches.size() == 2, "stale call does not launch ops");

    plugin.destroyScript(script);
    check(g_state.destroys.size() == 2 && g_state.destroys[0] == "add" &&
              g_state.destroys[1] == "scale",
          "destroyScript releases bindings in reverse order");
    check(plugin.stats().scripts_generated == 1 &&
              plugin.stats().scripts_destroyed == 1,
          "script stats updated");
}

void testFailuresAndRollback() {
    resetState();
    Fixture f;
    AutomatedBackendSlotPlugin plugin(&f.reg);
    std::string err;
    void * script = nullptr;

    ModelMountPlan empty = f.plan;
    empty.operations.clear();
    check(!plugin.generateScript(f.view, empty, nullptr, 0, &script, &err),
          "empty op list rejected");
    check(g_state.prepared.empty(), "no prepare for empty op list");

    ModelMountPlan unknown = f.plan;
    unknown.operations[0].op = "no.such.op";
    check(!plugin.generateScript(f.view, unknown, nullptr, 0, &script, &err),
          "unknown op rejected");
    check(g_state.prepared.empty(), "unknown op leaves no bindings");

    resetState();
    g_state.fail_prepare_at = 2;
    check(!plugin.generateScript(f.view, f.plan, nullptr, 0, &script, &err),
          "second prepare failure fails script generation");
    check(g_state.destroys.size() == 1 && g_state.destroys[0] == "scale",
          "mid-prepare failure rolls back first binding");
    check(script == nullptr, "failed generation leaves null script");

    resetState();
    ModelMountPlan bad_bounds = f.plan;
    bad_bounds.tensors[0].offset = 100;
    check(!plugin.generateScript(f.view, bad_bounds, nullptr, 0, &script, &err),
          "out-of-bounds tensor rejected");
    check(err.find("out of bounds") != std::string::npos, "bounds error reported");

    ModelMountPlan bad_region = f.plan;
    bad_region.tensors[0].region = "non_expert:missing";
    check(!plugin.generateScript(f.view, bad_region, nullptr, 0, &script, &err),
          "missing region rejected");

    ModelMountPlan bad_model = f.plan;
    bad_model.model_id = "other";
    check(!plugin.generateScript(f.view, bad_model, nullptr, 0, &script, &err),
          "model_id mismatch rejected");

    ModelSlotView no_ws = f.view;
    no_ws.workspace = nullptr;
    no_ws.workspace_bytes = 0;
    check(!plugin.generateScript(no_ws, f.plan, nullptr, 0, &script, &err),
          "missing workspace rejected for workspace tensor");
}

void testLaunchFailureStopsChain() {
    resetState();
    Fixture f;
    AutomatedBackendSlotPlugin plugin(&f.reg);
    std::string err;
    void * script = nullptr;
    check(plugin.generateScript(f.view, f.plan, nullptr, 0, &script, &err),
          "generate script for launch failure test");
    g_state.fail_launch_op = true;
    BackendRunRequest req;
    req.stream = reinterpret_cast<void *>(0x55);
    req.expected_generation = 7;
    check(!plugin.runToken(script, req, &err), "launch failure propagates");
    check(plugin.stats().launch_failures == 1, "launch failure counted");
    check(g_state.launches.empty(), "failed launch records no successful op");
    plugin.destroyScript(script);
}

// ModelSlotManager integration: authority regions + plan ops/tensors compile
// automatically at mount; backend script uses the resolved slot view.
struct Auth : IModelSlotMemoryAuthority {
    bool reserve(ModelSlotId, const ModelMountPlan & plan, SlotReservationLedger * out,
                 std::string *) override {
        out->valid = true;
        out->reservation_id = 1;
        out->hbm_bytes_reserved = plan.total_required_bytes;
        for (const auto & p : plan.non_expert) {
            NonExpertParamRegion r;
            r.name = p.name;
            r.bytes = p.bytes;
            r.alignment = p.alignment;
            r.quant = p.quant;
            r.layer = p.layer;
            r.resident = false;
            r.device_ptr = reinterpret_cast<void *>(0x10000);
            out->non_expert_regions.push_back(r);
        }
        for (const auto & e : plan.expert_layers) {
            ExpertLayerRuntime er;
            er.layer = e.layer;
            er.num_experts = e.num_experts;
            er.reserved_slots = e.reserved_slots;
            er.segment_bytes = e.segment_bytes;
            er.slot_arena = reinterpret_cast<void *>(0x20000);
            static uint32_t gen[8] = {};
            er.generation_table = gen;
            out->expert_layers.push_back(er);
        }
        for (auto & r : out->non_expert_regions) r.resident = true;
        return true;
    }
    bool prefillNonExpert(SlotReservationLedger &, const ModelMountPlan &,
                          std::string *) override { return true; }
    bool commit(SlotReservationLedger &, std::string *) override { return true; }
    void release(SlotReservationLedger & l) override { l = SlotReservationLedger{}; }
};

struct Model : IModelSlotPlugin {
    bool resolveMountPlan(const std::string &, const ResolvedParameterSet &,
                          ModelMountPlan * out, std::string *) override {
        *out = ModelMountPlan{};
        out->model_id = "m";
        ModelParamObjectDesc p;
        p.name = "w";
        p.bytes = 32;
        out->non_expert.push_back(p);
        out->tensors.push_back({"x", "non_expert:w", 0, 32, 0, 0, 0});
        ModelOpDesc op;
        op.name = "scale";
        op.op = "fake.op";
        op.inputs = {"x"};
        op.outputs = {"x"};
        out->operations.push_back(op);
        return true;
    }
    bool bindMountedSlot(const ModelSlotView &, const ResolvedParameterSet &,
                         void ** out, std::string *) override {
        *out = reinterpret_cast<void *>(0x1);
        return true;
    }
    void unbindMountedSlot(void *) override {}
};

void testModelSlotIntegration() {
    resetState();
    Fixture f;
    AutomatedBackendSlotPlugin plugin(&f.reg);
    Auth auth;
    Model model;
    ModelSlotManagerConfig cfg;
    cfg.max_slots = 1;
    ModelSlotManager mgr(cfg, &auth, &model, &plugin, nullptr);
    std::string err;
    ModelMountRequest req;
    req.model_dir = "ignored";
    ModelMountResult res{};
    check(mgr.mount(req, &res, &err), "ModelSlot mount with automated backend succeeds");
    check(res.slot_id == 0 && res.generation != 0, "slot ready");
    check(plugin.opCount(mgr.slot(0)->backend_script) == 1,
          "backend script generated from plan ops at mount");
    check(g_state.prepared.size() == 1 &&
              g_state.prepared[0].in0 == reinterpret_cast<float *>(0x10000),
          "modern slot view resolved non-expert region pointer");
    check(mgr.unmount(0, res.generation, &err), "unmount destroys automated script");
    check(plugin.stats().scripts_destroyed == 1, "script destroyed on unmount");
}

} // namespace

int main() {
    testHappyPathAndGuards();
    testFailuresAndRollback();
    testLaunchFailureStopsChain();
    testModelSlotIntegration();
    if (g_fails != 0) {
        std::printf("test_backend_automation: %d FAILURES\n", g_fails);
        return 1;
    }
    std::printf("test_backend_automation: OK\n");
    return 0;
}