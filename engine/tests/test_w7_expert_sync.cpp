// W7 expert/sync regression tests (CPU, mock copy backend).
//
// Covers the baseline P1 blockers fixed on gpu/execution-chain:
//   W7-03  assignment HIP events no longer leak per setAssignments call:
//          e1 is released immediately, the previous e2 is released before a
//          new upload, and capacity growth drains/releases the old fence.
//   W7-02  the automatic VRAM budget sizes the expert tier from the space
//          that remains after explicitly-sized KV pages and a workspace
//          reserve (capped at 8 GiB), instead of the old forced 16 slots.
//   W7-08  a failed event wait fails closed (throws) instead of silently
//          letting compute read an in-flight expert slot.
#include "../expert/expert_cache.hpp"
#include "../session/kv_page_store.hpp"
#include "../session/vram_lease.hpp"
#include "../session/vram_plan_builder.hpp"
#include "w4_test_util.hpp"

#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace si;

namespace {

// Mock backend wrapper that tracks every event id handed out and released.
class EventCountingBackend final : public ICopyBackend {
public:
    EventCountingBackend() : inner_(make_mock_copy_backend()) {}

    const char * name() const override { return "event-counting"; }
    void * alloc(size_t n) override { return inner_->alloc(n); }
    void * allocZero(size_t n) override { return inner_->allocZero(n); }
    void free_buf(void * p, size_t n) override { inner_->free_buf(p, n); }
    uint64_t h2dAsync(void * d, const void * s, size_t n) override {
        return track(inner_->h2dAsync(d, s, n));
    }
    uint64_t d2hAsync(void * d, const void * s, size_t n) override {
        return track(inner_->d2hAsync(d, s, n));
    }
    uint64_t d2dAsync(void * d, const void * s, size_t n) override {
        return track(inner_->d2dAsync(d, s, n));
    }
    bool eventReady(uint64_t e) override {
        // An event that has been released must not be reported ready: the
        // reaper relies on this to detect leaked fences (W7-03).
        if (broken_ || live_.count(e) == 0) return false;
        if (gate_all_ && ungated_.count(e) == 0) return false;
        return inner_->eventReady(e);
    }
    bool eventSync(uint64_t e) override {
        ++sync_calls_;
        if (broken_ || live_.count(e) == 0) return false;
        ungated_.insert(e); // a host sync completes the mock event
        return inner_->eventSync(e);
    }
    void eventRelease(uint64_t e) override {
        ++release_calls_;
        live_.erase(e);
        ungated_.erase(e);
        inner_->eventRelease(e);
    }
    bool eventWaitCompute(uint64_t e) override {
        ++wait_compute_calls_;
        return !broken_ && live_.count(e) != 0 && inner_->eventWaitCompute(e);
    }
    bool eventWaitCopy(uint64_t e) override {
        ++wait_copy_calls_;
        return !broken_ && live_.count(e) != 0 && inner_->eventWaitCopy(e);
    }
    bool copySync() override { return inner_->copySync(); }
    bool computeSync() override { return inner_->computeSync(); }
    uint64_t computeMarker() override { return track(inner_->computeMarker()); }
    void * computeStream() override { return inner_->computeStream(); }
    void * copyStream() override { return inner_->copyStream(); }
    uint64_t bytesLive() const override { return inner_->bytesLive(); }
    uint64_t h2dBytes() const override { return inner_->h2dBytes(); }
    uint64_t d2hBytes() const override { return inner_->d2hBytes(); }
    uint64_t copyOps() const override { return inner_->copyOps(); }

    size_t liveEvents() const { return live_.size(); }
    // Force every still-live event to look unavailable (used for W7-08).
    void breakAllEvents() { broken_ = true; }
    // A1: when gating is on, live events report not-ready until eventSync
    // (used to prove fenced flush avoids a host sync on a busy map buffer).
    void gateAllEvents(bool on) { gate_all_ = on; }

    uint64_t syncCalls() const { return sync_calls_; }
    uint64_t waitComputeCalls() const { return wait_compute_calls_; }
    uint64_t waitCopyCalls() const { return wait_copy_calls_; }
    uint64_t releaseCalls() const { return release_calls_; }

private:
    uint64_t track(uint64_t e) {
        if (e) live_.insert(e);
        return e;
    }
    std::unique_ptr<ICopyBackend> inner_;
    std::set<uint64_t> live_;
    std::set<uint64_t> ungated_;
    bool broken_ = false;
    bool gate_all_ = false;
    uint64_t sync_calls_ = 0, wait_compute_calls_ = 0;
    uint64_t wait_copy_calls_ = 0, release_calls_ = 0;
};

ExpertCacheConfig makeCfg(int slots) {
    ExpertCacheConfig c;
    c.layer_ids = {0, 1, 2, 3, 4};
    c.num_experts = 12;
    c.top_k = 2;
    c.hidden = 32;
    c.expert_ff = 32;
    c.w_type = 8; // Q8_0
    c.slots_per_layer = slots;
    return c;
}

struct HostTier {
    std::vector<uint8_t> gate, up, down;
    ExpertHostSource src;
};

HostTier makeTier(ExpertCache & cache, int num_experts) {
    const size_t stride = cache.gateUpStride();
    const size_t dstride = cache.downStride();
    HostTier t;
    t.gate.assign(static_cast<size_t>(num_experts) * stride, 0x11);
    t.up.assign(static_cast<size_t>(num_experts) * stride, 0x22);
    t.down.assign(static_cast<size_t>(num_experts) * dstride, 0x33);
    t.src.gate = t.gate.data();
    t.src.up = t.up.data();
    t.src.down = t.down.data();
    t.src.gate_stride = stride;
    t.src.up_stride = stride;
    t.src.down_stride = dstride;
    t.src.gate_type = t.src.up_type = t.src.down_type = 8;
    return t;
}

void test_assignment_events_do_not_leak() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(makeCfg(4), be);
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    const int32_t exp[2] = {1, 2};
    const float w[2] = {0.6f, 0.4f};
    // 200 steady-state assignment uploads on layer 0: the old implementation
    // leaked e1 plus the overwritten e2 every call (~400 live events here).
    for (int i = 0; i < 200; ++i) {
        W4_CHECK(cache.setAssignmentsHost(0, 1, exp, w));
        const uint64_t ev = cache.assignmentEvent(0);
        W4_CHECK(ev != 0);
        W4_CHECK(be->eventSync(ev));
    }
    // Bounded: 5 constructor slot_map events + the latest assignment event.
    W4_CHECK(be->liveEvents() <= 7); // no growth with call count

    // Device-to-device assignment path shares the same lifecycle.
    void * exp_dev = be->alloc(sizeof(exp));
    void * w_dev = be->alloc(sizeof(w));
    std::memcpy(exp_dev, exp, sizeof(exp));
    std::memcpy(w_dev, w, sizeof(w));
    for (int i = 0; i < 50; ++i) {
        W4_CHECK(cache.setAssignmentsDevice(0, 1, static_cast<const int32_t *>(exp_dev),
                                            static_cast<const float *>(w_dev)));
        W4_CHECK(be->eventSync(cache.assignmentEvent(0)));
    }
    W4_CHECK(be->liveEvents() <= 7); // no growth on the D2D path either
    be->free_buf(exp_dev, sizeof(exp));
    be->free_buf(w_dev, sizeof(w));

    // Capacity growth (1 -> 8 -> 16 tokens) drains and releases the old fence
    // before retiring the old buffers; the old event must not stay live.
    std::vector<int32_t> big_exp(16 * 2, 3);
    std::vector<float> big_w(16 * 2, 0.05f);
    for (int n : {1, 8, 16, 32}) {
        W4_CHECK(cache.setAssignmentsHost(1, n, big_exp.data(), big_w.data()));
        W4_CHECK(be->eventSync(cache.assignmentEvent(1)));
    }
    W4_CHECK(be->liveEvents() <= 7);
}

void test_event_wait_fails_closed() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(makeCfg(4), be);
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    // Plan a prefetch load for layer 0 so a Loading slot holds copy events.
    std::vector<uint16_t> cur = {0, 1};
    std::vector<uint16_t> pred = {2, 3};
    LayerExpertPlan p = cache.planLayer(0, cur, &pred);
    W4_CHECK_EQ(p.demand_loads, size_t(2));
    W4_CHECK(p.prefetch_loads >= 1 || p.prefetch_hits >= 1);

    // Release every event behind the cache's back: waitForCompute must not
    // fail open; it throws because neither wait nor sync can be satisfied.
    be->breakAllEvents();
    bool threw = false;
    try {
        cache.waitForCompute(0);
    } catch (const std::exception &) {
        threw = true;
    }
    W4_CHECK(threw);
}

// W9-03: ensureAssignmentCapacity must fail closed when the previous
// assignment-fence drain returns false, instead of retiring/reusing buffers
// that may still be referenced by an in-flight upload.
void test_assignment_capacity_drain_fails_closed() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(makeCfg(4), be); // top_k=2 -> initial assign cap 16
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    const int32_t exp[2] = {1, 2};
    const float w[2] = {0.6f, 0.4f};
    W4_CHECK(cache.setAssignmentsHost(0, 1, exp, w));
    W4_CHECK(cache.assignmentEvent(0) != 0);

    be->breakAllEvents();
    bool threw = false;
    try {
        std::vector<int32_t> big_exp(32 * 2, 3);
        std::vector<float> big_w(32 * 2, 0.05f);
        cache.setAssignmentsHost(0, 32, big_exp.data(), big_w.data());
    } catch (const std::exception &) {
        threw = true;
    }
    W4_CHECK(threw);
}

// W9-02: pollGlobal() is the token-boundary all-layer sweep entry point.
void test_poll_global_entry_point() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(makeCfg(4), be);
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    std::vector<uint16_t> cur = {0, 1};
    std::vector<uint16_t> pred = {2, 3};
    cache.planLayer(0, cur, &pred);
    const size_t completed = cache.pollGlobal();
    (void)completed;
    W4_CHECK_EQ(cache.globalStats().poll_all_calls, uint64_t(1));
    W4_CHECK(cache.globalStats().layer_poll_calls == 0);
    // Legacy per-layer poll still works and is counted.
    W4_CHECK(cache.poll(0));
    W4_CHECK(cache.globalStats().layer_poll_calls >= 1);
}

void test_auto_expert_budget_uses_kv_aware_remaining() {
    ModelSpec spec;
    std::string err;
    if (!w4test::loadSpec("../configs", "qwen4-35b-a3b.json", spec, err)) return;
    // Reproduce the 16 GB MI50 planning envelope: 16.635 GB usable, 512 MiB
    // reserve, ~2.278 GB static weights, 128 MiB workspace, 32 MiB staging,
    // explicit KV pages (as EngineRuntime sets them before its rebuild).
    VramPlanParams base;
    base.usable_bytes = 16635482079ULL;
    base.reserve_bytes = 512ULL * 1024ULL * 1024ULL;
    base.static_weights_bytes = 2278023168ULL;
    base.workspace_bytes = 128ULL * 1024ULL * 1024ULL;
    base.staging_bytes = 32ULL * 1024ULL * 1024ULL;
    base.max_sessions = 1;
    base.max_positions = 64; // EngineRuntime default capacity policy
    base.include_workspace = true;
    base.include_staging = true;
    base.include_mtp_tentative = true;

    // First pass with automatic KV (legacy 45% rule): the builder must still
    // be able to produce a plan and keep KV pages >= max_logical_pages.
    VramPlanResult auto_kv;
    base.kv_pages_per_layer = 0;
    base.expert_slots_per_layer = 0;
    W4_CHECK(buildVramBudgetPlan(spec, base, &auto_kv, &err));
    W4_CHECK(!auto_kv.layout.moe_layers.empty());

    // Second pass with explicit KV pages, as the runtime rebuild does.  The
    // old forced max(top_k*2,4)=16 override no longer exists; the automatic
    // budget must now exceed 16 slots and stay within the 8 GiB cap.
    VramPlanParams explicit_kv = base;
    explicit_kv.kv_pages_per_layer = std::max(2, 2 * auto_kv.layout.max_logical_pages);
    explicit_kv.expert_slots_per_layer = 0;
    VramPlanResult r;
    W4_CHECK(buildVramBudgetPlan(spec, explicit_kv, &r, &err));
    W4_CHECK(r.expert_slots_per_layer > 16);
    W4_CHECK(r.expert_slots_per_layer >= spec.moe.top_k);
    size_t expert_bytes = 0;
    for (const auto & g : r.expert_layers)
        expert_bytes += static_cast<size_t>(g.slots) * g.expert_slot_total_bytes;
    const size_t cap = static_cast<size_t>(8) * 1024ULL * 1024ULL * 1024ULL;
    W4_CHECK(expert_bytes <= cap);
    W4_CHECK(expert_bytes + r.plan.reserve_bytes <= r.plan.usable_bytes);
}

// ---- W9-B/A2: async demand loads (SI_W5_EXPERT_ASYNC_DEMAND) ---------------

std::vector<HostTier> installTiers(ExpertCache & cache) {
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    return tiers;
}

ExpertCacheConfig asyncCfg(int slots = 4) {
    ExpertCacheConfig c = makeCfg(slots);
    c.async_demand_loads = true;
    return c;
}

// Demand miss issues all three matrix copies async and coalesces them behind
// one shared copy-marker event per slot: no host sync in issue/plan, compute
// stream gets 1 wait per slot, endStep finalizes.
void test_async_demand_nonblocking_and_finalize() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(asyncCfg(4), be);
    auto tiers = installTiers(cache);

    std::vector<uint16_t> cur = {1, 2};
    LayerExpertPlan p = cache.planLayer(0, cur, nullptr);
    W4_CHECK_EQ(p.demand_loads, size_t(2));
    W4_CHECK_EQ(p.demand_hits, size_t(0));
    W4_CHECK_EQ(be->syncCalls(), uint64_t(0));
    W4_CHECK_EQ(be->waitComputeCalls(), uint64_t(2)); // 2 slots x 1 shared marker

    auto g = cache.globalStats();
    W4_CHECK_EQ(g.demand_async_loads, uint64_t(2));
    W4_CHECK_EQ(g.demand_async_wait_events, uint64_t(2));
    W4_CHECK_EQ(g.demand_async_finalized, uint64_t(0));
    W4_CHECK_EQ(g.demand_miss_wait_slots, uint64_t(0));
    W4_CHECK(cache.slotState(0, p.current_slots[0]) == ExpertSlotState::Loading);
    W4_CHECK(cache.slotState(0, p.current_slots[1]) == ExpertSlotState::Loading);
    const size_t live_before = be->liveEvents();
    W4_CHECK(live_before >= 7); // 5 persistent map events + 2 shared markers

    cache.endStep();
    g = cache.globalStats();
    W4_CHECK_EQ(g.demand_async_finalized, uint64_t(2));
    W4_CHECK_EQ(g.demand_miss_wait_slots, uint64_t(0)); // mock events ready
    W4_CHECK_EQ(be->liveEvents(), live_before - 2);
    W4_CHECK(cache.slotState(0, p.current_slots[0]) == ExpertSlotState::Ready);
    W4_CHECK(cache.slotState(0, p.current_slots[1]) == ExpertSlotState::Ready);
    // Idempotent: endStep again finalizes nothing.
    cache.endStep();
    g = cache.globalStats();
    W4_CHECK_EQ(g.demand_async_finalized, uint64_t(2));
    // D async/v1 milestone: no legacy blocking counters in async mode;
    // exactly one token-boundary batch poll across both endStep calls.
    W4_CHECK_EQ(g.demand_blocking_loads, uint64_t(0));
    W4_CHECK_EQ(g.demand_blocking_syncs, uint64_t(0));
    W4_CHECK_EQ(g.demand_steady_blocking, uint64_t(0));
    // Batch sweep only exists in VRAM-broker mode; mock backend has none.
    W4_CHECK_EQ(g.batch_poll_calls,
                cache.vramMode() ? uint64_t(1) : uint64_t(0));
    W4_CHECK_EQ(g.demand_miss_wait_ns, uint64_t(0));
}

// A prefetch-origin Loading slot consumed by demand is not host-drained;
// it joins the async-demand lifecycle and is finalized at endStep.
void test_async_demand_loading_prefetch_consumed() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(asyncCfg(4), be);
    auto tiers = installTiers(cache);

    std::vector<uint16_t> cur_a = {3, 4};
    std::vector<uint16_t> pred_a = {1, 2};
    LayerExpertPlan pa = cache.planLayer(0, cur_a, &pred_a);
    W4_CHECK_EQ(pa.demand_loads, size_t(2));
    W4_CHECK(pa.prefetch_loads >= 2);
    W4_CHECK_EQ(be->syncCalls(), uint64_t(0));
    W4_CHECK_EQ(be->waitComputeCalls(), uint64_t(4)); // 4 loading slots x1 marker

    // Same layer, next step: experts 1,2 are still Loading prefetch slots.
    std::vector<uint16_t> cur_b = {1, 2};
    LayerExpertPlan pb = cache.planLayer(0, cur_b, nullptr);
    W4_CHECK_EQ(pb.demand_hits, size_t(2));
    W4_CHECK_EQ(pb.prefetch_hits, size_t(2));
    W4_CHECK_EQ(be->syncCalls(), uint64_t(0));
    // waitForCompute re-arms every Loading slot each plan (idempotent stream
    // waits): 4 more backend calls; the stats counter dedups per slot.
    W4_CHECK_EQ(be->waitComputeCalls(), uint64_t(8));

    cache.endStep();
    auto g = cache.globalStats();
    W4_CHECK_EQ(g.demand_async_loads, uint64_t(2));   // only miss issues
    W4_CHECK_EQ(g.demand_async_finalized, uint64_t(4));
    W4_CHECK_EQ(g.demand_async_wait_events, uint64_t(4));
    W4_CHECK_EQ(g.demand_hits, uint64_t(2));
    W4_CHECK_EQ(g.prefetch_hits, uint64_t(2));
    for (int s : pb.current_slots)
        W4_CHECK(cache.slotState(0, s) == ExpertSlotState::Ready);
}

// waitForCompute and endStep fail closed when neither stream wait nor host
// sync can be satisfied.
void test_async_demand_fail_closed() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(asyncCfg(4), be);
    auto tiers = installTiers(cache);
    std::vector<uint16_t> cur = {5};
    cache.planLayer(0, cur, nullptr);

    be->breakAllEvents();
    bool threw_wait = false;
    try {
        cache.waitForCompute(0);
    } catch (const std::exception &) {
        threw_wait = true;
    }
    W4_CHECK(threw_wait);

    bool threw_end = false;
    try {
        cache.endStep();
    } catch (const std::exception &) {
        threw_end = true;
    }
    W4_CHECK(threw_end);
}

// drainDemandLoads(layer) is layer-scoped and idempotent; -1 drains all.
void test_drain_demand_loads_scoped_and_idempotent() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(asyncCfg(4), be);
    auto tiers = installTiers(cache);

    std::vector<uint16_t> c0 = {1};
    LayerExpertPlan p0 = cache.planLayer(0, c0, nullptr);
    W4_CHECK_EQ(cache.drainDemandLoads(0), size_t(1));
    W4_CHECK(cache.slotState(0, p0.current_slots[0]) == ExpertSlotState::Ready);
    W4_CHECK_EQ(cache.drainDemandLoads(0), size_t(0));
    W4_CHECK_EQ(cache.globalStats().demand_async_finalized, uint64_t(1));

    std::vector<uint16_t> c1 = {2};
    LayerExpertPlan p1 = cache.planLayer(1, c1, nullptr);
    W4_CHECK_EQ(cache.drainDemandLoads(-1), size_t(1));
    W4_CHECK(cache.slotState(1, p1.current_slots[0]) == ExpertSlotState::Ready);
    W4_CHECK_EQ(cache.drainDemandLoads(-1), size_t(0));
    W4_CHECK_EQ(cache.globalStats().demand_async_finalized, uint64_t(2));
}

// ---- W9-B/A1: fenced slot_map flush + generation accessors ----------------

void test_fenced_slot_map_flush() {
    auto be = std::make_shared<EventCountingBackend>();
    be->gateAllEvents(true); // map events report busy until host sync
    ExpertCache cache(asyncCfg(4), be);
    auto tiers = installTiers(cache);
    std::vector<uint16_t> cur = {1, 2};
    cache.planLayer(0, cur, nullptr); // fills map_host; async demand, no sync

    const uint64_t marker = be->computeMarker();
    W4_CHECK(marker != 0);

    // First flush targets the unused buffer 1 (no busy event to fence).
    const uint64_t e1 = cache.flushSlotMapAsyncFenced(0, marker);
    W4_CHECK(e1 != 0);
    W4_CHECK_EQ(cache.slotMapActive(0), 1);
    W4_CHECK_EQ(be->waitCopyCalls(), uint64_t(0));

    // Second flush targets buffer 0 whose initial upload is still busy:
    // must order the copy stream behind the compute marker, never host-sync.
    const uint64_t e0 = cache.slotMapBufferEvent(0, 0);
    W4_CHECK(e0 != 0);
    const uint64_t e2 = cache.flushSlotMapAsyncFenced(0, marker);
    W4_CHECK(e2 != 0);
    W4_CHECK(e2 != e0);
    W4_CHECK_EQ(cache.slotMapActive(0), 0);
    W4_CHECK_EQ(cache.slotMapEvent(0), e2);
    W4_CHECK_EQ(cache.slotMapBufferEvent(0, 0), e2);
    W4_CHECK_EQ(cache.slotMapBufferEvent(0, 1), e1);
    W4_CHECK_EQ(be->waitCopyCalls(), uint64_t(1));
    W4_CHECK_EQ(be->syncCalls(), uint64_t(0));

    // Zero marker falls back to the legacy host-drain of the busy target.
    const uint64_t e3 = cache.flushSlotMapAsyncFenced(0, 0);
    W4_CHECK(e3 != 0);
    W4_CHECK_EQ(cache.slotMapActive(0), 1);
    W4_CHECK(be->syncCalls() >= 1);
    W4_CHECK_EQ(be->waitCopyCalls(), uint64_t(1));
    W4_CHECK_EQ(cache.globalStats().slotmap_drain_syncs, uint64_t(1));
}

// Default (flag off) keeps the legacy synchronous demand path exactly.
void test_legacy_demand_still_syncs_by_default() {
    auto be = std::make_shared<EventCountingBackend>();
    ExpertCache cache(makeCfg(4), be); // async_demand_loads=false
    auto tiers = installTiers(cache);
    std::vector<uint16_t> cur = {1};
    LayerExpertPlan p = cache.planLayer(0, cur, nullptr);
    W4_CHECK_EQ(p.demand_loads, size_t(1));
    W4_CHECK_EQ(be->syncCalls(), uint64_t(1)); // shared copy marker drained inline
    auto lg = cache.globalStats();
    W4_CHECK_EQ(lg.demand_async_loads, uint64_t(0));
    // D async/v1 milestone: legacy blocking path counted, batch drain inert.
    W4_CHECK_EQ(lg.demand_blocking_loads, uint64_t(1));
    W4_CHECK_EQ(lg.demand_blocking_syncs, uint64_t(1));
    W4_CHECK_EQ(lg.demand_steady_blocking, uint64_t(0)); // no forward wrap in unit harness
    W4_CHECK_EQ(lg.batch_poll_calls, uint64_t(0));        // flag-off early return
    W4_CHECK_EQ(lg.demand_async_finalized, uint64_t(0));
    W4_CHECK(cache.slotState(0, p.current_slots[0]) == ExpertSlotState::InUse);
}

} // namespace

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;
    test_assignment_events_do_not_leak();
    test_event_wait_fails_closed();
    test_assignment_capacity_drain_fails_closed();
    test_poll_global_entry_point();
    test_auto_expert_budget_uses_kv_aware_remaining();
    test_async_demand_nonblocking_and_finalize();
    test_async_demand_loading_prefetch_consumed();
    test_async_demand_fail_closed();
    test_drain_demand_loads_scoped_and_idempotent();
    test_fenced_slot_map_flush();
    test_legacy_demand_still_syncs_by_default();
    return w4test::finish("test_w7_expert_sync");
}