// Port of the qwen4-core ParameterManager unit tests (param.rs) to the C++
// ExpertSlotManager, plus a streaming-driver equivalence check.
//   g++ -O2 -std=c++17 -I.. test_expert_slot_manager.cpp -o /tmp/test_slots && /tmp/test_slots
#include "../expert/expert_slot_manager.hpp"

#include <cstdio>
#include <set>

using namespace si;

// Qwen4-35B-A3B fixture geometry (mirrors configs/qwen4-35b-a3b.json and the
// GGUF metadata).  Production code passes these values from ModelConfig;
// the generic policy header no longer carries model-specific constants.
constexpr int kFixtureMainLayers = 40;
constexpr int kFixtureMtpLayer = 40;
constexpr int kFixtureNumLayers = 41;
constexpr int kFixtureNumExperts = 256;

static ExpertSlotManager make_fixture_mgr(int slots_per_layer,
                                          uint64_t cache_mib = 8192) {
    return ExpertSlotManager(slots_per_layer, kFixtureMainLayers,
                             kFixtureNumLayers, kFixtureNumExperts,
                             cache_mib, kFixtureMtpLayer);
}

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

static ExpertLayerMap M(std::initializer_list<std::pair<int, std::vector<uint16_t>>> rows) {
    ExpertLayerMap m;
    for (auto & kv : rows) m[kv.first] = kv.second;
    return m;
}

static const LayerExpertStep * layer(const ExpertStepReport & r, int l) {
    for (auto & x : r.layers) if (x.layer == l) return &x;
    return nullptr;
}

static void test_overlap_and_prefetch() {
    auto mgr = make_fixture_mgr(4);
    auto r = mgr.begin_step(M({{0, {1, 2}}}), M({{0, {2, 3}}}));
    CHECK(r.overlap_current_next_total == 1);
    CHECK(r.demand_loads_total == 2);
    CHECK(r.prefetch_loads_total == 1);
    CHECK(r.evictions_total == 0);
    CHECK(r.evicted_next_predicted_total == 0);
    CHECK(r.working_set_guard_passed);
    auto l0 = layer(r, 0);
    CHECK(l0->pinned == std::vector<uint16_t>({1, 2}));
    CHECK(l0->overlap_current_next == std::vector<uint16_t>({2}));
    CHECK(l0->prefetch_dropped.empty());
    size_t demand = 0, prefetch = 0;
    for (auto & op : r.copy_ops) {
        if (op.reason == CopyReason::Demand) {
            ++demand;
            CHECK(op.wait_before_compute && !op.overlap_with_compute);
        } else {
            ++prefetch;
            CHECK(!op.wait_before_compute && op.overlap_with_compute);
        }
    }
    CHECK(demand == 2);
    CHECK(prefetch == 1);
    CHECK(mgr.state().inflight_prefetch_uploads == 1);

    auto done = mgr.complete_all_uploads();
    CHECK(done.size() == 1);
    CHECK(done[0].promoted_to_ready);
    CHECK(mgr.state().inflight_prefetch_uploads == 0);

    auto end = mgr.end_step();
    CHECK(end.loading_slots == 0);
    CHECK(end.in_use_slots == 0);
    CHECK(end.ready_slots == 3);
    CHECK(end.free_slots == kFixtureMainLayers * 4 - 3);
    CHECK(end.active_slot_map_generation == 2);
    CHECK(end.next_slot_map_generation == 3);
}

static void test_prefetch_no_evict_protected() {
    auto mgr = make_fixture_mgr(2);
    auto r = mgr.begin_step(M({{0, {1, 2}}}), M({{0, {2, 3}}}));
    CHECK(r.demand_loads_total == 2);
    CHECK(r.prefetch_loads_total == 0);
    CHECK(r.prefetch_dropped_total == 1);
    CHECK(r.evictions_total == 0);
    CHECK(r.working_set_guard_passed);
    auto l0 = layer(r, 0);
    CHECK(l0->pinned == std::vector<uint16_t>({1, 2}));
    CHECK(l0->prefetch_dropped[0].reason.find("NO_SLOT") != std::string::npos);
    mgr.end_step();
    CHECK(mgr.state().in_use_slots == 0);
    CHECK(mgr.state().ready_slots == 2);
}

static void test_demand_evict_lru_outside() {
    auto mgr = make_fixture_mgr(4);
    mgr.begin_step(M({{0, {10, 11, 12, 13}}}), M({}));
    mgr.end_step();
    mgr.begin_step(M({{0, {10, 11}}}), M({}));
    mgr.end_step();
    auto r = mgr.begin_step(M({{0, {20, 21}}}), M({{0, {20, 21}}}));
    CHECK(r.demand_loads_total == 2);
    CHECK(r.evictions_total == 2);
    CHECK(r.evicted_next_predicted_total == 0);
    std::set<uint16_t> ev;
    for (auto & e : layer(r, 0)->evictions) ev.insert(e.evicted_expert);
    CHECK(ev == std::set<uint16_t>({12, 13}));
    CHECK(r.working_set_guard_passed);
    CHECK(layer(r, 0)->resident_count_after == 4);
    mgr.end_step();
}

static void test_demand_may_evict_next_only_when_no_outside() {
    auto mgr = make_fixture_mgr(2);
    mgr.begin_step(M({{0, {1, 2}}}), M({}));
    mgr.end_step();
    auto r = mgr.begin_step(M({{0, {3}}}), M({{0, {1, 2}}}));
    CHECK(r.demand_loads_total == 1);
    CHECK(r.evictions_total == 1);
    CHECK(r.evicted_next_predicted_total == 1);
    CHECK(r.working_set_guard_passed);
    CHECK(layer(r, 0)->evictions[0].evicted_expert == 1);
    mgr.end_step();
}

static void test_mtp_static() {
    auto mgr = make_fixture_mgr(4);
    auto r = mgr.begin_step(M({{40, {5, 6}}}), M({{40, {6, 7}}}));
    CHECK(r.copy_ops.empty());
    auto l40 = layer(r, kFixtureMtpLayer);
    CHECK(l40->static_gpu_resident);
    CHECK(l40->overlap_current_next == std::vector<uint16_t>({6}));
    CHECK(l40->next_slot_map.size() == 3);
    mgr.end_step();
}

static void test_loading_until_event() {
    auto mgr = make_fixture_mgr(4);
    auto r = mgr.begin_step(M({{0, {1}}}), M({{0, {2}}}));
    uint64_t ev = 0;
    for (auto & op : r.copy_ops)
        if (op.reason == CopyReason::Prefetch) ev = op.event_id;
    CHECK(ev != 0);
    CHECK(mgr.state().inflight_prefetch_uploads == 1);
    CHECK(mgr.state().inflight_upload_events == std::vector<uint64_t>({ev}));
    auto end = mgr.end_step();
    CHECK(end.loading_slots == 1);
    CHECK(end.ready_slots == 1);
    CHECK(end.inflight_prefetch_uploads == 1);
    auto done = mgr.complete_upload(ev);
    CHECK(done.promoted_to_ready);
    CHECK(done.inflight_remaining == 0);
    CHECK(mgr.state().loading_slots == 0);
    CHECK(mgr.state().ready_slots == 2);
    CHECK(mgr.state().completed_uploads_total == 1);
    auto again = mgr.complete_upload(ev);
    CHECK(again.already_completed);
}

static void test_demanded_loading_waits_event() {
    auto mgr = make_fixture_mgr(4);
    auto first = mgr.begin_step(M({{0, {1}}}), M({{0, {2}}}));
    uint64_t ev = 0;
    for (auto & op : first.copy_ops)
        if (op.reason == CopyReason::Prefetch) ev = op.event_id;
    mgr.end_step();
    auto second = mgr.begin_step(M({{0, {2}}}), M({}));
    CHECK(second.demand_hits_total == 1);
    CHECK(second.demand_loads_total == 0);
    CHECK(second.demand_inflight_waits_total == 1);
    CHECK(layer(second, 0)->inflight_demand_waits == std::vector<uint64_t>({ev}));
    CHECK(second.copy_ops.empty());
    CHECK(mgr.state().inflight_prefetch_uploads == 0);
    auto done = mgr.complete_upload(ev);
    CHECK(done.already_completed);
    mgr.end_step();
}

static void test_nexus_mode() {
    auto mgr = make_fixture_mgr(4);
    mgr.set_nexus_full_mapped("/tmp/nexus_expert_blob.bin", 4096);
    // After set, state reports nexus mapping and host counts switch.
    CHECK(mgr.state().host_tier_mapping == "nexus_full_mapped");
    CHECK(mgr.state().host_pinned_experts == 0);
    CHECK(mgr.state().host_mapped_experts == kFixtureMainLayers * kFixtureNumExperts);
    CHECK(mgr.state().host_mapped_bytes == 4096);
    auto r = mgr.begin_step(M({{0, {7}}}), M({{0, {8}}}));
    CHECK(r.host_tier_mapping == "nexus_full_mapped");
    for (auto & op : r.copy_ops) CHECK(op.source_memory_mode == "nexus_full_mapped");
    CHECK(r.copy_ops.size() == 2);
    mgr.complete_all_uploads();
    mgr.end_step();
}

static void test_streaming_matches_batch() {
    // Engine driver: begin_token(predicted), then plan_layer per reached layer.
    auto mgr = make_fixture_mgr(4);
    mgr.begin_token(M({{0, {2, 3}}}));
    auto a = mgr.plan_layer(0, {1, 2});
    CHECK(a.new_ops.size() == 3); // 2 demand + 1 prefetch
    CHECK(a.layer.pinned == std::vector<uint16_t>({1, 2}));
    mgr.plan_layer(1, {9});
    auto end = mgr.end_step();
    CHECK(end.in_use_slots == 0);
    // A second token reuses resident experts; demand hits.
    mgr.begin_token(M({}));
    auto b = mgr.plan_layer(0, {1, 2});
    CHECK(b.layer.demand_hits == 2);
    CHECK(b.layer.demand_loads == 0);
    mgr.end_step();
}

static void test_predicted_override_per_layer() {
    // Streaming engine: begin_token carries the step map, but each layer may
    // supply its own one-token-ahead forecast once routers reveal current.
    auto mgr = make_fixture_mgr(8);
    mgr.begin_token(M({{0, {99}}})); // stale/global prediction that must be ignored
    std::vector<uint16_t> next0 = {1, 2, 3};
    auto a = mgr.plan_layer(0, {1, 2}, &next0);
    // demand {1,2}: 2 loads; prefetch {1,2,3}: 1 new load (3); 99 never used.
    CHECK(a.layer.demand_loads == 2);
    CHECK(a.layer.prefetch_loads == 1);
    CHECK(a.layer.prefetch_hits == 2); // 1,2 overlap current
    CHECK(a.layer.evictions.empty());
    mgr.end_step();
    // Null override falls back to the begin_token map (99) on the next step.
    mgr.begin_token(M({{0, {99}}}));
    auto b = mgr.plan_layer(0, {1, 2});
    CHECK(b.layer.prefetch_loads == 1); // 99 prefetched
    mgr.end_step();
}

static void test_validation_errors() {
    auto mgr = make_fixture_mgr(4);
    bool threw = false;
    try { mgr.begin_step(M({{41, {1}}}), M({})); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    threw = false;
    try { mgr.begin_step(M({{0, {256}}}), M({})); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    // double begin
    mgr.begin_step(M({{0, {1}}}), M({}));
    threw = false;
    try { mgr.begin_step(M({{0, {2}}}), M({})); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    mgr.end_step();
}

int main() {
    test_overlap_and_prefetch();
    test_prefetch_no_evict_protected();
    test_demand_evict_lru_outside();
    test_demand_may_evict_next_only_when_no_outside();
    test_mtp_static();
    test_loading_until_event();
    test_demanded_loading_waits_event();
    test_nexus_mode();
    test_streaming_matches_batch();
    test_predicted_override_per_layer();
    test_validation_errors();
    if (g_fail == 0) { std::printf("ALL SLOT TESTS PASSED\n"); return 0; }
    std::printf("%d CHECK(S) FAILED\n", g_fail);
    return 1;
}
