// D-037 unit tests: flushSlotMapIfUnchanged skip/dirty semantics,
// legacy flushSlotMapAsync double-buffer contract, map_host pin lifecycle.
#include "../expert/expert_cache.hpp"
#include "../session/kv_page_store.hpp"
#include "w4_test_util.hpp"

#include <cstdlib>
#include <memory>
#include <vector>

using namespace si;

namespace {

ExpertCacheConfig makeTestCfg() {
    ExpertCacheConfig c;
    c.layer_ids = {0, 1};
    c.num_experts = 12;
    c.top_k = 3;
    c.hidden = 192;
    c.expert_ff = 96;
    c.w_type = 8;
    c.slots_per_layer = 8;
    return c;
}

struct TierGuard {
    std::vector<uint8_t> g, u, d;
    ExpertHostSource src;
};

// Buffers must outlive ExpertCache: caller owns TierGuard outside cache scope.
std::unique_ptr<TierGuard> makeTier(const ExpertCache & cache) {
    auto t = std::make_unique<TierGuard>();
    const size_t gu = cache.gateUpStride(), dn = cache.downStride();
    t->g.assign(12 * gu, 0x11);
    t->u.assign(12 * gu, 0x22);
    t->d.assign(12 * dn, 0x33);
    t->src.gate = t->g.data(); t->src.up = t->u.data(); t->src.down = t->d.data();
    t->src.gate_stride = gu; t->src.up_stride = gu; t->src.down_stride = dn;
    t->src.gate_type = 8; t->src.up_type = 8; t->src.down_type = 8;
    return t;
}

struct OuterHolder { std::vector<uint8_t> g, u, d; };
void test_unchanged_skip_and_legacy_contract() {
    auto storage = std::make_unique<OuterHolder>();
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCache cache(makeTestCfg(), be);
    const size_t gu = cache.gateUpStride(), dn = cache.downStride();
    storage->g.assign(12 * gu, 0x11); storage->u.assign(12 * gu, 0x22); storage->d.assign(12 * dn, 0x33);
    ExpertHostSource src{};
    src.gate = storage->g.data(); src.up = storage->u.data(); src.down = storage->d.data();
    src.gate_stride = gu; src.up_stride = gu; src.down_stride = dn;
    src.gate_type = 8; src.up_type = 8; src.down_type = 8;
    cache.setHostSource(0, src);

    const std::vector<uint16_t> cur1 = {1, 2, 3};
    cache.planLayer(0, cur1, nullptr);

    const int active_init = cache.slotMapActive(0);
    const uint64_t e1 = cache.flushSlotMapAsync(0);
    W4_CHECK(e1 != 0);
    W4_CHECK(cache.slotMapActive(0) != active_init);
    W4_CHECK(cache.pollSlotMap(0));

    const int active_before_skip = cache.slotMapActive(0);
    const uint64_t uploads_before_skip = cache.layerStats(0).slot_map_uploads;
    const auto host_snap = cache.slotMapHost(0);
    const uint64_t skip_ev = cache.flushSlotMapIfUnchanged(0);
    W4_CHECK_EQ(cache.slotMapActive(0), active_before_skip);
    W4_CHECK_EQ(cache.layerStats(0).slot_map_uploads, uploads_before_skip);
    W4_CHECK(cache.slotMapHost(0) == host_snap);
    if (skip_ev != 0) W4_CHECK(be->eventReady(skip_ev));

    const std::vector<uint16_t> cur2 = {4, 5, 6};
    cache.planLayer(0, cur2, nullptr);
    W4_CHECK_EQ(cache.layerStats(0).slot_map_uploads, uploads_before_skip);
    const uint64_t dirty_ev = cache.flushSlotMapIfUnchanged(0);
    W4_CHECK(dirty_ev != 0);
    W4_CHECK(cache.layerStats(0).slot_map_uploads > uploads_before_skip);
    W4_CHECK(be->eventSync(dirty_ev));
    W4_CHECK(cache.pollSlotMap(0));

    const int32_t * dm = cache.slotMapDevice(0);
    const auto & hm = cache.slotMapHost(0);
    W4_CHECK(dm != nullptr);
    for (size_t i = 0; i < hm.size(); ++i) W4_CHECK_EQ(int(dm[i]), int(hm[i]));

    const int active_after_dirty = cache.slotMapActive(0);
    const uint64_t uploads_after_dirty = cache.layerStats(0).slot_map_uploads;
    cache.flushSlotMapIfUnchanged(0);
    W4_CHECK_EQ(cache.slotMapActive(0), active_after_dirty);
    W4_CHECK_EQ(cache.layerStats(0).slot_map_uploads, uploads_after_dirty);
    cache.endStep();
}

void test_unknown_layer_returns_zero() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCache cache(makeTestCfg(), be);
    W4_CHECK_EQ(cache.flushSlotMapIfUnchanged(99), uint64_t(0));
}

} // namespace

void test_async_demand_env_opt_out() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCacheConfig cfg = makeTestCfg();
    cfg.async_demand_loads = true;
    setenv("SI_W5_EXPERT_ASYNC_DEMAND", "0", 1);
    {
        ExpertCache cache(cfg, be);
        W4_CHECK(!cache.asyncDemandLoads());
    }
    unsetenv("SI_W5_EXPERT_ASYNC_DEMAND");
    {
        ExpertCacheConfig cfg2 = makeTestCfg();
        ExpertCache cache(cfg2, be);
        W4_CHECK(!cache.asyncDemandLoads());  // struct default unchanged
    }
}

int main() {
    // Legacy double-buffer map-upload contract: keep Mode A's compute-stream
    // ring (default on) out of this legacy-path test.
    setenv("SI_W5_MODE_A", "0", 1);
    test_async_demand_env_opt_out();
    test_unchanged_skip_and_legacy_contract();
    test_unknown_layer_returns_zero();
    std::printf("test_moe_slotmap_opt: ALL PASSED\n");
    return 0;
}
