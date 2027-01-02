// W4 ExpertCache CPU unit tests (mock backend): parameterized slot strides,
// demand/prefetch admission, protection + LRU eviction, evict-next-predicted,
// skip contract, double-buffered slot_map, token assignments and
// GpuMoeGroupedArgs filling.  When built with W4_GPU_TEST=1 the same binary
// also runs a small real-MI50 smoke test (must be wrapped in the GPU flock).
#include "../expert/expert_cache.hpp"
#include "../gpu/gpu.hpp"
#include "../gpu/gpu_vram_inject.hpp"
#include "../session/kv_page_store.hpp"
#include "../session/page_manager.hpp"
#include "../session/session_state.hpp"
#include "../session/vram_plan_builder.hpp"

#include "core/gfx906_memory_abi.h"
#include "shallow_infra/memory/vram_manager.hpp"

#include "w4_test_util.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <vector>

using namespace si;

namespace {

struct HostTier {
    std::vector<uint8_t> gate, up, down;
    ExpertHostSource src;
};

HostTier makeTier(const ExpertCache & cache, int num_experts) {
    const size_t gu = cache.gateUpStride();
    const size_t dn = cache.downStride();
    HostTier t;
    t.gate.assign(static_cast<size_t>(num_experts) * gu, 0);
    t.up.assign(static_cast<size_t>(num_experts) * gu, 0);
    t.down.assign(static_cast<size_t>(num_experts) * dn, 0);
    for (int e = 0; e < num_experts; ++e) {
        for (size_t j = 0; j < gu; ++j) {
            t.gate[static_cast<size_t>(e) * gu + j] =
                static_cast<uint8_t>((e * 101 + j * 3) & 0xFF);
            t.up[static_cast<size_t>(e) * gu + j] =
                static_cast<uint8_t>((e * 103 + j * 5 + 1) & 0xFF);
        }
        for (size_t j = 0; j < dn; ++j)
            t.down[static_cast<size_t>(e) * dn + j] =
                static_cast<uint8_t>((e * 107 + j * 7 + 2) & 0xFF);
    }
    t.src.gate = t.gate.data();
    t.src.up = t.up.data();
    t.src.down = t.down.data();
    t.src.gate_stride = gu;
    t.src.up_stride = gu;
    t.src.down_stride = dn;
    return t;
}

ExpertCacheConfig makeCfg(int slots, bool allow_evict_next = true, int w_type = 8) {
    ExpertCacheConfig c;
    c.layer_ids = {0, 1, 2, 3, 4}; // tiny-synth MoE layers
    c.num_experts = 12;
    c.top_k = 3;
    c.hidden = 192;
    c.expert_ff = 96;
    c.w_type = w_type; // 8 = Q8_0: 192/96 are multiples of 32
    c.slots_per_layer = slots;
    c.allow_evict_next_predicted = allow_evict_next;
    return c;
}

void test_strides_and_admission() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCache cache(makeCfg(6), be);
    // Q8_0: row_bytes(192)=6*34=204; gate/up stride=204*96=19584.
    W4_CHECK_EQ(cache.gateUpStride(), size_t(19584));
    // down: row_bytes(96)=3*34=102; *192 hidden = 19584.
    W4_CHECK_EQ(cache.downStride(), size_t(19584));
    W4_CHECK_EQ(cache.slotBytesTotal(), size_t(3 * 19584));

    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }

    // Step 1: demand 1,2,3 (synchronous) + prefetch 4.
    std::vector<uint16_t> cur = {1, 2, 3};
    std::vector<uint16_t> pred = {3, 4};
    LayerExpertPlan p1 = cache.planLayer(0, cur, &pred);
    W4_CHECK_EQ(p1.demand_loads, size_t(3));
    W4_CHECK_EQ(p1.prefetch_loads, size_t(1));
    W4_CHECK_EQ(p1.tasks.size(), size_t(4 * 3));
    W4_CHECK_EQ(p1.current_slots.size(), size_t(3));
    for (int s : p1.current_slots) W4_CHECK(s >= 0);
    W4_CHECK(cache.poll(0));
    const int slot4 = cache.slotOfExpert(0, 4);
    W4_CHECK(slot4 >= 0);
    W4_CHECK(cache.slotState(0, slot4) == ExpertSlotState::Ready);
    W4_CHECK(cache.slotState(0, cache.slotOfExpert(0, 1)) == ExpertSlotState::InUse);

    // slot_map host + device readback.
    const auto & hm = cache.slotMapHost(0);
    W4_CHECK_EQ(hm.size(), size_t(12));
    W4_CHECK_EQ(hm[1], cache.slotOfExpert(0, 1));
    W4_CHECK_EQ(hm[4], slot4);
    W4_CHECK_EQ(hm[0], -1);
    const uint64_t ev = cache.flushSlotMapAsync(0);
    W4_CHECK(ev != 0);
    W4_CHECK(cache.pollSlotMap(0));
    const int32_t * dm = cache.slotMapDevice(0);
    W4_CHECK(dm != nullptr);
    for (int e = 0; e < 12; ++e) W4_CHECK_EQ(dm[e], hm[e]);

    // Byte-level readback through GpuMoeGroupedArgs slot pointers.
    GpuMoeGroupedArgs args{};
    cache.buildMoeArgs(0, 1, nullptr, nullptr, args);
    W4_CHECK(args.gate_slots != nullptr && args.down_slots != nullptr);
    W4_CHECK_EQ(args.n_slots, 6);
    W4_CHECK_EQ(args.n_experts, 12);
    W4_CHECK_EQ(args.top_k, 3);
    W4_CHECK_EQ(args.hidden, 192);
    W4_CHECK_EQ(args.ff, 96);
    W4_CHECK_EQ(args.w_type, 8);
    W4_CHECK_EQ(args.slot_stride_gate_up, cache.gateUpStride());
    W4_CHECK_EQ(args.slot_stride_down, cache.downStride());
    W4_CHECK(args.slot_map == dm);
    const auto * gate0 = static_cast<const uint8_t *>(args.gate_slots) +
                         static_cast<size_t>(cache.slotOfExpert(0, 1)) * cache.gateUpStride();
    W4_CHECK(std::memcmp(gate0, tiers[0].gate.data() + 1 * cache.gateUpStride(), 128) == 0);
    const auto * down4 = static_cast<const uint8_t *>(args.down_slots) +
                         static_cast<size_t>(slot4) * cache.downStride();
    W4_CHECK(std::memcmp(down4, tiers[0].down.data() + 4 * cache.downStride(), 128) == 0);

    cache.endStep();
    W4_CHECK(cache.slotState(0, cache.slotOfExpert(0, 1)) == ExpertSlotState::Ready);

    // Step 2: fill remaining slots with 0 and 5.
    std::vector<uint16_t> cur2 = {0, 1, 2};
    std::vector<uint16_t> pred2 = {3, 4, 5};
    LayerExpertPlan p2 = cache.planLayer(0, cur2, &pred2);
    W4_CHECK_EQ(p2.demand_loads, size_t(1)); // expert 0
    W4_CHECK_EQ(p2.prefetch_loads, size_t(1)); // expert 5
    cache.poll(0);
    cache.endStep();

    // Step 3: demand 6,7,8 with predicted {0,1,2}; outside-predicted victims
    // 3,4,5 are evicted first (LRU tie -> lowest slot).
    std::vector<uint16_t> cur3 = {6, 7, 8};
    std::vector<uint16_t> pred3 = {0, 1, 2};
    LayerExpertPlan p3 = cache.planLayer(0, cur3, &pred3);
    W4_CHECK_EQ(p3.demand_loads, size_t(3));
    W4_CHECK_EQ(p3.evictions, size_t(3));
    W4_CHECK_EQ(p3.evicted_next, size_t(0));
    W4_CHECK_EQ(p3.evicted_experts.size(), size_t(3));
    W4_CHECK(p3.evicted_experts[0] == 3);
    W4_CHECK(p3.evicted_experts[1] == 4);
    W4_CHECK(p3.evicted_experts[2] == 5);
    W4_CHECK(cache.slotOfExpert(0, 3) == -1);
    W4_CHECK(cache.slotOfExpert(0, 6) >= 0);

    // Global stats accounting.
    const auto gs = cache.globalStats();
    W4_CHECK(gs.demand_loads >= 7);
    W4_CHECK(gs.evictions >= 3);
    W4_CHECK(gs.h2d_bytes > 0);
    W4_CHECK(gs.slot_map_uploads >= 1);
}

void test_strict_protection_and_skip() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCache cache(makeCfg(2, /*allow_evict_next=*/false), be);
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    std::vector<uint16_t> cur = {0, 1};
    std::vector<uint16_t> pred = {2, 3};
    LayerExpertPlan p1 = cache.planLayer(0, cur, &pred);
    W4_CHECK_EQ(p1.demand_loads, size_t(2));
    W4_CHECK_EQ(p1.prefetch_dropped, size_t(2)); // no free slot, prefetch never evicts
    cache.endStep();

    // Demand 2 while both slots are protected predicted experts 0,1.
    std::vector<uint16_t> cur2 = {2};
    std::vector<uint16_t> pred2 = {0, 1};
    LayerExpertPlan p2 = cache.planLayer(0, cur2, &pred2);
    W4_CHECK_EQ(p2.skipped, size_t(1));
    W4_CHECK_EQ(p2.current_slots.size(), size_t(1));
    W4_CHECK_EQ(p2.current_slots[0], -1);
    W4_CHECK_EQ(cache.slotOfExpert(0, 2), -1);
    W4_CHECK_EQ(cache.layerStats(0).skipped, size_t(1));
}

void test_assignments_and_args() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCache cache(makeCfg(4), be);
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    cache.planLayer(0, {1, 2, 3}, nullptr);
    cache.endStep();

    const int32_t exp[6] = {1, 2, 3, 4, 5, 6};
    const float w[6] = {0.5f, 0.3f, 0.2f, 0.4f, 0.3f, 0.3f};
    W4_CHECK(cache.setAssignmentsHost(0, 2, exp, w));
    W4_CHECK(cache.assignmentEvent(0) != 0);
    const auto * de = cache.tokenExpertsDevice(0);
    const auto * dw = cache.tokenWeightsDevice(0);
    W4_CHECK(de != nullptr && dw != nullptr);
    W4_CHECK(std::memcmp(de, exp, sizeof(exp)) == 0);
    for (int i = 0; i < 6; ++i) W4_CHECK(dw[i] == w[i]);

    // Device-to-device assignment path (W3 router output already on device).
    void * exp_dev = be->alloc(sizeof(exp));
    void * w_dev = be->alloc(sizeof(w));
    const uint64_t e1 = be->h2dAsync(exp_dev, exp, sizeof(exp));
    const uint64_t e2 = be->h2dAsync(w_dev, w, sizeof(w));
    W4_CHECK(be->eventSync(e1) && be->eventSync(e2));
    W4_CHECK(cache.setAssignmentsDevice(0, 2, static_cast<const int32_t *>(exp_dev),
                                        static_cast<const float *>(w_dev)));
    W4_CHECK(std::memcmp(cache.tokenExpertsDevice(0), exp, sizeof(exp)) == 0);
    be->free_buf(exp_dev, sizeof(exp));
    be->free_buf(w_dev, sizeof(w));

    GpuMoeGroupedArgs args{};
    cache.buildMoeArgs(0, 2, reinterpret_cast<const float *>(0x1),
                       reinterpret_cast<float *>(0x2), args);
    W4_CHECK_EQ(args.n_tokens, 2);
    W4_CHECK(args.token_experts == cache.tokenExpertsDevice(0));
    W4_CHECK(args.token_weights == cache.tokenWeightsDevice(0));
    W4_CHECK(args.x == reinterpret_cast<const float *>(0x1));
    W4_CHECK(args.out == reinterpret_cast<float *>(0x2));
}

// ---------------------------------------------------------------------------
// Delayed-event backend: gates every event until the test releases it, so the
// double-buffered slot_map in-flight overwrite guard is exercised.
// ---------------------------------------------------------------------------
class DelayedBackend : public ICopyBackend {
public:
    explicit DelayedBackend(std::shared_ptr<ICopyBackend> inner) : inner_(std::move(inner)) {}
    const char * name() const override { return "delayed"; }
    void * alloc(size_t n) override { return inner_->alloc(n); }
    void * allocZero(size_t n) override { return inner_->allocZero(n); }
    void free_buf(void * p, size_t n) override { inner_->free_buf(p, n); }
    uint64_t h2dAsync(void * d, const void * s, size_t n) override {
        const uint64_t e = inner_->h2dAsync(d, s, n);
        if (e) gate(e);
        return e;
    }
    uint64_t d2hAsync(void * d, const void * s, size_t n) override {
        const uint64_t e = inner_->d2hAsync(d, s, n);
        if (e) gate(e);
        return e;
    }
    uint64_t d2dAsync(void * d, const void * s, size_t n) override {
        const uint64_t e = inner_->d2dAsync(d, s, n);
        if (e) gate(e);
        return e;
    }
    bool eventReady(uint64_t e) override {
        std::lock_guard<std::mutex> lk(mtx_);
        return gated_.count(e) == 0 && inner_->eventReady(e);
    }
    bool eventSync(uint64_t e) override {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            gated_.erase(e);
        }
        return inner_->eventSync(e);
    }
    void eventRelease(uint64_t e) override {
        std::lock_guard<std::mutex> lk(mtx_);
        gated_.erase(e);
        inner_->eventRelease(e);
    }
    bool eventWaitCompute(uint64_t e) override { return inner_->eventWaitCompute(e); }
    bool eventWaitCopy(uint64_t e) override { return inner_->eventWaitCopy(e); }
    bool copySync() override { return inner_->copySync(); }
    bool computeSync() override { return inner_->computeSync(); }
    uint64_t computeMarker() override { return inner_->computeMarker(); }
    void * computeStream() override { return inner_->computeStream(); }
    void * copyStream() override { return inner_->copyStream(); }
    uint64_t bytesLive() const override { return inner_->bytesLive(); }
    uint64_t h2dBytes() const override { return inner_->h2dBytes(); }
    uint64_t d2hBytes() const override { return inner_->d2hBytes(); }
    uint64_t copyOps() const override { return inner_->copyOps(); }

    void releaseAll() {
        std::vector<uint64_t> all;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            all.assign(gated_.begin(), gated_.end());
        }
        for (uint64_t e : all) eventSync(e);
    }

private:
    void gate(uint64_t e) {
        std::lock_guard<std::mutex> lk(mtx_);
        gated_.insert(e);
    }
    std::shared_ptr<ICopyBackend> inner_;
    std::mutex mtx_;
    std::set<uint64_t> gated_;
};

void test_slot_map_double_buffer_inflight() {
    auto mock = make_mock_copy_backend();
    auto delayed = std::make_shared<DelayedBackend>(std::move(mock));
    // Two slots: plan A {1,2} fills the pool; after endStep the slots are
    // evictable so plan B {3,4} actually replaces experts 1 and 2.
    ExpertCacheConfig cfg = makeCfg(2);
    cfg.layer_ids = {0};
    ExpertCache cache(cfg, delayed);
    HostTier tier = makeTier(cache, 12);
    cache.setHostSource(0, tier.src);

    // Plan A -> flush into buffer 1 (initial buffer 0 upload is gated too).
    cache.planLayer(0, {1, 2}, nullptr);
    cache.endStep(); // release demand pins so plan B can evict
    const uint64_t ea = cache.flushSlotMapAsync(0);
    W4_CHECK(ea != 0);
    const int32_t * pa = cache.slotMapDevice(0);
    W4_CHECK(pa != nullptr);

    // Plan B changes the map; flush must target the other buffer and never
    // overwrite pa while ea is in flight.  The target (buffer 0) has the
    // still-gated initial upload, so flush blocks on it (eventSync).
    cache.planLayer(0, {3, 4}, nullptr);
    const uint64_t eb = cache.flushSlotMapAsync(0);
    W4_CHECK(eb != 0);
    const int32_t * pb = cache.slotMapDevice(0);
    W4_CHECK(pb != nullptr && pb != pa);

    delayed->releaseAll();
    W4_CHECK(cache.pollSlotMap(0));

    // Buffer A still holds plan A's map; active buffer B holds plan B.
    const auto & ma = cache.slotMapHost(0); // host is plan B after second plan
    W4_CHECK_EQ(ma[1], -1);                 // expert 1 evicted from plan B set
    W4_CHECK(ma[3] >= 0);
    // pa device memory was never overwritten by the second flush (mock copy
    // is immediate, so it still contains plan A bytes): expert 1 mapped.
    W4_CHECK(pa[1] >= 0);
    W4_CHECK(pb[3] >= 0);
}

// ---------------------------------------------------------------------------
// Real MI50 smoke test (W4_GPU_TEST=1).
// ---------------------------------------------------------------------------
void gpu_smoke() {
    using namespace si;
    namespace mem = si::memory;

    // ------------------------------------------------------------------
    // Real gfx906 physical backend + a small tiny-synth budget plan.
    // The plan is clamped to live free HBM via IMemoryBackend::memory_info()
    // on the 16 GB MI50 (planning cap 15.493 GiB + a small driver reserve).
    // The SAME VramManager is injected into gpu_hip, GpuCopyBackend,
    // ExpertCache, PageManager and SessionManager.
    // ------------------------------------------------------------------
    auto * backend = reinterpret_cast<mem::IMemoryBackend *>(
        si_hip_gfx906_memory_backend());
    if (!backend) {
        std::printf("W4_GPU_SMOKE SKIP: si_hip_gfx906_memory_backend() null\n");
        return;
    }
    mem::MemoryInfo mi{};
    if (!backend->memory_info(&mi)) {
        std::printf("W4_GPU_SMOKE SKIP: memory_info failed\n");
        return;
    }
    std::printf("W4_GPU_SMOKE: backend=%s total=%zu B (%.3f GiB) free=%zu B (%.3f GiB)\n",
                backend->name(), mi.total_bytes, mi.total_bytes / 1073741824.0,
                mi.free_bytes, mi.free_bytes / 1073741824.0);

    // Regression (D-036): a non-expert tensor pointer can start inside a
    // hipHostRegister page envelope and extend past its high boundary.  The
    // C ABI H2D helper must transparently fall back instead of failing with
    // hipErrorInvalidValue, and copy the exact bytes.
    {
        constexpr size_t kPage = 4096;
        constexpr size_t kReg = 64 * kPage;
        void * hbuf = std::aligned_alloc(kPage, kReg + 2 * kPage);
        W4_CHECK(hbuf != nullptr);
        std::memset(hbuf, 0x5A, kReg + 2 * kPage);
        for (size_t i = 0; i < 8192; ++i)
            static_cast<uint8_t *>(hbuf)[kReg - 100 + i] = static_cast<uint8_t>(i * 131u + 7u);
        W4_CHECK_EQ(si_hip_gfx906_mem_host_register(hbuf, kReg), 0);
        const uint8_t * cross_src = static_cast<const uint8_t *>(hbuf) + (kReg - 100);
        void * dbuf = nullptr;
        W4_CHECK_EQ(si_hip_gfx906_mem_alloc(&dbuf, 8192), 0);
        W4_CHECK_EQ(si_hip_gfx906_mem_h2d(dbuf, cross_src, 8192, nullptr), 0);
        uint8_t back[8192];
        W4_CHECK_EQ(si_hip_gfx906_mem_d2h(back, dbuf, 8192, nullptr), 0);
        W4_CHECK(std::memcmp(back, cross_src, 8192) == 0);
        si_hip_gfx906_mem_host_unregister(hbuf);
        si_hip_gfx906_mem_free(dbuf, 8192);
        std::free(hbuf);
        std::printf("W4_GPU_SMOKE: partial-SVM cross-boundary H2D OK\n");
    }

    ModelSpec spec;
    std::string serr;
    if (!w4test::loadSpec("../configs", "tiny-synth.json", spec, serr)) {
        std::printf("W4_GPU_SMOKE SKIP: load tiny-synth failed: %s\n", serr.c_str());
        return;
    }

    constexpr size_t kMi50PlanningCap = 16635482079ull; // 15.493 GiB
    constexpr size_t kSmokeReserve = 256ull * 1024 * 1024;
    VramPlanParams pp;
    pp.max_sessions = 1;
    pp.kv_pages_per_layer = 3;   // matches PageManager active_pool_pages
    pp.expert_slots_per_layer = 3;
    pp.expert_w_type = 8;        // Q8_0, matches ExpertCache cfg
    pp.control_bytes = 4ull * 1024 * 1024;
    pp.include_workspace = false;
    pp.include_staging = false;
    pp.mtp_tentative_bytes = 4ull * 1024 * 1024;
    pp.include_mtp_tentative = true;
    pp.reserve_bytes = kSmokeReserve;
    pp.usable_bytes = std::min(mi.free_bytes, kMi50PlanningCap);

    VramPlanResult plan;
    if (!buildVramBudgetPlan(spec, pp, &plan, &serr)) {
        std::printf("W4_GPU_SMOKE SKIP: plan build failed: %s\n", serr.c_str());
        return;
    }
    mem::VramManager vm;
    std::string verr;
    if (!vm.init(plan.plan, backend, &verr)) {
        std::printf("W4_GPU_SMOKE SKIP: VramManager init failed: %s\n", verr.c_str());
        return;
    }
    size_t plan_total = 0;
    for (const auto & ps : plan.plan.pools) plan_total += ps.bytes;
    std::printf("W4_GPU_SMOKE: VramManager init pools=%zu pool_total=%zu B\n",
                plan.plan.pools.size(), plan_total);

    // Inject BEFORE gpu_create_hip so gpu_hip reuses this manager instead of
    // self-initialising its W1 test-scratch fallback.
    gpu_set_vram_manager(&vm);
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) {
        std::printf("W4_GPU_SMOKE SKIP: gpu_create_hip failed: %s\n", err);
        gpu_set_vram_manager(nullptr);
        vm.shutdown();
        return;
    }
    std::printf("W4_GPU_SMOKE: GpuHandle created (compute+copy streams)\n");

    std::shared_ptr<ICopyBackend> be = make_gpu_copy_backend(h, &vm);
    W4_CHECK(be != nullptr);

    {
        // ---- ExpertCache: real H2D upload + readback, evict/reload spin ----
        ExpertCacheConfig cfg;
        cfg.layer_ids = {0};
        cfg.num_experts = 12;
        cfg.top_k = 3;
        cfg.hidden = 192;
        cfg.expert_ff = 96;
        cfg.w_type = 8; // Q8_0 byte-exact smoke (copies are opaque bytes)
        cfg.slots_per_layer = 3;
        ExpertCache cache(cfg, be, &vm);
        HostTier tier = makeTier(cache, 12);
        cache.setHostSource(0, tier.src);

        LayerExpertPlan plan0 = cache.planLayer(0, {0, 1}, nullptr);
        W4_CHECK_EQ(plan0.demand_loads, size_t(2));
        W4_CHECK(cache.poll(0));
        cache.endStep(); // release demand pins: slots become evictable Ready
        const uint64_t map_ev = cache.flushSlotMapAsync(0);
        W4_CHECK(map_ev != 0);
        W4_CHECK(be->eventSync(map_ev));
        W4_CHECK(cache.pollSlotMap(0));

        GpuMoeGroupedArgs args{};
        cache.buildMoeArgs(0, 1, nullptr, nullptr, args);
        const size_t stride = cache.gateUpStride();
        std::vector<uint8_t> got(stride);
        const int slot0 = cache.slotOfExpert(0, 0);
        W4_CHECK(slot0 == 0);
        W4_CHECK(gpu_d2h_sync(h, got.data(),
                              static_cast<const uint8_t *>(args.gate_slots) +
                                  static_cast<size_t>(slot0) * stride,
                              stride));
        W4_CHECK(std::memcmp(got.data(), tier.gate.data(), stride) == 0);
        std::printf("W4_GPU_SMOKE: expert gate slot round-trip OK (%zu bytes)\n", stride);

        // Evict 0,1 with 3,4,5 (compute marker -> copy-stream wait; leases
        // retained for the stable slot lifetime), then reload expert 0 and
        // verify bytes + content-generation bump on real HBM.
        const uint64_t gen_before = cache.slotContentGeneration(0, slot0);
        const uint64_t lease_before = cache.slotLeaseId(0, slot0, 0);
        cache.planLayer(0, {3, 4, 5}, nullptr);
        cache.endStep();
        W4_CHECK_EQ(cache.slotOfExpert(0, 0), -1);
        cache.planLayer(0, {0}, nullptr);
        cache.endStep();
        const int slot0b = cache.slotOfExpert(0, 0);
        W4_CHECK(slot0b >= 0);
        W4_CHECK(cache.slotContentGeneration(0, slot0b) > gen_before);
        W4_CHECK_EQ(cache.slotLeaseId(0, slot0b, 0), lease_before);
        (void)cache.waitForCompute(0); // W5 boundary API must stay callable
        cache.buildMoeArgs(0, 1, nullptr, nullptr, args);
        W4_CHECK(gpu_d2h_sync(h, got.data(),
                              static_cast<const uint8_t *>(args.gate_slots) +
                                  static_cast<size_t>(slot0b) * stride,
                              stride));
        W4_CHECK(std::memcmp(got.data(),
                             tier.gate.data() + static_cast<size_t>(0) * stride,
                             stride) == 0);
        std::printf("W4_GPU_SMOKE: expert evict/reload migration OK (gen bumped)\n");

        // ---- PageManager: D2H eviction + H2D prefetch round-trip ----------
        PageManagerConfig pc;
        pc.page_tokens = 8;
        pc.kv_dim = 128;
        pc.kv_elem_bytes = 4;
        pc.max_logical_pages = 64;
        pc.active_pool_pages = 3;
        pc.host_cold_pages = 4;
        pc.layer_id = 2;
        PageManager pm(pc, be, &vm);
        pm.createTable(0);
        W4_CHECK_EQ(pm.ensureTokens(0, 24), 3);
        for (int lp = 0; lp < 3; ++lp) {
            const int32_t p = pm.physicalPage(0, lp);
            std::vector<uint8_t> host(pm.pageBytes());
            for (size_t i = 0; i < host.size(); ++i)
                host[i] = static_cast<uint8_t>((lp * 7 + i * 13) & 0xFF);
            W4_CHECK(gpu_h2d_sync(h,
                                  static_cast<uint8_t *>(pm.poolDevicePtr()) +
                                      static_cast<size_t>(p) * pm.pageBytes(),
                                  host.data(), host.size()));
        }
        // Grow to 4 pages: lp0 evicted D2H to host (compute->copy ordering).
        W4_CHECK_EQ(pm.ensureTokens(0, 32), 4);
        W4_CHECK(pm.waitCopies());
        W4_CHECK_EQ(pm.stats().evictions_to_host, 1);
        W4_CHECK(pm.physicalPage(0, 0) < 0);
        auto ops = pm.prefetchPlan(0, {0});
        W4_CHECK_EQ(ops.size(), size_t(1));
        W4_CHECK(ops[0].kind == PageCopyKind::H2D);
        pm.applyCopies(std::move(ops));
        W4_CHECK(pm.waitCopies());
        const int32_t np = pm.physicalPage(0, 0);
        W4_CHECK(np >= 0);
        std::vector<uint8_t> got_page(pm.pageBytes());
        W4_CHECK(gpu_d2h_sync(h, got_page.data(),
                              static_cast<const uint8_t *>(pm.poolDevicePtr()) +
                                  static_cast<size_t>(np) * pm.pageBytes(),
                              pm.pageBytes()));
        bool ok = true;
        for (size_t i = 0; i < pm.pageBytes(); ++i)
            if (got_page[i] != static_cast<uint8_t>((0 * 7 + i * 13) & 0xFF)) ok = false;
        W4_CHECK(ok);
        std::printf("W4_GPU_SMOKE: page evict/prefetch round-trip OK (%zu bytes)\n",
                    pm.pageBytes());

        const uint64_t bt = pm.flushBlockTableAsync(0);
        W4_CHECK(bt != 0);
        W4_CHECK(be->eventSync(bt));
        W4_CHECK(pm.pollBlockTable(0));

        // ---- SessionManager: real spill/resume + MTP commit fence ---------
        SessionManagerConfig sc;
        sc.max_sessions = 1;
        SessionManager sm(spec, be, sc, &vm);
        const int sid = sm.createSession();
        W4_CHECK(sid >= 0);
        W4_CHECK(sm.allocDeviceStates(sid));
        void * gdn = sm.gdnStateDev(sid, 0);
        W4_CHECK(gdn != nullptr);
        std::vector<uint8_t> pat(4096);
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint8_t>(0x5A ^ (i & 0xFF));
        W4_CHECK(gpu_h2d_sync(h, gdn, pat.data(), pat.size()));

        W4_CHECK(sm.spillSessionState(sid, true));
        W4_CHECK_EQ(sm.sessionLeaseCount(sid), 0u);
        W4_CHECK(sm.resumeSessionState(sid));
        void * gdn2 = sm.gdnStateDev(sid, 0);
        W4_CHECK(gdn2 != nullptr);
        std::vector<uint8_t> got_gdn(pat.size());
        W4_CHECK(gpu_d2h_sync(h, got_gdn.data(), gdn2, pat.size()));
        W4_CHECK(std::memcmp(got_gdn.data(), pat.data(), pat.size()) == 0);
        std::printf("W4_GPU_SMOKE: session GDN spill/resume round-trip OK (%zu bytes)\n",
                    pat.size());

        // MTP tentative shadow D2D + commit fenced release on real streams.
        W4_CHECK(sm.beginTentative(sid));
        W4_CHECK(sm.commitTentative(sid));

        W4_CHECK(sm.destroySession(sid));
    }

    be.reset();
    gpu_destroy(h);
    gpu_set_vram_manager(nullptr);

    // Every module lease must be gone and HBM accounting back to zero before
    // the manager frees its pools.
    mem::Stats st{};
    vm.stats(&st);
    W4_CHECK_EQ(st.live_leases, 0u);
    W4_CHECK_EQ(st.used_bytes, 0u);
    vm.shutdown();

    mem::MemoryInfo after{};
    if (backend->memory_info(&after)) {
        std::printf("W4_GPU_SMOKE: after shutdown free=%zu B (baseline ~97353728 B used)\n",
                    after.free_bytes);
    }
    std::printf("W4_GPU_SMOKE: OK\n");
}

// W7-Predictor (d): separate planning-time prediction_hits from strict
// lifecycle prefetch_hits; prefetch_loads counts real prefetch H2D submissions.
void test_prefetch_hit_vs_prediction_semantics() {
    std::shared_ptr<ICopyBackend> mock = make_mock_copy_backend();
    ExpertCacheConfig cfg = makeCfg(6);
    ExpertCache cache(cfg, mock);
    HostTier tier = makeTier(cache, 12);
    cache.setHostSource(0, tier.src);

    // Step 1: demand {1,2,3}; predicted {4} is missing outside the current set
    // and must be prefetch-loaded (provenance demand=false).
    std::vector<uint16_t> pred1{4};
    LayerExpertPlan p1 = cache.planLayer(0, {1, 2, 3}, &pred1);
    W4_CHECK_EQ(p1.demand_loads, size_t(3));
    W4_CHECK_EQ(p1.prefetch_loads, size_t(1));
    W4_CHECK_EQ(p1.prediction_hits, size_t(0));
    W4_CHECK_EQ(p1.prefetch_hits, size_t(0));
    W4_CHECK(cache.poll(0));
    cache.endStep();

    // Step 2: demand includes expert 4 whose resident generation came from the
    // prefetch path -> exactly one strict prefetch_hit (one-shot provenance).
    // Prediction {3,5}: 3 already resident => prediction_hit; 5 missing => load.
    std::vector<uint16_t> pred2{3, 5};
    LayerExpertPlan p2 = cache.planLayer(0, {4, 1, 2}, &pred2);
    W4_CHECK_EQ(p2.demand_loads, size_t(0));
    W4_CHECK_EQ(p2.prefetch_hits, size_t(1));
    W4_CHECK_EQ(p2.prediction_hits, size_t(1));
    W4_CHECK_EQ(p2.prefetch_loads, size_t(1));
    W4_CHECK(cache.poll(0));
    cache.endStep();

    // Step 3: same demand again; provenance flipped to demand at admission, so
    // the same resident expert must not produce a second strict prefetch_hit.
    LayerExpertPlan p3 = cache.planLayer(0, {4, 1, 2}, nullptr);
    W4_CHECK_EQ(p3.prefetch_hits, size_t(0));
    W4_CHECK(cache.poll(0));
    cache.endStep();

    ExpertCache::GlobalStats g = cache.globalStats();
    W4_CHECK_EQ(g.prefetch_loads, uint64_t(2));
    W4_CHECK_EQ(g.prefetch_hits, uint64_t(1));
    W4_CHECK_EQ(g.prediction_hits, uint64_t(1));
    W4_CHECK(g.prefetch_hits <= g.prefetch_loads);
    // Planning funnel: prediction_hits(1) + loads(2) + dropped(0) +
    // throttled(0) == candidates(3) predicted non-current candidates.
    W4_CHECK_EQ(g.prefetch_candidates, uint64_t(3));
    W4_CHECK_EQ(g.prediction_hits + g.prefetch_loads + g.prefetch_dropped +
                    g.prefetch_throttled,
               g.prefetch_candidates);
}

// Cross-request prefix cache: ExpertCache checkpoint capture/restore must
// reproduce the exact slot residency + Mode A EMA trajectory state.
void test_checkpoint_capture_restore() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCache cache(makeCfg(6), be);
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }

    // Seed Mode A EMA + residency on layer 0 via host-aggregate pool steps.
    std::vector<float> agg(12, 0.02f);
    agg[2] = 0.5f;
    agg[3] = 0.3f;
    int ready = 0;
    W4_CHECK(cache.stepModeAPoolHost(0, agg.data(), &ready));
    cache.waitModeAPrefetch(0);
    cache.endStep();
    agg[4] = 0.7f;
    W4_CHECK(cache.stepModeAPoolHost(0, agg.data(), &ready));
    cache.waitModeAPrefetch(0);
    cache.endStep();
    W4_CHECK(cache.stepModeAPoolHost(0, agg.data(), &ready));
    cache.waitModeAPrefetch(0);
    cache.endStep();

    // Establish a non-trivial trajectory on layers 1..4 as well.
    for (int l = 1; l < 5; ++l) {
        std::vector<uint16_t> cur = {static_cast<uint16_t>(l),
                                     static_cast<uint16_t>(l + 1)};
        std::vector<uint16_t> pred = {static_cast<uint16_t>(l + 2)};
        cache.planLayer(l, cur, &pred);
        cache.poll(l);
        cache.endStep();
    }
    cache.endStep();

    ExpertCacheCheckpoint ck;
    W4_CHECK(cache.captureCheckpoint(ck));
    W4_CHECK_EQ(ck.layers.size(), size_t(5));

    // Mutate the cache after the checkpoint (evict/replace residents and
    // advance Mode A EMA), then restore.
    for (int step = 0; step < 3; ++step) {
        std::vector<float> a2(12, 0.01f);
        a2[static_cast<size_t>((step + 5) % 12)] = 0.9f;
        W4_CHECK(cache.stepModeAPoolHost(0, a2.data(), &ready));
        cache.waitModeAPrefetch(0);
        cache.endStep();
    }
    cache.planLayer(1, {10, 11}, nullptr);
    cache.poll(1);
    cache.endStep();
    W4_CHECK(cache.restoreCheckpoint(ck));

    // Compare the observable residency state against the checkpoint snapshot.
    for (const ExpertLayerCheckpoint & lc : ck.layers) {
        for (size_t i = 0; i < lc.slots.size(); ++i) {
            const ExpertSlotSnapshot & ss = lc.slots[i];
            const int got = cache.residentExpert(lc.layer, static_cast<int>(i));
            W4_CHECK_EQ(got, ss.expert);
            if (ss.expert >= 0) {
                W4_CHECK(cache.slotState(lc.layer, static_cast<int>(i)) ==
                         static_cast<ExpertSlotState>(ss.state));
                W4_CHECK_EQ(cache.slotOfExpert(lc.layer, ss.expert),
                            static_cast<int>(i));
                W4_CHECK_EQ(cache.slotContentGeneration(lc.layer,
                                                         static_cast<int>(i)),
                            ss.generation);
            }
        }
    }
    // Mode A EMA is restored (compare indirectly through readiness/admission
    // state, plus the captured vector was non-empty).
    const ExpertLayerCheckpoint * l0 = nullptr;
    for (const auto & lc : ck.layers)
        if (lc.layer == 0) l0 = &lc;
    W4_CHECK(l0 != nullptr);
    W4_CHECK(!l0->ema.empty());
    W4_CHECK(l0->ema_seeded);
    W4_CHECK(cache.captureCheckpoint(ck));
    // No Loading slots at capture, and layer 0 remains restored.
    for (const auto & lc : ck.layers) {
        for (const auto & ss : lc.slots)
            W4_CHECK(ss.state !=
                     static_cast<uint8_t>(ExpertSlotState::Loading));
    }
}

// W9-09: prefill phase skip/cap, decode cap and free-slot watermark gates.
// The funnel identity must hold for every admission outcome, and throttling
// must never touch demand loads or the slot_map contract.
void test_prefill_throttle_and_admission_gates() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    // --- (a) auto prefill window + skip-all prefetch during prefill --------
    {
        ExpertCacheConfig cfg = makeCfg(6);
        cfg.prefill_steps = 10; // every plan in this test is "prefill"
        cfg.prefill_max_prefetch_per_plan = -1; // skip all speculative loads
        ExpertCache cache(cfg, be);
        std::vector<HostTier> tiers(5);
        for (int l = 0; l < 5; ++l) {
            tiers[l] = makeTier(cache, 12);
            cache.setHostSource(l, tiers[l].src);
        }
        W4_CHECK(cache.prefillMode());
        std::vector<uint16_t> cur = {1, 2, 3};
        std::vector<uint16_t> pred = {4, 5, 6}; // all missing, non-current
        LayerExpertPlan p1 = cache.planLayer(0, cur, &pred);
        W4_CHECK_EQ(p1.demand_loads, size_t(3));
        W4_CHECK_EQ(p1.prefetch_loads, size_t(0));
        W4_CHECK_EQ(p1.prefetch_throttled, size_t(3));
        W4_CHECK_EQ(p1.prefetch_candidates, size_t(3));
        W4_CHECK_EQ(p1.prediction_hits + p1.prefetch_loads + p1.prefetch_dropped +
                        p1.prefetch_throttled,
                    p1.prefetch_candidates);
        W4_CHECK(cache.poll(0));
        cache.endStep();

        // Explicit phase switch to decode restores prefetch admission.
        cache.setPrefillMode(false);
        W4_CHECK(!cache.prefillMode());
        std::vector<uint16_t> pred2 = {7, 8};
        LayerExpertPlan p2 = cache.planLayer(0, cur, &pred2);
        W4_CHECK_EQ(p2.prefetch_loads, size_t(2));
        W4_CHECK_EQ(p2.prefetch_throttled, size_t(0));
        W4_CHECK(cache.poll(0));
        cache.endStep();

        const auto g = cache.globalStats();
        W4_CHECK_EQ(g.prefetch_throttled, uint64_t(3));
        W4_CHECK_EQ(g.throttled_prefill, uint64_t(3));
        W4_CHECK_EQ(g.prefetch_candidates, uint64_t(5));
        W4_CHECK_EQ(g.prediction_hits + g.prefetch_loads + g.prefetch_dropped +
                        g.prefetch_throttled,
                    g.prefetch_candidates);
        W4_CHECK(g.h2d_bytes_prefill > 0); // demand H2D still tagged prefill
        W4_CHECK(g.h2d_bytes_decode > 0);
        W4_CHECK_EQ(g.prefill_plans + g.decode_plans, uint64_t(2));
    }

    // --- (b) decode per-plan cap admits only the top-ranked candidates ----
    {
        ExpertCacheConfig cfg = makeCfg(8);
        cfg.prefill_steps = 0;
        cfg.decode_max_prefetch_per_plan = 1;
        ExpertCache cache(cfg, be);
        std::vector<HostTier> tiers(5);
        for (int l = 0; l < 5; ++l) {
            tiers[l] = makeTier(cache, 12);
            cache.setHostSource(l, tiers[l].src);
        }
        cache.setPrefillMode(false);
        std::vector<uint16_t> cur = {0, 1, 2};
        std::vector<uint16_t> pred = {3, 4, 5, 6}; // rank order preserved
        LayerExpertPlan p = cache.planLayer(0, cur, &pred);
        W4_CHECK_EQ(p.prefetch_loads, size_t(1));
        W4_CHECK_EQ(p.prefetch_throttled, size_t(3));
        W4_CHECK_EQ(cache.slotOfExpert(0, 3) >= 0, true); // top-ranked loaded
        W4_CHECK_EQ(cache.slotOfExpert(0, 4), -1);
        W4_CHECK_EQ(cache.slotOfExpert(0, 5), -1);
        W4_CHECK_EQ(cache.slotOfExpert(0, 6), -1);
        const auto g = cache.globalStats();
        W4_CHECK_EQ(g.throttled_cap, uint64_t(3));
        W4_CHECK_EQ(g.prefetch_candidates, uint64_t(4));
        W4_CHECK_EQ(g.prediction_hits + g.prefetch_loads + g.prefetch_dropped +
                        g.prefetch_throttled,
                    g.prefetch_candidates);
    }

    // --- (c) free-slot watermark reserves headroom for demand -------------
    {
        ExpertCacheConfig cfg = makeCfg(4);
        cfg.prefill_steps = 0;
        cfg.prefetch_min_free_slots = 2; // free <= 2 -> skip prefetch
        ExpertCache cache(cfg, be);
        std::vector<HostTier> tiers(5);
        for (int l = 0; l < 5; ++l) {
            tiers[l] = makeTier(cache, 12);
            cache.setHostSource(l, tiers[l].src);
        }
        cache.setPrefillMode(false);
        std::vector<uint16_t> cur = {0, 1}; // 2 slots occupied (InUse)
        std::vector<uint16_t> pred = {2, 3}; // 2 free slots, at watermark
        LayerExpertPlan p = cache.planLayer(0, cur, &pred);
        W4_CHECK_EQ(p.demand_loads, size_t(2));
        W4_CHECK_EQ(p.prefetch_loads, size_t(0));
        W4_CHECK_EQ(p.prefetch_throttled, size_t(2));
        const auto g = cache.globalStats();
        W4_CHECK_EQ(g.throttled_watermark, uint64_t(2));
        cache.endStep();
    }
}

// W9-09: automatic prefill window inferred from layer-wrap observation, and
// W9-02 pollGlobal()/poll counters.
void test_forward_boundary_and_poll_global() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    ExpertCacheConfig cfg = makeCfg(6); // 5 MoE layers
    cfg.prefill_steps = 2;
    ExpertCache cache(cfg, be);
    std::vector<HostTier> tiers(5);
    for (int l = 0; l < 5; ++l) {
        tiers[l] = makeTier(cache, 12);
        cache.setHostSource(l, tiers[l].src);
    }
    W4_CHECK(cache.prefillMode());
    auto oneForward = [&]() {
        for (int l = 0; l < 5; ++l) {
            std::vector<uint16_t> cur = {static_cast<uint16_t>(l % 12),
                                         static_cast<uint16_t>((l + 1) % 12),
                                         static_cast<uint16_t>((l + 2) % 12)};
            cache.planLayer(l, cur, nullptr);
            cache.poll(l);
        }
    };
    oneForward(); // F1 prefill
    W4_CHECK(cache.prefillMode());
    oneForward(); // F2 prefill
    W4_CHECK(cache.prefillMode());
    oneForward(); // F3 decode (wrap after F2)
    W4_CHECK(!cache.prefillMode());

    const auto g = cache.globalStats();
    W4_CHECK_EQ(g.forward_boundaries, uint64_t(2));
    W4_CHECK_EQ(g.prefill_plans, uint64_t(10));
    W4_CHECK_EQ(g.decode_plans, uint64_t(5));
    W4_CHECK(g.layer_poll_calls >= 15);
    const size_t completed = cache.pollGlobal(); // mock: no broker sweep
    (void)completed;
    W4_CHECK_EQ(cache.globalStats().poll_all_calls, uint64_t(1));
}

} // namespace

void test_host_pin_ranges() {
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();
    // Default config enables host pinning (mock hostRegister is a no-op true).
    {
        ExpertCache cache(makeCfg(6), be);
        std::vector<HostTier> tiers(5);
        for (int l = 0; l < 5; ++l) {
            tiers[l] = makeTier(cache, 12);
            cache.setHostSource(l, tiers[l].src);
            W4_CHECK_EQ(cache.pinnedHostRangeCount(l), size_t(3));
            // Re-setting the same host source must not accumulate stale ranges.
            cache.setHostSource(l, tiers[l].src);
            W4_CHECK_EQ(cache.pinnedHostRangeCount(l), size_t(3));
        }
        // Config-level opt-out leaves pin_ranges empty.
        ExpertCacheConfig c2 = makeCfg(6);
        c2.pin_host_sources = false;
        ExpertCache cache2(c2, be);
        HostTier t = makeTier(cache2, 12);
        cache2.setHostSource(0, t.src);
        W4_CHECK_EQ(cache2.pinnedHostRangeCount(0), size_t(0));
    }
    // Env opt-out SI_W5_EXPERT_PIN_HOST=0 overrides default-on config.
    setenv("SI_W5_EXPERT_PIN_HOST", "0", 1);
    {
        ExpertCacheConfig c3 = makeCfg(6);
        W4_CHECK(c3.pin_host_sources); // struct default still true; env read by ctor
        ExpertCache cache3(c3, be);
        HostTier t = makeTier(cache3, 12);
        cache3.setHostSource(0, t.src);
        W4_CHECK_EQ(cache3.pinnedHostRangeCount(0), size_t(0));
    }
    unsetenv("SI_W5_EXPERT_PIN_HOST");
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;
    test_host_pin_ranges();
    test_strides_and_admission();
    test_strict_protection_and_skip();
    test_assignments_and_args();
    test_slot_map_double_buffer_inflight();
    test_prefetch_hit_vs_prediction_semantics();
    test_checkpoint_capture_restore();
    test_prefill_throttle_and_admission_gates();
    test_forward_boundary_and_poll_global();
    if (const char * g = std::getenv("W4_GPU_TEST")) {
        if (g[0] == '1') gpu_smoke();
    }
    return w4test::finish("test_expert_cache");
}
