// W4 VramManager integration tests (CPU fake IMemoryBackend + mock copy
// backend).  Covers the W6 audit acceptance items:
//   1. budget rejection => zero physical allocations
//   2. StateLayout/PoolSpec geometry derivation (tiny-synth + Qwen4 @400K)
//   3. fixed-slot generation reuse + fence-gated reap + PINNED/ACTIVE guards
//   4. session batch destroy => live_leases/used_bytes back to zero
//   5. PageManager COW rollback: speculative retire, no dirty residue
//   6. page spill -> release -> reload: byte-identical, new generation/tag
//   7. ExpertCache leases come from w4_expert_* pools, control buffers from
//      w4_control Arena, evict/reload generation bump, steady-state no alloc
//   8. SessionManager GDN/indexer spill/resume + active-indexer residency rule
//
// The real-MI50 VramManager path is blocked on W1's IMemoryBackend HIP
// implementation (gfx906_memory.cpp does not exist yet); this suite drives
// the exact same si::memory::VramManager state machine with the shipped fake
// backend and the host mock ICopyBackend.
#include "../expert/expert_cache.hpp"
#include "../session/kv_page_store.hpp"
#include "../session/page_manager.hpp"
#include "../session/session_state.hpp"
#include "../session/vram_lease.hpp"
#include "../session/vram_plan_builder.hpp"
#include "../session/vram_pool_names.hpp"

#include "fake_backend.hpp"
#include "w4_test_util.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

using namespace si;
namespace mem = si::memory;
namespace vtest = si::memory::test;

namespace {

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------
bool loadTiny(ModelSpec & spec, std::string & err) {
    return w4test::loadSpec("../configs", "tiny-synth.json", spec, err);
}

bool loadQwen4(ModelSpec & spec, std::string & err) {
    return w4test::loadSpec("../configs", "qwen4-35b-a3b.json", spec, err);
}

bool buildTiny(VramPlanResult & r, std::string & err, int sessions = 2,
               int kv_pages = 4, int expert_slots = 3,
               size_t tentative_bytes = 4ULL * 1024 * 1024) {
    ModelSpec spec;
    if (!loadTiny(spec, err)) return false;
    VramPlanParams p;
    p.max_sessions = sessions;
    p.kv_pages_per_layer = kv_pages;
    p.expert_slots_per_layer = expert_slots;
    p.expert_w_type = 8; // Q8_0: tiny hidden192/ff96 are 32-aligned
    p.control_bytes = 4ULL * 1024 * 1024;
    p.include_workspace = false;
    p.include_staging = false;
    p.mtp_tentative_bytes = tentative_bytes;
    p.include_mtp_tentative = tentative_bytes > 0;
    return buildVramBudgetPlan(spec, p, &r, &err);
}

bool buildQwen4Geometry(VramPlanResult & r, std::string & err) {
    ModelSpec spec;
    if (!loadQwen4(spec, err)) return false;
    VramPlanParams p;
    p.max_sessions = 1;
    p.max_positions = 400000;
    p.kv_pages_per_layer = 1;
    p.expert_slots_per_layer = 8;
    p.control_bytes = 8ULL * 1024 * 1024;
    p.include_workspace = false;
    p.include_staging = false;
    p.include_mtp_tentative = false;
    return buildVramBudgetPlan(spec, p, &r, &err);
}

struct VmCtx {
    vtest::FakeBackend fake;
    mem::VramManager vm;
    std::string err;
    bool init(const VramPlanResult & r) {
        return vm.init(r.plan, &fake, &err);
    }
    void shutdown() {
        if (vm.initialized()) vm.shutdown();
    }
    // Modules are declared after this context in each test, so they are
    // destroyed first; the manager then frees pool memory last.
    ~VmCtx() { shutdown(); }
};

const mem::PoolSpec * findPool(const mem::BudgetPlan & plan, const std::string & name) {
    for (const auto & p : plan.pools)
        if (p.name == name) return &p;
    return nullptr;
}

const mem::PoolStats * poolStats(const mem::Stats & st, const std::string & name) {
    for (const auto & p : st.pools)
        if (p.name == name) return &p;
    return nullptr;
}

void fillPattern(void * base, size_t bytes, int tag) {
    auto * b = static_cast<uint8_t *>(base);
    for (size_t i = 0; i < bytes; ++i) b[i] = static_cast<uint8_t>((i * 131 + tag * 17) & 0xFF);
}

bool checkPattern(const void * base, size_t bytes, int tag) {
    const auto * b = static_cast<const uint8_t *>(base);
    for (size_t i = 0; i < bytes; ++i)
        if (b[i] != static_cast<uint8_t>((i * 131 + tag * 17) & 0xFF)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Recording copy backend: host-memory copies with an ordered event log and
// optionally delayed event readiness, used to assert cross-stream ordering
// (compute marker -> copy wait -> D2H; H2D -> compute wait) and fence-gated
// completion without a real GPU.
// ---------------------------------------------------------------------------
class OrderBackend final : public ICopyBackend {
public:
    struct Rec { std::string op; uint64_t ev; };
    std::vector<Rec> recs;
    std::unordered_set<uint64_t> pending;
    bool delay_h2d = false;
    bool delay_d2h = false;
    bool delay_d2d = false;

    uint64_t next_id = 1;
    uint64_t live_bytes_ = 0;
    uint64_t h2d_bytes_ = 0, d2h_bytes_ = 0, ops_ = 0;

    void markReady(uint64_t ev) { pending.erase(ev); }

    int findIdx(const std::string & op, uint64_t ev = 0, int from = 0) const {
        for (size_t i = static_cast<size_t>(std::max(0, from)); i < recs.size(); ++i)
            if (recs[i].op == op && (ev == 0 || recs[i].ev == ev))
                return static_cast<int>(i);
        return -1;
    }
    // True when op1/ev1 is logged strictly before op2/ev2.
    bool ordered(const std::string & op1, uint64_t ev1,
                 const std::string & op2, uint64_t ev2) const {
        const int i1 = findIdx(op1, ev1);
        const int i2 = findIdx(op2, ev2, i1 + 1);
        return i1 >= 0 && i2 > i1;
    }

    const char * name() const override { return "order"; }

    void * alloc(size_t n) override {
        if (!n) return nullptr;
        void * p = std::aligned_alloc(256, n);
        if (p) live_bytes_ += n;
        return p;
    }
    void * allocZero(size_t n) override {
        if (!n) return nullptr;
        void * p = std::calloc(1, n);
        if (p) live_bytes_ += n;
        return p;
    }
    void free_buf(void * p, size_t n) override {
        if (!p) return;
        live_bytes_ -= n;
        std::free(p);
    }

    uint64_t h2dAsync(void * dst, const void * src, size_t n) override {
        if (!dst || !src || !n) return 0;
        std::memcpy(dst, src, n);
        const uint64_t ev = next_id++;
        recs.push_back({"h2d", ev});
        h2d_bytes_ += n; ++ops_;
        if (delay_h2d) pending.insert(ev);
        return ev;
    }
    uint64_t d2hAsync(void * dst, const void * src, size_t n) override {
        if (!dst || !src || !n) return 0;
        std::memcpy(dst, src, n);
        const uint64_t ev = next_id++;
        recs.push_back({"d2h", ev});
        d2h_bytes_ += n; ++ops_;
        if (delay_d2h) pending.insert(ev);
        return ev;
    }
    uint64_t d2dAsync(void * dst, const void * src, size_t n) override {
        if (!dst || !src || !n) return 0;
        std::memcpy(dst, src, n);
        const uint64_t ev = next_id++;
        recs.push_back({"d2d", ev});
        ++ops_;
        if (delay_d2d) pending.insert(ev);
        return ev;
    }

    bool eventReady(uint64_t ev) override { return ev != 0 && !pending.count(ev); }
    bool eventSync(uint64_t ev) override {
        if (!ev) return false;
        pending.erase(ev);
        recs.push_back({"sync", ev});
        return true;
    }
    void eventRelease(uint64_t ev) override {
        if (ev) recs.push_back({"release", ev});
    }
    bool eventWaitCompute(uint64_t ev) override {
        if (!ev) return false;
        recs.push_back({"waitCompute", ev});
        return true;
    }
    bool eventWaitCopy(uint64_t ev) override {
        if (!ev) return false;
        recs.push_back({"waitCopy", ev});
        return true;
    }
    bool copySync() override { recs.push_back({"copySync", 0}); return true; }
    bool computeSync() override { recs.push_back({"computeSync", 0}); return true; }
    uint64_t computeMarker() override {
        const uint64_t ev = next_id++;
        recs.push_back({"marker", ev});
        return ev;
    }
    uint64_t copyMarker() override {
        const uint64_t ev = next_id++;
        recs.push_back({"copyMarker", ev});
        return ev;
    }
    void * computeStream() override { return reinterpret_cast<void *>(1); }
    void * copyStream() override { return reinterpret_cast<void *>(2); }

    uint64_t bytesLive() const override { return live_bytes_; }
    uint64_t h2dBytes() const override { return h2d_bytes_; }
    uint64_t d2hBytes() const override { return d2h_bytes_; }
    uint64_t copyOps() const override { return ops_; }
};

// ---------------------------------------------------------------------------
// 1. Budget rejection => zero allocations
// ---------------------------------------------------------------------------
void test_budget_rejection() {
    // Builder: usable smaller than the mandatory reserve => reject + clear.
    VramPlanResult r;
    std::string err;
    ModelSpec spec;
    W4_CHECK(loadTiny(spec, err));
    VramPlanParams p;
    p.usable_bytes = 1024 * 1024; // 1 MiB < 512 MiB reserve
    p.include_workspace = false;
    p.include_staging = false;
    const bool ok = buildVramBudgetPlan(spec, p, &r, &err);
    W4_CHECK(!ok);
    W4_CHECK(r.plan.pools.empty());
    W4_CHECK(!err.empty());

    // Manager itself rejects an over-budget plan without touching backend.
    vtest::FakeBackend fake;
    mem::VramManager vm;
    mem::BudgetPlan bad;
    bad.usable_bytes = 1024;
    bad.reserve_bytes = 0;
    mem::PoolSpec ps;
    ps.name = "too_big";
    ps.kind = mem::PoolKind::Arena;
    ps.bytes = 4096;
    bad.pools.push_back(ps);
    std::string merr;
    W4_CHECK(!vm.init(bad, &fake, &merr));
    W4_CHECK_EQ(fake.alloc_calls, 0);
    W4_CHECK_EQ(fake.live_bytes, 0u);
    W4_CHECK(!vm.initialized());
}

// ---------------------------------------------------------------------------
// 2. Geometry derivation
// ---------------------------------------------------------------------------
void test_tiny_geometry() {
    VramPlanResult r;
    std::string err;
    W4_CHECK(buildTiny(r, err));
    const ModelLayout & L = r.layout;

    const LayerLayout * l2 = L.find(2);
    const LayerLayout * l4 = L.find(4);
    const LayerLayout * l0 = L.find(0);
    W4_CHECK(l2 && l4 && l0);
    W4_CHECK_EQ(l2->kv_page_bytes, size_t(8192));
    W4_CHECK_EQ(l4->kv_page_bytes, size_t(4096));
    W4_CHECK_EQ(l0->gdn_state_bytes + l0->gdn_conv_bytes, size_t(28672));
    W4_CHECK_EQ(l4->indexer_total_bytes, size_t(33408));
    W4_CHECK_EQ(L.mtp.indexer_total_bytes, size_t(33408));
    W4_CHECK_EQ(L.mtp.h_next_bytes + L.mtp.res_hist_bytes, size_t(3072));
    W4_CHECK_EQ(L.bytesPerSessionDevice(), size_t(184576));

    W4_CHECK_EQ(r.expert_layers.empty() ? 0 : r.expert_layers[0].gate_up_slot_bytes,
                size_t(19584));
    W4_CHECK_EQ(r.expert_layers[0].down_slot_bytes, size_t(19584));
    W4_CHECK_EQ(r.expert_layers[0].expert_slot_total_bytes, size_t(58752));

    // Named pools carry the exact geometry modules bind to.
    const mem::PoolSpec * kv2 = findPool(r.plan, vram_pool::kvPages(2));
    const mem::PoolSpec * gdn0 = findPool(r.plan, vram_pool::gdnState(0));
    const mem::PoolSpec * idx4 = findPool(r.plan, vram_pool::indexerCache(4));
    const mem::PoolSpec * mtps = findPool(r.plan, vram_pool::mtpState());
    const mem::PoolSpec * mtpi = findPool(r.plan, vram_pool::mtpIndexer());
    const mem::PoolSpec * eg0 = findPool(r.plan, vram_pool::expertGate(0));
    W4_CHECK(kv2 && kv2->slot_bytes == 8192 && kv2->kind == mem::PoolKind::FixedSlot);
    W4_CHECK(gdn0 && gdn0->slot_bytes == 28672);
    W4_CHECK(idx4 && idx4->slot_bytes == 33408);
    W4_CHECK(mtps && mtps->slot_bytes == 3072);
    W4_CHECK(mtpi && mtpi->slot_bytes == 33408);
    W4_CHECK(eg0 && eg0->slot_bytes == 19584);
    W4_CHECK(findPool(r.plan, vram_pool::kControl()) != nullptr);
    W4_CHECK(findPool(r.plan, vram_pool::kTentative()) != nullptr);

    // StateLayout mirror has layer=0 names (to_pool_specs must not rename).
    W4_CHECK(!r.state_layout.entries.empty());
    for (const auto & e : r.state_layout.entries) W4_CHECK_EQ(e.layer, 0u);
}

void test_qwen4_geometry_400k() {
    VramPlanResult r;
    std::string err;
    W4_CHECK(buildQwen4Geometry(r, err));
    const ModelLayout & L = r.layout;

    const LayerLayout * l3 = L.find(3); // first attention layer
    W4_CHECK(l3);
    W4_CHECK_EQ(l3->kv_page_bytes, size_t(32768)); // FP16 KV default in Qwen4 preset
    W4_CHECK_EQ(l3->indexer_total_bytes, size_t(51202048));
    const LayerLayout * l0 = L.find(0);
    W4_CHECK_EQ(l0->gdn_state_bytes + l0->gdn_conv_bytes, size_t(2195456));
    W4_CHECK_EQ(L.mtp.h_next_bytes + L.mtp.res_hist_bytes, size_t(65536));
    W4_CHECK_EQ(L.bytesPerSessionDevice(), size_t(629446656));

    W4_CHECK(!r.expert_layers.empty());
    // gate_up_slot_bytes / down_slot_bytes are per-matrix strides; a full
    // expert slot holds gate + up + down (3 matrices).
    W4_CHECK_EQ(r.expert_layers[0].gate_up_slot_bytes, size_t(589824));
    W4_CHECK_EQ(r.expert_layers[0].down_slot_bytes, size_t(589824));
    W4_CHECK_EQ(r.expert_layers[0].expert_slot_total_bytes, size_t(1769472));
}

// ---------------------------------------------------------------------------
// 3. Slot generation reuse + fence reap + pin/active guards
// ---------------------------------------------------------------------------
void test_slot_generation_and_fence() {
    VramPlanResult r;
    std::string err;
    W4_CHECK(buildTiny(r, err));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    auto & vm = ctx.vm;

    const int idx = vm.find_pool(vram_pool::kvPages(2));
    W4_CHECK(idx >= 0);

    const uint64_t id1 = vm.alloc_slot(static_cast<uint32_t>(idx), mem::Owner::PageManager,
                                       0, 0);
    W4_CHECK(id1 != 0);
    const uint64_t gen1 = vm.generation(id1);
    W4_CHECK(gen1 >= 1);

    // PINNED lease cannot be released.
    W4_CHECK(vm.pin(id1));
    W4_CHECK(!vm.release_after(id1, 0));
    W4_CHECK(vm.pinned(id1));
    W4_CHECK(vm.unpin(id1));

    // ACTIVE lease cannot be released.
    W4_CHECK(vm.activate(id1));
    W4_CHECK(!vm.release_after(id1, 0));
    W4_CHECK(vm.deactivate(id1));

    // Fence-bound retire: not reaped until the event is ready.
    const uint64_t fence = 0x5151;
    W4_CHECK(vm.release_after(id1, fence));
    mem::Lease info{};
    W4_CHECK(vm.lease_info(id1, &info));
    W4_CHECK(info.state == mem::ResidencyState::Evicting);
    W4_CHECK(vm.lease_valid(id1) == false); // retired
    W4_CHECK_EQ(vm.poll_reap([](uint64_t e) { return e != fence; }), 0u);
    W4_CHECK(vm.lease_info(id1, &info)); // still present, not reaped
    mem::Stats st{};
    vm.stats(&st);
    W4_CHECK_EQ(st.retired_leases, 1u);
    const mem::PoolStats * ps = poolStats(st, vram_pool::kvPages(2));
    W4_CHECK(ps && ps->live_slots == 1u); // slot still occupied

    // Fence ready -> reap; same explicit hint reuses the slot with a new gen.
    W4_CHECK(vm.poll_reap([](uint64_t) { return true; }) >= 1u);
    W4_CHECK(!vm.lease_info(id1, &info));
    const uint64_t id2 = vm.alloc_slot(static_cast<uint32_t>(idx), mem::Owner::PageManager,
                                       0, 0);
    W4_CHECK(id2 != 0 && id2 != id1);
    W4_CHECK(vm.generation(id2) > gen1);
    W4_CHECK(vm.lease_info(id2, &info));
    W4_CHECK_EQ(info.slot_index, 0);

    W4_CHECK(vm.release_after(id2, 0));
    vm.reap_all();
    vm.shutdown();
    W4_CHECK_EQ(ctx.fake.live_bytes, 0u);
}

// ---------------------------------------------------------------------------
// 4. Session batch destroy returns all leases
// ---------------------------------------------------------------------------
void test_session_destroy_leak() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    {
        SessionManager sm(spec, be, SessionManagerConfig{2, 0, 0, 1, false}, &ctx.vm);
        const int a = sm.createSession();
        const int b = sm.createSession();
        W4_CHECK(a >= 0 && b >= 0);
        W4_CHECK(sm.allocDeviceStates(a));
        W4_CHECK(sm.allocDeviceStates(b));
        W4_CHECK(sm.sessionLeaseCount(a) > 0);
        W4_CHECK(sm.sessionLeaseCount(b) > 0);

        mem::Stats before{};
        ctx.vm.stats(&before);
        W4_CHECK(before.live_leases > 0);
        W4_CHECK(before.used_bytes > 0);

        W4_CHECK(sm.destroySession(a));
        W4_CHECK(sm.destroySession(b));

        mem::Stats after{};
        ctx.vm.stats(&after);
        W4_CHECK_EQ(after.live_leases, 0u);
        W4_CHECK_EQ(after.used_bytes, 0u);
        for (const auto & p : after.pools) {
            W4_CHECK_EQ(p.live_leases, 0u);
            W4_CHECK_EQ(p.used_bytes, 0u);
        }
    }
    // Pool capacity is freed only at manager shutdown.
    W4_CHECK(ctx.fake.live_bytes > 0);
    ctx.shutdown();
    W4_CHECK_EQ(ctx.fake.live_bytes, 0u);
}

// ---------------------------------------------------------------------------
// 5. PM COW rollback drives speculative lifecycle
// ---------------------------------------------------------------------------
void test_page_cow_rollback_vram() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 2, 4, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    PageManagerConfig cfg;
    cfg.page_tokens = 8;
    cfg.kv_dim = 128;
    cfg.kv_elem_bytes = 4;
    cfg.max_logical_pages = 64;
    cfg.active_pool_pages = 4;
    cfg.host_cold_pages = 4;
    cfg.layer_id = 2;
    PageManager pm(cfg, be, &ctx.vm);
    W4_CHECK(pm.createTable(0));
    W4_CHECK_EQ(pm.ensureTokens(0, 8), 1);

    const int old_p = pm.physicalPage(0, 0);
    W4_CHECK(old_p >= 0);
    const uint64_t old_lid = pm.physicalLeaseId(old_p);
    W4_CHECK(old_lid != 0);
    fillPattern(static_cast<uint8_t *>(pm.poolDevicePtr()) +
                    static_cast<size_t>(old_p) * pm.pageBytes(),
                pm.pageBytes(), 3);
    const uint64_t old_gen = ctx.vm.generation(old_lid);

    W4_CHECK(pm.beginTentative(0));
    const int cow_p = pm.cowTouchPage(0, 0);
    W4_CHECK(cow_p >= 0 && cow_p != old_p);
    const uint64_t cow_lid = pm.physicalLeaseId(cow_p);
    W4_CHECK(cow_lid != 0 && cow_lid != old_lid);
    W4_CHECK(ctx.vm.is_dirty(cow_lid));
    W4_CHECK(ctx.vm.residency(cow_lid) == mem::ResidencyState::Ready);
    std::memset(static_cast<uint8_t *>(pm.poolDevicePtr()) +
                    static_cast<size_t>(cow_p) * pm.pageBytes(),
                0xAB, pm.pageBytes());

    W4_CHECK(pm.rollbackTentative(0));
    W4_CHECK_EQ(pm.physicalPage(0, 0), old_p);
    W4_CHECK(checkPattern(static_cast<uint8_t *>(pm.poolDevicePtr()) +
                              static_cast<size_t>(old_p) * pm.pageBytes(),
                          pm.pageBytes(), 3));

    // COW lease was speculatively retired and reaped; original lease intact,
    // same generation, never dirty.
    mem::Lease info{};
    W4_CHECK(!ctx.vm.lease_info(cow_lid, &info));
    W4_CHECK(ctx.vm.lease_valid(old_lid));
    W4_CHECK_EQ(ctx.vm.generation(old_lid), old_gen);
    W4_CHECK(!ctx.vm.is_dirty(old_lid));

    // KV pool holds exactly the original page; global count also includes
    // the block-table Arena lease(s) in w4_control.
    mem::Stats st{};
    ctx.vm.stats(&st);
    const mem::PoolStats * kvps = poolStats(st, vram_pool::kvPages(2));
    W4_CHECK(kvps);
    W4_CHECK_EQ(kvps->live_leases, 1u);
    W4_CHECK_EQ(kvps->live_slots, 1u);
}

// ---------------------------------------------------------------------------
// 6. Page spill -> release -> reload roundtrip + generation/tag
// ---------------------------------------------------------------------------
void test_page_spill_reload_vram() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 2, 2, 3)); // KV pool == 2 physical pages
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    PageManagerConfig cfg;
    cfg.page_tokens = 8;
    cfg.kv_dim = 128;
    cfg.kv_elem_bytes = 4;
    cfg.max_logical_pages = 64;
    cfg.active_pool_pages = 2;
    cfg.host_cold_pages = 8;
    cfg.layer_id = 2;
    PageManager pm(cfg, be, &ctx.vm);
    W4_CHECK(pm.createTable(0));
    W4_CHECK_EQ(pm.ensureTokens(0, 16), 2);
    for (int lp = 0; lp < 2; ++lp) {
        const int p = pm.physicalPage(0, lp);
        W4_CHECK(p >= 0);
        fillPattern(static_cast<uint8_t *>(pm.poolDevicePtr()) +
                        static_cast<size_t>(p) * pm.pageBytes(),
                    pm.pageBytes(), 7 + lp);
    }

    // Growth to 3 pages forces LRU eviction of lp0 (D2H + spill + release).
    W4_CHECK_EQ(pm.ensureTokens(0, 24), 3);
    W4_CHECK(pm.waitCopies());
    W4_CHECK_EQ(pm.hostColdUsed(), 1);
    W4_CHECK_EQ(pm.physicalPage(0, 0), -1);

    // Prefetch lp0 back from the host cold tier.
    auto ops = pm.prefetchPlan(0, {0});
    bool saw_h2d = false;
    for (const auto & op : ops)
        if (op.kind == PageCopyKind::H2D) saw_h2d = true;
    W4_CHECK(saw_h2d);
    auto executed = pm.applyCopies(std::move(ops));
    (void)executed;
    W4_CHECK(pm.waitCopies());

    const int np = pm.physicalPage(0, 0);
    W4_CHECK(np >= 0);
    W4_CHECK(checkPattern(static_cast<uint8_t *>(pm.poolDevicePtr()) +
                              static_cast<size_t>(np) * pm.pageBytes(),
                          pm.pageBytes(), 7));
    const uint64_t nlid = pm.physicalLeaseId(np);
    W4_CHECK(nlid != 0);
    mem::Lease info{};
    W4_CHECK(ctx.vm.lease_info(nlid, &info));
    W4_CHECK(info.generation >= 2); // fresh lease on a reused slot
    W4_CHECK_EQ(info.block_id, 0); // tag carries the logical page
    W4_CHECK_EQ(info.layer, 2u);
    W4_CHECK(info.state == mem::ResidencyState::Ready);
}

// ---------------------------------------------------------------------------
// 7. ExpertCache pool leases + control Arena + evict/reload generation
// ---------------------------------------------------------------------------
struct ExpertHostTier {
    std::vector<uint8_t> gate, up, down;
    ExpertHostSource src;
};

ExpertHostTier makeExpertTier(const ExpertCache & cache, int num_experts) {
    const size_t gu = cache.gateUpStride();
    const size_t dn = cache.downStride();
    ExpertHostTier t;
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

void test_expert_pool_leases_vram() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 2, 4, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    ExpertCacheConfig cfg;
    cfg.layer_ids = {0};
    cfg.num_experts = 12;
    cfg.top_k = 3;
    cfg.hidden = 192;
    cfg.expert_ff = 96;
    cfg.w_type = 8;
    cfg.slots_per_layer = 3;
    ExpertCache cache(cfg, be, &ctx.vm);
    ExpertHostTier tier = makeExpertTier(cache, 12);
    cache.setHostSource(0, tier.src);

    cache.planLayer(0, {1, 2, 3}, nullptr);
    cache.endStep();

    const int s1 = cache.slotOfExpert(0, 1);
    W4_CHECK(s1 >= 0);
    const uint64_t lid = cache.slotLeaseId(0, s1, 0);
    W4_CHECK(lid != 0);
    mem::Lease info{};
    W4_CHECK(ctx.vm.lease_info(lid, &info));
    const int gidx = ctx.vm.find_pool(vram_pool::expertGate(0));
    W4_CHECK(gidx >= 0);
    const char * gbase = static_cast<const char *>(ctx.vm.pool_base(gidx));
    W4_CHECK(info.ptr == gbase + static_cast<size_t>(s1) * cache.gateUpStride());
    W4_CHECK_EQ(info.expert_id, 1);
    W4_CHECK_EQ(info.layer, 0u);

    // slot_map lives in the w4_control Arena.
    const int cidx = ctx.vm.find_pool(vram_pool::kControl());
    W4_CHECK(cidx >= 0);
    const char * cbase = static_cast<const char *>(ctx.vm.pool_base(cidx));
    const size_t cbytes = ctx.vm.pool_bytes(cidx);
    const int32_t * smap = cache.slotMapDevice(0);
    W4_CHECK(smap != nullptr);
    W4_CHECK(reinterpret_cast<const char *>(smap) >= cbase);
    W4_CHECK(reinterpret_cast<const char *>(smap) < cbase + cbytes);

    const uint64_t mgr_gen_before = cache.slotLeaseGeneration(0, s1);
    const uint64_t content_gen_before = cache.slotContentGeneration(0, s1);
    const uint64_t lid_gate = cache.slotLeaseId(0, s1, 0);
    const uint64_t lid_up = cache.slotLeaseId(0, s1, 1);
    const uint64_t lid_down = cache.slotLeaseId(0, s1, 2);
    W4_CHECK(lid_gate && lid_up && lid_down);

    // Evict 1,2,3 with 4,5,6 then reload expert 1; LRU oldest is slot 0.
    cache.planLayer(0, {4, 5, 6}, nullptr);
    cache.endStep();
    W4_CHECK_EQ(cache.slotOfExpert(0, 1), -1);
    W4_CHECK_EQ(cache.slotMapHost(0)[1], -1);
    cache.planLayer(0, {1}, nullptr);
    cache.endStep();

    const int s1b = cache.slotOfExpert(0, 1);
    W4_CHECK(s1b >= 0);
    W4_CHECK_EQ(s1b, s1);
    // Stage 3 deferred reclamation retains the three leases for the stable
    // slot lifetime: same lease ids and unchanged manager generation, while
    // the cache-slot content generation bumps on the evict/reload.
    W4_CHECK_EQ(cache.slotLeaseId(0, s1b, 0), lid_gate);
    W4_CHECK_EQ(cache.slotLeaseId(0, s1b, 1), lid_up);
    W4_CHECK_EQ(cache.slotLeaseId(0, s1b, 2), lid_down);
    W4_CHECK_EQ(cache.slotLeaseGeneration(0, s1b), mgr_gen_before);
    W4_CHECK(cache.slotContentGeneration(0, s1b) > content_gen_before);
    W4_CHECK_EQ(cache.slotMapHost(0)[1], s1b);
    W4_CHECK_EQ(cache.slotMapHost(0)[4], -1);

    // Reloaded bytes are the canonical host-tier bytes.
    const uint8_t * got = static_cast<const uint8_t *>(
        ctx.vm.pool_base(gidx)) + static_cast<size_t>(s1b) * cache.gateUpStride();
    W4_CHECK(std::memcmp(got, tier.gate.data() + static_cast<size_t>(1) * cache.gateUpStride(),
                         128) == 0);

    // Steady-state token loop: no manager allocations / control growth.
    cache.flushSlotMapAsync(0);
    W4_CHECK(cache.pollSlotMap(0));
    const int n_tokens = 2;
    std::vector<int32_t> experts(static_cast<size_t>(n_tokens) * cfg.top_k, 0);
    std::vector<float> weights(static_cast<size_t>(n_tokens) * cfg.top_k, 1.0f / 3.0f);
    for (int t = 0; t < n_tokens; ++t)
        for (int k = 0; k < cfg.top_k; ++k)
            experts[static_cast<size_t>(t) * cfg.top_k + k] = 1 + k;
    W4_CHECK(cache.setAssignmentsHost(0, n_tokens, experts.data(), weights.data()));

    // One warmup iteration so the target set {1,2,3} is fully resident and
    // assignment buffers are grown before the steady-state measurement.
    cache.planLayer(0, {1, 2, 3}, nullptr);
    W4_CHECK(cache.flushSlotMapAsync(0) != 0);
    W4_CHECK(cache.pollSlotMap(0));
    W4_CHECK(cache.setAssignmentsHost(0, n_tokens, experts.data(), weights.data()));

    mem::Stats st_before{};
    ctx.vm.stats(&st_before);
    const mem::PoolStats * c0 = poolStats(st_before, vram_pool::kControl());
    W4_CHECK(c0);
    const uint64_t alloc_before = st_before.alloc_calls;
    const size_t ctrl_used_before = c0->used_bytes;
    const uint32_t ctrl_live_before = c0->live_leases;

    for (int i = 0; i < 30; ++i) {
        cache.planLayer(0, {1, 2, 3}, nullptr);
        W4_CHECK(cache.flushSlotMapAsync(0) != 0);
        W4_CHECK(cache.pollSlotMap(0));
        W4_CHECK(cache.setAssignmentsHost(0, n_tokens, experts.data(), weights.data()));
    }
    mem::Stats st_after{};
    ctx.vm.stats(&st_after);
    const mem::PoolStats * c1 = poolStats(st_after, vram_pool::kControl());
    W4_CHECK_EQ(st_after.alloc_calls, alloc_before);
    W4_CHECK_EQ(c1->used_bytes, ctrl_used_before);
    W4_CHECK_EQ(c1->live_leases, ctrl_live_before);
}

// ---------------------------------------------------------------------------
// 8. Session GDN/indexer spill/resume + active-indexer residency policy
// ---------------------------------------------------------------------------
void test_session_spill_resume_vram() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    SessionManagerConfig sc;
    sc.max_sessions = 2;
    SessionManager sm(spec, be, sc, &ctx.vm);
    const int a = sm.createSession();
    const int b = sm.createSession();
    W4_CHECK(sm.allocDeviceStates(a));
    W4_CHECK(sm.allocDeviceStates(b));

    void * gdn_a = sm.gdnStateDev(a, 0);
    W4_CHECK(gdn_a != nullptr);
    std::memset(gdn_a, 0x5A, 4096);
    const size_t cnt_a = sm.sessionLeaseCount(a);
    W4_CHECK(cnt_a > 0);

    // Spill session a (GDN + indexer + MTP): all leases released.
    W4_CHECK(sm.spillSessionState(a, true));
    W4_CHECK_EQ(sm.sessionLeaseCount(a), 0u);
    W4_CHECK(sm.isSessionSpilled(a));
    W4_CHECK(sm.gdnStateDev(a, 0) == nullptr);
    W4_CHECK(sm.qsaIndexerRawDev(a, 4) == nullptr);

    // Resume: leases re-acquired and bytes round-tripped through host backing.
    W4_CHECK(sm.resumeSessionState(a));
    W4_CHECK_EQ(sm.sessionLeaseCount(a), cnt_a);
    void * gdn_a2 = sm.gdnStateDev(a, 0);
    W4_CHECK(gdn_a2 != nullptr);
    uint8_t expect[4096];
    std::memset(expect, 0x5A, sizeof(expect));
    W4_CHECK(std::memcmp(gdn_a2, expect, sizeof(expect)) == 0);
    W4_CHECK(!sm.isSessionSpilled(a));

    // Active-indexer policy: a is active; only inactive b's indexer spills,
    // while b's GDN state stays resident.
    void * b_gdn = sm.gdnStateDev(b, 0);
    void * b_idx = sm.qsaIndexerRawDev(b, 4);
    W4_CHECK(b_gdn && b_idx);
    W4_CHECK_EQ(sm.spillColdIndexers({a}), 1);
    W4_CHECK(sm.qsaIndexerRawDev(b, 4) == nullptr);
    W4_CHECK(sm.mtpIndexerRawDev(b, 0) == nullptr);
    W4_CHECK(sm.gdnStateDev(b, 0) == b_gdn); // GDN untouched
    W4_CHECK(sm.qsaIndexerRawDev(a, 4) != nullptr); // active session protected

    W4_CHECK(sm.destroySession(a));
    W4_CHECK(sm.destroySession(b));
    mem::Stats st{};
    ctx.vm.stats(&st);
    W4_CHECK_EQ(st.live_leases, 0u);
    W4_CHECK_EQ(st.used_bytes, 0u);
}

// ---------------------------------------------------------------------------
// 9. Session MTP tentative shadows on SpeculativeState Arena:
//    rollback restores bytes and drains the pool; commit keeps mutations.
//    Also exercises the mem::HostBacking adapter contract directly.
// ---------------------------------------------------------------------------
void test_session_mtp_tentative_vram() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 2, 4, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    // HostBacking adapter contract (host alloc + lease-offset transfers are
    // driven through the session spill path below; check the surface here).
    VramHostBacking hb(&ctx.vm, be.get());
    W4_CHECK(std::string(hb.name()) == "w4-vram-host-backing");
    void * host = hb.alloc_host(4096, false);
    W4_CHECK(host != nullptr);
    std::memset(host, 0x7E, 4096);
    hb.free_host(host, 4096);

    SessionManagerConfig sc;
    sc.max_sessions = 2;
    SessionManager sm(spec, be, sc, &ctx.vm);
    const int a = sm.createSession();
    W4_CHECK(sm.allocDeviceStates(a));

    void * g0 = sm.gdnStateDev(a, 0);
    W4_CHECK(g0 != nullptr);
    std::memset(g0, 0x11, 4096);

    auto tentativeLive = [&]() -> uint32_t {
        mem::Stats st{};
        ctx.vm.stats(&st);
        const mem::PoolStats * p = poolStats(st, vram_pool::kTentative());
        return p ? p->live_leases : 0u;
    };
    W4_CHECK_EQ(tentativeLive(), 0u);

    // Rollback: shadow snapshots the 0x11 state, mutation to 0x22 is dropped.
    W4_CHECK(sm.beginTentative(a));
    W4_CHECK(tentativeLive() > 0);
    std::memset(g0, 0x22, 4096);
    W4_CHECK(sm.rollbackTentative(a));
    W4_CHECK_EQ(tentativeLive(), 0u);
    uint8_t expect11[4096];
    std::memset(expect11, 0x11, sizeof(expect11));
    W4_CHECK(std::memcmp(g0, expect11, sizeof(expect11)) == 0);
    W4_CHECK(!sm.rollbackTentative(a)); // no open transaction

    // Commit: mutation is kept, shadow leases are still drained.
    W4_CHECK(sm.beginTentative(a));
    W4_CHECK(tentativeLive() > 0);
    std::memset(g0, 0x33, 4096);
    W4_CHECK(sm.commitTentative(a));
    W4_CHECK_EQ(tentativeLive(), 0u);
    uint8_t expect33[4096];
    std::memset(expect33, 0x33, sizeof(expect33));
    W4_CHECK(std::memcmp(g0, expect33, sizeof(expect33)) == 0);

    W4_CHECK(sm.destroySession(a));
    mem::Stats st{};
    ctx.vm.stats(&st);
    W4_CHECK_EQ(st.live_leases, 0u);
    W4_CHECK_EQ(st.used_bytes, 0u);
}

// ---------------------------------------------------------------------------
// 10. Cross-stream ordering for PageManager eviction D2H and prefetch H2D,
//     plus fence-gated lease release through VramLeaseBroker.
// ---------------------------------------------------------------------------
void test_page_stream_order() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 1, 3, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    auto be = std::make_shared<OrderBackend>();

    PageManagerConfig cfg;
    cfg.page_tokens = 8;
    cfg.kv_dim = 128;
    cfg.kv_elem_bytes = 4;
    cfg.max_logical_pages = 64;
    cfg.active_pool_pages = 3;
    cfg.host_cold_pages = 4;
    cfg.layer_id = 2;
    PageManager pm(cfg, be, &ctx.vm);
    W4_CHECK(pm.createTable(0));
    W4_CHECK_EQ(pm.ensureTokens(0, 24), 3);
    for (int lp = 0; lp < 3; ++lp) {
        const int p = pm.physicalPage(0, lp);
        fillPattern(static_cast<uint8_t *>(pm.poolDevicePtr()) +
                        static_cast<size_t>(p) * pm.pageBytes(),
                    pm.pageBytes(), 10 + lp);
    }

    // Growth to 4 pages evicts lp0: compute marker -> copy-stream wait -> D2H
    // -> boundary sync before the physical slot is recycled.
    be->recs.clear();
    W4_CHECK_EQ(pm.ensureTokens(0, 32), 4);
    const int m = be->findIdx("marker");
    W4_CHECK(m >= 0);
    const uint64_t marker_ev = be->recs[m].ev;
    W4_CHECK(be->recs[m + 1].op == "waitCopy");
    W4_CHECK_EQ(be->recs[m + 1].ev, marker_ev);
    const int d2h_i = be->findIdx("d2h", 0, m + 2);
    W4_CHECK(d2h_i > m + 1);
    const uint64_t d2h_ev = be->recs[d2h_i].ev;
    W4_CHECK(be->ordered("d2h", d2h_ev, "sync", d2h_ev));
    W4_CHECK_EQ(pm.stats().evictions_to_host, 1);
    W4_CHECK(pm.waitCopies());

    // Prefetch lp0 back: H2D is enqueued, then compute stream waits on it.
    // With the event delayed, pollCopies must keep the page Loading and must
    // not recycle/reuse it until the event signals.
    be->delay_h2d = true;
    auto ops = pm.prefetchPlan(0, {0});
    W4_CHECK_EQ(ops.size(), size_t(1));
    auto applied = pm.applyCopies(std::move(ops));
    W4_CHECK_EQ(applied.size(), size_t(1));
    const uint64_t h2d_ev = applied[0].event;
    W4_CHECK(h2d_ev != 0);
    W4_CHECK(be->ordered("h2d", h2d_ev, "waitCompute", h2d_ev));
    W4_CHECK(!be->eventReady(h2d_ev));
    W4_CHECK(!pm.pollCopies());
    W4_CHECK_EQ(pm.stats().loading_pages, 1u);

    be->markReady(h2d_ev);
    W4_CHECK(pm.pollCopies());
    W4_CHECK_EQ(pm.stats().loading_pages, 0u);
    W4_CHECK(pm.waitCopies());
    const int np = pm.physicalPage(0, 0);
    W4_CHECK(np >= 0);
    W4_CHECK(checkPattern(static_cast<uint8_t *>(pm.poolDevicePtr()) +
                              static_cast<size_t>(np) * pm.pageBytes(),
                          pm.pageBytes(), 10));
    be->delay_h2d = false;
}

void test_broker_fence_gated_release() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 1, 3, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    auto be = std::make_shared<OrderBackend>();
    VramLeaseBroker broker(&ctx.vm, be.get());

    const std::string pool = vram_pool::expertGate(0);
    uint64_t lid = 0;
    void * ptr = broker.acquireSlot(pool, mem::Owner::ExpertCache, 0, 0, &lid,
                                    0, -1, 1);
    W4_CHECK(ptr != nullptr && lid != 0);
    // Fresh slot leases are Ready; release_after only rejects Active/Pinned.
    // Simulate the expert eviction fence: a compute marker that is still
    // pending.  The lease must stay retired-but-unreaped and its slot pinned
    // in the manager until the fence event becomes ready.
    const uint64_t fence = be->computeMarker();
    be->pending.insert(fence);
    broker.releaseSlot(lid, fence);
    broker.poll();
    W4_CHECK(!broker.leaseReaped(lid));
    uint64_t lid2 = 0;
    W4_CHECK(broker.acquireSlot(pool, mem::Owner::ExpertCache, 0, 0, &lid2) == nullptr);

    be->markReady(fence);
    broker.poll();
    W4_CHECK(broker.leaseReaped(lid));
    W4_CHECK(broker.acquireSlot(pool, mem::Owner::ExpertCache, 0, 0, &lid2) != nullptr);
    broker.releaseSlot(lid2, 0);
    broker.poll();
}

// ---------------------------------------------------------------------------
// 11. ExpertCache eviction fence (copy stream waits compute marker) and
//     reload compute wait (waitForCompute call site).
// ---------------------------------------------------------------------------
void test_expert_stream_order() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 1, 4, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    auto be = std::make_shared<OrderBackend>();

    ExpertCacheConfig cfg;
    cfg.layer_ids = {0};
    cfg.num_experts = 12;
    cfg.top_k = 3;
    cfg.hidden = 192;
    cfg.expert_ff = 96;
    cfg.w_type = 8;
    cfg.slots_per_layer = 3;
    ExpertCache cache(cfg, be, &ctx.vm);
    ExpertHostTier tier = makeExpertTier(cache, 12);
    cache.setHostSource(0, tier.src);

    // Prefetch {2,3} while demand {1} fills slot 0: the two prefetched slots
    // stay Loading; each expert upload coalesces its three matrix H2D copies
    // behind one shared copy-marker event that planLayer waits on.
    std::vector<uint16_t> pred23{2, 3};
    cache.planLayer(0, {1}, &pred23);
    int h2d_copies = 0;
    for (const auto & rec : be->recs)
        if (rec.op == "h2d") ++h2d_copies;
    W4_CHECK(h2d_copies >= 9); // 3 experts x 3 matrices
    int marker_waits = 0;
    for (const auto & rec : be->recs) {
        if (rec.op != "copyMarker") continue;
        if (be->findIdx("waitCompute", rec.ev, be->findIdx("copyMarker", rec.ev) + 1) >= 0)
            ++marker_waits;
    }
    W4_CHECK(marker_waits >= 2); // one shared event per Loading prefetch slot
    cache.poll(0);
    cache.endStep();

    // Demand eviction of a Ready victim: marker -> waitCopy(marker) -> H2D
    // replacement, so the copy stream cannot overwrite weights before MoE
    // compute finishes reading them.
    be->recs.clear();
    cache.planLayer(0, {4}, nullptr);
    const int m = be->findIdx("marker");
    W4_CHECK(m >= 0);
    const uint64_t marker_ev = be->recs[m].ev;
    W4_CHECK(be->recs[m + 1].op == "waitCopy");
    W4_CHECK_EQ(be->recs[m + 1].ev, marker_ev);
    W4_CHECK(be->findIdx("h2d", 0, m + 2) > m + 1);
    cache.poll(0);
    cache.endStep();
}

// ---------------------------------------------------------------------------
// 11b. Stage 3 ASYNC-002 deferred eviction reclamation: no host eventSync /
//      broker.poll on the eviction path; leases retained for the stable
//      slot lifetime; marker -> copy-stream wait orders the replacement H2D;
//      marker handle released after enqueue (events_live hygiene).
// ---------------------------------------------------------------------------
void test_expert_evict_deferred_reclaim() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 1, 4, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    auto be = std::make_shared<OrderBackend>();

    ExpertCacheConfig cfg;
    cfg.layer_ids = {0};
    cfg.num_experts = 12;
    cfg.top_k = 3;
    cfg.hidden = 192;
    cfg.expert_ff = 96;
    cfg.w_type = 8;
    cfg.slots_per_layer = 3;
    cfg.async_demand_loads = true; // isolate eviction from legacy demand sync
    ExpertCache cache(cfg, be, &ctx.vm);
    ExpertHostTier tier = makeExpertTier(cache, 12);
    cache.setHostSource(0, tier.src);

    // Fill all three slots with async demand loads, then finalize at boundary.
    cache.planLayer(0, {1, 2, 3}, nullptr);
    cache.endStep();
    W4_CHECK(cache.slotOfExpert(0, 1) >= 0);
    W4_CHECK(cache.slotOfExpert(0, 2) >= 0);
    W4_CHECK(cache.slotOfExpert(0, 3) >= 0);

    uint64_t lid_before[3][3] = {};
    for (int s = 0; s < 3; ++s)
        for (int m = 0; m < 3; ++m)
            lid_before[s][m] = cache.slotLeaseId(0, s, m);
    for (int s = 0; s < 3; ++s)
        for (int m = 0; m < 3; ++m)
            W4_CHECK(lid_before[s][m] != 0);

    be->recs.clear();

    // Demand miss expert 4: evict one Ready victim and async-reload into the
    // same stable slot.  The eviction itself must not host-drain.
    cache.planLayer(0, {4}, nullptr);

    const int m = be->findIdx("marker");
    W4_CHECK(m >= 0);
    const uint64_t marker_ev = be->recs[static_cast<size_t>(m)].ev;
    W4_CHECK(be->recs[static_cast<size_t>(m) + 1].op == "waitCopy");
    W4_CHECK_EQ(be->recs[static_cast<size_t>(m) + 1].ev, marker_ev);
    // Marker handle is released immediately after the wait is enqueued; the
    // copy stream retains the event until the wait completes.
    W4_CHECK(be->ordered("marker", marker_ev, "release", marker_ev));
    const int h2d = be->findIdx("h2d", 0, m + 2);
    W4_CHECK(h2d > m + 1);
    // Async demand issue + compute-wait arming: zero host sync records.
    W4_CHECK_EQ(be->findIdx("sync"), -1);

    const ExpertLayerStats ls = cache.layerStats(0);
    W4_CHECK_EQ(ls.evictions, 1u);
    W4_CHECK_EQ(ls.evict_async_markers, 1u);
    W4_CHECK_EQ(ls.evict_host_drained, 0u);
    W4_CHECK_EQ(ls.evict_host_drain_syncs, 0u);
    W4_CHECK_EQ(ls.evict_host_drain_polls, 0u);
    W4_CHECK_EQ(ls.evict_host_drain_ns, 0u);

    // Leases retained across eviction/reload (no allocator release/re-acquire).
    const int s4 = cache.slotOfExpert(0, 4);
    W4_CHECK(s4 >= 0);
    for (int mm = 0; mm < 3; ++mm)
        W4_CHECK_EQ(cache.slotLeaseId(0, s4, mm), lid_before[s4][mm]);
    W4_CHECK_EQ(cache.slotOfExpert(0, 1), -1);

    // Token-boundary finalize completes the async demand load; bytes are the
    // canonical expert-4 tier bytes in the same physical slot.
    cache.endStep();
    W4_CHECK_EQ(cache.slotState(0, s4), ExpertSlotState::Ready);
    const int gidx = ctx.vm.find_pool(vram_pool::expertGate(0));
    W4_CHECK(gidx >= 0);
    const uint8_t * got = static_cast<const uint8_t *>(ctx.vm.pool_base(gidx)) +
                          static_cast<size_t>(s4) * cache.gateUpStride();
    W4_CHECK(std::memcmp(got,
                         tier.gate.data() +
                             static_cast<size_t>(4) * cache.gateUpStride(),
                         128) == 0);

    const ExpertCache::GlobalStats gs = cache.globalStats();
    W4_CHECK_EQ(gs.evict_async_markers, 1u);
    W4_CHECK_EQ(gs.evict_host_drain_polls, 0u);
    W4_CHECK_EQ(gs.evict_host_drain_syncs, 0u);
    W4_CHECK_EQ(gs.evict_host_drained, 0u);
}

// Host stride must equal the FixedSlot pool geometry; bind-time validation
// turns a stale per-layer quant plan into an actionable error instead of a
// late ExpertCache lease pointer mismatch on the first expert upload.
void test_expert_host_stride_validation() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 2, 4, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    std::shared_ptr<ICopyBackend> be = make_mock_copy_backend();

    ExpertCacheConfig cfg;
    cfg.layer_ids = {0};
    cfg.num_experts = 12;
    cfg.top_k = 3;
    cfg.hidden = 192;
    cfg.expert_ff = 96;
    cfg.w_type = 8;
    cfg.slots_per_layer = 3;
    ExpertCache cache(cfg, be, &ctx.vm);
    ExpertHostTier tier = makeExpertTier(cache, 12);

    auto expect_mismatch = [&](ExpertHostSource bad, const char * matrix) {
        bool threw = false;
        try {
            cache.setHostSource(0, bad);
        } catch (const std::runtime_error & e) {
            const std::string msg = e.what();
            threw = msg.find("host stride mismatch for layer 0") != std::string::npos &&
                    msg.find(matrix) != std::string::npos;
        }
        W4_CHECK(threw);
    };
    ExpertHostSource bad = tier.src;
    bad.gate_stride += 1;
    expect_mismatch(bad, "gate");
    bad = tier.src;
    bad.up_stride += 1;
    expect_mismatch(bad, "up");
    bad = tier.src;
    bad.down_stride += 1;
    expect_mismatch(bad, "down");

    cache.setHostSource(0, tier.src);
}

// ---------------------------------------------------------------------------
// 12. MTP commit releases shadow leases fenced by the shared copy-marker
//     event (boundary drain + event fence; never fence 0).
// ---------------------------------------------------------------------------
void test_mtp_commit_stream_fence() {
    ModelSpec spec;
    std::string err;
    W4_CHECK(loadTiny(spec, err));
    VramPlanResult r;
    W4_CHECK(buildTiny(r, err, 1, 4, 3));
    VmCtx ctx;
    W4_CHECK(ctx.init(r));
    auto be = std::make_shared<OrderBackend>();

    SessionManagerConfig sc;
    sc.max_sessions = 1;
    SessionManager sm(spec, be, sc, &ctx.vm);
    const int a = sm.createSession();
    W4_CHECK(a >= 0);
    W4_CHECK(sm.allocDeviceStates(a));

    W4_CHECK(sm.beginTentative(a));
    std::vector<uint64_t> shadow_events;
    for (const auto & rec : be->recs)
        if (rec.op == "d2d") shadow_events.push_back(rec.ev);
    W4_CHECK(!shadow_events.empty());
    // One shared copy-marker event follows every shadow D2D copy; the compute
    // stream is ordered after that marker via a single cross-stream wait.
    const int cm = be->findIdx("copyMarker");
    W4_CHECK(cm >= 0);
    const uint64_t cm_ev = be->recs[cm].ev;
    for (uint64_t ev : shadow_events)
        W4_CHECK(be->findIdx("d2d", ev) < cm);
    W4_CHECK(be->ordered("copyMarker", cm_ev, "waitCompute", cm_ev));

    be->recs.clear();
    W4_CHECK(sm.commitTentative(a));
    // Commit boundary drains the shared marker before releasing shadow leases
    // with it as the fence (never fence 0).
    W4_CHECK(be->ordered("sync", cm_ev, "release", cm_ev));
    mem::Stats st{};
    ctx.vm.stats(&st);
    const mem::PoolStats * tp = poolStats(st, vram_pool::kTentative());
    W4_CHECK(tp && tp->live_leases == 0u);

    W4_CHECK(sm.destroySession(a));
    ctx.vm.stats(&st);
    W4_CHECK_EQ(st.live_leases, 0u);
    W4_CHECK_EQ(st.used_bytes, 0u);
}

} // namespace

int main() {
    test_budget_rejection();
    test_tiny_geometry();
    test_qwen4_geometry_400k();
    test_slot_generation_and_fence();
    test_session_destroy_leak();
    test_page_cow_rollback_vram();
    test_page_spill_reload_vram();
    test_expert_pool_leases_vram();
    test_session_spill_resume_vram();
    test_session_mtp_tentative_vram();
    test_page_stream_order();
    test_broker_fence_gated_release();
    test_expert_stream_order();
    test_expert_evict_deferred_reclaim();
    test_mtp_commit_stream_fence();
    test_expert_host_stride_validation();
    return w4test::finish("test_vram_w4_integration");
}
