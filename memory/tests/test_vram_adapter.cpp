// VramBackendAdapter tests: thin device adapter implementing NexusDB
// vram-engine's si_vram_backend_ops_t over the single VramManager + backend.
// Covers HBM leases from pool 0, pageable Host-RAM slots, async HBM<->HostRam
// copies with event-before-copy ordering and fence polling, fail-closed error
// paths (event_create / h2d / d2h / event_record / event_query<0 / unknown
// fence), in-flight copy deallocation guard, and leak-free shutdown.
#include "shallow_infra/memory/nexusdb_adapter.hpp"
#include "test_util.hpp"

using namespace si::memory;
using namespace si::memory::test;

static void testInitAndSlots() {
    ManagerFixture f;
    VramBackendAdapter a;
    std::string err;
    // before manager init / bad args
    CHECK(a.init(&f.mgr, &f.backend, nullptr, &err) == MemoryStatus::NotInitialized);
    CHECK(a.init(nullptr, &f.backend, nullptr, &err) == MemoryStatus::InvalidArgument);
    CHECK(a.init(&f.mgr, nullptr, nullptr, &err) == MemoryStatus::InvalidArgument);
    CHECK(!a.initialized());
    CHECK(f.init(1u << 20, /*guard=*/true));  // device memory PROT_NONE
    CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    CHECK(a.initialized());
    CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::AlreadyExists);
    const si_vram_backend_ops_t * ops = a.ops();
    CHECK(ops != nullptr);
    CHECK(ops->abi_version == SI_VRAM_BACKEND_ABI_VERSION);
    CHECK(ops->user_data == &a);
    CHECK(ops->allocate && ops->deallocate && ops->read_slot && ops->write_slot &&
          ops->begin_copy && ops->poll_fence);

    const uint32_t leases0 = f.mgr.live_leases();
    uint32_t hbm = 99, ram = 99;
    // validation
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_STORE, 4096, &hbm) != 0);
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 0, &hbm) != 0);
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, nullptr) != 0);
    // HBM slot: one VramManager lease (pool 0), no direct backend alloc
    const int alloc_calls_before = f.backend.alloc_calls;
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &hbm) == 0);
    CHECK(f.mgr.live_leases() == leases0 + 1);
    CHECK(f.backend.alloc_calls == alloc_calls_before);
    CHECK(a.liveSlots() == 1 && a.liveBytes() == 4096);
    // Host-RAM slot: pageable host_alloc (not pinned)
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 2048, &ram) == 0);
    CHECK(f.backend.host_live_bytes == 2048);
    CHECK(a.liveSlots() == 2 && a.liveBytes() == 4096 + 2048);
    // oversized HBM allocation fails without leaking a lease
    uint32_t huge = 0;
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 64ull << 20, &huge) != 0);
    CHECK(f.mgr.live_leases() == leases0 + 1);
    CHECK(a.liveBytes() == 4096 + 2048);

    // write_slot / read_slot roundtrip on HBM (goes through backend copies)
    uint8_t src[4096];
    for (int i = 0; i < 4096; ++i) src[i] = static_cast<uint8_t>(i * 5 + 3);
    CHECK(ops->write_slot(ops->user_data, SI_VRAM_TIER_HBM, hbm, src, sizeof(src)) == 0);
    uint8_t dst[4096] = {0};
    CHECK(ops->read_slot(ops->user_data, SI_VRAM_TIER_HBM, hbm, dst, sizeof(dst)) == 0);
    for (int i = 0; i < 4096; ++i) CHECK(dst[i] == src[i]);
    CHECK(f.backend.stream_sync_calls >= 2);  // sync control-plane copies
    // out of range / wrong tier / unknown slot
    CHECK(ops->read_slot(ops->user_data, SI_VRAM_TIER_HBM, hbm, dst, 4097) != 0);
    CHECK(ops->read_slot(ops->user_data, SI_VRAM_TIER_HOST_RAM, hbm, dst, 16) != 0);
    CHECK(ops->write_slot(ops->user_data, SI_VRAM_TIER_HBM, 77, src, 16) != 0);
    CHECK(ops->read_slot(ops->user_data, SI_VRAM_TIER_HBM, hbm, nullptr, 16) != 0);
    // Host-RAM roundtrip (direct host memory)
    uint8_t rsrc[16], rdst[16] = {0};
    for (int i = 0; i < 16; ++i) rsrc[i] = static_cast<uint8_t>(0xA0 + i);
    CHECK(ops->write_slot(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram, rsrc, sizeof(rsrc)) == 0);
    CHECK(ops->read_slot(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram, rdst, sizeof(rdst)) == 0);
    for (int i = 0; i < 16; ++i) CHECK(rdst[i] == rsrc[i]);

    // deallocate frees lease / host memory; double deallocate fails
    CHECK(a.deallocate(SI_VRAM_TIER_HBM, hbm) == 0);
    CHECK(f.mgr.live_leases() == leases0);
    CHECK(a.deallocate(SI_VRAM_TIER_HBM, hbm) != 0);
    CHECK(a.deallocate(SI_VRAM_TIER_HOST_RAM, ram) == 0);
    CHECK(f.backend.host_live_bytes == 0);
    CHECK(a.deallocate(SI_VRAM_TIER_HOST_RAM, ram) != 0);
    CHECK(a.liveSlots() == 0 && a.liveBytes() == 0);
    // deallocate with wrong tier rejected
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 1024, &hbm) == 0);
    CHECK(a.deallocate(SI_VRAM_TIER_HOST_RAM, hbm) != 0);
    CHECK(a.deallocate(SI_VRAM_TIER_HBM, hbm) == 0);
    a.shutdown();
    CHECK(!a.initialized());
    CHECK(f.mgr.live_leases() == leases0);
}

static void testCopiesAndFences() {
    ManagerFixture f;
    CHECK(f.init(1u << 20));
    VramBackendAdapter a;
    std::string err;
    CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
    const si_vram_backend_ops_t * ops = a.ops();
    uint32_t hbm = 0, ram = 0, hbm2 = 0;
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &hbm) == 0);
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &hbm2) == 0);
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 4096, &ram) == 0);
    uint8_t payload[4096];
    for (int i = 0; i < 4096; ++i) payload[i] = static_cast<uint8_t>(i ^ 0xC3);
    for (int i = 0; i < 4096; ++i) payload[i] = static_cast<uint8_t>(i * 9 + 1);

    // ---- async HBM -> HostRam copy ----
    si_vram_copy_req_t req{};
    req.src_tier = SI_VRAM_TIER_HBM;
    req.src_slot = hbm;
    req.dst_tier = SI_VRAM_TIER_HOST_RAM;
    req.dst_slot = ram;
    req.bytes = sizeof(payload);
    // seed HBM synchronously
    CHECK(ops->write_slot(ops->user_data, SI_VRAM_TIER_HBM, hbm, payload, sizeof(payload)) == 0);
    f.backend.delay_events = true;
    const int ev_before = f.backend.event_create_calls;
    uint64_t fence = 0;
    CHECK(ops->begin_copy(ops->user_data, &req, &fence) == 0);
    CHECK(fence != 0);
    CHECK(f.backend.event_create_calls == ev_before + 1);  // event created per copy
    CHECK(f.backend.events_recorded >= 1);
    CHECK(a.copyCalls() == 1);
    CHECK(a.copyErrors() == 0);
    // in-flight copy references both slots: deallocate refused (fail-closed)
    CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HBM, hbm) != 0);
    CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram) != 0);
    uint32_t ready = 77;
    CHECK(ops->poll_fence(ops->user_data, fence, &ready) == 0);
    CHECK(ready == 0);  // pending
    f.backend.completeAll();
    CHECK(ops->poll_fence(ops->user_data, fence, &ready) == 0);
    CHECK(ready == 1);
    // poll again: fence consumed -> unknown -> fail closed (non-zero)
    CHECK(ops->poll_fence(ops->user_data, fence, &ready) != 0);
    CHECK(a.fenceErrors() == 1);

    // async HostRam -> HBM copy of a second buffer
    uint8_t payload2[2048];
    for (int i = 0; i < 2048; ++i) payload2[i] = static_cast<uint8_t>(0x30 + (i & 0x3F));
    CHECK(ops->write_slot(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram, payload2, sizeof(payload2)) == 0);
    si_vram_copy_req_t req2{};
    req2.src_tier = SI_VRAM_TIER_HOST_RAM;
    req2.src_slot = ram;
    req2.dst_tier = SI_VRAM_TIER_HBM;
    req2.dst_slot = hbm;
    req2.bytes = sizeof(payload2);
    uint64_t fence2 = 0;
    CHECK(ops->begin_copy(ops->user_data, &req2, &fence2) == 0);
    f.backend.completeAll();
    CHECK(ops->poll_fence(ops->user_data, fence2, &ready) == 0 && ready == 1);
    uint8_t back[2048] = {0};
    CHECK(ops->read_slot(ops->user_data, SI_VRAM_TIER_HBM, hbm, back, sizeof(back)) == 0);
    for (int i = 0; i < 2048; ++i) CHECK(back[i] == payload2[i]);
    // now deallocate succeeds
    CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HBM, hbm) == 0);
    CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram) == 0);

    // ---- invalid begin_copy combinations ----
    f.backend.delay_events = false;
    si_vram_copy_req_t bad{};
    bad.src_tier = SI_VRAM_TIER_HBM;
    bad.src_slot = hbm2;
    bad.dst_tier = SI_VRAM_TIER_HBM;  // HBM->HBM unsupported
    bad.dst_slot = hbm2;
    bad.bytes = 16;
    uint64_t fbad = 0;
    CHECK(ops->begin_copy(ops->user_data, &bad, &fbad) != 0);
    bad.dst_tier = SI_VRAM_TIER_STORE;  // Store tier unsupported
    CHECK(ops->begin_copy(ops->user_data, &bad, &fbad) != 0);
    bad.dst_tier = SI_VRAM_TIER_HBM;
    bad.dst_slot = 999;  // unknown slot
    CHECK(ops->begin_copy(ops->user_data, &bad, &fbad) != 0);
    CHECK(ops->begin_copy(ops->user_data, nullptr, &fbad) != 0);
    CHECK(ops->begin_copy(ops->user_data, &bad, nullptr) != 0);
    // over-size bytes
    uint32_t ram2 = 0;
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 64, &ram2) == 0);
    bad.src_tier = SI_VRAM_TIER_HOST_RAM;
    bad.src_slot = ram2;
    bad.dst_tier = SI_VRAM_TIER_HBM;
    bad.dst_slot = hbm2;
    bad.bytes = 128;  // dst/hbm2 allows but src allows only 64
    CHECK(ops->begin_copy(ops->user_data, &bad, &fbad) != 0);

    // ---- failure injection on copy paths ----
    bad.bytes = 16;
    // event_create failure: no copy issued
    f.backend.fail_event_create_times = 1;
    const uint64_t h2d_before = f.backend.h2d_bytes + f.backend.d2h_bytes;
    const uint64_t errs_before = a.copyErrors();
    CHECK(ops->begin_copy(ops->user_data, &bad, &fbad) != 0);
    CHECK(f.backend.h2d_bytes + f.backend.d2h_bytes == h2d_before);
    CHECK(a.copyErrors() == errs_before + 1);
    // h2d failure: event destroyed, failure counted
    // bad is Host->HBM => h2d path
    f.backend.fail_h2d_times = 1;
    const int live_ev = f.backend.events_live;
    CHECK(ops->begin_copy(ops->user_data, &bad, &fbad) != 0);
    CHECK(f.backend.events_live == live_ev);
    CHECK(a.copyErrors() == errs_before + 2);
    // event_record failure: event destroyed + stream_sync quiesce
    f.backend.fail_event_record_times = 1;
    const int sync_before = f.backend.stream_sync_calls;
    CHECK(ops->begin_copy(ops->user_data, &bad, &fbad) != 0);
    CHECK(f.backend.events_live == live_ev);
    CHECK(f.backend.stream_sync_calls > sync_before);
    CHECK(a.copyErrors() == errs_before + 3);
    // d2h failure path (HBM -> Host)
    uint32_t ram3 = 0;
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 64, &ram3) == 0);
    si_vram_copy_req_t d2h_req{};
    d2h_req.src_tier = SI_VRAM_TIER_HBM;
    d2h_req.src_slot = hbm2;
    d2h_req.dst_tier = SI_VRAM_TIER_HOST_RAM;
    d2h_req.dst_slot = ram3;
    d2h_req.bytes = 16;
    f.backend.fail_d2h_times = 1;
    CHECK(ops->begin_copy(ops->user_data, &d2h_req, &fbad) != 0);
    CHECK(f.backend.events_live == live_ev);

    // event_query<0 while polling a copy fence -> error reported fail-closed
    uint64_t fence3 = 0;
    f.backend.delay_events = true;
    CHECK(ops->begin_copy(ops->user_data, &d2h_req, &fence3) == 0);
    CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram3) != 0);
    f.backend.fail_event_query_negative_times = 1;
    CHECK(ops->poll_fence(ops->user_data, fence3, &ready) != 0);
    CHECK(a.fenceErrors() >= 2);
    CHECK(f.backend.events_live == live_ev);
    // slot now free for deallocation after failed copy
    CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram3) == 0);

    // caller-registered external fences (compute fence tokens)
    f.backend.fail_event_query_negative_times = 0;
    f.backend.delay_events = false;
    a.markFenceReady(4242);
    ready = 0;
    CHECK(ops->poll_fence(ops->user_data, 4242, &ready) == 0 && ready == 1);
    CHECK(ops->poll_fence(ops->user_data, 4242, &ready) != 0);  // consumed
    void * tev = f.backend.event_create(false);
    CHECK(tev != nullptr);
    f.backend.delay_events = true;
    a.trackFence(4243, tev);
    CHECK(ops->poll_fence(ops->user_data, 4243, &ready) == 0 && ready == 0);
    f.backend.completeAll();
    CHECK(ops->poll_fence(ops->user_data, 4243, &ready) == 0 && ready == 1);
    f.backend.event_destroy(tev);
    CHECK(ops->poll_fence(ops->user_data, 0, &ready) != 0);  // fence 0 invalid
    CHECK(ops->poll_fence(ops->user_data, 999999, &ready) != 0);

    // shutdown with an in-flight copy: owned event destroyed, leases returned
    f.backend.delay_events = true;
    uint64_t fence4 = 0;
    CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 64, &ram3) == 0);
    CHECK(ops->begin_copy(ops->user_data, &d2h_req, &fence4) == 0);
    const uint32_t leases_before = f.mgr.live_leases();
    CHECK(leases_before >= 1);
    const int live_ev_before = f.backend.events_live;
    a.shutdown();
    CHECK(f.backend.events_live == live_ev_before - 1);  // pending copy event destroyed
    CHECK(f.mgr.live_leases() == 0);
    CHECK(f.backend.host_live_bytes == 0);
    CHECK(a.liveSlots() == 0);
    CHECK(!a.initialized());
    CHECK(a.allocate(SI_VRAM_TIER_HBM, 1024, &hbm) != 0);  // detached
    f.backend.delay_events = false;
}

static void testShutdownDrainAndTainting() {
    // P1-2: shutdown must quiesce the copy stream BEFORE destroying events or
    // freeing slots; a stream_sync failure leaves state intact (fail-closed).
    {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        const si_vram_backend_ops_t * ops = a.ops();
        uint32_t hbm = 0, ram = 0;
        CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &hbm) == 0);
        CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 4096, &ram) == 0);
        uint8_t payload[64] = {1};
        si_vram_copy_req_t req{};
        req.src_tier = SI_VRAM_TIER_HBM;
        req.src_slot = hbm;
        req.dst_tier = SI_VRAM_TIER_HOST_RAM;
        req.dst_slot = ram;
        req.bytes = sizeof(payload);
        f.backend.delay_events = true;
        uint64_t fence = 0;
        CHECK(ops->begin_copy(ops->user_data, &req, &fence) == 0);
        const int events_before = f.backend.events_live;
        CHECK(events_before >= 1);
        f.backend.fail_stream_sync_times = 1;
        CHECK(!a.shutdown());                 // drain failed -> keep everything
        CHECK(a.initialized());
        CHECK(a.liveSlots() == 2);
        CHECK(f.backend.events_live == events_before);
        CHECK(f.mgr.live_leases() >= 1);
        CHECK(a.shutdown());                  // retry succeeds: drain->destroy->free
        CHECK(!a.initialized());
        CHECK(a.liveSlots() == 0);
        CHECK(f.backend.events_live == 0);
        CHECK(f.backend.host_live_bytes == 0);
        CHECK(f.mgr.live_leases() == 0);
    }
    // P0-2/P2-3: event_record fail + stream_sync fail => both slots tainted,
    // begin_copy/deallocate fail-closed, shutdown still releases after sync.
    {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        const si_vram_backend_ops_t * ops = a.ops();
        uint32_t hbm = 0, ram = 0;
        CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &hbm) == 0);
        CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 4096, &ram) == 0);
        si_vram_copy_req_t req{};
        req.src_tier = SI_VRAM_TIER_HBM;
        req.src_slot = hbm;
        req.dst_tier = SI_VRAM_TIER_HOST_RAM;
        req.dst_slot = ram;
        req.bytes = 64;
        f.backend.fail_event_record_times = 1;
        f.backend.fail_stream_sync_times = 1;
        uint64_t fence = 0;
        CHECK(ops->begin_copy(ops->user_data, &req, &fence) != 0);
        CHECK(fence == 0);
        CHECK(f.backend.events_live == 0);
        CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HBM, hbm) != 0);
        CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram) != 0);
        CHECK(ops->begin_copy(ops->user_data, &req, &fence) != 0);
        CHECK(a.shutdown());
        CHECK(a.liveSlots() == 0 && f.backend.host_live_bytes == 0 &&
              f.mgr.live_leases() == 0 && f.backend.events_live == 0);
    }
    // synchronous write_slot stream_sync failure taints the slot
    {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        const si_vram_backend_ops_t * ops = a.ops();
        uint32_t hbm = 0;
        CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 256, &hbm) == 0);
        uint8_t buf[256] = {0};
        f.backend.fail_stream_sync_times = 1;
        CHECK(ops->write_slot(ops->user_data, SI_VRAM_TIER_HBM, hbm, buf, sizeof(buf)) != 0);
        CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HBM, hbm) != 0);
        CHECK(a.shutdown());
        CHECK(a.liveSlots() == 0 && f.mgr.live_leases() == 0);
    }
}

int main() {
    testInitAndSlots();
    testCopiesAndFences();
    testShutdownDrainAndTainting();
    return finishTest("test_vram_adapter");
}
