// C ABI v0 tests: single-instance contract, pure-C backend ops table, handle
// registry tokens (double destroy / stale handle / wrong kind rejected WITHOUT
// dereferencing freed memory — run under ASan), BUSY destroy guards, page
// pool / page table / segment pool / segment table C wrappers, header/version
// validation, range/overflow checks, failure injection through the C backend.
#include "c_test_backend.hpp"
#include "shallow_infra/memory/c_api.h"
#include "shallow_infra/memory/nexusdb_vram_engine.h"
#include "test_util.hpp"

using namespace si::memory::test;

static si_memory_instance_desc_t mkDesc(const si_memory_backend_ops_t * ops,
                                        uint64_t budget) {
    si_memory_instance_desc_t d{};
    si_memory_fill_header(&d.header, sizeof(d));
    d.backend_ops = ops;
    d.hbm_budget_bytes = budget;
    return d;
}

#define CHECK_ST(a, b) CHECK((a) == (b))

static void testVersionAndValidation(MockBackend & b, si_memory_backend_ops_t & ops) {
    CHECK(si_memory_abi_version() == SI_MEMORY_ABI_VERSION);
    CHECK(std::strcmp(si_memory_abi_version_string(), "0.1.0") == 0);
    CHECK(std::strcmp(si_memory_library_version(), "0.1.0-abi0") == 0);
    CHECK(std::strcmp(si_memory_status_string(SI_MEMORY_ERR_BUSY), "BUSY") == 0);
    CHECK(std::strcmp(si_memory_status_string((si_memory_status_t)99), "UNKNOWN") == 0);
    si_memory_struct_header_t h{};
    si_memory_fill_header(&h, 123);
    CHECK(h.struct_size == 123 && h.abi_version == SI_MEMORY_ABI_VERSION);

    si_memory_instance_t * inst = nullptr;
    // null args / bad header / bad ops / bad budget
    CHECK_ST(si_memory_instance_create(nullptr, &inst), SI_MEMORY_ERR_INVALID_ARGUMENT);
    CHECK_ST(si_memory_instance_create(nullptr, nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT);
    si_memory_instance_desc_t d = mkDesc(&ops, 1u << 20);
    CHECK_ST(si_memory_instance_create(&d, nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT);
    d.backend_ops = nullptr;
    CHECK_ST(si_memory_instance_create(&d, &inst), SI_MEMORY_ERR_INVALID_ARGUMENT);
    d.backend_ops = &ops;
    d.header.abi_version = SI_MEMORY_ABI_VERSION + (1u << 16);  // major mismatch
    CHECK_ST(si_memory_instance_create(&d, &inst), SI_MEMORY_ERR_UNSUPPORTED_VERSION);
    d.header.abi_version = SI_MEMORY_ABI_VERSION;
    d.header.struct_size = sizeof(d) - 4;
    CHECK_ST(si_memory_instance_create(&d, &inst), SI_MEMORY_ERR_INVALID_ARGUMENT);
    d.header.struct_size = sizeof(d);
    d.hbm_budget_bytes = 512;  // < 1024
    CHECK_ST(si_memory_instance_create(&d, &inst), SI_MEMORY_ERR_INVALID_ARGUMENT);
    d.hbm_budget_bytes = 1u << 20;
    // no instance yet
    CHECK_ST(si_memory_instance_get(&inst), SI_MEMORY_ERR_NO_INSTANCE);
    CHECK_ST(si_memory_instance_destroy(nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT);
    CHECK_ST(si_memory_instance_live_handles(nullptr, nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT);

    // backend ops validation: missing required callback rejected
    si_memory_backend_ops_t bad = ops;
    bad.h2d = nullptr;
    si_memory_instance_desc_t d2 = mkDesc(&bad, 1u << 20);
    CHECK_ST(si_memory_instance_create(&d2, &inst), SI_MEMORY_ERR_INVALID_ARGUMENT);
    // bad ops header (struct_size too small)
    bad = ops;
    bad.header.struct_size = 4;
    d2 = mkDesc(&bad, 1u << 20);
    CHECK_ST(si_memory_instance_create(&d2, &inst), SI_MEMORY_ERR_INVALID_ARGUMENT);
    (void)b;
}

static void testInstanceLifecycleAndPool(MockBackend & b, si_memory_backend_ops_t & ops) {
    b.total_bytes = 64ull << 20;
    b.free_bytes = 64ull << 20;
    b.alloc_calls = 0;
    b.free_calls = 0;
    si_memory_instance_t * inst = nullptr;
    si_memory_instance_desc_t d = mkDesc(&ops, 1u << 20);  // explicit 1 MiB budget
    CHECK_ST(si_memory_instance_create(&d, &inst), SI_MEMORY_OK);
    CHECK(inst != nullptr);
    CHECK(b.alloc_calls == 1);  // single VramManager arena allocation
    // second instance rejected
    si_memory_instance_t * inst2 = nullptr;
    CHECK_ST(si_memory_instance_create(&d, &inst2), SI_MEMORY_ERR_ALREADY_EXISTS);
    si_memory_instance_t * got = nullptr;
    CHECK_ST(si_memory_instance_get(&got), SI_MEMORY_OK);
    CHECK(got == inst);
    uint32_t live = 99;
    CHECK_ST(si_memory_instance_live_handles(inst, &live), SI_MEMORY_OK);
    CHECK(live == 0);
    // P2-4: bad token while an instance exists -> INVALID_ARGUMENT
    CHECK_ST(si_memory_instance_live_handles((si_memory_instance_t *)0x1, &live),
             SI_MEMORY_ERR_INVALID_ARGUMENT);

    // ---- page pool C API ----
    si_page_pool_config_t pc{};
    si_memory_fill_header(&pc.header, sizeof(pc));
    pc.num_pages = 4;
    pc.page_bytes = 4096;
    pc.alignment = 256;
    si_page_pool_t * pool = nullptr;
    // validation
    pc.header.abi_version = 1u << 16;
    CHECK_ST(si_page_pool_create(inst, &pc, &pool), SI_MEMORY_ERR_UNSUPPORTED_VERSION);
    pc.header.abi_version = SI_MEMORY_ABI_VERSION;
    pc.alignment = 3;  // not power of two
    CHECK_ST(si_page_pool_create(inst, &pc, &pool), SI_MEMORY_ERR_INVALID_ARGUMENT);
    pc.alignment = 256;
    pc.num_pages = 0;
    CHECK_ST(si_page_pool_create(inst, &pc, &pool), SI_MEMORY_ERR_INVALID_ARGUMENT);
    pc.num_pages = 4;
    CHECK_ST(si_page_pool_create(nullptr, &pc, &pool), SI_MEMORY_ERR_INVALID_ARGUMENT);
    // page_bytes overflow -> OUT_OF_RANGE
    si_page_pool_config_t huge = pc;
    huge.page_bytes = 0xFFFFFFFFFFFFFFFFull;
    CHECK_ST(si_page_pool_create(inst, &huge, &pool), SI_MEMORY_ERR_INVALID_ARGUMENT);
    // create OK: one lease from pool 0; bridge does not allocate device memory
    const int allocs_after_inst = b.alloc_calls;
    CHECK_ST(si_page_pool_create(inst, &pc, &pool), SI_MEMORY_OK);
    CHECK(pool != nullptr);
    CHECK(b.alloc_calls == allocs_after_inst);
    CHECK_ST(si_memory_instance_live_handles(inst, &live), SI_MEMORY_OK);
    CHECK(live == 1);
    // instance destroy refused while a handle is alive
    CHECK_ST(si_memory_instance_destroy(inst), SI_MEMORY_ERR_BUSY);

    uint32_t phys = 12345;
    CHECK_ST(si_page_pool_alloc(pool, &phys), SI_MEMORY_OK);
    CHECK(phys < 4);
    // page pool destroy refused while a page is allocated (BUSY)
    CHECK_ST(si_page_pool_destroy(pool), SI_MEMORY_ERR_BUSY);
    // out-of-range / bad-state errors
    CHECK_ST(si_page_pool_acquire(pool, 9), SI_MEMORY_ERR_OUT_OF_RANGE);
    CHECK_ST(si_page_pool_release(pool, phys), SI_MEMORY_ERR_BAD_STATE);
    CHECK_ST(si_page_pool_begin_load(pool, 9, "x", 4), SI_MEMORY_ERR_OUT_OF_RANGE);
    CHECK_ST(si_page_pool_begin_load(pool, phys, nullptr, 4), SI_MEMORY_ERR_INVALID_ARGUMENT);
    uint8_t src[4096];
    std::memset(src, 0xAB, sizeof(src));
    CHECK_ST(si_page_pool_begin_load(pool, phys, src, sizeof(src)), SI_MEMORY_OK);
    uint32_t stv = 99;
    CHECK_ST(si_page_pool_page_state(pool, phys, &stv), SI_MEMORY_OK);
    CHECK(stv == SI_PAGE_STATE_LOADING);
    uint64_t done = 0;
    uint32_t errs = 0;
    CHECK_ST(si_page_pool_poll(pool, &done, &errs), SI_MEMORY_OK);
    CHECK(done == 1 && errs == 0);
    CHECK_ST(si_page_pool_page_state(pool, phys, &stv), SI_MEMORY_OK);
    CHECK(stv == SI_PAGE_STATE_READY);
    si_page_info_t pi{};
    CHECK_ST(si_page_pool_page_info(pool, phys, &pi), SI_MEMORY_OK);
    CHECK(pi.state == SI_PAGE_STATE_READY && pi.generation == 1 && pi.refcount == 0);
    si_page_pool_stats_t pst{};
    CHECK_ST(si_page_pool_stats(pool, &pst), SI_MEMORY_OK);
    CHECK(pst.ready_pages == 1 && pst.free_pages == 3);
    void * base = nullptr;
    CHECK_ST(si_page_pool_device_base(pool, &base), SI_MEMORY_OK);
    CHECK(base != nullptr);
    CHECK_ST(si_page_pool_generation_table(pool, (const uint32_t **)&base), SI_MEMORY_OK);
    // P1-4/P2: dirty READY rejects begin_load; explicit discard is the only
    // way to drop dirty content -> FREE; then reallocate/load/retire cleanly.
    CHECK_ST(si_page_pool_mark_dirty(pool, phys), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_begin_load(pool, phys, src, sizeof(src)),
             SI_MEMORY_ERR_BAD_STATE);
    // Explicit promote/demote swap interface: dirty D2H writeback via demote,
    // fail-closed while borrowed, clean/poll clears dirty, inactive fail-closed.
    CHECK_ST(si_page_pool_promote(pool, phys, src, sizeof(src)),
             SI_MEMORY_ERR_BAD_STATE);  // dirty READY rejected (P1-4)
    CHECK_ST(si_page_pool_acquire(pool, phys), SI_MEMORY_OK);
    uint8_t dst[4096];
    std::memset(dst, 0, sizeof(dst));
    CHECK_ST(si_page_pool_demote(pool, phys, dst, sizeof(dst)),
             SI_MEMORY_ERR_BAD_STATE);  // borrowed page cannot demote
    CHECK_ST(si_page_pool_release(pool, phys), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_demote(pool, phys, dst, sizeof(dst)), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_page_state(pool, phys, &stv), SI_MEMORY_OK);
    CHECK(stv == SI_PAGE_STATE_SPILLING);
    CHECK_ST(si_page_pool_acquire(pool, phys), SI_MEMORY_ERR_BAD_STATE);
    CHECK_ST(si_page_pool_poll(pool, &done, &errs), SI_MEMORY_OK);
    CHECK(done == 1 && errs == 0);
    CHECK_ST(si_page_pool_page_info(pool, phys, &pi), SI_MEMORY_OK);
    CHECK(pi.state == SI_PAGE_STATE_READY && pi.dirty == 0 && pi.generation == 1);
    CHECK(dst[0] == 0xAB && dst[sizeof(dst) - 1] == 0xAB);
    // clean READY can be explicitly promoted again (H2D), then discarded.
    std::memset(dst, 0xCD, sizeof(dst));
    CHECK_ST(si_page_pool_promote(pool, phys, dst, sizeof(dst)), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_poll(pool, &done, &errs), SI_MEMORY_OK);
    CHECK(done == 1 && errs == 0);
    CHECK_ST(si_page_pool_promote(pool, phys, nullptr, sizeof(dst)),
             SI_MEMORY_ERR_INVALID_ARGUMENT);
    CHECK_ST(si_page_pool_demote(pool, phys, dst, 0),
             SI_MEMORY_ERR_OUT_OF_RANGE);
    CHECK_ST(si_page_pool_discard(pool, phys), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_page_state(pool, phys, &stv), SI_MEMORY_OK);
    CHECK(stv == SI_PAGE_STATE_FREE);
    // unmapped/FREE page: promote & demote fail closed (no silent overwrite)
    CHECK_ST(si_page_pool_promote(pool, phys, dst, sizeof(dst)),
             SI_MEMORY_ERR_BAD_STATE);
    CHECK_ST(si_page_pool_demote(pool, phys, dst, sizeof(dst)),
             SI_MEMORY_ERR_BAD_STATE);
    CHECK_ST(si_page_pool_alloc(pool, &phys), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_begin_load(pool, phys, src, sizeof(src)), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_poll(pool, &done, &errs), SI_MEMORY_OK);
    CHECK(done == 1 && errs == 0);
    CHECK_ST(si_page_pool_page_info(pool, phys, &pi), SI_MEMORY_OK);
    CHECK(pi.generation == 2);
    // retire clean page -> free, then destroy pool succeeds
    CHECK_ST(si_page_pool_retire(pool, phys, nullptr), SI_MEMORY_OK);
    CHECK_ST(si_page_pool_poll(pool, &done, &errs), SI_MEMORY_OK);
    CHECK(done == 1 && errs == 0);
    uint32_t busy = 99;
    CHECK_ST(si_page_pool_busy(pool, &busy), SI_MEMORY_OK);
    CHECK(busy == 0);
    CHECK_ST(si_page_pool_destroy(pool), SI_MEMORY_OK);
    // P0-1: double destroy must NOT dereference freed memory; returns INVALID_ARGUMENT
    CHECK_ST(si_page_pool_destroy(pool), SI_MEMORY_ERR_INVALID_ARGUMENT);
    // stale handle used after destroy rejected, no crash
    CHECK_ST(si_page_pool_alloc(pool, &phys), SI_MEMORY_ERR_INVALID_ARGUMENT);
    CHECK_ST(si_memory_instance_live_handles(inst, &live), SI_MEMORY_OK);
    CHECK(live == 0);
    // destroy instance OK: releases the single arena
    CHECK_ST(si_memory_instance_destroy(inst), SI_MEMORY_OK);
    CHECK(b.free_calls >= 1);
    CHECK_ST(si_memory_instance_destroy(inst), SI_MEMORY_ERR_NO_INSTANCE);
    CHECK_ST(si_memory_instance_get(&inst), SI_MEMORY_ERR_NO_INSTANCE);
    // destroy with wrong token
    CHECK_ST(si_memory_instance_destroy((si_memory_instance_t *)0x1234),
             SI_MEMORY_ERR_NO_INSTANCE);
    // recreate works after destroy (bridge reset) and budget=0 uses memory_info
    b.free_bytes = 2u << 20;
    b.alloc_calls = 0;
    si_memory_instance_desc_t d0 = mkDesc(&ops, 0);
    CHECK_ST(si_memory_instance_create(&d0, &inst), SI_MEMORY_OK);
    CHECK(b.alloc_calls == 1);
    CHECK_ST(si_memory_instance_destroy(inst), SI_MEMORY_OK);
    b.free_bytes = 64ull << 20;
}

static void testPageTableAndSegmentC(MockBackend & b, si_memory_backend_ops_t & ops) {
    si_memory_instance_t * inst = nullptr;
    si_memory_instance_desc_t d = mkDesc(&ops, 2u << 20);
    CHECK_ST(si_memory_instance_create(&d, &inst), SI_MEMORY_OK);

    // ---- page table ----
    si_page_table_config_t tc{};
    si_memory_fill_header(&tc.header, sizeof(tc));
    tc.session_id = 3;
    tc.layer = 1;
    tc.kind = SI_PAGE_KIND_KV;
    tc.num_logical_pages = 8;
    si_page_table_t * tab = nullptr;
    tc.kind = 99;
    CHECK_ST(si_page_table_create(inst, &tc, &tab), SI_MEMORY_ERR_INVALID_ARGUMENT);
    tc.kind = SI_PAGE_KIND_KV;
    tc.num_logical_pages = 0;
    CHECK_ST(si_page_table_create(inst, &tc, &tab), SI_MEMORY_ERR_INVALID_ARGUMENT);
    tc.num_logical_pages = 8;
    CHECK_ST(si_page_table_create(inst, &tc, &tab), SI_MEMORY_OK);
    CHECK(tab != nullptr);
    uint32_t gen = 9;
    CHECK_ST(si_page_table_active_generation(tab, &gen), SI_MEMORY_OK);
    CHECK(gen == 0);
    CHECK_ST(si_page_table_set_pte(tab, 0, nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT);
    CHECK_ST(si_page_table_begin_update(tab), SI_MEMORY_OK);
    si_pte_t pte = si_make_pte(2, 5, SI_PAGE_KIND_KV, SI_PTE_VALID);
    CHECK_ST(si_page_table_set_pte(tab, 0, &pte), SI_MEMORY_OK);
    CHECK_ST(si_page_table_set_pte(tab, 8, &pte), SI_MEMORY_ERR_OUT_OF_RANGE);
    // publish with delayed events -> destroy BUSY
    b.delay_events = true;
    si_memory_event_t ev = nullptr;
    CHECK_ST(si_page_table_publish_async(tab, &ev), SI_MEMORY_OK);
    CHECK(ev != nullptr);
    CHECK_ST(si_page_table_destroy(tab), SI_MEMORY_ERR_BUSY);
    b.completeAll();
    uint32_t any = 9, errors = 9;
    CHECK_ST(si_page_table_poll(tab, &any, &errors), SI_MEMORY_OK);
    CHECK(any == 1 && errors == 0);
    CHECK_ST(si_page_table_commit_generation(tab, nullptr), SI_MEMORY_OK);
    CHECK_ST(si_page_table_active_generation(tab, &gen), SI_MEMORY_OK);
    CHECK(gen == 1);
    const si_pte_t * act = nullptr;
    CHECK_ST(si_page_table_active_table(tab, &act), SI_MEMORY_OK);
    CHECK(act != nullptr);
    // guarded readback via mock backend
    si_pte_t rd[8];
    CHECK(b.readDev(act, rd, sizeof(rd)));
    CHECK(rd[0].phys_page == 2 && rd[0].generation == 5 && rd[0].kind == SI_PAGE_KIND_KV &&
          rd[0].flags == SI_PTE_VALID);
    CHECK(rd[1].flags == 0);
    si_page_table_stats_t ts{};
    CHECK_ST(si_page_table_stats(tab, &ts), SI_MEMORY_OK);
    CHECK(ts.publish_count == 1 && ts.commit_count == 1);
    CHECK_ST(si_page_table_destroy(tab), SI_MEMORY_OK);
    CHECK_ST(si_page_table_destroy(tab), SI_MEMORY_ERR_INVALID_ARGUMENT);  // double destroy

    // event failure injection through C backend: h2d fails -> publish error
    si_page_table_t * tab2 = nullptr;
    CHECK_ST(si_page_table_create(inst, &tc, &tab2), SI_MEMORY_OK);
    CHECK_ST(si_page_table_begin_update(tab2), SI_MEMORY_OK);
    CHECK_ST(si_page_table_set_pte(tab2, 1, &pte), SI_MEMORY_OK);
    b.fail_h2d_times = 1;
    CHECK_ST(si_page_table_publish_async(tab2, &ev), SI_MEMORY_ERR_BAD_STATE);
    CHECK_ST(si_page_table_stats(tab2, &ts), SI_MEMORY_OK);
    CHECK(ts.copy_failures == 1);
    // event_query<0 during poll -> fail closed, no pending commit
    CHECK_ST(si_page_table_publish_async(tab2, &ev), SI_MEMORY_OK);
    b.fail_event_query_negative_times = 1;
    CHECK_ST(si_page_table_poll(tab2, &any, &errors), SI_MEMORY_OK);
    CHECK(any == 1 && errors == 1);
    CHECK_ST(si_page_table_stats(tab2, &ts), SI_MEMORY_OK);
    CHECK(ts.event_errors == 1);
    CHECK_ST(si_page_table_destroy(tab2), SI_MEMORY_OK);
    CHECK_ST(si_page_table_destroy(tab2), SI_MEMORY_ERR_INVALID_ARGUMENT);

    // ---- segment pool + table ----
    b.delay_events = false;
    si_segment_pool_config_t spc{};
    si_memory_fill_header(&spc.header, sizeof(spc));
    spc.num_slots = 2;
    spc.slot_bytes = 512;
    spc.alignment = 256;
    si_segment_pool_t * sp = nullptr;
    CHECK_ST(si_segment_pool_create(inst, &spc, &sp), SI_MEMORY_OK);
    uint32_t slot = 99;
    CHECK_ST(si_segment_pool_alloc(sp, &slot), SI_MEMORY_OK);
    CHECK(slot < 2);
    CHECK_ST(si_segment_pool_destroy(sp), SI_MEMORY_ERR_BUSY);  // Reserved slot
    uint8_t src[512];
    std::memset(src, 0x33, sizeof(src));
    CHECK_ST(si_segment_pool_begin_load(sp, slot, src, sizeof(src)), SI_MEMORY_OK);
    uint64_t trans = 0;
    CHECK_ST(si_segment_pool_poll(sp, &trans, &errors), SI_MEMORY_OK);
    CHECK(trans == 1 && errors == 0);
    CHECK_ST(si_segment_pool_acquire(sp, slot), SI_MEMORY_OK);
    CHECK_ST(si_segment_pool_release_after(sp, slot, nullptr), SI_MEMORY_OK);
    CHECK_ST(si_segment_pool_poll(sp, &trans, &errors), SI_MEMORY_OK);
    CHECK(trans == 1 && errors == 0);
    uint32_t inflight = 9;
    CHECK_ST(si_segment_pool_in_flight_copies(sp, &inflight), SI_MEMORY_OK);
    CHECK(inflight == 0);
    si_segment_pool_stats_t sps{};
    CHECK_ST(si_segment_pool_stats(sp, &sps), SI_MEMORY_OK);
    CHECK(sps.load_calls == 1 && sps.generation_bumps == 1);
    CHECK_ST(si_segment_pool_destroy(sp), SI_MEMORY_OK);
    CHECK_ST(si_segment_pool_destroy(sp), SI_MEMORY_ERR_INVALID_ARGUMENT);

    si_segment_table_config_t stc{};
    si_memory_fill_header(&stc.header, sizeof(stc));
    stc.layer = 2;
    stc.num_experts = 4;
    si_segment_table_t * st = nullptr;
    CHECK_ST(si_segment_table_create(inst, &stc, &st), SI_MEMORY_OK);
    CHECK_ST(si_segment_table_begin_update(st), SI_MEMORY_OK);
    si_segment_entry_t se = si_make_segment_entry(0, 1, 1, SI_SEG_VALID);
    CHECK_ST(si_segment_table_set_entry(st, 1, &se), SI_MEMORY_OK);
    CHECK_ST(si_segment_table_set_entry(st, 4, &se), SI_MEMORY_ERR_OUT_OF_RANGE);
    CHECK_ST(si_segment_table_set_entry(st, 1, nullptr), SI_MEMORY_ERR_INVALID_ARGUMENT);
    // wrong-kind handle rejected (no cross-kind confusion)
    CHECK_ST(si_segment_table_destroy((si_segment_table_t *)tab), SI_MEMORY_ERR_INVALID_ARGUMENT);
    CHECK_ST(si_segment_table_publish_async(st, &ev), SI_MEMORY_OK);
    CHECK_ST(si_segment_table_commit_generation(st, nullptr), SI_MEMORY_OK);
    uint32_t sgen = 0;
    CHECK_ST(si_segment_table_active_generation(st, &sgen), SI_MEMORY_OK);
    CHECK(sgen == 1);
    const si_segment_entry_t * sact = nullptr;
    CHECK_ST(si_segment_table_active_table(st, &sact), SI_MEMORY_OK);
    si_segment_entry_t srd[4];
    CHECK(b.readDev(sact, srd, sizeof(srd)));
    CHECK(srd[1].slot == 0 && srd[1].generation == 1 && srd[1].expert_id == 1 &&
          srd[1].flags == SI_SEG_VALID);
    CHECK_ST(si_segment_table_destroy(st), SI_MEMORY_OK);
    CHECK_ST(si_segment_table_destroy(st), SI_MEMORY_ERR_INVALID_ARGUMENT);

    // pure helpers
    uint32_t pgen[4] = {0, 0, 0, 0};
    CHECK(si_device_page_lookup(&pte, 1, 0, pgen, 4, SI_PAGE_KIND_KV, 1) == SI_MEMORY_INVALID_PAGE);
    pgen[2] = 5;
    CHECK(si_device_page_lookup(&pte, 1, 0, pgen, 4, SI_PAGE_KIND_KV, 1) == 2);
    CHECK(si_device_page_lookup(&pte, 1, 1, pgen, 4, SI_PAGE_KIND_KV, 1) == SI_MEMORY_INVALID_PAGE);
    pgen[0] = 1;  // slot 0 generation matches entry
    CHECK(si_device_segment_lookup(srd, 4, 1, pgen, 4) == 0);
    uint32_t none[4] = {0, 0, 0, 0};
    CHECK(si_device_segment_lookup(srd, 4, 1, none, 4) == SI_MEMORY_INVALID_SLOT);
    si_segment_entry_t se2 = si_make_segment_entry(3, 9, 2, SI_SEG_VALID | SI_SEG_IN_USE);
    CHECK(se2.slot == 3 && se2.generation == 9 && se2.expert_id == 2 &&
          se2.flags == (SI_SEG_VALID | SI_SEG_IN_USE));
    si_pte_t p2 = si_make_pte(1, 2, SI_PAGE_KIND_GDN, SI_PTE_VALID | SI_PTE_DIRTY);
    CHECK(p2.phys_page == 1 && p2.generation == 2 && p2.kind == SI_PAGE_KIND_GDN &&
          p2.flags == (SI_PTE_VALID | SI_PTE_DIRTY));

    CHECK_ST(si_memory_instance_destroy(inst), SI_MEMORY_OK);
}

int main() {
    MockBackend b;
    si_memory_backend_ops_t ops = makeCTestOps();
    ops.user_data = &b;
    testVersionAndValidation(b, ops);
    testInstanceLifecycleAndPool(b, ops);
    testPageTableAndSegmentC(b, ops);
    return finishTest("test_instance_c_api");
}
