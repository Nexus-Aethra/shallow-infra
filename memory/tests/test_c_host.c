/* Pure C11 runtime test of the shallow-infra-memory C ABI.
 * Implements a self-contained malloc backend via the pure-C function table
 * (si_memory_backend_ops_t) — no C++ types, no C++ headers.  Exercises the
 * single instance, physical page pool, device page table, segment pool and
 * segment table, plus double-destroy / stale-handle rejection. */
#include "shallow_infra/memory/abi.h"
#include "shallow_infra/memory/c_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct c_ev {
    int ready;
} c_ev_t;

static void * c_device_alloc(void * ud, uint64_t bytes) {
    (void)ud;
    return malloc((size_t)bytes);
}
static int c_device_free(void * ud, void * ptr, uint64_t bytes) {
    (void)ud; (void)bytes;
    free(ptr);
    return 0;
}
static int c_memory_info(void * ud, uint64_t * f, uint64_t * t) {
    (void)ud;
    if (f) *f = 64ull << 20;
    if (t) *t = 64ull << 20;
    return 0;
}
static void * c_host_alloc(void * ud, uint64_t bytes, uint32_t pinned) {
    (void)ud; (void)pinned;
    return malloc((size_t)bytes);
}
static int c_host_free(void * ud, void * ptr, uint64_t bytes) {
    (void)ud; (void)bytes;
    free(ptr);
    return 0;
}
static int c_h2d(void * ud, void * d, const void * s, uint64_t n, void * st) {
    (void)ud; (void)st;
    if (!d || !s) return 1;
    memcpy(d, s, (size_t)n);
    return 0;
}
static int c_d2h(void * ud, void * d, const void * s, uint64_t n, void * st) {
    (void)ud; (void)st;
    if (!d || !s) return 1;
    memcpy(d, s, (size_t)n);
    return 0;
}
static int c_d2d(void * ud, void * d, const void * s, uint64_t n, void * st) {
    (void)ud; (void)st; (void)d; (void)s; (void)n;
    return 0;
}
static int c_memset_dev(void * ud, void * d, int v, uint64_t n, void * st) {
    (void)ud; (void)st;
    if (!d) return 1;
    memset(d, v, (size_t)n);
    return 0;
}
static void * c_stream_create(void * ud, uint32_t nb) {
    (void)ud; (void)nb;
    return (void *)&c_stream_create;
}
static int c_stream_destroy(void * ud, void * s) { (void)ud; (void)s; return 0; }
static int c_stream_sync(void * ud, void * s) { (void)ud; (void)s; return 0; }
static int c_stream_wait(void * ud, void * s, void * e) { (void)ud; (void)s; (void)e; return 0; }
static int c_device_sync(void * ud) { (void)ud; return 0; }
static void * c_event_create(void * ud, uint32_t b) {
    (void)ud; (void)b;
    c_ev_t * ev = (c_ev_t *)malloc(sizeof(c_ev_t));
    if (ev) ev->ready = 0;
    return ev;
}
static int c_event_destroy(void * ud, void * e) { (void)ud; free(e); return 0; }
static int c_event_record(void * ud, void * e, void * s) {
    (void)ud; (void)s;
    if (!e) return 1;
    ((c_ev_t *)e)->ready = 1;  /* immediate completion in this host mock */
    return 0;
}
static int c_event_wait(void * ud, void * e, void * s) {
    (void)ud; (void)e; (void)s;
    return 0;
}
static int c_event_query(void * ud, void * e) {
    (void)ud;
    if (!e) return -1;
    return ((c_ev_t *)e)->ready ? 1 : 0;
}
static int c_event_sync(void * ud, void * e) {
    (void)ud;
    if (e) ((c_ev_t *)e)->ready = 1;
    return 0;
}

static int failures = 0;
static int checks = 0;
#define CK(cond)                                                          \
    do {                                                                  \
        ++checks;                                                         \
        if (!(cond)) {                                                    \
            ++failures;                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

int main(void) {
    si_memory_backend_ops_t ops;
    si_memory_instance_desc_t desc;
    si_memory_instance_t * inst = NULL;
    memset(&ops, 0, sizeof(ops));
    si_memory_fill_header(&ops.header, (uint32_t)sizeof(ops));
    ops.name = NULL;
    ops.device_alloc = c_device_alloc;
    ops.device_free = c_device_free;
    ops.memory_info = c_memory_info;
    ops.host_alloc = c_host_alloc;
    ops.host_free = c_host_free;
    ops.h2d = c_h2d;
    ops.d2h = c_d2h;
    ops.d2d = c_d2d;
    ops.memset_device = c_memset_dev;
    ops.stream_create = c_stream_create;
    ops.stream_destroy = c_stream_destroy;
    ops.stream_sync = c_stream_sync;
    ops.stream_wait_event = c_stream_wait;
    ops.device_sync = c_device_sync;
    ops.event_create = c_event_create;
    ops.event_destroy = c_event_destroy;
    ops.event_record = c_event_record;
    ops.event_wait = c_event_wait;
    ops.event_query = c_event_query;
    ops.event_sync = c_event_sync;
    ops.user_data = NULL;

    CK(si_memory_abi_version() == SI_MEMORY_ABI_VERSION);
    memset(&desc, 0, sizeof(desc));
    si_memory_fill_header(&desc.header, (uint32_t)sizeof(desc));
    desc.backend_ops = &ops;
    desc.hbm_budget_bytes = 1u << 20;
    CK(si_memory_instance_create(&desc, &inst) == SI_MEMORY_OK);
    CK(inst != NULL);
    si_memory_instance_t * inst2 = NULL;
    CK(si_memory_instance_create(&desc, &inst2) == SI_MEMORY_ERR_ALREADY_EXISTS);

    /* ---- physical page pool ---- */
    si_page_pool_config_t pcfg;
    memset(&pcfg, 0, sizeof(pcfg));
    si_memory_fill_header(&pcfg.header, (uint32_t)sizeof(pcfg));
    pcfg.num_pages = 4;
    pcfg.page_bytes = 4096;
    pcfg.alignment = 256;
    si_page_pool_t * pool = NULL;
    CK(si_page_pool_create(inst, &pcfg, &pool) == SI_MEMORY_OK);
    uint32_t phys = SI_MEMORY_INVALID_PAGE;
    CK(si_page_pool_alloc(pool, &phys) == SI_MEMORY_OK);
    CK(phys < 4);
    CK(si_page_pool_destroy(pool) == SI_MEMORY_ERR_BUSY);
    {
        unsigned char src[4096];
        unsigned char got[4096];
        uint64_t done = 0;
        uint32_t errs = 0;
        size_t i;
        for (i = 0; i < sizeof(src); ++i) src[i] = (unsigned char)(i * 3 + 1);
        CK(si_page_pool_begin_load(pool, phys, src, (uint64_t)sizeof(src)) == SI_MEMORY_OK);
        CK(si_page_pool_poll(pool, &done, &errs) == SI_MEMORY_OK);
        CK(done == 1 && errs == 0);
        {
            void * p = NULL;
            CK(si_page_pool_page_ptr(pool, phys, &p) == SI_MEMORY_OK);
            CK(p != NULL);
            memcpy(got, p, sizeof(got));
            CK(memcmp(src, got, sizeof(src)) == 0);
        }
        CK(si_page_pool_retire(pool, phys, NULL) == SI_MEMORY_OK);
        CK(si_page_pool_poll(pool, &done, &errs) == SI_MEMORY_OK);
        CK(done == 1 && errs == 0);
    }
    CK(si_page_pool_destroy(pool) == SI_MEMORY_OK);
    CK(si_page_pool_destroy(pool) == SI_MEMORY_ERR_INVALID_ARGUMENT); /* P0-1 double destroy */

    /* ---- device page table ---- */
    si_page_table_config_t tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    si_memory_fill_header(&tcfg.header, (uint32_t)sizeof(tcfg));
    tcfg.session_id = 1;
    tcfg.layer = 0;
    tcfg.kind = SI_PAGE_KIND_KV;
    tcfg.num_logical_pages = 8;
    si_page_table_t * tab = NULL;
    CK(si_page_table_create(inst, &tcfg, &tab) == SI_MEMORY_OK);
    CK(si_page_table_begin_update(tab) == SI_MEMORY_OK);
    {
        si_pte_t pte = si_make_pte(1, 1, SI_PAGE_KIND_KV, SI_PTE_VALID);
        si_memory_event_t ev = NULL;
        uint32_t gen = 0, any = 0, errs = 0;
        CK(si_page_table_set_pte(tab, 0, &pte) == SI_MEMORY_OK);
        CK(si_page_table_publish_async(tab, &ev) == SI_MEMORY_OK);
        CK(ev != NULL);
        CK(si_page_table_poll(tab, &any, &errs) == SI_MEMORY_OK);
        CK(any == 1 && errs == 0);
        CK(si_page_table_commit_generation(tab, NULL) == SI_MEMORY_OK);
        CK(si_page_table_active_generation(tab, &gen) == SI_MEMORY_OK);
        CK(gen == 1);
        (void)0;
    }
    CK(si_page_table_destroy(tab) == SI_MEMORY_OK);
    CK(si_page_table_destroy(tab) == SI_MEMORY_ERR_INVALID_ARGUMENT);

    /* ---- segment pool + segment table ---- */
    si_segment_pool_config_t scfg;
    memset(&scfg, 0, sizeof(scfg));
    si_memory_fill_header(&scfg.header, (uint32_t)sizeof(scfg));
    scfg.num_slots = 2;
    scfg.slot_bytes = 512;
    scfg.alignment = 256;
    si_segment_pool_t * sp = NULL;
    CK(si_segment_pool_create(inst, &scfg, &sp) == SI_MEMORY_OK);
    {
        uint32_t slot = SI_MEMORY_INVALID_SLOT;
        uint32_t gen = 0;
        uint64_t trans = 0;
        uint32_t errs = 0;
        unsigned char src[512];
        memset(src, 0x5A, sizeof(src));
        CK(si_segment_pool_alloc(sp, &slot) == SI_MEMORY_OK);
        CK(slot < 2);
        CK(si_segment_pool_begin_load(sp, slot, src, sizeof(src)) == SI_MEMORY_OK);
        CK(si_segment_pool_poll(sp, &trans, &errs) == SI_MEMORY_OK);
        CK(trans == 1 && errs == 0);
        {
            si_segment_slot_info_t si;
            memset(&si, 0, sizeof(si));
            CK(si_segment_pool_slot_info(sp, slot, &si) == SI_MEMORY_OK);
            gen = si.generation;
            CK(gen != 0);
        }
        CK(si_segment_pool_acquire(sp, slot) == SI_MEMORY_OK);
        CK(si_segment_pool_release(sp, slot) == SI_MEMORY_OK);
        CK(si_segment_pool_retire(sp, slot, gen + 1, NULL) == SI_MEMORY_ERR_BAD_STATE);
        CK(si_segment_pool_retire(sp, slot, gen, NULL) == SI_MEMORY_OK);
        CK(si_segment_pool_poll(sp, &trans, &errs) == SI_MEMORY_OK);
        CK(trans == 1 && errs == 0);
    }
    CK(si_segment_pool_destroy(sp) == SI_MEMORY_OK);
    CK(si_segment_pool_destroy(sp) == SI_MEMORY_ERR_INVALID_ARGUMENT);

    si_segment_table_config_t stcfg;
    memset(&stcfg, 0, sizeof(stcfg));
    si_memory_fill_header(&stcfg.header, (uint32_t)sizeof(stcfg));
    stcfg.layer = 0;
    stcfg.num_experts = 8;
    si_segment_table_t * st = NULL;
    CK(si_segment_table_create(inst, &stcfg, &st) == SI_MEMORY_OK);
    CK(si_segment_table_begin_update(st) == SI_MEMORY_OK);
    {
        si_segment_entry_t e = si_make_segment_entry(0, 1, 2, SI_SEG_VALID);
        si_memory_event_t ev = NULL;
        uint32_t gen = 0;
        CK(si_segment_table_set_entry(st, 2, &e) == SI_MEMORY_OK);
        CK(si_segment_table_publish_async(st, &ev) == SI_MEMORY_OK);
        CK(si_segment_table_commit_generation(st, NULL) == SI_MEMORY_OK);
        CK(si_segment_table_active_generation(st, &gen) == SI_MEMORY_OK);
        CK(gen == 1);
    }
    CK(si_segment_table_destroy(st) == SI_MEMORY_OK);
    CK(si_segment_table_destroy(st) == SI_MEMORY_ERR_INVALID_ARGUMENT);

    /* ---- pure helpers ---- */
    {
        si_pte_t pte = si_make_pte(2, 5, SI_PAGE_KIND_KV, SI_PTE_VALID);
        uint32_t gens[4] = {0, 0, 5, 0};
        si_segment_entry_t tab2[3];
        memset(tab2, 0, sizeof(tab2));
        tab2[1] = si_make_segment_entry(0, 1, 1, SI_SEG_VALID);
        CK(si_device_page_lookup(&pte, 1, 0, gens, 4, SI_PAGE_KIND_KV, 1) == 2);
        CK(si_device_page_lookup(&pte, 1, 0, gens, 4, SI_PAGE_KIND_GDN, 1) == SI_MEMORY_INVALID_PAGE);
        CK(si_device_segment_lookup(tab2, 3, 1, NULL, 1) == 0);
    }

    CK(si_memory_instance_destroy(inst) == SI_MEMORY_OK);
    CK(si_memory_instance_destroy(inst) == SI_MEMORY_ERR_NO_INSTANCE);
    if (failures == 0) {
        printf("test_c_host: OK (%d checks, pure C11)\n", checks);
        return 0;
    }
    printf("test_c_host: FAILED (%d failures / %d checks)\n", failures, checks);
    return 1;
}
