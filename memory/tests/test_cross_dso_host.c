/* P0-1 cross-DSO gate host: links the unique shared library AND dlopens a
 * plugin that also links it.  Proves one process-wide singleton across DSOs:
 * plugin create -> ALREADY_EXISTS, get -> same token, destroy in plugin
 * resets the host view, plugin create -> host sees the same token. */
#include "shallow_infra/memory/c_api.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    si_memory_backend_ops_t ops;
    int alloc_calls;
    int free_calls;
    uint64_t live_bytes;
} HostBackend;

static const char * hb_name(void * ud) { (void)ud; return "cross-dso-host"; }
static void * hb_dev_alloc(void * ud, uint64_t bytes) {
    HostBackend * b = (HostBackend *)ud;
    ++b->alloc_calls;
    void * p = malloc((size_t)(bytes ? bytes : 1));
    if (p) b->live_bytes += bytes;
    return p;
}
static int hb_dev_free(void * ud, void * ptr, uint64_t bytes) {
    HostBackend * b = (HostBackend *)ud;
    ++b->free_calls;
    if (!ptr) return 1;
    free(ptr);
    b->live_bytes -= (b->live_bytes >= bytes) ? bytes : b->live_bytes;
    return 0;
}
static int hb_mem_info(void * ud, uint64_t * f, uint64_t * t) {
    (void)ud;
    if (f) *f = 64ull << 20;
    if (t) *t = 64ull << 20;
    return 0;
}
static void * hb_host_alloc(void * ud, uint64_t bytes, uint32_t pinned) {
    (void)ud; (void)pinned;
    return malloc((size_t)(bytes ? bytes : 1));
}
static int hb_host_free(void * ud, void * ptr, uint64_t bytes) {
    (void)ud; (void)bytes;
    free(ptr);
    return 0;
}
static int hb_copy(void * ud, void * dst, const void * src, uint64_t n, void * s) {
    (void)ud; (void)s;
    if (!dst || !src) return 1;
    memcpy(dst, src, (size_t)n);
    return 0;
}
static int hb_d2d(void * ud, void * dst, const void * src, uint64_t n, void * s) {
    return hb_copy(ud, dst, src, n, s);
}
static int hb_memset(void * ud, void * dst, int v, uint64_t n, void * s) {
    (void)ud; (void)s;
    if (!dst) return 1;
    memset(dst, v, (size_t)n);
    return 0;
}
static void * hb_stream_create(void * ud, uint32_t nb) {
    (void)ud; (void)nb;
    static char sentinel;
    return &sentinel;
}
static int hb_ok(void * ud, void * p) { (void)ud; (void)p; return 0; }
static int hb_ok2(void * ud, void * p, void * q) { (void)ud; (void)p; (void)q; return 0; }
static int hb_ok_stream(void * ud, void * s) { (void)ud; (void)s; return 0; }
static int hb_device_sync(void * ud) { (void)ud; return 0; }
static void * hb_event_create(void * ud, uint32_t b) {
    (void)ud; (void)b;
    static char ev_sentinel;
    return &ev_sentinel;
}
static int hb_event_destroy(void * ud, void * e) { (void)ud; (void)e; return 0; }
static int hb_event_record(void * ud, void * e, void * s) {
    (void)ud; (void)e; (void)s;
    return 0;
}
static int hb_event_query(void * ud, void * e) { (void)ud; (void)e; return 1; }
static int hb_event_sync(void * ud, void * e) { (void)ud; (void)e; return 0; }

static void fill_ops(HostBackend * b) {
    memset(&b->ops, 0, sizeof(b->ops));
    si_memory_backend_ops_t * o = &b->ops;
    si_memory_fill_header(&o->header, (uint32_t)sizeof(*o));
    o->user_data = b;
    o->name = hb_name;
    o->device_alloc = hb_dev_alloc;
    o->device_free = hb_dev_free;
    o->memory_info = hb_mem_info;
    o->host_alloc = hb_host_alloc;
    o->host_free = hb_host_free;
    o->h2d = hb_copy;
    o->d2h = hb_copy;
    o->d2d = hb_d2d;
    o->memset_device = hb_memset;
    o->stream_create = hb_stream_create;
    o->stream_destroy = hb_ok;
    o->stream_sync = hb_ok_stream;
    o->stream_wait_event = hb_ok2;
    o->device_sync = hb_device_sync;
    o->event_create = hb_event_create;
    o->event_destroy = hb_event_destroy;
    o->event_record = hb_event_record;
    o->event_wait = hb_ok2;
    o->event_query = hb_event_query;
    o->event_sync = hb_event_sync;
}

static int checks = 0;
static int failures = 0;
#define CK(cond) do { ++checks; if (!(cond)) { ++failures; \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

typedef int (*fn_create_t)(const si_memory_backend_ops_t *, si_memory_instance_t **);
typedef int (*fn_attempt_t)(const si_memory_backend_ops_t *, si_memory_instance_t **,
                            int *, int *, uint32_t *, int *);
typedef int (*fn_get_t)(si_memory_instance_t **);
typedef int (*fn_destroy_t)(si_memory_instance_t *);

int main(int argc, char ** argv) {
    const char * plugin_path = (argc > 1) ? argv[1] : "./libtest_cross_dso_plugin.so";
    HostBackend b;
    memset(&b, 0, sizeof(b));
    fill_ops(&b);

    si_memory_instance_t * before = (si_memory_instance_t *)0x1234;
    CK(si_memory_instance_get(&before) == SI_MEMORY_ERR_NO_INSTANCE);

    void * h = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", plugin_path, dlerror());
        return 1;
    }
    fn_create_t p_create = (fn_create_t)dlsym(h, "crossdso_plugin_create");
    fn_attempt_t p_attempt = (fn_attempt_t)dlsym(h, "crossdso_plugin_attempt");
    fn_get_t p_get = (fn_get_t)dlsym(h, "crossdso_plugin_get");
    fn_destroy_t p_destroy = (fn_destroy_t)dlsym(h, "crossdso_plugin_destroy");
    CK(p_create && p_attempt && p_get && p_destroy);

    /* host creates the one process-wide instance */
    si_memory_instance_desc_t d;
    si_memory_fill_header(&d.header, (uint32_t)sizeof(d));
    d.backend_ops = &b.ops;
    d.hbm_budget_bytes = 1u << 20;
    si_memory_instance_t * host_tok = NULL;
    CK(si_memory_instance_create(&d, &host_tok) == SI_MEMORY_OK);
    CK(host_tok != NULL);

    /* plugin second create => ALREADY_EXISTS; get => same token; live=0 */
    si_memory_instance_t * pget = NULL;
    int crc = 0, grc = 0, lrc = 0;
    uint32_t live = 999;
    CK(p_attempt(&b.ops, &pget, &crc, &grc, &live, &lrc) == 0);
    CK(crc == SI_MEMORY_ERR_ALREADY_EXISTS);
    CK(grc == SI_MEMORY_OK);
    CK(pget == host_tok);
    CK(lrc == SI_MEMORY_OK && live == 0);

    si_memory_instance_t * pget2 = NULL;
    CK(p_get(&pget2) == SI_MEMORY_OK && pget2 == host_tok);

    /* plugin destroys the shared instance -> host view resets */
    CK(p_destroy(host_tok) == SI_MEMORY_OK);
    si_memory_instance_t * gone = NULL;
    CK(si_memory_instance_get(&gone) == SI_MEMORY_ERR_NO_INSTANCE);
    uint32_t lv = 0;
    CK(si_memory_instance_live_handles(host_tok, &lv) == SI_MEMORY_ERR_NO_INSTANCE);

    /* plugin creates fresh -> host sees the same token and can destroy it */
    si_memory_instance_t * ptok = NULL;
    CK(p_create(&b.ops, &ptok) == SI_MEMORY_OK);
    CK(ptok != NULL);
    si_memory_instance_t * hgot = NULL;
    CK(si_memory_instance_get(&hgot) == SI_MEMORY_OK && hgot == ptok);
    CK(si_memory_instance_create(&d, &hgot) == SI_MEMORY_ERR_ALREADY_EXISTS);
    CK(si_memory_instance_destroy(ptok) == SI_MEMORY_OK);
    CK(p_get(&hgot) == SI_MEMORY_ERR_NO_INSTANCE);

    CK(b.alloc_calls >= 2);
    CK(b.live_bytes == 0);
    dlclose(h);
    if (failures == 0) {
        printf("test_cross_dso_host: OK (%d checks)\n", checks);
        return 0;
    }
    printf("test_cross_dso_host: FAILED (%d failures / %d checks)\n", failures, checks);
    return 1;
}
