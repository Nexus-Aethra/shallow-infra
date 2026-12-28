/* P0-1 cross-DSO plugin probe: linked dynamically against the single
 * libshallow_infra_memory.so.0.  Must NOT embed its own MemoryInstance /
 * VramManager / global registry; all calls resolve to the shared library. */
#include "shallow_infra/memory/c_api.h"

int crossdso_plugin_create(const si_memory_backend_ops_t * ops,
                           si_memory_instance_t ** out_tok) {
    si_memory_instance_desc_t d;
    si_memory_fill_header(&d.header, (uint32_t)sizeof(d));
    d.backend_ops = ops;
    d.hbm_budget_bytes = 1u << 20;
    return (int)si_memory_instance_create(&d, out_tok);
}

int crossdso_plugin_attempt(const si_memory_backend_ops_t * ops,
                            si_memory_instance_t ** out_get,
                            int * out_create_rc, int * out_get_rc,
                            uint32_t * out_live, int * out_live_rc) {
    si_memory_instance_desc_t d;
    si_memory_fill_header(&d.header, (uint32_t)sizeof(d));
    d.backend_ops = ops;
    d.hbm_budget_bytes = 1u << 20;
    si_memory_instance_t * tmp = 0;
    const int crc = (int)si_memory_instance_create(&d, &tmp);
    if (out_create_rc) *out_create_rc = crc;
    si_memory_instance_t * got = 0;
    const int grc = (int)si_memory_instance_get(&got);
    if (out_get_rc) *out_get_rc = grc;
    if (out_get) *out_get = got;
    if (grc == 0) {
        uint32_t live = 999;
        const int lrc = (int)si_memory_instance_live_handles(got, &live);
        if (out_live_rc) *out_live_rc = lrc;
        if (out_live) *out_live = live;
    } else {
        if (out_live_rc) *out_live_rc = -1;
        if (out_live) *out_live = 999;
    }
    return 0;
}

int crossdso_plugin_get(si_memory_instance_t ** out_tok) {
    return (int)si_memory_instance_get(out_tok);
}

int crossdso_plugin_destroy(si_memory_instance_t * tok) {
    return (int)si_memory_instance_destroy(tok);
}
