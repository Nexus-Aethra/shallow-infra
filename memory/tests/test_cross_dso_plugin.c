/* P0-1 cross-DSO plugin probe.  Architecture (2026-12-28):
 *   - The host/engine process owns the ONLY memory service instance.
 *   - Model/backend/operator plugins are executors: they NEVER embed a memory
 *     library, NEVER instantiate MemoryInstance/VramManager and never call
 *     si_memory_instance_create/destroy.  They only consume the engine-injected
 *     handle or resolve the shared-library C ABI (si_memory_instance_get /
 *     si_*_* operations) against the one process-wide shared object.
 * This probe deliberately imports only consumer APIs (get + live_handles);
 * nm gate asserts it has no create/destroy imports and no local singleton. */
#include "shallow_infra/memory/c_api.h"

int crossdso_plugin_get(si_memory_instance_t ** out_tok) {
    return (int)si_memory_instance_get(out_tok);
}

int crossdso_plugin_use(si_memory_instance_t * tok, uint32_t * out_live,
                        int * out_live_rc) {
    if (!tok) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    uint32_t live = 999;
    const int rc = (int)si_memory_instance_live_handles(tok, &live);
    if (out_live_rc) *out_live_rc = rc;
    if (out_live) *out_live = live;
    return 0;
}
