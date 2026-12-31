// Shallow Infra — MI50 per-card backend plugin C ABI.
//
// One plugin instance is bound to one physical MI50/gfx906 card through its
// Clevis config or SI_MI50_CARD_INDEX.  The engine plugin loads/links the card
// backend and calls these raw device/kernel entry points; the backend never
// owns logical pages, a VramManager, or memory policy.
#ifndef SI_MI50_CARD_API_H
#define SI_MI50_CARD_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SI_MI50_CARD_API_VERSION 1u

// Parse "card=<n>", numeric "<n>", or "{\"card\":<n>}", falling back to
// SI_MI50_CARD_INDEX ("<n>" or "card=<n>").
// Selects the HIP device for every subsequent backend call.  0 = ok, <0 = error.
int si_mi50_card_configure(const char * config);
int si_mi50_card_device_index(void);
const char * si_mi50_card_identity_json(void);
uint32_t si_mi50_card_abi_version(void);

// gfx906 helper C ABI implemented in this plugin (compiled in, not a second
// memory owner).  Engine core links the card plugin library and resolves these
// raw device/kernel symbols directly.
int si_hip_gfx906_set_device(int device_index);
int si_hip_gfx906_device_index(void);
// Select the bound card on the calling thread (lazy; returns 0 or HIP error).
int si_hip_gfx906_apply_device(void);
int si_hip_gfx906_info_json(char * out, size_t cap);
int si_hip_gfx906_smoke_json(const char * payload, char * out, size_t cap);
int si_hip_gfx906_microbench_json(const char * payload, char * out, size_t cap);
int si_hip_gfx906_executor_selftest_json(const char * payload, char * out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif  // SI_MI50_CARD_API_H
