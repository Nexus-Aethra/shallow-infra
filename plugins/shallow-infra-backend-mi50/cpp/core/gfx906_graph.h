// Internal capture hooks shared by the gfx906 trace wrapper and graph helper.
// Not part of the public C ABI consumed by the engine.
#ifndef SI_HIP_GFX906_GRAPH_H
#define SI_HIP_GFX906_GRAPH_H

#ifdef __cplusplus
extern "C" {
#endif

// kind: 0 = kernel launch, 1 = async memcpy, 2 = async memset.
void si_hip_gfx906_graph_hook_op(int kind, const void * func, void * stream);
// Drop un-consumed annotations after a failed launch during capture.
void si_hip_gfx906_graph_drop_pending(void);

#ifdef __cplusplus
}
#endif

#endif  // SI_HIP_GFX906_GRAPH_H
