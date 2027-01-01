// Shallow Infra gfx906 HIP — graph capture / replay C ABI.
//
// This is a backend-agnostic graph surface at the engine boundary: the engine
// never includes HIP headers and only sees opaque handles.  A future GPU
// backend can implement the same calls with its own graph engine.
//
// Capture records the compute-stream op sequence (kernel/memcpy/memset) plus
// optional annotated kernel arguments.  Annotated integer arguments can be
// patched on the instantiated graph before replay, which lets graph bodies
// stay static while positions/token phases advance every step.
#ifndef SI_HIP_GFX906_GRAPH_ABI_H
#define SI_HIP_GFX906_GRAPH_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 0 = success, negative = error (HIP error code negated or -1 generic).
// Capture is single-stream (the compute stream) and single-owner; nested or
// concurrent captures fail closed so the caller can fall back to eager mode.
int si_hip_gfx906_graph_capture_begin(void * stream);
int si_hip_gfx906_graph_capture_end(void * stream, void ** out_graph);
// Abort an in-progress capture without producing a graph (used when the
// captured body throws); returns to eager state on the stream.
int si_hip_gfx906_graph_capture_abort(void * stream);
int si_hip_gfx906_graph_instantiate(void * graph, void ** out_exec);
int si_hip_gfx906_graph_launch(void * exec, void * stream);
int si_hip_gfx906_graph_exec_destroy(void * exec);
int si_hip_gfx906_graph_destroy(void * graph);

// Annotate the next kernel launch during capture.  `name` identifies a
// logical dynamic parameter (e.g. "pos0", "qsa_pool_b_first"); `arg_count` is
// the total number of kernel parameters and `arg_index` is the zero-based
// index of the annotated int32 parameter.  Outside capture this is a no-op.
int si_hip_gfx906_graph_annotate_next_arg(int arg_count, int arg_index,
                                          const char * name);

// Patch every node argument annotated with `name` to `value`.
// Returns the number of patched nodes (>=0), or negative on error.
int si_hip_gfx906_graph_patch_i32(void * exec, const char * name, int32_t value);

// Introspection for diagnostics/tests.
int si_hip_gfx906_graph_node_count(void * exec);
int si_hip_gfx906_graph_patch_count(void * exec, const char * name);

#ifdef __cplusplus
}
#endif

#endif  // SI_HIP_GFX906_GRAPH_ABI_H
