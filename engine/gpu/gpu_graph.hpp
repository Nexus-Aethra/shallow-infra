// Shallow Infra engine — portable device-graph layer.
//
// The engine never sees HIP headers.  This module owns a small, backend-neutral
// graph-execution surface (capture -> instantiate -> replay) on top of the
// per-card backend graph C ABI.  Future GPU backends implement the same C ABI
// or swap the thin adapter in gpu_graph.cpp; model code only depends on this
// interface and a generic graph cache keyed by a plan signature.
#pragma once

#include "gpu/gpu.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace si {

struct GpuGraphExec;

// True unless SI_HIP_GRAPH explicitly disables the graph layer.
bool gpu_graph_enabled();

// Capture starts/ends on the handle's compute stream.  On any error the
// backend returns to eager state and the caller should run the normal path;
// no partial graph handle is leaked.
bool gpu_graph_capture_begin(GpuHandle * h, std::string * err = nullptr);
bool gpu_graph_capture_end(GpuHandle * h, GpuGraphExec ** out,
                          std::string * err = nullptr);
// End an in-progress capture after a body failure and return to eager state.
void gpu_graph_capture_abort(GpuHandle * h);

bool gpu_graph_launch(GpuHandle * h, GpuGraphExec * exec,
                      std::string * err = nullptr);

// Patch every backend kernel argument annotated with `name` to `value`.
// Returns the number of patched nodes, or negative on failure.
int gpu_graph_patch_i32(GpuGraphExec * exec, const char * name, int32_t value);

void gpu_graph_destroy(GpuGraphExec * exec);

// Generic per-runtime cache of captured graph plans.  Keys are chosen by the
// caller (shape/mode/regime signature); clear() invalidates every graph, e.g.
// on reset/session rebind or any scratch reallocation.
class GpuGraphCache {
public:
    GpuGraphCache() = default;
    ~GpuGraphCache();
    GpuGraphCache(const GpuGraphCache &) = delete;
    GpuGraphCache & operator=(const GpuGraphCache &) = delete;

    GpuGraphExec * find(uint64_t key) const;
    GpuGraphExec * take(uint64_t key);
    void put(uint64_t key, GpuGraphExec * exec);
    void clear();
    size_t size() const { return graphs_.size(); }

private:
    std::unordered_map<uint64_t, GpuGraphExec *> graphs_;
};

}  // namespace si
