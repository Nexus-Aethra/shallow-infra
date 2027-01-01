// Shallow Infra engine — portable device-graph layer implementation.
#include "gpu/gpu_graph.hpp"

#include "core/gfx906_graph_abi.h"

#include <cstdio>
#include <cstdlib>

namespace si {

struct GpuGraphExec {
    void * backend = nullptr;
    uint64_t key = 0;
};

namespace {

bool graph_log_on() {
    static const bool on = [] {
        const char * e = std::getenv("SI_HIP_GRAPH_LOG");
        return e && e[0] == '1';
    }();
    return on;
}

void set_err(std::string * err, const char * what, int code) {
    if (!err) return;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s failed (code=%d)", what, code);
    *err = buf;
}

}  // namespace

bool gpu_graph_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("SI_HIP_GRAPH");
        if (!e || !*e) return true;
        return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' ||
                 e[0] == 'n' || e[0] == 'N');
    }();
    return on;
}

bool gpu_graph_capture_begin(GpuHandle * h, std::string * err) {
    if (!h) {
        set_err(err, "capture_begin (null handle)", -1);
        return false;
    }
    if (!gpu_graph_enabled()) return false;
    void * stream = gpu_compute_stream(h);
    if (!stream) {
        set_err(err, "capture_begin (no compute stream)", -1);
        return false;
    }
    const int rc = si_hip_gfx906_graph_capture_begin(stream);
    if (rc != 0) {
        set_err(err, "capture_begin", rc);
        if (graph_log_on())
            std::fprintf(stderr, "[hip-graph] capture_begin failed rc=%d\n", rc);
        return false;
    }
    return true;
}

bool gpu_graph_capture_end(GpuHandle * h, GpuGraphExec ** out,
                          std::string * err) {
    if (!h || !out) {
        set_err(err, "capture_end (null arg)", -1);
        return false;
    }
    *out = nullptr;
    void * stream = gpu_compute_stream(h);
    void * graph = nullptr;
    int rc = si_hip_gfx906_graph_capture_end(stream, &graph);
    if (rc != 0 || !graph) {
        set_err(err, "capture_end", rc);
        if (graph_log_on())
            std::fprintf(stderr, "[hip-graph] capture_end failed rc=%d\n", rc);
        return false;
    }
    void * exec = nullptr;
    rc = si_hip_gfx906_graph_instantiate(graph, &exec);
    if (rc != 0 || !exec) {
        (void)si_hip_gfx906_graph_destroy(graph);
        set_err(err, "instantiate", rc);
        if (graph_log_on())
            std::fprintf(stderr, "[hip-graph] instantiate failed rc=%d\n", rc);
        return false;
    }
    auto * g = new GpuGraphExec();
    g->backend = exec;
    *out = g;
    if (graph_log_on()) {
        std::fprintf(stderr, "[hip-graph] captured nodes=%d patches(pos0=%d,b_first=%d)\n",
                     si_hip_gfx906_graph_node_count(exec),
                     si_hip_gfx906_graph_patch_count(exec, "pos0"),
                     si_hip_gfx906_graph_patch_count(exec, "qsa_pool_b_first"));
    }
    return true;
}

void gpu_graph_capture_abort(GpuHandle * h) {
    if (!h) return;
    void * stream = gpu_compute_stream(h);
    if (stream) (void)si_hip_gfx906_graph_capture_abort(stream);
}

bool gpu_graph_launch(GpuHandle * h, GpuGraphExec * exec, std::string * err) {
    if (!h || !exec || !exec->backend) {
        set_err(err, "launch (null graph)", -1);
        return false;
    }
    const int rc = si_hip_gfx906_graph_launch(exec->backend, gpu_compute_stream(h));
    if (rc != 0) {
        set_err(err, "launch", rc);
        if (graph_log_on())
            std::fprintf(stderr, "[hip-graph] launch failed rc=%d\n", rc);
        return false;
    }
    return true;
}

int gpu_graph_patch_i32(GpuGraphExec * exec, const char * name, int32_t value) {
    if (!exec || !exec->backend || !name) return -1;
    return si_hip_gfx906_graph_patch_i32(exec->backend, name, value);
}

void gpu_graph_destroy(GpuGraphExec * exec) {
    if (!exec) return;
    if (exec->backend) (void)si_hip_gfx906_graph_exec_destroy(exec->backend);
    delete exec;
}

GpuGraphCache::~GpuGraphCache() { clear(); }

GpuGraphExec * GpuGraphCache::find(uint64_t key) const {
    auto it = graphs_.find(key);
    return it == graphs_.end() ? nullptr : it->second;
}

GpuGraphExec * GpuGraphCache::take(uint64_t key) {
    auto it = graphs_.find(key);
    if (it == graphs_.end()) return nullptr;
    GpuGraphExec * g = it->second;
    graphs_.erase(it);
    return g;
}

void GpuGraphCache::put(uint64_t key, GpuGraphExec * exec) {
    auto it = graphs_.find(key);
    if (it != graphs_.end()) {
        if (it->second != exec) gpu_graph_destroy(it->second);
        it->second = exec;
    } else {
        graphs_.emplace(key, exec);
    }
    if (exec) exec->key = key;
}

void GpuGraphCache::clear() {
    for (auto & kv : graphs_) gpu_graph_destroy(kv.second);
    graphs_.clear();
}

}  // namespace si
