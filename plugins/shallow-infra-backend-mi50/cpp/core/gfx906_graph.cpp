// Shallow Infra gfx906 HIP — graph capture / replay implementation.
//
// Uses HIP stream capture on the caller's compute stream.  During capture the
// trace wrapper records every kernel/memcpy/memset enqueue in order; after
// capture we match the recorded sequence against hipGraphGetNodes() and keep
// per-node metadata for annotated integer arguments so they can be patched
// with hipGraphExecKernelNodeSetParams before each replay.
#include "core/gfx906_graph_abi.h"
#include "core/gfx906_graph.h"
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct PendingArg {
    int arg_count = 0;
    int arg_index = 0;
    std::string name;
};

struct OpRecord {
    int kind = 0;  // 0 kernel, 1 memcpy, 2 memset
    const void * func = nullptr;
    std::vector<PendingArg> args;
};

struct CaptureState {
    bool active = false;
    void * stream = nullptr;
    std::vector<OpRecord> ops;
};

struct ArgPatch {
    int arg_index = 0;
    std::string name;
    int32_t value = 0;
};

struct PatchNode {
    hipGraphNode_t node = nullptr;
    hipKernelNodeParams base{};
    int arg_count = 0;
    std::vector<void *> base_ptrs;
    std::vector<ArgPatch> args;
};

struct GraphObj {
    hipGraph_t graph = nullptr;
    size_t node_count = 0;
    std::vector<PatchNode> patches;
};

struct GraphExecObj {
    hipGraphExec_t exec = nullptr;
    GraphObj * graph_obj = nullptr;
    size_t node_count = 0;
    std::vector<PatchNode> patches;
};

std::mutex g_mu;
CaptureState g_cap;
std::atomic<bool> g_cap_active{false};
thread_local std::vector<PendingArg> tl_pending;

inline int hip_rc(hipError_t e) {
    return e == hipSuccess ? 0 : -static_cast<int>(e);
}

void clear_pending() { tl_pending.clear(); }

bool node_kind_matches(int kind, hipGraphNodeType t) {
    if (kind == 0) return t == hipGraphNodeTypeKernel;
    if (kind == 1) return t == hipGraphNodeTypeMemcpy;
    if (kind == 2) return t == hipGraphNodeTypeMemset;
    return false;
}

int fail_capture_locked(hipError_t err) {
    g_cap.active = false;
    g_cap_active.store(false, std::memory_order_release);
    g_cap.stream = nullptr;
    g_cap.ops.clear();
    clear_pending();
    (void)hipGetLastError();
    return err == hipSuccess ? -1 : hip_rc(err);
}

}  // namespace

extern "C" {

void si_hip_gfx906_graph_hook_op(int kind, const void * func, void * stream) {
    if (!g_cap_active.load(std::memory_order_relaxed)) {
        clear_pending();
        return;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_cap.active || g_cap.stream != stream) {
        clear_pending();
        return;
    }
    OpRecord rec;
    rec.kind = kind;
    rec.func = func;
    if (kind == 0) {
        rec.args.swap(tl_pending);
    } else {
        clear_pending();
    }
    g_cap.ops.push_back(std::move(rec));
}

int si_hip_gfx906_graph_annotate_next_arg(int arg_count, int arg_index,
                                          const char * name) {
    if (!g_cap_active.load(std::memory_order_relaxed)) return 0;
    if (!name || !*name || arg_count <= 0 || arg_index < 0 ||
        arg_index >= arg_count)
        return -1;
    PendingArg a;
    a.arg_count = arg_count;
    a.arg_index = arg_index;
    a.name = name;
    tl_pending.push_back(std::move(a));
    return 0;
}

void si_hip_gfx906_graph_drop_pending(void) { clear_pending(); }

int si_hip_gfx906_graph_capture_begin(void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream) return -1;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_cap.active) return -1;
    g_cap.ops.clear();
    g_cap.stream = stream;
    clear_pending();
    hipError_t err = hipStreamBeginCapture(reinterpret_cast<hipStream_t>(stream),
                                           hipStreamCaptureModeThreadLocal);
    if (err != hipSuccess) {
        g_cap.stream = nullptr;
        (void)hipGetLastError();
        return hip_rc(err);
    }
    g_cap.active = true;
    g_cap_active.store(true, std::memory_order_release);
    return 0;
}

int si_hip_gfx906_graph_capture_end(void * stream, void ** out_graph) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!out_graph) return -1;
    *out_graph = nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_cap.active || g_cap.stream != stream) return -1;
    hipGraph_t graph = nullptr;
    hipError_t err = hipStreamEndCapture(reinterpret_cast<hipStream_t>(stream),
                                         &graph);
    if (err != hipSuccess || !graph)
        return fail_capture_locked(err != hipSuccess ? err : hipErrorUnknown);

    size_t n_nodes = 0;
    err = hipGraphGetNodes(graph, nullptr, &n_nodes);
    if (err != hipSuccess) {
        if (graph) (void)hipGraphDestroy(graph);
        return fail_capture_locked(err);
    }
    if (n_nodes != g_cap.ops.size()) {
        if (graph) (void)hipGraphDestroy(graph);
        return fail_capture_locked(hipErrorInvalidValue);
    }
    std::vector<hipGraphNode_t> nodes(n_nodes);
    if (n_nodes > 0) {
        err = hipGraphGetNodes(graph, nodes.data(), &n_nodes);
        if (err != hipSuccess) {
            if (graph) (void)hipGraphDestroy(graph);
            return fail_capture_locked(err);
        }
    }
    auto * go = new GraphObj();
    go->graph = graph;
    go->node_count = n_nodes;
    bool ok = true;
    for (size_t i = 0; i < n_nodes && ok; ++i) {
        hipGraphNodeType t{};
        if (hipGraphNodeGetType(nodes[i], &t) != hipSuccess ||
            !node_kind_matches(g_cap.ops[i].kind, t)) {
            ok = false;
            break;
        }
        if (g_cap.ops[i].kind != 0) continue;
        hipKernelNodeParams p{};
        if (hipGraphKernelNodeGetParams(nodes[i], &p) != hipSuccess ||
            p.func != g_cap.ops[i].func) {
            ok = false;
            break;
        }
        if (g_cap.ops[i].args.empty()) continue;
        if (!p.kernelParams) {
            ok = false;
            break;
        }
        PatchNode pn;
        pn.node = nodes[i];
        pn.base = p;
        pn.arg_count = g_cap.ops[i].args[0].arg_count;
        if (pn.arg_count <= 0) {
            ok = false;
            break;
        }
        pn.base_ptrs.resize(static_cast<size_t>(pn.arg_count), nullptr);
        for (int j = 0; j < pn.arg_count; ++j)
            pn.base_ptrs[static_cast<size_t>(j)] = p.kernelParams[j];
        for (const PendingArg & a : g_cap.ops[i].args) {
            if (a.arg_count != pn.arg_count || a.arg_index < 0 ||
                a.arg_index >= pn.arg_count || !pn.base_ptrs[static_cast<size_t>(a.arg_index)]) {
                ok = false;
                break;
            }
            ArgPatch ap;
            ap.arg_index = a.arg_index;
            ap.name = a.name;
            std::memcpy(&ap.value, pn.base_ptrs[static_cast<size_t>(a.arg_index)],
                        sizeof(int32_t));
            pn.args.push_back(std::move(ap));
        }
        if (!ok) break;
        go->patches.push_back(std::move(pn));
    }
    if (!ok) {
        (void)hipGraphDestroy(graph);
        delete go;
        return fail_capture_locked(hipErrorInvalidValue);
    }
    g_cap.active = false;
    g_cap_active.store(false, std::memory_order_release);
    g_cap.stream = nullptr;
    g_cap.ops.clear();
    clear_pending();
    *out_graph = static_cast<void *>(go);
    return 0;
}

int si_hip_gfx906_graph_capture_abort(void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_cap.active || g_cap.stream != stream) {
        clear_pending();
        return 0;
    }
    hipGraph_t graph = nullptr;
    hipError_t err = hipStreamEndCapture(reinterpret_cast<hipStream_t>(stream),
                                         &graph);
    if (graph) (void)hipGraphDestroy(graph);
    g_cap.active = false;
    g_cap_active.store(false, std::memory_order_release);
    g_cap.stream = nullptr;
    g_cap.ops.clear();
    clear_pending();
    (void)hipGetLastError();
    return err == hipSuccess ? 0 : hip_rc(err);
}

int si_hip_gfx906_graph_instantiate(void * graph, void ** out_exec) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!graph || !out_exec) return -1;
    *out_exec = nullptr;
    auto * go = static_cast<GraphObj *>(graph);
    hipGraphExec_t exec = nullptr;
    hipError_t err = hipGraphInstantiate(&exec, go->graph, nullptr, nullptr, 0);
    if (err != hipSuccess || !exec) {
        (void)hipGetLastError();
        return err == hipSuccess ? -1 : hip_rc(err);
    }
    auto * eo = new GraphExecObj();
    eo->exec = exec;
    eo->graph_obj = go;
    eo->node_count = go->node_count;
    eo->patches = go->patches;
    *out_exec = static_cast<void *>(eo);
    return 0;
}

int si_hip_gfx906_graph_launch(void * exec, void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!exec || !stream) return -1;
    auto * eo = static_cast<GraphExecObj *>(exec);
    hipError_t err = hipGraphLaunch(eo->exec, reinterpret_cast<hipStream_t>(stream));
    (void)hipGetLastError();
    return hip_rc(err);
}

int si_hip_gfx906_graph_patch_i32(void * exec, const char * name, int32_t value) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!exec || !name || !*name) return -1;
    auto * eo = static_cast<GraphExecObj *>(exec);
    int patched = 0;
    for (PatchNode & pn : eo->patches) {
        bool touched = false;
        for (ArgPatch & a : pn.args) {
            if (a.name != name) continue;
            a.value = value;
            ++patched;
            touched = true;
        }
        if (!touched) continue;
        std::vector<void *> args = pn.base_ptrs;
        for (const ArgPatch & a : pn.args) {
            if (a.arg_index < 0 || a.arg_index >= pn.arg_count ||
                a.arg_index >= static_cast<int>(args.size()))
                return -1;
            args[static_cast<size_t>(a.arg_index)] =
                const_cast<int32_t *>(&a.value);
        }
        hipKernelNodeParams np = pn.base;
        np.kernelParams = args.data();
        hipError_t err = hipGraphExecKernelNodeSetParams(eo->exec, pn.node, &np);
        if (err != hipSuccess) {
            (void)hipGetLastError();
            return hip_rc(err);
        }
    }
    return patched;
}

int si_hip_gfx906_graph_node_count(void * exec) {
    if (!exec) return -1;
    return static_cast<int>(static_cast<GraphExecObj *>(exec)->node_count);
}

int si_hip_gfx906_graph_patch_count(void * exec, const char * name) {
    if (!exec) return -1;
    auto * eo = static_cast<GraphExecObj *>(exec);
    int count = 0;
    for (const PatchNode & pn : eo->patches) {
        for (const ArgPatch & a : pn.args)
            if (!name || a.name == name) ++count;
    }
    return count;
}

int si_hip_gfx906_graph_exec_destroy(void * exec) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!exec) return 0;
    auto * eo = static_cast<GraphExecObj *>(exec);
    hipError_t err = hipSuccess;
    if (eo->exec) err = hipGraphExecDestroy(eo->exec);
    if (eo->graph_obj) {
        if (eo->graph_obj->graph)
            (void)hipGraphDestroy(eo->graph_obj->graph);
        delete eo->graph_obj;
    }
    delete eo;
    (void)hipGetLastError();
    return hip_rc(err);
}

int si_hip_gfx906_graph_destroy(void * graph) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!graph) return 0;
    auto * go = static_cast<GraphObj *>(graph);
    hipError_t err = go->graph ? hipGraphDestroy(go->graph) : hipSuccess;
    delete go;
    (void)hipGetLastError();
    return hip_rc(err);
}

}  // extern "C"
