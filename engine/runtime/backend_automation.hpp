// Shallow Infra — model-agnostic backend automation layer.
//
// The model plugin describes a mounted model as named tensor bindings plus a
// dependency-ordered list of operations (ModelMountPlan::tensors/operations).
// A backend plugin registers operation handlers in a BackendOpRegistry and
// instantiates AutomatedBackendSlotPlugin.  At mount time the automation layer
// resolves every tensor reference against the engine-owned ModelSlotView and
// asks each backend op to prepare a static binding.  At token time runToken()
// walks the pre-built command list and dispatches every op asynchronously on
// the caller-provided stream.  It performs no allocation, no host/device
// synchronization, and no per-layer tensor resolution.
//
// Ownership boundaries:
//   * model plugin: tensor layout + dependency-ordered operations + attrs;
//   * engine: ModelSlotView device pointers / slot generation / lifetime;
//   * backend plugin: op registration, prepare binding, kernel launch code;
//   * this file: generic validation, resolution, rollback, dispatch, stats.
#pragma once

#include "memory/model_slot.hpp"

#include <atomic>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace si {

struct BackendRunRequest {
    // Opaque backend stream (e.g. hipStream_t); backend interprets it.
    void * stream = nullptr;
    uint32_t session_id = 0;
    uint32_t token_id = 0;
    uint32_t position = 0;
    uint32_t flags = 0;
    // When non-zero, runToken rejects scripts generated for another slot
    // generation (ABA protection for long-lived callers).
    uint64_t expected_generation = 0;
};

class IBackendSlotExecutor {
public:
    virtual ~IBackendSlotExecutor() = default;
    virtual bool runToken(void * script, const BackendRunRequest & req,
                          std::string * err) = 0;
};

// Tensor reference resolved by the automation layer during generateScript().
// The pointers and name are valid only for the duration of the prepare
// callback; backend op prepare functions must copy whatever they need.
struct BackendTensorRef {
    const ModelTensorDesc * desc = nullptr;
    const char * name = nullptr;
    void * device_ptr = nullptr;
    uint64_t bytes = 0;
    uint32_t quant = 0;
    uint32_t layer = 0;
};

struct BackendOpPrepareContext {
    const ModelMountPlan * plan = nullptr;
    const ModelSlotView * view = nullptr;
    const ModelOpDesc * op = nullptr;
    const BackendTensorRef * inputs = nullptr;
    size_t input_count = 0;
    const BackendTensorRef * outputs = nullptr;
    size_t output_count = 0;
};

struct BackendOpLaunchContext {
    const ModelOpDesc * op = nullptr;
    const ModelSlotView * view = nullptr;
    const BackendRunRequest * run = nullptr;
};

using BackendOpPrepareFn = bool (*)(void * backend_ctx,
                                    const BackendOpPrepareContext & ctx,
                                    void ** out_binding,
                                    std::string * err);
using BackendOpLaunchFn = bool (*)(void * backend_ctx,
                                   void * binding,
                                   const BackendOpLaunchContext & ctx,
                                   std::string * err);
using BackendOpDestroyFn = void (*)(void * backend_ctx, void * binding);

struct BackendOpEntry {
    std::string op;
    void * ctx = nullptr;
    BackendOpPrepareFn prepare = nullptr;
    BackendOpLaunchFn launch = nullptr;
    BackendOpDestroyFn destroy = nullptr;
};

// The registry is intended to be built once (e.g. a function-local static in the
// backend plugin) and kept alive for the plugin lifetime.  generateScript()
// snapshots the handler entry into each binding, so scripts remain valid even
// if the registry is later cleared/destroyed; callers must still not call
// registerOp()/clear() concurrently with generateScript() on the same registry.
class BackendOpRegistry {
public:
    bool registerOp(const std::string & op, void * ctx,
                    BackendOpPrepareFn prepare, BackendOpLaunchFn launch,
                    BackendOpDestroyFn destroy = nullptr,
                    std::string * err = nullptr) {
        if (op.empty()) {
            if (err) *err = "backend op name is empty";
            return false;
        }
        if (!prepare || !launch) {
            if (err) *err = "backend op '" + op + "' requires prepare and launch";
            return false;
        }
        if (entries_.count(op)) {
            if (err) *err = "backend op already registered: " + op;
            return false;
        }
        BackendOpEntry e;
        e.op = op;
        e.ctx = ctx;
        e.prepare = prepare;
        e.launch = launch;
        e.destroy = destroy;
        entries_[op] = std::move(e);
        if (err) err->clear();
        return true;
    }

    const BackendOpEntry * find(const std::string & op) const {
        auto it = entries_.find(op);
        return it == entries_.end() ? nullptr : &it->second;
    }

    void clear() { entries_.clear(); }
    size_t size() const { return entries_.size(); }

private:
    std::map<std::string, BackendOpEntry> entries_;
};

struct BackendScriptStats {
    uint64_t scripts_generated = 0;
    uint64_t scripts_destroyed = 0;
    uint64_t ops_prepared = 0;
    uint64_t tokens_launched = 0;
    uint64_t op_launches = 0;
    uint64_t prepare_failures = 0;
    uint64_t launch_failures = 0;
};

class AutomatedBackendSlotPlugin : public IBackendSlotPlugin,
                                   public IBackendSlotExecutor {
public:
    explicit AutomatedBackendSlotPlugin(BackendOpRegistry * registry)
        : registry_(registry) {}

    bool generateScript(const ModelSlotView & view, const ModelMountPlan & plan,
                        const uint8_t * options, size_t options_len,
                        void ** out_script, std::string * err) override {
        (void)options;
        (void)options_len;
        if (!out_script) {
            setErr(err, "generateScript: out_script is null");
            return false;
        }
        *out_script = nullptr;
        if (!registry_) {
            setErr(err, "generateScript: backend op registry is null");
            return false;
        }
        if (view.generation == 0 || !view.model_id) {
            setErr(err, "generateScript: slot view requires model_id and generation");
            return false;
        }
        if (plan.model_id != view.model_id) {
            setErr(err, "generateScript: plan model_id does not match slot view");
            return false;
        }
        if (plan.operations.empty()) {
            setErr(err, "generateScript: mount plan has no operations");
            return false;
        }

        std::map<std::string, const ModelTensorDesc *> descs;
        for (const auto & t : plan.tensors) {
            if (!descs.emplace(t.name, &t).second) {
                setErr(err, "generateScript: duplicate tensor name " + t.name);
                return false;
            }
        }

        std::map<std::string, BackendTensorRef> resolved;
        for (const auto & kv : descs) {
            BackendTensorRef ref;
            std::string rerr;
            if (!resolveTensor(view, *kv.second, &ref, &rerr)) {
                setErr(err, "generateScript: tensor '" + kv.first + "': " + rerr);
                return false;
            }
            resolved[kv.first] = ref;
        }

        Script * script = new Script();
        script->view = view;
        script->generation = view.generation;
        script->ops.reserve(plan.operations.size());

        auto rollback = [&]() {
            for (size_t i = script->ops.size(); i > 0; --i) {
                Binding & b = script->ops[i - 1];
                if (b.entry.destroy && b.binding) b.entry.destroy(b.entry.ctx, b.binding);
            }
            delete script;
        };

        for (const auto & op : plan.operations) {
            const BackendOpEntry * entry = registry_->find(op.op);
            if (!entry) {
                stats_.prepare_failures.fetch_add(1, std::memory_order_relaxed);
                rollback();
                setErr(err, "generateScript: unsupported backend op '" + op.op +
                                "' at operation '" + op.name + "'");
                return false;
            }
            std::vector<BackendTensorRef> ins;
            ins.reserve(op.inputs.size());
            bool ok = true;
            for (const auto & name : op.inputs) {
                auto it = resolved.find(name);
                if (it == resolved.end()) {
                    setErr(err, "generateScript: op '" + op.name +
                                    "' references unknown input '" + name + "'");
                    ok = false;
                    break;
                }
                ins.push_back(it->second);
            }
            if (!ok) {
                stats_.prepare_failures.fetch_add(1, std::memory_order_relaxed);
                rollback();
                return false;
            }
            std::vector<BackendTensorRef> outs;
            outs.reserve(op.outputs.size());
            for (const auto & name : op.outputs) {
                auto it = resolved.find(name);
                if (it == resolved.end()) {
                    setErr(err, "generateScript: op '" + op.name +
                                    "' references unknown output '" + name + "'");
                    ok = false;
                    break;
                }
                outs.push_back(it->second);
            }
            if (!ok) {
                stats_.prepare_failures.fetch_add(1, std::memory_order_relaxed);
                rollback();
                return false;
            }

            BackendOpPrepareContext pctx;
            pctx.plan = &plan;
            pctx.view = &view;
            pctx.op = &op;
            pctx.inputs = ins.empty() ? nullptr : ins.data();
            pctx.input_count = ins.size();
            pctx.outputs = outs.empty() ? nullptr : outs.data();
            pctx.output_count = outs.size();

            void * binding = nullptr;
            bool prepared = false;
            try {
                prepared = entry->prepare(entry->ctx, pctx, &binding, err);
            } catch (...) {
                setErr(err, "generateScript: backend op '" + op.op + "' threw during prepare");
                prepared = false;
            }
            if (!prepared) {
                stats_.prepare_failures.fetch_add(1, std::memory_order_relaxed);
                setErr(err, err && !err->empty()
                                ? *err
                                : "generateScript: backend op '" + op.op + "' prepare failed");
                rollback();
                return false;
            }
            Binding b;
            b.op = op;
            b.entry = *entry;
            b.binding = binding;
            script->ops.push_back(std::move(b));
            stats_.ops_prepared.fetch_add(1, std::memory_order_relaxed);
        }

        stats_.scripts_generated.fetch_add(1, std::memory_order_relaxed);
        *out_script = script;
        if (err) err->clear();
        return true;
    }

    void destroyScript(void * script_ptr) override {
        if (!script_ptr) return;
        Script * script = static_cast<Script *>(script_ptr);
        for (size_t i = script->ops.size(); i > 0; --i) {
            Binding & b = script->ops[i - 1];
            if (b.entry.destroy && b.binding) b.entry.destroy(b.entry.ctx, b.binding);
        }
        delete script;
        stats_.scripts_destroyed.fetch_add(1, std::memory_order_relaxed);
    }

    bool runToken(void * script_ptr, const BackendRunRequest & req,
                  std::string * err) override {
        if (!script_ptr) {
            setErr(err, "runToken: script is null");
            return false;
        }
        if (!registry_) {
            setErr(err, "runToken: backend op registry is null");
            return false;
        }
        Script * script = static_cast<Script *>(script_ptr);
        if (req.expected_generation != 0 &&
            req.expected_generation != script->generation) {
            stats_.launch_failures.fetch_add(1, std::memory_order_relaxed);
            setErr(err, "runToken: stale slot generation");
            return false;
        }
        BackendOpLaunchContext lctx;
        lctx.view = &script->view;
        lctx.run = &req;
        for (auto & b : script->ops) {
            lctx.op = &b.op;
            bool launched = false;
            try {
                launched = b.entry.launch(b.entry.ctx, b.binding, lctx, err);
            } catch (...) {
                setErr(err, "runToken: backend op '" + b.op.op + "' threw during launch");
                launched = false;
            }
            stats_.op_launches.fetch_add(1, std::memory_order_relaxed);
            if (!launched) {
                stats_.launch_failures.fetch_add(1, std::memory_order_relaxed);
                setErr(err, err && !err->empty()
                                ? *err
                                : "runToken: backend op '" + b.op.op + "' launch failed");
                return false;
            }
        }
        stats_.tokens_launched.fetch_add(1, std::memory_order_relaxed);
        if (err) err->clear();
        return true;
    }

    BackendScriptStats stats() const {
        BackendScriptStats out;
        out.scripts_generated = stats_.scripts_generated.load(std::memory_order_relaxed);
        out.scripts_destroyed = stats_.scripts_destroyed.load(std::memory_order_relaxed);
        out.ops_prepared = stats_.ops_prepared.load(std::memory_order_relaxed);
        out.tokens_launched = stats_.tokens_launched.load(std::memory_order_relaxed);
        out.op_launches = stats_.op_launches.load(std::memory_order_relaxed);
        out.prepare_failures = stats_.prepare_failures.load(std::memory_order_relaxed);
        out.launch_failures = stats_.launch_failures.load(std::memory_order_relaxed);
        return out;
    }
    size_t opCount(const void * script_ptr) const {
        if (!script_ptr) return 0;
        return static_cast<const Script *>(script_ptr)->ops.size();
    }
    uint64_t generation(const void * script_ptr) const {
        if (!script_ptr) return 0;
        return static_cast<const Script *>(script_ptr)->generation;
    }

private:
    struct Binding {
        ModelOpDesc op;
        BackendOpEntry entry;
        void * binding = nullptr;
    };
    struct Script {
        ModelSlotView view{};
        uint64_t generation = 0;
        std::vector<Binding> ops;
    };

    static void setErr(std::string * err, const std::string & msg) {
        if (err) *err = msg;
    }

    static bool resolveTensor(const ModelSlotView & view,
                              const ModelTensorDesc & desc,
                              BackendTensorRef * out, std::string * err) {
        if (!out) {
            if (err) *err = "null output tensor ref";
            return false;
        }
        *out = BackendTensorRef{};
        out->desc = &desc;
        out->name = desc.name.c_str();
        out->bytes = desc.bytes;
        out->quant = desc.quant;
        out->layer = desc.layer;
        if (desc.bytes == 0) {
            if (err) *err = "tensor has zero bytes";
            return false;
        }
        auto boundsOk = [&](uint64_t total) {
            return desc.offset <= total && desc.bytes <= total - desc.offset;
        };
        if (desc.region == "workspace") {
            if (!view.workspace) {
                if (err) *err = "slot view has no workspace buffer";
                return false;
            }
            if (!boundsOk(view.workspace_bytes)) {
                if (err) *err = "workspace tensor out of bounds";
                return false;
            }
            out->device_ptr = static_cast<uint8_t *>(view.workspace) + desc.offset;
            return true;
        }
        const std::string non_expert_prefix = "non_expert:";
        if (desc.region.rfind(non_expert_prefix, 0) == 0) {
            const std::string name = desc.region.substr(non_expert_prefix.size());
            if (name.empty() || !view.non_expert_regions) {
                if (err) *err = "non-expert region not found";
                return false;
            }
            for (size_t i = 0; i < view.non_expert_count; ++i) {
                const NonExpertParamRegion & r = view.non_expert_regions[i];
                if (r.name != name) continue;
                if (!r.resident || !r.device_ptr) {
                    if (err) *err = "non-expert region is not resident: " + name;
                    return false;
                }
                if (!boundsOk(r.bytes)) {
                    if (err) *err = "non-expert tensor out of bounds: " + name;
                    return false;
                }
                out->device_ptr = static_cast<uint8_t *>(r.device_ptr) + desc.offset;
                return true;
            }
            if (err) *err = "non-expert region not found: " + name;
            return false;
        }
        const std::string expert_prefix = "expert:";
        if (desc.region.rfind(expert_prefix, 0) == 0) {
            const std::string tail = desc.region.substr(expert_prefix.size());
            if (tail.empty()) {
                if (err) *err = "expert region missing layer";
                return false;
            }
            char * end = nullptr;
            const unsigned long layer = std::strtoul(tail.c_str(), &end, 10);
            if (!end || *end != '\0') {
                if (err) *err = "invalid expert layer: " + tail;
                return false;
            }
            if (!view.expert_layers) {
                if (err) *err = "expert layer metadata missing";
                return false;
            }
            for (size_t i = 0; i < view.expert_layer_count; ++i) {
                const ExpertLayerRuntime & e = view.expert_layers[i];
                if (e.layer != layer) continue;
                if (!e.slot_arena) {
                    if (err) *err = "expert layer arena is null";
                    return false;
                }
                uint64_t arena_bytes = 0;
                if (e.reserved_slots != 0 && e.segment_bytes >
                                                    UINT64_MAX / e.reserved_slots) {
                    if (err) *err = "expert arena size overflow";
                    return false;
                }
                arena_bytes = static_cast<uint64_t>(e.reserved_slots) * e.segment_bytes;
                if (!boundsOk(arena_bytes)) {
                    if (err) *err = "expert tensor out of bounds";
                    return false;
                }
                out->device_ptr = static_cast<uint8_t *>(e.slot_arena) + desc.offset;
                return true;
            }
            if (err) *err = "expert layer not found: " + std::to_string(layer);
            return false;
        }
        if (err) *err = "unknown tensor region: " + desc.region;
        return false;
    }

    struct AtomicStats {
        std::atomic<uint64_t> scripts_generated{0};
        std::atomic<uint64_t> scripts_destroyed{0};
        std::atomic<uint64_t> ops_prepared{0};
        std::atomic<uint64_t> tokens_launched{0};
        std::atomic<uint64_t> op_launches{0};
        std::atomic<uint64_t> prepare_failures{0};
        std::atomic<uint64_t> launch_failures{0};
    };

    BackendOpRegistry * registry_ = nullptr;
    AtomicStats stats_;
};

} // namespace si