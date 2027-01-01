// Model tensor scanning helpers split out of engine_runtime.cpp to keep that
// translation unit under the line budget.
#include "runtime/engine_runtime.hpp"

#include "model/gguf.hpp"

#include <algorithm>
#include <string>

namespace si {

namespace {

bool isExpertTensorName(const std::string & name) {
    return name.find("_exps.weight") != std::string::npos ||
           name.find(".experts.") != std::string::npos;
}

bool isMtpTensorName(const std::string & name, const ModelSpec * spec) {
    if (!spec || !spec->mtp.enabled || spec->mtp.n_blocks <= 0) return false;
    for (int b = 0; b < spec->mtp.n_blocks; ++b) {
        const int layer = spec->mtp.first_block + b;
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        if (name.rfind(prefix, 0) == 0) return true;
    }
    return false;
}

bool isUploadedQuantType(GgufType type) {
    return type == GgufType::Q8_0 || type == GgufType::Q4_K ||
           type == GgufType::Q5_K || type == GgufType::Q6_K;
}

}  // namespace

size_t EngineRuntime::scanStaticWeightBytes(const GgufModel & model, const ModelSpec * spec) {
    size_t total = 0;
    for (const Tensor * tp : model.all_tensors()) {
        const Tensor & t = *tp;
        if (isExpertTensorName(t.name)) continue;
        // The MTP draft block's dense tensors are uploaded together with the
        // trunk static weights so the draft never falls back to lazy
        // compatibility-arena uploads at first token.  Its routed expert
        // slices stay excluded above and live in the MTP expert pools.
        if (isMtpTensorName(t.name, spec)) {
            total += static_cast<size_t>(t.nbytes);
            continue;
        }
        if (!isUploadedQuantType(t.type)) continue;
        if (t.nbytes < 64ULL * 1024ULL) continue;
        total += static_cast<size_t>(t.nbytes);
    }
    return total;
}

void EngineRuntime::scanMtpExpertQuantTypes(const GgufModel & model, int mtp_block,
                                            int * gate_type, int * down_type) {
    if (!gate_type || !down_type || mtp_block < 0) return;
    const std::string prefix = "blk." + std::to_string(mtp_block) + ".";
    for (const Tensor * t : model.all_tensors()) {
        if (!t || t->name.rfind(prefix, 0) != 0) continue;
        const int ty = static_cast<int>(t->type);
        if (t->name.find("ffn_gate_exps.weight") != std::string::npos ||
            t->name.find("ffn_up_exps.weight") != std::string::npos)
            *gate_type = std::max(*gate_type, ty);
        if (t->name.find("ffn_down_exps.weight") != std::string::npos)
            *down_type = std::max(*down_type, ty);
    }
}

}  // namespace si
