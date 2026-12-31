// W4 ExpertCache module: token assignment buffers and GpuMoeGroupedArgs construction
// Split from expert_slot_pool.cpp (C2 pure file split; no behavior change).
#include "expert/expert_cache.hpp"

#include "model/quant.hpp"
#include "session/vram_pool_names.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace si {

// ---------------------------------------------------------------------------
// Assignments
// ---------------------------------------------------------------------------
void ExpertCache::ensureAssignmentCapacity(LayerPool & p, int n_tokens) {
    if (n_tokens <= p.assign_cap_tokens) return;
    // Growth is amortized (doubling) and only happens when a larger prefill
    // batch arrives; the steady decode/token loop never allocates.  The old
    // buffers are retired after the last upload event instead of being freed
    // immediately, so an in-flight H2D/D2D cannot be reaped early.
    const int new_cap = std::max(n_tokens, p.assign_cap_tokens * 2);
    const size_t elems = static_cast<size_t>(new_cap) * cfg_.top_k;
    const size_t bytes = elems * sizeof(int32_t);
    const size_t old_bytes =
        static_cast<size_t>(p.assign_cap_tokens) * cfg_.top_k * sizeof(int32_t);
    // Drain and release the previous assignment fence before retiring the
    // old buffers: a lease whose fence event has been released can never be
    // reported ready by poll_reap().  Capacity growth only happens on larger
    // prefill batches, so this one boundary wait is not on the decode path.
    if (p.assign_event) {
        // W9-03: a failed drain must not be ignored — retiring/reusing the
        // assignment buffers while an upload may still be in flight would be a
        // use-after-free race.  Fail closed (same contract as W7-08).
        if (!be_->eventSync(p.assign_event))
            throw std::runtime_error(
                "ExpertCache: assignment capacity drain eventSync failed");
        be_->eventRelease(p.assign_event);
        p.assign_event = 0;
    }
    broker_.freeArena(p.tok_exp_dev, old_bytes, p.tok_exp_lease, 0);
    broker_.freeArena(p.tok_w_dev, old_bytes, p.tok_w_lease, 0);
    p.tok_exp_lease = p.tok_w_lease = 0;
    broker_.poll(); // reap if the fence is already complete (CPU/fake events)
    p.tok_exp_dev = static_cast<int32_t *>(
        broker_.allocArena(vram_pool::kControl(), mem::Owner::ExpertCache, 0,
                           bytes, &p.tok_exp_lease));
    p.tok_w_dev = static_cast<float *>(
        broker_.allocArena(vram_pool::kControl(), mem::Owner::ExpertCache, 0,
                           bytes, &p.tok_w_lease));
    p.assign_cap_tokens = new_cap;
}

bool ExpertCache::setAssignmentsHost(int layer, int n_tokens, const int32_t * experts,
                                     const float * weights) {
    LayerPool * p = pool(layer);
    if (!p || n_tokens <= 0 || !experts || !weights) return false;
    ensureAssignmentCapacity(*p, n_tokens);
    // Release the previous token's assignment fence before overwriting it.
    // The consumer already synced that event before the MoE kernel launch, and
    // the copy stream is FIFO, so this cannot race with an in-flight H2D.
    if (p->assign_event) {
        be_->eventRelease(p->assign_event);
        p->assign_event = 0;
    }
    const size_t elems = static_cast<size_t>(n_tokens) * cfg_.top_k;
    const size_t bytes = elems * sizeof(int32_t);
    const uint64_t e1 = be_->h2dAsync(p->tok_exp_dev, experts, bytes);
    const uint64_t e2 = be_->h2dAsync(p->tok_w_dev, weights, bytes);
    if (!e1 || !e2) {
        if (e1) be_->eventRelease(e1);
        if (e2) be_->eventRelease(e2);
        return false;
    }
    // e1 is enqueued before e2 on the same stream; e2 fences both copies, so
    // the e1 marker is released immediately instead of leaking per call.
    be_->eventRelease(e1);
    p->assign_event = e2;
    ++p->stats.assignment_uploads;
    return true;
}

bool ExpertCache::setAssignmentsDevice(int layer, int n_tokens,
                                       const int32_t * experts_dev,
                                       const float * weights_dev) {
    LayerPool * p = pool(layer);
    if (!p || n_tokens <= 0 || !experts_dev || !weights_dev) return false;
    ensureAssignmentCapacity(*p, n_tokens);
    if (p->assign_event) {
        be_->eventRelease(p->assign_event);
        p->assign_event = 0;
    }
    const size_t elems = static_cast<size_t>(n_tokens) * cfg_.top_k;
    const size_t bytes = elems * sizeof(int32_t);
    const uint64_t e1 = be_->d2dAsync(p->tok_exp_dev, experts_dev, bytes);
    const uint64_t e2 = be_->d2dAsync(p->tok_w_dev, weights_dev, bytes);
    if (!e1 || !e2) {
        if (e1) be_->eventRelease(e1);
        if (e2) be_->eventRelease(e2);
        return false;
    }
    be_->eventRelease(e1);
    p->assign_event = e2;
    ++p->stats.assignment_uploads;
    return true;
}

void ExpertCache::buildMoeArgs(int layer, int n_tokens, const float * x_dev,
                               float * out_dev, GpuMoeGroupedArgs & out) const {
    const LayerPool * p = pool(layer);
    if (!p) throw std::invalid_argument("ExpertCache: unknown layer " + std::to_string(layer));
    out = GpuMoeGroupedArgs{};
    out.layer = layer;
    out.gate_slots = p->gate_dev;
    out.up_slots = p->up_dev;
    out.down_slots = p->down_dev;
    out.slot_map = slotMapDevice(layer);
    out.token_experts = p->tok_exp_dev;
    out.token_weights = p->tok_w_dev;
    out.w_type = p->host.valid() ? p->host.gate_type : cfg_.w_type;
    out.down_w_type = p->host.valid()
                          ? p->host.down_type
                          : (cfg_.down_w_type > 0 ? cfg_.down_w_type : cfg_.w_type);
    out.n_tokens = n_tokens;
    out.top_k = cfg_.top_k;
    out.n_slots = cfg_.slots_per_layer;
    out.n_experts = cfg_.num_experts;
    out.hidden = cfg_.hidden;
    out.ff = cfg_.expert_ff;
    out.slot_stride_gate_up = p->host.valid() ? p->host.gate_stride : gate_up_stride_;
    out.slot_stride_down = p->host.valid() ? p->host.down_stride : down_stride_;
    out.x = x_dev;
    out.out = out_dev;
}

const int32_t * ExpertCache::tokenExpertsDevice(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->tok_exp_dev : nullptr;
}
const float * ExpertCache::tokenWeightsDevice(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->tok_w_dev : nullptr;
}
uint64_t ExpertCache::assignmentEvent(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->assign_event : 0;
}

} // namespace si
