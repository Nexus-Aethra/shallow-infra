// W4 ExpertCache device-pool setup, async expert uploads, double-buffered
// slot_map / assignment buffers and GpuMoeGroupedArgs construction.
// The admission state machine lives in expert_cache.cpp.
#include "expert_cache.hpp"

#include "quant.hpp"
#include "vram_pool_names.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace si {

const char * expertSlotStateStr(ExpertSlotState s) {
    switch (s) {
        case ExpertSlotState::Free: return "free";
        case ExpertSlotState::Loading: return "loading";
        case ExpertSlotState::Ready: return "ready";
        case ExpertSlotState::InUse: return "in_use";
    }
    return "unknown";
}

ExpertCache::ExpertCache(ExpertCacheConfig cfg, GpuHandle * gpu, mem::VramManager * vram)
    : cfg_(std::move(cfg)),
      be_(make_default_copy_backend(gpu)),
      broker_(vram, be_.get()) {
    if (cfg_.layer_ids.empty())
        throw std::invalid_argument("ExpertCache: layer_ids empty");
    if (cfg_.num_experts <= 0 || cfg_.top_k <= 0 || cfg_.hidden <= 0 ||
        cfg_.expert_ff <= 0 || cfg_.slots_per_layer <= 0)
        throw std::invalid_argument("ExpertCache: invalid geometry");
    for (int l : cfg_.layer_ids)
        if (l < 0) throw std::invalid_argument("ExpertCache: negative layer id");

    const int down_type = cfg_.down_w_type > 0 ? cfg_.down_w_type : cfg_.w_type;
    try {
        gate_up_stride_ = type_row_bytes(static_cast<GgufType>(cfg_.w_type), cfg_.hidden) *
                          static_cast<size_t>(cfg_.expert_ff);
        down_stride_ = type_row_bytes(static_cast<GgufType>(down_type), cfg_.expert_ff) *
                       static_cast<size_t>(cfg_.hidden);
    } catch (const std::exception & e) {
        throw std::invalid_argument(std::string("ExpertCache: bad quant geometry: ") + e.what());
    }

    for (int layer : cfg_.layer_ids) {
        auto p = std::make_unique<LayerPool>();
        p->layer = layer;
        initPool(*p);
        pools_[layer] = std::move(p);
    }
    first_layer_id_ = *std::min_element(cfg_.layer_ids.begin(), cfg_.layer_ids.end());
    applyEnvPolicy();
    prefill_mode_ = cfg_.prefill_steps > 0;
}

ExpertCache::ExpertCache(ExpertCacheConfig cfg, std::shared_ptr<ICopyBackend> backend,
                        mem::VramManager * vram)
    : cfg_(std::move(cfg)),
      be_(std::move(backend)),
      broker_(vram, be_.get()) {
    if (!be_) throw std::invalid_argument("ExpertCache: null backend");
    if (cfg_.layer_ids.empty() || cfg_.num_experts <= 0 || cfg_.top_k <= 0 ||
        cfg_.hidden <= 0 || cfg_.expert_ff <= 0 || cfg_.slots_per_layer <= 0)
        throw std::invalid_argument("ExpertCache: invalid geometry");
    const int down_type = cfg_.down_w_type > 0 ? cfg_.down_w_type : cfg_.w_type;
    try {
        gate_up_stride_ = type_row_bytes(static_cast<GgufType>(cfg_.w_type), cfg_.hidden) *
                          static_cast<size_t>(cfg_.expert_ff);
        down_stride_ = type_row_bytes(static_cast<GgufType>(down_type), cfg_.expert_ff) *
                       static_cast<size_t>(cfg_.hidden);
    } catch (const std::exception & e) {
        throw std::invalid_argument(std::string("ExpertCache: bad quant geometry: ") + e.what());
    }
    for (int layer : cfg_.layer_ids) {
        auto p = std::make_unique<LayerPool>();
        p->layer = layer;
        initPool(*p);
        pools_[layer] = std::move(p);
    }
    first_layer_id_ = *std::min_element(cfg_.layer_ids.begin(), cfg_.layer_ids.end());
    applyEnvPolicy();
    prefill_mode_ = cfg_.prefill_steps > 0;
}

// W9-09/W9-02 ops knobs.  Env only overrides explicit config when present;
// unknown values are ignored so a typo never changes admission behavior.
void ExpertCache::applyEnvPolicy() {
    auto envInt = [](const char * name, int & dst) {
        const char * s = std::getenv(name);
        if (s && *s) dst = std::atoi(s);
    };
    envInt("SI_W5_EXPERT_PREFILL_STEPS", cfg_.prefill_steps);
    envInt("SI_W5_EXPERT_PREFILL_MAX", cfg_.prefill_max_prefetch_per_plan);
    envInt("SI_W5_EXPERT_DECODE_MAX", cfg_.decode_max_prefetch_per_plan);
    envInt("SI_W5_EXPERT_PREFETCH_MIN_FREE", cfg_.prefetch_min_free_slots);
    const char * dedup = std::getenv("SI_W5_EXPERT_POLL_DEDUP");
    if (dedup && (*dedup == '1' || *dedup == 't' || *dedup == 'T' ||
                  *dedup == 'o' || *dedup == 'O'))
        cfg_.poll_dedup_global = true;
    const char * async_demand = std::getenv("SI_W5_EXPERT_ASYNC_DEMAND");
    if (async_demand && (*async_demand == '1' || *async_demand == 't' ||
                         *async_demand == 'T' || *async_demand == 'o' ||
                         *async_demand == 'O'))
        cfg_.async_demand_loads = true;
    if (cfg_.prefill_steps < 0) cfg_.prefill_steps = 0;
    if (cfg_.prefetch_min_free_slots < 0) cfg_.prefetch_min_free_slots = 0;
}

ExpertCache::~ExpertCache() {
    // W9-03/P3 teardown guard: fence 0 lease releases below require BOTH streams
    // to be idle.  This is teardown-only (never on the token hot path), so the
    // blocking sync is acceptable; a failure is logged because a destructor
    // must not throw, but the subsequent copySync still drains the copy stream.
    if (!be_->computeSync())
        std::fprintf(stderr,
                     "[ExpertCache] WARNING: computeStream sync failed during teardown\n");
    if (!be_->copySync())
        std::fprintf(stderr,
                     "[ExpertCache] WARNING: copyStream sync failed during teardown\n");
    for (auto & kv : pools_) {
        LayerPool & p = *kv.second;
        // Release every occupied slot's matrix leases (fence 0: drained).
        for (ESlot & s : p.slots) {
            // W9-B/A2: copySync above drained every copy; release any residual
            // async-demand / prefetch event handles so the backend event table
            // returns to zero at teardown (events_live hygiene).
            for (uint64_t ev : s.events) {
                be_->eventSync(ev);
                be_->eventRelease(ev);
            }
            s.events.clear();
            s.demand_async = false;
            broker_.deactivate(s.lease_gate);
            broker_.deactivate(s.lease_up);
            broker_.deactivate(s.lease_down);
            broker_.releaseSlot(s.lease_gate, 0);
            broker_.releaseSlot(s.lease_up, 0);
            broker_.releaseSlot(s.lease_down, 0);
            s.lease_gate = s.lease_up = s.lease_down = 0;
        }
        broker_.poll();
        if (!broker_.vram()) {
            const size_t gu = gate_up_stride_ * static_cast<size_t>(cfg_.slots_per_layer);
            const size_t dn = down_stride_ * static_cast<size_t>(cfg_.slots_per_layer);
            be_->free_buf(p.gate_dev, gu);
            be_->free_buf(p.up_dev, gu);
            be_->free_buf(p.down_dev, dn);
        }
        const size_t map_bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
        for (int b = 0; b < 2; ++b) {
            if (p.map_event[b]) be_->eventRelease(p.map_event[b]);
            broker_.freeArena(p.map_dev[b], map_bytes, p.map_lease[b], 0);
            p.map_dev[b] = nullptr;
        }
        if (p.assign_event) {
            be_->eventRelease(p.assign_event);
            p.assign_event = 0;
        }
        const size_t assign_bytes =
            static_cast<size_t>(p.assign_cap_tokens) * cfg_.top_k * sizeof(int32_t);
        broker_.freeArena(p.tok_exp_dev, assign_bytes, p.tok_exp_lease, 0);
        broker_.freeArena(p.tok_w_dev, assign_bytes, p.tok_w_lease, 0);
        p.tok_exp_dev = nullptr;
        p.tok_w_dev = nullptr;
    }
}

void ExpertCache::initPool(LayerPool & p) {
    const int n = cfg_.slots_per_layer;
    p.slots.resize(n);
    auto layer_type = [&](const std::vector<int> & types, int fallback) {
        if (p.layer >= 0 && static_cast<size_t>(p.layer) < types.size() &&
            types[static_cast<size_t>(p.layer)] > 0)
            return types[static_cast<size_t>(p.layer)];
        return fallback;
    };
    const int gu_type = layer_type(cfg_.gate_types_by_layer, cfg_.w_type);
    const int dn_type = layer_type(cfg_.down_types_by_layer,
                                   cfg_.down_w_type > 0 ? cfg_.down_w_type : cfg_.w_type);
    const size_t gu_slot_bytes =
        type_row_bytes(static_cast<GgufType>(gu_type), static_cast<size_t>(cfg_.hidden)) *
        static_cast<size_t>(cfg_.expert_ff);
    const size_t dn_slot_bytes =
        type_row_bytes(static_cast<GgufType>(dn_type), static_cast<size_t>(cfg_.expert_ff)) *
        static_cast<size_t>(cfg_.hidden);
    const size_t gu_bytes = gu_slot_bytes * static_cast<size_t>(n);
    const size_t dn_bytes = dn_slot_bytes * static_cast<size_t>(n);

    if (broker_.vram()) {
        // Named FixedSlot pools pre-allocated by buildVramBudgetPlan(); the
        // cache leases individual slots on expert load (issueExpertLoad).
        // Names must own their strings: storing .c_str() of temporaries here
        // would dangle once the initializer list finishes.
        struct PoolBind { std::string name; size_t slot_bytes; int * idx; void ** base; };
        const PoolBind binds[3] = {
            {vram_pool::expertGate(p.layer), gu_slot_bytes, &p.gate_pool, &p.gate_dev},
            {vram_pool::expertUp(p.layer), gu_slot_bytes, &p.up_pool, &p.up_dev},
            {vram_pool::expertDown(p.layer), dn_slot_bytes, &p.down_pool, &p.down_dev},
        };
        for (const PoolBind & b : binds) {
            *b.idx = broker_.poolIndex(b.name);
            if (*b.idx < 0)
                throw std::runtime_error(std::string("ExpertCache: missing pool '") + b.name + "'");
            const mem::PoolSpec & spec =
                broker_.manager()->plan().pools[static_cast<size_t>(*b.idx)];
            if (spec.slot_bytes != b.slot_bytes || spec.bytes !=
                b.slot_bytes * static_cast<size_t>(n))
                throw std::runtime_error(std::string("ExpertCache: pool '") + b.name +
                                         "' geometry mismatch");
            *b.base = broker_.slotPoolBase(b.name);
        }
    } else {
        p.gate_dev = be_->alloc(gu_bytes);
        p.up_dev = be_->alloc(gu_bytes);
        p.down_dev = be_->alloc(dn_bytes);
        if (!p.gate_dev || !p.up_dev || !p.down_dev)
            throw std::runtime_error("ExpertCache: slot pool allocation failed");
    }

    p.map_host.assign(cfg_.num_experts, -1);
    const size_t map_bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
    for (int b = 0; b < 2; ++b) {
        uint64_t lease = 0;
        p.map_dev[b] = static_cast<int32_t *>(
            broker_.allocArena(vram_pool::kControl(), mem::Owner::ExpertCache, 0,
                               map_bytes, &lease));
        p.map_lease[b] = lease;
        if (!p.map_dev[b]) throw std::runtime_error("ExpertCache: slot_map alloc failed");
    }
    p.map_event[0] = be_->h2dAsync(p.map_dev[0], p.map_host.data(), map_bytes);
    p.map_active = 0;

    p.assign_cap_tokens = cfg_.assignment_capacity_tokens > 0
                              ? cfg_.assignment_capacity_tokens
                              : cfg_.top_k * 8;
    const size_t tok_bytes =
        static_cast<size_t>(p.assign_cap_tokens) * cfg_.top_k * sizeof(int32_t);
    p.tok_exp_dev = static_cast<int32_t *>(
        broker_.allocArena(vram_pool::kControl(), mem::Owner::ExpertCache, 0,
                           tok_bytes, &p.tok_exp_lease));
    p.tok_w_dev = static_cast<float *>(
        broker_.allocArena(vram_pool::kControl(), mem::Owner::ExpertCache, 0,
                           tok_bytes, &p.tok_w_lease));
    if (!p.tok_exp_dev || !p.tok_w_dev)
        throw std::runtime_error("ExpertCache: assignment buffer alloc failed");
}

ExpertCache::LayerPool * ExpertCache::pool(int layer) {
    auto it = pools_.find(layer);
    return it == pools_.end() ? nullptr : it->second.get();
}
const ExpertCache::LayerPool * ExpertCache::pool(int layer) const {
    auto it = pools_.find(layer);
    return it == pools_.end() ? nullptr : it->second.get();
}

bool ExpertCache::hasLayer(int layer) const { return pools_.count(layer) != 0; }

void ExpertCache::setHostSource(int layer, ExpertHostSource src) {
    LayerPool * p = pool(layer);
    if (!p) throw std::invalid_argument("ExpertCache: unknown layer " + std::to_string(layer));
    if (!src.valid()) throw std::invalid_argument("ExpertCache: invalid host source");
    if (src.gate_stride == 0) src.gate_stride = gate_up_stride_;
    if (src.up_stride == 0) src.up_stride = gate_up_stride_;
    if (src.down_stride == 0) src.down_stride = down_stride_;
    if (src.gate_type == 0) src.gate_type = cfg_.w_type;
    if (src.up_type == 0) src.up_type = cfg_.w_type;
    if (src.down_type == 0) src.down_type = cfg_.down_w_type > 0 ? cfg_.down_w_type : cfg_.w_type;
    p->host = src;
}

bool ExpertCache::hasHostSource(int layer) const {
    const LayerPool * p = pool(layer);
    return p && p->host.valid();
}

void ExpertCache::setVictimPolicy(ExpertVictimPolicy policy) {
    victim_policy_ = std::move(policy);
}

void ExpertCache::recordDemandWait(ExpertLayerStats & s, uint64_t ns, bool steady) {
    if (ns > s.demand_wait_ns_max) s.demand_wait_ns_max = ns;
    if (steady) {
        ++s.demand_steady_blocking;
        s.demand_steady_wait_ns += ns;
    }
}

// ---------------------------------------------------------------------------
// Uploads / completion
// ---------------------------------------------------------------------------
void ExpertCache::issueExpertLoad(LayerPool & p, int expert, int slot, bool demand,
                                  LayerExpertPlan & plan) {
    if (!p.host.valid())
        throw std::runtime_error("ExpertCache: missing host source for layer " +
                                 std::to_string(p.layer));
    ESlot & s = p.slots[static_cast<size_t>(slot)];
    // Destination slot stride is layer-specific because GGUF quant types can
    // change by layer.  The pool is provisioned for the worst-case type, so
    // these strides always fit its slot capacity.
    const size_t strides[3] = {p.host.gate_stride, p.host.up_stride, p.host.down_stride};
    const uint8_t * bases[3] = {p.host.gate, p.host.up, p.host.down};
    const size_t src_strides[3] = {p.host.gate_stride, p.host.up_stride, p.host.down_stride};
    void * devs[3] = {p.gate_dev, p.up_dev, p.down_dev};
    const std::string pool_names[3] = {
        vram_pool::expertGate(p.layer),
        vram_pool::expertUp(p.layer),
        vram_pool::expertDown(p.layer)};
    uint64_t * lease_ids[3] = {&s.lease_gate, &s.lease_up, &s.lease_down};

    // VRAM mode: acquire the three matrix slot leases on first use (stable
    // cache slot == manager slot index).  Stage-3 deferred eviction retains
    // them for the slot lifetime and only refreshes tags on reload; the
    // per-admission content generation lives in ESlot::generation.
    if (broker_.vram()) {
        for (int m = 0; m < 3; ++m) {
            if (*lease_ids[m] == 0) {
                uint64_t id = 0;
                void * ptr = broker_.acquireSlot(pool_names[m], mem::Owner::ExpertCache, 0,
                                                 slot, &id,
                                                 static_cast<uint32_t>(p.layer), -1, expert);
                if (!ptr) throw std::runtime_error("ExpertCache: expert slot lease failed");
                *lease_ids[m] = id;
                if (ptr != static_cast<uint8_t *>(devs[m]) +
                             static_cast<size_t>(slot) * strides[m])
                    throw std::runtime_error("ExpertCache: lease pointer offset mismatch");
            }
            // Stage 3: leases are retained across evict/reload; refresh the tag.
            broker_.tag(*lease_ids[m], static_cast<uint32_t>(p.layer), -1, expert);
        }
    }

    s.events.clear();
    for (int m = 0; m < 3; ++m) {
        const size_t bytes = strides[m];
        const uint8_t * src = bases[m] + static_cast<size_t>(expert) * src_strides[m];
        void * dst = static_cast<uint8_t *>(devs[m]) +
                     static_cast<size_t>(slot) * bytes;
        if (std::getenv("SI_W5_EXPERT_DEBUG")) {
            std::fprintf(stderr,
                         "[w4-load] L%d e%d slot%d m%d demand=%d type=%d src=%p base=%p stride=%zu src_stride=%zu bytes=%zu dst=%p\n",
                         p.layer, expert, slot, m, demand ? 1 : 0,
                         m == 0 ? p.host.gate_type : (m == 1 ? p.host.up_type : p.host.down_type),
                         static_cast<const void *>(src),
                         static_cast<const void *>(bases[m]), bytes, src_strides[m], bytes, dst);
        }
        const uint64_t ev = be_->h2dAsync(dst, src, bytes);
        if (!ev) throw std::runtime_error("ExpertCache: H2D expert upload failed");
        s.events.push_back(ev);
        if (broker_.vram() && *lease_ids[m] != 0)
            broker_.beginLoad(*lease_ids[m], ev);
        ExpertCopyTask task;
        task.layer = p.layer;
        task.expert = expert;
        task.slot = slot;
        task.matrix = m;
        task.bytes = bytes;
        task.event = ev;
        task.demand = demand;
        plan.tasks.push_back(task);
        p.stats.h2d_bytes += bytes;
        // W9-09: tag expert-tier H2D by the phase in which it was issued so
        // prefill/decode copy volume can be compared without A-line changes.
        if (prefill_mode_) p.stats.h2d_bytes_prefill += bytes;
        else p.stats.h2d_bytes_decode += bytes;
    }
    s.demand = demand;
    if (demand && cfg_.async_demand_loads) {
        // W9-B/A2: non-blocking demand issue.  The three H2D copies stay in
        // flight on the copy stream; waitForCompute() enqueues compute-stream
        // event waits before the grouped MoE kernel, and endStep()/
        // drainDemandLoads() finalize the slot after the compute fence.
        // pins=1 + Loading keep the slot out of chooseVictim() while in flight.
        s.demand_async = true;
        s.compute_wait_armed = false;
        s.pins = 1;
        s.state = ExpertSlotState::Loading;
        ++p.stats.demand_async_loads;
        return;
    }
    // Legacy synchronous demand path (default) and the prefetch path.
    s.demand_async = false;
    s.compute_wait_armed = false;
    if (demand) {
        // Legacy synchronous demand path (default; A2 async path returns above).
        // D async/v1 milestone timing: host-blocked eventSync + broker poll.
        const bool steady = inSteadyState();
        const auto wait_t0 = std::chrono::steady_clock::now();
        for (uint64_t ev : s.events) {
            be_->eventSync(ev);
            ++p.stats.demand_blocking_syncs;
            be_->eventRelease(ev);
        }
        s.events.clear();
        broker_.poll(); // finish LOADING -> Ready transitions
        const uint64_t wait_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wait_t0).count());
        ++p.stats.demand_blocking_loads;
        p.stats.demand_blocking_wait_ns += wait_ns;
        recordDemandWait(p.stats, wait_ns, steady);
        if (broker_.vram()) {
            broker_.activate(s.lease_gate);
            broker_.activate(s.lease_up);
            broker_.activate(s.lease_down);
        }
        s.state = ExpertSlotState::InUse;
        s.pins = 1;
    } else {
        s.state = ExpertSlotState::Loading;
    }
}

void ExpertCache::completeSlot(LayerPool & p, ESlot & s) {
    if (s.state != ExpertSlotState::Loading) return;
    for (uint64_t ev : s.events) be_->eventRelease(ev);
    s.events.clear();
    if (broker_.vram()) broker_.poll(); // LOADING -> Ready
    s.state = ExpertSlotState::Ready;
    (void)p;
}

size_t ExpertCache::pollPoolSlots(LayerPool & p) {
    size_t completed = 0;
    for (ESlot & s : p.slots) {
        if (s.state != ExpertSlotState::Loading) continue;
        // W9-B/A2: step-owned async-demand slots are finalized by
        // endStep()/drainDemandLoads() after the compute fence; the prefetch
        // reaper must not release their events while the compute dependency
        // may still be enqueued.
        if (s.demand_async) continue;
        bool done = true;
        for (uint64_t ev : s.events)
            if (!be_->eventReady(ev)) { done = false; break; }
        if (done) {
            completeSlot(p, s);
            ++completed;
        }
    }
    return completed;
}

bool ExpertCache::poll(int layer) {
    ++layer_poll_calls_;
    observeLayerCall(layer);
    // W9-02: the global broker sweep is idempotent housekeeping (lease
    // transitions/reap).  Legacy behavior sweeps on every per-layer poll;
    // SI_W5_EXPERT_POLL_DEDUP=1 / cfg.poll_dedup_global collapses the 40
    // sweeps/forward to the first poll of each forward.  Completion-driven
    // broker_.poll() calls in completeSlot()/issueExpertLoad() are unchanged,
    // so event/lease reaping for finished copies is unaffected.
    bool do_global = true;
    if (cfg_.poll_dedup_global) {
        do_global = !global_poll_done_this_forward_;
        if (do_global) global_poll_done_this_forward_ = true;
    }
    if (do_global && broker_.vram()) {
        const auto t0 = std::chrono::steady_clock::now();
        broker_.poll();
        global_poll_ns_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        ++global_poll_calls_;
    }
    auto hasLoading = [](const LayerPool & p) {
        for (const ESlot & s : p.slots)
            if (s.state == ExpertSlotState::Loading) return true;
        return false;
    };
    if (layer < 0) {
        for (auto & kv : pools_) pollPoolSlots(*kv.second);
        for (auto & kv : pools_)
            if (hasLoading(*kv.second)) return false;
        return true;
    }
    LayerPool * p = pool(layer);
    if (!p) return true;
    pollPoolSlots(*p);
    return !hasLoading(*p);
}

size_t ExpertCache::pollGlobal() {
    ++poll_all_calls_;
    // One global sweep (always, regardless of dedup flag) then every layer's
    // Loading slots.  This is the recommended token-boundary call for A line.
    size_t completed = 0;
    if (broker_.vram()) {
        const auto t0 = std::chrono::steady_clock::now();
        broker_.poll();
        global_poll_ns_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        ++global_poll_calls_;
        global_poll_done_this_forward_ = true;
    }
    for (auto & kv : pools_) completed += pollPoolSlots(*kv.second);
    return completed;
}

uint64_t ExpertCache::waitForCompute(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    uint64_t n = 0;
    for (ESlot & s : p->slots) {
        if (s.state != ExpertSlotState::Loading) continue;
        bool count_demand = s.demand_async && !s.compute_wait_armed;
        for (uint64_t ev : s.events) {
            if (be_->eventWaitCompute(ev)) {
                ++n;
                if (count_demand) ++p->stats.demand_async_wait_events;
                continue;
            }
            // Fail closed (W7-08): an event-wait failure must not silently let
            // compute read a slot whose H2D is still in flight.  Fall back to a
            // host sync of the same event; if the event is unknown, refuse.
            if (!be_->eventSync(ev))
                throw std::runtime_error(
                    "ExpertCache: prefetch event wait failed at layer " +
                    std::to_string(p->layer));
            ++n;
            if (count_demand) ++p->stats.demand_async_wait_events;
        }
        if (count_demand) s.compute_wait_armed = true;
    }
    return n;
}

size_t ExpertCache::drainDemandLoads(int layer) {
    // Default-off gate: with the legacy synchronous path there are no
    // demand_async slots, so return before any scan/poll to keep the old
    // endStep behaviour byte-for-byte equivalent (SI_W5_EXPERT_ASYNC_DEMAND=1
    // is the only mode that finalizes here).
    if (!cfg_.async_demand_loads) return 0;
    // Two phases so the VramBroker global sweep runs at most once per
    // boundary regardless of how many async-demand slots are pending (W9-02
    // sweep-storm avoidance).
    struct Pending {
        LayerPool * p;
        ESlot * s;
    };
    std::vector<Pending> pending;
    auto collect = [&](LayerPool & p) {
        for (ESlot & s : p.slots)
            if (s.demand_async) pending.push_back({&p, &s});
    };
    if (layer < 0) {
        for (auto & kv : pools_) collect(*kv.second);
    } else {
        LayerPool * p = pool(layer);
        if (!p) return 0;
        collect(*p);
    }
    if (pending.empty()) return 0;

    // Phase 1: fail-closed readiness drain.  The compute-stream fence
    // (gpu_compute_sync) precedes endStep on the normal path, so events are
    // normally already complete and the probe never host-blocks.  Events are
    // NOT released here: VramLeaseBroker::poll() queries the same event ids
    // through eventReady(), and gpu_event_ready() returns false for a released
    // (erased) handle, which would leave the leases stuck in LOADING.
    for (Pending & q : pending) {
        LayerPool & p = *q.p;
        ESlot & s = *q.s;
        bool waited = false;
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t ev : s.events) {
            if (!be_->eventReady(ev)) {
                waited = true;
                if (!be_->eventSync(ev))
                    throw std::runtime_error(
                        "ExpertCache: async demand H2D drain failed at layer " +
                        std::to_string(p.layer) + " expert " +
                        std::to_string(s.expert));
            }
        }
        if (waited) {
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            ++p.stats.demand_miss_wait_slots;
            p.stats.demand_miss_wait_ns += ns;
            recordDemandWait(p.stats, ns, inSteadyState());
        }
    }

    // Phase 2: exactly one broker sweep while every event handle is still
    // valid; poll_transitions() observes completion and moves all LOADING
    // leases to Ready.  This is the single token-boundary batch poll.
    if (broker_.vram()) {
        broker_.poll();
        ++batch_poll_calls_; // D async/v1 expert_broker_batch_poll
    }

    // Phase 3: release copy events, then mirror the legacy demand
    // activate/deactivate lease bookkeeping per slot (Ready -> Active ->
    // Ready; activate is fail-closed here because the phase-2 sweep had
    // every event live and complete).
    for (Pending & q : pending) {
        LayerPool & p = *q.p;
        ESlot & s = *q.s;
        for (uint64_t ev : s.events) be_->eventRelease(ev);
        s.events.clear();
        if (broker_.vram()) {
            if (!broker_.activate(s.lease_gate) ||
                !broker_.activate(s.lease_up) ||
                !broker_.activate(s.lease_down))
                throw std::runtime_error(
                    "ExpertCache: async demand lease activate failed at layer " +
                    std::to_string(p.layer));
            broker_.deactivate(s.lease_gate);
            broker_.deactivate(s.lease_up);
            broker_.deactivate(s.lease_down);
        }
        s.demand_async = false;
        s.compute_wait_armed = false;
        s.demand_activated = true;
        s.state = ExpertSlotState::Ready;
        s.pins = 0;
        ++p.stats.demand_async_finalized;
    }
    return pending.size();
}

void ExpertCache::endStep() {
    // Step-owned async-demand slots first (one batched broker sweep).
    drainDemandLoads(-1);
    for (auto & kv : pools_) {
        LayerPool & p = *kv.second;
        for (ESlot & s : p.slots) {
            if (s.state == ExpertSlotState::InUse) {
                if (broker_.vram()) {
                    broker_.deactivate(s.lease_gate);
                    broker_.deactivate(s.lease_up);
                    broker_.deactivate(s.lease_down);
                }
                s.state = ExpertSlotState::Ready;
                s.pins = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// slot_map double buffer
// ---------------------------------------------------------------------------
uint64_t ExpertCache::flushSlotMapAsync(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    const int target = 1 - p->map_active;
    if (p->map_event[target] != 0) {
        if (!be_->eventReady(p->map_event[target])) {
            be_->eventSync(p->map_event[target]);
            ++p->stats.slotmap_drain_syncs;
        }
        be_->eventRelease(p->map_event[target]);
        p->map_event[target] = 0;
    }
    const size_t bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
    const uint64_t ev = be_->h2dAsync(p->map_dev[target], p->map_host.data(), bytes);
    if (!ev) return 0;
    p->map_event[target] = ev;
    p->map_active = target;
    ++p->stats.slot_map_uploads;
    return ev;
}

uint64_t ExpertCache::flushSlotMapAsyncFenced(int layer,
                                              uint64_t consumer_compute_event) {
    LayerPool * p = pool(layer);
    if (!p) return 0;
    const int target = 1 - p->map_active;
    if (p->map_event[target] != 0) {
        if (consumer_compute_event != 0) {
            // W9-B/A1: the target buffer is still the one a prior compute
            // kernel may be reading.  Order the copy stream behind that
            // kernel's marker instead of host-syncing the old upload event.
            // The old upload event is FIFO-before the wait on the same copy
            // stream, so releasing its host handle here cannot race the DMA.
            if (!be_->eventWaitCopy(consumer_compute_event)) {
                // Fail closed: without a copy-stream wait primitive we must
                // not overwrite a buffer the compute stream may still read.
                if (!be_->eventSync(consumer_compute_event))
                    throw std::runtime_error(
                        "ExpertCache: fenced slot_map consumer wait failed at layer " +
                        std::to_string(p->layer));
            }
            be_->eventRelease(p->map_event[target]);
            p->map_event[target] = 0;
        } else {
            // No consumer marker supplied: legacy host-drain semantics.
            if (!be_->eventReady(p->map_event[target])) {
                be_->eventSync(p->map_event[target]);
                ++p->stats.slotmap_drain_syncs;
            }
            be_->eventRelease(p->map_event[target]);
            p->map_event[target] = 0;
        }
    }
    const size_t bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
    const uint64_t ev = be_->h2dAsync(p->map_dev[target], p->map_host.data(), bytes);
    if (!ev) return 0;
    p->map_event[target] = ev;
    p->map_active = target;
    ++p->stats.slot_map_uploads;
    return ev;
}

int ExpertCache::slotMapActive(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->map_active : 0;
}
uint64_t ExpertCache::slotMapBufferEvent(int layer, int buffer) const {
    const LayerPool * p = pool(layer);
    if (!p || buffer < 0 || buffer > 1) return 0;
    return p->map_event[buffer];
}

const int32_t * ExpertCache::slotMapDevice(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->map_dev[p->map_active] : nullptr;
}
uint64_t ExpertCache::slotMapEvent(int layer) const {
    const LayerPool * p = pool(layer);
    return p ? p->map_event[p->map_active] : 0;
}
bool ExpertCache::pollSlotMap(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return false;
    bool ok = true;
    for (int b = 0; b < 2; ++b) {
        if (p->map_event[b] == 0) continue;
        if (be_->eventReady(p->map_event[b])) {
            be_->eventRelease(p->map_event[b]);
            p->map_event[b] = 0;
        } else {
            ok = false;
        }
    }
    return ok;
}
const std::vector<int32_t> & ExpertCache::slotMapHost(int layer) const {
    static const std::vector<int32_t> kEmpty;
    const LayerPool * p = pool(layer);
    return p ? p->map_host : kEmpty;
}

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
    out.gate_slots = p->gate_dev;
    out.up_slots = p->up_dev;
    out.down_slots = p->down_dev;
    out.slot_map = p->map_dev[p->map_active];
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

// ---------------------------------------------------------------------------
// Introspection
// ---------------------------------------------------------------------------
ExpertSlotState ExpertCache::slotState(int layer, int slot) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return ExpertSlotState::Free;
    return p->slots[static_cast<size_t>(slot)].state;
}
int ExpertCache::residentExpert(int layer, int slot) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return -1;
    return p->slots[static_cast<size_t>(slot)].expert;
}
int ExpertCache::slotOfExpert(int layer, int expert) const {
    const LayerPool * p = pool(layer);
    if (!p) return -1;
    auto it = p->resident.find(expert);
    return it == p->resident.end() ? -1 : it->second;
}
ExpertLayerStats ExpertCache::layerStats(int layer) const {
    const LayerPool * p = pool(layer);
    if (!p) return ExpertLayerStats{};
    ExpertLayerStats s = p->stats;
    s.resident = p->resident.size();
    for (const ESlot & sl : p->slots) {
        switch (sl.state) {
            case ExpertSlotState::Free: ++s.slots_free; break;
            case ExpertSlotState::Loading: ++s.slots_loading; break;
            case ExpertSlotState::Ready: ++s.slots_ready; break;
            case ExpertSlotState::InUse: ++s.slots_in_use; break;
        }
    }
    return s;
}
uint64_t ExpertCache::slotLeaseId(int layer, int slot, int matrix) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return 0;
    const ESlot & s = p->slots[static_cast<size_t>(slot)];
    return matrix == 0 ? s.lease_gate : matrix == 1 ? s.lease_up : s.lease_down;
}

uint64_t ExpertCache::slotLeaseGeneration(int layer, int slot) const {
    const LayerPool * p = pool(layer);
    if (!p || slot < 0 || slot >= cfg_.slots_per_layer) return 0;
    const ESlot & s = p->slots[static_cast<size_t>(slot)];
    if (broker_.vram() && s.lease_gate != 0)
        return broker_.manager()->generation(s.lease_gate);
    return s.generation;
}

ExpertCache::GlobalStats ExpertCache::globalStats() const {
    GlobalStats g;
    if (broker_.vram()) {
        mem::Stats st;
        broker_.manager()->stats(&st);
        g.device_bytes = st.used_bytes;
    } else {
        g.device_bytes = be_->bytesLive();
    }
    for (auto & kv : pools_) {
        const ExpertLayerStats & s = kv.second->stats;
        g.demand_hits += s.demand_hits;
        g.demand_loads += s.demand_loads;
        g.prefetch_hits += s.prefetch_hits;
        g.prefetch_loads += s.prefetch_loads;
        g.prediction_hits += s.prediction_hits;
        g.evictions += s.evictions;
        g.evicted_next += s.evicted_next;
        g.skipped += s.skipped;
        g.prefetch_dropped += s.prefetch_dropped;
        g.h2d_bytes += s.h2d_bytes;
        g.slot_map_uploads += s.slot_map_uploads;
        g.assignment_uploads += s.assignment_uploads;
        g.prefetch_candidates += s.prefetch_candidates;
        g.prefetch_throttled += s.prefetch_throttled;
        g.throttled_prefill += s.throttled_prefill;
        g.throttled_cap += s.throttled_cap;
        g.throttled_watermark += s.throttled_watermark;
        g.h2d_bytes_prefill += s.h2d_bytes_prefill;
        g.h2d_bytes_decode += s.h2d_bytes_decode;
        g.demand_async_loads += s.demand_async_loads;
        g.demand_async_wait_events += s.demand_async_wait_events;
        g.demand_async_finalized += s.demand_async_finalized;
        g.demand_miss_wait_slots += s.demand_miss_wait_slots;
        g.demand_miss_wait_ns += s.demand_miss_wait_ns;
        g.demand_blocking_loads += s.demand_blocking_loads;
        g.demand_blocking_syncs += s.demand_blocking_syncs;
        g.demand_blocking_wait_ns += s.demand_blocking_wait_ns;
        g.demand_pin_drain_syncs += s.demand_pin_drain_syncs;
        g.demand_pin_drain_wait_ns += s.demand_pin_drain_wait_ns;
        g.demand_wait_ns_max = std::max(g.demand_wait_ns_max, s.demand_wait_ns_max);
        g.demand_steady_blocking += s.demand_steady_blocking;
        g.demand_steady_wait_ns += s.demand_steady_wait_ns;
        g.evict_host_drained += s.evict_host_drained;
        g.evict_host_drain_syncs += s.evict_host_drain_syncs;
        g.evict_host_drain_polls += s.evict_host_drain_polls;
        g.evict_host_drain_ns += s.evict_host_drain_ns;
        g.evict_async_markers += s.evict_async_markers;
        g.slotmap_drain_syncs += s.slotmap_drain_syncs;
    }
    g.batch_poll_calls = batch_poll_calls_;
    g.layer_poll_calls = layer_poll_calls_;
    g.poll_all_calls = poll_all_calls_;
    g.global_poll_calls = global_poll_calls_;
    g.global_poll_ns = global_poll_ns_;
    g.forward_boundaries = forward_boundaries_;
    g.prefill_plans = prefill_plans_;
    g.decode_plans = decode_plans_;
    g.prefill_mode = prefill_mode_;
    g.poll_dedup_global = cfg_.poll_dedup_global;
    return g;
}

} // namespace si
