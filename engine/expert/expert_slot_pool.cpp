// W4 ExpertCache device-pool setup, async expert uploads, double-buffered
// slot_map / assignment buffers and GpuMoeGroupedArgs construction.
// The admission state machine lives in expert_cache.cpp.
#include "expert/expert_cache.hpp"

#include "model/quant.hpp"
#include "session/vram_pool_names.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    if (const char * pin_h = std::getenv("SI_W5_EXPERT_PIN_HOST"))
        cfg_.pin_host_sources = std::strcmp(pin_h, "0") != 0;
    const char * dedup = std::getenv("SI_W5_EXPERT_POLL_DEDUP");
    if (dedup && (*dedup == '1' || *dedup == 't' || *dedup == 'T' ||
                  *dedup == 'o' || *dedup == 'O'))
        cfg_.poll_dedup_global = true;
    const char * async_demand = std::getenv("SI_W5_EXPERT_ASYNC_DEMAND");
    if (async_demand && *async_demand == '0') {
        cfg_.async_demand_loads = false;
    } else if (async_demand && (*async_demand == '1' || *async_demand == 't' ||
                                *async_demand == 'T' || *async_demand == 'o' ||
                                *async_demand == 'O')) {
        cfg_.async_demand_loads = true;
    }
    if (cfg_.prefill_steps < 0) cfg_.prefill_steps = 0;
    if (cfg_.prefetch_min_free_slots < 0) cfg_.prefetch_min_free_slots = 0;
}

ExpertCache::~ExpertCache() {
    if (std::getenv("SI_PERF_BREAKDOWN")) {
        double p0=0,p1=0,p2=0,p3=0,p4=0,iss=0, st=0;
        for (const auto & kv : pools_) {
            const ModeAState & m = kv.second->ma;
            p0+=m.ms_poll; p1+=m.ms_harv; p2+=m.ms_d2h; p3+=m.ms_adm; p4+=m.ms_map; iss+=m.ms_issue; st+=m.steps;
        }
        const double tok = pools_.empty() ? 1.0 : st / double(pools_.size());
        std::fprintf(stderr, "[ma_perf] tok_layers=%.0f poll=%.2f harv=%.2f d2h=%.2f adm=%.2f (issue=%.2f) map=%.2f per_tok_ms\n",
                     st, p0/tok, p1/tok, p2/tok, p3/tok, iss/tok, p4/tok);
    }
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
            if (!s.events.empty()) {
                for (uint64_t ev : s.events) be_->eventSync(ev);
                completeSlotLeases(s);
                for (uint64_t ev : s.events) be_->eventRelease(ev);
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

    // Release pinned host page ranges after all GPU copies are drained.
    for (auto & kv : pools_) {
        cleanupModeA(*kv.second);
        LayerPool & sm_p = *kv.second;
        for (int r = 0; r < LayerPool::kSmRingN; ++r) {
            if (sm_p.sm_ring_ev[r]) { be_->eventSync(sm_p.sm_ring_ev[r]); be_->eventRelease(sm_p.sm_ring_ev[r]); sm_p.sm_ring_ev[r] = 0; }
        }
        if (sm_p.sm_ring_dev) {
            broker_.freeArena(sm_p.sm_ring_dev, sm_p.sm_ring_stride * static_cast<size_t>(LayerPool::kSmRingN), sm_p.sm_ring_lease, 0);
            sm_p.sm_ring_dev = nullptr; sm_p.sm_ring_lease = 0;
        }
        if (sm_p.sm_ring_pin) {
            be_->hostUnregister(sm_p.sm_ring_pin);
            std::free(sm_p.sm_ring_pin);
            sm_p.sm_ring_pin = nullptr;
        }
        if (sm_p.map_stage_ev) {
            (void)be_->eventSync(sm_p.map_stage_ev);
            be_->eventRelease(sm_p.map_stage_ev);
            sm_p.map_stage_ev = 0;
        }
        if (sm_p.map_stage_host) {
            be_->mappedHostFree(sm_p.map_stage_host);
            sm_p.map_stage_host = nullptr;
            sm_p.map_stage_dev = nullptr;
        }
        for (void * pr : kv.second->pin_ranges) be_->hostUnregister(pr);
        kv.second->pin_ranges.clear();
        for (int b = 0; b < 2; ++b) {
            if (kv.second->map_stage_pin[b]) {
                be_->hostUnregister(kv.second->map_stage_pin[b]);
                std::free(kv.second->map_stage_pin[b]);
                kv.second->map_stage_pin[b] = nullptr;
            }
        }
    }
}

void ExpertCache::resetForNewGeneration() {
    if (be_) {
        (void)be_->computeSync();
        (void)be_->copySync();
    }
    for (auto & kv : pools_) {
        LayerPool & p = *kv.second;
        for (ESlot & s : p.slots) {
            if (!s.events.empty()) {
                for (uint64_t ev : s.events) (void)be_->eventSync(ev);
                completeSlotLeases(s);
                for (uint64_t ev : s.events) be_->eventRelease(ev);
                s.events.clear();
            }
            broker_.deactivate(s.lease_gate);
            broker_.deactivate(s.lease_up);
            broker_.deactivate(s.lease_down);
            broker_.releaseSlot(s.lease_gate, 0);
            broker_.releaseSlot(s.lease_up, 0);
            broker_.releaseSlot(s.lease_down, 0);
            s = ESlot{};
        }
        p.resident.clear();
        p.pending_prom.clear();
        std::fill(p.map_host.begin(), p.map_host.end(), -1);
        for (int b = 0; b < 2; ++b) {
            if (p.map_event[b]) {
                (void)be_->eventSync(p.map_event[b]);
                be_->eventRelease(p.map_event[b]);
                p.map_event[b] = 0;
            }
            p.map_uploaded_valid[b] = false;
            p.map_uploaded[b].clear();
        }
        p.map_active = 0;
        if (p.map_stage_ev) {
            (void)be_->eventSync(p.map_stage_ev);
            be_->eventRelease(p.map_stage_ev);
            p.map_stage_ev = 0;
        }
        for (int r = 0; r < LayerPool::kSmRingN; ++r) {
            if (p.sm_ring_ev[r]) {
                (void)be_->eventSync(p.sm_ring_ev[r]);
                be_->eventRelease(p.sm_ring_ev[r]);
                p.sm_ring_ev[r] = 0;
            }
        }
        p.sm_cur_idx = -1;
        p.sm_ring_idx = 0;
        p.sm_ring_valid = false;
        p.sm_ring_last.clear();
        if (p.assign_event) {
            (void)be_->eventSync(p.assign_event);
            be_->eventRelease(p.assign_event);
            p.assign_event = 0;
        }
        ModeAState & m = p.ma;
        if (m.initialized) {
            for (int r = 0; r < ModeAState::kRingSlots; ++r) {
                if (m.ring_ev[r]) {
                    (void)be_->eventSync(m.ring_ev[r]);
                    be_->eventRelease(m.ring_ev[r]);
                    m.ring_ev[r] = 0;
                }
                m.ring_seq[r] = 0;
            }
            m.next_ring_seq = 1;
            m.prob_tick = 0;
            m.ema_seeded = false;
            std::fill(m.ema.begin(), m.ema.end(), 0.0f);
            std::fill(m.res_flag.begin(), m.res_flag.end(), uint8_t(0));
            m.plan_sink = LayerExpertPlan{};
            m.steps = 0;
            m.h2d_loads = 0;
            m.evictions = 0;
            m.d2h_skips = 0;
            m.ready_sum = 0.0;
            m.ms_poll = m.ms_harv = m.ms_d2h = 0.0;
            m.ms_adm = m.ms_map = m.ms_issue = 0.0;
        }
    }
    broker_.poll();
    step_ = 0;
    forward_boundaries_ = 0;
    global_poll_done_this_forward_ = false;
    last_observed_layer_ = -1;
    saw_higher_layer_ = false;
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
    {
        void * hp = nullptr;
        void * dp = nullptr;
        if (be_->mappedHostAlloc(map_bytes, &hp, &dp) && hp != nullptr && dp != nullptr) {
            p.map_stage_host = hp;
            p.map_stage_dev = dp;
            std::memset(hp, 0, map_bytes);
        }
    }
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
    p.map_uploaded[0] = p.map_host;
    p.map_uploaded_valid[0] = (p.map_event[0] != 0);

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

    if (broker_.vram()) {
        // FixedSlot pools are addressed by their per-slot geometry; the cache
        // and GPU kernel must use exactly the same stride.  Catch a mismatch
        // at model bind time with actionable numbers instead of failing later
        // on the first expert upload.
        struct StrideCheck { const char * matrix; int pool_index; size_t stride; };
        const StrideCheck checks[3] = {
            {"gate", p->gate_pool, src.gate_stride},
            {"up", p->up_pool, src.up_stride},
            {"down", p->down_pool, src.down_stride},
        };
        for (const StrideCheck & c : checks) {
            if (c.pool_index < 0)
                throw std::runtime_error("ExpertCache: layer " + std::to_string(layer) +
                                         " " + c.matrix + " pool is not bound");
            const mem::PoolSpec & spec =
                broker_.manager()->plan().pools[static_cast<size_t>(c.pool_index)];
            if (c.stride != spec.slot_bytes)
                throw std::runtime_error(
                    "ExpertCache: host stride mismatch for layer " + std::to_string(layer) +
                    " " + c.matrix + ": host=" + std::to_string(c.stride) +
                    " pool_slot=" + std::to_string(spec.slot_bytes));
        }
    }
    p->host = src;
    // Page-lock the three contiguous expert arrays once so every later
    // issueExpertLoad hipMemcpyAsync from them is a true non-blocking DMA
    // (~15us host call, ~10 GB/s) instead of pageable driver staging (~200us
    // blocking host call, ~3.5 GB/s).  Registration failure is non-fatal:
    // unregistered matrices simply continue through the pageable path.
    // Re-entry guard: release any previously registered ranges for this layer.
    for (void * pr : p->pin_ranges) be_->hostUnregister(pr);
    p->pin_ranges.clear();
    for (int b = 0; b < 2; ++b) {
        if (p->map_stage_pin[b]) {
            be_->hostUnregister(p->map_stage_pin[b]);
            std::free(p->map_stage_pin[b]);
            p->map_stage_pin[b] = nullptr;
        }
    }
    if (cfg_.pin_host_sources && cfg_.num_experts > 0) {
        const uint8_t * bases[3] = {src.gate, src.up, src.down};
        const size_t strides[3] = {src.gate_stride, src.up_stride, src.down_stride};
        constexpr uintptr_t kPage = 4096;
        for (int m = 0; m < 3; ++m) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(bases[m]) & ~(kPage - 1);
            const uintptr_t hi = (reinterpret_cast<uintptr_t>(bases[m]) +
                                  static_cast<size_t>(cfg_.num_experts) * strides[m] +
                                  (kPage - 1)) & ~(kPage - 1);
            if (hi <= lo) continue;
            void * pbase = reinterpret_cast<void *>(lo);
            const int hrc = be_->hostRegister(pbase, static_cast<size_t>(hi - lo));
            // Only hrc == 0 ranges are owned by us and safe to unregister later;
            // hrc == 1 (already registered) and hrc < 0 (failed) are not pushed.
            if (hrc == 0) p->pin_ranges.push_back(pbase);
        }
        // Pin exclusive posix_memalign staging pages (never map_host's own heap
        // pages, which could share boundary pages with neighbor allocations and
        // cause overlapping-register / double-unregister teardown aborts).
        // Each stage[b] is fenced by map_event[b], so overwriting stage[target]
        // after the existing target event drain is race-free.
        const size_t raw_bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(int32_t);
        const size_t stage_bytes = (raw_bytes + kPage - 1) & ~(kPage - 1);
        for (int b = 0; b < 2; ++b) {
            void * sp = nullptr;
            if (stage_bytes == 0 || posix_memalign(&sp, kPage, stage_bytes) != 0 || !sp) continue;
            if (be_->hostRegister(sp, stage_bytes) == 0) {
                p->map_stage_pin[b] = sp;
                p->map_stage_pin_bytes = stage_bytes;
            } else {
                std::free(sp);
            }
        }
    }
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

} // namespace si
