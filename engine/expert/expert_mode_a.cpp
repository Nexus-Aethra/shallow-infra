// Mode A resident-only pool controller:
//  - Exposes ONLY Ready slots in slot_map (compute stream never waits on H2D).
//  - Streams router probs D2H asynchronously on the compute stream (stream-ordered
//    after router kernel, harvested with non-blocking eventReady only) into a
//    pinned ring buffer for a temporal EMA predictor.
//  - Admits bounded candidates into Free slots first, then low-EMA Ready slots
//    with hysteresis margin (score_cand > beta * score_victim).  Every eviction
//    enqueues a compute-stream marker and copy-stream wait before overwriting.
#include "runtime/timeline_trace_c.h"
#include "expert/expert_cache.hpp"

#include <sstream>
#include <string>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace si {

namespace {
float envFloat(const char * name, float fallback) {
    const char * s = std::getenv(name);
    if (!s || !s[0]) return fallback;
    char * end = nullptr;
    const float v = std::strtof(s, &end);
    return (end && *end == '\0' && std::isfinite(v)) ? v : fallback;
}
int envInt(const char * name, int fallback) {
    const char * s = std::getenv(name);
    if (!s || !s[0]) return fallback;
    char * end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return (end && *end == '\0') ? static_cast<int>(v) : fallback;
}
}  // namespace

bool ExpertCache::modeAEnabled() {
    if (!mode_a_cfg_read_) {
        const char * e = std::getenv("SI_W5_MODE_A");
        // Mode A resident-only pool routing is the default high-throughput path;
        // set SI_W5_MODE_A=0 for exact all-experts routing.
        mode_a_enabled_ = !(e && e[0] == '0');
        mode_a_cfg_read_ = true;
    }
    return mode_a_enabled_;
}

void ExpertCache::applyModeAProbEMA(ModeAState & m, const float * hp) {
    const size_t n_exp = m.ema.size();
    const float a = m.alpha;
    if (!m.ema_seeded) {
        std::memcpy(m.ema.data(), hp, n_exp * sizeof(float));
        m.ema_seeded = true;
        return;
    }
    for (size_t e = 0; e < n_exp; ++e)
        m.ema[e] += a * (hp[e] - m.ema[e]);
}

void ExpertCache::applyModeAProbAggregate(int layer, const float * host_prob_agg) {
    if (!host_prob_agg) return;
    LayerPool * p = pool(layer);
    if (!p) return;
    applyModeAProbEMA(p->ma, host_prob_agg);
}

bool ExpertCache::stepModeAPool(int layer, const float * probs_dev,
                                int * ready_count_out) {
    return stepModeAPoolImpl(layer, probs_dev, nullptr, ready_count_out);
}

bool ExpertCache::stepModeAPoolHost(int layer, const float * host_prob_agg,
                                    int * ready_count_out) {
    return stepModeAPoolImpl(layer, nullptr, host_prob_agg, ready_count_out);
}

bool ExpertCache::stepModeAPoolImpl(int layer, const float * probs_dev,
                                    const float * host_prob_agg,
                                    int * ready_count_out) {
    LayerPool * p = pool(layer);
    if (!p || cfg_.num_experts <= 0) return false;
    if (!modeAEnabled()) return false;

    static const bool ma_prof = std::getenv("SI_PERF_BREAKDOWN") != nullptr;
    auto ts_now = [&]() {
        return ma_prof ? std::chrono::steady_clock::now()
                       : std::chrono::steady_clock::time_point{};
    };
    auto ta0 = ts_now();
    // 1) Non-blocking completion scan for prefetch H2Ds (Loading -> Ready).
    { SiTraceSpan sp("ma_poll", "mode_a"); pollPoolSlots(*p); }
    auto ta1 = ts_now();

    ModeAState & m = p->ma;
    const size_t prob_bytes = static_cast<size_t>(cfg_.num_experts) * sizeof(float);
    if (!m.initialized) {
        m.alpha = std::max(0.01f, std::min(1.0f, envFloat("SI_W5_MODE_A_ALPHA", 0.08f)));
        m.beta = std::max(1.0f, envFloat("SI_W5_MODE_A_BETA", 4.0f));
        m.loads_per_layer = std::max(0, std::min(32, envInt("SI_W5_MODE_A_LOADS", 2)));
        m.d2h_every = std::max(1, std::min(16, envInt("SI_W5_MODE_A_D2H_EVERY", 1)));
        m.ema.assign(static_cast<size_t>(cfg_.num_experts), 0.0f);
        m.res_flag.assign(static_cast<size_t>(cfg_.num_experts), 0);
        m.plan_sink.layer = layer;
        void * base = nullptr;
        const size_t raw_bytes = static_cast<size_t>(ModeAState::kRingSlots) * prob_bytes;
        // Round registration length up to whole 4096B pages so small non-multiple
        // expert counts (e.g. 128 experts -> 2048B) never share a heap page with
        // unrelated allocations across hostRegister/hostUnregister boundaries.
        const size_t alloc_bytes = (raw_bytes + 4095u) & ~static_cast<size_t>(4095u);
        if (posix_memalign(&base, 4096, alloc_bytes) == 0 && base != nullptr) {
            std::memset(base, 0, alloc_bytes);
            const int hr = be_->hostRegister(base, alloc_bytes);
            m.d2h_pin = base;
            m.d2h_pin_owned = (hr == 0);
            if (hr < 0) {
                // Page-locked registration failed: still valid as pageable host
                // memory for D2H, just leave unregistered (d2h_pin_owned=false).
            }
        }
        m.initialized = true;
    }

    // 2) Harvest completed D2H ring entries strictly in FIFO submit order
    //    (all D2H copies share the copy stream, so stream completion is FIFO).
    SiTraceSpan sp_harv("ma_harv", "mode_a");
    if (host_prob_agg != nullptr) {
        applyModeAProbEMA(m, host_prob_agg);
    } else {
        for (int iter = 0; iter < ModeAState::kRingSlots; ++iter) {
            int best = -1;
            uint64_t bseq = UINT64_MAX;
            for (int r = 0; r < ModeAState::kRingSlots; ++r) {
                if (m.ring_ev[r] != 0 && m.ring_seq[r] < bseq) {
                    bseq = m.ring_seq[r];
                    best = r;
                }
            }
            if (best < 0 || !be_->eventReady(m.ring_ev[best])) break;
            const float * hp = reinterpret_cast<const float *>(
                static_cast<const uint8_t *>(m.d2h_pin) +
                static_cast<size_t>(best) * prob_bytes);
            applyModeAProbEMA(m, hp);
            be_->eventRelease(m.ring_ev[best]);
            m.ring_ev[best] = 0;
            m.ring_seq[best] = 0;
        }
    }
    sp_harv.endNow();

    auto ta2 = ts_now();
    SiTraceSpan sp_d2h("ma_d2h", "mode_a");
    // 3) Enqueue a non-blocking D2H of router probs on the COMPUTE stream
    //    itself: stream order after the router kernel makes cross-stream
    //    computeMarker/eventWaitCopy unnecessary, and avoids stalling on the
    //    congested expert-weight H2D copy_stream.  Staggered sampling every
    //    d2h_every steps bounds host submission overhead.
    m.prob_tick++;
    if (m.d2h_every > 1 && ((m.prob_tick + static_cast<uint64_t>(layer)) %
                            static_cast<uint64_t>(m.d2h_every)) != 0) {
        // intentional staggered sample skip (not counted as ring overflow)
    } else if (probs_dev != nullptr && m.d2h_pin != nullptr) {
        int fi = -1;
        for (int r = 0; r < ModeAState::kRingSlots; ++r) {
            if (m.ring_ev[r] == 0) { fi = r; break; }
        }
        if (fi < 0) {
            ++m.d2h_skips;
        } else {
            void * dst = static_cast<uint8_t *>(m.d2h_pin) +
                         static_cast<size_t>(fi) * prob_bytes;
            const uint64_t ev = be_->d2hAsyncOnStream(dst, probs_dev, prob_bytes,
                                                      be_->computeStream());
            if (ev != 0) {
                m.ring_ev[fi] = ev;
                m.ring_seq[fi] = m.next_ring_seq++;
            } else {
                ++m.d2h_skips;
            }
        }
    }

    sp_d2h.endNow();
    auto ta3 = ts_now();
    // 4) Bounded EMA-guided admissions into Free or low-score Ready slots.
    if (m.ema_seeded && m.loads_per_layer > 0) {
        SiTraceSpan sp_adm("ma_adm", "mode_a");
        std::fill(m.res_flag.begin(), m.res_flag.end(), uint8_t(0));
        for (const auto & kv : p->resident) {
            if (kv.first >= 0 && kv.first < cfg_.num_experts)
                m.res_flag[static_cast<size_t>(kv.first)] = 1;
        }
        m.plan_sink.tasks.clear();
        m.plan_sink.current.clear();
        m.plan_sink.predicted.clear();

        for (int step = 0; step < m.loads_per_layer; ++step) {
            const int fs = findFreeSlot(*p);
            int vslot = -1;
            float vmin = 0.0f;
            if (fs < 0) {
                for (int i = 0; i < static_cast<int>(p->slots.size()); ++i) {
                    const ESlot & s = p->slots[static_cast<size_t>(i)];
                    if (s.state != ExpertSlotState::Ready || s.pins != 0 ||
                        s.expert < 0 || s.demand_async) continue;
                    const float sc = m.ema[static_cast<size_t>(s.expert)];
                    if (vslot < 0 || sc < vmin) { vslot = i; vmin = sc; }
                }
            }
            int bc = -1;
            float bsc = 0.0f;
            for (int e = 0; e < cfg_.num_experts; ++e) {
                if (m.res_flag[static_cast<size_t>(e)]) continue;
                const float sc = m.ema[static_cast<size_t>(e)];
                if (bc < 0 || sc > bsc) { bc = e; bsc = sc; }
            }
            if (bc < 0) break;

            int slot = fs;
            if (fs < 0) {
                if (vslot < 0) break;
                const float thresh = vmin > 1e-12f ? m.beta * vmin : 1e-12f;
                if (!(bsc > thresh)) break;  // best non-resident failed margin
                const int ve = p->slots[static_cast<size_t>(vslot)].expert;
                // Before touching the victim, let a caller flush compute work
                // that still reads this slot; the computeMarker below then
                // orders the replacement H2D behind it.
                if (mode_a_pre_evict_hook_)
                    mode_a_pre_evict_hook_(layer, ve, vslot);
                slot = vslot;
                ESlot & vs = p->slots[static_cast<size_t>(slot)];
                p->resident.erase(ve);
                if (!vs.events.empty()) {
                    // Optimistically promoted slot evicted before its H2D
                    // event was reaped: fail-closed wait + lease completion
                    // before the lease is deactivated/reused.
                    for (uint64_t ev : vs.events)
                        if (!be_->eventReady(ev) && !be_->eventSync(ev))
                            throw std::runtime_error(
                                "ExpertCache ModeA eviction prefetch drain failed");
                    completeSlotLeases(vs);
                }
                for (uint64_t ev : vs.events) be_->eventRelease(ev);
                vs.events.clear();
                ++p->stats.evictions;
                ++m.evictions;
                if (broker_.vram()) {
                    const uint64_t cf = be_->computeMarker();
                    if (cf == 0 || !be_->eventWaitCopy(cf)) {
                        if (cf) be_->eventRelease(cf);
                        throw std::runtime_error(
                            "ExpertCache ModeA eviction compute fence failed");
                    }
                    broker_.deactivate(vs.lease_gate);
                    broker_.deactivate(vs.lease_up);
                    broker_.deactivate(vs.lease_down);
                    be_->eventRelease(cf);
                    ++p->stats.evict_async_markers;
                }
            }
            if (slot < 0) break;
            ESlot & s = p->slots[static_cast<size_t>(slot)];
            s.expert = bc;
            s.generation++;
            s.last_used_step = step_;
            s.pins = 0;
            p->resident[bc] = slot;
            m.res_flag[static_cast<size_t>(bc)] = 1;
            // Mode A admissions are reported via mode_a_h2d_loads, not legacy prefetch funnel.
            auto ti0 = ts_now();
            issueExpertLoad(*p, bc, slot, /*demand=*/false, m.plan_sink);
            if (ma_prof) m.ms_issue += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
            ++m.h2d_loads;
        }
    }

    auto ta4 = ts_now();
    SiTraceSpan sp_map("ma_map", "mode_a");
    // 5) Publish ONLY Ready slots into map_host.  Loading/Free slots map to -1
    //    so compute_stream never needs to wait on an in-flight expert H2D.
    std::fill(p->map_host.begin(), p->map_host.end(), -1);
    int ready_n = 0;
    for (int i = 0; i < static_cast<int>(p->slots.size()); ++i) {
        const ESlot & s = p->slots[static_cast<size_t>(i)];
        if (s.state == ExpertSlotState::Ready && s.expert >= 0) {
            p->map_host[static_cast<size_t>(s.expert)] = static_cast<int32_t>(i);
            ++ready_n;
        }
    }
    sp_map.endNow();
    auto ta5 = ts_now();
    if (ma_prof) {
        m.ms_poll += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
        m.ms_harv += std::chrono::duration<double, std::milli>(ta2 - ta1).count();
        m.ms_d2h += std::chrono::duration<double, std::milli>(ta3 - ta2).count();
        m.ms_adm += std::chrono::duration<double, std::milli>(ta4 - ta3).count();
        m.ms_map += std::chrono::duration<double, std::milli>(ta5 - ta4).count();
    }
    ++m.steps;
    m.ready_sum += ready_n;
    if (ready_count_out) *ready_count_out = ready_n;
    return true;
}

void ExpertCache::waitModeAPrefetch(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return;
    for (ESlot & s : p->slots) {
        if (s.state != ExpertSlotState::Loading || s.demand_async) continue;
        for (uint64_t ev : s.events) (void)be_->eventSync(ev);
        completeSlot(*p, s);
    }
}

void ExpertCache::promoteModeALoadingAsync(int layer) {
    LayerPool * p = pool(layer);
    if (!p) return;
    for (int i = 0; i < static_cast<int>(p->slots.size()); ++i) {
        ESlot & s = p->slots[static_cast<size_t>(i)];
        if (s.state != ExpertSlotState::Loading || s.demand_async) continue;
        for (uint64_t ev : s.events) {
            if (!be_->eventWaitCompute(ev)) {
                // Fail closed: compute depends on this H2D either way.
                if (!be_->eventSync(ev))
                    throw std::runtime_error(
                        "ExpertCache: optimistic prefetch wait failed at layer " +
                        std::to_string(p->layer));
            }
        }
        s.state = ExpertSlotState::Ready;
        p->pending_prom.push_back({i, s.generation});
    }
}

void ExpertCache::reapPromotedModeA(LayerPool & p) {
    if (p.pending_prom.empty()) return;
    size_t out = 0;
    for (size_t k = 0; k < p.pending_prom.size(); ++k) {
        const auto pr = p.pending_prom[k];
        ESlot & s = p.slots[static_cast<size_t>(pr.first)];
        if (s.generation != pr.second || s.state != ExpertSlotState::Ready)
            continue;  // evicted/reloaded: stale entry
        bool ready = true;
        for (uint64_t ev : s.events)
            if (!be_->eventReady(ev)) { ready = false; break; }
        if (!ready) {
            p.pending_prom[out++] = pr;
            continue;
        }
        completeSlotLeases(s);
        for (uint64_t ev : s.events) be_->eventRelease(ev);
        s.events.clear();
    }
    p.pending_prom.resize(out);
}

void ExpertCache::cleanupModeA(LayerPool & p) {
    ModeAState & m = p.ma;
    // Called only from ~ExpertCache after copySync() drained all copies.
    for (int r = 0; r < ModeAState::kRingSlots; ++r) {
        if (m.ring_ev[r] != 0) {
            be_->eventRelease(m.ring_ev[r]);
            m.ring_ev[r] = 0;
        }
    }
    if (m.d2h_pin != nullptr) {
        if (m.d2h_pin_owned) be_->hostUnregister(m.d2h_pin);
        std::free(m.d2h_pin);
        m.d2h_pin = nullptr;
        m.d2h_pin_owned = false;
    }
}

std::string ExpertCache::modeAStatsJson() {
    uint64_t steps = 0, h2d_loads = 0, evictions = 0, d2h_skips = 0;
    double rsum = 0.0;
    double mams[6] = {0.0};
    for (const auto & kv : pools_) {
        const ModeAState & m = kv.second->ma;
        steps += m.steps;
        h2d_loads += m.h2d_loads;
        evictions += m.evictions;
        d2h_skips += m.d2h_skips;
        rsum += m.ready_sum;
        mams[0] += m.ms_poll; mams[1] += m.ms_harv; mams[2] += m.ms_d2h;
        mams[3] += m.ms_adm; mams[4] += m.ms_map; mams[5] += m.ms_issue;
    }
    const double mean_ready = steps > 0 ? rsum / static_cast<double>(steps) : 0.0;
    std::ostringstream oss;
    oss << ",\"mode_a_enabled\":" << (modeAEnabled() ? "true" : "false")
        << ",\"mode_a_steps\":" << steps
        << ",\"mode_a_h2d_loads\":" << h2d_loads
        << ",\"mode_a_evictions\":" << evictions
        << ",\"mode_a_d2h_skips\":" << d2h_skips
        << ",\"mode_a_mean_ready\":" << mean_ready
        << ",\"mode_a_ms_poll\":" << mams[0]
        << ",\"mode_a_ms_harv\":" << mams[1]
        << ",\"mode_a_ms_d2h\":" << mams[2]
        << ",\"mode_a_ms_adm\":" << mams[3]
        << ",\"mode_a_ms_map\":" << mams[4]
        << ",\"mode_a_ms_issue\":" << mams[5];
    return oss.str();
}

}  // namespace si
