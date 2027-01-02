// Shallow Infra W4 — parameterized MoE expert slot cache.
//
// One ExpertCache manages a fixed number of contiguous device slot pools for
// every MoE layer in the model (trunk layers listed explicitly, plus an
// optional MTP draft layer).  Per layer and per matrix kind (gate / up / down)
// there is one contiguous device allocation of n_slots back-to-back slots,
// exactly matching the frozen GpuMoeGroupedArgs contract in engine/gpu.hpp:
//
//   gate/up slot s : ff rows x hidden cols, stride = row_bytes(hidden)*ff
//   down slot s    : hidden rows x ff cols, stride = row_bytes(ff)*hidden
//
// Slot state machine (parameterized; no model constants):
//
//   Free -> Loading -> Ready -> InUse -> Ready
//
// Admission policy (mirrors the proven ExpertSlotManager semantics but with
// runtime layer/expert/slot counts and an injectable victim policy):
//   * current top-k experts are demanded and pinned for the compute step;
//   * next-step predicted experts are prefetched on the copy stream;
//   * prefetch never evicts a slot in current ∪ predicted;
//   * demand may evict a predicted non-current slot only when no outside
//     victim exists (and counts evicted_next);
//   * LRU (last_used_step, slot index tie-break) is the default victim policy;
//   * a demanded expert that cannot get a slot is reported as skipped and its
//     slot_map entry is -1, matching the W1 kernel "absent -> skip k" contract.
//
// Device slot_map[n_experts] is double-buffered per layer (async H2D); token
// routing arrays token_experts/token_weights are per-layer device buffers
// filled from host or directly D2D from W3 router output.  The cache never
// calls gpu_moe_grouped itself; buildMoeArgs() fills GpuMoeGroupedArgs for W5.
//
// Copy backend: GpuHandle* (real gpu.hpp) or nullptr (mock host-memory backend
// for CPU tests); a shared ICopyBackend* may be injected.
#pragma once

#include "gpu/gpu.hpp"
#include "session/kv_page_store.hpp"
#include "session/vram_lease.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace si {

struct ExpertCacheConfig {
    // Trunk MoE layer indices (resolved_has_moe == true) plus optional MTP
    // layer.  Each entry gets independent pools and a slot_map.
    std::vector<int> layer_ids;
    int num_experts = 0;
    int top_k = 0;
    int hidden = 0;
    int expert_ff = 0;
    // GGUF quant type numeric (si::GgufType) for gate/up.  down_w_type allows
    // real mixed-quant experts such as Q4_K gate/up + Q5_K down.  Zero means
    // use w_type for the down projection.
    int w_type = 0;
    int down_w_type = 0;
    // Optional exact per-layer quant types, indexed by layer id.
    std::vector<int> gate_types_by_layer;
    std::vector<int> down_types_by_layer;
    int slots_per_layer = 0;
    // Device token-routing capacity in tokens (arrays hold capacity*top_k).
    // 0 -> top_k * 8.
    int assignment_capacity_tokens = 0;
    // Demand may evict a next-predicted non-current slot when no other victim.
    bool allow_evict_next_predicted = true;

    // ---- W9-09 prefill throttling / W9-admission policy --------------------
    // All knobs default to the legacy behavior (no phase gating, unlimited
    // speculative prefetch).  They are read from SI_W5_EXPERT_* env vars in the
    // constructors so ops/GPU sweeps can tune them without touching the A-line
    // qwen4_moe.cpp call site; the production integration should drive phase
    // explicitly via setPrefillMode() (see coordination note in the W9 report).
    //
    // Leading token-forwards treated as prefill when the caller does not drive
    // setPrefillMode().  0 disables automatic phase inference.  Env:
    // SI_W5_EXPERT_PREFILL_STEPS.
    int prefill_steps = 0;
    // Per-plan speculative-prefetch load cap while in prefill mode.
    //   0 = unlimited (legacy); -1 = issue NO prefetches during prefill;
    //   N>0 = at most N prefetch loads per layer plan in prefill mode.
    // Env: SI_W5_EXPERT_PREFILL_MAX.
    int prefill_max_prefetch_per_plan = 0;
    // Same per-plan cap for decode mode (0 = unlimited).
    // Env: SI_W5_EXPERT_DECODE_MAX.
    int decode_max_prefetch_per_plan = 0;
    // Slot-reserve watermark: when free slots in a layer pool are <= this,
    // speculative prefetch is skipped (demand loads still proceed and may
    // evict).  0 disables.  Env: SI_W5_EXPERT_PREFETCH_MIN_FREE.
    int prefetch_min_free_slots = 0;
    // W9-02: deduplicate the global VramBroker poll() sweep to once per
    // forward (per-layer poll(layer) otherwise sweeps the whole broker 40
    // times/forward).  Default false keeps the legacy call frequency.
    // Env: SI_W5_EXPERT_POLL_DEDUP=1.
    bool poll_dedup_global = false;
    // W9-B/A2 (stage-3 true-async prerequisite): when true, demand-miss H2D
    // copies are issued async and the compute stream waits via
    // eventWaitCompute; issueExpertLoad never host-blocks on the three matrix
    // events.  The slot stays Loading with pins=1 until endStep()/
    // drainDemandLoads() finalizes it after the compute fence.  Default false
    // preserves the legacy synchronous demand path byte-for-byte.
    // Env: SI_W5_EXPERT_ASYNC_DEMAND=1 (accepts 1/t/T/o/O).
    bool async_demand_loads = false;
    // Pre-page-lock each layer's host expert weight ranges with hipHostRegister
    // in setHostSource() so demand/prefetch H2D from mmap'd GGUF pages runs at
    // true async DMA speed instead of driver-blocking pageable staging.
    // Env: SI_W5_EXPERT_PIN_HOST=0 to disable (default on).
    bool pin_host_sources = true;
};

// Host-side read-only expert tier for one layer.  Each matrix is a contiguous
// array of num_experts expert slices; expert e starts at base + e*stride.
// Strides of 0 mean the computed quantized slot stride.
struct ExpertHostSource {
    const uint8_t * gate = nullptr;
    const uint8_t * up = nullptr;
    const uint8_t * down = nullptr;
    size_t gate_stride = 0;
    size_t up_stride = 0;
    size_t down_stride = 0;
    // Per-layer GGUF quant types.  Real Qwen4 shards vary by layer:
    // Q4_K/Q4_K/Q5_K in early layers and Q5_K/Q5_K/Q6_K later.
    int gate_type = 0;
    int up_type = 0;
    int down_type = 0;

    bool valid() const { return gate && up && down; }
};

enum class ExpertSlotState : uint8_t { Free = 0, Loading = 1, Ready = 2, InUse = 3 };
const char * expertSlotStateStr(ExpertSlotState s);

struct ExpertCopyTask {
    int layer = 0;
    int expert = -1;
    int slot = -1;
    int matrix = 0; // 0 gate, 1 up, 2 down
    size_t bytes = 0;
    uint64_t event = 0;
    bool demand = false;
};

struct LayerExpertPlan {
    int layer = 0;
    std::vector<uint16_t> current;
    std::vector<uint16_t> predicted;
    std::vector<int> current_slots; // parallel to current; -1 = skipped
    std::vector<ExpertCopyTask> tasks;
    std::vector<int> evicted_experts;
    size_t demand_hits = 0;
    size_t demand_loads = 0;
    // Strict lifecycle prefetch hits within this plan: demand admissions served
    // by a resident generation that was loaded through the prefetch path and had
    // not yet been demand-consumed (one-shot per prefetch load).
    size_t prefetch_hits = 0;
    // Actual async prefetch H2D loads issued in this plan (missing resident).
    size_t prefetch_loads = 0;
    // Planning-time prediction hits: a predicted non-current expert was already
    // resident, so no prefetch copy was needed (residency overlap / coverage,
    // NOT a lifecycle prefetch hit).  Distinct from prefetch_hits above.
    size_t prediction_hits = 0;
    size_t evictions = 0;
    size_t evicted_next = 0;
    size_t skipped = 0;
    size_t prefetch_dropped = 0;
    // W9 admission funnel (deduped predicted non-current candidates):
    //   prefetch_candidates == prediction_hits + prefetch_loads
    //                          + prefetch_dropped + prefetch_throttled.
    size_t prefetch_candidates = 0;
    // Candidates that were missing resident but deliberately not loaded by an
    // admission gate (prefill phase cap/skip, per-plan cap, free-slot watermark).
    // Distinct from prefetch_dropped, which means no evictable slot existed.
    size_t prefetch_throttled = 0;
    uint64_t slot_map_event = 0; // last flush event (0 if not flushed)
};

// Victim policy extension point for the predictor / custom replacement.
struct VictimCandidate {
    int slot = -1;
    int expert = -1;
    uint64_t last_used_step = 0;
    bool predicted = false;
    bool pinned = false;
};
// Return a slot index from candidates, or -1 to refuse eviction.
using ExpertVictimPolicy =
    std::function<int(const std::vector<VictimCandidate> & candidates, bool demand,
                      const std::vector<uint16_t> & current,
                      const std::vector<uint16_t> & predicted)>;

// Prefetch accounting semantics (W7-Predictor closure, 2026-12-28):
//   * prediction_hits — prefetch-planning outcome: a predicted expert outside
//     the current working set was already resident, so no H2D was issued.  This
//     is "prediction/residency overlap" and can be large even when
//     prefetch_loads == 0 (the predicted set is covered by the resident pool).
//   * prefetch_loads  — prefetch-planning outcome: a predicted non-current
//     expert was missing and a real asynchronous prefetch H2D was issued.
//   * prefetch_dropped— predicted but missing and no evictable slot.
//     Planning funnel identity (deduped predicted candidates outside current):
//       prediction_hits + prefetch_loads + prefetch_dropped == candidates.
//   * prefetch_hits   — STRICT lifecycle yield: a later demand admission found
//     a resident slot whose current generation was loaded by the prefetch
//     path (ESlot::demand == false) and had not been demand-consumed yet.  It
//     is a subset of demand_hits, is counted at most once per prefetch load,
//     and therefore always satisfies prefetch_hits <= prefetch_loads.  A
//     prefetch load evicted before demand never counts as a hit.
struct ExpertLayerStats {
    uint64_t demand_hits = 0, demand_loads = 0;
    uint64_t prefetch_hits = 0, prefetch_loads = 0;
    uint64_t prediction_hits = 0;
    uint64_t evictions = 0, evicted_next = 0, skipped = 0, prefetch_dropped = 0;
    uint64_t prefetch_candidates = 0, prefetch_throttled = 0;
    uint64_t throttled_prefill = 0, throttled_cap = 0, throttled_watermark = 0;
    // Expert-tier H2D bytes tagged by the phase in which the load was issued.
    uint64_t h2d_bytes_prefill = 0, h2d_bytes_decode = 0;
    uint64_t h2d_bytes = 0;
    uint64_t slot_map_uploads = 0;
    uint64_t assignment_uploads = 0;
    // W9-B/A2 async demand lifecycle (zero when async_demand_loads=false).
    uint64_t demand_async_loads = 0;       // demand-miss slots issued async
    uint64_t demand_async_wait_events = 0; // matrix event waits armed on compute stream
    uint64_t demand_async_finalized = 0;  // slots finalized by endStep/drainDemandLoads
    uint64_t demand_miss_wait_slots = 0;  // finalize-time host drains (not ready yet)
    uint64_t demand_miss_wait_ns = 0;     // host nanoseconds spent in those drains
    // D shallow-infra-async/v1 milestone counters (whole-run cumulative).
    uint64_t demand_blocking_loads = 0;    // legacy synchronous demand issues
    uint64_t demand_blocking_syncs = 0;    // eventSync calls inside those issues
    uint64_t demand_blocking_wait_ns = 0;  // timed issue eventSync+poll wait
    uint64_t demand_pin_drain_syncs = 0;   // planLayer Loading-pin drain eventSync calls
    uint64_t demand_pin_drain_wait_ns = 0;
    uint64_t demand_wait_ns_max = 0;       // max single demand host wait (issue/finalize)
    uint64_t demand_steady_blocking = 0;   // blocking demand ops after warmup forwards
    uint64_t demand_steady_wait_ns = 0;
    // Legacy synchronous eviction-drain counters (pre-stage-3).  The
    // deferred-generation path below never increments them; they are kept in
    // the async/v1 schema so old gate dashboards stay valid (always zero).
    uint64_t evict_host_drained = 0;       // evictSlot invocations that host-drained
    uint64_t evict_host_drain_syncs = 0;
    uint64_t evict_host_drain_polls = 0;
    uint64_t evict_host_drain_ns = 0;
    // Stage 3 ASYNC-002: evictions retired without a host drain.  The three
    // slot leases are retained for the slot lifetime; a compute marker is
    // enqueued on the copy stream (eventWaitCopy) to order the replacement
    // H2D after prior compute reads.
    uint64_t evict_async_markers = 0;
    uint64_t slotmap_drain_syncs = 0;      // legacy busy map-event sync in flushSlotMapAsync
    size_t resident = 0;
    size_t slots_free = 0, slots_loading = 0, slots_ready = 0, slots_in_use = 0;
};

// Host-side checkpoint of the residency/placement state (not the expert weight
// bytes).  Used by cross-request prefix reuse to restore the exact Mode A
// residency/EMA trajectory before continuing prefill from a cached token
// prefix.  Restore reloads resident expert slices from the registered host
// source, so the checkpoint itself is small (per-slot metadata + EMA).
struct ExpertSlotSnapshot {
    int expert = -1;
    uint8_t state = 0;          // ExpertSlotState
    uint32_t pins = 0;
    uint64_t generation = 0;
    uint64_t last_used_step = 0;
    uint8_t demand = 0;
};

struct ExpertLayerCheckpoint {
    int layer = 0;
    std::vector<ExpertSlotSnapshot> slots;
    bool ma_initialized = false;
    bool ema_seeded = false;
    float alpha = 0.0f;
    float beta = 0.0f;
    int loads_per_layer = 0;
    int d2h_every = 0;
    uint64_t prob_tick = 0;
    uint64_t next_ring_seq = 1;
    uint64_t steps = 0;
    uint64_t h2d_loads = 0;
    uint64_t evictions = 0;
    uint64_t d2h_skips = 0;
    std::vector<float> ema;
};

struct ExpertCacheCheckpoint {
    uint64_t step = 0;
    uint64_t forward_boundaries = 0;
    uint8_t prefill_mode = 0;
    uint8_t phase_explicit = 0;
    uint8_t global_poll_done = 0;
    std::vector<ExpertLayerCheckpoint> layers;
};

class ExpertCache {
public:
    // gpu == nullptr -> mock host-memory backend.  vram == nullptr -> mock
    // mode (slabs from ICopyBackend); otherwise gate/up/down pools and map /
    // assignment buffers are VramManager leases from w4_expert_* /
    // w4_control pools.
    ExpertCache(ExpertCacheConfig cfg, GpuHandle * gpu = nullptr,
                mem::VramManager * vram = nullptr);
    ExpertCache(ExpertCacheConfig cfg, std::shared_ptr<ICopyBackend> backend,
                mem::VramManager * vram = nullptr);
    ~ExpertCache();

    ExpertCache(const ExpertCache &) = delete;
    ExpertCache & operator=(const ExpertCache &) = delete;

    const ExpertCacheConfig & config() const { return cfg_; }
    ICopyBackend & backend() { return *be_; }
    const std::vector<int> & layerIds() const { return cfg_.layer_ids; }
    bool hasLayer(int layer) const;

    // Quantized slot strides (bytes) for the three matrices.
    size_t gateUpStride() const { return gate_up_stride_; }
    size_t downStride() const { return down_stride_; }
    size_t slotBytesTotal() const { return 2 * gate_up_stride_ + down_stride_; }

    // Host tier registration (required before any load).
    void setHostSource(int layer, ExpertHostSource src);
    bool hasHostSource(int layer) const;
    // Number of page-aligned host ranges page-locked via hostRegister() for
    // this layer (diagnostics/tests; unregistered ranges stay pageable).
    size_t pinnedHostRangeCount(int layer) const {
        const LayerPool * p = pool(layer);
        return p ? p->pin_ranges.size() : 0;
    }

    // Replace the default protection + LRU victim policy.
    void setVictimPolicy(ExpertVictimPolicy policy);

    // Plan and execute admission for one layer.  `predicted` may be null.
    // Demand copies are waited on before return; prefetch copies are async.
    LayerExpertPlan planLayer(int layer, const std::vector<uint16_t> & current,
                              const std::vector<uint16_t> * predicted = nullptr);

    // Promote Loading -> Ready for completed copies.  layer < 0 = all layers.
    // NOTE (W9-02): poll(layer) also performs one global VramBroker sweep for
    // backward compatibility; the A-line per-layer loop calls this 40x/forward.
    // Prefer pollGlobal() once per token (see coordination note).
    bool poll(int layer = -1);
    // W9-02: one global broker sweep + Loading->Ready scan across EVERY layer.
    // Token-boundary replacement for the 40x poll(il) global sweep; returns the
    // number of slots transitioned to Ready (0 when nothing was ready).
    size_t pollGlobal();
    // W9-09: explicit prefill/decode phase signal.  Safe to call once per
    // token at the token boundary (A-line integration point):
    //   cache->setPrefillMode(pos < prompt_len);
    // Once called, automatic prefill_steps inference is disabled.  The phase
    // only gates speculative prefetch admission; demand loads are unaffected,
    // so toggling it can never change numerical results.
    void setPrefillMode(bool is_prefill);
    bool prefillMode() const { return prefill_mode_; }
    // W9-09 alternative for callers that only know token boundaries: advance
    // the forward epoch and set the phase of the new forward explicitly.
    void noteForwardBoundary(bool is_prefill);
    // Enqueue compute-stream waits for in-flight copies of a layer (non-blocking
    // host call); W5 invokes this before gpu_moe_grouped.
    uint64_t waitForCompute(int layer);
    // Release InUse pins at the token boundary (InUse -> Ready).  Also
    // finalizes step-owned async-demand slots (see drainDemandLoads).
    void endStep();
    // True when SI_W5_EXPERT_ASYNC_DEMAND async-demand finalization is active
    // (drainDemandLoads requires a compute-drained endStep boundary).
    bool asyncDemandLoads() const { return cfg_.async_demand_loads; }
    // W9-B/A2: explicit token-boundary finalization for async-demand slots.
    // Drains (fail-closed; eventSync only if still in flight), releases copy
    // events, batch-advances the VramBroker, performs activate/deactivate
    // lease bookkeeping and clears pins.  Call AFTER the compute-stream fence
    // when the caller's pipeline replaces endStep().  layer<0 = all layers.
    // Idempotent; returns the number of slots finalized by this call.
    size_t drainDemandLoads(int layer = -1);

    // ---- device slot_map double buffer ----
    uint64_t flushSlotMapAsync(int layer);
    // Non-uploading fast path: when map_host already equals the content queued
    // into the currently active device buffer (and compute stream was already
    // ordered behind that upload), returns its live event handle (or 0) without
    // uploading or flipping map_active.  Otherwise delegates to flushSlotMapAsync.
    uint64_t flushSlotMapIfUnchanged(int layer);
    // W9-B/A1: fenced variant.  Before overwriting the non-active double
    // buffer, orders the copy stream behind consumer_compute_event (a
    // compute-stream marker recorded after the kernel that last consumed that
    // target buffer); a zero marker falls back to the legacy host drain.
    uint64_t flushSlotMapAsyncFenced(int layer, uint64_t consumer_compute_event);
    const int32_t * slotMapDevice(int layer) const;
    uint64_t slotMapEvent(int layer) const;
    // Active double-buffer index (0/1) and the live upload event of a specific
    // buffer (0 when none).  Used by A-line generation/fence bookkeeping.
    int slotMapActive(int layer) const;
    uint64_t slotMapBufferEvent(int layer, int buffer) const;
    bool pollSlotMap(int layer);
    const std::vector<int32_t> & slotMapHost(int layer) const;

    // ---- Mode A: resident-only masked top-k pool (SI_W5_MODE_A) ----
    bool modeAEnabled();
    // Non-blocking pool step: polls finished prefetch H2Ds into Ready, harvests
    // finished async router-prob D2H ring entries (FIFO, never eventSync),
    // enqueues a new async D2H ordered after compute stream, issues bounded
    // EMA-guided H2D admissions into Free or low-score Ready slots (with
    // computeMarker/eventWaitCopy overwrite protection), and rebuilds map_host
    // to expose ONLY Ready slots.  Returns mapped Ready count via out param.
    bool stepModeAPool(int layer, const float * probs_dev,
                       int * ready_count_out = nullptr);
    // Host-aggregate variant for chunked prefill: the caller has already
    // computed the previous window's router-prob aggregate on the host
    // (host_prob_agg may be null before the EMA is seeded).  Skips the
    // per-step async D2H ring entirely and applies host_prob_agg to the EMA
    // with the exact same update as the ring harvest.
    bool stepModeAPoolHost(int layer, const float * host_prob_agg,
                           int * ready_count_out = nullptr);
    // Apply a host router-prob aggregate to the layer's Mode A EMA directly
    // (used to flush the trailing precomputed window aggregate at the
    // batched->canonical transition).  No-op for null.
    void applyModeAProbAggregate(int layer, const float * host_prob_agg);
    // Blocking drain of in-flight Mode A prefetch loads for one layer:
    // waits each Loading slot's copy events and promotes them to Ready.
    // Callers that defer compute past a canonical sub-window boundary use
    // this to keep the next stepModeAPool's Ready set/trajectory identical.
    void waitModeAPrefetch(int layer);
    // Optimistic non-blocking promotion for batched prefill: arms each
    // Loading slot's H2D events as compute-stream waits (no host block) and
    // publishes the slots Ready so the next step's Ready map matches the
    // canonical poll.  Lease completion + event release are reaped later once
    // the events are ready (or synchronously before an eviction reuses it).
    void promoteModeALoadingAsync(int layer);
    // Optional pre-eviction hook invoked on the host immediately before a
    // Mode A admission commits an eviction of victim_expert out of victim_slot
    // and before the compute-marker overwrite fence is recorded.  A caller
    // that defers work reading that slot can enqueue it on the compute stream
    // here; the existing fence then orders the replacement H2D behind it.
    // Empty by default (no behavior change).
    using ModeAPreEvictHook =
        std::function<void(int layer, int victim_expert, int victim_slot)>;
    void setModeAPreEvictHook(ModeAPreEvictHook hook) {
        mode_a_pre_evict_hook_ = hook;
    }
    std::string modeAStatsJson();

    // ---- token routing assignments (n_tokens x top_k) ----
    // Host arrays are uploaded async; device arrays are D2D-copied from W3
    // router output (same layout).  weights are caller-normalized.
    bool setAssignmentsHost(int layer, int n_tokens, const int32_t * experts,
                            const float * weights);
    bool setAssignmentsDevice(int layer, int n_tokens,
                              const int32_t * experts_dev, const float * weights_dev);
    // Fill the W1 grouped-MoE argument struct (pointers/strides/dims).
    void buildMoeArgs(int layer, int n_tokens, const float * x_dev, float * out_dev,
                      GpuMoeGroupedArgs & out) const;
    const int32_t * tokenExpertsDevice(int layer) const;
    const float * tokenWeightsDevice(int layer) const;
    uint64_t assignmentEvent(int layer) const;

    // ---- introspection ----
    ExpertSlotState slotState(int layer, int slot) const;
    int residentExpert(int layer, int slot) const; // -1 if empty
    int slotOfExpert(int layer, int expert) const; // -1 if absent
    // VramManager generation of the gate lease backing a slot (0 in mock
    // mode).  Since stage-3 deferred eviction retains the lease for the
    // slot's lifetime, this is stable across evict+reload; use
    // slotContentGeneration() for the per-admission content generation that
    // stale slot_map detection keys on (expert_id + generation).
    uint64_t slotLeaseGeneration(int layer, int slot) const;
    // Monotonic cache-slot content generation, bumped on every admission and
    // evict+reload into the slot (identical in mock and VRAM modes).
    uint64_t slotContentGeneration(int layer, int slot) const;
    uint64_t slotLeaseId(int layer, int slot, int matrix = 0) const;
    bool vramMode() const { return broker_.vram(); }
    // Deterministic restart: drain in-flight copies, recycle every expert slot
    // lease/event and reset Mode A residency/EMA/map state so a new generation
    // starts from the same cold cache state as a fresh process.
    void resetForNewGeneration();
    // Cross-request prefix checkpoints.  Capture returns false when a slot is
    // mid-load (not a quiescent chunk boundary) so the caller can skip caching
    // that position.  Restore resets residency and synchronously reloads the
    // snapshot's resident expert slices from host, then restores Mode A EMA /
    // map state so subsequent prefill reproduces the full-prefill trajectory.
    bool captureCheckpoint(ExpertCacheCheckpoint & out);
    bool restoreCheckpoint(const ExpertCacheCheckpoint & in);
    ExpertLayerStats layerStats(int layer) const;
    struct GlobalStats {
        uint64_t demand_hits = 0, demand_loads = 0;
        uint64_t prefetch_hits = 0, prefetch_loads = 0;
        uint64_t prediction_hits = 0; // see ExpertLayerStats semantics above
        uint64_t evictions = 0, evicted_next = 0, skipped = 0;
        uint64_t prefetch_dropped = 0, h2d_bytes = 0;
        uint64_t slot_map_uploads = 0, assignment_uploads = 0;
        uint64_t device_bytes = 0;
        // W9 admission funnel + phase-tagged H2D.
        uint64_t prefetch_candidates = 0, prefetch_throttled = 0;
        uint64_t throttled_prefill = 0, throttled_cap = 0, throttled_watermark = 0;
        uint64_t h2d_bytes_prefill = 0, h2d_bytes_decode = 0;
        uint64_t prefill_plans = 0, decode_plans = 0;
        // W9-02 global poll instrumentation (CPU sweep cost quantification).
        uint64_t layer_poll_calls = 0, poll_all_calls = 0;
        uint64_t global_poll_calls = 0, global_poll_ns = 0;
        uint64_t forward_boundaries = 0;
        bool prefill_mode = false;
        bool poll_dedup_global = false;
        // W9-B/A2 async demand lifecycle.
        uint64_t demand_async_loads = 0;
        uint64_t demand_async_wait_events = 0;
        uint64_t demand_async_finalized = 0;
        uint64_t demand_miss_wait_slots = 0;
        uint64_t demand_miss_wait_ns = 0;
        // D shallow-infra-async/v1 milestone aggregates.
        uint64_t demand_blocking_loads = 0;
        uint64_t demand_blocking_syncs = 0;
        uint64_t demand_blocking_wait_ns = 0;
        uint64_t demand_pin_drain_syncs = 0;
        uint64_t demand_pin_drain_wait_ns = 0;
        uint64_t demand_wait_ns_max = 0;
        uint64_t demand_steady_blocking = 0;
        uint64_t demand_steady_wait_ns = 0;
        uint64_t evict_host_drained = 0;
        uint64_t evict_host_drain_syncs = 0;
        uint64_t evict_host_drain_polls = 0;
        uint64_t evict_host_drain_ns = 0;
        uint64_t evict_async_markers = 0;
        uint64_t slotmap_drain_syncs = 0;
        uint64_t batch_poll_calls = 0; // token-boundary drainDemandLoads sweeps
    };
    GlobalStats globalStats() const;

private:
    struct ESlot {
        int expert = -1;
        ExpertSlotState state = ExpertSlotState::Free;
        uint32_t pins = 0;
        uint64_t generation = 0;
        uint64_t last_used_step = 0;
        // Load-origin provenance for the current resident generation:
        // false = issued by the prefetch path (issueExpertLoad demand=false),
        // true  = issued by the demand path OR admitted by a resident demand
        // hit (planLayer flips it to true after counting a strict prefetch_hit).
        // Read by the demand resident-hit branch to classify prefetch_hits.
        bool demand = false;
        std::vector<uint64_t> events; // one per matrix copy
        uint64_t lease_gate = 0;      // VramManager leases per matrix
        uint64_t lease_up = 0;
        uint64_t lease_down = 0;
        // W9-B/A2: demand load issued async (step-owned until endStep/drain).
        bool demand_async = false;
        // True once the lease activate/deactivate bookkeeping ran at finalize.
        bool demand_activated = false;
        // True once waitForCompute armed the compute-stream dependency for
        // this slot's events (avoids double-counting the idempotent re-arm).
        bool compute_wait_armed = false;
    };
    struct ModeAState {
        bool initialized = false;
        bool ema_seeded = false;
        float alpha = 0.25f;
        float beta = 3.0f;
        int loads_per_layer = 3;
        int d2h_every = 2;
        uint64_t prob_tick = 0;
        std::vector<float> ema;
        std::vector<uint8_t> res_flag;
        LayerExpertPlan plan_sink;
        static constexpr int kRingSlots = 4;
        void * d2h_pin = nullptr;
        bool d2h_pin_owned = false;
        uint64_t ring_ev[kRingSlots] = {0, 0, 0, 0};
        uint64_t ring_seq[kRingSlots] = {0, 0, 0, 0};
        uint64_t next_ring_seq = 1;
        uint64_t steps = 0;
        uint64_t h2d_loads = 0;
        uint64_t evictions = 0;
        uint64_t d2h_skips = 0;
        double ready_sum = 0.0;
        double ms_poll=0, ms_harv=0, ms_d2h=0, ms_adm=0, ms_map=0, ms_issue=0;
    };

    struct LayerPool {
        int layer = 0;
        std::vector<ESlot> slots;
        std::unordered_map<int, int> resident; // expert -> slot
        void * gate_dev = nullptr;
        void * up_dev = nullptr;
        void * down_dev = nullptr;
        int gate_pool = -1, up_pool = -1, down_pool = -1;
        ExpertHostSource host;
        std::vector<void *> pin_ranges;  // owned page-aligned bases (hipHostRegister'd)
        std::vector<std::pair<int, uint64_t>> pending_prom; // optimistic Ready slots

        int32_t * map_dev[2] = {nullptr, nullptr};
        uint64_t map_lease[2] = {0, 0};
        std::vector<int32_t> map_host;
        void * map_stage_pin[2] = {nullptr, nullptr};
        static constexpr int kSmRingN = 32;
        int32_t * sm_ring_dev = nullptr;
        uint64_t sm_ring_lease = 0;
        void * sm_ring_pin = nullptr;
        size_t sm_ring_stride = 0;
        uint64_t sm_ring_ev[kSmRingN] = {0};
        int sm_ring_idx = 0;
        int sm_cur_idx = -1;
        std::vector<int32_t> sm_ring_last;
        bool sm_ring_valid = false;  // posix_memalign'd registered H2D staging pages
        bool sm_ring_failed = false; // arena alloc failed: do not retry every flush
        // Mapped-host slot_map staging for compute-stream kernel copy uploads.
        void * map_stage_host = nullptr;
        void * map_stage_dev = nullptr;
        uint64_t map_stage_ev = 0;
        size_t map_stage_pin_bytes = 0;
        std::vector<int32_t> map_uploaded[2];
        bool map_uploaded_valid[2] = {false, false};
        int map_active = 0;
        uint64_t map_event[2] = {0, 0};

        int32_t * tok_exp_dev = nullptr;
        float * tok_w_dev = nullptr;
        uint64_t tok_exp_lease = 0;
        uint64_t tok_w_lease = 0;
        int assign_cap_tokens = 0;
        uint64_t assign_event = 0;

        ExpertLayerStats stats;
        ModeAState ma;
    };

    ExpertCacheConfig cfg_;
    size_t gate_up_stride_ = 0;
    size_t down_stride_ = 0;
    std::shared_ptr<ICopyBackend> be_;
    VramLeaseBroker broker_;
    std::unordered_map<int, std::unique_ptr<LayerPool>> pools_;
    uint64_t step_ = 0;
    ExpertVictimPolicy victim_policy_;

    // W9-09 phase / forward-boundary state (main inference thread only).
    bool prefill_mode_ = false;
    bool mode_a_cfg_read_ = false;
    bool mode_a_enabled_ = false;
    bool phase_explicit_ = false; // set by setPrefillMode/noteForwardBoundary
    uint64_t forward_boundaries_ = 0;
    int first_layer_id_ = 0;
    int last_observed_layer_ = -1;
    bool saw_higher_layer_ = false;
    // W9-02 dedup state.
    bool global_poll_done_this_forward_ = false;
    uint64_t layer_poll_calls_ = 0, poll_all_calls_ = 0;
    uint64_t global_poll_calls_ = 0, global_poll_ns_ = 0;
    uint64_t batch_poll_calls_ = 0; // drainDemandLoads token-boundary sweeps
    uint64_t prefill_plans_ = 0, decode_plans_ = 0;
    ModeAPreEvictHook mode_a_pre_evict_hook_;
    // D async/v1 warmup window: the first kWarmupForwards forwards fill the
    // slot pool (5 prefill forwards in the canonical prompt); blocking demand
    // ops after that are classified steady-state.  Heuristic, documented in
    // W9B report; phase-explicit tagging replaces it once A wires setPrefillMode.
    static constexpr uint64_t kWarmupForwards = 5;
    bool inSteadyState() const { return forward_boundaries_ >= kWarmupForwards; }
    // Record one demand-path host wait (issue sync or finalize drain): total,
    // max and steady-state split.
    static void recordDemandWait(ExpertLayerStats & s, uint64_t ns, bool steady);

    LayerPool * pool(int layer);
    const LayerPool * pool(int layer) const;
    void initPool(LayerPool & p);
    int findFreeSlot(const LayerPool & p) const;
    int countFreeSlots(const LayerPool & p) const;
    int chooseVictim(LayerPool & p, const std::vector<uint16_t> & current,
                      const std::vector<uint16_t> & predicted, bool demand);
    void issueExpertLoad(LayerPool & p, int expert, int slot, bool demand,
                         LayerExpertPlan & plan);
    void completeSlot(LayerPool & p, ESlot & s);
    void cleanupModeA(LayerPool & p);
    // Complete the three matrix leases' pending LOADING tickets targetedly
    // (events must still be live/ready).  O(log N) per lease instead of a
    // whole-ledger broker sweep.
    void completeSlotLeases(ESlot & s);
    void ensureAssignmentCapacity(LayerPool & p, int n_tokens);
    // W9-09: shared layer-call observer for poll()/planLayer() wrap detection.
    void observeLayerCall(int layer);
    void onForwardWrap();
    void applyEnvPolicy();
    size_t pollPoolSlots(LayerPool & p);
    void reapPromotedModeA(LayerPool & p);
    bool stepModeAPoolImpl(int layer, const float * probs_dev,
                           const float * host_prob_agg,
                           int * ready_count_out);
    static void applyModeAProbEMA(ModeAState & m, const float * hp);
    static std::vector<uint16_t> dedup(const std::vector<uint16_t> & in);
};

} // namespace si
