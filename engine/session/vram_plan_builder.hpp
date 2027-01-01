// Shallow Infra W4 — VramBudgetPlan derivation for the unified VramManager.
//
// Given a runtime ModelSpec (configs/*.json), the session cap and a few budget
// knobs, buildVramBudgetPlan() emits the exact VramPoolSpec list consumed by
// VramManager::init() and the named-pool lease lookups in PageManager /
// ExpertCache / SessionManager.  All geometry (page bytes, GDN state, indexer
// cache, expert strides, MTP buffers) is derived from the spec via
// buildModelLayout(); the planning envelope is derived at runtime from the
// live hipMemGetInfo free/total query with a measured MI50 headroom ratio
// (see planningUsableBytes); the measured MI50 16GB ceiling is only a
// fallback when the backend cannot report total bytes.  No Qwen4
// layer/hidden/expert constants are hard-coded.
//
// The builder is pure CPU and never allocates device memory; W5 calls it once
// at startup, passes the result to VramManager::init(), and hands the same
// VramManager* to every module.
#pragma once

#include "shallow_infra/memory/vram_manager.hpp"
#include "session/session_state.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace si {

namespace mem = ::si::memory;

constexpr size_t kMiB = 1024ULL * 1024ULL;
constexpr size_t kGiB = 1024ULL * kMiB;

struct VramPlanParams {
    // 0 -> planningUsableBytes(0, 0) measured fallback envelope.
    size_t usable_bytes = 0;
    // Reserved inside usable_bytes for driver/context and fragmentation.
    size_t reserve_bytes = 512ULL * kMiB;

    // Static model weights (GGUF bytes resident on HBM); 0 = not planned here
    // (W5 fills from weight metadata before building the final plan).
    size_t static_weights_bytes = 0;

    int max_sessions = 8;
    int max_positions = 0;          // 0 -> spec.max_seq

    // Per-session FixedSlot capacities; 0 -> max_sessions.
    int gdn_slots = 0;
    int indexer_slots = 0;
    int ple_slots = 0;
    int mtp_slots = 0;

    // KV pool sizing.  kv_pages_per_layer > 0 pins the slot count; otherwise
    // kv_budget_bytes (0 -> auto split with the expert pool) derives it.
    int kv_pages_per_layer = 0;
    size_t kv_budget_bytes = 0;

    // Expert pool sizing.  expert_slots_per_layer > 0 pins slots per MoE layer
    // (must be >= spec.moe.top_k); otherwise expert_pool_budget_bytes
    // (0 -> auto: 45% of the remainder after fixed pools, capped at 8 GiB).
    int expert_slots_per_layer = 0;
    size_t expert_pool_budget_bytes = 0;
    // GGUF type used for expert stride math; 0 -> spec.quant.weight_type.
    // tiny-synth ships Q4_K (12) with non-256-aligned dims, so CPU tests pass
    // Q8_0 (8) explicitly.
    int expert_w_type = 0;
    // Optional separate GGUF type for the down projection.  Real Qwen4 shards
    // use Q4_K gate/up and Q5_K down; 0 means use expert_w_type for all three.
    int expert_down_w_type = 0;
    // Optional per-layer actual GGUF types, indexed by trunk layer id.  When
    // present, pool geometry is exact per layer instead of worst-case global.
    std::vector<int> expert_gate_types_by_layer;
    std::vector<int> expert_down_types_by_layer;

    // MTP draft block private pools (always resident when planned): routed
    // expert gate/up/down FixedSlot pools, the private KV PageManager pool,
    // and the private scratch/QSA-temp Arena.  Types 0 -> fall back to the
    // trunk expert quant types; slots 0 -> spec.moe.n_experts (full resident).
    int mtp_expert_gate_type = 0;
    int mtp_expert_down_type = 0;
    int mtp_expert_slots = 0;
    size_t mtp_scratch_bytes = 0;   // 0 -> auto estimate from geometry

    // Shared control / workspace / staging Arenas.
    size_t control_bytes = 0;       // 0 -> auto estimate
    size_t workspace_bytes = 256ULL * kMiB;
    size_t staging_bytes = 64ULL * kMiB;
    bool include_workspace = true;
    bool include_staging = true;

    // MTP tentative shadow Arena.  0 -> max_sessions * bytesPerSessionDevice()
    // (full mutable-state shadow per open transaction); set to a smaller
    // value only when W5 has a double-buffer optimization.
    size_t mtp_tentative_bytes = 0;
    bool include_mtp_tentative = true;
};

struct VramExpertLayerGeom {
    int layer = -1;
    size_t gate_up_slot_bytes = 0;  // type_row_bytes(wt, hidden) * expert_ff
    size_t down_slot_bytes = 0;     // type_row_bytes(wt, expert_ff) * hidden
    size_t expert_slot_total_bytes = 0; // gate + up + down for one expert
    int slots = 0;
};

struct VramPlanResult {
    mem::BudgetPlan plan;
    // Descriptive StateLayout mirror of plan.pools.  Entries intentionally use
    // layer=0 because the pool names already carry the layer index, so
    // StateLayout::to_pool_specs()/init_from_layout() preserve exact names
    // (modules look pools up by the vram_pool::* helpers).  W5 may init via
    // either VramManager::init(plan, backend, err) (recommended, identical
    // names) or init_from_layout(state_layout, ...).
    mem::StateLayout state_layout;
    ModelLayout layout;             // resolved geometry (single source of truth)

    int max_sessions = 0;
    int expert_slots_per_layer = 0;
    int kv_pages_per_layer = 0;
    int gdn_slots = 0;
    int indexer_slots = 0;
    int ple_slots = 0;
    int mtp_slots = 0;
    size_t control_bytes = 0;
    size_t tentative_bytes = 0;
    size_t fixed_non_kv_expert_bytes = 0;
    size_t mtp_expert_bytes = 0;
    size_t mtp_kv_bytes = 0;
    size_t mtp_scratch_bytes = 0;

    std::vector<VramExpertLayerGeom> expert_layers;
    std::vector<std::string> warnings;
};

// Derive the planning envelope from a live hipMemGetInfo query: free bytes
// are the hard upper bound, and when total_bytes is known the ceiling is
// scaled from the SKU total with the calibrated driver/context headroom
// ratio (so 16GB/32GB parts are handled without a fixed byte literal).  When
// total_bytes == 0 (CPU/fake backends) the measured MI50 fallback envelope
// from the .cpp calibration is used.
size_t planningUsableBytes(size_t hip_free_bytes, size_t hip_total_bytes = 0);

// Build the plan.  Returns false (and fills err) when geometry is invalid or
// the pools + reserve exceed usable_bytes; on failure out->plan is cleared.
bool buildVramBudgetPlan(const ModelSpec & spec, const VramPlanParams & params,
                         VramPlanResult * out, std::string * err);

} // namespace si
