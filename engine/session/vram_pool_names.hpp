// Shallow Infra W4 — canonical VramManager pool names shared by the budget
// builder (vram_plan_builder.cpp) and the lease-consuming modules
// (PageManager / ExpertCache / SessionManager).
//
// Naming convention:
//   w4_<purpose>_L<trunk_layer>   per-layer FixedSlot pools
//   w4_<purpose>                   process/session-scoped Arena/FixedSlot
//
// The names are the only coupling between the plan and the modules; W5 must
// build the VramBudgetPlan with buildVramBudgetPlan() before constructing any
// module in VramManager mode.  CPU/mock tests pass VramManager* == nullptr and
// never touch these pools.
#pragma once

#include <string>

namespace si {
namespace vram_pool {

// Shared small control allocations: block tables, expert slot_maps,
// token assignment buffers (Arena, VramPurpose::Custom).
inline const char * kControl() { return "w4_control"; }

// MTP tentative / COW device shadows (Arena, VramPurpose::MtpTentative).
inline const char * kTentative() { return "w4_mtp_tentative"; }

// Expert cache: three contiguous matrices per MoE layer, each a FixedSlot
// pool whose slot_bytes is one expert's matrix stride (bytes).
inline std::string expertGate(int layer) {
    return "w4_expert_gate_L" + std::to_string(layer);
}
inline std::string expertUp(int layer) {
    return "w4_expert_up_L" + std::to_string(layer);
}
inline std::string expertDown(int layer) {
    return "w4_expert_down_L" + std::to_string(layer);
}

// Paged KV: one FixedSlot pool per attention layer; one slot == one KV page.
inline std::string kvPages(int layer) {
    return "w4_kv_L" + std::to_string(layer);
}

// Recurrent (GDN) state+conv history: one FixedSlot pool per recurrent layer,
// one slot per session.
inline std::string gdnState(int layer) {
    return "w4_gdn_L" + std::to_string(layer);
}

// QSA indexer cache (raw tail + pooled keys): one FixedSlot pool per
// attention layer, one slot per session.
inline std::string indexerCache(int layer) {
    return "w4_indexer_L" + std::to_string(layer);
}

// PLE history (FixedSlot, one slot per session).
inline const char * pleHistory() { return "w4_ple"; }

// MTP block private indexer cache / hidden-next + residual history.
inline const char * mtpIndexer() { return "w4_indexer_mtp"; }
inline const char * mtpState() { return "w4_mtp_state"; }
// MTP private scratch arena (fast draft buffers, verify batch scratch, QSA
// device temporaries).  Kept out of the generic compatibility arena so the
// draft's persistent footprint is planned and accounted with its own lease.
inline const char * mtpScratch() { return "w4_mtp_scratch"; }

} // namespace vram_pool
} // namespace si
