// Qwen4 unified device-graph integration surface.
//
// Graph execution is a second execution mode beside the host-driven eager
// path: the engine owns capture/replay/patch (engine/gpu/gpu_graph.*), the
// backend owns HIP graph primitives and kernel argument annotations, and this
// module only builds the per-model capture plan and its fixed device buffers.
// Both the decode layer and the MTP verify layer go through the same machinery.
#pragma once

#include "core/qwen4_impl.hpp"
#include "mtp/qwen4_mtp_verify_internal.hpp"

#include <cstdint>
#include <vector>

namespace si {

// True while a graph capture body is executing on this thread.  Existing
// model forward functions consult this to skip host-only state mutations and
// dynamic-buffer switches that the graph planner performs outside the graph.
bool qwen4_graph_body_active();

// Fixed plan buffers visible to the capture body (valid only while a capture
// body is running; return nullptr outside).
const int32_t * qwen4_graph_body_map(int il);
const int32_t * qwen4_graph_body_tok_exp(int il);
const float * qwen4_graph_body_tok_w(int il);
const float * qwen4_graph_body_probs(int il);
const int32_t * qwen4_graph_body_bt(int il);
const W4SplitKvView * qwen4_graph_body_kv(int il);

// Decode: returns true when the token ran through graph replay and logits were
// produced; returns false before any state mutation when the token is not
// eligible or capture failed, so the caller can run the eager forward path.
bool qwen4_graph_decode_forward(Qwen4Engine::Impl & e, int token_id);

// MTP verify: returns true when the whole verify call ran through the graph
// (early-stop small-M production path).  Returns false before mutation when
// unsupported/capture failed; post-capture failures throw.
bool qwen4_graph_try_verify(
    Qwen4Engine::Impl & e, const MtpVerifyBatchDesc & batch, int pos0,
    std::vector<int> & out_ids, std::vector<float> * out_last_logits,
    std::vector<std::vector<float>> * out_residuals, bool update_mode_a_pool,
    const std::vector<int> * expected_drafts);

// Invalidate all graphs and per-token graph bookkeeping (reset/session reuse).
void qwen4_graph_reset(Qwen4Engine::Impl & e);

// Destroy graphs, free fixed buffers and delete the graph state (destructor).
void qwen4_graph_shutdown(Qwen4Engine::Impl & e);

}  // namespace si
