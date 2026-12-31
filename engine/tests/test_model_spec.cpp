// Unit test: ModelSpec JSON loader + validator + per-layer resolution.
// Covers the Qwen4 preset (configs/qwen4-35b-a3b.json) and a non-Qwen4
// synthetic preset (configs/tiny-synth.json) to verify the spec is truly
// runtime-configurable and nothing depends on Qwen4 constants.
#include "../model/model_spec.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace si;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

static std::string resolve_config(const std::string & dir, const std::string & name) {
    for (const std::string & p : {dir + "/" + name, "../" + dir + "/" + name, "../../" + dir + "/" + name,
                                  "../../../" + dir + "/" + name, "/home/wpp/shallow-infra/" + dir + "/" + name}) {
        std::ifstream f(p);
        if (f.good()) return p;
    }
    return dir + "/" + name;
}

static void test_qwen4(const std::string & cfg_dir) {
    ModelSpec s;
    std::string err;
    const std::string path = resolve_config(cfg_dir, "qwen4-35b-a3b.json");
    if (!load_model_spec_file(path, s, &err)) {
        std::fprintf(stderr, "FAIL load qwen4 preset %s: %s\n", path.c_str(), err.c_str());
        ++g_fail;
        return;
    }
    CHECK(s.name == "qwen4-35b-a3b");
    CHECK(s.family == "qwen4exp");
    CHECK(s.attention.kv_dtype == 1); // FP16 KV default
    CHECK(s.quant.kv_dtype == 1);
    CHECK(s.n_layers == 40);
    CHECK(s.hidden == 2048);
    CHECK(s.vocab_size == 248320);
    CHECK(s.count_kind(LayerKind::Recurrent) == 30);
    CHECK(s.count_kind(LayerKind::Attention) == 10);
    for (int i = 0; i < s.n_layers; ++i) {
        const bool want_attn = (i % 4 == 3);
        CHECK((s.layers[(size_t)i].kind == LayerKind::Attention) == want_attn);
        if (want_attn) {
            const AttentionSpec a = resolved_attention(s, s.layers[(size_t)i]);
            CHECK(a.indexer);
            CHECK(a.n_heads == 16 && a.n_kv_heads == 2 && a.head_dim == 256);
            CHECK(a.output_gate);
            CHECK(a.group_size() == 8);
            CHECK(a.kv_dim() == 512);
            CHECK(a.q_dim() == 16 * 256 * 2);
            CHECK(a.indexer_heads == 4 && a.indexer_head_dim == 128);
            CHECK(a.indexer_top_k == 2048 && a.compress_ratio == 4 && a.top_pools() == 512);
        } else {
            const RecurrentSpec r = resolved_recurrent(s, s.layers[(size_t)i]);
            CHECK(r.n_v_heads == 32 && r.n_k_heads == 16 && r.head_dim == 128 && r.state_dim == 128);
            CHECK(r.conv_k == 4 && r.group_count == 16);
            CHECK(r.conv_channels() == 2 * 16 * 128 + 32 * 128);
            CHECK(r.ssm_out_dim() == 4096);
        }
        CHECK(resolved_has_moe(s, s.layers[(size_t)i]));
        CHECK(resolved_moe_top_k(s, s.layers[(size_t)i]) == 8);
        CHECK(resolved_expert_ff(s, s.layers[(size_t)i]) == 512);
    }
    CHECK(s.layers[1].has_ple == 1);
    CHECK(s.layers[0].has_ple == 0);
    CHECK(s.rope.dim == 64);
    CHECK(s.hc.count == 4 && s.hc.low_rank == 256);
    CHECK(s.hc_dim() == 8192);
    CHECK(s.moe.n_experts == 256 && s.moe.top_k == 8 && s.moe.expert_ff == 512);
    CHECK(s.moe.shared_expert && s.moe.shared_ffn() == 512);
    CHECK(s.ple.enabled && s.ple.layer == 1 && s.ple.ngram == 3 && s.ple.heads == 16 &&
          s.ple.head_dim == 128 && s.ple.conv_k == 4 && s.ple.eos_id == 248044);
    CHECK(s.ple.emb_dim() == 2048);
    CHECK(s.ple.hist_len() == 9);
    CHECK(s.mtp.enabled && s.mtp.n_blocks == 1 && s.mtp.first_block == 40 && s.mtp.eh_proj_streams == 4);
}

static void test_tiny(const std::string & cfg_dir) {
    ModelSpec s;
    std::string err;
    const std::string path = resolve_config(cfg_dir, "tiny-synth.json");
    if (!load_model_spec_file(path, s, &err)) {
        std::fprintf(stderr, "FAIL load tiny preset %s: %s\n", path.c_str(), err.c_str());
        ++g_fail;
        return;
    }
    // Non-Qwen4 dimensions: nothing here matches the Qwen4 preset.
    CHECK(s.name == "tiny-synth");
    CHECK(s.n_layers == 6 && s.hidden == 192 && s.vocab_size == 1000);
    CHECK(s.count_kind(LayerKind::Recurrent) == 4);
    CHECK(s.count_kind(LayerKind::Attention) == 2);
    CHECK(s.rope.dim == 32 && s.rope.base == 10000.0f);
    CHECK(s.hc.count == 2 && s.hc.low_rank == 16 && s.hc_dim() == 384);
    CHECK(s.moe.n_experts == 12 && s.moe.top_k == 3 && s.moe.expert_ff == 96);
    CHECK(!s.moe.shared_expert && !s.ple.enabled);
    CHECK(s.mtp.enabled && s.mtp.first_block == 6 && s.mtp.eh_proj_streams == 2);
    // Default attention shape.
    CHECK(s.attention.n_heads == 6 && s.attention.n_kv_heads == 2 && s.attention.head_dim == 64);
    CHECK(!s.attention.output_gate);
    CHECK(s.attention.indexer && s.attention.indexer_heads == 2 && s.attention.indexer_head_dim == 48);
    CHECK(s.attention.indexer_top_k == 48 && s.attention.compress_ratio == 3 && s.attention.top_pools() == 16);
    CHECK(s.attention.page_tokens == 8);
    // Per-layer overrides.
    CHECK(resolved_indexer(s, s.layers[2]) == false);           // dense attention layer
    CHECK(resolved_indexer(s, s.layers[4]) == true);            // indexer enabled
    CHECK(resolved_attention(s, s.layers[4]).n_kv_heads == 1);  // per-layer GQA override
    CHECK(resolved_attention(s, s.layers[4]).group_size() == 6);
    CHECK(resolved_attention(s, s.layers[3]).n_kv_heads == 2);        // other layers keep the model default
    CHECK(!resolved_has_moe(s, s.layers[5]));                   // dense FFN layer
    CHECK(resolved_expert_ff(s, s.layers[5]) == 128);
    CHECK(resolved_has_moe(s, s.layers[0]));
    const RecurrentSpec r = resolved_recurrent(s, s.layers[0]);
    CHECK(r.n_v_heads == 8 && r.n_k_heads == 4 && r.head_dim == 32 && r.state_dim == 24);
    CHECK(r.conv_k == 3 && r.group_count == 4);
    CHECK(r.conv_channels() == 2 * 4 * 32 + 8 * 32);
    CHECK(r.scale() == 1.0f / std::sqrt(24.0f)); // attn_scale 0 -> 1/sqrt(state_dim), generic!
    const AttentionSpec a = resolved_attention(s, s.layers[4]);
    CHECK(a.group_size() == 6 && a.kv_dim() == 64 && a.q_dim() == 6 * 64);
    CHECK(a.score_scale() == 1.0f / std::sqrt(64.0f));
    CHECK(a.indexer_scale() == 1.0f / std::sqrt(48.0f));
}

static void test_reject(void) {
    ModelSpec s;
    std::string err;
    // Unknown key must be rejected.
    CHECK(!parse_model_spec_json("{\"name\":\"x\",\"bogus_key\":1}", s, &err));
    // layers size mismatch.
    std::string bad = R"({"name":"b","family":"f","n_layers":2,"hidden":16,"vocab_size":100,"rms_eps":1e-6,
        "rope":{"dim":4,"base":10000},
        "attention":{"n_heads":2,"n_kv_heads":1,"head_dim":8},
        "recurrent":{"n_v_heads":2,"n_k_heads":2,"head_dim":8,"state_dim":8,"conv_k":2,"group_count":2},
        "layers":[{"kind":"attention"}]})";
    CHECK(!parse_model_spec_json(bad, s, &err));
    // GQA divisibility.
    std::string bad2 = R"({"name":"b","family":"f","n_layers":1,"hidden":16,"vocab_size":100,"rms_eps":1e-6,
        "rope":{"dim":4,"base":10000},
        "attention":{"n_heads":3,"n_kv_heads":2,"head_dim":8},
        "recurrent":{"n_v_heads":2,"n_k_heads":2,"head_dim":8,"state_dim":8,"conv_k":2,"group_count":2},
        "layers":[{"kind":"attention"}]})";
    CHECK(!parse_model_spec_json(bad2, s, &err));
    // Minimal valid non-Qwen4 one-layer dense-attention config (no HC, no MoE, no PLE, no MTP).
    std::string ok = R"({"name":"mini","family":"test","n_layers":1,"hidden":16,"vocab_size":100,"rms_eps":1e-6,
        "rope":{"dim":4,"base":10000},
        "attention":{"n_heads":2,"n_kv_heads":1,"head_dim":8,"page_tokens":4},
        "recurrent":{"n_v_heads":2,"n_k_heads":2,"head_dim":8,"state_dim":8,"conv_k":2,"group_count":2},
        "moe":{"n_experts":0,"top_k":0,"expert_ff":32,"shared_expert":false},
        "layers":[{"kind":"attention","indexer":false}]})";
    if (parse_model_spec_json(ok, s, &err)) {
        CHECK(s.n_layers == 1 && s.hc.count == 0 && !s.ple.enabled && !s.mtp.enabled);
        CHECK(!s.layers[0].has_moe || s.moe.n_experts == 0);
        CHECK(!resolved_has_moe(s, s.layers[0]));
    } else {
        std::fprintf(stderr, "FAIL minimal config rejected: %s\n", err.c_str());
        ++g_fail;
    }
}

static void test_kv_dtype_override() {
    unsetenv("SI_KV_FP16");
    unsetenv("SI_KV_FP32");
    CHECK(resolveKvDtype(0) == 0);
    CHECK(resolveKvDtype(1) == 1);
    CHECK(resolveKvDtype(2) == 2);
    setenv("SI_KV_FP32", "1", 1);
    CHECK(resolveKvDtype(1) == 0);
    CHECK(resolveKvDtype(0) == 0);
    unsetenv("SI_KV_FP32");
    setenv("SI_KV_FP16", "1", 1);
    CHECK(resolveKvDtype(0) == 1);
    setenv("SI_KV_FP16", "0", 1);
    CHECK(resolveKvDtype(1) == 0);
    setenv("SI_KV_FP16", "1", 1);
    setenv("SI_KV_FP32", "1", 1); // SI_KV_FP16 wins when both are set
    CHECK(resolveKvDtype(0) == 1);
    unsetenv("SI_KV_FP16");
    unsetenv("SI_KV_FP32");
}

int main(int argc, char ** argv) {
    const std::string cfg_dir = argc > 1 ? argv[1] : "configs";
    test_qwen4(cfg_dir);
    test_tiny(cfg_dir);
    test_reject();
    test_kv_dtype_override();
    if (g_fail == 0) {
        ModelSpec s;
        std::string err;
        if (load_model_spec_file(resolve_config(cfg_dir, "qwen4-35b-a3b.json"), s, &err))
            std::printf("%s\n", model_spec_summary(s).c_str());
        std::printf("test_model_spec: OK\n");
        return 0;
    }
    std::printf("test_model_spec: %d FAILURES\n", g_fail);
    return 1;
}