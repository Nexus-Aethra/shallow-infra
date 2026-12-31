#include "core/qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    // Parse the simple sidecar prediction text format:
    //   <layer>[:]<e1>,<e2>,...   (one line per layer; '#' comments)
ExpertPredictionMap Qwen4Engine::Impl::parse_prediction_file(const std::string & path) {
        ExpertPredictionMap out;
        std::ifstream f(path);
        if (!f) return out;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::vector<int> nums;
            int cur = 0;
            bool have = false;
            for (char c : line) {
                if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); have = true; }
                else if (have) { nums.push_back(cur); cur = 0; have = false; }
            }
            if (have) nums.push_back(cur);
            if (nums.size() < 2) continue;
            const int layer = nums[0];
            std::vector<uint16_t> exps;
            for (size_t i = 1; i < nums.size(); ++i)
                if (nums[i] >= 0 && nums[i] < cfg.n_experts)
                    exps.push_back((uint16_t)nums[i]);
            if (layer >= 0 && layer < cfg.n_layer && !exps.empty())
                out[layer] = std::move(exps);
        }
        return out;
    }

const ModelSpec * Qwen4Engine::Impl::model_spec() {
        if (runtime_ && runtime_->initialized()) return &runtime_->spec();
        if (!loaded_spec_) {
            const std::string dir = model.shard_dir();
            const std::string path = EngineRuntime::resolveSpecPath(dir, "");
            if (!path.empty()) {
                auto sp = std::make_unique<ModelSpec>();
                std::string err;
                if (EngineRuntime::loadSpecFile(path, *sp, &err))
                    loaded_spec_ = std::move(sp);
            }
        }
        return loaded_spec_.get();
    }

const Tensor & Qwen4Engine::Impl::need(const GgufModel & m, const std::string & name) {
        return m.tensor(name);
    }

    void Qwen4Engine::Impl::parse_config() {
        cfg.n_layer = (int)model.meta_u64("qwen4exp.block_count", 41) -
                      (int)model.meta_u64("qwen4exp.nextn_predict_layers", 1);
        cfg.hidden = (int)model.meta_u64("qwen4exp.embedding_length", 2048);
        cfg.n_heads = (int)model.meta_u64("qwen4exp.attention.head_count", 16);
        cfg.n_kv_heads = (int)model.meta_u64("qwen4exp.attention.head_count_kv", 2);
        cfg.head_dim = (int)model.meta_u64("qwen4exp.attention.key_length", 256);
        cfg.n_experts = (int)model.meta_u64("qwen4exp.expert_count", 256);
        cfg.n_experts_used = (int)model.meta_u64("qwen4exp.expert_used_count", 8);
        cfg.expert_ff = (int)model.meta_u64("qwen4exp.expert_feed_forward_length", 512);
        cfg.n_ssm_v_heads = (int)model.meta_u64("qwen4exp.ssm.time_step_rank", 32);
        cfg.n_ssm_k_heads = (int)model.meta_u64("qwen4exp.ssm.group_count", 16);
        cfg.ssm_head_dim = (int)model.meta_u64("qwen4exp.ssm.state_size", 128);
        cfg.ssm_conv_k = (int)model.meta_u64("qwen4exp.ssm.conv_kernel", 4);
        cfg.hc = (int)model.meta_u64("qwen4exp.hyper_connection.count", 4);
        cfg.hc_lr = (int)model.meta_u64("qwen4exp.hyper_connection.low_rank", 256);
        cfg.rope_dim = (int)model.meta_u64("qwen4exp.rope.dimension_count", 64);
        cfg.rope_base = (float)model.meta_f64("qwen4exp.rope.freq_base", 10000000.0);
        cfg.rms_eps = (float)model.meta_f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        cfg.ple_ngram = (int)model.meta_u64("qwen4exp.ple.ngram_size", 3);
        cfg.ple_head_dim = (int)model.meta_u64("qwen4exp.embedding_length_per_layer_input", 128);
        cfg.ple_conv_k = (int)model.meta_u64("qwen4exp.ple.conv_kernel", 4);
        cfg.ple_eos_id = (int)model.meta_u64("qwen4exp.ple.eos_token_id", tok.ple_eos_id());
        const int heads_per_ngram = (int)model.meta_u64("qwen4exp.ple.heads_per_ngram", 8);
        cfg.ple_heads = (cfg.ple_ngram - 1) * heads_per_ngram;
        // Global block-compression ratio: explicit GGUF scalar first, then the
        // ModelSpec JSON (attention.compress_ratio); the Qwen4Config struct
        // default is only a last-resort preset value.
        const ModelSpec * mspec = model_spec();
        int compress_default =
            (int)model.meta_u64("qwen4exp.attention.compress_ratio", 0);
        if (compress_default <= 0 && mspec && mspec->attention.compress_ratio > 0)
            compress_default = mspec->attention.compress_ratio;
        if (compress_default > 0) cfg.compress_ratio = compress_default;
        cfg.indexer_top_k = (int)model.meta_u64("qwen4exp.attention.indexer.top_k", 2048);
        cfg.indexer_heads = (int)model.meta_u64("qwen4exp.attention.indexer.head_count", 4);
        cfg.indexer_head_dim = (int)model.meta_u64("qwen4exp.attention.indexer.key_length", 128);
        cfg.compress_ratios.assign((size_t)cfg.n_layer, cfg.compress_ratio);
        {
            auto cr = model.meta().find("qwen4exp.attention.compress_ratios");
            if (cr != model.meta().end() && !cr->second.au.empty()) {
                for (int i = 0; i < cfg.n_layer && i < (int)cr->second.au.size(); ++i)
                    cfg.compress_ratios[(size_t)i] = (int)cr->second.au[(size_t)i];
            }
        }
        if (model.meta().count("qwen4exp.ple.layers")) {
            const auto & v = model.meta().at("qwen4exp.ple.layers");
            if (!v.ai.empty()) cfg.ple_layer = (int)v.ai[0];
            else if (!v.au.empty()) cfg.ple_layer = (int)v.au[0];
        }
        hc_dim = cfg.hc * cfg.hidden;

        // PLE hash tables.
        const auto & off = model.meta_at("qwen4exp.ple.head_offsets");
        const auto & vsz = model.meta_at("qwen4exp.ple.head_vocab_sizes");
        const auto & mul = model.meta_at("qwen4exp.ple.layer_multipliers");
        ple_offsets = off.au;
        ple_vocab_sizes = vsz.au;
        ple_multipliers = mul.au;
        if ((int)ple_offsets.size() != cfg.ple_heads ||
            (int)ple_vocab_sizes.size() != cfg.ple_heads ||
            (int)ple_multipliers.size() < cfg.ple_ngram) {
            throw std::runtime_error("unexpected PLE metadata sizes");
        }

        // Recurrent (GDN) vs attention (QSA) layer mask.  Explicit sources,
        // in priority order:
        //   1. GGUF qwen4exp.attention.recurrent_layers byte mask (authoritative
        //      for the shipped weights);
        //   2. the ModelSpec JSON per-layer "kind" array (runtime spec or the
        //      spec resolved next to the shards/configs).
        // There is no modulo-pattern inference: a missing mask must be supplied
        // explicitly rather than guessed from a Qwen4-specific 3+1 cadence.
        std::vector<bool> recr(cfg.n_layer, false);
        auto it = model.meta().find("qwen4exp.attention.recurrent_layers");
        if (it != model.meta().end() && (int)it->second.ab.size() >= cfg.n_layer) {
            for (int i = 0; i < cfg.n_layer; ++i) recr[i] = it->second.ab[i] != 0;
        } else if (mspec && (int)mspec->layers.size() == cfg.n_layer) {
            for (int i = 0; i < cfg.n_layer; ++i)
                recr[i] = mspec->layers[(size_t)i].kind == LayerKind::Recurrent;
        } else {
            throw std::runtime_error(
                "cannot determine per-layer recurrent/attention kinds: GGUF "
                "qwen4exp.attention.recurrent_layers missing and no ModelSpec "
                "with a matching layers[] array was resolved");
        }

        int gi = 0, qi = 0;
        layers.resize(cfg.n_layer);
        for (int il = 0; il < cfg.n_layer; ++il) {
            auto & L = layers[il];
            L.recr = recr[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            L.hc_attn.norm = (const float *)need(model, p + "hc_attn_norm.weight").data;
            L.hc_attn.down_inject = &need(model, p + "hc_attn_down_inject.weight");
            L.hc_attn.up = &need(model, p + "hc_attn_up.weight");
            L.hc_ffn.norm = (const float *)need(model, p + "hc_ffn_norm.weight").data;
            L.hc_ffn.down_inject = &need(model, p + "hc_ffn_down_inject.weight");
            L.hc_ffn.up = &need(model, p + "hc_ffn_up.weight");

            if (L.recr) {
                L.gdn_idx = gi++;
                L.gdn.qkv_gate = &need(model, p + "attn_qkv_gate.weight");
                L.gdn.ssm_out = &need(model, p + "ssm_out.weight");
                L.gdn.beta_alpha = &need(model, p + "ssm_beta_alpha.weight");
                L.gdn.conv_weight = &need(model, p + "ssm_conv1d.weight");
                L.gdn.ssm_a = (const float *)need(model, p + "ssm_a").data;
                L.gdn.dt_bias = (const float *)need(model, p + "ssm_dt.bias").data;
                L.gdn.ssm_norm = (const float *)need(model, p + "ssm_norm.weight").data;
            } else {
                L.qsa_idx = qi++;
                L.qsa.wq = &need(model, p + "attn_q.weight");
                L.qsa.wk = &need(model, p + "attn_k.weight");
                L.qsa.wv = &need(model, p + "attn_v.weight");
                L.qsa.wo = &need(model, p + "attn_output.weight");
                L.qsa.q_norm = (const float *)need(model, p + "attn_q_norm.weight").data;
                L.qsa.k_norm = (const float *)need(model, p + "attn_k_norm.weight").data;
                L.qsa.kpool = cfg.compress_ratios[(size_t)il];
                // QSA block indexer (present on the compressed QSA layers).
                // GGUF tensor names use a dot segment: blk.N.indexer.{q,k}_*.
                const std::string iq = p + "indexer.q_proj.weight";
                const std::string ik = p + "indexer.k_proj.weight";
                if (model.find_tensor(iq) && model.find_tensor(ik)) {
                    L.qsa.idx_q = model.find_tensor(iq);
                    L.qsa.idx_k = model.find_tensor(ik);
                    const Tensor * qn = model.find_tensor(p + "indexer.q_norm.weight");
                    const Tensor * kn = model.find_tensor(p + "indexer.k_norm.weight");
                    L.qsa.idx_q_norm = qn ? (const float *)qn->data : nullptr;
                    L.qsa.idx_k_norm = kn ? (const float *)kn->data : nullptr;
                }
            }

            L.moe.router = &need(model, p + "ffn_gate_inp.weight");
            L.moe.shexp_gate_inp = (const float *)need(model, p + "ffn_gate_inp_shexp.weight").data;
            L.moe.gate_shexp = &need(model, p + "ffn_gate_shexp.weight");
            L.moe.up_shexp = &need(model, p + "ffn_up_shexp.weight");
            L.moe.down_shexp = &need(model, p + "ffn_down_shexp.weight");
            L.moe.gate_exps = &need(model, p + "ffn_gate_exps.weight");
            L.moe.up_exps = &need(model, p + "ffn_up_exps.weight");
            L.moe.down_exps = &need(model, p + "ffn_down_exps.weight");
        }
        gdn_states.resize((size_t)gi);
        qsa_states.resize((size_t)qi);
    }

    void Qwen4Engine::Impl::bind_weights() {
        tok_embd = &need(model, "token_embd.weight");
        ple_table = &need(model, "per_layer_token_embd.weight");
        const std::string p = "blk." + std::to_string(cfg.ple_layer) + ".";
        ple_key = &need(model, p + "ple_key.weight");
        ple_value = &need(model, p + "ple_value.weight");
        ple_conv = &need(model, p + "ple_conv1d.weight");
        ple_norm_key = (const float *)need(model, p + "ple_norm_key.weight").data;
        ple_norm_query = (const float *)need(model, p + "ple_norm_query.weight").data;
        ple_norm_conv = (const float *)need(model, p + "ple_norm_conv.weight").data;

        ple_conv_w.resize((size_t)cfg.ple_conv_k * hc_dim);
        dequantize_row(ple_conv->data, ple_conv->type, (size_t)cfg.ple_conv_k * hc_dim, ple_conv_w.data());

        head_norm = (const float *)need(model, "output_hc_norm.weight").data;
        head_down = &need(model, "output_hc_down.weight");
        head_up = &need(model, "output_hc_up.weight");
        output_weight = &need(model, "output.weight");
    }

    // Bind the single MTP draft block (blk.<n_layer> for Qwen4) and its
    // nextn.* projection/head.
    // Structural mirror of the trunk non-recurrent (QSA) layer binding.
    void Qwen4Engine::Impl::bind_mtp() {
        const int il = cfg.n_layer; // first draft block index (trunk count + 0)
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!model.find_tensor(p + "attn_q.weight") ||
            !model.find_tensor(p + "nextn.eh_proj.weight")) {
            if (verbose)
                std::fprintf(stderr, "[engine] MTP blk.%d/nextn.* absent; MTP disabled\n", il);
            return;
        }
        MtpW & M = mtp;
        M.ok = true;
        LayerW & L = M.layer;
        L.recr = false;
        L.gdn_idx = -1;
        L.qsa_idx = -1;

        L.hc_attn.norm = (const float *)need(model, p + "hc_attn_norm.weight").data;
        L.hc_attn.down_inject = &need(model, p + "hc_attn_down_inject.weight");
        L.hc_attn.up = &need(model, p + "hc_attn_up.weight");
        L.hc_ffn.norm = (const float *)need(model, p + "hc_ffn_norm.weight").data;
        L.hc_ffn.down_inject = &need(model, p + "hc_ffn_down_inject.weight");
        L.hc_ffn.up = &need(model, p + "hc_ffn_up.weight");

        L.qsa.wq = &need(model, p + "attn_q.weight");
        L.qsa.wk = &need(model, p + "attn_k.weight");
        L.qsa.wv = &need(model, p + "attn_v.weight");
        L.qsa.wo = &need(model, p + "attn_output.weight");
        L.qsa.q_norm = (const float *)need(model, p + "attn_q_norm.weight").data;
        L.qsa.k_norm = (const float *)need(model, p + "attn_k_norm.weight").data;
        L.qsa.kpool = cfg.compress_ratio; // MTP block inherits the global ratio
        {
            const std::string iq = p + "indexer.q_proj.weight";
            const std::string ik = p + "indexer.k_proj.weight";
            if (model.find_tensor(iq) && model.find_tensor(ik)) {
                L.qsa.idx_q = model.find_tensor(iq);
                L.qsa.idx_k = model.find_tensor(ik);
                const Tensor * qn = model.find_tensor(p + "indexer.q_norm.weight");
                const Tensor * kn = model.find_tensor(p + "indexer.k_norm.weight");
                L.qsa.idx_q_norm = qn ? (const float *)qn->data : nullptr;
                L.qsa.idx_k_norm = kn ? (const float *)kn->data : nullptr;
            }
        }

        L.moe.router = &need(model, p + "ffn_gate_inp.weight");
        L.moe.shexp_gate_inp = (const float *)need(model, p + "ffn_gate_inp_shexp.weight").data;
        L.moe.gate_shexp = &need(model, p + "ffn_gate_shexp.weight");
        L.moe.up_shexp = &need(model, p + "ffn_up_shexp.weight");
        L.moe.down_shexp = &need(model, p + "ffn_down_shexp.weight");
        L.moe.gate_exps = &need(model, p + "ffn_gate_exps.weight");
        L.moe.up_exps = &need(model, p + "ffn_up_exps.weight");
        L.moe.down_exps = &need(model, p + "ffn_down_exps.weight");

        M.eh_proj = &need(model, p + "nextn.eh_proj.weight");
        M.enorm = (const float *)need(model, p + "nextn.enorm.weight").data;
        M.hnorm = (const float *)need(model, p + "nextn.hnorm.weight").data;
        M.head.norm = (const float *)need(model, p + "nextn.hc_head_norm.weight").data;
        M.head.head_down = &need(model, p + "nextn.hc_head_down.weight");
        M.head.up = &need(model, p + "nextn.hc_head_up.weight");
        M.head.down_inject = nullptr;
        if (verbose)
            std::fprintf(stderr, "[engine] MTP blk.%d + nextn.* bound (QSA kpool=%d)\n", il,
                         L.qsa.kpool);
    }

} // namespace si
