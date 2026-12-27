// MTP GPU adapter: lifecycle, geometry, step orchestration and A/B dump.
// The W2 (QSA) and W4 (MoE) step bodies live in qwen4_mtp_gpu_qsa.cpp and
// qwen4_mtp_gpu_moe.cpp respectively.
#include "qwen4_mtp_gpu_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>

namespace si {

// ---------------------------------------------------------------------------
// Direct backend: zero-fill through a synchronous H2D of a zero host buffer.
// ---------------------------------------------------------------------------
void * MtpGpuCopyBackend::allocZero(size_t nbytes) {
    void * p = gpu_alloc(g_, nbytes);
    if (!p || nbytes == 0) return p;
    std::vector<char> zero(nbytes, 0);
    if (!gpu_h2d_sync(g_, p, zero.data(), nbytes)) {
        gpu_free(g_, p, nbytes);
        return nullptr;
    }
    return p;
}

// ---------------------------------------------------------------------------
// Public adapter pimpl.
// ---------------------------------------------------------------------------
MtpGpuAdapter::MtpGpuAdapter(Qwen4Engine::Impl & impl) : st_(new MtpGpuState(impl)) {}
MtpGpuAdapter::~MtpGpuAdapter() {
    if (st_ && st_->ab_n > 0) st_->write_summary();
}

bool MtpGpuAdapter::init(std::string * err) { return st_->init(err); }

const std::vector<float> & MtpGpuAdapter::run(int token_id, const std::vector<float> & h_in,
                                              bool shadow) {
    return st_->run(token_id, h_in, shadow);
}
void MtpGpuAdapter::truncate_to(int target_len) { st_->truncate_to(target_len); }
void MtpGpuAdapter::reconcile(int host_pos) { st_->reconcile(host_pos); }
void MtpGpuAdapter::compare_cpu(const std::vector<float> & cpu_logits) {
    st_->compare_cpu(cpu_logits);
}
uint64_t MtpGpuAdapter::steps() const { return st_ ? st_->steps : 0; }
int MtpGpuAdapter::mtp_layer() const { return st_ ? st_->mtp_il : -1; }

std::vector<std::pair<int, std::vector<float>>> MtpGpuAdapter::take_replay_inputs() {
    return st_ ? st_->take_inputs()
               : std::vector<std::pair<int, std::vector<float>>>{};
}

// ---------------------------------------------------------------------------
// State lifecycle.
// ---------------------------------------------------------------------------
bool MtpGpuState::init(std::string * err) {
    auto fail = [&](const std::string & msg) -> bool {
        if (err) *err = msg;
        std::fprintf(stderr, "[mtp-gpu] init failed: %s\n", msg.c_str());
        release();
        return false;
    };

    if (!e.use_gpu || !e.gpu || !e.runtime_ || !e.chain)
        return fail("GPU runtime/chain is unavailable");
    if (!e.runtime_->sessions() || e.runtime_->sessionId() < 0)
        return fail("SessionManager/session id is unavailable");
    if (!e.mtp.ok || !e.mtp.layer.qsa.wq || !e.mtp.layer.moe.gate_exps)
        return fail("MTP weights are not bound");

    g = e.gpu;
    chain = e.chain.get();
    rt = e.runtime_;
    sid = rt->sessionId();
    mtp_il = e.cfg.n_layer;  // dynamic: blk.<n_layer> from GGUF/ModelConfig

    const auto & layout = rt->planResult().layout;
    const auto & ma = layout.mtp.attn;
    hidden = e.cfg.hidden;
    hd = e.cfg.head_dim;
    nq = e.cfg.n_heads;
    nkv = e.cfg.n_kv_heads;
    kv_dim = nkv * hd;
    q_dim = nq * hd;
    idim = e.cfg.indexer_head_dim;
    inh = e.cfg.indexer_heads;
    kp = e.mtp.layer.qsa.kpool > 0 ? e.mtp.layer.qsa.kpool : e.cfg.compress_ratio;
    topk = e.cfg.n_experts_used;
    if (hidden <= 0 || hd <= 0 || kv_dim <= 0 || topk <= 0 || kp <= 0)
        return fail("invalid MTP geometry from ModelConfig");

    max_pos = layout.max_positions > 0 ? layout.max_positions : 64;
    page_tokens = ma.page_tokens > 0 ? ma.page_tokens : rt->spec().attention.page_tokens;
    if (page_tokens <= 0) page_tokens = 16;  // kernel page default, not model geometry
    const int kv_dtype = ma.kv_dtype >= 0 ? ma.kv_dtype : rt->spec().attention.kv_dtype;
    if (kv_dtype != 0)
        return fail("MTP W2 path currently supports f32 KV only (kv_dtype=" +
                    std::to_string(kv_dtype) + ")");

    const int max_logical = (max_pos + page_tokens - 1) / page_tokens;
    cap_cells = max_logical * page_tokens;
    cap_pools = (cap_cells + kp - 1) / kp;

    // ---- Copy backend: copies/events delegate, allocs use gpu_alloc ----
    auto inner = rt->copyBackend();
    if (!inner) return fail("runtime copy backend is unavailable");
    be = std::make_shared<MtpGpuCopyBackend>(g, std::move(inner));

    // ---- Private W4 PageManager for the MTP KV cache ----
    PageManagerConfig pc;
    pc.page_tokens = page_tokens;
    pc.kv_dim = kv_dim;
    pc.kv_elem_bytes = 4;
    pc.max_logical_pages = max_logical;
    pc.active_pool_pages = max_logical + 2;
    pc.host_cold_pages = 0;
    pc.layer_id = mtp_il;
    pm = std::make_unique<PageManager>(pc, be, nullptr);
    if (!pm->createTable(sid)) return fail("MTP PageManager createTable failed");

    // ---- Private W4 ExpertCache for the MTP routed experts ----
    const Tensor & gex = *e.mtp.layer.moe.gate_exps;
    const Tensor & uex = *e.mtp.layer.moe.up_exps;
    const Tensor & dex = *e.mtp.layer.moe.down_exps;
    if (static_cast<int>(gex.type) != static_cast<int>(uex.type))
        return fail("MTP gate/up expert quant types differ; grouped kernel needs one w_type");
    ExpertCacheConfig ec_cfg;
    ec_cfg.layer_ids = {mtp_il};
    ec_cfg.num_experts = e.cfg.n_experts;
    ec_cfg.top_k = topk;
    ec_cfg.hidden = hidden;
    ec_cfg.expert_ff = e.cfg.expert_ff;
    ec_cfg.w_type = static_cast<int>(gex.type);
    ec_cfg.down_w_type = static_cast<int>(dex.type);
    int slots = std::max(topk * 2, 16);
    if (const char * env = std::getenv("SI_MTP_EXPERT_SLOTS")) {
        const int v = std::atoi(env);
        if (v >= topk) slots = v;
    }
    ec_cfg.slots_per_layer = slots;
    ec_cfg.assignment_capacity_tokens = std::max(64, max_pos);
    ec = std::make_unique<ExpertCache>(ec_cfg, be, nullptr);

    ExpertHostSource src;
    src.gate = gex.data;
    src.up = uex.data;
    src.down = dex.data;
    src.gate_stride = e.expert_slice_bytes(gex);
    src.up_stride = e.expert_slice_bytes(uex);
    src.down_stride = e.expert_slice_bytes(dex);
    src.gate_type = static_cast<int>(gex.type);
    src.up_type = static_cast<int>(uex.type);
    src.down_type = static_cast<int>(dex.type);
    ec->setHostSource(mtp_il, src);

    // ---- Private MoE activation scratch ----
    const size_t h_bytes = static_cast<size_t>(hidden) * sizeof(float);
    moe_x = gpu_alloc(g, h_bytes);
    moe_out = gpu_alloc(g, h_bytes);
    if (!moe_x || !moe_out) return fail("MTP MoE scratch allocation failed");

    // ---- W2 QSA device scratch (raw cache / cells / attention out) ----
    QsaAttentionDims ad;
    ad.n_heads = nq;
    ad.n_kv_heads = nkv;
    ad.head_dim = hd;
    ad.page_tokens = page_tokens;
    ad.rope_dim = e.cfg.rope_dim;
    ad.rope_base = e.cfg.rope_base;
    ad.rms_eps = e.cfg.rms_eps;
    ad.output_gate = true;
    e.ensure_qsa_device_temps(ad, cap_cells, cap_pools, idim, inh, qd);

    // ---- Indexer pools: reuse the SessionManager MTP W4 slot when sized ----
    void * sess_pools = rt->sessions()->mtpIndexerPoolsDev(sid, 0);
    const int pool_cap = layout.mtp.indexer_pool_capacity;
    if (idim > 0 && sess_pools && pool_cap >= cap_pools) {
        pools_dev = sess_pools;
        pools_from_session = true;
    } else if (idim > 0) {
        const size_t bytes = static_cast<size_t>(cap_pools) * idim * sizeof(float);
        pools_scratch = gpu_alloc(g, bytes);
        if (!pools_scratch) return fail("MTP indexer pools scratch allocation failed");
        pools_dev = pools_scratch;
        pools_from_session = false;
    }

    // ---- A/B alignment dump ----
    if (const char * d = std::getenv("SI_MTP_GPU_DUMP_DIR")) {
        if (*d) {
            dump_dir = d;
            std::error_code ec;
            std::filesystem::create_directories(dump_dir, ec);
            jsonl.open(dump_dir + "/ab_steps.jsonl", std::ios::trunc);
            dump_raw = std::getenv("SI_MTP_GPU_DUMP_RAW") != nullptr;
            if (!jsonl) std::fprintf(stderr, "[mtp-gpu] cannot open %s/ab_steps.jsonl\n",
                                     dump_dir.c_str());
        }
    }

    std::fprintf(stderr,
                 "[mtp-gpu] ready layer=%d pos_cap=%d pages=%d cap_cells=%d cap_pools=%d "
                 "kv=%dx%d idim=%d inh=%d experts=%d topk=%d slots=%d pools=%s\n",
                 mtp_il, max_pos, page_tokens, cap_cells, cap_pools, nkv, hd, idim, inh,
                 e.cfg.n_experts, topk, slots,
                 pools_from_session ? "session" : (pools_dev ? "scratch" : "none"));
    return true;
}

void MtpGpuState::release() {
    // W4 modules free their large slot/pool buffers through the direct backend.
    ec.reset();
    pm.reset();
    if (g && qd.ready) {
        void * qs[] = {qd.q, qd.k, qd.v, qd.idx_k, qd.idx_q, qd.attn_out, qd.raw_cache,
                       qd.scores, qd.sel_pools, qd.pools_count, qd.cells, qd.cells_count,
                       qd.stats, qd.err};
        for (void * p : qs)
            if (p) gpu_free(g, p, 0);
        qd = Qwen4Engine::Impl::QsaDeviceState{};
    }
    if (g) {
        if (moe_x) gpu_free(g, moe_x, 0);
        if (moe_out) gpu_free(g, moe_out, 0);
        if (pools_scratch) gpu_free(g, pools_scratch, 0);
    }
    moe_x = moe_out = pools_scratch = pools_dev = nullptr;
    pools_from_session = false;
    be.reset();
}

// ---------------------------------------------------------------------------
// One MTP draft step.  Structure mirrors Impl::mtp_run CPU reference.
// ---------------------------------------------------------------------------
const std::vector<float> & MtpGpuState::run(int token_id, const std::vector<float> & h_in,
                                            bool shadow) {
    const int H = hidden;
    const int HC = e.hc_dim;

    // h_in may alias Impl::mtp_h (draft chain), which is overwritten on commit
    // below; snapshot the exact input for the CPU-fallback replay log.
    std::vector<float> input_copy = h_in;

    std::vector<float> emb((size_t)H);
    dequantize_row(e.tok_embd->row_ptr((uint64_t)token_id), e.tok_embd->type, (size_t)H,
                   emb.data());
    std::vector<float> e_norm((size_t)H);
    rmsnorm(emb.data(), e.mtp.enorm, H, e.cfg.rms_eps, e_norm.data());

    std::vector<float> h_norm((size_t)HC);
    rmsnorm(h_in.data(), e.mtp.hnorm, HC, e.cfg.rms_eps, h_norm.data());

    std::vector<float> res_hc((size_t)HC);
    std::vector<float> eh((size_t)(2 * H));
    std::vector<float> proj((size_t)H);
    for (int c = 0; c < e.cfg.hc; ++c) {
        std::memcpy(eh.data(), e_norm.data(), (size_t)H * sizeof(float));
        std::memcpy(eh.data() + H, h_norm.data() + (size_t)c * H,
                    (size_t)H * sizeof(float));
        const Tensor & wp = *e.mtp.eh_proj;
        if (!chain->matvec(e.device_tensor(wp), wp.type, wp.rows(), wp.ne0(), eh.data(),
                           proj.data()))
            throw std::runtime_error("mtp eh_proj W1 matvec failed");
        std::memcpy(res_hc.data() + (size_t)c * H, proj.data(), (size_t)H * sizeof(float));
    }

    std::vector<float> inject;
    e.hc_mix(res_hc, e.mtp.layer.hc_attn, inject, "mtp_attn", mtp_il);
    e.cur_ = e.mixed_;
    std::vector<float> block = qsa_gpu();
    e.hc_combine(res_hc, block, inject);

    e.hc_mix(res_hc, e.mtp.layer.hc_ffn, inject, "mtp_ffn", mtp_il);
    e.cur_ = e.mixed_;
    Qwen4Engine::Impl::W3Route route = e.moe_route_w3(e.mtp.layer);
    std::vector<float> routed = moe_gpu(route);
    block = e.run_w3_shared_expert(e.mtp.layer, routed);
    e.hc_combine(res_hc, block, inject);

    h_next = res_hc;
    ++dev_pos;

    e.hc_mix(res_hc, e.mtp.head, inject, "mtp_head", mtp_il);
    logits.assign((size_t)e.output_weight->rows(), 0.0f);
    const Tensor & ow = *e.output_weight;
    if (!chain->matvec(e.device_tensor(ow), ow.type, ow.rows(), ow.ne0(), e.mixed_.data(),
                       logits.data()))
        throw std::runtime_error("mtp lm_head W1 matvec failed");

    if (!shadow) {
        e.mtp_logits = logits;
        e.mtp_h = h_next;
        e.mtp_pos = dev_pos;
        primary_inputs.emplace_back(token_id, std::move(input_copy));
    }
    ++steps;
    return shadow ? logits : e.mtp_logits;
}

// ---------------------------------------------------------------------------
// Position / cache alignment (mirrors the host mtp_seed_to truncate branch).
// ---------------------------------------------------------------------------
void MtpGpuState::truncate_to(int target_len) {
    if (target_len < 0) target_len = 0;
    if (pm && sid >= 0) {
        pm->truncate(sid, target_len);
        pm->waitCopies();
    }
    // The indexer raw cache is position-addressed and overwritten on replay;
    // the retained prefix [0,target_len) stays valid.
    dev_pos = target_len;
    if ((int)primary_inputs.size() > target_len)
        primary_inputs.resize((size_t)target_len);
}

void MtpGpuState::reconcile(int host_pos) {
    if (dev_pos != host_pos) truncate_to(host_pos);
}

// ---------------------------------------------------------------------------
// A/B numeric alignment against the CPU reference logits.
// ---------------------------------------------------------------------------
void MtpGpuState::compare_cpu(const std::vector<float> & cpu) {
    const size_t n = std::min(cpu.size(), logits.size());
    if (n == 0 || cpu.size() != logits.size()) {
        std::fprintf(stderr, "[mtp-gpu-ab] step=%llu size mismatch cpu=%zu gpu=%zu\n",
                     (unsigned long long)ab_step, cpu.size(), logits.size());
        return;
    }
    double dot = 0.0, nc = 0.0, ng = 0.0, max_abs = 0.0, sum_abs = 0.0, max_cpu = 0.0;
    int ac = 0, ag = 0;
    float best_c = -std::numeric_limits<float>::infinity();
    float best_g = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const double c = cpu[i], gv = logits[i];
        dot += c * gv;
        nc += c * c;
        ng += gv * gv;
        const double ad = std::fabs(c - gv);
        max_abs = std::max(max_abs, ad);
        sum_abs += ad;
        max_cpu = std::max(max_cpu, std::fabs(c));
        if (c > best_c) { best_c = c; ac = (int)i; }
        if (gv > best_g) { best_g = gv; ag = (int)i; }
    }
    const double cos = (nc > 0 && ng > 0) ? dot / (std::sqrt(nc) * std::sqrt(ng)) : 0.0;
    const double max_rel = max_cpu > 1e-6 ? max_abs / max_cpu : max_abs;
    const bool match = (ac == ag);
    if (!match) ++argmax_mismatch;
    ++ab_n;
    worst_cos = std::min(worst_cos, cos);
    worst_max_abs = std::max(worst_max_abs, max_abs);

    std::fprintf(stderr,
                 "[mtp-gpu-ab] step=%llu pos=%d n=%zu max_abs=%.4f max_rel=%.5f "
                 "mean_abs=%.5f cos=%.7f argmax cpu=%d gpu=%d %s\n",
                 (unsigned long long)ab_step, dev_pos - 1, n, max_abs, max_rel,
                 sum_abs / (double)n, cos, ac, ag, match ? "MATCH" : "DIFF");

    if (jsonl) {
        jsonl << "{\"step\":" << ab_step << ",\"pos\":" << (dev_pos - 1)
              << ",\"vocab\":" << n << ",\"max_abs\":" << max_abs
              << ",\"mean_abs\":" << (sum_abs / (double)n)
              << ",\"max_rel\":" << max_rel << ",\"cos\":" << cos
              << ",\"argmax_cpu\":" << ac << ",\"argmax_gpu\":" << ag
              << ",\"argmax_match\":" << (match ? "true" : "false") << "}\n";
        jsonl.flush();
    }
    if (dump_raw && !dump_dir.empty()) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/step_%04llu_cpu.f32", dump_dir.c_str(),
                       (unsigned long long)ab_step);
        if (FILE * f = std::fopen(path, "wb")) {
            std::fwrite(cpu.data(), sizeof(float), n, f);
            std::fclose(f);
        }
        std::snprintf(path, sizeof(path), "%s/step_%04llu_gpu.f32", dump_dir.c_str(),
                       (unsigned long long)ab_step);
        if (FILE * f = std::fopen(path, "wb")) {
            std::fwrite(logits.data(), sizeof(float), n, f);
            std::fclose(f);
        }
    }
    ++ab_step;
}

void MtpGpuState::write_summary() {
    if (!dump_dir.empty()) {
        std::string p = dump_dir + "/ab_summary.json";
        if (FILE * f = std::fopen(p.c_str(), "w")) {
            std::fprintf(f,
                          "{\"steps\":%llu,\"worst_cos\":%.8f,\"worst_max_abs\":%.6f,"
                          "\"argmax_mismatch\":%llu}\n",
                          (unsigned long long)ab_n, worst_cos, worst_max_abs,
                          (unsigned long long)argmax_mismatch);
            std::fclose(f);
        }
    }
    std::fprintf(stderr,
                 "[mtp-gpu-ab] summary steps=%llu worst_cos=%.8f worst_max_abs=%.6f "
                 "argmax_mismatch=%llu\n",
                 (unsigned long long)ab_n, worst_cos, worst_max_abs,
                 (unsigned long long)argmax_mismatch);
}

}  // namespace si
