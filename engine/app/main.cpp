#include "runtime/engine_runtime.hpp"
#include "model/gguf.hpp"
#include "core/qwen4.hpp"
#include "model/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <system_error>
#include <string>
#include <vector>

using namespace si;
namespace fs = std::filesystem;

// Discover GGUF shards in a model directory.  Supports the standard
// `<prefix>-00001-of-00002.gguf` split naming (any zero padding) and falls
// back to every *.gguf file for single-file models.  Non-weight GGUFs such as
// mmproj-*.gguf do not match the split pattern and are excluded once a split
// group is present.
static std::vector<std::string> discover_gguf_shards(
        const std::vector<std::string> & files, const std::string & model_dir) {
    struct ShardGroup {
        std::string prefix;
        int total = 0;
        std::map<int, std::string> shards;
    };
    std::map<std::string, ShardGroup> groups;
    const std::string kSuffix = ".gguf";
    for (const std::string & path : files) {
        const std::string base = fs::path(path).filename().string();
        if (base.size() <= kSuffix.size() ||
            base.compare(base.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0)
            continue;
        const size_t of_pos = base.rfind("-of-");
        if (of_pos == std::string::npos || of_pos < 1) continue;
        const size_t dash_pos = base.rfind('-', of_pos - 1);
        if (dash_pos == std::string::npos) continue;
        const std::string idx_s = base.substr(dash_pos + 1, of_pos - dash_pos - 1);
        const std::string tot_s = base.substr(
            of_pos + 4, base.size() - kSuffix.size() - (of_pos + 4));
        if (idx_s.empty() || tot_s.empty()) continue;
        bool digits = true;
        for (char c : idx_s)
            if (!std::isdigit(static_cast<unsigned char>(c))) digits = false;
        for (char c : tot_s)
            if (!std::isdigit(static_cast<unsigned char>(c))) digits = false;
        if (!digits) continue;
        const int idx = std::stoi(idx_s);
        const int total = std::stoi(tot_s);
        if (total <= 0 || idx < 1 || idx > total) continue;
        ShardGroup & g = groups[base.substr(0, dash_pos)];
        g.prefix = base.substr(0, dash_pos);
        g.total = total;
        g.shards[idx] = path;
    }

    if (!groups.empty()) {
        const ShardGroup * best = nullptr;
        for (const auto & kv : groups) {
            const ShardGroup & g = kv.second;
            if (!best || g.total > best->total ||
                (g.total == best->total && g.prefix < best->prefix))
                best = &g;
        }
        std::vector<std::string> out;
        out.reserve(static_cast<size_t>(best->total));
        for (int i = 1; i <= best->total; ++i) {
            auto it = best->shards.find(i);
            if (it == best->shards.end())
                throw std::runtime_error("missing GGUF shard " + std::to_string(i) +
                                         " of " + std::to_string(best->total) +
                                         " in " + model_dir);
            out.push_back(it->second);
        }
        return out;
    }

    std::vector<std::string> out;
    for (const std::string & path : files)
        if (fs::path(path).extension() == ".gguf") out.push_back(path);
    if (out.empty())
        throw std::runtime_error("no .gguf shards found in " + model_dir);
    return out;
}

static void usage() {
    std::fprintf(stderr,
        "Usage: shallow-infra-engine --model-dir DIR --prompt TEXT [--max-tokens N] [--threads T]\n"
        "                           [--ids id1,id2,...] [--ids-file FILE] [--verbose] [--temp F]\n"
        "                           [--once] [--logits-out FILE] [--gpu]\n"
        "                           [--mtp D] [--mtp-stats-out FILE]\n"
        "                           [--mtp-gpu|--mtp-gpu-auto|--mtp-cpu]\n"
        "                           (MTP GPU draft is OPT-IN and OFF by default;\n"
        "                            SI_MTP_GPU=1|auto|0|ab, ab is diagnostic and\n"
        "                            dumps CPU/GPU alignment)\n"
        "                           [--mtp-reset-check] (diagnostic: run MTP twice\n"
        "                            with engine.reset()+resetSession between them)\n");
}

static int argmax(const std::vector<float> & v) {
    int best = 0;
    for (int i = 1; i < (int)v.size(); ++i) if (v[(size_t)i] > v[(size_t)best]) best = i;
    return best;
}

static std::vector<int> parse_ids(const std::string & s) {
    std::vector<int> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find_first_of(", \t\n\r", p);
        if (q == std::string::npos) q = s.size();
        if (q > p) out.push_back(std::stoi(s.substr(p, q - p)));
        p = q + 1;
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_dir;
    std::string prompt;
    std::string ids_str;
    std::string ids_file;
    std::string logits_out;
    std::string stats_out;
    int max_tokens = 8;
    int threads = 0;
    bool verbose = false;
    bool once = false;
    bool use_gpu = false;
    bool gpu_legacy = false;
    float temp = 0.0f;
    int mtp_d = 0;
    std::string mtp_stats_out;
    bool mtp_reset_check = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--ids-file") ids_file = next();
        else if (a == "--max-tokens") max_tokens = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--temp") temp = std::stof(next());
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--stats-out") stats_out = next();
        else if (a == "--verbose") verbose = true;
        else if (a == "--once") once = true;
        else if (a == "--gpu") use_gpu = true;
        else if (a == "--gpu-legacy" || a == "--ref-gpu") { use_gpu = true; gpu_legacy = true; }
        else if (a == "--mtp") {
            // Accept both the documented boolean form (`--mtp`) and the
            // historical explicit draft-depth form (`--mtp 2`).
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
                mtp_d = std::stoi(next());
            else
                mtp_d = 1;
        }
        else if (a == "--mtp-stats-out") mtp_stats_out = next();
        else if (a == "--mtp-gpu") setenv("SI_MTP_GPU", "1", 1);
        else if (a == "--mtp-gpu-auto") setenv("SI_MTP_GPU", "auto", 1);
        else if (a == "--mtp-cpu") setenv("SI_MTP_GPU", "0", 1);
        else if (a == "--mtp-reset-check") mtp_reset_check = true;
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else throw std::runtime_error("unknown arg: " + a);
    }
    if (model_dir.empty() || (prompt.empty() && ids_str.empty() && ids_file.empty())) {
        usage();
        return 1;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(model_dir, ec)) {
        throw std::runtime_error("model-dir is not a directory: " + model_dir);
    }
    std::vector<std::string> files;
    for (const auto & entry : fs::directory_iterator(model_dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec)) files.push_back(entry.path().string());
    }
    if (ec) throw std::runtime_error("cannot list model-dir: " + model_dir + ": " + ec.message());
    std::sort(files.begin(), files.end());
    std::vector<std::string> shards = discover_gguf_shards(files, model_dir);

    const auto t0 = std::chrono::steady_clock::now();
    GgufModel model(shards);
    Tokenizer tok(model);

    std::unique_ptr<EngineRuntime> runtime;
    ModelSpec gpu_spec;
    if (use_gpu && !gpu_legacy) {
        const std::string spec_path = EngineRuntime::resolveSpecPath(model_dir, "", &model);
        std::string spec_err;
        if (spec_path.empty() || !EngineRuntime::loadSpecFile(spec_path, gpu_spec, &spec_err)) {
            std::fprintf(stderr, "[engine] --gpu requires a ModelSpec: %s (%s)\n",
                         spec_path.c_str(), spec_err.c_str());
            return 2;
        }
        EngineRuntimeOptions ropts;
        ropts.spec_path = spec_path;
        ropts.static_weights_bytes = EngineRuntime::scanStaticWeightBytes(model, &gpu_spec);
        EngineRuntime::scanExpertQuantTypes(model, gpu_spec.n_layers,
                             &ropts.expert_w_type,
                             &ropts.expert_down_w_type,
                             &ropts.expert_gate_types_by_layer,
                             &ropts.expert_down_types_by_layer);
        if (ropts.expert_w_type > 0 && ropts.expert_down_w_type == 0)
            ropts.expert_down_w_type = ropts.expert_w_type;
        if (gpu_spec.mtp.enabled && gpu_spec.mtp.n_blocks > 0) {
            EngineRuntime::scanMtpExpertQuantTypes(
                model, gpu_spec.mtp.first_block,
                &ropts.mtp_expert_gate_type, &ropts.mtp_expert_down_type);
        }
        ropts.verbose = verbose;
        runtime = std::make_unique<EngineRuntime>();
        std::string runtime_err;
        if (!runtime->initialize(gpu_spec, ropts, &runtime_err)) {
            std::fprintf(stderr, "[engine] EngineRuntime init failed: %s\n", runtime_err.c_str());
            return 2;
        }
    }

    auto engine_holder = std::make_unique<Qwen4Engine>(
        model, tok, threads, verbose, use_gpu,
        (use_gpu && !gpu_legacy) ? runtime.get() : nullptr);
    Qwen4Engine & engine = *engine_holder;
    const auto t1 = std::chrono::steady_clock::now();
    auto cleanup_runtime = [&](const std::string & stats_path) {
        if (!runtime) return;
        engine_holder.reset();
        runtime->poll();
        const std::string cleanup = runtime->statsJson();
        if (verbose)
            std::fprintf(stderr, "[w5-runtime] after engine destroy %s\n", cleanup.c_str());
        if (!stats_path.empty()) {
            std::ifstream in(stats_path);
            std::string old((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
            if (!old.empty() && old.back() == '\n') old.pop_back();
            if (!old.empty() && old.back() == '}')
                old.insert(old.size() - 1, ",\"cleanup\":" + cleanup);
            if (!old.empty() && old.back() != '\n') old += '\n';
            std::ofstream out(stats_path, std::ios::trunc);
            out << old;
        }
        runtime->shutdown();
    };
    if (verbose) {
        std::fprintf(stderr, "[engine] loaded vocab=%d layers=%d hidden=%d in %.0f ms\n",
                     tok.vocab_size(), engine.config().n_layer, engine.config().hidden,
                     std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    if (!ids_file.empty()) {
        std::ifstream f(ids_file);
        if (!f) throw std::runtime_error("cannot open --ids-file: " + ids_file);
        std::stringstream ss;
        ss << f.rdbuf();
        ids_str = ss.str();
    }
    std::vector<int> prompt_ids = !ids_str.empty() ? parse_ids(ids_str) : tok.encode(prompt);
    if (prompt_ids.empty()) throw std::runtime_error("empty prompt");
    if (verbose) {
        std::fprintf(stderr, "[engine] prompt_ids:");
        for (int id : prompt_ids) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
    }

    if (mtp_d > 0) {
        // One-time MTP private weight/state preload belongs to model init,
        // outside the first-token generation latency (lazy init remains as fallback).
        engine.mtp_preinit();
        // Greedy MTP speculative path (target authoritative; private MTP state).
        MtpStats mst;
        std::vector<int> generated;
        const auto tg0 = std::chrono::steady_clock::now();
        if (mtp_reset_check) {
            // W8-02 diagnostic: a second generation after engine.reset() plus
            // SessionManager::resetSession() must reproduce the same ids while the
            // GPU adapter stays bound and its private PM re-syncs via reconcile.
            MtpStats m1;
            std::vector<int> g1 =
                engine.generate_greedy_mtp(prompt_ids, max_tokens, mtp_d, &m1);
            std::fprintf(stderr, "[mtp-reset-check] run1 gpu_enabled=%d ids:", m1.gpu_enabled);
            for (int id : g1) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");

            engine.reset();
            if (runtime && runtime->sessions() && runtime->sessionId() >= 0)
                runtime->sessions()->resetSession(runtime->sessionId());

            generated =
                engine.generate_greedy_mtp(prompt_ids, max_tokens, mtp_d, &mst);
            std::fprintf(stderr, "[mtp-reset-check] run2 gpu_enabled=%d ids:", mst.gpu_enabled);
            for (int id : generated) std::fprintf(stderr, " %d", id);
            std::fprintf(stderr, "\n");
            const bool same_ids = (g1 == generated);
            const std::string mg = engine.mtp_gpu_stats_json();
            const bool session_valid =
                mg.find("\"session_valid\":true") != std::string::npos;
            std::fprintf(stderr,
                         "[mtp-reset-check] %s ids_match=%d gpu_enabled=%d session_valid=%d\n",
                         (same_ids && mst.gpu_enabled == 1 && session_valid) ? "PASS" : "FAIL",
                         same_ids ? 1 : 0, mst.gpu_enabled, session_valid ? 1 : 0);
        } else {
            generated =
                engine.generate_greedy_mtp(prompt_ids, max_tokens, mtp_d, &mst);
        }
        const double wall_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - tg0).count();
        for (int id : generated) {
            std::string text = tok.token_text(id);
            std::fwrite(text.data(), 1, text.size(), stdout);
        }
        std::printf("\n");
        std::fprintf(stderr, "[mtp] ids:");
        for (int id : generated) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");

        char num[1200];
        std::string js = "{\"mtp\":{";
        std::snprintf(num, sizeof(num),
            "\"enabled\":%d,\"D\":%d,\"rounds\":%d,"
            "\"drafts_proposed\":%llu,\"drafts_accepted\":%llu,\"acceptance_rate\":%.6f,"
            "\"mtp_forwards\":%llu,\"target_forwards\":%llu,\"seed_forwards\":%llu,"
            "\"mtp_ms\":%.1f,\"target_ms\":%.1f,\"total_ms\":%.1f,\"wall_ms\":%.1f,"
            "\"final_pos\":%d,\"gpu_enabled\":%d,\"gpu_forwards\":%llu,"
            "\"gpu_shadow_forwards\":%llu,\"gpu_committed_forwards\":%llu,\"ids\":[",
            mst.enabled, mst.draft_d, mst.rounds,
            (unsigned long long)mst.drafts_proposed,
            (unsigned long long)mst.drafts_accepted, mst.acceptance_rate,
            (unsigned long long)mst.mtp_forwards,
            (unsigned long long)mst.target_forwards,
            (unsigned long long)mst.seed_forwards,
            mst.mtp_ms, mst.target_ms, mst.total_ms, wall_ms, mst.final_pos,
            mst.gpu_enabled, (unsigned long long)mst.gpu_forwards,
            (unsigned long long)mst.gpu_shadow_forwards,
            (unsigned long long)mst.gpu_committed_forwards);
        js += num;
        for (size_t i = 0; i < generated.size(); ++i) {
            if (i) js += ",";
            js += std::to_string(generated[i]);
        }
        js += "]},";
        js += "\"expert\":" + engine.expert_stats_json() +
              ",\"qsa\":" + engine.qsa_stats_json() +
              ",\"gpu_chain\":" + engine.gpu_chain_stats_json() +
              ",\"mtp_gpu\":" + engine.mtp_gpu_stats_json();
        if (runtime) js += ",\"runtime\":" + runtime->statsJson();
        js += "}\n";
        std::fprintf(stderr, "[mtp] stats %s", js.c_str());
        const std::string out_path = !mtp_stats_out.empty() ? mtp_stats_out : stats_out;
        if (!out_path.empty()) {
            std::ofstream f(out_path, std::ios::trunc);
            f << js;
        }
        cleanup_runtime(out_path);
        return 0;
    }

    // W8-01 matched timing: full0 spans prompt prefill + greedy decode so it is
    // the same scope as generate_greedy_mtp's wall_ms (which prefills inside).
    const auto full0 = std::chrono::steady_clock::now();
    const std::vector<float> * last_logits = nullptr;
    for (size_t i = 0; i < prompt_ids.size(); ++i) last_logits = &engine.forward(prompt_ids[i]);
    const double prefill_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - full0).count();

    auto write_stats = [&]() {
        std::string js = "{\"expert\":" + engine.expert_stats_json() +
                         ",\"qsa\":" + engine.qsa_stats_json() +
                         ",\"gpu_chain\":" + engine.gpu_chain_stats_json();
        if (runtime) js += ",\"runtime\":" + runtime->statsJson();
        js += "}\n";
        if (!stats_out.empty()) {
            std::ofstream f(stats_out, std::ios::trunc);
            f << js;
        }
        if (verbose) std::fprintf(stderr, "[engine] stats %s", js.c_str());
    };

    if (once) {
        int best = argmax(*last_logits);
        std::printf("next_token=%d text=", best);
        std::fwrite(tok.token_text(best).data(), 1, tok.token_text(best).size(), stdout);
        std::printf("\n");
        if (!logits_out.empty()) {
            std::ofstream f(logits_out, std::ios::binary);
            f.write((const char *)last_logits->data(), (std::streamsize)(last_logits->size() * sizeof(float)));
        }
        write_stats();
        cleanup_runtime(stats_out);
        return 0;
    }

    std::vector<int> generated;
    uint64_t rng = 0x123456789abcdefULL;
    auto sample = [&](const std::vector<float> & lg) -> int {
        if (temp <= 0.0f) return argmax(lg);
        std::vector<std::pair<float, int>> v;
        v.reserve(lg.size());
        for (int i = 0; i < (int)lg.size(); ++i) v.emplace_back(lg[(size_t)i], i);
        std::partial_sort(v.begin(), v.begin() + std::min<size_t>(v.size(), 64), v.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
        float mx = v[0].first;
        double sum = 0.0;
        std::vector<float> p(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            p[i] = std::exp((v[i].first - mx) / temp);
            sum += p[i];
        }
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double r = double(rng >> 11) * (1.0 / 9007199254740992.0) * sum;
        double acc = 0.0;
        for (size_t i = 0; i < v.size(); ++i) {
            acc += p[i];
            if (r <= acc) return v[i].second;
        }
        return v.back().second;
    };

    const auto gen0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_tokens; ++step) {
        int next = sample(*last_logits);
        if (next == tok.eos_id()) break;
        generated.push_back(next);
        std::string text = tok.token_text(next);
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fflush(stdout);
        if (step + 1 < max_tokens) last_logits = &engine.forward(next);
    }
    std::printf("\n");
    if (verbose) {
        std::fprintf(stderr, "[engine] generated ids:");
        for (int id : generated) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
        const auto t2 = std::chrono::steady_clock::now();
        const double gen_ms =
            std::chrono::duration<double, std::milli>(t2 - gen0).count();
        const double full_ms =
            std::chrono::duration<double, std::milli>(t2 - full0).count();
        std::fprintf(stderr, "[prefill] wall_ms=%.1f ids=%zu\n",
                     prefill_ms, prompt_ids.size());
        std::fprintf(stderr, "[gen] wall_ms=%.1f ids=%zu (decode only)\n",
                     gen_ms, generated.size());
        std::fprintf(stderr,
                     "[gen-full] wall_ms=%.1f ids=%zu (prefill+decode; matches mtp wall_ms)\n",
                     full_ms, generated.size());
        std::fprintf(stderr, "[engine] total %.1f ms\n",
                     std::chrono::duration<double, std::milli>(t2 - t0).count());
    }
    write_stats();
    cleanup_runtime(stats_out);
    return 0;
}
