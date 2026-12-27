#include "engine_runtime.hpp"
#include "gguf.hpp"
#include "qwen4.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <system_error>
#include <string>
#include <vector>

using namespace si;

static void usage() {
    std::fprintf(stderr,
        "Usage: shallow-infra-engine --model-dir DIR --prompt TEXT [--max-tokens N] [--threads T]\n"
        "                           [--ids id1,id2,...] [--ids-file FILE] [--verbose] [--temp F]\n"
        "                           [--once] [--logits-out FILE] [--gpu]\n"
        "                           [--mtp D] [--mtp-stats-out FILE]\n");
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

static void scanExpertQuantTypes(const GgufModel & model, int n_layers,
                                 int * gate_type, int * down_type,
                                 std::vector<int> * gate_by_layer,
                                 std::vector<int> * down_by_layer) {
    if (!gate_type || !down_type) return;
    if (gate_by_layer) gate_by_layer->assign(static_cast<size_t>(std::max(0, n_layers)), 0);
    if (down_by_layer) down_by_layer->assign(static_cast<size_t>(std::max(0, n_layers)), 0);
    // Pool geometry must fit the worst layer.  Qwen4 uses Q4_K/Q5_K gate/up in
    // early layers and Q5_K later, while down is Q5_K then Q6_K.  GGUF type
    // enum values are ordered by increasing quant family for these K types.
    for (const auto * t : model.all_tensors()) {
        if (!t) continue;
        const int ty = static_cast<int>(t->type);
        int layer = -1;
        if (const auto pos = t->name.find("blk."); pos != std::string::npos) {
            try { layer = std::stoi(t->name.substr(pos + 4)); } catch (...) { layer = -1; }
        }
        const bool gu = t->name.find("ffn_gate_exps.weight") != std::string::npos ||
                        t->name.find("ffn_up_exps.weight") != std::string::npos;
        const bool down = t->name.find("ffn_down_exps.weight") != std::string::npos;
        if (gu) {
            *gate_type = std::max(*gate_type, ty);
            if (gate_by_layer && layer >= 0 && layer < n_layers)
                (*gate_by_layer)[static_cast<size_t>(layer)] =
                    std::max((*gate_by_layer)[static_cast<size_t>(layer)], ty);
        }
        if (down) {
            *down_type = std::max(*down_type, ty);
            if (down_by_layer && layer >= 0 && layer < n_layers)
                (*down_by_layer)[static_cast<size_t>(layer)] =
                    std::max((*down_by_layer)[static_cast<size_t>(layer)], ty);
        }
    }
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
    std::vector<std::string> shards;
    for (int i = 1; i <= 2; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "-0000%d-of-00002.gguf", i);
        const std::string suffix(buf);
        bool found = false;
        for (const std::string & path : files) {
            if (path.size() >= suffix.size() &&
                path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0) {
                shards.push_back(path);
                found = true;
                break;
            }
        }
        if (!found) throw std::runtime_error("missing GGUF shard *" + suffix + " in " + model_dir);
    }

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
        scanExpertQuantTypes(model, gpu_spec.n_layers, &ropts.expert_w_type,
                             &ropts.expert_down_w_type,
                             &ropts.expert_gate_types_by_layer,
                             &ropts.expert_down_types_by_layer);
        if (ropts.expert_w_type > 0 && ropts.expert_down_w_type == 0)
            ropts.expert_down_w_type = ropts.expert_w_type;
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
        // Greedy MTP speculative path (target authoritative; private MTP state).
        MtpStats mst;
        const auto tg0 = std::chrono::steady_clock::now();
        std::vector<int> generated =
            engine.generate_greedy_mtp(prompt_ids, max_tokens, mtp_d, &mst);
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

        char num[1024];
        std::string js = "{\"mtp\":{";
        std::snprintf(num, sizeof(num),
            "\"enabled\":%d,\"D\":%d,\"rounds\":%d,"
            "\"drafts_proposed\":%llu,\"drafts_accepted\":%llu,\"acceptance_rate\":%.6f,"
            "\"mtp_forwards\":%llu,\"target_forwards\":%llu,\"seed_forwards\":%llu,"
            "\"mtp_ms\":%.1f,\"target_ms\":%.1f,\"total_ms\":%.1f,\"wall_ms\":%.1f,"
            "\"final_pos\":%d,\"ids\":[",
            mst.enabled, mst.draft_d, mst.rounds,
            (unsigned long long)mst.drafts_proposed,
            (unsigned long long)mst.drafts_accepted, mst.acceptance_rate,
            (unsigned long long)mst.mtp_forwards,
            (unsigned long long)mst.target_forwards,
            (unsigned long long)mst.seed_forwards,
            mst.mtp_ms, mst.target_ms, mst.total_ms, wall_ms, mst.final_pos);
        js += num;
        for (size_t i = 0; i < generated.size(); ++i) {
            if (i) js += ",";
            js += std::to_string(generated[i]);
        }
        js += "]},";
        js += "\"expert\":" + engine.expert_stats_json() +
              ",\"qsa\":" + engine.qsa_stats_json() +
              ",\"gpu_chain\":" + engine.gpu_chain_stats_json();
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

    const std::vector<float> * last_logits = nullptr;
    for (size_t i = 0; i < prompt_ids.size(); ++i) last_logits = &engine.forward(prompt_ids[i]);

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
        std::fprintf(stderr, "[engine] total %.1f ms\n",
                     std::chrono::duration<double, std::milli>(t2 - t0).count());
    }
    write_stats();
    cleanup_runtime(stats_out);
    return 0;
}
