// Host-free Clevis plugin ABI harness for F-FINAL-01.
//
// It dlopen()s the real release plugin, calls clevis_plugin_entry()/create()/
// invoke() exactly like a minimal in-process host, and runs a 16-token greedy
// generation.  No live Clevis host, shared-memory bridge, or network is used.
#include "../../common/cpp/clevis_plugin.hpp"

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace cp = clevis::plugin;

namespace {

struct PluginApiV1 {
    cp::PluginApi api{};
    void * handle = nullptr;
};

std::vector<uint8_t> make_request(uint64_t id, const std::string & service,
                                  const std::string & method,
                                  const std::vector<uint8_t> & payload) {
    cp::Writer w;
    w.u32(cp::RPC_VERSION);
    w.u64(id);
    w.string(service);
    w.string(method);
    w.bytes(payload);
    return w.out;
}

std::vector<uint8_t> invoke(cp::PluginApi & api, void * instance,
                            const std::vector<uint8_t> & request) {
    // The generation response includes the complete runtime pool report.  Use
    // a generous one-shot buffer so the host-free harness does not invoke a
    // stateful generation RPC repeatedly just to discover its length.
    std::vector<uint8_t> response(16u * 1024u * 1024u);
    size_t len = response.size();
    const int rc = api.invoke(instance, request.data(), request.size(),
                             response.data(), response.size(), &len);
    if (rc != cp::STATUS_OK) {
        std::cerr << "plugin invoke failed rc=" << rc
                  << " cap=" << response.size() << " len=" << len << "\n";
        if (len > 0 && len <= response.size()) {
            std::cerr.write(reinterpret_cast<const char *>(response.data()),
                            static_cast<std::streamsize>(len));
            std::cerr << "\n";
        }
        std::exit(2);
    }
    response.resize(len);
    cp::Reader r(response.data(), response.size());
    const uint32_t version = r.u32();
    const uint64_t id = r.u64();
    const bool ok = r.u8() != 0;
    std::vector<uint8_t> payload = r.bytes();
    const uint8_t error_tag = r.u8();
    if (version != cp::RPC_VERSION || id == 0) {
        std::cerr << "bad response header version=" << version << " id=" << id << "\n";
        std::exit(2);
    }
    if (!ok || error_tag != 0) {
        std::string err;
        if (error_tag != 0) {
            const std::string code = r.string();
            const std::string message = r.string();
            err = code + ": " + message;
        }
        std::cerr << "plugin RPC error: " << err << "\n";
        std::exit(3);
    }
    return payload;
}

std::string json_string_field(const std::string & j, const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return {};
    p += needle.size();
    while (p < j.size() && (j[p] == ' ' || j[p] == ':' || j[p] == '\t')) ++p;
    if (p >= j.size() || j[p] != '"') return {};
    ++p;
    std::string out;
    while (p < j.size() && j[p] != '"') {
        if (j[p] == '\\' && p + 1 < j.size()) {
            char e = j[++p];
            if (e == 'n') out.push_back('\n');
            else if (e == 't') out.push_back('\t');
            else if (e == 'r') out.push_back('\r');
            else out.push_back(e);
        } else {
            out.push_back(j[p]);
        }
        ++p;
    }
    return out;
}

long long json_int_field(const std::string & j, const std::string & key,
                         size_t from = 0) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle, from);
    if (p == std::string::npos) return -1;
    p += needle.size();
    while (p < j.size() && (j[p] == ' ' || j[p] == ':' || j[p] == '\t')) ++p;
    try { return std::stoll(j.substr(p)); } catch (...) { return -1; }
}

std::vector<int> json_int_array_after(const std::string & j, const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return {};
    p = j.find('[', p);
    if (p == std::string::npos) return {};
    const size_t end = j.find(']', p);
    if (end == std::string::npos) return {};
    std::vector<int> ids;
    size_t q = p + 1;
    while (q < end) {
        while (q < end && (j[q] == ' ' || j[q] == ',' || j[q] == '\n' || j[q] == '\r')) ++q;
        if (q >= end) break;
        try {
            size_t used = 0;
            int v = std::stoi(j.substr(q, end - q), &used);
            ids.push_back(v);
            q += used;
        } catch (...) { ++q; }
    }
    return ids;
}

void require(bool condition, const std::string & message) {
    if (!condition) {
        std::cerr << "ASSERT FAIL: " << message << "\n";
        std::exit(4);
    }
}

} // namespace

int main(int argc, char ** argv) {
    const std::string so_path = argc > 1 ? argv[1] :
        "/home/wpp/si-wt/w5/plugins/shallow-infra-qwen4-core/build/clevis-plugin/"
        "libclevis_shallow_infra_qwen4_core.so";
    const std::string model_dir = argc > 2 ? argv[2] :
        "/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL";
    const std::string expected_text =
        " Paris. The capital of France is not London. Therefore, the capital of France";
    const std::vector<int> expected_ids = {
        11751, 13, 561, 6511, 314, 9338, 369, 524, 6924, 13,
        14833, 11, 279, 6511, 314, 9338
    };

    void * handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
        std::cerr << "dlopen failed: " << dlerror() << "\n";
        return 2;
    }
    auto entry = reinterpret_cast<cp::PluginApi (*)()>(
        dlsym(handle, "clevis_plugin_entry"));
    auto descriptor = reinterpret_cast<cp::PluginDescriptor * (*)()>(
        dlsym(handle, "clevis_plugin_descriptor"));
    require(entry != nullptr, "missing clevis_plugin_entry");
    require(descriptor != nullptr, "missing clevis_plugin_descriptor");
    cp::PluginDescriptor * desc = descriptor();
    require(desc != nullptr && desc->abi_version == cp::ABI_VERSION, "descriptor ABI");

    cp::PluginApi api = entry();
    require(api.create && api.invoke && api.destroy, "PluginApi callbacks");
    cp::HostApi host{};
    host.abi_version = cp::ABI_VERSION;
    const std::string config = "{\"model_dir\":\"" + model_dir +
                               "\",\"gpu\":true,\"threads\":10}";
    void * instance = api.create(&host, nullptr,
                                 reinterpret_cast<const uint8_t *>(config.data()),
                                 config.size());
    require(instance != nullptr, "plugin create failed");

    const std::string service = "/shallow-infra/qwen4-core";
    const std::string request_json =
        "{\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"gpu\":true}";
    std::vector<uint8_t> payload(request_json.begin(), request_json.end());
    std::vector<uint8_t> request = make_request(1, service, "step", payload);
    std::vector<uint8_t> response = invoke(api, instance, request);
    const std::string json(response.begin(), response.end());
    std::cout << json << "\n";

    require(json.find("\"modular_chain\":true") != std::string::npos,
            "gpu_chain.modular_chain must be true");
    require(json.find("\"runtime\":{") != std::string::npos,
            "runtime stats must be present after runtime injection");
    const long long compute_ops = json_int_field(json, "compute_ops");
    const long long expert_plans = json_int_field(json, "w4_expert_plans");
    const long long cpu_matvec = json_int_field(json, "cpu_matvec_calls");
    const long long predictor_compared = json_int_field(json, "compared");
    const long long predictor_hits = json_int_field(json, "hits");
    const long long predictor_prefetch_loads = json_int_field(json, "prefetch_loads");
    const long long qsa_queries = json_int_field(json, "queries");
    require(compute_ops > 0, "compute_ops > 0");
    require(expert_plans > 0, "w4_expert_plans > 0");
    require(cpu_matvec == 0, "W4 path must not run duplicate CPU matvec router");
    require(predictor_compared > 0, "predictor.compared > 0");
    require(predictor_hits > 0, "predictor.hits > 0");
    require(predictor_prefetch_loads >= 0, "predictor.prefetch_loads present");
    require(qsa_queries > 0, "top-level qsa.queries backfilled > 0");
    require(json.find("\"enabled\":true") != std::string::npos,
            "top-level expert.enabled must be true");

    const std::vector<int> ids = json_int_array_after(json, "ids");
    require(ids == expected_ids, "plugin generated ids match standalone baseline");
    const std::string text = json_string_field(json, "text");
    require(text == expected_text, "plugin generated text matches standalone baseline");

    api.destroy(instance);
    dlclose(handle);
    std::cout << "PLUGIN_PATH_HARNESS_PASS ids=" << ids.size()
              << " compute_ops=" << compute_ops
              << " w4_expert_plans=" << expert_plans
              << " predictor_compared=" << predictor_compared
              << " predictor_hits=" << predictor_hits
              << " predictor_prefetch_loads=" << predictor_prefetch_loads
              << " qsa_queries=" << qsa_queries
              << " cpu_matvec_calls=" << cpu_matvec << "\n";
    return 0;
}
