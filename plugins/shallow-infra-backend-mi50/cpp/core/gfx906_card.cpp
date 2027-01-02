// MI50 per-card identity + device binding C ABI (part of the backend plugin).
#include "core/mi50_card_api.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace {
std::mutex g_cfg_mu;
int g_card_index = 0;
bool g_configured = false;

std::string trim(const char * raw) {
    if (!raw) return {};
    std::string s(raw);
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

int parse_card_index(const char * config, bool & explicit_cfg) {
    explicit_cfg = false;
    std::string s = trim(config);
    // Clevis host passes "{}" for plugins with no persisted config; treat
    // empty JSON objects/null as an unspecified card so the default/env
    // binding path applies.
    if (s == "{}" || s == "[]" || s == "null") s.clear();
    if (s.empty()) {
        const char * env = std::getenv("SI_MI50_CARD_INDEX");
        if (env && *env) {
            s = trim(env);
            explicit_cfg = true;
        }
    } else {
        explicit_cfg = true;
    }
    if (s.empty()) return 0;
    // Accept both numeric ("1") and keyed ("card=1", JSON {"card":1}) forms.
    bool all_digits = true;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) { all_digits = false; break; }
    }
    if (all_digits) {
        char * end = nullptr;
        long v = std::strtol(s.c_str(), &end, 10);
        if (end == s.c_str() || v < 0 || v > 1024) return -1;
        return static_cast<int>(v);
    }
    const char * key = std::strstr(s.c_str(), "card");
    if (!key) return -1;
    const char * p = key;
    while (*p && !std::isdigit(static_cast<unsigned char>(*p))) ++p;
    if (!*p) return -1;
    char * end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p || v < 0 || v > 1024) return -1;
    return static_cast<int>(v);
}
}  // namespace

extern "C" uint32_t si_mi50_card_abi_version(void) { return SI_MI50_CARD_API_VERSION; }

extern "C" int si_mi50_card_configure(const char * config) {
    bool explicit_cfg = false;
    const int idx = parse_card_index(config, explicit_cfg);
    if (idx < 0) return -1;
    std::lock_guard<std::mutex> lock(g_cfg_mu);
    // One backend .so/process binds exactly one physical card.  An empty
    // config must not overwrite a binding already established by a per-card
    // Clevis instance; a conflicting explicit card is rejected.
    if (!explicit_cfg && g_configured) return 0;
    if (g_configured && g_card_index != idx) return -2;
    g_card_index = idx;
    g_configured = true;
    return si_hip_gfx906_set_device(idx);
}

extern "C" int si_mi50_card_device_index(void) {
    std::lock_guard<std::mutex> lock(g_cfg_mu);
    return g_card_index;
}

extern "C" const char * si_mi50_card_identity_json(void) {
    static thread_local char buf[256];
    const int idx = si_mi50_card_device_index();
    std::snprintf(buf, sizeof(buf),
                  "{\"plugin\":\"shallow-infra-backend-mi50\",\"card_index\":%d,"
                  "\"instance_per_card\":true,\"abi_version\":%u}",
                  idx, static_cast<unsigned>(SI_MI50_CARD_API_VERSION));
    return buf;
}
