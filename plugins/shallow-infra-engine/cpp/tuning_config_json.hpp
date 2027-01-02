// JSON (de)serialization for the Qwen4 model plugin MTP tuning config struct.
// Field names mirror si_model_qwen4_config_t so the engine config RPC and a
// future UI can exchange the struct without a separate schema.
#pragma once

#include "plugin/model_qwen4_api.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace si_engine_tuning {

inline std::string format_config(const si_model_qwen4_config_t & c) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
        "{\"mtp_verify_share_experts\":%d,\"mtp_verify_cell_reuse\":%d,"
        "\"mtp_seed_f16\":%d,\"mtp_seed_bf16\":%d,\"mtp_seed_threads\":%d}",
        static_cast<int>(c.mtp_verify_share_experts),
        static_cast<int>(c.mtp_verify_cell_reuse),
        static_cast<int>(c.mtp_seed_f16),
        static_cast<int>(c.mtp_seed_bf16),
        static_cast<int>(c.mtp_seed_threads));
    return buf;
}

namespace detail {

inline bool set_error(std::string * err, const std::string & msg) {
    if (err) *err = msg;
    return false;
}

class Cursor {
  public:
    explicit Cursor(const std::string & s) : s_(s) {}
    void ws() {
        while (p_ < s_.size() &&
               std::isspace(static_cast<unsigned char>(s_[p_])))
            ++p_;
    }
    bool at_end() { ws(); return p_ >= s_.size(); }
    bool eat(char c) {
        ws();
        if (p_ >= s_.size() || s_[p_] != c) return false;
        ++p_;
        return true;
    }
    bool peek(char c) { ws(); return p_ < s_.size() && s_[p_] == c; }
    bool read_string(std::string & out) {
        ws();
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                const char e = s_[p_++];
                switch (e) {
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool read_scalar(std::string & out) {
        ws();
        out.clear();
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == ',' || c == '}' || c == ']' ||
                std::isspace(static_cast<unsigned char>(c)))
                break;
            out.push_back(c);
            ++p_;
        }
        return !out.empty();
    }
    bool skip_value() {
        ws();
        if (p_ >= s_.size()) return false;
        if (s_[p_] == '"') return skip_string();
        if (s_[p_] == '{' || s_[p_] == '[') {
            const char open = s_[p_];
            const char close = open == '{' ? '}' : ']';
            size_t depth = 0;
            while (p_ < s_.size()) {
                const char c = s_[p_];
                if (c == '"') {
                    if (!skip_string()) return false;
                    continue;
                }
                ++p_;
                if (c == open) ++depth;
                else if (c == close && --depth == 0) return true;
            }
            return false;
        }
        std::string tmp;
        return read_scalar(tmp);
    }

  private:
    bool skip_string() {
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                ++p_;
            } else if (c == '"') {
                return true;
            }
        }
        return false;
    }

    const std::string & s_;
    size_t p_ = 0;
};

inline bool parse_flag(const std::string & raw, int32_t & dst,
                       const std::string & key, std::string * err) {
    if (raw == "true" || raw == "1") {
        dst = 1;
        return true;
    }
    if (raw == "false" || raw == "0") {
        dst = 0;
        return true;
    }
    return set_error(err, key + " must be 0/1 or true/false");
}

inline bool parse_threads(const std::string & raw, int32_t & dst,
                          const std::string & key, std::string * err) {
    if (raw.empty()) return set_error(err, key + " must be an integer");
    char * end = nullptr;
    const long v = std::strtol(raw.c_str(), &end, 10);
    if (!end || *end != '\0')
        return set_error(err, key + " must be an integer");
    if (v < 0 || v > 64) return set_error(err, key + " must be in 0..64");
    dst = static_cast<int32_t>(v);
    return true;
}

inline bool parse_object(Cursor & c, si_model_qwen4_config_t & cfg,
                         std::string * err, bool nested) {
    if (!c.eat('{')) return set_error(err, "config payload must be a JSON object");
    if (c.eat('}')) return true;
    while (true) {
        std::string key;
        if (!c.read_string(key))
            return set_error(err, "config keys must be strings");
        if (!c.eat(':'))
            return set_error(err, "missing ':' after config key: " + key);
        if (key == "config" && c.peek('{')) {
            if (nested)
                return set_error(err, "nested config object is too deep");
            if (!parse_object(c, cfg, err, true)) return false;
        } else if (key == "ok" || key == "struct_size" || key == "version") {
            if (!c.skip_value())
                return set_error(err, "invalid value for " + key);
        } else {
            std::string raw;
            if (c.peek('"')) {
                if (!c.read_string(raw))
                    return set_error(err, "invalid string value for " + key);
            } else if (!c.read_scalar(raw)) {
                return set_error(err, "invalid value for " + key);
            }
            if (key == "mtp_seed_threads") {
                if (!parse_threads(raw, cfg.mtp_seed_threads, key, err))
                    return false;
            } else {
                int32_t * dst = nullptr;
                if (key == "mtp_verify_share_experts")
                    dst = &cfg.mtp_verify_share_experts;
                else if (key == "mtp_verify_cell_reuse")
                    dst = &cfg.mtp_verify_cell_reuse;
                else if (key == "mtp_seed_f16")
                    dst = &cfg.mtp_seed_f16;
                else if (key == "mtp_seed_bf16")
                    dst = &cfg.mtp_seed_bf16;
                if (!dst)
                    return set_error(err, "unknown config field: " + key);
                if (!parse_flag(raw, *dst, key, err)) return false;
            }
        }
        if (c.eat(',')) continue;
        if (c.eat('}')) return true;
        return set_error(err, "expected ',' or '}' in config JSON");
    }
}

}  // namespace detail

// Applies fields present in `text` (flat object or {"config": {...}}) onto cfg.
// Returns false with *err on malformed JSON / unknown fields / bad values.
inline bool parse_config_patch(const std::string & text,
                               si_model_qwen4_config_t & cfg,
                               std::string * err) {
    if (text.empty()) return detail::set_error(err, "config payload is empty");
    detail::Cursor c(text);
    if (!detail::parse_object(c, cfg, err, false)) return false;
    if (!c.at_end()) return detail::set_error(err, "trailing data after config JSON");
    return true;
}

}  // namespace si_engine_tuning
