// Shallow Infra — Qwen4 GPT-2 byte-level BPE tokenizer (qwen4 / ignore_merges).
#pragma once

#include <algorithm>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/gguf.hpp"

namespace si {

class Tokenizer {
public:
    explicit Tokenizer(const GgufModel & model) {
        init_byte_maps();
        const auto & meta = model.meta();

        auto it_tok = meta.find("tokenizer.ggml.tokens");
        auto it_merge = meta.find("tokenizer.ggml.merges");
        if (it_tok == meta.end() || it_tok->second.kind != MetaVal::ARR_STRING)
            throw std::runtime_error("tokenizer.ggml.tokens missing");
        if (it_merge == meta.end() || it_merge->second.kind != MetaVal::ARR_STRING)
            throw std::runtime_error("tokenizer.ggml.merges missing");
        const auto & toks = it_tok->second.as;
        const auto & merges = it_merge->second.as;

        id_to_text_.resize(toks.size());
        id_to_mapped_.resize(toks.size());
        vocab_.reserve(toks.size() * 2);
        for (size_t i = 0; i < toks.size(); ++i) {
            // The stored token string is already UTF-8 of GPT-2 byte-mapped code points.
            id_to_mapped_[i] = toks[i];
            id_to_text_[i] = unmap_token(toks[i]);
            vocab_.emplace(toks[i], (int)i);
        }

        merge_rank_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            const std::string & m = merges[i];
            size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            std::string key = m.substr(0, sp) + '\0' + m.substr(sp + 1);
            merge_rank_.emplace(std::move(key), (int)i);
        }

        // Control / user-defined tokens are matched literally as single tokens
        // during encode (e.g. <|im_start|>, <think>, </think>), mirroring how
        // the model's chat template emits them.
        auto add_special = [&](size_t idx, const std::string & text) {
            SpecialSeq seq;
            seq.cps = utf8_to_cps(text);
            seq.id = (int)idx;
            if (!seq.cps.empty()) special_seqs_.push_back(std::move(seq));
        };
        auto it_type = meta.find("tokenizer.ggml.token_type");
        const bool have_type =
            it_type != meta.end() &&
            (it_type->second.kind == MetaVal::ARR_INT ||
             it_type->second.kind == MetaVal::ARR_UINT);
        if (have_type) {
            const size_t n = std::min(toks.size(),
                it_type->second.kind == MetaVal::ARR_INT
                    ? it_type->second.ai.size() : it_type->second.au.size());
            for (size_t i = 0; i < n; ++i) {
                const int ty = it_type->second.kind == MetaVal::ARR_INT
                    ? (int)it_type->second.ai[i] : (int)it_type->second.au[i];
                // 3 = CONTROL, 4 = USER_DEFINED
                if (ty == 3 || ty == 4) add_special(i, id_to_text_[i]);
            }
        } else {
            for (size_t i = 0; i < toks.size(); ++i) {
                const std::string & mapped = toks[i];
                const bool pipe_special =
                    mapped.size() >= 4 && mapped[0] == '<' && mapped[1] == '|' &&
                    mapped.compare(mapped.size() - 2, 2, "|>") == 0;
                if (pipe_special || id_to_text_[i] == "<think>" ||
                    id_to_text_[i] == "</think>")
                    add_special(i, id_to_text_[i]);
            }
        }
        std::stable_sort(special_seqs_.begin(), special_seqs_.end(),
            [](const SpecialSeq & a, const SpecialSeq & b) {
                if (a.cps.size() != b.cps.size()) return a.cps.size() > b.cps.size();
                return a.id < b.id;
            });

        auto it_eos = meta.find("tokenizer.ggml.eos_token_id");
        eos_id_ = it_eos == meta.end() ? 248046 : (int)it_eos->second.as_u64();
        auto it_pad = meta.find("tokenizer.ggml.padding_token_id");
        pad_id_ = it_pad == meta.end() ? 248044 : (int)it_pad->second.as_u64();
        auto it_ple_eos = meta.find("qwen4exp.ple.eos_token_id");
        ple_eos_id_ = it_ple_eos == meta.end() ? pad_id_ : (int)it_ple_eos->second.as_u64();
    }

    int vocab_size() const { return (int)id_to_text_.size(); }
    int eos_id() const { return eos_id_; }
    int padding_id() const { return pad_id_; }
    int ple_eos_id() const { return ple_eos_id_; }

    // Raw token bytes as visible text (for diagnostics and final output).
    const std::string & token_text(int id) const { return id_to_text_.at((size_t)id); }
    const std::string & token_mapped(int id) const { return id_to_mapped_.at((size_t)id); }

    int token_id(const std::string & mapped_text) const {
        auto it = vocab_.find(mapped_text);
        return it == vocab_.end() ? -1 : it->second;
    }

    std::string decode(const std::vector<int> & ids) const {
        std::string out;
        for (int id : ids) out += token_text(id);
        return out;
    }

    std::vector<int> encode(const std::string & text) const {
        std::vector<int> out;
        auto cps = utf8_to_cps(text);
        size_t i = 0;
        while (i < cps.size()) {
            bool matched_special = false;
            for (const SpecialSeq & sp : special_seqs_) {
                if (i + sp.cps.size() > cps.size()) continue;
                if (std::equal(sp.cps.begin(), sp.cps.end(), cps.begin() + (ptrdiff_t)i)) {
                    out.push_back(sp.id);
                    i += sp.cps.size();
                    matched_special = true;
                    break;
                }
            }
            if (matched_special) continue;
            // Fallback for tokenizers without token_type metadata.
            if (cps[i] == '<' && i + 1 < cps.size() && cps[i + 1] == '|') {
                size_t j = i + 2;
                while (j + 1 < cps.size() && !(cps[j] == '|' && cps[j + 1] == '>')) ++j;
                if (j + 1 < cps.size()) {
                    std::string mapped;
                    for (size_t k = i; k <= j + 1; ++k) mapped += raw_cp_to_mapped(cps[k]);
                    auto it = vocab_.find(mapped);
                    if (it != vocab_.end()) {
                        out.push_back(it->second);
                        i = j + 2;
                        continue;
                    }
                }
            }
            size_t end = next_piece(cps, i);
            if (end == i) end = i + 1;
            // Raw UTF-8 bytes of this piece -> byte-mapped string.
            std::string mapped;
            for (size_t k = i; k < end; ++k) mapped += raw_cp_to_mapped(cps[k]);
            encode_piece(mapped, out);
            i = end;
        }
        return out;
    }

private:
    static void init_byte_maps() {
        static bool done = false;
        if (done) return;
        bool in_bs[256] = {};
        for (int b = 33; b <= 126; ++b) in_bs[b] = true;
        for (int b = 161; b <= 172; ++b) in_bs[b] = true;
        for (int b = 174; b <= 255; ++b) in_bs[b] = true;
        uint32_t next = 256;
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = 0xFFFF;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = in_bs[b] ? (uint32_t)b : next++;
            byte_to_cp[b] = cp;
            if (cp < 512) cp_to_byte[cp] = (uint16_t)b;
        }
        done = true;
    }

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static std::vector<uint32_t> utf8_to_cps(const std::string & s) {
        std::vector<uint32_t> out;
        size_t i = 0;
        while (i < s.size()) {
            uint8_t c = (uint8_t)s[i];
            uint32_t cp;
            size_t n;
            if (c < 0x80) { cp = c; n = 1; }
            else if ((c >> 5) == 0x6 && i + 1 < s.size()) {
                cp = ((c & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F); n = 2;
            } else if ((c >> 4) == 0xE && i + 2 < s.size()) {
                cp = ((c & 0x0F) << 12) | (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F); n = 3;
            } else if ((c >> 3) == 0x1E && i + 3 < s.size()) {
                cp = ((c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3F) << 12) |
                     (((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint8_t)s[i + 3] & 0x3F); n = 4;
            } else { cp = 0xFFFD; n = 1; }
            out.push_back(cp);
            i += n;
        }
        return out;
    }

    // Encode one raw Unicode code point as UTF-8, then map each byte via GPT-2 byte->unicode.
    static std::string raw_cp_to_mapped(uint32_t cp) {
        std::string raw = cp_to_utf8(cp);
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char b : raw) out += cp_to_utf8(byte_to_cp[b]);
        return out;
    }

    static std::string unmap_token(const std::string & mapped) {
        std::string out;
        auto cps = utf8_to_cps(mapped);
        for (uint32_t cp : cps) {
            if (cp < 512 && cp_to_byte[cp] != 0xFFFF) {
                out.push_back((char)cp_to_byte[cp]);
            } else {
                out += cp_to_utf8(cp);
            }
        }
        return out;
    }

    static bool is_ascii_alpha(uint32_t c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
    static bool is_ascii_digit(uint32_t c) { return c >= '0' && c <= '9'; }
    static bool is_space_cp(uint32_t c) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') return true;
        if (c == 0x0085 || c == 0x00A0 || c == 0x3000) return true;
        if (c >= 0x2000 && c <= 0x200A) return true;
        return false;
    }
    static bool is_punct_or_symbol_cp(uint32_t c) {
        if (c < 0x80) return !is_ascii_alpha(c) && !is_ascii_digit(c) && !is_space_cp(c);
        // Common punctuation / symbol blocks (CJK punctuation, general punctuation, full-width forms).
        if (c >= 0x2000 && c <= 0x206F) return true;
        if (c >= 0x2E00 && c <= 0x2E7F) return true;
        if (c >= 0x3000 && c <= 0x303F) return true;
        if (c >= 0xFE10 && c <= 0xFE6F) return true;
        if (c >= 0xFF00 && c <= 0xFF65) return true;
        if (c >= 0x1F000 && c <= 0x1FAFF) return true;
        return false;
    }
    static bool is_letter_or_mark(uint32_t c) {
        if (is_ascii_alpha(c)) return true;
        if (c >= 0x80 && !is_space_cp(c) && !is_punct_or_symbol_cp(c) && !is_ascii_digit(c)) return true;
        return false;
    }
    static bool is_contraction_prefix(const std::vector<uint32_t> & cps, size_t i) {
        if (i + 1 >= cps.size() || cps[i] != '\'') return false;
        auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
        uint32_t a = lower(cps[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return true;
        if (i + 2 < cps.size()) {
            uint32_t b = lower(cps[i + 2]);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return true;
        }
        return false;
    }
    static size_t contraction_len(const std::vector<uint32_t> & cps, size_t i) {
        auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
        uint32_t a = lower(cps[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        return 3;
    }

    // Returns the exclusive end index (in code points) of the next QWEN35 pretoken.
    static size_t next_piece(const std::vector<uint32_t> & cps, size_t i) {
        const size_t n = cps.size();
        if (is_contraction_prefix(cps, i)) return i + contraction_len(cps, i);

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_or_mark(cps[i])) {
            size_t j = i + 1;
            while (j < n && is_letter_or_mark(cps[j])) ++j;
            return j;
        }
        if (cps[i] != '\r' && cps[i] != '\n' && !is_ascii_digit(cps[i])) {
            if (i + 1 < n && is_letter_or_mark(cps[i + 1])) {
                size_t j = i + 2;
                while (j < n && is_letter_or_mark(cps[j])) ++j;
                return j;
            }
        }

        // \p{N}
        if (is_ascii_digit(cps[i])) return i + 1;

        //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (cps[i] == ' ' && i + 1 < n && !is_space_cp(cps[i + 1]) &&
            !is_letter_or_mark(cps[i + 1]) && !is_ascii_digit(cps[i + 1])) {
            size_t j = i + 2;
            while (j < n && !is_space_cp(cps[j]) && !is_letter_or_mark(cps[j]) && !is_ascii_digit(cps[j])) ++j;
            while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
            return j;
        }
        if (!is_space_cp(cps[i]) && !is_letter_or_mark(cps[i]) && !is_ascii_digit(cps[i])) {
            size_t j = i + 1;
            while (j < n && !is_space_cp(cps[j]) && !is_letter_or_mark(cps[j]) && !is_ascii_digit(cps[j])) ++j;
            while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
            return j;
        }

        // whitespace branches: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_space_cp(cps[i])) {
            size_t j = i;
            size_t last_nl = SIZE_MAX;
            while (j < n && is_space_cp(cps[j])) {
                if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                ++j;
            }
            if (last_nl != SIZE_MAX) return last_nl + 1;
            return j;
        }
        return i + 1;
    }

    void encode_piece(const std::string & mapped, std::vector<int> & out) const {
        auto whole = vocab_.find(mapped);
        if (whole != vocab_.end()) {
            out.push_back(whole->second);
            return;
        }
        // Split into UTF-8 code point strings (symbols).
        std::vector<std::string> syms;
        size_t p = 0;
        while (p < mapped.size()) {
            uint8_t c = (uint8_t)mapped[p];
            size_t len = 1;
            if ((c >> 5) == 0x6) len = 2;
            else if ((c >> 4) == 0xE) len = 3;
            else if ((c >> 3) == 0x1E) len = 4;
            if (p + len > mapped.size()) len = mapped.size() - p;
            syms.push_back(mapped.substr(p, len));
            p += len;
        }
        // Standard BPE: repeatedly merge the adjacent pair with the lowest rank.
        while (syms.size() > 1) {
            int best_rank = INT32_MAX;
            int best_pos = -1;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                std::string key = syms[k] + '\0' + syms[k + 1];
                auto it = merge_rank_.find(key);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = (int)k;
                }
            }
            if (best_pos < 0) break;
            std::string merged = syms[best_pos] + syms[best_pos + 1];
            syms[best_pos] = merged;
            syms.erase(syms.begin() + best_pos + 1);
        }
        for (const auto & s : syms) {
            auto it = vocab_.find(s);
            if (it != vocab_.end()) {
                out.push_back(it->second);
            } else {
                // Fallback: encode raw bytes of the symbol one byte at a time.
                std::string raw = unmap_token(s);
                for (unsigned char b : raw) {
                    std::string one = cp_to_utf8(byte_to_cp[b]);
                    auto jt = vocab_.find(one);
                    if (jt != vocab_.end()) out.push_back(jt->second);
                }
            }
        }
    }

    inline static uint32_t byte_to_cp[256];
    inline static uint16_t cp_to_byte[512];
    struct SpecialSeq {
        std::vector<uint32_t> cps;
        int id = -1;
    };
    std::vector<SpecialSeq> special_seqs_;
    std::vector<std::string> id_to_text_;
    std::vector<std::string> id_to_mapped_;
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<std::string, int> merge_rank_;
    int eos_id_ = 248046;
    int pad_id_ = 248044;
    int ple_eos_id_ = 248044;
};

} // namespace si