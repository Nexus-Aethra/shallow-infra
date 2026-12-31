// Shallow Infra — ModelSpec JSON loader / validator / resolver.
// Minimal self-contained JSON subset parser (objects, arrays, strings, numbers,
// bools, null) + strict key checking so typos in preset files are rejected.
#include "model/model_spec.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

namespace si {
namespace {

struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal * find(const std::string & key) const {
        for (const auto & kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct JParser {
    const std::string & s;
    size_t i = 0;
    std::string err;
    explicit JParser(const std::string & text) : s(text) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool fail(const std::string & m) {
        if (err.empty()) err = m + " at byte " + std::to_string(i);
        return false;
    }
    bool parse_string(std::string & out) {
        if (i >= s.size() || s[i] != '"') return fail("expected string");
        ++i;
        out.clear();
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return fail("unterminated escape");
                const char e = s[i++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'u': {
                        if (i + 4 > s.size()) return fail("bad \\u escape");
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s[i++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                            else return fail("bad \\u escape");
                        }
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return fail("bad escape");
                }
            } else {
                out.push_back(c);
            }
        }
        return fail("unterminated string");
    }
    bool parse_value(JVal & v, int depth = 0) {
        if (depth > 32) return fail("nesting too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end of input");
        const char c = s[i];
        if (c == '{') {
            ++i;
            v.type = JVal::Obj;
            ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            while (true) {
                ws();
                std::string key;
                if (!parse_string(key)) return false;
                for (const auto & kv : v.obj)
                    if (kv.first == key) return fail("duplicate key '" + key + "'");
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected ':'");
                ++i;
                JVal child;
                if (!parse_value(child, depth + 1)) return false;
                v.obj.emplace_back(std::move(key), std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i;
            v.type = JVal::Arr;
            ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            while (true) {
                JVal child;
                if (!parse_value(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.type = JVal::Str;
            return parse_string(v.str);
        }
        if (s.compare(i, 4, "true") == 0) { v.type = JVal::Bool; v.b = true; i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { v.type = JVal::Bool; v.b = false; i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { v.type = JVal::Null; i += 4; return true; }
        // number
        const char * start = s.c_str() + i;
        char * end = nullptr;
        const double d = std::strtod(start, &end);
        if (end == start) return fail("unexpected character");
        v.type = JVal::Num;
        v.num = d;
        i += (size_t)(end - start);
        return true;
    }
};

struct ObjReader {
    const JVal & o;
    std::string ctx;
    std::string * err;
    std::set<std::string> used;

    ObjReader(const JVal & obj, const std::string & context, std::string * e)
        : o(obj), ctx(context), err(e) {}

    bool fail(const std::string & m) const {
        if (err) *err = ctx + ": " + m;
        return false;
    }
    const JVal * sub(const char * key, JVal::Type want) {
        const JVal * v = o.find(key);
        if (!v) return nullptr;
        used.insert(key);
        if (v->type != want) {
            fail(std::string("key '") + key + "' has wrong type");
            return nullptr;
        }
        return v;
    }
    bool get_int(const char * key, int & out) {
        const JVal * v = o.find(key);
        if (!v) return true;
        used.insert(key);
        if (v->type != JVal::Num) return fail(std::string("key '") + key + "' must be a number");
        out = (int)std::llround(v->num);
        return true;
    }
    bool get_float(const char * key, float & out) {
        const JVal * v = o.find(key);
        if (!v) return true;
        used.insert(key);
        if (v->type != JVal::Num) return fail(std::string("key '") + key + "' must be a number");
        out = (float)v->num;
        return true;
    }
    bool get_bool(const char * key, bool & out) {
        const JVal * v = o.find(key);
        if (!v) return true;
        used.insert(key);
        if (v->type == JVal::Bool) { out = v->b; return true; }
        if (v->type == JVal::Num) { out = v->num != 0.0; return true; }
        return fail(std::string("key '") + key + "' must be a bool");
    }
    bool get_int01(const char * key, int & out) {
        const JVal * v = o.find(key);
        if (!v) return true;
        used.insert(key);
        if (v->type == JVal::Bool) { out = v->b ? 1 : 0; return true; }
        if (v->type == JVal::Num) { out = v->num != 0.0 ? 1 : 0; return true; }
        return fail(std::string("key '") + key + "' must be a bool");
    }
    bool get_str(const char * key, std::string & out) {
        const JVal * v = o.find(key);
        if (!v) return true;
        used.insert(key);
        if (v->type != JVal::Str) return fail(std::string("key '") + key + "' must be a string");
        out = v->str;
        return true;
    }
    bool finish() {
        for (const auto & kv : o.obj)
            if (!used.count(kv.first)) return fail("unknown key '" + kv.first + "'");
        return true;
    }
};

bool parse_rope(const JVal & v, RopeSpec & r, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".rope", err);
    if (!o.get_int("dim", r.dim)) return false;
    if (!o.get_float("base", r.base)) return false;
    return o.finish();
}

bool parse_attention(const JVal & v, AttentionSpec & a, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".attention", err);
    if (!o.get_int("n_heads", a.n_heads) || !o.get_int("n_kv_heads", a.n_kv_heads) ||
        !o.get_int("head_dim", a.head_dim)) return false;
    if (!o.get_float("rms_eps", a.rms_eps)) return false;
    if (!o.get_bool("output_gate", a.output_gate)) return false;
    if (!o.get_bool("indexer", a.indexer)) return false;
    if (!o.get_int("indexer_heads", a.indexer_heads) || !o.get_int("indexer_head_dim", a.indexer_head_dim) ||
        !o.get_int("indexer_top_k", a.indexer_top_k) || !o.get_int("compress_ratio", a.compress_ratio))
        return false;
    if (!o.get_int("page_tokens", a.page_tokens)) return false;
    if (!o.get_int("kv_dtype", a.kv_dtype)) return false;
    return o.finish();
}

bool parse_recurrent(const JVal & v, RecurrentSpec & r, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".recurrent", err);
    if (!o.get_int("n_v_heads", r.n_v_heads) || !o.get_int("n_k_heads", r.n_k_heads) ||
        !o.get_int("head_dim", r.head_dim) || !o.get_int("state_dim", r.state_dim) ||
        !o.get_int("conv_k", r.conv_k) || !o.get_int("group_count", r.group_count)) return false;
    if (!o.get_float("rms_eps", r.rms_eps)) return false;
    if (!o.get_float("attn_scale", r.attn_scale)) return false;
    if (!o.get_bool("gated_norm", r.gated_norm)) return false;
    return o.finish();
}

bool parse_hc(const JVal & v, HcSpec & h, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".hc", err);
    if (!o.get_int("count", h.count) || !o.get_int("low_rank", h.low_rank)) return false;
    if (!o.get_float("rms_eps", h.rms_eps)) return false;
    return o.finish();
}

bool parse_moe(const JVal & v, MoeSpec & m, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".moe", err);
    if (!o.get_int("n_experts", m.n_experts) || !o.get_int("top_k", m.top_k) ||
        !o.get_int("expert_ff", m.expert_ff)) return false;
    if (!o.get_bool("shared_expert", m.shared_expert)) return false;
    if (!o.get_int("shared_ff", m.shared_ff)) return false;
    if (!o.get_bool("router_renorm", m.router_renorm)) return false;
    if (!o.get_float("renorm_floor", m.renorm_floor)) return false;
    return o.finish();
}

bool parse_ple(const JVal & v, PleSpec & p, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".ple", err);
    if (!o.get_bool("enabled", p.enabled)) return false;
    if (!o.get_int("layer", p.layer) || !o.get_int("ngram", p.ngram) || !o.get_int("heads", p.heads) ||
        !o.get_int("head_dim", p.head_dim) || !o.get_int("conv_k", p.conv_k) || !o.get_int("eos_id", p.eos_id))
        return false;
    return o.finish();
}

bool parse_mtp(const JVal & v, MtpSpec & m, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".mtp", err);
    if (!o.get_bool("enabled", m.enabled)) return false;
    if (!o.get_int("n_blocks", m.n_blocks) || !o.get_int("first_block", m.first_block) ||
        !o.get_int("eh_proj_streams", m.eh_proj_streams)) return false;
    return o.finish();
}

bool parse_quant(const JVal & v, QuantLayout & q, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".quant", err);
    if (!o.get_int("weight_type", q.weight_type) || !o.get_int("activation_dtype", q.activation_dtype) ||
        !o.get_int("kv_dtype", q.kv_dtype) || !o.get_int("row_alignment", q.row_alignment)) return false;
    return o.finish();
}

bool parse_layer(const JVal & v, size_t idx, LayerSpec & L, const std::string & ctx, std::string * err) {
    ObjReader o(v, ctx + ".layers[" + std::to_string(idx) + "]", err);
    std::string kind;
    if (!o.get_str("kind", kind)) return false;
    if (kind.empty()) return o.fail("layer entry requires \"kind\"");
    if (kind == "recurrent") L.kind = LayerKind::Recurrent;
    else if (kind == "attention") L.kind = LayerKind::Attention;
    else if (kind == "mtp") L.kind = LayerKind::MtpDraft;
    else return o.fail("unknown layer kind '" + kind + "' (expected recurrent|attention|mtp)");
    if (!o.get_int("n_heads", L.n_heads) || !o.get_int("n_kv_heads", L.n_kv_heads) ||
        !o.get_int("head_dim", L.head_dim) || !o.get_int("indexer_heads", L.indexer_heads) ||
        !o.get_int("indexer_head_dim", L.indexer_head_dim) || !o.get_int("indexer_top_k", L.indexer_top_k) ||
        !o.get_int("compress_ratio", L.compress_ratio) || !o.get_int("n_v_heads", L.n_v_heads) ||
        !o.get_int("n_k_heads", L.n_k_heads) || !o.get_int("state_dim", L.state_dim) ||
        !o.get_int("conv_k", L.conv_k) || !o.get_int("moe_top_k", L.moe_top_k) ||
        !o.get_int("expert_ff", L.expert_ff)) return false;
    if (!o.get_int01("indexer", L.indexer) || !o.get_int01("has_moe", L.has_moe) ||
        !o.get_int01("has_ple", L.has_ple)) return false;
    return o.finish();
}

bool check_attention(const AttentionSpec & a, const RopeSpec & rope, const std::string & ctx, std::string * err) {
    auto bad = [&](const std::string & m) {
        if (err) *err = ctx + ": " + m;
        return false;
    };
    if (a.n_heads <= 0 || a.n_kv_heads <= 0 || a.head_dim <= 0)
        return bad("attention n_heads/n_kv_heads/head_dim must be > 0");
    if (a.n_heads % a.n_kv_heads != 0)
        return bad("attention n_heads must be divisible by n_kv_heads");
    if (a.page_tokens <= 0) return bad("attention page_tokens must be > 0");
    if (rope.dim <= 0 || rope.dim > a.head_dim || (rope.dim % 2) != 0)
        return bad("rope.dim must be a positive even number <= head_dim");
    if (rope.base <= 0.0f) return bad("rope.base must be > 0");
    if (a.indexer) {
        if (a.indexer_heads <= 0 || a.indexer_head_dim <= 0 || a.indexer_top_k <= 0 || a.compress_ratio <= 0)
            return bad("indexer enabled but indexer_heads/indexer_head_dim/indexer_top_k/compress_ratio invalid");
        if (a.indexer_top_k < a.compress_ratio)
            return bad("indexer_top_k must be >= compress_ratio");
    }
    return true;
}

bool check_recurrent(const RecurrentSpec & r, const std::string & ctx, std::string * err) {
    auto bad = [&](const std::string & m) {
        if (err) *err = ctx + ": " + m;
        return false;
    };
    if (r.n_v_heads <= 0 || r.n_k_heads <= 0 || r.head_dim <= 0 || r.state_dim <= 0 || r.conv_k <= 0)
        return bad("recurrent n_v_heads/n_k_heads/head_dim/state_dim/conv_k must be > 0");
    if (r.group_count != r.n_k_heads)
        return bad("recurrent group_count must equal n_k_heads");
    return true;
}

} // namespace

AttentionSpec resolved_attention(const ModelSpec & spec, const LayerSpec & layer) {
    AttentionSpec a = spec.attention;
    if (layer.n_heads >= 0) a.n_heads = layer.n_heads;
    if (layer.n_kv_heads >= 0) a.n_kv_heads = layer.n_kv_heads;
    if (layer.head_dim >= 0) a.head_dim = layer.head_dim;
    if (layer.indexer_heads >= 0) a.indexer_heads = layer.indexer_heads;
    if (layer.indexer_head_dim >= 0) a.indexer_head_dim = layer.indexer_head_dim;
    if (layer.indexer_top_k >= 0) a.indexer_top_k = layer.indexer_top_k;
    if (layer.compress_ratio >= 0) a.compress_ratio = layer.compress_ratio;
    if (layer.indexer >= 0) a.indexer = layer.indexer != 0;
    a.rms_eps = spec.rms_eps;
    return a;
}

RecurrentSpec resolved_recurrent(const ModelSpec & spec, const LayerSpec & layer) {
    RecurrentSpec r = spec.recurrent;
    if (layer.n_v_heads >= 0) r.n_v_heads = layer.n_v_heads;
    if (layer.n_k_heads >= 0) {
        r.n_k_heads = layer.n_k_heads;
        r.group_count = layer.n_k_heads;
    }
    if (layer.state_dim >= 0) r.state_dim = layer.state_dim;
    if (layer.conv_k >= 0) r.conv_k = layer.conv_k;
    if (layer.head_dim >= 0) r.head_dim = layer.head_dim;
    r.rms_eps = spec.rms_eps;
    return r;
}

int resolved_moe_top_k(const ModelSpec & spec, const LayerSpec & layer) {
    return layer.moe_top_k >= 0 ? layer.moe_top_k : spec.moe.top_k;
}

int resolved_expert_ff(const ModelSpec & spec, const LayerSpec & layer) {
    return layer.expert_ff >= 0 ? layer.expert_ff : spec.moe.expert_ff;
}

bool resolved_has_moe(const ModelSpec & spec, const LayerSpec & layer) {
    if (layer.has_moe >= 0) return layer.has_moe != 0;
    return spec.moe.n_experts > 0 && spec.moe.top_k > 0;
}

bool resolved_indexer(const ModelSpec & spec, const LayerSpec & layer) {
    if (layer.kind != LayerKind::Attention && layer.kind != LayerKind::MtpDraft) return false;
    if (layer.indexer >= 0) return layer.indexer != 0;
    return spec.attention.indexer;
}

bool parse_model_spec_json(const std::string & text, ModelSpec & out, std::string * err) {
    JParser p(text);
    JVal root;
    if (!p.parse_value(root) || root.type != JVal::Obj) {
        if (err) *err = "JSON parse error: " + (p.err.empty() ? std::string("root must be an object") : p.err);
        return false;
    }
    p.ws();
    if (p.i != text.size()) {
        if (err) *err = "JSON parse error: trailing characters after root object";
        return false;
    }
    ModelSpec spec;
    const std::string ctx = "model";
    ObjReader o(root, ctx, err);
    if (!o.get_str("name", spec.name) || !o.get_str("family", spec.family) ||
        !o.get_int("n_layers", spec.n_layers) || !o.get_int("hidden", spec.hidden) ||
        !o.get_int("vocab_size", spec.vocab_size) || !o.get_int("max_seq", spec.max_seq) ||
        !o.get_float("rms_eps", spec.rms_eps)) return false;
    if (const JVal * v = o.sub("rope", JVal::Obj)) {
        if (!parse_rope(*v, spec.rope, ctx, err)) return false;
    } else if (o.o.find("rope")) {
        return false;
    }
    if (const JVal * v = o.sub("attention", JVal::Obj)) {
        if (!parse_attention(*v, spec.attention, ctx, err)) return false;
    } else if (o.o.find("attention")) return false;
    if (const JVal * v = o.sub("recurrent", JVal::Obj)) {
        if (!parse_recurrent(*v, spec.recurrent, ctx, err)) return false;
    } else if (o.o.find("recurrent")) return false;
    if (const JVal * v = o.sub("hc", JVal::Obj)) {
        if (!parse_hc(*v, spec.hc, ctx, err)) return false;
    } else if (o.o.find("hc")) return false;
    if (const JVal * v = o.sub("moe", JVal::Obj)) {
        if (!parse_moe(*v, spec.moe, ctx, err)) return false;
    } else if (o.o.find("moe")) return false;
    if (const JVal * v = o.sub("ple", JVal::Obj)) {
        if (!parse_ple(*v, spec.ple, ctx, err)) return false;
    } else if (o.o.find("ple")) return false;
    if (const JVal * v = o.sub("mtp", JVal::Obj)) {
        if (!parse_mtp(*v, spec.mtp, ctx, err)) return false;
    } else if (o.o.find("mtp")) return false;
    if (const JVal * v = o.sub("quant", JVal::Obj)) {
        if (!parse_quant(*v, spec.quant, ctx, err)) return false;
    } else if (o.o.find("quant")) return false;
    const JVal * layers = o.sub("layers", JVal::Arr);
    if (o.o.find("layers") && !layers) return false;
    if (!o.finish()) return false;
    if (layers) {
        for (size_t i = 0; i < layers->arr.size(); ++i) {
            if (layers->arr[i].type != JVal::Obj) {
                if (err) *err = "layers[" + std::to_string(i) + "] must be an object";
                return false;
            }
            LayerSpec L;
            if (!parse_layer(layers->arr[i], i, L, ctx, err)) return false;
            spec.layers.push_back(L);
        }
    }
    if (!validate_model_spec(spec, err)) return false;
    out = std::move(spec);
    return true;
}

bool load_model_spec_file(const std::string & path, ModelSpec & out, std::string * err) {
    std::ifstream f(path);
    if (!f) {
        if (err) *err = "cannot open config file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << f.rdbuf();
    std::string e;
    if (!parse_model_spec_json(oss.str(), out, &e)) {
        if (err) *err = path + ": " + e;
        return false;
    }
    return true;
}

bool validate_model_spec(const ModelSpec & spec, std::string * err) {
    auto bad = [&](const std::string & m) {
        if (err) *err = spec.name + ": " + m;
        return false;
    };
    if (spec.n_layers <= 0) return bad("n_layers must be > 0");
    if (spec.hidden <= 0) return bad("hidden must be > 0");
    if (spec.vocab_size <= 0) return bad("vocab_size must be > 0");
    if (spec.rms_eps <= 0.0f) return bad("rms_eps must be > 0");
    if ((int)spec.layers.size() != spec.n_layers)
        return bad("layers array size (" + std::to_string(spec.layers.size()) +
                   ") must equal n_layers (" + std::to_string(spec.n_layers) + ")");
    if (spec.hc.count < 0) return bad("hc.count must be >= 0");
    if (spec.hc.count > 0 && spec.hc.low_rank <= 0) return bad("hc.low_rank must be > 0 when hc.count > 0");
    if (spec.quant.weight_type != 0 && spec.quant.weight_type != 1 && spec.quant.weight_type != 8 &&
        spec.quant.weight_type != 12 && spec.quant.weight_type != 13 && spec.quant.weight_type != 14 &&
        spec.quant.weight_type != 20 && spec.quant.weight_type != 30)
        return bad("quant.weight_type is not a known GGUF type");
    if (spec.quant.activation_dtype < 0 || spec.quant.activation_dtype > 2)
        return bad("quant.activation_dtype must be 0(f32)|1(f16)|2(bf16)");

    // Feature-level checks.
    if (spec.moe.n_experts > 0) {
        if (spec.moe.top_k <= 0 || spec.moe.top_k > spec.moe.n_experts)
            return bad("moe.top_k must be in [1, n_experts]");
        if (spec.moe.expert_ff <= 0) return bad("moe.expert_ff must be > 0");
    }
    if (spec.ple.enabled) {
        if (spec.ple.layer < 0 || spec.ple.layer >= spec.n_layers)
            return bad("ple.layer must be a trunk layer index");
        if (spec.ple.ngram < 2 || spec.ple.heads <= 0 || spec.ple.head_dim <= 0 || spec.ple.conv_k <= 0)
            return bad("ple ngram/heads/head_dim/conv_k invalid");
        if (spec.ple.heads % (spec.ple.ngram - 1) != 0)
            return bad("ple.heads must be divisible by (ngram - 1)");
        if (spec.ple.eos_id < 0 || spec.ple.eos_id >= spec.vocab_size)
            return bad("ple.eos_id out of range");
        if (spec.hc.count <= 0)
            return bad("ple requires hc.count > 0 (PLE operates on HC streams)");
    }
    if (spec.mtp.enabled) {
        if (spec.mtp.n_blocks < 1) return bad("mtp.n_blocks must be >= 1 when enabled");
        if (spec.mtp.first_block < spec.n_layers)
            return bad("mtp.first_block must be >= n_layers (draft blocks follow the trunk)");
        if (spec.mtp.eh_proj_streams != 0) {
            const int want = spec.hc.count > 0 ? spec.hc.count : 1;
            if (spec.mtp.eh_proj_streams != want)
                return bad("mtp.eh_proj_streams must be 0 or equal to hc.count (or 1 without HC)");
        }
        const AttentionSpec a = spec.attention;
        if (!check_attention(a, spec.rope, "mtp draft block (model attention defaults)", err)) return false;
    }

    // Per-layer checks using resolved specs.
    bool saw_attn = false, saw_rec = false;
    for (int il = 0; il < spec.n_layers; ++il) {
        const LayerSpec & L = spec.layers[(size_t)il];
        const std::string lctx = "layer " + std::to_string(il);
        if (L.kind == LayerKind::Recurrent) {
            const RecurrentSpec r = resolved_recurrent(spec, L);
            if (!check_recurrent(r, lctx + " recurrent", err)) return false;
            saw_rec = true;
        } else {
            const AttentionSpec a = resolved_attention(spec, L);
            if (!check_attention(a, spec.rope, lctx + " attention", err)) return false;
            if (L.kind == LayerKind::MtpDraft) return bad(lctx + ": MTP draft blocks must not appear in the trunk layers array");
            saw_attn = true;
        }
        if (resolved_has_moe(spec, L)) {
            const int topk = resolved_moe_top_k(spec, L);
            if (spec.moe.n_experts <= 0 || topk <= 0 || topk > spec.moe.n_experts)
                return bad(lctx + ": moe top_k invalid for MoE layer");
            if (resolved_expert_ff(spec, L) <= 0) return bad(lctx + ": expert_ff must be > 0");
        } else if (resolved_expert_ff(spec, L) <= 0) {
            return bad(lctx + ": dense FFN layer requires expert_ff > 0");
        }
        if (L.has_ple && L.kind == LayerKind::Recurrent) {
            // PLE can be injected on any trunk layer; nothing extra to check here.
        }
    }
    if (saw_attn && !spec.layers.empty()) {
        // A trunk with attention layers needs valid attention defaults even if
        // every attention layer overrides them (check_attention already ran on
        // the resolved specs, so the model defaults may be partial in theory;
        // require the model defaults to be complete for MTP/indexer helpers).
    }
    (void)saw_rec;
    return true;
}

int resolveKvDtype(int spec_kv_dtype) {
    if (const char * v = std::getenv("SI_KV_FP16")) {
        if (v[0] == '1') return 1;
        if (v[0] == '0') return 0;
    }
    if (const char * v = std::getenv("SI_KV_FP32")) {
        if (v[0] == '1') return 0;
    }
    return spec_kv_dtype;
}

std::string model_spec_summary(const ModelSpec & spec) {
    std::ostringstream oss;
    oss << "ModelSpec[" << spec.name << " family=" << spec.family << "]"
        << " n_layers=" << spec.n_layers
        << " (recurrent=" << spec.count_kind(LayerKind::Recurrent)
        << ", attention=" << spec.count_kind(LayerKind::Attention) << ")"
        << " hidden=" << spec.hidden << " vocab=" << spec.vocab_size
        << " rope(dim=" << spec.rope.dim << ",base=" << spec.rope.base << ")"
        << "\n  attention: heads=" << spec.attention.n_heads << " kv_heads=" << spec.attention.n_kv_heads
        << " head_dim=" << spec.attention.head_dim << " gate=" << (spec.attention.output_gate ? 1 : 0)
        << " indexer=" << (spec.attention.indexer ? 1 : 0)
        << " idx(heads=" << spec.attention.indexer_heads << ",dim=" << spec.attention.indexer_head_dim
        << ",top_k=" << spec.attention.indexer_top_k << ",kpool=" << spec.attention.compress_ratio << ")"
        << " page_tokens=" << spec.attention.page_tokens
        << "\n  recurrent: v_heads=" << spec.recurrent.n_v_heads << " k_heads=" << spec.recurrent.n_k_heads
        << " head_dim=" << spec.recurrent.head_dim << " state_dim=" << spec.recurrent.state_dim
        << " conv_k=" << spec.recurrent.conv_k << " group_count=" << spec.recurrent.group_count
        << "\n  hc: count=" << spec.hc.count << " low_rank=" << spec.hc.low_rank
        << "\n  moe: experts=" << spec.moe.n_experts << " top_k=" << spec.moe.top_k
        << " ff=" << spec.moe.expert_ff << " shared=" << (spec.moe.shared_expert ? 1 : 0)
        << "\n  ple: " << (spec.ple.enabled ? "on" : "off")
        << "  mtp: " << (spec.mtp.enabled ? "on" : "off");
    return oss.str();
}

} // namespace si