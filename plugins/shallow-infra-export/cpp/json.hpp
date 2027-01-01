// Minimal self-contained JSON value / parser / serializer for the
// shallow-infra-export plugin. Header-only, C++17, no third-party deps.
#ifndef SI_EXPORT_JSON_HPP
#define SI_EXPORT_JSON_HPP

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace si_export {

struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool bool_value = false;
  bool number_is_int = false;
  long long int_value = 0;
  double number_value = 0.0;
  std::string string_value;
  std::vector<Json> array_value;
  std::map<std::string, Json> object_value;

  static Json null() { return Json(); }
  static Json boolean(bool v) {
    Json j;
    j.type = Type::Bool;
    j.bool_value = v;
    return j;
  }
  static Json integer(long long v) {
    Json j;
    j.type = Type::Number;
    j.number_is_int = true;
    j.int_value = v;
    j.number_value = static_cast<double>(v);
    return j;
  }
  static Json number(double v) {
    Json j;
    j.type = Type::Number;
    j.number_is_int = false;
    j.number_value = v;
    j.int_value = static_cast<long long>(v);
    return j;
  }
  static Json string(std::string v) {
    Json j;
    j.type = Type::String;
    j.string_value = std::move(v);
    return j;
  }
  static Json array() {
    Json j;
    j.type = Type::Array;
    return j;
  }
  static Json object() {
    Json j;
    j.type = Type::Object;
    return j;
  }

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  bool has(const std::string& key) const {
    return type == Type::Object &&
           object_value.find(key) != object_value.end();
  }
  const Json* find(const std::string& key) const {
    if (type != Type::Object) return nullptr;
    auto it = object_value.find(key);
    return it == object_value.end() ? nullptr : &it->second;
  }
  Json& set(const std::string& key, Json value) {
    if (type != Type::Object) {
      type = Type::Object;
      object_value.clear();
    }
    object_value[key] = std::move(value);
    return *this;
  }
  void push(Json value) {
    if (type != Type::Array) {
      type = Type::Array;
      array_value.clear();
    }
    array_value.push_back(std::move(value));
  }

  std::string as_string(const std::string& fallback = "") const {
    return type == Type::String ? string_value : fallback;
  }
  long long as_int(long long fallback = 0) const {
    if (type != Type::Number) return fallback;
    return number_is_int ? int_value : static_cast<long long>(number_value);
  }
  double as_double(double fallback = 0.0) const {
    if (type != Type::Number) return fallback;
    return number_is_int ? static_cast<double>(int_value) : number_value;
  }
  bool as_bool(bool fallback = false) const {
    return type == Type::Bool ? bool_value : fallback;
  }

  std::string get_string(const std::string& key,
                         const std::string& fallback = "") const {
    const Json* v = find(key);
    return v && v->type == Type::String ? v->string_value : fallback;
  }
  long long get_int(const std::string& key, long long fallback = 0) const {
    const Json* v = find(key);
    return v && v->type == Type::Number ? v->as_int(fallback) : fallback;
  }
  double get_double(const std::string& key, double fallback = 0.0) const {
    const Json* v = find(key);
    return v && v->type == Type::Number ? v->as_double(fallback) : fallback;
  }
  bool get_bool(const std::string& key, bool fallback = false) const {
    const Json* v = find(key);
    return v && v->type == Type::Bool ? v->bool_value : fallback;
  }
};

inline std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

namespace json_detail {

inline void dump_into(const Json& v, std::string& out) {
  switch (v.type) {
    case Json::Type::Null:
      out += "null";
      break;
    case Json::Type::Bool:
      out += v.bool_value ? "true" : "false";
      break;
    case Json::Type::Number:
      if (v.number_is_int) {
        out += std::to_string(v.int_value);
      } else if (std::isfinite(v.number_value)) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", v.number_value);
        out += buf;
      } else {
        out += "null";
      }
      break;
    case Json::Type::String:
      out.push_back('"');
      out += json_escape(v.string_value);
      out.push_back('"');
      break;
    case Json::Type::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.array_value.size(); ++i) {
        if (i) out.push_back(',');
        dump_into(v.array_value[i], out);
      }
      out.push_back(']');
      break;
    case Json::Type::Object:
      out.push_back('{');
      {
        bool first = true;
        for (const auto& kv : v.object_value) {
          if (!first) out.push_back(',');
          first = false;
          out.push_back('"');
          out += json_escape(kv.first);
          out += "\":";
          dump_into(kv.second, out);
        }
      }
      out.push_back('}');
      break;
  }
}

class Parser {
 public:
  Parser(const std::string& text, std::string* error)
      : text_(text), error_(error) {}

  bool parse(Json& out) {
    out = Json::null();
    skip_ws();
    if (!parse_value(out, 0)) return false;
    skip_ws();
    if (pos_ != text_.size()) return fail("unexpected trailing data");
    return true;
  }

 private:
  const std::string& text_;
  std::string* error_;
  size_t pos_ = 0;
  static constexpr int kMaxDepth = 128;

  bool fail(const std::string& message) {
    if (error_ != nullptr) {
      *error_ = message + " at byte " + std::to_string(pos_);
    }
    return false;
  }

  void skip_ws() {
    while (pos_ < text_.size()) {
      char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool consume(const char* literal) {
    const size_t n = std::strlen(literal);
    if (text_.compare(pos_, n, literal) != 0) return false;
    pos_ += n;
    return true;
  }

  bool parse_value(Json& out, int depth) {
    if (depth > kMaxDepth) return fail("JSON nesting too deep");
    skip_ws();
    if (pos_ >= text_.size()) return fail("unexpected end of JSON");
    char c = text_[pos_];
    if (c == 'n') {
      if (!consume("null")) return fail("invalid literal");
      out = Json::null();
      return true;
    }
    if (c == 't') {
      if (!consume("true")) return fail("invalid literal");
      out = Json::boolean(true);
      return true;
    }
    if (c == 'f') {
      if (!consume("false")) return fail("invalid literal");
      out = Json::boolean(false);
      return true;
    }
    if (c == '"') {
      std::string s;
      if (!parse_string(s)) return false;
      out = Json::string(std::move(s));
      return true;
    }
    if (c == '[') return parse_array(out, depth);
    if (c == '{') return parse_object(out, depth);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
    return fail("unexpected character in JSON");
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7f) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
      out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
      out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
  }

  bool parse_hex4(uint32_t& out) {
    if (pos_ + 4 > text_.size()) return fail("truncated unicode escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = text_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return fail("invalid unicode escape");
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out) {
    if (pos_ >= text_.size() || text_[pos_] != '"') return fail("expected string");
    ++pos_;
    out.clear();
    while (pos_ < text_.size()) {
      char c = text_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return fail("control character in string");
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= text_.size()) return fail("truncated escape");
      char e = text_[pos_++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(cp)) return false;
          if (cp >= 0xd800 && cp <= 0xdbff) {
            if (pos_ + 2 <= text_.size() && text_[pos_] == '\\' &&
                text_[pos_ + 1] == 'u') {
              pos_ += 2;
              uint32_t low = 0;
              if (!parse_hex4(low)) return false;
              if (low >= 0xdc00 && low <= 0xdfff) {
                cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
              } else {
                append_utf8(out, 0xfffd);
                cp = low;
              }
            } else {
              cp = 0xfffd;
            }
          } else if (cp >= 0xdc00 && cp <= 0xdfff) {
            cp = 0xfffd;
          }
          append_utf8(out, cp);
          break;
        }
        default:
          return fail("unknown escape sequence");
      }
    }
    return fail("unterminated string");
  }

  bool parse_number(Json& out) {
    const size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
    if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
      return fail("invalid number");
    }
    if (text_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    bool fp = false;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      fp = true;
      ++pos_;
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
        return fail("invalid fractional number");
      }
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      fp = true;
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
        return fail("invalid exponent");
      }
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    const std::string token = text_.substr(start, pos_ - start);
    if (!fp) {
      errno = 0;
      char* end = nullptr;
      long long v = std::strtoll(token.c_str(), &end, 10);
      if (errno == 0 && end != nullptr && *end == '\0') {
        out = Json::integer(v);
        return true;
      }
    }
    errno = 0;
    char* end = nullptr;
    double d = std::strtod(token.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(d)) {
      return fail("invalid number value");
    }
    out = Json::number(d);
    return true;
  }

  bool parse_array(Json& out, int depth) {
    ++pos_;  // '['
    out = Json::array();
    skip_ws();
    if (pos_ < text_.size() && text_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      Json item;
      if (!parse_value(item, depth + 1)) return false;
      out.array_value.push_back(std::move(item));
      skip_ws();
      if (pos_ >= text_.size()) return fail("unterminated array");
      if (text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (text_[pos_] == ']') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or ']' in array");
    }
  }

  bool parse_object(Json& out, int depth) {
    ++pos_;  // '{'
    out = Json::object();
    skip_ws();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_string(key)) return false;
      skip_ws();
      if (pos_ >= text_.size() || text_[pos_] != ':') {
        return fail("expected ':' after object key");
      }
      ++pos_;
      Json value;
      if (!parse_value(value, depth + 1)) return false;
      out.object_value[std::move(key)] = std::move(value);
      skip_ws();
      if (pos_ >= text_.size()) return fail("unterminated object");
      if (text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (text_[pos_] == '}') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or '}' in object");
    }
  }
};

}  // namespace json_detail

inline std::string json_dump(const Json& v) {
  std::string out;
  json_detail::dump_into(v, out);
  return out;
}

inline bool json_parse(const std::string& text, Json& out,
                       std::string* error = nullptr) {
  std::string local_error;
  json_detail::Parser parser(text, error ? error : &local_error);
  return parser.parse(out);
}

}  // namespace si_export

#endif  // SI_EXPORT_JSON_HPP
