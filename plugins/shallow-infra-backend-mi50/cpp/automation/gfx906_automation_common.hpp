// Shared helpers for MI50 backend automation op adapters.
#pragma once

#include "runtime/backend_automation.hpp"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

namespace si {
namespace mi50 {
namespace detail {

inline bool fail(std::string * err, const std::string & msg) {
    if (err) *err = msg;
    return false;
}

inline bool getAttr(const ModelOpDesc & op, const char * key, std::string * out) {
    auto it = op.attrs.find(key);
    if (it == op.attrs.end() || it->second.empty()) {
        return false;
    }
    *out = it->second;
    return true;
}

inline bool getI64(const ModelOpDesc & op, const char * key, int64_t * out,
            std::string * err) {
    std::string raw;
    if (!getAttr(op, key, &raw)) return fail(err, std::string("missing attr ") + key);
    errno = 0;
    char * end = nullptr;
    const long long v = std::strtoll(raw.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        return fail(err, std::string("invalid integer attr ") + key + ": " + raw);
    }
    *out = static_cast<int64_t>(v);
    return true;
}

inline bool getInt(const ModelOpDesc & op, const char * key, int * out,
            std::string * err) {
    int64_t v = 0;
    if (!getI64(op, key, &v, err)) return false;
    if (v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max()) {
        return fail(err, std::string("integer attr out of range: ") + key);
    }
    *out = static_cast<int>(v);
    return true;
}

inline bool getU64(const ModelOpDesc & op, const char * key, uint64_t * out,
            std::string * err) {
    std::string raw;
    if (!getAttr(op, key, &raw)) return fail(err, std::string("missing attr ") + key);
    if (raw[0] == '-') {
        return fail(err, std::string("negative unsigned attr ") + key);
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(raw.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        return fail(err, std::string("invalid unsigned attr ") + key + ": " + raw);
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

inline bool getF32(const ModelOpDesc & op, const char * key, float * out,
            std::string * err) {
    std::string raw;
    if (!getAttr(op, key, &raw)) return fail(err, std::string("missing attr ") + key);
    errno = 0;
    char * end = nullptr;
    const float v = std::strtof(raw.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) {
        return fail(err, std::string("invalid float attr ") + key + ": " + raw);
    }
    *out = v;
    return true;
}

inline bool getOptInt(const ModelOpDesc & op, const char * key, int * out,
               int fallback, std::string * err) {
    auto it = op.attrs.find(key);
    if (it == op.attrs.end()) {
        *out = fallback;
        return true;
    }
    return getInt(op, key, out, err);
}

inline bool getOptU64(const ModelOpDesc & op, const char * key, uint64_t * out,
               uint64_t fallback, std::string * err) {
    auto it = op.attrs.find(key);
    if (it == op.attrs.end()) {
        *out = fallback;
        return true;
    }
    return getU64(op, key, out, err);
}

inline bool getOptF32(const ModelOpDesc & op, const char * key, float * out,
               float fallback, std::string * err) {
    auto it = op.attrs.find(key);
    if (it == op.attrs.end()) {
        *out = fallback;
        return true;
    }
    return getF32(op, key, out, err);
}

inline bool expectedInputs(const ModelOpDesc & op, size_t min_count, size_t max_count,
                    std::string * err) {
    if (op.inputs.size() < min_count || op.inputs.size() > max_count) {
        return fail(err, "op '" + op.name + "' expects " +
                             std::to_string(min_count) +
                             (min_count == max_count ? "" : ".." + std::to_string(max_count)) +
                             " inputs, got " + std::to_string(op.inputs.size()));
    }
    return true;
}

inline bool expectedOutputs(const ModelOpDesc & op, size_t count, std::string * err) {
    if (op.outputs.size() != count) {
        return fail(err, "op '" + op.name + "' expects " +
                             std::to_string(count) + " outputs, got " +
                             std::to_string(op.outputs.size()));
    }
    return true;
}

inline bool refNonZero(const BackendTensorRef * ref, const char * what, std::string * err) {
    if (!ref || !ref->device_ptr || ref->bytes == 0) {
        return fail(err, std::string("tensor ") + what + " is null/empty");
    }
    return true;
}

inline bool refMinBytes(const BackendTensorRef * ref, uint64_t min_bytes,
                 const char * what, std::string * err) {
    if (!refNonZero(ref, what, err)) return false;
    if (ref->bytes < min_bytes) {
        return fail(err, std::string("tensor ") + what + " too small: have " +
                             std::to_string(ref->bytes) + ", need " +
                             std::to_string(min_bytes));
    }
    return true;
}

inline bool mulBytes(uint64_t elems, uint64_t elem_size, uint64_t * out) {
    if (elem_size != 0 && elems > UINT64_MAX / elem_size) return false;
    *out = elems * elem_size;
    return true;
}

inline bool validQuantType(int w_type) {
    return w_type == 0 || w_type == 1 || w_type == 30 || w_type == 8 ||
           w_type == 12 || w_type == 13 || w_type == 14;
}

} // namespace detail
} // namespace mi50
} // namespace si
