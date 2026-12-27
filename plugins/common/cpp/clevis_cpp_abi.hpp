// Unified pure-C++17 Clevis plugin ABI scaffolding for Shallow Infra.
//
// This is the shared, replaceable native entry template used by every
// shallow-infra Clevis plugin.  It implements:
//   * Clevis plugin ABI v6 (PluginDescriptor size 104 B, PluginApi vtable),
//   * the only supported HostApi table range 11..=11 (all legacy ranges are
//     rejected by the v11 host),
//   * the minimal bincode v1 RpcRequest/RpcResponse/RpcError wire codec used
//     by the in-process Clevis transport,
//   * the two mandated C exports clevis_plugin_descriptor / clevis_plugin_entry.
//
// The per-plugin generated SDK header (produced by
// `clevis sdk generate --lang cpp`) supplies PLUGIN_ID / PLUGIN_VERSION /
// INTERFACE_HASH / STATE_SCHEMA and the ServerHandler base class.  A plugin
// only implements `Handler::handle(service, method, payload)` and a static
// `Handler::create(config)` factory, then invokes CLEVIS_CPP_PLUGIN_ENTRY.
//
// The generated SDK currently emits types/Transport/ServerHandler only; this
// header is the native ABI runtime that the Clevis side's future unified C++
// entry template is expected to replace (same descriptor/ABI contract).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace clevis::cppabi {

inline constexpr uint32_t kAbiVersion = 6;
// Clevis HostApi v11 is the sole accepted table (ABI v6).  The v11 host
// rejects api_min < 11 and any range that does not reach 11.
inline constexpr uint32_t kApiMin = 11;
inline constexpr uint32_t kApiMax = 11;
inline constexpr uint64_t kCapSync = 1ULL << 0;
inline constexpr uint32_t kRpcVersion = 1;

inline constexpr int kStatusOk = 0;
inline constexpr int kStatusBufferTooSmall = 1;
inline constexpr int kStatusError = 2;

// ---------------------------------------------------------------------------
// ABI layouts (must match crates/foundation/clevis-abi/src/lib.rs)
// ---------------------------------------------------------------------------

struct HostApiHead {
  uint32_t abi_version;
};

struct PluginDescriptor {
  uint32_t descriptor_size;
  uint32_t abi_version;
  uint64_t interface_hash;
  uint32_t api_min;
  uint32_t api_max;
  uint64_t capabilities;
  const uint8_t* plugin_id_ptr;
  std::size_t plugin_id_len;
  const uint8_t* version_ptr;
  std::size_t version_len;
  uint8_t artifact_hash[32];
  uint32_t state_schema_version;
  uint32_t reserved;
};

struct PluginApi {
  uint32_t abi_version;
  void* (*create)(const void* host_api, void* host_ctx,
                 const uint8_t* config_ptr, std::size_t config_len);
  int (*invoke)(void* instance, const uint8_t* request_ptr,
                std::size_t request_len, uint8_t* response_ptr,
                std::size_t response_cap, std::size_t* response_len);
  int (*health)(void* instance);
  void (*deactivate)(void* instance);
  void (*destroy)(void* instance);
  int (*stream)(void* instance, const uint8_t* request_ptr,
                std::size_t request_len, uint8_t* response_ptr,
                std::size_t response_cap, std::size_t* response_len);
  int (*migrate_state)(void* instance, uint32_t from_schema,
                       uint32_t to_schema, const uint8_t* input_ptr,
                       std::size_t input_len, uint8_t* response_ptr,
                       std::size_t response_cap, std::size_t* response_len);
};

static_assert(sizeof(PluginDescriptor) == 104, "PluginDescriptor layout drift");

// ---------------------------------------------------------------------------
// bincode v1 codec (fixed-int, little-endian; byte vectors are u64-length)
// ---------------------------------------------------------------------------

struct RpcError {
  std::string code;
  std::string message;
};

struct RpcRequest {
  uint32_t version = 0;
  uint64_t id = 0;
  std::string service;
  std::string method;
  std::vector<uint8_t> payload;
};

class RpcFailure : public std::runtime_error {
 public:
  std::string code;
  RpcFailure(std::string error_code, std::string msg)
      : std::runtime_error(std::move(msg)), code(std::move(error_code)) {}
};

class BincodeReader {
 public:
  BincodeReader(const uint8_t* data, std::size_t size)
      : data_(data), size_(size) {}

  bool ok() const { return ok_; }

  uint8_t read_u8() {
    require(1);
    return ok_ ? data_[offset_++] : 0;
  }
  uint32_t read_u32() {
    require(4);
    if (!ok_) return 0;
    uint32_t value = 0;
    std::memcpy(&value, data_ + offset_, sizeof(value));
    offset_ += sizeof(value);
    return value;
  }
  uint64_t read_u64() {
    require(8);
    if (!ok_) return 0;
    uint64_t value = 0;
    std::memcpy(&value, data_ + offset_, sizeof(value));
    offset_ += sizeof(value);
    return value;
  }
  std::vector<uint8_t> read_bytes() {
    const uint64_t len = read_u64();
    if (!ok_ || len > static_cast<uint64_t>(size_ - offset_)) {
      ok_ = false;
      return {};
    }
    std::vector<uint8_t> out(data_ + offset_, data_ + offset_ + len);
    offset_ += static_cast<std::size_t>(len);
    return out;
  }
  std::string read_string() {
    const auto bytes = read_bytes();
    if (!ok_) return {};
    return std::string(bytes.begin(), bytes.end());
  }

 private:
  void require(std::size_t count) {
    if (!ok_) return;
    if (count > size_ - offset_) ok_ = false;
  }
  const uint8_t* data_;
  std::size_t size_;
  std::size_t offset_ = 0;
  bool ok_ = true;
};

inline void append_u8(std::vector<uint8_t>& out, uint8_t value) {
  out.push_back(value);
}
inline void append_u32(std::vector<uint8_t>& out, uint32_t value) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), p, p + sizeof(value));
}
inline void append_u64(std::vector<uint8_t>& out, uint64_t value) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), p, p + sizeof(value));
}
inline void append_bytes(std::vector<uint8_t>& out, const uint8_t* data,
                         std::size_t len) {
  append_u64(out, static_cast<uint64_t>(len));
  if (len > 0) out.insert(out.end(), data, data + len);
}
inline void append_string(std::vector<uint8_t>& out, const std::string& value) {
  append_bytes(out, reinterpret_cast<const uint8_t*>(value.data()), value.size());
}
inline void append_error(std::vector<uint8_t>& out, const RpcError& error) {
  append_string(out, error.code);
  append_string(out, error.message);
}

inline RpcRequest decode_request(const uint8_t* data, std::size_t len) {
  BincodeReader reader(data, len);
  RpcRequest request;
  request.version = reader.read_u32();
  request.id = reader.read_u64();
  request.service = reader.read_string();
  request.method = reader.read_string();
  request.payload = reader.read_bytes();
  if (!reader.ok()) throw RpcFailure("DECODE", "invalid bincode RpcRequest");
  return request;
}

inline std::vector<uint8_t> encode_response(const RpcRequest& request,
                                            const std::vector<uint8_t>& payload,
                                            const RpcError* error) {
  std::vector<uint8_t> out;
  out.reserve(32 + payload.size() + (error ? error->code.size() +
                                                error->message.size() + 24
                                          : 1));
  append_u32(out, kRpcVersion);
  append_u64(out, request.id);
  append_u8(out, error ? 0 : 1);  // Result Ok=1 / Err=0
  if (error) {
    append_bytes(out, nullptr, 0);  // empty Ok payload
    append_u8(out, 1);              // Err variant
    append_error(out, *error);
  } else {
    append_bytes(out, payload.data(), payload.size());
    append_u8(out, 0);
  }
  return out;
}

inline std::vector<uint8_t> encode_result_error(const RpcError& error) {
  std::vector<uint8_t> out;
  append_u32(out, 1);  // Err variant
  append_error(out, error);
  return out;
}

inline int write_buffer(const std::vector<uint8_t>& bytes, uint8_t* response_ptr,
                        std::size_t response_cap, std::size_t* response_len) {
  if (response_len == nullptr) return kStatusError;
  *response_len = bytes.size();
  if (bytes.size() > response_cap) return kStatusBufferTooSmall;
  if (response_ptr != nullptr && !bytes.empty())
    std::memcpy(response_ptr, bytes.data(), bytes.size());
  return kStatusOk;
}

inline std::string trim_ascii(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

}  // namespace clevis::cppabi

// ---------------------------------------------------------------------------
// Entry macro: defines the descriptor, ABI vtable and the two C exports.
// Handler must provide:
//   static Handler* create(const std::string& config);
//   std::vector<uint8_t> handle(const std::string& service,
//                               const std::string& method,
//                               const std::vector<uint8_t>& payload);
//   (optional) ~Handler();
// ---------------------------------------------------------------------------
#define CLEVIS_CPP_PLUGIN_ENTRY(Handler, PluginId, Version, InterfaceHash, StateSchema) \
  namespace {                                                                              \
  const std::string kPluginIdString = (PluginId);                                         \
  const std::string kPluginVersionString = (Version);                                     \
  const clevis::cppabi::PluginDescriptor kDescriptor = {                                  \
      static_cast<uint32_t>(sizeof(clevis::cppabi::PluginDescriptor)),                   \
      clevis::cppabi::kAbiVersion,                                                        \
      (InterfaceHash),                                                                    \
      clevis::cppabi::kApiMin,                                                            \
      clevis::cppabi::kApiMax,                                                            \
      clevis::cppabi::kCapSync,                                                           \
      reinterpret_cast<const uint8_t*>(kPluginIdString.data()),                          \
      kPluginIdString.size(),                                                             \
      reinterpret_cast<const uint8_t*>(kPluginVersionString.data()),                     \
      kPluginVersionString.size(),                                                        \
      {},                                                                                 \
      (StateSchema),                                                                      \
      0};                                                                                 \
                                                                                          \
  void* abi_create(const void* host_api, void* host_ctx,                                 \
                   const uint8_t* config_ptr, std::size_t config_len) {                  \
    (void)host_ctx;                                                                       \
    try {                                                                                 \
      if (host_api == nullptr) return nullptr;                                             \
      if (config_len > 0 && config_ptr == nullptr) return nullptr;                        \
      if (reinterpret_cast<const clevis::cppabi::HostApiHead*>(host_api)->abi_version !=  \
          clevis::cppabi::kAbiVersion) {                                                   \
        return nullptr;                                                                   \
      }                                                                                   \
      std::string raw;                                                                    \
      if (config_len > 0)                                                                 \
        raw.assign(reinterpret_cast<const char*>(config_ptr), config_len);                \
      return Handler::create(clevis::cppabi::trim_ascii(raw));                             \
    } catch (...) {                                                                       \
      return nullptr;                                                                     \
    }                                                                                     \
  }                                                                                       \
  int abi_invoke(void* instance, const uint8_t* request_ptr, std::size_t request_len,     \
                 uint8_t* response_ptr, std::size_t response_cap,                         \
                 std::size_t* response_len) {                                              \
    if (instance == nullptr || response_len == nullptr ||                                 \
        (request_len > 0 && request_ptr == nullptr)) return clevis::cppabi::kStatusError; \
    auto* handler = static_cast<Handler*>(instance);                                      \
    clevis::cppabi::RpcRequest request;                                                   \
    std::vector<uint8_t> bytes;                                                           \
    try {                                                                                 \
      request = clevis::cppabi::decode_request(request_ptr, request_len);                \
      auto payload = handler->handle(request.service, request.method, request.payload);   \
      bytes = clevis::cppabi::encode_response(request, payload, nullptr);                 \
    } catch (const clevis::cppabi::RpcFailure& failure) {                                 \
      try {                                                                               \
        clevis::cppabi::RpcError error{failure.code, failure.what()};                     \
        bytes = clevis::cppabi::encode_response(request, {}, &error);                     \
      } catch (...) { return clevis::cppabi::kStatusError; }                              \
    } catch (const std::exception& error) {                                               \
      try {                                                                               \
        clevis::cppabi::RpcError rpc_error{"PLUGIN", error.what()};                        \
        bytes = clevis::cppabi::encode_response(request, {}, &rpc_error);                 \
      } catch (...) { return clevis::cppabi::kStatusError; }                              \
    } catch (...) {                                                                       \
      try {                                                                               \
        clevis::cppabi::RpcError rpc_error{"PLUGIN", "plugin panicked"};                  \
        bytes = clevis::cppabi::encode_response(request, {}, &rpc_error);                 \
      } catch (...) { return clevis::cppabi::kStatusError; }                              \
    }                                                                                     \
    return clevis::cppabi::write_buffer(bytes, response_ptr, response_cap, response_len);\
  }                                                                                       \
  int abi_health(void* instance) { return instance != nullptr ? 0 : 2; }                  \
  void abi_deactivate(void* instance) { (void)instance; }                                \
  void abi_destroy(void* instance) { delete static_cast<Handler*>(instance); }            \
  int abi_stream(void* instance, const uint8_t* request_ptr, std::size_t request_len,     \
                 uint8_t* response_ptr, std::size_t response_cap,                         \
                 std::size_t* response_len) {                                             \
    (void)instance; (void)request_ptr; (void)request_len;                                \
    try {                                                                                 \
      auto bytes = clevis::cppabi::encode_result_error(                                  \
          clevis::cppabi::RpcError{"NOT_SUPPORTED", "plugin does not implement streaming RPC"}); \
      return clevis::cppabi::write_buffer(bytes, response_ptr, response_cap, response_len); \
    } catch (...) { return clevis::cppabi::kStatusError; }                                \
  }                                                                                       \
  int abi_migrate_state(void* instance, uint32_t from_schema, uint32_t to_schema,         \
                        const uint8_t* input_ptr, std::size_t input_len,                  \
                        uint8_t* response_ptr, std::size_t response_cap,                   \
                        std::size_t* response_len) {                                      \
    (void)instance; (void)from_schema; (void)to_schema; (void)input_ptr; (void)input_len; \
    try {                                                                                 \
      auto bytes = clevis::cppabi::encode_result_error(                                  \
          clevis::cppabi::RpcError{"NOT_SUPPORTED", "plugin does not implement state migration"}); \
      return clevis::cppabi::write_buffer(bytes, response_ptr, response_cap, response_len); \
    } catch (...) { return clevis::cppabi::kStatusError; }                                \
  }                                                                                       \
  }  /* namespace */                                                                      \
  extern "C" __attribute__((visibility("default"))) const clevis::cppabi::PluginDescriptor* \
  clevis_plugin_descriptor() { return &kDescriptor; }                                    \
  extern "C" __attribute__((visibility("default"))) clevis::cppabi::PluginApi              \
  clevis_plugin_entry() {                                                                 \
    clevis::cppabi::PluginApi api;                                                        \
    api.abi_version = clevis::cppabi::kAbiVersion;                                       \
    api.create = abi_create;                                                              \
    api.invoke = abi_invoke;                                                              \
    api.health = abi_health;                                                              \
    api.deactivate = abi_deactivate;                                                      \
    api.destroy = abi_destroy;                                                            \
    api.stream = abi_stream;                                                              \
    api.migrate_state = abi_migrate_state;                                                \
    return api;                                                                           \
  }
