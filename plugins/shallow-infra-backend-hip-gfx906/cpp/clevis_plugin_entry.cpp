// Pure C++17 Clevis plugin entry for the gfx906 HIP backend.
//
// This file replaces the former Rust cdylib shell.  It implements the Clevis
// plugin C ABI directly against the generated C++ SDK types and lazily loads
// libshallow_infra_hip_gfx906.so only when an RPC actually uses the GPU.
// Plugin load and health checks therefore never require ROCm libraries.

#include "shallow_infra_backend_hip_gfx906.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sdk = clevis::sdk::shallow_infra_backend_hip_gfx906;

namespace {

constexpr uint32_t kAbiVersion = 6;
// Clevis HostApi v11 is the only supported table (ABI v6).  The v11 host
// rejects every pre-v11 / spanning-legacy descriptor range (1..=9, 9..=11,
// 10..=11, 10..=10, 1..=32, ...), so the descriptor advertises exactly 11..=11.
constexpr uint32_t kApiMin = 11;
constexpr uint32_t kApiMax = 11;
constexpr uint64_t kCapSync = 1ULL << 0;
constexpr uint32_t kStateSchema = sdk::STATE_SCHEMA;
constexpr std::string_view kPluginId = sdk::PLUGIN_ID;
constexpr std::string_view kPluginVersion = sdk::PLUGIN_VERSION;
constexpr const char* kEnvironmentLib = "SHALLOW_INFRA_HIP_GFX906_LIB";
constexpr const char* kDefaultLib = "libshallow_infra_hip_gfx906.so";
constexpr std::size_t kOutputCapacity = 65536;

constexpr int kStatusOk = 0;
constexpr int kStatusBufferTooSmall = 1;
constexpr int kStatusError = 2;
constexpr uint32_t kRpcVersion = 1;

// ---------------------------------------------------------------------------
// Clevis ABI v6 (must match crates/foundation/clevis-abi/src/lib.rs)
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

struct RpcFailure : std::runtime_error {
  std::string code;
  RpcFailure(std::string error_code, std::string msg)
      : std::runtime_error(msg), code(std::move(error_code)) {}
};

// ---------------------------------------------------------------------------
// Minimal bincode v1 (fixed-int, little-endian) codec for RpcRequest/Response
// ---------------------------------------------------------------------------

class BincodeReader {
 public:
  BincodeReader(const uint8_t* data, std::size_t size)
      : data_(data), size_(size) {}

  bool ok() const { return ok_; }
  std::size_t offset() const { return offset_; }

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
    if (count > size_ - offset_) {
      ok_ = false;
    }
  }

  const uint8_t* data_;
  std::size_t size_;
  std::size_t offset_ = 0;
  bool ok_ = true;
};

void append_u8(std::vector<uint8_t>& out, uint8_t value) {
  out.push_back(value);
}

void append_u32(std::vector<uint8_t>& out, uint32_t value) {
  const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), ptr, ptr + sizeof(value));
}

void append_u64(std::vector<uint8_t>& out, uint64_t value) {
  const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), ptr, ptr + sizeof(value));
}

void append_bytes(std::vector<uint8_t>& out, const uint8_t* data,
                  std::size_t len) {
  append_u64(out, static_cast<uint64_t>(len));
  if (len > 0) {
    out.insert(out.end(), data, data + len);
  }
}

void append_string(std::vector<uint8_t>& out, const std::string& value) {
  append_bytes(out, reinterpret_cast<const uint8_t*>(value.data()),
               value.size());
}

void append_error(std::vector<uint8_t>& out, const RpcError& error) {
  append_string(out, error.code);
  append_string(out, error.message);
}

RpcRequest decode_request(const uint8_t* data, std::size_t len) {
  BincodeReader reader(data, len);
  RpcRequest request;
  request.version = reader.read_u32();
  request.id = reader.read_u64();
  request.service = reader.read_string();
  request.method = reader.read_string();
  request.payload = reader.read_bytes();
  if (!reader.ok()) {
    throw RpcFailure("DECODE", "invalid bincode RpcRequest");
  }
  return request;
}

std::vector<uint8_t> encode_response(const RpcRequest& request,
                                     const std::vector<uint8_t>& payload,
                                     const RpcError* error) {
  std::vector<uint8_t> out;
  out.reserve(32 + payload.size() + (error ? error->code.size() +
                                                error->message.size() + 24
                                          : 1));
  append_u32(out, kRpcVersion);
  append_u64(out, request.id);
  append_u8(out, error ? 0 : 1);
  if (error) {
    append_bytes(out, nullptr, 0);
    append_u8(out, 1);
    append_error(out, *error);
  } else {
    append_bytes(out, payload.data(), payload.size());
    append_u8(out, 0);
  }
  return out;
}

std::vector<uint8_t> encode_result_error(const RpcError& error) {
  std::vector<uint8_t> out;
  append_u32(out, 1);  // Err variant
  append_error(out, error);
  return out;
}

int write_buffer(const std::vector<uint8_t>& bytes, uint8_t* response_ptr,
                 std::size_t response_cap, std::size_t* response_len) {
  if (response_len == nullptr) return kStatusError;
  *response_len = bytes.size();
  if (bytes.size() > response_cap) return kStatusBufferTooSmall;
  if (response_ptr != nullptr && !bytes.empty()) {
    std::memcpy(response_ptr, bytes.data(), bytes.size());
  }
  return kStatusOk;
}

// ---------------------------------------------------------------------------
// Native HIP helper (lazy, dlopen)
// ---------------------------------------------------------------------------

using InfoJsonFn = int (*)(char*, std::size_t);
using PayloadJsonFn = int (*)(const char*, char*, std::size_t);

struct NativeApi {
  void* handle = nullptr;
  InfoJsonFn info_json = nullptr;
  PayloadJsonFn smoke_json = nullptr;
  PayloadJsonFn microbench_json = nullptr;
  PayloadJsonFn executor_selftest_json = nullptr;
};

std::string trim_ascii(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

class BackendHandler final : public sdk::ServerHandler {
 public:
  explicit BackendHandler(std::string config_path)
      : config_path_(std::move(config_path)) {}

  ~BackendHandler() override {
    if (native_.handle != nullptr) {
      dlclose(native_.handle);
    }
  }

  std::vector<uint8_t> handle(
      const std::string& service, const std::string& method,
      const std::vector<uint8_t>& payload) override {
    if (service != sdk::PROVIDE_SHALLOW_INFRA_BACKEND_HIP_GFX906_PATH) {
      throw RpcFailure("NOT_FOUND", "unknown service path");
    }
    if (method != "info" && method != "smoke" && method != "microbench" &&
        method != "executor_selftest") {
      throw RpcFailure("NOT_FOUND",
                       "unknown backend-hip-gfx906 method: " + method);
    }
    ensure_native();
    std::vector<char> output(kOutputCapacity, '\0');
    int rc = -1;
    if (method == "info") {
      rc = native_.info_json(output.data(), output.size());
    } else {
      if (std::find(payload.begin(), payload.end(), 0) != payload.end()) {
        throw RpcFailure("BAD_REQUEST", method + " payload contains NUL");
      }
      std::string text(payload.begin(), payload.end());
      PayloadJsonFn fn = method == "smoke"       ? native_.smoke_json
                         : method == "microbench" ? native_.microbench_json
                                                  : native_.executor_selftest_json;
      rc = fn(text.c_str(), output.data(), output.size());
    }
    if (rc < 0) {
      throw RpcFailure("HIP_PROBE_FAILED",
                       "native HIP gfx906 helper returned " +
                           std::to_string(rc));
    }
    const std::size_t len = strnlen(output.data(), output.size());
    if (len == 0) {
      throw RpcFailure("HIP_PROBE_FAILED",
                       "native HIP gfx906 helper returned empty output");
    }
    if (len == output.size()) {
      throw RpcFailure("HIP_PROBE_FAILED",
                       "native HIP gfx906 helper output was not terminated");
    }
    return std::vector<uint8_t>(output.begin(), output.begin() + len);
  }

 private:
  void ensure_native() {
    if (native_.handle != nullptr) return;
    std::string path;
    if (!config_path_.empty()) {
      path = config_path_;
    } else if (const char* env = std::getenv(kEnvironmentLib);
               env != nullptr && trim_ascii(env).size() > 0) {
      path = trim_ascii(env);
    } else {
      path = kDefaultLib;
    }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      const char* error = dlerror();
      throw RpcFailure("HIP_LIB_UNAVAILABLE",
                       "failed to load HIP gfx906 library '" + path + "': " +
                           (error != nullptr ? error : "unknown dlopen error"));
    }
    auto lookup = [&](const char* symbol) -> void* {
      dlerror();
      void* ptr = dlsym(handle, symbol);
      if (ptr == nullptr) {
        const char* error = dlerror();
        dlclose(handle);
        throw RpcFailure("HIP_LIB_UNAVAILABLE",
                         std::string("missing ") + symbol + " in '" + path +
                             "': " +
                             (error != nullptr ? error : "unknown dlsym error"));
      }
      return ptr;
    };
    try {
      native_.info_json = reinterpret_cast<InfoJsonFn>(
          lookup("si_hip_gfx906_info_json"));
      native_.smoke_json = reinterpret_cast<PayloadJsonFn>(
          lookup("si_hip_gfx906_smoke_json"));
      native_.microbench_json = reinterpret_cast<PayloadJsonFn>(
          lookup("si_hip_gfx906_microbench_json"));
      native_.executor_selftest_json = reinterpret_cast<PayloadJsonFn>(
          lookup("si_hip_gfx906_executor_selftest_json"));
      native_.handle = handle;
    } catch (...) {
      throw;
    }
  }

  std::string config_path_;
  NativeApi native_;
};

// ---------------------------------------------------------------------------
// ABI entrypoints
// ---------------------------------------------------------------------------

void* abi_create(const void* host_api, void* host_ctx,
                 const uint8_t* config_ptr, std::size_t config_len) {
  (void)host_ctx;
  try {
    if (host_api == nullptr) return nullptr;
    if (config_len > 0 && config_ptr == nullptr) return nullptr;
    if (reinterpret_cast<const HostApiHead*>(host_api)->abi_version !=
        kAbiVersion) {
      return nullptr;
    }
    std::string raw;
    if (config_len > 0) {
      raw.assign(reinterpret_cast<const char*>(config_ptr), config_len);
    }
    const std::string text = trim_ascii(raw);
    std::string config_path;
    if (!text.empty()) {
      if (text.rfind("path=", 0) == 0) {
        config_path = trim_ascii(text.substr(5));
      } else if (!text.empty() && text[0] == '/') {
        config_path = text;
      }
    }
    return new BackendHandler(std::move(config_path));
  } catch (...) {
    return nullptr;
  }
}

int abi_invoke(void* instance, const uint8_t* request_ptr,
               std::size_t request_len, uint8_t* response_ptr,
               std::size_t response_cap, std::size_t* response_len) {
  if (instance == nullptr || response_len == nullptr ||
      (request_len > 0 && request_ptr == nullptr)) {
    return kStatusError;
  }
  auto* handler = static_cast<BackendHandler*>(instance);
  RpcRequest request;
  std::vector<uint8_t> bytes;
  try {
    request = decode_request(request_ptr, request_len);
    auto payload = handler->handle(request.service, request.method,
                                   request.payload);
    bytes = encode_response(request, payload, nullptr);
  } catch (const RpcFailure& failure) {
    try {
      RpcError error{failure.code, failure.what()};
      bytes = encode_response(request, {}, &error);
    } catch (...) {
      return kStatusError;
    }
  } catch (const std::exception& error) {
    try {
      RpcError rpc_error{"PLUGIN", error.what()};
      bytes = encode_response(request, {}, &rpc_error);
    } catch (...) {
      return kStatusError;
    }
  } catch (...) {
    try {
      RpcError rpc_error{"PLUGIN", "plugin panicked"};
      bytes = encode_response(request, {}, &rpc_error);
    } catch (...) {
      return kStatusError;
    }
  }
  return write_buffer(bytes, response_ptr, response_cap, response_len);
}

int abi_health(void* instance) {
  return instance != nullptr ? kStatusOk : kStatusError;
}

void abi_deactivate(void* instance) { (void)instance; }

void abi_destroy(void* instance) {
  delete static_cast<BackendHandler*>(instance);
}

int abi_stream(void* instance, const uint8_t* request_ptr,
               std::size_t request_len, uint8_t* response_ptr,
               std::size_t response_cap, std::size_t* response_len) {
  if (instance == nullptr || response_len == nullptr ||
      (request_len > 0 && request_ptr == nullptr)) {
    return kStatusError;
  }
  try {
    auto bytes = encode_result_error(
        RpcError{"NOT_SUPPORTED", "plugin does not implement streaming RPC"});
    return write_buffer(bytes, response_ptr, response_cap, response_len);
  } catch (...) {
    return kStatusError;
  }
}

int abi_migrate_state(void* instance, uint32_t from_schema, uint32_t to_schema,
                      const uint8_t* input_ptr, std::size_t input_len,
                      uint8_t* response_ptr, std::size_t response_cap,
                      std::size_t* response_len) {
  (void)from_schema;
  (void)to_schema;
  (void)input_ptr;
  (void)input_len;
  if (instance == nullptr || response_len == nullptr) {
    return kStatusError;
  }
  try {
    auto bytes = encode_result_error(
        RpcError{"NOT_SUPPORTED", "plugin does not implement state migration"});
    return write_buffer(bytes, response_ptr, response_cap, response_len);
  } catch (...) {
    return kStatusError;
  }
}

const PluginDescriptor kDescriptor = {
    static_cast<uint32_t>(sizeof(PluginDescriptor)),
    kAbiVersion,
    sdk::INTERFACE_HASH,
    kApiMin,
    kApiMax,
    kCapSync,
    reinterpret_cast<const uint8_t*>(kPluginId.data()),
    kPluginId.size(),
    reinterpret_cast<const uint8_t*>(kPluginVersion.data()),
    kPluginVersion.size(),
    {},
    kStateSchema,
    0,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const PluginDescriptor*
clevis_plugin_descriptor() {
  return &kDescriptor;
}

extern "C" __attribute__((visibility("default"))) PluginApi
clevis_plugin_entry() {
  PluginApi api;
  api.abi_version = kAbiVersion;
  api.create = abi_create;
  api.invoke = abi_invoke;
  api.health = abi_health;
  api.deactivate = abi_deactivate;
  api.destroy = abi_destroy;
  api.stream = abi_stream;
  api.migrate_state = abi_migrate_state;
  return api;
}