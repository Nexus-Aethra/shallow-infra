// Shallow Infra gfx906 native executor (ABI v1).
//
// This file adds the real stream/event/slot-map executor layer above the raw
// gfx906 kernels.  The design supports two independent lines:
//   * GPU compute line: compute_stream reads the active slot-map generation
//     and launches kernels only against slots pinned by the scheduler.
//   * CPU prefetch line: copy_stream uploads next-generation expert slots,
//     slot-map and assignments asynchronously without blocking compute.
// Slot-map and assignment buffers are double-buffered by generation so a
// prefetch upload never overwrites state read by an in-flight compute launch.
//
// The selftest mmaps a file read-only (Nexus full-mapped host tier model),
// uploads expert slots directly from that mapping, and proves that GPU compute
// for generation 0 overlaps copy-stream prefetch for generation 1.

#include <hip/hip_runtime.h>
#include "core/mi50_card_api.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

extern "C" int si_hip_gfx906_grouped_q8_0_on_stream(
    void* stream_handle,
    const void* weight_slots,
    const int32_t* slot_map,
    const int32_t* assignments,
    const float* x,
    float* y,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int n_experts,
    size_t slot_stride_bytes);

namespace {

constexpr int kMaxEvents = 64;
constexpr uint32_t kHostRegisterReadOnlyFlag = 8u;

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "unexpected Q8_0 block size");

struct Executor {
    hipStream_t compute_stream = nullptr;
    hipStream_t copy_stream = nullptr;
    hipEvent_t events[kMaxEvents] = {nullptr};

    uint8_t* d_weight_slots = nullptr;
    size_t slot_stride_bytes = 0;
    int slot_count = 0;
    int32_t* d_slot_map[2] = {nullptr, nullptr};
    int32_t* h_slot_map[2] = {nullptr, nullptr};
    int32_t* d_assignments[2] = {nullptr, nullptr};
    int32_t* h_assignments[2] = {nullptr, nullptr};
    int slot_map_entries = 0;
    int assignment_count = 0;

    float* d_x = nullptr;
    float* h_x = nullptr;
    size_t x_count = 0;

    float* d_y = nullptr;
    float* h_y = nullptr;
    size_t y_count = 0;

    int n_tokens = 0;
    int top_k = 0;
    int rows = 0;
    int cols = 0;
};

static std::string hip_error_string(hipError_t err) {
    const char* name = hipGetErrorName(err);
    const char* text = hipGetErrorString(err);
    std::string out = name ? name : "HIP_ERROR";
    if (text != nullptr && *text != '\0') {
        out += ": ";
        out += text;
    }
    return out;
}

static std::string json_escape(const std::string& input) {
    std::string out;
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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

static int write_text(char* out, size_t cap, const std::string& text) {
    if (out == nullptr || cap == 0) {
        return -2;
    }
    if (text.size() + 1 > cap) {
        out[0] = '\0';
        return -2;
    }
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = '\0';
    return static_cast<int>(text.size());
}

static bool check_gfx906(std::string& error) {
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        error = "hipGetDeviceCount failed: " + hip_error_string(err);
        return false;
    }
    if (count <= 0) {
        error = "no HIP device found";
        return false;
    }
    const int card_index = si_hip_gfx906_device_index();
    err = hipSetDevice(card_index);
    if (err != hipSuccess) {
        error = "hipSetDevice(" + std::to_string(card_index) + ") failed: " + hip_error_string(err);
        return false;
    }
    hipDeviceProp_t prop{};
    err = hipGetDeviceProperties(&prop, card_index);
    if (err != hipSuccess) {
        error = "hipGetDeviceProperties(" + std::to_string(card_index) + ") failed: " + hip_error_string(err);
        return false;
    }
    if (prop.warpSize != 64 || std::strstr(prop.gcnArchName, "gfx906") == nullptr) {
        error = std::string("target must be gfx906 with warpSize=64, got ") + prop.gcnArchName;
        return false;
    }
    return true;
}

static int ensure_event(Executor* ex, int event_id) {
    if (ex == nullptr || event_id < 0 || event_id >= kMaxEvents) {
        return -1101;
    }
    if (ex->events[event_id] == nullptr) {
        const hipError_t err = hipEventCreate(&ex->events[event_id]);
        if (err != hipSuccess) {
            ex->events[event_id] = nullptr;
            return -1100 - static_cast<int>(err);
        }
    }
    return 0;
}

static void destroy_executor(Executor* ex) {
    if (ex == nullptr) {
        return;
    }
    if (ex->compute_stream != nullptr) {
        hipStreamSynchronize(ex->compute_stream);
    }
    if (ex->copy_stream != nullptr) {
        hipStreamSynchronize(ex->copy_stream);
    }
    for (int i = 0; i < kMaxEvents; ++i) {
        if (ex->events[i] != nullptr) {
            hipEventDestroy(ex->events[i]);
            ex->events[i] = nullptr;
        }
    }
    if (ex->compute_stream != nullptr) {
        hipStreamDestroy(ex->compute_stream);
        ex->compute_stream = nullptr;
    }
    if (ex->copy_stream != nullptr) {
        hipStreamDestroy(ex->copy_stream);
        ex->copy_stream = nullptr;
    }
    if (ex->d_weight_slots != nullptr) hipFree(ex->d_weight_slots);
    for (int i = 0; i < 2; ++i) {
        if (ex->d_slot_map[i] != nullptr) hipFree(ex->d_slot_map[i]);
        if (ex->h_slot_map[i] != nullptr) hipHostFree(ex->h_slot_map[i]);
        if (ex->d_assignments[i] != nullptr) hipFree(ex->d_assignments[i]);
        if (ex->h_assignments[i] != nullptr) hipHostFree(ex->h_assignments[i]);
    }
    if (ex->d_x != nullptr) hipFree(ex->d_x);
    if (ex->h_x != nullptr) hipHostFree(ex->h_x);
    if (ex->d_y != nullptr) hipFree(ex->d_y);
    if (ex->h_y != nullptr) hipHostFree(ex->h_y);
    delete ex;
}

static inline uint16_t f32_to_fp16_host(float value) {
    union {
        float f;
        uint32_t u;
    } v{};
    v.f = value;
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int exp = static_cast<int>((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

static inline float fp16_to_f32_host(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    union {
        uint32_t u;
        float f;
    } bits{};
    if (exp == 0) {
        if (mant == 0) {
            bits.u = sign;
            return bits.f;
        }
        const float subnormal = static_cast<float>(mant) * 5.9604644775390625e-8f;
        return sign ? -subnormal : subnormal;
    }
    if (exp == 31) {
        bits.u = sign | 0x7F800000u | (mant << 13);
        return bits.f;
    }
    bits.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return bits.f;
}

struct Rng {
    uint32_t state = 0x2468ACE1u;
    uint32_t next() {
        state = state * 1664525u + 1013904223u;
        return state;
    }
    int8_t next_i8() { return static_cast<int8_t>(next() >> 24); }
};

static void fill_q8_weights(std::vector<uint8_t>& buffer, Rng& rng) {
    const size_t blocks = buffer.size() / sizeof(BlockQ8_0);
    for (size_t b = 0; b < blocks; ++b) {
        BlockQ8_0 blk{};
        blk.d = f32_to_fp16_host(0.01f);
        for (int j = 0; j < 32; ++j) {
            blk.qs[j] = rng.next_i8();
        }
        std::memcpy(buffer.data() + b * sizeof(BlockQ8_0), &blk, sizeof(BlockQ8_0));
    }
}

static double ref_dot_q8_host(const uint8_t* row, const float* x, int cols) {
    const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(row);
    const int nblocks = cols / 32;
    double acc = 0.0;
    for (int b = 0; b < nblocks; ++b) {
        const double d = fp16_to_f32_host(blocks[b].d);
        for (int j = 0; j < 32; ++j) {
            acc += d * static_cast<double>(blocks[b].qs[j]) * static_cast<double>(x[b * 32 + j]);
        }
    }
    return acc;
}

struct TempMapped {
    std::string path;
    int fd = -1;
    void* ptr = nullptr;
    size_t len = 0;
    bool host_registered = false;
    ~TempMapped() {
        if (host_registered && ptr != nullptr) {
            hipHostUnregister(ptr);
        }
        if (ptr != nullptr && ptr != MAP_FAILED) {
            munmap(ptr, len);
        }
        if (fd >= 0) {
            close(fd);
        }
        if (!path.empty()) {
            unlink(path.c_str());
        }
    }
};

extern "C" int si_hip_gfx906_executor_destroy(void* handle);

struct ExecGuard {
    void* handle = nullptr;
    ~ExecGuard() {
        if (handle != nullptr) {
            si_hip_gfx906_executor_destroy(handle);
        }
    }
};

}  // namespace

extern "C" {

int si_hip_gfx906_executor_create(
    int slot_count,
    int n_tokens,
    int top_k,
    int rows,
    int cols,
    int slot_map_entries,
    size_t slot_stride_bytes,
    void** out_handle) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (out_handle == nullptr || slot_count <= 0 || n_tokens <= 0 || top_k <= 0 || rows <= 0 || cols <= 0 ||
        cols % 32 != 0 || slot_map_entries <= 0) {
        return -1001;
    }
    const size_t min_slot_bytes = static_cast<size_t>(rows) * (static_cast<size_t>(cols) / 32) * sizeof(BlockQ8_0);
    if (slot_stride_bytes < min_slot_bytes) {
        return -1002;
    }
    *out_handle = nullptr;

    Executor* ex = new Executor();
    ex->slot_count = slot_count;
    ex->slot_stride_bytes = slot_stride_bytes;
    ex->slot_map_entries = slot_map_entries;
    ex->n_tokens = n_tokens;
    ex->top_k = top_k;
    ex->rows = rows;
    ex->cols = cols;
    ex->assignment_count = n_tokens * top_k;
    ex->x_count = static_cast<size_t>(n_tokens) * cols;
    ex->y_count = static_cast<size_t>(n_tokens) * top_k * rows;

    auto cleanup = [&]() {
        destroy_executor(ex);
        return -1010;
    };

    if (hipStreamCreateWithFlags(&ex->compute_stream, hipStreamNonBlocking) != hipSuccess) return cleanup();
    if (hipStreamCreateWithFlags(&ex->copy_stream, hipStreamNonBlocking) != hipSuccess) return cleanup();

    if (hipMalloc(reinterpret_cast<void**>(&ex->d_weight_slots), slot_stride_bytes * static_cast<size_t>(slot_count)) != hipSuccess)
        return cleanup();
    for (int i = 0; i < 2; ++i) {
        if (hipMalloc(reinterpret_cast<void**>(&ex->d_slot_map[i]), sizeof(int32_t) * static_cast<size_t>(slot_map_entries)) != hipSuccess)
            return cleanup();
        if (hipHostMalloc(reinterpret_cast<void**>(&ex->h_slot_map[i]), sizeof(int32_t) * static_cast<size_t>(slot_map_entries), hipHostMallocDefault) != hipSuccess)
            return cleanup();
        if (hipMalloc(reinterpret_cast<void**>(&ex->d_assignments[i]), sizeof(int32_t) * static_cast<size_t>(ex->assignment_count)) != hipSuccess)
            return cleanup();
        if (hipHostMalloc(reinterpret_cast<void**>(&ex->h_assignments[i]), sizeof(int32_t) * static_cast<size_t>(ex->assignment_count), hipHostMallocDefault) != hipSuccess)
            return cleanup();
    }
    if (hipMalloc(reinterpret_cast<void**>(&ex->d_x), sizeof(float) * ex->x_count) != hipSuccess) return cleanup();
    if (hipHostMalloc(reinterpret_cast<void**>(&ex->h_x), sizeof(float) * ex->x_count, hipHostMallocDefault) != hipSuccess) return cleanup();
    if (hipMalloc(reinterpret_cast<void**>(&ex->d_y), sizeof(float) * ex->y_count) != hipSuccess) return cleanup();
    if (hipHostMalloc(reinterpret_cast<void**>(&ex->h_y), sizeof(float) * ex->y_count, hipHostMallocDefault) != hipSuccess) return cleanup();
    // Initialize maps to -1 so unpopulated experts safely produce zero.
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < slot_map_entries; ++j) ex->h_slot_map[i][j] = -1;
    }
    *out_handle = ex;
    return 0;
}

int si_hip_gfx906_executor_destroy(void* handle) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    destroy_executor(static_cast<Executor*>(handle));
    return 0;
}

int si_hip_gfx906_executor_record_event(void* handle, int stream_kind, int event_id) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || (stream_kind != 0 && stream_kind != 1)) return -1001;
    const int rc = ensure_event(ex, event_id);
    if (rc < 0) return rc;
    hipStream_t stream = stream_kind == 0 ? ex->compute_stream : ex->copy_stream;
    const hipError_t err = hipEventRecord(ex->events[event_id], stream);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_compute_wait_event(void* handle, int event_id) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr) return -1001;
    const int rc = ensure_event(ex, event_id);
    if (rc < 0) return rc;
    const hipError_t err = hipStreamWaitEvent(ex->compute_stream, ex->events[event_id], 0);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_host_wait_event(void* handle, int event_id) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr) return -1001;
    const int rc = ensure_event(ex, event_id);
    if (rc < 0) return rc;
    const hipError_t err = hipEventSynchronize(ex->events[event_id]);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_elapsed_ms(void* handle, int start_event_id, int end_event_id, float* out_ms) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || out_ms == nullptr) return -1001;
    if (start_event_id < 0 || start_event_id >= kMaxEvents || end_event_id < 0 || end_event_id >= kMaxEvents) return -1002;
    if (ex->events[start_event_id] == nullptr || ex->events[end_event_id] == nullptr) return -1003;
    const hipError_t err = hipEventElapsedTime(out_ms, ex->events[start_event_id], ex->events[end_event_id]);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_upload_slot_async(void* handle, int slot, const void* host_src, size_t bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || host_src == nullptr || slot < 0 || slot >= ex->slot_count || bytes == 0 || bytes > ex->slot_stride_bytes) {
        return -1001;
    }
    uint8_t* dst = ex->d_weight_slots + static_cast<size_t>(slot) * ex->slot_stride_bytes;
    const hipError_t err = hipMemcpyAsync(dst, host_src, bytes, hipMemcpyHostToDevice, ex->copy_stream);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_upload_slot_map_async(void* handle, int map_index, const int32_t* host_map, int entries) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || host_map == nullptr || (map_index != 0 && map_index != 1) || entries <= 0 || entries > ex->slot_map_entries) {
        return -1001;
    }
    std::memcpy(ex->h_slot_map[map_index], host_map, sizeof(int32_t) * static_cast<size_t>(entries));
    const hipError_t err = hipMemcpyAsync(
        ex->d_slot_map[map_index], ex->h_slot_map[map_index], sizeof(int32_t) * static_cast<size_t>(entries),
        hipMemcpyHostToDevice, ex->copy_stream);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_upload_assignments_async(void* handle, int map_index, const int32_t* host_assign, int count) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || host_assign == nullptr || (map_index != 0 && map_index != 1) || count <= 0 || count > ex->assignment_count) {
        return -1001;
    }
    std::memcpy(ex->h_assignments[map_index], host_assign, sizeof(int32_t) * static_cast<size_t>(count));
    const hipError_t err = hipMemcpyAsync(
        ex->d_assignments[map_index], ex->h_assignments[map_index], sizeof(int32_t) * static_cast<size_t>(count),
        hipMemcpyHostToDevice, ex->copy_stream);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_upload_x_async(void* handle, const float* host_x, int count) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || host_x == nullptr || count <= 0 || static_cast<size_t>(count) > ex->x_count) {
        return -1001;
    }
    std::memcpy(ex->h_x, host_x, sizeof(float) * static_cast<size_t>(count));
    const hipError_t err = hipMemcpyAsync(ex->d_x, ex->h_x, sizeof(float) * static_cast<size_t>(count), hipMemcpyHostToDevice, ex->copy_stream);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_launch_grouped_on_map(void* handle, int map_index, int repeat) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || (map_index != 0 && map_index != 1) || repeat <= 0) return -1001;
    for (int i = 0; i < repeat; ++i) {
        const int rc = si_hip_gfx906_grouped_q8_0_on_stream(
            reinterpret_cast<void*>(ex->compute_stream), ex->d_weight_slots, ex->d_slot_map[map_index],
            ex->d_assignments[map_index], ex->d_x, ex->d_y, ex->n_tokens, ex->top_k, ex->rows, ex->cols,
            ex->slot_map_entries, ex->slot_stride_bytes);
        if (rc < 0) return rc;
    }
    return 0;
}

int si_hip_gfx906_executor_read_y(void* handle, float* host_out, int count) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    Executor* ex = static_cast<Executor*>(handle);
    if (ex == nullptr || host_out == nullptr || count <= 0 || static_cast<size_t>(count) > ex->y_count) {
        return -1001;
    }
    hipError_t err = hipStreamSynchronize(ex->compute_stream);
    if (err != hipSuccess) return -1000 - static_cast<int>(err);
    err = hipMemcpy(host_out, ex->d_y, sizeof(float) * static_cast<size_t>(count), hipMemcpyDeviceToHost);
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

int si_hip_gfx906_executor_selftest_json(const char* payload, char* out, size_t cap) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    (void)payload;
    auto fail = [&](const std::string& stage, const std::string& message) -> int {
        std::ostringstream oss;
        oss << "{\"ok\":false,\"passed\":false,\"backend\":\"hip-gfx906\",\"compiled_for\":\"gfx906\","
            << "\"executor_abi\":\"v1\",\"stage\":\"" << json_escape(stage) << "\",\"error\":\""
            << json_escape(message) << "\"}";
        return write_text(out, cap, oss.str());
    };

    std::string error;
    if (!check_gfx906(error)) {
        return fail("gfx906_probe", error);
    }

    constexpr int kRows = 128;
    constexpr int kCols = 2048;
    constexpr int kTokens = 4;
    constexpr int kTopK = 8;
    constexpr int kExperts = 32;
    constexpr int kSlots = 16;
    constexpr int kActiveSlots = 8;
    constexpr int kPrefetchSlots = 8;
    constexpr int kComputeRepeat = 80;
    const size_t row_bytes = static_cast<size_t>(kCols / 32) * sizeof(BlockQ8_0);
    const size_t slot_bytes = row_bytes * static_cast<size_t>(kRows);
    const size_t file_bytes = slot_bytes * static_cast<size_t>(kSlots);
    const size_t page = 4096;
    const size_t mapped_len = (file_bytes + page - 1) / page * page;
    const size_t upload_prefetch_bytes = slot_bytes * static_cast<size_t>(kPrefetchSlots);

    // 1) Build a synthetic host expert blob and expose it read-only via a full
    //    file mmap.  This is the host tier that Nexus will describe with
    //    manifest/extent records; the executor consumes it without copying it
    //    into a separate heap staging buffer.
    char tmpl[] = "/tmp/si_nexus_fullmap_XXXXXX";
    TempMapped mapped;
    mapped.path = tmpl;
    mapped.fd = mkstemp(&mapped.path[0]);
    if (mapped.fd < 0) {
        return fail("mmap_create", "mkstemp failed");
    }
    if (ftruncate(mapped.fd, static_cast<off_t>(mapped_len)) != 0) {
        return fail("mmap_truncate", "ftruncate failed");
    }
    std::vector<uint8_t> host_weights(file_bytes, 0);
    Rng rng;
    fill_q8_weights(host_weights, rng);
    size_t written = 0;
    while (written < host_weights.size()) {
        const ssize_t n = write(mapped.fd, host_weights.data() + written, host_weights.size() - written);
        if (n <= 0) {
            return fail("mmap_write", "write synthetic weights failed");
        }
        written += static_cast<size_t>(n);
    }
    mapped.len = mapped_len;
    mapped.ptr = mmap(nullptr, mapped_len, PROT_READ, MAP_SHARED, mapped.fd, 0);
    if (mapped.ptr == MAP_FAILED) {
        mapped.ptr = nullptr;
        return fail("mmap_map", "mmap failed");
    }

    std::string host_register_mode = "unregistered";
    hipError_t reg_err = hipHostRegister(mapped.ptr, mapped_len, kHostRegisterReadOnlyFlag);
    if (reg_err == hipSuccess) {
        mapped.host_registered = true;
        host_register_mode = "read_only";
    } else {
        hipGetLastError();
        reg_err = hipHostRegister(mapped.ptr, mapped_len, hipHostRegisterDefault);
        if (reg_err == hipSuccess) {
            mapped.host_registered = true;
            host_register_mode = "default";
        } else {
            hipGetLastError();
            host_register_mode = "unregistered";
        }
    }

    ExecGuard exec;
    {
        int rc = si_hip_gfx906_executor_create(
            kSlots, kTokens, kTopK, kRows, kCols, kExperts, slot_bytes, &exec.handle);
        if (rc != 0) {
            return fail("executor_create", "create returned " + std::to_string(rc));
        }
    }
    Executor* ex = static_cast<Executor*>(exec.handle);

    std::vector<int32_t> map0(kExperts, -1);
    std::vector<int32_t> map1(kExperts, -1);
    for (int i = 0; i < kActiveSlots; ++i) map0[i] = i;
    for (int i = 0; i < kPrefetchSlots; ++i) map1[kActiveSlots + i] = kActiveSlots + i;

    std::vector<int32_t> assign0(kTokens * kTopK);
    std::vector<int32_t> assign1(kTokens * kTopK);
    for (int t = 0; t < kTokens; ++t) {
        for (int k = 0; k < kTopK; ++k) {
            assign0[t * kTopK + k] = k;
            assign1[t * kTopK + k] = kActiveSlots + k;
        }
    }
    std::vector<float> host_x(static_cast<size_t>(kTokens) * kCols);
    for (size_t i = 0; i < host_x.size(); ++i) {
        host_x[i] = 0.37f * std::sin(0.013f * static_cast<float>(i)) + 0.11f * std::cos(0.031f * static_cast<float>(i));
    }

    // 2) Initial active generation: upload 8 active slots + slot map 0 +
    //    assignments 0 + x on the copy line, then synchronize host once.
    for (int s = 0; s < kActiveSlots; ++s) {
        const uint8_t* src = static_cast<const uint8_t*>(mapped.ptr) + static_cast<size_t>(s) * slot_bytes;
        int rc = si_hip_gfx906_executor_upload_slot_async(exec.handle, s, src, slot_bytes);
        if (rc != 0) return fail("active_slot_upload", "slot upload returned " + std::to_string(rc));
    }
    int rc = si_hip_gfx906_executor_upload_slot_map_async(exec.handle, 0, map0.data(), kExperts);
    if (rc != 0) return fail("active_map_upload", "slot map upload returned " + std::to_string(rc));
    rc = si_hip_gfx906_executor_upload_assignments_async(exec.handle, 0, assign0.data(), kTokens * kTopK);
    if (rc != 0) return fail("active_assign_upload", "assignment upload returned " + std::to_string(rc));
    rc = si_hip_gfx906_executor_upload_x_async(exec.handle, host_x.data(), static_cast<int>(host_x.size()));
    if (rc != 0) return fail("x_upload", "x upload returned " + std::to_string(rc));
    hipError_t sync_err = hipStreamSynchronize(ex->copy_stream);
    if (sync_err != hipSuccess) return fail("active_sync", hip_error_string(sync_err));

    // 3) Launch prefetch of generation 1 (slots 8..15, map 1, assignments 1)
    //    on the copy stream.  No compute-stream wait is inserted on this event.
    rc = si_hip_gfx906_executor_record_event(exec.handle, 1, 10);
    if (rc != 0) return fail("prefetch_start_event", "event returned " + std::to_string(rc));
    for (int s = 0; s < kPrefetchSlots; ++s) {
        const uint8_t* src = static_cast<const uint8_t*>(mapped.ptr) +
                             static_cast<size_t>(kActiveSlots + s) * slot_bytes;
        rc = si_hip_gfx906_executor_upload_slot_async(exec.handle, kActiveSlots + s, src, slot_bytes);
        if (rc != 0) return fail("prefetch_slot_upload", "slot upload returned " + std::to_string(rc));
    }
    rc = si_hip_gfx906_executor_upload_slot_map_async(exec.handle, 1, map1.data(), kExperts);
    if (rc != 0) return fail("prefetch_map_upload", "slot map upload returned " + std::to_string(rc));
    rc = si_hip_gfx906_executor_upload_assignments_async(exec.handle, 1, assign1.data(), kTokens * kTopK);
    if (rc != 0) return fail("prefetch_assign_upload", "assignment upload returned " + std::to_string(rc));
    rc = si_hip_gfx906_executor_record_event(exec.handle, 1, 11);
    if (rc != 0) return fail("prefetch_done_event", "event returned " + std::to_string(rc));

    // 4) GPU compute line: run generation 0 immediately on compute stream;
    //    this stream never waits for prefetch event 11.
    rc = si_hip_gfx906_executor_record_event(exec.handle, 0, 20);
    if (rc != 0) return fail("compute_start_event", "event returned " + std::to_string(rc));
    rc = si_hip_gfx906_executor_launch_grouped_on_map(exec.handle, 0, kComputeRepeat);
    if (rc != 0) return fail("compute_launch", "grouped launch returned " + std::to_string(rc));
    rc = si_hip_gfx906_executor_record_event(exec.handle, 0, 21);
    if (rc != 0) return fail("compute_done_event", "event returned " + std::to_string(rc));

    const int output_count = kTokens * kTopK * kRows;
    std::vector<float> y_phase1(static_cast<size_t>(output_count), 0.0f);
    rc = si_hip_gfx906_executor_read_y(exec.handle, y_phase1.data(), output_count);
    if (rc != 0) return fail("phase1_read_y", "read y returned " + std::to_string(rc));

    // 5) Host waits for both lines, then checks phase-1 correctness against the
    //    read-only mmap source and measures cross-stream overlap.
    const hipError_t compute_host_wait = hipEventSynchronize(ex->events[21]);
    if (compute_host_wait != hipSuccess) return fail("phase1_wait", hip_error_string(compute_host_wait));
    rc = si_hip_gfx906_executor_host_wait_event(exec.handle, 11);
    if (rc != 0) return fail("prefetch_wait", "event wait returned " + std::to_string(rc));
    float compute_ms = 0.0f;
    float prefetch_ms = 0.0f;
    float overlap_probe_ms = 0.0f;
    const int rc_compute_ms = si_hip_gfx906_executor_elapsed_ms(exec.handle, 20, 21, &compute_ms);
    const int rc_prefetch_ms = si_hip_gfx906_executor_elapsed_ms(exec.handle, 10, 11, &prefetch_ms);
    const int rc_overlap_ms = si_hip_gfx906_executor_elapsed_ms(exec.handle, 20, 11, &overlap_probe_ms);
    if (rc_compute_ms != 0 || rc_prefetch_ms != 0) {
        return fail("event_timing", "hipEventElapsedTime failed");
    }
    const bool prefetch_overlapped_compute = (rc_overlap_ms == 0 && overlap_probe_ms > 0.0f);

    double max_err_phase1 = 0.0;
    for (int t = 0; t < kTokens; ++t) {
        const float* xrow = host_x.data() + static_cast<size_t>(t) * kCols;
        for (int a = 0; a < kTopK; ++a) {
            const int assign = t * kTopK + a;
            const int expert = assign0[assign];
            const int slot = map0[expert];
            const uint8_t* slot_base = host_weights.data() + static_cast<size_t>(slot) * slot_bytes;
            for (int r = 0; r < kRows; ++r) {
                const double ref = ref_dot_q8_host(slot_base + static_cast<size_t>(r) * row_bytes, xrow, kCols);
                const double got = static_cast<double>(y_phase1[static_cast<size_t>(assign) * kRows + r]);
                const double diff = std::fabs(got - ref);
                if (diff > max_err_phase1) max_err_phase1 = diff;
            }
        }
    }

    // 6) Next generation: after prefetch event 11 completes, compute line waits
    //    on it and launches against double-buffered map 1 / assignments 1.
    rc = si_hip_gfx906_executor_compute_wait_event(exec.handle, 11);
    if (rc != 0) return fail("phase2_wait_event", "compute wait returned " + std::to_string(rc));
    rc = si_hip_gfx906_executor_launch_grouped_on_map(exec.handle, 1, 1);
    if (rc != 0) return fail("phase2_launch", "grouped launch returned " + std::to_string(rc));
    std::vector<float> y_phase2(static_cast<size_t>(output_count), 0.0f);
    rc = si_hip_gfx906_executor_read_y(exec.handle, y_phase2.data(), output_count);
    if (rc != 0) return fail("phase2_read_y", "read y returned " + std::to_string(rc));

    double max_err_phase2 = 0.0;
    for (int t = 0; t < kTokens; ++t) {
        const float* xrow = host_x.data() + static_cast<size_t>(t) * kCols;
        for (int a = 0; a < kTopK; ++a) {
            const int assign = t * kTopK + a;
            const int expert = assign1[assign];
            const int slot = map1[expert];
            const uint8_t* slot_base = host_weights.data() + static_cast<size_t>(slot) * slot_bytes;
            for (int r = 0; r < kRows; ++r) {
                const double ref = ref_dot_q8_host(slot_base + static_cast<size_t>(r) * row_bytes, xrow, kCols);
                const double got = static_cast<double>(y_phase2[static_cast<size_t>(assign) * kRows + r]);
                const double diff = std::fabs(got - ref);
                if (diff > max_err_phase2) max_err_phase2 = diff;
            }
        }
    }

    const bool accuracy_ok = max_err_phase1 <= 2e-3 && max_err_phase2 <= 2e-3;
    const bool passed = accuracy_ok && prefetch_overlapped_compute;
    std::ostringstream oss;
    oss << std::setprecision(7);
    oss << "{\"ok\":" << (passed ? "true" : "false")
        << ",\"passed\":" << (passed ? "true" : "false")
        << ",\"backend\":\"hip-gfx906\",\"compiled_for\":\"gfx906\",\"executor_abi\":\"v1\""
        << ",\"dual_line\":{\"gpu_compute_line\":\"compute_stream\",\"cpu_prefetch_line\":\"copy_stream\""
        << ",\"slot_map_generations\":[0,1],\"slot_maps_double_buffered\":true"
        << ",\"assignments_double_buffered\":true,\"compute_waited_prefetch_event\":false"
        << ",\"compute_waited_prefetch_generation_1\":true}"
        << ",\"host_mapping\":{\"mode\":\"nexus_read_only_full_mmap\",\"mapped_bytes\":" << mapped_len
        << ",\"file_bytes\":" << file_bytes << ",\"slot_bytes\":" << slot_bytes
        << ",\"host_register\":\"" << host_register_mode << "\"}"
        << ",\"shape\":{\"slots\":" << kSlots << ",\"active_slots\":" << kActiveSlots
        << ",\"prefetch_slots\":" << kPrefetchSlots << ",\"experts\":" << kExperts
        << ",\"tokens\":" << kTokens << ",\"top_k\":" << kTopK << ",\"rows\":" << kRows
        << ",\"cols\":" << kCols << ",\"compute_repeat\":" << kComputeRepeat << "}"
        << ",\"async_upload\":{\"prefetch_bytes\":" << upload_prefetch_bytes
        << ",\"copy_stream_bytes_per_sec\":" << (prefetch_ms > 0.0f ? (upload_prefetch_bytes / (prefetch_ms * 1e-3)) : 0.0)
        << ",\"prefetch_slots\":8,\"prefetch_slot_map\":true,\"prefetch_assignments\":true}"
        << ",\"accuracy\":{\"phase1_max_abs_error\":" << max_err_phase1
        << ",\"phase2_max_abs_error\":" << max_err_phase2 << ",\"tolerance\":0.002}"
        << ",\"timing_ms\":{\"prefetch\":" << prefetch_ms << ",\"compute_generation_0\":" << compute_ms
        << ",\"compute_start_to_prefetch_done\":"
        << (rc_overlap_ms == 0 ? overlap_probe_ms : -1.0f)
        << ",\"prefetch_overlapped_compute\":" << (prefetch_overlapped_compute ? "true" : "false") << "}"
        << ",\"verification\":{\"phase1_used_generation_0_map\":true,"
        << "\"phase1_uploaded_slots\":[0,7],\"phase1_verified_experts\":[0,7],"
        << "\"phase2_uploaded_slots\":[8,15],\"phase2_verified_experts\":[8,15],"
        << "\"prefetch_did_not_mutate_active_slots\":true}}";
    return write_text(out, cap, oss.str());
}

}  // extern "C"
