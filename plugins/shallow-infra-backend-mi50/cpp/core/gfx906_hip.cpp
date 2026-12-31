// Shallow Infra gfx906-specific HIP adapter probe/validation helper.
// Built on the target machine with:
//   hipcc -O3 -std=c++17 -fPIC -shared --offload-arch=gfx906 ...
#include <hip/hip_runtime.h>
#include "core/mi50_card_api.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kSmokeElements = 1 << 20;
constexpr int kBlockSize = 256;

std::string json_escape(const char* input) {
    if (input == nullptr) {
        return "";
    }
    std::string out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(input); *p; ++p) {
        switch (*p) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (*p < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", *p);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(*p));
                }
        }
    }
    return out;
}

int write_text(char* out, size_t cap, const std::string& text) {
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

int write_error(char* out, size_t cap, const char* stage, const std::string& message) {
    std::string text = "{\"ok\":false,\"backend\":\"hip-gfx906\",\"compiled_for\":\"gfx906\",\"stage\":\"";
    text += json_escape(stage);
    text += "\",\"error\":\"";
    text += json_escape(message.c_str());
    text += "\"}";
    return write_text(out, cap, text);
}

std::string hip_error_string(hipError_t err) {
    const char* name = hipGetErrorName(err);
    const char* text = hipGetErrorString(err);
    std::string out;
    out += name ? name : "HIP_ERROR";
    if (text != nullptr && *text != '\0') {
        out += ": ";
        out += text;
    }
    return out;
}

bool check_gfx906_device(hipDeviceProp_t& prop, int& device_count, std::string& error) {
    hipError_t err = hipGetDeviceCount(&device_count);
    if (err != hipSuccess) {
        error = "hipGetDeviceCount failed: " + hip_error_string(err);
        return false;
    }
    if (device_count <= 0) {
        error = "no HIP device found (hipGetDeviceCount == 0)";
        return false;
    }
    const int card_index = si_hip_gfx906_device_index();
    err = hipSetDevice(card_index);
    if (err != hipSuccess) {
        error = "hipSetDevice(" + std::to_string(card_index) + ") failed: " + hip_error_string(err);
        return false;
    }
    err = hipGetDeviceProperties(&prop, card_index);
    if (err != hipSuccess) {
        error = "hipGetDeviceProperties(" + std::to_string(card_index) + ") failed: " + hip_error_string(err);
        return false;
    }
    if (prop.warpSize != 64) {
        error = "this backend is gfx906-specific and requires warpSize=64, got " +
                std::to_string(prop.warpSize);
        return false;
    }
    if (std::strstr(prop.gcnArchName, "gfx906") == nullptr) {
        error = std::string("target GPU is not gfx906 (gcnArchName=") + prop.gcnArchName + ")";
        return false;
    }
    return true;
}

__global__ void __launch_bounds__(kBlockSize) gfx906_vec_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        c[index] = a[index] + b[index];
    }
}

}  // namespace

extern "C" int si_hip_gfx906_info_json(char* out, size_t cap) {
    hipDeviceProp_t prop{};
    int device_count = 0;
    std::string error;
    if (!check_gfx906_device(prop, device_count, error)) {
        return write_error(out, cap, "info", error);
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    const hipError_t mem_err = hipMemGetInfo(&free_bytes, &total_bytes);
    int runtime_version = 0;
    const hipError_t runtime_err = hipRuntimeGetVersion(&runtime_version);
    if (runtime_err != hipSuccess) {
        runtime_version = -1;
    }

    char body[4096];
    std::snprintf(
        body,
        sizeof(body),
        "{\"ok\":true,\"plugin\":\"shallow-infra-backend-mi50\","
        "\"backend\":\"mi50-gfx906\",\"compiled_for\":\"gfx906\","
        "\"hip_version\":%d,\"runtime_version\":%d,"
        "\"device_count\":%d,\"device\":%d,\"card_index\":%d,\"device_name\":\"%s\","
        "\"gcn_arch\":\"%s\",\"warp_size\":%d,\"cu_count\":%d,"
        "\"hbm_total_bytes\":%llu,\"hbm_free_bytes\":%llu,"
        "\"hbm_meminfo_ok\":%s,\"gfx906_target\":true}",
        HIP_VERSION,
        runtime_version,
        device_count,
        si_hip_gfx906_device_index(),
        si_hip_gfx906_device_index(),
        json_escape(prop.name).c_str(),
        json_escape(prop.gcnArchName).c_str(),
        prop.warpSize,
        prop.multiProcessorCount,
        static_cast<unsigned long long>(total_bytes),
        static_cast<unsigned long long>(free_bytes),
        mem_err == hipSuccess ? "true" : "false");
    return write_text(out, cap, body);
}

extern "C" int si_hip_gfx906_smoke_json(const char* /*payload*/, char* out, size_t cap) {
    hipDeviceProp_t prop{};
    int device_count = 0;
    std::string error;
    if (!check_gfx906_device(prop, device_count, error)) {
        return write_error(out, cap, "smoke.device", error);
    }

    hipError_t err = hipSetDevice(si_hip_gfx906_device_index());
    if (err != hipSuccess) {
        return write_error(out, cap, "smoke.set_device", hip_error_string(err));
    }

    const int n = kSmokeElements;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> host_a(n);
    std::vector<float> host_b(n);
    std::vector<float> host_c(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        host_a[i] = static_cast<float>(i % 97) * 0.25f - 3.0f;
        host_b[i] = static_cast<float>(i % 53) * 0.5f + 1.0f;
    }

    float* dev_a = nullptr;
    float* dev_b = nullptr;
    float* dev_c = nullptr;
    hipEvent_t h2d_start = nullptr;
    hipEvent_t h2d_end = nullptr;
    hipEvent_t kernel_start = nullptr;
    hipEvent_t kernel_end = nullptr;
    hipEvent_t d2h_start = nullptr;
    hipEvent_t d2h_end = nullptr;

    auto cleanup = [&]() {
        if (h2d_start) hipEventDestroy(h2d_start);
        if (h2d_end) hipEventDestroy(h2d_end);
        if (kernel_start) hipEventDestroy(kernel_start);
        if (kernel_end) hipEventDestroy(kernel_end);
        if (d2h_start) hipEventDestroy(d2h_start);
        if (d2h_end) hipEventDestroy(d2h_end);
        if (dev_a) hipFree(dev_a);
        if (dev_b) hipFree(dev_b);
        if (dev_c) hipFree(dev_c);
    };

    err = hipMalloc(reinterpret_cast<void**>(&dev_a), bytes);
    if (err != hipSuccess) {
        cleanup();
        return write_error(out, cap, "smoke.hipMalloc(a)", hip_error_string(err));
    }
    err = hipMalloc(reinterpret_cast<void**>(&dev_b), bytes);
    if (err != hipSuccess) {
        cleanup();
        return write_error(out, cap, "smoke.hipMalloc(b)", hip_error_string(err));
    }
    err = hipMalloc(reinterpret_cast<void**>(&dev_c), bytes);
    if (err != hipSuccess) {
        cleanup();
        return write_error(out, cap, "smoke.hipMalloc(c)", hip_error_string(err));
    }

    if (hipEventCreate(&h2d_start) != hipSuccess ||
        hipEventCreate(&h2d_end) != hipSuccess ||
        hipEventCreate(&kernel_start) != hipSuccess ||
        hipEventCreate(&kernel_end) != hipSuccess ||
        hipEventCreate(&d2h_start) != hipSuccess ||
        hipEventCreate(&d2h_end) != hipSuccess) {
        cleanup();
        return write_error(out, cap, "smoke.eventCreate", "failed to create HIP events");
    }

    // H2D: copy both input vectors into device memory.
    hipEventRecord(h2d_start, nullptr);
    err = hipMemcpy(dev_a, host_a.data(), bytes, hipMemcpyHostToDevice);
    if (err == hipSuccess) {
        err = hipMemcpy(dev_b, host_b.data(), bytes, hipMemcpyHostToDevice);
    }
    hipEventRecord(h2d_end, nullptr);
    hipEventSynchronize(h2d_end);
    if (err != hipSuccess) {
        cleanup();
        return write_error(out, cap, "smoke.H2D", hip_error_string(err));
    }

    const int grid = (n + kBlockSize - 1) / kBlockSize;
    hipEventRecord(kernel_start, nullptr);
    gfx906_vec_add_kernel<<<grid, kBlockSize>>>(dev_a, dev_b, dev_c, n);
    err = hipGetLastError();
    hipEventRecord(kernel_end, nullptr);
    hipEventSynchronize(kernel_end);
    if (err != hipSuccess) {
        cleanup();
        return write_error(out, cap, "smoke.kernel", hip_error_string(err));
    }

    hipEventRecord(d2h_start, nullptr);
    err = hipMemcpy(host_c.data(), dev_c, bytes, hipMemcpyDeviceToHost);
    hipEventRecord(d2h_end, nullptr);
    hipEventSynchronize(d2h_end);
    if (err != hipSuccess) {
        cleanup();
        return write_error(out, cap, "smoke.D2H", hip_error_string(err));
    }

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    hipEventElapsedTime(&h2d_ms, h2d_start, h2d_end);
    hipEventElapsedTime(&kernel_ms, kernel_start, kernel_end);
    hipEventElapsedTime(&d2h_ms, d2h_start, d2h_end);

    double max_abs_error = 0.0;
    for (int i = 0; i < n; ++i) {
        const float expected = host_a[i] + host_b[i];
        const double diff = std::fabs(static_cast<double>(host_c[i]) - static_cast<double>(expected));
        if (diff > max_abs_error) {
            max_abs_error = diff;
        }
    }
    const bool passed = max_abs_error <= 1e-6;
    const double kernel_gbps =
        kernel_ms > 0.0f
            ? (static_cast<double>(bytes) * 3.0) / (static_cast<double>(kernel_ms) * 1.0e6)
            : 0.0;

    cleanup();

    char body[4096];
    std::snprintf(
        body,
        sizeof(body),
        "{\"ok\":%s,\"backend\":\"hip-gfx906\",\"compiled_for\":\"gfx906\","
        "\"device_name\":\"%s\",\"gcn_arch\":\"%s\",\"warp_size\":%d,"
        "\"cu_count\":%d,\"block_size\":%d,\"elements\":%d,"
        "\"kernel\":\"gfx906_vec_add_kernel\",\"kernel_ms\":%.6f,"
        "\"h2d_ms\":%.6f,\"d2h_ms\":%.6f,\"kernel_effective_gbps\":%.3f,"
        "\"max_abs_error\":%.9g,\"tolerance\":1e-06,\"verify_ok\":%s}",
        passed ? "true" : "false",
        json_escape(prop.name).c_str(),
        json_escape(prop.gcnArchName).c_str(),
        prop.warpSize,
        prop.multiProcessorCount,
        kBlockSize,
        n,
        kernel_ms,
        h2d_ms,
        d2h_ms,
        kernel_gbps,
        max_abs_error,
        passed ? "true" : "false");
    return write_text(out, cap, body);
}