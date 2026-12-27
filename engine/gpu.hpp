// Shallow Infra engine GPU offload ABI (gfx906 HIP helper backend).
#pragma once
#include <cstddef>
#include <cstdint>

namespace si {
struct GpuHandle;
GpuHandle * gpu_create_hip(char * err, size_t err_cap);
void gpu_destroy(GpuHandle * h);
void gpu_free_weight(GpuHandle * h, void * weight, size_t nbytes);
void * gpu_upload(GpuHandle * h, const void * host, size_t nbytes);
// type uses si::GgufType numeric values; supports Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14.
bool gpu_gemv(GpuHandle * h, void * weight, int type, int rows, int cols,
              const float * x, float * y);
size_t gpu_bytes_used(const GpuHandle * h);
int gpu_upload_count(const GpuHandle * h);
} // namespace si
