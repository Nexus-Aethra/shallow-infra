// Shallow Infra engine — DeviceBackend v2 public contract for the gfx906 HIP backend.
//
// FROZEN INTERFACE (Organizer, 2026-12-27, branch gpu/execution-chain).
// Implementation: engine/gpu/gpu_hip.cpp (owner: W1) + kernel sources in
// plugins/shallow-infra-backend-mi50/cpp/ (owner: W1, plus package files
// of W2/W3).  QSA / GDN / vector modules build on this contract only.
//
// Rules:
//  * Every compute entry point is asynchronous on the handle's compute stream
//    and takes DEVICE pointers only.  No implicit H2D/D2H and no host
//    synchronization inside a compute op.  Host sync happens only at token /
//    MTP-verify-block boundaries via gpu_compute_sync() or gpu_event_sync().
//  * Every async copy goes through the dedicated copy stream and returns an
//    event id; cross-stream ordering uses gpu_event_wait_compute()/copy().
//  * Shapes are ALWAYS runtime parameters.  No model-specific constant
//    (layer count, hidden, heads, experts, ...) may appear in this layer or
//    in any kernel wrapper; callers pass values taken from a si::ModelSpec.
#pragma once

#include <cstddef>
#include <cstdint>

namespace si {

struct GpuHandle;
struct GpuWorkspace;

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------
GpuHandle * gpu_create_hip(char * err, size_t err_cap);
void gpu_destroy(GpuHandle * h);
// Reap retired VramManager leases whose event fences are ready for this handle.
size_t gpu_poll_reap_ready(GpuHandle * h);

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------
// compute stream: every gpu_matmul / gpu_moe_grouped / kernel-wrapper launch
//                 (W1/W2/W3 op entry points) is enqueued here.
// copy stream:    every gpu_*_async copy is enqueued here.
// Both are non-blocking streams.  Kernel C ABI entry points take the opaque
// stream as their first argument (`void * stream`); package code must always
// pass the value returned by gpu_compute_stream(h) / gpu_copy_stream(h) and
// must never use the null stream directly.
void * gpu_compute_stream(GpuHandle * h);  // opaque hipStream_t (may be null = legacy stream)
void * gpu_copy_stream(GpuHandle * h);     // opaque hipStream_t
bool gpu_compute_sync(GpuHandle * h);      // host blocks until compute stream drains
bool gpu_copy_sync(GpuHandle * h);         // host blocks until copy stream drains

// ---------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------
void * gpu_alloc(GpuHandle * h, size_t nbytes);      // persistent device buffer (accounted)
void gpu_free(GpuHandle * h, void * dev, size_t nbytes);
void * gpu_upload(GpuHandle * h, const void * host, size_t nbytes); // sync H2D into a new buffer
bool gpu_h2d_sync(GpuHandle * h, void * dst_dev, const void * src_host, size_t nbytes);
bool gpu_d2h_sync(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes);
bool gpu_d2d_sync(GpuHandle * h, void * dst_dev, const void * src_dev, size_t nbytes);

// Asynchronous copies on the copy stream.  Each returns an event id recorded on
// the copy stream after the copy completes (0 on failure).  The event can be
// made a dependency of the compute stream via gpu_event_wait_compute(), polled
// with gpu_event_ready(), waited on the host with gpu_event_sync(), and
// released with gpu_event_release().  src_host for gpu_h2d_async must remain
// valid until the returned event has completed (or the copy has been synced).
uint64_t gpu_h2d_async(GpuHandle * h, void * dst_dev, const void * src_host, size_t nbytes);
// Async H2D on a caller-specified stream (e.g. compute_stream for tiny pinned
// control metadata so compute never queues behind bulk expert copies).
uint64_t gpu_h2d_async_on(GpuHandle * h, void * dst_dev, const void * src_host, size_t nbytes, void * stream);
// Page-lock a page-aligned existing host range.  Return 0 = newly registered
// (caller unregisters), 1 = already registered (do NOT unregister), <0 = failure.
int gpu_host_register(void * host_ptr, size_t bytes);
bool gpu_host_unregister(void * host_ptr);
// Mapped pinned host memory addressable directly from device kernels (zero-copy
// streaming for tiny control/activation buffers).  Both host and device
// pointers are returned; free with gpu_host_free_mapped.
int gpu_host_alloc_mapped(void ** host_ptr, void ** dev_ptr, size_t nbytes);
bool gpu_host_free_mapped(void * host_ptr);
// Async H2D copy without recording an event (caller records one marker for a
// group of copies on the same stream).
bool gpu_h2d_copy_only(GpuHandle * h, void * dst_dev, const void * src_host,
                       size_t nbytes, void * stream);
// Async D2D copy without recording an event (caller records one copy marker).
bool gpu_d2d_copy_only(GpuHandle * h, void * dst_dev, const void * src_dev,
                       size_t nbytes);
// Record a completion marker on the copy stream.
uint64_t gpu_copy_marker(GpuHandle * h);
// Batch H2D: issue count (1..8) independent host->device copies concurrently on
// the backend's dedicated copy-worker streams.  Each host source copy is a
// driver-blocking pageable staging copy; running the tensors of one expert
// (gate/up/down) on separate workers overlaps those host copies while
// preserving the exact per-copy event contract (each out_events[i] is recorded
// on that copy's stream before this call returns; GPU completion is not
// waited).  Returns true iff all copies were submitted; on failure all events
// created by this call are released and out_events are zeroed.
bool gpu_h2d_async_batch(GpuHandle * h, int count, void * const * dst_dev,
                         const void * const * src_host, const size_t * nbytes,
                         uint64_t * out_events);
uint64_t gpu_d2h_async(GpuHandle * h, void * dst_host, const void * src_dev, size_t nbytes,
                       void * stream_override = nullptr);
uint64_t gpu_d2d_async(GpuHandle * h, void * dst_dev, const void * src_dev, size_t nbytes);

// Record a completion marker on the compute stream, e.g. "these expert slots /
// this KV page are no longer read by the GPU".  Returns an event id like the
// async copies (0 on failure).
uint64_t gpu_compute_marker(GpuHandle * h);

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------
bool gpu_event_wait_compute(GpuHandle * h, uint64_t ev); // compute stream waits for ev (no host block)
bool gpu_event_wait_copy(GpuHandle * h, uint64_t ev);
bool gpu_event_ready(GpuHandle * h, uint64_t ev);        // non-blocking query
bool gpu_event_sync(GpuHandle * h, uint64_t ev);         // host blocks until ev completes
void gpu_event_release(GpuHandle * h, uint64_t ev);
// Elapsed GPU time between two recorded event ids (both already completed).
bool gpu_event_elapsed_ms(GpuHandle * h, uint64_t ev_a, uint64_t ev_b, double * out_ms);
// Timing-enabled event helpers for profiling only (default paths use pooled
// timing-disabled events).  All recorded on the compute stream.
void * gpu_timed_event_create();
bool gpu_timed_event_record(GpuHandle * h, void * ev);
bool gpu_timed_event_elapsed_ms(void * ev_a, void * ev_b, double * out_ms);
void gpu_timed_event_destroy(void * ev);

// ---------------------------------------------------------------------------
// Scratch workspace (bump arena; reset at token / verify-block boundaries)
// ---------------------------------------------------------------------------
GpuWorkspace * gpu_workspace_create(GpuHandle * h, size_t bytes);
void gpu_workspace_reset(GpuWorkspace * ws);
void * gpu_workspace_alloc(GpuWorkspace * ws, size_t nbytes); // 256-byte aligned; nullptr on OOM
size_t gpu_workspace_capacity(const GpuWorkspace * ws);
size_t gpu_workspace_used(const GpuWorkspace * ws);
void gpu_workspace_destroy(GpuWorkspace * ws);

// ---------------------------------------------------------------------------
// Quantized / float matmul — device pointers, compute stream, async
// ---------------------------------------------------------------------------
//   y[t][r] = sum_{c < cols} W[r][c] * x[t][c],  t in [0, m)
//   W rows are GGUF-quantized rows of `cols` elements; w_type uses the numeric
//   si::GgufType values: F32=0, F16=1, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14,
//   BF16=30 (a superset such as IQ4_NL may be supported by W1 for the PLE
//   table; unsupported types return false).
//   x is [m][cols] row-major f32, y is [m][rows] row-major f32 (device ptrs).
//   m == 1 is the decode GEMV path; m > 1 is the prefill / MTP-verify GEMM path.
//   Returns false on validation or launch failure; NEVER synchronizes.
bool gpu_matmul(GpuHandle * h, const void * w_dev, int w_type, int rows, int cols,
                int m, const float * x_dev, float * y_dev);

// ---------------------------------------------------------------------------
// Grouped MoE expert GEMM over resident slot pools (compute stream, async)
// ---------------------------------------------------------------------------
// Slot pool layout (owned by W4 ExpertCache, consumed here): per layer and per
// matrix kind one contiguous device pool holds n_slots slots back-to-back in
// GGUF quant layout:
//   gate / up pools : each slot is `ff` rows x `hidden` cols
//   down pool       : each slot is `hidden` rows x `ff` cols
//   slot s occupies [s * stride, (s + 1) * stride), stride = quant_row_bytes(cols) * rows
// Routing arrays are device pointers:
//   slot_map[n_experts]          : slot index in [0, n_slots) or -1 (absent -> skip k)
//   token_experts[n_tokens*top_k]: expert id for token t, rank k
//   token_weights[n_tokens*top_k]: normalized routing weight
// For each (t, k) whose expert is resident the kernel computes
//   h = silu(gate_slot * x[t]) * (up_slot * x[t]);  out[t] += w * (down_slot * h)
// with out[t] zeroed at entry (no shared expert here; shared expert is a
// separate dense matmul + swiglu + combine issued by the caller).
struct GpuMoeGroupedArgs {
    const void * gate_slots;
    const void * up_slots;
    const void * down_slots;
    const int32_t * slot_map;
    const int32_t * token_experts;
    const float * token_weights;
    int w_type;
    // Zero means the down projection uses w_type.  Real Qwen4 experts use
    // Q4_K gate/up and Q5_K down.
    int down_w_type = 0;
    int n_tokens;
    int top_k;
    int n_slots;
    int n_experts;
    int hidden;
    int ff;
    size_t slot_stride_gate_up;
    size_t slot_stride_down;
    const float * x;
    float * out;
    // Transformer layer index for per-layer backend tuning; -1 = unknown.
    int layer = -1;
};
bool gpu_moe_grouped(GpuHandle * h, const GpuMoeGroupedArgs & args);

// ---------------------------------------------------------------------------
// Telemetry / accounting (used by M0 gate checks and tests)
// ---------------------------------------------------------------------------
struct GpuBackendStats {
    uint64_t device_bytes_live = 0;      // live alloc/upload bytes
    uint64_t device_bytes_peak = 0;
    uint64_t h2d_bytes = 0;              // all synchronous + asynchronous H2D byte totals
    uint64_t d2h_bytes = 0;
    uint64_t copy_ops = 0;
    uint64_t compute_ops = 0;            // matmul / grouped / marker enqueue count
    uint64_t host_syncs = 0;             // gpu_compute_sync + gpu_event_sync + gpu_copy_sync calls
    uint64_t events_live = 0;
    uint32_t upload_count = 0;           // gpu_upload() calls
};
bool gpu_stats(const GpuHandle * h, GpuBackendStats * out);
size_t gpu_bytes_used(const GpuHandle * h);
int gpu_upload_count(const GpuHandle * h);

} // namespace si