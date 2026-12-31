#pragma once
// Cross-plugin C ABI for the built-in timeline tracer. The single tracer
// instance lives in libshallow_infra_engine_core.so. Default off: when disabled
// every hot-path entry point returns after one relaxed atomic load.

#if defined(_WIN32)
#define SI_TIMELINE_API __declspec(dllexport)
#else
#define SI_TIMELINE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// CPU nested span begin/end. Static string literals are expected for name/cat
// so recording performs zero string copies. begin returns 1 iff a span was
// pushed (pair end only when begin returned 1).
SI_TIMELINE_API int si_timeline_span_begin(const char * name,
                                          const char * cat, int arg);
SI_TIMELINE_API void si_timeline_span_end(void);

// Give a descriptive name to the current thread's CPU lane.
SI_TIMELINE_API void si_timeline_name_thread(const char * label);

// Register a stream pointer -> human readable GPU lane label.
SI_TIMELINE_API void si_timeline_register_stream(void * stream,
                                                const char * label);

// Token boundary tick for auto start/stop captures (pass current position).
SI_TIMELINE_API void si_timeline_token_tick(int pos);

// Immediate start; tokens <= 0 means run until si_timeline_stop(), otherwise
// capture that many forward tokens and auto-stop+write on the next tick.
// Returns 0 on success.
SI_TIMELINE_API int si_timeline_start(const char * out_path, int tokens,
                                     int gpu_kernels, int gpu_copies);

// Arm auto-start at next forward tick with pos == start_pos.
SI_TIMELINE_API int si_timeline_arm(const char * out_path, int start_pos,
                                   int tokens, int gpu_kernels, int gpu_copies);

// Stop capture and flush Chrome Trace JSON (idempotent; safe when idle).
SI_TIMELINE_API void si_timeline_stop(void);

// 1 while actively collecting, 0 otherwise.
SI_TIMELINE_API int si_timeline_is_enabled(void);

#ifdef __cplusplus
} // extern "C"

struct SiTraceSpan {
    bool active_;
    SiTraceSpan(const char * name, const char * cat, int arg = 0) : active_(false) {
        active_ = (si_timeline_span_begin(name, cat, arg) != 0);
    }
    ~SiTraceSpan() { endNow(); }
    void endNow() {
        if (active_) { si_timeline_span_end(); active_ = false; }
    }
    SiTraceSpan(const SiTraceSpan &) = delete;
    SiTraceSpan & operator=(const SiTraceSpan &) = delete;
};
#endif
