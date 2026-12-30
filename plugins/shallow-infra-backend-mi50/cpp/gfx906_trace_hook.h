#pragma once
// Optional GPU launch/copy trace hook C ABI exported by the MI50 backend.
// Engine core registers callbacks here and enables a bitmask mode. When mode
// is 0 the --wrap entry points perform a single relaxed load and call __real_*.

#if defined(_WIN32)
#define SI_BACKEND_TRACE_API __declspec(dllexport)
#else
#define SI_BACKEND_TRACE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void * (*si_backend_trace_gpu_begin_fn)(const char * cat,
                                                const char * name,
                                                void * stream);
typedef void (*si_backend_trace_gpu_end_fn)(void * handle);

SI_BACKEND_TRACE_API void si_hip_gfx906_trace_set_hooks(
    si_backend_trace_gpu_begin_fn begin_fn,
    si_backend_trace_gpu_end_fn end_fn);

// mode bitmask: bit0 = kernels, bit1 = memcpy/memset. 0 disables all wrappers.
SI_BACKEND_TRACE_API void si_hip_gfx906_trace_set_mode(int mode);

#ifdef __cplusplus
}
#endif
