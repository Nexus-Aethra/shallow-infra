// shallow-infra-memory — frozen C ABI v0 (version header + export macros +
// status codes + common POD header).
//
// ABI policy (docs/design/09_MEMORY_CORE_ABI_V0.md):
//   * ABI v0 is frozen: exported symbol names, status values and POD layouts
//     in this directory are append-only.  Breaking changes increment
//     SI_MEMORY_ABI_MAJOR (soname libshallow_infra_memory.so.<major>).
//   * Every input POD struct starts with si_memory_struct_header_t carrying
//     struct_size + abi_version.  Callers MUST set both (see
//     si_memory_fill_header).  The library rejects a different major version
//     with SI_MEMORY_ERR_UNSUPPORTED_VERSION and a struct_size smaller than
//     the version the library was built against with
//     SI_MEMORY_ERR_INVALID_ARGUMENT.  New fields are only appended.
//   * The shared library exports ONLY the si_* C symbols below (built with
//     hidden visibility).  The C++ API (si::memory::*) lives in the headers
//     and is delivered through the static archive libshallow_infra_memory.a.
//   * Event / fence tokens (si_memory_event_t) are opaque caller-owned
//     backend event handles (IMemoryBackend::event_*), never freed by the
//     library.
//
// This header is valid C11 and C++17; no model constants, no backend/HIP
// headers.
#ifndef SHALLOW_INFRA_MEMORY_ABI_H
#define SHALLOW_INFRA_MEMORY_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SI_MEMORY_ABI_MAJOR 0u
#define SI_MEMORY_ABI_MINOR 0u
#define SI_MEMORY_ABI_PATCH 0u
#define SI_MEMORY_ABI_VERSION                                              \
    ((uint32_t)((SI_MEMORY_ABI_MAJOR << 16) | (SI_MEMORY_ABI_MINOR << 8) | \
                SI_MEMORY_ABI_PATCH))
#define SI_MEMORY_ABI_VERSION_STRING "0.0.0"

#if defined(_WIN32)
#if defined(SI_MEMORY_BUILDING_SHARED)
#define SI_MEMORY_API __declspec(dllexport)
#elif defined(SI_MEMORY_USING_SHARED)
#define SI_MEMORY_API __declspec(dllimport)
#else
#define SI_MEMORY_API
#endif
#else
#if defined(SI_MEMORY_BUILDING_SHARED)
#define SI_MEMORY_API __attribute__((visibility("default")))
#else
#define SI_MEMORY_API
#endif
#endif

typedef enum si_memory_status {
    SI_MEMORY_OK = 0,
    SI_MEMORY_ERR_INVALID_ARGUMENT = 1,
    SI_MEMORY_ERR_UNSUPPORTED_VERSION = 2,
    SI_MEMORY_ERR_ALREADY_EXISTS = 3,
    SI_MEMORY_ERR_NO_INSTANCE = 4,
    SI_MEMORY_ERR_NOT_INITIALIZED = 5,
    SI_MEMORY_ERR_ALLOC_FAILED = 6,
    SI_MEMORY_ERR_BAD_STATE = 7,
    SI_MEMORY_ERR_NOT_READY = 8,
    SI_MEMORY_ERR_STALE_GENERATION = 9,
    SI_MEMORY_ERR_NOT_FOUND = 10,
    SI_MEMORY_ERR_OUT_OF_RANGE = 11,
    SI_MEMORY_ERR_BUSY = 12
} si_memory_status_t;

// Common first member of every C ABI input struct.
typedef struct si_memory_struct_header {
    uint32_t struct_size;  // sizeof(the enclosing struct)
    uint32_t abi_version;  // SI_MEMORY_ABI_VERSION at caller build time
} si_memory_struct_header_t;

// Opaque backend event / compute-fence token (caller-owned, never freed here).
typedef void * si_memory_event_t;

// ---- library / version -----------------------------------------------------
// Runtime ABI version of the loaded library (must equal SI_MEMORY_ABI_VERSION
// of the header a caller was compiled against, ignoring the patch byte).
SI_MEMORY_API uint32_t si_memory_abi_version(void);
SI_MEMORY_API const char * si_memory_abi_version_string(void);
SI_MEMORY_API const char * si_memory_library_version(void);
SI_MEMORY_API const char * si_memory_status_string(si_memory_status_t status);
// Sets header->struct_size = struct_size and header->abi_version = current.
SI_MEMORY_API void si_memory_fill_header(si_memory_struct_header_t * header,
                                         uint32_t struct_size);

// ---- single-instance ownership contract -----------------------------------
// Exactly one si::memory::MemoryInstance may exist per process (it owns the
// VramManager and the backend binding).  All pool/table handles belong to the
// instance and are counted as live handles:
//   * si_memory_instance_create fails with ALREADY_EXISTS while an instance
//     exists (the existing instance is untouched);
//   * si_memory_instance_destroy fails with BUSY while any handle is alive;
//   * destroying every handle first, then the instance, releases everything.
typedef struct si_memory_instance_s si_memory_instance_t;
typedef struct si_page_pool_s si_page_pool_t;
typedef struct si_page_table_s si_page_table_t;
typedef struct si_segment_pool_s si_segment_pool_t;
typedef struct si_segment_table_s si_segment_table_t;

typedef struct si_memory_instance_desc {
    si_memory_struct_header_t header;
    // Process-local IMemoryBackend* (C++ interface pointer).  Must outlive
    // the instance.
    void * backend;
    // Optional process-local IPageBackingStore* (logical-page authority, e.g.
    // the embedded NexusDB adapter).  nullptr = no backing authority bound.
    // Must outlive the instance.  The memory library never implements storage.
    void * page_backing_store;
} si_memory_instance_desc_t;

SI_MEMORY_API si_memory_status_t
si_memory_instance_create(const si_memory_instance_desc_t * desc,
                          si_memory_instance_t ** out_instance);
// Returns the current instance or SI_MEMORY_ERR_NO_INSTANCE.
SI_MEMORY_API si_memory_status_t
si_memory_instance_get(si_memory_instance_t ** out_instance);
// Destroys the instance (must equal the current one).  Fails BUSY when live
// handles remain.  Also shuts the owned VramManager down.
SI_MEMORY_API si_memory_status_t
si_memory_instance_destroy(si_memory_instance_t * instance);
SI_MEMORY_API si_memory_status_t
si_memory_instance_live_handles(si_memory_instance_t * instance,
                                uint32_t * out_count);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SHALLOW_INFRA_MEMORY_ABI_H */