// shallow-infra-memory — frozen C ABI (version header + export macros +
// status codes + pure-C backend function table + single-instance ownership).
//
// ABI policy (docs/design/09_MEMORY_CORE_ABI_V0.md):
//   * ABI v0 is frozen: exported symbol names, status values and POD layouts
//     are append-only.  Breaking changes increment SI_MEMORY_ABI_MAJOR
//     (soname libshallow_infra_memory.so.<major>).
//   * The C ABI is SELF-CONTAINED pure C: callers never pass C++ interface
//     pointers (IMemoryBackend*) or throw C++ exceptions across the boundary.
//     The physical device backend is supplied as a pure-C function table
//     (si_memory_backend_ops_t) with user_data; every exported function
//     catches C++ exceptions and maps them to a si_memory_status_t.
//   * Every input POD struct starts with si_memory_struct_header_t carrying
//     struct_size + abi_version.  Callers MUST set both (see
//     si_memory_fill_header).  The library rejects a different major version
//     with SI_MEMORY_ERR_UNSUPPORTED_VERSION and a struct_size smaller than
//     the version the library was built against with
//     SI_MEMORY_ERR_INVALID_ARGUMENT.  New fields are only appended.
//   * Opaque handles are process-stable TOKENS (index + generation in an
//     external registry) — they are never dereferenced by callers, and
//     destroying/using a stale or duplicate handle returns INVALID_ARGUMENT
//     (no use-after-free).
//   * The shared library exports ONLY the si_* C symbols below (built with
//     hidden visibility + linker version script).
//   * Event / fence tokens (si_memory_event_t) are opaque backend event
//     handles (never freed by the library).
//
// ARCHITECTURE: logical pages / tier placement / eviction / catalog authority
// is the NexusDB vram-engine Rust C ABI (include/nexusdb_vram_engine.h).
// This library is ONLY the HBM/device adapter (physical pages, PTE table,
// segment table, device backend ops).  See docs/design/09.
//
// Valid C11 and C++17; no model constants, no backend/HIP headers.
#ifndef SHALLOW_INFRA_MEMORY_ABI_H
#define SHALLOW_INFRA_MEMORY_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SI_MEMORY_ABI_MAJOR 0u
#define SI_MEMORY_ABI_MINOR 1u
#define SI_MEMORY_ABI_PATCH 0u
#define SI_MEMORY_ABI_VERSION                                              \
    ((uint32_t)((SI_MEMORY_ABI_MAJOR << 16) | (SI_MEMORY_ABI_MINOR << 8) | \
                SI_MEMORY_ABI_PATCH))
#define SI_MEMORY_ABI_VERSION_STRING "0.1.0"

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

#if defined(__cplusplus)
#define SI_MEMORY_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define SI_MEMORY_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define SI_MEMORY_STATIC_ASSERT(cond, msg)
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
    SI_MEMORY_ERR_BUSY = 12,
    SI_MEMORY_ERR_INTERNAL = 13
} si_memory_status_t;

// Common first member of every C ABI input struct.
typedef struct si_memory_struct_header {
    uint32_t struct_size;  // sizeof(the enclosing struct)
    uint32_t abi_version;  // SI_MEMORY_ABI_VERSION at caller build time
} si_memory_struct_header_t;

// Opaque backend event / compute-fence token (caller-owned, never freed here).
typedef void * si_memory_event_t;

// ---- pure-C physical device backend function table -------------------------
// Mirrors si::memory::IMemoryBackend 1:1 without any C++ class/vtable across
// the ABI.  All callbacks except device_alloc/host_alloc/stream_create/
// event_create/event_query/name return 0 on success and non-zero on error;
// event_query returns 1 ready, 0 pending, <0 error.  `stream`/`event` are
// opaque backend handles (NULL stream = default stream).
typedef struct si_memory_backend_ops {
    si_memory_struct_header_t header;  // struct_size = sizeof(si_memory_backend_ops_t)
    void * user_data;
    const char * (*name)(void * ud);
    void * (*device_alloc)(void * ud, uint64_t bytes);
    int (*device_free)(void * ud, void * ptr, uint64_t bytes);
    int (*memory_info)(void * ud, uint64_t * out_free_bytes,
                       uint64_t * out_total_bytes);
    void * (*host_alloc)(void * ud, uint64_t bytes, uint32_t pinned);
    int (*host_free)(void * ud, void * ptr, uint64_t bytes);
    int (*h2d)(void * ud, void * dst_dev, const void * src_host,
               uint64_t bytes, void * stream);
    int (*d2h)(void * ud, void * dst_host, const void * src_dev,
               uint64_t bytes, void * stream);
    int (*d2d)(void * ud, void * dst_dev, const void * src_dev,
               uint64_t bytes, void * stream);
    int (*memset_device)(void * ud, void * dst_dev, int value, uint64_t bytes,
                         void * stream);
    void * (*stream_create)(void * ud, uint32_t non_blocking);
    int (*stream_destroy)(void * ud, void * stream);
    int (*stream_sync)(void * ud, void * stream);
    int (*stream_wait_event)(void * ud, void * stream, void * event);
    int (*device_sync)(void * ud);
    void * (*event_create)(void * ud, uint32_t blocking_sync);
    int (*event_destroy)(void * ud, void * event);
    int (*event_record)(void * ud, void * event, void * stream);
    int (*event_wait)(void * ud, void * event, void * stream);
    int (*event_query)(void * ud, void * event);
    int (*event_sync)(void * ud, void * event);
} si_memory_backend_ops_t;

// ---- library / version -----------------------------------------------------
SI_MEMORY_API uint32_t si_memory_abi_version(void);
SI_MEMORY_API const char * si_memory_abi_version_string(void);
SI_MEMORY_API const char * si_memory_library_version(void);
SI_MEMORY_API const char * si_memory_status_string(si_memory_status_t status);
// Sets header->struct_size = struct_size and header->abi_version = current.
SI_MEMORY_API void si_memory_fill_header(si_memory_struct_header_t * header,
                                         uint32_t struct_size);

// ---- single-instance ownership contract -----------------------------------
// Exactly one si::memory::MemoryInstance exists per process; it owns the
// single VramManager (one "device_arena" pool of hbm_budget_bytes, 0 = backend
// memory_info().free_bytes) and the copied backend ops table.
//   * si_memory_instance_create fails ALREADY_EXISTS while an instance exists;
//   * si_memory_instance_destroy fails BUSY while any handle is alive or any
//     VramManager lease remains;
//   * backend_ops is copied by value; the caller's struct may be released
//     after create returns.  user_data stays borrowed (must outlive instance).
typedef struct si_memory_instance_s si_memory_instance_t;
typedef struct si_page_pool_s si_page_pool_t;
typedef struct si_page_table_s si_page_table_t;
typedef struct si_segment_pool_s si_segment_pool_t;
typedef struct si_segment_table_s si_segment_table_t;

typedef struct si_memory_instance_desc {
    si_memory_struct_header_t header;
    const si_memory_backend_ops_t * backend_ops;  // pure C function table, copied
    uint64_t hbm_budget_bytes;  // 0 = memory_info().free_bytes
} si_memory_instance_desc_t;

SI_MEMORY_API si_memory_status_t
si_memory_instance_create(const si_memory_instance_desc_t * desc,
                          si_memory_instance_t ** out_instance);
// Returns the current instance or SI_MEMORY_ERR_NO_INSTANCE.
SI_MEMORY_API si_memory_status_t
si_memory_instance_get(si_memory_instance_t ** out_instance);
// Destroys the instance (must equal the current one).  Fails BUSY when live
// handles or VramManager leases remain.
SI_MEMORY_API si_memory_status_t
si_memory_instance_destroy(si_memory_instance_t * instance);
SI_MEMORY_API si_memory_status_t
si_memory_instance_live_handles(si_memory_instance_t * instance,
                                uint32_t * out_count);

SI_MEMORY_STATIC_ASSERT(sizeof(si_memory_struct_header_t) == 8,
                        "si_memory_struct_header_t must be 8 bytes");
SI_MEMORY_STATIC_ASSERT(sizeof(si_memory_instance_desc_t) == 24,
                        "si_memory_instance_desc_t layout frozen");

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SHALLOW_INFRA_MEMORY_ABI_H */
