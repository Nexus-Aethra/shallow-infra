// Shallow Infra — versioned pure-C GPU backend driver contract.
//
// Kernel/driver split:
//   * NexusDB vram_engine owns logical pages / tiers / catalog / policy and
//     only calls its narrow si_vram_backend_ops_t.
//   * The concrete hardware driver lives in plugins/shallow-infra-backend-*.
//     Every backend plugin MUST export `si_backend_driver_api()` returning a
//     table satisfying this contract (abi_version, struct_size and all
//     mandatory ops non-null).  No HIP/CUDA headers or model constants belong
//     in this header.
//   * The engine / memory composition root validates the table, opens the
//     bound card, adapts driver ops to si_vram_backend_ops_t and injects that
//     into NexusDB.  Missing/incompatible driver => fail-fast before any
//     ModelSlot is mounted.
//
// Valid C11 and C++17.  Pure data/function pointers only.
#ifndef SHALLOW_INFRA_BACKEND_DRIVER_API_H
#define SHALLOW_INFRA_BACKEND_DRIVER_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SI_BACKEND_DRIVER_ABI_VERSION 1u
#define SI_BACKEND_DRIVER_MAX_CARD_INDEX 1024u
#define SI_BACKEND_FAMILY_MI50_GFX906 0x906u

#define SI_BACKEND_CAP_PINNED_HOST (1u << 0)
#define SI_BACKEND_CAP_ASYNC_COPY (1u << 1)
#define SI_BACKEND_CAP_DEVICE_SYNC (1u << 2)
#define SI_BACKEND_CAP_EVENT_WAIT (1u << 3)

#define SI_BACKEND_COPY_H2D 0u
#define SI_BACKEND_COPY_D2H 1u
#define SI_BACKEND_COPY_D2D 2u

typedef struct si_backend_probe_info {
    uint32_t struct_size;
    uint32_t abi_version;
    const char *driver_name;
    uint32_t backend_family;
    uint32_t capabilities;
    uint32_t max_card_index;
    uint32_t reserved0;
} si_backend_probe_info_t;

typedef struct si_backend_mem_info {
    uint64_t total_bytes;
    uint64_t free_bytes;
    uint64_t page_bytes;
    uint64_t alignment_bytes;
} si_backend_mem_info_t;

typedef struct si_backend_copy_request {
    uint32_t direction;   /* SI_BACKEND_COPY_* */
    uint32_t reserved;
    void *dst;
    const void *src;
    uint64_t bytes;
    void *stream;         /* NULL = default stream */
} si_backend_copy_request_t;

typedef struct si_backend_card si_backend_card_t;

typedef struct si_backend_driver_api {
    uint32_t struct_size;
    uint32_t abi_version;
    const char *driver_name;
    uint32_t backend_family;

    int (*probe)(si_backend_probe_info_t *out);
    int (*open_card)(uint32_t card_index, si_backend_card_t **out_card);
    void (*close_card)(si_backend_card_t *card);
    int (*mem_info)(si_backend_card_t *card, si_backend_mem_info_t *out);

    void *(*hbm_alloc)(si_backend_card_t *card, uint64_t bytes, uint32_t alignment);
    int (*hbm_free)(si_backend_card_t *card, void *ptr, uint64_t bytes);
    void *(*host_alloc)(si_backend_card_t *card, uint64_t bytes, uint32_t alignment, int pinned);
    int (*host_free)(si_backend_card_t *card, void *ptr, uint64_t bytes);

    int (*copy_h2d)(si_backend_card_t *card, void *dst, const void *src,
                    uint64_t bytes, void *stream);
    int (*copy_d2h)(si_backend_card_t *card, void *dst, const void *src,
                    uint64_t bytes, void *stream);
    int (*copy_d2d)(si_backend_card_t *card, void *dst, const void *src,
                    uint64_t bytes, void *stream);
    int (*memset_hbm)(si_backend_card_t *card, void *dst, uint32_t value,
                      uint64_t bytes, void *stream);

    int (*stream_create)(si_backend_card_t *card, int non_blocking, void **out_stream);
    int (*stream_destroy)(si_backend_card_t *card, void *stream);
    int (*stream_sync)(si_backend_card_t *card, void *stream);
    int (*stream_wait_event)(si_backend_card_t *card, void *stream, void *event);
    int (*device_sync)(si_backend_card_t *card);

    int (*event_create)(si_backend_card_t *card, int blocking_sync, void **out_event);
    int (*event_destroy)(si_backend_card_t *card, void *event);
    int (*event_record)(si_backend_card_t *card, void *event, void *stream);
    int (*event_wait)(si_backend_card_t *card, void *event, void *stream);
    int (*event_query)(si_backend_card_t *card, void *event, int *out_ready);
    int (*event_sync)(si_backend_card_t *card, void *event);

    /* Async copy + fence ownership: begin_copy returns a driver-owned fence;
     * poll_fence reports 1 ready / 0 pending / <0 error; release_fence
     * destroys the fence (caller must have drained or completed it). */
    int (*begin_copy)(si_backend_card_t *card, const si_backend_copy_request_t *req,
                      uint64_t *out_fence);
    int (*poll_fence)(si_backend_card_t *card, uint64_t fence, int *out_ready);
    int (*release_fence)(si_backend_card_t *card, uint64_t fence);
} si_backend_driver_api_t;

/* Optional plugin export (dlsym):
 *   const si_backend_driver_api_t *si_backend_driver_api(void);
 *   uint32_t si_backend_driver_contract_version(void); */

static inline int si_backend_driver_validate(const si_backend_driver_api_t *api,
                                             uint32_t required_caps) {
    if (!api) return -1;
    if (api->struct_size < sizeof(si_backend_driver_api_t)) return -2;
    if (api->abi_version != SI_BACKEND_DRIVER_ABI_VERSION) return -3;
    if (!api->driver_name || !api->driver_name[0]) return -4;
    if (!api->probe || !api->open_card || !api->close_card || !api->mem_info ||
        !api->hbm_alloc || !api->hbm_free || !api->host_alloc || !api->host_free ||
        !api->copy_h2d || !api->copy_d2h || !api->copy_d2d || !api->memset_hbm ||
        !api->stream_create || !api->stream_destroy || !api->stream_sync ||
        !api->stream_wait_event || !api->device_sync ||
        !api->event_create || !api->event_destroy || !api->event_record ||
        !api->event_wait || !api->event_query || !api->event_sync ||
        !api->begin_copy || !api->poll_fence || !api->release_fence) {
        return -5;
    }
    if (required_caps != 0) {
        si_backend_probe_info_t info;
        for (size_t i = 0; i < sizeof(info); ++i) ((unsigned char *)&info)[i] = 0;
        if (api->probe(&info) != 0) return -6;
        if ((info.capabilities & required_caps) != required_caps) return -7;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif  /* SHALLOW_INFRA_BACKEND_DRIVER_API_H */
