// MI50/gfx906 backend driver — implements the pure-C si_backend_driver_api_t.
// This is the Linux-kernel/driver boundary: the backend plugin owns all HIP
// device memory/stream/event/copy details; engine/NexusDB only see this table.
#include "shallow_infra/memory/backend_driver_api.h"
#include "core/gfx906_memory_abi.h"
#include "core/mi50_card_api.h"

#include <cstdio>
#include <cstring>

namespace {

struct DriverCard {
    uint32_t index = 0;
    bool open = false;
};

DriverCard g_card;

int drv_probe(si_backend_probe_info_t *out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    out->struct_size = sizeof(*out);
    out->abi_version = SI_BACKEND_DRIVER_ABI_VERSION;
    out->driver_name = "hip-gfx906-mi50";
    out->backend_family = SI_BACKEND_FAMILY_MI50_GFX906;
    out->capabilities = SI_BACKEND_CAP_PINNED_HOST | SI_BACKEND_CAP_ASYNC_COPY |
                        SI_BACKEND_CAP_DEVICE_SYNC | SI_BACKEND_CAP_EVENT_WAIT;
    out->max_card_index = SI_BACKEND_DRIVER_MAX_CARD_INDEX;
    return 0;
}

int drv_open_card(uint32_t card_index, si_backend_card_t **out_card) {
    if (!out_card || card_index > SI_BACKEND_DRIVER_MAX_CARD_INDEX) return -1;
    char cfg[32];
    std::snprintf(cfg, sizeof(cfg), "card=%u", card_index);
    if (si_mi50_card_configure(cfg) != 0) return -2;
    if (si_hip_gfx906_device_index() != static_cast<int>(card_index)) return -3;
    g_card.index = card_index;
    g_card.open = true;
    *out_card = reinterpret_cast<si_backend_card_t *>(&g_card);
    return 0;
}

void drv_close_card(si_backend_card_t *card) {
    if (card == reinterpret_cast<si_backend_card_t *>(&g_card)) g_card.open = false;
}

int drv_mem_info(si_backend_card_t *card, si_backend_mem_info_t *out) {
    if (!card || !out) return -1;
    std::memset(out, 0, sizeof(*out));
    size_t free_b = 0, total_b = 0;
    if (si_hip_gfx906_mem_info(&free_b, &total_b) != 0) return -2;
    out->total_bytes = total_b;
    out->free_bytes = free_b;
    out->page_bytes = 4096;
    out->alignment_bytes = 256;
    return 0;
}

void *drv_hbm_alloc(si_backend_card_t *card, uint64_t bytes, uint32_t /*alignment*/) {
    if (!card || bytes == 0) return nullptr;
    void *p = nullptr;
    if (si_hip_gfx906_mem_alloc(&p, static_cast<size_t>(bytes)) != 0) return nullptr;
    return p;
}

int drv_hbm_free(si_backend_card_t *card, void *ptr, uint64_t bytes) {
    if (!card) return -1;
    if (!ptr) return 0;
    return si_hip_gfx906_mem_free(ptr, static_cast<size_t>(bytes));
}

void *drv_host_alloc(si_backend_card_t *card, uint64_t bytes, uint32_t /*alignment*/,
                     int pinned) {
    if (!card || bytes == 0) return nullptr;
    void *p = nullptr;
    if (si_hip_gfx906_mem_host_alloc(&p, static_cast<size_t>(bytes), pinned ? 1 : 0) != 0)
        return nullptr;
    return p;
}

int drv_host_free(si_backend_card_t *card, void *ptr, uint64_t bytes) {
    if (!card) return -1;
    if (!ptr) return 0;
    return si_hip_gfx906_mem_host_free(ptr, static_cast<size_t>(bytes));
}

int drv_copy_h2d(si_backend_card_t *card, void *dst, const void *src,
                 uint64_t bytes, void *stream) {
    if (!card) return -1;
    return si_hip_gfx906_mem_h2d(dst, src, static_cast<size_t>(bytes), stream);
}
int drv_copy_d2h(si_backend_card_t *card, void *dst, const void *src,
                 uint64_t bytes, void *stream) {
    if (!card) return -1;
    return si_hip_gfx906_mem_d2h(dst, src, static_cast<size_t>(bytes), stream);
}
int drv_copy_d2d(si_backend_card_t *card, void *dst, const void *src,
                 uint64_t bytes, void *stream) {
    if (!card) return -1;
    return si_hip_gfx906_mem_d2d(dst, src, static_cast<size_t>(bytes), stream);
}
int drv_memset_hbm(si_backend_card_t *card, void *dst, uint32_t value,
                   uint64_t bytes, void *stream) {
    if (!card) return -1;
    return si_hip_gfx906_mem_memset(dst, static_cast<int>(value),
                                    static_cast<size_t>(bytes), stream);
}

int drv_stream_create(si_backend_card_t *card, int non_blocking, void **out_stream) {
    if (!card || !out_stream) return -1;
    return si_hip_gfx906_stream_create(out_stream, non_blocking);
}
int drv_stream_destroy(si_backend_card_t *card, void *stream) {
    return card ? si_hip_gfx906_stream_destroy(stream) : -1;
}
int drv_stream_sync(si_backend_card_t *card, void *stream) {
    return card ? si_hip_gfx906_stream_sync(stream) : -1;
}
int drv_stream_wait_event(si_backend_card_t *card, void *stream, void *event) {
    return card ? si_hip_gfx906_stream_wait_event(stream, event) : -1;
}
int drv_device_sync(si_backend_card_t *card) {
    return card ? si_hip_gfx906_device_sync() : -1;
}

int drv_event_create(si_backend_card_t *card, int blocking_sync, void **out_event) {
    if (!card || !out_event) return -1;
    return si_hip_gfx906_event_create(out_event, blocking_sync);
}
int drv_event_destroy(si_backend_card_t *card, void *event) {
    return card ? si_hip_gfx906_event_destroy(event) : -1;
}
int drv_event_record(si_backend_card_t *card, void *event, void *stream) {
    return card ? si_hip_gfx906_event_record(event, stream) : -1;
}
int drv_event_wait(si_backend_card_t *card, void *event, void *stream) {
    return card ? si_hip_gfx906_event_wait(event, stream) : -1;
}
int drv_event_query(si_backend_card_t *card, void *event, int *out_ready) {
    if (!card || !event || !out_ready) return -1;
    int q = si_hip_gfx906_event_query(event);
    if (q < 0) return -2;
    *out_ready = q ? 1 : 0;
    return 0;
}
int drv_event_sync(si_backend_card_t *card, void *event) {
    return card ? si_hip_gfx906_event_sync(event) : -1;
}

int drv_begin_copy(si_backend_card_t *card, const si_backend_copy_request_t *req,
                   uint64_t *out_fence) {
    if (!card || !req || !out_fence || req->bytes == 0) return -1;
    void *event = nullptr;
    if (si_hip_gfx906_event_create(&event, 0) != 0 || !event) return -2;
    int rc = -3;
    if (req->direction == SI_BACKEND_COPY_H2D) {
        rc = si_hip_gfx906_mem_h2d(req->dst, req->src,
                                   static_cast<size_t>(req->bytes), req->stream);
    } else if (req->direction == SI_BACKEND_COPY_D2H) {
        rc = si_hip_gfx906_mem_d2h(req->dst, req->src,
                                   static_cast<size_t>(req->bytes), req->stream);
    } else if (req->direction == SI_BACKEND_COPY_D2D) {
        rc = si_hip_gfx906_mem_d2d(req->dst, req->src,
                                   static_cast<size_t>(req->bytes), req->stream);
    }
    if (rc != 0) {
        si_hip_gfx906_event_destroy(event);
        return -4;
    }
    if (si_hip_gfx906_event_record(event, req->stream) != 0) {
        si_hip_gfx906_event_destroy(event);
        return -5;
    }
    *out_fence = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(event));
    return 0;
}

int drv_poll_fence(si_backend_card_t *card, uint64_t fence, int *out_ready) {
    if (!card || fence == 0 || !out_ready) return -1;
    void *event = reinterpret_cast<void *>(static_cast<uintptr_t>(fence));
    int q = si_hip_gfx906_event_query(event);
    if (q < 0) return -2;
    *out_ready = q ? 1 : 0;
    return 0;
}

int drv_release_fence(si_backend_card_t *card, uint64_t fence) {
    if (!card || fence == 0) return 0;
    void *event = reinterpret_cast<void *>(static_cast<uintptr_t>(fence));
    return si_hip_gfx906_event_destroy(event);
}

const si_backend_driver_api_t kDriverApi = {
    sizeof(si_backend_driver_api_t),
    SI_BACKEND_DRIVER_ABI_VERSION,
    "hip-gfx906-mi50",
    SI_BACKEND_FAMILY_MI50_GFX906,
    &drv_probe,
    &drv_open_card,
    &drv_close_card,
    &drv_mem_info,
    &drv_hbm_alloc,
    &drv_hbm_free,
    &drv_host_alloc,
    &drv_host_free,
    &drv_copy_h2d,
    &drv_copy_d2h,
    &drv_copy_d2d,
    &drv_memset_hbm,
    &drv_stream_create,
    &drv_stream_destroy,
    &drv_stream_sync,
    &drv_stream_wait_event,
    &drv_device_sync,
    &drv_event_create,
    &drv_event_destroy,
    &drv_event_record,
    &drv_event_wait,
    &drv_event_query,
    &drv_event_sync,
    &drv_begin_copy,
    &drv_poll_fence,
    &drv_release_fence,
};

}  // namespace

extern "C" __attribute__((visibility("default")))
const si_backend_driver_api_t *si_backend_driver_api(void) {
    return &kDriverApi;
}

extern "C" __attribute__((visibility("default")))
uint32_t si_backend_driver_contract_version(void) {
    return SI_BACKEND_DRIVER_ABI_VERSION;
}
