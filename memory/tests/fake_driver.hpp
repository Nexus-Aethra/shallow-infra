// Reusable fake backend driver implementing the pure-C driver contract
// (host heap simulates HBM/host; no HIP/ROCm).
#pragma once

#include "shallow_infra/memory/backend_driver_api.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace fake_driver {

struct Card {
    uint32_t index = 0;
    uint64_t total_bytes = 8ull << 20;
    uint64_t allocated_bytes = 0;
    uint64_t live_allocations = 0;
    uint32_t stream_count = 0;
    uint32_t event_count = 0;
    uint32_t copy_calls = 0;
    uint32_t fence_calls = 0;
    bool fail_alloc = false;
    bool fail_mem_info = false;
};

struct Handle {
    int kind = 0; // 1 stream, 2 event
    int ready = 0;
    uint64_t fence_id = 0;
};

struct State {
    Card card;
    const char *driver_name = "fake-driver";
    uint32_t capabilities = SI_BACKEND_CAP_PINNED_HOST | SI_BACKEND_CAP_ASYNC_COPY |
                            SI_BACKEND_CAP_DEVICE_SYNC | SI_BACKEND_CAP_EVENT_WAIT;
    uint32_t max_card_index = 8;
    uint32_t next_fence = 1;
    uint32_t open_calls = 0;
    uint32_t close_calls = 0;
    bool fail_stream_sync = false;
    bool fail_memset = false;
    uint32_t stream_sync_calls = 0;
    uint32_t memset_calls = 0;
};

inline State *state() {
    static State s;
    return &s;
}

inline void reset() { *state() = State{}; }

inline int probe(si_backend_probe_info_t *out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    out->struct_size = sizeof(*out);
    out->abi_version = SI_BACKEND_DRIVER_ABI_VERSION;
    out->driver_name = state()->driver_name;
    out->backend_family = 0xFA7Eu;
    out->capabilities = state()->capabilities;
    out->max_card_index = state()->max_card_index;
    return 0;
}
inline int open_card(uint32_t idx, si_backend_card_t **out) {
    if (!out || idx > state()->max_card_index) return -1;
    state()->card.index = idx;
    state()->open_calls++;
    *out = reinterpret_cast<si_backend_card_t *>(&state()->card);
    return 0;
}
inline void close_card(si_backend_card_t *card) {
    if (card) state()->close_calls++;
}
inline int mem_info(si_backend_card_t *, si_backend_mem_info_t *out) {
    if (!out || state()->card.fail_mem_info) return -1;
    out->total_bytes = state()->card.total_bytes;
    out->free_bytes = state()->card.total_bytes - state()->card.allocated_bytes;
    out->page_bytes = 4096;
    out->alignment_bytes = 256;
    return 0;
}
inline void *hbm_alloc(si_backend_card_t *, uint64_t bytes, uint32_t) {
    if (bytes == 0 || state()->card.fail_alloc) return nullptr;
    if (state()->card.allocated_bytes + bytes > state()->card.total_bytes) return nullptr;
    void *p = std::malloc(static_cast<size_t>(bytes));
    if (!p) return nullptr;
    state()->card.allocated_bytes += bytes;
    state()->card.live_allocations++;
    return p;
}
inline int hbm_free(si_backend_card_t *, void *ptr, uint64_t bytes) {
    if (!ptr) return 0;
    std::free(ptr);
    if (state()->card.allocated_bytes >= bytes) state()->card.allocated_bytes -= bytes;
    if (state()->card.live_allocations) state()->card.live_allocations--;
    return 0;
}
inline void *host_alloc(si_backend_card_t *, uint64_t bytes, uint32_t, int) {
    return bytes ? std::malloc(static_cast<size_t>(bytes)) : nullptr;
}
inline int host_free(si_backend_card_t *, void *ptr, uint64_t) {
    std::free(ptr);
    return 0;
}
inline int copy_h2d(si_backend_card_t *, void *dst, const void *src, uint64_t bytes, void *) {
    if (!dst || !src) return -1;
    std::memcpy(dst, src, static_cast<size_t>(bytes));
    state()->card.copy_calls++;
    return 0;
}
inline int copy_d2h(si_backend_card_t *, void *dst, const void *src, uint64_t bytes, void *) {
    if (!dst || !src) return -1;
    std::memcpy(dst, src, static_cast<size_t>(bytes));
    state()->card.copy_calls++;
    return 0;
}
inline int copy_d2d(si_backend_card_t *, void *dst, const void *src, uint64_t bytes, void *) {
    if (!dst || !src) return -1;
    std::memcpy(dst, src, static_cast<size_t>(bytes));
    state()->card.copy_calls++;
    return 0;
}
inline int memset_hbm(si_backend_card_t *, void *dst, uint32_t value, uint64_t bytes, void *) {
    if (!dst || state()->fail_memset) return -1;
    state()->memset_calls++;
    std::memset(dst, static_cast<int>(value), static_cast<size_t>(bytes));
    return 0;
}
inline int stream_create(si_backend_card_t *, int, void **out) {
    if (!out) return -1;
    auto *h = new Handle{1, 0, 0};
    state()->card.stream_count++;
    *out = h;
    return 0;
}
inline int stream_destroy(si_backend_card_t *, void *s) {
    if (!s) return 0;
    auto *h = static_cast<Handle *>(s);
    if (state()->card.stream_count) state()->card.stream_count--;
    delete h;
    return 0;
}
inline int stream_sync(si_backend_card_t *, void *) {
    state()->stream_sync_calls++;
    return state()->fail_stream_sync ? -1 : 0;
}
inline int stream_wait_event(si_backend_card_t *, void *, void *) { return 0; }
inline int device_sync(si_backend_card_t *) { return 0; }
inline int event_create(si_backend_card_t *, int, void **out) {
    if (!out) return -1;
    auto *h = new Handle{2, 0, 0};
    state()->card.event_count++;
    *out = h;
    return 0;
}
inline int event_destroy(si_backend_card_t *, void *e) {
    if (!e) return 0;
    auto *h = static_cast<Handle *>(e);
    if (state()->card.event_count) state()->card.event_count--;
    delete h;
    return 0;
}
inline int event_record(si_backend_card_t *, void *e, void *) {
    if (!e) return -1;
    static_cast<Handle *>(e)->ready = 1;
    return 0;
}
inline int event_wait(si_backend_card_t *, void *, void *) { return 0; }
inline int event_query(si_backend_card_t *, void *e, int *out) {
    if (!e || !out) return -1;
    *out = static_cast<Handle *>(e)->ready;
    return 0;
}
inline int event_sync(si_backend_card_t *, void *e) {
    if (!e) return -1;
    static_cast<Handle *>(e)->ready = 1;
    return 0;
}
inline int begin_copy(si_backend_card_t *, const si_backend_copy_request_t *req, uint64_t *out) {
    if (!req || !out || req->bytes == 0) return -1;
    if (req->direction == SI_BACKEND_COPY_H2D)
        std::memcpy(req->dst, req->src, static_cast<size_t>(req->bytes));
    else if (req->direction == SI_BACKEND_COPY_D2H)
        std::memcpy(req->dst, req->src, static_cast<size_t>(req->bytes));
    else if (req->direction == SI_BACKEND_COPY_D2D)
        std::memcpy(req->dst, req->src, static_cast<size_t>(req->bytes));
    else return -2;
    *out = state()->next_fence++;
    state()->card.fence_calls++;
    return 0;
}
inline int poll_fence(si_backend_card_t *, uint64_t, int *out) {
    if (!out) return -1;
    *out = 1;
    return 0;
}
inline int release_fence(si_backend_card_t *, uint64_t) { return 0; }

inline const si_backend_driver_api_t *api() {
    static const si_backend_driver_api_t k = {
        sizeof(si_backend_driver_api_t), SI_BACKEND_DRIVER_ABI_VERSION,
        "fake-driver", 0xFA7Eu,
        &probe, &open_card, &close_card, &mem_info,
        &hbm_alloc, &hbm_free, &host_alloc, &host_free,
        &copy_h2d, &copy_d2h, &copy_d2d, &memset_hbm,
        &stream_create, &stream_destroy, &stream_sync, &stream_wait_event, &device_sync,
        &event_create, &event_destroy, &event_record, &event_wait, &event_query, &event_sync,
        &begin_copy, &poll_fence, &release_fence,
    };
    return &k;
}

} // namespace fake_driver
