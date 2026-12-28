// Model/backend-agnostic IMemoryBackend wrapper over the pure-C backend driver
// contract (backend_driver_api.h).  Header-only so engine/memory runtime can
// consume the contract without any vendor headers or extra exported C++ ABI.
#pragma once

#include "backend.hpp"
#include "backend_driver_api.h"

#include <cstdint>

namespace si::memory {

class DriverMemoryBackend final : public IMemoryBackend {
public:
    DriverMemoryBackend(const si_backend_driver_api_t * api,
                        si_backend_card_t * card)
        : api_(api), card_(card) {}

    const char * name() const override {
        return api_ && api_->driver_name ? api_->driver_name : "backend-driver";
    }

    void * device_alloc(size_t bytes) override {
        if (!api_ || !api_->hbm_alloc) return nullptr;
        return api_->hbm_alloc(card_, static_cast<uint64_t>(bytes), 256);
    }
    bool device_free(void * ptr, size_t bytes) override {
        if (!api_ || !api_->hbm_free) return false;
        return api_->hbm_free(card_, ptr, static_cast<uint64_t>(bytes)) == 0;
    }
    bool memory_info(MemoryInfo * out) override {
        if (!api_ || !api_->mem_info || !out) return false;
        si_backend_mem_info_t info{};
        if (api_->mem_info(card_, &info) != 0) return false;
        out->total_bytes = static_cast<size_t>(info.total_bytes);
        out->free_bytes = static_cast<size_t>(info.free_bytes);
        return true;
    }

    void * host_alloc(size_t bytes, bool pinned) override {
        if (!api_ || !api_->host_alloc) return nullptr;
        return api_->host_alloc(card_, static_cast<uint64_t>(bytes), 256,
                                pinned ? 1 : 0);
    }
    bool host_free(void * ptr, size_t bytes) override {
        if (!api_ || !api_->host_free) return false;
        return api_->host_free(card_, ptr, static_cast<uint64_t>(bytes)) == 0;
    }

    bool h2d(void * dst_dev, const void * src_host, size_t bytes,
             void * stream) override {
        if (!api_ || !api_->copy_h2d) return false;
        return api_->copy_h2d(card_, dst_dev, src_host,
                              static_cast<uint64_t>(bytes), stream) == 0;
    }
    bool d2h(void * dst_host, const void * src_dev, size_t bytes,
             void * stream) override {
        if (!api_ || !api_->copy_d2h) return false;
        return api_->copy_d2h(card_, dst_host, src_dev,
                              static_cast<uint64_t>(bytes), stream) == 0;
    }
    bool d2d(void * dst_dev, const void * src_dev, size_t bytes,
             void * stream) override {
        if (!api_ || !api_->copy_d2d) return false;
        return api_->copy_d2d(card_, dst_dev, src_dev,
                              static_cast<uint64_t>(bytes), stream) == 0;
    }
    bool memset_device(void * dst_dev, int value, size_t bytes,
                       void * stream) override {
        if (!api_ || !api_->memset_hbm) return false;
        return api_->memset_hbm(card_, dst_dev, static_cast<uint32_t>(value),
                                static_cast<uint64_t>(bytes), stream) == 0;
    }

    void * stream_create(bool non_blocking) override {
        if (!api_ || !api_->stream_create) return nullptr;
        void * s = nullptr;
        return api_->stream_create(card_, non_blocking ? 1 : 0, &s) == 0 ? s : nullptr;
    }
    bool stream_destroy(void * stream) override {
        return api_ && api_->stream_destroy &&
               api_->stream_destroy(card_, stream) == 0;
    }
    bool stream_sync(void * stream) override {
        return api_ && api_->stream_sync &&
               api_->stream_sync(card_, stream) == 0;
    }
    bool stream_wait_event(void * stream, void * event) override {
        return api_ && api_->stream_wait_event &&
               api_->stream_wait_event(card_, stream, event) == 0;
    }
    bool device_sync() override {
        return api_ && api_->device_sync && api_->device_sync(card_) == 0;
    }

    void * event_create(bool blocking_sync) override {
        if (!api_ || !api_->event_create) return nullptr;
        void * e = nullptr;
        return api_->event_create(card_, blocking_sync ? 1 : 0, &e) == 0 ? e : nullptr;
    }
    bool event_destroy(void * event) override {
        return api_ && api_->event_destroy &&
               api_->event_destroy(card_, event) == 0;
    }
    bool event_record(void * event, void * stream) override {
        return api_ && api_->event_record &&
               api_->event_record(card_, event, stream) == 0;
    }
    bool event_wait(void * event, void * stream) override {
        return api_ && api_->event_wait &&
               api_->event_wait(card_, event, stream) == 0;
    }
    int event_query(void * event) override {
        if (!api_ || !api_->event_query) return -1;
        int ready = 0;
        int rc = api_->event_query(card_, event, &ready);
        return rc == 0 ? (ready ? 1 : 0) : rc;
    }
    bool event_sync(void * event) override {
        return api_ && api_->event_sync && api_->event_sync(card_, event) == 0;
    }

private:
    const si_backend_driver_api_t * api_ = nullptr;
    si_backend_card_t * card_ = nullptr;
};

}  // namespace si::memory
