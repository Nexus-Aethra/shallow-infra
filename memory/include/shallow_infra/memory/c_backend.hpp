// shallow-infra-memory — C++ adapter that turns the pure-C backend function
// table (si_memory_backend_ops_t, abi.h) into an IMemoryBackend.
//
// This is an implementation detail of the C ABI: C callers never see a C++
// object; the ops table + user_data cross the boundary as plain C.
#pragma once

#include "abi.h"
#include "backend.hpp"

#include <cstdint>

namespace si::memory {

// Validates the pure-C backend ops table (ABI major, struct_size, callbacks).
bool cBackendOpsValid(const si_memory_backend_ops_t * ops);

class CBackend final : public IMemoryBackend {
public:
    // `ops` is copied by value; user_data stays borrowed.
    explicit CBackend(const si_memory_backend_ops_t & ops) : ops_(ops) {}

    const char * name() const override;

    void * device_alloc(size_t bytes) override;
    bool device_free(void * ptr, size_t bytes) override;
    bool memory_info(MemoryInfo * out) override;

    void * host_alloc(size_t bytes, bool pinned) override;
    bool host_free(void * ptr, size_t bytes) override;

    bool h2d(void * dst_dev, const void * src_host, size_t bytes, void * stream) override;
    bool d2h(void * dst_host, const void * src_dev, size_t bytes, void * stream) override;
    bool d2d(void * dst_dev, const void * src_dev, size_t bytes, void * stream) override;
    bool memset_device(void * dst_dev, int value, size_t bytes, void * stream) override;

    void * stream_create(bool non_blocking) override;
    bool stream_destroy(void * stream) override;
    bool stream_sync(void * stream) override;
    bool stream_wait_event(void * stream, void * event) override;
    bool device_sync() override;

    void * event_create(bool blocking_sync) override;
    bool event_destroy(void * event) override;
    bool event_record(void * event, void * stream) override;
    bool event_wait(void * event, void * stream) override;
    int event_query(void * event) override;
    bool event_sync(void * event) override;

private:
    si_memory_backend_ops_t ops_;
};

}  // namespace si::memory
