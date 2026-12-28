// CBackend implementation — see include/shallow_infra/memory/c_backend.hpp.
#include "shallow_infra/memory/c_backend.hpp"

#include <limits>

namespace si::memory {

bool cBackendOpsValid(const si_memory_backend_ops_t * ops) {
    if (!ops) return false;
    if ((ops->header.abi_version >> 16) != SI_MEMORY_ABI_MAJOR) return false;
    if (ops->header.struct_size < sizeof(si_memory_backend_ops_t)) return false;
    return ops->device_alloc && ops->device_free && ops->memory_info &&
           ops->host_alloc && ops->host_free && ops->h2d && ops->d2h &&
           ops->d2d && ops->memset_device && ops->stream_create &&
           ops->stream_destroy && ops->stream_sync && ops->stream_wait_event &&
           ops->device_sync && ops->event_create && ops->event_destroy &&
           ops->event_record && ops->event_wait && ops->event_query &&
           ops->event_sync;
}

const char * CBackend::name() const {
    if (ops_.name) {
        const char * n = ops_.name(ops_.user_data);
        if (n) return n;
    }
    return "c-backend";
}

void * CBackend::device_alloc(size_t bytes) {
    return ops_.device_alloc(ops_.user_data, static_cast<uint64_t>(bytes));
}

bool CBackend::device_free(void * ptr, size_t bytes) {
    return ops_.device_free(ops_.user_data, ptr, static_cast<uint64_t>(bytes)) == 0;
}

bool CBackend::memory_info(MemoryInfo * out) {
    if (!out) return false;
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
    if (ops_.memory_info(ops_.user_data, &free_bytes, &total_bytes) != 0) return false;
    const uint64_t max = std::numeric_limits<size_t>::max();
    out->free_bytes = static_cast<size_t>(free_bytes > max ? max : free_bytes);
    out->total_bytes = static_cast<size_t>(total_bytes > max ? max : total_bytes);
    return true;
}

void * CBackend::host_alloc(size_t bytes, bool pinned) {
    return ops_.host_alloc(ops_.user_data, static_cast<uint64_t>(bytes), pinned ? 1u : 0u);
}

bool CBackend::host_free(void * ptr, size_t bytes) {
    return ops_.host_free(ops_.user_data, ptr, static_cast<uint64_t>(bytes)) == 0;
}

bool CBackend::h2d(void * dst_dev, const void * src_host, size_t bytes, void * stream) {
    return ops_.h2d(ops_.user_data, dst_dev, src_host, static_cast<uint64_t>(bytes), stream) == 0;
}

bool CBackend::d2h(void * dst_host, const void * src_dev, size_t bytes, void * stream) {
    return ops_.d2h(ops_.user_data, dst_host, src_dev, static_cast<uint64_t>(bytes), stream) == 0;
}

bool CBackend::d2d(void * dst_dev, const void * src_dev, size_t bytes, void * stream) {
    return ops_.d2d(ops_.user_data, dst_dev, src_dev, static_cast<uint64_t>(bytes), stream) == 0;
}

bool CBackend::memset_device(void * dst_dev, int value, size_t bytes, void * stream) {
    return ops_.memset_device(ops_.user_data, dst_dev, value,
                              static_cast<uint64_t>(bytes), stream) == 0;
}

void * CBackend::stream_create(bool non_blocking) {
    return ops_.stream_create(ops_.user_data, non_blocking ? 1u : 0u);
}

bool CBackend::stream_destroy(void * stream) {
    return ops_.stream_destroy(ops_.user_data, stream) == 0;
}

bool CBackend::stream_sync(void * stream) {
    return ops_.stream_sync(ops_.user_data, stream) == 0;
}

bool CBackend::stream_wait_event(void * stream, void * event) {
    return ops_.stream_wait_event(ops_.user_data, stream, event) == 0;
}

bool CBackend::device_sync() {
    return ops_.device_sync(ops_.user_data) == 0;
}

void * CBackend::event_create(bool blocking_sync) {
    return ops_.event_create(ops_.user_data, blocking_sync ? 1u : 0u);
}

bool CBackend::event_destroy(void * event) {
    return ops_.event_destroy(ops_.user_data, event) == 0;
}

bool CBackend::event_record(void * event, void * stream) {
    return ops_.event_record(ops_.user_data, event, stream) == 0;
}

bool CBackend::event_wait(void * event, void * stream) {
    return ops_.event_wait(ops_.user_data, event, stream) == 0;
}

int CBackend::event_query(void * event) {
    return ops_.event_query(ops_.user_data, event);
}

bool CBackend::event_sync(void * event) {
    return ops_.event_sync(ops_.user_data, event) == 0;
}

}  // namespace si::memory
