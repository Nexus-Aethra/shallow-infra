// C ABI v0 — version helpers + single-instance ownership functions.
#include "shallow_infra/memory/abi.h"
#include "shallow_infra/memory/c_api.h"

#include "shallow_infra/memory/instance.hpp"
#include "shallow_infra/memory/page_backing_store.hpp"

#include <string>

namespace {

using si::memory::MemoryInstance;

si_memory_instance_t * instanceHandle() {
    return reinterpret_cast<si_memory_instance_t *>(&MemoryInstance::global());
}

bool headerValid(const si_memory_struct_header_t * h, uint32_t min_size,
                 si_memory_status_t * out) {
    if (!h) {
        *out = SI_MEMORY_ERR_INVALID_ARGUMENT;
        return false;
    }
    if ((h->abi_version >> 16) != SI_MEMORY_ABI_MAJOR) {
        *out = SI_MEMORY_ERR_UNSUPPORTED_VERSION;
        return false;
    }
    if (h->struct_size < min_size) {
        *out = SI_MEMORY_ERR_INVALID_ARGUMENT;
        return false;
    }
    return true;
}

bool instanceAlive(si_memory_instance_t * inst) {
    return inst == instanceHandle() && MemoryInstance::global().created();
}

}  // namespace

extern "C" {

SI_MEMORY_API uint32_t si_memory_abi_version(void) {
    return SI_MEMORY_ABI_VERSION;
}

SI_MEMORY_API const char * si_memory_abi_version_string(void) {
    return SI_MEMORY_ABI_VERSION_STRING;
}

SI_MEMORY_API const char * si_memory_library_version(void) {
    return "0.0.0-abi0";
}

SI_MEMORY_API const char * si_memory_status_string(si_memory_status_t status) {
    switch (status) {
        case SI_MEMORY_OK: return "OK";
        case SI_MEMORY_ERR_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
        case SI_MEMORY_ERR_UNSUPPORTED_VERSION: return "UNSUPPORTED_VERSION";
        case SI_MEMORY_ERR_ALREADY_EXISTS: return "ALREADY_EXISTS";
        case SI_MEMORY_ERR_NO_INSTANCE: return "NO_INSTANCE";
        case SI_MEMORY_ERR_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case SI_MEMORY_ERR_ALLOC_FAILED: return "ALLOC_FAILED";
        case SI_MEMORY_ERR_BAD_STATE: return "BAD_STATE";
        case SI_MEMORY_ERR_NOT_READY: return "NOT_READY";
        case SI_MEMORY_ERR_STALE_GENERATION: return "STALE_GENERATION";
        case SI_MEMORY_ERR_NOT_FOUND: return "NOT_FOUND";
        case SI_MEMORY_ERR_OUT_OF_RANGE: return "OUT_OF_RANGE";
        case SI_MEMORY_ERR_BUSY: return "BUSY";
        default: return "UNKNOWN";
    }
}

SI_MEMORY_API void si_memory_fill_header(si_memory_struct_header_t * header,
                                         uint32_t struct_size) {
    if (!header) return;
    header->struct_size = struct_size;
    header->abi_version = SI_MEMORY_ABI_VERSION;
}

SI_MEMORY_API si_memory_status_t
si_memory_instance_create(const si_memory_instance_desc_t * desc,
                          si_memory_instance_t ** out_instance) {
    if (!desc || !out_instance) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!headerValid(&desc->header, sizeof(si_memory_instance_desc_t), &st))
        return st;
    if (!desc->backend) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    MemoryInstance & inst = MemoryInstance::global();
    if (inst.created()) return SI_MEMORY_ERR_ALREADY_EXISTS;
    std::string err;
    auto * backend = static_cast<si::memory::IMemoryBackend *>(desc->backend);
    auto * backing =
        static_cast<si::memory::IPageBackingStore *>(desc->page_backing_store);
    if (backing && backing->apiVersion() != si::memory::kPageBackingStoreApiVersion)
        return SI_MEMORY_ERR_UNSUPPORTED_VERSION;
    if (!inst.create(backend, backing, &err)) {
        if (err.find("already exists") != std::string::npos)
            return SI_MEMORY_ERR_ALREADY_EXISTS;
        if (err.find("unsupported") != std::string::npos)
            return SI_MEMORY_ERR_UNSUPPORTED_VERSION;
        return SI_MEMORY_ERR_INVALID_ARGUMENT;
    }
    *out_instance = instanceHandle();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t
si_memory_instance_get(si_memory_instance_t ** out_instance) {
    if (!out_instance) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!MemoryInstance::global().created()) {
        *out_instance = nullptr;
        return SI_MEMORY_ERR_NO_INSTANCE;
    }
    *out_instance = instanceHandle();
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t
si_memory_instance_destroy(si_memory_instance_t * instance) {
    if (!instance) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!MemoryInstance::global().created()) return SI_MEMORY_ERR_NO_INSTANCE;
    if (instance != instanceHandle()) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (MemoryInstance::global().liveHandles() != 0) return SI_MEMORY_ERR_BUSY;
    std::string err;
    if (!MemoryInstance::global().destroy(&err)) {
        if (err.find("live handles") != std::string::npos)
            return SI_MEMORY_ERR_BUSY;
        return SI_MEMORY_ERR_NO_INSTANCE;
    }
    return SI_MEMORY_OK;
}

SI_MEMORY_API si_memory_status_t
si_memory_instance_live_handles(si_memory_instance_t * instance,
                                uint32_t * out_count) {
    if (!instance || !out_count) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (!instanceAlive(instance)) return SI_MEMORY_ERR_NO_INSTANCE;
    *out_count = MemoryInstance::global().liveHandles();
    return SI_MEMORY_OK;
}

}  // extern "C"