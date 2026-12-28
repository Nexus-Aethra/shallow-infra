// C ABI v0 — version helpers + single-instance ownership functions.
#include "c_api_internal.hpp"

#include "shallow_infra/memory/c_backend.hpp"

#include <memory>
#include <mutex>
#include <string>

namespace {

using si::memory::CBackend;
using si::memory::MemoryInstance;
using si::memory::MemoryStatus;
using si::memory::cBackendOpsValid;

std::mutex g_cbackend_mu;
// Owns the CBackend bridge created by si_memory_instance_create so the
// borrowed IMemoryBackend* stored in MemoryInstance stays alive.
std::unique_ptr<CBackend> g_c_backend;

}  // namespace

extern "C" {

SI_MEMORY_API uint32_t si_memory_abi_version(void) {
    return SI_MEMORY_ABI_VERSION;
}

SI_MEMORY_API const char * si_memory_abi_version_string(void) {
    return SI_MEMORY_ABI_VERSION_STRING;
}

SI_MEMORY_API const char * si_memory_library_version(void) {
    return "0.1.0-abi0";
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
        case SI_MEMORY_ERR_INTERNAL: return "INTERNAL";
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
    SI_MEMORY_CAPI_TRY
    if (!out_instance) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    *out_instance = nullptr;
    if (!desc) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    si_memory_status_t st = SI_MEMORY_OK;
    if (!si::memory::capi::headerValid(&desc->header,
                                       sizeof(si_memory_instance_desc_t), &st))
        return st;
    if (!cBackendOpsValid(desc->backend_ops)) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    if (desc->hbm_budget_bytes > static_cast<uint64_t>(SIZE_MAX) ||
        (desc->hbm_budget_bytes != 0 && desc->hbm_budget_bytes < 1024))
        return SI_MEMORY_ERR_INVALID_ARGUMENT;

    // P1-1: hold the SAME lifecycle mutex across the created() check,
    // MemoryInstance::create() and g_c_backend assignment so destroy() cannot
    // reset a freshly-created bridge (no TOCTOU).
    std::lock_guard<std::mutex> lock(g_cbackend_mu);
    MemoryInstance & inst = MemoryInstance::global();
    if (inst.created()) return SI_MEMORY_ERR_ALREADY_EXISTS;

    std::unique_ptr<CBackend> bridge(new CBackend(*desc->backend_ops));
    std::string err;
    const MemoryStatus cst = inst.create(bridge.get(),
                                         static_cast<size_t>(desc->hbm_budget_bytes),
                                         &err);
    if (cst != MemoryStatus::Ok) return si::memory::capi::toStatus(cst);
    g_c_backend = std::move(bridge);
    *out_instance = si::memory::capi::instanceToken();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t
si_memory_instance_get(si_memory_instance_t ** out_instance) {
    SI_MEMORY_CAPI_TRY
    if (!out_instance) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_cbackend_mu);
    if (!MemoryInstance::global().created()) {
        *out_instance = nullptr;
        return SI_MEMORY_ERR_NO_INSTANCE;
    }
    *out_instance = si::memory::capi::instanceToken();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t
si_memory_instance_destroy(si_memory_instance_t * instance) {
    SI_MEMORY_CAPI_TRY
    if (!instance) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    // P1-1: keep the lifecycle mutex across instanceAlive + destroy + reset
    // so a concurrent create() in another thread can never have its brand-new
    // CBackend destroyed by this thread; the bridge is only reset after the
    // instance really transitioned to destroyed under the same lock.
    std::lock_guard<std::mutex> lock(g_cbackend_mu);
    if (!si::memory::capi::instanceAlive(instance)) {
        return MemoryInstance::global().created()
                   ? SI_MEMORY_ERR_INVALID_ARGUMENT
                   : SI_MEMORY_ERR_NO_INSTANCE;
    }
    std::string err;
    const MemoryStatus st = MemoryInstance::global().destroy(&err);
    if (st == MemoryStatus::Ok) g_c_backend.reset();
    return si::memory::capi::toStatus(st);
    SI_MEMORY_CAPI_CATCH_STATUS
}

SI_MEMORY_API si_memory_status_t
si_memory_instance_live_handles(si_memory_instance_t * instance,
                                uint32_t * out_count) {
    SI_MEMORY_CAPI_TRY
    if (!instance || !out_count) return SI_MEMORY_ERR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_cbackend_mu);
    if (!si::memory::capi::instanceAlive(instance)) {
        // P2-4: consistent error code: bad token while instance exists ->
        // INVALID_ARGUMENT (same as every other API); no instance -> NO_INSTANCE.
        return MemoryInstance::global().created()
                   ? SI_MEMORY_ERR_INVALID_ARGUMENT
                   : SI_MEMORY_ERR_NO_INSTANCE;
    }
    *out_count = MemoryInstance::global().liveHandles();
    return SI_MEMORY_OK;
    SI_MEMORY_CAPI_CATCH_STATUS
}

}  // extern "C"
