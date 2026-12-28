// Internal helpers shared by the C ABI implementation files (not installed).
#pragma once

#include "shallow_infra/memory/abi.h"
#include "shallow_infra/memory/c_api.h"
#include "shallow_infra/memory/instance.hpp"

#include <cstdint>
#include <new>

namespace si::memory::capi {

inline si_memory_instance_t * instanceToken() {
    return reinterpret_cast<si_memory_instance_t *>(&MemoryInstance::global());
}

inline bool instanceAlive(si_memory_instance_t * inst) {
    return inst == instanceToken() && MemoryInstance::global().created();
}

inline MemoryInstance * currentInstance() {
    MemoryInstance & inst = MemoryInstance::global();
    return inst.created() ? &inst : nullptr;
}

// Validates an input struct header: non-null, major ABI match, minimum size.
inline bool headerValid(const si_memory_struct_header_t * h, uint32_t min_size,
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

inline si_memory_status_t toStatus(MemoryStatus st) {
    return static_cast<si_memory_status_t>(static_cast<int32_t>(st));
}

inline uint64_t tokenOf(const void * handle) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(handle));
}

inline void * handlePtr(uint64_t token) {
    return reinterpret_cast<void *>(static_cast<uintptr_t>(token));
}

template <typename T>
T * lookup(si_memory_instance_t * instance, const void * handle, HandleKind kind) {
    if (!instanceAlive(instance) || handle == nullptr) return nullptr;
    void * p = MemoryInstance::global().lookupHandle(tokenOf(handle), kind);
    return static_cast<T *>(p);
}

}  // namespace si::memory::capi

// Every extern "C" body runs inside try/catch: no C++ exception may cross the
// C ABI boundary.
#define SI_MEMORY_CAPI_TRY try {
#define SI_MEMORY_CAPI_CATCH_STATUS                              \
    }                                                            \
    catch (const std::bad_alloc &) {                             \
        return SI_MEMORY_ERR_ALLOC_FAILED;                       \
    }                                                            \
    catch (...) {                                                \
        return SI_MEMORY_ERR_INTERNAL;                           \
    }
#define SI_MEMORY_CAPI_CATCH_RET(default_value)                  \
    }                                                            \
    catch (...) {                                                \
        return (default_value);                                  \
    }
