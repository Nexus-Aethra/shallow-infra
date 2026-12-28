// shallow-infra-memory — structured status codes shared by the C++ API and
// the C ABI (values are frozen and identical to si_memory_status_t in abi.h;
// tests static_assert both sides).
#pragma once

#include <cstdint>

namespace si::memory {

enum class MemoryStatus : int32_t {
    Ok = 0,
    InvalidArgument = 1,
    UnsupportedVersion = 2,
    AlreadyExists = 3,
    NoInstance = 4,
    NotInitialized = 5,
    AllocFailed = 6,
    BadState = 7,
    NotReady = 8,
    StaleGeneration = 9,
    NotFound = 10,
    OutOfRange = 11,
    Busy = 12,
    Internal = 13,
};

inline const char * memoryStatusName(MemoryStatus s) {
    switch (s) {
        case MemoryStatus::Ok: return "OK";
        case MemoryStatus::InvalidArgument: return "INVALID_ARGUMENT";
        case MemoryStatus::UnsupportedVersion: return "UNSUPPORTED_VERSION";
        case MemoryStatus::AlreadyExists: return "ALREADY_EXISTS";
        case MemoryStatus::NoInstance: return "NO_INSTANCE";
        case MemoryStatus::NotInitialized: return "NOT_INITIALIZED";
        case MemoryStatus::AllocFailed: return "ALLOC_FAILED";
        case MemoryStatus::BadState: return "BAD_STATE";
        case MemoryStatus::NotReady: return "NOT_READY";
        case MemoryStatus::StaleGeneration: return "STALE_GENERATION";
        case MemoryStatus::NotFound: return "NOT_FOUND";
        case MemoryStatus::OutOfRange: return "OUT_OF_RANGE";
        case MemoryStatus::Busy: return "BUSY";
        case MemoryStatus::Internal: return "INTERNAL";
        default: return "UNKNOWN";
    }
}

}  // namespace si::memory
