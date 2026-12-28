// shallow-infra-memory — MemoryInstance: process-wide single-instance ownership
// root for the HBM / device adapter.
//
// Contract (docs/design/09_MEMORY_CORE_ABI_V0.md):
//   * exactly ONE MemoryInstance exists per process.  It OWNS the single
//     VramManager (the only HBM ledger; constructing a second VramManager
//     throws std::logic_error) and the IMemoryBackend binding;
//   * create() initialises the VramManager with one Arena pool
//     ("device_arena", pool 0) sized by `hbm_budget_bytes` (0 = backend
//     memory_info().free_bytes).  Every VramPagePool, DevicePageTable,
//     SegmentSlotPool, SegmentTable and the NexusDB backend adapter carves
//     its device memory from that pool via one VramManager lease — nothing
//     calls backend->device_alloc directly;
//   * create() fails ALREADY_EXISTS while an instance exists; destroy() fails
//     BUSY while child handles or VramManager leases remain;
//   * child handles are opaque process-stable TOKENS (index+generation) kept
//     in an external registry owned by the instance — a token is NEVER
//     dereferenced, so double-destroy / stale handles are rejected with
//     INVALID_ARGUMENT instead of a heap-use-after-free;
//   * the logical-page authority is the NexusDB vram-engine (Rust C ABI
//     include/nexusdb_vram_engine.h), NOT this library.  MemoryInstance binds
//     only HBM/device resources.
//   * threading: the C ABI instance lifecycle (create/get/destroy/
//     live_handles) is serialized by an internal lifecycle mutex (shared
//     library process-wide; create/destroy/bridge ownership are one critical
//     section, no TOCTOU); the handle registry is internally synchronized;
//     handle payload operations are single-owner (not re-entrant).  Callers
//     must not race an operation on a handle with its destroy; control-plane
//     objects themselves are not thread-safe (single control thread).
#pragma once

#include "backend.hpp"
#include "status.hpp"
#include "vram_manager.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace si::memory {

enum class HandleKind : uint32_t {
    PagePool = 1,
    PageTable = 2,
    SegmentPool = 3,
    SegmentTable = 4,
};

class MemoryInstance {
public:
    static MemoryInstance & global();

    MemoryInstance(const MemoryInstance &) = delete;
    MemoryInstance & operator=(const MemoryInstance &) = delete;

    // Create the process-wide instance and initialise its single VramManager
    // (one "device_arena" pool).  hbm_budget_bytes == 0 -> memory_info.free_bytes.
    MemoryStatus create(IMemoryBackend * backend, size_t hbm_budget_bytes = 0,
                        std::string * err = nullptr);
    // Destroy the instance.  BUSY while live handles or manager leases remain.
    MemoryStatus destroy(std::string * err = nullptr);
    bool created() const;

    IMemoryBackend * backend() const;
    VramManager & manager();
    const VramManager & manager() const;
    size_t hbmBudgetBytes() const;

    // ---- external handle registry (opaque index+generation tokens) --------
    // Returns 0 on failure (out of slots).  The token is not a pointer.
    uint64_t addHandle(void * ptr, HandleKind kind);
    // Borrowed pointer for a live token of the right kind, else nullptr.
    void * lookupHandle(uint64_t handle, HandleKind kind) const;
    // Atomically removes a live token; *out_ptr receives the payload to free.
    bool removeHandle(uint64_t handle, HandleKind kind, void ** out_ptr);
    uint32_t liveHandles() const;

private:
    MemoryInstance();
    ~MemoryInstance();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace si::memory
