// shallow-infra-memory — MemoryInstance: process-wide single-instance
// ownership contract for the memory core.
//
// Contract (docs/design/09_MEMORY_CORE_ABI_V0.md §4):
//   * exactly ONE MemoryInstance exists per process; it owns the HBM/device
//     adapter binding (IMemoryBackend), an optional logical-page authority
//     boundary (IPageBackingStore / ITierStore implemented OUTSIDE this
//     library — by NexusDB vram-engine for logical pages/RAM tier and by the
//     NexusDB storage adapter for the cold tier), and child-handle accounting;
//   * single logical-page authority: NexusDB vram-engine owns the unified
//     virtual page table / leases / COW / eviction policy.  The legacy
//     VramManager exposed by manager() is kept ONLY for source compatibility
//     with the existing engine/tests while the ABI v0 path migrates; it is
//     NOT a second authority and new code must not create leases in it;
//   * create() fails while an instance exists (the existing instance is
//     untouched); destroy() fails while child handles (C ABI page pools,
//     page tables, segment pools/tables, or any C++ handle registered via
//     addHandle()) remain alive;
//   * handles are owned by the instance; every handle has exactly one
//     destroy call mirroring its create call (no refcounted copies);
//   * the hot-path device pointers (VramPagePool::deviceBase/pagePtr,
//     DevicePageTable::activeTable, device generation table) stay direct
//     device pointers and never call back into the instance, the tier store
//     or the backing store per token.
#pragma once

#include "page_backing_store.hpp"
#include "vram_manager.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace si::memory {

class MemoryInstance {
public:
    static MemoryInstance & global();

    MemoryInstance(const MemoryInstance &) = delete;
    MemoryInstance & operator=(const MemoryInstance &) = delete;

    // Create the process-wide instance.  Fails with "instance already exists"
    // if one is alive.  `backing` is optional and borrowed (caller owns it).
    bool create(IMemoryBackend * backend, IPageBackingStore * backing = nullptr,
                std::string * err = nullptr);
    // Destroy the instance.  Fails while live handles remain (BUSY).
    bool destroy(std::string * err = nullptr);
    bool created() const { return created_.load(); }

    IMemoryBackend * backend() const { return backend_; }
    IPageBackingStore * backingStore() const { return backing_; }
    VramManager & manager() { return manager_; }
    const VramManager & manager() const { return manager_; }

    // Child handle accounting for the C ABI (and any C++ owner that wants
    // the same destroy guard).
    void addHandle() { handles_.fetch_add(1); }
    void removeHandle() { handles_.fetch_sub(1); }
    uint32_t liveHandles() const { return handles_.load(); }

private:
    MemoryInstance() = default;
    ~MemoryInstance() = default;

    std::atomic<bool> created_{false};
    IMemoryBackend * backend_ = nullptr;
    IPageBackingStore * backing_ = nullptr;
    VramManager manager_;
    std::atomic<uint32_t> handles_{0};
};

}  // namespace si::memory