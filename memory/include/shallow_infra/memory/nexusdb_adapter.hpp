// shallow-infra-memory — thin device adapter that implements NexusDB
// vram-engine's injectable physical backend vtable (si_vram_backend_ops_t in
// nexusdb_vram_engine.h, the single logical-page/tier/catalog authority).
//
// Division of authority (docs/design/09_MEMORY_CORE_ABI_V0.md):
//   * NexusDB vram-engine (Rust) decides WHICH logical page lives in WHICH
//     tier, which page is evicted/promoted/demoted, leases, COW/savepoints,
//     quotas and the residency catalog.  It calls down through
//     si_vram_backend_ops_t for raw HBM/Host-RAM slot operations only.
//   * This adapter NEVER owns a PageKey, never decides eviction and never
//     calls into NexusDB policy.  It executes:
//       - allocate(HBM): one lease from the single VramManager (pool 0)
//       - allocate(HOST_RAM): backend->host_alloc(bytes, pageable, not pinned)
//       - read_slot/write_slot: synchronous control-plane copies
//       - begin_copy: async HBM<->Host-RAM copy on the copy stream (event
//         created before the copy, recorded after) -> fence id
//       - poll_fence: 1 ready / 0 pending / non-zero failed (fail-closed;
//         NexusDB rolls the pending transition back)
//   * Hot path: control-plane only (token boundaries/prefetch); never per
//     token and never from GPU kernels.
//   * C ABI exception isolation (P0-2): all six si_vram_backend_ops_t
//     callbacks are noexcept at the vtable boundary and catch (...) so no C++
//     exception can unwind into NexusDB (Rust).  allocate/beginCopy provide
//     the strong exception guarantee (failed vector growth rolls back leases/
//     host memory/events; copies are quiesced before rollback).
//   * shutdown() first syncs the copy stream (drains in-flight copies), then
//     destroys owned events and releases HBM/host slots.  Returns false and
//     keeps state intact if stream_sync fails (fail-closed; retry later).
#pragma once

#include "backend.hpp"
#include "backend_driver_api.h"
#include "nexusdb_vram_engine.h"
#include "status.hpp"
#include "vram_manager.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace si::memory {

class VramBackendAdapter {
public:
    VramBackendAdapter() = default;
    ~VramBackendAdapter();
    VramBackendAdapter(const VramBackendAdapter &) = delete;
    VramBackendAdapter & operator=(const VramBackendAdapter &) = delete;

    // `mgr` is the instance-held single VramManager (pool 0 "device_arena");
    // `copy_stream` may be null (default stream).  Does not allocate until
    // the engine calls allocate().
    MemoryStatus init(VramManager * mgr, IMemoryBackend * backend,
                      void * copy_stream, std::string * err);
    // Driver-contract path: validates the pure-C backend driver table, wraps
    // it with DriverMemoryBackend (no vendor headers) and then runs the same
    // HBM/Host-RAM adapter state machine.  `card` stays caller-owned.
    MemoryStatus init(VramManager * mgr, const si_backend_driver_api_t * driver,
                      si_backend_card_t * card, void * copy_stream,
                      std::string * err);
    // Drain copy stream, destroy owned events, release all slots.  Returns
    // false without freeing if the copy stream could not be quiesced.
    bool shutdown();
    bool initialized() const { return backend_ != nullptr && mgr_ != nullptr; }

    // The pure-C vtable to embed in si_vram_config_t.backend for
    // si_vram_engine_create().  Pointer stays valid until shutdown().
    const si_vram_backend_ops_t * ops() const { return &ops_; }

    // Register a caller-owned compute fence as already complete (the caller
    // synchronised its stream) or backed by a backend event handle.  Unknown
    // fence ids passed to poll_fence fail closed (non-zero).
    // noexcept: registration failure (validation / allocation failure) is
    // reported via the return value and fails closed at poll_fence().
    bool markFenceReady(uint64_t fence) noexcept;
    bool trackFence(uint64_t fence, void * backend_event) noexcept;

    // ---- C vtable implementation (callable directly in tests) ------------
    int allocate(uint32_t tier, uint64_t bytes, uint32_t * out_slot);
    int deallocate(uint32_t tier, uint32_t slot);
    int readSlot(uint32_t tier, uint32_t slot, void * dst, uint64_t bytes);
    int writeSlot(uint32_t tier, uint32_t slot, const void * src, uint64_t bytes);
    int beginCopy(const si_vram_copy_req_t * req, uint64_t * out_fence);
    int pollFence(uint64_t fence, uint32_t * out_ready);

    uint32_t liveSlots() const;
    uint64_t liveBytes() const { return live_bytes_; }
    uint64_t copyCalls() const { return copy_calls_; }
    uint64_t copyErrors() const { return copy_errors_; }
    uint64_t fenceErrors() const { return fence_errors_; }
    uint64_t callbackExceptions() const { return callback_exceptions_; }

private:
    struct Slot {
        uint32_t tier = 0;
        uint64_t bytes = 0;
        uint64_t lease_id = 0;  // HBM: VramManager lease; Host: 0
        void * ptr = nullptr;
        bool live = false;
        bool tainted = false;  // untracked/unquiesced copy (fail-closed)
    };
    struct PendingCopy {
        uint64_t fence = 0;
        void * event = nullptr;  // nullptr => marked ready directly
        uint32_t src_tier = 0;
        uint32_t src_slot = 0;
        uint32_t dst_tier = 0;
        uint32_t dst_slot = 0;
    };
    struct FenceEvent {
        uint64_t fence = 0;
        void * event = nullptr;
    };

    static int cbAllocate(void * ud, uint32_t tier, uint64_t bytes, uint32_t * out_slot);
    static int cbDeallocate(void * ud, uint32_t tier, uint32_t slot);
    static int cbReadSlot(void * ud, uint32_t tier, uint32_t slot, void * dst, uint64_t bytes);
    static int cbWriteSlot(void * ud, uint32_t tier, uint32_t slot, const void * src, uint64_t bytes);
    static int cbBeginCopy(void * ud, const si_vram_copy_req_t * req, uint64_t * out_fence);
    static int cbPollFence(void * ud, uint64_t fence, uint32_t * out_ready);

    Slot * slotAt(uint32_t tier, uint32_t slot);
    bool slotReferencedByPendingCopy(uint32_t tier, uint32_t slot) const;
    void noteCallbackException() noexcept { ++callback_exceptions_; }
    bool quiesceStream() noexcept;

    VramManager * mgr_ = nullptr;
    IMemoryBackend * backend_ = nullptr;
    std::unique_ptr<IMemoryBackend> owned_backend_;
    void * copy_stream_ = nullptr;
    std::vector<Slot> slots_;
    std::vector<PendingCopy> pending_;
    std::vector<FenceEvent> trackers_;  // caller-registered external fences
    uint64_t next_fence_ = 1;
    uint64_t live_bytes_ = 0;
    uint64_t copy_calls_ = 0;
    uint64_t copy_errors_ = 0;
    uint64_t fence_errors_ = 0;
    uint64_t callback_exceptions_ = 0;
    si_vram_backend_ops_t ops_{};
};

}  // namespace si::memory
