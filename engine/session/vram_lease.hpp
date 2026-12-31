// Shallow Infra W4 — VramLeaseBroker: the single seam between W4 policy
// modules (PageManager / ExpertCache / SessionManager) and the standalone
// shallow-infra-memory library (si::memory::VramManager ledger) plus the
// ICopyBackend event/copy surface.
//
// Two modes:
//   * VRAM mode (VramManager* non-null and initialized): every device buffer
//     is a lease from a named pool pre-allocated by VramManager::init().
//     FixedSlot pools are leased per slot (alloc_slot); small control buffers
//     and tentative shadows use the w4_control / w4_mtp_tentative Arenas.
//     Release goes through release_after(fence) and is reaped at explicit
//     boundaries via poll().
//   * Mock mode (VramManager* == nullptr or uninitialized): allocation falls
//     back to ICopyBackend (host memory for the CPU mock backend).  All CPU
//     unit tests run in this mode and never construct a VramManager.
//
// The broker is a lightweight non-owning wrapper: the EngineRuntime owns the
// VramManager instance and the ICopyBackend shared_ptr outlive the modules.
#pragma once

#include "shallow_infra/memory/vram_manager.hpp"
#include "session/kv_page_store.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace si {

namespace mem = ::si::memory;

class VramLeaseBroker {
public:
    VramLeaseBroker(mem::VramManager * mgr, ICopyBackend * backend);

    bool vram() const { return mgr_ != nullptr && mgr_->initialized(); }
    mem::VramManager * manager() const { return mgr_; }
    ICopyBackend * backend() const { return be_; }

    // --- FixedSlot pools ---------------------------------------------------
    // Base pointer of a pre-allocated FixedSlot pool (VRAM).  Returns nullptr
    // in mock mode; modules then allocate their own slab via allocMockSlab().
    void * slotPoolBase(const std::string & pool_name) const;
    int poolIndex(const std::string & pool_name) const;

    // Allocate one fixed slot.  hint >= 0 pins the manager slot index (used
    // when module slot ids are stable), -1 takes the first free slot.
    // Returns the device pointer (== pool_base + slot*slot_bytes) or nullptr.
    void * acquireSlot(const std::string & pool_name, mem::Owner owner,
                       uint32_t session_id, int32_t hint, uint64_t * lease_id,
                       uint32_t layer = 0, int32_t block_id = -1,
                       int32_t expert_id = -1);

    // Release a slot lease after fence_event (0 = already synchronized).
    void releaseSlot(uint64_t lease_id, uint64_t fence_event = 0);

    // --- Arena / slab allocations -----------------------------------------
    // VRAM: alloc_in_pool on the named Arena with the correct Purpose tag
    // (SpeculativeState for MTP shadows, Custom for control metadata).
    // Mock: ICopyBackend::alloc.
    void * allocArena(const std::string & pool_name, mem::Owner owner,
                      uint32_t session_id, size_t bytes, uint64_t * lease_id,
                      mem::Purpose purpose = mem::Purpose::Custom);
    void freeArena(void * ptr, size_t bytes, uint64_t lease_id,
                   uint64_t fence_event = 0);

    // Mock-mode whole-slab allocation (FixedSlot pools in mock tests).
    void * allocMockSlab(size_t bytes);
    void freeMockSlab(void * ptr, size_t bytes);

    // --- Residency / migration passthroughs --------------------------------
    void tag(uint64_t lease_id, uint32_t layer, int32_t block_id, int32_t expert_id);
    bool markDirty(uint64_t lease_id, bool dirty = true);
    bool beginLoad(uint64_t lease_id, uint64_t dma_event);
    bool beginSpill(uint64_t lease_id, uint64_t dma_event);
    bool activate(uint64_t lease_id);
    bool deactivate(uint64_t lease_id);
    bool pin(uint64_t lease_id);
    bool unpin(uint64_t lease_id);
    uint64_t commitSpeculative(uint64_t lease_id);
    bool rollbackSpeculative(uint64_t lease_id, uint64_t fence_event);
    mem::ResidencyState residency(uint64_t lease_id) const;

    // Boundary poll: complete migration tickets and reap fence-ready retired
    // leases using the copy backend's event readiness.  Returns total work
    // items completed/reaped.
    size_t poll();

    // Targeted boundary completion for one lease: completes its pending
    // LOADING/SPILLING ticket if the bound copy-stream event is ready.  Avoids
    // the full ledger scan of poll() on per-slot completion paths.
    bool pollLease(uint64_t lease_id);

    // True when the lease has been fully reaped (lease_info gone).
    bool leaseReaped(uint64_t lease_id) const;

private:
    mem::VramManager * mgr_;
    ICopyBackend * be_;
};

} // namespace si
