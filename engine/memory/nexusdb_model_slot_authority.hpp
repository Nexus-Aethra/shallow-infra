// NexusDbModelSlotAuthority — concrete IModelSlotMemoryAuthority backed by
// NexusDB vram_engine catalog + the single VramManager owned by
// ModelMemoryService (which in turn uses the backend driver contract).
//
// Responsibilities:
//   * init: load libnexusdb.so (NEXUSDB_LIB), create si_vram_engine with the
//     VramBackendAdapter ops (driver -> memory -> NexusDB);
//   * reserve: allocate HBM leases for non-expert regions and expert segment
//     arenas/generation tables, register catalog objects
//     (MODEL_PARAM_RESIDENT / EXPERT_PARAM / RUNTIME_STATE) under a slot
//     object-id namespace; state layouts are namespace placeholders only;
//   * prefillNonExpert: zero/fill reserved regions and publish catalog HBM
//     placement (actual weight copy is a later loader hook);
//   * commit: verify all regions resident;
//   * release: remove catalog objects and return leases to the single manager.
//
// Ownership: ModelMemoryService outlives the authority and must be shut down
// only after the authority is destroyed/shutdown.
#pragma once

#include "memory/model_memory_service.hpp"
#include "memory/model_slot.hpp"
#include "memory/nexusdb_vram_api.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace si {

struct NexusDbAuthorityConfig {
    uint64_t page_bytes = 4096;
    uint64_t hbm_bytes_limit = 0;
    uint64_t host_ram_bytes_limit = 0;
    uint64_t pinned_staging_bytes = 0;
    bool enable_store = false;
    uint32_t store_durability = 0;
    uint32_t store_capacity_pages = 0;
};

class NexusDbModelSlotAuthority final : public IModelSlotMemoryAuthority {
public:
    NexusDbModelSlotAuthority() = default;
    ~NexusDbModelSlotAuthority() override;

    NexusDbModelSlotAuthority(const NexusDbModelSlotAuthority &) = delete;
    NexusDbModelSlotAuthority & operator=(const NexusDbModelSlotAuthority &) = delete;

    // `nexusdb_lib_path` empty -> NEXUSDB_LIB / NEXUSDB_SO env fallback.
    bool init(ModelMemoryService * memory, const std::string & nexusdb_lib_path,
              const NexusDbAuthorityConfig & config, std::string * err);
    void shutdown();
    bool initialized() const { return engine_ != nullptr && memory_ != nullptr; }
    bool catalogStats(si_vram_catalog_stats_t * out, std::string * err) const;
    size_t activeReservations() const { return reservations_.size(); }

    bool reserve(ModelSlotId slot_id, const ModelMountPlan & plan,
                 SlotReservationLedger * out, std::string * err) override;
    bool prefillNonExpert(SlotReservationLedger & ledger,
                          const ModelMountPlan & plan,
                          std::string * err) override;
    bool commit(SlotReservationLedger & ledger, std::string * err) override;
    void release(SlotReservationLedger & ledger) override;

private:
    struct ReservationState {
        uint64_t id = 0;
        std::vector<uint64_t> object_ids;
        std::vector<uint64_t> lease_ids;
        std::map<uint64_t, uint64_t> object_lease;
        std::map<uint64_t, si_vram_object_desc_t> objects;
        uint64_t hbm_bytes = 0;
    };

    bool registerObject(ReservationState & st, si_vram_object_desc_t desc,
                        uint64_t * out_id, std::string * err);
    bool allocateLease(ReservationState & st, mem::Purpose purpose,
                       uint64_t bytes, uint32_t alignment, uint64_t * out_lease,
                       void ** out_ptr, std::string * err);
    void releaseState(ReservationState & st);
    std::string lastError() const;

    ModelMemoryService * memory_ = nullptr;
    NexusDbVramApi api_;
    si_vram_engine_t * engine_ = nullptr;
    uint64_t next_reservation_id_ = 1;
    std::map<uint64_t, ReservationState> reservations_;
};

} // namespace si
