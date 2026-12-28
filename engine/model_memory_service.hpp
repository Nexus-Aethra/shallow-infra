// ModelMemoryService — engine composition root tying a backend driver to the
// single VramManager + VramBackendAdapter (NexusDB-facing si_vram ops).
//
// Kernel/driver flow:
//   backend plugin exports si_backend_driver_api_t
//     -> ModelMemoryService validates ABI/probe/capabilities, opens one card
//     -> DriverMemoryBackend wraps driver ops as IMemoryBackend
//     -> single VramManager owns pool0 HBM arena
//     -> VramBackendAdapter exposes si_vram_backend_ops_t for NexusDB
// ModelSlotManager later reserves/releases through this service (or an
// authority built on top of it); model/backend plugins never see NexusDB.
#pragma once

#include "shallow_infra/memory/backend_driver_api.h"
#include "shallow_infra/memory/driver_memory_backend.hpp"
#include "shallow_infra/memory/nexusdb_adapter.hpp"
#include "shallow_infra/memory/vram_manager.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace si {

namespace mem = ::si::memory;

struct ModelMemoryConfig {
    uint64_t reserve_bytes = 0;
    uint64_t arena_bytes = 0; // 0 -> use driver free_bytes - reserve_bytes
    uint32_t pool_alignment = 256;
    bool create_copy_stream = true;
};

class ModelMemoryService {
public:
    ModelMemoryService();
    ~ModelMemoryService();

    ModelMemoryService(const ModelMemoryService &) = delete;
    ModelMemoryService & operator=(const ModelMemoryService &) = delete;

    // Validates mandatory driver contract + probe capabilities, opens one
    // card, creates the single VramManager and VramBackendAdapter.
    bool init(const si_backend_driver_api_t * driver, uint32_t card_index,
              const ModelMemoryConfig & config, std::string * err);
    // Fail-closed: returns false and keeps stream/manager/adapter/card intact
    // if VramBackendAdapter::shutdown() could not drain the copy stream.
    bool shutdown();
    bool initialized() const { return manager_ != nullptr && adapter_ != nullptr; }

    mem::VramManager * vramManager() { return manager_.get(); }
    mem::VramBackendAdapter * adapter() { return adapter_.get(); }
    si_backend_card_t * card() const { return card_; }
    const si_backend_probe_info_t & probe() const { return probe_; }
    const char * driverName() const { return driver_ ? driver_->driver_name : nullptr; }
    // Raw device helpers for slot prefill/segment initialization (engine-owned
    // composition root only; never exposed to model/backend plugins).
    // Synchronous fail-closed: enqueues memset on copy_stream_ and waits via
    // stream_sync before returning true (required before catalog publication).
    bool memsetDevice(void * device_ptr, int value, size_t bytes);

private:
    const si_backend_driver_api_t * driver_ = nullptr;
    si_backend_card_t * card_ = nullptr;
    si_backend_probe_info_t probe_{};
    std::unique_ptr<mem::DriverMemoryBackend> backend_;
    std::unique_ptr<mem::VramManager> manager_;
    std::unique_ptr<mem::VramBackendAdapter> adapter_;
    void * copy_stream_ = nullptr;
};

} // namespace si
