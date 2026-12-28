// shallow-infra-memory — DevicePageTable: double-buffered device page table
// (logical page -> physical page + generation) for one logical page space.
//
// One table covers one (session_id, layer, PageKind) logical page space; the
// runtime geometry (num_logical_pages) comes from PageTableConfig, never from
// a model constant.  The publish/commit/fence mechanism is the shared
// internal::DoubleBufferTable<Pte>; this class adds page semantics:
//   * Pte is the 16-byte device PTE from page_types.hpp;
//   * PTE.generation is the physical page generation (captured from the pool
//     when the mapping is written); deviceLookup() rejects stale mappings;
//   * kernels only read activeTable() + activeGeneration();
//   * the active device buffer is never written while it is active;
//   * unmapped entries are Pte{} (phys_page == kInvalidPage, flags == 0), so
//     deviceLookup() is fail-closed for every unmapped logical page;
//   * publishAsync() refuses while a previous publish is uncommitted;
//   * commitGeneration() requires the upload event and the caller's compute
//     fence (covering the previous active generation) to be ready; otherwise
//     it fails closed, counts the rejection and keeps the old active gen.
//
// Design: docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md §4.4/§4.5.
#pragma once

#include "backend.hpp"
#include "internal/double_buffer_table.hpp"
#include "page_types.hpp"

#include <cstdint>
#include <string>

namespace si::memory {

struct PageTableConfig {
    uint32_t session_id = 0;
    uint32_t layer = 0;
    PageKind kind = PageKind::Kv;
    uint32_t num_logical_pages = 0;
};

using PageTableStats = internal::TableBufferStats;

class DevicePageTable {
public:
    DevicePageTable() = default;
    ~DevicePageTable() = default;
    DevicePageTable(const DevicePageTable &) = delete;
    DevicePageTable & operator=(const DevicePageTable &) = delete;

    bool init(const PageTableConfig & cfg, IMemoryBackend * backend,
              void * copy_stream, std::string * err);
    void shutdown();
    bool initialized() const { return core_.initialized(); }

    const PageTableConfig & config() const { return cfg_; }
    uint32_t numLogicalPages() const { return core_.numEntries(); }

    // ---- device-side view (what a kernel receives) ------------------------
    const Pte * activeTable() const { return core_.activeTable(); }
    uint32_t activeGeneration() const { return core_.activeGeneration(); }
    uint32_t activeBufferIndex() const { return core_.activeBufferIndex(); }
    const Pte * deviceBuffer(uint32_t idx) const { return core_.deviceBuffer(idx); }

    // ---- host-side update of the inactive buffer --------------------------
    bool beginUpdate(std::string * err = nullptr);
    bool setPte(uint32_t logical_page, const Pte & pte);
    bool clearPte(uint32_t logical_page);
    bool publishAsync(void ** out_event, std::string * err = nullptr);
    bool commitGeneration(void * compute_fence_event, std::string * err = nullptr);
    bool poll() { return core_.poll(); }

    // ---- state / introspection --------------------------------------------
    bool uploadInFlight() const { return core_.uploadInFlight(); }
    void * uploadEvent() const { return core_.uploadEvent(); }
    bool pendingCommit() const { return core_.pendingCommit(); }
    uint32_t publishGeneration() const { return core_.publishGeneration(); }
    uint32_t committedPublishCount() const { return core_.committedPublishCount(); }
    bool hostPte(uint32_t buffer, uint32_t logical_page, Pte * out) const {
        return core_.hostEntry(buffer, logical_page, out);
    }
    const PageTableStats & stats() const { return core_.stats(); }

private:
    PageTableConfig cfg_;
    internal::DoubleBufferTable<Pte> core_;
};

}  // namespace si::memory