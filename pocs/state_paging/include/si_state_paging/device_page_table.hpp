// Shallow Infra Stage 3 — DevicePageTable: double-buffered device-side page
// table with publish generations (logical page -> physical page + generation).
//
// One table covers one (session_id, layer, state_kind) logical page space.
// The device holds two PTE arrays (double buffer).  The host only ever writes
// the INACTIVE buffer's shadow, publishes it with an async H2D on the copy
// stream (recording an upload event), and swaps the active buffer index at a
// token boundary once both the upload event and the compute fence that covers
// the previous active generation are ready.
//
// Invariants (docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md §4/§5):
//   * kernels only read activeTable() + activeGeneration();
//   * the active device buffer is never written while it is active;
//   * a buffer with an in-flight upload is never overwritten;
//   * publishAsync() refuses while a previous publish is uncommitted, so a
//     torn publish cannot happen;
//   * PTE.generation is the physical page generation captured at setPte
//     time; deviceLookup() rejects entries whose physical page was recycled.
//
// Standalone POC: compiled/tested by pocs/state_paging/run_tests.sh; no HIP
// headers, no model constants.
#pragma once

#include "shallow_infra/memory/backend.hpp"
#include "si_state_paging/page_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace si::state_paging {

struct PageTableConfig {
    uint32_t session_id = 0;
    uint32_t layer = 0;
    PageKind kind = PageKind::Kv;
    uint32_t num_logical_pages = 0;
};

struct PageTableStats {
    uint64_t publish_count = 0;
    uint64_t commit_count = 0;
    uint64_t begin_update_calls = 0;
    uint64_t rejected_update_inflight = 0;
    uint64_t rejected_update_pending_commit = 0;
    uint64_t rejected_commit_not_ready = 0;
    uint64_t rejected_commit_fence_pending = 0;
    uint64_t rejected_commit_no_pending = 0;
};

class DevicePageTable {
public:
    DevicePageTable() = default;
    ~DevicePageTable();
    DevicePageTable(const DevicePageTable &) = delete;
    DevicePageTable & operator=(const DevicePageTable &) = delete;

    bool init(const PageTableConfig & cfg, si::memory::IMemoryBackend * backend,
              void * copy_stream, std::string * err);
    void shutdown();
    bool initialized() const { return backend_ != nullptr && num_logical_ > 0; }

    const PageTableConfig & config() const { return cfg_; }
    uint32_t numLogicalPages() const { return num_logical_; }

    // ---- device-side view (what a kernel receives) ------------------------
    const Pte * activeTable() const;        // device pointer of active buffer
    uint32_t activeGeneration() const { return active_generation_; }
    uint32_t activeBufferIndex() const { return active_; }
    const Pte * deviceBuffer(uint32_t idx) const;

    // ---- host-side update of the inactive buffer --------------------------
    // Snapshots the active mapping into the inactive shadow and opens an
    // update session.  Fails when the inactive buffer still has an in-flight
    // upload or a previous publish awaits commitGeneration().
    bool beginUpdate(std::string * err = nullptr);
    bool setPte(uint32_t logical_page, const Pte & pte);
    bool clearPte(uint32_t logical_page);
    // Async H2D of the updated shadow into the inactive device buffer.
    // Bumps publish_count, returns the upload event handle via *out_event.
    bool publishAsync(void ** out_event, std::string * err = nullptr);
    // Token boundary: make the published buffer active.  Requires the upload
    // event ready and (if non-null) the caller's compute fence event ready.
    bool commitGeneration(void * compute_fence_event, std::string * err = nullptr);
    // Non-blocking completion poll for in-flight upload events.
    bool poll();

    // ---- state / introspection --------------------------------------------
    bool uploadInFlight() const { return buffers_[staging_].in_flight; }
    void * uploadEvent() const { return buffers_[staging_].event; }
    bool pendingCommit() const { return pending_commit_; }
    uint32_t publishGeneration() const { return publish_count_; }
    uint32_t committedPublishCount() const { return committed_count_; }
    bool hostPte(uint32_t buffer, uint32_t logical_page, Pte * out) const;
    const PageTableStats & stats() const { return stats_; }

private:
    struct Buffer {
        Pte * dev = nullptr;               // device PTE array
        std::vector<Pte> host;             // host shadow (staging or active mirror)
        void * event = nullptr;            // owned upload event while in flight
        uint32_t generation = 0;           // publish generation of the content
        bool in_flight = false;
    };

    bool eventReady(void * ev) const;

    PageTableConfig cfg_;
    si::memory::IMemoryBackend * backend_ = nullptr;
    void * copy_stream_ = nullptr;
    Buffer buffers_[2];
    uint32_t num_logical_ = 0;
    size_t table_bytes_ = 0;
    uint32_t active_ = 0;
    uint32_t staging_ = 1;
    uint32_t active_generation_ = 0;
    uint32_t publish_count_ = 0;
    uint32_t committed_count_ = 0;
    bool updating_ = false;
    bool pending_commit_ = false;
    PageTableStats stats_;
};

}  // namespace si::state_paging