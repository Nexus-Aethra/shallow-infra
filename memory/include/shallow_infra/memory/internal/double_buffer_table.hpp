// shallow-infra-memory internal — DoubleBufferTable<EntryT>.
//
// Shared mechanism for device-side mapping tables that are published from the
// host as a double-buffered POD entry array (16-byte PTE for runtime state
// pages, 16-byte segment entry for expert segments).  This header owns ONLY
// the publish/commit/fence state machine; semantics (what an entry means and
// how a kernel validates it) live in DevicePageTable / SegmentTable.
//
// Invariants (docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md §4.4):
//   * kernels only read activeTable() + activeGeneration();
//   * the active device buffer is never written while active;
//   * the device buffers are carved from the process-wide single VramManager
//     (pool 0 lease) and zeroed through backend->memset_device on the copy
//     stream — never by the CPU writing a device pointer directly;
//   * an async upload creates its event BEFORE the H2D, records it AFTER; a
//     failed create/H2D/record leaves no untracked copy and keeps updating_;
//   * event_query() < 0 is counted (event_errors) and fails closed: the
//     upload is aborted, pending_commit is cleared, the old active
//     generation stays visible;
//   * publishAsync() refuses while a previous publish is uncommitted;
//   * commitGeneration() requires the upload event and the caller's compute
//     fence (previous active generation) to be ready; otherwise it fails
//     closed, counts the rejection, and keeps the old active generation.
//
// Model/backend agnostic: depends only on IMemoryBackend + VramManager; no
// HIP headers, no model constants.
#pragma once

#include "shallow_infra/memory/backend.hpp"
#include "shallow_infra/memory/status.hpp"
#include "shallow_infra/memory/vram_manager.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace si::memory::internal {

// Rejection / progress / error counters shared by every double-buffered table.
struct TableBufferStats {
    uint64_t publish_count = 0;
    uint64_t commit_count = 0;
    uint64_t begin_update_calls = 0;
    uint64_t rejected_update_inflight = 0;
    uint64_t rejected_update_pending_commit = 0;
    uint64_t rejected_commit_not_ready = 0;
    uint64_t rejected_commit_fence_pending = 0;
    uint64_t rejected_commit_no_pending = 0;
    uint64_t copy_failures = 0;  // h2d / memset_device failed
    uint64_t event_errors = 0;   // event_create/record/query failed
};

template <typename EntryT>
class DoubleBufferTable {
public:
    DoubleBufferTable() = default;
    ~DoubleBufferTable() { shutdown(); }
    DoubleBufferTable(const DoubleBufferTable &) = delete;
    DoubleBufferTable & operator=(const DoubleBufferTable &) = delete;

    MemoryStatus init(uint32_t num_entries, VramManager * mgr,
                      IMemoryBackend * backend, void * copy_stream,
                      std::string * err) {
        auto fail = [&](MemoryStatus st, const char * m) {
            if (err) *err = m;
            return st;
        };
        if (initialized()) return fail(MemoryStatus::AlreadyExists, "already initialized");
        if (!mgr || !backend) return fail(MemoryStatus::InvalidArgument, "null manager/backend");
        if (!mgr->initialized())
            return fail(MemoryStatus::NotInitialized, "VramManager not initialized");
        if (num_entries == 0)
            return fail(MemoryStatus::InvalidArgument, "num_entries must be > 0");
        const uint64_t bytes64 =
            static_cast<uint64_t>(num_entries) * sizeof(EntryT);
        if (bytes64 > std::numeric_limits<size_t>::max() / 2)
            return fail(MemoryStatus::InvalidArgument, "table size overflows");
        const size_t table_bytes = static_cast<size_t>(bytes64);
        const size_t total = table_bytes * 2;

        const uint64_t lease = mgr->alloc_in_pool(0, Owner::DeviceBackend,
                                                   Purpose::Custom, 0, total,
                                                   alignof(EntryT));
        if (lease == 0)
            return fail(MemoryStatus::AllocFailed, "VramManager table lease failed");
        Lease info;
        if (!mgr->lease_info(lease, &info) || info.ptr == nullptr) {
            mgr->release_now(lease);
            return fail(MemoryStatus::Internal, "lease info unavailable");
        }
        auto * b0 = static_cast<EntryT *>(info.ptr);
        auto * b1 = reinterpret_cast<EntryT *>(
            static_cast<uint8_t *>(info.ptr) + table_bytes);
        // Zero both device buffers through the backend (never CPU stores).
        if (!backend->memset_device(b0, 0, table_bytes, copy_stream) ||
            !backend->memset_device(b1, 0, table_bytes, copy_stream)) {
            mgr->release_now(lease);
            return fail(MemoryStatus::AllocFailed, "table memset_device failed");
        }

        mgr_ = mgr;
        lease_id_ = lease;
        backend_ = backend;
        copy_stream_ = copy_stream;
        table_bytes_ = table_bytes;
        num_entries_ = num_entries;
        buffers_[0] = Buffer{};
        buffers_[1] = Buffer{};
        buffers_[0].dev = b0;
        buffers_[1].dev = b1;
        buffers_[0].host.assign(num_entries, EntryT{});
        buffers_[1].host.assign(num_entries, EntryT{});
        active_ = 0;
        staging_ = 1;
        active_generation_ = 0;
        publish_count_ = 0;
        committed_count_ = 0;
        updating_ = false;
        pending_commit_ = false;
        stream_tainted_ = false;
        stats_ = TableBufferStats{};
        if (err) err->clear();
        return MemoryStatus::Ok;
    }

    void shutdown() {
        if (backend_) {
            for (Buffer & b : buffers_) {
                if (b.event) backend_->event_destroy(b.event);
                b.event = nullptr;
                b.in_flight = false;
                b.dev = nullptr;
            }
        }
        if (mgr_ && lease_id_ != 0) {
            if (!mgr_->release_now(lease_id_)) mgr_->release(lease_id_);
        }
        mgr_ = nullptr;
        lease_id_ = 0;
        buffers_[0] = Buffer{};
        buffers_[1] = Buffer{};
        num_entries_ = 0;
        table_bytes_ = 0;
        backend_ = nullptr;
        copy_stream_ = nullptr;
        publish_count_ = 0;
        committed_count_ = 0;
        active_ = 0;
        staging_ = 1;
        active_generation_ = 0;
        updating_ = false;
        pending_commit_ = false;
        stream_tainted_ = false;
        stats_ = TableBufferStats{};
    }

    bool initialized() const { return backend_ != nullptr && num_entries_ > 0; }
    uint32_t numEntries() const { return num_entries_; }

    // ---- device-side view -------------------------------------------------
    const EntryT * activeTable() const {
        return initialized() ? buffers_[active_].dev : nullptr;
    }
    uint32_t activeGeneration() const { return active_generation_; }
    uint32_t activeBufferIndex() const { return active_; }
    const EntryT * deviceBuffer(uint32_t idx) const {
        return (idx < 2 && initialized()) ? buffers_[idx].dev : nullptr;
    }

    // ---- host-side update of the inactive buffer --------------------------
    bool beginUpdate(std::string * err) {
        auto fail = [&](const char * m) {
            if (err) *err = m;
            return false;
        };
        if (!initialized()) return fail("not initialized");
        ++stats_.begin_update_calls;
        if (stream_tainted_) {
            ++stats_.rejected_update_inflight;
            return fail("copy stream tainted by failed sync");
        }
        if (pending_commit_) {
            ++stats_.rejected_update_pending_commit;
            return fail("previous publish is not committed yet");
        }
        Buffer & st = buffers_[staging_];
        if (st.in_flight && !pollOne(st)) {
            ++stats_.rejected_update_inflight;
            return fail("inactive buffer still has an in-flight upload");
        }
        // Snapshot the active mapping so the update is incremental.
        buffers_[staging_].host = buffers_[active_].host;
        updating_ = true;
        return true;
    }

    bool setEntry(uint32_t idx, const EntryT & e) {
        if (!initialized() || !updating_ || idx >= num_entries_) return false;
        buffers_[staging_].host[idx] = e;
        return true;
    }

    bool clearEntry(uint32_t idx) {
        if (!initialized() || !updating_ || idx >= num_entries_) return false;
        buffers_[staging_].host[idx] = EntryT{};
        return true;
    }

    // Event is created BEFORE the H2D and recorded AFTER: a failure never
    // leaves an untracked in-flight copy.  On failure the staging buffer is
    // not marked in-flight; updating_ stays true so the caller can retry.
    bool publishAsync(void ** out_event, std::string * err) {
        auto fail = [&](const char * m) {
            if (err) *err = m;
            return false;
        };
        if (!initialized()) return fail("not initialized");
        if (stream_tainted_) return fail("copy stream tainted by failed sync");
        if (!updating_) return fail("beginUpdate() not called");
        Buffer & st = buffers_[staging_];
        if (st.in_flight) return fail("staging buffer already in flight");
        if (pending_commit_) return fail("previous publish is not committed yet");

        void * ev = backend_->event_create(false);
        if (!ev) {
            ++stats_.event_errors;
            return fail("event_create failed");
        }
        if (!backend_->h2d(st.dev, st.host.data(), table_bytes_, copy_stream_)) {
            backend_->event_destroy(ev);
            ++stats_.copy_failures;
            return fail("table H2D failed");
        }
        if (!backend_->event_record(ev, copy_stream_)) {
            backend_->event_destroy(ev);
            if (!backend_->stream_sync(copy_stream_)) {
                // P2-3: quiesce failed -> untracked copy may be in flight on
                // the staging device buffer.  Fail closed: poison the table
                // so no future upload can overwrite while the copy is live.
                stream_tainted_ = true;
                ++stats_.event_errors;
                return fail("event_record failed and stream_sync failed (tainted)");
            }
            ++stats_.event_errors;
            return fail("event_record failed");
        }
        st.event = ev;
        st.in_flight = true;
        st.generation = ++publish_count_;
        updating_ = false;
        pending_commit_ = true;
        if (out_event) *out_event = ev;
        ++stats_.publish_count;
        return true;
    }

    bool commitGeneration(void * compute_fence_event, std::string * err) {
        auto fail = [&](const char * m) {
            if (err) *err = m;
            return false;
        };
        if (!initialized()) return fail("not initialized");
        if (!pending_commit_) {
            ++stats_.rejected_commit_no_pending;
            return fail("no published generation awaiting commit");
        }
        Buffer & st = buffers_[staging_];
        if (st.in_flight) {
            const int q = backend_->event_query(st.event);
            if (q == 1) {
                backend_->event_destroy(st.event);
                st.event = nullptr;
                st.in_flight = false;
            } else if (q < 0) {
                // Upload failed: abort the publish, keep the old active gen.
                backend_->event_destroy(st.event);
                st.event = nullptr;
                st.in_flight = false;
                pending_commit_ = false;
                updating_ = false;
                ++stats_.event_errors;
                ++stats_.rejected_commit_not_ready;
                return fail("upload event query failed");
            } else {
                ++stats_.rejected_commit_not_ready;
                return fail("upload event not ready");
            }
        }
        if (compute_fence_event != nullptr) {
            const int q = backend_->event_query(compute_fence_event);
            if (q == 0) {
                ++stats_.rejected_commit_fence_pending;
                return fail("compute fence for previous active generation is pending");
            }
            if (q < 0) {
                ++stats_.event_errors;
                ++stats_.rejected_commit_fence_pending;
                return fail("compute fence event query failed");
            }
        }
        const uint32_t old_active = active_;
        active_ = staging_;
        staging_ = old_active;
        active_generation_ = buffers_[active_].generation;
        pending_commit_ = false;
        committed_count_ = publish_count_;
        ++stats_.commit_count;
        return true;
    }

    // Completes/aborts in-flight uploads whose event is ready/errored.
    // Returns true when any buffer changed state; *out_errors receives the
    // number of event_query()<0 errors observed.
    bool poll(uint32_t * out_errors = nullptr) {
        uint32_t errors = 0;
        bool any = false;
        if (!initialized()) {
            if (out_errors) *out_errors = 0;
            return false;
        }
        for (Buffer & b : buffers_) {
            if (!b.in_flight) continue;
            const bool done = pollOne(b, &errors);
            if (done) any = true;
        }
        if (out_errors) *out_errors = errors;
        return any;
    }

    bool uploadInFlight() const {
        return initialized() && buffers_[staging_].in_flight;
    }
    void * uploadEvent() const { return initialized() ? buffers_[staging_].event : nullptr; }
    bool pendingCommit() const { return pending_commit_; }
    // Destroy guard: in-flight upload, published-but-uncommitted state or a
    // poisoned copy stream.
    bool busy() const { return pending_commit_ || uploadInFlight() || stream_tainted_; }
    uint32_t publishGeneration() const { return publish_count_; }
    uint32_t committedPublishCount() const { return committed_count_; }
    bool hostEntry(uint32_t buffer, uint32_t idx, EntryT * out) const {
        if (!initialized() || buffer >= 2 || idx >= num_entries_ || !out) return false;
        *out = buffers_[buffer].host[idx];
        return true;
    }
    const TableBufferStats & stats() const { return stats_; }

private:
    struct Buffer {
        EntryT * dev = nullptr;      // device entry array
        std::vector<EntryT> host;    // host shadow (staging or active mirror)
        void * event = nullptr;      // owned upload event while in flight
        uint32_t generation = 0;     // publish generation of the content
        bool in_flight = false;
    };

    // Returns true when the buffer changed state (completed or errored).
    bool pollOne(Buffer & b, uint32_t * errors = nullptr) {
        if (!b.in_flight || !b.event || !backend_) return false;
        const int q = backend_->event_query(b.event);
        if (q == 1) {
            backend_->event_destroy(b.event);
            b.event = nullptr;
            b.in_flight = false;
            return true;
        }
        if (q < 0) {
            backend_->event_destroy(b.event);
            b.event = nullptr;
            b.in_flight = false;
            if (pending_commit_) {
                pending_commit_ = false;  // abort failed publish; old gen stays
                updating_ = false;
            }
            ++stats_.event_errors;
            if (errors) ++(*errors);
            return true;
        }
        return false;
    }

    VramManager * mgr_ = nullptr;
    uint64_t lease_id_ = 0;
    IMemoryBackend * backend_ = nullptr;
    void * copy_stream_ = nullptr;
    Buffer buffers_[2];
    uint32_t num_entries_ = 0;
    size_t table_bytes_ = 0;
    uint32_t active_ = 0;
    uint32_t staging_ = 1;
    uint32_t active_generation_ = 0;
    uint32_t publish_count_ = 0;
    uint32_t committed_count_ = 0;
    bool updating_ = false;
    bool pending_commit_ = false;
    bool stream_tainted_ = false;
    TableBufferStats stats_;
};

}  // namespace si::memory::internal
