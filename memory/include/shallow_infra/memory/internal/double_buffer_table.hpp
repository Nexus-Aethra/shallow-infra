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
//   * a buffer with an in-flight upload is never overwritten;
//   * publishAsync() refuses while a previous publish is uncommitted;
//   * commitGeneration() requires the upload event and the caller's compute
//     fence (previous active generation) to be ready; otherwise it fails
//     closed, counts the rejection, and keeps the old active generation.
//
// Model/backend agnostic: depends only on IMemoryBackend; no HIP headers, no
// model constants.
#pragma once

#include "shallow_infra/memory/backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace si::memory::internal {

// Rejection / progress counters shared by every double-buffered table.
struct TableBufferStats {
    uint64_t publish_count = 0;
    uint64_t commit_count = 0;
    uint64_t begin_update_calls = 0;
    uint64_t rejected_update_inflight = 0;
    uint64_t rejected_update_pending_commit = 0;
    uint64_t rejected_commit_not_ready = 0;
    uint64_t rejected_commit_fence_pending = 0;
    uint64_t rejected_commit_no_pending = 0;
};

template <typename EntryT>
class DoubleBufferTable {
public:
    DoubleBufferTable() = default;
    ~DoubleBufferTable() { shutdown(); }
    DoubleBufferTable(const DoubleBufferTable &) = delete;
    DoubleBufferTable & operator=(const DoubleBufferTable &) = delete;

    bool init(uint32_t num_entries, IMemoryBackend * backend, void * copy_stream,
              std::string * err) {
        auto fail = [&](const std::string & m) {
            if (err) *err = m;
            return false;
        };
        if (backend_ != nullptr) return fail("already initialized");
        if (!backend) return fail("null backend");
        if (num_entries == 0) return fail("num_entries must be > 0");

        table_bytes_ = static_cast<size_t>(num_entries) * sizeof(EntryT);
        EntryT * b0 = static_cast<EntryT *>(backend->device_alloc(table_bytes_));
        if (!b0) return fail("device_alloc buffer 0 failed");
        EntryT * b1 = static_cast<EntryT *>(backend->device_alloc(table_bytes_));
        if (!b1) {
            backend->device_free(b0, table_bytes_);
            return fail("device_alloc buffer 1 failed");
        }
        for (uint32_t i = 0; i < num_entries; ++i) {
            b0[i] = EntryT{};
            b1[i] = EntryT{};
        }

        backend_ = backend;
        copy_stream_ = copy_stream;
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
        stats_ = TableBufferStats{};
        return true;
    }

    void shutdown() {
        if (backend_) {
            for (Buffer & b : buffers_) {
                if (b.event) {
                    backend_->event_destroy(b.event);
                    b.event = nullptr;
                }
                if (b.dev) {
                    backend_->device_free(b.dev, table_bytes_);
                    b.dev = nullptr;
                }
            }
        }
        buffers_[0] = Buffer{};
        buffers_[1] = Buffer{};
        num_entries_ = 0;
        table_bytes_ = 0;
        backend_ = nullptr;
        publish_count_ = 0;
        committed_count_ = 0;
        active_ = 0;
        staging_ = 1;
        active_generation_ = 0;
        updating_ = false;
        pending_commit_ = false;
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
        auto fail = [&](const std::string & m) {
            if (err) *err = m;
            return false;
        };
        if (!initialized()) return fail("not initialized");
        ++stats_.begin_update_calls;
        if (pending_commit_) {
            ++stats_.rejected_update_pending_commit;
            return fail("previous publish is not committed yet");
        }
        Buffer & st = buffers_[staging_];
        if (st.in_flight) poll();
        if (st.in_flight) {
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

    bool publishAsync(void ** out_event, std::string * err) {
        auto fail = [&](const std::string & m) {
            if (err) *err = m;
            return false;
        };
        if (!initialized()) return fail("not initialized");
        if (!updating_) return fail("beginUpdate() not called");
        Buffer & st = buffers_[staging_];
        if (st.in_flight) return fail("staging buffer already in flight");
        if (pending_commit_) return fail("previous publish is not committed yet");

        if (backend_->h2d(st.dev, st.host.data(), table_bytes_, copy_stream_) != true)
            return fail("table H2D failed");
        void * ev = backend_->event_create(false);
        if (!ev) return fail("event_create failed");
        if (!backend_->event_record(ev, copy_stream_)) {
            backend_->event_destroy(ev);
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
        auto fail = [&](const std::string & m) {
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
            if (!eventReady(st.event)) {
                ++stats_.rejected_commit_not_ready;
                return fail("upload event not ready");
            }
            backend_->event_destroy(st.event);
            st.event = nullptr;
            st.in_flight = false;
        }
        if (compute_fence_event != nullptr && !eventReady(compute_fence_event)) {
            ++stats_.rejected_commit_fence_pending;
            return fail("compute fence for previous active generation is pending");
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

    bool poll() {
        if (!initialized()) return false;
        bool any = false;
        for (Buffer & b : buffers_) {
            if (b.in_flight && eventReady(b.event)) {
                backend_->event_destroy(b.event);
                b.event = nullptr;
                b.in_flight = false;
                any = true;
            }
        }
        return any;
    }

    bool uploadInFlight() const { return initialized() && buffers_[staging_].in_flight; }
    void * uploadEvent() const { return initialized() ? buffers_[staging_].event : nullptr; }
    bool pendingCommit() const { return pending_commit_; }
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

    bool eventReady(void * ev) const {
        if (!ev || !backend_) return false;
        return backend_->event_query(ev) == 1;
    }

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
    TableBufferStats stats_;
};

}  // namespace si::memory::internal