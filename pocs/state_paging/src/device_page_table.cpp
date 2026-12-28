// DevicePageTable implementation — see include/si_state_paging/device_page_table.hpp.
#include "si_state_paging/device_page_table.hpp"

#include <cstring>

namespace si::state_paging {

using si::memory::IMemoryBackend;

DevicePageTable::~DevicePageTable() { shutdown(); }

bool DevicePageTable::init(const PageTableConfig & cfg, IMemoryBackend * backend,
                           void * copy_stream, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "DevicePageTable::init: " + m;
        return false;
    };
    if (backend_ != nullptr) return fail("already initialized");
    if (!backend) return fail("null backend");
    if (cfg.num_logical_pages == 0) return fail("num_logical_pages must be > 0");

    table_bytes_ = static_cast<size_t>(cfg.num_logical_pages) * sizeof(Pte);
    Pte * b0 = static_cast<Pte *>(backend->device_alloc(table_bytes_));
    if (!b0) return fail("device_alloc buffer 0 failed");
    Pte * b1 = static_cast<Pte *>(backend->device_alloc(table_bytes_));
    if (!b1) {
        backend->device_free(b0, table_bytes_);
        return fail("device_alloc buffer 1 failed");
    }
    for (uint32_t i = 0; i < cfg.num_logical_pages; ++i) {
        b0[i] = Pte{};
        b1[i] = Pte{};
    }

    cfg_ = cfg;
    backend_ = backend;
    copy_stream_ = copy_stream;
    num_logical_ = cfg.num_logical_pages;
    buffers_[0] = Buffer{};
    buffers_[1] = Buffer{};
    buffers_[0].dev = b0;
    buffers_[1].dev = b1;
    buffers_[0].host.assign(num_logical_, Pte{});
    buffers_[1].host.assign(num_logical_, Pte{});
    active_ = 0;
    staging_ = 1;
    active_generation_ = 0;
    publish_count_ = 0;
    committed_count_ = 0;
    updating_ = false;
    pending_commit_ = false;
    stats_ = PageTableStats{};
    return true;
}

void DevicePageTable::shutdown() {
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
    num_logical_ = 0;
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

const Pte * DevicePageTable::activeTable() const {
    return initialized() ? buffers_[active_].dev : nullptr;
}

const Pte * DevicePageTable::deviceBuffer(uint32_t idx) const {
    return idx < 2 && initialized() ? buffers_[idx].dev : nullptr;
}

bool DevicePageTable::eventReady(void * ev) const {
    if (!ev || !backend_) return false;
    return backend_->event_query(ev) == 1;
}

bool DevicePageTable::beginUpdate(std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "DevicePageTable::beginUpdate: " + m;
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

bool DevicePageTable::setPte(uint32_t logical_page, const Pte & pte) {
    if (!initialized() || !updating_ || logical_page >= num_logical_) return false;
    buffers_[staging_].host[logical_page] = pte;
    return true;
}

bool DevicePageTable::clearPte(uint32_t logical_page) {
    if (!initialized() || !updating_ || logical_page >= num_logical_) return false;
    buffers_[staging_].host[logical_page] = Pte{};
    return true;
}

bool DevicePageTable::publishAsync(void ** out_event, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "DevicePageTable::publishAsync: " + m;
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

bool DevicePageTable::commitGeneration(void * compute_fence_event, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "DevicePageTable::commitGeneration: " + m;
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
        // Retire the completed upload event before the swap.
        backend_->event_destroy(st.event);
        st.event = nullptr;
        st.in_flight = false;
    }
    if (compute_fence_event != nullptr && !eventReady(compute_fence_event)) {
        ++stats_.rejected_commit_fence_pending;
        return fail("compute fence for previous active generation is pending");
    }
    // Swap: the published buffer becomes active, the old active becomes the
    // next staging target.
    const uint32_t old_active = active_;
    active_ = staging_;
    staging_ = old_active;
    active_generation_ = buffers_[active_].generation;
    pending_commit_ = false;
    committed_count_ = publish_count_;
    ++stats_.commit_count;
    return true;
}

bool DevicePageTable::poll() {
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

bool DevicePageTable::hostPte(uint32_t buffer, uint32_t logical_page, Pte * out) const {
    if (!initialized() || buffer >= 2 || logical_page >= num_logical_ || !out)
        return false;
    *out = buffers_[buffer].host[logical_page];
    return true;
}

}  // namespace si::state_paging