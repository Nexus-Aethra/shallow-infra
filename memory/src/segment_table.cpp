// SegmentSlotPool + SegmentTable implementation — see
// include/shallow_infra/memory/segment_table.hpp.
//
// Control-plane only: physical slot allocation, async copy tracking and the
// double-buffered table publish/commit state machine.  All hot-path data
// access is direct device pointers; no per-token host calls live here.
#include "shallow_infra/memory/segment_table.hpp"

#include <limits>

namespace si::memory {

namespace {

bool isPowerOfTwo(size_t v) { return v != 0 && (v & (v - 1)) == 0; }

bool alignUp(size_t v, size_t a, size_t * out) {
    if (!isPowerOfTwo(a)) return false;
    if (v > std::numeric_limits<size_t>::max() - (a - 1)) return false;
    *out = (v + a - 1) / a * a;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// SegmentSlotState naming
// ---------------------------------------------------------------------------

const char * segmentSlotStateName(SegmentSlotState state) {
    switch (state) {
        case SegmentSlotState::Free:     return "Free";
        case SegmentSlotState::Reserved: return "Reserved";
        case SegmentSlotState::Loading:  return "Loading";
        case SegmentSlotState::Ready:    return "Ready";
        case SegmentSlotState::InUse:    return "InUse";
        case SegmentSlotState::Pinned:  return "Pinned";
        case SegmentSlotState::Evicting: return "Evicting";
        case SegmentSlotState::Count:    break;
    }
    return "Unknown";
}

// ---------------------------------------------------------------------------
// SegmentSlotPool
// ---------------------------------------------------------------------------

SegmentSlotPool::~SegmentSlotPool() { shutdown(); }

MemoryStatus SegmentSlotPool::init(const SegmentPoolConfig & cfg, VramManager * mgr,
                                   IMemoryBackend * backend, void * copy_stream,
                                   std::string * err) {
    auto fail = [&](MemoryStatus st, const char * m) {
        if (err) *err = std::string("SegmentSlotPool::init: ") + m;
        return st;
    };
    if (initialized()) return fail(MemoryStatus::AlreadyExists, "already initialized");
    if (!mgr || !backend) return fail(MemoryStatus::InvalidArgument, "null manager/backend");
    if (!mgr->initialized())
        return fail(MemoryStatus::NotInitialized, "VramManager not initialized");
    if (cfg.num_slots == 0) return fail(MemoryStatus::InvalidArgument, "num_slots must be > 0");
    if (cfg.slot_bytes == 0) return fail(MemoryStatus::InvalidArgument, "slot_bytes must be > 0");
    const size_t alignment = cfg.alignment ? cfg.alignment : 256u;
    if (!isPowerOfTwo(alignment))
        return fail(MemoryStatus::InvalidArgument, "alignment must be a power of two");
    if (cfg.slot_bytes % alignment != 0)
        return fail(MemoryStatus::InvalidArgument, "slot_bytes must be a multiple of alignment");
    if (cfg.slot_bytes > std::numeric_limits<size_t>::max() / cfg.num_slots)
        return fail(MemoryStatus::InvalidArgument, "num_slots * slot_bytes overflows");
    const size_t arena_bytes = static_cast<size_t>(cfg.num_slots) * cfg.slot_bytes;
    const size_t gen_bytes = static_cast<size_t>(cfg.num_slots) * sizeof(uint32_t);
    size_t arena_span = 0;
    if (!alignUp(arena_bytes, alignment, &arena_span))
        return fail(MemoryStatus::InvalidArgument, "arena size overflow");
    if (arena_span > std::numeric_limits<size_t>::max() - gen_bytes)
        return fail(MemoryStatus::InvalidArgument, "arena + generation table overflows");
    const size_t total = arena_span + gen_bytes;

    const uint64_t lease = mgr->alloc_in_pool(0, Owner::ExpertCache,
                                               Purpose::ExpertSlotPool, 0, total,
                                               alignment);
    if (lease == 0) return fail(MemoryStatus::AllocFailed, "VramManager arena lease failed");
    Lease info;
    if (!mgr->lease_info(lease, &info) || info.ptr == nullptr) {
        mgr->release_now(lease);
        return fail(MemoryStatus::Internal, "lease info unavailable");
    }
    auto * base = static_cast<uint8_t *>(info.ptr);
    void * gen = base + arena_span;
    // Never dereference a device pointer from the CPU: backend memset only.
    if (!backend->memset_device(gen, 0, gen_bytes, copy_stream)) {
        mgr->release_now(lease);
        return fail(MemoryStatus::AllocFailed, "generation table memset_device failed");
    }

    mgr_ = mgr;
    lease_id_ = lease;
    backend_ = backend;
    copy_stream_ = copy_stream;
    arena_ = base;
    gen_dev_ = static_cast<uint32_t *>(gen);
    num_slots_ = cfg.num_slots;
    slot_bytes_ = cfg.slot_bytes;
    arena_bytes_ = arena_bytes;
    arena_span_ = arena_span;
    gen_bytes_ = gen_bytes;
    lease_bytes_ = total;
    gen_host_.assign(num_slots_, 0);
    slots_.assign(num_slots_, Slot{});
    stats_ = SegmentPoolStats{};
    stats_.free_slots = num_slots_;
    stats_.live_bytes = total;
    clock_ = 1;
    if (err) err->clear();
    return MemoryStatus::Ok;
}

void SegmentSlotPool::resetState() {
    arena_ = nullptr;
    gen_dev_ = nullptr;
    gen_host_.clear();
    slots_.clear();
    num_slots_ = 0;
    slot_bytes_ = 0;
    arena_bytes_ = 0;
    arena_span_ = 0;
    gen_bytes_ = 0;
    lease_bytes_ = 0;
    clock_ = 1;
    stats_ = SegmentPoolStats{};
}

void SegmentSlotPool::shutdown() {
    if (backend_) {
        // Owned copy events die with the pool.  Caller-owned fence events are
        // intentionally left for the caller to destroy.
        for (Slot & s : slots_) {
            if (s.event && s.event_owned) backend_->event_destroy(s.event);
            s.event = nullptr;
            s.event_owned = false;
            s.fence = nullptr;
        }
    }
    if (mgr_ && lease_id_ != 0) {
        if (!mgr_->release_now(lease_id_)) mgr_->release(lease_id_);
    }
    mgr_ = nullptr;
    lease_id_ = 0;
    backend_ = nullptr;
    copy_stream_ = nullptr;
    resetState();
}

void * SegmentSlotPool::slotPtr(uint32_t slot) const {
    if (!arena_ || slot >= num_slots_) return nullptr;
    return static_cast<uint8_t *>(arena_) +
           static_cast<size_t>(slot) * slot_bytes_;
}

void SegmentSlotPool::releaseOwnedEvent(Slot & s) {
    if (s.event && s.event_owned && backend_) {
        backend_->event_destroy(s.event);
        if (stats_.owned_events > 0) --stats_.owned_events;
    }
    s.event = nullptr;
    s.event_owned = false;
}

bool SegmentSlotPool::publishGeneration(uint32_t slot, uint32_t generation) {
    if (!backend_ || slot >= num_slots_) return false;
    gen_host_[slot] = generation;
    // Checked 4-byte H2D on the copy stream; failure rolls back the host word.
    return backend_->h2d(&gen_dev_[slot], &gen_host_[slot], sizeof(uint32_t),
                         copy_stream_);
}

bool SegmentSlotPool::chooseVictim(uint32_t * out_slot) const {
    bool found = false;
    uint32_t best = kInvalidSlot;
    uint64_t best_step = 0;
    for (uint32_t i = 0; i < num_slots_; ++i) {
        const Slot & s = slots_[i];
        if (s.state != SegmentSlotState::Ready) continue;  // all others immune
        if (s.refcount != 0) continue;
        if (s.pinned) continue;
        if (s.event != nullptr || s.fence != nullptr) continue;  // still fenced
        if (!found || s.lru_step < best_step) {
            found = true;
            best = i;
            best_step = s.lru_step;
        }
    }
    if (found && out_slot) *out_slot = best;
    return found;
}

bool SegmentSlotPool::resetSlotForAlloc(uint32_t slot) {
    Slot & s = slots_[slot];
    const uint32_t old_gen = s.generation;
    const uint32_t new_gen = old_gen + 1;
    if (!publishGeneration(slot, new_gen)) {
        gen_host_[slot] = old_gen;  // keep host/device words equal on failure
        ++stats_.copy_failures;
        return false;
    }
    s.state = SegmentSlotState::Reserved;
    s.generation = new_gen;
    s.refcount = 0;
    s.pinned = false;
    s.lru_step = clock_++;
    s.event = nullptr;
    s.event_owned = false;
    s.fence = nullptr;
    ++stats_.generation_bumps;
    return true;
}

uint32_t SegmentSlotPool::allocSlot(EvictedSlot * out_evicted) {
    if (!initialized()) return kInvalidSlot;
    ++stats_.alloc_calls;

    uint32_t slot = kInvalidSlot;
    for (uint32_t i = 0; i < num_slots_; ++i) {
        if (slots_[i].state == SegmentSlotState::Free) {
            slot = i;
            break;
        }
    }

    if (slot == kInvalidSlot) {
        if (!chooseVictim(&slot)) return kInvalidSlot;  // nothing legal to take
        const uint32_t victim_gen = slots_[slot].generation;
        if (!resetSlotForAlloc(slot)) return kInvalidSlot;  // gen publish failed
        ++stats_.evict_calls;
        if (out_evicted) {
            out_evicted->slot = slot;
            out_evicted->generation = victim_gen;
        }
        return slot;
    }

    return resetSlotForAlloc(slot) ? slot : kInvalidSlot;
}

bool SegmentSlotPool::beginLoad(uint32_t slot, const void * host_src,
                                size_t bytes) {
    if (!initialized() || slot >= num_slots_ || !host_src) return false;
    if (bytes == 0 || bytes > slot_bytes_) return false;

    Slot & s = slots_[slot];
    if (s.state != SegmentSlotState::Reserved &&
        s.state != SegmentSlotState::Ready) {
        return false;
    }
    if (s.event != nullptr || s.fence != nullptr) return false;

    void * dst = slotPtr(slot);
    if (!dst) return false;
    // Event is created BEFORE the copy and recorded AFTER: no untracked copy.
    void * ev = backend_->event_create(false);
    if (!ev) {
        ++stats_.event_errors;
        return false;
    }
    if (!backend_->h2d(dst, host_src, bytes, copy_stream_)) {
        backend_->event_destroy(ev);
        ++stats_.copy_failures;
        return false;
    }
    if (!backend_->event_record(ev, copy_stream_)) {
        backend_->event_destroy(ev);
        backend_->stream_sync(copy_stream_);  // quiesce untracked copy
        ++stats_.event_errors;
        return false;
    }

    s.event = ev;
    s.event_owned = true;
    s.state = SegmentSlotState::Loading;
    ++stats_.owned_events;
    ++stats_.load_calls;
    return true;
}

bool SegmentSlotPool::acquire(uint32_t slot) {
    if (!initialized() || slot >= num_slots_) return false;
    Slot & s = slots_[slot];
    if (s.state == SegmentSlotState::InUse) {
        ++s.refcount;
        s.lru_step = clock_++;
        return true;
    }
    if (s.state != SegmentSlotState::Ready) return false;
    s.state = SegmentSlotState::InUse;
    s.refcount = 1;
    s.lru_step = clock_++;
    return true;
}

bool SegmentSlotPool::release(uint32_t slot) {
    if (!initialized() || slot >= num_slots_) return false;
    Slot & s = slots_[slot];
    if (s.state != SegmentSlotState::InUse || s.refcount == 0) return false;
    if (--s.refcount == 0) {
        s.state = s.pinned ? SegmentSlotState::Pinned
                           : SegmentSlotState::Ready;
        s.lru_step = clock_++;
    }
    return true;
}

bool SegmentSlotPool::releaseAfter(uint32_t slot, void * fence_event) {
    if (!initialized() || slot >= num_slots_) return false;
    Slot & s = slots_[slot];
    if (s.state != SegmentSlotState::InUse || s.refcount == 0) return false;
    if (--s.refcount != 0) return true;  // still rented by another consumer

    if (s.pinned) {
        // Protection wins over retirement; the caller fence is not retained.
        s.state = SegmentSlotState::Pinned;
        s.lru_step = clock_++;
        return true;
    }
    s.state = SegmentSlotState::Evicting;
    s.fence = fence_event;  // caller-owned; pool never destroys it
    ++stats_.retire_calls;
    return true;
}

bool SegmentSlotPool::retire(uint32_t slot, void * fence_event) {
    if (!initialized() || slot >= num_slots_) return false;
    Slot & s = slots_[slot];
    if (s.state != SegmentSlotState::Ready || s.refcount != 0 || s.pinned)
        return false;
    if (s.event != nullptr) return false;
    s.state = SegmentSlotState::Evicting;
    s.fence = fence_event;  // null means immediately reapable at next poll()
    ++stats_.retire_calls;
    return true;
}

bool SegmentSlotPool::pin(uint32_t slot) {
    if (!initialized() || slot >= num_slots_) return false;
    Slot & s = slots_[slot];
    if (s.state == SegmentSlotState::Ready) {
        s.pinned = true;
        s.state = SegmentSlotState::Pinned;
        return true;
    }
    if (s.state == SegmentSlotState::InUse ||
        s.state == SegmentSlotState::Pinned) {
        s.pinned = true;  // InUse stays InUse; release() lands on Pinned
        return true;
    }
    return false;
}

bool SegmentSlotPool::unpin(uint32_t slot) {
    if (!initialized() || slot >= num_slots_) return false;
    Slot & s = slots_[slot];
    if (!s.pinned) return false;
    s.pinned = false;
    if (s.state == SegmentSlotState::Pinned) {
        s.state = SegmentSlotState::Ready;
        s.lru_step = clock_++;
    }
    return true;
}

uint32_t SegmentSlotPool::poll(uint32_t * out_errors) {
    uint32_t transitions = 0;
    uint32_t errors = 0;
    if (!initialized()) {
        if (out_errors) *out_errors = 0;
        return 0;
    }

    for (Slot & s : slots_) {
        if (s.state == SegmentSlotState::Loading) {
            if (s.event == nullptr) continue;
            const int q = backend_->event_query(s.event);
            if (q == 1) {
                releaseOwnedEvent(s);
                s.state = SegmentSlotState::Ready;
                s.lru_step = clock_++;
                ++transitions;
            } else if (q < 0) {
                releaseOwnedEvent(s);
                s.state = SegmentSlotState::Reserved;  // load failed; retry
                ++stats_.event_errors;
                ++errors;
            }
        } else if (s.state == SegmentSlotState::Evicting) {
            // A null fence means the caller already synchronised; otherwise
            // the slot is reaped only once the compute fence completes.
            if (s.fence == nullptr) {
                s.state = SegmentSlotState::Free;
                s.refcount = 0;
                s.pinned = false;
                s.lru_step = 0;
                ++transitions;
            } else {
                const int q = backend_->event_query(s.fence);
                if (q == 1) {
                    s.fence = nullptr;  // caller owns fence events
                    s.state = SegmentSlotState::Free;
                    s.refcount = 0;
                    s.pinned = false;
                    s.lru_step = 0;
                    ++transitions;
                } else if (q < 0) {
                    // Fence state unknown: never recycle (fail-closed).
                    ++stats_.event_errors;
                    ++errors;
                }
            }
        }
    }
    if (out_errors) *out_errors = errors;
    return transitions;
}

uint32_t SegmentSlotPool::inFlightCopies() const {
    uint32_t n = 0;
    for (const Slot & s : slots_) {
        if (s.event != nullptr || s.state == SegmentSlotState::Loading) ++n;
    }
    return n;
}

bool SegmentSlotPool::busy() const {
    if (!initialized()) return false;
    if (stats_.owned_events != 0) return true;
    for (const Slot & s : slots_) {
        if (s.state != SegmentSlotState::Free) return true;
        if (s.event != nullptr || s.fence != nullptr) return true;
    }
    return false;
}

bool SegmentSlotPool::slotInfo(uint32_t slot, SegmentSlotInfo * out) const {
    if (!initialized() || slot >= num_slots_ || !out) return false;
    const Slot & s = slots_[slot];
    out->slot = slot;
    out->state = s.state;
    out->generation = s.generation;
    out->refcount = s.refcount;
    out->pinned = s.pinned;
    out->lru_step = s.lru_step;
    return true;
}

SegmentSlotState SegmentSlotPool::slotState(uint32_t slot) const {
    if (!initialized() || slot >= num_slots_)
        return SegmentSlotState::Free;
    return slots_[slot].state;
}

SegmentPoolStats SegmentSlotPool::stats() const {
    SegmentPoolStats st = stats_;
    st.free_slots = 0;
    st.reserved_slots = 0;
    st.loading_slots = 0;
    st.ready_slots = 0;
    st.in_use_slots = 0;
    st.pinned_slots = 0;
    st.evicting_slots = 0;

    for (const Slot & s : slots_) {
        switch (s.state) {
            case SegmentSlotState::Free:     ++st.free_slots; break;
            case SegmentSlotState::Reserved: ++st.reserved_slots; break;
            case SegmentSlotState::Loading: ++st.loading_slots; break;
            case SegmentSlotState::Ready:    ++st.ready_slots; break;
            case SegmentSlotState::InUse:    ++st.in_use_slots; break;
            case SegmentSlotState::Pinned:   ++st.pinned_slots; break;
            case SegmentSlotState::Evicting: ++st.evicting_slots; break;
            case SegmentSlotState::Count:    break;
        }
    }

    st.owned_events = 0;
    for (const Slot & s : slots_) {
        if (s.event && s.event_owned) ++st.owned_events;
    }
    st.live_bytes = initialized() ? lease_bytes_ : 0;
    return st;
}

// ---------------------------------------------------------------------------
// SegmentTable — thin, error-prefixed wrapper over DoubleBufferTable.
// ---------------------------------------------------------------------------

MemoryStatus SegmentTable::init(const SegmentTableConfig & cfg, VramManager * mgr,
                                IMemoryBackend * backend, void * copy_stream,
                                std::string * err) {
    if (core_.initialized()) {
        if (err) *err = "SegmentTable::init: already initialized";
        return MemoryStatus::AlreadyExists;
    }
    if (cfg.num_experts == 0) {
        if (err) *err = "SegmentTable::init: num_experts must be > 0";
        return MemoryStatus::InvalidArgument;
    }
    std::string core_err;
    const MemoryStatus st = core_.init(cfg.num_experts, mgr, backend,
                                       copy_stream, &core_err);
    if (st != MemoryStatus::Ok) {
        if (err) *err = "SegmentTable::init: " + core_err;
        return st;
    }
    cfg_ = cfg;
    if (err) err->clear();
    return MemoryStatus::Ok;
}

void SegmentTable::shutdown() {
    core_.shutdown();
    cfg_ = SegmentTableConfig{};
}

bool SegmentTable::beginUpdate(std::string * err) {
    std::string core_err;
    if (!core_.beginUpdate(&core_err)) {
        if (err) *err = "SegmentTable::beginUpdate: " + core_err;
        return false;
    }
    if (err) err->clear();
    return true;
}

bool SegmentTable::setEntry(uint32_t expert_id, const SegmentEntry & entry) {
    return core_.setEntry(expert_id, entry);
}

bool SegmentTable::clearEntry(uint32_t expert_id) {
    return core_.clearEntry(expert_id);
}

bool SegmentTable::publishAsync(void ** out_event, std::string * err) {
    std::string core_err;
    if (!core_.publishAsync(out_event, &core_err)) {
        if (err) *err = "SegmentTable::publishAsync: " + core_err;
        return false;
    }
    if (err) err->clear();
    return true;
}

bool SegmentTable::commitGeneration(void * compute_fence_event,
                                     std::string * err) {
    std::string core_err;
    if (!core_.commitGeneration(compute_fence_event, &core_err)) {
        if (err) *err = "SegmentTable::commitGeneration: " + core_err;
        return false;
    }
    if (err) err->clear();
    return true;
}

}  // namespace si::memory
