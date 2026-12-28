// SegmentSlotPool + SegmentTable implementation — see
// include/shallow_infra/memory/segment_table.hpp.
//
// Control-plane only: allocation/eviction, async copy tracking and the
// double-buffered table publish/commit state machine.  All hot-path data
// access is direct device pointers; no per-token host calls live here.
#include "shallow_infra/memory/segment_table.hpp"

namespace si::memory {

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

bool SegmentSlotPool::init(const SegmentPoolConfig & cfg, IMemoryBackend * backend,
                           void * copy_stream, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "SegmentSlotPool::init: " + m;
        return false;
    };
    if (backend_ != nullptr) return fail("already initialized");
    if (!backend) return fail("null backend");
    if (cfg.num_slots == 0) return fail("num_slots must be > 0");
    if (cfg.slot_bytes == 0) return fail("slot_bytes must be > 0");

    const uint32_t alignment = cfg.alignment ? cfg.alignment : 256u;
    if (cfg.slot_bytes % alignment != 0)
        return fail("slot_bytes must be a multiple of alignment");

    const size_t gen_bytes =
        static_cast<size_t>(cfg.num_slots) * sizeof(uint32_t);
    arena_bytes_ = static_cast<size_t>(cfg.num_slots) * cfg.slot_bytes;

    void * arena = backend->device_alloc(arena_bytes_);
    if (!arena) return fail("device_alloc slot arena failed");

    void * gen = backend->device_alloc(gen_bytes);
    if (!gen) {
        backend->device_free(arena, arena_bytes_);
        arena_bytes_ = 0;
        return fail("device_alloc generation table failed");
    }

    backend_ = backend;
    copy_stream_ = copy_stream;
    arena_ = arena;
    gen_dev_ = static_cast<uint32_t *>(gen);
    num_slots_ = cfg.num_slots;
    slot_bytes_ = cfg.slot_bytes;

    gen_host_.assign(num_slots_, 0);
    // Device-side generation words start at zero (no host dereference of a
    // device pointer; the backend's memset covers real and mock backends).
    if (!backend_->memset_device(gen_dev_, 0, gen_bytes, copy_stream_)) {
        backend_->device_free(gen_dev_, gen_bytes);
        backend_->device_free(arena_, arena_bytes_);
        arena_ = nullptr;
        gen_dev_ = nullptr;
        arena_bytes_ = 0;
        num_slots_ = 0;
        slot_bytes_ = 0;
        backend_ = nullptr;
        return fail("generation table memset failed");
    }

    slots_.assign(num_slots_, Slot{});
    stats_ = SegmentPoolStats{};
    stats_.free_slots = num_slots_;
    clock_ = 1;
    return true;
}

void SegmentSlotPool::shutdown() {
    if (backend_) {
        // Owned copy events die with the pool.  Caller-owned fence events are
        // intentionally left for the caller to destroy.
        for (Slot & s : slots_) {
            if (s.event && s.event_owned) {
                backend_->event_destroy(s.event);
                s.event = nullptr;
                s.event_owned = false;
            }
        }
    }
    if (backend_ && arena_) backend_->device_free(arena_, arena_bytes_);
    if (backend_ && gen_dev_) {
        backend_->device_free(
            gen_dev_, static_cast<size_t>(num_slots_) * sizeof(uint32_t));
    }
    arena_ = nullptr;
    gen_dev_ = nullptr;
    gen_host_.clear();
    slots_.clear();
    num_slots_ = 0;
    slot_bytes_ = 0;
    arena_bytes_ = 0;
    copy_stream_ = nullptr;
    backend_ = nullptr;
    clock_ = 1;
    stats_ = SegmentPoolStats{};
}

void * SegmentSlotPool::slotPtr(uint32_t slot) const {
    if (!arena_ || slot >= num_slots_) return nullptr;
    return static_cast<uint8_t *>(arena_) +
           static_cast<size_t>(slot) * slot_bytes_;
}

bool SegmentSlotPool::eventReady(void * ev) const {
    if (!ev || !backend_) return false;
    return backend_->event_query(ev) == 1;
}

void SegmentSlotPool::releaseOwnedEvent(Slot & s) {
    if (s.event && s.event_owned && backend_) {
        backend_->event_destroy(s.event);
        if (stats_.owned_events > 0) --stats_.owned_events;
    }
    s.event = nullptr;
    s.event_owned = false;
}

void SegmentSlotPool::setGeneration(uint32_t slot, uint32_t generation) {
    gen_host_[slot] = generation;
    // Control-plane, low frequency: publish the generation word so kernels
    // read it through device memory (async 4-byte H2D on the copy stream).
    backend_->h2d(&gen_dev_[slot], &gen_host_[slot], sizeof(uint32_t),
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

void SegmentSlotPool::resetSlotForAlloc(uint32_t slot) {
    Slot & s = slots_[slot];
    s.state = SegmentSlotState::Reserved;
    s.generation += 1;
    s.refcount = 0;
    s.pinned = false;
    s.lru_step = clock_++;
    s.event = nullptr;
    s.event_owned = false;
    s.fence = nullptr;
    setGeneration(slot, s.generation);
    ++stats_.generation_bumps;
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
        const Slot & v = slots_[slot];
        ++stats_.evict_calls;
        if (out_evicted) {
            out_evicted->slot = slot;
            out_evicted->generation = v.generation;
        }
    }

    resetSlotForAlloc(slot);
    return slot;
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
    if (backend_->h2d(dst, host_src, bytes, copy_stream_) != true)
        return false;

    void * ev = backend_->event_create(false);
    if (!ev) return false;
    if (!backend_->event_record(ev, copy_stream_)) {
        backend_->event_destroy(ev);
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

size_t SegmentSlotPool::poll() {
    if (!initialized()) return 0;
    size_t transitions = 0;

    for (Slot & s : slots_) {
        if (s.state == SegmentSlotState::Loading) {
            if (s.event != nullptr && eventReady(s.event)) {
                releaseOwnedEvent(s);
                s.state = SegmentSlotState::Ready;
                s.lru_step = clock_++;
                ++transitions;
            }
        } else if (s.state == SegmentSlotState::Evicting) {
            // A null fence means the caller already synchronised; otherwise
            // the slot is reaped only once the compute fence completes.
            if (s.fence == nullptr || eventReady(s.fence)) {
                s.fence = nullptr;  // caller owns fence events
                s.state = SegmentSlotState::Free;
                s.refcount = 0;
                s.pinned = false;
                s.lru_step = 0;
                ++transitions;
            }
        }
    }
    return transitions;
}

uint32_t SegmentSlotPool::inFlightCopies() const {
    uint32_t n = 0;
    for (const Slot & s : slots_) {
        if (s.event != nullptr || s.state == SegmentSlotState::Loading) ++n;
    }
    return n;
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

    st.live_bytes = initialized()
        ? arena_bytes_ + static_cast<size_t>(num_slots_) * sizeof(uint32_t)
        : 0;
    return st;
}

// ---------------------------------------------------------------------------
// SegmentTable — thin, error-prefixed wrapper over DoubleBufferTable.
// ---------------------------------------------------------------------------

bool SegmentTable::init(const SegmentTableConfig & cfg, IMemoryBackend * backend,
                       void * copy_stream, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "SegmentTable::init: " + m;
        return false;
    };
    if (core_.initialized()) return fail("already initialized");
    if (cfg.num_experts == 0) return fail("num_experts must be > 0");

    std::string core_err;
    if (!core_.init(cfg.num_experts, backend, copy_stream, &core_err))
        return fail(core_err);

    cfg_ = cfg;
    if (err) err->clear();
    return true;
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
