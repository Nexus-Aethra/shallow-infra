// VramPagePool implementation — see include/shallow_infra/memory/vram_page_pool.hpp.
//
// Physical-only HBM page pool: no PageKey authority, no LRU/victim policy.
#include "shallow_infra/memory/vram_page_pool.hpp"

#include <limits>

namespace si::memory {

namespace {

constexpr uint32_t kDefaultAlignment = 256;

bool isPowerOfTwo(size_t v) { return v != 0 && (v & (v - 1)) == 0; }

bool alignUp(size_t v, size_t a, size_t * out) {
    if (!isPowerOfTwo(a)) return false;
    if (v > std::numeric_limits<size_t>::max() - (a - 1)) return false;
    *out = (v + a - 1) / a * a;
    return true;
}

}  // namespace

VramPagePool::~VramPagePool() { shutdown(); }

MemoryStatus VramPagePool::init(const PagePoolConfig & cfg, VramManager * mgr,
                                IMemoryBackend * backend, void * copy_stream,
                                std::string * err) {
    auto fail = [&](MemoryStatus st, const char * msg) {
        if (err) *err = std::string("VramPagePool::init: ") + msg;
        return st;
    };
    if (initialized()) return fail(MemoryStatus::AlreadyExists, "already initialized");
    if (!mgr || !backend) return fail(MemoryStatus::InvalidArgument, "null manager/backend");
    if (!mgr->initialized()) return fail(MemoryStatus::NotInitialized, "VramManager not initialized");
    if (cfg.num_pages == 0) return fail(MemoryStatus::InvalidArgument, "num_pages must be > 0");
    if (cfg.page_bytes == 0) return fail(MemoryStatus::InvalidArgument, "page_bytes must be > 0");
    const size_t alignment = cfg.alignment ? cfg.alignment : kDefaultAlignment;
    if (!isPowerOfTwo(alignment))
        return fail(MemoryStatus::InvalidArgument, "alignment must be a power of two");
    if (cfg.page_bytes % alignment != 0)
        return fail(MemoryStatus::InvalidArgument, "page_bytes must be a multiple of alignment");
    if (cfg.page_bytes > std::numeric_limits<size_t>::max() / cfg.num_pages)
        return fail(MemoryStatus::InvalidArgument, "num_pages * page_bytes overflows");
    const size_t arena_bytes = static_cast<size_t>(cfg.num_pages) * cfg.page_bytes;
    const size_t gen_bytes = static_cast<size_t>(cfg.num_pages) * sizeof(uint32_t);
    size_t arena_span = 0;
    if (!alignUp(arena_bytes, alignment, &arena_span))
        return fail(MemoryStatus::InvalidArgument, "arena size overflow");
    if (arena_span > std::numeric_limits<size_t>::max() - gen_bytes)
        return fail(MemoryStatus::InvalidArgument, "arena + generation table overflows");
    const size_t total = arena_span + gen_bytes;

    // Single ledger: carve one lease from the instance-held VramManager pool 0.
    const uint64_t lease = mgr->alloc_in_pool(0, Owner::PageManager,
                                               Purpose::KVCachePages, 0, total,
                                               alignment);
    if (lease == 0) return fail(MemoryStatus::AllocFailed, "VramManager arena lease failed");
    Lease info;
    if (!mgr->lease_info(lease, &info) || info.ptr == nullptr) {
        mgr->release_now(lease);
        return fail(MemoryStatus::Internal, "lease info unavailable");
    }

    auto * base = static_cast<uint8_t *>(info.ptr);
    void * gen = base + arena_span;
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
    gen_host_.assign(cfg.num_pages, 0);
    num_pages_ = cfg.num_pages;
    page_bytes_ = cfg.page_bytes;
    arena_span_ = arena_span;
    gen_bytes_ = gen_bytes;
    lease_bytes_ = total;
    slots_.assign(cfg.num_pages, Slot{});
    stats_ = PagePoolStats{};
    stats_.free_pages = cfg.num_pages;
    stats_.live_bytes = total;
    if (err) err->clear();
    return MemoryStatus::Ok;
}

void VramPagePool::resetState() {
    arena_ = nullptr;
    gen_dev_ = nullptr;
    gen_host_.clear();
    num_pages_ = 0;
    page_bytes_ = 0;
    arena_span_ = 0;
    gen_bytes_ = 0;
    lease_bytes_ = 0;
    slots_.clear();
    stats_ = PagePoolStats{};
}

void VramPagePool::shutdown() {
    if (backend_) {
        for (Slot & s : slots_) {
            releaseOwnedEvent(s);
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

void * VramPagePool::pagePtr(uint32_t phys) const {
    if (!arena_ || phys >= num_pages_) return nullptr;
    return static_cast<uint8_t *>(arena_) + static_cast<size_t>(phys) * page_bytes_;
}

bool VramPagePool::publishGeneration(uint32_t phys, uint32_t generation) {
    if (!backend_ || phys >= num_pages_) return false;
    gen_host_[phys] = generation;
    // Ordered 4-byte H2D on the copy stream; the return value is checked so a
    // failed publish can never leave the host/device generation words split.
    return backend_->h2d(&gen_dev_[phys], &gen_host_[phys], sizeof(uint32_t),
                         copy_stream_);
}

uint32_t VramPagePool::allocPage() {
    if (!initialized()) return kInvalidPage;
    ++stats_.alloc_calls;
    uint32_t phys = kInvalidPage;
    for (uint32_t i = 0; i < num_pages_; ++i) {
        if (slots_[i].state == PageState::Free) {
            phys = i;
            break;
        }
    }
    if (phys == kInvalidPage) return kInvalidPage;  // authority retires first

    Slot & s = slots_[phys];
    const uint32_t old_gen = s.generation;
    const uint32_t new_gen = old_gen + 1;
    if (!publishGeneration(phys, new_gen)) {
        // Fail-closed: roll back the host generation so host/device stay equal.
        gen_host_[phys] = old_gen;
        ++stats_.copy_failures;
        return kInvalidPage;
    }
    s.generation = new_gen;
    s.state = PageState::Reserved;
    s.refcount = 0;
    s.pinned = false;
    s.dirty = false;
    s.tainted = false;
    s.event = nullptr;
    s.event_owned = false;
    s.fence = nullptr;
    ++stats_.generation_bumps;
    return phys;
}

bool VramPagePool::beginLoad(uint32_t phys, const void * host_src, size_t bytes) {
    if (!initialized() || phys >= num_pages_ || !host_src) return false;
    if (bytes == 0 || bytes > page_bytes_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Reserved && s.state != PageState::Ready) return false;
    // P1-4: fail-closed on dirty READY (never silently overwrite dirty data;
    // spill first or explicit authority discard()).
    if (s.dirty) return false;
    if (s.tainted) return false;
    if (s.event != nullptr || s.fence != nullptr) return false;

    void * ev = backend_->event_create(false);
    if (!ev) {
        ++stats_.event_errors;
        return false;
    }
    if (!backend_->h2d(pagePtr(phys), host_src, bytes, copy_stream_)) {
        backend_->event_destroy(ev);
        ++stats_.copy_failures;
        return false;
    }
    if (!backend_->event_record(ev, copy_stream_)) {
        // The copy may already be queued without a tracking event: quiesce the
        // stream on this error path before rolling the state back.
        backend_->event_destroy(ev);
        if (!quiesceStream()) s.tainted = true;  // fail-closed: never reuse
        ++stats_.event_errors;
        return false;
    }
    s.event = ev;
    s.event_owned = true;
    s.state = PageState::Loading;
    ++stats_.load_calls;
    ++stats_.owned_events;
    return true;
}

bool VramPagePool::beginSpill(uint32_t phys, void * host_dst, size_t bytes) {
    if (!initialized() || phys >= num_pages_ || !host_dst) return false;
    if (bytes == 0 || bytes > page_bytes_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Ready || s.refcount != 0 || s.pinned) return false;
    if (s.tainted) return false;
    if (s.event != nullptr || s.fence != nullptr) return false;

    void * ev = backend_->event_create(false);
    if (!ev) {
        ++stats_.event_errors;
        return false;
    }
    if (!backend_->d2h(host_dst, pagePtr(phys), bytes, copy_stream_)) {
        backend_->event_destroy(ev);
        ++stats_.copy_failures;
        return false;
    }
    if (!backend_->event_record(ev, copy_stream_)) {
        backend_->event_destroy(ev);
        if (!quiesceStream()) s.tainted = true;
        ++stats_.event_errors;
        return false;
    }
    s.event = ev;
    s.event_owned = true;
    s.state = PageState::Spilling;
    ++stats_.spill_calls;
    ++stats_.owned_events;
    return true;
}

bool VramPagePool::acquire(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state == PageState::InUse) {
        ++s.refcount;
        return true;
    }
    if (s.state != PageState::Ready) return false;
    s.state = PageState::InUse;
    s.refcount = 1;
    return true;
}

bool VramPagePool::release(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::InUse || s.refcount == 0) return false;
    if (--s.refcount == 0)
        s.state = s.pinned ? PageState::Pinned : PageState::Ready;
    return true;
}

bool VramPagePool::releaseAfter(uint32_t phys, void * fence_event) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::InUse || s.refcount == 0) return false;
    if (s.refcount == 1 && !s.pinned && s.dirty) {
        ++stats_.dirty_retire_rejected;  // writeback required first
        return false;
    }
    if (--s.refcount != 0) return true;
    if (s.pinned) {
        s.state = PageState::Pinned;  // protection wins; fence not retained
        return true;
    }
    s.state = PageState::Evicting;
    s.fence = fence_event;  // caller-owned; never destroyed by the pool
    ++stats_.retire_calls;
    return true;
}

bool VramPagePool::retire(uint32_t phys, void * fence_event) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Ready || s.refcount != 0 || s.pinned) return false;
    if (s.event != nullptr || s.fence != nullptr || s.tainted) return false;
    if (s.dirty) {
        ++stats_.dirty_retire_rejected;  // fail-closed until writeback
        return false;
    }
    s.state = PageState::Evicting;
    s.fence = fence_event;
    ++stats_.retire_calls;
    return true;
}

bool VramPagePool::discard(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Ready || s.refcount != 0 || s.pinned) return false;
    if (s.event != nullptr || s.fence != nullptr || s.tainted) return false;
    // Explicit authority discard (drops dirty content without writeback).
    s.state = PageState::Free;
    s.dirty = false;
    s.refcount = 0;
    s.pinned = false;
    return true;
}

bool VramPagePool::markDirty(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Ready && s.state != PageState::InUse) return false;
    s.dirty = true;
    return true;
}

bool VramPagePool::pin(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state == PageState::Ready) {
        s.pinned = true;
        s.state = PageState::Pinned;
        return true;
    }
    if (s.state == PageState::InUse || s.state == PageState::Pinned) {
        s.pinned = true;
        return true;
    }
    return false;
}

bool VramPagePool::unpin(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (!s.pinned) return false;
    s.pinned = false;
    if (s.state == PageState::Pinned) s.state = PageState::Ready;
    return true;
}

bool VramPagePool::quiesceStream() noexcept {
    if (!backend_) return true;
    if (!backend_->stream_sync(copy_stream_)) {
        ++stats_.event_errors;
        return false;
    }
    return true;
}

void VramPagePool::releaseOwnedEvent(Slot & s) {
    if (s.event && s.event_owned && backend_) {
        backend_->event_destroy(s.event);
        if (stats_.owned_events > 0) --stats_.owned_events;
    }
    s.event = nullptr;
    s.event_owned = false;
}

uint32_t VramPagePool::poll(uint32_t * out_errors) {
    uint32_t completed = 0;
    uint32_t errors = 0;
    if (!initialized()) {
        if (out_errors) *out_errors = 0;
        return 0;
    }
    for (uint32_t i = 0; i < num_pages_; ++i) {
        Slot & s = slots_[i];
        if (s.state == PageState::Loading && s.event != nullptr) {
            const int q = backend_->event_query(s.event);
            if (q == 1) {
                releaseOwnedEvent(s);
                s.state = PageState::Ready;
                ++completed;
            } else if (q < 0) {
                releaseOwnedEvent(s);
                s.state = PageState::Reserved;  // load failed; data invalid
                ++stats_.event_errors;
                ++errors;
            }
        } else if (s.state == PageState::Spilling && s.event != nullptr) {
            const int q = backend_->event_query(s.event);
            if (q == 1) {
                releaseOwnedEvent(s);
                s.state = PageState::Ready;
                s.dirty = false;
                ++completed;
            } else if (q < 0) {
                releaseOwnedEvent(s);
                s.state = PageState::Ready;  // dirty kept (fail-closed)
                ++stats_.event_errors;
                ++errors;
            }
        } else if (s.state == PageState::Evicting) {
            if (s.fence == nullptr) {
                s.state = PageState::Free;
                s.refcount = 0;
                s.pinned = false;
                s.dirty = false;
                ++completed;
            } else {
                const int q = backend_->event_query(s.fence);
                if (q == 1) {
                    s.fence = nullptr;  // caller owns the fence event
                    s.state = PageState::Free;
                    s.refcount = 0;
                    s.pinned = false;
                    s.dirty = false;
                    ++completed;
                } else if (q < 0) {
                    // Cannot recycle: the compute fence state is unknown.
                    ++stats_.event_errors;
                    ++errors;
                }
            }
        }
    }
    if (out_errors) *out_errors = errors;
    return completed;
}

uint32_t VramPagePool::inFlightCopies() const {
    uint32_t n = 0;
    for (const Slot & s : slots_) {
        if (s.event != nullptr || s.state == PageState::Loading ||
            s.state == PageState::Spilling)
            ++n;
    }
    return n;
}

bool VramPagePool::busy() const {
    if (!initialized()) return false;
    if (stats_.owned_events != 0) return true;
    for (const Slot & s : slots_) {
        if (s.state != PageState::Free) return true;
        if (s.event != nullptr || s.fence != nullptr) return true;
    }
    return false;
}

bool VramPagePool::pageInfo(uint32_t phys, PageInfo * out) const {
    if (!initialized() || phys >= num_pages_ || !out) return false;
    const Slot & s = slots_[phys];
    out->phys = phys;
    out->state = s.state;
    out->generation = s.generation;
    out->refcount = s.refcount;
    out->pinned = s.pinned;
    out->dirty = s.dirty;
    return true;
}

PageState VramPagePool::pageState(uint32_t phys) const {
    if (!initialized() || phys >= num_pages_) return PageState::Free;
    return slots_[phys].state;
}

PagePoolStats VramPagePool::stats() const {
    PagePoolStats st = stats_;
    st.free_pages = st.reserved_pages = st.loading_pages = st.ready_pages = 0;
    st.in_use_pages = st.pinned_pages = st.spilling_pages = st.evicting_pages = 0;
    for (const Slot & s : slots_) {
        switch (s.state) {
            case PageState::Free: ++st.free_pages; break;
            case PageState::Reserved: ++st.reserved_pages; break;
            case PageState::Loading: ++st.loading_pages; break;
            case PageState::Ready: ++st.ready_pages; break;
            case PageState::InUse: ++st.in_use_pages; break;
            case PageState::Pinned: ++st.pinned_pages; break;
            case PageState::Spilling: ++st.spilling_pages; break;
            case PageState::Evicting: ++st.evicting_pages; break;
            case PageState::Count: break;
        }
    }
    st.owned_events = 0;
    for (const Slot & s : slots_) {
        if (s.event && s.event_owned) ++st.owned_events;
    }
    st.live_bytes = initialized() ? lease_bytes_ : 0;
    return st;
}

}  // namespace si::memory
