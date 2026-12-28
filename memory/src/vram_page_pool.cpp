// VramPagePool implementation — see include/shallow_infra/memory/vram_page_pool.hpp.
#include "shallow_infra/memory/vram_page_pool.hpp"

#include <algorithm>
#include <cstring>

namespace si::memory {

VramPagePool::~VramPagePool() { shutdown(); }

bool VramPagePool::init(const PagePoolConfig & cfg, IMemoryBackend * backend,
                        void * copy_stream, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "VramPagePool::init: " + m;
        return false;
    };
    if (backend_ != nullptr) return fail("already initialized");
    if (!backend) return fail("null backend");
    if (cfg.num_pages == 0) return fail("num_pages must be > 0");
    if (cfg.page_bytes == 0) return fail("page_bytes must be > 0");

    const size_t align = cfg.alignment ? cfg.alignment : 256;
    if (cfg.page_bytes % align != 0)
        return fail("page_bytes must be a multiple of alignment");

    arena_bytes_ = static_cast<size_t>(cfg.num_pages) * cfg.page_bytes;
    void * arena = backend->device_alloc(arena_bytes_);
    if (!arena) return fail("device_alloc arena failed");
    uint32_t * gen = static_cast<uint32_t *>(backend->device_alloc(
        static_cast<size_t>(cfg.num_pages) * sizeof(uint32_t)));
    if (!gen) {
        backend->device_free(arena, arena_bytes_);
        return fail("device_alloc generation table failed");
    }

    backend_ = backend;
    copy_stream_ = copy_stream;
    arena_ = arena;
    gen_dev_ = gen;
    num_pages_ = cfg.num_pages;
    page_bytes_ = cfg.page_bytes;
    gen_host_.assign(num_pages_, 0);
    std::memset(gen_dev_, 0, static_cast<size_t>(num_pages_) * sizeof(uint32_t));
    slots_.assign(num_pages_, Slot{});
    protected_sessions_.clear();
    stats_ = PagePoolStats{};
    stats_.free_pages = num_pages_;
    clock_ = 1;
    return true;
}

void VramPagePool::shutdown() {
    if (backend_) {
        // Owned copy events die with the pool; caller-owned fences are NOT
        // destroyed here (caller responsibility) and are not double-freed.
        for (Slot & s : slots_)
            if (s.event && s.event_owned) {
                backend_->event_destroy(s.event);
                if (stats_.owned_events > 0) --stats_.owned_events;
                s.event = nullptr;
                s.event_owned = false;
            }
    }
    if (backend_ && arena_) backend_->device_free(arena_, arena_bytes_);
    if (backend_ && gen_dev_)
        backend_->device_free(gen_dev_,
                              static_cast<size_t>(num_pages_) * sizeof(uint32_t));
    arena_ = nullptr;
    gen_dev_ = nullptr;
    gen_host_.clear();
    slots_.clear();
    protected_sessions_.clear();
    num_pages_ = 0;
    page_bytes_ = 0;
    arena_bytes_ = 0;
    backend_ = nullptr;
    copy_stream_ = nullptr;
    stats_ = PagePoolStats{};
}

void * VramPagePool::pagePtr(uint32_t phys) const {
    if (!arena_ || phys >= num_pages_) return nullptr;
    return static_cast<uint8_t *>(arena_) + static_cast<size_t>(phys) * page_bytes_;
}

bool VramPagePool::eventReady(void * ev) const {
    if (!ev || !backend_) return false;
    return backend_->event_query(ev) == 1;
}

void VramPagePool::releaseOwnedEvent(Slot & s) {
    if (s.event && s.event_owned && backend_) {
        backend_->event_destroy(s.event);
        if (stats_.owned_events > 0) --stats_.owned_events;
    }
    s.event = nullptr;
    s.event_owned = false;
}

void VramPagePool::setGeneration(uint32_t phys, uint32_t gen) {
    gen_host_[phys] = gen;
    // Control-plane, low frequency: publish the generation word so kernels see
    // it through device memory (async H2D on the copy stream, FIFO-ordered
    // before any later PTE publish on the same stream).
    backend_->h2d(&gen_dev_[phys], &gen_host_[phys], sizeof(uint32_t), copy_stream_);
}

bool VramPagePool::sessionProtected(uint32_t session_id) const {
    return std::find(protected_sessions_.begin(), protected_sessions_.end(),
                     session_id) != protected_sessions_.end();
}

void VramPagePool::setSessionProtected(uint32_t session_id, bool on) {
    auto it = std::find(protected_sessions_.begin(), protected_sessions_.end(),
                        session_id);
    if (on && it == protected_sessions_.end())
        protected_sessions_.push_back(session_id);
    if (!on && it != protected_sessions_.end())
        protected_sessions_.erase(it);
}

bool VramPagePool::chooseVictim(uint32_t * out_phys) const {
    bool found = false;
    uint32_t best = kInvalidPage;
    uint64_t best_step = 0;
    for (uint32_t i = 0; i < num_pages_; ++i) {
        const Slot & s = slots_[i];
        if (s.state != PageState::Ready) continue;  // LOADING/IN_USE/... immune
        if (s.refcount != 0) continue;
        if (s.pinned) continue;
        if (s.dirty) continue;  // fail-closed: dirty needs explicit writeback
        if (sessionProtected(s.key.session_id)) continue;
        if (s.event || s.fence) continue;  // still fenced
        if (!found || s.lru_step < best_step) {
            found = true;
            best = i;
            best_step = s.lru_step;
        }
    }
    if (found && out_phys) *out_phys = best;
    return found;
}

void VramPagePool::resetPageForAlloc(uint32_t phys, const PageKey & key) {
    Slot & s = slots_[phys];
    s.state = PageState::Reserved;
    s.key = key;
    s.generation += 1;
    s.refcount = 0;
    s.pinned = false;
    s.dirty = false;
    s.lru_step = clock_++;
    s.event = nullptr;
    s.event_owned = false;
    s.fence = nullptr;
    setGeneration(phys, s.generation);
    ++stats_.generation_bumps;
}

uint32_t VramPagePool::allocPage(const PageKey & key, EvictedPage * out_evicted) {
    if (!initialized()) return kInvalidPage;
    ++stats_.alloc_calls;
    uint32_t phys = kInvalidPage;
    for (uint32_t i = 0; i < num_pages_; ++i) {
        if (slots_[i].state == PageState::Free) {
            phys = i;
            break;
        }
    }
    if (phys == kInvalidPage) {
        if (!chooseVictim(&phys)) {
            // No clean victim: dirty READY pages are NOT dropped implicitly.
            // Count them so callers can observe the pressure and spill first.
            for (uint32_t i = 0; i < num_pages_; ++i) {
                const Slot & s = slots_[i];
                if (s.state == PageState::Ready && s.refcount == 0 &&
                    !s.pinned && s.dirty && !sessionProtected(s.key.session_id) &&
                    !s.event && !s.fence)
                    ++stats_.dirty_victims_skipped;
            }
            return kInvalidPage;
        }
        const Slot & v = slots_[phys];
        ++stats_.evict_calls;
        if (out_evicted) {
            out_evicted->key = v.key;
            out_evicted->generation = v.generation;
        }
    }
    resetPageForAlloc(phys, key);
    return phys;
}

uint32_t VramPagePool::findPage(const PageKey & key) const {
    for (uint32_t i = 0; i < num_pages_; ++i) {
        const Slot & s = slots_[i];
        if (s.state != PageState::Free && s.key == key) return i;
    }
    return kInvalidPage;
}

bool VramPagePool::beginLoad(uint32_t phys, const void * host_src, size_t bytes) {
    if (!initialized() || phys >= num_pages_ || !host_src) return false;
    if (bytes == 0 || bytes > page_bytes_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Reserved && s.state != PageState::Ready) return false;
    if (s.event || s.fence) return false;
    if (s.state == PageState::Ready && (s.refcount != 0 || s.pinned || s.dirty))
        return false;  // never overwrite live/unwritten page content
    if (backend_->h2d(pagePtr(phys), host_src, bytes, copy_stream_) != true)
        return false;
    void * ev = backend_->event_create(false);
    if (!ev) return false;
    if (!backend_->event_record(ev, copy_stream_)) {
        backend_->event_destroy(ev);
        return false;
    }
    s.event = ev;
    s.event_owned = true;
    s.state = PageState::Loading;
    s.dirty = false;
    ++stats_.owned_events;
    ++stats_.load_calls;
    return true;
}

bool VramPagePool::beginSpill(uint32_t phys, void * host_dst, size_t bytes) {
    if (!initialized() || phys >= num_pages_ || !host_dst) return false;
    if (bytes == 0 || bytes > page_bytes_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Ready || s.refcount != 0 || s.pinned) return false;
    if (s.event || s.fence) return false;
    if (sessionProtected(s.key.session_id)) return false;
    if (backend_->d2h(host_dst, pagePtr(phys), bytes, copy_stream_) != true)
        return false;
    void * ev = backend_->event_create(false);
    if (!ev) return false;
    if (!backend_->event_record(ev, copy_stream_)) {
        backend_->event_destroy(ev);
        return false;
    }
    s.event = ev;
    s.event_owned = true;
    s.state = PageState::Spilling;
    ++stats_.owned_events;
    ++stats_.spill_calls;
    return true;
}

bool VramPagePool::acquire(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state == PageState::InUse) {
        ++s.refcount;
        s.lru_step = clock_++;
        return true;
    }
    if (s.state != PageState::Ready) return false;
    s.state = PageState::InUse;
    s.refcount = 1;
    s.lru_step = clock_++;
    return true;
}

bool VramPagePool::release(uint32_t phys) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::InUse && s.state != PageState::Evicting) return false;
    if (s.refcount == 0) return false;
    if (--s.refcount == 0) {
        s.state = s.pinned ? PageState::Pinned : PageState::Ready;
        s.lru_step = clock_++;
    }
    return true;
}

bool VramPagePool::releaseAfter(uint32_t phys, void * fence_event) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::InUse) return false;
    if (s.refcount == 0) return false;
    if (s.refcount > 1) {
        --s.refcount;
        return true;  // still rented by another consumer
    }
    if (s.pinned) {
        s.refcount = 0;
        s.state = PageState::Pinned;
        return true;
    }
    if (s.dirty) {
        // Fail-closed: refuse to schedule recycle of modified data.  Caller
        // must writeback (beginSpill -> poll) before dropping the last lease.
        ++stats_.dirty_retire_rejected;
        return false;
    }
    s.refcount = 0;
    s.state = PageState::Evicting;
    s.fence = fence_event;
    ++stats_.retire_calls;
    return true;
}

bool VramPagePool::retire(uint32_t phys, void * fence_event) {
    if (!initialized() || phys >= num_pages_) return false;
    Slot & s = slots_[phys];
    if (s.state != PageState::Ready || s.refcount != 0 || s.pinned) return false;
    if (s.event) return false;
    if (s.dirty) {
        ++stats_.dirty_retire_rejected;
        return false;
    }
    s.state = PageState::Evicting;
    s.fence = fence_event;
    ++stats_.retire_calls;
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

size_t VramPagePool::poll() {
    if (!initialized()) return 0;
    size_t transitions = 0;
    for (uint32_t i = 0; i < num_pages_; ++i) {
        Slot & s = slots_[i];
        if (s.state == PageState::Loading) {
            if (s.event && eventReady(s.event)) {
                releaseOwnedEvent(s);
                s.state = PageState::Ready;
                s.lru_step = clock_++;
                ++transitions;
            }
        } else if (s.state == PageState::Spilling) {
            if (s.event && eventReady(s.event)) {
                releaseOwnedEvent(s);
                s.state = PageState::Ready;
                s.dirty = false;  // writeback complete
                s.lru_step = clock_++;
                ++transitions;
            }
        } else if (s.state == PageState::Evicting) {
            if (s.fence == nullptr || eventReady(s.fence)) {
                s.fence = nullptr;  // caller owns fence events
                s.state = PageState::Free;
                s.key = PageKey{};
                s.refcount = 0;
                s.pinned = false;
                s.dirty = false;
                ++transitions;
            }
        }
    }
    return transitions;
}

uint32_t VramPagePool::inFlightCopies() const {
    uint32_t n = 0;
    for (const Slot & s : slots_)
        if (s.event != nullptr || s.state == PageState::Loading ||
            s.state == PageState::Spilling)
            ++n;
    return n;
}

bool VramPagePool::pageInfo(uint32_t phys, PageInfo * out) const {
    if (!initialized() || phys >= num_pages_ || !out) return false;
    const Slot & s = slots_[phys];
    out->phys = phys;
    out->state = s.state;
    out->key = s.key;
    out->generation = s.generation;
    out->refcount = s.refcount;
    out->pinned = s.pinned;
    out->dirty = s.dirty;
    out->lru_step = s.lru_step;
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
            default: break;
        }
    }
    st.live_bytes = initialized()
                        ? arena_bytes_ + static_cast<size_t>(num_pages_) * sizeof(uint32_t)
                        : 0;
    return st;
}

}  // namespace si::memory