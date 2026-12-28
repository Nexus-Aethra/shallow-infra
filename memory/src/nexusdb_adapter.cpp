// VramBackendAdapter — see include/shallow_infra/memory/nexusdb_adapter.hpp.
#include "shallow_infra/memory/nexusdb_adapter.hpp"
#include "shallow_infra/memory/driver_memory_backend.hpp"

#include <cstring>

namespace si::memory {

namespace {
constexpr uint32_t kTierHbm = SI_VRAM_TIER_HBM;
constexpr uint32_t kTierHostRam = SI_VRAM_TIER_HOST_RAM;
constexpr size_t kAdapterAlign = 256;
}  // namespace

VramBackendAdapter::~VramBackendAdapter() { (void)shutdown(); }

MemoryStatus VramBackendAdapter::init(VramManager * mgr, IMemoryBackend * backend,
                                      void * copy_stream, std::string * err) {
    auto fail = [&](MemoryStatus st, const char * m) {
        if (err) *err = std::string("VramBackendAdapter::init: ") + m;
        return st;
    };
    if (initialized()) return fail(MemoryStatus::AlreadyExists, "already initialized");
    if (!mgr || !backend) return fail(MemoryStatus::InvalidArgument, "null manager/backend");
    if (!mgr->initialized())
        return fail(MemoryStatus::NotInitialized, "VramManager not initialized");
    mgr_ = mgr;
    backend_ = backend;
    copy_stream_ = copy_stream;
    slots_.clear();
    pending_.clear();
    trackers_.clear();
    next_fence_ = 1;
    live_bytes_ = 0;
    copy_calls_ = copy_errors_ = fence_errors_ = 0;
    callback_exceptions_ = 0;
    std::memset(&ops_, 0, sizeof(ops_));
    ops_.abi_version = SI_VRAM_BACKEND_ABI_VERSION;
    ops_.reserved0 = 0;
    ops_.user_data = this;
    ops_.allocate = &cbAllocate;
    ops_.deallocate = &cbDeallocate;
    ops_.read_slot = &cbReadSlot;
    ops_.write_slot = &cbWriteSlot;
    ops_.begin_copy = &cbBeginCopy;
    ops_.poll_fence = &cbPollFence;
    if (err) err->clear();
    return MemoryStatus::Ok;
}

MemoryStatus VramBackendAdapter::init(VramManager * mgr,
                                        const si_backend_driver_api_t * driver,
                                        si_backend_card_t * card,
                                        void * copy_stream, std::string * err) {
    if (initialized()) {
        if (err) *err = "VramBackendAdapter::init: already initialized";
        return MemoryStatus::AlreadyExists;
    }
    const int vrc = si_backend_driver_validate(driver, 0);
    if (vrc != 0) {
        if (err) *err = "VramBackendAdapter::init: invalid backend driver contract (" +
                        std::to_string(vrc) + ")";
        return MemoryStatus::InvalidArgument;
    }
    if (!card) {
        if (err) *err = "VramBackendAdapter::init: null backend card";
        return MemoryStatus::InvalidArgument;
    }
    si_backend_mem_info_t info{};
    if (driver->mem_info(card, &info) != 0) {
        if (err) *err = "VramBackendAdapter::init: driver mem_info failed";
        return MemoryStatus::Internal;
    }
    auto wrapped = std::make_unique<DriverMemoryBackend>(driver, card);
    const MemoryStatus st = init(mgr, wrapped.get(), copy_stream, err);
    if (st != MemoryStatus::Ok) return st;
    owned_backend_ = std::move(wrapped);
    return MemoryStatus::Ok;
}

bool VramBackendAdapter::quiesceStream() noexcept {
    if (!backend_) return true;
    if (!backend_->stream_sync(copy_stream_)) {
        ++copy_errors_;
        return false;
    }
    return true;
}

bool VramBackendAdapter::shutdown() {
    if (!backend_) {
        mgr_ = nullptr;
        copy_stream_ = nullptr;
        live_bytes_ = 0;
        std::memset(&ops_, 0, sizeof(ops_));
        owned_backend_.reset();
        return true;
    }
    // P1-2: drain every in-flight copy on the copy stream BEFORE destroying
    // owned events or freeing HBM/host slots.  If quiescing fails, keep all
    // state intact (fail-closed) so the caller can retry/inspect.
    if (!quiesceStream()) return false;
    for (PendingCopy & p : pending_) {
        if (p.event) backend_->event_destroy(p.event);
        p.event = nullptr;
    }
    pending_.clear();
    trackers_.clear();
    for (Slot & s : slots_) {
        if (!s.live) continue;
        if (s.tier == kTierHbm && mgr_ && s.lease_id != 0) {
            if (!mgr_->release_now(s.lease_id)) mgr_->release(s.lease_id);
        } else if (s.tier == kTierHostRam && backend_ && s.ptr) {
            backend_->host_free(s.ptr, static_cast<size_t>(s.bytes));
        }
        s = Slot{};
    }
    slots_.clear();
    mgr_ = nullptr;
    backend_ = nullptr;
    copy_stream_ = nullptr;
    live_bytes_ = 0;
    std::memset(&ops_, 0, sizeof(ops_));
    owned_backend_.reset();
    return true;
}

int VramBackendAdapter::cbAllocate(void * ud, uint32_t tier, uint64_t bytes,
                                   uint32_t * out_slot) {
    if (!ud) return -1;
    auto * self = static_cast<VramBackendAdapter *>(ud);
    try {
        return self->allocate(tier, bytes, out_slot);
    } catch (...) {
        self->noteCallbackException();
        return -1;
    }
}
int VramBackendAdapter::cbDeallocate(void * ud, uint32_t tier, uint32_t slot) {
    if (!ud) return -1;
    auto * self = static_cast<VramBackendAdapter *>(ud);
    try {
        return self->deallocate(tier, slot);
    } catch (...) {
        self->noteCallbackException();
        return -1;
    }
}
int VramBackendAdapter::cbReadSlot(void * ud, uint32_t tier, uint32_t slot,
                                   void * dst, uint64_t bytes) {
    if (!ud) return -1;
    auto * self = static_cast<VramBackendAdapter *>(ud);
    try {
        return self->readSlot(tier, slot, dst, bytes);
    } catch (...) {
        self->noteCallbackException();
        return -1;
    }
}
int VramBackendAdapter::cbWriteSlot(void * ud, uint32_t tier, uint32_t slot,
                                    const void * src, uint64_t bytes) {
    if (!ud) return -1;
    auto * self = static_cast<VramBackendAdapter *>(ud);
    try {
        return self->writeSlot(tier, slot, src, bytes);
    } catch (...) {
        self->noteCallbackException();
        return -1;
    }
}
int VramBackendAdapter::cbBeginCopy(void * ud, const si_vram_copy_req_t * req,
                                    uint64_t * out_fence) {
    if (!ud) return -1;
    auto * self = static_cast<VramBackendAdapter *>(ud);
    try {
        return self->beginCopy(req, out_fence);
    } catch (...) {
        self->noteCallbackException();
        return -1;
    }
}
int VramBackendAdapter::cbPollFence(void * ud, uint64_t fence, uint32_t * out_ready) {
    if (!ud) return -1;
    auto * self = static_cast<VramBackendAdapter *>(ud);
    try {
        return self->pollFence(fence, out_ready);
    } catch (...) {
        self->noteCallbackException();
        return -1;
    }
}

VramBackendAdapter::Slot * VramBackendAdapter::slotAt(uint32_t tier, uint32_t slot) {
    if (slot >= slots_.size()) return nullptr;
    Slot & s = slots_[slot];
    if (!s.live || s.tier != tier) return nullptr;
    return &s;
}

bool VramBackendAdapter::slotReferencedByPendingCopy(uint32_t tier, uint32_t slot) const {
    for (const PendingCopy & p : pending_) {
        if ((p.src_tier == tier && p.src_slot == slot) ||
            (p.dst_tier == tier && p.dst_slot == slot))
            return true;
    }
    return false;
}

int VramBackendAdapter::allocate(uint32_t tier, uint64_t bytes, uint32_t * out_slot) {
    if (!initialized() || !out_slot || bytes == 0) return -1;
    if (tier != kTierHbm && tier != kTierHostRam) return -1;
    if (bytes > static_cast<uint64_t>(SIZE_MAX)) return -1;
    const size_t n = static_cast<size_t>(bytes);
    uint64_t lease = 0;
    void * host_ptr = nullptr;
    bool committed = false;
    try {
        Slot s;
        s.tier = tier;
        s.bytes = bytes;
        if (tier == kTierHbm) {
            // Single ledger: HBM slots are leases from the instance VramManager.
            lease = mgr_->alloc_in_pool(0, Owner::DeviceBackend,
                                        Purpose::Custom, 0, n, kAdapterAlign);
            if (lease == 0) return -1;
            Lease info;
            if (!mgr_->lease_info(lease, &info) || info.ptr == nullptr) {
                mgr_->release_now(lease);
                lease = 0;
                return -1;
            }
            s.lease_id = lease;
            s.ptr = info.ptr;
        } else {
            host_ptr = backend_->host_alloc(n, /*pinned=*/false);  // pageable RAM tier
            if (!host_ptr) return -1;
            s.ptr = host_ptr;
            s.lease_id = 0;
        }
        s.live = true;
        uint32_t idx = 0;
        bool reused = false;
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].live) {
                idx = i;
                reused = true;
                break;
            }
        }
        if (!reused) {
            if (slots_.size() >= 0xFFFFFFFFu) {
                if (tier == kTierHbm) mgr_->release_now(lease);
                else backend_->host_free(host_ptr, n);
                lease = 0;
                host_ptr = nullptr;
                return -1;
            }
            idx = static_cast<uint32_t>(slots_.size());
            slots_.push_back(s);  // may throw std::bad_alloc (caught below)
        } else {
            slots_[idx] = s;
        }
        committed = true;
        live_bytes_ += bytes;
        *out_slot = idx;
        return 0;
    } catch (...) {
        // Strong exception guarantee: roll back the acquired lease / host
        // allocation if vector growth failed; never leak and never throw out.
        if (!committed) {
            if (lease != 0 && mgr_) mgr_->release_now(lease);
            else if (host_ptr && backend_) backend_->host_free(host_ptr, n);
        }
        ++callback_exceptions_;
        return -1;
    }
}

int VramBackendAdapter::deallocate(uint32_t tier, uint32_t slot) {
    if (!initialized()) return -1;
    Slot * s = slotAt(tier, slot);
    if (!s) return -1;
    if (s->tainted) return -1;  // fail-closed: untracked/unquiesced copy
    if (slotReferencedByPendingCopy(tier, slot))
        return -1;  // fail-closed: copy in flight on this slot
    const uint64_t bytes = s->bytes;
    if (tier == kTierHbm) {
        if (!mgr_->release_now(s->lease_id)) return -1;
    } else {
        if (!backend_->host_free(s->ptr, static_cast<size_t>(bytes))) return -1;
    }
    *s = Slot{};
    if (live_bytes_ >= bytes) live_bytes_ -= bytes;
    else live_bytes_ = 0;
    return 0;
}

int VramBackendAdapter::readSlot(uint32_t tier, uint32_t slot, void * dst,
                                 uint64_t bytes) {
    if (!initialized() || !dst || bytes == 0) return -1;
    Slot * s = slotAt(tier, slot);
    if (!s || s->tainted || bytes > s->bytes) return -1;
    if (tier == kTierHbm) {
        if (!backend_->d2h(dst, s->ptr, static_cast<size_t>(bytes), copy_stream_))
            return -1;
        if (!backend_->stream_sync(copy_stream_)) {
            s->tainted = true;
            ++copy_errors_;
            return -1;
        }
        return 0;
    }
    std::memcpy(dst, s->ptr, static_cast<size_t>(bytes));
    return 0;
}

int VramBackendAdapter::writeSlot(uint32_t tier, uint32_t slot, const void * src,
                                  uint64_t bytes) {
    if (!initialized() || !src || bytes == 0) return -1;
    Slot * s = slotAt(tier, slot);
    if (!s || s->tainted || bytes > s->bytes) return -1;
    if (tier == kTierHbm) {
        if (!backend_->h2d(s->ptr, src, static_cast<size_t>(bytes), copy_stream_))
            return -1;
        if (!backend_->stream_sync(copy_stream_)) {
            s->tainted = true;
            ++copy_errors_;
            return -1;
        }
        return 0;
    }
    std::memcpy(s->ptr, src, static_cast<size_t>(bytes));
    return 0;
}

int VramBackendAdapter::beginCopy(const si_vram_copy_req_t * req,
                                  uint64_t * out_fence) {
    if (!initialized() || !req || !out_fence) return -1;
    const bool src_hbm = req->src_tier == kTierHbm;
    const bool src_ram = req->src_tier == kTierHostRam;
    const bool dst_hbm = req->dst_tier == kTierHbm;
    const bool dst_ram = req->dst_tier == kTierHostRam;
    if ((!src_hbm && !src_ram) || (!dst_hbm && !dst_ram)) return -1;
    if (src_hbm == dst_hbm) return -1;  // HBM<->HostRam only
    Slot * src = slotAt(req->src_tier, req->src_slot);
    Slot * dst = slotAt(req->dst_tier, req->dst_slot);
    if (!src || !dst || src->tainted || dst->tainted) return -1;
    if (req->bytes == 0 || req->bytes > src->bytes || req->bytes > dst->bytes)
        return -1;

    ++copy_calls_;
    void * ev = nullptr;
    bool copy_issued = false;
    try {
        // Event is created BEFORE the copy and recorded AFTER (no untracked copy).
        ev = backend_->event_create(false);
        if (!ev) {
            ++copy_errors_;
            return -1;
        }
        const size_t n = static_cast<size_t>(req->bytes);
        const bool ok = dst_hbm ? backend_->h2d(dst->ptr, src->ptr, n, copy_stream_)
                                : backend_->d2h(dst->ptr, src->ptr, n, copy_stream_);
        copy_issued = ok;
        if (!ok) {
            backend_->event_destroy(ev);
            ev = nullptr;
            ++copy_errors_;
            return -1;
        }
        if (!backend_->event_record(ev, copy_stream_)) {
            backend_->event_destroy(ev);
            ev = nullptr;
            // Quiesce untracked copy; if sync fails taint both slots so they
            // can never be reused/freed while the copy may still be in flight.
            if (!backend_->stream_sync(copy_stream_)) {
                src->tainted = true;
                dst->tainted = true;
            }
            ++copy_errors_;
            return -1;
        }
        PendingCopy p;
        p.fence = next_fence_++;
        if (p.fence == 0) p.fence = next_fence_++;  // fence ids never 0
        p.event = ev;
        p.src_tier = req->src_tier;
        p.src_slot = req->src_slot;
        p.dst_tier = req->dst_tier;
        p.dst_slot = req->dst_slot;
        pending_.push_back(p);  // may throw std::bad_alloc (caught below)
        *out_fence = p.fence;
        return 0;
    } catch (...) {
        // Strong exception guarantee: the copy may have been recorded/issued
        // but never entered pending_; quiesce, destroy event, taint slots on
        // sync failure, and return an error (no exception crosses C ABI).
        if (ev) {
            if (copy_issued) {
                if (!backend_->stream_sync(copy_stream_)) {
                    src->tainted = true;
                    dst->tainted = true;
                }
            }
            backend_->event_destroy(ev);
        }
        ++copy_errors_;
        ++callback_exceptions_;
        return -1;
    }
}

bool VramBackendAdapter::markFenceReady(uint64_t fence) noexcept {
    if (fence == 0) return false;
    try {
        FenceEvent fe;
        fe.fence = fence;
        fe.event = nullptr;
        trackers_.push_back(fe);  // may throw bad_alloc -> fail closed
        return true;
    } catch (...) {
        ++callback_exceptions_;
        return false;
    }
}

bool VramBackendAdapter::trackFence(uint64_t fence, void * backend_event) noexcept {
    if (fence == 0 || !backend_event) return false;
    try {
        FenceEvent fe;
        fe.fence = fence;
        fe.event = backend_event;
        trackers_.push_back(fe);  // may throw bad_alloc -> fail closed
        return true;
    } catch (...) {
        ++callback_exceptions_;
        return false;
    }
}

int VramBackendAdapter::pollFence(uint64_t fence, uint32_t * out_ready) {
    if (!initialized() || !out_ready) return -1;
    *out_ready = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        PendingCopy & p = pending_[i];
        if (p.fence != fence) continue;
        const int q = p.event ? backend_->event_query(p.event) : 1;
        if (q == 1) {
            if (p.event) backend_->event_destroy(p.event);
            pending_.erase(pending_.begin() + static_cast<long>(i));
            *out_ready = 1;
            return 0;
        }
        if (q == 0) {
            *out_ready = 0;
            return 0;
        }
        // event_query() < 0: failed copy -> destroy event, report error so the
        // engine rolls the pending transition back fail-closed.
        if (p.event) backend_->event_destroy(p.event);
        pending_.erase(pending_.begin() + static_cast<long>(i));
        ++fence_errors_;
        return 1;
    }
    for (size_t i = 0; i < trackers_.size(); ++i) {
        FenceEvent & fe = trackers_[i];
        if (fe.fence != fence) continue;
        const int q = fe.event ? backend_->event_query(fe.event) : 1;
        if (q == 1) {
            trackers_.erase(trackers_.begin() + static_cast<long>(i));
            *out_ready = 1;
            return 0;
        }
        if (q == 0) {
            *out_ready = 0;
            return 0;
        }
        trackers_.erase(trackers_.begin() + static_cast<long>(i));
        ++fence_errors_;
        return 1;
    }
    ++fence_errors_;
    return 1;  // unknown fence: fail closed
}

uint32_t VramBackendAdapter::liveSlots() const {
    uint32_t n = 0;
    for (const Slot & s : slots_) {
        if (s.live) ++n;
    }
    return n;
}

}  // namespace si::memory
