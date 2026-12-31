// Shallow Infra W4 — VramLeaseBroker implementation.
#include "session/vram_lease.hpp"

#include <cstdio>

namespace si {

VramLeaseBroker::VramLeaseBroker(mem::VramManager * mgr, ICopyBackend * backend)
    : mgr_(mgr), be_(backend) {}

void * VramLeaseBroker::slotPoolBase(const std::string & pool_name) const {
    if (!vram()) return nullptr;
    const int idx = mgr_->find_pool(pool_name);
    if (idx < 0) return nullptr;
    return mgr_->pool_base(static_cast<uint32_t>(idx));
}

int VramLeaseBroker::poolIndex(const std::string & pool_name) const {
    if (!vram()) return -1;
    return mgr_->find_pool(pool_name);
}

void * VramLeaseBroker::acquireSlot(const std::string & pool_name, mem::Owner owner,
                                    uint32_t session_id, int32_t hint,
                                    uint64_t * lease_id, uint32_t layer,
                                    int32_t block_id, int32_t expert_id) {
    if (lease_id) *lease_id = 0;
    if (!vram()) return nullptr;
    const int idx = mgr_->find_pool(pool_name);
    if (idx < 0) {
        std::fprintf(stderr, "[w4-vram] missing FixedSlot pool '%s'\n", pool_name.c_str());
        return nullptr;
    }
    const uint64_t id = mgr_->alloc_slot(static_cast<uint32_t>(idx), owner,
                                         session_id, hint);
    if (id == 0) {
        std::fprintf(stderr, "[w4-vram] alloc_slot failed on '%s' hint=%d\n",
                     pool_name.c_str(), hint);
        return nullptr;
    }
    mgr_->set_tag(id, layer, block_id, expert_id);
    mem::Lease info{};
    mgr_->lease_info(id, &info);
    if (lease_id) *lease_id = id;
    return info.ptr;
}

void VramLeaseBroker::releaseSlot(uint64_t lease_id, uint64_t fence_event) {
    if (!vram() || lease_id == 0) return;
    mgr_->release_after(lease_id, fence_event);
}

void * VramLeaseBroker::allocArena(const std::string & pool_name, mem::Owner owner,
                                   uint32_t session_id, size_t bytes,
                                   uint64_t * lease_id, mem::Purpose purpose) {
    if (lease_id) *lease_id = 0;
    if (bytes == 0) return nullptr;
    if (vram()) {
        const int idx = mgr_->find_pool(pool_name);
        if (idx < 0) {
            std::fprintf(stderr, "[w4-vram] missing Arena pool '%s'\n", pool_name.c_str());
            return nullptr;
        }
        const uint64_t id = mgr_->alloc_in_pool(static_cast<uint32_t>(idx), owner,
                                                purpose, session_id,
                                                bytes, 256);
        if (id == 0) {
            std::fprintf(stderr, "[w4-vram] arena alloc %zu B failed on '%s'\n",
                         bytes, pool_name.c_str());
            return nullptr;
        }
        mem::Lease info{};
        mgr_->lease_info(id, &info);
        if (lease_id) *lease_id = id;
        return info.ptr;
    }
    if (!be_) return nullptr;
    return be_->alloc(bytes);
}

void VramLeaseBroker::freeArena(void * ptr, size_t bytes, uint64_t lease_id,
                                uint64_t fence_event) {
    if (ptr == nullptr) return;
    if (lease_id != 0) {
        // Lease-owned allocation: the manager owns the pointer.  Never route it
        // through the copy backend even if the manager was shut down first;
        // the composition root must destroy modules before VramManager.
        if (vram()) mgr_->release_after(lease_id, fence_event);
        return;
    }
    if (be_) be_->free_buf(ptr, bytes);
}

void * VramLeaseBroker::allocMockSlab(size_t bytes) {
    if (!be_ || bytes == 0) return nullptr;
    return be_->alloc(bytes);
}

void VramLeaseBroker::freeMockSlab(void * ptr, size_t bytes) {
    if (be_ && ptr) be_->free_buf(ptr, bytes);
}

void VramLeaseBroker::tag(uint64_t lease_id, uint32_t layer, int32_t block_id,
                          int32_t expert_id) {
    if (vram() && lease_id != 0) mgr_->set_tag(lease_id, layer, block_id, expert_id);
}

bool VramLeaseBroker::markDirty(uint64_t lease_id, bool dirty) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->mark_dirty(lease_id, dirty);
}

bool VramLeaseBroker::beginLoad(uint64_t lease_id, uint64_t dma_event) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->begin_load(lease_id, dma_event);
}

bool VramLeaseBroker::beginSpill(uint64_t lease_id, uint64_t dma_event) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->begin_spill(lease_id, dma_event);
}

bool VramLeaseBroker::activate(uint64_t lease_id) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->activate(lease_id);
}

bool VramLeaseBroker::deactivate(uint64_t lease_id) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->deactivate(lease_id);
}

bool VramLeaseBroker::pin(uint64_t lease_id) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->pin(lease_id);
}

bool VramLeaseBroker::unpin(uint64_t lease_id) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->unpin(lease_id);
}

uint64_t VramLeaseBroker::commitSpeculative(uint64_t lease_id) {
    if (!vram() || lease_id == 0) return 0;
    return mgr_->commit_speculative(lease_id);
}

bool VramLeaseBroker::rollbackSpeculative(uint64_t lease_id, uint64_t fence_event) {
    if (!vram() || lease_id == 0) return false;
    return mgr_->rollback_speculative(lease_id, fence_event);
}

mem::ResidencyState VramLeaseBroker::residency(uint64_t lease_id) const {
    if (!vram() || lease_id == 0) return mem::ResidencyState::Free;
    return mgr_->residency(lease_id);
}

size_t VramLeaseBroker::poll() {
    if (!vram()) return 0;
    auto ready = [this](uint64_t event) -> bool {
        return be_ != nullptr && be_->eventReady(event);
    };
    const size_t transitions = mgr_->poll_transitions(ready);
    const size_t reaped = mgr_->poll_reap(ready);
    return transitions + reaped;
}

bool VramLeaseBroker::pollLease(uint64_t lease_id) {
    if (!vram() || lease_id == 0) return false;
    auto ready = [this](uint64_t event) -> bool {
        return be_ != nullptr && be_->eventReady(event);
    };
    return mgr_->poll_transition(lease_id, ready);
}

bool VramLeaseBroker::leaseReaped(uint64_t lease_id) const {
    if (!vram() || lease_id == 0) return true;
    mem::Lease info{};
    return !mgr_->lease_info(lease_id, &info);
}

} // namespace si
