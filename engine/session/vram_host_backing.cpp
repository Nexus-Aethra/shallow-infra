// Shallow Infra W4 — VramHostBacking implementation.
#include "session/vram_host_backing.hpp"

#include <cstdlib>
#include <cstring>

namespace si {

void * VramHostBacking::alloc_host(size_t bytes, bool pinned) {
    if (bytes == 0) return nullptr;
    if (manager_ != nullptr && manager_->backend() != nullptr)
        return manager_->backend()->host_alloc(bytes, pinned);
    // CPU/mock fallback: 256B-aligned storage for DMA-style copies.
    return std::aligned_alloc(256, bytes);
}

void VramHostBacking::free_host(void * ptr, size_t bytes) {
    if (ptr == nullptr) return;
    if (manager_ != nullptr && manager_->backend() != nullptr) {
        manager_->backend()->host_free(ptr, bytes);
        return;
    }
    std::free(ptr);
}

uint64_t VramHostBacking::load_to_device(uint64_t dst_lease_id, size_t dst_offset,
                                        const void * host_ptr, size_t bytes) {
    if (copy_ == nullptr || manager_ == nullptr || host_ptr == nullptr || bytes == 0)
        return 0;
    mem::Lease info{};
    if (!manager_->lease_info(dst_lease_id, &info) || info.ptr == nullptr) return 0;
    if (dst_offset + bytes > info.bytes) return 0;
    auto * dst = static_cast<uint8_t *>(info.ptr) + dst_offset;
    return copy_->h2dAsync(dst, host_ptr, bytes);
}

uint64_t VramHostBacking::store_from_device(void * host_ptr, uint64_t src_lease_id,
                                            size_t src_offset, size_t bytes) {
    if (copy_ == nullptr || manager_ == nullptr || host_ptr == nullptr || bytes == 0)
        return 0;
    mem::Lease info{};
    if (!manager_->lease_info(src_lease_id, &info) || info.ptr == nullptr) return 0;
    if (src_offset + bytes > info.bytes) return 0;
    const auto * src = static_cast<const uint8_t *>(info.ptr) + src_offset;
    return copy_->d2hAsync(host_ptr, src, bytes);
}

} // namespace si
