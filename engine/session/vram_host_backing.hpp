// Shallow Infra W4 — thin adapter from the W4 ICopyBackend copy/event surface
// to the memory library's si::memory::HostBacking contract.
//
// The memory library defines HostBacking (types.hpp) as the host-side canonical
// storage boundary for spill/resume migration tickets.  W4 policy modules
// (SessionManager today; page/expert tiers can adopt the same adapter) already
// drive copies through ICopyBackend so that event tokens are the same tokens
// VramLeaseBroker::poll() feeds to VramManager::poll_transitions/poll_reap.
// This adapter only resolves lease pointers and issues the async copy; the
// caller owns the Residency state-machine calls (begin_load/begin_spill/
// release_after/...), matching the HostBacking contract comment.
#pragma once

#include "shallow_infra/memory/types.hpp"
#include "shallow_infra/memory/vram_manager.hpp"
#include "session/kv_page_store.hpp"

#include <cstdint>

namespace si {

namespace mem = si::memory;

class VramHostBacking final : public mem::HostBacking {
public:
    VramHostBacking(mem::VramManager * manager, ICopyBackend * copy_backend)
        : manager_(manager), copy_(copy_backend) {}

    const char * name() const override { return "w4-vram-host-backing"; }

    // Host staging allocation.  Prefers the injected IMemoryBackend (real HIP
    // pinned host memory on gfx906); falls back to page-aligned host memory
    // when no manager/backend is present (mock CPU tests).
    void * alloc_host(size_t bytes, bool pinned) override;
    void free_host(void * ptr, size_t bytes) override;

    // Host -> device lease offset.  Returns the ICopyBackend event token; the
    // caller passes it to VramManager::begin_load(lease_id, event).
    uint64_t load_to_device(uint64_t dst_lease_id, size_t dst_offset,
                           const void * host_ptr, size_t bytes) override;

    // Device lease offset -> host.  Returns the ICopyBackend event token; the
    // caller passes it to VramManager::begin_spill(lease_id, event).
    uint64_t store_from_device(void * host_ptr, uint64_t src_lease_id,
                               size_t src_offset, size_t bytes) override;

private:
    mem::VramManager * manager_;
    ICopyBackend * copy_;
};

} // namespace si
