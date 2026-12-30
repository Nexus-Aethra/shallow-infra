// shallow-infra-memory — VramManager host-side core (physical HBM ledger only).
// Responsibilities (see shallow_infra/memory/vram_manager.hpp and
// docs/GPU_VRAM_MANAGER_20261227.md): own the declared pools (Arena /
// FixedSlot), quotas and bookkeeping;
//   * hand out leases carrying owner/purpose/session/layer/block/expert tags,
//     generation and residency state;
//   * pin / refcount / deferred-retire (fence-bound) lifetime;
//   * residency state machine + migration tickets (begin_load / begin_spill /
//     poll_transitions / commit_speculative / rollback_speculative);
//   * host-side stats (control-plane only; no per-token work).
#include "shallow_infra/memory/vram_manager.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include <mutex>
#include <utility>

namespace si::memory {

namespace {

constexpr size_t kDefaultAlign = 256;
constexpr uint64_t kInvalidLease = 0;

size_t align_up(size_t v, size_t a) {
    if (a == 0) a = kDefaultAlign;
    return (v + a - 1) / a * a;
}

bool is_power_of_two(size_t v) { return v != 0 && (v & (v - 1)) == 0; }

struct FreeBlock {
    size_t offset = 0;
    size_t size = 0;
};

struct Pool {
    PoolSpec spec;
    void * base = nullptr;

    // Arena free list: sorted by offset, coalesced.
    std::vector<FreeBlock> free_blocks;
    // FixedSlot: used slot bitmap + slot count.
    std::vector<uint8_t> slot_used;
    uint32_t slot_count = 0;

    size_t used_bytes = 0;      // live + retired (not yet reaped)
    size_t retired_bytes = 0;
    size_t peak_bytes = 0;
    uint32_t live_leases = 0;
    uint32_t live_slots = 0;
};

struct LeaseRec {
    Lease info;
    uint32_t refcount = 1;
    bool pinned = false;
    bool live = true;        // false == retired, waiting for reap
    bool has_fence = false;
    uint64_t fence_event = 0;
    // Pending async state transition (begin_load / begin_spill).
    bool has_pending = false;
    uint64_t pending_event = 0;
    ResidencyState pending_target = ResidencyState::Ready;
};

} // namespace

const char * residency_state_name(ResidencyState s) {
    switch (s) {
    case ResidencyState::Free: return "FREE";
    case ResidencyState::Reserved: return "RESERVED";
    case ResidencyState::Loading: return "LOADING";
    case ResidencyState::Ready: return "READY";
    case ResidencyState::Active: return "ACTIVE";
    case ResidencyState::Pinned: return "PINNED";
    case ResidencyState::Evicting: return "EVICTING";
    case ResidencyState::Spilling: return "SPILLING";
    default: return "?";
    }
}

struct VramManager::Impl {
    bool initialized = false;
    BudgetPlan plan;
    IMemoryBackend * backend = nullptr;
    std::vector<Pool> pools;
    std::map<uint64_t, LeaseRec> leases; // live + retired, keyed by lease id
    // Exact incremental indexes so poll_transitions / poll_reap do not scan all
    // live leases on every poll() call. Both keep ascending lease-id order,
    // identical to iterating `leases` (std::map) directly.
    std::set<uint64_t> pending_ids; // live && has_pending
    std::set<uint64_t> dead_ids;    // !live (retired, awaiting reap)
    uint64_t next_lease_id = 1;
    uint64_t generation_counter = 0;

    // Counters
    uint64_t alloc_calls = 0;
    uint64_t release_calls = 0;
    uint64_t reap_calls = 0;
    uint64_t generation_bumps = 0;
    size_t peak_bytes = 0;

    ~Impl() { shutdown(); }

    void shutdown() {
        if (!initialized) return;
        // Drop every remaining lease (live or retired) directly, then free
        // the physical pools.  Used by shutdown / test teardown only.
        while (!leases.empty()) {
            auto it = leases.begin();
            LeaseRec & rec = it->second;
            Pool & p = pools[rec.info.pool_index];
            if (rec.live) {
                if (rec.info.bytes <= p.used_bytes) p.used_bytes -= rec.info.bytes;
                else p.used_bytes = 0;
                if (p.live_leases > 0) --p.live_leases;
                if (p.spec.kind == PoolKind::FixedSlot && rec.info.slot_index >= 0 &&
                    static_cast<uint32_t>(rec.info.slot_index) < p.slot_count) {
                    p.slot_used[static_cast<size_t>(rec.info.slot_index)] = 0;
                    if (p.live_slots > 0) --p.live_slots;
                }
            } else {
                if (rec.info.bytes <= p.used_bytes) p.used_bytes -= rec.info.bytes;
                else p.used_bytes = 0;
                if (rec.info.bytes <= p.retired_bytes) p.retired_bytes -= rec.info.bytes;
                else p.retired_bytes = 0;
            }
            leases.erase(it);
        }
        for (Pool & p : pools) {
            if (p.base != nullptr && backend != nullptr) {
                backend->device_free(p.base, p.spec.bytes);
            }
            p.base = nullptr;
        }
        pools.clear();
        pending_ids.clear();
        dead_ids.clear();
        initialized = false;
    }

    bool retire_locked(LeaseRec & rec, bool has_fence, uint64_t fence_event) {
        // Allocate the index node BEFORE mutating any lease or pool state so an
        // OOM failure leaves the lease fully intact (strong exception safety).
        try { dead_ids.insert(rec.info.id); } catch (...) { return false; }
        Pool & p = pools[rec.info.pool_index];
        rec.live = false;
        rec.has_fence = has_fence;
        rec.fence_event = fence_event;
        rec.has_pending = false;
        pending_ids.erase(rec.info.id);
        rec.pinned = false;
        rec.info.state = ResidencyState::Evicting;
        p.retired_bytes += rec.info.bytes;
        if (p.live_leases > 0) --p.live_leases;
        return true;
    }

    // Actually free the underlying slot/range once a retired lease is reaped.
    void free_resources_locked(LeaseRec & rec) {
        Pool & p = pools[rec.info.pool_index];
        if (p.spec.kind == PoolKind::FixedSlot) {
            if (rec.info.slot_index >= 0 && static_cast<uint32_t>(rec.info.slot_index) < p.slot_count) {
                p.slot_used[static_cast<size_t>(rec.info.slot_index)] = 0;
                if (p.live_slots > 0) --p.live_slots;
            }
        } else {
            // Merge the returned range back into the sorted free list.
            FreeBlock fb{rec.info.offset, rec.info.bytes};
            auto it = std::lower_bound(p.free_blocks.begin(), p.free_blocks.end(), fb.offset,
                                       [](const FreeBlock & b, size_t off) { return b.offset < off; });
            it = p.free_blocks.insert(it, fb);
            // Coalesce with next.
            if (it + 1 != p.free_blocks.end() && it->offset + it->size == (it + 1)->offset) {
                it->size += (it + 1)->size;
                p.free_blocks.erase(it + 1);
            }
            // Coalesce with previous.
            if (it != p.free_blocks.begin()) {
                auto prev = it - 1;
                if (prev->offset + prev->size == it->offset) {
                    prev->size += it->size;
                    p.free_blocks.erase(it);
                }
            }
        }
        if (rec.info.bytes <= p.used_bytes) p.used_bytes -= rec.info.bytes;
        else p.used_bytes = 0;
        if (rec.info.bytes <= p.retired_bytes) p.retired_bytes -= rec.info.bytes;
        else p.retired_bytes = 0;
        rec.info.state = ResidencyState::Free;
        ++generation_bumps;
        pending_ids.erase(rec.info.id);
        dead_ids.erase(rec.info.id);
        leases.erase(rec.info.id);
    }

    void maybe_update_peak() {
        size_t total = 0;
        for (const Pool & p : pools) total += p.used_bytes;
        if (total > peak_bytes) peak_bytes = total;
        for (Pool & p : pools) {
            if (p.used_bytes > p.peak_bytes) p.peak_bytes = p.used_bytes;
        }
    }
};

// Single-instance guard: one live VramManager per process (MemoryInstance is
// the only owner in the production path).  A second construction throws
// std::logic_error (fail-fast) instead of silently creating a second ledger.
namespace {
std::atomic<int> g_live_managers{0};
}  // namespace

VramManager::VramManager() : impl_(new Impl()) {
    if (g_live_managers.fetch_add(1) != 0) {
        g_live_managers.fetch_sub(1);
        delete impl_;
        impl_ = nullptr;
        throw std::logic_error(
            "VramManager: single instance per process already exists");
    }
}
VramManager::~VramManager() {
    if (impl_) {
        delete impl_;
        impl_ = nullptr;
        g_live_managers.fetch_sub(1);
    }
}
uint32_t VramManager::live_count() {
    return static_cast<uint32_t>(g_live_managers.load());
}

bool VramManager::init(const BudgetPlan & plan, IMemoryBackend * backend, std::string * err) {
    auto fail = [&](const std::string & msg) {
        if (err) *err = msg;
        return false;
    };
    if (impl_->initialized) return fail("VramManager already initialised");
    if (backend == nullptr) return fail("IMemoryBackend is null");
    if (plan.pools.empty()) return fail("BudgetPlan has no pools");
    if (plan.usable_bytes == 0) return fail("BudgetPlan usable_bytes is 0");

    // Validate plan before touching device memory.
    size_t sum = 0;
    for (size_t i = 0; i < plan.pools.size(); ++i) {
        const PoolSpec & s = plan.pools[i];
        if (s.bytes == 0) return fail("pool " + s.name + ": zero bytes");
        if (s.name.empty()) return fail("pool #" + std::to_string(i) + ": empty name");
        if (!is_power_of_two(s.alignment)) return fail("pool " + s.name + ": alignment must be power of two");
        if (s.kind == PoolKind::FixedSlot) {
            if (s.slot_bytes == 0) return fail("pool " + s.name + ": FixedSlot needs slot_bytes");
            if (s.bytes % s.slot_bytes != 0) return fail("pool " + s.name + ": bytes % slot_bytes != 0");
            if (s.bytes / s.slot_bytes > std::numeric_limits<uint32_t>::max())
                return fail("pool " + s.name + ": too many slots");
        }
        for (size_t j = 0; j < i; ++j) {
            if (plan.pools[j].name == s.name) return fail("duplicate pool name: " + s.name);
        }
        sum += s.bytes;
        if (sum > std::numeric_limits<size_t>::max() - plan.reserve_bytes)
            return fail("pool bytes overflow");
    }
    if (sum + plan.reserve_bytes > plan.usable_bytes) {
        return fail("pool total (" + std::to_string(sum) + ") + reserve (" +
                    std::to_string(plan.reserve_bytes) + ") exceeds usable_bytes (" +
                    std::to_string(plan.usable_bytes) + ")");
    }

    impl_->plan = plan;
    impl_->backend = backend;
    impl_->pools.clear();
    impl_->pools.reserve(plan.pools.size());

    for (const PoolSpec & spec : plan.pools) {
        Pool p;
        p.spec = spec;
        p.spec.alignment = spec.alignment ? spec.alignment : kDefaultAlign;
        p.base = backend->device_alloc(spec.bytes);
        if (p.base == nullptr) {
            // Roll back already allocated pools.
            for (Pool & done : impl_->pools) {
                if (done.base && backend) backend->device_free(done.base, done.spec.bytes);
            }
            impl_->pools.clear();
            return fail("platform alloc failed for pool " + spec.name + " (" +
                        std::to_string(spec.bytes) + " bytes)");
        }
        if (p.spec.kind == PoolKind::FixedSlot) {
            p.slot_count = static_cast<uint32_t>(p.spec.bytes / p.spec.slot_bytes);
            p.slot_used.assign(p.slot_count, 0);
        } else {
            p.free_blocks.push_back(FreeBlock{0, p.spec.bytes});
        }
        impl_->pools.push_back(std::move(p));
    }
    impl_->leases.clear();
    impl_->pending_ids.clear();
    impl_->dead_ids.clear();
    impl_->next_lease_id = 1;
    impl_->generation_counter = 0;
    impl_->alloc_calls = 0;
    impl_->release_calls = 0;
    impl_->reap_calls = 0;
    impl_->generation_bumps = 0;
    impl_->peak_bytes = 0;
    impl_->initialized = true;
    return true;
}

void VramManager::shutdown() { impl_->shutdown(); }
bool VramManager::initialized() const { return impl_->initialized; }
const BudgetPlan & VramManager::plan() const { return impl_->plan; }

uint64_t VramManager::alloc(Owner owner, Purpose purpose, uint32_t session_id,
                            size_t bytes, size_t alignment) {
    if (!impl_->initialized || bytes == 0) return kInvalidLease;
    for (size_t i = 0; i < impl_->pools.size(); ++i) {
        if (impl_->pools[i].spec.purpose == purpose) {
            return alloc_in_pool(static_cast<uint32_t>(i), owner, purpose, session_id, bytes, alignment);
        }
    }
    return kInvalidLease;
}

uint64_t VramManager::alloc_in_pool(uint32_t pool_index, Owner owner, Purpose purpose,
                                    uint32_t session_id, size_t bytes, size_t alignment) {
    if (!impl_->initialized) return kInvalidLease;
    if (pool_index >= impl_->pools.size() || bytes == 0) return kInvalidLease;
    Pool & p = impl_->pools[pool_index];
    ++impl_->alloc_calls;

    Lease info;
    info.pool_index = pool_index;
    info.owner = owner;
    info.purpose = (purpose == Purpose::Custom) ? p.spec.purpose : purpose;
    info.session_id = session_id;
    info.bytes = bytes;
    info.id = impl_->next_lease_id + 1;
    info.generation = impl_->generation_counter + 1;

    // Strong exception safety (P0-2): perform all potentially-throwing
    // allocation before mutating persistent pool/lease state; on bad_alloc
    // return kInvalidLease so callers never see a half-carved lease.
    try {
        if (p.spec.kind == PoolKind::FixedSlot) {
            size_t slots = (bytes + p.spec.slot_bytes - 1) / p.spec.slot_bytes;
            if (slots != 1) return kInvalidLease;
            int32_t chosen = -1;
            for (uint32_t s = 0; s < p.slot_count; ++s) {
                if (!p.slot_used[s]) {
                    chosen = static_cast<int32_t>(s);
                    break;
                }
            }
            if (chosen < 0) return kInvalidLease;
            info.slot_index = chosen;
            info.offset = static_cast<size_t>(chosen) * p.spec.slot_bytes;
            info.bytes = p.spec.slot_bytes;
            LeaseRec rec;
            rec.info = info;
            impl_->leases.emplace(info.id, rec);  // may throw before mutation
            p.slot_used[static_cast<size_t>(chosen)] = 1;
            ++p.live_slots;
        } else {
            const size_t align = alignment ? alignment : p.spec.alignment;
            if (!is_power_of_two(align)) return kInvalidLease;
            std::vector<FreeBlock>::iterator chosen = p.free_blocks.end();
            size_t chosen_off = 0;
            for (auto it = p.free_blocks.begin(); it != p.free_blocks.end(); ++it) {
                size_t off = align_up(it->offset, align);
                size_t pad = off - it->offset;
                if (it->size >= pad && it->size - pad >= bytes) {
                    chosen = it;
                    chosen_off = off;
                    break;
                }
            }
            if (chosen == p.free_blocks.end()) return kInvalidLease;
            const size_t blk_off = chosen->offset;
            const size_t blk_size = chosen->size;
            // Build the next free list off to the side (may throw; no state
            // has been modified yet).
            std::vector<FreeBlock> next;
            next.reserve(p.free_blocks.size() + 1);
            for (auto it = p.free_blocks.begin(); it != p.free_blocks.end(); ++it) {
                if (it != chosen) next.push_back(*it);
            }
            if (chosen_off > blk_off) {
                next.push_back(FreeBlock{blk_off, chosen_off - blk_off});
            }
            const size_t end = chosen_off + bytes;
            const size_t blk_end = blk_off + blk_size;
            if (end < blk_end) {
                next.push_back(FreeBlock{end, blk_end - end});
            }
            std::sort(next.begin(), next.end(),
                      [](const FreeBlock & a, const FreeBlock & b) { return a.offset < b.offset; });
            info.offset = chosen_off;
            info.slot_index = -1;
            LeaseRec rec;
            rec.info = info;
            impl_->leases.emplace(info.id, rec);  // may throw before mutation
            p.free_blocks.swap(next);             // noexcept commit
        }
    } catch (...) {
        return kInvalidLease;
    }

    impl_->next_lease_id = info.id;
    impl_->generation_counter = info.generation;
    info.ptr = static_cast<char *>(p.base) + info.offset;
    // Patch the stored LeaseRec.ptr/id view (LeaseRec holds a copy).
    auto it = impl_->leases.find(info.id);
    if (it != impl_->leases.end()) it->second.info.ptr = info.ptr;
    p.used_bytes += info.bytes;
    ++p.live_leases;
    impl_->maybe_update_peak();
    return info.id;
}

uint64_t VramManager::alloc_slot(uint32_t pool_index, Owner owner, uint32_t session_id,
                                 int32_t slot_index) {
    if (!impl_->initialized || pool_index >= impl_->pools.size()) return kInvalidLease;
    Pool & p = impl_->pools[pool_index];
    if (p.spec.kind != PoolKind::FixedSlot) return kInvalidLease;
    ++impl_->alloc_calls;

    int32_t chosen = -1;
    if (slot_index >= 0) {
        if (static_cast<uint32_t>(slot_index) >= p.slot_count) return kInvalidLease;
        if (p.slot_used[static_cast<size_t>(slot_index)]) return kInvalidLease;
        chosen = slot_index;
    } else {
        for (uint32_t s = 0; s < p.slot_count; ++s) {
            if (!p.slot_used[s]) {
                chosen = static_cast<int32_t>(s);
                break;
            }
        }
        if (chosen < 0) return kInvalidLease;
    }
    p.slot_used[static_cast<size_t>(chosen)] = 1;
    ++p.live_slots;

    Lease info;
    info.id = ++impl_->next_lease_id;
    info.pool_index = pool_index;
    info.slot_index = chosen;
    info.offset = static_cast<size_t>(chosen) * p.spec.slot_bytes;
    info.bytes = p.spec.slot_bytes;
    info.ptr = static_cast<char *>(p.base) + info.offset;
    info.generation = ++impl_->generation_counter;
    info.purpose = p.spec.purpose;
    info.owner = owner;
    info.session_id = session_id;

    LeaseRec rec;
    rec.info = info;
    impl_->leases.emplace(info.id, rec);
    p.used_bytes += info.bytes;
    ++p.live_leases;
    impl_->maybe_update_peak();
    return info.id;
}

void VramManager::retain(uint64_t lease_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return;
    ++it->second.refcount;
}

bool VramManager::release(uint64_t lease_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return false;
    LeaseRec & rec = it->second;
    ++impl_->release_calls;
    if (!rec.live || rec.pinned) return false;
    if (rec.info.state == ResidencyState::Active) return false; // deactivate first
    if (rec.refcount > 1) {
        --rec.refcount;
        return false;
    }
    if (!impl_->retire_locked(rec, false, 0)) return false;
    rec.refcount = 0;
    return true;
}

bool VramManager::release_after(uint64_t lease_id, uint64_t fence_event) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return false;
    LeaseRec & rec = it->second;
    ++impl_->release_calls;
    if (!rec.live || rec.pinned) return false;
    if (rec.info.state == ResidencyState::Active) return false; // deactivate first
    if (rec.refcount > 1) {
        --rec.refcount;
        return false;
    }
    if (!impl_->retire_locked(rec, true, fence_event)) return false;
    rec.refcount = 0;
    return true;
}

size_t VramManager::poll_reap(const std::function<bool(uint64_t)> & event_ready) {
    if (!impl_->initialized) return 0;
    ++impl_->reap_calls;
    std::vector<uint64_t> reap;
    for (uint64_t id : impl_->dead_ids) {
        auto it = impl_->leases.find(id);
        if (it == impl_->leases.end() || it->second.live) continue;
        const LeaseRec & rec = it->second;
        if (!rec.has_fence || rec.fence_event == 0) {
            reap.push_back(id);
        } else if (!event_ready || event_ready(rec.fence_event)) {
            reap.push_back(id);
        }
    }
    for (uint64_t id : reap) {
        auto it = impl_->leases.find(id);
        if (it != impl_->leases.end() && !it->second.live) {
            LeaseRec copy = it->second;
            impl_->free_resources_locked(copy);
        }
    }
    return reap.size();
}

bool VramManager::release_now(uint64_t lease_id) {
    if (!impl_->initialized) return false;
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return false;
    LeaseRec & rec = it->second;
    if (!rec.live || rec.pinned || rec.refcount > 1) return false;
    if (rec.info.state == ResidencyState::Active) return false;
    if (rec.has_pending) return false;
    ++impl_->release_calls;
    rec.refcount = 0;
    LeaseRec copy = rec;
    impl_->free_resources_locked(copy);
    return true;
}

size_t VramManager::reap_all() {
    if (!impl_->initialized) return 0;
    std::vector<uint64_t> ids;
    for (const auto & kv : impl_->leases) {
        if (!kv.second.live) ids.push_back(kv.first);
    }
    for (uint64_t id : ids) {
        auto it = impl_->leases.find(id);
        if (it != impl_->leases.end() && !it->second.live) {
            LeaseRec copy = it->second;
            impl_->free_resources_locked(copy);
        }
    }
    return ids.size();
}

// ---------------------------------------------------------------------------
// Residency state machine + migration tickets
// ---------------------------------------------------------------------------
bool VramManager::set_tag(uint64_t lease_id, uint32_t layer, int32_t block_id, int32_t expert_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    it->second.info.layer = layer;
    it->second.info.block_id = block_id;
    it->second.info.expert_id = expert_id;
    return true;
}

bool VramManager::mark_dirty(uint64_t lease_id, bool dirty) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    it->second.info.dirty = dirty;
    return true;
}

bool VramManager::is_dirty(uint64_t lease_id) const {
    auto it = impl_->leases.find(lease_id);
    return it != impl_->leases.end() && it->second.info.dirty;
}

ResidencyState VramManager::residency(uint64_t lease_id) const {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return ResidencyState::Free;
    return it->second.info.state;
}

bool VramManager::activate(uint64_t lease_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    if (it->second.info.state != ResidencyState::Ready) return false;
    it->second.info.state = ResidencyState::Active;
    return true;
}

bool VramManager::deactivate(uint64_t lease_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    if (it->second.info.state != ResidencyState::Active) return false;
    it->second.info.state = ResidencyState::Ready;
    return true;
}

bool VramManager::begin_load(uint64_t lease_id, uint64_t dma_event) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    LeaseRec & rec = it->second;
    ResidencyState st = rec.info.state;
    if (st != ResidencyState::Ready && st != ResidencyState::Reserved) return false;
    if (rec.has_pending) return false;
    try { impl_->pending_ids.insert(rec.info.id); } catch (...) { return false; }
    rec.info.state = ResidencyState::Loading;
    rec.has_pending = true;
    rec.pending_event = dma_event;
    rec.pending_target = ResidencyState::Ready;
    return true;
}

bool VramManager::begin_spill(uint64_t lease_id, uint64_t dma_event) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    LeaseRec & rec = it->second;
    if (rec.pinned) return false;                                      // PINNED cannot be evicted
    if (rec.info.state != ResidencyState::Ready) return false;         // ACTIVE must be deactivated first
    if (rec.has_pending) return false;
    try { impl_->pending_ids.insert(rec.info.id); } catch (...) { return false; }
    rec.info.state = ResidencyState::Spilling;
    rec.has_pending = true;
    rec.pending_event = dma_event;
    rec.pending_target = ResidencyState::Ready;
    return true;
}

size_t VramManager::poll_transitions(const std::function<bool(uint64_t)> & event_ready) {
    if (!impl_->initialized || impl_->pending_ids.empty()) return 0;
    std::vector<uint64_t> done;
    try {
        done.reserve(impl_->pending_ids.size());
        for (uint64_t id : impl_->pending_ids) {
            auto it = impl_->leases.find(id);
            if (it == impl_->leases.end() || !it->second.live || !it->second.has_pending) continue;
            const LeaseRec & rec = it->second;
            const bool ready = (!event_ready) || (rec.pending_event == 0) || event_ready(rec.pending_event);
            if (ready) done.push_back(id);
        }
    } catch (...) {
        // Preserve non-throwing poll contract: no lease state touched yet.
        return 0;
    }
    for (uint64_t id : done) {
        auto it = impl_->leases.find(id);
        if (it == impl_->leases.end()) continue;
        LeaseRec & rec = it->second;
        const bool was_spilling = (rec.info.state == ResidencyState::Spilling);
        rec.info.state = rec.pending_target;
        rec.has_pending = false;
        rec.pending_event = 0;
        if (was_spilling) rec.info.dirty = false; // writeback completed
        impl_->pending_ids.erase(id);
    }
    return done.size();
}

bool VramManager::poll_transition(uint64_t lease_id,
                                  const std::function<bool(uint64_t)> & event_ready) {
    if (!impl_->initialized) return false;
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return false;
    LeaseRec & rec = it->second;
    if (!rec.live || !rec.has_pending) return false;
    const bool ready = (!event_ready) || (rec.pending_event == 0) || event_ready(rec.pending_event);
    if (!ready) return false;
    const bool was_spilling = (rec.info.state == ResidencyState::Spilling);
    rec.info.state = rec.pending_target;
    rec.has_pending = false;
    rec.pending_event = 0;
    if (was_spilling) rec.info.dirty = false; // writeback completed
    impl_->pending_ids.erase(lease_id);
    return true;
}

uint64_t VramManager::commit_speculative(uint64_t lease_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return 0;
    LeaseRec & rec = it->second;
    if (rec.has_pending) return 0;
    if (rec.info.state == ResidencyState::Loading || rec.info.state == ResidencyState::Spilling)
        return 0;
    rec.info.dirty = false;
    rec.info.generation = ++impl_->generation_counter;
    ++impl_->generation_bumps;
    return rec.info.generation;
}

bool VramManager::rollback_speculative(uint64_t lease_id, uint64_t fence_event) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    LeaseRec & rec = it->second;
    if (rec.pinned || rec.refcount > 1) return false;
    if (!impl_->retire_locked(rec, fence_event != 0, fence_event)) return false;
    rec.info.dirty = false;           // tentative dirty pages are discarded, never written back
    rec.refcount = 0;
    return true;
}

bool VramManager::lease_info(uint64_t lease_id, Lease * out) const {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return false;
    if (out) *out = it->second.info;
    return true;
}

bool VramManager::lease_valid(uint64_t lease_id) const {
    auto it = impl_->leases.find(lease_id);
    return it != impl_->leases.end() && it->second.live;
}

int32_t VramManager::refcount(uint64_t lease_id) const {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return 0;
    return static_cast<int32_t>(it->second.refcount);
}

bool VramManager::pin(uint64_t lease_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    ResidencyState st = it->second.info.state;
    if (st != ResidencyState::Ready && st != ResidencyState::Active) return false;
    it->second.pinned = true;
    it->second.info.state = ResidencyState::Pinned;
    return true;
}

bool VramManager::unpin(uint64_t lease_id) {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end() || !it->second.live) return false;
    if (it->second.info.state != ResidencyState::Pinned) return false;
    it->second.pinned = false;
    it->second.info.state = ResidencyState::Ready;
    return true;
}

bool VramManager::pinned(uint64_t lease_id) const {
    auto it = impl_->leases.find(lease_id);
    return it != impl_->leases.end() && it->second.pinned;
}

uint64_t VramManager::generation(uint64_t lease_id) const {
    auto it = impl_->leases.find(lease_id);
    if (it == impl_->leases.end()) return 0;
    return it->second.info.generation;
}

void * VramManager::pool_base(uint32_t pool_index) const {
    if (pool_index >= impl_->pools.size()) return nullptr;
    return impl_->pools[pool_index].base;
}

size_t VramManager::pool_bytes(uint32_t pool_index) const {
    if (pool_index >= impl_->pools.size()) return 0;
    return impl_->pools[pool_index].spec.bytes;
}

int VramManager::find_pool(const std::string & name) const {
    for (size_t i = 0; i < impl_->pools.size(); ++i) {
        if (impl_->pools[i].spec.name == name) return static_cast<int>(i);
    }
    return -1;
}

void VramManager::stats(Stats * out) const {
    if (!out) return;
    Stats s;
    s.usable_bytes = impl_->plan.usable_bytes;
    s.reserve_bytes = impl_->plan.reserve_bytes;
    s.alloc_calls = impl_->alloc_calls;
    s.release_calls = impl_->release_calls;
    s.reap_calls = impl_->reap_calls;
    s.generation_bumps = impl_->generation_bumps;
    s.peak_bytes = impl_->peak_bytes;
    for (const Pool & p : impl_->pools) {
        PoolStats ps;
        ps.name = p.spec.name;
        ps.purpose = p.spec.purpose;
        ps.kind = p.spec.kind;
        ps.capacity_bytes = p.spec.bytes;
        ps.used_bytes = p.used_bytes;
        ps.retired_bytes = p.retired_bytes;
        ps.peak_bytes = p.peak_bytes;
        ps.live_leases = p.live_leases;
        ps.live_slots = p.live_slots;
        s.pool_total_bytes += p.spec.bytes;
        s.used_bytes += p.used_bytes;
        s.retired_bytes += p.retired_bytes;
        s.live_leases += p.live_leases;
        s.pools.push_back(std::move(ps));
    }
    for (const auto & kv : impl_->leases) {
        const LeaseRec & rec = kv.second;
        if (!rec.live) {
            ++s.retired_leases;
            continue;
        }
        const uint32_t idx = static_cast<uint32_t>(rec.info.state);
        if (idx < static_cast<uint32_t>(ResidencyState::Count)) ++s.state_counts[idx];
    }
    *out = std::move(s);
}

uint32_t VramManager::live_leases() const {
    uint32_t n = 0;
    for (const auto & kv : impl_->leases) {
        if (kv.second.live) ++n;
    }
    return n;
}


// ---------------------------------------------------------------------------
// StateLayout / backend accessor helpers
// ---------------------------------------------------------------------------
std::vector<PoolSpec> StateLayout::to_pool_specs() const {
    std::vector<PoolSpec> out;
    out.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const StateLayoutEntry & e = entries[i];
        PoolSpec s;
        s.name = e.name.empty() ? ("layout_" + std::to_string(i)) : e.name;
        if (e.layer != 0) s.name += ".layer" + std::to_string(e.layer);
        // Ensure unique pool names even if entries collide.
        for (size_t k = 0; out.size() > 0 && k < out.size(); ++k) {
            if (out[k].name == s.name) {
                s.name += "#" + std::to_string(i);
                break;
            }
        }
        s.purpose = e.purpose;
        s.kind = e.slab ? PoolKind::Arena : PoolKind::FixedSlot;
        s.slot_bytes = e.slab ? 0 : e.element_bytes;
        s.bytes = e.element_bytes * e.element_count;
        s.alignment = e.alignment;
        out.push_back(std::move(s));
    }
    return out;
}

bool VramManager::init_from_layout(const StateLayout & layout, size_t usable_bytes,
                                   size_t reserve_bytes, IMemoryBackend * backend,
                                   std::string * err) {
    BudgetPlan plan;
    plan.usable_bytes = usable_bytes;
    plan.reserve_bytes = reserve_bytes;
    plan.pools = layout.to_pool_specs();
    return init(plan, backend, err);
}

IMemoryBackend * VramManager::backend() const { return impl_->backend; }

} // namespace si::memory
