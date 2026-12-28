// MemoryInstance implementation — see include/shallow_infra/memory/instance.hpp.
#include "shallow_infra/memory/instance.hpp"

#include <limits>
#include <mutex>
#include <vector>

namespace si::memory {

struct MemoryInstance::Impl {
    struct Slot {
        void * ptr = nullptr;
        uint64_t generation = 0;
        HandleKind kind = HandleKind::PagePool;
    };

    mutable std::mutex mu;
    bool created = false;
    IMemoryBackend * backend = nullptr;
    VramManager manager;  // the single process-wide ledger
    size_t budget_bytes = 0;
    std::vector<Slot> slots;
    uint32_t live = 0;

    static uint64_t encode(uint32_t index, uint64_t generation) {
        return (generation << 32) | static_cast<uint64_t>(index + 1u);
    }
    static bool decode(uint64_t token, uint32_t * index, uint64_t * generation) {
        const uint32_t low = static_cast<uint32_t>(token & 0xFFFFFFFFu);
        const uint64_t gen = token >> 32;
        if (low == 0 || gen == 0) return false;
        *index = low - 1u;
        *generation = gen;
        return true;
    }
};

MemoryInstance::MemoryInstance() : impl_(new Impl()) {}
MemoryInstance::~MemoryInstance() = default;

MemoryInstance & MemoryInstance::global() {
    static MemoryInstance instance;
    return instance;
}

MemoryStatus MemoryInstance::create(IMemoryBackend * backend,
                                    size_t hbm_budget_bytes, std::string * err) {
    auto fail = [&](MemoryStatus st, const char * m) {
        if (err) *err = std::string("MemoryInstance::create: ") + m;
        return st;
    };
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->created) return fail(MemoryStatus::AlreadyExists, "instance already exists");
    if (!backend) return fail(MemoryStatus::InvalidArgument, "null backend");
    if (impl_->manager.initialized())
        return fail(MemoryStatus::AlreadyExists, "VramManager already initialised");

    size_t budget = hbm_budget_bytes;
    if (budget == 0) {
        MemoryInfo mi;
        if (!backend->memory_info(&mi) || mi.free_bytes == 0)
            return fail(MemoryStatus::AllocFailed, "memory_info reported no free HBM");
        budget = mi.free_bytes;
    }
    if (budget < 1024 || budget > std::numeric_limits<size_t>::max() / 2)
        return fail(MemoryStatus::InvalidArgument, "invalid hbm_budget_bytes");

    BudgetPlan plan;
    plan.usable_bytes = budget;
    plan.reserve_bytes = 0;
    PoolSpec arena;
    arena.name = "device_arena";
    arena.purpose = Purpose::KVCachePages;
    arena.kind = PoolKind::Arena;
    arena.bytes = budget;
    arena.slot_bytes = 0;
    arena.alignment = 256;
    plan.pools.push_back(arena);

    std::string mgr_err;
    if (!impl_->manager.init(plan, backend, &mgr_err))
        return fail(MemoryStatus::AllocFailed, mgr_err.c_str());

    impl_->backend = backend;
    impl_->budget_bytes = budget;
    impl_->created = true;
    impl_->live = 0;
    if (err) err->clear();
    return MemoryStatus::Ok;
}

MemoryStatus MemoryInstance::destroy(std::string * err) {
    auto fail = [&](MemoryStatus st, const char * m) {
        if (err) *err = std::string("MemoryInstance::destroy: ") + m;
        return st;
    };
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->created) return fail(MemoryStatus::NoInstance, "no instance");
    if (impl_->live != 0) return fail(MemoryStatus::Busy, "live handles remain");
    if (impl_->manager.live_leases() != 0)
        return fail(MemoryStatus::Busy, "VramManager leases remain");
    impl_->manager.shutdown();
    impl_->backend = nullptr;
    impl_->budget_bytes = 0;
    impl_->created = false;
    if (err) err->clear();
    return MemoryStatus::Ok;
}

bool MemoryInstance::created() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->created;
}

IMemoryBackend * MemoryInstance::backend() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->backend;
}

VramManager & MemoryInstance::manager() { return impl_->manager; }
const VramManager & MemoryInstance::manager() const { return impl_->manager; }

size_t MemoryInstance::hbmBudgetBytes() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->budget_bytes;
}

uint64_t MemoryInstance::addHandle(void * ptr, HandleKind kind) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->created) return 0;
    for (uint32_t i = 0; i < impl_->slots.size(); ++i) {
        Impl::Slot & s = impl_->slots[i];
        if (s.ptr != nullptr) continue;
        s.generation = (s.generation == 0xFFFFFFFFull) ? 1 : s.generation + 1;
        s.ptr = ptr;
        s.kind = kind;
        ++impl_->live;
        return Impl::encode(i, s.generation);
    }
    if (impl_->slots.size() >= 0xFFFFFFFEu) return 0;
    Impl::Slot s;
    s.generation = 1;
    s.ptr = ptr;
    s.kind = kind;
    impl_->slots.push_back(s);
    ++impl_->live;
    return Impl::encode(static_cast<uint32_t>(impl_->slots.size() - 1), s.generation);
}

void * MemoryInstance::lookupHandle(uint64_t handle, HandleKind kind) const {
    uint32_t index = 0;
    uint64_t gen = 0;
    if (!Impl::decode(handle, &index, &gen)) return nullptr;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->created || index >= impl_->slots.size()) return nullptr;
    const Impl::Slot & s = impl_->slots[index];
    if (s.ptr == nullptr || s.generation != gen || s.kind != kind) return nullptr;
    return s.ptr;
}

bool MemoryInstance::removeHandle(uint64_t handle, HandleKind kind, void ** out_ptr) {
    uint32_t index = 0;
    uint64_t gen = 0;
    if (!Impl::decode(handle, &index, &gen)) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->created || index >= impl_->slots.size()) return false;
    Impl::Slot & s = impl_->slots[index];
    if (s.ptr == nullptr || s.generation != gen || s.kind != kind) return false;
    if (out_ptr) *out_ptr = s.ptr;
    s.ptr = nullptr;
    if (impl_->live > 0) --impl_->live;
    return true;
}

uint32_t MemoryInstance::liveHandles() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->live;
}

}  // namespace si::memory
