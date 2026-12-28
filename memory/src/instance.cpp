// MemoryInstance implementation — see include/shallow_infra/memory/instance.hpp.
#include "shallow_infra/memory/instance.hpp"

namespace si::memory {

MemoryInstance & MemoryInstance::global() {
    static MemoryInstance instance;
    return instance;
}

bool MemoryInstance::create(IMemoryBackend * backend, IPageBackingStore * backing,
                            std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "MemoryInstance::create: " + m;
        return false;
    };
    if (created_.load()) return fail("instance already exists");
    if (!backend) return fail("null backend");
    if (backing && backing->apiVersion() != kPageBackingStoreApiVersion)
        return fail("unsupported IPageBackingStore::apiVersion");
    bool expected = false;
    if (!created_.compare_exchange_strong(expected, true))
        return fail("instance already exists");
    backend_ = backend;
    backing_ = backing;
    handles_.store(0);
    if (err) err->clear();
    return true;
}

bool MemoryInstance::destroy(std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "MemoryInstance::destroy: " + m;
        return false;
    };
    if (!created_.load()) return fail("no instance");
    if (handles_.load() != 0) return fail("live handles remain (BUSY)");
    manager_.shutdown();
    backend_ = nullptr;
    backing_ = nullptr;
    created_.store(false);
    if (err) err->clear();
    return true;
}

}  // namespace si::memory