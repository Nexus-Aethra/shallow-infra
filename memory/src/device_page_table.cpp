// DevicePageTable implementation — see include/shallow_infra/memory/device_page_table.hpp.
#include "shallow_infra/memory/device_page_table.hpp"

namespace si::memory {

bool DevicePageTable::init(const PageTableConfig & cfg, IMemoryBackend * backend,
                           void * copy_stream, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "DevicePageTable::init: " + m;
        return false;
    };
    if (core_.initialized()) return fail("already initialized");
    if (cfg.num_logical_pages == 0) return fail("num_logical_pages must be > 0");
    std::string core_err;
    if (!core_.init(cfg.num_logical_pages, backend, copy_stream, &core_err))
        return fail(core_err);
    cfg_ = cfg;
    if (err) err->clear();
    return true;
}

void DevicePageTable::shutdown() {
    core_.shutdown();
    cfg_ = PageTableConfig{};
}

bool DevicePageTable::beginUpdate(std::string * err) {
    std::string core_err;
    if (!core_.beginUpdate(&core_err)) {
        if (err) *err = "DevicePageTable::beginUpdate: " + core_err;
        return false;
    }
    if (err) err->clear();
    return true;
}

bool DevicePageTable::setPte(uint32_t logical_page, const Pte & pte) {
    return core_.setEntry(logical_page, pte);
}

bool DevicePageTable::clearPte(uint32_t logical_page) {
    return core_.clearEntry(logical_page);
}

bool DevicePageTable::publishAsync(void ** out_event, std::string * err) {
    std::string core_err;
    if (!core_.publishAsync(out_event, &core_err)) {
        if (err) *err = "DevicePageTable::publishAsync: " + core_err;
        return false;
    }
    if (err) err->clear();
    return true;
}

bool DevicePageTable::commitGeneration(void * compute_fence_event,
                                       std::string * err) {
    std::string core_err;
    if (!core_.commitGeneration(compute_fence_event, &core_err)) {
        if (err) *err = "DevicePageTable::commitGeneration: " + core_err;
        return false;
    }
    if (err) err->clear();
    return true;
}

}  // namespace si::memory