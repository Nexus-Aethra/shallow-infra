// DevicePageTable implementation — see include/shallow_infra/memory/device_page_table.hpp.
#include "shallow_infra/memory/device_page_table.hpp"

namespace si::memory {

MemoryStatus DevicePageTable::init(const PageTableConfig & cfg, VramManager * mgr,
                                   IMemoryBackend * backend, void * copy_stream,
                                   std::string * err) {
    if (core_.initialized()) {
        if (err) *err = "DevicePageTable::init: already initialized";
        return MemoryStatus::AlreadyExists;
    }
    if (cfg.num_logical_pages == 0) {
        if (err) *err = "DevicePageTable::init: num_logical_pages must be > 0";
        return MemoryStatus::InvalidArgument;
    }
    std::string core_err;
    const MemoryStatus st = core_.init(cfg.num_logical_pages, mgr, backend,
                                       copy_stream, &core_err);
    if (st != MemoryStatus::Ok) {
        if (err) *err = "DevicePageTable::init: " + core_err;
        return st;
    }
    cfg_ = cfg;
    if (err) err->clear();
    return MemoryStatus::Ok;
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