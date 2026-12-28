#include "model_memory_service.hpp"

#include <algorithm>
#include <cstring>

namespace si {

ModelMemoryService::ModelMemoryService() = default;

ModelMemoryService::~ModelMemoryService() { shutdown(); }

bool ModelMemoryService::init(const si_backend_driver_api_t * driver,
                              uint32_t card_index,
                              const ModelMemoryConfig & config,
                              std::string * err) {
    auto fail = [&](const std::string & msg) {
        if (err) *err = "ModelMemoryService::init: " + msg;
        return false;
    };
    if (initialized()) return fail("already initialized");
    const int vrc = si_backend_driver_validate(driver, 0);
    if (vrc != 0) return fail("invalid backend driver contract (code " +
                              std::to_string(vrc) + ")");

    std::memset(&probe_, 0, sizeof(probe_));
    if (driver->probe(&probe_) != 0) return fail("driver probe failed");
    if (probe_.abi_version != SI_BACKEND_DRIVER_ABI_VERSION)
        return fail("driver probe abi_version mismatch");
    if (probe_.struct_size < sizeof(probe_))
        return fail("driver probe struct_size too small");
    const uint32_t required_caps = SI_BACKEND_CAP_ASYNC_COPY | SI_BACKEND_CAP_DEVICE_SYNC;
    if ((probe_.capabilities & required_caps) != required_caps)
        return fail("driver missing required capabilities");
    if (card_index > probe_.max_card_index)
        return fail("card_index exceeds driver max_card_index");

    si_backend_card_t * card = nullptr;
    if (driver->open_card(card_index, &card) != 0 || !card)
        return fail("driver open_card failed");

    si_backend_mem_info_t mem{};
    if (driver->mem_info(card, &mem) != 0 || mem.total_bytes == 0)
        return fail("driver mem_info failed");

    auto backend = std::make_unique<mem::DriverMemoryBackend>(driver, card);
    auto manager = std::make_unique<mem::VramManager>();
    uint64_t usable = std::min(mem.total_bytes, mem.free_bytes);
    if (usable == 0) usable = mem.total_bytes;
    if (config.reserve_bytes >= usable) {
        driver->close_card(card);
        return fail("reserve_bytes exceeds available device memory");
    }
    uint64_t arena_bytes = config.arena_bytes;
    if (arena_bytes == 0) arena_bytes = usable - config.reserve_bytes;
    if (arena_bytes == 0 || arena_bytes > usable - config.reserve_bytes) {
        driver->close_card(card);
        return fail("invalid arena_bytes");
    }
    mem::BudgetPlan plan;
    plan.usable_bytes = static_cast<size_t>(usable);
    plan.reserve_bytes = static_cast<size_t>(config.reserve_bytes);
    mem::PoolSpec spec;
    spec.name = "device_arena";
    spec.purpose = mem::Purpose::Custom;
    spec.kind = mem::PoolKind::Arena;
    spec.bytes = static_cast<size_t>(arena_bytes);
    spec.alignment = config.pool_alignment;
    plan.pools.push_back(spec);
    std::string init_err;
    if (!manager->init(plan, backend.get(), &init_err)) {
        driver->close_card(card);
        return fail("VramManager init failed: " + init_err);
    }

    void * copy_stream = nullptr;
    if (config.create_copy_stream) {
        copy_stream = backend->stream_create(true);
        if (!copy_stream) {
            manager->shutdown();
            driver->close_card(card);
            return fail("driver copy stream_create failed");
        }
    }
    auto adapter = std::make_unique<mem::VramBackendAdapter>();
    std::string adapter_err;
    const mem::MemoryStatus st = adapter->init(manager.get(), driver, card,
                                               copy_stream, &adapter_err);
    if (st != mem::MemoryStatus::Ok) {
        if (copy_stream) backend->stream_destroy(copy_stream);
        manager->shutdown();
        driver->close_card(card);
        return fail("VramBackendAdapter init failed: " + adapter_err);
    }

    driver_ = driver;
    card_ = card;
    backend_ = std::move(backend);
    manager_ = std::move(manager);
    adapter_ = std::move(adapter);
    copy_stream_ = copy_stream;
    if (err) err->clear();
    return true;
}

void ModelMemoryService::shutdown() {
    if (adapter_) {
        (void)adapter_->shutdown();
        adapter_.reset();
    }
    if (copy_stream_ && backend_) {
        (void)backend_->stream_destroy(copy_stream_);
        copy_stream_ = nullptr;
    }
    if (manager_) {
        manager_->shutdown();
        manager_.reset();
    }
    backend_.reset();
    if (driver_ && card_) {
        driver_->close_card(card_);
    }
    card_ = nullptr;
    driver_ = nullptr;
    std::memset(&probe_, 0, sizeof(probe_));
}

} // namespace si
