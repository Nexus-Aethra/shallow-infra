// shallow-infra-memory — ITierStore: boundary contract for the NexusDB
// vram-engine (software virtual VRAM / multi-tier page manager).
//
// FINAL LAYERING (docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md §2A):
//
//   ┌───────────────────────── NexusDB vram-engine ─────────────────────────┐
//   │  ITierStore (implemented in NexusDB, NOT in this library)             │
//   │  统一虚拟页表 / 逻辑页 authority；                                    │
//   │  HBM ↔ Host RAM ↔ NexusDB page store 三级 tier manager；               │
//   │  UlaCache 式跨层页关联 / lease / generation / COW / savepoint / 驱逐策略│
//   │  Host RAM tier = pageable/page-cache 大池 + 小 pinned staging ring     │
//   │  (ulimit -l 约 8 MiB，禁止整块 mlock；GTT 待验证)                      │
//   └───────┬──────────────────────────────────────────┬───────────────────┘
//           │ 控制面边界调用（token 边界/批量，非 per-token）│ 第二步（NVMe/冷页）
//           ▼                                            ▼
//   ┌───────────────────────────────┐        ┌────────────────────────────┐
//   │ shallow-infra-memory          │        │ IPageBackingStore          │
//   │  = HBM / device backend adapter│        │  (NexusDB storage engine / │
//   │  IMemoryBackend (alloc/H2D/D2H │        │   NVMe page store adapter) │
//   │   /event/device ptr)           │        │  冷页/小数据按需存档        │
//   │  VramPagePool (HBM 物理层)     │        └────────────────────────────┘
//   │  DevicePageTable / SegmentTable│
//   │  (active device PTE 发布)      │
//   └───────────────────────────────┘
//
// Rules:
//   * shallow-infra-memory 不实现逻辑页持久化/WAL/前缀缓存/文件页存储/驱逐策略，
//     也不保留第二套 VramManager 权威（旧 VramManager 仅为兼容保留，新路径以
//     NexusDB vram-engine 为唯一逻辑页权威）；
//   * 第一步只打通 HBM ↔ Host RAM（ITierStore 内部）；第二步通过
//     IPageBackingStore 接 NexusDB storage engine 冷页/小数据按需存档；
//   * 热路径（每 token GPU kernel）只读 device 侧指针（VramPagePool::deviceBase、
//     deviceGenerationTable、DevicePageTable::activeTable + activeGeneration），
//     禁止 per-token SQL / JSON / Vec 反序列化 / WAL fsync / ITierStore 调用；
//   * Host RAM tier 必须用 pageable/page-cache backing + 小 pinned staging ring
//     做 bounce copy；ulimit -l 仅约 8 MiB，禁止整块 mlock；GTT 作为待验证备选。
#pragma once

#include "page_backing_store.hpp"
#include "page_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace si::memory {

constexpr uint32_t kTierStoreApiVersion = 0;

// Default pinned staging budget: well under the ~8 MiB RLIMIT_MEMLOCK so the
// process keeps headroom for backend event/driver pins.
constexpr size_t kDefaultStagingPinBudgetBytes = 4u << 20;  // 4 MiB

enum class MemoryTier : uint8_t {
    Hbm = 0,     // device HBM (VramPagePool physical page)
    HostRam = 1, // pageable host RAM backing (staging ring copies in/out)
    Store = 2,   // NexusDB page store (step 2, via IPageBackingStore)
};

// Unified virtual page-table entry exposed by the vram-engine.
struct TierPageInfo {
    PageKey key;
    uint64_t page_id = 0;        // vram-engine logical page/extent id (non-zero)
    MemoryTier tier = MemoryTier::Store;  // authoritative residency
    uint32_t generation = 0;     // vram-engine page generation (cross-tier ABA)
    uint32_t hbm_generation = 0; // VramPagePool generation when in HBM
    uint32_t hbm_phys = kInvalidPage;
    bool dirty = false;
    bool pinned = false;
    bool leased = false;
    size_t bytes = 0;
    const void * host_ram_ptr = nullptr; // pageable RAM backing (may be nullptr)
};

struct TierStoreQuota {
    size_t hbm_bytes_limit = 0;       // <= HBM pool capacity
    size_t host_ram_bytes_limit = 0;  // pageable RAM budget
    size_t store_bytes_limit = 0;     // cold store budget (step 2)
    size_t pinned_staging_bytes = kDefaultStagingPinBudgetBytes;
};

struct TierStoreStats {
    uint64_t pages = 0;
    uint64_t hbm_pages = 0;
    uint64_t host_ram_pages = 0;
    uint64_t store_pages = 0;
    uint64_t hbm_generation_bumps = 0;
    uint64_t page_generation_bumps = 0;
    uint64_t promote_calls = 0;   // RAM/store -> HBM
    uint64_t demote_calls = 0;    // HBM -> RAM/store
    uint64_t lease_calls = 0;
    uint64_t cow_clones = 0;
    uint64_t savepoints = 0;
    uint64_t failed_ops = 0;      // fail-closed refusals (stale/fence/quota)
    size_t pinned_staging_bytes = 0;
};

// ITierStore — implemented by NexusDB vram-engine.  All methods are control
// plane (token boundaries, prefetch scheduling, CPU predictor); none may be
// called per token on the GPU hot path.
class ITierStore {
public:
    virtual ~ITierStore() = default;
    virtual const char * name() const = 0;
    virtual uint32_t apiVersion() const { return kTierStoreApiVersion; }

    // ---- unified virtual page table ---------------------------------------
    // Ensure a logical page exists (allocates metadata in the vram-engine).
    virtual bool ensurePage(const PageKey & key, size_t bytes,
                            TierPageInfo * out_info, std::string * err) = 0;
    virtual bool lookupPage(const PageKey & key, TierPageInfo * out_info) const = 0;
    virtual bool dropPage(uint64_t page_id, std::string * err) = 0;

    // ---- residency / tier movement (HBM <-> Host RAM step 1) -------------
    // Move the page to `target_tier` asynchronously (HBM<->RAM copies staged
    // through the bounded pinned staging ring; pageable RAM backing holds the
    // data).  Completion is reported by poll(); failures are fail-closed.
    virtual bool promotePage(uint64_t page_id, MemoryTier target_tier,
                             std::string * err) = 0;
    // Demote/evict: drop the page from `tier` (authority/state updated only
    // at poll() completion; generation bumped when HBM phys page is recycled).
    virtual bool demotePage(uint64_t page_id, MemoryTier from_tier,
                            std::string * err) = 0;
    // Bind/clear the cold-tier backing (NexusDB storage engine, step 2).
    virtual bool setBackingStore(IPageBackingStore * backing,
                                 std::string * err) = 0;
    virtual IPageBackingStore * backingStore() const = 0;

    // ---- lease / generation ------------------------------------------------
    // Acquire a cross-tier lease on the page (blocks demotion/eviction while
    // held).  Returns the page's current generation for stale checks.
    virtual bool acquireLease(uint64_t page_id, uint32_t * out_generation,
                              std::string * err) = 0;
    // Release a lease; with a non-null fence token the vram-engine retires the
    // HBM copy only after poll() observes the fence ready.
    virtual bool releaseLease(uint64_t page_id, uint32_t generation,
                              void * compute_fence, std::string * err) = 0;
    virtual bool pageGeneration(uint64_t page_id, uint32_t * out_generation) const = 0;

    // ---- savepoint / COW ---------------------------------------------------
    virtual bool createSavepoint(uint64_t * out_savepoint_id,
                                 std::string * err) = 0;
    virtual bool rollbackToSavepoint(uint64_t savepoint_id,
                                     std::string * err) = 0;
    virtual bool releaseSavepoint(uint64_t savepoint_id, std::string * err) = 0;
    virtual bool cowClonePage(uint64_t page_id, uint64_t * out_clone_page_id,
                              std::string * err) = 0;

    // ---- quota / stats / completion ---------------------------------------
    virtual bool quota(TierStoreQuota * out) const = 0;
    virtual bool setQuota(const TierStoreQuota & quota, std::string * err) = 0;
    virtual void stats(TierStoreStats * out) const = 0;
    // Complete async tier moves / fence-bound releases.  Returns count.
    virtual size_t poll() = 0;
};

}  // namespace si::memory