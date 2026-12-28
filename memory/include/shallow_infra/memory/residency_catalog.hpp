// shallow-infra-memory — ResidencyCatalog / ObjectDesc: unified placement &
// mapping descriptors for EVERY resident object class, owned by the NexusDB
// vram-engine (single placement / mapping / budget authority).
//
// Scope of the authority (docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md §2B):
//   1. Non-expert model params — loaded from NVMe/extents/page store into
//      RAM/HBM at model load / model switch; fixed resident regions use
//      MappingKind::ExtentMap (extent/region mapping, NOT per-token pages),
//      optional host RAM shadow / big-table mmap;
//   2. Expert params — coarse-grained segment table (expert block / quant
//      aligned) + predictive async prefetch, cold source from NexusDB
//      storage/page cache; MappingKind::SegmentTable;
//   3. Runtime state (KV/GDN/indexer/MTP) — virtual page table per
//      session/layer, HBM <-> RAM <-> NVMe tiering; MappingKind::PageTable;
//   4. Big lookup tables (PLE etc.) — host mmap / page cache / CPU lookup
//      (PLE crate approach), not forced into HBM; MappingKind::HostMmap.
//
// The device adapter (shallow-infra-memory) only EXECUTES: raw HBM alloc /
// H2D / D2H / events / device PTE & segment table publish (VramPagePool,
// DevicePageTable, SegmentTable).  It is NOT the authority for placement,
// mapping choice, budget or eviction policy.  NexusDB is.
//
// Phase 1 (POC): HBM <-> host RAM path + descriptors/catalog only.  No NVMe
// hot path, no per-token scheduling.  Phase 2 attaches the NexusDB storage
// engine as cold tier (IPageBackingStore).  Hot path never runs per-token
// SQL/JSON/Vec/WAL fsync/catalog calls.
#pragma once

#include "page_types.hpp"
#include "tier_store.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace si::memory {

constexpr uint32_t kResidencyCatalogApiVersion = 0;

// ---- object classes & mapping kinds ---------------------------------------
enum class ObjectClass : uint16_t {
    ModelParamResident = 0,  // non-expert weights, fixed resident
    ExpertParam = 1,         // MoE expert blocks (quant aligned segments)
    RuntimeState = 2,        // KV / GDN / indexer / MTP session state
    LookupTable = 3,         // PLE and other big lookup tables
};

enum class MappingKind : uint8_t {
    ExtentMap = 0,    // fixed extent/region (no per-token remap)
    SegmentTable = 1, // coarse segment table + predictive async prefetch
    PageTable = 2,    // virtual page table (per session/layer, double-buffered PTE)
    HostMmap = 3,     // host mmap / page cache, CPU lookup
};

// Policy bitfield (combined per object; e.g. RuntimeState = PageLru|UlaCacheLinked).
enum ResidencyPolicyBits : uint32_t {
    kPolicyNone = 0,
    kPolicyPinned = 1u << 0,           // fixed resident, never evicted
    kPolicySegmentPrefetch = 1u << 1,  // predictive async prefetch
    kPolicyPageLru = 1u << 2,          // LRU-managed virtual pages
    kPolicyPersistent = 1u << 3,       // duplicated/backed in persistent store
    kPolicyUlaCacheLinked = 1u << 4,   // cross-tier page association (UlaCache)
    kPolicyHostMmapCached = 1u << 5,   // host mmap / page cache residency
};

enum class QuantLayout : uint8_t {
    None = 0,
    F16,
    BF16,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    Other,
};

// Tier placement of one object (or its view in one tier).
struct TierPlacement {
    MemoryTier tier = MemoryTier::Store;
    bool present = false;
    uint32_t slot = 0;    // HBM page / segment slot / reserved region id
    uint64_t offset = 0;  // byte offset inside extent/region/mmap
    size_t bytes = 0;
};

// Unified descriptor for one logical object managed by the vram-engine.
struct ObjectDesc {
    uint64_t object_id = 0;         // authority-assigned (0 before registration)
    uint32_t session_id = 0;        // 0 = process-global (params/experts/PLE)
    uint32_t layer = 0;
    uint16_t expert = 0xFFFFu;      // 0xFFFF = not expert-specific
    ObjectClass object_class = ObjectClass::ModelParamResident;
    MappingKind mapping_kind = MappingKind::ExtentMap;
    uint32_t policy = kPolicyNone;  // ResidencyPolicyBits
    QuantLayout quant = QuantLayout::None;
    uint32_t alignment = 256;       // extent/segment/page alignment (bytes)
    size_t element_bytes = 0;       // quant-aligned unit size (0 = n/a)
    size_t logical_bytes = 0;       // logical payload size
    uint32_t generation = 0;        // bumped on relocation/content/COW
    uint64_t ulacache_group = 0;    // cross-tier association id (0 = none)
    uint32_t tier_mask = 0;         // bit(MemoryTier) allowed placements
    TierPlacement hbm;
    TierPlacement host_ram;
    TierPlacement store;
};

struct CatalogStats {
    uint64_t objects = 0;
    uint64_t resident_hbm = 0;
    uint64_t resident_ram = 0;
    uint64_t store_backed = 0;
    uint64_t catalog_generation = 0;
    uint64_t plan_calls = 0;
    uint64_t failed_registrations = 0;
    size_t hbm_bytes = 0;
    size_t host_ram_bytes = 0;
    size_t store_bytes = 0;
};

inline uint32_t tierBit(MemoryTier t) { return 1u << static_cast<uint32_t>(t); }

// ---- default mapping / policy per object class (frozen defaults) ----------
inline MappingKind defaultMappingKind(ObjectClass c) {
    switch (c) {
        case ObjectClass::ModelParamResident: return MappingKind::ExtentMap;
        case ObjectClass::ExpertParam: return MappingKind::SegmentTable;
        case ObjectClass::RuntimeState: return MappingKind::PageTable;
        case ObjectClass::LookupTable: return MappingKind::HostMmap;
        default: return MappingKind::ExtentMap;
    }
}

inline uint32_t defaultPolicy(ObjectClass c) {
    switch (c) {
        case ObjectClass::ModelParamResident: return kPolicyPinned;
        case ObjectClass::ExpertParam: return kPolicySegmentPrefetch;
        case ObjectClass::RuntimeState: return kPolicyPageLru | kPolicyUlaCacheLinked;
        case ObjectClass::LookupTable: return kPolicyHostMmapCached | kPolicyUlaCacheLinked;
        default: return kPolicyNone;
    }
}

inline bool policyAllowsEviction(uint32_t policy) {
    return (policy & kPolicyPinned) == 0;
}

inline bool policyNeedsPrefetch(uint32_t policy) {
    return (policy & (kPolicySegmentPrefetch | kPolicyPageLru)) != 0;
}

// Pure coherence check: class <-> mapping kind, quant-alignment, policy and
// tier-mask rules.  Header-only (no storage, no backend, usable in POC/tests).
inline bool objectDescCoherent(const ObjectDesc & d, std::string * err) {
    auto fail = [&](const char * m) {
        if (err) *err = m;
        return false;
    };
    if (d.mapping_kind != defaultMappingKind(d.object_class))
        return fail("mapping_kind does not match object_class");
    if (d.alignment == 0 || (d.alignment & (d.alignment - 1u)) != 0)
        return fail("alignment must be a power of two");
    if (d.logical_bytes == 0) return fail("logical_bytes must be > 0");
    if (d.element_bytes != 0 && (d.logical_bytes % d.element_bytes) != 0)
        return fail("logical_bytes not a multiple of element_bytes (quant layout)");
    if (d.tier_mask == 0) return fail("tier_mask must allow at least one tier");
    if ((d.tier_mask & tierBit(MemoryTier::Store)) != 0 &&
        (d.policy & kPolicyPersistent) == 0)
        return fail("Store tier requires kPolicyPersistent");
    if (d.object_class == ObjectClass::LookupTable &&
        (d.policy & kPolicyPinned) != 0 &&
        (d.tier_mask & tierBit(MemoryTier::Hbm)) == 0)
        return fail("LookupTable pinned in HBM without HBM tier allowed");
    if (d.object_class == ObjectClass::RuntimeState && d.session_id == 0 &&
        d.mapping_kind == MappingKind::PageTable && d.layer == 0xFFFFFFFFu)
        return fail("invalid runtime state key");
    if ((d.policy & kPolicyUlaCacheLinked) != 0 && d.ulacache_group == 0)
        return fail("UlaCache policy requires ulacache_group != 0");
    if ((d.policy & kPolicySegmentPrefetch) != 0 &&
        d.object_class != ObjectClass::ExpertParam)
        return fail("segment prefetch policy is expert-segment only");
    return true;
}

// IResidencyCatalog — implemented by the NexusDB vram-engine.  Control plane
// only: register/update descriptors at model load / model switch / session
// create, planResidency() at token boundaries.  Never called per token.
class IResidencyCatalog {
public:
    virtual ~IResidencyCatalog() = default;
    virtual const char * name() const = 0;
    virtual uint32_t apiVersion() const { return kResidencyCatalogApiVersion; }

    virtual bool registerObject(const ObjectDesc & desc, uint64_t * out_object_id,
                                std::string * err) = 0;
    virtual bool updateObject(const ObjectDesc & desc, std::string * err) = 0;
    virtual bool lookupObject(uint64_t object_id, ObjectDesc * out) const = 0;
    virtual bool findObject(ObjectClass object_class, uint32_t session_id,
                            uint32_t layer, uint64_t * out_object_id) const = 0;
    virtual bool removeObject(uint64_t object_id, std::string * err) = 0;
    // Boundary rebalance: budget/quota plan + tier movement requests to the
    // device adapter (HBM) and tier store (RAM/store).  Not per token.
    virtual bool planResidency(std::string * err) = 0;
    virtual bool quota(TierStoreQuota * out) const = 0;
    virtual bool setQuota(const TierStoreQuota & quota, std::string * err) = 0;
    virtual void stats(CatalogStats * out) const = 0;
};

}  // namespace si::memory