// shallow-infra-memory — runtime state page types and device PTE.
//
// Model/backend-agnostic page identity, page states and the 16-byte device PTE
// shared by VramPagePool and DevicePageTable.  No model constants, no HIP.
// Design: docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md (§4.2/§4.4).
//
// The lookup helpers in this header are pure functions over device memory
// (no host calls, no allocation, no sync) and are safe to call from a device
// kernel or from a CPU mock; `kInvalidPage` is the fail-closed result for any
// unmapped / loading / stale / out-of-range logical page.
#pragma once

#include <cstdint>

namespace si::memory {

// Runtime state classes paged through one unified page pool (order frozen).
enum class PageKind : uint32_t {
    Kv = 0,       // QSA attention KV tokens (one logical page = page_tokens tokens)
    Indexer = 1,  // QSA indexer raw-tail blocks / pooled keys
    Gdn = 2,      // GDN recurrent state + conv history blocks
    Ple = 3,      // PLE ngram/conv history
    Mtp = 4,      // MTP draft state / residual ring
};

// Logical page identity.  Physical placement is owned by VramPagePool; the
// logical -> physical mapping is owned by DevicePageTable.
struct PageKey {
    uint32_t session_id = 0;
    uint32_t layer = 0;
    PageKind kind = PageKind::Kv;
    uint32_t logical_page = 0;

    bool operator==(const PageKey & o) const {
        return session_id == o.session_id && layer == o.layer &&
               kind == o.kind && logical_page == o.logical_page;
    }
    bool operator!=(const PageKey & o) const { return !(*this == o); }
};

// Physical page lifecycle.  Maps 1:1 onto si::memory::ResidencyState:
//   Free -> Reserved -> Loading -> Ready <-> InUse -> Ready
//                     Ready/InUse -> Pinned -> Ready
//                     Ready -> Spilling -> Ready (dirty cleared)
//                     Ready / InUse(refcount->0) -> Evicting -> Free (fence)
// Only FREE pages are handed out by allocPage(); every other state is
// protected from overwrite (LOADING/IN_USE/PINNED/SPILLING/EVICTING).
enum class PageState : uint8_t {
    Free = 0,
    Reserved,
    Loading,
    Ready,
    InUse,
    Pinned,
    Spilling,
    Evicting,
    Count
};
inline const char * pageStateName(PageState s) {
    switch (s) {
        case PageState::Free: return "FREE";
        case PageState::Reserved: return "RESERVED";
        case PageState::Loading: return "LOADING";
        case PageState::Ready: return "READY";
        case PageState::InUse: return "IN_USE";
        case PageState::Pinned: return "PINNED";
        case PageState::Spilling: return "SPILLING";
        case PageState::Evicting: return "EVICTING";
        default: return "?";
    }
}

constexpr uint32_t kInvalidPage = 0xFFFFFFFFu;

// PTE flags (device-readable, 32-bit bitfield).
constexpr uint32_t kPteValid = 1u << 0;    // mapping present
constexpr uint32_t kPteDirty = 1u << 1;    // page content modified, needs writeback
constexpr uint32_t kPteLoading = 1u << 2;  // copy in flight; kernel must not read yet
constexpr uint32_t kPtePinned = 1u << 3;   // protected from eviction

// Device page-table entry: exactly 16 bytes (one 128-bit PTE).
//   generation = VramPagePool physical page generation captured when the PTE
//                was written.  A kernel compares it with the pool's device-side
//                page-generation array; mismatch => stale mapping (ABA guard).
//   kind       = PageKind, lets one lookup helper validate state class.
struct alignas(16) Pte {
    uint32_t phys_page = kInvalidPage;
    uint32_t generation = 0;
    uint32_t flags = 0;
    uint32_t kind = 0;
};
static_assert(sizeof(Pte) == 16, "PTE must stay 16 bytes");

inline Pte makePte(uint32_t phys_page, uint32_t generation, uint32_t kind,
                   uint32_t flags) {
    Pte p;
    p.phys_page = phys_page;
    p.generation = generation;
    p.flags = flags;
    p.kind = kind;
    return p;
}

// Pure device-side lookup: reads only device memory (PTE array + physical page
// generation array); never calls back into host code.  Returns kInvalidPage
// (fail-closed) when the table is null, the logical page is out of range, the
// entry is not VALID, still LOADING, the physical page is out of range, the
// kind does not match (when check_kind), or the physical page was recycled
// since the PTE was published (page_generation[phys] != pte.generation).
inline uint32_t deviceLookup(const Pte * table, uint32_t num_logical_pages,
                             uint32_t logical_page,
                             const uint32_t * page_generation,
                             uint32_t num_phys_pages,
                             uint32_t expected_kind = 0,
                             bool check_kind = false) {
    if (!table || logical_page >= num_logical_pages) return kInvalidPage;
    const Pte pte = table[logical_page];
    if ((pte.flags & kPteValid) == 0) return kInvalidPage;
    if ((pte.flags & kPteLoading) != 0) return kInvalidPage;
    if (pte.phys_page >= num_phys_pages) return kInvalidPage;
    if (check_kind && pte.kind != expected_kind) return kInvalidPage;
    if (page_generation && page_generation[pte.phys_page] != pte.generation)
        return kInvalidPage;  // stale: physical page was recycled (ABA guard)
    return pte.phys_page;
}

}  // namespace si::memory