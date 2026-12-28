# shallow-infra-memory

HBM / device backend adapter library (`libshallow_infra_memory.a` + `libshallow_infra_memory.so.0`),
model-agnostic, backend-agnostic and storage-agnostic.

**Layering (2026-12-28 architecture decision, docs/design/01 §3.6/§3.7, docs/design/09):**
NexusDB vram-engine is the single authority for logical pages / unified virtual page table /
HBM↔Host RAM↔NexusDB page store tiering / UlaCache-style cross-tier association, lease,
generation, COW, savepoint, eviction policy and `ResidencyCatalog/ObjectDesc`.  This library only
*executes* on the device side: `IMemoryBackend` raw alloc / H2D / D2H / event / device pointers,
`VramPagePool` (HBM physical pages), `DevicePageTable` / `SegmentTable` (active device PTE /
segment publish), and C ABI v0.  It never implements persistence/WAL/prefix cache/file page
storage/eviction policy, and keeps no second VramManager authority (the legacy `VramManager` is
retained for source compatibility only).  Hot path reads only device pointers; no per-token
SQL/JSON/Vec/WAL fsync/tier-store calls.

## Headers / sources

- `include/shallow_infra/memory/types.hpp` — legacy `PoolSpec` / `BudgetPlan` / `StateLayout` /
  `Lease` / `ResidencyState` / `Stats` / `HostBacking` contract (unchanged).
- `include/shallow_infra/memory/backend.hpp` — abstract `IMemoryBackend`
  (device alloc/free, mem_info, host staging, copy, stream/event).
- `include/shallow_infra/memory/vram_manager.hpp` + `src/vram_manager.cpp` — legacy ownership
  ledger (compat only; not the logical-page authority).
- `include/shallow_infra/memory/page_types.hpp` — `PageKind`, `PageKey`, 8-state `PageState`,
  16-byte `Pte`, `kPte*` flags, pure device-side `deviceLookup()` (fail-closed + page-generation
  ABA check).
- `include/shallow_infra/memory/vram_page_pool.hpp` + `src/vram_page_pool.cpp` — `VramPagePool`:
  HBM physical page pool, 8-state machine, leases/pin/session protection, LRU eviction of clean
  unprotected READY pages only, async load/spill, fence-bound retire, dirty fail-closed.
- `include/shallow_infra/memory/device_page_table.hpp` + `src/device_page_table.cpp` —
  `DevicePageTable`: double-buffered device PTE table (one per session/layer/kind), publish /
  commit / compute-fence state machine; active PTE snapshot only.
- `include/shallow_infra/memory/segment_table.hpp` + `src/segment_table.cpp` — `SegmentEntry`,
  `deviceSegmentLookup()`, `SegmentSlotPool`, `SegmentTable` (expert segment mapping, reuses the
  double-buffer mechanism without mixing page semantics).
- `include/shallow_infra/memory/internal/double_buffer_table.hpp` — internal shared mechanism.
- `include/shallow_infra/memory/page_backing_store.hpp` — `IPageBackingStore` boundary contract
  for the cold tier (implemented by the NexusDB storage engine adapter, phase 2).
- `include/shallow_infra/memory/tier_store.hpp` — `ITierStore` boundary contract for the NexusDB
  vram-engine (unified virtual page table, 3-tier residency, lease/COW/savepoint/eviction policy,
  phase 1 HBM↔Host RAM with pageable RAM + small pinned staging ring, `ulimit -l`≈8 MiB aware).
- `include/shallow_infra/memory/residency_catalog.hpp` — `ObjectClass` / `MappingKind` /
  `ResidencyPolicyBits` / `QuantLayout` / `TierPlacement` / `ObjectDesc` /
  `objectDescCoherent()` / `IResidencyCatalog` (covers non-expert params ExtentMap, experts
  SegmentTable, runtime state PageTable, PLE-style LookupTable HostMmap).
- `include/shallow_infra/memory/abi.h` — frozen C ABI v0 version header, export macros, status
  codes, `si_memory_struct_header_t`, instance API.
- `include/shallow_infra/memory/c_api.h` — C ABI v0 for `VramPagePool` / `DevicePageTable` +
  pure device helpers (`si_device_page_lookup`, `si_make_pte`).
- `include/shallow_infra/memory/instance.hpp` + `src/instance.cpp` — process-wide single
  `MemoryInstance` ownership/handle/lifetime contract.
- `src/c_api_manager.cpp`, `src/c_api_paging.cpp` — C ABI implementation.
- `tests/` — CPU-only tests (`run_tests.sh`), mocks `mock_backend.hpp`, `mock_backing_store.hpp`.

## Build

```bash
bash memory/build_memory.sh [out_dir]
# -> <out>/libshallow_infra_memory.a
# -> <out>/libshallow_infra_memory.so.0.0.0 (soname libshallow_infra_memory.so.0, si_* only)
```

Consumers (static archive, in-process direct calls, zero RPC):
- standalone engine (`engine/build_engine.sh`, links `build/memory/libshallow_infra_memory.a`),
- `plugins/shallow-infra-qwen4-core` (`build_clevis_plugin.sh`),
- any future model plugin / model adapter; shared library exposes only the C ABI v0 for
  external tooling / adapters.

Backends: `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp` implements
`IMemoryBackend` and exports the C factory `si_hip_gfx906_memory_backend()`
(`gfx906_memory_abi.h`).  Swapping accelerators means writing a new backend implementation.

Design: `docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md` (§3.6/§3.7/§4),
`docs/design/05_STATE_PAGING_KV_GDN_INDEXER.md` (§3.5),
`docs/design/09_MEMORY_CORE_ABI_V0.md` (API/lifecycle/ABI v0 freeze).