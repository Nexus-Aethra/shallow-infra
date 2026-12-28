# shallow-infra-memory

HBM / device backend adapter library (`libshallow_infra_memory.a` + `libshallow_infra_memory.so.0`),
model-agnostic, backend-agnostic and storage-agnostic.

**Architecture (2026-12-28 review-remediated; docs/design/09, 01 §3.6/§3.7, 05 §3.5/§10.6):**
NexusDB vram-engine (Rust, PR #78 merged to `main@ea40744`; `include/nexusdb_vram_engine.h` —
re-vendored verbatim as `include/shallow_infra/memory/nexusdb_vram_engine.h`) is the **single
authority** for logical
pages / unified virtual page table / HBM↔Host RAM↔NexusDB page store 3-tier placement /
UlaCache association / lease / generation / COW / savepoint / eviction policy / quotas /
ResidencyCatalog+ObjectDesc.

This library is **only the HBM/device adapter**:

- `VramBackendAdapter` (`nexusdb_adapter.{hpp,cpp}`) implements NexusDB's pure-C injectable
  `si_vram_backend_ops_t`: HBM slots are leases from the single `VramManager` pool 0, Host-RAM
  slots are pageable `host_alloc`, `read_slot/write_slot` are synchronous control-plane copies,
  `begin_copy` is an async HBM↔Host-RAM copy (event created before copy, recorded after) returning
  a fence id, `poll_fence` = 1 ready / 0 pending / non-zero failed (engine rolls back fail-closed).
- `VramPagePool` is a **physical-only** anonymous HBM page pool with page generations, async
  load/spill, releaseAfter/retire fences and dirty fail-closed; it has **NO PageKey / findPage /
  LRU / victim selection / eviction policy / session protection set** — NexusDB decides placement
  and eviction.  `allocPage()` fails (never steals or evicts) when no FREE page exists.
- `DevicePageTable` / `SegmentTable` publish double-buffered active device PTE / segment tables
  (event_create → h2d → event_record → commit with compute fence), zeroed via
  `backend->memset_device` (never CPU stores to device pointers).
- `MemoryInstance` owns the single process-wide `VramManager` (constructor guard; a second
  instance throws) with pool 0 `device_arena`; page pool / page tables / segment pool+table /
  adapter HBM slots all lease from pool 0 (no direct `device_alloc` bypass).
- Pure-C self-contained C ABI v0.1.0 (`abi.h`, `c_api.h`): `si_memory_backend_ops_t` vtable,
  `si_memory_instance_*`, `si_page_pool_*`, `si_page_table_*`, `si_segment_pool_*`,
  `si_segment_table_*`, pure device helpers.  Handles are external-registry tokens (generation +
  index), never dereferenced — double destroy / stale / wrong-kind return `INVALID_ARGUMENT`
  without use-after-free.  All exports catch C++ exceptions.  Shared library exports ONLY `si_*`.
- Removed (no second authority): `tier_store.hpp`, `page_backing_store.hpp`,
  `residency_catalog.hpp`, `mock_backing_store.hpp`, `test_backing_store.cpp`.

Hot path reads only device pointers (`activeTable()+activeGeneration()`, `deviceBase()`,
`deviceGenerationTable()`); no per-token SQL/JSON/Vec/WAL fsync/`si_vram_*` calls.

## Headers / sources

- `include/shallow_infra/memory/status.hpp` — `MemoryStatus` mirroring `si_memory_status_t` 0..13.
- `include/shallow_infra/memory/backend.hpp` — abstract `IMemoryBackend`
  (device alloc/free, mem info, host alloc/free, h2d/d2h/d2d/memset_device, stream/event).
- `include/shallow_infra/memory/vram_manager.hpp` + `src/vram_manager.cpp` — single physical HBM
  ledger (pools, leases, `alloc_in_pool(alignment)`, `release_now`, `live_leases`, singleton guard).
- `include/shallow_infra/memory/page_types.hpp` — `PageKind`, 8-state `PageState`, 16B `Pte`,
  `kPte*`, pure `deviceLookup()` (no PageKey).
- `include/shallow_infra/memory/vram_page_pool.hpp` + `src/vram_page_pool.cpp` — physical page pool.
- `include/shallow_infra/memory/device_page_table.hpp` + `src/device_page_table.cpp` — PTE table.
- `include/shallow_infra/memory/segment_table.hpp` + `src/segment_table.cpp` — expert segment slots
  (`SegmentSlotPool`, physical HBM slots, no spill/dirty) + `SegmentTable`.
- `include/shallow_infra/memory/internal/double_buffer_table.hpp` — shared double-buffer mechanism.
- `include/shallow_infra/memory/nexusdb_vram_engine.h` — vendored NexusDB main@ea40744 C ABI
  (80B `si_vram_page_info_t` with `retiring` at offset 56; `SI_VRAM_ERR_*` namespace is distinct
  from `si_memory_status_t` — never pass raw status values across the boundary).
- `include/shallow_infra/memory/nexusdb_adapter.hpp` + `src/nexusdb_adapter.cpp` — device adapter.
- `include/shallow_infra/memory/instance.hpp` + `src/instance.cpp` — single `MemoryInstance`.
- `include/shallow_infra/memory/abi.h`, `c_api.h`, `c_backend.hpp` + `src/c_backend.cpp`,
  `src/c_api_internal.hpp`, `src/c_api_manager.cpp`, `src/c_api_paging.cpp`, `src/c_api_segment.cpp`
  — pure C ABI v0.1.0.
- `abi_exports.map` — linker version script (only `si_*` exported).
- `tests/` — CPU-only tests: `mock_backend.hpp` (failure injection + `PROT_NONE` guarded device
  memory), `test_util.hpp`, `test_page_pool.cpp`, `test_page_table.cpp`, `test_segment_table.cpp`,
  `test_vram_adapter.cpp`, `test_nexusdb_lib_smoke.cpp` (real `libnexusdb.so` dlopen smoke, skipped
  if no cdylib; `NEXUSDB_LIB` overrides path), `test_instance_c_api.cpp`, `test_layout_cpp.cpp`,
  `test_c_header_c11.c`, `test_c_host.c` (pure C11 runtime).  Legacy `test_vram_manager.cpp` / `test_vram_residency.cpp`
  exercise the source-compatible VramManager ledger only.

## Build & test

```bash
bash memory/build_memory.sh [out_dir]
# -> <out>/libshallow_infra_memory.a
# -> <out>/libshallow_infra_memory.so.0.1.0 (soname libshallow_infra_memory.so.0)
#    hidden visibility + abi_exports.map; nm -D gate asserts non-si_* == 0

bash memory/tests/run_tests.sh   # plain + ASan/UBSan suites + build/symbol gate + POC
```

Consumers (static archive, in-process direct calls, zero RPC):
- standalone engine (`engine/build_engine.sh`, links `build/memory/libshallow_infra_memory.a`),
- `plugins/shallow-infra-qwen4-core` (`build_clevis_plugin.sh`),
- any future model plugin / model adapter; shared library exposes only the C ABI for external
  tooling / adapters (C++ API delivered via static archive + headers).

Backends: `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp` implements
`IMemoryBackend` and exports `si_hip_gfx906_memory_backend()` (`gfx906_memory_abi.h`).

Design: `docs/design/09_MEMORY_CORE_ABI_V0.md` (layering diagram, ABI 0.1.0, lifecycle/handle/
event contracts, P0/P1 closure, residual risks), `docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md`
(§3.6/§3.7), `docs/design/05_STATE_PAGING_KV_GDN_INDEXER.md` (§3.5/§10.6).
