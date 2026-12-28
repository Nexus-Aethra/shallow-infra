# shallow-infra-memory

HBM / device backend adapter library — **one shared object `libshallow_infra_memory.so.0`**
(model-agnostic, backend-agnostic, storage-agnostic).

**Architecture hard rule (engine-owned single memory service, 2026-12-28):** a process has
exactly ONE engine plugin; model sub-plugins and backend/operator sub-plugins are executors loaded
by the engine, NOT memory owners.  The process-wide unique memory service/instance MUST be held and
created exactly once by the engine plugin (or host) (`si_memory_instance_create`); model/backend/
operator plugins MUST NOT statically or dynamically embed a memory library implementation, compile
`memory/src/*`, define/contain `MemoryInstance`/`VramManager`/`CBackend`/`g_c_backend`, or import/
call `si_memory_instance_create` / `si_memory_instance_destroy`.  They may only consume the
engine-injected handle/function table or resolve consumer C ABI symbols (`si_memory_instance_get`
yielding the host's same token, and `si_*` operations) against the one shared object.  In this
repo `plugins/shallow-infra-engine` is the single engine plugin (embeds `engine/`);
`plugins/shallow-infra-backend-mi50` is a hardware/operator executor plugin whose build must
not reference the memory library.  The cross-DSO gate models host/engine as creator/owner and the
plugin as a consume-only executor.

**Scope boundary (2026-12-28 clarification):** this library only provides the explicit device↔host
swap interfaces for UlaCache/virtual-VRAM control: page `promote`/`demote`
(`si_page_pool_promote`/`si_page_pool_demote`, == `begin_load`/`begin_spill`: async H2D promote,
async D2H writeback demote with dirty-clearing poll, lease/fence/generation, unmapped/borrowed/
dirty-promote/tainted fail-closed) and host-canonical expert segment HBM load (`beginLoad`, async
H2D) / explicit HBM-copy release (`retire(slot, expected_generation, fence)`; no FREE slot → `BUSY`,
caller picks the victim explicitly; no autonomous LRU).  Host RAM is **not** preallocated as one
big contiguous pool: page/segment backing is pageable-allocated and accounted per allocation
(`host_alloc(pageable)` / unified ledger stats).  **Out of scope, not gaps/acceptance items:**
`plan_residency`, active prefetch, LRU/victim scheduling algorithms.
  Every consumer MUST dynamically link this
unique shared library (or have the host inject the same instance); the static archive is NOT a
multi-module deliverable and is no longer built by default (P0-1 cross-DSO singleton).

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
  **P0-2**: all six C vtable callbacks catch all exceptions at the boundary (never unwind into
  Rust), `allocate`/`begin_copy` have the strong exception guarantee (bad_alloc rolls back
  lease/host/event and quiesces the stream; taints slots if stream_sync fails), and
  `markFenceReady`/`trackFence` are `noexcept` returning bool.  **P1-2**: `shutdown()`/destructor
  first `stream_sync`s in-flight copies (failure returns false and keeps state retryable), then
  destroys events and releases HBM/host slots.
- Explicit swap aliases: `VramPagePool::promote/demote` (C ABI `si_page_pool_promote/demote`)
  are the named UlaCache page swap interface; `beginLoad`/`beginSpill` are the underlying ops.
- `VramPagePool` is a **physical-only** anonymous HBM page pool with page generations, async
  load/spill, releaseAfter/retire fences and dirty fail-closed; it has **NO PageKey / findPage /
  LRU / victim selection / eviction policy / session protection set** — NexusDB decides placement
  and eviction.  `allocPage()` fails (never steals or evicts) when no FREE page exists.
  **P1-4**: `beginLoad` on a dirty READY page is fail-closed; dropping dirty content requires the
  explicit authority `discard()` / `si_page_pool_discard` API.  **P2-2/P2-3**: `owned_events` is
  really tracked; `event_record` failure checks `stream_sync` and taints the page on failure.
- `DevicePageTable` / `SegmentTable` publish double-buffered active device PTE / segment tables
  (event_create → h2d → event_record → commit with compute fence), zeroed via
  `backend->memset_device` (never CPU stores to device pointers); `stream_sync` failure on
  event_record-error path poisons the table fail-closed.
- `SegmentSlotPool` (**P1-3**): **no autonomous LRU/victim selection**.  When no FREE slot exists
  `allocSlot()` / `si_segment_pool_alloc` fails (`kInvalidSlot` / `BUSY`, counted in
  `alloc_full_rejected`); the NexusDB vram-engine/predictor authority picks the victim explicitly
  and calls `retire(slot, expected_generation, fence)` / `si_segment_pool_retire(pool, slot,
  expected_generation, fence)` (ABA generation guard), then `poll()` reaps it to FREE.
  `SegmentSlotPool` is only a physical state machine like `VramPagePool`.
- `MemoryInstance` owns the single process-wide `VramManager` (constructor guard; a second
  instance throws) with pool 0 `device_arena`; page pool / page tables / segment pool+table /
  adapter HBM slots all lease from pool 0 (no direct `device_alloc` bypass).  It lives ONLY inside
  the unique shared library: cross-DSO plugin create returns `ALREADY_EXISTS` and
  `si_memory_instance_get` returns the host's same token (P0-1 gate).  C ABI lifecycle
  create/get/destroy/live_handles are serialized by one lifecycle mutex (P1-1 TOCTOU fix); handle
  payload objects remain single-control-thread, not thread-safe.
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
  `test_vram_adapter.cpp`, `test_vram_adapter_throw.cpp` (throwing allocator / C vtable exception
  isolation), `test_nexusdb_lib_smoke.cpp` (real `libnexusdb.so` dlopen smoke; missing lib is a
  FAIL unless `SI_ALLOW_SKIP_NEXUSDB_SMOKE=1`), `test_instance_c_api.cpp`,
  `test_instance_concurrent.cpp` (plain/ASan + TSan), `test_cross_dso_host.c` +
  `test_cross_dso_plugin.c`, `test_layout_cpp.cpp`, `test_c_header_c11.c`, `test_c_host.c`.
  Layout static asserts for all POD configs/infos/stats live in the public headers (`abi.h`/`c_api.h`).

## Build & test

```bash
bash memory/build_memory.sh [out_dir]
# -> <out>/libshallow_infra_memory.so.0.1.0 (soname libshallow_infra_memory.so.0)
#    hidden visibility + abi_exports.map; nm -D gate asserts non-si_* == 0
#    (NO static archive by default; SI_MEMORY_BUILD_LEGACY_STATIC=1 is deprecated
#     single-binary-only escape hatch, forbidden for multi-module consumers)

bash memory/tests/run_tests.sh   # plain + ASan/UBSan + throwing + concurrent + TSan +
                                 # build/export gate + cross-DSO gate + real-libnexusdb smoke + POC
```

**Consumers (P0-1 rule):** dynamic-link the ONE `libshallow_infra_memory.so.0` and call the
`si_*` C ABI (or have the host create the instance and inject/hand the same token through
`si_memory_instance_get`).  Never embed a static archive into engine and plugin: each embedded
copy duplicates `MemoryInstance`/`VramManager` and breaks the process-wide singleton.  The C++
symbols are hidden in the `.so` (exports `si_*` only); `si_*` is the cross-DSO surface.
- Old standalone engine (`engine/build_engine.sh`) / `shallow-infra-engine` dynamic-link
  `libshallow_infra_memory.so.0` (NEEDED) and compile ONLY the deprecated legacy C++
  `VramManager` compatibility object (`vram_manager.cpp`, residency/migration methods marked
  `[[deprecated]]`); they do NOT embed `MemoryInstance`/C ABI registries/adapters into plugin
  modules and never link a static `libshallow_infra_memory.a`.  Their full conversion to the
  shared-library `si_*` C ABI is stage 4; new plugins/modules must use the shared library C ABI.
- Host + `dlopen` plugin probe (`test_cross_dso_host.c` / `test_cross_dso_plugin.c`) is part of
  `run_tests.sh`: second create in the plugin returns `ALREADY_EXISTS`, `get` returns the host's
  exact token, and `nm`/`readelf` verify the plugin has no embedded singleton/global registry and
  `NEEDED` is `libshallow_infra_memory.so.0`.

Backends: `plugins/shallow-infra-backend-mi50/cpp/gfx906_memory.cpp` implements
`IMemoryBackend` and exports `si_hip_gfx906_memory_backend()` (`gfx906_memory_abi.h`).
The kernel/driver contract is `backend_driver_api.h` (`si_backend_driver_api_t`); the
MI50 plugin exports `si_backend_driver_api()` from `gfx906_backend_driver.cpp`, and
`VramBackendAdapter::init(mgr, driver, card, stream, err)` wraps that driver table into
NexusDB's `si_vram_backend_ops_t`.  `DriverMemoryBackend` is the header-only
`IMemoryBackend` adapter over the driver contract.

Design: `docs/design/09_MEMORY_CORE_ABI_V0.md` (layering diagram, ABI 0.1.0, lifecycle/handle/
event contracts, P0/P1 closure, residual risks), `docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md`
(§3.6/§3.7), `docs/design/05_STATE_PAGING_KV_GDN_INDEXER.md` (§3.5/§10.6).
