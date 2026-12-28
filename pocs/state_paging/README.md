# Stage 3 State Paging POC (`pocs/state_paging/`)

Independent, model- and backend-agnostic prototype for the Stage 3 runtime
state virtual paging design.  It does **not** touch the production chain
(`engine/`, `memory/src/`, plugins) and hardcodes no model constants.

Design documents (same branch `gpu/state-paging-poc`):

- `docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md` — memory tiers,
  `VramPagePool`, `DevicePageTable`, double-buffer generation, lease/generation,
  failure modes, migration and acceptance metrics.
- `docs/design/05_STATE_PAGING_KV_GDN_INDEXER.md` — KV / QSA indexer / GDN
  state lifecycle, paging and eviction policy, KV↔indexer co-eviction.

## Layout

| File | Role |
|---|---|
| `include/si_state_paging/page_types.hpp` | `PageKind`, `PageKey`, `PageState`, 16-byte `Pte`, pure device-side `deviceLookup()` (generation == pool generation; stale → `kInvalidPage`) |
| `include/si_state_paging/vram_page_pool.hpp` + `src/vram_page_pool.cpp` | `VramPagePool`: contiguous arena of fixed pages on an `IMemoryBackend`, per-page state machine (`FREE/RESERVED/LOADING/READY/IN_USE/PINNED/SPILLING/EVICTING`), refcount leases, LRU eviction restricted to `READY && refcount==0 && !pinned && !session_protected`, async load/spill on the copy stream, fence-protected retire (`releaseAfter`/`retire`), device-side page-generation table |
| `include/si_state_paging/device_page_table.hpp` + `src/device_page_table.cpp` | `DevicePageTable`: double-buffered device PTE arrays; host updates only the inactive shadow; `beginUpdate → setPte → publishAsync → commitGeneration(fence)`; refuses torn publishes/in-flight overwrites; exposes `activeTable()` + `activeGeneration()` to kernels |
| `tests/mock_backend.hpp` | CPU `IMemoryBackend` with immediate or delayed events (in-flight simulation), live-bytes / live-events leak counters |
| `tests/test_state_paging.cpp` | 11 test groups, 191 checks |
| `run_tests.sh` | CPU-only build (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) + run |

## Build / run

```bash
bash pocs/state_paging/run_tests.sh
# or capture a log:
bash pocs/state_paging/run_tests.sh docs/reports/state-paging-poc/TEST_LOG.txt
```

No GPU, no `flock`, no llama-server; existing `memory/tests/run_tests.sh`
(59 + 55 checks) remains the regression baseline for `VramManager`.

## Contract summary (what production wiring must preserve)

1. Kernels only consume `activeTable()` + `activeGeneration()`; host control
   plane owns staging and never reads device PTEs on the hot path.
2. `PTE.generation` is the physical page generation captured at `setPte`;
   `deviceLookup()` rejects stale PTEs after a physical page is recycled.
3. Only `READY && refcount==0 && !pinned && !session_protected` pages are
   evictable; `IN_USE`/`LOADING`/`SPILLING`/`EVICTING`/`PINNED` are never
   overwritten.
4. A page is reused only after its fence event is ready (`releaseAfter` /
   `retire` → `poll()`).
5. Publishing bumps generations monotonically; the active buffer is swapped
   only at token boundaries, after upload event and compute fence are ready.

## Reuse / ABI boundary (compatibility requirement)

- The POC only depends on `memory/include/shallow_infra/memory/backend.hpp`
  (`IMemoryBackend`) and builds standalone with `g++ -std=c++17`; it has no
  HIP headers and no model constants, so it can be lifted into the reusable
  `shallow-infra-memory` package unchanged.
- Long-term packaging: `shallow-infra-memory` is a stable-ABI shared library
  (headers + prebuilt `.so`/`.dll` + CMake package, or a standalone repo) with
  a pure C ABI / C++ API exporting `VramManager`, `VramPagePool`,
  `DevicePageTable` (and `ExpertSegmentTable`); a GPU backend only implements
  `IMemoryBackend`.
- One `VramManager` instance per process: page pools / page tables take the
  injected backend + pool handles from that single instance instead of each
  plugin statically linking its own copy (which would split leases and budget).
- On Clevis, after load-time validation the plugin exports a pure C ABI
  function table that is called directly; hot data-plane calls (PTE lookup,
  device pointers, page lease ops) bypass `HostApi invoke` / bincode, while
  low-frequency control plane (stats/configuration queries) may use RPC.
  This POC stays on the C++ API surface only — the C ABI shim is a later step.

## Phase-1 vram-engine boundary prototype (2026-12-28 update)

Layering: the NexusDB vram-engine (ITierStore / IResidencyCatalog, see
`docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md` §3.6/§3.7) is the single
authority for logical pages, HBM↔Host RAM↔NexusDB page store tiering,
lease/generation/COW/savepoint/eviction policy and ResidencyCatalog/ObjectDesc.
The POC `VramPagePool` / `DevicePageTable` in this directory are the HBM
physical layer / active device PTE prototype used by the device adapter
(`shallow-infra-memory`), not the logical-page authority.

- `tests/test_tier_catalog.cpp` (70 checks, run by `run_tests.sh` after the
  191-check state-paging test): validates `ObjectDesc` defaults/coherence for
  the four object classes (non-expert params ExtentMap, experts SegmentTable,
  runtime state PageTable, PLE-style LookupTable HostMmap), the pinned staging
  ring budget under `ulimit -l`≈8 MiB (default 4 MiB pageable RAM + small
  pinned staging ring), and an HBM↔Host RAM two-tier round trip
  (RAM → staging ring → H2D → PTE publish → dirty → spill → fence → recycle →
  stale PTE fail-closed → republish).
- Phase 1 scope: HBM↔host RAM path + descriptors/catalog only; no NVMe hot
  path, no per-token SQL/JSON/Vec/WAL fsync, no per-token ITierStore calls.

> **Status after PR #6 review remediation (2026-12-28)**: this directory is
> kept ONLY as the historical Stage-3 prototype (`si::state_paging`, 191
> checks).  It is **not** the production authority and its `PageKey` / LRU
> eviction / session-protection policy must not be ported back into
> `memory/`.  Production `shallow-infra-memory` is a physical-only HBM/device
> adapter: logical pages / 3-tier placement / eviction / catalog authority
> belongs to **NexusDB vram-engine (Rust, PR #78, `nexusdb_vram_engine.h`
> `si_vram_*`)**, and the C++ library implements only the injectable
> `si_vram_backend_ops_t` device adapter plus physical page/PTE/segment
> tables and the pure C ABI v0.1.0 (see `docs/design/09_MEMORY_CORE_ABI_V0.md`).
> The old `tests/test_tier_catalog.cpp` prototype was removed together with
> the duplicate C++ `tier_store.hpp` / `page_backing_store.hpp` /
> `residency_catalog.hpp` headers.
