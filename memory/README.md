# shallow-infra-memory

Model-agnostic, backend-agnostic GPU memory management library (`libshallow_infra_memory.a`).

- `include/shallow_infra/memory/types.hpp` — `PoolSpec` / `BudgetPlan` / `StateLayout` /
  `Lease` / `ResidencyState` / `Stats` / `HostBacking` contract. No model constants, no HIP headers.
- `include/shallow_infra/memory/backend.hpp` — abstract `IMemoryBackend`
  (device alloc/free, mem_info, host staging, copy, stream/event).
- `include/shallow_infra/memory/vram_manager.hpp` + `src/vram_manager.cpp` —
  `VramManager`: ownership ledger, pool/slab allocator, Block/Lease/generation,
  quotas, migration tickets, residency state machine, stats.
- `tests/` — CPU-only unit tests (`run_tests.sh`), fake `IMemoryBackend`.

Consumers (same archive, in-process direct calls, zero RPC):
- standalone engine (`engine/build_engine.sh`),
- `plugins/shallow-infra-qwen4-core` (`build_clevis_plugin.sh`), which owns the
  `VramManager` instance in `EngineRuntime`,
- any future model plugin / model adapter (only supplies ModelConfig + StateLayout).

Backends: `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp` implements
`IMemoryBackend` and exports the C factory `si_hip_gfx906_memory_backend()`
(`gfx906_memory_abi.h`).  Swapping accelerators means writing a new backend
implementation; this library and model plugins stay unchanged.  Clevis bundle
keeps the two existing plugins; no third memory plugin is added.

Design: `docs/GPU_VRAM_MANAGER_20261227.md`; budget baseline: MI50 16 GB card
(15.984 GiB total, ~15.493 GiB usable via `hipMemGetInfo` / `rocm-smi --showmeminfo vram`).
