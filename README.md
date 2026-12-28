<div align="center">
  <img src="docs/assets/readme/hero.png" alt="Shallow Infra — Built close to the metal" width="100%">
</div>

<div align="center">

**A native inference stack for the 16 GB frontier.**

[![C++17](https://img.shields.io/badge/C%2B%2B-17-0b1324?style=flat-square&logo=cplusplus&logoColor=39d5ff)](#)
[![AMD gfx906](https://img.shields.io/badge/AMD-MI50%20%2F%20gfx906-0b1324?style=flat-square&logo=amd&logoColor=ffb25e)](#)
[![Qwen4 MoE](https://img.shields.io/badge/Qwen4--35B--A3B-MoE-0b1324?style=flat-square&logoColor=59f7b0)](#)
[![Clevis](https://img.shields.io/badge/Clevis-v11%20plugins-0b1324?style=flat-square&logoColor=39d5ff)](#)
[![Virtual VRAM](https://img.shields.io/badge/Virtual%20VRAM-UlaCache-0b1324?style=flat-square&logoColor=ffb25e)](#)
[![Status](https://img.shields.io/badge/Stage%203-In%20Progress-0b1324?style=flat-square&logoColor=59f7b0)](#roadmap)

*Own the engine. Own the memory. Own the path to the silicon.*

</div>

---

## Why Shallow Infra

Running a **35B-parameter MoE model** on a **single 16 GB GPU** is not a prompt-engineering problem. It is a memory-systems problem.

Qwen4-35B-A3B's Q4_K_XL weights alone are **33.74 GiB**; its 256-expert MoE routing touches only 8 experts per token, but the working set still dwarfs the **15.984 GiB** of an AMD MI50. Generic runtimes hide this wall behind opaque offload heuristics — and pay for it in host synchronization, repeated copies, and idle GPU cycles.

**Shallow Infra is our answer, built from the first byte:**

- A **native C++17 inference engine** — our own GGUF reader, quantization kernels, tokenizer, Qwen4 forward pass, paged state, and GPU runner. No `llama.cpp` under the hood.
- A **GPU-resident execution design** — activations, router top-k, page tables, and segment tables stay on device; CPU predictor work overlaps with GPU compute; host boundaries collapse toward one visible sync per token.
- An **explicit virtual VRAM layer** — HBM, host RAM, and NexusDB's page store managed as three tiers under one logical catalog, with fail-closed swap interfaces instead of hidden policy.
- A **plugin architecture with one owner** — `shallow-infra-engine` owns the single runtime, memory service and scheduling; `shallow-infra-model-qwen4` owns Qwen4 implementation/descriptors; `shallow-infra-backend-mi50` is one per-card MI50/gfx906 device+kernel plugin.

> **Shallow** means close to the metal — not a thin wrapper around someone else's runtime.

---

## The numbers that frame the problem

| Constraint | Reality |
| --- | --- |
| **GPU** | 1× AMD Radeon Pro VII / MI50 · **16 GB HBM** (15.984 GiB) · gfx906 · 60 CU · wave64 |
| **Model** | Qwen4-35B-A3B (`qwen4exp`, UD-Q4_K_XL) · **33.74 GiB** weights · hidden 2048 |
| **Architecture** | **40 main layers + 1 MTP layer** — 30 GDN linear-attention layers, 10 QSA sparse-attention layers |
| **MoE** | **256 experts, top-8** · expert / shared FFN width 512 |
| **PLE table** | 10.73 GiB vocabulary-side embedding table — kept on the host side, looked up by CPU |
| **North-star target** | **≥ 60 tok/s decode** on one MI50 with GPU-resident execution + predictor-driven swapping |
| **Current baseline** | Stage 2 legacy host-centric path: ~2.5 tok/s — Stage 3 is the bridge |

<sub>*The 60+ tok/s figure is a design target for the continuous-execution path, not a measured claim. Verification gates live in [`docs/design/06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md`](docs/design/06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md).*</sub>

---

## Architecture at a glance

<div align="center">
  <img src="docs/assets/readme/architecture.svg" alt="Shallow Infra system architecture" width="100%">
</div>

- **Engine plugin — single owner.** Holds the one process-wide `MemoryInstance` / `VramManager`, owns scheduling and the event graph, drives continuous execution, and publishes active page / segment tables at token boundaries.
- **Model adapter.** Qwen4-35B-A3B's `ModelSpec`, layer graph, state layout, quantization layout, and MTP metadata. It *describes*; it never owns memory.
- **Memory service.** `libshallow_infra_memory.so.0` — HBM physical page pool, double-buffered `DevicePageTable` / `SegmentTable`, single HBM ledger, and a thin `VramBackendAdapter` for raw device copies and fences.
- **Per-card MI50 backend plugin (`shallow-infra-backend-mi50`).** One plugin instance per physical card (`card=<n>`), compiled with the gfx906 HIP executor: QSA / GDN / MoE kernels plus raw device allocation, copy, event, stream, and device-pointer C ABI. No global memory policy here.
- **Model plugin (`shallow-infra-model-qwen4`).** Owns Qwen4 GGUF/tokenizer/layer graph/state and quant layout; exposes a pure C ABI (`si_model_qwen4_*`) called directly by the engine plugin.
- **NexusDB vram_engine (Rust).** The single logical-page and tier authority: HBM ↔ Host RAM ↔ Store placement, UlaCache associations, residency catalog, generation / lease / COW / savepoint / quotas.
- **Clevis.** Pure C++ plugins on strict HostApi v11 / ABI v6; the engine plugin is the composition root, model and backend plugins are executors loaded by it.

---

## Continuous GPU execution — the target dataflow

<div align="center">
  <img src="docs/assets/readme/pipeline.svg" alt="Continuous GPU execution target dataflow" width="100%">
</div>

The goal is simple to state and hard to build: **run an entire token without bouncing decisions through the host.**

- **Compute stream:** HC mix → GDN / QSA attention → router top-8 → grouped MoE + shared expert → HC combine → ×40 layers → LM head.
- **State stays paged and device-addressable:** KV, GDN state, and QSA indexer state live behind device page tables; the active table is frozen for a token and swapped at token boundaries.
- **Experts stay resident-only:** the GPU computes with the experts currently in its active segment table. No per-layer CPU miss request, no synchronous expert H2D rescue.
- **CPU overlaps instead of waiting:** the predictor sidecar guesses the next expert set, the copy stream fills inactive slots, and a token-boundary fence publishes the next table generation.
- **Target:** layer-local host sync = **0**; one host-visible sync per token for logits / sampling and boundary bookkeeping.

> Some parts of this dataflow are shipped and verified (GPU kernels, QSA indexer cross-checks, expert slot cache, memory swap interfaces); wiring the *default* forward path to device-resident tables is the active Stage 3 work. See [`docs/design/03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md`](docs/design/03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md).

---

## Virtual VRAM & UlaCache

<div align="center">
  <img src="docs/assets/readme/memory.svg" alt="Virtual VRAM and UlaCache memory tiers" width="100%">
</div>

The memory system is deliberately split into **mechanism here, policy outside**.

| Class | What it is | Mapping | Where it lives |
| --- | --- | --- | --- |
| **Non-expert params** | Embedding, projections, shared expert, router, norms, head | `ExtentMap` · pinned | Fixed HBM residency, loaded at startup |
| **Expert blocks** | Gate / up / down expert weights | `SegmentTable` · host-canonical | HBM slot arena; retired back to host on demand |
| **Runtime state** | KV cache, GDN state, QSA indexer, MTP snapshots | `PageTable` · double-buffered PTE | Virtual pages across HBM / Host RAM / Store |
| **PLE / lookup tables** | Large vocabulary-side embedding table | `HostMmap` · CPU lookup | Host mmap / page cache |

**Explicit swap interfaces (landed in `main`):**

- **Pages:** `promote` / `demote` between HBM and Host RAM — async H2D promote, async D2H writeback with dirty clearing, lease / fence / generation guards, explicit `discard` for dirty pages.
- **Expert segments:** `beginLoad` (RAM → HBM async H2D) and explicit `retire(slot, generation, fence)` (release the HBM copy while keeping the canonical host weights). A full slot pool returns `BUSY`; the caller names the victim. No autonomous LRU.
- **One authority:** NexusDB `vram_engine` decides *what lives where*; `shallow-infra-memory` executes HBM/device operations through a pure C ABI (`si_vram_*` ↔ `si_vram_backend_ops_t`).
- **One instance:** only the engine/host owns the unique `libshallow_infra_memory.so.0`; model, backend, and operator plugins consume injected handles or C ABI symbols and never embed their own memory ledger.

> Scope note: eviction / LRU / prefetch scheduling is intentionally **not** implemented inside the memory service. The controller exposes explicit, fail-closed swap interfaces; callers and the predictor decide *when* and *what* to swap.

---

## What is already engineered

| Area | Status |
| --- | --- |
| **Native Qwen4 engine** | Real GGUF loading, quantization, tokenizer, 40-layer forward + MTP; CPU and GPU greedy outputs match token-for-token on 16 / 32-token tests. No ggml / llama.cpp linked. |
| **QSA sparse indexer** | Real-tensor binding, boundary tests through 4096, and a 2246-token cross-check against a read-only CPU oracle: 10/10 layers match at the dense boundary, 6/6 positions match logits argmax. |
| **Predictor-driven expert cache** | Dynamic GPU slots, `Free / Loading / Ready / InUse` state machine, current ∪ next protection, async copy-stream completion, external predictor injection; LRU only as a fallback tie-break. |
| **MTP speculative decoding** | `blk.40` + `nextn.*`; transactional snapshot / rollback; greedy-equivalent with D=3/4. Correctness-first — batching is still needed before it accelerates. |
| **Clevis integration** | Pure C++ plugins on strict HostApi v11 / ABI v6; single engine plugin + Qwen4 model plugin + per-card MI50 backend plugin; E2E RPC generates 16 tokens matching the CPU baseline. |
| **Virtual VRAM core** | NexusDB `vram_engine` (Rust, `si_vram_*` C ABI) + `shallow-infra-memory` (C++ HBM adapter, `si_*` C ABI): page promote/demote, segment load/retire, device PTE / segment tables, cross-DSO single-instance gate. |
| **Design archive** | 10 stage-3 design documents (`docs/design/00`–`09`) consolidated into `main`, plus reproducible reports and evidence under `docs/reports/`. |

---

## Quick start

> Requirements for the GPU path: ROCm 6.3.3 / HIP toolchain and a built per-card `shallow-infra-backend-mi50` plugin; CPU builds need only a C++17 toolchain. Model weights are not bundled — point the engine at a local Qwen4 GGUF directory.

### Plugin split (three plugins, one engine owner)

```bash
# Build the per-card MI50 backend plugin (one instance per physical card; card=<n>)
bash plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh
# Build the model-agnostic engine core shared library
bash engine/build_engine_core.sh
# Build the Qwen4 model plugin (pure C ABI si_model_qwen4_*)
bash plugins/shallow-infra-model-qwen4/build_clevis_plugin.sh
# Build the single engine plugin (owns EngineRuntime/memory/scheduling; loads model plugin via C ABI)
bash plugins/shallow-infra-engine/build_clevis_plugin.sh
# CPU-only split contract smoke (manifest/linkage/ownership/dlopen)
bash plugins/shallow-infra-engine/tests/run_split_contract.sh
```

`bundle.clevis` lists the three plugins. Deploy **one `backend-mi50` instance per engine/vkernel
process** with the same `card=<n>` (or `SI_MI50_CARD_INDEX`) on both the backend plugin and engine
plugin; a conflicting explicit card is rejected at startup. Point `shallow-infra-engine` at the model
plugin with `SI_MODEL_PLUGIN_PATH`. The engine is the only component that constructs
`EngineRuntime`/`VramManager`; model and backend plugins never embed memory or create a `MemoryInstance`.

```bash
# 1) Build the native engine
cd engine
./build_engine.sh

# 2) CPU greedy run
../build/shallow-infra-engine \
  --model-dir <path-to-Qwen4-35B-A3B-UD-Q4_K_XL> \
  --prompt "The capital of France is" \
  --max-tokens 16 --temp 0 --threads 10

# 3) GPU path (gfx906)
../build/shallow-infra-engine --gpu \
  --model-dir <path-to-Qwen4-35B-A3B-UD-Q4_K_XL> \
  --prompt "The capital of France is" \
  --max-tokens 16 --temp 0 --threads 10

# 4) Build the memory service shared library
bash memory/build_memory.sh build/memory
```

Useful knobs for the GPU expert cache: `SI_GPU_EXPERT_CACHE_MB`, `SI_GPU_EXPERT_SLOTS_PER_LAYER`, `SI_GPU_ASYNC_PREFETCH`, `SI_EXPERT_PREDICT_FILE`. See [`docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md`](docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md) for the measured modes and their exact semantics.

---

## Repository map

```text
shallow-infra/
├── engine/        C++17 inference engine — GGUF, quant, tokenizer, Qwen4 forward, GPU runner
├── memory/        HBM / device adapter — VramManager, page pool, PTE + segment tables, pure C ABI
├── plugins/       Clevis plugins — shallow-infra-engine (single owner), shallow-infra-model-qwen4 (model), shallow-infra-backend-mi50 (per-card backend)
├── pocs/          Standalone mechanism prototypes (state paging)
├── configs/       Runtime and model configuration
└── docs/
    ├── design/    00–09 architecture, memory, execution, ABI and test-gate specs
    ├── reports/   Verification reports and reproducible evidence
    └── assets/    README visuals
```

---

## Documentation

| Document | What it answers |
| --- | --- |
| [`docs/design/README.md`](docs/design/README.md) | Design index, reading order, superseded decisions, review rules |
| [`docs/design/00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`](docs/design/00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md) | Architecture principles and current gap map |
| [`docs/design/02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md`](docs/design/02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md) | Expert segment swapping and predictor design |
| [`docs/design/03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md`](docs/design/03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md) | Continuous GPU execution, device routing, page/segment table consumption |
| [`docs/design/05_STATE_PAGING_KV_GDN_INDEXER.md`](docs/design/05_STATE_PAGING_KV_GDN_INDEXER.md) | KV / GDN / indexer state paging and lifecycle |
| [`docs/design/07_CLEVIS_DIRECT_ABI_AND_MEMORY_SERVICE.md`](docs/design/07_CLEVIS_DIRECT_ABI_AND_MEMORY_SERVICE.md) | Clevis direct ABI and memory service boundary |
| [`docs/design/08_ENGINE_MODEL_BACKEND_PLUGIN_LAYOUT.md`](docs/design/08_ENGINE_MODEL_BACKEND_PLUGIN_LAYOUT.md) | Engine / model / backend plugin ownership layout |
| [`docs/design/09_MEMORY_CORE_ABI_V0.md`](docs/design/09_MEMORY_CORE_ABI_V0.md) | Memory core C ABI, single-instance contract, swap semantics |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Full architecture document (v0.6) |
| [`docs/STATE.md`](docs/STATE.md) | Current state, measurements, intermediate variables, artifact index |
| [`docs/reports/`](docs/reports/) | Verification reports and evidence (QSA, expert cache, MTP, Clevis, MI50 baseline) |

Related projects: **[NexusDB](https://github.com/Nexus-Aethra/NexusDB)** — embedded storage and Rust `vram_engine`; **[Clevis](https://github.com/Nexus-Aethra/clevis)** — plugin runtime.

---

## Roadmap

- [x] Native Qwen4-35B-A3B forward pass with token-for-token CPU/GPU parity
- [x] QSA sparse indexer + 2246-token oracle cross-check
- [x] Predictor-driven dynamic GPU expert cache
- [x] Pure C++ Clevis v11 plugins + E2E verification
- [x] NexusDB `vram_engine` (Rust) and HBM↔Host swap memory core (C++ ABI) merged
- [x] Stage 3 design documents consolidated and stale branches archived
- [ ] Default forward path consumes device PTE / segment tables end-to-end
- [ ] Eliminate layer-local host synchronization and wire explicit swap into live inference
- [ ] CPU predictor sidecar prefetch + double-buffered active tables on the production path
- [ ] MTP batched verification and real speedup
- [ ] Remove legacy `VramManager` compatibility object from the engine plugin
- [ ] Hit the **60+ tok/s** single-MI50 decode target (and prove it with repeatable benchmarks)

---

<div align="center">
  <sub>Built for the memory wall. Tested on real silicon. Every number has a report.</sub>
</div>