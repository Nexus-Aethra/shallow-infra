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
[![Mode A](https://img.shields.io/badge/Mode%20A-Resident%20Experts-0b1324?style=flat-square&logoColor=59f7b0)](#inference-capabilities)
[![Decode](https://img.shields.io/badge/Decode-51.5%20TPS%20Measured-0b1324?style=flat-square&logoColor=ffb25e)](#measured-performance-on-one-mi50)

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
| **Measured decode (one MI50)** | **51.5 tok/s** full 340-token wall-clock mean (**19.42 ms/token**); **~58 tok/s** steady-state decode window (**~17.2 ms/token**) — Mode A GPU-resident expert pool |

<sub>*Measured on one MI50 with clean wall-clock timing (no trace hooks, no `LD_PRELOAD`, `MEAS_TOKENS=340`, `SI_W5_POSITIONS=512`), greedy batch=1 decode. **60+ tok/s** sustained full-run decode remains the active north-star target (steady-state windows are already near 58 tok/s). Verification gates live in [`docs/design/06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md`](docs/design/06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md).*</sub>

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

## Continuous GPU execution — Mode A on the live path

<div align="center">
  <img src="docs/assets/readme/pipeline.svg" alt="Continuous GPU execution target dataflow" width="100%">
</div>

Mode A (**resident-only GPU inference with device-side masked top-8**) is live on the default plugin `step` path. The guiding rule is simple: **run the layer on the experts that are already resident in HBM — never bounce a miss back to the CPU mid-layer.**

- **Compute stream:** HC mix → GDN / QSA attention → router → masked top-8 over READY slots → grouped MoE + shared expert → HC combine → ×40 layers → LM head.
- **State stays paged and device-addressable:** KV, GDN state, and QSA indexer state live behind device page tables; active tables are published through explicit fences and refreshed at token boundaries.
- **Experts stay resident-only:** the GPU computes with the experts currently in its active slot map (`mode_a_enabled=true`, `cpu_matvec_calls=0`, `blocking_loads=0` on the hot path). There is no per-layer CPU miss request and no synchronous expert H2D rescue.
- **CPU overlaps instead of waiting:** the predictor sidecar proposes next-round expert candidates, async copy streams fill slots through a `Free / Loading / Ready / InUse` state machine, and a token-boundary fence publishes the next generation.

> Honest scope note: expert weights and activations stay on GPU inside the layer, but QSA `PageManager` page-table maintenance and one token-boundary `downloadSync` (logits + residual) still touch the host boundary once per layer/token respectively. Speculative decoding (MTP) is implemented and correctness-verified, and is deliberately scheduled for the **final optimization stage** rather than enabled by default today.

---

## Inference capabilities

### Model, attention & MoE support

| Capability | Supported in Shallow Infra |
| --- | --- |
| **Model family** | **Qwen4-35B-A3B** (`qwen4exp` GGUF; tested checkpoint `UD-Q4_K_XL`, 33.74 GiB on disk). Shapes are read from runtime `ModelSpec` / config, not hardcoded model constants. |
| **Layer composition** | **40 trunk layers**: **30 GDN linear-attention** (recurrent delta-rule state + gated RMSNorm) + **10 QSA full-attention** layers, interleaved with **Hyper-Connection (HC)** low-rank mixing (`hc_mix`). |
| **Sparse attention** | QSA learned indexer with pool compression (`kpool`), dense fast-path for short prefixes, sparse top-pool selection for longer contexts; paged KV lookup via `block_table` on GPU. |
| **MoE routing** | **256 experts, top-8 active** per token + **1 shared expert**; expert / shared FFN width **512**. Router, top-k selection, slot-map gather and combine execute on GPU. |
| **PLE table** | **10.73 GiB** vocabulary-side embedding lookup table kept in host mmap/page cache (`HostMmap`), read by CPU, fused into preamble — keeps HBM free for expert residency. |
| **Non-expert weights** | Embedding, attention projections, norms, router and LM head pinned in HBM at startup; Q8_0 / Q6_K projections backed by custom bandwidth-optimized gfx906 kernels. |
| **Speculative decoding (MTP)** | `blk.40` + `nextn.*` tensors loaded; standalone GPU-MTP path (`generate_greedy_mtp`) implements draft/verify with transactional snapshot/COW rollback and greedy-equivalent output. **Not wired into the default Mode A plugin `step` loop** — deferred to the final stage by roadmap decision. |
| **Sampling & tokenizer** | In-house C++ GGUF parser and tokenizer (zero `llama.cpp` / `ggml` linkage); authoritative **greedy decoding** (`temp=0`) verified token-for-token across runs. |

### Quantization & native gfx906 operator support

| GGUF format | `w_type` | Non-expert GEMV (`m=1`) | Non-expert GEMM (`m>1`) | MoE grouped expert GEMV | Measured notes on MI50 |
| --- | --- | --- | --- | --- | --- |
| **Q8_0** | 8 (`kind=0`) | ✅ Dedicated optimized kernel (lane-pair SWAR + conflict-free LDS swizzle, `SI_Q8_FAST_GEMV=0` rollback) | ✅ Multi-token GEMM templates (`TM=2/4/8`) | ✅ Supported (gate/up) | **644 GB/s** @ 12,288×2,048; up to **681 GB/s** on wide shapes |
| **Q4_K** | 12 (`kind=1`) | ✅ Native `qgemv` kernel | ✅ Multi-token GEMM templates | ✅ Supported (GU main format, V2/V3 fast kernels) | Real Q4_K expert blocks verified via CPU oracle (`relL2` ~1e-8) |
| **Q5_K** | 13 (`kind=2`) | ✅ Native `qgemv` kernel | ✅ Multi-token GEMM templates | ✅ Supported (GU & down; V3 batch-load Q5 down path) | Q5K down V3 microbenchmark **+13.2%** over V2 |
| **Q6_K** | 14 (`kind=3`) | ✅ Dedicated optimized kernel (pair-factorized SWAR + LDS bank swizzle, `SI_Q6K_FAST_GEMV=0` rollback) | ✅ Multi-token GEMM templates | ✅ Supported (down pair kernel) | **604–612 GB/s** @ 248,320×2,048 (`lm_head`, 2.72× over baseline) |

All quantization decoding and dot products run as **native HIP kernels compiled for `gfx906`** in `shallow-infra-backend-mi50` — no external BLAS/ggml fallback on the hot path. Unaligned 34B/144B/210B quant blocks use safe byte-wise (`memcpy`) loads with UB-sanitizer verification.

### Runtime, memory & observability capabilities

| Feature | Status | How it works / knobs |
| --- | --- | --- |
| **Mode A resident expert pool** | ✅ **Default in plugin `step`** | GPU computes top-8 restricted to READY slots via device-side mask; CPU never issues a per-layer miss rescue (`demand_miss.blocking_loads=0`). |
| **Asynchronous expert slot management** | ✅ | Slot state machine `FREE / LOADING / READY / IN_USE`; admission/retire planner overlaps with compute; async H2D prefetch on copy streams, only `READY && !IN_USE` slots evictable. |
| **Dynamic expert slots per layer** | ✅ | Slot budget derived from remaining HBM (`SI_GPU_EXPERT_CACHE_MB`, `SI_GPU_EXPERT_SLOTS_PER_LAYER`); shared pools and generation-tracked slot maps. |
| **Paged KV cache & COW** | ✅ | `PageManager` logical→physical page tables (`page_tokens` from config), double-buffered device tables + pinned ring option (`SI_W5_BT_COMPUTE_RING`), COW/tentative rollback for MTP. |
| **GDN & QSA state residency** | ✅ | Recurrent GDN state, convolution state, QSA indexer pools and KV pools device-resident via paged views (`gpu_qsa_attention`, `gdn_*` kernels); non-expert intermediates stay in preallocated VRAM slots. |
| **Host sync profile** | Measured | **0 demand-rescue stalls** on GPU forward; host syncs happen at explicit boundaries (QSA `PageManager` event waits + one token-boundary `head_downloadSync`). |
| **Virtual VRAM & NexusDB tiers** | ✅ | NexusDB `vram_engine` logical-page authority + `shallow-infra-memory` HBM adapter (`promote`/`demote`, segment `beginLoad`/`retire`, generation/lease/fence guards). |
| **Timeline observability platform** | ✅ Built-in (opt-in) | CPU phase spans + optional GPU kernel/copy tracks with flow/parent-child relationships; exports Chrome/Perfetto JSON and ships a zoomable track viewer. Off by default with negligible cost when disabled. Enable with `SI_TIMELINE_TRACE=/path.json`, windowed capture via `SI_TIMELINE_START_POS` / `SI_TIMELINE_TOKENS`, GPU tracks via `SI_TIMELINE_GPU_KERNELS=1` / `SI_TIMELINE_GPU_COPIES=1`. |
| **Plugin runtime & multi-card pin** | ✅ | Pure C++ **Clevis HostApi v11 / ABI v6**: one `engine` owner plugin, `model-qwen4` adapter, per-card `backend-mi50` plugin. Hot path goes through **pure C ABI direct calls** after load-time checks (`card=<n>` / `SI_MI50_CARD_INDEX` pinning). |

### Measured performance on one MI50

<div align="center">
  <img src="docs/assets/readme/perf-benchmarks.png" alt="Measured decode throughput and kernel gains on a single MI50" width="100%">
</div>

**End-to-end greedy decode (`Qwen4-35B-A3B UD-Q4_K_XL`, batch=1, one MI50 16 GB):**

| Run / configuration | Mean ms / token | Throughput (TPS) | Measurement basis |
| --- | --- | --- | --- |
| Stage 2 legacy host-centric decode (historical) | ~400 | ~2.5 | Pre-Stage 3 architecture reference |
| Mode A before this bandwidth campaign | ~22.2 | **45.15** | Same clean wall-clock harness, pre-PR #44–#47 baseline |
| `lm_head` Q6_K kernel (PR #44) in isolated 3×3 lock A/B | 21.10 → 19.78 | 47.41 → **50.55** | In-lock interleaved A/B (3×3), baseline A vs candidate B |
| Non-expert Q8_0 GEMV (PR #47) in isolated 5×5 lock A/B | 22.41 → 21.35 | 44.63 → **46.85** | Same window A1B1…A5B5 (5×5), kernel alone −1.06 ms/tok |
| **Current official `main` (PR #44–#48 merged)** | **19.42** | **51.48 (~51.5)** | 340-token clean wall-clock (`ms_per_generated_token`), zero trace hooks |
| Steady-state decode window on that build | **17.22** | **~58.1** | 30 consecutive steady `forward` calls (excluding prefill & initial pool warm-up) |

<sub>*Full-run and isolated A/B numbers come from separate lock windows — compare within a row (A vs B measured in the same lock window) rather than across rows when machine clock drift matters. Raw JSONs and scripts are recorded in the PR reports under [`docs/reports/`](docs/reports/).*</sub>

**Kernel-level measurements behind those numbers:**

| Kernel / operator | Baseline | Optimized (`main`) | Evidence |
| --- | --- | --- | --- |
| `lm_head` Q6_K GEMV `248320×2048` | 1.875 ms (**222.5 GB/s**) | **0.682–0.690 ms (604–612 GB/s)** | PR #44 · 2.72× speedup, 340 greedy IDs identical |
| Non-expert Q8_0 GEMV `12288×2048` | 0.0596 ms (**448.4 GB/s**) | **0.0415 ms (643.6 GB/s)** | PR #47 · 1.44× speedup; narrow shapes still under active tuning |
| GDN delta fast-128 update | 15.45 µs | **9.94 µs (−36%)** | PR #46 · microbenchmark, 15/15 runs 340 IDs identical |
| `VramManager::poll` index lookup | Full `std::map` tree scan per poll (~550 µs/call hot spots) | **Exact pending/dead index (O(pending+dead))** | PR #48 · 5×5 clean lock A/B saved **0.93 ms/token (+4.71% TPS)** |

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
| **Mode A production decode loop** | Resident-only expert pool + device-side masked top-8 on the default plugin `step` path; zero per-layer CPU miss rescue; measured **51.5 TPS** full-run and **~58 TPS** steady decode on one MI50. |
| **Timeline observability platform** | Opt-in CPU span + GPU kernel/copy timeline with nesting/flow tracks and a browser viewer (`SI_TIMELINE_TRACE`). Fixed coordinate/ruler alignment; hot-path off switch. |
| **MTP speculative decoding** | `blk.40` + `nextn.*`; transactional snapshot / rollback; greedy-equivalent standalone path. Batch-1 speedup negative — **deferred to the final optimization stage**. |
| **Clevis integration** | Pure C++ plugins on strict HostApi v11 / ABI v6; single engine plugin + Qwen4 model plugin + per-card MI50 backend plugin; E2E RPC generates 16 tokens matching the CPU baseline. |
| **Virtual VRAM core** | NexusDB `vram_engine` (Rust, `si_vram_*` C ABI) + `shallow-infra-memory` (C++ HBM adapter, `si_*` C ABI): page promote/demote, segment load/retire, device PTE / segment tables, cross-DSO single-instance gate. |
| **Design archive** | 10 stage-3 design documents (`docs/design/00`–`09`) consolidated into `main`, plus reproducible reports and evidence under `docs/reports/`. |

---

## Quick start

> Requirements for the GPU path: ROCm 6.3.3 / HIP toolchain and a built per-card `shallow-infra-backend-mi50` plugin; CPU builds need only a C++17 toolchain. Model weights are not bundled — point the engine at a local Qwen4 GGUF directory.

### Plugin split (four plugins, one engine owner)

```bash
# Build the per-card MI50 backend plugin (one instance per physical card; card=<n>)
bash plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh
# Build the model-agnostic engine core shared library
bash engine/build_engine_core.sh
# Build the Qwen4 model plugin (pure C ABI si_model_qwen4_*)
bash plugins/shallow-infra-model-qwen4/build_clevis_plugin.sh
# Build the single engine plugin (owns EngineRuntime/memory/scheduling; loads model plugin via C ABI)
bash plugins/shallow-infra-engine/build_clevis_plugin.sh
# Build the export plugin (OpenAI/Anthropic HTTP+SSE + native engine RPC passthrough)
bash plugins/shallow-infra-export/build_clevis_plugin.sh
# CPU-only split contract smoke (manifest/linkage/ownership/dlopen)
bash plugins/shallow-infra-engine/tests/run_split_contract.sh
# CPU-only export plugin tests (fake engine + real HTTP/SSE)
bash plugins/shallow-infra-export/tests/run_tests.sh
```

`bundle.clevis` lists the four plugins. Deploy **one `backend-mi50` instance per engine/vkernel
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

Useful knobs for the GPU expert cache: `SI_GPU_EXPERT_CACHE_MB`, `SI_GPU_EXPERT_SLOTS_PER_LAYER`, `SI_GPU_ASYNC_PREFETCH`, `SI_EXPERT_PREDICT_FILE`. Rollback/perf switches for fast kernels: `SI_Q6K_FAST_GEMV=0`, `SI_Q8_FAST_GEMV=0`, `SI_GDN_FAST=0`, `SI_MOE_V3_GEMV=0`. See [`docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md`](docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md) for the measured modes and their exact semantics.

---

## Repository map

```text
shallow-infra/
├── engine/        C++17 inference engine — GGUF, quant, tokenizer, Qwen4 forward, GPU runner
├── memory/        HBM / device adapter — VramManager, page pool, PTE + segment tables, pure C ABI
├── plugins/       Clevis plugins — shallow-infra-engine (single owner), shallow-infra-model-qwen4 (model), shallow-infra-backend-mi50 (per-card backend), shallow-infra-export (OpenAI/Anthropic/engine HTTP frontend)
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
- [x] Mode A default forward path: resident-only expert pool + device-side masked top-8 (zero demand-rescue on GPU)
- [x] Paged KV / GDN / indexer state wired into live inference with token-boundary synchronization
- [x] Predictor-side async expert management and slot state machine on the production path
- [x] Bandwidth campaign wave 1: `lm_head` Q6_K (604 GB/s), non-expert Q8_0 wide shapes (644 GB/s), fast GDN delta, `VramManager` poll index
- [x] Opt-in timeline observability platform (CPU spans + GPU kernel/copy tracks, Perfetto-compatible JSON + track viewer)
- [ ] Narrow-shape Q8_0 GEMV bandwidth (HC `260×8192`, narrow `cols` shapes) and intra-layer small-kernel fusion *(in progress)*
- [ ] Wire MTP batched verification into the Mode A plugin path *(deferred to the final optimization stage)*
- [ ] Remove legacy `VramManager` compatibility object from the engine plugin
- [ ] Reach **60+ tok/s sustained full-run decode** (steady-state decode already ~58 tok/s) on one MI50 with repeatable clean wall-clock benchmarks

---

<div align="center">
  <sub>Built for the memory wall. Tested on real silicon. Every number has a report.</sub>
</div>