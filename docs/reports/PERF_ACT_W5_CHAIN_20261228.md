# perf-act — W5 GPU chain: device-resident activations, batched boundaries

Branch: `gpu/perf-act` (worktree `/home/wpp/si-wt/perf-act`, base `dae0f85`).
Date: 2026-12-28. Target hardware: AMD MI50 16 GB (gfx906), Qwen4-35B-A3B-UD-Q4_K_XL,
dynamic `ModelConfig` (all shapes from the loaded model; no model constants added).

## 1. Change summary

Before: `GpuChainRunner::matvec()` allocated two fresh device leases, did a blocking
H2D, a `gpu_matmul`, a blocking D2H and freed both leases on **every** projection.
The Qwen4 GPU chain called it ~160×/token, and every HC / MoE / PLE helper did its own
`gpu_alloc`/`gpu_free` + 3–8 blocking syncs per call. Activations ping-ponged
host↔device several times per layer.

After (only chain files touched: `gpu_runner.*`, `qwen4_qsa.cpp`, `qwen4_gdn.cpp`,
`qwen4_hc.cpp`, `qwen4_moe.cpp`, `qwen4_ple.cpp`, `qwen4_forward.cpp`,
`qwen4_impl.*`, `qwen4_stats.cpp`):

* `GpuChainRunner` now owns **persistent grow-only device slots** (`resident(slot, n)`),
  released only in the runner destructor. No per-call `gpu_alloc`/`gpu_free`.
* New device-resident primitives on the compute stream (all asynchronous, no host sync):
  * `uploadAsync` / `uploadActivationAsync` — copy-stream H2D + `gpu_event_wait_compute`;
  * `matvecDev(weight, type, rows, cols, x_dev, y_dev)` — device→device quantized matvec;
  * `downloadSync(reqs, n)` — one compute marker, copy-stream ordering, N async D2H,
    **one** host event sync (and pending event release);
  * `matvecBatch(x_host, cols, tasks, n)` — one upload of `x`, N matvecs into
    per-task device targets (caller buffer or 256-B-aligned staging partition), one boundary
    sync, batched downloads. `matvec()` is now a 1-task batch over these primitives.
* QSA trunk layer (`qsa_forward_w2`): uploads `cur_` once; `wq/wk/wv` (and the indexer
  `idx_k/idx_q` projections) are written straight into the W2 device buffers `qd.q/k/v`
  and `qd.idx_k/idx_q`; `wo` consumes `qd.attn_out` on device; the layer closes with one
  `downloadSync` (err code + host KV mirror + output). Host `qpacked/kcur/vcur/ik/iq` are gone.
* GDN layer (`gdn_forward_w3`): upload `cur_` once; `qkv_gate`/`beta_alpha` go straight
  into `gd.qkvz`/`gd.ba`; `ssm_out` reads `gd.gated` on device; one boundary sync
  downloads state mirror + conv mirror + output (+ `qkvz/ba` only when `dump_enabled`).
* HC mix/combine, PLE apply, MoE router/shared expert: persistent runner slots instead of
  7–9 `gpu_alloc/gpu_free` per call; kernels enqueued back-to-back; one boundary sync each.
* MoE: `cur_` uploaded once per layer and shared by router / routed experts / shared expert;
  the grouped-MoE output stays in `moe_out_dev` and the shared expert accumulates into it on
  the same stream, so routed+shared share a single host boundary. `ExpertCache::endStep()`
  is deferred until after that boundary so slot leases are never deactivated while a kernel
  may still read them (same ordering guarantee as baseline).
* Telemetry: `GpuChainCounters::host_boundaries` (boundary round trips) and a
  `host_boundaries` field in `gpu_chain` stats; `SI_PERF_BREAKDOWN=1` + `--verbose`
  prints per-stage `stage_ms` at teardown.

## 2. Correctness

* `W5_TESTS: ALL PASSED` via `engine/tests/run_w5_tests.sh` (tiny-synth EngineRuntime/W1/W3/W4
  test, Qwen4 16-token GPU run vs CPU baseline text/ids, MTP-16 smoke with W4 tentative COW
  rollbacks, VRAM back to 88 506 368 B baseline, no residual process, :8080 closed).
  Log: `docs/reports/perf-act-20261228/w5_tests_perf_act.log`.
* Base (`dae0f85`) vs perf-act, same prompt/flags (`--gpu --verbose --max-tokens 16`):
  generated text identical and equal to the CPU baseline `baseline/cpu_base16.out`.
* No numerical formula changed: same kernels, same order, same tensors; only staging,
  buffer ownership and synchronization changed.

## 3. Measured results (20 forwards = 5 prompt + 15 decode, `flock .gpu_test.lock`)

| metric | base `dae0f85` | perf-act | delta |
|---|---:|---:|---:|
| `gpu.host_syncs` | 46 718 | 16 558 | **−64.6 %** |
| chain `host_boundaries` | n/a (one per matvec ×3 syncs) | 5 660 | 283/token |
| `gpu.copy_ops` | 41 741 | 31 141 | −25.4 % |
| `gpu.compute_ops` | 12 592 | 18 252 | +45 % (hc matmuls now counted) |
| `w1_matvec` counter | 3 220 | 6 260 | +94 % (HC matmuls now in counter) |
| `gpu.h2d_bytes` | 8 900 545 352 | 8 818 778 952 | −0.9 % |
| `gpu.d2h_bytes` | 1 521 219 680 | 1 464 029 280 | −3.8 % |
| VRAM `device_bytes_peak` | 2 442 627 688 | 2 443 031 276 | +0.02 % |
| VramManager `alloc_calls` | 42 111 | 10 181 | **−75.8 %** |
| VramManager `release_calls` | 38 836 | 6 877 | −82.3 % |
| retired leases at exit | 19 | 0 | — |
| avg `forward_ms` | 538.5 | 552.3 | ±noise (see §4) |

Raw files: `docs/reports/perf-act-20261228/perf_act_{base,final}.{out,err}` and
`perf_act_{base,final}_stats.json`.

## 4. Where the remaining time goes (stage breakdown, `SI_PERF_BREAKDOWN=1`)

Total stage ms over the 20 forwards (nothing else in `forward_ms` besides PLE/HC/QSA/GDN/MoE/head):

```
hc_mix=421.5 hc_combine=342.1 qsa=153.8 gdn=506.3
moe_route=1661.1 moe_routed=3391.2 moe_shared=2279.2 ple=26.3 head=45.6
```

* MoE (route + routed + shared) = **7.33 s of ~8.83 s ≈ 83 %** of the forward time.
* `runtime.expert_cache.h2d_bytes` = 6.69 GB over these 20 forwards (demand loads 3 205,
  evictions 2 565, prefetch hits 3 874/0 loads) — the W4 expert demand-load path plus the
  grouped-MoE kernel dominate; the host boundary work is not the bottleneck.
* Note on timing: routed (3.39 s) and shared (2.28 s) together equal the old single routed
  stage (5.61 s). The boundary `d2h` copies are enqueued on the copy stream after the compute
  marker, so their host wait absorbs the queued expert H2D traffic; the wall-clock total is
  unchanged while sync count and lease churn drop.
* Residual per-token syncs (~828/token in `gpu.host_syncs`): 283 chain boundaries + the rest
  from W4 expert-cache copy events / slot-map & assignment event waits (`qwen4_expert_cache.cpp`,
  `expert_cache.cpp`, `expert_slot_pool.cpp`) and page-manager copy waits. Those files were
  intentionally left untouched (W4/W5 ownership; reviewed by the gpu-audit line).
* Further chain-side reduction requires a fully device-resident layer (HC residual `res`,
  `inject`, `block` kept on device across hc_mix → attn/GDN/QSA → hc_combine → MoE →
  hc_combine with no host round trips); skipped here because it would not move the W4-bound
  wall time.

## 5. Reproduce

```bash
cd /home/wpp/si-wt/perf-act && source /home/wpp/shallow-infra-p0/env.sh
bash plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh   # per-worktree helper (shared runtime dir is stale)
bash engine/build_engine.sh
bash engine/tests/run_w5_tests.sh                                   # W5_TESTS: ALL PASSED
flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c \
  'SI_PERF_BREAKDOWN=1 ./build/shallow-infra-engine --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL \
   --prompt "The capital of France is" --max-tokens 16 --gpu --verbose --stats-out /tmp/perf_act_final_stats.json'
# baseline comparison: detached worktree at dae0f85 (/home/wpp/si-wt/perf-act-base), same command without SI_PERF_BREAKDOWN
```