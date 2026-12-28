# Shallow Infra W5/W6 GPU 性能剖析报告（perf_metrics.py 生成）

- **host**: wpp-To-be-filled-by-O-E-M
- **commit**: c664f45ced153479670c1d02c2bcd6b8edca9033
- **dirty_files**: 1
- **model**: /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL
- **spec**: /home/wpp/si-wt/gpu-audit/.review-mtp/configs/qwen4-35b-a3b.json
- **prompt_ids**: 760,6511,314,9338,369
- **mode**: mtp-sweep
- **mtp_d**: 0
- **mtp_sweep**: 1,2,3,4
- **capacity_gate**: 0
- **async_gate**: 1
- **async_repo**: /home/wpp/si-wt/gpu-audit/.review-mtp
- **lock**: /home/wpp/si-wt/.gpu_test.lock
- 生成时间: 2026-12-28T12:23:36.914651+08:00

## 1. 摘要（canonical 16-token，多轮中位数）

本套件无 `canonical_t16` 组（例如纯 `--mtp-sweep` 套件）；请见 §2 分组明细与 §6 MTP D sweep。

## 2. 分组明细（含 sweep / once）

| group | reps | fwd/run | decode ms med/p95 | TPS | host_syncs/fwd | H2D/fwd | D2H/fwd | dem loads/fwd | evict/fwd | dem hit |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| mtp_d1_t16 | 1 | 25 | 373.7/472.6 | 2.68 | 2196.0 | 405.5 MiB | 73.7 MiB | 60.5 | 0.5 | 81.1% |
| mtp_d2_t16 | 1 | 28 | 368.8/478.7 | 2.71 | 2186.6 | 365.5 MiB | 73.8 MiB | 53.6 | 0.5 | 83.2% |
| mtp_d3_t16 | 1 | 30 | 376.8/497.1 | 2.65 | 2193.2 | 347.0 MiB | 74.0 MiB | 50.0 | 0.7 | 84.4% |
| mtp_d4_t16 | 1 | 29 | 362.9/470.0 | 2.76 | 2211.4 | 359.0 MiB | 74.2 MiB | 51.8 | 0.7 | 83.8% |

## 3. canonical 每轮原始值

本套件无 canonical 组。

## 4. VRAM 池分桶（canonical 首轮，容量口径）

本套件无 canonical 组，无池分桶。

## 5. 回归门（vs 参考基线，旧 w6 DEFAULT_THRESHOLDS）

本套件未传 `--check`，未运行旧 w6 门；旧门阈值保持冻结，见容量门 §7 与 `gate_old_w6.*`。

## 6. MTP 投机解码 D sweep（--mtp D）

| D | groups | rounds | proposed | accepted | rate | mtp_ms | target_ms | wall_ms | gen tok/s | COW pages/begins/rollbacks | events cleanup | ids 一致 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:--:|
| 1 | mtp_d1_t16 | 10 | 10 | 7 | 70.0% | 320.8 | 10602.5 | 11559.8 | 1.38 | 100/100/30 | 140 | yes |
| 2 | mtp_d2_t16 | 8 | 16 | 10 | 62.5% | 347.3 | 11474.4 | 12761.7 | 1.25 | 140/150/50 | 140 | yes |
| 3 | mtp_d3_t16 | 8 | 24 | 10 | 41.7% | 450.5 | 12555.4 | 14061.4 | 1.14 | 160/170/70 | 140 | yes |
| 4 | mtp_d4_t16 | 7 | 28 | 11 | 39.3% | 471.7 | 11849.1 | 13456.1 | 1.19 | 160/170/60 | 140 | yes |

> 注：MTP `wall_ms` 仅覆盖 `generate_greedy_mtp`（不含模型加载）；target_ms 为权威 trunk 校验/提交，mtp_ms 为 blk.40 draft 前向。投机解码目标权威，正常情况下各 D 的生成 ids 应与非 MTP greedy 完全一致。

## 7. 容量感知门（capacity gate，102 槽容量口径）

本套件未传 `--capacity-check`（纯 MTP sweep 或旧套件）；容量门结论见 `gate_capacity.{json,md}` 与 W10 报告。

## 8. 异步门（Stage 3：真异步 GPU 融合验收，ASYNC_DEFAULTS）

**总体结论: FAIL**（FAIL 阻断；WARN 需人工确认；UNKNOWN 表示埋点缺失，不得假 PASS）

静态扫描：active=63 / total=63，allowlisted=0，by_severity={'P0': 3, 'P2': 8, 'P1': 52}，git=c664f45ced153479670c1d02c2bcd6b8edca9033 untracked=42

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| P0 宿主阻塞模式（demand/evict 内 eventSync+poll） | 3 处 active: ASYNC-001 engine/expert_slot_pool.cpp:311; ASYNC-002 engine/expert_cache.cpp:116; ASYNC-001 engine/expert_cache.cpp:144 | ASYNC-001/002 清零；allowlist 必须写明理由/owner/过期 | **FAIL** | git c664f45ced153479670c1d02c2bcd6b8edca9033, untracked=42；完整证据见 async_static.md |
| P1 逐层同步/host-probs 边界清单 | 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync） | decode 热路径上的逐层 D2H/compute sync 必须由 runtime boundary 对账清零或入 allowlist | **WARN** | 静态清单不等于运行时阻塞；需与 host_sync_breakdown 对账 |
| P2 expert 子系统其余 eventSync/poll 清单 | 8 处 active（engine/expert_slot_pool.cpp:96; engine/expert_slot_pool.cpp:332; engine/expert_slot_pool.cpp:338; engine/expert_slot_pool.cpp:373; engine/expert_slot_pool.cpp:407; engine/expert_slot_pool.cpp:468） | 逐一确认是否在 decode 热路径；prefill/容量增长路径可 allowlist | **WARN** |  |
| decode host_syncs/token（分口径缺失，UNKNOWN） | 无任何 host_syncs 数据 | 需 async.host_syncs_decode + host_sync_breakdown；粗上界含 prefill，不能据此判达标 | **WARN** | 旧 a7c2 基线只有全口径计数器；WARN 表示证据不足，不得判 PASS |
| host_syncs 总量 / 每 forward（连续性对照） | None / None | 与旧门口径一致，仅作趋势对照 | **PASS** | 旧 w6 门阈值冻结，由 gate_old_w6 独立判定 |
| demand_miss_wait 埋点 | 未上报 async.demand_miss.* | 需 count/wait_ms_total/wait_ms_max/steady_state_*/async_loads/blocking_loads | **WARN** | 静态 ASYNC-001 仍会对 demand 内 eventSync+poll 判 P0 |
| eviction host drain 埋点 | 未上报 async.eviction.* | 需 host_drained_count/async_marker_count/host_drain_wait_ms | **WARN** | 静态 ASYNC-002 覆盖 evictSlot lambda 内 eventSync+poll |
| events_live 斜率 | 无 cap_n* 序列且未上报 async.events_live_slope | 需 --capacity-gate 套件或候选埋点 | **WARN** |  |
| lease 无增长（容量门未运行） | 未跑 --capacity-gate | lease 泄漏由独立容量门覆盖；建议同套件补跑 | **WARN** |  |
| 物理 VRAM 峰值 (1Hz rocm-smi) | n/a | ≤ 14 GiB | **WARN** | 未提供 vram_summary.json |
| 套件后 VRAM 回到基线 (before→after) | delta=0 B (0.0 MiB) | \|delta\|≤256 MiB；历史空闲基线 88,506,368 B±驱动底噪 | **PASS** |  |
| 预测器形态 | 未上报 async.predictor.kind | 需上报 kind/params/probs_d2h_per_token；静态 ASYNC-004 同步检查 | **WARN** |  |

**WARN 项（不阻断，需人工确认）：**
- P1 逐层同步/host-probs 边界清单: 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync）
- P2 expert 子系统其余 eventSync/poll 清单: 8 处 active（engine/expert_slot_pool.cpp:96; engine/expert_slot_pool.cpp:332; engine/expert_slot_pool.cpp:338; engine/expert_slot_pool.cpp:373; engine/expert_slot_pool.cpp:407; engine/expert_slot_pool.cpp:468）
- decode host_syncs/token（分口径缺失，UNKNOWN）: 无任何 host_syncs 数据
- demand_miss_wait 埋点: 未上报 async.demand_miss.*
- eviction host drain 埋点: 未上报 async.eviction.*
- events_live 斜率: 无 cap_n* 序列且未上报 async.events_live_slope
- lease 无增长（容量门未运行）: 未跑 --capacity-gate
- 物理 VRAM 峰值 (1Hz rocm-smi): n/a
- 预测器形态: 未上报 async.predictor.kind

## 9. 复现

```bash
cd /home/wpp/si-wt/gpu-audit
bash engine/tests/perf/run_perf.sh --full   # 旧 w6 套件（3 轮 + sweep + once），flock 串行
bash engine/tests/perf/run_perf.sh --quick   # 快速单轮冒烟
# 容量感知门套件：3 canonical + cap_n1/8/20/32/36 + once + n36 物理 VRAM 探针
bash engine/tests/perf/run_perf.sh --capacity-gate \
  --check engine/tests/perf/baselines/04408ad_fresh_metrics.json \
  --capacity-check engine/tests/perf/baselines/a7c2f36_fresh_metrics.json
# MTP D=1..4 sweep（可与容量门套件分两次持锁运行）
bash engine/tests/perf/run_perf.sh --mtp-sweep 1,2,3,4
# Stage 3 异步门（静态检查器 + 异步契约 + 旧门/容量门独立）
bash engine/tests/perf/run_perf.sh --capacity-gate --async-gate \
  --async-baseline engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \
  --expected-ids 11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338
```

> 所有 GPU 运行经 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；脚本只运行本 worktree 构建的二进制，不触碰其他 worktree。