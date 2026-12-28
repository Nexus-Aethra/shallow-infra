# Shallow Infra W5/W6 GPU 性能剖析报告（perf_metrics.py 生成）

- **host**: wpp-To-be-filled-by-O-E-M
- **commit**: c1cc30e1d898928659a4baa68c853e8fcf6ffbcd
- **dirty_files**: 6
- **model**: /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL
- **spec**: /home/wpp/si-wt/gpu-audit/.review-b2/configs/qwen4-35b-a3b.json
- **prompt_ids**: 760,6511,314,9338,369
- **mode**: capacity-gate
- **mtp_d**: 0
- **mtp_sweep**: 
- **capacity_gate**: 1
- **async_gate**: 1
- **async_repo**: /home/wpp/si-wt/gpu-audit/.review-b2
- **lock**: /home/wpp/si-wt/.gpu_test.lock
- 生成时间: 2026-12-28T13:43:47.349432+08:00

## 1. 摘要（canonical 16-token，多轮中位数）

| 指标 | 值 |
|---|---:|
| decode 单 token 时延中位 (ms) | 392.2 |
| decode TPS (1000/中位时延) | 2.550 |
| decode p95 (ms) | 505.9 |
| prefill 中位 (ms/forward) | 587.1 |
| wall total (ms, 含加载) | 10264.4 |
| 非 forward 开销 (ms, 加载/初始化) | 1221.8 |
| host_syncs 总计 / 每 forward | 42589 / 2129.4 |
| H2D 字节 / 每 forward | 9.400 GiB / 481.3 MiB |
| D2H 字节 / 每 forward | 1.417 GiB / 72.5 MiB |
| copy_ops / compute_ops | 43660 / 10311 |
| 专家 demand 命中率 | 76.7% |
| 专家槽位/层 (slots_per_layer) | 102 |
| 预取严格 yield (strict hits/loads) | 23.4% |
| 预测驻留率 prediction_hits/漏斗 | 76.8% |
| prediction_hits / prefetch_loads / dropped | 6675 / 2016 / 0 |
| 规划漏斗 (pred+load+drop) | 8691 |
| 专家 demand_loads / evictions | 1489 / 11 |
| 专家 H2D 字节 | 6.806 GiB |
| Predictor 反馈命中率 | 57.1% |
| events_live (stats / cleanup) | 323 / 140 |
| live_leases (stats / cleanup) | 11837 / 11077 |
| VRAM pool_total / peak | 10.860 GiB / 9.125 GiB |
| generated ids 跨轮一致 | True |

## 2. 分组明细（含 sweep / once）

| group | reps | fwd/run | decode ms med/p95 | TPS | host_syncs/fwd | H2D/fwd | D2H/fwd | dem loads/fwd | evict/fwd | dem hit |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| canonical_t16 | 3 | 20 | 392.2/505.9 | 2.55 | 2129.4 | 481.3 MiB | 72.5 MiB | 74.5 | 0.6 | 76.7% |
| cap_n1 | 1 | 5 | n/a/n/a | n/a | 2556.2 | 1.195 GiB | 72.5 MiB | 191.6 | n/a | 40.1% |
| cap_n20 | 1 | 24 | 378.8/505.2 | 2.64 | 2094.7 | 420.2 MiB | 72.5 MiB | 64.2 | 0.8 | 79.9% |
| cap_n32 | 1 | 36 | 389.9/464.3 | 2.56 | 2060.4 | 345.8 MiB | 72.5 MiB | 55.2 | 22.1 | 82.8% |
| cap_n36 | 1 | 40 | 390.5/464.9 | 2.56 | 2052.8 | 327.9 MiB | 72.5 MiB | 53.1 | 27.7 | 83.4% |
| cap_n8 | 1 | 12 | 411.8/508.0 | 2.43 | 2239.1 | 669.9 MiB | 72.5 MiB | 105.4 | n/a | 67.1% |
| once_prefill | 1 | 5 | n/a/n/a | n/a | 2556.2 | 1.195 GiB | 72.5 MiB | 191.6 | n/a | 40.1% |

## 3. canonical 每轮原始值

| run | wall ms | fwd | dec med ms | host_syncs | H2D | D2H | dem loads | evict | events live | live leases cleanup | ids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| canonical_t16_r1 | 10266.0 | 20 | 392.2 | 42589 | 9.400 GiB | 1.417 GiB | 1489 | 11 | 140 | 11077 | 11751 13 561 6511 314 9338 369 524… |
| canonical_t16_r2 | 10264.4 | 20 | 401.4 | 42589 | 9.400 GiB | 1.417 GiB | 1489 | 11 | 140 | 11077 | 11751 13 561 6511 314 9338 369 524… |
| canonical_t16_r3 | 10173.4 | 20 | 390.7 | 42589 | 9.400 GiB | 1.417 GiB | 1489 | 11 | 140 | 11077 | 11751 13 561 6511 314 9338 369 524… |

## 4. VRAM 池分桶（canonical 首轮，容量口径）

| 桶 | 池数 | 容量 | 存活 lease |
|---|---:|---:|---:|
| expert | 120 | 7.938 GiB | 10482 |
| static_weights | 1 | 2.122 GiB | 413 |
| compat_scratch | 1 | 512.0 MiB | 699 |
| workspace | 1 | 128.0 MiB | 0 |
| tentative | 1 | 79.1 MiB | 0 |
| gdn | 30 | 62.8 MiB | 30 |
| upload_staging | 1 | 32.0 MiB | 0 |
| kv | 10 | 5.0 MiB | 20 |
| control | 1 | 504.5 KiB | 180 |
| ple | 1 | 288.0 KiB | 1 |
| indexer | 11 | 110.0 KiB | 11 |
| mtp | 1 | 64.0 KiB | 1 |

## 5. 回归门（vs 参考基线，旧 w6 DEFAULT_THRESHOLDS）

| 指标 | 参考 | 当前中位 | 变化 | 阈值 | 判定 |
|---|---:|---:|---:|---:|:--:|
| decode 时延 | 433.7 | 392.2 | -9.6% | ≤ +15% | PASS |
| 每 forward host_syncs | 2396 | 2129 | -11.1% | ≤ +10% | PASS |
| 每 forward H2D 字节 | 5e+08 | 5.047e+08 | +0.9% | ≤ +10% | PASS |
| 每 forward D2H 字节 | 7.606e+07 | 7.606e+07 | +0.0% | ≤ +10% | PASS |
| 每 forward 专家 demand load | 158.1 | 74.45 | -52.9% | ≤ +15% | PASS |
| 每 forward 专家驱逐 | 140.9 | 0.55 | -99.6% | ≤ +15% | PASS |
| VRAM 峰值 | 3.848e+09 | 9.798e+09 | +154.6% | ≤ +5% | FAIL |
| cleanup 残留 event | 1700 | 140 | -91.8% | ≤ +10% | PASS |
| cleanup 残留 lease | 2515 | 1.108e+04 | +340.4% | ≤ +10% | FAIL |

**总体结论: FAIL**

## 6. MTP 投机解码 D sweep（--mtp D）

本套件未运行 MTP（无 `--mtp` / `--mtp-sweep`）。

## 7. 容量感知门（capacity gate，102 槽容量口径）

**总体结论: PASS**

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| 物理 VRAM 峰值 (1Hz rocm-smi) | 11.347 GiB | ≤ 14 GiB | **PASS** | samples=16 peak_mib=11619.1 |
| cleanup events_live 斜率≈0 (W7-03) | range=0, slope=+0.0000/tok, values=[140, 140, 140, 140, 140] | range≤2, abs(slope)≤0.1 | **PASS** | 恒定 140 = 池化/事件基线；随 N 线性增长即 event 泄漏回归 |
| 专家池槽位硬顶 (每池 ≤ slots_per_layer) | expert_pools=120, slots=102, max_total=12764@n36 | 每池 ≤ 102；cleanup≤stats 逐池归还 | **PASS** |  |
| cleanup lease 结构性容量上限 | max=12764@n36 | ≤ 13224 (expert 12240 + 非专家余量) | **PASS** |  |
| 末段 lease 斜率观察（专家槽位填充期，不判 FAIL） | n32->n36 slope=+6.75/tok, proj@64=12953, expert=12132->12159/12240 (prev_at_cap=False, last_at_cap=False) | 填充期允许增长；硬顶/逐池 cap/归还口径始终生效 | **PASS** | 末段仍在填充 expert 槽位或仅末端到顶，斜率不构成泄漏证据；若下一台阶两端点均满后仍增长再判 FAIL。硬顶与归还口径已单独校验。 |
| decode 时延中位 | 392.2 | ref 399.3 (-1.8%, 阈 ≤+10%) | **PASS** |  |
| 每 forward host_syncs | 2129 | ref 2129 (+0.0%, 阈 ≤+5%) | **PASS** |  |
| 每 forward H2D | 5.047e+08 | ref 5.047e+08 (+0.0%, 阈 ≤+5%) | **PASS** |  |
| 每 forward D2H | 7.606e+07 | ref 7.606e+07 (+0.0%, 阈 ≤+5%) | **PASS** |  |
| 每 forward demand load | 74.45 | ref 74.45 (+0.0%, 阈 ≤+15%) | **PASS** |  |
| 每 forward eviction | 0.55 | ref 0.55 (+0.0%, 阈 ≤+20%) | **PASS** |  |
| canonical ids 确定性/一致性 | runs=3, cross-rep=same, vs expected=match | 跨轮一致且等于固定 expected ids | **PASS** |  |
| 套件后 VRAM 回到基线 (before→after) | delta=0 B (0.0 MiB) | ≤ 256 MiB | **PASS** |  |

### 7.1 N sweep 斜率序列（cap_n1/n8/n20/n32/n36）

| N | ev(c/s) | leases(c/s) | used cleanup | host_syncs | H2D B | evict | demand loads | COW/rollback |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | 140/578 | 6012/6772 | 3.599 GiB | 12781 | 5.975 GiB | 0 | 958 | 0/0 |
| 8 | 140/323 | 8820/9580 | 5.404 GiB | 26869 | 7.851 GiB | 0 | 1265 | 0/0 |
| 20 | 140/272 | 11680/12440 | 7.246 GiB | 50272 | 9.849 GiB | 20 | 1542 | 0/0 |
| 32 | 140/314 | 12737/13497 | 7.935 GiB | 74176 | 12.156 GiB | 794 | 1986 | 0/0 |
| 36 | 140/272 | 12764/13524 | 7.952 GiB | 82114 | 12.809 GiB | 1107 | 2124 | 0/0 |

容量账：expert 池 120 × 102 槽 = 12240 lease 硬顶；非 expert 池 59 个；结构总顶 13224；实测峰值 12764@n36。

## 8. 异步门（Stage 3：真异步 GPU 融合验收，ASYNC_DEFAULTS）

**总体结论: FAIL**（FAIL 阻断；WARN 需人工确认；UNKNOWN 表示埋点缺失，不得假 PASS）

静态扫描：active=68 / total=68，allowlisted=0，by_severity={'P0': 2, 'P2': 14, 'P1': 52}，git=c1cc30e1d898928659a4baa68c853e8fcf6ffbcd untracked=17

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| P0 宿主阻塞模式（demand/evict 内 eventSync+poll） | 2 处 active: ASYNC-001 engine/expert_slot_pool.cpp:394; ASYNC-001 engine/expert_cache.cpp:232 | ASYNC-001/002 清零；allowlist 必须写明理由/owner/过期 | **FAIL** | git c1cc30e1d898928659a4baa68c853e8fcf6ffbcd, untracked=17；完整证据见 async_static.md |
| P1 逐层同步/host-probs 边界清单 | 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync） | decode 热路径上的逐层 D2H/compute sync 必须由 runtime boundary 对账清零或入 allowlist | **WARN** | 静态清单不等于运行时阻塞；需与 host_sync_breakdown 对账 |
| P2 其余宿主同步清单（expert 子系统 / MTP adapter teardown 等） | 14 处 active（ASYNC-007 engine/expert_slot_pool.cpp:132; ASYNC-007 engine/expert_slot_pool.cpp:145; ASYNC-007 engine/expert_slot_pool.cpp:422; ASYNC-007 engine/expert_slot_pool.cpp:463; ASYNC-007 engine/expert_slot_pool.cpp:493; ASYNC-007 engine/expert_slot_pool.cpp:520） | 逐一确认是否在 decode 热路径；prefill/容量增长/teardown 路径可 allowlist | **WARN** |  |
| decode 阻塞类 host_syncs/token（boundary 全口径） | 99.267（1489/15 tok；host-visible 合计 99.267/tok） | ≤ 1.0/token，且仅 logits 边界可宿主同步 | **FAIL** | blocking 明细: expert_demand_load=1489, expert_evict_slot_reuse=0, other=0, slotmap_assign_sync=0 |
| logits/sampling 边界 host_syncs/token | 0.000（0） | ≤ 1.0/token（每 token 一次采样边界） | **PASS** | breakdown 无 logits 键 |
| token 边界 broker 批量 poll/token（非阻塞 drain，软限） | 0.000（0） | ≤ 2.0/token（软限 WARN；不得在 demand/evict 内逐个 poll） | **PASS** | expert_broker_batch_poll=0 |
| host_syncs 总量 / 每 forward（连续性对照） | 42589 / 2129.4 | 与旧门口径一致，仅作趋势对照 | **PASS** | 旧 w6 门阈值冻结，由 gate_old_w6 独立判定 |
| 稳态 demand_miss 宿主等待次数（warmup 除外） | steady=531, total_miss=1489, blocking_loads=1489, async_loads=0 | steady_state_count=0（demand 不得 eventSync+poll） | **FAIL** | wait_ms_total=391.38, wait_ms_max=0.59281 |
| 稳态 demand_miss 等待 ms/token | 15.8049（steady_wait_ms=237.1/15 tok） | ≤ 1.0 ms/token | **FAIL** |  |
| demand miss/token（预测器质量目标，非阻塞） | 99.27/token（count=1489） | 设计目标 ≈ 10/token；超出说明预取/预测质量不足，应改进 21M MLP 与 prefetch 策略 | **WARN** | miss 只影响性能；正确性不依赖预测器，miss 走异步高优预取 |
| 阻塞式 demand load 计数（含 warmup） | 1489 | 稳态应为 0；warmup 可计但需单列 | **WARN** |  |
| eviction 宿主排空次数（eventSync+poll 复用槽位） | host_drained=0, async_marker=11, wait_ms=0 | host_drained_count=0；evict 走 compute marker + copy stream wait / EVICTING 延迟回收 | **PASS** |  |
| H2D bytes/token（decode 分口径） | 464.65 MiB/token vs ref 641.71（粗上界，-27.6%） | 同口径对比，超 +15% WARN（预取策略可改变流量） | **PASS** |  |
| prefetch yield/hits/loads/dropped | yield=0.2341, hits=472, loads=2016, dropped=0 | yield 需显著高于 a7c2 的 0.2341（预测器/调度改进）；dropped 需可解释 | **PASS** | yield=命中的有效预取/预取 load 数；dropped 为置信门丢弃，需报告原因 |
| events_live 斜率≈0（N sweep 复用容量门序列） | slope=+0.0000/tok, range=0, values=[140, 140, 140, 140, 140] | \|slope\|≤0.1, range≤2 | **PASS** |  |
| lease 无增长/无泄漏（复用容量门结论，不重复判定） | capacity_gate=PASS | 容量门硬顶/归还口径独立冻结 | **PASS** | 详见 gate_capacity.md；异步门不修改其阈值 |
| decode TPS 对 a7c2 before 基线回归 | 2.550 TPS vs ref 2.500（+2.0%） | 回落 >10% FAIL（不设绝对 TPS 地板） | **PASS** | 2.5 TPS 是假异步/宿主阻塞链产物，不是 MI50 上限；阶段3 目标是消除阻塞链后实测提升 |
| ids 精确对拍（跨轮 + expected） | runs=3, cross-rep=same, expected=match | 必须逐 token 完全一致（异步预取不得影响正确性） | **PASS** |  |
| text 精确对拍（stdout sha 跨轮 + 期望片段） | cross-rep=same; sha16=['264a18a0c0e4c3ef']; expected-text match | stdout 文本必须与基线逐字一致；异步只允许改变时序 | **PASS** |  |
| 物理 VRAM 峰值 (1Hz rocm-smi) | 11.347 GiB | ≤ 14 GiB | **PASS** | samples=16 |
| 套件后 VRAM 回到基线 (before→after) | delta=0 B (0.0 MiB) | \|delta\|≤256 MiB；历史空闲基线 88,506,368 B±驱动底噪 | **PASS** |  |
| 预测器形态（仍是 host probs TopKArgmax） | kind=TopKArgmaxPredictor, params=0, probs_d2h/tok=None | 需替换为 21M MLP sidecar/更强可验证模型并去逐层 submitHostProbs | **WARN** |  |

boundary 拆分（每 decode token，中位）：

| boundary | syncs/token |
|---|---:|
| expert_demand_load | 99.267 |
| expert_broker_batch_poll | 0.000 |
| expert_evict_slot_reuse | 0.000 |
| other | 0.000 |
| slotmap_assign_sync | 0.000 |

**WARN 项（不阻断，需人工确认）：**
- P1 逐层同步/host-probs 边界清单: 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync）
- P2 其余宿主同步清单（expert 子系统 / MTP adapter teardown 等）: 14 处 active（ASYNC-007 engine/expert_slot_pool.cpp:132; ASYNC-007 engine/expert_slot_pool.cpp:145; ASYNC-007 engine/expert_slot_pool.cpp:422; ASYNC-007 engine/expert_slot_pool.cpp:463; ASYNC-007 engine/expert_slot_pool.cpp:493; ASYNC-007 engine/expert_slot_pool.cpp:520）
- demand miss/token（预测器质量目标，非阻塞）: 99.27/token（count=1489）
- 阻塞式 demand load 计数（含 warmup）: 1489
- 预测器形态（仍是 host probs TopKArgmax）: kind=TopKArgmaxPredictor, params=0, probs_d2h/tok=None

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