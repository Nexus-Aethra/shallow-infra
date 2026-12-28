# Shallow Infra W5/W6 GPU 性能剖析报告（perf_metrics.py 生成）

- **host**: wpp-To-be-filled-by-O-E-M
- **commit**: e9a3c5c1473a852b6b750385436b44b76bb4a62e
- **dirty_files**: 5
- **model**: /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL
- **spec**: /home/wpp/si-wt/gpu-audit/configs/qwen4-35b-a3b.json
- **prompt_ids**: 760,6511,314,9338,369
- **mode**: mtp-sweep
- **mtp_d**: 0
- **mtp_sweep**: 1,2,3,4
- **capacity_gate**: 0
- **lock**: /home/wpp/si-wt/.gpu_test.lock
- 生成时间: 2026-12-28T11:23:54.156676+08:00

## 1. 摘要（canonical 16-token，多轮中位数）

本套件无 `canonical_t16` 组（例如纯 `--mtp-sweep` 套件）；请见 §2 分组明细与 §6 MTP D sweep。

## 2. 分组明细（含 sweep / once）

| group | reps | fwd/run | decode ms med/p95 | TPS | host_syncs/fwd | H2D/fwd | D2H/fwd | dem loads/fwd | evict/fwd | dem hit |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| mtp_d1_t16 | 1 | 25 | 385.1/462.6 | 2.60 | 2143.9 | 396.5 MiB | 73.6 MiB | 60.5 | 0.5 | 81.1% |
| mtp_d2_t16 | 1 | 28 | 376.7/489.8 | 2.65 | 2134.7 | 357.8 MiB | 73.6 MiB | 53.6 | 0.5 | 83.2% |
| mtp_d3_t16 | 1 | 30 | 369.2/468.2 | 2.71 | 2130.4 | 337.6 MiB | 73.9 MiB | 50.0 | 0.7 | 84.4% |
| mtp_d4_t16 | 1 | 29 | 369.1/466.7 | 2.71 | 2141.5 | 348.9 MiB | 74.0 MiB | 51.8 | 0.7 | 83.8% |

## 3. canonical 每轮原始值

本套件无 canonical 组。

## 4. VRAM 池分桶（canonical 首轮，容量口径）

本套件无 canonical 组，无池分桶。

## 5. 回归门（vs 参考基线，旧 w6 DEFAULT_THRESHOLDS）

本套件未传 `--check`，未运行旧 w6 门；旧门阈值保持冻结，见容量门 §7 与 `gate_old_w6.*`。

## 6. MTP 投机解码 D sweep（--mtp D）

| D | groups | rounds | proposed | accepted | rate | mtp_ms | target_ms | wall_ms | gen tok/s | COW pages/begins/rollbacks | events cleanup | ids 一致 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:--:|
| 1 | mtp_d1_t16 | 10 | 10 | 7 | 70.0% | 3488.9 | 10752.1 | 14875.5 | 1.08 | 100/100/30 | 140 | yes |
| 2 | mtp_d2_t16 | 8 | 16 | 10 | 62.5% | 2923.5 | 11760.4 | 15628.9 | 1.02 | 140/150/50 | 140 | yes |
| 3 | mtp_d3_t16 | 8 | 24 | 10 | 41.7% | 5059.9 | 12503.3 | 18616.1 | 0.86 | 160/170/70 | 140 | yes |
| 4 | mtp_d4_t16 | 7 | 28 | 11 | 39.3% | 4482.6 | 12007.4 | 17609.1 | 0.91 | 160/170/60 | 140 | yes |

> 注：MTP `wall_ms` 仅覆盖 `generate_greedy_mtp`（不含模型加载）；target_ms 为权威 trunk 校验/提交，mtp_ms 为 blk.40 draft 前向。投机解码目标权威，正常情况下各 D 的生成 ids 应与非 MTP greedy 完全一致。

## 7. 容量感知门（capacity gate，102 槽容量口径）

本套件未传 `--capacity-check`（纯 MTP sweep 或旧套件）；容量门结论见 `gate_capacity.{json,md}` 与 W10 报告。

## 8. 复现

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
```

> 所有 GPU 运行经 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；脚本只运行本 worktree 构建的二进制，不触碰其他 worktree。