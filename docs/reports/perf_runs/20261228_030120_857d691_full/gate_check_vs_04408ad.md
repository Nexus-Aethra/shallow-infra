# Shallow Infra W5/W6 GPU 性能剖析报告（perf_metrics.py 生成）

- 生成时间: 2026-12-28T03:06:13.910271+08:00

## 1. 摘要（canonical 16-token，多轮中位数）

| 指标 | 值 |
|---|---:|
| decode 单 token 时延中位 (ms) | 399.3 |
| decode TPS (1000/中位时延) | 2.504 |
| decode p95 (ms) | 526.4 |
| prefill 中位 (ms/forward) | 574.5 |
| wall total (ms, 含加载) | 10371.3 |
| 非 forward 开销 (ms, 加载/初始化) | 1231.7 |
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
| canonical_t16 | 3 | 20 | 399.3/526.4 | 2.50 | 2129.4 | 481.3 MiB | 72.5 MiB | 74.5 | 0.6 | 76.7% |
| once_prefill | 1 | 5 | n/a/n/a | n/a | 2556.2 | 1.195 GiB | 72.5 MiB | 191.6 | n/a | 40.1% |
| sweep_n1 | 1 | 5 | n/a/n/a | n/a | 2556.2 | 1.195 GiB | 72.5 MiB | 191.6 | n/a | 40.1% |
| sweep_n32 | 1 | 36 | 419.7/571.3 | 2.38 | 2060.4 | 345.8 MiB | 72.5 MiB | 55.2 | 22.1 | 82.8% |
| sweep_n8 | 1 | 12 | 414.1/508.6 | 2.41 | 2239.1 | 669.9 MiB | 72.5 MiB | 105.4 | n/a | 67.1% |

## 3. canonical 每轮原始值

| run | wall ms | fwd | dec med ms | host_syncs | H2D | D2H | dem loads | evict | events live | live leases cleanup | ids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| canonical_t16_r1 | 10371.3 | 20 | 402.8 | 42589 | 9.400 GiB | 1.417 GiB | 1489 | 11 | 140 | 11077 | 11751 13 561 6511 314 9338 369 524… |
| canonical_t16_r2 | 10241.8 | 20 | 399.3 | 42589 | 9.400 GiB | 1.417 GiB | 1489 | 11 | 140 | 11077 | 11751 13 561 6511 314 9338 369 524… |
| canonical_t16_r3 | 10379.9 | 20 | 396.5 | 42589 | 9.400 GiB | 1.417 GiB | 1489 | 11 | 140 | 11077 | 11751 13 561 6511 314 9338 369 524… |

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

## 5. 回归门（vs 参考基线）

| 指标 | 参考 | 当前中位 | 变化 | 阈值 | 判定 |
|---|---:|---:|---:|---:|:--:|
| decode 时延 | 433.7 | 399.3 | -7.9% | ≤ +15% | PASS |
| 每 forward host_syncs | 2396 | 2129 | -11.1% | ≤ +10% | PASS |
| 每 forward H2D 字节 | 5e+08 | 5.047e+08 | +0.9% | ≤ +10% | PASS |
| 每 forward D2H 字节 | 7.606e+07 | 7.606e+07 | +0.0% | ≤ +10% | PASS |
| 每 forward 专家 demand load | 158.1 | 74.45 | -52.9% | ≤ +15% | PASS |
| 每 forward 专家驱逐 | 140.9 | 0.55 | -99.6% | ≤ +15% | PASS |
| VRAM 峰值 | 3.848e+09 | 9.798e+09 | +154.6% | ≤ +5% | FAIL |
| cleanup 残留 event | 1700 | 140 | -91.8% | ≤ +10% | PASS |
| cleanup 残留 lease | 2515 | 1.108e+04 | +340.4% | ≤ +10% | FAIL |

**总体结论: FAIL**

## 6. 复现

```bash
cd /home/wpp/si-wt/gpu-audit
bash engine/tests/perf/run_perf.sh --full   # 全量（3 轮 + sweep + once），flock 串行
bash engine/tests/perf/run_perf.sh --quick   # 快速单轮冒烟
```

> 所有 GPU 运行经 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；脚本只运行本 worktree 构建的二进制，不触碰其他 worktree。