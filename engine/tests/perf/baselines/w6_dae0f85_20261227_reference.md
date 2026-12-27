# Shallow Infra W5/W6 GPU 性能剖析报告（perf_metrics.py 生成）

- 生成时间: 2026-12-28T01:21:57.743934+08:00

## 1. 摘要（canonical 16-token，多轮中位数）

| 指标 | 值 |
|---|---:|
| decode 单 token 时延中位 (ms) | 466.7 |
| decode TPS (1000/中位时延) | 2.143 |
| decode p95 (ms) | 555.1 |
| prefill 中位 (ms/forward) | 461.9 |
| wall total (ms, 含加载) | 10769.4 |
| 非 forward 开销 (ms, 加载/初始化) | 1323.9 |
| host_syncs 总计 / 每 forward | 46718 / 2335.9 |
| H2D 字节 / 每 forward | 8.289 GiB / 424.4 MiB |
| D2H 字节 / 每 forward | 1.417 GiB / 72.5 MiB |
| copy_ops / compute_ops | 41741 / 12592 |
| 专家 demand 命中率 | 54.2% |
| 专家 prefetch 命中率 | 100.0% |
| 专家 demand_loads / evictions | 2932 / 2292 |
| 专家 H2D 字节 | 5.696 GiB |
| Predictor 反馈命中率 | 未接线(compared=0) |
| events_live (stats / cleanup) | 1700 / 1700 |
| live_leases (stats / cleanup) | 3275 / 2515 |
| VRAM pool_total / peak | 9.330 GiB / 3.584 GiB |
| generated ids 跨轮一致 | True |

## 2. 分组明细（含 sweep / once）

| group | reps | fwd/run | decode ms med/p95 | TPS | host_syncs/fwd | H2D/fwd | D2H/fwd | dem loads/fwd | evict/fwd | dem hit |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| canonical_t16 | 1 | 20 | 466.7/555.1 | 2.14 | 2335.9 | 424.4 MiB | 72.5 MiB | 146.6 | 114.6 | 54.2% |

## 3. canonical 每轮原始值

| run | wall ms | fwd | dec med ms | host_syncs | H2D | D2H | dem loads | evict | events live | live leases cleanup | ids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| W6_FINAL_20261227_2345 | 10769.4 | 20 | 466.7 | 46718 | 8.289 GiB | 1.417 GiB | 2932 | 2292 | 1700 | 2515 | 11751 13 561 6511 314 9338 369 524… |

## 4. VRAM 池分桶（canonical 首轮，容量口径）

| 桶 | 池数 | 容量 | 存活 lease |
|---|---:|---:|---:|
| compat_scratch | 1 | 5.663 GiB | 699 |
| static_weights | 1 | 2.122 GiB | 413 |
| expert | 120 | 1.245 GiB | 1920 |
| workspace | 1 | 128.0 MiB | 0 |
| tentative | 1 | 79.1 MiB | 0 |
| gdn | 30 | 62.8 MiB | 30 |
| upload_staging | 1 | 32.0 MiB | 0 |
| kv | 10 | 5.0 MiB | 20 |
| control | 1 | 504.5 KiB | 180 |
| ple | 1 | 288.0 KiB | 1 |
| indexer | 11 | 110.0 KiB | 11 |
| mtp | 1 | 64.0 KiB | 1 |

## 6. 复现

```bash
cd /home/wpp/si-wt/gpu-audit
bash engine/tests/perf/run_perf.sh --full   # 全量（3 轮 + sweep + once），flock 串行
bash engine/tests/perf/run_perf.sh --quick   # 快速单轮冒烟
```

> 所有 GPU 运行经 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；脚本只运行本 worktree 构建的二进制，不触碰其他 worktree。