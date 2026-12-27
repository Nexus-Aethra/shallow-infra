# Shallow Infra W5/W6 GPU 性能剖析报告（perf_metrics.py 生成）

- **host**: wpp-To-be-filled-by-O-E-M
- **commit**: 34df6105e54147ee63bd6b39a9958c789a0a153c
- **dirty_files**: 4
- **model**: /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL
- **spec**: /home/wpp/si-wt/gpu-audit/configs/qwen4-35b-a3b.json
- **prompt_ids**: 760,6511,314,9338,369
- **mode**: full
- **lock**: /home/wpp/si-wt/.gpu_test.lock
- 生成时间: 2026-12-28T02:16:03.721049+08:00

## 1. 摘要（canonical 16-token，多轮中位数）

| 指标 | 值 |
|---|---:|
| decode 单 token 时延中位 (ms) | 433.7 |
| decode TPS (1000/中位时延) | 2.306 |
| decode p95 (ms) | 521.7 |
| prefill 中位 (ms/forward) | 487.4 |
| wall total (ms, 含加载) | 10447.5 |
| 非 forward 开销 (ms, 加载/初始化) | 1270.7 |
| host_syncs 总计 / 每 forward | 47917 / 2395.8 |
| H2D 字节 / 每 forward | 9.313 GiB / 476.8 MiB |
| D2H 字节 / 每 forward | 1.417 GiB / 72.5 MiB |
| copy_ops / compute_ops | 43522 / 13119 |
| 专家 demand 命中率 | 50.6% |
| 专家 prefetch 命中率 | 91.7% |
| 专家 demand_loads / evictions | 3162 / 2819 |
| 专家 H2D 字节 | 6.719 GiB |
| Predictor 反馈命中率 | 57.1% |
| events_live (stats / cleanup) | 2282 / 1700 |
| live_leases (stats / cleanup) | 3275 / 2515 |
| VRAM pool_total / peak | 9.330 GiB / 3.584 GiB |
| generated ids 跨轮一致 | True |

## 2. 分组明细（含 sweep / once）

| group | reps | fwd/run | decode ms med/p95 | TPS | host_syncs/fwd | H2D/fwd | D2H/fwd | dem loads/fwd | evict/fwd | dem hit |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| canonical_t16 | 3 | 20 | 433.7/521.7 | 2.31 | 2395.8 | 476.8 MiB | 72.5 MiB | 158.1 | 140.9 | 50.6% |
| once_prefill | 1 | 5 | n/a/n/a | n/a | 2610.2 | 978.6 MiB | 72.5 MiB | 207.2 | 111.6 | 35.2% |
| sweep_n1 | 1 | 5 | n/a/n/a | n/a | 2610.2 | 978.6 MiB | 72.5 MiB | 207.2 | 111.6 | 35.2% |
| sweep_n32 | 1 | 36 | 435.7/488.1 | 2.30 | 2377.5 | 410.8 MiB | 72.5 MiB | 156.2 | 148.9 | 51.2% |
| sweep_n8 | 1 | 12 | 416.9/458.5 | 2.40 | 2430.1 | 579.2 MiB | 72.5 MiB | 164.0 | 129.8 | 48.8% |

## 3. canonical 每轮原始值

| run | wall ms | fwd | dec med ms | host_syncs | H2D | D2H | dem loads | evict | events live | live leases cleanup | ids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| canonical_t16_r1 | 10184.0 | 20 | 426.8 | 47917 | 9.313 GiB | 1.417 GiB | 3162 | 2819 | 1700 | 2515 | 11751 13 561 6511 314 9338 369 524… |
| canonical_t16_r2 | 10447.5 | 20 | 433.7 | 47917 | 9.313 GiB | 1.417 GiB | 3162 | 2819 | 1700 | 2515 | 11751 13 561 6511 314 9338 369 524… |
| canonical_t16_r3 | 11098.1 | 20 | 467.5 | 47917 | 9.313 GiB | 1.417 GiB | 3162 | 2819 | 1700 | 2515 | 11751 13 561 6511 314 9338 369 524… |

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