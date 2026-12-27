# W5/W6 GPU 性能回归与剖析工具（gpu-audit 独立审计线）

本目录是 `gpu/gpu-audit` worktree 的**只读审计附属工具**：只新增脚本与报告，
不修改 `engine/*.cpp` 主实现。目标是在 16GB MI50（gfx906）上可重复地采集
dae0f85（W5 引擎运行时 + GPU 链接入 Qwen4 + qwen4 拆分）的性能基线与回归信号。

## 文件

- `run_perf.sh` — 编排器：flock 串行 → 环境/显存预检 → 固定 greedy prompt
  多轮运行（canonical 16-token ×N + TPS sweep + prefill-only）→ 进程/显存卫生
  检查 → 调用解析器 → 产出 `metrics.json` / `report.md`。
- `perf_metrics.py` — 纯标准库解析器：解析 `stats.json`（runtime.gpu / memory /
  predictor / expert_cache / gpu_chain / qsa / cleanup）与 stderr 逐 token
  `forward_ms` 行，计算 TPS breakdown、每 forward 归一化的 host_syncs、H2D/D2H
  字节、专家命中率/加载/驱逐、predictor 反馈状态、lease/event 残留，并可按
  阈值做回归门（`--check`，退出码 2 = 回归失败）。
- `baselines/` — 参考基线 JSON/报告（首次基线运行后由 `--save-baseline` 写入）。

## 快速开始

```bash
cd /home/wpp/si-wt/gpu-audit

# 快速冒烟：1 轮 16-token，不做 sweep（约 1 分钟，含模型加载）
bash engine/tests/perf/run_perf.sh --quick

# 完整基线：3 轮 canonical + sweep(1/8/16/32) + prefill-only
bash engine/tests/perf/run_perf.sh --full --save-baseline

# 对照历史 W6 审计日志（不需要 GPU、不拿锁）
bash engine/tests/perf/run_perf.sh --legacy-w6 \
  /home/wpp/si-wt/reviews/logs/W6_FINAL_20261227_2345
```

所有 GPU 运行都经 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；若外层已用
flock 包裹，需导出 `PERF_LOCK_HELD=1` 避免重复加锁。

## 固定负载（保证可复现）

- 模型：`/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`（Q4_K_XL，2 分片）
- Spec：`configs/qwen4-35b-a3b.json`（经 `SI_W5_SPEC` 显式指定，避免候选目录歧义）
- Prompt ids：`760,6511,314,9338,369`（"The capital of France is"，5 token）
- `--temp 0` greedy；`--max-tokens 16`；`--gpu --verbose --stats-out`
- 期望生成 ids（dae0f85 基线）：
  `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`
- 环境变量 `SI_W5_POSITIONS` 不设置时用引擎默认 64；长上下文测试需显式调大
  （如 `SI_W5_POSITIONS=4096`），并同步评估 KV 池页数与显存预算。

## 采集指标口径

| 类别 | 来源 | 口径说明 |
|---|---|---|
| TPS breakdown | stderr `[engine] token=.. pos=.. forward_ms=..` | `pos < prompt_n` 为 prefill，其余 decode；decode TPS = 1000/中位 forward_ms（每 forward 1 token） |
| host_syncs | `runtime.gpu.host_syncs` | 进程累计；同时给每 forward 归一化值，避免 token 数差异 |
| H2D/D2H | `runtime.gpu.h2d_bytes/d2h_bytes` | 累计字节 + 每 forward；expert 专项 H2D 见 `expert_cache.h2d_bytes` |
| 专家命中率 | `expert_cache.demand_hits/loads`、`prefetch_hits/loads` | demand_hit_rate = hits/(hits+loads)；prefetch 同理 |
| 专家驱逐/槽位 | `evictions`、`slot_map_uploads`、`assignment_uploads`、`slots_per_layer` | 驱逐与 assignment 上传是槽位抖动/事件泄漏的代理信号 |
| Predictor | `runtime.predictor.*` | dae0f85 反馈未接线时 `compared=0`，报告标注 "not wired"，**不得**解释为 0% 命中 |
| QSA | 顶层 `qsa` | dae0f85 设备端统计未 D2H，queries=0 不代表未执行；w5 修复后才有真实计数 |
| VRAM/lease | `runtime.memory`（规划/峰值）+ `cleanup.*`（销毁后残留） | 重点看 cleanup 的 `live_leases`、`events_live`、`device_bytes_live` 是否回落到基线 |
| 正确性 | stderr `generated ids:` + stdout sha256 | 多轮必须完全一致；与参考基线不一致直接 FAIL |

## 回归门阈值（`perf_metrics.py --check`，可在脚本 `DEFAULT_THRESHOLDS` 调整）

decode 中位时延 +15%、每 forward host_syncs/H2D/D2H +10%、每 forward
demand_loads/evictions +15%、VRAM 峰值 +5%、cleanup 残留 event/lease +10%；
生成 ids 不一致为硬失败。阈值用于发现回归，不替代人工剖析。

## 卫生与安全

- 脚本只运行本 worktree 的 `build/shallow-infra-engine` 与
  `plugins/.../build/.../libshallow_infra_hip_gfx906.so`，不修改 `engine/*.cpp`。
- 不启动 llama-server（用户在意 MI50 寿命）；不 kill 其他 agent 的进程，
  仅记录残留 PID 与 VRAM 差值（>256 MiB 告警，退出码 3）。
- 每次运行前后记录 `rocm-smi --showmeminfo vram` 与 `--showpids` 快照。
