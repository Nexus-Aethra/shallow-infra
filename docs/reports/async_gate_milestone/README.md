# W9-B 阶段 3 异步门里程碑（2026-12-28，A2 demand 异步化 + async/v1 埋点）

本目录归档 D 线 `shallow-infra-async/v1` 门在 W9-B 工作树 `gpu/w4-expert`（基点 a7c2f36）上的首次完整自测产物。**门总体结论 FAIL（parser 退出码 2）符合里程碑预期**：A2 只拆除 demand 阻塞链的运行时部分；静态 P0×3 与 eviction 宿主排空是阶段 3 后续提交的清除对象。

## 产物

| 文件 | 内容 |
|---|---|
| `static_scan_20261228.{json,md}` | D 静态检查器 `check_async_blocking.py` 对本工作树的只读扫描：active=69 = **P0×3 / P1×52 / P2×14** |
| `gate_a2_default_off.{json,md}` | `SI_W5_EXPERT_ASYNC_DEMAND` 默认关（a2_def_r1，1 run，canonical_t16 组） |
| `gate_a2_async_on.{json,md}` | flag 开启（a2_async_r1/r2 双轮中位数，canonical_t16 组） |
| `a2_validate_batch2.log` | 5 run 验证批原始日志（def / async r1,r2 / dedup / w909，全 rc=0） |

run 原始产物（stats.json/stdout/stderr/manifest/vram_samples）在 `../w9_b_runs/a2_*/`，按仓库约定不入库（只提交本目录报告产物与 `W9B_campaign_summary.md`）。

## 复现

```bash
# 1) 静态扫描（只读，退出码恒 0，看 verdict）
python3 /home/wpp/si-wt/gpu-audit/engine/tests/perf/check_async_blocking.py \
  --repo /home/wpp/si-wt/w4-expert \
  --json-out /tmp/static.json --md-out /tmp/static.md

# 2) GPU 验证批（flock 串行；脚本内 5 run，约 1 分钟，需 GPU 空闲）
bash engine/tests/perf/a2_validate.sh   # 日志 /tmp/a2_validate*.log

# 3) parser 门：注意 run 目录/label 必须归一化到 canonical_t16 组
#    （normalize_group 去掉末尾 _rN；run_async_check 只评估 canonical_t16/canonical）
mkdir -p /tmp/gate/canonical_t16_r1 && ln -s <run_dir>/* /tmp/gate/canonical_t16_r1/
# manifest.json 的 label 改为 canonical_t16_r1（或目录名与 manifest label 一致）
python3 /home/wpp/si-wt/gpu-audit/engine/tests/perf/perf_metrics.py /tmp/gate \
  --async-check /home/wpp/si-wt/gpu-audit/engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \
  --async-static-json /tmp/static.json \
  --expected-ids "11751,13,561,6511,314,9338,369,524,6924,13,14833,11,279,6511,314,9338" \
  --expected-text "Paris. The capital of France is not London" \
  --async-vram-limit-gib 14 \
  --out-json gate.json --out-md gate.md ; echo "parser rc=$?  # FAIL=2"
```

## 关键结论（async on，双轮一致）

**PASS（A2 目标达成）**

- 稳态 demand 宿主等待：`steady_state_count=0`、`steady_state_wait_ms=0`、`blocking_loads=0`、`async_loads=1489`、`async_finalized=1489`；`wait_ms_total=0`、`wait_ms_max=0`（三阶段收尾顺序修复后；首版"先 release 后 poll"导致 lease 卡 Loading、activate throw rc=134）。
- `expert_demand_load` 阻塞类 sync=0；`host_syncs` 42589→**38122，恰降 4467 = 3×1489**（legacy demand 三矩阵 eventSync）。
- ids 16 token 与期望文本逐字一致（stdout sha16 `264a18a0c0e4c3ef`，双轮 same）；cleanup `events_live=140` 与基线一致，无 lease/事件泄漏；VRAM 退出后回 90,603,520 B。
- TPS 2.424 vs a7c2 参考 2.500（-3.0%，门限 -10%，无绝对地板）；H2D 366.83 MiB/token vs ref 641.71（粗上界，-42.8%）；prefetch yield=0.2341 与基线持平（阶段 3 预测器改进项）。

**FAIL / WARN（阶段 3 剩余，非 A2 回归）**

- 静态 P0×3：`expert_slot_pool.cpp:391`（legacy issue demand 三矩阵 eventSync+poll）、`expert_cache.cpp:175`（evictSlot lambda）、`expert_cache.cpp:244`（planLayer pin-drain）。checker 不识别运行时 gate，默认关旧路径仍在；阶段 3 删除旧同步路径/改造 evict 后清零。
- 运行时阻塞合计 1.158/token（22/19 tok）**全部来自 eviction**：`host_drained_count=22`（11 evict ×2 poll 调用；eventSync=0，marker 已 ready），`host_drain_wait_ms≈11.0`。阶段 3 改 EVICTING 代际延迟回收 + copy marker wait。
- `expert_broker_batch_poll=518`（27.3/token，软限 ≤2/token WARN）：`endStep()` 当前由 A 独占的 `qwen4_moe.cpp:182` **每层**调用；需 A 在 token fence 后增加 `drainDemandLoads(-1)` 边界钩子（契约 §6）。poll 本身非阻塞。
- P1×52（全部在 A 独占 `qwen4_*.cpp`，ASYNC-003/004）、P2×14（B 侧其余 eventSync/poll 站点，含新埋点自身与 completeSlot 旧顺序）；预测器仍为 `TopKArgmaxPredictor`（params=0，WARN，阶段 3 换 21.04M MLP sidecar）；`events_live_slope` 与物理 VRAM 峰值需 cap_n* 1Hz 探针套件（本批只有 before/after 采样）。
- 分母口径：parser 启发式 `decode_n=19`（20 条 token 行，首 forward 计 prefill），D 基线约定 15 decode token（5 prefill+15 decode）；A 相位信号（setPrefillMode）接通后输出分口径字段。count 类判定不受影响。

## 默认关连续性

`gate_a2_default_off` 与阶段 2 冻结基线逐项一致：host_syncs=42589、demand 1489/4911、prefetch 472/2016、yield 0.234127、evict=11、H2D=7,308,361,728 B、cleanup events_live=140、stdout sha16 `264a18a0c0e4c3ef`。
