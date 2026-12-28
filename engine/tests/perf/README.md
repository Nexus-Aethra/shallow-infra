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

## 旧 w6 性能门（`--check`，阈值冻结，禁止偷改）

`perf_metrics.py --check <suite_or_baseline>` 使用 `DEFAULT_THRESHOLDS`：
decode 中位时延 +15%、每 forward host_syncs/H2D/D2H +10%、每 forward
demand_loads/evictions +15%、VRAM 峰值 +5%、cleanup 残留 event/lease +10%；
生成 ids 不一致为硬失败。阈值用于发现回归，不替代人工剖析。

注意：`baselines/04408ad_fresh_metrics.json` 是 102 槽容量扩张前的旧口径，
对它跑 `--check` 时 memory_peak/live_leases_cleanup 两项预期 FAIL（容量口径
错配，非泄漏，W9 报告已说明），其余性能项应 PASS。旧门与新容量门分别出
结论，不得互相替代或修改旧阈值掩盖差异。

## 容量感知门（`--capacity-check`，2026-12-28 新增，基线 a7c2f36）

`perf_metrics.py --capacity-check <suite> \
  --vram-probe-json <vram_summary.json> --expected-ids "..."` 输出
`gate_capacity.{json,md}`，检查：

1. **物理 VRAM 峰值**：`vram_peak_probe.sh` 1Hz 采样的
   `vram_peak_bytes ≤ 14 GiB`（默认 `CAP_VRAM_LIMIT_GIB=14`，可
   `--vram-limit-gib` 覆盖）；套件后 VRAM 回落到空闲基线 ±256 MiB
   （`--vram-delta-bytes`）。
2. **cleanup events 斜率≈0**：`cap_n1/8/20/32/36` 五个 N 点的
   `cleanup.gpu.events_live` 必须恒定（区间极差 ≤2、线性斜率
   ≤0.1/tok；高 N 段 ≤2/tok）。W7-03 后基线为 140（池化事件基线），
   随 N 线性增长即 event/fence 泄漏回归。
3. **cleanup lease 容量账**：逐池 `live_leases ≤ slots_per_layer(=102)`、
   cleanup≤stats（归还口径）、`used_bytes ≤ capacity_bytes`、总 lease
   ≤ 结构性硬顶（120 个 `w4_expert_*` 池×102 + 非专家池固定余量）；
   末两个 N 点（n32→n36）斜率在**专家槽位双端点饱和**（≥98%/≥95%
   硬顶）后仍 >2/tok 且外推 N=64 越顶判 FAIL；填充期（未饱和）正斜率
   仅 WARN，不判泄漏。
4. **canonical 性能不回归**（相对 `baselines/a7c2f36_fresh_metrics.json`，
   容差宽于旧门：decode +10%、host_syncs/H2D/D2H +5%、demand loads +15%、
   evictions +20%，仅 WARN 级，最终以人工复核为准）。
5. **正确性**：canonical 三轮 ids/text sha256 一致且等于 `--expected-ids`
   （默认固定 16 token 期望序列）。

编排器 `run_perf.sh --capacity-gate` = 3 canonical + `cap_n1/8/20/32/36`
（sweep 标签固定为 `cap_nN`，跳过与 max-tokens 相同的 n16）+ once +
n36 物理 VRAM 探针；结束自动产出 `gate_old_w6.{json,md,exit}` 与
`gate_capacity.{json,md,exit}`，任一门 FAIL 时套件退出码非 0（引擎失败
另计 `suite.exit`）。

## 阶段 3 异步门（`--async-gate`，2026-12-28 新增，基线 a7c2f36）

背景：2.5 TPS 是**假异步/宿主阻塞链**（`issueExpertLoad(demand=true)` 内
`eventSync+broker.poll`、`evictSlot` 宿主排空、逐层 D2H/compute sync、host probs
TopK 预测器）所致，**不是 MI50 硬件上限**；本门只验证"宿主阻塞链已拆除"，
**不设绝对 TPS 地板**（TPS 仅对 a7c2 before 基线做 >10% 回落 FAIL）。

- 静态检查器 `check_async_blocking.py`（纯标准库、只读、无需 GPU）：
  - `ASYNC-001` P0 demand 阻塞：`issueExpertLoad` demand 分支（expert_slot_pool.cpp）
    与 `planLayer` demand-pin Loading 排空（expert_cache.cpp，第二个 demand 阻塞点）；
  - `ASYNC-002` P0 `evictSlot` lambda 内 `eventSync/poll` 宿主排空；
  - `ASYNC-003` P1 五个逐层模块（qwen4_moe/hc/gdn/qsa/ple）的 sync 调用点清单；
  - `ASYNC-004` P1 `submitHostProbs` 热路径调用与 `TopKArgmaxPredictor` 实例化；
  - `ASYNC-005` P2 `qwen4_moe.cpp` 逐层 `cache->poll`；
  - `ASYNC-006` P2 绕过封装的直连 HIP/CUDA 同步；
  - `ASYNC-007` P2 expert 子系统其余 `eventSync/poll`（waitForCompute 回退、
    slot-map/assignment 上传排空、poll API），需逐点确认是否在 decode 热路径。
  - 支持 `--allowlist`（按 rule+file+line/symbol 匹配，须含 reason/owner/expires；
    命中项保留证据并在报告中单列，不静默消失）。检查器即使 verdict=BLOCKED 也
    退出 0，由 parser 门判定 FAIL。
- 运行时契约：stats.json 顶层 `async`（回退 `runtime.async` /
  `runtime.gpu.async`，schema `shallow-infra-async/v1`），字段见
  `docs/reports/STAGE3_PERF_GATE_PLAN.md` §3。候选未上报时相关行判 WARN/UNKNOWN，
  **绝不假 PASS**。
- 门函数 `run_async_check`（`ASYNC_DEFAULTS`）输出
  `gate_async.{json,md,exit}`：静态 P0、decode 阻塞类 syncs/token（硬 ≤1，
  仅 `logits_sample` 允许；broker 批量 poll 单列软限 ≤2/token）、稳态
  demand_miss 等待（count=0、≤1ms/token）、eviction host_drained=0、H2D/token
  对同口径 ref +15% WARN、prefetch yield/hits/loads/dropped、events slope、
  lease（复用容量门）、TPS 回归、ids/text 精确对拍、VRAM、预测器形态。
- 冻结基线：`baselines/a7c2f36_stage3_async_baseline.json`（before 粗口径上界，
  全量计数器/15 decode token，含 prefill）与
  `baselines/a7c2f36_async_static.json`（a7c2 树静态扫描冻结版：
  3 P0 / 52 P1 / 8 P2，63 findings）。
- 用法：

```bash
# 容量门 + 异步门同套件（flock 串行；旧 w6 门仍独立出结论）
bash engine/tests/perf/run_perf.sh --capacity-gate --async-gate \
  --async-baseline engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \
  --expected-ids "11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338"
# 只跑静态扫描（不占 GPU）
python3 engine/tests/perf/check_async_blocking.py --repo /home/wpp/si-wt/gpu-audit \
  --json-out /tmp/async_static.json --md-out /tmp/async_static.md
```

旧 w6 门（`DEFAULT_THRESHOLDS`）、容量门（`CAPACITY_DEFAULTS`）、异步门
（`ASYNC_DEFAULTS`）**三者分开报告，阈值互不修改**；`run_perf.sh` 仅在
`--capacity-gate` 模式下让套件 rc 跟随容量门（隔离旧 w6 的预期 FAIL），
异步门 FAIL 在任何模式下都使套件 rc=2。

## MTP 投机解码（`--mtp` / `--mtp-sweep`，2026-12-28 新增）

- `run_perf.sh --mtp [D]`：单轮 MTP，透传引擎 `--mtp [D]`（裸 `--mtp`
  等同 D=1）与 `--mtp-stats-out stats.json`；`--mtp-sweep 1,2,3,4`
  依次跑 D=1..4（标签 `mtp_dN_t16`，自动关闭 once 模式；可与
  `--capacity-gate` 同一次持锁串行执行）。
- 解析器读取 stats.json 的 `mtp` 块（`rounds/drafts_proposed/
  drafts_accepted/acceptance_rate/mtp_forwards/target_forwards/
  mtp_ms/target_ms/total_ms/final_pos`）与 `mtp.ids`，并兼容 stderr
  `[mtp] stats` / `[mtp] ids:` 兜底；COW 计数取 `page_cache`
  （`cow_pages/tentative_begins/tentative_rollbacks`）。
- 注意：MTP 分支不输出 `[engine] token=... forward_ms=` 行，因此 MTP
  运行的 decode 时延以 `mtp_ms/target_ms/wall_ms` 与
  `wall_ms_per_generated_token` 为准，不参与旧 decode 中位门。
- 报告 §6 按 D 分组汇总（`mtp_groups`），并给出 target-only 与
  MTP wall 对比；MTP 正确性以 ids 与非 MTP greedy 一致为准（引擎
  MTP smoke 已验证 D=1 16-token 一致，D=2..4 待 C 线特性分支实测）。

## 卫生与安全

- 脚本只运行本 worktree 的 `build/shallow-infra-engine` 与
  `plugins/.../build/.../libshallow_infra_hip_gfx906.so`，不修改 `engine/*.cpp`。
- 不启动 llama-server（用户在意 MI50 寿命）；不 kill 其他 agent 的进程，
  仅记录残留 PID 与 VRAM 差值（>256 MiB 告警，退出码 3）。
- 每次运行前后记录 `rocm-smi --showmeminfo vram` 与 `--showpids` 快照。
