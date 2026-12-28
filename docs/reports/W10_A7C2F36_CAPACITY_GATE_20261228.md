# W10 `a7c2f36` 容量感知门基线 + MTP D sweep 独立审核报告（阶段 2，D 线）

- 审核线：`gpu/gpu-audit`（独立审核 / 性能回归，**只读，不写主实现**）
- 审核对象：主仓 `/home/wpp/shallow-infra` `main` HEAD **`a7c2f360285a9a3200d52290845e7614f2fe26f6`**（PR #1 merge）；树内容＝`857d691`
- 本线 worktree：`/home/wpp/si-wt/gpu-audit`，分支 `gpu/gpu-audit`
  - harness/基线 checkpoint：**`e9a3c5c`**（MTP 解析 + 容量门 + 双门拆分 + `a7c2f36_fresh_metrics.json` / provenance）
  - 本报告、两套 fresh 套件与渲染打磨随 W10 提交（见文末 git 记录）
- 日期：2026-12-28（UTC+8）
- 硬件/环境：AMD MI50 16GB（gfx906，总量 17,163,091,968 B），ROCm env `/home/wpp/shallow-infra-p0/env.sh`；模型 `Qwen4-35B-A3B-UD-Q4_K_XL`（2 分片 Q4_K_XL）；固定负载 5 prefill + 15 decode = 20 forward，`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu --stats-out`；期望 ids 固定为 `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`，stdout 文本 `" Paris. The capital of France is not London. Therefore, the capital of France"`，sha256 前缀 `264a18a0c0e4c3ef`。
- 串行：全部 GPU 运行经 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock`；本批两套件一次成功（`A_RC=0`、`B_RC=0`）。
- 边界：未修改主仓与 A/B/C 任一 worktree 的源码；未启动 llama-server；未读取 `docs/SSH.md`。

---

## 0. 结论（先读）

1. **harness 升级完成并向后兼容**（`e9a3c5c` + 本提交渲染打磨）：`run_perf.sh` 支持 `--mtp [D]` / `--mtp-sweep 1,2,3,4`（透传引擎 `--mtp`/`--mtp-stats-out`）、`--capacity-gate`（cap_n 斜率序列 + 1Hz 物理 VRAM 探针）、`--probe-n`、`--cap-ns`、`--capacity-check`、`--expected-ids`；`perf_metrics.py` 解析 MTP 块（rounds/proposed/accepted/rate/mtp_ms/target_ms/wall_ms/ids、tentative COW 三计数、events_live）与容量序列。新解析器对已提交的 W9（`20261228_030120_857d691_full`，7 runs）与 `04408ad`（`20261228_021411_04408ad_full`，7 runs）套件重新聚合，**逐组逐键 0 diff**。
2. **`a7c2f36` 容量感知门：PASS（13 行全 PASS，0 warning，`gate_capacity.exit=0`）**。物理 VRAM 峰值 **11.346 GiB ≤ 14 GiB**；cleanup `events_live` 五点恒 **140**（range=0、slope=0.0000/tok，W7-03 修复保持）；lease 随槽位填充有界增长、逐池 ≤102 且 cleanup≤stats 归还口径成立，结构上限 13,224 内实测峰值 12,764@n36；decode/TPS、host_syncs、H2D/D2H、demand/evict、ids sha、VRAM 回基线全部不回归。
3. **旧 w6 性能门：FAIL（`gate_old_w6.exit=2`），但仅为已知的 102 槽容量口径错配，不是性能/泄漏回归**：相对 `04408ad_fresh_metrics.json` 参考，9 行中 7 行 PASS，仅 `memory_peak_bytes +154.6%`（9.80GB vs 3.85GB，池预留口径变化）与 `live_leases_cleanup +340.4%`（11,077 vs 2,515，102 槽×120 专家池容量扩张）两项 FAIL；**旧 `DEFAULT_THRESHOLDS` 一字未改**，两门产物分别落盘、分别给结论，套件最终 `suite.exit=0` 只反映 engine 失败数。
4. **fresh sanity 成立，复用 W9 数据有效**：`a7c2f36` 是 PR #1 纯 merge，`git diff 857d691 a7c2f36` 为 **0 行**（树逐字节相同）；fresh canonical 3 轮的全部关键计数器与 W9 聚合**逐字节复现**（42,589 host_syncs、H2D 10,093,243,208 B、D2H 1,521,224,480 B、demand 4,911/1,489、严格 prefetch 472/2,016、prediction_hits 6,675、evictions 11、memory_peak 9,798,181,836、pool_total 11,660,644,352、leases 11,837/11,077、events 323/140），据此把 W9 聚合副本固化为 `baselines/a7c2f36_fresh_metrics.json`（含 `baseline_provenance` 块），并跑了完整 fresh 套件 A 做 sanity。
5. **MTP D=1..4 sweep（套件 B，a7c2 主树通用 MTP 路径）功能正确、当前负载下无端到端提速**：四轮 rc=0、ids/stdout sha 与非 MTP greedy 完全一致、cleanup events 恒 140；acceptance 随 D 增大由 70.0% 降到 39.3%，target 校验前向数 25→30 且 draft 前向额外 20→35，总 generate wall 14.88–18.62 s，结构性慢于非 MTP 的 20 次前向（前向耗时和 9.00–9.35 s）。这与 W8-01「端到端未提速」方向一致；**C 线 `gpu/mtp-gpu` 的 W8-02/03/04/05 修复尚未审、未合入**，本 sweep 仅作 C 线复审前的同树基线。
6. **卫生**：套件 A 前后及探针后 VRAM delta 均为 **0 B**，无 `shallow-infra-e` 残留、`:8080` 空闲；套件 A 启动时绝对空闲读数 90,603,520 B（较历史空闲基线 88,506,368 B 多 2 MiB），但 `kfd_pids_before.txt` 明确无 KFD PID，判定为驱动/上下文级保留偏移，非本线泄漏；套件 B 结束后 C 线 mtp-gpu 持锁运行其 `run_mtp_gpu_tests.sh`（PID 459661 wrapper / 瞬时引擎 PID 461334），本线未抢锁、未干扰。
7. **本轮无 P0/P1 阻断缺陷**（本轮交付物为 harness + 基线 + 门，未改产品代码）；观察项 W10-O1..O5 见 §8，其中 W10-O1 为 W9 报告 VRAM 单位勘误（已在 W9 报告顶部与 §1 表更正）。

---

## 1. 树同一性与基线复用证据

```text
$ git -C /home/wpp/shallow-infra rev-parse HEAD
a7c2f360285a9a3200d52290845e7614f2fe26f6
$ git -C /home/wpp/shallow-infra log --oneline -3
a7c2f36 Merge pull request #1 ...
857d691 ...
$ git -C /home/wpp/shallow-infra diff --stat 857d691 a7c2f36
（空输出，0 行）
```

- 本 worktree `git diff a7c2f36 HEAD -- engine plugins` 仅含 `engine/tests/perf/` 下本线新增工具与 `docs/reports/` 证据，**无生产源码差异**；`build/shallow-infra-engine`（02:55）与 HIP 插件 `.so`（02:54）即该树产物，无需重建。
- 因此 `baselines/a7c2f36_fresh_metrics.json` 复用 `20261228_030120_857d691_full/metrics.json` 的 canonical 聚合（7 runs：3 canonical + n1/n8/n32 sweep + once），并在 JSON 内写入 `baseline_provenance`（来源套件、树同一性命令、复用理由、sanity 套件回填位置）；旁车 `baselines/a7c2f36_provenance.json` 记录完整证据链。
- 复用不是「只复制不验证」：套件 A 用同一二进制、同一固定负载跑了 3 轮全新 canonical + 5 点容量序列，关键计数器逐字节复现（§3.2），证明复制有效且环境确定性保持。

---

## 2. harness 变更摘要（`e9a3c5c` + W10 渲染打磨）

### 2.1 `engine/tests/perf/run_perf.sh`

- 新增 `--mtp [D]`（裸 `--mtp`＝D1）：向引擎透传 `--mtp [D] --mtp-stats-out <run>/mtp_stats.json`；MTP 运行目录 `mtp_d<D>_t<tokens>/`，stdout/stderr/stats 独立保存。
- 新增 `--mtp-sweep 1,2,3,4`：纯 sweep 模式只跑 D 序列（跳过普通 canonical 与旧 sweep/once，避免白跑）；与 `--capacity-gate` 组合时保留 canonical×3 与 once。
- 新增 `--capacity-gate`：canonical×3 + `cap_n1/8/20/32/36`（`--cap-ns` 可覆盖，便于后续 n40/n44 饱和段验证）+ once + n36 1Hz 物理 VRAM 探针（`vram_peak_probe.sh`，产物复制到套件 `vram_probe/`）。
- 双门编排：`--check` 跑冻结的旧 w6 门（`gate_old_w6.*`），`--capacity-check` 跑容量门（`gate_capacity.*`）；各自写 `.json/.md/.exit`，**旧门 FAIL（exit 2）不污染套件 rc**——capacity 模式最终 `suite.exit` 仅由 engine 失败数与 `gate_capacity.exit` 决定。
- 健壮性：`vram_used_bytes`/`residual_pids` 在 `pipefail+set -e` 下加 `|| true`，防止 grep 空匹配中止；`ENGINE_FAIL` 计数；门未运行时不写误导性的 `null` 门产物（`--extract-gates` 仅在门存在时落盘，`.exit` 同步跳过）。
- 卫生：套件前后、探针前后采 VRAM；结束检查 `shallow-infra-e` 残留与 `:8080`（脚本只做只读检查，不杀进程、不启服务）。

### 2.2 `engine/tests/perf/perf_metrics.py`

- 解析引擎 MTP JSON 块（`mtp`/`expert`/`qsa`/`gpu_chain`/`runtime`/`cleanup`）：`rounds/drafts_proposed/drafts_accepted/acceptance_rate/mtp_forwards/target_forwards/seed_forwards/mtp_ms/target_ms/total_ms/wall_ms/final_pos/ids`，以及 `runtime.page_cache` 的 COW 计数 `cow_pages/tentative_begins/tentative_rollbacks/h2d_bytes/d2h_bytes/truncations`。
- 容量序列：从 `cap_n(\d+)` 的 **run label/run_id** 解析 N（修复了套件级全局 `--max-tokens 16` 导致 `r["max_tokens"]` 对所有 cap_n 运行都是 16、lease 斜率 N 轴塌缩的真实 schema 错配）；输出顶层 `capacity_series[]`。
- 容量门 `CAPACITY_DEFAULTS`：物理 VRAM ≤14 GiB；cleanup events range≤2 且 `abs(slope)≤0.1/tok`（高 N 段放宽 2/tok）；外推 N=64；非专家池 8 lease/池 + 512 固定余量；decode +10%、host_syncs/H2D/D2H +5%、demand loads +15%、evictions +20%；VRAM 回基线 256 MiB。**旧门 `DEFAULT_THRESHOLDS` 未改。**
- 报告渲染：§1–8 条件章节占位（无 canonical / 无门时不出现空表）；Markdown 单元格 `|` 转义（修复 `abs(slope)` 文本中竖线破坏列数）；门表容错读取旧门 `thr/delta` 键；`--extract-gates` 支持 `--out-dir` 自动建目录、跳过 null 门。

### 2.3 向后兼容验证

- 用新解析器对已提交 W9（7 runs）与 `04408ad`（7 runs）套件重新聚合，与提交的 `metrics.json` 逐组逐键 **0 diff**（`/tmp/w9_reparse.json`、`/tmp/replay_04408ad.json`，临时文件不提交）。
- CLI 端到端在 W9 套件上跑双门：旧门 vs `04408ad_fresh_metrics.json` 精确复现预期 2 项 FAIL（memory_peak +154.6%、live_leases_cleanup +340.4%），其余 7 项 PASS；容量门在无 `cap_n` 标签时 events/lease 走 WARN 分支，物理 VRAM/perf/ids 均 PASS。
- `ENGINE_BIN=/bin/true` 两次编排干跑（不占 GPU）：capacity+mtp 组合标签序列为 canonical×3、cap_n1/8/20/32/36、mtp_d1/d2、once；纯 `--mtp-sweep` 恰为 mtp_d1..d4。
- `python3 -m py_compile`、`bash -n` 均通过。

---

## 3. 套件 A：`a7c2f36 --capacity-gate`（fresh，10 个引擎进程）

- 目录：`docs/reports/perf_runs/20261228_111957_a7c2f36_capgate/`
- 时间：11:19:57–11:22:26；驱动 `/tmp/w10_driver.sh`（setsid nohup，日志 `/tmp/w10_driver.log`）；`A_RC=0`、`suite.exit=0`（engine 0 失败）、`gate_capacity.exit=0`、`gate_old_w6.exit=2`（预期）。
- 组成：`canonical_t16_r1..r3`、`cap_n1/n8/n20/n32/n36`、`once_prefill`（共 9 个套件运行）+ n36 1Hz 探针进程（17 采样，独立目录 `perf_runs/vram_probe_20261228_112202/` 全量留存，套件内复制 summary/csv 到 `vram_probe/`）；产物含 `metrics.json`、`report.md`、`gate_old_w6.{json,md,exit}`、`gate_capacity.{json,md,exit}`、`vram_probe/`、`vram_before.txt`、`vram_after.txt`、`vram_after_preprobe.txt`、`kfd_pids_before.txt`、`vram_probe_console.log`；套件 stdout/stderr 由驱动 `/tmp/w10_driver.log` 留存（临时文件，不提交），各 run 目录内有独立 `stdout.log`/`stderr.log`/`stats.json`/`manifest.json`/`exit_code`。

### 3.1 双门结论（旧 w6 门与新容量门分别输出，阈值未偷改）

**旧 w6 性能门（`gate_old_w6.md`，参考 `baselines/04408ad_fresh_metrics.json`，总体 FAIL / exit 2）**：

| 检查 | 当前 | 阈值 | 判定 | 备注 |
|---|---:|---|:--:|---|
| decode 时延 | 400.0 ms | ≤+15% | PASS | -7.8% |
| 每 forward host_syncs | 2,129.45 | ≤+10% | PASS | -11.1% |
| 每 forward H2D 字节 | 5.047e8 | ≤+10% | PASS | +0.9% |
| 每 forward D2H 字节 | 7.606e7 | ≤+10% | PASS | +0.0% |
| 每 forward demand load | 74.45 | ≤+15% | PASS | -52.9% |
| 每 forward 专家驱逐 | 0.55 | ≤+15% | PASS | -99.6% |
| VRAM 峰值 | 9.798e9 B | ≤+5% | **FAIL** | +154.6%（池预留口径，见 §3.4/§3.5） |
| cleanup 残留 event | 140 | ≤+10% | PASS | -91.8% |
| cleanup 残留 lease | 11,077 | ≤+10% | **FAIL** | +340.4%（102 槽容量口径，见 §3.4） |

> 说明：旧门诞生于 W6 时代「16 槽 / 小池」口径，参考基线 `04408ad` 只有 16 槽；W7-02a 槽位自动预算后专家池扩到 120 池×102 槽，绝对 lease/peak 必然高于旧参考。这两项 FAIL 是**参考口径错配的预期结果**，不代表回归；旧门阈值按要求冻结，继续保留为历史对照，当前树的性能/容量判定以新容量门 + `a7c2f36` 参考为准。

**容量感知门（`gate_capacity.md`，参考 `baselines/a7c2f36_fresh_metrics.json`，总体 PASS / exit 0，13 行）**：

| 检查 | 当前 | 阈值/参考 | 判定 |
|---|---|---|:--:|
| 物理 VRAM 峰值（1Hz rocm-smi） | 11.346 GiB（11,618.1 MiB，17 采样） | ≤14 GiB | PASS |
| cleanup events_live 斜率≈0（W7-03） | range=0，slope=+0.0000/tok，[140×5] | range≤2，abs(slope)≤0.1 | PASS |
| 专家池槽位硬顶（每池 ≤ slots_per_layer） | expert_pools=120，slots=102，max_total=12,764@n36 | 每池 ≤102；cleanup≤stats 逐池归还 | PASS |
| cleanup lease 结构性容量上限 | max=12,764@n36 | ≤13,224（expert 12,240 + 非专家余量） | PASS |
| 末段 lease 斜率观察（填充期不判 FAIL） | n32→n36 +6.75/tok，proj@64=12,953，expert 12,132→12,159/12,240（两端均未到顶） | 填充期允许；硬顶/逐池 cap/归还始终生效 | PASS |
| decode 时延中位 | 400.0 ms | ref 399.3（+0.2%，≤+10%） | PASS |
| 每 forward host_syncs | 2,129.45 | ref 2,129（+0.0%，≤+5%） | PASS |
| 每 forward H2D | 5.047e8 B | +0.0%（≤+5%） | PASS |
| 每 forward D2H | 7.606e7 B | +0.0%（≤+5%） | PASS |
| 每 forward demand load | 74.45 | +0.0%（≤+15%） | PASS |
| 每 forward eviction | 0.55 | +0.0%（≤+20%） | PASS |
| canonical ids 确定性/一致性 | 3 轮 cross-rep same，且等于固定 expected | 跨轮一致 + 期望匹配 | PASS |
| 套件后 VRAM 回基线 | delta=0 B（0.0 MiB） | ≤256 MiB | PASS |

### 3.2 canonical fresh 3 轮（与 W9 逐字节互证）

| 轮次 | decode 中位 ms | decode p95 ms | prefill 中位 ms | wall_total ms（含加载，`[engine] total`） |
|---|---:|---:|---:|---:|
| r1 | 400.0 | 504.6 | 590.9 | 10,384 |
| r2 | 396.2 | 503.2 | 598.5 | 10,305 |
| r3 | 419.6 | 526.1 | 612.0 | 10,618.6 |
| **中位聚合** | **400.0（2.500 TPS；pooled 400.2 / 2.499 TPS）** | **504.6** | **598.1** | **10,384** |

聚合计数器（3 轮中位，与 W9 套件 `canonical_t16` 完全相同）：

- host_syncs **42,589**（2,129.45/fwd；copy_ops 43,660、compute_ops 10,311）
- H2D **10,093,243,208 B**（504,662,160.4/fwd，其中 expert H2D 7,308,361,728 B）；D2H **1,521,224,480 B**（76,061,224/fwd）
- demand **4,911 hits / 1,489 loads = 76.73%**；严格生命周期 prefetch **472 hits / 2,016 loads，yield 0.2341**；prediction_hits **6,675**（predictor submitted/consumed 800/800，feedback hit rate 0.5706，resident rate 0.7680，planning funnel 8,691）
- evictions **11**（0.55/fwd）；memory_peak **9,798,181,836 B**、pool_total **11,660,644,352 B**、cleanup used 7,359,711,656 B
- leases stats/cleanup **11,837 / 11,077**；events stats/cleanup **323 / 140**；retired_leases_cleanup=0（lease 为池持有，归还口径看 cleanup≤stats 与逐池 cap，而非 retired 计数）
- 三轮 stdout sha256 均为 `264a18a0c0e4c3ef…`，ids 三轮一致且等于固定期望。

### 3.3 容量序列（cap_n1/8/20/32/36，cleanup 快照口径）

| N | events cleanup | events stats | leases cleanup | leases stats | used cleanup | evictions | demand loads | host_syncs | H2D B | D2H B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **140** | 578 | 6,012 | 6,772 | 3.864 GB | 0 | 958 | 12,781 | 6,415,762,152 | 380,306,120 |
| 8 | **140** | 323 | 8,820 | 9,580 | 5.803 GB | 0 | 1,265 | 26,869 | 8,429,715,016 | 912,734,688 |
| 20 | **140** | 272 | 11,680 | 12,440 | 7.781 GB | 20 | 1,542 | 50,272 | 10,574,926,280 | 1,825,469,376 |
| 32 | **140** | 314 | 12,737 | 13,497 | 8.520 GB | 794 | 1,986 | 74,176 | 13,052,642,632 | 2,738,204,064 |
| 36 | **140** | 272 | 12,764 | 13,524 | 8.539 GB | 1,107 | 2,124 | 82,114 | 13,753,396,168 | 3,042,448,960 |

读数：

- **events cleanup 五点恒为 140**：range=0、最小二乘 slope=+0.0000/tok，W7-03 assignment event 泄漏修复在 N≤36 全区间保持；stats 侧 272–578 波动是运行期瞬时事件（含已完成/待清理），不随 N 单调增长。
- **leases 随槽位填充上升但在 n32→n36 平台化**：cleanup 6,012→8,820→11,680→12,737→12,764；n20→n32 仍在填（+1,057），n32→n36 仅 **+27（+6.75/tok）**。每一点都满足 cleanup≤stats（归还口径），差值 760–761 恒定（stats 快照中尚在途/待 cleanup 的租约，不累积）。
- **驱逐随饱和出现并上升**（n20=20、n32=794、n36=1,107）：这是 LRU 缓存管理在槽位饱和后的正常换入换出，与 lease 泄漏是两件事；eviction 不改变 cleanup lease 总量上限。
- used cleanup 内存在 n32 后基本走平（8.520→8.539 GB，+19 MB），与 lease 平台化互证。

### 3.4 lease 结构性容量账（为什么 12,764 不是泄漏）

- 池总数 179 = **120 个 `w4_expert_*` 专家池** + 59 个非专家池（attention/meta 等）。
- 专家池硬顶：`slots_per_layer=102` × 120 池 = **12,240**；实测专家 lease 子集（门 JSON 明细）：5,427 / 8,235 / 11,085 / 12,132 / **12,159**（n36），距硬顶余 81。
- 结构总顶（门常量）：12,240 + 59×8（非专家池每池 8 lease 余量）+ 512（固定余量）= **13,224**；n36 总 lease 12,764，余量 460。
- 末段斜率门：n32→n36 +6.75/tok，线性外推 N=64 为 12,953 < 13,224；且 n32、n36 两端专家 lease 均未到 12,240（`prev_at_cap=False, last_at_cap=False`），判定为**最后 4 个 token 仍在填充槽位的期末段观察（PASS/WARN 语义内）**，不是「两端点满顶后仍增长」的泄漏形态。真正的 FAIL 形态（两端点 expert 满顶且总 lease 外推越顶）已用合成 LEAK/FLAT/FILL/FINALFILL 四态离线验证判定逻辑正确（临时脚本 `/tmp/cap_test1.*`，不提交）。
- 后续建议：当前 N 上限 36 尚未把专家池填满（12,159/12,240），饱和后的平台斜率（预期 ≈0）未被实测覆盖；C 线候选落地后可用 `--capacity-gate --cap-ns 1,8,20,32,36,40,44` 补 n40/n44 两点，专门验证「满顶后 slope≈0」与驱逐稳态。

### 3.5 物理 VRAM 探针与 W9 单位勘误

- n36 探针：17 个 1Hz 采样，first=90,603,520 B，**peak=12,182,413,312 B = 11,618.1 MiB = 11.346 GiB**，last=peak（进程退出时池仍持有，符合 arena 预留语义）；门限 14 GiB，余量约 2.65 GiB。
- W9 n16 探针（`docs/reports/perf_runs/vram_probe_20261228_030629/vram_summary.json`）：peak=12,182,163,456 B = 11,617.8 MiB = **11.346 GiB**（9 采样）。n16→n36 峰值仅差 249,856 B（≈0.24 MiB，采样/运行噪声级），证明**物理峰值由池 arena 预留决定、不随 N（槽位填充数）增长**；容量压力体现为池内 lease/used 与驱逐，而不是 `rocm-smi` 物理占用上涨。
- **勘误 W9 报告**：W9 §1 对照表原写「11.62 GiB」，是把 11,617.8 **MiB** 误贴成 GiB；正确值 11.346 GiB。已在 W9 报告顶部加 W10 勘误块并就地更正该单元格。

### 3.6 卫生与环境读数

- 套件 A 三个快照均为 90,603,520 B：`vram_before.txt`（套件启动前）、`vram_after_preprobe.txt`（9 个常规运行结束、探针启动前）、`vram_after.txt`（n36 探针结束后），**delta 全程为 0**。
- `kfd_pids_before.txt` 原文 `No KFD PIDs currently running`；套件结束无 `pgrep -x shallow-infra-e` 残留，`:8080` 空闲（本线未启动任何服务）。
- 历史空闲基线（W9 03:06 探针首采样）为 **88,506,368 B**；本批空闲读数高 2,097,152 B（2 MiB），但无 KFD 进程，疑为驱动/ROCm 上下文级保留（可能与白天其他 GPU 活动后的驱动状态有关）。**该偏移在本线套件前后恒定为 0，不构成泄漏证据**；待 C 线测试结束、GPU 完全空闲后再只读复核一次绝对读数（见 W10-O4）。
- 套件 B 结束后 C 线 mtp-gpu 立即获取同一把锁（flock PID 459661，cwd `/home/wpp/si-wt/mtp-gpu`，命令 `flock -w 3600 … env MTP_GPU_TEST_LOCKED=1 bash engine/tests/run_mtp_gpu_tests.sh`；曾见其引擎 PID 461334 占 12.09 GB，随后短生命周期退出但 flock wrapper 仍持锁）。本线未抢锁、未杀进程；该 12.18 GB 级读数归属 C 线活动进程。
- **提交后复核（11:36，全程只读、未取锁运行 GPU）**：C 线 wrapper PID 459661 已退出，`flock -n` 立即获锁（锁已释放）；`pgrep -x shallow-infra-e` 无残留，`/sys/class/kfd/kfd/proc` 下 KFD 进程数为 **0**，`:8080` 空闲；VRAM 连续 3 次采样稳定在 **90,603,520 B**（仍比历史空闲基线 88,506,368 B 高 2,097,152 B / 2 MiB，且无任何 KFD 进程，判定为驱动/上下文级保留偏移；本线套件前后 delta=0 的结论不受影响）。

---

## 4. 套件 B：`a7c2f36 --mtp-sweep 1,2,3,4`（MTP D sweep）

- 目录：`docs/reports/perf_runs/20261228_111957_a7c2f36_mtp_sweep/`；11:22:26–11:23:54；`B_RC=0`、`suite.exit=0`，D=1..4 全部 rc=0、ids 一致、套件前后 VRAM delta 0。纯 sweep 套件无门，故不产出 `gate_*` 产物（旧版误生成的 null 门文件已删除，`--extract-gates` 已改为跳过 null）。

| D | rounds | proposed | accepted | rate | mtp_ms（draft） | target_ms（trunk 校验） | wall_ms（generate only） | gen tok/s | COW pages/begins/rollbacks | events cleanup | ids |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:--:|
| 1 | 10 | 10 | 7 | 70.0% | 3,488.9 | 10,752.1 | 14,875.5 | 1.08 | 100/100/30 | 140 | ✅ |
| 2 | 8 | 16 | 10 | 62.5% | 2,923.5 | 11,760.4 | 15,628.9 | 1.02 | 140/150/50 | 140 | ✅ |
| 3 | 8 | 24 | 10 | 41.7% | 5,059.9 | 12,503.3 | 18,616.1 | 0.86 | 160/170/70 | 140 | ✅ |
| 4 | 7 | 28 | 11 | 39.3% | 4,482.6 | 12,007.4 | 17,609.1 | 0.91 | 160/170/60 | 140 | ✅ |

补充事实：

- **正确性**：四轮 `mtp.ids` 与非 MTP greedy 固定期望完全一致，stdout sha256 同为 `264a18a0c0e4c3ef…`；cleanup events 恒 140；COW tentative 回滚计数随 D/轮次增长（30/50/70/60），rollback≤begins，语义自洽（tentative 页写时复制，拒绝草稿即回滚）。
- **D1 确定性交叉验证**：D1 的 rounds=10/proposed=10/accepted=7/rate=0.70 与 `/tmp/main_regress/w5.log` 内置 `W5_MTP` smoke 完全一致，ids 相同；仅 wall 因并行 CPU 负载偏高。
- **前向计数结构**：`mtp_forwards` 20/24/32/35（blk.40 draft），`target_forwards` 25/28/30/29（权威 trunk 校验/提交，含 seed）；MTP 分支同样输出 `[engine] token=… forward_ms=` 行，但这些行只覆盖 target trunk 前向，draft 前向计时在 `mtp_ms`，因此套件报告 §2 的 MTP decode 中位（369–385 ms）与非 MTP decode 中位（400 ms）**前向构成不同，不能直接比较**；权威计时以 mtp 块为准。
- **同口径粗比（仅作趋势，不作最终性能结论）**：非 MTP 20 次前向 `forward_ms` 之和三轮为 8,995.6 / 9,032.3 / 9,352.0 ms（prefill 2.91–3.04 s + decode 6.08–6.31 s）；MTP 仅 `target_ms` 就达 10.75–12.50 s（target 前向数 25–30 多于 20），再加 2.92–5.06 s draft，total 14.88–18.62 s。**在当前 gfx906 实现与该短负载上，投机校验的额外 trunk/draft 前向成本超过接受草稿节省的串行 decode，任何 D 均无端到端提速**；这与 W8-01 结论一致。该对比受套件时段并行 CPU 负载影响（`mtp_ms` 含 host 侧提交/同步），干净负载下的同口径复核留给 C 线复审（W8-01/W8-04）。
- **口径提醒**：非 MTP 报告里的 `wall_total_ms=10,384` 是 `[engine] total`，t0 起于 spec 加载与 `runtime->initialize`/引擎构造之前（`engine/main.cpp:129,156,165,331-333`），**含模型加载/初始化**；MTP `wall_ms` 只覆盖 `generate_greedy_mtp`（`engine/main.cpp:211-215`）。两者不可直接相除算加速比；表中 gen tok/s 用 MTP wall 计算，仅用于 MTP 内部 D 间比较。
- **树事实澄清**：`a7c2f36` 主树已包含通用 `--mtp [D]` 路径（`engine/main.cpp:83-91` 参数解析、`:208-259` MTP 分支与独立 JSON 输出），所以 D=2/3/4 在本基线可运行；这**不等于** C 线 `gpu/mtp-gpu`（早前侦察 f8ac7d5，含 W8-02 多会话 sid/借用池、W8-03 teardown fence、W8-04 可观测性、W8-05 等修复）已审或已合入。C 线复审仍待通知。

---

## 5. 与 W9 / W5 回归的互证

- W9 报告（`W9_BASELINE_AUDIT_20261228.md`，e4f6aed）对 857d691 给出 GO：W7-02a/b、W7-03、W7-04b/c、W7-08 修复在静态审查、主仓 W1–W5 全量回归、本线 fresh 套件三层面证据一致。`a7c2f36` 树＝857d691，本批套件 A 从容量门角度新增了 N 轴（n1→n36）与物理 VRAM 探针证据，结论与 W9 不冲突并补上「槽位填充期 lease 账」这一维度。
- W1–W5 日志核对结论已固化在 W9 套件 `regression_w5_857/` 与 W9 报告 §2；本轮未重复跑主仓回归（阶段 2 任务为 harness/基线/门，且 GPU 锁被 C 线排队使用），如父 agent 需要可在锁空闲后补跑。
- 旧 `04408ad` 参考门的 2 项 FAIL 在 W9 已定性为 102 槽容量口径错配；本轮用全新套件 A 再次复现同一组 FAIL 数值（+154.6% / +340.4%），排除偶发。

---

## 6. 复现路径

```bash
cd /home/wpp/si-wt/gpu-audit
source /home/wpp/shallow-infra-p0/env.sh

# 套件 A：容量门（约 2.5 分钟，含 n36 探针；自动 flock 串行）
bash engine/tests/perf/run_perf.sh --capacity-gate \
  --check engine/tests/perf/baselines/04408ad_fresh_metrics.json \
  --capacity-check engine/tests/perf/baselines/a7c2f36_fresh_metrics.json \
  --expected-ids "11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338" \
  --out docs/reports/perf_runs/<new_suite>

# 套件 B：MTP D sweep（约 1.5 分钟）
bash engine/tests/perf/run_perf.sh --mtp-sweep 1,2,3,4 \
  --out docs/reports/perf_runs/<new_suite>

# 离线重解析（不占 GPU）：
python3 engine/tests/perf/perf_metrics.py <suite_dir> \
  --capacity-check engine/tests/perf/baselines/a7c2f36_fresh_metrics.json \
  --expected-ids "11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338" \
  --vram-probe-json <suite_dir>/vram_probe/vram_summary.json \
  --out-json <suite_dir>/metrics.json --out-md <suite_dir>/report.md
python3 engine/tests/perf/perf_metrics.py --extract-gates <suite_dir>/metrics.json --out-dir <suite_dir>
```

门限常量集中在 `perf_metrics.py` 的 `CAPACITY_DEFAULTS`（容量门）与 `DEFAULT_THRESHOLDS`（旧 w6 门，冻结）；物理 VRAM 探针为 `engine/tests/perf/vram_peak_probe.sh`（1Hz `rocm-smi` 采样，输出 JSON 摘要）。

---

## 7. 产物索引

- harness：`engine/tests/perf/run_perf.sh`、`engine/tests/perf/perf_metrics.py`、`engine/tests/perf/README.md`（`e9a3c5c` 起，含本轮打磨）
- 基线：`engine/tests/perf/baselines/a7c2f36_fresh_metrics.json`（W9 聚合副本 + provenance 块）、`a7c2f36_provenance.json`（含 fresh sanity 回填）
- 套件 A：`docs/reports/perf_runs/20261228_111957_a7c2f36_capgate/`（metrics/report/双门 json+md+exit/9 run 目录/vram_probe/卫生文件）
- 套件 B：`docs/reports/perf_runs/20261228_111957_a7c2f36_mtp_sweep/`（metrics/report/4 个 mtp run）
- 报告：本文件 `docs/reports/W10_A7C2F36_CAPACITY_GATE_20261228.md`；W9 报告顶部勘误块
- 不提交：`docs/reports/assets/build_engine.log`、`build_helper.log`、`engine/tests/perf/__pycache__/`、`/tmp/w10_*` 驱动与临时验证脚本。

---

## 8. 观察项（非阻断，供后续轮次/候选审核跟踪）

- **W10-O1（P3 文档，已闭环）**：W9 报告 VRAM 峰值单位误标（MiB 数值贴成 GiB），本报告 §3.5 勘误并已就地更正 W9。
- **W10-O2（P3 可观测性，建议 C 线）**：MTP 块计时口径与非 MTP 不同（generate-only vs 含加载进程级），且 `[engine] token=` 行只覆盖 target trunk 前向；建议 C 线 W8-04 补同口径的 draft/target/校验分段 wall 与每 token 输出，便于干净负载下判定加速比。
- **W10-O3（P3 门参考卫生）**：旧 w6 门对 `04408ad` 参考恒定 exit 2（容量口径错配），属预期；CI/回归若使用旧门，应改挂 `a7c2f36`（或更新的 102 槽基线）参考，当前树的准入门以容量门为准。旧阈值保持冻结，不得为消 FAIL 而调阈值。
- **W10-O4（P4 环境，已复核）**：空闲 VRAM 绝对读数较历史基线高 2 MiB（90,603,520 vs 88,506,368），无 KFD PID、本线套件 delta=0；11:36 C 线结束、锁释放后复核仍为 90,603,520 B（3 次采样恒定）、KFD 进程 0、`:8080` 空闲，故记录为稳定的驱动级保留偏移，不影响门限（门限基于峰值 11.346 GiB 与套件前后回基线 delta 口径）；如后续需要绝对字节对齐，可在重启 ROCm/驱动后重采基线，不建议为 2 MiB 做任何杀进程操作。
- **W10-O5（P4 门覆盖）**：N≤36 未填满专家池（12,159/12,240），「满顶后 slope≈0」的稳态平台段尚未被实测；建议 C 线候选落地后用 `--cap-ns 1,8,20,32,36,40,44` 补点，同时观察 n40+ 的驱逐率与 VRAM 物理峰值是否仍平。
- **W10-O6（审核边界提醒）**：a7c2 主树的通用 MTP 路径可运行 D=1..4，不代表 C 线 W8-02..05 修复已合入；A/B/C 三线独立只读复审在收到通知后开始，届时重点沿用 W8/W9 清单并以本报告套件 A/B 为 before 基线。

---

## 9. 边界声明

本轮仅写入 `/home/wpp/si-wt/gpu-audit`（harness、基线 JSON、`docs/reports/` 套件与报告、git 提交）；未修改主仓 `/home/wpp/shallow-infra` 及 `/home/wpp/si-wt/{sync-pipeline,w4-expert,mtp-gpu}` 任何文件；未启动 llama-server，未做任何服务端操作；GPU 操作均在 flock 串行保护下进行，未抢占 C 线持有的锁；未读取或提及 `docs/SSH.md`。A/B/C 候选分支审核待父 agent/用户通知后启动。
