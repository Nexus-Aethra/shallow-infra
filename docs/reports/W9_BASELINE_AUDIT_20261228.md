# W9 合并候选 857d691 独立复审报告（W7 阻断项闭合核对 + 04408ad → 857d691 性能对照）

- 审核线：`gpu/gpu-audit`（独立审核 + 性能剖析，**非开发**；未修改主仓与任何其他 worktree 的源码）
- 审核对象：主仓 `/home/wpp/shallow-infra` 分支 `gpu/execution-chain`，HEAD **857d691**
  （merge `e7d0cd1`=cb61a9b「W7-02a/b 槽位自动预算 + compat 512MiB、W7-03 assignment event 泄漏、W7-08 fail-closed」；merge `857d691`=7dec794「W7-04b/c predictor 竞态/析构、prefetch/prediction 双口径统计」；另含 9f6c424 测试池 384MiB、640f0c1 同步管线设计文档）
- 本线 worktree：`/home/wpp/si-wt/gpu-audit`，分支 `gpu/gpu-audit`，已干净 merge 为 **55332a4**（无冲突）。
  经 `git diff 857d691 HEAD -- engine/ ':(exclude)engine/tests/perf' plugins/` 核验：**核心 engine 源码与 plugins 与 857d691 逐字节一致**，本线仅新增 `engine/tests/perf/` 工具与 `docs/reports/` 报告/证据。
- 审核日期：2026-12-28（UTC+8）
- 硬件/环境：AMD MI50 16GB（gfx906，总量 17,163,091,968 B；规划可用 `kMi50PlanningUsableBytes=16,635,482,079` B），ROCm env `/home/wpp/shallow-infra-p0/env.sh`；模型 `Qwen4-35B-A3B-UD-Q4_K_XL`（2 分片 Q4_K_XL）；固定负载 5 prefill + 15 decode = 20 forward，`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu`。
- 方法：① 只读静态审查（file:line 证据，行号均按 857d691/本 worktree 现状复核）；② 只读核对 `/tmp/main_regress/w1..w5.log` 全量回归；③ 本线 `run_perf.sh` 对 857d691 跑 fresh 7-run 套件（3 canonical + sweep n1/n8/n32 + once），全程 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；④ 1Hz 物理 VRAM 探针。
- 边界遵守：未改 `/home/wpp/shallow-infra`、`/home/wpp/si-wt/w5`、`w7-expert`、`mtp-gpu`；未启动 llama-server；测试后 `:8080` 空闲、无残留进程、VRAM 回 **88,506,368 B**、锁释放。

---

> **W10 更新/勘误（2026-12-28，`a7c2f36` 容量门套件）**：
> 1. 上文 §1 对照表中物理 VRAM 峰值「11.62 GiB」为**单位标注错误**：探针原始值为
>    `vram_peak_bytes=12,182,163,456`、`vram_peak_mib=11,617.8`，即 **11,617.8 MiB = 11.346 GiB**
>    （11.62 是 MiB 数值被误贴成 GiB）。W10 对 n36 重测峰值 12,182,413,312 B = 11,618.1 MiB = **11.346 GiB**，与 n16 一致，证明峰值为池预留、在 N≤36 不随 token 数增长。
> 2. `a7c2f36`（PR #1 merge）树内容与 `857d691` **逐字节相同**（`git diff 857d691 a7c2f36` 为空）；W9 fresh canonical 计数器在 W10 套件中逐字节复现（42,589 host_syncs、10,093,243,208 H2D、4,911/1,489 demand、11 evictions 等），容量门 PASS。详见 `W10_A7C2F36_CAPACITY_GATE_20261228.md`。
> 3. 旧 w6 门对 `04408ad` 参考的两项 FAIL（memory_peak +154.6%、live_leases_cleanup +340.4%）确认为 102 槽容量扩张口径错配，非泄漏；新容量门以 102 槽硬顶/斜率/归还口径判定，两门分别输出、旧阈值未改。

---

## 0. 结论（先读）

**可合并（GO）。** 候选 857d691 对 W7 遗留的 6 组阻断/高优问题（W7-02a 强制 16 槽、W7-02b compat 5.66GiB 挤占、W7-03 assignment event 泄漏、W7-04b/c predictor 发布竞态与析构、W7-08 等待路径 fail-closed、预取统计口径）的修复在**静态审查、主仓 W1–W5 全量回归、本线 fresh 套件**三个层面证据一致，未发现阻断性缺陷（无 use-after-release、无数据竞争、无泄漏斜率、无动态配置回归）。

动态实测关键结果（857d691，canonical 3 轮中位，对比 04408ad 同 harness fresh 基线）：

| 维度 | 04408ad | 857d691 | 变化 | 判定 |
|---|---:|---:|---:|:--:|
| decode 时延中位 | 433.7 ms | **399.3 ms** | **−7.9%** | ✅ |
| decode TPS（1000/ms） | 2.306 | **2.504** | **+8.6%** | ✅ |
| wall（含加载，中位） | 10,447.5 ms | 10,371.3 ms | −0.7% | ≈ |
| 每 forward host_syncs | 2395.9 | **2129.5** | **−11.1%** | ✅（W7-01 风暴仍在，见 §6） |
| H2D 总量 / 每 F | 9.9996 GB / 499.98 MB | 10.0932 GB / 504.66 MB | +0.9% | ≈ |
| D2H 总量 | 1,521,224,480 B | 1,521,224,480 B | 0.0% | ✅ 确定性 |
| demand 命中率 | 50.59%（3238/3162） | **76.73%（4911/1489）** | +26.1pp | ✅ |
| 专家驱逐 evictions（F20） | **2819** | **11** | **−99.6%** | ✅ |
| cleanup events_live 斜率 F5→F36 | 500→2980（≈100+80F） | **140→140→140→140（斜率 0）** | 泄漏消除 | ✅ W7-03 |
| 槽位/层 slots_per_layer | 16（强制） | **102（自动预算）** | — | ✅ W7-02a |
| compat 池 cap / used | 5.663 GiB / 164.8 MiB | **512 MiB / 164.8 MiB** | cap −91% | ✅ W7-02b |
| pool_total（逻辑池容量） | 10.018 GB（9.33 GiB） | 11.661 GB（10.86 GiB） | +16.4% | 容量扩张，预算内 |
| memory used/peak（逻辑租约） | 3.848 GB | **9.798 GB** | +154.6% | 门 FAIL，口径见 §5.4 |
| 物理 VRAM 峰值（1Hz 探针） | ≈10.04 GiB（欠采样） | **11.346 GiB**（11,617.8 MiB；原表误标 11.62 GiB，见 W10 勘误） | ≈+1.58 GiB | ✅ <16 GiB |
| 生成 ids / 文本 | 基线 | 完全一致（3/3 轮） | — | ✅ 正确性 |

**需要团队知悉、但不阻断合并的 9 项 P3/P4 残留**（§3），其中最值得排期的是：

1. **W9-01（P3，可观测性/契约）**：`EngineRuntime::statsJson()` 的 `runtime.expert_cache`/`runtime.predictor` 仍为旧扁平 schema，缺 `prediction_hits`/`prediction_resident_rate`/`prefetch_dropped`/`slots_per_layer`，与权威的顶层 `expert.cumulative`（`qwen4_stats.cpp`）存在双 schema 漂移；`check_w5_stats.py` 已把 runtime 两字段明确为"有意保留的兼容别名"，但建议后续统一。
2. **W9-02（P3，性能）**：`qwen4_moe.cpp:147` 每层调用 `cache->poll(il)`，而 `ExpertCache::poll`（`expert_slot_pool.cpp:337-338`）先做一次**全局** `broker_.poll()`（全 lease 遍历 + 非阻塞 eventQuery），40 层/forward ⇒ 800 次全局 reap/20F；不计 `host_syncs`（`gpu_event_ready` 不计数，`gpu_hip.cpp:397-402`），但有 CPU 开销，建议全局 poll 每 token 一次。
3. **W9-09（P2 性能权衡，新发现）**：大槽位池 + 预取有效化后，**prefill 阶段 H2D 放大**：F5 单次 H2D 5.131→6.416 GB（+25.0%），prefill 中位时延 487.4→574.5 ms/F（+17.9%），而 decode 收益 −7.9%；wall 基本持平（−0.7%）。这是"加载时机从 decode 前移到 prefill"的相位转移，TTFT 需单独评估，建议在 W7-01 同步流水线路线中限制 prefill 阶段预取强度或做重叠。
4. **W9-03（P3，健壮性）**：`ensureAssignmentCapacity` 中 `expert_slot_pool.cpp:468` 的 `eventSync` 返回值被忽略（同文件 `waitForCompute` 与驱逐路径已 fail-closed）；当前 trunk 容量增长仅在更大 prefill batch 触发（生产恒 `n_tokens=1`，初始 `assign_cap=max(1,top_k*8)=64`），风险低。
5. 其余 W9-04/05/06/07/08/10 为注释过时、魔法数字双处、小显存首遍预算窗口、legacy 138 默认槽位、stats 双快照 `compute_ops` 不一致等 P4 项（§3）。

**仍未修的 W7 项（对照 04408ad，供下一步排序，§6）**：W7-01 同步风暴（P1，设计文档已就位待实现）、W7-06 五处硬编码（P2）、W7-07 量化枚举回退（P2）、W7-10 跨卡预算口径（P2）、W7-08 残余 `gpu_free` 无 fence + 析构无 compute stream sync（P3）、W7-11 栈缓冲残留（P3）、W7-12 行数（P3，三个文件超 600 软目标但均 ≤800）。

---

## 1. 审核范围、证据链与可复现入口

### 1.1 提交链与本线一致性

```
04408ad (W7 首审基线)
  └─ 640f0c1 docs: SYNC_PIPELINE_DESIGN_20261228.md
  └─ 9f6c424 test: 测试池 384MiB
  └─ cb61a9b (W7-02a/b + W7-03 + W7-08) ── merge e7d0cd1
  └─ 7dec794 (W7-04b/c + 统计双口径 + checker/测试) ── merge 857d691
```

本线 `gpu/gpu-audit` 已 merge 857d691 为 **55332a4**；`engine/`（除 `engine/tests/perf/` 本线工具）与 `plugins/` 对 857d691 的 `git diff --stat` 为**空**，故本报告所有行号与结论同时适用于主仓 857d691 与本线 worktree。

### 1.2 三类证据

1. **静态审查**：本报告 §2–§3，所有结论带 `文件:行号`（857d691 现状）。
2. **主仓全量回归（只读核对，未参与执行）**：`/tmp/main_regress/summary` =
   `W1_RC=0 W2_RC=0 W3_RC=0 W4_RC=0 W5_RC=0 ALL_DONE`；日志 `w1.log..w5.log`。
   副本已固化到本套件目录 `regression_w5_857/`（含 `w5_qwen_gpu_stats.json`、`w5_all_runs.log`），避免 `/tmp` 被清理。
3. **本线 fresh 套件（本报告性能数据来源）**：
   - 套件目录：`docs/reports/perf_runs/20261228_030120_857d691_full/`（7 run 全 rc=0，含 `metrics.json`/`report.md`/各 run `stats.json`+stdout+stderr+manifest+exit_code/`vram_before|after.txt`/`suite.exit` 语义由外层 `/tmp/w9_perf.exit=0` 记录）。
   - 物理探针：`docs/reports/perf_runs/vram_probe_20261228_030629/`（`vram_summary.json` + 1Hz CSV）。
   - 对比基准：`docs/reports/perf_runs/20261228_021411_04408ad_full/`（04408ad 同 harness 7-run 套件，已提交，不可变）。
   - 复现：
     ```bash
     cd /home/wpp/si-wt/gpu-audit
     # 构建（helper 必须用本 worktree 产物；共享 helper 是旧的，缺 hc_mix/qgemv_on_stream）
     cd plugins/shallow-infra-backend-hip-gfx906 && source /home/wpp/shallow-infra-p0/env.sh && bash build_hip_gfx906.sh && cd ../..
     bash engine/build_engine.sh
     # 套件（脚本自身也会 flock；外层再包一层避免嵌套）
     flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c \
       'PERF_LOCK_HELD=1 bash engine/tests/perf/run_perf.sh --full \
          --out docs/reports/perf_runs/<ts>_857d691_full'
     # 物理显存探针
     flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c \
       'PERF_LOCK_HELD=1 bash engine/tests/perf/vram_peak_probe.sh 16'
     # 回归门（exit 2 = 有阈值 FAIL，见 §5.4，属预期口径错配，未改阈值）
     python3 engine/tests/perf/perf_metrics.py <套件目录> \
       --check engine/tests/perf/baselines/04408ad_fresh_metrics.json
     ```

---

## 2. W7 修复逐项核对（静态 + 动态）

### 2.1 W7-02a：强制 16 槽已删除，自动预算在 16GB 口径选 102 槽 —— **FIXED**

**强制覆盖点已移除。** `engine/engine_runtime.cpp:363-371`：仅当 `options_.expert_slots_per_layer <= 0` 时读取 `SI_W5_EXPERT_SLOTS`，`strtol` 校验 `n>0`（非法/0/负值静默回退自动）；旧的 `max(top_k*2, 4)` 强制 16 槽逻辑在本次 diff 中删除。全仓 grep 确认生产代码再无第二处强制赋值（`expert_slot_manager.hpp:172/230` 的 138 仅为 legacy 结构默认值，W5 runtime 路径不读取，见 W9-08）。

**rebuild 条件修正**：`engine_runtime.cpp:375-379` 仅当「KV 页数不一致」**或**「显式 expert override 且与 plan 不一致」才重建；自动模式（0）不再因 expert 比较触发无意义重建。

**预算公式（配置驱动，非写死 102）**：
- 首次构建 `kv_pages_per_layer=0` 走 legacy 45% 规则（`vram_plan_builder.cpp:269-271`）；
- runtime 在 `engine_runtime.cpp:353-355` 把 KV 填为 `max(2, 2*max_logical_pages)` 后重建，此时新公式生效（`vram_plan_builder.cpp:256-268`）：
  - `kv_known = kv_pages × 每页字节`；
  - `compat_reserve = 768 MiB`（`:260`）；
  - `avail = remaining − kv_known − 768MiB`（不足则 0）；
  - `expert_budget = min(avail, 8 GiB)`（`:266`，8GiB 为硬上限）；
  - `expert_budget==0` 才回退 45% 规则。

**102 槽数学静态复算（与实测精确吻合）**：04408ad 实测 16 槽时 expert 120 池总 cap = 1,336,934,400 B ⇒ 每个"全局槽位单位"（40 层 × gate/up/down 三 lease）= 83,558,400 B；`floor(8 GiB / 83,558,400) = 102`；102 槽 expert 总 cap = 102 × 83,558,400 = **8,522,956,800 B（7.938 GiB）**。

**动态确认（本线套件 + W5 回归双份一致）**：

```
expert.slots_per_layer = 102, total_slots = 4080
runtime.memory.pool_total_bytes = 11,660,644,352   # 10.860 GiB，与预算替换估算逐字节一致
pool_buckets.expert: 120 pools, capacity 7.938 GiB
```

`test_w7_expert_sync`（`engine/tests/test_w7_expert_sync.cpp`，248 行）断言了 `slots>16`、expert_bytes ≤ 8GiB、reserve 不超 usable，但**未断言精确 102**（P4 测试精度建议，不阻断）；精确值由本套件与 W5 stats 补证。

### 2.2 W7-02b：compat 5.66GiB 池收敛为 512MiB —— **FIXED**

`engine_runtime.cpp:412-444`：

- 默认 `compat_bytes = min(512 MiB, room*5/10)`（`:427-428`），再被 `room − 256 MiB` headroom 封顶（`:433-434`），且仅当 `≥4 MiB` 才建池（`:436`）；
- env 覆盖优先 `SI_W5_COMPAT_WORKSPACE_MB`，旧 `SI_W5_COMPAT_SCRATCH_MB` 兜底（`:414-415`），非法值回退默认；
- 池名 `w5_compat_scratch`、purpose `WorkspaceActivations`（`:438-443`）。

**768MiB reserve 不是重复扣减**：builder 的 768MiB（`vram_plan_builder.cpp:260`）= 512MiB compat + 256MiB headroom，是在 plan 阶段为"plan 之后才追加的 compat 池"预留空间；`params.workspace_bytes=128MiB` 对应另一个 `workspace_activations` 池（实测 128MiB，0 lease），二者不重复。公式保证 expert+kv 分配后 `room ≥ 768MiB`，故默认 compat 必为 512MiB。

**动态确认**：

| 池 | 04408ad cap / used / leases | 857d691 cap / used / leases |
|---|---|---|
| `w5_compat_scratch` | 6,080,430,063 B（5.663 GiB）/ 164,809,356 B / 699 | **536,870,912 B（512 MiB）/ 164,809,356 B / 699** |

used 字节数与 lease 数在两版完全相同（激活槽位用量由负载决定，与池容量无关），证明旧池确实在空转囤积，收敛后无容量不足（实测峰值 used 占 cap 30.7%）。

### 2.3 W7-03：assignment event 泄漏的 4 处生命周期 —— **FIXED（含动态斜率归零）**

`engine/expert_slot_pool.cpp` 四个生命周期站点逐一核对：

1. **析构**（`:82-121`）：先 `be_->copySync()`（`:83`，drain 预取 H2D）→ 释放各 slot 事件（`:111` 附近 `assign_event`）→ 随后 `freeArena(..., fence=0)`（`:116-117`，copy 流已排空，fence=0 安全）；map 事件/arena 同序释放。
2. **容量增长 `ensureAssignmentCapacity`**（`:452-483`）：先 `eventSync(p.assign_event)`（`:468`）+ `eventRelease`（`:469`），再 `freeArena(old, fence=0)`（`:472-473`），最后 `broker_.poll()`（`:475`）。**旧 event 先于 arena 释放，lease 不再引用已释放 event**，杜绝"event 释放后 poll_reap 仍访问"的 UAF 窗口。
3. **`setAssignmentsHost` 覆盖旧 e2**（`:485-511`）：覆盖前 `eventRelease(p->assign_event)`（`:494`）；旧 e2 已由 `qwen4_moe.cpp:156` 每 token `gpu_event_sync` 且 `:175` compute_sync 排空，且 copy 流 FIFO 保证新 H2D 不会先于旧拷贝；e1 因与 e2 同流、e2 入队即 fence 两者，故立即 release（`:508`），不再每调用泄漏一个 event；失败路径释放 e1/e2（`:502-503`）并返回 false。
4. **`setAssignmentsDevice`**（`:514+`）：同构处理，旧 event 释放 `:521`，失败路径 `:529` 释放 e1/e2。

**动态斜率证据（本线 sweep，cleanup 快照 `gpu_cleanup.events_live`，与 044 同口径）**：

| 运行（forward 数 F） | 04408ad cleanup events | 857d691 cleanup events |
|---|---:|---:|
| sweep_n1（F=5） | 500 | **140** |
| sweep_n8（F=12） | 1060 | **140** |
| canonical n16（F=20） | 1700 | **140** |
| sweep_n32（F=36） | 2980 | **140** |

044 呈 ≈ `100 + 80×F` 的线性泄漏（F5=500/F12=1060/F20=1700/F36=2980）；857 在 F5→F36 的 31 个额外 forward 中**恒定 140，斜率 0**。stats 转储时刻（teardown 前）的 `gpu.events_live` 同样由 044 的 950/1567/2282/3613 降至 578/323/323/314（prefill 冷启动后走平，n1 偏高来自首批 map/assignment 常驻事件）。

残留 140 的构成推断（P4 观测项，非泄漏）：约等于 120 个 expert 池的常驻 map event + 约 20 个控制/KV/compat 长生命周期事件；cleanup 快照拍摄于 backend 析构之前，这些事件在池/backend 销毁时才释放，故不随 F 增长。建议后续在 backend destroy 后补一个 event 计数断言做到"零残留可证"。

测试侧：`test_w7_expert_sync` 721 checks OK（200+50 次 assignment 上传后 live events ≤7；容量 1→8→16→32 增长不泄漏；`breakAllEvents` 后 `waitForCompute` 必 throw；预算断言）。

### 2.4 W7-08：等待/驱逐路径 fail-closed —— **FIXED（主体），残余见 W9-04/W9-08 与 §6 W7-08**

- **驱逐** `expert_cache.cpp:110-133`：`eventWaitCopy(compute_fence)` 失败（`:112`）→ 先 `eventSync` 主机兜底（`:116`）→ 仍失败则 `throw`（`:117`），不再静默覆盖 kernel 可能在读的槽；随后 fence-gated `releaseSlot(..., compute_fence)`（`:123-125`），host 等 marker 完成（`:128`）、`broker_.poll()` reap 后才 `eventRelease(compute_fence)`（`:130`），顺序正确（event 不先于 lease reap 销毁）。
- **预取等待** `expert_slot_pool.cpp:359-381` `waitForCompute`：`eventWaitCompute` 假（`:366`）→ `eventSync(ev)`（`:373`）→ 仍失败 `throw`（`:374`）。
- 测试：W4 GPU smoke 通过（含 breakAllEvents fail-closed 用例），`test_expert_cache` 158 checks（GPU 集成）/112 checks（CPU）OK。

### 2.5 W7-04b/c：Predictor 异步发布顺序与析构 drain —— **FIXED**

`engine/predictor_bridge.cpp`：

- **提交侧（W7-04b 发布序）** `submitAsync`（`:179-211`）新顺序：
  1. `state.store(1, release)` claim 槽位（`:185`），此时 `head_` 不推进，消费者经 `[tail_,head_)` 不可达；
  2. `d2hAsync` 入队 copy 流并在同流记录 event（`:196`）；
  3. 失败：复位 `state=0`（`:199`）并计 dropped，不发布；
  4. 成功：**先写 `s->event = ev`（`:204`），再 `state.store(2, release)`（`:205`），最后 `head_.store`（`:206`）**。
  消费者 `processReadySlots`（`:252-312`）acquire 读到 `state==2` 才继续（`:262` 附近），`eventReady` 非阻塞轮询、未就绪 `break` 保序重试（`:269`），release event（`:270`）→ 处理 payload → `state=0`（`:308`）→ 推进 tail（`:309`）。release/acquire 配对 + 同流 event 顺序闭合了"state 先于 event 存在导致读到撕裂 D2H"的旧窗口。
- **生产主路径** `submitHostProbs`（`:214-240`）本就安全：memcpy 完成后直接 `state=2`（`:235`）+ head 推进（`:236`）。
- **析构（W7-04c）**（`:98-127`）：`stop()`+`join()` 先停消费者 → 逐槽对残留 `s->event`（覆盖 state=1/2）`eventSync`+`eventRelease`（`:109-113`）→ 共享 copy 流 `copySync()` 兜底 drain（`:123`）→ placement destroy，随后 `ring_storage_` 释放主机内存。
- 测试：`test_async_event_gate_orders_consumption`（`test_predictor_bridge.cpp:329`）、`test_destructor_drains_pending_d2h`（`:367`）；`test_predictor_bridge` 78 checks OK。

### 2.6 预取统计双口径与漏斗恒等式 —— **FIXED（语义正确），runtime 块 schema 漂移见 W9-01**

`engine/expert_cache.cpp`：

- 严格生命周期命中 `prefetch_hits`：仅在 demand 命中一个**由预取加载**（`s.demand==false`）的代时 +1（`:161-162`），随后翻转 provenance，同一代只计一次 ⇒ 恒有 `prefetch_hits ≤ prefetch_loads`；
- 规划期驻留重叠 `prediction_hits`：预测的非当前专家在规划时已驻留、无需 H2D（`:210-211`），**不是**旧口径的 prefetch_hits；
- `prefetch_dropped`（`:218-219`，无空槽/保护策略丢弃）；
- `prefetch_loads` 仅对真实预取 H2D 提交计数（`:232-233`）。

漏斗恒等式（每个预测计划三选一，累计成立）：

\[
\text{prediction\_hits} + \text{prefetch\_loads} + \text{prefetch\_dropped}
= \text{去重后非当前预测候选数}
\]

实测（F20，与 W5 回归 `W5_STATS_OK` 完全一致）：`6675 + 2016 + 0 = 8691`；严格 yield `472/2016 = 0.2341`；预测驻留率 `6675/8691 = 0.7680`。`test_expert_cache.cpp` 新增 `test_prefetch_hit_vs_prediction_semantics` 断言漏斗 `1+2+0=3` 与 `hits≤loads`（CPU 112 checks / GPU 集成 158 checks）。

`engine/qwen4_stats.cpp:69-95` W4 分支输出 `prediction_hits`/`prediction_resident_rate`/`prefetch_semantics` 字符串（`:91`），缓冲由 4096 扩到 `char buf[6144]`（`:84`）；顶层 `expert.cumulative` 为权威块，`expert.predictor` 输出 submitted/consumed/published/compared/hits/dropped/thread_running。

> **口径警告（before/after 解读）**：04408ad 旧 stats 里的 `prefetch_hits=3260` 是"规划期驻留重叠"口径，**对应** 857 的 `prediction_hits=6675`（同负载下因槽位变大、驻留增多而上升）；它**不是** 857 新的严格 `prefetch_hits=472`。禁止把 `3260 → 472` 误报为"预取命中率暴跌"。严格 yield 是新指标（472/2016=23.4%），044 无同口径值，不做趋势比较。

### 2.7 `cache->poll(il)` 新增调用的线程安全与合并完整性

- 调用点 `qwen4_moe.cpp:141-147`：在 `planLayer` 前对本层做一次非阻塞 poll；`ExpertCache::poll(int layer)`（`expert_slot_pool.cpp:337-357`）先全局 `broker_.poll()`（`:338`），再遍历该层 Loading 槽，`eventReady` 全完成才 `completeSlot`（`:328-335` release 槽事件 + poll + 转 Ready）。
- 已 grep 确认 **predictor sidecar（`predictor_bridge.cpp`）完全不触碰 `ExpertCache`**（仅注释提及共享 backend）；缓存只在主线程访问，无跨线程状态竞态。`planLayer` 末尾 `expert_cache.cpp:248` 与 `qwen4_moe.cpp:163` 的 `waitForCompute` 对仍 Loading 的槽重复调用，幂等（已 Ready 槽跳过）。
- 合并完整性：857d691 对 `expert_slot_pool.cpp`/`expert_cache.cpp` 的 auto-merge 同时包含 W7-03（event 生命周期）与 W7-04（predictor 统计/桥接），两者修改区域基本不重叠；W1–W5 全量回归（含 W4 GPU smoke、W5 Qwen + MTP smoke）全绿，未发现合并语义丢失。

---

## 3. 新发现 / 残留缺陷与风险清单（按严重度）

> 本次候选**无 P0/P1 阻断项**。以下为 P2–P4，均不阻断 857d691 合并，建议进入后续 backlog。

| ID | 级别 | 位置（857d691） | 问题与证据 | 建议 |
|---|---|---|---|---|
| W9-09 | **P2**（性能权衡，需产品/调度确认） | `engine/engine_runtime.cpp:353-379` 预算 + `expert_cache.cpp:208-233` 预取策略；实测见 §5.3 | 102 槽 + 预取不再因槽位压力 dropped（5134→0），prefill 阶段 H2D 放大：F5 H2D 5.131→6.416 GB（+25.0%），prefill 中位 487.4→574.5 ms/F（+17.9%）；decode −7.9%、wall 仅 −0.7%。本质是加载时机前移，TTFT 可能变差（本次未单独测 TTFT 首 token） | 在 W7-01 流水线路线中评估 prefill 阶段预取上限/与计算重叠；补 TTFT 与长上下文（SI_W5_POSITIONS）回归；必要时对 prefill 批抑制后台预取 |
| W9-01 | P3（可观测性/契约漂移） | `engine/engine_runtime.cpp:670-693`（`statsJson()`） | `runtime.predictor`（`:671-677`）仍只输出 submitted/consumed/published/hits/compared + `prefetch_hits/loads` **兼容别名**，缺 `dropped`；`runtime.expert_cache`（`:679-692`）缺 `prediction_hits`/`prediction_resident_rate`/`slots_per_layer`。权威字段只在顶层 `expert.cumulative`（`qwen4_stats.cpp:84-112`，main.cpp 拼接）。`check_w5_stats.py:19-21` 已声明别名有意保留、`:68-75` 断言 runtime 别名与 expert_cache 相等、`:84-89` 从顶层校验新口径，故当前**不影响校验正确性**，但两块 JSON schema 漂移易误导下游 | 下一版把 runtime 块补齐新字段或在 schema 版本中显式标注"legacy alias"；perf parser 已做顶层回填兼容 |
| W9-02 | P3（CPU 开销，待量化） | `qwen4_moe.cpp:147` → `expert_slot_pool.cpp:337-338` | 每层 `poll(il)` 都先做一次**全局** `broker_.poll()`（`vram_lease.cpp:158-168` 遍历全部 lease 并对每个 event `eventQuery`）。40 层/forward、20F ⇒ 800 次全局 reap/套件 20F。`gpu_event_ready` 为非阻塞 `hipEventQuery`，**不计** `host_syncs`（`gpu_hip.cpp:397-402`，仅 `gpu_event_sync:404-410` 计数），故 host_syncs 指标不会因此上升，但 CPU 侧遍历/查询开销真实存在，且与 W7-01 的同步风暴是不同热点 | 全局 `broker_.poll()` 每 token 至多一次，`poll(layer)` 只查本层 Loading 槽；或在 `poll()` 内缓存全局 reap 结果 |
| W9-03 | P3（健壮性） | `expert_slot_pool.cpp:468` | `ensureAssignmentCapacity` 中 `be_->eventSync(p.assign_event)` 的 bool 返回值被忽略；同文件 `:373-375` 与 `expert_cache.cpp:116-118` 均已 fail-closed。HIP 错误时容量增长路径会继续 freeArena | 检查返回值，失败时 `throw`/返回 false 并保留旧 arena（与 W7-08 风格一致） |
| W9-04 | P3（生命周期纪律依赖） | `expert_slot_pool.cpp:468-473` | 容量增长以 `fence=0` free 旧 assignment arena，其正确性依赖"调用点在 token 边界、旧 event 已 sync 且上一 token compute 已 `compute_sync`"的当前纪律（trunk 生产调用恒 `n_tokens=1`，初始 cap=64 不增长）。未来 chunked prefill 以 `n>1` 在 compute 在途时增长容量，仅 sync copy 流不足，需要 compute fence | 在注释/断言中写明该前置条件；chunked prefill 落地时改为 fence-gated free |
| W9-05 | P4（注释过时） | `engine/engine_runtime.cpp:356-360` | 注释仍只描述"显式 override 不一致才 rebuild、自动 0 无需 rebuild"，但 `:375-377` 实际在 KV 页数从 0 填为显式值时也会 rebuild（第二次构建才走 KV-aware 预算公式） | 更新注释说明"KV 填充触发的一次性 rebuild" |
| W9-06 | P4（魔法数字双处） | `vram_plan_builder.cpp:260`（768MiB）↔ `engine_runtime.cpp:427-434`（512MiB + 256MiB headroom） | 同一组 512+256=768 约束分散在 builder 预算与 runtime 池追加两处，仅靠注释对齐；改 compat 默认值需同步 builder reserve，否则 expert 预算可能挤占 compat 或预留空转 | 提取共享常量（如 `kCompatScratchMiB`/`kCompatHeadroomMiB`） |
| W9-07 | P4（小显存首遍预算窗口，W7-10 同族） | `vram_plan_builder.cpp:248-271, 276-281` | 首次构建 `kv=0` 走 45% 规则，若小显存卡上 `expert_budget/slot_bytes < top_k` 会在第一遍直接 fail，到不了 runtime 填 KV 后的第二遍 KV-aware 公式。MI50 不受影响（首遍 72 槽 >8），跨卡/小显存仍需 W7-10 统一预算口径 | 小卡场景允许首遍仅做可行性探测、强制进入 KV 填充后重建，或把 KV 估算前移 |
| W9-08 | P4（legacy 双默认值） | `engine/qwen4_impl.hpp:308`（`kQwen4DefaultSlotsPerLayer=138`）、`expert_slot_manager.hpp:42-47,172,230-233` | 138 槽/11000MiB 等 Qwen4 常量仍是 legacy 插件结构与 `ExpertSlotManager` 构造默认；W5 EngineRuntime 路径由 plan 自动预算（102）覆盖，grep 确认 `options_.expert_slots_per_layer` 不被该结构回填。两套默认值并存易误读，且 41/40/256 等模型维度常量位于 `engine/` 核心头 | 明确 legacy 路径边界或下沉到 qwen4 插件；W7-06 动态配置化时一并处理 |
| W9-10 | P4（可观测性一致性） | `engine/qwen4_stats.cpp` 与引擎 stdout/stderr 多快照 | 同一进程内 `runtime.gpu.compute_ops` 在 `--stats-out` 文件与 stderr 另一快照中不一致（本套件 r1：文件 10311，stderr 另一 JSON 10860；`w5.log` 同现象），而 host_syncs/H2D/events 等计数完全一致。推测为不同 stats 转储点之间异步操作计数继续累加。`compute_ops` 因此**不适合**作为 before/after 性能指标（本报告不据此下结论） | 统一 stats 快照时点（清理前/后各一份并显式命名），或让多份 JSON 共享同一最终计数器 |

### 3.1 析构路径的 compute stream 缺口（W8-03 同族，P3）

`predictor_bridge.cpp:123` 析构只 `copySync()`（drain copy 流）；`expert_slot_pool.cpp:83` 析构同样只 sync copy 流。若异常中途 teardown 时 compute 流仍有在途 kernel 读取专家槽/激活，缺少 compute stream sync 等待（正常 token 边界退出时 `qwen4_moe.cpp:175` 已 `compute_sync`，故当前主路径安全）。与 W8 MTP 审核 W8-03 为同类问题，建议在统一 teardown 流程中补一次 compute sync 或 fence 等待。

---

## 4. 主仓 W1–W5 回归日志核对（只读）

来源：`/tmp/main_regress/{summary,w1.log..w5.log}`（副本在本套件 `regression_w5_857/`）。`summary` 终态 `W1_RC=0 W2_RC=0 W3_RC=0 W4_RC=0 W5_RC=0 ALL_DONE`。

| 阶段 | 关键 PASS 证据（日志原文要点） |
|---|---|
| W1 | `test_vram_manager: OK (59 checks)`、`test_vram_residency: OK (55 checks)`，W1 链 RC=0 |
| W2 | W2 链 RC=0（GDN/attention/indexer 用例，日志 44KB 无 FAIL） |
| W3 | W3 链 RC=0（RMSNorm/GDN 等，日志 50KB 无 FAIL） |
| W4 | `test_session_state OK (115)`、`test_page_manager OK (207)`、`test_expert_cache OK (112)`、`test_predictor_bridge OK (78)`、`test_vram_w4_integration OK (456)`、**`test_w7_expert_sync OK (721)`**；GPU 集成 `test_expert_cache OK (158)`；`W4_TESTS: ALL PASSED`；`W4 GPU smoke passed`；`No KFD PIDs / VRAM baseline / no engine / :8080 free / GPU hygiene clean` |
| W5 | `W5_RUNTIME_TEST: ALL PASSED`；`W5_STATS_OK` 两次（canonical 与校验）内容一致：`compared=6080 hits=3469 dropped=0 loads=2016 hits_strict=472 prediction_resident=6675 funnel=8691 yield=0.2341 resident_rate=0.768 demand_hits=4911 demand_loads=1489 evictions=11`；Qwen4 ids 与 `EXPECTED_IDS` 完全一致、文本 ` Paris. The capital of France is not London. Therefore, the capital of France`；**`W5_MTP_STATS_OK`**（rounds=10，accepted=7，acceptance 0.70，ids 一致；注意这是 W5 内置 MTP smoke，不等同 mtp-gpu 特性分支审核结论 W8）；`W5_TESTS: ALL PASSED`；结束 VRAM 88,506,368 B、无 KFD PID、:8080 空闲 |

W5 回归 canonical 自报 `elapsed_ms=9144.07 / ms_per_generated_token=571.504`，与本线套件 wall 口径不同，且 Organizer 提示当时可能受并行 CPU 负载影响；**本报告性能对比统一采用本线同 harness 的 3-run 中位数**（§5），不引用该 571.5ms 做趋势结论。

---

## 5. 857d691 fresh 套件与 04408ad before/after

套件：`docs/reports/perf_runs/20261228_030120_857d691_full/`（commit 元数据 `55332a4`，worktree merge HEAD；engine 树与 857d691 相同，见 §1.1）。7 run 全部 `exit_code=0`，3 轮 canonical 计数完全一致（确定性），ids 3/3 与基线相同，stdout 文本逐字一致（sha256 `264a18a0c0e4c3ef…`）。

### 5.1 时延与吞吐（canonical 3 轮中位；decode 为 15 个 decode forward 的中位）

| 指标 | 04408ad | 857d691 | 变化 |
|---|---:|---:|---:|
| decode ms/token（中位） | 433.7 | **399.3** | **−7.94%** |
| decode TPS（中位） | 2.306 | **2.504** | **+8.59%** |
| decode ms（池化中位） | 438.0 | 399.3 | −8.84% |
| decode TPS（池化） | 2.283 | 2.504 | +9.69% |
| decode p95 ms | 521.7 | 526.4 | +0.9%（单轮抖动，非趋势） |
| prefill ms/forward（5 个 prefill 中位） | 487.4 | 574.5 | **+17.9% ⚠ 见 W9-09** |
| wall total ms（含模型加载，中位） | 10,447.5 | 10,371.3 | −0.73% |
| 非 forward 开销 ms | 1,270.7 | 1,231.7 | −3.1% |

三轮 decode 中位分别为 402.8 / 399.3 / 396.5 ms（TPS 2.483 / 2.504 / 2.522），离散度小。sweep 长上下文：n8（F12）414.1 ms/2.415 TPS，n32（F36）419.7 ms/2.383 TPS（长 run 略慢，含更多专家驻留与 1 次驱逐）。

> 环境方差说明：044 套件跑于 02:14、857 套件跑于 03:01，期间可能有其他 CPU 并行任务（GPU 经 flock 串行，不影响 GPU 互斥，但 CPU 侧 poll/调度与模型加载会受影响）。计数器类指标（sync/字节/命中/event）在本线 3 轮与主仓 W5 独立回归间逐值一致，可信度高；时延类指标建议在无并行负载时对两个 commit 各补一套 back-to-back 套件做最终确认，尤其 prefill +17.9% 需复测以排除 CPU 负载混杂（但 F5 H2D +25% 是计数器证据，支持"prefill 加载前移"的机制解释）。

### 5.2 同步、拷贝与专家缓存计数（F20 canonical 中位）

| 指标 | 04408ad | 857d691 | 变化 |
|---|---:|---:|---:|
| host_syncs 总计 | 47,917 | **42,589** | −11.11% |
| host_syncs / forward | 2,395.9 | **2,129.5** | −11.11% |
| H2D 字节（gpu 口径） | 9,999,559,496 | 10,093,243,208 | +0.94% |
| H2D / forward | 499,977,975 B | 504,662,160 B | +0.94% |
| D2H 字节 | 1,521,224,480 | 1,521,224,480 | 0.00% |
| copy_ops | 43,522 | 43,660 | +0.32% |
| compute_ops | 13,119 | 10,311 | **不可比，见 W9-10**（双快照） |
| 专家 H2D 字节 | 7,214,678,016 | 7,308,361,728 | +1.30% |
| demand hits / loads | 3238 / 3162 | **4911 / 1489** | 命中率 50.59%→**76.73%**；loads/F 158.1→74.45（−52.9%） |
| 严格 prefetch hits / loads（yield） | 无此口径 | **472 / 2016（23.41%）** | 新指标 |
| prediction_hits（驻留重叠） | 3260（旧名 prefetch_hits） | **6675** | 口径迁移，勿与 472 混比 |
| prefetch_dropped | 5134（旧口径） | **0** | 槽位充足，不再丢弃 |
| 规划漏斗 pred+load+drop | — | 8691（=6675+2016+0） | 恒等式成立 |
| evictions（F20） | **2819** | **11** | **−99.61%**；/F 140.95→0.55 |
| evicted_next_predicted | 1029 | 0 | 预测保护下几乎无驱逐 |
| predictor compared / hits（反馈命中率） | 6080 / 3469（57.06%） | 6080 / 3469（57.06%） | 预测器逻辑未改，完全一致；dropped=0 |
| qsa queries / sparse_select | 200 / 0 | 200 / 0 | 不变（dense fast path） |
| cpu_calls_total | 0 | 0 | 专家计算全在 GPU |

解读：H2D 总量基本持平但**结构变化**——demand 同步加载从 3162 降到 1489（−52.9%），预取真实加载从 297 升到 2016（槽位充足后异步预取真正生效，dropped 5134→0）；加载从"decode 关键路径同步等待"转移到"prefill/空闲期异步搬运"，这是 decode 时延下降与驱逐崩塌的直接原因，也解释了 prefill 阶段 H2D 上升（W9-09）。

### 5.3 events / leases 斜率与 VRAM 池

**events_live（重点回归项，W7-03 验证）**

| 快照 | 版本 | F5 | F12 | F20 | F36 | 斜率 |
|---|---|---:|---:|---:|---:|---|
| cleanup 后（`gpu_cleanup.events_live`） | 04408ad | 500 | 1060 | 1700 | 2980 | ≈ +80/F（泄漏） |
| cleanup 后 | **857d691** | **140** | **140** | **140** | **140** | **0** |
| stats 转储（teardown 前，`gpu.events_live`） | 04408ad | 950 | 1567 | 2282 | 3613 | 持续增长 |
| stats 转储 | **857d691** | 578 | 323 | 323 | 314 | prefill 后走平 |

**leases（容量口径，非泄漏）**：F20 stats `live_leases=11,837`、cleanup `11,077`（044 为 3275/2515）；sweep cleanup 随 F：F5=6012 → F12=8820 → F20=11077 → F36=12737，向 120 个 expert 池 ×102 槽 = 12,240 容量 lease 加其他池（静态 413 + GDN 30 + KV 20 + control 180 等，总上限约 12,900）饱和，属"更多专家被驻留"的有界填充，不是无界泄漏（池容量固定、`pool_total` 不随 F 增长、进程退出 VRAM 完全归还）。

**池分桶（857，canonical 首轮，容量 GiB / 存活 lease）**：

| 桶 | 池数 | 容量 | 存活 lease |
|---|---:|---:|---:|
| expert（gate/up/down × 40 层） | 120 | **7.938 GiB** | 10,482 |
| static_weights | 1 | 2.122 GiB | 413 |
| compat_scratch | 1 | 512.0 MiB | 699 |
| workspace_activations | 1 | 128.0 MiB | 0 |
| w4_mtp_tentative | 1 | 79.1 MiB | 0 |
| gdn | 30 | 62.8 MiB | 30 |
| upload_staging | 1 | 32.0 MiB | 0 |
| kv | 10 | 5.0 MiB | 20 |
| control / ple / indexer / mtp | 23 | <1 MiB | — |
| **合计（=pool_total）** | — | **10.8598 GiB（11,660,644,352 B）** | — |

**物理 VRAM（1Hz rocm-smi 探针，`vram_probe_20261228_030629/`）**：

| 版本 | 基线 | 峰值 | 峰值 MiB | 采样数/备注 |
|---|---:|---:|---:|---|
| 04408ad（01:23 探针） | 88,506,368 B | 10,529,583,104 B | 10,041.8 MiB | 11 样本，末样本处于 teardown（6.4GB），峰值可能欠采样 |
| **857d691（03:06 探针）** | 88,506,368 B | **12,182,163,456 B** | **11,617.8 MiB** | 9 样本，峰值=末样本（池 arena 预分配平台期，采样到稳态） |

857 物理峰值约 11.35 GiB，距 16 GiB 总量（15.98 GiB）约 4.6 GiB、距规划可用 15.49 GiB 约 3.9 GiB，**16GB 口径下仍有约 3.8–4.6GiB 物理余量**；物理增量（≈+1.58 GiB）与 expert 池扩容（1.245→7.938 GiB cap，但 044 物理峰值已含 10.04GiB  arena 预留，故物理增量小于 cap 增量）方向一致。每次 run 结束与套件结束后 rocm-smi 均为 **88,506,368 B**（套件 `VRAM delta after suite: 0 B`），无 KFD 残留 PID、`:8080` 空闲、锁释放。

### 5.4 回归门 `perf_metrics.py --check`（vs 04408ad 参考，exit=2，**未改阈值**）

| 指标 | 参考 | 当前中位 | 变化 | 阈值 | 判定 |
|---|---:|---:|---:|---:|:--:|
| decode 时延 | 433.7 ms | 399.3 ms | −7.9% | ≤ +15% | ✅ PASS |
| 每 F host_syncs | 2396 | 2129 | −11.1% | ≤ +10% | ✅ PASS |
| 每 F H2D | 4.9998e8 | 5.0466e8 | +0.9% | ≤ +10% | ✅ PASS |
| 每 F D2H | 7.606e7 | 7.606e7 | 0.0% | ≤ +10% | ✅ PASS |
| 每 F demand load | 158.1 | 74.45 | −52.9% | ≤ +15% | ✅ PASS |
| 每 F 驱逐 | 140.9 | 0.55 | −99.6% | ≤ +15% | ✅ PASS |
| VRAM 峰值（**逻辑 memory.peak_bytes**） | 3.848e9 | 9.798e9 | **+154.6%** | ≤ +5% | ❌ FAIL |
| cleanup 残留 event | 1700 | 140 | −91.8% | ≤ +10% | ✅ PASS |
| cleanup 残留 lease | 2515 | 11,077 | **+340.4%** | ≤ +10% | ❌ FAIL |

**两项 FAIL 均为"容量扩张被旧的无回退门误判为回归"，不是泄漏或 OOM**：

1. `memory_peak_bytes` 是 VramManager **已使用/已租约**字节（044 仅 16 槽、大量池 cap 空转，used 3.85GB；857 102 槽被填充到 9.80GB），不是物理显存，也不是 pool_total 容量（pool_total 10.86GiB，门未直接比较）。物理峰值探针为 11.62GiB，16GB 内有余量（§5.3）。
2. `live_leases_cleanup` 在 backend 析构前快照，数值随**已建池容量**增长（16 槽 1,920 个 expert 容量 lease → 102 槽 12,240 个），属容量基数；真正的泄漏信号是 event 斜率（已归零）与进程退出后 VRAM 归还（0 delta）。

建议：不要放宽现有阈值（它们对 W6 类性能回归仍有效），而是为 102 槽新容量基线另建 `baselines/857d691_fresh_metrics.json` 与**物理 VRAM 峰值门**（rocm-smi 探针，建议上限 14GiB），并把 lease 门改为"单位槽位 lease 数 + 跨 F 斜率/退出归还"口径。本线已保存 `engine/tests/perf/baselines/857d691_fresh_metrics.json` 供后续门控切换。

---

## 6. 对照 04408ad：仍未修的 W7 项与下一步排序

| W7 项 | 状态（857d691） | 证据（857 行号） | 建议排序 |
|---|---|---|---|
| **W7-01** 同步风暴（每 MoE 层多次阻塞 sync） | **OPEN** | `qwen4_moe.cpp:153` map event sync、`:156` assign event sync、`:163` waitForCompute（可退化为 host sync，`expert_slot_pool.cpp:366-375`）、`:175` compute_sync；另 `:30/:79` helper 内 sync。实测 2129 host_syncs/F（虽较 044 −11%，仍极高） | **P1，下一条主线**：按 `docs/SYNC_PIPELINE_DESIGN_20261228.md` 阶段 0–3 推进（事件/pipeline 化、去 staging 阻塞）。注意设计文档引用 perf-act 去 staging 后 16,558 syncs（−65%）但 wall 538.5→552.3 ms/token 基本不变——**同步数下降不等于 TPS 提升**，需以 decode TPS/TTFT 为验收 |
| **W7-06** 动态 ModelConfig 硬编码 | **OPEN（无新增回归）** | `qwen4_gpu_runtime.cpp:35` 按名字过滤 `blk.40.`；`qwen4_config.cpp:102` `i%4!=3` 写死 QSA 层模式；`main.cpp:115` 两分片 glob `-0000%d-of-00002.gguf`；`engine_runtime.cpp:71` 硬编码搜索路径 `/home/wpp/si-wt/w5/configs`；`expert_slot_manager.hpp:42-47` 41/40/256/138/11000 常量 | **P2**：优先把 `i%4!=3`（QSA 层模式）与层名前缀移入 spec/配置驱动；路径与 glob 改为 CLI/配置 |
| **W7-07** 量化类型枚举回退 | **OPEN** | `scanExpertQuantTypes` 仍为 enum-max fallback（本次 diff 未触及） | P2：在真实 Q4_K_XL 混合精度池上补 Q4/Q5/Q6/Q8 类型字节数单测（混合精度按类型字节数核算，勿按统一 bpp） |
| **W7-10** 预算跨卡口径 | **OPEN** | `vram_plan_builder.hpp:41` `kMi50PlanningUsableBytes=16,635,482,079`；`vram_plan_builder.cpp:32-37` `planningUsableBytes` 仅被 `hip_free` 压低，`hip_total_bytes` 参数被注释为 `/*hip_total_bytes*/` 忽略；新 8GiB cap/768MiB reserve 仍按 MI50 校准 | **P2**：usable = min(规划常量, hip_free, hip_total−保留)，并把 8GiB expert cap、768MiB reserve 参数化；否则换卡/换模型需改代码 |
| **W7-08** 残余：`gpu_free` 无 fence + 析构无 compute sync | **PARTIAL** | `gpu_hip.cpp:257-273`（`gpu_free` 主体未改，本次只补 cache 内等待 fail-closed）；析构 `expert_slot_pool.cpp:83`/`predictor_bridge.cpp:123` 仅 copySync | P3：统一 teardown fence（与 W8-03 合并处理） |
| **W7-11** 栈上大缓冲 | **PARTIAL** | 已修 W4 expert stats `qwen4_stats.cpp:84 char[6144]`；残留 `:33 char[1024]`、`:18-19` 路径 snprintf、`:136 char[4096]` legacy 分支、`:188 char[1024]` | P3：改 `std::string`/堆缓冲并统一 stats 快照 |
| **W7-12** 单文件行数（≤600–800 软/硬目标） | **OPEN** | 857 行数：`engine_runtime.cpp` **730**、`expert_slot_manager.hpp` **752**、`page_manager.cpp` 705、`expert_slot_pool.cpp` **656**（044 为 609，+47）、`gpu_hip.cpp` 553、`predictor_bridge.cpp` 408（+44）、`qwen4_qsa.cpp` 408、`qwen4_stats.cpp` 203；新增 `test_w7_expert_sync.cpp` 248。全部 ≤800 硬上限，但 3 个文件超 600 软目标 | P3：`engine_runtime.cpp`/`expert_slot_pool.cpp` 优先拆分（预算构建、compat 追加、statsJson 可外移） |
| W7-02a/b、03、04b/c、05、09、13、14 | **FIXED** | 见 §2；W7-05/09/13/14 为前序已修项，本次回归保持绿色 | — |

### 6.1 对 mtp-gpu rebase 的预告（只读审核将另行进行）

`mtp-gpu@2792ee7` 基于 04408ad，rebase 到 857d691 时需注意：

1. W7-03 的 event 生命周期修复位于共享 `ExpertCache`/`ExpertSlotPool`，若 MTP 私有专家缓存复用同一实现则**自动继承**；若 MTP 另有副本（W8-04 指出其私有 EC 路径），需人工确认同样的 4 处修复。
2. stats schema 已变（新增 `prediction_hits`/`prefetch_dropped`/`prediction_resident_rate`，runtime 块为旧别名），MTP 的 stats 解析/checker 与 `--mtp-stats-out` 合并逻辑需适配；W5 内置 MTP smoke 在 857 已通过（§4），可作为 rebase 后对照。
3. W8 既有结论继续有效：W8-01 端到端未提速、W8-02 多会话 sid/借用池生命周期 embedded 前必修、W8-03 teardown fence（与本报告 W9-04/§3.1 同族）、W8-05/06/07。
4. MTP draft `blk.40` 私有 QSA/MoE 路径是否依赖 W7-06 硬编码（`qwen4_gpu_runtime.cpp:35` 的 `blk.40.` 过滤）将在其提交后专项核对；tentative COW rollback 语义与动态 ModelConfig 为下一阶段审核重点。

---

## 7. 复现与产物索引

- 本报告：`docs/reports/W9_BASELINE_AUDIT_20261228.md`
- 套件：`docs/reports/perf_runs/20261228_030120_857d691_full/`（`metrics.json`、`report.md`、7× run 目录、`regression_w5_857/` 回归日志副本）
- 物理探针：`docs/reports/perf_runs/vram_probe_20261228_030629/`
- 基线快照：`engine/tests/perf/baselines/857d691_fresh_metrics.json` / `857d691_fresh_report.md`
- 工具（本线新增/增强，未改引擎源码）：`engine/tests/perf/run_perf.sh`、`perf_metrics.py`（新增顶层 `expert.cumulative` 解析、strict-lifecycle-v2/legacy 双 schema 自适应、漏斗/驻留率/槽位聚合与 markdown 行；旧 044 套件回放验证为 `legacy-overlap`，数值不变）、`vram_peak_probe.sh`、`README.md`
- 对比基准（不可变）：`docs/reports/perf_runs/20261228_021411_04408ad_full/`、`engine/tests/perf/baselines/04408ad_fresh_metrics.json`
- 卫生：套件后 `rocm-smi` VRAM=88,506,368 B；无 `shallow-infra-e` 残留；`:8080` 空闲；`/home/wpp/si-wt/.gpu_test.lock` 已释放。

---

## 附录 A：857d691 canonical 单 run 关键 stats（与 W5 回归互证，取自套件 r1 `stats.json`）

```json
{
  "expert": {"slots_per_layer": 102, "total_slots": 4080, "predictor_submits": 800,
    "cumulative": {"demand_hits": 4911, "demand_loads": 1489, "demand_hit_rate": 0.7673,
      "prefetch_hits": 472, "prefetch_loads": 2016, "prefetch_hit_rate": 0.2341,
      "prediction_hits": 6675, "prediction_resident_rate": 0.7680, "prefetch_dropped": 0,
      "evictions": 11, "evicted_next_predicted": 0,
      "h2d_bytes": 7308361728, "device_bytes": 9798181836},
    "predictor": {"submitted": 800, "consumed": 800, "published": 800,
      "compared": 6080, "hits": 3469, "dropped": 0, "thread_running": true}},
  "runtime.memory": {"usable_bytes": 16635482079, "reserve_bytes": 536870912,
    "pool_total_bytes": 11660644352, "used_bytes": 9798181836, "peak_bytes": 9798181836,
    "live_leases": 11837, "retired_leases": 19},
  "runtime.gpu": {"device_bytes_live": 2441626216, "device_bytes_peak": 2442627688,
    "h2d_bytes": 10093243208, "d2h_bytes": 1521224480, "copy_ops": 43660,
    "compute_ops": 10311, "host_syncs": 42589, "events_live": 323, "upload_count": 413},
  "qsa": {"queries": 200, "sparse_select_queries": 0, "cells_selected": 2100,
    "indexer_mode": "gpu-projected-with-dense-fast-path"},
  "gpu_chain": {"path": "w5-modular-gpu-chain", "modular_chain": true,
    "w4_expert_plans": 800, "w4_expert_launches": 800, "cpu_matvec_calls": 0}
}
```

> 注：`runtime.gpu.device_bytes_*`（约 2.44GB）是后端直接统计口径，与 `runtime.memory` 的 VramManager 池租约口径（9.80GB used / 10.86GB capacity）和 rocm-smi 物理口径（11.62GiB 峰值）三者记账范围不同，不可互相替代；物理显存以 rocm-smi 探针为准，池容量/租约以 VramManager 为准。
