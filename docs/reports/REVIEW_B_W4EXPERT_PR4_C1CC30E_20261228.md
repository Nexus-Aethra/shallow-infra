# B 线 PR #4（`gpu/w4-expert` → `main`）独立复审报告（D 线 gpu/gpu-audit）

- **复审 commit（PR HEAD，以实时 gh 为准）**：`c1cc30e1d898928659a4baa68c853e8fcf6ffbcd`（短 `c1cc30e`）
- **PR**：<https://github.com/Nexus-Aethra/shallow-infra/pull/4>，state=OPEN，MERGEABLE/CLEAN（base `a7c2f360285a9a3200d52290845e7614f2fe26f6`；13:40 复核时 main 已为 `c98d945`，GitHub 仍判 CLEAN）
- **提交序列**：`006c3dc`（feat w9b 阶段2）→ `a73f312`（docs/campaign/contract）→ `7205b43`（evictSlot 代际延迟回收，ASYNC-002 P0 清除）→ `c1cc30e`（门控证据）
- **复审隔离树**：`/home/wpp/si-wt/gpu-audit/.review-b2`（detached `c1cc30e`；`git archive HEAD engine/tests/perf | tar -x` 覆盖 D 线 harness，17 个 untracked 审核工具文件，**非候选内容**）
- **复审时间**：2026-12-28 13:17–13:55 CST；GPU 全程 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行，未启动 llama-server，未写其他 worktree，未 push/merge main
- **证据目录**：`docs/reports/perf_runs/20261228_1317_c1cc30e_b_pr4_review/`（W1–W5 日志+exit、两口径 W5 stats、两套 harness 三门 JSON/MD、静态扫描、PR 快照、卫生快照、驱动日志）

> **【2026-12-28 14:55 更新 · C2 纯拆分 delta 复审完成】** B 已推送纯拆分 commit **`2fbe23ecbcfda14321a8524a0d84637051d20046`**（PR #4 新 HEAD，38 files +28224/−480 为 PR 累计；C2 delta 本身仅 6 files +774/−706）。D 在隔离树 `.review-b2`（detached 已从 `c1cc30e` 移至 `2fbe23e`）完成 delta 复审：**🟢 C2 纯拆分 delta GO（可合并）**——43/43 顶层函数逐字搬移、代码行零增删（新独有 8 行全部为模块注释）、5 个 TU 最大 370 行、include/花括号/源列表/链接完整；W4 500/802 checks、W5 默认与 `SI_W5_EXPERT_ASYNC_DEMAND=1` 两口径均 rc0，计数与 `c1cc30e` 逐项一致，测后卫生回 90,603,520 B/KFD=0/:8080 free。详见 **§11**。
>
> **合并状态提醒（14:52 实时 gh + 只读 merge-tree）**：main 已前进至 **`ab515785c5d7a4f15e564ad64e6f17c19345c64f`**（A PR #3 已合并），PR #4 实时 **mergeable=CONFLICTING / mergeStateStatus=DIRTY**；`git merge-tree --write-tree 2fbe23e ab51578` 显示**唯一内容冲突为 `engine/tests/check_w5_stats.py`**（B 的 W9 守恒断言 × A 的 W7 sync 断言，需做并集；C 的 MTP 断言已在 c98d945 基线内），引擎 .cpp/.hpp 无冲突。PR #4 整体仍沿用 §1 的 🟡 CONDITIONAL GO 分期口径：**C2 行数债本次清偿**，C3 合并树联合 W5 集成验证待 B merge main `ab51578` 解冲突后在 GPU 独占下执行。
>
> **【2026-12-28 16:25 更新 · C3 最终合并树独立集成复核完成】** B 已合入 origin/main `48baab3`（含 E PR#5），PR #4 最终 HEAD **`2ecd87cc35e9d61c3c489dcbfcce012d4d077808`** 经 gh 核验 **MERGEABLE/CLEAN**。D 在全局 flock 独占下干净重跑 W1–W4 + W5 默认/`SI_W5_EXPERT_ASYNC_DEMAND=1` 双口径，六步全部 rc=0、`W5_TESTS: ALL PASSED`：W7 守恒（10629→6162，reasons 求和守恒、fallbacks=0）、async demand 阻塞等待 428.113ms/4467 同步 → 0、blocking_loads 1489→0、async finalized 1489、wait_events 4467、eviction marker=11/host_drained=0、MTP cleanup events=140、ids/text 逐字一致、双口径字节/峰值零漂移；静态扫描 43 条（P0×2 存量 ASYNC-001/P1×21/P2×20），**ASYNC-002 已净消除**；卫生 VRAM 全程 90,603,520 B/KFD 空/:8080 free。**最终结论：🟢 GO（仅余阶段 3 存量条件，无 PR #4 合并阻断）**。完整报告：[`REVIEW_B_PR4_C3_2ECD87C_20261228.md`](REVIEW_B_PR4_C3_2ECD87C_20261228.md)；证据 `perf_runs/20261228_1525_2ecd87c_b_pr4_c3_review/`。

---

## 1. 最终结论

# 🟡 CONDITIONAL GO（阶段 2 增量可合并；**不是异步门 GO**；A2 异步 demand 不得默认翻转）

> **C2 delta（`2fbe23e`）复审结论：🟢 GO —— 纯代码搬移、无行为改动，详见 §11。** 本 §1 的 CONDITIONAL GO 针对 PR #4 整体（C1 存量 P0×2 分期债务 + C3 合并树集成验证）；C2 的 900 行硬上限债已由本次拆分清偿，不改变 C1/C3 条件。

**核心判断**：PR #4 相对基线 `a7c2f36` **未引入任何新的 P0/P1 缺陷**，并净消除 1 个存量 P0（ASYNC-002 `evictSlot` 宿主排空，`7205b43`）；默认配置下 canonical 运行时指标与冻结基线**逐项完全一致**（host_syncs 42589、events 323/140、H2D/D2H 字节、ids/文本 sha 全部相同），证明默认关路径零行为漂移；`SI_W5_EXPERT_ASYNC_DEMAND=1` 口径下 demand 阻塞同步精确下降 4467（=3×1489）、blocking_loads=0、等待 0ms、1489 槽全部 finalize，eviction 宿主排空保持 0，容量门双口径 PASS、VRAM/事件斜率/卫生全过。

**异步门 `gate_async` 两口径均 FAIL，但剩余 FAIL 全部可归因于 a7c2 存量问题与分期范围，而非本 PR 回归**：

1. **静态 P0×2（两口径都 FAIL，flag 不影响静态扫描）**：
   - `engine/expert_slot_pool.cpp:394` —— 遗留 `issueExpertLoad(demand=true)` 三矩阵 `eventSync`+`broker_.poll()`（a7c2 `expert_slot_pool.cpp:311` 存量，行号漂移 +83）；`SI_W5_EXPERT_ASYNC_DEMAND=1` 已绕过，**默认关仍走旧阻塞路径**。
   - `engine/expert_cache.cpp:232` —— `planLayer` demand-pin Loading 排空 `eventSync` 循环 + `broker_.poll()`（a7c2 `expert_cache.cpp:144` 存量，漂移 +88）；async 口径实测 `demand_pin_drain_syncs=0`、`demand_pin_drain_wait_ns=0`（未触发）。
2. **默认关运行时 demand 行 FAIL**（99.267 阻塞 sync/token、稳态等待 15.80 ms/token、steady=531）：这是 flag 默认关、旧同步路径的**预期连续性表现**，PR body 与阶段计划均声明待阶段 3 翻转默认后消除；async 口径这些行全部 PASS。
3. 其余为 WARN：`expert_broker_batch_poll=518`（34.53/token，软限 ≤2）、demand miss 99.27/token（TopKArgmax 假预测器质量项，非正确性）、P1×52/P2×14 静态清单。

### 合并前置条件（建议 Main 确认，非新增代码返工）

- **C1（分期口径书面确认）**：Main 明确接受「P0×2 为 a7c2 存量、属阶段 3 首项 blocker，本 PR 为阶段 2 + evict 修复增量」；在 P0×2 清零并复跑异步门转绿前，**不得将 `SI_W5_EXPERT_ASYNC_DEMAND` 翻为默认开**，不得对外宣称 W10 异步门 GO。PR body「阶段 3 剩余 blocker」第 1、2 条已登记 file:line 与顺序，建议 Main 在合并评论中确认。
- **C2（900 行硬上限处置）**：`engine/expert_slot_pool.cpp` 实测 **999 行**（a7c2=656 → `006c3dc`=995 → `c1cc30e`=999，本 PR 净 +4），超 900 硬上限 99 行；超限在阶段 2 提交 `006c3dc` 已存在，非 `7205b43` 引入。D 评估：**非运行时阻断**（功能/测试/卫生充分，本次仅 +4 行），但须记 P2 技术债并在**阶段 3 收口前**提交纯拆分 commit（lease/evict、slot_map、stats 三块，目标 <900 行）；若 Main 将 900 行视为合并硬门禁，则本 PR 需先补拆分再合并。
- **C3（合并树集成验证，C 已合 main `c98d945`）**：PR #4 与 PR #2 都修改 `engine/tests/check_w5_stats.py`（C +31 行 MTP 断言、B +97 行 W9 守恒断言）与 `engine/tests/run_w5_tests.sh`（C +4 行 `--mtp-gpu` 冒烟；B 未改该脚本）。GitHub 对 `c98d945` 判 MERGEABLE/CLEAN（hunk 不重叠，可自动合并），但**语义联合**需在 Main 合并后于合并树跑一次完整 W5：C 的 `W5_MTP_GPU_OK` 与 B 的新增守恒断言（漏斗恒等式、async 生命周期、H2D 分相、runtime/ec 一致性）须同时通过。D 可在合并后应要求复审该集成结果。

> 若 Main 对本 PR 采用「异步门必须全绿才合」的硬口径，则结论应为 **NO-GO（待 P0×2 修复）**；D 的专业判断是：P0×2 为存量且 A2 已以 flag-gated 方式给出绕过实现、默认路径零漂移、eviction P0 已修，按项目既定的阶段 2/阶段 3 分期，**CONDITIONAL GO 是与证据匹配的口径**，最终由 Main 裁定。

---

## 2. PR 元数据、提交结构与 diff 合理性

- 33 files，**+27,772/−96**；其中 `docs/reports/async_gate_milestone/` 门控 JSON/MD 证据 **+25,140 行（占 90.5%）**，最大单文件 `evict_gate_async.json`/`gate_a2_async_on.json` 各 6,877 行。引擎/测试代码净增约 2.6k 行。
- 引擎改动仅 B 所有权文件：`engine_runtime.cpp`（stats 块）、`expert_cache.cpp/.hpp`、`expert_slot_pool.cpp`、`predictor_bridge.cpp/.hpp`、4 个测试文件、`check_w5_stats.py`、`perf/a2_validate.sh`+`b_*.sh/.py`。**未改** A 独占的 `qwen4_moe.cpp`、`gpu_runner.*`、`qwen4_qsa/gdn/hc/ple/*`、`gpu_hip.cpp`、`vram_plan_builder.cpp`、`qwen4_gpu_runtime.cpp`（已用 `git diff --name-only` 核实）。
- `docs/reports/w9_b_runs/` 下 B 工作树的 **32 个未跟踪 run 原始目录确认未入 PR**（PR 仅含 29 行 `W9B_campaign_summary.md`）；`build/`、`__pycache__`、日志均未入库。
- **PR body 非空**：实时 `gh pr view 4` 拉取为 **5,495 字符**（含 4 commits 说明、7205b43 方案、W4/W5 验证、5-run 数据表、D parser 结果、7 项阶段 3 blocker、兼容性边界）。若此前看到「body 为空」应为更早时间点的缓存状态。
- 流程建议（P3，不阻断）：2.5 万行机器生成 JSON 证据建议改放 `gpu/gpu-audit` 证据目录或制品库，PR 内只留摘要 MD 与可复现命令，降低 review 噪声与仓库膨胀。
- 提交卫生：未发现 `docs/SSH.md`、build 产物、`w9_b_runs/` 未跟踪目录被纳入。

---

## 3. 代码复审（行号均为 `c1cc30e` 树，已用 `git show c1cc30e:<file>` 复核）

### 3.1 `7205b43` evictSlot 代际延迟回收（ASYNC-002 修复）—— 安全，D 独立判断通过

**新路径**（`engine/expert_cache.cpp:139-197`：`planLayer`（定义于 :117）内的 `evictSlot` lambda；marker 块在 :174-191）：

1. `computeMarker()` 在 **compute 流**记录标记（:177）；返回 0 或 `eventWaitCopy(marker)` 失败即 **throw（fail-closed，无 host eventSync/poll 回退，:178-184）**。
2. copy 流 `hipStreamWaitEvent` 等待该 marker 后，替换 H2D 在同一 copy 流 FIFO 排在 wait 之后 —— 关闭「旧专家仍被在途 compute 读取 / 新 H2D 覆盖」的 hazard；marker 句柄入队后立即 `eventRelease`（:189，copy 流持有事件至 wait 完成，句柄释放不等于流等待失效）。
3. `broker_.deactivate ×3`（:186-188）仅做租约状态归一（Active→Ready，使重载的 `beginLoad Ready|Reserved→Loading` 合法）；**不 releaseSlot、不清 lease id、不 poll、不 eventSync**。
4. 三个 `FixedSlot` 租约按稳定槽位生命周期保留；`issueExpertLoad`（`expert_slot_pool.cpp:296` 起，复用分支在 :312 附近）对非零 lease id 跳过 acquire，复用并对三矩阵 `broker_.tag(layer,-1,expert)` 刷新标签，指针偏移校验仍在。
5. 计数：`evict_async_markers++`（`expert_cache.cpp:191`）经 `GlobalStats es` 序列化（`engine_runtime.cpp:706` 与 :796）进入 async/v1 `eviction.async_marker_count`；`host_drained_count = evict_host_drain_syncs + evict_host_drain_polls`（`engine_runtime.cpp:753-754`，输出于 :795-799），新路径两者恒 0。

**流序与先例核查**：

- `gpu_compute_marker`（`engine/gpu_hip.cpp:377`）在 compute 流 record；`gpu_event_wait_copy`（`engine/gpu_hip.cpp:390`）为 copy 流 `hipStreamWaitEvent` 薄封装；与 `page_manager.cpp:270-271`、`:578-579` 的「marker→waitCopy，wait 由 copy 流保留」既有模式完全同款。
- 被 evict 的 victim 不是当前层选中专家，eviction 发生在该层 MoE 发射前的 plan 阶段；marker 覆盖此前所有已入队 compute，当前层不会读 victim；跨 token 由流序保证，不依赖宿主时序。
- 内容代际 `ESlot.generation` 在 demand/prefetch 两条 admission 路径（`expert_cache.cpp:277`、`:356`）各 `++`，新访问器 `slotContentGeneration()`（`:383`）；`slotLeaseGeneration()`（`expert_slot_pool.cpp:927-934`）VRAM 模式返回 `broker_.manager()->generation(lease_gate)`（租约代际，现跨 evict 稳定），mock 模式返回 ESlot 代际。**两个 generation 访问器仅测试调用**（`test_vram_w4_integration.cpp:671-696`、`test_expert_cache.cpp:481-490`），engine 无调用方；slot_map 为整表每步上传，不按 generation 做 stale 判定。hpp 注释中关于 stale 检测的表述偏设计意图，建议后续文档注明「当前仅测试/观测使用」（P3）。
- 测试：新增 `test_expert_evict_deferred_reclaim`（`test_vram_w4_integration.cpp:1051`，注册于 `:1205`，44 checks）用 OrderBackend 断言 marker→waitCopy 同 event→ordered release→H2D 在其后、`sync` 记录不存在、evictions=1/marker=1/host_drained/polls/syncs=0、三矩阵 lease id 与 evict 前完全相同、旧槽位清空、`endStep` 后 Ready 且槽内 128B 字节与 tier 一致（memcmp）。原测试 #7 的 `gen_after > gen_before` 断言正确更新为「租约 id 与 manager generation 稳定 + content generation 递增」，属语义适配而非弱化。
- 析构路径 `~ExpertCache`（`expert_slot_pool.cpp:115` 起）保留 fence 0 租约释放前的双流 idle 同步（:132，P2 ASYNC-007），仅 teardown，不在热路径，可接受。

### 3.2 A2 async demand lease 流：flag-gated 默认关 + 三阶段收尾（`SI_W5_EXPERT_ASYNC_DEMAND`）

- **默认关核实**：`expert_slot_pool.cpp:104-109` 仅当 env 存在且首字符为 `1/t/T/o/O` 才置 `cfg_.async_demand_loads=true`；无 env 时结构体默认 false。`drainDemandLoads()` 首行 `if (!cfg_.async_demand_loads) return 0;`（`:535`），默认关 `endStep` 行为与旧路径字节级一致（实测 host_syncs 42589 逐项相同）。
- **等待路径** `waitForCompute(layer)`（`:504-530`）：对 Loading 槽事件先 `gpu_event_wait_compute`（compute 流等待，非宿主阻塞）；仅当流等待 API 失败才回退 `eventSync`，事件未知则 throw（fail-closed，W7-08）。
- **收尾 `drainDemandLoads(layer=-1)`**（`:532-623`）三阶段：
  1. 收集 `demand_async` 槽；对 copy 事件 `eventReady` 探测，仅未就绪才 `eventSync` 并记录 `demand_miss_wait_*`（正常路径 compute fence 已先于 `endStep`，事件已完成，不阻塞）；
  2. **恰好一次** `broker_.poll()` 全局 sweep（`batch_poll_calls_++`，W9-02 sweep 风暴规避），事件句柄在此阶段全部有效（注释说明 release 后 `eventReady` 对已释放句柄返回 false 会使租约卡 LOADING）；
  3. 释放 copy 事件，按 legacy 账本书写 Ready→Active→Ready（activate 失败 fail-closed throw），清 `demand_async/compute_wait_armed`，`demand_async_finalized++`。
- **`endStep()`**（定义 `expert_slot_pool.cpp:628`，:630 调 `drainDemandLoads(-1)`）先 drain 再做 InUse 槽 deactivate；生产调用点为 A 独占的 `engine/qwen4_moe.cpp:182`（**B 未改该文件**，钩子为既有）。当前为每层调用（40 层×20 forward=800 次），故 async 口径出现 518 次有 pending 的批量 poll（34.5/token，WARN）；PR body 已登记待 A 提供 token 边界 `drainDemandLoads(-1)` 钩子 + setPrefillMode 相位信号后收敛为每 token 一次（协调消息 6fdb81b4）。
- **slot_map 异步上传**：`flushSlotMapAsync`（`:650`，调用点 `qwen4_moe.cpp:152`）与 `flushSlotMapAsyncFenced`（`:671`）；`:656`/`:686`/`:696` 的 eventSync 均在 ring/容量反压分支（P2 ASYNC-007），非每步必发；`ensureAssignmentCapacity`（`:754`，`:773` 容量增长 drain，失败 throw）为容量增长路径。
- **新增 eventSync 站点定性**：`expert_slot_pool.cpp` eventSync 计数 a7c2=4 → c1cc30e=10，逐站点归类为：析构 teardown（:132/:145）、遗留 demand 热路径 P0（:394）、async 流等待 API 失败兜底（:520）、drain 未就绪兜底（:573）、slot_map ring 反压（:656/:686/:696）、assignment 容量增长（:773/:775）。**没有任何新增的无条件 decode 热路径宿主同步**；实测默认口径总 sync 数与基线相同、async 口径净降 4467，与代码定性一致。`expert_cache.cpp` eventSync 3→2（删除 evict 两处，保留 :232 P0）。

### 3.3 W9-01/02/03/09 覆盖核对

- **W9-01（runtime schema 对齐）**：`check_w5_stats.py` 新增强断言——`runtime.ec` 与顶层 `expert.cumulative` 头条计数一致、`total_slots==slots_per_layer×num_layers`、predictor dropped 别名一致、H2D 分相 `prefill+decode==total`、漏斗恒等式 `candidates==hits+loads+dropped+throttled` 且 throttle 分项求和闭合；W5 两口径均通过（`W5_TESTS: ALL PASSED`），无弱化。
- **W9-02（poll 仪表与去重）**：`layer_poll_calls/global_poll_calls/global_poll_ns` 全量上报（默认 run 800/800/371.9ms）；`SI_W5_EXPERT_POLL_DEDUP=1` 为独立开关（`expert_slot_pool.cpp:100-103`，默认关），B 自测 global_poll 800→20，D 未重复该开关批次（父任务未要求，列为可选复测）。
- **W9-03（teardown/容量 fail-closed）**：析构双流 idle 守卫（`:115-145`）、assignment 容量 drain 失败 throw（`:773-776`）、async lease activate 失败 throw（drain phase3）；`test_w7_expert_sync.cpp` 含 W9-03 容量失败用例（如 :216 注释）。
- **W9-09（prefill 节流）**：`prefetch_candidates/throttled/throttled_prefill/cap/watermark` 计数与漏斗闭合断言就位；B 自报单 rep 收益（prefill 中位 −32.7%、demand 1489→1659、evict 11→5、H2D 7.31→6.53GB），**D 本批未复跑 W9-09 档位**（父任务指定默认 + ASYNC=1 两口径）；PR body 与 W9B_REPORT §6 已诚实标注「单 rep，需 ≥3 rep 复测后重标阈值」，D 认可该登记，不据此给性能结论。

### 3.4 事件生命周期 / 双缓冲 / ring 抽查

- 事件句柄归属清晰：ExpertCache/ExpertSlotPool 持有 map/assign/compute 事件；evict marker 入队即 release（copy 流保活）；drain phase2 期间事件必须存活（代码注释与 `eventReady` 语义一致），phase3 统一 release；W5 cleanup `events_live=140` 两口径一致，容量门 N=1/8/20/32/36 cleanup 事件恒为 140（slope=0），无泄漏斜率。
- slot_map/assignment 为整表上传 + ring 反压 drain（`:650-700`、`:754-782`），双缓冲/围栏由既有 broker 与 `flushSlotMapAsyncFenced` 承担；本 PR 未改 memory 层与 `vram_lease.*`。
- 未发现 use-after-free、release 后等待、跨流方向错误（本 PR 只新增 compute→copy 的 waitCopy 方向，不涉及 A 线 d952e14 修复的 copy-stream wait 引用回收竞态；B 树不含 A 事件池）。

---

## 4. 异步静态扫描（D 当前版 `check_async_blocking.py`，schema `shallow-infra-async-static/v1`）

扫描命令：`python3 engine/tests/perf/check_async_blocking.py --repo .review-b2 --json-out <EV>/b2_static.json --md-out <EV>/b2_static.md`

| 版本 | 总计 | P0 | P1 | P2 |
|---|---:|---:|---:|---:|
| a7c2f36 基线（D 冻结 `baselines/a7c2f36_async_static.json`，63 条） | 63 | **3** | 52 | 8 |
| **c1cc30e（本 PR）** | 68 | **2** | **52** | 14 |
| 变化 | +5 | **−1**（ASYNC-002 evictSlot 消除） | **0**（文件分布逐项相同） | +6（ASYNC-007×5 净增 + ASYNC-005×1 等，多为新反压/兜底站点） |

- 本 PR P0 仅 2 条，均为 ASYNC-001，位置与 PR body 登记一致（`expert_slot_pool.cpp:394`、`expert_cache.cpp:232`）；a7c2 同名发现位于 :311/:144，**属存量**。
- P1×52 分布（与 a7c2 完全一致，零新增）：`qwen4_moe.cpp` 15、`qwen4_qsa.cpp` 12、`qwen4_gdn.cpp` 10、`qwen4_hc.cpp` 9、`qwen4_ple.cpp` 5、`qwen4_expert_cache.cpp` 1（`ASYNC-004 :18` TopKArgmaxPredictor 构造，**B 未修改该文件**）。
  - ⚠️ PR body 称「P1×52（全部 A 独占 `qwen4_*.cpp`）」**表述不精确**：51 条在 A 线 qwen4 内核文件，另 1 条在 `engine/qwen4_expert_cache.cpp:18`（既有、本 PR 未触碰）。建议更正为「51 条 A 线内核文件 + 1 条既有预测器构造」。
- P2×14：ASYNC-007×13（`expert_slot_pool.cpp:132,145,422,463,493,520,573,594,656,686,696,773,782`，析构/容量/反压/兜底类）+ ASYNC-005×1（`qwen4_moe.cpp:147`，A 文件）。
- 本树无 ASYNC-008/009 命中（C 线 MTP adapter 专属规则/站点不在 B 基点 a7c2 内）；`untracked_count=17` 为 D harness 覆盖层，68 条 findings 经校验**全部位于候选 tracked 文件**（0 条落在 untracked 审核工具上），`git_head=c1cc30e…`、`git_dirty=false`。

---

## 5. 独立 GPU 实测（flock 串行；证据目录同 §头）

### 5.1 候选自带 W1–W4（`run_w1_tests.sh` … `run_w4_tests.sh`，均 rc=0）

| 套件 | 结果（D 独立复跑） |
|---|---|
| W1 | `test_vram_residency: OK (55 checks)`；device_backend、gemm_ops、moe_grouped 及负向参数拒绝用例全 OK |
| W2 | `ALL W2 INDEXER TESTS PASSED (total_fail_before=0)`、`ALL W2 ATTENTION TESTS PASSED`、`W2 TESTS PASSED` |
| W3 | `test_gpu_moe: checks=38 failures=0 max_abs=2.384186e-07`；`test_gpu_ple: checks=70 failures=0 max_abs=4.768372e-07`；测后进程/端口检查 OK；`W3 TESTS PASSED` |
| W4 | page_manager **207**、expert_cache **153**、predictor_bridge **86**、**vram_w4_integration 500 checks OK**（含新增 evict 延迟回收 44 checks）、w7_expert_sync **802**；`W4_TESTS: ALL PASSED` |

### 5.2 候选自带 W5 两口径（`run_w5_tests.sh`，均 rc=0，`W5_TESTS: ALL PASSED`）

固定负载：Qwen4-35B-A3B-UD-Q4_K_XL，`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu`；EXPECTED_IDS `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`。

| 指标（canonical 主 run） | 默认关（`w5_def`） | `SI_W5_EXPERT_ASYNC_DEMAND=1`（`w5_async`） | a7c2 冻结基线 `a7c2f36_fresh_metrics.json` |
|---|---:|---:|---:|
| 退出 / 结论 | rc=0 ALL PASSED | rc=0 ALL PASSED | — |
| ids / 文本 sha16 | 精确一致 / `264a18a0c0e4c3ef` | 精确一致 / `264a18a0c0e4c3ef` | 同 |
| `gpu.host_syncs` | **42,589** | **38,122**（−4,467 = 3×1,489 精确闭合） | 42,589 |
| `gpu.events_live`（运行期 / cleanup） | 323 / **140** | 323 / **140** | 323 / 140 |
| `gpu.h2d_bytes` | 10,093,243,208 | 10,093,243,208 | 10,093,243,208 |
| `gpu.d2h_bytes` | 1,521,224,480 | 1,521,224,480 | 1,521,224,480 |
| expert H2D（累计） | 7,308,361,728 | 7,308,361,728 | 7,308,361,728 |
| demand loads / hits | 1489 / 4911 | 1489 / 4911 | 1489 / 4911 |
| demand blocking_loads / async_loads / finalized | 1489 / 0 / 0 | **0 / 1489 / 1489** | 1489（旧路径） |
| demand wait（total/steady, ms） | 415.928 / 250.073（steady=531） | **0 / 0（steady=0，max 0）** | — |
| async wait_events（3×loads） | 0 | **4,467** | — |
| evictions / `evict_async_markers` | 11 / **11** | 11 / **11** | evict=11（旧排空路径） |
| eviction host_drained / host_syncs / host_polls | **0 / 0 / 0** | **0 / 0 / 0** | 旧路径有 drain（B 自报 22 polls，D 未在 a7c2 复跑该计数器，标注为 B 数据） |
| prefetch hits/loads/yield | 472/2016/**0.234127** | 472/2016/**0.234127** | 472/2016/0.234127 |
| `global_poll_calls` / ns | 800 / 371,902,711 | 800 / 314,083,891（另有 batch_poll=518） | — |
| `layer_poll_calls` | 800 | 800 | — |
| `PLUGIN_PATH_HARNESS_PASS` | ids=16，compute_ops=10860 | 同（harness 行随 W5 输出） | — |
| CPU MTP 冒烟（`W5_MTP_STATS_OK`，非 C 的 GPU MTP） | ids 一致，rounds=10/accepted=7 | ids 一致（其 host_syncs 53,598→49,062，−4,536=3×1512 同样闭合） | a7c2 即有该 CPU 冒烟 |

- 两口径 `check_w5_stats.py` 新断言全部通过（含 async 生命周期 `finalized>=loads`、`wait_events>=3×loads`、默认关 async 计数全零、漏斗/分相/一致性）。
- W5 自带测后卫生：两口径 `rocm_before/after` VRAM 均为 **90,603,520 B**、`OK: No KFD PIDs currently running`、`:8080` 未监听、无残留 engine。
- 说明：B 树基点为 a7c2，**不含 C 线 `--mtp-gpu` GPU MTP 冒烟**（C 的 `W5_MTP_GPU_OK` 属 PR #2，已在 `c98d945` 合入 main）；B 的 W5 中 MTP 段为 a7c2 既有 CPU MTP 路径。

### 5.3 D harness 双口径三门（`run_perf.sh --capacity-gate --async-gate`，含冻结 ref 与 D 检查器）

驱动：`/tmp/b2_review/b2_harness.sh`（setsid PID 559493）；每阶段 `run_perf.sh` 自 flock，未外层套锁。套件退出码 2 为门控 FAIL 的预期非零（非崩溃），门控文件 `gate_*.json/.md/.exit` 齐备。

#### 5.3.1 容量门 `gate_capacity`：**PASS（两口径均 PASS，exit=0）**

| 行 | 默认关 | ASYNC=1 | 门限 |
|---|---|---|---|
| 物理 VRAM 峰值（1Hz 探针 n=36） | **11.347 GiB**（peak 11619.1 MiB，16 samples） | **11.347 GiB**（11619.3 MiB，15 samples） | ≤14 GiB |
| cleanup `events_live` 斜率（n=1/8/20/32/36） | slope=**+0.0000/tok**，range=0，values=[140×5] | 同 | \|slope\|≤0.1、range≤2 |
| 专家池槽位硬顶 | 120 pools×102，max_total=12764@n36 | 同 | 每池≤102 |
| cleanup lease 结构上限 | max=12,764@n36 | 同 | ≤13,224 |
| 末段 lease 斜率（填充期观察，不判 FAIL） | n32→n36 +6.75/tok，expert 12132→12159/12240（未双端到顶，不构成泄漏证据） | 同 | 观察项 |
| decode 时延中位 | 392.2 ms（ref 399.3，−1.8%） | **378.0 ms（−5.3%）** | 回落 ≤+10% |
| 每 forward host_syncs | 2129（=ref，+0.0%） | **1906（−10.5%）** | ≤+5%（改善不判 FAIL） |
| 每 forward H2D / D2H | 5.047e8 / 7.606e7 B（=ref） | 同（字节不变，仅同步减少） | ≤+5% |
| 每 forward demand load / eviction | 74.45 / 0.55（=ref） | 同 | +15% / +20% |
| canonical ids 确定性 | 3 reps cross-rep same + expected match | 同 | 逐 token 一致 |
| 套件后 VRAM 回基线 | **delta=0 B（0.0 MiB）** | **delta=0 B** | ≤256 MiB |

容量序列还给出精确闭合：cap_n1 def host_syncs=12,781 vs async=9,907，差 **2,874=3×958 demand loads**；cap_n8 26,869 vs 23,074，差 **3,795=3×1,265**（每 demand 三矩阵同步）。

#### 5.3.2 异步门 `gate_async`：**FAIL（两口径）**

**默认关 `harness_def`**：FAIL 项为 ①静态 P0×2；②decode 阻塞类 host_syncs/token=**99.267**（1489/15，明细 `expert_demand_load=1489`，evict/slotmap/other=0）；③稳态 demand 等待 steady=531、15.8049 ms/token（阈值 ≤1）。PASS 项：logits 边界 0、eviction 排空 **host_drained=0/marker=11/wait=0**、H2D decode 464.65 MiB/tok vs ref 641.71（−27.6%，粗上界口径）、yield=0.2341、events slope=0、TPS **2.550** vs 2.500（+2.0%）、ids、VRAM 峰与 delta。

**ASYNC=1 `harness_async`**：运行时阻塞行**全部 PASS**——decode 阻塞类 **0.000/token**（0/15；host-visible 合计 34.533/tok 全部为 broker batch poll）、稳态 demand **steady=0/blocking=0/async=1489/wait=0ms**、eviction **0/11/0**、logits 0、TPS **2.646**（+5.8%）、H2D/yield/events/ids/VRAM 全 PASS；唯一 FAIL 为**静态 P0×2**（代码扫描与 flag 无关）；WARN：batch poll **34.533/token（518 次，软限 2）**、demand miss 99.27/token（预测器质量）、P1×52/P2×14 静态清单。

#### 5.3.3 旧 W6 门 `gate_old_w6`：FAIL（预期，且与 B 无关的存量连续）

两口径均 FAIL，仅两行：`VRAM 峰值=9.798e9 B`、`cleanup 残留 lease=1.108e4`；其余 decode 时延/host_syncs/H2D/D2H/demand/eviction/event=140 全 PASS。**D 在 B 之前的 A 线快照 `20261228_1254_ab_stage2_review/a_d952e14/harness/gate_old_w6.json` 中取到完全相同的两个 FAIL（9.798e9 / 1.108e4）**，且 a7c2 冻结 metrics 记录 `memory_peak_bytes=9,798,181,836`、`live_leases_cleanup=11,077`（B 为 11,080，run 间 ±3 噪声）。该门使用 04408ad 旧容量阈值，早于 W9 专家池（4080 槽/12240 租约）设计；现行容量门（§5.3.1，结构上限 13,224、逐池归还、14GiB 物理峰）已 PASS。**判定为过期阈值的已知 FAIL，非本 PR 回归**；建议阶段 3 用 W9 口径替换/归档 old_w6 门（P3）。

### 5.4 测后卫生（`hygiene/99_final.txt`，13:46:11）

```
VRAM Total Used Memory (B): 90603520
KFD []
:8080 free
no-engine
```

- 整套 B 实测期间多次快照：W5 两口径自测前后均 90,603,520 B、KFD 空；harness 套件 VRAM delta=0；最终快照干净。
- 13:38 曾捕获 1,755,828,224 B/KFD pid 556261，经 `/proc/<pid>/cwd+cmdline` 归因确认为 **A 线 `merge_regression.sh`（PID 546696）的并发 W5 引擎瞬时进程**（非 B 残留、非 llama-server），该进程随后正常退出；D 未杀任何他线进程。E 线 agent 同期在 config-clean 编译 helper（CPU，未占 GPU 锁）。
- 锁：所有候选脚本自 flock，D 驱动未外层套锁；排队期间未强抢。

---

## 6. before/after 指标汇总（D 独立实测）

| 维度 | before（a7c2 冻结 / 旧快照） | B 默认关 | B ASYNC=1 | 判定 |
|---|---:|---:|---:|---|
| 静态 P0 | 3 | **2** | 2（flag 不改变扫描） | 净 −1（evictSlot ASYNC-002） |
| 静态 P1 / P2 | 52 / 8 | 52 / 14 | 52 / 14 | P1 零新增；P2 +6 为新兜底/反压站点 |
| canonical host_syncs | 42,589 | 42,589（零漂移） | 38,122（−10.5%/forward） | 默认不变；async 精确下降 |
| demand 宿主阻塞 | 1489 loads（3 sync/load，4467） | 同（默认关旧路径） | **0 blocking，0 wait ms，1489 finalized** | A2 目标达成（flag-gated） |
| eviction 宿主排空 | 旧路径 eventSync+2 poll/evict（B 自报 22 polls/run） | **0 drained / 0 sync / 0 poll / 11 marker** | 同 | 7205b43 目标达成 |
| events_live run/cleanup | 323/140 | 323/140 | 323/140 | 无泄漏 |
| events cleanup 斜率（n sweep） | 未在旧门覆盖 | **0.0000/tok，range 0** | 同 | PASS |
| H2D/D2H 总字节 | 10,093,243,208 / 1,521,224,480 | 逐项相同 | 逐项相同（async 仅改同步方式） | 无流量回归 |
| 预取 yield | 0.234127 | 0.234127 | 0.234127 | 不变（预测器未改） |
| TPS（D harness，ref 2.500） | 2.500 | 2.550（+2.0%） | 2.646（+5.8%） | PASS（门限 −10%） |
| decode 中位时延（ref 399.3ms） | 399.3 | 392.2（−1.8%） | 378.0（−5.3%） | PASS |
| 物理 VRAM 峰值 | 11.347 GiB（a7c2 provenance 12,182,163,456 B） | 11.347 GiB | 11.347 GiB | ≤14 GiB PASS |
| 空闲 VRAM / KFD / :8080 / 残留 | 90,603,520 B / 0 / free / 无 | 同 | 同 | 卫生 PASS |
| ids/文本正确性 | 固定 sha16 | 一致 | 一致 | 异步化不影响正确性 |
| W1–W4 / W5 | — | 全 rc0 | 全 rc0 | PASS |

---

## 7. 缺陷与遗留清单（file:line，c1cc30e）

### 7.1 阻断异步门 GO / 默认翻转的 P0（存量，阶段 3 必须清零；**不阻断本阶段 2 PR 合并，待 Main 按 C1 确认分期**）

1. **P0 ASYNC-001** `engine/expert_slot_pool.cpp:394`（`ExpertCache::issueExpertLoad(demand=true)` 三矩阵 `be_->eventSync(ev)` + `:399 broker_.poll()`）：默认关 demand miss 仍每 miss 3 次宿主同步（本 run 4467 次、415.9ms total）；`SI_W5_EXPERT_ASYNC_DEMAND=1` 走 `waitForCompute`+`drainDemandLoads` 已绕过（blocking=0）。阶段 3 翻转默认并删除旧块后关闭。
2. **P0 ASYNC-001** `engine/expert_cache.cpp:232`（`planLayer` demand-pin Loading 排空：`:231-235` `eventSync` 循环 + `:237` `broker_.poll()`；async 分支在 :206-224 提前跳过该 legacy 块）：async 口径实测不触发（pin_drain_syncs=0），默认关仍为阻塞点；待 async 成为默认后删旧块。

### 7.2 本 PR 引入的 P1：无

- P1×52 与 a7c2 文件分布、数量逐项相同（§4），无新增逐层同步/host-probs 边界缺陷。

### 7.3 P2 / 技术债（建议阶段 3 收口，不阻断本次合并）

1. **行数硬上限**：`engine/expert_slot_pool.cpp` **999 行** > 900（a7c2 656 → 阶段2 995 → 本 PR 999）；建议拆分为 lease/eviction、slot_map/assignment、stats 三文件，阶段 3 收口前完成。`engine/expert_cache.cpp` 389 行（健康）。
2. `expert_slot_pool.cpp` ASYNC-007×13（:132,:145,:422,:463,:493,:520,:573,:594,:656,:686,:696,:773,:782）：析构/容量增长/ring 反压/失败兜底同步，需在阶段 3 逐一标注「非热路径」或继续异步化；其中 :520/:573 为 async 生命周期的 fail-closed 兜底（实测 0 命中）。
3. `expert_broker_batch_poll=518`（34.53/token，软限 ≤2 WARN）：`endStep()` 当前在 `qwen4_moe.cpp:182` 每层调用；待 A 提供 token 边界钩子与 setPrefillMode 相位信号后收敛为每 token 一次（PR body 遗留 #3）。
4. demand miss 99.27/token（目标 ≈10）：TopKArgmax 假预测器质量问题，依赖 21M MLP CPU sidecar + probs 异步 D2H ring + confidence gate（PR body 遗留 #4）；只影响性能，不影响正确性。
5. `events_live_slope` 在 W5 单套件内为 null（需 cap_n* 探针）；D 容量门已用 N=1..36 sweep 独立补测 slope=0，建议 B 在 W5 脚本内固化该探针。
6. W9-09 节流组与 conf0.05 档为单 rep，需 ≥3 rep 复测后重标阈值（PR body 遗留 #7）。
7. `docs/reports/async_gate_milestone/` 25,140 行机器生成 JSON 入库（流程项，见 §2）。

### 7.4 P3 文档/工具小问题（不阻断）

- PR body 称 `expert_slot_pool.cpp` 「已 1001 行，本次净 +6」；c1cc30e 实测 **999 行、相对 006c3dc 净 +4**（相对 a7c2 +343）。建议更正计数口径（可能含工作树未跟踪改动或统计命令差异）。
- PR body 称 P1×52「全部 A 独占 `qwen4_*.cpp`」；实际 51 条在 A 线 qwen4 内核文件，1 条为 `engine/qwen4_expert_cache.cpp:18`（B 未改动的既有文件）。
- `engine/tests/perf/b_run_one.sh:14-16` 硬编码 `/home/wpp/si-wt/w4-expert`（ENGINE_BIN 默认值 :14、WT_ROOT :15、RUN_ROOT :16；另 :21-23/:26 硬编码 env.sh、helper 与模型路径），跨 worktree/机器不可直接复用（D 复审使用自有 harness，未受影响）；建议改 `$ROOT` 相对路径并支持环境变量覆盖。
- `slotContentGeneration()/slotLeaseGeneration()` 注释中 stale 检测表述偏设计意图，当前仅测试调用、engine 无消费方，建议注明。
- `gate_old_w6` 门的 VRAM/lease 两行阈值对 W9 专家池设计过期（存量 FAIL，见 §5.3.3），建议阶段 3 归档或更新阈值。

---

## 8. 与 PR body / B 自测数据的一致性核对

| B 自述（PR body / W9B_REPORT） | D 独立复跑 | 结论 |
|---|---|---|
| W4 全套 ALL PASSED，vram 集成 456→500 checks | rc=0，**500 checks OK**，另 page207/expert153/predictor86/w7 802 | ✅ 一致 |
| W5 ALL PASSED；默认 host_syncs=42589 逐项不变 | 42,589；events 323/140；H2D/D2H 与冻结基线逐项相同 | ✅ 一致 |
| ASYNC=1 host_syncs=38122（−4467=3×1489），blocking=0、wait=0、finalized=1489 | 完全一致；wait_events=4467 | ✅ 一致 |
| eviction host_drained=0/host_polls=0/host_syncs=0/async_marker=11 | W5 与 D async 门均为 0/0/0/11 | ✅ 一致 |
| 5/5 stdout sha16 `264a18a0c0e4c3ef`；cleanup events=140 | D 两口径 canonical 均一致，harness 3 reps cross-rep same | ✅ 一致 |
| VRAM 90,603,520 B / KFD=0 / :8080 free / 无残留 | W5 自测 + harness 套件 + 最终快照均一致 | ✅ 一致 |
| TPS 2.485（其 5-run 批次）vs ref 2.500（−0.6%） | D 批次 2.550（默认）/2.646（async），均在 +5.8% 内；差异来自批次机器负载/并发构建，门限 PASS 结论不变 | ✅ 结论一致，数值批次差异可解释 |
| H2D decode 366.83 MiB/tok（其 parser 口径） | D parser 464.65 MiB/tok vs ref 641.71（−27.6%）；口径/参考不同，均 PASS | ⚠️ 口径不同，建议统一报告字段 |
| 静态 P0 3→2，P1×52，P2×14 | 68=2/52/14，文件归属核实 | ✅ 一致（P1「全部 A 独占」表述需更正，见 §7.4） |
| 剩余 P0：expert_cache.cpp:232、expert_slot_pool.cpp:393 附近 | 精确为 :232 与 :394（行号小幅漂移） | ✅ 一致 |
| `expert_slot_pool.cpp` 1001 行 | 实测 999 行 | ⚠️ 小误差（§7.4） |
| `docs/reports/w9_b_runs/` 未跟踪产物未入库 | 核实未入 PR（仅 29 行 summary md） | ✅ 一致 |

---

## 9. 复现命令与证据索引

```bash
# 隔离树（只读候选）
git worktree add --detach /home/wpp/si-wt/gpu-audit/.review-b2 c1cc30e1d898928659a4baa68c853e8fcf6ffbcd
cd /home/wpp/si-wt/gpu-audit/.review-b2
git archive HEAD engine/tests/perf | tar -x   # 覆盖 D harness（untracked 审核工具）

# 静态（D 当前检查器）
python3 engine/tests/perf/check_async_blocking.py --repo . --json-out /tmp/b2_static.json --md-out /tmp/b2_static.md

# 候选套件（脚本自 flock -w 3600；勿外层套 flock）
bash engine/tests/run_w1_tests.sh; bash engine/tests/run_w2_tests.sh
bash engine/tests/run_w3_tests.sh; bash engine/tests/run_w4_tests.sh
bash engine/tests/run_w5_tests.sh
SI_W5_EXPERT_ASYNC_DEMAND=1 bash engine/tests/run_w5_tests.sh

# D harness 双口径（容量门 + 异步门 + 旧 W6 门；冻结 ref）
bash engine/tests/perf/run_perf.sh --capacity-gate --async-gate \
  --capacity-check engine/tests/perf/baselines/a7c2f36_fresh_metrics.json \
  --check engine/tests/perf/baselines/04408ad_fresh_metrics.json \
  --async-static-json <EV>/b2_static.json --async-repo . \
  --async-baseline engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \
  --out <EV>/harness_def
SI_W5_EXPERT_ASYNC_DEMAND=1 bash engine/tests/perf/run_perf.sh [同上参数] --out <EV>/harness_async
```

证据目录 `docs/reports/perf_runs/20261228_1317_c1cc30e_b_pr4_review/`：

- `pr4_view.json`（PR 元数据实时快照）、`b2_static.json/.md`（68 条扫描）
- `w1/ w2/ w3/ w4/`：各 `run.log`+`exit`
- `w5_def/`、`w5_async/`：`run.log`+`exit`+`w5-logs/`（`qwen_gpu_stats.json`、`qwen_gpu.out`、`rocm_before/after.txt`、`qwen_mtp_*`、插件 harness 日志）
- `harness_def/`、`harness_async/`：`gate_capacity.{json,md,exit}`（PASS/0）、`gate_async.{json,md,exit}`（FAIL/2）、`gate_old_w6.{json,md,exit}`（FAIL/2，存量）、`metrics.json`、`report.md`、`vram_probe/`、各 cap_n*/canonical*/once 子目录
- `hygiene/00_before.txt`、`after_w1..w5_async.txt`、`after_harness_*.txt`、`99_final.txt`
- `driver.log`（W1–W5 驱动，PID 541286）、`harness_driver.log`（harness 驱动，PID 559493）
- `pre_b_a_d952e14_gate_old_w6.json`（B 之前 A 快照的 old_w6 门，证明两个 FAIL 存量连续）

---

## 10. 复审签署

- 复审人：D 线独立审核 agent `s_000qvVYVupk`（分支 `gpu/gpu-audit`，只读候选树，未 push/merge main，未改其他 worktree）
- 复审 HEAD：`c1cc30e1d898928659a4baa68c853e8fcf6ffbcd`（PR #4，MERGEABLE/CLEAN，13:40 复核）
- 结论：**🟡 CONDITIONAL GO（阶段 2 增量）**——无本 PR 新增 P0/P1；eviction ASYNC-002 修复与 A2 flag-gated 异步 demand 经独立实测验证有效且默认零漂移；异步门整体仍 FAIL，剩余 P0×2 为 a7c2 存量阶段 3 blocker，须按 C1/C2/C3 处置；P2 行数债与 batch_poll 等 WARN 纳入阶段 3 跟踪。
- 待办：Main 确认分期口径与 900 行门禁解释；合并 `c98d945` 后做 C+B 检查器联合 W5 集成验证；A PR #3 新 HEAD、E PR #5 最终 HEAD 到达后另行独立复审。

---

## 11. C2 纯拆分 delta 复审（HEAD `2fbe23e`，2026-12-28 14:25–14:55 CST）

> 本节为 B 应 C2 行数债要求推送的纯拆分 commit 增量复审。隔离树 `.review-b2` 已 detached 移至 `2fbe23ecbcfda14321a8524a0d84637051d20046`；证据目录 `docs/reports/perf_runs/20261228_1425_2fbe23e_b_pr4_split_delta/`（下称 **EV_B2**）。

### 11.1 Delta 范围与行数达标

- commit `2fbe23e`「refactor(w9b): split expert_slot_pool.cpp into 5 modules (C2, no behavior change)」**仅 6 files，+774/−706**：`expert_slot_pool.cpp` 由 999 行拆为 5 个 TU，另 `engine/tests/run_w4_tests.sh` +4 行（W4_SRCS 登记新 TU）。无 `.hpp`、无其他源码/构建文件改动（`git show --stat` 核实）。
- 拆分后行数（`wc -l`，含注释/空行）：

| TU | 行数 | 职责（模块头注释） |
|---|---:|---|
| `expert_slot_pool.cpp` | **293** | 核心 `ExpertCache` 生命周期、配置、slot 池与查询 |
| `expert_slot_pool_load.cpp` | **370** | expert load、completion、poll、async-demand drain、endStep |
| `expert_slot_map.cpp` | **120** | 双缓冲 slot_map 上传与轮询 |
| `expert_assignment.cpp` | **151** | token assignment 缓冲与 GpuMoeGroupedArgs 构造 |
| `expert_slot_stats.cpp` | **129** | slot 内省与遥测聚合 |

最大 370 行，**全部 ≤370，远低于 900 行硬上限**；5 文件合计 1063 行（含拆分后重复的 include/模块头注释，净代码行不增，见 11.2）。

### 11.2 「纯搬移」静态证明（函数级 + 行级多重集）

D 编写 `/tmp/b2_split_audit.py`（输出存档 `EV_B2/split_audit.txt`），对 `c1cc30e:engine/expert_slot_pool.cpp`（999 行旧文件）与 `2fbe23e` 的 5 个新 TU 做两层比对：

1. **顶层函数级**：旧 43 个、新 43 个；**EXACT verbatim 43/43**；`MODIFIED 0`、`ADDED functions not in old: []`、`MISSING in new: []`。「重名」仅为两个 `ExpertCache::ExpertCache` 构造函数（拆分后分处 pool.cpp:27/60，对应默认/带参两个重载）与 const/非 const 两个 `pool()` 重载，均为预期。
2. **行级多重集**（排除 `#include`、namespace 开闭括号等骨架行）：**旧文件独有代码行 = 0**；新文件独有 8 行，**全部为注释**（4 行 `// Split from expert_slot_pool.cpp (C2 pure file split; no behavior change).` + 4 行模块说明头）。即无任何可执行代码增删改。
3. **完整性人工核查**：5 个新 TU 各自保留与旧文件相同的 8 个 `#include`；花括号配平（39/52/19/14/14 对，脚本统计）；所有函数仍是同一 `ExpertCache` 类成员（声明未动，无新增自由函数/extern 符号），跨 TU 调用经既有类声明链接。
4. **构建源列表**：`engine/tests/run_w4_tests.sh:55-59` 的 `W4_SRCS` 已完整登记 5 个 TU（pool/pool_load/slot_map/assignment/slot_stats 逐一在列）；`engine/build_engine.sh:54` 用 `for src in *.cpp` glob 自动收录全部新 TU；全仓无 CMake/Makefile/其他显式源文件列表遗漏（`grep -R expert_slot_pool` 核实）。W4/W5 全部编译链接并运行 rc0，反向证明无遗漏 include、无重复/缺失符号。

### 11.3 当前版静态检查器复扫（含 D 线扫描器修复）

- 复审中发现 D 线检查器 `engine/tests/perf/check_async_blocking.py` 的 ASYNC-001a/ASYNC-007 原硬编码单文件 `expert_slot_pool.cpp`，拆分后会漏报 12 条迁移到新 TU 的 finding；D 已在 **`849ea66`**（gpu/gpu-audit，审核工具修复，非候选内容）改为 `glob("expert_slot_pool*.cpp")` 并追加 `expert_slot_map.cpp/expert_assignment.cpp/expert_slot_stats.cpp`。
- 修复后对 `2fbe23e` 复扫（`EV_B2/b2split_static_fixed.json/.md`）：**68 条 = P0×2 / P1×52 / P2×14**（按规则 ASYNC-003×50、ASYNC-007×13、ASYNC-001×2、ASYNC-004×2、ASYNC-005×1；与 `c1cc30e` 的 68 条总数/严重度完全相同）。
- **忽略行号后 finding 语义多重集与 `c1cc30e` 的 `b2_static.json` 完全相等**：13 条仅文件/行号迁移，例如 P0 `issueExpertLoad` → `expert_slot_pool_load.cpp:117`；ASYNC-007 → `expert_slot_pool_load.cpp:145/186/216/243/296/317`、`expert_slot_map.cpp:25/55/65`、`expert_assignment.cpp:38/47`、`expert_slot_pool.cpp:132/145`（含 `applyEnvPolicy` 两处）。无新增、无消失、无严重度变化。

### 11.4 独立实测（隔离树 `.review-b2`，GPU 串行；完整日志 `EV_B2/`）

> 说明：本段三次 GPU 阶段由 B2 驱动串行发起；14:37–14:44 期间与 E PR#5 复审链存在一次并行调度事故，根因与影响边界见 §11.6；**B2 三个阶段的测试体均在候选脚本同一把 `flock` 内串行执行，rc0 结论不受影响**，且测后卫生全部回基线。

| 阶段 | 时间 | rc | 关键结果（D 独立解析 run.log 大 JSON） |
|---|---|---:|---|
| W4 | 14:29:11–14:32:32 | **0** | `test_vram_w4_integration: OK (500 checks)`；`test_w7_expert_sync: OK (802 checks)`；`W4_TESTS: ALL PASSED`（与 B 自述 500/802 一致；B 树 predictor_bridge 86 checks vs A/E 树 78，为分支基线差异，非本次 delta） |
| W5 默认 | 14:32:33–14:38:32 | **0** | canonical：`gpu.host_syncs=42589`、`events_live=323`、H2D `10,093,243,208`、D2H `1,521,224,480`、`expert_cache.h2d_bytes=7,308,361,728`、`runtime.memory.peak_bytes=9,798,181,836`、`gpu.device_bytes_peak=2,442,627,688`；ec demand_hits 4911/loads 1489、prefetch 472/2016、prediction_resident 6675、evictions 11、`evict_async_markers=11`、`host_drained_count=0`、`total_slots=4080`、`global_poll_calls=800`；默认旧路径 demand_miss blocking_loads=1489、wait_ms_total=422.627、steady 531（预期连续性表现）；ids/文本对拍 PASS、`PLUGIN_PATH_HARNESS_PASS ids=16 compute_ops=10860 w4_expert_plans=800 predictor_compared=6080 hits=3469 prefetch_loads=2016 qsa_queries=200 cpu_matvec_calls=0`；`W5_MTP_STATS_OK accepted7/0.70` 且 ids 一致；`W5_TESTS: ALL PASSED`（B 树基线早于 C，无 `W5_MTP_GPU_OK` 标记，属预期） |
| W5 `SI_W5_EXPERT_ASYNC_DEMAND=1` | 14:38:32–14:44:42 | **0** | canonical：**`host_syncs=38122`**（较默认 −4467 = 3×1489）、`events_live=323`、H2D/D2H/peak/slots 与默认逐项相同；`async_demand_loads=1489`、`async_finalized=1489`、`blocking_loads=0`、`demand_miss_wait_ms=0`、`async_demand_wait_events=4467`（事件等待调用数，非宿主阻塞）、`evict_async_markers=11`、`host_drained_count=0`、eviction host_syncs/polls=0、`expert_broker_batch_poll=518`；ids/文本/插件 harness/MTP stats 同样全 PASS；`W5_TESTS: ALL PASSED` |

- **卫生**：驱动每阶段后快照（`EV_B2/hygiene/`）：`after_w4.txt`、`after_w5_def.txt` 均为 **VRAM 90,603,520 B / KFD `[]` / :8080 free / no-engine**，settle 轮询 1×4s 即回基线；`after_w5_async.txt` 14:44:42 采样 VRAM 90,603,520 B、KFD `[]`、:8080 free（settle 4×4s 回基线）；`99_final.txt` 14:44:55 VRAM/KFD 回基线（其 pgrep 反拍到 E harness 引擎，系 §11.6 快照串扰）。
- **events 口径澄清**：B 自述「events140」对应 **cleanup 作用域 `cleanup_events_live=140`**（c1cc30e harness 容量门实测的池化/事件基线，见 §5.3 与 A/E 同门结果）；本次 W5 日志 canonical 大 JSON 的 `gpu.events_live=323` 是 runtime 全量存活事件口径，二者不矛盾；纯搬移不改变任一计数，且 W5 内置 `check_w5_stats.py` 全部断言通过。

### 11.5 与 B 自述及 PR body 的一致性

- B 自测「W4 500/802、W5 默认 ALL PASSED（host_syncs=42589/evict marker11/drained0/events140/ids）、ASYNC_DEMAND=1 ALL PASSED（host_syncs=38122/demand wait0/events140）、VRAM 90,603,520/KFD=0/:8080 空闲」经 D 独立复跑**全部属实**（events140 口径见 11.4 澄清）。
- PR body 已更正 P1×52 措辞（51 条 A 线 qwen4 文件 + 1 条 `qwen4_expert_cache.cpp:18`）与行数项；D 复核当前 PR body 与 §7.4 指出的差异已消除。
- C2 delta 未改任何测试断言、未改统计 schema、未改构建脚本除 W4_SRCS 外的内容；无新增二进制/产物入库。

### 11.6 并行调度事故与卫生假阴性的如实记录（含整改）

- **事故**：14:37:49–14:44:07 E PR#5 的 W5 与本 B2 链在同一台 MI50 上被 D 并行驱动。E W5 功能门全过但脚本 rc=1：卫生段单次 `rocm-smi` VRAM 采样 **5,473,435,648 B** 超阈值，且 `--showpids` 报 `foreign KFD PID 603971`（INFO 不置 rc，rc1  solely 来自 VRAM 阈值）。
- **根因（代码级，已定位）**：`engine/tests/run_w5_tests.sh` 的 `flock -w 3600 "$LOCK" bash -c '...'` 只包裹 **99–169 行测试体**；**171–227 行 hygiene（VRAM 阈值采样、`--showpids` foreign 分类、:8080/残留进程检查）在 flock 闭合引号（169 行）之外**。E 测试体结束即放锁，B2 async 随即获锁启动引擎（PID 603971），E 锁外卫生段恰在 B2 引擎分配/存活窗口采样，形成 foreign PID 与 VRAM 假超标。B2 驱动在锁外的卫生快照也反拍到 E harness 的 canonical 引擎（`after_w5_async.txt` 中 PID 604311/604312、`99_final.txt` 中 604463），属同一竞态的双向快照串扰；**两条链的 GPU 测试体均被同一把锁串行，无引擎并发计算，B2 三阶段 rc0 与 E 功能门结论有效**。
- **整改（执行 Main 14:48 指令）**：① D 线此后所有 review GPU 作业全局串行，同一时刻只跑一个 worktree 的 engine/测试，**外层 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 包住整个候选脚本（含卫生段）**，不再并行启动 E/B 或多测试脚本；② 实测 Linux 下外层 flock 与候选脚本内层 flock 对同一文件、经独立 open file description 会**互斥自锁**（`flock -w 2` 嵌套实验 inner rc=1 超时），故采用 `/tmp` 副本仅移除内层 `flock ... bash -c '` 包装行（测试体原样保留）、由外层 flock 持锁运行，副本与原脚本 `diff` 归档 EV；③ 不杀其他 agent（`config-clean` worktree 另有 E 线 PM3 链在跑，PID 604780 等，只读观察，待其结束）；④ 每阶段后确认 VRAM 90,603,520 B 量级、KFD `[]`、:8080 free、无残留 engine、锁释放；不启 llama-server。
- 该 hygiene 锁范围缺陷属**测试脚本编排问题（P3，非产品代码缺陷）**：建议后续把 171–227 行卫生段移入 flock 体内（或在卫生段前重新取锁），从根上消除跨链卫生误报；D 可在阶段 3 测试硬化时提交修复建议（不在 B PR 范围内夹带）。

### 11.7 合并状态、冲突预演与 C3 集成

- 14:52 `gh pr view 4`：HEAD 仍为 `2fbe23e`，`mergeable=CONFLICTING`、`mergeStateStatus=DIRTY`（main 已合入 A PR#3 `ab51578`）。
- 只读 `git merge-tree --write-tree --name-only 2fbe23e ab51578`（rc=1）：**唯一内容冲突 `engine/tests/check_w5_stats.py`**——B 的 W9 守恒/async 生命周期断言与 A 的 W7 sync 断言（`SI_W7_SYNC`/`W7_SYNC_OK` 统计）需做并集；C 的 MTP 断言已在 `c98d945` 基线中。`engine/qwen4_moe.cpp` 等 A 改动文件与 B 的 `expert_slot_pool*` 拆分**无内容冲突**（不同文件，自动合并）。
- 建议 B 侧操作：merge main `ab51578` → 手工合并 `check_w5_stats.py` 两组断言（保持各自断言不弱化）→ 独占 GPU 跑合并树完整 W5（默认 + `SI_W5_EXPERT_ASYNC_DEMAND=1`，并确认 A 的 W7 口径在合并树可用），即原 C3 集成验证；D 可应 Main 要求对集成结果做独立复审。

### 11.8 C2 delta 复审签署

- 复审人：D 线独立审核 agent `s_000qvVYVupk`；复审 HEAD `2fbe23ecbcfda14321a8524a0d84637051d20046`（PR #4 新 HEAD）。
- **结论：🟢 GO（C2 纯拆分 delta 可合并）**——纯搬移证明充分（43/43 逐字、代码行零增删）、行数债清偿、源列表/链接完整、静态语义多重集不变、W4/W5 双口径独立复测全 rc0 且计数零漂移、测后卫生回基线。
- **PR #4 整体结论不变**：仍为 §1 的 **🟡 CONDITIONAL GO**——C1 存量 P0×2（`expert_slot_pool_load.cpp:117` ASYNC-001、`expert_cache.cpp:116/144` ASYNC-001/002，行号随拆分迁移）属阶段 3 清零项，不得默认翻转 `SI_W5_EXPERT_ASYNC_DEMAND`；C2 已闭环；C3 合并 `ab51578` 后集成 W5 为合并前置验证（唯一冲突 `check_w5_stats.py` 并集）。
- 测后状态（14:55）：D 自有 `.review-b2` 树无残留 engine；GPU 基线 90,603,520 B / KFD `[]` / :8080 free；D 未 push、未 merge main、未改其他 worktree。
