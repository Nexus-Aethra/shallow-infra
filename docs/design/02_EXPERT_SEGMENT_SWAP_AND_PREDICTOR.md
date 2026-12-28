# 02 · 专家段置换与预测器（Expert Segment Swap & Predictor）

- 状态：**设计评审稿 v0.1（2026-12-28，只读设计，未写实现代码、未编译、未跑 GPU）**
- 负责人：阶段 3 并行线 A（`s_000qbvj2luX`，专家段置换与预测器）；协调/合并：Main 与架构文档协调线（`o_000qvVYtl73`）
- 基线：`main@a1625bc4ed31d08f2be35aa57dd4572d6a905504`（PR #1–#5 合并后，2026-12-28）；本文件位于 worktree `/home/wpp/si-wt/expert-segment-design` · 分支 `gpu/design-expert-segment`
- 统一上下文：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`（以下简称**共享基线**，冲突时以共享基线与用户最新澄清为准）
- 上游/关联文档：`00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`（协调线）、`01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md`（显存分层/页池）、`03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md`（连续执行/设备路由）、`04_SYNC_D2H_INVENTORY_AND_HARD_FENCES.md`（同步债务）、`05_STATE_PAGING_KV_GDN_INDEXER.md`（状态分页）、`06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md`（验收门）
- **Superseded 关系**：本文取代/废止以下旧口径（仅作历史记录，不得再作为实现依据）：
  1. 旧阶段 3 P0-1「把 `issueExpertLoad(demand=true)` 默认路径改异步（ASYNC-001a）」——**方向停止**，worktree `/home/wpp/si-wt/stage3-p0-demand` 干净停在 `a1625bc`，无 commit/push/PR；新架构不是 demand 异步化，而是**取消 per-layer demand 请求**。
  2. `docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md` 的 A2「异步 demand miss」过渡契约（共享基线 §2、README §4 已标 superseded）。
  3. `docs/QWEN4_HIP_BACKEND_ANALYSIS.md` §2.5(6)「预测只是 hint，miss 仍由 demand 兜底」（共享基线 §2 已标 superseded）。
  4. 术语「模糊专家」：共享基线 §1.7 明确不再使用；**不做** rank9+ 替补 / skip+renorm 作为关键路径（见 §1.2、§4.3）。

---

## 0. 摘要（TL;DR）

1. **目标形态**：非专家参数固定常驻显存；专家 `gate/up/down` 权重按「一个 (layer, expert) 的三矩阵切片 = 一个粗粒度 segment group」进 per-layer 段槽池，物理池单份、**段表 generation 双缓冲**；CPU 预测器基于异步 D2H ring 中的 router probs（及历史）提前一 token 预测下一组专家，经 copy stream 把段 H2D 到 inactive/free 槽，token 边界经 compute marker/fence 发布 active generation。GPU 每 token 只读取 active 段表中的常驻专家，**不发起 miss 请求、不等待临时 H2D、不做 CPU 补救**。
2. **当前最大缺口不是「demand 阻塞怎么异步化」，而是「预取发出时机太晚 + 预测链路没接通」**：
   - 生产热路径在 `engine/qwen4_moe.cpp:123-124` 用 `submitHostProbs` 提交 host probs，而 probs 来自 `moe_route_w3` 在 `engine/qwen4_moe.cpp:27-33` 的 `downloadSync(reqs[3])`；已实现完整异步 D2H ring 的 `PredictorBridge::submitAsync`（`engine/predictor_bridge.cpp:170-229`）**全仓零调用方**（含测试，2026-12-28 grep 核验）。
   - 内置预测器只有 `TopKArgmaxPredictor`（`engine/predictor_bridge.hpp:89-95`，`parameterCount()=0`）；21.04M 参数 MLP sidecar 仅存于注释（`engine/predictor_bridge.hpp:82`）与离线归档，**引擎内不存在实现**。
   - 预测虽为「上一 token 同层」（`qwen4_moe.cpp:112` 先于 `:123` 提交读取 `latestLayer`），但 prefetch H2D 直到消费当层 `planLayer` 才发出（`engine/expert_cache.cpp:364`），随后 `waitForCompute` 对所有 Loading 槽武装 compute 等待（`expert_cache.cpp:378` → `expert_slot_pool_load.cpp:227-253`）——**预测提前量没有转化为搬运提前量，H2D 实际零 lead time**。
3. **97% 口径必须精确引用**：用户/共享基线所称「预测矩阵实测命中率 97%」可追溯到 predictor-fix 线**离线 v2 缓存回放**（`/home/wpp/si-wt/predictor-fix/docs/STATE.md:45,75`、`docs/ARCHITECTURE.md:40,1019,1095,2040`，下称 **[I7]**）：`unified_pred80`（H=0、全局 B=80、threshold=0.01、138 槽/层、MRU+touch）下 demand miss 9.28/token、**驻留命中率 97.10%**、上传 17.36 专家/token≈34.58 MiB、权重损失代理 2.358%。它**不是**预测模型 recall（同 checkpoint `ds_v2_p512_e30.pt` 的 val recall@8/16/32/50 = 0.5371/0.7164/0.8475/0.9057，WR@69=0.9452，[I7] `ARCHITECTURE.md:2040`），**不是** MI50/引擎运行时实测，**不是**无阻塞或 PPL/质量证据；且回放中的 9.28 miss/token 由 demand 上传补齐——新架构取消 demand 补救后，该覆盖口径必须用「纯预取」重新回放/实测（见 Q4）。
4. **引擎 W5 canonical 实测（main 同源，20 forwards，存档 `/tmp/m3_w5def_stats.json`、`/tmp/m3_w5async_stats.json`）**：默认口径 `host_syncs=10629`、reasons `[502,5640,20,0,4467,0,0,0]`，其中 demand 阻塞 `blocking_loads=1489`、`blocking_syncs=4467`（=1489×3 矩阵）、demand 等待 444.245 ms；`SI_W5_EXPERT_ASYNC_DEMAND=1` 口径 `host_syncs=6162`、reasons `[502,5640,20,0,0,0,0,0]`、`async_loads=1489/wait_events=4467/finalized=1489`、`batch_poll=518`。两口径 ids/text 完全一致。strict prefetch yield=472/2016=**0.2341**；预测器 overlap=3469/6080≈57.1%；槽位 102/层×40=4080；专家层 H2D 7,308,361,728 B（全部标 decode，prefill=0）。
5. **最小切片建议**：P0 先落「段表 generation/lease 数据结构 + 异步 ring 接线 + 提前调度钩子 + 新准入路径（无 demand H2D/无 host sync、map 仅含 Ready/IN_USE）+ fail-closed + CPU 单测」，以 flag 门控、legacy 路径与 MTP 私有 cache 原样保留；P1 接真实 MLP sidecar、相位信号、设备侧段表消费与 token 边界 swap，并在 MTP 迁移后删除旧 demand 代码（清 ASYNC-001a/b）。

## 1. 目标与非目标

### 1.1 目标（对应共享基线 §1、§4.2）

1. **当前计算只用活跃常驻专家**：GPU grouped MoE 内核只从 active 段表读取 `(layer, expert) -> segment slot`；不存在 GPU→CPU 的 per-layer miss 请求、不存在 `planLayer` 内 demand H2D 补救、不存在消费当层的 host `eventSync`/`broker_.poll()` 阻塞（`engine/expert_slot_pool_load.cpp:113-138`、`engine/expert_cache.cpp:264-284` 为待废止的旧路径）。
2. **CPU 只做预测与提前置换**：预测器消费设备侧 router probs 的异步 D2H ring（`predictor_bridge.cpp:170`），输出下一 token/窗口每层候选；预取在 GPU 当前计算时间窗内异步 H2D 到非活跃段槽；CPU 不参与每层计算决策。
3. **粗粒度段置换 + 双缓冲代际隔离**：置换单位为专家段 group（gate/up/down 三切片），段表 active/inactive 双 generation；GPU 读冻结的 active generation，CPU 只写 inactive/free/可回收段；token 边界以 event/fence 切换；不淘汰 IN_USE/当前活跃/预测保护集。
4. **复用现有机制、灰度不破坏基线**：复用 `ExpertCache` 槽状态机（FREE/LOADING/READY/IN_USE）、三矩阵 lease（`expert_slot_pool_load.cpp:42-58`）、copy/compute 流与事件池、`expert_slot_map.cpp` 双 buffer、W7 sync pipeline、`check_w5_stats.py` 与 W5 脚本；legacy W4/W5/W7/MTP 门在 flag 关闭时逐字保持。
5. **动态几何与预算**：段大小、槽数、候选宽度、全局预算均来自运行时 `ModelSpec`/GGUF 元数据与 `shallow-infra-memory` 预算，不写死 Qwen4 几何（102 槽、256 专家、top-8、21.04M 等均为当前模型实测/离线值，仅作证据）。
6. **可观测与 fail-closed**：段 hole、预取命中/提前量、copy 重叠、代际切换、lease/事件泄漏全部设备侧/统计侧计数；任何流等待 API 失败不得静默回退 host sync 或跳过依赖。

### 1.2 非目标（本批/本设计不做）

1. **不做 demand-miss 异步化作为目标形态**：旧 P0-1（ASYNC-001a 改非阻塞）已废止；`async_demand_loads` 仅作为阶段 2 过渡开关保留到 P1 删除（§5）。
2. **不做 rank9+ 替补（rawsub）或 skip+renorm 作为关键路径**：外部真实 PPL 实验 [I8]（`/home/wpp/si-wt/predictor-fix/docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`，llama.cpp + 同模型，2026-12-26）显示均匀模拟 miss 下 rawsub 对 PPL 的破坏约为 skip+renorm 的 50–69%（3% miss：PPL 比 1.0261 vs 1.0527；7.5%：1.0728 vs 1.1054；20% 压力：1.2426 vs 1.3834），且为乐观上界（替补者默认全 256 可选、未计驻留）。本设计只保留内核现有 `-1` skip 作为**异常安全网与遥测来源**（§4.3），不实现重归一化/替补，不把质量代价方案放进默认路径。
3. **不做专家权重细粒度 VMM/页级置换**：不依赖 gfx906 HIP 硬件 VMM；专家只做 segment/slot 粗粒度双缓冲（共享基线 §1.5、D-002）。细粒度软件虚拟分页只用于运行时状态（GDN state、QSA KV、QSA indexer raw cache/pools/scores/cells），归 `01`/`05` 线，本文不重复设计。
4. **不做非专家参数分页**：embedding、attention/GDN 投影、shared expert、router、norm、head、PLE 常驻部分固定设备分配（共享基线 §1.5、D-003）。
5. **不重做连续执行/设备路由内核**：host 层循环、逐层 `downloadSync` 消除、设备侧 router/段表消费、MTP 回滚归 `03`/`04` 线；本文只定义专家段表与预测预取的接口契约和时序边界。
6. **本批不迁移 MTP 私有 cache**：MTP 是独立 `ExpertCache`（`engine/qwen4_mtp_gpu.cpp:167-201`，`broker=nullptr`，默认 `ExpertCacheConfig`），对 MTP 层 `planLayer(..., nullptr)` demand-only（`engine/qwen4_mtp_gpu_moe.cpp:28`），并在 `:66 waitForCompute`、`:78 gpu_compute_sync`、`:83 endStep` 收尾；本设计默认配置不改变其行为（§3.7）。
7. **不启动 llama-server、不读改 `docs/SSH.md`、不跑 GPU 测试于设计阶段**（本文件仅文档）。

### 1.3 术语与口径

- **segment / 段组**：一个 `(layer, expert)` 的 `gate_proj/up_proj/down_proj` 三个量化矩阵专家切片的逻辑集合；物理上对应三池各一个槽位与三条 lease。
- **generation**：段槽内容代际（沿用 `ESlot::generation`，`engine/expert_cache.cpp:278`、`:356`）与段表整体代际（active/inactive 表版本号）；发布时校验，防止旧 DMA 覆盖新表引用。
- **active/inactive 段表**：GPU 当前计算读 active；CPU 预取写 inactive 表与空闲槽，token 边界切换。
- **「97% 命中」**：特指 [I7] 离线缓存回放的**驻留命中率**（§0 第 3 点、§2.6），不得在 PR/报告中写成预测器 recall、运行时命中率或质量无损结论。
- **hole（段缺失）**：active 段表中某 top-k expert 无有效段（槽号 -1 或 generation 不匹配）；新架构下 hole 是必须被预取覆盖压到 0（或经批准的阈值）的异常/冷启动状态，**不是**触发 CPU 搬运的事件。

## 2. 现状证据（`main@a1625bc`，file:line 均可在该 commit 复核）

### 2.1 生产热路径时序（当前 = demand 补救模型）

`Qwen4Engine::Impl::run_w4_routed_experts`（`engine/qwen4_moe.cpp`）每层顺序：

1. `moe_route_w3`（`qwen4_moe.cpp:6-36`）：设备 router 内核 `gpu_moe_router_f32(..., renorm=true)`（`:17-21`，选择后归一化，**不是**缺专家补归一化）；随后 `downloadSync(reqs[3])` 把 probs/ids/weights 同步到 host（`:27-33`），host 向量 `route.probs/experts/weights` 在 `:23-26` resize。
2. `latestLayer(il, forecast)` 读上一 token 预测（`qwen4_moe.cpp:112`）；`evaluateActualExperts` 做反馈统计（`:122`，实现 `engine/predictor_bridge.cpp:407-424`）；`submitHostProbs(...)` 提交当前 token probs（`:123-124`）。
3. `cache->poll(il)`（`:141`）→ `cache->planLayer(il, current, predicted)`（`:142`，返回值 `(void)plan` 未用于决策，`:143`）。
4. `setAssignmentsDevice` D2D 上传 ids/weights（`:146`；实现 `engine/expert_assignment.cpp:95-113`）；`flushSlotMapAsync` 后 `waitComputePreferred` 等 map 事件（`:149-152`），assignment 事件同样等待（`:153-154`）。
5. `cache->waitForCompute(il)`（`:160`）；`buildMoeArgs`（`:166`；`expert_assignment.cpp:111-136`，`out.slot_map = p->map_dev[p->map_active]` 在 `:119`）；`gpu_moe_grouped`（`:168`）。
6. `moe_forward` 中 shared expert 再做一次 `downloadSync(out)`（`qwen4_moe.cpp:69`，调用点 `:215`），该边界 drain compute stream 后 `runtime_->experts()->endStep()`（`:221`）。

> 结论：每层至少 router 三缓冲 + shared expert 两次 host D2H 同步；专家 cache 决策仍在 host，且 demand 缺失会在步骤 3 内阻塞。连续执行/逐层同步消除属 `03`/`04` 线。

### 2.2 预测链路现状（`engine/predictor_bridge.*`、`engine/qwen4_expert_cache.cpp`）

| 事实 | 证据 |
|---|---|
| 异步 D2H SPSC ring 已实现：256 槽、`d2hAsync` 到专用 copy stream、事件 + state 0/1/2 发布、ring 满丢新不阻塞 | `predictor_bridge.hpp:49`；`predictor_bridge.cpp:170-229`（`d2hAsync` 在 `:213`，满环丢弃 `:177-181`，发布 `:219-224`） |
| `submitAsync` **零调用方**（engine/plugins 全量 grep，2026-12-28） | 定义 `predictor_bridge.cpp:170`；无任何 `submitAsync(` 调用 |
| 生产用 host 拷贝版 `submitHostProbs`（memcpy 进 ring，无 D2H 事件） | `predictor_bridge.cpp:231-257`（memcpy `:238`）；调用 `qwen4_moe.cpp:123-124` |
| 唯一内置预测器是逐 argmax：每层 partial_sort 取 top-k，`parameterCount()=0` | `predictor_bridge.cpp:52-70`；`predictor_bridge.hpp:89-95`；安装点 `qwen4_expert_cache.cpp:17-19` |
| 21.04M MLP sidecar 仅有接口注释名，无实现类 | `predictor_bridge.hpp:82`（`"MlpSidecarPredictor"` 注释）；`IProbabilityPredictor` 接口 `:62-75`（kind/parameterCount 钩子） |
| consumer 为 1ms 轮询线程；每处理一个 layer 槽就用**全量** `latest_probs_` 快照跑一次 predict 并整体 publish 双 buffer map | `predictor_bridge.hpp:52`（`consumer_poll_us=1000`）；`predictor_bridge.cpp:375-383`（线程）、`:269-354`（`eventReady` 轮询 `:285-289`、`latest_probs_[layer]` 整层替换 `:303`、快照 `:309`、predict `:311`、confidence 过滤 `:318`、publish `:338`）；`PredictionSlots::publish` `:27-33`、`PredictionSlots` 声明 `predictor_bridge.hpp:147-149` |
| 置信门控默认关（`min_confidence=0.0`，env `SI_W5_PREDICT_MIN_PROB`） | `predictor_bridge.hpp:58`；`predictor_bridge.cpp:79`；W5 实测 `confidence_filtered=0` |
| 运行时候选宽度 `predict_k=min(n_experts, top_k*2)=16`（模型派生，非写死）；PredictorBridge 与 ExpertCache 共享同一 `copy_backend_` | `engine_runtime.cpp:550-557`（`predict_k` 计算 `:553-555`，共享 backend `:556`）；`qwen4_expert_cache.cpp:11-13` 同口径兜底 |
| 预测时序：读取发生在提交当前 token probs **之前**，故每层读到的是上一 token 同层预测（严格一 token 滞后；consumer 滞后时更旧） | `qwen4_moe.cpp:112` vs `:123-124` |
| 反馈统计只在预测存在时比对，分母 6080 < 800 plans×8=6400 | `predictor_bridge.cpp:407-424`；W5 实测 `compared=6080/hits=3469/dropped=0` |

### 2.3 预取与 demand 强耦合（`engine/expert_cache.cpp`、`expert_slot_pool_load.cpp`）

`ExpertCache::planLayer`（`expert_cache.cpp:117-381`）当前把「消费当前 top-k（demand）」与「投机预取（prefetch）」混在一次 host 调用：

1. **demand 循环（`:196-285`）**：
   - 常驻且 `Loading && async_demand_loads`：pin=1、转 demand_async，跳过 host drain（`:206-225`，旧 A2 过渡分支）；
   - 常驻且 `Loading` 默认口径：**旧 pin-drain**：逐事件 `eventSync`（`:231`，计数 `demand_pin_drain_syncs`）+ `broker_.poll()`（`:239`）——扫描器 ASYNC-001b（`/tmp/p0_before.md:11` 定位 `expert_cache.cpp:232-237`）；
   - Ready：lease `activate`（`:244-248`）、转 `InUse/pins=1`（`:254-260`）；
   - **缺失**：`findFreeSlot`（`:264`）→ `chooseVictim(demand=true)`（`:265`）→ 无槽则 `skipped` 且 `current_slots=-1`（`:266-272`，内核 -1 契约）；否则 `evictSlot`（`:273`）、插表/generation++（`:275-281`）、`issueExpertLoad(demand=true)`（`:283`）。
2. **prefetch 循环（`:308-365`）**：候选来自 `predicted` 且排除当前集（`:309`、`:311`）；已常驻计 `prediction_hits`（`:313-324`，注意这是规划期驻留重叠，不是严格 yield）；相位 cap（`:329-337`）、空闲水印（`:339-343`，注释明言「为 demand admission 保留 headroom」）、`chooseVictim(demand=false)`（`:345-351`）、驱逐/插表（`:352-360`）、`issueExpertLoad(demand=false)`（`:364`）。
3. **map 重建无条件遍历全部 `resident`，包含仍 Loading 的预取槽**（`:368-371`）；随后 `waitForCompute(layer)`（`:378`）。
4. **`chooseVictim` 保护策略**（`:78-115`）：仅 `Ready && pins==0` 可淘汰（`:86`）；当前集永不淘汰（`:88`）；prefetch 不淘汰预测集（`:90`）；**demand 在无其他受害者时可淘汰下一预测专家**（`:91`，`allow_evict_next_predicted` 默认 true，`expert_cache.hpp:71`）；默认排序为「预测保护置后 → LRU `last_used_step` → 槽号」（`:104-113`），另有自定义 policy 钩子（`:96-102`）。
5. **`issueExpertLoad`（`expert_slot_pool_load.cpp:19-139`）**：三矩阵 lease 首次获取并保留（`:42-58`）；`events.clear()` 后逐矩阵 `h2dAsync`（`:60-93`）；demand+flag 走非阻塞分支（`:95-107`，pins=1/Loading/`demand_async`/`demand_async_loads++` 后 return）；**默认 demand 走阻塞分支**：`for ev: eventSync(ev); demand_blocking_syncs++`（`:116-120`）、`eventRelease`（`:119`）、`broker_.poll()`（`:122`）、等待计时（`:123-128`）、三 lease `activate`（`:129-133`）、`InUse/pins=1`（`:134`）；prefetch 走 `Loading`（`:136-138`）。
6. **完成/等待/收尾**：`completeSlot` 释放事件并 `broker_.poll()`（`:141-148`）；`pollPoolSlots` 对 `demand_async` 槽跳过回收（`:150-207`，`:158` 附近）；`waitForCompute` 对所有 Loading 槽 `eventWaitCompute`（`:227-242`），**失败时静默降级 host `eventSync`**（`:243-249`，仅 event 未知才 throw）；`drainDemandLoads` 仅 flag 开时工作（`:260` 早返回），三阶段为就绪探测 host sync（`:288-311`）、单次批量 `broker_.poll()` + `batch_poll_calls_++`（`:316-319`）、释放事件并 activate/deactivate 后 `Ready/pins=0/finalized++`（`:325-347`）；`endStep` 先 `drainDemandLoads(-1)` 再把全部 InUse 置 Ready（`:351-368`）。
7. **相位信号未接线**：`setPrefillMode`（`expert_cache.cpp:66`；配置 `expert_cache.hpp:73-95`；env `expert_slot_pool.cpp:94-99`）在生产代码无调用方（仅测试），`engine_runtime.cpp:742` 注释承认「until the A-line setPrefillMode phase signal is wired ... every forward labeled decode」；W5 实测 `h2d_bytes_prefill=0`、`h2d_bytes_decode=7,308,361,728`。

### 2.4 段表/map/assignment/kernel 现状

- **map 双 buffer 已存在但仍是 host 构建、每层上传**：`flushSlotMapAsync` 用 `map_dev[1-map_active]`（`expert_slot_map.cpp:19-38`），目标 buffer 未完成时忙等 `eventSync`（`:23-27`，计 `slotmap_drain_syncs`）；fenced 版本 `flushSlotMapAsyncFenced` 用 `eventWaitCopy(compute_event)` 排序，等待失败 **fail-closed throw**（`:40-79`，`:52-58`），无 consumer marker 时保留 legacy host drain（`:62-70`）。
- **assignment 设备侧化已部分完成**：`setAssignmentsDevice` 把 ids/weights `d2dAsync` 到 `tok_exp_dev/tok_w_dev`（`expert_assignment.cpp:95-113`）；`buildMoeArgs` 组装三池基址、active `slot_map`、token 数组、类型、stride（`:111-136`）。
- **kernel 对缺专家是「静默丢弃」且不重归一化**：`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_moe_grouped.cpp:54-57`：`expert<0 || >=n_experts` return、`slot<0 || >=n_slots` return；权重在 `:60` 取原始 `token_weights[assign]`；down 矩阵 `atomicAdd(out_t+r, d*weight)`（`:92`）。即 hole assignment 对输出贡献为 0，其余专家权重不补归一化，输出尺度会缩小。router 侧 `renorm=true`（`qwen4_moe.cpp:17-21`；实现 `gfx906_moe_ops_kernels.cpp:32-70`）只归一化 top-k 选中权重，与缺专家无关。CPU mock 测试已覆盖 `-1 hole skip`（`engine/tests/test_moe_grouped.cpp:156-206`，注意该测试在插件测试目录）。
- **专家 host 源与步长**：`qwen4_expert_cache.cpp:33-43` 绑定 gate/up/down 张量与 `expert_slice_bytes`；`expert_slice_bytes = dims[1] * row_bytes()`（`:62-64`），host 专家指针 `base + e*stride`（`:66-69`）。
- **量化块元数据运行时可读**：`engine/quant.hpp:60-84`：Q8_0 block 32 elems/34 B，Q4_K/Q5_K/Q6_K 均 256 elems、block bytes 144/176/210；`type_row_bytes` 校验列数必须被 block elems 整除（`:86-91`）。当前模型目录 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/`（2 个 GGUF 分片 24,719,106,144 + 11,520,258,240 B，另有 BF16 mmproj 902,822,144 B）；`vram_plan_builder.hpp:68-70` 注释说明真实 Qwen4 为 Q4_K gate/up + Q5_K down，**具体类型以运行时 GGUF/`selectExpertWeightType`（`engine_runtime.cpp:106`）为准，禁止写死**。

### 2.5 槽位预算与显存

- 预算入口 `engine/vram_plan_builder.hpp:58-62`：`expert_slots_per_layer>0` 固定；否则 `expert_pool_budget_bytes=0` 时自动取固定池之后剩余的 **45%、上限 8 GiB**；`engine/vram_plan_builder.cpp:136` 单专家字节 `2*gate_up_slot_bytes + down_slot_bytes`，`:258-305` 按总预算除以逐层字节和得每层层槽数，且校验 `slots >= moe.top_k`（`:262`）。
- 运行时透传 `ec.slots_per_layer = plan_.expert_slots_per_layer`（`engine_runtime.cpp:543`）。W5 实测 **102 槽/层 × 40 层 = 4080 槽**（stats `expert.slots_per_layer/total_slots`）；这与离线 [I7] 回放的 138 槽/层（约 5,520 槽、10.742 GiB，旧 llama-server 口径，`predictor-fix/docs/STATE.md:31`）不是同一预算，禁止混用。
- 实测专家层 H2D 7,308,361,728 B /（1489 demand + 2016 prefetch = 3505 次专家装载）≈ **2,085,125 B/专家次（≈1.988 MiB）**，与 [I7] 1.9922 MiB/专家互证；该值随量化类型/几何变化，仅作容量估算。
- 空闲/稳态 VRAM 验收基线 **90,603,520 B**（阶段 2 实测，W5 脚本内旧注释空闲基线 88,506,368 B、容差 +256 MiB，`run_w5_tests.sh:173-176`）；`runtime.gpu.events_live=323`，cleanup 快照 `cleanup.gpu.events_live=140`（`/tmp/m3_w5async_stats.json`）。

### 2.6 实测数字与来源（不得跨口径比较）

| 指标 | 默认口径（不带 ASYNC flag，W5 脚本默认） | `SI_W5_EXPERT_ASYNC_DEMAND=1` | 来源 |
|---|---:|---:|---|
| `runtime.gpu.host_syncs` | **10629** | **6162** | `/tmp/m3_w5def_stats.json`、`/tmp/m3_w5async_stats.json`（PR#4 合并树，引擎内容同 a1625bc） |
| reasons 八桶 `[OTHER,CHAIN,TOKEN,MOE_ASSIGN,DEMAND_MISS,INIT,TEARDOWN,COPY]` | `[502,5640,20,0,4467,0,0,0]` | `[502,5640,20,0,0,0,0,0]` | 同上；桶定义 `engine/gpu_sync_pipeline.hpp:30-38` |
| `sync_pipeline.compute_waits` / `wait_fallbacks` / `boundary_syncs` / `tokens` | 1600 / 0 / 20 / 20 | 1600 / 0 / 20 / 20 | 同上（20 forwards = 40 层×20 plans） |
| demand_hits / demand_loads | 4911 / **1489**（合计 6400=800×8） | 4911 / 1489 | `expert.cumulative` |
| `demand_blocking_loads` / `demand_blocking_syncs` | 1489 / **4467**（=1489×3） | 0 / 0 | `runtime.async.demand_miss`、`b_line_counters` |
| demand 等待总时长 / steady 531 次 | **444.245 ms** / 286.169 ms | 0（异步 wait_events=4467，finalized=1489，wait_slots=0） | `runtime.async.demand_miss` |
| prefetch_loads / strict prefetch_hits / **yield** | 2016 / 472 / **0.2341** | 同左 | `expert.cumulative`、`runtime.async.prefetch` |
| prediction_hits / candidates / dropped / throttled | 6675（由 8691−2016−0−0 闭合）/ 8691 / 0 / 0 | 同左 | `runtime.expert_cache`（闭合式见 `expert_cache.hpp:167-173`） |
| evictions / evict_async_markers / skipped | 11 / 11 / 0 | 同左 | 同上 |
| `batch_poll_calls` | 0 | 518 | `runtime.async.b_line_counters` |
| slot_map / assignment uploads；layer/global poll | 800 / 800；800 / 800 | 同左 | `runtime.expert_cache` |
| predictor submitted/consumed/published；compared/hits | 800/800/800；6080/3469（≈57.1%） | 同左 | `expert.predictor` |
| 事件 | `events_live=323`，cleanup=140 | 323 / 140 | `runtime.gpu` / `cleanup.gpu` |
| 离线 [I7] 驻留命中率（**非运行时**） | — | **97.10%**（miss 9.28/token，17.36 专家/token≈34.58 MiB，代理权重损失 2.358%；无预取 3.58%；H=69 半分区 2.79%；槽寿命≈322 token） | predictor-fix 线 `docs/STATE.md:45,75`、`docs/ARCHITECTURE.md:1095,2040` |
| 离线 [I7] MLP recall（**模型质量口径**） | — | recall@8/16/32/50 = 0.5371/0.7164/0.8475/0.9057；WR@69=0.9452；checkpoint 21.04M 参数/84,279,593 B，sha256 `61450772…a3e3` | `docs/STATE.md:73`、`ARCHITECTURE.md:2040` |

> 说明：`host_syncs` 从 10629→6162 的 4467 差值恰好等于 demand 阻塞事件数，证明 async flag 只移除了 demand host sync；**它不是新架构的最终值**。新架构取消 demand 后，cache 侧在 async=1 基础上的 host_sync 增量下降空间很小（4467 已移除）；剩余 `[502,5640,20,0,…]` 主要是 router/shared/PLE/QSA/GDN 等 `downloadSync` 链（`03`/`04` 线账本），不得在本线虚报 host_sync 降幅。

### 2.7 差距排序（按 hot-path 阻塞/耦合程度）

1. **demand miss 同步阻塞循环 + broker poll**（`expert_slot_pool_load.cpp:116-122`，默认 4467 sync/444 ms；ASYNC-001a）——架构上废止，不是异步化。
2. **预取零提前量 + 消费当层 `waitForCompute` 武装所有 Loading**（`expert_cache.cpp:364,378`；`expert_slot_pool_load.cpp:227-242`），且等待失败静默 host sync 回退（`:243-249`，违反 fail-closed 方向）。
3. **预测链路未接通**：`submitAsync` 闲置、生产走 host probs 同步下载（`qwen4_moe.cpp:27-33,123`）；argmax 非训练 MLP；一 token 滞后 + 1 ms consumer；候选宽度与离线 B=80 预算未打通。
4. **map 每层 host 重建 + H2D（800 次/run）**，非 fenced 路径忙等（`expert_cache.cpp:368-371`；`expert_slot_map.cpp:23-27`）。
5. **demand/prefetch 槽位耦合**：demand 可驱逐 predicted（`expert_cache.cpp:91`）、watermark 为 demand 留头（`:339-343`）、Loading 常驻命中走 pin-drain（`:226-243`，ASYNC-001b）。
6. **相位信号缺失**：prefill/decode 不区分，节流/批量预取无法生效（§2.3-7）。
7. **kernel hole 静默 skip、无设备计数、无补归一化**（`gfx906_moe_grouped.cpp:55-57,92`）。
8. **MTP 私有 cache demand-only 且自带 `gpu_compute_sync`**（`qwen4_mtp_gpu_moe.cpp:28,66,78,83`；`qwen4_mtp_gpu.cpp:167-201`）。

## 3. 目标结构设计

### 3.1 显存分层与专家段布局

```text
HBM arena（shallow-infra-memory / VramManager，模型无关；预算与页池归 01 线）
├── 固定常驻区（不分页，D-003）
│   embedding、attention/GDN 投影、shared expert、router、norm、head、PLE 常驻部分、
│   激活 scratch/ring、router ids/weights/probs 设备缓冲、控制/事件池
├── Expert segment pool（本线；粗粒度段置换，D-002）
│   按层 × 三矩阵（gate/up/down）三个等长槽池；槽数由 vram_plan_builder 动态预算
│   （vram_plan_builder.hpp:58-62；vram_plan_builder.cpp:258-305），禁止写死 138/102
└── Runtime state paging（归 01/05 线，不在本池）
    GDN state、QSA KV pages、QSA indexer raw/pools/scores/cells
```

**段 group 物理布局（最小改动演进）**：

- 逻辑 `SegmentId = (layer, slot)`，一个段 group 持有 gate/up/down 三条 slot lease（沿用 `ESlot::lease_gate/up/down`，`expert_slot_pool_load.cpp:42-58`）。
- 物理上保持三矩阵分池（与 GGUF 三张张量、Q4_K gate/up + Q5_K down 的混合量化一致，`qwen4_expert_cache.cpp:28-42`）；槽步长=该层该矩阵专家切片字节（`qwen4_expert_cache.cpp:37-39,62-64`），天然按 quant block 对齐（`quant.hpp:86-91`）。
- **H2D 粒度 = 单个矩阵专家切片**（当前每专家 3 个 `h2dAsync`，`expert_slot_pool_load.cpp:61-83`）；不做 block/tile 级子段预取。若未来实测 H2D 描述符/调度开销显著，可在不改变逻辑段表的前提下增加「三切片连续 staging 合并」选项（开放问题 Q7），但不得要求 GGUF 张量在文件中相邻。
- 段池容量按「最坏量化类型」预留的现有策略保留（`expert_slot_pool_load.cpp:24-26` 注释），混合类型层可用 `gate_types_by_layer/down_types_by_layer` 精确化（`expert_cache.hpp:62-65`；`vram_plan_builder.hpp:64-67`）。
- 预算门禁：段池分配必须经 `shallow-infra-memory` 租约与剩余显存校验；槽位预算自动计算，**禁止** `top_k×2` 作为槽数默认（`top_k*2=16` 当前只是预测候选宽度，`engine_runtime.cpp:553-555`，二者不得混用）；显存不足时按 `chooseVictim` 保护集与水位策略减少预取，而不是分配失败或驱逐 IN_USE。

### 3.2 `ExpertSegmentTable`（段表 + 代际，设计草案）

新增（实现期建议拆 `engine/expert_segment_table.{hpp,cpp}`，单文件软 600–800、硬 900 行）：

```cpp
// 设计草案（非本批实现）：每层两张 generation 表，CPU shadow + device mirror。
struct SegmentEntry {
    int32_t slot;        // 三池共用槽号；-1 = 该 generation 无此专家段
    uint32_t gen;        // 段内容 generation（与 ESlot::generation 对齐）
    uint8_t  state;      // FREE/LOADING/READY/IN_USE（复用现有状态语义）
};
struct SegmentTableGeneration {
    uint32_t generation;
    std::vector<SegmentEntry> by_expert;   // [num_experts]
};
class ExpertSegmentTable {
public:
    // active 为 GPU 当前只读代；inactive 为 CPU 预取写代。
    const SegmentTableGeneration& active(int layer) const;   // 设备指针另存
    SegmentTableGeneration& inactive(int layer);
    // 预取完成且所有 H2D event ready 后，把 inactive 条目发布为候选代；
    // publishAtTokenBoundary(compute_marker_event) 在 copy stream 上排序，
    // 随后翻转 active 并把旧代标记为可回收（不得在 marker 完成前回收旧槽）。
    uint64_t publishAtTokenBoundary(int layer, uint64_t compute_marker);
    // 设备侧表缓冲（阶段一仍派生 int32 slot_map 兼容内核；阶段二直接给内核）。
    const int32_t* activeSlotMapDevice(int layer) const;
};
```

**与现有结构的关系（避免另起炉灶）**：

- 阶段一：`ExpertSegmentTable` 作为 `ExpertCache` 的代际/租约索引层；设备 `slot_map[num_experts]` 仍由 active 表派生并经 `expert_slot_map.cpp` 双 buffer 上传（`expert_assignment.cpp:119` 内核 ABI 不变，`gfx906_moe_grouped.cpp:56`）。
- 阶段二（与 `03` 线合并）：设备侧段表（含 generation）由内核直接查询，移除每层 host `map_host` 重建（`expert_cache.cpp:368-371`）与 800 次/run 的 map H2D；assignment ids/weights 同样设备侧消费（`03` 线）。
- 槽状态机、三矩阵 lease、`ESlot::generation`、`broker_.acquireSlot/beginLoad/activate/deactivate`（`expert_slot_pool_load.cpp:42-58,129-133,325-347`）继续作为物理槽权威；段表只保存「哪一代表把哪个 expert 映射到哪个 slot」，不复制 lease 状态。

### 3.3 双缓冲与 token 边界 swap 时序

```text
compute stream（GPU，连续 DAG，03 线目标）:
  token t:  L0 MoE grouped ──► L1 ──► ... ──► L39 ──► 共享专家/head/sampling
             只读 active gen g（slot_map/segment table 设备指针冻结）
copy stream（并行）:
  H2D 预测段 gate/up/down → inactive/free 槽（event 逐矩阵记录）
  段表小 H2D / generation index 发布（排在同层所有 H2D event 之后，FIFO）
predictor 线程:
  D2H ring probs(t,il) 完成 → MLP/argmax → 全量 publish forecast(t+1,il)
CPU 调度（compute 线程，安全点，不跨线程碰槽）:
  endStep(il)（qwen4_moe.cpp:221 现有钩子）或 token 末 sweep：
    读 latestLayer(il) → 对缺失且未在途的候选 issuePrefetch（仅 inactive/free）
token 边界:
  compute marker（token 末，替代逐层 host sync）
    └─ copy stream eventWaitCopy(marker)（模式同 expert_slot_map.cpp:52）
       → 发布 inactive 代 → 翻转 active → 旧代槽在 marker 完成后才可驱逐/回收
```

**关键不变量**：

1. **active 代在整个 token 的 40 层计算期间冻结**；CPU 不得修改 active 表条目，只能写 inactive 表与 FREE/READY 且 `pins==0` 的槽（`chooseVictim` 条件 `expert_cache.cpp:86`）。
2. **IN_USE/当前 top-k/预测保护集永不驱逐**；驱逐沿用 compute marker + copy wait 的 deferred eviction（现有 `evictSlot`/`evict_async_markers=11` 机制，`expert_cache.cpp:273,352`），marker 未完成前不得把槽复用于新 H2D。
3. **代际隔离**：槽被驱逐重载时 `generation++`（`expert_cache.cpp:278,356`）；段表发布只接纳「H2D event 已完成且 generation 匹配」的条目；旧代表引用的槽在旧 compute marker 退休前不得进入新代。
4. **map/段表 buffer 双写安全**：沿用 `map_active` 乒乓与 fence（`expert_slot_map.cpp:22-35,40-79`）；目标 buffer 仍被 compute 读取时，用 `eventWaitCopy(compute_event)` 排序而非 host `eventSync`（`:52-58` 已是 fail-closed 范式）。
5. **事件生命周期**：每个 H2D event 一次创建、一次 release（`completeSlot` `expert_slot_pool_load.cpp:141-148`；drain 阶段三 `:332-337`）；段表发布 event 独立池化复用；任何 throw 路径必须释放本次已创建 event 与 lease，禁止重复 release（参考 `expert_assignment.cpp:100-109` 的失败释放）。
6. **无 per-layer demand 回调**：GPU 不向 CPU 发任何请求；CPU 也不在层内 poll/等待本层缺失（删除 `qwen4_moe.cpp:141` 层内 `poll(il)` 对 demand 的依赖，poll 仅用于收割已完成的预取，且不得阻塞）。

### 3.4 失败模式与 fail-closed 边界

| 失败模式 | 目标行为 |
|---|---|
| `eventWaitCompute/eventWaitCopy` 返回 false 或后端不支持流等待 | **不得**静默回退 host `eventSync` 后继续；新路径直接抛出/置错误态并拒绝本次 generation 发布（启动期能力探测可显式降级为「仅调试同步模式」并打印显著告警，默认拒绝）。现状 `expert_slot_pool_load.cpp:243-249` 的 host 回退在新路径删除；`expert_slot_map.cpp:55-58` 已是正确范式 |
| H2D `h2dAsync` 返回 0/失败 | 释放已提交 event/lease，槽回 FREE，计 `segment_load_failed`，不发布该段；不得留下 LOADING 僵尸槽（现状 `expert_slot_pool_load.cpp:84-87` 为 throw，需补失败清理） |
| 段表 generation 不匹配（旧 DMA/旧表引用） | 拒绝发布、隔离该槽并计数 `generation_mismatch`；不得覆盖 active |
| 槽被误驱逐/IN_USE 被回收（UAF 风险） | 驱逐谓词硬校验 `state==Ready && pins==0 && !protected`（`expert_cache.cpp:86-91`）；lease 计数与 generation 双重校验；测试注入「marker 未完成即复用」必须失败 |
| event 泄漏/重复 release | 事件池 live 计数与 release 对账（W5 基线 `events_live=323`、cleanup=140 不得异常增长）；单测覆盖异常路径后池计数归零 |
| 跨流 hazard（copy 写槽与 compute 读槽并发） | 段表发布与槽复用都必须在 copy stream 上等待对应 compute marker（`eventWaitCopy`）；compute 读新段前在 compute stream 等待 H2D event（`eventWaitCompute`），但**只针对已发布 active 段**；未就绪段不进 active 表，因此不产生等待 |
| 预测线程滞后/ring 满 | 丢最新、不阻塞（`predictor_bridge.cpp:177-181` 已有）；调度点用最新已发布快照，缺失则跳过本轮预取并计 `forecast_stale`，绝不 host 等待 consumer |
| 未知 event id / 已 release event 被 poll | 视为编程错误 fail-closed（现状 `eventReady` 对已释放句柄返回 false 的语义见 `expert_slot_pool_load.cpp:283-286` 注释，不得依赖其「永远 false」做完成判定） |
| 显存预算不足 | 按水位/保护集减少预取候选（`expert_cache.hpp:93-95` 水印语义改为「预取预留」而非 demand 留头），不得驱逐保护集、不得 OOM 后静默降级到 demand H2D |

### 3.5 CPU predictor 目标链路

**输入与 D2H ring（P0 接线）**：

- 设备侧 probs 已在 `kSlotMoeProbs` 常驻缓冲（`qwen4_moe.cpp:11`；router 输出 `:17-21`）。用 `PredictorBridge::submitAsync(token_idx, il, probs_dev, n_exp, /*dtype=*/0 f32)` 替换 `submitHostProbs`（`qwen4_moe.cpp:123-124`）；ring 容量 256（`predictor_bridge.hpp:49`），每层 256×4 B=1 KiB，全 run 800 条仅约 0.8 MB D2H 有效载荷（实际 DMA 粒度以后端为准）。
- 接线后 `moe_route_w3` 的 `downloadSync(reqs[3])` 中 **probs 请求可移除**（host `route.probs` 唯一消费者是 `submitHostProbs`，`qwen4_moe.cpp:123`）；ids/weights 暂保留供 host `planLayer`/反馈使用，待 `03` 线设备路由后整批移除。注意：移除一个 req 不必然减少 `downloadSync` 调用次数（同一同步点），host_sync 数字变化以 `04` 线实测为准。
- `submitAsync` 与 ExpertCache 共享 `copy_backend_`（`engine_runtime.cpp:556`）：需审查同一 copy stream 上 ring D2H 与段 H2D 的 FIFO 顺序与 event 池共享，避免 event 句柄跨子系统误释放（当前 event 池由 backend 统一管理，属同一所有权域，风险可控，但需单测/压测对账）。

**预测模型（P1 为主，P0 可先用 argmax 打通管线）**：

- 实现 `MlpSidecarPredictor : IProbabilityPredictor`（钩子已在 `predictor_bridge.hpp:62-75,82`）：逐层 MLP `256→512→512→256`（SiLU/激活以训练代码为准），40 层约 21.04M 参数；int8 权重大约 21 MB，**只占 CPU RAM、不占显存**；推荐 checkpoint `ds_v2_p512_e30.pt`（fp32 84,279,593 B，sha256 `6145077291fcc1e76d47346ef6f1922a362c8eeae31436b60c6c7dc10a69a3e3`，[I7] `STATE.md:73`）。
- 模型加载：经 `ModelConfig`/数据目录 manifest 指定路径与量化方式（int8 导出与校准需独立产物，**当前主仓不含该 checkpoint 与导出器**；`/home/wpp/si-wt/predictor-fix` 为另一 worktree 的离线归档，不能假定运行时可见）；加载失败按配置回退 `TopKArgmaxPredictor` 并在 stats/启动日志显式标注 `predictor=TopKArgmaxPredictor(fallback)`，不得静默宣称 MLP 命中。
- 预算与门控：全局预算 **B=80 专家/token**（跨 40 层，平均 ≤2/层/token，[I7] `ARCHITECTURE.md:40`），高置信门控 `threshold=0.01`（`SI_W5_PREDICT_MIN_PROB` 已存在，`predictor_bridge.cpp:79`），MRU/touch 作为同优先级 tie-break 与无预测兜底；`H=0` 统一动态槽池（不做静态半分区；离线 H=69 半分区指标仅作参考）。运行时需把现有 per-layer `predict_k=16`（`engine_runtime.cpp:553-555`）与全局 B 打通：候选先按层概率排序，再由全局预算/水位统一准入，而不是每层固定 16 个全发。
- **CPU 延迟必须实测**：consumer 周期 1 ms（`predictor_bridge.hpp:52`），MLP 40 层 CPU 推理 + 拷贝若超过 token 计算窗口会导致 `forecast_stale`；需输出 `predictor_latency_us` p50/p95/max（现有 stats 有 `latency_sum/max/last_dwell` 字段但 runtime JSON 未导出，`engine_runtime.cpp:812-816` 附近，需补导出）。

**提前量与调度（本设计最关键的时序修正）**：

- 现状：预测在 token t 层 il 提交，token t+1 层 il 的 `planLayer` 才发 H2D（§2.2/§2.3），lead time≈0，靠 compute wait 兜底。
- 目标：**在预测发布后尽快（同一 token 计算窗口内）发出预取**。两个安全调度点（compute 线程，保证槽状态机单线程 confinement）：
  1. 主钩子：`endStep(il)`（`qwen4_moe.cpp:221`，每层 kernel+shared 边界之后）读取 `latestLayer(il)`（此时 token t 层 il 的 probs 已提交并通常已被 consumer 发布），为 **token t+1 同层**候选调用 `schedulePrefetch(layer=il, forecast)`；
  2. 兜底钩子：token 末对全部 40 层做一次 sweep，补齐 consumer 滞后导致的漏调度。
- 调度只做「找 inactive/free 槽 → 驱逐可回收槽（保护集不变）→ 异步 H2D → 写 inactive 表」，**不等待完成**；消费时若段仍 LOADING，则该专家不进 active 表（hole，计设备/宿主计数），而不是武装 compute wait 卡住本层。
- 预测 token 对应关系：ring 记录 `token_idx/layer`（`predictor_bridge.cpp:24-26`），发布 map 需携带最新 `token_idx`（`publishMap` 现有签名 `:262` 丢弃 token_idx，需保留并在调度时校验「预测目标 token = 当前 token+1」，过期预测不得用于调度，计 `forecast_expired`）。

### 3.6 驱逐、相位、冷启动与多 session

- **驱逐**：仅 `READY && pins==0 && !current && !predicted_protected`（`expert_cache.cpp:86-91`）；新架构下「predicted 保护集」= inactive 代已调度/已发布的下一窗口候选；LRU/MRU 仅作 tie-break（用户偏好：one-token-ahead 预测为主，LRU 兜底）。demand 驱逐 predicted 的特例（`expert_cache.cpp:91`、`allow_evict_next_predicted`）在新路径删除。
- **prefill/decode 相位**：接线 `setPrefillMode`（`expert_cache.cpp:66`；配置 `expert_cache.hpp:83-91`；env `expert_slot_pool.cpp:94-99`），相位信号由引擎 forward 生命周期在 token 边界驱动（与 `03`/`04` 线协同，避免在层内 host 决策）。prefill 多 token、局部性不同：允许更大批量候选/连续预取与相位 cap（`prefill_max_prefetch_per_plan`），decode 用 one-token-ahead 窗口；所有预取仍受 copy 带宽与水位约束，不得在 prefill 阶段挤占激活/状态 H2D。
- **冷启动**：无历史预测时（模型加载、session 新建、长上下文切换后）预测为空，可选策略（Q1 待拍板）：
  1. **启动期批量预热（推荐）**：模型加载后用离线 trace 统计的全局热点专家集/首 token 候选，经独立 `preloadSegments(layer, experts[])` 批量异步装载 + **启动期一次 fence**（不是 per-layer demand 请求），完成后再服务首 token；
  2. 接受前若干 token 的 hole，由 kernel `-1` 安全网（§4.3）与设备计数观测，one-token-ahead 预测在首个 token probs 后开始收敛；
  3. 不允许在推理关键路径恢复 demand H2D 补救。
- **多 session**：专家权重是模型全局共享，段池与段表按层全局；预测历史/probs ring 按 session 区分（多 session 时 ring 需带 `session_id`，当前 `PredictorBridge` 为单 session 设计，属 P2）。单活跃 decode 流假设下 token 边界 swap 安全；并发 session 需 per-session active 代或 epoch pinning（P2，与 `01`/`05` 多租户页表协同）。
- **MTP**：P0/P1 保持 MTP 私有 cache 与 demand-only 行为不变（§1.2-6）；MTP draft 并集专家（离线口径 24–32/step，[I7] `ARCHITECTURE.md:40`）的保护集与 B 预算在 P2 评估共享段池；W5 MTP ids 精确门（`run_w5_tests.sh:141-165`；`check_w5_stats.py:283-351`，ids 断言 `:297-299`、demand 活动断言 `:339`）在隔离期必须保持绿色。

### 3.7 与 shallow-infra-memory / 01 线的边界

- 段池物理分配、lease、generation、迁移由模型无关的 `shallow-infra-memory`（`VramManager`/`VramLeaseBroker`）提供；`ExpertCache` 是控制面使用者，数据面 kernel 直读 device ptr（共享基线 §4.1）。
- 段表是专家域的「粗粒度段表」，**不是** `01` 线的 `DevicePageTable`（后者服务运行时状态虚拟页）；两者共享物理页池/预算与 generation/lease 抽象，但表结构、粒度、生命周期独立，避免把专家段与 KV/GDN 页耦合驱逐。

---

## 4. 与 GPU kernel / 03 线的接口契约

### 4.1 阶段一兼容 ABI（不改 kernel）

- 内核仍通过 `GpuMoeGroupedArgs.slot_map`（`expert_assignment.cpp:119`）取 `slot_map[expert]`；该 map 由 active 段表派生并双 buffer 上传（`expert_slot_map.cpp`）。
- `slot_map[e] = -1` 保持「该专家本 token 无可用段」契约（`expert_cache.hpp:24-25` 附近注释；`gfx906_moe_grouped.cpp:56-57`；CPU 测试 `test_moe_grouped.cpp:156-206`）。
- 阶段一 map 仍在 host 构建，但**只包含 READY/IN_USE 段**（过滤 LOADING/inactive 代），不再无条件遍历 `resident`（现状 `expert_cache.cpp:368-371` 会把 Loading 预取槽写进 map）。

### 4.2 阶段二设备侧段表（与 03 线共同设计）

- 设备侧 `SegmentTable` 缓冲（active generation 指针 + 每专家 `{slot, gen}`）由设备 router/assignment 直接消费；host 不再每层重建/上传 map（消除 800 次/run 的 `slot_map_uploads` 与 `expert_slot_map.cpp:23-27` 忙等）。
- router ids/weights 留设备（`qwen4_moe.cpp:27-33` 的 `downloadSync` 由 `03`/`04` 线移除）；专家选择、段表查询、grouped kernel 在同一 compute stream DAG 内完成。
- 段表 generation index 的发布走 copy stream 小 H2D 或设备 ring，经 compute marker fence 排序（§3.3）。

### 4.3 hole 安全网与遥测（非模糊关键路径）

- 保留 `gfx906_moe_grouped.cpp:55-57` 的 `-1`/越界 return 作为**最后防线**：它保证不访问无效槽、不 UAF；但当前实现不重归一化（`:60,:92`），hole 会缩小该 token 的 MoE 输出尺度。
- 新增**设备侧累积计数器**（token 边界读取，不逐层 D2H）：`missing_assignments`（hole assignment 数，按层/专家）、`missing_weight_mass`（对应原始 router 权重和，需在设备侧由 token_weights 与有效性掩码归约）、`segment_table_gen`、`segment_swap_count`、`segment_load_failed`。
- **不**在本线实现 drop+renorm 或 rawsub；[I8] 已证明二者有真实 PPL 代价（§1.2-2）。若未来评估，必须作为独立 opt-in 实验，带真实 PPL/生成质量门与独立 PR，不得混入预测预取主路径。
- 验收默认要求 canonical 运行 `missing_assignments=0`（冷启动预热后；Q1 决定是否允许启动窗口内的有限阈值并单独报告）；任何稳态 hole 都视为预取覆盖/调度缺陷，而非可接受的「模糊」行为。

---

## 5. 分阶段迁移计划（灰度、不破坏 W4/W5/W7/MTP）

> 每个阶段独立 worktree/分支与 PR，独立审核（开发与审核分离）；GPU 测试统一外层 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行，测后核验 VRAM 回 90,603,520 B（settle 轮询，单采样滞后是已知假阴性）、KFD proc=0、无 `shallow-infra-e` 进程、`:8080` free、锁释放。

### P0-A · 段表与代际骨架（纯 CPU 可闭环，不改默认行为）

- 新增 `ExpertSegmentTable`（或等价代际索引）、段/代际状态与 lease 对账；`ExpertCacheConfig` 增加 `segment_swap` 开关（默认 false）与新埋点字段（保留全部旧字段）。
- 单测（CPU mock backend，复用 `engine/tests/test_expert_cache.cpp`、`test_w7_expert_sync.cpp` 的 EventCountingBackend 模式）：active/inactive 隔离；inactive 写不影响 active；generation 不匹配拒绝发布；保护集不可驱逐；marker 未完成不可复用槽；event 失败 throw 且无 host sync/事件泄漏；异常路径 lease/event 释放；旧默认配置下既有测试全绿。
- 不接生产调用点、不跑 GPU 即可完成。

### P0-B · 异步预测环 + 提前调度 + 新准入路径（flag 门控）

- `qwen4_moe.cpp` 接 `submitAsync`（device probs），probs 从 router download 批次移除（ids/weights 保留）；保留 `submitHostProbs` 供测试/回退。
- 新增 `schedulePrefetch`（从 `planLayer` 抽出 prefetch 循环，`expert_cache.cpp:308-365`），在 `endStep(il)`/token 末安全点调度；`planLayer` 新路径只做「active 表派生 + 消费就绪段」，**不发 demand H2D、不 poll、不 eventSync**；map 只含 READY/IN_USE。
- 新路径 `waitForCompute` 不再为未就绪预取槽武装等待；流等待失败 fail-closed throw（删除新路径上的 host 回退，旧路径保留至删除）。
- 新 stats/JSON 字段（§6.2）与 `check_w5_stats.py` 新模式断言（`06` 线协同，不修改 06 文件本身；本线只在 02 定义契约）。
- 验证：W4 CPU + expert cache 全套；W5 双 profile（legacy 默认 + `SI_W5_EXPERT_SEGMENT=1`，命名以实现 PR 为准）；MTP 隔离冒烟。

### P1 · 真实预测器、相位与设备侧表

- `MlpSidecarPredictor`（int8 21 MB，ModelConfig/manifest 加载、CPU 延迟与回退）；全局 B=80 + threshold + 预算准入；预测 token_idx 校验与过期丢弃。
- 接线 `setPrefillMode` 相位；prefill/decode 差异化预取；冷启动批量预热 API（启动期一次 fence）。
- 与 `03` 线合入设备侧段表消费，移除每层 host map 重建/H2D；token 边界 generation swap（替代逐层 `endStep` drain 语义，需与 `04` 线同步边界）。
- **删除旧 demand 代码**：`issueExpertLoad` demand 阻塞分支（`expert_slot_pool_load.cpp:108-138`）、`drainDemandLoads`（`:255-349`）、`planLayer` demand 循环与 pin-drain（`expert_cache.cpp:196-285` 旧分支）、`async_demand_loads` flag 与对应 checker 旧生命周期块（`check_w5_stats.py:153-176`）；前提是 MTP 已迁移或显式保留独立旧 cache。静态扫描器 ASYNC-001a/b 清零（§6.4）。

### P2 · 多 session / MTP / 性能

- 多 session 预测状态与 per-session active 代际；MTP 共享段池与 draft 并集保护；三矩阵合并 H2D/staging 优化（Q7）；copy/compute 重叠与带宽实测；向共享基线 60 TPS 方向分阶段 benchmark（不虚报，当前约 2.3–2.5 TPS）。

### 灰度与回滚

- 每个阶段一个 env/option 开关，默认保持 a1625bc 行为；legacy profile 必须持续复现 `host_syncs=10629`（默认）/6162（async flag）、ids/text 与 sha16 `264a18a0c0e4c3ef`（16 ids：`11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`；文本 `Paris. The capital of France is not London`）。
- 开关关闭即回到旧路径；不做 force push；PR 独立审核后由 Main 合并。

---

## 6. 测试与验收（本域要点；最终门以 06 文档为准）

### 6.1 单测（CPU mock/backend，P0-A/P0-B 必须）

1. 段表代际：active/inactive 双表、发布翻转、旧代回收时机、generation mismatch 拒绝。
2. 生命周期：issue→LOADING（无 eventSync/poll）→完成 poll→READY；消费 activate→IN_USE/pins=1→endStep deactivate→READY/pins=0；lease 三矩阵不泄漏、不重复 activate/release。
3. 调度时序：预测发布后 `endStep` 调度发出 H2D；消费当层不再发 H2D、不 wait 未就绪槽；过期 `token_idx` 预测不调度；ring 满丢新不阻塞。
4. map 过滤：LOADING/未发布段不进 map（`slot_map=-1`），READY/IN_USE 进入；双 buffer fence 不覆盖在途 map。
5. fail-closed：`eventWaitCompute/eventWaitCopy` 返回 false 时 throw 且无 host `eventSync` 回退、无事件/lease 泄漏；H2D 失败清理。
6. 保护集：current/predicted/IN_USE 不可驱逐；marker 未完成复用被拒；demand 不再能驱逐 predicted。
7. 兼容：默认配置下 `test_expert_cache`/`test_w7_expert_sync`/`test_vram_w4_integration`/`test_w5_engine_runtime` 全绿；MTP 私有 cache 配置与行为不变。

### 6.2 新增埋点（stats JSON，命名可在实现期对齐 06）

- 段表：`segment_table_generations`、`segment_swaps`、`segment_publish_fenced`、`generation_mismatch`。
- 预取调度：`prefetch_scheduled`、`prefetch_issued`、`prefetch_ready_before_consume`、`prefetch_consumed_loading`（=hole 候选）、`forecast_stale/expired`、`schedule_lag_ns`（publish→issue）、`prefetch_lead_ns`（issue→consume）。
- 缺失/安全网：设备侧 `missing_assignments`、`missing_weight_mass`、`segment_load_failed`（token 边界读取）。
- 搬运：`segment_h2d_bytes`（prefill/decode 分相位，修复 `h2d_bytes_prefill=0` 现状）、copy 重叠时长、`event_wait_compute/copy` 次数、`event_fallback_host_syncs`（新路径必须恒 0）。
- 预测器：`predictor_kind/params`（已有字段，`engine_runtime.cpp:764-769`）、`predictor_latency_us` p50/p95/max、`probs_d2h_async_submitted/dropped/dwell_us`（替换 `probs_d2h_per_token:null`，`engine_runtime.cpp:815`）。
- 守恒式：`candidates = prediction_hits + issued + dropped + throttled`（沿用 `expert_cache.hpp:167-173`）；`issued = ready_before_consume + consumed_loading + in_flight_at_end + failed`；`missing_assignments` 与内核计数对账。

### 6.3 GPU/W5 验证（flock 独占，两 profile）

- **legacy profile（flag 关，默认）**：`run_w5_tests.sh` rc=0 `W5_TESTS: ALL PASSED`；`W5_STATS_OK`/`W7_SYNC_OK`/`PLUGIN_PATH_HARNESS_PASS`/`W5_MTP_GPU_OK`；host_syncs 10629（默认脚本口径）与 6162（`SI_W5_EXPERT_ASYNC_DEMAND=1` 手工口径）复现；reasons 八桶闭合（`check_w5_stats.py:214-220`）、`wait_fallbacks=0`（`:209` 附近）、`boundary_syncs==tokens`（`:211`）、per_fwd≤700（`:232`）；ids/text 逐字一致（脚本 `run_w5_tests.sh:123-134`，基线可用 `SI_W5_EXPECTED_IDS`/`SI_W5_BASELINE_OUT` 覆盖但**默认门不得放宽**）；events 323/140、eviction marker11/drained0 不退化。
- **segment profile（flag 开，新基线）**：rc=0；稳态 `demand_h2d_calls=0`、`demand_h2d_bytes=0`（启动预热单独计数）、`demand_blocking_syncs=0`、`event_fallback_host_syncs=0`；无层内 `broker_.poll()` 阻塞；`missing_assignments` 冷启动后为 0（或 Q1 批准阈值）；`prefetch_ready_before_consume/issued` 与 lead time 达标（目标对齐 [I7] 97.10% 覆盖的**纯预取**复测，而非直接引用）；`host_syncs/token` 由 06 门定义——本线诚实预期 cache 改造不单独降低 6162 基线，进一步下降依赖 `03`/`04` 移除 router/shared 等 downloadSync；VRAM 回 90,603,520 B（settle 轮询，勿采信单次采样）、KFD=0、`:8080` free、锁释放。
- **质量对照**：segment profile 下旧 ids/text 精确门预期会变化（预测覆盖/调度差异可能改变数值），必须先产出并经 Main/审核批准的新 fuzzy-free 基线（注意：新架构不是模糊 fallback，而是覆盖差异；若 hole=0 且预取段与 demand 装载的是同一 top-k 集合，理论上数值应与 legacy 一致——**这是重要的正确性预期**：在 hole=0、段内容相同、kernel 不变的前提下，输出必须逐 token 一致；任何 ids 漂移都说明调度/代际/装载存在 bug，而不是「可接受质量变化」。只有在允许 hole 安全网的实验 profile 下才允许质量差异，并按 logits Δ/PPL/文本对照评估）。
- 长上下文/多 prompt：W5 canonical 仅 6 prompt token/16 生成 token（20 forwards），不足以评估命中率与质量；需补 `06` 线定义的多 seed、长 prompt 与离线 trace 回放（含 prefill 相位）。

### 6.4 静态扫描与卫生

- D 线只读扫描器：`python3 /home/wpp/si-wt/gpu-audit/engine/tests/perf/check_async_blocking.py --repo <wt> --json-out ... --md-out ...`（2026-12-28 before 基线 `/tmp/p0_before.json`：`total=43/active=43`，P0=2/P1=21/P2=20；两条 P0 为 ASYNC-001a `expert_slot_pool_load.cpp:117-122`、ASYNC-001b `expert_cache.cpp:232-237`；ASYNC-007=13）。
- 灰度期 legacy 代码保留，扫描条数允许维持 43/P0=2，但**新 segment 代码不得新增任何 ASYNC-001/007 类阻塞点**（新文件零 `eventSync`/层内 `broker_.poll()`）；P1 删除旧 demand 路径后复扫，目标 ASYNC-001a/b 清零、总数下降并在 PR 记录 before/after 与逐条处置。
- 卫生：`flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 外层独占（W5 脚本内层自带同名 flock，外层再包自锁，避免并发）；测后 `rocm-smi --showmeminfo vram` 核对 90,603,520 B（24×5 s settle 轮询）、`/sys/class/kfd/kfd/proc` 计数 0、`pgrep -x shallow-infra-e` 为空、`ss -ltn` 无 `:8080`、flock 释放；不启动 llama-server。

---

## 7. 开放问题与决策记录（待 Main/Organizer 拍板）

| 编号 | 开放问题 | 本设计建议 | 影响 |
|---|---|---|---|
| Q1 | 稳态是否允许非零 hole（kernel skip 安全网），还是硬门 `missing_assignments=0`？冷启动预热用静态热集还是接受前 N token hole？ | 冷启动用启动期批量预热（一次 fence）+ 预热后零 hole 硬门；安全网仅异常兜底并计数，不做 renorm/substitute | 验收门、冷启动延迟、是否需要 bootstrap API |
| Q2 | 段表设备侧形态：阶段一复用 int32 `slot_map` 演进，还是直接引入新 device table ABI？map H2D 何时移除？ | 阶段一兼容内核、阶段二随 `03` 线设备路由一起替换，避免本线同时改 kernel ABI 与调度 | 与 03 线合并边界、PR 拆分 |
| Q3 | MTP 私有 cache 何时迁移到段表/共享段池？ | P0/P1 隔离不动，P2 随 MTP 设备化迁移；W5 MTP ids 门保持绿色 | MTP 回归风险、demand 旧代码删除时点 |
| Q4 | [I7] 97.10% 是含 demand 补齐的离线驻留命中率；取消 demand 后纯预取覆盖/hole 率未知；MLP int8 导出、CPU 延迟、B=80 跨层分配均未在 MI50 验证 | P0 先打通管线并用 argmax/注入预测做机制验证；P1 上 MLP 后用离线 trace 纯预取回放 + 引擎多 prompt 实测重立基线；不得引用 97.10% 作为运行时承诺 | 质量/性能预期、P1 验收 |
| Q5 | 多 session 并发下 active generation 切换粒度（单活跃流 vs per-session 段表） | 当前引擎单活跃 decode 流，P2 再做 per-session 代际/epoch pinning，与 01/05 协同 | 多租户能力 |
| Q6 | 预测器输入是否仅 router probs（21.04M MLP 设计如此），还是引入 token history/embedding；全局 B=80 如何跨 40 层分配 | 先严格按 [I7] probs→probs 同层 MLP 复现；跨层预算分配用全局排序 + 水位，history 增强列 P2 实验 | 预测召回、CPU 延迟 |
| Q7 | 每专家 3 个 H2D（gate/up/down）是否合并为单段连续搬运 | 先保持三切片（与 GGUF/三池一致、零额外拷贝）；实测描述符/带宽开销后再评估 staging 合并 | H2D 开销、实现复杂度 |
| Q8 | 新 flag 命名与默认开启时点（`SI_W5_EXPERT_SEGMENT` 候选）；segment profile 的新基线由谁产出与批准 | 实现 PR 先默认关、独立审核；基线由测试线（06）复跑并经 Main 批准，开发不自审 | 灰度/合并流程 |

**建议决策编号（供协调线 DESIGN_LOG 收录）**：

- D-008：专家置换粒度为粗粒度 segment group + 段表双 generation，不做细粒度专家 VMM/硬件 VMM（承接共享基线 D-002）。
- D-009：「97% 命中」为 [I7] 离线缓存回放驻留命中率（含 demand 补齐、非 recall/非运行时/非质量结论）；运行时验收以纯预取覆盖与 hole 计数为准。
- D-010：旧 demand 阻塞代码（ASYNC-001a/b）灰度保留至 MTP 隔离迁移完成，随后删除；新 segment 路径不得新增阻塞点。
- D-011：kernel `-1` skip 仅为异常安全网与遥测来源；drop-renorm/rawsub 不进入关键路径，任何 fallback 实验须独立质量门。
- D-012：hole=0 且段内容一致时，segment profile 输出必须与 legacy 逐 token 一致；ids/text 漂移按 bug 处理，不设「质量变化可接受」豁免。

---

## 附录 A：关键文件:行号索引（均为 `main@a1625bc`）

| 主题 | 位置 |
|---|---|
| router 三缓冲 downloadSync / probs/ids/weights | `engine/qwen4_moe.cpp:6-36`（同步 `:27-33`） |
| 预测读取/反馈/提交、poll+planLayer、fence、waitForCompute、kernel | `engine/qwen4_moe.cpp:112,122-124,141-142,146,149-160,166-168` |
| shared expert 边界同步 / endStep | `engine/qwen4_moe.cpp:69` 附近、`:199`、`:221` |
| planLayer demand/prefetch/map 重建/wait | `engine/expert_cache.cpp:117-381`（demand `:196-285`；prefetch `:308-365`；map `:368-371`；wait `:378`） |
| chooseVictim 保护与 LRU | `engine/expert_cache.cpp:78-115` |
| setPrefillMode | `engine/expert_cache.cpp:66`；配置 `engine/expert_cache.hpp:73-108`；env `engine/expert_slot_pool.cpp:91-111` |
| issueExpertLoad 阻塞/异步分支 | `engine/expert_slot_pool_load.cpp:19-139`（阻塞 `:108-138`，eventSync `:116-120`，poll `:122`） |
| completeSlot/pollPoolSlots | `engine/expert_slot_pool_load.cpp:141-225` |
| waitForCompute（含 host 回退） | `engine/expert_slot_pool_load.cpp:227-253`（回退 `:243-249`） |
| drainDemandLoads / endStep | `engine/expert_slot_pool_load.cpp:255-349` / `:351-368` |
| slot_map 双 buffer / fenced | `engine/expert_slot_map.cpp:19-79` |
| assignment D2D / buildMoeArgs | `engine/expert_assignment.cpp:95-136`（slot_map `:119`） |
| predictor 配置/接口/argmax 类 | `engine/predictor_bridge.hpp:49-58,62-95,147-149,271` |
| submitAsync / submitHostProbs / consumer | `engine/predictor_bridge.cpp:170-229` / `:231-257` / `:269-354,375-383`；argmax `:52-70`；publish `:27-33` |
| 预测器安装/host 源/专家步长 | `engine/qwen4_expert_cache.cpp:10-19,24-44,62-69` |
| 运行时 predictor/ec 接线与 stats | `engine/engine_runtime.cpp:530-557,700-828`（predict_k `:553-555`；async 块 `:747-828`） |
| 槽位预算 | `engine/vram_plan_builder.hpp:58-91`；`engine/vram_plan_builder.cpp:136,258-305` |
| quant block 元数据 | `engine/quant.hpp:60-91` |
| grouped kernel -1 skip / weight / atomicAdd | `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_moe_grouped.cpp:54-60,64-66,92` |
| MTP 私有 cache 与调用 | `engine/qwen4_mtp_gpu.cpp:167-201`；`engine/qwen4_mtp_gpu_moe.cpp:28,66,75-78,83` |
| W5 checker / 脚本 | `engine/tests/check_w5_stats.py:153-176,189-248,283-351`；`engine/tests/run_w5_tests.sh:28-29,99,108-134,141-176,199-233` |
| 静态扫描器（D 线只读） | `/home/wpp/si-wt/gpu-audit/engine/tests/perf/check_async_blocking.py`；before `/tmp/p0_before.json`（43/2/21/20，HEAD a1625bc dirty=false） |

## 附录 B：数字来源与复现说明

1. **引擎 W5 数字**：`/tmp/m3_w5def_stats.json`（默认阻塞口径）、`/tmp/m3_w5async_stats.json`（`SI_W5_EXPERT_ASYNC_DEMAND=1`）与同名 `.log`，生成于 PR#4 合并树（引擎内容与 `a1625bc` 一致）；复现命令以 `engine/tests/run_w5_tests.sh` 为准（外层 flock 独占，`source /home/wpp/shallow-infra-p0/env.sh`）。若 `/tmp` 清理，需在干净 worktree 按 `06` 线命令重跑，不得凭本文转引。
2. **离线 [I7]**：`/home/wpp/si-wt/predictor-fix/docs/STATE.md`（2026-12-27 状态，`:31,:43,:45,:73,:75`）与 `/home/wpp/si-wt/predictor-fix/docs/ARCHITECTURE.md`（v0.6，`:40,:1019,:1095,:2040`）；原始训练/回放产物在该线归档与 `/home/wpp/.minimax/.../expert-predictor/`（离线，非本仓）。**均为离线代理指标**。
3. **外部 PPL [I8]**：`/home/wpp/si-wt/predictor-fix/docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`（2026-12-26，llama.cpp + Qwen4-35B-A3B-UD-Q4_K_XL，11,730 个 next-token 位置；非 Shallow Infra 引擎实测）。
4. **基线 ids/text/sha16**：prompt `The capital of France is`，16 ids `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`，文本 `Paris. The capital of France is not London`，stdout sha16 `264a18a0c0e4c3ef`，CPU 基线 `/home/wpp/si-wt/baseline/cpu_base16.out`（`run_w5_tests.sh:28-29`）。
5. **卫生基线**：空闲/稳态 VRAM 90,603,520 B（脚本注释旧值 88,506,368 B 为更早空闲基线，容差 +256 MiB）；KFD proc=0；`:8080` free；锁 `/home/wpp/si-wt/.gpu_test.lock`。
6. 本文所有 file:line 基于 `a1625bc`；后续实现 PR 若行号漂移，以符号名/函数名为准并回写本文。
