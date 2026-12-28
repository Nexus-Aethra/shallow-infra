# GPU 异步执行与同步收口管线设计

日期：2026-12-28  
状态：设计基线/待实现（关联 W7-01、W7-02、W7-03、W7-04b/c、W7-08）

## 1. 结论

应该建立“同步管线”，但目标**不是**把多个阻塞 `hipStreamSynchronize()` 排队后再一起等，而是：

> **计算流连续异步执行，专家搬运流和预测器反馈解耦；用 HIP event/fence 表达真实依赖，把主机可见同步从“每个算子/每层一次”收口到“每个 token/step 一次”或只在不可避免的边界发生。**

当前问题不是没有同步机制，而是同步点太碎、职责不清：GPU 算一小段就停下来等 CPU，专家搬运和计算不能流水线重叠，还伴随 event 泄漏。只做 staging 去重或简单减少 sync 调用次数，无法解决根因。

## 2. 已知问题与证据

- **W7-01 热路径 host sync 风暴**：旧链约 `46,718` 次 host sync / 20 forward（约 2,336 次/forward）；`perf-act` 降到 `16,558` 次（约 −65%），但每 token 仍有约 828 次同步，Wall time 基本不变（538.5→552.3 ms/token）。
- **W7-02 专家缓存饥饿**：`engine/engine_runtime.cpp:356-357` 的 `max(top_k*2, 4)` 把每层槽位强制为 16（设计为约 138 槽/层 ≈ 10.74 GiB）；同时 compat 池闲置约 5.66 GiB、实际仅用 2.7%，20 次前向出现约 2,292 次驱逐和 5.70 GiB 专家重复 H2D。MoE 占前向耗时约 83%。
- **W7-03 event 泄漏**：assignment 路径每次上传泄漏 HIP event，实测 `events_live = 100 + 80 × forward` 精确线性增长。
- **W7-04b/c Predictor 竞态**：`submitAsync` 存在先发布 state 后填 event 的撕裂窗口；析构未先同步 copy stream 即释放 ring。
- **W7-08 同步/释放 API 脆弱**：`gpu_free` 无 fence；event 等待失败当前 fail-open（修复 event 泄漏后可能暴露真实竞态）。
- **MTP**：draft GPU 专项已具备，但尚未合入主线并完成 canonical 回归；主模型验证仍受上述瓶颈拖累。

优先级：**先修 W7-02/W7-03（确定性收益与稳定性）→ 再按本文实现 W7-01 异步管线**。在同步管线落地前，不应把“host_syncs 数字下降”当作 TPS 已优化完成。

## 3. 目标与非目标

### 目标

1. 单 token 的层内、算子间热路径不再出现主机阻塞同步；GPU kernel 依靠 stream 顺序和 event/fence 自行推进。
2. 每个普通 decode token 最多保留 1 次必要的 host 可见边界同步（采样/logits/控制决策）；MTP verify 等控制点在该 step 边界显式处理。
3. 下一 token 的专家预测与搬运与当前 token 计算并行，不阻塞当前计算，不驱逐正在使用的槽。
4. event 池复用，连续运行 `events_live` 不随 forward/token 数增长；释放/复用有 generation/fence 保护。
5. 保持数值与 greedy token ids 与基线一致；保持动态 `ModelConfig`，不写死 Qwen4 几何。
6. 用可复现指标验证：`host_syncs/token`、H2D/D2H 字节、专家 load/evict/hit、预测命中、TPS。

### 非目标

- 不是把无关同步简单批处理成一次全局 barrier；全局 barrier 仍会拖慢所有流且可能造成 stale data。
- 不消除所有依赖：GPU 对共享槽位、slot map、tentative state 的真实依赖必须用 event/fence 保留。
- 不把采样/控制完全塞进 GPU 而牺牲可验证性；先明确哪些边界必须 host 可见。
- 不改变模型数学语义；不将预测器变成 correctness 依赖。

## 4. 管线设计

### 4.1 Stream 与职责划分

- **compute stream**：承载 token 激活链和三层主干计算，kernel 连续入队；不再每层 `D2H → CPU → H2D`。
- **copy/prefetch stream**：专家权重 host→device 上传、预备槽位写入、必要的异步 D2H 回传；独立于 compute。
- **predictor 路径**：CPU 异步 sidecar 读取 router probs 的异步快照，预测下一 token/层的专家集合；结果只进入预取队列/保留优先级，不阻塞当前 token 的正确性路径。
- **控制边界**：token 边界由主线程处理 slot map 双缓冲切换、采样/验证，必要时做一次有界同步；异常/demand miss 路径必须显式记录并允许回退。

### 4.2 Token 级流水线

以 token t 为例：

1. 计算流执行 token t（从 embedding 到 logits 的主干），使用 token t 的只读 slot map。
2. 同时，预测器基于 t-1/当前已产出的 router probs 预测 token t+1（或下一层需要的专家），copy stream 写入下一 token 的空闲槽/下一槽位映射。
3. 每层 router/top-k/专家分组尽量设备侧完成；用 `(layer, expert_id)` 查当前 slot map，计算路径只等待该槽位 ready 的 event（通常已 ready）。
4. 发生真正 demand miss：计算流等待对应上传 event，或走受控 fallback；不得用整条 compute stream 的全局 sync 来等待。
5. token 结束时提交 slot map generation；采样边界做一次 host 同步（或 GPU argmax + 单次有界读取），产出 token t+1 的输入。
6. 旧槽位在引用计数归零且依赖 event 完成后才回收到 free pool；旧 generation 的迟到完成不得覆盖新占用。

MTP/verify 同理：在 draft/verify 的 step 边界同步；tentative state 使用 checkpoint/COW 或 generation 校验，拒绝分支的预取槽按 epoch/branch 回收。

### 4.3 Event / fence / slot 生命周期

槽状态保持 `FREE → LOADING → READY → IN_USE → READY → FREE`，并记录 owner、purpose、session、layer、logical key、generation、lease/refcount 和 event fence。

硬约束：

- 只允许淘汰 `READY && !IN_USE` 槽；`LOADING` 槽不得覆盖。
- 上传完成后记录 event 到槽；使用方用 event wait 表达依赖，不使用隐式全流同步。
- event 从预分配池获取，释放/回收必须确定性归还；禁止每个 assignment 新建且不释放。
- 区分“无需等待（event 为空）”和“event 无效/等待失败”；后者不得静默 fail-open，应报错或按明确回退路径处理。
- `gpu_free`/池释放前必须有 fence/同步保护，保证没有在途 DMA/kernel 仍访问该内存。
- 事件等待、释放、generation 切换均需有单元测试和长跑断言（`events_live` 斜率≈0，输出 ids 不变）。

### 4.4 MoE 与 Predictor 细节

- router softmax/top-k/专家分组/路由权重留在设备侧；不要让每层 router 结果都 `D2H` 后再由 CPU 决定执行哪些专家。
- router probs 反馈走异步小缓冲/ring，以 token 或批次边界回传；预测器不能在计算线程内联等待 copy stream。
- `submitAsync` 的状态/event 发布顺序改为一律先完成 event 字段再发布 state（或使用原子 generation/句柄交接）；析构前先 stop + 同步 copy/feedback stream 再释放 ring。
- 预热/冷启动/前缀边界允许首次 demand miss，但必须被统计并可观测；稳态目标是预测预取命中、几乎无等待。
- 预取队列有界；无空闲槽、低置信度、过期 epoch 时取消/丢弃并记录原因，绝不阻塞 correctness 路径或抢占 in-use 槽。

### 4.5 与显存预算的关系

- 先落实 W7-02：删除强制 16 槽覆盖，按 `可用显存 - 固定权重/KV/state/reserve` 自动计算每层专家槽位；回收闲置 compat 池或明确其独立配额与用途。
- 同步管线只有在存在足够专家槽位和有效预取时才能发挥带宽隐藏收益；16 槽、5.66 GiB 闲置 compat 的配置下先做管线收益有限。

## 5. 模块边界与文件规划

按职责拆分，禁止把全部逻辑塞回 `qwen4.cpp` 或超大文件（软目标 600–800 行/文件，硬上限 900 行）：

- `engine/gpu_runner.*` / `gpu_hip.cpp`：异步执行上下文、stream/event 封装、device 常驻激活、批量 kernel 入队；不得出现模型几何常量。
- `engine/qwen4_forward.cpp`：主干 token 管线编排；不直接做逐层主机同步。
- `engine/qwen4_moe.cpp` + W4 expert/cache 文件：设备侧 router/slot map 与 grouped GEMM 接线；event 依赖与 demand miss 处理。
- `engine/expert_slot_pool.cpp` / `expert_cache.*`：槽状态机、event 池、generation/lease、回收；修 W7-03/W7-08。
- `engine/predictor_bridge.*` / `qwen4_expert_cache.cpp`：异步反馈、预取队列、竞态/析构修复；不得阻塞计算热路径。
- `engine/qwen4_mtp.cpp`（及独立 `qwen4_mtp_gpu.*` 如需）：MTP draft GPU 化与 verify/rollback；复用同一流/事件约定。
- 可新增独立的同步管线辅助模块（如 `engine/gpu_sync_pipeline.*`），但保持模型无关、后端无关接口并避免循环依赖。

模型参数必须来自运行时 `ModelConfig/ModelSpec`；不得写死 `blk.40.`、`i % 4 != 3`、两分片路径、41/40/256/138/11000 等 Qwen4 常量。

## 6. 分阶段实施与验收

### 阶段 0：先修确定性问题

- W7-03：修复 assignment event 泄漏；加入 `events_live` 不随 forward 增长的断言。
- W7-08：`gpu_free` fence 与 event wait fail-open 改为显式错误/安全回退。
- W7-04b/c：修 `submitAsync` 发布顺序与析构 stream 同步。
- W7-02：槽位预算自动规划、compat 池回收/限额；先做槽位扫描与显存预算验证。

### 阶段 1：设备常驻激活 + token 边界统一收口

- 保持激活链在 HBM；消除算子间无意义的 D2H/H2D。
- MoE router/top-k/分组设备侧完成；删除逐层阻塞同步。
- 引入 slot map 双缓冲 + event 依赖；token 边界采样做一次有界同步。
- 验收：层内 host sync = 0；普通 decode ≤1 次 host 可见同步/token；`cpu_matvec_calls=0`；16-token ids/text 与基线一致。

### 阶段 2：异步预测/预取 overlap

- 预测器反馈异步 ring；复制流与计算流并行；无空闲槽/失败可观测且不阻塞。
- 复测 `prefetch_hits`、`prefetch_loads`、预测反馈命中率与 TPS；所有计数口径一致。
- 扫描专家槽位预算（16/32/48/64/…/128+）与 compat 配额，记录命中率/驱逐/H2D/TPS 曲线。

### 阶段 3：MTP 与扩展场景

- 合入 MTP draft GPU 路径，跑通 D=1/2/3/4 对拍、COW verify/rollback 与 canonical 回归。
- 将同一 streams/event/slot-map 约定复用到多会话/paged KV/长上下文；补齐压力测试后再宣称吞吐结论。

### 关键验收指标

1. 普通 decode 的层内 host 同步为 0，token 边界 host 可见同步 ≤1（异常/首次 miss/MTP 控制点单独计数并说明）。
2. 连续 F 次 forward 后 `events_live` 及 live lease 不随 F 线性增长；退出后 VRAM 回基线、无残留进程。
3. 在固定负载（同模型、同量化、同 prompt、同上下文）下，相对 `04408ad` 基线记录：TPS、每 token host_syncs、H2D/D2H 字节、专家 load/evict/hit、预测命中、各阶段耗时。
4. 数值/ids 不回归：16-token greedy 与基线逐字一致；MTP verify 与 COW 输出一致；动态模型配置测试通过。
5. 单文件行数、无 Qwen4 硬编码、无新增 Clevis 插件（保持现有两个插件；memory 作为独立模型无关库）等仓库约束继续满足。

## 7. 记录时的代码与推送状态（2026-12-28 02:20 CST）

- 主工作区 `/home/wpp/shallow-infra`：分支 `gpu/execution-chain`，HEAD `04408ad`（W5 最终审计修复合入），工作区干净。
- 远端 `origin`：`https://github.com/Nexus-Aethra/shallow-infra.git`；远端仅见 `main@7b38509` 与 `feat/qwen4-next@20de937`。`gpu/execution-chain` 及所有 GPU 工作线分支**尚未 push/尚未开 PR**。
- 并行 worktree 状态快照：
  - `perf-act`：`gpu/perf-act@7fd7a32`（去 staging 提交，未合入主工作区）。
  - `mtp-gpu`：`gpu/mtp-gpu@2792ee7`（MTP draft GPU 提交，未合入；含未跟踪构建日志）。
  - `gpu-audit`：`gpu/gpu-audit@34df610`（W7 报告/脚本已提交，含未跟踪 perf 运行产物）。
  - `predictor-fix` / `w7-expert-sync`：基于 `04408ad` 的未提交修改中，尚未形成可合并提交。
  - `w1/w2/w3/w4/w5` 历史 worktree 保持在各自阶段提交。
- 该快照仅用于记录当时状态；合并/推送前需按 W6/W7 独立审核与回归门执行。

---

## 8. Stage 3 续篇（2026-12-28，P1 收尾后）

> 完整设计、283 边界清单、内核融合审计、gfx906 优化清单与 B 契约接线见 **`docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md`**。本节只放结论与最新实测。

P1（`SI_W7_SYNC` 管线 + event 池 + 原因分类 + MoE map/assignment 改 compute 流等待 + D2D assignment）W5 全绿（`W5_RC=0`，20 fwd=5 prefill+15 decode），ids/text 与 `0a41422` 逐字一致，专家调度计数零变化：

- `host_syncs` **12229 → 10629（−1600，精确等于移除的 2 map/assign sync ×40 层 ×20 fwd）**，**531.45/fwd**；`compute_waits=1600`、`wait_fallbacks=0`、`boundary_syncs=tokens=20`。
- 原因分桶（sum 精确等于总数）：`CHAIN_BOUNDARY 5640`（282/fwd）、`DEMAND_MISS 4467`（223/fwd，B 线）、`OTHER 502`（25/fwd，KV/会话 copy backend）、`TOKEN_BOUNDARY 20`（1/fwd，lm_head，终态唯一允许项）、`MOE_ASSIGN 0`。
- event 池 `created/reused/free=15959/22006/2`，`events_live=323` 与基线同时刻一致；H2D 因 assignment D2D 减 51,200 B，D2H/copy/compute ops 持平。

Stage 3 目标（用户纠偏：不接受停在 2.5 TPS）：

1. **A/P2 DeviceActivation**：按 S0–S4 切片把 hc/gdn/qsa/ple/moe/shared 激活常驻 HBM，消除 CHAIN 282/fwd；token 边界才收口 logits（与 `trunk_res_hist`/MTP 采集合并为一次 D2H）。S4 的 GDN state mirror 逐层 D2H 属 MTP 回滚，与 C/W8 联合。
2. **A/融合审计**：grouped MoE gate/up/SwiGLU/down/combine **已融合**（`moe_grouped_fused_kernel`）；增量为 router softmax+topk+renorm 融合、shared expert 并入 combine、HC/GDN/QSA 小核并入相邻 kernel；gfx906 wave64/LDS/packed-math 清单与微基准见 Stage3 报告 §5。
3. **B 接线**：`SI_W5_EXPERT_ASYNC_DEMAND=1` 的 `drainDemandLoads(-1)`、`flushSlotMapAsyncFenced(layer, consumer_marker)`、`slotMapActive/BufferEvent` 与 `pollGlobal` 按 B 契约 §6 接入 `qwen4_moe.cpp`；这些 API 尚在 `gpu/w4-expert` 未合入 main，本分支不 cherry-pick、不 merge main，待 Main 合并后补“默认 vs 异步 demand”两套 `host_syncs` 数据。
4. **验收**：普通 decode ≤1 host-visible sync/token、`demand_miss_wait` 稳态≈0、H2D/D2H per token 下降、prefetch yield 提升、3-run 中位 TPS 显著改善、ids/text 逐字一致、VRAM 回基线（W9 口径 88,506,368 B；空闲底噪约 90,603,520 B）、`:8080` 空闲、flock 串行、不启 llama-server；D 审核、Main 合并。