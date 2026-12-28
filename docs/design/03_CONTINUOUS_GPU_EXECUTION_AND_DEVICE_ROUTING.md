# 03 · GPU 连续执行与设备侧路由 / 段表 / 页表消费设计

- 状态：**设计草案 v1（待 Main / D 线独立复审；本批只写文档，不含实现）**
- 日期：2026-12-28
- 负责人：并行线 B（子代理 `s_000qbvj2ACW`）
- Worktree / 分支：`/home/wpp/si-wt/continuous-exec-design` · `gpu/design-continuous-exec`
- 代码基线：`main@a1625bc4ed31d08f2be35aa57dd4572d6a905504`（PR #1–#5 已合并）
- 统一上下文：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`（以下简称《共享基线》）
- 相邻文档：`00` 原则与差距、`01` 显存分层/物理页池、`02` 专家段置换与预测器、`04` 同步/D2H 清单与硬边界、`05` 状态分页（KV/GDN/indexer）、`06` 测试验收与基准门。本文只定义**连续执行数据面、设备路由与表/页表的 kernel 消费契约、逐层同步消除**；页池/页表本身归 `01/05`，段表置换策略与预测器归 `02`，同步债务逐点账本归 `04`，验收命令与阈值归 `06`。

> **Superseded 声明（口径优先级）**
> 1. 《共享基线》§1.7 明确：**不再使用“模糊专家”术语**；不做 miss 后 CPU 补救，不做 rank9+ 替补或 skip+renorm 作为关键路径。本仓库阶段 2 旧稿 `docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md` 的 P1/P2 过渡方案（map/assign 改 compute wait、`SI_W7_DEVICE_ACT=1` 部分常驻）与 `docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md` 的 A2 异步 demand 契约，均为**阶段 2 过渡实现记录，不是阶段 3 目标形态**。
> 2. 旧 P0-1“把 demand miss 改异步”（分支 `gpu/stage3-p0-demand`）方向**停止并忽略**；`SI_W5_EXPERT_ASYNC_DEMAND=1` 仅作为基线测量口径保留，目标架构中 GPU 不发起 demand/miss 请求。
> 3. 下文 §4.3 保留 grouped kernel 既有的 `slot_map=-1 → skip` 语义，仅作为**极端缺口下的 fail-safe（零贡献、不重归一化、不替补、不请求 CPU）**，不是设计目标，也不是“模糊专家”方案。

---

## 1. 目标与非目标

### 1.1 目标（一个 token 的 40 层主体在 GPU 显存内连续算完）

1. **激活链设备常驻**：embedding、HC 宽残差 `res`、`mixed_`、`inject`、注意力/GDN 输出 `block`、MoE 输出、logits 均在固定 device scratch ring 中接力；层间不 D2H、不经过 host `std::vector<float>`。
2. **状态设备常驻**：GDN SSM/conv state、QSA KV、QSA indexer 派生缓存、PLE conv history、MTP rollback 快照均为设备内存，按 `01/05` 的设备页表/句柄访问；禁止每层 host mirror D2H。
3. **路由设备闭环**：router softmax/top-k/renorm 在 GPU；ids/weights/probs 留在设备；设备侧 segment/slot 表与 page/block 表被 grouped attention / MoE kernel 直接消费；无 per-layer host `planLayer` 决策、无每层 `slot_map` H2D 阻塞同步、无 demand H2D。
4. **CPU 只做预测与提前置换**：CPU 预测下一 token/窗口每层专家集合，经 copy stream 异步预取到 inactive 段槽并发布下一代表；token 边界以 event/fence 切换 active generation；CPU 不参与层内决策、不处理专家缺失、不等待每层 GPU。
5. **唯一常规 host 边界**：token 边界最终 logits/token id 回传（目标进一步下沉为 GPU sampling 后只回 token id）；错误码/计数器设备侧累积，token 边界批量读取。目标 `host_syncs/token` 降到 token 边界数量级（≈1），每层 `downloadSync` 归零；硬门以 `06` 为准。
6. **可演进的执行形态**：先做“host 预排整 token 命令 + 同 compute stream 连续 enqueue + 设备表读取”，再评估 HIP Graph，热点才做 persistent/fused kernel；**不做全模型 mega-kernel**（理由见 §3.7）。

### 1.2 非目标（本文件不覆盖）

- 不设计物理页池/VramPagePool 分配算法、PTE 完整布局与 lease 状态机（归 `01`）；不设计 GDN/QSA/indexer 分页的驱逐-重建协同细节（归 `05`）。
- 不设计专家 segment 的置换策略、预测模型结构、97% 命中率统计方法（归 `02`）；本文只定义 GPU 侧如何**只读消费** active segment table。
- 不重写同步 D2H 逐点清单与静态扫描阈值（归 `04/06`）；本文给目标态与迁移切片。
- 不改变模型几何/量化配方，不写死 Qwen4 常量；所有 ring 容量、表宽、槽位数从运行时 `ModelSpec` + 剩余显存预算推导（《共享基线》§4.1，禁止 hardcode 138/`top_k*2` 等魔法数）。
- 不启动 GPU 测试/llama-server，不改主工作区；本文件为纯设计交付。

---

## 2. 现状差距（main `a1625bc`，file:line 证据）

> 行号均在本 worktree 对 `a1625bc` 实测；`docs/reports/` 中历史报告的行号属于其提交时工作树，引用时单独标注。

### 2.1 host 层循环与 host vector 接力（最大结构差距）

`engine/qwen4_forward.cpp:43` `Impl::forward(int token_id)` 是典型 host 编排循环：

- 每 token 在 host 构造 `emb`（`:60-62`，host `dequantize_row`）、宽残差 `res`（`:63-67`，`hc_dim` 份 hidden 拼接）、`inject`（`:73`）、`cur_`（`:72` resize）。
- 层循环 `for (int il=0; il<cfg.n_layer; ++il)`（`:74-133`）：
  - PLE 层在 host 调 `apply_ple(res, ple_emb)`（`:91`/`:94`）；`SI_W7_DEVICE_ACT=1` 时反而要先把设备 `kSlotHcRes` **D2H 刷新 host `res`**（`:84-90`，`downloadSync(... GPU_SYNC_CHAIN_BOUNDARY)`），算完再 `hc_res_upload` H2D（`:92`）。
  - attn/ffn 两次 `hc_mix`（`:100-103`、`:120-123`），随后 `cur_ = mixed_;`（`:105`、`:125`）把 host `mixed_` 喂给下一字段。
  - 注意力/GDN 分派：`block = L.recr ? gdn_forward(L,il) : qsa_forward(...)`（`:107-109`），二者返回 **host `std::vector<float>`**。
  - 合并：dev 路径 `hc_combine_device(&block, nullptr)`（`:114`、`:129`），默认路径 `hc_combine(res, block, inject)`（`:116`、`:131`）。
  - FFN 块 `block = moe_forward(L, il)`（`:126`）同样返回 host vector。
- 循环外：`trunk_res_hist`（MTP 宽残差历史）在非 dev 路径 `:140` push，dev 路径在 token 边界 D2H 后 `:170` push；`history.push_back(token_id)` `:195`；`pos++` `:196`；返回 host `logits`（`:206`）。
- 状态重置也以 host vector 为准：`reset_state()` 清 `gdn_states/qsa_states/ple_hist/mixed_/history/trunk_res_hist/mtp_*`（`:14-41`）。

**结论**：层间数据流的“主干类型”仍是 host `std::vector<float>`，设备内核是被 host 逐段调用的加速算子，而非一条连续 DAG。

### 2.2 逐层 `downloadSync` 与 283 边界/fwd 口径

`GpuChainRunner::downloadSync`（`engine/gpu_runner.cpp:107-153`）是链上唯一的 host 阻塞点：先 `gpu_compute_marker` + `gpu_event_wait_copy`（`:113-119`），批量 `gpu_d2h_async`（`:121-133`），最后对最后一个 D2H 事件 `gpu_event_sync`（`:134`）；失败时排空 compute/copy 双流并释放事件（`:135-140`）；成功后 `host_boundaries++`（`:150`），TOKEN 边界额外 `noteBoundarySynced()`（`:151`）。

`docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md:104-118`（§4.1，行号为 P1 工作树，调用点在 `a1625bc` 仍可对应）给出 **283 个 `downloadSync` 调用/fwd** 的精确构成：

| 站点（报告行号） | 调用 | 次数/fwd | `a1625bc` 对应证据 |
|---|---|---:|---|
| `hc_mix_w3` | `downloadSync(2)` mixed+inject | 2×40=80 | `qwen4_hc.cpp:71-74` |
| `gdn_forward` | state mirror×2 + out（dump 时 +qkvz/ba） | 30（线性层数） | `qwen4_gdn.cpp:114-124` |
| `qsa_forward_w2` | `downloadSync(5)` err/stats/K/V/out | 10（全注意力层） | `qwen4_qsa.cpp:270-280` |
| `hc_combine_w3` | `downloadSync(1)` res | 2×40=80 | `qwen4_hc.cpp:137-139` |
| `moe_route_w3` | `downloadSync(3)` probs/ids/weights | 40 | `qwen4_moe.cpp:27-33` |
| `run_w3_shared_expert` | `downloadSync(1)` out | 40 | `qwen4_moe.cpp:67-70` |
| PLE | `downloadSync(2)` res+hist | 1 | `qwen4_ple.cpp:90-95` |
| head `hc_mix` | `downloadSync(2)` | 1 | dev 路径合并进 `qwen4_forward.cpp:162-167` |
| lm_head | TOKEN 边界 logits | 1 | `qwen4_forward.cpp:175-179`（legacy）/`:157-167`（dev） |
| 合计 |  | **283** | 与 `host_boundaries=5660=283×20` 吻合（`PERF_ACT_W5_CHAIN_20261228.md:63`、`W7_01_SYNC_PIPELINE_IMPL_DESIGN.md:15`） |

**三套计数不可混用**（报告 `STAGE3_TRUE_ASYNC_FUSION_20261228.md:55`）：

- `host_boundaries=5660`：`downloadSync` **调用次数**（283/fwd×20），每次批量内部对最后一个事件做 1 次 `gpu_event_sync`。
- `runtime.gpu.host_syncs=10629`：后端 `gpu_event_sync` 等 **host 同步次数**（含 B/copy backend 独立同步），分桶 `[other 502, chain 5640, token 20, moe_assign 0, demand 4467, ...]`，checker 强制 reasons 求和守恒（`engine/tests/check_w5_stats.py:217-220`，且 `per_fwd<=700` 见 `:227-232`）。
- `host_syncs/fwd=531.45`（10629/20，报告 `:31-32,:345`）；P1 前为 12229/611.45（`:31-32`）。

其他基线数字（注明来源与口径）：

- `SI_W7_DEVICE_ACT=1`：`host_syncs=9029`（451.45/fwd），reasons `[502,4040,20,0,4467,...]`，CHAIN 桶 5640→4040 精确 −1600（报告 `:345,:376,:385`）；同机 A/B 短窗口 TPS 持平（约 2.24–2.30，噪声 ±2–3%，报告 `:10,:398`）。
- `SI_W5_EXPERT_ASYNC_DEMAND=1`（已合并的旧过渡口径）：`host_syncs=6162`，恰为 `10629−4467`；demand 桶 4467→0、`blocking_loads 1489→0`、async 阻塞等待 428.113ms/4467 次→0，ids/text sha16 `264a18a0c0e4c3ef`（并行设计稿 `docs/design/00_...md:133`、`04_...md:21`，**属建设中设计文档口径，需 `06` 复跑并固化日志**；算术上与 10629 分桶自洽）。
- canonical 16-token（20 fwd=5 prefill+15 decode）：`compute_waits=1600`、`wait_fallbacks=0`、`boundary_syncs=20`、`events_live=323`、`event_pool_free=1`、测后 VRAM `90,603,520 B`（报告 `:345`）；默认 decode 约 2.3–2.5 TPS（《共享基线》§2）。

### 2.3 HC：设备核已具备，但默认仍 host roundtrip；device_act 只做了一半

- 设备 mix 启动器 `hc_mix_launch`（`qwen4_hc.cpp:8-52`）：norm/投影/mix 全部 `matvecDev` + `gpu_hc_mix_from_gate_f32`（`:44-50`），返回常驻 `kSlotHcMixed`（`:33,:52`），**本身无 sync**。
- 但默认 `hc_mix_w3` 在 launch 后仍把 `mixed_`（+非 keep 时 `inject`）`downloadSync` 回 host（`qwen4_hc.cpp:64-75`，reqs 在 `:71-73`），因为下游 GDN/QSA/MoE host 编排消费 `cur_=mixed_`（`qwen4_forward.cpp:105,:125`）。
- 合并侧 `hc_combine_w3`（`qwen4_hc.cpp:123-141`）：res/block/inject 三输入全部 `uploadAsync` H2D（`:132-134`），设备 combine（`:135`）后又把 res `downloadSync`（`:137-139`）。
- `SI_W7_DEVICE_ACT=1` 时改走 `hc_combine_device`（`qwen4_hc.cpp:143-164`）：res/inj 常驻、原地 combine（`:161`），**但 `block_host` 非空时仍 `uploadAsync` 把 host block H2D**（`:150-155`）；而 `qwen4_forward.cpp:114,:129` 始终传 `&block`。由于 GDN/QSA/MoE 在 dev 模式下仍返回 host vector（见 §2.4–2.7），每个 block 实际经历“子算子 D2H → HC combine 再 H2D”的双向往返。**这是 device_act 已做（HC res/mixed/inj 常驻、head D2D，`qwen4_forward.cpp:148-170`）与未做（block 链未常驻、PLE 仍 refresh、GDN/QSA/MoE 仍回传）的精确分界。**
- head 在 dev 路径已做到 `hc_mix_launch(res, head, res_device=true)` → `matvecDev` lm_head → 单次 `downloadSync(reqs,2)` 同时回 logits 与最终宽残差（`qwen4_forward.cpp:153-167`）；其中 res D2H 仅为 MTP `trunk_res_hist`（`:161-170`），目标态应改为设备 checkpoint（§4.5）。

### 2.4 GDN：state 已设备常驻，但每层 host mirror D2H 为回滚服务

- 设备 state/conv 句柄来自 `sessions->gdnStateDev/gdnConvDev(sid,il)`（`qwen4_gdn.cpp:39-42`），首次零初始化用**同步** `gpu_h2d_sync`（`:46-50`，仅 init）。
- 设备步进与输出投影：`gpu_gdn_step_f32` 类调用（`:85-88`，state/conv 设备指针入参），out 写 `kSlotOutputStaging`（`:96-103`）。
- 每层仍构造 host `gdn_states[...].ssm/conv_hist` 镜像并与 `out` 一起 `downloadSync`：reqs 为 state+conv+out 三个（`:111-116`），dump 时再加 qkvz/ba（`:117-122`），`downloadSync(reqs, ...)` 在 `:124`，返回 host `out`（`:131`）。注释明确 mirror 是为 MTP 回滚保留（`:105-107`）。
- 反向回灌 `sync_gdn_device_from_host` 用 `gpu_h2d_sync` 把 host mirror 写回设备（`:134-146`，`:142,:145`），同样是同步 H2D。

### 2.5 QSA：设备算子最完整，但仍有 5 参边界、host KV 镜像与同步页操作

- 临时缓冲 `ensure_qsa_device_temps`（`qwen4_qsa.cpp:8-35`）：`qd.stats` 3×int64（`:31`）、`qd.err` int32（`:32`），err 初始零用同步 H2D（`:33-35`）。
- 页/块表已设备化消费：`PageManager` 取 `blockTableDevice(sid)`（`:65`），作为 `ka.block_table`（`:209`，kv append）与 `aa.block_table`（`:226`，attention）传入设备 kernel；页池视图 `k_pool/v_pool/physical_pages`（`:69-70`）。
- 设备链：激活上传（`:88-95`）→ Q/K/V 投影直写设备（`:106-113`）→ indexer 投影/选择（`:116-171`，`gpu_qsa_indexer_forward_projected` 在 `:170`）→ dense cells（`:176-181`）→ qk preprocess（`:195-201`）→ kv append（`:209-219`）→ attention（`:226-245`）→ out 投影（`:257-260`）。
- **每层唯一边界 `downloadSync(reqs,5)`（`:270-280`）**：err（`:271`）、indexer stats 3×int64（`:272`）、新 token K/V 末行（`:273-276`）、out（`:277-278`）。err 非零即 throw（`:281-282`），stats 累加进 host `QsaState`（`:283-285`）。
- host KV 镜像：`st.k_cache/v_cache.resize(position+1)`（`:266-267`），每 token D2H 末行后在 `:305-306` 校验长度、`:333-334` append；host 侧还保留 block indexer 后处理/选择兜底（`:337` 起，CPU 参考路径 `qsa_forward` 自 `:299`，`trunk_w2` 门控 `:313-316`）。
- 页操作仍有同步点：`cowTouchPage`（`:57`）、`appendTokens`（`:58-59`）、copy completion 等待（`:60-61`）、block table event wait（`:62-64`，后者已是 compute 流依赖的好范例，见 `STAGE3_KERNEL_FUSION_INVENTORY.md:151`）。`PageManager::flushBlockTableAsync`（`engine/page_manager.cpp:445-464`）双缓冲 H2D，但每次先 host `syncBlockTableHost`（`:440-443`），旧缓冲未就绪时 host `eventSync`（`:451-455`）；设备指针访问器 `blockTableDevice`（`:466-469`）。`page_manager.cpp:659-666` 的 `waitCopies` 对 Loading 物理页 `eventSync`（报告 `STAGE3_KERNEL_FUSION_INVENTORY.md:315` 引用，实现前需复核行号）。

### 2.6 PLE：设备核已存在，残差/history 仍 D2H；ngram hash 目前在 host

- host 侧 `compute_ple_emb`（`qwen4_ple.cpp:6-41`）用 `history` 做 ngram 混合 hash，并 `dequantize_row` 从 PLE 大表取 emb（`:36-37`）——符合“PLE 大表 hash/大表留 CPU”的放置策略，但产出 emb 后 H2D。
- 设备路径 `apply_ple_w3`（`:43-97`）：`pleHistoryDev` 设备 history（`:48`），9 个常驻 scratch（`:53-61`），`uploadAsync` emb+res（`:66-67`），`gpu_ple_apply_f32`（`:80-87`），随后 `downloadSync(reqs,2)` 回 res 与 `ple_hist`（`:89-95`）。即 PLE 输出与 conv history 都未留在设备链。

### 2.7 MoE：router 已设备化，但 host 规划/demand/槽表上传仍在关键路径

`qwen4_moe.cpp`（`a1625bc`）：

- `moe_route_w3`（`:6-36`）：`gpu_moe_router_f32` 完成 GEMV+softmax+topk/renorm（`engine/gpu_moe_ops.cpp:30-46`；HIP 核 `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_moe_ops_kernels.cpp:9,:32-70`），结果写常驻 `kSlotMoeLogits/Probs/Ids/Weights`（`qwen4_impl.hpp:62-65`）；**随后 `downloadSync(reqs,3)` 把 probs/ids/weights D2H**（`qwen4_moe.cpp:27-33`）。
- 生产 GPU 分支 `moe_forward`（`:188-225`）：`uploadActivationAsync`（`:198`）→ `moe_route_w3`（`:204`）→ `run_w4_routed_experts`（`:209`）→ `run_w3_shared_expert`（`:215`）→ `experts()->endStep()`（`:221`）。
- `run_w4_routed_experts`（`:75-178`）：由 host ids 构造 `vector<uint16_t> current`（`:86-95`，非法 id throw）；预测器 `evaluateActualExperts` + `submitHostProbs(probs.data())`（`:122-124`，吃 host probs）；`SyncReasonScope(GPU_SYNC_DEMAND_MISS)`（`:140`）内依次：`cache->poll(il)`（`:141`）、**`cache->planLayer(il,current,predicted)`（`:142`，host 规划/demand 阻塞源）**、`setAssignmentsDevice` D2D（`:146`）、`flushSlotMapAsync`（`:149`）、`waitComputePreferred(map_event)`（`:150`）、assignment wait（`:153`）、**`cache->waitForCompute(il)`（`:160`）**；`buildMoeArgs`（`:166`）+ `gpu_moe_grouped`（`:168`）。
- `planLayer`（`expert_cache.cpp:117-381`）：命中且 Loading+async 时只 arm 不阻塞（`:206-225`）；**旧模式 Loading pin drain 直接 host `eventSync`（`:226-243`，`demand_pin_drain_syncs`）**；缺失专家走 `findFreeSlot/chooseVictim`（`:264-272`，无槽记 `skipped=-1`）、`evictSlot`（`:273`）、写 `resident`（`:280`）、`issueExpertLoad(demand=true)`（`:283`）；prefetch 段（`:287-365`）是“CPU 预测+异步预取”的现存雏形；末尾重建 `map_host`（`:367-371`）并 `waitForCompute`（`:378`）。
- `issueExpertLoad`（`expert_slot_pool_load.cpp:19-139`）：3 矩阵 `h2dAsync`（`:74`）；async demand 仅入队（`:95-107`）；**默认同步 demand 对 3 事件 `eventSync`（`:111-135`，`demand_blocking_syncs/loads`）**。`waitForCompute`（`:227-253`）happy path 为 compute 流 `eventWaitCompute`（`:235`），后端失败时 fail-closed 退化为 host `eventSync`（`:243-246`）。`drainDemandLoads`（`:255-349`）在 `async_demand_loads=false` 时 no-op（`:260`），否则 token 边界可能 host drain（`:288-311`）。
- 槽表/assignment 设施：`flushSlotMapAsync`（`expert_slot_map.cpp:19-38`，旧双缓冲未就绪时 host sync `:24-27`）、`flushSlotMapAsyncFenced`（`:40-79`，copy 流等 compute marker 的无 host sync 变体）、`slotMapDevice`（`:91-94`）；`setAssignmentsDevice` D2D（`expert_assignment.cpp:86-109`）、`buildMoeArgs` 装 `slot_map=map_dev[active]`（`:119`）、`token_experts/token_weights=tok_*_dev`（`:120-121`）。
- grouped kernel 契约：`engine/gpu.hpp:119` 明确 `slot_map[n_experts] = slot 下标或 -1 (absent -> skip k)`；内核 `gfx906_moe_grouped.cpp:54-57` 对 `expert<0||>=n_experts` 与 `slot<0||>=n_slots` 均直接 return，`atomicAdd(out, d*weight)` 在 `:92`；**skip 不做权重重归一化**，out 由 engine 同流 memset 清零（`gpu_hip.cpp:644-649`）。
- shared expert 是常驻稠密权重：`run_w3_shared_expert`（`qwen4_moe.cpp:38-73`）走 `L.moe.shexp_*`，但末尾 `downloadSync` 回 host vector（`:67-70`），由 host 再交给 HC combine。

### 2.8 统计 / 错误码现状

- 链统计 JSON：`qwen4_stats.cpp:28-94`（`gpu_chain_stats_json`），含 `host_boundaries`（`:57`）、`sync_pipeline`（`:60-65`，compute/copy waits、fallbacks、boundary_syncs、event pool）与 `host_sync_reasons[8]`（`:39-47`，后端快照，读结构体不触发 sync）。
- 专家统计：`expert_stats_json`（`qwen4_stats.cpp:96-163`），含 demand/prefetch/eviction/h2d/`slot_map_uploads`/`assignment_uploads` 与 predictor 标签 `runtime-bridge-topk-argmax+actual-feedback`（`:122`）。
- QSA 统计：`qsa_stats_json`（`:211-238`）。设备侧 err/stats 目前**每层 D2H**（§2.5），尚未做设备累积 + token 边界读取。

### 2.9 流 / 事件 / runner 基础设施（可复用，不推倒重来）

- 双流：`GpuHandle.compute_stream/copy_stream`（`gpu_hip.cpp:72-73`），创建 `:179-187`（copy 流可缺失并降级），销毁/同步 `:219-244`；访问器 `:248-249`。
- 异步拷贝：H2D/D2H/D2D 均在 copy 流 enqueue 并 record event（`gpu_hip.cpp:411-447`）；compute marker（`:450-453`）、compute/copy 流等待事件（`:456-471`）。
- runner scratch 为 **grow-only 常驻槽表** `resident(slot,count)`（`gpu_runner.cpp:56-76`），容量不足时在“边界之间”重新分配（注释 `:66-68`）；`uploadAsync` 入队 H2D 后让 copy 流等待 compute marker（`:83-86`，流依赖非 host 阻塞）；`matvecDev` 纯设备（`:98-105`）。
- 事件池已存在并在统计中暴露 created/reused/free（`qwen4_stats.cpp:64,:89-91`）；W7 已建立 reason 分桶与守恒 checker。

### 2.10 MTP GPU 适配现状

- 默认 **CPU opt-in**：`mtp_gpu_mode()` 读 `SI_MTP_GPU`，缺省 `"cpu"`（`qwen4_mtp.cpp:26-31`）；GPU draft 为显式开关。
- 编排单元 `qwen4_mtp_gpu.cpp`（669 行）：同步 zero H2D（`:18-25`）、故障注入 `SI_MTP_GPU_FAULT(_AFTER)`（`:77-95`）、teardown 双流 sync（`:272-280`）、`moe_x` 同步 H2D（`:392`）、rollback 统计（`:570`）、CPU 对拍 `compare_cpu`（`:586`）。
- MoE 适配 `qwen4_mtp_gpu_moe.cpp:1-88`：私有 `ExpertCache`（layer id=`cfg.n_layer`，`:10-14`），`planLayer(mtp_il,current,nullptr)`（`:28`，**无预测器、纯 demand-only**）、`setAssignmentsHost`（`:31`）、`flushSlotMapAsync`（`:37`）、map/assign compute wait（`:41-46`）、`waitForCompute`（`:66`）、`moe_x` 同步 H2D（`:69-71`）、`gpu_moe_grouped`（`:75`）、`gpu_compute_sync`（`:77`）、out D2H（`:80-82`）、`endStep`（`:83`）。
- 成本口径（报告 `STAGE3_KERNEL_FUSION_INVENTORY.md:180`）：C 自有静态口径约 **35 host_sync/step**；W8 审核实测 GPU 路径相对 cpu_d2 全量差分约 **60.3/step**（28 步多 1688 次），两者分母不同不可混用；模块级 draft 加速 9.8–12.1×，但低接受率下端到端仍落后贪心（同文件 `qwen4_mtp_gpu_moe.cpp:50-64` 注释）。
- 阶段标签：main 现存权威里程碑为 **M0–M4**（`STAGE3_KERNEL_FUSION_INVENTORY.md:282` M0、`:300` M1 QSA/eh_proj 设备链、`:310` M2 激活驻留/去栅栏/错误异步、`:318` M3 对接异步 demand/evict、`:327` M4 对接设备 plan/slot_map），以及 W8-0x 门控；**未在 `a1625bc` 文档/代码中检索到 “G1/G2” 作为现行阶段编号**（见 §10 开放问题），本文不臆造映射。
- 快照/回滚现状：`snapshot_target()` 拷贝 `gdn_states/qsa_states/ple_hist/history/logits/pos/res_hist`（`qwen4_mtp.cpp:34-42`），即 host 侧全量快照；GPU 路径另有设备 state 与私有 QSA 缓存（`qwen4_mtp_gpu.cpp:234,:481`）。

---

## 3. 目标执行模型

### 3.1 单 token 连续 DAG 与时序

```text
CPU 线程（只做提交/预测/预取，不在层间等待）
  │  token 边界：读取上一代表设备计数(异步 ring)、采样结果、predictor 消费 probs ring
  │  提交：enqueue 整 token 命令序列（同一 compute stream，host 不逐 layer 决策）
  ▼
compute stream（连续 DAG，层间仅 stream 顺序 + 设备指针）
  embedding(H2D 小表/常驻) ─► [layer i=0..39]
        HC mix(设备) ─► block: GDN(设备 state/page table) 或 QSA(设备 KV/page+indexer 页表)
        ─► HC combine(设备, in-place res ring)
        ─► HC mix(FFN) ─► router GEMV+softmax+topk(设备 ids/w/probs)
        ─► [segment table active-gen 只读查询] ─► grouped experts(设备槽)
                 └─ shared expert(常驻稠密, 设备) 与 routed 输出设备合并
        ─► HC combine(设备)
     ×40 ─► head HC mix ─► lm_head(设备) ─► 可选 device sampling ─► token id/logits ring
  │  层间：无 D2H、无 host sync、无 planLayer、无 per-layer slot_map H2D
  ▼
token 边界：1 次小 D2H（logits 或仅 token id + 设备统计块），event 通知 CPU

copy stream（与 compute 并行，受 event/fence 约束）
  predictor(上一 token probs ring) ─► 预测下一组专家/状态页
  ─► 选 inactive segment slots / 状态页 ─► H2D 专家段/页
  ─► 写 inactive 代 segment/page table（双缓冲）
  ─► token 边界 compute marker fence 后原子切换 active generation
```

关键顺序约束：

1. compute stream 内 FIFO 保证层间数据依赖，无需 host 参与；copy stream 与 compute 的跨流依赖只用 event（`gpu_hip.cpp:450-471` 已有原语）。
2. 一个 token 的命令序列在 `beginToken`（`qwen4_forward.cpp:51`）与 `endToken`（`:168/:182`）之间一次性 enqueue；`pipe().beginToken/endToken` 保留为代际/统计边界，但不得在层内 `downloadSync`。
3. CPU 预取写入的是 **inactive generation**；当前 token 的 GPU kernel 只读取 token 开始时冻结的 **active generation** 设备表（§4.2）。

### 3.2 固定 device scratch rings（替代 grow-only + host vector）

- 把 `gpu_runner.cpp:56-76` 的 grow-only 槽位演进为**预分配、定长、按 phase 分区的 ring**：`activation`、`hc_res`（宽残差，`hc_dim×hidden`）、`hc_mixed`、`hc_inj`、`hc_block`（注意力/GDN/MoE 输出）、`hc_cinj`、`ple_*`、`moe_logits/probs/ids/weights`、`head_logits`、`output_staging`，以及 QSA `qd.*`/GDN `gd.*` 私有 scratch。
- 容量由运行时 `ModelSpec`（`n_layer/hc/hidden/ff/top_k/n_experts/head_dim/...`）与 `shallow-infra-memory` 剩余显存预算推导；ring 深度至少覆盖“在途 token + 跨流双缓冲代际”，禁止硬编码。
- 跨流覆盖安全：ring 槽若被 copy 流（如下一 token 的上传/表发布）复用，必须以 consumer marker 做 fence（参考 `expert_slot_map.cpp:40-79` 的 `flushSlotMapAsyncFenced` 模式）；在“每层 D2H 排空”被移除后，**不能再依赖 `qwen4_moe.cpp:69` 这类每层 sync 来串行化覆盖**。
- 层间交接类型从 `std::vector<float>` 改为 `DeviceActivation { float* ptr; int64_t elems; int generation; }`（或等价句柄），所有 `gdn_forward/qsa_forward/moe_forward/hc_mix/hc_combine` 新增/切换为设备指针入参出参；host vector 签名仅保留给 CPU reference/debug dump。

### 3.3 设备指针激活/状态链与 host 提交面

- 目标接口形态（示意，非最终代码）：`enqueueTokenDevice(token_id, session_id, generation)` 在 compute stream 上按固定层序列提交全部 kernel，返回一个 token-boundary event；host 不持有逐层激活。
- 权重/常量经 `chain->constant(...)` 与 `device_tensor(...)` 设备常驻（现有机制，如 `qwen4_gdn.cpp:75-79`）；非专家参数（embedding、attention/GDN 投影、shared expert、router、norm、head、PLE 常驻小投影）固定分配、不分页（《共享基线》§5）。
- 小向量 H2D（如 PLE host hash 产出的 emb、token id）允许保留为 **异步** `uploadAsync`（`gpu_runner.cpp:78-90`，copy 流 + compute wait，非 host 阻塞），但不得引发层内 D2H 往返。

### 3.4 设备侧 router → segment table → grouped MoE

- router 三 kernel 已在设备（§2.7）；目标让 `kSlotMoeIds/Weights` 直接作为 grouped 输入或经一次**设备侧 D2D/select kernel** 发布到 assignment ring，取消 `qwen4_moe.cpp:27-33` 的 D2H 与 host `current` 构造（`:86-95`）。
- 设备段表消费沿用现有 `slot_map[n_experts]` 语义（`gpu.hpp:119`、`gfx906_moe_grouped.cpp:56`），但表的**发布时机**从“每层 `planLayer` 末尾 host 重建 + 每层 H2D”（`expert_cache.cpp:367-371`、`expert_slot_map.cpp:19-38`）改为“CPU 预取完成后在 token 边界批量发布下一代表 + event 切换”，GPU 层内只读。表结构/双缓冲/置换策略归 `02`；本文件只约束 kernel 消费 ABI 与代际。
- shared expert 输出与 routed 输出在设备合并：`run_w3_shared_expert` 改为返回 `routed_out_dev` 同设备指针（`qwen4_moe.cpp:38-73` 去掉 `:67-70` D2H），由设备版 HC combine 直接消费（`qwen4_hc.cpp:161` 已支持 `block_use` 设备指针，缺口仅在调用方传 host vector，见 §2.3）。

### 3.5 设备侧 page table / block table 消费（与 `01/05` 的边界）

- 现状 QSA kernel 已消费设备 block table（`qwen4_qsa.cpp:209,:226`；`page_manager.cpp:466-469`）。目标态由 `01/05` 提供统一 `DevicePageTable` 句柄（PTE 数组、logical→physical、flags/class、generation、非法页哨兵），本域只定义：
  1. kernel 入参为“表设备指针 + 本层/本 session 表基址 + generation”，不感知页池分配；
  2. 未映射页/非法 PTE 的设备侧错误码与 fail-closed 行为（§5.3）；
  3. 表发布 event 与 compute stream 的等待关系（§5.4）。
- GDN state 从“裸 `state_dev/conv_dev`”（`qwen4_gdn.cpp:39-40`）演进为“session/layer/state-kind 页表 + 句柄”间接寻址，分页/换入换出归 `05`；kernel 步进签名变化以 `05` 契约为准，本文不重复设计。
- QSA KV append/attention/indexer 的页表消费必须共享同一代际：KV 页 eviction 与 indexer 页/细胞重建的生命周期协同归 `05`，本域保证同一 token 内三类 kernel 看到一致的表快照。

### 3.6 设备合并与跨层数据依赖（无环 DAG）

- 每层依赖链：`hc_res_i → mix → block_i(GDN/QSA) → combine → hc_res_{i+1,attn}`；`hc_res_i → mix_ffn → moe_i → combine → hc_res_{i+1}`；层间仅经 `kSlotHcRes`（宽残差，in-place combine，`qwen4_hc.cpp:159`）与 `kSlotHcMixed/Inj/Block` 交接。
- 同 stream FIFO 已保证依赖；**禁止**在层间插入 host sync 来“确保完成”。跨流依赖仅限：copy→compute（H2D 段/页/表、小 emb）、compute marker→copy（旧代际缓冲回收/复用，`expert_slot_map.cpp:52` 模式）。
- PLE 位于指定 `ple_layer`（`qwen4_forward.cpp:76`），其输出设备直连该层 `res`，删除 `:84-92` 的 host refresh/upload 往返。

### 3.7 命令提交形态：host 预排 enqueue / HIP Graph / persistent kernel 的取舍

| 形态 | 做法 | 收益 | 成本/风险 | 演进定位 |
|---|---|---|---|---|
| **A. host 预排批量 enqueue（P0/P1 主形态）** | 去掉层内 sync 后，host 按固定 40 层同构序列向同一 compute stream 连续 enqueue；动态 ids/weights/表/页表全部设备指针读取；host 只在 token 边界提交 | 改动可增量、可回退（flag）、与现有 kernel 完全兼容；天然支持动态表/变长上下文；调试可逐层 dump | 每层仍有 host launch 开销（当前 2.3–2.5 TPS 下 host launch 未必是主墙钟，报告 `STAGE3_TRUE_ASYNC_FUSION_20261228.md:10`）；CPU 需在 token 边界完成整链规划 | **首选**：先证明“零层内 sync + 设备表消费”的正确性与收益 |
| **B. HIP Graph（P2 探测，不阻塞）** | 对同构 token DAG 做 `hipGraph` 捕获/实例化，graph launch 降低 enqueue CPU 开销 | 若 host launch 成为瓶颈，可显著降 CPU 提交开销；图内仍为同一 stream 顺序 | gfx906/ROCm 6.3 对 graph 能力/更新接口需先 microbench 实测，**不得假设可用**；每 token 表指针/代际/ring 槽变化需 graph exec update 或按 shape/phase 多实例；copy 流事件依赖、MTP 变长 draft/verify、错误分支与故障注入（`SI_MTP_GPU_FAULT`）使图管理复杂；图捕获与动态分配（`gpu_alloc`）冲突，需预分配 ring | A 稳定后做可行性探针；收益不足则不启用 |
| **C. persistent / fused kernel（P3+ 可选，热点驱动）** | 把 router+topk+segment lookup 融合、HC mix/combine 融合、QSA 尾段融合、shared+grouped 输出合并等做成融合核；极端情况单核 persistent 跑多层 | 减少 launch 与 global memory 往返，贴近“激活链常驻 HBM”理念 | gfx906 无通用廉价跨 block grid barrier，多层 persistent 需 cooperative grid sync 或核间 stream 序，复杂度/死锁风险高；40 层异构（GDN/QSA/MoE/HC/PLE）、变长页表与动态 ModelConfig 使全模型 mega-kernel 可维护性极差；与独立审核/单文件 900 行约束冲突 | **只做局部热点融合**（先 router 尾段、HC、MoE 合并）；明确不做全模型 mega-kernel |

演进顺序：**A（连续 enqueue + 设备表）→ 测量 host launch 占比 → B（仅在有证据时 graph）→ C（仅热点融合）**。任何形态切换不得改变 ids/text 基线（或按 `06` 记录的舍入容差）。

---

## 4. 设备路由、代际隔离与缺专家语义

### 4.1 router 结果的设备生命周期

- `ids/weights`：设备生成（`gfx906_moe_ops_kernels.cpp:32-70`）→ 设备 assignment ring（可直接复用 `tok_exp_dev/tok_w_dev`，`expert_assignment.cpp:119-121`；现有 D2D `setAssignmentsDevice` 是 copy 流异步拷贝，**本身不 host 阻塞，可保留至设备直写优化**）。
- `probs`：设备保留供（a）设备侧掩码/统计、（b）异步 D2H ring 喂 CPU predictor。D2H 走 copy stream + 事件 ring，**不 `downloadSync`**；predictor 线程在 token 边界取最新完成代（现有 `submitHostProbs` 接口 `predictor_bridge.hpp:188` 可改为消费 ring 快照，禁止在 MoE 层内等待）。
- 现有 `qwen4_moe.cpp:27-33` 的 `downloadSync(reqs,3)` 在目标态删除；host `route.experts/weights` 仅保留给 debug/CPU reference（flag 门控）。

### 4.2 active generation 冻结与 token 边界切换（不变量）

1. token 开始时，GPU 命令序列绑定该 token 的 `active_generation`（segment 表 + page/block 表 + 相关 ring 代际）；同一 token 内不换表。
2. CPU/predictor 只写 `inactive` 代的空闲/可回收段槽与状态页；**禁止淘汰 IN_USE 与当前/下一组保护集**（《共享基线》§4.2、§5）。
3. 切换点在 token 边界：compute 流 marker → copy 流等待 → 表发布 event → 下一 token 命令携带新 generation 指针；双缓冲表的旧代在所有引用它的 compute 命令完成前不得复用（`expert_slot_map.cpp:40-79` 已有同类 fence 范式）。
4. 段表/页表的具体双缓冲结构、lease/generation 字段归 `01/02/05`；本域依赖“表指针 + generation + 发布 event”这一最小契约。

### 4.3 缺专家：只用当前常驻专家，无 CPU 请求（含 fail-safe 边界）

- 目标架构**不存在 per-layer demand request-response**：GPU 不向 CPU 发 miss，不等待临时 H2D，CPU 不处理专家缺失；稳态由“97% 预测矩阵 + 下一组提前异步预取 + 当前/下一组保护集 + 双缓冲时间窗”使缺口趋近 0（命中率口径与测量归 `02/06`，此处不引用为保证值）。
- 极端缺口（预取未完成、槽位预算不足、会话冷启动）下，唯一允许的设备侧行为是**现有 grouped 契约的安全跳过**：`slot_map[e]<0` → 该 `(t,k)` assignment 直接 return、贡献 0（`gfx906_moe_grouped.cpp:56-57`），out 已由 `gpu_hip.cpp:648` memset 清零；**不做 skip+renorm、不做 rank9+ 替补、不做权重改写作为关键路径**（这些是已废止的“模糊专家”旧稿）。
- 设备侧必须累积 `missing_assignments / missing_mass(原始权重和) / all_miss_tokens` 计数（设备计数器，token 边界读），用于：① 质量回归与命中率对账；② 持续非零缺口时触发 `02` 的预取/预算策略调整（CPU 侧、token 边界，不进层内关键路径）；③ 超过 `06` 阈值时测试门 FAIL，而不是静默产出。
- 全 miss 时 routed 贡献为 0，常驻 shared expert（`qwen4_moe.cpp:38-73`，稠密权重不分页）仍正常设备累加，形成“shared-only”降级；该降级是**可观测的质量退化事件**，不是默认策略，也不允许用未定义的替补专家 id 硬填。
- 质量/对齐验证：固定 canonical prompt/seed 的 ids/text 零漂移基线（`11751 13 ...` / ` Paris. The capital of France is not London. Therefore, the capital of France`）；健康预算下缺口≈0 时新路径必须与基线逐 id 一致；压力注入（测试专用：强制若干 top-k 视为 absent、小槽位预算、关预取）只用于量化 skip 对 logits/PPL/接受率的影响，方法与门限归 `06`。

### 4.4 跨层数据依赖与 host 决策移除清单

目标态从热路径移除的 host 操作（均有现址）：

- router D2H 与 host `current` 构造：`qwen4_moe.cpp:27-33,:86-95`；
- per-layer `planLayer` 决策与 demand 分支：`qwen4_moe.cpp:142`、`expert_cache.cpp:195-285`（prefetch 规划可保留在 CPU 侧 token 边界/异步线程，但不得在 GPU 层内同步调用）；
- 每层 `flushSlotMapAsync` H2D 与两个 compute wait 包装：`qwen4_moe.cpp:149-153`（改为 token 边界批量发布 + 流依赖）；
- `waitForCompute` 硬 fence：`qwen4_moe.cpp:160`、`expert_slot_pool_load.cpp:227-253`（预取 copy 依赖由表发布 event 与流顺序覆盖；失败兜底 host sync 仅允许出现在初始化/致命错误路径）；
- 每层 `endStep/drainDemandLoads`：`qwen4_moe.cpp:221`、`expert_slot_pool_load.cpp:255-368`（demand 生命周期在新架构无消费者；预取槽状态机由 `02` 接管）；
- GDN/QSA/PLE/shared/HC 的逐层 D2H（§2.3–2.6）。

### 4.5 MTP rollback 的设备化方向

- 现状回滚依赖 host 全量快照（`qwen4_mtp.cpp:34-42`）与 GDN host mirror 回灌（`qwen4_gdn.cpp:134-146`）、`trunk_res_hist` host 向量（`qwen4_forward.cpp:140,:170`）。
- 目标：draft/verify 的候选状态在设备侧按 checkpoint 环保存（GDN state 设备 `state_dev/conv_dev` 已有 canonical，`qwen4_gdn.cpp:39-52`；QSA 私有缓存见 `qwen4_mtp_gpu.cpp:234,:481`；宽残差在 `kSlotHcRes` ring）。接受时提交代际，拒绝时只回滚表 generation/页 COW 指针与 ring 写指针，不做 D2H 镜像、不做同步 H2D 回灌。QSA KV 页回滚与 `05` 的页代际/COW 对齐；MTP 接入细节见 §6。

---

## 5. 状态/页表设备消费、错误统计与事件依赖

### 5.1 设备页表消费契约（本域视角，不重复 `01/05`）

- 统一入参形态（示意）：kernel 接收 `const DevicePageTable* pt`（或 `int32_t* pte_dev` + `uint32_t generation` + `int table_base`），由 `01/05` 的所有者定义 ABI 与 PTE 位域；本域保证：
  - 表内存设备常驻、双缓冲/多代际，发布走 copy stream + event；
  - kernel 对非法/未映射 PTE 不越界访问，写设备错误码（§5.3）；
  - 同一 token 内 KV append、attention、indexer、GDN state 访问使用同一 generation。
- 现有 block table 是可复用样板：`page_manager.cpp:445-474`（双缓冲 `bt_dev[2]`、`bt_active`、`bt_event`）+ `qwen4_qsa.cpp:65,:209,:226` 设备消费；目标是去掉 `syncBlockTableHost` 全量 host 重建（`page_manager.cpp:440-443`）与旧缓冲 host sync（`:451-455`），改为设备侧增量更新或 token 边界批量发布（具体归 `01/05`）。

### 5.2 GDN / QSA / indexer 状态消费要点

- GDN：step kernel 已设备更新 `state_dev/conv_dev`（`qwen4_gdn.cpp:85-88`）；目标删除 `:108-124` mirror D2H 与 `:134-146` 回灌，回滚走 §4.5 设备 checkpoint；按 session/layer 页表间接寻址由 `05` 提供。
- QSA KV：`ka.block_table` 已设备消费（`qwen4_qsa.cpp:209`）；删除每 token K/V 末行 D2H（`:273-276`）与 host `k_cache/v_cache` 镜像（`:266-267,:305-306,:333-334`），host 仅在 CPU reference/调试模式保留。
- QSA indexer：`qd.stats`（3×int64）与 `qd.err`（int32）已设备分配（`:31-32`），indexer/attention kernel 已写 `ia.stats/err_dev`（`:155-156`、`:217`、`:230`）；目标改为设备累积（§5.3），删除每层 `:271-272` 读取。
- PLE history：`pleHistoryDev` 已设备存在（`qwen4_ple.cpp:48`），删除 `:90-95` 的 hist D2H；host `ple_hist` 仅调试。

### 5.3 错误码与统计：设备侧累积、token 边界读取

- 现状：QSA 每层 D2H err/stats（`qwen4_qsa.cpp:270-285`），err 非零立即 throw（`:281-282`）；链级 host 计数在 `qwen4_stats.cpp:28-94`。
- 目标：
  1. 每 layer/每 kernel 阶段一个 sticky `err_code`（首错保留，不被后续覆盖）+ 饱和计数器（`miss_skip/missing_mass/renorm 仅统计、indexer 选择数、页未命中、事件超时等`），设备内存零初始化（初始化同步 H2D 仅在 init，如 `qwen4_qsa.cpp:33-35`）。
  2. token 边界由一次异步/批量 D2H 读取统计块（可与 logits 同批 `downloadSync`，复用 `qwen4_forward.cpp:162-167` 的边界），JSON 拼装仍在 `qwen4_stats.cpp`（新增 additive 块，不改既有字段语义）。
  3. 溢出策略：计数器饱和到 `UINT64_MAX` 并置 `stats_overflow` 错误位，禁止回绕；错误码与统计的守恒断言进 `06` checker。
  4. 致命错误（kernel launch 失败、表 generation 过期、未映射页且无合法降级）fail-closed：token 边界检查后抛错/走显式 CPU 回退，禁止静默 NaN/零输出。

### 5.4 事件 / fence / stream 依赖矩阵（无 host sync 证明）

| 依赖 | 生产方 | 消费方 | 原语（现有） | 禁止 |
|---|---|---|---|---|
| 段/页/表 H2D 完成 | copy stream | compute stream kernel | `gpu_event_wait_compute`（`gpu_hip.cpp:456-463`；用例 `qwen4_moe.cpp:150`） | host `eventSync` 等拷贝 |
| 旧代表 buffer 复用 | compute marker | copy stream wait | `gpu_compute_marker`+`eventWaitCopy`（`gpu_hip.cpp:450-471`；`expert_slot_map.cpp:52`） | 覆盖在途 compute 读取 |
| 激活/小表 H2D 排序 | copy stream | compute stream | `uploadAsync` 内 compute wait（`gpu_runner.cpp:83-86`） | 层内 D2H 排空 |
| 跨流统计/回传 | compute 完成 marker | copy D2H | `downloadSync` 现有 marker+wait_copy（`gpu_runner.cpp:113-119`），仅 token 边界保留 | 每层调用 |
| token 边界切换 generation | compute 完成 | CPU/下一 token | token-boundary event + 统计 D2H（`qwen4_forward.cpp:166-168`） | 层间等待 |

**“无 host sync”证明方法**（具体命令/阈值归 `06`）：① checker 校验 `host_sync_reasons` 分桶守恒（`check_w5_stats.py:217-220`）且新路径 `CHAIN_BOUNDARY/DEMAND_MISS/MOE_ASSIGN` 层内桶归零，仅 TOKEN 桶≈tokens；② `host_boundaries`（`downloadSync` 次数）从 283/fwd 降到 ≈1/fwd（或 GPU sampling 后仅 token id 小拷贝）；③ 静态扫描器（现 `engine/tests/perf/check_async_blocking.py` 为旧 demand 口径，见并行稿 `00:134`）新增“连续链热路径禁字面 `gpu_event_sync/gpu_compute_sync/gpu_h2d_sync/gpu_d2h_sync/downloadSync`”硬门，白名单仅 init/teardown/token 边界；④ 设备侧时间戳/事件时间线证明 copy/compute overlap，避免重蹈“只降 sync 数但 TPS 不升”的覆辙（报告 `STAGE3_TRUE_ASYNC_FUSION_20261228.md:398`）。

---

## 6. MTP GPU 接入连续链与设备表

### 6.1 现状与接入点

- 默认 `SI_MTP_GPU=cpu`（`qwen4_mtp.cpp:26-31`）保持不变，直到 GPU 路径在 `06` 门限下达标；GPU 草稿为显式 opt-in。
- 现状 MTP MoE 是私有 `ExpertCache`（layer 40）+ demand-only `planLayer`（`qwen4_mtp_gpu_moe.cpp:28`），与 trunk 的 `runtime_->experts()` 隔离（`:10-14`）；MTP QSA 有私有页池/缓存（`qwen4_mtp_gpu_qsa.cpp`，`qwen4_mtp_gpu.cpp:234,:481`）。
- 目标接入：
  1. **同一套连续执行设施**：draft step 与 verify 都作为 compute stream 上的设备 DAG 提交，复用 `DeviceActivation` ring 与设备 HC/GDN/QSA/MoE 核；删除 `qwen4_mtp_gpu_moe.cpp:69-82` 的 `moe_x` 同步 H2D、`gpu_compute_sync`、out D2H，改为设备指针直连 HC。
  2. **只读设备表**：MTP 私有专家层（layer 40）同样消费 active segment table（可由 `02` 的段表为 MTP 层预留段，或保留私有表但由 CPU 预取发布、无 per-step host plan）；取消 `planLayer` demand 与 `setAssignmentsHost`（`:28,:31`），assignment 走设备 D2D/直写。
  3. **页表/状态**：MTP 私有 QSA 页表与 trunk 共用 `01/05` 设备页表 ABI；`flushBlockTableAsync` 的 compute wait 范式（`qwen4_mtp_gpu_qsa.cpp`，inventory `:151`）推广到段表。
  4. **回滚设备化**：draft 候选的 GDN/QSA/PLE/HC 状态用设备 checkpoint 环或页 COW 代际（§4.5）；`trunk_res_hist`（`qwen4_forward.cpp:140,:170`）与 `snapshot_target`（`qwen4_mtp.cpp:34-42`）的 host 拷贝在 GPU 路径退出热路径。
  5. **统计单列**：MTP 每 step 的 host_syncs/阶段归因沿用 inventory MB-7 埋点（`STAGE3_KERNEL_FUSION_INVENTORY.md:264`），与 trunk 口径分开报告；`check_mtp_gpu_alignment.py` 继续做 logits/ids 对齐。

### 6.2 已知失败模式（接入时必须有测试/防护）

- 事件泄漏：MTP teardown 双流 sync（`qwen4_mtp_gpu.cpp:272-280`）与事件池复用须保证所有 event 释放/归池，`events_live` 测后归位（基线 323，报告 `:345`）。
- UAF：ring/页/段槽在 compute 未完成时被 copy 流复用（必须 consumer marker fence，§3.2）；故障注入 `SI_MTP_GPU_FAULT=init/session/step`（`:77-95`、`:338,:349`）下不得释放仍在途缓冲。
- 跨流 hazard：MTP 私有 PM/EC 与 trunk 共享 `shallow-infra-memory` 租约，COW/reset/会话失效重绑顺序不能变（inventory `:394`）。
- 表代际过期：draft/verify 跨越 token 边界时不得读到已切换的 inactive 表；verify 必须绑定 trunk 提交代际。
- 未映射页/段：缺段/缺页走 §4.3/§5.3 的设备错误与 fail-safe，不得越界。
- 错误统计溢出与嵌套：MTP 多 step 计数为累计值，token 边界读取后清零策略需明确（建议 per-token 快照 + 累计双通道）。
- 接受率回退：连续化不得改变数值；MTP acceptance（现基线约 0.70 口径见 W5/MTP 报告）与端到端 TPS 单独对比，禁止用“sync 数下降”替代收益（报告 `:398` 教训）。

---

## 7. 分阶段迁移计划（POC 切片；测试门以 `06` 为准）

> 每切片独立 worktree/分支、独立 PR、默认 flag 关闭可回退；GPU 测试一律 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；不启动 llama-server 并核验 `:8080` free；测后 VRAM 回 `90,603,520 B` 量级、KFD 无本 worktree PID；单文件软 600–800/硬 900 行。

- **P0 证据与红线（纯增量、不改默认行为）**
  - 固化 283/fwd 与 10629/9029/6162 三套口径的复跑脚本与 JSON 归档（`06` 提供命令）；补“连续链热路径禁 sync”静态扫描原型（区别于旧 demand 扫描）；在 `qwen4_stats.cpp` 增加设备计数器/统计块 schema 预留（additive，默认零）。
  - 门：W1–W5、W7 sync/device_act、MTP smoke 全绿，ids/text 零漂移，host_syncs 与基线一致。
- **P1 激活链设备常驻收口（在 `SI_W7_DEVICE_ACT` 基础上转正目标路径）**
  - GDN/QSA/PLE/shared expert/MoE 输出改为设备指针返回；`hc_combine_device` 直接吃设备 block（消除 `qwen4_hc.cpp:150-155` 的 block H2D）；删除 PLE res refresh（`qwen4_forward.cpp:84-92`）；固定 scratch ring 替换 grow-only；每层 `downloadSync` 归零，仅保留 token 边界 logits（+调试 res）。
  - 门：canonical W5 ids/text 与 `11751 13 ...` 完全一致；W7device 对拍；`host_boundaries` 从 283/fwd 降至 ≈1/fwd（logits）；reason 守恒；VRAM/事件卫生。
- **P2 设备路由与表消费（与 `02` 联合，依赖段表/页表 ABI 冻结）**
  - router ids/weights/probs 留设备；probs 异步 D2H ring 供 predictor；删除层内 host `planLayer`/slot_map H2D sync/demand 热路径；active generation 冻结与 token 边界切换；设备错误/统计 token 边界读取；缺专家仅 skip fail-safe + 计数。
  - 门：flag-on 健康预算下 ids 零漂移、`DEMAND_MISS/MOE_ASSIGN` 层内桶趋零、无 `planLayer` 层内调用；force-miss/小槽位压力测试（方法归 `06`）计数守恒且不崩溃；预测预取与 compute overlap 时间线证据。
- **P3 命令提交与 MTP 连续链**
  - host 整 token 预排 enqueue（形态 A 固化）；MTP draft/verify 接入设备 ring/表与设备 rollback（§6）；HIP Graph microbench 决定是否上形态 B。
  - 门：MTP `--mtp-gpu` smoke 与 `check_mtp_gpu_alignment.py` 通过；MTP 每 step host_sync 显著下降且事件/页无泄漏；故障注入全过。
- **P4 热点融合（可选，数据驱动）**
  - router+topk+段表查询融合、HC mix/combine 融合、shared+grouped 设备合并、QSA 尾段融合；仅在 profile 证明 launch/访存瓶颈后进行；不做全模型 mega-kernel。
  - 门：性能可重复 benchmark（目标方向 60 TPS，**分阶段实测汇报，不虚报**；当前基线约 2.3–2.5 TPS），数值容差与质量集门限由 `06` 定义。

---

## 8. 关键不变量（实现评审 checklist）

1. **INV-1 层内零 host 阻塞**：常规 decode 路径每层无 `downloadSync/gpu_event_sync/gpu_compute_sync/gpu_h2d_sync/gpu_d2h_sync`；唯一常规边界是 token 边界。
2. **INV-2 设备指针贯通**：层间激活/state/router 结果/表全部设备指针；host `std::vector<float>` 不出现在生产 GPU 路径签名（debug/reference 除外）。
3. **INV-3 表代际冻结**：一个 token 的所有 kernel 读同一 active generation；CPU 只写 inactive；切换仅在 token 边界 event fence 后。
4. **INV-4 无 demand 补救**：GPU 不发 miss 请求、不等待临时 H2D；缺失仅按 §4.3 fail-safe skip + 计数；CPU 不处理专家缺失。
5. **INV-5 不驱逐活跃集**：只回收非活跃且非 IN_USE/保护集的段/页；lease/generation 防止 CPU 覆盖在途读取。
6. **INV-6 流依赖完整**：跨流只有 event/fence；copy 流不得在 compute 消费完成前复用目标缓冲（含 ring/表/assignment）。
7. **INV-7 状态一致**：GDN/QSA/KV/indexer/PLE/MTP 快照在同一代际；rollback 只切代际/指针，不做 host mirror 回灌。
8. **INV-8 错误可观测且 fail-closed**：设备错误 sticky + 饱和计数，token 边界读取；致命错误不静默产 NaN/零输出。
9. **INV-9 数值回归**：默认新路径（或 flag 关闭时的旧路径）ids/text 与基线逐字一致；任何容差放宽须经 `06` 与 Main 决策并记 DESIGN_LOG。
10. **INV-10 资源卫生**：事件/缓冲/页/段无泄漏（`events_live` 测后归位），VRAM 回 `90,603,520 B` 量级，KFD 无残留 PID，`:8080` 空闲，llama-server 不启动。

---

## 9. 主要失败模式与缓解

| 失败模式 | 触发场景 | 缓解/检测 |
|---|---|---|
| 跨流 UAF/覆盖 | 去掉每层 sync 后 copy 流复用在途 ring/表/assignment | consumer marker fence + 双缓冲代际；事件池泄漏斜率测试；故障注入 |
| 表代际过期 | 预取/换页在 token 中途发布 | token 开始快照 generation；kernel 校验表代际；切换只在边界 |
| 未映射页/段越界 | 长上下文、冷启动、预算不足 | PTE/段表哨兵 + 设备 err；合法降级（skip/shared-only）；禁越界访问 |
| 事件泄漏 | MTP/预取/表双缓冲事件未释放 | event 池 created/reused/free 与 `events_live` 斜率门；teardown 双流 sync |
| 错误统计溢出/丢失 | 长生成、多 MTP step | 饱和计数 + overflow 位 + 每 token 快照 |
| 预测器反压 | probs ring 满或 predictor 慢 | 异步 ring 丢旧代（只保留最新）+ 覆盖计数；predictor 不得进入 GPU 关键路径 |
| 预取未命中致 skip 升高 | 97% 命中率在分布漂移下降 | `missing_mass` 埋点 → 调 `02` 预算/预测；超阈值 FAIL 而非静默 |
| graph 指针失效 | HIP Graph 捕获后表/ring 指针变化 | 固定 ring 地址 + graph exec update；不支持则回退形态 A（§3.7） |
| 数值漂移 | 设备合并/融合 kernel 累加顺序变化 | 固定 seed/canonical ids + 逐 token logits 对拍 + 小样本 PPL（`06`） |
| 只降 sync 不提 TPS | host sync 墙钟性质变化（报告 `:398`） | 同时报 wall 时间、copy/compute overlap、TPS；不以 sync 数单一指标验收 |

---

## 10. 开放问题（需 Main / `01/02/05/06` 协同决策）

1. **HIP Graph 可行性**：gfx906 + ROCm 6.3.3 下 `hipGraph` 捕获/实例化/`graphExecUpdate` 对跨流事件与动态表指针的支持度，需独立 microbench（P3 前不阻塞 P1/P2）。
2. **设备页表 ABI 与段表 ABI 对齐**：`01/05` 的 `DevicePageTable` PTE 位域、`02` 的 `ExpertSegmentTable` 是否复用现有 `int32 slot_map[n_experts]`（`gpu.hpp:119`）还是新 segment id 空间；本文件只约束消费契约。
3. **probs ring 深度与 predictor 时延**：ring 槽数、D2H 节奏（每 token 一层 vs 每层）、predictor 线程与 GPU 的时间窗测量；97% 命中率的统计口径（top-k 集合重叠/质量加权）归 `02/06`。
4. **采样下沉程度**：token 边界仅回 token id（设备 sampling）还是保留 logits D2H（vocab 约 152k×4B≈0.6 MB/token）；影响 `host_syncs/token≈1` 的最终形态与温度/top-p 算子完备性。
5. **“G1/G2”标签来源**：任务描述提及 G1/G2，但 `a1625bc` 仓库文档/代码仅检索到 M0–M4 与 W8-0x；若 G1/G2 来自其他并行线草稿，需 Main 提供映射，本稿不臆造。
6. **6162 口径固化**：`SI_W5_EXPERT_ASYNC_DEMAND=1 → 6162` 目前仅见并行设计稿 `00:133/04:21` 与 `10629−4467` 算术自洽，需 `06` 在 flock 下复跑并归档 JSON/日志（含 sha16 `264a18a0c0e4c3ef` 复核）。
7. **PLE 放置边界**：CPU 做 ngram hash + 大表 gather（现状 `qwen4_ple.cpp:6-41`）后小 emb 异步 H2D 是否为终态；是否需要设备 hash/gather，取决于小 emb H2D 与 CPU 耗时实测。
8. **MTP verify 批量与 ring 容量**：D-token draft/verify 批量前向对 scratch ring 深度、页表代际与 checkpoint 环大小的需求，需与 `05` 页池预算联算。
9. **60 TPS 目标的阶段化**：共享基线给出 60 TPS 方向；当前约 2.3–2.5 TPS，需以 P1–P4 实测分阶段汇报，禁止预设达标时间或虚报。
10. **旧文件处置**：`docs/QWEN4_HIP_BACKEND_ANALYSIS.md` §2.5(6)、`W4_EXPERT_DEVICEPLAN_CONTRACT.md` A2、`STAGE3_TRUE_ASYNC_FUSION_20261228.md` 旧目标表述的 superseded 标注由协调线在 `00/DESIGN_LOG` 统一处理；本文件仅声明口径优先级。

---

## 11. 证据索引（`a1625bc`，只读核对）

**引擎代码（file:line）**

- 主循环/边界：`engine/qwen4_forward.cpp:43-207`（层循环 `:74-133`；dev head 边界 `:148-170`；legacy head `:171-186`；state reset `:14-41`）
- HC：`engine/qwen4_hc.cpp:8-52`（launch）、`:55-77`（mix D2H）、`:123-141`（combine host roundtrip）、`:143-164`（device combine，block 仍 H2D `:150-155`）
- GDN：`engine/qwen4_gdn.cpp:39-52`（设备 state）、`:85-103`（step/out）、`:105-131`（mirror D2H）、`:134-146`（host→device 回灌）
- QSA：`engine/qwen4_qsa.cpp:8-35`（temps/err/stats）、`:40-85`（PM/block table）、`:88-181`（投影/indexer）、`:209,:226`（block_table 消费）、`:249-285`（5 参边界与 host mirror）、`:299-337`（CPU 参考/host 缓存）
- PLE：`engine/qwen4_ple.cpp:6-41`（host hash/gather）、`:43-97`（设备核 + `:90-95` D2H）
- MoE/缓存：`engine/qwen4_moe.cpp:6-36`（router+D2H）、`:38-73`（shared+D2H）、`:75-178`（routed/plan/等待/grouped）、`:188-225`（生产分支）；`engine/expert_cache.cpp:117-381`（planLayer）；`engine/expert_slot_pool_load.cpp:19-139`（load/同步 demand）、`:209-253`（pollGlobal/waitForCompute）、`:255-368`（drain/endStep）；`engine/expert_slot_map.cpp:19-98`；`engine/expert_assignment.cpp:86-145`
- 后端/runner：`engine/gpu_hip.cpp:72-73,:179-187,:411-471,:574-651`；`engine/gpu_runner.cpp:56-153`
- 统计：`engine/qwen4_stats.cpp:28-94,:96-163,:211-238`；`engine/gpu_sync_pipeline.hpp:29-38`
- 页表：`engine/page_manager.cpp:440-489`（block table 双缓冲）、`:659-666`（waitCopies，报告引用待复核）
- MTP：`engine/qwen4_mtp.cpp:26-42`（默认 cpu/快照）；`engine/qwen4_mtp_gpu.cpp:18-25,:77-95,:272-280,:392,:570,:586`；`engine/qwen4_mtp_gpu_moe.cpp:1-88`；`engine/qwen4_mtp_gpu_qsa.cpp`
- kernel/契约：`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_moe_grouped.cpp:28-95`（skip `:54-57`、atomic combine `:92`）；`.../gfx906_moe_ops_kernels.cpp:9-70`；`engine/gpu.hpp:109-148`（`-1 skip` 契约 `:119`）
- 测试门：`engine/tests/check_w5_stats.py:119-184,:217-244`（reason 守恒/async 计数）、`engine/tests/run_w5_tests.sh:135-160`、`engine/tests/run_w4_tests.sh:71-97`、`engine/tests/run_w7_device_act.sh`

**报告/设计（历史与口径来源）**

- `docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md:10,:31-32,:48-55,:70,:104-118,:295,:345,:373-398,:419,:438`
- `docs/reports/PERF_ACT_W5_CHAIN_20261228.md:63,:95`；`docs/reports/W7_01_SYNC_PIPELINE_IMPL_DESIGN.md:15,:35,:45`
- `docs/reports/STAGE3_KERNEL_FUSION_INVENTORY.md:102,:112-121,:151,:180,:200,:204,:263-264,:280-327,:383-394`
- `docs/reports/MTP_IMPLEMENTATION_20261227.md`、`docs/reports/MTP_LANDING_PLAN_20261227.md`（CPU MTP 实现与快照/回滚面）
- 并行设计稿（建设中，口径待 `06` 复跑）：`/home/wpp/si-wt/arch-docs/docs/design/00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md:131-134`、`04_SYNC_D2H_INVENTORY_AND_HARD_FENCES.md:21-22`
- 统一基线：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`

> 本文为只读分析与设计留痕，未修改 `/home/wpp/shallow-infra` 主工作区，未运行 GPU 测试，未读取 `docs/SSH.md`。
