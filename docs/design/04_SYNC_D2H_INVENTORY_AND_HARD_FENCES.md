# 阶段 3 同步/D2H 清单与硬边界（Sync & Transfer Inventory）

- 状态：**设计稿 v1（2026-12-28）**
- 基线：`main@a1625bc`（PR #1–#5 已合并）
- 负责人：架构文档协调线（worktree `/home/wpp/si-wt/arch-docs`，分支 `gpu/design-arch-docs`）
- 证据来源：A 线报告 `docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md` §4.1/§11.4（283 边界/fwd 精确表）、`docs/reports/W9B_REPORT_20261228.md`、PR #4 C3 独立验证 `REVIEW_B_PR4_C3_2ECD87C_20261228.md`、源码 `engine/qwen4_*.cpp`、`engine/expert_*.cpp`、`engine/predictor_bridge.cpp`、`engine/qwen4_mtp_gpu*.cpp`（均为 `main@a1625bc` 现状；行号以当前树为准，改动后需同步更新本表）。
- 关联文档：目标模型见 `00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`；专家段表/预测预取见 `02_*`；连续执行/设备路由见 `03_*`；状态页表见 `01_*`/`05_*`；验收门见 `06_*`。

---

## 1. 目的与口径

本文逐点登记当前 decode 路径上所有 host-visible 同步（`downloadSync`/`hostSync`/`eventSync`/`computeSync`）、H2D/D2H 传输与 host 侧等待/规划，并给出**阶段 3 目标形态下的消除方案、硬边界与失败模式**。阶段 3 硬边界（用户目标）：

1. **普通 decode 每 token 仅允许必要的 token 边界通信**（最终 logits/token 结果；可进一步 GPU 采样只回 token id）。目标 `host_syncs/token ≈ 1`（或更低）。
2. **每层 `downloadSync`/host activation roundtrip 归零**；层间不把激活/残差/state/router ids 等中间量回 host。
3. **默认路径无 per-layer host `planLayer`/slot_map 构建同步、无 demand/miss 请求、无 CPU 补救、无等待临时专家 H2D**。
4. **错误码/统计设备侧累积，token 边界读取**；不得通过省略检查来换同步下降。
5. **冷启动/长上下文换页/会话恢复异步化**，不阻塞当前 active token 关键路径；不把跨流依赖错误地当作同步无害。

> 基线说明：`main@a1625bc` 默认 20 forwards 统计 `host_syncs=10629`（531.45/fwd），分桶 `[other 502, chain 5640, token 20, moe_assign 0, demand 4467, ...]`，`host_boundaries=5660`（283/fwd）；`SI_W7_DEVICE_ACT=1` 时 9029（451.45/fwd，chain 4040/demand 4467）；`SI_W5_EXPERT_ASYNC_DEMAND=1` 时 6162（demand 归零，async 阻塞等待 4467 次/428.113ms → 0，blocking_loads 1489→0）。
> **注意**：async demand 收口是阶段 2 成果，不代表阶段 3 达标；阶段 3 要消除下表中所有逐层 chain/token/plan 边界，而不是仅将 demand 变异步。

### 1.1 边界类型定义

- **HOST SYNC / downloadSync**：host 等待 GPU 完成并把结果拷回 host（阻塞 host 调用线程，计入 `host_syncs`）。
- **H2D Sync**：host→device 同步上传（host 阻塞等待完成或资源就绪）。
- **D2H**：device→host 拷贝；异步 D2H（copy stream + event/ring）不阻塞 host，但若每层发生且需 host 消费仍属层内回传；目标仅 token 边界 host 消费。
- **eventSync / computeSync**：host 显式等待 GPU event/compute 完成（`be_->eventSync`、`gpu_compute_sync`、`gpu_h2d_sync`、`gpu_d2h_sync` 等）。
- **host plan/decision**：host 根据 D2H 结果计算下一层执行决策（如 `planLayer`、host router/topk、host apply_ple、host HC 合并等），即使不直接 sync 也破坏连续执行。

---

## 2. 逐点清单：当前 283 边界/fwd 构成与消除方案

下表对应 A 线报告 §4.1 的 283 host-boundary/fwd 精确表（默认 main 口径，20 fwd）。类型与行号已对照当前树；`keep_inject_device` 等开关不改变目标终态（终态全部设备驻留）。

| # | 站点 | 当前 file:line | 每 fwd 次数 | 类型 / 传输内容 | 目标状态 | 消除方案（对应专题） |
|---|---|---|---:|---|---|---|
| 1 | `hc_mix` attn/ffn（含 head hc_mix） | `engine/qwen4_hc.cpp:64-78`（`mixed_` 下载 `:74`，inject 可选 `:70-72`） | 80（2×40；加 head 1 属 token 边界） | downloadSync；mixed/residual→host，供 GDN/QSA/MoE host 编排消费 | **消除（0/fwd）** | HC 改为 device pointer 链：`mixed` 交 GDN/QSA/MoE kernel 直接读 device scratch，不下载；host `res`/`mixed_` 仅调试 dump 路径（`!dump_enabled`）。见 03 §HC |
| 2 | `gdn_forward` state/out | `engine/qwen4_gdn.cpp:108-124`（`st.ssm`,`st.conv_hist`,`out` 三下载 `:114-117`，`downloadSync :124`） | 30（30 GDN 层 × 1 次 batched；3 个 tensor） | downloadSync；SSM state + conv hist + out 回 host；存在 `st` 镜像 | **消除（0/fwd）** | GDN 输出 `out_dev` 交 HC combine/MoE 设备链；state 留 device session 页表（01/05），不建 host mirror；去除 `sync_gdn_device_from_host`（`:134-145`）回滚镜像，改用设备 checkpoint/快照或页粒度回滚（03 §GDN/MTP） |
| 3 | `qsa_forward` 5-tensor batch | `engine/qwen4_qsa.cpp:266-279`（`downloadSync(reqs,5)`: err/stats/k/v/out） | 10（10 QSA 层 × 1 次 batched；5 个 tensor） | downloadSync；err_code、indexer_stats[3]、K/V 写 host `st.k_cache/v_cache`、attn out 回 host | **消除（0/fwd）** | err/stats 写 device memory 累积（token 边界读取）；K/V 直接写设备 KV 页（页表查物理页，01/05）；out 留 device 交 output projection/HC；删除 host `k_cache/v_cache` 镜像与 `ensure_qsa_device_temps` per-forward 大分配（改为页池/常驻 temp arena）；`qsaIndexerPoolsDev:137` 保留但由页表管理 |
| 4 | `hc_combine`（legacy / device flag 下残余） | `engine/qwen4_hc.cpp:130-140`（legacy down `res` `:138`）；`hc_combine_device:143-164`（部分路径已省下载，但完整默认链仍经 host 传 block） | 80（2×40） | downloadSync；combine 后 `res` 回 host；`hc_combine_device` 仍接受 host/device block 二选一 | **消除（0/fwd）** | `hc_combine_device` 成为唯一主路径并全 device pointer（res/block/inject 均 device）；legacy host `hc_combine` 仅参考；与 `qwen4_forward.cpp:114,129` 设备链接通 |
| 5 | `moe_route_w3` router | `engine/qwen4_moe.cpp:6-35`（`downloadSync(reqs,3)` `:32`：probs/ids/weights） | 40（40 MoE 层 × 1 次 batched） | downloadSync；top-k ids/weights/probs 回 host；host 侧构建 plan | **消除（0/fwd）** | router ids/weights 留 device，直接喂设备侧 `ExpertSegmentTable` lookup + grouped kernel（02/03）；probs 通过 `PredictorBridge::submitAsync` copy stream 异步 D2H 到 SPSC ring 供 CPU 下一 token 预测，不阻塞当前层；`moe_route_w3` host 返回结构降级/移除 |
| 6 | `run_w3_shared_expert` | `engine/qwen4_moe.cpp:38-70`（`:69` 下载 out） | 40 | downloadSync；shared expert 输出回 host | **消除（0/fwd）** | shared expert 输出留 device，与 routed expert 输出在 device 合并后再走 HC combine；仅保留 host 合并为 legacy 参考；kernel 侧可融合/连续 launch（03 §MoE） |
| 7 | PLE `apply_ple_w3` | `engine/qwen4_ple.cpp:43-97`（`:66-67` upload emb/res；`:94` `downloadSync(reqs,2)`：res + ple_hist） | 1（PLE layer=1） | downloadSync；upload emb/res，下载 res + hist | **消除（0/fwd，含 upload）** | PLE 小投影/门控/conv 在 device 直接读 device residual 和 session hist；hist 留 device/session 状态（可页化，见 05）；大表 hash/查表可留 CPU，但只异步预取/不阻塞主链。`apply_ple_w3` 的 host emb/res 输入改 device 输入（03 §PLE） |
| 8 | `head hc_mix` | `engine/qwen4_forward.cpp:153`（`hc_mix_launch` 后仍下载 `mixed`，A 报告 §4.1 记录）；`engine/qwen4_hc.cpp:64-78` 共用下载路径 | 1（head 阶段，token 边界前） | downloadSync；head HC mix 后的 `mixed` 回 host 供 legacy `lm_head matvec` | **消除（0/fwd）** | head `hc_mix` 走设备常驻（`hc_mix_dev`/`hc_mix_launch` 不下载），输出 `mixed_dev` 直接喂设备 `matvecDev` 写 `kSlotHeadLogits`；仅保留 lm_head token 边界（03 §Token Boundary） |
| 9 | `lm_head` token 边界 | `engine/qwen4_forward.cpp:148-166`（`matvecDev` + `downloadSync(reqs,2)` `:166`）；legacy `:172-174` | 1（token 边界；唯一允许的常规 host sync） | downloadSync；logits（+ 当前 `res`）回 host，供 host 采样/下一 token | **保留为唯一常规边界（合并/精简）** | 保留 token 边界 logits D2H + host 采样（1/token）；`res` 若仅 MTP/hist 用途，迁到 device checkpoint/hist（设备侧），不随 token 回传；长期可 GPU sampling 只回 token id（03 §Token Boundary、06 §1） |
| 10 | 其余 `other`/eval 边界 | `qwen4_forward.cpp` 中 eval/lm_head、`qwen4_stats` 聚合之外的外围同步；A 报告 §4 分桶 other=502/20fwd | 基线统计 `other=502`/20fwd≈25.1/fwd（A/C 报告 §11.4 口径） | 主要为 qsa err/stats、session/KV page manager、runtime/session eventSync、冷启动等 | **按来源逐项消除/降为 token 边界或异步** | session/KV page store 冷路径异步化；QSA err/stats 归 device 累积（#3）；page manager 事件不进入每层路径；MTP 私有同步链单独治理；具体拆分在 03/05/06 与 C 线盘点表对齐 |

**合计（A 报告 §4.1）**：hc_mix 80 + gdn 30 + qsa 10 + hc_combine 80 + router 40 + shared 40 + PLE 1 + head hc_mix 1 + lm_head 1（token）= **283/fwd**（`host_boundaries=5660=283×20`；其中 lm_head token 边界 1/fwd，其余 282/fwd 为 CHAIN 边界）。目标：**层内 + 规划边界全部 0；仅 token 边界 1/token**（若 GPU sampling 只回 token id 可进一步降至 ~0 host-visible logits/采样同步，但 token id 仍需宿主消费以发下一 token，见 §5 开放问题）。
> P2 `SI_W7_DEVICE_ACT=1` 后剩余 CHAIN 202/fwd 的构成（A 报告 §11.4）：hc_mix 80 + GDN 30 + QSA 10 + router 40 + shared 40 + PLE 1 + PLE 层 dev 模式 host `res` 刷新 1（临时边界，抵消 head #8 的 −1）。

---

## 3. 非 `downloadSync` 但破坏连续执行的 host 同步/等待清单

| 站点 | 当前 file:line | 频次/表现 | 目标处置 |
|---|---|---|---|
| per-layer `planLayer`/slot_map 构建 | `engine/qwen4_moe.cpp:127-160`：`planLayer:142`、`setAssignmentsDevice:146`、`flushSlotMapAsync:149`、`waitComputePreferred:150,153`、`waitForCompute:160` | 每层 40 次 host 决策/slot_map 上传/fence 等待；`slot_map` 忙时 host sync `engine/expert_slot_map.cpp:19-65`（`:25,:55,:65 eventSync`） | 目标删除 per-layer host planLayer：CPU 只在 token 边界之外写 inactive 段表；GPU 设备侧查冻结 active `ExpertSegmentTable`；map 切换用 copy wait/consumer marker 非阻塞；无 host sync（02/03） |
| `endStep()` per-layer broker drain/poll | `engine/qwen4_moe.cpp:221` `runtime_->experts()->endStep()`；`engine/expert_slot_pool_load.cpp:122,145,186,216,317` `broker_.poll()`；`:113-122` host-blocked `eventSync`；`:235-249` wait compute/fallback `eventSync`；`:296 eventSync` | 基线 batch_poll=518/20fwd（26/token 级）；旧 async demand 口径 async 阻塞等待已 0（4467 次），仍存在 per-layer drain 调度 | 目标节点：token 边界一次 drain/pollGlobal；层内不 poll；不触发 demand 路径；`wait_fallbacks=0`；旧路径标记 legacy 或删除（02/06） |
| deferred eviction/回收 fallback | `engine/expert_cache.cpp:174-178`（禁 host eventSync fallback 的新路径）、`:232-237`（`eventSync` fallback + `broker_.poll`）；`:232-237` 仅在 compute marker 不可用时回退 | 驱逐/回收边界若 marker 不可用会 host sync | 目标所有驱逐由 CPU 预取线程在 inactive 槽执行，不以 GPU 计算为依赖；不得走 host eventSync；若 marker 缺失 fail-closed 并记录，不得回退阻塞（02） |
| `qwen4_moe.cpp` legacy routed/shared host 输出 | `engine/qwen4_moe.cpp:197-221` legacy `moe_forward`：`moe_route_w3` + host shared + `endStep` | legacy/非 device_act 默认逐层 host 串行 | 目标路径（设备链）不走 legacy；legacy 保留回归参考，不纳入默认性能验收 |
| token 边界 `downloadSync(reqs,2)` | `engine/qwen4_forward.cpp:148-166`（logits + res；`SI_W7_DEVICE_ACT=1`） | 1/token（20/20fwd） | 允许保留 logits（合并为 1 次）；`res` 去掉或 device 侧保存；目标 1/token |
| MTP GPU 私有同步链 | `engine/qwen4_mtp_gpu.cpp:24,278,374,392,414`；`qwen4_mtp_gpu_qsa.cpp:49-75,187-199`（`gpu_h2d_sync`/`gpu_compute_sync`/`gpu_d2h_sync`）；`qwen4_mtp_gpu_moe.cpp:35-81`（私有 cache demand/同步） | 默认 CPU；opt-in GPU 实测 W8 `gpu_d2 = 60.3 sync/step`（C 线报告），私有 `GpuChainRunner::matvec` 每调用 alloc×2+h2d_sync+d2h_sync+free（11 次/step） | 不属于主 decode 默认路径；目标接入连续链/设备表 + 设备 checkpoint/快照回滚；在 03 中定义迁移；未接入前明确 opt-in/默认关，不得混入主路径指标 |
| QSA `ensure_qsa_device_temps` per-forward 分配 | `engine/qwen4_qsa.cpp:8-30,85` | 每次 forward 重新分配 raw_cache/scores/sel_pools/cells，破坏静态图/带来分配/同步开销 | 纳入 01/05 页池/常驻 temp arena；kernel 接收页表句柄；禁止每 forward 大分配（03/05） |
| session/KV page store 同步 | `engine/engine_runtime.cpp:491-523` 初始化/attach `PageManager`；`engine/page_manager.cpp`/`session_state*` 的冷路径 eventSync | 基线 `other` 中约 25.1/fwd 含 session/KV page manager | 冷路径异步/重叠；活跃 session 状态页常驻更新，页换入换出不阻塞当前 token；异常路径 fail-closed 并统计（05/03） |
| QSA/GDN 错误/统计回传 | `engine/qwen4_qsa.cpp:279`（随 #3）、`engine/qwen4_gdn.cpp:124`（随 #2）；`engine/qwen4_stats.cpp:28-90` | 每层随 batch 下载 err/stats；host 聚合 | device 侧累积计数器/错误码；token 边界单次读取校验；`statsJson` 输出结构兼容（03/06） |
| predictor host 提交/轮询 | `engine/qwen4_moe.cpp:99,112,123`（`submitHostProbs`）；`engine/predictor_bridge.cpp:52-70`（TopKArgmax）、`:170-229`（未启用的 submitAsync）、consumer 1ms 轮询 | host 喂 probs、prediction 在当层才用于 prefetch（提前量≈0）、`publishMap` 丢弃 token_idx 无法校验过期 | 改用异步 `submitAsync` copy ring；预测提前一 token/窗口在 token 边界/层收尾触发预取；带 token_idx/generation 校验；consumer 不阻塞推理（02/03/06） |

---

## 4. 硬边界（阶段 3 不可退让）

### H1. 默认 decode 路径每层零 host-visible 同步与零层间 host activation
- 每层不得出现 `downloadSync`/`eventSync`/`computeSync`/host 激活上传/下载；层间以 device pointer/固定 scratch ring 接力。
- 允许的 host 等待仅在：token 边界（logits/token 回传）、冷启动/会话恢复（不阻塞 active token）、错误 fail-fast 路径、以及显式调试 dump 模式（默认关闭；dump 模式不可作为性能验收路径）。
- 静态扫描 + 运行时 reason 分桶双证据：默认路径每层 downloadSync 站点=0（新增站点直接门禁失败，见 06）。

### H2. 无 demand / miss 宿主路径
- 推理主路径不得向 CPU 发起 expert miss 请求，不得等待临时专家 H2D，不得由 CPU 临时搬专家补救。
- 旧 `issueExpertLoad(demand=true)`/`planLayer`/`waitForCompute` 等 demand 路径仅可作为 legacy 调试/回归，并在新主路径上禁用；线上默认若仍有 demand reason 计次 >0 视为未达标（02/04/06）。

### H3. 预测预取与当前 token 代际隔离
- GPU 当前 token 只读冻结 active generation 的段表/页表；CPU 预测/预取只写 inactive/free 段或页；token 边界 event/fence 原子切换。
- 不得淘汰 IN_USE/当前活跃/保护集；缺页/缺段 fail-closed，不得静默等待 H2D 或回退 host 计算。
- 预取 H2D 必须以整 segment 为粒度在 copy stream 上与 compute 重叠；最迟在下一 token 边界前完成并发布；若未完成，下一 token 只能按冻结表可用集合/既定语义运行，不得临时阻塞补 H2D。

### H4. 唯一常规通信边界 = token 边界
- 目标 `host_syncs/token ≈ 1`：最终 logits D2H + host 采样（可进一步 GPU sampling 仅回 token id）。
- 错误码/统计/计数器 device 累积，token 边界读取一次；不允许逐层回读统计。
- `history`/`position`/采样状态边界更新可留 host，但不得触发层内同步；若未来 GPU sampling，则 token id 回传是唯一宿主可见结果。

### H5. 事件/fence 安全与无泄漏
- 跨流依赖必须显式 event/fence，禁止猜测执行顺序；事件池复用、consumer compute marker→copy wait 保护旧表；旧 generation 释放前必须有 GPU 消费完成证明。
- `wait_fallbacks=0`；`events_live` 无单调增长；cleanup events 基线稳定（基线 140）；不得以泄漏换吞吐。

### H6. 质量/统计/错误语义不降级
- 消除同步时不得删除错误码检查/统计项；迁移到设备侧累积并在 token 边界读取校验；失败必须可观测并 fail-fast。
- ids/text 与 legacy/CPU reference 一致性（或用户接受的舍入范围）为硬门；任何质量变化须用户确认并留痕 `DESIGN_LOG.md`。

---

## 5. 失败模式与验证方法（要点；完整门见 06）

| 失败模式 | 检测方式 | 防护/修复 |
|---|---|---|
| 某层偷偷回退 host roundtrip（灰度/legacy 分支混入） | 静态扫描新增 `downloadSync`/`host_staging`；运行时 `host_sync_reasons` 分桶（chain/demand/token/other）逐层/逐 fwd 断言 | 默认开关强制新路径；legacy 需显式 flag 且不计入性能验收；CI 对 reason 分桶硬门 |
| per-layer planLayer/slot_map 同步回潮 | 计数 `w4_expert_plans` 执行位置、`flushSlotMapAsync` 后 host wait 数、`endStep` 每层调用次数 | 主机 prep 改 token 边界；设备表 lookup；token 边界 `pollGlobal` |
| 预测提前量为 0（仍在消费当层 H2D） | 记录预测发布时刻、H2D 发起/完成时刻、GPU 层消费时刻（lead time）；`prefetch` hit/yield 与 TPS/等待关联 | token 边界/层收尾提前发下一 token 预取；copy stream 与 compute 重叠；见 02 |
| demand 路径被触发 | `demand` reason 计数、`blocking_loads`、`wait_fallbacks`、日志 eventSync 命中 | 默认路径禁 demand；若命中 fail-closed 并报警，不静默补救 |
| 事件/租约泄漏 | events_live/created/reused/free、cleanup events、VRAM 回基线 90,603,520B、KFD=0、:8080 free | token 边界 drain；事件池复用；单测/压测回归 |
| 错误/统计丢失 | 注入 kernel 错误码、比对 token 边界报告；stats 字段非回归 | 设备 err 累积、token 边界必查；不得删除检查 |
| 双缓冲竞争/UAF | 并发压力/延迟注入/代际切换测试、页表 generation 校验、compute marker 审计 | 只写 inactive；consumer marker→copy wait；旧表释放前 GPU 消费完成；fail-closed |
| 页表未映射/越界 | 注入未映射页、越界 logical page、generation 过期 | 设备侧返回错误码并置错误；host token 边界 fail-fast；单测覆盖（05/06） |

---

## 6. 分阶段消除顺序（与 00 §7 对齐）

1. **文档与门禁先行（本批）**：冻结本清单；06 定义新旧双口径与静态/运行时硬门；旧口径 demand 降级 superseded。
2. **设备链层间零回传（POC）**：按 HC → GDN → QSA → MoE(router/shared) → PLE 顺序消除逐层 downloadSync；每步保持 ids/text 一致并记录 reason 分桶；目标 chain 202/fwd→0，host_syncs 从 10629 逐级下降。
3. **设备路由/段表（与 02 并行）**：移除 per-layer `planLayer`/slot_map host 同步与 demand 路径；设备侧 router top-k→段表 lookup；预取提前一 token。
4. **状态页表（与 01/05 并行）**：QSA K/V/indexer、GDN state、temp arena 页化；消除 host k/v 镜像与 `ensure_qsa_device_temps`；错误/统计设备累积。
5. **token 边界收口与 MTP**：仅保留 logits/token 回传（可评估 GPU sampling）；MTP 接连续链/设备快照；清理旧 demand/legacy 开关；性能/质量/显存验收。

---

## 7. 开放问题

1. **token 边界最终形态**：保留 lm_head logits D2H + host sampling（1/token sync）还是上 GPU sampling 仅回 token id？后者涉及采样算法/随机数/温度 top-p 一致性与多 token/MTP，需在 03/06 定稿。
2. **`res` 最后回传用途**：`qwen4_forward.cpp:166` 的 `reqs[2]` 中 `res` 是否仍被 MTP/外部消费者需要？若仅 MTP 输入，应迁到 device checkpoint/hist，不随 token 回传。
3. **MTP 主路径归属**：MTP 默认 CPU 是否在阶段 3 仍保持；GPU opt-in 的同步链治理排期与是否纳入本阶段硬门。
4. **错误/统计读取粒度**：token 边界读取一次是否足以定位 kernel 错误（需要错误码+层/ke id 记录）；建议 device error ring + first-error 捕获，待 03/06 定稿。
5. **`other` 25.1/fwd 的精确归属**：A 报告 §4.1 之外的其他边界需按调用栈细分到 session/page manager/runtime 等；在 POC 前补全逐点清单（可与 C 线盘点合并）。
6. **旧 demand 代码删除时点**：新主路径连续链 POC 通过且独立审核后，再移除/永久降级旧 demand 分支与开关；在此之前保留 legacy 回归路径但不得默认执行。