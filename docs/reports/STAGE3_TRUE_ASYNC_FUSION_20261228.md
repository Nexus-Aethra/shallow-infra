# Stage 3 — 真异步闭环 + P2 设备常驻激活链 + GPU 融合审计（A 线）

- 分支：`gpu/sync-pipeline`（worktree `/home/wpp/si-wt/sync-pipeline`），基点 `main@a7c2f36`
- 日期：2026-12-28；owner：A 线（`qwen4_moe.cpp` 集成、`gpu_runner.*`、`gpu_hip.cpp`、`qwen4_{qsa,gdn,hc,ple,forward,impl}.cpp`、`qwen4_stats.cpp`、`gpu_sync_pipeline.*`、`engine/tests/*`）
- 上游依据：
  - Organizer 转用户纠偏 + `o_000qvVYtl73/STAGE3_TRUE_ASYNC_GPU_FUSION_DESIGN_20261228.md`（下称 **S3 设计稿**）
  - B 线权威契约 `/home/wpp/si-wt/w4-expert/docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md`（下称 **B 契约**，262 行，已定稿）
  - 本线 P1 设计 `docs/reports/W7_01_SYNC_PIPELINE_IMPL_DESIGN.md`（提交 `ca14216`）
- 红线：**不 push、不 merge main、不改主仓 `/home/wpp/shallow-infra`、不改其他 worktree**；B 独占 `expert_cache.* / expert_slot_pool.cpp / predictor_bridge.* / qwen4_expert_cache.cpp / vram_plan_builder.cpp / engine_runtime.cpp`；D 线审核、Main 合并。
- 一句话结论（2026-12-28 12:32 更新）：**2.5 TPS 是宿主阻塞链的产物，不是 gfx906 硬件极限；但“删 host sync 数”本身在当前短生成窗口不提速，真正的墙钟阻塞是 DEMAND_MISS 专家 H2D 等待（223/fwd）与 GPU 内核时间。** P1 把每层 2 个 map/assignment host sync 改为 compute 流依赖（`12229→10629`）；P2 设备常驻 HC 链（`SI_W7_DEVICE_ACT=1`，默认关）再删 1600 次激活边界（`10629→9029`，CHAIN 桶 `5640→4040` 精确 −1600），H2D/D2H 各降约 99.6/49.4 MiB，ids/text/专家调度计数逐字一致，**但同机 A/B 三 run TPS 持平（~2.24–2.30，噪声 ±2–3%）**。原因与剩余预算见 **§11**。达到“普通 decode ≤1 次 host-visible sync（仅 logits/采样）”仍需 B A2 异步 demand/eviction/设备 planLayer（消 DEMAND 4467 + router 40/fwd）、S3 GDN/QSA/PLE 常驻（W8/MTP 耦合）、S1 shared-expert 设备直连（与 B endStep 重构同批）与 OTHER 会话/分页流等待化，按 §5–§7、§11.5 接线。

---

## 1. P1 收尾实测（W5 全绿，`W5_RC=0`）

命令（脚本自带 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock`，禁止外层再套 flock）：

```bash
source /home/wpp/shallow-infra-p0/env.sh
bash engine/tests/run_w5_tests.sh        # 20 fwd = 5 prefill + 15 decode, 16-token
bash engine/tests/run_w1_tests.sh        # W1_RC=0 ALL GREEN（W2/W3/W4 见 §10 回填）
bash engine/tests/run_w7_sync_pipeline.sh  # W7_SYNC_PIPELINE PASS checks=677 failures=0
```

权威统计：`build/w5-logs/qwen_gpu_stats.json`（`gpu_chain.sync_pipeline`、`runtime.gpu`）。

### 1.1 host sync 前后对比（同一模型/prompt/max-tokens，20 fwd）

| 指标 | rebase 基线 `0a41422` | P1 工作树（本次 W5） | Δ |
|---|---:|---:|---:|
| `runtime.gpu.host_syncs` | 12229 | **10629** | **−1600（精确等于移除的 2 个/层 ×40 层 ×20 fwd map/assign eventSync）** |
| host_syncs/fwd | 611.45 | **531.45** | −80.0 |
| `gpu_chain.host_boundaries`（downloadSync 调用数） | 5660 | 5660 | 0（P1 未动激活边界，符合预期） |
| `sync_pipeline.compute_waits` | — | **1600** | 2/层×40×20，非阻塞 compute 流等待 |
| `wait_fallbacks` | — | **0** | 所有 wait API 成功，无 host 兜底 |
| `boundary_syncs` / `tokens` / `generation` | — | **20 / 20 / 20** | 每个 forward 恰好 1 次 lm_head TOKEN 边界 |
| event pool created / reused / free | — | 15959 / 22006 / 2 | 池化复用生效，`events_live=323`（与基线 dump 同时刻一致，无泄漏斜率） |
| `h2d_bytes` | 10,011,476,808 | 10,011,425,608 | −51,200 B（assignment 由 H2D 改 D2D，48B×800 + 对齐） |
| `d2h_bytes` | 1,464,034,080 | 1,464,034,080 | 0（router 3 矩阵仍按过渡路径 D2H，见 §5.4） |
| `copy_ops` / `compute_ops` | 33060 / 15971 | 33060 / 15971 | 0 |
| `device_bytes_live` / `peak` | — | 2,443,023,084 / 2,443,031,276 B | 常驻约 2.44 GiB |

### 1.2 host sync 原因分桶（`host_sync_reasons[8]`，sum 精确等于 `host_syncs`）

| reason | 次数 | /fwd | 含义 / 下一阶段归属 |
|---|---:|---:|---|
| `OTHER(0)` | 502 | 25.10 | 未在 RAII scope 内的 copy backend 同步：QSA KV `page_manager.cpp`、GDN/session `session_state_*.cpp`、`qwen4_gdn.cpp:142/145` 回滚 H2D 等；P2 扩大 scope + 流等待，GDN 回滚与 C/W8 耦合 |
| `CHAIN_BOUNDARY(1)` | **5640** | **282.00** | 逐层激活 `downloadSync`（283 边界减去 lm_head TOKEN 1 个）；**P2 DeviceActivation 消除** |
| `TOKEN_BOUNDARY(2)` | 20 | 1.00 | lm_head logits D2H；**这是终态唯一允许的 host sync** |
| `MOE_ASSIGN(3)` | 0 | 0 | 开启异步后 map/assign 走 `wait_compute`，无 host sync；`SI_W7_SYNC=0` 回退时才计入 |
| `DEMAND_MISS(4)` | **4467** | **223.35** | MoE 规划块内 `cache->poll/planLayer/flushSlotMapAsync/waitForCompute` 经 copy backend 的同步；**B A2 + pollGlobal + 设备规划消除** |
| `INIT(5)` / `TEARDOWN(6)` / `COPY(7)` | 0 | 0 | 初始化/销毁/纯 copy 流同步在本口径未落入（init 走 `gpu_h2d_sync` 但当前无 scope，实际计入 OTHER；teardown 在 stats 快照之后） |
| **合计** | **10629** | **531.45** | 5660 边界 eventSync + 4467 demand + 502 other |

> 口径说明：`host_boundaries=5660=283×20` 是 `downloadSync` 调用次数；每个 `downloadSync` 内部对最后一个 D2H 事件做 **1 次** `gpu_event_sync`（多 req 批量），因此边界贡献 5660 次 `host_syncs`，其余 502+4467 来自 B/copy backend 的独立同步。两类计数不同，报告与 D 线对账时不要混用。

### 1.3 数值正确性（ids/text 对拍，零回归）

- ids（16 token，含 MTP 行）：`11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338` —— 与 `0a41422`/W9 基线**逐字一致**。
- text：` Paris. The capital of France is not London. Therefore, the capital of France` —— **逐字一致**。
- 专家调度计数与 rebase 基线完全相同：`predictor_compared=6080, predictor_hits=3469, dropped=0`；`prefetch_loads=2016, prefetch_hits_strict=472`（yield **0.2341**），`prediction_hits_resident=6675`；`demand_hits=4911, demand_loads=1489`；`evictions=11`；`planning_funnel=8691`。
- W5 脚本内置卫生检查通过：`No KFD PIDs`、`:8080` 空闲、无残留 engine、VRAM 容差（+256 MiB）通过；`W5_TESTS: ALL PASSED`。

---

## 2. 根因再量化（为什么还停在 531/fwd，而不是 ≤1）

S3 设计稿 §1 的四条根因在 P1 后用实测数字重新排序：

1. **激活链宿主边界（CHAIN 282/fwd，最大头）**：`qwen4_hc/gdn/qsa/ple/moe` 仍以 host `std::vector<float>` 串联，每个子阶段 `downloadSync` 把设备结果拉回宿主，下一阶段又 `uploadAsync` 传回。283 边界/fwd 的精确构成见 §4.1。
2. **B 线 demand/规划宿主阻塞（DEMAND_MISS 223/fwd）**：`issueExpertLoad(demand=true)` 三矩阵 `eventSync+broker.poll`、`evictSlot` host drain、每层 40 次 `poll(il)` 重复 broker sweep、`planLayer` 消费 host ids。B 契约 A2/`pollGlobal`/fenced-flush 落地后这一桶才会塌缩；**A 在 `qwen4_moe.cpp` 已留好非阻塞等待点**。
3. **KV/会话 copy backend 同步（OTHER 25/fwd）**：QSA 分页 `page_manager.cpp`、GDN/会话 `session_state_*.cpp` 在 MoE scope 之外直接 `eventSync`；需要流依赖化 + 扩大 reason scope。
4. **Predictor 仍是 TopKArgmax 而非 21.04M MLP**：prefetch yield 仅 0.234，`demand_loads=1489` 偏高，间接放大根因 2。属 B 阶段 3 主责；预测只影响预取、不影响正确性。

> 结论：P1 消除的是“每层 2 个**额外** map/assignment 同步”（−1600），并未触碰上述三大结构性阻塞。**不能据此宣称已达标，也不能止步于 2.5 TPS。** 终态需要 §5 的 P2 与 §7 的 B 接线同时完成。

---

## 3. 目标架构：设备常驻激活链 + 单 token 收口

```
compute stream（一个 forward 内 back-to-back，零 host sync）
  emb/dequant(设备) → PLE(常驻) → [ 每层 40×：
      HC_mix(常驻 res_dev) → GDN/QSA(常驻 state/激活) → HC_combine(写回 res_dev)
      → HC_mix(ffn) → router/topk(设备 ids/w/topk) → [B] slot_map/assign(D2D+代际 fence)
      → grouped MoE(设备) + shared expert(设备，累加同一 out_dev) → HC_combine(写回 res_dev)
  ] → head HC_mix(常驻) → lm_head GEMV(设备 logits_dev)
copy stream：expert H2D / 异步 D2H ring / KV page fill，全部 event wait 依赖
token 边界（唯一 host-visible sync）：
  logits_dev → D2H（1 次 event_sync）→ 采样；drainDemandLoads(-1)/pollGlobal 批量收尾
```

不变量：

- 跨流只用 event + stream wait；**host `event_sync` 只允许出现在**：(a) lm_head/采样 token 边界；(b) fail-closed 兜底（计 `wait_fallbacks`，目标 0）；(c) 一次性 init/teardown（不计 decode token）。
- 数值路径不变：设备内核与当前一致，仅改变“数据在 host/device 间的搬运与同步位置”；每片都必须 ids/text 对拍。
- 动态 `ModelConfig`：层数、`hc`、`hidden`、`hc_lr`、`n_experts/topk/expert_ff`、GDN/QSA 维度全部取自 `cfg`/`L`，**禁止写死 40/12/8/256/138/11000/分片名/i%4**。
- 文件软目标 600–800 行、硬上限 900；新增编排优先放进 `gpu_runner`/新 `device_activation.*`，避免把 `qwen4_forward.cpp` 撑爆。

---

## 4. P2 DeviceActivation 详细设计（A 主责）

### 4.1 283 边界/fwd 精确清单（`downloadSync` 站点，行号为 P1 工作树）

| # | 站点 | 调用 | 每 fwd 次数 | 设备侧现状 | 终态处置 |
|---|---|---|---:|---|---|
| 1 | `qwen4_hc.cpp:51` `hc_mix_w3` | `downloadSync(2)` mixed+inject | 2×40=80（attn+ffn） | 已有 `gpu_hc_norm/prepare/mix` + `kSlotHcMixed/Inj` | 常驻 `mixed_dev/inj_dev`，下游直接读，不 D2H |
| 2 | `qwen4_gdn.cpp:124` | `downloadSync(reqs)` state mirror×2 + out（dump 时 +qkvz/ba） | 线性层数（30） | `gpu_gdn_step_f32` + `kSlotOutputStaging`，state 已设备常驻 | out 常驻喂 HC；**state mirror D2H 仅为 MTP 回滚，见 §4.4 W8 耦合** |
| 3 | `qwen4_qsa.cpp:279` | `downloadSync(5)` | 全注意力层数（10） | QSA/indexer/attn 全设备，out 在 `kSlotOutputStaging` | out 常驻喂 HC；状态镜像按需（dump/回滚） |
| 4 | `qwen4_hc.cpp:115` `hc_combine_w3` | `downloadSync(1)` res | 2×40=80 | `gpu_hc_combine_f32`，但 res/block/inj 均 host 上传 | 三输入全设备，结果写 `res_dev`，不 D2H |
| 5 | `qwen4_moe.cpp:32` `moe_route_w3` | `downloadSync(3)` probs/ids/weights | 40 | router/topk 全设备，ids/weights 已在 `kSlotMoeIds/Weights` | 过渡保留 **ids 1 次极小 D2H**（B 契约 §0）；probs 待 predictor D2H ring；**host `route.weights` 在 GPU 分支已无消费者，可先删该 D2H req（只减字节，不减 sync）** |
| 6 | `qwen4_moe.cpp:69` `run_w3_shared_expert` | `downloadSync(1)` out | 40 | `gpu_moe_shared_expert_f32` 直接累加 `routed_out_dev` | 改为返回 `out_dev`，与 grouped 输出同设备，交设备版 HC combine |
| 7 | `qwen4_ple.cpp:94` | `downloadSync(2)` | 1（`ple_layer`） | PLE 两核 + 设备缓冲 | 常驻，输出直接喂 HC/残差 |
| 8 | `qwen4_hc.cpp:51`（tag=`head`） | `downloadSync(2)` | 1 | 同 #1 | 设备 `mixed_dev` 直接喂 lm_head |
| 9 | `qwen4_forward.cpp:109` lm_head `matvec` | TOKEN `downloadSync` logits | 1 | `matvecDev` 可用 | **保留为唯一 token 边界**（logits D2H + 采样） |

合计：80+30+10+80+40+40+1+1+1 = **283**（与 `host_boundaries=5660/20` 精确吻合）。

### 4.2 常驻缓冲与所有权（新增 slot，动态容量）

在 `GpuChainRunner` 的常驻 slot 枚举（`qwen4_impl.hpp`，A 可改）中新增/复用：

- `kSlotActivationResident`：跨层持久 `res_dev`，容量 `hc*hidden`（与 host `res` 同尺寸），**不与** `kSlotHc*` scratch 别名；token 开始时由 embedding 初始化一次（设备填充或一次 H2D，token 内不再传）。
- `kSlotHcMixedDev`（已有 `kSlotHcMixed`，确认容量 `hc*hidden`）、`kSlotHcInj`（已有）。
- `kSlotBlockDev`：GDN/QSA/MoE 的 hidden 输出常驻（可复用 `kSlotOutputStaging`，但需保证不被下一层覆盖直到 HC combine 消费——当前串行，天然安全；双缓冲仅在跨 token 预取时才需要）。
- `kSlotLmLogits`：lm_head 设备输出，容量 `output_weight->rows()`。
- 现有 `resident(slot,count)` 是 grow-only、每 runner 一份；层间复用同一批槽，符合串行依赖。**不得**为每层分配。

设备版 HC 接口（`qwen4_hc.cpp` 新增 `*_dev` 形态，保留 host 版供 CPU 参考/dump）：

```cpp
// 输入/输出全部设备指针；不再 upload/download。
bool hc_mix_dev(const float* res_dev, const HcW& w,
                float* mixed_dev, float* inj_dev, const char* tag, int il);
bool hc_combine_dev(float* res_dev, const float* block_dev,
                    const float* inj_dev);   // 就地写回 res_dev
```

`hc_mix_w3` 现有设备内核序列（norm→down→prepare→up→mix）原样复用，仅去掉末尾 `downloadSync` 与 host `mixed_/inject` 赋值；`hc_combine_w3` 去掉三个 `uploadAsync` 与末尾 `downloadSync`。

### 4.3 分切片落地（每片独立 flag + ids/text 对拍 + W1–W5 回归）

> 全部新路径用 `SI_W7_DEVICE_ACT=1` 门控，**默认关**保持 P1 已绿基线；某片在 16-token 对拍与 W1–W5 全绿后再讨论是否默认开。每片只删其覆盖的 `downloadSync` 调用，便于 D 线归因。

- **S0（低风险，本阶段可落地）head + lm_head 设备收口**：head `hc_mix` 走 `hc_mix_dev`，lm_head 用 `matvecDev(mixed_dev → logits_dev)`，随后**一次** TOKEN `downloadSync(logits)`。删除 head hc_mix 的 1 次边界/fwd 与 lm_head 输入 H2D；TOKEN 计数仍为 1/fwd（`noteBoundarySynced` 挂在该 `downloadSync`）。dump 开启时才额外 D2H `result_norm`（debug 路径，不计入生产口径）。
- **S1 MoE shared → HC combine 设备直连**：`moe_forward` GPU 分支返回 `float* out_dev`（不再 `run_w3_shared_expert` 内 D2H），`qwen4_forward.cpp` 的 `block` 改为设备指针，ffn 后调 `hc_combine_dev(res_dev, block_dev, inj_dev)`。删除 shared 边界 40/fwd + ffn HC combine 的 block H2D 与 res D2H（combine 改设备后 res 也不回 host）。
- **S2 HC 残差常驻**：`res_dev` 跨层持久，attn 段 `hc_mix_dev/hc_combine_dev` 全设备；删除 attn hc_mix×40 + attn hc_combine×40 边界，以及每层 res 的 H2D/D2H 往返。host `res` 仅在 token 结束（`trunk_res_hist`/MTP h_nextn 采集）时按需要 D2H——见 §4.4。
- **S3 GDN/QSA/PLE 激活常驻**：gdn/qsa 输出直接写 `kSlotBlockDev` 供 `hc_combine_dev`；PLE 输出并入 `res_dev`/注入；删除 #2/#3/#7 中“激活 out”的 D2H（保留状态镜像，见 §4.4）。
- **S4 状态镜像按需化（依赖 W8/C 线）**：GDN `st.ssm/st.conv_hist` 每层 D2H（`qwen4_gdn.cpp:114-115`）是 MTP 回滚镜像（`sync_gdn_device_from_host` 反向 H2D，`:142/145`）。普通 decode 若不回滚，应改为“仅在 MTP/投机校验点或 token 边界快照”，或设备侧多代际 state ring 回滚，避免每层 D2H。**必须与 C/W8（mtp-gpu）共同评审**，A 不单独改 MTP 语义。QSA `qsa_states` 的 host 镜像同理（indexer 状态/缓存）。

S0–S3 完成后，CHAIN 桶 5640 应降到接近 0（仅剩 dump/调试与 S4 状态镜像）；配合 B A2 消 DEMAND 4467、OTHER 流等待化，普通 decode 才达到 ≤1 host sync/token。

### 4.4 host 向量与 dump/历史的兼容

- `trunk_res_hist.push_back(res)`（`qwen4_forward.cpp:98`，MTP h_nextn 源）与 `history`、`logits` 返回值仍需 host：在 **token 边界**从 `res_dev` 一次性 D2H（计入 TOKEN 边界，与 logits 同一次 `downloadSync` 批量 reqs，不新增 sync 次数）。
- `dump(...)` 系列仅在 `SI_QSA_DUMP`/`dump_enabled` 时生效；设备常驻路径下 dump 所需张量走“dump-only 同步 D2H”，生产关闭时零同步。不得为 dump 保留热路径边界。
- `cur_ = mixed_`（host hidden）在设备路径改为 `cur_dev = mixed_dev` 指针；`moe_forward`/gdn/qsa 的 `x_dev` 已存在，统一从 `mixed_dev` 取，消除 `uploadActivationAsync(cur_.data())` 的逐层 H2D。

---

## 5. GPU 功能 / 融合审计（W1–W5 现有 kernel 逐项盘点）

源码：`plugins/shallow-infra-backend-hip-gfx906/cpp/`（`gfx906_*_kernels.cpp`、`gfx906_moe_grouped.cpp`、`gfx906_qsa_attention.cpp`、`gfx906_qsa_indexer.cpp`、`gfx906_gdn_kernels.cpp`、`gfx906_hc_kernels.cpp`、`gfx906_ple_kernels.cpp`、`gfx906_vec_kernels.cpp`、`gfx906_gemm_kernels.cpp`）。

### 5.1 内核清单（按子系统，符号来自 `__global__` 扫描；量化 GEMV 模板变体以编译产物为准）

| 子系统 | 现有 kernel / 入口 | 融合度评估 |
|---|---|---|
| 通用向量 | `add_f32_kernel`、`fill_zero_f32_kernel`、`argmax_f32_kernel`、`l2norm_inplace_f32_kernel` | 小算子，多数可被相邻 kernel epilogue 吸收；清零优先 `hipMemsetAsync` |
| 归一化 | `rmsnorm_f32_kernel`、`gated_rmsnorm_f32_kernel` | HC/GDN 已分别调用；可与前向 GEMV epilogue 融合（见 §5.4） |
| HC | `hc_prepare_f32_kernel`、`hc_mix_f32_kernel`、`hc_combine_f32_kernel`（norm 复用 gated_rmsnorm） | 每 mix 5 次 launch（norm→down GEMV→prepare→up GEMV→mix）；prepare/mix 可并入 GEMV epilogue（§5.4） |
| GDN | `gdn_conv1d_silu_f32_kernel`、`gdn_gate_f32_kernel`、`gdn_delta_f32_kernel`、`gdn_gated_rmsnorm_f32_kernel` + `gpu_gdn_step_f32` 编排 + 2 个投影 GEMV | 4 个小核串行；conv1d+SiLU+gate、delta+gated_norm 两组可融合；state 读改写是带宽主项 |
| PLE | `ple_conv_residual_f32_kernel`、`ple_gate_f32_kernel` | 两核可合为一（conv/residual/gate 同属一段）；embedding 若在 host dequant 应改设备 gather |
| MoE router | router 量化 GEMV（`gpu_moe_router_f32`）+ `moe_softmax_f32_kernel` + `moe_topk_renorm_f32_kernel` | **softmax+topk+renorm 可融合为单 kernel**；ids/weights 设备常驻；slot_map/assign 待 B 设备规划（P3） |
| MoE routed | **`moe_grouped_fused_kernel<KindGu,KindDown>`（`gfx906_moe_grouped.cpp`）** | **已融合**：Phase1 gate+up GEMV + SwiGLU 写 `hbuf`，Phase2 down GEMV + 加权 atomic combine 到 `out[t]`；按量化类型 4×4 模板，LDS staging。无需重做 |
| MoE shared | `gpu_moe_shared_expert_f32`（`moe_shared_gate_f32_kernel`、`moe_shared_scale_add_f32_kernel`、`swiglu_f32_kernel` + 3 GEMV） | 独立链，结果累加进同一 `out`；可作为一个额外 group 并入 grouped kernel，或在 combine epilogue 做 scale-add，省 3+ launch 与一次边界 |
| QSA indexer | `idx_prepare_q_kernel`、`idx_score_kernel`、`idx_select_kernel`、`idx_dense_cells_kernel`、`idx_pool_blocks_kernel`、`idx_raw_append_kernel`、`idx_stats_zero_kernel` | 7 个小核；`stats_zero/raw_append` 可 memset/融合；`prepare_q+score` 可合并；select(top-k) 是跨 wave 归约，需 LDS 设计 |
| QSA attention | `qk_preprocess_kernel`、`rope_partial_f32_kernel`、`kv_append_kernel`、`qsa_attn_f32_kernel` | qk_preprocess+rope 可融合；kv_append 可与 attention 前的 KV 布局合并；attention 主体已是设备核 |
| 量化 GEMV/GEMM | `gfx906_gemm_kernels.cpp`（Q8_0/Q4_K/Q5_K/Q6_K，含 grouped 变体） | 带宽关键路径；见 §5.5 优化项 |

### 5.2 已完成的融合（避免重复劳动）

- **grouped MoE gate/up/SwiGLU/down/combine 已在单 kernel 内**（`moe_grouped_fused_kernel`，`gfx906_moe_grouped.cpp:28` 起；Phase1/Phase2 注释见 :71/:86），并支持 LDS 复用与量化类型模板。任务书“grouped MoE 融合”在 W1 已落地，Stage3 的增量是 **shared expert 并入** 与 **router 前段融合**，不是重写 grouped。
- W5 perf-act 已把 W2 QSA `wo` 投影与部分激活改为设备常驻（`matvecDev` + `kSlotOutputStaging`），`cpu_matvec_calls=0` 保持。

### 5.3 待落地融合（按收益/风险排序）

1. **router 尾段融合**：`moe_softmax` + `moe_topk_renorm`（含 top-k 选择与权重归一）合为一个 kernel，直接写 `kSlotMoeIds/Weights/Probs`；省 1–2 launch/层（40–80 launch/fwd），并为 P3 设备 slot_map 准备“设备 ids 就绪 marker”。**不改变数值**（topk 边界与 renorm 分母 `max(wsum,6.1035e-5)` 必须保持）。
2. **shared expert 并入 grouped combine**：把 shared gate/up/SwiGLU/down 作为固定额外 group，或在 `moe_grouped_fused_kernel` 的 combine epilogue 对 `out[t]` 做 `shared_gate*shared_down` 的 scale-add；消除 `run_w3_shared_expert` 的独立 launch 链与 `qwen4_moe.cpp:69` 边界（与 S1 一起做）。
3. **HC 小核并入 GEMV epilogue**：`hc_prepare`（SiLU(li*scale) + inject 切片）可并入 down GEMV 的写回；`hc_mix`（对 `xn*sigmoid(gate)` 按 `c` 累加并 `1/hc`）可并入 up GEMV epilogue（每个输出线程持有 gate 行，直接归约 `xn`）。注意 `hc_mix` 输出是 `hc*hidden` 中仅前 `hidden` 有效（参考 CPU 版只写 `mixed_[0..hidden)`），融合时保持该布局与 `inject` 语义。
4. **GDN 小核合并**：conv1d+SiLU+gate 一组、delta+gated RMSNorm 一组；减少 `gpu_gdn_step_f32` 内部 launch 数（具体 launch 数以 `gfx906_gdn_kernels.cpp` 为准，落地前先在微基准里计数）。
5. **QSA indexer 瘦身**：`idx_stats_zero` 用异步 memset；`idx_raw_append` 并入 `kv_append`；`idx_prepare_q` 并入 `idx_score` 的 prologue。select 保留独立（跨 wave top-k 归约，融合会放大寄存器/LDS 压力）。
6. **低阈值小向量算子并入相邻 kernel**：所有 `add_f32`/`scale_add`/`l2norm`/`fill_zero` 若紧邻 GEMV/attention 写回，优先做 epilogue 融合；独立 launch 的固定开销在 ~800 compute_ops/fwd（`runtime.gpu.compute_ops=15971/20`）下不可忽略。

### 5.4 路由器 D2H 过渡的字节/同步取舍（对接 B 契约 §0）

- 当前 `moe_route_w3` 一次批量 `downloadSync(3)`：`probs(n_exp)`、`ids(topk×i32)`、`weights(topk)`。同步次数是 **1/层**（不是 3），所以删 req 不减 `host_syncs`，只减 D2H 字节。
- GPU 分支中 `route.weights` 宿主向量**无消费者**（combine 用设备 `weights_dev`，assignment 走 D2D）；可在 S0 同批删除该 D2H req 与 `W3Route.weights` 宿主字段（保留设备 `kSlotMoeWeights`），降低 D2H 流量，零同步数变化。
- `route.probs` 宿主仅被 `predictor->submitHostProbs` 消费（`qwen4_moe.cpp:123`）；在 B 的 predictor 异步 D2H ring（S3 设计稿 §2 B 线）落地前保留。终态按 B 契约 §4.2 走 copy 流 ring + token 边界消费，层内零 D2H。
- `route.experts`（ids）是过渡路径唯一必须的宿主 D2H（喂现有 host `planLayer`），约 24–48 B/层（topk×i32）；P3 设备规划后移除。

### 5.5 gfx906（Vega20 / gfx906，MI50 与 Radeon Pro VII 同 die）优化清单

> 本机无 `rocminfo`（见 `docs/reports/MI50_ENV_AUDIT.md` §3.1/§7），CU 数/频率/LDS 以驱动实测为准；下列带宽采用既有微基准实测，不按标称 HBM2 1 TB/s 建模。gfx906 **无 matrix/tensor core**（Vega20），GEMV 是权重流式 memory-bound，优化目标是有效带宽与 launch/同步开销，而非张量核峰值。

既有实测锚点（`docs/reports/GFX906_P1_KERNEL_MICROBENCH_20261227.json`，2048×2048、50 iters）：

- 量化 GEMV 有效带宽：Q4_K **123.4 GB/s**、Q5_K 134.9、Q6_K 127.4、Q8_0 90.2；
- grouped Q8 GEMV（4 token×top8，slot 权重复用）**269.7 GB/s**；
- `gdn_step_f32` **425.4 GB/s**（state 读写为主，复用好）；
- `rmsnorm_f32` 6.55 µs/4096、`swiglu_f32` 2.40 µs/4096。

可执行优化项（每项配微基准前后对比，禁止无数据合入）：

1. **wave64 与占用率**：所有 kernel 按 64-lane wave 设计；跨 wave 归约（top-k、combine、RMSNorm 方差）用 LDS + `__syncthreads()`，避免按 wave32 写的假设。通过 `__launch_bounds__` 与 LDS 用量控制每 CU 驻留块数（LDS 64 KiB/CU；单块 LDS ≤32 KiB 通常利于双块驻留，具体以 occupancy 查询为准）。
2. **向量化合并访存**：权重/激活加载用 `float4`/打包 `uint4`（量化块按 block 对齐），确保 wave 内连续；量化反量化在寄存器内完成，避免先写 f32 临时权重再读。
3. **x 向量 LDS 复用**：一个 expert group 的 gate/up/down 与多个 expert 共享同一 `x`；`moe_grouped_fused_kernel` 已用 LDS staging，扩展到 shared expert 与 router 时保持。
4. **打包算术评估**：评估 `v_pk_fma_f16` 等 packed FP16 指令与 fp16 累加（gfx906 支持 packed FP16），激活/中间量转 fp16 可减半访存、提升 ALU；但量化权重反量化与累加精度需以 ids/text 对拍 + 误差门验证，先在微基准确认编译器确实发射 packed 指令（看 ISA/`-S`），不得假设。BF16 支持以设备/编译器实测为准。
5. **atomic combine 竞争**：topk=8 个 expert 对同一 `out[hidden]` 做 atomicAdd；若 profile 显示竞争，改为每 expert 写 LDS/全局 partials 后二次归约，或按 slot 排序分组提升局部性；combine 与 down GEMV 融合时注意 `out` 的读写顺序。
6. **量化格式选择**：Q4_K 有效带宽反而高于 Q8_0（更小权重 + 反量化），与“Q4 优先”的下载决策一致；但 Q4_K 反量化 ALU 更重，需在 GEMV 与 fused SwiGLU 间平衡；Q8_0 用于对精度敏感的共享/输出投影时单独测。
7. **小 kernel launch 开销**：融合 §5.3 第 3–6 项以减少 launch；`fill_zero` 改 `hipMemsetAsync`；事件/ marker 用池化（P1 已做），并在 token 边界回收“token 作用域、已 drain”的 compute-waited 事件（见 §8 待办），降低 15959 次 create。
8. **异步拷贝与计算重叠**：copy stream 预取按“层前瞻 + token 前瞻”调度（参考 vLLM offload v2 `prefetch_step`），而非层到达才发；ProMoE 的“先算命中 expert、miss 高优预取、combine 可交换故允许重排/chunk”可用于降低单 miss 阻塞（B 调度主责，A 提供设备侧 combine 顺序容忍度）。
9. **HIP Graph（后置）**：P2 常驻后每层 launch 序列固定，可对“无 demand 分支”的稳态层捕获 graph 降低 host launch 开销；动态 expert slot/条件 demand 使 graph 仅覆盖固定子图，列为 P3 后评估。
10. **不做的事**：不在 16GB 上引入 SSD 分层（S3 设计稿 §3 OSTINATO 为更后）；不启用 llama-server（保持关闭，节省显卡/机器寿命）；不为性能牺牲 ids/text 一致性。

### 5.6 微基准与性能验收计划

- 复用 `GFX906_P1_KERNEL_MICROBENCH_20261227.json` 的 selftest 框架（helper `gfx906_executor`/ABI），新增：router 尾段、HC mix/combine、GDN 各 phase、QSA indexer/attention、PLE、shared expert、grouped MoE 的 `ms/iter` 与有效 GB/s，以及“融合前/后 launch 数 + ms”。
- 端到端：同一模型/prompt/`--max-tokens 16`，`flock` 内、无并行 GPU 负载时跑 **3 次中位**；记录 `host_syncs/token`（并拆 prefill/decode 窗口，见 §8）、各 reason 桶、`demand_miss_wait_*`（B 字段）、H2D/D2H B/token、prefetch yield、decode ms 与 TPS、ids/text、`events_live` 斜率、VRAM 回空闲值、`:8080` 与 KFD 残留。
- 每个融合/常驻切片独立提交，D 线只读审核 + GO/NO-GO；**不得用放宽阈值掩盖回退**（S3 设计稿 §4 D 线要求）。

---

## 6. 与 B 线 A2 / fenced-flush 的接线（`qwen4_moe.cpp`，A 独占）

### 6.1 已对齐的调用序（B 契约 §6）

当前 P1 工作树在 `run_w4_routed_experts` 的 `SyncReasonScope(GPU_SYNC_DEMAND_MISS)` 内为**过渡路径**：

```cpp
cache->poll(il);                                  // 旧：每层一次（W9-02 后可换 pollGlobal）
plan = cache->planLayer(il, current, predicted);  // host ids（moe_route_w3 的 D2H）
cache->setAssignmentsDevice(il, 1, ids_dev, weights_dev); // D2D，已落地
map_event    = cache->flushSlotMapAsync(il);      // 旧 API（B 保留）
waitComputePreferred(map_event, ...);             // compute 流 wait，非阻塞
assign_event = cache->assignmentEvent(il);
waitComputePreferred(assign_event, ...);
cache->waitForCompute(il);                        // 幂等非阻塞；失败 fail-closed eventSync 兜底
gpu_moe_grouped(...);
// moe_forward 末尾：run_w3_shared_expert 边界后 cache->endStep();
```

B A2 落地后，按契约 §2/§3/§6 的目标形态（**仅在 B 新 API 合入本分支后编译接入**）：

```cpp
// 每层 il：
cache->pollGlobal();                              // 每 token 一次全局 sweep（替代 40×poll(il)）
plan = cache->planLayer(il, ids_host, pred);      // 过渡仍 host ids；P3 换 planLayerDevice
cache->setAssignmentsDevice(il, 1, ids_dev, w_dev);
map_ev = cache->flushSlotMapAsyncFenced(il, last_consumer_marker[il]); // 忙时 copy 流 waitCopy(marker)，无 host sync
pipe().waitComputePreferred(map_ev, "w4 slot_map");
pipe().waitComputePreferred(cache->assignmentEvent(il), "w4 assign");
cache->waitForCompute(il);                        // 覆盖全部 Loading（含 demand_async），非阻塞
gpu_moe_grouped(...);
last_consumer_marker[il] = gpu_compute_marker(gpu); // 供下轮/双缓冲 fence
// token 边界（lm_head 的 gpu_compute_sync 之后）：
cache->drainDemandLoads(-1);                      // 替代/补充 endStep()；fail-closed 收尾 + 批量 poll
cache->pollGlobal();                              // 预取完成扫描（可选，每 token 一次）
```

### 6.2 关键语义与 A 的责任边界

- **A 不直接对 demand 事件 `gpu_event_sync`**（B 契约 §2.3 明确禁止）；`waitForCompute` 已封装 compute 流等待与 fail-closed 兜底，A 只在 `gpu_compute_sync` 之后于 token 边界调 `drainDemandLoads(-1)`/`endStep()` 做收尾。
- `flushSlotMapAsyncFenced(layer, consumer_marker)` 的 `consumer_marker` 由 A 记录：每层 `gpu_moe_grouped` 之后 `gpu_compute_marker`，存入 `last_consumer_marker[layer]`（动态 `n_layer` 容量，token 间代际递增），供下一轮双缓冲覆盖前 copy 流 `eventWaitCopy`。`consumer_marker==0` 时 B 走旧 host sync，保证未提供 marker 的调用方行为不变。
- 双缓冲代际：A 的 `GpuSyncPipeline.generation`（`beginToken` 递增）作为 token 代际审计号；slot_map 的 `slotMapActive(layer)`/`slotMapBufferEvent(layer,buf)`（B additive 原语）用于只读查询当前 active buffer 与上传事件，A 不自行管理 `map_dev[2]`。
- `SI_W5_EXPERT_ASYNC_DEMAND=1` 开启时，B 新增 5 个 stats（`demand_async_loads/wait_events/finalized/demand_miss_wait_slots/demand_miss_wait_ns`）经 `runtime.expert_cache` 暴露；A 在 `qwen4_stats.cpp` 的 `sync_pipeline` 块**只读转发/汇总**这些字段（不改 B 的 statsJson 归属文件 `engine_runtime.cpp`，如需在 `gpu_chain.sync_pipeline` 内镜像，应从 `runtime` JSON 或只读访问器取数，避免改 B 红线文件）。

### 6.3 编译期依赖与接入顺序（重要，避免越权/编译失败）

- 截至本报告，`drainDemandLoads / flushSlotMapAsyncFenced / slotMapActive / slotMapBufferEvent / SI_W5_EXPERT_ASYNC_DEMAND` **只存在于 B worktree `gpu/w4-expert`（且 B 正在构建 A2），`gpu/sync-pipeline` 的头文件尚无这些方法**；直接调用会编译失败。
- 本线**不 cherry-pick B 未合入提交、不改 B 文件、不 merge main**。接入顺序建议：
  1. B 在 `gpu/w4-expert` 完成 A2 + fenced-flush + 测试并经 D 审核；
  2. Main 合并 B（或 Organizer 明确指示跨线集成分支）；
  3. A rebase/merge main 到 `gpu/sync-pipeline`，按 §6.1 接线，**同一套 16-token 用例分别跑 `SI_W5_EXPERT_ASYNC_DEMAND=0`（默认）与 `=1`**，在报告给出两套 `host_syncs/token`、`demand_miss_wait_*`、H2D/token、TPS、ids/text；
  4. A 侧 P2 S0–S3 可在等待期间独立推进（不依赖 B），但每片独立提交、独立对拍。
- 在 B 合入前，`qwen4_moe.cpp` 维持 P1 过渡路径（已全绿），不预留无法编译的调用；本报告 §6.1 即冻结的接线补丁说明。

---

## 7. 指标与验收（对齐 S3 设计稿 §4 / D 线）

| 指标 | P1 实测（20 fwd） | Stage3 目标 | 采集方式 |
|---|---:|---:|---|
| host_syncs/fwd（全口径，20 fwd） | 531.45 | 显著下降；**普通 decode ≤1/token**（仅 logits/采样） | `gpu_chain.sync_pipeline.host_sync_reasons` + `runtime.gpu.host_syncs` |
| 其中 CHAIN_BOUNDARY/fwd | 282.0 | S0–S3 后 ≈0（dump/状态镜像除外） | reason 桶 1 |
| 其中 DEMAND_MISS/fwd | 223.35 | B A2 后稳态 ≈0 宿主等待（流依赖不计 host sync） | reason 桶 4 + B `demand_miss_wait_*` |
| 其中 OTHER/fwd | 25.10 | KV/会话流等待化后 ≈0（token 边界批量） | reason 桶 0，需先细分站点 |
| TOKEN_BOUNDARY/fwd | 1.00 | 1.00（终态唯一） | reason 桶 2 |
| `wait_fallbacks` | 0 | 0（fail-closed 兜底不得在稳态触发） | pipeline 计数 |
| `demand_miss_wait_slots/ns` | 未上线（B 字段） | 稳态 ≈0；warmup/冷启动单列 | B stats |
| H2D / D2H bytes/token | 500.6 MB / 73.2 MB（20 fwd） | 随常驻与 D2H ring 下降；报告 before/after | `runtime.gpu.h2d_bytes/d2h_bytes` |
| prefetch yield | 0.2341（472/2016） | B MLP predictor 后提升（目标 demand miss ≈10/token，S3 稿） | `expert.cumulative` |
| events_live 斜率 | dump 323；W9 cleanup 恒定 140 | 斜率 ≈0，cleanup 不泄漏 | `runtime.gpu.events_live` + W5 卫生 |
| decode TPS / per-token wall | W9 中位 399.3 ms / **2.504 TPS**（audit 基线，3-run） | P2+B 后同口径 3-run 中位显著提升；**不接受“2.5 TPS 合理”** | 同 `--max-tokens 16`，flock 内 3-run |
| 正确性 | ids/text 逐字一致 | 每片/每开关组合逐字一致 | `check_w5_stats.py` + 文本对拍 |
| 显存/进程/端口 | 进程退出回空闲、无残留、:8080 空闲 | 同；VRAM 回运行前空闲值（W9 口径 88,506,368 B；本会话空闲底噪约 90,603,520 B，差约 2.1 MiB 为驱动底噪，报告需注明口径） | `rocm-smi`/KFD/`ss`/`pgrep` |

> 测量纪律：GPU 严格 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行（`run_w*.sh` 自带锁，**不要外层再套 flock**，同锁新 fd 会死锁）；B/W8/D 并行时 3-run 中位可能被排队/抢占污染，需在锁内确认无其他 KFD 进程后测量；不启 llama-server。

---

## 8. 待办与风险

1. **P1 收尾提交**：W2/W3/W4 结果回填 §10；提交 `gpu_sync_pipeline.*`、`gpu_hip.cpp` 池+原因分类、`gpu_runner.*`、`qwen4_{moe,forward,stats,impl}.cpp`、`tests/`（一个实现提交），不夹带其他 worktree 或 `/tmp` 日志。
2. **事件池安全加固（A，小改）**：当前仅把“被 `gpu_event_wait_compute` 引用”的事件标记为不可复用；`gpu_event_wait_copy` 的 marker（如 `downloadSync` 的 copy 等待 marker）在现有调用点均由“最后一个 D2H 事件 `event_sync` + 失败路径双流 sync”drain，复用安全。为防御 B A2/fenced-flush 未来的跨流延迟等待，建议把“被任一 stream wait（compute/copy）引用过”的事件统一标记 `stream_waited`，release 时一律 destroy（池仍回收纯记录、仅 host sync 的 D2H 事件，reused 仍 >0），并在 `test_w7_sync_pipeline.cpp` 加用例。
3. **token 边界事件回收优化（A，后续）**：token 边界 `gpu_compute_sync`/lm_head sync 后 compute 流已排空，可把“token 作用域、已 drain”的 compute-waited 事件延迟回收进池，降低 `events_created_total=15959`；**跨 token 双缓冲的 map/assign 事件（B 代际 fence）不得在 token 边界回收**，需按作用域区分。
4. **OTHER 502 细分**：在 `page_manager.cpp`/`session_state_*.cpp`/`kv_page_store.cpp` 的 `eventSync` 调用点按子系统加临时 reason 或计数器，定位 25/fwd 后再做流等待化；这些文件多为 B/会话属主，改动前与 B/C 对齐（A 可改 `kv_page_store.cpp` 转发层与 `gpu_hip.cpp`，但 `page_manager.cpp`/`session_state_*` 属会话/分页，需确认 ownership，避免越权）。
5. **W8/MTP 耦合**：GDN state mirror 逐层 D2H 与 `sync_gdn_device_from_host` 回滚、QSA 状态镜像、`trunk_res_hist`/`mtp_*` 是 MTP 正确性路径；S4 必须与 C/W8 联合，不得在本线单方面删除。
6. **B 合入时序**：见 §6.3；在 B A2 合入前，`SI_W5_EXPERT_ASYNC_DEMAND=1` 路径在本分支不可编译/不存在，报告不得声称已测“异步 demand 两套数据”；待合入后补测默认 vs 异步两套 `host_syncs`。
7. **文件规模**：`qwen4_moe.cpp`/`qwen4_forward.cpp` 已较大，P2 新增设备编排优先放新文件（如 `device_activation.cpp/.hpp`）并在 `build_engine.sh` 的 glob（`engine/*.cpp`）下自动纳入；单文件守 900 行硬上限。
8. **D 线审核**：本报告与 P1/P2 提交需经 `gpu-audit` 只读审核；Main 负责合并，A 不 push/merge。

---

## 9. 参考（S3 设计稿 §3，吸收而非照抄）

- **SGLang Paged Experts**：K 槽/层 + 主机 pinned 全量专家库，decode graph 内 decide+copy，LRU，主机库只读、驱逐不写回，CPU 移出 step；对应本线 slot_map/assignment/planLayer 的“CPU-in-loop”问题，终态向设备决策+异步 copy 靠拢。
- **vLLM Weight Offloading v2**：独立 copy 流按层/全 token 前瞻预取并与计算重叠；`group_size/num_in_group/prefetch_step`；本线 copy 流已存在，需把“到层才发”改为前瞻。
- **ProMoE（arXiv 2410.22134）**：先算命中专家、miss 高优预取、combine 可交换故允许重排/chunk，避免单慢专家阻塞整层；指导 grouped combine 的顺序容忍与调度。
- **Bevy（arXiv 2611.04794）**：多请求 runahead/层间批处理暴露未来层 demand；多会话批处理为后续方向，本轮不做。
- **OSTINATO/SSD 分层**：16GB VRAM + 64GB RAM 下先做 host 层 + pinned/registered staging + 异步 copy，不上磁盘。

---

## 10. 提交与验证记录（随进展回填）

- `ca14216` docs(w7-01): 统一异步同步管线实现设计评审（103 行）。
- `0a41422` perf(w5): device-resident GPU chain (#563) rebase（W1–W5 曾全绿、ids/text 一致，P1 改动前）。
- `d9b7a77` feat(w7-01): 统一异步同步管线 P1（`gpu_sync_pipeline.{hpp,cpp}` 新增；`gpu_hip.cpp`/`gpu_runner.{hpp,cpp}`/`qwen4_moe.cpp`/`qwen4_forward.cpp`/`qwen4_stats.cpp`/`qwen4_impl.hpp`/`tests/check_w5_stats.py` 修改；`tests/test_w7_sync_pipeline.cpp`+`run_w7_sync_pipeline.sh` 新增，12 文件 +700/−42）。
- `e8864c6` docs(w7-01): Stage-3 真异步融合设计 + P2 审计（本报告初版 + `SYNC_PIPELINE_DESIGN_20261228.md` §8）。
- `d952e14` fix(w7-01): 事件池 stream_waited 双向回收加固（copy 流 wait 引用的 event 不得被回收；T2b 用例，W7 683 checks）。
- **P2 提交（本提交，HEAD，基于 `d952e14`）**：`SI_W7_DEVICE_ACT=1` 设备常驻 HC 激活链（默认关=旧路径零变化）+ 自动对拍门 `check_w7_device_act.py`/`run_w7_device_act.sh` + 本报告 §11。
- 全量回归（2026-12-28 12:36–12:53，同一 GPU 锁内串联，日志 `/tmp/w701_build/p2_regression2.log`）：device_act `DEVICE_ACT_RUNNER_OK`（12:36:51）→ W7 **683 checks PASS**（12:36:58）→ W5 **ALL PASSED** 含 `PASS: Qwen4 generated ids match baseline` + `W7_SYNC_OK`（12:42:35）→ W1 ALL GREEN（12:47:35）→ W2 GREEN（12:49:09）→ W3 GREEN（12:50:58）→ W4 **ALL PASSED**（`test_w7_expert_sync` 721 / `test_vram_w4_integration` 456 / `test_session_state` 115 / `test_page_manager` 207 / `test_expert_cache` 112 / `test_predictor_bridge` 78 等，12:53:54）→ 末尾 `ALL_P2_REGRESSION_GREEN`。
- canonical 16-token（`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --gpu`，20 fwd=5 prefill+15 decode）：默认 `host_syncs=10629`、reasons `[502,5640,20,0,4467,0,0,0]`（sum=10629 守恒）、`compute_waits=1600`、`wait_fallbacks=0`、`boundary_syncs=20`、`events_live=323`、`event_pool_free=1`；P2 dev `host_syncs=9029`、reasons `[502,4040,20,0,4467,0,0,0]`、`events_live=323`，ids/text 逐字一致（见 §11.2）。
- 性能口径：同机 A/B decode 中位仍在 2.24–2.30 TPS 噪声带（P2 删 1600 sync/run 但墙钟主因是 DEMAND_MISS，见 §11.3）；W9 基线 399.3 ms/2.504 TPS 来自不同 campaign，不可直接对比。
- 卫生：device_act 门与 W5/W4 尾部检查均记录进程退出后 VRAM 回到空闲底噪 **90,603,520 B**（容差 +256 MiB）、`No KFD PIDs`、`:8080 not listening`；不启 llama-server。（注：12:54 后 D 线在 `.review-a` 独立跑 canonical review，其 VRAM 占用属 D 进程，非本线残留。）

---

## 11. P2 设备常驻 HC 链落地实测（2026-12-28 午，flag `SI_W7_DEVICE_ACT=1`，默认关）

### 11.1 实现内容（4 个 engine 文件 + 1 个回归脚本/检查器，均在 `gpu/sync-pipeline`）

目标：先落地 §4.3 中**不依赖 B/W8、风险可控**的 HC 残差/inject/head 常驻切片（S0+S2 的 HC 部分），把宽残差 `res` 与 `inject` 留在 HBM，HC combine 不再逐层 host `downloadSync`；token 边界一次 TOKEN sync 同时收口 logits 与最终 `res`（供 MTP `trunk_res_hist`）。

- `engine/qwen4_impl.hpp`：slot 枚举**末尾追加** `kSlotHeadLogits`（不重排既有 slot）；`hc_mix_w3/hc_mix` 增加带默认值的 `bool res_device=false, keep_inject_device=false`；新增 `hc_mix_launch(...)`、`hc_combine_device(...)`、`hc_res_upload(...)` 声明。
- `engine/qwen4_hc.cpp`（重写，旧 CPU/host 路径完整保留）：
  - `hc_mix_launch`：`res_device=true` 时从 `kSlotHcRes` 读残差（否则异步上传到 slot0），跑 norm→down→prepare→up→mix，返回设备 `mixed_dev`，**不做任何下载**；
  - `hc_mix_w3` 始终下载 `mixed_`（GDN/QSA/MoE 主机编排仍需 `cur_`），仅当 `!keep_inject_device` 才下载 `inject`；
  - `hc_combine_device(block_host, block_dev)`：`res/inject` 取常驻 slot，block 二选一（host 向量异步上传 `kSlotHcBlock`，或直接用设备指针如 MoE `moe_out_dev`），调 `gpu_hc_combine_f32` 后**不 sync**；
  - `hc_res_upload`：异步上传 `res` 到 `kSlotHcRes`。
- `engine/qwen4_forward.cpp`：`dev_act = runtime_ && chain && getenv("SI_W7_DEVICE_ACT")[0]!='0' && !dump_enabled`（**dump 强制 legacy**）；初始化后 `hc_res_upload`；PLE 层（动态 `cfg.ple_layer`，本模型实测为 **1**）dev 模式下 `il>0` 先 `downloadSync` 刷新 host `res`→`apply_ple`→异步重传（`il==0` 时 host res 即初始 embedding，直接 apply+重传）；attn/ffn 的 `hc_mix` 传 `(true,true)`，两处 combine 改 `hc_combine_device`；`trunk_res_hist.push_back(res)` 延迟到 token 边界 D2H 之后；head 走 `hc_mix_launch(res,head,true)`→`matvecDev` 写 `kSlotHeadLogits`→`downloadSync({logits,res}, TOKEN)`→`endToken()`→push hist，并补一次 `++w3_vec_ops` 保持遥测口径。legacy 分支逐行保留。
- `engine/qwen4_stats.cpp`：`sync_pipeline` JSON 新增 `device_activation`（取值与实际路径一致，`dump` 时为 false）。
- 新增 `engine/tests/check_w7_device_act.py` + `engine/tests/run_w7_device_act.sh`：同一二进制锁内各跑一次默认/`DEVICE_ACT=1`，断言 ids/text 逐字一致、专家调度计数逐项相等、`host_syncs/host_boundaries/CHAIN` 严格下降、TOKEN 边界=tokens、`wait_fallbacks=0`、reason 分桶和=host_syncs、事件池/`events_live` 健康、H2D/D2H/copy_ops 不增、VRAM 轮询回基线（+256 MiB 容差）、无 KFD PID/:8080 空闲/无残留进程。

> 动态配置：未写死层数/`ple_layer`/维度；`ple_layer`、`n_layer`、`hc*`、vocab 均取自 `cfg`。

### 11.2 同机 A/B（同一本地 helper `SHALLOW_HIP_RUNTIME=.../sync-pipeline/.../hip-gfx906`、同一 GPU 锁、背靠背；排除共享 runtime helper 漂移）

| 版本 | dec 后 15 fwd 中位 ms（3 run） | TPS | host_syncs | CHAIN 桶 | host_boundaries |
|---|---|---:|---:|---:|---:|
| parent `0a41422`（P1 前，detached worktree `ab-parent`） | 441.2 / 438.0 / 446.6 | 2.267 / 2.283 / 2.239 | **12229** | — | — |
| P1 `d9b7a77` 默认（`bench/r1..3`） | 435.8 / 435.4 / 437.9 | 2.295 / 2.297 / 2.284 | **10629** | 5640 | 5660 |
| 当前工作树默认（hardening `d952e14` + P2 代码，flag=0，单次） | 443.1 | 2.257 | **10629** | 5640 | 5660 |
| **P2 `SI_W7_DEVICE_ACT=1`（单次，runner 复跑一致）** | 447.0 | 2.237 | **9029** | **4040** | **4060** |

- 三次 parent 与当前默认/devact 的 **16 ids 与文本逐字一致**（含 parent A/B 共 5 次运行）：ids `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`；text ` Paris. The capital of France is not London. Therefore, the capital of France`。
- 默认 vs devact 专家调度块**逐项相同**：`demand_hits=4911 / demand_loads=1489 / prefetch_hits=472 / prefetch_loads=2016 / prediction_hits=6675 / evictions=11 / slot_map_uploads=800 / assignment_uploads=800 / expert h2d_bytes=7,308,361,728`。
- 分桶（8 桶，sum 精确等于 host_syncs）：默认 `[502,5640,20,0,4467,0,0,0]`；devact `[502,4040,20,0,4467,0,0,0]`。**CHAIN 精确 −1600（=2 combine/层×40 层×20 fwd）**；TOKEN=20 不变；DEMAND=4467、OTHER=502 不变。
- 字节/算子（20 fwd，`runtime.gpu`）：

| 指标 | 默认 | DEVICE_ACT | Δ |
|---|---:|---:|---:|
| `host_syncs` / fwd | 10629 / 531.45 | 9029 / 451.45 | −1600 / −80.0 |
| `host_boundaries` | 5660 | 4060 | −1600 |
| `h2d_bytes` | 10,011,425,608 | 9,907,033,928 | **−104,391,680（−99.56 MiB，5.22 MiB/fwd）** |
| `d2h_bytes` | 1,464,034,080 | 1,412,234,720 | **−51,799,360（−49.40 MiB，2.47 MiB/fwd）** |
| `copy_ops` | 33060 | 25060 | −8000 |
| `compute_ops`（raw gpu 计数） | 15971 | 14371 | −1600（边界 marker 计数，非数学 kernel 减少；`gpu_chain.compute_ops` 仅 −20，来自 head 计数口径，已补 `w3_vec_ops` 自增回到 5440） |
| `events_live` | 323 | 323 | 0（无泄漏斜率） |
| `wait_fallbacks` / `boundary_syncs` / `tokens` | 0 / 20 / 20 | 0 / 20 / 20 | 不变 |

- 内存（**净减少，非泄漏**）：`runtime.memory.alloc_calls/release_calls` 各 −1（11900→11899 / 823→822），`memory.peak_bytes`、`expert.cumulative.device_bytes`、`runtime.expert_cache.device_bytes`、`runtime.gpu.device_bytes_live/peak` 均 **−16,400 B**；池快照中差异全部落在 `w5_compat_scratch`（`used_bytes 164,999,916→164,983,516`，两次 `live_leases` 均为 728，其余命名池容量/用量/租约逐字节相同）。即 dev 路径少走一次兼容分配租约（`gpu_alloc`→`w5_compat_scratch`，见 `gpu_hip.cpp:305`），量级 16.4 KB / 9.8 GB（约 1.7 ppm）。池 `used_bytes` 与 `live_leases` 的快照时点/高水位语义未逐行核对，故不武断指认具体站点；可确定的是 dev 为**净减少**、`events_live` 持平 323、进程退出后 VRAM 回到空闲底噪 **90,603,520 B** 且 `No KFD PIDs`，不构成泄漏或显存增长。

### 11.3 关键诚实结论：为什么删了 3200 次 sync，TPS 仍持平

P1（−1600）+ P2（−1600）累计把 `host_syncs` 从 12229 压到 9029（**−26.2%**），但同机 A/B 的 decode 中位 TPS 始终在 **2.24–2.30** 噪声带内，没有可测提速。这不是实现无效，而是两类 host sync 的墙钟性质不同：

1. **激活链边界 sync（CHAIN，本次主要删除对象）在当前串行单流依赖里大多是“已完成事件的收尾等待”**：host 把一段 GPU 工作 enqueue 后到达 `downloadSync` 时，GPU 往往已跑完该段，`eventSync` 立即返回；它主要损失的是 **host 超前 enqueue / 跨层 overlap 能力**，而当前层间本就串行、没有可与之重叠的独立工作，所以不进入 GPU 关键路径。删除它降低了 host 开销与拷贝流量（字节数实降），但不缩短 GPU 流水时间。
2. **真正的墙钟阻塞是 DEMAND_MISS=4467（223.35/fwd）**：专家 H2D 需求未命中时，host 在 `issueExpertLoad(demand=true)` 的三矩阵 `eventSync`+`broker.poll`、`evictSlot` drain 上**真实等待拷贝/驱逐完成**（毫秒级数据传输），且没有用 copy/compute 重叠掩盖；其次是 OTHER=502（25/fwd，KV 分页/会话状态同步）。这些 P1/P2 未触碰。
3. 测量窗口只有 **5 prefill + 15 decode**，decode 前若干 token 含专家缓存预热（stderr `forward_ms` 可见约 460→380 ms 下行），“后 15 中位”仍混入预热；跨 campaign 的 W9 399.3 ms/2.504 TPS 来自不同提交/条件，**不能与本次同机 A/B 直接对比**。

因此“2.5 TPS 是假异步/宿主阻塞链”在机制上成立（确实存在数千次可删边界与真实 demand 阻塞），但**本轮可安全删除的 HC 边界不是当前墙钟主因**；TPS 的可测提升必须等 B A2 把 demand 等待改成 compute/copy 流依赖 + token 边界批量 drain（消 DEMAND 桶）、设备侧 planLayer/双缓冲 slot_map（消 router 40/fwd 与 host ids D2H），并叠加 S3 激活常驻与融合减 launch，然后在锁内用同一 3-run 口径复测。**不得用“sync 数下降”代替 TPS 验收，也不得止步于当前 2.2–2.3 TPS。**

### 11.4 P2 后剩余 CHAIN 202/fwd 的精确构成（对应 §4.1 站点）

| 来源 | 次/fwd | 处置归属 |
|---|---:|---|
| #1 `hc_mix_w3` attn+ffn 仍下载 `mixed_`（GDN/QSA/MoE 主机编排消费 `cur_`；inject 已可在 dev 跳过，仅减字节不减 sync，留待 S3） | 80 | S3 设备激活链（GDN/QSA/MoE 吃设备 mixed、吐设备 block） |
| #2 GDN state/out 下载（30 线性层） | 30 | S3/S4，**W8/MTP 状态镜像强耦合** |
| #3 QSA 下载（10 全注意力层） | 10 | S3，QSA 状态镜像同 W8 |
| #5 `moe_route_w3` probs/ids/weights 批量 D2H（1/层） | 40 | B 设备 planLayer + predictor D2H ring（过渡保留 ids 1 次） |
| #6 shared expert out 边界（1/层） | 40 | S1 + **B `endStep` 重构同批**（当前为保专家安全序保留 host out 往返与 endStep 时序） |
| #7 PLE 内部 `downloadSync`（`ple_layer=1`） | 1 | S3 PLE 设备常驻 |
| PLE 层 dev 模式新增的 host `res` 刷新（`il>0` 调 host `apply_ple` 前） | 1 | S3 后随 PLE 设备化删除（本轮为正确性的临时边界，抵消 head #8 的 −1） |
| **合计 CHAIN** | **202** | 实测 `4040/20=202`，与逐站点加总一致 |

加上 DEMAND 223.35 + OTHER 25.10 + TOKEN 1.00 = **451.45 host_syncs/fwd**（9029/20）。终态 ≤1/fwd 的缺口主要在 B（223+40）与 S3/S4/S1（80+40+30+10+1+1=162）及 OTHER 25。

### 11.5 本轮明确未做（依赖/越权，不静默跳过）

- **B A2 接线**：`drainDemandLoads / flushSlotMapAsyncFenced / slotMapActive / slotMapBufferEvent / SI_W5_EXPERT_ASYNC_DEMAND` 在本分支头文件尚不存在（B 仍在 `gpu/w4-expert` 构建，12:24 观察到 CPU 编译），**不 cherry-pick 未合入提交、不 merge main**；合入后按 §6.1 接线并补 `SI_W5_EXPERT_ASYNC_DEMAND=0/1` 两套 `host_syncs`/`demand_miss_wait_*`/H2D/TPS/ids 数据。
- **S1 shared-expert 设备直连 + `endStep` 时序重排**：与 B 正在改的 `endStep`/驱逐 EVICTING 属同一高冲突区，等 B 契约落地同批做。
- **S3/S4 GDN/QSA/PLE 激活与状态镜像常驻**：与 C/W8（`mtp-gpu`，`c664f45`）的 MTP 回滚/状态镜像强耦合，不单方面删 `sync_gdn_device_from_host`。
- **OTHER 502（25/fwd）细分与流等待化**：`page_manager.cpp`/`session_state_*.cpp` 属会话/分页 ownership，改动前与 B/C 确认；本轮仅静态定位（§1.2/§8），未改其行为。
- **插件内核融合（§5.3）**：`gfx906_*` 在插件目录且共享 helper 已漂移，非 A 本轮独占 ownership；grouped MoE 与 router 尾段融合已在审计中确认现状，新增融合需 hipcc + 微基准（`GFX906_P1_KERNEL_MICROBENCH_20261227.json` 基线）与 D 审核，不在本切片夹带。
- 不 push、不 merge main、不改主仓与其他 worktree（`ab-parent` 仅只读 A/B，用完移除）；不启 llama-server；测后 VRAM 回 90,603,520 B 底噪、无残留/:8080 空闲。

### 11.6 回归与提交

- 自动化门：`bash engine/tests/run_w7_device_act.sh`（内部 `flock`，**勿外层再套锁**）；产物 `build/w7-device-act/logs/{def,dev}_stats.json,{def,dev}.{out,err},check.log`。
- 2026-12-28 12:36–12:53 串联回归 `ALL_P2_REGRESSION_GREEN`：device_act / W7(683) / W5(含 ids 对拍+MTP smoke) / W1–W4 全绿，详见 §10。
- P2 作为 `d952e14` 之后的独立提交推送（不 amend、不改写 D 正在复审的 `d9b7a77..d952e14` 区间）；提交 hash 以 PR HEAD 为准。

### 11.7 D 初审（d952e14）4 个 P3 残余的处置

D 线在隔离树复审 `d952e14`：W5 ALL PASSED、ids/text 一致、host_syncs=10629（reasons 守恒）、compute_waits=1600、wait_fallbacks=0、events_live=323、H2D 差异 51,200 B=800×64 B（assignment 改 D2D）、expert 计数逐项相同、测后 VRAM 90,603,520 B/KFD=0/:8080 空闲；P0×3 全在 B 范围（`expert_slot_pool.cpp:391`、`expert_cache.cpp:175/244`），A 未改。4 个 P3 处置：

1. **DEMAND_MISS 桶误纳 `waitForCompute` 兜底 sync**：`qwen4_moe.cpp:140` 的 `SyncReasonScope(GPU_SYNC_DEMAND_MISS)` 目前覆盖到 `waitForCompute(il)`（:160）。正常路径 `wait_fallbacks=0` 不触发；但 fail-closed 兜底 `eventSync` 若发生会被误记为 demand miss。**处置（同 PR 追加提交）**：把 DEMAND_MISS 作用域收窄到真正发起 demand 加载的 `planLayer`/`poll` 段，`waitForCompute` 兜底归入计算依赖等待桶（MOE_ASSIGN/OTHER），保证只统计真实 host 阻塞；正常 run 计数不变（4467 仍来自 B `issueExpertLoad(demand)` 同步段，经 `planLayer` 调用栈计入）。
2. **`beginToken` kind 硬编码 0（`qwen4_forward.cpp:51`）→ prefill 被标 decode，tokens=20 vs decode 15**：**处置分两半**：(a) 本分支可做——新增 A 侧 phase 来源（引擎记录 prompt 长度，经 `forward` 相位或最小 additive 的 `main.cpp` 一行 setter 钩子），让 `gpu_sync_pipeline` 分别统计 prefill/decode token 数，修正 D parser 启发式；(b) B 的 `ExpertCache::setPrefillMode(bool)` 在 `gpu/w4-expert` `006c3dc` 才出现，本分支头文件尚无该 API，**待 B A2 合入后在阶段 3 接线**（见 §6），届时 `cache->setPrefillMode(pos < prompt_len)` 与 pipeline kind 同源。在 B 合入前不调用不存在的符号、不 cherry-pick。
3. **`sync_gdn_device_from_host` 死代码（`qwen4_gdn.cpp:134`，仅 :107 注释提及，无调用）**：为避免与 W8/MTP（`mtp-gpu`）状态镜像分支产生删除冲突，**保留并加 `// UNUSED` 注释**说明其为 S3 设备常驻/GDN 镜像预留、随 S3 落地删除；若 D 要求硬删除则在同 PR 删定义+声明并复跑 W3。
4. **`gpu_hip.cpp` 667 行超 600 软目标（硬上限 900 未破）**：当前为单一设备后端封装（event pool + alloc + stream wait + marker），拆分需移动 `GpuHandle`/上下文布局且共享 helper 已漂移，临近 PR 不做高风险搬运；在文件头注明“软目标遗留，阶段 3 按 event-pool / allocator / stream 三块拆分”，硬上限内。

> 阶段 2（P1 统一异步管线 + P2 设备常驻 HC 链，默认关 flag）范围 GO；阶段 3 异步总门对 A 仍 FAIL 属预期：逐层 `downloadSync` 边界（§11.4 剩 202/fwd CHAIN）+ 静态 P0×3（B 范围）+ 缺 breakdown/async 埋点，待 B A2/设备 planLayer、S1/S3 与融合内核完成后在同一 PR 后续提交或阶段 3 PR 收口。
