# 05 · 运行态分页设计：QSA KV cache、QSA indexer 与 GDN state 的分层生命周期、页级置换与联动

- 日期：2026-12-28
- 状态：**设计基线（待独立审核；本文只设计，不改代码）**
- Owner：阶段 3 显存/状态分页设计工作线（01/05）
- 落地 worktree：`/home/wpp/si-wt/state-paging-poc`，分支 `gpu/state-paging-poc`（基于 `main@a1625bc`）
- 统一上下文：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`（下称 **Brief §n**）
- 关联/依赖文档：
  - `docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md`（下称 **01**，2026-12-28 **v2 最终版，465 行**，已与 POC as-built 逐字对齐）：`VramPagePool` / `DevicePageTable` / 16B `Pte` / `deviceLookup` / **POC 八态状态机** / 三代际（`page_gen` 进 PTE 做 ABA、`activeGeneration()` 表发布代际、`VramManager` lease generation）/ 双缓冲发布状态机的**唯一权威**；本文只定义 KV/indexer/GDN 三类状态如何落到 01 的页池与页表，以及联动、置换与失败模式，不重新定义底层布局与状态机。**命名/签名以 01 §4 与 POC `pocs/state_paging/` as-built 为准（camelCase C++ API）**；01 早期草稿中的简化 lookup 签名、精简态状态机、下划线风格发布方法与旧命名空间等表述均已作废，本文不再引用。
  - `docs/design/00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`（原则 P1–P6、差距总表）
  - `docs/SYNC_PIPELINE_DESIGN_20261228.md`（流/事件/事件池与 sync reason 口径）
  - `docs/GPU_VRAM_MANAGER_20261227.md`（下称 **VRAM 旧文**）：`memory/` 库与 VramManager 账本、copy stream+event 排序、host backing 契约继续有效；**但其中 §8.4/§8.6 的阶段 2 粒度口径被本文 supersede，见下**。
- 证据基线：`main@a1625bc`（PR #1–#5 已合并）；所有 `file:line` 均对应该 worktree 当前工作区，行号随代码演进可能漂移，审核时以符号名复核。

> **Superseded 声明（显式）**
>
> 1. VRAM 旧文 **§8.4 中“每会话/每层一个整块 FixedSlot 槽 + HostBacking 整块页”的槽位口径**（对应 `engine/vram_plan_builder.cpp:147-157` 的 `w4_gdn_L<layer>`/`w4_indexer_L<layer>` 每会话一槽、`engine/session_state_alloc.cpp:44-71` 一次 acquire 整块）作为**阶段 2 过渡分配方式**被本文的**页级逻辑页→物理页映射** supersede；KV 的 16-token 逻辑页/LRU/COW/copy-event 排序约定（VRAM 旧文 §8.4 前半，`engine/page_manager.hpp:58-73`）**保留并扩展**，不是被推翻。
> 2. VRAM 旧文 **§8.6 的“session 级 spill/resume”**（`spillSessionState`/`resumeSessionState` 整会话换出，`engine/session_state_alloc.cpp:329-456`）与 **“每层整块 host mirror D2H”**（QSA K/V 镜像 `engine/qwen4_qsa.cpp:266-280`、GDN state/conv 镜像 `engine/qwen4_gdn.cpp:108-125`）被本文的 **(session,layer,kind) 页级生命周期 + 仅 token 边界回传** supersede；session 级整体换出降级为“所有页块批量换出”的一个薄封装，不再是唯一粒度。
> 3. **保留的硬约束（不 supersede）**：所有 H2D/D2H/D2D 走 copy stream + event，compute stream 经 `eventWaitCompute`/`eventWaitCopy` 建序（`engine/kv_page_store.hpp:49-99`）；**活跃长上下文的 QSA indexer（raw tail + pooled keys）原则上常驻 HBM，只允许非活跃 session 的 indexer 冷数据换出**（VRAM 旧文 §8.6 末段，实现于 `engine/session_state_alloc.cpp:458-491`，本文 §4.2 继承并页级化）；`release_after`/fence 回收防 UAF（VRAM 旧文 §8.3）。
>
> 上述 superseded 的正式对照表亦见 **01 §2.6**（含“旧文档行内戳记由 arch-docs 协调线追加”的分工）；本文不修改 `docs/GPU_VRAM_MANAGER_20261227.md` 原文件。

---

## 1. 目标与非目标

### 1.1 目标（映射 Brief §1）

1. **Brief §1.1 GPU 连续执行**：QSA K/V、QSA indexer（raw tail + pooled keys）、GDN state/conv 全部以设备页表寻址、设备常驻；删除每层 K/V 与 GDN state/conv 的 host mirror D2H（现状证据见 §2），层内 `downloadSync` 归零，token 边界只回传 logits/ids（`engine/qwen4_forward.cpp:162-167`）。
2. **Brief §1.3 CPU 只做预测与提前置换**：页换入/换出由 CPU 预取器在 token 边界外规划，经 copy stream 异步执行，写 **inactive generation** 页表；GPU 当前 token 只读冻结的 active 页表，不发起 demand、不等待临时 H2D。
3. **Brief §1.4 双缓冲/代际隔离**：复用 01 的 `DevicePageTable` 双 generation 与 16B `Pte`（含 `gen`），token 边界 event/fence 切换；任何被 GPU 读/写的物理页不得被 CPU 回收或覆写。
4. **Brief §1.5 显存分层之“运行时状态虚拟分页”**：
   - QSA KV cache：随上下文增长，按 token 页（现有 16-token 页，`engine/page_manager.hpp:59`）分页；
   - QSA indexer：raw tail（未凑满 `compress_ratio` 的在途块）与 pooled keys（每 `compress_ratio` 个 cell 一个池化键）分类分页，与 KV 页生命周期协同；
   - GDN state：SSM state + conv history 按 `(session, layer)` 块分页，活跃 session 常驻更新，非活跃 session 可整块换出。
5. **Brief §1.6 通信边界与可观测**：错误码/页表 stale/置换计数设备侧累积，token 边界一次读取；`host_syncs/token` 收敛到 token 边界数量级，`events_live` 斜率≈0。
6. **可迁移、可回归**：全部几何来自运行时 `ModelSpec`/`ModelLayout`（`engine/session_state_layout.cpp:62-178`），不写死 Qwen4 层数/head 维/`compress_ratio`；每阶段可开关回退，20 forward canonical 对拍 ids/text 零漂移，VRAM 回 `90,603,520 B`（Brief §2 W5 基线）。

### 1.2 非目标（明确不做）

- **不改模型数学**：不改变 QSA 稀疏选择、indexer 池化、GDN delta-rule、MTP 验证的任何数值语义；页化只改变存储与寻址。任何 logits 差异须按 06 由用户接受。
- **不做逐 token 状态迁移**：GDN state 是递归更新的热状态，**活跃 session 的 GDN 页不随 token 换出**；换出只发生在 session 挂起/抢占等冷边界，且粒度为 `(session,layer)` 块（§4.3）。
- **不依赖硬件 GPU VMM**：主路径为软件页表 + `VramManager` 固定池（Brief §1.7、00 §5）；`hipMemMap` 等仅做可选探测，不作为验收前提。
- **不把 indexer 冷数据每层搬回 host**：不允许在 attention 前向关键路径上逐页 H2D 扫描 host 上的 pooled keys；活跃长上下文 indexer 常驻（VRAM 旧文 §8.6 硬约束）。
- **不重做专家段置换**：专家 segment/slot 双缓冲归 02；本文只在“页表/代际/事件”机制上与其对齐，不定义专家槽。
- **不处理非专家常驻参数**：embedding、投影权重、norm、head、PLE 常驻投影等不分页（00 D-003）；PLE 大表 hash 仍留 CPU（Brief §1.5），本文仅记录其 lease 波及面（§2.4）。
- **不把 MTP 私有同步链当主路径**：MTP draft GPU 私有 PM/私有同步（`engine/qwen4_mtp_gpu.cpp:158`、`engine/qwen4_mtp_gpu_qsa.cpp:49-75`）仅在 §4.4/§7 给出兼容与回滚约束，迁入连续链归 03。

---

## 2. 现状取证（main@a1625bc）

### 2.1 三类状态的几何、布局与分配点

几何全部由 `buildModelLayout()` 从 `ModelSpec` 推导（`engine/session_state_layout.cpp:62-178`），无模型常量。

| 状态 | 几何公式（运行时） | 设备布局 | 分配点 / 池名 |
|---|---|---|---|
| QSA KV（每 attention 层） | `kv_token_bytes = 2*kv_dim()*kv_elem_bytes`；`kv_page_bytes = page_tokens*kv_token_bytes`（`session_state_layout.cpp:90-93`；`page_manager.cpp:39-41`）。`kv_dim()=n_kv_heads*head_dim`（`model_spec.hpp:56`） | 每物理页 K 区在前、V 区在后，`page_stride=page_tokens*2*kv_dim`（`gpu_runner.cpp:282-288`）；物理页池连续 slab | 每 attention 层一个 `PageManager`，`w4_kv_L<layer>` FixedSlot，1 slot=1 物理页（`vram_pool_names.hpp:40-42`；`vram_plan_builder.cpp:356-363`；构造 `engine_runtime.cpp:497-505`） |
| QSA indexer raw tail | `raw_cells = compress_ratio`；`raw_tail_bytes = ratio*indexer_head_dim*4`（`session_state_layout.cpp:97-101`；`compress_ratio` 见 `model_spec.hpp:51`） | 设计为 `f32[raw_cells][indexer_head_dim]`（`session_state.hpp:141-142`） | 与 pools 合在**一个** `w4_indexer_L<layer>` 整会话槽（`session_state_alloc.cpp:44-56`；池容量 `vram_plan_builder.cpp:153-157`） |
| QSA indexer pooled keys | `pool_capacity = ceil(max_positions/compress_ratio)`；`pool_bytes = pool_capacity*indexer_head_dim*4`（`session_state_layout.cpp:102-107`） | `f32[pool_capacity][indexer_head_dim]`（`session_state.hpp:143-144`），紧跟 raw 区之后（`session_state_alloc.cpp:55`） | 同上，整会话一槽；kernel 实际只吃 pools 指针（`qwen4_qsa.cpp:137-143`） |
| GDN state（每 recurrent 层） | `gdn_state_bytes = n_v_heads*state_dim*head_dim*4`（`session_state_layout.cpp:113-115`；字段 `model_spec.hpp:68-71`） | `f32[n_v_heads][state_dim][head_dim]`（`session_state.hpp:161`） | 与 conv 合在一个 `w4_gdn_L<layer>` 整会话槽（`session_state_alloc.cpp:59-71`；`vram_plan_builder.cpp:147-151`） |
| GDN conv history | `conv_bytes = conv_channels()*(conv_k-1)*4`，`conv_channels()=2*n_k_heads*head_dim+n_v_heads*head_dim`（`session_state_layout.cpp:116-118`；`model_spec.hpp:78`） | `f32[conv_channels][conv_k-1]`（`session_state.hpp:163`），紧跟 state（`session_state_alloc.cpp:70`） | 同上 |
| PLE hist（波及面） | `hist_rows=hc.count*hidden`，`hist_cols=(ple.conv_k-1)*ple.ngram`（`session_state_layout.cpp:127-135`） | 单 `w4_ple` 整会话槽（`session_state_alloc.cpp:73-82`） | 本文不页化，仅要求销毁/换出账本不遗漏（§7-F7） |
| MTP draft（波及面） | 私有 indexer（同 QSA 几何）+ `h_next_bytes=hidden*eh_proj_streams*4` + `res_hist_bytes=hc.count*hidden*4`（`session_state_layout.cpp:141-174`） | `w4_indexer_mtp` + `w4_mtp_state` 两槽/块（`session_state_alloc.cpp:84-109`） | 私有 `PageManager` 构造于 `qwen4_mtp_gpu.cpp:158`；回滚靠整 buffer D2D 影子（`session_state_tentative.cpp:28-40`） |

> **现状与设计注释的两处偏差（页化时必须一并纠正）**
>
> 1. **会话级 `idx_raw_dev` 目前不在热路径**：`qsa_forward_w2` 传给 indexer kernel 的 `raw_cache` 是每层 `QsaDeviceState` 的 scratch `qd.raw_cache`，其容量是 `cap_cells = max_logical*page_tokens`（`qwen4_qsa.cpp:25`、`:72`、`:142`；`gpu_qsa_indexer.hpp:125`），而不是 `compress_ratio` 个在途 cell；`SessionState::QsaLayerState::idx_raw_dev`（`session_state.hpp:141`）在 `session_state_alloc.cpp` 分配后，全仓除 session_state 自身外无引用（grep `idx_raw_dev` 仅命中 `session_state*.cpp/.hpp`）。即：**raw tail 的“ratio 块”几何只存在于账本，kernel 实际按完整前缀连续 raw_cache 工作**（ABI 注释 `gfx906_qsa_indexer_abi.h:18-20,42-46`：按全局 cell 位置追加、按 `[b*kpool,b*kpool+kpool)` 块池化）。
> 2. **`qd` scratch 按 `qsa_idx` 每层一份、跨 session 共享**（`qwen4_qsa.cpp:84`，`ensure_qsa_device_temps` 仅初始化一次 `:10`），而 pools 是会话级 lease（`:137`）。当前单活跃会话不出错；多会话并发时 raw_cache/scores/cells 会互相覆盖，页化设计必须把“在途 raw 块”纳入 `(sid,layer)` 页表。

### 2.2 生命周期与同步点现状

**QSA KV（PageManager，已页化）**

- 创建：`createTable` 分配 `max_logical_pages` 的 host `phys[]` 与**双缓冲 int32 设备块表** `bt_dev[2]`（`page_manager.cpp:84-107`；结构 `page_manager.hpp:99-121`）。
- 增长/写：`appendTokens`→`ensureTokens` 逐逻辑页 `allocPhysical`（`page_manager.cpp:365-393`）；每层 QSA 先 `cowTouchPage`（MTP）再 `appendTokens`，随后 **`waitCopies()` 阻塞等待全部在途拷贝**（`qwen4_qsa.cpp:57-61`），再 `flushBlockTableAsync` 整表 H2D 并让 compute 流等事件（`qwen4_qsa.cpp:62-64`；`page_manager.cpp:445-464`）；`gpu_qsa_kv_append` 经 int32 `block_table` 写 K/V（`qwen4_qsa.cpp:204-219`；ABI `gfx906_qsa_attention_abi.h:70-84`）。
- 读：`gpu_qsa_attention` 同样吃 int32 `block_table`（`qwen4_qsa.cpp:222-246`；ABI `gfx906_qsa_attention_abi.h:117`）。
- 驱逐：池满时 `allocPhysical`→`evictVictim`，LRU + `pin_tail_pages` + tentative 保护（`page_manager.cpp:235-255,311-360`）；D2H 前发 compute marker 并让 copy 流等待（`:269-274`），映射**立即**清除、冷索引在 D2H 完成后插入（`:291-298`、`:619-641`）；无 host 冷槽时直接丢弃（`:301-308`）。`HostPageStore` 固定槽容量 0 即“驱逐即丢弃”（`kv_page_store.hpp:120-151`，注释 `:124-125`）。
- 预取：`prefetchPlan` 产 H2D/MISS op，`applyCopies` 异步发 copy，`pollCopies` 边界收口（`page_manager.cpp:503-657`）；MISS 目前无 NexusDB 适配器填充（`PageCopyKind::MISS`，`page_manager.hpp:75-80`；`page_manager.cpp:521-527`）。
- 截断：`truncate` 先 `waitCopies`，回收 `keep` 之后物理页与 host 冷槽（`page_manager.cpp:395-416`）。
- 销毁：`destroyTable` 先回滚 COW、`waitCopies`，再释放全部物理页/冷槽/双缓冲表（`page_manager.cpp:128-175`）。
- 注意：运行时构造 `PageManagerConfig` **未设置 `pin_tail_pages`**（`engine_runtime.cpp:497-505`），即默认 0（`page_manager.hpp:65`），尾部保护能力存在但当前关闭；`host_cold_pages` 被设成与 `active_pool_pages` 相等（`engine_runtime.cpp:503`）。

**QSA indexer（会话整块 lease，无页表）**

- 分配：每会话每 attention 层一个 `w4_indexer_L<layer>` 槽，raw+pools 连续，一次性 zero（`session_state_alloc.cpp:44-56,112-115`）。
- 写/读：indexer forward 在设备侧 append raw、池化完整块、打分选择，pools 指针来自会话 lease（`qwen4_qsa.cpp:137-171`；`gpu_qsa_indexer.hpp:120-148`）；但 raw 走层 scratch（§2.1 偏差 1）。
- 统计：`qd.stats` 为 `int64[3]`，**每层开始都 zero**（`qwen4_qsa.cpp:123`），层尾随 `downloadSync` 读回（`:264,272,283-285`）；`pools_written`/`raw_cells_written` 字段在 session_state 外**从未更新**（grep 仅命中 `session_state_tentative.cpp` 快照读取），池数由 host 按 `(position+1)/kp` 推算（`qwen4_qsa.cpp:286-295`）。
- 换出：仅会话级 `spillSessionState(include_indexer=true)` 整块 D2H（`session_state_alloc.cpp:345-356`），或 `spillColdIndexers(active_ids)` 只换非活跃 session（`:458-491`）；两者都是 `spillLeaseToHost` 同步 `eventSync` 边界（`:265-300`），不是页级。

**GDN state（会话整块 lease，无页表）**

- 分配：每会话每 recurrent 层一个 `w4_gdn_L<layer>` 槽，state+conv 连续并 zero（`session_state_alloc.cpp:59-71,116-119`）；首次使用时还会再 H2D zero 一次（`qwen4_gdn.cpp:46-53`）。
- 更新：`gpu_gdn_step_f32` 在 compute 流原地更新 state/conv（`qwen4_gdn.cpp:83-90`；`gpu_gdn.hpp:60-72`）。
- 同步：每层边界把 `st.ssm`、`st.conv_hist`、`out` 三路 `downloadSync`（`qwen4_gdn.cpp:108-125`，reqs `:114-116`，调用 `:124`）；host mirror 仅供 MTP 回滚，`sync_gdn_device_from_host()` 定义于 `qwen4_gdn.cpp:134-146`、声明于 `qwen4_impl.hpp:606`，但**当前全仓零调用方**（死代码路径，MTP 实际走整 buffer 影子，§2.4）。

**host 层循环与 token 边界**

- `qwen4_forward.cpp:74-133` 为 host 层循环：每层 `hc_mix`→`cur_=mixed_`（`:105`）→`gdn_forward`/`qsa_forward`（`:107-109`）→`hc_combine`→MoE；层间经 host vector 接力（00 §4.2）。
- token 边界仅 logits + 末层 wide residual 两路 D2H（`qwen4_forward.cpp:162-167`）；`history.push_back` 与 `pos++` 在 `:195-196`。
- 同步分类与计数：`GPU_SYNC_CHAIN_BOUNDARY=1`、`GPU_SYNC_TOKEN_BOUNDARY=2`、`GPU_SYNC_COPY=7`（`gpu_sync_pipeline.hpp:28-37`）；`downloadSync` 一次 marker+多 req 下载+一次 host sync（`gpu_runner.hpp:125-127`）。

### 2.3 五个具体差距（本文要消除的）

1. **每层 K/V host mirror D2H**：QSA 层尾把当前 token 的 `qd.k/qd.v` 下载到 `st.k_cache/v_cache`（`qwen4_qsa.cpp:266-278`，reqs `:273-276`），20 forward 中 QSA 10 层/fwd（00 §4.2），且 mirror 容量按 `(position+1)*kv_dim` 逐 token resize（`:266-267`）；这些 mirror 在 W2 设备链路上不被 attention 消费（kernel 读 paged pool，`qwen4_qsa.cpp:224-225`），只服务旧 CPU 路径/MTP host 镜像（`qwen4_mtp.cpp:204-208`、`qsa_indexer.hpp:143-171`）。
2. **每层 GDN state/conv host mirror D2H**：`qwen4_gdn.cpp:114-115,124`，30 个 recurrent 层/fwd（00 §4.2），目的仅是 MTP 回滚镜像，而回滚上传函数当前无调用方（§2.2）。
3. **indexer 整会话槽不可按页换出**：raw+pools 一个 lease（`session_state.hpp:152-156`、`session_state_alloc.cpp:44-56`），换出粒度=整会话（`:329-391`、`:458-491`）；长上下文 pools 随 `ceil(max_pos/ratio)` 线性增长，无法只淘汰冷 pool block；且 kernel 假设 pools 连续前缀（`gpu_qsa_indexer.hpp:143,166-167`），无页表间接。
4. **KV↔indexer 无页级联动**：`PageManager` 不知道 indexer 存在（`page_manager.hpp:123-135` 仅 KV）；truncate/evict/COW 不通知 indexer（`page_manager.cpp:395-416`、`page_manager_tentative.cpp:28-159`），indexer 的 cells/pools 与 KV 页的 token 区间只靠 host 位置隐式对应；attention 选 cell 后若对应 KV 页已被驱逐，kernel 只能报 `SI_QSA_ATTN_ERR_TABLE`（`gfx906_qsa_attention_abi.h:70-84`）。
5. **block table 无 generation/stale 校验**：设备表是裸 `int32_t[max_logical_pages]`（`page_manager.hpp:108`），无 PTE gen、无 table generation 字段；`flushBlockTableAsync` 立即把 `bt_active` 切到新缓冲（`page_manager.cpp:460`），旧表仅靠“双缓冲 + 上传 event 等待”保护（`:451-455`、`qwen4_qsa.cpp:63`），kernel 侧无法识别“表已换代/物理页已复用”；PTE 级 stale 命中不可观测。此外每层每 QSA 层都整表 H2D（`page_manager.cpp:456-457`，调用点 `qwen4_qsa.cpp:62`），表大小按 `max_logical_pages` 而非实际 `logical_pages`。

> 附带差距（设计中顺带收口）：`qwen4_qsa.cpp:60` 的 `pm->waitCopies()` 是**每层一次的 host 阻塞**（`page_manager.cpp:659-666` 内 `eventSync`），与“token 边界才收口”冲突；`gpu_runner.cpp:282-288` 的 K/V split 几何按 `sizeof(float)` 推导，与 `kv_elem_bytes` 可配（`page_manager.hpp:61`，`engine_runtime.cpp:500` 支持 f16）存在口径差，页化统一到 `kv_elem_bytes`。

### 2.4 相关 PLE / MTP 波及面（简述）

- **PLE**：`w4_ple` 整会话槽（`session_state_alloc.cpp:73-82`），当前每层 host roundtrip 仍在（00 §4.2 PLE 行）。本文不页化 PLE；但 `SessionManager::sessionLeaseCount`（`session_state_alloc.cpp:503-515`）与销毁路径必须继续覆盖它，避免页化重构后 lease 账本漏项。
- **MTP**：私有 `PageManager`（`qwen4_mtp_gpu.cpp:158`）+ 私有 indexer/state 槽（`session_state_alloc.cpp:84-109`）；trunk 的 MTP verify 走 `SessionManager::beginTentative`：对所有挂载 PM 开 COW（`session_state_tentative.cpp:71-73`）并对**全部**可变 buffer 做整份 D2D 影子（`:28-40`、`:75-100`）。页化后 MTP 回滚应复用同一套 PTE/COW 与页级快照（§4.4、§6），但 MTP GPU 私有同步链的整体迁移归 03，本文不要求其在阶段 1 完成。

---

## 3. 统一映射到 01 的 VramPagePool + DevicePageTable

### 3.1 PageKind 与逻辑页键（与 01 §4.2、POC as-built 一致）

在 01 的通用页池/页表之上，本文件定义三类状态种类的生命周期。枚举为 **01 §4.2 冻结版**（`docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md:182-195`，与 `pocs/state_paging/include/si_state_paging/page_types.hpp:13-19` 逐字一致）：

```cpp
// 01 §4.2 / POC page_types.hpp:13-19（namespace si::state_paging；产品化迁入 si::memory::paging 时类名/字段/语义不得静默变更，01 §4 卷首）
enum class PageKind : uint32_t {
    Kv      = 0,  // QSA K/V 页，每 attention 层一张表（本文 §4.1）
    Indexer = 1,  // QSA/MTP indexer raw tail / pooled keys / scores / cells（本文 §4.2）
    Gdn     = 2,  // GDN SSM state + conv history（本文 §4.3）
    Ple     = 3,  // PLE ngram/conv history（本文不页化，仅保留编号，§2.4）
    Mtp     = 4,  // MTP draft 状态 / residual ring / COW 页（本文 §4.4）
};
```

> **一致性声明**：01 v2 已与已落地 POC 对齐，`Ple=3/Mtp=4`、命名空间 `si::state_paging`、`PageState` 八态、`deviceLookup` 完整签名与 camelCase 方法名均为冻结契约（01 §4.2–§4.4）；本文 §3–§6 全部按该 as-built 契约书写，不存在待收敛的编号/签名偏差。产品化迁入 `memory/` 时仅允许命名空间迁移（如 `si::memory::paging`），类名、字段、方法语义与 check 数不得静默变更（01 §4 卷首、§4.6.4）；任何变更须先在 `docs/design/DESIGN_LOG.md` 记决策并回改 01。

本文只拥有 `Kv/Indexer/Gdn`（0/1/2）的生命周期语义；`Ple/Mtp`（3/4）在统一页池中保留编号，避免后续 03/MTP 接入时改枚举值。专家段**不进入**本枚举（归 02，01 §3.1-B/§4.2）。

- 逻辑页键统一为 01 §4.2 的 `PageKey{session_id, layer, kind, logical_page}`（`01:185`；POC `page_types.hpp:23-34`，四字段全等比较 `:29-33`）；indexer 再带 `subkind`（`RawTail=0` / `PoolBlock=1`，编码进 PTE `flags` 保留位或为每张表单独建表，由 01 §10-Q3 定稿），物理上是**每张 `(sid, layer, kind[, subkind])` 一张 `DevicePageTable`**，与现有“每 attention 层一个 `PageManager`、每 session 一张 `PageTable`”（`page_manager.hpp:123-135`、`session_state.cpp:188-210`）同构，只是把 int32 表升级为 16B PTE 表并把 GDN/indexer 纳入同一套机制。
- `layer` 一律使用 trunk 层索引（`session_state.hpp:137,160`）；MTP draft 块使用其私有 `layer_index`（`session_state.hpp:185`）并挂私有表，键空间不与 trunk 冲突。
- 页表数量：KV 与 indexer 表数 = attention 层数 × session 数；GDN 表数 = recurrent 层数 × session 数；表本身放 01/`w4_control` Arena（现状控制面估算按 int32：`vram_plan_builder.cpp:193-204`，升级 PTE 后按 16B 重算，见 §9.4 与 01 §3.4/§4.4）。

### 3.2 页大小与子页选择（全部来自 ModelSpec）

| kind/subkind | 逻辑页大小（字节） | 每 `(sid,layer)` 页数 | 选择理由 |
|---|---|---|---|
| `KV` | `page_tokens * 2 * kv_dim() * kv_elem_bytes`（同 `session_state_layout.cpp:92-93`） | `ceil(max_positions/page_tokens)`（`session_state_layout.cpp:94-96`） | 与 W2 paged attention 内核页粒度一致（`gfx906_qsa_attention_abi.h:70-84`），不改变内核访存形态；16-token 是 preset 不是常量（`model_spec.hpp:52`） |
| `Indexer/RawTail` | `compress_ratio * indexer_head_dim * 4`（`session_state_layout.cpp:99-101`） | **固定 1 页**（在途未满块） | 池化只在凑满 `ratio` 个 cell 时发生（`gfx906_qsa_indexer_abi.h:42-46`）；未满块无法从 pooled keys 重建，必须作为不可分割的在途状态常驻（§5-R5） |
| `Indexer/PoolBlock` | `pool_keys_per_page * indexer_head_dim * 4`，其中 `pool_keys_per_page = ceil(page_tokens / compress_ratio)` | `ceil(pool_capacity / pool_keys_per_page)`，`pool_capacity=ceil(max_pos/ratio)`（`session_state_layout.cpp:102-105`） | 让一个 pool 块页覆盖的 token 区间与一个 KV 逻辑页对齐，便于 §5 联动；`page_tokens % ratio == 0` 时严格对齐（推荐 preset 满足），不整除时末组向上取整并由 raw tail 兜底，启动校验打印几何 |
| `Gdn` | `gdn_state_bytes + gdn_conv_bytes`（`session_state_layout.cpp:113-118`，槽字节同 `vram_plan_builder.cpp:148`） | **固定 1 页**（`logical_page=0`，state 在前 conv 在后，偏移同 `session_state_alloc.cpp:69-70`） | 见下方“GDN 粒度决策” |

**GDN 粒度推荐决策（本文建议，属 01 §10-Q3 评审项，未冻结）：默认整层合并块一页（state+conv），不按 v-head 组拆页。** 理由：(a) 一次 `gpu_gdn_step_f32` 启动同时更新全部 v-head 的 state 与 conv（`qwen4_gdn.cpp:83-90`），拆成 v-head 页会给最热的递归 kernel 增加 N 次查表与跨页拼接，收益为零——活跃 session 本来就必须整层常驻（Brief §1.5、§4.3）；(b) state 与 conv 在同一 token 边界同时更新、同时回滚，生命周期完全一致，拆开只会产生“半页可换出”的竞态；(c) 现状槽几何已是合并块（`session_state_alloc.cpp:60-70`），页化只替换寻址与归属，不改变字节布局，回归风险最低。若评审认为整层单页过大、换出粒度粗（01 §10-Q3 明确保留此问题），可在**不改变页表/状态机/生命周期**的前提下把一个 `(sid,layer)` 的 GDN 块拆为 `state` 子页 + `conv` 子页（或按 v-head 组多页），仅调整 `page_bytes` 与 `logical_page` 编号；该拆分须用运行时几何与 MI50 拷贝带宽实测后定稿。

**indexer 池命名与预算（建议，最终池名/是否拆子池随 01 §10-Q3）**：阶段 2 把旧 `w4_indexer_L<layer>`“整会话大槽”（`vram_plan_builder.cpp:153-157`）演进为 `VramPagePool(kind=Indexer)` 共享页池（01 §3.5），本文建议按 raw-tail 小页与 pool-block 页拆为两个 FixedSlot 子池：`w4_idxraw_L<layer>`（小页，槽数≈活跃 session 数）与 `w4_idxpool_L<layer>`（pool block 页，槽数按剩余显存自动预算，禁止 `top_k*2` 类魔法最小默认，Brief §1.5/00 P3/01 §3.4）；`w4_indexer_mtp` 同理拆 `w4_idxraw_mtp`/`w4_idxpool_mtp`。旧池名按 01 §3.5 保留一个迁移版本不删，便于回退；VramManager 池几何校验沿用 `page_manager.cpp:53-61` 的 mismatch fail-fast。

### 3.3 PTE 与设备侧 lookup（01 §4.4 冻结契约，POC as-built 同构）

01 §4.4 冻结 16B `Pte` 布局、PTE 常量与 `deviceLookup` 完整签名；POC `pocs/state_paging/include/si_state_paging/page_types.hpp:67-118` 为同一份 as-built 实现（`static_assert(sizeof(Pte)==16)`，`:87`）。产品化目标落点为 `memory/include/shallow_infra/memory/page_types.hpp` 与 `memory/src/page_types.cpp`（或并入 `device_page_table.cpp`，以 01 §8 阶段 1 评审为准）。

```cpp
// page_types.hpp:67-97（01 §4.2）
constexpr uint32_t kInvalidPage = 0xFFFFFFFFu;
constexpr uint32_t kPteValid=1u<<0, kPteDirty=1u<<1,
                   kPteLoading=1u<<2, kPtePinned=1u<<3;
struct alignas(16) Pte {
    uint32_t phys_page;
    uint32_t generation;  // setPte 时从 PageInfo.generation / deviceGenerationTable() 捕获的物理页代际
    uint32_t flags;
    uint32_t kind;        // PageKind，设备侧可校验跨 class 表
};
Pte makePte(uint32_t phys, uint32_t gen, uint32_t kind, uint32_t flags);
```

> 16B 中不设 `host_slot`：host 冷槽/lease 元数据保存在 `VramManager` lease 与 `VramPagePool` 的 `PageInfo`（01 §4.3，`vram_page_pool.hpp:39-48`），PTE 只携带设备侧寻址与代际字段，避免热表膨胀。

**设备侧 lookup（01 §4.4 冻结签名，纯设备、无 host、无同步；g++/hipcc 同源，无 HIP 头）**：

```cpp
// page_types.hpp:103-118
inline uint32_t deviceLookup(const Pte* table, uint32_t num_logical_pages,
                            uint32_t logical_page,
                            const uint32_t* page_generation, uint32_t num_phys_pages,
                            uint32_t expected_kind = 0, bool check_kind = false);
// 失败一律返回 kInvalidPage：table 为空 / logical 越界 / 无 kPteValid /
// kPteLoading 置位 / phys 越界 / check_kind 且 kind 不符 /
// page_generation[phys_page] != pte.generation（物理页复用后的 stale ABA）。
```

- **三代际分工（01 §4.4 明确结论，不得混为一谈）**：
  1. **物理页代际 `page_gen`**：`Pte.generation` 在 `setPte` 时由调用方从 `PageInfo.generation`/`VramPagePool::deviceGenerationTable()` 捕获；设备侧 `uint32[num_phys]` 是每页当前代际权威值，`deviceLookup` 比对二者，物理页回收复用（`resetPageForAlloc` 时 `generation+=1` 并 H2D 代际字，`vram_page_pool.cpp:142-156`）后旧 PTE 立即失效（`testStaleLookupAfterRecycle`，`test_state_paging.cpp:406-459`）。
  2. **表发布代际 `table_gen`**：`DevicePageTable::activeGeneration()` 等于已提交的 `publish_count_`（`device_page_table.hpp:68,92`；`device_page_table.cpp:152` 每次 `publishAsync` 递增），标识双缓冲版本，由 token 边界 `commitGeneration` 推进，供 host 控制面/统计与设备侧调试、未来表版本校验使用；**它不盖入 PTE**（PTE.generation 是页代际，可能在多次表发布间保持不变）。
  3. **lease 代际**：`VramManager` 的 `Lease.generation`（`vram_manager.cpp:362,405`；`commit_speculative` 亦递增，`:596`）是生产账本第三层，与页代际同源但不进 PTE，用于 host 三元校验、fence 回收与 UAF 审计。
- **表版本隔离与 ABA 防护的分工（01 §4.4 末段）**：表版本隔离由“active 指针 token 内冻结 + 双缓冲 commit fence”保证；ABA 由设备侧页代际数组保证（更强，且避免每 token 重写全部 PTE 去盖表 gen）。若未来评审要求简化形态，可在同头增加内联适配（传 `page_generation=nullptr`，仅做表/边界检查），但**不得删除页代际校验**；PTE 是否扩到 32B 对齐（增加页代际字/保留字）属 01 §10-Q2 评审项，默认仍为 16B。
- kernel 每次 token 启动由 host 传入 01 §4.5 的完整参数：`(const Pte* table, uint32_t num_logical_pages, const uint32_t* page_generation, uint32_t num_phys_pages, uint32_t expected_kind, uint32_t cap, uintptr_t pool_base)`，并一并传 `activeGeneration()` 供设备侧调试/未来版本校验；`pool_base = VramManager::pool_base(pool_index)`（`vram_manager.hpp:115-117`），物理地址 = `pool_base + phys_page*page_bytes`。token 计算期间参数冻结，kernel 不回读 host、不做表更新、不发起 host 调用。
- 现有 int32 `block_table` 内核 ABI（`gfx906_qsa_attention_abi.h:82,117`）在阶段 0/1 保留：host 可由 PTE 表派生一份 `int32 phys[]` 兼容视图供旧 kernel 与逐字节对拍使用；阶段 2 起 QSA/indexer kernel 切换到上述 PTE ABI，兼容视图与旧 ABI 随旧 host 路径在阶段 3 后清理（§8，01 §8 阶段 1/2）。

### 3.4 lease / refcount / generation 语义与页池边界

- **页池边界（01 §4.1 冻结结论）**：`VramPagePool` **不重新做物理分配、不替换 `VramManager`**；它是包在 `VramManager` FixedSlot/Arena 池之上的“页级策略视图 + 页元数据 + 页状态机”，**每页对应一个 `VramManager` lease**。唯一物理分配点仍是后端 `IMemoryBackend`（`backend.hpp:34-38`），engine 的 `PageManager`/`SessionManager` 是策略消费者（LRU、保护集、驱逐/预取决策，01 §4.1 职责表）。迁移期 `ICopyBackend`（`kv_page_store.hpp:49-99`）与 `IMemoryBackend` 两套接口并存，但**不得创建第二套 HIP event 池**：新页池直接用 `VramManager::backend()` 的同一后端，`ICopyBackend` 仅服务未迁移旧 `PageManager`，阶段 3 末收敛（01 §4.1 末段）。
- **物理页 lease**：每个物理页一个 VramManager FixedSlot lease（KV 现状 `page_manager.cpp:180-191`；indexer/GDN 迁移到新页池后同构）。lease 持有 `id/pool_index/slot_index/ptr/generation/purpose/owner/session_id/layer/state/dirty` 等（`memory/include/shallow_infra/memory/types.hpp:134-150`；`vram_manager.hpp:48-119`），数据面直接用 `lease.ptr`（`vram_manager.hpp:33-36` 注明控制面非线程安全、热路径用指针）。
- **refcount**：`VramManager` lease refcount 与 `VramPagePool` 页级 `PageInfo.refcount`（`vram_page_pool.hpp:39-48`）两层必须成对增减（01 §5.2）；普通映射 = 1，COW 共享期间原页与新页分别 retain（现状用 `cow_new_phys`/`cow_shadow_phys` 两个向量表达，`page_manager.hpp:119-120`、`page_manager_tentative.cpp:58-74`），页级化后共享页在最后一个 PTE 解绑前不得回收。
- **generation 口径（三代际，以 01 §4.4 为准）**：(a) **物理页代际 `page_gen`**：`Pte.generation` 承载，设备侧 `deviceGenerationTable()` 权威数组比对，负责设备侧 ABA（§3.3）；(b) **表发布代际 `table_gen`**：`DevicePageTable::activeGeneration()`（已提交 `publish_count_`），token 边界 commit 推进，供控制面/调试与未来版本校验，**不盖入 PTE**；(c) **lease 代际**：`VramManager` 的 `Lease.generation`（每次新租约单调递增，`commit_speculative` 也会 `generation++`，`vram_manager.cpp:596`），生产账本第三层，与页代际同源但不进 PTE。三者来源不同、互不替代，详见 01 §4.4/§5.2。
- **状态机（POC 八态 as-built，01 §4.2/§5.1）**：`PageState{Free, Reserved, Loading, Ready, InUse, Pinned, Spilling, Evicting, Count}`（`page_types.hpp:42-52`）：`Free → Reserved → Loading → Ready ⇄ InUse`，`Ready/InUse → Pinned → Ready`，`Ready → Spilling → Ready`（**显式 D2H 写回子态**，对应 `VramManager::ResidencyState::Spilling`，D2H 完成且 dirty 清除后回 Ready，`vram_page_pool.cpp:334-341`），`Ready → Evicting → Free`（`releaseAfter/retire` 绑定调用方拥有的 fence，fence ready 后 `poll()` 回收，`vram_page_pool.cpp:342-352`）。与 `memory::ResidencyState` 八态一一映射（`InUse↔Active`，01 §4.2 末）；VRAM 旧文 §8.2 的 `RETIRING` 对应 `Evicting`、`HOST_COLD` 对应 Spilling 完成后的 host 冷副本（host 槽位在 lease/`PageInfo` 中，不占 PTE）。`Loading/Spilling/Evicting` 不可被分配或覆盖，`InUse/Pinned`/session 保护集/tentative 保护集不可驱逐（§7-F1/F9）；唯一常规驱逐候选 = `Ready && refcount==0 && !pinned && !setSessionProtected && 无 in-flight event/fence`（`vram_page_pool.cpp:121-140` 的 `chooseVictim`；POC 测试 `testEvictionRules`，`test_state_paging.cpp:128`）。注意 POC `allocPage` 命中受害者后立即复用、脏页仅计 `evicted_dirty_drops`（cache-drop 语义，`vram_page_pool.cpp:168-178`）；**产品化必须补齐“脏页先 `beginSpill`→`poll` 清 dirty→`releaseAfter/retire`→`poll` reap 后才允许复用”的顺序**（01 §4.3 缺口 1，机制由 `testSpillLoadRoundtrip`/`testFenceRelease` 覆盖，策略编排归本文 §4.1/§6）。

---

### 3.5 NexusDB vram-engine 统一放置与单一权威（2026-12-28 更新；PR #6 整改后）

- 逻辑页/统一虚拟页表、HBM↔Host RAM↔NexusDB page store 三级 tier、UlaCache 式跨层关联/lease/generation/COW/savepoint/驱逐策略与配额均归 **NexusDB vram-engine（Rust，PR #78）**，唯一接口为 `include/nexusdb_vram_engine.h` 的 `si_vram_*` C ABI（本库 vendored 该头原样对齐）；本库不再定义/实现 `ITierStore`/`IPageBackingStore`/`ResidencyCatalog` 等 C++ 副本（原 `tier_store.hpp`/`page_backing_store.hpp`/`residency_catalog.hpp` 已删除）。
- `shallow-infra-memory` 收敛为 HBM/device adapter：`IMemoryBackend` + **纯物理** `VramPagePool`（无 PageKey/LRU/驱逐策略）+ `DevicePageTable`/`SegmentTable`（HBM active PTE/segment 双缓冲快照）+ 唯一 `MemoryInstance`/`VramManager` 物理账本 + 薄 `VramBackendAdapter`（实现 NexusDB 注入的 `si_vram_backend_ops_t`：allocate/deallocate/read_slot/write_slot/begin_copy/poll_fence）+ 纯 C ABI v0.1.0（`si_memory_*`/`si_page_pool_*`/`si_page_table_*`/`si_segment_*`）。旧 `VramManager` 仅 C++ 兼容保留，不是逻辑页权威，无 C ABI 包装。
- 本文的 `DevicePageTable` 定位为 **HBM active PTE 快照**（`phys_page + page_generation`，双缓冲 generation/fence 发布，表内存来自唯一 `VramManager` pool 0 lease）；逻辑页身份/生命周期/持久化元数据/对象类别（KV/GDN/indexer/MTP 统一归 `RuntimeState/PageTable`，`ObjectDesc`/`TierPlacement` 由 NexusDB `si_vram_object_desc_t`/`si_vram_tier_placement_t` 定义）以 vram-engine 的 catalog 为准。
- 第一阶段只打通 HBM↔host RAM 显存-内存路径（adapter 的 HBM slot 取 manager lease、HostRam slot 用 `host_alloc(pageable)`；大 RAM backing 禁止整块 `mlock`；小 pinned staging ring 默认 4 MiB < `ulimit -l`≈8 MiB，GTT 待验证），不做 NVMe 热路径/per-token 调度；第二阶段由 NexusDB vram-engine 接 NexusDB page store 冷页/小数据按需存档。
- 热路径禁止 per-token SQL/JSON/Vec/WAL fsync/`si_vram_*` 调用；层内只读 device 指针（`activeTable()+activeGeneration()`、`deviceBase()`/generation table）。详见 01 §3.6/§3.7 与 `09_MEMORY_CORE_ABI_V0.md`。

## 4. 三类状态的分层生命周期与置换策略

> 通用纪律（三类共用）：① 所有拷贝走 copy stream + event，D2H 前 `computeMarker`+`eventWaitCopy`、H2D 完成后 `eventWaitCompute`（现状范式 `page_manager.cpp:269-274,560-603,642-648`）；② 驱逐/回收只在 token/verify 边界批量 poll，不在层内 host 阻塞（消除 `qwen4_qsa.cpp:60` 的逐层 `waitCopies`）；③ CPU 只写 inactive 表与 FREE/LOADING 页，active 表在 token 计算期间冻结。

### 4.1 QSA KV 页生命周期（在现有 PageManager 上页级化）

| 事件 | 行为 | 证据/落点 |
|---|---|---|
| 创建 | `createTable(sid)`：分配 PTE 双缓冲（替代 int32 `bt_dev[2]`），全部 PTE `phys=-1,gen=0`，初始 H2D | `page_manager.cpp:84-107` |
| 增长 | `appendTokens` 按 `ceil((pos+1)/page_tokens)` 建逻辑页；新页 `allocPhysical`（可能触发 LRU 驱逐），PTE 写 phys+新 gen，标 `dirty` | `page_manager.cpp:365-393,311-360` |
| 写 | `gpu_qsa_kv_append` 经 active PTE 表把当前 token K/V 写入对应物理页；写前 MTP 事务内 `cowTouchPage` | `qwen4_qsa.cpp:57,204-219`；`page_manager_tentative.cpp:28-87` |
| 读 | attention 经同一 active 表查 K/V；稀疏 cells 引用 token 位置，查表失败置 `SI_QSA_ATTN_ERR_TABLE` 并设备侧计数 | `qwen4_qsa.cpp:222-246`；`gfx906_qsa_attention_abi.h:70-84` |
| 提交（token 边界） | 本 token 所有层 KV 写入队后，边界 `pollCopies` 收口 LOADING→READY，发布本 token 表 generation；不做逐层整表 H2D（仅 dirty 表发布一次/层，见 §6） | `page_manager.cpp:605-657` |
| 截断 | `truncate(sid,n)`：释放 `lp>=ceil(n/page_tokens)` 的物理页与 host 槽；**联动 indexer 失效**（§5-R2）；PTE 清空并递增表 gen | `page_manager.cpp:395-416` |
| 回滚（MTP） | tentative 内 COW 新页丢弃、影子原页恢复、PTE 表恢复快照并强制重新发布（修 §7-F5 的 stale 窗口） | `page_manager_tentative.cpp:112-159` |
| 驱逐 | LRU 选择 `Active && !LOADING && !PINNED && !tentative 全局保护 && 非 tail 保护` 页；D2H 到 `HostPageStore`（或容量 0 丢弃）；映射立即解绑、D2H 完成后入冷索引、fence 后 release lease | `page_manager.cpp:235-309,619-641` |
| 预取 | CPU 预取器按“下一 token 候选 cells 覆盖的页 + 尾页”调 `prefetchPlan`，H2D 到空闲物理页并写 inactive PTE；`MISS` 交 NexusDB 适配器（阶段后） | `page_manager.cpp:503-558` |
| 销毁 | `destroyTable`：回滚 COW→drain copy→释放全部页/冷槽/PTE 表/lease，校验 `sessionLeaseCount` 与池 `used=0` | `page_manager.cpp:128-175`；`session_state_alloc.cpp:503-515` |

**驱逐策略**：LRU 时钟（`lru_step`，`page_manager.hpp:259`、`page_manager.cpp:424-430`）+ `pin_tail_pages` 最新尾页保护（`page_manager.cpp:245-248`，运行时当前未开启，`engine_runtime.cpp:497-505`——页化后默认开启一个由 ModelSpec/预算推导的尾页页数，至少覆盖当前 token 与预取窗口，禁止硬编码）+ MTP tentative 全局保护（修 §7-F9）。**当前 token 正在写的尾页由“尾页 pin + 边界驱逐”双重保护，不允许在 token 计算中途驱逐**（现状靠 `allocPhysical` 内同步 drain，`page_manager.cpp:340-343`，目标改为边界规划，消除该 host wait）。

### 4.2 QSA indexer 子页生命周期（新增页级状态机）

**RawTail 子页（每 `(sid,attn_layer)` 固定 1 页，`RawTail` kind）**

- 创建/增长：session 分配时从 `w4_idxraw_L<layer>` 取 1 页并 zero（替代 `session_state_alloc.cpp:44-56` 的大槽 raw 段）。
- 写：每 token 的 `idx_k` 投影追加到在途块；满 `ratio` 个 cell 时由 append_pool 内核池化出一个 pooled key 并清空/回绕 raw 块（`gpu_qsa_indexer.hpp:33-48`；ABI `gfx906_qsa_indexer_abi.h:42-46`）。
- 读：indexer 打分/选择内核读取当前 raw 块与 pooled 块（`qwen4_qsa.cpp:139-170`）。
- 提交：池化发生即把新 pooled key 写入对应 `PoolBlock` 页（写回原子单元=一个 pool key；块页未满时为页内追加，由内核维护 `pools_written` 设备计数，取代从不更新的 host 字段，§2.2）。
- 截断/回滚：截断到 token `n` 时，丢弃 `floor(n/ratio)` 之后的 pooled keys，raw tail 重置为 `n % ratio` 个 cell（数据来自被保留的最后一个 KV 页或设备侧重放，§5-R2）；MTP 回滚丢弃事务内新增 pool key 与 raw 追加（COW 或整页影子，§4.4）。
- 驱逐：**活跃 session 的 RawTail 永不驱逐**（它是未满块的唯一副本，§5-R5）；非活跃 session 随会话挂起整体 D2H 到 host，resume 时 H2D。
- 销毁：随 session 释放。

**PoolBlock 子页（每 `(sid,attn_layer)` 若干页，`PoolBlock` kind）**

- 创建：首个 pool key 产生时按 `pool_keys_per_page` 分配页；页内顺序对应全局 pool index（与今天 `pools[cap_pools][idx_dim]` 连续布局一致，`session_state.hpp:143`）。
- 写：页内追加；页满分配下一页，PTE 绑定逻辑 pool-block 序号。
- 读：select 内核按“全局 pool index → `deviceLookup`（01 §4.4 完整实参）→ 物理页 + 页内偏移”间接访问（**需要 kernel ABI 改造**，现状直接传连续 `pools` 指针，`gpu_qsa_indexer.hpp:143,166-167`）；阶段 2 可先采用“页内连续 + 块表 gather 描述符”的最小改造，避免逐 key 查表开销（每 block 一次基址解析，页内仍连续）。
- 驱逐：仅对**非活跃 session** 或活跃长上下文的**冷 pool block**（已被选择器长期不命中且不在当前候选集）开放；策略为 LRU + 选择频率（设备侧可累计每 block 命中计数，token 边界批量读取），并设滞回阈值防抖动（§7-F6）。
- 预取：与 KV 页联动——选择器输出候选 pool/cell 后，CPU 预取器按 §5 的映射预取其覆盖的 KV 页与缺失 pool block；候选 block 必须在 attention 前就绪（或走 §5-R1 的驻留约束）。
- 截断/回滚/销毁：同 RawTail；截断释放尾部 pool 页并回收 host 槽。

**活跃长上下文常驻原则（继承 VRAM 旧文 §8.6）**：默认策略下，**活跃 session 的全部 indexer 页（raw + 已增长 pool blocks）常驻 HBM**；页级驱逐只对 (a) 非活跃 session，或 (b) 显存压力下经过显式预算/开关允许的冷 pool block 启用，且必须通过 §7-F6 的抖动门限。`spillColdIndexers(active_ids)`（`session_state_alloc.cpp:458-491`）保留为“非活跃 session 整组换出”的批量实现，内部改为逐页 D2H + 页表解绑，不再是整 lease 一个大拷贝。

### 4.3 GDN state 块生命周期（session 级块页，活跃常驻）

| 事件 | 行为 | 证据 |
|---|---|---|
| 创建 | 每 `(sid,recurrent_layer)` 从 `w4_gdn_L<layer>` 取 1 个合并块页（几何不变），zero 初始化 | `session_state_alloc.cpp:59-71,116-119` |
| 写/读 | 每个 token 由 `gpu_gdn_step_f32` 原地读改写 state+conv；**活跃 session 块页固定在 active 表，不参与逐 token 置换** | `qwen4_gdn.cpp:83-90` |
| 换出（冷边界） | session 挂起/抢占且非活跃：`(sid,layer)` 块页 D2H（copy marker 排序）→ 解绑 PTE → fence 后 release lease；可逐层异步、批量 poll，取代 `spillSessionState` 整会话同步等待 | 现状 `session_state_alloc.cpp:265-300,329-344` |
| 换入 | resume 时 acquire 空闲块页 → H2D → `eventWaitCompute` 建序 → 发布 active PTE gen；冷恢复可与其他层/会话重叠，不阻塞当前活跃 token | 现状 `:302-327,393-407` |
| 截断/回滚 | GDN 是递归状态，**不存在 token 级截断语义**（截断上下文不等价于回滚 GDN 矩阵）；MTP 回滚只能靠 verify 前页级快照/COW 恢复（§4.4、§6），禁止用 host mirror 逐层上传 | `qwen4_gdn.cpp:134-146`（死代码） |
| 销毁 | `copySync` drain 后释放全部块页 lease，校验零遗留 | `session_state_alloc.cpp:166-189` |

**策略要点**：GDN 页大小与上下文长度无关（§3.2），长上下文不增长，因此 GDN 分页的收益是**多 session 抢占/冷会话换出**，不是长上下文容量；预算与调度按 `max_sessions × 每会话 GDN 字节` 计算（`vram_plan_builder.cpp:147-151` 的 `gdn_slots`，默认=max_sessions，`vram_plan_builder.hpp:36-38`）。单活跃会话目标形态下 GDN 不发生换出。

### 4.4 MTP tentative 保护（res_hist / h_next 与页级 COW）

- 现状：`SessionManager::beginTentative` 对所有 PM 开 KV COW（`session_state_tentative.cpp:71-73`），并对 indexer/GDN/PLE/MTP 全部 buffer 做整份 D2D 影子（`:28-40`）；`MtpDraftState` 另有 `idx_lease`/`state_lease` 两 lease 与 `res_hist` ring（`session_state.hpp:183-217`）。
- 目标：① KV 走 `PageManager` 页级 COW（`page_manager_tentative.cpp:28-87`，已具备）；② indexer raw/pool 与 GDN 块的 tentative 保护改为**只复制事务内被触碰的页**（页级 shadow 或 PTE COW，复用 01 的 speculative generation），替代整 buffer 影子（`session_state_tentative.cpp:75-100`）；③ `h_next_dev` 与 `res_hist_dev` ring 属于 MTP state 页（`w4_mtp_state`），事务期间 pin，回滚丢弃 tentative 页、commit 递增 gen；④ 事务期间被触碰 session 的**所有 kind 页**加入全局 tentative 保护集（修 §7-F9 的跨 session 保护漏洞）；⑤ 回滚后必须重新发布受影响表的 active generation 并使旧 PTE 失效（§7-F5）。

### 4.5 普通 decode token 时序（双缓冲 + 边界切换）

```text
compute stream(GPU)        copy stream(DMA)       predictor 线程       协调线程(token 边界, 单 owner)
────────────────────      ───────────────        ──────────────       ─────────────────────────────
token t 读 active 表 A(G_t)
  deviceLookup(A,num_logical,logical,page_gen[],
               num_phys,expected_kind,check_kind)  （此前已 arm wait E_pubA）
  active 指针/页代际数组在 t 计算期间冻结
                           D2H 脏页 E_d2h         预测 t+1 页集合      poll(): 推进 E_load/E_spill/E_d2h、
                           H2D 预取 E_load        只投不可变           reap fence-ready 页
                                                  TableUpdate delta    合并 delta 到 inactive shadow B
                           驱逐 victim：                               beginUpdate(B)→setPte/clearPte(...)
                           marker→D2H→冷槽                            publishAsync(B)=E_pubB, table_gen=G_{t+1}
                                                                       （只 H2D 到 inactive B，不切 active）
  记录 compute marker F_t ───────────────────────────────────────────► commitGeneration(F_t)：
                                                                       E_pubB 与 F_t 均 ready 后 active=B
  wait E_pubB（compute stream 流内 eventWaitCompute，非 host sync）     activeGeneration=G_{t+1}
token t+1 读 B(G_{t+1})；旧 A 成为 inactive，其 upload event 已被 compute 消费，可作下一发布目标
```

要点（与 01 §5.3/§5.4 一致）：

1. **表切换只发生在 token 边界**；token 计算期间 active 表指针、`activeGeneration()` 与页代际数组冻结；`publishAsync` 只 H2D 到 inactive 设备缓冲并置 `pending_commit_`，**不立即切 active**（修正现状 `page_manager.cpp:460` 的“发布即切”）；`commitGeneration(compute_fence)` 在 upload event 与上一代 compute fence 均 ready 后才交换 `active_/staging_` 与 `active_generation_`（`device_page_table.cpp:160-195`）。
2. **predictor 线程不直接碰表/shadow**：只生成不可变 `TableUpdate`（`(session,layer,kind,logical,phys,flags)` 增删集合 + 目标 epoch）投入有界队列；协调线程（`VramManager`/`VramPagePool`/`DevicePageTable` 单 owner 串行，`vram_manager.hpp:33-36`）在 token 边界串行 poll→合并 delta→`beginUpdate/setPte/publishAsync`→下一界限 `commitGeneration`，结构上消除“predictor 写 inactive vs commit”竞态；队列满丢最低优先级更新并计 `update_queue_dropped`（01 §5.4），不阻塞 compute。
3. **busy/失败不撕裂（as-built 拒绝计数，`device_page_table.hpp:40-49`）**：`beginUpdate` 时 staging 仍 in-flight 计 `rejected_update_inflight`、存在 pending commit 计 `rejected_update_pending_commit`；`publishAsync` 校验 updating/in-flight/pending，失败直接返回 false（不产生半更新草稿，无独立 `abort` 方法）；`commitGeneration` 时 upload event 未 ready 计 `rejected_commit_not_ready`、compute fence 未 ready 计 `rejected_commit_fence_pending`、无 pending 计 `rejected_commit_no_pending`，**保留旧 active `(A,G_t)` 并在下一边界重试，不做层内 host sync**（替代现状 `page_manager.cpp:451-455` 的发布期 `eventSync`）；缺页/陈旧由设备错误字 fail-closed（本文 §7-F8/F10，01 §7 F3/F11/F12/F14）。
4. CPU 对 inactive 表的写入经 copy event 与下一次边界 fence 建序，GPU 不会读到半更新表；普通 decode 的 host 可见收口仅限 token 边界 logits/ids 与 `event_query` 轮询（§6.2）。

---

## 5. KV ↔ Indexer 页级联动

### 5.1 对应关系（生命周期单位）

- 一个 KV 逻辑页覆盖 token 区间 `[lp*page_tokens, (lp+1)*page_tokens)`；indexer 中每个 pooled key 对应 `compress_ratio` 个 cell/token（`gpu_qsa_indexer_abi.h:42-46`）。
- 因此一个 KV 页区间对应 `ceil(page_tokens/ratio)` 个 pooled key（§3.2 `pool_keys_per_page`），区间映射：

```text
pool_index ∈ [ floor(lp*page_tokens / ratio),
               ceil((lp+1)*page_tokens / ratio) )
raw tail 持有最后一个未凑满 ratio 的 cell 块
```

- 联动单位 = “KV 页 + 其区间内 pooled key 页 + 共享该区间的 raw tail 尾部”；三者共享 session/layer 与 token 区间，驱逐/截断/回滚/COW 必须按 §5.2 规则成组决策。

### 5.2 联动规则表

| 编号 | 触发 | KV 页动作 | Indexer 动作 | 理由 / 检测 |
|---|---|---|---|---|
| R1 | 纯 KV 驱逐（KV 页 D2H/丢弃），其 pooled keys 仍驻留 | 解绑 PTE、入冷槽 | **默认保留** pooled keys（它们是 KV 的派生摘要，仍可用于打分）；但选择器产出的 cells 若落在已驱逐 KV 页，attention 前必须保证该 KV 页已预取就绪，否则不得把该 cell 集交给 attention | 稀疏选择与 KV 驻留解耦会产生 `SI_QSA_ATTN_ERR_TABLE`（`gfx906_qsa_attention_abi.h:70-84`）；检测：attention 前设备侧“候选 cell→KV 页”驻留位图校验，缺页计数 `kv_candidate_miss`；回退：边界异步预取（不阻塞当前 token 的前提是预取提前一 token，未命中则该 token 走“仅驻留页 cell”的设备侧收敛选择，禁止 CPU 逐层补救，语义降级需 06 定义） |
| R2 | session `truncate(n)`（`page_manager.cpp:395-416`） | 回收 `lp>=ceil(n/page_tokens)` 页 | 同步失效 `pool_index>=floor(n/ratio)` 的 pool 页；raw tail 重置为 `n%ratio`；设备 `pools_written`/计数回退到截断点；表 gen 递增 | 现状 truncate 不通知 indexer（差距 4）；检测：截断后首个 token 的 pool 数与 `(pos+1)/ratio` 一致（对照 `qwen4_qsa.cpp:292-294` 的几何推算）；单测 `test_truncate_indexer_invalidation` |
| R3 | MTP COW tentative（`page_manager_tentative.cpp:28-87`） | 写前 COW KV 尾页 | 事务内新增/改写的 pool key 与 raw 块同样标记 tentative（页 COW 或整页影子）；commit 保留并 gen++，rollback 丢弃并恢复原 PTE | 现状 indexer 靠整 buffer 影子（`session_state_tentative.cpp:28-40`），页化后必须与 KV 同事务，避免“KV 回滚而 pool key 保留”的错配；检测：rollback 后 KV 页与 pool 页 gen/内容双双恢复，`cow_pages` 与 indexer tentative 页计数一致 |
| R4 | PoolBlock 驱逐（indexer 冷页换出），KV 源页仍驻留 | 不受影响 | 驱逐前记录可重建元数据（pool index 区间、源 KV 页区间、norm/rope 版本）；需要时由设备侧重放池化 kernel 从源 KV 页重建（池化是确定性 mean+RMSNorm+RoPE，`gfx906_qsa_indexer_abi.h:45-46`），或从 host 冷副本 H2D | 优先“保留驻留”（活跃 session 原则，§4.2）；重建 kernel 未就绪前只允许非活跃 session 换出；检测：`pool_rebuilds`、重建前后 key 逐字节/容差比对（CPU mock 单测） |
| R5 | RawTail 半块（`raw_cells_written < ratio`） | 与最新 KV 尾页同命运 | **禁止独立驱逐/丢弃**；活跃 session pin，非活跃 session 随会话 D2H；截断时按保留 token 数重建 | 未满块无法由 pooled keys 反推（池化仅在满块时发生）；检测：驱逐器对 RawTail 页一律返回 skip 并计数 `raw_tail_evict_denied` |
| R6 | session 销毁（`page_manager.cpp:128-165`、`session_state_alloc.cpp:166-211`） | 释放全部 KV 页与冷槽 | 释放 raw/pool 页、GDN 块页、MTP 两 lease 与 host backing | 检测：`sessionLeaseCount==0`、PM `freePhysicalPages()==active_pool_pages`、host 冷槽 used=0、`events_live` 不增长（§9） |
| R7 | KV 页与 PoolBlock 同时被 LRU 选中（显存紧急） | 优先保 KV 尾页与候选页；冷 KV 可先 D2H | 冷 PoolBlock 可先于对应 KV 驱逐（派生数据可重建，R4）；但同一 token 候选区间内二者都受保护 | 检测：驱逐优先级审计日志；紧急回收计数 `emergency_reclaims` |

### 5.3 不变量（Invariants）

- **I1（引用完整性）**：indexer cells 引用的每个 token `t`，其 KV 页在 attention kernel 启动时必须 `READY`，且 `deviceLookup` 校验通过（PTE 有效、非 LOADING、`page_generation[phys]==pte.generation`、kind 相符），表为 token 内冻结的 active 双缓冲版本；或该 cell 属于设备侧专用驻留兜底缓存（阶段后评估）。不满足时 kernel fail-closed 置错误码，**不得读未映射物理页**（`deviceLookup` 返回 `kInvalidPage`）。
- **I2（派生一致性）**：每个驻留 pooled key `p` 对应一个已提交（非 tentative 回滚）的完整 `ratio`-cell 块，且其源 KV 区间在 KV 页表中可追溯（驻留或在 host 冷层有副本）。
- **I3（raw 唯一性）**：RawTail 只含最后一个 pool 边界之后的 cell，行数 `< ratio`，且全局每 `(sid,layer)` 至多一页。
- **I4（代际一致）**：kernel 消费的表是 token 内冻结的 active 双缓冲版本（`activeGeneration()` 由 host 在边界 commit 推进，仅供控制面/调试）；`deviceLookup` 校验 `Pte.generation == page_generation[phys_page]`（物理页代际一致，ABA 防护），表版本隔离由 active 指针冻结 + commit fence 保证；stale/unmapped 命中只计数与报错，不静默用旧物理页。
- **I5（回收安全）**：任何处于 `LOADING/Retiring/IN_USE/PINNED/tentative` 的页不得被分配或覆盖；D2H/H2D/D2D event 完成并经 compute 流 wait 后才允许复用（`page_manager.cpp:619-654` 范式）。
- **I6（冷层权威）**：KV host 冷槽与 indexer/GDN host backing 是“缓存/冷会话权威副本”；显存页可被驱逐，但 host 副本在 D2H 完成前不得被标记有效（现状冷索引在 copy 完成后插入，`page_manager.cpp:291-298,619-622`，保持）。

---

## 6. 设备侧 lookup 与数据面改造

### 6.1 表指针/代际下发

- host 侧在每个 token 边界（或首次 enqueue）为每个 `(sid,layer,kind)` 解析当前 active 表的 `activeTable()` 设备指针与 `activeGeneration()`，连同页代际数组随 kernel args 下发；同一 token 内表指针、代际与页代际数组冻结。kernel 标准参数以 01 §4.5 为准：`(const Pte* table, uint32_t num_logical_pages, const uint32_t* page_generation, uint32_t num_phys_pages, uint32_t expected_kind, uint32_t cap, uintptr_t pool_base)`，并一并传 `activeGeneration()`（设备侧调试/未来版本校验）与设备错误字指针。
- 表发布由“每层整表 H2D + 立即切换”（`page_manager.cpp:445-464`，调用点 `qwen4_qsa.cpp:62`）改为 01 §4.4 的 as-built 双缓冲状态机：`beginUpdate()` 把 active host shadow 快照到 staging → `setPte()/clearPte()` 只写 inactive shadow → `publishAsync(&ev)`（copy stream H2D inactive 设备缓冲、`publish_count_++`、置 `pending_commit_`，**不切 active**）→ token 边界 upload event 与 compute fence 均 ready 后 `commitGeneration(fence)` 交换 `active_/staging_` 与 `active_generation_`；`poll()` 非阻塞回收两块缓冲的 upload event。过渡阶段保留整表 H2D 但把调用从 QSA 层尾移到 token 边界，消除层内 host wait（`qwen4_qsa.cpp:60-64`）。方法签名与行号以 `pocs/state_paging/include/si_state_paging/device_page_table.hpp:51-95` 为准（产品化原样迁入 `memory/include/shallow_infra/memory/device_page_table.hpp`，01 §8 阶段 1）。
- kernel 内地址解析：KV append/attention 从 `const int32_t* block_table` 升级为 §3.3 的 PTE 组合参数（兼容 ABI 见 §3.3 末）；indexer select 增加 pool-block 表间接（§4.2）；GDN kernel 直接拿已解析的块页设备指针（每 `(sid,layer)` 一个，等价今天的 `gdnStateDev`，`qwen4_gdn.cpp:39-42`，页表化后由 `deviceLookup` 解析 `pool_base+phys*page_bytes` 得到，kernel 本身不做查表——GDN 单块无需间接开销）。

### 6.2 删除 host mirror 的具体路径

1. **QSA K/V mirror**：删除 `st.k_cache/v_cache` 的 resize 与 reqs[2]/[3] 下载（`qwen4_qsa.cpp:266-267,273-276`）；当前 token K/V 已由 `gpu_qsa_kv_append` 写入 paged pool（`:218`），`qd.k/qd.v` 仅作为 append 输入，不再 D2H。旧 CPU 参考路径 `qsa_forward`（`:299-424`）与 MTP host 路径（`qwen4_mtp.cpp:204-208`）保留在 legacy 编译分支/调试开关后，不作为性能验收路径（00 P6）。
2. **QSA err/stats**：`qd.err` 与 `qd.stats` 已在设备侧（`qwen4_qsa.cpp:31-32`）；删除每层 zero+下载（`:123,271-272,283-285`），改为 session/设备级累计计数器（按层、按 kind 分槽），token 边界随 logits 一次 D2H 读取并聚合到现有 stats JSON（口径升级，不丢计数，00 P5）。
3. **GDN state/conv mirror**：删除 reqs[0]/[1]（`qwen4_gdn.cpp:114-115`）与每层 `downloadSync`（`:124`）中的 state/conv 项；`out` 下载在 03 设备激活链完成前保留（归类 `GPU_SYNC_CHAIN_BOUNDARY`，不得计入本文件的“页化收益”冒充）。MTP 回滚不再使用 `sync_gdn_device_from_host`（`qwen4_gdn.cpp:134-146`，当前零调用），改为 §4.4 的页级 D2D 快照/COW：verify 前对将触碰的 GDN 块页建影子（copy stream marker 排序），rollback 经页表指回影子并在 fence 后回收 tentative 页，全程无每层 D2H。
4. **token 边界**：常规 decode 仅 logits（或未来 GPU sampling 的 token id）回传（`qwen4_forward.cpp:162-167`）；`res` wide residual 下载（`:164`）服务 MTP `trunk_res_hist`，随 03/MTP 设备 ring 消除，本文件只负责 GDN/indexer 镜像归零。
5. **stats 口径**：设备侧新增 `pte_stale_hits`、`pte_unmapped_hits`、`kv_candidate_miss`、`indexer_block_evict/load/rebuild`、`gdn_block_evict/load`、`raw_tail_evict_denied`、`cow_pages`、`table_publish`；host 侧复用并扩展 `PageManager::Stats`（`page_manager.hpp:227-245`：`h2d_bytes/d2h_bytes/evictions_*/prefetch_*/block_table_uploads/alloc_failures`）与 `SessionManager::sessionLeaseCount`（`session_state_alloc.cpp:503-515`）。所有计数在 token 边界读取，禁止热路径 host 读。

### 6.3 流与事件

- 复用 `ICopyBackend` 的 copy/compute 流与 event 池（`kv_page_store.hpp:49-99`）和 `GpuSyncPipeline` 的 reason 分类（`gpu_sync_pipeline.hpp:28-84`）；页拷贝归 `GPU_SYNC_COPY`（reason 7），token 边界归 `GPU_SYNC_TOKEN_BOUNDARY`（reason 2），不得新增 per-layer `CHAIN_BOUNDARY`。
- event 一律从池获取并确定性归还（W7-03 修复口径，`docs/SYNC_PIPELINE_DESIGN_20261228.md` §4.3）；页 event 挂在 `PhysPage.event`/lease ticket（`page_manager.hpp:260`、`page_manager.cpp:617-640`），reap 后释放，禁止新建不释放。

---

## 7. 失败模式、检测与回退

| # | 失败模式 | 后果 | 检测（设备/host 计数与断言） | 回退策略 |
|---|---|---|---|---|
| F1 | **页驱逐时 GPU 仍在写该 KV 页（UAF）**：驱逐与在途 kernel 竞争，D2H 读到半写数据或页被复用 | 静默 KV 损坏/非法访存 | 驱逐前 `computeMarker`+copy 流 wait（现有范式 `page_manager.cpp:269-274`）；新增 `evict_while_in_use` 断言：被逐页 `refcount>0` 或存在未完成 consumer marker 时拒绝；`Retiring` 页 fence 未就绪不得回 free list（`page_manager.cpp:216-233,619-641`） | 拒绝驱逐并保留页；边界 `pollCopies` 后重试；紧急时只驱逐 `READY && refcount=0` 页，不足则 `alloc_failures` 计数并走预取/扩容，绝不强收 |
| F2 | **GDN 块页换出与活跃更新竞态** | state/conv 被覆盖，递归状态不可逆损坏 | 活跃 session 的 GDN PTE 置 `PINNED/IN_USE`，驱逐器跳过并计数 `gdn_active_evict_denied`；换出仅在 session 非活跃且 token 边界发起；D2H event 完成前 lease 不 release（`session_state_alloc.cpp:276-295` 范式） | 拒绝换出；session 标记挂起后在边界统一 drain 再换；resume H2D 完成并 `eventWaitCompute` 后才允许 kernel 访问 |
| F3 | **indexer 引用已驱逐的 pooled key / KV 页** | 选择器读到无效池块，cells 越界或 attention `TABLE` 错误 | `deviceLookup` 返回 `kInvalidPage` 时累加 `pte_stale_hits/unmapped` 并置设备 err（对齐 `SI_QSA_ATTN_ERR_TABLE`，`gfx906_qsa_attention_abi.h:70-84`）；候选 cells 与驻留页位图在 attention 前校验 `kv_candidate_miss` | 未命中 pool block：优先设备侧从源 KV 重建（R4）；未命中 KV：使用已驻留页收敛的 cells 或边界异步预取，禁止 CPU per-layer 补救（Brief §1.3）；连续错误 fail-fast 报 token 边界 |
| F4 | **RawTail 半块（`<ratio`）被驱逐** | 未满池化块永久丢失，后续 pool key 错误 | 驱逐器对 RawTail 子页硬拒绝并计 `raw_tail_evict_denied`（§5-R5）；单测构造 `raw_cells_written=ratio-1` 尝试驱逐 | 保留驻留；非活跃 session 走整会话 D2H（含 raw 字节），resume 原样恢复 |
| F5 | **COW rollback 后页表指向重复/错误页（stale 设备表窗口）** | 回滚后设备表仍指向 COW 新页，或两逻辑页指向同一物理页 | rollback 后强制 `bt_dirty` 并在下次 kernel 前重新发布（现状仅置 `bt_dirty=true`，`page_manager_tentative.cpp:155`，但设备双缓冲可能仍是旧表）；校验 PTE 中 `cow_new_phys` 全部回收、`cow_shadow_phys` 全部恢复（`:120-150`）；`pte_gen` 与表 gen 比对 | 发布前 host 侧逐 PTE 校验快照一致性；失败则 `waitCopies` 后重建整张表并重新 H2D；rollback 事务标记失败、session 进入错误态，不继续 decode |
| F6 | **长上下文 indexer 冷页反复换入（PCIe 抖动）** | 每 token 多次 H2D/D2H，TPS 崩塌、延迟尖峰 | 滑动窗口统计 `pool_block_loads/evictions` 比、`d2h/h2d_bytes_per_token`、`pcie_thrash`（load 次数/evict 次数 > 阈值且单页驻留时间 < N token）；对比活跃 indexer 常驻策略的 baseline | 滞回策略：热 block 淘汰阈值 + 预取命中窗；触发抖动门限后冻结该 session 的 pool block 驱逐（保留到显存压力解除），冷数据只在 session 挂起时整组换出；必要时缩小候选窗口而非搬页（策略需 06 给阈值） |
| F7 | **session 销毁遗留 lease / host 槽 / event** | 显存与 event 池泄漏，长跑 OOM | 销毁后断言 `sessionLeaseCount==0`（`session_state_alloc.cpp:503-515`）、PM 物理页全 free（`page_manager.cpp:143-153`）、host 冷槽 used=0（`:156-163`）、event 池 `events_live` 回到基线斜率≈0（W5 基线 `events_live=323`，Brief §2） | 销毁路径先 `copySync` drain（`session_state_alloc.cpp:170`）再 release；发现遗留时日志列出 lease id/owner，按 fence 强制 reap 并使进程 fail 测试，不静默泄漏 |
| F8 | **stale PTE generation / 旧表被 kernel 读取** | 读到已复用物理页的新内容（ABA） | 物理页复用后 `deviceGenerationTable()` 对应代际递增，`deviceLookup` 比对 `Pte.generation` 与 `page_generation[phys]`，不一致返回 `kInvalidPage` 并计 `lookup_stale`（`testStaleLookupAfterRecycle`，`test_state_paging.cpp:406`）；表版本侧 `activeGeneration()` 单调递增、active 指针 token 内冻结，双缓冲发布前检查旧缓冲 upload event（`page_manager.cpp:451-455` 现状 host 等待，阶段 0 改 fence 非阻塞 + `rejected_*` 计数） | 丢弃该次 kernel 输出、在 token 边界重新发布表并重算当前 token（调试期）；生产路径 fail-closed 报错，不允许用旧表继续 |
| F9 | **tentative 期间驱逐保护失效（跨 session）** | 其他 session 在 A 的 MTP 事务中驱逐 A 的 COW/影子页，回滚数据丢失 | **现状缺陷**：`evictVictim(protected_session)` 只跳过“请求分配的那个 session”的 tentative 页（`page_manager.cpp:235-243`，调用 `:326` 传当前 session）；B 分配时可驱逐 A 的 tentative 活跃页（COW 原页因 `owner=-2` 被状态过滤保护，`page_manager_tentative.cpp:67-70`，但 A 事务内**新分配的普通页**仍可能被 B 驱逐）。修复：驱逐扫描跳过 `tentative_sessions_` 中**任意** session 的页，并加全局保护集单测（双 session 并发 tentative） | 命中保护则跳过该 victim；无 victim 时按 F1 拒绝/扩容；事务结束（commit/rollback）后解除保护 |
| F10 | **H2D 预取未完成即被 compute 读取** | 读到未初始化页（零值/脏数据） | 现状在 copy 发出时 `eventWaitCompute` 并在 poll 完成时再次 arm（`page_manager.cpp:563-566,642-648`）；阶段 2 页表化后要求“PTE 进入 active 表”必须在 H2D event ready 之后（inactive 表可先填 phys，active 发布以 fence 为条件） | compute 流 wait 拷贝 event；超时/失败置页 `LOADING` 并取消发布，回退 MISS/丢弃该预取 |
| F11 | **indexer kernel 仍假设连续 pools（页表改造遗漏）** | 池块页物理不连续时打分越界/错误 | 静态扫描 kernel 调用点确认无裸 `pools[p]` 全局寻址（`gpu_qsa_indexer.hpp:143,166-167`）；CPU mock 用非连续物理页（shuffle 分配）做对拍 | 未改造的 kernel 路径强制 indexer 整会话常驻（不启用 pool 分页），功能开关默认关闭直到 ABI 改造完成 |

> **与 01 §7 F1–F18 的关系**：01 §7 是统一失败模式清单（F1 UAF、F2 stale ABA、F3 torn publish、F4 event 泄漏、F5 碎片/耗尽、F6 驱逐风暴、F7 pin/保护泄漏、F8 COW 残留脏页、F9 跨 session/layer/kind 串页、F10 逻辑页越界、F11 publish/commit 竞态、F12 predictor 写 inactive 冲突、F13 D2H 未完成即复用、F14 event error 被 fail-open、F15 页池与 VramManager 账本漂移、F16 KV 驱逐后 indexer 别名悬空、F17 多插件各持 VramManager、F18 Clevis 热路径仍走 bincode）。本表 F1–F11 是状态分页落地视角的细化，编号独立、不与 01 对齐；语义对应例如：本文 F1/F2↔01 F1/F13，F3/F11↔F16，F5↔F8/F3，F6↔F6，F7↔F4/F7，F8↔F2，F9↔F9，F10↔F13；多实例与 bincode 两项（01 F17/F18）在本文 §10 落地。验收以两表并集为准。

---

## 8. 分阶段迁移步骤

> 每阶段独立 worktree/分支与开关，默认路径在门禁通过前保持旧行为；每阶段都跑 §9 回归。GPU 测试 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；不启动 llama-server 并核验 :8080 空闲；不读/不改 `docs/SSH.md`；单文件软 600–800、硬 900 行（`page_manager.cpp` 已 705 行，新增逻辑优先拆 `page_table_*`/`state_paging_*` 新文件）。

> **与 01 §8 阶段编号的对应（避免两套计划）**：01 阶段 0 = POC 隔离验证（不接线，**已由 `pocs/state_paging/` 11 组 191 checks 完成**，§9.1/§10.4）；本文阶段 0 = 01 阶段 1（PTE+页代际双缓冲表替换 int32 表，开关 `SI_PTE_TABLE=0`）；本文阶段 1+2 = 01 阶段 2（KV 与 Indexer 页池化、去 KV 层内同步，总开关 `SI_STATE_PAGEPOOL=0`，可再分 `SI_KV_PAGEPOOL`/`SI_INDEXER_PAGEPOOL`）；本文阶段 3 = 01 阶段 3（GDN 页池化 + 按 session 换入换出、去 GDN mirror，`SI_GDN_PAGING=0`，PLE/MTP 为独立开关、具体环境变量名 01 未冻结，本文暂记 `SI_PLE_PAGING`/`SI_MTP_PAGING` 供评审）；**01 阶段 4 = 复用/ABI 与冷层（跨线）**：`shallow-infra-memory` 共享库 + 纯 C ABI（01 §4.6.1）、单实例注入与加载期自检（§4.6.2）、Clevis 函数表直连（§4.6.3）、NexusDB/磁盘 MISS 冷层（§3.3）、硬件 VMM 探测（§10-Q1）。本文 §10 的长期 ABI 诉求落在 01 阶段 4；阶段 0–3 不改现有打包/加载形态（见 §10 门禁边界）。阶段 1 内“删 K/V mirror”按 01 §8 阶段 1→2 的顺序执行：先保留 mirror 作为逐字节对拍基准、PTE 路径双写对拍，再在 KV 页池化 PR 中删除 mirror（01 §8 阶段 1 明确 K/V host mirror 阶段 2 才删）。

### 阶段 0：PTE/generation 升级与基线固化（行为零变化；对应 01 阶段 1）

- 改动：
  1. 以 01 §4 为准引入 16B `Pte`/`DevicePageTable`/`deviceLookup`（产品化落点 `memory/include/shallow_infra/memory/page_types.hpp`、`device_page_table.hpp` 与 `memory/src/device_page_table.cpp`，01 §8 阶段 1；若 memory 包先落地则直接依赖，否则在 `engine/` 下先放消费侧薄封装，01 合入后替换）。
  2. `PageTable` 的 `int32_t phys[]`/`bt_host`/`bt_dev[2]` 三份映射合并为唯一 PTE host shadow + 双缓冲设备表；保留 `blockTableDevice()` 的 int32 兼容视图（由 PTE.phys 派生），kernel ABI 不变（`qwen4_qsa.cpp:65` 不改）。
  3. `flushBlockTableAsync` 拆为 as-built 两阶段发布 `beginUpdate/setPte/publishAsync/commitGeneration`（01 §4.4），消除 `page_manager.cpp:451-455` 的发布期 `eventSync` 阻塞与 `:460` 的立即切换；补齐 `PageTableStats` 拒绝计数（`rejected_update_inflight/rejected_update_pending_commit/rejected_commit_not_ready/rejected_commit_fence_pending/rejected_commit_no_pending`，`device_page_table.hpp:40-49`）与 `lookup_stale/unmapped` 设备错误计数（只观测不拦截）。
  4. `vram_plan_builder.cpp:193-204` control Arena 估算按 16B/PTE 重算；`w4_control` 容量回归校验。
  5. 补 F9 跨 session tentative 保护修复（独立 bugfix 提交，可先于页化合入；现状缺陷见 §7-F9）。
  6. 并行启动 §10 的 ABI 边界工作：把 POC `VramPagePool`/`DevicePageTable` 向 `shallow-infra-memory` 包 lift（不改引擎热路径），起草版本化纯 C ABI 头与单实例获取约定；Clevis 函数表直连的落地可在阶段 2/3 随插件化进行，本阶段只做头文件与启动自检设计。
- 开关：`SI_PTE_TABLE=0`（默认，走旧 int32 表）/`=1`（PTE 表 + 兼容视图，双写对拍）；开关名以 01 §8 冻结表为准，不另设别名。
- 回归：20 forward canonical，ids/text 与 `main@a1625bc` 零漂移（W5 口径；W9-B async demand 记录 sha16 `264a18a0c0e4c3ef` 可作辅助对照）；VRAM 回 `90,603,520 B`（容差 +256 MiB，01 §9.3）；`host_syncs` 分桶不反弹（基线 10629/20fwd、531.45/fwd，Brief §2）；memory 59+55 checks 与新增 CPU 单测全绿（§9.1）。
- 回滚点：开关默认 0；PTE 表与旧表并存期内删除开关即完全回到旧路径；独立 PR，不与阶段 1 混提。

### 阶段 1：KV 页池化收口 + 删除 K/V host mirror（对应 01 阶段 2 的 KV 部分）

- 改动：
  1. `PageManager` 改为 `VramPagePool(kind=KV)` 的策略消费者（01 §4.1/§8 阶段 2），保留 LRU/保护集/COW/冷层策略；删除 QSA 层尾 K/V D2H 与 `st.k_cache/v_cache` 热路径 mirror（`qwen4_qsa.cpp:266-278`），旧 CPU/MTP host 路径移至 legacy 编译分支。
  2. 每层 `waitCopies()`（`qwen4_qsa.cpp:60-61`）与层尾表 flush 从 QSA 层内移到 token 边界：`poll_transitions/poll_reap` + 流内 `eventWaitCompute`，层内仅 enqueue 与 event wait（01 §5.3 要点 5）。
  3. QSA err/stats 改设备累计、token 边界一次读取（`qwen4_qsa.cpp:123,264,271-272,283-295`）。
  4. `gpu_runner.cpp:282-288` K/V split 几何改用 `kv_elem_bytes`，消除 f32 硬编码。
  5. 开启 `pin_tail_pages`（页数由 ModelSpec/预算推导），尾页保护与边界驱逐联动。
- 开关：`SI_STATE_PAGEPOOL=0`（默认旧路径）下 `SI_KV_PAGEPOOL=1` 灰度；mirror 删除在双写对拍通过后随本阶段末转默认（不单独设 `SI_KV_NO_MIRROR`，避免开关矩阵膨胀）。
- 回归：同阶段 0 对拍；**每层 QSA `downloadSync` 站点从 10/fwd 降到 0**（`GPU_SYNC_CHAIN_BOUNDARY` 中 QSA 项消失，00 §4.2 基线 10/fwd；01 §9.3 站点口径含 `qwen4_qsa.cpp:279`）；D2H 字节中 K/V mirror 项归零；VRAM 回基线；`page_manager` 驱逐/预取/COW 单测与 GPU 长上下文用例通过。
- 回滚点：开关关闭恢复旧 PageManager + mirror；`w4_kv_L*` 池名与 `HostPageStore` 按 01 §8 保留一个版本不删，无数据迁移。

### 阶段 2：indexer 页级化 + KV↔indexer 联动（对应 01 阶段 2 的 Indexer 部分）

- 改动：
  1. `VramPagePool(kind=Indexer)` 页池与对应页表；RawTail 固定 1 页、PoolBlock 按 §3.2 分页（是否拆 `w4_idxraw_*`/`w4_idxpool_*` 子池随 01 §10-Q3 评审）；`SessionState::QsaLayerState` 改为持有表指针/页句柄而非整块 lease（`session_state.hpp:136-157`），`session_state_alloc.cpp:44-56` 重写。
  2. indexer kernel ABI 增加 pool-block 表间接（`gpu_qsa_indexer.hpp`、`gfx906_qsa_indexer_abi.h`；先“块基址表”后逐 key 查表），raw_cache 改用会话 RawTail 页（纠正 §2.1 偏差 1 的层 scratch 共享问题，`qwen4_qsa.cpp:25,84,142`）。
  3. 实现 §5 联动：truncate/COW/evict 的 indexer 通知、候选 cell→KV 驻留校验（R1）、pool block 驱逐/重建（R4，重建 kernel 可先做 CPU mock 与设备原型；01 §10-Q8 把联动策略列为 05 主责）。
  4. `spillColdIndexers` 改为页级保护集操作的过渡兼容层（`session_state_alloc.cpp:458-491`，01 §8 阶段 2）；活跃 session 常驻策略与抖动门限（F6）。
  5. 设备侧 indexer 计数（pools_written/raw_cells_written/hits）替代从不更新的 host 字段。
- 开关：`SI_INDEXER_PAGEPOOL=1`（默认关，置于 `SI_STATE_PAGEPOOL` 下）；kernel 未改造完成时 F11 保证整会话常驻回退。
- 回归：CPU 单测（联动/截断/COW/抖动）；GPU 对拍 canonical + 长上下文（如 4K/32K 预设，按 06 定），ids/text 零漂移或在 06 接受的容差内；indexer 常驻命中率、`pool_block_loads/evictions`、PCIe 字节、TPS 分阶段记录；VRAM 回基线。
- 回滚点：开关关闭恢复整会话 `w4_indexer_L` 槽与连续 pools ABI；新页池可保留但不被使用。

### 阶段 3：GDN state 页级化 + 非活跃 session 换入换出 + MTP 页级快照（对应 01 阶段 3）

- 改动：
  1. `VramPagePool(kind=Gdn)` 绑定 `w4_gdn_L<layer>`（几何默认 §3.2 整层合并块，拆分粒度随 01 §10-Q3），活跃 session pin、非活跃 session 块级异步换出/换入（§4.3），`spillSessionState/resumeSessionState` 改为 `VramPagePool::beginSpill/beginLoad` + `poll()` 与 GDN `DevicePageTable` 的冷会话批量薄封装（`session_state_alloc.cpp:329-456`；旧整块路径按 01 §8 保留一个发布周期）。
  2. 删除 GDN 每层 state/conv mirror D2H（`qwen4_gdn.cpp:114-115,124`）；`sync_gdn_device_from_host` 死代码删除或降级为调试工具（`qwen4_gdn.cpp:134-146`）。
  3. MTP 回滚改页级 D2D 快照/COW（§4.4，01 §10-Q10 的事务边界待评审），替代整 buffer 影子（`session_state_tentative.cpp:28-100`）；`h_next`/`res_hist` 纳入同一 tentative 页机制（`kind=Mtp`）；PLE 按 `kind=Ple` 同构迁移。
  4. 多 session 调度接线：session 挂起/恢复事件驱动 GDN/indexer 换出，预取器在 resume 前异步 H2D。
- 开关：`SI_GDN_PAGING=0`（默认关）；PLE/MTP 独立开关（01 §8 仅要求“PLE/MTP 独立开关”，未冻结变量名，本文暂记 `SI_PLE_PAGING`/`SI_MTP_PAGING`，评审定稿）；页级 checkpoint 为 MTP 子能力，不另设 `SI_MTP_PAGE_CHECKPOINT` 名。
- 回归：多 session 轮转/抢占对拍（每 session 独立 context 不串扰）、MTP verify/rollback 对拍、20 forward canonical；`host_syncs/token` 达 token 边界量级（目标≈1，Brief §1.6），每层 `downloadSync=0`；VRAM 回 `90,603,520 B`；events_live 斜率≈0、`pin_live` 斜率≈0。
- 回滚点：开关关闭恢复整会话 lease 与 host mirror（保留旧路径至 03/06 验收通过后再删）。

### 8.1 每阶段通用门禁

- 独立审核（开发/审核分离）后由 Main 合并；不把“通知/启动”当完成（用户约束）。
- 每个 PR 附：改动文件、开关默认值、before/after `host_syncs` 分桶、D2H/H2D 字节、置换计数、VRAM 与 events 残留、20 forward 日志路径、CPU 单测输出。
- 不读/改 `docs/SSH.md`；不启 llama-server；`:8080` 核验空闲；GPU 测试 flock 串行。

---

## 9. 测试与验收指标

### 9.1 CPU 单测（无需 GPU；POC 机制测试 + 引擎集成测试两层）

**第一层：POC 纯机制测试（已落地，191 checks）。** 01 §9.1 以“任务要求 ↔ POC 11 测试组（行号）↔ 关键断言”表冻结验收映射（分配复用代际、IN_USE 不可驱逐、fence 未就绪不回收、双缓冲发布/切换、stale lookup、多 session 隔离、无泄漏、pin/spill/KV-indexer 联动扩展），01 §7 F1–F18 为统一失败模式清单；`pocs/state_paging/` 已包含 `include/si_state_paging/{page_types,vram_page_pool,device_page_table}.hpp`、`src/{vram_page_pool,device_page_table}.cpp`、`tests/{mock_backend.hpp,test_state_paging.cpp}` 与 `run_tests.sh`，其 11 个测试组（191 checks）与 01 §9.1 表一一对应（组名/行号见下表，与 01 一致）。2026-12-28 实跑 `bash pocs/state_paging/run_tests.sh` 输出 `test_state_paging: OK (191 checks)`（`g++ -std=c++17 -O2 -Wall -Wextra -Werror`，仅 `-I memory/include` 与自身目录，无 GPU/HIP/flock）；memory 库既有 59+55 checks 由 `bash memory/tests/run_tests.sh` 守护（01 §9.2）。11 个 POC 测试组与本文机制的对应：

| POC 测试组（`tests/test_state_paging.cpp`） | 覆盖本文条目 |
|---|---|
| `testAllocReuseGeneration`（:63）、`testReuseAfterRetire`（:93） | §3.4 代际/复用、F8 |
| `testEvictionRules`（:128）、`testPinProtection`（:228） | §4.1 驱逐条件、§4.2 常驻、F1 |
| `testFenceRelease`（:194）、`testSpillLoadRoundtrip`（:255） | §6.3 fence 回收、§4.1/§4.3 换入换出、F1/F10 |
| `testPageTablePublishCommit`（:292）、`testStaleLookupAfterRecycle`（:406） | §4.5 双缓冲发布、§3.3 lookup、F5/F8 |
| `testSessionLayerKindIsolation`（:462） | §3.1 逻辑页键隔离（sid/layer/kind） |
| `testKvIndexerCoLifecycle`（:525） | §5 KV↔indexer 联动（R1–R7 的机制子集） |
| `testGdnLeaseProtection`（:618） | §4.3 活跃 GDN 块保护、F2 |

**第二层：引擎集成测试（POC 之外，落 `engine/tests/`，复用现有 `test_page_manager.cpp:49,93,165,215` 风格与 `kv_page_store.hpp:112-117` 的立即完成 mock、延迟 event backend）。** 下列用例补齐 POC 不覆盖的引擎接线、ModelSpec 几何与跨 session 缺陷：

1. `test_pte_layout_and_lookup`：16B 布局断言（以 01 为准）、命中/未映射/代际不匹配返回 `kInvalidPage` 且 stale 计数 +1、越界与 kind 校验。
2. `test_page_table_double_buffer_generation`：inactive 写入不影响 active；边界切换后表 generation 递增；旧表缓冲在 event 完成前不被覆盖（`page_manager.cpp:451-455`）。
3. `test_kv_lru_pin_tail`：LRU 顺序、`pin_tail_pages` 跳过（`page_manager.cpp:245-248`）、Loading/Evicting 不可驱逐。
4. `test_evict_prefetch_roundtrip`：D2H→冷索引→H2D 内容逐字节一致、`h2d/d2h_bytes` 精确（扩展 `test_page_manager.cpp:93`）。
5. `test_cow_rollback_commit`：COW 后 rollback 映射/内容/gen 恢复、commit 后新页保留（扩展 `:165`）；**新增双 session tentative 全局保护用例（F9，当前实现缺陷见 §7-F9）**。
6. `test_truncate_indexer_invalidation`：截断后 pool 页数、raw 行数、PTE gen 与 KV 页回收一致（R2）。
7. `test_kv_indexer_residency_linkage`：候选 cells 跨驱逐页时驻留校验与预取计划正确（R1）；PoolBlock 驱逐→重建（R4）；RawTail 驱逐被拒（R5）。
8. `test_gdn_block_lifecycle`：活跃块拒绝换出、非活跃块 spill/resume 字节一致、`sessionLeaseCount` 归零。
9. `test_session_destroy_no_leak`：KV/indexer/GDN/PLE/MTP 全部 lease、host 槽、event 释放（F7），池 used=0。
10. `test_copy_ordering_delayed_events`：延迟 event backend 下 D2H 前 wait marker、H2D 后 arm compute wait，fence 未就绪不 reap（F1/F10，`page_manager.cpp:560-657`）。
11. `test_indexer_pool_paging_shuffle`：非连续物理页（shuffle 分配）下块基址间接访问结果与连续布局一致（F11）。
12. `test_budget_geometry_from_spec`：用 `configs/tiny-synth.json` 与合成 `ModelSpec` 校验页大小/页数全部来自 spec，grep 无 Qwen4 常量（00 P3）。

### 9.2 GPU 回归与对拍

- **正确性**：20 forward canonical（5 prefill + 15 decode，W5 口径）ids/text 与 `main@a1625bc` 逐字零漂移；MTP verify/rollback 用例（D=1/2/3/4）在阶段 3 后对拍；长上下文用例（按 06 选定档位）对比 dense 参考的 logits 容差。
- **显存**：退出后 VRAM 回 `90,603,520 B`（Brief §2 基线；W9 口径另有 88,506,368 B 清理基线，以 06 统一口径为准）；`hipMemGetInfo` 现场取值，禁止 32GB SKU 误标（VRAM 旧文 §1-2）。
- **事件/lease**：`events_live` 斜率≈0（W5 同时刻基线 323、cleanup events=140，Brief §2）；`sessionLeaseCount` 与池 used 归零；长跑（多 session 轮转 + 长上下文）无单调增长。
- **性能**：3-run 中位 TPS 分阶段记录（当前约 2.3–2.5 TPS，Brief §2），不虚报 60 TPS；同时报 `host_syncs/token`、分桶（基线 10629/20fwd、531.45/fwd；`other 502/chain 5640/token 20/demand 4467`，Brief §2）、每层 `downloadSync` 站点数、H2D/D2H 字节、页驱逐/加载/重建计数、indexer 常驻命中率。

### 9.3 同步与数据面硬指标

| 指标 | 现状（main@a1625bc） | 阶段目标 |
|---|---|---|
| QSA 层尾 `downloadSync` | 10/fwd（每层 5 路，`qwen4_qsa.cpp:270-280`） | 阶段 1 起 **0**（err/stats 设备累计，token 边界一次读） |
| GDN 层尾 state/conv D2H | 30 层/fwd × 2 路（`qwen4_gdn.cpp:114-116,124`） | 阶段 3 起 **0**（MTP 改页级快照） |
| 层内 `waitCopies` host 阻塞 | 每个 QSA 层一次（`qwen4_qsa.cpp:60`） | 0，收口 token 边界 |
| 常规 token host sync | token 边界 logits/res（`qwen4_forward.cpp:162-167`）+ 各层 chain 同步 | `host_syncs/token`≈1（或 GPU sampling 后仅 token id） |
| D2H 字节/token | 含全部 K/V mirror + GDN state/conv mirror（尺寸由 §9.4 公式代入） | 仅剩 token 边界 logits/ids 与显式冷迁移（冷迁移不计入稳态 token 路径） |
| stale/unmapped PTE 命中 | 无计数 | 稳态必须为 0；非 0 即 fail-closed 错误 |
| indexer 活跃常驻 | 整会话常驻（`spillColdIndexers` 仅非活跃） | 保持；活跃 session 冷 pool block 驱逐默认关闭，抖动门限可观测 |
| 表 H2D | 每层每 QSA 层整表（`page_manager.cpp:456-457`） | 仅 dirty 表、token 边界发布；字节数随实际逻辑页数而非 `max_logical_pages` |

### 9.4 长上下文容量测算（运行时 ModelSpec 推导，不写死 Qwen4 数字）

设上下文 token 数为 `T`，attention 层集合 `A`、recurrent 层集合 `R`，所有维度取自 `ModelSpec`/`buildModelLayout()`（`session_state_layout.cpp:62-178`）：

```text
# 单层 KV（字节）
kv_page_bytes(l) = page_tokens * 2 * kv_dim(l) * kv_elem_bytes
kv_pages(l,T)    = ceil(T / page_tokens)
KV_total(T)      = Σ_{l∈A} kv_pages(l,T) * kv_page_bytes(l)

# 单层 indexer（字节；raw 固定 1 块，pool 随 T 线性）
idx_raw_bytes(l)  = compress_ratio * indexer_head_dim(l) * 4
idx_pool_bytes(l,T) = ceil(T / compress_ratio) * indexer_head_dim(l) * 4
Idx_total(T)     = Σ_{l∈A} [idx_raw_bytes(l) + idx_pool_bytes(l,T)]

# GDN（与 T 无关；每会话每层固定块）
gdn_block_bytes(l) = (n_v_heads*state_dim*head_dim
                      + conv_channels*(conv_k-1)) * 4
Gdn_per_session   = Σ_{l∈R} gdn_block_bytes(l)

# 多 session（S 个会话，其中 a 个活跃长上下文）
StateBytes(S,a,T) = S*Gdn_per_session
                  + a * [KV_total(T) + Idx_total(T)]      # 活跃：全量常驻
                  + (S-a) * [KV_cold_policy + Idx_cold_policy]  # 非活跃：host/块页预算
```

- **400K 示例算法（不代入 Qwen4 常量）**：取 `T=400_000`，先从启动日志 `poolLayoutText()`/`buildModelLayout` 读取运行时 `page_tokens/kv_dim/kv_elem_bytes/compress_ratio/indexer_head_dim`，代入上式得到每 attention 层 KV 与 indexer 字节，乘 attention 层数；再与 `hipMemGetInfo` 可用显存减去静态权重/专家槽/工作区/reserve 后的 `runtime_state_budget` 比较（预算推导范式 `vram_plan_builder.cpp:248-363`）。若 `KV_total+Idx_total > budget`，差额由页池 LRU + host cold 层承接（`HostPageStore` 容量 `host_cold_pages`，现状 `engine_runtime.cpp:503` 等于活跃页数，需按 host 内存与 SSD/NexusDB 策略重定），**不能靠“indexer 每层搬回 host”掩盖容量不足**（§1.2、F6）。
- 页池容量在启动时按剩余显存自动预算：`active_pool_pages(l) = floor(kv_pool_budget / kv_page_bytes(l))`（现状公式 `vram_plan_builder.cpp:332-353`），indexer pool 页数同法；禁止 `top_k*2` 式最小默认（00 P3）。
- 评估报告必须同时给：① 全量常驻所需 HBM；② 给定 HBM 预算下的驻留页数/命中率；③ host cold 容量与预计 PCIe 字节/token；④ 400K 下 indexer 候选选择的计算量（pool 数 `ceil(T/ratio)` 参与打分，`gpu_qsa_indexer.hpp:76-99`），避免把“分页省显存”误报为“注意力算力下降”。

### 9.5 验收流程

1. CPU 单测与 `memory/tests/run_tests.sh`（VRAM 库既有 59+55 checks，VRAM 旧文 §9）全绿；
2. 编译门禁：新文件无 HIP 头（除 backend 唯一文件，VRAM 旧文 §7）、无模型常量、单文件 ≤900 行；
3. GPU 门禁按 flock 串行执行 §9.2/§9.3，日志归档到 `docs/reports/`（或 06 指定路径）；
4. 独立审核 Agent 审查 UAF/代际/联动/泄漏四类风险后，由 Main 决定合并；
5. 任何阈值放宽或关闭检查换取的“通过”视为回退，记入 `DESIGN_LOG.md`（00/README §5）。

---

## 10. 兼容/复用要求（memory 库 ABI、单实例、Clevis 直连、POC 独立性）

> 本节为跨仓库/跨插件复用的**硬约束**，与功能设计同等重要；POC `pocs/state_paging/README.md:51-69` 的 “Reuse / ABI boundary” 与本节一致，若有冲突以本节 + 01 为准。
>
> **当前阶段门禁与长期形态的边界（避免误读为阶段 3 就要改打包/加载）**：01 §9.4 流程门禁明确“**不新增 Clevis 插件**”；01 §8 阶段表把“共享库 + 纯 C ABI（§4.6.1）、单实例注入与加载期自检（§4.6.2）、Clevis 函数表直连（§4.6.3）、NexusDB/磁盘冷层、硬件 VMM 探测”统一排在**阶段 4（复用/ABI 与冷层，跨线）**；01 §4.6.2 另给收敛步骤：阶段 1 先抽出共享库（standalone 暂留 `.a`）→ 阶段 2 插件改 `NEEDED` 动态链接并删除 `memory/src/*.cpp` 内嵌编译 → 阶段 3 单实例注入 + 加载期自检 + 卸载审计 → 阶段 4 完成 ABI 包与函数表直连（与 §8 阶段表对齐，落地排期以 01 §8 为准）。因此 §10.1 的共享库/独立 repo 打包、§10.3 的 Clevis 函数表直连是**跨模型/GPU 仓库复用的长期目标 ABI 约束（01 阶段 4）**：阶段 0–3 不改变现有静态归档与 Clevis 加载方式（现状构建事实见 §10.2），但所有新代码的实例所有权、句柄边界、C ABI 头设计必须按本节收敛（不把 C++ 类/STL 跨模块 ABI 化、不制造第二实例），使阶段 4 打包为 `.so/.dll` + CMake package 与插件热路径直连时无需重构状态分页逻辑；不在本 POC 与阶段 0–3 功能 PR 中擅自实施。

### 10.1 `shallow-infra-memory` 必须模型/GPU 无关、可独立复用

1. **现状基线**：`memory/` 当前为模型无关、后端无关的静态归档 `libshallow_infra_memory.a`（`memory/build_memory.sh:12,29`；`memory/README.md:3-22`），仅依赖抽象 `IMemoryBackend`（`memory/include/shallow_infra/memory/backend.hpp:28-64`，该头自身只含 `<cstddef>/<cstdint>`，`backend.hpp:15-16`）；物理 HBM 分配/拷贝/事件由 backend 插件经 `extern "C"` 工厂 `si_hip_gfx906_memory_backend()` 注入（声明 `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory_abi.h:38`，实现 `gfx906_memory.cpp:283`）；`VramManager` 公共 API 为 C++ 类（`memory/include/shallow_infra/memory/vram_manager.hpp:48-120`，现状方法为下划线命名如 `release_after/poll_reap`，属既有冻结 API）。注意 `page_types.hpp`/`vram_page_pool.hpp`/`device_page_table.hpp` 目前只存在于 `pocs/state_paging/include/si_state_paging/`，是 01 §8 阶段 1/2 的产品化迁入对象，尚未进入 `memory/include/`。
2. **长期形态（01 §4.6.1）**：`shallow-infra-memory` 发布为**独立稳定 ABI 共享库/包**——头文件 + 预编译 `.so`/`.dll` + CMake package（`find_package(shallow_infra_memory)`），或独立 repo；其他模型仓库（Qwen4 之后的新模型）与其他 GPU 后端仓库（Vulkan/其他厂商）只依赖该包与各自 `IMemoryBackend` 实现，**不得绑定整个 shallow-infra 仓库或 Qwen4 模型代码**。
3. **导出面**：纯 C ABI 为主、同版本头文件内联 C++ wrapper 为薄包装，至少覆盖（C++ 方法名以 01 §4 as-built 为准，不跨 ABI 传 C++ 类）：
   - `VramManager`：`init/init_from_layout/shutdown`、`alloc/alloc_in_pool/alloc_slot`、`retain/release/release_after`、`poll_reap/reap_all`、`activate/deactivate`、`pin/unpin`、`generation`、`begin_load/begin_spill/poll_transitions`、`commit_speculative/rollback_speculative`、`pool_base/pool_bytes/find_pool/stats`（对应 `vram_manager.hpp:48-120`，C 包装逐个导出）；
   - `VramPagePool`（01 §4.3 as-built）：`init/shutdown`、`allocPage/findPage`、`beginLoad/beginSpill`、`acquire/release/releaseAfter/retire`、`markDirty/pin/unpin/setSessionProtected`、`poll`、`pageInfo/pageState/stats/inFlightCopies/chooseVictim/deviceBase/pagePtr/deviceGenerationTable`（`pocs/state_paging/include/si_state_paging/vram_page_pool.hpp:76-141`）；
   - `DevicePageTable`（01 §4.4 as-built，camelCase）：`activeTable()/activeGeneration()/activeBufferIndex()`、`beginUpdate/setPte/clearPte/publishAsync/commitGeneration/poll`、`hostPte/stats/publishGeneration`（`pocs/state_paging/include/si_state_paging/device_page_table.hpp:51-95`）；
   - `SegmentTable`（POC README 称 `ExpertSegmentTable`，专家段表，02 专家置换组件）：**当前代码库尚不存在**（全仓无实现），ABI 仅预留编号与版本槽，布局归 02，不在本文定义（01 §4.6.1、§10-Q11）；
   - backend 侧仍只实现 `IMemoryBackend`（device/host 分配、异步 copy、stream/event 接口，`backend.hpp:28-64`），不得反向依赖 `engine/`、模型 spec 或 Clevis。
4. **纯 C ABI 规则**：不跨边界传递 C++ 类、STL 容器、异常或 `std::function`（现有 `poll_reap` 的 predicate 回调 `vram_manager.hpp:84` 需重包为函数指针 + `void* user_data`）；一律使用不透明句柄（`si_vram_manager_t*`、`si_page_pool_t*`、`si_page_table_t*`）与 POD 结构体；每个函数表/结构体带 `abi_version` 与 `struct_size` 前缀，符号显式可见性导出（`SI_API`），Linux 侧版本化 soname/符号版本，Windows 侧 `.dll` 导出表一致；C++ API 仅为同版本头文件中的 inline wrapper，ABI 稳定性以 C 符号为准。
5. **模型/后端无关性检查**：包内头文件不得出现 `ModelSpec`、Qwen4 层名、`w4_*` 池名、HIP/ROCm 头；模型侧几何（`session_state_layout.cpp` 推导结果）以 POD `StateLayout`/预算计划传入（现有 `init_from_layout` 已具雏形，`vram_manager.hpp:51`）。

### 10.2 单进程唯一 `VramManager` 实例，状态页 lease/页表句柄同源

1. **问题（01 §4.6.2 取证）**：standalone engine 静态链接 `.a`（`engine/build_engine.sh:51,69`）；Clevis 插件构建把 `memory/src/*.cpp`（`build_clevis_plugin.sh:59-66`）与 `engine/*.cpp`（`:72-85`）**直接编译进同一个 `.so`** 并链接（`:94-102`），`-fvisibility=hidden`（`:51,:94`）使符号不跨插件共享，构建脚本自检“only the two C entry points”（`:106-109`）。当前单插件内由 `EngineRuntime` 持有唯一实例（构造点 `plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp:353`，入口宏 `:566`）；但**同一 Clevis 进程若加载多个模型插件，每个 `.so` 内嵌一份 VramManager/预算/lease/event 池**，账本与配额分裂、互相不可见，且可能对同一设备指针重复记账。若未来插件各自静态链接一份库并各自构造 `VramManager`，KV（engine 的 `PageManager`）、indexer/GDN（`SessionManager` lease）、专家段（02）将在不同账本里争抢显存，驱逐与回收决策互相不可见，`events_live` 与泄漏校验也会被割裂。
2. **唯一实例规则（产品路径强制）**：
   - 每个进程**有且仅有一个** `VramManager` 实例，由宿主/engine runtime 在加载任何 Clevis 插件之前创建并完成 `init_from_layout`（`vram_manager.hpp:51`），生命周期覆盖全部插件，`shutdown` 在所有插件卸载之后调用（`vram_manager.hpp:54`）。
   - 所有状态分页——KV `w4_kv_L<layer>`、indexer `w4_idxraw_*`/`w4_idxpool_*`、GDN `w4_gdn_L<layer>`、PLE/MTP 槽位（`vram_pool_names.hpp:40-63`）以及 02 专家段——的物理页 lease 必须从该唯一实例的 `alloc_slot/alloc_in_pool` 取得（`vram_manager.hpp:66-69`）；`PageManager`、`SessionManager`、`VramPagePool`、`DevicePageTable` 只持有该实例注入的后端/池句柄，**禁止自行 `new VramManager` 或静态构造第二份**。
   - 页表设备内存（PTE 双缓冲、物理页代际数组、control Arena）同样从唯一实例的 control 池分配，保证页表与物理页同账本、同代际、同回收节奏。
3. **插件获取实例的方式**：长期形态经共享库导出 `si_vram_manager_get_instance()`（或宿主在 Clevis 加载期把 `si_memory_abi` 函数表注入插件初始化函数，见 §10.3）取得同一不透明句柄；插件 `.so` 动态链接共享库，不得 `--whole-archive` 把内存库整体复制进插件。过渡期若仍用静态归档，允许同一份归档被链接，但必须满足：实例对象只有一个、跨插件只经 C 函数表/不透明句柄访问、启动时校验各模块拿到的实例指针与 `pool_base` 一致（不一致即 fail-fast）。
4. **自检与测试例外**：启动自检枚举全部已加载插件的 memory ABI 版本与实例句柄地址，发现多实例/版本不一致拒绝服务；CPU 单测与 POC 允许每个用例构造独立实例（`memory/tests/fake_backend.hpp`、`pocs/state_paging/tests/mock_backend.hpp`），这是测试进程内隔离，不构成产品路径的多实例许可。
5. **卸载安全**：插件卸载前必须释放其全部 session/层页表与 lease（F7）；宿主在插件卸载后跑 `poll_reap/reap_all`（`vram_manager.hpp:84-85`）并核对 `stats()`（`vram_manager.hpp:119`）池 used=0、event 池归零，再允许 `shutdown`。

### 10.3 Clevis 加载期校验 + 插件纯 C 函数表直连（热路径绕过 HostApi/bincode）

1. **现状（01 §4.6.3）**：插件当前暴露 11 个 RPC 方法（`info/state/reset/begin_step/end_step/step/kv_tentative/hip_info/nexus_map_attach/nexus_map_detach/upload_complete`，`clevis_plugin_entry.cpp:4-8`），走 Clevis in-process **bincode** 传输（ABI v6 descriptor + bincode runtime、HostApi v11，`:17-19`）；`HostApi` 272 字节、`invoke` 位于偏移 8、bincode 1.3.3 Fixint（`plugins/common/cpp/clevis_plugin.hpp:97-105,175-180`）；`PluginApi` 64 字节（`struct` 于 `:152-155`、`static_assert` 于 `:172`，01 另注 `:152-159,174-176`）；manifest concurrency=2，插件内 mutex 串行化（`clevis_plugin_entry.cpp:14-15`）。`HostContext::invoke_raw`（`clevis_plugin.hpp:517-519`）与 `PluginApi::invoke`（`:155`）构成序列化 RPC 路径；`invoke_async/invoke_stream/gateway_invoke` 同表（`:127-141`）。
2. **加载期校验**：宿主在插件 `create`/descriptor 校验阶段（`clevis_plugin.hpp:154`）完成 ABI_VERSION、HostApi 版本、`PluginDescriptor`/`PluginApi` 结构体尺寸（沿用 `:175-177` 的编译期口径并增加运行时 `struct_size` 校验）、memory C ABI 版本与函数表完整性校验；任一不符拒绝加载，不进入推理热路径。
3. **加载后直连函数表**：校验通过后，宿主与插件之间在**同进程内直接调用插件导出的版本化纯 C ABI 函数表**（形态参照 backend 的 `extern "C"` 工厂 `si_hip_gfx906_memory_backend()`，`backend.hpp:66-68`；函数表首字段为 `abi_version`/`struct_size`，后续为函数指针），**跳过每调用 `HostApi::invoke` 的 bincode 编解码与 HostApi 中转**。反向同理：宿主把 §10.2 的唯一 memory 实例函数表在加载期注入插件，插件热路径直连该表。
4. **热数据面（直连 C ABI，无序列化；C++ 方法名以 §10.1/01 §4 as-built camelCase 为准，C 导出符号命名见 §10.5 说明）**：
   - 页表 lookup 参数：01 §4.4 冻结的 `deviceLookup` 完整实参——active 表 `Pte*`、`num_logical_pages`、逻辑页号、设备页代际数组 `page_generation[]`、`num_phys_pages`、`expected_kind/check_kind`（`page_types.hpp:103-118`），以及池基址/容量（01 §4.5，§3.3）；
   - 设备指针/池基址：`VramManager::pool_base/pool_bytes`（`vram_manager.hpp:115-116`）与 PTE/页数据设备地址；
   - lease 热操作：`retain/release/release_after/pin/unpin/generation/lease_info`（`vram_manager.hpp:73-112`）；
   - 异步拷贝与 fence：`begin_load/begin_spill/poll_reap/poll_transitions`（`vram_manager.hpp:98-100,84`）及 backend event 接口（`backend.hpp:52-63`）；
   - 页表发布：`beginUpdate/setPte/publishAsync/commitGeneration`（`device_page_table.hpp:76-86`）。
   这些调用在 token/层热路径上是直接函数调用 + 设备指针/整数传参，禁止 bincode、禁止堆上序列化请求缓冲。
5. **低频控制面（可走 HostApi/RPC）**：统计查询（`stats`，`vram_manager.hpp:119`）、页表发布配置与几何查询（页大小、页数、池预算）、置换策略参数（LRU/滞回/驻留开关，§4.2、F6）、session 生命周期通知、错误聚合与日志；参数为 POD 或字符串、频次低，保留 Clevis RPC/`HostApi` 路径以便跨进程、跨语言与监控采集。
6. **纪律与验收**：C ABI 边界不出现 `std::function`/STL（§10.1-4）；直连仍遵守单 owner 线程模型与 event/fence 纪律（01 §5.4），禁止在 GPU 流内发起阻塞式控制面调用（沿用 §6.3 的 event/fence 纪律）；06 基准需给出热路径单次 C ABI 调用相对 bincode `invoke` 的开销对比（01 F18），目标为同进程直接调用量级，页表/lease 操作不得成为 `host_syncs` 或 TPS 回退来源。**POC 当前仅暴露 C++ API，C ABI shim 是后续步骤**（`pocs/state_paging/README.md:65-69`，01 §4.6.3），随 01 阶段 4 落地，不在阶段 0–3 功能 PR 中提前实现。

### 10.4 POC `pocs/state_paging/` 的独立性与 191 checks 验收

1. **保持 model/backend 无关、可独立构建**：`bash pocs/state_paging/run_tests.sh` 以 `g++ -std=c++17 -O2 -Wall -Wextra -Werror` 构建（`run_tests.sh:10`），编译参数只有 `-I memory/include` 与 POC 自身的 `include/`、`tests/`（`run_tests.sh:12-19`，编译 `src/vram_page_pool.cpp`、`src/device_page_table.cpp` 与测试）；实测依赖面仅 `#include "shallow_infra/memory/backend.hpp"`（该头自身只含 `<cstddef>/<cstdint>`，`backend.hpp:15-16`，命名空间起于 `:18`）与自身 `page_types.hpp`、C++ 标准库（`vram_page_pool.hpp:23-24`、`device_page_table.hpp:24-29`；`src/*.cpp` 仅额外 `<algorithm>/<cstring>`），**不 include `vram_manager.hpp`/`types.hpp`，不依赖 `engine/`、`plugins/`、模型 spec，无 Qwen4 常量、无 HIP/ROCm 头、无 GPU、无 flock、不启动 llama-server**（01 §4.6.4）。
2. **实测现状（2026-12-28 核对）**：`bash pocs/state_paging/run_tests.sh` 输出 `test_state_paging: OK (191 checks)`，共 11 个测试组（组名与覆盖映射见 §9.1）。**191 checks 是 POC 机制验收基线**，任何重构（尤其 lift 进 `shallow-infra-memory` 包、C ABI 包装）后必须保持全绿且 check 数不得无故减少；新增机制（如 GDN 页级换出、KV↔indexer 联动扩展）应同步增加 check。
3. **可移植性**：POC 是 `VramPagePool`/`DevicePageTable` 的可移植原型，lift 进共享库包时命名空间 `si::state_paging` 可保留或迁移为 `si::memory::paging`，但不得反向依赖 `engine/`、`plugins/` 或任何模型 spec；其 `mock_backend.hpp` 仅服务测试，不进入交付库。
4. **与生产测试的关系**：POC 191 checks 覆盖纯机制（页池/页表/代际/驱逐/fence/联动/GDN 保护）；引擎集成测试（§9.1 第二层 12 项，含 `PageManager` 接线、`ModelSpec` 几何、双 session tentative 缺陷 F9）与 GPU 20-forward 对拍（§9.2）是额外门禁，不被 POC 替代。

### 10.5 状态分页经 C ABI 暴露给插件的能力清单（示意，最终以 memory ABI 头为准）

> 下表 `si_*` C 符号是 ABI 导出层命名示意（C 导出符号可另行 snake_case 化，但 **C++ API 以 01 §4 as-built camelCase 为准**：`VramPagePool`/`DevicePageTable` 方法名见 §10.1）；C 函数表首字段 `abi_version/struct_size`，不透明句柄 + POD（§10.1-4）。

| 能力 | 建议 C ABI 形态（不透明句柄 + POD） | 频率 | 通道 |
|---|---|---|---|
| 唯一实例/版本 | `si_vram_manager_get_instance()`、`si_memory_abi_version()` | 加载期 + 低频 | 直连（加载期注入） |
| 页表生命周期 | `si_page_table_create/destroy`、`si_page_table_active(table, &ptr, &gen)`、`si_page_table_begin_update/set_pte/clear_pte/publish_async/commit_generation/poll` | 每 token 边界/页变更 | 热数据面直连 |
| 页池与 lease | `si_page_pool_alloc_page`、`si_vram_alloc_slot`、`si_lease_retain/release/release_after/pin/unpin/generation` | 热路径 | 直连 |
| 拷贝与 fence | `si_page_pool_begin_load/begin_spill/poll`、`si_vram_poll_reap/poll_transitions`、backend event 句柄透传（`backend.hpp:52-63`） | 异步/边界 | 直连 |
| 设备地址 | `si_vram_pool_base(pool_index)`、`si_page_table_device_generation_table`、PTE/物理页设备指针 | 热路径 | 直连 |
| 统计与配置 | `si_vram_stats`、`si_page_table_stats`、`si_page_table_config_get/set`、策略参数读写 | 低频 | 可走 HostApi/RPC（§10.3-5） |
| 专家段表 `SegmentTable` | 02 落地后按同风格导出，本文不定义布局 | — | 待定（01 §10-Q11） |

---

## 11. 开放问题

> 通用机制级 OPEN 项以 **01 §10（Q1–Q11）** 为权威清单：硬件 VMM 探测（Q1）、PTE 尺寸/缓存行（Q2）、页大小与 indexer 合页（Q3）、多租户配额/QoS（Q4）、表发布粒度与带宽（Q5）、池容量运行时扩缩（Q6）、设备错误上报通道（Q7）、indexer↔KV 联动策略（Q8，本文 §5 给了初版规则）、NexusDB/磁盘冷层边界（Q9）、MTP/COW 表事务边界（Q10）、C ABI 演进与 Clevis 直连（Q11）。下列 10 项是状态分页视角的补充与细化，与 01 重叠处不另立结论，评审后回写 01/DESIGN_LOG。

1. **POC as-built 产品化落点与双账本对齐**：`page_types.hpp`/`vram_page_pool.hpp`/`device_page_table.hpp` 迁入 `memory/include/shallow_infra/memory/` 与 `memory/src/` 的具体文件划分（01 §8 阶段 1/2：阶段 1 落 `device_page_table` + PTE，阶段 2 落 `VramPagePool`）、命名空间是否由 `si::state_paging` 迁移为 `si::memory::paging`（01 §4 卷首允许但语义不得静默变更）；POC `live_bytes`（arena+代际数组预留字节，`vram_page_pool.cpp:402`）与 `VramManager::stats()` lease 字节的对账口径（01 §4.3 缺口 2、§6-5、F15）。
2. **indexer kernel 间接寻址形态**：块基址描述符表（每 pool block 一次解析，页内连续，性能优先）vs 逐 key PTE 查表（最灵活但热路径开销大）；是否需要设备侧 indexer 重建 kernel（R4）及其精度验证（mean+RMSNorm+RoPE 重放一致性）。
3. **`page_tokens` 与 `compress_ratio` 整除关系**：若 preset 不满足 `page_tokens % ratio == 0`，PoolBlock 与 KV 页的区间对齐采用 ceil 分组还是允许跨页池块；启动校验与归一化策略需在阶段 2 前定稿。
4. **GDN 分页的真实工作负载**：目标是多 session 抢占（冷边界换出）还是也支持单会话超长上下文？GDN 字节与 `T` 无关（§9.4），若只有单活跃会话，阶段 3 的收益主要是会话切换，优先级可让位于 KV/indexer 与连续执行链（03）。
5. **host cold 层与 NexusDB 接入**：`PageCopyKind::MISS`（`page_manager.hpp:75-80`、`page_manager.cpp:521-527`）目前无填充方；host 冷槽容量策略（现状等于活跃页数，`engine_runtime.cpp:503`）、是否落盘/NexusDB、KV 驱逐是否值得 D2H（KV 可由 prompt+decode 确定性重建，也可直接 drop）需结合显存账与 PCIe 带宽决策。
6. **active session 判定与 indexer 换出触发**：`spillColdIndexers(active_ids)` 的调用方与“活跃”定义（最近 N token / 显式 pin / 调度器状态）当前未接线；滞回阈值与 `pcie_thrash` 门限需实测标定（F6）。
7. **MTP 页级快照粒度**：GDN 块页 COW vs 整 buffer 影子（`session_state_tentative.cpp:28-100`）的性能/复杂度权衡；`res_hist` ring 是保留 ring 还是纳入页表；MTP GPU opt-in 私有链（`qwen4_mtp_gpu.cpp`）何时切到统一页表（归 03）。
8. **统计回传形态**：设备侧计数器的布局、token 边界读取与现有 `statsJson`/`host_sync_reasons` 的兼容映射；是否引入 GPU sampling 只回 token id（D-009，归 03/06）。
9. **多会话并发模型**：当前引擎单活跃会话，层 scratch（`qwen4_qsa.cpp:84`、`qwen4_gdn.cpp:34` 的 `qd/gd`）跨会话共享；页表化后是否支持同 token 多会话 batch，还是保持“调度器串行激活、页表按 sid 切换”，需与 03/06 对齐；若批量并发，scratch 也必须按 `(sid,layer)` 页化或分区。
10. **f16/int8 KV 口径**：`kv_elem_bytes` 已可配（`page_manager.hpp:61`、`engine_runtime.cpp:500`），但 `gpu_runner.cpp:282-288` split 几何与部分 kernel 按 f32 推导；页化阶段统一几何并验证量化 KV 的精度与页大小公式。

---

## 附：本文引用的关键现状索引（按主题）

- 页表/物理页状态机：`engine/page_manager.hpp:58-73,99-121,227-264`；`engine/page_manager.cpp:235-360,395-498,503-666`；`engine/page_manager_tentative.cpp:15-159`
- 拷贝后端/host 冷层：`engine/kv_page_store.hpp:49-151`
- 会话状态几何/分配/换出：`engine/session_state.hpp:136-217,272-341`；`engine/session_state_layout.cpp:62-178`；`engine/session_state_alloc.cpp:37-156,265-515`；`engine/session_state.cpp:121-210`；`engine/session_state_tentative.cpp:28-100`
- QSA/GDN 数据面：`engine/qwen4_qsa.cpp:39-297`；`engine/qwen4_gdn.cpp:27-146`；`engine/qwen4_forward.cpp:74-186`；`engine/gpu_qsa_indexer.hpp:33-148`；`engine/gpu_gdn.hpp:38-72`；`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_qsa_attention_abi.h:70-117`、`gfx906_qsa_indexer_abi.h:18-150`
- 池预算/命名/构造：`engine/vram_plan_builder.cpp:143-204,248-394`；`engine/vram_pool_names.hpp:20-63`；`engine/engine_runtime.cpp:493-520`；`engine/gpu_runner.hpp:72-82,125-127`；`engine/gpu_runner.cpp:274-296`
- 同步管线：`engine/gpu_sync_pipeline.hpp:28-84`；`docs/SYNC_PIPELINE_DESIGN_20261228.md`
- 测试：`engine/tests/test_page_manager.cpp:49-240`；`engine/tests/test_session_state.cpp:19-160`；POC `pocs/state_paging/`（11 组 191 checks，`run_tests.sh` 可独立构建，§9.1/§10.4）；复用要求见 §10（memory 稳定 C ABI、单实例、Clevis 直连）

### 10.6 PR #6 整改后 ABI 事实（与 §10.1/§10.5 示意表冲突处以本节 + 09 文档为准）

> 本节记录 `gpu/memory-core-impl` 整改（review NO-GO 后）落地的真实 C ABI；§10.1/§10.5 中旧的 `si_vram_manager_get_instance`/`si_page_pool_find_page/choose_victim/set_session_protected`/“SegmentTable 尚不存在”等表述已被本节 supersede。

1. **单一权威**：逻辑页/三级 tier/放置/驱逐仅由 NexusDB vram-engine（Rust，`include/nexusdb_vram_engine.h`，`si_vram_*`）提供；本库 vendored 该头（逐字）并以 `VramBackendAdapter` 实现其 `si_vram_backend_ops_t`。本库 C++ 不再含 `ITierStore`/`IPageBackingStore`/`IResidencyCatalog`/`ObjectDesc`/`TierPlacement` 定义。
2. **物理层 C ABI（0.1.0，`abi.h`/`c_api.h`，纯 C 自包含）**：
   - 实例：`si_memory_instance_create/get/destroy/live_handles`；`si_memory_instance_desc_t{header, const si_memory_backend_ops_t *backend_ops, uint64_t hbm_budget_bytes}`（无 C++ 指针）；backend 由纯 C 函数表 `si_memory_backend_ops_t` 注入（alloc/free、memory_info、host_alloc/free、h2d/d2h/d2d/memset_device、stream/event）。
   - 页池：`si_page_pool_create/destroy/alloc/begin_load/begin_spill/acquire/release/release_after/retire/mark_dirty/pin/unpin/poll/in_flight_copies/page_info/page_state/page_ptr/page_generation_table/device_base/stats/busy`；**无** `find_page/choose_victim/set_session_protected`（物理页池不做逻辑页策略）。
   - 页表：`si_page_table_create/destroy/active_generation/active_buffer_index/active_table/begin_update/set_pte/clear_pte/publish_async/commit_generation/poll/publish_generation/committed_publish_count/stats/busy`。
   - Segment：`si_segment_pool_*`（create/destroy/alloc/slot_info/slot_state/slot_ptr/begin_load/acquire/release/release_after/retire/pin/unpin/poll/in_flight_copies/device_generation_table/stats/busy）、`si_segment_table_*`（create/destroy/active_generation/active_buffer_index/active_table/begin_update/set_entry/clear_entry/publish_async/commit_generation/poll/committed_publish_count/stats/busy）、`si_device_segment_lookup`、`si_make_segment_entry`。
   - 纯 helper：`si_device_page_lookup`、`si_make_pte`。
   - 句柄为外部注册表 token（index+generation，永不解引用）；重复/过期/错 kind destroy 返回 `INVALID_ARGUMENT`；对象 busy/未排空或实例仍有句柄/lease 时 destroy 返回 `BUSY`；所有导出函数 try/catch 隔离；共享库只导出 `si_*`。
3. **唯一 VramManager 接线**：`MemoryInstance` 持有唯一 `VramManager`（单实例构造守卫）并建 pool 0 `device_arena`；页池/页表/segment 表/adapter HBM slot 均从 pool 0 `alloc_in_pool` 取 lease；禁止绕过 manager 直接 `device_alloc`；设备表清零/代际更新只经 `backend->memset_device`/checked H2D+event（禁止 CPU 直写 device 指针）。
4. **测试门禁**：`memory/tests/run_tests.sh` 默认跑 plain + ASan/UBSan 两遍（含 `test_page_pool/test_page_table/test_segment_table/test_vram_adapter/test_instance_c_api/test_layout_cpp/test_c_header_c11/test_c_host` + legacy 两测），再跑 `build_memory.sh`（含 `nm -D` `non-si==0` 断言）与 POC `test_state_paging`（191 checks，历史原型，不含已删的 `test_tier_catalog`）。日志见 `docs/reports/memory-core-impl/TEST_LOG.txt`。
