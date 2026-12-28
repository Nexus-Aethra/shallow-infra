# 01 · 显存分层、物理页池与设备侧虚拟页表（Memory Tiers & Virtual Paging）

- 日期：**2026-12-28**
- 状态：**设计稿 v2，待独立审核**（v2 对齐同日落地的 POC `pocs/state_paging/` 实现与 191 checks；POC 命名/语义以 §4 为冻结契约）
- Owner：阶段 3 显存/状态分页设计工作线（01/05）；开发/审核分离，Main 合并
- 工作树：`/home/wpp/si-wt/state-paging-poc`，分支 `gpu/state-paging-poc`，基线 `main@a1625bc`（`HEAD=a1625bc4ed31d08f2be35aa57dd4572d6a905504`；本文件不提交 git）
- 统一上下文：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`（**Brief**，冲突以 Brief 与用户最新澄清为准）
- 关联：`docs/design/00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`、`02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md`（专家段，并行线 A）、`03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md`（kernel 消费，并行线 B）、`04_SYNC_D2H_INVENTORY_AND_HARD_FENCES.md`（同步清单）、`05_STATE_PAGING_KV_GDN_INDEXER.md`（状态生命周期与联动，同线后续）、`06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md`（验收门）
- 历史文档：`docs/GPU_VRAM_MANAGER_20261227.md`（**VMM-20261227**）、`docs/SYNC_PIPELINE_DESIGN_20261228.md`（**SYNC-20261228**）

> **Superseded 总声明（详见 §2.6）**：① VMM-20261227 §8.4/§8.6 “每 session/layer 一个整块 FixedSlot lease + host 整块 mirror/spill”是阶段 2 过渡口径（代码现状如此），自本文起被 `VramPagePool`+`DevicePageTable` 虚拟分页与代际隔离 **supersede**，迁移按 §8 分阶段进行，开关关闭时旧路径仍有效；② VMM §3.1 中 `RecurrentStateSlots`/`IndexerCache` “并发 session 数 × 整块 slot”的容量口径阶段 3 改为页池预算（§3.4），池名/Purpose/冻结 API 不变；③ VMM §1–§7、§8.1–8.3、§8.5、§8.7 的唯一物理分配点、独立 memory 库、`IMemoryBackend` 可替换、lease/generation/fence、专家 host canonical、验收基础项**继续有效**；④ Brief §2 旧 demand 口径维持 `docs/design/README.md` §4 的 superseded 标注，本文不复活 demand-miss CPU 补救。
> 旧文档文件内的行内戳记由架构协调线按 README §4 追加（本任务硬约束只产出本 md，不改动其它文件）；建议文案见 §2.6 末。

---

## 1. 目标与非目标

### 1.1 范围（对照 Brief §1 第 1–7 条）

| Brief §1 | 与本文关系 | 交付 |
|---|---|---|
| 1 GPU 连续执行 | 支撑，不负责 kernel 编排 | 设备侧页表/页池契约（§4–§6）；连续执行归 `03` |
| 2 常驻专家、不发 miss | 边界外 | 专家段池只划边界（§3.1-B），设计归 `02` |
| 3 CPU 只做预测与提前置换 | 部分负责 | 页级预取/换入换出控制面与 copy stream 契约；专家预测归 `02`，页策略归 `05` |
| 4 双缓冲/代际隔离、token 边界 fence 切换、不淘汰保护集 | **主责** | `DevicePageTable` 双缓冲、三代际（§4.4）、页状态机与 fence 回收（§5）、时序（§5.3） |
| 5 显存分层 + 状态虚拟分页 + host/磁盘冷层 + 运行时容量 | **主责** | 三层 HBM（§3.1）、tier 权威关系（§3.2–3.3）、容量公式（§3.4）、`VramPagePool` 契约（§4.3） |
| 6 每 token 仅边界同步、层内 downloadSync 归零、设备侧计数 | 部分负责 | 页表/页池同步点消除与错误计数契约（§6）；逐点清单归 `04` |
| 7 术语与路线 | 遵守 | 统一“预测驱动异步段置换（02）”与“软件虚拟分页（01/05）”；硬件 VMM 仅探测（§10-Q1） |

**一句话结论**：本文定义 HBM 分层、运行时状态物理页租约、逻辑页→物理页设备表的发版与代际校验、fence/lease 防 UAF/ABA、从整块 lease 分阶段迁移的计划与验收；并冻结 `shallow-infra-memory` 的复用/ABI/单实例/Clevis 直连要求（§4.6）。

### 1.2 非目标

1. 不设计专家 segment 内部结构/预测模型（`02`），专家段不套用状态页表。2. 不设计 kernel 融合、scratch 环、GPU sampling（`03`）。3. 不重复逐 D2H 站点清单与分桶（`04`）。4. 不完整定义 KV↔indexer 协同驱逐、GDN 状态语义、MTP COW 生命周期（`05`）。5. 不定义 NexusDB schema/协议（§3.3 只定接缝）。6. 不把硬件 VMM 作为主路径（§10-Q1）。7. 不改代码/旧文档、不 commit；不启 llama-server、不读 `docs/SSH.md`；GPU 测试 `flock` 串行（Brief §5）。

---

## 2. 现状基线（main@a1625bc，file:line；POC 为同日新增未跟踪文件）

### 2.1 物理后端、账本与 lease（memory 库）

| 事实 | 证据 |
|---|---|
| `IMemoryBackend`：`device_alloc/free`、`host_alloc/free`、`h2d/d2h/d2d/memset`、stream/event；`MemoryInfo{free,total}` 定义于同头，仅依赖 `<cstddef>/<cstdint>` | `memory/include/shallow_infra/memory/backend.hpp:15-17,20-23,28-64` |
| `Purpose` 含 `KVCachePages/RecurrentStateSlots/IndexerCache/SpeculativeState/UploadStaging`；`PoolKind{Arena,FixedSlot}`；`ResidencyState` 八态 `Free/Reserved/Loading/Ready/Active/Pinned/Evicting/Spilling` | `memory/include/shallow_infra/memory/types.hpp:25-37,56-59,70-80` |
| `Lease`（id/pool/slot/offset/ptr/generation/purpose/owner/session/layer/block/expert/state/dirty）；`HostBacking`（alloc_host/free_host/load/store→event token）；`PoolSpec/BudgetPlan/StateLayout` | `types.hpp:87-102,106-129,134-150,187-197` |
| 冻结 API：init/init_from_layout、alloc/alloc_in_pool/alloc_slot、retain/release/release_after/poll_reap/reap_all、activate/deactivate、begin_load/begin_spill/poll_transitions、commit/rollback_speculative、pin/unpin、pool_base/pool_bytes/find_pool/stats | `memory/include/shallow_infra/memory/vram_manager.hpp:48-120` |
| 新 lease generation 取进程级单调计数器（Arena/slot 同序列）；reap 后 slot 复用再 alloc 得新值；`release` 拒 Pinned/Active，归零 retire（Evicting、retired_bytes、live_leases--） | `memory/src/vram_manager.cpp:98,144-154,361-362,398-405,425-439` |
| `release_after(id,fence)` 绑定 fence；`poll_reap` 仅 event ready 才回收；`free_resources_locked` 清位图、`generation_bumps++`（:189） | `vram_manager.cpp:157-191,441-478` |
| 状态迁移：activate 仅 Ready→Active；begin_load Ready/Reserved→Loading；begin_spill 拒 pinned/非 Ready，Ready→Spilling；poll 完成回 Ready 并清 dirty（:582）；commit 清 dirty 且 gen++（:596）；rollback 拒 pinned/refcount>1、丢弃 dirty 不写回、按 fence retire（:601-610） | `vram_manager.cpp:526-610`；pin/unpin `:630-651` |
| `VramManager` 控制面非线程安全，热路径只用 `lease.ptr`；唯一物理分配点在后端（VMM §1） | `vram_manager.hpp:33-36` |
| 后端已有 `extern "C"` 工厂先例 `si_hip_gfx906_memory_backend()` | `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory_abi.h:28-38`；`memory/README.md:24-26` |

### 2.2 PageManager / block table（KV 已页化，仍是 int32 单代际风格）

- `PageManagerConfig`：`page_tokens` 默认 16（必须取 `AttentionSpec.page_tokens`）、`kv_dim/kv_elem_bytes/max_logical_pages/active_pool_pages/host_cold_pages/pin_tail_pages/layer_id/prefetch_may_evict`（`engine/page_manager.hpp:58-73`）；页字节 `page_tokens*2*kv_dim*elem`（`page_manager.cpp:39-41`）。
- 物理页池 `w4_kv_L<layer>` FixedSlot，构造强校验 `slot_bytes==page_bytes` 与池容量（`page_manager.cpp:45-63`；池名函数 `vram_pool_names.hpp:40-43`）。
- `PageTable` 三映射并存：host `vector<int32_t> phys`、`bt_host`、设备 `bt_dev[2]`，加 `bt_active/bt_event[2]/bt_dirty`；**PTE 仅 int32 页号，无 generation/flags/kind**（`page_manager.hpp:99-121`）；表 buffer 自 `w4_control` Arena 分配（`page_manager.cpp:92-104`）。
- `flushBlockTableAsync` 选 `1-bt_active`，target 未完成时**当前实现 `eventSync` 阻塞 host**（`:451-455`），H2D 后**立即**切 `bt_active`（`:460`）。
- kernel 消费：每层 QSA `cowTouchPage→appendTokens→waitCopies()`（层内 host 阻塞，`qwen4_qsa.cpp:56-61`）→flush→`gpu_event_wait_compute(bt_event)`（`:62-64`）→传设备指针（`:65`）；MTP 同款 `qwen4_mtp_gpu_qsa.cpp:20-23`。
- 淘汰 `evictVictim` 只选 `Active`、LRU，Loading/tentative/pin-tail 保护（`page_manager.cpp:235-254`）；有 host 槽则 compute marker→copy wait 排序后 D2H（`:269-274`），置 Loading+`copy_to_host`+beginSpill，**逻辑映射立即清空**（`:293-296`），D2H 完成才写 `cold_index_` 并 `releaseSlot(ev)`（`:619-641`）；无 host 槽则 drop+`evictions_dropped`（`:301-308`），上游以 `PageCopyKind::MISS` 回填（`page_manager.hpp:75-80`；`page_manager.cpp:521-526`）。
- 分配 free_list→驱逐+`pollCopies`+有界退避，失败计 `alloc_failures`（`page_manager.cpp:311-360`）；`waitCopies` 为阻塞（`:659-666`）；物理页五态 `Free/Active/Loading/HostCold/Retiring`（`page_manager.hpp:250-264`）。
- `ICopyBackend` 异步拷贝/event/stream 抽象（`engine/kv_page_store.hpp:49-99`）；`HostPageStore` 定长 host 冷槽、**只是 cache 非 canonical**（`:127-151`）；`VramLeaseBroker` 是 engine 策略与 `VramManager` 的薄封装（`engine/vram_lease.hpp:32-95`）。

### 2.3 SessionState 整块 lease（GDN/indexer/PLE/MTP，阶段 2 口径）

- 每 QSA 层一个 `QsaLayerState`：`idx_raw_dev+idx_pools_dev` 合一个 `w4_indexer_L<layer>` slot（`session_state.hpp:136-157`；`session_state_alloc.cpp:43-56`）；每 GDN 层 `state_dev+conv_dev` 合一个 `w4_gdn_L<layer>` slot（`session_state.hpp:159-170`；`session_state_alloc.cpp:58-71`）；PLE 一个 `w4_ple`；MTP 每 block 两 slot（`session_state.hpp:172-217`；`session_state_alloc.cpp:73-109`）；一次性 zeroBuffer（`:111-128`）。
- 整块 spill：alloc host→marker 排序→`store_from_device` 整块 D2H→deactivate/markDirty/beginSpill→**`eventSync` 冷边界阻塞**（`:289`）→poll→`releaseSlot(0)`（`session_state_alloc.cpp:265-300`）；resume 反向且同样 eventSync（`:302-327`）；`spillSessionState/resumeSessionState` 逐块循环（`:329-456`）。
- `spillColdIndexers(active_ids)` 仅对非活跃 session 会话级整块 spill；“never a per-token page move”，活跃长上下文 indexer 优先常驻（`session_state_alloc.cpp:458-491`；`session_state.hpp:323-337`）。
- 每层 host mirror 下载：QSA `downloadSync(reqs,5)` 含 K/V host cache（`qwen4_qsa.cpp:266-285`，调用 `:279`）；GDN 下载 ssm/conv_hist/out（`qwen4_gdn.cpp:105-125`，调用 `:124`）；host 层循环 `qwen4_forward.cpp:72-133`；其它站点 `qwen4_moe.cpp:32,69`、`qwen4_ple.cpp:94`、`qwen4_forward.cpp:88`，token 边界 lm_head `qwen4_forward.cpp:162-167` 保留。
- 运行时接线：`engine_runtime.cpp:491-526` 建 PageManager（`page_tokens` 取 `ll.attn.page_tokens`，`:498`；`active/host_cold=kv_pages`，`:502-503`）与 SessionManager；统计仅 JSON 导出（`:830-847`）；shutdown 顺序 `:852-864`。

### 2.4 预算规划（容量只能运行时推导）

- `memory_info()` 失败即初始化失败（`engine_runtime.cpp:321-326`）；`planningUsableBytes(free,total)` 以 MI50 校准 headroom 比例随 total 缩放，free 为硬上界（`engine/vram_plan_builder.cpp:31-58`）；`kMi50TotalBytes=17,163,091,968`/`kMi50CeilingBytes=16,635,482,079` 仅后端报不出 total 时的回退校准，**不是模型几何或 sizing 魔法数**。
- `VramPlanParams`：reserve 默认 512 MiB、`max_sessions=8`、`kv_pages_per_layer`、`expert_slots_per_layer`、workspace 256 MiB、staging 64 MiB、mtp tentative（`vram_plan_builder.hpp:34-87`）；固定小计与 `remaining`（`vram_plan_builder.cpp:238-250`）；专家槽自动预算（`:269-309`，仅保留 ≥ `moe.top_k` 正确性下限 `:261-264,298-303`）；KV 页数由剩余预算/每页字节推导（`:312-339`），发射 `w4_kv_L*` 池（`:355-362`）；最终 `pool_total+reserve<=usable` 校验失败则零分配（`:365-373`；`vram_manager.hpp:44-48`）。
- 过渡默认 `kv_pages=max(2,2*max_logical_pages)`（`engine_runtime.cpp:354-356`）是过供给经验值，阶段 2 由 §3.4 公式替代。
- 禁止回潮：旧 `max(top_k*2,4)=16`（`engine_runtime.cpp:357-363` 复盘：曾致 compat 闲置约 5.66 GiB、20fwd 2,292 次驱逐、5.70 GiB 重复 H2D）；旧“约 138 槽/层≈10.74 GiB”估算（SYNC-20261228:17）；把 16GB/产品名 32GB 当输入（VMM §1 规则 2、§8.7）。

### 2.5 测试与同步基线

- 2026-12-28 复跑 `bash memory/tests/run_tests.sh`：**test_vram_manager 59 checks + test_vram_residency 55 checks OK**；g++17 CPU、无 GPU/flock。
- **POC 已落地（同日，未跟踪）**：`pocs/state_paging/`（`include/si_state_paging/{page_types,vram_page_pool,device_page_table}.hpp`、`src/{vram_page_pool,device_page_table}.cpp`、`tests/{mock_backend.hpp,test_state_paging.cpp}`、`run_tests.sh`、`README.md`）；实跑 **11 个测试组、191 checks OK**（`docs/reports/state-paging-poc/TEST_LOG.txt`）。
- 同步基线：`host_syncs` 10629/20fwd=531.45/fwd（async demand 口径 6162），分桶 `[other 502, chain 5640, token 20, demand 4467, …]`；W5 VRAM 回 **90,603,520 B**（容差 +256 MiB；W9 口径 88,506,368 B 为驱动底噪差异）；cleanup events=140、W7 `events_live=323` 同时刻基线；20fwd ids/text 零漂移；约 2.3–2.5 TPS（SYNC-20261228 §8；Brief §2）。

### 2.6 旧口径 superseded 对照

| 旧口径 | 处置 | 继续有效的冻结契约 |
|---|---|---|
| VMM §8.4 块表为 `int32` 双缓冲、`phys/bt_host/bt_dev` 三映射、“16-token”举例 | **superseded（表结构）**：升级 16B `Pte` + 双代际（§4.4）；`page_tokens` 运行时化（现状已做到，`engine_runtime.cpp:498`） | HostPageStore 冷层定位、LRU 保护规则、D2H marker 排序、fence 回收、COW 事务语义（§8.4 其余） |
| VMM §8.6 + §3.1 `RecurrentStateSlots/IndexerCache` “session×整块 slot + 整块 host mirror/spill” | **superseded（整块粒度）**：阶段 3 页池化 + 设备页表（§8 阶段 3）；整块路径保留为冷会话降级 | session/layer 归属标签；“活跃长上下文 indexer 常驻、热路径不逐页迁移”原则（`session_state.hpp:323-337`），由 `05` 落为保护集 |
| VMM §8.1/8.2/8.3/8.5/8.7 与 §1–§7 | **不 supersede**：`VramPagePool` 是 `VramManager` 之上策略层（§4.1）；专家 host canonical 归 `02` | 唯一分配点、独立 memory 库、后端可替换、lease/fence/统计、验收基础项 |
| SYNC §4.3 状态机/event 池硬约束 | **继承**：页池/页表同纪律（只淘汰 READY&&refcount0&&!保护；LOADING 不可覆盖；event 复用；fence 防 UAF；fail-closed） | 逐点同步清单归 `04` |

建议在 VMM-20261227.md §8.4/§8.6 标题下追加：“**【阶段 2 过渡口径，2026-12-28 起被 `docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md` §2.6/§4 取代；§1–§7、§8.1–8.3、§8.5、§8.7 冻结契约继续有效。】**”（由文档协调线落笔，本任务不改该文件。）

---

## 3. 分层模型

### 3.1 HBM 三区 + 控制/工作区（唯一物理分配点：`VramManager`+`IMemoryBackend`）

```text
A. 固定 resident 区（非专家参数，不分页不置换，D-003）
   embedding/attention·GDN·QSA 投影/shared expert/router/norm/lm_head/HC/PLE 小投影·门控·conv/MTP 固定权重
   池：static_weights(Arena)；启动常驻。
B. 专家 segment pool（粗粒度段，独立 class；本文只划边界，设计归 02）
   w4_expert_gate/up/down_L<layer> FixedSlot；段=一专家 gate/up/down 连续字节；双缓冲段表+预测预取；
   不做细粒度虚拟页表、不依赖硬件 VMM；host expert tier 为 canonical（VMM §8.5）。
C. 运行时状态 page pool（软件虚拟分页，本文主责；统一机制 VramPagePool + DevicePageTable）
   C1 KV 页（w4_kv_L<layer>，已页化） C2 Indexer 页（raw/pooled keys/scores/cells，待页化）
   C3 GDN 页（SSM state+conv，待页化） C4 PLE/MTP 状态页（hist ring/h_next/residual/COW）
D. 控制/工作区（不参与淘汰）：workspace_activations、upload_staging、w5_compat_scratch、
   w4_control（PTE 双缓冲/段表/slot_map）、w4_mtp_tentative（COW 影子）。
```

- A 区不得进入页池/被 LRU 淘汰；B 区 `PageKind` 枚举**不含专家**，两套淘汰与代际机制解耦；“统一”指统一账本/后端/状态机/统计，不是把异质页强塞同一 `PoolSpec`——一个 `VramPagePool` 实例绑定一个物理 class 池（必要时一个 layer），跨 class 预算由 engine 策略层 `StatePagePoolGroup` 协调（`05`）。
- 池名现状：`w4_kv_L<layer>`（`vram_pool_names.hpp:40-43`）、`w4_gdn_L<layer>`（`:47-49`）、`w4_indexer_L<layer>`（`:52-54`）、`w4_ple`（`:57`）、`w4_indexer_mtp`/`w4_mtp_state`（`:60-61`）；池规划见 `vram_plan_builder.cpp:142-187`。

### 3.2 Host tier：canonical 与 cache 必须分开

| Tier | 内容 | 权威性 | 写回语义 | 接缝/现状 |
|---|---|---|---|---|
| HBM | A/B/C/D | 专家段与可变状态均为工作副本 | 脏页淘汰前 writeback；clean 可 drop 重载 | `VramManager` 唯一账本 |
| Host 内存 | ① 专家 GGUF/quant 源字节；② KV `HostPageStore`；③ GDN/indexer/PLE/MTP host backing | ①**canonical**；②③**writeback/冷存 cache，非 canonical** | 仅 dirty 页需 D2H 且完成后才能复用 HBM 页；clean 页可直接 drop | `types.hpp:187-197`；`kv_page_store.hpp:127-151`；`session_state_alloc.cpp:265-327` |
| 磁盘/NexusDB | 超长上下文冷数据、会话持久化、权重源 | 可变状态最终持久层（协议归 `05`/NexusDB 线） | host cache 满/卸载时落盘；缺失走 `MISS` 回填 | `page_manager.hpp:79`；`page_manager.cpp:521-526` |

规则：专家 host canonical 与状态 host 副本不可混谈（VMM §8.5 vs 本文）；host 冷槽容量属 host 内存预算、不占 HBM `BudgetPlan`，但必须分别报告 `host_cold_used/capacity`，防止静默 drop 引发 MISS 风暴；A 区权重无 host writeback 语义；冷层 I/O 一律 copy stream + event，不得进入当前 token 关键路径（Brief §3、`04`）。

### 3.3 磁盘 / NexusDB 冷层边界

页池只认识 `HostBacking` 与 `PageCopyKind::MISS`；`memory/` 与 `VramPagePool` 不得 include NexusDB/磁盘客户端。engine 策略层（`05`）把 `MISS` 映射到 NexusDB：KV 按 `(session,layer,logical_page)`、indexer 按派生关系重建/取回、GDN 按 `(session,layer,kind)` 持久化。冷页回填必须携带逻辑 key 与版本，经同一 fence/代际校验进入新 generation，禁止旧版本冷页装入新 PTE（§5.2）。

### 3.4 容量推导（禁止魔法数）

1. `memory_info()` 得 `free,total`（`backend.hpp:20-23`）；`usable=planningUsableBytes(...)`（`vram_plan_builder.cpp:43-58`），`reserve=VramPlanParams.reserve_bytes`（默认 512 MiB，`vram_plan_builder.hpp:38`）。
2. `buildModelLayout(spec,max_positions)` 给每层 `kv_page_bytes`、`gdn_state_bytes+gdn_conv_bytes`、`indexer_total_bytes`、PLE/MTP 字节与 `max_logical_pages`（`session_state.hpp:106-130`；`vram_plan_builder.cpp:69-71`）。
3. 固定小计与 `remaining` 按 `vram_plan_builder.cpp:238-250`；专家预算按 `:269-309`。
4. **C 区页池预算（阶段 2/3 新公式，替代整块 slot 口径）**：

\[
\mathrm{budget}_c = \mathrm{remaining} - \mathrm{expert\_total} - \sum_{c'\ne c}\mathrm{reserved}_{c'} - \mathrm{headroom}_c,\quad
N_c=\left\lfloor \mathrm{budget}_c/\mathrm{page\_bytes}_c\right\rfloor,\quad
\mathrm{pool\_bytes}_c=N_c\times\mathrm{page\_bytes}_c
\]

   `page_bytes_c` 全部来自运行时 `ModelLayout`/`PageManagerConfig`（KV 公式 `page_manager.cpp:39-41`；GDN/indexer 拆分粒度见 §10-Q3）；`headroom` 为显式配置（新增 `VramPlanParams` 字段，默认值评审后写入，禁止硬编码 138/16GB/top_k*2）。多 class 共享 `remaining` 时按“先保当前 token KV 与活跃 GDN 下限、再 indexer、剩余给可冷存 class”的优先级（`05` 定稿）；`N_c` 低于最小工作集即 fail-closed（同 `vram_plan_builder.cpp:325-329`）。
5. 总和 + reserve ≤ usable 由 `VramManager::init` 最终校验，失败零分配（`vram_plan_builder.cpp:365-373`）。
6. 运行时不热路径 `hipMalloc`：启动按 `max_sessions/max_positions` 预分配；未来扩缩容只在低频控制面从预留 headroom 申请并计同一账本（§10-Q6）。
7. 明令禁止：`138`、`top_k*2` 最小槽位默认（仅保留 ≥ 运行时 top_k 的正确性校验）、把 16GB/17,163,091,968 当 sizing 输入（仅 backend 报不出 total 的测试回退校准）、写死 40 层/256 专家/hidden 2048/`i%4!=3`（SYNC §5；`00` P3）。

### 3.5 与现有 `Purpose`/池名映射

| 分层 | 现状池 | 页池化后 |
|---|---|---|
| A | `static_weights` | 不变 |
| B | `w4_expert_gate/up/down_L*` | 独立段池（`02`），页池不接管 |
| C1 KV | `w4_kv_L<layer>`（slot=KV 页） | `VramPagePool(Kv)` 逐页 lease（现状已如此，`page_manager.cpp:180-191`） |
| C2 Indexer | `w4_indexer_L<layer>`（slot=session 整块） | 阶段 2 起 `VramPagePool(Indexer)` 共享页池；旧池保留一个迁移版本 |
| C3 GDN | `w4_gdn_L<layer>`（slot=state+conv 整块/session） | 阶段 3 起 `VramPagePool(Gdn)`；整块池降为冷会话路径 |
| C4 PLE/MTP | `w4_ple`、`w4_mtp_state`、`w4_indexer_mtp`、`w4_mtp_tentative` | 阶段 3 后 `Ple/Mtp` 页化；COW 仍走 commit/rollback 代际 |
| D | `w4_control`、workspace、staging、compat scratch | 不页化；PTE 双缓冲与页代表从 control 池/专用控制池分配 |

---

### 3.6 NexusDB vram-engine 分层、单一权威与 C ABI 边界（2026-12-28 架构决定；PR #6 整改后）

最终分层（**单一逻辑页/三级 tier/放置/驱逐权威 = NexusDB vram-engine（Rust）**；memory 库收敛为 HBM/device adapter）：

- **NexusDB vram-engine**（Rust，PR #78，`src/vram_engine/`，C ABI `include/nexusdb_vram_engine.h`，`si_vram_*`）：统一虚拟页表/逻辑页、HBM↔Host RAM↔NexusDB page store 三级 tier manager、UlaCache 式跨层页关联 / lease / generation / COW / savepoint / 驱逐策略、配额，以及统一 `ResidencyCatalog/ObjectDesc`（见 §3.7）。**它是唯一权威**，向下只经纯 C 可注入 vtable `si_vram_backend_ops_t`（`allocate/deallocate/read_slot/write_slot/begin_copy/poll_fence`）调用设备侧槽操作。
- **shallow-infra-memory**（C++，本库，只执行）：`IMemoryBackend` 原始 alloc/H2D/D2H/memset_device/event/device ptr + `VramPagePool`（**纯物理匿名 HBM 页池**，含页代际但不含 PageKey/findPage/LRU/驱逐/session 保护集）+ `DevicePageTable`/`SegmentTable`（active device PTE / segment 双缓冲发布）+ 唯一 `MemoryInstance`/`VramManager` 物理账本（pool 0 单一 Arena lease）+ **薄 `VramBackendAdapter`** 实现 `si_vram_backend_ops_t` + 纯 C ABI v0.1.0（`si_memory_*`/`si_page_pool_*`/`si_page_table_*`/`si_segment_*`）。
- **删除第二套权威**：旧 `tier_store.hpp`（`ITierStore`）、`page_backing_store.hpp`（`IPageBackingStore`）、`residency_catalog.hpp`（`IResidencyCatalog`）已从本库删除；这些概念/接口的唯一实现与 C ABI 在 NexusDB vram-engine 侧（`si_vram_engine_*` / `si_vram_catalog_*` / `si_vram_*desc`）。本库仅原样 vendored `nexusdb_vram_engine.h` 并以静态断言对齐 `Pte`/kind/flags/tier/`si_vram_backend_ops_t`/`TierPlacement`/`ObjectDesc` 布局（`docs/design/09` §1/§6）。
- **接口与调用边界**：控制面（token 边界/预取/驱逐决策）由 NexusDB vram-engine 经 `si_vram_*` 驱动；本库 `VramPagePool` 无 FREE 页时直接失败，不自行驱逐。`VramPagePool`/`DevicePageTable`/`SegmentTable` 的物理显存全部来自唯一 `VramManager` pool 0 的 lease（禁止绕过 manager 直接 `device_alloc`）；设备表清零/代际更新一律经 `backend->memset_device` / checked H2D + event，**禁止 CPU 直写 device 指针**。热路径（每 token GPU kernel）只读 device 指针（`VramPagePool::deviceBase()`/`deviceGenerationTable()`、`DevicePageTable::activeTable()+activeGeneration()`），**禁止 per-token SQL / JSON / Vec 反序列化 / WAL fsync / `si_vram_*` 控制调用**。

**Host RAM tier 与 `ulimit -l`（约 8 MiB）**：大 RAM backing 用 pageable backing / page cache（由 NexusDB vram-engine 经 adapter `host_alloc(pageable)` 管理），禁止整块 `mlock`；仅保留小 pinned staging ring（默认预算 4 MiB < 8 MiB）做 H2D/D2H bounce copy；GTT 作为待验证备选。跨层页表/双缓冲 generation/fence/失败模式沿用 §4/§5：HBM 页代际 ABA 校验、`event_query<0` fail-closed、未映射/陈旧 fail-closed。

**实施分期**：第一阶段打通 HBM↔host RAM adapter（`VramBackendAdapter` + `si_vram_backend_ops_t`）+ HBM 物理层/设备 PTE/segment 与 ABI v0.1.0，不做 NVMe 热路径/per-token 调度；第二阶段由 NexusDB vram-engine 接 NexusDB page store（Store tier）冷页按需存档，写入/驱逐在 token 边界批量完成。

### 3.7 统一 `ResidencyCatalog / ObjectDesc`（权威位于 NexusDB vram-engine）

对象类别/映射/策略/tier 与 `ObjectDesc`（`object_id/session_id/layer/expert`、`object_class`、`mapping_kind`、`policy` 位、`quant`、`alignment/element_bytes/logical_bytes`、`generation`、`ulacache_group`、`tier_mask`、`hbm/host_ram/store` 三个 `TierPlacement`）的权威定义与实现均在 **NexusDB vram-engine**（`si_vram_object_desc_t` / `si_vram_tier_placement_t`，见 vendored `nexusdb_vram_engine.h` 与 `si_vram_*` ABI）。本库不再定义 C++ `TierPlacement`/`ObjectDesc`/`IResidencyCatalog` 副本；仅以静态断言校验布局一致（`TierPlacement` 32B、`ObjectDesc` 168B、`si_pte_t`↔`si_vram_pte_t`、kind/flags/tier 数值）。

| ObjectClass | 对象 | MappingKind | 默认 policy | tier |
|---|---|---|---|---|
| `ModelParamResident` | 非专家参数（NexusDB 从 NVMe/extents/page store 迁入 RAM/HBM；固定常驻区 extent/region 映射） | `ExtentMap` | `pinned` | HBM（可选 RAM 后备） |
| `ExpertParam` | 专家块（quant 对齐粗粒度段） | `SegmentTable` | `segment_prefetch` | HBM + RAM（冷源 NexusDB page store） |
| `RuntimeState` | KV / GDN / indexer / MTP 虚拟页（per-session/layer） | `PageTable` | `page_lru + UlaCacheLinked`（可 `persistent`） | HBM ↔ RAM ↔ NVMe |
| `LookupTable` | PLE 等大查找表 | `HostMmap` | `host_mmap_cached`（+`UlaCacheLinked`） | host mmap/page cache/CPU lookup，不强制整表 HBM |

## 4. 新组件契约（命名与语义以已落地 POC 为冻结基准）

> POC 命名空间 **`si::state_paging`**（`pocs/state_paging/include/si_state_paging/`）；产品化迁入 `memory/` 后可保留或改 `si::memory::paging`（`05` §10.4），但类名/字段/方法语义不得静默变更。POC 是独立原型；与生产 `VramManager` 的接线结论见 §4.1，兼容/ABI/单实例/Clevis 要求见 §4.6。

### 4.1 与 `memory::VramManager` / NexusDB vram-engine 的关系（整改后结论）

**结论：逻辑页/放置/驱逐策略的唯一权威是 NexusDB vram-engine（Rust）。本库 `VramPagePool` 只是纯物理匿名 HBM 页池（无 PageKey/LRU/驱逐/session 保护策略）；物理页来自进程唯一 `MemoryInstance` 持有的唯一 `VramManager` pool 0 lease。POC `si::state_paging` 仅保留为历史原型，不再作为产品权威。**

1. 唯一物理分配点：`MemoryInstance::create` 建立单一 Arena 池 `device_arena`；`VramPagePool`/`DevicePageTable`/`SegmentTable` 与 `VramBackendAdapter` 的 HBM slot 全部从 pool 0 `alloc_in_pool` 取对齐 lease，禁止绕过 `VramManager` 直接 `device_alloc`。
2. `VramManager` 只做物理 arena/lease/refcount/fence retire/generation/Stats 与单实例守卫（构造即占计数，第二实例抛 `std::logic_error`）；不承载逻辑页身份或驱逐策略。
3. 分配/放置/淘汰/预取由 NexusDB vram-engine 经 `si_vram_*` 决策，经 `VramBackendAdapter` 执行 HBM↔HostRam 的 slot alloc/free、read/write_slot 同步控制面拷贝与 `begin_copy/poll_fence` 异步拷贝；`VramPagePool` 的物理页无 FREE 时返回失败，绝不自行偷页/驱逐。
4. 设备表发布链：`DevicePageTable`/`SegmentTable` 双缓冲 + `publishAsync`（event_create→h2d→event_record）+ `commitGeneration(compute_fence)`，表初始化/清零一律经 `backend->memset_device`，generation 递增经 checked 4B H2D；任何 CPU 直写 device 指针被禁止（测试用 `PROT_NONE` guard 验证）。
5. 不得创建第二套 event 池：所有组件经同一 `IMemoryBackend` 与 copy stream 取/建 event；自有 copy event 由对象在完成/失败/shutdown 时销毁（计入 `owned_events`/`events_live`）。

### 4.2 标识与 POD（`page_types.hpp`）

```cpp
namespace si::state_paging {
enum class PageKind : uint32_t { Kv=0, Indexer=1, Gdn=2, Ple=3, Mtp=4 }; // :13-19（顺序冻结）
struct PageKey { uint32_t session_id, layer; PageKind kind; uint32_t logical_page; }; // :23-34
enum class PageState : uint8_t { Free=0, Reserved, Loading, Ready, InUse,
                                 Pinned, Spilling, Evicting, Count };     // :42-52（8 态，含 Spilling）
constexpr uint32_t kInvalidPage = 0xFFFFFFFFu;                            // :67
constexpr uint32_t kPteValid=1u<<0, kPteDirty=1u<<1,
                   kPteLoading=1u<<2, kPtePinned=1u<<3;                  // :70-73
struct alignas(16) Pte { uint32_t phys_page; uint32_t generation;
                         uint32_t flags; uint32_t kind; };               // :81-87，static_assert 16B
Pte makePte(uint32_t phys, uint32_t gen, uint32_t kind, uint32_t flags); // :89-97
}
```

`PageKey` 四字段全等比较（`:29-33`）；同一池内 key 唯一，不同 kind/layer 分属不同池实例，PTE 仍冗余写 `kind` 供设备侧校验。任务书要求的七态（FREE/RESERVED/LOADING/READY/IN_USE/PINNED/EVICTING）是 POC 八态的子集；`Spilling` 是显式 D2H 写回子态（对应 `ResidencyState::Spilling`），`Evicting` 是 fence 回收态。

**与 `memory::ResidencyState` 映射**：Free↔Free；Reserved↔Reserved；Loading↔Loading；Ready↔Ready；InUse↔Active；Pinned↔Pinned；Spilling↔Spilling；Evicting↔Evicting（reap 后 Free）。

### 4.3 `VramPagePool`（`vram_page_pool.hpp` / `.cpp`，POC 已实现）

配置与统计：`PagePoolConfig{num_pages, page_bytes, alignment=256}`（`:33-37`，`page_bytes` 必须为 alignment 整数倍，`vram_page_pool.cpp:24-26`）；`PageInfo{phys,state,key,generation,refcount,pinned,dirty,lru_step}`（`:39-48`）；`PagePoolStats` 含八态计数、`alloc_calls/evict_calls/evicted_dirty_drops/generation_bumps/load_calls/spill_calls/retire_calls/live_bytes/owned_events`（`:50-68`）。

| 方法（POC 签名） | 语义与关键约束（证据） |
|---|---|
| `init(cfg, backend, copy_stream, err)` / `shutdown()` | 经 `device_alloc` 分配连续 arena（`num_pages*page_bytes`）与设备页代际数组 `uint32[num_pages]`（`vram_page_pool.cpp:28-45`）；shutdown 释放自有 event 与两块设备内存（`:55-79`） |
| `allocPage(key, EvictedPage* out=nullptr)` | 先取 Free；否则 `chooseVictim`（**仅 Ready && refcount==0 && !pinned && !sessionProtected && 无 event/fence**，`:121-140`）；无合法受害者返回 `kInvalidPage`，**绝不偷 InUse/Loading/Pinned/Spilling/Evicting**；命中后 `resetPageForAlloc`：`generation+=1`、H2D 代际字、清状态（`:142-181`） |
| `findPage(key)` | host 线性查 key→phys（POC 仅控制面/测试，`:183-189`）；kernel 不走它 |
| `beginLoad(phys,src,bytes)` | Reserved/Ready→Loading，copy stream H2D，自有 event（`:191-212`） |
| `beginSpill(phys,dst,bytes)` | **仅 Ready && refcount==0 && !pinned && 无 event/fence** →Spilling，D2H，自有 event（`:214-234`） |
| `acquire(phys)` / `release(phys)` | Ready→InUse（refcount=1）；InUse 内重复 acquire 加引用；release 归零回 Ready/Pinned（`:236-261`） |
| `releaseAfter(phys, fence)` | 必须 InUse；refcount 归零后 pinned→Pinned，否则→Evicting 并绑定**调用方拥有**的 fence（池不销毁 fence，`:263-277`） |
| `retire(phys, fence)` | 无引用 Ready 页显式退役到 Evicting（`:279-288`） |
| `markDirty / pin / unpin / setSessionProtected(sid,on)` | dirty 标记；Ready→Pinned、InUse 可 pin；session 级保护参与受害者选择（`:290-320,107-119`） |
| `poll()` | Loading event ready→Ready；Spilling ready→Ready 且 `dirty=false`；Evicting 在 fence 为空或 ready 时→Free 并清 key；返回迁移数（`:322-355`） |
| `deviceBase()/pagePtr(phys)/deviceGenerationTable()/pageInfo/pageState/stats/inFlightCopies/chooseVictim` | 设备指针与只读观测（`:81-95,357-404`） |

**必须向产品化补齐的两点（POC 边界，不得误读为已完成）**：

1. **脏页驱逐顺序**：POC 的 `allocPage` 选中受害者后立即复用，脏页只计 `evicted_dirty_drops`（cache-drop 语义，`vram_page_pool.cpp:168-178`，测试 `testEvictionRules` 断言该计数）；生产中**脏页必须先 `beginSpill`（D2H）→`poll` 完成清 dirty→`releaseAfter/retire(fence)`→`poll` reap 后才能被新 key 复用**（机制已由 `testSpillLoadRoundtrip`/`testFenceRelease` 覆盖，策略编排归 `05`）；clean 页可直接 retire/drop。
2. **`live_bytes` 口径**：POC `stats().live_bytes` 是 arena+代际数组的**已分配预留字节**（`vram_page_pool.cpp:402`）；产品化必须同时与 `VramManager::stats()`  lease 字节对账（§6 守恒），shutdown 后两者皆为 0。

### 4.4 `DevicePageTable`、双缓冲与设备侧 lookup（`device_page_table.hpp/.cpp`、`page_types.hpp`）

**表覆盖范围**：一张表覆盖一个 `(session_id, layer, kind)` 的连续逻辑页空间（`PageTableConfig{session_id,layer,kind,num_logical_pages}`，`device_page_table.hpp:33-38`）；现状 KV 每 attention 层每 session 一张（`page_manager.cpp:84-107`），GDN/indexer 阶段 3 同构。

**双缓冲与发布状态机（as-built）**：设备两块 `Pte[num_logical]`（`init` 各 `device_alloc(table_bytes)` 并清零，`device_page_table.cpp:22-33`），各带 host shadow、upload event、publish generation、in_flight 标记；`active_=0/staging_=1`（`:45-46`）。

```text
beginUpdate()  ── 拒绝 pending_commit_；staging 仍 in-flight 先 poll，未完成则拒（rejected_update_inflight）；
                  把 active host shadow 快照到 staging（增量发布），updating_=true        (cpp:96-117)
setPte/clearPte(logical, pte) ── 仅写 inactive host shadow（cpp:119-129）
publishAsync(&ev) ── 校验 updating/无 in-flight/无 pending；H2D staging 设备缓冲（copy stream），
                  event_record；buffer.generation=++publish_count_；pending_commit_=true  (cpp:131-158)
commitGeneration(compute_fence) ── 必须 pending；upload event 未 ready 拒（rejected_commit_not_ready，
                  完成则销毁 upload event）；compute fence 非空且未 ready 拒（rejected_commit_fence_pending）；
                  交换 active_/staging_，active_generation_=新缓冲 generation，committed_count_ 跟进 (cpp:160-195)
poll() ── 非阻塞回收两块缓冲已完成的 upload event（cpp:197-209）
kernel 只拿 activeTable() 设备指针 + activeGeneration()（hpp:67-69）；token 内冻结。
```

**设备侧 lookup（POC 冻结签名，纯设备、无 host、无同步）**：

```cpp
// page_types.hpp:103-118（g++/hipcc 同源；无 HIP 头）
inline uint32_t deviceLookup(const Pte* table, uint32_t num_logical_pages,
                            uint32_t logical_page,
                            const uint32_t* page_generation, uint32_t num_phys_pages,
                            uint32_t expected_kind = 0, bool check_kind = false);
// 失败一律 kInvalidPage：table 空 / logical 越界 / 无 VALID / LOADING /
// phys 越界 / kind 不符 / page_generation[phys] != pte.generation（物理页复用后的 stale ABA）。
```

**三代际分工（重要，澄清任务书早期简化签名）**：

1. **物理页代际 `page_gen`**：`Pte.generation` 在 `setPte` 时由调用方从 `PageInfo.generation`/`deviceGenerationTable()` 捕获；设备侧 `uint32[num_phys]` 是每页当前代际权威值，`deviceLookup` 比对二者，物理页回收复用（gen+1）后旧 PTE 立即失效（测试 `testStaleLookupAfterRecycle`，`test_state_paging.cpp:406-459`）。
2. **表发布代际 `table_gen`**：`DevicePageTable::activeGeneration()` 等于已提交的 `publish_count_`，标识双缓冲版本；由 token 边界 commit 推进，host 控制面/统计/未来表版本校验使用。
3. **lease 代际**：`VramManager` 的 `Lease.generation`（`vram_manager.cpp:362,405`）是生产账本第三层，与页代际同源但不进 PTE。

> 任务书概念签名 `device_lookup(table, active_gen, logical)` 中“`PTE.generation != active_gen` 即失效”的字面规则，与 POC 双代际模型不完全兼容（PTE.generation 是页代际，可能在多次表发布间不变；active_gen 是表发布计数）。**以 POC 六参 `deviceLookup` 为冻结契约**：表版本隔离由“active 指针 token 内冻结 + 双缓冲 commit fence”保证，ABA 由页代际数组保证（更强、且避免每 token 重写全部 PTE 盖表 gen）。若评审要求保留三参形态，可在同头增加内联适配（传 `page_generation=nullptr` 仅做表/边界检查），但**不得删除页代际校验**。

**双缓冲铁律**：① active 缓冲在 active 期间绝不被写；② 有 in-flight upload 的缓冲绝不覆盖（`beginUpdate`/`publishAsync` 双检，拒绝计数见 `PageTableStats`，`device_page_table.hpp:40-49`）；③ `publishAsync` 不切 active，只在 token 边界 `commitGeneration` 交换；④ commit 要求 upload event 与上一代 compute fence 均 ready（fence 未就绪保留旧 active，计 `rejected_commit_fence_pending`，下一边界重试，不做层内 host sync）；⑤ 表 buffer 释放走后端/free（产品化走 control Arena lease + fence，对齐 `page_manager.cpp:128-142`）。

### 4.5 设备侧 kernel 接口约定（细节归 `03`）

kernel 每 token 启动由 host 传 `(const Pte* table, uint32_t num_logical_pages, const uint32_t* page_generation, uint32_t num_phys_pages, uint32_t expected_kind, uint32_t cap, uintptr_t pool_base)`（`activeGeneration()` 一并传，供设备侧调试/未来版本校验）；token 内冻结，不回读 host、不分配、不 sync。物理地址 = `pool_base + phys_page*page_bytes`（池基址产品化取 `VramManager::pool_base`，`vram_manager.hpp:115-117`）。lookup 失败写设备错误字（§6）并 fail-closed，禁止 kernel 内发 CPU 请求或静默读未映射页。

### 4.6 兼容/复用要求（跨仓库 ABI、单实例、Clevis 直连、POC 独立性）

> 本节是与功能设计同等重要的硬约束；与 `05` §10 一致，`05` 负责状态分页落地时的 C ABI 能力清单与迁移步骤，本节冻结 memory 组件侧契约。POC README `pocs/state_paging/README.md:51-69` “Reuse / ABI boundary” 与本节一致。

**4.6.1 `shallow-infra-memory` 必须可被其他模型/GPU 仓库复用（长期稳定 ABI 包）**

- 现状：`memory/` 是静态归档 `libshallow_infra_memory.a`（`memory/build_memory.sh:12,29`；`memory/README.md:3-22`），仅依赖抽象 `IMemoryBackend`（`backend.hpp:28-64`）；后端已有 `extern "C"` 工厂注入先例（`gfx906_memory_abi.h:38`）。
- 长期形态：发布为**独立稳定 ABI 共享库/包**——头文件 + 预编译 `.so`/`.dll` + CMake package（`find_package(shallow_infra_memory)`），或独立 repo；其他模型仓库（Qwen4 之后）与其他 GPU 后端仓库（Vulkan/其他厂商）只依赖该包与各自 `IMemoryBackend` 实现，**不得绑定整个 shallow-infra 仓库或 Qwen4 模型代码**。
- 导出面：纯 C ABI 为主、同版本头文件内联 C++ wrapper 为薄包装；至少覆盖 `VramManager`（`vram_manager.hpp:48-120` 逐个 C 包装）、`VramPagePool`（§4.3）、`DevicePageTable`（§4.4）、`SegmentTable`（专家段表，**当前代码库尚不存在**，仅预留 ABI 编号/版本槽，布局归 `02`，不在本文定义）。
- C ABI 规则：不跨边界传 C++ 类/STL/异常/`std::function`（`poll_reap` 的 predicate 回调 `vram_manager.hpp:84` 须包成函数指针 + `void* user_data`）；一律不透明句柄（`si_vram_manager_t*`/`si_page_pool_t*`/`si_page_table_t*`）+ POD；每个函数表/结构体首字段 `abi_version`+`struct_size`；`SI_API` 显式可见性，Linux soname/符号版本化、Windows `.dll` 导出表一致；C++ API 仅为同版本 inline wrapper，ABI 稳定性以 C 符号为准。
- 无关性门禁：包内头文件不得出现 `ModelSpec`、Qwen4 层名、`w4_*` 池名、HIP/ROCm 头；模型几何以 POD `StateLayout`/`BudgetPlan` 经 `init_from_layout`（`vram_manager.hpp:51`；`types.hpp:106-129`）传入；换卡只换 backend 实现（`memory/README.md:24-26`）。

**4.6.2 单进程唯一 `VramManager` 实例（禁止插件各链一份导致账本分裂）**

- 现状风险：standalone engine 静态链接 `.a`（`engine/build_engine.sh:51,69`）；Clevis 插件把 `memory/src/*.cpp`（`build_clevis_plugin.sh:59-66`）与 `engine/*.cpp`（`:72-85`）**直接编译进同一个 `.so`** 并链接（`:94-102`），`-fvisibility=hidden`（`:51,:94`）使符号不跨插件共享，构建脚本自检“only the two C entry points”（`:106-109`）。当前单插件内由 `EngineRuntime` 持有唯一实例（脚本注释 `:53-57`；构造点 `clevis_plugin_entry.cpp:353`，入口宏 `:566`），但**同一 Clevis 进程若加载多个模型插件，每个 `.so` 内嵌一份 VramManager/预算/lease/event 池，账本与配额分裂、互相不可见，且可能对同一设备指针重复记账**。
- 强制规则：① 每进程**有且仅有一个** `VramManager`，由宿主/`EngineRuntime` 在加载任何插件前创建并 `init_from_layout`，生命周期覆盖全部插件，所有插件卸载后才 `shutdown`；② KV/indexer/GDN/PLE/MTP 页 lease 与专家段 lease、PTE/代际表/control Arena 一律从该实例的 `alloc_slot/alloc_in_pool/alloc` 取得（`vram_manager.hpp:64-70`），`PageManager/SessionManager/VramPagePool/DevicePageTable` 只持注入的后端/池句柄，**禁止 `new VramManager` 或静态构造第二份**；③ 插件经共享库导出的 `si_vram_manager_get_instance()` 或 Clevis 加载期注入的 memory ABI 函数表取得同一不透明句柄，`.so` 动态链接共享库，禁止 `--whole-archive` 复制内存库；④ 启动自检枚举已加载模块的 memory ABI 版本、实例指针与 `pool_base`，不一致或多实例即 fail-fast；⑤ 插件卸载前释放全部 session/层表与 lease，宿主随后 `poll_reap/reap_all`（`vram_manager.hpp:84-85`）并核对 `stats()`（`:119`）池 used=0、event 归零再 shutdown。CPU 单测/POC 每用例独立实例属测试隔离例外，不构成产品多实例许可。
- 收敛步骤：阶段 1 抽出共享库（standalone 暂留 `.a`）；阶段 2 插件改 `NEEDED` 动态链接并删除 `memory/src/*.cpp` 内嵌编译；阶段 3 单实例注入 + 加载期自检 + 卸载审计（与 §8 阶段对齐，`05` §10.2 给状态侧细则）。

**4.6.3 Clevis：加载期校验 + 插件纯 C ABI 函数表直连（热路径绕过 HostApi/bincode）**

- 现状：插件暴露 11 个 RPC 方法（`info/state/reset/begin_step/end_step/step/kv_tentative/hip_info/nexus_map_attach/nexus_map_detach/upload_complete`），走 Clevis in-process **bincode** 传输（`clevis_plugin_entry.cpp:4-8`）；ABI v6 descriptor + bincode runtime、HostApi v11（`:17-19`）；`HostApi` 272 字节、`invoke` 位于 offset 8、bincode 1.3.3 Fixint（`plugins/common/cpp/clevis_plugin.hpp:97-105,175-180`）；`PluginApi` 64 字节（`:152-159,174-176`）；manifest concurrency=2，插件内 mutex 串行化（`clevis_plugin_entry.cpp:14-15`）。
- 目标形态：加载期（descriptor/create 校验阶段，`clevis_plugin.hpp:154`）校验 ABI_VERSION、HostApi 版本、`PluginDescriptor/PluginApi` 结构尺寸（在现有 `static_assert` 编译期口径上加运行时 `struct_size`）、memory C ABI 版本与函数表完整性，任一不符拒绝加载；校验通过后宿主缓存插件导出的**版本化纯 C ABI 函数表**（首字段 `abi_version/struct_size`，后续函数指针；形态参照 backend 的 `extern "C"` 工厂），同进程热路径**直接函数调用，跳过每次 `HostApi::invoke` 的 bincode 编解码与中转**；反向宿主把 §4.6.2 唯一 memory 实例函数表在加载期注入插件。
- **热数据面直连（无序列化、无堆请求缓冲）**：`deviceLookup` 全部实参（PTE 指针、`activeGeneration()`、逻辑页、页代际数组、容量/kind）；`pool_base`/PTE/页设备地址；lease 热操作 `retain/release/release_after/pin/unpin/generation`（`vram_manager.hpp:73-112`）；异步拷贝与 fence `begin_load/begin_spill/poll_reap/poll_transitions`（`:84,98-100`）；表发布 `beginUpdate/setPte/publishAsync/commitGeneration`（`device_page_table.hpp:76-84`）。
- **低频控制面可保留 RPC/HostApi**：`stats`（`vram_manager.hpp:119`）、几何/配置查询（页大小、页数、池预算）、置换策略参数、session 生命周期通知、错误聚合与日志；POD/字符串、低频，保留跨进程/跨语言/监控采集能力。
- 纪律：C ABI 边界无 STL/异常；直连仍遵守单 owner 线程模型与 event/fence 纪律（§5.4），禁止在 GPU 流内发起阻塞式控制面调用；热路径单次 C ABI 调用相对 bincode `invoke` 的开销对比由 `06` 出数，页表/lease 操作不得成为 `host_syncs` 或 TPS 回退来源。POC 当前仅 C++ API，C ABI shim 为后续步骤（`pocs/state_paging/README.md:65-69`）。

**4.6.4 POC `pocs/state_paging/` 独立性（硬约束）**

- 实测依赖面：仅 `#include "shallow_infra/memory/backend.hpp"`（该头自身只含 `<cstddef>/<cstdint>`，`backend.hpp:15-16`，命名空间起于 `:18`）与自身 `page_types.hpp`、C++ 标准库（`pocs/state_paging/include/si_state_paging/{vram_page_pool,device_page_table}.hpp:23-24`；`src/*.cpp` 仅额外 `<algorithm>/<cstring>`）；**不 include `vram_manager.hpp`/`types.hpp`，不依赖 `engine/`、`plugins/`、模型 spec，无 HIP/ROCm 头**。
- 构建：`run_tests.sh` 用 `g++ -std=c++17 -O2 -Wall -Wextra -Werror`，仅 `-I memory/include` 与 POC 自身 `include/ tests/`，编译两个 `.cpp` + 测试；无 GPU、无 `flock`、不启 llama-server（`pocs/state_paging/run_tests.sh:11-20`）。
- 验收基线：2026-12-28 实跑 **11 测试组 / 191 checks OK**；lift 进共享包或加 C ABI 包装后必须保持全绿且 check 数不得无故减少，新增机制同步加 check；`tests/mock_backend.hpp` 仅服务测试、不进交付库。

---

## 5. 状态机、lease/generation 与 token 边界时序

### 5.1 页状态迁移表（POC 八态；七态为任务书最小集）

| 当前态 | 触发/事件 | 条件 | event/fence | 下一态 | 拒绝路径 |
|---|---|---|---|---|---|
| Free | `allocPage` | 有 Free；否则驱逐 T4 | — | Reserved | 无合法受害者→`kInvalidPage`+`alloc_calls`，不偷保护页 |
| Reserved | `beginLoad` | host 源有效、bytes≤page_bytes、无 event/fence | H2D E_load | Loading | 非 Reserved/Ready 或有在途 event 拒绝（`vram_page_pool.cpp:195-196`） |
| Loading | `poll` 见 E_load ready | event_query==1 | E_load 释放 | Ready | event error 走失败计数，禁止半拷贝页交 compute |
| Ready | `chooseVictim`+`allocPage` | refcount0、!pinned、!sessionProtected、无 event/fence | — | 立即复用（POC drop 语义）；产品化脏页先 T5 | 无候选返回 invalid |
| Ready | `beginSpill` | refcount0、!pinned、无 event/fence、dirty | D2H E_spill | Spilling | 否则 false（`:218-219`） |
| Spilling | `poll` E_spill ready | D2H 完成 | 释放 E_spill | Ready 且 dirty=false（`:334-341`） | 未完成保持 Spilling |
| Ready/InUse | `acquire` | Ready→InUse；InUse 加引用 | — | InUse | 其它态 false（`:239-244`） |
| InUse | `release`/`releaseAfter` | refcount 归零；后者绑调用方 fence | 可选 compute fence | Ready/Pinned；releaseAfter→Evicting | refcount 下溢拒绝；pinned 不退役（`:263-277`） |
| Ready | `retire(fence)` | refcount0、!pinned、无 event | fence | Evicting | 否则 false（`:279-288`） |
| Evicting | `poll` | fence 为空或 ready | 调用方拥有 fence | Free（清 key/refcount/pinned/dirty，`:342-352`） | fence pending 保持 Evicting 且不可分配（测试 `testFenceRelease`） |
| Ready/InUse | `pin` | Ready→Pinned；InUse 仅置位 | — | Pinned/InUse | Loading/Spilling/Evicting/Free 拒绝（`:298-311`） |
| Pinned | `unpin` | — | — | Ready（`pinned=false`） | 未 pin 返回 false |
| 任意 | `shutdown` | 自有 event 释放、arena/gen 表 free | — | 销毁 | 调用方 fence 不由池销毁（`:57-58`）；产品化须先排空 VramManager lease |

### 5.2 lease/refcount、fence 回收与三代际

- 页级 refcount：`acquire/release` 成对；共享/COW 页多引用，归零才可驱逐（`vram_page_pool.cpp:236-261`）。产品化与 `VramManager::retain/release` 成对，两本 refcount 差值由测试断言。
- fence 回收防 UAF：退役一律 `releaseAfter(phys, compute_marker)`/`retire`，`poll()` 在 fence ready 前不回 Free（`:342-352`）；产品化 `poll()` 同时驱动 `VramManager::poll_transitions/poll_reap`（`vram_manager.cpp:457-478,570-586`）。
- 代际递增时机：页代际在每次 `resetPageForAlloc`（`generation+=1` 并 H2D 代际字，`vram_page_pool.cpp:142-156,100-105`）；表代际在每次 `publishAsync`（`device_page_table.cpp:152`）；lease 代际在 `VramManager` 新租约（`vram_manager.cpp:362,405`）与 `commit_speculative`（`:596`）。迟到 copy/event 回调必须携带 `(phys,page_gen)` 并校验同代际，不得作用于新绑定。
- event 归属：池拥有的 copy event 在 `poll`/`shutdown` 释放（`event_owned`）；调用方 fence 归调用方销毁（`vram_page_pool.hpp:115-118`），避免双重释放。

### 5.3 token 边界双缓冲切换时序

```text
compute stream(GPU)      copy stream(DMA)       predictor 线程           host 协调线程(token 边界)
token t 读 active 表 A(G_t)
 deviceLookup(A,page_gen[])
                          D2H 脏页 E_d2h          预测 t+1 页/专家集合      poll(): 推进 E_load/E_spill/E_d2h、reap fence-ready
                          H2D 预取 E_load         （只投有界 delta 队列，    合并 delta 到 inactive shadow B
                                                   不直接碰表/shadow）       beginUpdate(B)→setPte(...)→publishAsync(B)=E_pubB,table_gen=G_{t+1}
 record marker F_t ───────────────────────────────────────────────────────► commitGeneration(F_t)：
                                                                            校验 E_pubB 与 F_t ready；active=B,active_gen=G_{t+1}
 wait E_pubB（流内 eventWaitCompute，非 host sync）◄── 入队
token t+1 读 B(G_{t+1})，旧 A 成为 inactive；其 upload event 已被 compute 消费，可作下一发布目标。
下一 publish 选 A 前 busy 检查：event 未完成或 pending commit 则拒绝/跳过并计 rejected_*，绝不覆盖。
```

要点：① token 内 active 指针/gen/页代际数组冻结；② predictor 不直接写 `DevicePageTable`（§5.4）；③ commit 是 host 侧指针/代际交换，不做全设备 sync；④ copy→compute 用 event wait（`page_manager.cpp:566` 同款），compute→copy 用 marker+copy wait（`page_manager.cpp:269-274`）；⑤ 失败时 `abort`/拒绝 commit，active 保持旧版，设备错误字 fail-closed，禁止读到半更新表；⑥ 每 token 仅边界轮询与 token id 回传（`qwen4_forward.cpp:162-167`），层内 `waitCopies`（`qwen4_qsa.cpp:60`）阶段 2 移除。

### 5.4 线程模型

`VramManager`/`VramPagePool`/`DevicePageTable` 默认单 owner 串行（`vram_manager.hpp:33-36`）；predictor 只投递不可变 `TableUpdate` delta 到有界队列，协调线程边界串行执行 begin/publish/commit；队列满丢弃最低优先级并计 `update_queue_dropped`，不阻塞 compute。若未来允许 predictor 直写 shadow，须 seqlock/双版本 + 独立审核，本版不允许。Clevis 多线程进入时由插件 mutex 收口（`clevis_plugin_entry.cpp:14-15`），C ABI 直连表同样要求调用方遵守该单 owner 纪律（§4.6.3）。

---

## 6. 设备侧 lookup 与数据面契约

1. kernel 只读 `activeTable()` 指针、`activeGeneration()`、页代际数组与池基址；host 只持控制面（`findPage`/LRU/票据/发布），不参与每层地址翻译。
2. 设备错误字（D 区设备缓冲，token 边界批量读回，禁止层内 D2H）：位图 `stale_gen/unmapped/bounds/loading/bad_kind/bad_flags/page_fault` 与计数 `lookup_hits/miss/stale/bounds/loading/kind_mismatch`；读回复用现有批量 stats 下载模式（`qwen4_qsa.cpp:262-285`）并在阶段 2 合并到 token 边界（`04`）。
3. 每 token 仅 token 边界同步；允许边界 `event_query` 轮询、reap、错误读取与 token id 回传。
4. 流序：表/页 H2D 由 compute stream `eventWaitCompute` 建序；D2H 回写由 compute marker 建序；reap 绑定 marker fence。
5. 统计守恒：页池八态计数之和 = `num_pages`；`live_bytes`（产品化以 lease 字节为准）与 `VramManager::stats()` 同池口径交叉对账；迁移期与旧 `PageManager::Stats`（`page_manager.hpp:227-245`）双写对拍，阶段 3 末下线旧字段。
6. 多 session 隔离：每 `(sid,layer,kind)` 独立表；PTE.kind 与表配置不符即 invalid；物理页复用必须经完整 evict/reap/alloc 与新页代际。

---

## 7. 不变量与失败模式（检测方式）

| # | 失败模式 | 预防设计 | 检测（单测/断言/计数/长跑） |
|---|---|---|---|
| F1 | UAF：GPU 读已复用页 | fence 回收、InUse 不可 release、commit fence（§5） | `testFenceRelease`（`:194`）；延迟 event 后端；GPU marker 审计 + 20fwd 对拍；`reap_before_fence_blocked` |
| F2 | stale PTE/ABA：旧表项指向复用页 | 页代际数组 + PTE.generation 比对（§4.4） | `testStaleLookupAfterRecycle`（`:406`）；`lookup_stale` 正常 run=0 |
| F3 | torn publish：覆盖 in-flight buffer | 双缓冲 + `rejected_update_inflight` + pending commit 检查 | `testPageTablePublishCommit`（`:292`，含 `:359-381`）；长跑覆盖尝试=0 断言 |
| F4 | event 泄漏/池耗尽 | 池拥有 event 用完即释、调用方 fence 不被池销毁；复用 W7 event 池 | 191 checks 中 `be.events_live==0` 收尾；GPU `events_live` 斜率≈0（基线 W5=140/W7=323） |
| F5 | 页池碎片/耗尽 | 定长 FixedSlot 无碎片；class 独立池；预算公式；耗尽走 evict/MISS | 随机 alloc/free 槽位守恒；`alloc_failures` 稳态不增长；碎片率上报 |
| F6 | 驱逐风暴/活锁 | LRU+保护集+预取+有界退避；脏页 writeback 后复用 | `testEvictionRules`（`:128`）；GPU 驱逐 token 数/D2H 字节/TPS 曲线（`06`），阈值 fail-closed |
| F7 | pin/保护泄漏 | pin 与 epoch/session 生命周期绑定；unpin 配对；销毁审计 | `testPinProtection`（`:228`）；长跑 `pin_live` 斜率 0、`pin_leak=0` |
| F8 | COW rollback 残留脏页 | rollback 丢弃 dirty 不写回（`vram_manager.cpp:601-610`）；COW 页事务化 | 阶段 2/3 集成单测：rollback 后原页字节不变、新页回收、表恢复；MTP D=1..4 对拍（`03/06`） |
| F9 | 跨 session/layer/kind 串页 | 独立表 + 唯一 key + kind 校验 + 销毁清表 | `testSessionLayerKindIsolation`（`:462`）；多会话 GPU 对拍不串 |
| F10 | device 越界 logical | `num_logical_pages` 边界检查 + 错误位；kernel 用运行时几何 | `deviceLookup` 越界用例（cap/cap+1/UINT32_MAX）；GPU 超长 position 注入 |
| F11 | publish 期间 commit 竞态 | 单 owner 两阶段 + upload/compute 双 fence + 拒绝计数 | `testPageTablePublishCommit` 拒绝路径（`:332-333,389-397`）；TSan 压测可选 |
| F12 | predictor 写 inactive 与 commit 冲突 | delta 队列 + 边界串行（§5.4） | 多 producer/单 consumer N 轮表内容与 gen 一致；`update_queue_dropped` 可观测 |
| F13 | D2H 未完成即释放/host 副本过早有效 | 先完成 D2H 才清映射/写 cold_index/release（`page_manager.cpp:291-296,619-641`） | `testSpillLoadRoundtrip`（`:255`，逐字节）；延迟 event 下不可分配 |
| F14 | event error 被 fail-open | 错误显式传播、状态不前进、计数+中止（SYNC §4.3） | mock 注入失败：alloc/load/spill/publish 返回 false；GPU 故障注入 |
| F15 | 页池与 VramManager 账本漂移 | 字节以 lease 为准、poll 后对账、shutdown 双零 | 随机操作序列两本账相等；shutdown `live_bytes=0`/`live_leases=0` |
| F16 | KV 驱逐后 indexer 别名悬空 | 别名 PTE 同样受页代际约束；策略清别名/重建（`05`） | `testKvIndexerCoLifecycle`（`:525`，别名失效与清别名重发布） |
| F17 | 多插件各持 VramManager 致账本分裂 | 单实例 + 加载期 ABI/指针自检（§4.6.2） | 加载两个插件的集成测试：实例指针/pool_base 一致，否则拒载 |
| F18 | Clevis 热路径仍走 bincode | 加载期校验后直连 C ABI 函数表（§4.6.3） | `06` 微基准：直连 vs `HostApi::invoke` 开销；热路径无 bincode 缓冲分配 |

---

## 8. 分阶段迁移计划（每阶段独立 PR/审核；默认开关关闭；GPU 测试 flock 串行；不启 llama-server）

| 阶段 | 内容与改动文件（计划，本任务不实施） | 默认开关 | 回归 | 回滚点 |
|---|---|---|---|---|
| 0 已完成（POC） | `pocs/state_paging/` 独立原型：页池/表/代际/11 组 191 checks；`memory/`、`engine/` 零改动 | 无（独立 binary） | `run_tests.sh` 191 OK；`memory/tests/run_tests.sh` 59+55 OK | 删除 POC 目录；分支仍 `a1625bc` |
| 1 PTE 双缓冲表 | 新增 `memory/.../device_page_table.hpp/.cpp`（PTE 布局+`deviceLookup` 同源头）；`page_manager.hpp/.cpp` 把 `bt_dev[2]` int32 升级为 `Pte`，`phys+bt_host` 合并为唯一 PTE shadow，发布拆 `beginUpdate/setPte/publishAsync/commitGeneration`，删除 `page_manager.cpp:451-455` 发布期 eventSync 与 `:460` 立即切换；`qwen4_qsa.cpp:62-66`、`qwen4_mtp_gpu_qsa.cpp:15-24` 适配（kernel 改动归 `03`）。**去的是块表自身 int32 三镜像冗余；KV 数据 host mirror（`qwen4_qsa.cpp:266-285`）阶段 2 才删** | `SI_PTE_TABLE=0` | 59+55+191；GPU 20fwd ids/text 零漂移；发布字节/拒绝计数；VRAM 90,603,520 B 口径；events 斜率 | env=0 回旧 int32 表；PR 独立 revert |
| 2 KV+Indexer 页池化 | 新增 `memory/.../page_pool.hpp/.cpp`（`VramPagePool`）；`PageManager` 改为 KV 策略消费者，删 `waitCopies` 层内阻塞（`qwen4_qsa.cpp:60-61`）与 K/V host mirror 两路 download（`:266-285`），统计合并到 token 边界；Indexer 整块 lease 拆为 `Indexer` 页池（`session_state.hpp:136-157`、`session_state_alloc.cpp:43-56`），与 KV 联动按 `05`（F16）；脏页驱逐补 spill→fence→reap 顺序（§4.3 缺口 1） | `SI_STATE_PAGEPOOL=0`（可再分 `SI_KV_PAGEPOOL`/`SI_INDEXER_PAGEPOOL`） | on/off 同 seed 对拍；超长上下文驱逐/回填逐字节；`host_syncs/token` 与 downloadSync 站点下降；无风暴；多会话隔离 | env 关闭；旧池名与 HostPageStore 保留一版本 |
| 3 GDN 页池化+会话换入换出 | `VramPagePool(Gdn)` 接 `w4_gdn_L*`；`session_state_alloc.cpp:58-71,265-491` 整块分配/spill/resume 改页级 + GDN `DevicePageTable`；删 `qwen4_gdn.cpp:105-125` host mirror 与逐层 downloadSync（MTP 回滚镜像由设备 checkpoint/COW 替代，`03`）；PLE/MTP 同构迁移；冷会话整块路径保留一个发布周期 | `SI_GDN_PAGING=0`（PLE/MTP 独立开关） | 多会话抢占/恢复对拍；GDN 层 downloadSync=0；长跑 live/events/pin 斜率 0；VRAM 回底噪；TPS 分阶段实测（目标方向 60 TPS，不虚报，`06`） | env 回整块 lease+mirror |
| 4 复用/ABI 与冷层（跨线） | `shallow-infra-memory` 共享库+C ABI（§4.6.1）；单实例注入与加载期自检（§4.6.2）；Clevis 函数表直连（§4.6.3）；NexusDB/磁盘 MISS 冷层（§3.3，`05`）；硬件 VMM 探测（§10-Q1） | 各能力独立开关/版本协商 | ABI 兼容性测试、双插件单实例测试、bincode 开销对比、冷层往返 | 共享库保留静态归档与旧 RPC 路径回退 |

每阶段文件行数遵守软 600–800/硬 900；动态 `ModelConfig`，不写死几何；不新增 Clevis 插件（VMM §1 规则 9）。

---

## 9. 测试与验收指标

### 9.1 POC 11 测试组 ↔ 任务要求（已落地，191 checks，`pocs/state_paging/tests/test_state_paging.cpp`）

| 任务要求 | POC 测试组（行号） | 关键断言 |
|---|---|---|
| 分配复用 generation 递增 | `testAllocReuseGeneration`（`:63`）、`testReuseAfterRetire`（`:93`） | 复用后 `generation` 递增、旧代际回调失效 |
| IN_USE 不可驱逐 | `testEvictionRules`（`:128`）、`testGdnLeaseProtection`（`:618`） | Loading/InUse/保护 session 均不被选；受害者 key/gen/dirty 上报 |
| fence 未就绪不回收 | `testFenceRelease`（`:194`） | pending fence 时 EVICTING 不可分配、`poll()==0`；ready 后 reap 且调用方销毁 fence，events_live=0 |
| 双缓冲发布/切换 | `testPageTablePublishCommit`（`:292`） | 发布中 active 不变；upload/compute fence 未就绪拒绝 commit 并计数；提交后 active buffer/gen 切换；旧缓冲无撕裂 |
| stale generation lookup 失效 | `testStaleLookupAfterRecycle`（`:406`） | 页复用后旧 PTE `deviceLookup=kInvalidPage`；新代际重发布后恢复 |
| 多 session/layer 隔离 | `testSessionLayerKindIsolation`（`:462`） | 异 key 异物理页；两 session 表互不串；kind 不符拒绝 |
| 无泄漏 | 各组收尾 `be.live_bytes==0 && be.events_live==0`（如 `:401-402,458,520-521,613-614,647`） | 设备字节/event 全回收 |
| 扩展：pin 保护 / spill 往返 / KV↔indexer 联动 | `testPinProtection`（`:228`）、`testSpillLoadRoundtrip`（`:255`）、`testKvIndexerCoLifecycle`（`:525`） | pin 跳过与释放；D2H/H2D 逐字节+dirty 清除；别名页复用后失效、清别名重发布 |

构建/运行：`bash pocs/state_paging/run_tests.sh`（g++17 `-Wall -Wextra -Werror`，2026-12-28 实跑 **OK (191 checks)**）。产品化后新增集成用例：VramManager 双账本对账、脏页 spill 顺序、COW rollback、多插件单实例自检（F15/F17）。

### 9.2 既有基线回归

- `bash memory/tests/run_tests.sh`：**59 + 55 checks OK**（2026-12-28 复跑）；阶段 1 起新测试由该脚本追加，不得删减既有 check。
- engine 既有 `PageManager`/W5 测试（`test_expert_cache.cpp:549`、`test_w5_engine_runtime.cpp:177` 等调用 `flushBlockTableAsync` 处）随 API 适配，断言意图（双缓冲/事件/统计）不得削弱。

### 9.3 GPU 侧指标（阈值终稿归 `06`，本文件列页池硬指标）

| 指标 | 基线（a1625bc） | 阶段目标 | 方法 |
|---|---|---|---|
| `host_syncs/token` | 531.45/fwd（10629/20fwd；async 6162） | 页表/页池相关同步阶段 2/3 归零；总目标 ~1 边界/token（`04/06`，D-007） | 原因分桶 before/after，和守恒 |
| 每层 `downloadSync` | `qwen4_qsa.cpp:279`(5 路)、`qwen4_gdn.cpp:124`、`qwen4_moe.cpp:32,69`、`qwen4_ple.cpp:94`、`qwen4_forward.cpp:88`；边界 `:166` 保留 | 阶段 2 去 QSA 层内、阶段 3 去 GDN 层内；仅 token 边界保留 | grep 站点 + reason 计数 |
| `events_live` 斜率 | W5 cleanup=140；W7=323 同时刻基线 | 页池/表 event 池复用，对 token 斜率≈0；退出=0 | 长跑采样 + 退出 KFD |
| VRAM 回收 | **90,603,520 B**（W5 口径，+256 MiB；W9 88,506,368 B 为底噪） | 退出回同一空闲底噪；池 live_bytes/lease=0 | rocm-smi/hipMemGetInfo + stats |
| ids/text | 20fwd canonical 零漂移 | 每阶段 on/off 同 seed 逐字一致；换页/多会话/COW 对拍 | canonical 回归（`06`） |
| 驱逐/拷贝健康 | KV 旧统计 `page_manager.hpp:227-245` | 稳态 decode 无逐页 D2H（超池长上下文须显式报告）；`alloc_failures=0`（预算充足）；无风暴 | `PagePoolStats` 长跑曲线 |
| 设备错误 | — | 正常 run `lookup_stale/bounds/page_fault/kind_mismatch=0` | token 边界读错误字 |
| 性能/卫生 | 2.3–2.5 TPS；`:8080` 空闲；No KFD PIDs；不启 llama-server | 页池化不回退；改善由 `03/06` 统一 benchmark（方向 60 TPS，不虚报） | 3-run 中位 TPS + 同步/字节/驱逐同表；端口/进程检查 |

### 9.4 静态与流程门禁

`memory/` 新代码无 HIP 头、无 Qwen4 常量（VMM §9 grep）；`device_page_table.hpp` 设备注解宏隔离保证 g++ 可编译；单文件软 600–800/硬 900；不新增 Clevis 插件；GPU 测试 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；每 PR 附 worktree/commit/验证日志；独立审核后 Main 合并（Brief §5）。

---

## 10. 开放问题（评审/POC 阶段回答，不得擅自定死）

1. **gfx906 硬件 VMM 探测**：ROCm 6.3.3 仅静态确认 `hipMemMap/hipMemAddressReserve` 声明（D-002），运行时能力、与 `hipMalloc/hipMemGetInfo` 互操作、KFD 兼容未测；默认软件页表，VMM 仅作 `IMemoryBackend` 可选实现。
2. **PTE 尺寸/缓存行**：默认 16B（一行 128B 放 8 项）；实测 wave64 合并访存与整表 H2D 带宽后决定是否 32B 对齐（加页代际字/保留字）、表数组 256B 对齐、是否加设备端表头（active_gen/cap）。
3. **页大小选择**：KV 沿用运行时 `AttentionSpec.page_tokens`（默认 16）；GDN 一页装多少 state+conv 需按层几何与 kernel 局部性定；indexer raw/pools/scores/cells 合页还是分 kind 页，结合 `qsa_indexer` 访问模式与 `05` 联动实测；一律运行时推导。
4. **多租户配额/QoS**：`max_sessions=8` 下每 session 页配额、抢占优先级、活跃/冷会话预算、超卖与回收顺序（`05/06`）。
5. **表发布粒度与带宽**：首期整表 H2D（`cap*16B`）；按 `max_logical_pages*16B*层*session` 算每 token 字节，再决定增量 PTE（脏区间 bitmap/ring）、多表合并或设备侧更新；增量须保留双缓冲与代际。
6. **池容量运行时扩缩**：启动预分配为主；预留 headroom 内扩缩容与页迁移方案后续，禁止热路径 `hipMalloc`。
7. **设备错误上报通道**：错误字设备缓冲位置（`w4_control` 偏移或独立小池）、边界合并读取、错误码到处置策略（中止/会话驱逐/冷层恢复）与 `03/04` 对齐。
8. **indexer↔KV 联动策略**：驱逐 KV 时别名 indexer 页同步驱逐、失效重建还是保留打分；冷 indexer 常驻如何落成 pin/保护集（`05`）；POC 已验证代际失效机制（F16），策略未定。
9. **NexusDB/磁盘接口边界**：`HostBacking` 之后的持久层、MISS 异步优先级、冷页校验和/版本、host 不足落盘策略（NexusDB 线 + `05`）。
10. **MTP/COW 表事务**：tentative 表独立实例还是同表多 generation 分支；rollback 时表 buffer 与页回收顺序；与 `qwen4_mtp_gpu*`、`03` 定稿（基线 `page_manager.hpp:208` `cowTouchPage`、`session_state.hpp:256-266` `Snapshot`）。
11. **C ABI 演进与 Clevis 直连**：`SegmentTable` ABI 槽位预留；函数表版本协商、结构体尺寸校验、直连调用的线程安全契约与开销基线（§4.6.3，`06`）。

---

## 附：并行文档接口

`00` 原则/差距；`02` 专家段池/段表/预测（B 区与 `SegmentTable`）；`03` kernel 消费 `(Pte*,gen,page_generation[],pool_base)`、设备错误字、MTP checkpoint；`04` `waitCopies`/发布阻塞/逐层 downloadSync 销项与硬 fence；`05` 三类状态页粒度、保护集、协同驱逐、会话换入换出、C ABI 能力清单（其 §10）；`06` §9.3 阈值与双口径门（D-007）；VMM-20261227 冻结契约与 §2.6 supersede 对照。

*（设计稿 v2；命名/语义变更须在 `docs/design/DESIGN_LOG.md` 追加决策并同步本文件版本与 §2.6。）*
