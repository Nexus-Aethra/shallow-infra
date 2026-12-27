# GPU 统一显存管理器（VramManager）与迁移/置换设计 — 2026-12-27

状态：**生效（冻结契约）**。适用分支 `gpu/execution-chain` 及 W1–W6 全部工作包。
关联文档：`docs/GPU_EXECUTION_PLAN_20261227.md`（§3.5/§3.6）、`docs/GPU_WORK_CONVENTIONS_20261227.md`（§0）。

## 1. 决策与硬规则

用户结论：显存管理按**“统一显存管理器”**方向执行，并需为内存↔显存置换、分页 KV cache、专家参数置换预留/配合。

原五条硬规则：

1. **唯一物理分配点**：engine primary 进程内唯一 `si::VramManager` 做统一所有权/账本管理；只有物理内存后端（`gfx906_memory.cpp`，见 §2）可调 `hipMalloc` / `hipFree` / `hipMemGetInfo`。模块/插件/内核/测试不得直接 hip 分配，只能通过 `VramManager` 的 lease/ticket API 申请并标注 owner/purpose/session/generation。
2. **启动预分配 arena/slab 池**：按 `ModelSpec` 与实际 **16GB HBM** 预算（总 `17163091968 B` = 15.984 GiB，空闲基线 `97353728 B`，可用约 **15.493 GiB**；用 `hipMemGetInfo` / `rocm-smi --showmeminfo vram` 现场取值；禁止用 `rocm-smi --showproductname` 的 "32GB" SKU 误标）预分配池：StaticWeights、ExpertSlotPool、QsaKvPages、GdnStateSlots、IndexerCache、WorkspaceActivations、MtpTentative（+ UploadStaging、TestScratch）。热路径只拿 `device ptr+offset+size`（`VramLease.ptr`）直接给 kernel，不做每 token/每层分配，不做管理器 RPC。
3. **控制面统一、数据面直连**：metadata/tag/配额/延迟回收只在 host 侧；alloc/free 只发生在 session 创建、页分配、专家装载等低频点；释放等 event/fence，支持 pin/refcount/generation。
4. **分配器与淘汰策略分离**：`VramManager` 管物理池/配额/生命周期/统计；`ExpertSlotManager`(W4 `ExpertCache`)/`PageManager`/`SessionManager` 决定预取、准入与淘汰。
5. **跨进程插件组不做默认共享 HBM**：首版 GPU 热路径在 engine 主组（单进程）；未来跨组需显式静态分区 + IPC 验证；禁止 per-step 中央显存服务。

落地形态（用户 2026-12-27 决定，必须遵守）：

6. **不新开独立 Clevis 插件，也不把 VramManager 整体塞进单一后端插件**。两层落地：
   - **逻辑 `VramManager`**（所有权账本、pool/slab、Block/Lease/generation、配额、迁移 ticket、Residency 状态机、统计、与 ExpertSlotManager/PageManager/SessionManager 对接）是 **engine core 的模型无关 memory 模块**，位于 `engine/memory/` 独立文件，随 standalone engine 和 `shallow-infra-qwen4-core` 插件静态编译；
   - **物理 HBM 分配/释放、`hipMemGetInfo`、copy stream/event、H2D/D2H 迁移**由现有 `shallow-infra-backend-hip-gfx906` helper 内的独立 `gfx906_memory.cpp` 提供 **C ABI**（`gfx906_memory_abi.h`）；engine 的 `gpu_hip.cpp` 只做薄封装；禁止其它模块直接 `hipMalloc/hipFree`。
7. **bundle 仍保持现有两个插件**（`shallow-infra-backend-hip-gfx906` + `shallow-infra-qwen4-core`），不新增第三个插件。`shallow-infra-qwen4-core` 的 `EngineRuntime` 持有 `VramManager` 实例；后续 RPC 只做控制面查询/配置，热路径直达 device pointer。
8. **后端插件保持模型无关**，只提供设备物理能力；Session/Expert/KV 策略只在 engine 层。

## 2. 两层架构与文件布局

```
engine/memory/                       # 逻辑层：模型无关 engine-core memory 模块（无 HIP 头）
  vram_types.hpp                     # VramPurpose/Owner/PoolKind/ResidencyState、VramPlatform、
                                     # VramPoolSpec/BudgetPlan/Lease/PoolStats/Stats、HostBacking
  vram_manager.hpp                   # VramManager 类声明（冻结接口）
  vram_manager.cpp                   # host 侧核心：池/lease/对齐/合并/refcount/fence 回收/
                                     # Residency 状态机/迁移 ticket/generation/统计
  vram_platform_helper.hpp/.cpp      # VramPlatform hooks -> gfx906_memory C ABI（纯 C++17）
engine/gpu_hip.cpp                   # 薄封装：DeviceBackend v2，仅调用 gfx906_memory C ABI（无 hip* 调用）
engine/gpu_matmul_ops.cpp            # W1：gpu_matmul / gpu_moe_grouped 调度（经 DeviceBackend）
engine/tests/test_vram_manager.cpp   # 56 checks（池/lease/预算/fence 回收/reuse generation）
engine/tests/test_vram_residency.cpp # 55 checks（Residency 迁移/commit/rollback/pin/evict/reload）
plugins/shallow-infra-backend-hip-gfx906/cpp/
  gfx906_memory_abi.h                # 冻结 C ABI：mem_alloc/free/info、host_alloc/free、h2d/d2h/d2d/memset、
                                     # stream_create/destroy/sync/wait_event/device_sync、event_*
  gfx906_memory.cpp                  # W1 实现：全栈唯一 hipMalloc/hipFree/hipMemGetInfo/hipHostMalloc/
                                     # copy stream/event/H2D/D2H 调用点（编译进 helper .so）
  gfx906_gemm*/gfx906_qsa*/...       # 各 kernel 家族（模型无关，只收 device 指针与运行时 shape）
plugins/shallow-infra-qwen4-core/
  cpp/clevis_plugin_entry.cpp        # EngineRuntime 持有 VramManager 实例（W5 接入）
  build_clevis_plugin.sh             # 已加：静态编译 engine/memory/*.cpp 并链接入 .so
engine/build_engine.sh               # 已加：编译 engine/memory/*.cpp（g++；gpu_hip.cpp 用 hipcc）
```

静态编译关系：`engine/memory/*.cpp` 同时编入 standalone engine 与 `shallow-infra-qwen4-core` 插件；
`vram_platform_helper.cpp` 通过 `gfx906_memory_abi.h` 调用 helper 的 `si_hip_gfx906_mem_alloc/free/info`；
helper 的 `gfx906_memory.cpp` 由 `plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh`（glob `gfx906_*.cpp`）编入 `libshallow_infra_hip_gfx906.so`。

## 3. 接口（`engine/memory/vram_manager.hpp` + `vram_types.hpp`，冻结）

```cpp
// 平台钩子：engine/memory/vram_platform_helper.cpp 绑定到 gfx906 helper C ABI
struct VramPlatform { void* ctx; alloc; free; query; };
VramPlatform vram_platform_helper();

// 预算计划：W5 启动时按 ModelSpec + hipMemGetInfo（16GB口径）构造
struct VramPoolSpec { name; VramPurpose purpose; VramPoolKind kind; bytes; slot_bytes; alignment; };
struct VramBudgetPlan { usable_bytes; reserve_bytes; pools; };

// 租约（控制面句柄 + 数据面指针 + Residency 元数据）
struct VramLease { id; pool_index; slot_index; offset; bytes; ptr; generation;
                   purpose; owner; session_id;
                   layer; block_id; expert_id; state; dirty; };

class VramManager {
  static VramManager& instance();      // standalone engine / EngineRuntime 持有
  bool init(const VramBudgetPlan&, const VramPlatform&, std::string* err);  // 一次性预分配所有池
  void shutdown();

  // 控制面分配（低频）：arena 子区间 / FixedSlot 单槽
  uint64_t alloc(owner, purpose, session_id, bytes, alignment=0);
  uint64_t alloc_in_pool(pool_index, owner, purpose, session_id, bytes, alignment=0);
  uint64_t alloc_slot(pool_index, owner, session_id, slot_index=-1);

  // 生命周期：refcount + fence 延迟回收
  void retain(id);
  bool release(id);                                  // 立即 retired（需已同步）
  bool release_after(id, fence_event);               // 等 fence 完成才可回收（retire_after_event）
  size_t poll_reap(event_ready);  size_t reap_all();

  // Residency 状态机 + 迁移 ticket
  bool set_tag(id, layer, block_id, expert_id);
  bool mark_dirty(id, dirty=true);  bool is_dirty(id) const;  ResidencyState residency(id) const;
  bool activate(id);  bool deactivate(id);
  bool begin_load(id, dma_event);   // READY/RESERVED -> LOADING ->（event ready）READY
  bool begin_spill(id, dma_event);  // READY -> SPILLING ->（event ready）READY，清 dirty
  size_t poll_transitions(event_ready);
  uint64_t commit_speculative(id);  bool rollback_speculative(id, fence_event);
  bool pin(id);  bool unpin(id);  bool pinned(id) const;  // PINNED 不可 spill/release

  // 数据面直连/查询
  void* pool_base(pool_index);  size_t pool_bytes(pool_index);  int find_pool(name);
  bool lease_info(id, VramLease*);  bool lease_valid(id);  uint64_t generation(id);  int32_t refcount(id);
  void stats(VramStats*);   // 含 state_counts[ResidencyState::Count]
};

// Host backing 契约（host 状态页 / host expert tier canonical 副本；策略模块实现）
class HostBacking {
  const char* name();
  void* alloc_host(size_t bytes, bool pinned);  void free_host(void* ptr, size_t bytes);
  uint64_t load_to_device(dst_lease_id, dst_offset, host_ptr, bytes);   // H2D on copy stream -> event
  uint64_t store_from_device(host_ptr, src_lease_id, src_offset, bytes); // D2H on copy stream -> event
};
```

`VramPurpose`: StaticWeights / ExpertSlotPool / QsaKvPages / GdnStateSlots / IndexerCache / WorkspaceActivations / MtpTentative / UploadStaging / TestScratch / Custom。
`VramOwner`: Engine / DeviceBackend / ExpertCache / PageManager / SessionManager / QsaIndexer / QsaAttention / Vec / Gdn / Ple / Mtp / Plugin / Test。
`ResidencyState`: FREE / RESERVED / LOADING / READY / ACTIVE / PINNED / EVICTING / SPILLING。

### 3.1 池布局（W5 启动时生成，数值来自 ModelSpec + 实测 16GB 口径）

| 池 purpose | kind | 容量来源 | 使用者 |
|---|---|---|---|
| StaticWeights | Arena | 权重字节数（GGUF 元数据估算） | weights loader / matmul |
| ExpertSlotPool | FixedSlot：slot = gate/up `ff×hidden` + down `hidden×ff` 量化字节 | 专家池预算 ÷ slot 大小（16GB 口径） | ExpertCache → `gpu_moe_grouped` |
| QsaKvPages | FixedSlot：slot = `page_tokens*2*kv_dim*elem_bytes`（HBM 活跃页池） | 活跃页数 × slot（15.493 GiB 预算内） | PageManager → QSA attention |
| GdnStateSlots | FixedSlot：slot = state+conv_hist 字节 | 并发 session 数 × slot | SessionManager → GDN step |
| IndexerCache | Arena / FixedSlot | per-attn-layer raw tail + pooled k | QsaIndexer / SessionManager |
| WorkspaceActivations | Arena | per-step 最大激活/scratch | 所有算子临时输出 |
| MtpTentative | Arena / FixedSlot | MTP draft verify 块 tentative 状态与 COW 页 | PageManager/SessionManager / W5 |
| UploadStaging | Arena | 异步 H2D 暂存（pinned host，不占 HBM lease） | copy path |
| TestScratch | Arena | 测试/兼容 `gpu_alloc` | 单测、W1 兼容层 |

池字节总和 + `reserve_bytes` ≤ `usable_bytes`；超限 `init()` 失败且零物理分配。

## 4. 生命周期与 fencing

- **创建**：`alloc / alloc_slot` 在启动、session 创建、页分配、专家装载等低频点调用；`lease.ptr` 即 device pointer。
- **引用**：`retain`；`pin` 置 PINNED 保护（拒绝 spill/release）。
- **释放**：token / verify 块边界取 `gpu_compute_marker(h)` 或 copy event，`release_after(lease_id, fence_event)`；`poll_reap(event_ready)` 在边界回收。fence 未就绪前 bytes 仍计入 used/retired，slot 不可复用。
- **generation**：槽位/区间复用与 `commit_speculative` 时单调递增；用于识别过期 slot_map/页表/句柄。

## 5. 与 ExpertCache / PageManager / SessionManager 的边界

- `ExpertCache`：启动从 `ExpertSlotPool` 拿 slot lease（`alloc_slot`）；装载时 `begin_load(slot, h2d_event)`→`poll_transitions`，淘汰时 `release_after(slot, marker_event)`；填 `GpuMoeGroupedArgs` 用 `lease.ptr`/pool base+slot*stride；不调 `hipMalloc/hipFree`。
- `PageManager`：`QsaKvPages` 池（可每 attention 层一池）；COW 新页 `alloc_slot`；验证块期间 tentative 页 `mark_dirty` + `rollback_speculative(event)`/`commit_speculative`。
- `SessionManager`：`GdnStateSlots` `alloc_slot`；session 销毁批量 `release_after`；GDN/indexer 状态可经 `HostBacking` spill/resume。
- `ICopyBackend`（W4）真实 GPU 实现：`alloc/allocZero/free_buf` 走 VramManager lease（free → `release` + 边界 reap）；CPU mock 后端用 host 内存，不触 HIP。

## 6. DeviceBackend（W1）适配要求（更新：薄封装 C ABI）

- **新增 `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp`** 实现 `gfx906_memory_abi.h` 全部 20 个函数：
  `si_hip_gfx906_mem_alloc/free/info`（`hipMalloc/hipFree/hipMemGetInfo`）、`mem_host_alloc/free`（`hipHostMalloc/hipHostFree`，pinned）、
  `mem_h2d/d2h/d2d/memset`（copy stream）、`stream_create/destroy/sync/wait_event/device_sync`、`event_create/destroy/record/wait/query/sync`。
  这是**整个新执行链唯一**出现 `hipMalloc/hipFree/hipHostMalloc/hipHostFree/hipMemGetInfo` 的文件。
- **`engine/gpu_hip.cpp` 改为薄封装**：所有设备内存/流/事件/拷贝一律经 `gfx906_memory_abi.h` 的 C ABI 调用（`GpuHandle` 内保存 `void*` 流/事件句柄，不再直接写 `hipStreamSynchronize`/`hipEvent*`/`hipMemcpy`/`hipMalloc`）；文件内不得出现任何 `hip*` 运行时调用（`#include <hip/hip_runtime.h>` 也不需要）；仍用 hipcc 编译（链接 helper 即可）。
- `gpu_alloc(h,n)` → `VramManager::instance().alloc(VramOwner::DeviceBackend, VramPurpose::TestScratch, 0, n, 256)`，保存 `ptr→lease_id` 映射返回 `lease.ptr`；`gpu_free` → `release()` + `reap_all()`（或边界回收）；`gpu_upload` → `gpu_alloc` + `mem_h2d`。
- `gpu_create_hip`：若 `VramManager::instance().initialized()` 为 false（W1 单测），用 `vram_platform_helper().query()` 取 `(free,total)`，按 `usable = min(free, 15.493 GiB) - reserve` 初始化最小计划（TestScratch + WorkspaceActivations Arena 池）；W5 正式启动先 `init()` 完整计划，`gpu_create_hip` 看到已初始化则复用。
- 内核文件（`gfx906_gemm*/qsa*/vec*/gdn*/moe*/ple*`）禁止任何 `hipMalloc/hipFree/hipHostMalloc/hipHostFree`；只读 `hipMemGetInfo` 仅允许在测试/benchmark 查询出现并须在报告说明。

## 7. 现有 `hipMalloc` 审计（2026-12-27 更新）

| 位置 | 现状 | 处置 |
|---|---|---|
| `plugins/.../cpp/gfx906_memory.cpp`（新增，W1） | 规划为全栈唯一 `hipMalloc/hipFree/hipMemGetInfo/hipHost*` 及流/事件/拷贝调用点 | **W1 实现**；W6 grep 只允许此文件（新链路）+ 旧 v1 legacy |
| `engine/gpu_hip.cpp`（W1 分支） | 目前直接 `hipMalloc/hipFree` 及直接 hip 流/事件 API | **W1 必须改为经 C ABI + VramManager**；改完后 grep `hip` 运行时调用为空 |
| `engine/memory/vram_platform_helper.cpp`（新增） | 仅调用 `si_hip_gfx906_mem_alloc/free/info` C ABI | 保留（无 HIP 头） |
| `engine/qwen4.cpp:549` | 旧 `ExpertSlotManager` 直接 `hipMalloc` | 旧 v1 `--gpu` 路径 legacy；W5 切换后不再调用/删除；新代码不得引用 |
| `plugins/.../gfx906_kernels.cpp`、`gfx906_executor.cpp`、`gfx906_hip.cpp` | 旧 v1 插件自管 `hipMalloc/hipFree/hipHostMalloc` | legacy 白名单（旧 ABI 路径）；新 kernel 文件不得新增；W5 切换后清理 |
| W2/W3/W4 新模块 | 无直接 `hipMalloc/hipFree`；W2/W3 测试用 `gpu_alloc`；W4 经 `ICopyBackend` | W1 收口后自动合规；W4 补真实 GPU `ICopyBackend` 走 VramManager；W6 复核 |
| `engine/tests/*`（W1/W2/W3） | 用 `gpu_alloc` 申请测试缓冲 | 保留；经 TestScratch 池，受预算约束 |

W6 grep 命令：`grep -rn 'hipMalloc\|hipFree\|hipHostMalloc\|hipHostFree\|hipMallocManaged' engine plugins`；
新引擎源文件只应命中 `plugins/.../cpp/gfx906_memory.cpp`（及 legacy 白名单单列）。

## 8. 迁移 / Residency 设计（内存↔显存置换、分页 KV、专家置换）

### 8.1 所有权与账本（HBM ↔ host backing）

- **HBM 物理池**：VramManager（逻辑账本 + FixedSlot/Arena + lease/generation/event fence）。
- **Host backing**：`HostBacking` 契约（W4 `kv_page_store.hpp` 的 host cold tier、host expert tier、host GDN/indexer state store 均实现它）；host 状态页不在 VramManager HBM 池内，但由策略模块登记到 `VramManager` 账本（lease 的 `block_id/expert_id/layer/session_id` 与 host 副本一一对应，迁移记账只有 VramManager 一处）。
- 策略层（PageManager/ExpertCache/SessionManager）做“选谁迁出/迁入、何时预取”；VramManager 做“物理分配、Residency 状态、迁移 ticket、fence 回收、统计”。**只有统一管理器做物理分配与迁移记账**。

### 8.2 Residency 状态机

`FREE → RESERVED → LOADING → READY ⇄ ACTIVE`，任一 resident 状态可 `→ PINNED → READY`；
`READY → SPILLING → READY(clean)`；`READY/PINNED? → EVICTING → FREE`（retired 等 fence 后 reap）。
每个 lease 携带：`owner / purpose / session_id / layer / block_id 或 expert_id / generation / refcount / dirty / pending event`。
约束：`PINNED` 不可 spill/release；`ACTIVE` 不可 spill/release（须先 `deactivate`）；`Loading/Spilling` 期间 `poll_transitions` 依据 event ready 完成转换；spill 完成清 `dirty`；rollback 丢弃 dirty 不写回。

### 8.3 迁移 API 语义

- **异步 H2D load**：`event = HostBacking::load_to_device(dst_lease, off, host_ptr, bytes)`（copy stream）→ `begin_load(lease, event)` → 在边界 `poll_transitions(event_ready)`；`READY` 后 device ptr 才可交给 compute stream（需先 `gpu_event_wait_compute(event)` 建序）。
- **D2H spill/writeback**：仅**可变状态**（KV 页、GDN state/conv、indexer cache、MTP tentative 状态）需要 `event = HostBacking::store_from_device(...)` → `begin_spill(lease, event)` → `poll_transitions` 完成清 dirty → 视策略 `release_after(lease, event)` 或保留。**不可变专家参数**可 `release_after` 直接 drop，按需从 host tier 重载。
- **release / deferred retire**：`release(id)`（已同步）或 `release_after(id, fence)`（retire_after_event，防 UAF）；reap 后方可复用槽位且 `generation` 递增。
- **pin/unpin**：保护当前/预测专家、热点 KV 页、COW 页、长上下文 indexer 常驻段。
- **commit / rollback generation**：`commit_speculative(id)` 清 dirty、发新 `generation` 并保留 lease；`rollback_speculative(id, fence)` 丢弃 tentative 脏数据并在 fence 后回收。
- **查询/统计**：`lease_info / residency / is_dirty / refcount / generation`；`stats().state_counts[]` 给出各状态 lease 数；后续 RPC 仅暴露这些控制面查询。
- **热路径**：kernel 只拿 resident device ptr；不做每 token 迁移调用、不在 token 循环里 `begin_load/begin_spill/poll_*`（边界批量处理）。

### 8.4 分页 KV（PageManager）

- 逻辑页 16-token（`ModelSpec.attention.page_tokens`，不是硬编码）；HBM 活跃页池 = `QsaKvPages` FixedSlot 池；host 页 = `HostBacking` host cold tier。
- 页状态：`dirty`（本 session 写入未落盘）、`ref/lease`（被多 snapshot/COW 共享时 `retain`）、`generation`；COW 新页 `alloc_slot`；页表 `block_table`（device int32，双缓冲）的 H2D/D2D 更新必须与 copy event 排序（`gpu_event_wait_compute`）。
- 页面置换：`Ready` 页按策略 `begin_spill(page, d2h_event)`→ 完成后 `release_after` 释放 HBM 页；需要时 `begin_load(page, h2d_event)` 调回；必须保证先写回后释放、页面数据不丢（`test_vram_residency` 覆盖 spill→reload 往返）。
- MTP tentative 页：`begin_tentative` 期间 COW 分配的新页 `mark_dirty`；`commit_tentative` → `commit_speculative`；`rollback_tentative` → `rollback_speculative(page, fence)` 丢弃脏页（不 D2H、不污染原页），原页经 `retain` 保持；验收要求回滚后无脏页残留、页表恢复一致。

### 8.5 专家置换（ExpertCache / ExpertSlotManager）

- **host expert tier 是 canonical**（GGUF/quant 原始字节在 host/磁盘）；GPU slot 只是缓存，可淘汰丢弃（不写回）：`drop = release_after(slot_lease, compute_marker)`，重载时 `begin_load(slot2, h2d_event)`。
- 按预测/路由做异步预取：copy stream 装载到 slot → `begin_load` → `poll_transitions`；device `slot_map[n_experts]` 标注 slot 或 -1（absent skip）；`ACTIVE/PINNED` 槽位不可淘汰；淘汰/加载的记录用 `expert_id + generation` 关联，防止旧 slot_map 指向新内容。
- 验收：eviction 后重载同一专家到同/异槽位，`gpu_moe_grouped` 输出与常驻槽位一致（W1 测试 + W4 仿真 + W6 审查）。

### 8.6 GDN / indexer / MTP

- GDN state 与 indexer raw tail/pooled k 按 `session_id + layer + generation` 归属；session 挂起可 `spill_async` 到 host，`resume` 时 `load_async` 回；MTP draft verify 用 double-buffer（`MtpTentative` 池 + 页表双缓冲），rollback 只丢弃 tentative 页。
- **冷 indexer 性能风险**：indexer 在每 token 的 attention 前向参与候选块打分，若被逐层/逐页换出后跨 PCIe 反复扫描 host 内存，会严重拖慢（PCIe 带宽与延迟瓶颈）。**策略优先保持活跃长上下文的 indexer（raw tail + pooled keys）常驻 HBM**，只允许非活跃 session 的 indexer 冷数据 spill；热路径不得对 indexer 做逐 page 迁移。
- 迁移顺序：所有迁移走 copy stream + event，compute stream 用 `gpu_event_wait_compute` 建立依赖；回写/回收用 `release_after(lease, compute_marker/event)` 保证 GPU 读完才复用（防 UAF）。

### 8.7 验收测试（追加）

- session 释放无泄漏：session 创建→多页/多槽分配→销毁→`poll_reap` 后 `stats().live_leases == 0`、池 `used_bytes == 0`、`shutdown` 后 `FakeDevice.live_bytes == 0`（`test_vram_residency` 已覆盖基础路径；W4/W5 需覆盖 PageManager+SessionManager 联调）。
- MTP rollback 无脏页：tentative COW 页 rollback 后 `is_dirty == false`（或已回收）、原页保持原内容、`commit` 路径 generation 递增。
- 页面置换正确性：HBM 页 spill 到 host → 释放 → 重新 load 回来，内容逐字节一致、block_table 双缓冲与 event 有序。
- 专家 eviction 与重载一致性：淘汰后槽位可复用且 generation 变化，重载后 MoE 输出与常驻一致。
- 状态机负路径：PINNED/ACTIVE 拒绝 spill/release；fence 未就绪不 reap；超预算 `init` 拒绝且零分配。
- 16GB 口径：预算/池容量/报告数字均来自 `hipMemGetInfo`/`rocm-smi --showmeminfo vram`，不得出现 showproductname 32GB 推导。

## 9. 验证与门禁

- CPU 单测（无需 GPU）：
  `cd engine && g++ -O2 -std=c++17 -Wall -Wextra -I. memory/vram_manager.cpp tests/test_vram_manager.cpp -o /tmp/t1 && /tmp/t1` → `test_vram_manager: OK (56 checks)`；
  `g++ -O2 -std=c++17 -Wall -Wextra -I. memory/vram_manager.cpp tests/test_vram_residency.cpp -o /tmp/t2 && /tmp/t2` → `test_vram_residency: OK (55 checks)`。
- 编译门禁：`vram_platform_helper.cpp` 无 HIP 头、可 g++ 编译；`gpu_hip.cpp` 内无 `hip*` 运行时调用（仅经 C ABI）；`gfx906_memory.cpp` 存在于 helper 中且被编入 `.so`。
- GPU 门禁（W5/W6）：启动日志打印 `hipMemGetInfo` 总/可用、预算、各池容量；`VramStats.pool_total_bytes <= usable_bytes`；token 循环内 `VramStats.alloc_calls` 不增长（只允许边界 `poll_reap`）；单测峰值显存 < 4 GiB；无独立 `hipMalloc/hipFree`（§7）。
- W6 审核：静态 grep（hip 调用点分类）、`wc -l` 单文件体量、ModelSpec 硬编码扫描、16GB 口径扫描、Residency 语义与上述验收覆盖检查。