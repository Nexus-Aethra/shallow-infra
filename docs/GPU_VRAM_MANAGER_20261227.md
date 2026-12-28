# GPU 统一显存管理器（VramManager）与迁移/置换设计 — 2026-12-27

状态：**生效（冻结契约）**。适用分支 `gpu/execution-chain` 及 W1–W6 全部工作包。
关联文档：`docs/GPU_EXECUTION_PLAN_20261227.md`（§3.5/§3.6）、`docs/GPU_WORK_CONVENTIONS_20261227.md`（§0）。

## 1. 决策与硬规则

用户结论：显存管理按**“统一显存管理器”**方向执行，并需为内存↔显存置换、分页 KV cache、专家参数置换预留/配合。

原五条硬规则：

1. **唯一物理分配点**：engine primary 进程内唯一 `si::VramManager` 做统一所有权/账本管理；只有物理内存后端（`gfx906_memory.cpp`，见 §2）可调 `hipMalloc` / `hipFree` / `hipMemGetInfo`。模块/插件/内核/测试不得直接 hip 分配，只能通过 `VramManager` 的 lease/ticket API 申请并标注 owner/purpose/session/generation。
2. **启动预分配 arena/slab 池**：按 `ModelSpec` 与实际 **16GB HBM** 预算（总 `17163091968 B` = 15.984 GiB，空闲基线 `97353728 B`，可用约 **15.493 GiB**；用 `hipMemGetInfo` / `rocm-smi --showmeminfo vram` 现场取值；禁止用 `rocm-smi --showproductname` 的 "32GB" SKU 误标）预分配池：StaticWeights、ExpertSlotPool、KVCachePages、GdnStateSlots、IndexerCache、WorkspaceActivations、MtpTentative（+ UploadStaging、TestScratch）。热路径只拿 `device ptr+offset+size`（`VramLease.ptr`）直接给 kernel，不做每 token/每层分配，不做管理器 RPC。
3. **控制面统一、数据面直连**：metadata/tag/配额/延迟回收只在 host 侧；alloc/free 只发生在 session 创建、页分配、专家装载等低频点；释放等 event/fence，支持 pin/refcount/generation。
4. **分配器与淘汰策略分离**：`VramManager` 管物理池/配额/生命周期/统计；`ExpertSlotManager`(W4 `ExpertCache`)/`PageManager`/`SessionManager` 决定预取、准入与淘汰。
5. **跨进程插件组不做默认共享 HBM**：首版 GPU 热路径在 engine 主组（单进程）；未来跨组需显式静态分区 + IPC 验证；禁止 per-step 中央显存服务。

落地形态（用户 2026-12-27 决定，必须遵守；已收紧为“独立模型无关、后端无关 memory 模块库，但不新增 Clevis 插件”）：

6. **独立复用库 `shallow-infra-memory`**（代码/ABI 边界，不作为 Clevis 插件）：位于顶层 **`memory/`** 目录，独立可复用目标 `libshallow_infra_memory.a`（`memory/build_memory.sh`）。含 `VramManager`、pool/slab、Block/Lease/generation、迁移 ticket、配额/统计、Residency 状态机；**只依赖抽象 `IMemoryBackend`（alloc/free/copy/event/mem_info）和 `PoolSpec/StateLayout` 描述**，不 include 任何模型常量（Qwen4 等），不 include HIP 头。
7. **后端实现可替换**：`shallow-infra-backend-hip-gfx906` 在 `gfx906_memory.cpp` 中实现 `IMemoryBackend` 物理层并导出 C 工厂 `si_hip_gfx906_memory_backend()`（`gfx906_memory_abi.h`，同时提供 alloc/free/copy/stream/event/mem_info 底层 C ABI）；换卡/换后端只需新增或替换一个 backend 实现，`memory/` 库与模型插件不变。engine `gpu_hip.cpp` 只做薄封装；其它模块禁止直接 `hipMalloc/hipFree`。
8. **模型侧只管配置**：模型侧只提供 `ModelConfig`/`StateLayout`（Qwen4 preset 在 `configs/qwen4-35b-a3b.json`，非 Qwen4 合成配置 `configs/tiny-synth.json`）；`shallow-infra-qwen4-core`、未来其它模型插件与 standalone engine 都链接**同一个 `shallow-infra-memory` 库**，并共享 `EngineRuntime` 持有的 manager 句柄/lease id。Session/Expert/KV 策略只在 engine/模型适配层，不进后端插件。
9. **bundle 仍保持现有两个 Clevis 插件**（backend-hip-gfx906 + qwen4-core），**不新增第三个插件**。独立库是同进程直接调用：零 RPC、零热路径开销（热路径 kernel 直达 device pointer；后续 RPC 若存在只做控制面统计/配置查询）。若未来确实需要把 memory 独立部署成插件，只作为控制面服务，**不接管热路径**。

## 2. 架构与文件布局

```
memory/                                  # 独立库 shallow-infra-memory（模型无关/后端无关；无 HIP 头）
  include/shallow_infra/memory/
    types.hpp                            # Purpose/Owner/PoolKind/ResidencyState、PoolSpec、BudgetPlan、
                                         # StateLayout(Entry)、Lease、PoolStats、Stats、HostBacking
    backend.hpp                          # 抽象 IMemoryBackend（device_alloc/free、memory_info、
                                         # host_alloc/free、h2d/d2h/d2d/memset、stream_*、event_*）
    vram_manager.hpp                     # VramManager 类声明（冻结接口；namespace si::memory）
  src/vram_manager.cpp                   # host 侧核心：池/lease/对齐/合并/refcount/fence 回收/
                                         # 状态机/迁移 ticket/generation/统计（仅依赖 IMemoryBackend）
  tests/{fake_backend.hpp,test_vram_manager.cpp,test_vram_residency.cpp,run_tests.sh}
  build_memory.sh                        # -> build/libshallow_infra_memory.a
  README.md
engine/gpu_hip.cpp                       # 薄封装：DeviceBackend v2，仅经 gfx906_memory C ABI（无 hip* 调用）
engine/gpu_matmul_ops.cpp                # W1：gpu_matmul / gpu_moe_grouped 调度
plugins/shallow-infra-backend-hip-gfx906/cpp/
  gfx906_memory_abi.h                    # 冻结 C ABI：si_hip_gfx906_memory_backend() + mem_*/stream_*/event_*
  gfx906_memory.cpp                      # W1 实现：IMemoryBackend + C ABI；全栈唯一 hipMalloc/hipFree/
                                         # hipMemGetInfo/hipHostMalloc/copy/stream/event 调用点
  gfx906_gemm*/gfx906_qsa*/...           # kernel 家族（模型无关，只收 device 指针与运行时 shape）
plugins/shallow-infra-qwen4-core/
  cpp/clevis_plugin_entry.cpp            # EngineRuntime 持有 VramManager 实例/句柄（W5 接入）
  build_clevis_plugin.sh                 # 已加：静态编译 memory/src/*.cpp 并链接入 .so
engine/build_engine.sh                   # 已加：调用 memory/build_memory.sh 并链接 libshallow_infra_memory.a
```

依赖方向（单向，无环）：`model adapter / engine` → `shallow-infra-memory` ← `backend plugin (IMemoryBackend)`。
`memory/` 不 include `engine/`、`plugins/`、`configs/`、HIP；插件/engine 通过 `-I memory/include` 使用同一库。
静态编译关系：`libshallow_infra_memory.a` 同时链接进 standalone engine 与 `shallow-infra-qwen4-core` 插件；
helper `libshallow_infra_hip_gfx906.so` 的 `gfx906_memory.cpp` 提供 `IMemoryBackend` 实例工厂 `si_hip_gfx906_memory_backend()`。

## 3. 接口（`memory/include/shallow_infra/memory/`，冻结，namespace `si::memory`）

```cpp
// 抽象物理后端（由 backend 插件实现：gfx906_memory.cpp；换卡只需换实现）
class IMemoryBackend {
  const char* name();
  void* device_alloc(size_t);  bool device_free(void*, size_t);  bool memory_info(MemoryInfo*);
  void* host_alloc(size_t, bool pinned);  bool host_free(void*, size_t);
  bool h2d/d2h/d2d(void* dst, const void* src, size_t, void* stream);  bool memset_device(...);
  void* stream_create(bool non_blocking);  bool stream_destroy/stream_sync/stream_wait_event/device_sync(...);
  void* event_create(bool blocking);  bool event_destroy/event_record/event_wait/event_sync(...);
  int event_query(void*);  // 1 ready / 0 pending / <0 error
};
// Backend 工厂（C ABI，gfx906_memory_abi.h）：void* si_hip_gfx906_memory_backend();

// 运行时描述（来自 ModelConfig/StateLayout，不含模型常量）
struct PoolSpec { name; Purpose purpose; PoolKind kind; bytes; slot_bytes; alignment; };
struct BudgetPlan { usable_bytes; reserve_bytes; vector<PoolSpec> pools; };
struct StateLayoutEntry { name; Purpose purpose; element_bytes; element_count; layer; alignment; slab; };
struct StateLayout { model_name; model_family; vector<StateLayoutEntry> entries; total_bytes(); to_pool_specs(); };

class VramManager {                       // 由 EngineRuntime 持有；多模块共享句柄/lease id
  bool init(const BudgetPlan&, IMemoryBackend*, std::string* err);
  bool init_from_layout(const StateLayout&, usable_bytes, reserve_bytes, IMemoryBackend*, std::string* err);
  void shutdown();  bool initialized();  IMemoryBackend* backend();

  uint64_t alloc(Owner, Purpose, session_id, bytes, alignment=0);
  uint64_t alloc_in_pool(pool_index, Owner, Purpose, session_id, bytes, alignment=0);
  uint64_t alloc_slot(pool_index, Owner, session_id, slot_index=-1);

  void retain(id);  bool release(id);  bool release_after(id, fence_event);
  size_t poll_reap(event_ready);  size_t reap_all();

  // Residency 状态机 + 迁移 ticket
  bool set_tag(id, layer, block_id, expert_id);
  bool mark_dirty(id, dirty=true);  bool is_dirty(id);  ResidencyState residency(id);
  bool activate(id);  bool deactivate(id);
  bool begin_load(id, dma_event);  bool begin_spill(id, dma_event);  size_t poll_transitions(event_ready);
  uint64_t commit_speculative(id);  bool rollback_speculative(id, fence_event);
  bool pin(id);  bool unpin(id);  bool pinned(id);

  bool lease_info(id, Lease*);  bool lease_valid(id);  uint64_t generation(id);  int32_t refcount(id);
  void* pool_base(pool_index);  size_t pool_bytes(pool_index);  int find_pool(name);
  void stats(Stats*);   // 含 state_counts[ResidencyState::Count]
};

// Host backing 契约（策略模块实现：host 页 / host expert tier / session state store）
class HostBacking {
  const char* name();  void* alloc_host(bytes, pinned);  void free_host(ptr, bytes);
  uint64_t load_to_device(dst_lease_id, dst_offset, host_ptr, bytes);    // copy stream -> event
  uint64_t store_from_device(host_ptr, src_lease_id, src_offset, bytes); // copy stream -> event
};
```

`Purpose`: StaticWeights / ExpertSlotPool / KVCachePages / RecurrentStateSlots / IndexerCache / WorkspaceActivations / SpeculativeState / UploadStaging / TestScratch / Custom。
`Owner`: Engine / DeviceBackend / ExpertCache / PageManager / SessionManager / Indexer / Attention / VectorOps / RecurrentOps / EmbeddingOps / Speculative / Plugin / Test。
`ResidencyState`: FREE / RESERVED / LOADING / READY / ACTIVE / PINNED / EVICTING / SPILLING。

### 3.1 池布局（W5 启动时生成，数值来自 ModelSpec + 实测 16GB 口径）

| 池 purpose | kind | 容量来源 | 使用者 |
|---|---|---|---|
| StaticWeights | Arena | 权重字节数（GGUF 元数据估算） | weights loader / matmul |
| ExpertSlotPool | FixedSlot：slot = gate/up `ff×hidden` + down `hidden×ff` 量化字节 | 专家池预算 ÷ slot 大小（16GB 口径） | ExpertCache → `gpu_moe_grouped` |
| KVCachePages | FixedSlot：slot = `page_tokens*2*kv_dim*elem_bytes`（HBM 活跃页池） | 活跃页数 × slot（15.493 GiB 预算内） | PageManager → QSA attention |
| RecurrentStateSlots | FixedSlot：slot = state+conv_hist 字节 | 并发 session 数 × slot | SessionManager → GDN step |
| IndexerCache | Arena / FixedSlot | per-attn-layer raw tail + pooled k | QsaIndexer / SessionManager |
| WorkspaceActivations | Arena | per-step 最大激活/scratch | 所有算子临时输出 |
| SpeculativeState | Arena / FixedSlot | MTP draft verify 块 tentative 状态与 COW 页 | PageManager/SessionManager / W5 |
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
- `PageManager`：`KVCachePages` 池（可每 attention 层一池）；COW 新页 `alloc_slot`；验证块期间 tentative 页 `mark_dirty` + `rollback_speculative(event)`/`commit_speculative`。
- `SessionManager`：`GdnStateSlots` `alloc_slot`；session 销毁批量 `release_after`；GDN/indexer 状态可经 `HostBacking` spill/resume。
- `ICopyBackend`（W4）真实 GPU 实现：`alloc/allocZero/free_buf` 走 VramManager lease（free → `release` + 边界 reap）；CPU mock 后端用 host 内存，不触 HIP。

## 6. DeviceBackend（W1）适配要求（更新：薄封装 C ABI）

- **新增 `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp`**：实现 `IMemoryBackend`（`memory/include/shallow_infra/memory/backend.hpp`）并导出 `si_hip_gfx906_memory_backend()` 工厂，同时实现 `gfx906_memory_abi.h` 全部 20 个底层 C 函数：
  `si_hip_gfx906_mem_alloc/free/info`（`hipMalloc/hipFree/hipMemGetInfo`）、`mem_host_alloc/free`（`hipHostMalloc/hipHostFree`，pinned）、
  `mem_h2d/d2h/d2d/memset`（copy stream）、`stream_create/destroy/sync/wait_event/device_sync`、`event_create/destroy/record/wait/query/sync`。
  这是**整个新执行链唯一**出现 `hipMalloc/hipFree/hipHostMalloc/hipHostFree/hipMemGetInfo` 的文件。
- **`engine/gpu_hip.cpp` 改为薄封装**：所有设备内存/流/事件/拷贝一律经 `gfx906_memory_abi.h` 的 C ABI 调用（`GpuHandle` 内保存 `void*` 流/事件句柄，不再直接写 `hipStreamSynchronize`/`hipEvent*`/`hipMemcpy`/`hipMalloc`）；文件内不得出现任何 `hip*` 运行时调用（`#include <hip/hip_runtime.h>` 也不需要）；仍用 hipcc 编译（链接 helper 即可）。
- `gpu_alloc(h,n)` → `vram manager handle.alloc(VramOwner::DeviceBackend, VramPurpose::TestScratch, 0, n, 256)`，保存 `ptr→lease_id` 映射返回 `lease.ptr`；`gpu_free` → `release()` + `reap_all()`（或边界回收）；`gpu_upload` → `gpu_alloc` + `mem_h2d`。
- `gpu_create_hip`：DeviceBackend 需要持有/引用进程级 `si::memory::VramManager`（由 engine 注入或取默认句柄）；若其 `initialized()` 为 false（W1 单测），用 `si_hip_gfx906_memory_backend()->memory_info()` 取 `(free,total)`，按 `usable = min(free, 15.493 GiB) - reserve` 调用 `init(minimal_plan, backend, &err)` 初始化最小计划（TestScratch + WorkspaceActivations Arena 池）；W5 正式启动先 `init()` 完整计划，已初始化则复用。
- 内核文件（`gfx906_gemm*/qsa*/vec*/gdn*/moe*/ple*`）禁止任何 `hipMalloc/hipFree/hipHostMalloc/hipHostFree`；只读 `hipMemGetInfo` 仅允许在测试/benchmark 查询出现并须在报告说明。

## 7. 现有 `hipMalloc` 审计（2026-12-27 更新）

| 位置 | 现状 | 处置 |
|---|---|---|
| `plugins/.../cpp/gfx906_memory.cpp`（新增，W1） | 规划为全栈唯一 `hipMalloc/hipFree/hipMemGetInfo/hipHost*` 及流/事件/拷贝调用点 | **W1 实现**；W6 grep 只允许此文件（新链路）+ 旧 v1 legacy |
| `engine/gpu_hip.cpp`（W1 分支） | 目前直接 `hipMalloc/hipFree` 及直接 hip 流/事件 API | **W1 必须改为经 C ABI + VramManager**；改完后 grep `hip` 运行时调用为空 |
| `memory/`（独立库 `shallow-infra-memory`） | 纯 C++17，无 HIP 头、无模型常量，只依赖 `IMemoryBackend` | 保留；`memory/tests/run_tests.sh` 验证 |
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

- 逻辑页 16-token（`ModelSpec.attention.page_tokens`，不是硬编码）；HBM 活跃页池 = `KVCachePages` FixedSlot 池；host 页 = `HostBacking` host cold tier。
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

- CPU 单测（无需 GPU/无需锁）：
  `bash /home/wpp/shallow-infra/memory/tests/run_tests.sh` → `test_vram_manager: OK (59 checks)`、
  `test_vram_residency: OK (55 checks)`（含 StateLayout→PoolSpec/init_from_layout、预算超限零分配、对齐/合并、
  FixedSlot 复用 generation 递增、fence 未就绪不回收、Residency 全状态迁移、commit/rollback、evict+reload、
  state_counts、shutdown 无泄漏）。
- 编译门禁：`memory/include` 与 `memory/src` 无 HIP 头、无 Qwen4 常量（`grep -rn 'hip/\|qwen4\|2048\|248320' memory/` 为空/仅注释）；`memory/build_memory.sh` 产出 `libshallow_infra_memory.a`；engine 与 qwen4-core 插件构建脚本都链接同一库；helper 导出 `si_hip_gfx906_memory_backend` 与 `si_hip_gfx906_mem_*`。
- GPU 门禁（W5/W6）：启动日志打印 `IMemoryBackend::memory_info()` 总/可用、预算、各池容量；`Stats.pool_total_bytes <= usable_bytes`；token 循环内 `Stats.alloc_calls` 不增长（只允许边界 `poll_reap`）；单测峰值显存 < 4 GiB；无独立 `hipMalloc/hipFree`（§7）。
- W6 审核：静态 grep（hip 调用点分类）、`wc -l` 单文件体量、ModelSpec 硬编码扫描、16GB 口径扫描、Residency 语义与上述验收覆盖检查、库依赖方向检查（memory/ 不反向依赖 engine/plugins/model 常量）。
