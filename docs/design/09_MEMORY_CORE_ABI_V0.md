# 09 · shallow-infra-memory 核心库与 C ABI v0（整改版 · ABI 0.1.0）

分支：`gpu/memory-core-impl`（PR #6）。本文冻结整改后的 `shallow-infra-memory` 生产核心与 C ABI
（0.1.0）：分层与**唯一权威**、文件落点、C ABI 符号、单实例/句柄/销毁契约、事件与失败语义、测试门禁与残余风险。
旧版（0.0.0）把 `ITierStore`/`IPageBackingStore`/`ResidencyCatalog` 作为 C++ 接口并让 `VramPagePool`
自己做 `PageKey` 查找/LRU 驱逐，已被独立 review 判 **NO-GO**；本次彻底移除，NexusDB vram-engine
（Rust，PR #78）是唯一逻辑页/三级 tier/放置/驱逐权威。

## 1. 分层与唯一权威（C++ ↔ Rust C ABI）

```
┌──────────────────────────────────────────────────────────────────────┐
│ Model plugin / engine (control plane: logical objects, prefetch,     │
│ token-boundary planning; hot path reads only device pointers)        │
└───────────────────┬──────────────────────────────────────────────────┘
                    │ NexusDB C ABI  si_vram_*  (authority interface)
┌───────────────────▼──────────────────────────────────────────────────┐
│ NexusDB vram-engine  (Rust, PR #78, src/vram_engine/,                │
│                       include/nexusdb_vram_engine.h)                 │
│  ★ SINGLE AUTHORITY ★                                               │
│  logical pages / unified virtual page table, 3-tier placement         │
│  (HBM ↔ Host RAM ↔ NexusDB page store), eviction policy, UlaCache     │
│  association, lease / generation / COW / savepoint, quotas,          │
│  ResidencyCatalog / ObjectDesc, PLE/PLE page store reuse             │
│  calls DOWN only through si_vram_backend_ops_t (pure C vtable):       │
│    allocate / deallocate / read_slot / write_slot / begin_copy /      │
│    poll_fence                                                         │
└───────────────────┬──────────────────────────────────────────────────┘
                    │ si_vram_backend_ops_t  (injected function table)
┌───────────────────▼──────────────────────────────────────────────────┐
│ shallow-infra-memory (C++) — HBM / device adapter ONLY               │
│  VramBackendAdapter   nexusdb_adapter.{hpp,cpp}                       │
│      HBM slot = 1 lease from single VramManager pool 0;               │
│      Host-RAM slot = backend->host_alloc(pageable);                   │
│      begin_copy = async HBM↔HostRam copy (event created BEFORE copy,  │
│      recorded AFTER) → fence; poll_fence = 1 ready / 0 pending /      │
│      non-zero error (engine rolls pending transition back)            │
│  VramPagePool         physical anonymous HBM pages only;              │
│      NO PageKey, NO findPage, NO LRU/victim/eviction policy,          │
│      NO session protection set, NO dirty write-back policy            │
│  DevicePageTable / SegmentTable   double-buffered active device       │
│      PTE / segment tables (publish → event → commit with fence)       │
│  MemoryInstance + VramManager     single process-wide HBM ledger      │
│  C ABI v0.1.0 (abi.h / c_api.h)   pure C, self-contained, si_* only   │
└───────────────────┬──────────────────────────────────────────────────┘
                    │ IMemoryBackend (abstract plugin interface)
┌───────────────────▼──────────────────────────────────────────────────┐
│ backend plugin (gfx906 HIP; CPU mock in tests)                        │
│  device_alloc/free, h2d/d2h/d2d, memset_device, streams/events        │
└──────────────────────────────────────────────────────────────────────┘
```

- **NexusDB vram-engine（Rust）唯一权威**：逻辑页身份/映射、三级 tier 放置、驱逐/升降级策略、lease/COW/
  savepoint、配额、ResidencyCatalog 与 `si_vram_*` C ABI 全部归它；本库不再定义/实现 `ITierStore`、
  `IPageBackingStore`、`ResidencyCatalog`、`ObjectDesc`/`TierPlacement` 等**第二套权威**，也不再保留
  `tier_store.hpp` / `page_backing_store.hpp` / `residency_catalog.hpp`。
- **对齐 NexusDB C ABI（已合并 main）**：NexusDB PR #78 已独立复审 APPROVE 并合并到
  `main@ea40744837ca7702bcfa9ea48f8bb66dc90587ff`（merge commit；头与 `a6e085f` 逐字相同）。
  本库从 main@ea40744 原样重新 vendor `include/nexusdb_vram_engine.h` 到
  `memory/include/shallow_infra/memory/nexusdb_vram_engine.h`（只加 6 行来源注释，不改一行声明；main 头 434 行）；
  `VramBackendAdapter` 实现其 `si_vram_backend_ops_t`，测试以该头 + 静态断言验证常量/布局一致
  （`si_pte_t`↔`si_vram_pte_t`、页 kind/PTE flag、`si_vram_tier_placement_t`(32B)/
  `si_vram_object_desc_t`(168B) 偏移，以及最新 `si_vram_page_info_t` **80B**、
  `retiring` offset 56、`bytes` offset 64、`host_ram_ptr` offset 72、`si_vram_config_t` 88B、
  `si_vram_pte_table_stats_t` 64B）。
  **真实 cdylib 联调已加入门禁**：`test_nexusdb_lib_smoke` 通过 `dlopen` 加载已构建的
  `libnexusdb.so`（NexusDB worktree debug cdylib，a6e085f/main@ea40744 源码树一致，51 个
  `si_vram_*` 导出符号），用本库 `VramBackendAdapter` 作为注入 vtable 跑通真实
  `si_vram_engine_create` → `ensure_page`/`lookup_page`/`page_info`（80B 结构，`retiring` 字段）→
  `write_page`/`read_page`（Host-RAM ↔ HBM 经 adapter async copy+fence）→ stale generation
  `SI_VRAM_ERR_STALE_GENERATION` + `last_error` → `promote_page`/`poll`（HBM resident）→
  `acquire_lease`/`release_lease(fence)`（观察 `retiring=1` → poll 后 `retiring=0`、tier 回落
  Host-RAM）→ `si_vram_pte_table_create/begin_update/make_pte/set_pte/publish/commit_generation/
  active_table/device_lookup`（错误 kind 返回 `SI_VRAM_INVALID_PAGE`）→ `stats`/`drop_page`/
  `engine_destroy` 后 adapter/pool/host/event/lease 零泄漏。测试以 `dlopen`/`dlsym` 函数指针调用，
  不静态链接 `-lnexusdb`；未找到 `libnexusdb.so` 时打印 SKIP（exit 77 视为非失败），头文件/布局
  契约测试始终运行。NexusDB 侧 `si_vram_engine_*` 是调用方唯一入口。
- **shallow-infra-memory（C++）只做 HBM/device adapter**：`VramPagePool` 是纯物理匿名页池（Free ↔
  Reserved → Loading → Ready ⇄ InUse → Pinned，Ready → Spilling，Ready → Evicting → Free），**不做**
  PageKey 查找/重复检测/LRU 受害者选择/驱逐策略——何时分配、驱逐谁、往哪层放、何时预取由 NexusDB
  vram-engine 决定并下达指令；无 FREE 页时 `allocPage()` 直接失败（绝不偷页/绝不自己驱逐）。
- **物理显存单一账本**：唯一 `MemoryInstance` 持有唯一 `VramManager`，构造即占全局单实例计数（第二次构造抛
  `std::logic_error`）。`MemoryInstance::create(backend, hbm_budget_bytes)` 建单个 Arena 池 `device_arena`
  （Purpose::KVCachePages）；`VramPagePool`、`DevicePageTable`、`SegmentTable`、以及 adapter 的 HBM slot
  全部从该 pool 0 `alloc_in_pool` 取 lease（禁止绕过 manager 直接 `backend->device_alloc`）。
  `budget=0` 时取 `backend->memory_info().free_bytes`，C API 调用方也可显式给 `hbm_budget_bytes`（≥1024）。
- **设备表初始化/H2D 走 backend/事件契约**：generation 表与双缓冲表清零一律 `backend->memset_device`
  （同一 copy stream 上保序），generation 递增用 4 字节 checked `h2d`，绝不在 CPU 直接 memset/写 device
  指针；mock 以 `PROT_NONE` guard 设备内存，任何 CPU 直写会直接段错误（P0-2 门禁）。
- **热路径**：每 token GPU kernel 只读 device 指针（`activeTable()+activeGeneration()`、`deviceBase()`、
  `deviceGenerationTable()`）；禁止 per-token SQL/JSON/Vec 反序列化/WAL fsync/`si_vram_*` 控制调用。

## 2. 文件清单（整改后）

| 文件 | 角色 |
|---|---|
| `include/.../status.hpp` | `MemoryStatus`（0..13，与 `si_memory_status_t` 数值/名称一致） |
| `include/.../backend.hpp` | 抽象 `IMemoryBackend`（alloc/free、mem info、host alloc、h2d/d2h/d2d/memset_device、stream/event） |
| `include/.../vram_manager.hpp` + `src/vram_manager.cpp` | 进程唯一 HBM 物理账本：`PoolSpec/BudgetPlan`、lease、`alloc_in_pool(alignment)`、`release`/`release_now`、`live_leases()`；单实例构造守卫 |
| `include/.../vram_page_pool.hpp` + `src/vram_page_pool.cpp` | **纯物理** HBM 页池：单 lease 覆盖 arena+generation 表；Free/Reserved/Loading/Ready/InUse/Pinned/Spilling/Evicting；`beginLoad`/`beginSpill`/`releaseAfter`/`retire`（事件先建后 record）→ `poll(out_errors)`；失败恢复（Loading 失败回 Reserved、Spilling 失败回 Ready 保留 dirty、Evicting fence 失败保持 Evicting）；`busy()`/`shutdown()` 排空自有 event；`stats` 含 `copy_failures/event_errors`；无 PageKey/LRU/evict/findPage |
| `include/.../device_page_table.hpp` + `src/device_page_table.cpp` | 每 `(session_id, layer, kind)` 一张双缓冲设备 PTE 表，从 pool 0 取 lease；`init → MemoryStatus`；`beginUpdate/setPte/clearPte/publishAsync/commitGeneration(fence)/poll`；拒绝计数；`busy()` |
| `include/.../segment_table.hpp` + `src/segment_table.cpp` | `SegmentEntry` + `deviceSegmentLookup` + `SegmentSlotPool`（物理专家段槽，host canonical，无 spill；LRU 仅用于 **槽池内部物理槽淘汰**，属 HBM 物理分配器行为，不是逻辑页策略；保留 `chooseVictim/allocSlot` 但调用方是 NexusDB 的 Expert 段映射管理者）+ `SegmentTable` 双缓冲表 |
| `include/.../internal/double_buffer_table.hpp` | 双缓冲模板：lease+memset_device 清零、event_create→h2d→event_record、record 失败 destroy+stream_sync、`event_query<0` 失败计数+fail-closed、`busy()` |
| `include/.../instance.hpp` + `src/instance.cpp` | 单实例 `MemoryInstance`：持有并注入唯一 `VramManager`；外部句柄注册表（index+generation token）；`create/destroy/get/addHandle/removeHandle`；`destroy` 要求 `handles==0 && live_leases()==0` 否则 BUSY |
| `include/.../nexusdb_vram_engine.h` | vendored NexusDB main@ea40744 C ABI（唯一权威接口，原样拷贝 + 6 行 provenance；main 头 434 行，含 80B `si_vram_page_info_t`/`retiring` 语义） |
| `include/.../nexusdb_adapter.hpp` + `src/nexusdb_adapter.cpp` | 薄 device adapter：实现 `si_vram_backend_ops_t`（HBM=manager lease，HostRam=pageable host_alloc，async copy+fence，失败 fail-closed） |
| `include/.../abi.h` | C ABI 0.1.0：版本、错误码 0..13、`si_memory_struct_header_t`、`si_memory_backend_ops_t` 纯 C 函数表（含 stream/event/memset/host_alloc）、`si_memory_instance_desc_t{header, ops*, hbm_budget_bytes}` |
| `include/.../c_api.h` | 纯 C 自包含 C ABI：实例、页池、页表、segment 池/表、纯 device helpers、布局 `_Static_assert` |
| `include/.../page_types.hpp` | `PageKind`、8 态 `PageState`、16B `Pte`、`kPte*`、`deviceLookup()`（不含 PageKey） |
| `include/.../c_backend.hpp` + `src/c_backend.cpp` | 纯 C 函数表 → `IMemoryBackend` 的 C++ 封装 |
| `src/c_api_internal.hpp`、`src/c_api_manager.cpp`、`src/c_api_paging.cpp`、`src/c_api_segment.cpp` | C ABI 实现：`SI_MEMORY_CAPI_TRY/CATCH` 异常隔离、外部句柄注册表 lookup/remove（不解引用已释放对象）、各子句柄包装 |
| `memory/abi_exports.map` | linker version script：只导出 `si_*` |
| `tests/*` | CPU-only 测试（见 §7） |
| `build_memory.sh`、`tests/run_tests.sh` | 构建 + 测试门禁（plain + ASan/UBSan + 符号 + C11 + 布局） |

已删除：`tier_store.hpp`、`page_backing_store.hpp`、`residency_catalog.hpp`、`mock_backing_store.hpp`、
`test_backing_store.cpp`、`pocs/state_paging/tests/test_tier_catalog.cpp`（POC 原型 `test_state_paging`
保留，仅作历史原型，不是生产权威）。

## 3. ABI 版本头与政策（`abi.h`，0.1.0）

- `SI_MEMORY_ABI_MAJOR=0`、`MINOR=1`、`PATCH=0`；`SI_MEMORY_ABI_VERSION=(major<<16)|(minor<<8)|patch`；
  `si_memory_abi_version_string()=="0.1.0"`；`si_memory_library_version()=="0.1.0-abi0"`；
  soname `libshallow_infra_memory.so.0`。
- 所有输入 POD 首成员 `si_memory_struct_header_t{struct_size, abi_version}`；调用方用
  `si_memory_fill_header(&hdr, sizeof(hdr))`。库校验：`struct_size` 小于当前最少必需（如 `<sizeof`）→
  `INVALID_ARGUMENT`；major 不匹配 → `UNSUPPORTED_VERSION`。
- `si_memory_instance_desc_t`：`{header, const si_memory_backend_ops_t *backend_ops, uint64_t hbm_budget_bytes}`
  （sizeof=24，静态断言）。**无任何 C++ 指针**（旧 `IMemoryBackend*`/`IPageBackingStore*` 已移除）。
- `si_memory_backend_ops_t`：纯 C 函数表（`header{struct_size,abi_version}`、`user_data`、`name`、
  `device_alloc/free`、`memory_info`、`host_alloc/free`、`h2d/d2h/d2d`、`memset_device`、
  `stream_create/destroy/sync/wait_event`、`device_sync`、`event_create/destroy/record/wait/query/sync`）。
  `instance_create` 校验所有必需回调非空，拷贝 ops 到内部 `CBackend`（全局 bridge 仅由 C API 实例持有）。
  成功码 0 / 失败非 0（event_query 返回 1 完成、0 未完成、<0 失败）。
- 状态码（`si_memory_status_t` 与 C++ `MemoryStatus` 数值/名称一一对应，0..13）：
  `0 OK, 1 INVALID_ARGUMENT, 2 UNSUPPORTED_VERSION, 3 ALREADY_EXISTS, 4 NO_INSTANCE,
  5 NOT_INITIALIZED, 6 ALLOC_FAILED, 7 BAD_STATE, 8 NOT_READY, 9 STALE_GENERATION,
  10 NOT_FOUND, 11 OUT_OF_RANGE, 12 BUSY, 13 INTERNAL`（`si_memory_status_string` 返回对应名）。
  所有导出函数以 `try/catch` 包裹：`std::bad_alloc→ALLOC_FAILED`，其他异常→`INTERNAL`（绝不跨 C 边界抛）。
- **两套错误码命名空间严格独立（不可数值直通）**：NexusDB `SI_VRAM_ERR_*` 为
  `0 OK, 1 INVALID_ARGUMENT, 2 NOT_FOUND, 3 ALREADY_EXISTS, 4 UNMAPPED, 5 STALE_GENERATION,
  6 QUOTA_EXCEEDED, 7 LEASE_CONFLICT, 8 PROTECTED, 9 BUSY, 10 INVALID_STATE, 11 NOT_READY,
  12 NO_FALLBACK, 13 UNSUPPORTED, 14 BACKEND, 15 STORE, 16 INTERNAL`；与 `si_memory_status_t`
  （0..13，语义不同，例如 BUSY 在 NexusDB 是 9、在本库是 12；STALE_GENERATION 是 5 vs 9）
  **数值不兼容**。C 头明确要求显式转换层、禁止跨边界传原始状态值。本库适配器走
  `si_vram_backend_ops_t`，其回调契约只有 `0` 成功 / 非 `0` 失败，**从不**把 `si_memory_status_t`
  或 `SI_VRAM_ERR_*` 数值跨边界传递；`test_c_header_c11.c` / `test_layout_cpp.cpp` 以静态断言钉死
  两套数值并断言命名空间不同（`SI_VRAM_ERR_BUSY != SI_MEMORY_ERR_BUSY`）。
- **NexusDB 头新语义（main@ea40744）**：`si_vram_page_info_t` 80B，`retiring=1` 表示
  fence-bound lease release 正等待 `si_vram_poll()`，期间页保持 InUse 保护、所有修改/rollback/
  snapshot fail-closed，直到 retirement 完成或 fence 失败（`pin/set_in_use` 允许并推迟 retire）；
  `si_vram_poll` 非阻塞并重试孤儿 free；`si_vram_engine_destroy` best-effort 回收残留 backend slots；
  engine 句柄内部同步、PTE `active_table` 指针在下一次 mutating call 前有效；Store 内部由
  PageStore/PageSpace 构成（无独立 `setBackingStore` 导出）；PTE commit 仅接受 `compute_fence_ready`。
  已由静态断言 + 真实库 smoke 覆盖。
- ABI 变更流程：追加字段/符号保持 v0；删除/重排/语义破坏 → `MAJOR++` + soname 升级。
- C++ API 不对外导出：共享库仅暴露 `si_*`（`-fvisibility=hidden -fvisibility-inlines-hidden` +
  version script 双重保证，`nm -D` 门禁验证 `non-si == 0`）；C++ API 随静态库 `libshallow_infra_memory.a` 交付。

## 4. 单实例 / 句柄 / 生命周期 / 销毁契约

- 唯一 `MemoryInstance`（`MemoryInstance::global()`）持有唯一 `VramManager`（构造即占单实例计数）；
  C ABI `si_memory_instance_create` 校验 backend ops 后创建实例与 pool 0 `device_arena`。
  第二次 create → `ALREADY_EXISTS`；`si_memory_instance_get` 无实例 → `NO_INSTANCE`。
- **句柄 token（P0-1）**：C ABI 句柄不是对象指针，而是 `((generation<<32)|(index+1))` 编码的非解引用 token；
  注册表存在 `MemoryInstance::Impl`（mutex + `{ptr, gen, kind}` slots）。`lookupHandle(handle, kind)`
  只按 token 查表校验 generation/kind；`removeHandle` 仅标记空位，从不 `delete`/解引用句柄本身。
  - 重复 `destroy` → `INVALID_ARGUMENT`（ASan/UBSan 下无 UAF；旧版读已释放对象 magic 的 UAF 已消除）。
  - 已销毁句柄再次使用 / 跨 kind（如把 page_table 句柄传给 segment_table_destroy）→ `INVALID_ARGUMENT`。
  - `create` 仅在实例已创建后可用（否则 `NO_INSTANCE`）；`destroy` 成功时调用对象 `shutdown()`、释放其
    lease；对象内部仍有在飞事件/未回收页/未提交 publish 时 `busy()` 为真 → `destroy` 返回 `BUSY`。
- `si_memory_instance_destroy`：`live_handles != 0` 或 `manager.live_leases() != 0` → `BUSY`；
  成功时关闭 manager（释放 arena）、清除绑定；之后 `get` → `NO_INSTANCE`，可再次 `create`。
- **BUSY/排空语义（P1-5）**：页池 `busy()` = 任一页非 Free / 自有 event 未完成 / fence 未回收；
  页表/segment 表 `busy()` = `pendingCommit || uploadInFlight`；`shutdown()` 销毁自有 copy event、
  释放 lease（不销毁调用方 fence）；adapter `shutdown()` 销毁在飞 copy 事件并释放全部 slot。
- 线程契约（P1-6）：控制面对象（`MemoryInstance`/`VramPagePool`/`DevicePageTable`/`SegmentTable`/
  `VramManager`）**非线程安全**，由单一控制线程在 token/边界串行调用；C ABI 句柄注册表有 mutex，
  但对象状态机本身无锁；device kernel 只读不变 device 指针，不得与控制面并发写同一 active 表
  （由双缓冲 + generation 发布协议保证）。

## 5. 数据面/事件/失败语义（P1-2/P1-3）

- `VramPagePool` / `DoubleBufferTable` 的独立「自有 copy event」生命周期严格为：
  1) `event_create`（失败：不发起拷贝，计 `event_errors`，状态不变）；
  2) `h2d`/`d2h`（失败：销毁 event，计 `copy_failures`，状态回退）；
  3) `event_record`（失败：销毁 event + `stream_sync(copy_stream)` 排空无跟踪拷贝，计 `event_errors`，状态回退）；
  4) `poll()` 查 `event_query`：`1` 完成→按状态迁移并销毁 event；`0` 保持 pending；**`<0` 视为失败**：
     计 `event_errors`、销毁 event、fail-closed（Loading→Reserved；Spilling→Ready 保留 dirty；
     Evicting 保持 Evicting 由调用方 fence 语义处理；页表/segment 表发布中止、旧 active 不变）。
- generation 递增使用 checked 4B H2D（同一 copy stream 上晚于该表/池的 memset_device 初始化）；
  `setGeneration` 等价路径检查 h2d 返回值，失败则回滚分配并计数（不会发布未写入的代际）。
- 双缓冲发布/提交：`beginUpdate → setPte/setEntry → publishAsync`（event_create→h2d→record→返回 event）
  `→ poll()` 等待上传完成 `→ commitGeneration(compute_fence)`：compute fence 非空且未 ready 时
  拒绝（`NOT_READY`，fail-closed）；成功后 active buffer 翻转、`activeGeneration` 推进；旧 buffer
  在未被新发布覆盖前保持完整（不撕裂），提交前 active 始终是旧快照。
- `VramBackendAdapter` 的 `begin_copy`/`poll_fence` 遵循同一顺序（见 §1 图）；`deallocate` 对有在飞
  copy 的 slot 返回非零（fail-closed）；`HBM↔HostRam` 之外（含 Store tier）拒绝；未知/已消费 fence
  返回非零并计 `fence_errors`；调用方 compute fence 可经 `markFenceReady`/`trackFence` 注册。

## 6. C ABI v0.1.0 符号清单（`c_api.h`，纯 C）

- 版本/工具：`si_memory_abi_version`、`si_memory_abi_version_string`、`si_memory_library_version`、
  `si_memory_status_string`、`si_memory_fill_header`。
- 实例：`si_memory_instance_create`、`si_memory_instance_get`、`si_memory_instance_destroy`、
  `si_memory_instance_live_handles`。
- 页池：`si_page_pool_create/destroy/alloc/begin_load/begin_spill/acquire/release/release_after/retire/
  mark_dirty/pin/unpin/poll/in_flight_copies/page_info/page_state/page_ptr/page_generation_table/
  device_base/stats/busy`（**已移除** `find_page/choose_victim/set_session_protected` 等逻辑页策略符号）。
- 页表：`si_page_table_create/destroy/active_generation/active_buffer_index/active_table/begin_update/
  set_pte/clear_pte/publish_async/commit_generation/poll/publish_generation/committed_publish_count/
  stats/busy`。
- Segment：`si_segment_pool_create/destroy/alloc/slot_info/slot_state/slot_ptr/begin_load/acquire/release/
  release_after/retire/pin/unpin/poll/in_flight_copies/device_generation_table/stats/busy`；
  `si_segment_table_create/destroy/active_generation/active_buffer_index/active_table/begin_update/
  set_entry/clear_entry/publish_async/commit_generation/poll/committed_publish_count/stats/busy`；
  纯函数 `si_device_segment_lookup`、`si_make_segment_entry`。
- 纯设备函数：`si_device_page_lookup`、`si_make_pte`。
- 常量：`SI_PAGE_KIND_*`、`SI_PAGE_STATE_*`、`SI_PTE_*`、`SI_SEG_*`、`SI_MEMORY_ERR_*`、
  `SI_MEMORY_INVALID_PAGE/SLOT`。
- 布局静态断言（`c_api.h`/`abi.h` + `test_c_header_c11.c`）：header 8B、instance desc 24B、
  `si_pte_t` 16B、`si_segment_entry_t` 16B、`si_page_pool_config_t` 24B、`si_page_info_t` 24B、
  `si_page_table_config_t` 24B、`si_segment_pool_config_t` 24B、`si_segment_slot_info_t` 32B、
  `si_segment_table_config_t` 16B，及与 NexusDB `si_vram_pte_t`(16B)/kind/flags/tier/
  `si_vram_backend_ops_t`/`si_vram_tier_placement_t`（32B）/`si_vram_object_desc_t`（168B）的对齐断言；
  以及 main@ea40744 新增：`si_vram_page_key_t`(16B)、`si_vram_page_info_t`(80B，`retiring` offset 56、
  `bytes` offset 64、`host_ram_ptr` offset 72)、`si_vram_pte_table_stats_t`(64B)、
  `si_vram_config_t`(88B，`backend` offset 40、`store` offset 48)、`SI_VRAM_ERR_*` 0..16 与
  `si_memory_status_t` 命名空间独立的断言（C11 `_Static_assert` + C++ `static_assert` 双份）。
- `VramManager` 旧 C++ 账本不提供 C ABI 包装（legacy 兼容仅 C++；逻辑页权威由 NexusDB
  `si_vram_engine_*` 取代）。

## 7. 构建产物与测试门禁

`memory/build_memory.sh [out_dir]`：
- `libshallow_infra_memory.a`（PIC，`-std=c++17 -O3 -fPIC -Wall -Wextra -Werror`，无 `-fopenmp`）；
- `libshallow_infra_memory.so.0.1.0`（soname `.so.0`，`-fvisibility=hidden -fvisibility-inlines-hidden`
  + `abi_exports.map`），构建后 `nm -D --defined-only` 自动断言 `non-si == 0` 并打印
  `exported/si_*/non-si` 计数（失败即非零退出）。

`memory/tests/run_tests.sh`（CPU-only，plain + ASan/UBSan 各跑一遍 + 构建/符号门禁 + POC）：
- `test_vram_manager` / `test_vram_residency`（legacy ledger 回归）；
- `test_page_pool`（纯物理页池、lease、checked generation H2D、异步 load/spill、dirty fail-closed、
  失败注入 event_create/h2d/d2h/record/query<0、`PROT_NONE` guarded device、busy/shutdown）；
- `test_page_table`（双缓冲发布/提交/fence/事件失败路径/lookup fail-closed）；
- `test_segment_table`（物理槽池 + 双缓冲 segment 表、事件失败、lookup 全分支）；
- `test_vram_adapter`（NexusDB `si_vram_backend_ops_t`：HBM lease、Host-RAM、async copy+fence、
  在飞 copy 保护、失败/超时/未知 fence、shutdown 无泄漏）；
- `test_nexusdb_lib_smoke`（**真实 `libnexusdb.so` dlopen smoke**：`NEXUSDB_LIB` 或仓库候选路径；
  建引擎/建页/查询/读写/promote/poll/fence lease retirement(`retiring`) / PTE 双缓冲发布提交/
  `si_vram_device_lookup`/drop/destroy 零泄漏；上述顺序以 74 checks 覆盖；缺库时 SKIP exit 77）；
- `test_instance_c_api`（C ABI 实例/页池/页表/segment、double destroy/stale handle/跨 kind、
  BUSY destroy、失败注入、错误码、纯 helper；ASan 兼查 UAF）；
- `test_layout_cpp`（C++ 类型 vs C ABI vs NexusDB ABI 布局静态断言）；
- `test_c_header_c11`（C11 `-Werror` 编译 + 布局 `_Static_assert`）；
- `test_c_host`（纯 C11 运行时：自写 malloc backend 函数表，链接库跑通实例/页池/页表/segment/double destroy）；
- `pocs/state_paging/run_tests.sh`（历史原型 `test_state_paging` 191 checks，仅原型）。

日志：`docs/reports/memory-core-impl/TEST_LOG.txt`。

## 8. Review 问题关闭对照（PR #6 NO-GO → 整改）

| 编号 | 原问题 | 整改 |
|---|---|---|
| P0-1 | 子句柄重复 destroy 读已释放 magic（ASan UAF） | 外部注册表 token `(gen<<32)|(idx+1)`，永不解引用句柄；重复/过期/错 kind → `INVALID_ARGUMENT`；ASan 门禁 |
| P0-2 | CPU 直接 memset/写 device 指针 | 全部走 `backend->memset_device`/checked H2D+event；mock `PROT_NONE` guard 设备内存；页面/代际表 init 失败回滚 lease |
| P0-3 | 单实例 VramManager 未接线 | `MemoryInstance` 持有唯一 `VramManager` 并注入 pool0；页池/页表/segment/adapter 全部从 pool0 lease；VramManager 构造守卫 + `release_now/live_leases`；destroy 要求 leases==0 |
| P0-4 | NexusDB authority 边界未接线 | 删除 C++ `ITierStore`/`IPageBackingStore`/`ResidencyCatalog`；页池去 PageKey/LRU/驱逐；vendored `nexusdb_vram_engine.h` + `VramBackendAdapter` 实现 `si_vram_backend_ops_t`；docs 01/05/09 统一单一权威 |
| P0-5 | C ABI 缺 `si_segment_*`/VramManager 包装，死 typedef | 新增完整 `si_segment_pool_*`/`si_segment_table_*`/`si_device_segment_lookup`/`si_make_segment_entry`；删除死 typedef；VramManager 文档声明 legacy 不作 C 包装 |
| P0-6 | C ABI 非自包含（传 C++ 指针、无异常隔离） | `si_memory_backend_ops_t` 纯 C 函数表 + desc 无 C++ 指针；所有 extern "C" 用 `SI_MEMORY_CAPI_TRY/CATCH`；纯 C11 编译+运行测试 |
| P1-1 | 共享库导出非 si_* STL 弱符号 | hidden visibility + `abi_exports.map` + `nm -D` 自动门禁（non-si=0） |
| P1-2 | `event_query()<0` 未处理卡死 | 所有 poll 分支检查 `<0`：计数、销毁自有 event、fail-closed 状态回退/发布中止 |
| P1-3 | copy 在 event_create/record 之前、setGeneration 忽略 h2d 返回值 | event_create→copy→event_record 顺序；record 失败 destroy+stream_sync；generation H2D checked |
| P1-4 | VramPagePool 允许重复 PageKey | PageKey 已彻底移除（物理页池无 key；重复逻辑页由 NexusDB 权威拒绝） |
| P1-5 | destroy 无 BUSY/排空 | `busy()` 覆盖页状态/自有事件/fence/pending publish；destroy 返回 BUSY；shutdown 排空自有事件 |
| P1-6 | 并发契约缺失 | §4 明确单控制线程、token 边界串行、device 只读快照 |
| P1-7 | 配置溢出/kind 校验/错误码 | 实现并测试：超大 page_bytes/溢出→INVALID_ARGUMENT、非法 kind/alignment→INVALID_ARGUMENT、错误码逐路径测试 |
| P1-8 | 测试缺失败注入/guarded device/纯 C 运行/ASan | 全部补齐并作为 `run_tests.sh` 默认门禁（plain+ASan/UBSan） |
| P2 | 布局静态断言/文档口径/TEST_LOG 不实 | C11 `_Static_assert` + C++ `static_assert`；文档/README/TEST_LOG 重写为真实输出 |

## 9. 未决/残余风险

1. **Rust 真实库集成（已补 smoke，非生产默认链）**：`test_nexusdb_lib_smoke` 通过 `dlopen` 加载已构建的
   NexusDB debug cdylib 跑通真实 `si_vram_engine_*` 端到端；当前 cdylib 来自 NexusDB
   `.worktrees/vram-engine/target/debug`（源码树 a6e085f 与 main@ea40744 的 vram-engine 源码/头一致）。
   若仓库/环境没有构建好的 `libnexusdb.so`，run_tests 打印 SKIP，头文件/布局契约测试仍全跑；
   生产构建仍需把 NexusDB cdylib 纳入发布/部署物并链接调用 `si_vram_engine_*`（本 PR 仅做 adapter 与
   smoke，不把 Rust 库纳入 shallow-infra 构建产物）。
2. **外部 compute fence 集成**：adapter 支持 `markFenceReady`/`trackFence` 注册调用方 compute fence；
   GPU 后端 event→fence id 的生产注册点属阶段 4 接线，当前未知 fence fail-closed。
3. **多流接线**：C ABI 默认 `copy_stream=nullptr`（backend 立即完成语义）；生产 compute/copy 多流与
   token 边界双缓冲接线属阶段 4。
4. **legacy VramManager 与单实例守卫共存**：`MemoryInstance::global()` 占用单实例计数；同一进程若同时
   构造 legacy `VramManager` 会抛 `std::logic_error`（fail-fast 设计）。旧单测为独立二进制；迁移期不得混用。
5. **文档 01/05 历史 POC 段落**：POC 以 `si::state_paging` 命名空间保留为历史原型（含其自身 PageKey/LRU）；
   生产口径以本文与 01 §3.6/§3.7、05 §3.5 为准，POC 不再作为权威。
