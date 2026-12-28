# 09 · shallow-infra-memory 核心库与 C ABI v0（d56ef93 NO-GO 整改版 · ABI 0.1.0）
> **进程架构硬约束（2026-12-28 再次确认）：engine-owned single memory service**
> - 一个进程里**只有一个 engine 插件**；model 子插件、硬件后端/算子子插件只是被 engine 载入的执行方
>   （executor），不是内存管理主体。
> - 进程级唯一 memory 服务/实例必须由 **engine 插件（或宿主）持有并只创建/加载一次**
>   （`si_memory_instance_create` 一次；C ABI 进程级单例由唯一 `libshallow_infra_memory.so.0` 承载）。
> - model/backend/算子插件**绝不能**：静态/动态嵌入一份 memory 库实现、编译 `memory/src/*`、
>   定义/内嵌 `MemoryInstance`/`VramManager`/`CBackend`/`g_c_backend` 符号、导入或调用
>   `si_memory_instance_create` / `si_memory_instance_destroy`。
> - 它们只能使用 engine **注入的句柄/函数表**，或直连共享库 C ABI 消费者符号（`si_memory_instance_get`
>   解析到宿主同一 token 以及 `si_*` 操作）；生命周期（create/destroy）始终归 engine/宿主。
> - 本仓库当前 `plugins/shallow-infra-engine` 是唯一 engine 插件（链接 `libshallow_infra_engine_core.so` 与唯一 memory 服务），
>   `plugins/shallow-infra-model-qwen4` 是模型子插件，`plugins/shallow-infra-backend-mi50` 是每卡硬件算子子插件；
>   后两者构建脚本不得链接/嵌入 memory 库实现或编译 `memory/src/*`（仅允许包含纯接口头如 `backend.hpp`）。
>   跨 DSO 门禁 `test_cross_dso_host.c`（host/engine 角色）+ `test_cross_dso_plugin.c`（executor 角色）
>   验证 host 第二次 create → `ALREADY_EXISTS`、插件 `get` 返回同一 token、插件只消费句柄、
>   插件无 create/destroy 导入、无嵌入单例/全局注册表，且 backend/算子插件构建脚本不引用 memory。

> 2026-12-28 更新：旧单体 `shallow-infra-qwen4-core` / `shallow-infra-backend-hip-gfx906` 已拆分为三插件
> `shallow-infra-engine`（唯一 engine/memory owner）+ `shallow-infra-model-qwen4` + per-card `shallow-infra-backend-mi50`，
> 详见 `docs/design/08_ENGINE_MODEL_BACKEND_PLUGIN_LAYOUT.md` §10；本文件中的旧路径均指历史实现。

> **PR #6 范围边界（2026-12-28 用户澄清，最高优先）**
> - **在范围内**：建立显式“显存↔内存互换接口”供 UlaCache/虚拟显存控制器调用：
>   - 页 HBM↔Host RAM：`VramPagePool::promote/demote`（C ABI `si_page_pool_promote/demote`，
>     等价 `begin_load/begin_spill`）——promote 异步 H2D（仅 Reserved/clean READY；dirty READY、
>     InUse/Pinned、FREE/未映射、tainted 一律 fail-closed）；demote 异步 D2H 写回（READY 且
>     refcount0/unpinned；允许 dirty，poll 完成后清 dirty），全程 lease/fence/generation 守卫；
>   - 专家段（host-canonical 只读权重）：内存→HBM 用 `SegmentSlotPool::beginLoad`
>     (`si_segment_pool_begin_load`) 异步 H2D；HBM→内存用显式 `retire(slot, expected_generation,
>     fence)`/`si_segment_pool_retire` 释放 HBM 副本（keep 的 host 权重不动），无空闲槽时返回
>     `BUSY`/`kInvalidSlot`，调用方显式选 victim；无自主 LRU；
>   - Host RAM 侧**不预划大块连续池**：按页/段 pageable 分配（adapter `host_alloc(pageable)` 或
>     调用方直接提供 host buffer），由统一账本/统计（VramManager lease + adapter live_bytes/
>     own HBM/host 归属校验）管理。
> - **明确不在范围内（不是缺口/验收项）**：`plan_residency`、主动预取/LRU/置换调度算法、
>   pageable host 池的连续预分配。本库只提供显式原子接口与物理状态机；何时 swap、选哪个 victim
>   由调用方/NexusDB vram-engine 决定。下文 historical POC 段落或 01/05 的策略设计不构成本 PR
>   验收缺口。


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

- **单一进程级单例 = 单一共享对象（P0-1，跨 DSO）**：`MemoryInstance::global()` / `VramManager` 构造守卫 /
  `CBackend` 全局 bridge 只存在于唯一 `libshallow_infra_memory.so.0`。所有消费方（engine、模型插件、
  C ABI 工具）**必须动态链接**同一 `.so.0`（宿主创建后子 DSO 通过 `si_memory_instance_get` 取同一 token，
  或由宿主注入同一实例）；**禁止把静态 archive 嵌入多个模块**——每嵌入一份就会复制
  `MemoryInstance`/`VramManager`，导致 plugin `si_memory_instance_create` 成功创建第二个实例而不是
  `ALREADY_EXISTS`。`build_memory.sh` 默认只产出 `.so.0.1.0`（静态 archive 非默认产物）。
  `run_tests.sh` 的 **cross-DSO 门禁**构建 host + `dlopen` plugin（二者均动态链接该 `.so.0`），断言
  plugin 第二次 create → `ALREADY_EXISTS`、`si_memory_instance_get` 返回与 host 相同 token、
  plugin 反向 create 后 host 看到同一 token；并用 `nm`/`readelf` 断言 plugin **没有**定义/嵌入
  `si_memory_*`、`MemoryInstance`、`VramManager`、`CBackend`、`g_c_backend` 符号且 `NEEDED`
  为 `libshallow_infra_memory.so.0`。共享库导出仍严格 `si_* only`（`non-si=0`）。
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
  **真实 cdylib 联调已加入门禁**（缺库默认 FAIL；仅显式 `SI_ALLOW_SKIP_NEXUSDB_SMOKE=1` 才记录跳过）：`test_nexusdb_lib_smoke` 通过 `dlopen` 加载已构建的
  `libnexusdb.so`（NexusDB worktree debug cdylib，a6e085f/main@ea40744 源码树一致，51 个
  `si_vram_*` 导出符号），用本库 `VramBackendAdapter` 作为注入 vtable 跑通真实
  `si_vram_engine_create` → `ensure_page`/`lookup_page`/`page_info`（80B 结构，`retiring` 字段）→
  `write_page`/`read_page`（Host-RAM ↔ HBM 经 adapter async copy+fence）→ stale generation
  `SI_VRAM_ERR_STALE_GENERATION` + `last_error` → `promote_page`/`poll`（HBM resident）→
  `acquire_lease`/`release_lease(fence)`（观察 `retiring=1` → poll 后 `retiring=0`、tier 回落
  Host-RAM）→ `si_vram_pte_table_create/begin_update/make_pte/set_pte/publish/commit_generation/
  active_table/device_lookup`（错误 kind 返回 `SI_VRAM_INVALID_PAGE`）→ `stats`/`drop_page`/
  `engine_destroy` 后 adapter/pool/host/event/lease 零泄漏。测试以 `dlopen`/`dlsym` 函数指针调用，
  不静态链接 `-lnexusdb`。`run_tests.sh` 在找不到 cdylib 时默认 **报错退出（FAIL）**，不再静默
  SKIP；只有显式设置 `SI_ALLOW_SKIP_NEXUSDB_SMOKE=1` 时才打印 WARNING 跳过（CI 不得设置）。
  NexusDB 侧 `si_vram_engine_*` 是调用方唯一入口。
- **shallow-infra-memory（C++）只做 HBM/device adapter**：`VramPagePool` 是纯物理匿名页池（Free ↔
  Reserved → Loading → Ready ⇄ InUse → Pinned，Ready → Spilling，Ready → Evicting → Free），**不做**
  PageKey 查找/重复检测/LRU 受害者选择/驱逐策略——何时分配、驱逐谁、往哪层放、何时预取由 NexusDB
  vram-engine 决定并下达指令；无 FREE 页时 `allocPage()` 直接失败（绝不偷页/绝不自己驱逐）。
  `beginLoad` 对 **dirty READY 页 fail-closed（拒绝覆盖）**；丢弃 dirty 内容只能走显式
  `VramPagePool::discard(phys)` / `si_page_pool_discard`（authority-only；仅 Ready、refcount 0、
  非 pinned、无 event/fence/tainted 可丢回 Free 并清 dirty）。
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
| `include/.../vram_manager.hpp` + `src/vram_manager.cpp` | **DEPRECATED 兼容边界（legacy residency/migration C++ 方法带 `[[deprecated]]`，新路径禁止使用）**；共享库内的唯一 HBM 物理账本：`PoolSpec/BudgetPlan`、lease、`alloc_in_pool(alignment)`、`release`/`release_now`、`live_leases()`；单实例构造守卫 |
| `include/.../vram_page_pool.hpp` + `src/vram_page_pool.cpp` | **纯物理** HBM 页池：单 lease 覆盖 arena+generation 表；Free/Reserved/Loading/Ready/InUse/Pinned/Spilling/Evicting；`beginLoad`（dirty READY fail-closed）/`beginSpill`/`releaseAfter`/`retire`/`discard`（显式丢 dirty；事件先建后 record）→ `poll(out_errors)`；`stream_sync` 失败时 taint 页禁止复用；`stats_.owned_events` 真实计数；`busy()`/`shutdown()` 排空自有 event；无 PageKey/LRU/evict/findPage |
| `include/.../device_page_table.hpp` + `src/device_page_table.cpp` | 每 `(session_id, layer, kind)` 一张双缓冲设备 PTE 表，从 pool 0 取 lease；`init → MemoryStatus`；`beginUpdate/setPte/clearPte/publishAsync/commitGeneration(fence)/poll`；拒绝计数；`busy()` |
| `include/.../segment_table.hpp` + `src/segment_table.cpp` | `SegmentEntry` + `deviceSegmentLookup` + `SegmentSlotPool`（物理专家段槽，host canonical，无 spill；**已删除自主 LRU/`chooseVictim` 路径**：无 FREE 槽时 `allocSlot()` 返回 `kInvalidSlot`（C ABI `BUSY`）并计 `alloc_full_rejected`，由调用方/NexusDB vram-engine authority 显式选 victim 并调用带 `expected_generation`+fence 的 `retire(slot, expected_generation, fence)`，再 `poll()` 回收；`stream_sync` 失败 taint 槽 fail-closed；`stats_.owned_events` 真实计数）+ `SegmentTable` 双缓冲表 |
| `include/.../internal/double_buffer_table.hpp` | 双缓冲模板：lease+memset_device 清零、event_create→h2d→event_record、record 失败 destroy+`stream_sync` 并检查返回值（同步失败置 `stream_tainted_`，后续 publish/beginUpdate 拒绝且 `busy()` 为真）、`event_query<0` 失败计数+fail-closed、`busy()` |
| `include/.../instance.hpp` + `src/instance.cpp` | 单实例 `MemoryInstance`：**位于唯一共享库内（跨 DSO 单例）**；持有并注入唯一 `VramManager`；外部句柄注册表（index+generation token）；`create/destroy/get/addHandle/removeHandle`；`destroy` 要求 `handles==0 && live_leases()==0` 否则 BUSY；C API 生命周期锁串行化 create/get/destroy/live_handles（P1-1） |
| `include/.../nexusdb_vram_engine.h` | vendored NexusDB main@ea40744 C ABI（唯一权威接口，原样拷贝 + 6 行 provenance；main 头 434 行，含 80B `si_vram_page_info_t`/`retiring` 语义） |
| `include/.../nexusdb_adapter.hpp` + `src/nexusdb_adapter.cpp` | 薄 device adapter：实现 `si_vram_backend_ops_t`（HBM=manager lease，HostRam=pageable host_alloc，async copy+fence，失败 fail-closed）。**P0-2**：6 个 C vtable 回调全部 `try/catch(...)` 隔离且不抛；`allocate`/`beginCopy` 强异常安全（push_back 抛 `bad_alloc` 时回滚 lease/host、销毁 event、必要时 `stream_sync` 排空；失败则 taint 双槽）；`markFenceReady`/`trackFence` 为 `noexcept` 并返回 `bool` 失败；`shutdown()` **P1-2**：先 `stream_sync` 排空在飞 copy（失败返回 false 且保留状态可重试）再销毁 event/释放 slot |
| `include/.../abi.h` | C ABI 0.1.0：版本、错误码 0..13、`si_memory_struct_header_t`、`si_memory_backend_ops_t` 纯 C 函数表（含 stream/event/memset/host_alloc）、`si_memory_instance_desc_t{header, ops*, hbm_budget_bytes}` |
| `include/.../c_api.h` | 纯 C 自包含 C ABI：实例、页池、页表、segment 池/表、纯 device helpers、布局 `_Static_assert` |
| `include/.../page_types.hpp` | `PageKind`、8 态 `PageState`、16B `Pte`、`kPte*`、`deviceLookup()`（不含 PageKey） |
| `include/.../c_backend.hpp` + `src/c_backend.cpp` | 纯 C 函数表 → `IMemoryBackend` 的 C++ 封装 |
| `src/c_api_internal.hpp`、`src/c_api_manager.cpp`、`src/c_api_paging.cpp`、`src/c_api_segment.cpp` | C ABI 实现：`SI_MEMORY_CAPI_TRY/CATCH` 异常隔离；**P1-1** 生命周期互斥锁覆盖 create 的 `created()` 检查+`inst.create`+`g_c_backend` 赋值与 destroy 的 `instanceAlive`+`inst.destroy`+`g_c_backend.reset` 全区间（消除 TOCTOU）；P2-4 错误码统一（实例存在错误 token → `INVALID_ARGUMENT`，无实例 → `NO_INSTANCE`）；外部句柄注册表 lookup/remove |
| `memory/abi_exports.map` | linker version script：只导出 `si_*` |
| `tests/*` | CPU-only 测试（见 §7），含 throwing allocator、并发/TSan、跨 DSO host+plugin 探针 |
| `build_memory.sh`、`tests/run_tests.sh` | 构建 + 测试门禁（plain + ASan/UBSan + TSan + 跨 DSO + 符号 + C11/C++ 布局 + 真库 smoke） |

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
- **C++ API 不对外导出；共享库仅暴露 `si_*`**（`-fvisibility=hidden -fvisibility-inlines-hidden` +
  version script 双重保证，`nm -D` 门禁验证 `non-si == 0`）。因此 **C ABI 是唯一跨 DSO 消费接口**：
  engine/plugin/工具必须动态链接唯一 `libshallow_infra_memory.so.0` 并调用 `si_memory_*`；静态 archive
  不再是多模块交付形式（`build_memory.sh` 默认只构建 `.so.0.1.0`；`SI_MEMORY_BUILD_LEGACY_STATIC=1`
  仅保留给旧单二进制 legacy 兼容测试，明确警告禁止多模块嵌入）。旧 engine/qwen4-core 的 C++ `VramManager`
  路径属于 **legacy 兼容边界**（`[[deprecated]]`），不作为新模块模板，后续迁移到共享库 C ABI。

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
- 线程契约（P1-1/P1-6 统一）：**C ABI 实例生命周期**（`si_memory_instance_create/get/destroy/
  live_handles`）由库内同一把生命周期 mutex 串行化（跨 DSO 也因唯一共享库而共享），create/destroy
  与 `CBackend` 所有权在同一临界区完成（无 TOCTOU；`test_instance_concurrent` plain/ASan/TSan 门禁）；
  **句柄注册表**有内部 mutex；**控制面对象**（`MemoryInstance` 内部的 `VramPagePool`/`DevicePageTable`/
  `SegmentTable`/`VramManager`）本身**非线程安全**，由单一控制线程在 token/边界串行调用，且不得与
  该句柄的 destroy 并发；device kernel 只读不变 device 指针，不得与控制面并发写同一 active 表
  （由双缓冲 + generation 发布协议保证）。`instance.hpp` 与本节口径一致。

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
  copy 或 tainted 的 slot 返回非零（fail-closed）；`HBM↔HostRam` 之外（含 Store tier）拒绝；未知/已消费
  fence 返回非零并计 `fence_errors`；调用方 compute fence 可经 `markFenceReady`/`trackFence`
  （`noexcept`，失败返回 false）注册。
- **P0-2 异常隔离/强异常安全**：`VramBackendAdapter` 的全部 6 个 `si_vram_backend_ops_t` 回调
  （allocate/deallocate/read_slot/write_slot/begin_copy/poll_fence）在 C vtable 边界 `try/catch(...)`
  兜底并返回错误码（`callback_exceptions` 计数），异常绝不穿越 C ABI 进入 Rust；`allocate` 在
  `slots_.push_back` 抛 `bad_alloc` 时释放已取得的 HBM lease 或 host 分配；`begin_copy` 在
  `event_create/h2d/d2h/event_record/pending_.push_back` 任一抛异常时销毁 event、对已发起拷贝
  `stream_sync` 排空（失败则 taint 双槽）、返回错误且不泄漏；`VramManager::alloc_in_pool` 也改为
  先构造（可能抛异常）后提交，避免半分配 lease。throwing allocator (`operator new` countdown)
  测试 `test_vram_adapter_throw` 证明无论异常落在何处都不跨 vtable 且零泄漏。
- **P2-3 stream_sync 失败 fail-closed**：页池 `beginLoad/beginSpill`、`SegmentSlotPool::beginLoad`、
  双缓冲表 `publish`、`VramBackendAdapter::beginCopy/readSlot/writeSlot` 的 `event_record` 失败路径
  均检查 `stream_sync` 返回值；若排空失败：计 `event_errors/copy_errors`，页/槽置 `tainted` 禁止复用
  与释放（shutdown 才释放），双缓冲表置 `stream_tainted_` 并拒绝后续 publish/`busy()` 为真。
- **P1-3 无自主 LRU**：`SegmentSlotPool` 的 `chooseVictim`/LRU 时钟/`out_evicted` 已删除；无 FREE 槽时
  `allocSlot()` 返回 `kInvalidSlot`（C ABI `si_segment_pool_alloc` 返回 `BUSY` 并 `*out_slot =
  SI_MEMORY_INVALID_SLOT`，计 `alloc_full_rejected`）；authority 显式读取 `slot_info` 后调用
  `si_segment_pool_retire(pool, slot, expected_generation, fence)`（generation 不匹配拒绝），
  `si_segment_pool_poll` 回收 Free 后再分配。`SegmentSlotPool` 与 `VramPagePool` 一样只做物理状态机。
- **P2-2 owned_events**：`VramPagePool` 在 `beginLoad`/`beginSpill` 真实 `++stats_.owned_events`，
  `releaseOwnedEvent`/`shutdown` 递减；与 `busy()`/`stats()` 一致。
- **P1-2 adapter shutdown 排空**：`shutdown()`/析构先 `stream_sync(copy_stream_)` 排空全部在飞 copy；
  成功后才销毁 pending 自有 event、释放 HBM lease/host slot；`stream_sync` 失败返回 `false` 且保留
  slots/events 状态（fail-closed，可重试），不会释放仍被在飞拷贝引用的内存。

## 6. C ABI v0.1.0 符号清单（`c_api.h`，纯 C）

- 版本/工具：`si_memory_abi_version`、`si_memory_abi_version_string`、`si_memory_library_version`、
  `si_memory_status_string`、`si_memory_fill_header`。
- 实例：`si_memory_instance_create`、`si_memory_instance_get`、`si_memory_instance_destroy`、
  `si_memory_instance_live_handles`。
- 页池：`si_page_pool_create/destroy/alloc/begin_load/begin_spill/promote/demote/acquire/release/release_after/retire/
  discard/mark_dirty/pin/unpin/poll/in_flight_copies/page_info/page_state/page_ptr/page_generation_table/
  device_base/stats/busy`（**已移除** `find_page/choose_victim/set_session_protected` 等逻辑页策略符号；
  新增 `si_page_pool_discard` 显式丢弃 dirty/clean Ready 页；`begin_load` 对 dirty READY 返回 `BAD_STATE`）。
- 页表：`si_page_table_create/destroy/active_generation/active_buffer_index/active_table/begin_update/
  set_pte/clear_pte/publish_async/commit_generation/poll/publish_generation/committed_publish_count/
  stats/busy`。
- Segment：`si_segment_pool_create/destroy/alloc/slot_info/slot_state/slot_ptr/begin_load/acquire/release/
  release_after/retire/pin/unpin/poll/in_flight_copies/device_generation_table/stats/busy`；
  其中 `si_segment_pool_alloc(pool, &slot)` 无 evicted 出参（无 FREE → `BUSY`，无 LRU）；
  `si_segment_pool_retire(pool, slot, expected_generation, fence)` 带 generation ABA 守卫；
  `si_segment_pool_stats_t.evict_calls` → `alloc_full_rejected`（`slot_info.reserved1` 替代旧 `lru_step`）。
  页池/segment 池 C 结构布局断言（config 24B/stats 112B/96B/slot_info 32B 等）已移入公共头
  `c_api.h` 的 `SI_MEMORY_STATIC_ASSERT`。
  `si_segment_table_create/destroy/active_generation/active_buffer_index/active_table/begin_update/
  set_entry/clear_entry/publish_async/commit_generation/poll/committed_publish_count/stats/busy`；
  纯函数 `si_device_segment_lookup`、`si_make_segment_entry`。
- 纯设备函数：`si_device_page_lookup`、`si_make_pte`。
- 常量：`SI_PAGE_KIND_*`、`SI_PAGE_STATE_*`、`SI_PTE_*`、`SI_SEG_*`、`SI_MEMORY_ERR_*`、
  `SI_MEMORY_INVALID_PAGE/SLOT`。
- 布局静态断言（**P2-1：均在公共头 `c_api.h`/`abi.h`**；`test_c_header_c11.c`/`test_layout_cpp.cpp` 双重验证）：
  header 8B、instance desc 24B、`si_pte_t` 16B、`si_segment_entry_t` 16B、
  `si_page_pool_config_t` 24B、`si_page_info_t` 24B、`si_page_pool_stats_t` 112B（live_bytes@104）、
  `si_page_table_config_t` 24B、`si_page_table_stats_t` 80B、`si_segment_pool_config_t` 24B、
  `si_segment_slot_info_t` 32B（reserved1@24）、`si_segment_pool_stats_t` 96B
  （alloc_full_rejected@40）、`si_segment_table_config_t` 16B、`si_segment_table_stats_t` 80B，及与 NexusDB `si_vram_pte_t`(16B)/kind/flags/tier/
  `si_vram_backend_ops_t`/`si_vram_tier_placement_t`（32B）/`si_vram_object_desc_t`（168B）的对齐断言；
  以及 main@ea40744 新增：`si_vram_page_key_t`(16B)、`si_vram_page_info_t`(80B，`retiring` offset 56、
  `bytes` offset 64、`host_ram_ptr` offset 72)、`si_vram_pte_table_stats_t`(64B)、
  `si_vram_config_t`(88B，`backend` offset 40、`store` offset 48)、`SI_VRAM_ERR_*` 0..16 与
  `si_memory_status_t` 命名空间独立的断言（C11 `_Static_assert` + C++ `static_assert` 双份）。
- `VramManager` 旧 C++ 账本不提供 C ABI 包装（legacy 兼容仅 C++；逻辑页权威由 NexusDB
  `si_vram_engine_*` 取代）。

## 7. 构建产物与测试门禁

`memory/build_memory.sh [out_dir]`（P0-1 默认只构建唯一共享库；不再产出多模块静态 archive）：
- `libshallow_infra_memory.so.0.1.0`（soname `.so.0`，`-fvisibility=hidden -fvisibility-inlines-hidden`
  + `abi_exports.map`），构建后 `nm -D --defined-only` 自动断言 `non-si == 0` 并打印
  `exported/si_*/non-si` 计数（失败即非零退出；当前 `exported=82 si_*=82 non-si=0`（新增 `si_page_pool_discard`、`si_page_pool_promote/demote`））。
- `SI_MEMORY_BUILD_LEGACY_STATIC=1` 仅保留给旧单二进制 legacy 兼容测试（明确打印 deprecation 警告；
  不得用于多模块 plugin/engine 嵌入）。

`memory/tests/run_tests.sh`（CPU-only，plain + ASan/UBSan 各跑一遍 + TSan + 构建/符号门禁 +
跨 DSO 门禁 + 真实库 smoke + POC；**真实 `libnexusdb.so` 缺库默认 FAIL**，除非显式
`SI_ALLOW_SKIP_NEXUSDB_SMOKE=1`）：
- `test_vram_manager` / `test_vram_residency`（legacy deprecated ledger 回归；独立二进制）；
- `test_page_pool`（纯物理页池、lease、checked generation H2D、异步 load/spill、dirty `beginLoad` 拒绝、
  显式 `discard`、owned_events 计数、event_record+stream_sync 双失败 taint、失败注入、`PROT_NONE` guard）；
- `test_page_table`（双缓冲发布/提交/fence/事件失败路径/stream_sync taint/lookup fail-closed）；
- `test_segment_table`（物理槽池无 LRU：满时 alloc 失败 + `alloc_full_rejected`、显式 generation+fence
  `retire`、锁存/失败注入、segment 表双缓冲/lookup 全分支）；
- `test_vram_adapter`（NexusDB `si_vram_backend_ops_t`：HBM lease、Host-RAM、async copy+fence、
  在飞 copy 保护、失败/超时/未知 fence、P1-2 shutdown 先 stream_sync 排空 + 同步失败保留状态、
  stream_sync 失败 taint、shutdown 零泄漏）；
- `test_vram_adapter_throw`（P0-2：`operator new` countdown 抛 `bad_alloc`，6 个回调异常隔离 +
  allocate/beginCopy 强回滚 + markFenceReady/trackFence noexcept，345 checks）；
- `test_nexusdb_lib_smoke`（**真实 `libnexusdb.so` dlopen smoke**：`NEXUSDB_LIB` 或仓库候选路径；
  建引擎/建页/查询/读写/promote/poll/fence lease retirement(`retiring`) / PTE 双缓冲发布提交/
  `si_vram_device_lookup`/drop/destroy 零泄漏；`retiring=1 → poll → 0`；74 checks；缺库默认 FAIL）；
- `test_instance_c_api`（C ABI 实例/页池/页表/segment、double destroy/stale handle/跨 kind、
  BUSY destroy、discard/dirty fail-closed、promote/demote（dirty D2H writeback、borrowed/FREE
  fail-closed、alias 错误码）、失败注入、错误码（含 P2-4 live_handles bad token →
  `INVALID_ARGUMENT`）、纯 helper；ASan 兼查 UAF）；
- `test_instance_concurrent`（P1-1：4 线程并发 create/get/live_handles/destroy 压力，plain/ASan 与
  TSan 门禁；TSan 二进制在构建阶段单独运行）；
- `test_layout_cpp`（C++ 类型 vs C ABI vs NexusDB ABI 布局静态断言）；
- `test_c_header_c11`（C11 `-Werror` 编译 + 布局 `_Static_assert`）；
- `test_c_host`（纯 C11 运行时：自写 malloc backend 函数表，链接库跑通实例/页池/页表/segment/double destroy）；
- **cross-DSO 门禁**（构建后）：`test_cross_dso_plugin.c` 编成 `libtest_cross_dso_plugin.so` 动态链
  `libshallow_infra_memory.so.0`，`test_cross_dso_host.c` 动态链同一 `.so` 并 `dlopen` 插件；断言
  plugin 第二次 create→`ALREADY_EXISTS`、`get` 返回同一 token、plugin 反向 create host 可见、
  plugin 不含 `MemoryInstance/VramManager/CBackend/g_c_backend/si_memory_*` 定义/本地副本且 `NEEDED`
  为 `libshallow_infra_memory.so.0`；21 checks；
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

### d56ef93 复审（NO-GO）关闭对照

| 编号 | 问题 | 整改 |
|---|---|---|
| P0-1 | 跨 DSO 单实例（静态 archive 每个模块一份 MemoryInstance/VramManager） | `build_memory.sh` 默认仅共享库；README/构建说明强制唯一 `libshallow_infra_memory.so.0` C ABI 动态链接；新增 host+dlopen plugin 跨 DSO 门禁（ALREADY_EXISTS + 同 token + plugin 无嵌入副本/si_* only）；engine/plugin 旧 C++ VramManager 路径标为 deprecated legacy（不 embed MemoryInstance/C API） |
| P0-2 | adapter 6 个 C vtable 回调无异常隔离/回滚 | 全部 `try/catch(...)` 隔离返回错误码；allocate/beginCopy 强异常安全回滚（lease/host/event/stream_sync/taint）；`markFenceReady`/`trackFence` noexcept+bool；throwing allocator 测试 345 checks；`VramManager::alloc_in_pool` 先构造后提交 |
| P1-1 | C API create/destroy TOCTOU | 同一生命周期 mutex 覆盖 created 检查+create+bridge 赋值与 alive+destroy+bridge reset；统一 `instance.hpp`/docs 线程契约；`test_instance_concurrent` plain/ASan + TSan |
| P1-2 | adapter shutdown 未排空在飞拷贝 | shutdown/析构先 `stream_sync(copy_stream_)`（失败返回 false 保留状态可重试），成功后才销毁 event/释放 HBM/host slots；测试覆盖在飞 copy + sync 失败重试 |
| P1-3 | SegmentSlotPool 自主 LRU；legacy VramManager 弃用 | 删除 LRU/`chooseVictim`/`out_evicted`；无 FREE 返回 `kInvalidSlot`/`BUSY`+`alloc_full_rejected`；authority 显式 `retire(slot, expected_generation, fence)`；删除 C ABI evicted 出参；VramManager legacy residency/migration 方法 `[[deprecated]]` + 文档兼容边界 |
| P1-4 | `beginLoad` 覆盖 dirty READY | `beginLoad` 对 dirty READY fail-closed；新增 `VramPagePool::discard`/`si_page_pool_discard`（authority-only 显式丢弃）；测试验证数据不被覆盖、discard 后 Free+清 dirty |
| P2-1 | 公共头缺布局断言 | 全部 POD 尺寸/关键 offset 移入 `c_api.h` `SI_MEMORY_STATIC_ASSERT`（config/info/stats/slot_info/table config+stats 等） |
| P2-2 | `owned_events` 恒 0 | beginLoad/beginSpill 递增、releaseOwnedEvent/shutdown 递减并测试 |
| P2-3 | `stream_sync` 返回值未检查 | 所有 record 失败路径检查 sync；失败计数并 taint 页/slot/双缓冲表，fail-closed 禁止复用/publish/busy 保护 |
| P2-4 | `live_handles` 错误码不一致 | 实例存在→`INVALID_ARGUMENT`，无实例→`NO_INSTANCE`；测试覆盖 |
| P2-5 | smoke 缺库静默 SKIP | `run_tests.sh` 缺库默认 FAIL；仅显式 `SI_ALLOW_SKIP_NEXUSDB_SMOKE=1` 才 WARNING 跳过 |
| P2-6 | 文档卫生/重复行 | docs 09/README 重写更新，删除重复项与静态 archive 推荐 |

## 9. 未决/残余风险

0. **范围说明**：UlaCache/虚拟显存控制器当前只需显存↔内存显式互换接口；主动 LRU / segment
   prefetch / `plan_residency` 调度决策**不在本 PR 范围，不是缺口或验收项**；Host RAM 不预划大块
   连续池，按页/段 pageable 分配由统一账本/`host_alloc` 管理。
1. **Rust 真实库集成（已补 smoke，非生产默认链）**：`test_nexusdb_lib_smoke` 通过 `dlopen` 加载已构建的
   NexusDB debug cdylib 跑通真实 `si_vram_engine_*` 端到端；当前 cdylib 来自 NexusDB
   `.worktrees/vram-engine/target/debug`（源码树 a6e085f 与 main@ea40744 的 vram-engine 源码/头一致）。
   缺少 `libnexusdb.so` 时 run_tests 默认 FAIL（显式 `SI_ALLOW_SKIP_NEXUSDB_SMOKE=1` 才跳过并告警）；
   生产构建仍需把 NexusDB cdylib 纳入发布/部署物并链接调用 `si_vram_engine_*`（本 PR 仅做 adapter 与
   smoke，不把 Rust 库纳入 shallow-infra 构建产物）。
2. **外部 compute fence 集成**：adapter 支持 `markFenceReady`/`trackFence` 注册调用方 compute fence；
   GPU 后端 event→fence id 的生产注册点属阶段 4 接线，当前未知 fence fail-closed。
3. **多流接线**：C ABI 默认 `copy_stream=nullptr`（backend 立即完成语义）；生产 compute/copy 多流与
   token 边界双缓冲接线属阶段 4。
4. **legacy VramManager / engine/qwen4-core 兼容边界**：`MemoryInstance::global()` 占用单实例计数；同一进程若
   同时构造 legacy `VramManager` 会抛 `std::logic_error`（fail-fast 设计）。`VramManager` 的
   residency/migration 方法已 `[[deprecated]]`，仅旧单二进制 legacy 测试/旧 engine 路径使用；旧 engine/
   qwen4-core 构建脚本已改为动态链接唯一 `.so.0`（NEEDED）且只编译 deprecated `vram_manager.cpp`
   兼容对象（不再嵌入 `.a`/`MemoryInstance`/C API），其完整 C ABI 迁移属阶段 4；新模块/插件必须
   直接走共享库 `si_*`。
5. **文档 01/05 历史 POC 段落**：POC 以 `si::state_paging` 命名空间保留为历史原型（含其自身 PageKey/LRU）；
   生产口径以本文与 01 §3.6/§3.7、05 §3.5 为准，POC 不再作为权威。
