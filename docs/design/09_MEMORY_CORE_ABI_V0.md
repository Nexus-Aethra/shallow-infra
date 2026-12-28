# 09 · shallow-infra-memory 核心库与 C ABI v0（Memory Core & ABI v0）

分支：`gpu/memory-core-impl`（基于 `gpu/state-paging-poc@a1aecb8`，独立 worktree `/home/wpp/si-wt/memory-core-impl`）。
本文冻结 `shallow-infra-memory` 的第一版生产核心（ABI v0）：文件落点、C ABI 符号、单实例契约、与
NexusDB vram-engine 的边界、测试与未决点。分层权威定义见 `01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md` §3.6/§3.7。

## 1. 范围与分层（单一权威）

- **NexusDB vram-engine**（宿主侧软件虚拟显存引擎，唯一放置/映射/预算/驱逐策略权威；接口 `ITierStore` /
  `IResidencyCatalog`，实现位于 NexusDB 侧）：统一虚拟页表/逻辑页、HBM↔Host RAM↔NexusDB page store 三级
  tier manager、UlaCache 式跨层关联/lease/generation/COW/savepoint、`ResidencyCatalog/ObjectDesc`
  （非专家参数 ExtentMap、专家 SegmentTable、运行态 PageTable、PLE HostMmap）。
- **shallow-infra-memory（本库，只执行）**：`IMemoryBackend` 原始 alloc/H2D/D2H/event/device ptr +
  `VramPagePool`（HBM 物理页）+ `DevicePageTable`/`SegmentTable`（active device PTE / segment 发布）+
  C ABI v0。**不**实现持久化/WAL/前缀缓存/文件页存储/驱逐策略；**不**保留第二套 VramManager 权威
  （旧 `VramManager` 仅为兼容而保留，新路径不使用它建 lease）。
- **IPageBackingStore**（`page_backing_store.hpp`）：第二步冷层契约，由 NexusDB storage engine /
  shallow-infra-store 适配器实现；本库只定义接口。`residency_catalog.hpp` / `tier_store.hpp` 同理——
  只含接口、枚举、POD 与纯校验函数，无存储实现、无模型常量、无 HIP 头。
- 第一阶段只打通 HBM↔host RAM（pageable RAM backing + 小 pinned staging ring，预算默认 4 MiB <
  `ulimit -l`≈8 MiB；GTT 待验证），不做 NVMe 热路径/per-token 调度；第二阶段接 `IPageBackingStore`。
- 热路径禁止 per-token SQL/JSON/Vec 反序列化/WAL fsync/`ITierStore` 调用；kernel 只读 device 指针
  （`deviceBase()`、`deviceGenerationTable()`、`activeTable()+activeGeneration()`）。

## 2. 文件清单

| 文件 | 角色 |
|---|---|
| `memory/include/shallow_infra/memory/page_types.hpp` | `PageKind{Kv=0,Indexer=1,Gdn=2,Ple=3,Mtp=4}`、`PageKey`、8 态 `PageState`（含 `Spilling`）、16B `Pte`、`kPte*` 标志、`kInvalidPage`、纯函数 `deviceLookup()`（fail-closed：空表/越界/未 VALID/LOADING/phys 越界/kind 不匹配/页代际不匹配 → `kInvalidPage`） |
| `memory/include/shallow_infra/memory/vram_page_pool.hpp` + `src/vram_page_pool.cpp` | `VramPagePool`：HBM 连续物理页池，8 态状态机，lease/refcount，pin，session 保护，LRU 受害者选择（仅 `READY && refcount==0 && !pinned && !dirty && !session_protected && 无 event/fence`），异步 `beginLoad/beginSpill`，`releaseAfter/retire(fence)`，`poll()` 边界完成，设备侧页代际数组，**dirty fail-closed**（dirty 页不可被隐式驱逐、不可直接 retire/releaseAfter，必须 `beginSpill→poll→retire(fence)→poll`） |
| `memory/include/shallow_infra/memory/device_page_table.hpp` + `src/device_page_table.cpp` | `DevicePageTable`：每 `(session_id, layer, PageKind)` 一张双缓冲设备 PTE 表；`beginUpdate/setPte/clearPte/publishAsync/commitGeneration(fence)/poll`；statistics 用真实拒绝计数 `rejected_update_inflight/rejected_update_pending_commit/rejected_commit_not_ready/rejected_commit_fence_pending/rejected_commit_no_pending` |
| `memory/include/shallow_infra/memory/internal/double_buffer_table.hpp` | 内部模板 `DoubleBufferTable<EntryT>` + `TableBufferStats`：双缓冲发布/commit/fence 机制，供 `DevicePageTable` 与 `SegmentTable` 复用（只复用机制，不混用语义） |
| `memory/include/shallow_infra/memory/segment_table.hpp` + `src/segment_table.cpp` | `SegmentEntry`（16B `{slot, generation, flags, expert_id}`）+ `deviceSegmentLookup()` + `SegmentSlotPool`（HBM 专家段槽池，无 dirty/spill 语义，host canonical 缓存）+ `SegmentTable`（每层一张双缓冲表，`setEntry/clearEntry/publishAsync/commitGeneration/poll`） |
| `memory/include/shallow_infra/memory/page_backing_store.hpp` | `IPageBackingStore` 接口 + `PageBackingInfo/Quota/Stats`（逻辑页 extents/host backing/load/store/spill/evict/savepoint/COW/配额，第二步冷层） |
| `memory/include/shallow_infra/memory/tier_store.hpp` | `ITierStore` 接口 + `MemoryTier{Hbm,HostRam,Store}` + `TierPageInfo/TierStoreQuota/TierStoreStats` + `kDefaultStagingPinBudgetBytes=4MiB`（NexusDB vram-engine 统一虚拟页表/三级 tier 契约，控制面） |
| `memory/include/shallow_infra/memory/residency_catalog.hpp` | `ObjectClass`、`MappingKind`、`ResidencyPolicyBits`、`QuantLayout`、`TierPlacement`、`ObjectDesc`、`defaultMappingKind/defaultPolicy/objectDescCoherent()`、`IResidencyCatalog` |
| `memory/include/shallow_infra/memory/abi.h` | 版本头与导出宏（见 §3） |
| `memory/include/shallow_infra/memory/c_api.h` | C ABI v0 分页面（VramPagePool / DevicePageTable / 纯 lookup） |
| `memory/include/shallow_infra/memory/instance.hpp` + `src/instance.cpp` | `MemoryInstance` 单实例契约（见 §4） |
| `memory/src/c_api_manager.cpp`、`src/c_api_paging.cpp` | C ABI v0 实现（实例/版本；页池/页表/设备 lookup） |
| `memory/tests/{mock_backend.hpp, mock_backing_store.hpp, test_*.cpp/c}` | CPU/mock 单测（见 §8） |
| `memory/build_memory.sh`、`memory/tests/run_tests.sh` | 构建与测试脚本 |
| `pocs/state_paging/tests/test_tier_catalog.cpp` | 第一阶段原型：ObjectDesc/catalog 校验 + HBM↔RAM 两级路径（pageable RAM + pinned staging ring + PTE 代际 stale 检测） |

未触碰：`pocs/state_paging/` 原有 191 checks 源码（仅 `run_tests.sh` 追加第二个原型二进制）、`engine/`、插件、主仓 `main@a1625bc`。

## 3. 版本头与 ABI 政策（`abi.h`）

- `SI_MEMORY_ABI_MAJOR=0`、`MINOR=0`、`PATCH=0`，`SI_MEMORY_ABI_VERSION = (major<<16)|(minor<<8)|patch`；
  字符串 `"0.0.0"`；soname `libshallow_infra_memory.so.0`；库版本串 `"0.0.0-abi0"`。
- 导出宏 `SI_MEMORY_API`：共享构建定义 `SI_MEMORY_BUILDING_SHARED`（GCC visibility default / Windows dllexport），
  消费方定义 `SI_MEMORY_USING_SHARED` 时走 dllimport。共享库以 `-fvisibility=hidden` 编译，**只导出 `si_*` C ABI 符号**；
  C++ API 随静态库 `libshallow_infra_memory.a` + 头文件交付（也可被插件内嵌）。
- 所有输入 POD 结构首成员为 `si_memory_struct_header_t{struct_size, abi_version}`；调用方必须用
  `si_memory_fill_header(&hdr, sizeof(hdr))` 填写。库校验：major 不等 → `UNSUPPORTED_VERSION`；
  `struct_size < sizeof(库内置版本)` → `INVALID_ARGUMENT`。字段只允许追加（append-only）。
- `typedef void * si_memory_event_t`：调用方拥有的 backend event/fence 句柄，库只查询/等待，不负责创建/销毁
  （页池自建的 copy event 由页池在 `poll()` 完成时销毁，计入 `owned_events`）。
- ABI 变更流程：追加字段/符号保持 v0；任何删除/重排/语义破坏必须 `SI_MEMORY_ABI_MAJOR++` 且 soname 同步升主版本。
- C 函数表直连（Clevis direct vtable，07 文档 P3 目标）**不属 ABI v0**，留待后续。

## 4. 单实例所有权 / 句柄 / 生命周期契约

- 每进程唯一 `si::memory::MemoryInstance`（`MemoryInstance::global()`；C ABI 句柄即其地址哨兵）。
- `create(backend, backing=optional)`：已有实例 → `ALREADY_EXISTS`（不触碰原实例）；backend 为空 → `INVALID_ARGUMENT`；
  `backing->apiVersion()` 不匹配 → `UNSUPPORTED_VERSION`。`backend` 与可选 `backing` 为借用指针，须比实例长命。
- `destroy()`：仍有任何子句柄（C ABI `si_page_pool_t`/`si_page_table_t`，或 C++ `addHandle()` 计数）→ `BUSY`；
  成功时 `manager_.shutdown()` 并清除绑定；之后可再次 `create`。
- 子句柄：`si_page_pool_create` / `si_page_table_create` 从当前实例创建（实例不存在 → `NO_INSTANCE`），
  `addHandle()`；`*_destroy` 做 magic 校验、调用对象 `shutdown()`、`removeHandle()`、释放包装体；
  重复 destroy/野指针 → `INVALID_ARGUMENT`。句柄不可拷贝/引用计数，create/destroy 一一对应。
- C++ 侧 `MemoryInstance::manager()` 仅为旧 `VramManager` 兼容保留；新路径不建 lease、不作为逻辑页权威。

## 5. C ABI v0 符号清单（`c_api.h` + `c_api_manager.cpp` + `c_api_paging.cpp`）

- 版本与工具：`si_memory_abi_version`、`si_memory_abi_version_string`、`si_memory_library_version`、
  `si_memory_status_string`、`si_memory_fill_header`。
- 实例：`si_memory_instance_create`、`si_memory_instance_get`、`si_memory_instance_destroy`、`si_memory_instance_live_handles`。
- 页池：`si_page_pool_create/destroy/alloc/find_page/begin_load/begin_spill/acquire/release/release_after/retire/mark_dirty/pin/unpin/set_session_protected/poll/in_flight_copies/page_info/page_state/stats/choose_victim/device_base/generation_table`。
- 页表：`si_page_table_create/destroy/active_generation/active_buffer_index/active_table/device_buffer/begin_update/set_pte/clear_pte/publish_async/commit_generation/poll/publish_generation/committed_publish_count/stats`。
- 纯设备函数：`si_device_page_lookup`（与 `deviceLookup` 同语义）、`si_make_pte`。
- 常量：`SI_PAGE_KIND_*`（Kv=0…Mtp=4）、`SI_PAGE_STATE_*`（Free=0…Evicting=7）、`SI_PTE_VALID/DIRTY/LOADING/PINNED`、
  `SI_MEMORY_INVALID_PAGE/SI_MEMORY_INVALID_SLOT=0xFFFFFFFF`。
- 状态码映射：空参数/坏 header → `INVALID_ARGUMENT`；未初始化 → `NOT_INITIALIZED`；越界 → `OUT_OF_RANGE`；
  `allocPage()==kInvalidPage`（无合法干净受害者）→ `BUSY`；状态机拒绝 → `BAD_STATE`；`commitGeneration` 拒绝 →
  `NOT_READY`；`ALREADY_EXISTS`/`NO_INSTANCE`/`UNSUPPORTED_VERSION`/`ALLOC_FAILED` 见 §4 与 `si_page_pool_create`。
- 说明：`SegmentTable` 的 C ABI 导出**尚未纳入 v0**（C++ API 已交付）；待 ABI 追加审核后补 `c_api_segment` 符号。
- 注意：C ABI 默认 `copy_stream=nullptr`（默认流/立即完成语义由 backend 决定）；生产多流接线属后续阶段 4。

## 6. 构建产物（`memory/build_memory.sh`）

- 静态：`<out>/libshallow_infra_memory.a`（PIC 目标，`-std=c++17 -O3 -fPIC -Wall -Wextra -fopenmp`；保持 `engine/build_engine.sh`
  依赖的产物名与路径）。
- 共享：`<out>/libshallow_infra_memory.so.0.0.0`（soname `libshallow_infra_memory.so.0`，符号仅 `si_*`），附 `.so.0`/`.so` 软链。
- 依赖面：仅 `IMemoryBackend`（`backend.hpp` 自身只含 `<cstddef>/<cstdint>`）；无 HIP 头、无 Qwen4 常量、无固定几何
  （页数/页大小/逻辑页数/专家数全部来自运行时配置）。

## 7. 生产语义相对 POC 的收紧

1. `chooseVictim` 跳过 dirty 页；`allocPage` 无干净受害者返回 `kInvalidPage` 并计 `dirty_victims_skipped`（POC 曾直接 drop dirty）。
2. `retire` / `releaseAfter`（最后一个 lease）拒绝 dirty 页并计 `dirty_retire_rejected`；必须先 `beginSpill→poll` 清 dirty。
3. `beginLoad` 允许 `Reserved/Ready` 重载，但拒绝 `Ready` 且 `refcount!=0 || pinned || dirty` 的覆盖写。
4. `beginSpill` 拒绝 session 保护页。
5. `SegmentSlotPool` 无 dirty/spill（专家段为 host canonical 缓存，淘汰即丢、重载从 host/NexusDB 来）。
6. `DevicePageTable` 与 `SegmentTable` 共用 `internal::DoubleBufferTable` 机制但保持独立类型/语义/校验函数。

## 8. 测试（`memory/tests/run_tests.sh`，CPU-only）

| 测试 | 覆盖 |
|---|---|
| `test_vram_manager`、`test_vram_residency`（既有） | 旧 VramManager 59+55 checks 回归保持 |
| `test_page_pool` | init 校验、alloc/LRU 驱逐、代际递增+设备代际表、异步 load、refcount/pin/session/LOADING/EVICTING 保护、retire/releaseAfter fence、dirty fail-closed 全链路（spill→poll→retire→reap→复用）、stats、无泄漏（`be.live_bytes==0 && be.events_live==0`） |
| `test_page_table` | 未映射 fail-closed、publish/commit 代际、双缓冲不撕裂、pending/inflight/fence/not-ready/no-pending 拒绝计数、PTE flags（VALID/LOADING/DIRTY）、stale 代际（ABA）、clearPte hole、kind 校验、多表隔离、shutdown 无泄漏 |
| `test_segment_table` | 槽池分配/复用代际、IN_USE/LOADING/PINNED/EVICTING 不可驱逐、fence 回收、字节往返；SegmentTable 初始 fail-closed、发布/提交、双缓冲、stale 槽代际、hole、expert_id/越界/LOADING 校验、层隔离、无泄漏 |
| `test_backing_store` | `IPageBackingStore` 接口契约（extent/pin/load/store/spill/evict/savepoint/rollback/COW/quota/stats）+ HBM 层集成（authority→H2D→PTE→dirty→spill→retire→store/evict→reload） |
| `test_instance_c_api` | 版本/头校验、单实例创建/重复 `ALREADY_EXISTS`/销毁 `BUSY`/重建、页池与页表 C ABI 全链路、`si_device_page_lookup` 陈旧/越界/未映射 fail-closed、magic 重复 destroy、无泄漏 |
| `test_c_header_c11` | `abi.h`+`c_api.h` 纯 C11 `-Werror` 编译通过 |
| POC `pocs/state_paging/run_tests.sh` | 原 191 checks（POC 页池/页表）+ 新 `test_tier_catalog`（ObjectDesc 四类默认映射/policy 校验、8MiB memlock 下 staging ring 预算、HBM↔RAM 两级路径 + PTE 代际 stale） |

日志记录：`docs/reports/memory-core-impl/TEST_LOG.txt`。

## 9. 未决点（需评审/后续阶段）

1. `SegmentTable` / `SegmentSlotPool` 的 C ABI 导出与 `si_segment_*` 符号命名（本次仅 C++ API）。
2. `MemoryInstance` 内 `VramManager` 的正式退场时机（NexusDB vram-engine 接管逻辑页权威后；
   当前仅兼容保留，文档 01 §3.6 已声明其非权威）。
3. `ITierStore`/`IResidencyCatalog`/`IPageBackingStore` 的实现落在 NexusDB 仓库（本次仅冻结接口与 POC 原型）；
   C 函数表直连（07 文档 P3）与 C ABI 暴露这些接口的形态待定。
4. C ABI 页池/页表当前不接收 `copy_stream`（默认流）；多流接线、C ABI `destroy` 与异常析构的 ABI 边界、
   `instance_destroy` 对未释放 HBM 页的内核级强制回收策略待阶段 4。
5. RAM tier 大量 pageable backing 与 GTT 的实测（`ulimit -l`≈8MiB 约束下 staging ring 大小/槽数调优）待 NexusDB 侧 POC。
6. 文档 01/05 中旧 `VramManager` 相关阶段 2/3 段落尚未整体改写为 NexusDB vram-engine 口径，仅新增 §3.6/§3.7（01）与 §3.5（05）声明分层与单一权威。