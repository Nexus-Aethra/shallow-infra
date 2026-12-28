# Backend Driver Contract 与 ModelSlot（阶段 3 初始化层）

- 状态：实现稿（2026-12-29）
- 基线：`shallow-infra main@fa5aec1`；NexusDB `main@0584790`
- 关联：`01`/`02`/`03`/`08`/`09`

## 1. Kernel / Driver 分层

NexusDB `vram_engine` 是显存逻辑页/tier/catalog/PTE/lease/fence 权威，但它不包含任何
HIP/ROCm/显卡型号代码；底层物理显存、拷贝、stream/event 由 `plugins/shallow-infra-backend-*`
下的每卡驱动插件提供。两者按 Linux kernel ↔ driver 模式通过版本化纯 C ABI 联动：

```text
ModelSlotManager (engine)
  -> IModelSlotMemoryAuthority / ModelMemoryService (engine composition root)
     -> si_vram_* (NexusDB Rust vram_engine)
        -> si_vram_backend_ops_t (6 个必需回调，si_vram_engine_create 校验)
           -> VramBackendAdapter (shallow-infra-memory)
              -> DriverMemoryBackend
                 -> si_backend_driver_api_t (backend 插件必须实现的必选驱动接口)
                    -> plugins/shallow-infra-backend-mi50 (raw HIP 设备/kernel ABI)
```

### 1.1 驱动契约 `backend_driver_api.h`

`memory/include/shallow_infra/memory/backend_driver_api.h` 定义 ABI v1（纯 C11/C++17，无厂商头）：

- 身份：`struct_size`、`abi_version`、`driver_name`、`backend_family`
- 探测/卡绑定：`probe`、`open_card`、`close_card`、`mem_info`
- 物理资源：`hbm_alloc/free`、`host_alloc/free`
- 数据搬运：`copy_h2d/d2h/d2d`、`memset_hbm`
- 异步同步：`stream_create/destroy/sync/wait_event`、`device_sync`、
  `event_create/destroy/record/wait/query/sync`
- 异步拷贝 fence：`begin_copy`、`poll_fence`、`release_fence`
- 能力位：`SI_BACKEND_CAP_PINNED_HOST / ASYNC_COPY / DEVICE_SYNC / EVENT_WAIT`

所有必选回调缺一不可，由 `si_backend_driver_validate()` 与 engine 组合根在启动阶段
fail-fast；NexusDB 侧 `si_vram_engine_create()` 同样校验 `si_vram_backend_ops_t` 的
`abi_version` 与 6 个必选回调。

后端插件必须导出：

```c
const si_backend_driver_api_t *si_backend_driver_api(void);
uint32_t si_backend_driver_contract_version(void);
```

`plugins/shallow-infra-backend-mi50/cpp/gfx906_backend_driver.cpp` 实现该表，复用 raw
`si_hip_gfx906_*`；`open_card(card)` 通过 `si_mi50_card_configure("card=<n>")` 绑定每卡身份。
backend 插件不创建 `VramManager`/`MemoryInstance`，也不接触 NexusDB 逻辑页。

### 1.2 Engine 组合根 `ModelMemoryService`

`engine/model_memory_service.{hpp,cpp}` 负责：

1. `si_backend_driver_validate` + `probe` + capability 检查 + `open_card(card_index)`；
2. `DriverMemoryBackend`（header-only，`memory/include/.../driver_memory_backend.hpp`）把驱动表
   适配为 `IMemoryBackend`；
3. 创建唯一 `VramManager`（pool0 `device_arena`）并预分配 HBM；
4. 创建 copy stream，初始化 `VramBackendAdapter`（driver overload），暴露
   `si_vram_backend_ops_t` 供 `si_vram_engine_create()` 注入；
5. shutdown 逆序排空/销毁 stream、释放 pool、关闭 card。

`VramBackendAdapter::init(mgr, driver, card, stream, err)` 是驱动契约到 NexusDB `si_vram_*`
ops 的唯一桥；model/backend 插件看不到 NexusDB handle。

### 1.3 实装 `NexusDbModelSlotAuthority`

`engine/nexusdb_model_slot_authority.{hpp,cpp}` + `engine/nexusdb_vram_api.hpp` 实现真实的
`IModelSlotMemoryAuthority`：

- `init`：dlopen `libnexusdb.so`（`NEXUSDB_LIB`），用 `memory->adapter()->ops()` 创建
  `si_vram_engine_t`；
- `reserve`：单 `VramManager` pool0 分配 HBM leases（非专家参数 region、专家预留段 arena、
  generation 表），在 NexusDB catalog 注册 `OBJECT_MODEL_PARAM_RESIDENT`（`EXTENT_MAP`）/
  `OBJECT_EXPERT_PARAM`（`SEGMENT_TABLE`）/`OBJECT_RUNTIME_STATE`（`PAGE_TABLE` 占位）；
  object_id 按 slot 命名空间分配；任何中途失败逆序释放 lease + 删除 catalog 对象；
- `prefillNonExpert`：对预留 region 做 device memset 并 `si_vram_update_object` 发布 HBM
  placement/generation（真实权重拷贝由 loader 后续接入）。`ModelMemoryService::memsetDevice`
  是同步 fail-closed：在非阻塞 `copy_stream_` 上 enqueue 后必须 `stream_sync` 成功才返回，
  保证 catalog HBM placement/`resident=1` 发布前写入已完成；generation table 的 256B 对齐
  lease 属于内部辅助租约（不进 catalog stats，但计入 `ledger.hbm_bytes_reserved` 并在 release
  归还）；
- `commit`：校验所有 region resident；`release`：删除 catalog 对象 + `release_now` 归还
  `VramManager` leases，确保 catalog/lease 零残留。

## 2. ModelSlot 抽象

`engine/model_slot.{hpp,cpp}` 实现 engine 内部的模型挂载账本：

- 状态机：`Empty -> Planning -> Reserving -> Prefilling -> Binding -> Ready -> Unmounting -> Empty`；
  失败回滚回到 `Empty`；
- 输入：model 插件 `resolveMountPlan()` 给出的 `ModelMountPlan`（非专家参数对象结构/字节/
  对齐/量化、专家段几何与预留槽数、状态页布局）与参数集 `ResolvedParameterSet`；
- 预留：`IModelSlotMemoryAuthority::reserve/prefillNonExpert/commit/release`，实际实现由
  NexusDB authority 通过 `ModelMemoryService` / `si_vram_*` 完成；
- 输出 `ModelSlotView`（slot_id/generation/model_id/非专家区域/专家预留段/状态命名空间）给
  model 插件绑定与 backend 插件生成连续推理脚本；
- backend 插件 `generateScript()` 生成 opaque 连续推理脚本；slot 记录 `backend_script_generation`
  并与 slot generation 绑定；
- unmount 要求无 active session/run；释放顺序 script -> model context -> NexusDB ledger，
  递增 generation 防 ABA；
- 当前阶段默认 `max_slots=1`；多 model 用固定 SlotTable + first-fit，无槽返回 BUSY，
  不自动驱逐。

### 2.1 参数导入

`InMemoryModelSlotParameterService` 提供 generic 参数导入接口（CLI/RPC/模块 → stage →
commit → mount 引用 `ParameterSetId`），不解析模型语义；model 插件根据参数集解析
`ModelMountPlan`。参数/结构规模由模型插件提供，engine 只校验对齐、总字节和预留账本一致性。

## 3. 测试与门禁

- `engine/tests/run_model_slot_tests.sh`（plain + ASan/UBSan + 后端插件导出检查）：
  - `test_driver_contract`: 驱动契约必选 ops/ABI、fake driver、`VramBackendAdapter` driver path；
  - `test_model_memory_service`: driver -> VramManager -> adapter -> NexusDB ops 全链路；
  - `test_model_slots`: mount/unmount、参数导入、失败回滚、generation/refcount、多 slot first-fit；
  - `test_nexusdb_model_slot_authority`: 真实 `libnexusdb.so` catalog + VramManager lease
    的 ModelSlot mount/unmount/rollback（catalog 对象数/HBM placement/lease 零残留）；
  - `test_backend_driver_export`: 真实 MI50 backend `.so` 导出 `si_backend_driver_api` 并 probe/open card。
- `memory/tests/run_tests.sh` 新增 `test_driver_contract` 与 `test_driver_nexusdb_smoke`
  （真实 `libnexusdb.so` + fake driver + adapter：ensure_page/write/read/drop）。
- `plugins/shallow-infra-engine/tests/run_split_contract.sh` 新增 backend driver export 检查。
- `memory/tests/test_c_header_c11.c` 增加 driver ABI 布局 C11 static_assert。

## 4. 残余/后续

- 真实 GPU 16-token E2E 仍未在本轮运行；backend driver 的 `mem_info/alloc/copy` 在真实 MI50
  上需 GPU 门禁复测后再接入生产 `ModelSlot`。
- Qwen4 model 插件 `resolveMountPlan` / `bindMountedSlot`、backend 插件 `generateScript` 的
  真实接线与 EngineRuntime/engine plugin 挂载流程属于下一步；当前真实 NexusDB authority 已用
  fake model/backend 完成 mount/unmount/rollback 验证，真实权重 loader 仍只做 zero-fill 占位。
- 多 model 置换策略仍为 first-fit/no-evict；后续可替换策略接口。
