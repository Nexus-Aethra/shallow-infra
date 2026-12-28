# shallow-infra-backend-mi50（MI50/gfx906 每卡硬件子插件）

MI50（gfx906）硬件/算子子插件。**一张物理卡对应一个插件实例/一个 engine-vkernel 进程**：通过 Clevis 配置
`card=<n>`（或环境变量 `SI_MI50_CARD_INDEX`）绑定设备；多卡部署为每张卡启动独立的
backend 实例 + engine 插件/vkernel 进程（同一进程/DSO 再次配置不同 card 会被拒绝）。
每一线程的 memory/event/stream/kernel 入口都会在操作前按绑定卡调用 `hipSetDevice`；engine
插件在每次 RPC 处理前也重新应用绑定卡。

- 插件 ID：`shallow-infra-backend-mi50`
- 服务路径：`/shallow-infra/backend-mi50`
- 插件本体内编译全部 `cpp/gfx906_*.cpp`，直接拥有 raw device/kernel C ABI
  （`si_hip_gfx906_*`，83 个导出）与每卡身份/设备选择 C ABI（`cpp/mi50_card_api.h`：
  `si_mi50_card_configure`、`si_mi50_card_device_index`、`si_mi50_card_identity_json`）。
  `smoke/info` 使用绑定的 `card_index` 而不是写死 device 0。
- 导出纯 C 驱动契约 `si_backend_driver_api()` / `si_backend_driver_contract_version()`
  （`memory/include/shallow_infra/memory/backend_driver_api.h`，必选 ops 见
  `cpp/gfx906_backend_driver.cpp`）；engine `ModelMemoryService` 校验后通过
  `VramBackendAdapter` 注入 NexusDB `si_vram_backend_ops_t`。
- 不拥有 `VramManager`/`MemoryInstance`/逻辑页/驱逐策略，不链接 `libshallow_infra_memory.so.0`；
  engine 通过 `needed` 链接本插件调用原始设备与算子接口，显存页面/状态账本仍由 engine 与 NexusDB
  `vram_engine` 管理。
- **Backend 自动化层**：`cpp/gfx906_automation*.cpp` 通过 `engine/backend_automation.hpp`
  的 `BackendOpRegistry` 把现有 raw ABI 包装为声明式 op，并由 `AutomatedBackendSlotPlugin`
  按 model 插件提供的 `ModelMountPlan::tensors/operations` 自动生成连续执行脚本
  （`Mi50BackendSlotPlugin` / C ABI `si_mi50_backend_slot_plugin_create/destroy`）。
  当前注册 22 个 op：vec/gemm/moe/hc/gdn/ple/qsa；`runToken` 只做异步 kernel enqueue，
  不做 allocation/host sync。详见 `docs/design/11_BACKEND_AUTOMATION_LAYER.md`。
- 兼容旧 helper：`build_hip_gfx906.sh` 仍可单独产出 `libshallow_infra_hip_gfx906.so` 供 standalone
  engine/旧测试使用；新插件架构使用本目录 `build_clevis_plugin.sh` 产出的
  `libclevis_shallow_infra_backend_mi50.so`。

构建：

```bash
bash plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh
# 输出：plugins/shallow-infra-backend-mi50/build/clevis-plugin/libclevis_shallow_infra_backend_mi50.so
```

Clevis 控制面 RPC：`info smoke microbench executor_selftest`；会实际访问 GPU，CPU-only 环境只做
加载/C ABI 合同检查。
