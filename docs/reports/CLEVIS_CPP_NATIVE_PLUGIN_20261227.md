# Clevis 纯 C++ 原生插件验证报告（shallow-infra-backend-hip-gfx906）

> **2026-12-27 晚更新（优先阅读）**：本报告为白天 backend 单插件的 C++ 化记录。晚间插件标准已统一为 **HostApi `api_min=api_max=11`（删除 legacy `1..=9/10/32` 兼容写法）、ABI v6**，`shallow-infra-qwen4-core` 也已从 Rust 迁移为内嵌引擎的纯 C++ 插件，并在 v11 host 下完成 RT 部署目录端到端 E2E。最新状态、版本错配处理与迁移边界见 `CPP_PLUGIN_V11_QWEN4_CORE_20261227.md`；下文 `api_min=1/api_max=32` 等协商区间表述**已作废**，仅作历史保留。

- 日期：2026-12-27
- 目标：去掉 `shallow-infra-backend-hip-gfx906` 外层 Rust Clevis 插件壳，改为纯 C++17 Clevis 插件，复用 `clevis sdk generate --lang cpp` 生成的 SDK 头并继续懒加载 HIP helper。
- 状态：已完成并在 MI50 计算站实测通过。

## 实现

- `plugins/shallow-infra-backend-hip-gfx906/cpp/clevis_plugin_entry.cpp`
  - 直接实现 Clevis plugin ABI v6：导出 `clevis_plugin_descriptor` 与 `clevis_plugin_entry`，`PluginDescriptor` 大小 104 B（含 static_assert 校验），~~`api_min=1/api_max=32` 兼容 HostApi 后续追加~~（**晚间已改为 `api_min=api_max=11`，见顶部更新与 `CPP_PLUGIN_V11_QWEN4_CORE_20261227.md`**），`capabilities=CAP_SYNC`。
  - 直接复用生成头中的 `sdk::PLUGIN_ID` / `sdk::PLUGIN_VERSION` / `sdk::INTERFACE_HASH` / `sdk::STATE_SCHEMA`，不重复硬编码。
  - 实现 bincode v1（fixed-int little-endian）`RpcRequest` / `RpcResponse` / `RpcError` 编解码与错误响应；实现 `create/invoke/health/deactivate/destroy/stream/migrate_state`。
  - `BackendHandler` 继承生成的 `clevis::sdk::shallow_infra_backend_hip_gfx906::ServerHandler`，复用生成头中的 `INTERFACE_HASH`（`0x096c42d1a443d585`）、接口路径和常量。
  - 通过 `dlopen/dlsym` 懒加载 `libshallow_infra_hip_gfx906.so`，支持 `SHALLOW_INFRA_HIP_GFX906_LIB`（默认名）及插件 config 覆盖（绝对路径或 `path=...`）；加载/health 不初始化 GPU，插件自身不链接 ROCm。
- `plugins/shallow-infra-backend-hip-gfx906/generated/cpp/shallow_infra_backend_hip_gfx906.hpp`
  - 由 Clevis C++ SDK 生成器（PR #12 合并版）生成并保存；接口 hash 与 `plugin.clevis` 一致。
- `plugins/shallow-infra-backend-hip-gfx906/build_clevis_plugin.sh`
  - `g++ -O2 -std=c++17 -Wall -Wextra -Werror -fPIC -shared` 编译纯 C++ 插件；有 `CLEVIS_CLI` 时重新生成 C++ SDK 头。
- 原 Rust 壳源码（`Cargo.toml`、`src/`）归档到 `legacy/rust-shell/`，不再构建/部署。

## 实测结果（MI50 / gfx906，计算站）

- 编译产物：`build/clevis-plugin/libclevis_shallow_infra_backend_hip_gfx906.so` 53 KiB；`ldd` 仅依赖 `libstdc++/libgcc_s/libc/libm`，无 ROCm 依赖；使用 `-fvisibility=hidden` 后仅强导出 `clevis_plugin_descriptor`、`clevis_plugin_entry` 两个 C 入口。
- 部署到 `/home/wpp/shallow-infra-runtime/clevis/plugins/shallow-infra/backend-hip-gfx906/`，Clevis host 插件状态 `accepting`；四个 RPC 经 Clevis host 实测：
  - `info`：`ok=true`，设备 `AMD Radeon Pro VII`，`gcn_arch=gfx906:sramecc+:xnack-`，`warp_size=64`，`cu_count=60`；
  - `smoke`：`ok=true, verify_ok=true, max_abs_error=0`；
  - `microbench`：`ok=true, passed=true`（8/8 内核）；
  - `executor_selftest`：`ok=true, passed=true`（双线异步预取/双缓冲/只读 mmap 自测）。
- 懒加载边界：`unset LD_LIBRARY_PATH` 后直接启动 `clevis-host serve`（不 source ROCm env），插件仍加载为 `accepting`；仅调用 GPU RPC 时才需要 helper 及其 ROCm 依赖。
- 清理确认：测试后无 `clevis-host` 进程、无 `llama-server`、8080 未监听、`rocm-smi --showpids` 无 KFD 进程，VRAM 回到基线 482,975,744 B。

## 限制

- C++ 插件代码目前手写在插件项目内；Clevis `clevis sdk generate --lang cpp` 仍只生成类型/`Transport`/`ServerHandler` 与常量，尚未自动生成插件入口/ABI 运行时头（后续可把该实现收敛为通用 `clevis_plugin.hpp`）。
- 该插件只暴露既有 4 个 JSON RPC（诊断/微基准/执行器自测），真实 Qwen4 层内热路径仍待后续执行器/引擎接入。
- `api_max=32` 使插件结构上兼容 HostApi 未来版本，但若 HostApi 增长涉及插件实际调用的 host API 回调，需要重新评估。
- Qwen4 调度插件 `shallow-infra-qwen4-core` 仍是 Rust Clevis 插件；本次只移除了 C++/HIP 后端外层的 Rust 壳。