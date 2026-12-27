# plugins/common/cpp

## clevis_plugin.hpp — 官方统一 C++ 插件运行时（vendored，勿手改）

`clevis_plugin.hpp` 是 Clevis 官方 codegen 提供的 **header-only C++17 插件
运行时/入口模板**，与 Clevis host 的严格 HostApi **v11-only（ABI 6）** 对齐：

- 来源仓库：`/home/wpp/nexus/clevis`（只读，不在本仓库内修改）
- 来源路径：`crates/foundation/clevis-codegen/templates/clevis_plugin.hpp`
- 来源提交：`1b652201f89404b988d9a91892deb0fe977bf693`（`origin/main`，2026-12-27）
- 校验：`sha256sum` 与来源文件逐字节一致；更新时用 `cp` 整体覆盖，**不要在本文件内加注释或改布局**（文件内有 104/64/272 字节 `static_assert`）。

### 为什么 vendor 而不是直接 include Clevis 仓库路径

shallow-infra 需在独立计算站离线构建，不能依赖 `/home/wpp/nexus/clevis`
的绝对路径；该头是 header-only、无第三方依赖，随本仓库版本化即可。

### 重新生成/升级步骤

```bash
# 1) 确认 Clevis 已切到目标 main 并构建出最新 clevis CLI
cd /home/wpp/nexus/clevis && git pull --ff-only && cargo build --release -p clevis-cli
# 2) 用官方模板逐字节覆盖（或 `clevis sdk generate --lang cpp --mode both`
#    生成的 include/clevis_plugin.hpp 与本文件一致后覆盖）
cp /home/wpp/nexus/clevis/crates/foundation/clevis-codegen/templates/clevis_plugin.hpp \
   /home/wpp/shallow-infra/plugins/common/cpp/clevis_plugin.hpp
# 3) 重新构建两个插件并核对描述符
cd /home/wpp/shallow-infra
bash plugins/shallow-infra-backend-hip-gfx906/build_clevis_plugin.sh
bash plugins/shallow-infra-qwen4-core/build_clevis_plugin.sh
```

### 线格式要点（bincode 1.3.3，已与官方实现核对）

- `Option<T>` 判别标签是 **1 字节 u8**：`None=0`、`Some=1`（`RpcResponse.error`
  走这条，见 `encode_response`）。
- 普通枚举与 `Result<T, E>` 变体索引是 **4 字节 u32**（ABI `invoke` 边界的
  `Result<Vec<u8>, RpcError>` 包络走这条，见 `encode_result_error`，`Ok=0/Err=1`）。
- 两者不可混用；历史手写 ABI 头 `clevis_cpp_abi.hpp` 已删除，不再维护第二份实现。

### 入口用法

插件类公有继承 `clevis::plugin::Plugin`，构造签名为
`(clevis::plugin::HostContext host, const std::vector<uint8_t>& config)`，
override `handle(service, method, payload)`；文件末尾使用 6 参宏：

```cpp
CLEVIS_PLUGIN_ENTRY(MyHandler, sdk::PLUGIN_ID, sdk::PLUGIN_VERSION,
                    sdk::INTERFACE_HASH, sdk::STATE_SCHEMA,
                    clevis::plugin::CAP_SYNC)
```

宏导出 `clevis_plugin_descriptor()` 与 `clevis_plugin_entry()` 两个 C 符号，
描述符固定 `abi_version=6`、`api_min=api_max=11`。
