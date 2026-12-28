# shallow-infra-model-qwen4（Qwen4 模型子插件）

Qwen4-35B-A3B（qwen4exp）模型实现子插件：拥有 GGUF 模型加载、Tokenizer、Qwen4 层图/状态布局/
量化布局与 forward/generate 实现；**不拥有** `EngineRuntime`、`VramManager`、`MemoryInstance`
或任何全局显存/逻辑页策略。

- 插件 ID：`shallow-infra-model-qwen4`
- Clevis 控制面服务：`/shallow-infra/model-qwen4`（仅 `info`、`describe` 模型元数据）
- 热路径：engine 通过纯 C ABI 直接调用本插件 `.so` 导出的 `si_model_qwen4_*`
  函数（`create/destroy/reset/forward/encode/token_text/generate/stats_json`），不经过 Clevis
  RPC/bincode。`create` 接收 engine 传入的 opaque `EngineRuntime*`（CPU 模式可为 null），模型插件
  不自己构造 runtime，也不销毁它。
- 实现源码：`cpp/model/`（从原 `engine/qwen4*.cpp/hpp` 拆出），公共 ABI：`cpp/model_qwen4_api.h`。
- 链接：只链接 `libshallow_infra_engine_core.so`；不链接 `libshallow_infra_memory.so.0` 或
  `libclevis_shallow_infra_backend_mi50.so`，构建脚本带 `nm` 门禁拒绝嵌入 `VramManager/
  MemoryInstance/EngineRuntime` 构造。

构建：

```bash
bash plugins/shallow-infra-model-qwen4/build_clevis_plugin.sh
# 输出：plugins/shallow-infra-model-qwen4/build/clevis-plugin/libclevis_shallow_infra_model_qwen4.so
```

换模型时只需替换/新增对应模型子插件，engine 插件与通用 engine 核心不需要改动 Qwen4 几何常量。
