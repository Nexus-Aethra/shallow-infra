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
- 运行时 MTP 调优配置：`si_model_qwen4_config_t` 结构体 + `si_model_qwen4_config_defaults/get/set`
  纯 C ABI（进程内 model 插件实例级，engine 插件通过 `config`/`set_config` RPC 暴露）。
  字段：`mtp_verify_share_experts`（默认 0，近似广播 row-0 MoE 路由）、`mtp_verify_cell_reuse`
  （默认 0，近似复用 QSA indexer cell 选择）、`mtp_seed_f16`（默认 0）、`mtp_seed_bf16`（默认 1）、
  `mtp_seed_threads`（默认 8，范围 0..64，0=默认）。`mtp_seed_f16` 仅在 `mtp_seed_bf16=1`
  （启用 seed 权重缓存）时生效。旧环境变量 `SI_MTP_VERIFY_SHARE_EXPERTS`、
  `SI_MTP_VERIFY_CELL_REUSE`、`SI_MTP_SEED_F16`、`SI_MTP_SEED_BF16`、`SI_MTP_SEED_THREADS`
  仅作为插件首次加载时的默认值；运行时 `set` 覆盖。纯性能开关（Q8 smallm sdot/rows 内核、
  稀疏 QSA 批量 verify）已固化为默认行为，无环境变量开关。
- 链接：只链接 `libshallow_infra_engine_core.so`；不链接 `libshallow_infra_memory.so.0` 或
  `libclevis_shallow_infra_backend_mi50.so`，构建脚本带 `nm` 门禁拒绝嵌入 `VramManager/
  MemoryInstance/EngineRuntime` 构造。

构建：

```bash
bash plugins/shallow-infra-model-qwen4/build_clevis_plugin.sh
# 输出：plugins/shallow-infra-model-qwen4/build/clevis-plugin/libclevis_shallow_infra_model_qwen4.so
```

换模型时只需替换/新增对应模型子插件，engine 插件与通用 engine 核心不需要改动 Qwen4 几何常量。
