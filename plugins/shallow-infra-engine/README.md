# shallow-infra-engine（唯一 engine 插件）

进程内**唯一**的 Shallow Infra engine 插件，负责唯一 `EngineRuntime`、唯一显存/内存服务
（legacy `VramManager` 兼容边界动态链接唯一 `libshallow_infra_memory.so.0`）、会话/专家/KV/GDN/indexer
调度与连续执行编排，以及通过纯 C ABI 加载/调用模型与每卡后端插件。

- 插件 ID：`shallow-infra-engine`
- 服务路径：`/shallow-infra/engine`
- 依赖：`libshallow_infra_engine_core.so`（通用 engine 核心）、
  `libshallow_infra_memory.so.0`（HBM/device adapter，逻辑页权威仍在 NexusDB Rust `vram_engine`）、
  `libclevis_shallow_infra_backend_mi50.so`（每卡后端 raw device/kernel C ABI）
- 模型插件通过 `dlopen` 加载（`SI_MODEL_PLUGIN_PATH` 或 config `model_plugin`，默认
  `build/plugins/libclevis_shallow_infra_model_qwen4.so`），热路径直接走
  `si_model_qwen4_*` pure C ABI，绕过 Clevis RPC/bincode。
- 后端卡选择：config `"card": <n>` / `card_index` 或环境变量 `SI_MI50_CARD_INDEX`；必须与同进程
  per-card backend 插件实例一致（未配置时保留 backend 已设定卡，冲突的显式卡会启动失败）。
  当前部署约束为一个 engine/vkernel 进程绑定一张物理 MI50 卡；多卡启动多个独立进程。

构建：

```bash
bash plugins/shallow-infra-engine/build_clevis_plugin.sh
# 输出：plugins/shallow-infra-engine/build/clevis-plugin/libclevis_shallow_infra_engine.so
```

所有权边界：engine 插件是唯一创建 `EngineRuntime`/`VramManager` 的地方；模型与后端插件不得
创建/嵌入 memory 服务或自行分配全局显存，只提供模型实现和每卡原始设备/算子能力。

RPC 方法（控制面）：`info state reset begin_step end_step step kv_tentative hip_info
nexus_map_attach nexus_map_detach upload_complete config set_config`。CPU/无卡环境可只调用 `info` 验证插件加载，
不会初始化 GPU。

MTP 调优配置：`config` 返回 `{"ok":true,"config":{...}}`；`set_config` 接收同样字段的 JSON 补丁
（`mtp_verify_share_experts`、`mtp_verify_cell_reuse`、`mtp_seed_f16`、`mtp_seed_bf16`、
`mtp_seed_threads`），透传给 model 插件的 `si_model_qwen4_config_get/set` 纯 C ABI（结构体
`si_model_qwen4_config_t` 定义在 `plugins/shallow-infra-model-qwen4/cpp/plugin/model_qwen4_api.h`）。
默认值为精确路径；前两项为近似开关（默认 0），`mtp_seed_bf16` 默认 1。运行时修改在下一步
verify/seed 生效，seed 权重格式变化会自动重建缓存。
