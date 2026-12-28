# shallow-infra-qwen4-core（纯 C++17 Clevis 插件）

Qwen4-35B-A3B（`qwen4exp`：30 GDN 线性层 + 10 QSA 块稀疏全注意力层 + L40 MTP + 41 层 MoE）自研引擎的 Clevis 插件。插件**静态内嵌** `engine/` 自研 C++17 引擎（不链接 ggml/llama.cpp），通过 Clevis 进程内 bincode RPC 对外提供初始化、单步前向、greedy 生成、状态/统计、重置与 HIP 信息。

> **进程架构约束（engine-owned single memory service）**：一个进程只有一个 engine 插件（本插件），唯一 memory 服务/实例由 engine 或宿主持有并只创建/加载一次（唯一 `libshallow_infra_memory.so.0`，当前 legacy VramManager 兼容边界动态链接该 `.so.0`）。model 子插件、backend/算子子插件（如 `shallow-infra-backend-hip-gfx906`）只是执行方，**禁止**静态/动态嵌入 memory 库实现、编译 `memory/src/*`、实例化 `MemoryInstance`/`VramManager` 或调用 `si_memory_instance_create/destroy`；只能使用 engine 注入的句柄/函数表或直连共享库 C ABI 消费者符号（`si_memory_instance_get` 取同一 token 等）。

- 服务路径：`/shallow-infra/qwen4-core`
- 插件 ABI：Clevis plugin ABI **v6**；HostApi 协商区间 **`api_min=api_max=11`**（仅 v11 host；旧 `1..=9/10/32` 兼容区间已删除）
- 接口 hash：`0xc9e42ece4010bdd0`（由 `plugin.clevis` 经 `clevis sdk generate --lang cpp` 生成，见 `generated/cpp/`）
- 统一原生入口模板：`plugins/common/cpp/clevis_cpp_abi.hpp`（bincode v1 编解码 + descriptor/PluginApi + `CLEVIS_CPP_PLUGIN_ENTRY` 宏）。Clevis 侧未来提供统一 C++ 入口模板时可整体替换该头，插件业务代码不变。
- 旧 Rust `cdylib` 实现已归档到 [`legacy/rust/`](legacy/rust/)（仅参考，不再构建）。

## 11 个 RPC 的实际语义

| 方法 | 本 C++ 插件行为 |
| --- | --- |
| `info` | 插件/引擎版本、接口 hash、方法清单、默认模型目录；**不**加载模型 |
| `hip_info` | 直接调用 HIP runtime 返回设备名/gcn 架构/CU 数/HBM/运行时版本（不依赖引擎加载） |
| `begin_step` | 懒加载 GGUF 分片 + Tokenizer + 引擎（可在 payload 传 `model_dir/gpu/threads`）；返回 `seq_len=0`。兼容 ack：专家槽状态机由引擎在每次 `forward()` 内部驱动，**不**在这里重复 begin/end |
| `step` | 两种模式：① 带 `prompt`/`ids`/`max_tokens` → 自包含 greedy 生成（生成前自动 `reset()`，可重复调用）；② 仅 `token_id` → 单 token 有状态前向，返回 `next_token`/`next_text` |
| `end_step` | 兼容 ack，返回当前 `seq_len` 与 expert/QSA 统计 |
| `state` | 未加载时 `loaded:false`；已加载返回 `seq_len`、加载耗时、`expert_stats_json` 与 `qsa_stats_json` |
| `reset` | 清空 KV/GDN/QSA/PLE 序列状态与位置（**不**卸载模型、不丢失已驻留专家槽），`seq_len=0` |
| `kv_tentative` | 返回 KV/GDN/QSA 布局概要与 `seq_len`（见下方“迁移边界”） |
| `nexus_map_attach` | **明确返回 `ok:false, code:"NOT_SUPPORTED"`**：C++ 自研引擎的 KV/SSM/PLE 目前驻留进程内，尚未接入 NexusDB mmap/共享内存映射；不伪造挂载成功 |
| `nexus_map_detach` | 幂等 ack：`attached:false, implemented:false` |
| `upload_complete` | 兼容 ack：专家预取拷贝由引擎内部 copy-stream/event 自动完成，无外部上传事件注册表；`external_events:false` |

所有调用由插件内 `std::mutex` 串行化（引擎非线程安全；manifest `concurrency=2` 仅表示 host 可并发派发，插件内部排队）。

## 构建

```bash
cd /home/wpp/shallow-infra/plugins/shallow-infra-qwen4-core
# 计算站：先 source /home/wpp/shallow-infra-p0/env.sh（提供 hipcc/ROCm 6.3.3）
bash build_clevis_plugin.sh
# 产物：build/clevis-plugin/libclevis_shallow_infra_qwen4_core.so（约 0.5 MB）
```

脚本会：① 用 `$CLEVIS_CLI`（或 `target/release/clevis`）重新生成 C++ SDK 头；② 以 `-fPIC -fvisibility=hidden -fopenmp` 编译 `engine/qwen4.cpp` 与 `engine/gpu_hip.cpp`；③ 编译 `cpp/clevis_plugin_entry.cpp` 并链接 HIP helper（`-lshallow_infra_hip_gfx906`，rpath 指向 `/home/wpp/shallow-infra-runtime/hip-gfx906`）与 `libamdhip64`。最终 `.so` 仅强导出 `clevis_plugin_descriptor`、`clevis_plugin_entry` 两个 C 符号。**不使用 cargo/Rust。**

## 部署与调用（v11 host）

> 注意：Dec26 部署的 `/home/wpp/shallow-infra-runtime/clevis/bin/clevis-host` 仅支持 HostApi 10，会拒绝 `11..=11`。需要与 v11 匹配的 host/sys 插件（本轮使用 `/home/wpp/nexus/clevis/target/release/` 下同次构建的 `clevis-host`、`clevis`、`libclevis_cli_control.so`、`libclevis_system_nexusdb.so` 及 `plugins/sys/*/plugin.clevis`）。

```bash
RT=/home/wpp/shallow-infra-runtime/clevis
SOCK="$RT/control.sock"; CLI="$RT/bin/clevis"
# 部署 .so 到 $RT/plugins/shallow-infra/qwen4-core/ 后：
nohup "$RT/run_host.sh" > "$RT/host_v11.log" 2>&1 &   # run_host.sh 已 source ROCm env
sleep 6
"$CLI" plugin status --socket "$SOCK"
"$CLI" grant cli /shallow-infra/qwen4-core --socket "$SOCK"
"$CLI" call /shallow-infra/qwen4-core info --payload '{}' --as cli --socket "$SOCK"
"$CLI" call /shallow-infra/qwen4-core begin_step --payload '{"gpu":true,"threads":10}' --as cli --socket "$SOCK"
"$CLI" call /shallow-infra/qwen4-core step --payload '{"prompt":"The capital of France is","max_tokens":16}' --as cli --socket "$SOCK"
"$CLI" call /shallow-infra/qwen4-core state --payload '{}' --as cli --socket "$SOCK"
# 测试后停止 host 并确认显存释放
kill "$(cat "$RT/host_v11.pid")"; pkill -x clevis-host
```

## 与旧 Rust 插件的语义对照 / 迁移边界

已保留：

- **专家槽/驻留状态机语义**：`Free/Loading/Ready/InUse`、current∪next 保护、最小置换、在途事件与完成、L40 静态层；C++ 实现为 `engine/expert_slot_manager.hpp`（由旧 `src/param.rs` 忠实移植，11 组单测，含逐层 one-token-ahead 预测覆盖）。
- **参数目录**：直接从真实 GGUF 张量绑定（含 256 专家三矩阵、GDN/QSA/HC/PLE、indexer 与 MTP 张量元数据），不再依赖 Rust 侧手写目录。
- **KV/GDN/QSA 状态**：由自研引擎在进程内维护（连续/分页 KV、GDN conv+ssm recurrent、QSA indexer key cache 与稀疏选择），数值路径与命令行引擎一致。
- **调度驱动**：专家预测→admission/prefetch/pin、异步 copy-stream/event、LRU 仅作无预测兜底，均在引擎内闭环（见 `docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md`）。

未 1:1 迁移（如实说明，避免把兼容 ack 误当完整能力）：

- 旧 `step` 的 **41 层执行计划/dry-run 校验**（`execution_mode=plan_validated_not_submitted_to_gpu`）与 `scheduler.rs` 的跨进程调度/收据模型：现在 `step` 直接执行真实前向并返回真实统计，不再产出独立 dry-run 计划。
- `kv_tentative` 的**跨进程 KV 预留/提交/回滚**（`seq_id/op=reserve/commit/rollback`）与 `scheduler.rs` 的 step commit/abort：引擎内部状态随 `forward()` 即时推进，`reset` 可整体清空；没有对外的多序列 tentative 事务接口。
- `nexus_map_attach` 的**只读全文件 mmap / NexusDB 共享内存映射**（`nexus_full_mapped`）：未接入，返回 `NOT_SUPPORTED`。
- `upload_complete` 的**外部上传事件注册表**：引擎内部事件自动完成，RPC 仅作兼容 ack。
- 旧 Rust 侧 23 个单元测试中的 `kv/nexus_map/hip_bridge/scheduler` 用例未迁移；槽位状态机等价测试在 C++ 侧（`engine/tests/test_expert_slot_manager.cpp`），QSA 选择逻辑在 `engine/tests/test_qsa_indexer.cpp`。

## 限制

- 仅实现 greedy 采样（`temp>0` 时回退 greedy）；RPC 生成上限 512 token 以防单次调用过长。
- 单进程单引擎实例、单序列（无多会话/前缀树）；多实例与 vkernel 兼容性是后续工作。
- 模型加载依赖本机 GGUF 分片路径，默认 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`，可用 `SHALLOW_INFRA_MODEL_DIR` 或 payload `model_dir` 覆盖。
