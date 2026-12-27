# 纯 C++ qwen4-core 插件 + HostApi v11 统一（B/A4）— 2026-12-27

> **【2026-12-27 深夜更新：本报告为阶段历史记录，部分口径已被取代】** Clevis 侧已合并严格 **HostApi 11-only（ABI 6）** 与官方统一 C++ 模板（`1b652201`）：手写 `plugins/common/cpp/clevis_cpp_abi.hpp` 已删除并逐字节替换为官方 `clevis_plugin.hpp`（提交 `2b58a6b`）；host/CLI/sys 已从 `1b652201` 重建（不再是本文记录的 04:48 “9..=11” 临时二进制），新增第 5 个系统插件 `plugin-bridge`，5 插件 E2E 全部通过并已清理。最新结论、线格式（`Option<T>` 单字节 u8 / 枚举·Result u32）与证据以 **`CLEVIS_CPP_TEMPLATE_V11_ALIGN_20261227.md`** 为准；本文保留迁移过程与早期 RT 部署细节。

## 结论

- `shallow-infra-qwen4-core` 的 **Rust `cdylib` 实现已移除并迁移为纯 C++17 Clevis 插件**：`plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp` 静态内嵌自研 Qwen4 引擎（`engine/qwen4.cpp` + `engine/gpu_hip.cpp`，不链接 ggml/llama.cpp、不使用 cargo/Rust），保留 `plugin.clevis` 的 **11 个 RPC** 与接口 hash `0xc9e42ece4010bdd0`。
- 两个 shallow-infra 插件（`backend-hip-gfx906`、`qwen4-core`）统一为：Clevis plugin **ABI v6**、HostApi 协商区间 **`api_min=api_max=11`**（删除 legacy `1..=9/10/32` 写法）、`clevis sdk generate --lang cpp` 生成头 + 共享原生入口模板 `plugins/common/cpp/clevis_cpp_abi.hpp`（bincode v1 编解码 + descriptor/PluginApi + `CLEVIS_CPP_PLUGIN_ENTRY` 宏）。
- 在 **v11 Clevis host** 下完成端到端实测：4 个插件（2 sys + 2 shallow-infra）全部 `accepting`；`backend` `smoke verify_ok=true max_abs_error=0`；`qwen4-core` 经 RPC 完成 `begin_step → step(generate 16) → state/end_step/kv_tentative/upload_complete/nexus_map_*/reset`，**16 token greedy ids 与 CPU 基线逐 token 一致**；重复 generate 因生成前自动 reset 而幂等。
- 旧 Rust 工程（`Cargo.toml/Cargo.lock/src`）以 `git mv` 归档到 `plugins/shallow-infra-qwen4-core/legacy/rust/`（保留历史、不再构建）；仓库无活动 Cargo 工程（仅 backend 早已归档的 `legacy/rust-shell/`）。

## 版本错配与本轮处理（重要环境事实）

- Dec26 部署的 `/home/wpp/shallow-infra-runtime/clevis/bin/clevis-host`（12-26 23:50）只支持 **HostApi 10**，加载 `11..=11` 插件直接报 `ABI mismatch: host API 10 outside plugin range 11..=11` 并退出。
- `/home/wpp/nexus/clevis/target/release/clevis-host`（12-27 04:48）口径为 **host supports 9..=11**，但其同次构建的 sys 插件（`libclevis_cli_control.so`、`libclevis_system_nexusdb.so`，04:46–04:47）才是匹配产物；部署目录里的旧 sys `.so` 是 `1..=10` 口径，曾导致 `load system plugin nexusdb: ABI mismatch: interface hash mismatch`（manifest 也需换成 `plugins/sys/{nexusdb,cli-control}/plugin.clevis` 源文件，hash 才匹配）。
- 处理：先在 `/tmp/clevis-v11-rt` 用“RT 插件副本 + 同次 v11 sys `.so`/manifest + 新 shallow-infra 插件 + 全新 data”验证通过；随后把 `/home/wpp/shallow-infra-runtime/clevis` **原地升级为一致的 v11 组合**（旧 `bin/`、`plugins/sys/`、旧 Rust `qwen4-core/*.so` 已备份到 `/tmp/rt-backup`，RT `data/` 仅 1.3 MiB 且 v11 host 可正常打开）：
  - `bin/clevis-host`、`bin/clevis` ← `target/release/` 04:47–04:48 构建；
  - `plugins/sys/{cli-control,nexusdb}/` ← 同次 `.so` + 源码 `plugin.clevis`；
  - `plugins/shallow-infra/qwen4-core/` ← 新 C++ `.so`（`plugin.clevis` 与仓库一致，未改 RPC 面）；
  - `plugins/shallow-infra/backend-hip-gfx906/` ← 11..=11 C++ `.so`（14:02 构建）。
- 用 RT 自带 `run_host.sh`（source ROCm env、配置 RT 插件/data/socket 与 HIP helper 路径）启动，socket 为 `$RT/control.sock`。**注意**：`/home/wpp/nexus/clevis` 主仓工作区当前有未合并冲突且源码比 04:48 二进制更新（主仓 `clevis-abi` 已收紧为严格 `api_min==11 && api_max>=11`）；本轮未在该主仓构建/改动，仅复用其 `target/release` 产物与 `plugins/sys` manifest。Clevis 侧正式发布 v11 host/sys 后，RT 应改用正式 release 产物。

## 构建

```bash
# backend（纯 C++，懒加载 HIP helper，无 ROCm 链接依赖）
cd plugins/shallow-infra-backend-hip-gfx906 && bash build_clevis_plugin.sh

# qwen4-core（内嵌引擎，链接 HIP helper + amdhip64 + libgomp）
cd plugins/shallow-infra-qwen4-core && bash build_clevis_plugin.sh
# 产物 build/clevis-plugin/libclevis_shallow_infra_qwen4_core.so（约 0.49 MB）
# nm -D 仅强导出 clevis_plugin_descriptor / clevis_plugin_entry；
# NEEDED: libshallow_infra_hip_gfx906.so, libamdhip64.so.6, libgomp.so.1, libstdc++ ...
```

构建脚本在有 `clevis` CLI 时自动 `clevis sdk generate <plugin-dir> --lang cpp --mode server --out <tmp>` 并把 `include/*.hpp` 拷到 `generated/cpp/`；无 CLI 时使用已签入的生成头（接口 hash 与 `plugin.clevis` 一致）。

## RPC 面与真实行为（11 个，保持 manifest 不变）

| 方法 | 行为 |
| --- | --- |
| `info` | 版本/hash/方法清单/默认模型目录；不加载模型 |
| `hip_info` | HIP runtime 实报设备（AMD Radeon Pro VII / gfx906:sramecc+:xnack- / warp64 / 60 CU / HBM 17,163,091,968 B / runtime 60342134） |
| `begin_step` | 懒加载 GGUF+Tokenizer+引擎（payload 可传 `model_dir/gpu/threads`）；兼容 ack，槽位状态机由引擎 `forward()` 内部驱动 |
| `step` | ① 带 `prompt/ids/max_tokens`：自包含 greedy 生成（生成前 `reset()`，可重复调用、幂等）；② 仅 `token_id`：有状态单步前向，返回 `next_token/next_text` |
| `end_step` | 兼容 ack + 当前 `seq_len` 与 expert/QSA 统计 |
| `state` | `loaded/seq_len/load_ms` + `expert_stats_json/qsa_stats_json` |
| `reset` | 清空 KV/GDN/QSA/PLE 序列状态与位置；不卸载模型、不丢专家槽 |
| `kv_tentative` | KV/GDN/QSA 布局概要（JSON 合法）；跨进程 tentative 事务未迁移（见下） |
| `nexus_map_attach` | **明确 `ok:false, code:"NOT_SUPPORTED"`**：引擎 KV/SSM/PLE 仍在进程内，未接 NexusDB mmap/shm，不伪造成功 |
| `nexus_map_detach` | 幂等 ack（`attached:false, implemented:false`） |
| `upload_complete` | 兼容 ack：专家预取拷贝由引擎内部 copy-stream/event 自动完成，无外部事件注册表 |

所有调用经插件内 `std::mutex` 串行化（引擎非线程安全；manifest `concurrency=2` 由 host 派发、插件内排队）。

## 端到端实测（RT 部署，v11 host）

完整原始 transcript：`docs/reports/assets/clevis_v11_e2e_20261227.txt`。关键结果：

- `clevis plugin status`：`nexusdb / cli-control / shallow-infra-backend-hip-gfx906 / shallow-infra-qwen4-core` 均 `accepting`。
- `grant cli /shallow-infra/{qwen4-core,backend-hip-gfx906}` → `effective:true`。
- backend `smoke`：`ok=true verify_ok=true max_abs_error=0`（两插件同 host 共存）。
- qwen4-core `begin_step {gpu:true,threads:10}`：约 1 s 返回（模型 mmap/元数据 + GPU 上下文；host 进程 VRAM 约 3.03 GB）。
- `step {prompt:"The capital of France is",max_tokens:16}`（GPU，经 Clevis socket bincode RPC）：
  - `text=" Paris. The capital of France is not London. Therefore, the capital of France"`
  - `ids=[11751,13,561,6511,314,9338,369,524,6924,13,14833,11,279,6511,314,9338]`，与 CPU greedy 基线**逐 token 一致**；`seq_len=20`。
  - `elapsed_ms≈4469.9`（含 4 prompt prefill + 首批权重/专家上传），`ms_per_generated_token≈279.4`（摊薄口径，**非稳态吞吐基准**）。
  - 引擎统计：`qsa queries=200/pools_scored=450/cells_selected=2100`（indexer 真实激活，见 `QSA_INDEXER_20261227.md`）；expert `predictor=recency, slots/layer=112, resident=1961, demand_hit_rate=0.6936, prefetch_hit_rate=1.0, evictions=0`。
- 再次 `step` 同样 prompt：`same_ids=true`（reset 幂等修复生效）。
- `kv_tentative` 返回**合法 JSON**（修复了初版 `qsa_layers` 后双逗号问题）；`nexus_map_attach` 返回 `ok=false/NOT_SUPPORTED`；`reset` 后 `state.seq_len=0`；单 token `step {token_id:11751}` 正常推进（`seq_len=1`）。

调用方式（RT 升级后）：

```bash
RT=/home/wpp/shallow-infra-runtime/clevis; CLI=$RT/bin/clevis; S=$RT/control.sock
nohup "$RT/run_host.sh" > "$RT/host_v11.log" 2>&1 &   # 已 source ROCm env
sleep 6
"$CLI" plugin status --socket "$S"
"$CLI" grant cli /shallow-infra/qwen4-core --socket "$S"
"$CLI" call /shallow-infra/qwen4-core step --payload \
  '{"prompt":"The capital of France is","max_tokens":16}' --as cli --socket "$S"
# 结束：kill $(cat $RT/host_v11.pid); pkill -x clevis-host
```

## 与旧 Rust 插件的迁移边界（不夸大）

已保留/等价迁移：专家槽位/驻留状态机语义（`Free/Loading/Ready/InUse`、current∪next 保护、最小置换、在途事件、L40 静态；C++ `engine/expert_slot_manager.hpp`，11 组单测）、真实 GGUF 参数绑定、KV/GDN/QSA 进程内状态、专家预测驱动的 admission/prefetch/pin 与异步搬运。

**未 1:1 迁移**（旧 Rust 能力，当前 C++ 插件以兼容 ack 或明确 NOT_SUPPORTED 处理）：

1. 旧 `step` 的 41 层**执行计划/dry-run 收据**（`plan_validated_not_submitted_to_gpu`）与 `scheduler.rs` 跨进程调度模型；现在 `step` 直接执行真实前向。
2. `kv_tentative` 的**跨进程 KV 预留/提交/回滚**（`seq_id/op=reserve|commit|rollback`）与 step commit/abort 事务；当前只有进程内状态随 `forward()` 推进 + 整体 `reset`，无多序列 tentative 事务。
3. `nexus_map_attach` 的**只读全文件 mmap / NexusDB 共享内存映射**（`nexus_full_mapped`）：未接入，明确 NOT_SUPPORTED。
4. `upload_complete` 的**外部上传事件注册表**：引擎内部 copy-stream/event 自动完成。
5. 旧 Rust 23 个单测中的 `kv/nexus_map/hip_bridge/scheduler` 用例未迁移；槽位与 QSA 逻辑测试在 C++ 侧（11 + 多场景，ASan/UBSan 通过）。

## 清理确认

- 测试后 `pkill -x clevis-host`，`pgrep -x clevis-host` 为空；`ss -ltnp | grep :8080` 无监听（llama-server 全程未启动）。
- `rocm-smi --showpids` 无 KFD 计算进程；`rocm-smi --showmeminfo vram` Used 回到空闲基线 **97,353,728 B**（同机同时刻实测；驱动侧读数有波动，以同时刻基线为准）。

## 限制

- 单进程单引擎实例、单序列；无多会话/前缀树；并发由插件 mutex 串行化。
- 仅 greedy（`temp>0` 回退 greedy）；RPC 生成上限 512 token。
- v11 host/sys 目前来自 Clevis 开发构建树（04:48），正式发布与 RT 数据迁移需 Clevis 侧确认；主仓源码已进一步收紧为严格 11..=11，与该二进制的 9..=11 口径存在版本差，升级时以 Clevis 正式 release 为准。
