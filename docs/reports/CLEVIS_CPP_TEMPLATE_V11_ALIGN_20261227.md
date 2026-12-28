# Clevis 严格 HostApi 11-only + 官方统一 C++ 模板对齐（2026-12-27 深夜）

- 分支：`feat/qwen4-next`
- 代码提交：`2b58a6b`（已 ff push 到 `origin/feat/qwen4-next`）
- Clevis 权威版本：`/home/wpp/nexus/clevis` 分支 `main`，HEAD **`1b652201f89404b988d9a91892deb0fe977bf693`**（= origin/main，工作区干净；本轮**只读源码 + 构建**，未修改该仓）
- 官方模板：`crates/foundation/clevis-codegen/templates/clevis_plugin.hpp`（header-only C++17，820 行）
- 文档：`/home/wpp/nexus/clevis/doc/cpp-plugin-sdk.md`

> 本报告取代 `CPP_PLUGIN_V11_QWEN4_CORE_20261227.md` 中“04:48 host 口径 9..=11、手写 `clevis_cpp_abi.hpp`”的阶段性描述。Clevis 侧已合并严格 **v11-only（ABI 6）** 与统一 C++ 运行时模板，本轮把 shallow-infra 两个插件对齐到该标准并用最新 host 重做 E2E。

---

## 1. 本轮变更（代码，`2b58a6b`）

### 1.1 用官方模板逐字节替换手写 ABI 头

- `git rm plugins/common/cpp/clevis_cpp_abi.hpp`（旧手写 ABI/bincode/宏，不再维护独立重复实现）。
- 新增 `plugins/common/cpp/clevis_plugin.hpp`，**逐字节 vendor** 自官方模板：
  - sha256 `d38abcc9746fe50de66ccabbd05c3643e2ae3360db0b5e54ab4d03a420e39e43`，与源文件 `cmp`/`sha256sum` 完全一致（38,458 B）。
- 新增 `plugins/common/cpp/README.md`：记录来源提交、“vendor 文件不得手改、升级时整体替换并重新校验 sha256”的约束、以及 bincode 线格式要点。

模板提供（以原文为准，此处仅索引）：`namespace clevis::plugin`；`ABI_VERSION=6 / HOST_API_VERSION=11 / API_MIN=11 / RPC_VERSION=1`；`PluginDescriptor`=104 B（含 `api_min@16/api_max@20`、`interface_hash@8`、`artifact_hash[32]@64`、`state_schema_version@96`）；`HostApi`=272 B/33 回调；`PluginApi`=64 B/7 函数指针（`migrate_state` 在偏移 56）；`Writer/Reader`、`RpcError/RpcFailure`（含 `not_found/permission_denied/invalid`）、`encode_response/encode_result_error`；基类 `Plugin(HostContext)`（纯虚 `handle(service,method,payload)`，`protected HostContext host_`）；6 参宏 `CLEVIS_PLUGIN_ENTRY(CLASS,ID,VER,HASH,SCHEMA,CAPS)`（`CAP_SYNC=1<<0`）。

### 1.2 两个入口迁移到 `clevis::plugin::Plugin` + 官方宏

- `plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp`：
  - 改 include/命名空间到官方模板；新增内部助手 `rpc_fail(code,msg)`（构造 `clevis::plugin::RpcFailure(clevis::plugin::RpcError(...))`），替换原 6 处手写 throw/错误编码；
  - 入口改用 `CLEVIS_PLUGIN_ENTRY(..., CAP_SYNC)`，插件类保留公有构造 `(HostContext, const std::vector<uint8_t>&)`（宏以 `new CLASS(host, config)` 构造，签名必须匹配）。
- `plugins/shallow-infra-backend-hip-gfx906/cpp/clevis_plugin_entry.cpp`：整体重写，**删除自带的整份 `PluginDescriptor/PluginApi/Reader/Writer/encode/decode/abi_*` 重复实现（净 −445 行）**，完整保留 `NativeApi`（dlopen 懒加载 HIP helper）与 `info/smoke/microbench/executor_selftest` 业务、`config` 解析（`path=`/绝对路径/空）。
- 两入口均通过 `g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only`（qwen4-core 另需 `-D__HIP_PLATFORM_AMD__=1 -I$ROCM_PATH/include`）。
- 用 `CLEVIS_CLI=/nonexistent` 强制构建脚本使用签入的 generated 头（避免构建期触发 `clevis sdk generate` 改文件），全量构建两 `.so` 成功：backend 57 KiB、qwen4-core 536 KiB；`nm -D` 均只导出 `clevis_plugin_descriptor` / `clevis_plugin_entry` 两个符号。

### 1.3 离线描述符校验（不启动 host）

自写 `/tmp/desc_check.cpp`（编译为 `/tmp/desc_check`，include `plugins/common/cpp`）`dlopen` 两 `.so` 调 `clevis_plugin_descriptor()`，输出归档于 `assets/clevis_v11_template_20261227/descriptor_{backend,qwen4_core}.txt`：

```
backend:    desc_size=104 abi=6 api=[11,11] schema=1 caps=0x1
            id='shallow-infra-backend-hip-gfx906' ver='0.1.0' hash=0x096c42d1a443d585
qwen4-core: desc_size=104 abi=6 api=[11,11] schema=1 caps=0x1
            id='shallow-infra-qwen4-core' ver='0.1.0' hash=0xc9e42ece4010bdd0
```

`PluginApi` 7 个函数指针非空；qwen4-core 的 `RUNPATH` 正确解析 `libamdhip64` 与自带 HIP helper。地址列随 ASLR 变化，无意义。

## 2. 线格式纠错核对（bincode 1.3.3）

Clevis 侧实测并明确的两条规则，本轮逐条核对自研编解码：

1. **`Option<T>` 判别标签是 1 字节 `u8`**（`RpcResponse.error` 走此条：`None`=0、`Some`=1 后接 `RpcError{code,message}`）；
2. **普通枚举 / `Result<T,E>` 变体索引是 4 字节 `u32`**（ABI invoke 边界的 `Result` 包络走此条；官方模板 `Writer::tag(u32)` 与 `Writer::option_tag(u8)` 已分别实现，`encode_result_error` 用 `tag(1)`）。

迁移后自研代码不再维护编解码，统一走模板，从根上消除两类标签宽度混用。**端到端实证**：

- 成功路径 `info`：`RpcResponse.error = None`（`option_tag(0)`），host 正确解码返回 `ok:true`；
- 错误路径 qwen4-core `no_such_method`：插件返回 `RpcFailure(NOT_FOUND, ...)`，`error = Some(...)`（`option_tag(1)` 单字节标签），新 host 正确解码为
  `error: CONTROL_ERROR: NOT_FOUND: unknown qwen4-core method: no_such_method`，`rc=1`，**无 panic、无解码失败、无字节错位**。

未授权服务 `/shallow-infra/nope` 在**鉴权层**先于插件查找被拒：`PERMISSION_DENIED: permission denied: cli -> /shallow-infra/nope`（`rc=1`），符合“先授权后路由”。

## 3. 从 Clevis main 重建并部署（不用旧 04:48 二进制）

### 3.1 工具链

默认 rustup `stable-x86_64-unknown-linux-gnu` 目录为空、cargo 代理报 “cargo binary ... not applicable”；本机可用工具链为 **1.101.0**（`/home/wpp/.rustup/toolchains/1.101.0-x86_64-unknown-linux-gnu/bin`，cargo/rustc 1.101.0，2026-12-22）。构建命令：

```bash
cd /home/wpp/nexus/clevis
export PATH=/home/wpp/.rustup/toolchains/1.101.0-x86_64-unknown-linux-gnu/bin:$PATH
export RUSTUP_TOOLCHAIN=1.101.0-x86_64-unknown-linux-gnu CARGO_BUILD_JOBS=8
cargo build --release -p clevis-cli -p clevis-host -p clevis-cli-control \
  -p clevis-system-nexusdb -p clevis-bridge-plugin
# 3m09s，产物时间 16:18–16:20
```

### 3.2 部署到仓库外 runtime（不随 git）

`/home/wpp/shallow-infra-runtime/clevis/`：

- `bin/clevis`、`bin/clevis-host` 更新为 16:19/16:20 新产物（旧 bin 备份 `/tmp/clevis_bin_bak_162146/`）；
- sys 三个 cdylib + 各自源码 `plugin.clevis`：`cli-control`（`libclevis_cli_control.so`）、`nexusdb`（**产物名 `libclevis_system_nexusdb.so`**，不是 `libclevis_nexusdb.so`，首次部署脚本因此在 `set -e` 中断，已按显式产物名映射补齐）、**新增 `plugin-bridge`（`libclevis_bridge_plugin.so`，本轮第 5 个系统插件）**；
- 两个 shallow `.so` 覆盖到 `plugins/shallow-infra/{backend-hip-gfx906,qwen4-core}/`；`cmp` 校验 5 个 `.so` 与构建产物**逐字节一致**。

`run_host.sh` 仍 source `/home/wpp/shallow-infra-p0/env.sh`，导出 `CLEVIS_PLUGIN_DIR=$RT/plugins`、`CLEVIS_DATA_DIR=$RT/data`、`CLEVIS_CONTROL_SOCKET=$RT/control.sock`、`SHALLOW_INFRA_HIP_GFX906_LIB=.../libshallow_infra_hip_gfx906.so`，`exec bin/clevis-host serve --config clevis.conf`（`db_shards 1`）。

## 4. 严格 11-only 协商的可执行证据

- 协商实现 `crates/foundation/clevis-abi/src/lib.rs:330`：`if api_min != HOST_API_VERSION || api_max < HOST_API_VERSION { None } else { Some(11) }`，即**仅接受 `api_min == 11` 且 `api_max >= 11`**（`11..=11` 与前向兼容的 `11..=12` 可过；`(1,9)/(9,9)/(1,10)/(9,10)/(10,10)/(1,11)/(9,11)/(10,11)/(1,8)/(8,8)/(12,12)/(11,10)` 全拒）。
- `cargo test --release -p clevis-core`：`descriptor_accepts_only_v11_and_rejects_legacy_and_future_ranges ... ok`（1 passed）。
- `cargo test --release -p clevis-plugin-sdk`：**6 passed**，含
  `kernel::tests::sdk_declares_v11_only_and_host_rejects_legacy_ranges` 与
  `macros::tests::exported_descriptor_uses_v11_sdk_api_range`。
- 完整输出归档：`assets/clevis_v11_template_20261227/negotiate_tests.txt`（core 测试的过滤计数行也保留；目标用例 `ok` 行在 `/tmp/clevis_negotiate_test.log`）。

## 5. 新 host 端到端实测（2026-12-27 16:23–16:30）

启动 `clevis-host`（pid 306137，日志 `host_v11.log`，socket `control.sock` + `.token`），`plugin status`（原始 JSON：`plugin_status_after_start.json`）显示 **5 插件全部 `accepting`、`state_schema=1`**：

| id | plugin_id | 类型 | services | mount |
|---:|---|---|---:|---|
| 1 | `nexusdb` | system | 6 | — |
| 2 | `plugin-bridge` | system | 1 | `/system/plugin-bridge` |
| 3 | `cli-control` | system | 5 | `/system/cli-control` |
| 4 | `shallow-infra-backend-hip-gfx906` | ordinary | 1 | `/shallow-infra/backend-hip-gfx906` |
| 5 | `shallow-infra-qwen4-core` | ordinary | 1 | `/shallow-infra/qwen4-core` |

### 5.1 授权 / 信息 / GPU / 错误路径 / smoke（`e2e_info_errors_smoke.txt`）

- `clevis grant cli /shallow-infra/qwen4-core` 与 `.../backend-hip-gfx906` 均 `effective:true`（`cli` 为调用方主体，返回 `plugin_id:"cli"`）。
- qwen4-core `info`：`ok:true`、`loaded:false`、11 个方法清单、`interface_hash=0xc9e42ece4010bdd0`。
- qwen4-core `hip_info`：AMD Radeon Pro VII / `gfx906:sramecc+:xnack-` / warp64 / 60 CU / HBM 17,163,091,968 B / HIP 60342134。
- backend `info`：同上设备，`hbm_free_bytes=17,142,120,448`、`hbm_meminfo_ok=true`、`gfx906_target=true`（dlopen 懒加载 helper 成功）。
- 错误路径见 §2（`NOT_FOUND` 的 `Some` 标签解码；未授权服务在鉴权层 `PERMISSION_DENIED`）。
- backend `smoke`：`gfx906_vec_add_kernel`，1,048,576 elements，`max_abs_error=0`、`verify_ok=true`；kernel 0.621759 ms、约 20.238 GB/s（**测试时引擎 CPU 长任务刚结束/可能并行，计时非稳态，仅证明内核正确与链路通，不作性能结论**）。

### 5.2 qwen4-core `step` 16 token（`e2e_step16_repeat_state.txt`）

payload `{"prompt":"The capital of France is","max_tokens":16,"gpu":true,"threads":10}`：

- 输出 ids `[11751,13,561,6511,314,9338,369,524,6924,13,14833,11,279,6511,314,9338]`，文本 `" Paris. The capital of France is not London. Therefore, the capital of France"`，`seq_len=20`，与无 MTP CPU greedy 基线及上轮 RPC 基线**逐 token 一致**。
- 耗时：首次 4295.59 ms / 268.475 ms per generated token（含 prefill 与首批专家上传）；同 prompt 重复 step 因生成前自动 reset 而**幂等**，ids/文本完全相同，warm 2904.23 ms / 181.514 ms/token（非稳态基准）。
- QSA 计数：`queries=200 / pools_scored=450 / cells_selected=2100 / avg=10.5 / top_k=2048`，与短上下文解析账吻合。
- 本次走 **GPU + 动态专家槽缓存默认配置**（`expert.enabled=true, predictor=recency, async_prefetch=true`，112 槽/层 ×40 = 4480 槽，resident 1961、`gpu_bytes_used=6,376,579,072 B`，`evictions=0`，首轮 `demand_hit_rate=0.6936`、`prefetch_hit_rate=1.0`、`prefetch_loads=0`——recency 候选恰为驻留工作集，故不宣称预取加速；累计 40 steps 后 `demand_hit_rate=0.8468`）。
- `state`：`loaded:true, seq_len:20, load_ms≈893.09`，累计 `gpu_calls_total=53720 / cpu_calls_total=3680`。

> 说明：这是 **GPU 专家槽缓存 + Clevis RPC** 的 E2E；**MTP 与 GPU 专家槽的组合尚未 E2E**（MTP GPU smoke 当时用 `SI_GPU_EXPERT_CACHE=0`），MTP 也尚未接入 RPC，见 `MTP_IMPLEMENTATION_20261227.md`。

## 6. 清理（已实测回到空闲基线）

- `kill $(cat host_v11.pid); pkill -x clevis-host` 后 `pgrep -x clevis-host` 为空，`control.sock` 被优雅删除（`.token` 一并清理）；
- 无 `shallow-infra-engine` / `llama-server` 残留 comm，`ss -ltn` 无 8080 监听（llama-server 全程未启动）；
- `rocm-smi --showpids` = “No KFD PIDs currently running”，GPU use 0%；
- **VRAM Total Used Memory = 97,353,728 B，与同机空闲基线逐字节一致**（需先 `source /home/wpp/shallow-infra-p0/env.sh`，否则 `rocm-smi` 不在 PATH）。

## 7. 与旧报告/旧部署的口径差异

1. 旧报告 `CPP_PLUGIN_V11_QWEN4_CORE_20261227.md` 记录的“04:48 host 支持 9..=11、主仓源码已收紧但二进制未重建”的临时状态，**已被本轮从 `1b652201` 重建的严格 11-only host/sys 取代**；当前 `negotiate_host_api` 只接受 `api_min=11`（`api_max>=11`），v9/v10 及所有跨区间/未来区间均拒绝。
2. 旧的手写共享头 `plugins/common/cpp/clevis_cpp_abi.hpp` 已删除，统一为官方 `clevis_plugin.hpp`；后续不再维护独立重复 ABI/bincode 实现，升级走“整体替换 vendor 文件 + 校验 sha256”。
3. runtime 部署目录在仓库外（`/home/wpp/shallow-infra-runtime/clevis`），**不随 git 走**；仓库只保留插件源码、构建脚本、generated 头与本报告证据。
4. `plugin-bridge` 是本轮新部署的第 5 个插件（`/system/plugin-bridge`，mount 同名）；其 manifest/配置若 Clevis 侧后续有正式要求，以 Clevis 为准。

## 8. 遗留与后续

- 官方模板为 header-only，未来 Clevis 升级模板后需整体替换 `plugins/common/cpp/clevis_plugin.hpp` 并重新跑离线描述符 + 本机 E2E（流程见 `plugins/common/cpp/README.md`）。
- 本轮 E2E 为单机本机、单序列 greedy、短上下文；未覆盖并发多调用方、崩溃恢复/state migrate、Windows 兼容与 plugin-bridge 跨进程桥的完整用例（这些归 Clevis 侧验证）。
- 插件 RPC 面仍是 11 个方法；MTP、外部 sidecar one-token-ahead 流式预测注入（JSONL/管道后台读线程）尚未经 RPC 暴露或与模板 `stream`/`migrate_state` 回调对接。
- 构建仍依赖本机 1.101.0 工具链与 ROCm 6.3.3 前缀；CI/干净环境的工具链固定与 `clevis sdk generate` 再生成流程待补。

## 9. 证据清单（`assets/clevis_v11_template_20261227/`）

- `descriptor_backend.txt` / `descriptor_qwen4_core.txt`：两 `.so` 离线描述符与 7 函数指针；
- `negotiate_tests.txt`：clevis-core 1 项 + clevis-plugin-sdk 6 项 v11-only 协商单测结果；
- `plugin_status_after_start.json`：新 host 启动后 5 插件完整 status JSON；
- `e2e_info_errors_smoke.txt`：grant / info / hip_info / backend info / 两个错误路径 / smoke 原始输出；
- `e2e_step16_repeat_state.txt`：begin/step 16 token、重复幂等、state 与最终 status 解码。
