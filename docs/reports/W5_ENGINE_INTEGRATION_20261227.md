# W5 EngineRuntime 集成报告（2026-12-27）

- 工作树：`/home/wpp/si-wt/w5`
- 分支：`gpu/w5-engine-integration`
- 基线 HEAD：`0cd2858`
- 已合入 W4 Merge2 修复：`14aad28`（fast-forward，包含 `4f1d83d` 的 fence 与真机 smoke 修复）
- 硬件：AMD MI50 16GB（gfx906），权威显存口径为 `hipMemGetInfo` / `rocm-smi --showmeminfo vram`：Total `17,163,091,968 B`（15.984 GiB）；`rocm-smi --showproductname` 的 32GB SKU 字符串不作为预算依据。
- GPU 操作均在 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 下串行执行；未启动 `llama-server`。

## 1. 结论

W5 已完成**进程级组合根、独立 main 接线、qwen4-core Clevis 插件接线、生命周期收口、tiny-synth 编排测试和 Qwen4-35B-A3B 真机冒烟**：

- `engine/build_engine.sh` 全绿，产出 `build/shallow-infra-engine`。
- `plugins/shallow-infra-qwen4-core/build_clevis_plugin.sh` 全绿，`.so` 仅导出 `clevis_plugin_descriptor`、`clevis_plugin_entry` 两个 C 入口；`RTLD_NOW` 加载成功。
- Qwen4-35B-A3B Q4_K_XL 16-token GPU 输出文本与 ids 均与基线一致；CPU 16-token 回归也与基线一致。
- `--mtp` 布尔形式与历史 `--mtp 2` 深度形式均可解析；真机 MTP smoke 退出码 0，10 个 draft 接受 7 个，输出 ids 与基线一致。
- W1、W2、W3、W4（CPU + 真机 GPU smoke）和新增 W5 Runtime 测试全部通过。
- `gpu_hip.cpp` 文件静态默认 `VramManager` / 最小 `TestScratch` 池和热路径 `reap_all()` 已移除；生产路径必须由 `EngineRuntime` 注入已初始化 manager。

但必须明确：**本次成功的 Qwen4 前向仍主要走旧 `engine/qwen4.cpp` 参考引擎及其旧 expert/QSA 统计路径。** `EngineRuntime` 已持有并初始化 W2/W3/W4 所需的 `VramManager`、`GpuHandle`、`PageManager`、`SessionManager`、`ExpertCache`、`PredictorBridge`，W4 模块也通过独立测试和真机 smoke 验证；但旧 Qwen4 forward 尚未替换为逐 token 调用 W2 QSA、W3 GDN、W4 PageManager/ExpertCache/PredictorBridge 的新执行链。因此本报告不宣称 Qwen4 已完成 W2/W3/W4 内核级前向替换。

## 2. 本次新增/修改

### 2.1 组合根与兼容层

- 新增 `engine/engine_runtime.hpp` / `engine/engine_runtime.cpp`
  - 统一持有 `si::memory::VramManager`、gfx906 `IMemoryBackend`、`GpuHandle`、共享 `ICopyBackend`。
  - 从 `ModelSpec`、`VramPlanBuilder`、GGUF 静态权重扫描和实时 `memory_info()` 生成 `BudgetPlan` / `StateLayout`。
  - 初始化 W4 `PageManager`、`SessionManager`、`ExpertCache`、`PredictorBridge`。
  - 提供 session 创建/销毁、`poll()`、pool 布局文本、`statsJson()`、`backendInfoJson()` 和显式 `shutdown()`。
- 新增 `engine/gpu_legacy_compat.hpp`
  - 将旧 `qwen4.cpp` 使用的 `gpu_copy_async` / `gpu_free_weight` / 同步 `gpu_gemv(host x/y)` 名称薄适配到 v2 异步 DeviceBackend。
  - host-vector GEMV 兼容路径使用临时 device staging：H2D → `gpu_matmul(..., m=1, x_dev, y_dev)` → D2H，避免把 host 指针传给 device-only kernel。
  - 该层是旧参考引擎迁移期兼容层，不是最终 runner 架构。

### 2.2 独立 main

`engine/main.cpp`：

- `--gpu` 模式下解析/加载 `ModelSpec`、扫描静态权重字节、创建 `EngineRuntime`，再构造现有 `Qwen4Engine`。
- `--stats-out` 与 MTP stats 中追加 `runtime` 段；引擎销毁后写入 `cleanup` 快照，然后显式 `runtime->shutdown()`。
- 修复 `--mtp` 参数解析：同时支持布尔形式 `--mtp`（默认深度 1）和历史深度形式 `--mtp 2`；不再把下一个 `--verbose` 当成整数。
- CPU 模式保持原路径；本次 CPU 16-token 输出与基线一致。

### 2.3 生命周期收口

`engine/gpu_hip.cpp`：

- 删除文件静态 `s_default_vram`、默认最小 1 GiB `TestScratch` 池、128 MiB workspace 自初始化逻辑。
- 生产 engine/plugin 未注入 manager 时，`gpu_create_hip()` 明确失败并提示由 `EngineRuntime` 注入。
- `gpu_free()` 不再在每个兼容释放点扫描全部 lease 并调用 `reap_all()`；改为 `release()` 后由分配压力重试或 `EngineRuntime::poll()` 回收。
- `gpu_destroy()` 在双 stream drain 后执行一次 `poll_reap(nullptr)`。
- `gpu_upload()` 优先从 `StaticWeights` 池分配，失败再回退通用 arena。
- 新增测试专用 `engine/tests/gpu_test_vram_lane.cpp`：仅 W1-W3 独立测试链接，通过 weak symbol 提供测试 manager；生产 engine/plugin 不链接该文件。

### 2.4 qwen4-core Clevis 插件

`plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp`：

- 移除直接 HIP runtime include、`hipGetDeviceCount` / `hipGetDeviceProperties` / `hipGetErrorString` 查询。
- 设备信息改由 `EngineRuntime::backendInfoJson()` 和后端 C ABI 提供。
- handler 持有 `EngineRuntime`，成员声明顺序保证 `Qwen4Engine` 先于 runtime 析构。
- `state_json()` / `kv_json()` 从 `ModelSpec` / `EngineRuntime` 取层数、attention 数、MTP 数、top_k 与池状态。
- 构建脚本编译 worktree 内 gfx906 helper、全部 `engine/*.cpp`（除 `main.cpp`）和 memory 静态对象。

### 2.5 W5 测试与脚本

- 新增 `engine/tests/test_w5_engine_runtime.cpp`：tiny-synth 真机集成测试，覆盖 Runtime 初始化、W1 F32 identity matmul、W3 RMSNorm、W4 PageManager COW rollback/commit、tentative arena 归零。
- 新增 `engine/tests/run_w5_tests.sh`：构建 engine/test，持锁运行 tiny-synth 测试、Qwen4 16-token 基线比对、MTP smoke，并检查 KFD PID、8080、残留进程和显存。
- 更新 `run_w1_tests.sh`、`run_w2_tests.sh`、`run_w3_tests.sh` 链接测试专用 VramManager lane。

## 3. 真机结果

### 3.1 权威显存与 Runtime 计划

最终 Qwen4 GPU 运行时 Runtime 实测：

```text
backend=hip-gfx906
free=17142120448 B
total=17163091968 B
usable_plan=16635482079 B
reserve=536870912 B
```

Qwen4 计划池容量合计 `9,915,944,943 B`，其中：

- `static_weights` capacity/used：`2,278,023,168 B`，413 个 lease；
- `w5_compat_scratch` capacity：`6,182,666,223 B`，承载旧 `qwen4.cpp` 参考引擎的动态专家/scratch 分配；
- 120 个 W4 expert gate/up/down 固定池，各 `9,437,184 B`；
- 10 个 KV 池，各 `524,288 B`；
- 30 个 GDN 池，各 `2,195,456 B`；
- 另有 indexer、PLE、MTP state/tentative、control、workspace、staging 等池。

池容量是 manager 计划口径；`used_bytes` / `peak_bytes` 是 lease 记账口径，不等同于 `rocm-smi` 物理占用峰值。本次未在推理过程中采样 `rocm-smi` 峰值，因此不报告物理峰值。

### 3.2 Qwen4 16-token 基线

命令：

```bash
./build/shallow-infra-engine \
  --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL \
  --prompt "The capital of France is" \
  --max-tokens 16 --gpu --verbose \
  --stats-out build/w5/logs/qwen_gpu_stats.json
```

生成文本：

```text
 Paris. The capital of France is not London. Therefore, the capital of France
```

生成 ids：

```text
11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338
```

与 `/home/wpp/si-wt/baseline/cpu_base16.out` 和基线 ids 完全一致。最终一次运行引擎总耗时 `9063.4 ms`。

CPU 对照命令不加 `--gpu`，文本与 ids 同样匹配基线。

### 3.3 MTP smoke

命令使用 `--mtp`（布尔形式）和 `--mtp-stats-out`。最终结果：

```json
{
  "enabled": 1,
  "D": 1,
  "rounds": 10,
  "drafts_proposed": 10,
  "drafts_accepted": 7,
  "acceptance_rate": 0.7,
  "mtp_forwards": 20,
  "target_forwards": 25,
  "seed_forwards": 4,
  "mtp_ms": 407.9,
  "target_ms": 10370.6,
  "total_ms": 10993.1,
  "wall_ms": 10993.1,
  "final_pos": 22
}
```

输出 ids 仍为上述基线序列，进程 rc=0。

注意：该 MTP 路径是旧 `qwen4.cpp` 的 `generate_greedy_mtp()` / 旧统计链；它证明 `--mtp` 接线、参数解析、GPU 运行和输出正确性，但**不等于** W4 `SessionManager` tentative transaction 已接入 Qwen4 MTP verify。W4 COW/commit/rollback 的模块级证据来自 W5 Runtime 测试和 W4 真机 smoke。

### 3.4 生命周期与清理

Qwen4 正常运行的 cleanup 快照（引擎对象已销毁、`runtime->poll()` 后、`runtime->shutdown()` 前）：

```text
used_bytes=66,582,848
peak_bytes=6,860,242,240
live_leases=223
alloc_calls=60,239
release_calls=60,016
reap_calls=25
gpu.device_bytes_live=0
gpu.host_syncs=85
gpu.events_live=50
```

MTP cleanup 快照：

```text
used_bytes=66,582,848
peak_bytes=7,152,944,704
live_leases=223
alloc_calls=73,951
release_calls=73,728
reap_calls=25
gpu.device_bytes_live=0
gpu.host_syncs=85
gpu.events_live=50
```

`live_leases=223` 是 Runtime 仍持有的 W4 固定池/控制 lease；快照后 main 显式调用 `runtime->shutdown()`，随后进程退出。进程结束后的卫生检查：

```text
No KFD PIDs currently running
VRAM Total Used Memory (B): 88,506,368
:8080 not listening
no shallow-infra-engine / test_w5_engine_runtime process
```

`88,506,368 B` 与运行前驱动空闲水位一致（历史基线约 `97,353,728 B`，差异为驱动/其他进程浮动）。

## 4. 回归结果

最终回归日志位于 `build/w5-logs/` 与 `build/w5/logs/`。

| 套件 | 结果 |
|---|---|
| memory | `test_vram_manager` 59 checks、`test_vram_residency` 55 checks，全部通过 |
| W1 | `W1 test runner: ALL GREEN`；含 F32 matmul、quant GEMV、VramManager 等 |
| W2 | indexer 全部通过；34 个 attention scenarios 通过；`W2 TESTS PASSED` |
| W3 | vec 76、GDN 72、MoE 38、PLE 70，共 **256 checks**，`failures=0` |
| W4 CPU | session 115、page 207、expert 95、predictor 60、VRAM 集成 456，共 **933 checks** |
| W4 `--gpu` | rc=0；expert GPU smoke **141 checks**，expert evict/reload、page evict/prefetch、GDN spill/resume 真机往返通过；KFD/8080/显存卫生通过 |
| W5 Runtime | **29 个 OK 检查，0 FAIL**；`W5_RUNTIME_TEST: ALL PASSED` |
| W5 Qwen4 | 文本/ids 基线匹配；MTP rc=0；`W5_TESTS: ALL PASSED` |

W4 Merge2 fence 修复已随 `14aad28` 合入。W5 工作树没有继续修改 `page_manager*`、`expert_*`、`session_state*`、`vram_lease*`、`vram_plan_builder*`、`vram_host_backing*`、`kv_page_store*`、`predictor_*` 或 `tests/test_expert_cache.cpp`。

## 5. Clevis 插件验证

构建产物：

```text
plugins/shallow-infra-qwen4-core/build/clevis-plugin/libclevis_shallow_infra_qwen4_core.so
```

符号：

```text
T clevis_plugin_descriptor
T clevis_plugin_entry
```

动态依赖包含 worktree 内 `libshallow_infra_hip_gfx906.so` 与 ROCm `libamdhip64.so.6`，无 `not found`。使用 `ctypes.CDLL(..., mode=RTLD_NOW|RTLD_GLOBAL)` 可成功加载并解析两个入口。

`clevis sdk generate` 可重新生成 C++ SDK 头；本次未启动常驻 Clevis host 做 RPC `step/generate` 端到端调用，因此插件宿主加载与 RPC 方法级验证仍需在 Clevis 运行时环境补测。

## 6. 未闭合项与后续约束

1. **Qwen4 forward 尚未切换到 W2/W3/W4 新执行链。**
   当前成功路径仍是旧 `qwen4.cpp`；Runtime 自己的 `GpuHandle` 显示 `compute_ops=0`、`predictor.submitted=0`，旧引擎内部另有 `GpuHandle` 和旧 expert cache。后续应新增独立 `gpu_runner*` / `gpu_session_glue*` 拆分文件，避免继续把逻辑塞回 2000 行参考引擎。

2. **W2 QSA 与 W4 PageManager 的 KV 布局尚未对齐。**
   W4 `PageManager` 每页按 K+V 连续布局（`page_bytes = page_tokens * 2 * kv_dim * elem`，页内先 K 后 V）；W2 `QsaKvAppendArgs` 使用独立 `k_pool/v_pool`，kernel 寻址按各自 page stride。直接把 `poolDevicePtr()` 加半页偏移传给 W2 会有 stride 不匹配风险。需要 adapter 或先统一 W2/W4 池布局接口；本 W5 未修改 W4 文件。

3. **W4 ExpertCache 尚未驱动 Qwen4 MoE kernel。**
   Merge3 后的硬约束是：未来每个 MoE 层 kernel launch 前显式调用幂等的 `ExpertCache::waitForCompute(layer)`；不得绕过 evict 状态机直接 `releaseSlot(..., 0)`。当前 W5 代码没有 W4 expert kernel launch，也没有绕过 `evictSlot` 的释放；接入 runner 时必须落实该顺序。

4. **MTP 真机验证不等同 W4 tentative 事务接入。**
   旧 MTP 路径已验证输出和参数解析；W4 `beginTentative/cowTouchPage/commit/rollback` 已在 W5 测试与 W4 GPU smoke 中验证。后续需把 Qwen4 MTP verify 接到 `SessionManager` tentative 生命周期，并补脏页回滚、shadow lease fence 和 session 释放后的池归零证据。

5. **插件尚未经 live Clevis host RPC 验证。**
   目前证据为构建、导出符号、`RTLD_NOW` dlopen 和 SDK 生成；还需在实际 Clevis 宿主中验证 `info`、`hip_info`、`state`、`kv`、`step`、`generate`。

6. **旧 API 迁移目前是兼容层而非全量 call-site 重写。**
   `gpu_legacy_compat.hpp` 恢复旧引擎编译和运行，目的是先保住真机基线；后续 runner 应直接使用 DeviceBackend v2 异步 API，移除 host staging GEMV 兼容路径和 `w5_compat_scratch` 过渡池。

## 7. 复现命令

```bash
cd /home/wpp/si-wt/w5
source /home/wpp/shallow-infra-p0/env.sh

# 构建
bash engine/build_engine.sh
bash plugins/shallow-infra-qwen4-core/build_clevis_plugin.sh

# W1-W4 与 W5 集成
bash engine/tests/run_w1_tests.sh
bash engine/tests/run_w2_tests.sh
bash engine/tests/run_w3_tests.sh
bash engine/tests/run_w4_tests.sh --gpu
bash engine/tests/run_w5_tests.sh

# 仅跑 W5 tiny-synth + 构建，跳过 Qwen4
SI_W5_SKIP_QWEN=1 bash engine/tests/run_w5_tests.sh
```

## 8. 提交与边界

- 本报告和 W5 源码/脚本仅提交到 `gpu/w5-engine-integration`，不 push。
- 未修改主仓 `/home/wpp/shallow-infra`，未修改其他 `w1`–`w4` worktree。
- 构建产物、`build/` 日志和插件生成头按 `.gitignore` / 现有跟踪状态处理；提交前仅 `git add` 本次有意变更的源码、脚本和报告。
