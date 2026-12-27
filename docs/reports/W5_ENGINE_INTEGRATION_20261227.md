# W5 EngineRuntime 集成报告（2026-12-27 最终版）

- 工作树：`/home/wpp/si-wt/w5`
- 分支：`gpu/w5-engine-integration`
- 功能检查点提交：`34804ab feat(w5): wire Qwen4 GPU chain and mixed expert pools`
- 基线父提交：`4db0c60 feat(w5): add EngineRuntime composition root`
- 硬件：AMD MI50 16GB（gfx906）。权威显存口径为 `rocm-smi --showmeminfo vram` / `hipMemGetInfo`：Total `17,163,091,968 B`（15.984 GiB）；不使用 32GB SKU 字符串作为预算依据。
- GPU 操作均在 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 下串行执行；未启动 `llama-server`，未修改主仓 `/home/wpp/shallow-infra` 或其他 worktree。

## 1. 最终结论

W5 已把 Qwen4-35B-A3B 的 trunk 前向接到模块化 GPU 执行链，并完成 `engine/qwen4.cpp` 等价拆分：

1. **Qwen4 16-token 文本与 ids 与基线逐字一致**。最终正常运行输出：

   ```text
    Paris. The capital of France is not London. Therefore, the capital of France
   ```

   ```text
   11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338
   ```

2. **新链实际执行 W1/W2/W3/W4 路径**，不是只构造 Runtime：正常 16-token stats 中 `gpu_chain.path="w5-modular-gpu-chain"`、`modular_chain=true`，并记录 W1 matvec、W2 indexer/QK/KV/attention、W3 GDN/vec、W4 expert plan/launch 与 Predictor submit。
3. **MTP target verification 已接入新链和 W4 tentative COW 事务**。D=1、10 rounds、proposed=10、accepted=7、acceptance=0.70，输出 ids 与基线一致；`page_cache` 记录 100 次 tentative begin、100 个 COW page、30 次 rollback。
4. **tiny-synth 已做模型无关 Runtime/runner 集成验证**：F32 1000×192 output projection 对拍、W1/W3 设备算子、W4 KV view 几何、PageManager COW commit/rollback 和 tentative arena 归零均通过。该测试不是完整 6 层 tiny Transformer 全层 forward/logits E2E，报告第 5 节明确边界。
5. **`engine/qwen4.cpp` 已从 2771 行单文件拆为 34 行公共 API 薄壳**；配置、权重、GPU runtime、expert cache、HC、PLE、GDN、QSA、MoE、forward、MTP、stats 各自独立文件。拆分后 engine、Clevis 插件和全量回归均重新构建/运行通过。
6. **全量回归 rc=0**：memory、W4 CPU+GPU、W1、W2、W3、W5 串行通过；最终卫生检查为 VRAM `88,506,368 B`、`No KFD PIDs`、无测试/引擎残留进程、`:8080` 未监听。
7. **最终代码后 Clevis 插件重建成功**，仅导出 `clevis_plugin_descriptor`、`clevis_plugin_entry`，并通过 `RTLD_NOW|RTLD_GLOBAL` dlopen。

必须如实说明：当前成果是**功能与正确性打通**，不是性能完成态。`GpuChainRunner::matvec()` 仍有逐次 host staging，正常运行 `host_syncs=46,718`、H2D/D2H 流量高；MTP draft 生成 `mtp_run()` 的 blk.40 私有 QSA/MoE 仍是参考 CPU 路径，新 GPU 链和 W4 COW 覆盖的是 trunk target verification。

## 2. 新执行链结构

### 2.1 调用关系

```text
Qwen4Engine public API（engine/qwen4.cpp，薄壳）
  └─ Qwen4Engine::Impl（qwen4_impl.hpp 声明，各模块 .cpp 实现）
       ├─ qwen4_config.cpp          parse_config / bind_weights / bind_mtp
       ├─ qwen4_gpu_runtime.cpp     EngineRuntime、device tensor、scratch、matvec 包装
       ├─ qwen4_forward.cpp         embedding、逐层主前向、输出 head/logits、生成编排
       │    ├─ qwen4_hc.cpp         HyperConnection mix/combine
       │    ├─ qwen4_ple.cpp        PLE embedding/apply
       │    ├─ qwen4_gdn.cpp        GDN state、W3 vec/GDN 路径
       │    ├─ qwen4_qsa.cpp        QSA indexer、W2 QK/KV/attention、PageManager 接线
       │    └─ qwen4_moe.cpp        router、shared expert、W4 routed expert/CPU fallback
       ├─ qwen4_expert_cache.cpp    W4 ExpertCache、slot map、预取/驱逐/等待/GEMV 分派
       ├─ qwen4_mtp.cpp             snapshot/restore、draft、seed、greedy MTP、COW 事务
       └─ qwen4_stats.cpp           JSON stats 与 dump 辅助
```

`EngineRuntime` 是进程级组合根，统一持有 `VramManager`、gfx906 `IMemoryBackend`、`GpuHandle`、copy backend、W4 `PageManager` / `SessionManager` / `ExpertCache` / `PredictorBridge`。Qwen4 引擎通过注入的 runtime 使用这些对象，不再在生产路径创建文件静态默认 VRAM manager。

### 2.2 W1–W4 实际接线

- **W1**：`GpuChainRunner::matvec()` 通过 Runtime `GpuHandle` 发起设备 matvec；当前兼容实现为 host vector → H2D staging → W1 kernel → D2H。
- **W2**：QSA 路径接入 W2 indexer/QK preprocess/KV append/attention 计数与 kernel；trunk 10 个 QSA 层使用对应 `PageManager`，并通过 W4 拆分 K/V 池承载。
- **W3**：GDN 层使用 W3 GDN/vec 算子与设备临时区，host/device state 同步由 `qwen4_gdn.cpp` 管理。
- **W4**：MoE 路由后由 `ExpertCache` 管理 expert slot、device mapping、事件等待、demand/prefetch、evict/reload 和 GEMV 分派；`PredictorBridge` 接收异步预测提交。
- **W4 tentative**：MTP 每个候选 feed 独立开启 `SessionManager::beginTentative(sid)`；匹配时 `commitTentative`，首个不匹配时 `rollbackTentative` 并恢复对应 host `TargetSnapshot`，随后在事务外执行权威 pending forward。

### 2.3 动态配置与混合量化专家

拆分和接线没有把 Qwen4 层数、hidden、expert 数、top_k、压缩比等参数重新写死；这些值仍来自 `Qwen4Config` / `ModelConfig` 和 GGUF 元数据。W4 池布局按运行时每层 expert 类型创建。

真实 GGUF 的专家类型按层变化：

| 层范围 | gate/up | down |
|---|---|---|
| L0–L15 | `Q4_K` | `Q5_K` |
| L16–L23 | `Q4_K` | `Q6_K` |
| L24–L39 | `Q5_K` | `Q6_K` |

每层 16 slots；运行时观测到的单 slot 字节为：

- Q4_K gate/up：`9,437,184 B`
- Q5_K gate/up/down：`11,534,336 B`
- Q6_K down：`13,762,560 B`

这使 L0–15、L16–23、L24–39 的 gate/up/down 池容量分别按真实量化类型分配，而不是按单一 Q4_K 尺寸估算。

## 3. Qwen4 16-token 真机结果

### 3.1 对拍结果

最终 W5 runner 命令由 `engine/tests/run_w5_tests.sh` 串行执行，日志为 `build/w5-logs/reg_w5.log`、`qwen_gpu.out`、`qwen_gpu.err`、`qwen_gpu_stats.json`。

```text
PASS: Qwen4 generated text matches /home/wpp/si-wt/baseline/cpu_base16.out
PASS: Qwen4 generated ids match baseline
```

最终重跑引擎 stderr 记录总耗时 `10,585.6 ms`。该耗时包含当前 host staging、expert demand load/eviction、同步和调试级逐 token 日志，不作为性能优化后的吞吐结论。

### 3.2 正常运行 stats

`gpu_chain`：

```json
{
  "path": "w5-modular-gpu-chain",
  "modular_chain": true,
  "compute_ops": 10860,
  "w1_matvec": 3220,
  "w2_indexer_chunks": 200,
  "w2_qk_preprocess": 200,
  "w2_kv_append": 200,
  "w2_attention": 200,
  "w3_gdn_steps": 600,
  "w3_vec_ops": 5440,
  "w4_expert_plans": 800,
  "w4_expert_launches": 800,
  "predictor_submits": 800,
  "host_staging_bytes": 95242240
}
```

Runtime 记账：

```json
{
  "memory": {
    "pool_total_bytes": 10018181103,
    "used_bytes": 3847660492,
    "peak_bytes": 3848068444,
    "live_leases": 3275,
    "alloc_calls": 42111,
    "release_calls": 38836,
    "reap_calls": 7717
  },
  "gpu": {
    "device_bytes_live": 2441626216,
    "device_bytes_peak": 2442627688,
    "h2d_bytes": 8900545352,
    "d2h_bytes": 1521219680,
    "copy_ops": 41741,
    "compute_ops": 12592,
    "host_syncs": 46718,
    "events_live": 1700,
    "upload_count": 413
  },
  "expert_cache": {
    "demand_hits": 3468,
    "demand_loads": 2932,
    "prefetch_hits": 3476,
    "prefetch_loads": 0,
    "evictions": 2292,
    "h2d_bytes": 6115663872,
    "slot_map_uploads": 800,
    "assignment_uploads": 800,
    "device_bytes": 3847660492
  },
  "predictor": {
    "submitted": 800,
    "consumed": 800,
    "published": 800,
    "hits": 0,
    "compared": 0,
    "thread_running": true
  },
  "page_cache": {
    "cow_pages": 0,
    "tentative_begins": 0,
    "tentative_rollbacks": 0,
    "h2d_bytes": 0,
    "d2h_bytes": 0,
    "truncations": 0
  }
}
```

静态权重通过 `gpu_upload()` 进入 Runtime `StaticWeights` 池：`413` 个 lease、容量/使用 `2,278,023,168 B`，不是旧的裸 GPU 分配。

### 3.3 旧顶层 stats 字段说明

最终 JSON 中仍可见：

```json
"expert": {"enabled": false},
"qsa": {"indexer_layers": 10, "queries": 0, "pools_scored": 0, "cells_selected": 0}
```

这两个是旧 `Qwen4Engine::Impl` 顶层统计结构，当前 Runtime 组合路径没有实例化旧 `expert_mgr`，也没有把 W2 链计数回填到旧 `qsa_states`。它们**不代表新链没有执行**；新链的权威计数位于：

- `gpu_chain.w1_*` / `w2_*` / `w3_*` / `w4_*`
- `runtime.expert_cache`
- `runtime.page_cache`
- `runtime.gpu`

为保持公共 JSON 字段兼容，本轮没有删除旧字段；后续应做 additive 回填或在文档/兼容层中正式标记 deprecated，避免误读。

## 4. MTP target verification 与 W4 COW

最终 MTP 16-token 运行（`qwen_mtp_stats_out.json`、`qwen_mtp.out`、`qwen_mtp.err`）：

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
  "mtp_ms": 419.9,
  "target_ms": 10760.6,
  "total_ms": 11566.9,
  "wall_ms": 11566.9,
  "final_pos": 22,
  "ids": [11751, 13, 561, 6511, 314, 9338, 369, 524, 6924, 13, 14833, 11, 279, 6511, 314, 9338]
}
```

对应新链计数：

```json
{
  "compute_ops": 13695,
  "w1_matvec": 4025,
  "w2_indexer_chunks": 250,
  "w2_qk_preprocess": 250,
  "w2_kv_append": 250,
  "w2_attention": 250,
  "w3_gdn_steps": 750,
  "w3_vec_ops": 6920,
  "w4_expert_plans": 1000,
  "w4_expert_launches": 1000,
  "predictor_submits": 1000,
  "host_staging_bytes": 119052800
}
```

W4 事务计数：

```json
"page_cache": {
  "cow_pages": 100,
  "tentative_begins": 100,
  "tentative_rollbacks": 30,
  "h2d_bytes": 0,
  "d2h_bytes": 0,
  "truncations": 0
}
```

计数关系：10 个 QSA `PageManager` × 10 个候选 feed = 100 次 `beginTentative` / COW page；3 个拒绝轮 × 10 个 QSA `PageManager` = 30 次 rollback。`qsa_forward_w2()` 在 `appendTokens()` 前对当前逻辑页调用 `PageManager::cowTouchPage()`，避免 verify 覆写已有尾页时污染已提交页。

范围限制：

- **已覆盖**：trunk target verification 的新 GPU 链、W4 tentative COW、commit/rollback、host snapshot restore、最终 ids 对拍。
- **未覆盖**：`mtp_run()` 的 blk.40 私有 MTP QSA/MoE 仍是参考 CPU 路径；尚未实现“draft 多 token 一次 GPU 前向”。因此不能把 `mtp_ms=419.9` 解释为完整 GPU MTP draft 性能。

## 5. tiny-synth 模型无关验证

`engine/tests/test_w5_engine_runtime.cpp` 加载 `configs/tiny-synth.json`（运行时日志为 hidden=192、vocab=1000、6 层），Runtime、logits 投影尺寸和 KV geometry 均从 `EngineRuntime::spec()` / `resolved_attention()` 读取，不依赖 Qwen4 层数或专家数硬编码。最终通过项包括：

- `EngineRuntime` 持有 `GpuHandle`，初始化 tiny-synth 两个 attention `PageManager`、`SessionManager`、`ExpertCache`。
- W1 F32 identity matmul：`max_abs=0`。
- W3 RMSNorm：`max_abs=0`。
- 模型无关 `GpuChainRunner` 上传 F32 `1000×192` output projection 并生成 logits：CPU reference `max_abs=8.38190317e-09`。
- W4 split KV view 几何：`page_tokens=8`、`kv_dim=128`、`page_stride_elems=2048`。
- W4 `PageManager` COW：`cowTouchPage()` 后 block table 指向物理 COW page；rollback 恢复原映射；commit 后 tentative shadow arena 无 live bytes。

该测试证明 Runtime/runner/W1/W3/W4 可由 tiny-synth 配置驱动，并且 output projection 边界对拍正确；它**不是完整 6 层 tiny Transformer 全层 forward、采样和 logits 链路 E2E**。完整模型 E2E 仍需通用 tiny 模型权重/合成 GGUF 或通用 runner。

## 6. qwen4 模块拆分

### 6.1 拆分原则

- 只做等价搬迁和必要的 C++ 编译可见性修正，不改变 `engine/qwen4.hpp` 公共 API、C 插件入口、`main.cpp` flags、输出文本/ids 或既有顶层 stats 字段。
- `Qwen4Engine::Impl` 的共享声明、权重/状态结构和方法声明集中到 `qwen4_impl.hpp`；各 `.cpp` 按职责实现。
- 动态 `ModelConfig` 保持不变，不把 Qwen4 参数写死到拆分模块。
- `engine/build_engine.sh` 和 Clevis 插件构建脚本均 glob `engine/*.cpp`，新增模块自动纳入构建。
- 拆分后旧 `qwen4.cpp` 内容全部迁出，只保留公共 API 薄壳；链接成功证明不存在重复外部定义。

### 6.2 文件职责与行数

以下为最终 `wc -l` 实测：

| 文件 | 行数 | 职责 |
|---|---:|---|
| `engine/qwen4.cpp` | 34 | `Qwen4Engine` 构造/析构、`forward`/`reset`/MTP/seq/stats/预测设置等公共 API 转发薄壳 |
| `engine/qwen4_impl.hpp` | 592 | `Qwen4Engine::Impl` 声明；`LayerW/GdnW/QsaW/HcW/MoeW/MtpW`、`GdnState/QsaState/GdnDeviceState/QsaDeviceState`、`TargetSnapshot` 等共享结构与方法声明 |
| `engine/qwen4_math.hpp` | 17 | sigmoid/silu/softplus/rmsnorm/l2norm/rope/argmax 等数学工具声明 |
| `engine/qwen4_math.cpp` | 80 | 上述小工具实现 |
| `engine/qwen4_impl.cpp` | 56 | `Impl` 构造/析构 |
| `engine/qwen4_config.cpp` | 249 | `parse_config`、`bind_weights`、`bind_mtp`、动态参数解析、prediction 文件解析 |
| `engine/qwen4_gpu_runtime.cpp` | 119 | `init_gpu`、`device_tensor`、scratch、基础 matvec 包装、expert pointer 等 GPU runtime 适配 |
| `engine/qwen4_expert_cache.cpp` | 283 | ExpertCache 初始化、W4 chain 配置、slot device 映射、事件等待、预取/驱逐、expert GEMV 分派、外部预测 |
| `engine/qwen4_hc.cpp` | 150 | `hc_mix_w3` / `hc_mix` / `hc_combine_w3` / `hc_combine` |
| `engine/qwen4_ple.cpp` | 172 | `compute_ple_emb` / `apply_ple_w3` / `apply_ple` |
| `engine/qwen4_gdn.cpp` | 225 | GDN device temps、host/device 同步、`gdn_forward_w3` / `gdn_forward` |
| `engine/qwen4_qsa.cpp` | 384 | QSA device temps、`qsa_forward_w2` / `qsa_forward`、indexer 接线、W4 COW hook、MTP blk.40 排除 |
| `engine/qwen4_moe.cpp` | 331 | `moe_route_w3`、shared expert、W4 routed expert、CPU fallback、`moe_forward`、MTP blk.40 排除 |
| `engine/qwen4_forward.cpp` | 110 | `reset_state`、embedding、逐层主前向、输出 head/logits、token 生成编排 |
| `engine/qwen4_mtp.cpp` | 277 | `snapshot_target` / `restore_target`、`mtp_run`、`mtp_seed_to`、`generate_greedy_mtp`、tentative commit/rollback |
| `engine/qwen4_stats.cpp` | 124 | `dump_i32` / `dump`、expert/QSA/gpu-chain JSON stats |
| `engine/tests/test_w5_engine_runtime.cpp` | 258 | tiny-synth Runtime/runner/W1/W3/W4/COW 测试 |
| `engine/tests/check_w5_stats.py` | 77 | 正常 W5 stats 与 MTP ids/COW 断言 |

所有 engine 拆分模块均低于 900 行硬上限；公共壳 `qwen4.cpp` 为 34 行，达到 200–400 行目标以下的薄壳要求。

### 6.3 等价搬迁证据

1. **公共头未改**：相对拆分前检查点 `34804ab`，`engine/qwen4.hpp` 的 `git diff` 为 0 行；公共 C 插件入口和 `main.cpp` flags 未改。
2. **构建通过**：拆分后 `bash engine/build_engine.sh` rc=0；最终 MTP COW/runtime stats/test 修改后 W5 runner 再次构建成功。
3. **对拍一致**：拆分后首次 Qwen4 16-token 运行即输出相同文本和 ids；最终全量回归中的正常运行与 MTP 运行再次通过 `check_w5_stats.py` / runner 内基线断言。
4. **关键计数一致**：拆分后正常运行 `compute_ops=10860`、`w1_matvec=3220`、`w2_attention=200`、`w3_gdn_steps=600`、`w4_expert_plans=800`、`w4_expert_launches=800`、`predictor_submits=800`，与拆分前功能检查点口径一致。
5. **插件构建通过**：Clevis 插件 glob 新 `engine/*.cpp` 后构建成功，说明所有拆分翻译单元均进入同一链接产物。
6. **旧单文件实现已清理**：`qwen4.cpp` 仅 include `qwen4_impl.hpp` 并转发公共方法；配置、权重、runtime、算子、forward、MTP、stats 不再集中在该文件。

## 7. 全量回归

回归链脚本：`build/w5-logs/run_all_regression.sh`；汇总：`build/w5-logs/regression_chain.log`。

| 顺序 | 套件 | 时间（2026-12-27） | rc | 关键结果 |
|---:|---|---|---:|---|
| 1 | memory | 23:21:17–23:21:24 | 0 | `test_vram_manager` 59 checks；`test_vram_residency` 55 checks |
| 2 | W4 CPU + `--gpu` | 23:21:24–23:23:41 | 0 | session 115、page 207、expert 95、predictor 60、VRAM integration 456；GPU expert smoke 141 checks |
| 3 | W1 | 23:23:41–23:25:02 | 0 | `W1 test runner: ALL GREEN` |
| 4 | W2 | 23:25:02–23:26:28 | 0 | indexer 全部通过；34 个 attention scenarios 通过；`W2 TESTS PASSED` |
| 5 | W3 | 23:26:28–23:28:08 | 0 | vec 76、GDN 72、MoE 38、PLE 70，共 256 checks，`failures=0` |
| 6 | W5 | 23:28:08–23:31:30；测试几何断言 spec 化后 23:40:27 重跑 | 0 | tiny-synth Runtime/runner/W1/W3/W4 测试通过；Qwen4 文本/ids 对拍通过；MTP ids 与 COW 断言通过；`W5_TESTS: ALL PASSED` |

W5 runner 退出瞬间的卫生采样曾为 `174,661,632 B`（脚本容差为基线 +256 MiB，rc=0）；等待 5 秒待驱动回收后复查：

```text
VRAM Total Used Memory (B): 88506368
No KFD PIDs currently running
OK: no W5 engine/test process
OK: :8080 not listening
```

最终代码后的插件重建日志为 `build/w5-logs/build_plugin_final.log`（23:43，rc=0）；插件构建只编译 `engine/*.cpp` 与插件入口，不编译测试文件。产物：

```text
plugins/shallow-infra-qwen4-core/build/clevis-plugin/libclevis_shallow_infra_qwen4_core.so
```

导出符号：

```text
T clevis_plugin_descriptor
T clevis_plugin_entry
```

`ctypes.CDLL(..., mode=os.RTLD_NOW | os.RTLD_GLOBAL)` 成功加载并解析两个入口。

## 8. 性能、限制与后续项

1. **host staging 仍是主要性能债务**。当前 `GpuChainRunner::matvec()` 逐次 H2D→W1→D2H，正常运行 `host_syncs=46,718`、H2D `8.90 GB`、D2H `1.52 GB`；MTP 运行 H2D `9.54 GB`、D2H `1.93 GB`。后续需要 activation residency、批量 staging、异步 copy/compute overlap 和减少 host sync。
2. **专家调度已打通但预取收益未证明**。正常运行 demand load `2932`、eviction `2292`、expert H2D `6.12 GB`；Predictor 有 submit/consume/publish 计数，但 `hits=0`、`compared=0`，尚不能宣称预测命中或预取加速。
3. **MTP draft 仍为 CPU 参考路径**。当前 GPU 链和 COW 事务覆盖 target verification；blk.40 私有 QSA/MoE 的 GPU draft 前向仍待实现。
4. **tiny-synth 尚不是完整模型 E2E**。当前覆盖模型无关 Runtime/runner、W1/W3/W4 和 output projection 边界；完整 6 层 Transformer forward/logits 仍需通用合成模型。
5. **旧顶层 `expert.enabled=false` / `qsa.queries=0` 是统计接线缺口**。新链证据在 `gpu_chain`、`runtime.expert_cache`、`runtime.page_cache`；后续应 additive 回填旧字段，保持 JSON 兼容。
6. **Clevis live host RPC 未验证**。目前证据为插件构建、仅两个 C 导出、NEEDED 库可解析和 `RTLD_NOW` dlopen；仍需在真实 Clevis host 验证 `info`、`hip_info`、`state`、`kv`、`step`、`generate`。
7. **ExpertHostSource 仍直接指向 GGUF mmap 原始字节**。独立 host canonical tier / HostBacking 尚未完成；当前已有按需 H2D、demand/prefetch、evict/reload 计数和设备池管理。
8. **不得把当前耗时解读为最终性能**。最终重跑正常 16-token 引擎总耗时 `10,585.6 ms`，MTP 口径 `total_ms=11,566.9`；这是正确性与集成验证运行，不是优化后的 token/s 基准。

## 9. 复现命令

```bash
cd /home/wpp/si-wt/w5
source /home/wpp/shallow-infra-p0/env.sh

# 引擎与插件
bash engine/build_engine.sh
bash plugins/shallow-infra-qwen4-core/build_clevis_plugin.sh

# 全量回归（脚本内部对 GPU 操作加 flock）
bash engine/tests/run_w1_tests.sh
bash engine/tests/run_w2_tests.sh
bash engine/tests/run_w3_tests.sh
bash engine/tests/run_w4_tests.sh --gpu
bash engine/tests/run_w5_tests.sh

# 仅跑 W5 tiny-synth，跳过 Qwen4 真机模型
SI_W5_SKIP_QWEN=1 bash engine/tests/run_w5_tests.sh
```

## 10. 提交边界

- 本次源码、测试、脚本、runtime 统计 additive 字段和本报告显式 `git add` 后提交到 `gpu/w5-engine-integration`，不 push。
- 仅提交本次有意变更的源码、测试、脚本和报告；临时脚本、`build/` 日志和其他构建产物不纳入提交，`build/w5-logs/` 仅作为本地验证证据保留。
- 不修改主仓 `/home/wpp/shallow-infra`，不修改 `/home/wpp/si-wt/w4` 等其他 worktree。

## 11. W6 终审 Blocker / Major 修复对照（2026-12-28 冻结）

本节关闭 W6_FINAL_AUDIT_20261227.md 的 3 个 Blocker 与 4 个 Major；证据均来自 `/home/wpp/si-wt/w5` 工作树和 `build/w5-logs/` 本地日志。`build/` 日志不提交。

### 11.1 逐条对照

| 项 | 修复与代码位置 | 验证证据 |
|---|---|---|
| **F-FINAL-01：插件未注入 runtime，插件路径不走新链** | `plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp:344-362` 创建 `EngineRuntime`，并在 `Qwen4Engine` 构造时传入 `use_gpu ? runtime_.get() : nullptr`，与 standalone `engine/main.cpp` 一致；`step_json()`/`generate_json()` 输出 `gpu_chain`，且在 runtime 存在时追加完整 `runtime` JSON（`clevis_plugin_entry.cpp:484-487,544-547`）。同时把 standalone 的专家量化类型扫描下沉为 `EngineRuntime::scanExpertQuantTypes()`（`engine/engine_runtime.hpp:83`、`engine/engine_runtime.cpp:225`），插件在构造 runtime 前调用，避免插件池几何按默认类型计算导致 `ExpertCache: lease pointer offset mismatch`。 | 新增 host-free harness `plugins/shallow-infra-qwen4-core/tests/plugin_path_harness.cpp:163-232`：`dlopen` 真实 `.so`，取 `clevis_plugin_entry`/`clevis_plugin_descriptor`，构造 ABI v6 零值 `HostApi`，经 `PluginApi.create()` 后发 RPC `step`（prompt=`The capital of France is`，`max_tokens=16`）。最终日志 `build/w5-logs/w6_freeze_runner7_console.log` 中 `PLUGIN_PATH_HARNESS_PASS ids=16 compute_ops=10860 w4_expert_plans=800 predictor_compared=6080 predictor_hits=3469 predictor_prefetch_loads=297 qsa_queries=200 cpu_matvec_calls=0`；插件 ids/text 与 standalone 基线一致。`nm -D --defined-only` 仅导出 `clevis_plugin_descriptor`、`clevis_plugin_entry`。**真实 Clevis host/RPC 仍未验证**：本机没有 live Clevis host，harness 只覆盖 ABI 入口、dlopen、插件 handler 与新链 stats。 |
| **F-FINAL-02：`poll_reap(nullptr)` 绕过 fence** | `engine/gpu_hip.cpp:148-152` 新增 `gpu_poll_reap_ready()`，从 `gpu_get_vram_manager()` 取 manager，并以 `gpu_event_ready(h, event)` 作为 `VramManager::poll_reap` 回调；分配失败重试（`gpu_hip.cpp:220-226`）和 `lease_info()` 失败路径（`gpu_hip.cpp:230-233`）均走该 fence-aware 回收。`gpu_destroy()` 先同步 compute/copy 双 stream，再释放本 handle leases、执行 fence-aware reap，最后 `vm->reap_all()`（`gpu_hip.cpp:154-170`）。 | `engine/tests/test_w5_engine_runtime.cpp:214-283` 的 `test_fence_aware_reap()` 填满 `WorkspaceActivations`/`UploadStaging`，用 `UINT64_MAX` 模拟未就绪 fence：未就绪 lease 不被 `gpu_poll_reap_ready()` 回收，`gpu_alloc()` 分配压力失败也不回收；真实 `gpu_compute_marker()` + sync 后 ready fence 可回收。`w6_freeze_runner7_console.log` 中该组 14 项 OK 全部通过。 |
| **F-FINAL-03：生产路径使用 `TestScratch` 兼容池** | `engine/engine_runtime.cpp:397-423` 将 `w5_compat_scratch` 的 purpose 改为正式 `mem::Purpose::WorkspaceActivations`（Arena），env 优先读 `SI_W5_COMPAT_WORKSPACE_MB`，旧 `SI_W5_COMPAT_SCRATCH_MB` 仅作 fallback。`engine/gpu_hip.cpp:239-254` 的 `gpu_alloc()` 依次尝试命名正式池 `w5_compat_scratch`、通用 `WorkspaceActivations` 池、`UploadStaging`，不再尝试 `TestScratch`。显式按名取池是必要修复：manager 的 `alloc(Purpose)` 取第一个同 purpose 池，否则会选中 128 MiB 的通用 `workspace_activations` 并遮蔽 6.08 GiB 兼容 arena，MTP 常量分配会失败。 | 生产 engine/plugin 顶层 grep `Purpose::TestScratch|TestScratch`（排除 `engine/tests`、`plugins/.../tests`）无命中；`TestScratch` 仅保留在 `memory/include/shallow_infra/memory/types.hpp:34` 的枚举、`memory/tests/test_vram_manager.cpp:180` 和测试专用 `engine/tests/gpu_test_vram_lane.cpp:24,58-60`。runner 静态 guard 位于 `engine/tests/run_w5_tests.sh`，防止生产代码回退。 |
| **Major 4：PredictorBridge 实际路由闭环** | `engine/predictor_bridge.cpp:321-342` 新增 `evaluateActualExperts(layer, actual, forecast*)`，`noteActualExperts()` 委托给它；`engine/qwen4_moe.cpp:122-138` 在 W4 路由后先捕获上一 token forecast，再用当前实际路由评估命中，最后 `submitHostProbs()` 提交当前 token probs，避免 sidecar 异步发布当前预测造成竞态。预测候选宽度为 `min(n_experts, top_k*2)`（`engine/engine_runtime.cpp:531-536`）。 | 正常 16-token 运行：`predictor.submitted/consumed/published=800`，`compared=6080`、`hits=3469`、`prefetch_loads=297`、`prefetch_hits=3260`（`build/w5-logs/qwen_gpu_stats.json`）。预测源仍是 CPU sidecar 上确定性的 router-probability top-K/top-2K 候选，不是学习型 one-token-ahead 模型；当前只证明反馈/预取闭环与计数正确。 |
| **Major 5：普通运行重复 CPU router** | `engine/qwen4_moe.cpp:189-196` 在 `runtime_ && chain && runtime_->experts()` 的 trunk MoE 层提前走 `moe_route_w3()` + `run_w4_routed_experts()` + `run_w3_shared_expert()` 并返回；CPU router/legacy expert 路径仅保留给无 runtime、MTP blk.40 等 fallback。 | 正常 16-token：`gpu_chain.cpu_matvec_calls=0`、`gpu_matvec_calls=3220`、`w4_expert_plans=800`、`w4_expert_launches=800`。MTP smoke 中 blk.40 仍走 CPU fallback，因此 MTP 统计 `cpu_matvec_calls=912`，这是显式 fallback 计数，不是普通 trunk 重复路由。 |
| **Major 6：旧 stats 字段回填** | `engine/qwen4_stats.cpp:61-116` 在 runtime 存在时输出顶层 `expert.enabled=true`、`backend="w4-expert-cache"`、slot/字节/调用、cumulative expert 与 predictor 字段；`engine/qwen4_stats.cpp:165-187` 汇总 QSA `idx_queries`、`idx_pools_total`、`idx_selected_cells_total`，并补充 `pools_available`、`dense_fast_queries`、`sparse_select_queries`、`indexer_mode`。`engine/qwen4_stats.cpp:40-43` 增加 `cpu_matvec_calls/gpu_matvec_calls`。 | 最终正常运行：`expert.enabled=true`、`backend=w4-expert-cache`、`slots_per_layer=16`、`total_slots=640`；`qsa.queries=200`、`pools_available=450`、`cells_selected=2100`、`dense_fast_queries=200`、`sparse_select_queries=0`。16-token 上下文小于 `indexer_top_k=2048`，GPU indexer 走 dense fast path，因此 `pools_scored=0` 是真实语义；`pools_available` 按确定性 block 几何累计。`engine/tests/check_w5_stats.py:35-52` 已断言这些字段。 |
| **Major 7：`gpu_legacy_compat.hpp` 隔离** | `engine/qwen4_impl.hpp` 不再 include 兼容头；旧 host-staging matvec/GEMV shim 移入 `engine/qwen4_legacy_matvec.cpp`，旧 `ExpertSlotManager`/copy event/prefetch 适配移入 `engine/qwen4_legacy_expert.cpp`。新链模块不再调用 `gpu_copy_async/gpu_free_weight/gpu_gemv`，旧 `gpu_free_weight` 调用替换为核心 `gpu_free`。 | `grep -RIn 'gpu_legacy_compat.hpp' engine` 仅命中 `engine/qwen4_legacy_matvec.cpp:8` 与 `engine/qwen4_legacy_expert.cpp:7`（另一处为注释）；排除两个 legacy TU 后，`qwen4_*.cpp/.hpp` 中无 `gpu_copy_async|gpu_free_weight|gpu_gemv`。runner 静态 guard 同时检查该隔离。 |

### 11.2 回归结果

最终 W5 套件：`bash engine/tests/run_w5_tests.sh` 退出码 **0**，日志 `build/w5-logs/w6_freeze_runner7_console.log`，末尾为 `W5_TESTS: ALL PASSED`。

- tiny-synth：W1 F32 matmul、W3 RMSNorm、`GpuChainRunner` logits、W4 PageManager COW/session tentative rollback/commit、F-FINAL-02 fence 回收全部 OK。
- Qwen4 16-token：文本与 ids 均匹配 `/home/wpp/si-wt/baseline/cpu_base16.out`；基线文本为 ` Paris. The capital of France is not London. Therefore, the capital of France`，ids 为 `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`。
- 插件 host-free harness：通过，证据见上表。
- MTP D=1 smoke：`rounds=10 proposed=10 accepted=7 acceptance_rate=0.70`，ids 与基线一致；`page_cache={cow_pages:100,tentative_begins:100,tentative_rollbacks:30}`。
- 卫生：post-run VRAM `88,506,368 B`（与基线相同，容差 +256 MiB）；`No KFD PIDs`；无本 worktree 残留 `shallow-infra-engine`/`test_w5_engine_runtime`；`:8080` 未监听；未启动 llama-server。

补充回归：

- `bash memory/tests/run_tests.sh`：rc=0，`test_vram_manager: OK (59 checks)`、`test_vram_residency: OK (55 checks)`，日志 `build/w5-logs/memory_tests_w6_freeze.log`。
- `bash engine/tests/run_w4_tests.sh --gpu`：rc=0，`W4_TESTS: ALL PASSED`，日志 `build/w5-logs/w4_gpu_freeze2_console.log`。CPU 计数：session 115、page manager 207、expert cache 95、predictor bridge 60、VRAM W4 integration 456；GPU smoke 通过后 expert cache 141 checks，VRAM 回 `88,506,368 B`。
- 冻结窗口未重跑独立 `run_w1/w2/w3_tests.sh`；其关键 W1 matmul、W3 RMSNorm、W4 page/COW 路径已由 W5 runtime 套件覆盖，且 W4 全量套件通过。

回归中发现一次调度语义回退：曾把 prefetch 阶段整体移到 demand 之前，虽然能改变计数归类，但在 slot 紧张时会让 prefetch 先占满槽位，破坏 W4 严格保护与 demand 优先级，导致 `test_expert_cache` 8 项失败。已恢复为 **demand 优先、prefetch 随后**（`engine/expert_cache.cpp:181-214`），保留 Predictor 反馈闭环与非零 prefetch 计数；W4 95/141 checks 与 W5 全套随后均通过。

### 11.3 仍存在的非阻塞限制

1. `GpuChainRunner::matvec()` 仍逐次 H2D→W1→D2H，`host_staging_bytes=95,242,240`、`host_syncs` 与 H2D/D2H 流量仍高；本轮只关闭正确性/接入问题，不做性能优化。
2. 正常 16-token 引擎耗时约 `9,181.9 ms`（`573.9 ms/token`，含加载后统计口径），MTP total 约 `14,897.2 ms`；这是正确性/集成验证耗时，不能作为吞吐或延迟基准。
3. tiny-synth 是模型无关的组件级 E2E，不是完整 6 层 Transformer 语义 E2E；完整模型正确性以 Qwen4 16-token 基线和 MTP smoke 为准。
4. 插件只完成 host-free ABI/dlopen harness；真实 Clevis host、RPC 序列化、host 生命周期与 UI/token 流仍未验证。
5. `ExpertHostSource` 仍直接指向 GGUF mmap 原始字节，独立 host canonical tier / HostBacking 尚未完成。
6. MTP draft `mtp_run()` 的 blk.40 QSA/MoE 仍保留 CPU fallback；普通 trunk 已走 W3/W4 GPU 链，MTP 统计中的 `cpu_matvec_calls=912` 来自该 fallback。
7. 本轮未改 `docs/STATE.md`、`README.md`、`GPU_VRAM_MANAGER §7`；漂移由 Organizer 合并后统一更新。
