# 专家 Host 源页锁定（hipHostRegister）性能报告（D-034）

日期：2026-12-29  
分支：`perf/expert-host-register`（基于 main `94f0525`）  
硬件/环境：MI50 gfx906 16GB、ROCm 6.3.3、60GB RAM、Qwen4-35B-A3B UD-Q4_K_XL GGUF mmap

## 1. 问题定位

PR #30（3-worker H2D batch）合并后，逐阶段插桩（20 forward / 800 MoE 层）显示：

- `routeDL`（router `downloadSync`）≈ 463ms / 20 forward；
- `plan`（`planLayer`）≈ 995ms / 20 forward，其中 `issueExpertLoad` 内部：
  - `batch`（主线程等 worker 提交完成 `batch.cv`）≈ **1175.6 ms**；
  - `eventSync` ≈ **34.0 ms**。

即 pageable 源页导致的**驱动内阻塞拷贝提交**才是真正的串行大头，worker 并行并没有减少 host staging 总字节/页固定成本。多 worker 内 pinned ring 中转实验（多一次 memcpy + guard event）实测 121 vs 112ms（慢 ~9ms），已放弃。

## 2. 方案与改动

在 `ExpertCache::setHostSource` 对每层 `gate/up/down` 三段 host 专家数组按 4096 页取外包区间执行 `hipHostRegister(..., hipHostRegisterDefault)` 一次固定，使后续所有 demand/prefetch `hipMemcpyAsync` 直接从固定物理页 DMA：

- 新增 gfx906 C ABI `si_hip_gfx906_mem_host_register` / `_unregister`（`hipErrorHostMemoryAlreadyRegistered` 视为成功以兼容相邻张量共享页）；
- `gpu.hpp/.cpp` 包装与 `ICopyBackend::hostRegister`/`hostUnregister` 接口（mock 默认 no-op，`GpuCopyBackend` 实装）；
- `ExpertCacheConfig::pin_host_sources = true` 默认开启，`SI_W5_EXPERT_PIN_HOST=0` 或 config 字段可关闭；
- 失败安全回退：注册失败不报错，仅该矩阵继续走 pageable；重入清理旧范围；析构在所有 GPU 流与 slot 事件同步后解注册；
- 专家常驻语义完全不变（不引入专家缺失或补救概念）。

## 3. 压测与实测数据

### 3.1 微基准（真实 GGUF mmap 1GB）

| 项目 | 数值 |
| --- | --- |
| `hipHostRegister` 1GB 耗时 | 141.2 ms（rc=0） |
| 注册后 150 切片 host 调用总耗时（1 线程，张量基址非页对齐 align_off=64） | 2.2 ms（~15µs/次） |
| 注册后 150 切片提交总耗时（3 worker） | 1.0 ms |
| 注册后 DMA 带宽 | 9.91–10.94 GB/s（pageable 约 3.5 GB/s） |

### 3.2 同锁交替 A/B（标准 `plugin_path_harness_main16`，16 generated tokens = 20 forward）

同一 `flock` 内交替运行 4 轮取中位数（本轮机器后台有 tModLoader 与桌面负载，load ~5–8，main 绝对值较安静时段偏高，交替对照消除该偏差）：

| 配置 | 中位 ms/generated-token | 4 轮 ms/tok | 中位 elapsed ms | host_syncs | ids/text == main |
| --- | --- | --- | --- | --- | --- |
| main `94f0525` | 174.93 | 150.59 / 172.45 / 177.42 / 180.76 | 2798.9 | 7205 | 基准 |
| 本分支 `SI_W5_EXPERT_PIN_HOST=0` | 173.74 | 175.43 / 184.53 / 169.95 / 172.04 | 2779.8 | 7205 | True |
| **本分支默认（pin_host=1）** | **93.42** | 88.05 / 92.68 / 94.81 / 94.15 | **1494.6** | 7205 | True |
| **本分支 pin + `ASYNC_DEMAND=1`** | **90.76** | 93.07 / 90.06 / 90.88 / 90.65 | **1452.2** | **1322** | True |

默认配置相对 main 同轮基线 **提速 1.87×（-46.6% 耗时）**；pin=0 与 main 数值一致，证明提速完全来自页固定。

### 3.3 长生成与强制淘汰

- `MEAS_TOKENS=48` 单请求（`harness_1step`）：
  - pin + `ASYNC_DEMAND=1`：3090.04 / 3108.0 / 3131.1 ms → **64.38 / 64.75 / 65.23 ms/generated-token**（平均 ~15.4 tok/s），host_syncs=2634（52 forward 全程），ids 序列与同步路径一致。
  - pin + 同步 demand：3192.9 ms（66.52 ms/token）。
- 强制淘汰（`SI_W5_EXPERT_SLOTS=24`，pin 开启）：`evictions=1588`，90.91 ms/token，RC=0，ids/text 一致（PR #30 同测试 122.31ms）。

### 3.4 初始化开销、回归与清理

- 全模型注册：**120 段全部成功，共 21.39 GB，失败 0**；`setHostSource` 注册累计 **2914.1 ms**（约 2.9s 一次性启动开销）。
- `run_w4_tests.sh`：**ALL PASSED**（`test_expert_cache` OK 166 checks 含新增 `test_host_pin_ranges`，`test_w7_expert_sync` OK 802 checks）。
- 清理检查：harness RC=0；退出后 VRAM 精确回到运行前基线 **408,883,200 B**；`:8080` 未监听。
  （`run_w4_tests.sh --gpu` 的残留进程匹配 `pgrep -f` 匹配到了外层 bash 命令行字符串，已单独复核确认非引擎残留。）

## 4. 后续路线

页固定后剩余 ~64 ms/generated-token 拆解（52 forward 插桩，20 forward 窗口值）：

1. `routeDL` ≈ 0.567ms/层 ≈ **22.7ms/forward**：每层 router `downloadSync(probs, ids, weights)` 既等待前序 GPU kernel 执行又产生 40 次/forward 的 host 边界同步。
2. `issueExpertLoad` 提交开销：async demand 下无 host 等待，但 `issueExpertLoad` 仍累计约 **11ms/forward**（worker CV 派发、`computeMarker`/event 池创建等；事件池累计创建 19022 次 vs 复用 8210 次）。
3. `wait`（`flushSlotMapAsync` + `waitComputePreferred` + `waitForCompute`）≈ **10.7ms/forward**。

下一步两项 PR 方向：
- **PR-A（router 去同步 / 设备侧 slot_map）**：把 router top-8 ids/weights 保留在设备侧，直接映射到 slot_map 供 grouped MoE kernel 使用，取消每层 `downloadSync(probs/ids/weights)`（host 只需异步/token 边界获取预测所需信息），目标砍掉 `routeDL` 与 `wait` 中大量 host 边界。
- **PR-B（提交瘦身与 `async_demand_loads` 默认开启评估）**：页固定后 canonical `copy_stream` 直发已足够快，简化 worker 派发链路并复用事件句柄，压低 `issueExpertLoad` 的 ~150µs/次 host 开销。
