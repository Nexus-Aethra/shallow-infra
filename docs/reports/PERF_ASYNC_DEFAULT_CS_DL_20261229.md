# 性能优化报告：D-039 默认 async demand 与 compute_stream 本流 D2H（2026-12-29）

## 1. 改动
- `EngineRuntime` 组合根默认开启 trunk `async_demand_loads`（异步 demand H2D：host 不 `eventSync`，compute stream 通过 `waitForCompute` 等 H2D 事件），`SI_W5_EXPERT_ASYNC_DEMAND=0` 显式回退；`ExpertCacheConfig` 结构默认 false 保持单测原契约。
- `downloadSync` 默认直接在 `compute_stream` 本流做 D2H + marker `eventSync`（去掉 compute→copy 跨流 `hipStreamWaitEvent` 交接），`SI_W5_LEGACY_DL_COPY_STREAM=1` 可回退旧 copy_stream 路径。

## 2. 默认 vs 默认实测（wpp flock 同锁 3 轮交替，双方不设相关 env）
| 模式 | main `16c7551` 默认中位 | D-039 默认中位 | 加速比 | host_syncs（main → D-039） | ids/text |
|---|---:|---:|---:|---|---|
| 48 generated tokens | 63.80 ms/token | **60.27 ms/token** | **1.06×** | 13206 → 2634 | 逐字一致 |
| 16 generated tokens | 94.80 ms/token | **90.86 ms/token** | **1.04×** | 7205 → 1322 | 逐字一致 |

- D-039 48-token 样本 `[60.4, 60.3, 59.5]`（方差很小）；main 默认样本 `[59.4, 65.9, 63.8]`。
- 回退对照组（`SI_W5_LEGACY_DL_COPY_STREAM=1` + `SI_W5_EXPERT_ASYNC_DEMAND=0`）：48-token 64.13ms、16-token 98.23ms，同样与 main ids/text 一致。
- 同二进制正交早期实验（48 generated）：`async + 本流 D2H` 曾测得中位 61.45ms（样本 `[66.7, 60.9, 61.4]`）。

## 3. 回归验证
- W4 CPU 单测 7 个测试二进制全 PASS（含 `async_demand_env_opt_out`）。
- MTP GPU 套件 12 组 strict 全 PASS（shadow cos=1.0、argmax 28/28、reset PASS、events_live 平坦），测试前后稳定 VRAM 精确均为 408,883,200B（GNOME 桌面基线，零泄漏）；脚本非零退出仅因写死无桌面 VRAM 基线。
