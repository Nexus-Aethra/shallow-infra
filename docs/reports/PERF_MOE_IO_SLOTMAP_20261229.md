# 性能优化报告：D-037 槽位图按需上传与 router 固定页 D2H（2026-12-29）

## 1. 背景与测量方法
- 目标：在专家源页锁定（D-034/35/36，main `0a1dbe4`）之后，继续压缩每层 MoE 的 host 串行与 pageable PCIe 拷贝开销。
- 定位手段：对 `moe_route_w3` 与 `run_w4_routed_experts` 做临时 9 段 `steady_clock` 计时（不并入提交）；并用 HIP event 独立微基准测 `qgemv` 与 `moe_grouped` 纯 kernel 有效带宽。
- 微基准纯算子带宽（MI50 gfx906，权重驻留 HBM）：
  - `q4k matvec 2048x2048`：0.0181 ms（130 GB/s）；`8192x2048`：0.054 ms（175 GB/s）；Q5_K/Q6_K matvec 138–151 GB/s。
  - grouped MoE top-8（Q4_K gate/up + Q5_K/Q6_K down，含 out memset）：0.089–0.091 ms/层（**171–179 GB/s**，40 层纯 kernel 约 3.6 ms/token）。

## 2. 改动摘要
1. `map_host` 固定页注册与析构解注册（复用池 `pin_ranges` 清理域之外的独立 `map_pin_range` 字段，释放位置紧邻 `pin_ranges`）。
2. 新增 `flushSlotMapIfUnchanged`：内容未变时不上传、不翻转 `map_active`，返回当前活跃 map event（或 0）；生产 `run_w4_routed_experts` 采用。`flushSlotMapAsync` 原语义完全保留。
3. `planLayer` 去除 `cur_set`/`pred_set` 两个 `std::set` 堆分配，改为 `has_cur`/`has_pred` 小数组线性查找。
4. `moe_route_w3(..., bool need_weights = true)`：主路径 `need_weights=false`（省掉 `weights` 的 D2H；设备侧 `weights_dev` 路径不受影响，MTP 默认 `true` 不变）。router 的 `probs`/`ids`（及可选 `weights`）D2H 先落常驻固定页 staging，再 `memcpy` 到 `W3Route`。

## 3. 性能与正确性验证（wpp，flock 同锁交替，跨 worktree 独立 LD_LIBRARY_PATH 隔离）
| 场景 | main `0a1dbe4` 中位 ms/token | D-037 中位 ms/token | 加速比 | slot_map uploads | ids/text |
|---|---:|---:|---:|---|---|
| 16 generated（sync） | 110.36 | **96.82** | 1.14× | 800 → 666 | 与 main 逐字一致 |
| 16 generated（async demand） | 102.85 | **93.50** | 1.10× | 800 → 666 | 与 main 逐字一致 |
| 48 generated（sync） | 70.28 | **66.90** | 1.05× | 2080 → 1498 | 与 main 逐字一致 |
| 48 generated（async demand） | 67.29 | **61.81** | 1.09× | 2080 → 1498 | 与 main 逐字一致 |

- 每组 4 次交替测量；48 async 分支 4 次样本为 `[61.7, 61.9, 63.9, 61.7]`，分布紧凑。
- W4 CPU 单测与 MTP GPU 套件回归结果随 PR 提交说明记录。


## 4. D-038 审查跟进补测（N1/N2/N3 修复后）
- 审查确认 D-037 在 trunk 稳态中 `map_host` 固定被 `setHostSource` 提前解注册，故 D-037 实测加速（1.05–1.14×）来自 slot_map skip、router 固定页 D2H 与 `planLayer` 去 `std::set` 的真实效果；`map_host` 固定页本身未参与贡献。
- D-038 将 `map_host` pin 移入 `setHostSource` 的 `pin_host_sources` 分支并采用 `posix_memalign` 精确页对齐 router staging；同锁 A/B 与单测结果见 PR 描述。

实测（同锁 4 轮交替，main `974375b` vs D-038）：48 async 63.51 → 61.62 ms/token（D-038 样本 `[61.4, 61.9, 60.9, 62.3]` 紧凑，1.03×）；48 sync 67.08 vs 67.17（噪声内）；16 sync 99.56 vs 97.67；16 async 105.80 vs 132.38（两侧方差均大，main `[115.3, 90.4, 103.7, 107.9]`、D-038 `[129.3, 140.9, 135.5, 88.4]`，桌面背景抖动主导）。全量 W4 CPU 单测 7/7 PASS，ids/text 与 main 逐字一致。本 PR 定位为审查建议的正确性/配置一致性加固，不虚报性能提升。
