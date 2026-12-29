# gfx906 routed MoE row-parallel 内核与 shared expert 融合（2026-12-29）

- 分支/工作树：`perf/moe-row-parallel` @ `/home/wpp/si-wt/moe-row`，基线 `cf2cea2`
- 硬件口径：MI50 16GB（gfx906，wave64），ROCm，本机 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`
- 约束：所有 GPU 运行经 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；不改专家架构语义（GPU 每层只读当前 token 常驻 top-8 槽，CPU 预测预取与计算重叠）。

## 1. 改动

1. **routed grouped MoE 改为 row-parallel**
   - 新增 `moe_grouped_gate_up_kernel`（每个 8-row 块＝8 个 wave64，wave 对应输出行；gate/up 两矩阵同 expert row 成对计算，最后写 SiLU(g)*u 到 scratch）。
   - `moe_grouped_down_kernel` 输出行并行，按 assignment 权重 `atomicAdd` 到 token out（先 memset out）。
   - `engine/gpu_hip.cpp` 的 `gpu_moe_grouped` 稳定路径始终分配/复用 `moe_scratch`，强制走 row-parallel；无 scratch 时保留旧 fused kernel fallback。
2. **lane-width 多行打包**
   - 新增 `gfx906_moe_grouped_helpers.h`：`quant_row_width_for()` 按量化类型与列数计算每行所需 lane 数（Q8_0 lanes/block=2，Q4_K/Q5_K/Q6_K lanes/block=8），`dot_quant_row_width<Kind>()` 宽度感知 quant dot，`warp_allreduce_sum_width()`。
   - down projection 在 `ff=512` 时 Q4/Q5 每行只有 8 个 block，原先仅 16/64 lanes 有效；现可 4 行/wave 并行（Q8_0 2 行/wave）。
   - `dot_quant_row_pair_q4k_lanes64()` 让 gate/up 同 expert row 共享每次 x float4 load。
   - 数值累计顺序与全宽路径一致；未使用 LDS tile/MFMA（gfx906 无矩阵核心）。
3. **dense shared expert 6 launch → 3 launch**
   - 新增 `gfx906_moe_shared_expert.cpp` + ABI：`shared_gate` 计算 shared weight；gate/up/SwiGLU 融合 kernel；down×shared_gate 直接累加到 out kernel（复用 lane-width 多行打包）。
   - `engine/gpu_moe_ops.cpp` 的 `gpu_moe_shared_expert_f32` 在 gate/up 类型一致时优先调用融合 ABI，失败/不支持类型回退旧 6-op 路径。
4. 其余调用方、参数布局、slot_map、lease 语义未改。

## 2. W1 正确性与微基准

`engine/tests/test_moe_grouped` 全绿（tiny/small/qwen/all-absent/负例；Q4_K `nt=16 active=93 skip=35 max_abs=1.221e-04 scale_rel=1.991e-07`，Q8_0 `nt=4 max_abs=1.221e-04 scale_rel=2.152e-07`，与优化前一致）。

`test_moe_grouped bench`（nt=16 top8 slots=16 H=2048 F=512，assigned-slot basis）：

| 版本 | Q4_K | Q8_0 |
|---|---:|---:|
| 旧 W1 | 3549.55 us（63.8 GB/s） | 2339.81 us（182.8 GB/s） |
| 仅 row-parallel | 1769.46 us（128.0 GB/s） | 1238.66 us（345.4 GB/s） |
| + lane-width + Q4_K pair | **777.02 us（291.5 GB/s）** | **1015.39 us（421.3 GB/s）** |

Q4_K 相对旧实现约 **4.57×**；Q8_0 约 **2.30×**。

## 3. 端到端 A/B（同源干净构建）

测试：`/tmp/plugin_path_harness_main16`，模型 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`，prompt `"The capital of France is"`，16 tokens。baseline worktree `/home/wpp/si-wt/moe-base` 为 detached `cf2cea2` 干净构建；优化 worktree 为干净重建后 model plugin。

| 指标 | baseline `cf2cea2` | 本改动 | 变化 |
|---|---:|---:|---:|
| ms/generated token | 457.362 | 291.671 / 292.627（中位 292.6） | **-36.0%（1.56×）** |
| elapsed_ms | 7317.78 | 4666.73 / 4682.03 | -36% |
| host_syncs | 5789 | 5789 | 不变 |
| runtime gpu.compute_ops | 11131 | 8731 | -2400（shared expert 6→3 launch ×800 层-token） |
| device_activation | true | true | 不变 |
| demand_hits/loads | 4911/1489 | 4911/1489 | 不变 |
| prefetch_hits/loads | 472/2016 | 472/2016 | 不变 |
| prediction_hits / evictions | 6675 / 11 | 6675 / 11 | 不变 |
| ids / text | 逐字一致 | 逐字一致 | PASS |

ids：`[11751,13,561,6511,314,9338,369,524,6924,13,14833,11,279,6511,314,9338]`；text：`" Paris. The capital of France is not London. Therefore, the capital of France"`。

## 4. 关键发现：端到端瓶颈已转移到 ExpertCache host 侧

`SI_MOE_TRACE=1` 临时插桩（源码已回退，输出保留 /tmp/moe_row_harness_trace.log）对 800 次 `run_w4_routed_experts` 累计：

`pred=5.6ms poll=1105.7ms plan=2647.6ms（其中含 evict/eventSync 等）assign=23.2ms mapw=37.9ms launch=19.8ms`，总计约 3.85s，与 moe_routed≈3801ms 吻合。

进一步归因：
- `ExpertCache::poll(layer)` 每层调一次全局 `broker_.poll()` → `VramManager::poll_transitions()` 全量遍历 `leases`（约 1.2 万 lease）：800 次 `global_poll_ns≈339ms`，单次约 0.42ms。
- `completeSlot()` 每个完成 prefetch slot 调一次 `broker_.poll()`（prefetch_loads=2016）；legacy `issueExpertLoad()` 每次 demand load 后也调一次（demand_loads=1489），估算合计数千次全扫 ≈1.8~2.0s。
- `planLayer` 还含 legacy demand `eventSync` 等待约 409ms（demand_miss.wait_ms_total，4467 次 blocking syncs）。
- 现有开关：`SI_W5_EXPERT_POLL_DEDUP=1`（`cfg_.poll_dedup_global`，默认关）可把全局 broker poll 折叠为每 forward 一次；`SI_W5_EXPERT_ASYNC_DEMAND=1`（PR #26 opt-in，默认关）可去 demand host wait。

结论：routed GPU kernel 已不再是主瓶颈（launch 累计仅约 20ms）；下一步独立 PR 优先做 **targeted lease completion / broker poll 去重 / 避免 completeSlot 每次全扫**，并评估把 `poll_dedup_global` 与 async-demand 在 dev_act 下默认化（需先验证 D-029 语义与 W4/W7 状态机）。

## 5. 未完成 / 后续

- fused shared expert 新 ABI 目前由端到端 ids/text 精确一致与 compute_ops 计数覆盖，尚无独立 W1 单元测试（`test_gpu_moe` 仅覆盖 F32 权重走 fallback 旧路径）；后续可补量化权重直测（Q4_K/Q5_K/Q6_K/Q8_0 组合）。
- shared 融合端到端单独收益约 3ms（host 侧 poll/plan 占主导），实际收益将在 poll 优化后放大。
- 设备侧 router ids/weights 不回 host + active 段表 + CPU 提前逐层预取（用户目标架构）仍未实现；当前 `moe_route_w3()` 仍每层 `downloadSync`，legacy demand 路径仍存在（demand_loads=1489、blocking syncs=4467），但这是 legacy 编排，不是“缺失/补救”架构目标。