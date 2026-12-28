# W7-01 统一异步同步管线实现设计评审

- 分支：`gpu/sync-pipeline`（worktree `/home/wpp/si-wt/sync-pipeline`），基点 `a7c2f36`
- 首提交：`0a41422`（rebase `perf-act@7fd7a32`，已解 4 处冲突，保留 W7-02/03/04/08 语义）
- 日期：2026-12-28；硬件 MI50 16GB gfx906；基线 VRAM 88,506,368 B
- 状态：评审稿；P1 先行落地，P2/P3 见 §9（含 B 线阻塞与协调项）

## 1. 当前每-token 同步点清单与实测计数

rebase 后 W5 16-token（5 prefill + 15 decode，共 20 forward）普通运行 `build/w5-logs/qwen_gpu_stats.json`：

| 指标 | 值 | 口径 |
|---|---|---|
| `runtime.gpu.host_syncs` | 12,229（611.5/fwd） | compute/event/copy 阻塞同步调用总数 |
| `gpu_chain.host_boundaries` | 5,660（283/fwd） | `GpuChainRunner::downloadSync` 批边界（每次内部 1 个 event_sync） |
| `runtime.gpu.events_live` | 323（stats 时点） | live event 注册表大小；W9 cleanup 后恒定 140 |
| `gpu_chain.cpu_matvec_calls` | **0** | W7-05 守卫保持；gpu_matvec=6260 |
| H2D / D2H | 10.011 GB / 1.464 GB | copy_ops 33,060 |
| W4 demand hit/load、evict | 4911/1489、11 | 与 W9 基线完全一致（语义未回归） |
| prefetch load/hit、slot_map/assign upload | 2016/472、800/800 | 与 W9 一致 |

静态同步点（每 MoE 层，40 层；QSA 10 / GDN 30；PLE 仅 1 层）：

1. `hc_mix(attn)` `qwen4_hc.cpp:51` downloadSync（mixed+inject）。
2. 注意力/线性链投影出口：GDN `qwen4_gdn.cpp:124`、QSA `qwen4_qsa.cpp:279`（含 W7-09 indexer stats 回读，已折叠进同一批，不新增 sync）。
3. `hc_combine(attn)` `qwen4_hc.cpp:115`。
4. `hc_mix(ffn)` `qwen4_hc.cpp:51`。
5. MoE router `moe_route_w3` `qwen4_moe.cpp:32`（probs/ids/weights 一次批下载）。
6. slot_map 上传等待 `qwen4_moe.cpp:135` `gpu_event_sync(map_event)`（**A 可改**）。
7. assignment 上传等待 `qwen4_moe.cpp:138` `gpu_event_sync(assign_event)`（**A 可改**）。
8. 共享专家出口 `run_w3_shared_expert` `qwen4_moe.cpp:69`。
9. `hc_combine(ffn)` `qwen4_hc.cpp:115`；PLE `qwen4_ple.cpp:94`（仅 ple_layer）。
10. QSA err 清零 `gpu_h2d_sync`（`qwen4_qsa.cpp:34`，10 层/轮）；final lm_head `matvec()` 为 h2d_sync+d2h_sync 两次（`gpu_runner.cpp:248-262`）。

对账：5660 边界 + 约 1600 次 map/assign 显式 sync（80/fwd×20）+ B 线 demand miss 同步加载（1489 demand × 3 矩阵 eventSync，约 4467，集中在 prefill/首次 miss）+ QSA err/init/lm_head/copy 同步 ≈ 12,229。**最大两类：A 链内 283 边界/fwd；B demand 阻塞加载（约 223/fwd 均值，decode 稳态显著更低）。**

## 2. 目标 stream/event/fence 架构

- **compute stream**（已有 `compute_stream`，non-blocking）：整 token 激活链——HC norm/mix/combine、QSA/GDN/PLE 投影与核、MoE router/grouped/shared、lm_head——全部按 stream 序背靠背入队，层内不 host sync。
- **copy/prefetch stream**（已有 `copy_stream`）：专家 H2D（prefetch/demand）、assignment/slot_map 的 H2D/D2D、异步 D2H ring（logits、router probs、stats、GDN/QSA mirror）。
- **跨流依赖只用 event wait**：copy→compute 用 `gpu_event_wait_compute`（专家槽/assignment/激活 H2D 完成）；compute→copy 用 `gpu_event_wait_copy(compute_marker)`（D2H 前序核完成、copy 流复用缓冲前的 fence）。禁止每层 `hipStreamSynchronize`/`gpu_event_sync` 阻塞。
- 新增 `engine/gpu_sync_pipeline.{hpp,cpp}`（model-agnostic，不依赖 qwen4）：持有两流句柄、event 池、`marker/waitCompute/waitCopy`、`TokenFence`（generation + 双缓冲 D2H ring）、同步原因分类计数、`beginToken/endToken` 边界收口、`drain()` 析构保护；所有失败 fail-closed（返回 false/抛错，禁止跳过等待）。
- 开关：`SI_W7_SYNC=1`（默认开）走新依赖图；`=0` 回退到 rebase 首提交的逐边界同步路径，便于灰度与回退。

## 3. 设备常驻激活链（P2，消除 283 边界/fwd 的主体）

新增 `DeviceActivation` 上下文，在整个 forward 内携带设备槽：`res[hc*H]`、`mixed[hc*H]`、`inject[hc]`、`block[H]`，由 `GpuChainRunner::resident` 分配（grow-only，不逐次 alloc）。`hc_mix/hc_combine/gdn/qsa/moe/ple` 增加 `_dev` 变体，设备指针在 `hc_mix→attn/gdn/qsa→hc_combine→hc_mix→moe→hc_combine` 间传递，不再逐层 D2H 激活再 H2D 回灌；宿主 `std::vector` 仅在 token 边界（logits/argmax）与 `dump_enabled` 调试时物化（dump 路径强制 fence，行为不变）。

- GDN `ssm/conv_hist`、QSA `k_cache/v_cache` 宿主 mirror、err_code、indexer stats 改为 copy 流异步 D2H ring，在 `endToken` 统一回收；MTP rollback / session save 前对相应 ring 做一次 fence 再回灌（`sync_gdn_device_from_host` 语义保留）。
- 数值不变：纯搬运/调度重构，核与权重路径不变；16-token greedy ids/text 为硬门禁。

## 4. MoE router / top-k / grouping / slot-map 设备侧方案

- router softmax/top-k 已在设备（`gpu_moe_router`）。P1 先把 assignment 数据面切到 B 已提供的 `ExpertCache::setAssignmentsDevice`（D2D，`expert_slot_pool.cpp:514`）：router 输出的 ids/weights 常驻设备，copy 流先 `wait_copy(router_marker)` 再 D2D 到 `tok_exp_dev/tok_w_dev`，compute 流 `wait_compute(assign_event)` 后 launch；删除 `qwen4_moe.cpp:135/138` 两个 host sync。
- slot_map 复用 B 已实现的**每层双缓冲** `map_dev[2]/map_active/map_event[2]` 与 `flushSlotMapAsync`（`expert_slot_pool.cpp:402`）；A 不重复实现。`buildMoeArgs` 取 `slotMapDevice`。
- **generation/fence**：pipeline 为每层维护 `last_consumer_event[layer]`（grouped kernel 之后的 compute marker）。复用任一 map/assignment 缓冲前，copy 流必须 `wait_copy(last_consumer_event)`；双缓冲切换序号 = generation，`slot_map_uploads` 与 generation 一同上报。token 边界 drain 后，单缓冲 assignment 可在下一 token 安全复用（与 W9-04 容量增长前置条件一致）。
- **必须协调的 B 线阻塞（不擅自改 B）**：`ExpertCache::planLayer` 是主机规划，消费宿主 top-k ids 并在 `issueExpertLoad(demand=true)` 内对 3 个矩阵 event 同步（`expert_slot_pool.cpp:308-322`）。因此在 B 提供设备规划前，A 每层仍需一次极小的 router ids D2H（`moe_route_ids`，供 planLayer/predictor），且 demand miss 的阻塞同步位于 B 内。**“普通 decode ≤1 host sync/token” 的 MoE 部分无法仅靠 A 达成**，需 B 最小增量之一：
  1. `planLayerDevice(layer, experts_dev, n, predicted_dev, ...)`：设备 top-k → 设备 slot_map/分组 + 异步 demand 提交，compute 流 event wait 兜底；或
  2. 至少把 demand 加载改为异步 + `waitForCompute` 已有的非阻塞 `eventWaitCompute` 路径（去掉 `issueExpertLoad` 内 `eventSync`），并把 ids D2H 提前/与规划流水重叠。
  该增量落 B 文件，仅在 Main 协调后进行；A 先以原因分类计数把 `moe_route_ids` 与 `demand_miss` 同步单独可见。

## 5. token 边界统一收口与双缓冲 D2H ring

- `beginToken(kind)`：kind ∈ prefill/decode/mtp_verify/first_miss；复位本 token 分类计数与 ring 写代。
- `endToken()`：在 lm_head 之后记录 compute marker，copy 流 D2H logits 与本 token 延迟 telemetry；**唯一一次** `gpu_event_sync`（边界 fence），随后回收 ring 旧代、释放本 token 临时 event 到池。采样/argmax 在 fence 后进行（main.cpp 采样循环不变）。
- D2H ring 双缓冲 + generation：写代 `g`，读代 `g-1`；复用写代前 `wait_copy(consumer_event)`；每代一个 fence event，杜绝覆盖在途 D2H。prefill/MTP/首次 miss 的额外同步单独计数，不并入 decode ≤1 口径。

## 6. event pool 复用与 fail-closed

- `gpu_hip.cpp` 内新增进程级 event 池：`gpu_event_create` 预分配（默认 64，可 `SI_EVENT_POOL` 调），`record_event_on` 优先取空闲句柄并重新 record，不足再增长（高水位记录）。
- `gpu_event_release` 维持 `events` live-map 与 `events_live=map.size()` 语义不变（W7-03 断言不回归）；从 map 删除后，仅当 `event_query==ready(1)` 才回池，否则销毁（避免复用未完成 event 的流等待竞争）。池复用/创建/销毁计数入 `GpuBackendStats`。
- 任何 `event_wait_*`/`record`/`copy` 失败：返回 false，调用方按 W7-08 fail-closed 抛错或回退到同一 event 的 host sync（sync 也失败则 throw），**禁止静默继续 launch**。`gpu_free`/池释放/析构前 `copy_sync+compute_sync` drain，再 destroy 池内 event。

## 7. Predictor 异步反馈（不改 predictor_bridge.*）

- 保持 W7-04 发布顺序：`latestLayer` → `evaluateActualExperts` → `submitHostProbs`（`qwen4_moe.cpp` 现有顺序与析构语义不动）。
- P1 不改变反馈时序；probs 随 router ids 同一批 D2H（不增加 sync 次数）。P3 在 B 设备规划落地后，将 probs 走 §5 D2H ring，`endToken` fence 后在宿主侧提交（`submitAsync` 已有），热路径零阻塞；若需 bridge 新增“按 generation 批量提交/丢弃过期代”接口，先在本文件标注并由 Main 协调，不直接改 B 文件。

## 8. 必须保留的 host 可见同步边界

1. token 边界 logits D2H + argmax（普通 decode 目标唯一 1 次）。
2. 真实 demand-miss 专家槽 H2D 完成前的 compute 依赖（当前为 B 内 sync，P3 改 event wait；语义不得丢）。
3. GDN/QSA 循环状态、QSA KV mirror 在 MTP rollback / session 保存前的一致性 fence。
4. 设备 err_code 回读与 fail-closed 检查（可延迟到边界，但必须在返回/采样前完成）。
5. 析构/`gpu_free`/VRAM 池释放前的全流 drain。
6. prefill 大 batch、MTP verify、首次 miss/容量增长（`ensureAssignmentCapacity` 一次性边界）单独计数，不套用 decode ≤1。

## 9. 分步落地、验收指标与风险回退

| 阶段 | 内容（ownership） | 验收 | 回退 |
|---|---|---|---|
| P0 | perf-act rebase `0a41422`（已完成） | helper+engine 构建、W1–W5 全过、ids/text 一致、cpu_matvec=0 | `git reset --hard a7c2f36`（分支未 push） |
| P1 | event 池+分类计数+`gpu_sync_pipeline`+MoE map/assign 异步 wait+token fence+新测试（A 文件） | W1–W5 绿；ids/text 不回归；map/assign 1600 次/20fwd 级 host sync 消除；`events_live` 不随 forward 线性增长（池复用断言）；VRAM 回 88,506,368 B、无残留、:8080 空闲 | `SI_W7_SYNC=0` 走旧路径；必要时 revert 实现提交 |
| P2 | `DeviceActivation` 设备常驻激活链 + 异步 mirror/stats ring（A：hc/gdn/qsa/ple/forward/impl） | 层内 host sync=0（A 链 `chain_boundary` 分类为 0）；decode 边界 ≤1（不含 B demand/plan）；ids 与 MTP 一致；host_boundaries 5660→接近 0 | 开关切回逐边界；分文件提交，可单独 revert |
| P3 | 设备侧 MoE 规划/异步 demand + predictor ring（**需 B 最小增量**，Main 协调） | 普通 decode 全口径 ≤1 host sync/token；demand miss 仅首次/驱逐单独计数；3-run 中位性能对比 | B 增量独立分支，A 保留旧规划路径 |

测试：新增 `engine/tests/test_w7_sync_pipeline.cpp`（池复用、fence 序、双缓冲 generation、坏 event fail-closed、分类计数）并由 `run_w7_sync_pipeline.sh` 在 `flock` 下运行；`check_w5_stats.py` **追加**兼容断言（新字段存在、`cpu_matvec_calls==0`、events 池 live 有界、host_syncs/token 可算），不修改/删除既有断言。性能用同口径 audit 脚本 3-run 中位（399.3ms/2.504 TPS 为 W9 基线），另报 host_syncs/token、events_live 斜率、H2D/D2H 字节。

## 10. ownership 与协调

- A 仅改：`gpu_runner.{hpp,cpp}`、`gpu_hip.cpp`、`gpu.hpp`（统计结构）、`qwen4_{qsa,gdn,hc,ple,forward,impl,moe,stats}.{cpp,hpp}`、新增 `gpu_sync_pipeline.*`、`engine/tests/*`。
- 不改：`expert_cache.*`、`expert_slot_pool.cpp`、`predictor_bridge.*`、`qwen4_expert_cache.cpp`、`vram_plan_builder.cpp`、`engine_runtime.cpp` 预算段。P3 所需 B API 增量仅在 Main 批准后以最小 diff 提交并在报告标注冲突点。
- 动态 ModelConfig：不写死 blk.40 / i%4 / 分片名 / 41 / 256 / 138 / 11000 等；单文件软 600–800、硬 900 行；不新增 Clevis 插件；不读取/提及 `docs/SSH.md`。
