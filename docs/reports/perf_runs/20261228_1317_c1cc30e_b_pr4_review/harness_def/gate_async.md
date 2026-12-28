# 阶段 3 异步门（true-async GPU fusion，ASYNC_DEFAULTS）

**总体结论: FAIL**

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| P0 宿主阻塞模式（demand/evict 内 eventSync+poll） | 2 处 active: ASYNC-001 engine/expert_slot_pool.cpp:394; ASYNC-001 engine/expert_cache.cpp:232 | ASYNC-001/002 清零；allowlist 必须写明理由/owner/过期 | **FAIL** | git c1cc30e1d898928659a4baa68c853e8fcf6ffbcd, untracked=17；完整证据见 async_static.md |
| P1 逐层同步/host-probs 边界清单 | 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync） | decode 热路径上的逐层 D2H/compute sync 必须由 runtime boundary 对账清零或入 allowlist | **WARN** | 静态清单不等于运行时阻塞；需与 host_sync_breakdown 对账 |
| P2 其余宿主同步清单（expert 子系统 / MTP adapter teardown 等） | 14 处 active（ASYNC-007 engine/expert_slot_pool.cpp:132; ASYNC-007 engine/expert_slot_pool.cpp:145; ASYNC-007 engine/expert_slot_pool.cpp:422; ASYNC-007 engine/expert_slot_pool.cpp:463; ASYNC-007 engine/expert_slot_pool.cpp:493; ASYNC-007 engine/expert_slot_pool.cpp:520） | 逐一确认是否在 decode 热路径；prefill/容量增长/teardown 路径可 allowlist | **WARN** |  |
| decode 阻塞类 host_syncs/token（boundary 全口径） | 99.267（1489/15 tok；host-visible 合计 99.267/tok） | ≤ 1.0/token，且仅 logits 边界可宿主同步 | **FAIL** | blocking 明细: expert_demand_load=1489, expert_evict_slot_reuse=0, other=0, slotmap_assign_sync=0 |
| logits/sampling 边界 host_syncs/token | 0.000（0） | ≤ 1.0/token（每 token 一次采样边界） | **PASS** | breakdown 无 logits 键 |
| token 边界 broker 批量 poll/token（非阻塞 drain，软限） | 0.000（0） | ≤ 2.0/token（软限 WARN；不得在 demand/evict 内逐个 poll） | **PASS** | expert_broker_batch_poll=0 |
| host_syncs 总量 / 每 forward（连续性对照） | 42589 / 2129.4 | 与旧门口径一致，仅作趋势对照 | **PASS** | 旧 w6 门阈值冻结，由 gate_old_w6 独立判定 |
| 稳态 demand_miss 宿主等待次数（warmup 除外） | steady=531, total_miss=1489, blocking_loads=1489, async_loads=0 | steady_state_count=0（demand 不得 eventSync+poll） | **FAIL** | wait_ms_total=391.38, wait_ms_max=0.59281 |
| 稳态 demand_miss 等待 ms/token | 15.8049（steady_wait_ms=237.1/15 tok） | ≤ 1.0 ms/token | **FAIL** |  |
| demand miss/token（预测器质量目标，非阻塞） | 99.27/token（count=1489） | 设计目标 ≈ 10/token；超出说明预取/预测质量不足，应改进 21M MLP 与 prefetch 策略 | **WARN** | miss 只影响性能；正确性不依赖预测器，miss 走异步高优预取 |
| 阻塞式 demand load 计数（含 warmup） | 1489 | 稳态应为 0；warmup 可计但需单列 | **WARN** |  |
| eviction 宿主排空次数（eventSync+poll 复用槽位） | host_drained=0, async_marker=11, wait_ms=0 | host_drained_count=0；evict 走 compute marker + copy stream wait / EVICTING 延迟回收 | **PASS** |  |
| H2D bytes/token（decode 分口径） | 464.65 MiB/token vs ref 641.71（粗上界，-27.6%） | 同口径对比，超 +15% WARN（预取策略可改变流量） | **PASS** |  |
| prefetch yield/hits/loads/dropped | yield=0.2341, hits=472, loads=2016, dropped=0 | yield 需显著高于 a7c2 的 0.2341（预测器/调度改进）；dropped 需可解释 | **PASS** | yield=命中的有效预取/预取 load 数；dropped 为置信门丢弃，需报告原因 |
| events_live 斜率≈0（N sweep 复用容量门序列） | slope=+0.0000/tok, range=0, values=[140, 140, 140, 140, 140] | \|slope\|≤0.1, range≤2 | **PASS** |  |
| lease 无增长/无泄漏（复用容量门结论，不重复判定） | capacity_gate=PASS | 容量门硬顶/归还口径独立冻结 | **PASS** | 详见 gate_capacity.md；异步门不修改其阈值 |
| decode TPS 对 a7c2 before 基线回归 | 2.550 TPS vs ref 2.500（+2.0%） | 回落 >10% FAIL（不设绝对 TPS 地板） | **PASS** | 2.5 TPS 是假异步/宿主阻塞链产物，不是 MI50 上限；阶段3 目标是消除阻塞链后实测提升 |
| ids 精确对拍（跨轮 + expected） | runs=3, cross-rep=same, expected=match | 必须逐 token 完全一致（异步预取不得影响正确性） | **PASS** |  |
| text 精确对拍（stdout sha 跨轮 + 期望片段） | cross-rep=same; sha16=['264a18a0c0e4c3ef']; expected-text match | stdout 文本必须与基线逐字一致；异步只允许改变时序 | **PASS** |  |
| 物理 VRAM 峰值 (1Hz rocm-smi) | 11.347 GiB | ≤ 14 GiB | **PASS** | samples=16 |
| 套件后 VRAM 回到基线 (before→after) | delta=0 B (0.0 MiB) | \|delta\|≤256 MiB；历史空闲基线 88,506,368 B±驱动底噪 | **PASS** |  |
| 预测器形态（仍是 host probs TopKArgmax） | kind=TopKArgmaxPredictor, params=0, probs_d2h/tok=None | 需替换为 21M MLP sidecar/更强可验证模型并去逐层 submitHostProbs | **WARN** |  |

WARN: P1 逐层同步/host-probs 边界清单: 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync）

WARN: P2 其余宿主同步清单（expert 子系统 / MTP adapter teardown 等）: 14 处 active（ASYNC-007 engine/expert_slot_pool.cpp:132; ASYNC-007 engine/expert_slot_pool.cpp:145; ASYNC-007 engine/expert_slot_pool.cpp:422; ASYNC-007 engine/expert_slot_pool.cpp:463; ASYNC-007 engine/expert_slot_pool.cpp:493; ASYNC-007 engine/expert_slot_pool.cpp:520）

WARN: demand miss/token（预测器质量目标，非阻塞）: 99.27/token（count=1489）

WARN: 阻塞式 demand load 计数（含 warmup）: 1489

WARN: 预测器形态（仍是 host probs TopKArgmax）: kind=TopKArgmaxPredictor, params=0, probs_d2h/tok=None
