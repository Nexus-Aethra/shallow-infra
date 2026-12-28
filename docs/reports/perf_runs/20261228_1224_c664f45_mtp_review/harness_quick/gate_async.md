# 阶段 3 异步门（true-async GPU fusion，ASYNC_DEFAULTS）

**总体结论: FAIL**

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| P0 宿主阻塞模式（demand/evict 内 eventSync+poll） | 3 处 active: ASYNC-001 engine/expert_slot_pool.cpp:311; ASYNC-002 engine/expert_cache.cpp:116; ASYNC-001 engine/expert_cache.cpp:144 | ASYNC-001/002 清零；allowlist 必须写明理由/owner/过期 | **FAIL** | git c664f45ced153479670c1d02c2bcd6b8edca9033, untracked=67；完整证据见 async_static.md |
| P1 逐层同步/host-probs 边界清单 | 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync） | decode 热路径上的逐层 D2H/compute sync 必须由 runtime boundary 对账清零或入 allowlist | **WARN** | 静态清单不等于运行时阻塞；需与 host_sync_breakdown 对账 |
| P2 expert 子系统其余 eventSync/poll 清单 | 8 处 active（engine/expert_slot_pool.cpp:96; engine/expert_slot_pool.cpp:332; engine/expert_slot_pool.cpp:338; engine/expert_slot_pool.cpp:373; engine/expert_slot_pool.cpp:407; engine/expert_slot_pool.cpp:468） | 逐一确认是否在 decode 热路径；prefill/容量增长路径可 allowlist | **WARN** |  |
| decode host_syncs/token（分口径缺失，UNKNOWN） | 粗上界 2839.3/token（total 42589/decode_n=15，含 prefill） | 需 async.host_syncs_decode + host_sync_breakdown；粗上界含 prefill，不能据此判达标 | **WARN** | 旧 a7c2 基线只有全口径计数器；WARN 表示证据不足，不得判 PASS |
| host_syncs 总量 / 每 forward（连续性对照） | 42589 / 2129.4 | 与旧门口径一致，仅作趋势对照 | **PASS** | 旧 w6 门阈值冻结，由 gate_old_w6 独立判定 |
| demand_miss_wait 埋点 | 未上报 async.demand_miss.* | 需 count/wait_ms_total/wait_ms_max/steady_state_*/async_loads/blocking_loads | **WARN** | 静态 ASYNC-001 仍会对 demand 内 eventSync+poll 判 P0 |
| eviction host drain 埋点 | 未上报 async.eviction.* | 需 host_drained_count/async_marker_count/host_drain_wait_ms | **WARN** | 静态 ASYNC-002 覆盖 evictSlot lambda 内 eventSync+poll |
| H2D bytes/token（粗上界（total/decode_n，含 prefill）） | 641.71 MiB/token vs ref 641.71（粗上界，+0.0%） | 同口径对比，超 +15% WARN（预取策略可改变流量） | **PASS** |  |
| prefetch yield/hits/loads/dropped | yield=0.2341, hits=472, loads=2016, dropped=0 | yield 需显著高于 a7c2 的 0.2341（预测器/调度改进）；dropped 需可解释 | **PASS** | yield=命中的有效预取/预取 load 数；dropped 为置信门丢弃，需报告原因 |
| events_live 斜率 | 无 cap_n* 序列且未上报 async.events_live_slope | 需 --capacity-gate 套件或候选埋点 | **WARN** |  |
| lease 无增长（容量门未运行） | 未跑 --capacity-gate | lease 泄漏由独立容量门覆盖；建议同套件补跑 | **WARN** |  |
| decode TPS 对 a7c2 before 基线回归 | 2.502 TPS vs ref 2.500（+0.1%） | 回落 >10% FAIL（不设绝对 TPS 地板） | **PASS** | 2.5 TPS 是假异步/宿主阻塞链产物，不是 MI50 上限；阶段3 目标是消除阻塞链后实测提升 |
| ids 精确对拍（跨轮 + expected） | runs=1, cross-rep=same, expected=match | 必须逐 token 完全一致（异步预取不得影响正确性） | **PASS** |  |
| text 精确对拍（stdout sha 跨轮 + 期望片段） | cross-rep=same; sha16=['264a18a0c0e4c3ef']; expected-text match | stdout 文本必须与基线逐字一致；异步只允许改变时序 | **PASS** |  |
| 物理 VRAM 峰值 (1Hz rocm-smi) | 11.347 GiB | ≤ 14 GiB | **PASS** | samples=18 |
| 套件后 VRAM 回到基线 (before→after) | delta=0 B (0.0 MiB) | \|delta\|≤256 MiB；历史空闲基线 88,506,368 B±驱动底噪 | **PASS** |  |
| 预测器形态 | 未上报 async.predictor.kind | 需上报 kind/params/probs_d2h_per_token；静态 ASYNC-004 同步检查 | **WARN** |  |

WARN: P1 逐层同步/host-probs 边界清单: 52 处 active（ASYNC-003 engine/qwen4_moe.cpp:20 moe_h2d_sync; ASYNC-003 engine/qwen4_moe.cpp:30 moe_compute_sync; ASYNC-003 engine/qwen4_moe.cpp:35 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:36 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:38 router_d2h; ASYNC-003 engine/qwen4_moe.cpp:64 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:65 shared_expert_boundary; ASYNC-003 engine/qwen4_moe.cpp:79 moe_compute_sync）

WARN: P2 expert 子系统其余 eventSync/poll 清单: 8 处 active（engine/expert_slot_pool.cpp:96; engine/expert_slot_pool.cpp:332; engine/expert_slot_pool.cpp:338; engine/expert_slot_pool.cpp:373; engine/expert_slot_pool.cpp:407; engine/expert_slot_pool.cpp:468）

WARN: decode host_syncs/token（分口径缺失，UNKNOWN）: 粗上界 2839.3/token（total 42589/decode_n=15，含 prefill）

WARN: demand_miss_wait 埋点: 未上报 async.demand_miss.*

WARN: eviction host drain 埋点: 未上报 async.eviction.*

WARN: events_live 斜率: 无 cap_n* 序列且未上报 async.events_live_slope

WARN: lease 无增长（容量门未运行）: 未跑 --capacity-gate

WARN: 预测器形态: 未上报 async.predictor.kind
