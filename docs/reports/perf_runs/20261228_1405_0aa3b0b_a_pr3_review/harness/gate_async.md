# 阶段 3 异步门（true-async GPU fusion，ASYNC_DEFAULTS）

**总体结论: FAIL**

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| P0 宿主阻塞模式（demand/evict 内 eventSync+poll） | 3 处 active: ASYNC-001 engine/expert_slot_pool.cpp:311; ASYNC-002 engine/expert_cache.cpp:116; ASYNC-001 engine/expert_cache.cpp:144 | ASYNC-001/002 清零；allowlist 必须写明理由/owner/过期 | **FAIL** | git 0aa3b0b061778fb51883d55eec5f4eaa633088cb, untracked=17；完整证据见 async_static.md |
| P1 逐层同步/host-probs 边界清单 | 21 处 active（ASYNC-003 engine/qwen4_gdn.cpp:48 gdn_h2d_sync; ASYNC-003 engine/qwen4_gdn.cpp:49 gdn_h2d_sync; ASYNC-003 engine/qwen4_gdn.cpp:142 gdn_h2d_sync; ASYNC-003 engine/qwen4_gdn.cpp:145 gdn_h2d_sync; ASYNC-003 engine/qwen4_qsa.cpp:34 qsa_h2d_sync; ASYNC-008 engine/qwen4_mtp_gpu.cpp:392 mtp_adapter_draft_step_host_sync; ASYNC-008 engine/qwen4_mtp_gpu_moe.cpp:66 mtp_adapter_draft_step_host_sync; ASYNC-008 engine/qwen4_mtp_gpu_moe.cpp:69 mtp_adapter_draft_step_host_sync） | decode 热路径上的逐层 D2H/compute sync 必须由 runtime boundary 对账清零或入 allowlist | **WARN** | 静态清单不等于运行时阻塞；需与 host_sync_breakdown 对账 |
| P2 其余宿主同步清单（expert 子系统 / MTP adapter teardown 等） | 14 处 active（ASYNC-007 engine/expert_slot_pool.cpp:96; ASYNC-007 engine/expert_slot_pool.cpp:332; ASYNC-007 engine/expert_slot_pool.cpp:338; ASYNC-007 engine/expert_slot_pool.cpp:373; ASYNC-007 engine/expert_slot_pool.cpp:407; ASYNC-007 engine/expert_slot_pool.cpp:468） | 逐一确认是否在 decode 热路径；prefill/容量增长/teardown 路径可 allowlist | **WARN** |  |
| MTP GPU adapter 宿主同步（ASYNC-008 热路径 / 009 teardown） | 008 hot=14（engine/qwen4_mtp_gpu.cpp:392 memcpy; engine/qwen4_mtp_gpu_moe.cpp:66 moe_gpu; engine/qwen4_mtp_gpu_moe.cpp:69 moe_gpu; engine/qwen4_mtp_gpu_moe.cpp:78 moe_gpu; engine/qwen4_mtp_gpu_moe.cpp:81 moe_gpu; engine/qwen4_mtp_gpu_qsa.cpp:18 qsa_gpu; engine/qwen4_mtp_gpu_qsa.cpp:57 qsa_gpu; engine/qwen4_mtp_gpu_qsa.cpp:58 qsa_gpu）；009 teardown/init/rollback=6 | 阶段 3 待办：MTP draft step 改设备侧事件链/异步 copy；release 排空允许保留 | **WARN** | opt-in SI_MTP_GPU=1；静态清点，运行时口径需 mtp_gpu 分段计数器对账 |
| decode host_syncs/token（分口径缺失，UNKNOWN） | 粗上界 708.6/token（total 10629/decode_n=15，含 prefill） | 需 async.host_syncs_decode + host_sync_breakdown；粗上界含 prefill，不能据此判达标 | **WARN** | 旧 a7c2 基线只有全口径计数器；WARN 表示证据不足，不得判 PASS |
| host_syncs 总量 / 每 forward（连续性对照） | 10629 / 531.5 | 与旧门口径一致，仅作趋势对照 | **PASS** | 旧 w6 门阈值冻结，由 gate_old_w6 独立判定 |
| demand_miss_wait 埋点 | 未上报 async.demand_miss.* | 需 count/wait_ms_total/wait_ms_max/steady_state_*/async_loads/blocking_loads | **WARN** | 静态 ASYNC-001 仍会对 demand 内 eventSync+poll 判 P0 |
| eviction host drain 埋点 | 未上报 async.eviction.* | 需 host_drained_count/async_marker_count/host_drain_wait_ms | **WARN** | 静态 ASYNC-002 覆盖 evictSlot lambda 内 eventSync+poll |
| H2D bytes/token（粗上界（total/decode_n，含 prefill）） | 636.51 MiB/token vs ref 641.71（粗上界，-0.8%） | 同口径对比，超 +15% WARN（预取策略可改变流量） | **PASS** |  |
| prefetch yield/hits/loads/dropped | yield=0.2341, hits=472, loads=2016, dropped=0 | yield 需显著高于 a7c2 的 0.2341（预测器/调度改进）；dropped 需可解释 | **PASS** | yield=命中的有效预取/预取 load 数；dropped 为置信门丢弃，需报告原因 |
| events_live 斜率≈0（N sweep 复用容量门序列） | slope=+0.0000/tok, range=0, values=[140, 140, 140, 140, 140] | \|slope\|≤0.1, range≤2 | **PASS** |  |
| lease 无增长/无泄漏（复用容量门结论，不重复判定） | capacity_gate=PASS | 容量门硬顶/归还口径独立冻结 | **PASS** | 详见 gate_capacity.md；异步门不修改其阈值 |
| decode TPS 对 a7c2 before 基线回归 | 2.293 TPS vs ref 2.500（-8.3%） | 回落 >10% FAIL（不设绝对 TPS 地板） | **PASS** | 2.5 TPS 是假异步/宿主阻塞链产物，不是 MI50 上限；阶段3 目标是消除阻塞链后实测提升 |
| ids 精确对拍（跨轮 + expected） | runs=3, cross-rep=same, expected=match | 必须逐 token 完全一致（异步预取不得影响正确性） | **PASS** |  |
| text 精确对拍（stdout sha 跨轮 + 期望片段） | cross-rep=same; sha16=['264a18a0c0e4c3ef']; expected-text match | stdout 文本必须与基线逐字一致；异步只允许改变时序 | **PASS** |  |
| 物理 VRAM 峰值 (1Hz rocm-smi) | 11.347 GiB | ≤ 14 GiB | **PASS** | samples=17 |
| 套件后 VRAM 回到基线 (before→after) | delta=0 B (0.0 MiB) | \|delta\|≤256 MiB；历史空闲基线 88,506,368 B±驱动底噪 | **PASS** |  |
| 预测器形态 | 未上报 async.predictor.kind | 需上报 kind/params/probs_d2h_per_token；静态 ASYNC-004 同步检查 | **WARN** |  |

WARN: P1 逐层同步/host-probs 边界清单: 21 处 active（ASYNC-003 engine/qwen4_gdn.cpp:48 gdn_h2d_sync; ASYNC-003 engine/qwen4_gdn.cpp:49 gdn_h2d_sync; ASYNC-003 engine/qwen4_gdn.cpp:142 gdn_h2d_sync; ASYNC-003 engine/qwen4_gdn.cpp:145 gdn_h2d_sync; ASYNC-003 engine/qwen4_qsa.cpp:34 qsa_h2d_sync; ASYNC-008 engine/qwen4_mtp_gpu.cpp:392 mtp_adapter_draft_step_host_sync; ASYNC-008 engine/qwen4_mtp_gpu_moe.cpp:66 mtp_adapter_draft_step_host_sync; ASYNC-008 engine/qwen4_mtp_gpu_moe.cpp:69 mtp_adapter_draft_step_host_sync）

WARN: P2 其余宿主同步清单（expert 子系统 / MTP adapter teardown 等）: 14 处 active（ASYNC-007 engine/expert_slot_pool.cpp:96; ASYNC-007 engine/expert_slot_pool.cpp:332; ASYNC-007 engine/expert_slot_pool.cpp:338; ASYNC-007 engine/expert_slot_pool.cpp:373; ASYNC-007 engine/expert_slot_pool.cpp:407; ASYNC-007 engine/expert_slot_pool.cpp:468）

WARN: MTP GPU adapter 宿主同步（ASYNC-008 热路径 / 009 teardown）: 008 hot=14（engine/qwen4_mtp_gpu.cpp:392 memcpy; engine/qwen4_mtp_gpu_moe.cpp:66 moe_gpu; engine/qwen4_mtp_gpu_moe.cpp:69 moe_gpu; engine/qwen4_mtp_gpu_moe.cpp:78 moe_gpu; engine/qwen4_mtp_gpu_moe.cpp:81 moe_gpu; engine/qwen4_mtp_gpu_qsa.cpp:18 qsa_gpu; engine/qwen4_mtp_gpu_qsa.cpp:57 qsa_gpu; engine/qwen4_mtp_gpu_qsa.cpp:58 qsa_gpu）；009 teardown/init/rollback=6

WARN: decode host_syncs/token（分口径缺失，UNKNOWN）: 粗上界 708.6/token（total 10629/decode_n=15，含 prefill）

WARN: demand_miss_wait 埋点: 未上报 async.demand_miss.*

WARN: eviction host drain 埋点: 未上报 async.eviction.*

WARN: 预测器形态: 未上报 async.predictor.kind
