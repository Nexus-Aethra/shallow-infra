# ExpertCache targeted lease completion + trunk poll dedup（2026-12-29）

- 分支/工作树：`perf/lease-poll-targeted` @ `/home/wpp/si-wt/poll-fast`，基线 `cf2cea2`
- 依赖：独立于 PR #27（MoE kernel）；二者改动文件基本不重叠，可分别合并后再测叠加。
- 约束：`flock /home/wpp/si-wt/.gpu_test.lock` 串行；不改专家架构语义（GPU 只用当前 token 常驻槽，CPU 预测预取与计算重叠）。

## 1. 问题

PR #27 之后临时 host trace 显示 800 次 MoE 调用累计：`pred=5.6ms poll=1105.7ms plan=2647.6ms assign=23.2ms mapw=37.9ms launch=19.8ms`。GPU kernel 已快，瓶颈转到 ExpertCache host 侧：

1. `VramLeaseBroker::poll()` 每次调用遍历整个 `leases` map（约 1.2 万 lease）两遍（`poll_transitions` + `poll_reap`），单次约 0.4~0.5ms。
2. `completeSlot()` 每完成一个 prefetch slot 调一次全量 `broker_.poll()`（prefetch_loads=2016）；legacy demand `issueExpertLoad()` 每次 demand load 也调一次（demand_loads=1489）→ 数千次全表扫描。
3. `completeSlot()` 原先先 `eventRelease()` 再 `broker_.poll()`：事件句柄释放后 `gpu_event_ready()` 返回 false，理论上会使该 slot 的 3 个 LOADING ticket 停留 pending（由后续 global poll 或复用掩盖）；本次一并修正顺序。
4. `ExpertCache::poll(layer)` 每层都全量 `broker_.poll()`，40 层/forward → 800 次/20 token（`global_poll_ns` 432ms）。

## 2. 改动

- `VramManager` 新增 `poll_transition(lease_id, event_ready)`：仅查该 lease，完成其 pending LOADING/SPILLING ticket；O(log N) 替代全表扫描。现有 `poll_transitions()` 保持不变。
- `VramLeaseBroker` 新增 `pollLease(lease_id)`，转发 `mgr_->poll_transition` 并使用 copy backend 的 `eventReady`。
- `ExpertCache::completeSlotLeases(ESlot&)`：对 slot 的 gate/up/down 三个 lease 各做一次 targeted 完成；仅在事件仍 live 时调用。
  - `completeSlot()`：先 `completeSlotLeases`，再 `eventRelease` 并置 Ready（修复顺序并去掉 per-slot global poll）。
  - legacy demand `issueExpertLoad()`：`eventSync` 后先 `completeSlotLeases`，再释放事件（保留 `demand_blocking_syncs` 计数）。
  - `planLayer()` legacy pin-drain 分支同样先 sync → targeted 完成 → release，去掉 `broker_.poll()`。
  - `drainDemandLoads()` token-boundary 仍保留每 token 一次 `broker_.poll()`（20 次/run，保留 `batch_poll_calls` 语义）。
- `EngineRuntime` 创建 trunk `ExpertCache` 时在 `layer_ids.size() > 1` 下开启 `poll_dedup_global=true`：trunk 每 forward 多 MoE 层，forward-wrap 检测可靠，把 40 次/forward 全量 sweep 折叠为 1 次/forward；单层 MTP 私有 cache 不开启（避免无 wrap 导致不再 poll）。`SI_W5_EXPERT_POLL_DEDUP` 环境变量仍可强制开启。
- 单元测试：`memory/tests/test_vram_residency.cpp` 新增 targeted pending/ready/non-pending/invalid 与 full sweep 回归检查（60 checks OK）。

## 3. 验证

- `memory/tests/test_vram_residency`：OK（60 checks）。
- `engine/tests/run_w4_tests.sh`（CPU，含 `test_w7_expert_sync`）：`W4_TESTS: ALL PASSED`，`test_w7_expert_sync: OK (802 checks)`。
- 插件栈干净重建 RC=0（memory shared/static + backend/model/engine plugin）。
- 端到端 A/B 同锁同 harness（16 tokens，`/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`）：

| 指标 | baseline `cf2cea2` | 本改动（干净重建默认） | 变化 |
|---|---:|---:|---:|
| ms/generated token | 457.362 | 372.074 / 372.811（中位 372.4） | **-18.6%（1.23×）** |
| elapsed_ms | 7317.78 | 5953.18 / 5964.97 | -18.5% |
| host_syncs | 5789 | 5789 | 不变 |
| layer_poll_calls | 800 | 800 | 不变 |
| global_poll_calls | 800 | 20 | -780 |
| global_poll_ns | 432,269,794 | 14,820,887 | **-417ms/20tok** |
| forward_boundaries | 19 | 19 | 不变 |
| demand_hits/loads | 4911/1489 | 4911/1489 | 不变 |
| prefetch_hits/loads | 472/2016 | 472/2016 | 不变 |
| prediction_hits / evictions | 6675 / 11 | 6675 / 11 | 不变 |
| ids / text | 逐字一致 | 逐字一致 | PASS |

（PR #27 同 harness baseline 为 457.362ms/token，作为同源 cf2cea2 对照；PR #27 改动后 292.6ms/token，与本次按比例叠加预期约 238ms/token，待两 PR 合并后再正式测组合。）

可选项实测（本分支、未改默认）：
- `SI_W5_EXPERT_POLL_DEDUP=1`：374.907ms/token（与默认开启后 372.4 一致）。
- `SI_W5_EXPERT_ASYNC_DEMAND=1`：406.192ms/token（host_syncs 1322）；叠加 dedup 372.425ms/token，未在本轮比 legacy 更快，默认维持关闭。

## 4. 后续

- PR #27 合并后重测组合，再继续优化 `planLayer` 的 `evict/eventSync`、router 每层 D2H 以及用户目标架构：设备侧 router ids/weights 不回 host + active 段表 + CPU 提前逐层预取。
- MTP 单层私有 cache 的 global poll 频率、`drainDemandLoads` 是否可改 targeted 可后续评估。