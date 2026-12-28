# W9-B ↔ A 线接口契约：异步 demand 加载、slot_map 代际 fence、设备侧规划过渡

> **【SUPERSEDED，2026-12-28，main@a1625bc】本文是阶段 2（W9-B）过渡实现的接口契约历史记录，不是阶段 3 目标架构。**
> 阶段 3 已废止“demand miss 异步加载 / CPU 补救 / 每层 host `planLayer` 规划”方向：目标为 GPU 只用当前活跃显存常驻专家连续完成本层计算，不向 CPU 发 miss 请求、不等临时专家 H2D；CPU 只做预测并通过 copy stream 提前异步预取下一组专家段到 inactive 槽位，token 边界经 event/fence 切换段表 generation；运行时状态（GDN/QSA KV/indexer）采用软件虚拟分页并由设备侧查页表。
> 当前目标设计以 `docs/design/00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`、`02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md`、`03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md`、`04_SYNC_D2H_INVENTORY_AND_HARD_FENCES.md`、`05_STATE_PAGING_KV_GDN_INDEXER.md`、`06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md` 为准；本文中 A2 异步 demand / per-layer `planLayer` / `endStep` 过渡步骤仅保留为阶段 2 实现历史与 legacy 回归参考，不得再作为阶段 3 默认路径或验收依据。

- 分支：`gpu/w4-expert`（worktree `/home/wpp/si-wt/w4-expert`），基点 `main@a7c2f36`
- 日期：2026-12-28；状态：**契约已定，A2/ fenced-flush 随 W9-B 收尾提交落地（默认关闭，零行为变化）**
- 对接：A 线 `gpu/sync-pipeline`（`/home/wpp/si-wt/sync-pipeline`，设计评审 `ca14216`，`docs/reports/W7_01_SYNC_PIPELINE_IMPL_DESIGN.md` §4/§9-P3）
- 红线：B 只改 `expert_cache.{hpp,cpp}`、`expert_slot_pool.cpp`、`predictor_bridge.{hpp,cpp}`、`qwen4_expert_cache.cpp`、`engine_runtime.cpp`（仅 statsJson 块）与 `tests/`；**不改 `qwen4_moe.cpp`（A 独占）**。

---

## 0. 结论与过渡路径（A 的 P1 即可用）

A 的 P1（`setAssignmentsDevice` D2D  assignment、移除 `qwen4_moe.cpp:135/138` 两个 host sync）**不依赖 B 新代码**：

1. router/top-k 仍在设备，A 每层做 **1 次极小的 `moe_route_ids` D2H**（`moe_plan_ids`，top-k×n_tokens，12 experts 时约 24–48 B/token）；
2. host ids 直接喂现有 `ExpertCache::planLayer(il, current_host, predicted_host)`（= D2H-id 规划入口，签名不变）；
3. assignment 走现有 `setAssignmentsDevice(il, 1, ids_dev, w_dev)`（D2D，`expert_slot_pool.cpp:608`）；
4. slot_map 双缓冲 `map_dev[2]`、`slotMapDevice()`、`flushSlotMapAsync()`、`slotMapEvent()` 已存在；A 可用新增的 **`flushSlotMapAsyncFenced(layer, consumer_marker)`** 把"目标缓冲仍被 compute 读取"的处理从 host eventSync 改为 copy 流 `eventWaitCopy(marker)`（见 §3）；
5. 每层 launch 前调一次现有 `waitForCompute(il)`（幂等，非阻塞，失败 fail-closed）；
6. token 边界用 W9-02 的 **`pollGlobal()`** 一次全局 sweep + 全层扫描，替代 40 次 `poll(il)` 的重复 broker sweep；若 A 管线在 token 边界替代 `endStep()`，改用 **`drainDemandLoads()`**（见 §2）。

> 该过渡路径保留每层 1 次 ids D2H；它是 P3 设备侧规划（§4）之前的桥，不是终态。

---

## 1. 现状阻塞点（与 A 评审 §4、阶段 3 设计 §1 对齐）

| 位置 | 现状 | 问题 |
|---|---|---|
| `issueExpertLoad(demand=true)` `expert_slot_pool.cpp:347-361` | 3 矩阵 `eventSync` + `eventRelease` + `broker_.poll()` + `activate`，槽位直接 `InUse` | 每次 demand miss 宿主阻塞等 3 个 H2D（基线 1489 demand loads，集中 prefill/冷启动） |
| `planLayer` demand 常驻命中分支 `expert_cache.cpp:194-201` | 若槽位仍 `Loading`（预取在途），先逐个 `eventSync` 排空 | 预取被 demand 消费时同样宿主阻塞 |
| `evictSlot` `expert_cache.cpp:162-184` | `computeMarker()` → `eventWaitCopy`（好），但随后 `eventSync(compute_fence)` + 两次 `broker_.poll()` 宿主排空 | 同槽驱逐重载在规划边界 host 等 compute；阶段 3 改为 EVICTING/代际延迟回收（§5，P3 后续提交） |
| `poll(layer)` | 每层一次全局 `broker_.poll()`（800 次/20 fwd；实测 CPU 349 ms） | W9-02 `pollGlobal()`/`SI_W5_EXPERT_POLL_DEDUP=1` 已把 sweep 降到 20 次/20 fwd（9.3 ms） |

---

## 2. A2：demand-miss 完全异步（flag-gated，默认关 = 旧同步路径）

### 2.1 开关与配置

```cpp
struct ExpertCacheConfig {
    // ...
    // W9-B/A2: when true, demand-miss H2D copies are issued async and the
    // compute stream waits via eventWaitCompute; the host never blocks inside
    // issueExpertLoad.  Default false preserves the legacy synchronous path.
    // Env: SI_W5_EXPERT_ASYNC_DEMAND=1 (accepts 1/t/T/o/O).
    bool async_demand_loads = false;
};
```

- 环境变量 `SI_W5_EXPERT_ASYNC_DEMAND=1`，在两个构造函数的 `applyEnvPolicy()` 读取；未设置/非法值 = false。
- **默认关闭时，代码路径与 a7c2f36 逐行等价**：W4/W5 全套、canonical ids、`events_live=140`、`host_syncs=42589` 等基线计数不回归（已用 campaign `b_def_*` 验证：计数与 pristine 完全一致）。

### 2.2 行为状态机（开启时）

`ESlot` 新增两个仅 B 内部使用的簿记位：`bool demand_async=false; bool demand_activated=false;`。

**(a) demand miss（`issueExpertLoad(..., demand=true)`）**

1. 租约获取不变（`broker_.acquireSlot` ×3，VRAM 模式）；
2. 3 个矩阵 `be_->h2dAsync(...)` 入队 copy 流，事件入 `s.events`，`broker_.beginLoad(lease, ev)` 不变；
3. **删除**该分支内的 `eventSync/eventRelease/broker_.poll/activate`；
4. 置 `s.demand=true; s.demand_async=true; s.demand_activated=false; s.pins=1; s.state=Loading;`
   - `pins=1` + `state=Loading` 双重保护：`chooseVictim` 只选 `Ready`，驱逐器不会碰在途 demand 槽；
   - VramManager 租约停留在 `LOADING`（`begin_load` 后），`LOADING` 同样不可被驱逐/激活，状态机合法。

**(b) demand 常驻命中但槽位仍 Loading（预取在途被 demand 消费，`planLayer` 命中分支）**

- 异步模式下**不再 host 排空**：保留 `state=Loading`、`events`，置 `pins=1; demand=true; demand_async=true; demand_activated=false;`；
- 严格预取命中计数（`!s.demand` → `prefetch_hits`）逻辑不变；
- 该槽由 `planLayer` 末尾既有的 `waitForCompute(layer)` 统一挂 compute 流依赖（见 (c)）。

**(c) `waitForCompute(layer)`（签名不变，语义扩展，幂等、非阻塞成功路径）**

- 遍历该层所有 `state==Loading` 槽（含 demand_async），对每个事件调 `be_->eventWaitCompute(ev)`：把"copy 流 H2D 完成 → compute 流 MoE kernel"的依赖入队，**host 不阻塞**；
- 仅当 `eventWaitCompute` 返回 false（后端失败/事件未知）时 fail-closed：对同一事件 `eventSync(ev)` 宿主兜底；仍失败则 `throw std::runtime_error`（W7-08/W9-03 同姿态，禁止静默 launch）；
- 不 release 事件、不改 broker 状态、不 activate（事件句柄生命周期归收尾阶段，避免在 compute wait 入队前后误释放）；
- 对 demand_async 槽累加 `demand_async_wait_events`。

**(d) 收尾：`endStep()`（签名不变，当前 `qwen4_moe.cpp:182` 在每层 MoE 的 `gpu_compute_sync`+D2H 之后调用，即**按层**调用；A 无需改调用序即可用）**

新增对 `demand_async` 槽的收尾，幂等。**三阶段顺序是硬约束**（GPU 实测首版"先 release 后 poll"导致 `activate failed at layer 0` rc=134，根因见下）：

1. **阶段①（事件句柄仍有效）**：逐槽 `gpu_event_ready` 探测；未 ready 才 `gpu_event_sync` 阻塞排空（计 `demand_miss_wait_ns`/`demand_miss_wait_slots`，这是真实宿主等待，稳态应为 0——调用点在 `gpu_compute_sync` 之后，compute 流已等过 copy 事件）；
2. **阶段②（句柄仍有效）**：全局仅一次 `broker_.poll()`（`batch_poll_calls_++`，非阻塞），由 `VramManager::poll_transitions` 在 `event_ready(pending_event)` 为真时推进 `LOADING→Ready`；**必须在 release 之前**：`gpu_event_release` 会 erase 事件句柄，之后 `gpu_event_ready` 对未知 id 返回 false，poll 永远不转换，`activate` 因非 Ready 失败；
3. **阶段③**：`eventRelease` 全部事件并 `clear()`；按旧同步路径记账 parity 做 `activate` ×3 然后 `deactivate` ×3（`Ready→Active→Ready`；`activate` 仅 Ready 态成功，失败 fail-closed throw），保持 manager Active 计数/统计不缺失；
4. `state=Ready; pins=0; demand_async=false; demand_activated=false;`，计 `demand_async_finalized`。

> 根因备注：a7c2 旧同步路径 `issueExpertLoad` 也是"先 release 后 poll"顺序，但 `activate` ×3 的返回值被忽略（潜在簿记 bug；固定槽池 + evictSlot releaseSlot fence 不依赖 Active 态，故功能正常、campaign 计数与基线一致）。新异步路径 fail-closed 检查 activate 返回值，因此暴露了该顺序缺陷；**旧路径本轮刻意不改**（默认关零变化承诺），其清理归入阶段 3 驱逐/回收改造。
>
> 轮询频次现状（2026-12-28 实测）：因 `endStep()` 按层调用，canonical 16 token 下 `expert_broker_batch_poll=518`（= 有 pending demand 的层-步次数，非 20 次 token 边界批处理）。poll 本身非阻塞、零 eventSync；D 门软限 ≤2/token 记 WARN。**token 边界一次性 `drainDemandLoads(-1)` 需 A 在 token fence 后增加调用点**（见 §6 与协调项），届时 batch poll 应降到 ≈20/run 量级。

> 说明：真实数据依赖由 compute 流 event wait 保证；`activate/deactivate` 在这里是租约状态机记账（per-layer 固定槽池，B 侧 `pins`+`Loading` 已阻止同 token 内驱逐），Active 窗口被折叠为收尾处的一对调用，不影响正确性。阶段 3 后续可与 VramManager 协商在 wait 入队后即激活，进一步消除该折叠。

**(e) 新增显式 token 边界 API（供 A 的 pipeline 替代/补充 `endStep()`）**

```cpp
// Finalize all step-owned async-demand slots (or one layer when layer>=0):
// drain (fail-closed), release copy events, batch broker.poll(), activate/
// deactivate lease bookkeeping, clear pins.  Safe to call at the token
// boundary AFTER the compute-stream fence (gpu_compute_sync / A's token
// marker).  Idempotent.  Returns the number of slots finalized.
size_t drainDemandLoads(int layer = -1);
```

- `endStep()` 内部对全层调用同一实现；
- `poll()` / `pollGlobal()` / `pollPoolSlots()` **不回收** `demand_async` 槽（它们是 step-owned，事件可能仍被 compute 流引用）；只回收预取 `Loading` 槽。这样 W9-02 的 `pollGlobal()` 语义保持"预取完成扫描"，不会提前 release demand 事件。
- 析构：`computeSync()+copySync()` 双流排空后，兜底 release 所有残留 `ESlot.events`（异常/未走 endStep 路径），再做既有 lease release，保证事件不泄漏（W7-03 `events_live` 斜率门）。

### 2.3 事件 / 租约生命周期（给 A 的 fence 约定）

```
issue:  h2dAsync x3 (copy stream) -> ev[3] live; beginLoad(lease,ev); state=Loading,pins=1
wait:   eventWaitCompute(ev[3]) on compute stream   // 非阻塞；kernel 前
kernel: grouped MoE reads slot                       // compute stream 序保证
fence:  gpu_compute_sync / A 的 token compute marker
finalize(endStep|drainDemandLoads) 三阶段，顺序不可换:
        ① [句柄存活] probe ready; 不 ready 才 eventSync 并计 wait 指标
        ② [句柄存活] broker.poll() 一次（全局批量，推进 LOADING→Ready）
        ③ eventRelease(ev[3]); activate x3; deactivate x3; Ready,pins=0
```

- 跨流依赖只用 event wait；**禁止** A 在 `qwen4_moe.cpp` 内对这些 demand 事件做 `gpu_event_sync`（A 不需要拿到事件句柄：`waitForCompute` 已封装；若 A 的 fusion 需要按槽/按矩阵事件，B 可在后续追加只读访问器，不在本轮契约内）。
- 事件斜率：正常路径事件在同一 token 的 `endStep/drainDemandLoads` 释放，live 数有界（≤ 在途 demand 槽 ×3），cleanup `events_live` 必须保持 140（与基线一致）。
- 失败语义：copy 提交失败（`h2dAsync` 返回 0）、wait 失败且 sync 失败、收尾 activate 失败，均 throw；不得静默 launch 或静默丢槽。

### 2.4 新增统计（`globalStats()` 与 `runtime.expert_cache`，W9-01 对齐风格）

| 字段 | 含义 |
|---|---|
| `demand_async_loads` | 异步发起的 demand miss 槽数（`SI_W5_EXPERT_ASYNC_DEMAND=1` 时增长） |
| `demand_async_wait_events` | `waitForCompute` 为 demand 槽入队的 matrix event wait 数 |
| `demand_async_finalized` | endStep/drain 收尾的 demand 槽数 |
| `demand_miss_wait_slots` | 收尾/兜底时发现未 ready 而宿主 eventSync 的 demand 槽数（稳态目标 0） |
| `demand_miss_wait_ns` | 上述宿主阻塞等待累计纳秒（稳态目标 ≈0） |

默认关闭时这些字段为 0，旧字段与 `expert.cumulative` 口径不变。

**D 线 `shallow-infra-async/v1` 契约块**（`statsJson()` 在 `runtime.async` 输出；parser 回退读取 `runtime.async`/`runtime.gpu.async`，全量原样保留叶子）：

| 叶子 | 来源/口径 |
|---|---|
| `schema` / `scope` / `scope_note` | 固定 `shallow-infra-async/v1`；当前 `scope=total`（整 run 累计），`decode_tokens=null` 让 parser 回退 stderr decode 计数；A 线相位信号（setPrefillMode）接通后改 decode/prefill 分口径 |
| `host_syncs_total` | 全量 `gpu.host_syncs`（与旧门连续对照，canonical 默认关=42589） |
| `host_syncs_decode` / `host_syncs_prefill` | 当前 `null`（待 A 相位信号；不得伪造） |
| `host_sync_breakdown` | `expert_demand_load`（legacy demand 三矩阵 sync 计数）、`expert_evict_slot_reuse`（evictSlot 内 sync+poll 调用合计，poll 与 sync 各计一次）、`expert_broker_batch_poll`（drain 阶段②全局 poll 次数）、`slotmap_assign_sync`（flushSlotMapAsyncFenced marker=0 回退 sync）、`other`；`logits_sample` 键在 A/runtime 侧，B 不产出 |
| `demand_miss` | `count`(=demand_loads)、`wait_ms_total/max`、`steady_state_count/steady_state_wait_ms`（`forward_boundaries_>=5` 为稳态，warmup=5）、`warmup_tokens=5`、`async_loads`、`blocking_loads`、`pin_drain_syncs`、`async_finalized` |
| `eviction` | `host_drained_count`（evictSlot 内 eventSync 次数，当前 0；poll 复用计 `host_polls`）、`async_marker_count`（阶段 3 目标）、`host_drain_wait_ms`（eventSync 等待；当前 marker 已 ready 故 0 等待但 poll 仍计数）、`host_syncs`、`host_polls` |
| `prefetch` | `hits/loads/dropped/yield/async`（yield 与 campaign 同口径 0.234127） |
| `predictor` | `kind`（`TopKArgmaxPredictor`）、`params=0`、`probs_d2h_per_token=null`（21.04M MLP 落地后填） |
| `events_live_slope` | 当前 `null`（需 cap_n* 容量套件序列；cleanup 单点 events_live=140 仍在 `cleanup.gpu.events_live`） |
| `h2d_bytes_decode` / `d2h_bytes_decode` | 当前 `null`（无相位分口径；总量在 `runtime.expert_cache.h2d_bytes`） |
| `b_line_counters` | B 侧原始计数镜像（demand_blocking_syncs/wait_ns、evict syncs/polls、slotmap syncs、batch_poll_calls、steady 口径等），便于 parser 复核 |

> parser 分组注意：D `run_async_check` 只评估 `canonical_t16`/`canonical` 组（`normalize_group` 去掉末尾 `_rN`）。自测时 run 目录/label 必须为 `canonical_t16_r1..rN`，否则运行时行全部显示"未上报"（静态行仍评估）。这是 parser 既有行为，非埋点缺失。
>
> parser 回退的 `decode_n` 由 stderr 20 条 token 行启发式得到 **19**（把首个 forward 当 prefill），与 D 基线约定的 15 decode token（5 prefill + 15 decode）不同；在 A 相位信号接通前，所有 `/token` 行分母为 19，属于偏保守的上界（阻塞/token 被低估、等待 ms/token 被低估），门的 count 类判定（steady=0、eviction=22、ids/text）不受影响。

### 2.5 测试与验收

- CPU mock（`EventCountingBackend`/`DelayedBackend`，`tests/test_w7_expert_sync.cpp`）：
  1. 异步 demand miss：planLayer 返回后**无 eventSync**、3 事件 live、槽 `Loading/pins=1/demand_async`；`waitForCompute` 调用 3 次 `eventWaitCompute`；`endStep` 后事件 release、`Ready/pins=0`、计数正确；
  2. 预取在途被 demand 消费：不阻塞、wait 覆盖、`prefetch_hits` 仍 +1；
  3. `eventWaitCompute=false` 且 `eventSync=false` → `waitForCompute` throw（fail-closed）；
  4. `drainDemandLoads(layer)` 幂等、layer 过滤、未 ready 时 sync 并计 `demand_miss_wait_*`；
  5. 默认关闭：旧路径立即 sync/release/InUse（现有 W4 用例锁死，不回归）；
  6. 析构残留事件被 release（live 集合归零）。
- GPU 实测（2026-12-28，`engine/tests/perf/a2_validate.sh`，5 run 全 rc=0，flock 串行；产物 `docs/reports/w9_b_runs/a2_*`）：

| run | flag | sha16/stdout | demand L/H | async loads/finalized | demand wait total/max | steady count/wait | host_syncs | batch poll | evict drained/polls/wait | H2D B |
|---|---|---|---|---|---|---|---|---|---|---|
| a2_def_r1 | 默认关 | 264a18a0c0e4c3ef 一致 | 1489/4911 | 0/0 | 394.32ms / 0.696ms | 531 / 237.88ms | 42589 | 0 | 22 / 22 / 12.28ms | 7,308,361,728 |
| a2_async_r1 | ASYNC_DEMAND=1 | 同上 | 1489/4911 | 1489/1489 | **0 / 0** | **0 / 0** | **38122** | 518 | 22 / 22 / 11.00ms | 7,308,361,728 |
| a2_async_r2 | 同上重复 | 同上 | 1489/4911 | 1489/1489 | 0 / 0 | 0 / 0 | 38122 | 518 | 22 / 22 / 11.12ms | 7,308,361,728 |
| a2_async_dedup | +POLL_DEDUP=1 | 同上 | 1489/4911 | 1489/1489 | 0 / 0 | 0 / 0 | 38122 | 518 | 22 / 22 / 10.85ms | 7,308,361,728 |
| a2_async_w909 | +PREFILL_STEPS=5 PREFILL_MAX=-1 | 同上 | 1659/4741 | 1659/1659 | 0 / 0 | 0 / 0 | 38122 | 563 | 10 / 10 / 4.41ms | 6,532,595,712 |

  - 默认关与阶段 2 冻结基线逐项一致（host_syncs 42589、demand 1489/4911、pf 472/2016 yield 0.234127、evict 11、H2D 7.308GB、cleanup events_live=140），零行为变化承诺成立；
  - async 模式 `host_syncs` 恰降 **4467 = 3×1489**（legacy demand 三矩阵 eventSync）；w909 组默认关基线 43099−3×1659=38122 同样精确闭合；
  - 全部 run cleanup `events_live=140`、KFD proc 归零、VRAM 回 90,603,520 B（个别 run 退出后立即采样得 5.5GB 为 rocm-smi 释放滞后，复查基线恢复）；
  - D parser（`perf_metrics.py --async-check`，canonical_t16 组，退出码 2=FAIL 符合里程碑预期）：async 组 **steady demand 等待 0、blocking_loads=0、ids/text 双轮一致、TPS 2.424 vs ref 2.500（-3.0%，门限 -10%）、H2D -42.8% PASS、yield 0.2341 PASS**；剩余 FAIL：静态 P0×3（旧路径仍在，阶段 3 删除后清零；checker 不识别运行时 gate）、eviction host_drained=22（阶段 3 下一提交）、阻塞合计 1.158/token（全部来自 evict 22）；WARN：broker batch poll 27.3/token（逐层 endStep 集成形态，目标 token 边界 ≤2）、P1×52（A 独占 qwen4_moe.cpp）、TopK 预测器、events slope/VRAM 探针缺套件；
  - 门 JSON/MD 存档：`docs/reports/async_gate_milestone/`。

---

## 3. A1 原语：slot_map 代际查询 + 无 host-drain 的 fenced flush

### 3.1 新增只读访问器（additive）

```cpp
// Active double-buffer index (0/1) and the upload event of a specific buffer
// (0 = no live upload).  Pair with slotMapDevice(layer) / slotMapEvent(layer).
int    slotMapActive(int layer) const;
uint64_t slotMapBufferEvent(int layer, int buffer) const; // buffer ∈ {0,1}
```

### 3.2 新增 fenced flush（additive，旧 `flushSlotMapAsync` 保留不变）

```cpp
// Like flushSlotMapAsync(), but before overwriting the target (non-active)
// double-buffer slot on the copy stream, the copy stream is ordered behind
// `consumer_compute_event` — a compute-stream marker recorded AFTER the last
// grouped-MoE kernel that consumed that target buffer (A's per-layer
// last_consumer_event[layer] / generation fence, W7_01 §4).
//
// If consumer_compute_event != 0:
//   * the busy target's previous upload event handle is released without a
//     host sync (same copy stream FIFO ordering; matches setAssignmentsHost
//     releasing e1 after enqueueing e2);
//   * be_->eventWaitCopy(consumer_compute_event) enqueues copy<-compute
//     dependency; failure fails closed with a host eventSync drain of the
//     marker, and a drain failure throws;
//   * the new map H2D is enqueued and its event returned.
// If consumer_compute_event == 0: legacy behavior (host eventSync on a busy
// target) so existing callers/tests are unaffected.
// Returns the new map upload event (0 on H2D submission failure).
uint64_t flushSlotMapAsyncFenced(int layer, uint64_t consumer_compute_event);
```

- 这使 A 可以删除 `qwen4_moe.cpp:135` 的 `gpu_event_sync(map_event)` 宿主等待：compute 流在 `gpu_moe_grouped` 前对 `slotMapEvent(il)` 做 `gpu_event_wait_compute`，copy 流在下次覆盖前对 A 记录的 consumer marker 做 waitCopy，形成完整双缓冲代际 fence。
- 单测：`DelayedBackend` + 计数后端验证：传 marker 时调用 `eventWaitCopy(marker)` 且**不**对 busy map event `eventSync`；marker=0 时走旧 sync；waitCopy 失败且 sync 失败 throw；双缓冲 active 索引正确翻转。

---

## 4. A1 终态（P3 设备侧规划）：契约草案，**本轮不实现**

### 4.1 为什么不能只在 B 内"把 planLayer 搬上设备"

- 专家权重源在 host（GGUF mmap + pinned staging），H2D 由 host 调 `h2dAsync` 发起；即便 slot_map/分组在设备完成，"哪些 expert miss"仍需一条设备→host 的 miss 列表 D2H（每 `(layer, token)` 很小：top-k 个 id + slot），host 据此异步发起 H2D。
- 租约/驱逐的权威状态在 B + `VramManager`（`LOADING/READY/ACTIVE`、generation、lease fence），设备侧规划需要一份**设备驻留的 resident 表**（expert→slot、generation、lease 状态镜像）与设备侧分配/驱逐策略 kernel，或把分配决策留在 host、仅把"router ids→slot_map/分组"设备化。
- 设备 kernel 与 router/top-k/grouped MoE 同属 A/E 独占的 gpu 侧（`qwen4_moe.cpp`、`gpu_hip.cpp`、`gpu_runner.*` 为红线文件），B 无法在不集成 A kernel 的情况下端到端验证。

### 4.2 建议的两阶段落地（联合分支，W9 合并后）

**阶段 3a（低成本、可独立验证，对应阶段 3 设计 §2.3 的 D2H ring）**：ids/probs 走 A 的异步 D2H ring（copy 流，token 边界 fence 后 host 消费），B 的 `planLayer` 签名不变但调用移到 token 边界批量执行；demand 已由 A2 异步化；每层不再同步下载 ids。验收：层内 host sync=0（MoE 部分），普通 decode 仅 token 边界 1 次。

**阶段 3b（真设备规划，需 A/E 联合）**：B 提供设备驻留 resident 表与只读设备视图，A 的设备 kernel 完成 router/top-k/分组/slot_map 生成；B 提供 miss 列表 D2H ring 消费端与异步 H2D 发起。建议接口（**签名为草案，评审后冻结**）：

```cpp
struct DevicePlanResult {
    int layer = 0;
    const int32_t* slot_map_dev = nullptr; // 已在 map_dev[active] 双缓冲
    uint64_t map_event = 0;                // 若 slot_map 经 copy 流回写
    const int32_t* miss_ids_dev = nullptr; // [n_miss] 设备侧 miss 列表（ring）
    int n_miss = 0;
    uint64_t miss_ready_event = 0;         // copy 流 D2H ring 完成事件
    uint64_t demand_wait_event = 0;        // 本层全部 demand H2D 完成事件（compute wait 用）
    bool ok = true;
};

// 设备侧规划入口（P3b）：experts_dev/weights_dev 为 A router 输出（compute 流），
// router_compute_event 为 router kernel 完成 marker；B 在 copy 流上完成
// resident 表查询/分组/slot_map 回写与 miss ring 提交，返回 compute 流依赖事件。
DevicePlanResult planLayerDevice(int layer,
                                 const int32_t* experts_dev,
                                 const float* weights_dev,
                                 int n_tokens,
                                 uint64_t router_compute_event);
```

- 语义硬约束：只影响预取/调度，**不改变数值**；任何失败 fail-closed（throw / `ok=false` 且 A 不得 launch 未就绪 kernel）；事件/租约生命周期沿用 §2.3；`events_live` 斜率有界；动态 `num_experts/top_k/n_layer`，不写死 Qwen4 常量。
- 所有权：设备 kernel（router/top-k/分组/slot_map 生成）归 A/E；resident 表镜像、miss ring 消费、H2D 发起、租约与统计归 B；`qwen4_moe.cpp` 集成归 A。

---

## 5. 驱逐/槽复用异步化（阶段 3 后续，本轮仅记录契约方向）

现 `evictSlot` 的 `computeMarker + eventWaitCopy` 方向正确，但仍在规划边界 `eventSync(compute_fence)` 并两次 `broker_.poll()`（`expert_cache.cpp:162-184`）。阶段 3 改为：

1. 被驱逐槽进入 `EVICTING`/`retired` 代际队列：立即从 `resident` 映射摘除、释放 B 侧槽位簿记，但**不** host 等 compute；
2. `computeMarker` 记录在该代际的 lease fence 上，copy 流 `eventWaitCopy(marker)` 后才允许覆盖该槽（同 §3 fence 模式）；
3. 同槽立即重载时，新 H2D 在 copy 流上排在 waitCopy 之后，compute 流经 `waitForCompute` 等待新事件，形成无 host 阻塞的代际链；
4. `broker_.poll()`/lease reap 只在 token 边界 `drainDemandLoads`/`pollGlobal` 批量推进；
5. 代际回收环有界（槽数 × 少量代际），满环时 fail-closed 回退到一次边界 drain 并计 `evict_drain_fallback`，禁止覆盖仍被 compute 读取的槽。

---

## 6. 给 A 的调用序建议（P1 + A2 开启时）

**现状（A2 已落地，A 零改动）**：`qwen4_moe.cpp:182` 在每层 `run_w4_routed_experts` 末尾调 `cache->endStep()`，因此当前 drain 按层发生，实测 batch poll 518/run（非阻塞，D 门软限 WARN）。正确性与零等待已验证；**阶段 3 需 A 配合把收尾移到 token 边界**（qwen4_moe.cpp 为 A 独占，B 不改）：

```
# 每层 il（qwen4_moe.cpp，A 所有；B 不修改该文件）
cache->poll(il);                          # 或 token 边界只调一次 pollGlobal()
plan = cache->planLayer(il, ids_host, pred);   # ids_host 来自唯一一次 moe_route_ids D2H
cache->setAssignmentsDevice(il, 1, ids_dev, w_dev);
map_ev = cache->flushSlotMapAsyncFenced(il, last_consumer_marker[il]);
# compute 流：wait_compute(map_ev)、wait_compute(assignmentEvent(il))（A 负责入队，替换 host sync）
cache->waitForCompute(il);                # demand/prefetch H2D -> compute 依赖（非阻塞）
gpu_moe_grouped(...);
marker[il] = record_compute_marker();     # 供下轮/双缓冲 fence
# 【阶段 3 调整】层末不再 endStep()；改为 token 边界（gpu_compute_sync / A token fence 之后）：
cache->drainDemandLoads(-1);              # 三阶段：probe/sync → 一次 broker.poll → release+activate
cache->pollGlobal();                       # 预取完成扫描，每 token 一次（替代 40×poll(il)）
```

- 若 A 暂时无法加 token 边界钩子，保留层末 `endStep()` 也正确（fail-closed、零 host 等待），仅 broker poll 频次为 27/token 软限 WARN；
- A 还需提供**相位信号**（prefill/decode 边界，当前 `setPrefillMode` 未接入，引擎把 20 个 forward 全标 decode），以便 async 块输出 `host_syncs_decode/prefill` 与分口径 H2D；
- `endStep()` 旧语义（处理旧 InUse）在 A2 开启时与 drain 合并为同一幂等实现；A 调整调用顺序时需保持"token compute fence 之后、下 token planLayer 之前"。

## 7. 兼容性与回退

- 所有新行为由 env/config 显式开启，默认关闭；旧 `flushSlotMapAsync`、`endStep`、`poll` 签名与语义不变。
- 不修改 `qwen4_moe.cpp`、`gpu_runner.*`、`gpu_hip.cpp`、`qwen4_{qsa,gdn,hc,ple,forward,impl}.cpp`、`vram_plan_builder.cpp`、`qwen4_gpu_runtime.cpp`。
- 回退：`SI_W5_EXPERT_ASYNC_DEMAND=0`（默认）、不调 `flushSlotMapAsyncFenced`、不调 `pollGlobal` 即完全回到 a7c2f36 行为。
- 验收数据与 before/after 表见 `docs/reports/W9B_REPORT_20261228.md`（随 W9-B 提交）。
