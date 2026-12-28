# B 线 PR #4（`gpu/w4-expert` → `main`）C3 最终合并树独立集成复核报告（D 线 gpu/gpu-audit）

- 复核对象：PR #4 最终 HEAD **`2ecd87cc35e9d61c3c489dcbfcce012d4d077808`**（`Merge remote-tracking branch 'origin/main' into gpu/w4-expert`，父提交 `44fa5306e86ecbbf78551d934feb38e74c89c7be` + main `48baab348d70e02ba136da3e6f27fb4ec73cba33`）
- 远端核验：`git ls-remote refs/pull/4/head refs/heads/gpu/w4-expert` 均为 `2ecd87c…`；`gh pr view 4` 16:00 CST 返回 `mergeable=MERGEABLE`、`mergeStateStatus=CLEAN`（gh GraphQL 曾 TLS 超时，ls-remote + 本地 merge-tree 双确认）
- 合并内容：B W9/async-demand/eviction 收尾 + C2 纯拆分（§11 已 GO，commit `ec55fa8`）与 main `48baab3`（含 E PR#5 动态配置清理 `4eed164`、A PR#3 W7 同步管线 `ab51578`、C PR#2 MTP `fb43ee4`）的**四方并集**
- 隔离树：`/home/wpp/si-wt/gpu-audit/.review-c3`（detached @`2ecd87c`；只读候选，未提交、未 push、未改其他 worktree；测后随统一清理移除）
- 复核时间：2026-12-28 15:51–16:25 CST；GPU 全局独占窗口 **15:55:50–16:16:21**（外层 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock`，驱动 pid 637300，outer rc=0）
- 证据目录：`docs/reports/perf_runs/20261228_1525_2ecd87c_b_pr4_c3_review/`（下称 `$EV_C3`，96 文件/2.5M；机器可读汇总 `$EV_C3/c3_metrics_summary.json`）
- 安全约束：未启 llama-server；未读取/提交 `docs/SSH.md`；未 push、未 merge main；未杀他线进程（B 自测 15:44 结束，本复核启动前 GPU/锁均空闲）

---

## 1. 最终结论

# 🟢 GO —— PR #4 最终 HEAD `2ecd87cc35e9d61c3c489dcbfcce012d4d077808` 准予合并

D 线在 GPU 全局独占（外层 flock 包裹构建 + W1–W4 + W5 默认/async 双口径 + 锁外卫生段全程）下**独立干净重跑**（未采信 B `/tmp/m3_*` 自测日志作为证据；仅在收尾做同值对照）：

1. **W1/W2/W3/W4 全部 rc=0**：W1 `ALL GREEN`（59+55 checks）、W2 `W2 TESTS PASSED`（indexer/attention rc=0）、W3 `W3 TESTS PASSED`、W4 `W4_TESTS: ALL PASSED`（6 个 CPU 测试二进制 115/207/153/86/500/**802** checks + GPU smoke 4 项往返与 `test_expert_cache` GPU 200 checks，GPU smoke rc=0）。
2. **W5 双口径均 rc=0、`W5_TESTS: ALL PASSED`**：默认口径与 `SI_W5_EXPERT_ASYNC_DEMAND=1` 口径 ids/text 逐字一致（sha256 前缀 `264a18a0c0e4c3ef`），W7 同步守恒、W9 async 生命周期、C MTP、插件 harness 断言全过。
3. **async demand 收益实测成立且零流量漂移**：阻塞 demand 等待 **428.113 ms（4467 次阻塞同步，`demand_blocking_wait_ns=428,112,856`）→ 0 ms / 0 次**；`blocking_loads 1489 → 0`，`async_demand_loads/finalized=1489/1489`，`async_demand_wait_events=4467`（=3×1489，gate/up/down 流等待），token 边界 `batch_poll_calls=518`；canonical `host_syncs 10629 → 6162`（−4467，恰为被消除的 reasons 第 5 桶），而 H2D/D2H/显存峰值/专家流量/events_live/计算与拷贝 op 数**逐字节相同**。
4. **eviction 异步化保持**：两口径均 `evictions=11`、`evict_async_markers=11`、`host_drained_count=0`、`host_drain_wait_ms=0`、eviction host_syncs/polls=0；MTP 清理 `cleanup_events_live=140`。
5. **并集完整、无回退**：A W7（`W7_SYNC_OK`、reasons 八桶求和守恒、`wait_fallbacks=0`）、C MTP（`W5_MTP_GPU_OK/STATS_OK`、accepted 7/0.70）、E 动态配置（`discover_gguf_shards`/`shard_dir`/`kMi50HeadroomFraction`/`recurrent_layers` 掩码在树，旧 `kQwen4*` 硬编码与本机绝对配置回退路径零复活）、B W9/拆分（5 个专家池 TU + 20 TU 的 `W4_SRCS`）共存；`check_w5_stats.py` 为 W7+W9 并集（显式 Union 注释，相对 A 树仅增 W9 断言）。
6. **静态扫描净消除 1 个 P0**：`check_async_blocking.py`（849ea66 版）对 `2ecd87c` 复扫 **43 条 = P0×2 / P1×21 / P2×20**；相对无 B 的合并树 `4eed164`（38=P0×3/P1×21/P2×14），**ASYNC-002 evictSlot P0 已消除**，其余 P1 不变，P2 +6 为 C2 拆分迁移/轮询插桩位点（ASYNC-007 7→13，纯搬移已在 C2 报告 §11 证明）。剩余 **P0×2 为默认关闭的阻塞 demand 回退路径存量债务**（async 开关路径实测已消除阻塞），属阶段 3 后续，**不构成 PR #4 合并阻断**。
7. **卫生完美、无并发 foreign PID**：外层 flock 全程持锁；preflight / 两次 W5 `rocm_before/after` / `99_final` / `100_after_release` 均 VRAM=**90,603,520 B**（delta 0），KFD `[]`/`No KFD PIDs currently running`、`:8080` free、无残留 engine/test 进程；测后锁释放 `LOCK_FREE`。

**合并后仅余阶段 3 / 文档类条件（均非阻断，见 §10）**。

---

## 2. 树与合并冲突核查

| 核查项 | 方法 | 结果 |
|---|---|---|
| PR 远端 HEAD | `git ls-remote` + `gh pr view 4` | `2ecd87c…` 三源一致；MERGEABLE/CLEAN |
| 本地合并冲突 | `git merge-tree --write-tree --name-only 2ecd87c origin/main` | **rc=0**，tree `40f45eee5f100e5c50e18cc6ddac0df9833ca2eb`，无冲突文件 |
| 冲突标记 | `git grep -nE '^(<<<<<<<|>>>>>>>\|={7}$)' -- engine plugins` | 0 命中 |
| E 旧硬编码复活 | `git grep -n "kQwen4" -- engine` | **0 命中**（`kQwen4NumExperts`/`kQwen4MtpLayer`/5 个槽位常量均未复活） |
| E 删除的绝对配置回退 | `git grep "/home/wpp/si-wt/w4/configs\|/home/wpp/shallow-infra/configs" 2ecd87c -- engine` | 0 命中（a00c063 仅删 `engine/tests/w4_test_util.hpp` 两个候选路径，未复活） |
| 其余 `/home/wpp` | `git grep` engine 源码/脚本 | 仅 `qsa_indexer.hpp:4` 上游 llama.cpp 出处**注释**，及 `engine/tests/perf/*.sh` 本地战役脚本/锁/模型路径（非生产配置回退，与 E 删除项不同类） |
| ExpertSlotManager 签名适配 | 声明 `expert_slot_manager.hpp:233` 六参 `(slots_per_layer, dynamic_layers, num_layers, num_experts, cache_mib=0, mtp_layer=-1)`；唯一生产构造点 `qwen4_legacy_expert.cpp:68-69` 传 `(per_layer, cfg.n_layer, num_layers, cfg.n_experts, budget_mib, mtp_layer)`；测试夹具 `test_expert_slot_manager.cpp:21` 已适配 | ✅ 编译通过（W4/W5 全构建 rc0） |
| A W7 文件 | `gpu_sync_pipeline.cpp`(71L)/`.hpp`(113L)、`run_w7_sync_pipeline.sh`(86L)、`run_w7_device_act.sh` | 在位 |
| C MTP 文件 | `qwen4_mtp_gpu.cpp`(669L)、`run_mtp_gpu_tests.sh`、W5 MTP 断言 | 在位，MTP 冒烟通过 |
| E 配置重构 | `discover_gguf_shards`（`main.cpp`、`qwen4_config.cpp:38`、`gguf.hpp:295 shard_dir()`）、`kMi50HeadroomFraction`（`vram_plan_builder.cpp:38`）、`recurrent_layers` 掩码（`qwen4_config.cpp` 等） | 在位 |
| B 拆分 TU | `expert_slot_pool.cpp` 293L、`expert_slot_pool_load.cpp` 370L、`expert_slot_map.cpp` 120L、`expert_assignment.cpp` 151L、`expert_slot_stats.cpp` 129L、`expert_cache.cpp` 389L；`run_w4_tests.sh:46 W4_SRCS` 20 TU 齐全；`build_engine.sh` glob 自动收录 | 在位，W4 编译/链接通过 |
| 检查器并集 | `check_w5_stats.py` 含 W7 块（`W7_SYNC_OK` 打印 + 11 条断言）与 W9 块（async 生命周期/poll 插桩），注释 `Union merge (PR #3 + W9-B): A's W7 sync-pipeline assertions are kept verbatim alongside B's W9/async/v1 assertions`；`git diff ab51578 2ecd87c -- check_w5_stats.py` 仅 +107 行 W9 新增，无 W7 删除行 | ✅ |

**单文件 ≤900 硬约束（口径：阶段 3 设计稿针对 engine 生产源码，软目标 600/硬上限 900，见 `STAGE3_PERF_GATE_PLAN.md:381,410`）**：

- 生产 `engine/*.cpp|*.hpp` 最大 **`engine_runtime.cpp` 866L < 900**；超 600 软目标 6 个：866/759（expert_slot_manager.hpp）/705（page_manager.cpp）/692（qwen4_impl.hpp）/669（qwen4_mtp_gpu.cpp，C 线）/667（gpu_hip.cpp）。B 线历史大文件 `expert_slot_pool.cpp`（a7c2 656L）已按 C2 拆分计划降到 293L，拆分产物均 ≤370L。
- 范围外超线（如实登记，非本 PR 引入的生产文件）：`engine/tests/test_vram_w4_integration.cpp` **1208L**（测试 TU；c98d945 基线已 1098L，B W9B 测试 +110L）；`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_kernels.cpp` **1306L**（自初始导入 `6081486` 未改动，不在 PR#4 diff 内）。若后续把硬上限扩到测试/插件，需另立拆分任务（§10）。

---

## 3. 独立实测方法（全局独占 + 外层 flock）

1. 15:51 预检：VRAM 90,603,520 B、KFD `[]`、`:8080` free、`LOCK_FREE`、无 engine/test 进程；`git fetch` 后确认 `2ecd87c` 本地可用。
2. `git worktree add --detach .review-c3 2ecd87c`（tracked dirty=0；仅新增未跟踪的 wrapper 副本）。
3. 为 W1–W5 各生成同目录副本 `engine/tests/_c3_wN.sh`：用 `sed -E 's/flock -w 3600 [^ ]* bash -c/bash -c/'` **仅删除内层 flock 包装调用**（W1/W3/W5 单引号形式、W2 双引号单行形式、W4 字面锁路径+反斜杠续行形式均覆盖），5 个副本 `diff` 均只有该 1 行变化（存档 `$EV_C3/wrapper_diffs/wN.diff`），`bash -n` 全过；避免外层持锁后内层同锁自死锁（Linux 独立 open file description，已在 E 线实测）。
4. 外层驱动 `/tmp/c3/run_c3.sh`（pid 637300）：preflight → `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash /tmp/c3/inner.sh` 包裹**全部**步骤（W1→W2→W3→W4 `--gpu`→W5 默认→W5 `SI_W5_EXPERT_ASYNC_DEMAND=1`→锁内卫生快照）→ 释放后 settle 轮询 + 释放后快照；每步 stdout/stderr 独立 `run.log` 与 `exit`，W5 每次跑完复制 `build/w5-logs/` 归档。
5. 全程未启 llama-server；固定负载：`/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`（2 分片 Q4_K_XL）、`configs/qwen4-35b-a3b.json`、`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu`；期望 ids 16 个、text `" Paris. The capital of France is not London. Therefore, the capital of France"`、sha256 前缀 `264a18a0c0e4c3ef`；20 forward（5 prefill+15 decode；MTP 场景 25 token/24 committed）。

---

## 4. W1–W4 结果（全部 rc=0）

| 套件 | exit | 关键结果（`$EV_C3/wN/run.log`） |
|---|---|---|
| W1 | 0 | `test_vram_manager` 59 checks、`test_vram_residency` 55 checks，`ALL GREEN`；device_backend/gemm_ops/gemm bench/moe_grouped 全过 |
| W2 | 0 | `ALL W2 INDEXER TESTS PASSED (total_fail_before=0)`、`ALL W2 ATTENTION TESTS PASSED`，`[run] indexer_rc=0 attention_rc=0`，`W2 TESTS PASSED` |
| W3 | 0 | `W3 TESTS PASSED; log=/tmp/w3-tests.GeY4li.log`（gpu_vec/gdn/moe/ple  oracle，qwen_style PASS） |
| W4 `--gpu` | 0 | CPU：session_state **115**、page_manager **207**、expert_cache **153**、predictor_bridge **86**、vram_w4_integration **500**、w7_expert_sync **802** checks 全 OK；GPU smoke：expert gate slot 往返（19584 B）、evict/reload 迁移（gen bumped）、page evict/prefetch（8192 B）、session GDN spill/resume（4096 B）4 项 OK，GPU 模式 `test_expert_cache` **200 checks**，`GPU smoke rc=0`；`W4_TESTS: ALL PASSED` |

---

## 5. W5 默认口径（`SI_W5_EXPERT_ASYNC_DEMAND` 未设，rc=0）

证据：`$EV_C3/w5_def/run.log`（353 行，终行 `W5_TESTS: ALL PASSED`，run.log:352；`W5_RUNTIME_TEST: ALL PASSED` run.log:130）、`w5_def/w5-logs/qwen_gpu_stats.json`。

**正确性**：text/ids 双 PASS；`PLUGIN_PATH_HARNESS_PASS ids=16 compute_ops=13900 w4_expert_plans=800 predictor_compared=6080 predictor_hits=3469 predictor_prefetch_loads=2016 qsa_queries=200 cpu_matvec_calls=0`；MTP `W5_MTP_GPU_OK {"layer":40,"sid":0,"pools":"session","committed":24,"shadow":0,"ec_slots":62,"events_live_snapshot":271,"cleanup_events_live":140}` + `W5_MTP_STATS_OK rounds=10 proposed=10 accepted=7 rate=0.70`，ids 与基线一致。

**A W7 同步管线（默认开，无 env 覆盖；`sync_pipeline.enabled=true`）**：

```
W7_SYNC_OK {"tokens":20,"compute_waits":1600,"copy_waits":0,"wait_fallbacks":0,
 "boundary_syncs":20,"event_pool_created":21632,"event_pool_reused":16333,
 "event_pool_free":1,"events_live":323,"host_syncs":10629,
 "host_syncs_per_forward":531.45,
 "host_sync_reasons":[502,5640,20,0,4467,0,0,0]}
```

八桶求和 502+5640+20+0+4467=**10629**，与 `runtime.gpu.host_syncs` 严格守恒；`boundary_syncs==tokens`、`wait_fallbacks=0`、`compute_waits>0`、`events_live=323<5000`、`cpu_matvec_calls=0`、per_fwd 531.45≤700，检查器断言全过（`check_w5_stats.py:135` canonical + `:160` MTP 两次调用，均 rc0）。事件池 created/reused=21632/16333，**总获取 37,965**（与 A 干净复测 21629+16336、E 4eed164 21635+16330 的总和完全相同；三次运行仅 create/reuse 调度拆分不同，free=1、live=323 不变，非确定性计数，检查器无等值断言）。

**canonical 资源/专家计数**：`runtime.gpu` h2d=**10,011,425,608**、d2h=**1,464,034,080**、copy_ops=33060、compute_ops=15971、device_bytes_peak=2,443,031,276、events_live=323；`runtime.memory.peak_bytes=9,798,372,396`、usable=16,635,482,079；expert `cumulative.h2d_bytes=7,308,361,728`、demand 4911/loads 1489、prefetch hits 472/loads 2016、prediction 6675、evictions 11、total_slots 4080、slot/assignment uploads 各 800。与 A/E 合并树基准逐值相同。

**W9 async/eviction（默认关 async demand，阻塞回退路径仍在）**：`runtime.async.demand_miss`：`count=1489`、`wait_ms_total=428.113`、`wait_ms_max=0.83886`、`steady_state_count=531`、`steady_state_wait_ms=270.934`、`blocking_loads=1489`、`async_loads=0`、`async_finalized=0`；`b_line_counters.demand_blocking_syncs=4467`、`demand_blocking_wait_ns=428,112,856`、`batch_poll_calls=0`；`eviction`：`host_drained_count=0`、`async_marker_count=11`、`host_drain_wait_ms=0`、`host_syncs=0`、`host_polls=0`；`global_poll_calls=800`、`global_poll_ns=394,594,331`。`W5_STATS_OK` 同步打印 `async_demand_loads=0 async_demand_finalized=0 demand_miss_wait_slots=0 demand_miss_wait_ns=0`（默认关零非零异步生命周期计数，检查器默认分支断言通过）。

---

## 6. W5 async-demand 口径（`SI_W5_EXPERT_ASYNC_DEMAND=1`，rc=0）

证据：`$EV_C3/w5_async/run.log`（终行 `W5_TESTS: ALL PASSED`）、`w5_async/w5-logs/qwen_gpu_stats.json`。

**A W7 口径变化（仅 host_syncs 桶迁移）**：

```
W7_SYNC_OK {"tokens":20,"compute_waits":1600,"copy_waits":0,"wait_fallbacks":0,
 "boundary_syncs":20,"event_pool_created":26099,"event_pool_reused":11866,
 "event_pool_free":1,"events_live":323,"host_syncs":6162,
 "host_syncs_per_forward":308.1,
 "host_sync_reasons":[502,5640,20,0,0,0,0,0]}
```

八桶求和 **6162**；相对默认 10629 恰好 **−4467**，对应原 reasons 第 5 桶（expert map/assign/demand 相关同步）在异步路径被 compute-stream 事件等待替代；`compute_waits=1600`、`wait_fallbacks=0`、`boundary_syncs=20`、`events_live=323` 不变。事件池 26099+11866=**37,965** 总量仍守恒。

**W9 异步生命周期（检查器 async 分支断言全过：finalized≥loads、wait_events≥3×loads）**：

| 指标 | 默认口径 | ASYNC_DEMAND=1 | 说明 |
|---|---:|---:|---|
| `async_demand_loads` / `finalized` | 0 / 0 | **1489 / 1489** | 全部异步发起并完成 |
| `async_demand_wait_events` | 0 | **4467** | =3×1489（gate/up/down 三矩阵流等待，非阻塞 host sync） |
| `blocking_loads` | 1489 | **0** | 阻塞 demand 加载清零 |
| `demand_miss.wait_ms_total` / `wait_ms_max` | **428.113 ms** / 0.839 ms | **0 / 0** | 宿主阻塞等待清零（steady 531 次/270.934 ms 同步归零） |
| `b_line.demand_blocking_syncs` / `wait_ns` | 4467 / 428,112,856 ns | **0 / 0** | 阻塞同步与耗时清零 |
| `b_line.batch_poll_calls` | 0 | **518** | 仅 token 边界 broker 批量 poll（冷路径） |
| `eviction.host_drained_count` | 0 | **0** | 延迟回收，无宿主 drain |
| `eviction.async_marker_count` | 11 | **11** | compute marker 数不变 |
| `eviction.host_drain_wait_ms/host_syncs/host_polls` | 0/0/0 | 0/0/0 | 回收路径零宿主阻塞 |
| `global_poll_calls` / `global_poll_ns` | 800 / 394,594,331 ns | 800 / 346,783,128 ns | 轮询调用数不变，累计耗时 −12.1% |

**零漂移对照（async vs 默认，同负载同二进制）**：`runtime.gpu` 的 h2d=10,011,425,608、d2h=1,464,034,080、copy_ops=33060、compute_ops=15971、events_live=323、device_bytes_peak=2,443,031,276、upload_count=413 **完全相同**；`memory.peak_bytes=9,798,372,396` 相同；expert 流量/命中/预取/预测/驱逐计数（4911/1489、472/2016、6675、11、7,308,361,728）相同；ids/text、harness 行、MTP 三件套（committed24/cleanup140、7/0.70）逐字相同。即异步化只改变同步/等待形态，不改变数据搬运量、显存占用与数值结果。

---

## 7. 卫生与并发（外层 flock 独占）

| 快照 | 时间 | VRAM Used | KFD | :8080 | 残留进程 |
|---|---|---:|---|---|---|
| `hygiene/00_preflight.txt` | 15:55:50 | 90,603,520 B | `[]` | free | none |
| `w5_def/w5-logs/rocm_before.txt` | W5 内 | 90,603,520 B | — | — | — |
| `w5_def/w5-logs/rocm_after.txt` + `rocm_pids_after.log` | W5 末 | **90,603,520 B** | `No KFD PIDs currently running` | 脚本 `OK: :8080 not listening` | `OK: no W5 engine/test process` |
| `w5_async/w5-logs/rocm_before/after.txt` + pids | W5 内/末 | **90,603,520 B** | 无 KFD PID | not listening | 无 |
| `hygiene/99_final.txt`（锁内） | 16:16:21 | 90,603,520 B | 空 | free | none |
| `hygiene/100_after_release.txt`（锁释放后） | 16:16:21 | 90,603,520 B | 空 | free | none |

- 整个窗口外层 flock 持有（15:55:50 获取，16:16:21 outer rc=0 释放），W1–W5 全部内层 flock 已在副本中去除，**不存在嵌套死锁，也不存在并发 GPU 测试体进入**；`run.log` 无 foreign PID。B 线自测 `/tmp/m3_*` 于 15:44 结束，早于本窗口。
- **驱动 settle 解析瑕疵（如实记录，不影响结论）**：`hygiene/settle.txt` 中 `vram=0` 是 settle 轮询 `grep -oE '[0-9]+' | head -1` 误取 `GPU[0]` 的索引 0 所致（解析 bug，非实测显存）；权威原始快照均为 90,603,520 B，已在 `hygiene/settle_corrected_note.txt` 更正说明。
- 测后 `flock -n` 探测 `LOCK_FREE`；KFD 空、:8080 free、无残留 engine/test 进程。

---

## 8. 静态异步扫描（849ea66 版 `check_async_blocking.py`，只读 `.review-c3`）

产物：`$EV_C3/static/2ecd87c_static.json/.md`（scanner.log）。结论 **active 43/43：P0×2 / P1×21 / P2×20**。

按规则（MD 表行计数）：

| 规则 | 级别 | 2ecd87c | 4eed164（无 B） | a7c2 冻结基线 | 说明 |
|---|---|---:|---:|---:|---|
| ASYNC-001 | P0 | 2 | 2 | 3* | 剩余：`expert_slot_pool_load.cpp:117-122` issueExpertLoad(demand=true)、`expert_cache.cpp:232-237` planLayer demand-pin Loading drain——**默认阻塞回退路径**；async 开关路径实测已无阻塞 |
| ASYNC-002 | P0 | **0** | 1 | 含 | **净消除**：evictSlot fail-closed host eventSync 已替换为 compute marker + copy stream wait / 延迟回收（W9B，`evict_async_markers=11` 佐证） |
| ASYNC-003 | P1 | 5 | 5 | 50 | A W7 设备化后仅剩 5 处（gdn×4/qsa×1） |
| ASYNC-004 | P1 | 2 | 2 | — | 同 A 口径 |
| ASYNC-008 | P1 | 14 | 14 | — | MTP adapter 宿主 memcpy 类（C 线存量） |
| ASYNC-005 | P2 | 1 | 1 | — | 存量 |
| ASYNC-007 | P2 | 13 | 7 | 13 | 拆分后 poll/eventSync 位点分布：pool.cpp:132/145、pool_load.cpp:145/186/216/243/296/317、slot_map.cpp:25/55/65、assignment.cpp:38/47（C2 纯搬移审计已证明为迁移位点 + W9B 轮询插桩） |
| ASYNC-009 | P2 | 6 | 6 | — | `qwen4_mtp_gpu.cpp:24/278/279/282/283/440` 资源生命周期 WARN（C 线存量，两树文件逐字节相同） |
| **合计** | | **43** | **38** | **63** | 对 a7c2：P0 3→2、P1 52→21、P2 8→20 |

\* a7c2 冻结基线 JSON 为 63=P0×3/P1×52/P2×8（`a7c2f36_stage3_async_baseline.json`，阶段 3 前口径；不同扫描器版本/范围，仅作趋势对照）。

**判定**：PR #4 相对合并 main 树**未引入新 P0/P1**，并净消除 1 个 P0（ASYNC-002）；P2 +6 全部为已知 ASYNC-007 轮询/事件位点在拆分 TU 中的迁移与 W9B 插桩，已在 C2 报告 §11 与本报告登记。剩余 P0×2 是默认关闭的阻塞 demand 回退，async 开关路径已实测达到零阻塞，属于阶段 3 默认切换/兜底清理的后续项，**不是 PR #4 合并阻断**。

---

## 9. 与 B 自测及历史基准的对照（仅交叉验证，未作为证据）

- B 自测 `/tmp/m3_w5def_stats.json`、`/tmp/m3_w5async_stats.json`（15:38/15:44，rc 文件 `DEF_RC=0`/`ASYNC_RC=0`）：独立复核得到的 canonical host_syncs 10629/6162、H2D/D2H/peak、reasons、blocking/async 计数与其**同值**；本报告全部数字来自 D 自己的 `$EV_C3` 重跑。
- 与 A PR#3 `0aa3b0b` 干净复测、E PR#5 `4eed164` 独占复测相比：默认口径 canonical gpu/memory/expert 计数逐值相同（10629 / 10,011,425,608 / 1,464,034,080 / 9,798,372,396 / 7,308,361,728），证明 B 合并未回退 A/E 行为；差异仅在 async 开关路径（B W9B 新增能力）与事件池 create/reuse 调度拆分。
- B C2 纯拆分 delta（`2fbe23e`，D 已 GO，commit `ec55fa8`）的 43/43 顶层函数逐字搬移结论在本合并树继续成立：W4 `W4_SRCS` 五专家池 TU + 其余 15 TU 齐全，W4 802 checks 与 W5 双口径全过。

---

## 10. 遗留条件（均为阶段 3 / 文档类，不阻断 PR #4 合并）

1. **阶段 3 P0×2（ASYNC-001）**：`expert_slot_pool_load.cpp:117` 与 `expert_cache.cpp:232` 的默认阻塞 demand 回退路径仍在；`SI_W5_EXPERT_ASYNC_DEMAND=1` 路径已实测零阻塞（428.113 ms→0、blocking_loads→0、4467 流等待）。后续需决定默认开启 async demand 的灰度/回退与 fail-closed 语义复核，再消除静态 P0。
2. **P2 技术债 20 条**：ASYNC-007×13（broker poll/eventSync 位点，拆分后分布）、ASYNC-009×6（MTP 资源生命周期）、ASYNC-005×1；按阶段 3 计划分批处理。
3. **行数口径**：`engine/tests/test_vram_w4_integration.cpp` 1208L（测试 TU，基线已超 900，本 PR +110L）与插件 `gfx906_kernels.cpp` 1306L（初始导入存量）超出生产文件 900 硬上限的适用范围；若设计稿要求覆盖测试/插件，需补拆分计划（生产文件当前最大 866L，已达标）。
4. **文档/P3**：PR body 历史文件数描述建议随最终 squash/merge 更正（继承 E 报告 P3）；`global_poll_ns` 等累计耗时受并行编译扰动，仅作同机趋势对照，不作为性能验收值（本 PR 验收以功能/守恒/零流量漂移为准）。

---

## 11. 证据索引与复现

- 证据根目录：`docs/reports/perf_runs/20261228_1525_2ecd87c_b_pr4_c3_review/`
  - `w1/ w2/ w3/ w4/ w5_def/ w5_async/`：各步 `run.log` + `exit`；W5 两口径另含 `w5-logs/`（`qwen_gpu_stats.json`、`qwen_mtp_stats_out.json`、`plugin_path_harness.log`、`rocm_before/after.txt`、`rocm_pids_after.log`、`all_runs.log`、构建日志、`qwen_gpu.err` 0 ERROR/FAIL）
  - `hygiene/`：`00_preflight.txt`、`99_final.txt`、`100_after_release.txt`、`rocm_pids_final.log`、`settle.txt`（含解析 bug，勿直接引用 vram=0）、`settle_corrected_note.txt`
  - `static/2ecd87c_static.json/.md` + `scanner.log`；`wrapper_diffs/w1..w5.diff`；`tracked_dirty.txt`（0）；`c3_metrics_summary.json`（机器可读汇总）
- 驱动（/tmp 易失，已随证据复制关键脚本）：`/tmp/c3/run_c3.sh`、`/tmp/c3/inner.sh`、`/tmp/c3/extract.py`、`/tmp/c3/DONE`（`C3_DONE outer_rc=0 at 2026-12-28 16:16:21`）。
- 复现要点：隔离 worktree checkout `2ecd87c` → 同目录副本去除 5 个脚本内层 `flock -w 3600 … bash -c` 包装行 → 外层 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash /tmp/c3/inner.sh`（或等价串行驱动）依次跑 W1–W4 `--gpu`、W5 默认、`SI_W5_EXPERT_ASYNC_DEMAND=1` W5；测后核对 VRAM 90,603,520 B/KFD 空/:8080 free。
- 本报告由 D 线独立审核 agent `s_000qvVYVupk` 出具，提交于 `gpu/gpu-audit`（不 push、不 merge main）；候选树 `.review-c3` 与其他 `.review-*` worktree 待全部 GPU 作业结束后统一 `git worktree remove --force` + `prune`。
