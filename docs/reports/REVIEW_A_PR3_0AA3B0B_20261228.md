# A 线 PR #3（`gpu/sync-pipeline` → `main`）独立复审报告（D 线 gpu/gpu-audit）

- 复审对象：head **`0aa3b0b061778fb51883d55eec5f4eaa633088cb`**（merge commit，双父 `94ab938` + `c98d945`）
- PR 元数据：31 files，+3060/−363，7 commits；GitHub `MERGEABLE/CLEAN`（2026-12-28T05:59:31Z）；PR body 10,499 字符
- 隔离树：`/home/wpp/si-wt/gpu-audit/.review-a3`（detached @0aa3b0b，只读候选；未提交、未 push、未 merge）
- 复审时间：2026-12-28 14:05–15:00 CST；GPU 全程 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行，未启 llama-server
- 证据目录：`docs/reports/perf_runs/20261228_1405_0aa3b0b_a_pr3_review/`（下称 `$EV_A`）
- 复核基线：`c98d945`（main，含已合并 C PR#2）、冻结基线 `a7c2f36_fresh_metrics.json` / `a7c2f36_stage3_async_baseline.json`、权威 ids/text（`/home/wpp/si-wt/baseline/cpu_base16.out`，sha256 前缀 `264a18a0c0e4c3ef`）

---

## 1. 最终结论

# 🟢 GO（代码与功能门通过；W5 干净复测 rc=0 已补证；合并顺序建议 A → E → B，由 Main 裁定）

A 线 W7-01 统一异步同步管线 + P2 设备驻留 HC 链（`SI_W7_DEVICE_ACT`，默认关）+ 对 C（PR#2 MTP GPU）合并冲突的解决，经独立构建、W1–W4、W7 单测、W5（含 `--mtp-gpu` 冒烟）、device_act 双口径对拍、D harness 容量门与卫生核查：

1. **合并冲突解决语义正确、无功能丢失**：仅 `engine/qwen4_impl.cpp`、`engine/qwen4_impl.hpp` 两个文本冲突；并集完整保留 C 的 MTP GPU 适配器与 A 的 W7 设备驻留链，无冲突标记残留；A 对 C 新文件的 19 行设备指针桥接与 trunk 调用约定一致（§3）。
2. **正确性硬指标全绿**：W1/W2/W3/W4 rc=0；W7 同步管线单测 **683 checks / 0 failures**；W5 功能门全部 PASS（`W7_SYNC_OK`、`W5_STATS_OK`、`W5_MTP_GPU_OK`、`W5_MTP_STATS_OK`），普通与 MTP 两条生成路径相对权威基线 **text/ids diff 均为 0 行**；`SI_W7_DEVICE_ACT=1` 双口径 rc=0，ids/text 一致、14 项 expert 调度计数逐项相等、events=323 不增长（§5.3）。
3. **容量门 PASS、卫生干净**：物理 VRAM 峰值 **11.347 GiB ≤ 14 GiB**；cleanup events_live 恒 140、slope=0；专家槽位/lease 硬顶全部满足；套件前后 VRAM **delta=0 B**，KFD 空、`:8080` 空闲（§5.4）。
4. **本 PR 未引入新的 P0/P1 阻塞缺陷**：静态 P0×3 全部是 `a7c2` 存量专家池债务（A 未触碰 `expert_slot_pool.cpp`/`expert_cache.cpp`），与 E、B 分支同源；async 门 FAIL 仅因该 P0×3（Main 已对 B 书面接受 C1 分期，A/E 同口径处理）。

**首跑脚本 rc=1 已由干净复测闭环（不构成代码 NO-GO）**：首次 `run_w5_tests.sh` 进程退出码为 1，失败点**仅**是脚本末尾单次 VRAM 采样卫生判定（14:25:10 采到 5,473,456,128 B，随后 KFD 已空）；根因是该脚本卫生段**无 settle 轮询**（`run_w5_tests.sh:167-176` 单次 `rocm-smi` 即判 rc=1），撞上引擎退出后驱动异步释放的采样窗口。**14:30:36–14:36:55 同树同命令干净复测 `exit=0`、`W5_TESTS: ALL PASSED`**，全部功能标记与首跑一致，复测驱动 settle 首次轮询（14:36:55）即 `vram=90,603,520 kfd=0`，`hygiene/final.txt` 为 `90,603,520 B / :8080-free`（§5.2）。建议把 settle 轮询回填 W5 脚本（P3，非本 PR 代码缺陷）。

**合并前提醒（非返工）**：
- D harness 的 async 门仍为 FAIL（存量 P0×3 + 遥测 WARN），不得在 PR 描述中表述为"异步门已 GO"；A 的实际收益是**宿主同步边界计数**下降（默认口径 host_syncs 10629 vs a7c2 全口径 42589，统计口径随 W7 管线变化，见 §6 归因），**TPS 无显著提升（2.23–2.30 tok/s），A 已诚实声明不以 sync 数代替 TPS**。
- 若 Main 按 A→E→B 顺序合并：A 不含 B 的 ASYNC-002 修复 `7205b43`，合并后异步门 P0 仍为 3 处；待 B（C2 拆分后）合并并跑 C+B 联合 W5 后再收敛。

---

## 2. PR 元数据、提交结构与 diff 合理性

```
0aa3b0b Merge origin/main c98d945 into gpu/sync-pipeline (PR #3)   ← 双父 94ab938 + c98d945
94ab938 feat(w7-01): P2 device-resident HC activation chain (flag-gated SI_W7_DEVICE_ACT)
d952e14 fix(w7-01): never recycle events referenced by a copy-stream wait either
e8864c6 docs(w7-01): Stage-3 true-async fusion design + P2 activation audit (A line)
d9b7a77 feat(w7-01): unified async sync pipeline, event pool and non-blocking MoE fences
ca14216 docs(w7-01): unified async sync pipeline implementation design review
0a41422 perf(w5): device-resident GPU chain (#563): persistent runner slots, batched boundaries
```

- 相对 main `c98d945` 共 31 文件；核心代码集中在 `engine/qwen4_forward.cpp`、`qwen4_stats.cpp`、`gpu_sync_pipeline.*`、`qwen4_moe.cpp`、`qwen4_impl.{hpp,cpp}` 与测试/门脚本；合并提交只解决两个冲突文件（§3.1）。
- PR body 10,499 字符，含独立复现数据；**文档滞后 P3**：body 复审提示仍写旧 HEAD `94ab938`，未更新为 merge HEAD `0aa3b0b`（数据本身与本次实测一致，见 §8）。

---

## 3. 合并冲突解决与 C/A 语义并集核对（本次复审重点）

### 3.1 冲突范围与标记清理

- `git merge-tree --write-tree --name-only 94ab938 c98d945` 复现：仅 `engine/qwen4_impl.cpp`、`engine/qwen4_impl.hpp` 两个文本冲突；`engine/tests/check_w5_stats.py` 由 git 自动合并。
- 全树 `grep -rn '^<<<<<<<\|^>>>>>>>\|^=======$' engine/` **零命中**；`git status` 候选树 tracked 干净（untracked=17 为 D 扫描器副本/构建产物，非候选改动）。

### 3.2 C（PR#2 MTP GPU）内容完整保留

- `qwen4_impl.hpp:192` `MtpGpuAdapter * mtp_gpu = nullptr;`、`:195` `bool mtp_gpu_disabled = false;`、`:661` `mtp_run_cpu(...)` 声明均在；
- `qwen4_impl.cpp:2` `#include "qwen4_mtp_gpu.hpp"`、`:59` 析构 `delete mtp_gpu;` 在；
- C 的 M0 修复 `qwen4_mtp_gpu_moe.cpp:43` 与 `:46` 两处 `gpu_event_wait_compute(g, map_event/assign_event)` 在（fb43ee4）；
- 门脚本并集：`check_w5_stats.py:151` `W7_SYNC_OK` 与 `:223` `W5_MTP_GPU_OK` 并存；`run_w5_tests.sh:146` MTP 冒烟带 `--mtp --mtp-gpu`、`:160` `SI_W5_EXPECT_MTP_GPU=1`；`engine/tests/run_mtp_gpu_tests.sh`（D=1..4 GPU+CPU 场景）在；
- 实测 `W5_MTP_GPU_OK {"layer":40,"committed":24,"shadow":0,"ec_slots":62,"events_live_snapshot":271,"cleanup_events_live":140}`，MTP 进程 rc=0，MTP 输出 ids/text 与基线 diff 0 行。

### 3.3 A（W7 管线 / device_act）内容完整保留

- `qwen4_impl.hpp:43` 起 `enum Qwen4ChainSlot : int`（kSlotHcXn … kSlotHeadLogits，28 个 grow-only 持久设备槽）在；W7 同步管线、事件池、`SI_W7_DEVICE_ACT` 解析（`qwen4_forward.cpp:57`、`qwen4_stats.cpp:33` 一带）在；
- 实测 `W7_SYNC_OK` 与 device_act 双口径（§5.3）证明 A 主路径生效。

### 3.4 A 对 C 新文件的 19 行设备指针桥接：正确（附 1 个 P3 冗余拷贝）

C 的 `moe_gpu()` 以宿主向量 `e.cur_` 为入口（内部 H2D→分组 MoE→D2H 返回 host vector）；A 的 W7 把 trunk router/shared helper 改为设备指针签名。桥接位于 `engine/qwen4_mtp_gpu.cpp:391-405`：

1. `:392` 先把 `e.cur_` H2D 到适配器私有 `moe_x`（router 需要设备输入）；
2. `:396` `e.moe_route_w3(layer, moe_x)`（`qwen4_moe.cpp:6`）：GPU router kernel 写常驻槽，再用一次 `downloadSync` 把 probs/ids/weights 取回 host `W3Route`，供 C 的 `setAssignmentsHost`；
3. `:399` `moe_gpu(route)`：C 原函数，内部 `qwen4_mtp_gpu_moe.cpp:69` 再次 H2D 同一 `e.cur_→moe_x`、`:73-74` 以 `moe_x→moe_out` 发射分组专家、`:81` D2H 到 host（该 host 返回值在桥接中 `(void)routed` 丢弃）；
4. `:403-405` `e.run_w3_shared_expert(layer, moe_out, moe_x)`（`qwen4_moe.cpp:38`）：shared expert **累加进同一 `moe_out`**，并在该函数内做唯一一次有效 D2H 边界，返回 host block；随后 `hc_combine`。

该顺序与 trunk `qwen4_moe.cpp:204`（route）→`:215`（shared，routed 设备结果驻留）的调用约定一致；`moe_out` 在步骤 3 被分组结果写入、步骤 4 累加，不存在覆盖丢失。scratch 声明 `internal.hpp:144-145`、分配 `qwen4_mtp_gpu.cpp:217-219`、释放 `:305-306` 配对完整。

**P3（不阻断，opt-in 路径）**：每个 MTP draft step 存在两次冗余拷贝——桥接 `:392` 与 `moe_gpu` 内 `:69` 重复 H2D 同一激活；`moe_gpu` 内 `:81` 的 D2H 结果被丢弃（`run_w3_shared_expert` 随后还会再 D2H）。额外开销为每步一次激活 H2D（hidden×4B≈8KB）+一次输出 D2H 与一个 host vector，且 `SI_MTP_GPU` 默认 `cpu`（W8-01 未翻转），不影响默认路径；C 自己在 `qwen4_mtp_gpu_moe.cpp:55-60` 已注释把"合并进共享事件链" deferred 到 M1/M2。建议后续给 `moe_gpu` 增加设备 x 入口并去掉 host 返回边界。

---

## 4. 异步静态扫描（D 当前版 `check_async_blocking.py`，schema `shallow-infra-async-static/v1`）

命令：`python3 engine/tests/perf/check_async_blocking.py --repo .review-a3 --json-out $EV_A/a3_static.json --md-out $EV_A/a3_static.md`

- **总计 38 条：P0×3 / P1×21 / P2×14**（active=38；`git_head=0aa3b0b…`，dirty=false，untracked=17）
- 按规则：ASYNC-001×2、ASYNC-002×1、ASYNC-003×5、ASYNC-004×2、ASYNC-005×1、ASYNC-007×7、ASYNC-008×14、ASYNC-009×6。
- **P0×3（存量，A 未触碰这两个文件）**：
  - `engine/expert_slot_pool.cpp:311` ASYNC-001（issueExpertLoad demand 分支 eventSync；行号为 A 树旧单文件布局）
  - `engine/expert_cache.cpp:116` ASYNC-002（evictSlot lambda host drain；B 线 `7205b43` 已在 B 分支修复，尚未合 main）
  - `engine/expert_cache.cpp:144` ASYNC-001（planLayer demand-pin Loading drain）
- P1 构成：C 带入的 MTP GPU 适配器 ASYNC-008×14（`qwen4_mtp_gpu_qsa.cpp`×9、`qwen4_mtp_gpu_moe.cpp`×4、`qwen4_mtp_gpu.cpp`×1；opt-in）+ A W7 管线后残留 ASYNC-003×5（gdn4/qsa1 等逐层边界）+ ASYNC-004×2（host probs）。
- 与 a7c2 冻结基线（63=P0×3/P1×52/P2×8）相比，P1 大幅下降主要来自 A W7 管线把 MoE map/assign 同步改为流等待及设备驻留链；**跨分支计数口径差异见 §6**，静态清单不等同运行时阻塞。
- 备注：D 扫描器在 B C2 拆分后发现路径耦合漏报（见 B delta 报告），已在 D 分支修复并对 A/E 树复扫，**语义多重集与本节完全一致（38=38，零差异）**，故 A 结论不受扫描器修复影响。

---

## 5. 独立 GPU/CPU 实测（flock 串行；驱动 `/tmp/ae_review/run_all.sh`）

### 5.1 W1–W4 与 W7 单测（全部 rc=0）

| 阶段 | 退出 | 关键结果 |
|---|---|---|
| W1 `run_w1_tests.sh` | 0（14:11:41–14:13:08） | `test_vram_residency` 55 checks、`test_device_backend`、gemv/moe grouped、neg 拒绝用例全 OK，`W1 test runner: ALL GREEN` |
| W2 `run_w2_tests.sh` | 0（14:13:08–14:14:42） | indexer + attention 全部 PASSED（total_fail_before=0） |
| W3 `run_w3_tests.sh` | 0（14:14:42–14:16:30） | `test_session_state` 115 checks；page_manager 等全过；`:8080` 空闲 |
| W4 `run_w4_tests.sh` | 0（14:16:30–14:19:16） | `test_w7_expert_sync: OK (721 checks)`、`test_predictor_bridge: OK (78 checks)` 等，`W4_TESTS: ALL PASSED`（check 数与 A 分支自述一致；B 分支因含 W9 新增用例为 802/500，属分支差异） |
| W7 sync `run_w7_sync_pipeline.sh` | 0（14:25:10–14:25:17） | **`W7_SYNC_PIPELINE PASS: checks=683 failures=0`**，KFD 空、无残留进程（7 秒为小 TU 增量编译+CPU 模拟 lane 用例，非跳过） |

### 5.2 W5 canonical（`run_w5_tests.sh`，14:19:16–14:25:10）：功能门全过；脚本 rc=1 仅卫生采样误报

功能输出（`$EV_A/w5/run.log` 与 `w5/artifacts/`）：

- `PASS: Qwen4 generated text matches .../cpu_base16.out`；`PASS: Qwen4 generated ids match baseline`；`qwen_baseline.diff` **0 行**；
- `PLUGIN_PATH_HARNESS_PASS ids=16 compute_ops=13900 w4_expert_plans=800 predictor_compared=6080 predictor_hits=3469 predictor_prefetch_loads=2016 qsa_queries=200 cpu_matvec_calls=0`；
- `W7_SYNC_OK {"tokens":20,"compute_waits":1600,"copy_waits":0,"wait_fallbacks":0,"boundary_syncs":20,"event_pool_created":21635,"event_pool_reused":16330,"event_pool_free":1,"events_live":323,"host_syncs":10629,"host_syncs_per_forward":531.45,"host_sync_reasons":[502,5640,20,0,4467,0,0,0]}`；
- `W5_STATS_OK {"predictor_compared":6080,"predictor_hits":3469,"prefetch_loads":2016,"prefetch_hits_strict":472,"prediction_hits_resident":6675,"demand_hits":4911,"demand_loads":1489,"evictions":11,...}`；
- MTP：`PASS: MTP process exited 0`；`W5_MTP_GPU_OK {"layer":40,"sid":0,"pools":"session","committed":24,"shadow":0,"ec_slots":62,"events_live_snapshot":271,"cleanup_events_live":140}`；`W5_MTP_STATS_OK` rounds=10、accepted=7、acceptance 0.70、ids 一致；`qwen_mtp_baseline.diff` **0 行**。

**rc=1 归因（已排除候选缺陷与并发）**：

1. 失败仅来自脚本卫生段 `run_w5_tests.sh:167-176`：GPU 块结束后**单次** `rocm-smi` 读到 `VRAM Total Used = 5,473,456,128 B`，超过 88,506,368+256MiB 阈值 → `RUN_RC=1`；
2. 同一脚本随后的 `rocm-smi --showpids` 即报 `No KFD PIDs currently running`，且无 engine 进程、`:8080` 空闲；
3. D 驱动在该阶段退出后数秒的卫生快照 `hygiene/after_w5.txt`（14:25 后）为 **90,603,520 B / KFD `[]` / no-engine**；其后 w7sync、device_act、harness 各阶段 before/after 全部 90,603,520 B；
4. 当时无其他线 GPU 进程：B 线 `/tmp/c2_w5_async.log` 最后写入 14:16（`W5_TESTS: ALL PASSED`），14:24–14:25 `ps` 无 w4-expert/engine 进程；
5. 同机 device_act 脚本因带 10×4s settle 轮询（`run_w7_device_act.sh` 卫生段），其两次运行均 `VRAM before=after=90,603,520`。

判定：引擎退出后驱动 VRAM 异步释放造成的单次采样窗口误报，**不是泄漏、不是 A 代码回归**（W5 脚本卫生逻辑在 main 即存在，E 线同脚本同构）。

**干净复测（`/tmp/a3_rerun_w5.sh`，14:30:36–14:36:55，`$EV_A/w5_rerun/`）：`exit=0`、`W5_TESTS: ALL PASSED`**。功能标记与首跑逐项一致：`PASS: generated text/ids matches baseline`；`W7_SYNC_OK tokens20/compute_waits1600/boundary_syncs20/events_live323/host_syncs10629/per_fwd531.45/reasons[502,5640,20,0,4467,0,0,0]`（event_pool_created 21629/reused 16336 为池周转的运行间正常抖动，host_syncs/events 不变）；`W5_STATS_OK compared6080/hits3469/prefetch_loads2016/strict472/prediction6675/demand_hits4911/demand_loads1489/evictions11`；`PLUGIN_PATH_HARNESS_PASS ids=16`；MTP `W5_MTP_GPU_OK committed24/shadow0/ec_slots62/events271/cleanup140`、`W5_MTP_STATS_OK rounds10/accepted7/ids 一致`。复测脚本自身即时卫生采样 328,572,928 B（< 脚本阈值 356,941,824 B，故 rc=0），驱动 settle 轮询第 1 次（14:36:55）即 `vram=90603520 kfd=0`，`hygiene/final.txt`=`90,603,520 B / :8080-free`。首跑 rc=1 确认为采样时序假阴性，闭环。

### 5.3 device_act 双口径对拍（`run_w7_device_act.sh`，rc=0，`DEVICE_ACT_OK` + `DEVICE_ACT_RUNNER_OK`）

同一模型/ids 各跑一次 `SI_W7_DEVICE_ACT=0/1`，checker 23 项断言全过；ids/text 与权威基线一致：

| 指标 | 默认（=0） | DEVICE_ACT=1 | 差值 |
|---|---:|---:|---:|
| `runtime.gpu.host_syncs` | **10,629** | **9,029** | **−1,600** |
| host_boundaries | 5,660 | 4,060 | −1,600 |
| chain_reason（CHAIN 桶） | 5,640 | 4,040 | −1,600 |
| token_reason | 20 | 20 | 0 |
| demand_reason | 4,467 | 4,467 | 0 |
| other_reason | 502 | 502 | 0 |
| `gpu.h2d_bytes` | 10,011,425,608 | 9,907,033,928 | −104,391,680 |
| `gpu.d2h_bytes` | 1,464,034,080 | 1,412,234,720 | −51,799,360 |
| copy_ops | 33,060 | 25,060 | −8,000 |
| `events_live`（runtime） | 323 | 323 | 0 |
| 专家 H2D bytes | 7,308,361,728 | 7,308,361,728 | 0 |
| demand_hits / demand_loads | 4,911 / 1,489 | 4,911 / 1,489 | 0 |
| prefetch_hits / loads | 472 / 2,016 | 472 / 2,016 | 0 |
| prediction_hits | 6,675 | 6,675 | 0 |
| evictions | 11 | 11 | 0 |
| slot_map_uploads / w4 plans/launches | 800 / 800 / 800 | 同 | 0 |
| slots_per_layer / total_slots | 102 / 4,080 | 102 / 4,080 | 0 |
| `expert_schedule_parity` | true | true | — |

专家调度 14 项计数逐项相等（`def_stats.json`/`dev_stats.json` 已归档 `device_act/artifacts/`），证明设备驻留只改搬运/同步边界、不改调度决策；VRAM before=after=90,603,520 B，KFD 空、`:8080` 空闲。

### 5.4 D harness 三门（`run_perf.sh --capacity-gate --async-gate`，`$EV_A/harness/`）

- **`gate_capacity` = PASS（exit 0）**，13 行全 PASS：
  - 物理 VRAM 峰值 **11.347 GiB**（probe n=17，peak 12,184,190,976 B=11,619.8 MiB，限 14 GiB）；
  - cleanup `events_live` 斜率 **+0.0000/token**、恒为 140（N=1/8/20/32/36 五组）；
  - 专家池硬顶：120 pools × 102 slots，`max_total=12,764@n36`，逐池 ≤102；lease 结构性上限 12,764 ≤ 13,224（expert 12,240 + 非专家余量）；末段填充斜率观察项 PASS（未判泄漏）；
  - canonical 3 次重复 ids cross-rep=same、vs expected=match；套件后 VRAM **delta=0 B（0.0 MiB）**；decode 时延中位 436.1 ms（old_w6 对比 +0.6%）。
- **`gate_async` = FAIL（exit 2）**：唯一 FAIL 行为 **P0×3 存量**（`expert_slot_pool.cpp:311`、`expert_cache.cpp:116`、`expert_cache.cpp:144`）；其余为 WARN：P1×21 清单、P2×14 清单、MTP ASYNC-008×14/009×6（opt-in）、decode host_syncs/token 因缺 `async.host_syncs_decode` 分口径遥测判 UNKNOWN（粗上界 708.6/token，含 prefill，不得据此判达标）、demand_miss/eviction/predictor 埋点缺失 WARN。**无本 PR 新增 P0/P1 FAIL 行**。
- **`gate_old_w6` = FAIL（exit 2，预期且与 A 无关）**：仅两行 FAIL——"VRAM 峰值 cur=9.798e9"、"cleanup 残留 lease cur=1.108e4"，与 B 线 c1cc30e 同门 JSON 的 FAIL 行**数值逐字相同**（冻结 `04408ad` 旧阈值/旧 lease 口径过期）；其余对比行全 PASS（host_syncs/fwd 2396→531.5，−77.8%；H2D/fwd +0.1%；D2H/fwd −3.8%；demand load/fwd −52.9%）。

### 5.5 测后卫生

驱动每阶段快照 `hygiene/after_*.txt`：W1–W4、W5（脚本误报后数秒）、w7sync、device_act、harness 后均为 `VRAM 90,603,520 B / KFD [] / :8080 free / no-engine`；harness 自身 `vram_after=90,603,520 B`、`residual=[]`、probe 后 delta=0。未启动 llama-server。

---

## 6. before/after 指标汇总与口径归因（D 独立实测）

| 指标（canonical t16，3 次中位） | a7c2 冻结基线 | A 0aa3b0b 实测 | 说明 |
|---|---:|---:|---|
| `gpu.host_syncs`（全口径计数） | 42,589 | **10,629** | W7 统一管线把 MoE map/assign 等宿主同步改为 compute-stream 事件等待 + 设备驻留链；**计数口径随架构变化，不能直接当作"同步调用减少 75%"的同构对比**；A 自带受控对比为 device_act 默认 10,629→ON 9,029（同口径 −1,600） |
| host_syncs / forward | — | 531.45 | checker 上限 700 断言通过；阶段目标 ≤1/token 尚未达到（A 已声明） |
| `events_live`（stats / cleanup） | 323 / 140 | **323 / 140** | 与基线一致；cleanup 随 N 恒定 140 |
| H2D bytes | 10,093,243,208 | 10,011,425,608 | −0.8%（canonical）；device_act ON 再降 104 MB |
| D2H bytes | 1,521,224,480 | 1,464,034,080 | −3.8% |
| expert H2D bytes | — | 7,308,361,728 | device_act 两口径相同（调度不变） |
| `memory_peak_bytes` | 9,798,181,836 | 9,798,372,396 | +190,560 B（<0.002%，噪声级） |
| 物理 VRAM 峰值 | B 实测 11.347 GiB | **11.347 GiB** | 同负载同卡，一致 |
| decode TPS（中位/池化） | — | 2.293 / 2.303 | A 自述 2.24–2.30，无显著提速；sync 数下降未转化为 TPS（多数等待本就等已完成事件），A 诚实披露 |
| ids / text sha256 | `264a18a0c0e4c3ef` | 一致（3 次重复 + MTP + device_act×2） | 确定性通过 |

---

## 7. 缺陷与遗留清单（file:line 以 `0aa3b0b` 树为准）

### 7.1 P0（存量，阶段 3 清零；不阻断本 PR，Main 已对同源债务接受 C1 分期）

1. `engine/expert_slot_pool.cpp:311` ASYNC-001 demand 分支 `be_->eventSync(ev)`（issueExpertLoad demand=true）。
2. `engine/expert_cache.cpp:116` ASYNC-002 evictSlot lambda 内 host drain（B 分支 `7205b43` 已修复，待 B 合并；A 合并顺序在前时仍存在）。
3. `engine/expert_cache.cpp:144` ASYNC-001 planLayer demand-pin Loading drain。

### 7.2 本 PR 引入的 P1：无

P1×21 全部为 C 带入的 ASYNC-008×14（opt-in MTP GPU）与存量 ASYNC-003×5/004×2，非 A 新增阻塞。

### 7.3 P2 / 技术债（不阻断）

- ASYNC-007×7、ASYNC-009×6 专家子系统/MTP teardown 清单；
- async 门缺 `async.host_syncs_decode`、demand_miss/eviction/predictor 分口径遥测，decode/token 只能给粗上界（708.6）；
- `check_w5_stats.py:165-166`：`gpu_chain.sync_pipeline` 块缺失时仅打印 `W7_SYNC_INFO` 不 FAIL（旧二进制兼容设计；本候选块存在且断言全过，属潜在弱化点，建议未来对"新二进制 + 缺块"改为 FAIL）。

### 7.4 P3 文档/工具/效率小问题（不阻断）

- `qwen4_mtp_gpu.cpp:392` 与 `qwen4_mtp_gpu_moe.cpp:69` 重复 H2D、`moe_gpu` 的 `:81` D2H 结果被丢弃（§3.4，opt-in 路径，建议 M1/M2 收口）；
- `run_w5_tests.sh:167-176` VRAM 卫生单次采样无 settle 轮询，本次造成 rc=1 误报，建议对齐 `run_w7_device_act.sh` 的 10×4s 轮询；
- PR body 复审提示 HEAD 仍写 `94ab938`，应更新为 `0aa3b0b`；
- D harness 对 A 架构性 host_syncs 口径变化缺少分口径基线（容量门不比对该计数，故 PASS；async 门 decode 行 UNKNOWN），建议阶段 3 补 decode 作用域计数器后再做同构回归。

---

## 8. 与 PR body / A 自测数据的一致性核对

| A body 自述 | D 独立实测 | 结论 |
|---|---|---|
| 默认 host_syncs=10629，reasons `[502,5640,20,0,4467,0,0,0]`，events=323，compute_waits=1600，boundary=20 | W5 `W7_SYNC_OK` 与 device_act def 完全一致 | ✅ |
| DEVICE_ACT=1 host_syncs=9029（−1600，CHAIN 5640→4040） | 9029 / 4040，H2D/D2H/copy_ops 差值一致 | ✅ |
| 14 项 expert 计数两口径相同 | 逐项相等（§5.3） | ✅ |
| W7 单测 683 checks | `checks=683 failures=0` | ✅ |
| MTP smoke committed24/shadow0/slots62/cleanup140 | `W5_MTP_GPU_OK` 完全一致 | ✅ |
| W5 含 `--mtp-gpu`、W7 sync 683、device_act 默认/ON rc0 | 全部复现；首跑卫生采样误报 rc1，干净复测 rc0 ALL PASSED（§5.2） | ✅ |
| TPS 2.24–2.30、无显著提速 | 2.293 中位 / 2.303 池化 | ✅ 诚实披露 |
| MERGEABLE/CLEAN，31 files +3060/−363 | gh 实时一致 | ✅ |

---

## 9. 复现命令与证据索引

```bash
# 隔离树（只读候选）
git worktree add /home/wpp/si-wt/gpu-audit/.review-a3 0aa3b0b061778fb51883d55eec5f4eaa633088cb
# 静态（D 当前检查器；对 A 树语义结果 38=P0×3/P1×21/P2×14）
python3 engine/tests/perf/check_async_blocking.py --repo .review-a3 \
  --json-out $EV_A/a3_static.json --md-out $EV_A/a3_static.md
# 套件（脚本自 flock -w 3600；勿外层套 flock）
bash engine/tests/run_w1_tests.sh && bash engine/tests/run_w2_tests.sh && \
bash engine/tests/run_w3_tests.sh && bash engine/tests/run_w4_tests.sh && \
bash engine/tests/run_w5_tests.sh
bash engine/tests/run_w7_sync_pipeline.sh
bash engine/tests/run_w7_device_act.sh
bash engine/tests/perf/run_perf.sh --capacity-gate --async-gate \
  --capacity-check engine/tests/perf/baselines/a7c2f36_fresh_metrics.json \
  --check engine/tests/perf/baselines/04408ad_fresh_metrics.json \
  --async-static-json $EV_A/a3_static.json --async-repo .review-a3 \
  --async-baseline engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \
  --out $EV_A/harness
```

证据：`$EV_A/`（`pr3_view.json`、`pr3_body.md`、`a3_static.{json,md}`、`build.log/build2.log`、`w1..w5/w7sync/device_act/harness/` 各 `run.log`+`exit`、`w5/artifacts/`、`device_act/artifacts/`、`harness/gate_*.{json,md}` 与 `metrics.json`、`hygiene/`）。
