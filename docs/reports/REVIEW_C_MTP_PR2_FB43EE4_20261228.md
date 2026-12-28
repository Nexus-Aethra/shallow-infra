# C 线 PR #2（`gpu/mtp-gpu` → `main`）增量独立复审报告（D 线 gpu/gpu-audit）

- 复审人：D 线独立审核 Agent（`s_000qvVYVupk`），只读候选；不 push、不 merge main、不改其他 worktree。
- 复审时间：2026-12-28 13:00–13:15 CST（UTC+8）。
- PR：<https://github.com/Nexus-Aethra/shallow-infra/pull/2>（OPEN，`mergeable=MERGEABLE`，`mergeStateStatus=CLEAN`，base `main`）。
- **复审 commit（PR HEAD，已用 `gh pr view` 实时核对）：`fb43ee4725a7c6f39ecb54fbf89e3347b63ef199`**。
- base：`a7c2f360285a9a3200d52290845e7614f2fe26f6`（= 本地 main HEAD，无漂移）。
- PR 规模：5 commits，**17 files，+2754/−40**（`gh` 与本地 `git diff --stat a7c2f36..fb43ee4` 完全一致）。
- 前序结论：阶段 2 代码提交 `c664f45` 已由 D 判定 **GO（限定 opt-in）**，见 `REVIEW_C_MTP_STAGE2_20261228.md`（D 提交 `19f6a0c`，检查器 `a110693`）。本次仅增量复审 `1a4520d`（盘点文档）与 `fb43ee4`（M0 去 sync），并在最新 HEAD 独立重跑全套实测。
- 隔离树：`/home/wpp/si-wt/gpu-audit/.review-c`（detached `fb43ee4`，只读候选；D harness 经 `git archive HEAD engine/tests/perf | tar -x` 复制，属 untracked 审核工具，不计入候选）；另有 `.review-c0`（detached `c664f45`）仅用于静态计数差分。

---

## 1. 最终结论

# ✅ GO（维持「默认 `SI_MTP_GPU=cpu`、opt-in」限定；PR #2 可由 Main 按依赖顺序合并）

- **增量提交无 P0、无 P1 阻断缺陷**。`fb43ee4` 的 M0 改动（map/assignment 两处宿主 `gpu_event_sync` → 计算流设备侧 `gpu_event_wait_compute`）流序与事件生命周期安全、失败 fail-closed、仅改 C 自有新文件、默认路径不实例化适配器。
- 最新 HEAD 独立实测：**13 场景套件 RC=0 `MTP_GPU_TESTS: ALL PASSED`**；canonical `run_w5_tests.sh` **RC=0 `W5_TESTS: ALL PASSED`**（含 `W5_MTP_GPU_OK` 冒烟，canonical 计数与 a7c2 冻结基线逐项相同）；ids/COW/events=140/spread=0/VRAM delta=0/卫生全部符合。
- 静态检查器（gpu-audit 当前版，ASYNC-001..009）：**84 → 82 findings（P0=3 不变，P1=67→65，P2=14）；ASYNC-008 15→13、ASYNC-009=6 不变**，与 PR body §5 声明逐项一致。
- PR body §8 对 **G1（P3 session epoch）/ G2（P2：embedded 多会话启用前必须补真实 destroySession→重建集成测试）/ M1–M4** 的遗留登记诚实、与代码和 D 前序报告一致。**G2 不是本 PR（单会话 opt-in）的合并阻断，但在 embedded 多会话场景启用 GPU MTP 前必须关闭**；Main 合并时必须保留默认关闭。
- 非阻断 P3 流程/文档项见 §7（含盘点文档 3 处「14 场景」与当前脚本实际 13 次 engine 调用不一致的笔误）。

**双 verdict 提醒（沿用上一份报告）**：本 GO 仅覆盖 C 候选自身的正确性/生命周期/测试/可观测性与 M0 增量；阶段 3 真异步总门对该树仍为 **FAIL（P0×3 为 a7c2 既有 trunk 阻塞链，归属 B 线阶段 3；C 自有 ASYNC-008×13 为阶段 3 待办，M1/M2 路线已登记）**，两者不得混用。

---

## 2. PR 元数据、提交结构与 diff 合理性

`gh pr view 2 --json`（2026-12-28 13:0x 实时）：

| 项 | 值 |
|---|---|
| state / mergeable / mergeStateStatus | OPEN / MERGEABLE / **CLEAN** |
| headRefOid | `fb43ee4725a7c6f39ecb54fbf89e3347b63ef199` |
| baseRefName | `main`（`a7c2f36`） |
| commits | `f8ac7d5`（阶段2 迁移）、`4904dee`（W8 修复）、`c664f45`（测试/指标）、`1a4520d`（盘点文档）、`fb43ee4`（M0） |
| files / +/- | 17 files / +2754 / −40 |

文件清单（`gh pr view --json files`）与本地 diff 完全对应：

- 新增 C 自有：`engine/qwen4_mtp_gpu.cpp`(654)、`qwen4_mtp_gpu.hpp`(83)、`qwen4_mtp_gpu_internal.hpp`(191)、`qwen4_mtp_gpu_moe.cpp`(88)、`qwen4_mtp_gpu_qsa.cpp`(206)、`engine/tests/run_mtp_gpu_tests.sh`(281)、`run_mtp_perf_sweep.sh`(173)、`check_mtp_gpu_alignment.py`(347)、`docs/reports/STAGE3_KERNEL_FUSION_INVENTORY.md`(440)。
- 既有文件集成/测试增强：`main.cpp`(+71/−7)、`qwen4.cpp`(+4)、`qwen4.hpp`(+20/−7)、`qwen4_impl.cpp`(+4)、`qwen4_impl.hpp`(+25/−9)、`qwen4_mtp.cpp`(+134/−15)、`check_w5_stats.py`(+31)、`run_w5_tests.sh`(+2/−2)。
- 卫生核查：`git diff --name-only a7c2f36 fb43ee4` 中**无** `docs/SSH.md`、`*.so`、`build/`、`__pycache__`、`*.o` 等产物或敏感文件。

增量两提交范围：

- `1a4520d`：仅新增 `docs/reports/STAGE3_KERNEL_FUSION_INVENTORY.md`（440 行，F1–F12/U1–U10/MB-0..7/M0–M5/D 门 schema 对接），无代码改动。
- `fb43ee4`：仅改 `engine/qwen4_mtp_gpu_moe.cpp`（+30/−13），**未触碰任何 trunk/共享文件**（与 PR body §2 声明一致）。

`check_w5_stats.py` +31 行为**增强断言而非弱化**：新增 `gpu_shadow_forwards/gpu_committed_forwards` 非负校验；仅当 `SI_W5_EXPECT_MTP_GPU=1`（`run_w5_tests.sh` 的 `--mtp-gpu` 冒烟显式设置）时要求 `gpu_enabled==1`、`mtp_gpu` 对象存在、`session_valid is True`、`session_invalidations==0`、`ec.assignment_uploads>0` 并打印 `W5_MTP_GPU_OK`；默认 canonical 调用（不带 `--mtp-gpu`）走 `INFO` 分支，旧断言全部保留。`run_w5_tests.sh` 仅把 MTP 冒烟的 `--mtp` 改为 `--mtp --mtp-gpu` 并给 checker 加环境变量（+2/−2），canonical W5 主流程未改。

---

## 3. `fb43ee4` M0 代码与事件生命周期复审（行号为 `fb43ee4` 树，已用 `git show fb43ee4:<file>` 复核）

### 3.1 改动内容

`engine/qwen4_mtp_gpu_moe.cpp` 的 `moe_gpu()` 中，slot_map / assignment 上传事件由宿主阻塞等待改为计算流设备侧依赖：

- `qwen4_mtp_gpu_moe.cpp:42-44`：`map_event = ec->flushSlotMapAsync(mtp_il)`；非 0 时 `gpu_event_wait_compute(g, map_event)`，失败 `throw`（fail-closed，不静默 launch）。
- `qwen4_mtp_gpu_moe.cpp:45-47`：`assign_event = ec->assignmentEvent(mtp_il)`；同样 `gpu_event_wait_compute` + 失败 throw。
- 旧代码为两处 `gpu_event_sync`（宿主阻塞），对应静态规则 ASYNC-008 位点消除 2 个。

### 3.2 流序与竞态分析（D 独立判断）

1. **跨流依赖成立**：slot_map/assignment 的 H2D 上传入队在 copy 流（`flushSlotMapAsync`/`setAssignmentsHost` 路径），grouped MoE kernel 在 compute 流发射（`qwen4_mtp_gpu_moe.cpp:75` `gpu_moe_grouped`）。`gpu_event_wait_compute`（`engine/gpu_hip.cpp:383-389`）是薄封装：`si_hip_gfx906_stream_wait_event(h->compute_stream, ev)`，把等待入队到 compute 流，宿主不阻塞。compute 流顺序保证 grouped kernel 读到上传完成后的 slot_map/assignment；`buildMoeArgs`/`gpu_moe_grouped` 不 host 读这两块内容，无宿主数据竞争。
2. **事件所有权与释放安全**：C 树基于 `a7c2f36`，**没有 A 线的事件池**（`gpu_hip.cpp` 池化与 `stream_waited` 泛化是 A 线 d952e14 内容，C 未合入）。map/assign 事件由适配器私有 `ExpertCache` 的双缓冲槽位持有，C 适配器不 release；双缓冲轮换时旧目标事件在再次使用前由 EC 既有 drain/release 逻辑处理。且本函数在 grouped kernel 之后仍保留宿主边界 `gpu_compute_sync(g)`（`qwen4_mtp_gpu_moe.cpp:78`）与 `gpu_d2h_sync`（`:81`），下一 draft step 的槽位轮换发生在该边界之后；HIP 对仍有 pending stream-wait 的 event 执行 `hipEventDestroy` 时由运行时延迟到等待完成，不会 UAF。
3. **不触发 A d952e14 那类回收竞态**：A 的修复针对「copy-stream wait 引用过的池化事件在释放时只 destroy 不回池、可能被复用」；M0 新增的是 **compute 流** wait（与 QSA block-table 事件 `qwen4_mtp_gpu_qsa.cpp:20-24` 既有模式相同），不涉及 copy-stream wait 方向，也不经过池化回收路径。
4. **失败语义**：事件句柄未知（`events.find` 失败）或 `stream_wait_event` 返回非 0 时 wrapper 返回 false，调用方 throw，不会带未排序依赖发射 kernel。
5. **默认路径零影响**：M0 仅存在于 C 私有 GPU 适配器编译单元；适配器只在 `SI_MTP_GPU` 非 `cpu`（`1|auto|ab`）时实例化（`engine/qwen4_mtp.cpp:26` env 解析，默认 `cpu`）。不设置环境变量时不创建适配器、不调用上述代码。

### 3.3 残留同步点（M0 明确不消除，阶段 3 待办）

`moe_gpu()` 仍有 ASYNC-008 4 处：`:66` `ec->waitForCompute(mtp_il)`（happy path 为设备侧 wait，仅后端失败时 fail-closed `eventSync`）、`:69` `gpu_h2d_sync(moe_x)`、`:78` `gpu_compute_sync`（grouped 后宿主栅栏）、`:81` `gpu_d2h_sync(moe_out)`；另有 QSA 9 处（`qwen4_mtp_gpu_qsa.cpp:18,57,58,59,74,75,187,190,194`）。这与文档 §M0「不宣称 TPS 提升、剩余栅栏归 M1/M2/B 异步 demand 接口」的诚实边界一致。

> P3 分类精度（非本 PR 引入、不阻断）：`moe.cpp:66` 的 `waitForCompute` 内部若走 fail-closed `eventSync`，在 A 线 `SyncReasonScope` 统计下可能被记到外层 `MOE_ASSIGN`/调用方 scope；C 自有 `mtp_gpu` 子对象统计不受影响，建议阶段 3 与 A 线 reason 分类一起清理。

---

## 4. 异步静态扫描复核（D 当前版检查器，schema `shallow-infra-async-static/v1`）

命令：`python3 engine/tests/perf/check_async_blocking.py --repo .review-c --json-out ...`（在 gpu-audit HEAD 工作区运行，扫描目标为隔离树）。

| 树 | total | P0 | P1 | P2 | ASYNC-008 | ASYNC-009 |
|---|---:|---:|---:|---:|---:|---:|
| `c664f45`（M0 前，`.review-c0`） | **84** | 3 | 67 | 14 | 15 | 6 |
| `fb43ee4`（PR HEAD，`.review-c`） | **82** | 3 | **65** | 14 | **13** | 6 |
| 差分 | −2 | 0 | −2 | 0 | **−2** | 0 |

- 差分恰为 `fb43ee4` 消除的 2 个 ASYNC-008（旧 `moe.cpp:34/37` → 新 `:43/:46` 设备 wait），与 PR body §5「84→82、008 15→13、009=6 不变」完全一致。
- **P0×3 为 a7c2 既有 trunk 阻塞链，非本 PR 引入**，行号在 C 树为 `engine/expert_slot_pool.cpp:311`（legacy issueExpertLoad demand 三矩阵 eventSync+poll）、`engine/expert_cache.cpp:116`（evictSlot fail-closed eventSync）、`engine/expert_cache.cpp:144`（planLayer demand-pin 排空旧块）；归属 B 线阶段 3（A 线 d952e14 树同位置为 311/116/144；B 线 a73f312 因 W9B 改动行号漂移到 391/175/244，属同一组缺陷）。
- ASYNC-009×6 全部为有意保留的 teardown/init/rollback 排空：`qwen4_mtp_gpu.cpp:24`（`allocZero` 初始化）、`:278,:279,:282,:283`（`release()` compute/copy 双 drain 与私有事件释放，W8-03）、`:425`（`truncate_to` 回滚排空）。
- ASYNC-008×13 位点：`qwen4_mtp_gpu_moe.cpp:66,69,78,81`（4）+ `qwen4_mtp_gpu_qsa.cpp:18,57,58,59,74,75,187,190,194`（9），与 PR body §8「QSA 9 / MoE 4」一致。
- 说明：D harness 经 `git archive` 复制进隔离树，检查器 `untracked_count` 会包含这些审核工具文件；它们不在候选提交内，不影响 findings 行号与计数。

---

## 5. 独立 GPU 实测（`flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；未启动 llama-server）

固定负载：模型 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`（2 分片 Q4_K_XL）+ `configs/qwen4-35b-a3b.json`；`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu`；EXPECTED_IDS=`11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`；5 prefill + 15 decode = 20 forward。

### 5.1 `engine/tests/run_mtp_gpu_tests.sh`：RC=0，`MTP_GPU_TESTS: ALL PASSED`（13:01:21–13:06:55）

脚本自带 build + `flock` 自锁重入；D 驱动外层不再套 flock。日志：证据目录 `mtp13/run.log`，逐场景 JSON/CSV 存 `mtp13/artifacts/`（14 个文件）。

**13 次 engine 调用 = ab×1 + gpu_d1..4×4 + cpu_d1..4×4 + fault×3 + reset×1**（`run_mtp_gpu_tests.sh:136-188`；events/slope checker 为附加断言，不是 engine 场景）。

| 场景 | rc | 独立复核结果 |
|---|---:|---|
| ab（`SI_MTP_GPU=ab`，GPU shadow + 权威 CPU） | 0 | `worst_cos=1.00000000`、`worst_max_abs=1.657010e-05`、`argmax_match=28/28=1.0000`；checker `summary OK steps=28` |
| gpu_d1 | 0 | ids 全等于 EXPECTED_IDS；COW `tentative_begins=100/rollbacks=30`；cleanup events_live=140 |
| gpu_d2 | 0 | ids 一致；COW `150/50`；events=140 |
| gpu_d3 | 0 | ids 一致；COW `170/70`；events=140 |
| gpu_d4 | 0 | ids 一致；COW `170/60`；events=140 |
| cpu_d1..d4（`SI_MTP_GPU=0` 对照） | 0 | ids 一致；COW 与同 D GPU 行逐项相同（100/30、150/50、170/70、170/60） |
| fault_init（`FAULT=init`，auto） | 0 | 回退 CPU 重放，ids 一致；perf 表 `gpu_enabled=0` |
| fault_session（`FAULT=session`） | 0 | 同上；日志命中 `session invalidated`（脚本 `:167` 强制 grep） |
| fault_step（`FAULT=step AFTER=2`） | 0 | 同上；日志命中 `disabling GPU MTP`（`:174` 强制 grep） |
| reset_check（`--mtp-reset-check`，`SI_MTP_GPU=1`） | 0 | `[mtp-reset-check] PASS`；两代会话 COW `300/100`；cleanup events=140；perf 表 session 计数 56（reset 代际重建） |

事件生命周期 checker（W8-04）：

- `events gpu_d1..d4` 四次均 `PASS: no meaningful cleanup events_live delta`，`cleanup_events_live=140`（gpu 与 cpu 对照同值）。
- `slope`：`spread=0 (tol 16)`，`PASS: events_live is flat across D (no per-draft-step leak)`。
- 运行期快照（`gpu_d1.json`）：`mtp_gpu.gpu_events_live=271`（会话内 EC/PM 私有事件存活数），`cleanup.gpu.events_live=140`（释放后回到全局基线），二者口径不同，不矛盾。

套件内计时表（`build/mtp-gpu-tests/perf_table.csv` 原样归档；**口径为套件内 `mtp_ms/target_ms/wall_ms`，非 canonical W5 `[gen-full]`，仅作无回归旁证，不据此给 TPS 结论**）：

| run | D | accepted/ proposed | accept rate | mtp_ms(GPU/CPU) | wall_ms | gpu_forwards | cleanup events |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpu_d1 | 1 | 7/10 | .700 | **327.4** | 11606.6 | 24 committed | 140 |
| gpu_d2 | 2 | 10/16 | .625 | 344.2 | 12774.3 | 28 | 140 |
| gpu_d3 | 3 | 10/24 | .417 | 437.1 | 13614.0 | 36 | 140 |
| gpu_d4 | 4 | 11/28 | .393 | 469.8 | 13436.9 | 39 | 140 |
| cpu_d1 | 1 | 7/10 | .700 | 2988.8 | 14339.7 | 0 | 140 |
| cpu_d2 | 2 | 10/16 | .625 | 505.0 | 13001.8 | 0 | 140 |
| cpu_d3 | 3 | 10/24 | .417 | 714.0 | 13984.8 | 0 | 140 |
| cpu_d4 | 4 | 11/28 | .393 | 633.5 | 13481.8 | 0 | 140 |
| fault_init/session/step | 2 | 10/16 | .625 | 610.9/718.6/592.2 | 13409.0/13320.0/13073.7 | 0（已回退） | 140 |
| reset_check | 2 | 10/16 | .625 | 286.8 | 22602.6（含两代会话） | 56 | 140 |
| ab | 2 | 10/16 | .625 | 4346.0（shadow 双跑） | 16993.8 | 28 shadow/0 committed | 140 |

> 说明：套件内 `cpu_d1` 的 mtp_ms 显著高于 cpu_d2..4（疑似首个 CPU MTP 实例化/计时口径包含一次性开销），GPU 列与 CPU 列在 D2..4 的比值不能直接当作加速比；PR body §7 的 9.8–12.1× 来自 canonical W5 同口径对照（前序 D 报告 §5.3 已核），本增量复审不重新推导该比值。端到端 wall 方向与 PR 声明一致：低接受率下 GPU draft 不带来提速（gpu_d1 wall 11606.6ms vs 前序 canonical 非 MTP 9055.9ms，+28% 量级；该对照为跨套件口径，仅作方向确认），故默认关闭正确。

### 5.2 `engine/tests/run_w5_tests.sh`：RC=0，`W5_TESTS: ALL PASSED`（13:09–13:12:55）

日志：证据目录 `w5/run.log`（`w5/exit=0`），stats 与构建日志存 `w5/artifacts/`。

- canonical W5 主跑（默认 `SI_MTP_GPU=cpu`，不带 `--mtp-gpu`）：ids/text 与固定负载一致；紧凑 schema `runtime.gpu`：**host_syncs=42589、events_live=323、h2d_bytes=10,093,243,208、d2h_bytes=1,521,224,480**；`cleanup.gpu.events_live=140`。四项计数与 D 线冻结基线 `a7c2f36_fresh_metrics.json` **逐项相同**（42589/323/10,093,243,208/1,521,224,480），证明 M0 与 C 集成挂钩对默认路径零计数回归；专家计数 demand_loads=1489/demand_hits=4911/prefetch_hits=472/prefetch_loads=2016/evictions=11、expert h2d=7,308,361,728 B 亦与 a7c2 一致。
- 插件路径 harness：`PLUGIN_PATH_HARNESS_PASS ids=16 compute_ops=10860 w4_expert_plans=800 predictor_compared=6080 ...`。
- 显式 `--mtp-gpu` MTP 冒烟（`SI_W5_EXPECT_MTP_GPU=1`）：**`W5_MTP_GPU_OK {"layer": 40, "sid": 0, "pools": "session", "committed": 24, "shadow": 0, "ec_slots": 62, "events_live_snapshot": 271, "cleanup_events_live": 140}`**；`qwen_mtp_stats_out.json` 复核 `mtp.gpu_enabled=1`、`gpu_forwards=24`、`mtp_gpu.session_valid=true`、`session_invalidations=0`、`pools_source=session`、`sid=0`。
- 套件末尾卫生自检：`OK: no W5 engine/test process in .review-c`、`OK: :8080 not listening`、`OK: No KFD PIDs currently running`，随后 `W5_TESTS: ALL PASSED`。

### 5.3 测后卫生（驱动自动快照 `hygiene/00_before.txt`、`01_after_mtp13.txt`、`02_after_w5.txt`）

- 进入前（13:01:21）：VRAM Used **90,603,520 B**（稳定空闲基线；脚本名义 baseline 88,506,368 B，+2,097,152 B 为已知驱动保留偏移，容差 +256 MiB）；`/sys/class/kfd/kfd/proc` 空；`:8080` free；无 engine 进程。
- mtp13 后（13:06:55）：VRAM **90,603,520 B（delta=0）**；KFD 空；`:8080` free；no-engine。套件末尾自检同样输出 `OK: no residual mtp-gpu engine process`、`OK: no llama-server`、`OK: :8080 not listening`。
- W5 后（13:12:55，`hygiene/02_after_w5.txt`）：VRAM **90,603,520 B（全程 delta=0）**；KFD `[]`；`:8080 free`；no-engine。
- 三次快照（00_before / 01_after_mtp13 / 02_after_w5）VRAM 完全相同，无 KFD 残留、无监听端口、无本隔离树进程；未启动 llama-server。

---

## 6. 与 PR body / 前序 D 结论的一致性核对

1. §5 M0 静态数字（84→82、008 15→13、009=6、P0×3 归属）：**独立复算一致**（§4）。
2. §7 13 场景结果（cos/max_abs/argmax、D1..4 ids、COW 100/30·150/50·170/70·170/60、fault/reset、events=140/spread=0、VRAM 90,603,520→同值）：**独立复跑一致**；`worst_max_abs` 我测为 `1.657010e-05`，body 写 `1.7e-05` 为四舍五入，可接受。
3. §7 性能表（非 MTP 9055.9ms、gpu_d1 11525.7ms +27.3% 等）：与前序 D 报告 `19f6a0c` 记录的 canonical 同口径数据一致；本次套件内 wall 为另一口径（§5.1 注），未发现矛盾。PR 明确「不宣称端到端 TPS 提升、维持 opt-in」，诚实。
4. §8 遗留登记：G1（P3，`qwen4_mtp_gpu.cpp:455,473` 指针签名在同 sid destroy+create 且地址/容量复用时的盲区，建议单调 session epoch）、G2（P2，**embedded 多会话启用前阻断**：补真实 `destroySession`→重建集成用例 `--mtp-destroy-check`，现 `--mtp-reset-check` 只覆盖 `resetSession`、`fault=session` 为合成注入）、M1（设备投影链 `SI_MTP_GPU_DEVCHAIN` 默认 off）、M2（激活驻留/去逐段栅栏/PM waitCopies 提案）、M3/M4（等 B A2 与 A 设备 plan 接口冻结）均在 PR body 与盘点文档 §M0–M4、§9.3 中登记，范围与前序 D 报告 §1.3/§8 一致，未发现把阻断项伪装成已完成。
5. PR #2 未包含 A/B 线未冻结接口（未提前依赖 `flushSlotMapAsyncFenced`/`planLayerDevice`），与盘点文档 §9.1 协作约束一致；M0 仅用 C 树已有的 `gpu_event_wait_compute`。

---

## 7. 缺陷与遗留清单（file:line）

### 7.1 阻断缺陷（P0/P1）

**无。** 增量两提交未引入 P0/P1；`fb43ee4` 的事件等待改动经流序/生命周期/失败语义分析与实测（13 场景 + W5）验证安全。

### 7.2 非阻断项（P3 / 流程 / 范围限定）

1. **P3 文档计数不一致（本 PR 引入，建议后续 docs 提交更正）**：`docs/reports/STAGE3_KERNEL_FUSION_INVENTORY.md:53`、`:298`、`:341` 三处写「14 场景」，而当前 `engine/tests/run_mtp_gpu_tests.sh` 实际为 **13 次 engine 调用**（ab1+gpu4+cpu4+fault3+reset1，见 `:136-188`），PR body §7 也写 13。疑似早期脚本版本计数未同步；不影响测试有效性（脚本以全部断言通过为准，日志 `MTP_GPU_TESTS: ALL PASSED`）。
2. **G1（P3，已登记）**：同 `sid` destroy+create 且分配器复用 `SessionManager*`/借用池地址与容量时，`ensure_session()` 的指针+sid 签名存在盲区（`engine/qwen4_mtp_gpu.cpp:455,473` 附近）；建议 SessionManager 增加单调 session generation/epoch（仅 create/destroy 递增，`resetSession` 不递增）。
3. **G2（P2，范围限定：embedded 多会话启用前阻断，非本 PR 合并阻断；已登记）**：缺真实 `destroySession`→重建会话集成测试。当前 `--mtp-reset-check` 只覆盖 `resetSession`，`fault=session` 为合成注入。建议新增 `--mtp-destroy-check`（两代之间 `engine.reset()`+`destroySession`+`createSession`+`resetSession` 兜底 PM 表），`SI_MTP_GPU=auto` 下断言 ids、`session_invalidations=1`、`cleanup.events_live=140`、无 UAF。
4. **P3 checker 容差偏松（前序已提）**：`engine/tests/check_mtp_gpu_alignment.py` events slope `--tol 16` 相对 events_live=140 约 11%，建议在 13 场景稳定后收紧到个位数并保留 slope=0 硬断言。
5. **P3 可维护性（前序已提）**：`engine/qwen4_mtp_gpu.cpp` 654 行，超过 D 线 600 行软目标；建议 M1 拆 `qwen4_mtp_gpu_devchain.*` 时一并拆分。
6. **阶段 3 待办（非本 PR 范围）**：C 自有 ASYNC-008×13（QSA 9/MoE 4）与 ASYNC-009×6（有意 teardown 排空）；继承 trunk P0×3（`expert_slot_pool.cpp:311`、`expert_cache.cpp:116,144`，B 线阶段 3）。M0 不宣称 TPS 提升，端到端在低接受率下仍慢于纯贪心，**默认 `SI_MTP_GPU=cpu` 必须维持**。
7. **流程观察（不针对 C）**：A 线 PR #3（head `94ab938`）PR body 为空，建议补测试/遗留说明；D 线将在 A 复审报告中登记。

---

## 8. 复现命令与证据索引

复现（flock 串行；脚本自带锁重入，勿外层再套 flock 造成死锁）：

```bash
source /home/wpp/shallow-infra-p0/env.sh
cd /home/wpp/si-wt/gpu-audit/.review-c   # detached fb43ee4
flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c '
  bash engine/tests/run_mtp_gpu_tests.sh &&
  bash engine/tests/run_w5_tests.sh'
```

证据目录（D 线 gpu/gpu-audit，未跟踪审核产物随报告提交）：

`docs/reports/perf_runs/20261228_1300_fb43ee4_c_pr2_review/`

- `mtp13/run.log`、`mtp13/exit`（0）、`mtp13/artifacts/`（gpu/cpu/fault/reset/ab JSON、`perf_table.csv` 等 14 件）。
- `w5/run.log`、`w5/exit`（0）、`w5/artifacts/`（canonical 与 MTP 冒烟 stats JSON、W5 构建/运行日志、rocm_pids_after 等 12 件）。
- `hygiene/00_before.txt`、`01_after_mtp13.txt`、`02_after_w5.txt`。
- `c_static.json` / `c_static.md`（fb43ee4 当前检查器结果，82=3/65/14）、`c664f45_static.json`（84=3/67/14 差分基线）、`pr2_view.json`（`gh pr view 2` 原始 JSON，含 PR body）。

隔离 worktree 收尾：报告提交后执行 `git worktree remove --force .review-c .review-c0 && git worktree prune`（仅删 D 线自己的隔离树；候选工作树 `/home/wpp/si-wt/mtp-gpu` 不碰）。

---

## 9. 复审签署

- 复审：D 线独立审核 Agent（`s_000qvVYVupk`），全程只读候选代码；GPU 实测经 flock 串行，未启动 llama-server，未 push/merge main，未修改其他开发线 worktree。
- 结论：**✅ GO（opt-in 限定，默认关闭必须保留；G2 为 embedded 多会话启用前阻断项，非本 PR 合并阻断）**。
- 复审 commit：`fb43ee4725a7c6f39ecb54fbf89e3347b63ef199`（PR #2 HEAD，2026-12-28 13:0x `gh` 实时核对 MERGEABLE/CLEAN）。
