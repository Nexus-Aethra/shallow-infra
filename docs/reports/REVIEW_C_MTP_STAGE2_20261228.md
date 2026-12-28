# C 线 `gpu/mtp-gpu` MTP 阶段 2 候选独立复审报告（D 线 gpu/gpu-audit）

- 复审时间：2026-12-28 12:18–12:35（Asia/Shanghai）
- 复审人：D 线独立只读审核 agent（s_000qvVYVupk）
- 候选分支：`gpu/mtp-gpu`；复审基线 **`c664f45ced153479670c1d02c2bcd6b8edca9033`**
  （base `a7c2f36`；提交序列 `f8ac7d5` 主体 → `4904dee` W8-01..06 修复 → `c664f45` 测试/指标/sweep）
- 复审方式：只读代码审查 + 隔离 worktree 构建 + `flock -w 3600` 串行 GPU 实测 + 独立解析原始 JSON
- 复审 worktree：`/home/wpp/si-wt/gpu-audit/.review-mtp`（detached c664f45，测后已 `git worktree remove --force` + `prune`）
- 实测证据目录：`docs/reports/perf_runs/20261228_1224_c664f45_mtp_review/`（108 文件，含两套 D harness OUT_ROOT、C 套件 13 run 原始 JSON、驱动日志、异步扫描 v1/v2）

> 范围声明：本报告只覆盖提交 `c664f45`。复审期间 C 分支 HEAD 前进到
> **`1a4520d`（docs-only，440 行 STAGE3_KERNEL_FUSION_INVENTORY.md）**，且 C 工作树仍有
> **未提交** `engine/qwen4_mtp_gpu_moe.cpp` 修改（W9-C M0：把 `moe_gpu` 内 2 处
> `gpu_event_sync` 改为设备侧 `gpu_event_wait_compute`）。该提交与未提交改动**均不在本次
> 复审/实测范围**；实测二进制构建于 12:16（早于 12:18 的工作树漂移），等价干净 c664f45。
> 建议对 `1a4520d` + W9-C M0 另起增量复审。

---

## 1. 结论（双 verdict，请勿混用）

### 1.1 C 候选自身范围（MTP 阶段 2：正确性 / W8 生命周期 / 测试与可观测性）

# ✅ GO（可作为阶段 2 opt-in 候选合入 `gpu/mtp-gpu`；若合 main，必须维持默认 `SI_MTP_GPU=cpu`）

- **C 范围内阻断缺陷：0 个。** 未发现 file:line 级正确性、生命周期、事件/lease 泄漏或卫生问题。
- 固定负载下 **ids 16/16 逐字一致、stdout sha256 `264a18a0c0e4c3ef` 一致**；C 自带 13 场景套件在 D 线隔离树**独立复跑 ALL PASSED（RC=0）**；AB 28 步 `cos=1.00000000`、`worst_max_abs=1.6e-5`、argmax 28/28；reset/fault 回退/COW/events cleanup 全部符合预期。
- 默认关闭路径（MTP 不启用 / `SI_MTP_GPU=0`）与 a7c2 基线**计数器逐项完全相同**（host_syncs 42589、H2D 10,093,243,208 B、D2H 1,521,224,480 B、demand loads 1489、prefetch yield 0.234126984、events cleanup 140、leases 11077、host mem peak 9,798,181,836 B、device peak 2,442,627,688 B），证明 C 提交不扰动 trunk 热路径。
- 性能结论维持 C 自测：**GPU MTP draft 模块比 CPU draft 快约 10–12×，但端到端相对非 MTP 无提速**（接受率随 D 下降，验证开销抵消收益），默认 opt-in 关闭是正确处置；W8-01 计时已把该分解固化。

### 1.2 阶段 3 真异步总门（`--async-gate`，与 C 阶段 2 合并结论分离）

# ❌ FAIL（P0=3 为 a7c2 既有 trunk 阻塞链，**非 C 引入、非 C 阻断项**；C 另登记 ASYNC-008 P1×15 热路径同步，列阶段 3 待办）

- 两个 D harness 套件（quick canonical / mtp-sweep）异步门 verdict 均为 **FAIL**，唯一 FAIL 行是冻结基线同源的 P0 静态三项：
  `ASYNC-001 engine/expert_slot_pool.cpp:311`、`ASYNC-002 engine/expert_cache.cpp:116`、`ASYNC-001 engine/expert_cache.cpp:144`（即 B/A 线阶段 3 负责的 demand/evict 宿主阻塞链）。
- 旧检查器（ASYNC-001..007）扫 c664f45 树：**63 findings = P0 3 / P1 52 / P2 8，与冻结 a7c2 基线完全一致**；MTP 三个新翻译单元因规则覆盖缺口为 0。
- 本次复审在 D 线检查器新增 **ASYNC-008（P1，MTP adapter 逐 draft step 热路径宿主同步）×15** 与 **ASYNC-009（P2，teardown/init/rollback 排空）×6**（见 §6）。a7c2 树用新检查器复扫仍为 63（008/009 为 0），**冻结基线与阈值未改动**。
- 因此：C 候选**不能**作为"阶段 3 真异步达标"项合入并宣称异步门通过；它是阶段 2 正确性交付，异步化（含 C 自己的 15 处热路径同步与 trunk P0）属阶段 3/W9-C。

### 1.3 合入前置条件（非本次 gpu 线合并阻断；embedded 多会话启用前必须完成）

- **G2（P2，测试缺口）**：真实 `destroySession` → 重建会话路径无 CLI/集成测试；现有 `--mtp-reset-check` 只覆盖 `resetSession`（`main.cpp:222-252`），`fault=session` 是合成注入（`qwen4_mtp_gpu.cpp:334-341`）。代码静态复核认为检测链完整且无 UAF（§4.2），但 embedded 多会话启用前必须补真实 destroy/create 集成用例（建议 `SI_MTP_GPU_FAULT=destroy` 或 embedded harness，断言 ids、`session_invalidations/rebinds`、events cleanup=140）。
- **G1（P3，残留签名盲区）**：同 sid 会话 destroy+create 若分配器复用 `SessionManager*` 与借用池地址且容量仍够，`ensure_session()` 的指针签名（`qwen4_mtp_gpu.cpp:455,473`）不会触发失效/复核；建议引入会话 epoch/generation 并在 `destroySession` 时递增。缓解因素：QSA 池按位置覆写、embedded 重建通常伴随 engine reset，但未实测。

---

## 2. 提交结构与改动面

`git diff --stat a7c2f36..c664f45`：**16 文件 +2297/−40**。

| 提交 | 内容 | 规模 |
|---|---|---|
| `f8ac7d5` | MTP GPU 适配器主体：W1 emb/norm/eh_proj、W2 私有 QSA、W3 GDN/HC、W4 MoE（私有 EC/PM）、AB shadow、stats | 新增 `qwen4_mtp_gpu.cpp` 654 行 / `.hpp` 83 / `_internal.hpp` 191 / `_qsa.cpp` 206 / `_moe.cpp` 71 |
| `4904dee` | W8-02 会话生命周期 + W8-03 teardown fence + W8-04 遥测/checker + W8-05 槽位预算/默认 opt-in + W8-01 计时 + W8-06 注释 | 9 文件 +415/−33 |
| `c664f45` | 13 场景套件 `run_mtp_gpu_tests.sh`（281 行）、`run_mtp_perf_sweep.sh`（173）、`check_mtp_gpu_alignment.py`（347）、`check_w5_stats.py` +31、W5 smoke 接线 | 5 文件 +523/−58 |

trunk 生产文件改动仅 `main.cpp`（+78，含计时/reset-check/`--mtp-gpu` 标志）、`qwen4.cpp`(+4)、`qwen4_impl.cpp`(+4)、`qwen4.hpp`(+27)、`qwen4_impl.hpp`(+34)、`qwen4_mtp.cpp`(+149/−…)，全部围绕 MTP 调度器与 stats；**未改** `expert_cache.cpp` / `expert_slot_pool.cpp` / `page_manager*` / `session_state*.cpp` 等共享同步原语（W7-08 fail-closed 与 event 生命周期由共享类继承，未另起副本）。

---

## 3. 独立实测环境与卫生

- GPU 锁：`/home/wpp/si-wt/.gpu_test.lock`，驱动脚本 `/tmp/c_review_gpu.sh` 外层 `flock -w 3600` fd9；12:18:25 获锁（B 线 w4-expert A2 批次 12:18:25 释放后排队即得），12:24:23 释放；测后 `flock -n` 探测 `LOCK_FREE`。
- 构建：隔离 worktree 内 `SHALLOW_HIP_RUNTIME=/home/wpp/si-wt/mtp-gpu/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906 bash engine/build_engine.sh`（首次链接因回退旧 helper `.so` 缺 `si_hip_gfx906_qsa_*` 符号失败，指定 C 本地 10:57 helper 后成功；review 二进制 1,429,344 B，sha256 `1d322017…ac17e2`，rpath 指向该 helper；C 原二进制 `03924272…75fda`，同尺寸不同 hash 属正常）。
- 固定负载：模型 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`（2 分片 Q4_K_XL）；spec `configs/qwen4-35b-a3b.json`；`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu`；期望 16 ids `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`；期望文本 `" Paris. The capital of France is not London. Therefore, the capital of France"`（sha256 前缀 `264a18a0c0e4c3ef`）。
- 卫生 before（12:18:25）= after（12:24:23）：VRAM **90,603,520 B → 90,603,520 B，delta=0 B**（已知无 KFD 进程稳定底噪，较 88,506,368 B 空闲基线 +2,097,152 B 驱动保留偏移，按 §7 不处理）；`pgrep -x shallow-infra-e` 空；KFD proc=0；`:8080` free；无 llama-server；未杀任何其他线进程。
- 物理 VRAM 峰值（1Hz 探针，`harness_quick/vram_probe/vram_summary.json`）：`vram_peak_bytes=12,183,318,528`（**11.347 GiB**，与 before 11.346 GiB 同口径），≤14 GiB 门限；套件后 delta=0 门 PASS。

---

## 4. W8 专项代码核查（行号均为 c664f45 树，已用 `git show c664f45:<file>` 复核）

### 4.1 W8-02 多会话 / destroy 生命周期（重点项）——静态复核通过，测试缺口见 G2

缓存状态：`MtpGpuState` 持有 `int sid`（`qwen4_mtp_gpu_internal.hpp:90`）、`SessionManager* sessions_ptr`（`:99`）、`pool_capacity`（`:100`）、`session_valid`（`:101`）、借用池指针 `pools_dev`（`:139`），`session_valid` 为一次性 latch。

- 每次 `run()`（`qwen4_mtp_gpu.cpp:340-341`）与 `reconcile()`（`:434-440`）都重解析；`ensure_session()`（`:445-489`）：
  1. 实时从 `rt->sessions()` 取当前 `sm`（**不向下解引用缓存的旧 `sessions_ptr`**），`sm` 空或 `sessionId()<0` → 失效计数并 `return false`（`:449-454`）；
  2. `sm != sessions_ptr || cur_sid != sid`（身份变化，含 runtime re-init）→ 失效 `return false`（`:455-464`）；
  3. 借用池模式下 `sm->mtpIndexerPoolsDev(cur_sid,0)` 为空（真实 `destroySession` 后 `active_[id]=false`、`sessions_[id].reset()`，`session_state_alloc.cpp:560` 对非活跃会话返回 null）→ 失效（`:465-472`）；
  4. 同 sm/sid 但池指针变化（destroy+create 重分配）：容量够则 rebind 并计 `session_rebinds`，容量不足则失效（`:473-486`）。
- **无 UAF**：旧 `sessions_ptr` 只参与指针比较，所有解引用都针对当次实时取得的 `sm`；失效后 `run()` 在 `:340-341` 抛错。
- 调度器回退链（`qwen4_mtp.cpp:162-189`）：auto 模式 catch → `take_replay_inputs()` 快照已提交 `(token,h_in)` → `delete mtp_gpu`（触发 W8-03 drain）→ 永久 `mtp_gpu_disabled=true` → 重置 host `mtp_qsa/mtp_pos` → 按记录序列 `mtp_run_cpu` 重放 → 再跑失败步；strict 模式置 disabled 后 rethrow；ab 模式 GPU shadow 刻意在 try/catch 外（`:155-160`，shadow 不影响权威 CPU 轨迹）。
- `mtp_seed_to()`（`qwen4_mtp.cpp:195-218`）在 try 外调 `reconcile()`（`:202`），但 `reconcile()`/`ensure_session()` 失效时只 `return false`、**自身不抛**（`qwen4_mtp_gpu.cpp:438,446-484`），不会逃逸 try/catch；随后 while 循环首次 `mtp_run()` 经 `run():340` throw 进入上述回退；`truncate_to()`（`:419-432`）在 `session_valid=false` 时跳过 PM 操作，仅对齐本地 `dev_pos/primary_inputs`。
- `reset_state()`（`qwen4_forward.cpp:8-35`）只清 host MTP 状态、保留 adapter，下轮 `reconcile→truncate_to` 对齐；`--mtp-reset-check`（`main.cpp:222-252`）在 `engine.reset()`（`:235`，仅 reset_state，不销毁 runtime）后调 `runtime->sessions()->resetSession(sid)`（`:237`）；runtime 为 `main.cpp:165` 的 `std::make_unique<EngineRuntime>()` 持有，无悬垂。`resetSession`（`session_state.cpp:243`）保留 MTP 池指针但清零，且重建的是 SessionManager 自己的 PM 表；adapter 私有 PM 是独立 `std::make_unique<PageManager>(pc, be, nullptr)`（`qwen4_mtp_gpu.cpp:158`），不在 `pm_by_ordinal_`，不受 reset/destroy 表清理影响。
- 实测：`reset_check` 本轮 cm=56=2×28、COW 300/100、`[mtp-reset-check] PASS ids_match=1 gpu_enabled=1 session_valid=1`、cleanup events=140；`fault_session`（合成失效）与 `fault_step`（after=2）auto 回退 ids 正确、cleanup=140，stderr 标记齐全（session 故障 "from 0 recorded step(s)"、step 故障 "from 2 recorded step(s)"）；`fault_init` 回退 CPU。
- **残留缺口**：真实 `destroySession`（`session_state.cpp:288-298`，freeOne + destroyTable + `sessions_.reset()`）无 CLI/集成测试调用方（仅 `engine_runtime.cpp:583` 包装与 3 个测试文件引用）；CLI 只覆盖 resetSession 与合成 fault。代码路径静态成立，但按父 agent 指定列为 **G2（P2，embedded 启用前阻断）**。G1 指针签名复用盲区见 §1.3。

### 4.2 W8-03 teardown fence——通过

`MtpGpuState::release()`（`qwen4_mtp_gpu.cpp:270-323`）在 `ec/pm.reset()` 与 `gpu_free` 之前先 `gpu_compute_sync/gpu_copy_sync`（`:278-279`）+ `be->computeSync()/copySync()`（`:282-283`），覆盖中途异常留在流上的在途工作；仅 teardown 阻塞，不在热路径；打印 release 前后全局 `events_live`。`MtpGpuCopyBackend`（`qwen4_mtp_gpu_internal.hpp:27-62`）把流/事件委托给共享 runtime 后端（同一 HIP stream），双重 drain 冗余但安全。W7-08 fail-closed 由共享 `ExpertSlotPool`/`ExpertCache` 继承（`expert_slot_pool.cpp:366-376` eventWaitCompute 失败回退 eventSync 再 throw；`expert_cache.cpp:108-133` evictSlot fence），MTP 私有 EC 是同类实例，未另起副本。实测每轮 cleanup `events_live=140`；adapter `release()` 日志显示每次释放 5 个事件（gpu_d1 `release global_events_live=266 before=271 steps=24`、gpu_d4 `272 before=277 steps=39`），无泄漏斜率。

### 4.3 W8-04 遥测 / checker——通过（含一处容差建议）

- `statsJson()`（`qwen4_mtp_gpu.cpp:495`；adapter 包装 `:54-56`）输出顶层 `mtp_gpu`：steps/shadow/committed、sid/sm、pools source/ptr/capacity/rebinds/invalidations/valid/dead_reason、`gpu_events_live`、私有 EC 全量 + layer 统计、私有 PM 统计；`main.cpp:295` 挂到 `--mtp-stats-out`（参数解析 `main.cpp:98`）。
- `MtpStats` 增 `gpu_shadow_forwards/gpu_committed_forwards`（`qwen4.hpp:38-40`），`gpu_forwards` 注释明确为 adapter `run()` 总调用数（含 seed/boundary/AB shadow），口径清晰。
- `check_mtp_gpu_alignment.py` 四子命令阈值逐行核对：align `cos≥0.999 / argmax≥0.95 / max_abs≤0.5`（`:71-73`）；events cleanup delta `>tol` FAIL、负差仅 WARN，脚本传 `--tol 16`（默认 64，`:262,280-285`）；slope 跨 D spread>16 FAIL（`:29`）。**建议（P3）**：本轮实测 spread=0、cleanup 恒 140，稳定后把 tol 从 16 收紧到 0/2，避免掩盖缓慢泄漏。
- `check_w5_stats.py` +31 行**纯新增**（无删除、未改 W7 断言）：始终断言 shadow/committed 字段存在且非负；仅当 `SI_W5_EXPECT_MTP_GPU=1` 才门控 `mtp_gpu` 块（`session_valid is True`、invalidations=0、`assignment_uploads>0`、输出 `W5_MTP_GPU_OK`）。

### 4.4 W8-05 槽位预算 / 默认 opt-in——通过

- 默认模式由 auto 翻为 **`cpu`（显式 opt-in）**：`qwen4_mtp.cpp:25-31`（`SI_MTP_GPU` 缺省 `"cpu"`，接受 `1/gpu/auto/ab/0`）；CLI `--mtp-gpu/--mtp-gpu-auto/--mtp-cpu` 在 `main.cpp:99-101` 映射为 setenv。
- 私有 EC 槽位按 128 MiB 预算 + 真实 `slot_bytes` 推导并 clamp 到 `[topk, n_experts]`（`qwen4_mtp_gpu.cpp:181-195`：`budget_bytes/slot_bytes` → `std::min(n_experts, std::max(topk, budget_slots))`），支持 `SI_MTP_EXPERT_BUDGET_MB`（`:184`）/`SI_MTP_EXPERT_SLOTS`（`:195`）覆盖；删除了旧 `max(topk*2,16)` 硬地板。实测 `slot_bytes=2,162,688`、slots=62（62×2,162,688≈128 MiB）。
- 几何参数全部来自 `cfg`/`mtp.layer`（kp 三级回退 `qwen4_mtp_gpu.cpp:120-127`）；**grep 未发现硬编码 layer 40 或槽位 102**；唯一魔数是可覆盖的 128 MiB 默认预算。

### 4.5 W8-01 计时——通过

`main.cpp:391` 输出 `[gen] wall_ms`（decode only），`:394` 输出 `[gen-full] wall_ms`（prefill+decode，与 mtp `wall_ms` 同口径，不含模型加载）；非 MTP 路径同样输出。本轮 quick canonical stderr 实测：`[prefill] wall_ms=2892.9 ids=5`（5 个 prompt token 合计；D parser 的 `prefill_ms_median=565.7` 是**每个 prefill forward** 的中位，2892.9/5≈578.6ms 与之同口径）、`[gen]=6115.6ms`、`[gen-full]=9008.5ms`，与 C 自测 match/base_r3 的 2942.4/6113.6/9055.9 吻合；D harness `wall_total_ms=10237` 含模型加载，与 gen-full 口径不同（阶段 2 报告已说明）。

### 4.6 W8-06 记录——部分完成（P3）

仅代码注释（`qwen4_mtp_gpu_moe.cpp:40-48`）+ 提交说明：记录每 draft step 约 60 host sync、共享异步 event-chain helper 延后（触及 W4 顺序正确性，须按 W5/W8 COW+event 基线重验）。**C 树无独立 W8 文档**（`docs/` 无 W8-0x 文件；1a4520d 补的是阶段 3 fusion inventory，不含 W8 关闭记录）。另：注释称 draft 层"~14× faster than CPU"，本轮同二进制实测为 **9.8–12.1×**（§5.3），建议把"~14×"改为区间并注明测量轮次。

---

## 5. 独立实测结果（flock 串行，固定负载）

### 5.1 主套件 before/after 表（§6.3 模板；quick canonical，MTP 关闭，n=1）

| 指标 | before a7c2f36（套件 A，`20261228_111957_a7c2f36_capgate`） | after c664f45（本轮 `harness_quick/`） | Δ/判定 | 证据 |
|---|---:|---:|---|---|
| decode TPS / ms/token（中位） | 2.500 / 400.0ms（p95 504.6） | **2.5019 / 399.7ms**（p95 508.6） | +0.1% / −0.3ms，PASS（≤10% 回落阈） | `harness_quick/metrics.json groups.canonical_t16.median` |
| prefill ms（中位） | 598.1 | 565.7 | 噪声内（n=1，不据此声称提速） | 同上 |
| wall_total ms | 10384.0 | 10237.0 | −1.4%（噪声） | 同上 |
| host_syncs 总量 / 每 forward | 42589 / 2129.45 | **42589 / 2129.45** | **逐项相同** | `host_syncs`/`host_syncs_per_forward` |
| host_syncs/token 全口径上界 | 2839.3（42589/15，含 prefill） | 2839.27 | 相同；decode 分 boundary 口径仍 UNKNOWN（未埋 `async.host_syncs_decode`，WARN，非 C 范围） | gate_async.json row「decode host_syncs/token」 |
| H2D / D2H bytes | 10,093,243,208 / 1,521,224,480 | **10,093,243,208 / 1,521,224,480** | **逐项相同**；H2D 粗上界 641.71 MiB/token vs ref 641.71（+0.0%）PASS | metrics + gate row |
| demand loads / evictions | 1489 / 11 | **1489 / 11** | 相同；steady wait 埋点缺失 WARN（B 线阶段 3） | metrics `expert_demand_loads/evictions` |
| prefetch yield/hits/loads/dropped | 0.234126984 / 472 / 2016 / 0 | **0.234126984 / 472 / 2016 / 0** | 相同，PASS | metrics |
| events cleanup / leases cleanup | 140 / 11077 | **140 / 11077** | 相同，PASS；slope 需 cap_n 序列，quick 未跑容量门故 WARN（见 §7 未覆盖项） | metrics + gate |
| host mem peak / device bytes peak | 9,798,181,836 / 2,442,627,688 | **9,798,181,836 / 2,442,627,688** | **逐项相同** | metrics |
| 物理 VRAM 峰值 / 套件后 delta | 11.346 GiB / 0 B | **11.347 GiB / 0 B** | ≤14 GiB PASS；delta=0 B PASS | `harness_quick/vram_probe/vram_summary.json`、`driver_logs/c_hygiene_{before,after}.txt` |
| ids / text 对拍 | 16 ids + `264a18a0c0e4c3ef` | **16 ids 一致 + sha 一致 + expected-text match** | PASS（cross-rep same，runs=1） | gate rows「ids/text 精确对拍」、`canonical_t16_r1/stdout.log` |
| 静态 P0/P1/P2（旧检查器） | 3 / 52 / 8（63） | **3 / 52 / 8（63）** | 完全相同；P0 FAIL 为 trunk 既有链（§1.2） | `harness_quick/async_static.json` |
| 卫生 | 见 §7 | 全绿（§5.5） | GO | 驱动日志 |

### 5.2 D harness MTP GPU strict sweep（`--mtp-sweep 1,2,3,4`，`SI_MTP_GPU=1`，每 D 1 run）

来源 `harness_sweep/metrics.json`（parser 组 `mtp_dN_t16`）；ids/text 四组全部 `generated_ids_consistent=true`、stdout sha 均为 `264a18a0c0e4c3ef`。

| D | 接受率 | mtp_ms（GPU draft） | mtp_wall_ms | host_syncs 总量 | H2D / D2H (GB) | demand loads / evictions | COW begins/rollbacks | events cleanup | host mem peak (GB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.700 | 320.8 | 11559.8 | 54899 | 10.630 / 1.932 | 1512 / 13 | 100/30 | 140 | 10.204 |
| 2 | 0.625 | 347.3 | 12761.7 | 61226 | 10.731 / 2.165 | 1502 / 15 | 150/50 | 140 | 10.278 |
| 3 | 0.417 | 450.5 | 14061.4 | 65796 | 10.914 / 2.328 | 1501 / 20 | 170/70 | 140 | 10.360 |
| 4 | 0.393 | 471.7 | 13456.1 | 64131 | 10.918 / 2.255 | 1501 / 20 | 170/60 | 140 | 10.360 |

- 设备侧峰值 `device_bytes_peak=2,617,416,236 B`（四 D 相同，私有 EC 128 MiB + 私有 PM 固定容量），较 canonical 2.443 GB 增加约 175 MB。
- 表中 COW begins/rollbacks（100/30 等）来自 **trunk `page_cache`** 事务计数（MTP 运行保留的目标验证 COW 语义，与同 D cpu_d 对照完全一致）；adapter **私有 PM** 自身 `cow_pages=0 / tentative_begins=0 / tentative_rollbacks=0`，回滚走 `truncate_to`（gpu_d1 私有 PM `truncations=3`、`active_pages=2`，见 `c_suite/gpu_d1.json` 的 `mtp_gpu.pm`）。
- `host_syncs` 随 D 上升（54.9k→65.8k），但分母 forward 数随接受率变化，**不能用全局计数器直接反推每 draft step 同步数**；W8-06 的"~60/step"需阶段 3 在 `mtp_gpu` 块加分段 sync 计数器对账（已列待办）。
- 同口径对照：套件 B（a7c2 CPU-MTP，阶段 2 已提交）D1..4 wall 14875.5/15628.9/18616.1/17609.1ms、mtp_ms 3488.9/2923.5/5059.9/4482.6ms；本轮 GPU strict wall 更低但**两次测量窗口/负载不同（n=1/2），仅作趋势，不作性能结论**。

### 5.3 C 自带 13 场景套件隔离复跑（`run_mtp_gpu_tests.sh`，RC=0，12:18:26–12:22:23）

原始 JSON/err/out/perf_table 全量复制于 `c_suite/`（13 个 run JSON + `perf_table.{txt,csv}`），日志 `driver_logs/c_suite_run.log`，结尾 `MTP_GPU_TESTS: ALL PASSED`。

`perf_table.txt` 关键行（同二进制内 GPU vs CPU 对照，n=1，wall 含进程/加载口径，仅参考）：

| run | gpu | sh/cm | D | 接受率 | mtp_ms | wall_ms | COW b/r | evCln |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpu_d1 | 1 | 0/24 | 1 | .700 | 335.1 | 12301.1 | 100/30 | 140 |
| gpu_d2 | 1 | 0/28 | 2 | .625 | 348.6 | 12928.9 | 150/50 | 140 |
| gpu_d3 | 1 | 0/36 | 3 | .417 | 452.8 | 13889.5 | 170/70 | 140 |
| gpu_d4 | 1 | 0/39 | 4 | .393 | 470.7 | 13644.9 | 170/60 | 140 |
| cpu_d1 | 0 | 0/0 | 1 | .700 | 3647.6 | 15058.7 | 100/30 | 140 |
| cpu_d2 | 0 | 0/0 | 2 | .625 | 3398.5 | 16085.4 | 150/50 | 140 |
| cpu_d3 | 0 | 0/0 | 3 | .417 | 4502.0 | 17736.1 | 170/70 | 140 |
| cpu_d4 | 0 | 0/0 | 4 | .393 | 5704.3 | 18953.1 | 170/60 | 140 |
| fault_init / session / step | 0 | 0/0 | 2 | .625 | 4696.2/3694.5/3649.1 | 17261/16455/16240 | 150/50 | 140 |
| reset_check | 1 | 0/56 | 2 | .625 | 283.6 | 22417.2 | 300/100 | 140 |
| ab | 1 | 28/0 | 2 | .625 | 4147.6 | 16674.9 | 150/50 | 140 |

> 表中 COW b/r 为 trunk `page_cache` 计数（见 §5.2 末说明）；`evCln` 为 cleanup `gpu.events_live`。

- GPU draft 模块相对同二进制 CPU draft 的 mtp_ms 加速：**10.9× / 9.8× / 9.9× / 12.1×**（W8-06 注释"~14×"偏乐观，见 §4.6）；GPU-MTP 整进程 wall 比 CPU-MTP 低 18–39%，但相对**非 MTP canonical**（本轮 wall_total 10237ms / `[gen-full]` 同口径约 9.0s）仍慢约 20–33%，根因是低接受率下的验证/回滚开销，结论与 C 自测一致：**默认关**。
- AB（`c_suite/ab.err` 末行）：`summary steps=28 worst_cos=1.00000000 worst_max_abs=0.000016 argmax_mismatch=0`，28/28 `MATCH`（C 自测值 1.764e-5，微小差异来自浮点归约顺序，远低于 checker 的 0.5 容差）。
- 私有 EC：slots=62、`slot_bytes=2,162,688`、demand loads 92/87/118/124、evictions 30/25/56/62、`assignment_uploads=24/28/36/39`（与 cm 一一对应）；私有 PM `cow_pages=0`（不挂 trunk COW，回滚走 `truncate_to`）。
- 事件：gpu_d1..4 cleanup `events_live=140`，slope `spread=0 (tol 16)`；reset_check cleanup=140。
- 套件自带卫生：无残留 engine 进程、无 llama-server、`:8080` 未监听、VRAM 90,603,520 B（基线 88,506,368 +256MiB 容差内）。

### 5.4 测试脚本偏离与 parser 兼容性

- `run_w5_tests.sh` 相对 a7c2 **仅 2 处偏离**（`git diff` 核实）：MTP smoke 命令加 `--mtp-gpu`（`run_w5_tests.sh:146`，经 `main.cpp:99` setenv 接通）；checker 调用前加 `SI_W5_EXPECT_MTP_GPU=1`（`:160`）。W7 断言与其余 smoke 未改。
- `check_w5_stats.py` 纯新增 31 行（§4.3），无断言放宽。
- D parser 前向兼容：用本轮 `harness_quick/` 实测 `perf_metrics.py` 解析（旧版 parser 与新版 parser 各一次）均不崩溃，`mtp.*` 与嵌套 `mtp_gpu` 块被正确展平/保留；`mtp_groups` 正确识别 D1..4。本轮另在 D 线 parser 增加 ASYNC-008/009 专用展示行（仅展示，阈值未动，见 §6.3），离线复算 gate 仍为 rc=2（P0 驱动），17 行结构完整。
- 小工具缺口（P3，不阻断）：`run_perf.sh` manifest env 白名单不含 `SI_MTP_GPU`，本轮靠驱动脚本与日志留痕；建议后续把该变量加入白名单。

### 5.5 卫生复核（测后只读）

| 项 | 结果 |
|---|---|
| 残留 `shallow-infra-e` 进程 | 无（`pgrep -x` 空） |
| KFD `/sys/class/kfd/kfd/proc` | 0 |
| `:8080` | free（`ss -ltn`） |
| llama-server | 未启动；无 llama 进程 |
| VRAM before→after | 90,603,520 → 90,603,520 B，**delta=0**（底噪偏移 +2,097,152 B 为已知驱动保留，不处理） |
| GPU 锁 | 已释放（`flock -n` LOCK_FREE） |
| 其他线 worktree | 未做任何写/构建/git 操作；C 工作树未提交漂移保持原样（` M qwen4_mtp_gpu_moe.cpp`） |
| push / merge main | 未执行；D 线 `gpu/gpu-audit` 无 upstream、从未 push |

---

## 6. 阶段 3 异步静态扫描：C 树 MTP 同步点清点（新增 ASYNC-008/009）

旧检查器 `check_async_blocking.py` 的 ASYNC-003 只覆盖五个 trunk 逐层模块，不扫 `qwen4_mtp_gpu*.cpp`，故对 C 树输出 63 findings 且 MTP 文件为 0——属覆盖缺口。本次在 **D 线检查器**新增两条规则（不改动任何冻结阈值/基线）：

- **ASYNC-008（P1）**：MTP adapter 逐 draft step 热路径宿主阻塞边界（`gpu_event_sync/gpu_compute_sync/gpu_h2d_sync/gpu_d2h_sync/waitForCompute/waitCopies/computeSync/copySync`），按所在方法归类；
- **ASYNC-009（P2）**：teardown/init/rollback 排空（`release()/allocZero()/truncate_to()`），仅清点，不误判为热路径阻塞；
- 跳过 `override` 转发包装（`MtpGpuCopyBackend` 委托 `inner_->` 的虚函数，非调用点）。

c664f45 树结果（`async_mtp/c664f45_async_static_v2.json/.md`）：**ASYNC-008 = 15，ASYNC-009 = 6**；全树 84 findings（P0 3 / P1 67 / P2 14）。a7c2 树用新检查器复扫：**仍为 63（3/52/8），008/009=0**（`async_mtp/a7c2_async_static_v2.json`），冻结基线可复现。

ASYNC-008 热路径清单（15 处，全部在 opt-in MTP adapter 内，阶段 3 待办）：

| 文件:行 | 方法 | 同步 |
|---|---|---|
| `qwen4_mtp_gpu_moe.cpp:34` | `moe_gpu` | `gpu_event_sync(map_event)` 槽位 map 上传等待 |
| `qwen4_mtp_gpu_moe.cpp:37` | `moe_gpu` | `gpu_event_sync(assign_event)` assignment 上传等待 |
| `qwen4_mtp_gpu_moe.cpp:49` | `moe_gpu` | `ec->waitForCompute(mtp_il)` 宿主等待 |
| `qwen4_mtp_gpu_moe.cpp:52` | `moe_gpu` | `gpu_h2d_sync(moe_x)` 激活 H2D |
| `qwen4_mtp_gpu_moe.cpp:61` | `moe_gpu` | `gpu_compute_sync` grouped MoE  fence |
| `qwen4_mtp_gpu_moe.cpp:64` | `moe_gpu` | `gpu_d2h_sync(moe_out)` 输出 D2H |
| `qwen4_mtp_gpu_qsa.cpp:18` | `qsa_gpu` | `page_mgr->waitCopies()` |
| `qwen4_mtp_gpu_qsa.cpp:57-59` | `qsa_gpu` | 3× `gpu_h2d_sync`（q/k/v packed） |
| `qwen4_mtp_gpu_qsa.cpp:74-75` | `qsa_gpu` | 2× `gpu_h2d_sync`（index q/k） |
| `qwen4_mtp_gpu_qsa.cpp:187` | `qsa_gpu` | `gpu_compute_sync` W2 attention fence |
| `qwen4_mtp_gpu_qsa.cpp:190` | `qsa_gpu` | `gpu_d2h_sync(err_code)` 错误码回读 |
| `qwen4_mtp_gpu_qsa.cpp:194` | `qsa_gpu` | `gpu_d2h_sync(attn_out)` 注意力输出 D2H |

ASYNC-009 非热路径（6 处）：`qwen4_mtp_gpu.cpp:24`（`allocZero` 初始化 H2D）、`:278-279` 与 `:282-283`（`release()` 双 drain，W8-03 有意保留）、`:425`（`truncate_to` 回滚 waitCopies）。

> 注：`qwen4_mtp_gpu_qsa.cpp:21` 的 `gpu_event_wait_compute(bt_event)` 是**设备侧流等待**（不阻塞宿主），不计入；C 工作树未提交的 W9-C M0 改动正是把 `moe.cpp:34,37` 两处 `gpu_event_sync` 改为同类设备侧等待（未审未测，见范围声明）。
> 另：MTP 私有 EC 继承的 trunk `planLayer` demand-pin 阻塞（`expert_cache.cpp:144` ASYNC-001b）与 `evictSlot` 阻塞（`expert_cache.cpp:116` ASYNC-002）会在 MTP 负载下被调用，计入全局 P0=3；其异步化归属 B 线阶段 3，MTP adapter 未来应复用 B 的 `flushSlotMapAsyncFenced()`（C 未提交注释亦如此规划），不得在 C 线另起副本。

---

## 7. 未覆盖项 / 限制（如实登记）

1. **真实 `destroySession` 多会话切换**无自动化实测（G2）；本次只覆盖 `resetSession` 与合成 fault=session/step/init。
2. 未跑长上下文（400K）与 embedded 多会话并发；MTP 私有 PM/EC 在多会话轮转下的容量与池地址复用（G1）未实测。
3. 容量门（`--capacity-gate`）本轮未重跑：C 不触 trunk 容量/lease 代码且 canonical 计数器与 a7c2 逐项相同，阶段 2 套件 A 的容量门结果继续有效；如父 agent 要求可补跑（约 10 分钟 GPU）。
4. wall/TPS 均为 n=1（harness）/单轮（C 套件），只作趋势与同口径对照；硬结论以 ids/计数器/events 为准。
5. 未做替补专家 vs 专家丢弃的质量对照（属 B/质量线，非 MTP 阶段 2 范围）。
6. 未启动 llama-server，未做任何 8080 对照。
7. C 分支 `1a4520d`（docs）与工作树未提交 W9-C M0（moe.cpp 设备侧等待改造）不在本报告范围，需增量复审；若该改造进入候选，应重跑 §5 全套件并核对事件归属（map/assign event 仍由共享 EC 持有/释放）。

---

## 8. 阻断缺陷清单

**C 候选 c664f45 范围内：无阻断缺陷（0 个 file:line）。**

非阻断跟进项汇总：

| 级别 | 项 | 位置 | 建议 |
|---|---|---|---|
| P2（embedded 启用前阻断，不阻本次 gpu 线合并） | 真实 destroySession→create 无集成测试 | 缺口；相关代码 `qwen4_mtp_gpu.cpp:445-489`、`qwen4_mtp.cpp:162-189,195-218`；`session_state.cpp:288-298` | 补 destroy 用例（fault 钩子或 embedded harness），断言 ids/计数器/events=140 |
| P3 | 同 sid 池/SM 地址复用签名盲区 | `qwen4_mtp_gpu.cpp:455,473-486` | 引入 session epoch/generation，destroy 时递增 |
| P3 | W8-06 仅注释+提交说明，无独立 W8 文档；"~14×"与实测 9.8–12.1× 不符 | `qwen4_mtp_gpu_moe.cpp:40-48` | 补 W8 关闭记录并改区间表述 |
| P3 | events/slope checker tol=16 偏松（实测 spread=0） | `engine/tests/check_mtp_gpu_alignment.py:262,280-285`（slope `:29`） | 稳定后收紧到 0/2 |
| P3 | `qwen4_mtp_gpu.cpp` 654 行超 600 软目标（硬限 900 内） | 同文件 | 后续按 W1/W2/W4 或生命周期拆分 |
| P3（阶段 3 待办） | MTP adapter 15 处热路径宿主同步 + 继承的 demand/evict P0 | §6 表；`expert_cache.cpp:116,144`、`expert_slot_pool.cpp:311` | 随 W9-C/B 线设备侧事件链改造，补 `mtp_gpu` 分段 sync 计数 |
| P3（D 线 harness） | manifest env 白名单不含 `SI_MTP_GPU` | `engine/tests/perf/run_perf.sh` | 后续提交加入白名单 |

---

## 9. 证据索引

- 本报告：`docs/reports/REVIEW_C_MTP_STAGE2_20261228.md`
- 实测根目录：`docs/reports/perf_runs/20261228_1224_c664f45_mtp_review/`
  - `harness_quick/`：D harness `--quick --probe --async-gate`（metrics.json/report.md/gate_async.json+.md/`canonical_t16_r1/`/`vram_probe/`/async_static.json(v1,63)）
  - `harness_sweep/`：D harness `--mtp-sweep 1,2,3,4 --async-gate`（4 组 + gate）
  - `c_suite/`：C 自带 13 场景套件全部 JSON/stdout/stderr + `perf_table.txt/.csv`
  - `async_mtp/`：D 检查器 v2（ASYNC-008/009）对 c664f45 与 a7c2 的扫描 JSON/MD
  - `driver_logs/`：驱动脚本、C 套件/harness 完整日志、before/after 卫生、v1 静态扫描
- 阶段 2 before 基线（已提交）：`docs/reports/perf_runs/20261228_111957_a7c2f36_capgate/`、`..._mtp_sweep/`；冻结异步基线 `engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json`、`a7c2f36_async_static.json`
- 复审规程：`docs/reports/STAGE3_PERF_GATE_PLAN.md` §6/§7
