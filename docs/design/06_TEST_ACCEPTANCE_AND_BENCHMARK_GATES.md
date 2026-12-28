# 06 · 阶段 3 测试验收与 Benchmark 门（Test Acceptance & Benchmark Gates）

- 状态：**设计稿 v1.1（2026-12-28，待架构协调线/用户评审；v1.1 按并行线 A 复核校正 97.10% 口径：离线缓存回放驻留命中率、含 demand 上传补齐，非 recall/非在线实测/非质量结论；v1 初版同日期）**
- 基线：`main@a1625bc4ed31d08f2be35aa57dd4572d6a905504`（PR #1–#5 已合并；经 `git rev-parse` 核验 `a1625bc^{tree}` 与 PR #4 HEAD `2ecd87cc35e9d61c3c489dcbfcce012d4d077808^{tree}` 同为 `40f45eee5f100e5c50e18cc6ddac0df9833ca2eb`，故 D 线 C3 实测证据可直接作为本基线现状）
- 负责人：子代理并行线 C（`s_000qvVYVupk`，D 线测试验收）；worktree `/home/wpp/si-wt/test-gates-design` · 分支 `gpu/design-test-gates`
- 统一上下文：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`（以此为准；旧 async demand / “模糊专家”口径已废止，见 §1.3）
- 关联文档：`00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`（目标模型/差距）、`01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md`（页池/页表）、`02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md`（segment/预测）、`03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md`（连续执行/设备路由）、`04_SYNC_D2H_INVENTORY_AND_HARD_FENCES.md`（逐点同步债务）、`05_STATE_PAGING_KV_GDN_INDEXER.md`（状态分页）；本文只定义“怎么测、什么算过”，不重复架构设计。
- 证据来源分层（务必区分，勿把审核分支产物当成 main 已合入资产）：
  1. **main@a1625bc 已合入**：`engine/tests/run_w1..w5_tests.sh`、`run_w7_*.sh`、`check_w5_stats.py`、`check_w7_device_act.py`、`check_mtp_gpu_alignment.py`、`run_mtp_gpu_tests.sh`、`engine/tests/perf/{a2_validate.sh,b_campaign.sh,b_run_one.sh,b_summarize.py}`、`docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md`、`PERF_ACT_W5_CHAIN_20261228.md`、`W9B_REPORT_20261228.md`、`STAGE3_KERNEL_FUSION_INVENTORY.md`。
  2. **D 线审核分支 `gpu/gpu-audit`（HEAD `df355e5`，尚未合 main，只读参考）**：`engine/tests/perf/{run_perf.sh,perf_metrics.py,check_async_blocking.py,README.md,vram_peak_probe.sh}`、`engine/tests/perf/baselines/*.json`、`docs/reports/STAGE3_PERF_GATE_PLAN.md`（467 行，`ASYNC_DEFAULTS` 23 行冻结阈值）、`docs/reports/REVIEW_B_PR4_C3_2ECD87C_20261228.md` 与证据目录 `docs/reports/perf_runs/20261228_1525_2ecd87c_b_pr4_c3_review/`（下称 `$EV_C3`）。本文件引用其数字时均标注“C3 独立复测”。
- 安全约束：GPU 命令一律外层 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；不启动 llama-server、测后核验 `:8080` free；不读/改 `docs/SSH.md`；单文件软 600–800/硬 900 行；不写死 Qwen4 几何；本文档 PR 不含实现代码、不跑 GPU。

---

## 1. 目标、非目标与口径纪律

### 1.1 本门体系要证明的七件事（对应共享基线 §1、§5）

1. **默认路径每层零 `downloadSync` / 零 host activation roundtrip**：40 层主体的激活、残差、state、router 结果在设备 scratch/ring 接力；`qwen4_hc/gdn/qsa/ple/moe` 的逐层 D2H 调用在**默认 profile** 下计数为 0（不是仅 `SI_W7_DEVICE_ACT=1` opt-in）。
2. **`host_syncs/token` 近 token 边界数量级**：普通 decode 每 token 仅 1 次必要边界（最终 logits/token 回传）；进一步 GPU sampling 只回 token id 后可低于 1。当前 531.45/forward 的相位 2 天花板不得被当作阶段 3 目标（见 §2.3）。
3. **设备侧消费路由/段表/页表**：router top-k ids/weights、expert segment table、GDN/KV/indexer 逻辑→物理页表均由 GPU kernel 直接查表消费；默认路径无 per-layer host `planLayer`、无 `slot_map`/assignment 每 层 H2D 构建上传与 fallback eventSync。
4. **CPU 预测预取与 GPU 计算重叠**：predictor/copy stream 在 token 间隔内完成下一组 segment/state 页预取与 inactive generation 发布；CPU 不处理 miss、不等待每层 GPU、不发起 demand 补救；重叠率/lead time 可测。
5. **无 IN_USE 驱逐、页表/lease 对齐、无泄漏与 UAF**：eviction 只选非活跃且非保护集段/页；generation/lease/fence 闭环；`events_live` 斜率≈0；cleanup 事件数有上界；无 UAF/越界/世代错配（含调试计数与可选设备侧校验）。
6. **质量与性能达标**：ids/text 对拍（或用户批准的容差带）、logits Δ/cosine、小样本 PPL/长文本回归；同机同口径 3-run 中位 TPS/per-token wall 分阶段改善，60 TPS 仅为方向，实测分阶段汇报，不虚报。
7. **卫生与可重复性**：VRAM 回空闲底噪（当前 90,603,520 B，容差 +256 MiB）、KFD 无残留、`:8080` free、无 llama-server、无残留进程；所有门有固定负载、固定命令、JSON 字段与证据目录。

### 1.2 非目标（本文件不做）

- 不重新设计页表/段表/连续执行的**数据结构与内核方案**（归 01/02/03/05）；本文只规定其验收判据与测试命令。
- 不在本 PR 写实现代码、不跑 GPU、不改主工作区 `/home/wpp/shallow-infra`、不碰其他并行线 worktree（`continuous-exec-design`、`expert-segment-design`、`arch-docs`）。
- 不覆盖既有 CPU reference 基线文件 `/home/wpp/si-wt/baseline/cpu_base16.out`；任何新质量基线以新文件+来源说明引入。
- 不把阶段 2 的“async demand 异步化”门（`ASYNC_DEFAULTS` 中 demand 相关行）当作阶段 3 终态门；它在过渡期保留为**回归/兼容门**，终态被“demand 路径不存在/计数为 0 + 设备侧段表消费”门替代（§4.3）。
- 不通过放宽阈值、删除断言、跳过套件或改基线来换取 PASS；任何阈值变更须经用户/架构协调线批准并记录于 `docs/design/DESIGN_LOG.md`。

### 1.3 已废止/降级口径（superseded，测试不得再作为目标）

| 旧口径 | 出处 | 阶段 3 处置 |
|---|---|---|
| “预测只是 hint，miss 仍由 demand 路径兜底” | `docs/QWEN4_HIP_BACKEND_ANALYSIS.md` §2.5(6) | **superseded**：GPU 不发 miss、不等临时 H2D、无 CPU 补救 |
| A2 demand-miss 异步、per-layer `planLayer`/`slot_map` 过渡路径 | `docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md`、`engine/expert_cache.cpp:117`、`engine/qwen4_moe.cpp:142` | **superseded 为过渡实现**：默认路径终态不得调用；`SI_W5_EXPERT_ASYNC_DEMAND=1` 口径（6162）是阶段 2 证据，**不是**阶段 3 目标值 |
| “模糊专家 / rank9+ 替补 / skip+renorm 关键路径” | 早期讨论与旧设计稿 | 术语废止；不得在新门/报告中作为验收路径 |
| `STAGE3_PERF_GATE_PLAN.md` 的 23 行 `ASYNC_DEFAULTS` | D 线审核分支 `gpu/gpu-audit`（467 行） | 阈值表在阶段 2→3 迁移期**冻结保留**为旧门；其中 demand/blocking 行在终态 profile 中升级为“路径归零/缺失即 FAIL”，其余行继续有效；升级映射见 §4.3，不得静默改数 |
| `run_w5_tests.sh:174` 硬编码空闲基线 88,506,368 B | main@a1625bc | 实测驱动底噪已为 90,603,520 B（+2 MiB），现靠 +256 MiB 容差通过；**待代码 PR 改为 preflight 动态基线或更新常量**（开放问题 Q6），本文不直接改 |

---

## 2. 现状证据基线（main@a1625bc，file:line + C3 独立复测）

> 行号以 `a1625bc` 工作树为准；候选 PR 改动后须由该 PR 同步更新本文件引用。C3 数字来自 D 线独占 flock 复测（2026-12-28 15:55:50–16:16:21，outer rc=0，六步 exit=0），证据在 `$EV_C3`。

### 2.1 现有测试资产与断言位置（main 已合入）

| 套件 | 脚本（行数） | 构建/运行方式与锁 | 核心通过判据（file:line） |
|---|---|---|---|
| W1 | `engine/tests/run_w1_tests.sh`（151） | 内存库+helper+engine；CPU `test_vram_manager`(59 checks)/`test_vram_residency`(55)（脚本注释 :12-13），GPU `test_device_backend/test_gemm_ops/test_moe_grouped`（:105-107）；`flock -w 3600` :114 | 全部二进制 rc=0、`ALL GREEN`；Q8/Q4_K/Q5_K/Q6_K GEMV 与 grouped MoE 正确性 |
| W2 | `engine/tests/run_w2_tests.sh`（203） | `test_gpu_qsa_indexer` + `test_gpu_qsa_attention`（:152）；flock :170 | `ALL W2 INDEXER TESTS PASSED`、`ALL W2 ATTENTION TESTS PASSED`，`indexer_rc=0 attention_rc=0`（:170 行内 echo） |
| W3 | `engine/tests/run_w3_tests.sh`（97） | `TESTS=(test_gpu_vec test_gpu_gdn test_gpu_moe test_gpu_ple)`（:42）；flock :60 | 四个 GPU 套件全过，`W3 TESTS PASSED`（日志 `/tmp/w3-tests.*.log`） |
| W4 | `engine/tests/run_w4_tests.sh`（171） | 6 个 CPU 二进制 `test_session_state test_page_manager test_expert_cache test_predictor_bridge test_vram_w4_integration test_w7_expert_sync`（:71，源清单 :48-60）；`--gpu` 冒烟 :91-105（`W4_GPU_TEST=1 test_expert_cache`，flock 内层） | CPU checks：115/207/153/86/500/**802**（C3 实测）；GPU smoke 4 项往返 + `test_expert_cache` GPU 200 checks，`GPU smoke rc=0`；终行 `W4_TESTS: ALL PASSED`（:171） |
| W5 | `engine/tests/run_w5_tests.sh`（233） | 构建 engine + `test_w5_engine_runtime`（:67-80）+ qwen4-core 插件与 host-free harness（:82-95）；**内层 flock :99**（外层套锁须用去 flock 副本，见 §5.2）；canonical 16-token :113-118；text diff :121-127；ids grep :129-134；checker :135；harness :138；MTP :143-163；卫生 :167-227；终行 :233 | `W5_RUNTIME_TEST: ALL PASSED`、text/ids 双 PASS、`W5_TESTS: ALL PASSED`；失败码 20（text）/21（ids）/22（MTP ids）/30-33（静态护栏/导出符号） |
| W7 单测 | `engine/tests/run_w7_sync_pipeline.sh`（86） | 构建 `test_w7_sync_pipeline`（+ W4 内 `test_w7_expert_sync` 802 checks） | 同步管线状态机/事件池/原因分桶单测全过 |
| W7 设备常驻 A/B | `engine/tests/run_w7_device_act.sh`（116）+ `check_w7_device_act.py`（153） | 同一二进制同负载跑 default 与 `SI_W7_DEVICE_ACT=1` 两次（脚本头注释 :1-8） | ids/text 一致（:79-84）；W7 不变量（:90-99）；`host_syncs`/`host_boundaries`/CHAIN 桶严格下降（:108-113）；专家调度计数 `SCHED_KEYS` 完全相等（:115-120）；H2D/D2H/copy_ops 不增（:122-124）；`DEVICE_ACT_OK` |
| MTP GPU | `engine/tests/run_mtp_gpu_tests.sh`（281）+ `check_mtp_gpu_alignment.py`（347） | `align`：GPU shadow vs CPU ref logits dump（`SI_MTP_GPU=ab SI_MTP_GPU_DUMP_DIR=`）；`strict`：stats 门 | 对齐默认阈值 `--min-cos 0.999 --min-argmax-rate 0.95 --max-abs 0.5`（checker :7-10）；strict 要求 session valid、无 invalidation、assignment_uploads>0（`check_w5_stats.py:310-326`） |
| 静态扫描（审核分支） | `gpu-audit/engine/tests/perf/check_async_blocking.py`（673） | 纯标准库只读；`--repo/--json-out/--md-out/--allowlist`；schema `shallow-infra-async-static/v1` | 规则目录 :86-94；P0 ASYNC-001a（:331，issueExpertLoad demand=true）、001b（:395，planLayer Loading-pin drain）、002（:372，evictSlot 排空 fence）；P1 003（:447 逐层边界）/004（:501 host probs 预测器）/008（:466 MTP 热路径）；P2 005（:520）/007（:420）/009（:466-495）。扫描成功退出 0，verdict 由 active P0 决定（C3 产物为 `BLOCKED`） |
| 性能 harness（审核分支） | `gpu-audit/engine/tests/perf/run_perf.sh`（539）、`perf_metrics.py`（2088） | 模式见 `run_perf.sh:18-40`（`--quick/--full [--reps 3]`/`--capacity-gate`/`--async-gate`/`--mtp-sweep`/`--legacy-w6`）；`REPS=3`（:64）；fd9 flock :164-173；parser CLI `perf_metrics.py:1956-1965`；三门产物 `gate_old_w6/gate_capacity/gate_async.{json,md,exit}`（:1983-1988） | 旧 w6 门阈值冻结（`DEFAULT_THRESHOLDS`）；容量门 `CAPACITY_DEFAULTS`；异步门 `ASYNC_DEFAULTS`（`STAGE3_PERF_GATE_PLAN.md:187-219`，23 行）；三门隔离、禁止互相覆盖（同文 :221-233） |

### 2.2 同步现状：283 个 `downloadSync` 边界/fwd 与 10629/6162/4467

**调用点（a1625bc 实测 `grep -rn downloadSync engine --include=*.cpp`，生产代码）**：

| 文件:行 | 调用 | 阶段 |
|---|---|---|
| `engine/qwen4_hc.cpp:74` | `downloadSync(reqs, n)`（hc_mix 激活回传） | 逐层，2 次/层（attn+ffn） |
| `engine/qwen4_hc.cpp:138` | `downloadSync(&req,1)`（hc_combine res） | 逐层，2 次/层 |
| `engine/qwen4_gdn.cpp:124` | `downloadSync(reqs.data(), size)`（state mirror+out） | 30 个线性层 |
| `engine/qwen4_qsa.cpp:279` | `downloadSync(reqs, 5)`（err/stats/K/V/out） | 10 个全注意力层 |
| `engine/qwen4_ple.cpp:94` | `downloadSync(reqs, 2)` | PLE 层 1 次/fwd |
| `engine/qwen4_moe.cpp:32` | `downloadSync(reqs, 3)`（router probs/ids/weights） | 40 层 |
| `engine/qwen4_moe.cpp:69` | `downloadSync(&req,1)`（shared expert out） | 40 层 |
| `engine/qwen4_forward.cpp:88` | `downloadSync(&req,1, GPU_SYNC_CHAIN_BOUNDARY)` | 链边界（head 等） |
| `engine/qwen4_forward.cpp:166` | `downloadSync(reqs,2, GPU_SYNC_TOKEN_BOUNDARY)` | **唯一保留的 token 边界**（lm_head logits） |
| 定义/包装 | `engine/gpu_runner.cpp:107`（`GpuChainRunner::downloadSync`）、`:225`（批量包装）；分类枚举 `engine/gpu_sync_pipeline.hpp:28-38`（8 桶：OTHER/CHAIN_BOUNDARY/TOKEN_BOUNDARY/MOE_ASSIGN/DEMAND_MISS/INIT/TEARDOWN/COPY），`GPU_SYNC_CHAIN_BOUNDARY=1` 见 `:31` | — |

**283 边界/fwd 精确构成**（`docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md` §4.1，:104-118；该表行号对应 P1 工作树，与 a1625bc 有少量漂移，**计数与上面 grep 站点一致，行号以本表为准复核**）：HC mix 80 + GDN 30 + QSA 10 + HC combine 80 + MoE router 40 + shared expert 40 + PLE 1 + head HC 1 + lm_head token 1 = **283**；`gpu_chain.host_boundaries=5660=283×20`（同文 :33、:55）。

**两个易混计数口径（报告/门禁止混用，同文 :55 明确警告）**：

- `host_boundaries=5660`：`downloadSync` **调用次数**（283×20 fwd）；每次内部对最后一个 D2H 事件做 1 次 `gpu_event_sync`，故边界贡献 5660 次 host sync。
- `runtime.gpu.host_syncs=10629`：所有 host-visible sync 总数；W7 八桶闭合（`check_w5_stats.py:214-220`）：`[OTHER 502, CHAIN 5640, TOKEN 20, MOE_ASSIGN 0, DEMAND_MISS 4467, INIT 0, TEARDOWN 0, COPY 0]`，和=10629。其中 CHAIN 5640=282×20（283 个 downloadSync 中 1 个是 TOKEN 类），TOKEN 20=1×20。
- C3 独立复测（`$EV_C3/w5_def`）：`host_syncs=10629`、531.45/fwd、`compute_waits=1600`、`copy_waits=0`、`wait_fallbacks=0`、`boundary_syncs=20`、`events_live=323`、`event_pool_created/reused/free=21632/16333/1`。
- 旧 async-demand 口径（**已废止为目标，仅过渡证据**）：`SI_W5_EXPERT_ASYNC_DEMAND=1` 时 `host_syncs=6162`（308.1/fwd），reasons `[502,5640,20,0,0,0,0,0]` 和=6162，恰好 −4467；`demand_miss.wait_ms_total` 428.113 ms（max 0.839 ms、steady 531 次/270.934 ms）、`b_line_counters.demand_blocking_syncs=4467`、`demand_blocking_wait_ns=428,112,856` → 全 0；`blocking_loads 1489→0`、`async_demand_loads/finalized=1489/1489`、`async_demand_wait_events=4467`（=3×1489，gate/up/down 流等待）、`batch_poll_calls=518`。**注意：这是“demand 阻塞异步化”的阶段 2 结果；阶段 3 目标是默认路径根本不存在 demand 加载与 per-layer planLayer，而不是把 4467 换成流等待后止步。**

### 2.3 预测/预取质量现状：57.04% 在线 per-id 重叠 ≠ 97.10% 离线缓存回放驻留命中（含 demand 补齐）

- **在线反馈口径（当前 `TopKArgmaxPredictor`，C3 `W5_STATS_OK`）**：`predictor_compared=6080`、`predictor_hits=3469`，比值 **57.04%**。语义在 `engine/predictor_bridge.cpp:407-425`：每层用预测集合（去重 `std::set`）与实际路由专家集合求交，`hits += |actual ∩ predicted|`、`compared += actual.size()`（:423）。因此它是 **per-expert-id 的集合交集重叠率**，不是 per-token 命中率、不是 top-k 精确匹配率，也不是预取命中率；检查器仅要求 `compared>0/hits>0`（`check_w5_stats.py:48-51`）与 `hits<=compared`（:337），**没有 97.10% 之类的命中率断言**。
- **预取生命周期口径（strict-lifecycle-v2，`check_w5_stats.py:4-21,53-99`）**：`prefetch_loads=2016`（真实异步 H2D 次数）、`prefetch_hits=472`（被预取后在 demand 消费前仍驻留的“严格收益”次数，一次 load 至多计一次 hit），yield **0.2341（23.4%）**；`prediction_hits_resident=6675` 是规划期“预测专家已在槽内、无需 H2D”的驻留重叠（曾被误标为 prefetch_hits，见 checker 头注释），三者不可混用。规划漏斗守恒：`candidates=8691 == prediction_hits 6675 + loads 2016 + dropped 0 + throttled 0`（断言 :106-112）。
- **离线缓存回放口径（97.10% 的真实含义；权威来源为 predictor-fix 线 `docs/STATE.md:45,73,75`、`docs/ARCHITECTURE.md:40,1019,1082,1095,2040`；main 内转述见 `docs/reports/W9B_REPORT_20261228.md:213`）**：97.10% 是 **predictor-fix 离线 v2 缓存回放 `unified_pred80`（H=0、全局 B=80、threshold=0.01、138 槽/层、MRU+touch）的驻留命中率（cache residency hit rate）**——**不是 MLP val 分类命中率/recall，不是引擎在线实测，也不是生成质量或无阻塞结论**。回放中未命中的 **9.28 专家/token 仍由 demand 上传补齐**（预取 8.08 + demand 9.28 = 合计 17.36 专家/token≈**34.58 MiB/token**，40 tok/s≈1.45 GB/s）；2.358% 是**离线权重损失代理**（无预取 13.54 miss/token、3.58%；H=69 半分区 2.79%），**非 PPL/生成质量、非无阻塞实测**。同 checkpoint `ds_v2_p512_e30.pt`（21.04M 参数、int8≈21 MiB、sha256 `61450772…a69a3e3`）的 **MLP val 排序指标是另一组量**：plain recall@8/16/32/50 = 0.5371/0.7164/0.8475/0.9057，weighted recall（WR）@8/16/32/69 = 0.5904/0.7524/0.8681/**0.9452**（`STATE.md:73` 简称 val WR@69=0.9452；`ARCHITECTURE.md:2040`）；另有 **persistence WR@69=0.7843**（`ARCHITECTURE.md:1082`，定义不同；`W9B_REPORT_20261228.md:213` 引用的是该值），二者不可混用。**口径后果**：97.10% 成立于“demand 上传仍可补齐 miss”的回放模型；阶段 3 取消 demand-miss 补救（共享基线 §1）后，纯预取路径的驻留率/覆盖率/上传量必须用**无 demand 补齐的纯预取缓存回放 + 引擎实测**重新立基线，不得直接把 97.10% 当作新系统命中率或 SLA。当前在线运行的仍是 `TopKArgmaxPredictor`（静态规则 ASYNC-004 P1 标记其 host-probs 假异步，`check_async_blocking.py:89,501-517`），与离线 sidecar 不同模型、不同分母。
- **门的要求**：97.10% 必须按“离线缓存回放驻留命中率（含 demand 上传补齐）”引用，不得简称为“预测命中率/召回率”，也不得暗示在线可达；Q3 口径确认前，文档与报告只能并列陈述“在线 per-id 重叠 57.04%（引擎实测）/ 离线回放驻留命中 97.10%（含 demand 补齐；非 recall、非在线、非质量结论）”，禁止把 97.10% 写成当前系统实测能力或取消 demand 后的目标值，也禁止用 23.4% 预取 yield 冒充预测准确率；取消 demand 后须以纯预取重放/实测重立基线。

### 2.4 资源、卫生、寿命与性能现状（C3 独立复测）

- **流量/显存**：`runtime.gpu` H2D=10,011,425,608 B、D2H=1,464,034,080 B、copy_ops=33060、compute_ops=15971、device_bytes_peak=2,443,031,276 B、upload_count=413；`runtime.memory.peak_bytes=9,798,372,396`（≈9.13 GiB）、usable=16,635,482,079（≈15.49 GiB）；expert 累计 H2D=7,308,361,728 B；`total_slots=4080=102/层×40`；slot/assignment uploads 各 800。
- **驱逐/回收**：`evictions=11`、`evict_async_markers=11`、`host_drained_count=0`、`host_drain_wait_ms=0`、eviction host_syncs/polls=0（两口径相同）；MTP `cleanup_events_live=140`、`events_live_snapshot=271`、`ec_slots=62`、committed 24/shadow 0；canonical `events_live=323`、`event_pool_free=1`。
- **卫生**：preflight、两次 W5 `rocm_before/after`、锁内 `99_final.txt`、释放后 `100_after_release.txt` 均为 VRAM **90,603,520 B**（delta 0），KFD 空/`No KFD PIDs currently running`，`:8080` free，无残留 engine/test 进程。注意 `$EV_C3/hygiene/settle.txt` 的 `vram=0` 是驱动解析 bug（`grep -oE '[0-9]+'|head -1` 误取 `GPU[0]` 的索引 0），已附 `settle_corrected_note.txt`；任何 settle 脚本必须用 `awk '/VRAM Total Used Memory/{print $NF; exit}'`（与 `run_w5_tests.sh:173` 一致）。
- **性能**：同机 canonical 短窗 decode 约 **2.24–2.50 TPS**（`STAGE3_TRUE_ASYNC_FUSION_20261228.md:371-375`：P1 三 run 435.8/435.4/437.9 ms、2.295/2.297/2.284 TPS；W9 campaign 中位 399.3 ms=2.504 TPS，见同文 :305、:346，**不同 campaign 不可直接对比**；`PERF_ACT_W5_CHAIN_20261228.md:63,95` 记 283 chain boundaries/token、残余约 828 syncs/token）。短生成窗口内删 host sync 墙钟收益不显著，主阻塞为 demand 专家 H2D 等待与 GPU 内核时间（同文 :10、:346）；**60 TPS 仅为用户给定方向，当前无已验证路线分解，禁止预填虚数**（Q2）。
- **静态扫描（a1625bc 同 tree `2ecd87c`，D 线 2026-12-28 15:56 复扫，`$EV_C3/static/`）**：active **43 = P0×2 / P1×21 / P2×20**。P0×2 = ASYNC-001a `engine/expert_slot_pool_load.cpp:117-122`（issueExpertLoad demand=true）与 ASYNC-001b `engine/expert_cache.cpp:232-237`（planLayer demand-pin Loading drain）；P1 = ASYNC-003×5（qwen4_gdn×4/qwen4_qsa×1）、004×2、008×14；P2 = ASYNC-005×1、007×13（拆分 TU 迁移/轮询位点）、009×6（`qwen4_mtp_gpu.cpp:24,278,279,282,283,440`）；**ASYNC-002=0**（evictSlot 宿主排空已由 W9B 消除，对比无 B 的 `4eed164` 扫描 38=P0×3/P1×21/P2×14，净 −1 P0、+6 P2 迁移位点，无新增 P0/P1）。冻结基线 `a7c2f36_stage3_async_baseline.json` 为 63=P0×3/P1×52/P2×8（扫描器版本/范围不同，仅趋势对照）。

---

## 3. 验收指标体系（指标字典 + 硬门）

> 门分两类 profile：**`legacy-regression`**（阶段 2 套件：W1–W5/W7/MTP + 旧三门，保正确性与不回退，阈值冻结）与 **`stage3-continuous`**（阶段 3 新门：默认路径连续执行 + 设备侧表消费 + 预测重叠 + 页表/段表不变量）。迁移期双 profile 并行；终态切换后旧 profile 仅保留 CPU reference/调试用途（§4.3）。所有比率必须同时给分子/分母与窗口（prefill/decode 分开），禁止只报百分比。

### 3.1 连续执行与同步门（最高优先级，对应目标 1、2）

| ID | 指标（数据源 JSON 路径 / 命令） | 阶段 3 硬门（默认 profile） | 现行值/过渡值 | 失败模式 |
|---|---|---|---|---|
| SYNC-01 | 每层模块 `downloadSync` 调用数：静态扫描 ASYNC-003 + 运行时 `gpu_chain.host_boundaries` 按站点分类（`gpu_chain.sync_pipeline.host_sync_reasons[1]` 为 CHAIN 桶） | **默认路径 = 0**（`qwen4_hc/gdn/qsa/ple/moe` 站点全部设备常驻；仅 `qwen4_forward.cpp:166` TOKEN 边界保留，且计入 SYNC-02） | 283/fwd；CHAIN 桶 5640/run | 激活链回 host、D2H 往返、层间 host vector 接力 |
| SYNC-02 | `host_syncs/token`（decode 窗口：`runtime.gpu.host_syncs` 增量 ÷ stderr `decode_n`；无 decode 拆分时按 `STAGE3_PERF_GATE_PLAN.md:167` 粗上界并 WARN，不得判 PASS） | **≤1.0/token**（token 边界 logits/采样）；GPU sampling 只回 token id 后目标 **<1.0**；prefill 窗口单独报告，同样不得有逐层边界 | 全 20 fwd 口径 531.45/fwd；async 口径 308.1/fwd（废止为目标） | 逐层 sync、demand/evict 阻塞、token 边界外同步 |
| SYNC-03 | `sync_pipeline.wait_fallbacks`（`check_w5_stats.py:209`） | **=0** | 0（C3） | 流等待失败回退 host sync，说明设备依赖/事件池有缺陷 |
| SYNC-04 | `boundary_syncs` 与 `tokens`（`check_w5_stats.py:211-213`） | 每个 forward 恰好 1 次 TOKEN 类边界（lm_head）；GPU sampling 改造后改为 token-id 回传计数并更新断言 | 20=20（C3） | 边界缺失（统计/采样未完成）或多余边界 |
| SYNC-05 | 八桶求和闭合：`sum(host_sync_reasons)==runtime.gpu.host_syncs`（`check_w5_stats.py:214-220`） | **恒等**，任何新桶必须同步扩展枚举（`gpu_sync_pipeline.hpp:28-38`）与检查器，禁止裸数组 | 10629/6162 均闭合 | 计数遗漏/重复、reason 归因漂移 |
| SYNC-06 | `compute_waits`（非阻塞 compute 流 fence 等待） | 允许且应覆盖被消除的 host sync；必须 `wait_fallbacks=0`；`copy_waits` 仅 copy 流依赖 | 1600（C3） | 用 host eventSync 冒充流等待 |
| SYNC-07 | 静态 P0：ASYNC-001a/b、ASYNC-002 active 数（`check_async_blocking.py` JSON `summary`/`findings`） | **=0**（allowlist 必须有 reason/owner/expires 且经评审；到期自动 FAIL，`STAGE3_PERF_GATE_PLAN.md:191`） | 2（001a/b）；002=0 | demand 阻塞回退、evict 排空 fence |
| SYNC-08 | 静态 P1：ASYNC-003/004/008 | 清单展示；每个位点在运行时门有“已设备化/allowlist/阶段 3 后续”结论；**默认切换前 ASYNC-003=0、ASYNC-004=0**（host probs 预测器退场），008 随 MTP GPU 转正清零或 allowlist | 21（5/2/14） | 逐层边界、host 预测器、MTP 热路径阻塞 |
| SYNC-09 | 静态 P2：ASYNC-005/006/007/009 | 清单展示并逐点确认热路径；新增 P2 需在 PR 说明；不得在热路径新增 | 20（1/0/13/6） | poll 风暴、绕过 gpu_* 封装的直同步、teardown 泄漏 |

### 3.2 设备侧路由 / 段表 / 页表消费门（对应目标 3，归 02/03/05 设计）

| ID | 指标/验证 | 硬门（默认 profile） | 证据来源（建议字段/测试） |
|---|---|---|---|
| DEV-01 | per-layer host `planLayer` 调用（`engine/expert_cache.cpp:117`，现 `qwen4_moe.cpp:142` 与 `qwen4_mtp_gpu_moe.cpp:28` 各一处） | **默认 decode 路径 0 次**（CPU 预测器只发布 inactive 段表，不做每层 plan/drain）；运行时计数器 `plan_layer_calls`/`plan_layer_host_syncs` 新增并在 token 边界读取 | 新 stats 字段 + 静态 ASYNC-001b 清零双证；仅静态清零无运行时计数只给 CONDITIONAL（沿用 `STAGE3_PERF_GATE_PLAN.md:327-329` 原则） |
| DEV-02 | slot_map / assignment 每 层 H2D 上传与 fallback eventSync | 默认路径 `slot_map_uploads`/`assignment_uploads` **不再按层增长**（当前各 800/run，C3）；改为设备侧段表/表更新（D2D 或 token 边界小表发布），`moe_assign` reason 桶=0 且无 fallback | `expert.cumulative.slot_map_uploads/assignment_uploads`、reasons[3]、`gpu_chain.sync_pipeline` |
| DEV-03 | router ids/weights 设备驻留消费 | 无 `qwen4_moe.cpp:32` 类 `downloadSync(3)`；kernel 直接读 device ids/weights；`cpu_matvec_calls=0`（`check_w5_stats.py:226`，已在门内） | 站点扫描 + 设备侧 router 单测 + harness `PLUGIN_PATH_HARNESS_PASS cpu_matvec_calls=0` |
| DEV-04 | ExpertSegmentTable 设备查表 | 单测：`(layer, expert)->physical segment(slot)` 映射、双 buffer generation 切换、越界/未就绪返回定义；端到端 POC：GPU kernel 消费段表完成 grouped expert，结果与 CPU reference 一致 | 新增 `test_expert_segment_table.cpp`（纯库 + fake backend，W1 风格）+ POC 日志/JSON（§4.2） |
| DEV-05 | DevicePageTable 逻辑→物理映射（GDN/KV/indexer） | 单测：per-session/layer/kind PTE 映射、generation 双缓冲、lease 状态机（FREE/LOADING/READY/IN_USE/EVICTABLE）、表容量/越界/对齐；GPU 端到端：kernel 经页表访问与直连指针结果一致 | 新增 `test_device_page_table.cpp`、`test_state_paging_*.cpp`（归 01/05 设计，测试门归本文件） |
| DEV-06 | 页表/段表发布与切换时序 | 切换只在 token 边界 event/fence 后发生；active generation 冻结期间 CPU 只写 inactive；无“GPU 读旧表/CPU 改同表”竞争（压力测试 + 代际校验计数） | 多轮 token 边界切换测试；`generation_swaps`、`generation_stale_reads=0`（新增计数器） |

### 3.3 预测驱动异步预取与重叠门（对应目标 3，归 02 设计）

| ID | 指标 | 门限/判据 | 口径与现状 |
|---|---|---|---|
| PRED-01 | 预测质量（**口径待 Q3 确认后固化**） | 候选定义分列、不得混算：①**离线缓存回放驻留命中率**：predictor-fix `unified_pred80` 现 97.10%（H=0/B=80/thr=0.01/138 槽/MRU+touch），但 9.28 miss/token 仍由 demand 上传补齐，**非 recall、非在线、非质量结论；取消 demand 后须跑无 demand 纯预取回放重立基线**；②在线 per-id 集合重叠率（现 57.04%，`predictor_bridge.cpp:419-424`）；③MLP val 排序指标 recall@k / weight_recall@69（recall@8=0.5371、@16=0.7164、@32=0.8475、@50=0.9057；WR@69=0.9452；另 persistence WR@69=0.7843 定义不同）。**用户确认前不得把 97.10% 写成在线 SLA 或无 demand 目标**；门限建议：在线重叠率只做不回退门（≥基线 −2pp）；97.10% 仅作“含 demand 补齐的离线回放”历史参照，新离线验收须另跑纯预取回放并附数据集/预算/版本 sha | 见 §2.3；来源 `predictor-fix/docs/STATE.md:45,73,75`、`ARCHITECTURE.md:1082,1095,2040` |
| PRED-02 | prefetch coverage / yield / lead time | 报告 `coverage=预取覆盖的实际需求专家/实际需求总数`、`yield=strict_hits/loads`（现 472/2016=0.2341，`check_w5_stats.py:94-99` 强制一致）、`lead_time_ms`（发起 H2D 到该段被消费的时间差，须 > copy 耗时才构成有效重叠）、`overlap_ratio`（copy stream 与 compute stream 时间重叠占比）；yield 不得低于同口径基线，且必须随预测器升级显著改善（旧门 WARN 行 15，`STAGE3_PERF_GATE_PLAN.md:205`） | 新增 lead/overlap 埋点（设备时间戳或 stream event） |
| PRED-03 | CPU predictor 不阻塞关键路径 | 预测/规划耗时在 token 间隔内完成（sidecar 先做 CPU 延迟微基准，`W9B_REPORT_20261228.md:213`）；`predictor_host_wait_ns`、`predictor_overrun_tokens` 计数；默认路径无 host probs D2H ring 之外的逐层同步（ASYNC-004 清零） | 21.04M MLP 为候选，非已合入 |
| PRED-04 | 无 demand 补救 | 默认 profile：`demand_loads=0`、`blocking_loads=0`、`async_demand_loads=0`（终态无 demand 子系统调用；过渡期允许 demand 计数但不得有阻塞，且报告必须标注过渡）；不允许 rank9+ 替补/skip-renorm 进入关键路径（代码审查 + 静态规则） | 现状 demand_loads=1489（C3） |
| PRED-05 | 预取节流与资源上限 | 漏斗守恒保持（`check_w5_stats.py:106-117`）：`candidates == prediction_hits+loads+dropped+throttled`，节流原因（prefill/cap/watermark）求和闭合；槽位预算来自 `VramManager` 剩余显存自动规划，禁止 hardcode 138/top_k×2（共享基线 §4.2、`W9B_REPORT_20261228.md:213` 注明 138 为旧预算、运行时 102 需对齐） | 现状 102 槽/层、4080 总槽 |

### 3.4 正确性与质量门（对应目标 6）

| ID | 指标 | 门限 | 现状/工具 |
|---|---|---|---|
| Q-01 | 固定 16 ids 精确对拍 | 必须等于 `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`（`run_w5_tests.sh:29`；`check_w5_stats.py:297-299`），跨 3-run 一致；MTP 路径同 ids（:154-159） | C3 双口径 PASS，sha16 `264a18a0c0e4c3ef` |
| Q-02 | stdout text 精确/片段对拍 | 与 `/home/wpp/si-wt/baseline/cpu_base16.out` `diff -u` 为空（`run_w5_tests.sh:121-127`）；片段 `" Paris. The capital of France is not London. Therefore, the capital of France"` 逐字命中（旧门 `--expected-text`，`STAGE3_PERF_GATE_PLAN.md:264`）；空白归一化仅用于片段门 | C3 PASS |
| Q-03 | logits 数值对齐 | 新设备链 vs CPU reference：cosine ≥0.999、argmax 一致率 ≥0.95、max-abs ≤0.5（沿用 `check_mtp_gpu_alignment.py:7-10` 默认值；**主引擎 logits dump 对齐工具待建**，阈值是否随设备链浮点顺序调整由 Q1 决定，不得自行放宽） | MTP shadow 已有工具 |
| Q-04 | 小样本 PPL | 建立固定语料（建议 wikitext-2 类公开小集 + 自建中文短句集，来源/校验和入库）与 CPU reference PPL；门限建议相对偏差 ≤2%（待 Q4 确认），先出基线再设限；**当前仓库无 PPL 工具**（`grep -ri perplexity engine plugins configs` 仅命中无关子串），属新增测试资产 | 未建立 |
| Q-05 | 长文本/长上下文 | 长度阶梯（建议 128/2K/8K/32K token，400K 为架构方向而非本次门限）下：ids 前段一致、页表映射无越界、KV/indexer 协同驱逐后可重建、VRAM 不超容量门、无 KFD 残留；每级独立证据目录 | 现有 QSA 长上下文报告 `docs/reports/QSA_LONG_CONTEXT_CROSSCHECK_20261227.md` 可作起点 |
| Q-06 | 组合顺序/浮点容差 | MoE weighted combine 顺序变化（参考 ProMoE 可交换性讨论，`W9B_REPORT_20261228.md:221`）可能使 ids 翻转：若发生，必须附 logits 裕量（top1-top2 margin）、cosine/PPL 证据与用户批准，**不得**直接改期望 ids 或覆盖 baseline | 待设备化后实测 |
| Q-07 | 插件路径无 CPU 回退 | `PLUGIN_PATH_HARNESS_PASS`：`compute_ops=13900`、`w4_expert_plans=800`、`cpu_matvec_calls=0`（C3）；插件导出符号仅 `clevis_plugin_descriptor/entry`（`run_w5_tests.sh:84-91`，违规 exit 33） | PASS |

### 3.5 显存、寿命与卫生门（对应目标 5、7）

| ID | 指标 | 门限 | 现状/工具 |
|---|---|---|---|
| MEM-01 | 物理 VRAM 峰值（1Hz 探针，`vram_peak_probe.sh`） | **≤14 GiB**（旧异步门行 21；或按容量门 `CAPACITY_DEFAULTS` 与 `VramManager` 预算双证；当前峰值 9.13 GiB、usable 15.49 GiB，余量需在报告写明口径） | C3 `memory.peak_bytes=9,798,372,396` |
| MEM-02 | 套件后 VRAM 回基线 | before→after delta ≤256 MiB（容差）；**同一套件硬不变量 delta=0**（`STAGE3_PERF_GATE_PLAN.md:212`）；空闲底噪以 preflight 实测为准（现 90,603,520 B；脚本常量 88,506,368 待更新，Q6） | C3 delta=0 B |
| MEM-03 | 事件池/事件存活斜率 | `events_live` 斜率 `|slope|≤0.1/token` 且极差 ≤2（旧门行 16）；`event_pool_free≤4096`、`events_live<5000`（`check_w5_stats.py:222-224`）；canonical cleanup `events_live=140` 为当前基线，新增路径不得使其单调增长 | C3 live=323、cleanup=140、free=1 |
| MEM-04 | 无 IN_USE/保护集驱逐 | 新增 `evictions_in_use`/`evictions_protected` 计数器，必须 **=0**；驱逐候选仅限 READY 且非当前/下一组保护集（共享基线 §1.4、§4.2）；单测构造 IN_USE 槽强制驱逐请求，断言被拒绝/延后 | 现 `evictions=11`、`host_drained=0`，但尚无 IN_USE 分类计数 |
| MEM-05 | lease/generation 对齐与无 UAF | 复用 `memory/include/shallow_infra/memory/vram_manager.hpp:73-81` 的 `retain/release/release_after(fence)/reap` 语义；新增：页/段 generation 与 lease 一致性检查、fence 完成前不得覆盖（`release_after`）、stale generation 访问计数=0；压力用例（多 token 切换 + 会话 resume）后 lease 全部 retired/reaped | 库已有 lease/fence 原语，DevicePageTable 未实现 |
| MEM-06 | 无泄漏（host/device） | 套件前后 `VramManager` alloc/lease 计数、event pool created/reused/free、session 数回归；多轮（如 20 个 canonical run 或长上下文）后无单调增长；`release_calls` 等纳入报告 | PERF_ACT 有 release_calls 对比（`PERF_ACT_W5_CHAIN_20261228.md:71`） |
| HYG-01 | 进程/端口/KFD | `:8080` 不可监听、无 llama-server、无本 worktree 残留 `shallow-infra-engine/test_*` 进程、KFD 无本 worktree PID（他线 foreign PID 只记录不杀，`run_w5_tests.sh:179-227`）；测后 `flock -n` 探测 `LOCK_FREE` | C3 全过 |
| HYG-02 | 锁纪律 | 全 GPU 段外层 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock`；脚本自带内层 flock 时，外层驱动必须用同目录去 flock 副本（§5.2），禁止同锁新 fd 嵌套自死锁；`flock -n` 探测到占用就等待/记录，不杀他线进程 | 已在 C3 验证 |

### 3.6 性能 benchmark 门（对应目标 6，方向 60 TPS）

- **固定负载**：模型 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`（2 分片 Q4_K_XL）、spec `configs/qwen4-35b-a3b.json`（40 层=30 recurrent+10 attention、compress_ratio=4、256 experts/top8、MTP first_block=40/n_blocks=1）、`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu --stats-out`；固定 prompt `"The capital of France is"`（`run_w5_tests.sh:27-29,113-118`）。
- **口径**：prefill（5 fwd）与 decode（15 fwd）窗口分开；报每 forward/每 decode token wall（ms）、decode TPS（tok/s）、`host_syncs/token`、各 reason 桶、`demand_miss_wait_*`、H2D/D2H B/token、prefetch yield/lead/overlap、`events_live` 斜率、VRAM 峰值/回退；MTP 另报 draft acceptance 与端到端 TPS（当前 7/10=0.70，C3）。
- **重复与统计**：同机、同二进制、同口径 **3-run 中位数**（`run_perf.sh:64` REPS=3），报告 min/max/极差与变异系数；先 warmup 1 次（不计入）；锁内确认无 foreign KFD 进程再测；禁止与不同 campaign（如 W9 399.3 ms 与 P1 435.8 ms）直接比绝对值（`STAGE3_TRUE_ASYNC_FUSION_20261228.md:346`）。
- **回归门（迁移期）**：decode TPS 对冻结基线回落 >10% FAIL（旧门行 18），**无绝对 TPS 地板**（`STAGE3_PERF_GATE_PLAN.md:208`）；H2D bytes/token 对 a7c2 ref 超 +15% WARN（行 14）。
- **阶段 3 目标门（分阶段，阈值在对应 POC 退出评审时由用户确认后冻结，本文件不预填虚数）**：P0 纯库阶段只设功能/单测门；P1 POC-Paging 设页表正确性 + 容量门；P2 POC-Continuous 设 SYNC-01/02/03 + DEV-01/02 + 质量门；P3 预取重叠与性能爬坡设 PRED-02 overlap/lead 与 TPS 阶梯；**60 TPS 为架构方向（共享基线 §5.5），在达到前每阶段只报告实测中位与环比，不得在文档/PR 中宣称“已达 60 TPS”或编造中间目标值**；达到 60 TPS 的前提假设（decode 单流/上下文长度/MTP 开关/量化精度/是否 GPU sampling）必须先由 Q2 澄清。
- **测量防假阴性**：VRAM settle 用字节字段解析（§2.4 bug 教训）；计时用引擎 stderr 时间行与 stats 双源对账；若 3-run 极差 >10% 或锁内出现 foreign PID，本次结果标记 INVALID 并重跑，不得取最优 run 充数。

---

## 4. 测试命令矩阵与旧门升级/退役

### 4.1 现有套件命令（main@a1625bc，可直接执行；GPU 命令请在外层 flock 内或确认脚本自带锁）

```bash
cd /home/wpp/si-wt/test-gates-design   # 或任意 a1625bc worktree
source /home/wpp/shallow-infra-p0/env.sh

# CPU + GPU 基础套件（脚本内自带 flock；若已持外层锁，用 §5.2 副本去内层 flock）
bash engine/tests/run_w1_tests.sh
bash engine/tests/run_w2_tests.sh
bash engine/tests/run_w3_tests.sh
bash engine/tests/run_w4_tests.sh            # CPU 六二进制；--gpu 额外冒烟
bash engine/tests/run_w4_tests.sh --gpu
bash engine/tests/run_w5_tests.sh           # canonical 16-token + checker + MTP + 卫生
bash engine/tests/run_w7_sync_pipeline.sh
bash engine/tests/run_w7_device_act.sh      # default vs SI_W7_DEVICE_ACT=1 A/B
bash engine/tests/run_mtp_gpu_tests.sh

# 离线/审核分支工具（位于 gpu/gpu-audit worktree，纯 CPU 扫描与聚合不占 GPU）
cd /home/wpp/si-wt/gpu-audit
python3 engine/tests/perf/check_async_blocking.py --repo /home/wpp/si-wt/test-gates-design \
  --json-out /tmp/async_static.json --md-out /tmp/async_static.md
# 性能套件（GPU；默认自带 fd9 flock，勿再套外层锁，见 §5.2）
bash engine/tests/perf/run_perf.sh --full --reps 3 \
  --async-gate --async-baseline engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \
  --expected-ids "11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338" \
  --expected-text "Paris. The capital of France is not London"
# 三门离线重放（不占 GPU）：见 STAGE3_PERF_GATE_PLAN.md:276-298
```

### 4.2 阶段 3 新增测试门（设计要求，随对应 POC 实现；本设计 PR 不实现）

| 新套件（建议命名，归对应实现线） | 类型 | 通过判据 | 证据字段/文件 | 对应门 |
|---|---|---|---|---|
| `test_device_page_table.cpp` + `run_paging_unit.sh` | CPU 纯库（fake backend，W1 风格） | PTE 映射/越界/对齐、双 buffer generation、lease 状态机与 `release_after` fence、并发发布（单线程语义下的代际切换）全过 | 测试 checks 数 + `paging_unit_<ts>.log` | DEV-05、MEM-05 |
| `test_expert_segment_table.cpp` + `run_segment_unit.sh` | CPU 纯库 | `(layer,expert)->slot(s)` 映射、segment group 对齐、free/inactive/active 状态、保护集拒绝驱逐、generation swap 原子性 | 同上 | DEV-04、MEM-04 |
| `test_state_paging_session.cpp`（GDN/KV/indexer 协同） | CPU+GPU 可选 | per-session/layer 页映射；KV 驱逐联动 indexer 页失效/重建；GDN state 换出/恢复数值一致（对拍小张量） | 页表 trace JSON、数值 diff | DEV-05、Q-05 |
| `run_paging_poc.sh`（POC-Paging 端到端） | GPU 独占 | 固定短负载下页表路径 kernel 与直连路径 ids/text 一致；VRAM 峰值/回退达标；无 IN_USE 驱逐、无 stale generation 读 | `paging_poc_stats.json`、rocm 快照 | §6 POC-Paging |
| `run_continuous_poc.sh`（POC-Continuous） | GPU 独占 | 默认 profile 下 ASYNC-003=0、CHAIN 桶=0、SYNC-01/02/03 达标；`plan_layer_calls=0`、slot/assignment uploads 不按层增长；ids/text 一致；3-run 中位 TPS 不低于迁移基线 −10% | `continuous_stats.json`、`gate_stage3_continuous.*` | SYNC/DEV 全组 |
| `run_prefetch_overlap.sh` | GPU 独占 | lead_time>copy 耗时的段比例、copy/compute overlap_ratio、CPU predictor 无 overrun、demand=0、yield/coverage 报告；预测器版本与数据集 sha 入证据 | `prefetch_overlap.json`（stream event 时间戳） | PRED-01..05 |
| `run_sampling_tokenid.sh`（可选终态） | GPU | GPU sampling 只回 token id 时每 token host sync<1；采样分布与 logits 回传路径在 temp=0 下 ids 一致 | 新 stats 字段 | SYNC-02 |
| `run_quality_ppl.sh` + 语料清单 | CPU/GPU | Q-04 门限；语料 sha256、reference 版本、PPL 原始值与差值 | `quality_ppl.json` | Q-04 |
| 长上下文阶梯 `run_longctx.sh --length 128,2048,8192,32768` | GPU 独占 | Q-05 全项；每级独立目录与 VRAM/页表计数 | `longctx_<n>/` | Q-05、MEM-01 |

### 4.3 旧门升级、双 profile 与退役纪律（禁止放宽掩盖回退）

1. **保留不动（legacy-regression）**：W1–W5、W7 两个 runner、MTP 对齐、旧 w6 `DEFAULT_THRESHOLDS`、容量门 `CAPACITY_DEFAULTS`、卫生检查与固定 ids/text 基线。它们是阶段 2 行为的回归安全网；任何重构不得让其静默失败，失败即 NO-GO。
2. **过渡升级（不删旧断言，新增并列断言）**：
   - `check_w5_stats.py` 现有 W7 断言（`per_fwd<=700` 等，:227-232）是相位 2 天花板，**保留**；新增 `stage3-continuous` 检查器（建议 `check_stage3_gates.py`，纯标准库，读同一 stats JSON + 静态扫描 JSON），其阈值来自 §3 并在 POC 退出评审冻结；两检查器分别输出 `gate_legacy.*` 与 `gate_stage3.*`，rc 独立。
   - 旧 `ASYNC_DEFAULTS` 23 行（审核分支 `STAGE3_PERF_GATE_PLAN.md:189-213`）在迁移期继续产出 `gate_async.*`；其中 demand 相关行（#9-12、#14-15 等）在终态被 PRED-04（demand=0）、PRED-02（yield/overlap）取代时，**以新门 FAIL 条件替代并在 `DESIGN_LOG.md` 记录替代关系**，不得直接删除历史基线 JSON。
   - 静态扫描规则不删：ASYNC-001/002 终态要求 active=0；ASYNC-003/004 随设备化/预测器替换清零；allowlist 条目必须有 owner/expires，过期自动 FAIL（旧门行 1 已有此约束）。
3. **退役时点**：仅当生产默认 profile 切换到 continuous（§6 P3）且连续两个审核周期（或一个完整发布窗口）新门全绿、旧门无新增失败，才允许把 legacy 中“阶段 2 过渡专用”的 demand/async 环境变量口径（`SI_W5_EXPERT_ASYNC_DEMAND`、`SI_W7_DEVICE_ACT` opt-in）降级为调试路径；**ids/text、卫生、容量、静态 P0 门永不退役**。
4. **禁止行为**：为过门下修 `per_fwd<=700`、放宽 cosine/VRAM/容差、替换 `cpu_base16.out`、跳过 W4/W5、用单次最优 run 替代 3-run 中位、把他线 worktree 的日志当本线证据；违反任一即 NO-GO 并在报告列明。

---

## 5. Benchmark 与实测规程（防假阴性、可复现）

### 5.1 锁与串行

- 唯一 GPU 锁 `/home/wpp/si-wt/.gpu_test.lock`，等待上限 `flock -w 3600`；`flock -n` 探测，占用则等待并记录 holder（`fuser`/`lsof` 或 `/proc/locks`），不杀他线进程（`STAGE3_PERF_GATE_PLAN.md:301-307`）。
- GPU 一次只跑一个测试体；并行线（01/02/03/05 实现 POC）共享同一锁排队，禁止并行 GPU 作业。

### 5.2 外层锁包裹脚本时的内层 flock 处理（C3 实测教训）

- `run_w2_tests.sh:170`、`run_w4_tests.sh:96`、`run_w5_tests.sh:99`、`run_w7_*.sh`、`run_perf.sh:173` 等自带 flock；外层再套同一把锁会因**独立 open file description** 自死锁（C3 已实测）。
- 外层驱动做法（C3 验证可行）：在候选 worktree 的 `engine/tests/` 生成同目录副本 `_cN_wN.sh`，用 `sed -E 's/flock -w 3600 [^ ]* bash -c/bash -c/'`（按各脚本引号形式调整，W1/W3/W5 单引号块、W2 双引号单行、W4 字面路径+反斜杠续行分别处理）**仅删除内层 flock 包装行**，`diff` 存档到证据目录 `wrapper_diffs/`，`bash -n` 校验后由外层 `flock -w 3600 <lock> bash inner.sh` 顺序执行；不得修改原脚本（原脚本仍供直接调用）。
- `run_perf.sh` 已提供 `PERF_LOCK_HELD=1` 约定（`run_perf.sh:164-173` 注释），外层持锁时优先用该开关，避免 sed。

### 5.3 运行前后卫生与 settle

1. preflight：`rocm-smi --showmeminfo vram` 取 `VRAM Total Used Memory (B)`（awk 取最后一列，勿取 `GPU[0]` 的 0）、`/sys/class/kfd/kfd/proc` 列表、`ss -ltn` 查 `:8080`、`pgrep -af 'shallow-infra-engine|test_'`、`flock -n` 探测；存 `hygiene/00_preflight.txt`。
2. 每个 W5/性能 run 保存 `rocm_before.txt`/`rocm_after.txt`/`rocm_pids_after.log`（脚本已自动生成于 `build/w5-logs/`，归档到 EV）。
3. 释放锁后再做一次 settle 轮询（建议 4 次×4 s）：以**字节数**判定回到 preflight ±256 MiB、KFD 空、`:8080` free、无本 worktree 进程；settle 解析 bug 必须在驱动脚本修复并留更正说明（C3 `settle.txt` 教训）。
4. 不启动 llama-server；若发现 `:8080` 监听，记录进程归属并停止本线测试，不擅杀他线服务。

### 5.4 证据目录与报告模板

- 每次独立审核/benchmark 建 `docs/reports/perf_runs/<YYYYMMDD_HHMM>_<short-sha>_<line>_<topic>/`（与现有命名一致），至少含：`{w1..w5}/run.log+exit`、`w5_*/w5-logs/`（stats JSON、mtp stats、harness log、rocm 快照、stdout/stderr、baseline diff）、`hygiene/`、`static/`（扫描 JSON/MD+scanner.log）、`wrapper_diffs/`、`cN_metrics_summary.json`（机器可读汇总）、`tracked_dirty.txt`（候选树 git status）、`DONE`（outer rc 与结束时间）。
- 报告必含：候选 commit 与 tree、PR 状态（`gh pr view` 或 `git ls-remote refs/pull/N/head`，TLS 超时重试）、独占窗口起止与 pid、六步/套件 rc、§3 全部门的 PASS/WARN/FAIL/UNKNOWN 表、before/after 对照、卫生原始快照、静态扫描对比、复现命令、未决条件（区分阻断项与阶段 3 后续项）、GO/NO-GO 结论。
- 提交到审核分支时显式 `git add <paths>`，禁 `git add -A`；不提交 `.review-*` worktree、`__pycache__/`、`.o/.a/.so/.gguf` 等二进制（C3 归档时曾混入 `w1/archive_w1/`，提交前必须清理）。

---

## 6. 分阶段门与退出准则

| 阶段 | 范围（实现归 01/02/03/05，本文件定门） | 进入条件 | 退出准则（全部满足才进下一阶段） |
|---|---|---|---|
| **P0 文档 + 纯库单测** | 00–06 设计评审；`PhysicalPagePool/VramPagePool`、`DevicePageTable`、`ExpertSegmentTable` 纯库与单测（不接 GPU 主路径）；门检查器骨架 `check_stage3_gates.py` | 共享基线与 00/04 评审通过；Q1–Q4 有初步结论 | 单测全绿（含 lease/generation/驱逐保护/越界）；`check_stage3_gates.py` 能对现有 `$EV_C3` JSON 产出 UNKNOWN/基线报告且不误判 PASS；本文件评审合入 |
| **POC-Paging** | GDN/KV/indexer 状态软件分页端到端 POC（独立 worktree/分支） | P0 退出；显存预算与页大小经容量门确认 | `run_paging_unit.sh` + `run_paging_poc.sh` 全过；Q-05 短长度阶梯 ids 一致；MEM-01/02/03/05 通过；无 IN_USE 驱逐、无 stale generation；VRAM 峰值 ≤14 GiB；证据目录齐全 |
| **POC-Continuous** | 设备常驻 HC/GDN/QSA/PLE/MoE 激活链 + 设备 router/段表消费 + 双 buffer generation（03 主线） | POC-Paging 退出；04 同步债务账本逐项有处置 | **默认 profile**：SYNC-01 每层 downloadSync=0、SYNC-02 ≤1/token（decode 口径）、SYNC-03=0、SYNC-04/05/06 通过；DEV-01/02/03 达标；静态 ASYNC-001/002/003/004=0（008 有 allowlist 或清零）；Q-01/02/03/07 通过；MEM-04/05 计数为 0；3-run TPS 对迁移基线回落 ≤10%；`SI_W7_DEVICE_ACT` 不再是门的必要开关 |
| **P3 预测重叠与性能爬坡** | 预测器升级（MLP sidecar 或等价）、copy/compute 重叠、token-id 采样、MTP 设备化转正、长上下文 | POC-Continuous 退出；Q2/Q3 决策冻结 | PRED-01 口径达标（无 demand 纯预取回放/引擎实测达到用户确认的新门限；旧 97.10% 为含 demand 补齐的离线回放值，仅作历史参照；或用户确认的在线 SLA）、PRED-02 overlap/lead 达标且无 CPU overrun、PRED-04 demand=0；Q-04 PPL 与 Q-05 长上下文达标；性能按实测阶梯改善并向 60 TPS 方向给出路线（含每阶段实测，不虚报）；MEM-06 长稳无泄漏 |
| **生产默认切换** | 默认 profile 切换；旧 demand/device-act 环境变量降级调试；文档/基线/PR 流程更新 | P3 连续两个审核周期全绿；用户批准 | 新门成为 PR 合并必需；legacy 门仅保留回归项（§4.3）；main 上 `run_w5_tests.sh` 默认即 stage3-continuous；卫生/容量/质量门无豁免；发布说明列明口径变化 |

> 任一门 FAIL：NO-GO，修复后从受影响套件重跑（GPU 一次一个），不得只重跑失败单点而跳过相邻回归；WARN/UNKNOWN 必须在报告中列 owner 与后续阶段，不得在缺埋点时判 PASS（旧门行 8 精神，`STAGE3_PERF_GATE_PLAN.md:198,217-219`）。

---

## 7. 开放问题 / 需用户决策（阻断阈值冻结，不阻断本设计文档合入）

- **Q1 质量容忍度**：ids 精确一致是否始终为硬门？MoE combine 浮点顺序/设备内核差异导致个别 token 翻转时，接受“logits cosine≥0.999 + argmax≥0.95 + PPL 偏差≤2% + margin 证据 + 用户批准”的替代门，还是要求全路径 bit/ids 一致？`cpu_base16.out` 永不覆盖，新基线另存。
- **Q2 60 TPS 目标路线**：60 TPS 的口径（decode 单流还是聚合、上下文长度、是否开 MTP、Q4_K_XL 量化、是否 GPU sampling 只回 token id、MI50 单卡）？是否接受分阶段实测阶梯（当前 2.24–2.50 TPS，约 24× 差距），并由用户确认各阶段中间目标，而非在设计中预填数字？
- **Q3 “97.10% 命中”口径（含 demand 补齐的离线回放值，非在线 SLA）**：97.10% 已核实为 predictor-fix 离线 v2 缓存回放 `unified_pred80`（H=0/B=80/threshold=0.01/138 槽每层/MRU+touch）的**驻留命中率，且 9.28 miss/token 由 demand 上传补齐**（`predictor-fix/docs/STATE.md:45,75`、`ARCHITECTURE.md:40,1019,1095,2040`）：它不是 MLP val recall（plain recall@8 仅 0.5371；weight_recall@69=0.9452、persistence WR@69=0.7843 为另外两个指标）、不是在线实测、不是质量/无阻塞结论；**取消 demand 后纯预取的驻留率/覆盖率/上传量如何用“无 demand 补齐的纯预取缓存回放 + 引擎实测”重立基线**？在线 SLA 采用 per-token/per-layer/top-k overlap 中哪一种（当前在线 per-id 交集 57.04%）？在线指标是否先统一为“每 token 预测集合覆盖实际 top-k 的比例”并补埋点？
- **Q4 PPL 数据源**：采用哪个公开语料（wikitext-2/103、中文 C4 子集等）与 CPU reference 实现/精度？PPL 容差（建议 ≤2%）与长文本长度阶梯（128/2K/8K/32K，400K 是否本阶段范围）？
- **Q5 显存门限**：14 GiB 峰值硬门与当前 usable 15.49 GiB / peak 9.13 GiB 的关系；长上下文页池+专家双缓冲同时驻留时的预算公式（按 `VramManager` 剩余显存动态规划，禁止魔法数）与 OOM 行为（fail-closed vs 降级上下文长度）。
- **Q6 卫生常量与基线更新**：是否批准把 `run_w5_tests.sh:174` 的 `88506368` 改为 preflight 动态基线（或更新为 90,603,520 B 并注明驱动底噪）？该改动属实现 PR，不在本文档范围。
- **Q7 门工具合入路径**：`run_perf.sh/perf_metrics.py/check_async_blocking.py/STAGE3_PERF_GATE_PLAN.md` 目前仅在审核分支 `gpu/gpu-audit`（`df355e5`），是否由 D 线整理为独立 PR 合入 main（含 baselines 与 README），再在其上新增 `check_stage3_gates.py`？避免阶段 3 门长期只存在于审核分支。
- **Q8 多会话/多实例**：MEM-05/Q-05 的多会话页表协同与多实例（虚拟 kernel）是否进入阶段 3 门，还是仅单会话 canonical + 长上下文？

---

## 附录 A：复现命令速查（C3 基线，审核分支证据）

```bash
# 0) 候选树与 PR 状态（不切主工作区）
git -C /home/wpp/si-wt/test-gates-design fetch origin main pull/4/head
git -C /home/wpp/si-wt/test-gates-design rev-parse a1625bc^{tree} 2ecd87c^{tree}   # 均为 40f45ee…
gh pr view 4 --repo Nexus-Aethra/shallow-infra --json headRefOid,mergeable,mergeStateStatus

# 1) 独占串行（外层 flock；脚本自带内层 flock 时用同目录去 flock 副本，见 §5.2）
flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c '
  cd /home/wpp/si-wt/test-gates-design
  bash engine/tests/run_w1_tests.sh && bash engine/tests/run_w2_tests.sh && \
  bash engine/tests/run_w3_tests.sh && bash engine/tests/run_w4_tests.sh && \
  bash engine/tests/run_w4_tests.sh --gpu && \
  bash engine/tests/run_w5_tests.sh && \
  SI_W5_EXPERT_ASYNC_DEMAND=1 bash engine/tests/run_w5_tests.sh'

# 2) 静态扫描（纯 CPU，审核分支工具）
python3 /home/wpp/si-wt/gpu-audit/engine/tests/perf/check_async_blocking.py \
  --repo /home/wpp/si-wt/test-gates-design \
  --json-out /tmp/stage3_static.json --md-out /tmp/stage3_static.md

# 3) 关键计数抽取（C3 用过的字段路径）
python3 - <<'PY'
import json
for tag,p in [("def","/home/wpp/si-wt/gpu-audit/docs/reports/perf_runs/20261228_1525_2ecd87c_b_pr4_c3_review/w5_def/w5-logs/qwen_gpu_stats.json"),
              ("async","/home/wpp/si-wt/gpu-audit/docs/reports/perf_runs/20261228_1525_2ecd87c_b_pr4_c3_review/w5_async/w5-logs/qwen_gpu_stats.json")]:
    d=json.load(open(p)); g=d["runtime"]["gpu"]; sp=d["gpu_chain"]["sync_pipeline"]
    print(tag, "host_syncs=",g["host_syncs"], "reasons=",sp["host_sync_reasons"],
          "h2d=",g["h2d_bytes"], "peak=",d["runtime"]["memory"]["peak_bytes"],
          "blocking=",d["runtime"]["async"]["demand_miss"]["blocking_loads"],
          "drained=",d["runtime"]["async"]["eviction"]["host_drained_count"])
PY

# 4) 卫生
source /home/wpp/shallow-infra-p0/env.sh
rocm-smi --showmeminfo vram | grep "Total Used"; ls /sys/class/kfd/kfd/proc; ss -ltn | grep ':8080' || echo ":8080 free"
```

## 附录 B：关键证据文件索引

- D 线 C3 独立复核报告（审核分支）：`/home/wpp/si-wt/gpu-audit/docs/reports/REVIEW_B_PR4_C3_2ECD87C_20261228.md`（commit `df355e5`）；证据目录 `docs/reports/perf_runs/20261228_1525_2ecd87c_b_pr4_c3_review/`（含 `c3_metrics_summary.json`、`static/2ecd87c_static.{json,md}`、`hygiene/settle_corrected_note.txt`）。
- 阶段 2 同步/边界账本：`docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md`（§4.1 283 清单、§8 门表、§11 实测）、`docs/reports/PERF_ACT_W5_CHAIN_20261228.md`、`docs/reports/W9B_REPORT_20261228.md`（§7 阶段 3 计划；:213 转述的 97.10% 口径以 predictor-fix 原始回放定义为准——含 demand 上传补齐的离线缓存回放驻留命中率，非 recall/在线/质量结论）、`docs/reports/STAGE3_KERNEL_FUSION_INVENTORY.md`。
- 门计划与 harness（审核分支，待 Q7 合入）：`/home/wpp/si-wt/gpu-audit/docs/reports/STAGE3_PERF_GATE_PLAN.md`、`engine/tests/perf/{run_perf.sh,perf_metrics.py,check_async_blocking.py,README.md}`、`engine/tests/perf/baselines/`。
- 共享基线：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`；设计文档索引：`docs/design/README.md`（协调线 `gpu/design-arch-docs`）。

---

*本文件为测试验收设计，不构成实现完成声明；所有“当前值”均标注了测量口径与证据位置，阶段 3 目标值除已冻结的旧门阈值（注明来源）外，均须在对应 POC 退出评审经用户确认后冻结，禁止提前虚报。*
