# feat(w7-01): 统一异步同步管线 P1 + 设备常驻 HC 激活链 P2（flag-gated，默认关）

## TL;DR / 阶段范围

- 交付 W7-01「统一异步同步管线」**P1**（统一 token generation、8 类 sync reason 分桶、事件池与 `stream_waited` 双向回收、MoE map/assign 两同步改 compute-stream 依赖、非阻塞 `waitForCompute` + fail-closed 兜底）。
- 交付阶段 3 **P2「设备常驻 HC 激活链」**：`SI_W7_DEVICE_ACT=1` 时 HC residual/mixed/head-logits 常驻 HBM，删除逐层 HC combine/head 的 host `downloadSync`；**默认关闭，默认路径保持旧行为**（另有 `SI_W7_SYNC=0` 可整体回退 P1）。
- 全部测试与 16-token 对拍通过；ids/text 与基线逐字一致；计数守恒、无泄漏、卫生达标。
- **阶段 2（P1+P2，flag-gated）范围请按 GO 审；阶段 3 真异步总门对 A 仍 FAIL 属预期**（剩余逐层 boundary + B 范围 P0×3 + 融合内核/埋点），详见文末「阶段 2 GO vs 阶段 3 待做」。
- 不 merge main、不 push main；合并由 Main 统一处理。

> **评审提示给 D**：你此前的 `.review-a` 快照在 `d952e14`，**不含工作区未提交的 P2**（`qwen4_forward.cpp/qwen4_hc.cpp/qwen4_impl.hpp/qwen4_stats.cpp` + `check_w7_device_act.py/run_w7_device_act.sh`）。请以本 PR **最新 HEAD `94ab938`** 重新核对/复审；P2 是 `d952e14` 之后的独立提交 `94ab938`，未 amend、未改写 `d9b7a77..d952e14` 复审区间。

## 堆叠说明（commit 边界，重要）

- 分支基点 `a7c2f36`（= 当前 `origin/main`），**0 behind / 6 ahead，与 main 无冲突**。
- `0a41422 perf(w5): device-resident GPU chain (#563)` 是 perf-act W5 设备常驻链（等价 `perf-act` 分支 `7fd7a32`，同 subject）按既定堆叠任务 rebase 为**首个提交**；其 19 文件 +1321/−310 与 `docs/reports/perf-act-20261228/` 证据来自 perf-act 线，**不在 W7-01 增量评审范围**。如 Main 希望拆分，可先合 perf-act PR 再 rebase 本分支。
- **W7-01 A 线增量** = `ca14216`（设计）+ `d9b7a77`（P1）+ `e8864c6`（Stage3 文档）+ `d952e14`（事件池加固）+ `94ab938`（P2）：18 文件 **+1747/−76**。
- 全 PR vs `origin/main`：30 文件 **+3043/−361**（含 perf-act 底座与文档）。

## 改动清单（W7-01 A 线）

### P1 `d9b7a77` + 加固 `d952e14`

- 新增 `engine/gpu_sync_pipeline.{hpp,cpp}`：token generation 生命周期、8 桶 `host_sync_reasons[8]`（`[OTHER, CHAIN_BOUNDARY, TOKEN_BOUNDARY, MOE_ASSIGN, DEMAND_MISS, INIT, TEARDOWN, COPY]`，sum 精确等于 `host_syncs`）、事件池（created/reused/free/live）、compute/copy stream 依赖封装。
- `engine/gpu_hip.cpp`：事件池分配/回收与 **`stream_waited` 双向回收**（copy 流 `eventWaitCopy` 引用的 event 不得被回收，`d952e14` 修第二处竞态）；marker 与非阻塞 wait 原语。
- `engine/gpu_runner.{hpp,cpp}`：runner 接入统一管线与 token 边界。
- `engine/qwen4_moe.cpp`：map/assign 两处 host `gpu_event_sync` 改为 compute stream `waitComputePreferred`（stream 依赖，非阻塞）；`waitForCompute(il)` 覆盖全部 Loading（含未来 demand_async），失败 fail-closed 回退 `eventSync` 并计入 `wait_fallbacks`；保留层末 `endStep()` 幂等兜底。
- `engine/qwen4_forward.cpp` / `qwen4_stats.cpp` / `qwen4_impl.hpp`：token 边界、reason scope、`sync_pipeline` JSON 遥测（`tokens/generation/compute_waits/copy_waits/wait_fallbacks/boundary_syncs/event_pool_*/host_sync_reasons`）。
- 测试：`tests/test_w7_sync_pipeline.cpp`（**683 checks**，含 T2b 双向回收用例）、`tests/run_w7_sync_pipeline.sh`；`tests/check_w5_stats.py` 增加 `W7_SYNC_OK` 断言（`compute_waits>0`、`wait_fallbacks==0`、`boundary_syncs==tokens`、reasons 长度 8 且求和守恒、事件池阈值、`cpu_matvec_calls==0`、`per_fwd<=700ms`）。
- 回退开关：`SI_W7_SYNC=0` 走旧同步路径。

### P2 `94ab938` — 设备常驻 HC 激活链（`SI_W7_DEVICE_ACT=1`，默认关）

- `qwen4_hc.cpp`：新增设备侧 `hc_mix` / `hc_combine` / `hc_res_upload`，residual 原地更新、device inject；旧 host 路径完整保留（`SI_DUMP_DIR` dump 强制 legacy）。
- `qwen4_forward.cpp`：forward 起始一次性上传 HC residual；attn/ffn 走设备 mix + `hc_combine_device`；head 用设备 `hc_mix_launch` + `matvecDev` 写入新槽 `kSlotHeadLogits`，仅在 TOKEN 边界一次性 `downloadSync({logits,res},2)` 后 `endToken()`；PLE 层 host `res` 刷新保留为正确性边界；修复 dev head 路径 `w3_vec_ops` 计数 parity（5440，与默认一致）。
- `qwen4_impl.hpp`：纯追加 `kSlotHeadLogits` 槽与设备辅助方法（带默认参数，不改既有 ABI 调用）。
- `qwen4_stats.cpp`：`sync_pipeline.device_activation` 布尔字段。
- 新增自动对拍门 `tests/check_w7_device_act.py` + `tests/run_w7_device_act.sh`（可执行；脚本按自身路径推导 worktree，锁/模型/env 均可用环境变量覆盖）：
  - 强制 `SI_W7_DEVICE_ACT=0` 与 `=1` 背靠背各跑一次；断言 ids/text 与权威一致、`boundary_syncs==tokens`、`wait_fallbacks==0`、`compute_waits>0`、reasons 长度 8 且求和==`host_syncs`、事件池阈值；
  - dev 严格小于默认的 `host_syncs/host_boundaries/CHAIN` 桶，TOKEN 桶两 run 相等且==tokens；
  - 14 项 expert 调度计数逐项相等（`demand_hits/demand_loads/prefetch_hits/prefetch_loads/prediction_hits/evictions/slot_map_uploads/assignment_uploads/expert_h2d_bytes` 等）；h2d/d2h/copy_ops 不增；
  - 卫生：进程退出后轮询 VRAM 至底噪（容差 +256MiB）、KFD 无残留 PID、`:8080` 空闲；`flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行（脚本内部加锁，勿外层套锁）。

## 测试与证据（gfx906 = Radeon Pro VII / MI50 同 die，16 GB HBM2，wave64）

### 1) 全量回归（2026-12-28 12:36–12:53，GPU 锁内串联，`ALL_P2_REGRESSION_GREEN`）

| 套件 | 结果 | 时间 |
|---|---|---|
| `run_w7_device_act.sh` | `DEVICE_ACT_OK` + `DEVICE_ACT_RUNNER_OK` | 12:36:51 |
| W7 同步管线单测 | `W7_SYNC_PIPELINE PASS checks=683 failures=0` / ALL GREEN | 12:36:58 |
| W5 运行时+统计（含 Qwen ids/text 对拍、MTP smoke） | `W5_TESTS: ALL PASSED`（`PASS: Qwen4 generated ids match baseline` + `W7_SYNC_OK`） | 12:42:35 |
| W1 | ALL GREEN | 12:47:35 |
| W2 | GREEN | 12:49:09 |
| W3 | GREEN | 12:50:58 |
| W4 | `W4_TESTS: ALL PASSED`（`test_w7_expert_sync` 721、`test_vram_w4_integration` 456、`test_expert_cache` 112、`test_session_state` 115、`test_page_manager` 207、`test_predictor_bridge` 78、`test_vram_manager` 59、`test_vram_residency` 55） | 12:53:54 |

### 2) canonical 16-token 指标（`--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --gpu`，20 fwd = 5 prefill + 15 decode；同一 helper `SHALLOW_HIP_RUNTIME=<本 worktree>/plugins/.../hip-gfx906`、同一 GPU 锁、背靠背）

| 指标 | 默认 `DEVICE_ACT=0` | `DEVICE_ACT=1` |
|---|---:|---:|
| `host_syncs` | **10629** | **9029（−1600）** |
| reasons `[OTHER,CHAIN,TOKEN,MOE_ASSIGN,DEMAND_MISS,INIT,TEARDOWN,COPY]` | `[502,5640,20,0,4467,0,0,0]` | `[502,4040,20,0,4467,0,0,0]` |
| CHAIN_BOUNDARY 桶 | 5640 | 4040（−1600） |
| `events_live` | 323 | 323（无泄漏斜率） |
| `boundary_syncs` / `wait_fallbacks` / `compute_waits` | 20 / 0 / 1600 | 20 / 0 / 1600 |
| h2d bytes | 10,011,425,608 | 9,907,033,928（−104,391,680） |
| d2h bytes | 1,464,034,080 | 1,412,234,720（−51,799,360） |
| `copy_ops` | 33060 | 25060（−8000） |
| expert 调度 14 项计数 | — | **逐项相同**（`demand_hits=4911 demand_loads=1489 prefetch_hits=472 prefetch_loads=2016 prediction_hits=6675 evictions=11 slot_map/assignment_uploads=800/800 expert_h2d=7,308,361,728`） |

- 权威 ids（16，两 run 逐字一致）：`11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`
- stdout 文本逐字一致：` Paris. The capital of France is not London. Therefore, the capital of France`
- 内存：dev 为**净减少**（`alloc/release_calls` 各 −1，`peak_bytes/device_bytes_live` 各 −16,400 B，全部落在 `w5_compat_scratch` 池；两次 `live_leases=728`，其余命名池逐字节相同），非泄漏。
- 性能诚实结论：TPS 仍在约 **2.24–2.30** 噪声带（同机 A/B，无显著提速）。删除的 HC 边界多为“已完成事件的收尾等待”，不进 GPU 关键路径；真正墙钟是 **DEMAND_MISS=4467（223.35/fwd，B A2 目标）** 与 OTHER=502（25.1/fwd，分页/会话）。**不以 sync 数下降代替 TPS 验收**；详见报告 §11.3。

### 3) 卫生

- device_act 门与 W5/W4 尾部检查均记录进程退出后 VRAM 回到空闲底噪 **90,603,520 B**（容差 +256 MiB，W5 pre/post 均为该值）、`No KFD PIDs currently running`、`:8080 not listening`。
- 未启动 llama-server；测试均在 `flock` 串行下运行。提交只含源码/测试/文档，`build/`、`__pycache__/`、`/tmp` 日志与大产物均未入库（`build/` 已 ignore）。

## D 初审（`d952e14`）结论与 4 个 P3 处置

D 隔离树复跑：W5 ALL PASSED（含 W7_SYNC_OK）、ids/text 一致、host_syncs=10629（reasons 求和守恒）、compute_waits=1600、wait_fallbacks=0、events_live=323、H2D 差异 51,200 B=800×64 B（assignment 改 D2D）、expert 计数逐项相同、测后 VRAM 90,603,520 B/KFD=0/:8080 空闲；**W7-01 范围无正确性阻断**；P0×3 全在 B 范围（`expert_slot_pool.cpp:391`、`expert_cache.cpp:175/244`），A 未改。

4 个 P3：

1. **DEMAND_MISS 桶误纳 `waitForCompute` 兜底 sync**：`qwen4_moe.cpp:140` 的 `SyncReasonScope(GPU_SYNC_DEMAND_MISS)` 目前覆盖到 `waitForCompute`（:160）。正常路径 `wait_fallbacks=0` 不触发；fail-closed 兜底若发生会被误记。**将在本 PR 后续追加提交收窄作用域**：DEMAND_MISS 只包真正发起 demand 加载的 `planLayer/poll` 段，`waitForCompute` 兜底归入计算依赖等待桶；正常 run 计数不变（4467 仍来自 B `issueExpertLoad(demand)` 同步段）。
2. **`beginToken` kind 硬编码 0（`qwen4_forward.cpp:51`）→ prefill 被标 decode，tokens=20 vs decode 15**：(a) 本分支后续提交先让 pipeline 侧按真实 phase 分别统计 prefill/decode（引擎记录 prompt 长度，必要时在 frozen `main.cpp` 加一行 additive setter 钩子，不改采样/生成逻辑）；(b) B 的 `ExpertCache::setPrefillMode(bool)` 在 `gpu/w4-expert` `006c3dc` 才出现，**本分支头文件尚无该 API**，待 B A2 合入后在阶段 3 与 `drainDemandLoads/pollGlobal/flushSlotMapAsyncFenced` 一并接线（见下）。
3. **`sync_gdn_device_from_host` 死代码（`qwen4_gdn.cpp:134`，仅 :107 注释提及）**：为避免与 W8/MTP（`gpu/mtp-gpu`，PR #2）状态镜像分支冲突，保留并加 `// UNUSED` 注释说明为 S3 设备常驻/GDN 镜像预留、随 S3 删除；如 D 要求硬删除可在追加提交删除定义+声明并复跑 W3。
4. **`gpu_hip.cpp` 667 行超 600 软目标（硬上限 900 未破）**：文件头注明遗留，阶段 3 按 event-pool / allocator / stream-marker 三块拆分；临近 PR 不做高风险搬运。

## 阶段 2 GO vs 阶段 3 异步总门（分开看）

- **阶段 2（P1 + P2，flag-gated）**：正确性、计数守恒、ids/text、事件池/显存卫生、W1–W5+W7+device_act 回归全部通过，建议按此范围审 GO。
- **阶段 3 真异步总门对 A 仍 FAIL（预期，不在本 PR 宣称完成）**，P2 后剩余 CHAIN 边界 **202/fwd**：HC mixed D2H 80（S3，依赖 GDN/QSA/MoE 设备消费）、GDN 状态 30（S3/S4，与 W8 MTP 状态镜像强耦合）、QSA 10（S3）、router probs/ids/weights 40（B 设备 planLayer + predictor D2H ring，过渡保留每层 1 次 ids D2H）、shared expert out 40（S1 + B `endStep` 重构同批）、PLE 1 + dev 临时 res 刷新 1（S3）。另有 DEMAND 223.35/fwd（B A2 异步 demand lease + token 边界批量 drain，目标 demand wait 394ms→0、host_syncs 再降 3×1489）与 OTHER 25.1/fwd（`page_manager/session_state/kv_page_store` 分页 ownership，需与 B/C 确认）。
- **跨线接线（不裹入本 PR）**：B `gpu/w4-expert` 已提交 `006c3dc`（A2 async demand + 5 stats）+ `a73f312`（契约 §6）。合入 main 后 A 负责：token fence 后 `drainDemandLoads(-1)` + `pollGlobal()`（≤2 broker sweep/token）、层末 `endStep()` 幂等兜底、`flushSlotMapAsyncFenced(layer,last_consumer_marker)` 替换旧 map host sync、`setPrefillMode(pos<prompt_len)` 相位、`pollGlobal()` 每 token 一次；并在锁内给 `SI_W5_EXPERT_ASYNC_DEMAND=0/1` 两套 host_syncs/demand_miss_wait/H2D/TPS/ids 数据。B 自测 42589→38122 是其无 P1/perf-act 分支口径，**不能与本线 10629/9029 直接对比**，需合入后重测。
- **GPU 融合审计**：router+topk+slotmap 融合、grouped MoE gate/up/SwiGLU/down/combine 融合、QSA/GDN/HC/PLE 小核 epilogue 融合与 gfx906 wave64/LDS/packed-math 优化清单+微基准见 `docs/reports/STAGE3_TRUE_ASYNC_FUSION_20261228.md` §5；融合内核在插件目录且共享 helper 漂移，需 hipcc + 微基准 + D 审核，不夹带在本 PR。

## 复现命令

```bash
source /home/wpp/shallow-infra-p0/env.sh
cd /home/wpp/si-wt/sync-pipeline
# 自动化门（内部 flock，勿外层再套锁；会自行构建 engine/helper）
bash engine/tests/run_w7_device_act.sh
bash engine/tests/run_w7_sync_pipeline.sh
bash engine/tests/run_w5_tests.sh
bash engine/tests/run_w1_tests.sh && bash engine/tests/run_w2_tests.sh \
  && bash engine/tests/run_w3_tests.sh && bash engine/tests/run_w4_tests.sh
# 手动 canonical
./build/shallow-infra-engine --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL \
  --ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu \
  --stats-out /tmp/canonical_stats.json        # 加 SI_W7_DEVICE_ACT=1 跑 dev 对照
```

## 风险与回滚

- 默认 `SI_W7_DEVICE_ACT` 未设=关；P1 可用 `SI_W7_SYNC=0` 整体回退旧同步路径；无数据格式/持久化变更。
- 仅改 A 独占的 `qwen4_*`/`gpu_sync_pipeline.*`/`gpu_runner.*`/`gpu_hip.cpp`（事件池增量）与测试/文档；未改 `expert_cache.*`/`expert_slot_pool.cpp`/`predictor_bridge.*`/`engine_runtime.cpp` 预算段/`gpu.hpp`/`main.cpp`（P3#2 若需一行 setter 钩子会在追加提交明确说明）。
- 不 push main、不 merge main；GPU 仍 flock 串行、不启 llama-server、测后 VRAM 回底噪。

