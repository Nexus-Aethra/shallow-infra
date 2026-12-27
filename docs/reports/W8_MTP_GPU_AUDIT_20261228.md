# W8 独立代码审核：`gpu/mtp-gpu` — MTP draft 块 GPU 迁移（W1–W4 复用）

- 审核时间：2026-12-28 02:20–02:40（UTC+8）
- 审核人：gpu-audit 独立审核/剖析线（子 Agent）
- 审核对象：`/home/wpp/si-wt/mtp-gpu` 工作树，分支 `gpu/mtp-gpu`，HEAD **`2792ee7464b99072633c63c3074877f06a57663c`**
  `feat(mtp): migrate blk.<n_layer> private QSA/MoE draft to GPU (W1-W4 reuse)`
- 基线：该提交**已 rebase 到 04408ad**（`git merge-base 04408ad 2792ee7` = 04408ad611…，04408ad 是其父提交）；与本线 W7 复验基线（合并提交 34df610，engine/ 同 04408ad）一致。
- 审核方式：**只读**。未修改 `mtp-gpu` 工作树任何文件，未在该树构建/跑 GPU；静态走读 + 引用该分支自测产物（`build/mtp-gpu-tests/`、`build/mtp-ab/`，时间戳 2026-12-28 02:19–02:20，由 mtp-gpu 线自行运行，本审核未参与执行）。
- 审核范围（按任务指定）：MQ/W1–W4 复用、draft blk.40 私有 QSA/MoE 是否硬编码、tentative COW rollback 语义、动态 ModelConfig、流同步/VRAM lease 生命周期、单文件行数、可合并性。

---

## 0. 结论（可合并性）

**有条件可合并（Approve with conditions）**：建议作为 **`--mtp` 显式开关下的 opt-in 能力**合入，**不得默认开启**，且在以下条件满足前不得宣称"GPU MTP 提速"或进入 embedded/多会话生产路径：

1. **W8-01（性能，Major）**：正确性与 CPU-offload 已验证（草稿计算 13.7× 加速），但端到端在 MI50 + 固定短负载上**仍慢于非 MTP 基线**（gpu_d1 wall 11.59s vs 04408ad 非 MTP 中位 10.45s，+10.9%；gpu_d2 12.93s，+23.7%），根因是投机验证循环 target forwards 增多（25/28 vs 20）+ 每轮固定 `forward(pending)`。合入前至少要在报告/默认值上明确"当前为正确性迁移，非加速特性"，并立项优化验证/bonus-forward 记账与接受率。
2. **W8-02（生命周期，Major，embedded 前必须）**：适配器缓存 `sid` 并借用 SessionManager 的 MTP indexer 池裸指针，会话重建/多会话切换后无 re-resolve/epoch 校验，存在悬空风险；standalone 单会话 CLI 进程内安全。
3. **W8-03（teardown  fence，Minor-Medium）**：`release()` 直接 `gpu_free` 私有 QSA/MoE 缓冲，未显式 sync compute/copy stream，依赖步骤边界 drain 与 ExpertCache 析构 `copySync()`；异常中途退出路径与 W7-08 同类。
4. **W8-04（可观测性/继承泄漏，Minor）**：私有 ExpertCache 继承 W7-03 的 assignment event 覆盖泄漏（实测 gpu_d2 cleanup events 比同负载 cpu_d2 多 56）；私有 EC/PM 统计未进 stats.json，无法独立回归。
5. **W8-05（配置/健壮性，Minor）**：私有 EC 槽位默认复制 `max(top_k*2,16)`（W7-02a 模式），仅 env 覆盖；`kp` 对 `cfg.compress_ratio` 标量兜底；2 处 "blk.40" 陈旧注释。
6. **W8-06（性能架构，Minor）**：每个 draft step 复制了 W4 的 merge3 全栅栏同步序列（约 60 次 host sync/step），未抽公共 helper，未来 W7-01 重构需双改。

**正确性证据充分**：A/B shadow 28 步 `worst_cos=1.00000000`、`worst_max_abs=2.05e-5`（Q4 量化噪声级）、argmax 28/28 一致；严格 GPU D=1/D=2 与 CPU D=2 生成 ids 全部等于 `run_w5_tests.sh:27` EXPECTED_IDS；GPU 与 CPU D=2 的 tentative COW 计数完全相同（begins=150/rollbacks=50/cow_pages=140），证明 trunk 验证事务语义未被私有 PM 污染。所有新增文件 ≤410 行，满足 600–800 行上限。

---

## 1. 变更面与文件行数

`git diff --stat 04408ad..2792ee7`：12 文件 +1431/-21，全部为 MTP 专项，**未改动 trunk 热路径文件**（无 `qwen4_moe.cpp`、`expert_cache.cpp`、`expert_slot_pool.cpp`、`gpu_hip.cpp`、`page_manager.cpp`、`predictor_bridge.cpp`）。

| 文件 | 行数 | 性质 |
|---|---:|---|
| `engine/qwen4_mtp_gpu.cpp` | 410 | 新增：生命周期/几何/编排/A-B |
| `engine/qwen4_mtp_gpu_qsa.cpp` | 206 | 新增：W2 私有 QSA step |
| `engine/qwen4_mtp_gpu_internal.hpp` | 155 | 新增：pimpl 状态 + CopyBackend 委托 |
| `engine/qwen4_mtp_gpu_moe.cpp` | 63 | 新增：W4 私有 MoE step |
| `engine/qwen4_mtp_gpu.hpp` | 76 | 新增：公共接口 |
| `engine/qwen4_mtp.cpp` | 380（diff +118/-15） | 修改：CPU 参考改名 `mtp_run_cpu` + 分发器 + fallback + seed reconcile |
| `engine/qwen4_impl.hpp` | +19 | 前置声明/友元/适配器指针/`mtp_gpu_disabled` |
| `engine/qwen4_impl.cpp` | +4 | 析构 `delete mtp_gpu`（在 gpu_owned/gpu_destroy 之前） |
| `engine/qwen4.hpp` | +7 | `MtpStats.gpu_enabled/gpu_forwards` |
| `engine/main.cpp` | +12 | `--mtp-gpu/--mtp-gpu-auto/--mtp-cpu` 与 stats 字段 |
| `engine/tests/run_mtp_gpu_tests.sh` | 166 | 新增：flock 串行测试（含 VRAM/残留/端口/KFD 卫生） |
| `engine/tests/check_mtp_gpu_alignment.py` | 201 | 新增：A/B 与 strict ids 断言 |

行数全部合规；修改后的 `qwen4_mtp.cpp` 380 行，无膨胀。

---

## 2. W1/W2/W3/W4 复用核对（MQ 复用结论：真实复用，未复制内核）

| 层 | 复用点（证据） | 评价 |
|---|---|---|
| W1 | `chain->matvec(...)`（`qwen4_mtp_gpu.cpp:265,290`；`qsa.cpp:49-54,69-72,199`）、`chain->constant(...)`（`qsa.cpp:90-92,128-130`）、`chain->bindSplitKv(pm)`（`qsa.cpp:26`）、`chain->counters()`（`moe.cpp:29,52`；`qsa.cpp:116,142,160,186,202`）、`gpu_moe_grouped`（`moe.cpp:50`） | 直接走 W1 设备 GEMV/分组 MoE 入口，无新内核 |
| W2 | `gpu_qsa_idx_stats_zero/indexer_forward_projected/idx_dense_cells/qk_preprocess/kv_append/attention`（`qsa.cpp:78,113,118,140,158,184`），`QsaAttentionDims/QsaIndexerForwardArgs/...` 与 trunk `qwen4_qsa.cpp` 同构；`ensure_qsa_device_temps` 复用 Impl 设备 scratch 分配（`qwen4_mtp_gpu.cpp:176`、`qsa.cpp:40`） | 复用 W2 全部 kernel，仅私有 `QsaDeviceState qd` |
| W3 | `e.moe_route_w3(e.mtp.layer)`（`qwen4_mtp_gpu.cpp:279`）、`e.run_w3_shared_expert(...)`（`:281`）、`e.hc_mix/hc_combine`（`:272,275,277,282,287`） | router/shared expert/HC 全部走 W3 冻结入口 |
| W4 | 私有 `PageManager`（`qwen4_mtp_gpu.cpp:114-123`）、私有 `ExpertCache`（`:131-158`），调用 `planLayer/setAssignmentsHost/flushSlotMapAsync/assignmentEvent/waitForCompute/buildMoeArgs/endStep`（`moe.cpp:28-58`）；`ICopyBackend` 委托 runtime copy backend 的 h2dAsync/d2hAsync/d2dAsync/event*/stream*（`internal.hpp:45-65`），**共享同一对 HIP stream 与事件序** | 复用 W4 缓存/分页/事件机制；仅 alloc/free 重定向到 `gpu_alloc/gpu_free`（`internal.hpp:34-41`，注释说明无 mtp 具名池、走 Custom-purpose 会撞固定槽 w4_ple 池） |

**未复用/重复实现的部分（可维护性，非缺陷）**：`moe_gpu()`（`qwen4_mtp_gpu_moe.cpp:11-61`）逐行镜像 trunk `run_w4_routed_experts` 的 merge3 栅栏序列（map sync → assign sync → waitForCompute → h2d → compute → d2h），`qsa_gpu()` 编排也镜像 `qsa_forward_w2`。两处拷贝意味着 W7-01 流重构/未来 fence 修复必须双改，建议后续抽 `runW4GroupedStep(...)` 公共 helper（见 W8-06）。

---

## 3. 动态 ModelConfig / 硬编码核对（任务重点：draft blk.40）

**代码层面已配置驱动，未发现写死 40 的几何假设：**

- MTP 层索引：`mtp_il = e.cfg.n_layer;`（`qwen4_mtp_gpu.cpp:79`，注释 `dynamic: blk.<n_layer> from GGUF/ModelConfig`）；CPU 参考同样 `const int mtp_il = cfg.n_layer;`（`qwen4_mtp.cpp:52`），并把原来的字面量 `40` 全部替换（diff 中 `hc_mix(...,40)`/`qsa_forward(...,40)`/`moe_forward(...,40)` → `mtp_il`）。
- 几何：`hidden/head_dim/n_heads/n_kv_heads/indexer_head_dim/indexer_heads`（`qwen4_mtp_gpu.cpp:83-90`）、`top_k=cfg.n_experts_used`（`:92`）、`n_experts/expert_ff`（`:133,136`）、`rope_dim/base/rms_eps`（`qsa.cpp:106-108,137-139`）、`hc=cfg.hc`（`qwen4_mtp_gpu.cpp:260`）、`kp = mtp.layer.qsa.kpool>0 ? ... : cfg.compress_ratio`（`:91`）全部来自 config/权重；`max_pos/page_tokens/kv_dtype` 来自 `rt->planResult().layout.mtp.attn` 与 spec（`:81-102`），并对 f32 KV 之外的 dtype 显式 fail（`:99-102`）。
- 自测启动行实测：`[mtp-gpu] ready layer=40 pos_cap=64 pages=16 cap_cells=64 cap_pools=16 kv=2x256 idim=128 inh=4 experts=256 topk=8 slots=16 pools=session`（`build/mtp-gpu-tests/gpu_d1.err`），证明 layer=40 是解析结果而非常量；注意 MTP 私有 QSA 的 `kv=2x256` 与 trunk 几何不同，也由权重/配置驱动。
- 容量：`cap_cells=ceil(max_logical)*page_tokens`、`cap_pools=ceil(cap_cells/kp)`（`:104-106`）；`assignment_capacity_tokens=max(64,max_pos)`（`:145`）；`active_pool_pages=max_logical+2`（`:119`）。

**残留硬编码/脆弱点（W8-05，Low）：**

1. `qwen4_mtp_gpu.cpp:139` 私有 EC 槽位默认 `std::max(topk*2, 16)` —— 与 W7-02a trunk 同款 16 槽硬底；提供 `SI_MTP_EXPERT_SLOTS` env 覆盖（`:140-143`，且 `v>=topk` 才生效，非法值静默回退默认），但无 ModelConfig/spec 字段，槽位策略仍不可按模型配置。
2. `qwen4_mtp_gpu.cpp:91` 在 MTP 权重未给 `qsa.kpool` 时回退标量 `cfg.compress_ratio`；若未来模型使用 per-layer `compress_ratios` 向量（`qwen4.hpp` 已有该字段），MTP 层可能取错 kp（当前 Qwen4 权重显式给了 kpool，不触发）。
3. 陈旧注释仍写 "blk.40"：`engine/qwen4_impl.hpp:96,140,143,469`（权重/状态/绑定注释中的层名；原 `mtp_run` 声明处的 "One blk.40 MTP step" 注释在本分支已随分发器改造替换为动态表述，值得肯定）；`engine/qwen4_mtp.cpp:52` 为 "e.g. blk.40 for the 40-trunk-layer model" 举例，可接受。均不影响运行，建议统一改为 `blk.<n_layer>` 避免换模型误导。
4. `qsa.cpp:63` 沿用 `SI_QSA_DENSE` 环境开关（与 trunk 调试开关一致），非模型硬编码，记录在案。

---

## 4. Tentative COW / rollback 语义核对（任务重点）

**结论：MTP 私有缓存与 trunk 验证事务正确隔离，rollback 路径完整，且有 GPU/CPU 对照实测。**

1. **私有 PM 不挂 SessionManager COW**：适配器 `pm = make_unique<PageManager>(pc, be, nullptr)`（`qwen4_mtp_gpu.cpp:122`，vram broker 为 null，`PageManager` 构造 `broker_(vram, be_.get())`，`page_manager.cpp` 两个构造重载均如此），只在**本 PM 自己的 `tables_` map** 里 `createTable(sid)`（`page_manager.cpp:84-107`）。`qsa_gpu()` 每步调用 `page_mgr->cowTouchPage(sid, position/page_tokens)`（`qsa.cpp:15`），但 `cowTouchPage` 首先 `requireTable` 并检查 `t->cow_active`（`page_manager_tentative.cpp:28-33`）；私有表从未被 `beginTentative` 激活，故该调用是**安全 no-op**（返回 -1，调用方未检查返回值，见 W8-03 备注），不会触碰 trunk 会话的 COW 页表。文件头注释（`qwen4_mtp_gpu.hpp:11-16`）与实现一致。
2. **trunk 验证循环未被本分支修改语义**：`qwen4_mtp.cpp:293-322` 的 `snapshot_target()`（host 状态：gdn/qsa/ple/history/logits/pos/res_hist，`:22-42`）+ `sessions->beginTentative/commitTentative/rollbackTentative` + `restore_target(snaps.back())` 逻辑在 diff 中仅上下文平移；GPU MTP 草稿在验证事务**之外**运行（seed/boundary/draft 全部先于 verify 循环），不与事务并发。
3. **MTP 私有缓存的投机后缀回滚走 seed 截断，语义镜像 host**：每轮 `mtp_seed_to(pos-1)`（`qwen4_mtp.cpp:184-207`）：
   - 入口先 `mtp_gpu->reconcile(mtp_pos)`（`:191`），`dev_pos != host_pos` 时 `truncate_to(host_pos)`（`qwen4_mtp_gpu.cpp:320-322`）；
   - host `mtp_pos > target_len` 时 resize host QSA 缓存并 `mtp_gpu->truncate_to(target_len)`（`:192-200`）；`truncate_to` 调 `pm->truncate(sid,target_len)` + `pm->waitCopies()`，重置 `dev_pos` 并把 `primary_inputs` resize 到 target_len（`qwen4_mtp_gpu.cpp:307-318`）；
   - 缺失前缀经 `while (mtp_pos < target_len) mtp_run(history[i], trunk_res_hist[i])`（`:201-205`）回放——**dispatcher 在 GPU 模式下走 GPU 适配器**，因此私有 PM 前缀 KV/单元由 GPU 重放补齐，不存在"只截不补"。
4. **实测 COW 证据（分支自测，只读引用）**：`gpu_d1`（D=1）`page_cache={cow_pages:100, tentative_begins:100, tentative_rollbacks:30, truncations:0}`；`gpu_d2` 与 `cpu_d2`（D=2）**完全相同**：`cow_pages:140, begins:150, rollbacks:50`（`build/mtp-gpu-tests/*.err` 末尾 stats 行）。GPU 与 CPU 草稿下 trunk COW 计数一致，且 30/50 次回滚后生成 ids 仍逐字等于参考，证明 reject 路径（含 MTP 私有 PM 截断/重放）端到端正确。
5. **shadow/AB 不提交 host 状态**：`run(..., shadow=true)` 不写 `e.mtp_logits/mtp_h/mtp_pos`、不追加 `primary_inputs`（`qwen4_mtp_gpu.cpp:294-299`），返回成员 `logits`；`ab` 模式先 GPU shadow 后 CPU 权威运行再比较（`qwen4_mtp.cpp:144-149`），CPU 轨迹不受 shadow 影响。已核对 `hc_mix` 的 GPU 分支只写 `inject` 出参与 `mixed_` scratch，`il` 仅用于 dump 命名（`qwen4_hc.cpp:70-77`），shadow 对 `mixed_/cur_` 的改写会被随后 CPU 运行覆盖，无持久共享状态污染。

---

## 5. 流同步与 VRAM lease 生命周期

### 5.1 流/事件（W7-01 模式的继承，非新缺陷类型）

- 适配器不新建 stream，`MtpGpuCopyBackend` 把 async/event/stream 方法全部委托 runtime `copyBackend()`（`internal.hpp:45-65`），因此 MTP 与 trunk 共享 compute/copy 流和事件池，跨流依赖经既有 event 建立（如 `qsa.cpp:20-22` block table event 用 `gpu_event_wait_compute` 让 compute 等 copy；`page_manager_tentative.cpp:40-46` COW D2D 的 marker/wait 序）。
- 但每个 draft step 是**全栅栏串行**：MoE 侧 map event_sync（`moe.cpp:33-35`）、assign event_sync（`:36-38`）、`waitForCompute`（`:41`）、H2D sync（`:44`）、compute_sync（`:53`）、D2H sync（`:56`）；QSA 侧 H2D×2~3（`qsa.cpp:57-59,74-76`）、`waitCopies`（`:18-19`）、bt event wait（`:21`）、attention compute_sync（`:187`）、err D2H（`:190`）、attn D2H（`:194`）。合计约 60 次 host sync/step（实测 gpu_d2 比同负载 cpu_d2 多 1,688 host_syncs / 28 个 GPU MTP step）。正确性稳妥，性能上无 overlap（W8-06）。
- `gpu_h2d_sync/gpu_d2h_sync` 实现是"先 `stream_sync(compute_stream)` 再阻塞 `mem_*`（null stream）"（`gpu_hip.cpp:293-310`），与 W7-01 记录一致；MTP 继承该语义。

### 5.2 VRAM lease / 分配释放

- **自有分配**：`moe_x/moe_out`（`qwen4_mtp_gpu.cpp:162-164`）、`pools_scratch`（`:186-187`）、`qd` 内 14 个设备指针（`qwen4_mtp_gpu.cpp:218-225`，由 `ensure_qsa_device_temps` 经 `gpu_alloc` 分配）全部在 `release()` 中 `gpu_free`（`:226-230`）；`ec.reset()`/`pm.reset()`（`:216-217`）触发各自析构：`ExpertCache::~ExpertCache` 先 `be_->copySync()` 再释放 slot 矩阵 lease、map/assignment arena（`expert_slot_pool.cpp:82-117`），`PageManager::~PageManager` 销毁表资源并在非 vram-broker 模式释放 slab（`page_manager.cpp:73-80`）。
- **借用分配不释放（正确）**：`pools_dev` 优先借用 `SessionManager::mtpIndexerPoolsDev(sid,0)`（`qwen4_mtp_gpu.cpp:179-183`），该指针归 `SessionState::MtpDraftState::idx_pools_dev` 所有、lease 为 `m.idx_lease`（`session_state_alloc.cpp:431`、getter `:560-564`）；`release()` 只 free `pools_scratch`，不 free session 指针（`:229-232`），归属清晰。
- **失败路径**：`init` 任一步失败走 `fail()` → `release()`（`:61-66`），各指针空值安全；`MtpGpuAdapter` 析构 → `st_` 析构 → `release()`（`internal.hpp:79`）；`~Impl` 中 `delete mtp_gpu` 位于 `gpu_owned` 清理与 `gpu_destroy` 之前（`qwen4_impl.cpp:49-56`），此时 `g/rt/sessions` 均有效，顺序正确。
- **W8-03（Minor-Medium）teardown  fence 缺口**：`release()` 在 `ec.reset()/pm.reset()` 之后直接 `gpu_free(qd.*)` 与 `gpu_free(moe_x/moe_out/pools_scratch)`（`:218-230`），自身不做 compute stream sync。正常步骤末尾有 `gpu_compute_sync` + 阻塞 D2H（`moe.cpp:53-57`、`qsa.cpp:187-195`）保证 drain；但**步骤抛异常中途**（如 `gpu_moe_grouped` 启动失败、kernel err 非 0、`appendTokens` 失败）compute/copy 流可能仍有在途工作，此时 `gpu_free` 走 `gpu_hip.cpp:257-273` 的立即 `vm->release`（无 fence，与 W7-08 同类；fence-aware 路径才用 `release_after`）。EC 析构的 `copySync()` 只 drain copy 流，不 sync compute 流。当前异常后适配器即销毁、进程通常继续 fallback CPU 且不再分配同址（VM 分配器可能复用刚 release 的 lease），理论上存在 use-after-free 窗口。建议在 `release()` 开头显式 `be->computeSync(); be->copySync();`（或对 qd/moe 缓冲走 `release_after(marker)`），低成本闭合。
- **W8-02（Major，embedded 前必须）sid/会话生命周期耦合**：`init` 把 `sid = rt->sessionId()` 缓存进 state（`qwen4_mtp_gpu.cpp:78`），后续 `pm->createTable(sid)`（`:123`）、`cowTouchPage(sid,…)`（`qsa.cpp:15`）、`mtpIndexerPoolsDev(sid,0)`（`:179`）全部用缓存 sid，**不会在会话切换/重建后重新解析**。runtime 侧 `session_id_` 可在 `engine_runtime.cpp:506` 赋值、`:707` 置 -1（shutdown），`SessionManager::shutdown()` 会销毁会话池。standalone CLI 全程单会话、进程退出即销毁，不触发；但本项目明确有 embedded/多实例/多会话方向（双宿主、虚拟 kernel 兼容），一旦同一 `Qwen4Engine::Impl` 生命周期内发生 session reset/切换（`qwen4_mtp.cpp:189-190` 的注释只处理了 `mtp_pos` 被 reset 后的位置对齐，未处理 session 池重建），`pools_dev` 可能悬空、私有 PM 表挂在旧 sid。建议：(a) 适配器持有 session epoch/生成号，每次 `run` 前校验 `rt->sessionId()` 与 epoch，变化则 `release()+reinit()`；或 (b) 把适配器生命周期绑定到 SessionManager 会话而非 Impl。
- **W8-04（Minor）继承的 event 泄漏与可观测性**：私有 EC 与 trunk 共用 `expert_slot_pool.cpp`，W7-03 的 `assign_event` 覆盖泄漏（`:472/:488` 覆盖不 release）在 MTP 每个 draft step 同样发生。实测同 D=2、同 target_forwards=28、trunk 计数逐项相同（evict 3557/dl 3702/pd 8095/h2d 8,745,033,728）下，`cleanup.events_live` gpu_d2=**2396** vs cpu_d2=**2340**（+56），stats 端 3210 vs 3150（+60），与 28 个 GPU MTP step 的事件保留量级相符；单点数据不能替代斜率 sweep，建议用 `run_perf.sh` 同法对 `--mtp` 跑 F 扫描确认 `events_live` 斜率。另：私有 EC/PM 的 hits/loads/leases/bytes **不写入 stats.json**（`expert_cache` 段只有 trunk 缓存；MTP 仅通过 `gpu_chain.w4_expert_plans/launches` 计数（gpu_d1 1024 = trunk 1000 + MTP 24）和全局 gpu 字节/sync 间接可见），`gpu_forwards` 把 seed 回放与 draft 混计、`gpu_enabled=1` 在 ab 模式下也表示"GPU 跑过 shadow"而 CPU 才是权威（`qwen4.hpp:73-75` 注释有说明，但 stats 消费方易误读为加速生效）。建议补 `mtp_gpu` 独立 stats 段（plans/loads/events/leases/bytes）与 `gpu_shadow_forwards` 字段。

---

## 6. 功能/正确性走查中的其他要点

1. **分发与模式**（`qwen4_mtp.cpp:14-19,107-179`）：`SI_MTP_GPU` 支持 `auto`（默认，GPU 失败回退 CPU 并永久禁用适配器 `mtp_gpu_disabled`，`:131-140,153-178`）、`1/gpu`（strict）、`0/cpu`、`ab`（shadow 对齐，CPU 权威）；CLI `--mtp-gpu*` 经 `setenv` 注入（`main.cpp:94-96`）。未传 `--mtp D` 时整条 `generate_greedy_mtp` 不进入，**trunk 默认路径零影响**（04408ad 基线套件未传 `--mtp`，其 `gpu_chain.w4_expert_plans=800` 与无 MTP 一致可旁证）。
2. **GPU-primary 失败回退（已核对，逻辑正确，勿误报）**：非 ab 模式 step 抛异常时，catch 先 `take_replay_inputs()` 取出**已提交非 shadow 步**的 `(token,h_in)` 深拷贝（`qwen4_mtp_gpu.cpp:294-299` 仅非 shadow 追加；`internal.hpp:150-152` move 出队），`delete mtp_gpu` 后清空 host `mtp_qsa/mtp_pos`，从位置 0 用 CPU 重放全部已提交输入，再跑失败调用（`qwen4_mtp.cpp:158-177`）。`primary_inputs` 与 `dev_pos` 同序同长，`truncate_to` 会同步 resize（`qwen4_mtp_gpu.cpp:316-317`），回滚后缀输入被正确丢弃。**ab 模式不进该 catch**：ab 分支（`:144-149`）在 try 之外，GPU shadow 异常会直接抛出（ab 定位为诊断模式，init 失败在 ab 下也 strict throw，`:134-135`）；这是有意的"ab 必须 GPU 可用"，但与 auto 的"失败即降级"哲学不一致，建议在帮助文本写明（W8-05 文档项）。
3. **输入别名防御**：`run()` 入口 `input_copy = h_in`（`qwen4_mtp_gpu.cpp:246`），因为 `h_in` 可能就是 `e.mtp_h`，而提交时 `e.mtp_h = h_next`（`:296`）会覆盖；深拷贝避免自引用，正确。
4. **私有 MoE scratch 与 trunk 共享 `e.cur_`**：`moe_gpu` H2D 上传 `e.cur_.data()`（`moe.cpp:44`），`run()` 在 qsa/moe 前分别 `e.cur_ = e.mixed_`（`qwen4_mtp_gpu.cpp:273,278`）；每次都在使用前重设，且 MTP 调用为同步串行，无并发改写。
5. **统计字段**：`main.cpp:237-247` 输出 `gpu_enabled/gpu_forwards`；`MtpStats` 其余字段（acceptance/mtp_ms/target_ms）沿用 CPU 路径。
6. **测试卫生**：`run_mtp_gpu_tests.sh` 构建后 `exec flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 重入（`:35-42`），有 VRAM 基线 88,506,368 B +256MiB 容差、残留进程/KFD PIDs/:8080 检查（`:86-98`），与本线 perf 套件共用同一把锁，符合串行要求；`check_mtp_gpu_alignment.py` 默认阈值 cos≥0.999、argmax 一致率≥0.95、max_abs≤0.5（`checker:49-51`），实际余量极大。

---

## 7. 分支自测数据（只读引用，非本审核执行；同机 MI50，2026-12-28 02:19–02:20）

来源：`/home/wpp/si-wt/mtp-gpu/build/mtp-gpu-tests/{ab,gpu_d1,gpu_d2,cpu_d2}.{json,err}` 与 `build/mtp-ab/ab_steps.jsonl`。

| 运行 | 模式 | D | rounds | proposed/accepted（率） | mtp_forwards / seed | target_forwards | mtp_ms | wall_ms | gpu_forwards | ids |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| gpu_d1 | strict GPU | 1 | 10 | 10/7（0.700） | 20 / 4 | 25 | 346.5 | **11,590.6** | 24 | 与参考一致 |
| gpu_d2 | strict GPU | 2 | 8 | 16/10（0.625） | 24 / 4 | 28 | 382.5 | **12,927.4** | 28 | 与参考一致 |
| cpu_d2 | CPU opt-out | 2 | 8 | 16/10（0.625） | 24 / 4 | 28 | **5,231.1** | **17,893.6** | 0 | 与参考一致 |
| ab | shadow+CPU | 2 | — | — | 28 shadow steps | — | — | — | — | 28/28 argmax MATCH |

- A/B：`worst_cos=1.00000000`，`worst_max_abs=2.05e-5`，`argmax_mismatch=0`（`ab_summary.json` 与 `ab_steps.jsonl` 28 行一致）。
- 全局 GPU 计数（含 trunk，同负载可比）：

| 运行 | host_syncs | events(stats/cleanup) | H2D B | D2H B | device peak B |
|---|---:|---:|---:|---:|---:|
| gpu_d1 | 61,775 | 2,914 / **2,148** | 11,547,565,564 | 1,932,044,488 | 2,517,932,588 |
| gpu_d2 | 68,735 | 3,210 / **2,396** | 12,023,876,764 | 2,165,313,808 | 2,517,932,588 |
| cpu_d2 | 67,047 | 3,150 / **2,340** | 11,630,136,264 | 2,162,114,976 | 2,451,421,800 |

- COW：gpu_d1 begins/rollbacks=100/30（cow_pages 100）；gpu_d2 与 cpu_d2 均 150/50（cow_pages 140），GPU/CPU 完全一致。
- 解读：
  1. **GPU 草稿迁移本身成功**：D=2 草稿段 382.5ms vs CPU 5,231.1ms（**13.7×**），且数值对齐到 Q4 量化噪声级；
  2. **端到端未提速**：MTP 循环 target_forwards 25/28，高于非 MTP canonical 的 20（5 prefill+15 decode），每次 target forward ~430ms，草稿节省（0.35–5.2s 口径不同，gpu_d2 相对 cpu_d2 的 wall 差 4.97s 主要来自草稿加速，但相对非 MTP 基线仍多约 2.5s）被额外验证/bonus forward 抵消；D=2 接受率（0.625）低于 D=1（0.700），长草稿边际收益下降；
  3. 私有 MTP 状态显存增量约 +66.5 MiB device peak（2,517.9 vs 2,451.4 MB），规模可接受；
  4. 上述为单轮、固定 16-token 短负载，**不能外推长上下文/高接受率场景**；建议在 W8-01 中用 `run_perf.sh` 同方法做 `--mtp` 多轮重复与 D=1/2/4 sweep，并与非 MTP 同机 A/B（注意本线 `run_perf.sh` 目前不传 `--mtp`，需加可选 mtp 参数，属脚本增强，可在合入后跟进）。

---

## 8. 缺陷/风险清单（分级）

| 编号 | 级别 | 维度 | 问题 | 证据 | 建议 |
|---|---|---|---|---|---|
| W8-01 | **Major（性能/发布策略）** | 性能 | GPU MTP 草稿正确且快 13.7×，但端到端 wall 11.59/12.93s 慢于非 MTP 10.45s；target_forwards 25/28 vs 20，接受率 70%/62.5%，每轮固定 pending forward | 第 7 节表；`qwen4_mtp.cpp:299-337` | 保持 `--mtp` opt-in 且默认关闭；优化全接受路径的 bonus-token forward 记账、按接受率自适应 D；多轮/D sweep 后再谈提速 |
| W8-02 | **Major（embedded/多会话生命周期）** | lease/会话 | 缓存 sid + 借用 session MTP indexer 池裸指针，无 epoch/重解析；session reset/切换后悬空或用旧表 | `qwen4_mtp_gpu.cpp:78,123,179`；`engine_runtime.cpp:506,707`；`session_state_alloc.cpp:431,560` | 适配器绑定 session epoch，run 前校验并 reinit，或生命周期下沉到 SessionManager |
| W8-03 | Minor-Medium | 流同步/lease | `release()` 直接 gpu_free 私有缓冲，无 compute/copy sync；异常中途可能在途释放（W7-08 同类） | `qwen4_mtp_gpu.cpp:214-234`；`gpu_hip.cpp:257-273`；`expert_slot_pool.cpp:82-84` | release 开头 `computeSync()+copySync()` 或 release_after(marker) |
| W8-04 | Minor | 泄漏/可观测性 | 私有 EC 继承 W7-03 assignment event 泄漏（gpu_d2 cleanup 比 cpu_d2 +56 events）；私有 EC/PM 指标不入 stats.json；gpu_enabled/forwards 语义含 shadow/seed | `expert_slot_pool.cpp:472,488`；第 5.2/7 节 | MTP 专属 events/leases/bytes 统计段；MTP F-sweep 斜率；拆分 shadow/seed 计数 |
| W8-05 | Minor | 动态配置/健壮性 | 私有 EC 槽位硬底 16（仅 env 覆盖）；kp 标量兜底；qwen4_impl.hpp 4 处 blk.40 陈旧注释；ab 异常直接抛出未在帮助说明 | `qwen4_mtp_gpu.cpp:91,139-143`；`qwen4_impl.hpp:96,140,143,469`；`qwen4_mtp.cpp:144-149` | 槽位进 ModelConfig；kp 优先 per-layer 向量；清理注释；文档写明 ab 失败语义 |
| W8-06 | Minor | 流同步/可维护性 | 每 draft step 复制 W4 merge3 全栅栏序列（~60 sync/step），未抽公共 helper，W7-01 重构需双改 | `qwen4_mtp_gpu_moe.cpp:33-57`；`qwen4_mtp_gpu_qsa.cpp:18-22,57-76,187-195` | 抽 `runW4GroupedStep`/QSA step helper，统一 fence 与统计 |
| W8-07 | Info | 测试 | 自测覆盖 A/B+strict+CPU 三模式与 COW 计数，质量好；但仅固定短负载单轮，无长上下文/多会话/异常注入（GPU 失败回退路径未被自动化覆盖） | `run_mtp_gpu_tests.sh`；`check_mtp_gpu_alignment.py` | 补 SI_MTP_GPU=auto 注入失败（如小显存/坏 dtype）回退用例与多轮重复 |

---

## 9. 审核边界与复现指引

- 本报告所有 mtp-gpu 文件行号基于 `2792ee7`；若该分支 rebase/force-push 后 SHA 变化，需重新核对行号与第 7 节产物对应关系。
- 只读约束：未在 `/home/wpp/si-wt/mtp-gpu` 执行写入/构建/GPU 命令；其 `build/` 下日志与产物为该线自有，本报告仅读取。
- 本线产物（本 worktree）：W7 报告 `docs/reports/W7_GPU_AUDIT_20261228.md`（含 04408ad 复验节）、perf 脚本 `engine/tests/perf/`、04408ad 套件 `docs/reports/perf_runs/20261228_021411_04408ad_full/`、基线 `engine/tests/perf/baselines/04408ad_fresh_metrics.json`。
- 若需在 MI50 上独立复跑 MTP 自测（须持锁、勿与其他线并发）：
  ```bash
  cd /home/wpp/si-wt/mtp-gpu   # 只读审核线不代跑；由 mtp-gpu 线或获授权后执行
  flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c '
    source /home/wpp/shallow-infra-p0/env.sh
    bash engine/tests/run_mtp_gpu_tests.sh'
  ```
  复跑后确认 `:8080` 未监听、`pgrep -x shallow-infra-e` 无残留、VRAM 回 88,506,368 B。
