# 阶段 3 设计决策与变更日志（DESIGN_LOG）

- 状态：持续维护（2026-12-28 起）
- 基线：`main@a1625bc`
- 维护者：架构文档协调线（`o_000qvVYtl73`，worktree `/home/wpp/si-wt/arch-docs`，分支 `gpu/design-arch-docs`）
- 规则：任何口径变化、旧文档替代、同步阈值调整、质量容忍、所有权变化，都必须在此追加记录（日期、决策、理由、证据、影响文档、审核/合并状态）。不得删除历史记录，只能追加 superseded 标记。

---

## D-001 阶段 3 目标架构定型（2026-12-28）

- **决策**：阶段 3 采用“**GPU 连续执行 + 当前显存常驻专家 + CPU 预测异步段置换 + 运行时状态软件虚拟分页**”。
- **理由**：用户多轮澄清：目标不是“GPU 发现 miss → CPU 请求 → CPU 补救”，而是 GPU 只用当前常驻专家在显存内连续算完一个 token；CPU 只做预测与提前异步置换下一组；显存按非专家常驻/专家粗粒度段/运行时状态虚拟页三层组织。
- **影响**：`00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`、`01`–`06`；旧 P0-1 demand 异步化方向废止。
- **状态**：已定稿（用户澄清，Main 下达）。

## D-002 专家置换粒度：粗粒度 segment/slot，不做细粒度专家 VMM（2026-12-28）

- **决策**：专家权重按层/专家 gate/up/down 连续段（或连续专家块三子段）作为 segment 粒度，与 GGUF quant block/tile、DMA 对齐；双缓冲 segment 表 + slot + generation；不使用细粒度专家虚拟页表，不依赖硬件 GPU VMM。
- **理由**：专家权重体量大、访问成组；粗粒度段可保证 H2D 批量/带宽效率、简化映射与代际；硬件 VMM 在 MI50/gfx906 仅静态头文件可用、运行时不保证（已静态检查 ROCm 6.3.3 `hip_runtime_api.h` 声明，未实测）。
- **影响**：`02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md`；`01` 的物理页池/页表用于运行时状态，不套用到专家段。
- **状态**：已定稿。

## D-003 非专家参数固定常驻（2026-12-28）

- **决策**：embedding、attention/GDN/QSA 投影、HC、PLE 小投影/门控/conv、router、shared expert、norm、lm_head、MTP 权重启动时一次性常驻 HBM，不参与分页/置换。
- **理由**：这些参数访问频率高/体量可控，置换收益低且会引入额外同步与质量风险；目标将显存置换预算集中给稀疏专家与随上下文增长的运行时状态。
- **影响**：`00`、`02`、`03`；预算由 `shallow-infra-memory/VramManager` 动态计算，禁止写死模型几何。
- **状态**：已定稿。

## D-004 CPU 不参与每层决策、不处理 miss（2026-12-28）

- **决策**：CPU 仅做预测/预取/控制面；不得向 GPU 提供 per-layer demand 请求-响应、CPU 补专家、模糊专家兜底；GPU 当前 token 消费冻结 active generation 的段表/页表，缺失由设备侧按既定语义处理（具体质量语义见 D-008 待定）。
- **理由**：用户明确目标；per-layer host 决策/同步是当前 283 边界/fwd 与 TPS 瓶颈根源。
- **影响**：`02`、`03`、`04`；旧 `planLayer`/`issueExpertLoad(demand=true)` 路径降级 legacy/禁用。
- **状态**：已定稿（miss 具体语义待 D-008 细化）。

## D-005 运行时状态软件虚拟分页与代际隔离（2026-12-28）

- **决策**：GDN state、QSA KV cache、QSA indexer（raw cache/pools/scores/cells）采用 per-session/layer 逻辑页→物理页映射；设备侧页表查询；双缓冲 generation + lease；KV 与关联 indexer 页协同生命周期/驱逐/重建；未映射页 fail-closed。
- **理由**：这些状态随上下文/会话增长，必须软件分页以控制 HBM 并支持多会话；硬件 VMM 不作主路径。
- **影响**：`01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md`、`05_STATE_PAGING_KV_GDN_INDEXER.md`（均由 `o_000qyptXeLg` 负责）；`03` 定义 kernel 如何消费设备页表。
- **状态**：接口/页池细节待 01/05 定稿；本决策方向已定。

## D-006 旧 demand 兜底口径与契约标记为 superseded（2026-12-28）

- **决策**：
  - `docs/QWEN4_HIP_BACKEND_ANALYSIS.md §2.5(6)` 中“预测只是 hint，miss 仍由 demand 路径兜底”标注 **superseded**；
  - `docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md` 全文（异步 demand 加载/per-layer planLayer 过渡路径）标注 **superseded**；
  - 历史内容保留供追溯，不代表阶段 3 目标架构。
- **理由**：阶段 2 过渡实现（W9-B async demand）完成历史使命；阶段 3 目标不使用 demand 兜底/CPU 补救。
- **影响**：`docs/QWEN4_HIP_BACKEND_ANALYSIS.md`、`docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md`、`README.md`、`00`、`04`。
- **状态**：已在旧文档加 superseded 标注（本批）。

## D-007 验收采用双口径：legacy 回归保留 + 新 default 零层内同步硬门（2026-12-28）

- **决策**：测试保留 legacy/demand 回归证据用于正确性对照，但阶段 3 验收以新 default 路径硬门为准：默认 decode 每层 downloadSync/host activation roundtrip = 0；`host_syncs/token` 收敛到 token 边界级别（目标 ~1/token 或 GPU sampling 更低）；无 demand/CPU 补救；无 per-layer planLayer/slot_map host sync；`wait_fallbacks=0`；VRAM/events 无泄漏；质量 ids/text 一致；预测命中口径统一后按实测分阶段汇报（97% 目标不虚报）。
- **理由**：避免旧门/旧开关通过掩盖阶段 3 差距，也避免丢掉阶段 2 已验证的零漂移回归。
- **影响**：`06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md`；各实现 PR 必须附 before/after 分桶与证据路径。
- **状态**：方向已定；具体阈值/命令/静态扫描规则由 06 定稿并独立审核。

## D-008 待决策：预测 miss 的设备侧语义与 97% 命中口径（OPEN）

- **问题**：禁止 CPU demand 补救后，预测集合与实际 top-k 不完全重合时，GPU 当前 token 的具体处理语义（仅当前常驻专家计算下的质量界定、是否允许 token 边界异步补但不阻塞）需用户确认；97% 命中的统计口径（per-token 全局 / per-layer / top-k 交集 / lookahead 窗口）需统一后重测（当前 TopKArgmax 实测约 57.04%，prefetch yield 23.4%；97.10% 为 predictor-fix 离线 v2 缓存回放 `unified_pred80` 驻留命中率且含 demand 上传补齐，非 MLP recall/非在线实测）。
- **影响**：`02`、`03`、`06`。
- **状态**：开放，待用户/后续设计定稿；任何实现不得擅自宣称达到 97%。

## D-009 待决策：token 边界最终形态与 MTP 归属（OPEN）

- **问题**：保留 lm_head logits D2H + host sampling（1/token sync），还是 GPU sampling 仅回 token id？MTP 默认 CPU 是否保持、GPU opt-in 私有同步链如何迁入连续执行/设备快照？
- **影响**：`03`、`04`、`06`。
- **状态**：开放，待 03/06 方案与用户确认。

## D-010 Clevis 可信直连动态库（Direct ABI）+ 显存独立共享库（2026-12-28）

- **决策**：Clevis 引入加载/准入期一次性校验的 trusted-native direct 动态库体系：manifest 显式声明 `direct provide/import`、trust=trusted-native、ABI/接口版本与导出符号；加载器统一校验 artifact 哈希/Ed25519 签名/descriptor/ABI/interface hash/direct 函数表/依赖 asset 与 import/provide 配对后发布 `DirectServiceHandle`；热路径直接调用纯 C ABI vtable，绕过 `HostApi.invoke`/bincode/路由/per-call 授权；仅同进程 NativeBackend 可用，ProcessBackend/plugin-bridge/worker/Group 一律拒绝。HostServices 以 versioned 纯 C 表在创建时注入。
- **显存库**：`shallow-infra-memory` 打包为版本化独立共享库（纯 C `memory_direct.h` + 可选 C++ API + CMake/pkg-config），外部模型/GPU 仓库只 include/link 安装产物，不 vendor 全仓；提供可选 Clevis direct wrapper 插件用于发现/校验/生命周期，热路径仍是直连 C 函数表而非 Clevis RPC。
- **影响**：`07_CLEVIS_DIRECT_ABI_AND_MEMORY_SERVICE.md`；与 `08` 三插件布局交叉引用。
- **状态**：设计稿已落盘；实现未开始，待 Clevis owner 评审 manifest 语法/签名策略/多资产校验等开放问题。

## D-011 主 engine / 模型子插件 / 硬件子插件三分解（2026-12-28）

- **决策**：插件形态演进为 `engine-primary`（单实例拥有 VramManager/物理页池/页表/ExpertSegmentTable/调度器/事件流策略/预测预取/连续执行）+ `model` 子插件（ModelSpec/层图/算子描述/状态布局/量化布局/预测器元数据/可选 CPU ref，不分配显存）+ `backend` 子插件（IMemoryBackend 原始分配/拷贝/event/stream/device ptr + 算子 kernel 函数表，不做全局显存策略）。三者同进程 NativeBackend + Clevis bundle/v-kernel + import/provide 逻辑分层（无正式父子插件），加载期校验后经 07 纯 C ABI 函数表直连；model/backend 禁止放 worker/Group 后走直连。新模型/新 GPU 只需替换对应子插件，不改 engine/内存库、不 vendor 全仓。
- **影响**：`08_ENGINE_MODEL_BACKEND_PLUGIN_LAYOUT.md`、`07`；迁移 P0–P5。
- **状态**：设计稿已落盘；实现未开始，开放问题（role 表达、primary group 载体、ModelPluginApi/BackendApiV1 粒度、多 GPU、重载）待定。

---

## 并行工作线留痕（2026-12-28 启动）

| 线 | 负责范围 | worktree | 分支 | 起点 | 当前状态 |
|---|---|---|---|---|---|
| 协调线（本线） | `README.md`、`00`、`04`、`DESIGN_LOG.md`、旧文档 superseded 标注 | `/home/wpp/si-wt/arch-docs` | `gpu/design-arch-docs` | `a1625bc` | 编写/提交中 |
| 并行线 A（`s_000qbvj2luX`） | `docs/design/02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md` | `/home/wpp/si-wt/expert-segment-design` | `gpu/design-expert-segment` | `a1625bc` | 已提交并 push（`99ef457`，446 行） |
| 并行线 B（`s_000qbvj2ACW`） | `docs/design/03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md` | `/home/wpp/si-wt/continuous-exec-design` | `gpu/design-continuous-exec` | `a1625bc` | 已提交并 push（`91ac703`，438 行） |
| 并行线 C（`s_000qvVYVupk`） | `docs/design/06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md` | `/home/wpp/si-wt/test-gates-design` | `gpu/design-test-gates` | `a1625bc` | 已提交并 push（`8ae23fb`，344 行） |
| 并行 Organizer（`o_000qyptXeLg`） | `docs/design/01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md`、`05_STATE_PAGING_KV_GDN_INDEXER.md`、VramPagePool POC | 由该线独立创建 | 由该线创建 | `a1625bc` | 独立推进中（不重复写 01/05） |

- 旧分支 `gpu/stage3-p0-demand`（worktree `/home/wpp/si-wt/stage3-p0-demand`）已停止并忽略：干净停在 `a1625bc`，无改动、无 commit、无 push、无 PR。
- 合并记录：PR #1 `a7c2f36`、PR #2 `c98d945`、PR #3 `ab51578`、PR #5 `48baab3`、PR #4 `a1625bc`（均 MERGED，阶段 2 完成）。
## D-012 三插件拆分首版（2026-12-28）

- 旧 `shallow-infra-qwen4-core` 单体拆为 `shallow-infra-engine`（唯一 engine/memory owner）、
  `shallow-infra-model-qwen4`（Qwen4 实现 + `si_model_qwen4_*` 纯 C ABI）、
  `shallow-infra-backend-mi50`（MI50/gfx906 每卡插件，`card=<n>`，内置 `si_hip_gfx906_*`）。
- 通用 engine core 独立为 `libshallow_infra_engine_core.so`；model 插件只 NEEDED engine core，
  backend 不链接 memory；engine 插件通过 `dlopen` 加载 model 插件并通过 pure C ABI 调用热路径。
- 验收：`plugins/shallow-infra-engine/tests/run_split_contract.sh`（CPU-only 合同门禁）。


## D-013 Backend driver contract 与 ModelSlot（2026-12-29）

- 新增纯 C 驱动契约 `memory/include/shallow_infra/memory/backend_driver_api.h`
  （ABI v1，必选 probe/open_card/mem_info/HBM/host/copy/stream/event/fence ops）；
  `shallow-infra-backend-mi50` 导出 `si_backend_driver_api()` 实现该表。
- `MemoryService`（`engine/model_memory_service.*`）作为 engine 组合根校验驱动并
  创建唯一 `VramManager`/`VramBackendAdapter`，通过 `si_vram_backend_ops_t` 注入 NexusDB；
  `VramBackendAdapter::init(driver, card)` + `DriverMemoryBackend` 打通 driver→NexusDB。
- 新增 `engine/model_slot.*`：ModelSlot 状态机、单 slot 默认、多 slot first-fit、
  `ModelMountPlan` 校验、参数导入 staging/commit、NexusDB authority ledger 接口、
  model 绑定与 backend 连续推理脚本 generation 绑定、失败回滚、session/run 引用保护。
- 测试：`engine/tests/run_model_slot_tests.sh`（plain/ASan + 后端插件导出）、
  `memory/tests/test_driver_contract`、`test_driver_nexusdb_smoke`（真实 libnexusdb）、
  split contract 增加驱动导出检查。


## D-014 NexusDB ModelSlotAuthority 实装（2026-12-29）

- 新增 `engine/nexusdb_vram_api.hpp`（dlopen `libnexusdb.so` 的 si_vram_* 函数表）与
  `engine/nexusdb_model_slot_authority.{hpp,cpp}`：`IModelSlotMemoryAuthority` 真实实现，
  通过 `ModelMemoryService` 的单 `VramManager` 分配 HBM lease 并注册 NexusDB catalog 对象
  （`MODEL_PARAM_RESIDENT`/`EXPERT_PARAM`/`RUNTIME_STATE`），prefill 发布 HBM placement，
  release 删除对象并归还 lease；失败路径完整回滚；`SlotReservationLedger` 增加 `lease_ids`。
- `ModelMemoryService` 增加 engine-owned `memsetDevice` 供 prefill/代际表清零。
- 测试：`test_nexusdb_model_slot_authority`（真实 `libnexusdb.so` + fake driver）验证
  mount/metadata/lease 数量/对象数/HBM bytes/卸载后 catalog=0 与 VramManager used=0，以及
  HBM 池耗尽时 reserve 失败回滚无对象/lease 残留；已纳入 `engine/tests/run_model_slot_tests.sh`。


## D-015 Backend 自动化层 v1（2026-12-29）

- 新增 `engine/backend_automation.hpp`：模型声明式 tensor/op 描述经
  `AutomatedBackendSlotPlugin::generateScript()` 解析为固定 device 绑定的连续脚本，
  `runToken()` 按依赖顺序异步分发所有 op；无分配、无同步、generation guard、prepare/launch
  失败回滚与逆序销毁、统计计数。`ModelMountPlan` 增加 `tensors/operations`，
  `ModelSlotView` 增加可选 `workspace/workspace_bytes`；plan hash 纳入两者。
- 新增 MI50 backend 适配 `plugins/shallow-infra-backend-mi50/cpp/gfx906_automation*.cpp`：
  `Mi50BackendSlotPlugin` 在 `BackendOpRegistry` 注册 22 个基于现有 gfx906 raw ABI 的 op
  （vec/gemm/moe/hc/gdn/ple/qsa），导出 C ABI factory
  `si_mi50_backend_slot_plugin_create/destroy`；不分配显存、不同步、不嵌入 memory。
  wrapper prepare 按 raw kernel 主机侧契约做严格校验（QSA page stride、norm 权重/eps/
  stride、`gdn.gated_rmsnorm` norm_w、`ple.gate` shared value、`moe.topk` floor>0、
  `moe.grouped`/`gemm` 量化几何与对齐、conv `hist_len`、乘法溢出保护）；registry 一次性
  构建、失败 abort；Binding 按值持有 entry，统计使用原子计数。
- 测试：`engine/tests/run_model_slot_tests.sh` 新增 `test_backend_automation` 与
  `test_gfx906_automation`（plain + ASan/UBSan）；插件构建门禁检查 factory 导出。
- 范围边界：本 PR 只做 backend 自动化脚本与算子包装；Qwen4 model 插件 emit op/tensor、
  engine runtime 接线、workspace authority 分配、状态页 device pointer、HIP Graph 优化
  留待后续 PR。


## D-016 VramManager alloc_slot lease id 冲突修复与 Qwen4 MoE 真机跑通（2026-12-29）

- 根因：`VramManager::alloc_in_pool()` 以 `next_lease_id + 1` 分配并回写
  `next_lease_id`（“最后已分配 id”语义），而 `alloc_slot()` 使用
  `next_lease_id++`（“下一个 id”语义）后直接 `emplace`。当此前存在活跃的
  Arena lease（EngineRuntime 启动期有 200+ 控制/兼容区 lease）时，`alloc_slot()`
  与最后一个活跃 lease 撞 id，`emplace` 静默失败但函数仍返回该旧 id；
  `lease_info()` 因此返回另一个 pool（如 `w5_compat_scratch`）的指针，触发
  ExpertCache 的 `lease pointer offset mismatch`。修复：`alloc_slot()` 统一为
  `info.id = ++impl_->next_lease_id;`，与 `alloc_in_pool()` 语义一致。
- 回归测试：`test_vram_manager` 新增“活跃 Arena lease 后调用 alloc_slot”断言，
  校验 lease id 唯一及 `lease_info()` 的 pool/slot/ptr 属于目标 FixedSlot pool。
- 辅助防线（保留）：新增 `engine/ensure_engine_core.sh`，插件构建前按 mtime
  检查 engine/memory/backend 源文件，过期即重建 engine core，防止跨 ABI 混用旧库；
  `ExpertCache::setHostSource()` 在 VRAM 模式逐层校验 host stride 与 FixedSlot
  pool `slot_bytes`，不一致立即抛错（`test_expert_host_stride_validation`）。
- 真机验证（MI50/gfx906，wpp）：按上述修复重建 engine core/engine plugin/model
  plugin 后，`plugin_path_harness` 跑 Qwen4-35B-A3B Q4_K_XL 的 16-token greedy
  生成通过，输出 ids/text 与基线一致：
  `PLUGIN_PATH_HARNESS_PASS ids=16 compute_ops=13900 w4_expert_plans=800
  predictor_compared=6080 predictor_hits=3469 predictor_prefetch_loads=2016
  qsa_queries=200 cpu_matvec_calls=0`。

## D-017 Backend MoE shared-expert 与 weighted-combine 自动化算子（2026-12-29）

- 新增 `gfx906_automation_ops_moe_shared.cpp`，通过 `BackendOpRegistry` 封装
  `gfx906_moe_ops_abi.h` 中剩余三个 MoE 入口：
  - `moe.shared_gate`：`x [tokens,hidden]` + `gate_inp [hidden]` → `shared_gate [tokens]`
  - `moe.shared_scale_add`：`out` + `shared_down` + `shared_gate` → `out`
  - `moe.weighted_combine`：`out` + `expert_down [tokens,top_k,hidden]` +
    `weights [tokens,top_k]` → `out`，`initialize` 仅接受 0/1
- prepare 阶段校验维度、乘法溢出与各张量最小字节数，launch 只将绑定指针/属性异步提交到
  `BackendRunRequest.stream`；不分配显存、不引入 host sync。
- `moe.shared_scale_add` / `moe.weighted_combine` prepare 强制输入 `out` 与输出
  `out` 指向同一 device buffer（in-place alias）；`gfx906_moe_ops_kernels.cpp` 的
  weighted combine kernel 改为按 `hidden` 跨步循环，修复 hidden > 256 时只算前 256 列
  的静默截断 bug。`engine/tests/test_gpu_moe.cpp` 增加 hidden=520 的 combine/shared 回归。
- `test_gfx906_automation` 扩展 fixture 至 17 个 op，覆盖三个新算子属性透传与
  missing attr / 输出过小 / initialize 非法 / 非 aliased out 等 fail-closed 负向断言。
- `build_hip_gfx906.sh` 增加 `-I"$REPO/engine"`，使 helper 库 wildcard 编译
  `gfx906_automation*.cpp` 时能解析 `backend_automation.hpp`。
- 验证：CPU plain + ASan/UBSan `test_gfx906_automation` 通过；wpp hipcc 全量插件
  构建与 helper 库构建通过；MI50 真机 `test_gpu_moe` 通过
  （`checks=49 failures=0`，含 hidden=520 用例）。

## D-018 Backend QSA lightning-indexer 自动化算子（2026-12-29）

- 新增 `gfx906_automation_ops_qsa_indexer.cpp`，通过 `BackendOpRegistry` 封装
  `gfx906_qsa_indexer_abi.h` 的全部 5 个入口：
  - `qsa.idx_append_pool`：`raw_new [M,idx_dim]` + `raw_cache [cap_cells,idx_dim]` +
    `pools [cap_pools,idx_dim]`（+可选 `norm_w [idx_dim]`），原地追加/池化，outputs 0；
  - `qsa.idx_prepare_q`：`q_in [M,n_heads,idx_dim]`（+可选 `norm_w`）→ `q_out`，允许 alias；
  - `qsa.idx_select`：`q, pools`（+可选 `stats_dev`、`err_code_dev`）→
    `scores_out, sel_pools_out, pools_count_out, cells_out, cells_count_out`；
  - `qsa.idx_stats_zero`：`stats_dev [3] int64` 异步清零；
  - `qsa.idx_dense_cells`：可选 `stats_dev` → `cells_out, cells_count_out`。
- prepare 严格校验维度、rope_dim 偶性/上界、`pos0+M`/`M*n_heads`/元素/字节溢出，以及
  `cap_cells/cap_pools/n_pool_stride/pools_stride/cells_stride` 容量约束、append_pool
  动态 shared memory 上限（与 raw ABI 的 ARG/DIM/CAP 规则一致），launch 只异步提交到
  `BackendRunRequest.stream`。
- `test_gfx906_automation` fixture 扩展至 22 个 op，覆盖 5 个新算子属性/stream 透传与
  cap_cells 越界、odd rope_dim、missing attr、too-small tensor、n_pool_stride/
  pools_stride/cells_stride 越界、dense cells_stride、stats too-small 等负向断言；
  另测可选输入省略（append_pool 3 输入/prepare_q 1 输入/select 2 输入/dense_cells 0 输入）
  路径与 stub 指针/stream 透传。
- 验证：CPU plain + ASan/UBSan `test_gfx906_automation` 通过；wpp hipcc
  `build_clevis_plugin.sh` 全量插件构建通过。

## D-019 Backend 融合 MoE router softmax+top-k 算子（2026-12-29）

- `gfx906_moe_ops_abi.h` 新增 `si_hip_gfx906_moe_router_softmax_topk_f32`；
  `gfx906_moe_ops_kernels.cpp` 新增 `moe_router_softmax_topk_f32_kernel`：每 token 一个
  block（`w3::kBlockThreads`），复用原 softmax 的 block max/sum 归约与循环顺序，写回归一化
  `probs` 后 `__syncthreads()`，随后调用共享的 `moe_topk_renorm_block_f32`。
- Top-k 选择由原单线程 `O(k*E)` 改为 block 并行：每个线程跨步扫描 expert，调用
  `w3::block_argmax_f32` 做 block 归约，tie 仍取较小 expert id；每轮由 thread 0 写回
  `ids[k]` 后 `__syncthreads()`，下一轮从全局 `ids` 构造已选集合，保持按值降序、同值按
  id 升序的确定性顺序，`renorm_floor` 与 double 累加顺序不变。原独立
  `moe_topk_renorm_f32_kernel` 也改为同 helper + `w3::kBlockThreads` 启动，不再单线程扫描。
  `logits` 允许 alias `probs`。
- engine `gpu_moe_ops.{hpp,cpp}` 新增 `gpu_moe_router_softmax_topk_f32`，并让
  `gpu_moe_router_f32` 用单次融合 launch 替换 softmax+topk 两次 launch（Qwen4 每层
  router 少一次 kernel launch，ids/probs/weights 语义与旧路径一致）。
- automation 新增 `gfx906_automation_ops_moe_router.cpp` 注册 `moe.router_softmax_topk`
  （inputs `logits`，outputs `probs, topk_ids, topk_weights`，attrs
  `tokens/n_experts/top_k/renorm_floor/renorm`），prepare 校验维度/renorm_floor/乘法与
  元素/字节溢出和各张量最小字节数，launch 仅向 `BackendRunRequest.stream` 异步提交。
- `test_gfx906_automation` fixture 扩至 23 个 op，覆盖 `moe.router_softmax_topk` 属性/指针/
  stream 透传、默认 renorm/floor 路径及 missing top_k、top_k>n_experts、renorm_floor<=0、
  too-small logits/topk_ids/topk_weights 负向断言；`engine/tests/test_gpu_moe.cpp` 新增
  `test_fused_router_case`（T=5/E=12/K=3 与 T=3/E=256/K=8，覆盖正常与 logits==probs
  alias 路径、非法 top_k 拒绝）、`test_fused_ties_wide`（T=2/E=300/K=5 覆盖跨 block 跨步、
  tie 取小 id 以及独立 top-k 路径），并输出 T=256/T=1 E=256/K=8 融合前后微基准。
- 验证（wpp MI50 真机）：CPU plain + ASan/UBSan `test_gfx906_automation` 通过；wpp hipcc
  全量插件/helper 构建通过；`test_gpu_moe` 80 checks / 0 failures（max_abs=2.384186e-07）。
  基准（单次平均）：T=256 E=256 K=8 分离 softmax+topk 43.579 us vs 融合 41.738 us；
  T=1 分离 31.043 us vs 融合 29.073 us（改造前单线程 top-k 路径分别约 1270 us / 1243 us）。

## D-020 Backend GDN/PLE depthwise-conv 通道并行化（2026-12-29）

- 问题：`si_hip_gfx906_gdn_conv1d_silu_f32` 与
  `si_hip_gfx906_ple_conv_residual_f32` 原按 `<<<channels/hc_dim, 1>>>` 启动，
  每个 block 仅 1 个线程（其他 63 lanes 空转）；Qwen4 配置下 channels=8192
  （GDN conv: 2*16*128 + 32*128，PLE hc_dim: 4*2048），造成大量单线程 wavefront。
- 修复：
  - `gfx906_gdn_kernels.cpp` 的 `gdn_conv1d_silu_f32_kernel` 改为
    `ch = blockIdx.x * blockDim.x + threadIdx.x`，按
    `ceil(channels / w3::kBlockThreads)` blocks × `w3::kBlockThreads` 线程启动；
    每通道历史/卷积更新仍由单线程按 T 顺序完成，无跨通道共享状态和同步。
  - `gfx906_ple_kernels.cpp` 的 `ple_conv_residual_f32_kernel` 同样改为
    `ch = blockIdx.x * blockDim.x + threadIdx.x`，按 `ceil(hc_dim / w3::kBlockThreads)`
    启动；每通道 hist/res/conv_out 独立。
- 测试/基准（wpp MI50，`run_w3_tests.sh` 全量通过）：
  - `test_gpu_gdn` 72 checks / `test_gpu_ple` 70 checks，0 failures；
  - `test_gpu_ple` qwen_style fixture 调整为实际 hidden=2048（hc_dim=8192），覆盖真实通道规模；
  - `gdn_step_qwen_style` 241.949 us → 221.8–224.6 us（多轮约 7–8% 改善）；
  - `ple_step_qwen_style`（C=4 D=2048 fixture，改造前后均在 main 1cf8e3e 与本分支同配置重测）58.722 us → 41.2 us 左右（约 30% 改善）。

## D-021 Backend GDN delta 状态更新 warp-per-row 并行化（2026-12-29）

- 问题：`gdn_delta_f32_kernel` 原为每 block 对应一个 v-head（`<<<n_v_heads, kBlockThreads>>>`），
  线程 `j` 独占一整行 state（`qk_dim` 列）串行做两次点积/更新；32 个 heads 仅占 32 个
  block，且同一 warp 内相邻 lane 访问不同 row、步长 `state_cols`，访存不合并；Qwen4
  解码时该 kernel 成为 GDN step 主要耗时（`gdn_step_qwen_style` 约 225 us）。
- 修复：`gfx906_gdn_kernels.cpp` 改为每个 64-lane wavefront 处理一行 state：
  - `task = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 6)`，`hv = task / v_dim`，
    `j = task % v_dim`，`lane = threadIdx.x & 63`；按 `ceil(n_v_heads * v_dim / 4)` blocks ×
    `kBlockThreads` 启动。
  - 第一遍 `for (i = lane; i < qk_dim; i += 64)` 对 row 乘 `dcy` 并累加 `dot`，
    `warp_sum_f32` 后 lane 0 写入 `__shared__ s_dot[warp_id]`；`__syncthreads()` 后读取。
  - 第二遍 `row[i] += d * kh[i]` 并累加 `out_dot`，warp 归约后 lane 0 写 `delta_out`；
    每行状态仍由唯一 wavefront 独占更新，无跨 head 竞争；math 语义不变（仅点积归约顺序为
    warp 内分片求和，测试容差内）。
- 测试/基准（wpp MI50，`run_w3_tests.sh` 全量通过）：
  - `test_gpu_gdn` 72 checks，failures=0，`max_abs_seen=4.768372e-07`；
  - `gdn_step_qwen_style` 约 224.6 us → 37.373 us（约 6 倍加速）；
  - `gdn_step_tiny` 约 38.6 us → 19.539 us（约 2 倍加速）。

## D-022 构建新鲜度与 legacy engine 链接修复（2026-12-29）

- 问题：
  - `engine/build_engine.sh` 在引入 `VramBackendAdapter` 后仍只编译 `vram_manager.cpp`，
    `model_memory_service.cpp` 引用 `VramBackendAdapter` 导致链接未定义符号；
  - `engine/build_engine_core.sh`、`plugins/shallow-infra-engine/build_clevis_plugin.sh`
    只在 backend/model 插件 `.so` 不存在时构建，源码/头文件更新后会复用陈旧 `.so`，
    造成跨 ABI 混用；
  - `engine/ensure_engine_core.sh` 用相对 `OUT_DIR` 时会被 `build_engine_core.sh` 的 `cd`
    影响，且扫描 `engine/tests`、`main.cpp`、`.sh` 触发无谓重建；
  - `engine/tests/run_w5_tests.sh` 仍链接已移除的 `libshallow_infra_memory.a` 与只含
    `vram_manager.cpp` 的 runtime 测试编译命令。
- 修复：
  - `build_engine.sh` 增加编译 `memory/src/nexusdb_adapter.cpp` 为 `mem_vram_adapter.o` 并
    链接进 engine binary。
  - `ensure_engine_core.sh` 将 `OUT_DIR` 绝对化；只扫描实际 core 输入（engine 顶层源码/头、
    memory、backend cpp），排除 tests/main.cpp 与 `.sh`；补 `build_engine_core.sh` 自身时间戳。
  - `build_engine_core.sh` 与 engine 插件构建脚本增加 mtime 新鲜度检查：backend/model
    `.so` 任一依赖源码/头/生成头/构建脚本/`plugin.clevis` 更新则重建；engine 插件构建把
    stale 检查后的 model `.so` 复制到 `build/plugins/`；`ENGINE_CORE_DIR`/`OUT_DIR`
    在脚本内绝对化后再用于 `-L`/rpath 与输出路径。
  - `run_w5_tests.sh` 改为直接编译 `vram_manager.cpp` + `nexusdb_adapter.cpp` 并链接
    `build/memory/libshallow_infra_memory.so`；helper 缺失或其依赖（backend cpp 含 `.cuh`、
    build 脚本、memory 头、engine 顶层头）更新时重建。
  - `build_engine.sh` 的 helper 符号校验改为先捕获 `nm` 输出再用 here-string `grep -qx`，
    避免 `set -o pipefail` 下 `grep -q` 提前关闭管道触发上游 SIGPIPE 导致误报缺符号。
- 验证（wpp）：
  - `bash engine/build_engine.sh` RC=0，成功链接 `build/shallow-infra-engine`；
  - `touch` backend 源文件后以相对 `ENGINE_CORE_DIR=build/core-rel` 运行 engine 插件构建：
    backend `.so` mtime 更新、core 生成在 repo 根 `build/core-rel/`（未落到 `engine/build/`）、
    插件构建 RC=0；立即二次构建 backend/model/core mtime 均未变化（无无谓重建）；
  - `SI_W5_SKIP_QWEN=1 SI_W5_SKIP_MTP=1 bash engine/tests/run_w5_tests.sh`：runtime 测试
    编译并运行 `W5_RUNTIME_TEST: ALL PASSED`、engine 插件与 harness 构建通过；脚本最终
    rc=1 来自环境残留 VRAM 438MB vs 基线 88MB 的既有 hygiene 警告（无 KFD 进程），与本次
    构建修复无关。

## D-023（2026-12-29）：宽行 RMSNorm/PLE gate 行内并行度提升

- 问题：`rmsnorm_f32_kernel` / `l2norm_inplace_f32_kernel` / `ple_gate_f32_kernel`
  固定按每行 256 线程（4 wavefronts）启动。Qwen4 hidden=2048 时整模型 RMSNorm
  单 token 仅 1 个 block×256 线程，PLE gate 也仅 `hc=4` 个 block×256 线程，
  每 block 内并行度不足，单行两遍遍历延迟偏高；`ple_step_qwen_style` 约 41.2us。
- 修复：`w3::block_sum_f32` 改为按 `blockDim.x` 动态汇总最多 `kMaxWarpsPerBlock=16`
  个 warp（≤1024 线程，既有 256 线程调用不变）；`gfx906_vec_kernels.cpp` 新增
  `row_threads(n)`，n≥2048 用 1024 线程、n≥1024 用 512、n≥256 用 256、否则取
  64 的倍数（≤64 用 64），用于 rmsnorm 与 l2norm；PLE gate 按 hidden 选
  1024/256/64 线程并复用 `w3::block_sum_f32`。
- 验证：`run_w3_tests.sh` 全部通过（vec 76 / gdn 72 / moe 80 / ple 70，failures=0）；
  `rmsnorm_2048` 8.823us → 5.131us（约 42% 提速），`ple_step_qwen_style`
  41.748us → 27.846us（约 33% 提速）；完整插件栈 Qwen4-35B-A3B 16-token greedy
  harness PASS，ids/text 与合并前基线一致，ms_per_generated_token 573.505 → 508.484
  （约 11.4% 端到端提速），cpu_matvec_calls=0。

## D-024（2026-12-29）：device_act 激活链打通 HC mixed 与 MoE FFN 设备指针接力

- 问题：`SI_W7_DEVICE_ACT=1` 下 `qwen4_forward.cpp` 仍每层调用 `hc_mix` 把
  `mixed_` D2H 回 host（2×40=80 边界/fwd），再在 GDN/QSA/MoE 内把 `cur_` 重新
  upload 到 `kSlotActivationInput`；FFN 侧 `run_w3_shared_expert` 又把 routed+shared
  输出 D2H 回 host（40/fwd），`hc_combine_device` 再 uploadAsync 回设备。
- 修复：
  - `gdn_forward`/`qsa_forward`/`moe_forward` 增加可选 `x_override` 设备指针，非空时
    直接消费 `hc_mix_launch` 返回的 `kSlotHcMixed`，跳过 `cur_` upload。
  - dev_act 主循环 attn/ffn 两次 `hc_mix` 改直接调用 `hc_mix_launch(..., res_device=true)`
    （无 D2H），不再写 host `cur_`/`mixed_`。
  - `run_w3_shared_expert` 增加 `keep_device/out_dev`：dev_act 下 routed+shared 结果留在
    `moe_out_dev` 并直接交给 `hc_combine_device(nullptr, ffn_dev)`，跳过 shared 边界
    D2H 与 block H2D；legacy/MTP 3 参数调用保持原样。默认仍由 `SI_W7_DEVICE_ACT=1`
    opt-in，legacy 路径（含 dump）不变。
- 验证：重新构建 model/engine/backend 插件成功；`SI_W7_DEVICE_ACT=1` 16-token greedy
  harness PASS，ids/text 与合并前基线逐字一致；`host_boundaries` 4060→1660
  （`chain` sync 桶 4040→1640，剩余 GDN30+QSA10+router40+PLE1+refresh1/fwd），
  `host_syncs` 9049→6629（`reasons [502,1640,20,0,4467,...]`），`compute_ops`
  13900→12300，`h2d_bytes` 10011425608→9887373128，`d2h_bytes`
  1464034080→1353252320；elapsed 472.148→433.487 ms/token，cpu_matvec_calls=0。

## D-025（2026-12-29）：默认启用 device_act，异步专家 finalize/x_override fail-closed

- 问题：D-024 后 `SI_W7_DEVICE_ACT=1` 路径已显著减少边界（1660 vs 5660）与
  host_syncs（6629 vs 10629），但默认仍关闭，正常 harness 仍走 legacy host 路径；
  同时 reviewer 指出（a）`SI_W5_EXPERT_ASYNC_DEMAND=1` 下 `endStep()->drainDemandLoads`
  依赖 compute 已 drain，而 dev_act keep_device 不再 drain；（b）非 trunk QSA/GDN 或
  非 W4 MoE 分支若收到 `x_override/out_dev` 会静默使用陈旧 `cur_`；（c）run_w4/moe
  注释仍描述旧的 shared boundary 同步不变量。
- 修复：
  - `Qwen4Engine::Impl::device_activation_enabled()` 统一判定：runtime/chain 存在、
    !dump_enabled、`SI_W7_DEVICE_ACT` 未设为 `0`（默认开启）且
    `ExpertCache::asyncDemandLoads()` 为 false；forward 与 stats 共用该函数。
  - `ExpertCache` 增加只读 `asyncDemandLoads()` getter；`SI_W5_EXPERT_ASYNC_DEMAND=1`
    时 dev_act 自动关闭回退 legacy compute-drained endStep（fail-closed）。
  - GDN/QSA/MoE 对非空 `x_override`（以及 MoE `out_dev`）在非对应 GPU/W2/W4 路径
    显式 throw；更新 run_w4/moe 关于 endStep ledger-only 与 evict compute fence 的注释。
- 验证（wpp）：
  - 插件栈重建 RC=0；16-token greedy harness 默认路径 PASS，ids/text 与基线逐字一致，
    `device_activation=true`，host_boundaries=1660，reasons=[502,1640,20,0,4467,0,0,0]，
    cpu_matvec_calls=0，433.314 ms/token（同次 opt-out 491.546 ms）。
  - `SI_W7_DEVICE_ACT=0`：PASS ids 一致，device_activation=false，boundaries=5660，
    host_syncs=10629，491.546 ms/token。
  - `SI_W5_EXPERT_ASYNC_DEMAND=1`（未设 SI_W7_DEVICE_ACT）：PASS ids 一致，
    device_activation=false（自动回退 legacy），boundaries=5660，reasons 中
    DEMAND_MISS=0。
  - 重新构建 helper（缺失时与 shared runtime 旧 helper strip 问题，需
    SHALLOW_HIP_RUNTIME 指向本 worktree helper）与 engine binary RC=0；
    `--gpu --mtp --mtp-gpu --max-tokens 16` MTP GPU smoke PASS，MTP ids/text 与基线
    逐字一致，drafts_accepted=7/10，device_activation=true，无回滚失败。

## D-026（2026-12-29）：GDN dev_act 设备输出直连 HC combine，移除每层 2MB host mirror 边界

- 问题：dev_act 下 `gdn_forward_w3` 仍每层 `downloadSync` 2MB ssm/128KB conv state
  mirror 和 hidden out（30 层/fwd × 20 fwd =600 边界，1.322GB D2H），但 W3 设备
  state 才是 canonical，W3 前向不会读 host `gdn_states`；MTP tentative rollback 由
  SessionManager device shadow 恢复，`hc_combine_device` 原本又把 host out 传回设备。
- 修复：`gdn_forward_w3`/`gdn_forward` 增加可选 `float ** out_dev`；dev_act 传入
  时跳过整个 host mirror/out downloadSync，直接返回 `kSlotOutputStaging` 上的
  projected output，由 `qwen4_forward` 直接 `hc_combine_device(nullptr, block_dev)`
  （同 compute stream 顺序，下次 GDN 才覆写该 slot）；dump 路径仍 legacy；legacy/
  opt-out 传 nullptr，行为逐字不变。fail-closed：非 W3 传 x_override/out_dev throw。
- 验证（wpp）：
  - 插件栈重建 RC=0；默认 harness PASS ids/text 逐字一致，device_activation=true，
    host_boundaries 1660→1060，reasons [502,1040,20,0,4467,0,0,0]（host_syncs 6029），
    d2h_bytes 1353252320→31063520（约 -97.7%），442.833 ms/token（同次 opt-out
    483.494 ms），cpu_matvec_calls=0。
  - SI_W7_DEVICE_ACT=0：PASS ids 一致，bounds=5660，host_syncs=10629，d2h 不变。
  - helper + engine binary 重建 RC=0；MTP GPU smoke（--gpu --mtp --mtp-gpu）
    PASS，ids/text 逐字一致，drafts_accepted=7/10，device_activation=true，
    host_boundaries 2507→1757（-30×25 target forwards），d2h 69MB vs 1.72GB，
    tentative rollbacks 30 均正确，无回滚失败。

## D-027（2026-12-29）：QSA dev_act 设备输出直连 HC combine，错误码/索引统计推迟到 token 边界

- 问题：dev_act 下 `qsa_forward_w2` 仍每层 `downloadSync` err/stats、K/V host mirror 和
  hidden out（10 层/fwd × 20 fwd =200 边界，2.46MB D2H），但 trunk QSA KV 存于 W4
  PageManager 设备页池，host `qsa_states` 在 W2 前向不被读取；每层同步只为把
  err/stats/out 取回 host，随后 `hc_combine_device` 又把 out 传回设备。
- 修复：`qsa_forward_w2`/`qsa_forward` 增加可选 `float ** out_dev`；dev_act 传入时
  跳过整个 per-layer downloadSync，保留 host mirror 的 resize（仅维持 position
  长度契约，值不维护），直接返回 `kSlotOutputStaging` 上 projected output，由
  `qwen4_forward` 直接 `hc_combine_device(nullptr, block_dev)`；kernel 错误码与
  W7-09 indexer stats（每层独立 `qd.stats`/`qd.err`）在 head 的 TOKEN boundary
  与 logits/res 合并下载，`QsaTokenBoundary` 一次校验错误并累加所有 QSA 层
  `idx_queries/idx_pools_total/idx_selected_cells_total/idx_pools_available_total`。
  dump/legacy/opt-out 传 nullptr，路径逐字不变；非 trunk W2 传 x_override/out_dev
  throw；out_dev + dump 在入口 fail-closed。
- 验证（wpp）：
  - 插件栈重建 RC=0；默认 harness PASS ids/text 逐字一致，device_activation=true，
    host_boundaries 1060→860（-200 = QSA 10 层 ×20 forward），reasons
    [502,840,20,0,4467,0,0,0]（host_syncs 6029→5829），d2h_bytes
    31063520→28605920（-2,457,600 = 200×12,288B），qsa 统计 queries=200 /
    pools_available=450 / cells_selected=2100 与基线一致，445.094 ms/token
    （同次 opt-out 482.447 ms），cpu_matvec_calls=0。
  - SI_W7_DEVICE_ACT=0：PASS ids 一致，bounds=5660，host_syncs=10629，
    d2h=1464034080，qsa 统计一致。
  - helper + engine binary 重建 RC=0；MTP GPU smoke（--gpu --mtp --mtp-gpu）
    PASS，MTP ids/text 与基线逐字一致，drafts_accepted=7/10，
    device_activation=true，host_boundaries 1757→1507（-10×25 target forwards），
    host_syncs 8335→8085，d2h 69,343,288→66,271,288（-3,072,000），
    tentative_rollbacks=30 正确，无回滚失败。

## D-028（2026-12-29）：PLE dev_act 残差/历史留设备，移除 PLE refresh 与 apply 两个 host 边界

- 问题：dev_act 下 PLE 层（layer 1）仍为先在 host 侧 apply：先 `downloadSync` 刷新
  host HC residual，再 `apply_ple_w3` 上传 residual、跑 PLE kernel 后 `downloadSync`
  回 residual 与 288KB ple_hist，随后 `hc_res_upload` 再传回设备（每 fwd 2 个
  chain boundary，PleHost→Device 往返）。但 dev_act 下 kSlotHcRes 是 canonical，
  PLE 历史设备态已由 SessionManager 持有并纳入 MTP tentative shadow。
- 修复：`apply_ple_w3` 增加可选 `bool res_device`；dev_act 下 `qwen4_forward`
  直接调用 `apply_ple_w3(res, ple_emb, true)`：跳过 host residual 上传与
  refresh downloadSync，以 `kSlotHcRes` 作为 PLE in-place residual 输入/输出
  （与 hc_mix_launch/hc_combine_device 同流），跳过后置 res/ple_hist
  downloadSync；host ple_hist 仅保留为 legacy/CPU mirror，设备 hist 仍为
  canonical 并由 tentative shadow 回滚。dump + res_device 在入口 fail-closed；
  legacy/opt-out 传 false 路径逐字不变。
- 验证（wpp）：
  - 插件栈重建 RC=0；默认 harness PASS ids/text 逐字一致，device_activation=true，
    host_boundaries 860→820（-40 = PLE 2 boundaries ×20 forward），reasons
    [502,800,20,0,4467,0,0,0]（host_syncs 5829→5789），d2h_bytes
    28605920→21396960（-7,208,960 = 20×(2×32768 res + 294912 hist)），
    qsa 统计一致，438.434 ms/token，cpu_matvec_calls=0。
  - SI_W7_DEVICE_ACT=0：PASS ids 一致，bounds=5660，host_syncs=10629，
    d2h=1464034080。
  - helper + engine binary 重建 RC=0；MTP GPU smoke（--gpu --mtp --mtp-gpu）
    PASS，MTP ids/text 与基线逐字一致，drafts_accepted=7/10，
    device_activation=true，host_boundaries 1507→1457（-2×25），
    host_syncs 8085→8035，d2h 66,271,288→57,260,088（-9,011,200），
    tentative_rollbacks=30 正确，无回滚失败。

## D-029（2026-12-29）：dev_act 支持异步 demand 专家加载，endStep 推迟到 token 边界

- 问题：D-025 为规避 `SI_W5_EXPERT_ASYNC_DEMAND=1` 下 `endStep()->drainDemandLoads()`
  在 compute 尚未 drain 时释放 copy event（compute stream 仍可能持有 eventWaitCompute
  依赖）而把 dev_act 整体回退 legacy；同时 `moe_forward` 在 dev_act 下每层都调用
  `ExpertCache::endStep()`，既不是真正的 token 边界，又使异步 demand finalize 与
  设备 compute 抢跑。结果是默认仍走同步 demand：1489 次 demand load、4467 次阻塞
  eventSync、437ms 等待/20 token。
- 修复：
  - `moe_forward` 增加 `defer_end_step` 参数；dev_act 的 `qwen4_forward` 传 true，
    W4 路径不再在每层 MoE launch 后立刻 `endStep()`，而是在 head 的 TOKEN boundary
    `downloadSync`（compute 已 drain）并完成 QSA err/stats 校验后调用一次
    `runtime_->experts()->endStep()`，使 async-demand 的 copy event 只在 compute
    确实完成后释放/翻转 lease，并保留每层 slot 在 token 内不可被同层 replan 的语义。
  - `device_activation_enabled()` 移除 `asyncDemandLoads()` 的 fail-closed 回退；
    `SI_W5_EXPERT_ASYNC_DEMAND=1` 与默认 dev_act 可组合；legacy/opt-out 路径的
    `moe_forward` 仍在每层 launch 后立即 endStep，行为不变。
- 验证（wpp）：
  - 插件栈重建（含 model plugin）及 helper/engine binary RC=0。
  - 默认（非 async）：PASS ids/text 逐字一致，dev=true，bounds=820，reasons
    [502,800,20,0,4467,0,0,0]，host_syncs=5789，d2h=21396960，442.33ms/token。
  - `SI_W5_EXPERT_ASYNC_DEMAND=1`（默认 dev_act）：PASS ids/text 逐字一致，
    dev=true，bounds=820，reasons [502,800,20,0,0,0,0,0]，host_syncs=1322
    （-4467 blocking syncs），async demand_loads=1489 / blocking_loads=0 /
    async_finalized=1489，b_line demand_blocking_syncs=0，batch_poll_calls=20
    （每 token 一次边界 finalize），d2h=21396960，419.13ms/token
    （同次默认 442.33ms，约 -5.2%）。
  - `SI_W5_EXPERT_ASYNC_DEMAND=1 SI_W7_DEVICE_ACT=0`：PASS ids 一致，
    dev=false，bounds=5660，reasons [502,5640,20,0,0,0,0,0]，host_syncs=6162，
    async_finalized=1489，460.72ms/token。
  - MTP GPU smoke（async+dev_act）：PASS，MTP ids/text 与基线逐字一致，
    drafts_accepted=7/10，dev=true，bounds=1457，reasons
    [1766,1432,25,0,0,0,0,0]，host_syncs=3223，d2h=57260088，
    tentative_begins=100 / rollbacks=30 正确，total_ms=8360.2，
    async_loads=1512 / blocking=0 / finalized=1512。

## D-030（2026-12-29）：gfx906 routed MoE row-parallel 内核 + shared expert 融合

- 问题：旧 `moe_grouped_fused_kernel` 每个 `(token,k)` assignment 一个 block（16 waves），
  同 slot 多 token 重复读整行权重，wave 利用率低；Q4_K/Q5_K down projection 在 ff=512
  时每行仅 8 个 block（旧路径仅 16/64 lanes 有效）；shared expert 走 6 个独立 launch。
  端到端 442ms/token 中 MoE 占 83%。
- 改动（`perf/moe-row-parallel`，base `cf2cea2`）：
  - 新增 row-parallel `moe_grouped_gate_up_kernel`（8 rows/block，每 wave64 负责一行，
    gate/up 成对算并写 SiLU(g)*u 到 scratch）与 `moe_grouped_down_kernel`（输出行并行，
    按 assignment 权重 atomicAdd 到 token out）；`gpu_hip.cpp` 稳定路径始终分配/复用
    `moe_scratch` 强制 row-parallel，无 scratch 保留旧 fused fallback。
  - 新增 `gfx906_moe_grouped_helpers.h`：`quant_row_width_for()` 按 kind/cols 计算每行
    lane 数（Q8_0 2 lanes/block，Q4/5/6 8 lanes/block），宽度感知 `dot_quant_row_width`
    与 `warp_allreduce_sum_width`；down projection Q4/Q5 在 ff=512 可 4 行/wave 并行
    （Q8_0 2 行/wave）；`dot_quant_row_pair_q4k_lanes64()` 让 gate/up 同 row 共享 x load。
    数值累计顺序与全宽一致。
  - 新增 `gfx906_moe_shared_expert.cpp` + ABI：shared_gate、gate/up/SwiGLU 融合、
    down×shared_gate 直接累加 out 共 3 个 launch；`gpu_moe_shared_expert_f32` 在 gate/up
    类型一致时优先融合路径，不支持/失败回退旧 6-op。
- 验证（wpp，全 GPU 运行 flock 串行）：
  - W1 `test_moe_grouped` 全绿，误差与优化前一致（Q4_K qwen nt=16 active=93 skip=35
    max_abs=1.221e-04 scale_rel=1.991e-07；Q8_0 nt=4 max_abs=1.221e-04 scale_rel=2.152e-07）。
  - 微基准（nt=16 top8 slots=16 H=2048 F=512）：Q4_K 3549.55→777.02 us（291.5 GB/s，
    4.57×）；Q8_0 2339.81→1015.39 us（421.3 GB/s，2.30×）。
  - 端到端 A/B 同锁同 harness（16 tokens）：baseline `cf2cea2` 457.362ms/token；
    优化版 291.671 / 292.627ms/token（中位 292.6，-36.0%，1.56×）；ids/text 逐字一致
    PASS，host_syncs 5789 不变，runtime compute_ops 11131→8731（shared 融合 -2400 =
    800 层-token × 3 launch），demand/prefetch/evict 计数逐项一致。
  - 关键发现：临时 host trace 显示 800 次 MoE 调用累计 pred=5.6ms、poll=1105.7ms、
    plan=2647.6ms、mapw=37.9ms、launch=19.8ms；瓶颈已转移到 ExpertCache host 侧
    全量 broker poll（global_poll_ns≈339ms/800 次）与 completeSlot/issueExpertLoad
    每 slot 调 broker_.poll（合计约 1.8~2.0s）及 legacy demand eventSync（~409ms）。
    下一步独立 PR 做 targeted lease completion / poll 去重，并评估 dev_act 下
    `poll_dedup_global` 与 async-demand 默认化。
- 报告：`docs/reports/PERF_MOE_KERNEL_20261229.md`。

## D-031（2026-12-29）：ExpertCache targeted lease completion + trunk poll dedup

- 问题：PR #27 host trace 显示 GPU kernel 已不是端到端主瓶颈；800 次 MoE 调用
  poll=1105.7ms / plan=2647.6ms。`VramLeaseBroker::poll()` 每次全量扫约 1.2 万
  lease（poll_transitions+poll_reap 两遍，单次 0.4~0.5ms），而 `completeSlot`
  （每 prefetch slot 一次）、legacy demand `issueExpertLoad`（每 demand load 一次）
  和 `ExpertCache::poll(layer)`（40 层/forward）都在反复调用。此外 `completeSlot`
  原先先 eventRelease 再 poll，事件已删导致 eventReady=false，slot 的 3 个 LOADING
  ticket 可能滞留 pending。
- 改动：
  - `VramManager::poll_transition(lease_id, event_ready)`：仅完成该 lease 的 pending
    migration ticket，O(log N)；原 `poll_transitions` 不变。`VramLeaseBroker::pollLease`
    转发并复用 backend eventReady。
  - `ExpertCache::completeSlotLeases`：对 gate/up/down 三个 lease 逐一 targeted 完成。
    `completeSlot` 改为先 targeted 完成再释放事件；legacy demand `issueExpertLoad`
    与 `planLayer` pin-drain 分支改为 sync → targeted 完成 → release，去掉全量 poll。
    `drainDemandLoads` 保留每 token 一次全局 sweep（batch_poll_calls 语义不变）。
  - `EngineRuntime` 创建 trunk ExpertCache 时对多 MoE 层开启 `poll_dedup_global=true`
    （40→1 次全量 sweep/forward）；单层 MTP 私有 cache 不开启。
  - `memory/tests/test_vram_residency.cpp` 增加 targeted 路径用例。
- 验证（wpp，flock 串行）：
  - `test_vram_residency` OK (60 checks)；`run_w4_tests.sh` 全过，
    `test_w7_expert_sync` OK (802 checks)；memory shared/static + 插件栈重建 RC=0。
  - harness 16 tokens 同锁 A/B：baseline cf2cea2 457.362ms/token；本改动默认
    372.074 / 372.811ms/token（中位 372.4，-18.6%，1.23×）；ids/text 逐字一致，
    host_syncs 5789 不变，layer_poll_calls 800 不变，global_poll_calls 800→20，
    global_poll_ns 432.27ms→14.82ms（-417ms/20tok），demand/prefetch/prediction/evict
    计数逐项不变。
  - 可选：SI_W5_EXPERT_POLL_DEDUP=1 374.9ms；SI_W5_EXPERT_ASYNC_DEMAND=1 406.2ms
    （+dedup 372.4ms），未优于默认 legacy，维持关闭。
- 报告：`docs/reports/PERF_EXPERT_POLL_TARGETED_20261229.md`。

## D-032（2026-12-29）：Prefetch 置信度门限默认值（模型自适应 5/n_experts）

- 问题：PR #27/#28 后 main `f65156f` 端到端 ~200.6 ms/token。
  `SI_LOAD_TRACE=1` 显示 `issueExpertLoad` 的 3 次 pageable `hipMemcpyAsync`
  合计 2047.6 ms/20tok（3505 专家，约 584 µs/专家；broker tag/begin/tail
  合计仅 ~51 ms，kernel launch ~21 ms）。其中 prefetch_loads=2016 只被消费
  472 次（23.4%），1544 次无效预取约 3.2 GB H2D；evictions 仅 11，说明不是
  全量替换。
- 改动：`EngineRuntime::createW4Infra()` 在 `pc.min_confidence<=0` 时设置
  模型自适应默认 `5.0 / spec_.moe.n_experts`（Qwen4 256 专家 ≈0.01953）；
  `SI_W5_PREDICT_MIN_PROB` 环境变量仍可覆盖（含显式 0 关闭）。
- 验证（wpp，flock）：
  - `run_w4_tests.sh` ALL PASSED（test_w7_expert_sync OK 802 checks）；
    插件栈重建 RC=0；`check_w5_stats.py` W5_STATS_OK / W7_SYNC_OK。
  - A/B 同 harness 16 tokens：main f65156f 200.571 ms/token；默认门限
    137.055 / 132.800 ms/token（中位 134.9，-32.7%，1.49×）；ids/text
    逐字一致；demand_loads 1489→1961，prefetch_loads 2016→0，
    h2d_bytes_decode 7.31→4.10 GB（-44%），evictions 11→0。
  - 门限扫描：0.005 与旧默认相同（201.7ms）；0.01 142.3ms（85 loads）；
    0.02 136.0ms（0 loads）；5/256≈0.01953 与 0.02 一致。
- 报告：`docs/reports/PERF_PREFETCH_CONFIDENCE_GATE_20261229.md`。

## D-033（2026-12-29）：并行 H2D 拷贝工作池（expert gate/up/down batch）

- 问题：main `6aa539d` 137.055 ms/generated-token（elapsed 2192.88ms/16tok，
  20 forward ≈109.6ms/forward）。trace：MoE host 1905.5ms/20tok，planLayer
  1271.3ms，demand_load 1240.6ms，issueExpertLoad 的 3 次 pageable
  hipMemcpyAsync 合计 1165.7ms（1961 专家 ×3 = 5883 次 ≈198µs/次）。
  单线程 pageable 620KB 阻塞 host 152µs（4.27GB/s）；多线程各自 stream 实测
  2 线程 7.42GB/s、4 线程 11.42GB/s（2.67×）。
- 改动：
  - `engine/gpu.hpp` / `engine/gpu_hip.cpp` 新增 `gpu_h2d_async_batch`（count<=8）：惰性 3-worker
    copy pool（`SI_H2D_COPY_WORKERS` 1..8），每 worker 独立非阻塞 HIP stream；
    worker 执行 `hipMemcpyAsync` + 自有 stream 上 `hipEventRecord`；batch 只等
    提交完成不等 GPU 完成，事件契约不变；每次 batch 前在 copy_stream 上
    record 持久 `copy_fence_ev`，worker 先 `stream_wait_event` 保证 FIFO-after
    evictSlot compute-fence 等依赖；`gpu_destroy` 先停/join worker、sync 并
    销毁 worker streams；池不可用回退顺序路径；失败清理已建事件。
  - `ICopyBackend::h2dAsyncBatch` 默认顺序回退，`GpuCopyBackend` 覆盖。
  - `issueExpertLoad` gate/up/down 一次批提交（事件/beginLoad/task/统计不变）。
- 验证（wpp，flock）：插件栈重建 RC=0；`run_w4_tests.sh` ALL PASSED
  （test_w7_expert_sync OK 802 checks）；W5_STATS_OK/W7_SYNC_OK；harness
  A/B 16 generated tokens：main `6aa539d` 137.055ms → 本改动
  109.723/110.357ms（-19.7%，1.25×），ids/text 逐字一致，
  demand_loads=1961/prefetch=0/evictions=0、h2d_bytes_decode=4,098,555,904、
  host_syncs=7205 全部与 main 一致；`SI_W5_EXPERT_ASYNC_DEMAND=1` 109.747ms、
  host_syncs=1322，与默认等价，保持默认关闭。
- 审查修复（NO-GO B1）：fence 事件创建/record 失败改为 fail-closed（无 worker/
  顺序回退，worker 缺 fence 直接失败）；`SI_H2D_COPY_WORKERS=0` 可禁用池。
- 补充验证：`SI_W5_EXPERT_SLOTS=24` 强制淘汰 evictions=1588 /
  evict_async_markers=1588，122.312ms，ids/text 逐字一致；workers=0 回退
  134.208ms，ids/text 一致；默认重测 113.039ms。
- 报告：`docs/reports/PERF_H2D_COPY_BATCH_20261229.md`。

## D-034 专家 host 源页锁定（hipHostRegister）消除 pageable 拷贝串行

- 背景与定位（main `94f0525`，PR #30 合并后）：
  - 逐阶段计时（20 forward / 800 MoE 层）：routeDL ~463ms/20fwd、plan ~995ms/20fwd；
    对 `issueExpertLoad` 内部插桩显示 `batch`（`gpu_h2d_async_batch` 主线程等 3 worker
    完成提交）累计 ~1175ms/20fwd，而 `eventSync` 仅 ~34ms——瓶颈是 **pageable 源页
    的驱动内 host staging 拷贝本身**，不是事件同步或 CPU 决策。
  - worker 内 pinned-ring 中转实验（`/home/wpp/si-wt/pinned-h2d`）反而慢 ~9ms
    （121 vs 112ms，多一次 memcpy + guard 同步），已放弃不入库。
- 根因与方案：
  - GGUF 专家权重通过只读 `mmap` 映射在普通 pageable 页上；`hipMemcpyAsync` 对 pageable
    源页由驱动做 host 端临时固定并阻塞调用线程拷贝。改用 `hipHostRegister` 对每层
    gate/up/down 连续专家页段（按 4096 页对齐取外包区间）一次性预固定后，驱动直接
    对固定物理页做异步 DMA。
  - 独立压测（真实 GGUF mmap 1GB）：`hipHostRegister` 141.2ms（rc=0）；注册后即使张量
    基址非页对齐（偏移 64B），150 次切片拷贝总 host 调用仅 **2.2ms（~15µs/次）**，
    3 线程并发提交仅 **1.0ms**，DMA 带宽 **9.91–10.94 GB/s**（pageable 约 3.5 GB/s）。
- 改动（默认开启，`SI_W5_EXPERT_PIN_HOST=0` 或 `ExpertCacheConfig::pin_host_sources=false` 关闭）：
  - gfx906 后端 C ABI 新增 `si_hip_gfx906_mem_host_register` / `_unregister`
    （`hipHostRegisterDefault`；`hipErrorHostMemoryAlreadyRegistered` 视为成功，
    兼容相邻张量共享边界页；失败返回非 0）。
  - `gpu_host_register` / `gpu_host_unregister` 与 `ICopyBackend::hostRegister` /
    `hostUnregister`（默认 no-op true，Mock 无副作用；`GpuCopyBackend` 覆盖）。
  - `ExpertCache::setHostSource` 对 `gate/up/down` 三段 `[floor(lo,4096), ceil(end,4096))`
    逐段注册并记入 `LayerPool::pin_ranges`；注册失败不回退报错、该段保持 pageable；
    同层重入先解注册旧范围；析构在所有流与 slot event 同步完成后 `hostUnregister`。
    新增只读诊断接口 `pinnedHostRangeCount(int layer)`。
  - 专家语义不变：不引入专家缺失/补救，GPU 计算仍按当前 slot_map/常驻槽执行，
    仅改变 host 源页的固定属性。
- 验证（wpp，flock 串行）：
  - 全量注册 **120/120 段成功、共 21.39 GB**，`setHostSource` 注册总耗时 **2914.1 ms**
    （一次性初始化开销）；进程退出后 VRAM 精确回落至基线 **408,883,200 B**（`:8080` 未监听）。
  - `run_w4_tests.sh` ALL PASSED（`test_expert_cache` OK 166 checks 含新增
    `test_host_pin_ranges`；`test_w7_expert_sync` OK 802 checks）。
    注：`run_w4_tests.sh --gpu` 的残留进程检查用 `pgrep -f shallow-infra-engine`
    误匹配了外层 shell 命令行自身，已用干净命令独立复核 VRAM/端口无残留。
  - 同锁交替 A/B（16 generated tokens = 20 forward，prefill 5 + decode 15，4 轮中位）：
    main `94f0525` **174.93 ms/token**（elapsed 中位 2798.9ms）；本分支
    `SI_W5_EXPERT_PIN_HOST=0` **173.74 ms/token**；本分支默认 **93.42 ms/token**
    （elapsed 中位 1494.6ms，**1.87× / -46.6%**）；默认 pin + `SI_W5_EXPERT_ASYNC_DEMAND=1`
    **90.76 ms/token**（**1.93×**，host_syncs 7205→1322）。四组 ids/text 逐字一致。
    本轮主机背景负载较高（tModLoader 服务与桌面进程，load ~5–8），故 main 绝对值高于
    历史安静时段的 108–115ms，交替对照与 pin=0 对照证明增益来自页锁定本身。
  - 长生成（`MEAS_TOKENS=48` 单请求）：pin+async 为 3090–3131ms（**64.4–65.2 ms/generated-token**，
    平均 ~15.4 tok/s），pin+sync 为 3192.9ms（66.52 ms/token）；48-token 下 ids 序列一致。
  - 强制淘汰安全验证（`SI_W5_EXPERT_SLOTS=24`，pin 默认开启）：`evictions=1588`、
    90.91 ms/token、RC=0、ids/text 一致（PR #30 同场景为 122.31ms）。
- 下一步：剩余 ~64ms/token 中，`routeDL`（每层 router `downloadSync` 等前序 GPU 算完+D2H）
  约 22.7ms/forward，`planLayer` 内 `issueExpertLoad` 调用仍约 11ms/forward（含 worker
  派发/事件创建开销），`wait`（slot_map flush + `waitForCompute`）约 10.7ms/forward。
  下一步推进设备侧 router→slot_map（去每层 `downloadSync`）与 canonical copy_stream
  直接批量入队（页锁定后无需 worker 中转）。
- 报告：`docs/reports/PERF_EXPERT_HOST_REGISTER_20261229.md`。

## D-035 页固定加固（S1 跨版本解注册安全 + S2 MTP 后端接口转发）

- 来源：PR #31（D-034）独立审查非阻塞建议 S1/S2（S3 失败注入单测后续补）。
- S1（`AlreadyRegistered` 不再误登记/误解注册）：
  - `si_hip_gfx906_mem_host_register` 改为仅在 `hipSuccess` 返回 **0**（本次新建 MemObjMap
    精确 key，调用方负责解注册）；`hipErrorHostMemoryAlreadyRegistered` 返回 **1**
    （页面已固定、可用于 DMA，但调用方不持有所有权、禁止解注册）；其他失败 `<0`。
  - `ICopyBackend::hostRegister` 返回类型 `bool` → `int`（`0` = owned、`1` = not owned、
    `<0` = fail；默认实现返回 `0` 使 mock 行为不变）；`gpu_host_register` 同步改为 `int`。
  - `ExpertCache::setHostSource` 仅在 `hrc == 0` 时 push 进 `pin_ranges`：彻底消除 ROCm
    带重叠预检版本下对非精确 key 地址 `hipHostUnregister` 触发 `RemoveMemObj` `guarantee` abort 的隐患。
- S2（`MtpGpuCopyBackend` 接口转发）：
  - `MtpGpuCopyBackend` 补齐 `hostRegister` / `hostUnregister`（转发 `inner_`，空 inner 时
    分别返回 `-1` / `true` 安全处理）与 `h2dAsyncBatch`（PR #30 遗漏的转发一并补齐）。
  - 修复 MTP 私有 `ExpertCache` 之前 `pin_ranges` 记入 3 段但实际未固定（基类 no-op）的虚报，
    并使 MTP 专家源真正经过 `inner_`（GpuCopyBackend）页固定与批量 H2D 提交。
- 验证（wpp）：
  - 全栈重建 RC=0（helper/backend/core/model/engine 全部重链）；`run_w4_tests.sh` ALL PASSED
    （`test_expert_cache` OK 166 checks）。
  - 插件路径 harness：默认 pin（trunk 120/120 段 hrc==0 成功）、pin+async、强制淘汰 slots=24 全部 RC=0，ids/text 与 main 逐字一致。

## D-036 修复 hipHostRegister 页段边界跨界 H2D 与 event_query 残留错误（MTP 回归）

- 现象与发现路径（全量回归驱动）：
  - D-034（PR #31）默认开启专家 host 源 `hipHostRegister` 后，只测了非 MTP 的 `plugin_path_harness_main16`（全部通过），未跑 GPU MTP 套件。合并后用 `run_mtp_gpu_tests.sh` 补测发现所有 `SI_MTP_GPU=1/ab` 运行首步 draft 抛 `W3 MoE router/top-k failed`；二分 `SI_W5_EXPERT_PIN_HOST=0` 通过、`=1` 失败，确认回归源自页固定。
- 根因链（逐层插桩实证）：
  1. `MtpGpu` 的 router 权重 `L.moe.router`（2MB）未被 `gpu_weights` 预上传，走 `device_tensor` → `chain->constant(t.data, t.nbytes)` → `gpu_h2d_sync` → `si_hip_gfx906_mem_h2d`。
  2. `t.data` 恰好落在相邻专家 `gate/up/down` 注册页段的边界页内（`lo <= t.data < hi`），而 `t.data + 2MB` **超出了注册页段上界 `hi`**。
  3. 微基准复现（`/tmp/reg_cross_test`）：ROCm 6.3.3 SVM memobj 查找对**起点在注册 memobj 内、但拷贝长度越出该 memobj 末尾**的范围返回 `hipErrorInvalidValue`（`hipMemcpy` 与 `hipMemcpyAsync` 均返回 1）；而起点在 `lo` 之外跨入注册区间（Case 0）正常。跨界非专家权重的 `gpu_h2d_sync` 因此失败，`constant()` 返回 `nullptr`，router matmul 收到空权重指针（`w=(nil)`，实测插桩确认）。
- 修复（仅在 gfx906 helper C ABI 层，改动集中且零热路径开销）：
  - `si_hip_gfx906_mem_h2d` 首次 `hipMemcpy`/`hipMemcpyAsync` 返回 `hipErrorInvalidValue` 且 `src_host` 落在**本进程成功登记的 `g_reg_ranges` 已注册区间 `[lo, hi)` 内**时，自动用普通未注册 host bounce 缓冲（`malloc`+`memcpy`+拷贝+同步后 `free`）重发；未注册区间/非 `InvalidValue` 错误一律原样返回，不掩盖非法指针错误。
  - `g_reg_ranges` 由 `si_hip_gfx906_mem_host_register`（`hipSuccess` 时插入精确 `[ptr, ptr+bytes)`）与 `_unregister`（`hipSuccess` 时按精确基址移除一项）维护；`hostRegister` 返回 `0` 的条目仍由调用方解注册，`pin_ranges` 与区间表一致。
  - 顺带修复 `si_hip_gfx906_event_query`：对预期内的 `hipErrorNotReady` 调 `(void)hipGetLastError()` 清除线程局部残留错误，防止后续 kernel launch 的 `hipGetLastError()` 误报（该缺陷在本轮排查中被识别并一并消除）。
- 验证（wpp，flock）：
  - C ABI 微基准：64MB 注册页段跨界 H2D `cross_boundary_h2d=0`（修复前 `rc=-1`）、区间内 H2D `=0`。
  - 完整 MTP GPU 套件（`run_mtp_gpu_tests.sh` 内层 `MTP_GPU_TEST_LOCKED=1`）：**所有功能性断言 PASS**（A/B shadow logits `worst_cos=1.0`、`argmax_match=28/28`；strict GPU D=1..4 与 CPU 对照 ids 与参考逐字一致、COW 语义完整；fault_init/session/step 注入回退 ids 一致；`reset_check` PASS；4 组 `events_live` 无正增量；`events_live` 跨 D 平坦；无残留进程、`:8080` 未监听）。脚本唯一非零项为写死的无桌面 VRAM 基线 `88,506,368B`：实测 `pre-run used=408,883,200B`、套件结束后稳定空闲 VRAM **精确回到 408,883,200B（零泄漏）**。
  - `run_w4_tests.sh` CPU 全过（`test_expert_cache` 166、`test_predictor_bridge` 86、`test_vram_w4_integration` 506、`test_w7_expert_sync` 802 checks）；GPU smoke 新增跨界字节一致性测试通过（`test_expert_cache` OK 219 checks，`partial-SVM cross-boundary H2D OK`），结束后 VRAM 同样回到 408,883,200B。
  - 插件路径 harness 无回归（PR #31/#32 已验证 D-034/D-035 主路径 ~84–93ms/token 与 main 输出一致）。
- 报告：`docs/reports/FIX_PIN_PARTIAL_SVM_20261229.md`。

## D-037 槽位图按需上传与 router 固定页 D2H（消 MoE 层内 host 串行开销）

- 定位依据（逐子调用 chrono 插桩，`moe_route_w3` + `run_w4_routed_experts` 9 段计时，20 forward / 800 层均值）：
  - `routeDL`（router `downloadSync`）0.569ms/层（~22.8ms/token）；`planLayer` 0.371ms/层（其中大头为 demand-miss `issueExpertLoad` 的 worker batch 派发阻塞）；`flushSlotMapAsync` **0.161ms/层（~6.4ms/token，仅传 1KB slot_map）**；`router_enq` 0.053ms/层、`setAssign` 0.027ms/层、`poll` 0.008ms/层。
  - 同时微基准测得 grouped MoE 算子本体吞吐良好（top-8 行并行 + memset 171–178 GB/s，40 层纯 kernel 时间仅 ~3.6ms/token；`q4k matvec` 130–175 GB/s），证明当时 60ms+ 级瓶颈不在 MoE GEMV 算力而在层内 host/PCIe 串行。
- 改动（严格保持模型输出与既有单测契约不变）：
  1. `map_host` 页锁定（`ExpertCache::initPool` 一次性 `hostRegister` 页对齐区间，池清理处随 `pin_ranges` 一同 `hostUnregister`）：消除每次上传 1KB slot_map 时的 pageable 驱动 staging。
  2. 新增 `ExpertCache::flushSlotMapIfUnchanged(int layer)`（不动 legacy `flushSlotMapAsync` 的非零返回/双缓冲翻转契约，既有测试零改动）：当 `map_host` 与当前 `map_active` 设备缓冲已上传内容一致时，直接返回当前活跃 `map_event`（或 `pollSlotMap` 已释放后的 0，DMA 已完成），不重复 H2D、不翻转 `map_active`；生产路径 `run_w4_routed_experts` 改用该方法，调用处既有 `waitComputePreferred(map_event)` 对 0 与非零事件均安全。
  3. `planLayer` 内去掉每次调用两次 `std::set<uint16_t>` 红黑树堆分配（`cur` 仅 top_k 个元素、`pred` 小集合），改为小 `vector` 线性查找 lambda，语义等价且零额外堆分配。
  4. `moe_route_w3` 增加默认参数 `need_weights = true`（MTP 等默认调用方仍下载 `weights`，行为不变）；主 forward 传 `false` 免掉第 3 路 `weights` D2H（主路径专家权重已由 `setAssignmentsDevice` 直接在设备侧使用 `weights_dev`）。router D2H 统一先落常驻 `malloc` 固定页中转块（页对齐外包 `gpu_host_register`，仅 `hrc==0` 时析构 `gpu_host_unregister`；`hrc<0` 回退直接 D2H 进 `std::vector`），完成后 `memcpy` 回 `W3Route`。
- 测试：新增独立单测 TU `engine/tests/test_moe_slotmap_opt.cpp`（注册进 `run_w4_tests.sh`，避免向已 880 行的 `test_expert_cache.cpp` 继续堆行数）：覆盖不变时跳过 H2D/不翻转 `map_active`、legacy 双缓冲交替契约保持、脏映射正常上传并字节一致、未知层安全返回 0。
- 报告：`docs/reports/PERF_MOE_IO_SLOTMAP_20261229.md`。

## D-038 修正 map_host 固定页被 setHostSource 解掉的 N1 并加固页区间边界（PR #34 审查跟进）

- 来源：PR #34 独立审查 GO 后非阻塞建议 N1/N2/N3（审查指出 D-037 实测加速主要来自 skip 与 router D2H，而 trunk 稳态 `map_host` 因 `initPool` pin 之后被 `setHostSource` 重入清理解注册而未真正固定页，且 `initPool` pin 不受 `pin_host_sources` 控制）。
- 修复：
  1. N1：`map_host` 固定页移至 `setHostSource` 内与 `pin_ranges` 同块管理（重入先解旧 `map_pin_range`，随后仅在 `cfg_.pin_host_sources && num_experts>0` 时重注册，`hrc==0` 记 owned），受 `SI_W5_EXPERT_PIN_HOST=0` 开关一致控制，且不再存在 `initPool` 之后构造函数抛错导致的注册泄漏窗口。`SI_W5_EXPERT_PIN_HOST=0` 对照分支也不会 pin `map_host`，可精确隔离页固定效果。
  2. N2：`map_uploaded_valid[0] = (map_event[0] != 0)`，初始上传未成功时不标记为已上传。
  3. N3：router D2H 固定页中转改用 `posix_memalign(4096, pin_bytes)` 精确页对齐分配，注册区间 `[raw, raw+pin_bytes)` 完整等于自身分配页块、不与相邻堆对象共享首尾页，根除与邻居页共享引发的跨界 SVM 敏感；析构 unreg 后指针置 nullptr。
- 报告：`docs/reports/PERF_MOE_IO_SLOTMAP_20261229.md` 补 D-038 小节。

## D-040 消除 map_host 页固定共享页重叠导致的析构期 hipHostUnregister abort（紧急稳定性修复）

- 现象：PR #34/#35（D-037/38）合并后跑多进程默认基线 A/B 时，进程 teardown 阶段触发 ROCm 内部 `Memobj map does not have ptr: 0x...` → SIGABRT（rc=-6），`hipHostUnregister` 的 ROCm `guarantee` abort 无法被外层 try/catch 捕获。
- 根因：`map_host` 是各层 `std::vector<int32_t>`（1KB）堆对象，D-037/38 对其 `data()` 做 4KB 页对齐外包注册后，`map_pin_range` 可能与相邻堆分配共享边界页；当重叠页注册/解注册导致 ROCm 内部映射被邻域解注册一并移除时，后续对该精确基址调用 `hipHostUnregister` 会在 `MemObjMap` 找不到 key 直接 abort。
- 修复（源头消除重叠 + 驱动 ABI 包装层兜底防崩）：
  1. `si_hip_gfx906_mem_host_unregister`（`gfx906_memory.cpp`）：在 `g_reg_mtx` 下仅当精确基址 `ptr` 在 `g_reg_ranges` 表中存在时才调用 `hipHostUnregister`（并先从表中移除以防异常路径重复调用）；未找到（重复解注册/非基址/非本进程注册）时清 `hipGetLastError()` 并返回 `-1` fail-closed，绝不进入 ROCm `hipHostUnregister`。
  2. `map_host` 不再直接固定自身堆 vector 页：改为在 `setHostSource` 的 `pin_host_sources` 分支内分配两块独立的 `posix_memalign(4096, align4k(num_experts*4))` 独占页缓冲 `map_stage_pin[2]`（注册精确区间 `[sp, sp+stage_bytes)`，零邻居页共享），仅 `hostRegister==0` 记为 owned；未启用 pin 或注册失败时 `map_stage_pin[b]==nullptr` 回退直接从 `map_host` 上传。清理/重入路径先 `hostUnregister` 后 `std::free` 并置 nullptr。
  3. `flushSlotMapAsync`（非 Fenced）上传源改为 `map_stage_pin[target]`（先 `memcpy` 1KB 内容）；`flushSlotMapAsyncFenced` 保持原 `map_host.data()` 直传不动（其 `consumer_compute_event` 分支仅做流等待不做 host 排空，避免 host staging 覆写竞态），无 pin staging 时回退 `map_host.data()`。H2D host 缓冲复用无数据竞争：覆写 `map_stage_pin[target]` 前已有原代码的 `map_event[target]` `eventReady`/`eventSync` 排空，且该 event 记录在同一 copy stream 的前一笔 H2D 之后，保证前一笔 DMA 已读完该 staging 页。`flushSlotMapIfUnchanged` 跳过路径完全不经 staging，亦不受影响。
- 验证（wpp flock）：
  - C ABI 专项测试 `/tmp/unreg_guard_test`：`reg=0 u1=0 u2_dup=-1 u3_nonbase=-1 u4_null=0`（重复/非基址解注册均安全返回 -1，零 abort）。
  - 连续 8 次独立进程完整生命周期跑 `plugin_path_harness_main16`（每次含初始化、页注册、生成与析构解注册）：8/8 退出码 0，严格 ids/text 断言全部通过。
  - 全量 W4 CPU 单测 7/7 PASS。

## D-039 EngineRuntime 默认开启 async demand 与 compute_stream 本流 D2H（消跨流交接与 host eventSync）

- 定位依据：
  - 同二进制 5 轮交替（48 generated）：默认 sync demand（`SI_W5_EXPERT_ASYNC_DEMAND=0`）中位 77.51ms 且样本大幅双模抖动（61.2–80.3ms，`host_syncs=13206`）；async demand 中位 63.37ms 且样本集中（`[61.0,61.3,63.8,65.1,63.4]`，`host_syncs=2634`）。
  - `downloadSync` 原路径在每次 D2H 前先 `compute_marker` 再 `eventWaitCopy` 把 `copy_stream` 排入 compute 之后，再在 copy stream 上做 D2H + `eventSync`。由于 `downloadSync` 本来就要 host 阻塞等所有 D2H 完成（返回时 compute stream 同样已全部排空），直接在 `compute_stream` 本流串行 D2H 再本流 marker 同步在语义上完全等价，却省掉每边界一次跨流 `hipStreamWaitEvent` 与 marker/copy 交接。
- 改动：
  1. `EngineRuntime` 构建 trunk `ExpertCacheConfig` 时默认 `ec.async_demand_loads = true`（仅组合根生效；`ExpertCacheConfig` 结构默认仍为 false，直接构造 `ExpertCache` 的 mock 单测行为不变）。`applyEnvPolicy()` 支持 `SI_W5_EXPERT_ASYNC_DEMAND=0` 显式覆盖回 false（env 未设置时保持 `cfg_` 原值，`=1/t/o` 仍置 true）。
  2. `GpuChainRunner::downloadSync` 默认在 `n_reqs > 0` 且 `gpu_compute_stream(h_)` 非空时直接在 `compute_stream` 上执行 `si_hip_gfx906_mem_d2h`，随后 `gpu_compute_marker` + `gpu_event_sync` 一次同步；保留 `counters_`、`SyncReasonScope` 与失败排空清理逻辑。提供 `SI_W5_LEGACY_DL_COPY_STREAM=1` 一键回退原 copy_stream 路径。
- 验证（wpp flock，同锁交替）：
  - 默认 vs 默认（双方 env 均不设）3 轮交替：48 tokens main `16c7551` 默认 63.80ms → D-039 默认 **60.27 ms/token**（**1.06×**，样本 `[60.4,60.3,59.5]`，约 16.6 tok/s，`host_syncs` 13206→2634）；16 tokens 94.80 → **90.86 ms/token**（**1.04×**，`host_syncs` 7205→1322）。显式 opt-out 组（`SI_W5_LEGACY_DL_COPY_STREAM=1` + `ASYNC_DEMAND=0`）为 64.13 / 98.23ms。三组 ids/text 逐字一致；全程 18 次独立进程生命周期零 abort。
  - MTP GPU 套件（干净重编 `build/shallow-infra-engine`，`MTP_GPU_TEST_LOCKED=1` flock）：12 组 strict GPU/CPU D=1..4 全 PASS（ids/COW 完整），shadow worst_cos=1.0、argmax_match=28/28，reset-check PASS，events_live 平坦；前后 VRAM 精确均为 408,883,200B 零泄漏（脚本 rc=1 仅为写死无桌面基线 88,506,368B）。
  - 全量 W4 CPU 单测 7/7 PASS（新增 `async_demand_env_opt_out` 单测覆盖 `=0` 覆盖 true 与结构默认不变契约）。
- 报告：`docs/reports/PERF_ASYNC_DEFAULT_CS_DL_20261229.md`。

## D-041 shared expert 与 planLayer/H2D 时间窗重叠（perf/moe-shared-overlap）
- **动机**：D-039 之后每层 `routeDL` 排空 compute_stream 后，host 在 `planLayer` 与 demand H2D 提交期间 GPU 计算流出现局部空窗；shared expert 只依赖 `x_dev`、不依赖 top-8 expert ids，且对输出缓冲做 `+=` 累加。
- **方案**：`moe_forward` W4 分支默认将 shared expert 先计算到独立常驻缓冲 `kSlotMoeSharedOvOut`（先异步清零），再在 compute_stream 上与随后 host 的 `planLayer`/H2D 并发执行；`run_w4_routed_experts` 写 `moe_out_dev` 后调用一次 `gpu_residual_add_f32(routed_dev, routed_dev, sh_tmp)` 做向量加合并，并显式满足 `out_dev != nullptr` 时 `*out_dev = routed_dev` 的指针返回契约。`SI_W5_MOE_OVERLAP_SHARED=0` 回退旧路径。
- **正确性**：复用主仓库既有 `gpu_fill_zero_f32`（core 零改动）；6 组交替 16-token 严格 ids/text 断言全过，48-token 4 组交替 ids/text 逐字一致。

## D-042 Mode A 常驻专家池掩码路由默认化与端到端 40+ TPS 闭环（perf/mode-a-device-pool）

- **目标与结论**：实现并默认启用用户拍板的「模式 A」（只在 HBM READY 常驻专家池内做设备侧掩码 top-8，GPU 永不等待专家 H2D，后台异步预取池持续置换），配合 host 边界串行消除与 gfx906 算子层优化。纯默认环境（不设任何 `SI_W5_MODE_A*` 环境变量）最终清理代码连续 6 个全新进程在单进程第 120–300 稳态 token 区间实测 **45.10 / 45.00 / 45.36 / 45.14 / 44.97 / 45.15 TPS**（平均 22.05–22.24 ms/token，p90 ≤ 22.67 ms），全部稳定超过 40 TPS 目标约 +12%。`SI_W5_MODE_A=0` 一键回退精确全专家路由（对照稳态斜率约 27.6–33.9 ms/token，即 29.5–36.2 TPS，`evictions=5832`）。
- **模式 A 池默认参数**：`SI_W5_MODE_A` 默认开启（`=0` 关闭）；`SI_W5_MODE_A_WARMUP` 默认 16（`qwen4_moe.cpp` 前 16 个 token 走原 W4 路径填充初始池），`ALPHA=0.08`、`BETA=4.0`、`LOADS=2`、`D2H_EVERY=1`。低抖动参数下平均常驻 READY 专家数 `ready≈99/102`，稳态淘汰显著低于旧默认参数（321 轮全程 `evictions=179`，`d2h_skips=0`）。严禁使用 `D2H_EVERY=4`（EMA 更新过慢导致池漂移并出现 `nponpon` 退化重复文本）。
- **消除的四处隐藏串行 / host 阻塞**：
  1. **预测概率 D2H 改 compute_stream 同流直传**：原路径把每层 1KB router 概率 D2H 排在拥挤的 `copy_stream`（搬专家权重的流）之后，且每层加 `computeMarker` + `eventWaitCopy` 跨流交接，导致 CPU `pool_step` 每 token 花 ~3.5 ms。现通过 `ICopyBackend::d2hAsyncOnStream`（非纯虚，默认回退 `d2hAsync`，mock 测试后端无需改）直接在 `be_->computeStream()` 上发起 D2H 到 16 槽固定页 ring（`hip_host_register`），利用 compute stream FIFO 天然排在 router kernel 之后，CPU 侧只做 `eventReady` 非阻塞收割。第 4 步淘汰保护不变（每次淘汰前 `computeMarker` + `eventWaitCopy` 保护在飞读槽）。实测 `pool_step` CPU 耗时降至 ~1.2–1.7 ms/token。
  2. **token 边界 D2H pinned slab**（`SI_W5_BOUNDARY_PIN`，默认开）：原 `downloadSync` 直接把 ~993KB `logits` 及 `res`、QSA stats/err 下载到 pageable `std::vector`，HIP 走内部 staging 导致 `hipMemcpyAsync` 单次在调用内阻塞平均 ~8.8 ms。现把全部 23 个 boundary 下载按 64B 对齐装进同一块 `posix_memalign(4096)` + `gpu_host_register` 的 pinned slab，在 `compute_stream` 上一次 `downloadSync` 等待后再 `memcpy` 拷回原地址（字节完全等价）。A/B 实测净赚 ~0.6 ms/token（22.64→22.05 ms）。析构按 `boundary_pin_owned` 安全 unregister/free。
  3. **移除每 token 强加的 2 次全流同步**：清理 `qwen4_forward.cpp` `dev_act` 分支残留的 `gpu_compute_sync` 计时包装与临时微基准插桩，保留唯一一次 token 边界 `downloadSync`。
  4. **设备侧掩码 top-8 不读回路由**：新增 `si_hip_gfx906_moe_pool_topk_f32`（`gfx906_moe_pool_topk.cpp`）与 engine 包装 `gpu_moe_pool_topk_f32`，router 概率直接留在显存，由 `moe_pool_topk_wave_kernel` 根据 device `slot_map` 把非 READY 槽位权重置 0 后在设备侧完成 top-8 选择与归一化，写回 `tokenExperts`/`tokenWeights` 供 `gpu_moe_grouped` 直接消费，整条 MoE 层路径无 router D2H / 无 host top-k / 无 slot_map host 拼接。
- **gfx906 kernel 层优化（默认开启，均有独立 A/B 或单测）**：
  - `qgemv_q8_fast_kernel<LPR,SUBS>`（`SI_Q8_FAST_GEMV` 默认开）：`kThreads=256` 双累加器（`acc0/acc1` 交替累加 `d*part`）打破 FMA 依赖链，纯 shape 分派 `cols<=512 → <8,8>`、`cols>=6144 → <64,4>`、`cols<=2560 → <64,8>`、其余 `<32,8>`（GDN 12288×2048 主投影实测 ~57 µs / ~470 GB/s）。
  - 单 wavefront 路由/pool top-k（`SI_FAST_TOPK` 默认开，`n_experts<=256` 启用，`<<<tokens,64>>>`）：lane 本地候选 + `pack_argmax_key`（`-INF`→0，否则 `(uint64(__float_as_uint(v))<<32)|(0xFFFFFFFFu-e)`）做 `__shfl_xor` `unsigned long long` max 归约（并列取小 expert id），本地冗余 `wsum/first_id` 实现零 `__syncthreads` 归一化，pool 不足 top-k 用 `first_id` 补 0 权重；20 组并列/边界用例单测与参考 EXACT MATCH；实测 pool topk ~7.8 µs（原 ~37 µs）、router topk ~9.5 µs（原 ~38 µs）。
  - `rmsnorm_wave_kernel` / `l2norm_wave_kernel`（`SI_FAST_NORM` 默认开）：单 wavefront `__shfl_xor` 求和 + `float4` 读写，严格前置检查 `n<=16384 && n%4==0` 及 `x/y/w` 16B 对齐和 `w_row_stride%4==0`（不满足自动回退原 `row_threads` 通用 kernel）。
  - `fp16_to_f32` 改用硬件 `__half2float`（`gfx906_quant_common.h`），加速所有量化 GEMV 的 scale 解码。
- **环境波动归因（诚实记录，非代码回归）**：工作站 MI50 的 `power_dpm_force_performance_level` 为 `auto` 且 `root:root` 只读，沙箱无 root 权限强制高性能档位；decode 期间 mclk 在 350↔1000 MHz 间漂移（均值 ~700–838 MHz），造成跨秒级窗口的 HBM 带宽波动；系统另有常驻 tModLoader 游戏服（~19% CPU 周期 tick）与 `fan-quiet.py`。早期跨进程 128→320 两点斜率容易把不同运行落在不同 mclk 窗口的差值放大成 39–57 TPS 假象；本 PR 统一采用**单进程内第 120–300 个 token 边界时间戳均值**作为稳态口径。
- **质量与正确性说明**：模式 A 只在当前 READY 槽中选 top-8，当预取未完全跟上时可能用常驻近邻专家替代极个别即时 top-8 专家，输出文本在少数连贯分支间变化（非逐 token 等价）。多 prompt（80 token）对照精确模式：巴黎首都、瑞利散射、3x+5=20 三个事实/数学 prompt 结论全部正确（Paris、Rayleigh scattering、x=5），文本连贯；个别词形有轻微拼写瑕疵（如 `evive`），已如实记录。需要精确路由时使用 `SI_W5_MODE_A=0`。 注：`SI_W5_MODE_A=0` 仅回退路由结构；如需同时回到旧 kernel 精确基线，需额外设置 `SI_FAST_TOPK=0 SI_FAST_NORM=0 SI_Q8_FAST_GEMV=0 SI_W5_MOE_OVERLAP_SHARED=0`（新 kernel 与旧 kernel 仅有 ULP 级浮点归约差）。
- **验证与工程**：
  - 官方 `engine/build_engine_core.sh` 全新目录构建通过并导出 `ExpertCache::stepModeAPool` / `modeAEnabled` 符号；backend 双库（`hip-gfx906` + `clevis-plugin`）重编并通过 `nm -C` 核验 kernel 符号在插件 `.so` 内。
  - `run_w4_tests.sh` 的 `W4_SRCS` 补入 `expert_mode_a.cpp`、`gpu_h2d_workers.cpp`，**W4 CPU 单测 7/7 PASS**（memory 静态库用官方 `SI_MEMORY_BUILD_LEGACY_STATIC=1` escape hatch 构建，未修改任何原有测试断言）。
  - 自测中抓出并修复两处并发/契约缺陷：① 原实验性 `has_loading_` 短路在新建 `Loading` 页时未置 true，导致 `pollCopies()`/`waitCopies()` 第二次加载起直接返回 true 跳过 H2D 等待（引发 `test_page_manager`、`test_vram_w4_integration` 失败），已彻底移除 `has_loading_` 并逐字恢复原 `pollCopies`/`waitCopies`；② `flushBlockTableAsync` 的 `if (!bt_dirty) return 0;` 违反双缓冲每次返回新事件、指针交替的既有契约，已移除该提前返回（实测去掉它对 Mode A 稳态 TPS 影响 <0.3 TPS），非 ring 路径同时清理 `bt_cur_dev` 避免陈旧指针。
  - 全部改动/新增源码文件均 ≤886 行（硬上限 900）；tile 分派只依赖运行时 `cols/rows` 阈值，无模型常量硬编码；kernel 均有 `=0` 回退开关。
- **首轮独立审核修复（NO-GO → 整改，对应 PR #39 review）**：
  - B1：`pr_wait_recorded` 移回 `gpu_hip.cpp`，`gpu_hip.o` 不再依赖 `gpu_h2d_workers.cpp` 符号；实测 `run_w1_tests.sh`、`run_w2_tests.sh` 构建与全量测试全绿。
  - B2：`ModeAState` `d2h_pin` 的 `posix_memalign`/`hostRegister` 长度向上取整到 4096B 整页（`raw_bytes` 上取整，ring 槽偏移仍按 `prob_bytes`），消除非 256 倍数专家数下跨页共享导致 `Memobj map does not have ptr` teardown 崩溃的隐患。
  - N1–N6：`expert_slot_map.cpp` 落入 legacy 双缓冲分支前重置 `sm_cur_idx=-1`；移除已知输出异常且存在 `copy_fence_ev` 重录竞态的 opt-in `SI_H2D_NONBLOCK_BATCH` 分支（保留默认 `batch.cv` 仅提交屏障）；worker H2D 失败（`pr_state=3`）时 `pr_wait_recorded` 返回 false 并让 `gpu_event_wait_compute/wait_copy/sync` fail-closed 返回 false；`acquire_event_handle`/`gpu_event_release` 对齐 W7-01 基线事件池契约（仅 `event_query==1` 且无 `stream_waited` 才入池复用，热路径零 `eventSync`，`run_w7_sync_pipeline.sh` 全绿）；Mode A 不再累加 legacy `prefetch_loads`（漏斗口径不再被污染，自有搬运计数经 `mode_a_h2d_loads` 导出）；`stepModeAPool` 分段计时仅在 `SI_PERF_BREAKDOWN` 开启时读时钟，修正 `perf_moe_shared_ms` 统计区间含 shared 专家启动。
- 详细数据与复现命令见 `docs/reports/MODE_A_RESIDENT_POOL_40TPS_20261230.md`。

- **MoE routed expert GEMV V2（2026-12-30，`perf/moe-expert-gemv`，纯算子级优化）**：针对模型 `ffn_gate/up_exps`（Q4_K/Q5_K 混排）与 `ffn_down_exps`（Q5_K/Q6_K 混排），在 `gfx906_moe_grouped.cpp::launch_row_pair` 前接 `gfx906_moe_grouped_fast.h` 快速分派（`SI_MOE_FAST_GEMV=0` 可回退基线，非 256 对齐 shape / 非覆盖类型 / LDS>48KiB 自动回退）。
  - 恒等式因式分解 $\sum(d\cdot sc\cdot q - d_{\min}\cdot m)x = d\cdot sc\sum qx - d_{\min}\cdot m\sum x$ + LDS 暂存输入与 16 元素块和 `sh_xsum`（Q6_K 不需要块和，模板参数跳过）；gate/up 共享 `sh_x` 读取、4 行/warp（16 lane/行）联合计算；Q6_K `ql/qh` 改 4 次 `uint4` 向量读（替代 32 次 2B 读）；scales 用 3 个 `uint32_t` 读入按 `get_scale_min_k4` 同式取 scale/min。
  - 微基准（H=2048/F=512/top-8）4 种混合类型组合加速 **1.195–1.266×**；整模型 Mode A 默认配置 3 组×3 轮交错稳态 `[120,320)` 均值 **45.12 → 47.23 TPS**（+4.7%，22.16 → 21.18 ms/token），`SI_MOE_FAST_GEMV=0` 回到 **44.92 TPS**；9 组 greedy 生成 **340/340 token ID 与基线完全一致**。详见 `docs/reports/MOE_GROUPED_GEMV_V2_20261230.md`。

- **Q6_K down GEMV Pair-Factorized 算子专项（2026-12-30，`perf/q6k-down-gemv`，纯算子级等价变换）**：针对 PR #40 后仍只做 `uint4` 加载未做因式分解的 Q6_K down 分支，利用 `d*sc*(q6-32)*x = d*sc*q6*x - 32*d*sc*x` 去偏置并复用 LDS `sh_xsum`；按 `half*8+c` 与 `scA/scB=scA+4` 将 lane 固定映射到 8 个 16 元素组（8 lanes/行，每 warp 8 行），一次 16B `ql` 读的低/高 nibble 同时服务 A 组与偏移 `+64` 的 B 组（两组共享同 `ql` 字节与同 `qh` 位段，移位差 4），配 SWAR 打包解包消除内层逐元素 `-32` 与运行时移位。新增独立开关 `SI_MOE_Q6K_PAIR`（默认开，`=0` 回退 `moe_down_v2_kernel<3,4>`），分派只依赖 `KindDown==3`、256 对齐与 48KiB LDS 预算，不写死模型常量。
  - ABI 微基准（相对已含 PR #40 的主仓库 `8b4f7ee`）：Q4_K/Q6_K 73.83→60.35 µs（再快 1.223×），Q5_K/Q6_K 91.55→78.38 µs（再快 1.168×）；`SI_MOE_Q6K_PAIR=0` 与基线同速同结果。
  - 整模型 3×3 交错稳态 `[120,320)` 均值 **46.55 → 48.07 TPS**（+1.52 TPS / +3.27%，21.482→20.803 ms），同二进制 `k0` 均值 46.78 TPS；9 组 340 个 greedy token ID 完全一致。详见 `docs/reports/Q6K_PAIR_GEMV_20261230.md`。

- **内置时间轴观测平台（2026-12-30，`feat/timeline-tracing`，默认关闭、按需开启）**：针对外部探针干扰前向（`hipEventRecord` 包围单次 launch 造成 ~8–12 µs/个时长地板、`LD_PRELOAD` 统计口径互相污染、外部 `gdb` 高频 attach 超时）与“看不到 CPU/GPU 各流及后台线程并行/包含关系”的问题，内建低开销时间轴采集器。
  - 架构遵循三层插件边界：engine core `engine/timeline_trace.cpp` 是唯一 tracer 单例（C ABI `si_timeline_*`），backend 插件以 `-Wl,--wrap=hipLaunchKernel/hipMemcpyAsync/hipMemsetAsync` 本地链接期拦截（backend 不反向链接 engine core；wrapper 隐藏符号不污染其他 `.so`），model 插件通过 `timeline_trace_c.h` C ABI 上报前向嵌套 span，engine 插件暴露 `timeline_trace` RPC。`backend` 只提供三个 hook 回调槽（`si_hip_gfx906_trace_set_hooks`），关闭时 wrapper 仅做一次 relaxed/acquire 原子读即转调 `__real_*`；tracer 单例另设 `armed_flag` 无锁快速路径，默认关闭态 `si_timeline_token_tick` 连互斥锁都不触碰。
  - 统一时间轴与零热路径分配：CPU span 使用 `steady_clock`；GPU span 由预分配 `hipEvent` 缓存池（默认 4096 对）在目标 stream 上记录首尾 event（采集中途零 `hipEventCreate`、零堆分配、零 `hipEventSynchronize`），用 capture 起止锚点事件对 host 时刻做线性仿射映射到 CPU 时间轴，并附 CPU 发射时刻 → GPU 起止的 flow（`s`/`f`）箭头。停止时仅排空已记录事件，绝不丢弃半完成 span（`inflight` 计数保护）。容量上限（默认 CPU span 100 万、GPU span 2.4 万、flow 32 万）与溢出丢弃计数写入 `otherData` 防止静默丢数据。
  - 内核名解析直接从 backend `.so` ELF `.symtab` 读取 `__device_stub__`（`STT_FUNC`）与 kernel 占位数据对象（`STT_OBJECT`、`_Z` 开头 mangled 名）符号地址做精确匹配，无需外部 prof 工具（本机 ROCm 未装 rocprof）。
  - 观测开关三种方式（默认全关）：① 环境变量自动窗口 `SI_TIMELINE_TRACE=<out.json>`、`SI_TIMELINE_START_POS`（缺省 0）、`SI_TIMELINE_TOKENS`（缺省 10）、`SI_TIMELINE_GPU_KERNELS`/`SI_TIMELINE_GPU_COPIES`；② 运行中 engine RPC `timeline_trace`（`enable`/`start`/`stop`/`path`/`tokens`/`gpu_kernels`/`gpu_copies`）；③ C ABI `si_timeline_start/arm/stop`。关闭态不产文件、不改流行为（不插任何额外 GPU event）。
  - 查看与导出：输出标准 Chrome Trace JSON（`pid=1 CPU Threads`、`pid=2 GPU Streams`，`ph=X` 嵌套完整事件、`ph=s/f` 跨轨道 flow 箭头、`ph=M` 轨道名），可直接导入 Perfetto（ui.perfetto.dev）或 `chrome://tracing`；仓库自带纯离线单文件 `tools/timeline_viewer.html`（拖拽 JSON 或内嵌 trace 直接打开，支持平行轨道并列显示、嵌套层次行、悬停/选中 span 高亮其关联 flow 箭头、tooltip 展示开始/结束/持续/父层/线程或流/参数），并提供 `tools/pack_timeline_viewer.py` 一键把 trace 内嵌成双击即开的 HTML。设计与数据口径见 `docs/design/12_TIMELINE_TRACING_OBSERVABILITY.md`。

- **时间轴平台首轮独立审核整改（PR #42，`fa86f16` NO-GO → 修复）**：修复 GPU span 回调与 `stop`/再次 `start` 并发的生命周期缺陷（`inflight` 覆盖完整 `begin→end` 引用对并在自增后 `seq_cst` 二次确认 `enabled`；去掉回调内 `ctrl_mu` 懒 anchor 锁消除锁序环；槽位 `done` 原子状态机 `0→2` release/acquire 发布字段，`stop` 只输出 `done==2` 且时间戳有效的 span 并单列 `gpu_skipped`；`stop` 先关 backend `mode=0` 再关 `enabled`）；`dropped_cpu/gpu` 去掉重复加 `used-max` 的翻倍计数；CPU `tls.stack` 改严格 LIFO 1:1 push/pop 跨 gen 自丢弃；RPC `timeline_trace` 返回真实 `rc/ok` 并支持 `\"`/`\\` 转义与输出 `path` 转义；`arm` 触发改为 `pos>=start_pos`。单测新增精确溢出（642 闭合 span 预算 256 → 精确 `dropped_cpu=386`）、`endNow` 幂等、跨代 LIFO 保序和 `-rdynamic` mock HIP/钩子多线程风暴并发 `start/stop` 压测（在 plain `-Werror`、ASan+UBSan、TSan `halt_on_error=1` 多轮下全部零报告通过）。
