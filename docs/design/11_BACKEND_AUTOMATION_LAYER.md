# 11 · Backend 自动化层：声明式算子组装与无阻塞脚本执行

- 状态：实现稿 v1（2026-12-29）
- 基线：`shallow-infra main@584f8ae`（PR #10/#11 已合并）
- 关联：`03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md`、`08_ENGINE_MODEL_BACKEND_PLUGIN_LAYOUT.md`、`10_BACKEND_DRIVER_AND_MODEL_SLOTS.md`

## 1. 目标与边界

本层解决“model 结构经 engine 到达 backend 后，如何自动生成并执行连续计算流”：

1. **model 插件**只给出声明式描述：`ModelMountPlan::tensors`（命名 tensor 的
   region/offset/bytes/quant/layer）与 `ModelMountPlan::operations`（按依赖顺序排列的
   op 列表，`op` 为 backend 约定的算子键，`inputs/outputs` 引用 tensor 名，`attrs` 为
   形状/量化/flag）。模型插件不持有 device pointer，也不调用 kernel。
2. **engine** 继续持有唯一 `ModelSlotView`（slot generation、非专家参数 region、专家
   slot arena/generation table、可选 workspace）。`ModelSlotManager::normalizePlan`
   校验 tensor/op 名称唯一性及 op 引用闭合，并把 tensors/operations 纳入 plan hash。
3. **backend 插件** 实现算子：注册 `BackendOpRegistry`（op key → `prepare/launch/destroy`），
   并通过 `AutomatedBackendSlotPlugin` 在 mount 时自动生成 opaque continuous script。
   prepare 阶段一次性解析固定 device pointer、校验 tensor 字节数/对齐/尺寸并创建
   backend 私有绑定；launch 阶段只接收 `BackendRunRequest`（stream、session、token、
   position、expected_generation）并按 op 顺序异步 enqueue。
4. **热路径约束**：`runToken()` 不分配显存、不做 host/device 同步、不逐 op 解析名称、
   不重建表。脚本绑定 slot generation；`expected_generation != 0` 时拒绝 stale 调用，
   失败即停并计数。错误/回滚路径：prepare 中途失败按逆序销毁已绑定 op；destroyScript
   逆序释放绑定，不泄漏。
5. **本层不做的**：不创建 VramManager/MemoryInstance、不分配显存、不实现预测预取/驱逐
   策略、不替代 NexusDB authority；HIP Graph/command-list 优化保留为后续可选项
   （实测 MI50/gfx906 ROCm 6.3.3 的 graph 核心能力可用，但 `hipGraphExecUpdate` 不支持，
   动态表应走设备侧双缓冲，graph 仅作为 launch 开销优化）。

## 2. 接口与数据流

```text
model plugin: resolveMountPlan()
  -> ModelMountPlan { non_expert, expert_layers, state_layouts,
                       tensors[ModelTensorDesc], operations[ModelOpDesc] }
engine: ModelSlotManager normalizePlan() / authority reserve + prefill
  -> ModelSlotView { slot_id, generation, regions, expert layers, workspace }
backend: Mi50BackendSlotPlugin (AutomatedBackendSlotPlugin)
  generateScript(view, plan):
      resolve tensors -> non_expert:<name> | expert:<layer> | workspace
      for op: registry.find(op.op) -> prepare(ctx) -> static binding
  runToken(script, BackendRunRequest):
      for bound op: launch(ctx) -> raw gfx906 C ABI on run.stream (async)
```

`ModelTensorDesc::region` 解析规则：

| region | 解析 |
|---|---|
| `workspace` | `view.workspace + offset`；要求 `view.workspace_bytes` 覆盖 |
| `non_expert:<name>` | 按名称匹配 `NonExpertParamRegion`；要求 `resident && device_ptr` 且 bounds 合法 |
| `expert:<layer>` | 按 layer 匹配 `ExpertLayerRuntime`；地址为 `slot_arena + offset`，上限 `reserved_slots * segment_bytes` |

State 页当前尚未在 `ModelSlotView` 暴露 device base pointer，因此 automation v1 不接受
state tensor；待状态分页 API 暴露设备页表/句柄后扩展。

## 3. MI50/backend 算子覆盖（v1）

`plugins/shallow-infra-backend-mi50/cpp/gfx906_automation*.cpp` 把现有 raw gfx906 C ABI
包装为 backend op；所有 op 只使用 `stream` 异步提交，无同步/分配。prepare 阶段按 raw
gfx906 kernel 的真实主机侧契约做严格校验（fail-closed）：QSA `page_stride_elems` 拒绝
`0 < stride < page_tokens*kv_dim` 的页重叠/OOB；norm 校验权重字节数、`eps>0` 与 padding
stride；`gdn.gated_rmsnorm` 要求 `norm_w` 输入并校验 shared/row stride 布局；`ple.gate`
只要求共享 value `[hidden]`；`moe.topk` 要求 `renorm_floor>0`；`moe.grouped`/`gemm`
校验量化 kind、行字节几何、block 对齐与 slot stride；`gdn.conv1d_silu`/`ple.conv_residual`
校验 `hist_len`；中间字节数乘法溢出检查后再 `mulBytes`，避免 32-bit 包装：

| 分组 | op key | 对应 raw kernel |
|---|---|---|
| 向量 | `vec.add` / `vec.rmsnorm` / `vec.argmax` / `vec.swiglu` / `vec.fill_zero` / `vec.rope_partial` | `gfx906_vec_abi.h` |
| 矩阵 | `gemm` | `si_hip_gfx906_qgemv/qgemm/fgemm_on_stream` |
| MoE | `moe.softmax` / `moe.topk` / `moe.router_softmax_topk` / `moe.grouped` / `moe.shared_gate` / `moe.shared_scale_add` / `moe.weighted_combine` | `gfx906_moe_ops_abi.h`、`gfx906_moe_grouped_abi.h` |
| HC | `hc.prepare` / `hc.mix` / `hc.combine` | `gfx906_hc_abi.h` |
| GDN | `gdn.gate` / `gdn.conv1d_silu` / `gdn.delta` / `gdn.gated_rmsnorm` | `gfx906_gdn_abi.h` |
| PLE | `ple.gate` / `ple.conv_residual` | `gfx906_ple_abi.h` |
| QSA | `qsa.qk_preprocess` / `qsa.kv_append` / `qsa.attn` | `gfx906_qsa_attention_abi.h` |
| QSA indexer | `qsa.idx_append_pool` / `qsa.idx_prepare_q` / `qsa.idx_select` / `qsa.idx_stats_zero` / `qsa.idx_dense_cells` | `gfx906_qsa_indexer_abi.h` |

`moe.router_softmax_topk` 封装单 launch 的 softmax+top-k+renorm（input `logits`，outputs
`probs, topk_ids, topk_weights`，attrs `tokens/n_experts/top_k/renorm_floor(默认1e-6)/renorm(默认1)`），
数值与 `moe.softmax` 后接 `moe.topk` 等价；`moe.topk` 的顶层选择改为 block 并行归约
（每 token 一个 `w3::kBlockThreads` block，按值降序、同值取较小 expert id，renorm/floor
顺序不变），engine `gpu_moe_router_f32` 已改用融合入口（每层少一次 launch）。`moe.shared_gate` / `moe.shared_scale_add` / `moe.weighted_combine` 已在本层封装，prepare
校验 tokens/hidden/top_k 维度、乘法溢出、`initialize` 仅 0/1 以及各张量最小字节数；
`moe.shared_scale_add` / `moe.weighted_combine` 还要求输入 `out` 与输出指向同一 device
buffer（in-place alias），否则 fail-closed。`gfx906_moe_ops_kernels.cpp` 的 weighted
combine kernel 已改为按 `hidden` 跨步循环，支持任意 hidden（不再受 256 列截断）。
至此 `gfx906_moe_ops_abi.h` 的 5 个入口（softmax/topk/shared_gate/shared_scale_add/
weighted_combine）全部封装。

`qsa.idx_append_pool` / `qsa.idx_prepare_q` / `qsa.idx_select` / `qsa.idx_stats_zero` /
`qsa.idx_dense_cells` 已封装 `gfx906_qsa_indexer_abi.h` 的全部 5 个入口，张量约定：
- append_pool：inputs `raw_new, raw_cache, pools[, norm_w]`（raw_cache/pools 原地写），outputs 0；
- prepare_q：inputs `q_in[, norm_w]`，outputs `q_out`（允许 q_out 与 q_in alias）；
- select：inputs `q, pools[, stats_dev[, err_code_dev]]`，outputs `scores_out, sel_pools_out,
  pools_count_out, cells_out, cells_count_out`；
- stats_zero：inputs `stats_dev`，outputs 0；
- dense_cells：inputs `[stats_dev]`，outputs `cells_out, cells_count_out`。
  可变/原地缓冲（`raw_cache`、`pools`、`stats_dev`、`err_code_dev`）沿用与
  `qsa.qk_preprocess`/`qsa.kv_append` 相同的 in-place input 约定；`qsa.idx_select` 采用
  位置参数，若需传 `err_code_dev` 必须同时提供 `stats_dev` 占位（第 3 个输入为
  `stats_dev`、第 4 个为 `err_code_dev`）。
prepare 校验维度、rope 合法性、`pos0+M`/`M*n_heads` 不溢出 int、`cap_cells/cap_pools/
n_pool_stride/pools_stride/cells_stride` 容量、append_pool 动态 shared memory 上限以及
全部字节数（含溢出检查），与 raw ABI 的 CAP/ARG 规则一致；
launch 仅异步提交到 `BackendRunRequest.stream`。后端 raw ABI 中没有独立 MTP 专用 kernel：
MTP 由既有 `gemm`、QSA attention/indexer、`moe.*` 等自动化 op 组合覆盖。

MI50 插件导出：

```c
void *si_mi50_backend_slot_plugin_create(void);   // opaque Mi50BackendSlotPlugin*
void  si_mi50_backend_slot_plugin_destroy(void *);
```

返回对象同时实现 `IBackendSlotPlugin` 与 `IBackendSlotExecutor`（C++ 调用方包含
`gfx906_automation.hpp` 后先转回 `Mi50BackendSlotPlugin*`，再分别转接口）；factory 内部捕获
异常，不跨 C 边界抛出。插件构建门禁用 `nm -D` 断言两个符号导出及无 memory 实现嵌入。

## 4. 验收与测试

- `bash engine/tests/run_model_slot_tests.sh`（plain + ASan/UBSan）新增：
  - `test_backend_automation`：tensor 解析（non_expert/workspace/expert bounds）、op 顺序
    分发、stream 透传、generation guard、prepare 失败逆序回滚、launch 失败中断、destroy
    逆序清理、`ModelSlotManager` mount/unmount 集成（自动从 plan ops 生成脚本）。
  - `test_gfx906_automation`：CPU-only fake raw kernels 验证 MI50 适配器脚本组装/启动
    （fixture 覆盖 23 个代表 op，含 `qsa.qk_preprocess`/`qsa.kv_append`/`qsa.attn`、
    5 个 QSA indexer op、`moe.softmax`/`moe.topk`/`moe.router_softmax_topk`、`moe.grouped`
    量化几何、`moe.shared_gate`/`moe.shared_scale_add`/`moe.weighted_combine`、
    `gdn.gated_rmsnorm` 3 输入与 `ple.gate` 共享 value）、
    属性校验错误 fail-closed（page_stride 越界、renorm_floor<=0、shared op 缺维度/
    输出过小/initialize 非 0/1/非 aliased out、QSA indexer cap/stride/rope/too-small、
    norm 缺权重、量化 stride 不匹配、rmsnorm eps=0、router 缺 top_k/top_k>n_experts/
    renorm_floor<=0/too-small tensor 等负向断言）、kernel 返回错误传播、
    C ABI factory 创建/执行/销毁；真实 GPU `engine/tests/test_gpu_moe.cpp` 增加 hidden=520
    的 weighted_combine 与 shared 回归用例；QSA indexer 另测可选输入省略路径与指针透传。
- `bash plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh`：hipcc 全量编译插件，
  `nm -D` 校验 driver contract 与 slot plugin factory 导出、无 memory 符号嵌入。
- 真实 GPU E2E（Qwen4 model 插件 emit tensors/ops → engine ModelSlotManager 挂载 → MI50
  backend runToken）尚未在本 PR 接线；属于下一阶段 engine/model 集成项。

## 5. 后续接线

1. Qwen4 model 插件在 `resolveMountPlan` 中输出真实 `tensors`/`operations`（当前 Qwen4
   插件仍自行加载与执行模型，尚未实现 `resolveMountPlan`/`bindMountedSlot`）；
2. engine 为 `ModelSlotView` 提供 engine-owned workspace，并在 `EngineRuntime`/engine plugin
   启动路径调用 `ModelSlotManager::mount()`；运行期从 `ModelSlot` 取出 script 调用
   `IBackendSlotExecutor::runToken()`；
3. predictor/copy stream 双缓冲与 token 边界 event/fence 接线到 `BackendRunRequest` 的
   active generation 语义；`runToken` 仍不等待 copy，由 token 边界统一会合；
4. 可选 HIP Graph 捕获：仅对固定 compute 子图，动态表走固定 device pointer 间接访问；
   失败或不支持时退回本层的直接异步 command-list。
