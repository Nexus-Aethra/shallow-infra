# Stage 3 内核融合盘点 + gfx906 微基准计划 + MTP 去 sync 改动方案（C 线首版）

- 分支/工作树：`gpu/mtp-gpu` @ `/home/wpp/si-wt/mtp-gpu`，基线 HEAD `c664f45`（阶段 2 C1/C2 已转 D 复审，**未 push、未 merge**）
- 日期：2026-12-28；作者：C 线 SubAgent
- 上游依据：
  - 设计稿 `…/o_000qvVYtl73/STAGE3_TRUE_ASYNC_GPU_FUSION_DESIGN_20261228.md`（真异步闭环 + 融合审计 + 验收指标）
  - D 线门计划 `/home/wpp/si-wt/gpu-audit/docs/reports/STAGE3_PERF_GATE_PLAN.md`（`shallow-infra-async/v1` 埋点、ASYNC_DEFAULTS 23 门、GO/NO-GO、卫生口径）
  - B 线契约 `/home/wpp/si-wt/w4-expert/docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md`（A2 异步 demand、`flushSlotMapAsyncFenced`、P3b `planLayerDevice` 草案）
- 方法：**只读审计**（源码 + D 线静态扫描器只读运行 + 复用 W1–W5/P1 既有实测），本提交**只新增本文档**，不改任何源码。
- 行号口径：除特别注明外均为 `c664f45` 工作树行号；A/B 落码后复审以 `grep -n` 复核。
- 硬约束：不 push、不 merge main、不改主仓与其他 worktree；GPU 命令一律 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；不启 llama-server；测后 VRAM 回 **90,603,520 B** 量级、无 KFD/残留、`:8080` 空闲。

---

## 0. 一页结论（TL;DR）

1. **kernel / wrapper 层本身基本是异步设备算子**。W1–W3 交付的 helper（`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_*.cpp`）与 `engine/gpu_*.cpp` 包装层只收 device pointer、在 compute/copy 流上 launch，W3 报告明确"包装层内部没有 H2D/D2H、`hipStreamSynchronize` 或 host 同步"。**"假异步"主要不是 kernel 慢，而是编排层的宿主栅栏与逐层读回**：trunk `qwen4_*.cpp` 的 50 个逐层 ASYNC-003 边界、专家缓存 3 个 P0 阻塞点、以及 MTP 私有适配器里的 host-staging/逐段 sync。
2. **routed grouped MoE 已经在单个 kernel 内融合**：`moe_grouped_fused_kernel`（`gfx906_moe_grouped.cpp:28`，`__launch_bounds__(kThreads)`，wave64，`warp_id=tid>>6 / lane=tid&63`）对每个 `(token,k)` assignment 一次 launch 内完成 gate/up 两个量化 GEMV → SiLU →（LDS 或 global scratch）→ down GEMV → 加权 `atomicAdd` 到 `out`（`:72-92`），`gpu_moe_grouped` 仅在同 compute 流先 `memset(out)` 再 launch（`gpu_hip.cpp:530-539`）。**融合增量不在"把 gate/up/down 拼起来"（已拼），而在 router 三 kernel + D2H、slot_map/assignment 的 host 规划与栅栏、shared expert 的 6 次 launch、以及激活链在 HBM 的驻留与小向量算子合并。**
3. **MTP 草稿链是"混合链"**：只有 QSA（indexer+attention）与 routed MoE 走 C 私有的 `MtpGpuState` GPU 适配；embedding/rmsnorm、`eh_proj×hc(=4)`、3 次 HC `mix/combine`、`moe_route_w3` router、shared expert、`lm_head` 仍调用 **A 独占的 trunk host 链方法**（`qwen4_mtp_gpu.cpp:357-401`）。因此 MTP 去 sync 的上限受 A 的 DeviceActivation（P2）约束；**C 可独立先做的是私有 QSA/MoE 段的设备驻留、事件链替代 host sync、以及 MTP 阶段级 sync 归因埋点**，不需要等 A/B。
4. **MTP 私有段存在明确的高性价比去 sync 点**：
   - `GpuChainRunner::matvec`（`gpu_runner.cpp:44-78`）**每次调用都 `gpu_alloc`×2 + `gpu_h2d_sync` + `gpu_d2h_sync` + `gpu_free`**；一个 draft step 共 **11 次 `chain->matvec`**（eh_proj 4 + QSA 6 + lm_head 1，见 §3.2），仅这一项就约 **22 次 host_sync + 22 次 alloc/free/step**，且 Q/K/V/indexer/wo 的激活在 host↔device 间往返。
   - `qwen4_mtp_gpu_moe.cpp:34,37` 对 map/assignment 上传事件用**宿主** `gpu_event_sync`，可按 W4 契约 §6 改为 compute 流 `gpu_event_wait_compute`（与 QSA 文件 `qwen4_mtp_gpu_qsa.cpp:21` 已有的 `bt_event` 写法一致），是零接口依赖、可立即落地的首个提交。
   - 但要诚实：`flushSlotMapAsync` 内部双缓冲旧事件未 ready 时仍会 `eventSync`（`expert_slot_pool.cpp:406-408`），该内部栅栏要等 B 的 `flushSlotMapAsyncFenced`（契约 §3）；`planLayer` demand Loading 排空（`expert_cache.cpp:144`）与 `issueExpertLoad`（`expert_slot_pool.cpp:311`）要等 B 的 A2 异步 demand。**C 改调用方不能消除 B/A 文件内部的阻塞，只能不再新增宿主等待并在接口落地后切换。**
5. **性能纪律（W7-01 教训，D 门 §6.5 同引）**：perf-act 参考实现曾把 `host_syncs` 降约 65%（42,589→约 16,558）而 wall 538.5→552.3 ms/token 基本不变。本线所有改动必须同时报 **host 阻塞等待时间、copy/compute overlap、H2D bytes、wall/TPS、ids/text 对拍**；sync 计数下降只是必要证据，不是提速结论。MTP 口径与普通 decode 异步门**分开报告**，不得用 MTP draft 计数冒充 `decode_tokens=15` 的普通 decode 门。
6. **gfx906 微架构事实**：Vega20 / gfx906，`warpSize=64`（helper 三处强校验，`gfx906_hip.cpp:103`、`gfx906_kernels.cpp:145`、`gfx906_executor.cpp:153`），64 KiB LDS/CU（现有 kernel 自限 32 KiB 预算 `kLdsBudgetBytes`，`gfx906_moe_grouped.cpp:25`），**无矩阵核心（MFMA 是 gfx908/CDNA1 起），不得规划 MFMA/tensor-core 收益**；优化空间在 wave64 占用、LDS tile/bank、合并访存、量化反量化摊销、packed f16 向量 FMA、launch 数与 atomic 竞争。

---

## 1. 范围、方法、所有权与口径

### 1.1 本次盘点覆盖（对应父任务 1）

- 逐项核对现有 kernel：W1 device GEMM/GEMV/grouped MoE、W2 QSA indexer+attention、W3 GDN/向量/HC/router/PLE、W4 专家缓存/分页/会话基础设施、W5 引擎集成，以及 helper gfx906 插件全部 `gfx906_*.cpp`。
- 标注：**缺失 / 走 host fallback / 小算子逐次 launch / 每层 host download / 已设备异步**。
- 给出 router+topk+slotmap/assign、grouped MoE gate/up/SwiGLU/down/combine、QSA/GDN/HC/PLE 激活链常驻 HBM、可合并低阈值小向量算子、gfx906 wave64/LDS/packed-math 的优化清单与微基准计划（方法/预期收益/风险）。

### 1.2 只读证据与可复现命令

```bash
# D 线静态异步扫描器（只读；产物写 /tmp，不入库；扫描 engine/，排除 tests/build）
python3 /home/wpp/si-wt/gpu-audit/engine/tests/perf/check_async_blocking.py \
  --repo /home/wpp/si-wt/mtp-gpu \
  --json-out /tmp/mtp_async_static.json --md-out /tmp/mtp_async_static.md
# 结果（HEAD c664f45, git_dirty=false）：verdict=BLOCKED，active=63 = P0×3 / P1×52 / P2×8
# 与 D 门计划 §2.1 的 a7c2 冻结基线同数（C 分支未改 trunk 链文件，符合预期）。
```

复用的既有实测/报告（**不重复造**）：

- `docs/reports/GFX906_P1_KERNEL_MICROBENCH_20261227.json`（MI50 实测，见 §6.1）
- `docs/reports/W1_DEVICE_GEMM_20261227.md`、`W2_QSA_GPU_20261227.md`、`W3_GDN_VEC_GPU_20261227.md`、`W4_SESSION_EXPERT_INFRA_20261227.md`、`W5_ENGINE_INTEGRATION_20261227.md`
- `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`（rank9+ 替补 vs skip+renorm 质量对照，llama.cpp 侧实验，作为 miss 兜底质量背景，非本引擎实测）
- 阶段 2 证据：`build/w8_mtp_suite2.log`（SUITE_RC=0，14 场景）、`build/w8_w5_suite.log`（W5_RC=0）、`build/w8_match.log`（同口径 9055.9ms vs gpu_d1 11525.65ms）、`build/w8_sweep.log`/`perf_sweep.csv`、`build/mtp-gpu-tests/`。

### 1.3 所有权边界（避免与 A/B/D 冲突）

| 范围 | 文件/对象 | C 线动作 |
|---|---|---|
| **A 独占（只读，不改）** | `engine/qwen4_moe.cpp`、`gpu_runner.cpp/.hpp`、`gpu_hip.cpp`、`qwen4_{qsa,gdn,hc,ple,forward,impl}.cpp`、`qwen4_gpu_runtime.cpp`、`vram_plan_builder.cpp`、`gpu_matmul_ops.cpp`、`gpu_qsa_*.cpp`、`gpu_gdn.cpp`、`gpu_ple.cpp`、`gpu_vec.cpp`、`gpu_moe_ops.cpp` 等 trunk/gpu 包装链 | 只读审计；融合原型放**独立新文件/脚本**，由 A 集成；需要改共享 kernel 先写提案 |
| **B 红线（只读，等接口）** | `expert_cache.{hpp,cpp}`、`expert_slot_pool.cpp`、`predictor_bridge.{hpp,cpp}`、`qwen4_expert_cache.cpp`、`engine_runtime.cpp`（仅 statsJson 块归 B）、`tests/` | 按 W4 契约调用；不修改；M3/M4 待 A2/fenced-flush/deviceplan 落定 |
| **D 线（只读）** | `/home/wpp/si-wt/gpu-audit/engine/tests/perf/*`、门计划、静态扫描器 | 只读运行/引用；MTP 侧埋点走 C 自有 `mtp_gpu` stats 子对象，不代改 D harness |
| **C 自有（可改）** | `engine/qwen4_mtp_gpu*.cpp/.hpp`（含 `qwen4_mtp_gpu_moe.cpp`、`qwen4_mtp_gpu_qsa.cpp`、`qwen4_mtp_gpu.cpp`、`qwen4_mtp_gpu_internal.hpp`）、`engine/qwen4_mtp.cpp`（MTP CPU 编排，谨慎）、`engine/tests/run_mtp_gpu_tests.sh`、`engine/tests/check_mtp_gpu_alignment.py`、C 新增独立 bench/原型文件与本报告 | 去 sync 首提交与设备链原型落在这里 |
| 共享 helper kernel | `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_*.cpp` | 默认不改；融合原型先在 C 独立新 `.cpp`/测试 harness 验证，再提提案由 A/插件 owner 集成 |

> 注：`qwen4_mtp_gpu_moe.cpp` / `qwen4_mtp_gpu_qsa.cpp` 是 **MTP 私有适配器**（文件名含 `mtp`，非 A 独占的 `qwen4_moe.cpp` / `qwen4_qsa.cpp`），属 C 自有；但它们**调用**的 trunk/共享方法（`e.hc_mix`、`e.moe_route_w3`、`e.run_w3_shared_expert`、`ec->*`、`page_mgr->*`、`chain->matvec`）归属 A/B/共享，C 只改调用方式，不改被调实现。

### 1.4 口径分离

- **普通 decode 门（D 异步门）**：`decode_tokens=15`，覆盖 trunk 40 层；目标阻塞类 host_sync ≤1/token、稳态 demand wait=0、eviction drained=0、ids/text 一致。C 不替 A/B 改 trunk，只提供 MTP 侧证据。
- **MTP draft 口径（C 专项）**：每个 draft step（D=1..4，含 shadow A/B 评估步）的私有适配器边界，**单列 `mtp_gpu` stats**，不并入普通 decode 的 `host_syncs_decode`，避免 D 门用错分母（D 门 §2 已警告禁止用全口径上界冒充 decode 实测）。
- 性能同口径对比沿用阶段 2：非 MTP `[gen-full]` 中位 **9055.9ms**（prefill 2940.1 + decode 6113.6），gpu_d1 **11525.65ms（+27.3%）**，gpu_d2/d3/d4 sweep 中位 12892.0/13669.5/13465.8ms。

---

## 2. 现有 kernel / 算子覆盖盘点

### 2.1 helper 插件 `si_hip_gfx906_*` ABI 覆盖（`cpp/gfx906_*.cpp`，约 4850 行）

| 模块 | 导出符号（摘） | 形态 / 现状 |
|---|---|---|
| 设备/内存/流/事件 | `device_meminfo`、`mem_alloc/h2d/d2h/d2d/memset/host_alloc/host_free`、`stream_create/destroy/sync/wait_event`、`event_create/destroy/query/record/sync/wait`、`device_sync`、`memory_backend` | 双流（compute/copy）+ 事件原语齐全；`gfx906_memory.cpp` 是唯一 `hipMemGetInfo` 点（W1 口径） |
| 量化/浮点 GEMV/GEMM | `qgemv_on_stream`（Q8_0/Q4_K/Q5_K/Q6_K）、`qgemm_on_stream`、`fgemm_on_stream`、`gemv_grouped_q8_0_f32`、`grouped_q8_0_on_stream` | device ptr + stream，异步；P1 实测带宽见 §6.1 |
| **routed grouped MoE** | `moe_grouped_on_stream`（引擎 `gpu_moe_grouped` 封装）、`gemv_grouped_q8_0_f32` | **单 fused kernel**：gate/up/SwiGLU/down/atomic-combine，wave64+LDS，见 §2.3 |
| MoE 小算子 | `moe_softmax_f32`、`moe_topk_renorm_f32`、`moe_shared_gate_f32`、`moe_shared_scale_add_f32`、`moe_weighted_combine_f32` | 各自独立 `__global__`（`gfx906_moe_ops_kernels.cpp:9/32/72/83/93`），decode n=1 时 launch 开销占比高 |
| 向量/归一化 | `vec_add_f32`、`vec_argmax_f32`、`vec_fill_zero_f32`、`vec_gated_rmsnorm_f32`、`vec_l2norm_inplace_f32`、`vec_rmsnorm_f32`、`vec_rope_partial_f32`、`vec_swiglu_f32`、`rmsnorm_f32`、`swiglu_f32` | 小 kernel 齐备；融合度低（多为单点 op），是 F7 合并候选 |
| GDN | `gdn_conv1d_silu_f32`、`gdn_gated_rmsnorm_f32`、`gdn_gate_f32`、`gdn_delta_f32`、`gdn_step_f32` | 设备侧，W3 报告称 wrapper 无 sync；P1 `gdn_step` 0.00997ms/iter、425 GB/s |
| HC | `hc_prepare_f32`、`hc_mix_f32`、`hc_combine_f32` | 设备 kernel 有；阻塞在 `qwen4_hc.cpp` 调用层的 H2D/compute/D2H（D 扫描 9 处） |
| PLE | `ple_gate_f32`、`ple_conv_residual_f32` | 设备 kernel 有；阻塞在 `qwen4_ple.cpp` 调用层（5 处） |
| QSA indexer | `qsa_idx_prepare_q`、`qsa_idx_append_pool`、`qsa_idx_select`、`qsa_idx_dense_cells`、`qsa_idx_stats_zero` | 514 行 `gfx906_qsa_indexer.cpp`；含 select/topk 设备逻辑 |
| QSA attention | `qsa_attn_qk_preprocess`、`qsa_attn_kv_append`、`qsa_attn_f32` | 321 行；W2 实测 sparse 616.60µs / dense 576.45µs per kernel（16 wave/block 后较初版 2.1ms 约 3.5×） |
| executor 编排/自检 | `executor_create/destroy/selftest_json/microbench_json`、`upload_{slot,slot_map,assignments,x}_async`、`record_event/compute_wait_event/host_wait_event`、`launch_grouped_on_map`、`read_y`、`elapsed_ms` | 自带 prefetch/compute 双 phase overlap 自检（`gfx906_executor.cpp:616-745`，`prefetch_overlapped_compute` 字段），可作为 MB-6 模板 |

### 2.2 engine wrapper 层要点

- `engine/gpu.hpp` 是**冻结契约**：所有 compute op 仅收 device pointer、compute stream、"NEVER synchronizes"；异步拷贝/事件/双忙等原语齐全（`gpu_h2d_async/gpu_d2h_async/gpu_event_wait_compute/gpu_event_wait_copy/gpu_compute_marker`，`gpu.hpp:67-83`）。**能力不缺，缺的是编排层使用**。
- `gpu_hip.cpp` 中 `host_syncs` 在 5 处自增：`gpu_compute_sync:188`、`gpu_copy_sync:194`、同步 `h2d/d2h/d2d` 包装 `:295/:305/:315`、`gpu_event_sync:408`（`note_host_sync` 定义 `:88`）。**每次同步拷贝也计一次 host_sync**，所以 `chain->matvec` 的 H2D+D2H 各计 1。更关键：`gpu_h2d_sync/gpu_d2h_sync/gpu_d2d_sync` 在拷贝前都先 `si_hip_gfx906_stream_sync(h->compute_stream)` **宿主排空 compute 流**（`:296/:306/:316`），拷贝本身走默认流（`nullptr`），阻塞程度高于 copy-stream 上的异步拷贝。
- `gpu_moe_ops.cpp`：
  - `gpu_moe_router_f32`（`:30-46`）= `gpu_matmul`（router GEMV）+ `moe_softmax` + `moe_topk_renorm` **3 次 launch**，未融合；
  - `gpu_moe_shared_expert_f32`（`:76-103`）= gate matmul + up matmul + SwiGLU + down matmul + shared_gate + scale_add **6 次 launch**（共享专家，与 routed grouped 是两条路径）；
  - `gpu_moe_weighted_combine_f32` 是独立 combine kernel（routed grouped 内部已做 atomic combine，此符号主要供 shared/其它路径）。
- `gpu_hip.cpp:460-541 gpu_moe_grouped`：参数/量化 stride 严格校验；`ff*4 ≤ 32KiB` 走 kernel 内 LDS（本模型 `ff=512 → 2048B`，必走 LDS），否则分配 `moe_scratch` global；先 `memset(out)` 再 launch，**无 host sync**。
- **`GpuChainRunner::matvec`（`gpu_runner.cpp:44-78`）是 MTP 链最大的隐性同步源**：每次调用临时 `gpu_alloc(x_bytes)`+`gpu_alloc(y_bytes)`，`gpu_h2d_sync` 上传 host x，`gpu_matmul`，`gpu_d2h_sync` 下载 y，再 `gpu_free`×2（`gpu_runner.cpp:49-72`）。它不做设备驻留、不缓存 staging、不异步。该文件属 A 独占，C **不改**；MTP 侧用 C 自有设备链 helper 绕开（§7 M1）。
- 其余 `gpu_qsa_attention.cpp`（63 行）、`gpu_qsa_indexer.cpp`（164 行）、`gpu_gdn.cpp`（221）、`gpu_ple.cpp`（85）、`gpu_vec.cpp`（125）、`gpu_matmul_ops.cpp`（74）均为薄 ABI 透传，未见 CPU fallback 字符串；**host fallback 主要发生在 `qwen4_*.cpp` 调用层（D 扫描的 downloadSync）与 CPU 镜像路径，而非 wrapper 内**。

### 2.3 调用链覆盖矩阵（trunk 普通 decode 每层 vs MTP draft `blk.<n_layer>` 单步）

真实配置（动态读取，禁止硬编码）：`n_layers=40`（MTP 块 `mtp_il=cfg.n_layer=40`）、hidden 2048、n_heads16/n_kv_heads2/head_dim256、indexer 4×128/top_k2048、compress_ratio4、page_tokens16、`n_experts=256/top_k=8/expert_ff=512`、Q4_K gate/up + Q5_K down、HC count4/lr256、MTP eh_proj_streams4。

| 阶段 | trunk 普通 decode（A 独占，D 边界行号） | MTP draft 单步（C 适配器 + 复用 trunk 方法） | 归属 | 阶段 3 动作 |
|---|---|---|---|---|
| embedding + RMSNorm | host/设备混合（`qwen4_forward.cpp`，A） | host dequant + `rmsnorm`（`qwen4_mtp_gpu.cpp:357-364`，CPU） | A/C 调用 | 常驻化随 A；C 记录 |
| eh_proj（HC×4 流投影） | —（MTP 独有） | **4× `chain->matvec` host-staging**（`:369-378`） | C 调用/A runner | M1 设备化（C 新 helper） |
| HC mix/combine（attn/ffn/head 共 3 组） | `qwen4_hc.cpp` 9 处边界（h2d×4/compute×2/d2h×3） | 调 `e.hc_mix/hc_combine`（`:381,384,386,391,396`），同样命中 trunk 边界 | **A** | P2 DeviceActivation；C 仅归因 |
| QSA indexer+attention | `qwen4_qsa.cpp` 12 处（h2d×6/compute×1/d2h×5） | **私有 `qsa_gpu()`**：设备 indexer/attn，但 QKV/idx/wo 走 host matvec+往返，且末尾 compute_sync+err/attn D2H（`qwen4_mtp_gpu_qsa.cpp`） | C 私有段 / A trunk | M1/M2 设备链去往返 |
| GDN（线性注意力层） | `qwen4_gdn.cpp` 10 处（h2d×6/compute×1/d2h×3） | MTP 块为 QSA 结构，**不调 GDN**（draft 层无 GDN） | A | 不适用 MTP；trunk 归 A |
| router + topk | `qwen4_moe.cpp:35-38` router_d2h×3；`:136` probs D2H 预测器 | `e.moe_route_w3()`（`qwen4_mtp_gpu.cpp:388`）走 trunk W3，**host 拿到 ids/weights** 后传入私有 `moe_gpu(route)` | A（router）/C（消费） | F1 设备 router；M4 接设备 ids |
| routed MoE（专家） | `qwen4_moe.cpp:20-179` 14 处（map/assign eventSync `:153/:156`、activation H2D `:165`、compute `:175`、out D2H `:179` 等）；EC 3 P0 | **私有 EC（layer=40）+ `moe_gpu()`**：plan/assign/flush/2×eventSync/waitForCompute/H2D/grouped/computeSync/D2H/endStep（`qwen4_mtp_gpu_moe.cpp:28-66`） | C 适配器 / B EC / A 集成 | M0/M3/M4；F2/F3/F9 |
| shared expert | `qwen4_moe.cpp:64-65` 等 shared_expert_boundary×2 | `e.run_w3_shared_expert()`（`qwen4_mtp_gpu.cpp:390`）走 trunk 6-launch 路径 | **A** | F4 融合；C 出原型 |
| PLE | `qwen4_ple.cpp` 5 处（h2d×2/compute×1/d2h×2） | MTP draft 不调 PLE（私有草稿块无 PLE 激活链） | A | 不适用 MTP |
| lm_head + 采样 | 采样边界允许 ≤1 sync/token（D 门允许类） | 1× `chain->matvec`（`:399-401`）→ host logits 返回 `run()`，由 dispatcher argmax | C 调用/采样边界 | 保留最终一次 D2H（logits 边界） |
| 分页 KV / block table | `page_manager`（W4） | 私有 `PageManager pm`，`appendTokens + waitCopies` + `flushBlockTableAsync`（`qsa:16-23`）；block table 已用 `event_wait_compute`（好范例） | 共享 PM（只读） | M2 评估去 `waitCopies`（需 PM 暴露 copy event，提案） |

> 关键结构事实：MTP 私有 `MtpGpuCopyBackend`（`qwen4_mtp_gpu_internal.hpp:27-75`）把 `h2dAsync/d2hAsync/event*/stream*` **全部委托给 runtime 的同一个 `ICopyBackend`**，即 MTP 私有 EC/PM 与 trunk 共用同一 compute/copy 流与全局事件表（`GpuHandle::events`）；**私有仅在 EC slot 池/PM 页池与 scratch 分配，不另起流或事件副本**。这满足 D 门 §6.5"不得另起私有事件/lease 副本"的方向；W8-03 teardown 双流排空 + 事件释放、W8-04 `events_live` 统计已覆盖。

---

## 3. 宿主阻塞、逐次 launch 与读回清单（file:line，c664f45）

### 3.1 D 静态扫描基线（只读运行，63 项；与 a7c2 同数）

- **P0×3（宿主阻塞，D 门 #1 必须清零或书面 allowlist）**
  1. `engine/expert_slot_pool.cpp:311` `issueExpertLoad(demand=true)`：demand 分支对 3 个权重矩阵 `eventSync`（`:311`）+ `broker_.poll()`（`:315`）。
  2. `engine/expert_cache.cpp:116` `evictSlot` lambda：compute marker 后 `eventSync(compute_fence)` + 两次 `broker_.poll()`（`:116,:126,:128,:129`），同槽重载宿主排空。
  3. `engine/expert_cache.cpp:144` `planLayer` demand-pin Loading 命中分支：逐层 `eventSync` + `broker_.poll()`（`:144,:148`）。
- **P1×52**：ASYNC-003 逐层同步边界 50 个——`qwen4_moe.cpp` 14、`qwen4_qsa.cpp` 12、`qwen4_gdn.cpp` 10、`qwen4_hc.cpp` 9、`qwen4_ple.cpp` 5；ASYNC-004×2：`qwen4_expert_cache.cpp:18` `make_unique<TopKArgmaxPredictor>`、`qwen4_moe.cpp:136` 热路径 `submitHostProbs`。
- **P2×8**：ASYNC-005 `qwen4_moe.cpp:147` 逐层 `cache->poll(il)`；ASYNC-007×7 `expert_slot_pool.cpp:96,332,338,373,407,468,475`（broker.poll/eventSync/容量增长路径，需逐点确认热路径；其中 `:373` 是 `waitForCompute` fail-closed 宿主兜底，属安全网，不应简单删除）。
- 完整明细见 `/tmp/mtp_async_static.json`（不入库，可按 §1.2 复跑）。

**覆盖缺口（C 补充）**：D 扫描器规则针对 trunk `qwen4_*.cpp`/`expert_*` 命名与边界模式，对 `engine/qwen4_mtp_gpu*.cpp` **0 命中**。这不代表 MTP 无阻塞——MTP 私有链的同步主要表现为 `chain->matvec`（在 `gpu_runner.cpp`，扫描器未把"host-staging 包装"识别为 boundary）、`gpu_event_sync/gpu_compute_sync/gpu_d2h_sync` 直接调用与 `page_mgr->waitCopies()`。C 在 §3.2 手工补齐，并建议 D 后续为 `mtp_gpu_*` 与 `GpuChainRunner::matvec` 增规则（C 可提供 C-local 只读审计脚本，**不擅改 D worktree**）。

### 3.2 MTP 私有 draft step 阻塞链（按执行顺序；`qwen4_mtp_gpu.cpp::run` 320-414）

> 计数分两类：**静态可点**（C 自有代码显式 sync + `matvec` 内部 sync）与 **W8 审核实测**（gpu_d2 相对 cpu_d2 每 28 个 GPU MTP step 多 1,688 次 `host_syncs` ≈ **60.3/step**，含 trunk GPU 方法 HC/router/shared 的边界与 EC/PM 内部同步；见 W8 审核报告与阶段 2 证据）。两者口径不同，不互相替代。

| # | 位置（c664f45） | 动作 | 宿主阻塞/读回 | 归属 |
|---|---|---|---|---|
| 1 | `qwen4_mtp_gpu.cpp:357-364` | token embedding dequant + 2× rmsnorm | CPU 计算（非 GPU sync，但占 host 时间） | C/CPU |
| 2 | `:369-378` | `eh_proj` ×`cfg.hc`(=4) 次 `chain->matvec` | 每次 alloc×2 + **h2d_sync+d2h_sync** + free ⇒ **8 sync/step + 8 alloc/free** | C 调用/A runner |
| 3 | `:381` | `e.hc_mix(...mtp_attn)` | trunk `qwen4_hc.cpp` H2D/compute/D2H 边界（D 9 处之一） | A |
| 4a | `qwen4_mtp_gpu_qsa.cpp:15-19` | `cowTouchPage/appendTokens` + `pm->waitCopies()` | **host drain copy 流**（`page_manager.cpp:659`；共享 PM） | 共享 PM |
| 4b | `qsa:20-24` | `flushBlockTableAsync` + `gpu_event_wait_compute(bt_event)` | **已非阻塞**（compute 流等 copy 事件）——M2 的范本 | C |
| 4c | `qsa:43-55` | Q/K/V 3× `chain->matvec`（host `qpacked/kcur/vcur`） | **6 sync + 6 alloc/free**；结果再 H2D | C/A runner |
| 4d | `qsa:57-60` | Q/K/V 3× `gpu_h2d_sync`（`qd.q/k/v`） | 3 次同步 H2D，每次先排空 compute 流（`gpu_hip.cpp:295-297`） | C |
| 4e | `qsa:65-76` | idx_k/idx_q 2× `chain->matvec`（`:69-72`）+ 2× `gpu_h2d_sync`（`:74-76`） | matvec 4 sync + 2 alloc/free；另有 2 次同步 H2D | C/A runner |
| 4f | `qsa:78-160` | idx stats_zero/forward、qk_preprocess、kv_append | 异步 launch（设备指针），无 host sync | C/helper |
| 4g | `qsa:184-195` | attention launch 后 `gpu_compute_sync` + `err` D2H sync + `attn_out` D2H sync | **1 compute sync + 2 D2H sync/step**；err 每步读回 | C |
| 4h | `qsa:197-201` | `wo` `chain->matvec`（host `attn`→host `out`） | **2 sync + 2 alloc/free**；attn 刚 D2H 又被 H2D 回去 | C/A runner |
| 5 | `qwen4_mtp_gpu.cpp:384` | `e.hc_combine(res_hc,block,inject)` | trunk HC host 边界（消费 host `block`） | A |
| 6 | `:386-387` | `e.hc_mix(...mtp_ffn)` | trunk HC 边界 | A |
| 7 | `:388` | `e.moe_route_w3(mtp.layer)` | trunk router：GEMV+softmax+topk + **ids/probs/weights D2H×3**（`qwen4_moe.cpp:35-38`）+ 预测器 probs D2H（`:136`，ASYNC-004） | A/B 预测器 |
| 8a | `qwen4_mtp_gpu_moe.cpp:28` | `ec->planLayer(mtp_il,current,nullptr)` | host 规划；demand Loading 命中时内部 `eventSync+poll`（P0 `expert_cache.cpp:144`） | B |
| 8b | `moe:30-31` | `setAssignmentsHost` | host assignment 上传；容量增长路径可能 sync（`expert_slot_pool.cpp:468/475`，P2） | B |
| 8c | `moe:33-35` | `flushSlotMapAsync` + **`gpu_event_sync(map_event)`** | 调用方 host 等 map 上传（**C 可改 wait_compute**）；函数内部双缓冲旧 event 未 ready 还会 sync（`expert_slot_pool.cpp:406-408`，待 B fenced-flush） | C 调用/B 实现 |
| 8d | `moe:36-38` | `assignmentEvent` + **`gpu_event_sync(assign_event)`** | 同上（**C 可改 wait_compute**） | C/B |
| 8e | `moe:49` | `ec->waitForCompute(mtp_il)` | 正常路径仅 `eventWaitCompute`（非阻塞）；失败 fail-closed 才 host sync（`expert_slot_pool.cpp:365-380`，安全网保留） | B |
| 8f | `moe:51-53` | `gpu_h2d_sync(moe_x, e.cur_)` | 激活同步 H2D（`e.cur_` 每步来自 host） | C |
| 8g | `moe:55-60` | `buildMoeArgs` + `gpu_moe_grouped` | 异步 launch（内部 memset + fused kernel） | C/helper |
| 8h | `moe:61-65` | `gpu_compute_sync` + `gpu_d2h_sync(moe_out)` | **1 compute sync + 1 D2H sync/step**；out 回 host | C |
| 8i | `moe:66` | `ec->endStep()` | 当前同步收尾（事件 release/poll/activate 记账）；B A2 后内部批量 `drainDemandLoads` | B |
| 9 | `qwen4_mtp_gpu.cpp:390` | `e.run_w3_shared_expert(layer,routed)` | trunk shared expert 6-launch + host 边界（`qwen4_moe.cpp:64-65` 等） | A |
| 10 | `:391,396` | HC combine + head `hc_mix` | trunk HC 边界 | A |
| 11 | `:397-401` | `lm_head` `chain->matvec` → host `logits` | **2 sync + 2 alloc/free**；logits 是 MTP 采样/argmax 的合法 host 边界（对应 D 门允许的 logits_sample ≤1/token，但当前与大量中间读回混在一起） | C |

**C 自有代码静态小计（成功路径，按 `note_host_sync` 口径，可由 MB-7 运行时差分复核）**：

- 11 次 `chain->matvec`（eh_proj 4 + QSA 6 + lm_head 1）×（1 次 `gpu_h2d_sync` + 1 次 `gpu_d2h_sync`）= **22**；
- QSA 非 matvec 显式：`gpu_h2d_sync`×5（q/k/v/ik/iq）+ `gpu_compute_sync`×1（`:187`）+ `gpu_d2h_sync`×2（err/attn，`:190,:194`）= **8**；
- MoE 非 matvec 显式：`gpu_event_sync`×2（map/assign，`:34,:37`）+ `gpu_h2d_sync`×1（`:52`）+ `gpu_compute_sync`×1（`:61`）+ `gpu_d2h_sync`×1（`:64`）= **5**；

合计 **35 次 host_sync 计数/step**（其中 h2d/d2h_sync 还会先宿主排空 compute 流）。此外还有：`pm->waitCopies()`（`page_manager.cpp:659-666`，对每个 `Loading` 物理页 `eventSync(pp.event)` 再 `pollCopies()`）、EC `planLayer/flushSlotMapAsync/setAssignmentsHost/endStep` 内部同步（P0/P2 点）、以及 trunk `hc_mix/hc_combine`×3、`moe_route_w3`、`run_w3_shared_expert` 的边界。W8 审核实测 gpu_d2 相对 cpu_d2 每 28 个 GPU MTP step 多 1,688 次 `host_syncs` ≈ **60.3/step**，是包含上述 EC/PM/trunk 内部同步的 GPU 路径全量差分，与 35 的 C 自有静态口径不矛盾（分母/范围不同）。**M2 目标是把 C 自有段降到"仅最终 logits/block 边界 1 次 D2H"，其余全部流事件依赖；trunk 段随 A DeviceActivation 消除。**

### 3.3 小算子逐次 launch 与每层读回

- **decode `n_tokens=1` 时 launch 延迟主导**：router 的 softmax/topk、shared expert 的 gate/scale_add、combine、`vec_*` 等都是小 grid kernel；一次 draft step 内仅 MTP 私有段就有 indexer/select/qk_preprocess/kv_append/attention + grouped + 5 个 H2D + 多段小 kernel 的 launch 链，host 串行 enqueue 也会形成空隙（即使无 host sync，launch 开销仍在）。
- **每层 host download（trunk，D 表 50 处）**：router probs/ids/weights 每层 D2H（`qwen4_moe.cpp:35-38,136`），HC/GDN/QSA/PLE 激活每层 H2D/D2H（`qwen4_hc/gdn/qsa/ple.cpp`），MoE activation H2D 与 output D2H（`qwen4_moe.cpp:165,179`）。这是"无法真异步"的根因③（设计稿 §1）。
- **MTP 私有段额外读回**：Q/K/V/indexer 投影结果先 D2H 到 host vector 再 H2D 回设备（`qsa:49-60,69-76`），attention `attn_out` D2H 后 wo 又 H2D（`qsa:194-201`），MoE `moe_out` D2H 后交给 host shared expert（`moe:64`→`qwen4_mtp_gpu.cpp:390`）。

---

## 4. 融合机会清单（映射设计稿 §2 与 D 门 §6.5）

> 优先级综合"对 host 阻塞链的拆除贡献 / C 可独立度 / 数值风险"。**归属**：C=可在 C 自有文件或独立新文件先做原型；A=trunk/kernel 集成；B=专家/规划/预测器；E=配置动态化（本阶段不依赖）。

| ID | 机会 | 现状（证据） | 目标形态 | 归属 | 预期收益（待 MB 实测，不预填 TPS） | 主要风险 |
|---|---|---|---|---|---|---|
| F1 | **router+topk+renorm 融合/设备驻留** | 3 次 launch（`gpu_moe_ops.cpp:40-45`）+ ids/probs/weights D2H×3（`qwen4_moe.cpp:35-38`） | router GEMV 后单 kernel 融合 softmax+topk+renorm，ids/weights 留 device，D2D 直写 assignment；小 ids D2H ring 仅在 P3a 过渡 | A/E 集成，**C 出独立原型+MB-2** | 减少 2 launch/层 + 3 次 D2H/层；为设备规划铺路 | topk 边界/renorm floor 数值一致；动态 `n_experts/top_k` |
| F2 | **slot_map/assignment 设备化 + 代际 fence** | host `planLayer` + `setAssignmentsHost`；map/assign 事件 host sync（MTP `moe:34/37`；trunk `qwen4_moe.cpp:153/156`）；双缓冲已存在 | 按 W4 契约 §0/§3：`setAssignmentsDevice` D2D + `flushSlotMapAsyncFenced(marker)` 用 copy 流 `eventWaitCopy` 替代 host sync；P3b `planLayerDevice` | B 接口 + A 集成；**C MTP 先按契约调用** | 去 map/assign 宿主等待；双缓冲无 host drain | 代际 fence 错误会读到被覆盖 map；fail-closed 不能丢 |
| F3 | **grouped MoE 调度/归约优化（kernel 已融合）** | 单 fused kernel（`gfx906_moe_grouped.cpp:28`），grid=`n_assign`，down 后跨 block `atomicAdd(out)`（`:92`） | ① 量化 atomic 竞争占比（MB-3）；② 若竞争显著，评估 per-assignment 部分和 + 小归约，或同 block 聚合；③ 配合 B 异步 demand 做"命中专家先算、miss 重排"（ProMoE，combine 可交换） | A/helper 内核；B 调度 | 降低 decode 小 batch atomic 尾延迟；miss 不阻塞命中专家 | 归约顺序变化影响浮点求和（需容差对拍）；重排影响数值累加顺序 |
| F4 | **shared expert 融合** | 6 次 launch（`gpu_moe_ops.cpp:89-102`）+ host 边界（`qwen4_moe.cpp:64-65`） | gate/up/SwiGLU/down + gate/scale_add 合并为 1–2 个 kernel，激活驻留 HBM | A 独占 `qwen4_moe.cpp`；**C 独立原型+MB-5** | 6→1~2 launch/层，去 shared 边界往返 | 与 routed 路径数值/布局差异；ff=512 LDS 预算 |
| F5 | **QSA 激活链常驻 HBM（MTP 私有段可先做）** | QKV/idx/wo host 往返 + 逐段 sync/D2H（§3.2 4c-4h） | Q/K/V/idx 投影直写 `qd.*` 设备缓冲；wo 设备化；仅最终 block 一次 D2H（HC 仍 host 的过渡边界）；err 异步位 | **C（M1/M2）**；trunk 归 A P2 | 每 draft step 去约 20+ sync 与多次 H2D/D2H 往返、11 次 alloc/free | 缓冲生命周期/容量；`e.cur_` 上传时机；错误码 fail-closed |
| F6 | **HC/GDN/PLE 激活链常驻（trunk）** | wrapper 已异步，阻塞在 `qwen4_hc/gdn/ple.cpp` 调用层 24 处 | DeviceActivation：激活设备驻留，token 边界统一回收 | **A（P2）** | 消除 24 个逐层边界（D 门大头） | 文件行数软 600/硬 900；动态配置；数值对拍 |
| F7 | **低阈值小向量算子合并** | softmax/topk/gate/scale_add/combine/rmsnorm/rope/swiglu/argmax/fill 各自 launch（§2.1） | 按 MB-1/MB-5 的 launch 开销排序合并：rmsnorm+rope+qk-norm、gate+scale_add、weighted_combine+topk、fill+memset 等 | C 原型新文件，A/插件集成 | decode n=1 launch 间隙下降；减少 host enqueue 数 | 融合后寄存器/LDS 占用与 occupancy；精度 |
| F8 | **probs/ids/weights 异步 D2H ring** | 每层 D2H（`qwen4_moe.cpp:35-38,136`） | copy 流 ring + token 边界 fence 后 host 消费（W4 契约 §4.2 阶段 3a）；预测器 probs 同 ring | B（预测器/ring）+ A | 层内 host sync=0（MoE 部分） | ring 代际/覆盖；只影响预取不影响正确性 |
| F9 | **demand/evict 全异步** | 3 个 P0（§3.1） | A2 `h2dAsync`+compute `eventWaitCompute`+`drainDemandLoads` 批量收尾；eviction EVICTING/代际延迟回收（契约 §2/§5） | **B**；C MTP M3 适配 | 稳态 demand_miss_wait≈0、eviction host_drained=0 | 事件/租约生命周期、events_live 斜率、fail-closed |
| F10 | **真 MLP 预测器（21.04M int8≈21MB CPU sidecar）** | TopKArgmax 上一 token probs top-K；W9 yield 472/2016=0.2341 | 逐层 MLP（ARCHITECTURE.md）或先上可验证更强模型；token 边界 ring 喂入；目标 miss≈10/token | **B**；C 不实现，仅在 MTP 草稿层记录"demand-only 无 predictor" | 降低 demand miss 与阻塞（预测只影响预取） | 预测质量/CPU 开销；不得影响正确性 |
| F11 | **gfx906 微架构优化** | 见 §5 | wave64 占用/LDS/bank/合并访存/反量化摊销/packed f16/launch 精简 | C 微基准 + 提案，A/插件集成 | 见 §5 逐项，待 MB 量化 | 精度、occupancy、维护性 |
| F12 | **MTP 与 trunk 事件/内核复用，避免私有副本** | MTP 私有 EC（layer40）+ 共享流/事件后端（§2.3） | 复用 B 异步 demand/evict 与 A 设备 plan；MTP 不保留私有 sync 栅栏；统计并入 `mtp_gpu` | C 适配 + A/B 接口 | 单一事件生命周期，D 门可对账 | 私有层 slot 池与 trunk 40 层隔离不能破坏（W8-02 会话/reset 门） |

---

## 5. gfx906 wave64 / LDS / packed-math 优化清单（含可行性与风险）

硬件约束（只读探测/既有报告）：gfx906 Vega20，`warpSize=64`（helper 强校验），每 CU 64 KiB LDS（kernel 自限 32 KiB 安全预算，`gfx906_moe_grouped.cpp:25`），**无矩阵核心**；MI50 16GB HBM2，实测空闲 VRAM 底噪 90,603,520 B。ROCm 6.3.3（`source /home/wpp/shallow-infra-p0/env.sh`）。

| 项 | 现状/证据 | 优化做法 | 预期收益（待 MB 实测） | 风险/约束 |
|---|---|---|---|---|
| U1 wave64 占用与 block 形状 | W2 attention 改 16 wave/block 后 2.1ms→616.6µs（约 3.5×，W2 §1/§7）；grouped kernel 用 `kThreads` + `nwarps` 按 `r=warp_id; r<ff; r+=nwarps` 步进（`gfx906_moe_grouped.cpp:72,87`） | 对 grouped/topk/elementwise 做 block 尺寸 sweep（4/8/16 wave），以 occupancy + 寄存器数选点；用 `hipOccupancyMaxActiveBlocksPerMultiprocessor` 辅助 | 小 kernel 吞吐/延迟改善；decode 单 token 尤其敏感 | 寄存器溢出到 scratch 反降速；必须逐 kernel 对拍 |
| U2 LDS tile 与 bank conflict | grouped `hbuf[ff]` 仅 2048B（ff=512 f32）走 LDS（`:68-69,154-160`）；32 banks×4B | 评估多 assignment 合并 tile、`h` 向量分块与 bank swizzle；KV/attention 已有 LDS 分块可复用 | 减少 global scratch 往返与 bank 冲突 | LDS 占用升高降低 occupancy；`ff` 动态不能写死 |
| U3 合并访存/向量化 | 量化 GEMV 按行读权重；`gfx906_kernels.cpp:222-226` 有打包字节解量化 | 权重行/激活用 `uint4/float4` 合并加载，wave64 连续访问；检查 grouped 每 warp 步进的 coalescing | 提升有效带宽（P1 显示 Q4_K GEMV 仅 123 GB/s，远低于 HBM 峰值，存在空间） | 量化块边界/对齐；Q4_K/Q5_K 布局复杂，需逐类型对拍 |
| U4 量化反量化摊销 | Q4_K/Q5_K block 反量化在 GEMV 内；P1 Q4_K 123 vs Q8_0 90 GB/s（低 bit 有效带宽更高但含反量化） | 评估反量化到 f16 的常驻/缓存布局（占 HBM，计入 14GiB 峰门）、或优化块内解量化与 fma 交织 | 降反量化指令开销、提有效带宽 | 额外显存；与 Q8 精度/容量权衡；不擅自改权重格式 |
| U5 packed f16 向量 FMA | 现多为 f32 标量累加（`expf`/`atomicAdd float`） | 非敏感 elementwise（gate/scale_add/部分 norm 中间态）试点 `v_pk_fma_f16`（`__half2`）；**不假设原生 bf16**（gfx906 bf16 支持有限，需编译探测） | 翻倍向量 FMA 吞吐、降寄存器 | 精度损失；量化权重仍 f32 累加基线；必须过 cos/max_abs/argmax |
| U6 launch 数精简 | 小 op 多（§3.3/F7） | 融合 softmax+topk、rmsnorm+rope、gate+scale_add、combine+归一化；减少 host enqueue 与事件数 | decode launch 间隙下降、事件数下降 | 融合 kernel 寄存器/LDS 压力；用 MB-1 量化 launch 下限再决定 |
| U7 atomic combine 竞争 | grouped 跨 block `atomicAdd(out_t+r, d*w)`（`:92`），n_assign=top_k=8 | MB-3 量化原子占比；必要时 per-assignment 部分和 + 归约，或按 token 聚合 block | 降 decode 小 batch 原子串行 | 浮点归约顺序变化；需容差与 ids 对拍 |
| U8 双流 overlap / 双缓冲 | copy/compute 双流与 slot_map 双缓冲已存在；executor selftest 有 prefetch overlap phase（`gfx906_executor.cpp:616-745`） | MTP 私有 EC 接 B 异步 demand 后复用；预取 lead 到 layer/token 之前（vLLM offload v2 思路），非到层才发 | H2D 与 compute overlap，降 demand wait | 显存/租约/事件生命周期；不得覆盖在读槽（代际 fence） |
| U9 编译/代码对象 | ROCm 6.3.3、`build_hip_gfx906.sh` glob 编译 | 确认 `-O3 -march=gfx906`、`-ffast-math` 仅在可接受精度的 kernel 试用；记录 code object/寄存器/ spill（`-Rpass-analysis`/`llvm-objdump`） | 潜在指令级优化 | fast-math 数值风险；全局 flag 改动属共享构建，先提案 |
| U10 容量/驻留账 | 物理 VRAM 峰门 ≤14GiB（before 实测 11.346GiB）；底噪 90,603,520B | 任何新常驻（设备激活链、21MB predictor、D2H ring、部分和缓冲）进 vram 预算与 1Hz 探针；MTP 私有 EC 128MiB 预算（W8-05）不扩张 | 防 OOM/越限 | 与 A/B 缓冲叠加，需 D 容量门联测 |

> 明确不做：MFMA/矩阵核心收益（硬件不支持）、磁盘/NVMe tier（设计稿列为后续，先 host pinned + 异步 copy）、多请求 runahead/batching（Bevy 方向，不在本门 v1）。

---

## 6. 微基准计划（C 独立新文件/脚本，持锁串行，可复现）

### 6.1 复用的既有实测（不重复跑，先引用；需要时在锁内复跑校准）

`GFX906_P1_KERNEL_MICROBENCH_20261227.json`（device `AMD Radeon Pro VII`=MI50，`compiled_for=gfx906`，`passed=true`）：

| kernel | 规模 | 实测 | 带宽/误差 |
|---|---|---|---|
| rmsnorm_f32 | 4×2048 | 6.548 µs/iter | max_abs 1.19e-7 |
| swiglu_f32 | n=4096 | 2.398 µs | 1.19e-7 |
| gemv_q8_0_f32 | 2048² | 0.04958 ms | 90.2 GB/s（weights+x+y 口径） |
| gemv_q4_K_f32 | 2048² | 0.01926 ms | 123.4 GB/s；max_rel 2.33e-4 |
| gemv_q5_K_f32 | 2048² | 0.02149 ms | 134.9 GB/s |
| gemv_q6_K_f32 | 2048² | 0.02713 ms | 127.4 GB/s |
| grouped_gemv_q8_0_f32 | tokens4/topk8/rows512/cols2048/slots16 | 0.13218 ms | 269.7 GB/s（assigned_slot_weights 口径） |
| gdn_step_f32 | v32/k16/state128 | 0.00997 ms | 425.4 GB/s；state max_abs 7.45e-9 |

既有 harness：`engine/tests/test_gemm_ops.cpp`（`bench` 模式 `run_bench()` 在 `:365`，m=1 与 m=16/32 2048²）、`engine/tests/test_moe_grouped.cpp`（`bench`，`:247` 调 `gpu_moe_grouped`）、helper `si_hip_gfx906_microbench_json` 与 `si_hip_gfx906_executor_selftest_json`（含 prefetch/compute overlap phase）。`run_w1_tests.sh:126-131` 已串起两个 bench。**C 新增 bench 优先复用这些二进制/ABI，缺的阶段拆分才写独立新文件。**

### 6.2 新增微基准项（建议目录 `engine/tests/mtp_gpu/bench/`，纯新增；或 helper 侧 `microbench/`，二选一在 M0 提交说明）

> 所有 GPU bench 经 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；先只读探测锁与 VRAM，拿不到锁排队不杀进程；不启 llama-server；每项前后做 KFD/进程/`:8080`/VRAM 卫生复核。临时脚本放 `/tmp`，**可复现的 bench 源码与 JSON 摘要入库**（`docs/reports/microbench_runs/` 或随 C 测试目录），大日志放 `build/`（gitignored）。

| ID | 基准对象 | 方法（warmup/iters/计时/正确性） | 预期产出/收益 | 风险 |
|---|---|---|---|---|
| **MB-0 环境基线** | 锁、VRAM、时钟、ROCm、KFD、`:8080` | `rocm-smi --showmeminfo vram`（基线 90,603,520B±噪声）、`/sys/class/kfd/kfd/proc`、`ss -ltnp :8080`、`rocm-smi --showclocks`；记录 GPU 温度/功耗策略（只读，不改） | 每次 run 的卫生 manifest | 外部 agent 占用（曾见瞬时 1.7GB 测试）；记录但不擅杀 |
| **MB-1 launch 开销下限** | 空 kernel、`memset`、softmax/topk/gate/scale_add/combine/argmax/fill 各小 op；`n_tokens=1` 与 16 | 同 stream 连发 N 次，hipEvent 设备时间 + host wall 双口径；warmup20/iters≥500；中位数+P95；分别测"纯 launch 间隙"与"含 kernel" | 得到 decode 小 op 的 µs/launch 基线，量化 F6/F7 融合收益上限与"launch 数→wall"弹性 | 事件计时本身开销；需用 batch 迭代摊销 |
| **MB-2 router 链 + F1 原型** | 现状 matmul+softmax+topk 三 launch vs C 独立融合 kernel（新 `.cpp`+ABI，**不接 `qwen4_moe.cpp`**） | 真实维度 256×2048（动态读 config），n=1/16；host 参考 softmax/topk；对拍 ids 完全一致、weights cos≥0.9999、max_abs 容差；warmup20/iters200 | 融合后 launch 数、µs、D2H 字节；为 A 集成提供原型与数值证据 | topk tie/renorm floor；Q 类型 router 权重；不影响生产路径 |
| **MB-3 grouped MoE 分解 + F3** | 现有 `moe_grouped_fused_kernel` 总时；在**独立 probe 副本**（新文件）加阶段 event：gate/up、SiLU、down、atomic combine；ff=512/hidden2048/topk8，n=1/16；Q4_K gate/up + Q5_K down；LDS 与 scratch 两路径 | 事件分段计时 + 总时；与 P1 grouped Q8 269.7GB/s 同口径对比（注意类型/规模不同，仅趋势）；对拍 host 参考（余弦/argmax） | atomic 占比、LDS 收益、是否值得 per-assignment 归约（U7/F3） | 复制 kernel 有维护成本；仅作 probe，不污染生产 |
| **MB-4 QSA 链 + F5 原型** | indexer/select、qk_preprocess、kv_append、attention 分段；"设备驻留链" vs "host matvec+往返" | 复用 `test_qsa_indexer.cpp`/`test_gpu_qsa_attention.cpp` 与 W2 基线（616.6/576.4µs）；C 新 devchain 原型在测试 harness 内对比；对拍 attention out cos/max_abs | 量化 MTP QSA 去往返的设备时间与 host 阻塞下降 | 与 `QsaDeviceState` 缓冲生命周期耦合；仅测试 harness |
| **MB-5 小向量融合原型（F7）** | rmsnorm+rope+qk-norm、gate+scale_add、weighted_combine+renorm、topk+argmax 等候选 | 独立新 kernel 与现有多 launch 版本同输入对拍（f32 max_abs/rel，参照 P1 1e-7 量级；量化路径放宽并说明）；MB-1 计时 | 每个融合候选的 µs/launch 与数值误差，排序落地优先级 | 寄存器/LDS/occupancy；fast-math 风险 |
| **MB-6 异步事件链 vs host sync（M0/M3 验证）** | 复刻 MTP moe 栅栏：map/assign `eventSync` vs `eventWaitCompute`；`h2d_sync` vs `h2d_async`+wait；`compute_sync` vs marker | 用 executor selftest 的 overlap 框架扩展；测 host 阻塞 wall（单调钟）、copy/compute overlap 时间线、`gpu_stats.events_live` 释放后归位；warmup/iters 同 MB-1 | 证明"host 不阻塞且事件不泄漏"，并给出 overlap 收益（防止只降 sync 数不提 wall，W7-01 教训） | 事件生命周期/流序错误；必须 fail-closed 用例 |
| **MB-7 MTP 单 step 阶段归因（运行时，C 埋点）** | eh_proj / HC1 / QSA / HC2 / router / MoE / shared / HC3 / lm_head 各阶段 | 在 C 自有 `MtpGpuState::statsJson()` 增加阶段 `gpu_stats()` 前后快照（`host_syncs`、`h2d_bytes/d2h_bytes`、`compute_ops/copy_ops`、`events_live` 差分），跑 `--mtp-gpu` gpu_d1/d2 与 ab；输出 JSON 并被 `check_mtp_gpu_alignment.py` 解析 | 把 W8 实测 ~60 sync/step 拆到阶段，指导 M1/M2 优先级；为 D 门提供 MTP 侧 breakdown（**MTP 口径单列**） | 仅读 `gpu_stats` 不改变流；快照本身的 `gpu_stats` 是 host 读结构体，不触发 sync |

### 6.3 微基准方法学与产物规范

1. **计时双口径**：hipEvent 设备时间（kernel 执行）+ `std::chrono` host wall（含 launch/阻塞），二者差值暴露 host 阻塞/launch 空隙；D 门关注 host 阻塞，不能只报设备时间。
2. **同二进制背靠背**：before/after 在同一构建、同一输入、同一锁窗口内交替运行（阶段 2 `w8_match.log` 方法），减少时钟/热漂移；每配置 ≥3 轮取中位，报告 P95 与极差。
3. **正确性先行**：任何融合/原型 kernel 必须有 host 参考对拍（f32 容差对齐 P1；量化 Q4/Q5 用余弦 + argmax + 固定 ids），数值不过不进入性能对比。
4. **带宽口径**：明确 bytes 分子（weights+x+y / assigned_slot_weights / state_rw+qk+vo，沿用 P1 各 kernel 口径），不跨口径比较。
5. **卫生闭环**：每轮 run 记录 VRAM 前后差值（硬不变量同套件 delta=0，门限 ±256MiB）、KFD PIDs、残留进程（用 `/proc/[0-9]*/exe` basename+cwd 扫描，**不用 `pgrep -x` 对 >15 字符进程名、不用 `pgrep -af` 判定**）、`:8080`；测后无残留再释放锁。
6. **产物**：bench 源码 + 可复现 shell（持锁）入库 C 测试目录；JSON/MD 摘要入 `docs/reports/microbench_runs/`（文件名带日期与 MB 编号）；原始大日志放 `build/`（不提交）。
7. **不抢 GPU**：A/B/D 可能排队；`flock -w 3600` 等待，`flock -n` 探测；不杀其他 agent 进程，遇到外部占用记录并回报父 Agent。

---

## 7. MTP 去 sync 改动计划（分里程碑；先盘点后改码，接口未落定不集成）

> 总原则：**C 自有文件优先、新增文件优先、env 开关默认安全、每里程碑两套套件全绿**；A/B 接口（B A2/fenced-flush、A P1/P2/deviceplan）未落地前，只做不依赖新接口的 M0–M2 与微基准；M3/M4 按 W4 契约"先按契约写适配缝，接口落定后切换"，避免返工与冲突。`SI_MTP_GPU` 维持默认 `cpu`（GPU draft 显式 opt-in，W8-05 结论不变）。

### M0 — 文档 + 首个安全去 sync 提交（本里程碑）

- **文档**：本盘点 + 微基准计划 + 本方案，单独 docs 提交。
- **代码首提交（低风险，C 自有 `qwen4_mtp_gpu_moe.cpp`）**：把 `moe:34`、`moe:37` 对 `map_event`/`assign_event` 的宿主 `gpu_event_sync` 改为 compute 流依赖：

  ```cpp
  // 旧：if (map_event && !gpu_event_sync(g, map_event)) throw ...
  // 新：copy 流 H2D 完成 -> compute 流 grouped kernel 的设备侧依赖，host 不阻塞
  if (map_event && !gpu_event_wait_compute(g, map_event))
      throw std::runtime_error("mtp W4 slot_map event wait failed");
  if (assign_event && !gpu_event_wait_compute(g, assign_event))
      throw std::runtime_error("mtp W4 assignment event wait failed");
  ```

  依据：W4 契约 §6 调用序（`wait_compute(map_ev)`/`wait_compute(assignmentEvent)` 在 `gpu_moe_grouped` 前入队）；与 `qwen4_mtp_gpu_qsa.cpp:21` 已采用的 `gpu_event_wait_compute(bt_event)` 同模式；`gpu.hpp:79` 明确其"no host block"。`buildMoeArgs`/`gpu_moe_grouped` 不 host 读 map/assignment 内容，流序保证安全；事件句柄仍由 EC 所有，C 不 release。
- **诚实边界**：本提交**不消除** `flushSlotMapAsync` 内部 `expert_slot_pool.cpp:407` 的双缓冲旧事件 host sync（待 B `flushSlotMapAsyncFenced`，契约 §3），也不消除 `planLayer`/`endStep`/`gpu_h2d_sync(moe_x)`/`gpu_compute_sync`/`gpu_d2h_sync`；预期 C 调用方 host_syncs 每 step 降 2（待 MB-7 实测），**不宣称 TPS 提升**（W7-01 教训）。
- **验证门**：`source env.sh` 增量构建 engine（`bash engine/build_engine.sh`，ENGINE_RC=0）→ 持锁跑 `bash engine/tests/run_mtp_gpu_tests.sh`（14 场景全过：AB 28 步 `worst_cos=1.0`/`max_abs=1.8e-05`/argmax 28/28、D=1..4 ids 等于 EXPECTED_IDS、COW 100/30·150/50·170/70·170/60、cleanup `events_live=140` slope 0、fault init/session/step、reset-check）；再跑 canonical `bash engine/tests/run_w5_tests.sh`（含 `--mtp-gpu` smoke 与 `SI_W5_EXPECT_MTP_GPU=1`）。性能同口径抽 gpu_d1 与阶段 2 `build/w8_match.log` 对比，确认无回退（D 门 TPS 回落 >10% FAIL，MTP 专项也不应回归）。

### M1 — QSA/eh_proj 设备投影链（C 新增独立 helper，不碰 `gpu_runner`）

- 新增 `engine/qwen4_mtp_gpu_devchain.{hpp,cpp}`（C 自有，独立编译单元，被 `qwen4_mtp_gpu_qsa.cpp`/`qwen4_mtp_gpu.cpp` 调用），封装：
  - 持久 `cur_x` 设备缓冲（每 step 一次异步/同步 H2D `e.cur_`，替代 11 次 matvec 各自上传）；
  - 直接用冻结的 `gpu_matmul(h, w_dev, type, rows, cols, 1, x_dev, y_dev)` 把 eh_proj×4、Q/K/V、idx_k/idx_q、wo 投影**直写** `qd.*`/`moe_x` 等设备缓冲（`QsaDeviceState` 已有 `q/k/v/idx_k/idx_q/attn_out` 等 void*，`qwen4_impl.hpp:260`），消除 `chain->matvec` 的 alloc×2 + H2D/D2H sync；
  - 设备侧链式 launch（compute 流序），仅在 HC `hc_combine` 仍为 host 链的边界做一次 `block` D2H（`qsa` 输出 hidden）。
- 开关：`SI_MTP_GPU_DEVCHAIN=1`（默认先 off，测试/AB 显式开；稳定性与性能确认后再评估默认 on；`SI_MTP_GPU` 仍默认 `cpu`，整体 opt-in 不变）。
- 预期：每 draft step 去掉 11 次 matvec 中的 QSA 6 次 + eh 4 次（共 10 次）host 往返（约 20 host_sync + 20 alloc/free），lm_head 保留到 logits 边界；数值必须过 AB cos/argmax 与固定 ids。
- 风险：`QsaDeviceState` 缓冲容量由 `ensure_qsa_device_temps` 按真实 dims 分配，复用前核对容量；`e.device_tensor(w)` 与量化类型透传；投影输出布局（qpacked 含 gate、RoPE 前处理）必须与现 host 路径逐元素一致。

### M2 — 激活驻留、去逐段栅栏与错误码异步化

- QSA `attn_out` 设备化后直接供 wo 设备 GEMV，`block_dev` 直传 MoE `moe_x`（去掉 `qsa` host `out` → `moe_gpu` H2D 的往返）；MoE `moe_out` 设备缓冲在 shared expert 边界（A host 链）前做一次 D2H，或在 A DeviceActivation 后直接设备交接。
- 删除 QSA 内 `gpu_compute_sync`（`qsa:187`）与每步 `err` D2H（`:190`）：kernel error 写入设备 `qd.err`，改为 **token/verify 边界批量**读取（或仅在异步事件失败时 sync 读），失败仍 fail-closed throw；attention 输出 D2H 推迟到真正的 host 消费边界（HC combine）。
- MoE `moe:61` 的 `gpu_compute_sync` 推迟到下游 host 消费前；map/assign/bt 全部事件 wait 入队，形成 compute/copy 事件链；用 `gpu_compute_marker` 记录层末 marker 供未来双缓冲 fence。
- `pm->waitCopies()`（`qsa:18`；实现 `page_manager.cpp:659-666`）：当前对每个 `Loading` 物理页 `be_->eventSync(pp.event)` 再 `pollCopies()`，事件是 `PhysPage` 内部字段、无单一访问器；`PageManager` 为共享文件（C 不改）。先在 M2 用 MB-7 量化其每 step 实际等待页数/耗时；若需非阻塞，**向 PM owner 提提案**新增只读 `waitCopiesAsyncCompute()`/暴露在途 copy 事件列表（compute 流 `eventWaitCompute`），C 不直接改共享实现。
- 验证：同 M0 全套 + AB dump 28 步 + events slope；重点核 COW/reset 不被流序改动影响（私有 PM 不挂 trunk COW，但 `cowTouchPage`/`appendTokens` 顺序不能变）。

### M3 — 对接 B 真异步 demand/evict（待 B A2 接口落定，按 W4 契约 §2）

- MTP 私有 `ec` 复用同一 `ExpertCache`，在 B 提供 `SI_W5_EXPERT_ASYNC_DEMAND=1` 路径后：
  - 保留 `planLayer`（host ids 过渡期）→ `waitForCompute(mtp_il)`（非阻塞挂 compute 依赖，已在 `moe:49`）；
  - 以 `ec->endStep()`（内部 `drainDemandLoads` 全层）或显式 `ec->drainDemandLoads(mtp_il)` 在 **draft step 边界**收尾；**不在 MTP 内新增任何 `eventSync`/`broker_.poll()`**；
  - 对齐契约 §2.3 事件生命周期（issue→wait→kernel→fence→finalize release/poll/activate），确认 MTP 私有 EC 的 demand 事件在 adapter `release()`（W8-03 双流排空）前全部 finalize，`events_live` cleanup 差值与基线一致（阶段 2 实测 cleanup `events_live=140`、slope 0；MTP 存活期私有事件 +5、teardown 精确释放）。
- 统计：消费 B 新增 `demand_async_loads/wait_events/finalized/demand_miss_wait_slots/ns`（若 `statsJson()` 可读到 `globalStats()`），在 `mtp_gpu` 子对象镜像；不修改 B 的 `engine_runtime.cpp` stats 块。
- 门：`SI_W5_EXPERT_ASYNC_DEMAND=1` 与默认各跑 gpu_d1/d2；ids 一致；`demand_async_loads==finalized`；稳态 `demand_miss_wait_slots≈0`；cleanup events/lease 不泄漏；VRAM 卫生。

### M4 — 对接 A 设备侧 plan / slot_map（待 A P1/P2 与 B fenced-flush、P3b 落定，契约 §0/§3/§4）

- 过渡（契约 §0，A P1 即可，C MTP 可先行适配缝）：router 输出 ids 走**每层 1 次极小 `moe_route_ids` D2H**（top_k×n_tokens，12 experts 约 24–48B/token；本模型 256 experts/top8，仍为几十 B 量级）→ 现有 `planLayer(mtp_il, host_ids, pred)` 签名不变 → `setAssignmentsDevice(mtp_il,1,ids_dev,w_dev)` D2D（替代 `setAssignmentsHost`）→ `flushSlotMapAsyncFenced(mtp_il, last_consumer_marker)`（替代 `flushSlotMapAsync`+调用方 sync）→ compute 流 wait map/assignment event → `waitForCompute` → grouped。
- 终态（P3b，契约 §4 草案 `planLayerDevice`）：MTP 私有层接入设备 resident 表 + 设备 kernel 规划；miss 列表走 D2H ring，host 仅发起异步 H2D；C 在接口冻结后把 `moe_gpu` 的 host ids 路径替换为 `DevicePlanResult`，并保留 `SI_MTP_GPU` 回退到旧 host 路径的开关。
- 动态性：`mtp_il=e.cfg.n_layer`、`topk/n_experts/ff/hidden` 全部运行时读取（W8-05 已修 `blk.40` 硬编码与 kp 越界），新接口不得引入常量。

### M5 — 收益归位、同口径 perf 与质量对照

- A 的 DeviceActivation（F6/F8）落地后，MTP 调用的 HC/router/shared 边界同步消失；C 用 MB-7 阶段归因复核 MTP step sync/字节/wall 变化，区分"私有段优化"与"trunk 收益外溢"。
- 同口径性能：`[gen-full]` 对非 MTP 9055.9ms、gpu_d1 11525.7ms（阶段 2 基线，`build/w8_match.log`）；报告 gpu_d1..d4 中位、draft 接受率、target/mtp forwards、COW begins/rollback、prefill/decode 分解（W8-01 已记录"草稿 GPU 快 10.5–15.1× 但端到端仍慢"的解释框架：额外 draft forwards + 宿主链 + 接受率，不把 sync 下降误报为 TPS）。
- 质量：固定 16 ids/text 完全一致；AB 28 步 cos=1.0/argmax 28/28；若涉及 miss 替补/丢弃策略，引用 `MOE_EXPERT_FALLBACK_REPORT.md` 的 rawsub 优于 skip 结论作为背景，实测由 B/A 线负责，C 不擅自改 miss 策略。

### 7.1 每阶段必过回归门（不可放松）

1. `bash engine/tests/run_mtp_gpu_tests.sh`（自带 build + flock 重入，14 场景）ALL PASSED；
2. `bash engine/tests/run_w5_tests.sh`（canonical，含 MTP GPU smoke + `SI_W5_EXPECT_MTP_GPU=1`）ALL PASSED；
3. 功能基线：EXPECTED_IDS 固定序列、text 与 CPU 基线 `/home/wpp/si-wt/baseline/cpu_base16.out` 一致；AB `worst_cos=1.00000000`、`worst_max_abs≈1.8e-05`、argmax 28/28；
4. 生命周期：cleanup `events_live=140`、slope spread=0（D1–4），adapter teardown 精确释放私有事件；COW 计数 100/30、150/50、170/70、170/60 不回归；reset-check（两次生成间 reset engine+session）PASS；fault init/session/step 回退 CPU replay 正确；
5. 性能：同口径 `[gen-full]` 对比，TPS 回落 >10% 视为回归（D 门 #18）；同时报 host_syncs/step、demand wait、H2D/D2H bytes、overlap，禁止只报 sync 数；
6. 卫生：flock 串行、无 llama-server、测后 VRAM 回 90,603,520 B 量级（同套件 delta=0，±256MiB 门）、KFD 0、无残留 engine/test 进程、`:8080` 空闲；
7. 提交卫生：只提交 C 自有源码/测试/文档；`build/`、`__pycache__/`、`/tmp` 产物不提交；不 push、不 merge main；阶段 2 已转交 D 的三个提交（`f8ac7d5/4904dee/c664f45`）不 rebase，新修复在 HEAD 追加提交。

---

## 8. 与 D 异步门的字段对接（MTP 侧建议，供 D 参考，不代改 D harness）

- 普通 decode 的 `async` 块（D 门 §3 `shallow-infra-async/v1`）由 A/B 在 trunk stats 落地；**C 不把 MTP draft 计数塞进 `host_syncs_decode`**（分母不同，D 门 §2 口径警告）。
- 建议在 `--mtp-stats-out` 的顶层 `mtp_gpu` 段（W8-04 已存在）内新增**子对象**（前向兼容，D `async_flat` 通用展开可拾取）：

  ```jsonc
  "mtp_gpu": {
    "scope": "mtp_draft",
    "steps": 28, "draft_steps": 28,
    "host_syncs_total": 0,            // 本适配器存活期 gpu_stats.host_syncs 差分
    "host_syncs_per_step": 0.0,
    "stage_host_syncs": { "eh_proj":0, "qsa":0, "hc":0, "router":0,
                          "moe":0, "shared":0, "lm_head":0 },
    "stage_h2d_bytes": { "...": 0 }, "stage_d2h_bytes": { "...": 0 },
    "explicit_event_sync": 0, "compute_sync": 0, "copy_wait": 0,
    "matvec_calls": 0, "matvec_host_staging_syncs": 0, "alloc_free": 0,
    "events_live": 140, "events_live_slope": 0.0,
    "devchain": {"enabled": false, "device_matvec": 0, "host_staging_matvec": 0},
    "async_demand": { "enabled": false, "loads":0, "finalized":0,
                      "miss_wait_slots":0, "miss_wait_ns":0 }
  }
  ```

- 边界 key 命名尽量对齐 D 门 `host_sync_breakdown`（如 `layer_router_d2h`、`layer_moe_compute_sync`、`slotmap_assign_sync`、`expert_demand_load`），MTP 侧加 `mtp_` 前缀避免与普通 decode 混淆；`matvec_host_staging_syncs` 是 D 静态扫描器当前未覆盖的新边界类型，建议 D 后续补 ASYNC 规则（`GpuChainRunner::matvec` 调用点）。
- MTP 不产出 `decode_tokens=15` 的 decode 口径字段；D 复审 C 候选时，异步门对 MTP 专项以 WARN/UNKNOWN 处理 trunk 行，MTP 子对象作为专项证据，GO/NO-GO 仍以普通 decode 门 + MTP 正确性门分别判定（D 门 §6.5 C 节）。

---

## 9. 风险、冲突与未覆盖项

### 9.1 协作冲突缓解

- **A 独占文件只读**：M0/M1/M2 全部落在 `qwen4_mtp_gpu*` 与 C 新增文件；`gpu_runner.cpp` 的 host-staging `matvec` 不修改，由 C 在 MTP 内用 `gpu_matmul` 设备链绕开；若需改 `gpu_runner`/共享 kernel，先在本报告或提案文档写清，交 A 集成。
- **B 接口时序**：M3/M4 依赖 B A2（`SI_W5_EXPERT_ASYNC_DEMAND`、`drainDemandLoads`）、`flushSlotMapAsyncFenced` 与 A 设备 plan；接口未冻结前只写"适配缝"（C 侧小的调用隔离层），不提前依赖不存在的符号，避免编译断裂与返工。
- **D 审核**：C 每里程碑提交后由 D 独立复审；若 D 对阶段 2 三提交回流修复意见，在本 worktree HEAD 追加提交，不 rebase 已转交提交。
- **Main 统一合并**：C 不 merge main、不 push；分支 `gpu/mtp-gpu` 仅本地。

### 9.2 技术风险

- 设备链/融合 kernel 的数值一致性（Q4_K/Q5_K 量化、RoPE、SiLU、atomic 累加顺序、topk tie）；以 AB cos/argmax + 固定 ids + 全套件兜底。
- 流序与事件生命周期：跨流依赖只用 event wait；禁止在 MTP 内对 B 的 demand/map 事件 `gpu_event_sync`（契约 §2.3）；失败 fail-closed，不静默 launch。
- 容量：MTP 设备链新增持久缓冲与 ring 计入 VRAM 预算，物理峰值 ≤14GiB、测后回基线。
- 性能归因陷阱（W7-01）：sync 数下降可能伴随 wall 不变（等待换位置）；必须同时报阻塞 wait 时间、overlap、H2D bytes 与 wall/TPS。
- 多会话/reset：MTP 私有 PM/EC 与 SessionManager 借用池在 W8-02 已做失效重绑；M1/M2 改动缓冲与流后须重跑 reset-check 与 fault 注入。

### 9.3 本版未覆盖（登记后续）

- 长上下文/多会话/多请求 batching 与 runahead（设计稿 Bevy 方向，D 门 v1 不含）。
- 磁盘/NVMe tiering 与 pinned host staging 注册的系统级调优（先 host 内存 tier + 异步 copy，不做磁盘）。
- 21.04M 真 MLP 预测器训练/导出与 yield 实测（B 线）；MTP 草稿层预测器接入（C 视 B 接口）。
- 替补专家 vs 丢弃在**本引擎**的实测质量（现有为 llama.cpp 侧 `MOE_EXPERT_FALLBACK_REPORT.md`；B/A 阶段 3 质量对照，C 不擅自改策略）。
- GDN/HC/PLE  trunk 激活常驻的具体 kernel 融合（A P2 范围），本报告仅盘点与微基准建议。
- 模型其它配置（非 Qwen4-35B-A3B）的泛化；所有维度保持 `ModelConfig` 动态，微基准维度从 config/运行时读取。

---

## 附录 A：本报告引用的关键代码位置（c664f45，复审以 grep 复核）

- MTP 编排：`engine/qwen4_mtp_gpu.cpp:320-414`（run）、`:278-283`（teardown 双流排空）、`:425`（truncate waitCopies）
- MTP QSA：`engine/qwen4_mtp_gpu_qsa.cpp:18`（waitCopies）、`:20-24`（bt event wait 范本）、`:49-76`（QKV/idx host matvec+h2d）、`:184-201`（compute sync/err/attn D2H/wo matvec）
- MTP MoE：`engine/qwen4_mtp_gpu_moe.cpp:28-66`（plan/assign/map+assign sync/waitForCompute/H2D/grouped/compute+D2H/endStep）
- host-staging runner：`engine/gpu_runner.cpp:44-78`（matvec）、`:27-42`（constant 同步上传）
- 冻结 GPU 契约：`engine/gpu.hpp:48-83`（流/拷贝/事件）、`:106-148`（matmul/grouped）、`:153-163`（stats）
- host_sync 计数：`engine/gpu_hip.cpp:88-89,186-194,288-318,404-409`；grouped 封装 `:460-541`
- grouped fused kernel：`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_moe_grouped.cpp:25,28,50-92,102-171`
- router/shared 多 launch：`engine/gpu_moe_ops.cpp:30-46,76-103`；小 kernel `gfx906_moe_ops_kernels.cpp:9,32,72,83,93`
- B 阻塞点（只读）：`engine/expert_slot_pool.cpp:311-315,365-380,402-414,468-475`；`engine/expert_cache.cpp:116-148`
- trunk 边界（A，只读）：`engine/qwen4_moe.cpp:20-179`、`qwen4_hc.cpp`、`qwen4_gdn.cpp`、`qwen4_qsa.cpp`、`qwen4_ple.cpp`（行号见 §3.1 扫描明细）
- QSA 设备缓冲：`engine/qwen4_impl.hpp:260`（`struct QsaDeviceState`）
- 阶段 2 证据：`build/w8_mtp_suite2.log`、`build/w8_w5_suite.log`、`build/w8_match.log`、`build/w8_sweep.log`、`build/mtp-gpu-tests/`（gitignored，不提交）

## 附录 B：复现实验/扫描命令汇总

```bash
cd /home/wpp/si-wt/mtp-gpu
# 静态异步扫描（只读，CPU）
python3 /home/wpp/si-wt/gpu-audit/engine/tests/perf/check_async_blocking.py \
  --repo "$PWD" --json-out /tmp/mtp_async_static.json --md-out /tmp/mtp_async_static.md
# 既有 kernel 微基准（持锁）
flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c '
  source /home/wpp/shallow-infra-p0/env.sh
  cd engine/build && ./test_gemm_ops bench && ./test_moe_grouped bench'
# C 线回归（持锁，脚本自带 flock 重入）
bash engine/tests/run_mtp_gpu_tests.sh
bash engine/tests/run_w5_tests.sh
# 卫生只读复核
rocm-smi --showmeminfo vram; ls /sys/class/kfd/kfd/proc 2>/dev/null; ss -ltnp | grep :8080 || true
```

> 下一步（M0 代码提交）：在 `qwen4_mtp_gpu_moe.cpp` 落 map/assign 事件 wait 替换，增量构建并持锁跑两套套件至全绿后提交；随后按 M1 新增 `qwen4_mtp_gpu_devchain.*` 与 MB-1/MB-6/MB-7 微基准脚本。任何 A/B 接口落定通知到达后，再启动 M3/M4 适配。
