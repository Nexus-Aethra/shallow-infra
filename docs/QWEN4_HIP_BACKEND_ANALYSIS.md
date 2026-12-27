# Qwen4 HIP 后端功能清单、插件优化与 `shallow-infra-qwen4-core` 调度骨架

- 日期：2026-12-27
- 目标模型：Qwen4-35B-A3B-UD-Q4_K_XL（`qwen4exp`）
- 目标硬件：AMD Radeon Pro VII / MI50 16GB（gfx906，64 宽 warp，60 CU，HBM 15.984 GiB）
- 边界：本文中的「需要实现的 HIP 功能/内核」是 P1 实现清单与微基准计划，**不是已完成或已实测性能**。当前真正在计算站跑通的是 gfx906 `info`/`smoke` 探针，以及新插件里的参数/KV/专家调度状态机与 dry-run HIP 计划校验；真实 GDN/QSA/MoE 内核尚未接入。

## 1. 结论摘要

1. Qwen4 不是「30 层普通线性层 + 10 层普通全注意力」：30 层是 **GDN/SSM 递归层**（每序列有 30×2 MiB FP32 recurrent state 核心，conv/workspace 另计），10 层是 **块稀疏 QSA 全注意力层**（indexer 全扫历史块 + top-k block + 只读选中块主 K/V），另有 L40 MTP 层（全注意力 + MoE）。
2. 41 层全部是 MoE：L0–L39 为 40×256 个动态路由专家（约 19.922 GiB，第一阶段全部常驻并 pin 在宿主 RAM；GPU 仅保留 40×138=5,520 个专家槽，约 10.742 GiB）；L40 的 256 个专家约 0.516 GiB，常驻 HBM，不进入动态槽池。
3. gfx906 上最先要做的是**带宽型的量化 GEMV / 分组专家 GEMV、GDN 递归更新、indexer score+top-k、paged sparse attention**，并把参数/KV/专家搬运放独立 stream/event，避免逐层 host 同步。原型 P0 的 FP16 朴素 GEMM 只有 ~11.2% 峰值，不能用它代表优化后的目标性能。
4. 现有 `shallow-infra-backend-hip-gfx906` 插件应继续做**薄 Clevis 壳 + 独立 hipcc 原生库**；`info`/`smoke` 的 JSON 接口保留在冷路径，热路径应改为紧凑 C ABI / 命令缓冲 / 设备侧 slot map，不能逐 token 走 RPC 或 JSON。
5. 新插件 `shallow-infra-qwen4-core` 已落地参数管理器、KV/GDN 状态管理器、Qwen4 分层算子目录和 HIP 调度计划桥接；已实现专家槽状态机、pin/unpin、当前/下一轮预测重合度统计、最小置换保护、MTP tentative KV/state checkpoint 与 rollback。它现在是 Clevis 集成/验证壳（dry-run 计划），不是最终进程边界。

## 2. Qwen4 推理需要 HIP 实现什么

### 2.1 公共运行时与数据搬运

| 功能 | 用途 | 备注 |
|---|---|---|
| `runtime_info` / `device_props` | gfx906 设备名、warpSize=64、CU 数、HBM 可用量、HIP runtime 版本 | 已有 `si_hip_gfx906_info_json` |
| HBM arena `alloc/free` | 一次性预留权重区、expert slot 区、KV/state 池、workspace | 运行期不应碎片化反复 malloc/free |
| `stream_create` | 计算 stream、专家 H2D copy stream、可选第二条预取 stream | 当前调度计划使用 stream 0=compute，1=copy |
| `event_record` / `event_wait` | 预取完成、demand copy 完成、token 边界 slot map 发布 | 热路径不做 `hipDeviceSynchronize` |
| `h2d_async` / `d2h_async` | 专家权重搬运、KV block table、SSM slot 表、PLE 向量、router probs 回传 | 需解决 host pinned staging 受 8 MiB memlock 限制的问题（见 §3.4） |
| 设备侧 slot map / 元数据表 | `(layer, expert) -> slot_id`、KV block table、state slot 表 | 双缓冲 + generation，计算 kernel 直接按 slot map 取权重 |
| 引用计数/事件 fence | 防止覆盖仍被 DMA 引用或被计算 pin 住的槽 | `READY && pin_count==0` 才允许淘汰；旧 fence 未完成不可复用 |

### 2.2 公共算子

| 内核/函数族 | 形状/参数 | 说明 |
|---|---|---|
| RMSNorm | hidden=2048；GDN/QSA/MoE 子层前后 norm | FP16/BF16/FP32 混合；尽量与前后投影融合或保持 HBM 驻留 |
| 残差 + hyper-connection | count=4，low_rank=256 | 残差/多路连接读写，注意减少中间张量回写 |
| 量化线性层 | Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_NL / BF16 | 权重按 GGUF 混合量化，不能假设全 Q4_K；GEMM/GEMV 融合反量化 |
| LM head + sampling | hidden→vocab；top-k/top-p/temperature | 首版 P1 可先 greedy/简化采样，但内核接口预留 |
| PLE lookup + H2D | `[128,160003584]` IQ4_NL；ngram=3、8 heads/ngram、16 heads | CPU 侧 host mmap 查表，只把当前 token 的小结果向量 H2D；不整表进 HBM |
| MoE router | 2048×256 + softmax + top-8 | router probs 回传 CPU 供下一 token 预测 sidecar；回传应异步、不阻塞当前 step |
| Shared expert | FFN=512 SwiGLU | 与路由专家同一个 token step 内合并输出 |
| Routed experts | 256/top-8；单专家 3 个矩阵共约 1.99 MiB | grouped GEMV/GEMM；支持按 slot map 间接寻址与并行专家 |

### 2.3 30 个 GDN/线性注意力层

每层关键参数：`inner_size=4096`、`state_size=128`、`group_count=16`、`time_step_rank=32`、`conv_kernel=4`；每序列每层 recurrent state 核心为 `32 v-heads × 128 × 128 × 4B = 2 MiB`（30 层 60 MiB；conv、workspace、必要辅助状态待 `StateLayoutDesc` 固定）。

需要 HIP 实现：

1. **投影与门控投影**：按 GGUF 角色完成 Q/K/V（及 a/beta/gate 类小投影）量化矩阵乘；尽量与 conv 输入准备融合。
2. **Causal conv1d update**：depthwise，kernel=4，维护每序列每层 conv state（prefill 可并行扫描，decode 为单 token 递推）。
3. **Gated DeltaNet / recurrent delta-rule 更新**：`state_size=128`、16 groups、32 time-step rank；prefill 可用 chunked scan，decode 必须单 token 低延迟更新；state 常驻 HBM state pool，按 `(seq_id, layer, generation)` 寻址。
4. **Gated norm + out projection + residual**：与后续 MoE/hyper-connection 衔接。
5. **MTP state checkpoint/rollback**：verify 分支不能直接破坏 committed state；需要额外 tentative state 槽或 COW 语义，并按接受长度 commit/rollback。

### 2.4 10 个 QSA 全注意力层 + L40 MTP 层

每层关键参数：16 attention heads / 2 KV heads（GQA）、head_dim=256、rope dim=64；主 KV 每 16-token 块每层 `16 × 2 × 256 × 2 (K/V) × 2B = 32 KiB`。L3,7,…,39 共 10 层加 L40 共 11 个 KV 池（8K/F16 未压缩上界 512×11×32 KiB = 176 MiB）。indexer：4 heads、key_length=128、top_k=2048（按块选）。

需要 HIP 实现：

1. **QKV projection + Q/K norm + RoPE**：输出直接布局到页式 KV 写入格式，避免额外转置。
2. **主 KV cache 写入**：按 block table 写入 16-token 页；支持尾部块部分写入与 MTP 多 token 追加。
3. **Indexer key cache 写入**：每层每 token 写 index key（4×128，F16/BF16 口径需模型元数据确认）。
4. **Indexer score scan**：对全部历史块的 index key 做粗粒度打分；要按块布局合并读取，避免 token-by-token gather。
5. **Top-k block 选择**：从 block scores 选出 top-k（全局 top_k=2048 或等效块数），输出给精确 attention 的 block list；不要把全历史 K/V 读进精确 attention。
6. **Paged sparse attention**：仅对选中块做 GQA 精确 attention；gfx906 上优先做分块 tile + LDS 复用 K/V，避免碎片化 gather；支持 MTP verify 的 mask/多 query 版本。
7. **Output projection + residual + hyper-connection**。
8. **L40 MTP 专用**：`mtp_verify_attention_mask`、`mtp_head`、draft/verify 状态提交与回滚。

### 2.5 MoE / 专家计算（41 层）

1. **Router GEMM + softmax/top-8**：2048→256 小 GEMM；输出 indices/weights；同时导出 router probs 给异步专家预测 sidecar。
2. **Shared expert SwiGLU**：FFN 512，GPU 常驻，与 routed experts 结果合并。
3. **Grouped routed-expert GEMV/GEMM**：每 token top-8；每个专家 3 个量化矩阵（gate/up/down），混合 Q4_K/Q5_K/Q6_K；按 `(layer, expert)` 查 slot map 找到 HBM slot。
4. **SwiGLU + combine**：top-8 加权求和；可以和 grouped matmul 的输出写回融合，减少中间显存。
5. **专家权重搬运后端**：host RAM 常驻专家 → HBM slot 的异步 H2D；需要 slot generation、event fence、双缓冲 slot map。
6. **CPU 预测 sidecar 接口**：异步把 router probs 交给 Qwen4 专家预测器，返回下一 token 每层预测集合；预测只是 hint，miss 仍由 demand 路径兜底。

### 2.6 量化与 gfx906 优化重点

- P0 基线：HBM read 837.6 GB/s、copy 758–759 GB/s；朴素 FP16 GEMM 最高 2.955 TFLOPS（约标称 11.2%）；gfx906 原型 ISA 未生成 `v_mfma`/`v_dot2`/`v_dot4`/`v_pk_fma_f16`。因此 P1 无法直接靠「调大 tile」达到最优，需要专门为 wave64 写内核。
- **带宽优先**：decode 阶段大量是 GEMV/小 batch，应以减少 HBM 读写和量化反量化融合为主；GEMM prefill 再按 60 CU、64 KiB LDS 设计分块。
- **融合反量化**：Q4_K/Q5_K/Q6_K 在寄存器/LDS 中反量化后直接乘加，不落地反量化权重；同一权重 tile 在 wave64 内尽量复用。
- **分组专家内核**：MoE 的 top-8 与 256 专家导致工作项不均衡；用 grouped scheduler / 专家级 tile、persistent CTA 或原子计数器负载均衡，避免按 token 串行。
- **减少同步与中间写回**：GDN conv+gate、QKV+RoPE、attention out+residual、SwiGLU+combine 尽量融合；attention/KV 写入避免多余转置与 HBM 往返。
- **异步搬运**：copy stream 上的下一轮预测专家 H2D 与 compute stream 上当前层/当前 token 计算重叠；只有 demand copy 允许 `wait_before_compute=true`。
- **先微基准后全图**：优先验证 Q4_K/Q5_K/Q6_K/Q8_0 GEMV、MoE grouped GEMV、GDN delta-rule、indexer scan/top-k、paged attention 的实际带宽/显存占用，再接全图。

## 3. 如何优化现有 `shallow-infra-backend-hip-gfx906` 插件

### 3.1 保持「Clevis 薄壳 + hipcc 原生库」边界

- Rust Clevis 插件只保留：服务发现、权限/健康检查、冷路径配置、将 `handle`/命令缓冲转交给原生库。
- 原生库用 `hipcc --offload-arch=gfx906` 编译，独立目录存放（不能和 Clevis `.so` 同目录，Clevis 要求每插件目录恰好一个 `.so`），通过 `SHALLOW_INFRA_HIP_GFX906_LIB` 或插件 config 指定。
- 不在插件加载/health 阶段调用 HIP，保证无 ROCm 环境下 Clevis 仍能加载插件；`info`/`smoke` 只在显式调用时初始化 GPU。

### 3.2 从 JSON 探针升级为热路径 C ABI

当前 `info`/`smoke` 用 16 KiB JSON 缓冲，适合诊断，不适合推理。建议增加以下原生导出（冷/热分离）：

1. 设备/arena 初始化：`si_hip_arena_create*`、`alloc/free`、`stream/event`。
2. 专家槽：`si_hip_slot_map_upload`（双缓冲表 + generation）、`si_hip_expert_h2d_async`、`si_hip_wait_event`。
3. 层执行：`si_hip_launch_gdn_layer`、`si_hip_launch_qsa_layer`、`si_hip_launch_moe_layer`，参数用打包 struct，禁止逐 token JSON/RPC。
4. 计划提交：调度器生成紧凑命令缓冲（copy/kernel/event），一次调用提交到原生执行器；Clevis RPC 只负责创建/查询/诊断，不进入 token 热循环。

### 3.3 调度与设备侧状态

- 计算 stream 0 与 copy stream 1 的 event 依赖必须明确：demand copy → `wait_before_compute`；prefetch copy → `overlap_with_compute`，不阻塞当前计算。
- slot map 双缓冲：当前 step 用 active generation，预取写入 next generation，token/step 边界一次 event/atomically 发布，旧 DMA fence 未完成前禁止重用槽。
- router probs 导出走设备到 host 的异步小缓冲 + event；CPU 专家预测器不进入 GPU compute stream 的关键路径。

### 3.4 待解决的关键约束

1. **Pinned 内存 8 MiB 限制**：机器 `ulimit -l=8MiB`。大量 host RAM 常驻专家不能全部 `hipHostRegister`；需要在主机侧用有限 pinned staging ring（预算内）+ 页可搬入 staging 的 copy worker，或评估 HSA/ROCm 是否支持更大可锁页。该问题未解决前，「异步无阻塞 H2D」的吞吐/延迟不能宣称达标。
2. **专家布局/量化 block 对齐**：host RAM 中专家按 GGUF 混合量化块存放，H2D 搬运的 slot 布局需与 kernel 反量化布局一致，避免运行期重排。
3. **性能验收**：需分别微基准 Q4_K/Q5_K/Q6_K/Q8_0 GEMV、grouped MoE GEMV、GDN delta-rule、indexer scan+top-k、paged sparse attention、H2D copy pipeline；再接入全图测 tok/s、VRAM、host pinned 用量。当前插件没有这些性能数据。

## 4. 新插件 `shallow-infra-qwen4-core`

源码：`plugins/shallow-infra-qwen4-core/`；服务路径 `/shallow-infra/qwen4-core`。它是**核心逻辑的 Clevis 集成/验证壳**：先用纯 Rust 状态机和 dry-run 计划验证参数/KV/专家调度，再把同一套接口下沉到嵌入式 core 与 gfx906 HIP 内核。当前并非最终进程架构。

### 4.1 参数管理器（按类型管理）

`src/qwen4.rs` + `src/param.rs`：

- 41 层显式建模：30 个 `gdn_linear`（L0–L39 中非 3/7/.../39），10 个 `qsa_full_attention`（L3,7,11,15,19,23,27,31,35,39），1 个 `mtp_full_attention`（L40）。
- 参数角色按类别登记：`GdnProj/GdnConv/GdnStateParams/GdnOut`、`QsaQkv/QsaIndexer/QsaOut`、`Norm`、`HyperConnection`、`MoeRouter`、`MoeSharedExpert`、`MoeRoutedExpert`、`PleTable`、`MtpHead`、`KvPool`、`SsmStatePool`、`Workspace` 等，并标注位置（GPU 常驻 / host RAM pin / GPU expert cache / host mmap lazy / HBM KV/state pool）。
- 第一阶段专家策略：
  - L0–L39 共 40×256=10,240 个路由专家目录全部为 `pinned_host_ram`；
  - GPU 动态槽池默认 40 层 × 138 槽 = **5,520 槽**，单槽近似 1.993 MiB（11000 MiB / 5520），总量约 10.742 GiB；
  - L40 的 256 个专家为 `static_gpu_resident`（约 0.516 GiB），不参与动态置换；
  - PLE 表为 host mmap 懒加载，不在参数管理器的 HBM 常驻列表内。

专家槽状态机：`Free -> Loading -> Ready -> InUse -> Ready`（`Loading` 在 step fence 完成后转 `Ready`；只有 `Ready && pin_count==0` 可被淘汰）。

`begin_step` 调度逻辑：
1. 归一化去重当前 `current_experts` 与 `next_predicted`，统计 `overlap_current_next`。
2. **Demand 路径**：当前专家已驻留则 pin（`InUse`，`pin_count++`，touch）；缺失则优先用空闲槽；无空闲槽时只在 `Ready && !InUse` 中淘汰，优先淘汰既不在 current 也不在 next_predicted 的专家，其次才允许淘汰非 current 的 next_predicted 槽，最后按 LRU/槽号选择；**绝不淘汰 current 或 InUse 槽**。
3. **Prefetch 路径**：对下一轮预测但未驻留的专家，只用空闲槽或淘汰 `current ∪ next_predicted` 之外的 `Ready` 槽；若没有这种槽则记录 `prefetch_dropped=NO_SLOT_OUTSIDE_PROTECTED_WORKING_SET`，不制造额外置换。
4. 产出 demand/prefetch `H2dCopy` 操作：demand 标记 `wait_before_compute=true`；prefetch 标记 `overlap_with_compute=true`、不阻塞当前计算。
5. 记录 `working_set_guard_passed`（current 未被淘汰；prefetch 未淘汰 next_predicted）与 `evicted_next_predicted_total`（仅合法 demand 兜底时可能 >0）。

`end_step`：释放 `InUse` pin、把 `Loading` 置为 `Ready`，发布 next generation slot map（`active_slot_map_generation` 前进）。

### 4.2 KV / GDN 状态管理器

`src/kv.rs`：
- 11 个全注意力层（10 + L40）使用 16-token paged KV block，F16、2 KV heads×256：32 KiB/block/layer；默认 8K 单序列 payload 上界 **176 MiB**；池容量另加每序列 2 个 block 的 MTP headroom。
- 30 个 GDN 层每序列分配 30 个 active state 槽：FP32 recurrent 2 MiB/层 → **60 MiB/序列**；conv/workspace 额外字节留作 `KvConfig.gdn_conv_bytes_per_layer`（当前为 0，未编造未验证字节数）。
- 序列读写是两阶段：`prepare_step` 预留/投影 block table 与 SSM state slots，`commit_step` 提交 token 计数与新增 block；提供 `abort_step` 释放预留块。
- MTP tentative：`reserve_tentative` 为尾部部分块分配 COW slot、为跨块分配新 KV slot、为 30 个 GDN 层分配 tentative state slot；`commit_tentative(accepted)` 支持部分/完整接受并提升/释放槽；`rollback_tentative` 释放全部 tentative 槽且保持 committed state 不变。
- 尚未接入：类 SGLang 前缀树 hash/共享块、跨序列 LRU/驱逐、NexusDB 逻辑页持久化、长上下文 host RAM KV 分层（400K 方案）。

### 4.3 调度器与 HIP 桥接

`src/scheduler.rs` + `src/hip_bridge.rs`：
- 两阶段 `begin_step` / `end_step`，以及同步便利接口 `step`（一步完成两者）。
- `begin_step` 输入：`seq_id`、`tokens`、每层 `current_experts`、每层 `next_predicted`。输出 `StepPlan`：
  - 41 个 `PlannedLayer`：层类型、该层 kernel 列表（GDN 或 QSA/MTP + MoE/hyper-connection）、KV block slots、GDN state slot、当前 pinned slot refs、下一轮 slot map、slot map generation；
  - `hip_commands`：KV block table/SSM state 表 H2D + EventWait；每个 expert demand/prefetch H2D（含 event_id、是否 wait/overlap）；每层一个 `KernelGroup`（stream 0，声明依赖的 demand/metadata event）。
- `DryRunHipBridge::submit` 校验命令 ID 唯一、stream 合法、copy wait/overlap 互斥、至少一个 kernel group，返回 receipt（`execution_mode=plan_validated_not_submitted_to_gpu`）。**它还没有把这些命令下发给真实 HIP kernel。**
- `hip_info` 通过动态库加载 `libshallow_infra_hip_gfx906.so` 调用 `si_hip_gfx906_info_json`，是真实的 gfx906 设备探针；不触发插件加载时的 GPU 初始化。

### 4.4 Clevis RPC 接口

- `info`：Qwen4 架构摘要、41 层算子/参数角色、全局参数类别、HIP 内核清单、当前 param/KV 状态。
- `state`：param/KV/HIP bridge/最近 step 状态摘要。
- `reset`：接受 `Qwen4Config` JSON 重建状态（槽数、最大序列、上下文长度等）。
- `begin_step` / `end_step` / `step`：参数/KV/专家调度与 HIP 计划。
- `kv_tentative`：`{"seq_id":1,"op":"reserve","k":3}` / `"commit"`（`accepted` 可选，默认 k）/ `"rollback"`。
- `hip_info`：`{"lib_path":"..."}` 可选；返回原生 gfx906 info。

### 4.5 已完成的本地与计算站验证

- wpp 侧/计算站源码测试：**18 passed, 0 failed**（qwen4 分层、参数专家状态机最小置换、KV/SSM tentative、HIP 计划校验、scheduler 两阶段与 Clevis 入口）。
- 计算站（MI50 识别为 `AMD Radeon Pro VII`，`gfx906:sramecc+:xnack-`，warp=64，60 CU）Clevis host 加载插件 `shallow-infra-qwen4-core` 状态 `accepting`；`info` 返回 41 层/30 GDN/10 QSA+L40 MTP、5,520 expert slots、10,240 host experts、KV block 32 KiB、8K KV 176 MiB、GDN 60 MiB/序列、32 项 HIP kernel checklist。
- `step` 实测（Clevis 调用，dry-run）：第 1 步 41 层计划、64 条 HIP 命令、41 个 kernel group、21 个 H2D（含 demand/prefetch），overlap=14、demand_loads=16、prefetch_loads=3、evictions=0、guard=true；第 2 步 overlap=8、demand_loads=12、prefetch_loads=0、evictions=0、guard=true。
- `kv_tentative` 实测：在已提交 2 token 后 reserve k=3 生成 11 个 COW KV block + 30 个 tentative GDN state 槽（KV 360,448 B、state 62,914,560 B）；rollback 释放 11 KV block + 30 state 槽且 committed_tokens 保持 2。
- `hip_info` 实测：真实 gfx906 探针 `ok=true, device_count=1, gfx906_target=true, gpu=AMD Radeon Pro VII`。
- 测试结束后已停止 Clevis host；临时验证未保留 GPU 进程（桌面 GNOME 基线占用约 483 MB 不计入本插件）。

### 4.6 当前限制 / 下一步

1. **未实现真实 HIP kernel 执行器**：scheduler 的 `hip_commands` 只是计划，尚未有 `si_hip_execute_step_plan` 等原生 C ABI；下一步按 §2 顺序实现并接入 gfx906 helper。
2. **未实现真实权重/KV HBM 分配**：参数管理器和 KV 管理器目前是逻辑状态/字节记账；未向 HIP 申请 HBM，也未做实际 H2D/D2H 数据校验。
3. **未实现专家预测器 sidecar 通信**：目前下一轮预测由调用方传入 `next_predicted`；后续从 router probs 异步回传接到 CPU 侧预测模型，再喂给本调度器。
4. **conv/hyper-connection/indexer state 精确布局未冻结**：当前只计入已验证的 GDN recurrent 60 MiB/序列；conv/workspace 字段可配但默认 0，等待 P1 模型布局确定。
5. **KV prefix tree / 驱逐 / NexusDB 逻辑页**：尚未实现；当前仅覆盖页式 KV + GDN state + MTP tentative。
6. **pinned staging 8 MiB 限制**：需要和 HIP helper 一起设计 pinned ring/worker，之后才能验证「计算与专家搬运真正重叠」。

## 5. gfx906 P1 真实内核包与微基准结果（2026-12-27）

### 5.1 已落地的真实 HIP 内核

`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_kernels.cpp` 已实现并编译进 `libshallow_infra_hip_gfx906.so`（`hipcc -O3 -std=c++17 --offload-arch=gfx906`，C ABI 使用设备指针、默认 stream 0）：

| C ABI | 作用 | 覆盖角色 |
|---|---|---|
| `si_hip_gfx906_rmsnorm_f32` | FP32 RMSNorm（每 block 256 线程、warp64 reduce） | 层输入/输出归一化 |
| `si_hip_gfx906_swiglu_f32` | SwiGLU 激活 | MoE 专家 FFN |
| `si_hip_gfx906_gemv_q8_0_f32` | GGUF Q8_0 GEMV | 嵌入/小型投影/对照 |
| `si_hip_gfx906_gemv_q4_K_f32` | GGUF Q4_K GEMV | Q4_K_XL 主体权重 |
| `si_hip_gfx906_gemv_q5_K_f32` | GGUF Q5_K GEMV | Q4_K_XL 混合精度权重 |
| `si_hip_gfx906_gemv_q6_K_f32` | GGUF Q6_K GEMV | Q4_K_XL 关键层权重 |
| `si_hip_gfx906_gemv_grouped_q8_0_f32` | 按 `assignments→slot_map→weight_slots` 间接寻址的 grouped Q8_0 专家 GEMV | MoE 专家批量计算 |
| `si_hip_gfx906_gdn_step_f32` | 单 token GDN delta-rule 更新（32 V heads、16 K heads、state=128） | 30 个线性注意力层 |
| `si_hip_gfx906_microbench_json` | 确定性合成权重 + CPU 双精度参考校验 + 计时，返回 JSON | 内核回归/基准 |

量化 GEMV 按 lane 重新划分工作切片：Q4_K/Q5_K 使用 16 字节对齐的 `uint4` 读取权重块、每 lane 一次处理 32 个权重并用 `float4` 读输入；Q6_K 按 quarter 映射并用 2 字节对齐读取（块跨度 210 B）；Q8_0 每 2 lane 处理一个 32 权重块。Q6_K 的 quarter 选择位宽修正为 `quarter >= 2` 取高 nibble（其余取低 nibble），并以 CPU 参考校验通过。

### 5.2 最终微基准（MI50 / gfx906，2048×2048，50 iters，`passed=true`）

- `gemv_*`：`rows=2048, cols=2048`，`iters=50`；Q8_0 使用 `x` 复用下的实测耗时。
- `grouped_gemv_q8_0`：`tokens=4, top_k=8, rows=512, cols=2048, slots=16`，有效带宽按被分配专家权重字节计。
- `gdn_step_f32`：`n_v_heads=32, n_k_heads=16, state_dim=128`。
- 计时为 HIP event / 迭代，包含 kernel launch 开销，属首版正确性基线；文件归档于 `docs/reports/GFX906_P1_KERNEL_MICROBENCH_20261227.json`。

| kernel | 耗时/迭代 | 有效带宽 | 最大绝对误差 |
|---|---:|---:|---:|
| `rmsnorm_f32` (4×2048) | 6.548 µs | — | 1.19e-7 |
| `swiglu_f32` (4096) | 2.398 µs | — | 1.19e-7 |
| `gemv_q8_0_f32` | 49.584 µs | 90.21 GB/s | 7.63e-6 |
| `gemv_q4_K_f32` | 19.258 µs | 123.36 GB/s | 6.96e-5 |
| `gemv_q5_K_f32` | 21.491 µs | 134.94 GB/s | 1.68e-4 |
| `gemv_q6_K_f32` | 27.133 µs | 127.41 GB/s | 1.14e-5 |
| `grouped_gemv_q8_0_f32` | 132.179 µs | 269.72 GB/s | 7.63e-6 |
| `gdn_step_f32` | 9.974 µs | 425.44 GB/s | out 6.98e-10 / state 7.45e-9 |

与首版逐 lane 标量加载相比：Q4_K 49.72→19.26 µs（约 2.58×）、Q5_K 39.40→21.49 µs（约 1.83×）、Q6_K 49.26→27.13 µs（约 1.82×）、grouped Q8_0 251.96→132.18 µs（约 1.91×）；Q8_0 基本不变（34 B 块导致 `qs` 仅 2 字节对齐，标量/半字加载受限）；GDN 已在此前优化到 425–488 GB/s，本轮未改其主路径。

### 5.3 Clevis 端到端验证

- 计算站用 `build_hip_gfx906.sh` 同时编译 `gfx906_hip.cpp` 与 `gfx906_kernels.cpp`；Rust thin shell 增加 `microbench(bytes) -> bytes` RPC 并重新生成 `src/generated/rpc/mod.rs`。
- 插件和 helper 安装到 `/home/wpp/shallow-infra-runtime/clevis/plugins/shallow-infra/backend-hip-gfx906/` 与 `/home/wpp/shallow-infra-runtime/hip-gfx906/`。
- Clevis host 启动后：`plugin status` 为 `accepting`；`info` 返回 `gfx906_target=true`；`smoke` 的 `verify_ok=true, max_abs_error=0`；`microbench` 返回 `ok=true, passed=true`（1629 B JSON，8 个内核全通过）。
- 测试后已停止 Clevis host，`rocm-smi --showpids` 无 KFD 进程，显存回到桌面空闲基线 482,975,744 B；`llama-server` 保持关闭。

### 5.4 仍未完成 / 下一步

1. **原生执行器 ABI 尚未接入**：目前只有单 kernel launch C ABI，qwen4-core 的 `hip_commands` 仍是 dry-run 计划；下一步实现 stream/event、slot map/设备表 H2D、KV/GDN state 调度与批量 kernel group 提交，把 `QWEN4_HIP_BACKEND_ANALYSIS.md` §4.3 真正落到 GPU。
2. **剩余 Qwen4 内核未实现**：QKV/RoPE、conv1d update、hyper-connection、PLE lookup、indexer key cache write、indexer score scan + top-k block、paged sparse attention、MoE router/softmax/SwiGLU combine、MTP verify attention/head 等。
3. **GEMV 仍有优化空间**：2048 行时 launch 开销和 24 字节/半字加载限制明显；后续需通过多行 per warp / 持久化线程块 / 权重布局对齐（或运行时重排）降低 Q8_0 非对齐读取开销，并继续逼近 MI50 HBM 读基线。
4. **pinned staging / 400K KV**：`ulimit -l=8 MiB` 仍限制 host pinned 大缓冲；KV 前缀树、驱逐与 NexusDB 逻辑页接入尚未实现。

## 6. 原生执行器 ABI v1、双线异步专家上传与 Nexus 全量映射（2026-12-27）

### 6.1 原生执行器（`cpp/gfx906_executor.cpp`）

新增真实 stream/event/slot-map 执行器和 C ABI。计算站构建脚本现在同时编译 `gfx906_hip.cpp`、`gfx906_kernels.cpp`、`gfx906_executor.cpp`；`kernels.cpp` 额外导出 `si_hip_gfx906_grouped_q8_0_on_stream`，供执行器把 grouped 专家 GEMV 提交到非默认 compute stream。

- 执行器句柄 `si_hip_gfx906_executor_create(slots, tokens, top_k, rows, cols, experts, slot_stride_bytes, &handle)`；独立的非阻塞 `compute_stream` 与 `copy_stream`，最多 64 个可按 id 引用的事件。
- 设备侧权重槽池 `weight_slots`；slot-map 与 assignments 均按 generation 双缓冲（`[0]`/`[1]`）。异步上传接口：`upload_slot_async`、`upload_slot_map_async`、`upload_assignments_async`、`upload_x_async`；事件接口：`record_event`、`compute_wait_event`、`host_wait_event`、`elapsed_ms`；计算接口：`launch_grouped_on_map(map_index, repeat)`、`read_y`。
- 计算线只读 active generation 的 slot-map/assignments，并只在当前 pinned 槽上执行；预取线在 `copy_stream` 上写下一 generation 的槽、slot-map 和 assignments，不阻塞计算线。只有显式 `compute_wait_event(next_event)` 后，计算线才切换到下一 generation。

### 6.2 双线执行器自测（MI50 / gfx906，`executor_selftest`）

`si_hip_gfx906_executor_selftest_json` 在临时文件写 16 个合成 Q8_0 专家槽（4,456,448 B），以 **只读全文件 mmap + `hipHostRegister(read_only)`** 模拟 Nexus 全量映射宿主层，直接从映射地址向 GPU 异步上传，并与 CPU 双精度参考核对两代输出：

- 形态：`slots=16, active_slots=8, prefetch_slots=8, experts=32, tokens=4, top_k=8, rows=128, cols=2048`，`compute_repeat=80`。
- 精度：phase 1（generation 0，槽 0–7）max_abs_error **3.54e-6**；phase 2（generation 1，槽 8–15）max_abs_error **3.62e-6**（容差 2e-3）。
- 双线重叠：预取 2,228,224 B（8 槽 + map + assignments）耗时 **0.27984 ms**，有效带宽 **7.96 GB/s**；compute generation 0 耗时 **6.363 ms**；compute_start 到 prefetch_done 仍有 **0.129 ms** 未完成，`prefetch_overlapped_compute=true`；计算线在 generation 0 阶段未等待预取事件，且 phase 1 验证确认预取未污染 active 槽。
- 阶段切换：等待预取事件后切到 generation 1 的 slot-map/assignments，phase 2 验证通过；slot-map 与 assignments 双缓冲隔离有效。
- 归档：`docs/reports/GFX906_EXECUTOR_SELFTEST_20261227.json`。经 Clevis `backend-hip-gfx906.executor_selftest` 调用同样返回 `passed=true`。

### 6.3 qwen4-core 专家参数管理器增强

- **双线异步状态**：prefetch 上传进入 `Loading` 并登记到 `inflight_uploads(event_id, layer, expert, slot, generation, bytes, step, reason)`；`end_step` 不再把仍在途的 `Loading` 槽直接提升为 `Ready`，只有显式 `upload_complete`（单个 `event_id` 或全部）才将其提升为 `Ready`。`step()` 同步便利接口在 `end_step` 前模拟 copy 线全部完成。
- **跨步在途需求保护**：如果上一步仍在途的 prefetch 槽在本步被 `current_experts` 命中为需求槽，参数管理器不重复发 H2D，只把对应 `event_id` 记入 `LayerExpertStep.inflight_demand_waits`，由调度器加入该层 `KernelGroup.depends_on_events` 做计算侧等待，并将该槽 pin 为 `InUse`；后续迟到的 `upload_complete` 幂等返回 `already_completed=true`。
- **Nexus 全量映射模式**（`src/nexus_map.rs` + `ParamMemoryMode::{HostRamPinned,NexusFullMapped}`）：`nexus_map_attach` 对给定参数文件做只读全文件 `mmap`，校验非空/常规文件/页对齐，把 10,240 个 host 专家条目标记为 `NexusFullMapped`。参数状态上报 `host_tier_mapping="nexus_full_mapped"`、`host_mapped_file`、`host_mapped_bytes`、`host_mapped_experts=10240`、`host_pinned_experts=0`；`copy_ops.source_memory_mode` 与 H2D 计划源名切换为 `nexus.fullmap.expert.layer_X.expert_Y`；`nexus_map_detach` 卸载映射并恢复 `host_ram_pinned`。当前映射边界为“全文件 mmap 的宿主专家层”，具体 GGUF/Nexus manifest extent 偏移解析尚未接入，映射对象在 `Drop` 时 `munmap`。
- **新增 RPC**：`nexus_map_attach(path)`、`nexus_map_detach`、`upload_complete({event_id?})`；`step`/`begin_step` 响应新增 `host_tier_mapping`、`dual_line_mode`、`inflight_demand_waits` 等字段。
- 单元测试增至 **23 passed**：新增前缀上传保持 `Loading` 直到事件完成、跨步在途需求等待不重复搬运、Nexus 全量映射标记与 copy source、`mmap` 附件/清理等测试。

### 6.4 计算站 Clevis 端到端验证

- 安装更新后的 helper 与两个插件到 `/home/wpp/shallow-infra-runtime/`；`backend-hip-gfx906.executor_selftest` 返回 `passed=true`（1,255 B JSON，`host_register=read_only`）。
- `qwen4-core`：`reset` → `nexus_map_attach`（1 MiB 合成映射文件，返回 `page_aligned=true/read_only=true/mapped_bytes=1048576/host_experts_covered=10240`）→ `begin_step` 触发 2 个 prefetch（source=`nexus_full_mapped`，H2D 源为 `nexus.fullmap.expert.*`）→ 单个/全部 `upload_complete` 将槽置 `Ready` → 跨步测试“上一轮 prefetch 仍在途，下一轮被 demand 命中”：`demand_inflight_waits_total=1`、不新增 demand copy、layer 0 `KernelGroup.depends_on_events=[1,2,107]`、迟到完成幂等 → `nexus_map_detach` 后源恢复为 `host.expert.layer_0.expert_*`。
- 验证结束已停止 Clevis host；`rocm-smi --showpids` 无 KFD 进程，显存回到 482,975,744 B 空闲基线；`llama-server` 保持关闭。

### 6.5 当前边界与下一步

- qwen4-core 的 41 层 `KernelGroup` 计划目前仍由 `DryRunHipBridge` 校验，**尚未把每层计划自动翻译成执行器 C ABI 调用并提交真实 Qwen4 数值计算**；原生执行器已真实执行 grouped 专家 GEMV + 双线预取闭环。
- 尚未实现：把 Qwen4 逐层算子（QKV/RoPE、GDN conv、paged sparse attention、router/Softmax/top-k、SwiGLU/combine、MTP）接入同一 executor；KV/GDN state 在 HBM 的真实分配与流依赖；Nexus manifest extent 到实际 GGUF 专家偏移的解析；完整 CPU 专家预测 sidecar；pinned 大块 staging 受 `ulimit -l=8 MiB` 约束的 ring 方案。
