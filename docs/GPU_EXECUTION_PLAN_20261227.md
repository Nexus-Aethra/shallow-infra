# Shallow Infra GPU 执行链补齐方案（实施基线）

日期：2026-12-27
基线分支：`feat/qwen4-next`（当前提交 `20de937`，工作区 clean）
适用模型：Qwen4-35B-A3B（qwen4exp），30 层 GDN + 10 层 QSA + L40 MTP，MI50 16GB / gfx906。

## 1. 目标与硬约束

- 目标：把当前“只有量化 GEMV 在 GPU、其余算子回 CPU”的实现改成完整的 GPU 常驻推理链，支撑会话区分、page attention 和预测驱动专家缓存。
- 参数类数据与中间量数据分离：
  - ParameterStore：非专家权重、L40 权重、GPU 专家槽、host 专家 tier、PLE 大表。
  - SessionState：每会话 QSA KV 页表、indexer cache、30 层 GDN state、PLE history、MTP state。
- 热路径不允许每层/每 matvec H2D/D2H；输入输出激活常驻 HBM；只在 token 边界或 MTP verify block 边界做 host 同步。
- CPU 只保留：PLE 大表 hash 查表与行反量化、tokenizer、专家预测 sidecar、调度/page 元数据、采样控制与 Clevis 控制面。
- 不把 llama.cpp/llama-server 作为运行时，只可作为正确性/性能对照。llama-server 默认关闭，不能常开。
- `docs/SSH.md` 是敏感文件：禁止读取、复制、提交或在回复/报告中提及。
- 高速开发期统一最新 ABI/标准，不做旧接口兼容；所有新 RPC/插件改动遵守 Clevis HostApi v11 / ABI 6。
- 单台 MI50：多个 agent 可以并行写代码/编译，但 GPU 实际运行测试必须串行协调，避免显存争用。
- **显存口径（2026-12-27 紧急纠正）**：`rocm-smi --showmeminfo vram` 实测 `VRAM Total Memory (B): 17163091968` = **15.984 GiB（16GB 卡）**，空闲基线 `97353728 B`，可用约 **15.493 GiB**；`rocm-smi --showproductname` 的 “Radeon Instinct MI50 32GB” 是 ROCm 产品系列/SKU 误标，不代表实际显存。所有显存预算、expert cache slot 数、HBM 分配与验收（含既有 8 GiB expert 预算等）一律按 **16GB / 15.493 GiB 可用**口径并现场用 `hipMemGetInfo` / `rocm-smi --showmeminfo vram` 取值；禁止用 showproductname 的 32GB 字段推导。
- **禁止硬编码模型参数（2026-12-27 追加）**：GPU kernel / backend / op 封装 / session、page、expert 设施 / engine runner 的层数、hidden、head 数、KV/GQA 组数、head_dim、rope 参数、SSM(GDN) 头数/state dim/conv_k/group_count、专家数/top-k/FF、HC、PLE、MTP、Vocab、量化与布局 stride 一律从运行时 `si::ModelSpec` 与每次调用的 shape/stride 读取；通用代码中不得出现 Qwen4 专有常量（30/10/40 层、32/16/128/256/2048、256 专家等）。kernel 按运行时 shape/stride/grid 启动；只允许基于通用参数的模板特化/分档（如 head_dim 64/128/256）并保留通用 fallback，不得绑定 Qwen4 专有分支。
- **文件规范与拆分（2026-12-27 追加）**：按模块/职责拆分源码与头文件（device backend、quant gemm、float gemm、grouped moe、qsa indexer、qsa attention、gdn、vector fusion、ple、session/page、expert cache、predictor bridge、mtp 等各自独立文件），控制单文件体量（建议 ≤ 500–700 行，硬上限 ~900 行），禁止把大量 kernel 或集成逻辑堆进 `gfx906_kernels.cpp`、`gfx906_executor.cpp`、`qwen4.cpp` 等现有大文件；新增公共接口保持清晰命名和 include 边界。详见 `docs/GPU_WORK_CONVENTIONS_20261227.md`。

## 2. 现状基线（需要保持/替换的点）

- `engine/qwen4.cpp` 中 `matvec_raw()` 仅对上传的量化权重调用 `gpu_gemv()`；类型限 Q8_0/Q4_K/Q5_K/Q6_K，且权重需 `>=64 KiB`、不属于 `blk.40.*`/`_exps.weight`。
- `engine/gpu_hip.cpp::gpu_gemv()` 每次同步 `x H2D → kernel → y D2H`，激活不常驻 GPU；`engine/gpu.hpp` 仅暴露 GEMV 与异步拷贝。
- `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_kernels.cpp` 已有但未接入 engine 的 kernel：`si_hip_gfx906_rmsnorm_f32`、`swiglu_f32`、`gdn_step_f32`、grouped Q8_0 GEMV；executor ABI 也尚未被 engine 使用。
- 当前全部未迁 CPU 算子：QSA q/k norm/RoPE/KV append/indexer/attention/softmax/gather；GDN gate/conv/L2norm/delta update/gated RMSNorm；HC norm/mix/combine；PLE gate/conv；MoE router/top-k/combine/SwiGLU；MTP blk.40 全套；token embedding/输出前处理。

## 3. 目标架构与接口

### 3.1 DeviceBackend v2

统一由 `engine/gpu.hpp`（或新 `engine/device_backend.hpp`）暴露，底层实现继续放在 backend-hip 插件的 gfx906 helper，并可供 engine 静态/动态调用：

- 内存：`device_alloc/free`、`device_upload_async`、`device_copy_d2d_async`、`device_create_stream`、`event_record/wait/query`、workspace/arena 分配。
- 所有算子接口只接受 device pointer + shape/stride/dtype；禁止在算子内部隐式 H2D/D2H。
- 计算流与拷贝流分离；权重上传、专家槽装载、KV 页预取、router probs 回传走 copy stream，用 event 与 compute stream 建立依赖。
- 执行边界：`StepRunner` 在一个函数内 enqueue 整个 token（或 verify block）的 kernel 链，host 只在输入（token id / PLE embedding）和输出（token id / logprob）边界同步。

### 3.2 参数与状态

- `ResidentParams`：全部非专家权重 + L40 权重（含 BF16/F32 小张量）上传 HBM；总预算约 3.1 GiB。
- `ExpertCache`：固定 GPU 槽位池 + device `slot_map[layer][256]` / assignments 双缓冲；L0–L39 host 专家 tier 约 19.92 GiB；异步预取、不默认 CPU expert 计算。
- `SessionManager` / `SessionState`：
  - QSA KV：逻辑页 16 token；host 冷页池 + 共享 HBM 活跃页/预取池；device block table。
  - Indexer：每层 raw 尾块 + pooled keys；8K 可 FP16，400K 支持 INT8/FP8 量化候选并做召回对拍。
  - GDN：30 层 recurrent `[32][128][128]` FP32 + conv history 常驻 HBM（每会话约 63 MiB）；MTP verify 用双缓冲/COW state。
  - PLE ngram/conv history、L40 私有 QSA KV/indexer 均按 session 保存。

### 3.3 必补 GPU kernel 家族

1. **量化 GEMV / GEMM / grouped expert**：Q8_0/Q4_K/Q5_K/Q6_K；decode M=1，prefill/verify M>1（M=4/16/32）；BF16/F32 matvec。
2. **QSA indexer**：idx_q/idx_k 投影、RMSNorm、RoPE、pool、score、GPU top-k、cell 展开。
3. **QSA paged attention**：decode / chunk prefill / MTP verify，GQA、causal/draft mask、online softmax、PV、output gate、KV append/page 写入。
4. **GDN 融合**：conv1d + SiLU + L2 norm + beta/alpha/gate + delta-rule state update + gated RMSNorm；支持 chunk 内 T token 扫描。
5. **向量/融合**：RMSNorm、HC mix/combine、residual、SwiGLU、router + top-k、MoE combine、PLE gate/conv/投影（PLE 大表查表除外）。
6. **MTP**：L40 QSA/MoE/nextn 投影、批量 verify attention/GEMM、GPU argmax/接受判断、tentative KV/state 提交回滚。
7. **预测桥**：GPU router probs 异步写入共享 ring；CPU sidecar 流式消费并返回候选；slot map 预取。

### 3.4 通用配置：ModelSpec / ModelConfig（2026-12-27 追加）

- `engine/model_spec.hpp` 定义与模型无关的 `ModelSpec`：`n_layers / hidden / vocab_size / rms_eps / rope{dim,base}`、`AttentionSpec`（n_heads、n_kv_heads、head_dim、output_gate、indexer{heads,head_dim,top_k,compress_ratio}、page_tokens、kv_dtype）、`RecurrentSpec`（n_v_heads、n_k_heads、head_dim、state_dim、conv_k、group_count、gated_norm）、`HcSpec{count,low_rank}`、`MoeSpec{n_experts,top_k,expert_ff,shared_expert,shared_ff}`、`PleSpec`、`MtpSpec{n_blocks,first_block,eh_proj_streams}`、`QuantLayout{weight_type,activation_dtype,kv_dtype,row_alignment}` 与逐层 `layers[]`（`LayerSpec{kind: recurrent|attention|mtp, 可选逐层覆盖 n_heads/n_kv_heads/head_dim/indexer_*/compress_ratio/n_v_heads/n_k_heads/state_dim/conv_k/moe_top_k/expert_ff, indexer, has_moe, has_ple}`，覆盖值 -1 表示继承模型默认）。
- 配置导入：`load_model_spec_file(path)` / `parse_model_spec_json(text)`（`engine/model_spec.cpp`，严格 JSON 子集解析，未知键报错）；`validate_model_spec()` 校验维度一致性（GQA 整除、rope 偶数且 ≤ head_dim、indexer top_k/compress_ratio、PLE/MTP/quant 合法性等）；`resolved_attention()/resolved_recurrent()/resolved_moe_top_k()/resolved_expert_ff()/resolved_has_moe()/resolved_indexer()` 得到逐层生效配置。
- preset：`configs/qwen4-35b-a3b.json`（Qwen4 参数，40 层=30 recurrent + 10 attention@3,7,…,39，PLE@1，MTP blk.40）；`configs/tiny-synth.json`（非 Qwen4 合成小模型：6 层、hidden 192、head_dim 64/32、state_dim 24、conv_k 3、indexer_heads 2/dim 48/kpool 3/top_k 48、experts 12/top3/ff 96、hc 2/16、无 PLE、含逐层覆盖与 dense FFN 层）。其他模型只需新增 config（及必要的家族张量名 adapter）。
- 消费规则：GPU backend / 全部 kernel 封装 / session-page-expert 基础设施 / GPU runner 必须从 `ModelSpec`（或其 `resolved_*` 结果）取 shape；kernel 以运行时 dims/stride/grid 启动，C ABI 统一 `int si_hip_gfx906_<topic>_<op>(void * stream, ... device pointers + dims/stride ...)`。
- 测试要求：每个工作包的单测同时覆盖 Qwen4 参数与 `configs/tiny-synth.json`（或等价非 Qwen4 合成参数），证明动态适配；`engine/tests/test_model_spec.cpp` 作为配置加载/校验/逐层解析的基线单测。
- 说明：旧 CPU 参考路径 `qwen4.cpp` 内部仍有 Qwen4 特化逻辑（作为正确性 oracle 保留）；GPU 执行链（本计划改造范围）不得新增任何模型硬编码，`ModelSpec` 是 GPU 侧唯一配置来源，并按 GGUF 元数据校验一致性。

### 3.5 统一显存管理器（`shallow-infra-memory` 独立库，冻结）

显存管理按“统一显存管理器”执行，并收紧为**独立模型无关、后端无关 memory 模块库，但不新增 Clevis 插件**（详见 `docs/GPU_VRAM_MANAGER_20261227.md`）：
- **独立库 `shallow-infra-memory`**：顶层 `memory/`（`include/shallow_infra/memory/{types,backend,vram_manager}.hpp`、`src/vram_manager.cpp`、`tests/`、`build_memory.sh` → `libshallow_infra_memory.a`），namespace `si::memory`。含 VramManager 所有权账本、pool/slab、Block/Lease/generation、迁移 ticket、配额/统计、状态机；**只依赖抽象 `IMemoryBackend`（alloc/free/copy/event/mem_info）与 `PoolSpec`/`StateLayout` 描述**，不含 Qwen4 常量、不含 HIP 头。
- **后端可替换**：`shallow-infra-backend-hip-gfx906` 在 `gfx906_memory.cpp` 中实现 `IMemoryBackend`（导出 C 工厂 `si_hip_gfx906_memory_backend()`，并实现 `gfx906_memory_abi.h` 的 mem_*/stream_*/event_* 底层 C ABI）；换卡只需新增/替换 backend 实现，memory 库与模型插件不变。engine `gpu_hip.cpp` 只做薄封装（无 hip* 运行时调用）；其它模块禁止直接 `hipMalloc/hipFree`。
- **模型侧只提供配置**：ModelConfig/StateLayout（`configs/qwen4-35b-a3b.json` 为 Qwen4 preset，`configs/tiny-synth.json` 为合成非 Qwen4 测试配置）；`shallow-infra-qwen4-core`、未来其它模型插件与 standalone engine 都链接同一 `libshallow_infra_memory.a`，共享 `EngineRuntime` 持有的 manager 句柄/lease id（`engine/build_engine.sh`、`plugins/shallow-infra-qwen4-core/build_clevis_plugin.sh` 已接入）。Session/Expert/KV 策略只在 engine/模型适配层，后端插件模型无关。
- **bundle 仍只有现有两个 Clevis 插件**，不新增第三个；独立库是同进程直接调用、零 RPC、零热路径开销；若未来独立部署成插件只做控制面服务，不接管热路径。
- 启动按 `ModelSpec` + 实测 **16GB 口径** HBM 预算（总 17163091968 B = 15.984 GiB，可用约 15.493 GiB，`IMemoryBackend::memory_info()`/`hipMemGetInfo`/`rocm-smi --showmeminfo vram` 取值，禁止 showproductname 32GB 误标）预分配池：StaticWeights、ExpertSlotPool、KVCachePages、RecurrentStateSlots、IndexerCache、WorkspaceActivations、SpeculativeState、UploadStaging、TestScratch。
- 数据面直连：热路径只传 `lease.ptr`（device ptr+offset+size），kernel 直读，无每 token/每层分配，无管理器 RPC；控制面 host 侧元数据/tag/配额/延迟回收，alloc/free 只在 session 创建、页分配、专家装载等低频点。

### 3.6 迁移 / Residency / 置换（内存↔显存、分页 KV、专家置换）

- **统一所有权/账本**：VramManager 负责 HBM 物理池与迁移记账；`HostBacking` 契约（策略模块实现）负责 host 状态页/host expert tier；上层 ExpertSlotManager/PageManager/SessionManager 做预取/淘汰策略。
- **Residency 状态机**：`FREE / RESERVED / LOADING / READY / ACTIVE / PINNED / EVICTING / SPILLING`，lease 携带 owner/purpose/session_id/layer/block_id|expert_id/generation/refcount/dirty/event-fence。`PINNED`/`ACTIVE` 不可 spill/release；`LOADING`/`SPILLING` 在 `poll_transitions(event_ready)` 时完成；spill 完成清 dirty；rollback 丢弃脏页不写回。
- **迁移 API**：`begin_load(id, event)`（异步 H2D）、`begin_spill(id, event)`（D2H 回写，仅可变状态 KV/GDN/indexer；不可变专家参数可 `release_after` 直接 drop 后按需重载）、`release/release_after(fence)`（retire_after_event 防 UAF）、`pin/unpin`、`commit_speculative`/`rollback_speculative`（commit/rollback generation）、查询/统计（`residency/is_dirty/generation/refcount/state_counts`）。内核热路径只拿 resident device ptr，不做每 token 迁移调用。
- **分页 KV**：逻辑页 `page_tokens`(16) vs HBM 活跃页池（`QsaKvPages` FixedSlot）+ host cold tier；页有 dirty/ref/lease/COW；MTP tentative 页可 commit/rollback（回滚不写脏页）；block_table 双缓冲更新与 copy event 排序（`gpu_event_wait_compute`）。
- **专家置换**：host expert tier 为 canonical，GPU slot 可淘汰丢弃；按 device `slot_map` + 预取异步装载；ACTIVE/PINNED 不可淘汰；evict/reload 用 `expert_id+generation` 判失效。
- **GDN/indexer 状态**：按 session/generation 支持 spill/resume 与 MTP double-buffer；**冷 indexer 跨 PCIe 扫描有性能风险，策略优先保持活跃长上下文 indexer 常驻 HBM**，禁止热路径逐页迁移 indexer。
- **排序**：所有迁移走 copy stream + event 与 compute stream 排序；回写/回收用 `release_after(lease, compute_marker/event)` 防 UAF。
- **验收追加**：session 释放无泄漏；MTP rollback 无脏页；页面置换（spill→release→reload）正确性；专家 eviction 与重载一致性；状态机负路径（PINNED/ACTIVE 拒绝 spill、fence 未就绪不 reap、超预算 init 零分配）。
- 契约单测（CPU，无需 GPU）：`bash memory/tests/run_tests.sh` → `test_vram_manager: OK (59 checks)`（含 StateLayout→PoolSpec/init_from_layout）、`test_vram_residency: OK (55 checks)`（LOADING/READY/ACTIVE/PINNED/SPILLING/EVICTING、commit/rollback、evict+reload、state_counts、shutdown 无泄漏）。

## 4. 并行工作包与文件所有权

多个 agent 使用独立 worktree/分支开发（见 `docs/GPU_WORK_CONVENTIONS_20261227.md` §2：`gpu/w1-device-gemm`@`/home/wpp/si-wt/w1`、`gpu/w2-qsa`@`w2`、`gpu/w3-gdn-vec`@`w3`、`gpu/w4-session-expert`@`w4`、`gpu/w5-integration`@`w5`），按以下边界避免相互覆盖；由 OrganizerAgent 负责接口冻结（`engine/gpu.hpp` v2、`engine/model_spec.hpp`）、合并到 `gpu/execution-chain`、集成测试。

- **W1 DeviceBackend + GEMM/GEMV + grouped MoE GEMM**
  - 文件：`engine/gpu.hpp`、`engine/gpu_hip.cpp`（设备层）、`engine/gpu_matmul*.cpp`；新 kernel 文件 `plugins/.../cpp/gfx906_gemm*.cpp`、`gfx906_float_gemm*.cpp`、`gfx906_moe_grouped*.cpp` 及对应 `*_abi.h`（不向 `gfx906_kernels.cpp` 追加新 kernel）；测试 `engine/tests/test_device_backend.cpp`、`test_gemm_*.cpp`、`test_moe_grouped.cpp`。
  - 交付：实现冻结的 `gpu.hpp` v2（device buffer/stream/event/workspace/stats）；`gpu_matmul` 支持 Q8_0/Q4_K/Q5_K/Q6_K 与 BF16/F32/F16（含 IQ4_NL 可选），m==1 GEMV 与 m>1 GEMM（M=4/16/32）；`gpu_moe_grouped`（gate/up/down 连续 slot pool + slot_map 间接 + token routing，SwiGLU 融合）；所有入口 device pointer、compute stream 异步、无 host 同步；匹配现有 CPU oracle 数值；非 Qwen4 合成 shape（如 head_dim/experts/top-k 取 tiny-synth 值）测试通过。
- **W2 QSA indexer + paged attention**
  - 文件：新 `engine/gpu_qsa_indexer.*`、`engine/gpu_qsa_attention.*`（+ `gpu_qsa_common.hpp`）；kernel 源 `plugins/.../cpp/gfx906_qsa_indexer.cpp`、`gfx906_qsa_attention.cpp` 与 `gfx906_qsa_*_abi.h`；单测 `engine/tests/test_gpu_qsa_*.cpp`。`engine/qsa_indexer.hpp` 仅 include/参考，不改 `qwen4.cpp`。
  - 交付：indexer GPU（idx_q/idx_k 投影走 `gpu_matmul`、RMSNorm、partial RoPE、kpool 池化、score、GPU top-k/排序稳定 tie-break、cell 展开、尾块恒保留）；paged attention（逻辑页 page_tokens、host 页池↔HBM 活跃页/device block table、decode/chunk-prefill/MTP verify 多 query 版本、GQA、causal/draft mask、online softmax、PV、output gate、KV append 写入页）；全部 dims 从 `AttentionSpec`/运行时参数读取；CPU oracle 对拍（含 tiny-synth 参数与 Qwen4 参数、非 2 的幂 tail、n>top_k 池选择、多页）；device block table/cell 映射自测。
- **W3 GDN + 向量/HC/PLE/MoE 融合算子**
  - 文件：新 `engine/gpu_gdn_*`、`engine/gpu_vec_*`、`engine/gpu_moe_*`（router/top-k/combine/shared expert）、`engine/gpu_ple_*`；kernel 源 `plugins/.../cpp/gfx906_gdn*.cpp`、`gfx906_vec*.cpp`、`gfx906_moe_*.cpp`、`gfx906_ple*.cpp` 与对应 `*_abi.h`；单测 `engine/tests/test_gpu_gdn*.cpp`、`test_gpu_vec*.cpp`、`test_gpu_moe*.cpp`、`test_gpu_ple*.cpp`；不改 `qwen4.cpp`。
  - 交付：GDN chunk state update（conv1d+SiLU+beta/alpha gate+L2 norm+delta-rule state update+gated RMSNorm，支持 T-token chunk 扫描与任意 state_dim/head_dim/conv_k/group_count）；device-pointer RMSNorm/SwiGLU/residual/HC norm/mix/combine/L2norm/rope/gated RMSNorm；MoE router matmul→softmax→top-k→renorm、GPU top-k/argmax、MoE combine、shared expert SwiGLU+gate、router probs 异步回写接口；PLE gate/conv/投影（大表 hash 查表与行反量化留 CPU）；全部 dims 运行时参数 + tiny-synth 参数测试。
- **W4 Session/Page/Expert/Predictor 基础设施**
  - 文件：新 `engine/session_state.*`、`engine/page_manager.*`、`engine/expert_cache.*`、`engine/predictor_bridge.*`（+ 必要时 `kv_page_store.*`）；单测 `engine/tests/test_session_*.cpp`、`test_page_manager.cpp`、`test_expert_cache.cpp`、`test_predictor_bridge.cpp`；不改 `expert_slot_manager.hpp`、不写 `gpu_hip.cpp`（按 `gpu.hpp` 接口声明对接）。
  - 交付：参数化 `SessionManager/SessionState`（每会话 QSA KV 页表、indexer cache、recurrent state、PLE history、MTP state；层数/头数/state_dim/page_tokens 全部来自 `ModelSpec`）；PageManager（逻辑页 16/可配 token、host 冷页池 + 共享 HBM 活跃页/预取池、device block table、配额/回收/异步页搬运请求）；ExpertCache（按层连续 slot 池，布局与 `gpu.hpp` `GpuMoeGroupedArgs` 契约一致；device slot_map/assignments 双缓冲；异步预取；状态机参数化 num_layers/num_experts/slots）；predictor bridge（GPU router probs 异步写入共享 ring，CPU sidecar 流式消费返回候选，slot map 预取；文件/管道/mock 三种来源，统计字段）。全部纯 CPU 逻辑单测（含 tiny-synth 非 Qwen4 参数）；NexusDB adapter 只留接口，不阻塞本阶段。
- **W5 Engine 集成 + MTP + Clevis 插件/E2E（wave 2，待 W1–W4 合并后）**
  - 文件：新 `engine/gpu_runner*`（按职责拆分 `gpu_runner.hpp`、`gpu_runner_session.cpp`、`gpu_runner_layer_gdn.cpp`、`gpu_runner_layer_qsa.cpp`、`gpu_runner_layer_moe.cpp`、`gpu_runner_mtp.cpp`、`gpu_runner_model.cpp` 等）、`engine/qwen4.cpp` 仅薄接入、`engine/qwen4.hpp`、`engine/main.cpp`、`plugins/shallow-infra-qwen4-core/`、验收脚本。
  - 交付：把 W1–W4 接入 `--gpu` 热路径（激活常驻 HBM、整 token kernel 链 enqueue、token 边界唯一 host 同步）；`SessionState` 替代当前 engine 单序列状态（保留 CPU 参考路径逐 token 一致）；MTP GPU verify/COW 快照回滚（参数化 MTP 层数）；插件 RPC 支持 session/MTP 控制；standalone/embedded E2E；性能报告（TPS、逐算子 breakdown、H2D/D2H 与 host sync 计数）。
- **W6 独立审核与回归**
  - 不写主实现，负责审查接口、ABI、数值、内存预算、并发/session 隔离、测试门禁、动态适配与防硬编码、文件规模与组织；发现问题退回对应开发 agent 修复后复审。

## 5. 分阶段验收 Gate

- **M0**：DeviceBackend 持久化执行打通；16-token greedy 与 CPU oracle 逐 token 一致；层内 H2D/D2H=0、每 token host 同步 ≤1。配置驱动基线：`test_model_spec` 通过（Qwen4 preset + 非 Qwen4 `configs/tiny-synth.json`），每个工作包单测均含非 Qwen4 合成参数用例。
- **M1**：GDN/向量/PLE/MoE 算子 GPU 化；SessionState 基础；输出一致、session 隔离、无每层 host 激活拷贝。
- **M2**：QSA paged decode/prefill/verify + indexer GPU + KV 页管理；2K/4096/8K 对拍，cell Jaccard/logits 达标；400K indexer INT8 压力/召回评估。
- **M3**：预测专家流式 bridge + device slot map + 连续 GPU 执行；关闭默认 CPU expert fallback；TPS 与逐算子 breakdown 对比基线。
- **M4**：MTP GPU verify/rollback + Clevis RPC/E2E；standalone/embedded 共用 EngineRuntime；按实测 accepted tokens/s 决定默认开关。
- 统一门禁：所有新/改文件符合文件规范（按模块拆分、单文件不超标、未向既有大文件堆叠新逻辑）；通用 GPU 代码零模型硬编码（W6 审核确认）。

统一测试约束：每次 GPU 测试结束后确认无 `clevis-host/worker`、无引擎进程、8080 未监听、`rocm-smi --showpids` 无残留；不启动 llama-server。构建：`cd engine && ./build_engine.sh`（运行时先 `source /home/wpp/shallow-infra-p0/env.sh`）。