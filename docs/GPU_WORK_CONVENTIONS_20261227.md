# Shallow Infra GPU 执行链 — 并行开发约定（W1–W6 共用）

日期：2026-12-27
集成分支：`gpu/execution-chain`（基线 `feat/qwen4-next` @ `20de937`）
设计基线：`docs/GPU_EXECUTION_PLAN_20261227.md`（含 §3.4 ModelSpec 规范；本文件是其操作手册）

> 所有开发与审核子 agent 开工前必须先读本文件与 `docs/GPU_EXECUTION_PLAN_20261227.md`。
> 本文件与工作树内的基线代码冲突时，以本文件 + `engine/gpu.hpp` + `engine/model_spec.hpp` 为准，并在汇报里指出冲突。

> **显存口径（2026-12-27 紧急纠正，所有 agent 必须遵守）**：本机 MI50 实测 `rocm-smi --showmeminfo vram`：`VRAM Total Memory (B): 17163091968` = **15.984 GiB 总显存（16GB 卡）**，空闲基线 `97353728 B`（≈92.8 MiB），可用约 **15.493 GiB**。`rocm-smi --showproductname` 的 `Card Series: Vega 20 [Radeon Pro VII/Radeon Instinct MI50 32GB]` 是 ROCm 产品系列/SKU 字符串误标，**不代表实际显存**。一切显存预算、slot 数量、expert cache 预算、HBM 分配、测试 buffer 上限与验收数字必须按 16GB / 15.493 GiB 可用口径，通过 `rocm-smi --showmeminfo vram` 或 `hipMemGetInfo()` 现场取值；禁止引用 showproductname 的 32GB 字段作为依据。若代码/报告已按 32GB 推导，必须撤回并修正。

## 0. 统一显存管理器（独立库 `shallow-infra-memory`，2026-12-27 用户决定，强制）

详细设计与冻结接口见 **`docs/GPU_VRAM_MANAGER_20261227.md`**、`memory/include/shallow_infra/memory/{types,backend,vram_manager}.hpp`、`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory_abi.h`（namespace `si::memory`）：
- **独立模型无关、后端无关 memory 库 `shallow-infra-memory`**：顶层 `memory/`（`libshallow_infra_memory.a`，`memory/build_memory.sh`，测试 `bash memory/tests/run_tests.sh`），只依赖抽象 `IMemoryBackend`（alloc/free/copy/event/mem_info）与 `PoolSpec`/`StateLayout`；不含 Qwen4 常量、不含 HIP 头。standalone engine、`shallow-infra-qwen4-core` 与未来模型插件都链接同一库，共享 `EngineRuntime` 持有的 manager 句柄；**不新增第三个 Clevis 插件**，bundle 仍只有现有两个插件；同进程直调零 RPC，若未来独立部署成插件只做控制面服务。
- **后端可替换**：`shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp` 实现 `IMemoryBackend`（C 工厂 `si_hip_gfx906_memory_backend()`）+ `gfx906_memory_abi.h` 的 mem_*/stream_*/event_* C ABI；**只有它允许 `hipMalloc/hipFree/hipHostMalloc/hipHostFree/hipMemGetInfo` 及 hip 流/事件/拷贝调用**；换卡只换 backend 实现。`engine/gpu_hip.cpp` 只做薄封装（无 hip* 运行时调用/不 include HIP 头）；模块/内核/测试不得直接 hip 分配，只能用 `VramManager` lease。
- 模型侧只提供 ModelConfig/StateLayout（`configs/qwen4-35b-a3b.json`、`configs/tiny-synth.json`）；Session/Expert/KV 策略只在 engine/模型适配层，后端插件模型无关。
- 启动按 `ModelSpec` + 实测 16GB HBM 预算（总 15.984 GiB / 可用约 15.493 GiB，`IMemoryBackend::memory_info()`/`hipMemGetInfo`；禁止 showproductname 32GB 误标）预分配池（StaticWeights / ExpertSlotPool / KVCachePages / RecurrentStateSlots / IndexerCache / WorkspaceActivations / SpeculativeState / UploadStaging / TestScratch）；热路径只传 `lease.ptr`，无每 token/每层分配、无管理器 RPC。
- 生命周期/迁移：`retain/release/release_after(fence)/poll_reap`、`pin/unpin`、`generation`；Residency：`FREE/RESERVED/LOADING/READY/ACTIVE/PINNED/EVICTING/SPILLING`，`begin_load/begin_spill/poll_transitions/commit_speculative/rollback_speculative`；`HostBacking` 管 host 页/host expert tier；ACTIVE/PINNED 不可淘汰；所有迁移走 copy stream + event 与 compute stream 排序；冷 indexer 跨 PCIe 扫描有风险，优先保持活跃长上下文 indexer 常驻。VramManager 管物理池/配额/生命周期/统计/迁移记账；淘汰与预取策略归 ExpertSlotManager/ExpertCache、PageManager、SessionManager。
- W1：实现 `plugins/.../cpp/gfx906_memory.cpp`（`IMemoryBackend` + 工厂 + ABI 全部函数）；`gpu_hip.cpp` 改为薄封装 C ABI（`#include "gfx906_memory_abi.h"`，无 hip* 调用）；`gpu_alloc/gpu_free/gpu_upload` 走 `VramManager`；`gpu_create_hip` 在 VramManager 未初始化时用 `si_hip_gfx906_memory_backend()->memory_info()` 按 16GB 口径初始化最小计划。
- W4：真实 GPU 路径的 `ICopyBackend` / SessionManager / PageManager / ExpertCache 的 device alloc/free 走 `si::memory::VramManager` lease/状态机（mock CPU 后端例外）；实现 `HostBacking`（host 页/host expert tier）与迁移验收测试；池推导用 `StateLayout`/`PoolSpec`（`memory_plan_builder` 或等价，输出 `si::memory::StateLayout`/`PoolSpec`）。

## 1. 硬约束（不可违反）

1. **禁止硬编码模型参数**：层数 / hidden / heads / KV heads / head_dim / rope / SSM(GDN) 头数 / state dim / conv_k / group_count / 专家数 / top-k / FF / HC / PLE / MTP / vocab / 量化类型与 stride **全部**从运行时 `si::ModelSpec`（`engine/model_spec.hpp`，配置 `configs/qwen4-35b-a3b.json`）与每次调用的 shape/stride 参数读取。通用代码（kernel、backend、op wrapper、session/page/expert 设施、runner）里不得出现 Qwen4 的 30/10/40 层、2048 hidden、16/2/256/128 heads、256 专家/8 top-k/512 FF、hc 4/256 等常量；`constexpr`/`#define` 硬编码一律不允许。仅允许基于**通用参数**的模板特化/分档（如 head_dim 64/128/256 分档或 warp 级归约档位）且必须保留通用 fallback，不能绑定具体模型分支。
2. **测试必须覆盖非 Qwen4 合成配置**：每个包的单测至少用 `configs/tiny-synth.json`（或自造的、尺寸与 Qwen4 全不相同的合成参数，如 hidden=192、head_dim=64/32、experts=12/top3/ff=96、conv_k=3 等）跑通核心算子，证明动态适配成立；同时用 Qwen4 参数校验数值。
3. **文件规范与拆分**（用户追加要求）：按模块/职责拆文件与控制单文件体量；**不要**把大量 kernel/集成逻辑追加进现有大文件 `gfx906_kernels.cpp`（1306 行）、`gfx906_executor.cpp`（753 行）、`qwen4.cpp`（1899 行）。新代码放新文件（命名见 §4），单文件建议 ≤ 500–700 行（硬上限 ~900 行，超出必须再拆）；头文件只放接口与内联小工具；公共接口命名清晰、include 边界干净（kernel ABI 头放 `plugins/shallow-infra-backend-hip-gfx906/cpp/`，engine 侧头放 `engine/`）。审核 agent 会检查文件规模与组织。
4. **热路径零逐层 H2D/D2H**：DeviceBackend 与所有 op wrapper 只接受 device pointer + 运行时 shape/stride；禁止算子内部隐式 H2D/D2H 或 host 同步。输入/输出激活常驻 HBM，只在 token / MTP verify block 边界同步（`gpu_compute_sync` / `gpu_event_sync`）。
5. **不把 llama.cpp/llama-server 作为运行时**：llama-server 默认关闭，**任何 agent 都不得启动它**（测试不得依赖 8080）。
6. **敏感文件**：`docs/SSH.md` 禁止读取、复制、提交或提及。
7. **单台 MI50 串行占用**：GPU 实测必须用共享锁包裹（§3.3）。CPU 单测/编译不需要锁。W1–W4 **不要**加载 33GB 全模型（不做全模型引擎运行；那是 W5/Organizer 串行完成的事）；单测显存占用应 < 4 GiB、CPU 内存 < 16 GiB。
8. **清理**：每次 GPU 测试结束后确认 `rocm-smi --showpids` 无 KFD 进程、无残留引擎/host 进程、8080 未监听（只能确认，不能去启动/停止别的 agent 的进程）。
9. **不做旧接口兼容**：统一新 ABI（Clevis HostApi v11 / ABI 6 仅在被触及时适用；本任务主要改 engine/plugin helper）。不要保留 v1 `gpu_gemv(host ptr)` 旧签名。
10. **只改自己分支和 worktree**：不要写其他 worktree / 主仓 `/home/wpp/shallow-infra`（它被 Organizer 用作集成分支）。不 push，不切分支，不 rebase 别人的分支。

## 2. 工作树与分支

| 包 | 分支 | worktree | 负责范围 |
|---|---|---|---|
| W1 | `gpu/w1-device-gemm` | `/home/wpp/si-wt/w1` | DeviceBackend v2 + 量化/浮点 GEMV/GEMM + grouped MoE GEMM |
| W2 | `gpu/w2-qsa` | `/home/wpp/si-wt/w2` | QSA indexer + paged attention（decode/prefill/verify/GQA/causal/gate/KV append/top-k） |
| W3 | `gpu/w3-gdn-vec` | `/home/wpp/si-wt/w3` | GDN 融合 + 向量/HC/PLE/MoE router/combine 算子 |
| W4 | `gpu/w4-session-expert` | `/home/wpp/si-wt/w4` | SessionState / PageManager / ExpertCache / predictor bridge |
| W5 | `gpu/w5-integration` | `/home/wpp/si-wt/w5` | 引擎集成（wave 2）+ MTP GPU verify/COW + clevis 插件 RPC + E2E |
| W6 | 只读 | — | 独立审核/回归（不写主实现） |

所有 worktree 从 `gpu/execution-chain` 同一基线提交切出；完成后 commit 到自己的分支，由 Organizer 合并到 `gpu/execution-chain`。

## 3. 构建与测试

### 3.1 构建 helper（gfx906 kernel 库，自动编译 `cpp/gfx906_*.cpp`）

```bash
cd <worktree> && bash plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh
# 产物：<worktree>/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906/libshallow_infra_hip_gfx906.so
```

### 3.2 构建 engine（自动编译 `engine/*.cpp`，并优先链接本 worktree 的 helper）

```bash
cd <worktree>/engine && bash build_engine.sh
# 产物：<worktree>/build/shallow-infra-engine
```

注意：`gpu.hpp` 已冻结为 v2（device-pointer API），基线里旧 `qwen4.cpp` 尚未适配，所以在 W5 合并前 `build_engine.sh` 会因 `qwen4.cpp` 失败（属预期）。各包验证自己的模块请用独立单测（下条），不要改 `qwen4.cpp`（W5 专属）。

### 3.3 单测编译模式与 GPU 锁

```bash
source /home/wpp/shallow-infra-p0/env.sh
HIP=../plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906
# 纯 C++ 引擎侧单测（链接 helper + 已编译的 gpu_hip.o）：
hipcc -O3 -fPIC -std=c++17 -I. -I../plugins/shallow-infra-backend-hip-gfx906/cpp -c gpu_hip.cpp -o /tmp/<pkg>_gpu_hip.o
g++ -O2 -std=c++17 -Wall -Wextra -I. -I../plugins/shallow-infra-backend-hip-gfx906/cpp \
    tests/test_xxx.cpp /tmp/<pkg>_gpu_hip.o <包内 engine/*.cpp> \
    -L"$HIP" -lshallow_infra_hip_gfx906 -L"$ROCM_PATH/lib" -lamdhip64 \
    -Wl,-rpath,"$PWD/$HIP" -Wl,-rpath,"$ROCM_PATH/lib" -o /tmp/<pkg>_test_xxx
# 只跑 GPU 的测试必须持共享锁（串行，避免显存争用）：
flock -w 3600 /home/wpp/si-wt/.gpu_test.lock /tmp/<pkg>_test_xxx
# 复合命令：flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c 'cmd1 && cmd2'
```

- 建议每个包提供 `engine/tests/run_<pkg>_tests.sh`（自动构建 + `flock` 运行 + 结束后检查 `rocm-smi --showpids`）。
- 测试必须在**临时/自建缓冲区**上做，不写共享 `/tmp` 固定文件名（用 `mktemp -d` 或包前缀）。
- 测试后检查：`pgrep -a -x shallow-infra-engine`（应无）、`rocm-smi --showpids`（应无 KFD）、`ss -ltnp | grep :8080`（应无）。
- 复现环境：`source /home/wpp/shallow-infra-p0/env.sh`（ROCM_PATH/hipcc/rocm-smi）。

## 4. 冻结接口与命名/文件所有权

### 4.1 冻结契约

- `engine/gpu.hpp`（DeviceBackend v2）：lifecycle / streams / device memory / async copy + events / workspace arena / `gpu_matmul` / `gpu_moe_grouped` / `gpu_stats`。**W1 是该文件 owner**，只允许追加/修正注释与签名细节，不得破坏已列语义；W2/W3/W4/W5 只读，需要新接口时找 Organizer 或在自己头文件里包一层。
- `engine/model_spec.hpp`：`ModelSpec` / `LayerSpec` / 各子 spec / `load_model_spec_file` / `resolved_*` 辅助。只读；缺字段可向 Organizer 申请追加（不要各自在包内复制常量）。
- Kernel C ABI 约定：`extern "C"` 导出，名字 `si_hip_gfx906_<topic>_<op>`（如 `si_hip_gfx906_qsa_attn_decode_f32`、`si_hip_gfx906_gdn_step_f32`）；**第一个参数统一为 `void * stream`**（hipStream_t，来自 `gpu_compute_stream(h)`）；其余全部 device pointer + 运行时 dims/stride；返回 `int`（0 成功，负错误码）；launch 后不 `hipDeviceSynchronize`/`hipStreamSynchronize`。ABI 头放 `plugins/shallow-infra-backend-hip-gfx906/cpp/`（`gfx906_<topic>_abi.h`），engine 侧 wrapper 与 kernel 源共用同一头。
- 每个包向外提供的 engine 头文件（`engine/gpu_<topic>.hpp`）必须带完整注释：参数含义、shape/stride 约定、dtype、residency 前提、是否异步、错误处理；并由该包的 CPU oracle 单测覆盖。

### 4.2 文件所有权（禁止越界写别人的文件）

**W1**：`engine/gpu.hpp`、`engine/gpu_hip.cpp`、`engine/gpu_matmul*.cpp`、`plugins/.../cpp/gfx906_gemm*.cpp/.h`、`gfx906_moe_grouped*.cpp/.h`、`gfx906_float_gemm*.cpp/.h`、`engine/tests/test_device_backend.cpp`、`engine/tests/test_gemm_*.cpp`、`engine/tests/test_moe_grouped.cpp`、`docs/reports/W1_DEVICE_GEMM_20261227.md`。
允许在必要时最小化修改 `gfx906_kernels.cpp` 仅为 stream 化已有 4 个 GEMV 入口（≤ 20 行），新 kernel 一律新文件。

**W2**：`engine/gpu_qsa_*.hpp/.cpp`（建议 `gpu_qsa_indexer.*`、`gpu_qsa_attention.*`、`gpu_qsa_common.hpp`）、`plugins/.../cpp/gfx906_qsa_*.cpp/.h`、`engine/tests/test_gpu_qsa_*.cpp`、`engine/tests/run_w2_tests.sh`、`docs/reports/W2_QSA_GPU_20261227.md`。不改 `qsa_indexer.hpp`（可 include）；不改 `gpu_hip.cpp`。

**W3**：`engine/gpu_gdn_*.hpp/.cpp`、`engine/gpu_vec_*.hpp/.cpp`（rmsnorm/swiglu/hc/residual/l2norm/rope/gated-rmsnorm 等）、`engine/gpu_moe_*.hpp/.cpp`（router+top-k+renorm+combine+shared expert；grouped GEMM 调 W1 的 `gpu_moe_grouped`）、`engine/gpu_ple_*.hpp/.cpp`、`plugins/.../cpp/gfx906_gdn*.cpp/.h`、`gfx906_vec*.cpp/.h`、`gfx906_moe_*.cpp/.h`、`gfx906_ple*.cpp/.h`、对应 tests、`docs/reports/W3_GDN_VEC_GPU_20261227.md`。

**W4**：`engine/session_state.*`、`engine/page_manager.*`、`engine/expert_cache.*`、`engine/predictor_bridge.*`、`engine/kv_page_store.*`（如需）、对应 tests、`docs/reports/W4_SESSION_EXPERT_INFRA_20261227.md`。不改现有 `expert_slot_manager.hpp`（可 include/复用策略类型；新缓存层要参数化、不依赖其 Qwen4 常量）。

**W5**（wave 2）：`engine/gpu_runner*`（拆分：`gpu_runner.hpp`、`gpu_runner_session.cpp`、`gpu_runner_layer_gdn.cpp`、`gpu_runner_layer_qsa.cpp`、`gpu_runner_layer_moe.cpp`、`gpu_runner_mtp.cpp`、`gpu_runner_model.cpp` 等）、`engine/qwen4.cpp`（只做薄接入/门控/兼容 CPU 基线）、`engine/qwen4.hpp`、`engine/main.cpp`、`plugins/shallow-infra-qwen4-core/`、`docs/reports/W5_INTEGRATION_20261227.md`。

**W6**：只读；报告写到 `/home/wpp/si-wt/reviews/`。

### 4.3 构建脚本/公共文件

`engine/build_engine.sh`、`plugins/.../build_hip_gfx906.sh` 已 glob 化，**正常情况下各包不需要改**；若确实需要改，只允许最小改动并在汇报里说明冲突风险。`docs/STATE.md`、`docs/README.md` 由 Organizer 最终统一更新，子 agent 不要改。

## 5. 各包必交内容（完成定义）

- 新代码（§4.2 文件）+ 头文件接口注释 + 完整 C ABI 头。
- CPU oracle 对照单测（数值阈值写清：如 f32 max_abs、量化 GEMV/GEMM 容差与现有微基准同量级），至少含：Qwen4 参数 + 一个非 Qwen4 合成配置（`configs/tiny-synth.json` 或等价自造参数）。
- GPU 实测结果（JSON 或日志片段）写入自己的报告，含：kernel 实测耗时/带宽/最大误差、与 oracle 对比、H2D/D2H 与 host sync 计数（如适用）、测试后清理确认（rocm-smi 无 KFD、8080 free）。
- 提交：`git add` 自己文件 → `git commit` 到自己的分支（清晰 commit message，可多条）；`git status` 干净（build/ 产物被 .gitignore 忽略）。
- 汇报文本（最终消息）：改了什么/新增哪些文件与行数（文件规模自检）+ 接口清单 + 测试命令与结果数值 + 已知限制/未做项 + 对集成方（W5）的用法示例。

## 6. 审核（W6）检查清单

- 接口/ABI：符合 §4.1；无隐式 H2D/D2H、无算子内 host sync；stream/event 使用正确。
- 动态适配：搜索硬编码（Qwen4 常量、魔数 dims）；`ModelSpec` 覆盖；非 Qwen4 合成配置测试真实存在且通过。
- 数值正确性：oracle 覆盖边界（非 2 的幂、奇数/小 dims、GQA 组、causal mask、尾块 cell、rollback 等）。
- 内存/显存预算、越界、对齐、错误路径、清理。
- 文件组织与规模：单文件是否超标、是否把新逻辑堆入既有大文件、是否职责混杂。
- 测试质量：是否可复现脚本化、是否真跑 GPU、清理确认是否齐全。