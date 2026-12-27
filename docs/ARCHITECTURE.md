# Shallow Infra 架构设计（MI50 / gfx906 首版落地）

- **项目 / 仓库**：**Shallow Infra**（仓库 `shallow-infra`）
- **Clevis 整合包**：**Shallow Infra Bundle**（`bundle.clevis` 中 bundle id：`shallow-infra-bundle`）
- **文档版本**：v0.6 修订稿（在 v0.5 基础上：**纳入 2026-12-26 MI50 真实 Qwen4 PPL 专家兜底实测 [I8]——rawsub（rank9+ 替补）对 PPL 的破坏约为 skip+renorm 的 50–69%，推翻 v0.5 引用的旧离线等方差代理方向，模糊兜底候选改为 rawsub 优先、仍默认关**；**新增 §5.9 长上下文（400K）KV 分层与 MSA2/MFlashKV 借鉴——HBM–host RAM 两级（不做 SSD 级）、indexer key cache 常驻 HBM + 量化候选、16-token 块页对齐、共享 LRU 热池/prefill 预热、用 3 个 SSM 层作异步预取窗口；并写明 shared-KV MQA / 学习式 index 压缩 / 2 层 lookahead 需重训、不能免费套到现有 Qwen4 权重**；同步更新 §3.5.6/§3.5.8/§3.7/§3.10/§5.5/§5.9/§6.4/§7/§8/§9/[I8]/附录；v0.5 的 PLE runtime_convert、NexusDB 本地实现、GPU expert cache 等既定内容保留）
- **日期 / 核对日期**：2026-12-26（v0.5 主体核对 2026-12-25；v0.6 增补 2026-12-26）
- **状态**：架构设计建议 + **P0 基线与主机侧 spike 已实测**；**Shallow Infra 引擎本体未实现、未编译、未做端到端性能验证**。文中标注“实测”的数字来自 [I5]（MI50 P0，2026-12-25 22:03）、[I6]（插件组 spike，主机本机）与 **[I8]（MI50 真实 llama.cpp Qwen4 专家兜底 PPL 实验，2026-12-26；是 llama.cpp 修复/实验分支实测，不是 Shallow Infra 引擎）**；[I7] 的专家预测器/缓存回放结果为**离线评估（权重损失/召回代指标，非真实 PPL/tok/s，未在 MI50/真实 llama.cpp 运行时验证）**；其余性能数字/门槛均为待实测校准的工程目标，不是承诺；**不得把 spike/原型/离线仿真数字引用为生产性能承诺**。
- **本轮已纳入的用户决定与实测更正（2026-12-25；2026-12-26 v0.6 增补见下）**：
  1. **双宿主首版（Q5 已拍板）**：同一套 Shallow Infra 核心库同时支持 ① standalone `shallow-infra` 进程（崩溃/生命周期隔离）与 ② 在 `clevis-host` 内运行的**内嵌宿主**（受 v2.1 约束，走 `kernel-public`/system-trust 路线，§1/§2.10）。
  2. **目标机与环境（P0 已实测，[I5]）**：`wpp@192.168.31.121`，**1×MI50 16GB**（实际 15.984 GiB；`gfx906:sramecc+:xnack-`，60 CU，wave64）；Ubuntu 26.04 LTS、内核 7.0.0-56-generic、Xeon E5-2670 v2 10C/20T、60GiB RAM、NVMe P0 复核剩 **216 GiB**；**`~/shallow-infra-p0` 用户前缀 ROCm 6.3.3（hipcc 6.3.42134/rocminfo/rocm-smi）已打通**，rocminfo 直接识别 gfx906（无需 HSA_OVERRIDE），无 sudo/无系统包改动/无容器；`ulimit -l=8192 kB (8MiB)`、nofile 1024、无系统 clang；现有 `llama-server`（Vulkan，原 PID 83784）在 P0 26s 停服窗口后已恢复为 **PID 108326**，health ok。
  3. **首个真实模型（Q1 已定 + P0 解析，[I5]）**：现有 **Qwen4-35B-A3B-UD-Q4_K_XL**（`general.architecture = qwen4exp`，两分片权重合计 **33.740 GiB**，另有 mmproj 0.84 GiB 未启用；目录 34.59 GiB）。真实结构：**41 层 = 30 SSM/递归层 + 10 全注意力层（L3,7,…,39，full_attention_interval=4）+ 1 MTP 层（L40）**；hidden 2048；**256 专家/top-8**，expert/shared FFN 512；attention 16 heads / **2 KV heads（GQA）**，key/value length 256，rope dim 64；SSM inner_size 4096/state_size 128/group_count 16/time_step_rank 32/conv_kernel 4；hyper_connection count=4 low_rank=256；PLE = `per_layer_token_embd.weight [128,160003584]` IQ4_NL（分片2 10.729 GiB；ngram_size=3、heads_per_ngram=8、ple.layers=[1]、16 heads、head_offsets≈150M）。量化分布：Q5_K 8.799 / Q4_K 6.750 / Q6_K 5.310 / Q8_0 1.733 / IQ4_NL(token_embd) 0.266 / BF16+F32+F16 约 0.153 GiB + 分片2 IQ4_NL 10.729 GiB。现有配置 `--n-cpu-moe 40` 让 L0–L39 专家（19.922 GiB）留 host/GTT、L40 专家（0.516 GiB）在 GPU；**`--moe-cache-mib 11000` 经 help 实测为 GPU VRAM 上缓存 CPU 侧专家的 10.742 GiB（不是“11GiB host MoE cache”，旧口径作废）**；非 MoE 权重 2.574 GiB；PLE 10.729 GiB 磁盘 mmap 懒加载；旧 llama-server fdinfo VRAM 14.263 GiB / GTT 20.239 GiB。**7–8B dense GQA 仅可选回归/对拍，不再首版主轴。**
  4. **部署与工具链（已定 + P0 验证）**：**不采用容器**；Clevis + Shallow Infra + 模型**直接部署到同一台 MI50 主机**；用户前缀 ROCm 6.3.3 已验证（`~/shallow-infra-p0/env.sh` + syslibs libxml2.so.2/libicu74）；保留 `~/q4train` 仅历史对照；Vulkan/RADV 只作对照/兜底；系统无 clang 可用 ROCm clang 18/gcc 15.2；外网大依赖慢，保留缓存/镜像。
  5. **插件部署（硬要求 + 主机侧 spike 已验证原型，[I6]）**：不默认插件间跨进程 RPC；同组同进程内存直连、跨组显式声明 shm ring/tensor 通道、RPC 仅冷路径（§2.11）。主机侧本地 Linux spike（**非生产运行时、非 MI50**）已实测：33 项 placement 测试 + 5 种握手字段注入；3 个真实 cdylib 同组 C ABI 直调/跨组 direct 拒绝；owner+worker memfd 16,859,136B + SCM_RIGHTS、握手后关闭/删除 bootstrap socket、双向 SPSC ring（8×4096B，inline ≤4064B）+ 4×4MiB tensor 槽、futex 背压/空闲、seq/checksum/epoch/槽状态机、心跳超时 ~193ms、8MiB memlock 复测通过；**GPU/HIP IPC、pinned memlock 记账、Clevis 集成、生产运行时接入仍待 P0/P1/P4 实测**（§2.11.10）。
  6. **KV cache / SSM state 与 PLE 改由嵌入式 NexusDB 实现（v0.4 新增）**：
     - **KV/SSM**：嵌入式 **NexusDB**（`nexusdb` Rust crate）负责 KV 逻辑页/块表（仅 10 全注意力层 + L40；8K/F16 未压缩上界 ≈176 MiB）、**30 个 SSM 层的 recurrent/conv state 逻辑页/代**（大小 P1 算）、prefix cache 索引、驱逐/LRU、配额、持久化/快照/offload 与页存储；**attention KV 读写与 SSM state 更新仍在 GPU HBM**（backend HBM KV/state 池 + kernel）。NexusDB 静态嵌入 `shallow-infra-engine`/主宿主进程，不跨进程 RPC；热路径禁止每 token SQL/RESP/JSON、per-token WAL fsync 与无谓 `Vec<u8>` 拷贝；所需低层 API 缺口/降级见 §10。
     - **PLE（v0.5 改为 runtime_convert）**：`per_layer_token_embd.weight [128,160003584]`（IQ4_NL）等 PLE 表**不保存为长期资产**；每次启动/模型加载时从只读 GGUF 经 NexusDB `ple` crate/`PleBuilder` 临时转换为 **`.ple` v1 图像**（`runtime_root/tmp/ple/<txid>/`，NVMe、非 tmpfs、不进 weights root；校验后 `PleImage::open` 只读 mmap 并**立即 unlink**；映射存活期间仍占约 19.07 GiB 磁盘页直到关闭/进程退出；每次重启重转、崩溃残留启动清扫）；**不另造 PLE loader**；manifest 只记来源张量/转换规格，不记持久 `.ple` digest/pin/CRC/GC/备份；回滚不秒切（需重转）；详见 §4.8。
     - **NexusDB 归属（v0.5 明确）**：NexusDB **是用户自己的项目**（`/home/wpp/nexus/NexusDB`），不是外部第三方上游；§10 能力缺口在本地分支/worktree 实现与验收（固定基线 `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`，不在 Shallow Infra 内 fork）；`push`/合并 `main` 前需用户同意；`Table::get/set` 的 Vec 路径不当 KV/SSM 热路径。
     - **与 Clevis 的边界**：Clevis P4 规划中的 `nexusdb` **kernel 数据面**与 Shallow Infra 嵌入式 NexusDB 是不同使用边界（不同数据、不同 data_dir、不同实例/锁/所有权，绝不共享进程实例或目录）；共享版本/pin/构建方式与兼容风险见 §10.8；KV/SSM/PLE 均不进 Clevis 逻辑表/插件配置/JSON。
  - **2026-12-26 增补（v0.6）**：
       - **专家兜底实测（[I8]，真实 Qwen4-35B-A3B-UD-Q4_K_XL + llama.cpp/MI50）**：同一份模拟专家 cache miss 掩码配对对照（46×512-token chunk，11,730 个 next-token 位置；baseline PPL 3.4682；RATE=0 与 baseline KL=0、top-1 一致 100%）：每槽 miss 率 3%（≈9.7 专家/token）时 skip+renorm PPL +5.27%±0.85% vs rawsub +2.61%±0.80%；7.5%（≈24.1/token）时 +10.54%±1.16% vs +7.28%±1.10%；20% 压力档 +38.34%±2.14% vs +24.26%±1.79%。rawsub 的 PPL 破坏约为 skip+renorm 的 **50%–69%**（配对 Δln 比 t=4.1/3.6/7.3），**推翻旧离线等方差代理“rawsub 更差 21–26%”的方向**；局限（均匀随机 miss 非真实 LRU 轨迹、rawsub 假定 rank9+ 总驻留 GPU 为乐观上界、position 掩码固定复用、PPL/KL 非任务准确率、仅主栈 0–39 层）见 §3.5.8/§9.5；**默认仍关、P3+ 可选**。
       - **400K 长上下文 KV（§5.9，候选；不改现有 Qwen4 权重）**：400K 主 KV ≈8.39 GiB 放 host RAM（60GiB 内存足够），HBM 只留热块/最近窗口与 **indexer key cache**（粗估 F16 ≈4.2 GiB@400K，优先评估 INT8/FP8 → 1.05/2.1 GiB）；16-token 块（32 KiB/层/块，4 KiB 对齐）整页搬运、跨层/跨请求共享精确 LRU HBM 热池 + prefill 预热、GPU 驱动批量异步预取，预取窗口利用相邻全注意力层间的 3 个 SSM+MoE 层（Qwen4 固定权重无 M4 的 2 层 lookahead）；**shared-KV MQA（4×）/学习式 index 4→1 压缩/2 层 lookahead 需改模型并重训，现有 checkpoint 不能免费获得**；不做 SSD 级（MFlashKV）分层，P2/P3 离线/微基准先验证。
- **设计基线**：
  - Clevis `main@bc688b4a01d021d0ce35e55287cbcbcb0f0ad498`（已核对工作区干净）；当前实现仍是 ABI 6 / HostApi 9 的单实例模型。
  - **NexusDB（用户自己的项目）**：`/home/wpp/nexus/NexusDB` `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`（只读基线；#74 新增独立只读 token-major `ple` crate，#75 新增 GGUF/safetensors 导入器与 `ple_tool`；根 `nexusdb` crate 目前未依赖/未重导出 `ple`）；v0.5 起 §10 缺口在本地分支/worktree 实现与验收，不在 Shallow Infra 内 fork，`push`/合并 `main` 前需用户同意；来源见 §9.4 [I4]。
  - **专家预测器（[I7]）**：`/home/wpp/.minimax/sessions/mvs_7c459dd51a8c471693168e35df3fe695/workspace/expert-predictor/`（`DESIGN.md`/`PLAN.md`/`README.md`/`predictor_models.py`/`results/*.json`/`results/ckpts/`）；训练/评估数据与本地同一 Qwen4-35B-A3B UD-Q4_K_XL GGUF 同源，云端 W7900D 采集/训练、1000 prompts / 242,245 decode steps（train 193,582 / val 24,494 / test 24,169）；**离线结果，未在 MI50/真实运行时验证**。
  - Clevis v2.1 设计：`/home/wpp/nexus/clevis/artifacts/multi-instance/design.md`（**设计未落地为生产代码**），本文件按该设计约束对齐，并显式标出尚未提供的接口。
  - **MI50 P0 基线**：`/home/wpp/.minimax/bunny/artifacts/inference-framework/MI50_P0_BASELINE.md`（[I5]，2026-12-25 22:03 CST）；**插件组 spike**：`/home/wpp/.minimax/bunny/artifacts/inference-framework/plugin-group-spike/REPORT.md`（[I6]）；早期只读审计 `MI50_ENV_AUDIT.md`（[I3]）保留为过程记录，工具链/预算口径以 [I5] 为准。
- **范围**：总体分层与热路径边界、双宿主（standalone/embedded）、插件组与共享内存传输（含主机侧 spike 实测）、跨后端/模型 ABI（含混合 SSM/注意力 MoE/MTP/PLE/专家预测 sidecar 接口）、AMD MI50（gfx906）首版后端与 Qwen4-35B-A3B 执行架构、参数管理/PLE 运行期临时转换/GPU expert cache/专家预测与模糊专家架构/PCIe 预取、KV/SSM 状态缓存与 MTP、API/监控、Shallow Infra Bundle 与 Clevis 集成、主机直装部署、嵌入式 NexusDB 与本地实现缺口、分阶段 MVP、待确认决策。

---

## 0. 结论摘要

1. **双宿主首版（同一核心、两个 host shell）**：`shallow-infra-engine` 是宿主无关的 Rust 核心库，两种宿主共享同一后端/模型插件：① standalone `shallow-infra` 进程（崩溃/升级/生命周期与 Clevis 隔离）；② embedded `shallow-infra-embedded`（`clevis-host` 内 **kernel-public** 服务，随宿主启动/停止）。Clevis `shallow-infra-control`/`shallow-infra-ui` 仍是普通 `layer v-kernel` 插件；**逐 token/逐层路径不过 Clevis HostApi、不过插件 RPC、不经过 Clevis gateway**。embedded 接受与 `clevis-host` **同生共死**，升级需排空并重启宿主，**永不 `dlclose` 推理引擎**。
2. **内嵌宿主的 v2.1 合法落点**：v-kernel 插件拿不到 `data_dir`/物理路径、无安全卸载契约，不能承载真实引擎；内嵌宿主只能做成 **`layer kernel-public` + system trust + HostApi v10 + `CAP_KERNEL_SERVICE`** 的 `shallow-infra-embedded`，由 Clevis 管理员安装/审核，kernel 通过受控 native-service 配置提供 `weights_root`/`store_root`/设备/`owner_vkernel`/监听地址，并持有 until-exit 库 pin。普通外部 bundle 不能自升 kernel-public；`bundle.clevis` 只列普通 v-kernel 控制/UI 插件，内嵌安装件走独立系统信任安装（§1.9 列出需 Clevis 侧补齐的 3 个集成点）。
3. **插件组与进程部署（主机侧核心路径已 spike 实测，非生产运行时）**：Shallow Infra 是多插件系统；插件声明 `group`/`transport`。**同组同进程、同地址空间、稳定 C ABI/共享内存结构直连（不序列化、不经 Clevis HostApi）**；指针级接口必须同组；默认 `engine` 主组（核心+backend+model+GPU expert cache+scheduler+KV/SSM+PLE 嵌入式 NexusDB+HTTP）同进程。仅当部署策略显式声明时才把 aux 组拆分到 `shallow-infra-worker` 进程，跨组热路径走**声明的 shm ring/共享张量区**；**RPC 仅冷路径**；启动时对组/放置/通道/布局哈希 fail-closed 校验（§2.11）。**spike（[I6]）已实测**：33 项 placement 测试覆盖 `PLACEMENT_VIOLATION`/`INVALID_PLACEMENT`/`HOT_RPC_FORBIDDEN`/`CHANNEL_MISMATCH`、5 种握手字段注入覆盖 `CHANNEL_HANDSHAKE_FAILED`；3 个真实 cdylib 同组 C ABI 直调、跨组 direct 拒绝；owner+worker memfd(16,859,136 B)+`SOCK_SEQPACKET`/`SCM_RIGHTS`、握手后关闭并 unlink bootstrap socket、热路径只用 `ShmRegion`；双向 SPSC ring（8×4096B，inline ≤4064B）+ 4×4MiB tensor 槽、futex 背压/空闲、seq/checksum/epoch/槽状态机、心跳阈值 150ms（实测 ~192–193ms）通过；`ulimit -l 8192` 下 selftest/bench 通过（不调用 mlock/MAP_LOCKED；本机模拟非 MI50）。**未做**：GPU/HIP IPC、`hipHostRegister`/HSA pinned 的 memlock 记账（8MiB 限制下大张量默认走非锁页 memfd/shmem + ≤8MiB pinned 小块；GPU 失败显式 `CHANNEL_TRANSPORT_UNAVAILABLE`/拒绝拆分）、生产运行时接入、Clevis 集成。首版 GPU 热路径不拆；P1 把 spike 并入生产运行时（manifest 签名/`CHANNEL_TRANSPORT_UNAVAILABLE`/`RLIMIT_MEMLOCK` 校验/supervisor-epoch 恢复），P4 做 GPU IPC 专项。
4. **跨后端 ABI**：版本化 C ABI + 不透明句柄 + 加载期规范图 IR 编译成 plan + 每调度 step 一次 `execute_step`；核心 Rust、后端 C++/HIP、模型插件 Rust cdylib；`shallow-infra-backend-ref/mock` 同时服务于两种宿主的无 GPU CI。**首版 IR/后端必须包含混合 SSM/注意力层、MoE（256 专家/top-8，FFN 512）、PLE lookup（运行期 `.ple` 表）、hyper-connection 与 MTP，并提供 router probs 输出与槽位映射接口供 CPU 预测 sidecar/异步装载使用**，不再是 dense-only 或纯 attention。
5. **首模型 Qwen4-35B-A3B（`qwen4exp`；P0 已解析，[I5]）**：两分片权重 **33.740 GiB**（分片1 23.021 GiB + 分片2 10.729 GiB PLE；目录 34.59 GiB 含 mmproj 0.84 GiB），**不能整模型放入 15.984 GiB HBM**。真实结构：41 层 = **30 SSM/递归层 + 10 全注意力层（L3,7,…,39）+ L40 MTP 层**；hidden 2048；**256 专家/top-8**、expert/shared FFN 512；attention 16 heads / **2 KV heads（GQA）**、key/value 256；hyper-connection count=4/low_rank=256；**PLE = `per_layer_token_embd.weight [128,160003584]` IQ4_NL（metadata：ngram_size=3、heads_per_ngram=8、ple.layers=[1]、16 heads、head_offsets≈150M）**。分层执行：GPU 常驻非 MoE **2.574 GiB** + L40 专家 **0.516 GiB** + **GPU expert cache（默认 10.742 GiB / 11000 MiB，对齐 P0 基线；`--moe-cache-mib 11000` 实测是 GPU 侧缓存 CPU 专家，不是 host cache）**；host 侧 L0–L39 专家 **19.922 GiB**（GGUF mmap/页缓存 tier）；PLE 大表原始 10.729 GiB **每次启动从 GGUF 经 NexusDB `ple` crate 临时转换为 `.ple` v1 图像**（`runtime_root/tmp/ple/<txid>/`，校验后 `PleImage::open` 只读 mmap 并立即 unlink；当次运行仍占约 19.07 GiB NVMe 磁盘页直到映射关闭，不保留长期资产；不另造 loader；P1 实测转换耗时/大小）；KV 只覆盖 10 全注意力层 + L40（8K/F16 未压缩上界 ≈176 MiB），**30 个 SSM 层 state 另计**。MTP（最多 3 draft token，L40 为 nextn 层）按草稿→验证→commit/rollback 设计（含 SSM state checkpoint）；P1 正确性，P2 MTP3 性能收口。Qwen4 tokenizer（gpt2，248,320 tokens/247,587 merges）与 Jinja 模板由 `shallow-infra-model-qwen4-moe` 声明并对拍；7–8B dense 仅可选回归。
6. **主机直装、无容器（P0 已验证）**：Clevis + Shallow Infra + 模型同机部署（`wpp@192.168.31.121`，Ubuntu 26.04/kernel 7.0.0-56/60GiB RAM/NVMe 剩 216 GiB）；服务默认 loopback（新引擎用独立端口，避免与现有 8080 冲突），低延迟本机调用/共享内存；Clevis UI/控制插件不代理 token 流。**工具链**：用户前缀 `~/shallow-infra-p0/rocm/opt/rocm-6.3.3`（ROCm 6.3.3 Ubuntu 24.04 官方 deb 解包，约 1.2GB + syslibs）已实测可用，hipcc 6.3.42134/rocminfo/rocm-smi 直接识别 gfx906（无需 HSA_OVERRIDE）；无 sudo/无系统包/无系统配置改动；P0 停旧服务 26s 窗口后已按原脚本恢复 llama-server（PID 108326 health ok）。系统无 clang（用 ROCm clang 18/gcc 15.2）；Rust 1.96.0/git 2.53/cmake 4.2.3/ninja 1.13.2 已装；Vulkan/RADV 仅作对照/兜底。
7. **专家预测 sidecar 与“模糊专家架构”（v0.5 核心新增；[I7] 离线评估，不是运行时实测）**：Qwen4 MoE 采用 **CPU 侧异步专家预取预测器**（逐层 MLP 256→512→512→256，40 层共约 21.04M 参数，int8 ≈21MB，不占显存；推荐 checkpoint `ds_v2_p512_e30.pt`，紧凑备选 `p2_shared_film_p2048_wce1.pt` 5.41M/约差 0.075pp）读取每层 router probs 做 **one-token-ahead 预测**（token t 的 probs 预测 t+1 同层专家，不使用未来信息），配合全局预算 `B`（默认 80 专家/token，每层每 token 平均 ≤2）与高置信门控 `threshold=0.01`、MRU/touch 保留，**默认 `H=0` 统一动态槽池**（每层 138 槽、40 层约 5,520 槽，对应 10.742 GiB GPU expert cache；约 1.9922 MiB/专家）；v2 数据集 val cold 离线回放：demand miss 9.28/token、命中率 97.10%、预取+demand 上传 17.36 专家/token（≈34.6 MiB/token，40 tok/s 约 1.45 GB/s）、权重损失代理 2.358%（无预取 3.58%，H=69 半分区 2.79%）；**以上均为权重后果代理指标，不是真实 PPL/生成质量，也不是无阻塞已实测**。运行时把**计算使用路径与异步装载路径解耦**：槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch/generation，仅 `READY && !IN_USE` 可 LRU 淘汰；当前层 top-8（MTP3/草稿并集约 24–32）pin 住；预取只写空闲槽或 staging；token 边界用双缓冲 slot map + event/timeline semaphore 原子切换；旧 DMA 用 fence/generation 防覆盖；**绝不让主推理等待预取 H2D 或驱逐正在计算的槽**；无空闲槽/无预测则取消预取或走 demand/fallback。**路线排序**：P1/P2 先做**无质量损失**的计算/异步装载解耦 + 预测预取（+分支/候选预取、与 MTP3/draft 交互），**再评估模糊/低精度兜底**（**2026-12-26 真实 PPL 实测 [I8]：rawsub（rank9+ 替补）对 PPL 的破坏约为 skip+renorm 的 50–69%，rawsub 升为第一候选、skip+renorm 次之**，显存内低精度常驻副本仍为估算；均有质量代价、默认关、P3+ 可选；原会话 50% Q4+50% IQ2 在 11.9 GiB 预算下不成立）；GPU expert cache/host tier/预测器不进 NexusDB（仅 KV/SSM + PLE 运行期表映射走嵌入式 NexusDB）。
  8. **预算口径（P0 实测校准）**：VRAM 总量 **15.984 GiB**（空闲桌面 0.491 → 停旧 llama-server 后可用 **15.493 GiB**）；旧 llama-server fdinfo **14.263 GiB** = 非 MoE 2.574 + L40 专家 0.516 + GPU expert cache 10.742 + KV/工作区 0.431；GTT **20.239 GiB** ≈ L0–L39 专家 19.922 + 0.316。新引擎预算 = 非 MoE 2.574 + L40 0.516 + **GPU expert cache（默认 10.742，可调）** + **KV/SSM state 池**（KV ≈176 MiB 上界 + SSM state/conv/hyper-connection/indexer 状态，P1 计算）+ workspace + reserve ≤ 15.493 GiB。Host 60GiB = L0–L39 专家 19.922 GiB（mmap/页缓存 tier）+ PLE 运行期临时 `.ple` 只读 mmap/页缓存工作集 + **CPU 预测 sidecar（int8 约 21MB 权重 + 每 token 约 20KB probs 缓冲/双缓冲；不占显存、不 mlock）** + **NexusDB 元数据/页缓存/WAL 缓冲（有界）** + **pinned/shm/registered/ROCm 锁页总量 ≤8MiB**（`ulimit -l=8192 kB`）+ Clevis/UI/OS 预留；运行旧服务时 available ≈35GiB，停服后复测。NVMe 216 GiB = 原始模型目录 34.59 GiB（两分片 33.740 只读/hardlink，不复制）+ **PLE 运行期临时 `.ple` 图像 ≈19.07 GiB（每次启动重转；unlink 后仍占磁盘页到映射释放；不保留长期资产；P1 实测）** + NexusDB store/前缀/logs + 余量。**“11GiB host MoE cache”为旧误读，已作废。**
9. **KV/SSM/MTP（NexusDB 版）**：KV 逻辑页/块表（仅 10 全注意力层 + L40）、**30 层 SSM state 逻辑页/代**、prefix cache 索引、驱逐/LRU、配额、快照/offload/页存储归嵌入式 NexusDB；**attention KV 读写与 SSM state 更新仍在 GPU HBM**（backend HBM KV/state 池 + 设备 block table）。KV/SSM 管理器在 step/块边界经 NexusDB 低层页/块 API（进程内、固定大小页、lease/借用视图、批量提交；**禁止每 token SQL/RESP/JSON、per-token WAL fsync、无谓 `Vec<u8>` 拷贝**）；MTP tentative 以 NexusDB savepoint/原子批写预留 KV 块 + **SSM state checkpoint**，接受后 commit，被拒 rollback（恢复 SSM state）且绝不进入 prefix cache（§5.8）。首版 KV 不量化、不跨进程、不落 Clevis；P1 默认运行时非持久（ephemeral/relaxed 待 §10.4 确认），offload/持久快照 P2/P3 后置。**长上下文 400K 的 KV 容量账与 HBM–host RAM 两级 / indexer 常驻与量化 / 异步预取候选见 §5.9（v0.6 新增；默认 8K 基线不变、400K 分层默认关；不依赖 SSD、不改现有 Qwen4 权重）。**
10. **API/控制/监控**：对外 API 推荐 OpenAI 兼容 HTTP+SSE + `/metrics`，两种宿主都直接绑 loopback；现有 llama-server（8080）未配 API key 且 CORS 全开（审计日志提示），新引擎必须 Bearer token + loopback + 0600 secrets；`shallow-infra-control` 统一 `EngineConnector`（standalone socket / embedded `kernel_service_call`）；Clevis 只收低频审计/事件与 15–60s 聚合快照。指标除 TTFT/TPOT/KV/SSM 外，新增 **NexusDB 每表延迟/页/缓存/WAL 队列/占用、PLE 运行期 lookup/prefetch/页缓存与临时转换指标、GPU expert cache 命中率/槽位状态/淘汰/PCIe 上传字节/token/host 读、**专家预测 sidecar（推理延迟、候选数、预取命中/精度、配额拒绝、分支预取丢弃、demand miss、fallback）**、CPU vs GPU 专家时间、MTP 接受率/SSM 恢复/回滚次数**。
11. **路线**：**P0 已完成**（prefix 工具链打通、停服/恢复、HBM/GEMV/GEMM/ISA 基线、Qwen4 解析、旧服务预算对账；[I5]）+ 主机侧插件组 spike（[I6]）；**P1 优先微基准**（Q4_K/Q5_K/Q6_K 量化 GEMV/MoE、PCIe host↔GPU、host RAM 读带宽、gfx906 持续热/功耗、PLE 运行期临时转换/读取、NexusDB 嵌入 smoke/API、SSM/KV 预算闭合、**预测器 CPU 推理延迟/router probs 回传**）→ **P1 双宿主 Qwen4 最小闭环**（混合 SSM/注意力 + MoE + GPU expert cache **含槽位状态机/双缓冲 slot map** + PLE 运行期临时表 + 嵌入式 NexusDB KV/SSM + MTP 接口/回滚 + **CPU 预测 sidecar 接口与预取队列（先不依赖质量兜底）** + 生产插件组/shm + 双宿主 harness）→ **P2 16GB 性能收口**（MTP3、GPU expert cache/PCIe 异步装载流水/淘汰、**one-token-ahead 预测预取 + 分支/候选预取 + B/threshold 配额 + MRU/touch**、grouped 量化 GEMM、对比现有 llama-server Vulkan 同模型/配置）→ **P3 管理 + Shallow Infra Bundle + kernel-public 内嵌集成**（+ **可选评估模糊专家兜底：rawsub / skip+renorm / 显存低精度常驻副本，须真实 PPL/生成验证；rawsub 优先（[I8]）**；+ **可选 400K 长上下文 KV 分层/预取评估（§5.9，默认关）**）→ **P4 插件生态/GPU IPC（MI50 专项）** → **P5 多卡/TP**。7–8B dense 仅可选简化回归，不进入首版主门槛。**顺序不反：先无质量损失的解耦+预测预取，再评估有质量代价的模糊/低精度兜底。**
12. **未验证**：Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL 反量化 GEMV/MoE 与分组专家性能、PCIe host↔GPU 实际带宽、host RAM 读带宽、gfx906 持续满载热/功耗/降频、PLE 运行期临时转换（实际大小/耗时/临时盘峰值与 unlink 语义/IQ4_NL 行解码/prefetch 延迟）、NexusDB 嵌入 KV 页/事务/快照/配额/指标 API 与性能（本地实现后验收）、NexusDB ephemeral/relaxed 模式与独占锁/恢复语义、SSM state 实际大小/布局与预算闭合、GPU/HIP IPC 与 `hipHostRegister`/HSA pinned 在 8MiB memlock 下的行为、MTP 接受率与 SSM checkpoint 正确性、**专家预测器真实运行时 CPU 延迟/吞吐、真实 llama.cpp/MI50 上的 PPL/生成质量/tok/s 与 no-blocking 观测、槽位 IN_USE/并发/双缓冲保护、模糊 fallback 质量边界**、Clevis v2.1/v10/kernel-public 契约、端到端引擎性能、与 Clevis P4 `nexusdb` 数据面的版本/pin 兼容、**400K KV 分层的 indexer key cache 精确字节数（图语义待核实）与 HBM 预算闭合、INT8/FP8 indexer 的 top-k 召回/PPL、host RAM/GTT/PCIe 异步搬运带宽与延迟、真实 400K 预取命中率/demand miss/等待时间、rawsub 真实缓存轨迹下界与工程开销（[I8] 仅为均匀随机 miss 模拟、非真实 LRU 轨迹）**。
13. **NexusDB 能力缺口（新增专节，v0.5 起本地实现）**：见 §10，逐项标 **已有 / 需新增 / 待 P0 实测**；NexusDB 是用户自己的项目，缺口在 `/home/wpp/nexus/NexusDB` 本地分支/worktree 实现与验收（固定基线 `main@2263b60...`，不在 Shallow Infra 内 fork；`push`/合并 `main` 需用户同意）。当前嵌入 API 只有通用 `Table`（`get` 返回 `Option<Vec<u8>>`、内部 `[tag][payload]`、BTree 键空间）与 `WalMode::{Off,Periodic,Strict}`，没有固定页池/lease/借用视图/批量零拷贝/原子多键批写/savepoint/COW 快照/GPU 注册缓冲/ephemeral 模式/per-table 指标；P1 必须项若未实现则阻塞对应 Gate，**不用 `Table::get/set` 冒充 KV/SSM 低开销热路径**。PLE 仅保留运行期临时转换/映射（不再需要持久 catalog/pin/GC，§10.6）。

---

## 1. 总体分层与热路径边界

### 1.1 不变量

1. **单一核心、双宿主（首版即双宿主）**：热路径代码只有 `shallow-infra-engine` 一份实现；standalone `shallow-infra` 与 embedded `shallow-infra-embedded` 只是两个 host shell，都驱动同一个 `EngineRuntime`、同一套 backend/model 原生插件；嵌入式 NexusDB（`nexusdb` + `ple` crate）是引擎核心的一部分，随 `EngineRuntime` 同在、同生命周期，不另起进程/服务。standalone 模式下 Clevis 挂掉/升级不影响已经运行的引擎；embedded 模式下引擎与 `clevis-host` 同进程、**同生共死**（崩溃、维护、升级共用宿主生命周期），这是用户已接受的显式取舍，不是意外。
2. **热路径不经过 Clevis HostApi/RPC/动态插件回调**：请求 tokenize 之后到流式返回之前，调度、KV、模型前向、kernel、采样都在主引擎插件组内直接完成；Clevis v-kernel 插件（`shallow-infra-control`/UI）与 kernel-public 服务调用只做低频控制/状态/审计。内嵌宿主虽然物理上在 `clevis-host` 地址空间内，也**不**让每个 token/每层走 HostApi、`kernel_service_call`、Clevis gateway 或序列化 RPC。
3. **插件组决定地址空间与传输**：同组插件同进程、共享地址空间，使用稳定 C ABI 直接调用/共享内存结构（不序列化、不经 Clevis HostApi）；涉及指针/借用/共享分配的接口必须同组。跨组默认不拆进程；只有部署策略显式声明拆分的组才进入另一进程，且热路径只能走 manifest 声明的共享内存通道（§2.11），**RPC 仅允许控制/配置/监控冷路径**。
4. **数据所有权单一**：Clevis kernel 是逻辑数据/physical store 的唯一所有者；Shallow Infra 原生服务区（releases、runtime、logs、weights root、plan cache）由主引擎/原生 supervisor 独占写入，v-kernel 插件拿不到物理路径；embedded 内核服务从 kernel 受控 native-service 配置拿 weights root 等路径，不写 `clevis.conf`/`kernel.json`/`vkernel.json`/插件 JSON。GPU HBM 同一时刻只能由一个 host 引擎（standalone 或 embedded）独占；后端的 HBM 分配器管理全部设备内存。嵌入式 NexusDB 的 data_dir（`runtime_root/store/`）由主引擎独占打开（单实例锁、关闭前必须释放所有 `Database`/`Table` 句柄）；Clevis kernel/P4 `nexusdb` 数据面不得与它共享目录/实例/锁；KV/PLE 数据不进 Clevis 逻辑表/DB/JSON；**PLE 临时文件只在 `services/shallow-infra/tmp/ple/<txid>/`，不写入 weights root；GPU expert cache/host expert tier/CPU 预测器为运行时结构，不进 NexusDB**。
5. **一切边界可版本化、可校验、可失败、可测试**：插件组/通道/接口布局、native backend/model ABI、embedded C ABI、控制面协议、release manifest 都带版本/摘要；放置/通道违例在启动前 fail-closed，不静默回退到 RPC 或慢路径。
6. **KV/PLE 由嵌入式 NexusDB 承载，但热路径仍在进程内**：`nexusdb`（KV 逻辑页/块表、prefix 索引、驱逐/配额、持久化/快照/offload、页存储）与 `ple` crate（运行期临时 `.ple` 图像 `layer/token/prefetch`，只读 mmap）静态编入 `shallow-infra-engine` 主宿主进程；KV 的 attention 读写仍在 GPU HBM 由 backend/kernel 执行，NexusDB 不在 kernel 循环内；PLE lookup 在 CPU/host 执行并经小向量入图；**专家预测 sidecar 在 CPU/主机侧异步执行（不占显存、不进 NexusDB），只输出预取建议/配额计划，不参与 correctness 路径**。**热路径禁止每 token SQL/RESP/JSON、per-token WAL fsync、无谓 `Vec<u8>` 拷贝**；KV/PLE 不走插件组 shm/跨进程 RPC，不进 Clevis 逻辑表/插件配置/JSON。

### 1.2 双宿主与插件组分层图

```text
【宿主 A：standalone（进程隔离；崩溃/升级不连累 Clevis）】
┌──────────────── Clevis host（1 kernel : N v-kernel）─────────────────┐
│ v-kernel: shallow-infra-control (v-kernel 插件)  shallow-infra-ui     │
└───────────────────────────┬──────────────────────────────────────────┘
                            │ 低频控制：本机 Unix socket / HTTP(loopback)
                            ▼
┌──────────────── shallow-infra 进程（主引擎组 / primary group）──────────────┐
│  HTTP/OpenAI+SSE /metrics（客户端直连，不进 Clevis）                         │
│  EngineRuntime：调度器 / KV+PLE(嵌入式 NexusDB) / 模型 / 图执行 / 采样 / 指标   │
│    CPU 异步预测 sidecar（逐层 MLP，读 router probs → one-token-ahead 预取建议）   │
│   同组直连 C ABI（共享地址空间，无序列化）:                                   │
│     shallow-infra-backend-amd (C++/HIP)   shallow-infra-model-qwen4-moe (Rust)   │
│     shallow-infra-backend-ref / -mock（CI/故障注入）                         │
└───────────────┬─────────────────────────────────────────┬───────────────────┘
                │ HIP / KFD（本进程独占 MI50）              │ 可选：显式拆分到 aux 进程
                ▼                                         ▼ 声明的 shm ring/tensor 或冷 RPC
        AMD Instinct MI50 16GB                 ┌─────────────────────────────────┐
                                               │ shallow-infra-worker（aux 组）   │
                                               │ 例：sampler / observability / … │
                                               └─────────────────────────────────┘

【宿主 B：embedded（clevis-host 内 kernel-public 服务；同生共死）】
┌──────────────────────── clevis-host（单进程）───────────────────────────────────┐
│ kernel：repo/trust/pins/LibraryCache、data_dir 校验、映射/审计                    │
│   ├─ kernel-public: shallow-infra-embedded（system trust, HostApi v10,          │
│   │    CAP_KERNEL_SERVICE；独立线程/流，永不 dlclose；受控 native-service 配置）    │
│   │      └─ 同一 EngineRuntime + 同组 backend/model + 嵌入式 NexusDB(KV/PLE) + CPU 预测 sidecar │
│   │          HTTP/OpenAI+SSE 绑定 127.0.0.1:<ephemeral>（客户端直连）             │
│   ├─ v-kernel owner：shallow-infra-control ── kernel_service_call（仅低频控制）    │
│   ├─ v-kernel owner：shallow-infra-ui                                           │
│   └─ 其他 v-kernel：不可调用 owner 的内嵌引擎（PERMISSION_DENIED/ENGINE_BUSY）     │
└────────────────────────────────┬────────────────────────────────────────────────┘
                                 │ 可选：主引擎组显式拆分 aux 组到独立 worker 进程
                                 ▼ 声明 shm ring/tensor + 冷 RPC
                      shallow-infra-worker（aux 组）
                                 │
                                 ▼ HIP IPC（待验证）/ pinned shm 回退
                         MI50 16GB（仅 embedded 主引擎独占）
```

**三条链路（两种宿主一致的原则）**：

- **推理链（高频，绝不进 Clevis）**：客户端 → 主引擎的 HTTP/SSE 端点 → 调度器 → KV 管理器 → 图执行器 → 同组 backend/model 插件（C ABI 直调）→ gfx906 kernel。跨组拆分只发生在显式声明的 shm 通道；不经过 Clevis 插件路由。
- **插件组内链（高频，内存级）**：核心 ↔ backend/model/sampler 在同组内直接 C ABI/共享内存结构；指针级接口不允许跨组。
- **控制链（低频）**：Clevis 控制 API/UI → `shallow-infra-control` → ① standalone：本机 Unix socket 管理接口；② embedded：`kernel_service_call` 到 kernel-public 内嵌服务（或 kernel 内部管理接口）→ 状态/模型注册/加载/激活/回滚/指标快照/审计。配置变更/审计每次操作一次；健康 1 Hz；指标快照 15–60s。
- **存储链（进程内，NexusDB）**：KV 管理器/模型插件 ↔ 嵌入式 NexusDB（`nexusdb`/`ple` crate）直接进程内调用，无 socket/RPC/序列化；主引擎独占自己的 `store/` data_dir 与 **PLE 运行期临时图像映射（`tmp/ple/<txid>/`，mmap 后已 unlink；无持久资产）**，Clevis 插件/P4 `nexusdb` 数据面不访问；GPU expert cache/host tier/预测器不经过 NexusDB。

- **预测/预取链（CPU/主机异步）**：MoE 层 router probs（小张量）→ 主机可见小缓冲/事件（或经 copy stream 异步 D2H）→ 同进程 CPU 预测 sidecar → 候选/分数/配额 → 异步装载队列（host tier → pinned ring ≤8MiB → H2D → 空闲/双缓冲槽）；**不把预取放进 correctness 关键路径**（§2.12/§3.5.7）。

### 1.3 为什么逐 token / 逐层不能过 HostApi、RPC 或动态回调

| 边界 | 若放入热路径的代价 | 结构性问题 | 结论 |
| --- | --- | --- | --- |
| Clevis HostApi / `kernel_service_call` | 每次调用有调用作用域、权限/路由、编码/校验、审计/`catch_unwind` 等；单次即使 5–50 µs，按几十层×多次/层累计可达数毫秒–数十毫秒/token（**量级估算，非实测**） | v2.1 插件生命周期是 generation/drain/retire；HostApi 数据面是控制/逻辑数据，不是 GPU stream/plan 执行 ABI；embedded 下也不应把 token 热路径绑到 kernel 服务分发上 | 仅低频控制允许；零逐 token/逐层 |
| 进程间 RPC / Unix socket / HTTP（插件之间） | 序列化 + 系统调用 + 调度抖动 + 拷贝；token 级 RTT 不稳定，需要额外认证/超时/背压 | 多插件系统若默认走 RPC，会把本地函数调用性能税加到每个边界，并让插件拆分变成性能/部署负担 | **不默认跨进程 RPC**；同组直调、跨组用 shm（§2.11）；RPC 只冷路径 |
| 动态插件回调（每层/每算子一次 FFI/trait object 回调） | 间接调用、无法融合/内联、每 step 构造临时描述符产生分配/锁/拷贝 | 后端无法在加载期做全局 tiling/融合；ABI 暴露所有算子，版本爆炸 | 只加载期建图/编译 plan；每 step 一次 `execute_step` |
| 运行时卸载/热替换正在执行的引擎 | 函数指针/显存缓冲悬空，GPU 仍异步执行；处于 host 地址空间的引擎代码若 `dlclose`，线程/TLS/静态对象/驱动回调都可能失效 | 内嵌模式下 engine 与 `clevis-host` 同进程；Clevis 的 v-kernel generation drain/retire 不能安全覆盖长驻引擎 | **内嵌引擎永不 `dlclose`**；升级/停止必须 drain→destroy 实例→停宿主/重启（§2.10） |
| 跨进程共享指针/裸地址 | 不同进程地址空间映射不同，崩溃/卸载后悬空，ABI 无法校验 | 指针级接口天然要求同组同地址空间 | 指针级接口同组；跨组用 offset/handle + 布局哈希的 shm 协议 |

**允许的跨边界频率**：模型注册/加载/卸载/激活/回滚/策略配置/审计——每次操作一次；健康/状态——约 1 Hz；指标聚合快照——15–60s；跨组 shm doorbell/数据帧可按 step（不是逐层 RPC，采用无锁 ring + 共享张量，不序列化）。**零逐 token/逐层 HostApi/RPC。**

> **双宿主取舍（用户已拍板）**：standalone 解决崩溃/升级隔离；embedded 解决部署简单、与 Clevis 同一生命周期/同一安装单元（无需额外 daemon），代价是引擎与 `clevis-host` 同生共死、升级需停宿主、不能热卸载。二者共用核心库，绝不为 embedded 另写一套推理实现。

### 1.4 稳定核心、host shell、可替换插件、Clevis 插件

| 归属 | 组件（工作名） | 形态/位置 | 稳定性与职责 |
| --- | --- | --- | --- |
| **宿主无关核心** | `shallow-infra-engine`（内部可复用 `shallow-infra-core`/`-scheduler`/`-kv`/`-model`/`-server`/`-client`/`-transport`） | Rust rlib；编译进两个 host | 调度、KV（嵌入式 NexusDB 适配）、PLE 运行期临时表、**专家预测 sidecar/预取配额与槽位映射调度**、模型管理、图 IR/执行编排、HTTP/OpenAI 路由、指标、插件组加载与 shm 传输；**不安装信号处理器、不 `exit`、不假设独立进程**；不包含 gfx906 特有代码 |
| **Host shells（双宿主）** | `shallow-infra-standalone`（bin `shallow-infra`，`serve` 子命令） / `shallow-infra-embedded`（`cdylib`，C ABI） | 同一 release 构建；standalone 独立进程，embedded 加载进 `clevis-host` kernel-public 服务 | 只处理 host 适配：参数/信号/supervisor（standalone）、kernel 服务入口/配置/生命周期钩子（embedded）、日志/事件 sink、线程/GPU 资源启动与优雅停止；不复制核心逻辑 |
| **后端插件**（首版 `shallow-infra-backend-amd`） | 设备发现、HBM/主机内存、stream/event、KV 布局、plan 编译/执行、融合/kernel、遥测、错误/毒化 | C++/HIP `cdylib`；默认在 `engine` 热组同进程 | 可替换；新增 GPU = 新增 backend 插件；gfx906 可下沉到 ISA/HBM 布局；跨组拆分需显式 shm 合同（首版 GPU 热路径不拆） |
| **模型架构插件**（首版 `shallow-infra-model-qwen4-moe`；可选 `shallow-infra-model-llama` 仅 dense 回归） | 模型家族/config、权重名映射、Qwen4 tokenizer/模板元数据、MoE/MTP 子图与放置角色、PLE 表角色声明、量化需求 | Rust `cdylib`；加载期通过 IR builder 与核心直连，**必须与核心同组** | 可新增/替换；新增架构不改核心/后端（新 op/quant 除外，需走 IR/ABI 版本流程） |
| **嵌入式存储引擎（NexusDB）** | `nexusdb`（KV 逻辑页/块表、prefix 索引、驱逐/配额、事务/快照/页存储、指标）+ `ple` crate（`.ple` v1 图像） | Rust crates 静态编入 `shallow-infra-engine`；与主引擎组同进程同生命周期；**不是插件/不单独成进程** | 引擎独占 `runtime_root/store/` 与 **PLE 运行期临时 `.ple` 只读映射（`runtime_root/tmp/ple/<txid>/`，unlink 后映射存活）**；KV attention 热数据仍在 GPU HBM；PLE 只用 `ple` crate 临时转换/读取，不另造 loader；不跨进程 RPC、不进 Clevis 逻辑表；能力缺口见 §10（本地实现） |
| **量化 codec** | 首版内建 F16/Q8_0/Q4_0/Q4_K/Q6_K 枚举/块语义；后端提供 kernel | 核心 + backend 内部；不做通用动态 codec 回调 | 新 codec 需新增枚举/布局 + backend/ref 测试；不引入每 tensor 回调 ABI |
| **原生插件组 / aux worker** | `engine` 主组；可选 `sampler`/`observability` 等 aux 组，可同进程或拆到 `shallow-infra-worker` 进程 | 由 release manifest/部署策略声明；同组 C ABI 直连，跨组声明 shm/冷 RPC | 同组直连是默认；拆进程仅显式策略启用；指针级接口强制同组；冷控制才用 RPC（§2.11） |
| **Clevis v-kernel 插件** | `shallow-infra-control`、可选 `shallow-infra-ui` | Rust `cdylib`，Clevis ABI/v2.1；`layer v-kernel`；普通 trust | 薄控制/UI 适配；不含推理/权重加载/kernel；按 v-kernel pin 独立升级；不加入原生插件组、不共享指针/GPU 资源 |
| **Clevis kernel-public 内嵌服务** | `shallow-infra-embedded` | `layer kernel-public`；system trust；HostApi v10 + `CAP_KERNEL_SERVICE`；装入 `clevis-host` | 仅它运行内嵌宿主；由 Clevis 管理员安装/审核、kernel base revision 固定；kernel 提供受控 native-service 配置/生命周期；永不 `dlclose`；首版只服务一个 owner v-kernel |
| **Clevis kernel 本体** | repo/revision/pins、trust、LibraryCache、config 根/data_dir、映射/物理 store、v-kernel 生命周期、审计 | Clevis 既有/规划实现 | 不属于 Shallow Infra 仓库；本任务不修改 |

**关键取舍**：不把 backend/model 做成 Clevis 插件（否则每层/每 step 要过 Clevis 插件 ABI/生命周期，并绑死 Clevis 版本节奏）；也不把内嵌引擎塞进普通 v-kernel 插件（v2.1 无物理权重路径、无安全卸载契约）。**内嵌宿主走 kernel-public，控制/UI 走 v-kernel 普通插件；原生插件组只在 Shallow Infra 内部，默认同进程直连，跨进程仅显式 shm。**

### 1.5 宿主、实例、多模型/多 v-kernel 的“分行”

**宿主与资源不变量**：

- 一张 GPU 同一时刻只能被一个 Shallow Infra 引擎实例独占：要么 standalone `shallow-infra` 进程，要么 embedded kernel-public 服务；**不允许两者同时打开同一设备**（部署/启动校验，`DEVICE_BUSY`）。首版只有 1×MI50 16GB。
- standalone：每个 v-kernel 的 `shallow-infra-control` 指向一个 `engine_id`/socket；worker 只归属一个 v-kernel；Clevis host 重启不影响引擎。
- embedded：kernel-public 服务由 **一个 `owner_vkernel`** 拥有（配置字段）；仅该 v-kernel 的 `shallow-infra-control` 可调用；其他 v-kernel 返回 `PERMISSION_DENIED`/`ENGINE_BUSY`。owner v-kernel 停止时内核服务按约定 drain/停止引擎实例并释放 GPU（代码仍映射到 host 退出）；其他不拥有 GPU 的 v-kernel 正常存在。kernel-public 服务实例不缓存 v-kernel 私有状态到 static；引擎对象由 `EngineRuntime` 实例持有。
- 可选 aux 组（如 sampler/observability）可由原生 supervisor 作为 `shallow-infra-worker` 启动；embedded 场景下 aux worker 在 `clevis-host` 外，经声明 shm 或冷 RPC 连接；当主宿主/引擎退出时，aux worker 必须检测到通道 EOF/心跳超时并释放资源退出或被 supervisor 回收（§2.11）。
- 一个引擎内可加载多个模型（受 16GB HBM 预算），但首版同一时刻一个活跃模型版本做生成，其他 registered/loaded-idle；热切换/回滚走排空/generation 引用计数。
- **嵌入式 NexusDB 独占**：每个引擎实例独占打开自己的 `runtime_root/store/`（NexusDB `data_dir`；同一 data_dir 单嵌入进程独占，`NexusDb::close` 在仍有 `Database`/`Table` 句柄时返回 `ActiveHandles`）；standalone 与 embedded 两种宿主都一样。Clevis P4 若在 kernel 侧使用 NexusDB，必须是独立 data_dir/独立实例/独立锁，绝不与引擎共享（§10.8）。aux worker 不打开 store、不读 PLE 临时映射。

**示例行（首版只有 1a 或 1b 之一，二者互斥于同一 GPU；第 2/3 行为后续）**：

| 行 | 宿主模式 / 进程 | 归属 v-kernel | 插件组与位置 | `engine_id` / GPU | 说明 |
| --- | --- | --- | --- | --- | --- |
| 1a | standalone / `shallow-infra` 进程 | `inference` | `engine` 组在 standalone 进程；aux 默认不拆 | `mi50-0` / `gfx906:0` | 首版交付；崩溃/升级隔离最好；控制经 socket |
| 1b | embedded / `clevis-host` 内 kernel-public | `inference`（owner） | `engine` 组内嵌在 kernel-public 服务；aux 可选外部 worker | `mi50-0` / `gfx906:0` | 首版同时交付；与 clevis-host 同生共死；需系统信任安装 |
| 2（后续） | standalone / 独立进程 | `work` | 各 `engine` 组独立 | `mi50-1` / `gfx906:1` | 多卡时每卡一行；不跨 v-kernel 共享 worker |
| 3（后续） | embedded 多 v-kernel 共享 | 不推荐 | 需引擎内租户隔离/配额 | `mi50-0` 共享 | 首版禁止：kernel-public 虽 kernel 级，但首版一个 owner_vkernel 独占 |

**Clevis 侧“分行”**：`vkernel.json` 只存控制元数据（插件 pins、`kernel_services` 子集等）。`shallow-infra-control` 的 `_config` 逻辑行（物理 store）存 `host_mode`（`standalone`/`embedded`）、`engine_endpoint`（standalone socket）或 `kernel_service_id`（embedded）、允许的 `model_id`/配额/默认模型；模型 manifest 索引/active 版本写业务逻辑表。**插件组/进程拓扑属于 Shallow Infra release manifest + 部署配置，不塞进 `vkernel.json` 或 `clevis.conf`**。

### 1.6 仓库即插件整合包：目录、bundle 与 kernel-public 安装件

`shallow-infra` 仓库同时是 Clevis bundle 根目录与 Shallow Infra 源码仓库：

```text
shallow-infra/
  bundle.clevis                           # 只列普通 v-kernel 插件（control / ui）
  README.md
  plugins/
    shallow-infra-control/                # layer v-kernel；mount /shallow-infra；控制面 RPC
      plugin.clevis  Cargo.toml  src/
    shallow-infra-ui/                     # 可选：设置页/状态/模型管理视图；经 /ui/bridge
      plugin.clevis  Cargo.toml  src/
  engine/
    Cargo.toml                            # workspace（不进入 bundle.clevis）；pin nexusdb + ple（同 repo crates/ple）到只读核对 commit
    crates/
      shallow-infra-engine/               # 宿主无关核心：EngineRuntime/生命周期/插件组编排
      shallow-infra-core/  shallow-infra-scheduler/  shallow-infra-kv/  shallow-infra-store/
      shallow-infra-model/ shallow-infra-abi/ shallow-infra-server/ shallow-infra-client/
      shallow-infra-transport/            # shm ring/tensor 协议、fd 传递、布局哈希、通道生命周期
      # 注：shallow-infra-store 是 NexusDB 嵌入适配层（KV 页/事务 API、PLE 运行期转换/映射、store 生命周期/指标）；NexusDB 源码不复制进本仓库
    hosts/
      shallow-infra-standalone/           # bin `shallow-infra`（serve）；systemd/supervisor
      shallow-infra-embedded/             # cdylib：kernel-public 服务；C ABI；加载进 clevis-host
    workers/
      shallow-infra-worker/               # 可选 aux 组进程（同 release 构建）
    backends/
      shallow-infra-backend-amd/          # C++/HIP 后端插件（首版 gfx906）
      shallow-infra-backend-ref/          # CPU 参考后端（无 GPU CI）
      shallow-infra-backend-mock/         # 故障注入后端
    models/
      shallow-infra-model-qwen4-moe/      # 首版真实模型插件：Qwen4-35B-A3B MoE + MTP + Qwen4 tokenizer/template
      shallow-infra-model-llama/          # 可选：dense 简化回归/对拍（非首版主轴）
  packaging/
    kernel-public/shallow-infra-embedded/ # 系统信任安装件（plugin.clevis + lib + .sig；不进 bundle.clevis）
    systemd/shallow-infra.service
    release-manifest.schema.json
    deployment/{default.json, standalone-aux-split.json, embedded.json, host-direct-qwen4.json}
  scripts/build-release.sh                # 同一 commit 构建 standalone + embedded + 插件 + 清单
```

`bundle.clevis` 只做普通 v-kernel 插件索引（已核对当前 Clevis `BundleManifest` 语法：`bundle <id> <version>`、必填 `description`、必填 `plugins { ... }`，相对路径且禁止逃逸/重复/冲突）：

```clevis
bundle shallow-infra-bundle 0.1.0
description "Shallow Infra Bundle for Clevis: control-plane plugins and UI; hot path stays in Shallow Infra hosts"
plugins {
  plugins/shallow-infra-control
  plugins/shallow-infra-ui
}
```

加载语义（已核对当前 Clevis 实现/文档）：Clevis 发现 `bundle.clevis` 后按清单顺序加载所列插件目录并停止递归扫描该 bundle 目录；缺失目录/清单、重复目录/插件 ID、插件间重复 mount/provide 及路径逃逸都会拒绝。bundle 只是索引，每个列出的目录仍必须有自己的 `plugin.clevis`。

`shallow-infra-control` 仍是普通 v-kernel 插件（v2.1 设计语法示意；当前 main 尚未实现 `layer`/HostApi v10，实际以 Clevis ABI/manifest 校验为准；mount/provide 路径仅为示意）：

```clevis
plugin shallow-infra-control 0.1.0
description "Shallow Infra control-plane adapter for standalone or embedded host"
layer v-kernel
mount /shallow-infra
state 1
concurrency 4
provide /shallow-infra/control 1 {
  description "Low-frequency control/status/audit API; never proxies token stream"
  rpc status(bytes) -> bytes
  rpc model_register(bytes) -> bytes
  rpc model_load(bytes) -> bytes
  rpc model_unload(bytes) -> bytes
  rpc model_activate(bytes) -> bytes
  rpc metrics_snapshot(bytes) -> bytes
  rpc config_get(bytes) -> bytes
  rpc config_set(bytes) -> bytes
}
```

**内嵌宿主安装件**（单独放在 `packaging/kernel-public/shallow-infra-embedded/`，**不在 `bundle.clevis` 的 `plugins {}` 中**；v2.1 设计语法示意）：

```clevis
plugin shallow-infra-embedded 0.1.0
description "Trusted embedded Shallow Infra host (kernel-public service; never dlclosed)"
layer kernel-public
state 1
concurrency 1
# 导出 kernel service 接口 shallow-infra.embedded 1；不挂入 v-kernel 命名空间
```

**为什么不能把 `libshallow-infra-embedded.so` 放进 `bundle.clevis` 的插件列表**：普通 bundle 导入流程按 v2.1 只能安装普通（max `v-kernel`）插件；而 `kernel-public` 必须 `trust_class=system` + HostApi v10 + `CAP_KERNEL_SERVICE` + kernel 接口审查，且由 kernel base revision 统一 pin。普通导入**不能自升**。因此：**Shallow Infra Bundle = 一个发布单元（release）**，包含普通 Clevis 插件包、standalone/embedded/kernel-public 安装件、release 清单与签名；但 Clevis 普通 repo 只接收 control/UI 两个 v-kernel 插件，内嵌安装件必须由具备 system trust 的 Clevis 管理员按 kernel 维护流程安装并启用（没有该权限时只能使用 standalone 宿主）。

### 1.7 打包、加载、信任、升级与回滚

| 对象 | 打包/存储 | 加载/运行 | 信任边界 | 升级/回滚 |
| --- | --- | --- | --- | --- |
| Clevis 控制/UI 插件（`shallow-infra-control`、`shallow-infra-ui`） | 标准 Clevis 不可变 package（`.clevis-packages/<plugin_id>/<version>-<hash12>/`）；repo 在 `<data_dir>/kernel/repo/`；发布顺序 package → revision → head | 由 Clevis kernel 按 v-kernel pins 加载；`layer v-kernel`；共享 LibraryCache；每 v-kernel 独立逻辑实例 | 普通（ordinary）；不能挂 `/system`、`/common`；仅 `/shallow-infra` + `/ui/*`；可选签名按 Clevis trust policy | 走 `vkernel.upgrade/rollback`；旧 generation drain 后回收；**不重启/不卸载推理引擎**；只影响控制面；embedded 下控制插件升级后可重连 kernel service |
| standalone engine release | 签名 release（`shallow-infra-<ver>-linux-x86_64-gfx906.tar.zst`）：`bin/shallow-infra`、插件/库、`shallow-infra-release.json`、`.sig`；解包到 `<data_dir>/services/shallow-infra/releases/<version>-<digest>/`，不可覆盖 | systemd/`shallow-infra-supervisor` 启动；独占 GPU；动态加载 backend/model（校验 ABI/digest/target） | 不在 Clevis trust 内；由独立发布签名/摘要固定，操作员安装时信任；控制插件只读状态/摘要 | supervisor 启新进程→健康检查+加载模型→切换 endpoint→旧进程排空后停止；失败回滚旧 release；独立于 Clevis 插件回滚；兼容矩阵由 `shallow-infra-release.json` 声明 |
| **embedded kernel-public 安装件** | 单独签名安装件：`plugin.clevis`（`layer kernel-public`）+ `libshallow-infra-embedded.so` + 清单/可选 `.sig`；存放在系统信任源（具体路径由 Clevis 管理员安装流程定义）；**不由普通 bundle 导入** | 由 Clevis kernel 在 `clevis-host` 内加载；`system` trust + HostApi v10 + `CAP_KERNEL_SERVICE`；kernel 通过受控 native-service 配置启动 `EngineRuntime`；库映射持有到 host 退出、**永不 `dlclose`** | **必须 system trust + kernel 接口审查**；普通外部 bundle 无资格；若管理员不安装/不信任，内嵌模式不可用（不是降级到普通插件） | **升级 = 排空内嵌引擎 → destroy 实例 → 停止/重启 `clevis-host` → 新 kernel base revision 加载新版本**；MVP **不支持**同进程加载第二版本/热替换/`dlclose`。回滚走旧 base revision + host 重启；主引擎停机窗口需显式展示 |
| 可选 aux worker（`shallow-infra-worker`） | 与 release 同签名；部署在 `<data_dir>/services/shallow-infra/releases/<ver>-<digest>/`；不是 Clevis 插件 | 原生 supervisor 启动；与主引擎按声明 shm 通道/fd 握手；无 GPU 独占权（除非部署策略另有设备） | 原生进程信任，同 UID/0600 memfd；不属于 Clevis trust；不受 v-kernel 控制面直接管理 | 随主 release 升级/回滚；主引擎 drain 时一起停止；崩溃由 supervisor/主引擎处理通道重建或失败请求 |
| 权重 blob | 见 §4：`<data_dir>/blobs/weights/<model_id>/<manifest_digest>/`（不可变） | 主引擎组 mmap/流式 H2D；standalone 由 supervisor 配置，embedded 由 kernel 受控配置给 weights root；v-kernel 插件拿不到路径 | 摘要 + manifest 校验和（可选签名）；与 Clevis repo 包分离 | 新版本并存；active 版本指针原子切换；见 §4.6 |

**加载顺序（standalone）**：

1. 管理员/部署脚本安装并校验 release，启动 `shallow-infra`（systemd/supervisor）；引擎打开 GPU、加载 backend/model、必要时启动已声明的 aux worker 并建立 shm 通道。
2. `clevis-host` 启动后加载 `shallow-infra-control`（v-kernel）；从物理 `_config` 取 `host_mode=standalone`、`engine_endpoint`、允许模型/配额。
3. 控制插件经 0600 Unix socket/同 UID 连接引擎，校验 release/模型摘要/健康；不匹配只报错，不自动放行。
4. UI/控制操作经 control RPC → 引擎管理接口；权重加载由引擎从 weights root 完成。
5. 引擎不可用时控制插件报 `DEGRADED`，可请求 supervisor 重启（若部署授权）；控制插件永不执行 HIP、不 spawn 引擎。

**加载顺序（embedded）**：

1. Clevis 管理员把 `shallow-infra-embedded` 安装件放入 system-trust 源，写/确认 kernel 的受控 native-service 配置（`weights_root`、`runtime_root`、`device_id`、`owner_vkernel`、HTTP listen、`autostart`、drain 超时），并把 kernel base revision 固定到该 artifact。**这一步无法由普通 `clevis repo import` 完成**。
2. `clevis-host` 启动/维护窗口后，kernel 加载 kernel-public 服务并在受控生命周期内启动 `EngineRuntime`（独立线程/流；HTTP 绑定 `127.0.0.1:<ephemeral>`）；库引用被内核永久持有至 host 退出。
3. owner v-kernel 启动时，其 `shallow-infra-control` 以 `host_mode=embedded` + `kernel_service_id` 调用 `kernel_service_call` 查询状态/端点/摘要；kernel 校验调用 vk 是否为 owner（及其他规则）。
4. 客户端直接访问 embedded HTTP 端点（loopback + Bearer token）；Clevis UI/control 只展示端点/状态。
5. 停止/升级：owner v-kernel 或维护流程先让引擎 drain（停止接新请求 → 在途完成/超时失败 → destroy 实例/join 线程/释放 GPU），随后**停止并重启 `clevis-host`** 才能加载新 release；旧库在本 host 生命周期内保持映射但不再有活跃线程/GPU 资源。**禁止** `dlclose`/同进程热替换。

### 1.8 与 Clevis v2.1 约定的对齐表

| v2.1 约定 | Shallow Infra 对应做法 | 状态/注意 |
| --- | --- | --- |
| config 根只放极小 `clevis.conf`（+可选 `config.lock`） | 不在 config 根写模型配置、日志、权重、DB、socket、release；`clevis.conf` 仅含 Clevis bootstrap | 对齐 |
| 用户选定 `data_dir` 存大/可变数据；v-kernel 插件 state/config 只进物理 store 逻辑表 | control 插件的 `host_mode`/endpoint/配额、模型 manifest 小文本、active 版本写该 v-kernel 物理 store 逻辑表（`kernel_data_call`）；`services/shallow-infra/` 与 weights root 是原生服务/引擎数据区，不冒充 Clevis 表 | 需 Clevis kernel 在 data_dir/迁移/GC 中预留（§1.9） |
| 大权重不进 `clevis.conf`/JSON/DB | 权重仅在 `<data_dir>/blobs/weights/...`（或备选 `services/shallow-infra/weights/`）；Clevis 物理 store 只存 manifest 摘要/策略，不存权重字节 | `blobs/weights` 需 kernel 明确保留，待 Q6 确认 |
| v-kernel 插件拿不到 `data_dir`/物理路径 | `shallow-infra-control` 不接收/不拼路径；standalone 用逻辑 endpoint；embedded 只拿到 kernel 返回的状态/端点/摘要，不拿路径。**embedded 引擎自身作为 kernel-public 系统服务，由 kernel 受控 native-service 配置获得路径** | 对齐；普通 v-kernel 插件永远没有路径 |
| kernel-public 需 `system` trust + HostApi v10 + `CAP_KERNEL_SERVICE` | **embedded 宿主正是 kernel-public 服务**（`shallow-infra-embedded`），仅由 Clevis 管理员/system-trust 安装；普通 bundle 仅含 v-kernel control/UI。不把普通插件提权 | 对齐；需要 v2.1 落地 kernel-public 服务配置/生命周期/无卸载 pin（§1.9） |
| 仓库不可变 package + revision + pin；kernel base 锁 kernel-public；普通 v-kernel 插件独立 pin | control/UI 走标准 repo/pin/rollback；standalone release 单独签名/pin；embedded artifact 进入 kernel base revision（由 kernel 统一 pin），不在 v-kernel `pins` 中；不由普通 repo 导入 | 对齐；两套清单由 `shallow-infra-release.json` 绑定 |
| 单宿主进程 1 kernel : N v-kernel；native 插件非安全沙箱；同地址空间 | **embedded 引擎在 `clevis-host` 地址空间内运行**（只在 kernel-public 服务里）；v-kernel 插件仍与它逻辑隔离、不共享指针/库全局状态；standalone 引擎在独立进程。两种模式下 native 插件都不是安全沙箱 | 与 v2.1 兼容；embedded 明确接受同生共死/崩溃域扩大 |
| 当前 main 仍是 ABI 6/HostApi 9；v2.1 未落地 | 控制插件按 v2.1 目标契约定接口；standalone 可先用原生 CLI 验证；embedded 必须等 v2.1 kernel-public/v10/KernelHarness 可用后做真实集成（期间可用 host harness 测 C ABI/生命周期） | 真实缺口；见 Q9/§7 |

### 1.9 数据/状态边界与需 Clevis 确认的集成点

| 数据 | 位置/所有者 | 是否进 Clevis 逻辑表/DB | 说明 |
| --- | --- | --- | --- |
| 设备/后端能力、小 manifest、active 版本、配额/策略、默认模型、control 配置（host_mode 等） | 该 v-kernel 物理 store（逻辑表），由 `shallow-infra-control` 经 `kernel_data_call` 读写 | 是（小元数据） | 不含权重、token 日志、KV 张量、插件组共享内存内容 |
| weights、tokenizer、预打包缓存、plan cache、运行日志、embedded native-service 配置 | `<data_dir>/blobs/weights/`、`<data_dir>/services/shallow-infra/`；主引擎独占；embedded 的权重路径/设备/owner/监听由 **kernel 控制 store 中的 native-service 配置** 提供（不是插件 JSON/clevis.conf） | 权重否；kernel native-service 小配置属于 kernel 控制面元数据，放物理控制 store，不放 JSON | Q6 若否，则备选 `services/shallow-infra/weights/` |
| **KV cache（逻辑页/块表、prefix 索引、驱逐/配额、快照/offload 页）** | 嵌入式 NexusDB `data_dir`：`<data_dir>/services/shallow-infra/store/`（主引擎独占、单实例锁）；KV attention 活跃数据仍在 GPU HBM arena | 否（不进 Clevis 逻辑表/DB/JSON） | P1 默认运行时数据/非持久（ephemeral/relaxed 待 §10 确认）；offload/快照 P2/P3 可选且默认关；Clevis 不把它当 blob 扫描；P4 kernel 数据面不同实例 |
| **PLE 表（运行期临时 `.ple` v1 图像：per_layer_token_embd；P0 确认无独立 engram 表）** | `services/shallow-infra/tmp/ple/<txid>/`（NVMe；每次启动从 GGUF 经 `ple` crate 临时转换，只读 mmap 后立即 unlink；**不在 weights root**；manifest 只记来源张量/转换规格，不记 digest/pin/generation） | 否（manifest 的转换规格小文本可进该 v-kernel 逻辑表） | 不另造 loader；**不保留长期 `.ple` 资产**、不做 GC/备份；unlink 后当次运行仍占约 19.07 GiB 磁盘页到映射关闭；失败/崩溃残留由启动清扫；Qwen4 图像按 v1 规则 ≈19.07 GiB（P1 实测） |
| **专家缓存 / 预测器（运行时）** | GPU expert cache（VRAM，默认 10.742 GiB）、host expert tier（L0–L39 19.922 GiB mmap/页缓存）、CPU 预测 sidecar（int8 约 21MB + 小缓冲）；预测器 checkpoint 作为模型附属小文件由 manifest/release 记 sha256 | 否 | 不持久化、不进 NexusDB/Clevis；重启重建；预测器不占显存、不 mlock；GPU expert cache 不写入 `store/` |
| 调度队列、采样 RNG、shm channel/tensor 区 | 主引擎组主机内存（+ GPU HBM 张量区）；aux 组只经声明 shm 连接 | 否 | 纯热数据；不跨进程共享 KV/PLE |
| 请求日志/trace/指标 | 引擎日志/stdout + Prometheus 内存指标；可选 OTLP | 仅生命周期审计与聚合快照 | 不逐 token 写 Clevis DB |
| Clevis 插件配置/状态（control 的 host_mode/endpoint/配额） | 该 v-kernel 物理 store `_config`/`_state` | 是 | 无 JSON 文件 |

**必须与 Clevis 侧确认/在 v2.1 落地时补齐的三个集成点（本任务不改 Clevis 代码）**：

1. **原生服务区与权重命名空间**：kernel 在 `<data_dir>` 预留 `services/shallow-infra/`（runtime/releases/cache/logs、aux channels、**`store/` 嵌入式 NexusDB data_dir**、**`tmp/ple/` 运行期临时转换区**）与 `blobs/weights/`（只放大权重/tokenizer/预测器小文件，**不放 `.ple` 资产**，kernel 不分配为 opaque `blob_uid`）；迁移/备份/GC 识别这两个原生服务区且不扫描/不打开 `store/`、不备份 `tmp/ple/`；迁移前要求引擎停机/排空并关闭 NexusDB、释放 PLE 映射。
2. **v2.1 ABI 落地**：`kernel_data_call`、`vkernel_id`、`kernel_service_call`、`layer`、HostApi v10、`CAP_KERNEL_SERVICE` 目前是设计项；`shallow-infra-control` 与 embedded 服务都需要 v10 SDK/KernelHarness 才能做真实集成测试；当前 main 上只能做独立引擎/原生 harness，临时 v9 shim 不作为最终接口。
3. **kernel-public 内嵌服务契约（v2.1 尚未定义，必须补齐才能交付 embedded）**：
   - **服务配置**：kernel 控制 store 中保存 admin 写入的 native-service 配置（artifact digest、weights_root、runtime_root、device_id、owner_vkernel、HTTP listen、autostart、drain 超时），由 kernel 校验并传给服务；不写 `clevis.conf`/`vkernel.json`/插件 JSON。
   - **生命周期**：kernel 负责在 owner v-kernel 启动/停止、kernel base 升级、host 退出时调用引擎的 start/drain/destroy；owner v-kernel stop 必须停止引擎并释放 GPU；服务代码映射保留到 host 退出。
   - **无卸载 pin**：kernel 的 LibraryCache 必须为 embedded artifact 持有永久引用/`pinned_until_exit` 租约，即使 kernel base revision 切换/引用归零也**不得 `dlclose`**（直到 `clevis-host` 退出）；没有这个保证就不能安全启用 embedded。

### 1.10 MI50 主机直装部署拓扑（无容器，Clevis + Shallow Infra + 模型同机）

用户已决定**不采用容器**，Clevis、Shallow Infra、模型直接部署在同一台 MI50 主机 `wpp@192.168.31.121`（实测环境见 §3.1、[I3] 审计与 [I5] P0 基线）。

**建议目录/端口（待用户确认；不修改现有模型目录）**：

```text
~/.clevis/clevis.conf                         # 极小 config 根；只含 data_dir 与 Clevis bootstrap
/home/wpp/shallow-infra-data/                 # 建议 data_dir（用户选择；NVMe P0 复核剩 216 GiB；与模型同 ext4 便于 hardlink）
  blobs/weights/Qwen4-35B-A3B-UD-Q4_K_XL/<manifest_digest>/   # 两分片 (33.740 GiB) 只读/hardlink 导入（不复制；mmproj 忽略）
  # 注：weights root 下不再保存 .ple 长期资产；每次启动临时转格式见下一行
  services/shallow-infra/tmp/ple/<txid>/per_layer_token_embd.ple  # 运行期临时 .ple（≈19.07 GiB，mmap 后 unlink；每次启动重转）
  services/shallow-infra/{releases,state,cache,run,logs,secrets}/
  services/shallow-infra/store/                # 嵌入式 NexusDB data_dir（KV/SSM 逻辑/页/prefix/可选 offload；单实例独占，Clevis 不扫描）
~/shallow-infra-p0/rocm/opt/rocm-6.3.3/        # P0 已验证用户前缀 ROCm 6.3.3（约 1.2GB）+ syslibs/ + env.sh；无 sudo/无系统改动
~/shallow-infra-p0/debs/                       # 可选包缓存（378MB，可删）
~/shallow-infra-p0/                            # P0 构建/基准/日志目录（不改 ~/llama-src、~/models）
/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/    # 现有只读模型源（目录 34.59 GiB；llama.cpp 仍可回退使用）
```

- **服务形态**：standalone：`shallow-infra` systemd 用户/系统服务（按用户授权；默认 `LimitMEMLOCK=8MiB` 保持，提升见 §3.8）；embedded：`clevis-host` 同机进程内 kernel-public 服务；两者都在本机，不引入容器/远程 daemon。工具链通过 `source ~/shallow-infra-p0/env.sh`（只能放在用户前缀，不写系统路径）启用。
- **嵌入式存储（NexusDB）**：主引擎独占 `services/shallow-infra/store/`；启动时打开 NexusDB（单实例锁），并从 GGUF 临时转换 PLE 为 `.ple` 图像、校验后只读 mmap 并 unlink；停止/升级时先 drain、释放 KV/PLE 句柄再 `close`（`ActiveHandles` 视为失败）。若 Clevis P4 kernel 侧也使用 NexusDB，必须独立目录/实例（§10.8）；不与引擎共享。
- **网络与延迟**：引擎/控制/Clevis 全在本机；推理 API 默认 `127.0.0.1:<端口>`（初版建议选不同于 8080 的端口，如 8090，避免与现有 llama-server 冲突）；`shallow-infra-control` 的 standalone 控制走本机 Unix socket，embedded 走同进程 kernel_service_call；aux 插件组走本机 `memfd + SCM_RIGHTS` 共享内存；**Clevis 控制/UI 不代理 token 流，不经 SSH/网络转发做推理**。
- **与现有 llama-server 共存/迁移**：`llama-server`（`127.0.0.1:8080`，Vulkan，非 systemd，由 `/home/wpp/launch_server.sh` 启动）保留为回退；**P0 已在 26s 窗口停原 PID 83784、运行 hip_bench 并按原脚本/environ 恢复为 PID 108326（health ok；VRAM 14.783→0.491 GiB idle）**；后续 P1/P2 串行基准仍需按窗口协调；新引擎初版监听独立端口（如 8090），**不改 `~/llama-src`、不改 `~/models`**；P2/P3 达标后再讨论端口/服务切换（切换前不能让两个服务同时抢 15.984 GiB GPU）。
- **安全边界（补现有服务缺口）**：现有 llama-server 日志提示未设 API key 且 CORS 全开（虽仅绑定 127.0.0.1）；新引擎必须默认 Bearer token（`secrets/` 0600）、绑定 loopback、默认禁用通配 CORS、控制 socket 0600/同 UID、数据目录 0700；Clevis v-kernel 插件不拿模型/权重路径；SSH 密码/密钥/API token 不入代码/文档/日志。无容器隔离意味着更依赖：standalone 进程隔离或 embedded kernel-public 的 system trust/审查、最小权限运行（`wpp` 用户）、显式列出测试/安装步骤；不执行未授权的系统级改动（当前无免密 sudo）。
- **监控/日志**：引擎 `/metrics`（loopback）与结构化日志（stdout/journald 或 `services/shallow-infra/logs/`）；Clevis UI 取低频聚合；不假设已有 Prometheus/Grafana/OTel 栈（审计未发现），可选后续安装但不在首版强制。

## 2. 跨后端 ABI 与插件机制

### 2.1 设计原则

- **冷边界宽、热边界窄**：加载/编译期可以多几次调用（建图、编译 plan、分配显存），运行期每 step 只过窄边界一次。
- **核心认识图，后端认识硬件**：模型插件只描述“计算了什么”（规范图 + 权重映射）；后端决定“怎么在 gfx906 上算”（tiling、融合、LDS、指令、布局）。核心不暴露每个 kernel 的参数。
- **后端拥有其内存/流/布局语义**：KV 管理器持有逻辑块与配额，但块内布局由后端协商；`shallow-infra-backend-amd` 可以定义自己的 HBM 对齐、KV 排列、预打包权重布局。
- **ABI 是 C，不是 Rust**：Rust 核心内部可用 trait/泛型；跨 `cdylib` 只传 `#[repr(C)]`、固定宽度整数、不透明句柄、调用方提供的 buffer。C++/HIP 是实现语言，不是 ABI。
- **不允许每算子降级/大量可选回调**：后端不支持某算子/量化类型时，在 plan 编译阶段返回结构化错误；不做“逐算子猜一个通用库 fallback”导致性能不可预测。

### 2.2 路线对比与推荐

| 路线 | 评价 | 结论 |
| --- | --- | --- |
| **Rust trait object / Rust ABI 跨 dylib** | Rust 无稳定 ABI；编译器版本、allocator、panic/unwind、泛型单态化都耦合；C++/HIP 侧无法直接实现；每次调用可能有动态分发/vtable | 核心内部可用 trait；**跨插件边界不用** |
| **C++ 虚接口跨 dylib** | 依赖同一 C++ 标准库/编译器/异常/RTTI；跨编译器脆弱；HIP 侧看似方便但把后端锁死在 C++ 生态 | 后端内部可用 C++ class；**跨边界不用** |
| **版本化 C ABI + 不透明句柄 + 函数表（推荐）** | 稳定、语言无关、易做 ABI 校验和测试；需要手写薄封装与明确所有权；加载期可稍啰嗦 | **采用**：`shallow-infra-abi` 定义 backend/model 两套小函数表 |
| **模型插件/执行器逐算子回调（graph callback）** | 每次算子都跨 FFI，无法融合、无法整体调度，ABI 暴露全部算子，版本爆炸；pip 式优雅但性能税高 | **不用于热路径**；只在加载期让模型插件通过宿主 IR builder 建图 |
| **通用图 IR + 运行时逐算子 dispatch** | 适合编译器/框架，但 ABI 需要覆盖所有 shape/attr/内存计划；每次 dispatch 开销大 | **加载期 IR + 后端整图编译**；运行时只保留 plan 句柄 |
| **预编译 plan（加载期 compile、运行期 execute）** | 把图融合、tiling、workspace、KV 布局一次性定下来；每 step 一次进入后端；plan 可缓存 | **采用**：首版内存中编译；P2 后可加磁盘 plan cache（需 ABI/后端/digest 校验） |

### 2.3 热路径调用频次

```text
加载期（冷）：
  core: 解析 model manifest / config / tokenizer
    → model plugin (shallow-infra-model-*): describe / map_weights / build_graph(IR)
    → backend (shallow-infra-backend-*): negotiate kv_layout(model shapes)
    → backend: compile_plan(IR, weight layout, quant types, dev props, limits) → Plan
    → 分配 weights / KV slabs / workspace（backend allocator）
    → plan 校验 + 预热（可选，加载时跑一个 dummy step）
运行期（热）：
  每个 scheduler step：
    core 组装 StepParams（设备指针、block table、token 位置、采样索引）
    → backend: execute_step(plan, step_params, stream)   // 1 次 C ABI 调用/step
    → backend 内部启动多个 GPU kernel（对核心不可见）
    → stream/event 完成 → D2H logits（仅需要的行）
    → CPU 采样/去分词 → 下一 step
卸载/替换：drain → plan_destroy → model/backend 引用归零 → 停进程或新一代 release
```

每个 step 通常对应“一批请求各生成 1 个 token”或“chunked prefill + decode 混合批”，不是每个 token 单独一次进程调用；即使 batch=1，也只是每 step 一次 C ABI，**不是每层/每算子一次**。同一请求的下一 token 依赖采样结果，所以单请求 decode 无法把两次 step 合并；这属于模型自回归依赖，不是边界开销。

### 2.4 后端能力接口（Backend ABI v1）

以下为能力组与调用频率；“v1 冻结最小集”，后续只 append。

| 能力组 | 主要函数（示意） | 调用频率 | 要点 |
| --- | --- | --- | --- |
| 描述与协商 | `backend_descriptor()` → 版本、`struct_size`、`backend_id`、`target_arch`（首版 `gfx906`）、ABI major/minor、capabilities 位图、支持 dtype/quant/op set 版本、`build_id` | 加载一次 | loader 先查版本/目标/必需能力，再调用任何其他函数；不匹配则拒绝加载 |
| 设备发现/打开 | `device_count`、`device_props`、`device_open/close` | 启动/加载一次 | 返回架构名（gfx906）、CU 数、LDS/VGPR、HBM 总量、可用显存、时钟/温度可查询标志；以 `hipGetDeviceProperties`/`rocminfo` 实测为准 |
| 内存 | `alloc(device, bytes, align, mem_kind) → Buffer`、`free`、`mem_info`、`host_alloc_pinned/free`、`copy_async`、`memset_async` | 加载/KV 初始化/请求步骤（小块） | 后端管理 HBM 池/大块 slab；KV 管理器只持有 Buffer/offset；主机 pinned buffer 用于异步 H2D/D2H；禁止热路径里频繁 `malloc`/同步拷贝 |
| 流/事件/同步 | `stream_create/destroy`、`event_create/destroy/record/wait`、`stream_sync`、`device_sync`、`memcpy_async` | 每个 step 若干事件 | 计算流 + 拷贝流；block table H2D、logits D2H、权重加载；核心通过 event 等待，不忙等 |
| KV 布局协商 | `kv_layout_for(model_shapes, dtype, max_ctx, options) → KvLayoutDesc` | 模型加载一次 | 返回 `block_tokens`、各维 stride、对齐、页大小、支持的 `head_dim`/量化模式；核心负责块池/block table/哈希，后端负责块内物理布局与 kernel 访问 |
| Plan 编译 | `compile_plan(graph_view, weights_binding, kv_layout, limits, options) → Plan`、`plan_info`、`plan_destroy` | 模型加载/重载一次 | 后端可融合、重排/预打包权重、选择 tiling、计算 workspace；不支持的 op/quant/shape 返回结构化错误（含 op 名、shape、quant、后端能力）；同一 (model digest, backend build, device props, limits) 可缓存 |
| 执行 | `execute_step(plan, step_params, stream) → status` | **每 scheduler step 一次** | `step_params` 只含固定宽度字段/设备指针：活跃序列数、每序列 token 范围/位置、block table 设备指针、logits 行索引；**v1.1 append（`struct_size` 判定，旧后端忽略）：`slot_map_dev`/`slot_map_generation`（本 step 只读的专家槽位映射，双缓冲切换后的地址）与 `router_probs_out`（可选 router probs 异步输出缓冲，不在热路径同步读取）**；不传每个 block 的单独参数，不传回调；采样不在后端（MVP 在 CPU） |
| **MoE router probs 导出（v0.5 新增能力）** | `moe_router_probs_out`（plan 提供的 device/host-visible 缓冲；或写入 device 小缓冲后 copy stream 异步 D2H + event） | 每层/每 token 一次小传输（异步） | 供 CPU 预测 sidecar 使用；**不得回到“每层 `tensor_get_async + synchronize` 阻塞计算”**；probs 缓冲计入 ≤8MiB pinned 预算或走非锁页异步拷贝；不提供/失败时预测器停用（退化到 demand/预热），不影响正确性 |
| **专家槽位/异步装载协作（v0.5 新增能力）** | plan 接收双缓冲 slot map；引擎/装载线程通过后端 `copy_async`/event/fence 上传到空闲槽/staging；`slot_map_commit` 在 token 边界切换 | 每 token/每 step 一次 | 槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch/generation；只在 `READY && !IN_USE` 槽淘汰；当前计算槽 pin 到本层/本 step 结束；旧 DMA 用 fence/generation 防覆盖；backend 不在计算中替换 in-use 槽 |
| 遥测 | `query_telemetry(device, out) → status` | 1 Hz 后台轮询 | HBM 使用、温度、功耗、时钟/降频、ECC/错误（能拿到才填，拿不到标 `UNKNOWN`）；不阻塞 token 路径 |
| 错误/超时/毒化 | `last_error`、`backend_health`、`drain` | 出错时/卸载时 | 异步错误在 event/stream 同步时暴露；`execute_step` 异步返回，调度器在完成事件上做超时；GPU fatal/sticky 错误把后端标 `POISONED`，不再复用其缓冲/plan，由 supervisor 重启 worker |
| 调试/算子级入口（可选） | `launch_op_debug` 或 kernel 目录 | 仅测试/工具 | 不用于模型执行；避免成为运行时 fallback 路径 |

**所有权规则**：

- 所有 `Buffer/Stream/Event/Plan` 是不透明句柄，由后端创建/销毁；核心永不 `free` 后端内存，后端永不释放核心内存。
- 输入/输出张量用 `device_ptr + offset + shape/strides + dtype` 描述；权重由核心在加载期通过后端分配并绑定到 plan；KV slab 由核心调用后端 allocator 分配并把基址/stride 放进 plan。
- 字符串用 `ptr + len`（UTF-8，非 NUL 依赖）；错误码固定 `int32_t`；跨 FFI 不允许 panic/exception；Rust 侧边界 `catch_unwind`，C++ 侧 `noexcept` 并捕获 HIP 错误。
- ABI 结构固定宽度：`uint32_t/uint64_t/int32_t`，不使用 `usize/size_t` 作为跨边界字段（避免 32/64 位差异；首版只支持 64 位 Linux x86_64）。

**Step 参数示意（固定宽度，无变长回调）**：

```c
#define SI_BACKEND_ABI_MAJOR 1
typedef struct {
    uint32_t struct_size;
    uint32_t num_seqs;            // 本 step 活跃序列数
    uint32_t total_new_tokens;    // prefill chunk + decode token 总数
    uint32_t max_blocks_per_seq;
    uint64_t block_table_dev;     // int32 [num_seqs, max_blocks_per_seq] 设备地址
    uint64_t seq_meta_dev;        // 每序列：start_pos、num_new、num_blocks、logits_row、slot 基址等
    uint64_t token_ids_dev;       // 本 step 新 token id / 输入 token（prefill 用）
    uint64_t positions_dev;       // 位置（uint32）
    uint64_t logits_dev;          // 输出 logits [rows, vocab] 或由 LM head 写入
    uint32_t flags;               // 例如 PREFILL_ONLY / MIXED
    uint32_t reserved0;
} si_step_params_v1;
```

小数组（如 batch=1..64 的 block table）由核心用 pinned host buffer 聚合后一次异步 H2D；不把每个块 ID 作为 kernel 标量参数传入，避免参数区爆炸。块表/位置等元数据的小拷贝开销应纳入性能预算并在 P2 用 trace 验证（估算通常远小于一层 GEMV）。

### 2.5 模型插件接口（Model ABI v1）

模型插件只在**加载/构建期**被调用，允许接口比热路径“宽”一点，但仍需版本化与固定布局：

| 入口（示意） | 作用 | 输出/约束 |
| --- | --- | --- |
| `model_descriptor()` | 模型插件版本、ABI、支持的架构家族/变体、config 版本 | **首版主插件：`shallow-infra-model-qwen4-moe`（Qwen4-35B-A3B `qwen4exp` 混合 SSM/注意力 + MoE + L40 MTP + PLE 表角色声明）**；可选 `shallow-infra-model-llama`（dense 简化回归）；多模态（mmproj）后置 |
| `parse_config(model_config_bytes, gguf_metadata_view) → ModelConfig` | 解析层数、hidden、q/kv heads、head_dim、vocab、rope scaling、norm eps、activation 等 | 输出规范化的 `ModelShape`；拒绝不支持的字段/变体（如未知 rope 类型） |
| `map_weights(tensor_table_view, out_bindings)` | 把 GGUF/Safetensors 张量名映射到模型参数角色（token_embd、qkv、gate/up、o_proj、down、norm、lm_head），声明转置/融合/分片顺序 | 只声明映射与期望的量化类型，不直接做文件 I/O；文件读取/校验由核心权重加载器完成 |
| `build_graph(ir_builder, ModelConfig, WeightMap) → GraphId` | 用宿主提供的 IR builder 建规范图（逐层 RMSNorm→QKV→RoPE→Attention→O→残差→MLP…），选择 attention 变体/GQA 映射/最终 norm/lm_head | 调用宿主函数表（加载期，非热路径）；不允许注册每 token 回调 |
| tokenizer/chat 元数据 | 返回 tokenizer 类型（GGUF 内置 Qwen4 词表/merges、tokenizer.json、SentencePiece）、特殊/停止 token、chat template 来源与 hash | 实际分词/受限 Jinja 模板渲染由核心库执行；**Qwen4 模板必须与 llama.cpp `--jinja` golden 对拍**；可替换 tokenizer 插件后置 |
| 量化需求 | 声明本模型需要支持的 `QuantType` 集合与 tensor 级组合（如 Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL 的 UD-Q4_K_XL 混合，MOSTLY_Q4_K_M） | 核心与后端能力求交；不支持则在加载前拒绝，不运行到一半才失败 |

**权重名映射**：核心把 `model_id + manifest` 映射到文件/分片与 tensor 表；模型插件只负责“张量名 → 参数角色 + 目标布局意图”。这样 GGUF、Safetensors 两种文件格式由核心加载器统一做校验/mmap/分片，模型插件无需重复实现 I/O。

**PLE 表声明**：若模型含 PLE/逐层 input embedding（Qwen4 为 `per_layer_token_embd`，P0 已确认；后续模型按实际），模型插件在加载期声明 PLE table 的 role/layers/维度/来源张量与期望 `.ple` RowLayout（dense/blocked）；核心/运行时用 NexusDB `ple` crate 从 GGUF 临时转换并映射（§4.8；**无持久 `.ple` 资产**）。模型插件不实现 `.ple` 解析/读取，也不自建 PLE loader。融合层（如 QKV 权重在加载期是否合并、是否转置为后端最优）由后端在 `compile_plan` 时结合模型插件的角色映射决定，模型插件只给语义角色，不强制具体物理布局。

**专家预测 sidecar 声明（v0.5 新增）**：模型插件（或 manifest 的 `expert_predictor` 块）声明可选 CPU 预测器：arch=`per_layer_mlp`（256→512→512→256）、layers=40、输入=每层 router probs（`f16` 256 维，token t 的 probs 预测 t+1 同层专家）、输出=256 维分数、参数量约 21.04M、checkpoint sha256/量化格式、默认 `threshold=0.01`、默认全局 `B=80`（按层配额分配）、默认槽池 `H=0`。模型插件只声明，不实现 sidecar 推理；sidecar 在 CPU/主机侧异步运行（§2.12），输出只用于预取/保留与缓存淘汰优先级，**不改变模型数学语义/correctness**。

**Tokenizer**：首版由核心加载标准 tokenizer 文件（Hugging Face `tokenizer.json` 或 SentencePiece 模型），模型插件声明文件需求与特殊 token；GGUF 内置 tokenizer 元数据可由核心解析后交给同一 tokenizer 接口。分词在 CPU、按请求进行，不是每层热路径；不做到 token 级回调。

### 2.6 规范图 IR 与算子集合（v1 冻结最小集）

| 规范算子 | 语义 | 后端可做的融合（示例） | 首版范围 |
| --- | --- | --- | --- |
| `EMBEDDING` | token id → hidden；量化/读取策略由后端决定 | 与首层 RMSNorm 融合（可选） | 必须 |
| `RMSNorm` | FP32 归约 + FP16 输出；可带 residual 合并 | RMSNorm + 残差加 / 与后续量化融合 | 必须 |
| `MATMUL` | 通用权重矩阵乘：支持 F16/Q8_0/Q4_0/Q4_K/Q6_K 权重、可选 bias、GEMV/GEMM 形状、FP32 累加 | 与 dequant、SiLU、残差、bias 融合；tiling/预打包 | 必须 |
| `ROPE` | 旋转位置编码，支持 Llama/Qwen 常用 NeoX/交错变体（由模型插件选定） | 与 Q/K 投影输出融合或独立 kernel | 必须 |
| `ATTENTION_PREFILL` | 因果/变长 prefill，GQA/MQA，FlashAttention 风格在线 softmax，写入 paged KV | QK^T + softmax + PV 全融合；与 RoPE 前后边界在 plan 中安排 | 必须 |
| `ATTENTION_DECODE` | paged KV decode，GQA/MQA，读取 block table，在线 softmax，写入新 KV | 融合 QK^T/softmax/PV；split-K 归约（后续） | 必须 |
| `SILU_MUL` | SwiGLU gate/up 激活相乘；GELU 变体后续 | 与前一个 MATMUL 融合写出激活 | 必须（Llama/Qwen） |
| `ADD` / `RESIDUAL` | 残差连接/偏置加 | 与 norm/attention 输出融合 | 必须 |
| `HOST_EMBED_LOOKUP` | `per_layer_token_embd` 等 PLE 表查找（经 `ple` crate 读运行期临时 `.ple` 图像，mmap 后已 unlink），输出小 hidden 向量或索引结果 | CPU/host 侧 lookup（`PleImage::layer/token/prefetch_token(s)`）+ 小 H2D；不把整表放 GPU；不另造 PLE loader（具体 Qwen4 语义/role 由模型插件声明，P0 校验） | 必须（Qwen4，若 P0 确认 PLE 角色） |
| `MOE_ROUTER` | MoE router 矩阵乘 + softmax/top-k + 权重归一化，输出 expert id/权重；**可选把 256 维 probs 异步写入预测器缓冲** | 与分组/路由融合；小张量、低延迟；top-k 数由模型 config；probs 导出不得引入每层同步 | 必须（Qwen4；预测器导出可选但 P1 提供接口） |
| `MOE_EXPERT_GEMM` | 按 `(layer, expert_id)` 分组 token 的专家 GEMM/GEMV；权重来自 GPU resident/空闲槽/双缓冲 slot map 映射（slot 由异步预取/装载填充）或 CPU 路径 | Q4_K 解包 + 变长分组 + 与上传/计算流水配合；只读本 step 固定 slot map，不覆盖 IN_USE 槽；拒绝不支持量化 | 必须（Qwen4） |
| `MOE_COMBINE` | 按 router 权重加权合并专家输出，支持 shared expert/residual/SwiGLU 融合 | 与残差/shared 专家融合，FP32 累加 | 必须（Qwen4） |
| `ATTENTION_VERIFY` | 投机验证：对 committed 前缀 + K 个 draft token 一次前向，带 draft-block 因果 mask，写 tentative KV | 复用 FlashAttention 分块/专用 mask；与 `reserve_tentative/commit/rollback` 配合 | 必须（MTP） |
| `MTP_DRAFT` | MTP 草稿子图（K≤3 步，产生 draft token/分布） | 模型插件声明子图；只读已提交 KV/tentative 草稿状态；草稿结果接受前不输出 | 必须（MTP） |
| `LM_HEAD` | 最终 norm 后投影到 vocab；或由 `MATMUL` 表达 | 只对需要 logits 的行计算；MTP 验证需要 K+1 位置 logits；可融合 gather | 必须 |
| `CAST` | 加载期/少量 FP32↔FP16 转换 | 后端选择 | 必须（加载/边界） |
| `LOGITS_GATHER` | 按行索引收集最后 token 的 logits/隐藏态 | 与 LM head 融合 | 必须 |

**限制与 v1 范围（已随 Qwen4 目标更新）**：v1 支持 **Qwen4-35B-A3B 这类 decoder-only MoE（路由/分组专家/共享专家/host 表查找）+ MTP 草稿—验证投机解码**；**不支持**线性注意力、多模态编码器（mmproj/vision 首版关闭）、embedding/rerank 模型、任意通用 draft 模型（只支持模型插件声明的 MTP 草稿子图）、其他未声明 MoE 变体。新模型若需要新算子，必须新增规范算子并让后端实现；**不允许模型插件自带任意 GPU kernel 绕过后端**。每新增规范算子需同步：IR 版本、op set hash、模型插件、后端 plan compiler、ref backend、CI 测试。

**IR 形态**：宿主侧 Rust 结构（节点数组 + 张量表 + 属性表），对模型插件通过 IR builder 函数表写入；对后端通过只读 `graph_view` 传递（相同布局的 C 结构/只读数组）。v1 图是静态形状模板 + 符号化的 `num_seqs/total_tokens`，具体 batch/len 在 `compile_plan` 给出的范围内动态；不要求每来一个请求重新编译 plan。P2 可做有限 shape bucket 编译（如 prefill chunk 512/1024、decode batch 1..N），但必须实测编译/内存占用权衡。

### 2.7 ABI 版本化、兼容与失败隔离

**版本规则**：

- `BACKEND_ABI_MAJOR = 1`、`MODEL_ABI_MAJOR = 1`；minor 从 0 起，只做 append/能力位扩展。
- 所有跨边界结构第一个字段是 `struct_size`（`uint32_t`）与 `abi_major`/`abi_minor`；所有函数表以 `struct_size` 开头。Host 校验 `struct_size >= sizeof(min_header)`，对未知尾部字段不读；旧后端看到更大 struct 只读自己认识的头部。**禁止重排/删改已有字段**。
- 后端/模型插件导出固定符号（如 `shallow_infra_backend_entry_v1`、`shallow_infra_model_entry_v1`），描述符包含 `backend_id/plugin_id`、版本、`target_arch`、`build_id`、`required_op_set`、`supported_quant_mask`、`abi_major/minor`、`struct_size`。Loader 校验 major 完全相等、minor 兼容、所需能力位存在；失败返回明确错误（不加载半初始化插件）。
- **不透明字段**：句柄用 `void*`/`uint64_t`（opaque），不暴露结构体大小给核心；核心不能解引用。**不要传 Rust `String/Vec/Arc`、C++ `std::string/vector`、C++ 异常**。
- 目标架构绑定：后端描述符声明 `target_arch = "gfx906"`（首版 `shallow-infra-backend-amd` 只面向 gfx906）；核心按实际设备架构选择；不允许 gfx906 二进制在别的架构上“碰碰运气”。HIP 模块只编译 `--offload-arch=gfx906`；启动时 `rocminfo`/HIP 属性校验，不匹配拒绝加载。
- 兼容矩阵：`shallow-infra-release.json` 声明 `engine_version`、`clevis_plugin_version`、`backend_abi`、`model_abi`、`ir_version`、`plan_cache_version`、`gfx906_kernel_abi`；升级时先做静态兼容检查，再启动候选 release。

**失败隔离**：

- 同进程的 native 插件没有内存沙箱：后端段错误/GPU 上下文致命错误会杀死其所在宿主进程。故障域由宿主决定：**standalone** 只杀死 `shallow-infra` 进程，Clevis 控制插件保持在线、报告 `engine restarted/degraded` 并可请求 supervisor 重启；**embedded** 会杀死整个 `clevis-host`（含所有 v-kernel/UI），由 OS supervisor 重启宿主，所有正在生成的请求失败——这是首版双宿主已接受的取舍（§2.10）。首版不做进程内多引擎热备；重启后模型从 weights root 重新加载（plan cache 可加速）。
- Rust 插件边界 `catch_unwind` 只处理 panic，不处理 SIGSEGV；C++ 侧不抛异常。加载/编译失败（不支持 op/quant/显存不足/ABI 不匹配）只拒绝该模型版本，不影响已加载模型运行；plan/model 引用计数确保失败回滚可安全释放。
- GPU 异步错误（非法地址、sticky 错误）通过完成事件/同步发现；后端进入 `POISONED`，调度器停止向它提交新 step，已完成事件按失败处理；由 supervisor 重启。`execute_step` 超时由调度器 watchdog 判定，**不假设能安全取消已发射 kernel**（HIP 通常不能撤回），只能隔离并重启进程。
- Clevis 控制插件的崩溃/重载不是后端故障：standalone 下两者进程隔离；embedded 下控制插件（v-kernel）仍与 kernel-public 引擎为不同插件/实例，控制插件 panic 不应杀死 kernel-public 服务（由 Clevis `catch_unwind`/实例边界负责），但同进程的 native 段错误仍可能拖垮宿主。控制插件只负责报告与重连。

### 2.8 无 GPU 的测试与参考后端

| 组件 | 作用 | CI 用途 |
| --- | --- | --- |
| `shallow-infra-backend-ref` | 纯 CPU、标量/朴素实现全部规范算子与量化反量化；确定性；不依赖 HIP/GPU | 无 GPU 的主机 CI：IR/模型图/ABI 契约测试；调度/KV/prefix/COW 行为测试；小尺寸模型与工具链 golden logits 对比；作为“语义 oracle” |
| `shallow-infra-backend-mock` | 假设备/假 stream；可注入 OOM、launch error、超时、sticky error、乱序完成 | 故障处理、重试/降级、取消、进程重启、指标计数测试；不验证数值 |
| gfx906 自托管 runner | 真实 MI50；跑 kernel 单测、HIP 语义对比、端到端基准、rocprof | 夜间/发版前必跑；不要求每个 PR 都有 GPU，但涉及 backend/kernel 的 PR 必须跑 |
| 编译/静态门 | `hipcc --offload-arch=gfx906` 编译检查、ABI 头版本检查、符号导出检查、ISA 反汇编快照 | 任何 PR；防止误用 CDNA 指令/MFMA 或改变 ABI 布局 |

**CI 分层**：

1. **CPU-only 必过**：`cargo test` 全核心；backend-ref/mock ABI 加载/执行；小模型端到端（tiny dense 与 tiny MoE/MTP，随机权重/固定种子）与 CPU 参考逐 token/逐位置 logits 对比（temperature 0）；MoE 路由分组/合并、MTP tentative KV 提交/回滚 greedy 对齐；KV block table/prefix cache/COW/驱逐、调度/取消、manifest 校验/GC、OpenAI 协议契约；**插件组/放置校验、双进程 shm ring/tensor（ref/mock）、standalone 与 embedded host harness 的启停/卸载/对拍测试**（§2.10/§2.11）。
2. **ABI 兼容测试**：构造旧 minor/新 minor 模拟插件，验证 loader 拒绝 major 不匹配、接受 append-only minor；错误码/错误结构测试；多模型/后端插件同时加载。
3. **MI50 自托管**：kernel 数值对拍（FP32/FP64 参考，容差按 dtype 定义）；gfx906 指令反汇编检查（dot2/dot4/packed FMA，无 MFMA）；长上下文/非连续 block/边界 shape；llama.cpp 对比；性能回归阈值。
4. **故障注入**：backend-mock 让 OOM/超时/sticky error；验证 standalone 引擎退出/重启（控制面存活）与 embedded 宿主整体退出/重启（宿主 harness 模拟）；aux worker 被杀/通道损坏/epoch 重建；KV/请求清理、无泄漏（重复 100 次加载/卸载/取消后显存回到基线附近）；**断言 embedded 停止路径从不 `dlclose`**。

### 2.9 避免 ABI 爆炸的规则

1. 规范算子保持封闭小集合（§2.6）；增加算子必须走 IR 版本 + 后端/模型/ref/CI 同步，不允许“模型插件带 kernel”旁路。
2. 后端函数表按能力组分，不按 kernel/quant 变体导出函数；量化/融合/布局变体都在 `compile_plan` 内消化。
3. 不用可变参数/回调表夹带私有扩展；可选能力用 bitset + append-only 函数；遇到未知能力/字段按“不支持”失败，不做猜测。
4. 后端内部（C++/HIP）与核心内部（Rust trait）可自由重构；跨边界只在 release 升级时按 major/minor 演进。
5. 任何新增 ABI 字段/函数都要补：头文件、Rust SDK、C ABI 测试、旧版本模拟测试、ref 后端实现、文档。


### 2.10 双宿主与内嵌宿主实现骨架

#### 2.10.1 共用核心（host-agnostic）边界

`shallow-infra-engine` 是唯一的推理核心库（rlib），所有推理/调度/KV/模型/插件组逻辑都在这里；两种 host 不得复制核心逻辑，也不得用 `#[cfg(embedded)]` 分叉热路径。核心库必须遵守：

- **不拥有进程**：不安装全局 signal handler、不调用 `std::process::exit`/`abort`、不 `fork`、不修改进程级 env/locale/umask、不假设自己是 PID 1/主线程。
- **不依赖宿主 runtime**：在 `EngineRuntime::start` 内创建自己的专用线程/任务执行器（如独立 Tokio runtime 或专用线程池），不把阻塞式 GPU 等待/采样放到 `clevis-host` 的主/UI 线程上；所有退出/取消由显式 `drain/shutdown` 驱动。
- **无跨实例全局可变状态**：不做进程唯一的 `OnceLock` 单例保存模型/KV/引擎；静态只允许不可变常量/版本号。每个 `EngineRuntime` 持有自己的调度器、KV 管理器、模型槽、指标 registry、HTTP 路由、插件组实例与通道。
- **资源有主**：EngineRuntime 持有自己的线程 join handle、HIP streams/events/buffers/plans、HTTP listener、shm channel 端点；停止时必须可证明地 join 线程、同步流、释放显存/通道并返回报告。
- **日志/事件/指标走 host hooks**：不直接调用 `env_logger::init`/全局 tracing subscriber；由 host 注入 `HostHooks`（事件/日志/端点就绪/错误），或使用实例级 subscriber/registry，避免与 `clevis-host` 的日志/指标冲突。

```rust
// 示意（工作名，非冻结接口）
pub enum HostMode { Standalone, Embedded }
pub struct EngineConfig {
    pub host_mode: HostMode,
    pub engine_id: String,
    pub device_id: u32,
    pub weights_root: PathBuf,       // 来自 supervisor 或 kernel 受控配置；不是 v-kernel 插件输入
    pub runtime_root: PathBuf,
    pub store_root: PathBuf,         // 嵌入式 NexusDB data_dir（runtime_root/store；主引擎独占）
    pub store_options: StoreOptions, // NexusDB EmbeddedOptions/WAL/页缓存/KV 配额适配（§10）
    pub predictor: PredictorConfig,  // CPU 预测 sidecar（enabled/checkpoint/threshold/budget_b/int8/threads；可禁用，§2.12）
    pub listen: ListenConfig,        // Loopback(port=0)/UnixSocket(仅 standalone admin 用)
    pub owner_vkernel: Option<String>, // embedded 必填；standalone 不解释
    pub deployment: GroupDeployment, // 来自签名 release manifest + 部署配置（§2.11）
    pub limits: LifecycleLimits,     // drain_timeout、max_seqs、kv_budget 等
}
pub trait HostHooks: Send + Sync {
    fn on_log(&self, rec: LogRecord);
    fn on_event(&self, ev: HostEvent);
    fn on_endpoint_ready(&self, ep: &EndpointInfo);
}
pub struct EndpointInfo { pub http_addr: SocketAddr, pub service_id: String, pub release_digest: String }
pub struct PredictorConfig { /* enabled, checkpoint_path, threshold, budget_b, dtype_int8, threads; 不占 GPU/不 mlock */ }
pub struct EngineRuntime { /* schedulers, kv, store(embedded NexusDB), ple_runtime, predictor(CPU sidecar), expert_pool_slots, models, http server, groups, threads ... */ }
impl EngineRuntime {
    pub fn start(cfg: EngineConfig, hooks: Arc<dyn HostHooks>) -> Result<Arc<Self>, EngineError>;
    pub fn endpoint(&self) -> EndpointInfo;
    pub fn control(&self) -> ControlHandle;   // 仅低频管理；token 流走 HTTP
    pub fn drain(&self, timeout: Duration) -> DrainReport;
    pub fn shutdown(self: Arc<Self>, timeout: Duration) -> Result<ShutdownReport, EngineError>;
}
```

- **嵌入式 NexusDB 生命周期归属**：`EngineRuntime::start` 打开 `store_root`（`NexusDb::open(EmbeddedOptions { data_dir, num_shards, chunk_cache_size, wal_mode, io_backend, page_size })` 及引擎侧 `StoreOptions` 映射），取得单实例锁；`shutdown` 顺序：停止接单 → drain 在途请求/step → 释放 KV lease/block table 与 PLE 映射句柄 → drop `Database`/`Table` → `NexusDb::close()`（仍有活跃句柄会返回 `ActiveHandles`，必须视为关闭失败并上报/修正）；`shutdown` 报告包含 store 关闭结果。embedded `destroy` 执行同一顺序，但 so 永不 `dlclose`（§2.10.3/§2.10.4）。`store_root`/`.ple` 路径只来自 supervisor 或 kernel 受控 native-service 配置，不是 v-kernel 插件输入。

#### 2.10.2 两个 host shell

- **Standalone `shallow-infra-standalone`**（bin `shallow-infra`）：解析 CLI/env、初始化日志/信号、构造 `EngineConfig`（部署配置 + weights root/runtime root）、启动 `EngineRuntime`、等待信号/管理 `drain`、调用 `shutdown` 并退出。systemd/supervisor 是进程所有者；`clevis-host` 不控制它的生死。
- **Embedded `shallow-infra-embedded`**（`cdylib`）：导出稳定 C ABI（见下），由 Clevis kernel 作为 `layer kernel-public` 服务加载；加载时**不做重活**，`create` 由 kernel 在 owner v-kernel 启动/维护窗口调用，传入 kernel 受控配置；`EngineRuntime` 的线程/流在 `create` 内启动，`destroy` 停止实例但**不卸载 so**。C ABI 不暴露 Rust 类型；内部符号用 hidden visibility，避免与 `clevis-host`/其他插件符号冲突；不依赖全局构造器启动线程。

```c
/* 示意，非冻结头文件 */
typedef struct si_embedded_config_v1 {
    uint32_t struct_size; uint16_t abi_major, abi_minor;
    const char *engine_id; const char *weights_root; const char *runtime_root;
    const char *store_root;           /* 嵌入式 NexusDB data_dir；kernel 受控配置，主引擎独占 */
    const char *deployment_path;      /* 签名 release 内的部署配置 */
    const char *owner_vkernel;        /* 仅 owner 可调用；kernel 校验 */
    uint32_t device_id;
    const char *listen_addr;          /* "127.0.0.1:0" 或明确 loopback 端口 */
    uint32_t drain_timeout_ms;
} si_embedded_config_v1;
typedef struct si_host_hooks_v1 {
    uint32_t struct_size; void *user_ctx;
    void (*on_event)(void *ctx, const uint8_t *ev, size_t len);
    void (*on_log)(void *ctx, const uint8_t *rec, size_t len);
    void (*on_endpoint_ready)(void *ctx, const char *addr, size_t len);
} si_host_hooks_v1;
si_status shallow_infra_embedded_create(const si_embedded_config_v1 *cfg, const si_host_hooks_v1 *hooks, void **out_engine);
si_status shallow_infra_embedded_call(void *engine, const char *method, const uint8_t *req, size_t req_len, uint8_t *resp, size_t resp_cap, size_t *resp_len);
si_status shallow_infra_embedded_endpoint(void *engine, si_endpoint_info_v1 *out);
si_status shallow_infra_embedded_drain(void *engine, uint32_t timeout_ms, si_drain_report_v1 *out);
si_status shallow_infra_embedded_destroy(void *engine); /* 停线程/释放 GPU/通道；绝不 dlclose */
const char *shallow_infra_embedded_last_error(void *engine);
```

- `shallow-infra_embedded_call` 只承载 §6.3 的低频控制方法（status/model_*/metrics_snapshot/drain），不承载 token 流；客户端推理走内嵌引擎自己的 loopback HTTP/SSE 端点（Bearer token 存放于 `runtime_root/secrets/` 0600，不通过 kernel service 下发给 v-kernel 插件）。
- Clevis kernel 接入契约（v2.1 未定义，§1.9 已列）：`plugin.clevis` 为 `layer kernel-public` + `CAP_KERNEL_SERVICE` + HostApi v10 + system trust；由 kernel 提供受控 native-service 配置（artifact digest、weights_root、runtime_root、device_id、owner_vkernel、listen、autostart、drain 超时），调用 `create/call/endpoint/drain/destroy`；kernel 为 artifact 持有永久 LibraryCache 引用/`pinned_until_exit` 租约。
- `shallow-infra-control`（普通 v-kernel 插件）不直接 `dlopen` embedded so、不拿其指针；embedded 模式下只通过 `kernel_service_call` 调 `shallow-infra.embedded 1` 的逻辑方法，由 kernel 校验 `(caller_vk, selected kernel service, owner_vkernel)` 并路由；standalone 模式走本机 Unix socket。两种模式在 control 插件内抽象为同一个 `EngineConnector` trait（§6.3）。

#### 2.10.3 资源、线程与 GPU 上下文所有权

| 资源 | standalone | embedded |
| --- | --- | --- |
| 进程/故障域 | 引擎独占一个进程；引擎崩溃只影响自身，Clevis 控制插件报告 degraded/restart | 引擎在 `clevis-host` 内；native panic 可 `catch_unwind`，但 SIGSEGV/HIP fatal/sticky error 会杀死整个 `clevis-host`（所有 v-kernel/UI 一起宕），由 OS supervisor 重启宿主；**接受该风险** |
| 线程/任务执行器 | 引擎自建专用线程/执行器；主线程等待信号 | 引擎自建专用线程/执行器，**不占用/不阻塞** clevis 主线程/UI runtime；`destroy` join 全部线程；可设线程名前缀 `si-*` 便于识别 |
| 信号/进程控制 | host shell 安装信号处理、drain、退出 | **禁止**安装信号处理、`exit`/`abort`/`fork`；只响应 kernel `drain/destroy` 与 owner v-kernel 停止 |
| GPU 设备/上下文 | 引擎独占 device；每工作线程 `hipSetDevice(device_id)`；不依赖当前设备全局假设 | 引擎独占同一 device（kernel 配置保证没有其他 GPU 用户）；每工作线程显式设 device；只创建/使用自己的 HIP streams/events/buffers/plans；**不调用 `hipDeviceReset`/销毁进程主 context**；停止时同步流、释放显存/plan、join 线程，HIP context 随宿主进程退出回收 |
| GPU 失败处理 | 后端 `POISONED` → 退出引擎进程 → supervisor 重启 | 后端 `POISONED`/HIP fatal → 无法保证宿主其他部分安全 → 标记宿主失败并由 supervisor 重启整个 `clevis-host` |
| 显存/主机内存 | 16GB HBM 预算 + 独立进程 RSS（含 NexusDB 页缓存/WAL 缓冲） | 16GB HBM 预算不变；pinned staging、NexusDB 页缓存/线程等主机内存计入 `clevis-host` RSS，需纳入宿主内存预算/监控；不可假设比 standalone 多出 GPU 余量 |
| 嵌入式 NexusDB（KV/PLE store） | 引擎独占 `runtime_root/store/` 与 PLE 运行期临时 `.ple` 只读映射（`runtime_root/tmp/ple/<txid>/`，unlink 后映射存活）；shutdown 先释放句柄/映射再 `close`（`ActiveHandles` 视为失败）；P1 崩溃后运行时 KV 可丢弃，重启重开/按模式恢复；每次启动需重新转换 PLE | 同一 store/临时转换区位于 `clevis-host` 地址空间与 runtime_root；NexusDB 线程/页缓存/WAL 缓冲计入宿主 RSS 与线程预算；与 Clevis kernel 自己的 nexusdb（P4）必须独立 data_dir/实例；P3 前实测两者同进程符号/全局状态/线程无冲突（§10.8） |
| 专家预测 sidecar（CPU） | 引擎专用 CPU 线程池 + 主机内存（int8 约 21MB + 小 probs/score 缓冲）；**不占显存、不做 GPU 上下文、不 mlock**；可整体禁用 | 同左；计入 `clevis-host` RSS/线程预算，不占 15.984 GiB VRAM；预测器/GPU expert cache/host tier 不进 NexusDB；`destroy` join 线程释放主机内存 |
| 日志/tracing/指标 | 进程级 logger 可自建 | 通过 `HostHooks`/实例级 subscriber/registry；不覆盖宿主全局 logger、不重复注册 panic hook；指标名带 `shallow_infra_` 前缀并避免重复注册 |
| 动态库卸载 | 进程退出自然回收 | **永不 `dlclose`**（无论停止/升级/kernel base 切换）；kernel LibraryCache 必须 `pinned_until_exit`；旧实例 destroy 后代码保留但不执行 |

#### 2.10.4 生命周期矩阵（显式）

| 事件 | standalone | embedded |
| --- | --- | --- |
| 引擎启动 | systemd/CLI 启动 `shallow-infra serve`；读部署配置/weights root | kernel 在 owner v-kernel 启动或 autostart 时调用 `create`；路径来自 kernel 受控配置 |
| 存储/PLE 启动与停止 | 打开 `store_root`（NexusDB 单实例锁）+ **从 GGUF 临时转换 PLE 为 `.ple` 图像**（`runtime_root/tmp/ple/<txid>/`；header CRC/可选 data CRC、layout/大小校验后只读 mmap + 立即 unlink；无持久 digest/pin）；失败拒绝启动并清理 txid；停止时 drain→释放 KV/PLE lease/句柄/映射→drop Database/Table→`NexusDb::close` 并记录报告；启动时清扫旧 txid 残留 | kernel-public `create` 同左（`store_root`/runtime_root 来自 kernel 受控配置）；`destroy` 同左并释放映射/临时文件；so 不卸载，宿主退出时 OS 回收 |
| owner v-kernel 停止 | 无直接关系；引擎可继续服务其他已授权控制连接（首版一 vk 一 worker） | kernel 调用 `drain`→`destroy`（停止引擎、释放 GPU、join 线程）；so 保持映射；owner 再启动可新建实例 |
| 控制插件升级 | 引擎继续运行；控制插件重连 socket | 引擎继续运行；控制插件重连 kernel service；若控制协议 breaking 则需引擎同步升级/宿主重启 |
| 引擎 release 升级 | supervisor 启新进程→健康检查→切换→旧进程排空退出 | **drain → destroy 实例 → 停止/重启 `clevis-host` → 新 kernel base revision 加载**；无同进程热替换/`dlclose` |
| kernel/v2.1 升级 | 不影响 standalone 引擎（release manifest 校验兼容） | 走维护窗口：drain 引擎→停宿主→升级 Clevis→重载 kernel-public 服务→启动引擎 |
| 引擎崩溃/GPU fatal | 仅引擎进程退出；Clevis/其他插件存活，控制插件报告 `DEGRADED` 并请求 restart | **整个 `clevis-host` 退出**；所有 v-kernel/UI 中断；supervisor 重启宿主，控制面重新连接 |
| `clevis-host` 崩溃/重启 | 引擎继续运行（已接请求不受影响）；控制插件重启后重连 | 引擎随宿主死亡；重启后重新加载模型（plan cache 可加速） |
| 宿主退出 | systemd 先 drain 引擎再退出 | kernel 先 drain；超时则强停并记录；宿主退出后 GPU/HBM 由驱动回收，下一次启动重新加载 |

#### 2.10.5 内嵌路线对比、明确选择与风险

| 路线 | v2.1 合规性 | 权重/GPU 路径 | 卸载/升级 | 结论 |
| --- | --- | --- | --- | --- |
| **A. 普通 v-kernel 插件内嵌引擎** | 不合规：v-kernel 插件拿不到 `data_dir`/物理路径；`kernel_data_call` blob 不是多 GB 权重流式加载通道，且会绕进 Clevis 数据面/DB | 无法合法加载真实权重；塞进 Clevis DB 违反“大权重不进 DB” | v-kernel 插件按 generation/drain/retire 生命周期，长期引擎无法安全 `dlclose`；会永久占住 LibraryCache | **拒绝作为真实 MI50 路线**（只能用于无权重/注入张量的单测 mock） |
| **B. kernel-public 内嵌服务（采用）** | 合规前提：`layer kernel-public` + system trust + HostApi v10 + `CAP_KERNEL_SERVICE` + 管理员安装 + kernel 接口审查 | kernel 受控 native-service 配置提供 `weights_root`/runtime root/device/owner/listen；普通 v-kernel 不拿路径 | 代码 pinned until host exit；升级/回滚必须停宿主，或未来 Clevis 提供多版本并存机制；不能在宿主内 `dlclose` | **选 B**；需要补齐 §1.9 三个 Clevis 集成点 |
| C. 等 Clevis 增加受控 v-kernel 原生服务租约后再做普通插件内嵌 | 需要 Clevis 新设计（v2.2+），当前 v2.1 无此 API | 若未来有 kernel 签发的路径/GPU lease + 独立生命周期/无卸载 pin，可在普通 bundle 里交付 | 仍需解决不 `dlclose`/升级窗口 | 未来可选；不作为首版前置 |

**内嵌路线主要风险与缓解**：

1. **崩溃域扩大**：embedded 引擎的 segfault/HIP fatal 会杀掉整个 `clevis-host`（含 UI/其他 v-kernel）。缓解：接受的取舍；standalone 作为隔离优先选项；embedded 仅加载经过验证的 release/模型；健康 watchdog；supervisor 自动重启并恢复 active 模型；把“宿主重启次数/原因”纳入指标/审计。
2. **升级停机/不能热卸载**：嵌入式无法在不中断宿主情况下替换引擎代码。缓解：显式维护窗口 + drain/destroy + host restart；standalone 保留在线滚动升级；控制插件/UI 提前展示维护状态。
3. **Clevis v2.1 未落地/契约缺口**：kernel-public 服务配置/生命周期/`pinned_until_exit` 在 v2.1 中未定义，embedded 无法在当前 main 上真实运行。缓解：先把内嵌 host shell/C ABI/harness 在 P1 做好（ref/mock 可测），把真实 Clevis 集成列为 P3 退出条件；与 Clevis 侧单独立项补齐契约，不修改本仓外的 Clevis 代码。
4. **系统信任安装门槛**：普通用户 `clevis repo import` 不会安装 kernel-public 安装件；没有管理员/签名信任则 embedded 不可用。缓解：文档/CLI 明确前置条件；提供 standalone 作为无系统信任部署；发布流程提供管理员安装清单/签名；禁止静默提权或绕过 trust。
5. **共享进程资源冲突**：日志/panic hook/信号/线程/GPU context 与 `clevis-host` 冲突；pinned host memory 计入宿主 RSS。缓解：核心无全局初始化、HostHooks/实例级 registry、符号 hidden、每线程显式设备、禁止信号/fork/exit；把宿主 RSS 纳入 16GB 主机内存预算。
6. **测试覆盖**：真实 embedded 依赖 v2.1 host，当前无法端到端。缓解：无 GPU CI 用 host harness + ref/mock 覆盖 C ABI/线程/生命周期/不 dlclose；有 v2.1 环境后用 KernelHarness 跑双 v-kernel/owner/非 owner 拒绝/升级重启；MI50 runner 跑 embedded vs standalone 数值/性能一致性。

### 2.11 插件组、进程部署与共享内存传输（新增硬要求）

#### 2.11.1 模型与默认策略

- **插件（plugin）**：Shallow Infra 原生插件（backend、model、sampler、observability、tokenizer 等），有稳定 `plugin_id/version/ABI`；不是 Clevis 插件。
- **插件组（plugin group）**：共同部署、共享地址空间的最小单元；组内插件可用**直接 C ABI/共享内存结构**互调，不序列化、不经 Clevis HostApi。组有 `group_id`、`role`（`primary`/`aux`）、`hot` 标记。
- **进程（process）**：承载一个或多个组的 OS 进程：standalone 的 `shallow-infra` 主进程、embedded 的 `clevis-host`（kernel-public 宿主）内的主引擎组、或可选 `shallow-infra-worker` aux 进程。
- **部署策略（placement）**：把组映射到进程。默认：**所有热路径插件同属 `engine` 主组，与主宿主同进程**；`sampler`/`tokenizer`/`observability` 等默认也在同组或主进程。只有部署配置显式把某 `aux` 组放到 worker 进程时才发生进程分裂。
- **传输类型（transport）**：
  - `direct`：同组 C ABI 直调/共享地址空间；**仅允许同组**；指针级接口只能声明 `direct`。
  - `shm`：跨组共享内存通道（ring + tensor 区；GPU 优先 HIP IPC handle，失败/不验证则 pinned shared memory 回退或拒绝拆分）；不是 RPC、不序列化。
  - `control-rpc`：仅冷路径（控制/配置/监控/生命周期），才允许 RPC（Unix socket/kernel_service_call 等）。

**首版规则**：`engine` 主组（核心 + backend + model + KV + scheduler + HTTP）永远在 primary host 内，**不允许**被拆分到 worker 进程；可选的 `aux` 组才允许拆分。GPU 热路径默认同组；GPU 跨进程热拆分在 HIP IPC 验证通过前不作为首版能力（§2.11.6）。

#### 2.11.2 Manifest 与部署配置

原生插件组/通道声明放在签名 release 清单（`shallow-infra-release.json`）中，由 release 签名保护；部署策略放在 release 内 `deployment/*.json` 或管理员部署配置（只选进程映射，不能改 ABI/布局）。示意：

```json
{
  "schema_version": 1,
  "release": "0.1.0",
  "groups": [
    {"id": "engine",   "role": "primary", "hot": true,  "process": "primary"},
    {"id": "sampler",  "role": "aux",     "hot": true,  "process": "aux-0"},
    {"id": "observability", "role": "aux", "hot": false, "process": "aux-0"}
  ],
  "plugins": [
    {"id": "shallow-infra-backend-amd",  "kind": "backend", "group": "engine", "abi": "backend-1",
     "interfaces": [{"name": "backend", "transport": "direct"}]},
    {"id": "shallow-infra-model-qwen4-moe", "kind": "model", "group": "engine", "abi": "model-1",
     "interfaces": [{"name": "model-builder", "transport": "direct"}]},
    {"id": "shallow-infra-sampler",      "kind": "sampler", "group": "sampler", "abi": "sampler-1",
     "interfaces": [{"name": "sampler.data", "transport": "shm", "channel": "logits-ring"},
                    {"name": "sampler.ctl",  "transport": "control-rpc"}]},
    {"id": "shallow-infra-obs",          "kind": "observability", "group": "observability", "abi": "obs-1",
     "interfaces": [{"name": "metrics", "transport": "control-rpc"}]}
  ],
  "channels": [
    {"id": "logits-ring", "abi": "si_shm_v1", "layout_hash": "sha256:<规范化布局/ops 摘要>",
     "producer": "engine", "consumer": "sampler",
     "ring_slots": 8, "max_frame_bytes": 4096,
     "tensor_slot_bytes": 4194304, "tensor_slots": 4,
     "tensor_transports": ["shm", "hip-ipc", "pinned-shm"]}
  ],
  "storage": {
    "nexusdb": {"crate": "nexusdb", "pin": "2263b60b7e88ca54aca3326b3e1bc404fff1e28e", "features": "<P0 冻结>", "data_dir": "runtime_root/store"},
    "ple": {"crate": "ple", "pin": "same_repo/crates/ple@2263b60b7e88ca54aca3326b3e1bc404fff1e28e", "format": "ple-v1"},
    "kv": {"engine": "embedded-nexusdb", "hot_data": "gpu-hbm", "durability_p1": "ephemeral_or_relaxed_pending_gaps"},
    "ple_runtime": "temp_convert_from_gguf_no_persistent_asset",
    "ple_table_handle": "ple_crate_plus_engine_registry_transition"
  }
}
```

`deployment.json` 只负责选宿主/进程（示例）：

```json
{"host_mode": "standalone",
 "processes": [
   {"id": "primary", "kind": "standalone"},
   {"id": "aux-0",   "kind": "worker", "binary": "shallow-infra-worker"}
 ],
 "placements": {"engine": "primary", "sampler": "aux-0", "observability": "aux-0"}}
```

- `deployment.json` 的合法值受 release 清单约束：可以“不拆”（全部放 primary），不能把 `direct` 接口需要的组拆开，也不能把 `engine` 放到非 primary 进程；embedded 的 primary 必须是 `clevis-host` 内 kernel-public 服务，`aux-0` 等 worker 仍在外部进程，由原生 supervisor 启动（不是 v-kernel 插件、不共享 Clevis HostApi 指针）。
- 插件 manifest 必须声明每个对外/导入接口的 `transport`、方向（`provide`/`require`）与版本；涉及指针/借用/共享分配的接口只能 `direct`；跨组必须引用命名 `channel`。部署配置不能改 `abi`/`layout_hash`/slot 大小，只能选择放置。
- `storage` 块固定 NexusDB/`ple` 的 crate pin（git commit + Cargo.lock 摘要）与 data_dir 绑定（`runtime_root/store`），由 release 签名保护；部署配置不能改 pin/features，也不能把 store 映射到外部 RPC/socket。`engine` 主组始终包含嵌入式 NexusDB；aux 组不访问 store、不映射 `.ple`。
- `tensor_transports` 声明可接受的跨组张量传输（`shm`/`hip-ipc`/`pinned-shm`）；若部署策略要求的传输在启动时不可用（pinned 申请超出 `RLIMIT_MEMLOCK=8MiB`、HIP IPC 不可用等），启动校验必须返回 `CHANNEL_TRANSPORT_UNAVAILABLE` 并按策略拒绝该拆分，**不静默改用 RPC/慢路径**（host `shm` 可用时可用 `shm`）。

#### 2.11.3 启动时放置校验（fail-closed）

加载顺序固定，任何一步失败都不进入服务：

1. **验证 release**：签名/摘要、插件 ABI/IR/量化支持、backend/model 目标架构（gfx906）与 ref/mock 可用性。
2. **建组图**：每个插件恰属一个组；每个组有 role/process；`direct` 接口两端必须同组，否则 `PLACEMENT_VIOLATION`（指针级接口跨组）。
3. **解析部署**：每个组映射到存在且允许的进程；`primary` 必须是当前宿主（standalone 进程或 embedded kernel-public 服务），`engine` 必须在 primary，否则 `INVALID_PLACEMENT`；embedded 下任何组不得映射到普通 Clevis 插件/v-kernel 空间。
4. **校验通道**：`shm` 跨组通道两端都声明同一 `channel`、`abi` 兼容、`layout_hash` 完全相等、producer/consumer 方向、`ring_slots/slot_bytes/tensor_slots` 一致；同一组/通道无重复；否则 `CHANNEL_MISMATCH`。只允许 `shm` 通道用于热路径跨组；`control-rpc` 不能声明为热路径 data 接口（`HOT_RPC_FORBIDDEN`）。
5. **宿主能力与独占**：shm/fd 传递（`memfd_create`/`SCM_RIGHTS` 或兼容原语）可用；pinned host memory 限额（主机 P0/P1 实测 `ulimit -l=8192 kB`（8MiB）：全部 pinned/registered 锁页（shm pinned 区、pinned staging、ROCm runtime 锁页余量）总预算 ≤8MiB，握手时读取 `RLIMIT_MEMLOCK` 校验，超限返回 `CHANNEL_TRANSPORT_UNAVAILABLE` 或拒绝该拆分）；GPU device 仅一个引擎所有者（`DEVICE_BUSY`）；embedded 下 kernel 配置的 `owner_vkernel`/设备/通道白名单匹配；嵌入式 NexusDB 打开 `store_root` 成功且取得单实例锁（第二实例 `STORE_BUSY`）；release 记录的 crate pin/features 与构建一致（`STORE_VERSION_MISMATCH`）；manifest 指定的 `.ple` 图像存在、版本/header CRC 合法、layout 受支持（`PLE_IMAGE_INVALID`/`PLE_LAYOUT_UNSUPPORTED`）；P0 确定的 KV 页/事务 API 能力位在缺失时按 §10.9 显式降级或拒绝（`KV_PAGE_API_UNAVAILABLE`），不得静默退回 `Table::get/set` 热路径。
6. **运行握手**：owner 创建/打开通道、传 fd、校验 magic/ABI/布局哈希、初始化 epoch/credit；peer 映射并回 ready；任一不匹配即销毁并拒绝启动（`CHANNEL_HANDSHAKE_FAILED`）。bootstrap socket 只用于建通道/传 fd；握手完成后两端关闭并 unlink 该 socket，热路径只持 `ShmRegion` 映射指针（主机 spike 已实测，§2.11.10）。

错误码至少包含：`PLACEMENT_VIOLATION`、`INVALID_PLACEMENT`、`HOT_RPC_FORBIDDEN`、`CHANNEL_MISMATCH`、`CHANNEL_HANDSHAKE_FAILED`、`CHANNEL_TRANSPORT_UNAVAILABLE`、`DEVICE_BUSY`、`HOST_MODE_UNSUPPORTED`、`STORE_BUSY`、`STORE_OPEN_FAILED`、`STORE_VERSION_MISMATCH`、`PLE_IMAGE_INVALID`、`PLE_LAYOUT_UNSUPPORTED`、`KV_PAGE_API_UNAVAILABLE`。

#### 2.11.4 同组直连规则（默认路径）

- 同组使用稳定 C ABI 函数表/不透明句柄（§2.4/§2.5）；Rust 内部 trait 可在组内使用，但不跨组/不跨 dylib 暴露。
- 指针/借用只在同步调用期间有效；异步/跨 step 的生命周期必须通过显式所有权对象/共享内存区（组内直接指针，跨组 shm tensor/ring）。
- 热路径禁止 JSON/serde/protobuf 编解码、禁止每层分配新缓冲/创建线程、禁止通过 Clevis HostApi；同组调用近似本地函数调用（每 step 一次 `execute_step`）。
- 同组共享静态/TLS 的约束仍适用（组内库级 static 由所有实例共享；首版一进程一引擎实例，不依赖 static 保存 v-kernel 私有状态）；嵌入式的 static/TLS 仅由 kernel-public 服务自己的 `EngineRuntime` 使用，Clevis v-kernel 插件不得链接/调用它。

#### 2.11.5 共享内存传输 ABI v1（跨组，不是 RPC）

**通道对象与建立（冷路径）**：

- owner 在 `runtime_root/channels/` 或匿名 `memfd_create`（首选，Linux，`MFD_CLOEXEC|MFD_ALLOW_SEALING` 可用时加 seal/fcntl 封口）创建共享区；**fd 通过 Unix domain socket（spike 用 `AF_UNIX/SOCK_SEQPACKET`）的 `SCM_RIGHTS` 在 bootstrap 控制通道传给 peer**（同 UID、socket 0600、目录 0700；固定 `SiHandshakeV1` 176B 请求/回显）；v-kernel 插件拿不到任何路径/fd。bootstrap 控制 socket 只负责建通道/传 fd/握手；**握手完成后两端关闭并 unlink socket/目录，热路径只持 `ShmRegion` 映射指针（函数签名不接收 socket）**；spike 在 8MiB memlock 下验证该路径不调用 `mlock/MAP_LOCKED`，普通 shmem 页可按需换出（§2.11.10）。
- 共享区由固定头 `si_shm_region_v1` + ring 区 + tensor 描述表 + tensor 数据槽组成；两端映射同一 memfd，**不把裸地址写进共享结构**（ring 帧只用 offset/slot id），因此两端映射地址可不同。spike 验证的默认布局（总 **16,859,136 B ≈16.08 MiB**）：header 4KiB + req/resp 两个 SPSC ring header 各 4KiB + 各 8×4096B ring 槽（32B frame + ≤4064B inline payload）+ tensor 描述表 4×256B + 4×4MiB tensor 数据槽（4KiB 对齐）。

**Ring（`si_shm_ring_v1`，每方向一个 SPSC）**：

```c
typedef struct {
  uint64_t magic;            /* "SISHMR01" */
  uint16_t abi_major, abi_minor; uint32_t header_size;
  uint8_t  channel_id[32];   /* BLAKE3(channel name + release/placement salt) */
  uint8_t  layout_hash[32];  /* 帧/张量布局+op set 哈希，启动校验 */
  uint64_t epoch;            /* 每次重启递增；旧 epoch 帧作废 */
  uint32_t state;            /* INIT/READY/RUNNING/DRAINING/CLOSED/FAILED */
  uint32_t flags;
  uint32_t slot_count; uint32_t slot_size; /* 2 的幂，cache-line 对齐 */
  uint32_t head; uint32_t tail;            /* 各自 cache-line 填充的原子索引；仅 SPSC */
  uint32_t credits; uint32_t reserved;
  uint64_t heartbeat_ns;     /* 可选 liveness */
} si_shm_ring_v1;

typedef struct {             /* 固定 32B 帧头 + 内联固定布局 payload；无 JSON/无指针 */
  uint64_t seq; uint32_t kind; uint16_t flags; uint16_t payload_len;
  uint32_t tensor_slot; uint32_t reserved; uint64_t aux; /* 例：seq_id/step_id */
} si_shm_frame_v1;
```

- **语义**：producer 只写 tail 后空闲槽，写完做 release-store 发布 tail；consumer 做 acquire-load 读 tail，校验 `seq/epoch/payload_len/offsets/align` 后处理，再 release-store 更新 head 归还 credit；`tail - head <= slot_count`，满则阻塞/超时（背压），绝不覆盖未读槽；spike 用有界自旋 + 跨进程 `FUTEX_WAIT/FUTEX_WAKE`（非 PRIVATE）实现，空闲时 worker CPU=0（spike 实测，非承诺）。**ring 内联上限 4064B**（`payload_len` 为 u16 + slot stride 4096 2 的幂）；64KiB/4MiB 走 tensor 槽；若未来要求 64KiB inline ring 需 ABI 调整（`payload_len: u32`/多档 slot）。
- **零序列化**：payload 是固定宽度 C 结构/布局哈希绑定的数组；版本/布局不符在启动时拒绝，不在热路径做 schema 转换；小数据（doorbell/token id/step 参数等）走 ring，大块数据走 tensor 槽。
- **内存序/伪共享**：head/tail 各占独立 cache line；原子使用 acquire/release（Rust/C++ 内存序或 `__atomic` 内建）；每帧有单调 `seq`；读端校验 `seq` 与 epoch，防撕裂/旧帧。
- **无锁热路径**：v1 只支持 SPSC（每方向单生产者单消费者，简单可验证）；需要多生产者时在上层按队列分片/分通道，不在共享 ring 上加跨进程锁。

**共享张量区（`si_shm_tensor_v1`）**：

- 固定槽表：`{state(FREE/WRITING/READY/READING), epoch, seq, transport, dtype, rank, dims[8], strides[8], offset, nbytes, aux}`；槽数据区对齐到 256B/4KiB（按 dtype/后端）。
- producer：取 FREE 槽（CAS→WRITING）→ 只写该槽（host 侧 mmap 映射；GPU 情况下见下）→ 写 descriptor `epoch/seq/offset/nbytes/dtype/rank/dims/strides/checksum` 并 release-store READY → 发 `KIND_TENSOR` 帧；consumer：acquire-load READY → 校验 transport/epoch/seq/offset/nbytes/dims/strides 在槽范围内并原位重算 checksum → READY→READING **原地零拷贝读** → 完成后 FREE/归还 credit。consumer 若需超过槽生命周期保留数据，必须自行复制到私有区；校验失败 poison 通道（`FAILED`，旧 epoch/旧槽不复用）。spike 校验 1KiB/64KiB/4MiB 内容+checksum 通过（64KiB/4MiB 走 tensor 槽）。
- 映射权限：consumer 可映射只读（`mprotect PROT_READ`）以提前暴露越界写；GPU IPC 映射按 HIP 限制。
- 零拷贝 host 路径：同一 memfd 双映射，无内核拷贝，无序列化；性能测试必须验证有效吞吐/延迟。

**GPU 共享（HIP IPC，待验证；首版不作为默认）**：

- 首选：由持有 GPU 的主引擎组分配设备 tensor，用 **HIP IPC 内存句柄**（如 `hipIpcGetMemHandle`/`hipIpcOpenMemHandle` 一类 runtime API，具体名称/语义以目标 ROCm 6.3.3/5.7 实测为准）经冷路径握手传递；peer 进程 `hipIpcOpenMemHandle` 映射一次并注册到 tensor 槽表；槽表只存 slot id/offset/ipc handle id，不存裸 GPU 地址。
- 同步：ring/共享控制区的 CPU 原子 doorbell + 可轮询完成标志；涉及 GPU 流间顺序时需验证跨进程 event/IPC 同步能力（HIP 跨进程 event/stream wait 支持待验证）。若跨进程 event 不可用，使用“GPU 完成后由 kernel 写主机可见 pinned flag/或 D2H 小完成字”做轻量 doorbell，不把整块 tensor 拷回。
- **回退顺序（结合 P0 8MiB memlock 与 spike 结论）**：① host 侧跨进程大张量优先 **非锁页 memfd/shmem**（spike 已验证：单次 memcpy 进槽、消费端零拷贝读、不占 memlock，8MiB 下可用）；② **pinned 预算只保留小块**（≤8MiB 内，如 doorbell/描述符/小 staging 环；manifest 声明 pinned 上限并在握手校验 `RLIMIT_MEMLOCK`，超出即拒绝）；③ GPU 显存共享走 **HIP IPC handle**（设备显存映射通常不占 host memlock，但 MI50+ROCm 6.3.3 的跨进程 event/stream/doorbell 与 pinned 记账**未验证**，P0/P4 专项）；④ 若以上都不满足/不满足该通道性能预算，启动校验必须拒绝该拆分（`CHANNEL_TRANSPORT_UNAVAILABLE`），**不静默改用 RPC/慢路径**；或按用户授权调高 `LimitMEMLOCK` 后再启用 pinned 拆分。
- 首版边界：**GPU 热路径默认同组（`engine`）不跨进程**；跨进程 GPU 拆分是 P4 的验证/可选能力（先做 P0 可选 smoke：两个小进程验证 handle 打开/读写/关闭；不阻塞 P0 gate）。CPU/ref 后端上的跨组 shm ring/tensor 从 P1 起作为硬要求测试。

#### 2.11.6 生命周期与故障边界

- **通道状态**：`CREATED → HANDSHAKE → READY → RUNNING → DRAINING → CLOSED`，异常 `FAILED`；每次（重）启动 `epoch++`；新 epoch 建立前不接收数据；旧 epoch 帧一律丢弃。
- **正常停止**：主引擎先停止接收新请求 → drain 在途 step → 通知 aux 组 `DRAINING` → 等在途 shm 帧/tensor 槽归还/超时 → 关闭 ring（state=CLOSED）→ 主引擎发布结束；aux worker 退出或等待 supervisor 重启。
- **崩溃检测**：握手完成后 bootstrap socket 已关闭并 unlink，**热路径没有 socket EOF 可读**；死亡检测使用**共享内存心跳时间戳**（worker 线程约 5–10ms 更新，阈值如 150ms 可配；spike 实测 ~192–193ms 检测到 worker 死亡；owner 死亡时 worker 约 150ms 后自退）+ step 超时。生产运行时仍由 supervisor 负责重启/重建新 epoch 通道；spike 未实现完整 supervisor 自动重启流程（P1 接入）。aux 检测到 primary 死亡：停止读取、关闭 GPU IPC 映射（如已打开）、退出；不假设旧 epoch 映射仍有效。
- **不完整帧/损坏**：producer 崩溃时未发布的槽不被消费；已发布但损坏的帧由 consumer 校验 catch（长度/偏移/布局/seq/checksum/槽状态机），一旦协议违例标记通道 `FAILED`、停止依赖请求、由 supervisor 重建；**不尝试复用旧 epoch 半写槽**。spike 只做了注入/单测级覆盖（坏 checksum、旧 seq、worker `_exit`），**未实演写一半 tensor 槽的崩溃恢复**（P1 补）。
- **背压/超时**：credit 用尽或 tensor 槽全 READY 时 producer 只做有界等待/失败，不无限阻塞热路径；超时由请求/step 级 deadline 处理并计入指标。spike 验证：ring 满返回 `Full`、tensor 槽耗尽返回 `NoSlot`（有界重试后成功，未覆盖/丢失数据）；超限 `TooLarge`、坏 checksum/旧 seq poison 通道、空闲 CPU=0。
- **内存回收**：未命名 memfd 在所有 fd 关闭后由内核回收；控制 socket/通道句柄由 supervisor 在重启时清理；manifest/部署校验确保无遗留命名文件；崩溃后不能假设旧映射仍有效。
- **安全/信任**：共享内存不是沙箱；同组/跨组 peer 均为同 UID 原生代码，恶意或 buggy peer 可破坏共享区/拖垮对方。v-kernel 插件、Clevis UI、其他租户绝不加入原生组/不拿 fd/不映射 shm；kernel-public embedded 服务的 aux 通道必须来自签名 release/部署配置并经 kernel 白名单校验；禁止 v-kernel 在运行时动态创建/选择通道。

#### 2.11.7 宿主 × 插件组矩阵

| 角色 / 组 | standalone（`shallow-infra` 进程） | embedded（`clevis-host` 内 kernel-public） | 独立 worker（`shallow-infra-worker`） | 允许传输 |
| --- | --- | --- | --- | --- |
| `engine` 主组（core+backend+model+KV/PLE+嵌入式 NexusDB+scheduler+HTTP） | primary 进程内 | kernel-public 服务内（同 clevis-host 地址空间，仅此服务） | **不允许**（primary 组不可拆） | 组内 `direct`；首版不跨进程 |
| `sampler` 组（可选） | 默认在 primary 同组；部署可拆到 worker | 默认在 kernel-public 内；可拆到外部 worker | 允许（CPU logits tensor + ring） | 同进程 `direct`；拆分为 `shm`（H2D/D2H 或 host tensor） |
| `tokenizer` 组（可选） | 同进程或 worker | 同进程或外部 worker | 允许（请求级 ring/tensor） | `direct` 或 `shm` |
| `observability`/exporter 组 | 同进程或 worker | 同进程或外部 worker | 允许 | `control-rpc`（冷）或 `shm`（若批量指标） |
| Clevis `shallow-infra-control` / `shallow-infra-ui` | 在 `clevis-host`；与引擎不同进程 | 在 `clevis-host`；与 kernel-public 同地址空间但为独立 v-kernel 插件实例 | 不适用 | 仅冷控制：standalone Unix socket / embedded `kernel_service_call`；**不共享指针/shm/不加入原生组** |
| Clevis 其他 v-kernel 插件 | 不加入原生组 | 不加入原生组；不能调用非 owner 引擎 | 不适用 | 无 |

嵌入式 NexusDB/PLE store 属于 `engine` 主组私有资源：aux worker、Clevis control/UI、其他 v-kernel 均不得访问 store 目录、KV 页句柄或 `.ple` 映射；跨组没有 KV/PLE shm 通道。
| `shallow-infra-embedded` kernel-public 宿主 | 不适用 | `clevis-host` 内；C ABI 给 kernel，永不 dlclose | 不适用 | kernel-service/host C ABI（低频控制） |

#### 2.11.8 测试矩阵与已验证范围（补充 §2.8）

| 测试层 | 内容 | 无 GPU CI / 主机侧状态（2026-12-25） | MI50 runner / 后续 |
| --- | --- | --- | --- |
| 组/放置校验 | 同组 direct 通过；跨组 direct 拒绝（`PLACEMENT_VIOLATION`）；engine 放 worker 拒绝；embedded 放普通 vk 拒绝；通道哈希/大小/方向不匹配拒绝；热路径 RPC 声明拒绝 | **spike 原型已实测**：33 项 placement 测试覆盖 `PLACEMENT_VIOLATION`/`INVALID_PLACEMENT`/`HOT_RPC_FORBIDDEN`/`CHANNEL_MISMATCH`；5 种握手字段注入覆盖 `CHANNEL_HANDSHAKE_FAILED`（owner exit 6）；**未覆盖**签名 release/IR/量化/`DEVICE_BUSY`/`HOST_MODE_UNSUPPORTED`（P1 生产运行时补齐） | 真实 manifest/签名/Clevis 校验；发版前回归 |
| 同组直连 ABI | 核心↔backend-ref/model↔sampler 同组；每 step 一次 execute；无 JSON/serde/新分配/线程创建 | **spike 原型已实测**：3 个真实 cdylib（provider/consumer/跨组诱饵）`dlopen`，同组 C 函数表+opaque handle 直调通过；跨组 direct 被拒 `PLACEMENT_VIOLATION`；cdylib 未定义符号无 serde/json/socket/sendmsg/recvmsg/memfd 导入；仍待生产 ABI/IR/插件接入（P1） | gfx906 + ref 对照 |
| shm ring/tensor | 两进程（主 + worker）SPSC 回绕、背压、大 tensor 零拷贝、多槽复用、布局哈希/epoch/seq 校验、内存序压力、fd 传递/权限、泄漏 | **spike 原型已实测（主机 x86_64；非 MI50、非生产运行时）**：owner+worker `memfd_create`(16,859,136 B)+`SOCK_SEQPACKET`/`SCM_RIGHTS`，握手后关闭/unlink bootstrap socket；8×4096B SPSC ring（inline ≤4064B）、4×4MiB tensor 槽；1KiB/4064B/64KiB/4MiB 内容+checksum 全过；futex 背压/空闲（idle CPU=0）；seq/checksum/epoch/槽状态机；`ulimit -l 8192` 下 selftest 12/12 + bench 通过（spike 不调用 mlock/MAP_LOCKED）；**64KiB 走 tensor 槽非 ring** | MI50 真机复测：shm 路径预期不依赖 memlock；pinned/HIP 另测（§2.11.10） |
| 故障/生命周期 | kill aux、kill primary、heartbeat 超时、未发布半帧、协议违例 poison、重建新 epoch、supervisor 清理、主/辅退出顺序 | **spike 原型已实测**：worker 死亡心跳阈值 150ms（实测 ~192–193ms）；owner 死亡 worker 自退；backpressure `Full`/`NoSlot`；oversize `TooLarge`；坏 checksum poison；旧 seq 拒绝；5 种握手 mismatch；**未覆盖**：真实 supervisor 重启/新 epoch 恢复、写一半 tensor 崩溃恢复实演、心跳实时调度 | P1 接入真实运行时后补 supervisor/epoch 恢复与长稳 |
| 8MiB memlock / pinned / 降级 | host shm 不占 memlock；`hipHostRegister`/HSA pinned 记账；pinned ≤8MiB 预算；GPU IPC 失败降级 | **spike 部分实测**：host shmem 路径在 `ulimit -l 8192` 下通过（不调用 mlock/MAP_LOCKED）；**未测** `hipHostRegister`/HSA pinned 行为（本机模拟 ulimit，非 MI50） | P0/P1/P4 MI50 专项：`hipHostRegister`/pinned 与 8MiB 记账、握手读取 `RLIMIT_MEMLOCK` 校验、pinned 失败降级/`CHANNEL_TRANSPORT_UNAVAILABLE` |
| 双宿主 harness | 同一 release 的 standalone 与 embedded harness（mock kernel-public host）启动/停止/重连；`destroy` 后线程 join、GPU/内存预算、日志 hooks、不调用 dlclose；双 v-kernel/owner 拒绝 | 未验证（spike 仅 placement 层 host_mode/process kind 规则）；P1 生产运行时 + host harness 实现 | 两种宿主数值/指标对拍 |
| 宿主机一致性 | 同 prompt/temperature 0/同模型下 standalone 与 embedded 输出逐 token 一致 | 未验证（P1） | Qwen4-35B-A3B 短对拍（预算/时间允许）；tiny ref 常态回归 |
| 嵌入式不卸载/崩溃域 | 引擎退出/停止后 so 映射仍在但不执行；embedded fatal 致宿主退出并重启；standalone 崩溃不影响控制面 | 未验证（P1 harness 模拟；P3 真实 clevis-host） | 真实 clevis-host（v2.1 可用后） |
| GPU 跨进程 IPC | two-process HIP IPC handle open/map/读写/关闭；跨进程同步/doorbell；失败降级 pinned/shm；主机直装环境可用性 | **未做**：spike 未调用 HIP/ROCm/HSA；manifest 的 `hip-ipc`/`pinned-shm` 仅声明占位；运行时只实现 host `shm` | P0 可选 smoke / P4 专项：`hipIpcGetMemHandle/hipIpcOpenMemHandle`、跨进程 event/stream/doorbell、失败降级 pinned 或 `CHANNEL_TRANSPORT_UNAVAILABLE` |
| 热路径无 RPC | tracing/计数器/符号扫描确认 step/token 路径无序列化/RPC/Clevis HostApi；跨组只有 shm 帧 | **spike 原型已部分实测**：cdylib 无 JSON/serde/socket 导入；热路径函数只接受 `&ShmRegion`（无 socket 参数）；生产插件需接入 CI tracing/符号扫描（P1） | 同左 |

#### 2.11.9 首版范围（避免过度工程）

- **P1 必须**：把 §2.11.10 的 spike 原型并入**生产运行时**：release manifest 的 group/channel 声明与放置校验器（含 `storage` pin/store_root 校验、签名 release、`CHANNEL_TRANSPORT_UNAVAILABLE`、`RLIMIT_MEMLOCK` 校验）；同组 direct 热路径；两个 host 共用；嵌入式 NexusDB 只在 `engine` 主组（不新增组/通道）；一个可选的 aux 组跨进程 shm 示例（走生产 manifest/supervisor/epoch 路径，默认部署不拆分）；无 GPU CI 全绿。
- **P1 不做**：GPU 跨进程热拆分、默认多进程化、动态通道/动态放置、跨组 KV 迁移。`engine` 组（含 backend/model）默认永远同进程；MI50 真实推理不依赖 shm/host IPC。
- **P0/P1 专项（MI50）**：在目标机实测 `hipHostRegister`/HSA pinned 与 `RLIMIT_MEMLOCK=8MiB` 的相互作用、真实 shm 路径 8MiB 约束；若 pinned 申请失败按 §2.11.5 降级顺序（非锁页 memfd/shmem + ≤8MiB pinned 小块 + HIP IPC）处理，不静默失败。
- **P2**：记录同组 vs 拆分 shm 的开销（spike 的性能数字仅本机单次、波动可达约 2×，**不得引用为性能承诺**）；确认同组直接路径没有额外序列化/拷贝；embedded vs standalone 性能差在噪声/目标范围内（如 ≤2–3%，以实测为准，初始门槛）。
- **P4**：完成 MI50+ROCm 6.3.3 上 HIP IPC/跨进程同步可行性评估，并验证 `hipHostRegister`/pinned 8MiB 记账与降级；若稳定且收益明确，启用 GPU 跨进程 aux 拆分（如 sampler/观测），否则保持同组并仅允许 CPU/ref/control 类拆分（必要时 `CHANNEL_TRANSPORT_UNAVAILABLE` 拒绝）。


#### 2.11.10 主机侧 spike 实测状态与限制（2026-12-25）

**范围**：本地 Linux 原型（agent 主机 Ubuntu 26.04.1、内核 7.0.0-48、nproc 20、rustc/cargo 1.100.1），验证 §2.11.1–2.11.6 关键假设；**不是生产运行时、不是 MI50 实测**；参考报告 `/home/wpp/.minimax/bunny/artifacts/inference-framework/plugin-group-spike/REPORT.md`（§9.4 [I6]）。

**已实测（主机 direct/shm 路径）**：

- **放置/握手校验**：33 项 placement 测试覆盖 `PLACEMENT_VIOLATION`/`INVALID_PLACEMENT`/`HOT_RPC_FORBIDDEN`/`CHANNEL_MISMATCH`（默认全组 primary 同进程、显式 aux 拆分合法；engine 进 worker/组进 v-kernel 空间/部署覆盖 ABI 键被拒）；运行期 5 种握手字段注入（layout_hash/abi/magic/slot_config/epoch）覆盖 `CHANNEL_HANDSHAKE_FAILED`（worker 拒，owner exit 6）。
- **同组 direct**：3 个真实 cdylib（provider/consumer/跨组诱饵）经 `dlopen(RTLD_NOW|RTLD_LOCAL)` 加载；consumer 通过 C 函数表 + `SiDirectStepV1` 借用指针 + 不透明句柄直调同组 provider（栈上构造参数，无 JSON/serde/socket）；跨组同 ABI 插件被拒 `PLACEMENT_VIOLATION` 并保持未接线；unwire 后调用返回 `SI_ERR_UNWIRED`；符号扫描确认 cdylib 未定义动态符号无 serde/json/socket/sendmsg/recvmsg/memfd 导入。
- **跨组 shm**：owner+worker 两进程；`memfd_create(MFD_CLOEXEC|MFD_ALLOW_SEALING)` 区域 **16,859,136 B**（header 4KiB + req/resp 两个 SPSC ring header 各 4KiB + 各 8×4096B slot + tensor 描述表 4×256B + 4×4MiB tensor 槽），经 `SOCK_SEQPACKET` + `SCM_RIGHTS` 传 fd；握手后**关闭并 unlink bootstrap socket**，热路径函数只接受 `&ShmRegion`（无 socket 参数）；双向 SPSC ring（8×4096B，32B frame + inline ≤4064B）、4×4MiB tensor 槽、futex 背压/空闲、seq/checksum/epoch/槽状态机、心跳检测（测试阈值 150ms，实测 ~192–193ms）通过；1KiB ring、4064B 最大 inline、64KiB tensor、4MiB tensor 内容+checksum 全对；backpressure `Full`/`NoSlot`、oversize `TooLarge`、坏 checksum poison、旧 seq 拒、owner/worker 死亡检测通过；`cargo test` debug/release 58 项全绿、selftest 12/12。
- **8MiB memlock 复测**：spike **不调用 `mlock/MAP_LOCKED`**（源码扫描为空，`mlock_scan` 无匹配）；在子 shell `ulimit -l 8192` 下 selftest 12/12 与 bench（含 16.08 MiB memfd 区域）通过——证明 host shm 路径占普通 shmem 页、不占 `RLIMIT_MEMLOCK`（本机模拟，**未在 MI50 实机跑**）。

**待 MI50 实测 / 后续（不得写成已有）**：

- **GPU/HIP IPC**：spike 未调用 HIP/ROCm/HSA；`hipIpcGetMemHandle/hipIpcOpenMemHandle` 映射、跨进程 event/stream 同步或 device→host doorbell、`hipHostRegister`/HSA pinned 与 `RLIMIT_MEMLOCK=8MiB` 的记账行为均**未验证**（P0 可选 smoke / P4 专项）；manifest 的 `hip-ipc`/`pinned-shm` 目前只是声明/校验占位。
- **真实运行时/Clevis**：未实现生产插件注册/生命周期/调度/KV/MoE、签名 release 校验、`DEVICE_BUSY`/`HOST_MODE_UNSUPPORTED`、Clevis embedded/kernel-public 运行时接入（仅 placement 层 host_mode 规则）；supervisor 自动重启/新 epoch 恢复、写一半 tensor 崩溃恢复实演待 P1。
- **工程化限制**：仅 Linux 原语、单通道单实例、无多租户/多通道/动态通道；无硬件内存保护（两端均 `PROT_READ|PROT_WRITE`，未对 consumer tensor 段单独 `mprotect(PROT_READ)`）；心跳线程用 sleep 非实时；未做 fuzz/loom/形式化验证；64KiB 帧走 tensor 槽而非 inline ring（`payload_len` u16 + 4096B stride 限制）；吞吐/延迟为本机单次且波动大（重跑可达约 2×），**不得引用为性能承诺**。

**降级路线（与 §2.11.5 一致）**：host 大张量走非锁页 memfd/shmem（spike 已验证）→ pinned 只保留 ≤8MiB 小块（manifest 声明，握手校验 `RLIMIT_MEMLOCK`，超出拒绝）→ GPU 显存共享走 HIP IPC（待 MI50 验证）→ 都不满足则该拆分被启动校验拒绝（`CHANNEL_TRANSPORT_UNAVAILABLE`），不静默改用 RPC/慢路径；GPU 热路径默认仍留在 `engine` 同组同进程。


### 2.12 专家预测 sidecar 与异步预取接口（v0.5 新增；CPU 异步、不占显存）

本节定义 CPU 预测 sidecar 与 engine/backend 的接口边界；**它是性能/预取组件，不是模型 correctness 的一部分**。

**定位与硬约束**：

- **CPU 侧异步、不占显存**：sidecar 在 `engine` 主组同进程的专用 CPU 线程上运行（非插件、非独立进程、不启动 PyTorch/ROCm 运行时、不创建 HIP context）；权重为导出后的 int8 ≈21MB（fp32 checkpoint 80.4MiB 仅作来源/校验），常驻主机内存、**不 mlock、不进 VRAM、不进 NexusDB**；每 token 输入/输出缓冲约 40 层 × 256 维 × f16 ≈20KB（双缓冲约 40KB，计入主机内存；若使用 pinned 小环则计入 ≤8MiB memlock 总预算）。
- **只给建议、不保证命中**：预测器输出用于**预取队列、MRU/touch 保留优先级**与（后续可选）模糊兜底的优先级；不得改变真实 router top-8/权重或 MoE 数学结果。禁用/失败/低置信时自动退化到“无预测/按需装载/预热”路径，请求结果不变。
- **不阻塞热路径**：router probs 通过主机可见小缓冲/事件或 copy stream 异步 D2H 交出，**禁止每层 `tensor_get_async + synchronize`**；预测/入队/淘汰决策不放在 GPU 计算依赖链上；**主推理绝不等待预取 H2D**（§3.5.7/§3.5.8 区分“预取等待”与“P1/P2 仍需计量的 demand miss 冷启动路径”，不把未验证写成零等待）。
- **归属边界**：GPU expert cache、host expert tier、CPU 预测器与 slot map 都是运行时结构，**不进 NexusDB、不进 Clevis**；NexusDB 只承载 KV/SSM 逻辑页/状态表与 PLE 运行期表映射（§5.7/§10）。

**接口（工作名，非冻结；C ABI/内部 Rust trait 按 §2.7 版本化）**：

| 接口/对象 | 语义 | 关键约束/默认值 |
| --- | --- | --- |
| `PredictorDescriptor` | 模型插件/manifest 声明的预测器元数据：`arch=per_layer_mlp`、`layers=40`、`in_dim=256`（router probs f16）、`hidden=512`、`out_dim=256`、`params=21,043,200`、checkpoint 文件名/sha256、导出 dtype（int8/fp32）、`default_threshold=0.01`、`default_budget_b=80`（专家/token，全局配额）、`slot_pool_h=0`（统一 138 槽/层） | 主力 checkpoint `ds_v2_p512_e30.pt`（84,279,593 B，sha256 `6145077291fcc1e76d47346ef6f1922a362c8eeae31436b60c6c7dc10a69a3e3`，21.04M 参数）；紧凑备选 `p2_shared_film_p2048_wce1.pt`（21,661,591 B，sha256 `cb07062520f1c9a3bc17ece68c32f78e24bf640610f3f6a5328746202df8012a`，5.41M 参数，等上传下权重损失约差 0.075pp、CPU MACs 约 10×——默认不选）。int8 量化对新 v2 checkpoint 尚未验证；如启用须在新 val 重验量化损失。 |
| `predictor_feed(layer, token_pos, probs_t[256] f16) -> ()` | 异步投喂 token 当前层 router probs；按层流水启动预测（可 N=1 逐层或 N=10 分块提交；不阻塞 engine 线程） | **one-token-ahead、same-layer**：probs`_{L,t}` → 预测 token t+1 在层 L 的专家分布；不使用未来 token；**前缀/请求首 token 没有前驱 → 不预测（`NO_PREDICTION`）**。N=1 理论提前量 ≈一个 token（40 tok/s 时约 25ms；假设值，MI50 未实测）；N=10 分块提前量约 18.8–25ms、4 次/token，是 DESIGN 折中建议；N=40 对最早层提前量为 0，不推荐（除非上传仍逐层流式发出）。 |
| `predictor_scores(layer) -> [f32; 256]` | CPU 推理：LayerNorm(256)→Linear(256→512)→GELU→Linear(512→512)→GELU→Linear(512→256)；每层约 0.52M MACs，40 层约 21M MACs/token | 预测器 MACs 相对 MoE 很小，但老 Xeon（无 AVX2）单/多线程延迟**未实测**；P1 优先微基准测量，不预设开销可忽略；不得为它单独拉起重型 GPU runtime。 |
| `prefetch_plan(step_token, scores, threshold, budget_b, layer_quotas, branch_ctx)` | 生成候选预取/保留计划：按分数 ≥ threshold 过滤、按分数排序、遵守全局 B 与每层配额、对已驻留专家执行 MRU/touch（零带宽保留） | 默认 threshold=0.01、B=80（平均 ≤2 专家/层/token；预算按层分配，未用配额可让给其他层）；候选按 expert 权重/分数排序；可配置关闭 MRU/touch。离线结果见 §3.5.7（不是运行时验证）。 |
| `prefetch_enqueue(layer, expert_id, priority, epoch, branch_id) -> Accepted/Dropped` | 把候选交给异步装载队列（host tier → pinned ring ≤8MiB 分块 → H2D → 目标空闲槽/staging）；同专家请求合并（coalesce）；有界队列 | 只接受写入 `FREE` 槽或 staging，或写入不在 `IN_USE` 且可兼作 staging 的槽；**不驱逐 `IN_USE` 槽**；丢弃/拒绝要带原因（`QUOTA`/`NO_SLOT`/`COALESCED`/`STALE_EPOCH`/`NO_PREDICTION`/`QUEUE_FULL`）；取消/过期按 epoch/generation 失效，不阻塞调用方。 |
| `slot_map_begin/commit(step, generation)` | 双缓冲 slot map：计算读取 active slot map；异步装载更新 next/staging map；到 token 边界通过 event/timeline semaphore 原子切换 | 槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数 + epoch/generation；`LOADING` 不参与淘汰；`IN_USE` 槽 pin 到本层/本 step 计算结束；进行中的 DMA 由 fence/generation 保护，旧 DMA 不得覆盖新内容；切换失败/超时保持旧 map 并丢弃新预取（不等待）。 |
| `branch_ctx` / `predictor_branch` | **分支/候选预取（MTP3/draft 交互）**：对草稿候选 token 或可能的验证分支，按分支生成候选预取集；合并跨分支公共专家并提高优先级；分支预算从全局 B 切分 | **仅投机性**：为被拒分支预取的槽标记 `branch_id/epoch`，拒绝后可在后续边界回收/淘汰，不影响 correctness；verify 的 K+1 位置使每层在用并集约 24–32 专家（仍远小于 138 槽；batch>1 时并集增大需配额/回退）；无法容纳时取消分支预取而不是等待或驱逐 in-use 槽；MTP3 下实际收益/带宽未验证。 |
| `predictor_metrics()` | 暴露计数/直方图给 §6.4：评分延迟、候选数、预取命中/精度、demand miss、配额拒绝、分支丢弃、等待时间、fallback 次数 | 热路径只做原子计数/固定桶；不逐 token 写日志/DB。 |

**正确性与失败不变量**：

1. **数学正确性不依赖预测器**：P1/P2 的无质量损失模式始终按真实 router top-8/权重计算；预取/保留只改变“专家何时/放在哪个槽”，不改变“算哪些专家”。skip+renorm/替代/低精度 fallback 是后置评估的模糊兜底模式（§3.5.8），默认关闭。
2. **槽位保护**：仅 `READY && !IN_USE` 槽可 LRU 淘汰；`LOADING` 槽不得被覆盖；当前层/当前 step 在用槽 pin；任何情况下不得出现“为装载新专家而驱逐正在计算的槽”的进退两难。
3. **无空闲槽/预测失败/无前驱**：取消预取或跳过该候选并记录指标；不阻塞、不重试风暴；冷启动/前缀边界无前驱时降级为 prefill 逐层流式装载/预热或 demand 路径（P1/P2 的 demand miss 可能仍需等待并按指标计量；只有后续模糊 fallback 才可能把残余 miss 变成非等待路径，且质量未验证）。
4. **分支/并发安全**：DMA 完成用 fence/event，槽位复用前校验 generation；token 边界原子切 map；旧 epoch/branch 的预取结果必须失效；并发上传与计算引用计数不出现 ABA/UAF。
5. **可用性/降级**：sidecar 可整体禁用；预测器加载失败/校验不符 → 不阻止模型加载，降级无预取并上报 `PREDICTOR_UNAVAILABLE`（非模型错误）；GPU expert cache/host tier/预测器绝不写入 NexusDB/Clevis。

---

## 3. AMD MI50（gfx906）首版后端与 Qwen4-35B-A3B（qwen4exp）执行架构

目标后端插件：**`shallow-infra-backend-amd`**（首版绑定 `target_arch = gfx906`）；首个真实模型插件：**`shallow-infra-model-qwen4-moe`**；可选简化回归：`shallow-infra-model-llama`（dense，非首版主轴）。本节优先引用实测审计 `MI50_ENV_AUDIT.md`；性能数字均为待测目标。

### 3.1 已实测/已核实事实

#### 3.1.1 MI50 主机现状（只读审计，2026-12-25 21:20–21:23 CST）

| 项目 | 实测事实 | 对设计的直接影响 |
| --- | --- | --- |
| 主机/SSH | `wpp@192.168.31.121`（端口 22，密码认证；认证信息不入文档）；用户 `wpp`（uid 1000，属 sudo 但无免密）；`/dev/kfd`、`/dev/dri/renderD128`、`/dev/dri/card1` 的 ACL 已授 `wpp` rw | P0 可 SSH 直连采集/短基；安装/系统改动需用户交互授权；设备节点权限已满足 |
| OS/内核/CPU | Ubuntu 26.04 LTS；内核 `7.0.0-56-generic`；Xeon E5-2670 v2（1 路 10C/20T，2.50GHz；AVX/F16C，**无 AVX2/AVX-512**） | P0 已在 Ubuntu 26.04/kernel 7.0.0-56 用用户前缀 ROCm 6.3.3 实测通过（[I5]）；CPU 专家路径只能靠 AVX/F16C，20 线程，性能预期有限（P1 实测） |
| 内存/磁盘 | 60GiB RAM（可用约 35GiB；swap 11GiB 几乎未用）；NVMe 469G，P0 复核剩 **216 GiB**；`ulimit -l` 仅 **8192 kB（8MiB）**，nofile 1024 | Host 需容纳 L0–L39 专家 19.922 GiB + PLE 懒加载页缓存 + NexusDB/页缓存；pinned/shm/registered 锁页总量必须 ≤8MiB（或经用户授权调高 `LimitMEMLOCK`）；磁盘为 `.ple` 派生图/缓存留余量 |
| GPU/显存 | PCI `05:00.0` `1002:66a1` Vega 20（rocminfo 设备名 `AMD Radeon Pro VII`，`gfx906:sramecc+:xnack-`，60 CU，wave64）；VRAM **15.984 GiB**（17,163,091,968 B）；空闲 sysfs used 0.491 GiB（桌面）；旧 llama-server 运行时 fdinfo VRAM **14.263 GiB**（非 MoE 2.574 + L40 专家 0.516 + GPU 专家缓存 10.742 + KV/工作区 0.431），GTT **20.239 GiB**（L0–L39 专家 19.922 + 杂项） | 16GB 档已确认；P0 实测空闲可用 VRAM 15.493 GiB（15.984−0.491 桌面）；预算必须按 15.984 GiB 总量扣桌面，不复用旧“11GiB host cache”口径（见 §3.3） |
| 时钟/温度/功耗 | sclk 1700 MHz、mclk 1000 MHz；温度 36–39°C；PPT 27W（cap 190W）；风扇 36 RPM（低负载快照，非压测） | 散热/性能墙需 P0/P2 实测；不作预设 |
| 系统 ROCm / 用户前缀 | 系统仍**无**系统级 ROCm（无 `/opt/rocm`、无 deb 包）；**P0 已从 AMD 官方 ROCm 6.3.3 (Ubuntu 24.04 noble) 包解包到用户前缀 `~/shallow-infra-p0/rocm/opt/rocm-6.3.3`（约 1.2GB，另 `syslibs/` 约 49MB；`debs/` 378MB 可删）**；`source ~/shallow-infra-p0/env.sh` 后 `hipcc 6.3.42134`/`rocminfo`/`rocm-smi` 可用，`rocminfo` 直接识别 `gfx906`（**无需 `HSA_OVERRIDE_GFX_VERSION`**）；未用 sudo、未改系统包/脚本 | HIP 工具链已实测打通（[I5]）；依赖 `env.sh` 注入 `libxml2.so.2`/`libicu74`（lld 需要），脱离 env 可能缺库；系统无 clang 可用 ROCm clang 18/gcc 15.2 |
| 便携 ROCm 环境（旧） | `/home/wpp/q4train`（约 24G）：Python 3.13.18 + PyTorch 2.7.0+rocm6.3（`hip 6.3.42131`），无 hipcc；其 `env.sh` 设 `HSA_OVERRIDE_GFX_VERSION=9.0.6` | 已被 `~/shallow-infra-p0` 前缀替代为 P0 smoke 路线；`HSA_OVERRIDE` 仅保留诊断用途，不进生产启动脚本 |
| Vulkan/RADV | `vulkaninfo` 可用（Vulkan 1.4.341；RADV VEGA20，Mesa 26.0.3）；现有 llama.cpp 为 **Vulkan 后端**（`GGML_VULKAN=ON`, `GGML_HIP=OFF`） | 作为 P0/P2 基线（现有服务）与 HIP 路线的对照/兜底 |
| 现有推理服务 | `llama-server` `127.0.0.1:8080`，非 systemd，由 `/home/wpp/launch_server.sh` 启动（sha256 未变）；P0 停服 26s 窗口后已按原 environ 恢复为 **PID 108326**，`/health` ok；启动参数 `--load-mode none --lazy-mode on --cache-ram 0 -ot per_layer_token_embd=CPU -ngl 99 --n-cpu-moe 40 --moe-cache-mib 11000 -c 8192 -fa on --jinja -np 1 -ctk f16 -ctv f16 -b 2048 -ub 1024 -t 20 --spec-type draft-mtp --spec-draft-n-max 3`；日志提示无 API key 且 CORS 全开 | `--moe-cache-mib 11000` 语义经 help 实测为 **GPU 侧缓存 CPU 专家** 10.742 GiB；`--n-cpu-moe 40` 让 L0–L39 专家留 CPU、L40 专家在 GPU；PLE 走磁盘 mmap 懒加载（RSS 仅 274 MiB）；新引擎避免占用 8080 且强制 Bearer token/loopback |
| 目标模型文件（P0 已解析） | `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/`：分片1 23.021 GiB（24,719,106,144 B，911 张量）+ 分片2 10.729 GiB（11,520,258,240 B，仅 1 张量 `per_layer_token_embd.weight [128, 160003584]` IQ4_NL PLE 大表）；两分片权重合计 **33.740 GiB**（另 `mmproj-BF16.gguf` 0.84GiB，未启用）；`general.architecture = qwen4exp`，41 层 = 30 SSM/递归层 + 10 全注意力层（L3,7,…,39）+ 1 MTP 层（L40），hidden 2048，256 专家/top-8，expert FFN 512，16 heads / 2 KV heads（GQA），key/value length 256 | 不可能全进 16GB VRAM；必须按混合 SSM/注意力 + MoE 分层 + PLE `.ple` 懒加载设计；量化分布与逐层专家表见 §3.3/§3.4（[I5]） |

#### 3.1.2 gfx906 硬件事实（官方规格 + P0 实测）

- 官方/公开：60 CU、wave64、每 CU 64 KiB LDS、256 KiB VGPR file；FP16 26.5 TFLOPS / FP32 13.3 / INT8 53 TOPS 为 32GB 规格页峰值（同 gfx906 架构参考）；**无 MFMA**；LLVM 指令页列有 `v_dot2_f32_f16`、`v_dot4_i32_i8` 等。
- **本机 P0 实测（[I5]）**：`rocminfo` 直接识别 `gfx906:sramecc+:xnack-`（设备名 AMD Radeon Pro VII），60 CU、wave64、LDS 64 KiB/CU、L1 16 KiB、**L2 8 MiB**、max waves/CU 40、workgroup 1024；VRAM 15.984 GiB（17,163,091,968 B）、mclk 1000 MHz × 4096-bit（理论 1024 GB/s）、sclk 1700 MHz；HIP runtime/driver 60342134。L2 以本机 rocminfo 为准（8 MiB，修正早先 4 MiB 说法）。
- **P0 微基准（朴素 HIP 原型，非优化上限）**：HBM read 峰值 **837.62 GB/s**（256 MiB，81.8%×1024）、2 GiB 822.50 GB/s、copy 758–759 GB/s、write 605–612 GB/s（≈59%）；空 kernel 异步发射 1.806 µs（1×1）/2.551 µs（480×256），同步往返 12.572 µs；朴素 FP16 GEMV 最高 **415.88 GB/s**（0.415 TFLOPS，实测读峰值的 49.7%，`K=4096` shape 仅 191.54 GB/s），朴素 GEMM 最高 **2.955 TFLOPS**（26.5 标称的 11.2%）；全部 GEMV/GEMM 对 CPU FP64 参考 max_rel ≤ 5e-6。
- **ISA 检查（P0）**：gfx906 产物中 `v_mfma*`=0、`v_dot2*`=0、`v_dot4*`=0、`v_pk_fma_f16`=0；FP16→FP32 乘加由 258 条 `v_fma_mix_f32` 完成；global load/store 与 ds_read/write 正常。gfx906 ISA 支持 dot2/dot4，但普通 HIP C++ 未自动生成，需后续手写/内建优化验证。
- **P0 未验证/待 P1 基准**：Q4_K/Q5_K/Q6_K（及 Q8_0/IQ4_NL）反量化 GEMV 与 MoE 分组专家、PCIe host↔GPU 实际带宽、host RAM 读带宽（19.922 GiB L0–L39 专家 tier）、gfx906 持续满载热/功耗/降频、LDS 实际峰值、FP16 峰值独立校准、PLE `.ple` 打包/读取、SSM state 实际占用。

### 3.2 主机直装工具链（不采用容器；P0 已验证）

**决定：不使用 Docker/OCI/任何容器方案。** P0 已用**用户前缀 ROCm 6.3.3** 在主机上打通 HIP 工具链（无 sudo、无系统包/系统配置修改、无容器；[I5]）：

- 前缀位置：`~/shallow-infra-p0/rocm/opt/rocm-6.3.3`（由 AMD 官方 ROCm 6.3.3 Ubuntu 24.04 noble deb 包 `dpkg-deb -x` 解包，约 1.2GB；另有 `debs/` 378MB 可删）；`~/shallow-infra-p0/syslibs/` 解包 `libxml2.so.2` 与 `libicu74`（ROCm lld 依赖；Ubuntu 26.04 只有 libxml2.so.16），仅通过 `LD_LIBRARY_PATH` 注入，不改系统库。
- 使用方式：`source ~/shallow-infra-p0/env.sh` 后 `hipcc --version` = HIP 6.3.42134 / AMD clang 18.0.0git；`rocminfo` 直接识别 `gfx906`（**无需 `HSA_OVERRIDE_GFX_VERSION`**，该变量仅留 `~/q4train` 旧 env）；`rocm-smi --showproductname --showmeminfo vram` 正常；`hipcc -O3 --offload-arch=gfx906` 编译 + HIP smoke + `hip_bench` 均通过。进程环境不要污染 llama-server（P0 恢复时用保存的原 environ；[I5] 已确认）。
- **不写系统/不改 `/opt/rocm`**：系统仍无 ROCm/clang；系统 `clang` 缺失但可用 ROCm clang 18 或 gcc 15.2.0；外网大文件下载较慢（`repo.radeon.com`/crates 可达但 325MB 包曾多次续传），保留 Cargo/包缓存或镜像选项。
- **P0 停服/恢复已验证**：2026-12-25 22:00:45–22:01:11 CST（26s）停原 `llama-server`（PID 83784），确认 8080 释放、VRAM 从 14.783 GiB 降到空闲 0.491 GiB；运行 `hip_bench` 3s 后按原脚本/environ 恢复为 **PID 108326**，health ok（21s 就绪），launch 脚本/二进制 sha256 未变；后续窗口可复用同一流程。
- **主机限制（必须纳入设计）**：`ulimit -l = 8192 kB (8MiB)`、nofile 1024、无免密 sudo、无系统 clang；**pinned/shm/registered 锁页总量必须 ≤8MiB**（含 staging ring、shm ring/tensor、ROCm runtime 自身锁页余量）；超出需用户/管理员授权调高 `LimitMEMLOCK`，未授权前不假设可改。`~/shallow-infra-p0` 属用户前缀可整体删除；系统 Rust 1.96.0 / git 2.53.0 / cmake 4.2.3 / gcc 15.2.0 / ninja 1.13.2 / Python 3.14.4 已装。
- **Vulkan/RADV 的定位**：当前可用且现有 llama-server（Vulkan 构建，PID 108326）是 P0/P2 的对照/基线；**Vulkan 不替代首版真实后端**（`shallow-infra-backend-amd` 仍为 HIP C++/gfx906 kernel）。若 HIP 工具链未来因升级失效，明确上报，不静默切 Vulkan。

### 3.3 首模型 Qwen4-35B-A3B（qwen4exp 混合 SSM/注意力 + MoE + PLE）与 15.984 GiB VRAM / 60GiB RAM / 216GiB NVMe 预算

**目标模型（已定；P0 已解析，[I5]）**：`Qwen4-35B-A3B-UD-Q4_K_XL`（`general.architecture = qwen4exp`，两分片权重合计 **33.740 GiB**；`mmproj-BF16.gguf` 0.84 GiB 未启用不计入）。P0 只读 GGUF metadata/tensor 表确认：

| 维度 | P0 实测/解析值 |
| --- | --- |
| 层结构 | **41 层**（0..40）= **30 个 SSM/递归层** + **10 个全注意力层（L3,7,11,…,39；full_attention_interval=4，compress_ratio=4）** + **1 个 MTP/nextn 层（L40，全注意力）** |
| 隐藏/注意力 | hidden **2048**；attention 16 heads / **2 KV heads（GQA）**；key/value length **256**；rope dimension_count 64、freq_base 1e7；context_length 训练 1,048,576（运行配置 8192） |
| MoE | **256 专家 / top-8**；expert FFN **512**；shared expert FFN **512**；L0–L40 全部带 `ffn_*_exps.weight`；L0–L15 gate/up Q4_K + down Q5_K（464 MiB/层），L16–L23 Q4_K+Q6_K（480 MiB/层），L24–L39 Q5_K+Q6_K（544 MiB/层），L40 Q5_K+Q5_K（528 MiB） |
| SSM | inner_size 4096、state_size 128、group_count 16、time_step_rank 32、conv_kernel 4；每序列需独立 recurrent/conv state |
| 超连接/索引 | hyper_connection count=4、low_rank=256；`attention.indexer` head_count=4、key_length=128、top_k=2048（图语义由模型插件实现，P1 校验） |
| PLE | `embedding_length_per_layer_input=128`、`ngram_size=3`、`heads_per_ngram=8`、`ple.layers=[1]`、16 个 head、各 head vocab≈10,000,019–10,000,189（head_offsets 0..~150M）→ **`per_layer_token_embd.weight [128, 160003584]` IQ4_NL**（分片2 独占 10.729 GiB / 20.48B 参数） |
| Tokenizer | `tokenizer.ggml.model=gpt2`，248,320 tokens / 247,587 merges；GGUF 内置 Jinja chat template（沿用 `--jinja`） |
| 量化分布 | 分片1（23.011 GiB，911 张量）：Q5_K 8.799 GiB / Q4_K 6.750 / Q6_K 5.310 / Q8_0 1.733 / IQ4_NL(token_embd) 0.266 / BF16 0.066 / F32 0.087 / F16 极小；分片2：IQ4_NL 10.729 GiB |

**三层存储实际口径（P0 对账，[I5]）**：

- 总权重 33.740 GiB 是 VRAM 总量 15.984 GiB 的 **2.11 倍**，全量驻留 GPU 不可能；现行 llama-server 可运行靠“GPU 14.263 GiB + GTT 20.239 GiB + PLE 磁盘 mmap 懒加载 10.729 GiB”三层分工（下表）。
- **重要修正**：`--moe-cache-mib 11000` 经 `llama-server --help` 实测是 **“GPU cache size in MiB for the MoE experts kept in the CPU”**，即 **GPU VRAM 上缓存 CPU 侧专家**的 10.742 GiB（覆盖 20.438 GiB 全部专家的 52.6% / CPU 侧 19.922 GiB 的 53.9%），**不是“11GiB host MoE cache”**；旧审计表述作废。`--n-cpu-moe 40` 表示 L0–L39 专家留 CPU（19.922 GiB），L40 专家 0.516 GiB 在 GPU；`-ot per_layer_token_embd=CPU` + `--load-mode none --lazy-mode on --cache-ram 0` 让 PLE 大表走磁盘 mmap 懒加载（进程 RSS 仅 274 MiB）。

| 层 | 存什么 | 实测/预算 |
| --- | --- | --- |
| **GPU VRAM 15.984 GiB** | 非 MoE 权重 **2.574 GiB**（attention/SSM/router/shared expert/hyper-connection/indexer/norm 等）+ L40 专家 **0.516 GiB** + **GPU expert cache（默认 11000 MiB = 10.742 GiB，对齐现有基线；可配置/按预算调整）** + KV/SSM state 池 + workspace。旧 llama-server 对账：2.574+0.516+10.742=13.832 GiB，余 0.431 GiB 为 KV/工作区；sysfs 14.783 GiB 含桌面 0.491 GiB | P0 停服后空闲 VRAM 15.493 GiB（15.984−0.491 桌面）；旧服务 14.263 GiB（fdinfo）。新引擎必须额外计入 **SSM recurrent/conv state 与 hyper-connection/indexer 状态**（P1 按模型插件计算），若超出 15.493 GiB 需下调 GPU expert cache/上下文/并发或调整放置 |
| **Host RAM 60GiB** | L0–L39 专家 **19.922 GiB** 的 host 侧存储/页缓存（GGUF mmap 懒读/按需驻留，不是“11GiB cache”）；PLE 原始 10.729 GiB IQ4_NL 在每次启动经 `ple` crate **临时转换**为 `.ple` v1 图像（位于 NVMe `runtime_root/tmp/ple/`；只读 mmap 页缓存工作集，不整表常驻，不整表 mlock；映射后 unlink 仍占 NVMe 磁盘页到映射关闭）；**CPU 预测 sidecar（int8 约 21MB + 小 probs/score 缓冲；不占显存、不 mlock）**；pinned staging/shm 锁页总量 ≤8MiB（`ulimit -l=8192 kB`）；嵌入式 NexusDB 元数据/页缓存/WAL 缓冲（有界；P1 默认非持久）；Clevis/Shallow Infra/UI/OS 页缓存 | 运行时（旧服务）总 60GiB、可用约 35GiB；停旧服务后复测；19.922 GiB 专家 backing + PLE 页缓存 + 预测器 ~21MB + 系统/引擎需统一记账，避免 OOM；`ulimit -l` 8MiB 是硬上限（未授权不改） |
| **NVMe 216 GiB 可用（P0）** | 现有模型目录 34.59 GiB（两分片 33.740 GiB + mmproj 0.84 GiB；只读源）；`~/shallow-infra-p0` 前缀约 1.7 GiB；**PLE 运行期临时 `.ple` 图像**（每次启动从 GGUF 临时转换：按 `.ple` v1 layers=1/dim=128/IQ4_NL layer_bytes=72B/stride=align64(128B) → 4096 + 160,003,584×128 B ≈ **19.07 GiB**，P1 实测转换耗时/峰值空间/清理；**不保留长期资产**；mmap 后 unlink 仍占磁盘页到映射关闭）；NexusDB store（P1 默认运行时可丢弃，可选 offload/快照 P2/P3）；releases/logs | 216 GiB 足够但必须预算：原分片不复制（hardlink/只读注册）；临时 `.ple` ≈19 GiB（unlink 前 builder 临时文件与最终文件峰值可能更高，P1 实测）与 store offload 空间需预留；回滚/重启需重新转换；外网大文件慢，避免重复下载 |

**语义线索 → 新引擎设计映射**：`--n-cpu-moe 40`/`-ot per_layer_token_embd=CPU` 等 flag 只是 llama.cpp 的放置手段，新引擎不照搬 flag 语义，而把实测事实转成三项原生能力：① **GPU expert cache（VRAM）+ host expert tier（L0–L39 19.922 GiB mmap）** 的分层缓存/预取/淘汰（§3.5.2）；② **混合 SSM/注意力状态缓存**：KV 只覆盖 10 个全注意力层 + L40（8192 上下文未压缩上界约 **176 MiB**：11 层 × 2 KV heads × 256 dim × K/V × 2B × 8192），SSM recurrent/conv state 与 hyper-connection/indexer 状态另计并由 NexusDB 逻辑表/页管理（§5）；③ **PLE 表（`.ple` 图像 + `ple` crate，IQ4_NL 块保留/CPU lookup，懒加载页缓存）**（§4.8）。

**PLE 与 NVMe/内存预算（v0.5，runtime_convert）**：P0 已确认第二分片就是单一 PLE 大表 `per_layer_token_embd.weight [128,160003584]` IQ4_NL（不是“engram 表待定”）；`.ple` v1 支持 IQ4_NL(32 elems/18 bytes) blocked 格式。按 v1 规则当 layers=1、dim=128 时 `layer_bytes = 4×18 = 72 B`、`stride = align64(72) = 128 B`，图像大小 ≈ `4096 + 160003584×128` = **20,480,462,848 B ≈19.07 GiB**（比原始 10.729 GiB 多约 8.34 GiB 的 stride padding；按 SPEC 的算术估算，P1 实测转换验证）。**v0.5 决定（Q17 已定）：不保留持久 `.ple` 资产**——每次启动/模型加载从 GGUF 源张量经 `ple` crate 临时转换到 NVMe `runtime_root/tmp/ple/<txid>/`，校验后 `PleImage::open` 只读 mmap 并立即 unlink（映射存活期间仍占约 19.07 GiB NVMe 磁盘页直到映射关闭/进程退出）；不进 weights root、不进 manifest digest/pin/GC/备份；回滚/重启需重新转换（不秒切）。运行时 `mmap` 只按需触页，不复制整表进 RAM/GPU；页缓存工作集计入 host 预算。启动转换读 10.729 GiB + 写 ≈19.07 GiB 的时间、峰值临时磁盘与 NVMe 吞吐为 P1 必测项（可能显著增加启动延迟）。

### 3.4 量化格式选择（以 Qwen4-35B-A3B P0 解析为准修订）

**结论**：首版真实模型主量化是 **Q5_K + Q4_K + Q6_K + Q8_0 + IQ4_NL 的 per-tensor 混合**（GGUF `file_type=15`，MOSTLY_Q4_K_M；Unsloth UD-Q4_K_XL）。**P1 必须支持目标文件出现的全部类型**，不能只做 Q4_K 就声称可加载。P0 逐张量字节分布（[I5]）：Q5_K **8.799 GiB**、Q4_K **6.750 GiB**、Q6_K **5.310 GiB**、Q8_0 **1.733 GiB**、IQ4_NL **0.266 GiB**（token_embd）+ **10.729 GiB**（分片2 `per_layer_token_embd` PLE）、BF16 0.066 / F32 0.087 / F16 极小。

| 格式 | 在首版中的角色 | 阶段 |
| --- | --- | --- |
| **Q5_K / Q4_K / Q6_K** | Qwen4 L0–L40 MoE 专家主体（Q5_K 8.80 / Q4_K 6.75 / Q6_K 5.31 GiB）与部分非专家；**P1 必需**（按层混合逐张量处理） | P0 解析→P1 必需 |
| **Q8_0** | attention/SSM/hyper-connection/shared expert 等 1.733 GiB；**P1 必需** | P1 必需 |
| **IQ4_NL** | `token_embd.weight` 0.266 GiB 与分片2 PLE `per_layer_token_embd.weight` 10.729 GiB（block 32 elems/18 bytes）；`.ple` v1 支持该 blocked 类型；P1 需 CPU/后端 IQ4_NL 解码/PLE lookup 路径 | P1 必需（PLE 交付边界） |
| BF16 / F32 / F16 | 小张量（indexer/PLE key/value、norm/router/bias 等 0.153 GiB）；按逐张量类型加载/计算 | P1 支持目标文件全部类型 |
| Q4_0 | 仅简化 kernel 带宽探针/可选 dense 回归；**不是 Qwen4 主轴** | P0 原型/可选回归 |
| 其他 Q5_1/Q4_1、Q2_K/Q3_K、AWQ/GPTQ/exl2、其他 IQ 系列 | 非首版目标文件类型；后续 codec/后端扩展 | 之后 |

**per-tensor 混合类型**：核心读取 GGUF 类型表生成 manifest `tensor_types` 直方图与不支持清单；后端 descriptor 声明支持位图；加载前求交，缺任何类型（含 IQ4_NL/PLE）在分配大块显存前拒绝。**P0 已输出两分片逐张量类型/角色/大小表**（[I5]），P1 仍需：实现 Q5_K/Q6_K/Q8_0/IQ4_NL 量化 kernel/ref 对拍、确认 `.ple` pack 与 IQ4_NL PLE 解码路径、确认是否有非上述类型。

**计算精度**：FP16 激活/计算 + FP32 累加（attention softmax/SSM/路由/专家累加至少 FP32）；量化反量化在寄存器/LDS 按块完成，不先写出全量 FP16 权重；不把 BF16 作为 gfx906 首版依赖。

### 3.5 Qwen4-35B-A3B（qwen4exp）执行架构（首版核心）

#### 3.5.1 参数角色与放置（P0 解析校准）

模型插件 `shallow-infra-model-qwen4-moe` 在加载期从 GGUF metadata/tensor 表识别张量角色并声明规范图（混合 SSM/注意力 + MoE + PLE + MTP）；核心/后端据此生成**放置计划**（不是“整模型加载到 GPU”）：

| 张量/状态角色 | 默认放置 | 说明 |
| --- | --- | --- |
| 非 MoE 权重（2.574 GiB：attention QKV/O、SSM 权重、router、shared expert 512 FFN、hyper-connection 系数、indexer、norm 等） | GPU HBM 常驻 | P0 实测合计 2.574 GiB；每 token/每步都用到，与 16GB 预算匹配 |
| **L0–L39 routed experts（19.922 GiB）** | Host 侧（GGUF mmap/页缓存，按需驻留）+ **GPU expert cache（VRAM，默认 11000 MiB = 10.742 GiB，对齐 P0 基线）+ PCIe staging** | 256 专家/top-8、expert FFN 512；L0–L39 绝不全部载入 HBM；混合 Q4_K/Q5_K/Q6_K 逐层；按 `(layer, expert_id)` 整专家缓存/上传（§3.5.2） |
| **L40 experts（0.516 GiB）** | GPU HBM 常驻 | MTP/nextn 层专家仅 1 层 528 MiB；MTP 草稿/验证直接读 GPU 权重 |
| SSM/递归层权重与每序列状态（30 层） | 权重 GPU 常驻；**SSM state 在 GPU HBM state pool + 嵌入式 NexusDB 逻辑 state 表** | inner_size 4096/state_size 128/groups 16/time_step_rank 32/conv_kernel 4；state 大小/布局由模型插件 P1 计算；MTP tentative 需 state checkpoint/rollback（§5.8） |
| 全注意力层（10 层 L3,7,…,39）+ L40 注意力 | 权重 GPU 常驻；**paged KV 在 GPU HBM 活跃池 + 嵌入式 NexusDB 逻辑 KV 页表/prefix** | 16 Q heads / 2 KV heads（GQA），head_dim 256；block_tokens=16；8192 上下文未压缩 KV 上界约 176 MiB（11 层含 L40；compress_ratio=4 若生效则更小） |
| **PLE：`per_layer_token_embd.weight [128,160003584]` IQ4_NL（分片2 10.729 GiB）** | **Host：每次启动从 GGUF 临时转换为 `.ple` v1 图像（`runtime_root/tmp/ple/<txid>/`，校验后 `ple` crate 只读 mmap 并立即 unlink）+ CPU lookup**（懒加载，不常驻 RAM/GPU；不保留长期资产） | P0 确认 PLE 语义：`embedding_length_per_layer_input=128`、`ngram_size=3`、`heads_per_ngram=8`、`ple.layers=[1]`、16 heads、head_offsets 0..~150M；`.ple` v1 原生支持 IQ4_NL(32/18) blocked；lookup 输出（行块字节/小向量）按模型插件语义解码后入图；不另造 loader（§4.8） |
| engram/ngram 表（旧假设） | 无独立表：P0 解析确认分片2 仅 `per_layer_token_embd.weight` 一个张量 | 不再保留“engram/ngram 表 10.73 GiB 在分片2”的旧说法；若模型插件图还需其他 ngram 张量，以实际 tensor 表为准（P1 校验） |
| MTP 草稿/验证（L40） | GPU（L40 专家 + 非 MoE 中的 MTP 小权重） | `--spec-type draft-mtp --spec-draft-n-max 3`（最多 3 draft）；L40 为 nextn 层；MTP 子图由模型插件声明；KV/SSM tentative commit/rollback（§5.8） |
| `mmproj-BF16.gguf`（视觉投影） | 不加载 | vision=false；首版纯文本，多模态后置 |
| KV / SSM state（缓存） | **嵌入式 NexusDB 逻辑页/状态表 + GPU HBM 池（KV 池 + state 池）** | KV 只是状态缓存的一部分；SSM/hyper-connection 状态另计；NexusDB 负责逻辑映射/prefix/配额/回滚/offload（§5） |

**混合层图（qwen4exp，按 P0 metadata）**：41 层中 30 个 SSM/递归层（L0..L39 中 `full_attention_interval=4` 之外）与 10 个全注意力层（L3,7,11,…,39）交替；每层均带 MoE（`ffn_*_exps.weight`，256 专家 top-8 + shared expert 512）与超连接（count=4/low_rank=256）；L40 为 MTP/nextn 全注意力层。模型插件按实际 GGUF tensor 表声明每层子图（SSM 扫描/卷积状态更新、全注意力、MoE 路由/分组专家/combine、超连接、PLE lookup、indexer 若需要），核心/后端不硬编码层号。

**MoE 拓扑（P0 定值）**：对每个 MoE 层，`x` 经 router/gate 得 logits，取 **top-8 / 256 专家**并归一化权重 `p_i`；每个被选专家 `y_i = W_down,i [ SiLU(W_gate,i x) * (W_up,i x) ]`（expert FFN 512）；shared expert 512；MoE 层输出 `y = x + y_shared(x) + Σ_{i=1..8} p_i y_i`（具体残差/超连接顺序以模型插件图为准）。推理不做 token 丢弃/capacity drop；同一 step 内多 token（含 MTP verify 的 K+1 位置）按专家分组复用 GPU cache/上传与 GEMM。

**PLE 表映射（v0.5，runtime_convert）**：`per_layer_token_embd` 只能经 NexusDB `ple` crate 从 GGUF **运行期临时转换为 `.ple` v1 图像**并只读 mmap（`PleImage::token/layer/prefetch_token(s)/warmup`；转换/映射后立即 unlink，无持久资产）；engine/模型插件不得自写 `.ple` 解析/查找循环，也不另造 loader。按 `.ple` v1 规则（layers=1、dim=128、IQ4_NL 32/18 → layer_bytes 72 B、stride align64=128 B），临时图像为 20,480,462,848 B ≈19.07 GiB（按需 mmap，不整表进 RAM）；P1 实测转换与读取（§4.8/§10.6）；不写 manifest digest/pin/GC，回滚需重转。

#### 3.5.2 专家分层缓存（GPU expert cache / host tier）、槽位池与使用-装载解耦

- **专家分层（按 P0 实测修正，[I5]）**：L0–L39 的 256 专家（**19.922 GiB**，Q4_K/Q5_K/Q6_K 混合）放在 host 侧（GGUF 只读 mmap + 页缓存；可按需驻留，不默认全 pin）；L40 专家 0.516 GiB 与非 MoE 2.574 GiB 常驻 GPU；**GPU expert cache 默认 11000 MiB（10.742 GiB，对齐现有 `--moe-cache-mib 11000` 与 P0 基线；llama-server help 实测其含义是“GPU cache for CPU experts”，不是 host cache）**，可配置并受预算检查。首版默认与 P0 同档（覆盖全部 10,240 个专家约 52.6% / 53.9% 槽位），P1/P2 可按 SSM state/workspace 实测预算下调或调优。
- **槽位池容量（[I5]/[I7]）**：默认 10.742 GiB 缓存（P0 旧服务日志 `MoE cache size = 10996.88 MiB`）≈ **5,520 槽 = 40 层 × 138 槽/层**（槽按“层 + 专家”绑定，不能跨层共享；单专家约 **1.9922 MiB**）。**默认 H=0 统一动态槽池**（每层 138 槽全部动态，不预留固定热点分区）；v2 数据集离线回放显示 H=0 明显优于 H=69 半分区（§3.5.7），H=1..33 小热点未细扫。缓存单元是 `(layer_id, expert_id)` 完整专家权重（gate/up/down，按后端 re-pack 布局；混合 Q4_K/Q5_K/Q6_K 逐 expert 记录类型），`key = (layer_id, expert_id, quant_type, layout_version)`。**缓存内容是运行时热数据，不持久化、不进 Clevis、不写入 NexusDB `store/`**；重启重建。
- **槽状态机与 IN_USE 保护（P1 必做）**：每槽维护 `FREE → LOADING → READY → IN_USE → READY → (evict) FREE`，并带引用计数/epoch/generation；**只有 `READY && !IN_USE` 的槽可被 LRU 淘汰**；`LOADING` 槽不参与淘汰/覆盖；正在计算的槽 pin 到本层（或本 step）计算结束。Qwen4 每层每 token 真正参与计算的只有 top-8 专家（8/138≈5.8%），即使 MTP3/verify 多 token 的用并集也约 24–32 个（仍远小于 138，剩 100+ 可淘汰槽）；**batch=1 decode 不会因槽容量被迫驱逐正在计算的槽**。batch 增大时并集接近/超过 138 的风险由预留 scratch/staging 槽、配额/取消预取或兜底策略处理。**离线回放只模拟逻辑 LRU，未模拟 IN_USE 锁/并发传输；运行时必须补上并实测。**
- **使用路径（Use path）与装载路径（Load path）解耦**：
  - Use path：每 step 读取**固定的 active slot map**（backend 只读本 token/step 的槽映射）→ 按 `(layer, expert_id)` 分组执行量化专家计算；**不在计算中替换 in-use 槽**。
  - Load path：独立 CPU 装载线程/传输队列 + 独立 copy stream/event；从 host tier（L0–L39 19.922 GiB GGUF mmap/页缓存）读取专家 → **pinned staging ring（首版 ≤8MiB；`ulimit -l=8MiB` 下与 shm/registered/ROCm 锁页共享同一硬上限；单专家约 1.99MiB，分块/多缓冲）** → `hipMemcpyAsync` 到 H2D staging/空闲槽或 next slot map；同一 step/层内同一专家只上传一次（多 token/MTP 候选复用）；可预留 1–2 个 scratch/staging 槽或主机 staging 缓冲。
  - **token 边界原子切换**：计算用 active slot map，预取/装载只写空闲槽或 next/staging map；到 token 边界通过 **event/timeline semaphore（或等价双缓冲 slot map）原子切换**；正在被计算图引用的槽绝不覆盖；进行中的 DMA 用 fence/generation 防覆盖，旧预取结果不得覆盖新槽；`LOADING` 槽不被淘汰。
  - **不阻塞不变量**：prefetch 只入队/写空闲槽或 staging，**主推理绝不等待预取 H2D，也不得为预取驱逐正在计算的槽**；无空闲槽/队列满/无预测/过期 epoch → 取消或丢弃该预取并记录原因（`QUOTA`/`NO_SLOT`/`COALESCED`/`STALE_EPOCH`/`NO_PREDICTION`/`QUEUE_FULL`），不进入 correctness 依赖链。
- **命中/未命中路径**：GPU cache 命中 → 直接按 slot map 读槽计算；未命中 → host tier 读取 → pinned staging → H2D → 空闲槽（或 CPU 回退路径，见 §3.5.3）。P1/P2 在预测失败/冷启动/前缀边界无前驱时仍可能走 **demand 装载**；demand miss 若不能与计算重叠会等待 H2D，这是必须在运行时计量的残余等待（`demand_miss_wait_seconds`），**不得声称已无阻塞**；只有后续可选的模糊/低精度兜底（§3.5.8，未验证、默认关闭）才可能把残余 demand miss 转为非等待路径。
- **CPU 异步预测 sidecar（v0.5；§2.12/§3.5.7）**：读取每层 router probs（256 维 f16）做 **one-token-ahead 同层预测**（token t 的 probs 预测 t+1 该层专家），默认 `threshold=0.01`、全局 `B=80` 专家/token（按层配额约 ≤2 个/层）、MRU/touch 保留（预测命中的已驻留专家零带宽 touch 到 MRU）；向 Load path 提交候选（只写空闲槽/staging/next map）；预测/调度在 CPU 侧异步、不占显存、不改变数学结果。**分支/候选预取**：对 MTP3/draft 候选分支按分支生成候选预取、公共专家优先、预算按分支切分并标记 `branch_id/epoch`；被拒分支的预取不阻塞且可在后续边界回收（§2.12）。**预热/冷启动/前缀边界**：请求首 token/前缀边界无前驱 probs → 不预测（`NO_PREDICTION`）；prefill 可在 router 出结果后按层流式上传/预热后续层；decode 冷启动首次 miss 可能付一次性 demand 等待。预热/冷启动策略与真实等待时间未实测。
- **成本模型与离线证据（不是运行时实测）**：每 token 上传字节 ≈ 预取与 demand 未命中专家权重字节（按 MTP 接受 token 分摊）；decode 上限由 **GPU expert cache 命中率 × PCIe 实际 host↔GPU 带宽 × host RAM 读带宽 × 量化 GEMV/GEMM 算力** 共同决定。v2 数据集 val cold 离线回放（H=0、B=80、thr=0.01、138 槽/层、MRU/touch）：demand miss 9.28 专家/token、命中率 97.10%、总上传 17.36 专家/token ≈34.6 MiB/token（40 tok/s 约 1.45 GB/s；8–12 GB/s PCIe 余量为既有假设，P0 未实测），权重损失代理 2.358%（无预取 13.54 miss/token、26.97 MiB/token、3.58%）。**2.358% 是权重后果代理指标，不是真实 PPL/生成质量，也不是“无质量损失”证明**；详细表/缺陷见 §3.5.7。必须记录 `gpu_expert_cache_hit_ratio`、`expert_upload_bytes_per_token`、`pcie_h2d_seconds`、`host_read_seconds`、`nvme_wait_seconds`、槽位/预取/fallback/等待指标（§6.4）。**旧“11GiB host cache 命中率”指标/说法废弃**。
- **CPU 专家回退（`cpu_experts`）**：L0–L39 专家在 CPU 计算（20 线程 Xeon AVX/F16C，无 AVX2/AVX-512；Q4_K/Q5_K/Q6_K 反量化+GEMV/GEMM 需 P1 实测，是未验证的重点）；GPU 只做非 MoE/注意力/SSM/L40/KV/SSM state。`hybrid`（GPU cache + CPU 计算 miss 专家）P2 评估，不作为首版默认。
- **不经过 RPC/Clevis**：host expert tier/GPU cache/上传/预测 sidecar 都在 `engine` 主组同进程 direct；不序列化、不逐 token 调 Clevis；NexusDB 只承载 KV/SSM 状态与 PLE 运行期表映射，**不把专家权重、GPU expert cache 或预测器放进 NexusDB**。

#### 3.5.3 CPU/GPU 分工与模式（明确推荐 + 回退）

| 模式 | GPU 做什么 | CPU/其他做什么 | 优点/代价 | 首版阶段 |
| --- | --- | --- | --- | --- |
| **`gpu_cache_experts`（推荐主力，对齐 P0 基线）** | 非 MoE/注意力/SSM/L40、**GPU expert cache 命中专家计算**、KV/SSM state、MTP 验证 | L0–L39 专家 host 存储（19.922 GiB mmap/页缓存）、miss 专家经 PCIe 上传、调度/PLE lookup/tokenizer/采样 | 与现有 llama-server 同档（10.742 GiB cache 命中约 52.6%）；代价是未命中需 PCIe/host 读；需 P1 实测缓存命中/带宽 | P1 可运行；P2 流水/淘汰优化 |
| **`cpu_experts`（回退/对照）** | 非 MoE/注意力/SSM/L40、KV/SSM state、MTP 验证 | **L0–L39 路由专家 GEMM/GEMV 在 CPU**（20 线程 AVX/F16C；Q4_K/Q5_K/Q6_K 反量化），权重从 host mmap/cache 直读 | 无 GPU expert cache/PCIe 上传；但老 Xeon 计算/内存带宽有限，需 P1 基准验证 | P1 并行验证 |
| `hybrid`（GPU 热专家 cache + miss 专家 CPU 计算） | 热专家常驻/命中走 GPU + 其他 | 策略/预取/CPU 计算 miss | 理论最优但调度复杂；首版不做默认 | P2 评估 |

**推荐**：实现上同时保留 `gpu_cache_experts` 与 `cpu_experts`，`moe.execution = auto | gpu_cache_experts | cpu_experts`；**`auto` 默认走 `gpu_cache_experts`（GPU expert cache 初始 11000 MiB 对齐基线；按 SSM state/workspace 实测预算调整）**；P1/P2 必须用同一 Qwen4 模型/配置对比两者及现有 llama-server Vulkan（GPU cache 10.742 GiB + CPU 专家），以实测决定默认与下一步优化；不把未测路径写成必胜。

- **CPU 线程**：`cpu_experts`/CPU lookup 用独立线程池（默认不超过可用 20 线程，为 Clevis/UI 留余量；P1 从 16–20 范围实测）；`gpu_cache_experts` 下 CPU 主要用于调度/上传/分词/采样/PLE lookup，线程池规模小。
- **隐藏态传输**：`cpu_experts` 每 MoE 层需 hidden D2H→CPU→H2D；pinned 小环形缓冲 + 事件（FP16 小张量）；不与专家上传混淆。
- **PLE lookup**：`per_layer_token_embd`（`ngram_size=3`、`heads_per_ngram=8`、16 heads、head_offsets）由模型插件/CPU 按 P0 语义做 ngram→row id 映射，经 `ple` crate `PleImage::token/layer` 取 IQ4_NL block 行（不解码整表），按模型插件定义解码/组合后只把小结果（hidden/向量）经 pinned H2D 入 GPU 图；不整表进 GPU。
- **分离回退**：GPU 显存不足时不能“默默把 dense/attention 也丢 CPU”；模式/放置必须显式配置并在加载前给出预算与预计性能档。

#### 3.5.4 MTP3 投机解码（草稿—验证—提交/回滚；含 SSM 状态）

现有配置 `--spec-type draft-mtp --spec-draft-n-max 3` 表示最多 3 个 MTP 草稿 token；P0 确认 **L40 是 MTP/nextn 层（全注意力 + 专家）**，首版原生支持（不是事后外挂）：

1. **模型图**：`shallow-infra-model-qwen4-moe` 在 IR 中声明 L40 MTP 草稿子图（1..K 步，K≤3 可配）与目标模型验证图；P0 已解析 tensor 表，P1 仍需对照 GGUF/模型实现确认 L40 张量角色/MTP 头数量。
2. **Decode 流程**：提交前缀 → MTP 草稿头从最后已接受位置自回归生成最多 K 个 draft token → 目标模型把“最后一个 committed token + K 个 draft token”组成一次 **verify forward**（K+1 个 token 的因果块 attention：draft token 只能看 committed 前缀与之前的 draft）→ 从目标 logits 得到接受判断/采样 → 接受最长一致前缀（greedy=argmax 对齐；非 greedy speculative sampling 仅在草稿分布可用且验证正确时启用，否则自动关闭 MTP）→ 发出已接受 token 与 bonus token → 提交 KV/SSM state。
3. **KV/状态接口（必须，NexusDB 版）**：`reserve_tentative(seq, k)` 在嵌入式 NexusDB（savepoint/原子预留 + 页/块 lease；§5.8）为 verify 的 K+1 个位置预留 tentative KV 块（仅全注意力层）与 HBM 槽，并**为 30 个 SSM 层创建 state checkpoint/COW state 槽**（SSM 递归状态不可按 token 截断，必须保存 verify 前的 committed state 供回滚）；`commit_prefix(seq, accepted_len)` 用一次 NexusDB 原子批写把 accepted+bonus 之前的位置转为正式 KV/state 并插入满块 prefix 索引；`rollback(seq, new_len)` 回到 savepoint/丢弃未接受位置，释放/作废 tentative KV 块与 HBM lease，并**恢复 SSM state checkpoint**；**tentative 块/状态绝不在提交前进入 prefix cache，被拒位置不得残留哈希/页引用**；共享前缀满块不可被 tentative 写入破坏（尾块 COW/独立 tentative 区）。HBM 写入由 GPU kernel 完成，NexusDB 只做逻辑元数据/事务；**commit/rollback 不得逐 token fsync 或走 `Table::get/set` Vec 热路径**。首版 K≤3、单请求/小 batch 下实现；连续批中 MTP 与普通 decode 可共存同一 step（各自 token 预算/块表/state 与 NexusDB 事务）。
4. **输出语义**：草稿 token 在被验证接受前不得发给客户端/计入 usage；流式输出按接受顺序发出；取消/失败丢弃全部 tentative KV/state；greedy 输出必须与无 MTP 的同一模型逐 token 一致（正确性门槛）。
5. **指标**：`mtp_draft_tokens`、`mtp_accept_tokens`、`mtp_accept_rate`、`mtp_verify_calls`、`mtp_rollback_blocks`、`mtp_ssm_restores_total`、`mtp_extra_compute_ratio`；MoE 下 verify batch 会扩大每层专家并集/上传量，需同时看 `expert_upload_bytes/accepted_token`。
6. **阶段**：**P1 必须实现 MTP 所需 IR/模型接口 + tentative KV/SSM checkpoint 提交/回滚 + greedy verify 正确性（K=0..3 可配，可先默认关）**；**P2 默认启用 MTP3 并作为相对现有 llama-server（MTP3）性能验收的一部分**。非 greedy speculative 验证按实际草稿分布能力决定，不能保证时明确禁用并文档化。

#### 3.5.5 Qwen4 tokenizer / chat template / 特殊 token

- P0 确认 GGUF metadata：`tokenizer.ggml.model=gpt2`，248,320 tokens / 247,587 merges；GGUF 内含 Qwen4 **Jinja chat template**（现有 llama-server `--jinja`；`/props` 已确认存在）。核心加载 tokenizer（GGUF tokens/merges/special tokens 或配套 tokenizer.json），模型插件声明 Qwen4 模板/角色/默认系统提示/生成提示/停止 token；模板原文与 hash 进 manifest（`chat_template_sha256`）。
- 模板渲染器采用受限 Jinja 子集（变量/条件/循环/过滤器/`raise_exception` 等常用能力；**不执行任意 Python/系统调用**）；支持 `messages` 角色/多轮/生成提示拼接；与 llama.cpp `--jinja` 对同一 messages 的 prompt token 序列一致（golden tests）；不支持的工具调用/特殊模式报错或明确降级。
- 停止 token（EOS/`<|im_end|>` 等按 GGUF 元数据/模型插件声明）、流式 detokenizer（处理 byte-fallback/多字节 UTF-8 不完整序列）；`add_generation_prompt` 等语义测试覆盖。
- 首版不启用 `mmproj-BF16.gguf`（vision=false）；多模态后续另立。

#### 3.5.6 Qwen4 对调度/KV/SSM/参数的连带要求（要点）

- 调度器按“token 槽”组 batch；prefill 长 prompt 可把路由专家分组数推高（每专家 token 数变多，上传摊销更好）；decode/MTP verify 的 token 数少但每层专家并集多（256 专家 top-8），上传/缓存压力更大；`max_tokens_per_step` 与专家上传量联动做准入/预算。
- **KV 只覆盖 10 个全注意力层（L3,7,…,39）+ L40**（2 KV heads × 256 dim，F16，block_tokens=16）：8192 上下文未压缩上界约 **176 MiB**（compress_ratio=4 若生效则更小）；MTP tentative 槽额外计入 HBM；**SSM 层（30 个）每序列 recurrent/conv state、hyper-connection/indexer 状态另计**（大小由模型插件 P1 按 metadata 计算），放进独立 HBM state pool，并由嵌入式 NexusDB 逻辑 state 表/页 + savepoint/rollback 管理（§5）。
- 逻辑状态缓存（KV 块/SSM state 页/prefix/配额/回滚）归嵌入式 NexusDB；**attention/SSM 活跃数据在 GPU HBM**（backend HBM pools）；首版不启用 KV 量化。
- 参数管理按**放置计划**：GPU 常驻非 MoE 2.574 + L40 专家 0.516；host tier L0–L39 专家 19.922；GPU expert cache 10.742（可调）；PLE 运行期临时 `.ple` 表 host mmap；MTP 子图；mmproj 忽略；manifest/校验/锁/GC/回滚覆盖两分片、PLE 转换规格与全部持久文件（**不含临时 `.ple` 资产**）；manifest 的 `ple_runtime` 只记来源张量/转换规格（table/role/layers/rows/dim/quant/stride/expected_bytes/convert_via/temp_dir），**不记持久 `.ple` digest/pin/generation**；GPU expert cache/host tier/预测器不属于 manifest 持久资产/不持久化。
- **PLE 表**：`per_layer_token_embd.weight [128,160003584]`（IQ4_NL、ple.layers=[1]、dim=128）**每次启动从 GGUF 临时转换**为 `.ple` v1 图像（20,480,462,848 B ≈19.07 GiB；`runtime_root/tmp/ple/<txid>/`，校验后只读 mmap 并立即 unlink；验证见 §4.8）；运行时 `ple` crate 只读 mmap + `layer/token/prefetch`；运行期 mapping epoch = model_slot generation + manifest_digest + conversion_txid + mapping_id，**无持久 manifest generation pin**；回滚/重启重转；mmap/预取工作集计入 host 预算；不另造 loader。
- **专家预测/模糊架构**：默认 H=0 统一动态槽池（138 槽/层）+ CPU 预测 sidecar（21.04M 参数、int8 ≈21MB、不占显存）+ one-token-ahead 预取 + 分支/候选预取；GPU expert cache/host tier/预测器不进 NexusDB；P1/P2 先做无质量损失的计算/装载解耦+预测预取，模糊/低精度兜底仅作为后置可选评估（§3.5.7/§3.5.8；**[I8] 真实 PPL 实测：rawsub 优先于 skip+renorm，默认仍关**）。
- **长上下文 KV（400K，候选）**：默认 8K/F16 KV（≈176 MiB）不变；400K 下主 KV ≈8.39 GiB 放 host RAM、indexer key cache（粗估 F16 ≈4.2 GiB）常驻 HBM 并优先评估 INT8/FP8、16-token 块页对齐、共享 LRU 热池与异步预取窗口见 §5.9（v0.6 新增；不改现有权重、不做 SSD 级、默认关）。
- **MTP 与 SSM**：verify 前必须对 SSM state 做 checkpoint（HBM 独立 state 槽/COW + NexusDB savepoint），被拒草稿回滚时恢复；这是与纯 attention 模型 MTP 的关键差异（P1 正确性必测）。


#### 3.5.7 专家预取预测器（CPU 异步 sidecar，one-token-ahead；[I7] 离线评估）

**定位**：可选 CPU sidecar（§2.12）——输入 token t 在层 L 的 256 维 router probs，预测 token t+1 在同一层 L 的专家分数；运行时按预算取 top 候选做预取/保留（MRU/touch），**不改变真实 router top-8/数学结果**。主选逐层 MLP，紧凑候选 shared_film；**下列数字全部来自离线评估/权重损失代指标，不是 MI50 真机 PPL/生成质量/tok/s**。

**数据与同源校验（[I7]）**：

- 模型/权重与本地生产相同：Qwen4-35B-A3B-UD-Q4_K_XL 两分片（分片1 sha256 `df7f699d...`，24,719,106,144 B；分片2 sha256 `419b9385...`，11,520,258,240 B）；`qwen4exp` 40 主层×256 专家/top-8。
- 采集：1000 prompts（train 800 / val 100 / test 100，按 prompt 隔离，manifest 记录）；`router` 模式采集 + 离线重建 probs（重建与 llama.cpp 实测 probs maxdiff 3.05e-5、top-8 320/320 一致）；共 **242,245 decode steps**（train 193,582 / val 24,494 / test 24,169；训练样本对 192,783 / 验证对 24,394 / 测试对 24,069）；采样 temp=0.8 / top-p=0.9 / top-k=40，-c 2048 -n 256，bad_steps=0。**test split 尚未用于选型/未评估**。
- 旧 4-prompt 验证集（1,020 pairs）的早期结果（recall@8/16/32/50 0.4254/0.5871/0.7400/0.8231；split69 略优于 unified）与 v2 结论不同，本文以 v2（100 val prompts / 24,394 pairs）为准，并保留旧结果仅作对照。

**模型与选型（[I7]，v2 val 24,394 pairs）**：

| 候选 | 参数量 | checkpoint / 体积 | val WR@8 / 16 / 32 / 69 | 说明 |
| --- | --- | --- | --- | --- |
| **逐层 MLP p512（默认主力）** | 21,043,200（≈21.04M） | `results/ckpts/ds_v2_p512_e30.pt`，84,279,593 B（80.4MiB）fp32，sha256 `6145077291fcc1e76d47346ef6f1922a362c8eeae31436b60c6c7dc10a69a3e3` | **0.5904 / 0.7524 / 0.8681 / 0.9452** | 256→512→512→256，40 层各自独立；int8 约 21MB（v2 int8 未重验；旧 p512 int8 在旧 val 上基本无损 0.4253/0.5872/0.7399/0.8229）；val recall@8/16/32/50 = 0.5371/0.7164/0.8475/0.9057；persistence WR@69=0.7843 |
| 紧凑备选 shared_film h2048 + weighted-CE | 5,411,584（≈5.41M） | `results/ckpts/p2_shared_film_p2048_wce1.pt`，21,661,591 B（20.7MiB）fp32，sha256 `cb07062520f1c9a3bc17ece68c32f78e24bf640610f3f6a5328746202df8012a` | 0.5814 / 0.7427 / 0.8610 / 0.9435 | 等 upload 下权重损失约差 **0.075pp**；参数量约 1/4 但 40 层共享使 CPU MACs 约 10×（默认不选，除非必须省内存） |
| 逐层 p512 + weighted-CE / + pp（前 token probs） | 21.04M / 26.31M | — | WR@69 0.9485 / 0.9497 | 等 upload 下缓存权重损失几乎不变（约 ±0.01pp），pp 多一路输入/体积；不作为默认 |
| shared_concat / shared_film h512 | 0.54M / 0.57M | — | concat 退化至 WR@69≈0.32（失败）；film h512 0.9234 | 淘汰，不推荐 |

- 训练/推理开销：逐层 30 epoch 在云端 W7900D 耗时 451.7s（旧数据 11–41s）；输入只需每层 256 维 probs f16（512 B/层，40 层约 20 KiB/token）；MACs 每层约 0.52M、40 层约 21M MACs/token；**CPU 侧实际延迟未在目标 Xeon E5-2670 v2（无 AVX2）实测**，P1 必测；预测器权重进主机内存（int8 ≈21MB），不占显存、不 mlock。

**缓存回放（v2 val cold；24,494 tokens × 40 层 = 979,760 事件；138 槽/层；MRU/touch；thr=0.01；除注明外 H=0）**：

| 方案 | demand miss/token | 命中率 | 总上传 专家/token (MiB/token) | 权重损失均值 | p95 | 丢权>20% 层-token |
| --- | --- | --- | --- | --- | --- | --- |
| 无预取 no_prefetch | 13.54 | 95.77% | 13.54（26.97） | 3.579% | 19.25% | 4.64% |
| unified_pred40（H=0，B=40） | 9.89 | 96.91% | 16.56（32.99） | 2.534% | 12.75% | 2.89% |
| **unified_pred80（H=0，B=80，默认）** | **9.28** | **97.10%** | **17.36（34.58）** | **2.358%** | 12.25% | 2.53% |
| split69_pred80（H=69 热+69 预测） | 11.03 | 96.55% | 19.68（39.21） | 2.791% | 14.25% | 3.20% |
| split69_pred160（H=69） | 10.77 | 96.64% | 20.45（40.73） | 2.716% | 13.75% | 3.02% |
| split34_pred80（H=34） | 9.89 | 96.91% | 18.20（36.27） | 2.507% | 12.75% | 2.75% |
| split103_pred80（H=103） | 13.68 | 95.72% | 23.79（47.40） | 3.458% | 18.75% | 4.47% |
| static_hot138（纯静态热点） | 51.33 | 83.96% | 51.33（102.26） | 14.613% | 54.75% | 27.86% |
| oracle_split69_b80（诊断上界，非可用模型） | 1.17 | 99.63% | 14.58（29.05） | 0.271% | 0.25% | 0.38% |

- **结论（仅离线代理指标）**：v2 数据上 **H=0 统一动态池 + B=80 + threshold=0.01 最优**（权重损失 2.358%，较无预取降低约 34%；预取上传 8.08 + demand 9.28 = 17.36 专家/token ≈34.6 MiB/token，40 tok/s 约 1.45 GB/s；B=80 全局上限约 80×1.9922≈159 MiB/token）；H=69 半分区在旧 4-prompt val 曾略优，但在 v2 上明显更差（2.79% vs 2.36%，上传 39.2 vs 34.6 MiB/token），固定热点槽挤压动态容量；hot_w 与 hot_f 几乎相同（2.791% vs 2.796%）；H=69 热权重覆盖 val 约 62.0%、H=138 覆盖约 85.4% 但仍丢权 14.6%（必须动态刷新）。**oracle 0.27% 说明预测器精度是主要瓶颈而非分区方式**。
- **阈值/预算折中**：默认 thr=0.01、B=80；调低阈值换更低损失但上传上升（per-layer weighted 变体中 thr=0.0075 权重损失约 2.02%、上传约 48 MiB/token；thr=0.005 约 1.83%、约 80 MiB/token），调高阈值降至约 29–31 MiB/token 而损失升至 2.6–2.9%（p2 阈值扫描；不同模型/损失略有差异）；B=160 收益递减且上传增加。
- **置换/槽位统计（原会话基于 v2_split_cache 口径的逻辑模拟，未模拟 in-use 并发）**：平均置换 **17.13 槽/token**（预取触发 7.97 + demand 触发 9.16）；每层每 token 平均置换 0.428 槽（占 138 槽约 0.31%/token）；槽平均寿命约 **322 tokens**（40 tok/s 约 8s）；占满后平均占用 137.74/138 槽；预取尝试约 98.6% 命中/刷新已驻留专家，真正新增插入仅 1.4%。**这些是理想无冲突数字；运行时 IN_USE 保护、token 边界切换与并发 DMA 必须另行实现/验证。**
- **运行期落地**：见 §2.12/§3.5.2——N=1 逐层流式（理论提前量约 25ms/token）或 N=10 分块提交（约 18.8–25ms、4 次/token，DESIGN 折中建议）；不推荐 N=40（最早层提前量 0）。**分支/候选预取与 MTP3/draft 交互**：对草稿候选/验证分支生成候选集，公共专家优先、全局 B 切分、按 `branch_id/epoch` 标记；被拒分支可在边界回收，不阻塞 correctness。**预热/冷启动/前缀边界**：首 token/前缀边界无前驱 → 不预测；冷 demand miss 可能等待，按指标计量。**预测失败**：低于阈值/无候选/无空闲槽 → 取消预取或走 demand/fallback，不阻塞、不报错、不改变模型输出。
- **未验证边界（必须实测）**：真实 PPL/生成质量/tok/s；predictor CPU 延迟（目标机 Xeon）；router probs 异步回传开销；真实 hit/miss/置换与 slot 并发/IN_USE/双缓冲；MTP3 分支预取收益/带宽；int8 对 v2 checkpoint 的损失；test split 未评估。**离线代理权重损失不等同于质量无损。**

#### 3.5.8 模糊专家架构（无阻塞目标与模糊兜底；先解耦，后兜底）

**定义（v0.5，用户提出的“模糊专家架构”）**：围绕“专家命中/预测不确定时也不让主推理等待”的目标，把运行时分成三层能力——**① 使用-装载解耦（无质量损失）→ ② 预测预取/缓存保留（无质量损失）→ ③ 残余 miss 的模糊/低精度兜底（有质量代价）**。**P1/P2 只做 ①②（保持精确 top-8 数学），③ 作为后置可选评估，默认关闭**；不得把 ③ 的质量代价隐藏或以代理指标宣称无损。

1. **层 ①：消除阻塞的结构性来源（无质量损失；P1/P2 主线）**：
   - 去掉每层 GPU→CPU 的 router probs 同步（改为异步小缓冲/事件或 copy stream 回传，见 §2.12）；MoE 计算在 GPU 侧使用固定 slot map，由独立异步 Load path 预取/上传（§3.5.2）；当前在用 top-8（MTP3 并集 24–32）pin 住，**只淘汰 READY 且非 IN_USE 槽**；token 边界双缓冲 slot map + event/timeline semaphore 原子切换；旧 DMA 用 fence/generation 防覆盖；无空闲槽/无预测则取消预取或走 demand/fallback，**绝不让主推理等待预取 H2D 或驱逐正在计算的槽**。
   - 当前 `batch=1` 下 8/138 槽被 pin，容量上不会出现“必须置换正在计算的专家”；真正残余风险是**冷启动/前缀边界无前驱**、预测器未命中导致的 demand 装载等待、以及 batch>1/MTP 候选扩大在用并集。这些等待在 P1/P2 中必须**显式计量**（`demand_miss_wait_seconds`、`prefetch_disabled` 等），而不是宣称“已无阻塞”。
2. **层 ②：预测预取与预测引导保留（无质量损失；P1 接口/P2 集成）**：CPU 侧异步 one-token-ahead 预测器（§3.5.7）按 `threshold=0.01`、全局 `B=80`、H=0 统一槽池、MRU/touch 预取/保留；支持分支/候选预取与 MTP3/draft 交互；预测只影响装载时机与缓存优先级。离线 v2 val cold 代理权重损失 3.58%→2.358%，demand miss 13.54→9.28/token（**代理指标，非 PPL；端到端 tok/s 收益未验证**）。
3. **层 ③：模糊/低精度兜底（有质量代价；P3+ 可选评估，默认关）**：
   - **真实 PPL 实测（v0.6 新增，[I8]，2026-12-26；先看这个）**：在 MI50 上用真实 Qwen4-35B-A3B-UD-Q4_K_XL + llama.cpp 实验补丁（`llama-graph.cpp` 的 `build_moe_ffn`，仅主栈 0–39 层，排除 L40 MTP）做同掩码配对 PPL/KL 评测：46 个 512-token chunk（中文散文+数学题解+英文文档+代码，共 23,552 token，11,730 个 next-token 位置），生产同配置（`-ngl 99 --n-cpu-moe 40 --moe-cache-mib 11000 -fa on -ctk/-ctv f16 -ot per_layer_token_embd=CPU`），`RATE=0` 与 baseline 完全一致（KL=0、top-1 一致 100%）。baseline PPL 3.4682（KL 模式内 base 3.4596）：

     | 每槽 miss 率（≈miss 专家/token） | 方案 | PPL 比 base | KL(base‖Q) | top-1 一致 |
     | --- | --- | --- | --- | --- |
     | 3%（9.7，≈离线 v2 cold 9.28/token） | skip+renorm | +5.27% ±0.85% | 0.1945 | 88.39% |
     | 3% | rawsub | **+2.61% ±0.80%** | 0.1829 | 88.65% |
     | 7.5%（24.1，≈生产旧测 23–24/token） | skip+renorm | +10.54% ±1.16% | 0.3332 | 84.27% |
     | 7.5% | rawsub | **+7.28% ±1.10%** | 0.3170 | 84.85% |
     | 20% 压力档（64.3） | skip+renorm | +38.34% ±2.14% | 0.6823 | 76.17% |
     | 20% | rawsub | **+24.26% ±1.79%** | 0.5914 | 78.59% |

     同掩码 per-chunk 配对 skip−rawsub：Δln 比 +0.0256±0.0063（t=4.1）、+0.0299±0.0082（t=3.6）、+0.1073±0.0147（t=7.3）；KL 差 +0.012/+0.016/+0.091（t=3.4/2.4/8.3）。**rawsub 对 PPL 的破坏约为 skip+renorm 的 50%（3%）、69%（7.5%）、63%（20%）；方向与旧离线“独立等方差代理”相反（旧代理结论作废）。** 局限：miss 为均匀随机模拟（非真实 GPU cache/LRU/预测器轨迹，只按离线漏检率校准量级）；rawsub 是乐观上界（不检查 rank9+ 是否真驻留 GPU；离线 rank9 已缓存 84.6%）；同 chunk 位置掩码固定、46 chunk 复用同一位置模式，标准误可能低估方差；单 seed；PPL/KL 为分布偏移而非任务准确率；perplexity ctx 512（生产 8192）、L40 未加掩码；未评估性能/工程开销。greedy 生成抽测（4 prompt、384 token、含 MTP3）未见明显错答，但各变体很早分叉、仅作定性参考。
   - **skip+renorm（跳过未命中专家并重归一化存活权重；[I8] 中作为次选对照）**：实现 = 被 miss 的 top-8 专家权重置 0、存活权重重归一化；8 个全 miss 时该层 MoE 分支输出 0（只留 residual+shared）。旧轨迹权重代理（11905 steps/4 held-out prompts，DESIGN §13）：动态 LRU138 全轨迹 miss 0.320/layer-token，丢权均值 3.34%（p95 18.1%，丢权>20% 的层-token 4.19%，8 个全丢 0.012%）；验证集 miss 0.372，丢权均值 3.91%（p95 20.6%，>20% 5.28%，全丢 0.11%）；**若缓存填满后停止刷新（静态冻结）丢权均值升到 33.84%，不可接受**；不重归一化会让 40 层 routed 幅度累计缩小（约 0.26×/验证 0.20×）；本地生产口径旧会话实测 miss 率约 7.4%（≈23–24 专家/token、45–48 MiB/token）。**旧数字是权重占比代理；[I8] 真实 PPL 显示其损伤约为 rawsub 的 1.4–2 倍（见上表）。**
   - **动态填充 rawsub（用未入选专家中 rank9+ 依次替补未命中专家；v0.6 改为第一候选）**：实现（[I8] 实验补丁）= 把被 miss 的 top-8 概率置 `p−1e9` 后重新 `ggml_argsort_top_k(8)`，空槽由未入选专家中排名最高者（rank9、10…互不重复）补上，权重用原始 router 概率并归一化。旧轨迹回放（DESIGN §14）：替代几乎总能填满（99.96%；rank9 本身已缓存 84.6%），替代者相对权重均值 8.23%（约为被丢专家权重的 83%）；旧独立等方差误差代理（skip+renorm 0.159 vs rawsub 0.192）曾称 rawsub 比 skip 差 21–26%，**已被 [I8] 真实 PPL 推翻，作废**。**局限**：[I8] 的 rawsub 是乐观上界（不检查替补是否真驻留 GPU；真实系统偶尔只能取更低 rank 或退回 skip）；slotsub 未测；不减少同步/上传需求，仍必须预测器/异步加载刷新缓存；需额外 top-16 排序/替补驻留检查等工程成本（未测）。**v0.6 起：若进入 P3+ 可选评估，rawsub 优先于 skip+renorm。**
   - **显存内低精度常驻副本（候选兜底）**：原会话（94d4e372）分析：用户设想的“命中约 50% 原精度 + 其余用显存低精度副本”受 16GB 显存约束——**50% Q4 + 50% IQ2_XXS/Q2_K 估算需 14.5–15.8 GiB > 11.9 GiB 专家预算，不可行**；可行估算为约 5.5–6 GiB Q4 热缓存（覆盖约 82% 命中流量）+ 其余约 70% 专家 IQ2_XXS 常驻（约 6 GiB）≈12 GiB（**纯估算，未实际量化/未验证质量**）；全量 IQ2 约 8.6–9.2 GiB、Q2_K 约 11.2 GiB；若坚持 50/50 且热层 Q4，需把热层也重量化（双重质量损失）。工程量：GGUF 的 `ffn_*_exps` 是整层 3D 张量且单一量化类型，需拆 hot/cold 张量 + 索引重映射 + 改 MoE gather；热点跨 prompt 漂移需在线 EMA/预填充重排/异步晋升；质量需真实 PPL/生成/边界样本验证。“50% 未命中”不是运行门槛（按字节命中 50% 容量已覆盖约 91% 流量），更合理的触发是每层“无常驻副本的专家数”/cold bank 覆盖。
   - **门控/默认策略**：③ 改变数学结果，只能通过显式配置（如 `moe.fallback=none|rawsub|skip_renorm|lowp_resident`，默认 `none`）启用，且必须在真实 Qwen4 生成/PPL/边界样本上验收后才可进入生产；**即使 [I8] 已有真实 PPL，也仍只是分布偏移评测，不是任务准确率、不是在 Shallow Infra 引擎/真实缓存轨迹上的验收**；P1/P2 的“无质量损失”退出标准不包含 ③。**所有模糊/低精度兜底均默认关；[I8] 之外的质量/性能/正确性未验证。**


### 3.6 首版 kernel 与执行家族（qwen4exp：SSM + 全注意力 + MoE + PLE + MTP）

| 家族 | 阶段 | 实现 | 关键设计（实测调优起点） |
| --- | --- | --- | --- |
| **SSM/递归层（30 层：扫描/卷积/state 更新）** | P0 原型→P1 必需 | HIP C++ + ref/CPU | inner_size 4096、state_size 128、group_count 16、time_step_rank 32、conv_kernel 4；每序列 state 读写 HBM state pool（backend 持有，NexusDB 记录逻辑 state 页/generation）；MTP verify 需 state checkpoint/rollback；对拍 FP64 |
| **全注意力（10 层 L3,7,…,39 + L40；GQA 16/2）** | P0 原型→P1/P2 | HIP C++ | head_dim 256、rope dim 64、freq_base 1e7；block_tokens=16；block table 由嵌入式 NexusDB 逻辑 KV 页表解析为 HBM slot 后每 step 经 pinned staging H2D（§5.2）；在线 softmax、split-K、LDS tiling；MTP verify 带 draft-block mask；F16 KV、8192 上下文未压缩上界约 176 MiB |
| **MoE router/top-k** | P0/P1 | HIP C++ | router 矩阵乘 + softmax + top-8/256 专家 + 归一化；输出 expert id/权重；**可选把 256 维 probs 异步写入预测器缓冲（不每层 synchronize）**；小张量低延迟 |
| **分组专家 GEMV/GEMM（Q4_K/Q5_K/Q6_K 混合）** | P0 原型（FP16）→P1 必需（量化）→P2 优化 | HIP C++ + inline asm/intrinsics | expert FFN 512；按 `(layer, expert_id)` 分组 token；L0–L39 权重经 GPU expert cache（命中）/PCIe staging（未命中），L40 常驻 GPU；Q4_K/Q5_K/Q6_K 反量化在寄存器/LDS；按层混合类型（§3.4）；小 M 用 GEMV/小 GEMM，大 M 用 grouped GEMM |
| **MoE combine / shared expert / hyper-connection / 激活融合** | P1 | HIP C++ | 按 router 权重加权合并专家输出 + shared expert 512 + residual；hyper_connection count=4/low_rank=256 由图声明；FP32 累加；避免额外 HBM 往返 |
| **CPU 专家 GEMV/GEMM（回退/对照）** | P1/P2 | C++ AVX/F16C（无 AVX2/AVX-512）+ 线程池 | Q4_K/Q5_K/Q6_K 反量化 + AVX 内核；20 线程从 host tier（mmap/页缓存）直读；按 256 专家/top-8、FFN 512 形状基准；不预设达标 |
| **GPU expert cache / 槽位池 / PCIe 异步装载** | P1 同步正确性→P2 使用-装载解耦/流水 | HIP runtime + host | 默认 GPU expert cache 10.742 GiB（≈5,520 槽=40×138，H=0 统一动态池）；槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch；仅 `READY && !IN_USE` 可 LRU 淘汰；独立 Load path：host tier→pinned ring（≤8MiB）→H2D→空闲槽/staging/next slot map；token 边界双缓冲 slot map + event/timeline semaphore 原子切换；旧 DMA via fence/generation；统计命中/字节/等待 |
| **CPU 专家预测 sidecar（one-token-ahead MLP + 配额/预取计划）** | P1 接口→P2 集成 | Rust/C++ CPU（无 GPU context、不占显存） | 逐层 256→512→512→256，40 层约 21.04M 参数/int8 ≈21MB；读每层 router probs 预测 t+1 同层；默认 threshold=0.01、B=80、H=0、MRU/touch；支持分支/候选预取与 MTP3/draft 交互；只给预取/保留建议，不阻塞 correctness（§2.12/§3.5.7） |
| **PLE 运行期转换 + lookup（ngram 索引 + IQ4_NL 行读取/解码）** | P1 | CPU 模型插件 + `ple` crate；可选 HIP | 启动时经 `ple` crate 从 GGUF 临时转 `.ple` v1 图像（`runtime_root/tmp/ple/<txid>/`，校验后只读 mmap 并立即 unlink；不保留长期资产）；`ngram_size=3`、`heads_per_ngram=8`、16 heads、head_offsets 0..~150M；经 `PleImage::token/layer/prefetch_token(s)` 读取（不另造 loader）；IQ4_NL 行按模型插件定义解码/组合；只把小结果 pinned H2D 入图 |
| **MTP 草稿/验证 / 投机 KV+SSM** | P1 接口+正确性→P2 性能 | HIP C++ + KV/state 管理 + NexusDB | L40 MTP 子图（1..K≤3）；verify batch 带 draft 因果 mask；logits/argmax/接受；tentative KV + SSM state checkpoint/commit/rollback（§5.8）；greedy 必对 |
| **Dense GEMV/GEMM（可选 dense 回归/tiny）** | P0 原型/P4 可选 | HIP C++ + dot/packed FMA | Q4_K/Q4_0/F16 小模型；非首版主轴 |
| **RMSNorm / RoPE / SwiGLU / residual / embedding** | P0/P1 | HIP C++ | 融合减少 HBM 往返；PLE 输出/输入边界在 plan 中定；embedding 表 IQ4_NL（token_embd）若需 GPU 嵌入按预算/量化路径处理 |
| **LM head / logits gather / CPU 采样** | P1 | GEMV/GEMM + CPU | vocab 248,320；仅需 logits 的行；MTP verify 需要多位置 logits（K+1 行）D2H；CPU 采样可复现 |

**与插件组的关系（§2.11）**：`shallow-infra-backend-amd`、`shallow-infra-model-qwen4-moe`、GPU expert cache/槽位池/异步装载、**CPU 预测 sidecar**、嵌入式 NexusDB 均在 `engine` 主组同进程 direct C/C++/Rust 调用（预测器不单独成组/进程）；GPU 热路径不拆 worker；`sampler` 可在显式策略下拆 aux；`observability` 冷 RPC。

### 3.7 tiling、LDS/VGPR、wave64、量化与 MoE/PCIe 优化要点

硬件约束（P0/官方规格）：60 CU；wave64；64 KiB LDS/CU；256 KiB VGPR file/CU；**L2 8 MiB**（P0 rocminfo）；HBM 实测读峰值 837.62 GB/s（理论 1024 GB/s 的 81.8%）。以下为起点，不是保证值：

1. **wave64 与归约**：所有归约/前缀/LDS 行宽按 64 lane；尽量用 wave 内 DPP/permute，减少 LDS 往返；跨 wave 才过 LDS；SSM 扫描/注意力 tile 同样按 wave64 设计。
2. **量化反量化与点积（Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL）**：多级 scale/min（Q5_K/Q4_K/Q6_K）与 Q8_0/IQ4_NL 块语义必须先对拍正确性再追性能；按块/子块在寄存器/LDS 反量化并直接 FP32 累加；**不先把完整专家展开成 FP16 写回 HBM**（会成倍放大带宽）；P0 显示 Q5_K+Q4_K+Q6_K 占 20.86 GiB 的专家主体，是带宽/解包热点；目标形状与对齐要适配 staging 槽/LDS。
3. **分组专家变长 M**：decode 每专家只有少数 token（M=1..8），用 GEMV/小 GEMM；prefill/MTP verify 后每专家 M 变大，用 grouped GEMM 按专家拼接 tile；避免为小 M 启动过大 tile；小 batch 下考虑 split-K 或按专家块切 CTA 用足 60 CU。
4. **LDS/VGPR/occupancy**：单 CTA LDS 起始 16–32 KiB，≤64 KiB/CU；GEMM 累加器（4×4/4×8/8×4 候选）需同时看 VGPR、occupancy、实测吞吐，不盲目追大 tile；带宽受限 GEMV 保持足够 wave 隐藏 HBM/PCIe 延迟；用 rocprof/反汇编验证（可用性以 P1 实测为准），不用拍脑袋数字。
5. **指令与反汇编**：P0 ISA 实测普通 HIP C++ 只生成 258 条 `v_fma_mix_f32`，0 条 `v_dot2`/`v_dot4`/`v_pk_fma_f16`；gfx906 ISA 支持 dot2/dot4，但需手写 inline asm/内建并验证（P1/P2 优化项）；**禁止 MFMA/CDNA 指令**；保存每个 kernel 的 ISA 基线。
6. **HBM/PCIe/主机带宽墙**：P0 实测 HBM read 837.62 GB/s、copy 758–759、write 605–612；朴素 FP16 GEMV 最高 415.88 GB/s、GEMM 2.955 TFLOPS（未优化）；**Q4_K/Q5_K/Q6_K 量化 GEMV/MoE、PCIe host↔GPU 带宽、host RAM 读带宽、持续热/功耗是 P1 优先基准**（§3.10.2）；实验必须分开计时 GPU 计算、PCIe 上传、NVMe/host 读、CPU 调度/D2H；不要把 1 TB/s 标称或 PCIe 理论值当实测。
7. **16GB 显存优先**：GPU 常驻非 MoE 2.574 + L40 专家 0.516 + GPU expert cache（默认 10.742 GiB，可调）+ KV/SSM state/workspace；**KV 未压缩上界约 176 MiB@8K 只是 KV，SSM state/hyper-connection/indexer/workspace 另计**；staging 槽双/多缓冲按剩余 HBM 配置，不能把缓冲区开得比 KV/state/workspace 预算还大；避免每层分配/释放大缓冲（预分配/复用）。
8. **主机侧（L0–L39 专家 19.922 GiB）**：GPU expert cache 命中路径避免拷贝；未命中从 host tier（mmap/页缓存/匿名缓存）读取后经 pinned ring（≤8MiB；`ulimit -l=8MiB`）H2D；**不要把 20 GiB 专家或 19 GiB `.ple` 整表 pin**；host 页缓存与 60GiB 内存压力需与 Clevis/UI 一起记账；NVMe 冷 miss 避免同步阻塞（传输线程异步填充/预取）；host RAM 读带宽未测（P1 基准）。
9. **PLE 取数**：PLE 表 lookup 走 `ple` crate（`PleImage::layer/token/prefetch_token(s)/warmup`；只读 mmap，不逐 token syscall）；模型插件在层/请求边界预取；**按 v1 规则 `.ple` 约 19.07 GiB（含 stride padding），只按需触页，不整表 mlock**；IQ4_NL 行解码按模型插件；页缓存工作集与 host expert tier/NexusDB 页缓存竞争，需计入 host 预算。
10. **SSM 状态**：30 层每序列 state 更新在 HBM state pool 完成，kernel 输出新 hidden/state；不逐 token 经 host/NexusDB；MTP verify 前在 HBM/state pool 做 checkpoint（COW/备用槽），回滚恢复，避免重算整段上下文。
11. **预测 sidecar 与 no-blocking 预算**：逐层 MLP 约 21M MACs/token（int8 ≈21MB 主机内存，不占显存、不 mlock），路由 probs 每层 512B f16、40 层约 20 KiB/token（小缓冲/事件异步回传，不每层 synchronize）；默认预取上传约 34.6 MiB/token（17.36 专家/token），B=80 全局上限约 159 MiB/token；这些带宽/延迟必须在真实 PCIe/host RAM/CPU 上 P1/P2 实测；**profiling 要分开 GPU 计算、PCIe H2D、host 读、预测器 CPU、等待时间**。
12. **模糊/低精度兜底的边界**：属于有质量代价的第三层（§3.5.8），默认关闭；**2026-12-26 真实 PPL 实测 [I8]：若评估，rawsub（rank9+ 替补）优先于 skip+renorm（破坏约 50–69%；仍为均匀 miss 模拟与乐观上界）**，再评估低精度常驻副本（GGUF 按层 3D 专家张量需拆分/索引重排/hot-cold 管理，热点漂移需在线 EMA/晋升；50/50 Q4+IQ2 在 11.9GiB 预算不可行，估算可行方案未量化验证）；所有质量结论必须来自真实 PPL/生成/边界样本，PPL 也只是分布偏移而非任务准确率。

### 3.8 HBM / Host 内存 / Staging / NVMe 预算与分配策略（P0 校准版）

**GPU VRAM（15.984 GiB 总；空闲桌面占 0.491 GiB → 停旧 llama-server 后可用 15.493 GiB）**：

```text
weights_gpu_nonexpert（非 MoE 2.574 GiB：attention/SSM/router/shared expert/hyper-connection/indexer/norm）
+ l40_experts（0.516 GiB，MTP 层专家 GPU 常驻）
+ gpu_expert_cache（默认 10.742 GiB / 11000 MiB，对齐 P0 基线；≈5,520 槽 = 40×138；H=0 统一动态槽池；
                   可配置，按预算调整；可预留 1–2 scratch/staging 槽或主机 staging）
+ kv_ssm_hbm_pool（KV：10 全注意力层 + L40，F16，8K，未压缩上界约 176 MiB + MTP tentative；
                 SSM state/conv + hyper-connection/indexer 状态：30 层每序列，P1 按模型插件计算）
+ workspaces（prefill/MTP verify 最大 step；旧服务 0.431 GiB 余量含 KV/工作区，新引擎需细分）
+ reserve（驱动/碎片/安全余量）
<= 15.493 GiB（15.984 − 0.491 桌面；旧 llama-server 运行时 fdinfo 14.263 GiB / sysfs 14.783 GiB）
```

**Host RAM（60GiB，与 Clevis/UI/OS 同机共享；运行旧服务时 available 约 35GiB，停服后复测）**：

```text
host_expert_tier（L0–L39 专家 19.922 GiB：GGUF mmap/页缓存/按需驻留；不是“11GiB host cache”）
+ PLE 运行期临时 .ple 只读 mmap/页缓存工作集（per_layer_token_embd 原始 10.729 GiB IQ4_NL；
  每次启动转换 ≈19.07 GiB 临时文件在 NVMe；mmap 后 unlink 仍占 NVMe 页到映射关闭；懒加载，不整表常驻/mlock）
+ CPU 预测 sidecar（int8 ≈21MB 权重 + 40 层×256 f16 双缓冲 ≈40KB；不占显存、不 mlock）
+ pinned staging + shm ring/tensor + registered 锁页总量 <= 8MiB（ulimit -l=8192 kB 硬上限；含 ROCm 锁页余量；
  预测器 probs 小环/异步缓冲若使用 pinned 也计入此总额）
+ 嵌入式 NexusDB 元数据/页缓存/WAL 缓冲/KV 页缓存（有界；P1 默认非持久/可丢弃，§10）
+ Clevis + Shallow Infra + UI + OS 页缓存预留 + 安全余量
<= 60 GiB（运行旧服务时 available ≈35 GiB；停服后复测）
```

**NVMe（P0 复核剩 216 GiB）**：现有模型目录 34.59 GiB（两分片权重 33.740 GiB + mmproj 0.84 GiB；只读源）；`~/shallow-infra-p0` 前缀约 1.7 GiB；**PLE 运行期临时 `.ple` 图像（每次启动从 GGUF 转换，按 v1 规则 20,480,462,848 B ≈19.07 GiB；mmap 后 unlink 仍占磁盘页到映射关闭；不保留长期资产/不写 weights root；P1 实测转换耗时/峰值空间）**；NexusDB store（P1 默认运行时可丢弃，offload/快照 P2/P3 可选）；releases/logs。**不要复制第二份 35GiB 原始权重**（hardlink/只读注册，§4.3）；为临时 `.ple`（含 builder 峰值）/store/缓存留余量；外网大文件慢，避免重复下载。

- **启动/加载前预算检查**：分别计算 GPU/Host/NVMe 需求（含 SSM state/workspace、**PLE 临时转换峰值/页缓存、预测器主机内存 ~21MB + 小缓冲、槽位池/双缓冲**、NexusDB store/页缓存、锁页 ≤8MiB）；超限时给出可操作错误（减小 GPU expert cache、减小 KV/state 池、减小 `max_model_len`、降低并发、换小模型/可选 dense 回归），不静默截断/不 OOM 后再崩。**GPU expert cache 10.742 GiB 与 host 专家 tier 19.922 GiB/PLE 页缓存/预测器/60GiB RAM 必须统一记账**；GPU VRAM 不加预测器（预测器在 CPU）。
- **pinned / memlock**：P0 实测 `ulimit -l = 8192 kB`（8MiB）、nofile 1024；首版所有 pinned staging/shm ring/tensor/registered/ROCm 锁页总预算 ≤8MiB（或实测留出余量）；超出需用户授权的 systemd `LimitMEMLOCK` 调整，**未授权前不假设可改**；pinned 分配失败必须显式报错/降级，不静默忽略。
- **host tier 与 page cache 区分**：L0–L39 专家 19.922 GiB 以 GGUF 只读 mmap/页缓存为主（可按需驻留，不是匿名全驻留）；GPU expert cache 是显存缓存（默认 10.742 GiB，H=0，≈5,520 槽）；PLE 运行期临时 `.ple` 只读 mmap 走懒加载页缓存（映射期间占 NVMe 磁盘页）；预测器在主机匿名内存（int8 ≈21MB；非锁页）；嵌入式 NexusDB 有独立有界页缓存/元数据。监控 RSS/GTT/available 内存，避免 OOM killer 杀 Clevis 或引擎。
- **旧服务基线对账（不是新引擎预算）**：llama-server 运行时 fdinfo VRAM 14.263 GiB（非 MoE 2.574+L40 0.516+GPU cache 10.742+KV/工作区 0.431）、GTT 20.239 GiB（L0–L39 19.922+0.316）、PLE 10.729 GiB 磁盘 mmap 懒加载（**旧服务无 19.07 GiB 临时 `.ple` 文件**）；新引擎必须在此基础上显式加 **PLE 每次启动临时转换 ≈19.07 GiB 磁盘页**、SSM state/workspace、预测器主机内存/NexusDB 缓冲并验证闭合；回滚需重转而非秒切。

**gfx906 KV / SSM 状态布局与 NexusDB 页映射（首版，`KvLayoutDesc` / `StateLayoutDesc`）**：

- **全注意力 KV（只存在于 10 个全注意力层 L3,7,…,39 + L40）**：`block_tokens = 16`；GQA 16 heads / **2 KV heads**；key/value length **256**；HBM 布局 `[kv_head][block_token][head_dim]`（K/V 独立 slab、每层独立区域、FP16、8K 基线）；token/head 行 128–256B、block 4KiB 对齐；每层每块单侧页大小 = `2 × 16 × 256 × 2 B = 16 KiB`（K/V 合计 32 KiB/层/块，按模型配置解析）。8192 上下文未压缩 KV 上界 ≈ **176 MiB**（11 层含 L40 × 2 KV heads × 256 × K/V × 2B × 8192；compress_ratio=4 若生效则更小）。
- **SSM/递归 state（30 个 SSM 层）**：每序列每层维护 recurrent state（inner_size 4096、state_size 128、group_count 16、time_step_rank 32）、conv state（conv_kernel 4）、必要 hyper-connection/indexer 状态；**大小/布局由模型插件 P1 按 metadata 计算并写入 `StateLayoutDesc`，本文不编造字节数**；HBM 独立 state pool 由 backend 管理；NexusDB 记录逻辑 state 页/generation（`(tenant, model_digest, state_layout_version, seq_id, layer) → PageRef`）。
- **NexusDB 逻辑 KV 映射（建议，G-LC-01）**：`(tenant/vkernel, model_digest, kv_layout_version, layer, block_id) → PageRef`（仅全注意力层）；固定页/PageClass 大小由 P1 结合 `KvLayoutDesc`/`StateLayoutDesc` 与 NexusDB 公开 page_size（建表支持 4/8/16/32 KiB）冻结；页内容由布局描述定义，NexusDB 不解释 KV/state 字节（页 API 缺口 §10.2）。
- **HBM 侧**：KV pool 与 state pool 分离；`block_id/state_slot → hbm_slot`（backend `HbmPool` lease），设备 block table 每 step 由逻辑映射解析/更新后经 pinned staging H2D；MTP tentative KV/state 使用额外槽/COW 尾块 + NexusDB savepoint，state pool 包含其峰值（§5.1/§5.2/§5.8）。

### 3.9 HIP C++ / inline asm / CPU / 复用库与 Vulkan 定位

| 层次 | 选择 | 说明 |
| --- | --- | --- |
| 主体 GPU kernel（SSM 扫描/卷积/state、全注意力、MoE、MTP 验证等） | **HIP C++**（`__global__`/模板/宏；必要时 `__shared__`/wave 内建） | 维护/CI 可控；按 qwen4exp 层类型/头数/专家形状实例化；**已用 `hipcc 6.3.42134 --offload-arch=gfx906` 编译并运行 smoke/hip_bench** |
| 关键指令（`v_fma_mix_f32`/packed FP16/手写 dot2/dot4/位解包） | **inline asm/编译器内建**，封在 backend 工具层 | P0 ISA 显示普通 C++ 只生成 258 条 `v_fma_mix_f32`、0 条 dot2/dot4/pk_fma_f16；dot2/dot4/packed 需手写并验证（P1/P2）；外层可测；ISA 回归禁止 MFMA |
| CPU 专家路径（回退/对照）与 PLE lookup | **C++ AVX/F16C + 线程池**（20 线程；无 AVX2/AVX-512，不假设 FMA3）；PLE 走 `ple` crate | Q4_K/Q5_K/Q6_K 反量化 CPU 专家 GEMM/GEMV 待 P1 基准；IQ4_NL PLE 行解码按模型插件；不依赖 PyTorch |
| HIP runtime / 工具链 | **已验证**：`~/shallow-infra-p0/env.sh`（ROCm 6.3.3 用户前缀 + syslibs）、`hipcc 6.3.42134`、`rocminfo`（直接识别 gfx906，无需 HSA_OVERRIDE）、`rocm-smi`；复用 `hipMalloc/hipMemcpyAsync/hipStream/hipEvent/hipHostMalloc/hipGetDeviceProperties` | 无 sudo/无系统包改动；脱离 env.sh 可能缺 libxml2.so.2/libicu74；`ulimit -l=8MiB` 下 pinned/registered 锁页总量受限；不依赖未验证跨进程 IPC |
| 编译/剖析工具 | 已验证 ROCm clang 18/lld、rocminfo、rocm-smi；系统 Rust 1.96.0 / git 2.53.0 / cmake 4.2.3 / gcc 15.2.0 / ninja 1.13.2 / Python 3.14.4 已装；rocprof/llvm-objdump 可用性以 P1 实测为准 | 系统 `clang` **缺失**，用 ROCm clang 18 或 gcc；外网大依赖下载慢，保留缓存/镜像；profiler 不进热路径 |
| 现有 `~/q4train` PyTorch+ROCm 6.3 | 仅历史运行库对照 | 已被 `~/shallow-infra-p0` 前缀替代为 P0 smoke 路线；`HSA_OVERRIDE` 仅保留诊断，不进生产 |
| 现有 llama.cpp（Vulkan 构建） | **基线与格式/模板对照** | `/home/wpp/llama-src/build/bin/llama-server`（Vulkan；P0 停服/恢复后 PID 108326 health ok）；不改其源码树；不链接 ggml |
| rocBLAS/hipBLAS/rocWMMA/MIOpen | 不发布依赖；rocBLAS 仅可能作外部 GEMM 对照 | gfx906 新 ROCm 已不支持；rocWMMA/MFMA 对 gfx906 不可用 |
| Vulkan/RADV | **P0/P2 对照/兜底，不是首版真实后端** | 现有 RADV VEGA20 可用；若 HIP 工具链因升级失效，明确上报，不静默用 Vulkan 替代 `backend-amd` |

### 3.10 性能验证：P0 已实测、P1 优先微基准、验收门槛与风险

#### 3.10.1 P0 已实测结果（2026-12-25 22:00–22:03 CST，[I5]）

- **工具链**：用户前缀 ROCm 6.3.3（`~/shallow-infra-p0`；无 sudo、无系统改动、无容器）hipcc 6.3.42134 / rocminfo / rocm-smi 可用；rocminfo 直接识别 gfx906（无需 HSA_OVERRIDE）；HIP smoke 与 hip_bench 运行通过。
- **停服/恢复**：停 llama-server 窗口 26s（PID 83784 → bench 3s → 恢复 PID 108326 health ok）；VRAM 14.783→0.491 GiB（idle），launch 脚本/二进制 sha256 未变。
- **gfx906 微基准**：HBM read 峰值 837.62 GB/s（81.8%×1024）；2GiB 822.50；copy 758–759 GB/s；write 605–612 GB/s；空 kernel async 1.806 µs（1×1）/2.551 µs（480×256），sync 12.572 µs；朴素 FP16 GEMV 最高 415.88 GB/s（0.415 TFLOPS），GEMM 最高 2.955 TFLOPS（11.2%×26.5）；ISA：0 `v_mfma`/`v_dot2`/`v_dot4`/`v_pk_fma_f16`，258 `v_fma_mix_f32`；全部原型对 FP64 CPU max_rel ≤ 5e-6。
- **Qwen4 解析/预算**：`qwen4exp` 41 层（30 SSM + 10 全注意力 + L40 MTP），hidden 2048，256 专家/top-8，expert FFN 512，16 heads / 2 KV heads，key/value 256；33.740 GiB 两分片；`--moe-cache-mib 11000` = GPU 侧 CPU 专家缓存 10.742 GiB；L0–L39 专家 19.922 GiB 在 GTT/host；L40 0.516 GiB + 非 MoE 2.574 GiB GPU；PLE 10.729 GiB 磁盘 mmap 懒加载（RSS 274 MiB）；旧服务 fdinfo 14.263 GiB VRAM / 20.239 GiB GTT。
- **直部署就绪**：Rust 1.96.0 / git 2.53.0 / cmake 4.2.3 / gcc 15.2.0 / ninja 1.13.2 / Python 3.14.4；磁盘 216 GiB 空闲；`ulimit -l=8192 kB`；无系统 clang（ROCm clang 18 可用）；网络可达但大文件慢。
- **P0 仍未验证**：量化 GEMV/MoE（Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL）、PCIe host↔GPU 带宽、host RAM 读带宽、gfx906 持续热/功耗/降频、PLE 运行期临时转换/读取、NexusDB 嵌入 smoke/API、新引擎 SSM state 占用与预算闭合。**专家预测器为 [I7] 云端离线训练/回放（非 P0 本地实测；真实运行时指标未验证）。**

#### 3.10.2 P1 优先微基准（必须，按优先级）

1. **量化 GEMV / MoE（最高优先）**：在 gfx906 实现 **Q4_K/Q5_K/Q6_K**（及需要的 Q8_0/IQ4_NL）反量化 + dot（FP32 累加），按 Qwen4 真实形状测：单专家 gate/up/down（256 专家 × FFN 512 / hidden 2048）、top-8 分组专家 GEMV/GEMM（decode 小 M 与 prefill/MTP verify 较大 M）、L40 专家，以及按层混合（L0–L15 Q4_K/Q5_K、L16–L23 Q4_K/Q6_K、L24–L39 Q5_K/Q6_K、L40 Q5_K）。与 FP64 CPU 参考对拍，记录有效带宽（对照实测 read 峰值 837.62 GB/s）、TFLOPS 与 LDS/VGPR/occupancy；验证能否生成/手写 `v_dot2/v_dot4`/packed FP16。
2. **PCIe host↔GPU 带宽**：pinned ring ≤8MiB（`ulimit -l=8MiB`）与 pageable 对比，H2D/D2H 大小块实测 GB/s 与延迟；测试 `hipHostRegister`/staging 在 8MiB 上限内的可行性；copy stream 与 compute stream 重叠效率；结果是 GPU expert cache 未命中成本的输入。
3. **Host RAM 读带宽**：L0–L39 专家 tier（19.922 GiB）在 GGUF mmap/页缓存与匿名缓存下的顺序/随机读带宽、页缓存命中/未命中行为；与 NVMe 冷读对照；用于专家 tier/预取/淘汰策略。
4. **gfx906 持续热/功耗/频率**：数分钟级持续负载的温度/功耗/降频与稳定带宽/TFLOPS；P0 仅 3s 短基准、35–37°C，不作为持续性能结论。
5. **PLE 运行期临时转换实测（v0.5）**：用 `ple` crate importer/`PleBuilder` 对 Qwen4 `per_layer_token_embd.weight [128,160003584]` IQ4_NL 写入 NVMe 临时目录（`runtime_root/tmp/ple/<txid>/`）；测转换耗时/吞吐/峰值临时磁盘（读 10.729 GiB + 写 ≈19.07 GiB）、最终文件大小 20,480,462,848 B、header/data CRC、`PleImage::open` 只读 mmap 后立即 unlink、unlink 后映射仍可用、映射关闭后磁盘页释放、layer/token/prefetch/warmup 延迟、缺页/页缓存/`ulimit -l` mlock 行为；对拍 IQ4_NL 行解码；若当前单张量/命名模式不支持则记录 §10.6 G-PLE-02（不得自写 loader）。
6. **NexusDB 嵌入 smoke/微基准**：按 §7.2 清单执行（open/close/ActiveHandles/单实例锁/Table Vec 基线/WalMode、页/事务 API 能力核对、PLE 运行期转换/table handle 接口 G-PLE-05/07）；P1 必须项未实现/未通过按 §10.9 阻塞/降级。
7. **SSM/KV 状态布局与预算**：按 qwen4exp metadata 计算 30 层 SSM state/conv/hyper-connection/indexer 状态大小与 10+1 层 KV 上界（~176 MiB），在 8K/F16、单 slot/小 batch 与 MTP K=3 下闭合 GPU 15.493 GiB / Host 60GiB 预算；决定 GPU expert cache 实际档位（可能低于 11000 MiB）。
8. **预测器 CPU 推理延迟/router probs 回传（v0.5）**：在目标机 Xeon E5-2670 v2（无 AVX2）跑逐层 MLP（int8 ≈21MB 与 fp32 对照，batch1，1/2/4/8 线程），测每 token/每层评分延迟与吞吐（对照约 21M MACs/token）；测 40 层 × 256 维 f16 probs 异步回传（host-visible/pinned 小环或 copy stream+event）开销，核对不引入每层 synchronize；评估 int8 在 v2 val 上的召回/损失变化（当前未验证）。
9. **专家槽位状态机/双缓冲与预取重叠微基准（v0.5）**：实现/验证 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch/generation、token 边界双缓冲 slot map + event/timeline semaphore、旧 DMA fence 防覆盖；在 138 槽/层模型上测预取与计算 H2D 重叠、置换/等待时间、in-use 槽不被驱逐；用 v2/本地轨迹回放核对真实 hit/miss 与离线差异。
10. **长上下文 KV 分层离线评估（v0.6 新增，P2/P3 候选；先离线/微基准，不阻塞 P1）**：按模型插件图语义核实 Qwen4 indexer key cache 尺寸（`attention.indexer` head_count=4/key_length=128 → 粗估 1 KiB/token/层、400K ≈4.2 GiB F16）；离线测 INT8/FP8 indexer 的 top-k 召回（与 FP16 选中块重合率）与 PPL；用现有 host RAM 读/PCIe 微基准（#2/#3）评估 400K 主 KV（≈8.39 GiB）host↔HBM 整块搬运（16-token=32 KiB/层/块）带宽/延迟；离线回放历史选块轨迹计算“上一 token/上层选块 + LRU 热块”超集预取在 3 个 SSM 层窗口内的命中率、搬运字节/token 与 demand miss；核对 HBM 预算与 GPU expert cache 档位冲突（§5.9）。

#### 3.10.3 验收门槛（初始，按 P0/P1 实测校准；不是承诺）

- **P0（已完成部分）**：HIP 工具链通过（已验证）；原型正确性通过（已验证）；HBM/launch 基线记录（已验证）；Qwen4 拓扑/量化分布解析（已验证）；旧服务预算对账（已验证）。**未完成项转入 P1 优先微基准（§3.10.2）**，不视为 P0 全部 Gate 通过。
- **P1（性能/正确性子门槛）**：
  - Q4_K/Q5_K/Q6_K 量化 GEMV 有效带宽初始目标 ≥ 同机实测 HBM read ceiling（837.62 GB/s）的 75%（约 628 GB/s；P1 先测再校准）；分组专家 MoE/GEMM 吞吐与正确性对拍通过；
  - PCIe pinned ring H2D 与 host RAM 读带宽达到可解释基线（记录值，不预设具体数字）；GPU expert cache 命中/未命中路径正确并记录成本；
  - **PLE 运行期临时转换/映射/读取正确**（从 GGUF 经 `ple` crate 临时生成 → CRC/布局/大小 20,480,462,848 B 校验 → 只读 mmap → 立即 unlink → 映射可用/关闭后盘页释放；不保留长期资产、不写 weights root、回滚重转）；转换耗时/峰值磁盘/页缓存行为与预算闭合；
  - **预测 sidecar 接口与槽位状态机正确**（P1）：sidecar 可禁用且不影响输出；router probs 异步导出不引入每层 synchronize；`FREE/LOADING/READY/IN_USE` 与 token 边界双缓冲在 ref/mock + 真机小规模测试通过；无空闲槽/预测失败时取消预取不阻塞/不驱逐 in-use 槽；记录预测器 CPU 延迟（目标机未测前不宣称可忽略）；
  - NexusDB 嵌入 smoke + P1 必须 API/Gate（§10.9）通过或明确阻塞，不以 Table Vec 路径冒充热路径。
- **P2（相对基线）**：同 Qwen4/同量化/同 8K/F16 KV/单 slot/MTP3/相同 GPU expert cache 档位下，decode 吞吐初始最低 ≥ 现有 llama-server Vulkan 基线 90%（目标追平/超过，P1/P2 实测校准），TTFT/prefill 同口径 ≥90%；standalone/embedded 差值 ≤2–3% 或噪声内；NexusDB KV/SSM/prefix 路径开销不成为 decode 瓶颈；**专家预测预取/H=0 槽池默认配置相对无预取的 A/B 必须记录真实 PPL/生成质量（无质量损失模式应一致）、decode tok/s、demand miss/上传字节/等待时间/槽位保护指标**；**不得把离线权重损失 2.358% 或离线 token 概率写成质量/PPL 结论**；不把未测数字写成承诺。

#### 3.10.4 主要风险（本机/本模型特有）

1. **gfx906 无 MFMA / 量化 kernel 未实现**：P0 朴素 FP16 GEMM 仅 2.955 TFLOPS（11.2%），GEMV 最高 415.88 GB/s（读峰值 49.7%）；Q4_K/Q5_K/Q6_K/IQ4_NL 反量化 GEMV/MoE 尚未写/测；手写 dot2/dot4/packed FP16 与寄存器分块是 P1/P2 重点，不能假设达标。
2. **16GB VRAM 预算紧**：旧服务 fdinfo 14.263 GiB + 桌面 0.491，空闲 15.493 GiB；新引擎要额外容纳 SSM state/workspace 与 NexusDB 相关 host 缓冲；超预算时下调 GPU expert cache（<10.742 GiB 会降命中）/上下文/并发；Host 侧 19.922 GiB 专家 tier + PLE 页缓存与 60GiB RAM 需统一记账。
3. **GPU expert cache/PCIe/host 带宽未知 + 离线≠运行时**：10.742 GiB 只覆盖 52.6% 专家（≈5,520 槽/138 每层）；路由分布不均时上传/宿主读压力大；PCIe 与 host RAM 读带宽 P0 未测；预测器离线回放（权重损失代理 2.358%、demand miss 9.28/token）**未在真实运行时验证**，预测器 CPU 延迟（目标机 Xeon 无 AVX2）、probs 异步回传开销、真实命中/置换/等待时间均未测；H=0 优于 H=69 也只是离线结论；缓解：P1 优先基准 + P2 运行时 A/B + 淘汰/预取策略 + CPU 专家回退；**不得承诺无阻塞或质量无损**。
4. **SSM/混合状态与 MTP 复杂度**：30 个 SSM 层 recurrent state 不可按 token 截断，MTP verify/rollback 必须 state checkpoint/恢复，且 state 大小/布局未算；易与 KV tentative 回滚逻辑出错；P1 先做 greedy K=0..3 对拍 + NexusDB savepoint/原子事务，P2 再追 MTP3 性能。
5. **PLE 运行期临时转换/空间/启动代价**：`per_layer_token_embd` 单张量 `[128,160003584]` IQ4_NL；`ple` crate importer/`PleBuilder` 的单张量选择/命名需实测适配（§10.6 G-PLE-02）；按 v1 stride align64 临时图像 20,480,462,848 B ≈19.07 GiB（较原始 10.729 GiB 膨胀约 8.34 GiB，每次启动重转，读取 10.729 GiB+写入 19.07 GiB 的启动时间/峰值磁盘未测）；unlink 后映射存活期间仍占盘页；崩溃残留清理/回滚重转；IQ4_NL 行解码/prefetch 延迟未测。**无持久 `.ple` 资产，不可秒切/不可复用跨重启**。
6. **NexusDB 嵌入 API 缺口/版本漂移**：公开嵌入 API 现只有 `Table`(Vec) + `WalMode`，缺固定页/lease/借用视图/批量/原子事务/rollback/ephemeral/指标等；`nexusdb` 是用户自己的项目、pre-1.0，P4 Clevis kernel 数据面可能同进程共存（版本/pin/资源）；缓解：§10 本地分支/worktree 实现与验收 + P0/P1 smoke + Cargo.lock pin（基线 `2263b60...`；不在 Shallow Infra 内 fork；push/merge main 需用户同意）+ 缺失即阻塞/显式降级。
7. **工具链前缀依赖与环境**：ROCm 6.3.3 前缀依赖 `env.sh` 与 syslibs（libxml2.so.2/libicu74），系统 clang 缺失、外网大依赖慢；保留缓存/镜像、CI 显式加载 env；不把 prefix 写进系统路径。
8. **主机直装/权限限制**：`ulimit -l=8MiB`、nofile 1024、无免密 sudo；pinned/shm/registered/ROCm 锁页总量必须 ≤8MiB；大 pinned 缓存/零拷贝受限；系统级变更需用户授权；停旧 llama-server 窗口需协调（已验证 26s 恢复流程）。
9. **8K + MTP + batch 的 HBM 余量**：KV 上界 ~176 MiB 只是未压缩 11 层估计，SSM state/workspace/verify 临时缓冲另计；需 P1 实测并按真实值校准预算，不能照搬旧服务 0.431 GiB 余量。
10. **模糊/低精度兜底的质量与工程风险（后置）**：rawsub / skip+renorm / 显存低精度常驻副本均改变数学结果；**[I8] 真实 PPL 实测（2026-12-26）表明 rawsub 破坏约为 skip+renorm 的 50–69%（3%/7.5%/20% miss 档），旧离线等方差代理“rawsub 更差”方向作废**；但 [I8] 是均匀随机 miss 模拟（非真实 LRU/预测器轨迹）、rawsub 为乐观上界（假定 rank9+ 总驻留 GPU）、PPL/KL 非任务准确率、仅主栈 0–39 层/ctx 512/单 seed，且未测性能/工程开销（额外 top-16 排序、替补驻留校验）与 MTP3 并集放大；旧轨迹丢权代理（3.3–3.9%、静态冻结 33.84%）不是 PPL；50/50 Q4+IQ2 估算超出 11.9GiB 专家预算；可行低精度方案仅为未量化验证的估算；GGUF 整层 3D 专家张量拆分/索引重映射/MoE gather 改动大，热点漂移需在线管理；必须真实 PPL/生成/边界样本 + 真实缓存轨迹验收后才可启用（默认关）。
11. **预测器/槽位并发/分支预取风险**：离线回放未模拟 IN_USE 锁、token 边界切换、并发 DMA 与 MTP3 分支候选；分支预取可能放大上传量（受 B 配额约束）或白费带宽；预测器未命中/冷启动/前缀边界无前驱仍有 demand 等待；若有空闲槽/IN_USE/epoch 处理缺陷，可能覆盖正在计算的专家导致数值错误/崩溃；缓解：§2.12 不变量 + P1 状态机测试 + P2 运行时 A/B/指标（demand_miss_wait_seconds、槽位状态/驱逐、分支丢弃）。
12. **400K 长上下文 KV 分层的带宽/预算/重训边界（v0.6 新增，P2/P3 候选）**：① indexer key cache 在 400K 下粗估 F16 ≈4.2 GiB，且每 token 需全量扫描（≈168 GiB/s，约 MI50 实测 HBM read 837.62 GB/s 的 21%），与 MoE 权重/专家预取争带宽，是比主 KV 更硬的瓶颈；精确字节数依 Qwen4 indexer 图语义，待 P1 核实；② 若 indexer 常驻 HBM，必须从 10.742 GiB GPU expert cache/其他池切预算（INT8 ~1.05 GiB、FP8 ~2.1 GiB 仍非免费），预算冲突不得静默超配；③ 主 KV 放 host RAM 后，HBM↔host 搬运带宽（P0 未测 PCIe）、GTT 直读 vs ≤8MiB pinned ring 均待 P1/P2 微基准；`ulimit -l=8MiB` 下大量 pinned 不可行；④ Qwen4 固定权重没有 M4 的 2 层 lookahead，只能用相邻全注意力层间的 3 个 SSM+MoE 层做预取窗口，提前量有限且“上一 token 选块”命中率未知；⑤ shared-KV MQA（4×）/学习式 index 4→1 压缩/2 层 lookahead 需改模型并重训（M4 论文：直接套 lookahead 未经训练 RULER-32K 81.8→70.2），不能通过系统层免费获得，不得在文档/汇报中暗示现有 Qwen4 可 4× 压缩。缓解：§5.9 候选默认关 + 离线/P1 优先微基准 #10 + 真实选块轨迹回放后再决定是否进 P3。

## 4. 参数管理

### 4.1 首版支持的格式与范围

| 类型 | MVP（P1） | P2 | 说明 |
| --- | --- | --- | --- |
| GGUF 权重 | **v3 两分片 Qwen4-35B-A3B-UD-Q4_K_XL（权重 33.740 GiB；mmproj 0.84 GiB 忽略）**；P0 已逐张量解析（`qwen4exp`，41 层=30 SSM+10 全注意力+L40 MTP，256 专家/top-8，expert/shared FFN 512，16/2 heads，key/value 256）；P1 支持目标文件全部类型：Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL + BF16/F32/F16 | 更多量化/模型来源优化 | 主格式；原分片只读/hardlink；metadata/tensor 表用于放置计划；**不再假设整模型进显存**；模型插件见 §3.5 |
| **PLE 表图像（`.ple` v1，runtime_convert）** | **Qwen4 `per_layer_token_embd.weight [128,160003584]` IQ4_NL（分片2 10.729 GiB）**：每次启动/模型加载经 `ple` crate 从 GGUF **临时转换**为 `.ple` v1 图像（§4.8；**不保留长期资产**）；dense/blocked（含 IQ4_NL 32/18、Q4_K/Q5_K/Q6_K 等，保留 ggml block 字节）；只用 `ple` crate 转换/读取 | 导入器/布局扩展（若 §10.6 G-PLE-02 需要） | **不另造 PLE loader**；v1 要求单文件内所有 layer 共享同一 `RowLayout`（混合布局拆多文件）；临时文件由 `PleBuilder` 流式写出→校验→`PleImage::open` 只读 mmap→**立即 unlink**；不写 weights root、不进 manifest digest/pin/GC/备份；unlink 后当次运行仍占约 19.07 GiB（20,480,462,848 B）NVMe 磁盘页到映射关闭；失败/崩溃残留启动清扫；回滚重转；P1 实测转换耗时/峰值空间 |
| Safetensors | 不做首版必需 | 后续作为可选模型来源/导入 | 首版集中 Qwen4 GGUF；不直接加载 PyTorch pickles；`ple` crate 的 safetensors importer 仅用于 PLE 图像导入 |
| Tokenizer / chat template | **GGUF 内置 Qwen4 tokenizer（gpt2 BPE，248,320 tokens / 247,587 merges）+ Jinja chat template**（与 `--jinja`/`/props` 对应）；`chat_template_sha256` 进 manifest | 更多模板变体/工具调用 | 受限 Jinja 子集；模板/prompt token 与 llama.cpp golden 对拍；特殊/停止 token 由模型插件声明 |
| 量化格式 | **Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL per-tensor 混合（UD-Q4_K_XL，file_type=15 / MOSTLY_Q4_K_M）为主力**；Q4_0 仅微基准/可选 dense 回归；F16 仅原型/对拍 | 更多类型/优化 | AWQ/GPTQ/exl2/其他 IQ 非首版；P0 已输出逐张量类型（§3.4）；缺任何目标类型在加载前明确拒绝 |
| 模型架构 | **Qwen4-35B-A3B（`qwen4exp`，`shallow-infra-model-qwen4-moe`）**：30 SSM/递归层 + 10 全注意力层 + L40 MTP 层、256 专家 MoE、hyper-connection、PLE（ngram/PLE 表）、Qwen4 模板；可选 dense `shallow-infra-model-llama` 仅回归 | 更多 MoE/dense；多模态后置 | Qwen4 拓扑/张量角色 P0 已解析；mmproj 视觉首版关闭；MTP 为模型插件声明的 L40 草稿子图 |

**范围边界**：首版目标是 **Qwen4-35B-A3B（qwen4exp）混合 SSM/注意力 MoE + PLE + MTP + GGUF** 的 decoder-only 文本生成；MoE/MTP/PLE 已纳入 v1。不支持多模态编码器/vision（`mmproj` 忽略）、embedding/rerank、其他未声明混合 SSM/注意力变体。模型必须完整映射到规范算子/量化类型/放置计划；否则在注册/验证阶段拒绝。**16GB 约束**：Qwen4-35B 只使用 `UD-Q4_K_XL` 目标文件；不得以 Q8_0/F16 全模型加载 35B 到 16GB；若可选 dense 7–8B 回归使用 Q8_0，也需显式受限上下文/预算检查。

### 4.2 Manifest、版本与校验和

**Manifest 是小的不可变 JSON 文档**（建议 <100 KiB，含 tensor 目录但绝不含权重字节）。示意（字段名为工作定义，落地时冻结 schema v1；`manifest_digest` 不在被哈希的 body 内自引用，而是对去掉 digest/签名后的 canonical body 做稳定序列化后取 SHA-256，作为文件名/记录键/版本 ID）：

```json
{
  "schema_version": 1,
  "model_id": "qwen4-35b-a3b-ud-q4_k_xl",
  "revision": "existing-2026-12-24",
  "architecture": "qwen4exp",
  "model_plugin": "shallow-infra-model-qwen4-moe",
  "config": {"source": "P0 GGUF metadata ([I5])", "num_layers": 41, "ssm_layers": 30, "full_attention_layers": 10, "mtp_layers": 1, "hidden": 2048, "num_experts": 256, "top_k": 8, "expert_ffn": 512, "shared_expert_ffn": 512, "attn_heads": 16, "kv_heads": 2, "key_length": 256, "value_length": 256, "rope_dim": 64, "ssm_inner_size": 4096, "ssm_state_size": 128, "hyper_connection_low_rank": 256},
  "quantization": {"format": "gguf", "file_label": "UD-Q4_K_XL", "file_type": 15, "runtime_type": "MOSTLY_Q4_K_M", "tensor_types_count": {"Q5_K": 65, "Q4_K": 48, "Q6_K": 25, "Q8_0": 412, "IQ4_NL": 2, "BF16": 24, "F32": 335, "F16": 1}},
  "shards": [
    {"file": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "bytes": 24719106144, "sha256": "<import>"},
    {"file": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "bytes": 11520258240, "sha256": "<import>"}
  ],
  "ignored_files": [{"file": "mmproj-BF16.gguf", "bytes": 902822144, "reason": "vision disabled in v1"}],
  "moe": {"routed_experts_placement": "host_tier_l0_l39", "gpu_expert_cache_bytes_default": 11534336000, "l40_experts": "gpu_resident", "per_layer_token_embd": "ple_cpu_lookup", "engram_table": "none_p0"},
  "ple_runtime": {
    "mode": "runtime_convert_from_gguf",
    "table": "per_layer_token_embd", "role": "per_layer_input_embedding",
    "source_tensor": "per_layer_token_embd.weight [128,160003584] IQ4_NL",
    "format": "ple-v1", "convert_via": "nexusdb_ple_crate_importer",
    "layers": 1, "rows": 160003584, "dim": 128, "quant": "IQ4_NL(32/18)",
    "layer_bytes": 72, "stride": 128, "expected_bytes": 20480462848,
    "temp_dir": "runtime_root/tmp/ple",
    "note": "每次启动从 GGUF 临时转换；不保留 .ple 资产；manifest 不记 .ple digest/pin/CRC；expected_bytes 为 v1 规则估算，P1 实测转换校验"
  },
  "storage": {"kv_engine": "embedded-nexusdb", "kv_hot_data": "gpu-hbm", "ssm_state_hot": "gpu-hbm", "kv_durability_p1": "ephemeral_or_relaxed_pending_gaps", "ple_mode": "runtime_convert_from_gguf_no_persistent_asset"},
  "mtp": {"draft_n_max": 3, "layer": 40, "weights": "<from GGUF tensor table>"},
  "tokenizer": {"kind": "gguf-qwen4", "chat_template_sha256": "<hash>"},
  "placement": {"attention": "gpu", "ssm": "gpu", "router": "gpu", "shared_expert": "gpu", "routed_experts_l0_l39": "host_tier+nexusdb_gpu_expert_cache", "routed_experts_l40": "gpu", "kv_cache": "gpu_hbm_kv+nexusdb_logical", "ssm_state": "gpu_hbm_state+nexusdb_logical", "ple_runtime": "host_tmp_ple_mmap_cpu_lookup", "mmproj": "skip"},
  "requirements": {"engine_abi": "1.x", "backend_abi": "1.x", "vram_gb": 16, "vram_available_gib_idle": 15.493, "host_ram_gb_recommended": 60, "gpu_expert_cache_bytes_default": 11534336000, "host_expert_tier_gib": 19.922, "locked_memory_limit_kib": 8192, "ple_runtime_temp_nvme_peak_bytes": 20480462848},
  "provenance": {"source": "/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL", "license": "...", "created_at": "2026-12-25"}
}
```

- **身份**：`manifest_digest` 是稳定版本 ID；`revision` 只是人读标签。模型槽的 active 版本、回滚点、请求 trace 都记录 digest，不靠标签。
- **校验**：导入时校验每个 shard 整体 SHA-256、每个 tensor 的 offset/length 范围与（可按开关）tensor SHA-256；加载前再次校验 manifest digest 与必要的 shard 摘要；可选 Ed25519 签名（`manifest.json.sig`，对 digest 签名），信任公钥由部署配置/用户按键固定，不是 Clevis 的 trust 根。
- **生成时机**：导入工具在把文件放入不可变目录**之前**完成校验并写 manifest；manifest 最后原子落盘；任何解析失败/缺 tensor/类型不支持都不产生可注册版本。
- **为什么小 manifest 不放进 Clevis repo package**：Clevis repo 的条目是“一个可执行插件包”（`plugin.clevis` + cdylib），模型 manifest 是每个模型/版本的数据，不是插件；把每个模型 manifest 发成 repo 包会污染插件仓库并引入无意义的 pin/包。故本文让小 manifest 走 Clevis 控制面数据面（该 v-kernel 物理 store 的逻辑表，受同样审计/备份/迁移治理），模型架构插件本身走 repo；若 Clevis 后续支持 metadata artifact，可从逻辑表同步迁移，不改变语义。
- **Qwen4 字段（P0 校准）**：manifest 记录 `qwen4exp` 的混合层结构（30 SSM + 10 全注意力 + L40 MTP）、256 专家/top-8、expert/shared FFN 512、16/2 heads、key/value 256、逐张量量化类型（Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL + BF16/F32/F16）、各 shard 校验和、**GPU expert cache 默认 11000 MiB（10.742 GiB，VRAM 运行时缓存，不是 host cache）**、host expert tier L0–L39 19.922 GiB（GGUF mmap 视图，非持久化）与放置计划、`ulimit -l=8192 kB` 约束。
- **PLE 运行期字段（v0.5）**：manifest 的 `ple_runtime` 只记录**来源张量/转换规格**（table、role、`per_layer_token_embd.weight [128,160003584]` IQ4_NL、layers=1/rows=160003584/dim=128/`row_layout`、layer_bytes=72/stride=128、expected_bytes≈20,480,462,848 ≈19.07 GiB、convert_via=nexusdb ple crate/importer、temp_dir=runtime_root/tmp/ple），**不记录持久 `.ple` 文件路径/sha256/image digest/generation/manifest pin，也不把 `.ple` 放进 weights root 或 GC/备份**。每次启动/模型加载按该规格从 GGUF 临时转换并校验（source shard digest + tensor offset/shape/type + 临时图像 header CRC32C/可选 data CRC + expected layout/size）；转换失败在 GPU 分配前失败，不静默回退。`storage` 字段记录 KV 引擎为嵌入式 NexusDB、KV/SSM 热数据在 GPU HBM、P1 durability 模式（§10.4）与 `ple_mode=runtime_convert_from_gguf_no_persistent_asset`；NexusDB store 目录不是权重文件、不写进 Clevis 表。
- **存放边界**：小 manifest **同时**有两份一致性副本：(a) 控制插件把 canonical manifest 写入该 v-kernel 物理 store 的逻辑表（按 `model_id/revision` 索引，供 Clevis 审计/UI/策略）；(b) weights root 中 `<model_id>/manifests/<manifest_digest>.json`，供 `shallow-infra` 独立启动/恢复时读取（last-known-good）。两份 digest 必须一致；控制插件不存权重字节，Clevis DB/JSON/`clevis.conf` 均不含权重。

### 4.3 存储布局与 Clevis 边界

```text
<data_dir>/blobs/weights/                         # 用户 data_dir 下，Clevis kernel 预留的原生服务命名空间（权重只读，不放 .ple）
  qwen4-35b-a3b-ud-q4_k_xl/
    manifests/<manifest_digest>.json              # 不可变，小文本（从 GGUF/解析器生成）；+ 可选 .sig
    files/<sha256>                                # 不可变内容寻址的 GGUF 两分片 hardlink/只读注册（不复制 33.7G）
    prepacked/<backend_build_id>/<plan_key>.bin   # 可选、可重建的预打包权重缓存（P2）
    .incoming/<txid>/...                          # 导入暂存，失败/中断后 GC
    .lock                                         # flock：导入/GC 互斥
<data_dir>/services/shallow-infra/
  releases/<version>-<digest>/                    # engine 二进制与 backend/model 插件（不可变）
  store/                                          # 嵌入式 NexusDB data_dir（KV/SSM 逻辑/页/prefix/可选 offload；单实例独占，§5/§10）
  tmp/ple/<txid>/...                              # 运行期临时 .ple 图像目录（每次启动从 GGUF 转换；mmap 后 unlink；崩溃残留下次启动清理）
  state/                                          # 引擎自己的小型 last-known-good 索引/配置快照
  cache/                                          # plan cache、临时文件（可重建）
  run/shallow-infra.sock                          # 控制/管理 Unix socket（0600，目录 0700）
  logs/
```

**边界规则**：

- 所有权：**主引擎组**是 `<data_dir>/blobs/weights/` 与 `services/shallow-infra/` 的唯一写入者；standalone 下由 supervisor/主引擎进程持有，embedded 下由 kernel 受控 native-service 配置交给 kernel-public 内嵌服务；`shallow-infra-control` 拿不到物理路径，也不做文件 I/O；只通过 socket 或 `kernel_service_call` 传 `model_id + manifest_digest` 等逻辑标识，并把 manifest/策略写入 Clevis 逻辑表。**aux 插件组不直接读 weights root/store/tmp/ple**：只接收主引擎经声明 shm 通道发送的 tensor/ring；首版 aux 组不访问权重/PLE/store 文件。
- Clevis kernel **必须预留** `blobs/weights/`（只放大权重/分词器，**不放 `.ple` 派生图像**）与 `services/shallow-infra/`（含 **`store/` 嵌入式 NexusDB data_dir** 与 **`tmp/ple/` 运行期临时区**），不能把 weights 当作 opaque `blob_uid` 分配；data_dir 迁移/备份/GC 把 weights 与 services/shallow-infra 纳入原生服务数据，**不扫描/不打开 store/、不备份 tmp/ple、不把 tmp 残留当资产**；迁移前要求引擎停机/排空并关闭 NexusDB、释放 PLE 映射。若 Clevis 侧不接受 `blobs/weights/` 预留，备选 `<data_dir>/services/shallow-infra/weights/`（Q6 已接受推荐默认）。
- 内容寻址 blob 不覆盖：同一路径存在但摘要不同 → 报错并保留现场；导入/GC 用 `.lock`（flock）+ 原子 rename；读侧用只读 mmap 不受写入影响（写入只发生在新文件或 `.incoming`）。
- 不把权重/分词器放进 Clevis repo package（repo 只放插件包）；不写入 `clevis.conf/kernel.json/vkernel.json` 或 Clevis 逻辑表；**`.ple` 图像不进入 weights root、不进入 Clevis 任何存储/表**。
- **本机 Qwen4 导入策略（省磁盘/不复制 33.7G）**：现有 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/` 两分片只读保留（目录 34.59 GiB = 两分片 33.740 + `mmproj-BF16.gguf` 0.84 GiB；mmproj 首版忽略/不导入）；若 `data_dir`（Q3 已接受默认 `/home/wpp/shallow-infra-data`）与模型目录同 ext4，可对校验通过的两分片做 **hardlink** 进入 `blobs/weights/qwen4-.../<digest>/files/`（不改原文件、不复制数据，要求双方只读）；跨文件系统/不可行时优先只读注册并记录原路径，否则获用户同意后复制。**不再生成/保存持久 `.ple` 派生资产**；运行时临时转换会在 NVMe 上占用约 **19.07 GiB**（按 v1 规则估算，P1 实测转换校验；unlink 后随映射存活仍占盘直到停机/映射释放，见下）。NVMe P0 剩 216 GiB，需为原始 33.740 GiB + 临时 PLE ≈19 GiB + store/prefix/logs 留余量。禁止运行中原地改写模型文件；sha256/大小校验在导入时完成。
- **PLE 运行期临时转换（v0.5）**：每次启动/模型加载从只读 GGUF 的 `per_layer_token_embd.weight` 经 `ple` crate importer/`PleBuilder` 转成临时 `.ple` v1 图像，放在 `services/shallow-infra/tmp/ple/<txid>/`（NVMe，**不用 `/tmp` tmpfs**、不进 weights root）；校验 header CRC32C（可选 data CRC32C）、layers=1/rows=160003584/dim=128/stride=128/文件长 20,480,462,848 后由 `PleImage::open` 只读 mmap；**随后立即 `unlink` 临时文件**（Linux 语义：inode/页保留到最后一个映射或 fd 关闭；进程存活期间仍占约 19.07 GiB 磁盘页，但目录项消失；停机/崩溃后释放）。失败/取消时 unlink/删目录；若在 unlink 前崩溃，下次启动先扫净 `tmp/ple/` 残留（校验无活跃 owner/按 txid 清理）。**不保留跨重启资产、不写 manifest digest/pin、不参与 GC/备份**。
- **NexusDB store 目录（v0.4+）**：`services/shallow-infra/store/` 是嵌入式 NexusDB 的 `data_dir`（KV 逻辑页/块表、SSM state 逻辑页、prefix 索引、配额元数据、可选 offload/快照页；P1 默认运行时非持久/可丢弃，WAL 模式见 §10.4）；主引擎独占并持单实例锁，Clevis 不把该目录当 blob/不扫描/不打开，Clevis kernel P4 的 nexusdb 数据面也绝不复用该目录；迁移/备份前要求引擎停机并关闭 NexusDB。
- **运行时缓存不落盘**：GPU expert cache（默认 10.742 GiB，VRAM）与 host expert tier（L0–L39 19.922 GiB，GGUF 只读 mmap/页缓存视图）均为运行时结构，不写入 weights root、不做持久化/GC/备份；`prepacked` 仅对昂贵 CPU re-pack 可选（P2 再评估），可随时重建。临时 `.ple` 图像也不是长期缓存（每次启动重转；见 §4.8）。

### 4.4 加载：manifest、mmap、分片、PLE 运行期临时转换、流式 H2D、设备放置

1. **验证（CPU，加载前）**：读 manifest → 校验 digest/可选签名 → 校验 `qwen4exp` config/模型插件 `parse_config` 与 GGUF metadata/tensor 表（30 SSM + 10 全注意力 + L40 MTP、256 专家/top-8、FFN 512、16/2 heads、key/value 256、逐张量 Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL/BF16/F32/F16）→ **校验 `ple_runtime` 规格**：来源张量 `per_layer_token_embd.weight` 存在且 shape/type=IQ4_NL、layers=1/rows=160003584/dim=128/`row_layout`/expected_bytes（4096+rows×stride，stride=align64(1×72)=128 → 20,480,462,848 ≈19.07 GiB）与 manifest 一致；检查 `ple` crate pin/版本、临时目录 `runtime_root/tmp/ple` 可写且所在 NVMe 有 ≥ expected_bytes + 余量（不在 tmpfs/weights root） → **打开/校验嵌入式 NexusDB `store/`**（单实例锁、crate pin/features 与构建一致、配额/durability 模式）→ 检查所有 tensor 类型在 backend/CPU 路径支持位图内（含 IQ4_NL PLE 解码、Q5_K/Q6_K/Q8_0）→ 生成/校验**放置计划**（GPU: 非 MoE 2.574 + L40 0.516 + GPU expert cache 默认 10.742；host tier 19.922；PLE 运行期临时 `.ple` mmap；skip mmproj）→ 分别计算 GPU/Host/NVMe 预算（含 SSM state/workspace、PLE 临时文件 ≈19.07 GiB、NexusDB 页缓存、锁页 ≤8MiB）→ 检查可用 HBM/RAM/文件；任何失败在分配大块显存前返回明确错误（`PLE_IMAGE_INVALID`/`PLE_LAYOUT_UNSUPPORTED`/`PLE_CONVERT_FAILED`/`PLE_TEMP_DISK_INSUFFICIENT`/`STORE_BUSY`/`STORE_OPEN_FAILED`/`STORE_VERSION_MISMATCH`）。
2. **GGUF 映射/读取 + PLE 运行期临时转换（两分片）**：GGUF 两分片按只读 mmap 访问（不把 33.740 GiB 读进匿名内存；分片逐个校验）；解析 metadata/tensor 表得到各层专家/SSM/注意力/MTP 张量 offset/shape/type 与 `per_layer_token_embd.weight` 的源范围；**PLE 不读持久 `.ple` 文件，而是在本次启动从 GGUF 源张量经 NexusDB `ple` crate importer/`PleBuilder` 转成临时 `.ple` v1 图像**：目标 `runtime_root/tmp/ple/<txid>/per_layer_token_embd.ple`（NVMe）→ 校验 header CRC32C/可选 data CRC 与 layers=1/rows=160003584/dim=128/IQ4_NL(32/18)/stride=128/文件长 20,480,462,848 → `PleImage::open` 只读 mmap（`MAP_SHARED`；`MAP_POPULATE`/hugepages/best-effort mlock 按 crate 行为；`ulimit -l` 8MiB 下不整表 mlock）→ **mmap 成功后立即 `unlink` 临时文件路径**（映射继续有效；unlink 后 inode/磁盘页仍占约 19.07 GiB 直到映射关闭/进程退出）→ 记录运行期 mapping epoch（model_slot generation + manifest_digest + conversion_txid + mapping_id；**无持久 image digest/manifest pin**）→ 启动时若发现 `tmp/ple/` 有上次崩溃残留则先清理；失败/取消时 unlink 并删 txid 目录。**不另写 `.ple` 解析/读取、不另造 loader**；tokenizer/模板从 GGUF 元数据读取。mmap 只用于 host 侧读取/按需页；GPU 计算不用统一内存做权重热路径。**转换开销（读 10.729 GiB + 写 ≈19.07 GiB）计入启动时间与 NVMe 预算，P1 实测。**
3. **流式 H2D（仅 GPU 常驻张量）**：非 MoE 权重（2.574 GiB）与 L40 专家（0.516 GiB）按放置计划用 pinned ring（首版 **≤8MiB**，受 `ulimit -l` 限制；与 shm/registered/ROCm 锁页共享 8MiB 上限）分块异步 H2D 到 GPU 预分配 arena；不一次性拷贝/分配整模型；**L0–L39 专家（19.922 GiB）不在此阶段全量 H2D**——进入 host tier（GGUF mmap/页缓存），按 GPU expert cache（默认 10.742 GiB，可配置）按需填充/淘汰；**PLE 临时 `.ple` 表不在此阶段 H2D**（GPU 图只接收 lookup 小结果，§3.5.3）。
4. **量化权重布局**：目标文件 per-tensor 混合 Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL；GPU 常驻张量 P1 先按 GGUF 块直接拷贝 + kernel 解包保证正确性，P2 可做 re-pack；GPU expert cache 单元按整专家（gate/up/down，层内混合类型逐 expert 记录）打包；host tier 以 GGUF mmap 原始布局为主，P2 可评估 re-pack；re-pack 不得改变数值（必须对拍）；临时 `.ple` 图像保持 IQ4_NL 原始 block 字节，CPU/模型插件按块解码。
5. **预打包缓存（P2，可选）**：key 包含 `model_digest + backend_build_id + target_arch + quant_layout_version + plan_cache_version`；文件头校验 magic/版本/源 digest/长度，损坏则删除重建；缓存只是性能优化，不可作为唯一权重副本；GC 可随时回收。**GPU expert cache 初始不需全量预热**（默认按需填充；P2 可做小范围热专家预热/预取）；cold miss 从 host tier 读取，不阻塞启动完成（若策略允许）；预热统计写日志/指标，不落 Clevis。**PLE 临时图像不进入 prepacked 缓存**。
6. **设备/主机放置**：首版单 GPU，但**不再假设“全部 tensor 在 GPU”**：按 manifest 放置计划区分 GPU 常驻（非 MoE + L40）、host tier L0–L39 + GPU expert cache、CPU PLE lookup（运行期临时 `.ple` + `ple` crate）、skip（mmproj）；未知/不符合计划的张量在加载前拒绝，不做隐式 offload。**KV/SSM 逻辑页表在嵌入式 NexusDB，HBM KV/state 池由 backend 分配**（§5）；**host expert tier/GPU expert cache 不属于 NexusDB store**（不写入 `store/`）。
7. **plan 编译与预热**：权重/放置绑定后调用 `compile_plan`（含 SSM 扫描/卷积、全注意力、MoE 路由/分组专家/combine、超连接、PLE lookup、MTP 子图/验证 mask 与 staging 槽）；成功后可跑一次小 dummy prefill/短 decode 以初始化 kernel/检查数值/建立 plan cache（不触发全专家上传/大预热）；可对 PLE 临时图像调用 `PleImage::warmup()` 做小范围页预热（不计请求指标）；确认 NexusDB store 就绪；加载失败/超时释放 device/host 缓存/PLE 映射与临时文件/通道，active 模型不受影响。
8. **超时与取消**：加载是长操作（含 PLE 临时转换，数十秒到分钟级）；管理 API 返回 operation id 与阶段进度；支持取消（在转换块/校验/映射之间检查）与超时；失败/取消后删除 `tmp/ple/<txid>/` 临时文件/目录、清理 `.incoming` 和暂存显存。
9. **失败清理顺序**：任何 PLE/NexusDB 初始化失败都不得留下半开 store/映射/临时文件/GPU 分配；清理顺序 GPU → PLE mapping handle → unlink/rm 临时 txid 目录 → NexusDB（drop Database/Table 后 `close`；`ActiveHandles` 记为失败并记录）→ 释放锁页；失败不改变 active 模型。崩溃后下次启动清理 `tmp/ple/` 残留。

### 4.5 量化 codec 的插件边界

- **首版不做通用动态 codec ABI**：`shallow-infra-abi` 中冻结 `QuantType` 枚举与块布局描述，首版覆盖目标文件类型：**Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL**（+ Q4_0 仅探针/回归，F16/F32/BF16 小张量/基线；F16 亦用于原型）；模型插件 `shallow-infra-model-qwen4-moe` 声明 Qwen4 每类 tensor 需要的类型与 IQ4_NL PLE 行解码需求；`shallow-infra-backend-amd` 声明支持位图并提供对应 GPU kernel/加载期 re-pack，CPU 专家/PLE 路径提供对应 CPU 解码（Q4_K/Q5_K/Q6_K/IQ4_NL）。
- **格式解析 vs 计算**：GGUF/Safetensors 文件解析、tensor 表校验、manifest 生成属于核心/导入工具；`.ple` 图像格式（含 blocked IQ4_NL/Q4_K/Q5_K/Q6_K 等 block 几何）由 NexusDB `ple` crate 负责，**保留原始 ggml block 字节、不解码**；量化块反量化/点积/布局优化属于后端/CPU 路径（与普通 GGUF 权重共用 `QuantType` 位图/ref 对拍）。模型插件不绑定硬件，后端不解析容器格式。
- **扩展路径（后续）**：若新增其他量化/模型，先新增 `QuantType`/块描述与后端/ref 实现（对照测试），再评估独立 codec 插件；不提前引入每 tensor 回调的通用 codec ABI。
- **兼容矩阵**：model manifest 的 `tensor_types` × backend descriptor 的 `supported_quant_mask` × CPU PLE 解码支持表 × ref backend 支持表；CI 对每个组合做“可加载/正确/预期性能档”测试；不支持就明确拒绝（加载前）。

### 4.6 热加载、升级、回滚、锁、并发与 GC

**模型槽状态机**：

`REGISTERED → VERIFIED → LOADING → LOADED → ACTIVE → DRAINING → UNLOADED`（失败任一阶段回 `FAILED`，保留旧 active 不变）。

- **加载/激活**：注册/校验在 CPU 侧；对 Qwen4-35B（33.740 GiB host/mmap + GPU 14+ GiB 运行集 + 每次加载约 19.07 GiB 临时 PLE 磁盘）**默认不允许两个版本同时加载**（预算几乎必然不允许）；仅当预算证明并存可行（小模型/可选 dense）才允许旧 active 仍服务时加载新版本；新版本完成加载（含 PLE 运行期临时转换）+ 预热 + 健康检查后，在模型槽写锁下把 active 指针从 generation N 切到 N+1；新请求绑定新 generation，旧请求继续用 N（每个请求持有 generation 引用）；N 的引用归零后进入 `UNLOADED` 并释放显存/GPU cache 槽/PLE 映射。显存或临时磁盘不足时先 drain 旧 generation（停止接新请求，等在途完成或超时），卸载后再加载新版本，再恢复服务——管理 API 必须显式告知这会中断/排空。
- **回滚**：保留上一已验证的 `manifest_digest` 与 release 兼容信息；回滚 = 把 active 指针切回旧 digest（若旧版本仍加载则秒级切换；否则按加载流程重新载入，且**必须从旧模型 GGUF 重新做 PLE 运行期临时转换**——无持久 `.ple` 资产可复用，因此回滚不是秒级，需承担转换/校验时间与约 19.07 GiB 临时磁盘；转换/校验失败则保留当前 active）；**不修改/覆盖**任何权重或临时图像；失败则保留当前 active。
- **PLE 映射/生命周期（runtime_convert）**：每次模型槽加载都从 GGUF 的 `per_layer_token_embd.weight` 重新转成临时 `.ple` v1 图像（`runtime_root/tmp/ple/<txid>/`，NVMe，不进 weights root），校验后 `PleImage::open` 只读 mmap，**随后立即 `unlink` 临时路径**（映射存活期间仍占约 19.07 GiB 磁盘页，目录项消失；映射关闭/进程退出即释放）；运行期 mapping epoch = `(model_slot generation, manifest_digest, conversion_txid, mapping_id)`；每个在途请求/图执行持运行期 pin，旧请求继续用旧 mapping；active 切换 = 新 manifest digest → 新转换/新 mapping，旧 generation 引用归零后 drop 映射；**无持久 `ple_image_digest`/manifest pin/GC/跨重启复用**；崩溃或失败残留由下次启动 `tmp/ple/` 清扫处理（§4.8）。
- **NexusDB store 生命周期**：store 在引擎启动时打开一次（不随模型切换关闭）；模型卸载/回滚时释放该模型的 KV/SSM namespace、lease、prefix 索引/页与 PLE 运行期 table handle，并按配额回收；引擎 shutdown/release 升级时先 drain、drop 句柄再 `NexusDb::close()`（`ActiveHandles` 视为失败）；`store/` 单实例独占锁防止第二引擎打开（`STORE_BUSY`）。
- **GPU expert cache 生命周期**：GPU expert cache（默认 10.742 GiB VRAM）与 host tier（L0–L39 19.922 GiB GGUF mmap）是运行时结构；模型卸载即释放/重建，不持久化、不写入 `store/`；active 切换/回滚按 generation 绑定 expert 布局/量化版本；旧请求未结束时不得替换其 expert cache 内容（首版建议排空切换）。
- **取消/失败**：加载失败、PLE 转换/校验失败、OOM、plan 编译失败都不改变 active；错误可审计（不含权重/token 内容）；重试幂等（同一 manifest digest 重复加载返回已加载或重新转换一次）。
- **锁**：
  - 文件级：weights root 的 `.lock`（flock）保护导入/GC 的结构变更；同一 blob 权重路径只读共享（不涉及 `.ple` 资产）；
  - store 目录级：NexusDB `data_dir` 单实例独占锁（第二引擎/进程拒绝，`STORE_BUSY`）；
  - PLE 临时区级：`runtime_root/tmp/ple/` 归当前引擎独占（不加跨实例共享）；每次转换用唯一 `<txid>` 子目录，启动清扫只清理非当前活跃 txid 的残留；两个引擎不得共享同一 `runtime_root`；
  - 进程级：模型槽 `RwLock`（读：提交 step 拿 generation 引用；写：激活/卸载/回滚）；KV/SSM 调度器不持模型写锁；
  - 管理操作按 `model_id` 串行化，跨模型可并行；Clevis 控制插件对同一操作带幂等键/期望 generation 做乐观并发检查（冲突返回 `CONFLICT`）。
- **GC**：mark 集合 = Clevis 逻辑表中 active/回滚/pinned 摘要（由控制插件经管理 API 同步给引擎）∪ 引擎当前/上一代/加载中引用 ∪ 预打包缓存引用；delete = 未被 mark 且超过宽限期（例如 24h，可配置）的权重/预打包内容；先 dry-run/计算可释放字节；GC 必须持 `.lock` 并等待读 mmap 引用归零（或通过 engine 管理 API 协调）；绝不删除正在 mmap/使用的权重文件。**`.ple` 临时图像不在 weights root、不参与 GC/备份**（其生命周期由转换 txid + mmap 释放 + 启动清扫管理）；Clevis 自己的 repo GC 不得扫到 weights root、`store/` 或 `tmp/ple/`；`store/` 内 KV/SSM 页/快照 GC 由 NexusDB/引擎按配额/pin 执行。
- **模型数量配额**：按 manifest `min_usable_hbm_bytes` + 实测 KV/SSM 需求 + GPU expert cache 目标 + 每模型约 19.07 GiB 临时 PLE 磁盘做准入；超限返回明确错误/建议卸载哪个模型/下调 expert cache，不自动逐出 active 模型。
- **与宿主升级的边界**：上述模型槽热切换在两种宿主内都可用（同一 `EngineRuntime` 逻辑）；但**内嵌宿主的引擎二进制/release 升级不是模型槽热切换**——必须 drain→destroy 实例→停止/重启 `clevis-host`（§2.10），不能通过 `dlclose` 或同进程热替换完成；standalone 的 release 升级仍由 supervisor 启新进程/旧进程排空。

### 4.7 运行时 GPU / Host 预算（Qwen4 qwen4exp / P0 校准版）

加载前分别计算并展示 GPU、Host、NVMe 三本账（任何一本超限都拒绝加载，不静默截断）：

```text
# GPU（15.984 GiB 总；空闲桌面 0.491 GiB → 可用 15.493 GiB；停旧 llama-server 后）
weights_gpu_nonexpert（非 MoE 2.574 GiB：attention/SSM/router/shared expert/hyper-connection/indexer/norm）
+ l40_experts（0.516 GiB，MTP 层专家）
+ gpu_expert_cache（默认 10.742 GiB / 11000 MiB，对齐 P0 基线；可下调/按实测预算）
+ kv_ssm_hbm_pool（KV 10 全注意力+L40：8K/F16 未压缩上界约 176 MiB + MTP tentative；
                 SSM state/conv + hyper-connection/indexer 状态：30 层每序列，P1 计算）
+ workspaces（prefill/MTP verify 最大 step；旧服务 KV/工作区合计 0.431 GiB，新引擎需细分）
+ reserve
<= 15.493 GiB（旧 llama-server fdinfo 14.263 GiB / sysfs 14.783 GiB 为基线对照）

# Host（60GiB RAM，与 Clevis/UI/OS 同机；运行旧服务时 available ≈35 GiB，停服后复测）
host_expert_tier（L0–L39 专家 19.922 GiB：GGUF mmap/页缓存/按需驻留；不是 11GiB host cache）
+ PLE 运行期临时 .ple 图像只读 mmap/页缓存工作集（per_layer_token_embd 原始 10.729 GiB IQ4_NL；
  每次启动转换 ≈19.07 GiB 临时文件，mmap 后 unlink 仍占 NVMe 页到映射关闭；懒加载，不整表常驻/mlock）
+ pinned staging + shm ring/tensor + registered 锁页总量 <= 8MiB（ulimit -l=8192 kB 硬上限；含 ROCm 锁页余量）
+ 嵌入式 NexusDB 元数据/页缓存/WAL 缓冲/KV 页缓存（有界；P1 默认非持久）
+ Clevis + Shallow Infra + UI + OS 预留 + 安全余量
<= 60 GiB

# NVMe（P0 复核 216 GiB 可用）
现有模型 34.59 GiB（两分片权重 33.740 GiB + mmproj 0.84；原始分片 hardlink/只读不复制）
+ PLE 运行期临时 .ple 文件（每次启动转换生成，按 v1 规则 ≈19.07 GiB；mmap 后 unlink 仍占 NVMe 页直到停机/映射释放；
  不保留跨重启资产、不写 weights root、不参与备份/GC；启动时需可写且有足够余量）
+ store/（P1 默认非持久/可丢弃；offload/快照 P2/P3 可选）
+ ~/shallow-infra-p0 前缀约 1.7 GiB + releases/logs + 余量 >= 0
```

**Qwen4-35B-A3B（P0 校准）预算提醒**：

- 全模型两分片 33.740 GiB（目录 34.59 GiB 含 mmproj），不能进 15.984 GiB VRAM；**不存在“11GiB host MoE cache”**——`--moe-cache-mib 11000` 是 **GPU VRAM 上缓存 CPU 侧专家**的 10.742 GiB（P0 help 实测）；host 侧是 L0–L39 专家 19.922 GiB 的 mmap/页缓存 tier。新引擎必须显式建模 **GPU expert cache（默认 10.742 GiB，可调）+ host expert tier 19.922 GiB + PCIe 上传/预取**，而不是把 11GiB 当成 host 缓存。
- P0 停服后空闲 VRAM 15.493 GiB（15.984−0.491 桌面）；旧 llama-server 运行时 14.263 GiB（fdinfo）；新引擎还要放 SSM state/workspace，必须 P1 实测闭合；放不下时先下调 GPU expert cache（<10.742 GiB 降低命中）、KV/上下文、batch 或并发。
- KV 只覆盖 10 个全注意力层（L3,7,…,39）+ L40，8K/F16 未压缩上界约 176 MiB；**SSM 层 30 个的 recurrent/conv state 与 hyper-connection/indexer 状态另计**（P1 按模型插件计算，不编造字节数），两者都进 `kv_ssm_hbm_pool` 与 NexusDB 逻辑页/状态表；MTP tentative 槽/state checkpoint 计入峰值。
- `Q8_0/F16` 35B 不在 16GB 预算内；主力量化是 Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL（UD-Q4_K_XL），PLE 大表为 IQ4_NL（每次启动从 GGUF 原始 10.729 GiB 经 `ple` crate 临时转换为 v1 图像 ≈19.07 GiB；**不保留资产**；mmap 后 unlink 仍占 NVMe 页到停机/映射释放，按需 mmap 不常驻 RAM）。
- **PLE 运行期转换预算（v0.5）**：每次启动/模型加载读 GGUF 10.729 GiB 并写临时 ≈19.07 GiB（v1 stride padding；P1 实测转换耗时与 NVMe 吞吐）；临时目录必须放 NVMe（`runtime_root/tmp/ple/`），**不能放 `/tmp` tmpfs**（否则占 ~19 GiB RAM）；转换→校验→mmap→unlink 后目录项消失但当次运行仍占约 19.07 GiB 磁盘页；崩溃/失败由启动清扫与 txid 清理；回滚需重新转换（无秒切）；**不进 weights root/清单 pin/GC/备份**。
- 当前 `ulimit -l = 8192 kB (8MiB)` / nofile 1024：pinned staging + shm/registered/ROCm 锁页总量 ≤8MiB；host 专家 tier/PLE 页缓存是普通页缓存/mmap（不受 memlock 约束）；若用户授权 systemd `LimitMEMLOCK` 提高，可再扩大 pinned，但必须重测并写部署配置。

### 4.8 PLE 表：运行期从 GGUF 临时转换的 NexusDB `.ple` v1 图像

**决定（v0.5）**：PLE 表**不保存为长期资产**。每次启动/模型加载时，从只读 GGUF 的 `per_layer_token_embd.weight [128,160003584]`（IQ4_NL）经 NexusDB `ple` crate importer/`PleBuilder` 转成**临时 `.ple` v1 图像**，仅供当次运行只读 mmap/PLE table 映射与 CPU lookup，随后 unlink 并随映射释放；**不另造 PLE loader**。以下格式/API 基于只读核对 `NexusDB@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`（§9.4 [I4]）；Qwen4 PLE 事实基于 P0 解析（§9.4 [I5]）；能力缺口见 §10.6。

#### 4.8.1 已有格式与 API（只读核对，不是性能承诺）

- **`.ple` v1 文件**：128B header + padding 到 `DATA_OFFSET = 4096`；token-major、固定 stride `align64(layers × layer_bytes)`；layer 行 `layer_bytes` 无内部 padding；寻址 `4096 + token*stride + layer*layer_bytes`；无 per-row 索引/校验（热路径直接算术偏移）；文件长度必须精确等于 `4096 + rows*stride`。
- **dense/blocked**：dense scalar 支持 F16/BF16/F32/F8_E4M3/I8；blocked 保留 ggml block 原始字节，含 **IQ4_NL(32/18)**、Q4_K(256/144)、Q5_K(256/176)、Q6_K(256/210)、Q8_0(32/34) 等（`dim % block_elems == 0`）；header CRC32C + 可选 data CRC32C；`PleBuilder` 流式写临时文件 + fsync + 原子 rename，峰值内存 O(1)；格式仍要求不可原地 truncate/覆盖（mmap 期间截断会 SIGBUS）。
- **`PleImage`**：只读 mmap（`MAP_SHARED`）、`MAP_POPULATE`/hugepages/best-effort mlock；`token`/`layer`/`prefetch_token(s)`/`warmup`/`verify_data_crc`/`is_locked`；`generation()` 为调用方定义版本计数器；`PleBuilder`/importers（GGUF、safetensors）与 `ple_tool inspect|pack`。
- **v1 约束**：一个 `.ple` 文件内所有 PLE layer 必须共享同一 `RowLayout`（混合布局被拒绝）；现有 `pack` CLI 为单输入文件 + `--pattern 'blk.{layer}.ple.weight' [--layers N] [--dim N] [--rows N] [--vocab N]`，且 `--layers N` 要求 layer N 的张量不存在（部分层子集被拒）。Qwen4 PLE 是单张量 `per_layer_token_embd.weight [128,160003584]`（非 `blk.{layer}...` 命名），**运行期直接从该单张量转换需要 importer/CLI 支持单张量选择或包装（P1 实测/实现，§10.6 G-PLE-02）**，不得为此在 Shallow Infra 内另写 loader。
- **现状/边界**：`crates/ple` 是 NexusDB 仓库内独立 crate（`ple` v0.1.0，`publish=false`）；根 `nexusdb` crate 目前未依赖/未 re-export 它（§10.6 G-PLE-05 需重导出/热接口）。v0.5 不再要求持久 PLE catalog/namespace/manifest pin（见 G-PLE-04 调整）。

#### 4.8.2 Qwen4 PLE 运行期转换与临时文件生命周期（P0 已解析；P1 实测）

- P0 确认（[I5]）：`per_layer_token_embd.weight [128, 160003584]` IQ4_NL，分片2 独占 10.729 GiB（20.48B 参数）；metadata：`embedding_length_per_layer_input=128`、`ngram_size=3`、`heads_per_ngram=8`、`ple.layers=[1]`、16 个 head、每 head vocab≈10,000,019–10,000,189（`head_offsets` 0..~150M）。`mmproj-BF16.gguf` 与 PLE 无关（vision 禁用）。
- **`.ple` 维度映射（按 v1 规则计算，P1 实测转换校验）**：layers=1、dim=128、rows=160,003,584、layout=Blocked IQ4_NL(32 elems/18 bytes)；`layer_bytes = (128/32)×18 = 72 B`；`stride = align64(1×72) = 128 B`；文件大小 = `4096 + 160003584×128 = 20,480,462,848 B ≈ 19.07 GiB`（**比原始 10.729 GiB 多约 8.34 GiB 的 token-tail padding**）。
- **转换流程（每次启动/模型加载）**：
  1. 在 `runtime_root/tmp/ple/<txid>/` 创建本次转换目录（NVMe 文件系统；**禁止用 `/tmp` tmpfs**、**禁止写入 weights root**）；启动时先清理无活跃 owner 的旧 txid 残留。
  2. 从 GGUF 只读 mmap/解析出的 `per_layer_token_embd.weight` 源范围，经 NexusDB `ple` crate 的 importer/`PleBuilder` 流式写出临时 `.ple` v1（O(1) 内存）；不修改原 GGUF。
  3. 校验：header CRC32C（可选 `verify_data_crc`）、magic/version=1、layers=1/rows=160003584/dim=128/IQ4_NL 32/18/layer_bytes=72/stride=128、文件长度精确 20,480,462,848、以及源 shard digest/tensor offset/shape/type 与 manifest 记录一致；**临时图像内容不写入 manifest、不需要持久 digest**。
  4. `PleImage::open(path, opts)` 只读 mmap（`MAP_SHARED`；`MAP_POPULATE`/hugepages/best-effort mlock 按 crate；`ulimit -l=8MiB` 下不整表 mlock）；映射成功后**立即 `unlink` 临时文件路径**（最佳努力）。Linux 语义：unlink 只移除目录项，inode/磁盘页仍保留到最后一个映射（和 fd）关闭；因此**当次运行仍占约 19.07 GiB NVMe 磁盘页**，进程退出/崩溃/映射全部释放后空间才回收，但 `tmp/ple/` 下不再有可见文件。
  5. 记录运行期 mapping epoch（`model_slot generation + manifest_digest + conversion_txid + mapping_id`）；旧的/被拒请求按引用计数释放映射；**回滚或重启后必须重新转换（不保留跨重启资产，不秒切）**。
  6. 失败/取消/超时：中止转换并 unlink/删除 `tmp/ple/<txid>/`，释放已分配 GPU/store 资源；若在 unlink 前崩溃（SIGKILL 等），陈旧临时文件留在 `tmp/ple/`，下次启动清扫（按 txid/owner 过期判定），不假设自动消失。
- **预算与启动代价**：转换每次启动读 10.729 GiB 源张量并写 ≈19.07 GiB 临时图像（NVMe 读写+CPU），启动时间、峰值 NVMe 余量与转换期间（可能短暂同时存在 builder 临时文件+最终文件）需 P1 实测；运行时（映射存活）约 19.07 GiB 磁盘页占用计入 NVMe 216 GiB 预算；若空间不足则加载前失败（`PLE_TEMP_DISK_INSUFFICIENT`）。
- **manifest 不记持久 `.ple`**：manifest 只记录来源张量/转换规格（层数、dim、rows、quant、expected_bytes、convert_via、temp_dir）；不写 `.ple` 文件路径/sha256/image digest/generation/manifest pin；不进入 weights root、不做备份/GC；不同启动生成的临时文件不需要字节级可复现摘要比对（只保证按同一 GGUF/相同 crate 版本转换规格一致；P1 可记录转换器版本与校验结果到运行日志/指标，不落 manifest pin）。

#### 4.8.3 运行时映射、寻址与放置

- 模型加载时由 `ple` crate `PleImage::open` 只读 mmap 本次临时 `.ple`（随后 unlink；映射有效期内可正常 `token/layer/prefetch`）；不把整表读入匿名内存/不整表 mlock；`PleImage::warmup()`/`prefetch_token(s)` 在加载/层边界按模型插件策略调用，不逐 token syscall；预取频率/工作集由 P1 实测。
- **CPU/host lookup**：P0 语义下模型插件/CPU 按 `ngram_size=3`、`heads_per_ngram=8`、16 heads、`head_offsets` 做 ngram→row id 映射，经 `PleImage::token/layer` 取 IQ4_NL 行（blocked 字节在 ple crate 中**不解码**），按模型插件定义完成 IQ4_NL 行解码/组合，只把结果（小 hidden 向量或所需块）经 pinned staging 送入 GPU 图（`HOST_EMBED_LOOKUP`）；**不把整表放 GPU，也不在 engine 内解析 `.ple` header/字节布局**。
- **运行期映射 pin/释放**：每个在途请求/图执行持运行期 mapping pin（mapping epoch/id）；旧请求继续用旧映射；active 切换 = 新 manifest digest → 新转换/新映射，旧 generation 引用归零后 drop 映射（最后一个映射关闭释放 unlinked inode 的磁盘页）；**无持久 `ple_image_digest`/manifest pin/GC**；崩溃后 OS 释放映射，tmp 残留由下次启动清扫。
- **失败处理**：GGUF 源张量缺失/shape/type 不符、转换失败、CRC/layout/大小不符、临时盘不足 → 加载在 GPU 分配前失败（`PLE_IMAGE_INVALID`/`PLE_LAYOUT_UNSUPPORTED`/`PLE_CONVERT_FAILED`/`PLE_TEMP_DISK_INSUFFICIENT`）；不静默改用其他张量/自研读取、不回退到 weights root 中找 `.ple`（不存在长期资产）。
- **重导出/热接口（P1）**：运行时只经 `ple` crate（或 §10.6 G-PLE-05 重导出的 `nexusdb::ple` / PLE table handle）读取；持久 PLE catalog/namespace/跨重启原子版本切换/GC（原 G-PLE-04）因无持久资产**不需要/可后置**；运行期轻量 table 注册可由 `ple` crate + engine runtime registry 承担（§10.6）。


---

## 5. KV / SSM 状态缓存管理（嵌入式 NexusDB）

> **决定（v0.4；v0.5 明确本地实现归属与边界）**：KV cache 与 Qwen4 的 SSM 递归状态缓存均由**嵌入式 NexusDB** 统一承载逻辑页/状态表、prefix 索引、驱逐/LRU、配额、持久化/快照/offload 与页存储；**实际 attention KV 读写与 SSM state 更新仍在 GPU HBM**（backend HBM KV/state 池与 kernel），NexusDB 不进入 kernel 热循环。NexusDB 以 Rust crate 嵌入 `shallow-infra-engine`（`engine` 主组、主宿主进程），**不跨进程 RPC**；热路径禁止每 token SQL/RESP/JSON、per-token WAL fsync、无谓 `Vec<u8>` 拷贝。**NexusDB 属用户自有项目，能力缺口在 §10 的本地分支/worktree 实现/验收（固定基线 `main@2263b60...`；不 fork；push/merge main 需用户同意）；GPU expert cache/host tier/CPU 预测 sidecar 不进 NexusDB。** Qwen4 P0 解析见 §3.3（[I5]）。
>
> **Qwen4 范围（P0 校准）**：只有 10 个全注意力层（L3,7,…,39）+ L40 MTP 层有 paged KV（2 KV heads × 256 dim，F16，8K 未压缩上界 ≈176 MiB）；**30 个 SSM/递归层每序列有 recurrent/conv state（+ hyper-connection/indexer 状态）**，不是 KV、不能按 token 截断；SSM state 大小/布局由模型插件 P1 计算，本文不编造字节数。两者统一经 NexusDB 逻辑表/页管理（KV 块页 + SSM 状态页），HBM 侧分 KV pool 与 state pool。

### 5.1 所有权与不变量

- **逻辑所有权在嵌入式 NexusDB（经 `shallow-infra-kv`/`shallow-infra-store` 适配层）**：KV 逻辑页/块表（仅全注意力层 + L40）、SSM state 逻辑页/状态代（30 层）、prefix hash 索引、块/状态状态与 lease/refcount、LRU/驱逐策略状态、每模型/租户配额计数、快照/offload 位置与 generation。**不是 engine 私有 HashMap 旁路**（缺失的 NexusDB 语义见 §10，不得以旁路替代验收）。
- **物理热数据在 GPU HBM**：backend 启动/模型加载时按 `KvLayoutDesc`/`StateLayoutDesc` 预分配 HBM KV pool（F16，10+1 层）与 HBM state pool（SSM/conv 等）；attention/SSM kernel 直接读写 HBM 中的 KV/state；GPU 侧 block table 由 KV 管理器从 NexusDB 逻辑映射解析后每 step 组装 H2D。
- **进程/地址空间边界**：NexusDB、KV/SSM 管理器与 backend 都在 `engine` 主组、主宿主进程内（standalone 进程或 embedded kernel-public 服务）；**NexusDB 不是插件组**、不跨进程、不走 shm/RPC/Clevis HostApi；aux worker 不访问 KV/SSM store。
- **数据隔离边界**：逻辑命名空间至少按 `(tenant/vkernel, model_digest, kv_layout_version/state_layout_version)` 隔离；跨模型/布局/层重配摘要**绝不共享**；KV/SSM 不进 Clevis 逻辑表/DB/JSON，默认不进 weights root（NexusDB store 在 `services/shallow-infra/store/`）。
- **写入/提交时序**：GPU kernel 在 HBM 写 active KV/更新 SSM state；NexusDB 元数据在 **step/块边界**批更新/提交（分配、预留、lease、prefix 插入、释放），**不在每 token 调 NexusDB**；step 完成事件前块/状态受 ACTIVE/lease 保护，不得复用/驱逐；step 失败整请求失败并回滚 metadata/lease，半写块不进 prefix。
- **持久化默认**：P1 的 KV/SSM 是运行时数据，默认非持久/可丢弃（ephemeral/relaxed；§5.4/§10.4），不做每 token 或每 step fsync；P2 的 offload/prefix 复用与 P3 快照/持久化按门推进，默认关闭或显式配置。
- **边界（v0.5 明确）**：嵌入式 NexusDB 只承载 **KV/SSM 逻辑页/状态表/prefix/配额/持久化/offload** 与 **PLE 运行期表映射（临时 `.ple`，无持久 catalog）**；**GPU expert cache、host expert tier、CPU 专家预测 sidecar、槽位/预取状态均不进入 NexusDB**（backend/engine 运行时结构，重启重建，不写 `store/`、不进 Clevis）。
- **MTP 不变量**：序列 `committed_len` 与 `tentative_len`（K≤3，verify 位置≤K+1）；tentative 用 NexusDB savepoint/reservation + 独立预留 KV 块/COW 尾块 + **SSM state checkpoint/独立 state 槽**；仅验证接受后 commit 为正式 KV/state 并输出 token；被拒 rollback 释放/作废 tentative 块并**恢复 verify 前的 SSM state**，不进入 prefix 索引/cache；取消/失败丢弃全部 tentative（§5.8）。

### 5.2 NexusDB 逻辑页/状态表、HBM 活跃池与 block table

- **两级结构**：
  - **KV（仅 10 个全注意力层 L3,7,…,39 + L40）**：逻辑 KV block = 16 tokens；每逻辑块每层有 K/V 两页（页内容由 `KvLayoutDesc` 定义：GQA 2 KV heads × 16 tokens × 256 dim × FP16，单侧 16 KiB、K/V 合计 32 KiB/层/块）；8192 上下文每序列 512 块/层；NexusDB 固定页/PageClass 存储 KV 块字节（offload/缓存/snapshot 时）与元数据；具体页大小由 P1 结合 `KvLayoutDesc` 与 NexusDB 公开 page_size（4/8/16/32 KiB）冻结（G-KV-01）。
  - **SSM state（30 个 SSM/递归层）**：每序列每层一个逻辑 state 页组（recurrent state/conv state/必要 hyper-connection/indexer 状态；布局/大小由模型插件 P1 定义到 `StateLayoutDesc`）；不是 token-paged，按 `(seq_id, layer, state_generation)` 管理；MTP tentative 用额外 state 槽/COW 页保存 checkpoint。
  - **逻辑映射键（建议，G-LC-01/G-LC-02）**：KV 用 `(tenant/vkernel, model_digest, kv_layout_version, layer, block_id) → PageRef`；SSM 用 `(tenant/vkernel, model_digest, state_layout_version, seq_id, layer, state_generation) → PageRef`；序列层面维护 block table（`seq_id + logical_pos → block_id`）与 state generation 指针；GPU 执行用 `block_id/state_slot → hbm_slot`（backend `HbmPool` lease 表）。
- **HBM 活跃池**：`kv_hbm_pool`（10+1 层 KV slab）与 `state_hbm_pool`（30 层 state 槽）分离；`total_hbm_blocks`/state 槽数启动后固定（8K 单 slot 基线 + MTP tentative + 小 batch 余量）；HBM arena 的分配/释放由 backend `HbmPool` 执行，NexusDB 通过 lease/handle 记录占用与 generation。
- **块/状态状态**：`FREE → ACTIVE（被序列引用/lease） → CACHED（满块可前缀命中；可仍在 HBM 或已 offload 到 NexusDB 页存储） → EVICTING/FREE`；refcount/lease/cached 标志与 generation 在 NexusDB（或页 API lease）中维护；活跃块/活跃 state（refcount>0/lease 持有）绝不驱逐。
- **每序列 block table / state table**：KV 逻辑位置 → logical block_id →（按需）hbm_slot；最后一块可部分填充（仅最后一块可写，`num_filled_tokens`）；SSM 每序列每层 state generation 指向 HBM state 槽/页。
- **设备侧 block table**：每 step 把活跃序列的 `hbm_slot` 数组拼成连续 `int32` 数组经 pinned staging 异步 H2D；kernel 只读设备 block table（不逐块回调）。大小估算同前（batch 64 × max_blocks 512 × 4B ≈ 128 KiB/step，P2 trace 校准；Qwen4 8K 单 slot 小得多）。
- **prefill/decode 共用同一 HBM paged KV 布局**，不做 prefill→decode 转换；SSM 层按 token 序列递推更新 state（prefill 逐 token/分块，decode 单步）。
- **页 API 使用方式（P1 目标）**：KV/SSM 管理器经 NexusDB 低层固定大小页/块 API 分配/获取 lease/借出页视图/批量读写/回收（§10.2）；禁止把 `Table::get/set`（返回 `Vec<u8>`、内部 `[tag][payload]`、BTree 键空间）直接用在 per-step/per-token KV/SSM 热路径。若 NexusDB 页 API 在 P1 前不可用，逐项阻塞见 §10.9（不能用 Vec 路径冒充低开销热路径）。

### 5.3 Prefix caching：哈希、COW、fork（NexusDB 索引）

**链式前缀哈希**：

```text
block_hash = BLAKE3(
    domain = "shallow-infra-kv-v1"
    || model_manifest_digest
    || kv_layout_version
    || state_layout_version
    || rope_context_digest
    || token_ids[16]          // 仅满块；按顺序序列化
    || parent_block_hash       // 前一个满块的 hash；首块用固定 IV
)
```

- 只有**已提交（committed）的满块**进入 prefix cache；未满尾块与 MTP tentative 块不能共享命中，也不能写入 CACHED 池；rollback 后 NexusDB 元数据/哈希索引不得留下被拒位置（savepoint/原子批写保证）。
- 命中校验：索引项同时保存完整 16 个 token ID，命中后逐 token 比较，防哈希碰撞/误用；不一致视为 miss（必要时报错/重建，不共享）。
- 查找：请求 prefill 前把 prompt 按 16 token 分块，从首块沿父 hash 逐块查找；命中块增加 lease/refcount 并填 block table；只复用完整前缀（遇 miss 后续不查）。
- 插入/合并：prefill 完成且块满后原子插入/合并；已有同 hash 块则复用并释放重复块；满缓存块不可变；未满共享尾块写时复制。
- **SSM state 与 prefix**：SSM 递归状态不可按 token 块直接哈希复用；首版只对 KV 满块做 prefix cache，SSM state 随序列/请求生命周期管理；若 P2 要做 SSM 状态复用/分支，必须显式以 committed 边界 state 快照 + model/state_layout/rope 摘要为键，默认关闭并单独验收（不把 SSM state 混入 KV block hash）。
- **引用计数/lease**：活跃序列引用 +1；请求完成/取消 -1；refcount 0 的满块保留在 CACHED 池供复用直到 LRU 驱逐；活跃块（refcount>0/lease）绝不驱逐。
- **COW/fork**：已满 CACHED 块不可变、永不追加，多序列可共享同一满块而无需复制；只有**未满尾块**可能被多序列共享（fork 后），首次追加前分配新块并拷贝旧尾块（GPU-to-GPU 或 kernel 读旧写新），更新 block table、释放旧引用；fork（并行采样/beam/会话分支）克隆 block table 并增加满块引用；SSM 状态的 fork/回滚必须复制/COW state 槽（不能只复制指针后原地更新），首版不做 beam API 但 KV/state 层支持 fork/COW/checkpoint。
- **LRU**：CACHED 且 refcount 0 的块入 LRU 链（NexusDB 侧索引/状态）；命中/创建时更新；驱逐从最久未用开始，移除哈希表项并回 free list/页回收；统计命中率/驱逐数/COW 次数。
- **快照/offload（P2/P3）**：NexusDB 负责 COW 快照/页存储/offload；P1 仅逻辑索引与 HBM 活跃数据，默认不持久化。

### 5.4 驱逐、配额、offload 与抢占

- **预算**：`kv_ssm_hbm_bytes`（HBM KV pool + state pool）与 `kv_store_bytes`（NexusDB store 配额）分开；模型加载时按 8K/F16 KV 上界 ≈176 MiB + SSM state（P1 计算）+ MTP tentative + 小 batch 定 HBM 池；与 GPU 非 MoE 2.574 + L40 0.516 + GPU expert cache 10.742 + workspace 一起满足 §4.7 的 15.493 GiB 可用上限。**本机 16GB 很紧**；默认保守（单 slot/小 batch），不得照搬大显存配置。
- **配额**：全局 free HBM 低水位（例如保留 5–10% 给在途 decode；实测调）；每请求 `max_context_len`/`max_blocks_per_request`（超过拒绝或按 API 显式截断，不静默）；每 v-kernel/tenant KV/state 块/字节上限（NexusDB namespace/quota，G-LC-03）与并发序列上限；超限明确错误（`KV_PRESSURE`/429/503+retry-after）。
- **驱逐顺序**：优先 NexusDB LRU 驱逐 CACHED 块（refcount=0）；仍不足则 MVP **不抢占正在 decode 的活跃序列**（避免重算抖动/尾延迟不可控），新请求排队/返回 `KV_PRESSURE`；P2 可选抢占（释放块/恢复 state checkpoint→重排队→重算，记录 preemption 次数/重算 token）。
- **Offload（P2，默认关/按配置）**：冷 CACHED 块可写入 NexusDB 页存储（host 页缓存→NVMe），回收 HBM 槽；prefix 命中时异步 prefetch 经 pinned staging 回 HBM（G-KV-05/G-IO-*）；需实测 PCIe/页缓存收益，P1 不做（首版无 CPU swap/无磁盘 KV 持久化）。
- **快照/持久化（P3，默认关）**：NexusDB COW snapshot/原子切换；默认运行时 KV/SSM 可丢弃；任何持久化必须显式配置/配额/容量检查，不每 token 写。
- **背压**：NexusDB pressure/配额水位 + HBM free 水位；低水位时停 prefill/排队；不接纳后 OOM。

### 5.5 KV 量化取舍

- **首版不做 KV 量化，统一 FP16 KV + FP32 softmax/attention 累加**。原因：gfx906 没有原生 FP8；INT8 KV 需要 per-head/per-block scale 布局、attention 反量化 kernel、精度回归；首版应先稳定 FP16 路径与带宽/占用率；P0 显示 KV 本身未压缩上界仅 ~176 MiB@8K（11 层），**当前预算压力主要在 GPU expert cache/SSM state/workspace，不在 KV 量化**。
- 若后续（P5 或明确内存需求）引入：优先评估 INT8 KV（per-head/per-block scale），scale 纳入 `KvLayoutDesc` 并提升 `kv_layout_version`/prefix hash/NexusDB 页 page class；评估长上下文精度/反量化开销/GQA 交互；不做 FP8 KV；量化 KV 不改变“KV 不进 Clevis”的边界。
- **400K 长上下文（v0.6 新增，候选、默认关）**：主 KV 放 host RAM、**indexer key cache** 常驻 HBM 并优先评估 INT8/FP8 量化（与主 KV 量化分开，见 §5.9）；首版 8K/F16 口径不变。

### 5.6 与连续批调度器/后端的协作时序

```text
调度器选中本 step 的序列集合 S（混合 prefill chunk + decode）
  → KV/SSM 管理器经嵌入式 NexusDB 低层 API：批量解析/分配/预留（固定页/lease；必要时 COW/savepoint）→ 更新逻辑 KV block table / SSM state 代
  → 解析 logical block/state → HBM slot（backend HbmPool lease），组装 StepParams：seq_meta、token_ids、positions、block_table_dev、logits rows
  → 异步 H2D block table/位置/输入 token（一个事件）
  → backend.execute_step(plan, step_params, compute_stream)
       - 全注意力层 kernel 直接读写 HBM 中 paged KV；SSM 层 kernel 读写 HBM state pool
       - NexusDB 不在 kernel 循环内
  → 完成后事件：
       - 成功：NexusDB 批量原子提交（新块生效/满块 prefix 插入/释放 COW 旧 lease/tentative commit）；HBM slot 状态/refcount 更新
       - 失败/取消：回滚 tentative/释放 lease（不把半写块入 prefix；SSM 恢复 checkpoint）
  → D2H logits（仅需要的行）→ CPU 采样 → 追加 token/SSE 输出
  → 序列结束/取消：NexusDB 释放活跃引用/block table/state lease（满块留 CACHED/LRU），回收 HBM slot/state 槽
```

- **NexusDB 调用只在 step/块边界**，按 batch 合并；per-token 循环内零 NexusDB 调用、零 WAL fsync、零 JSON/SQL/RESP。
- **Per-step 元数据调用数有界**：O(活跃序列 + 新块数) 且尽量合并为批量调用；在 P1/P2 trace 中记录 host 元数据时间占比（目标不成为 decode 瓶颈；初始门槛参考 §10 验收）。
- **Prefill chunk**：每次最多 `prefill_chunk_tokens`（可配置，如 512/1024）；chunk 内按位置写 KV、更新 SSM state；chunk 间可插 decode 步避免饿死（P2 chunked prefill；P1 可先整段 prefill 但限制最大 prompt）。
- **Decode 步**：每个活跃序列 1 个 token；写 KV 位置=当前上下文长度；读该序列所有 KV 块 K/V；SSM 层单步更新 state；GQA 复用。
- **失败/取消**：step 失败整请求 `FAILED` 并释放所有块/state lease（含 CACHED 引用）；不能把可能半写的块放入缓存；取消发生在 step 后采样前仍释放引用，不再写新 token。
- **提交顺序**：先完成 GPU 写 KV/state，再由同一完成事件确认；确认前块/状态不能被其他请求复用/驱逐（refcount/ACTIVE/lease 保护）；成功后满块才入 prefix cache。

### 5.7 与 Clevis 的边界

| KV/SSM 相关项 | 位置 | 是否进 Clevis |
| --- | --- | --- |
| KV 逻辑页/块表、SSM state 逻辑页/代、prefix 索引、配额/快照元数据 | 嵌入式 NexusDB `data_dir`：`<data_dir>/services/shallow-infra/store/`（主引擎独占、单实例锁；P1 默认运行时非持久） | 否（Clevis 不打开/不扫描/不当作 blob） |
| KV/SSM 活跃张量、HBM KV pool/state pool、设备 block table | GPU HBM（主引擎 backend `HbmPool`） | 否 |
| KV/SSM 预算、每模型默认上下文/并发/驱逐策略/GPU expert cache 档位 | 控制插件逻辑表（小配置）→ 管理接口下发引擎 | 配置可进；运行时状态不进 |
| KV/SSM 使用率、prefix 命中、驱逐/COW、offload、NexusDB 延迟/页缓存/WAL 队列 | `shallow-infra` Prometheus `/metrics`；Clevis 只取低频聚合快照 | 不逐块/逐请求写 DB |
| KV/SSM 快照/持久化 | NexusDB store（默认关，P3 可选）；不写 Clevis 逻辑表/DB | 否 |
| KV/SSM 跨插件组 | 首版不跨进程；只在 `engine` 主组/主宿主 + 嵌入式 NexusDB | 否 |
| PLE 运行期临时 `.ple` 图像/映射 | `services/shallow-infra/tmp/ple/<txid>/`（NVMe；每次启动从 GGUF 经 `ple` crate 临时转换，校验后只读 mmap 并立即 unlink；不写 weights root、无持久资产；manifest 只记转换规格） | 否（转换规格小文本可进逻辑表；文件/映射不进 Clevis） |
| GPU expert cache / host expert tier / CPU 预测 sidecar / 槽位与预取状态 | GPU HBM / 主机内存 / 主机匿名内存（engine/backend 运行时；非持久化；预测器不占显存） | 否（不进 store/Clevis/NexusDB） |
| Clevis P4 `nexusdb` kernel 数据面 | 独立实例/data_dir/所有权，不共享（§10.8） | 否 |

### 5.8 MTP 的 tentative 预留、提交与回滚（NexusDB 事务 + SSM 状态 checkpoint）

- **预留**：verify 前 `reserve_tentative(seq, k)` 经 NexusDB 获取 tentative KV 块（仅全注意力层，独立/COW 尾块，不与共享前缀混写）+ HBM KV slot 租约 + **30 个 SSM 层的 state checkpoint（HBM 独立 state 槽/COW 页保存 verify 前 committed state）** + savepoint/原子批次；返回 tentative token 槽；不写 prefix 索引。
- **写入**：verify forward 在 HBM 的 tentative KV 槽写 K/V（GPU kernel 正常写；不经过 NexusDB 数据面），SSM 层在 tentative state 槽推进（不改 committed state 槽）；尚未提交。
- **提交**：接受 `accepted_len`（含 bonus）后，NexusDB 单次原子批写/savepoint commit 更新 block table/块状态、refcount/lease、prefix 索引（仅 full committed 块）、发布新 SSM state generation 并释放被拒槽；commit 不得要求 per-token fsync（默认 relaxed/ephemeral）；Strict 模式下也只批提交 fsync，非每 token。
- **回滚**：`rollback(seq, new_len)` 回到 savepoint/丢弃 tentative 块与槽，释放 HBM KV slot 租约，**恢复 SSM state checkpoint（丢弃 tentative state 槽）**；NexusDB 中不残留哈希/页引用；被拒位置绝不进入 prefix cache；取消/失败同样丢弃全部 tentative。
- **Gaps**：需要原子批写/savepoint/rollback/页租约（§10.4 G-TX-03/04、§10.2）；缺失时 P1 正确性验收阻塞，不得用无回滚保证的 Table `set_many`（per-item 非原子）替代；临时只能单线程锁+应用层 undo 原型（不满足并发/故障验收）。

### 5.9 长上下文（400K）KV 分层与 MSA2 / MFlashKV 借鉴（v0.6 新增；P2/P3 候选，默认关）

> **边界**：首版 8K/F16 基线（11 层 KV 上界 ≈176 MiB，全在 HBM）不变。本节只针对 400K 长上下文 / 多会话 KV 压力；**用户明确不压榨 SSD、不做 MFlashKV 的 SSD 级全量 KV**，第二级只用本机 60GiB host RAM。**不修改现有 Qwen4-35B-A3B-UD-Q4_K_XL 权重、不重训**——可借的是 MSA2/MFlashKV 的系统侧思路；模型结构侧（shared-KV MQA、学习式 index 压缩、2 层 lookahead）需改结构并续训，不能免费套到现有 checkpoint。参考：MiniMax-M4 技术报告（arXiv:2612.11484）、MFlashKV（arXiv:2612.09588）、InfoQ 报道《从 2.74 万亿参数到 4 KiB》（§9.3 [P6]）；仅作架构借鉴，不纳入承诺/验收。

#### 5.9.1 先澄清 Qwen4 的“全注意力层”与稀疏（防止误读）
- Qwen4 41 层 = **30 个 SSM/递归层（无增长型 KV cache，仅固定 state） + 10 个“全注意力层”（L3,7,…,39，每 4 层 1 个）+ L40 MTP**。**“全注意力层”是相对 SSM 层的分类名**（做 softmax attention、有 KV cache），不等于“对全部历史 K/V 做 dense attention”。这 10 层在 Qwen4 里**本身就是块稀疏注意力**：每层每个 query 用 index query 对全部历史块的 **index key cache 全扫打分**（indexer：`head_count=4`、`key_length=128`、`top_k=2048`），取 top-k token（若 16 token/块则约 128 块）后，**只对选中块的完整 K/V 做精确 attention**；主 K/V 不全扫、不全读。
- **稀疏注意力只降低“每步读取/计算的主 KV 量”**（400K 下每层每 query ≤2048×2 KiB=4 MiB，11 层 ≤44 MiB/token），**不自动决定 KV 在哪儿分配**：8K 基线时全量 KV ≈176 MiB 就全部放 HBM；400K 时若不额外做分页/host 分层，全量主 KV ≈8.39 GiB 仍会按上下文分配、16GB 卡放不下。要让主 KV“不全部拽进显存”，必须靠系统的 HBM–host RAM 两级放置（本节），并把 index key cache 单独对待。
- **indexer key cache 反而是 400K 下更硬的瓶颈**：全扫意味着每个 token 每层都要把全部历史 index key 读一遍，所以它应常驻 HBM（先量化再谈省），而不是和主 KV 一起放 host。

#### 5.9.2 容量与带宽账（粗估；P1 按 qwen4exp 图语义核实）
| 项 | 计算 | 8K | 400K（按 400,000 token） |
| --- | --- | --- | --- |
| 主 KV（10 全注意力层 + L40） | 2 KV heads×256 dim×K/V×2 B = 2 KiB/token/层；11 层≈22 KiB/token（10 层 20 KiB/token） | ≈176 MiB 上界 | **≈8.39 GiB**（10 层≈7.63 GiB） |
| 单层 16-token 块 K+V | 16×2 KiB = 32 KiB（K 16 KiB + V 16 KiB；4 KiB 对齐） | 512 块/层 | 25,000 块/层 |
| indexer key cache（4 heads×128 dim×F16 = 1 KiB/token/层；11 层≈11 KiB/token） | 400,000×11 KiB | ≈4.1 MiB | **≈4.2 GiB（F16）**；FP8≈2.1 GiB；INT8≈1.05 GiB |
| 每 token 全扫 indexer key 带宽 | 4.2 GiB/token×40 tok/s | 可忽略 | **≈168 GiB/s（≈180 GB/s，≈MI50 实测 HBM read 837.62 GB/s 的 21%）** |
| top_k=2048 主 KV 读取上界/层/token | 2048×2 KiB = 4 MiB；11 层 44 MiB/token；40 tok/s≈1.76 GB/s | — | 热块复用后实际增量更小 |

- **预算冲突**：400K 时主 KV 8.39 GiB 已超出 15.493 GiB 可用显存的承受范围（还要非 MoE 2.574 GiB + L40 0.516 GiB + GPU expert cache + SSM state/workspace），必须放 host RAM；若 indexer key 常驻 HBM，即使 INT8（≈1.05 GiB）也要从默认 10.742 GiB GPU expert cache 或其他池切预算，P1/P2 必须显式闭合，不得静默超配。
- **口径说明**：上述 indexer 字节数是按 metadata（`attention.indexer` head_count=4/key_length=128）粗估；Qwen4 是否还有 block 级 max 归约/共享、是否 16 token/块，均以 P1 对照模型插件图语义为准；不得把粗估当实测。

#### 5.9.3 两级 KV 布局（HBM–host RAM；不做 SSD）
1. **主 KV 放 host RAM**：400K 档位下主 KV 页 backing 在 host RAM（ephemeral/匿名、不写 NVMe 热路径）；HBM `kv_hbm_pool` 只留最近窗口（最近 N 个块/最近层）、在途 decode 所需块、热块与 MTP tentative 块。逻辑页/块表、prefix、LRU/配额/lease 仍归嵌入式 NexusDB（§5、§10）；KV 活跃张量仍由 backend HBM 池持有。
2. **整块 4 KiB 对齐搬运**：沿用 16-token 块（32 KiB/层/块，4 KiB 整数倍），host 页/搬运按整块避免读放大；`KvLayoutDesc` 冻结块布局/页 class（G-KV-01）。page 化首要目的仍是多会话/多请求状态管理（可共享 prefix、可驱逐、可 COW），不是单纯为了扩上下文。
3. **异步批量传输**：HBM↔host RAM 走 backend `PageBatchSource/Sink` + pinned staging（≤8MiB；G-IO-01/03）或 GTT 直读；GPU 驱动批量异步（`hipMemcpyAsync`/stream+event，无逐页 CPU 往返）；**`ulimit -l=8MiB` 下大块 pinned 不可行，P1 微基准 #2/#3 实测 GTT 直读 vs 小 pinned ring 的带宽/延迟**。
4. **共享精确 LRU HBM 热池（借鉴 MFlashKV）**：跨层、跨请求共享一个按 `(tenant, layer, block_id)` 记访问世代/命中计数的精确 LRU（或分段 LRU）HBM 池，不按每层固定切死；**prefill 预热**选中的块，系统提示词/共享前缀/高频块优先；仅缓存只读 committed 块（tentative 另配）；与 NexusDB prefix cache/COW lease 协同。首版单会话可先退化为每序列 LRU，但状态机/指标/接口按共享池设计。
5. **指标（§6.4）**：`kv_hbm_hot_hit_ratio`、`kv_host_read_bytes_total`、`kv_host_prefetch_bytes_total`、`kv_prefetch_hit_ratio`、`kv_demand_miss_wait_seconds`、`kv_hbm_pool_bytes`/`kv_hbm_pool_slots`、`indexer_scan_bytes_per_token`、`indexer_quant_topk_recall`（离线/实验）。

#### 5.9.4 indexer key cache：常驻 HBM + 量化优先（不改权重的最大杠杆）
- MSA2/MFlashKV 都把 index 留 HBM（只有全量主 KV 才下沉到 SSD），Qwen4 同理：index key cache 要全扫，必须常驻 HBM。
- **可做（不改权重）**：indexer key 量化——先离线测 INT8（≈1.05 GiB@400K）/FP8（≈2.1 GiB；gfx906 无原生 FP8，需软件模拟/反量化）相对 F16 的 top-k 召回（与 F16 选中块重合率、关键块漏选率）与 PPL；若可接受则同时降 HBM 占用和扫描带宽。未验证前默认 F16、400K 候选默认关。
- **不可免费做（需重训）**：MSA2 的 compressed multi-head indexer——16 个 index query heads、单个 128 维 index key head，连续 4 个 index key 学到的加权和压成 1 个，indexer 计算量/ key cache 降 4×；Qwen4 现有 indexer 不是这个结构，不能直接套。

#### 5.9.5 异步预取窗口（没有 lookahead 时的替代）
- M4 的 2 层 lookahead：第 n 层 Index Branch 用第 n−2 层注意力后、MoE 前的隐藏态 `x'_{n-2}`（有独立每层参数）提前选块，免费早 2 层；**需训练**——M4 论文中不经训练直接套使 RULER-32K 81.8→70.2，继续训练后 128K 达 99.8%。**Qwen4 固定权重没有 lookahead，选块在本层才产生。**
- Qwen4 可用窗口：全注意力层间隔 4 层（L3,7,…,39），相邻两个全注意力层之间有 **3 个 SSM 层 + MoE**。候选策略：某全注意力层选完 top-k 后，异步把 ① 上一 token 同层选中块（时间局部性）② 上一全注意力层/本层最近选块（跨层相关性）③ LRU 热块 作为**超集**预取到 HBM，用后续 3 个 SSM 层的时间重叠搬运；下一全注意力层 indexer 选完块后只补 demand miss 并计量等待。**预取只是缓存提示，正确性始终依赖本层真实 top-k**。
- 先用历史选块轨迹离线回放量命中率/搬运字节/token/demand miss 等待（P1 微基准 #10），再决定是否训练轻量块预测器或调策略；未实测前不声称能隐藏全部等待。

#### 5.9.6 明确不能免费获得（需改模型/重训；留给未来自研或续训）
| MSA2/MFlashKV 手段 | 效果 | 对现有 Qwen4-35B-A3B |
| --- | --- | --- |
| Shared-KV MQA（128 query heads 共享 1 KV head；每 token 每层只缓存 1 个 256 维共享向量且 K/V 共用；RoPE 只作用 64 维、V 用非旋转 192 维） | 主 KV 容量约为 MSA 的 1/4 | 需改层内 KV 结构并重训；Qwen4 维持 16 Q/2 KV heads（8:1 GQA） |
| compressed multi-head indexer（16 index query heads、单 128 维 index key head、4→1 学习压缩） | indexer 计算量/key cache 降 4× | 需重训；现有 Qwen4 为 4 index heads/128 维 |
| 2 层 lookahead（`x'_{n-2}`，独立参数） | 提前 2 层预取窗口 | 需训练；不训练直接套掉点（RULER-32K 81.8→70.2） |
| MFlashKV：全量 KV 放 SSD、8-bit KV 256 B/token→16 token 块=4 KiB=1 SSD page、GPU 驱动批量异步读 | 相对 Janus 吞吐 1.5–1.8×、单输出 token 延迟降 48–52% | 用户明确不做 SSD 级；只借共享 LRU HBM 热池/prefill 预热/批量异步搬运思想到 host RAM |

#### 5.9.7 阶段与门控
- **P1**：按图语义核实 indexer key cache 精确大小/布局；§3.10.2 #7（8K/F16 预算）不受本节影响；#10 做 indexer 量化离线召回/PPL 与选块轨迹回放；#2/#3 补 host↔HBM 实测。
- **P2**：可选做 NexusDB KV host-RAM 页 backing/异步预取原型（默认关）；仅当 400K 档位预算闭合且实测收益大于对 8K 基线的影响时考虑。
- **P3+**：若启用 400K 档位，必须有明确降级/错误语义（host miss 同步等待并计量、超时/配额错误，绝不静默丢块或算错）；默认首版仍是 8K/F16、KV 不量化、不 offload。
- **不做**：SSD/ NVMe 作为 KV 热路径；修改/重训现有 Qwen4 权重；把 400K 候选说成已实测收益。

## 6. 调度、推理 API 与监控

### 6.1 请求生命周期与连续批处理（continuous batching）

**请求状态**：

`QUEUED → ADMITTED → PREFILLING → DECODING → (FINISHING) → FINISHED`，异常分支 `CANCELLED` / `FAILED` / `TIMEOUT`。

- **入队/准入**：HTTP 解析/校验/认证 → tokenize（CPU）→ 计算 prompt token 数、上下文与 KV 块需求 → 检查模型/配额/上下文上限 → 入优先级队列；准入时检查 KV 水位与 token budget，避免接纳后才 OOM。
- **连续批**：调度器维护 running/waiting 集合；每个 step 动态组成一个 batch（不等待固定 batch 满，也不让整个 batch 等最慢序列结束）。P1 先支持“prefill 整段 + decode 连续批”；P2 引入 chunked prefill 与混合 prefill/decode 同 step。
- **每 step 预算**：`max_tokens_per_step`（prefill chunk 预算 + decode 序列数）、`max_seqs`、`max_prefill_chunks`；decode token 优先级高于新 prefill chunk（避免交互请求被长 prompt 阻塞），但用 aging 防止 prefill 饥饿；同一 step 内先为所有 DECODING 序列各排 1 token，再把剩余 token budget 给 PREFILLING 序列（分 chunk 推进）。
- **批次执行**：调度器选集合 → KV 分配/COW/block table → 一次 `execute_step` → 完成事件 → logits D2H/CPU 采样 → 命中 EOS/stop/max_tokens 的序列 FINISH；其余回到 DECODING；prefill 未完成的回 PREFILLING 等下一 chunk。
- **MTP 投机调度（Qwen4）**：DECODING 序列在启用 MTP 且满足条件时进入 `SPEC_DRAFT`（MTP 草稿头生成最多 K=3 个 draft）→ `SPEC_VERIFY`（目标模型一次 verify K+1 位置，`ATTENTION_VERIFY`）→ 接受/拒绝 → 提交/回滚 tentative KV → 输出已接受 token（+bonus）；被拒后缀不输出。MTP 与普通 decode 共享 step token 预算/KV 预算；MoE 下 verify batch 的专家并集/上传量纳入准入（§3.5.4）。
- **吞吐/延迟取舍**：batch 越大权重读取越省（decode 从带宽受限向计算/调度受限移动），但单请求 TPOT 可能变差、KV 压力增大；用 `max_seqs`/KV 水位/TTFT 目标做准入控制；具体默认值在 P2 用基准扫参，不先拍脑袋。
- **公平性**：按优先级 + 等待时间 aging；同一优先级 FIFO；不让长输出/长 prompt 饿死短请求；提供 `queue_time`/`prefill_time`/`decode_time` 指标。
- **失败隔离**：单请求失败/取消不影响同批其他序列（前提是 step 未触发 GPU sticky error；sticky error 则该 worker 全部失败并重启）。

### 6.2 优先级、取消、流式输出与超时

- **优先级**：至少 `interactive`（默认）>/`normal`>/`batch` 三档（具体暴露方式见 Q4）；每档有 aging 权重；优先级只影响排队与 chunk 分配，不改变模型结果；若未来多租户，按 v-kernel 配额限制低优先级滥用。
- **取消**：
  - 客户端断开 HTTP/SSE 连接 → 引擎检测后标记取消；
  - `POST /v1/requests/{id}/cancel` 或管理 API 取消；
  - 调度器在 step 之间、prefill chunk 之间检查取消标志；已发射的 GPU kernel **不能安全中断**，所以只保证“下一个 step 前停止”，prefill chunk 大小决定了取消延迟上限；
  - 取消后释放 KV 引用/块（满块可留 CACHED）、停止流、记 `cancelled` 指标；已输出 token 的 usage 按实际统计。
- **流式输出**：SSE 按 token/chunk 发送增量；仅在 CPU 采样产生稳定 token 后发送（不按 GPU step 发空包）；控制队列背压（客户端慢时限制在途已生成但未写出 token 数，避免内存涨）；最终 chunk 带 `finish_reason` 与 usage；可选 `stream_options.include_usage`。
- **停止条件**：EOS、stop 字符串/stop token、`max_tokens`、上下文上限（`max_model_len`）、取消、超时；多个 stop 序列用最小命中长度截断；输出不包含 stop 本身。
- **超时**：`queue_timeout`（排队过久 → 503/`queue_timeout`）、`first_token_timeout`（TTFT 上限，超时取消并释放）、`request_timeout`（总时长上限）；默认值可配，管理 API 可查询；GPU step 级 watchdog（如完成事件等待超过阈值 → 标 worker `POISONED` 并重启）。
- **背压**：请求队列有界；KV 水位低/等待队列满时快速返回 429/503 + `Retry-After`，不无限堆积；SSE 慢客户端也受每请求缓冲上限约束。

### 6.3 首版对外 API：推荐 OpenAI 兼容 HTTP + SSE

**推荐**：`shallow-infra` 暴露 **OpenAI 兼容 HTTP API**（默认仅监听 loopback 或 Unix socket，Bearer token 认证）；Clevis 控制插件不代理 token 流，只展示/管理 endpoint。

| 端点 | MVP | 说明 |
| --- | --- | --- |
| `GET /v1/models` | 是 | 列出已注册/已加载/可用模型（含 `model_id`、版本摘要、上下文上限、能力）；与 Clevis 控制面模型表同源（引擎是运行时事实源，Clevis 做展示/策略） |
| `POST /v1/chat/completions` | 是 | 支持 messages、`model`、`max_tokens`、`temperature`、`top_p`、`stop`、`seed`、`stream`；chat template 由模型 manifest/tokenizer 决定；MVP 不保证 tool calling / function calling / vision / audio |
| `POST /v1/completions` | 是 | 纯文本 prompt；便于基准/脚本；`prompt` 可为字符串（数组/批量 P1 后） |
| `GET /healthz` / `GET /readyz` | 是 | 引擎实例存活/可接请求（模型已加载、后端健康、KV 未耗尽）；两种宿主都提供；不要求认证或仅本机 |
| `GET /metrics` | 是 | Prometheus 文本格式；见 §6.4；仅管理面/loopback 可访问 |
| `POST /v1/embeddings` | 否 | 非生成任务，后续模型插件/能力开放后再做 |
| 原生 gRPC/Unix socket | 可选 | 内部管理/高性能批量；不作为首版外部主接口 |

**兼容性边界（明确写进 API 文档）**：

- 支持常用文本 chat/completions 子集与 SSE 格式；`n` 首版仅支持 1（`n>1` 返回明确错误或后续支持）；logprobs、tools、response_format/JSON schema、logit_bias 等不在 MVP；`top_k`、`repetition_penalty`、`priority` 等扩展参数用 `extra_body`/明确命名空间，不污染标准字段语义。
- **chat template**：从模型 manifest 指定的模板渲染；模板与 tokenizer 不一致会导致输出差异（与 llama.cpp 基线对比时必须锁定同一模板/特殊 token 配置）。
- **错误格式**：OpenAI 风格 `{"error":{"message","type","code","param"}}`；429 带 `Retry-After`；流中错误用 SSE error event/标准错误帧并关闭流。
- **认证/绑定（本机实际拓扑）**：`Authorization: Bearer <token>`；token 文件在 `services/shallow-infra/secrets/`（standalone）或 `runtime_root/secrets/`（embedded，0600），不进 Clevis 配置/DB/日志，也不通过 kernel service 下发给 v-kernel 插件；standalone 管理 socket 用独立权限/peer UID 校验，embedded 控制走 kernel_service_call 的调用者校验。服务默认只绑 `127.0.0.1`（本机初版建议端口 8090，现有 llama-server 占 8080；**默认禁用通配 CORS**，补上现有服务“无 API key + CORS 全开”的安全缺口）；若需 LAN 暴露，必须显式配置并加 TLS/反代/限流（默认不暴露）；embedded 默认只绑 loopback 临时端口。
- **为什么选 OpenAI 兼容**：客户端生态最广（OpenWebUI、LiteLLM、各类 SDK/评测脚本可直接接入），降低推理站和应用层接入成本；相比自定义协议，能把精力留给引擎/内核。Clevis 的 UI/控制插件负责配置与观测，不承担高频流式代理。

**原生管理接口（standalone：`shallow-infra.sock`；embedded：`kernel_service_call` → `shallow-infra.embedded 1`）**：

| 方法 | 用途 | 主要参数/返回 |
| --- | --- | --- |
| `engine.status` | 版本、设备、当前模型槽、KV 水位、后端健康 | 只读快照；供控制插件/UI |
| `engine.metrics_snapshot` | 聚合指标（与 `/metrics` 同源，JSON 摘要） | 低频调用（≥15s） |
| `model.validate` | 校验 manifest/权重摘要/quant 支持/预算 | 不加载显存；返回可行性/缺什么 |
| `model.load` / `model.unload` | 加载到显存/释放 | 异步 operation id；幂等 |
| `model.activate` / `model.rollback` | 切换活跃版本/回滚 | 期望 generation/幂等键；返回是否需 drain |
| `model.list` | 已注册/已加载/活跃/失败列表 | 含 digest、状态、显存占用 |
| `request.cancel` | 管理取消某请求（管理员/控制面） | request_id；返回是否已取消/已结束 |
| `engine.drain` / `engine.resume` | 维护窗口排空/恢复接新请求 | 用于 release 升级/rebuild 前 |
| `engine.restart` | 仅 standalone：请求 supervisor 重启（若部署授权）；embedded 不允许 v-kernel 控制插件触发（返回 `NOT_SUPPORTED`，由 kernel/supervisor 重启宿主） | 不直接由 Clevis 插件杀进程/host |

所有管理调用低频率、带超时/错误码/幂等键；**不提供 token 级流式接口**。Clevis 控制插件据此生成审计/事件与 UI 状态。

**双宿主统一控制面（`EngineConnector`）**：`shallow-infra-control` 内部抽象同一套逻辑方法，按物理 `_config` 的 `host_mode` 选择实现：

| 维度 | standalone 模式 | embedded 模式 |
| --- | --- | --- |
| 控制通道 | 本机 Unix socket（0600，同 UID） | `kernel_service_call` 到 `shallow-infra.embedded 1`（kernel 校验 caller vk/owner/kernel_services） |
| 数据面 HTTP | 引擎 loopback/Unix socket；客户端直连 | 内嵌引擎 `127.0.0.1:<ephemeral>`；客户端直连 |
| 控制插件配置（物理 `_config`） | `host_mode=standalone`、`engine_endpoint`、允许模型/配额 | `host_mode=embedded`、`kernel_service_id`、允许模型/配额；不存物理路径/不存 API token |
| 控制插件升级 | 引擎继续运行，重连 socket | 引擎继续运行，重连 kernel service（protocol 兼容时）；breaking 变更需引擎+宿主窗口 |
| drain/stop | 请求引擎 drain；supervisor 负责停进程 | 控制插件可请求 drain；stop/destroy/重启宿主由 kernel 生命周期执行 |
| 重启/崩溃 | 引擎崩溃不影响 Clevis；控制插件报 degraded，可请求 supervisor 重启 | 引擎致命错误导致整个 `clevis-host` 退出；重启后控制插件重连；审计记录宿主重启 |
| 热路径边界 | HTTP/SSE 不经过 Clevis | HTTP/SSE 不经过 Clevis；控制插件即使同地址空间也不代理 token 流、不共享指针/shm |

控制插件只持有逻辑句柄（socket 客户端或 kernel service id）；**不 `dlopen` embedded 库、不拿 `EngineRuntime` 指针、不加入原生插件组**。内核服务调用失败时控制插件返回明确 `UNAVAILABLE/PERMISSION_DENIED`，不静默回退到另一个宿主或假设 standalone 存在。

### 6.4 监控指标、日志、Tracing、Clevis 审计

**指标字典（Prometheus，前缀 `shallow_infra_`）**：

| 类别 | 指标（示例） | 类型 | 说明/标签（避免高基数） |
| --- | --- | --- | --- |
| 请求延迟 | `ttft_seconds`、`tpot_seconds`、`e2e_seconds`、`queue_seconds` | histogram | 按 model（有界）、phase；分位数由 Prometheus/直方图聚合 |
| 吞吐 | `prompt_tokens_total`、`generation_tokens_total`、`requests_total`、`prefill_tokens_per_second`、`decode_tokens_per_second` | counter/gauge | 成功/取消/失败分开；不带 request_id 标签 |
| 队列/调度 | `requests_waiting`、`requests_running`、`batch_tokens`、`prefill_chunks_active` | gauge | 实时调度状态 |
| KV/SSM | `kv_blocks_total`、`kv_blocks_active`、`kv_blocks_cached`、`kv_blocks_free`、`kv_usage_ratio`、`kv_prefix_hit_rate`、`kv_evictions_total`、`kv_cow_total`、`ssm_states_active`、`ssm_state_bytes`、`ssm_checkpoints_total`、`preemptions_total` | gauge/counter | 只统计 10 全注意力 + L40 的 KV 块与 30 层 SSM state；命中率 = 复用 token/块数 / prompt token/块数（定义写文档）；不逐 token 上报 |
| **KV host-RAM 分层 / 400K（v0.6 候选，默认关）** | `kv_host_ram_bytes`、`kv_hbm_hot_hit_ratio`、`kv_host_read_bytes_total`、`kv_host_prefetch_bytes_total`、`kv_prefetch_hit_ratio`、`kv_demand_miss_wait_seconds`、`kv_hbm_pool_bytes`、`kv_hbm_pool_slots`、`indexer_scan_bytes_per_token`、`indexer_quant_topk_recall`（离线/实验） | gauge/counter/histogram | 仅 400K 分层启用时非零；`demand_miss_wait_seconds` 计量同步补块等待，未实测前不得宣称 0；`indexer_quant_topk_recall` 只来自离线实验，不在热路径计算 |
| **NexusDB 嵌入存储** | `nexusdb_op_seconds{table,op}`、`nexusdb_pages_allocated`、`nexusdb_pages_free`、`nexusdb_leases`、`nexusdb_page_faults_total`、`nexusdb_cache_hit_ratio`、`nexusdb_cache_evictions_total`、`nexusdb_wal_queue_depth`、`nexusdb_wal_bytes_total`、`nexusdb_commit_seconds`、`nexusdb_store_bytes`、`nexusdb_snapshots`、`nexusdb_gc_reclaimed_bytes_total` | gauge/counter/histogram | 标签有界（role=kv_meta/kv_page/ssm_state/ple_runtime）；P1 至少计数/延迟，P2 完整；WAL 字节/fsync 计数用于验证热路径无 per-token WAL；若接口未提供（§10.7）先由适配层外层计时并标注缺口 |
| **PLE 表（运行期临时 `.ple`）** | `ple_temp_convert_seconds`、`ple_temp_bytes_read`、`ple_temp_bytes_written`、`ple_temp_disk_free_bytes`、`ple_active_mappings`、`ple_temp_cleanup_total`、`ple_lookup_seconds{role}`、`ple_prefetch_requests_total`、`ple_prefetch_hits_total`、`ple_page_faults_total`（可得时）、`ple_verify_errors_total` | gauge/counter/histogram | 来自 ple crate/模型插件；反映每次启动临时转换/校验/mmap→unlink/映射计数（**无持久 image bytes/catalog**）；layer 标签按 bucket/role（避免高基数）；不逐 token 打日志 |
| 显存/后端 | `hbm_used_bytes`、`hbm_budget_bytes`、`weights_gpu_nonexpert_bytes`、`l40_experts_bytes`、`workspace_bytes`、`host_rss_bytes`、`backend_poisoned`、`backend_restarts_total`、`backend_errors_total`、`plan_compile_seconds`、`model_load_seconds` | gauge/counter/histogram | 后端/错误码有界标签；同机 Clevis/UI 竞争看 host RSS；旧服务基线 VRAM 14.263 GiB / 可用 15.493 GiB |
| **GPU expert cache / 槽位池 / PCIe / host tier** | `moe_execution_mode`、`gpu_expert_cache_bytes`、`gpu_expert_cache_slots_total`、`gpu_expert_cache_slots_by_state{state}`、`gpu_expert_cache_hit_ratio`、`gpu_expert_cache_evictions_total`、`gpu_expert_cache_evictions_in_use_total`（应为 0/告警）、`expert_upload_bytes_total`、`expert_upload_bytes_per_token`、`expert_demand_miss_per_token`、`expert_prefetch_upload_per_token`、`demand_miss_wait_seconds`、`slot_map_switches_total`、`slot_dma_stale_drops_total`、`pcie_h2d_seconds`、`host_read_bytes_total`、`host_read_seconds`、`nvme_wait_seconds`、`moe_group_count`、`moe_expert_compute_seconds{mode,cpu/gpu}` | gauge/histogram/counter | 命中率 = 命中专家权重字节/请求专家权重字节（定义写文档）；`state` 有界（FREE/LOADING/READY/IN_USE）；默认 GPU expert cache 10.742 GiB / ≈5,520 槽=40×138（H=0，可调），**不是“11GiB host cache”**；demand_miss_wait 用于核对是否仍有残余等待（不得在未测前宣称 0） |
| **专家预测 sidecar / 预取（v0.5）** | `predictor_enabled`、`predictor_infer_seconds{stage}`、`predictor_feed_total`、`predictor_candidates_total`、`predictor_prefetch_attempts_total`、`predictor_prefetch_hits_total`、`predictor_prefetch_precision`、`predictor_prefetch_dropped_total{reason}`、`predictor_branch_prefetch_total`、`predictor_branch_discarded_total`、`predictor_no_prediction_total{reason}`、`predictor_load_errors_total`、`moe_fallback_total{mode}` | counter/gauge/histogram | 来自 §2.12 sidecar；`reason`/`mode` 有界（QUOTA/NO_SLOT/COALESCED/STALE_EPOCH/NO_PREDICTION/QUEUE_FULL；fallback none/rawsub/skip_renorm/lowp_resident，默认 none；rawsub 为第一候选、skip_renorm 次之，均 P3+ 可选）；**预测器可禁用/失败不影响正确性**；离线权重损失不是此处的质量指标；不逐 token 打日志 |
| **MTP** | `mtp_draft_tokens_total`、`mtp_accept_tokens_total`、`mtp_accept_rate`、`mtp_verify_calls_total`、`mtp_rollback_blocks_total`、`mtp_ssm_restores_total`、`mtp_extra_compute_ratio` | counter/gauge/histogram | 接受率/回滚/SSM 恢复/额外专家并集；MTP 关闭为 0 |
| GPU 环境 | `gpu_utilization_ratio`、`gpu_temperature_celsius`、`gpu_power_watts`、`gpu_clock_mhz`、`gpu_throttle_active`、`gpu_ecc_errors_total`（可用才暴露） | gauge/counter | 1 Hz 后台轮询；P0 前缀中 `rocm-smi` 可用（经 `~/shallow-infra-p0/env.sh`）；缺失/不可用标 `UNKNOWN`，不编造 |
| API | `http_requests_total`、`http_request_duration_seconds`、`stream_disconnects_total`、`rate_limited_total` | counter/histogram | 端点/状态码有界标签 |

**低开销采样**：

- 请求路径只用原子计数/固定桶直方图（无锁/低锁），不逐 token 写日志/DB；请求结束一次性提交统计；NexusDB/PLE/预测器 sidecar 指标只读其统计或适配层聚合，不在热路径加锁/分配；
- GPU 温度/功耗/时钟/利用率由单独后台线程 1 Hz 读取（P0 前缀中 `rocm-smi` 可用；也可用 sysfs/hwmon/amdgpu `mem_info_vram_*`、进程 RSS/GTT 等；采集方式实测后固定），失败不阻塞推理；
- `/metrics` 由外部 Prometheus 抓取（默认 15s；审计未见现成 Prometheus/Grafana，首版不强制安装，可先用 curl/内置快照）；Clevis 插件通过统一 `EngineConnector`（standalone socket / embedded `kernel_service_call`）每 15–60s 拉一次聚合 JSON 用于 UI；**不把原始高频指标写入 Clevis DB**；可选的 1 分钟 rollup 由运维栈负责；
- **日志**：结构化 JSON（时间、level、request_id、model_id、stage、耗时、错误码），stdout/journald + 可选文件轮转；默认不记录 prompt/token 文本（隐私），debug 采样需显式开启并告警；错误日志包含可定位的 request_id/step/后端错误码；不记录 SSH/凭据/API token；
- **Tracing**：OpenTelemetry（可选依赖，不做硬依赖）；span：`http.request` → `queue` → `prefill`/`decode step` → `sample`；默认采样错误 + 1%（或配置），不逐 token 建 span；OTLP exporter 在后台批量发送；可选 NexusDB/PLE 冷路径 span（不嵌套每 token 调用）；
- **Clevis 审计/事件**：只由 `shallow-infra-control` 经 Clevis v-kernel 的事件/审计接口（v2.1 设计；具体 API 以落地 ABI 为准）上报**低频事实**：`model.registered/verified/loaded/activated/unloaded/rollback_failed`、`engine.started/stopped/degraded/restarted`、`host_mode`/`engine.release.changed`、`config.changed`、`policy.denied`、`backend.poisoned`、`store.open_failed/closed`、`ple.runtime_converted/mapping_unlinked/convert_failed/cleanup`（**无持久 image registered/activated**）；embedded 下 kernel-public 服务的启动/停止/宿主重启可由 kernel/supervisor 审计（需要 kernel 侧事件接口，§1.9），控制插件补充记录观察到的状态；字段含 actor、vk_id、model_id、digest、release digest、host_mode、结果/原因码；**不含 prompt/token/权重**；不把每个请求/每个 token 发给 Clevis；
- 若需要 Clevis UI 展示“当前指标”，控制插件内存缓存最近一次快照 + 时间戳；Clevis 不需要为监控轮询承担高频数据面。


---

## 7. 分阶段 MVP 与路线图

原则：**P0 工具链/Qwen4 解析/基线已实测完成（[I5]），主机侧插件组 spike 已完成（[I6]）；下一步先完成 P1 优先微基准（量化 GEMV/MoE、PCIe、host RAM 读、热/功耗、PLE pack、NexusDB smoke、SSM/KV 预算），再形成双宿主最小闭环，再做 MTP3/GPU expert cache/PCIe 性能收口，再接管理与 Shallow Infra Bundle，最后扩展插件/多进程/多卡。** 7–8B dense GQA 只保留为可选简化回归/对拍，不是首版主轴。不承诺日历日期；上一阶段 Gate 未过不进入下一阶段。

### 7.1 阶段总览

| 阶段 | 目标 | 主要交付 | 退出标准（Exit Gate） | 主要风险 |
| --- | --- | --- | --- | --- |
| **P0 主机直装验证 + Qwen4 解析 + gfx906 基线（已完成；遗留项转 P1 优先微基准）** | 停旧服务窗口内验证工具链，摸清 HBM/launch 基线，解析 Qwen4 真实拓扑与预算；主机侧验证插件组核心路径 | **已交付（[I5]/[I6]）**：① 用户前缀 ROCm 6.3.3（hipcc 6.3.42134/rocminfo/rocm-smi，直接识别 gfx906，无需 HSA_OVERRIDE）+ syslibs，无 sudo/无系统改动；② 停服/恢复流程（26s，PID 83784→108326 health ok，脚本/二进制 sha256 未变）；③ HBM/launch/GEMV/GEMM/ISA 微基准（read 837.62 GB/s、copy 758–759、write 605–612、GEMV 415.88 GB/s、GEMM 2.955 TFLOPS、0 mfma/dot2/dot4/pk_fma_f16、258 v_fma_mix_f32；max_rel≤5e-6）；④ Qwen4 逐张量解析（qwen4exp 41 层=30 SSM+10 全注意力+L40 MTP，256 专家/top-8，expert/shared FFN 512，16/2 heads，key/value 256；33.740 GiB；PLE [128,160003584] IQ4_NL 10.729 GiB；量化分布）；⑤ 旧 llama-server 预算对账（14.263 GiB VRAM = 非 MoE 2.574 + L40 0.516 + GPU expert cache 10.742 + KV/工作区 0.431；GTT 20.239 GiB；PLE 懒加载 10.729 GiB；`--moe-cache-mib 11000` 为 GPU 侧 CPU 专家缓存）；⑥ 直部署就绪（Rust 1.96/git/cmake/gcc/ninja、216 GiB、ulimit -l 8MiB）；⑦ 主机侧插件组 spike（§2.11.10） | 已完成部分：HIP 工具链/原型正确性/HBM 与 ISA 基线/Qwen4 解析/预算对账/spike 原型通过。**未完成项转入 P1 优先微基准**（量化 GEMV/MoE、PCIe、host RAM 读、热/功耗、PLE pack、NexusDB smoke/API、SSM/KV 预算），不视为 P0 全部 Gate 通过 | 量化 kernel 尚未写/测；PCIe/host 读/持续热未测；PLE `.ple` 包未实做；NexusDB API 缺口；SSM state 未计 |
| **P1 双宿主 Qwen4-35B-A3B 最小闭环（含 P1 优先微基准 + 嵌入式 NexusDB KV/SSM/PLE 运行期转换）** | 先完成 P1 优先微基准（§3.10.2），再在真实模型上跑通“混合 SSM/注意力 + GPU expert cache 槽位状态机 + PLE 运行期临时转换表 + NexusDB KV/SSM + 预测 sidecar 接口 + 双宿主 + 生产插件组/shm” | 共享 `shallow-infra-engine`；`shallow-infra-standalone` 与 `shallow-infra-embedded`（C ABI + host harness）；`shallow-infra-backend-amd`（Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL + SSM/全注意力/MoE/分组专家/PLE 解码 + GPU expert cache/槽位状态机/异步装载/PCIe staging 或 CPU 专家路径）；`shallow-infra-model-qwen4-moe`（L40 MTP、混合层图、PLE 角色、预测器声明）；Qwen4 tokenizer/Jinja 模板；GGUF 两分片 manifest/放置计划（`ple_runtime` 转换规格，无持久 `.ple`）；每次启动临时转换 `.ple`；`shallow-infra-backend-ref/mock`；OpenAI 兼容 HTTP/SSE；`shallow-infra-store`（NexusDB 适配：KV/SSM 逻辑页/lease/事务/配额、PLE 运行期 table handle）；CPU 预测 sidecar 接口/预取队列（可禁用）；生产插件组/shm（并入 spike 原型：manifest 签名、`CHANNEL_TRANSPORT_UNAVAILABLE`、`RLIMIT_MEMLOCK` 校验、supervisor/epoch 恢复） | **P1 优先微基准通过/记录**（§3.10.2：量化 GEMV/MoE、PCIe、host RAM 读、持续热/功耗、PLE `.ple` pack/读取、NexusDB smoke、SSM/KV 预算）；Qwen4 在 15.984 GiB VRAM（可用 ~15.493）/60GiB RAM 预算内加载并生成（`gpu_cache_experts`/`cpu_experts` 两条路径均达到正确可运行，P1/P2 定默认）；greedy（MTP 关与开 K≤3）与 llama-server 同 tokenizer/template 对齐；**目标文件全部类型（Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL）被支持**；无 OOM/挂死/泄漏；standalone 与 embedded harness 输出一致、不 `dlclose`；无 GPU CI 跑通 SSM/attention/MoE/MTP/KV/组/shm/双宿主；KV/SSM 逻辑页表/prefix/驱逐/配额/MTP 回滚在嵌入式 NexusDB；PLE 表仅经 `.ple` + `ple` crate；热路径零 per-token SQL/RESP/JSON/WAL fsync/无谓 Vec 拷贝检查通过；NexusDB/PLE 微基准达到 §10 门槛（未达到或依赖 API 缺失时 P1 不通过） | MoE 路由/SSM/超连接/PLE/MTP 图语义错；16GB OOM；PCIe/host 读带宽/GPU expert cache 命中不达预期；Q4_K/Q5_K/Q6_K 量化 kernel 慢；SSM state/workspace 超预算；MTP KV/SSM 回滚 bug；PLE `.ple` pack 不兼容/膨胀；NexusDB API 缺口阻塞；Clevis v2.1 未落地（P1 用 harness） |
| **P2 Qwen4 性能收口（MTP3 + GPU expert cache 10.742 GiB 档位/槽位解耦 + 预测预取/PCIe 流水）** | 让真实模型在 15.984 GiB VRAM 上达到可用性能，并与现有 llama-server Vulkan 同配置对比；把预测预取从接口做成可用流水线（先无质量损失） | MTP3 默认开启（greedy/合适的采样策略）；grouped 量化 expert GEMM（Q4_K/Q5_K/Q6_K）、kernel/解包优化（dot2/dot4/packed 手写）；**使用-装载解耦流水线：FREE/LOADING/READY/IN_USE + token 边界双缓冲 slot map + 独立 Load path**；**CPU 预测 sidecar 集成：one-token-ahead（N=1/N=10 对比）、threshold/B 配额、MRU/touch、分支/候选预取与 MTP3/draft 交互、H=0 槽池、预热/冷启动策略**；GPU expert cache 策略/预热；`cpu_experts` 调优；可选 NexusDB KV offload/prefetch（实测收益后，默认关）；chunked prefill/连续批；性能/回归 harness；standalone vs embedded 对拍 | 同 Qwen4/同量化/同 8K/F16 KV/单 slot/MTP3/相同 GPU expert cache 档位下：decode 吞吐初始最低 ≥ 现有 llama-server Vulkan 基线 90%（目标追平/超过，P1/P2 实测后校准），TTFT/prefill 初始 ≥90%；**预测预取默认配置 vs 无预取 A/B：离线代理指标不作质量结论，必须记录真实 PPL/生成质量（无质量损失模式应一致）、decode tok/s、demand miss/上传字节/token、demand_miss_wait_seconds（不宣称 0 等待）、槽位状态/IN_USE 保护/分支丢弃**；MTP 接受率/上传字节/命中率/SSM 恢复可解释；standalone/embedded 差值 ≤2–3% 或噪声内；长上下文/取消/回滚无泄漏；不把未测数字写承诺 | GPU expert cache 命中率/PCIe 上传不够；host RAM 读带宽限制；CPU 回退太慢；MTP 接受率低/验证增专家并集；MTP 非 greedy 正确性；无 MFMA 算力上限；16GB/60GiB 压力 |
| **P3 管理 + Shallow Infra Bundle + kernel-public 内嵌集成（主机直装）** | 参数/版本/监控/安全落地，并真正接入 Clevis | manifest/版本/校验/热切换(排空)/回滚/GC、原始分片 hardlink 导入工具 + **PLE 运行期临时转换/校验/清理工具（无持久 `.ple` 资产）**、管理 API/CLI、Prometheus/JSON 日志/可选 OTLP、**可选评估模糊专家兜底（rawsub 第一候选 / skip+renorm 次之 / 显存低精度常驻副本，真实 PPL/生成/真实缓存轨迹验证后决定，默认关；先无质量损失路径稳定后；[I8] 真实 PPL：rawsub 破坏约 skip 的 50–69%）**、**可选评估 400K 长上下文 KV 分层与 indexer 量化/预取（§5.9，HBM–host RAM 两级、不碰 SSD、不改现有权重；默认关）**、**可选 NexusDB KV 快照/持久化（默认关）**；`shallow-infra-control`（双模式 `EngineConnector`）、`shallow-infra-ui`、`bundle.clevis`、kernel-public 安装件、`shallow-infra-release.json`（含 NexusDB/`ple` pin）、systemd 单元（`LimitMEMLOCK` 按授权）、主机直装 runbook、审计/事件；与 Clevis 侧补齐 §1.9 三集成点；**与 Clevis P4 `nexusdb` kernel 数据面的版本/pin/共存核对（独立实例/data_dir）** | 在 Clevis v2.1（可用后）验证：standalone 控制 socket + embedded kernel_service_call（owner vk 可调、非 owner 拒）；`clevis.conf`/控制 JSON 无插件配置/权重；模型 manifest 在逻辑表、权重 hardlink（**不含持久 `.ple`；PLE 每次启动临时转换于 runtime tmp 并 unlink**）；standalone 控制插件升级不影响生成；embedded 升级走 drain→destroy→停/重启 host（无 `dlclose`）；默认 loopback/Bearer/禁通配 CORS；审计/聚合指标可用；与旧 llama-server 切换/回退流程演练；`.ple`/store/账号预算闭合 | Clevis v2.1/kernel-public 契约缺口；NexusDB 版本与 P4 kernel 数据面兼容/同进程共存；systemd/limits 需 sudo 与用户授权；hardlink/`.ple` 存储/迁移语义；主机直装清理回滚；安全（无容器隔离）；双服务抢 GPU |
| **P4 插件生态 + GPU 跨进程 IPC 验证（MI50 专项）+ 可选 dense 回归** | 验证“加模型/加卡只加插件”，并把多进程组扩到可行范围 | 可选 `shallow-infra-model-llama`（7–8B dense 回归/对拍，非主轴）；第二个 MoE/dense 模型插件（按需求）；ref backend 完整化/可选 CPU 后端；如第二张卡则新增后端；**MI50+ROCm 6.3.3 上 `hipHostRegister`/HSA pinned 与 8MiB memlock 记账、HIP IPC handle/跨进程 event/stream/doorbell 专项**与报告；若通过验证再启用 GPU 跨进程 aux 拆分 | 新增模型/后端不改核心/backend-amd（新 op/quant 除外且走版本）；ABI/ref/CI 通过；GPU IPC/pinned 结论明确（启用或保持同组；pinned 超出则按 §2.11.5 降级/`CHANNEL_TRANSPORT_UNAVAILABLE` 拒绝拆分）；无可选 7–8B 也不阻塞首版主目标 | HIP IPC 在 gfx906/ROCm 6.3.3 不可用；8MiB memlock 限制 pinned；拆进程收益低；第二实现暴露 ABI 问题；工作量被可选回归分散 |
| **P5 多卡/TP 与高级能力** | 16GB 单卡无法满足更大模型/吞吐时扩展 | 多 GPU/TP 计划、KV/SSM 分片、集合通信（先实测 MI50 IF P2P/ROCm）、跨卡调度；按需 KV 量化/其他高级特性 | 2 卡 TP 小模型与单卡数值对齐；显存/吞吐收益实测；单卡/双宿主不退化 | gfx906 多卡软件栈缺官方支持/性能未知；TP 复杂度高 |

### 7.2 P0 已完成记录与 P0 遗留 / P1 优先微基准

**P0 已完成（2026-12-25 22:00–22:03 CST，[I5]）**：

- **工具链**：用户前缀 ROCm 6.3.3（`~/shallow-infra-p0/rocm/opt/rocm-6.3.3` + `syslibs`）经 `env.sh` 启用，hipcc 6.3.42134 / rocminfo / rocm-smi 可用、rocminfo 直接识别 gfx906（无需 HSA_OVERRIDE）；无容器/无 sudo/无系统包改动。
- **停服/恢复**：停原 `llama-server`（PID 83784）→ 3s `hip_bench` → 按原脚本/environ 恢复（PID 108326 health ok）；窗口 26s；VRAM 14.783→0.491 GiB（idle）；launch 脚本/二进制 sha256 未变。
- **gfx906 微基准**：HBM read 峰值 837.62 GB/s（81.8%×1024）、copy 758–759、write 605–612；空 kernel async 1.806 µs（1×1）/2.551 µs（480×256），sync 12.572 µs；朴素 FP16 GEMV 最高 415.88 GB/s、GEMM 最高 2.955 TFLOPS（11.2%×26.5）；ISA 0 mfma/dot2/dot4/pk_fma_f16、258 v_fma_mix_f32；全部原型对 FP64 CPU max_rel ≤5e-6。
- **Qwen4 解析/预算**：见 §3.3/§3.4/[I5]；旧服务 fdinfo 14.263 GiB VRAM / 20.239 GiB GTT；`--moe-cache-mib 11000` = GPU 侧 CPU 专家缓存 10.742 GiB；PLE 10.729 GiB 磁盘 mmap 懒加载（RSS 274 MiB）；mmproj 忽略。
- **直部署就绪**：Rust 1.96.0 / git 2.53.0 / cmake 4.2.3 / gcc 15.2.0 / ninja 1.13.2 / Python 3.14.4；NVMe 216 GiB；`ulimit -l=8192 kB`；无系统 clang（ROCm clang 18 可用）；外网大文件慢。
- **插件组 spike**（[I6]，主机侧本地 Linux 原型，非 MI50/非生产运行时）：§2.11.10。

**P0 遗留 / P1 优先微基准（必须，详见 §3.10.2）**：

1. **Q4_K/Q5_K/Q6_K 量化 GEMV 与 MoE 分组专家**（含 Q8_0/IQ4_NL 按需）按 Qwen4 真实形状（256 专家 × gate/up/down FFN 512 / hidden 2048）与 FP64 对拍，对照 837.62 GB/s read 峰值与 26.5 TFLOPS 标称。
2. **PCIe host↔GPU 带宽**（pinned ring ≤8MiB vs pageable；`hipHostRegister`/staging 8MiB 上限内可行性；H2D/D2H 延迟）。
3. **Host RAM 读带宽**（L0–L39 专家 19.922 GiB host tier mmap/页缓存顺序/随机读）。
4. **gfx906 持续热/功耗/降频**（数分钟级负载；P0 仅 3s 短基准）。
5. **PLE 运行期临时转换实测**（Qwen4 `per_layer_token_embd.weight [128,160003584]` IQ4_NL 从 GGUF 经 `ple` crate 写 NVMe 临时 `.ple` v1：耗时/峰值磁盘/大小 20,480,462,848 B/CRC/mmap→unlink→释放/页缓存/prefetch/IQ4_NL 行解码；无持久资产）。
6. **NexusDB 嵌入 smoke/微基准与 API 缺口核对**（§10 本地分支/worktree：open/close/ActiveHandles/单实例锁/Table Vec 基线/WalMode/页/事务/PLE 运行期 table handle 评估）。
7. **SSM/KV 状态布局与预算**（30 层 SSM state/conv/hyper-connection/indexer 大小 + 10+1 层 KV 上界 ~176 MiB；闭合 GPU 15.493 GiB / Host 60GiB 预算并定 GPU expert cache 档位；**顺带按图语义核实 400K 下 indexer key cache 精确大小，见 §5.9**）。
8. **生产运行时接入计划**：把 §2.11.10 spike 并入 `shallow-infra-engine` 的 manifest/校验/supervisor/epoch；`CHANNEL_TRANSPORT_UNAVAILABLE`/`RLIMIT_MEMLOCK` 校验；一个 aux 组跨进程 shm 示例（默认部署不拆）。
9. **预测器 CPU 延迟/router probs 异步回传**（目标机 Xeon 无 AVX2，int8/fp32，batch1；40 层 MLP 约 21M MACs/token；不引入每层 synchronize）。
10. **槽位状态机/双缓冲与预取重叠微基准**（FREE/LOADING/READY/IN_USE + 引用计数/epoch；token 边界切换；in-use 不被驱逐；预取与计算重叠/等待时间/置换）。
11. **长上下文 KV 分层离线评估（v0.6 新增，P2/P3 候选，不阻塞 P1）**：400K indexer key cache 图语义/字节数核实；INT8/FP8 indexer 的 top-k 召回与 PPL 离线实验；选块轨迹回放测超集预取命中率/搬运字节/demand miss（详见 §3.10.2 #10、§5.9）。

### 7.3 P1–P5 关键交付与退出标准

**P1（双宿主 Qwen4 qwen4exp 最小闭环 + P1 优先微基准）**：

- 核心与宿主：`shallow-infra-engine` host-agnostic API/`EngineRuntime`（§2.10），`shallow-infra-standalone` 与 `shallow-infra-embedded` 双构建；embedded 在 host harness 上完整测（真实 Clevis kernel-public 集成留 P3）。
- 存储/PLE：`shallow-infra-store` 嵌入 NexusDB（基线 pin `2263b60...`，缺口按 §10 在 NexusDB 本地分支/worktree 实现/验收）与 `ple` crate（同 repo）；**PLE 每次启动从 GGUF 经 `ple` crate 临时转 `.ple` v1 到 `runtime_root/tmp/ple/<txid>/`，校验后 `PleImage` 只读 mmap 并立即 unlink（无持久 `.ple` 资产/manifest digest/pin；失败/崩溃清理与启动清扫）**；KV/SSM 逻辑页/lease/prefix/驱逐/配额/MTP 回滚经 NexusDB 低层接口（P1 必须 API 未实现/未通过时按 §10.9 阻塞/降级并记录）；KV/SSM 活跃数据在 GPU HBM 池。
- 模型：`shallow-infra-model-qwen4-moe` 解析两分片 GGUF/metadata/tensor 表，声明混合 SSM/全注意力/超连接/256 专家 MoE/L40 MTP/PLE 表角色；Qwen4 tokenizer + 受限 Jinja 模板；`shallow-infra-model-llama` 仅可选回归。
- 执行：`shallow-infra-backend-amd` 覆盖 Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL 目标类型 + SSM 扫描/卷积/state + 全注意力（10 层 + L40）+ router/分组专家/combine/shared expert/hyper-connection + PLE lookup/IQ4_NL 行解码；`gpu_cache_experts` 与 `cpu_experts` 两条路径都至少“正确可运行”（P0/P1 决定默认/先优化那条）；GPU expert cache 默认 11000 MiB（可按预算调整）；`--moe-cache-mib 11000` 语义是 GPU 侧缓存 CPU 专家（不是 host cache）；mmproj 跳过。
- MoE/缓存：GPU expert cache（默认 10.742 GiB，≈5,520 槽=40×138，H=0 统一池；槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch/generation；仅 `READY && !IN_USE` 可 LRU 淘汰；当前 top-8/verify 并集 pin）+ host tier（L0–L39 19.922 GiB GGUF mmap/页缓存）+ pinned ring ≤8MiB（与 shm/registered/ROCm 及预测器 probs 小环共享 8MiB memlock 上限）+ token 边界双缓冲 slot map + GPU staging；**CPU 预测 sidecar 接口/预取计划/队列（可禁用，禁用不影响正确性；P1 先接口+状态机正确，P2 集成默认预取）**；模型放置计划/预算检查（§4.7）；GPU expert cache/host tier/预测器是运行时，不持久化/Clevis/NexusDB。
- MTP/KV/SSM：tentative KV 预留/提交/回滚 + **SSM state checkpoint/恢复**；MTP 草稿子图 + `ATTENTION_VERIFY`；**P1 必须通过 greedy 下 K=0..3 的正确性对拍**（默认可先关，非 greedy 若草稿分布不支持则禁用并文档化）；paged KV/prefix cache/LRU/COW、8K 基线（KV 上界 ~176 MiB + SSM state）。
- 插件组/API：生产 release manifest/放置校验（含 storage pin、`CHANNEL_TRANSPORT_UNAVAILABLE`、`RLIMIT_MEMLOCK` 校验）/同组 direct；一个 aux 组跨进程 shm 示例（基于 §2.11.10 spike 并入生产运行时，ref/mock；默认部署不拆）；OpenAI 兼容 HTTP+SSE（loopback、Bearer、禁通配 CORS）；基础指标（含 NexusDB/PLE 运行期转换/GPU expert cache 槽位/预测器）。
- **P1 退出**：§3.10.2 优先微基准全部有实测记录/通过；Qwen4 在 15.984 GiB VRAM（可用 15.493）/60GiB RAM 预算内加载并生成；greedy 输出（MTP 关、MTP 开 K≤3）与 llama-server 同模板/tokenizer 对拍；无 OOM/挂死/泄漏；双宿主 harness 同一核心、输出一致、不 `dlclose`；CPU-only CI（tiny 混合 SSM/attention/MoE/MTP ref + 组/放置/shm/双宿主）全绿；KV/SSM 逻辑页表/prefix/驱逐/配额/MTP 回滚在嵌入式 NexusDB；PLE 表仅经 `ple` crate 运行期临时转换/只读 mmap（mmap 后 unlink、无持久资产、每次启动重转）；**预测 sidecar 可禁用且输出不变；槽位状态机/双缓冲/无空闲槽不阻塞/不驱逐 in-use 槽在 ref/mock+真机小规模通过；router probs 异步导出不引入每层 synchronize**；热路径零 per-token SQL/RESP/JSON/WAL fsync/无谓 Vec 拷贝检查通过；7–8B dense 不是 P1 门槛。

**P2（Qwen4 性能收口：MTP3 / GPU expert cache 10.742 GiB 档 / PCIe / CPU 策略）**：

- 交付：MTP3 默认（按接受率阈值与采样模式）；grouped 量化 expert GEMM（Q4_K/Q5_K/Q6_K）与解包/kernel 优化（dot2/dot4/packed 手写）；**使用-装载解耦流水线（FREE/LOADING/READY/IN_USE + 双缓冲 slot map + 独立 Load path）+ GPU expert cache 淘汰/预热策略调优**；**CPU 预测 sidecar 集成（one-token-ahead N=1/N=10 对比、threshold/B 配额、MRU/touch、分支/候选预取与 MTP3/draft 交互、预热/冷启动策略、H=0）**；可选小 GPU 热专家缓存/调整 cache 档位（仅预算允许）；`cpu_experts` 调优；可选 NexusDB KV offload/prefetch（实测收益后，默认关）；chunked prefill/连续批；性能 harness 与回归门。**模糊/低精度兜底（rawsub/skip_renorm/lowp_resident）不在 P2 默认范围；留 P3+ 可选评估（默认关，须真实 PPL/生成/真实缓存轨迹验证；[I8] 真实 PPL 显示 rawsub 优先于 skip_renorm）**；**400K 长上下文 KV 分层仅做离线/微基准（§5.9、§3.10.2 #10），不默认启用**。
- **P2 退出**：同 Qwen4/UD-Q4_K_XL/8K/F16 KV/单 slot/MTP3/相同 GPU expert cache 档位下，decode 吞吐最低 ≥ 现有 llama-server Vulkan 基线 90%（初始，目标 ≥100% 或追平，P1/P2 实测后校准），TTFT/prefill 同口径 ≥90%；同一配置记录 GPU expert cache 命中率、槽位状态/淘汰、上传字节/token、demand miss、**demand_miss_wait_seconds（不宣称 0 等待）**、PCIe 时间、host 读时间、预测器 CPU 延迟/候选/预取精度/分支丢弃、MTP 接受率、SSM 恢复次数；**预测预取默认配置 vs 无预取 A/B：真实 PPL/生成质量（无质量损失模式应一致）、decode tok/s、等待/槽位保护**；standalone/embedded 差值 ≤2–3% 或噪声内；长上下文/取消/MTP 回滚无泄漏；NexusDB KV/SSM/prefix 开销不成为 decode 瓶颈；**未验证项（PPL/tok/s、预测器真实延迟、IN_USE 并发等）不得用离线代理数字替代**；未达门槛不带病进 P3。

**P3（管理 + Bundle + kernel-public 集成，主机直装）**：

- 交付：manifest/版本/校验/热切换（Qwen4 默认排空卸载）/回滚/GC、原始分片 hardlink 导入工具 + **PLE 运行期临时转换/校验/清理工具（无持久 `.ple` 资产）**、管理 API/CLI、Prometheus/JSON 日志/可选 OTLP、**可选评估模糊专家兜底（rawsub 第一候选 / skip+renorm 次之 / 显存低精度常驻副本；真实 PPL/生成/边界样本与真实缓存轨迹验收后决定，默认关；[I8] 真实 PPL：rawsub 破坏约 skip 的 50–69%）**、**可选评估 400K 长上下文 KV 分层（HBM–host RAM 两级、indexer key 量化/预取；§5.9；默认关）**、可选 NexusDB KV 快照/持久化（默认关）；`shallow-infra-control`（standalone socket / embedded kernel_service_call）、`shallow-infra-ui`、`bundle.clevis`、kernel-public 安装件与 system trust 安装流程、`shallow-infra-release.json`（含 NexusDB/`ple` pin）、systemd 单元（`LimitMEMLOCK` 按用户授权）、主机直装 runbook、Clevis 审计/事件。
- 与 Clevis 边界：不修改 Clevis 仓库；与 Clevis 侧另立任务补齐 §1.9 三点（native 服务区/weights 预留、v10 KernelHarness、kernel-public 服务配置/生命周期/`pinned_until_exit`）；**核对 Clevis P4 `nexusdb` kernel 数据面与引擎嵌入式 NexusDB 的版本/pin/构建与同进程共存（独立 data_dir/实例/锁）**；若 v2.1 未就绪，真实 `clevis-host` 集成是 P3 阻塞退出项，不以 v9 shim 冒充。
- 退出：双宿主控制/权限/审计/指标按 §7.1；仅 owner vk 可调用 embedded；非 owner 拒绝；`clevis.conf`/控制 JSON 无插件配置/权重/API token；default loopback/Bearer/禁 CORS；与旧 llama-server 切换/回退演练通过（停旧服务→新引擎 loopback 端口→验证→可回退）；**PLE 运行期临时转换/清理、无持久资产、回滚重转与 store/预算闭合**。

**P4（插件生态 + GPU IPC + 可选 dense 回归）**：可选 `shallow-infra-model-llama`（7–8B dense 简化回归/对拍，非首版主轴）；第二个模型/后端插件；ref 完整化；如有第二张卡则新增后端；**MI50+ROCm 6.3.3 上 `hipHostRegister`/HSA pinned 与 8MiB memlock 记账、HIP IPC handle/跨进程 event/stream/doorbell 专项**；仅验证通过后启用 GPU 跨进程 aux 拆分；失败/不可用则保持同组并按 §2.11.5 降级/`CHANNEL_TRANSPORT_UNAVAILABLE` 拒绝。

**P5（多卡/TP）**：当 Qwen4/更大上下文无法在 16GB 服务或需要更高吞吐时，先实测 MI50 间 IF/P2P 与 ROCm 集合通信（不预设 RCCL），再做 TP/多卡；不在首版依赖。

### 7.4 首版范围（v1，明确边界）

**包含**：

- 单机 `wpp@192.168.31.121`、**1×MI50 16GB（15.984 GiB）**、**60GiB RAM**、NVMe P0 复核剩 **216 GiB**；**无容器**主机直装（Clevis + Shallow Infra + 模型同机）；已验证用户前缀 ROCm 6.3.3（`~/shallow-infra-p0`）与 `ulimit -l=8MiB` 约束；
- **首个真实模型：现有 Qwen4-35B-A3B-UD-Q4_K_XL（`qwen4exp`；两分片权重 33.740 GiB，目录 34.59 GiB 含 mmproj；41 层=30 SSM+10 全注意力+L40 MTP，256 专家/top-8，expert/shared FFN 512，16/2 heads，key/value 256；量化为 Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL 混合；8K/F16 KV 基线（KV 上界约 176 MiB）+ SSM state；GPU expert cache 默认 10.742 GiB VRAM（H=0，≈5,520 槽=40×138）；host tier L0–L39 19.922 GiB；PLE `per_layer_token_embd.weight [128,160003584]` IQ4_NL **每次启动运行期临时转换**为 `.ple` v1（无持久资产；mmap 后 unlink，当次运行占约 19.07 GiB NVMe 磁盘页到映射关闭）；MTP 最多 3 draft token（L40）；mmproj 忽略）**；
- 双宿主：standalone `shallow-infra` 进程 + embedded kernel-public（`clevis-host` 内）；同一 `shallow-infra-engine`、同一 backend/model 插件；HTTP/SSE 直连 loopback，不经过 Clevis；
- MoE/SSM/注意力：`gpu_cache_experts`（默认，GPU expert cache 10.742 GiB 对齐 P0 基线；H=0 统一槽池 + 槽状态机/使用-装载解耦）与 `cpu_experts` 两条路径均可运行，`auto` 默认按 P1/P2 实测决定；SSM 递归层（30）+ 全注意力层（10 + L40）+ MoE + hyper-connection + PLE 均由模型插件/后端声明实现；**CPU 异步专家预测 sidecar（one-token-ahead、threshold=0.01、B=80、分支/候选预取；可禁用）**；GPU 热路径同组 direct；
- 量化：目标文件出现的全部类型（Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL + BF16/F32/F16）；Q4_0/F16 仅微基准或可选 dense/tiny 回归；
- **KV/SSM/PLE 存储**：KV 逻辑页表/SSM state 逻辑表/prefix/驱逐/配额/MTP 回滚由嵌入式 NexusDB（`nexusdb` crate）承载，attention KV 与 SSM state 活跃数据在 GPU HBM；PLE 表仅用 NexusDB `ple` crate 从 GGUF 运行期临时转换的 `.ple` v1 图像（校验后 mmap/unlink；**无持久资产**；不另造 loader）；KV/SSM/PLE 不跨进程、不进 Clevis 逻辑表/JSON；P1 默认运行时非持久（ephemeral/relaxed 待 §10.4）；
- 插件组：生产 manifest/放置校验（含 `storage` pin/`CHANNEL_TRANSPORT_UNAVAILABLE`/`RLIMIT_MEMLOCK`）/同组 direct/一个 aux 组跨进程 shm 示例（基于 §2.11.10 spike 并入生产运行时）；GPU 热路径不拆；
- API/监控：OpenAI 兼容子集 + `/metrics`（含 NexusDB/PLE 运行期转换/GPU expert cache 槽位/预测器/MTP 指标）；Clevis 普通 control/UI + kernel-public 内嵌安装件（系统信任）；
- 首版**不包含**：容器/Docker/OCI；多卡/TP；同一 16GB 卡多 v-kernel 共享；普通 v-kernel 插件内嵌真实引擎；GPU 热路径跨进程拆分（P4 验证后）；视觉/多模态；embedding/rerank；通用 draft 模型；KV 量化/CPU KV offload/持久化（offload P2 可选、快照 P3 可选且默认关）；**400K 长上下文 KV 分层（HBM–host RAM 两级/indexer 量化/预取）与 SSD 级 KV（默认关；§5.9 仅 P2/P3 候选）**；保证 tool calling；GPU 采样；在 Shallow Infra 内重写 PLE loader/KV 页引擎；**默认启用模糊/低精度专家兜底（P3+ 可选评估、默认关；若评估 rawsub 优先）**。

## 8. 未决问题与需要用户确认/提供的信息

### 8.0 已拍板决定（2026-12-25，不再作为开放选项）

| 编号 | 已定结论 | 说明 |
| --- | --- | --- |
| D1 | **双宿主首版**：同一核心交付 standalone `shallow-infra` 进程与 `clevis-host` 内嵌宿主；内嵌走 **kernel-public/system trust**（v2.1 下唯一合规路线，§1、§2.10） | 用户选择 Q5；需 Clevis 管理员/system trust 与 §1.9 三集成点；升级停宿主/不 `dlclose`/同生共死；Clevis v2.1 未落地前用 host harness 测 |
| D2 | **目标机与实测环境**：`wpp@192.168.31.121`（Ubuntu 26.04 LTS、kernel 7.0.0-56-generic、Xeon E5-2670 v2 10C/20T、60GiB RAM、NVMe P0 复核剩 **216 GiB**）；**1×MI50 16GB（实测 15.984 GiB，空闲桌面 0.491 → 可用 15.493 GiB）**；P0 已于 2026-12-25 22:00–22:03 完成（[I5]）：用户前缀 ROCm 6.3.3 可用、停旧 llama-server 26s→恢复 PID 108326 health ok、HBM/GEMV/GEMM/ISA 基线采集、Qwen4 解析、旧服务预算对账 | 用户已答/授权；后续 P1 串行基准/推理如需停 llama-server 仍需按执行时确认窗口；密码/凭据不入文档 |
| D3 | **首个真实模型与 P0 校准预算**：现有 **Qwen4-35B-A3B-UD-Q4_K_XL（`qwen4exp`）**：两分片权重 **33.740 GiB**（分片1 文件 23.021 GiB / 张量数据 23.011 GiB + 分片2 10.729 GiB PLE；目录 34.59 GiB 含 mmproj 0.84 忽略）；**41 层=30 SSM/递归层 + 10 全注意力层（L3,7,…,39）+ 1 MTP 层（L40）**，hidden 2048，**256 专家/top-8**，expert/shared FFN 512，16 heads / 2 KV heads（GQA），key/value 256；量化 Q5_K 8.799/Q4_K 6.750/Q6_K 5.310/Q8_0 1.733/IQ4_NL(token_embd) 0.266 + 分片2 PLE IQ4_NL 10.729 GiB；**`--moe-cache-mib 11000` 实测为 GPU VRAM 上缓存 CPU 侧专家的 10.742 GiB（不是“11GiB host MoE cache”）**；L0–L39 专家 19.922 GiB host tier、L40 专家 0.516 GiB + 非 MoE 2.574 GiB GPU；KV 8K/F16 未压缩上界 ~176 MiB + **30 层 SSM state 另计**；PLE 表 `per_layer_token_embd.weight [128,160003584]` IQ4_NL（**v0.5 起每次启动运行期临时转换**为 `.ple` v1 约 19.07 GiB，不保留长期资产；P1 实测转换/读取）；**7–8B dense GQA 仅可选回归/对拍** | 用户已定 Q1；P0 已解析拓扑/张量/量化（[I5]）；P1 仍需量化 kernel、SSM state 大小/布局与 PLE 临时转换实测 |
| D4 | **不采用容器；主机直装 + 用户前缀工具链（P0 已验证）**：Clevis + Shallow Infra + 模型直接部署在同一台 MI50 主机；工具链使用 `~/shallow-infra-p0/rocm/opt/rocm-6.3.3`（ROCm 6.3.3 官方 Ubuntu 24.04 包解包，约 1.2GB）+ `syslibs`（libxml2.so.2/libicu74），经 `~/shallow-infra-p0/env.sh` 启用；hipcc 6.3.42134/rocminfo/rocm-smi 直接识别 gfx906（无需 HSA_OVERRIDE）；无 sudo/无系统包/无系统配置改动；Vulkan/RADV 仅作对照/兜底 | 用户决定；P0 已实测成功（[I5]）；系统仍无 clang（用 ROCm clang 18/gcc 15.2）；外网大文件慢需缓存/镜像；任何系统级变更仍需用户授权；Vulkan 不替代最终 HIP 后端 |
| D5 | **插件组/进程部署（主机侧核心路径已 spike 实测，非生产运行时）**：同组同进程内存直连，不默认跨进程 RPC；跨组显式 shm ring/共享张量（host 大张量默认非锁页 memfd/shmem；pinned 仅 ≤8MiB 小块；GPU IPC 待验证，失败显式 `CHANNEL_TRANSPORT_UNAVAILABLE`/拒绝拆分）；RPC 仅冷路径 | 用户硬要求（§2.11）；spike（[I6]）验证 33 placement/5 握手注入/3 cdylib direct/memfd+SCM_RIGHTS ring/tensor/8MiB 下通过；**GPU/HIP IPC、pinned memlock 记账、Clevis 集成、生产运行时接入仍待 P1/P4** |
| D6 | **OS/ROCm 基线 P0 已冻结**：系统无 ROCm/hipcc/rocminfo；用户前缀 ROCm 6.3.3 已在 Ubuntu 26.04/kernel 7.0.0-56 上实测通过（hipcc/rocminfo/rocm-smi、gfx906 code object、HIP smoke、hip_bench）；系统无 clang、无免密 sudo、`ulimit -l=8192 kB (8MiB)`、nofile 1024 | 不预设系统级 ROCm；prefix 依赖 `env.sh` 与 syslibs，路径可整目录删除；pinned/shm/registered/ROCm 锁页总量 ≤8MiB（未授权不改） |
| D7 | **KV cache 与 SSM state 由嵌入式 NexusDB 实现（v0.4；v0.5 明确归属与边界）**：KV 逻辑页/块表（仅 10 全注意力层 + L40）、30 层 SSM state 逻辑页/代、prefix 索引、驱逐/LRU、配额、持久化/快照/offload、页存储归 NexusDB（`nexusdb` crate）；**attention KV 读写与 SSM state 更新仍在 GPU HBM**（backend HBM KV/state 池 + kernel）；NexusDB 静态嵌入 `shallow-infra-engine`/主宿主进程，不跨进程 RPC、不每 token SQL/RESP/JSON/per-token WAL fsync/无谓 `Vec<u8>` 拷贝；**GPU expert cache、host expert tier、CPU 预测 sidecar、槽位/预取状态不进 NexusDB** | 用户新增决定；**NexusDB 是用户自己的项目**，§10 缺口在 `/home/wpp/nexus/NexusDB` 本地分支/worktree 实现与验收（不在 Shallow Infra 内 fork；push/merge main 前需用户同意）；P1 默认运行时非持久（ephemeral/relaxed 待 §10.4）；Clevis P4 `nexusdb` kernel 数据面为不同实例/data_dir/边界（§10.8） |
| D8 | **PLE 表生命周期 = runtime_convert（v0.5 已定 Q17；取代 v0.4 持久 `.ple` 资产方案）**：每次启动/模型加载从只读 GGUF 的 `per_layer_token_embd.weight [128,160003584]`（IQ4_NL）经 NexusDB `ple` crate/`PleBuilder` **临时转换**为 `.ple` v1 图像（`runtime_root/tmp/ple/<txid>/`，NVMe、非 tmpfs、不进 weights root）；校验 header CRC32C/可选 data CRC、layers=1/rows=160003584/dim=128/stride=128/IQ4_NL/文件长 20,480,462,848 B 后 `PleImage::open` 只读 mmap、**立即 unlink**（映射存活期间仍占约 19.07 GiB 磁盘页到关闭/进程退出）；每次重启/回滚重转（不秒切）；失败/取消删 txid、崩溃残留启动清扫；**不保留长期资产**，manifest 只记 `ple_runtime` 来源/转换规格，不记持久 digest/pin/CRC/GC/备份；**不另造 PLE loader**；§4.8 详述 | 用户已定 Q17；G-PLE-01/02/05/07 仍为 P1（用于运行期转换）；G-PLE-03 compact 可后置/非必须；G-PLE-04 持久 catalog/namespace/原子版本/GC **不需要/可后置**（仅保留运行期 table 映射/句柄，可用 `ple` crate + engine runtime registry 过渡）；按 v1 规则临时图像 ≈19.07 GiB（P1 实测） |
| D9 | **专家预测 sidecar 与“模糊专家架构”（v0.5 新增核心要求；[I7] 离线评估）**：Qwen4 MoE 使用 CPU 异步预测 sidecar（逐层 MLP 21.04M 参数，int8 ≈21MB，不占显存）读每层 router probs 做 **one-token-ahead 同层预测**；默认 **H=0 统一动态槽池**（每层 138 槽、40 层约 5,520 槽，10.742 GiB cache）、`threshold=0.01`、全局 `B=80`、MRU/touch；**使用路径与异步装载路径解耦**（槽状态 FREE/LOADING/READY/IN_USE + 引用计数/epoch/generation；只淘汰 READY 且非 IN_USE；当前 top-8/MTP3 并集 pin；token 边界双缓冲 slot map + event/timeline semaphore；旧 DMA fence 防覆盖；绝不让主推理等待预取 H2D 或驱逐正在计算的槽）；支持分支/候选预取与 MTP3/draft 交互；**路线：P1/P2 先做无质量损失的计算/装载解耦 + 预测预取，再评估模糊/低精度兜底（rawsub 第一候选/skip_renorm 次之/显存低精度常驻副本，默认关、有质量代价；[I8] 真实 PPL 实测 rawsub 破坏约为 skip 的 50–69%，但为均匀 miss 模拟与乐观上界、未在引擎/真实缓存轨迹验证）** | 用户核心要求；离线 v2 val cold 代理权重损失 3.58%→2.358%（B=80/H=0；无预取 3.58%；H=69 2.79%）、demand miss 9.28/token、命中率 97.10%、上传 17.36 专家/token ≈34.6 MiB/token；**均为权重后果代理指标，不是 PPL/生成质量，不是无阻塞实测**；预测器 CPU 延迟/真实 MMA/PPL/tok/s/槽位并发/IN_USE/IPC 等未验证（§3.5.7/§3.5.8/§9.5）；**2.358% 不得写成质量无损或已实测** |

### 8.1 选择题：已确认记录与仍待确认项

**状态（2026-12-25 v0.5）**：**已接受推荐默认**：Q3、Q4、Q6、Q11、Q12、Q13、Q14；**已定**：Q15（改为 NexusDB 用户自有项目的本地实现路线）、Q16A、Q17（runtime_convert）；**仍待确认（未确认前不作为硬约束）**：Q1、Q2、Q5、Q7、Q8、Q9、Q10（以及 Q3/Q6 中需 Clevis/管理员/系统授权的执行细节）。下面保留各项记录，每项标注状态与推荐默认（A）/替代项。

**Q1（仍待确认；模型已定，剩余：可选 dense 回归是否要）？现有 Qwen4-35B-A3B-UD-Q4_K_XL 作为唯一首版主模型，是否还需要首版同时做 7–8B dense 回归？**
- **A（推荐默认）**：首版主目标只锁定现有 Qwen4-35B-A3B-UD-Q4_K_XL（及其实际 tensor 类型）；7–8B dense/`shallow-infra-model-llama` 仅作为 P4 可选回归（或用 tiny dense 在 CI 代替），不占 P1/P2 关键路径。
- B：P1 同时要求 7–8B dense GQA 可运行（若要，请指定具体模型/GGUF/量化；会增加 Q4_0/Q8_0 等格式与测试面，分散 Qwen4 目标）。
- C：换另一个量化/版本的 Qwen4（需你提供/确认文件与空间；现有 UD-Q4_K_XL（MOSTLY_Q4_K_M）已是现有文件，不推荐先换）。

**Q2（仍待确认；工具链路线 P0 已实测验证：用户前缀 ROCm 6.3.3 通过；确认后续是否长期保持）？**
- **A（已执行，推荐保持）**：继续使用用户前缀 `~/shallow-infra-p0/rocm/opt/rocm-6.3.3` + `syslibs`，通过 `~/shallow-infra-p0/env.sh` 注入（不写系统路径/不改 `/opt/rocm`）；保留 `debs/` 可删；系统直装/5.7.x 仅在 prefix 未来失效时备选。P0 已验证 hipcc 6.3.42134/rocminfo/rocm-smi、rocminfo 直接识别 gfx906（无需 HSA_OVERRIDE）、HIP smoke/hip_bench、gfx906 code object。
- B：后续改为系统直装 ROCm（需你输入 sudo 密码/授权；改动系统包；当前无必要，26.04 风险仍在）。
- C：把 prefix 整理/迁移到约定路径（如 `~/rocm-6.3.3`）或制作可复现包（需你指定路径/策略；当前 `~/shallow-infra-p0` 可用）。
- 说明：无容器；前缀依赖 `env.sh` 与 syslibs（libxml2.so.2/libicu74）；系统无 clang（用 ROCm clang 18/gcc 15.2）；外网大文件慢，保留缓存/镜像。

**Q3（已接受推荐默认，2026-12-25；主机直装部署细节）？请选/改：目录、端口、服务方式、limit**
- **A（推荐默认）**：`data_dir=/home/wpp/shallow-infra-data`（与模型同 NVMe ext4，便于 hardlink；NVMe P0 剩 216 GiB）；原始两分片（33.740 GiB）用 **hardlink/只读导入** 到 `blobs/weights/`（不复制、不改原模型目录），mmproj 忽略；**PLE 不保留长期资产：每次启动临时转换约 19.07 GiB（`services/shallow-infra/tmp/ple/<txid>/`，NVMe，mmap 后 unlink 仍占盘页到映射关闭；P1 实测）** 与 `services/shallow-infra/store/`（NexusDB data_dir）；新引擎 API 用 `127.0.0.1:8090`（现有 llama-server 8080 保留作回退），只绑 loopback + Bearer、禁通配 CORS；standalone 用 systemd 单元（若授权，默认 `LimitMEMLOCK=8MiB` 保持或更高；否则先手工/用户级运行）；P0 前缀在 `~/shallow-infra-p0`。
- B：新建/更换 data_dir 路径或端口；模型用只读注册（不 hardlink）或经同意复制；systemd 用户级/系统级另行指定。
- C：保持 `LimitMEMLOCK=8MiB`/nofile=1024 不调（pinned staging + shm/registered/ROCm 锁页总量 ≤8MiB；host 专家 tier/PLE 页缓存是普通内存/mmap 不受 memlock 约束；需要更大 pinned 吞吐时可能受限，需另授权调高）。

**Q4（已接受推荐默认，2026-12-25；API 推荐 OpenAI 兼容）**
- **A（推荐默认）**：OpenAI 兼容 HTTP + SSE（`/v1/models`、`/v1/chat/completions`、`/v1/completions`）+ `/metrics`；loopback + Bearer + 禁通配 CORS；Qwen4 Jinja chat template；首版 `n=1`、不保证 tool calling/logprobs。
- B：原生 gRPC/自定义协议优先，OpenAI 兼容后置。
- C：由 Clevis gateway 代理推理请求（**不推荐**，把控制面放入热路径/流式路径）。

**Q5（仍待确认：内嵌系统信任路线细节；D1 已记录双宿主历史决定，本次确认清单未纳入 Q5，未确认前不追加内嵌生产承诺）？**
- **A（推荐默认，也是 v2.1 下唯一合规路线）**：内嵌宿主做成 `layer kernel-public` 的 `shallow-infra-embedded`（system trust + HostApi v10 + `CAP_KERNEL_SERVICE`），由 Clevis 管理员安装；接受同生共死/升级停宿主/永不 `dlclose`；standalone 与 embedded 均交付，共用核心；与 Clevis 侧补齐 §1.9 三集成点（另立任务，不改 Clevis 仓库）。
- B：要求普通 `bundle.clevis` 导入即可内嵌（当前 v2.1 无合法路径：v-kernel 无权重路径/无安全卸载；需等 Clevis 新 lease API，会推迟内嵌，不推荐）。
- C：只做 standalone（违背双宿主已定；仅当 Clevis 无法给 system trust/契约时作为降级，不推荐）。

**Q6（已接受推荐默认，2026-12-25；权重/data_dir 与 Clevis 边界）？**
- **A（推荐默认）**：`<data_dir>/blobs/weights/` 作为 Clevis kernel 预留的原生服务命名空间，主引擎独占写/只读消费；模型两分片（33.740 GiB）hardlink 导入（**不含持久 `.ple` 资产**；PLE 每次启动临时转换到 `services/shallow-infra/tmp/ple/<txid>/` 并 unlink）；`services/shallow-infra/`（含 **`store/` 嵌入式 NexusDB data_dir** 与 **`tmp/ple/` 运行期临时区**）同为预留区；迁移/GC 识别、**不扫描/不打开 store/、不备份 tmp/ple/**、迁移前停引擎并关闭 NexusDB/释放 PLE 映射。
- B：`<data_dir>/services/shallow-infra/weights/`，完全避开 Clevis `blobs/`。
- C：外部权重目录（如现有 `/home/wpp/models/...` 只读注册，不入 data_dir）；迁移/备份另管。

**Q7（仍待确认；参考后端已推荐）？**
- **A（推荐默认）**：必须有 `shallow-infra-backend-ref` + `mock`（CPU 标量，tiny 混合 SSM/注意力/MoE/MTP + KV/SSM/PLE ref、调度/插件组/shm/双宿主无 GPU CI）；**首版不做优化 CPU 推理后端**（但 `cpu_experts` 是 Qwen4 执行回退路径，属 backend/engine 功能，不是完整 CPU 推理后端）。
- B：首版额外交付可完整运行 Qwen4 的优化 CPU 后端（工作量很大；当前已有 llama.cpp CPU/Vulkan 可对照）。
- C：不做 ref/mock（**不推荐**：无 GPU CI/无 oracle/无法测双宿主与 shm）。

**Q8（仍待确认；量化主轴已定，MTP3 阶段门槛推荐 A）？**
- **A（推荐默认）**：P1 必须做目标文件全部类型（Q5_K/Q4_K/Q6_K/Q8_0/IQ4_NL + BF16/F32/F16）+ MTP 接口/tentative KV + **SSM state checkpoint/rollback**/greedy verify 正确性（K=0..3，可默认关）；**P2 默认启用 MTP3 并作为相对现有 llama-server（MTP3）性能验收**；非 greedy MTP 仅在草稿分布支持时启用，否则明确禁用。
- B：P1 就要求 MTP3 默认并达性能门槛（风险大：MoE/PCIe/缓存尚未稳定就叠投机）。
- C：首版先不做 MTP（**不推荐**：现有目标配置依赖 MTP3，无法公平对比/达性能预期）。

**Q9（仍待确认；Clevis v2.1 时间与集成节奏）？**
- **A（推荐默认）**：P1 用 host harness/mock kernel-public 完整测双宿主；P3 等 Clevis v2.1 v10/KernelHarness 与 kernel-public 服务契约可用后做真实 `clevis-host` 集成（Clevis 侧改动另立任务）；不修改当前 Clevis 代码。
- B：更早做 control 插件在当前 main（ABI 6/HostApi 9）的演示：加**临时 v9 适配 shim**（只演示控制面；embedded 仍无法在 main 运行）。
- C：等 Clevis v2.1 全部落地后再做 bundle 集成。

**Q10（仍待确认；监控/日志推荐 A）？**
- **A（推荐默认）**：Prometheus `/metrics`（loopback）+ 结构化 JSON 日志（journald/stdout 或 logs/）；可选 OTLP；不假设已有 Prometheus/Grafana（审计未见）；Clevis 只取 15–60s 聚合快照/审计事件；新增 NexusDB 每表延迟/页/缓存/WAL 队列/占用、**PLE 运行期临时转换/映射/lookup/prefetch/页缓存**、GPU expert cache 槽位/PCIe/host 读、**预测 sidecar/预取/fallback**、SSM state、MTP/SSM 恢复指标；P0 已验证 `rocm-smi` 可用（经 `~/shallow-infra-p0/env.sh`）。
- B：首版就要求本机安装 Prometheus/Grafana/OTel 栈（请提供资源/端口/运维偏好，需额外安装/授权）。
- C：只做 Clevis UI 简要状态（**不推荐**：无法定位 MoE/PCIe/MTP 性能）。

**Q11（已接受推荐默认，2026-12-25；暴露/安全）**
- **A（推荐默认）**：仅 loopback + Bearer token + 禁通配 CORS；新引擎用 8090（示例），现有 8080 llama-server 保留作为回退/基线；切换前不同时占用 GPU；不暴露 LAN。
- B：允许 LAN/其他主机访问（需 TLS 反代/鉴权/限流；请说明客户端）。
- C：像现有服务一样不设 API key（**不推荐**；现有日志已提示无 API key/CORS 全开，应在新引擎修复）。

**Q12（已接受推荐默认，2026-12-25；首版多模型/多 v-kernel）**
- **A（推荐默认）**：单机、1×MI50 16GB、单活跃模型（Qwen4-35B-A3B，排空卸载切换）；standalone 一 vk 一 worker；embedded 一个 `owner_vkernel` 独占；不常驻两个 Qwen4 版本。
- B：首版要求多个模型同时常驻（16GB/60GiB 下基本不可行，除非极小模型）。
- C：首版要求多 v-kernel 共享同一 MI50（需租户隔离/配额，**不推荐**）。

**Q13（已接受推荐默认，2026-12-25；首版功能范围）**
- **A（推荐默认）**：文本 completions/chat（Qwen4 模板）；**vision/mmproj 关闭**；不保证 tool calling/embeddings/多模态；`n=1`、不做 logprobs。
- B：首版必须支持 tool/function calling（请提供目标模型/模板格式/测试用例）。
- C：首版还要 vision（需加载/运行 mmproj + 额外内存/图像输入；会改变首版预算，不推荐）。

**Q14（已接受推荐默认，2026-12-25；插件组拆分策略；主机侧核心路径已 spike 验证）**
- **A（推荐默认）**：默认全部热插件在 `engine` 主组同进程 direct（含 Qwen4 SSM/attention/MoE/backend/GPU expert cache/嵌入式 NexusDB）；把 §2.11.10 主机侧 spike（placement/direct/memfd+SCM_RIGHTS ring/tensor/故障注入/8MiB memlock 复测）并入 P1 生产运行时，并跑通一个 aux 组跨进程 shm 示例（默认部署不拆）；GPU 热路径跨进程拆分等 P4 MI50 HIP IPC/`hipHostRegister` 验证通过后再启用，失败按降级/`CHANNEL_TRANSPORT_UNAVAILABLE` 拒绝。
- B：P1 就要求 GPU 跨进程热拆分（如 sampler/专家缓存拆 worker；依赖 HIP IPC 与 pinned memlock 在 MI50+ROCm 6.3.3 可用，风险高）。
- C：不做进程拆分（**不满足硬要求**；不推荐）。

**Q15（已定，2026-12-25；NexusDB 能力缺口由用户自己的 NexusDB 仓库本地实现）**：
- **决定**：NexusDB 是**用户自己的项目**（`/home/wpp/nexus/NexusDB`），不是外部上游；§10 的 P0/P1 必须 API（固定页池/lease/借用视图/批量零拷贝/原子批写/savepoint/rollback/ephemeral/指标等）在 **NexusDB 本地分支/worktree 实现与验收**；固定基线 `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`；**不在 `shallow-infra` 内 fork**；**`push`/合并 `main` 前需用户同意**（未授权不 push/commit 到 main）；Shallow Infra 以 git commit + `Cargo.lock` 锁定并随 release manifest 记录；嵌入方式为 Rust crate 静态编译（不动态链接、不 RPC）。
- **热路径约束**：**`Table::get/set` 的 Vec 路径不当 KV/SSM 热路径**；P1 必须项未实现/未通过时按 §10.9 阻塞/降级并记录；本任务（v0.5 文档修订）未修改 NexusDB 仓库。
- 原“向 NexusDB 上游请求/提交 API”的 A/B/C 选项作废。

**Q16（已定 A，2026-12-25；KV/SSM 持久化/offload 的进入阶段与默认开关）**
- **A（已定）**：P1 仅逻辑页表/prefix/驱逐/配额/MTP 回滚，运行时默认非持久（ephemeral/relaxed，无 per-token/每 step fsync）；P2 评估 NexusDB 页 offload 到 host/NVMe（默认关，按实测收益）；P3 才做显式快照/持久化（默认关）。
- B：P1 就要求 KV/SSM 落盘/断点恢复（增加 WAL/fsync/恢复复杂度与性能风险）。
- C：首版完全不做 offload/持久化接口（P2/P3 无法利用 NexusDB 存储能力）。

**Q17（已定，2026-12-25；PLE 生命周期 = runtime_convert，不再保留长期 `.ple` 资产）**：
- **决定**：每次启动/模型加载从只读 GGUF `per_layer_token_embd.weight [128,160003584]`（IQ4_NL）经 NexusDB `ple` crate 临时转换为 **`.ple` v1 图像**（`runtime_root/tmp/ple/<txid>/`，NVMe、非 tmpfs、不进 weights root）；校验后 `PleImage::open` 只读 mmap 并**立即 unlink**；映射存活期间仍占约 19.07 GiB（20,480,462,848 B）NVMe 磁盘页到关闭/进程退出；**每次重启/回滚重新转换（不秒切）**；失败/取消删除 txid、崩溃残留由启动清扫。
- **不保留长期资产**：manifest 的 `ple_runtime` 只记来源张量/转换规格，不记持久 `.ple` digest/pin/CRC；不写 weights root、不参与 GC/备份；**不另造 PLE loader**；启动转换时间/峰值临时磁盘/NVMe 吞吐 P1 必测。
- **Gap 重定级**：G-PLE-01/02/05/07 仍 P1（用于运行期转换/校验/读取）；G-PLE-03 compact stride 可后置/非必须；G-PLE-04 持久 catalog/namespace/原子版本/manifest pin/GC **不需要/可后置**（仅保留运行期 PLE table 映射/句柄，用 `ple` crate + engine runtime registry 过渡）。
- 原 Q17 A/B/C/D 选项作废（特别是不再把 `.ple` 放进 weights root 或向外部上游请求 compact 选项）。

### 8.2 需要用户提供 / 授权的信息（按执行前顺序）

| 项 | 用途 | 状态/建议 |
| --- | --- | --- |
| **SSH 实际执行授权/连接方式** | 后续 P1 基准/构建/推理窗口；P0 已用历史会话连接完成并恢复服务 | 当前为密码认证；**不要把密码/密钥贴进对话/文档**；请按你接受的安全方式提供可用会话/临时凭据/操作窗口 |
| **停服窗口与恢复确认** | P0 已在 26s 窗口停/恢复 llama-server（PID 83784→108326 health ok）；P1/P2 串行基准仍需窗口 | 执行前再确认当前 PID/端口/是否有人使用；停后按 `/home/wpp/launch_server.sh` 恢复（已验证） |
| **工具链/系统变更授权** | 用户前缀 ROCm 6.3.3 已在 `~/shallow-infra-p0` 可用（P0 完成） | 后续如需系统直装/sudo、`LimitMEMLOCK` 调高、装依赖，需你授权/输入 sudo；未授权不改系统；外网大文件慢，保留缓存/镜像 |
| **部署细节（Q3，已接受默认）** | `data_dir`、hardlink/只读注册权重、**PLE 运行期临时转换区（`services/shallow-infra/tmp/ple/`，≈19.07 GiB 临时盘，无持久 `.ple` 资产）** 与 store 目录、端口 8090、systemd 服务、`LimitMEMLOCK`/nofile | Q3A 已接受（2026-12-25）；NVMe 216 GiB 足够但须预算（含 builder 峰值/临时盘页）；systemd 系统单元/limits 需 sudo 授权；默认保持 `ulimit -l=8MiB` |
| **Clevis 现状与管理员/system trust** | P3 双宿主/kernel-public 内嵌安装；与 Clevis P4 `nexusdb` 数据面的版本/pin/共存核对 | 当前 Clevis commit/分支/config 根/`data_dir`；是否可获系统信任/管理员安装；v2.1 时间表；P4 nexusdb 计划 |
| **NexusDB API/变更（Q15，已定）** | §10 需新增的 KV 页/事务/PLE 运行期接口/指标 API，在用户自己的 NexusDB 仓库本地分支/worktree 实现与验收；push/merge main 前需用户同意 | **Q15 已定**：不在 Shallow Infra 内 fork，固定基线 `main@2263b60...`；在 `/home/wpp/nexus/NexusDB` 本地分支/worktree 实现（**本任务未改 NexusDB**）；**push/merge main 仍需你明确同意**；`Table::get/set` 不当热路径 |
| **模型拓扑/打包细节** | P0 已解析 GGUF metadata/tensor 表；P1 还需实测 PLE 运行期临时转换（从 GGUF 经 `ple` crate 生成 `.ple` v1 / mmap / unlink / 清理）、SSM state 布局/大小、L40 MTP 张量角色复核 | 文件在 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/`；如对 PLE/SSM/MTP 语义有额外资料请提供；mmproj 忽略 |
| **监控/部署偏好（Q10/Q11/Q13）** | 是否要本地 Prometheus/Grafana、LAN/公网、tool calling/vision | 默认全部不做/不暴露；按需确认 |
| **插件组拆分期望（Q14，已接受默认）** | 同组 direct + 生产化 spike 的 aux shm 示例 + P4 GPU IPC；预测器 sidecar 在 engine 主组同进程 CPU | Q14A 已接受（2026-12-25）；spike 结果见 §2.11.10 |
| **KV 持久化/offload（Q16）与 PLE 策略（Q17）** | P1 默认非持久 KV/SSM；P2 可选 offload；P3 可选快照；PLE 每次启动 runtime_convert（不保留长期资产） | **Q16A 已定、Q17 runtime_convert 已定**（2026-12-25）；不再向外部上游请求 compact 选项（G-PLE-03 可后置） |
| **专家预测器集成与模糊兜底评估（v0.5 新增；v0.6 更新）** | 预测器 checkpoint/导出 int8 验证与 artifact 归属（manifest/release 小文件）；是否进入 P3+ 模糊/低精度兜底评估（有质量代价） | 预测器工作区/ckpt 已就绪（[I7]）；预测 sidecar 默认 CPU 异步、可禁用；**[I8] 已完成 MI50 llama.cpp 真实 PPL 实测：rawsub 破坏约为 skip+renorm 的 50–69%，rawsub 作为第一候选**；但仍是均匀 miss 模拟/乐观上界，**模糊/低精度兜底默认关、默认不纳入 P1/P2；是否开展 P3+ 评估需用户另行确认，且必须真实 PPL/生成/真实缓存轨迹验证**；不阻塞本 v0.6 设计文档 |
| **400K 长上下文 KV 分层评估（v0.6 新增，§5.9）** | 是否进入 P2 离线评估 / P3 可选实现：HBM–host RAM 两级主 KV、indexer key 常驻/量化、共享 LRU 热池、异步预取 | 默认关、不影响首版 8K/F16 基线；不做 SSD 级；不改现有 Qwen4 权重；先做 §3.10.2 #10 离线/微基准，结果出来后再确认是否进 P2/P3 |

**当前默认推进组合（2026-12-25 v0.5）**：**已定/已接受**：Q3A（`/home/wpp/shallow-infra-data` + 两分片 hardlink + PLE 运行期临时转换 ≈19.07 GiB/无持久资产 + 8090 + loopback/Bearer + ≤8MiB 锁页）、Q4A、Q6A（需 Clevis 预留 `blobs/weights` 与 `services/shallow-infra`（含 `store/`、`tmp/ple/`），否则 B/C）、Q11A、Q12A、Q13A（vision 关闭）、Q14A（生产化 spike 的 aux shm 示例；GPU IPC 留 P4；预测器在主组 CPU）、**Q15 = NexusDB 本地分支/worktree 实现（固定基线 `2263b60...`，不 fork，push/merge main 需同意）**、Q16A（P1 非持久、P2 offload 可选、P3 快照可选）、**Q17 = runtime_convert（无持久 `.ple` 资产；每次启动临时转换/校验/mmap/unlink；G-PLE-04 取消）**；**专家预测 sidecar/无阻塞解耦为 P1/P2 主线（先无质量损失），模糊/低精度兜底默认关/后置评估**。**仍待确认（未确认前不作为硬约束）**：Q1A（仅 Qwen4 主轴，dense 可选后置）、Q2A（保持用户前缀 ROCm 6.3.3 `~/shallow-infra-p0`，P0 已验证）、Q5（内嵌系统信任路线细节；D1 已记录双宿主）、Q7A（ref/mock 后端）、Q8A（P1 全目标类型 + SSM checkpoint + MTP 正确性、P2 MTP3 性能）、Q9A（Clevis v2.1 集成节奏）、Q10A（监控/日志）。


## 9. 参考来源与核实状态

所有公开链接访问/抓取日期：**2026-12-25**。下面把“AMD 官方支持”“项目官方文档”“社区/实验路线”“Clevis 内部设计基线”分开，避免把社区实践误读为厂商承诺。

### 9.1 官方来源（AMD / ROCm / LLVM）

| 编号 | 来源 | 用于本文的事实 | 核实方式与状态 |
| --- | --- | --- | --- |
| O1 | [AMD Instinct MI50 (32GB) 规格与驱动页](https://www.amd.com/en/support/downloads/drivers.html/accelerators/instinct/instinct-mi-series/instinct-mi50-32gb.html) | MI50 32GB：Vega20、7nm、3840 SP、60 CU、1725 MHz、FP16 26.5 / FP32 13.3 / FP64 6.6 TFLOPS、INT8 53 TOPS、32GB HBM2、4096-bit、1TB/s、ECC、300W、PCIe 4.0/3.0、2 IF links、92 GB/s 峰值 IF Link 带宽 | 页面已抓取；页面规格字段解析核对 |
| O2 | [AMD 2018-11-06 新闻稿：MI60/MI50 发布](https://ir.amd.com/news-events/press-releases/detail/859/amd-unveils-worlds-first-7nm-datacenter-gpus----powering) | 首发 MI50 16GB HBM2 ECC；MI50 峰值 26.8/13.4/6.7 TFLOPS、1 TB/s HBM2；后续 32GB SKU 以 O1 为准 | 页面已抓取 |
| O3 | [ROCm 5.7.0 Release Notes](https://rocm.docs.amd.com/en/docs-5.7.0/release.html) | 5.7.0 是 MI50 EOS；5.7 是 gfx906 最后一个完全支持版本；之后无新功能/性能优化；bug/安全修复到 2024 Q2 | 页面已抓取，原文核对 |
| O4 | [ROCm 6.0 Release Notes](https://rocm.docs.amd.com/en/docs-6.0.0/release.html) | MI50 在 6.0 进入 maintenance mode；无新功能/优化；bug/安全修复到 2024 Q2 | 页面已抓取，原文核对 |
| O5 | [ROCm 6.3.3 系统要求（Linux）](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.3.3/reference/system-requirements.html) | MI50/gfx906 标记 ⚠️ Deprecated（有限支持，现有功能维持，不再加新功能/优化，未来移除）；官方验证 OS 列表（Ubuntu 24.04.2/22.04.5 等） | 页面已抓取并解析表格 |
| O6 | [ROCm 6.3.3 GPU 硬件规格](https://rocm.docs.amd.com/en/docs-6.3.3/reference/gpu-arch-specs.html) | MI50 16/32GB：GCN5.1、gfx906、60 CU、wavefront 64、64 KiB LDS、4 MiB L2（页面规格；本机 P0 rocminfo 显示 L2 8 MiB，以实测为准，§3.1.2）、16 KiB L1 向量、256 KiB VGPR file、12.5 KiB SGPR、GFXIP 9.0 | 页面已抓取并解析 MI50 行 |
| O7 | [ROCm 6.4.0 系统要求（Linux）](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.0/reference/system-requirements.html) | MI50/gfx906 标记 ❌ Unsupported；图例说明 HIP runtime 可能继续运行但预编译库不受支持、可能报错 | 页面已抓取并解析表格 |
| O8 | [ROCm 6.4.1 系统要求（Linux）](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.1/reference/system-requirements.html) | MI50/gfx906 仍为 ❌ Unsupported | 页面已抓取并解析 |
| O9 | [ROCm 7.0.0 系统要求（Linux）](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.0.0/reference/system-requirements.html)、[7.2.4 系统要求](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/reference/system-requirements.html) | MI50/gfx906 仍为 ❌ Unsupported | 页面已抓取并解析 |
| O10 | [LLVM AMDGPU：Syntax of gfx906 Instructions](https://rocm.docs.amd.com/projects/llvm-project/en/docs-7.2.1/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX906.html) | gfx906 特有指令：`v_dot2_f32_f16`、`v_dot2_i32_i16`、`v_dot2_u32_u16`、`v_dot4_i32_i8`、`v_dot4_u32_u8`、`v_dot8_i32_i4`、`v_dot8_u32_u4`、`v_fma_mix*`；页面无 MFMA 指令 | 页面已抓取，指令表核对 |
| O11 | [LLVM AMDGPU：Syntax of gfx908 Instructions](https://rocm.docs.amd.com/projects/llvm-project/en/docs-7.2.1/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX908.html) | gfx908 出现 `v_mfma_f32_16x16x16f16` 等 MFMA 指令；与 gfx906 页对比支持“gfx906 无 MFMA”的判断 | 页面已抓取，关键字对比 |
| O12 | [LLVM AMDGPU：Syntax of Core GFX9 Instructions](https://rocm.docs.amd.com/projects/llvm-project/en/docs-6.2.2/LLVM/llvm/html/AMDGPU/AMDGPUAsmGFX9.html) | `v_pk_fma_f16`、`v_fma_f16` 属于 GFX9 核心指令（gfx906 可用） | 页面已抓取并 grep 核对 |
| O13 | [AMD MI50 16GB 驱动页](https://www.amd.com/en/support/downloads/drivers.html/accelerators/instinct/instinct-mi-series/instinct-mi50.html) | MI50 系列驱动/规格入口；仅作产品页交叉核对，不用于 ROCm 支持结论 | 搜索/页面摘要核对；完整表格未逐项比对 |

**官方结论汇总**：MI50/gfx906 的硬件规格与指令可由 AMD/LLVM 官方文档核实；ROCm 官方支持在 5.7 完全支持后逐步退出，6.3.3 为 ⚠️ Deprecated、6.4.0 起为 ❌ Unsupported。**没有看到 AMD 官方承诺在 ROCm 6.4+（已核对 6.4.0/6.4.1/7.0.0/7.2.4）上为 gfx906 提供预编译库支持**，因此本文把 6.4+（含已核对的 7.x）仅作为“可能能跑/仅诊断”的路线，不作为首版基线。

### 9.2 项目官方文档（非 AMD 硬件支持承诺）

| 编号 | 来源 | 用于本文的事实 | 核实状态 |
| --- | --- | --- | --- |
| P1 | [vLLM GPU Installation 文档](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) | vLLM 官方 ROCm 支持 GPU 列表（MI200/MI300/MI350/Radeon RX 7900/9000/Ryzen AI MAX 等）不含 MI50/gfx906 | 页面已抓取；支持列表核对 |
| P2 | [llama.cpp Build 文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) | HIP 构建方式（`-DGGML_HIP=ON -DGPU_TARGETS=gfx906` 等，文档示例为 gfx1030）；Vulkan 后端构建 | 原始 markdown 已抓取；gfx906 构建需 P0 实测 |
| P3 | [GGUF 规范（ggml）](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | GGUF 结构、自描述 metadata/tensor、mmap 兼容、量化类型枚举（F16/Q4_0/Q8_0/Q4_K/Q6_K 等） | 原始 markdown 已抓取；Q4_K/Q6_K 具体块布局实现时以 ggml 源码为准 |
| P4 | [llama.cpp quantize 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) | Q4_K_M/Q6_K/Q8_0/F16 等量化命名/用法与质量/大小权衡示例 | 原始 markdown 已抓取 |
| P5 | [ROCm 5.7.0 Release Notes（同 O3）](https://rocm.docs.amd.com/en/docs-5.7.0/release.html) | 仅作为工具链历史支持引用；不代表 5.7 在当前新内核/新发行版上可直接运行 | 已核对；目标机兼容需 P0 实测 |

**说明**：llama.cpp 的 HIP/Vulkan 后端、GGUF 量化是项目/社区可用路线，**不是 AMD 对 MI50 的官方 ROCm 支持**。本文把它们作为同机基线/格式参照，而不是发布依赖。

### 9.3 社区/实验路线（仅观察，不纳入承诺/验收）

| 项 | 说明 | 状态 |
| --- | --- | --- |
| gfx906 社区 vLLM fork（例如 [ttdxq/gfx906-vllm](https://github.com/ttdxq/gfx906-vllm)、[David-Lzy/vllm-gfx906](https://github.com/David-Lzy/vllm-gfx906) 等） | 社区维护的 gfx906/vLLM 实验分支，可能含自定义 kernel/ROCm 适配；版本、数值、维护者与性能不可控 | 仅搜索可见，未构建/未运行/未审计；不纳入基线 |
| `HSA_OVERRIDE_GFX_VERSION=9.0.6` 等伪装/绕过 | 现有 `~/q4train/env.sh` 即带此设置（仅用于其 PyTorch 环境）；可能掩盖 ISA/ABI 问题，非 AMD 官方发行版支持 | 仅作 P0 运行库 smoke/诊断，不进系统环境/生产发布路径 |
| 社区 ROCm 独立打包/便携 prefix（非容器） | 在主机上解包到用户目录使用，不采用容器；宿主 `amdgpu`/KFD 与用户态组合需逐台验证 | 仅作 Q2 可移除 6.3.3/5.7.x prefix 的候选思路；**本文不声称已在 Ubuntu 26.04 上可用** |
| MI50 二手卡超频/改 BIOS/自定义散热等 | 与软件架构无关，可能影响稳定性/温度/功耗 | 不在本文范围；P0 记录实际硬件状态 |
| [P6] MiniMax-M4 技术报告与报道（[arXiv:2612.11484](https://arxiv.org/abs/2612.11484)、[HTML v1](https://arxiv.org/html/2612.11484v1)、[InfoQ《从 2.74 万亿参数到 4 KiB》](https://www.infoq.cn/article/NTxq8Uv8WvrSYGxUdrCH)） | 2.74T MoE、68 个注意力层全用 MSA2、1M 上下文；**MSA2**：Shared-KV MQA（128 query heads 共享 1 KV head；每 token 每层 1 个 256 维共享向量、K/V 共用；RoPE 只作用 64 维、V 为非旋转 192 维）、16-token 细粒度块稀疏（选 128 块=2048 token）、compressed multi-head indexer（16 index query heads、单 128 维 index key head、4 个 index key 学到的加权和压成 1 个，4× 降计算/key cache）、2 层 lookahead（用 `x'_{n-2}`，独立每层参数；不训练直接套 RULER-32K 81.8→70.2，继续训练后 128K 99.8%） | 论文/HTML/InfoQ 已抓取；**仅作 §5.9 架构借鉴，不纳入 Shallow Infra 承诺/验收**；M4 是不同模型与规模，不能直接推导 Qwen4 收益 |
| [P7] MFlashKV（[arXiv:2612.09588](https://arxiv.org/abs/2612.09588)） | model–storage co-design：全量 KV 放 SSD，index/开头块/最近上下文/高频块留 HBM；8-bit KV 256 B/token→16 token 块=4 KiB=1 SSD page；每 GPU 一个跨层跨请求的精确 LRU HBM 池并由 prefill 预热；GPU 驱动批量异步 SSD 读（无 per-I/O CPU）；相对 Janus 吞吐 1.5–1.8×、单输出 token 延迟降 48–52%；依赖 trained lookahead 与 learned index compression | 论文已抓取；**用户明确不做 SSD 级**，只借共享 LRU 热池/prefill 预热/批量异步搬运思想到 host RAM（§5.9）；不纳入验收 |

### 9.4 内部基线与实测审计（已读取，非公开网页）

- [I1] `/home/wpp/nexus/clevis/artifacts/multi-instance/design.md`（Clevis kernel/v-kernel 设计 v2/v2.1，基线 `main@bc688b4a01d021d0ce35e55287cbcbcb0f0ad498`）：已核对 §0.2 结论、§2 kernel/v-kernel 职责与不变量、§3.3 kernel 数据协议、§3.6-3.8 数据/审计/性能、§4.1-4.2 layer/LibraryCache、§5.1-5.7 config 根/data_dir/插件状态/迁移、§6.1-6.2 仓库/信任、§7.1-7.5 共享库/ABI/卸载/兼容。**该设计明确“未落地为生产代码”**。
- [I2] 当前 Clevis 代码核对：`crates/foundation/clevis-abi/src/lib.rs`（`ABI_VERSION=6`、`HOST_API_VERSION=9`、descriptor/validate 规则）；`crates/foundation/clevis-manifest/src/bundle.rs` 与 `doc/rpc-v1.md`（`bundle.clevis` 语法/校验）；`crates/runtime/clevis-core/src/loader.rs`（`dlopen RTLD_LOCAL|RTLD_NOW`、descriptor/hash 校验）；`crates/foundation/clevis-trust/src/lib.rs`（SHA-256/Ed25519 校验）；`doc/code-layout.md`。仓库状态：clean、HEAD `bc688b4a...`（本修订末复核）。
- [I3] `/home/wpp/.minimax/bunny/artifacts/inference-framework/MI50_ENV_AUDIT.md`：2026-12-25 21:20–21:23 对 `wpp@192.168.31.121` 的 SSH 只读审计（未装包、未停服、未跑 GPU 计算/基准）；作为过程记录保留；**工具链/预算/模型口径已被 [I5] 修正**（如原“11GiB host cache”误读、NVMe 从 218→216 GiB）。密码/私钥/API token 不在报告/本文中。
- [I4] **NexusDB 只读参考（用户自有项目；v0.5 起 §10 缺口在本地分支/worktree 实现/验收）**：`/home/wpp/nexus/NexusDB` `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`（已核对 HEAD、未修改；不在 Shallow Infra 内 fork；push/merge main 前需用户同意）。读取文件：`crates/ple/SPEC.md`、`crates/ple/Cargo.toml`、`crates/ple/src/{lib,header,layout,image,mmap,builder}.rs`、`crates/ple/src/import/{mod,pack,gguf,safetensors}.rs`、`crates/ple/src/bin/ple_tool.rs`、`crates/ple/tests/bench_latency.rs`、`docs/EMBEDDED-KV.md`、`src/lib.rs`、`src/table/{kv,async_api,scan}.rs`、`crates/storage/src/wal/types.rs`、`crates/storage/src/lib.rs`。事实：`.ple` v1 规格（128B header、`DATA_OFFSET=4096`、token-major、`stride=align64(layers×layer_bytes)`、dense/blocked 含 IQ4_NL(32/18)/Q4_K/Q5_K/Q6_K/Q8_0 等、CRC32C、builder temp+fsync+rename、原子替换规则、单文件统一 `RowLayout`、GGUF/safetensors importers 与 `ple_tool inspect|pack`）；`ple` crate v0.1.0 `publish=false` 且根 `nexusdb` 未依赖/未重导出；嵌入 API `NexusDb`/`EmbeddedOptions`/`Database`/`Table`/`TypedValue`/`EmbeddedError`、`WalMode::{Off,Periodic,Strict}`、`close` 的 `ActiveHandles`、单 data_dir 单嵌入进程；内部 storage 模块（`alloc/extent/handle_table/page_pool/pager/snapshot/segment_txn/wal` 等）未通过嵌入 API 暴露，适用性待 P0/P1 验证。
- [I5] `/home/wpp/.minimax/bunny/artifacts/inference-framework/MI50_P0_BASELINE.md`：2026-12-25 22:03 CST 的 MI50 P0 基线报告（任务 `mvs_0944a09bc00f4c749289bcc689f9232f`）：用户前缀 ROCm 6.3.3（无 sudo/无系统改动）、停 llama-server 26s 窗口并恢复（PID 108326）、HBM/GEMV/GEMM/ISA 微基准、Qwen4 GGUF 只读解析与预算对账、直部署就绪度。仅改动 `~/shallow-infra-p0` 与 `/tmp`；未改 `~/llama-src`/`~/models`/`launch_server.sh`/系统包；无密码/私钥/API token。本文 §3.1/§3.2/§3.3/§3.10 的 P0 实测数据与 §3.10.2 P1 优先微基准口径均来自该报告。
- [I6] `/home/wpp/.minimax/bunny/artifacts/inference-framework/plugin-group-spike/REPORT.md`：2026-12-25 插件组/进程分裂/共享内存最小 spike 报告（任务 `mvs_c0c1425b40924f1cabdad5829175e999`）：本地 Linux 原型（非生产运行时、非 MI50、未集成 Clevis）；33 placement 测试 + 5 种握手字段注入；3 个真实 cdylib direct ABI；owner+worker memfd(16,859,136 B)+`SOCK_SEQPACKET`/`SCM_RIGHTS`、握手后关闭/删除 bootstrap socket、双向 SPSC ring + 4×4MiB tensor、futex 背压/空闲、seq/checksum/epoch/槽状态机、心跳 ~193ms、8MiB memlock 复测；明确未做 GPU/HIP IPC、pinned、Clevis、生产运行时。本文 §2.11.8/§2.11.10 引自该报告。
- [I7] **专家预取预测器与会话来源（离线评估，非 MI50 实测）**：① AMD Radeon Cloud 会话 `mvs_7c459dd51a8c471693168e35df3fe695`（标题“检查本地 AMD CLI 能否连接”）与 `session_94d4e372-e6a0-4b44-9580-f5116892848b`（“解决专家不明确且大于50%的问题”）；② 工作区 `/home/wpp/.minimax/sessions/mvs_7c459dd51a8c471693168e35df3fe695/workspace/expert-predictor/`：`DESIGN.md`、`PLAN.md`、`README.md`、`predictor_models.py`、`train_predictor.py`/`train_predictor_v2.py`、`tools/router-trace/`、`results/v2_dataset_stats.json`、`results/v2_ckpts/ds_v2_p512_e30_metrics.json`、`results/v2_split_cache.json`/`v2_split_cache_noprefetch.json`/`v2_split_static.json`、`results/p2_ckpts`/`p2_cache_*`/`p2_thr*`、`results/v2_scale_cache_*`、`results/ckpts/ds_v2_p512_e30.pt`（84,279,593 B；sha256 `6145077291fcc1e76d47346ef6f1922a362c8eeae31436b60c6c7dc10a69a3e3`）、`results/ckpts/p2_shared_film_p2048_wce1.pt`（21,661,591 B；sha256 `cb07062520f1c9a3bc17ece68c32f78e24bf640610f3f6a5328746202df8012a`）。核对事实：训练/评估与本地同一 Qwen4-35B-A3B UD-Q4_K_XL 两分片同源；1000 prompts / 242,245 decode steps（train 193,582 / val 24,494 / test 24,169）；逐层 MLP 21.04M 参数 val recall@8/16/32/50=0.5371/0.7164/0.8475/0.9057、weight_recall@8/16/32/69=0.5904/0.7524/0.8681/0.9452；紧凑 shared_film h2048+weighted-CE 5.41M、val WR@69=0.9435、等上传约差 0.075pp；缓存回放 val cold（138 槽/层、MRU/touch、thr=0.01）unified_pred80（H=0,B=80）demand miss 9.28/token、命中率 97.10%、上传 17.36 专家/token ≈34.58 MiB/token、权重损失均值 2.358%（无预取 3.58%；H=69 split69_pred80 2.79%/39.21 MiB/token）；原会话补充统计：平均置换 17.13 槽/token、槽寿命约 322 tokens、占用 137.74/138；旧会话含 skip+renorm/rank9+ 替代/低精度常驻副本估算（旧 4-prompt 轨迹；非 v2 重跑）。**以上均为离线评估/权重损失代理，不是真实 PPL/生成质量/tok/s，未在 MI50 或真实 llama.cpp 运行时验证；[I7] 未在本任务中修改。**（**v0.6 更正**：[I7] 旧会话的 rank9+ 替代误差代理结论已被 [I8] 真实 PPL 推翻，见下。）
- [I8] **专家兜底真实 PPL 实验（MI50 llama.cpp，2026-12-26；真实 Qwen4 PPL，不是 Shallow Infra 引擎实测）**：工作目录 `/home/wpp/moe-exp/`（MI50 环境 `wpp-To-be-filled-by-O-E-M`）：`RESULTS.md`、`moe_exp.patch`、`corpus/corpus.txt`、`logs/`、`results/`（`base_logits.bin` 5.8 GB 可删、`paired_diff.json`、`gen_*.json`）、`llama-graph.cpp.orig`/`llama-graph.h.orig`；本项目副本见 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`。在 `/home/wpp/llama-src/src/llama-graph.cpp` 的 `build_moe_ffn` 加环境变量开关：`LLAMA_MOE_EXP_MODE=none|skip_renorm|rawsub`、`LLAMA_MOE_EXP_RATE`（每被选槽位 miss 概率）、`LLAMA_MOE_EXP_SEED`；只作用主栈 0–39 层（排除 L40 MTP），按 `(层, 位置, 槽位)` 确定式生成同一 miss 掩码供 skip 与 rawsub 配对共用；`RATE=0` 与 baseline 完全一致（KL=0、top-1 一致 100%）。`skip_renorm`=被 miss 的 top-8 权重置 0、存活重归一化（全 miss 时 MoE 分支输出 0）；`rawsub`=把 miss 的 top-8 概率置 `p−1e9` 后重新 `ggml_argsort_top_k(8)`，空槽由未入选专家 rank9、10…（互不重复）补上，权重用原始 router 概率并归一化。评测语料 46 个 512-token chunk（中文散文+数学题解+英文文档+代码，共 23,552 token，11,730 个 next-token 位置）；生产同配置（`-ngl 99 --n-cpu-moe 40 --moe-cache-mib 11000 -fa on -ctk/-ctv f16 -ot per_layer_token_embd=CPU --load-mode none --lazy-mode on`）；perplexity 用 `-c 512 -b 512 -ub 512` 不走 MTP；KL 模式 base PPL 3.4596（非 KL baseline PPL 3.4682±0.0781）。结果：3% miss（9.7 专家/token）skip PPL 3.6420（+5.27%±0.85%，KL 0.1945，top-1 88.39%）vs rawsub 3.5500（+2.61%±0.80%，KL 0.1829，top-1 88.65%）；7.5%（24.1）skip 3.8241（+10.54%±1.16%，KL 0.3332，top-1 84.27%）vs rawsub 3.7113（+7.28%±1.10%，KL 0.3170，top-1 84.85%）；20% 压力（64.3）skip 4.7860（+38.34%±2.14%，KL 0.6823，top-1 76.17%）vs rawsub 4.2990（+24.26%±1.79%，KL 0.5914，top-1 78.59%）；同掩码 per-chunk 配对 skip−rawsub Δln 比 +0.0256±0.0063（t=4.1）、+0.0299±0.0082（t=3.6）、+0.1073±0.0147（t=7.3），rawsub PPL 损伤约为 skip 的 50%/69%/63%。**局限（必须保留）**：miss 为均匀随机模拟（非真实 GPU cache/LRU/预测器轨迹；只按离线漏检率校准量级；未模拟时间相关性/热点/MTP3 并集放大）；rawsub 是乐观上界（不检查替补是否真驻留 GPU；离线 rank9 已缓存仅 84.6%；真实系统偶尔只能取更低 rank 或退回 skip；slotsub 未测）；同 chunk 内位置掩码固定、46 chunk 重复同一位置模式，chunk 级标准误可能低估方差；单 seed；PPL/KL 是分布偏移非任务准确率；语料混合；未评估性能/工程收益（额外 top-16 排序、替补驻留）；perplexity ctx 512（生产 8192）、L40 未加掩码。greedy 生成抽测（4 prompt、384 token、含 MTP3）：各变体与 baseline 很早分叉（公共前缀 0–198 字符），字符相似度不适合作质量指标，未见明显错答（注水题 7 个配置均答 24 小时；Fibonacci 代码 base 与 rawsub@20% 均可运行返回 `[0,1,1,2,3,5,8,13]`），仅定性参考。**实验结束后曾用 `/home/wpp/launch_server.sh` 原样恢复（pid 150814，`127.0.0.1:8080/health` ok，不带实验环境变量）；2026-12-26 用户要求 llama-server 默认关闭（避免占用 GPU/机器寿命），现已停止（pgrep 无进程、8080 未监听、VRAM 已释放；无 systemd/autostart 自启动项），仅在需要时用 `/home/wpp/launch_server.sh` 按需启动。**
- （v0.5 记录）当时只修改 `/home/wpp/.minimax/bunny/artifacts/inference-framework/ARCHITECTURE.md`；未修改 Clevis 仓库、NexusDB 仓库、`expert-predictor` 工作区、`MI50_ENV_AUDIT.md`、`MI50_P0_BASELINE.md`、plugin-group-spike 文件或任何目标机文件/生产代码。**v0.6 修订范围见上方“文档核验（v0.6）”**（只改 `shallow-infra` 文档，bunny 副本未同步）。

### 9.5 待验证 / 未核实事实清单（不要当已确认）

| 项 | 当前状态 | 验证方式/负责阶段 |
| --- | --- | --- |
| 目标主机基本事实（OS/kernel/CPU/RAM/GPU/设备权限/现有服务与模型文件） | **已由 [I3] 只读审计 + [I5] P0 复核确认**（NVMe 216 GiB、VRAM 15.984 GiB 等） | 执行时复核 PID/端口/启动脚本未变 |
| Ubuntu 26.04 + kernel 7.0.0-56 上用户前缀 ROCm 6.3.3（hipcc/rocminfo/rocm-smi/gfx906 code object/HIP smoke/hip_bench） | **P0 已实测通过（[I5]）**；依赖 `~/shallow-infra-p0/env.sh` + syslibs（libxml2.so.2/libicu74），系统无 clang（ROCm clang 18/gcc 15.2） | P1 继续使用该前缀；系统直装仅在 prefix 失效时另议 |
| 空闲 VRAM / HBM read/copy/write / launch 基线 | **已测（[I5]）**：idle VRAM 0.491 GiB（桌面）/可用 15.493 GiB；read 837.62 GB/s、copy 758–759、write 605–612；空 kernel 1.806/2.551 µs，sync 12.572 µs | P2 校准；持续负载另测 |
| gfx906 朴素 FP16 GEMV/GEMM 与 ISA | **已测（[I5]）**：GEMV 最高 415.88 GB/s、GEMM 最高 2.955 TFLOPS（11.2%×26.5）；ISA 0 mfma/dot2/dot4/pk_fma_f16、258 `v_fma_mix_f32`；max_rel ≤5e-6 | 仅朴素原型；不作为优化上限 |
| Qwen4 GGUF 两分片结构/量化/预算对账 | **已解析（[I5]）**：`qwen4exp` 41 层=30 SSM+10 全注意力（L3,7,…,39）+L40 MTP；hidden 2048；256 专家/top-8；expert/shared FFN 512；16/2 heads；key/value 256；33.740 GiB；PLE `[128,160003584]` IQ4_NL 10.729 GiB；量化分布；旧服务 VRAM 14.263 GiB / GTT 20.239 GiB；`--moe-cache-mib 11000` 为 GPU expert cache；KV ~176 MiB 上界 | P1 对照 llama.cpp/模型实现复核图语义 |
| PLE/ngram 语义与图集成（`per_layer_token_embd`、`ngram_size=3`、`heads_per_ngram=8`、`ple.layers=[1]`、16 heads、head_offsets、IQ4_NL 行解码公式/输出注入每层方式） | **metadata/名字/形状已解析；具体图语义/解码/数值未验证** | P1 对照 llama.cpp/模型实现 + 数值对拍 |
| PLE 运行期临时转换/大小/读取（v0.5 runtime_convert） | **未验证**：按 v1 规则 `4096+160003584×128 = 20,480,462,848 B ≈19.07 GiB`（原 10.729 GiB + stride padding）；每次启动从 GGUF 经 `ple` crate 转换的耗时/峰值临时磁盘（读取 10.729 GiB + 写入 ≈19 GiB）/NVMe 吞吐未测；单张量名 `per_layer_token_embd.weight` 与 importer/`ple_tool` 兼容性未知；mmap 后 unlink 的映射可用性/盘页释放/崩溃残留清理未实测；IQ4_NL 行解码/prefetch/缺页未测 | P1 优先微基准 #5（§3.10.2）；§10.6 G-PLE-01/02/05/07；不保留长期 `.ple` 资产 |
| Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL 反量化 GEMV / MoE 分组专家 | **未验证**（P0 仅 FP16 原型） | P1 优先微基准 #1（§3.10.2）；对照 837.62 GB/s read 峰值与 FP64 |
| PCIe host↔GPU 带宽与 `hipHostRegister`/pinned 在 8MiB memlock 下的行为 | **未测**（P0 未测 PCIe；spike 仅主机 shm 不依赖 memlock） | P1 优先微基准 #2；P4 MI50 专项（`hipHostRegister`/HSA 记账、HIP IPC） |
| Host RAM 读带宽（L0–L39 19.922 GiB host tier）/ NVMe 冷读 | **未测** | P1 优先微基准 #3 |
| GPU expert cache 命中率/上传字节/token；`gpu_cache_experts` vs `cpu_experts` 真实性能 | **未测**；现有 10.742 GiB 档覆盖 52.6% 专家（≈5,520 槽=40×138，离线回放 H=0/B=80 见 [I7]）；真实路由/PCIe/host 读未知 | P1 正确性 + 微基准 #1–#3/#9 → P2 性能定 `auto` 默认（§3.10） |
| 专家预测器离线评估（[I7]） | **离线已完成，非运行时**：v2 1000 prompts/242,245 steps、val 24,394 pairs；逐层 MLP 21.04M 参数 val WR@69=0.9452；H=0/B=80/thr=0.01 代理权重损失 2.358%（无预取 3.58%）、demand miss 9.28/token、命中率 97.10%、上传 17.36 专家/token≈34.58 MiB/token；test split 未用；int8 对 v2 ckpt 未重验 | P1 微基准 #8；P2 真实 llama.cpp/MI50 A/B（PPL/生成质量/tok/s）；不得把代理指标写成质量/PPL 结论 |
| 专家预测器运行时（CPU 延迟/probs 回传/槽位并发/IN_USE/双缓冲/分支预取/MTP3 交互） | **未验证**：离线回放只模拟逻辑 LRU，未模拟 in-use 锁/并发 DMA/分支；老 Xeon E5-2670 v2（无 AVX2）CPU 推理延迟未测；router probs 异步回传不引入每层 synchronize 未验证；no-blocking 未实测 | P1 微基准 #8/#9；P2 集成 A/B 与指标（demand_miss_wait_seconds/槽位状态/分支丢弃）；§2.12/§3.5.7 |
| 模糊/低精度兜底（rawsub / skip+renorm / 显存低精度常驻副本） | **部分实测（[I8]，llama.cpp）+ 默认关**：[I8] 真实 PPL：rawsub 破坏约为 skip+renorm 的 50–69%（3%/7.5%/20% miss：+2.61%/+7.28%/+24.26% vs +5.27%/+10.54%/+38.34%），旧“rawsub 误差代理比 skip 差 21–50%”作废；skip+renorm 旧丢权代理（3.34–3.91%、静态冻结 33.84%）与低精度 50/50 Q4+IQ2 估算（14.5–15.8 GiB >11.9 GiB 不可行；可行方案 5.5–6 GiB Q4 热+~70% IQ2≈12 GiB）仍未量化验证；**[I8] 局限**：均匀随机 miss、rawsub 乐观上界（rank9 已缓存 84.6%）、固定位置掩码重复、单 seed、PPL/KL 非任务准确率、ctx 512、仅主栈 0–39 层、性能/工程成本未测 | P3+ 可选评估（用户另行确认，默认关；若评估 rawsub 优先）；真实 PPL/生成/边界样本 + 真实缓存轨迹 + 引擎实测；GGUF 整层 3D 专家拆分/索引重排成本高 |
| 400K 长上下文 KV 分层 / indexer key 量化 / 主机侧预取（v0.6 新增，§5.9） | **未验证/默认关（候选）**：容量账为粗估（主 KV 8.39 GiB@400K；indexer key cache F16 ≈4.2 GiB@400K，FP8/INT8 ≈2.1/1.05 GiB）；indexer 图语义/精确字节、INT8/FP8 top-k 召回与 PPL、host RAM↔HBM 带宽与延迟、超集预取命中率/demand miss、HBM 预算与 GPU expert cache 档位冲突均未测；不做 SSD 级；不改现有 Qwen4 权重（shared-KV MQA/学习式 index 压缩/2 层 lookahead 需重训） | P1 微基准 #10 + #2/#3/#7；P2 离线/原型；P3+ 可选启用；默认 8K/F16 不变 |
| MTP3 接受率、验证额外专家并集、SSM checkpoint 恢复、非 greedy 采样 | **未测**；`--spec-draft-n-max 3`、L40 nextn 层为目标 | P1 greedy K=0..3 对拍（含 SSM state 恢复）；P2 性能/接受率 |
| SSM state 大小/布局（30 层 recurrent/conv/hyper-connection/indexer 状态）+ MTP 峰值 | **未计算/未验证**（本文不编造字节数；KV 上界仅 ~176 MiB） | P1 模型插件按 metadata 计算 + 预算闭合（§3.10.2 #7） |
| 新引擎在 15.984 GiB VRAM（可用 15.493）/60GiB RAM/216GiB NVMe 的完整预算闭合（GPU expert cache 档位/≈5,520 槽、PLE 运行期临时转换 ≈19.07 GiB + builder 峰值/unlink 后盘页、预测器 ~21MB 主机内存、NexusDB store/页缓存） | **未验证** | P1 加载/预算实测；超限时下调 cache/上下文/并发 |
| NexusDB 嵌入公开 API 能力/性能（页/块、lease、借用视图、批量、原子批写、savepoint/rollback、COW 快照、GPU 注册缓冲、ephemeral/relaxed、namespace/配额/指标/故障注入） | **只读核对 main@2263b60**：公开 API 仅 Table(Vec 路径)/WalMode/close 等；内部 storage 模块未暴露且适用性未验证 | P0/P1 smoke + **§10 本地分支/worktree 实现与验收（NexusDB 属用户自有项目；不在 Shallow Infra 内 fork；push/merge main 需同意）**；P1 必须项未实现/未通过按 §10.9 阻塞/降级 |
| NexusDB store 独占锁/close/恢复语义（`ActiveHandles`、单 data_dir 单嵌入进程、WalMode Off/Periodic/Strict 的 fsync/丢失窗口） | 文档已读；**真实双开/崩溃重开/fsync 观测未实测** | P1 优先微基准 #6；§10.4/§10.5 |
| PLE 运行期 table 映射/句柄/热接口（原持久 catalog/namespace/原子版本/manifest pin/GC 已不需要） | **未实现/需新增**（`ple` 独立 crate，根 `nexusdb` 未依赖/未重导出；G-PLE-05）；运行期转换/校验/清理工具 G-PLE-07 未实现 | §10.6；P1 用 `ple` crate + engine runtime registry 过渡（不算另造 loader）；G-PLE-04 持久 catalog 取消 |
| 插件组 spike 已实测 vs 未做 | **主机侧 direct/shm 路径已实测（[I6]）**（非 MI50/非生产运行时）；**未做**：GPU/HIP IPC、pinned/HSA memlock 记账、Clevis embedded、生产运行时/supervisor/epoch 恢复、写一半 tensor 崩溃恢复、只读 mprotect、形式化/fuzz | P1 并入生产运行时；P0/P1/P4 做 MI50 pinned/GPU IPC 专项 |
| GPU/HIP IPC（`hipIpcGetMemHandle/hipIpcOpenMemHandle`、跨进程 event/stream/doorbell） | **未验证**（spike 未调用 HIP/ROCM/HSA） | P0 可选 smoke / P4 专项；失败按 §2.11.5 降级/`CHANNEL_TRANSPORT_UNAVAILABLE` |
| `ulimit -l=8MiB`/nofile 1024 下 pinned ring 上限；是否/如何授权提高 `LimitMEMLOCK` | 约束已确认；host shm 在 8MiB 下通过（spike）；pinned/HSA 锁页未测；提高未授权/未执行 | 首版锁页总量 ≤8MiB；systemd 调整需用户授权 |
| Clevis v2.1 HostApi v10/`kernel_data_call`/`kernel_service_call`/`layer`/`pinned_until_exit`/kernel-public 服务配置与生命周期 | **设计项，当前 main 未实现** | 等 Clevis v2.1 SDK/KernelHarness；Q9/P3 |
| `<data_dir>/blobs/weights/` 预留、`services/shallow-infra/store/` 与 `tmp/ple/` 原生服务区、hardlink 导入与 PLE 运行期临时转换/不备份语义 | **Q3A/Q6A 已接受默认；仍需 Clevis 侧/管理员/用户执行前确认** | Q3/Q6；本任务不改 Clevis/目标机；PLE 无持久 `.ple` 资产 |
| 与 Clevis P4 `nexusdb` kernel 数据面的版本/pin/构建/同进程共存 | **未核实**（Clevis v2.1/P4 未落地） | P3/P4 核对；独立 data_dir/实例/锁；§10.8 |
| 现有 llama-server Vulkan Qwen4 基线 TTFT/TPOT/tok/s/接受率 | **未测**（P0 未发推理请求；仅资源对账与恢复验证） | P1/P2 短 HTTP 测试或独立 bench（不改生产目录）；作为 P2 对比门 |
| 新引擎端到端 Qwen4 吞吐/TTFT 与 llama-server 90% 门槛 | **未验证**（引擎未实现） | P2 实测校准；不把未测数字写承诺 |
| 本机是否已有/需要 Prometheus/Grafana/OTel | 审计未见；偏好**未确认** | Q10 |
| MI50 的 P2P/Infinity Fabric/集合通信（多卡） | **未核实**；规格页列 IF Link，软件支持未知 | P5 spike；不在首版 |
| 社区 gfx906 vLLM fork 质量/性能/维护性 | **未验证**；仅观察 | 不纳入验收 |
| tool calling/vision/embedding 是否首版必须 | **未确认** | Q13；默认 vision 关闭、不保证 tool calling |


---

## 10. NexusDB 能力缺口与本地实现计划（Gaps）

> **所有权与基线（v0.5）**：NexusDB 是**用户自己的项目**（`/home/wpp/nexus/NexusDB`）；本文件只读核对 `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`（§9.4 [I4]）。**§10 的缺口在 NexusDB 本地分支/worktree 实现与验收**：固定基线 `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`；不在 `shallow-infra` 内 fork；**push/合并 `main` 前需用户同意**；本任务（v0.5 文档修订）未修改 NexusDB。状态只用三档：**已有** / **需新增** / **待 P0 实测**。API 为本地实现工作名/语义建议（非冻结签名）；Shallow Infra 不假设未提供 API 存在，也不在引擎内重造 NexusDB KV/PLE 引擎；**`Table::get/set` 的 Vec 路径不当 KV/SSM 热路径**。**KV/SSM 热路径的 attention/state 执行仍在 GPU HBM；NexusDB 只负责逻辑页/状态表/映射/存储缓存/持久化/配额，不在 kernel 循环内；GPU expert cache/host tier/CPU 预测 sidecar 不进 NexusDB。** 编号 G-* 供 P0/P1 验收与本地实现 commit/评审引用；P1 必须项未实现/未通过按 §10.9 阻塞或降级。

### 10.1 已核对现状（只读，NexusDB main@2263b60）

**已有（`nexusdb` 嵌入 API，§9.4 [I4]）**：

- `NexusDb::open(EmbeddedOptions { data_dir, num_shards, chunk_cache_size, wal_mode, io_backend, page_size })`；`EmbeddedIoBackend::{StdFs, IoUring}`；`page_size` 支持 4/8/16/32 KiB（`create_database_with_page_size`/`create_table_with_options`）。
- `Database::{table, create_table, create_table_with_options, create_vector_table}`；`Table::{set, get, del, set_many, get_many, get_typed, set_async, get_async, set_many_async, get_many_async, list*, get_typed_*, ...}`；`TypedValue`；`EmbeddedError`。
- `Table::get` 返回 `Option<Vec<u8>>`（内部 `[tag u8][payload]`，get/get_many 剥 tag）；`set_many` 按 shard 分组、逐项返回结果（**非原子事务**）；`get_many` 保持输入顺序；async 变体基于 Vec 批量请求；扫描按 BTree 键序、仅 String 键空间。
- `NexusDb::flush()` 同步刷所有 shard；`close(self)` 消费引擎，若有 `Database`/`Table` 克隆存活返回 `EmbeddedError::ActiveHandles`；文档要求同一 `data_dir` 单嵌入进程独占、重开需相同 shard 数；`WalMode::{Off, Periodic, Strict}`：Off 无 WAL（丢失窗口 ≈10s 刷盘周期）、Periodic 默认约 1s fsync、Strict 每批回复前 fsync + 组提交。
- `crates/ple`（`ple` v0.1.0，`publish=false`）：`.ple` v1 图像（128B header + DATA_OFFSET 4096、token-major、stride align64、dense/blocked 含 IQ4_NL(32/18)/Q4_K(256/144)/Q5_K(256/176)/Q6_K(256/210)/Q8_0(32/34) 等、header/data CRC32C、不可变原子 rename）；`PleImage::{open, token, layer, prefetch_token, prefetch_tokens, warmup, verify_data_crc, is_locked, generation}`（只读 mmap `MAP_SHARED`、`MAP_POPULATE`/hugepages/best-effort mlock）；`PleBuilder` 流式写 O(1) 内存；GGUF/safetensors importers 与 `ple_tool inspect|pack`（单输入 + `--pattern 'blk.{layer}.ple.weight'`，v1 要求单文件所有 layer 同一 `RowLayout`）。

**待 P0 实测（内部存在但未公开/未验证）**：

- 内部 storage 模块 `alloc`（`FreePageQueue`/`PidAllocator`/`VpidAllocator`）、`extent`、`handle_table`、`page_pool`、`pager*`、`snapshot`、`segment_txn`、`wal` 等存在，但未通过嵌入 API 暴露；其可复用性、线程安全与性能**待 P0 实测/评估**（不能假设可直接满足 KV/SSM 页 API）。

**未集成/缺口总览**：

- 根 `nexusdb` crate **未依赖、未 re-export `ple`**；运行期 PLE table 映射/句柄与热接口（G-PLE-05）仍待补；**v0.5 起 PLE 不保留长期资产，持久 catalog/namespace/原子版本切换/manifest pin/GC（原 G-PLE-04）已取消/不需要**（§4.8/§10.6）。
- 嵌入 API 无固定大小页/块池、page handle/lease/refcount、借用/mmap 页视图、零拷贝、scatter-gather/批量页、异步预取、并发只读/epoch 回收、绕过 BTree/tag 的原始页空间、GPU/pinned/registered buffer、DMA/零拷贝、多键原子批写、savepoint/rollback、overlay branch、COW 快照、纯内存/ephemeral 模式、显式 relaxed/group commit 细分、checkpoint/WAL 控制、每表 metrics/背压/故障注入、generation pin/GC/配额强制/租户 namespace。
- 单 `data_dir` 单嵌入进程独占/`ActiveHandles`/重开恢复在文档有说明，但双开/崩溃/fsync 行为未实测。

### 10.2 KV / SSM 页与块 API（核心；P0/P1 必须）

| ID | 能力 | 现状 | 阶段 | 本地实现 API 语义/不变量 | 验收门槛 | 缺失时降级/阻塞 |
| --- | --- | --- | --- | --- | --- | --- |
| **G-KV-01** | 固定大小页/块池与分配器 | **需新增**（内部 alloc/page_pool/extent 存在但未公开、未验证） | P0 评估 / **P1 必须** | `create_page_space(db, name, PageClass{page_bytes∈4/8/16/32KiB 或独立 class, alignment}) -> PageSpace`；`alloc(n) -> PageId`；`free(PageId)`；O(1)/均摊；按 class 固定大小、不跨 class；页内容对 NexusDB 不透明（由 `KvLayoutDesc`/`StateLayoutDesc` 定义）；空闲/已用/配额可查；分配失败明确 `OutOfPages`；与 Table 键空间隔离 | P0/P1 微基准：单/多线程 alloc/free/lease 延迟/吞吐与内存池基线同量级（阈值 P0 校准）；长压无泄漏/重复分配；页字节精确往返；KV/SSM per-step 元数据开销不成为瓶颈 | 不能用 `Table` Vec 代替热路径；KV/SSM 逻辑层只可 ref/mock 功能原型；**P1 默认路径阻塞**（G-KV-01 为 blocker） |
| **G-KV-02** | page handle / lease / refcount / generation | **需新增** | P0 定义 / **P1 必须** | `lease_page(PageId, mode) -> PageLease`（或 `PageHandle::acquire`）；lease/refcount pin 期间页不可 free/evict/复用；drop 归还；`free` 在仍有 lease 时拒绝或延迟到 0；generation/epoch 防 ABA；与事务 savepoint 集成（回滚撤销未提交 alloc/free） | 并发多 lease/乱序释放压力；free-while-leased 安全（拒绝/延迟）；generation/ABA 检测；无 UAF/泄漏 | 应用层自建 refcount/锁会引入竞态/额外开销；仅单线程粗锁原型可做，不满足并发/正确性 Gate → **P1 阻塞** |
| **G-KV-03** | 借用/mmap 页视图（零拷贝） | **需新增** | **P1 必须** | `with_page(id, closure)` 提供 `&[u8]`/`&mut [u8]` 借用视图，或 `PageView`/`PageMut`；`read_into(page, &mut [u8])`/`write_from(page, &[u8])`（调用方 buffer 避免中间 Vec）；lease 期间字节稳定；写可见性/提交语义明确 | 热路径额外 `Vec<u8>` 分配/拷贝计数 = 0（tracing/allocator/拷贝计数器）；microbench 对比 `Table::get` Vec 路径；页字节保真；并发只读安全 | 只能 `get`→`Vec<u8>`（拷贝+tag 剥离开销）→ 热路径违反约束；冷路径（元数据/manifest/快照配置）可用；**P1 性能 Gate 阻塞** |
| **G-KV-04** | 分散聚集 / 批量读写 | **需新增** | **P1 必须** | `read_pages(&[PageId])` / `write_pages(&[(PageId, &[u8])])` 或 gather/scatter 视图；per-item 结果/错误；单次调用/单批锁/单次提交；不逐页 syscall/RPC | batch 16–512 吞吐/延迟曲线；per-page 开销随 batch 摊销；错误隔离；与单页对拍 | 逐页调用放大锁/syscall；可小批量原型并测差异，不可作为最终热路径；**P1/P2 验收阻塞** |
| **G-KV-05** | 异步预取 / prefetch + 完成通知 | **需新增** | P0 评估 / **P2 必须**（P1 同步可接受） | `prefetch_pages(&[PageId], PrefetchMode{Host,Nvme}, Hint) -> PrefetchHandle/Future`；完成/事件/poll；不阻塞热路径；取消/超时；与 `io_backend`/page cache 配额联动 | prefix/offload 场景 prefetch 与计算重叠；延迟隐藏/吞吐收益实测记录；无泄漏/取消安全 | P2 offload/prefix reload 只能同步读，IO 等待进入热路径 → **P2 offload Gate 阻塞**；P1 可同步原型 |
| **G-KV-06** | 并发只读与 epoch 回收 | **需新增**（页 API 一部分） | **P1 必须** | RCU/epoch guard 或 lease 保护只读；reader 与 writer 在合理范围互不全局阻塞；retired 页在 grace epoch 后回收；与 lease/refcount 配合 | 并发读+写+回收多线程压力（Rust/ASAN/TSAN 或等价）；无 UAF/泄漏；读延迟/吞吐满足目标 | 全局锁/停顿或应用自建 epoch → 并发/尾延迟不达标；**P1 并发 Gate 阻塞** |
| **G-KV-07** | 绕过 BTree/value tag 的原始页命名空间 | **需新增** | P0 评估 / **P1 必须** | PageSpace 独立于 KV Table 键空间/编码；不自动加 value tag/键前缀；PageId 直接寻址；固定 class（不支持任意 grow/shrink 的页值）；元数据与数据分离（元数据可用事务/批写） | 字节精确往返（无 tag/padding）；op latency 与分配/读取吞吐 microbench；确认与普通 Table 键空间隔离 | 若必须把页塞进 Table 值（tag+Vec+BTree 成本）→ 热路径禁止；**P1 阻塞** |
| **G-KV-08** | 页空间统计与水位查询 | **需新增** | **P1 必须**（基础） | `page_space_stats() -> {allocated, free, leased, bytes, classes...}` 无锁/低开销快照；供 `/metrics` 与配额/背压 | 统计与实际 alloc/free/lease 一致；并发下不阻塞热路径；P1 指标可读 | 外层适配层计数近似（丢失内部页故障/租约细分）；P1 指标验收部分受限 → 不阻塞正确性但 **G-OBS-01 不完整** |

### 10.3 GPU / PCIe 注册缓冲与传输（P2 重点；P0/P1 需评估）

| ID | 能力 | 现状 | 阶段 | 本地实现 API 语义/不变量 | 验收门槛 | 缺失时降级/阻塞 |
| --- | --- | --- | --- | --- | --- | --- |
| **G-IO-01** | pinned/registered host buffer（调用方提供或分配） | **需新增**（当前无 GPU/pinned API） | P0 评估 / **P2 必须**（P1 可用 engine staging，但须计量拷贝） | `register_host_buffer(ptr,len,flags) -> RegisteredBufferToken` / `deregister`；或由 NexusDB 分配；页 API 可直接 `read_into_registered`/`write_from_registered`；调用方提供 buffer；注册期间地址/大小固定；不隐式 mlock；超出 `RLIMIT_MEMLOCK`/对齐不符明确失败 | MI50 P0/P1 实测 `hipHostRegister`/HSA pinned 与 `ulimit -l=8MiB` 记账；注册/注销/读写吞吐 vs engine memcpy 基线；失败 fail-closed | engine 层 page→Vec→pinned staging 双拷贝（违反无谓拷贝约束）；**P2 零拷贝/offload Gate 阻塞**；P1 可显式 staging 拷贝但需记录拷贝计数/带宽成本 |
| **G-IO-02** | 物理连续 / DMA 地址导出（零拷贝） | **待 P0 实测**（是否需要/驱动是否支持） | P2/P4（可后置） | 若驱动需要：受控查询 registered buffer/页的物理连续/IOMMU/DMA 地址并保证生命周期；fail-closed；不向非特权暴露裸物理地址；与 memlock 记账一致 | MI50+ROCm 6.3.3 下 `hipHostRegister`/DMA 路径实测；不可行则明确标注不支持 | 保持 pinned staging + `hipMemcpyAsync`（显式计带宽）；不阻塞 P1；P2 零拷贝优化受限 |
| **G-IO-03** | GPU staging 传输对接（PageBatchSource/Sink） | **需新增**（NexusDB 不链接 HIP；提供页批次借用接口，HIP 由 backend 调） | **P2 必须** | `PageBatchSource`/`PageBatchSink` + 借用页视图 + registered buffer；backend 用 `hipMemcpyAsync` 在 buffer↔HBM staging/GPU expert cache 槽传输；NexusDB 不调用 HIP/不感知 GPU | 块/页批量传输吞吐/延迟；确认无多余中间 Vec 拷贝；MI50 与 HBM/PCIe 预算闭合 | engine 手工循环 `get`→Vec→H2D 会多拷贝；**P2 offload/回载性能 Gate 受威胁**；P1 允许显式 staging |
| **G-IO-04** | 异步 I/O 完成/事件通知（与 GPU stream 同步） | **待 P0 实测**（`EmbeddedIoBackend::IoUring` 存在但未验证）/需新增完成接口 | P2 | page/prefetch/checkpoint 完成回调/future/poll handle；明确“数据可见” vs “持久化完成”语义分离；不忙等 | 压测无丢唤醒/死锁；与 compute stream 事件同步正确性；CPU 占用可控 | 只能同步 API/轮询；P2 流水受限；P1 可接受 |

### 10.4 持久化 / 事务 / 快照模式

| ID | 能力 | 现状 | 阶段 | 本地实现 API 语义/不变量 | 验收门槛 | 缺失时降级/阻塞 |
| --- | --- | --- | --- | --- | --- | --- |
| **G-TX-01** | 纯内存/ephemeral 模式（无 WAL/无 data_dir 锁/无磁盘写） | **需新增**（`WalMode::Off` 仍打开持久 data_dir、无 WAL 但有文件与 ≈10s 丢失窗口/独占锁，不等价） | **P1 必须**（用于运行时 KV/SSM + ref/mock CI） | `EmbeddedOptions::in_memory()`/`EphemeralStore{memory_budget, namespaces}` 或 `create_ephemeral_database`；无磁盘写、无 WAL、无 data_dir 文件/锁；内存配额超限明确错误/背压；close 全回收；可选导出快照 | strace/audit 无文件写/无 fsync；进程退出即丢；内存上限/背压测试；与持久模式隔离 | 临时用 `WalMode::Off` + 临时 data_dir（会写盘/独占锁/10s 丢失窗口）并在文档/部署明确标注，**不得声称 ephemeral**；若严格要求零盘写则 **P1 阻塞** |
| **G-TX-02** | relaxed/非持久提交通道与 group commit 语义细分 | **已有部分**（`WalMode::Off/Periodic/Strict`）/ **需新增**（显式 relaxed 可见提交 + 显式 flush/checkpoint 分层） | **P1 必须** | 明确 `Durability::{Ephemeral, Relaxed, Periodic, Strict}` 或等价；Relaxed：提交对读者可见、不 fsync、不在每批回复前落盘；`flush()`/`checkpoint()` 显式持久化；Strict group commit 可配置/可查；热路径禁止隐式 fsync（含后台同步阻塞 writer） | 热路径（KV/SSM 元数据更新）观测 fsync=0；提交延迟/吞吐；故障注入下 Relaxed 仅丢未 flush 数据（文档化）、Strict 零丢失 | 用 Off（无 WAL，注意 ~10s 丢失窗口/写盘）或 Periodic（约 1s fsync 抖动）临时替代并标注；Strict 禁止用于热路径；无 relaxed 语义时 P1 持久性合同无法验收（只能声明运行时数据可丢弃 + 记录） |
| **G-TX-03** | 多键原子批写 / compare-and-set | **需新增**（`set_many` 逐项非原子；内部 `segment_txn` 未公开/未验证） | **P1 必须** | `atomic_batch(&[Op], expected_generation/version) -> Result<CommitToken>`：全成或全不成，失败无部分可见；可含页 alloc/free + 元数据 put/del + savepoint 操作；relaxed/ephemeral 下不要求 fsync；CAS 冲突明确错误 | 故障注入每一步（提交前/中/后）无部分状态；并发 CAS 冲突明确；MTP commit/rollback 压测；Strict 恢复后一致 | 应用层 undo/双写复杂度高易不一致；**MTP commit/rollback 正确性验收阻塞**（单线程原子模拟不能过并发/故障 Gate） |
| **G-TX-04** | savepoint / rollback | **需新增** | **P1 必须** | `savepoint() -> SavepointId`、`rollback_to(sp)`、`release(sp)`；覆盖 page alloc/free、元数据写入、prefix 索引、SSM state generation 指针；tentative 不可见；回滚后资源/计数归零；不影响 savepoint 前已提交前缀；支持嵌套/并发独立 | MTP K≤3 接受/拒绝混合、取消/失败压力；被拒位置不进 prefix；无泄漏；开销纳入 step 预算 | 自建 undo/复制 state 风险高；**P1 正确性 Gate 阻塞** |
| **G-TX-05** | overlay branch | **需新增** | P2/P3（可后置） | `branch(parent_snapshot/namespace)` COW overlay，可提交/丢弃/合并；用于 fork/会话分支/实验前缀 | 分支隔离/写时复制/提交丢弃无泄漏；与 snapshot/GC 配合 | fork 在 engine 层用 COW 满块 + 共享 page lease 实现；P1/P2 不依赖 generic overlay（可后置）；仅持久 fork/多分支需要时阻塞 |
| **G-TX-06** | COW 快照 / prefix/state 快照 | **需新增** | P2/P3（API 本身 P2，持久快照 P3） | `snapshot(name, consistency=PointInTime) -> SnapshotId` 只读 COW；不阻塞写（或短临界区）；`list/drop`；快照 pin 页/generation；与 GC 集成；可用于 prefix 冷页/SSM committed 边界快照 | 快照期间持续写压力无错；快照读一致；drop 后空间回收；重启可恢复（若持久） | P3 持久化 KV/快照阻塞；P2 offload/prefix 可整库停写 checkpoint 文件拷贝降级（阻塞/不优雅）；P1 不依赖 |
| **G-TX-07** | 显式 checkpoint / WAL 截断 / 恢复控制 | **待 P0 实测**（`flush()` 存在但语义/开销未测）/ **需新增**（checkpoint/LSN/恢复报告） | P2 | `checkpoint() -> CheckpointInfo{lsn, bytes, wal_segments}`；WAL 截断/保留策略；启动恢复报告；`flush()` 的阻塞/持久语义明确 | kill -9 注入点崩溃恢复；Strict 零丢失 / Relaxed 可接受丢失；启动/恢复时间记录 | 依赖 Periodic/Strict 后台策略；P3 持久化/恢复验收阻塞；P1 不需要 |
| **G-TX-08** | 热路径无隐式 WAL/fsync 验证不变量 | **待 P0 实测** | **P1 必须** | Off/Relaxed/ephemeral 下提供计数器/统计（WAL bytes/fsync 次数/commit 次数）或可观测 hook，证明 KV/SSM 元数据操作不触发 per-token/每 step fsync | P1 microbench 断言 per-token fsync=0、每 step fsync=0（仅显式 commit/配置时）；追踪/指标可证 | 无内部计数器时用 engine 外层 fsync 计数/strace 替代（粗糙）；若出现隐式 fsync → **P1 性能 Gate 阻塞** |

### 10.5 逻辑映射 / 生命周期 / 配额

| ID | 能力 | 现状 | 阶段 | 本地实现 API 语义/不变量 | 验收门槛 | 缺失时降级/阻塞 |
| --- | --- | --- | --- | --- | --- | --- |
| **G-LC-01** | KV/SSM 逻辑键映射与批量解析 | **需新增**（页 API 之上的 schema/辅助 API） | **P1 必须** | KV：`(tenant/vkernel, model_digest, kv_layout_version, layer, block_id) -> PageRef`（仅 10 全注意力层 + L40）；SSM：`(tenant/vkernel, model_digest, state_layout_version, seq_id, layer, state_generation) -> PageRef`；批量解析（构建 device block table）；prefix 索引（hash→block + 16 tokens 校验）；序列 block table/state 指针；模型/布局/租户硬隔离 | 跨模型/布局/租户查询不命中/不复用；热路径批量解析开销纳入 per-step 预算（P0/P1 实测阈值）；与 KV/SSM 逻辑对拍 | engine 自建 HashMap 映射 + NexusDB 只存页 → 违背 D7“KV/SSM 逻辑页表/prefix 归 NexusDB”；**P1 验收阻塞**；仅 ref/mock 原型 |
| **G-LC-02** | generation / pin / epoch / GC | **需新增** | **P1 必须** | `Generation`/`PinGuard`（refcount/epoch）保护模型/layout/快照/在途请求；retire/GC；旧 generation 在 pin 归零后回收；与 snapshot/lease 配合；崩溃恢复 generation 语义明确 | 模型切换/卸载/回滚期间在途请求可读、旧代资源归零无泄漏；并发 pin/GC 压力 | engine 自建 Arc/RwLock 仅同进程、不跨恢复；P1 可内部封装过渡，但 GC/资源归零验收仍需 API 保证；否则 **P1 GC Gate 阻塞** |
| **G-LC-03** | 配额 / namespace / 租户强制 | **需新增** | **P1 必须**（至少每模型/全局；多租户 P2） | 每 namespace/table/page space 配额（bytes/pages/WAL/store）；超限明确错误/背压；按模型/租户隔离；配额查询/回收 | 超限拒绝不 OOM/不破坏其他 namespace；统计与外部核算一致；压测背压 | engine 自做页计数但 store 侧无强制 → 超限可能 OOM/抢占；P1 至少全局/每模型配额需 API 或内部统计；多租户 P2 |
| **G-LC-04** | 单 data_dir 独占 / 关闭重开 / 锁语义 | **已有**（文档：单 data_dir 单嵌入进程独占、`close` 返回 `ActiveHandles`、重开需同 shard 数）/ **待 P0 实测**（错误码/双开/崩溃恢复/fsync 行为） | **P1 必须**（验证+文档化） | 第二进程/第二实例 open 明确失败（稳定错误码/lock file）；`close` 前必须 drop 所有 Database/Table；崩溃后重开按 WAL 模式恢复/丢失窗口明确；跨进程互斥不依赖概率锁；与 Clevis P4 nexusdb 另一实例用独立 data_dir | 双进程/双实例同时 open 第二失败明确；kill -9 后重开恢复；close-with-handles 返回 `ActiveHandles`；主引擎单实例行为测试 | engine 自建 lockfile 仅覆盖本引擎；NexusDB 锁语义不明确 → 部署规则禁止共享 data_dir；**P1 存储生命周期验收阻塞** |
| **G-LC-05** | 模型/namespace 快速回收 | **需新增** | **P1 必须** | `drop_namespace(ns, cascade)`/清空 + 页回收，不等整库重建；原子/幂等；与在途 pin/GC 配合不误删 | 模型切换后旧 KV/SSM 元数据空间回收、无泄漏；并发 pin 时不误删 | 只能逐键删除，卸载慢/易漏；P1/P2 切换验收受影响（可降级整库重建但慢/影响其他模型） |

### 10.6 PLE 运行期转换、映射与重导出（v0.5：无持久 catalog）

**v0.5 变更**：PLE 改为 **runtime_convert**（§4.8）；**不再需要持久 PLE catalog/namespace/版本原子切换/manifest pin/GC（G-PLE-04 取消/不需要）**；只保留运行期从 GGUF 临时转换成 `.ple` v1（`runtime_root/tmp/ple/<txid>/`）→ 校验 → 只读 mmap→立即 unlink → 运行期 table 映射/句柄与清理。下列条目在 NexusDB 本地分支/worktree 实现/验收。

| ID | 能力 | 现状 | 阶段 | 本地实现 API 语义/不变量 | 验收门槛 | 缺失时降级/阻塞 |
| --- | --- | --- | --- | --- | --- | --- |
| **G-PLE-01** | `.ple` v1 对 Qwen4 PLE 表的运行期转换/布局兼容性 | **已有格式支持**（IQ4_NL 32/18、token/layer 寻址、PleImage/PleBuilder/CRC）/ **待实测**（Qwen4 从 GGUF 实转） | **P1 必须**（P1 优先微基准 #5） | 从 GGUF 源张量流式转临时 `.ple` v1 到 `runtime_root/tmp/ple/<txid>/`：layers=1、dim=128、rows=160,003,584、Blocked IQ4_NL(32/18) → `layer_bytes=72`、`stride=128`、文件长 `4096+rows×stride=20,480,462,848 B`；保留原始 block 字节；header CRC32C/可选 data CRC；`PleImage::open` 只读 mmap 后立即 unlink；不写 weights root/manifest digest | 用 Qwen4 真实 GGUF 从源张量转换成功，`verify_data_crc` 通过，大小/布局符合；字节/反量化与源 tensor 对拍；`PleImage::open/token/layer` 正确；unlink 后映射可用、映射关闭后盘页释放 | 若 importer/格式不接受单张量/名称不匹配 → 不得在 Shallow Infra 重写 loader；需 G-PLE-02 扩展，否则 **P1 PLE 交付阻塞** |
| **G-PLE-02** | 导入器/转换 CLI 支持单张量、多 shard、tensor 选择/命名映射 | **需新增**（现有 `ple_tool pack` 单输入 + `--pattern 'blk.{layer}.ple.weight'`，`--layers N` 要求 layer N 缺失；Qwen4 单张量名 `per_layer_token_embd.weight` 非此模式） | **P1 必须** | 支持 `--tensor <name>`/显式 layers/dim/rows/quant 或 importer API 选择单张量；多 shard 输入/自动定位；输出到 runtime tmp 指定 txid 路径；失败明确；不改变 v1 格式 | Qwen4 真实 GGUF 从 `per_layer_token_embd.weight` 转换成功、可复现；representative 多 layout 模型通过；CLI/API 文档 | 启动/加载代码可调用同一 `ple` crate/importer（不算另造 loader）做包装，但 G-PLE-02 完成前记录成本/风险；无法转换则 **P1 PLE 阻塞** |
| **G-PLE-03** | compact stride / 打包选项（减少单层 IQ4_NL padding） | **需新增（若未来做 v2；非现有 v1）**；v0.5 可后置/非必须 | P2+（可后置/不需要） | 在兼容 v2 或可选头部标志中支持更紧凑 stride/打包（保持 mmap/对齐/寻址性能）；Shallow Infra 不私改 v1 | 与 v1 互操作/版本校验；体积/性能权衡实测；不实现时接受 v1 临时图像 ≈19.07 GiB（216 GiB NVMe 可容纳；仍需计 builder 峰值与启动写成本） | **接受 v1，不阻塞 P1**；仅空间/启动写优化项（非必须） |
| **G-PLE-04** | 持久 PLE catalog/namespace/版本原子切换/manifest pin/GC | **不需要（v0.5 取消）**：PLE 无长期资产（runtime_convert）；原 v0.4 要求作废 | 不适用/可后置 | 不再要求 `register_ple_table/open_generation/activate/list/drop/GC/manifest pin`；运行期映射改用 `ple` crate 句柄 + engine runtime registry（mapping epoch = model_slot generation + manifest_digest + conversion_txid + mapping_id） | 运行期 mapping 生命周期/pin 释放/临时文件清理正确即可；无持久 digest/pin 检查 | **不阻塞 PLE 运行期转换**；仅当未来重新引入持久 PLE 资产时再开 |
| **G-PLE-05** | `nexusdb` 重导出 / 运行期 table 热接口 `layer/token/prefetch` | **需新增**（`ple` crate 已有 `PleImage::token/layer/prefetch_token(s)/warmup/verify_data_crc/is_locked/generation`；根 `nexusdb` 未依赖/未重导出） | **P1 必须**（等价 API/re-export） | 通过 `nexusdb::ple` re-export 或 `PleRuntimeTable::layer_token(layer,token)->borrowed row/bytes`、`prefetch_tokens`、`warmup`、`stats`；不逐 token syscall/JSON/RPC；借用视图零拷贝（模型插件需要时再拷）；供运行期转换后的临时映射使用 | API 与 `ple` crate 行为一致；P1 microbench lookup/prefetch/warmup 延迟/缺页/页缓存；拷贝/分配计数符合预期；版本 pin 一致 | 临时直接依赖同一 `ple` crate + engine runtime registry/封装（同一 crate、不算另造 loader）；记录双轨道依赖/版本一致性；PLE 读路径可用，G-PLE-05 完成前标注降级 |
| **G-PLE-06** | 页缓存/mmap 预取/大页/mlock 行为可观测与可调 | **待 P1 实测**（`.ple` crate 已有 MAP_POPULATE/hugepages/best-effort mlock/is_locked） | P2（P1 可接受默认） | `PleImage` stats/策略（prefetch hints、madvise、MAP_POPULATE/hugepage/mlock 开关）；不整表 mlock；`ulimit -l=8MiB` 下可控；页缓存工作集与 unlink 后映射盘页行为可观测 | MI50/Qwen4 上测真实缺页/页缓存/lookup 延迟；P1 记录，P2 调优 | 用默认 mmap/prefetch + `warmup()`；无法量化页缓存效果 → 调优受限，不阻塞 P1 正确性 |
| **G-PLE-07** | 运行期临时转换/校验/清理工具链（从 GGUF 到临时 `.ple`，无持久资产） | **已有部分**（PleBuilder temp+fsync+rename、CRC32C、importers）/ **需新增**（按 manifest `ple_runtime` 规格定位 GGUF 源张量并一步转换到 `runtime_root/tmp/ple/<txid>/`；校验/清理/启动清扫；生成器版本记录；**不写持久 digest/pin**） | **P1 必须** | 运行时转换器读取 manifest `ple_runtime`（table/role/source_tensor/layers/rows/dim/quant/expected_bytes/temp_dir/convert_via）与源 shard digest/tensor offset/shape/type 校验 → `PleBuilder` 流式写临时文件（NVMe，禁止 tmpfs/weights root）→ 校验 header CRC/可选 data CRC/布局/大小 20,480,462,848 → `PleImage::open` mmap → unlink → 记录 mapping epoch；失败/取消删除 txid 目录；启动时清扫无活跃 owner 的旧 txid 残留；**不参与 GC/备份** | 中断/kill 转换后不产生可被误用的可见文件，下次启动清扫；成功后 `tmp/ple/` 无可见文件、映射可用、映射关闭后盘页释放；manifest 规格不符在 GPU 分配前拒绝（`PLE_CONVERT_FAILED`/`PLE_TEMP_DISK_INSUFFICIENT`/`PLE_IMAGE_INVALID`）；Qwen4 实测；转换器版本/校验结果记录到日志/指标（不落 manifest pin） | 启动/加载代码手工调用同一 `ple` crate 可作为临时步骤（不算另造 loader），但需人工校验/清理 → G-PLE-07 完成前 **P1 PLE Gate 阻塞**；不得回退到 weights root 找 `.ple` 资产（不存在） |

### 10.7 隔离 / 可观测 / 背压 / 故障注入 / 嵌入约束

| ID | 能力 | 现状 | 阶段 | 本地实现 API 语义/不变量 | 验收门槛 | 缺失时降级/阻塞 |
| --- | --- | --- | --- | --- | --- | --- |
| **G-OBS-01** | 每表/每 namespace/页空间 metrics | **需新增**（当前嵌入 API 无指标） | **P1 必须**（基础计数/延迟）/ P2 完整 | 每 table/namespace/page space 的 ops 计数、延迟直方图、页故障、缓存命中/驱逐、WAL 队列/字节/commit 延迟、lease 数、占用 bytes、GC 回收；只读快照 API；有界标签；不热路径加锁 | P1 至少 alloc/lease/latency/WAL 计数可读；与压测/故障注入核对；`/metrics` 暴露 | engine 外层计时/计数（丢失内部 WAL/缓存/页故障细分）；可临时，但性能归因与 no-fsync 验证受限；P2 完整指标验收阻塞 |
| **G-OBS-02** | 背压信号/明确错误码（内存/WAL/IO 队列/配额水位） | **需新增** | **P1 必须**（OutOfPages/QuotaExceeded 基本）/ P2 完整 | `pressure_state()`/事件/错误码（`OutOfPages`, `QuotaExceeded`, `WalBacklog`, `TooManyLeases`, ...）；engine 用于限流 prefill/排队；不静默 OOM | 超限/背压测试明确错误、无 OOM/无破坏；P2 压测下无失控写放大 | engine 用配额计数近似；WAL/IO 突发不可知 → P2 offload 稳定风险；P1 至少基本错误码 |
| **G-OBS-03** | 故障注入 / 崩溃恢复钩子 | **需新增** | P2 | 故障点（WAL 写前/后、fsync、page alloc/free、commit、close、snapshot）；崩溃恢复测试 harness；显式非生产注入开关 | 各注入点故障后恢复符合 Durability 语义；无脏 prefix/泄漏 | 仅进程 kill/粗测；P3 持久化/KV 快照恢复验收阻塞；P1 可用 kill 注入粗测（非 durable 数据可丢弃） |
| **G-OBS-04** | 日志/tracing hooks（慢操作/错误/不泄露数据） | **需新增** | P2 | 可选慢操作/错误 hook，不输出 key/value 内容（除非显式脱敏 debug）；可接 host hooks/指标；不安装全局 logger/信号（embed 约束） | hook 可开/关、无数据泄漏、开销可忽略 | engine 外层日志；无法定位内部慢页/锁争用；不阻塞 P1 |
| **G-OBS-05** | 嵌入约束 / 多实例 / 线程 / 全局状态（embed-safe） | **待 P0 实测** | **P1 必须**（验证）；P3/P4 共存验证 | `num_shards` 线程数可观测/可控；无全局 signal handler/panic hook/logger/进程级 static 污染；不同 data_dir 可多实例（验证）；与 `clevis-host` 同进程/其他 nexusdb 实例共存无符号/全局冲突；RSS/线程可观测 | P0/P1 单进程两实例（不同 data_dir）、embedded harness 下验证线程/资源/关闭；P3/P4 与 Clevis kernel nexusdb 共存测试 | 若存在全局状态/单实例限制 → embedded 同进程布局/P4 共存风险；部署层隔离（standalone 优先）并上报阻塞 |

### 10.8 版本 / pin / 构建方式与 Clevis P4 `nexusdb` kernel 数据面边界

**边界（明确不同使用面）**：

| 维度 | Shallow Infra 嵌入式 NexusDB | Clevis P4 规划的 `nexusdb` kernel 数据面 |
| --- | --- | --- |
| 数据/所有权 | KV/SSM 逻辑页/状态表、prefix 索引、配额、可选 offload/快照、**PLE 运行期临时转换/table 映射（无持久 catalog）**；归主引擎（standalone 进程或 embedded kernel-public 服务）；NexusDB 为用户自有项目，§10 缺口在本地分支/worktree 实现 | Clevis kernel 自身的逻辑数据/审计/共享数据（由 Clevis 设计定义；本任务不改 Clevis） |
| 实例/data_dir | 独立 `NexusDb` 实例，`<data_dir>/services/shallow-infra/store/`，单实例独占锁 | 独立实例与 data_dir/锁（Clevis 自己的控制/数据区）；**绝不复用引擎 store，也不让引擎打开其目录** |
| 访问路径 | 引擎进程内 Rust crate 直接调用；不对 v-kernel 插件/其他进程暴露 RPC/socket | kernel 内部/内核数据协议（v2.1 设计，未落地） |
| 信任/权限 | 属于 `engine` 主组私有资源；Clevis control/UI 只经低频控制路径拿状态/摘要 | 属于 kernel 可信基础；普通 v-kernel 插件无直接访问 |

**实现归属 / 版本 / pin / 构建方式（v0.5：本地实现归属已定；与 Clevis 侧共存待 P3/P4 核对）**：

- **实现归属与嵌入方式**：NexusDB 是**用户自己的项目**；§10 缺口在 `/home/wpp/nexus/NexusDB` 本地分支/worktree 实现与验收（**不在 `shallow-infra` 内 fork**；**push/合并 `main` 前需用户同意**）；`nexusdb` 与 `ple`（同 repo `crates/ple`）作为 **Rust crate 静态编译**进 `shallow-infra-engine`（`shallow-infra-store` 适配）；**不做跨进程 RPC/socket**，不把 NexusDB 作为 `.so` 动态链接（避免 ABI 漂移）。
- **pin**：固定基线 git commit `2263b60b7e88ca54aca3326b3e1bc404fff1e28e`（只读）；本地实现提交在 NexusDB 本地分支/worktree 上按 G-* 拆分评审/验收，**经用户同意合并到 main 后**再更新 pin + 提交 `Cargo.lock` + 重跑 P0/P1 smoke；`shallow-infra-release.json` 的 `storage` 块记录 `nexusdb`/`ple` crate pin（含实现 commit/构建摘要）、features、target、profile；若 Clevis P4 kernel 也嵌入 NexusDB，**建议同一 pin/lockstep** 或至少显式记录各自版本并在启动校验/发布门比对；`ple` 运行时关闭 `import` feature（避免 serde_json 依赖），导入工具启用 `import`（P1 验证）。
- **版本风险**：`nexusdb` 为 pre-1.0（`0.1.x`），API/on-disk 格式可能变化；升级需重新跑 P0/P1 smoke、数据恢复/格式兼容检查与 Cargo.lock diff 审查；`ple` v1 文件格式需按 SPEC validation rules 检查（magic/version/header CRC/长度精确）。
- **同进程共存风险（embedded + Clevis P4 kernel 若都嵌入 NexusDB）**：同一 `clevis-host` 地址空间可能出现两份静态链接的 NexusDB 代码（kernel 一份、`shallow-infra-embedded` 一份）；需验证无符号冲突/全局构造/日志/panic hook/信号/线程名冲突；数据目录/锁完全独立；资源（线程、缓存、RSS）翻倍计入 60GiB host 预算。`shallow-infra-embedded` 导出符号仅 C ABI（hidden visibility）；P3/P4 前用 harness/真实 host 验证；若冲突不可解，embedded 模式暂缓、以 standalone 为生产路径（或要求 Clevis 提供单一共享 NexusDB 服务，非首版选择）。
- **与 Clevis kernel 数据面共享数据的禁令**：Shallow Infra 的 KV/SSM/PLE 运行期数据/模型 manifest 不写入 Clevis 逻辑表/DB/插件 JSON；Clevis 不扫描/不打开 `services/shallow-infra/store/`、不备份 `tmp/ple/`；迁移/备份前需引擎停机并关闭 NexusDB、释放 PLE 映射；模型 manifest 摘要/转换规格小文本可写 Clevis 逻辑表，权重/临时 `.ple`/store 字节不入 Clevis。

### 10.9 缺失 API 时的总降级路线与阻塞项（按 Gate）

| 阶段/Gate | 必须项（缺失即阻塞或明确降级） | 可后置项 | 缺失时允许的临时降级 | 明确阻塞（P1 不通过） |
| --- | --- | --- | --- | --- |
| **P0（已执行/并行评估）** | NexusDB 嵌入 smoke（open/close/ActiveHandles/单实例锁/Table Vec 基线/WalMode）；**PLE 运行期临时转换（从 Qwen4 真实 GGUF 源张量经 `ple` crate 生成临时 `.ple`）与 lookup/mmap→unlink 微基准**；内部页/事务模块可行性只读评估；`hipHostRegister`/pinned 8MiB 记账（P0/P1 专项） | `IoUring`/DMA/overlay/COW 快照 | 无（只记录证据与 P1 阻塞清单） | —（P0 未过项转 P1 优先微基准，不阻止进入 P1 设计/骨架，但阻止 P1 Gate） |
| **P1 Gate** | G-KV-01/02/03/04/06/07/08（页池/lease/借用/批量/并发/原始页/统计）；G-TX-01/02/03/04/08（ephemeral/relaxed 无 fsync/原子批写/savepoint/rollback/无隐式 fsync）；G-LC-01/02/03/04/05（映射/generation+GC/配额/独占锁验证/namespace 回收）；**G-PLE-01/02/05/07（运行期临时转换/校验/清理/重导出/读取）**；G-OBS-01 基础/02 基本错误码/05 嵌入约束。**G-PLE-04（持久 catalog）已取消，不作为 P1 项** | G-KV-05（异步 prefetch）；G-IO-01/02/03/04；G-TX-05/06/07；**G-PLE-03（compact 可后置/非必须）**/G-PLE-06；G-OBS-03/04 完整 | ① PLE table handle/re-export：直接依赖同一 `ple` crate + engine runtime registry（同一 crate、不另造 loader；G-PLE-05 完成前标注）；② PLE 运行期转换：启动/加载代码调用 `ple` crate/importer 做 GGUF→临时 `.ple` + 校验/mmap/unlink/清理（G-PLE-01/02/07 完成前标注；不可回退到持久资产）；③ Ephemeral：`WalMode::Off` + 临时 data_dir（需标注写盘/10s 丢失窗口/独占锁，不算真 ephemeral）；④ 指标：适配层外层计数/计时（缺失内部细分，性能归因降级）；⑤ 信号量：engine 近似配额计数（store 侧无强制则风险保留） | G-KV-01/03/04/06/07 缺失；G-TX-03/04 缺失；G-LC-01/02 缺失（engine HashMap 旁路违背 D7）；G-TX-08 无法证明无隐式 fsync；**PLE 无法从 GGUF 运行期转换/校验（无 loader 可替代）**；G-OBS-05 全局状态/多实例冲突 |
| **P2 Gate** | G-KV-05（异步预取）；G-IO-01/03（pinned/registered/PageBatchSource 与 staging 对接）；G-TX-06/07（COW 快照/显式 checkpoint 如启用 offload/快照）；G-TX-05（如做持久分支）；G-PLE-06（预取/mmap 调优）；G-OBS-01 完整/02 背压/03 故障注入/04 hooks；**若启用 §5.9 400K KV 分层（默认关）：额外依赖 G-KV-05 + G-IO-01/03 + G-TX-01（ephemeral host 页存储）；缺一不可启用** | G-IO-02/04、**G-PLE-03（非必须/可后置）**、overlay、多租户扩展 | 同步 prefetch/同步 IO、整库停写 checkpoint 文件拷贝（不优雅/阻塞写）、engine 手工 staging 拷贝（记录拷贝计数/带宽） | offload/prefix 复用与零拷贝性能 Gate；G-KV-05/G-IO-03 缺失时 offload 只可同步降级，不能声称性能达标 |
| **P3/P4** | P3：可选持久化/快照恢复（G-TX-06/07/G-OBS-03）；Clevis P4 nexusdb 共存验证（§10.8）；P4：G-IO-02/04、GPU/HIP IPC/pinned 8MiB 实测（§2.11.10） | 格式 compact（非必须）、overlay、多租户配额精细化 | 默认关闭持久化/offload；GPU 跨进程拆分为保持同组 + `CHANNEL_TRANSPORT_UNAVAILABLE` 拒绝 | 持久化 KV/快照默认启用（如用户要求）；与 Clevis P4 nexusdb 共享目录/版本冲突未验证时启用 embedded 生产 |

---

## 附录 A：需求覆盖与核验记录

### A.1 设计条目覆盖（对照任务要求）

| 任务要求 | 对应章节 | 明确结论/取舍 |
| --- | --- | --- |
| 总体分层与热路径边界；稳定核心/后端/模型/Clevis 插件分类；双宿主首版 | §1.1–§1.5、§2.10 | 独立 `shallow-infra` 进程 + `clevis-host` 内 kernel-public 内嵌宿主，共用 `EngineRuntime` + 嵌入式 NexusDB；Clevis v-kernel control/UI 只做低频控制，热路径零 Clevis；内嵌永不 `dlclose`/同生共死 |
| Bundle 目录/打包/加载/信任/升级/回滚；多模型/多 v-kernel 分行；v2.1 对齐；kernel-public 合规路线 | §1.5–§1.10 | `bundle.clevis` 只列普通 v-kernel 插件；内嵌安装件走 system-trust kernel-public 安装；单 GPU 一宿主独占/一个 owner vk；显式列出需 Clevis 补齐的 3 个集成点；主机直装拓扑/安全；`store/` 预留 |
| 跨后端 ABI 与插件机制（能力接口、模型接口、混合 SSM/注意力/MoE/PLE/MTP IR、路线评估、版本化、失败隔离、无 GPU CI） | §2.1–§2.9 | 版本化 C ABI + 不透明句柄 + 加载期 IR→plan + 每 step 一次 execute；IR 含混合层/SSM 状态/全注意力/MoE 路由/分组专家/combine/PLE lookup/hyper-connection/MTP verify；ref/mock 支撑双宿主 CI |
| 插件组/进程部署（硬要求）：同组直连、跨组 shm、manifest/放置校验、生命周期/故障、GPU IPC、宿主×组矩阵、主机侧 spike | §2.11、§7 | 默认同进程 direct；拆进程显式声明；SPSC ring + 共享张量/布局哈希/epoch/心跳；spike（[I6]）实测 placement/direct/memfd+SCM_RIGHTS ring/tensor/8MiB 下通过（非生产运行时/非 MI50）；GPU IPC/pinned/Clevis 待 P1/P4；大张量非锁页 memfd + ≤8MiB pinned + `CHANNEL_TRANSPORT_UNAVAILABLE` 降级 |
| 双宿主内嵌实现骨架、资源/线程/GPU 上下文、生命周期/卸载、风险 | §1.4–§1.9、§2.10 | `EngineRuntime` host-agnostic；standalone/embedded 两个 shell；C ABI 示意；专用线程/显式设备/不 `dlclose`；升级停宿主；NexusDB store 生命周期/单实例锁 |
| MI50/gfx906 事实、ROCm 支持时间线、主机直装工具链（无容器）、P0 实测（prefix/HBM/GEMV/GEMM/ISA）、P1 优先微基准 | §3.1–§3.2、§3.10、§7、§9 | P0 已验证用户前缀 ROCm 6.3.3（`~/shallow-infra-p0`）、停服/恢复 26s、HBM read 837.62 GB/s、朴素 GEMV/GEMM/ISA 基线；明确 P1 优先微基准（Q4_K/Q5_K/Q6_K GEMV/MoE、PCIe、host RAM 读、持续热/功耗、PLE 运行期临时转换、NexusDB smoke、预测器 CPU 延迟/槽位状态机）；Vulkan 只对照 |
| 首个真实模型 Qwen4-35B-A3B（`qwen4exp`）：真实结构/量化/放置/GPU expert cache 10.742 GiB/host tier 19.922 GiB/PLE runtime_convert/SSM state/MTP L40/预算 | §3.3–§3.8、§4.8 | P0 已解析（41 层=30 SSM+10 全注意力+L40 MTP，256 专家/top-8，FFN 512，16/2 heads，key/value 256；33.740 GiB）；修正“11GiB host cache”误读为 GPU expert cache 10.742 GiB（H=0 统一动态池 ≈5,520 槽=40×138）；L0–L39 host tier 19.922 GiB；L40 0.516 + 非 MoE 2.574 GiB；PLE [128,160003584] IQ4_NL **每次启动运行期临时转换**为 `.ple` v1（20,480,462,848 B ≈19.07 GiB；校验后 mmap 并立即 unlink；无持久资产；回滚/重启重转）；KV ~176 MiB 上界 + SSM state；MTP3 含 SSM checkpoint；pinned/锁页 ≤8MiB |
| **专家预取预测器与“模糊专家架构”（v0.5 新增）**：CPU 异步预测 sidecar、one-token-ahead、router probs、B/threshold、H=0 统一槽池、使用-装载解耦/槽位保护/双缓冲、分支/MTP3 交互、模糊/低精度兜底边界 | §2.12、§3.5.2、§3.5.7–§3.5.8、§6.4、§7、§8（D9/授权）、§9.4 [I7]、§9.5 | CPU sidecar 逐层 MLP 21.04M 参数/int8 ≈21MB、不占显存；推荐 checkpoint `ds_v2_p512_e30.pt`（sha256 `6145077...`），紧凑备选 `p2_shared_film_p2048_wce1.pt`（5.41M，等上传约差 0.075pp）；默认 `threshold=0.01`、`B=80`、`H=0`、MRU/touch；v2 离线 val cold 代理权重损失 3.58%→**2.358%**、demand miss 9.28/token、命中率 97.10%、上传 17.36 专家/token≈34.6 MiB/token（**权重后果代理，非 PPL/生成质量/无阻塞实测**）；槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch/generation；仅 `READY && !IN_USE` 可 LRU 淘汰；当前 top-8（MTP3 并集 24–32）pin；token 边界双缓冲 slot map + event/timeline semaphore；旧 DMA fence 防覆盖；**绝不等待预取 H2D 或驱逐正在计算的槽**；P1/P2 先做无质量损失的解耦+预测预取，**模糊/低精度兜底（rawsub 第一候选/skip_renorm 次之/低精度常驻副本）默认关、P3+ 可选评估、须真实 PPL/生成/真实缓存轨迹验证；[I8] 真实 PPL：rawsub 破坏约 skip 的 50–69%**；GPU expert cache/host tier/预测器不进 NexusDB |
| **长上下文 400K KV 分层与 MSA2/MFlashKV 借鉴（v0.6 新增，§5.9）**：HBM–host RAM 两级主 KV（不做 SSD）、indexer key cache 常驻 HBM + INT8/FP8 量化候选、16-token 块页对齐、共享精确 LRU 热池/prefill 预热、GPU 驱动批量异步搬运、3 个 SSM+MoE 层作超集预取窗口；现有 Qwen4 边界（10 全注意力层=稀疏注意力，indexer 全扫、主 KV top-k=2048；shared-KV MQA/index 4→1 压缩/2 层 lookahead 需重训） | §0、§3.5.6、§3.5.8、§3.7、§3.10.2 #10、§5.5、§5.9、§6.4、§7、§8.2、§9.3 [P6]/[P7]、§9.4 [I8] | 400K 下主 KV ≈8.39 GiB 放 host RAM、indexer key cache 粗估 F16 ≈4.2 GiB@400K（优先评估 INT8≈1.05/FP8≈2.1 GiB）；每 token 全扫 indexer ≈168 GiB/s（约 MI50 HBM read 21%）；`ulimit -l=8MiB` 下不假设大 pinned；400K 候选默认关、不改现有权重、不做 SSD 级、不纳入首版 8K/F16 基线；**所有 400K 数字为粗估/未验证，P1 微基准 #10 先核实/离线回放** |
| 参数管理（Qwen4 两分片、manifest/校验、放置计划、hardlink/只读导入、PLE runtime_convert、热切换/锁/GC、Clevis 边界） | §4.1–§4.8 | manifest 小文本进 Clevis 逻辑表 + weights root 副本（`ple_runtime` 只记转换规格）；原始分片 hardlink/只读不复制；**PLE 每次启动临时转换为 `.ple` 到 `runtime_root/tmp/ple/<txid>/`，校验→只读 mmap→立即 unlink；不保留长期资产、不写 manifest digest/pin、不参与 GC/备份、回滚重转**；GPU expert cache/host tier/预测器不持久化；Qwen4 默认排空卸载切换；`blobs/weights`（含 `services/shallow-infra/store/`、`tmp/ple/`）预留（Q3/Q6 已接受默认） |
| KV / SSM 状态缓存（嵌入式 NexusDB；逻辑页表/prefix/驱逐/配额/offload/快照；GPU HBM 活跃数据；MTP tentative + SSM checkpoint；不 into Clevis/不跨组） | §5.1–§5.8 | NexusDB 负责逻辑 KV/SSM 页/状态表、链式 BLAKE3 prefix 索引、lease/COW/LRU、配额；attention KV 与 SSM state 仍在 GPU HBM；FP16、不量化、不跨进程；KV 只 10 全注意力层+L40（~176 MiB@8K），30 层 SSM state 另计；MTP savepoint/rollback + state checkpoint；热路径禁止 per-token SQL/RESP/JSON/fsync/Vec 拷贝；**GPU expert cache/host tier/CPU 预测 sidecar/槽位与预取状态不进 NexusDB**；**400K 长上下文主 KV 放 host RAM 的两级方案、indexer 常驻/量化与 3-SSM 预取窗口见 §5.9（v0.6 新增；候选、默认关、不改现有权重）** |
| 调度/API/监控（连续批、MTP 投机调度、OpenAI API、loopback/Bearer/安全、NexusDB/PLE 运行期转换/GPU expert cache 槽位/预测 sidecar/SSM/MTP 指标、Clevis 审计/低开销采样） | §6.1–§6.4 | 连续批 + MTP draft/verify；OpenAI 兼容 HTTP+SSE + `/metrics`；新增 NexusDB 每表/页缓存/WAL、PLE 临时转换/映射/lookup/prefetch、GPU expert cache 槽位/命中/上传/demand miss/等待、**预测器 CPU 延迟/候选/预取精度/分支丢弃/fallback**、SSM state、MTP/SSM 恢复指标；现有 8080 无 key/CORS 问题在新引擎修复；Clevis 仅审计/低频快照 |
| 分阶段 MVP/路线图；P0 已实测记录与 P1 优先微基准；P1/P2 退出；双宿主/插件组/NexusDB/PLE/预测 sidecar 进入首版 | §7.1–§7.4 | P0 已完成（[I5]/[I6]）+ P1 优先微基准（量化 GEMV/MoE、PCIe、host 读、热/功耗、PLE 运行期临时转换、NexusDB smoke、SSM 预算、预测器 CPU 延迟/router probs、槽位状态机）→ P1 双宿主最小闭环（含预测 sidecar 接口/槽位状态机）→ P2 MTP3/GPU expert cache 槽位解耦/预测预取/PCIe 对比 llama-server（真实 PPL/tok/s A/B）→ P3 Bundle/kernel-public + 可选评估模糊/低精度兜底（rawsub 优先，默认关）+ 可选评估 400K KV 分层（§5.9，默认关）→ P4 GPU IPC → P5 多卡；7–8B dense 非主轴 |
| 未决问题与用户需提供信息（选择题） | §8.0–§8.2 | 已定 D1–D9；**Q3/Q4/Q6/Q11–Q14 已接受默认、Q15（NexusDB 用户自有/本地实现）与 Q16A、Q17（runtime_convert）已定**；**Q1/Q2/Q5/Q7/Q8/Q9/Q10 仍待确认**（未确认前不作为硬约束）+ 授权/SSH/部署/模型/预测器/模糊兜底/NexusDB 清单 |
| 参考来源与核实状态 | §9.1–§9.5 | 官方/项目/社区/内部四类；内部 [I4] NexusDB（用户自有/只读基线）、[I5] P0 基线、[I6] 插件组 spike、[I7] 专家预测器工作区/离线结果与会话、**[I8] MI50 llama.cpp 真实 Qwen4 专家兜底 PPL 实验（2026-12-26）**；外部 [P6] MiniMax-M4 报告/InfoQ、[P7] MFlashKV（仅架构借鉴）；完整待验证清单（已实测项与未验证项分开；离线仿真、llama.cpp 模拟实验与真机引擎运行时严格区分） |
| **NexusDB 能力缺口与本地实现计划（Gaps）**：KV 页/块 API、GPU/PCIe 注册缓冲、事务/持久化/快照模式、逻辑映射/生命周期/配额、PLE 运行期转换/映射/重导出（无持久 catalog）、隔离/可观测/故障注入、本地实现归属/pin/Clevis P4 边界、缺失降级/阻塞汇总 | §10.1–§10.9 | **NexusDB 为用户自己的项目；§10 缺口在 `/home/wpp/nexus/NexusDB` 本地分支/worktree 实现/验收（固定基线 `main@2263b60...`；不在 Shallow Infra 内 fork；push/merge main 需用户同意）**；逐项标 已有/需新增/待 P0 实测；PLE section 已按 runtime_convert 重写（G-PLE-04 持久 catalog 取消；G-PLE-01/02/05/07 P1；G-PLE-03 可后置/非必须）；不假设未提供 API 存在、不用 `Table::get/set` Vec 路径冒充热路径 |

### A.2 本轮实际核验方式

- **Clevis**：读取 v2.1 设计文档、ABI/manifest/bundle/loader/trust 源码与文档；核对仓库 HEAD `bc688b4a...` 与 clean 状态。本轮未修改 Clevis 仓库或任何生产代码/既有设计文档。
- **NexusDB**：只读核对 `/home/wpp/nexus/NexusDB` `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`（HEAD/工作区复核，未修改）；读取 `crates/ple/SPEC.md`、`crates/ple/Cargo.toml`、`crates/ple/src/*`（含 importers/ple_tool）、`docs/EMBEDDED-KV.md`、`src/lib.rs`、`src/table/{kv,async_api,scan}.rs`、`crates/storage/src/wal/types.rs` 等；核对 .ple v1 支持 IQ4_NL(32/18)、Q4_K/Q5_K/Q6_K/Q8_0 等、嵌入 API 公开面与 `WalMode`/`close` 语义；**未编译/未运行 NexusDB**，能力缺口按只读证据标注（§10）；**v0.5 明确 NexusDB 是用户自己的项目，§10 缺口改在本地分支/worktree 实现与验收（本任务仍未修改 NexusDB）**。
- **P0 基线（[I5]）**：读取并核对 `MI50_P0_BASELINE.md`（2026-12-25 22:03 CST，任务 `mvs_0944a09bc00f4c749289bcc689f9232f`）；该任务在 MI50 上执行了用户前缀 ROCm 6.3.3 验证、停服 26s 窗口 + 恢复（PID 108326 health ok）、HBM/GEMV/GEMM/ISA 微基准、Qwen4 解析与预算对账；**本修订只是引用该报告，未在目标机执行安装/停服/基准**；P0 未验证项列在 §3.10.2/§9.5。
- **插件组 spike（[I6]）**：读取并核对 `plugin-group-spike/REPORT.md`（任务 `mvs_c0c1425b40924f1cabdad5829175e999`，本地 Linux 原型、非 MI50/非生产运行时）；把已实测（placement/direct/memfd+SCM_RIGHTS shm/8MiB 下通过）与未做（GPU/HIP IPC/pinned/Clevis/生产运行时）分开写入 §2.11.8/§2.11.10；**未引用其吞吐/延迟为性能承诺**。
- **专家预测器（[I7]，离线，不是 MI50 实测）**：读取 `expert-predictor` 工作区的 `DESIGN.md`/`PLAN.md`/`README.md`/`predictor_models.py` 与关键结果 JSON（`v2_dataset_stats`、`v2_ckpts/ds_v2_p512_e30_metrics`、`v2_split_cache`/`v2_split_cache_noprefetch`/`v2_split_static`、`p2_ckpts`、`p2_cache_*`/`p2_thr*`、`v2_scale_cache_*`、`mobe/*` 等），并用 `sha256sum` 核对两个 checkpoint（`ds_v2_p512_e30.pt` 84,279,593 B、`p2_shared_film_p2048_wce1.pt` 21,661,591 B）；阅读 AMD 会话 `mvs_7c459dd51a8c471693168e35df3fe695` 与 `session_94d4e372-e6a0-4b44-9580-f5116892848b` 的用户/助手消息，核对 one-token-ahead/槽位保护/置换比/模糊兜底（skip+renorm、rank9+ 替代、低精度常驻副本估算）原文；**仅读取，未修改工作区/会话**。**这些结论均为离线权重损失/召回代理（v2 val 24,394 pairs；旧 4-prompt 轨迹的 skip/替代/低精度估算已标注），不是真实 PPL/生成质量/tok/s，未在 MI50/llama.cpp 运行时验证，不构成无阻塞/质量无损承诺。**
- **专家兜底真实 PPL 实验（[I8]，2026-12-26，MI50 llama.cpp 实测，不是 Shallow Infra 引擎实测）**：读取 MI50 环境 `/home/wpp/moe-exp/RESULTS.md`（70 行、8110 B）、`moe_exp.patch`、`results/paired_diff.json` 与生成结果，并在 wpp 侧保存副本 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`；实验在 `/home/wpp/llama-src/src/llama-graph.cpp` 的 `build_moe_ffn` 加确定性同掩码开关（`skip_renorm`/`rawsub`，主栈 0–39 层），用真实 Qwen4-35B-A3B-UD-Q4_K_XL 做 46×512-token chunk / 11,730 位置配对 PPL/KL；**只引用 [I8] 的数值与局限，不把均匀随机 miss、乐观 rawsub、PPL/KL 旋转成引擎质量/性能承诺**；实验后 llama-server 曾用 `/home/wpp/launch_server.sh` 原样恢复（pid 150814/8080 health ok）；**2026-12-26 用户要求默认关闭，已停止（8080 未监听、VRAM 已释放、无自启动项），仅按需启动**。
- **公开事实**：沿用并核对的 AMD MI50 规格/发布稿、ROCm 5.7/6.0/6.3.3/6.4/7.x 文档、LLVM gfx906/gfx908/GFX9 指令页、vLLM 安装文档、llama.cpp build/quantize 与 GGUF 规范（2026-12-25）；**v0.6 增补**：MiniMax-M4 技术报告（arXiv:2612.11484 / HTML v1）与 InfoQ 报道、MFlashKV（arXiv:2612.09588）（2026-12-26 抓取；仅作 §5.9 架构借鉴，不纳入承诺/验收）。
- **未做/不声称**：没有写/改生产代码，没有构建/运行 Shallow Infra 引擎或 HIP kernel；没有修改 Clevis/NexusDB/expert-predictor/MI50 文件（v0.6 仅在 MI50 上运行 llama.cpp 实验并由已恢复的原服务继续提供服务；未改目标机生产文件）；Clevis v2.1 接口与 kernel-public 服务契约仍为设计对齐；NexusDB 新 API/页事务/PLE 运行期转换/table handle 未实现（v0.5 缺口改本地分支/worktree 实施，本任务未改）；PLE 运行期临时转换、量化 GEMV/MoE、PCIe/host 读/持续热、SSM state 预算、GPU IPC/pinned memlock 记账、**预测器 CPU 延迟/router probs 回传/槽位并发与 IN_USE/双缓冲/MTP3 分支预取/引擎端真实 PPL/生成质量/tok/s/no-blocking/模糊或低精度 fallback 在真实缓存轨迹下的质量/性能**、**400K KV 分层任何实测**等均未验证（§9.5/§10）；**不把 2.358% 代理权重损失或离线仿真写成质量无损/已实测；[I8] 是 llama.cpp 模拟 miss 的真实 PPL/KL，不是任务准确率、不是 Shallow Infra 引擎实测、也不代表真实 LRU/预测器轨迹**。
- **文档核验（v0.6）**：本版修改 `/home/wpp/shallow-infra/docs/ARCHITECTURE.md`、`docs/STATE.md`、`README.md`，并保存 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`；`/home/wpp/.minimax/bunny/artifacts/inference-framework/ARCHITECTURE.md` 仍为 v0.5 未同步（待定）。v0.6 检查项：旧“rawsub 误差代理更差”表述已在 §0/§3.5.8/§3.7/§9.5/附录更正并标注作废；新增 §5.9 的“全注意力层≠dense 全扫、indexer 全扫、主 KV top-k”口径与 §3.5.6/§5.5/§6.4/§7/§8 交叉引用一致；检查新增 [I8]/[P6]/[P7]/文档路径；复核表格列数/代码围栏；v0.5 既有 PLE runtime_convert、NexusDB 本地实现、GPU expert cache 等口径保留。

## 附录 B：术语速查

| 术语 | 含义（本文） |
| --- | --- |
| Clevis kernel / v-kernel | Clevis 的宿主可信基础层 / 逻辑隔离执行域；v2.1 为单 `clevis-host` 进程内 1 kernel : N v-kernel |
| layer v-kernel / kernel-public | Clevis 插件归属；普通 `shallow-infra-control`/UI 为 v-kernel；**内嵌宿主 `shallow-infra-embedded` 为 kernel-public（system trust/v10/CAP_KERNEL_SERVICE）** |
| HostApi v10 / `kernel_data_call` / `kernel_service_call` | Clevis v2.1 设计的插件数据/内核服务回调；仅低频控制，不用于热路径 |
| `shallow-infra` | Shallow Infra standalone 原生服务进程/CLI（`serve`），承载热路径、模型、KV/SSM（嵌入式 NexusDB）与 PLE |
| `shallow-infra-embedded` | 加载进 `clevis-host` 的 kernel-public 内嵌宿主（同一 `EngineRuntime`，永不 `dlclose`） |
| `shallow-infra-control` / `shallow-infra-ui` | Clevis v-kernel 控制面适配插件 / 可选 UI 插件 |
| `shallow-infra-backend-amd` | 首版 AMD gfx906 后端插件（C++/HIP cdylib + CPU 专家/PLE 解码路径） |
| `shallow-infra-model-qwen4-moe` | 首版真实模型插件：Qwen4-35B-A3B（`qwen4exp` 混合 SSM/注意力 + MoE + PLE + L40 MTP）+ tokenizer/模板；`shallow-infra-model-llama` 仅可选 dense 回归 |
| 插件组 / direct / shm / control-rpc | 共同部署的最小单元；同组 C ABI 直连/跨组共享内存通道/冷路径 RPC（§2.11；主机侧 spike 已实测核心路径，[I6]） |
| **嵌入式 NexusDB / `nexusdb` crate** | 用户自有项目（§10 本地分支/worktree 实现/验收）；静态嵌入 `shallow-infra-engine` 的存储引擎；负责 KV/SSM 逻辑页/状态表、prefix 索引、驱逐/配额、持久化/快照/offload、**PLE 运行期临时转换/table 映射（无持久 catalog）**；不跨进程、不进 kernel 循环；**不承载 GPU expert cache/host tier/CPU 预测器** |
| **`.ple` 图像 / `ple` crate** | NexusDB 的只读 token-major PLE 图像格式 v1（IQ4_NL/Q4_K/Q5_K/Q6_K/Q8_0 等 blocked、mmap/prefetch、layer/token 寻址、CRC32C、原子 rename）；Qwen4 PLE 表 `per_layer_token_embd.weight [128,160003584]` IQ4_NL **每次启动经 `ple` crate 从 GGUF 临时转换**为 `.ple` v1（20,480,462,848 B≈19.07 GiB；`runtime_root/tmp/ple/<txid>/`，校验后只读 mmap 并立即 unlink；当次运行仍占磁盘页到映射关闭；**不保留长期资产、manifest 不记 digest/pin/GC/备份；回滚重转**）；不另造 loader |
| **Gaps（§10，本地实现）** | NexusDB 能力缺口清单：逐项标 已有/需新增/待 P0 实测、阶段、本地实现 API 语义/不变量、验收门槛、缺失时降级/阻塞；**在用户自有 NexusDB 仓库本地分支/worktree 实现/验收（固定基线 `main@2263b60...`，不在 Shallow Infra 内 fork，push/merge main 需用户同意）；PLE 持久 catalog/GC 已取消** |
| MoE（Qwen4-35B-A3B） | Mixture-of-Experts：256 专家/top-8、expert/shared FFN 512；L0–L39 在 host tier + GPU expert cache，L40 在 GPU |
| **GPU expert cache** | GPU VRAM 上缓存 CPU 侧（host tier）专家的运行时缓存，默认 11000 MiB = 10.742 GiB（`--moe-cache-mib 11000` 实义；≈5,520 槽=40 层×138 槽/层；单专家≈1.9922 MiB）；默认 H=0 统一动态池；按 `(layer, expert_id)` 整专家；槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch/generation、仅 `READY && !IN_USE` 可 LRU 淘汰、token 边界双缓冲 slot map；不持久化、不进 Clevis/NexusDB |
| **Host expert tier** | L0–L39 专家 19.922 GiB 的 host 侧 GGUF mmap/页缓存视图（不是“11GiB host cache”）；按需驻留 |
| SSM state / KV | Qwen4 30 个 SSM 层每序列 recurrent/conv（+hyper-connection/indexer）状态；KV 只覆盖 10 全注意力层 + L40（2 KV heads/256 dim/F16，8K 未压缩上界 ≈176 MiB）；两者逻辑页/状态表归 NexusDB，活跃数据在 GPU HBM |
| PCIe staging / pinned ring | host tier → pinned ring（≤8MiB，受 `ulimit -l=8192 kB` 与 shm/ROCm 锁页/预测器 probs 小环共享总量约束）→ 异步 H2D → GPU staging/空闲槽/双缓冲 next slot map → token 边界原子切换 → 专家计算；不阻塞主推理、不驱逐 IN_USE 槽 |
| MTP3 | Multi-Token Prediction 草稿最多 3 个 token（L40 nextn 层）；目标模型一次 verify；tentative KV + **SSM state checkpoint** 提交/回滚；greedy 必对，非 greedy 视草稿分布支持 |
| PLE / per-layer input embedding | Qwen4 `per_layer_token_embd`（`ngram_size=3`、`heads_per_ngram=8`、`ple.layers=[1]`、16 heads、head_offsets≈150M）；**每次启动从 GGUF 经 `ple` crate 临时转换为 `.ple` v1（`runtime_root/tmp/ple/<txid>/`，校验后 mmap→unlink；无持久资产）**，在 CPU/host lookup；首版 `mmproj` vision 忽略 |
| hyper-connection | Qwen4 每层超连接（count=4、low_rank=256）；由模型插件图声明 |
| GQA / MQA | grouped-query attention / multi-query attention；Qwen4 为 16 Q heads / 2 KV heads |
| wave64 / LDS / MFMA | gfx906 wavefront 64 lanes / 每 CU 64 KiB LDS / Matrix FMA（gfx906 没有；P0 ISA 0 `v_mfma`） |
| Q5_K / Q4_K / Q6_K / Q8_0 / IQ4_NL | Qwen4 UD-Q4_K_XL 的 per-tensor 混合量化类型（分片1 8.799/6.750/5.310/1.733/0.266 GiB；分片2 PLE IQ4_NL 10.729 GiB）；不是“全模型统一 Q4_K” |
| TTFT / TPOT / MTP accept rate | 首 token 延迟 / 每输出 token 时间 / 投机草稿接受率 |
| plan / COW / tentative KV | 加载期编译的可执行计划 / 共享 KV 尾块写时复制 / MTP 未提交的临时 KV 与 SSM state（不输出、不进 prefix、可回滚） |
| **P0 基线 / spike 报告 / 预测器离线评估 / 专家兜底实测** | [I5] `MI50_P0_BASELINE.md`（MI50 实测）；[I6] `plugin-group-spike/REPORT.md`（主机侧原型；仅相对参考，不是性能承诺）；[I7] `expert-predictor` 工作区/会话（离线权重损失/召回代理；非 PPL/tok/s、非 MI50 运行时）；**[I8] `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`（MI50 llama.cpp 真实 Qwen4 模拟 miss PPL/KL，2026-12-26；非 Shallow Infra 引擎实测、非真实缓存轨迹、非任务准确率）** |
| **专家预测 sidecar / one-token-ahead / 模糊专家架构** | CPU 侧异步预测器（逐层 MLP 256→512→512→256，40 层 21.04M 参数，int8≈21MB，不占显存），读 token t 各层 router probs（256 维 f16）预测 token t+1 同层专家（不使用未来信息）；默认 `threshold=0.01`、全局 `B=80` 专家/token、MRU/touch；**模糊专家架构** = 使用-装载解耦 + 预测预取/保留（无质量损失，P1/P2 主线）→ 残余 miss 的模糊/低精度兜底（**rawsub（rank9+ 替补，第一候选）/ skip+renorm（次选）/ 显存低精度常驻副本**；有质量代价、默认关、P3+ 可选评估）；离线 v2 val cold `unified_pred80` 权重损失代理 2.358%（非质量/PPL 结论）；**[I8] 真实 Qwen4 PPL（llama.cpp 模拟 miss）：rawsub 破坏约 skip+renorm 的 50–69%，旧离线代理“rawsub 更差”作废** |
| **rawsub / skip+renorm** | 模糊兜底两种候选（默认关，P3+ 可选；[I8]）：`skip+renorm` = miss 的 top-8 权重置 0、存活权重重归一化（全 miss 该层 MoE 分支输出 0）；`rawsub` = miss 的 top-8 概率置 `p−1e9` 后在未入选专家中按 rank9、10…重新 top-8 替补并用原始 router 概率归一化；[I8] 3%/7.5%/20% 槽 miss 下 rawsub PPL +2.61%/+7.28%/+24.26% vs skip +5.27%/+10.54%/+38.34%；rawsub 为乐观上界（未检查替补真驻留 GPU） |
| **MSA2 / MFlashKV（MiniMax-M4，借鉴不照搬）** | **MSA2**：Shared-KV MQA（128 query heads 共享 1 KV head，每 token 每层缓存 1 个 256 维共享向量且 K/V 共用；RoPE 64 维、V 非旋转 192 维）→ 主 KV 容量约为 MSA 1/4；16-token 块稀疏（选 128 块=2048 token）；compressed multi-head indexer（16 index query heads、单 128 维 index key head、4 个 index key 学习加权压成 1 个 → 4×）；2 层 lookahead（用 `x'_{n-2}` 选块，需训练）。**MFlashKV**：全量 KV 放 SSD、index/开头块/最近/高频块留 HBM、8-bit KV 256 B/token→16 token=4 KiB=1 SSD page、跨层跨请求精确 LRU HBM 池 + prefill 预热、GPU 驱动批量异步读。本文只借系统侧思路到 host RAM（§5.9），不做 SSD 级、不改现有 Qwen4 权重 |
| **Qwen4 “全注意力层” / indexer 全扫 / 主 KV top-k** | Qwen4 41 层=30 SSM+10 全注意力（L3,7,…,39）+L40 MTP；**“全注意力层”是相对 SSM 层的分类名，不是 dense 全扫**：这 10 层是块稀疏注意力——每 query 用 index query 对全部历史块的 **index key cache 全扫**（4 heads×128 维，≈1 KiB/token/层、≈11 KiB/token、400K F16≈4.2 GiB）选 top_k=2048 token（约 128×16-token 块），再只对选中块的完整 K/V（2 KiB/token/层）做精确 attention；稀疏只省每步读取（≤4 MiB/层/token、11 层 ≤44 MiB/token），是否把全量 KV 放 HBM 仍取决于 KV 分配/两级放置策略（8K 全放 HBM；400K 候选放 host RAM） |
| **KV host-RAM 分层 / 400K 候选（§5.9）** | 首版 8K/F16 不变；400K 时主 KV≈8.39 GiB（22 KiB/token）放 host RAM（ephemeral，不写 SSD 热路径），HBM 只留最近窗口/热块/tentative 与 indexer key cache；16-token 块=32 KiB/层/块（4 KiB 对齐）整块异步搬运；跨层/跨请求共享精确 LRU HBM 热池 + prefill 预热；用相邻全注意力层间的 3 个 SSM+MoE 层作超集预取窗口（Qwen4 无 lookahead）；`ulimit -l=8MiB` 下不假设大 pinned，P1 实测 GTT vs 小 pinned ring；全部默认关/未验证 |
| **槽状态机 / 双缓冲 slot map** | 每槽 `FREE → LOADING → READY → IN_USE → READY → (evict) FREE` + 引用计数/epoch/generation；只淘汰 `READY && !IN_USE`；`LOADING` 槽不覆盖；当前层 top-8（MTP3/verify 并集 24–32）pin 到本层/本 step 结束；计算用 active map，预取/装载写空闲槽或 next/staging map，token 边界用 event/timeline semaphore 原子切换；旧 DMA 由 fence/generation 失效；无空闲槽/预测失败取消预取，不阻塞、不驱逐 in-use |
| **H=0 / H=69 / B / threshold** | H 为每层固定热点槽数（其余为动态预测槽）；**H=0 统一 138 动态槽/层**为 v2 数据离线最优；H=69 半分区在旧 4-prompt val 略优但 v2 明显更差（2.79% vs 2.36% 代理损失）；B=每 token 全局预取预算（默认 80 专家/token，按层配额）；threshold=预测分数门控（默认 0.01） |

