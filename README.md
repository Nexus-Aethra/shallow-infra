# Shallow Infra

Shallow Infra 是自研大模型推理框架项目（仓库名 `shallow-infra`，Clevis 整合包名 **Shallow Infra Bundle**，bundle id `shallow-infra-bundle`）。目标是交付具备参数管理、监控、KV cache 管理和高性能推理能力的推理框架：control plane 接入 Clevis，推理热路径保持自有稳定核心；接口按跨后端抽象设计，首个真实落地后端为 **AMD MI50 16GB（gfx906）**，首个真实模型目标为现有 **Qwen4-35B-A3B MoE**（`Qwen4-35B-A3B-UD-Q4_K_XL`，`qwen4exp`）。

本目录用于长期集中记录 Shallow Infra 的架构设计、当前状态/中间变量与产物索引，避免信息只散落在 Bunny artifacts 中。

## 当前阶段（2026-12-27 晚更新；架构 v0.6）

- **2026-12-27 晚进展（A1/A2/A3/B/A4 全部落地；A2 为当晚追加实现）**：
  - **A1 QSA 稀疏 indexer**：修复真实张量名（点号分段）绑定，indexer 在真实权重下激活，16 token 与 CPU 逐 token 一致；`pos>=2048 抛错` 已移除，选择逻辑单测覆盖到 4096，但 **>2048 整模型 prefill 未做数值对拍**。见 `docs/reports/QSA_INDEXER_20261227.md`。
  - **A3 预测驱动动态专家槽位缓存**：明确区分**预测策略**（CPU 异步 sidecar one-token-ahead，经 `set_expert_prediction`/`SI_EXPERT_PREDICT_FILE` 注入；内置 recency 仅兜底）与**槽位/搬运管理**（固定 GPU 槽预算 + 状态机 + copy-stream/event 异步完成 + current∪next 保护 + 最小置换；**LRU 仅预测 miss 时兜底 tie-break，不是主策略**）。外部预测文件实测 `predictor=external_file`、`prefetch_loads=613`、16 token 一致。见 `docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md`。
  - **B/A4 纯 C++ 插件统一 + Clevis RPC**：`shallow-infra-qwen4-core` 的 Rust 实现迁移为内嵌引擎的纯 C++ Clevis 插件（11 RPC 不变），Rust 工程归档 `legacy/rust/`、构建不再依赖 Rust；两插件统一 **ABI v6 / HostApi `api_min=api_max=11`**（删除 legacy `1..=9/32`）。v11 host 下 RT 部署目录 E2E 通过：4 插件 accepting、backend smoke 误差 0、qwen4-core 生成 16 token 与 CPU 基线逐 token 一致。见 `docs/reports/CPP_PLUGIN_V11_QWEN4_CORE_20261227.md` 与 `docs/reports/assets/clevis_v11_e2e_20261227.txt`。
  - **A2 MTP 多 token 推测解码（已实现并验证）**：绑定 `blk.40` + 6 个 `nextn.*`，MTP 私有 QSA 状态起草、target 权威校验 + 快照/回滚事务提交，支持 `--mtp D`（D≥3）。CPU D=3 16/32 token、D=4 16 token 与 `--gpu` 8 token 的输出 id/文本均与无 MTP greedy **逐 token 一致**；接受率约 0.42–0.45（重复型 prompt，非质量基准）。**当前单 token matvec + 30/40 递归 GDN 下不加速（32 token 墙钟约 2.2× 更慢、target 调用 61 vs 36）**，定位为结构忠实/可回滚的正确性实现，批量验证 GEMM 是后续加速前提。见 `docs/reports/MTP_IMPLEMENTATION_20261227.md` 与 `docs/reports/assets/mtp_20261227/`（设计存档 `MTP_LANDING_PLAN_20261227.md` 已加 superseding 指针）。
- **架构 v0.6 已修订**：`docs/ARCHITECTURE.md` 在 v0.5 原文（复制自 `/home/wpp/.minimax/bunny/artifacts/inference-framework/ARCHITECTURE.md`，454,188 B / 2,197 行，sha256 `fb5114b0ba0f6d96db438c1d5339df119a3ff73d958dbcac6294fd496768ea82`）基础上于 `shallow-infra` 本地修订为 **v0.6**（488,311 B / 2,280 行，sha256 `976137939b773f5c295fc1df39ce09b0d4a028f03ea0c53e538f59e24b50a574`）：新增 **[I8] 专家兜底真实 PPL 实测（rawsub 破坏约为 skip+renorm 的 50–69%，推翻旧离线代理方向，rawsub 改第一候选、仍默认关）**与 **§5.9 长上下文 400K KV 分层 / MSA2-MFlashKV 借鉴（HBM–host RAM 两级、indexer key 常驻/量化、预取窗口；不做 SSD 级、不改现有 Qwen4 权重）**；bunny 副本仍为 v0.5、未同步。
- **专家兜底真实 PPL 实验（2026-12-26，[I8]）**：MI50 上真实 Qwen4-35B-A3B-UD-Q4_K_XL + llama.cpp 模拟同掩码专家 miss（3%/7.5%/20% 槽）：rawsub PPL +2.61%/+7.28%/+24.26% vs skip+renorm +5.27%/+10.54%/+38.34%；局限（均匀随机 miss、rawsub 乐观上界、PPL/KL 非任务准确率、非 Shallow Infra 引擎实测）与过程见 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`；专家兜底实验后曾用 `/home/wpp/launch_server.sh` 原样恢复（PID 150814，8080 `/health` ok）；**2026-12-26 起按用户要求默认关闭（已停止；无自启动项，仅按需 `/home/wpp/launch_server.sh` 启动）**。
- **NexusDB P1 API**：用户自有仓库 `/home/wpp/nexus/NexusDB` 本地 worktree/分支 `feat/auto-20261225-462e21a1`（commit `33cdd59`）已推送并创建 **draft PR #76**（https://github.com/Nexus-Aethra/NexusDB/pull/76 ，OPEN/isDraft=true/base main/未合并；本地 main 仍 `2263b60`）。
- **Clevis 多实例 + plugin-bridge**：PR #12 与 PR #13 已合并到 `feat/plugin-bridge`（merge `e1819b9`，PR #13 head `8489656`，HostApi v11 + per-v-kernel bridge worker 共存，复审 APPROVE，P0/P1/P2 全部修复）；PR #10（`feat/plugin-bridge` -> `main`）仍 OPEN；P6 全量迁移 / Windows 未开工。
- **Shallow Infra 引擎本体**：`engine/` 已实现自研 Qwen4 前向引擎（自写 GGUF/mmaps/量化/tokenizer，不链接 ggml/llama.cpp），`--gpu` 走 gfx906 热路径，16/32-token greedy 输出与 CPU 基线逐 token 一致（`docs/reports/QWEN4_SELF_ENGINE_20261227.md`）；QSA 稀疏 indexer 已接线（超长整模型对拍未做）、预测驱动动态专家槽位缓存已落地、Clevis/`qwen4-core` RPC 已 E2E；**MTP 多 token 推测解码已实现（greedy 逐 token 等价，当前不加速，见 `MTP_IMPLEMENTATION_20261227.md`）**。

## 文档索引

| 路径 | 内容 |
|---|---|
| `docs/ARCHITECTURE.md` | Shallow Infra 架构设计 **v0.6**（在 v0.5 原文基础上本地修订：新增 [I8] 专家兜底 PPL 实测与 §5.9 400K KV 分层/MSA2-MFlashKV 借鉴；v0.5 来源 Bunny artifacts `inference-framework/ARCHITECTURE.md`，复制日期 2026-12-26；bunny 副本未同步） |
| `docs/STATE.md` | 当前状态/中间变量：目标机与工具链、模型与路径、已定决策、实测中间值、任务/PR 状态、待确认问题、产物索引 |
| `docs/QWEN4_HIP_BACKEND_ANALYSIS.md` | Qwen4 推理 HIP 功能清单、gfx906 优化与插件升级方向、`shallow-infra-qwen4-core` 参数/KV/专家调度骨架与验证结果（2026-12-27） |
| `docs/SSH.md` | **本地敏感凭据文件**：MI50 SSH 连接信息与密码（权限 600，已在 `.gitignore` 排除）。**不要提交、外传、复制到其他文档或粘贴到聊天/报告中。** |
| `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md` | 专家兜底实测报告（2026-12-26，[I8]；真实 Qwen4 + llama.cpp/MI50 的 skip+renorm vs rawsub 配对 PPL/KL、greedy 抽测、局限；原始 `/home/wpp/moe-exp/RESULTS.md` 的存档副本） |
| `docs/reports/MI50_P0_BASELINE.md` | MI50 P0 基线报告（用户前缀 HIP 工具链、gfx906 微基准、Qwen4 解析与显存预算） |
| `docs/reports/MI50_ENV_AUDIT.md` | MI50 环境只读审计报告 |
| `docs/reports/NEXUSDB_P1_API_REPORT.md` | NexusDB P1 API/事务/持久化/PLE 支撑实现报告 |
| `docs/reports/PLUGIN_GROUP_SPIKE_REPORT.md` | 插件组 / 进程分裂 / 共享内存传输最小 spike 报告（原件 `plugin-group-spike/REPORT.md`） |
| `docs/reports/QSA_INDEXER_20261227.md` | **2026-12-27 晚** QSA 稀疏 indexer 张量名修复、真实权重激活计数、边界单测与 >2048 未对拍边界 |
| `docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md` | **2026-12-27 晚** 预测策略 vs 槽位/搬运层分离、外部 sidecar 注入与多模式 GPU 实测（LRU 仅兜底） |
| `docs/reports/CPP_PLUGIN_V11_QWEN4_CORE_20261227.md` | **2026-12-27 晚** qwen4-core 纯 C++ 迁移、两插件 11..=11/ABI v6、v11 host RT 部署 E2E 与迁移边界 |
| `docs/reports/MTP_LANDING_PLAN_20261227.md` | **2026-12-27 晚** MTP 落地设计存档（blk.40 张量图、快照/回滚面、≥3 draft 验收计划）；顶部已标注实现以 MTP_IMPLEMENTATION 为准 |
| `docs/reports/MTP_IMPLEMENTATION_20261227.md` | **2026-12-27 晚** A2 MTP 已实现：D=3/4 greedy 逐 token 等价实测、接受率/调用数/耗时、快照回滚面、不加速根因与未验证清单 |
| `docs/reports/assets/mtp_20261227/` | MTP 原始证据 JSON/stdout 与 `transcript.txt`（含 GPU 清理确认） |
| `docs/reports/assets/clevis_v11_e2e_20261227.txt` | 2026-12-27 晚 v11 Clevis E2E + 外部预测注入 + QSA 计数 + GPU 清理的原始 transcript |
| `bundle.clevis` | Clevis 整合包声明：`bundle shallow-infra-bundle 0.1.0`，列出 HIP gfx906 后端与 Qwen4 core 两个插件 |
| `.gitignore` | 排除本地敏感文件 `docs/SSH.md`、构建产物与 target/build 目录；仓库已推送至 https://github.com/Nexus-Aethra/shallow-infra |

> 凭据提醒：`docs/SSH.md` 是本地凭据文件，只保存在本机且权限为 600；任何报告、README、STATE、架构文档、git 历史与对外消息中都不得包含其中密码。

## 关键目录 / 端口 / 数据目录摘要

| 项目 | 约定 / 实测值 |
|---|---|
| 项目目录（本机） | `/home/wpp/shallow-infra` |
| 目标主机 | `wpp@192.168.31.121:22`（Ubuntu 26.04，1×MI50 16GB，60GiB RAM，NVMe 可用 216GiB；连接凭据见 `docs/SSH.md`） |
| MI50 工具链前缀 | `~/shallow-infra-p0`（用户前缀 ROCm 6.3.3，无容器/无 sudo） |
| 模型权重目录 | `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/`（两分片共 33.740 GiB；`mmproj-BF16.gguf` 首版不启用） |
| Shallow Infra `data_dir` | `/home/wpp/shallow-infra-data`（已定） |
| 权重导入 | hardlink / 只读注册，不复制 33.7G；`weights root` 不写运行时临时文件 |
| API 监听 | `127.0.0.1:8090`（loopback + Bearer，单模型，vision 关） |
| 嵌入式 NexusDB store | `runtime_root/store/`（由主引擎独占打开；与 Clevis P4 `nexusdb` 数据面不共享） |
| PLE 临时转换目录 | `runtime_root/tmp/ple/<txid>/`（每次启动从只读 GGUF 临时转 `.ple` 约 19.07GiB，只读 mmap 后立即 unlink，不留长期资产） |
| 现有推理服务 | `llama-server`（Vulkan，端口 8080）**默认关闭**（2026-12-26 起；已停止、8080 未监听、VRAM 已释放；非 systemd、无自启动项；仅在需要时用 `/home/wpp/launch_server.sh` 按需启动，新引擎避免占用 8080） |
| 插件组 / shm | 默认同组同进程 direct C ABI；显式 aux 组拆进程走 memfd shm ring/tensor；RPC 仅冷路径 |

## Qwen4 自研推理引擎（engine/）

- 独立 C++17 引擎，自有 GGUF/量化/tokenizer/40 层 Qwen4 前向；不链接 ggml/llama.cpp。
- 构建：`cd engine && ./build_engine.sh`（依赖 `shallow-infra-p0/env.sh` 的 hipcc/ROCM 与 `shallow-infra-runtime/hip-gfx906/libshallow_infra_hip_gfx906.so`）。
- CPU 运行：`../build/shallow-infra-engine --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL --prompt "..." --max-tokens 16 --temp 0 --threads 10`
- MTP 推测解码（greedy，D≥3；输出与无 MTP 逐 token 一致，当前不加速）：追加 `--mtp 3 --mtp-stats-out /tmp/mtp.json`；stdout 为文本，stderr 有 `[mtp] ids:` 与 `[mtp] stats`（接受率、mtp/target/seed 前向数、分段耗时）。详见 `docs/reports/MTP_IMPLEMENTATION_20261227.md`。
- GPU 加速：追加 `--gpu`（非专家量化权重上传 HBM）。专家走**预测驱动的动态槽位缓存**（不再有 `SI_GPU_EXPERT_LAYERS` 静态前 N 层；该变量已废弃并打印提示）：
  - `SI_GPU_EXPERT_CACHE_MB`（默认 8192）/ `SI_GPU_EXPERT_SLOTS_PER_LAYER`（clamp 8..138，8192MiB 实测 112）控制固定槽预算；
  - `SI_GPU_ASYNC_PREFETCH=0` 关异步拷贝（同步对照）；`SI_EXPERT_PREFETCH_K`（默认 16）为内置 recency 兜底候选数；`SI_EXPERT_PREDICTOR=none` 关预测；
  - 外部 CPU 异步 sidecar 注入：`SI_EXPERT_PREDICT_FILE=<每行 layer:e1,e2,...>`（每步重放，统计 `predictor=external_file`），或引擎 API / Clevis RPC `set_expert_prediction`（`predictor=external`）；
  - 预测策略只给候选集合，槽位状态机负责 admission/pin/最小置换/异步搬运，**LRU 仅在预测 miss/无预测时作淘汰 tie-break**；详见 `docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md`。
  - `SI_QSA_DENSE=1` 强制全 cell（QSA 调试/参考）；`SI_DUMP_DIR` 导出中间张量。
- 现状与限制：QSA indexer 已接线并在短上下文激活（>2048 选择逻辑有单测、未做超长整模型对拍）；MTP 已实现 greedy 等价的事务式推测解码（仅 greedy/短上下文、未接 Clevis RPC、当前无批量验证故不加速，见 `MTP_IMPLEMENTATION_20261227.md`）；Clevis RPC 由 `plugins/shallow-infra-qwen4-core` 内嵌提供（见下）；详见 `docs/reports/QWEN4_SELF_ENGINE_20261227.md` 与 20261227 晚报告。

## Clevis 插件（plugins/，统一纯 C++ 标准）

- `plugins/shallow-infra-backend-hip-gfx906/`：gfx906 HIP 后端插件（`smoke`/`microbench`/`executor_selftest`），纯 C++ 入口，**ABI v6、HostApi `api_min=api_max=11`**。
- `plugins/shallow-infra-qwen4-core/`：内嵌自研引擎的 qwen4-core 插件，11 个 RPC（`info/state/reset/begin_step/end_step/step/kv_tentative/hip_info/nexus_map_attach/nexus_map_detach/upload_complete`），同样 **11..=11 / ABI v6**；纯 C++ 构建 `bash build_clevis_plugin.sh`（自动用 `clevis sdk generate --lang cpp` 生成头，已签入 `generated/cpp/`）。旧 Rust 实现归档于 `legacy/rust/`，**不再参与构建**。
- 共享原生入口/线协议模板：`plugins/common/cpp/clevis_cpp_abi.hpp`（bincode v1、descriptor static_assert sizeof=104、`CLEVIS_CPP_PLUGIN_ENTRY` 宏）。
- v11 host 端到端实测与 RT 部署/回滚说明：`docs/reports/CPP_PLUGIN_V11_QWEN4_CORE_20261227.md`。
