# Shallow Infra

Shallow Infra 是自研大模型推理框架项目（仓库名 `shallow-infra`，Clevis 整合包名 **Shallow Infra Bundle**，bundle id `shallow-infra-bundle`）。目标是交付具备参数管理、监控、KV cache 管理和高性能推理能力的推理框架：control plane 接入 Clevis，推理热路径保持自有稳定核心；接口按跨后端抽象设计，首个真实落地后端为 **AMD MI50 16GB（gfx906）**，首个真实模型目标为现有 **Qwen4-35B-A3B MoE**（`Qwen4-35B-A3B-UD-Q4_K_XL`，`qwen4exp`）。

本目录用于长期集中记录 Shallow Infra 的架构设计、当前状态/中间变量与产物索引，避免信息只散落在 Bunny artifacts 中。

## 当前阶段（截至 2026-12-26，v0.6）

- **架构 v0.6 已修订**：`docs/ARCHITECTURE.md` 在 v0.5 原文（复制自 `/home/wpp/.minimax/bunny/artifacts/inference-framework/ARCHITECTURE.md`，454,188 B / 2,197 行，sha256 `fb5114b0ba0f6d96db438c1d5339df119a3ff73d958dbcac6294fd496768ea82`）基础上于 `shallow-infra` 本地修订为 **v0.6**（488,311 B / 2,280 行，sha256 `976137939b773f5c295fc1df39ce09b0d4a028f03ea0c53e538f59e24b50a574`）：新增 **[I8] 专家兜底真实 PPL 实测（rawsub 破坏约为 skip+renorm 的 50–69%，推翻旧离线代理方向，rawsub 改第一候选、仍默认关）**与 **§5.9 长上下文 400K KV 分层 / MSA2-MFlashKV 借鉴（HBM–host RAM 两级、indexer key 常驻/量化、预取窗口；不做 SSD 级、不改现有 Qwen4 权重）**；bunny 副本仍为 v0.5、未同步。
- **专家兜底真实 PPL 实验（2026-12-26，[I8]）**：MI50 上真实 Qwen4-35B-A3B-UD-Q4_K_XL + llama.cpp 模拟同掩码专家 miss（3%/7.5%/20% 槽）：rawsub PPL +2.61%/+7.28%/+24.26% vs skip+renorm +5.27%/+10.54%/+38.34%；局限（均匀随机 miss、rawsub 乐观上界、PPL/KL 非任务准确率、非 Shallow Infra 引擎实测）与过程见 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`；专家兜底实验后曾用 `/home/wpp/launch_server.sh` 原样恢复（PID 150814，8080 `/health` ok）；**2026-12-26 起按用户要求默认关闭（已停止；无自启动项，仅按需 `/home/wpp/launch_server.sh` 启动）**。
- **NexusDB P1 API**：用户自有仓库 `/home/wpp/nexus/NexusDB` 本地 worktree/分支 `feat/auto-20261225-462e21a1`（commit `33cdd59`）已推送并创建 **draft PR #76**（https://github.com/Nexus-Aethra/NexusDB/pull/76 ，OPEN/isDraft=true/base main/未合并；本地 main 仍 `2263b60`）。
- **Clevis 多实例 + plugin-bridge**：PR #12 与 PR #13 已合并到 `feat/plugin-bridge`（merge `e1819b9`，PR #13 head `8489656`，HostApi v11 + per-v-kernel bridge worker 共存，复审 APPROVE，P0/P1/P2 全部修复）；PR #10（`feat/plugin-bridge` -> `main`）仍 OPEN；P6 全量迁移 / Windows 未开工。
- **Shallow Infra 引擎本体**：`engine/` 已实现自研 Qwen4 前向引擎（自写 GGUF/mmaps/量化/tokenizer，不链接 ggml/llama.cpp），`--gpu` 走 gfx906 热路径，16-token greedy 输出与 llama.cpp 参考一致（`docs/reports/QWEN4_SELF_ENGINE_20261227.md`）；QSA 长上下文稀疏 indexer（>2048 token）、MTP、动态专家缓存、Clevis/`qwen4-core` RPC 集成仍待实现。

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
- GPU 加速：追加 `--gpu`（非专家量化权重上传 HBM）；追加环境变量 `SI_GPU_EXPERT_LAYERS=all` 可静态上传可容纳的 routed expert 层（MI50 16 GB 实测 27 层，启动约 5.7 s）。
- 当前限制：QSA 稀疏 indexer（>2048 token）、MTP、NexusDB/Clevis RPC 集成未接；详见 `docs/reports/QWEN4_SELF_ENGINE_20261227.md`。
