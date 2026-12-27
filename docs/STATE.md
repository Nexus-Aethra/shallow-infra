# Shallow Infra 当前状态 / 中间变量

- **更新时间**：2026-12-27 深夜（CST；同日晚条目保留；深夜追加 ① QSA >2048 长上下文真实对拍闭合 `QSA_LONG_CONTEXT_CROSSCHECK_20261227.md`，② Clevis 严格 HostApi 11-only + 官方统一 C++ 模板对齐与重建 E2E `CLEVIS_CPP_TEMPLATE_V11_ALIGN_20261227.md`，代码提交 `2b58a6b` 在 `feat/qwen4-next`；晚些时候已追加 A2 MTP，见 `MTP_IMPLEMENTATION_20261227.md`）
- **架构版本**：**v0.6**（在 `shallow-infra` 本地修订；`docs/ARCHITECTURE.md` 488,311 B / 2,280 行，sha256 `976137939b773f5c295fc1df39ce09b0d4a028f03ea0c53e538f59e24b50a574`）。v0.6 新增：[I8] 专家兜底真实 PPL 实测（rawsub 破坏约为 skip+renorm 的 50–69%，推翻旧离线代理方向；rawsub 改第一候选、仍默认关）与 §5.9 长上下文 400K KV 分层 / MSA2-MFlashKV 借鉴（HBM–host RAM 两级、indexer key 常驻/量化、预取窗口；不做 SSD 级、不改现有 Qwen4 权重）。v0.5 原文（454,188 B / 2,197 行，sha256 `fb5114b0ba0f6d96db438c1d5339df119a3ff73d958dbcac6294fd496768ea82`）来自 `/home/wpp/.minimax/bunny/artifacts/inference-framework/ARCHITECTURE.md`（bunny 副本仍为 v0.5、未同步）。
- **当前阶段（2026-12-27 晚）**：自研 C++17 引擎已跑通真实 Qwen4-35B-A3B greedy 生成（CPU/GPU 逐 token 一致）；**A1 QSA 稀疏 indexer 已接线、短上下文激活，且 >2048 长上下文真实对拍已于深夜闭合**（2246 token vs CPU oracle，6 位置×10 层；p2047 cell 集合 10/10 完全一致、6 位置 argmax 全一致、`cells_selected=25,039,770` 解析精确相等；残余为截止线整块近 tie 互换+级联漂移，详见 §4.5.2 与 `QSA_LONG_CONTEXT_CROSSCHECK_20261227.md`）；**A3 预测驱动的动态专家槽位缓存已落地**（预测策略与槽位/搬运层分离，LRU 仅兜底；外部 sidecar 文件注入实测 `predictor=external_file`、`prefetch_loads=613`、16 token 一致）；**B/A4 插件统一为纯 C++ Clevis 插件并完成官方模板/严格 v11 对齐**（qwen4-core Rust 已迁移归档，两插件 `api_min=api_max=11`/ABI v6；深夜 `2b58a6b` 把手写 ABI 头替换为逐字节 vendor 的官方 `clevis_plugin.hpp`，并从 Clevis main `1b652201` 重建严格 11-only host/sys，5 插件含新增 plugin-bridge 全部 accepting，E2E 16 token 一致、错误路径与线格式验证通过、清理回基线，详见 §4.5.2 与 `CLEVIS_CPP_TEMPLATE_V11_ALIGN_20261227.md`）。**A2 MTP 多 token 推测解码已实现并通过 greedy 逐 token 等价验证**（绑定 `blk.40`+`nextn.*`，MTP 私有 QSA 状态草稿 + target 快照/回滚事务校验，D=3 16/32 token、D=4 16 token CPU 与 D=3 8 token GPU smoke 输出 id/文本均与无 MTP 基线一致；接受率 0.42–0.45（重复型 prompt，非质量基准），但单 token matvec + 30/40 递归 GDN 下无批量验证、**不加速**（32 token 墙钟 34.38s vs 15.72s，target 调用 61 vs 36），详见 `docs/reports/MTP_IMPLEMENTATION_20261227.md` 与 `docs/reports/assets/mtp_20261227/`）。**深夜两项闭合（QSA 长上下文对拍、Clevis 官方模板+严格 v11 重建 E2E）见 §4.5.2 与两份 `*_20261227.md` 报告；当前工作分支 `feat/qwen4-next`（HEAD `2b58a6b`，已 ff push；`origin/main=7b38509` 含 MTP）。** 详见 §4.5.1/§4.5.2 与 `docs/reports/` 20261227 报告。
- **口径声明**：P0/插件 spike 数字为对应任务实测；专家预测器/缓存回放结果为**离线评估（权重损失/召回代理指标，非真实 PPL/生成质量/tok/s）**；A3 引擎内实测为短 prompt、含 H2D 上传的端到端数字，**不是通用吞吐基准**；[I8] 是 MI50 上真实 Qwen4 + llama.cpp 的模拟 miss PPL/KL 实测（非 Shallow Infra 引擎、非真实缓存轨迹、非任务准确率）；§5.9 的 400K KV 数字为粗估/候选、未验证；其余性能门槛均为待实测校准的工程目标。

---

## 1. 目标机与工具链

| 项目 | 当前值 |
|---|---|
| 目标机 | `wpp@192.168.31.121:22`（凭据仅见 `docs/SSH.md`，勿写入其他文档） |
| OS | Ubuntu 26.04 LTS（内核 7.0.0-56-generic，Xeon E5-2670 v2 10C/20T） |
| GPU | 1×AMD MI50 16GB（gfx906，实际 VRAM 15.984 GiB，空闲可用约 15.493 GiB；60 CU，wave64） |
| 内存 / 磁盘 | 60 GiB RAM；NVMe 可用 216 GiB |
| ROCm/HIP 工具链 | ROCm 6.3.3 用户前缀 `~/shallow-infra-p0`（hipcc 6.3.42134 / rocminfo / rocm-smi 可用，直接识别 gfx906，无需 `HSA_OVERRIDE`）；syslibs 补 `libxml2.so.2` + `libicu74` |
| 资源限制 | `ulimit -l=8MiB`（8192 kB），nofile 1024 |
| 容器 / 权限 | 无容器（不使用 Docker）；无 sudo（`wpp` 在 sudo 组但需交互密码，未使用） |
| 已有服务 | `llama-server`（Vulkan，端口 8080，非 systemd，`/home/wpp/launch_server.sh` 启动）：**默认关闭（2026-12-26 用户要求）**，已停止（`pgrep` 无进程、8080 未监听、VRAM 已释放；无 systemd/autostart 自启动项）；需要时再执行 `/home/wpp/launch_server.sh` 按需启动（停服前为 PID 150814；P0 阶段曾为 PID 108326） |
| 就绪工具 | Rust/cargo 1.96.0、git 2.53.0、cmake 4.2.3、gcc 15.2.0、make 4.4.1、ninja 1.13.2、python3 3.14.4；系统 clang 缺失（可用 ROCm clang 18/gcc） |

## 2. 模型与路径

- **模型目录**：`/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/`
  - 两分片 GGUF：`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`（24,719,106,144 B）+ `00002-of-00002.gguf`（11,520,258,240 B），合计 **33.740 GiB**；`mmproj-BF16.gguf` 0.84 GiB（vision 首版关）。
- **结构（P0 解析，`general.architecture = qwen4exp`）**：41 层 = 30 SSM/递归层 + 10 全注意力层（L3,7,…,39）+ 1 MTP 层（L40）；hidden 2048；**256 专家/top-8**，expert/shared FFN 512；attention 16 heads / 2 KV heads（GQA），key/value length 256，rope dim 64；**10 个“全注意力层”是相对 SSM 的分类名、本身为块稀疏注意力**：每 query 对全部历史块的 index key cache 全扫（indexer `head_count=4`、`key_length=128`、`top_k=2048`）选 top-k，再只读选中块的主 K/V；400K 下 indexer key cache 粗估 F16 ≈4.2 GiB（图语义待核实），主 KV ≈8.39 GiB（见 ARCHITECTURE §5.9）；SSM inner_size 4096 / state_size 128 / group_count 16 / time_step_rank 32 / conv_kernel 4；hyper_connection count=4 / low_rank=256。
- **PLE**：`per_layer_token_embd.weight [128,160003584]`，IQ4_NL，分片 2 共 **10.729 GiB**（`ngram_size=3`、`heads_per_ngram=8`、`ple.layers=[1]`、16 heads、head_offsets≈150M）。
- **`--moe-cache-mib 11000` 语义（已纠正）**：是 **GPU 侧 10.742 GiB expert cache**（缓存 CPU 侧专家，覆盖约 52.6% 专家），**不是 host cache**；CPU/GTT 放 L0–L39 专家 19.922 GiB，L40 专家 0.516 GiB 在 GPU；非 MoE 权重 2.574 GiB；PLE 10.729 GiB 磁盘 mmap 懒加载。
- **预算对账**：旧 llama-server 实测 VRAM 14.263 GiB = 非 MoE 2.574 + L40 0.516 + GPU expert cache 10.742 + KV/工作区 0.431；GTT 20.239 GiB；GPU 缓存约 5,520 槽 = 40 层 × 138 槽/层，单专家约 1.9922 MiB。
- **现有启动参数**：`--load-mode none --lazy-mode on --cache-ram 0 -ot per_layer_token_embd=CPU -ngl 99 --n-cpu-moe 40 --moe-cache-mib 11000 -c 8192 -fa on --jinja -np 1 -ctk f16 -ctv f16 -b 2048 -ub 1024 -t 20 --spec-type draft-mtp --spec-draft-n-max 3`。

## 3. 已定决策

1. **命名与交付**：项目 **Shallow Infra**（仓库 `shallow-infra`），Clevis 整合包 **Shallow Infra Bundle**（`shallow-infra-bundle`）；首版同时支持 standalone 独立进程 + `clevis-host` 内嵌双宿主；跨后端抽象接口，首个真实落地后端 AMD MI50（gfx906），HIP/ROCm 主路线、Vulkan/RADV 兜底对照。
2. **部署形态**：无 Docker/容器、无 sudo、主机直装；Clevis + Shallow Infra + 模型直接部署到同一台 MI50 主机。
3. **数据目录与权重**：`data_dir=/home/wpp/shallow-infra-data`；权重 hardlink / 只读注册导入，不复制 33.7G。
4. **API 与模型**：API `127.0.0.1:8090` loopback + Bearer；单模型；vision 关。
5. **KV/SSM 持久化阶段**：P1 运行时非持久（ephemeral/relaxed，无 per-token fsync）→ P2 可选 offload → P3 快照默认关；KV cache（含 30 层 SSM state）与 PLE 用嵌入式 NexusDB 实现。
6. **PLE runtime_convert**：每次启动从只读 GGUF 临时转换为 `.ple` v1 图像（临时 `.ple` 约 **19.07 GiB**，位于 `runtime_root/tmp/ple/<txid>/`，只读 mmap 后立即 unlink，不留长期资产；重启/回滚重转，不另造 loader）；manifest 只记来源张量/转换规格，不记持久 `.ple` digest/pin。
7. **NexusDB 归属**：NexusDB 是用户自有项目（`/home/wpp/nexus/NexusDB`），能力缺口在本地 worktree/分支实现与验收，不在 Shallow Infra 内 fork，基线 `main@2263b60b7e88ca54aca3326b3e1bc404fff1e28e`；可 push 工作分支并建 draft PR，但不合并 main；热路径不得用 `Table::get/set` Vec 冒充。
8. **专家预测与“模糊专家架构”**：Qwen4 MoE 采用用户提出的模糊专家架构 + 已训练的专家预取模型，目标为动态预测装载/分支预取专家、无阻塞推理与消除等待；架构为 CPU 异步预测 sidecar（逐层 MLP 256→512→512→256，40 层约 21.04M 参数，int8 约 21MB，不占显存）+ one-token-ahead 同层预测 + 全局预算 `B=80`/token + 高置信门控 `threshold=0.01` + MRU/touch + 默认 `H=0` 统一动态槽池（每层 138 槽 / 40 层约 5,520 槽）。
   - 使用-装载解耦：槽状态 `FREE/LOADING/READY/IN_USE` + 引用计数/epoch/generation；仅 `READY && !IN_USE` 可淘汰；当前 top-8（MTP3 并集约 24–32）pin；token 边界双缓冲 slot map + event/timeline semaphore；旧 DMA fence 防覆盖；不等待预取 H2D、不驱逐正在计算的槽。
   - **离线 v2 val cold 回放**：demand miss 9.28/token、命中率 97.10%、预取+demand 上传 17.36 专家/token（≈34.6 MiB/token）、权重损失代理 **2.358%**（无预取 3.58%；H=69 半分区 2.79%）。**2.358% 仅为离线权重损失代理，不是真实 PPL/生成质量，也不是无阻塞实测。**
   - **路线**：P1/P2 先做无质量损失的计算/装载解耦 + 预测预取；**模糊/低精度兜底默认关，P3+ 再评估，且必须真实 PPL/生成/真实缓存轨迹验证**。2026-12-26 [I8] 真实 PPL 实测：**rawsub（rank9+ 替补）对 PPL 的破坏约为 skip+renorm 的 50–69%，旧离线等方差代理“rawsub 更差”作废；rawsub 改为第一候选、skip+renorm 次之**（仍是均匀随机 miss 模拟/乐观上界，非引擎实测）。
   - **400K 长上下文 KV（v0.6 新增，§5.9，候选默认关）**：不碰 SSD、不改现有 Qwen4 权重；主 KV ≈8.39 GiB 放 host RAM、indexer key cache 常驻 HBM 并优先评估 INT8/FP8（≈1.05/2.1 GiB）、16-token 块整块异步搬运、共享 LRU 热池 + 3 个 SSM 层的超集预取窗口；shared-KV MQA / 学习式 index 压缩 / 2 层 lookahead 需重训、不免费可得。
9. **插件组 / 进程分裂**：同组插件同进程内存级直连（指针级接口必须同组）；可选插件/组拆到另一进程，跨进程走 manifest 声明的共享内存 ring/张量区（zero-copy，GPU IPC 不可靠时降级 pinned shared memory）；RPC 仅冷路径；放置/通道违例启动前 fail-closed。
10. **首版范围**：保持 8MiB memlock；插件组默认同组 + aux shm 示例；7–8B dense GQA 仅可选回归/对拍。

## 4. 实测与中间值

### 4.1 MI50 P0 基线（2026-12-25，报告见 `docs/reports/MI50_P0_BASELINE.md`）

- **HBM 带宽（实测）**：read **837.62 GB/s**（256MiB，约理论 1024 GB/s 的 81.8%；2GiB 822.50 GB/s）、copy **758–759 GB/s**、write **605–612 GB/s**。
- **FP16 原型 kernel（朴素未优化）**：GEMV 最高 **415.88 GB/s**（0.415 TFLOPS；其余 shape 191–298 GB/s）；GEMM 最高 **2.955 TFLOPS**（M=128,N=8192,K=2048；约标称 FP16 峰值的 11.2%）；相对 CPU FP64 参考 max_rel ≈1e-6～5e-6。
- **ISA 检查**：gfx906 产物中 `v_mfma`=0、`v_dot2`=0、`v_dot4`=0、`v_pk_fma_f16`=0；FP16→FP32 乘加由 258 条 `v_fma_mix_f32` 完成。
- **停服/恢复窗口**：2026-12-25 22:00:45–22:01:11 CST（26s）停原 `llama-server`（PID 83784）→ 3s `hip_bench` → 按原脚本/environ 恢复为 **PID 108326**（21s 就绪，`/health` ok）；VRAM 14.783 GiB → 空闲 0.491 GiB；launch 脚本/二进制 sha256 未变；空闲可用 VRAM 15.493 GiB。
- **未验证（转 P1 优先微基准）**：量化 GEMV/MoE（Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL 反量化）、PCIe host↔GPU 带宽、host RAM 读带宽、gfx906 持续满载热/功耗/降频、PLE 运行期临时转换耗时/临时盘峰值/unlink 语义、NexusDB 嵌入 KV/SSM 性能、SSM state 实际大小/预算闭合、GPU/HIP IPC 与 pinned memlock 行为、MTP 接受率与 SSM checkpoint 正确性。

### 4.2 插件组 spike（2026-12-25，本机 Linux 原型，非 MI50/非生产运行时；报告见 `docs/reports/PLUGIN_GROUP_SPIKE_REPORT.md`）

- 33 项 placement 测试 + 5 种握手字段注入；3 个真实 cdylib 同组 C ABI 直调/跨组 direct 拒绝（`SI_ERR_PLACEMENT=-2`）；debug/release 各 58 tests（placement 33、core 15、direct 1、shm e2e 9），selftest 12/12，全部 exit 0。
- owner+worker 两进程：`memfd_create` 区域 **16,859,136 B** + `SOCK_SEQPACKET`/`SCM_RIGHTS`；握手后关闭并 unlink bootstrap socket；双向 SPSC ring（8×4096B，inline ≤4064B）+ 4×4MiB tensor 槽；futex 背压/空闲；seq/checksum/epoch/槽状态机；心跳超时检测约 **193ms**。
- 8MiB `ulimit -l` 复测通过（memfd + SCM_RIGHTS 不依赖 mlock / MAP_LOCKED）；但后续 GPU `hipHostRegister`/HSA pinned 仍受 8MiB 限制。
- 参考性能（本机单次，噪声大）：同组 B→A direct 约 17.72 ns/call，host→A 约 11.49 ns/call；1KiB ring 1.46M msg/s / 1.50 GB/s；64KiB tensor 8.54 GB/s；4MiB tensor 8.64 GB/s。
- **限制**：仅本地 Linux 原型；未做 GPU/HIP IPC、pinned memlock 记账、Clevis 集成、生产运行时接入。

### 4.3 专家预测器（离线评估，非 MI50 实测）

- 工作区：`/home/wpp/.minimax/sessions/mvs_7c459dd51a8c471693168e35df3fe695/workspace/expert-predictor/`（`DESIGN.md` / `PLAN.md` / `README.md` / `predictor_models.py` / `results/`）。
- 数据：与本地同一 Qwen4-35B-A3B UD-Q4_K_XL GGUF 同源；1000 prompts / 242,245 decode steps（train 193,582 / val 24,494 / test 24,169）；云端 W7900D 采集/训练。
- **主力 checkpoint**：`results/ckpts/ds_v2_p512_e30.pt`（84,279,593 B，21.04M 参数，sha256 `6145077291fcc1e76d47346ef6f1922a362c8eeae31436b60c6c7dc10a69a3e3`；val WR@69=0.9452，recall@8/16/32/50=0.5371/0.7164/0.8475/0.9057）。
- **紧凑备选**：`results/ckpts/p2_shared_film_p2048_wce1.pt`（21,661,591 B，5.41M 参数，sha256 `cb07062520f1c9a3bc17ece68c32f78e24bf640610f3f6a5328746202df8012a`；等上传下权重损失约差 0.075pp，CPU MACs 约 10×，默认不选）。
- 离线回放（v2 val cold，H=0/B=80/thr=0.01/138 槽每层/MRU+touch）：demand miss 9.28/token、命中率 97.10%、上传 17.36 专家/token ≈34.6 MiB/token、权重损失代理 2.358%（无预取 13.54 miss/token、26.97 MiB/token、3.58%；H=69 半分区 2.79%）；平均置换 17.13 槽/token、槽寿命约 322 tokens（理想无冲突模拟）。
- **未验证**：真实 PPL/生成质量、预测器 CPU 延迟（Xeon 无 AVX2）与 router probs 异步回传、槽位 IN_USE/并发/双缓冲保护、MTP3 分支预取、残余 demand_miss 等待（no-blocking 未实测）、int8 量化对新 v2 checkpoint 的损失、模糊/低精度兜底质量边界。

### 4.4 专家兜底真实 PPL 实验（2026-12-26，MI50 llama.cpp 实测，非 Shallow Infra 引擎；报告见 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`，[I8]）

- 原始工作目录（MI50 环境）：`/home/wpp/moe-exp/`（`RESULTS.md`、`moe_exp.patch`、`corpus/corpus.txt`、`logs/`、`results/`、`llama-graph.cpp.orig`/`.h.orig`）；wpp 侧存档 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`。
- 方法：`/home/wpp/llama-src/src/llama-graph.cpp` 的 `build_moe_ffn` 加 `LLAMA_MOE_EXP_MODE=none|skip_renorm|rawsub`、`LLAMA_MOE_EXP_RATE`、`LLAMA_MOE_EXP_SEED`；只作用主栈 0–39 层（排除 L40 MTP）；同 `(layer, position, slot)` 确定性掩码供两方案配对共用；`RATE=0` 与 baseline 一致（KL=0、top-1 100%）。
- 评测：真实 Qwen4-35B-A3B-UD-Q4_K_XL，46 个 512-token chunk（中文/数学/英文文档/代码，23,552 token，11,730 个 next-token 位置）；perplexity `-c 512 -b 512 -ub 512` 不走 MTP；生产同配置（`--n-cpu-moe 40 --moe-cache-mib 11000 -fa on f16 KV`）；baseline PPL 3.4682±0.0781（KL 模式 base 3.4596）。
- 结果（同掩码配对；每槽 miss 率 → skip_renorm PPL vs rawsub PPL）：
  - 3%（≈9.7 专家/token，≈离线 v2 cold 9.28）：+5.27%±0.85%（KL 0.1945，top-1 88.39%） vs **+2.61%±0.80%**（KL 0.1829，top-1 88.65%）；配对 Δln(skip−rawsub)=+0.0256±0.0063（t=4.1）。
  - 7.5%（≈24.1，≈生产旧测 23–24）：+10.54%±1.16%（KL 0.3332） vs **+7.28%±1.10%**（KL 0.3170）；Δln=+0.0299±0.0082（t=3.6）。
  - 20% 压力（≈64.3）：+38.34%±2.14%（KL 0.6823） vs **+24.26%±1.79%**（KL 0.5914）；Δln=+0.1073±0.0147（t=7.3）。
  - **结论**：rawsub 对 PPL 的破坏约为 skip+renorm 的 50%/69%/63%；与旧离线“独立等方差代理”方向相反（旧代理作废）；旧轨迹丢权代理/低精度常驻副本估算仍非 PPL，未量化验证。
- 局限：均匀随机 miss（非真实 GPU cache/LRU/预测器轨迹）；rawsub 为乐观上界（假定 rank9+ 总驻留 GPU；离线 rank9 已缓存 84.6%；slotsub 未测）；同 chunk 位置掩码固定复用/单 seed，标准误或低估方差；PPL/KL 为分布偏移非任务准确率；仅主栈 0–39 层、ctx 512、L40 未掩码；未测性能/工程成本（额外 top-16 排序、替补驻留）。greedy 抽测（4 prompt/384 token/含 MTP3）仅定性：变体很早分叉，无明显错答。
- 服务状态：实验结束后曾用 `/home/wpp/launch_server.sh` 原样恢复 llama-server（PID 150814，`127.0.0.1:8080/health` ok，不带实验环境变量）；**2026-12-26 用户要求默认关闭，已停止（8080 未监听、VRAM 已释放、无自启动项），仅在需要时按需启动**。

### 4.5 任务 / PR 状态

- **NexusDB P1 API（draft PR #76）**：仓库 `/home/wpp/nexus/NexusDB`，worktree `/home/wpp/nexus/NexusDB/.worktrees/feat-auto-20261225-462e21a1`，分支 `feat/auto-20261225-462e21a1`，commit `33cdd591f70f908f81aa1748d36592fae557a256`；已推送并创建 draft PR #76：https://github.com/Nexus-Aethra/NexusDB/pull/76 （OPEN / isDraft=true / base main / 未合并）；本地 main 仍 `2263b60`、worktree clean。
  - 已实现：`PageSpace` 固定页/lease/借用视图/批量读写/epoch 回收/统计与错误码；`Durability::{Ephemeral,Relaxed,Strict}`；`atomic_batch`/savepoint/rollback；namespace 配额/回收/指标；`nexusdb::ple`/`PleTable` 与单张量 PLE（`pack_tensor` / `ple_tool pack --tensor`）；测试 `p1_pagespace` 7/7、`p1_transactions` 8/8、`p1_ple` 1/1，全工作区 `cargo test --workspace --no-fail-fast` exit 0；文档 `docs/PAGE-SPACE-P1.md`。
  - **限制**：真实 Qwen4 10.7GiB PLE 未 pack（仅合成小张量 IQ4_NL 测试）；GPU/DMA/COW/真实 kill-9/MI50 未做；报告 §9 有 5 个待拍板点。
- **Clevis 多实例 + plugin-bridge（2026-12-27）**：PR #12（C++ SDK codegen）与 PR #13（多实例 v-kernel + `clevis-worker` 共存，HostApi v11，head `8489656`）已合并到 `feat/plugin-bridge`（merge commit `e1819b9`）；`feat/multi-instance-p1` worktree clean，最终复审 APPROVE（P0/P1/P2 全部修复，仅余 3 条非阻塞增强建议）。PR #10（`feat/plugin-bridge` -> `main`）仍 OPEN 未合并；本地 main 未合入该特性；P6 全量迁移 / Windows 未开工。
- **架构 v0.6**：shallow-infra 本地修订完成（488,311 B / 2,280 行，sha256 `976137939b773f5c295fc1df39ce09b0d4a028f03ea0c53e538f59e24b50a574`）；v0.5 原文（454,188 B / 2,197 行，sha256 `fb5114b0...`）仍存于 bunny artifacts（未同步）。**v0.6 新增**：[I8] 专家兜底真实 PPL 实验、§5.9 400K KV 分层/MSA2-MFlashKV 借鉴、§3.10.2 #10 微基准、§6.4 400K 指标、§7/§8 阶段与授权更新、[P6]/[P7] 外部来源。
- **Shallow Infra 引擎本体**：~~尚未实现~~（**2026-12-27 晚已实现并跑通真实模型，见下方“Qwen4 自研引擎”与 §4.5.1；本条保留为历史**）；下一步为 P1 首个实现/微基准（量化 GEMV/MoE、PCIe/host 读、运行时 PLE 临时转换、NexusDB 嵌入 smoke、SSM/KV 预算、预测器 sidecar 与异步 slot loader）。
- **gfx906 探针 + Qwen4 核心调度骨架插件（2026-12-27）**：`plugins/shallow-infra-backend-hip-gfx906/` 已编译 HIP helper 并在计算站 Clevis 验证 `info`/`smoke`；`plugins/shallow-infra-qwen4-core/` 已实现参数分类与专家槽状态机（5,520 GPU 槽、10,240 host-pinned 专家、当前/下一轮预测重合与最小置换保护）、页式 KV + 30 层 GDN state + MTP tentative reserve/commit/rollback、41 层 HIP 计划生成（dry-run，未提交真实内核）；18 个单元测试通过，计算站 Clevis 端到端验证 `info`/`step`/`kv_tentative`/`hip_info` 通过（`hip_info` 实报 AMD Radeon Pro VII / gfx906 / warp64 / 60 CU）。详见 `docs/QWEN4_HIP_BACKEND_ANALYSIS.md`。**限制**：尚无真实权重/KV HBM 分配、前缀树/NexusDB 逻辑页、专家预测 sidecar 通信，pinned staging 受 8 MiB memlock 约束待解。
- **gfx906 P1 真实内核包（2026-12-27 追加）**：`cpp/gfx906_kernels.cpp` 已实现 RMSNorm、SwiGLU、GGUF Q8_0/Q4_K/Q5_K/Q6_K GEMV、grouped Q8_0 专家 GEMV、Qwen4 GDN 单 token delta-rule；`build_hip_gfx906.sh` 同时编译 `gfx906_hip.cpp`、`gfx906_kernels.cpp` 与 `gfx906_executor.cpp`；Rust 插件增加 `microbench` RPC 并重新生成绑定。MI50 上 2048×2048 微基准 8/8 通过（`passed=true`，归档 `docs/reports/GFX906_P1_KERNEL_MICROBENCH_20261227.json`）：Q4_K 19.26 µs/123 GB/s、Q5_K 21.49 µs/135 GB/s、Q6_K 27.13 µs/127 GB/s、Q8_0 49.58 µs/90 GB/s、grouped Q8_0 132.18 µs/270 GB/s、GDN 9.97 µs/425 GB/s；Clevis host 端到端 `info`/`smoke`/`microbench` 均通过，测试后 host 已停、无 KFD 进程、显存回到 482,975,744 B 基线。**限制**：仍只有单 kernel C ABI，qwen4-core 的 HIP 计划尚未真正提交 GPU；QKV/RoPE、conv1d、hyper-connection、PLE、indexer/sparse attention、router/MoE combine、MTP 等内核及原生执行器待实现。

- **Clevis 纯 C++ 原生插件（2026-12-27 追加）**：`shallow-infra-backend-hip-gfx906` 外层 Rust 壳已去掉，`cpp/clevis_plugin_entry.cpp` 直接实现 Clevis ABI v6（descriptor/entry、bincode RPC 编解码、懒加载 HIP helper），复用 `clevis sdk generate --lang cpp` 生成头（interface hash `0x096c42d1a443d585`）；`g++ -O2 -std=c++17` 生成 53 KiB 插件，无 ROCm 动态依赖。计算站 Clevis host 实测四 RPC `info`/`smoke`/`microbench`/`executor_selftest` 全部 `ok=true`（microbench 与 executor_selftest `passed=true`）；无 ROCm 环境下 host 仍可加载插件为 `accepting`；测试后无 KFD/host 进程，显存回 482,975,744 B。原 Rust 壳归档到 `legacy/rust-shell/`；报告 `docs/reports/CLEVIS_CPP_NATIVE_PLUGIN_20261227.md`。限制：C++ ABI 入口尚未收敛为 Clevis 通用生成模板；qwen4-core 调度插件仍为 Rust。
- **gfx906 原生执行器 ABI v1 + 双线异步专家上传 + Nexus 全量映射（2026-12-27 追加）**：`cpp/gfx906_executor.cpp` 实现非阻塞 compute/copy 双 stream、事件池、slot-map 与 assignments 按 generation 双缓冲、异步槽/映射/assignments/x 上传、stream-aware grouped Q8_0 提交；`executor_selftest` 在 MI50 上以只读全文件 mmap（`hipHostRegister(read_only)`，4,456,448 B）直接异步上传两代专家槽，phase1/phase2 max_abs_error 3.54e-6/3.62e-6，预取 2.23 MB 耗时 0.280 ms（7.96 GB/s）与 generation 0 计算 6.363 ms 真实重叠（compute_start 到 prefetch_done 0.129 ms），`passed=true`；归档 `docs/reports/GFX906_EXECUTOR_SELFTEST_20261227.json`。`qwen4-core` 参数管理器新增在途 prefetch 队列（`Loading` 仅在 `upload_complete(event_id)` 后转 `Ready`）、跨步在途 demand 事件依赖、`nexus_map_attach/detach` 只读全文件 mmap 模式与 `upload_complete` RPC；单元测试 23 passed；计算站 Clevis 验证 backend `executor_selftest` 与 qwen4-core attach/双线预取/跨步 demand wait/detach 全通过，host 已停、GPU 回到 482,975,744 B 基线。**限制**：qwen4-core 41 层计划仍为 dry-run，尚未自动翻译为执行器调用；剩余 Qwen4 逐层内核、KV/GDN HBM 分配、GGUF/Nexus extent 偏移解析与 CPU 预测 sidecar 待后续。


- **Qwen4 自研引擎（2026-12-27 追加）**：`engine/` C++17 引擎已跑通真实 Qwen4-35B-A3B（qwen4exp，UD-Q4_K_XL）前向与 greedy 生成，全部自有 GGUF/量化/tokenizer/层实现，不链接 ggml/llama.cpp；修复 Q5_K `qh`/`qs` 布局写反导致的 MoE routed 错误后，16 token greedy 输出与 llama.cpp CPU 参考逐字一致（`" Paris. The capital of France is not London. Therefore, the capital of France"`），logits cosine 0.9953（argmax 一致）。新增 `--gpu`：通过 gfx906 helper GEMV 热路径上传 413 个非专家量化 tensor（2,172 MiB），CPU 430→约230 ms/token；`SI_GPU_EXPERT_LAYERS=N|all` 实测装入 27 层 routed experts（总计约15.3 GB），约170–200 ms/token，GPU/CPU logits cosine≈1、maxdiff≤2e-5，输出逐 token 一致；启动约5.7 s，退出后无 KFD 残留（显存读数按同机同时刻基线核对）。限制：QSA 长上下文稀疏 indexer（pos≥2048 抛错）未实现、MTP/多 token 未接、GPU 每 GEMV 同步传输、专家静态前 N 层非动态缓存、尚未接 Clevis/qwen4-core。详见 `docs/reports/QWEN4_SELF_ENGINE_20261227.md`。

#### 4.5.1 2026-12-27 晚：A1 QSA 接线修复 / A3 预测驱动动态专家槽 / B+A4 纯 C++ qwen4-core 与 HostApi v11 E2E（A2 未完成）

代码提交（本地 main，**尚未 push**，文档提交随本次推送）：`8d63264`（feat(engine): QSA block-sparse indexer and prediction-driven expert slot cache）、`68702a0`（feat(plugins): pure-C++ qwen4-core Clevis plugin + v11 descriptor; fix QSA indexer binding）。

- **A1 QSA 长上下文稀疏 indexer（已接线，超长整模型未对拍）**：根因是 GGUF 真实张量名为点号分段 `blk.N.indexer.{q_proj,k_proj,q_norm,k_norm}.weight`（q/k proj 为 BF16 type=30），旧绑定写成下划线导致 `idx_q/idx_k=null`、恒走 dense。改为点号名后真实 indexer 激活：16 token GPU 实测 `qsa.queries=200 / pools_scored=450 / cells_selected=2100 / avg=10.5`，与解析求和（20 位置×10 层；Σ⌊n/4⌋=45、Σn=210，×10）严格吻合，生成 id 与 CPU 基线逐 token 一致。`pos>=2048 抛错` 已删除；`engine/tests/test_qsa_indexer.cpp` 暴力 oracle + 2048/2049–2051/2052/4096 边界全过（n=2052 首次 513 池选 512 丢块，尾块 cell 恒保留）。**当时未做 >2048 整模型 prefill 数值对拍（深夜已用 2246 token CPU oracle 部分闭合到 2246，见 §4.5.2 与 `QSA_LONG_CONTEXT_CROSSCHECK_20261227.md`；4096+ 与 GPU 超长仍未跑）**；详见 `docs/reports/QSA_INDEXER_20261227.md`。
- **A3 预测驱动动态专家槽位缓存（已实现并多模式对拍）**：**严格区分“预测策略”与“缓存/槽位管理”**。预测策略只产出下一轮候选集合——主路径为 CPU 异步 sidecar one-token-ahead（引擎 API `set_expert_prediction` + 模拟注入 `SI_EXPERT_PREDICT_FILE`，RPC 可设），内置 `RecencyPredictor`（MRU+当前持久化，`SI_EXPERT_PREFETCH_K` 默认 16）仅作无 sidecar 兜底，`SI_EXPERT_PREDICTOR=none` 关闭。槽位管理由 `engine/expert_slot_manager.hpp`（11 单测）负责：固定 GPU 槽预算（默认 `SI_GPU_EXPERT_CACHE_MB=8192`→112 槽/层×40=4480）、`Free/Loading/Ready/InUse` 状态机、current∪next 保护、最小置换、copy-stream/event 异步完成；**LRU 仅在预测 miss/无预测时作同优先级 eviction tie-break，不是主策略，也无独立通用 LRU 组件**。旧 `SI_GPU_EXPERT_LAYERS` 静态前 N 层已废弃（打印 deprecation 并忽略）。实测：① 外部预测文件（每层预测 0..15）`predictor=external_file`、`prefetch_loads=613/prefetch_hits=12187/hit_rate=0.9521`、`completed_uploads=613`、`gpu_bytes=7,473,889,280 B`、16 token 与 CPU 逐 token 一致；② 默认大池 32 token：resident 2829、`gpu_bytes=8,196,169,728 B`、`demand_hit_rate=0.7544`、`evictions=0`、内置 recency 候选恰为驻留工作集故 `prefetch_loads=0`（不据此宣称预取加速），稳态 last-8 约 169–208 ms/token vs CPU 约 548–617（约 3.1×，短 prompt 含上传，非通用基准）；③ 24 槽/层小预算：960 槽、`evictions=140`、`working_set_guard=true`、32 token 仍逐 token 一致；④ 同步模式对照一致。详见 `docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md`。
- **B 插件统一纯 C++ + A4 Clevis RPC（已完成并 E2E）**：`shallow-infra-qwen4-core` Rust `cdylib` 迁移为 `plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp`（静态内嵌 engine，11 RPC 不变，interface hash `0xc9e42ece4010bdd0`），Rust 工程 `git mv` 归档至 `legacy/rust/`（不再构建、无活动 Cargo 工程）；新增共享 `plugins/common/cpp/clevis_cpp_abi.hpp`（ABI v6、`kApiMin=kApiMax=11`、bincode v1、`CLEVIS_CPP_PLUGIN_ENTRY` 宏），backend 同步改 `11..=11` 并删除 legacy `1..=9/10/32` 协商写法（ABI 版本仍为 6，与 API 区间是两个概念）。v11 host（`/home/wpp/nexus/clevis/target/release/clevis-host`，04:48 构建，口径 9..=11；**该临时口径与手写 `clevis_cpp_abi.hpp` 已在深夜被 `1b652201` 严格 11-only host + 官方模板取代，见 §4.5.2**）下，**临时根 `/tmp/clevis-v11-rt` 与 RT 正式部署目录 `/home/wpp/shallow-infra-runtime/clevis` 均 E2E 通过**：4 插件 `accepting`；backend `smoke verify_ok=true max_abs_error=0`；qwen4-core `step` generate 16 token ids 与 CPU 基线前 16 个完全相同（`seq_len=20`，约 279.4 ms/生成 token，含 prefill+首次上传，非稳态）；重复生成幂等（生成前 reset）；`kv_tentative` 合法 JSON；`nexus_map_attach` 明确 `ok:false/NOT_SUPPORTED`（不伪造 mmap）；`reset` 后 seq_len=0。RT 已原地升级为一致 v11 组合（旧 bin/sys/qwen4-core 备份 `/tmp/rt-backup`，仓库外）。完整 transcript：`docs/reports/assets/clevis_v11_e2e_20261227.txt`；报告 `docs/reports/CPP_PLUGIN_V11_QWEN4_CORE_20261227.md`。
- **A2 MTP（已实现并验证，2026-12-27 晚追加）**：`engine/qwen4.cpp` 新增 `bind_mtp()`（绑定 `blk.40` 全套 + 6 个 `nextn.*`）、`mtp_run()`（enorm/8192 宽 hnorm/每流 eh_proj/blk.40 QSA+MoE/nextn HC head/共享 output）、`qsa_forward(L,QsaState&,position,il)` 参数化以支持 MTP 私有 `mtp_qsa`、`trunk_res_hist`（层后 8192 宽残差，即 h_nextn）、`TargetSnapshot` 快照/恢复（GDN/QSA/PLE/history/logits/pos/res_hist；专家槽缓存不快照）、`mtp_seed_to()` 前缀播种/截断，以及 `generate_greedy_mtp()` 事务式 over-feed 校验 + 接受前缀提交/回滚；CLI 新增 `--mtp D`、`--mtp-stats-out`。实测（CPU threads10，prompt 5 token）：D=3 16 token 接受 10/24=0.417、32 token 19/42=0.452，D=4 16 token 11/28=0.393；16/32 token id 与文本和无 MTP greedy 逐 token 一致（32 token 同历史 `/tmp/cpu32.log`），`--gpu`（专家槽关）D=3 8 token 一致；32 token target 调用 61 vs 基线 36、墙钟 34.38s vs 15.72s（约 2.19× 慢），MTP 调用 56、seed 4；QSA `queries=380=38 净位置×10` 旁证回滚恢复。**诚实限制**：仅 greedy/单序列/短上下文（≤38 净位置）；无批量候选 GEMM、30 层递归 GDN 顺序地板、blk.40 仍 CPU，故本轮不加速；未做 llama.cpp MTP 逐层 logits 对拍；MTP 未接 Clevis RPC（插件已用新 qwen4.cpp 重编通过）；GPU+专家槽+MTP 组合未 E2E；快照为深拷贝非 COW/分页；尾轮整块 overshoot 后截断。详见 `docs/reports/MTP_IMPLEMENTATION_20261227.md`、证据 `docs/reports/assets/mtp_20261227/`；设计存档 `MTP_LANDING_PLAN_20261227.md` 已加 superseding 指针。
- **清理**：全部 GPU/host 测试后 `pgrep -x clevis-host` 为空、无引擎进程、`ss -ltnp | grep :8080` 无监听（llama-server 全程未启动）、`rocm-smi --showpids` 无 KFD、VRAM 回空闲基线 **97,353,728 B**（同机同时刻实测；驱动读数有波动）。

#### 4.5.2 2026-12-27 深夜：QSA >2048 长上下文对拍闭合 + Clevis 官方 C++ 模板/严格 v11 对齐（分支 `feat/qwen4-next`，提交 `2b58a6b`）

- **QSA 2246-token 长上下文真实性对拍（已完成，证据归档）**：固定 2246 id 前缀（`/tmp/qsa_cross/ids.csv`，seed 20261227 的 185 句英文），引擎 CPU 路径 `SI_QSA_DUMP_POS=2047,2051,2052,2055,2100,2200` 跑完（墙钟 22:12.09、User 12727.38s、Max RSS 18,242,680 KiB、`ENG_RC=0`，`queries=22460`）；oracle 为只读 llama.cpp 纯 CPU（`mp.n_gpu_layers=0`，日志 `offloaded 0/42 layers to GPU`、`flash_attn=disabled`、`n_ctx=4096`、`prefix n=2246`，`--fa 0 --kv f32 --threads 10`）。比较器 `/usr/bin/python3 cmp_long.py`（注意默认 `python3` 是无 numpy shim，必须用 `/usr/bin/python3`，numpy 2.3.5）对 6 位置×10 层=60 对比较。聚合：q 余弦 min/med 0.973422/0.998409、pool 展平 0.988445/0.996260、score 0.993993/0.999574、**cell Jaccard 0.961704/0.996103（mean 0.995031）**、logits 余弦 0.995019/0.997873；6 位置 logits argmax 全一致。分位置要点：p2047（n2048/512 池，密集全选）**10 层 cell J 全 1.0000（2048/2048 完全一致）**；p2051（n2052/513 池，首次真实丢 1 完整块）5/10 层各互换 1 个 4-cell 块（最差 J=.9961，score cos .999980）；p2052/p2055 类似（尾块保留/整除）；p2100 9/10 层有差异、最多 5 块（最差 .980667）；p2200 10/10 层、最多 10 块（最差 L35 .961704，inter2009/2049），但 score cos 仍 .998482、logits cos .995019、argmax 364 一致。**全量计数解析闭合**：`cells_selected` 实测 **25,039,770** = 10 层 × 2,503,977（基础 `Σ min(n,2048)=2,503,680` + 尾块 `n%4` 累计 297），diff=0；`pools_scored=6,300,030` 同样等于 10×`Σ ceil(n/4)`。结论口径：>2048 边界机制（top-512 池硬截止 + 尾块恒保留 + 整块 4-cell 粒度）正确；残余差异是截止线近 tie pool 的 f32 归约顺序漂移导致的整块互换，经隐藏状态/缓存级联放大使 Jaccard 随长度缓降，**不是布局/偏移/尾块结构性 bug**。诚实局限：仅 CPU f32 顺序 oracle、同 Q4_K_XL 权重（比较实现一致性而非 BF16 真值/质量）、只 dump 6 点、未覆盖 4096+ 与 GPU 超长、未多 seed/多线程复跑、未逐层对拍 attention/GDN/MoE/采样文本；22 分钟为正确性耗时非性能基准。报告 `docs/reports/QSA_LONG_CONTEXT_CROSSCHECK_20261227.md`，证据 `docs/reports/assets/qsa_long_20261227/`（比较器/JSON/汇总/stats/oracle 日志；约 50 MB `.bin` dump 留 `/tmp/qsa_cross/` 不入库）。
- **Clevis 官方 C++ 模板对齐 + 严格 v11-only 重建 E2E（提交 `2b58a6b`，已 ff push）**：① `git rm plugins/common/cpp/clevis_cpp_abi.hpp`，逐字节 vendor 官方 `clevis_plugin.hpp`（sha256 `d38abcc9746fe50de66ccabbd05c3643e2ae3360db0b5e54ab4d03a420e39e43`，与 `/home/wpp/nexus/clevis/crates/foundation/clevis-codegen/templates/clevis_plugin.hpp` 一致，38458 B），新增 `plugins/common/cpp/README.md`（来源/升级 sha256/线格式）；两入口迁到 `clevis::plugin::Plugin` + 6 参 `CLEVIS_PLUGIN_ENTRY`（qwen4 加 `rpc_fail` 助手、6 处 throw 替换、`CAP_SYNC`；backend 整体重写、删除重复 descriptor/Reader/Writer/encode/abi 导出净 −445 行，保留 NativeApi 懒加载 HIP helper 与全部业务）。`-Wall -Wextra -Werror -fsyntax-only` 过；`CLEVIS_CLI=/nonexistent` 强制用签入 generated 头全量构建两 `.so`（backend 57K、qwen4 536K），`nm -D` 仅导出两个入口符号；离线 `/tmp/desc_check` 实测两 `.so` `desc_size=104 abi=6 api=[11,11] schema=1 caps=0x1`，id/hash 正确（backend `0x096c42d1a443d585`、qwen4 `0xc9e42ece4010bdd0`），7 个 PluginApi 指针非空。② Clevis 从 main **`1b652201f89404b988d9a91892deb0fe977bf693`** 重建：默认 stable 工具链目录为空，必须 `export PATH=/home/wpp/.rustup/toolchains/1.101.0-x86_64-unknown-linux-gnu/bin:$PATH RUSTUP_TOOLCHAIN=1.101.0-x86_64-unknown-linux-gnu` 后 `cargo build --release -p clevis-cli -p clevis-host -p clevis-cli-control -p clevis-system-nexusdb -p clevis-bridge-plugin`（3m09s）；部署到仓库外 `/home/wpp/shallow-infra-runtime/clevis`（旧 bin 备份 `/tmp/clevis_bin_bak_162146`；注意 nexusdb 产物名是 `libclevis_system_nexusdb.so`；新增第 5 个 sys 插件 `plugin-bridge`；5 个 `.so` 与产物 `cmp` 一致）。③ 严格 11-only 协商：`clevis-abi/src/lib.rs:330` 仅接受 `api_min==11 && api_max>=11`；`cargo test -p clevis-core` 目标用例 1 passed、`-p clevis-plugin-sdk` 6 passed（含 v11-only host 拒绝旧区间与描述符宏用例）。④ 新 host（pid 306137，socket `control.sock`）`plugin status` **5 插件全 accepting、schema 1**（nexusdb 6 services、plugin-bridge 1、cli-control 5、backend 1、qwen4-core 1）；grant 两 shallow 服务 `effective:true`；qwen4 `info`/`hip_info`（Radeon Pro VII/gfx906/60CU/HBM 17,163,091,968 B/HIP 60342134）与 backend `info`（`hbm_free 17,142,120,448`、`gfx906_target=true`）成功；错误路径 `no_such_method` 经 `RpcResponse.error=Some`（**Option 单字节 u8 标签**）被新 host 正确解码为 `CONTROL_ERROR: NOT_FOUND` rc=1，未授权服务在鉴权层先返回 `PERMISSION_DENIED`（证明 `Option<T>` u8 与枚举/Result u32 两条线格式未混）；backend `smoke verify_ok=true max_abs_error=0`（1,048,576 elements，kernel 0.621759ms/约20.238 GB/s，测试时非稳态不作性能结论）；qwen4 `step` 16 token（`gpu:true,threads:10`）ids/文本与 CPU greedy 逐 token 一致（`seq_len=20`，首次 4295.59ms/268.475ms per token，重复幂等 warm 2904.23ms/181.514ms），QSA `200/450/2100/10.5`，GPU 专家槽默认开（recency 兜底，112 槽/层×40=4480、resident 1961、`gpu_bytes_used=6,376,579,072`、evictions=0、首轮 demand_hit 0.6936/累计 0.8468、prefetch_loads=0 不宣称预取加速）。⑤ 清理：停 host 后 `pgrep -x clevis-host` 空、socket 删除、无残留引擎/llama、8080 closed、`rocm-smi --showpids` 无 KFD、GPU use 0%、**VRAM Used 97,353,728 B 与空闲基线逐字节一致**。报告 `docs/reports/CLEVIS_CPP_TEMPLATE_V11_ALIGN_20261227.md`，证据 `docs/reports/assets/clevis_v11_template_20261227/`。
- **深夜仍未做/遗留**：预测器驱动槽位缓存的 one-token-ahead **流式 sidecar 增量**（JSONL/管道后台读线程 + 每步消费最新预测 + mock 对拍）未做，现有 file/external/recency 注入与 `ExpertSlotManager` 状态机已在；MTP 未接 Clevis RPC、GPU+专家槽+MTP 组合未 E2E（见 MTP 报告）；QSA 未跑 4096+/GPU 超长与多 seed；plugin-bridge 跨进程完整用例与 Windows 兼容归 Clevis 侧。

### 4.6 待确认问题

- 架构 §8.1 尚未确认项：**Q1** 可选 dense 回归、**Q2** 工具链长期保持、**Q5** 内嵌 system-trust 细节、**Q7** 参考后端、**Q8** MTP3 阶段门槛、**Q9** Clevis 集成节奏、**Q10** 本地监控栈；未回答前推荐默认只是建议，不写成硬约束。
- NexusDB P1 报告 §9 的 5 个待讨论点：`page_space` 模块归属、`ple-import` 默认 feature、Strict savepoint tentative、P2 优先级、真实 Qwen4 10.7GiB PLE pack 排期。
- 专家预测/模糊架构：[I8] 已完成 llama.cpp 模拟 miss 的真实 PPL/KL（rawsub 优先），但**真实缓存轨迹（LRU/预测器/MTP3 并集）下的质量、rawsub 真实驻留约束、引擎端 PPL/生成质量、预测器 CPU 延迟与 router probs 异步回传、slot IN_USE/并发/双缓冲、MTP3 分支预取、残余 demand_miss 等待（no-blocking 未实测）**均待 P1/P2/P3 实测。
- 400K KV 分层（§5.9）：indexer key cache 精确字节/图语义、HBM 预算与 GPU expert cache 档位取舍、INT8/FP8 召回/PPL、host↔HBM 带宽/预取命中率均未验证；是否进入 P2 离线评估/P3 可选实现待用户确认（默认关）；bunny 副本是否同步 v0.6 待定。
- 后续可能需要用户决定是否调高 MI50 `ulimit -l`（当前 8 MiB）以支持更大 pinned 内存（不阻塞当前设计）。

## 5. 产物索引

### 5.1 本目录已复制报告

| 路径 | 来源 |
|---|---|
| `docs/ARCHITECTURE.md` | v0.5 原文复制自 `/home/wpp/.minimax/bunny/artifacts/inference-framework/ARCHITECTURE.md`（2026-12-26 复制），随后在 `shallow-infra` 本地修订为 **v0.6**（[I8] + §5.9；bunny 副本仍 v0.5、未同步） |
| `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md` | MI50 环境 `/home/wpp/moe-exp/RESULTS.md` 的存档副本（2026-12-26，[I8]；专家兜底实测） |
| `docs/reports/MI50_P0_BASELINE.md` | `/home/wpp/.minimax/bunny/artifacts/inference-framework/MI50_P0_BASELINE.md` |
| `docs/reports/MI50_ENV_AUDIT.md` | `/home/wpp/.minimax/bunny/artifacts/inference-framework/MI50_ENV_AUDIT.md` |
| `docs/reports/NEXUSDB_P1_API_REPORT.md` | `/home/wpp/.minimax/bunny/artifacts/inference-framework/NEXUSDB_P1_API_REPORT.md` |
| `docs/reports/PLUGIN_GROUP_SPIKE_REPORT.md` | `/home/wpp/.minimax/bunny/artifacts/inference-framework/plugin-group-spike/REPORT.md` |
| `docs/QWEN4_HIP_BACKEND_ANALYSIS.md` | Qwen4 HIP 功能/优化分析与 `shallow-infra-qwen4-core` 调度骨架说明及计算站实测摘要（含 §5 gfx906 P1 内核包与微基准） |
| `docs/reports/GFX906_P1_KERNEL_MICROBENCH_20261227.json` | gfx906 P1 真实内核包微基准原始 JSON（8/8 通过，2048×2048，50 iters） |
| `docs/reports/GFX906_EXECUTOR_SELFTEST_20261227.json` | gfx906 原生执行器 ABI v1 双线异步上传/双缓冲 slot-map/Nexus 只读全映射自测 JSON（MI50 实测通过） |
| `docs/reports/QSA_INDEXER_20261227.md` | 2026-12-27 晚：QSA indexer 张量名根因修复、真实权重激活计数、边界单测与 >2048 未对拍边界 |
| `docs/reports/DYNAMIC_EXPERT_CACHE_20261227.md` | 2026-12-27 晚：预测策略 vs 槽位/搬运层分离设计、外部 sidecar 文件注入与多模式 GPU 实测、LRU 仅兜底 |
| `docs/reports/CPP_PLUGIN_V11_QWEN4_CORE_20261227.md` | 2026-12-27 晚（历史阶段报告，口径已被深夜模板对齐报告取代）：qwen4-core 纯 C++ 迁移、两插件 11..=11/ABI v6、04:48 host RT 部署 E2E 与迁移边界 |
| `docs/reports/QSA_LONG_CONTEXT_CROSSCHECK_20261227.md` | 2026-12-27 深夜：2246 token QSA >2048 真实对拍闭合（6 位置×10 层、cells_selected 解析相等、整块互换与级联漂移解释、局限） |
| `docs/reports/CLEVIS_CPP_TEMPLATE_V11_ALIGN_20261227.md` | 2026-12-27 深夜：官方 C++ 模板逐字节 vendor（`2b58a6b`）、严格 11-only 协商单测、从 `1b652201` 重建 host/sys（含 plugin-bridge）、5 插件 E2E 与清理基线 |
| `docs/reports/assets/qsa_long_20261227/` | QSA 长上下文证据：`cmp_long.py`、`cmp_long_result.json`、`cmp_long_stdout.txt`、`eng_long_stats.json`、`oracle_ref_long.log`（不含约 50 MB .bin dump） |
| `docs/reports/assets/clevis_v11_template_20261227/` | 模板对齐证据：两 .so 描述符、v11-only 协商测试、5 插件 status JSON、info/错误/smoke 与 step16 幂等 transcript |
| `docs/reports/MTP_LANDING_PLAN_20261227.md` | 2026-12-27 晚：A2 MTP 落地设计存档（blk.40 张量图/快照回滚面/验收计划）；顶部已加 superseding 指针，实现以 MTP_IMPLEMENTATION 为准 |
| `docs/reports/MTP_IMPLEMENTATION_20261227.md` | 2026-12-27 晚：A2 MTP 已实现 + D=3/4 greedy 逐 token 等价实测、接受率/调用数/耗时、快照回滚面、不加速根因与未验证清单 |
| `docs/reports/assets/mtp_20261227/` | MTP 原始证据：d3_16/d3_32/d4_16/gpu_d3_8 的 JSON、base16/base32 JSON、stdout 与 `transcript.txt`（含清理确认） |
| `docs/reports/assets/clevis_v11_e2e_20261227.txt` | 2026-12-27 晚 v11 Clevis E2E + 外部预测注入 + QSA 计数 + 清理确认的原始 transcript 汇总 |

### 5.2 原始产物路径（`/home/wpp/.minimax/bunny/artifacts/inference-framework/`）

| 路径 | 内容 |
|---|---|
| `ARCHITECTURE.md` | 架构 v0.5 原文（454,188 B / 2,197 行；shallow-infra 的 `docs/ARCHITECTURE.md` 已本地修订为 v0.6，此处未同步） |
| `MI50_P0_BASELINE.md` | MI50 P0 基线报告 |
| `MI50_ENV_AUDIT.md` | MI50 环境只读审计报告 |
| `NEXUSDB_P1_API_REPORT.md` | NexusDB P1 API 实现报告 |
| `plugin-group-spike/REPORT.md` | 插件组/进程分裂/shm spike 报告（另有 `crates/`、`manifests/`、`scripts/`、`logs/`） |

### 5.3 相关仓库/工作区

- NexusDB：`/home/wpp/nexus/NexusDB`（main `2263b60`，worktree `feat/auto-20261225-462e21a1` @ `33cdd59`）
- Clevis：`/home/wpp/nexus/clevis`（**main `1b652201f89404b988d9a91892deb0fe977bf693` = origin/main，2026-12-27 深夜，严格 HostApi 11-only/ABI 6 + 官方 C++ 模板 + plugin-bridge 已合入**；本轮只读源码 + 构建，未修改该仓；旧 worktree `feat/multi-instance-p1` @ `05219f4` 为历史分支）
- 专家预测器工作区：`/home/wpp/.minimax/sessions/mvs_7c459dd51a8c471693168e35df3fe695/workspace/expert-predictor/`
- MI50 工具链前缀：`~/shallow-infra-p0`（远端）
- MI50 专家兜底实验目录：`/home/wpp/moe-exp/`（`RESULTS.md`、`moe_exp.patch`、`corpus/`、`logs/`、`results/`；原始结果，wpp 侧副本见 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`）；实验改动的 `/home/wpp/llama-src/src/llama-graph.cpp` 已带 `.orig` 备份与开关补丁（未修改生产权重目录）
