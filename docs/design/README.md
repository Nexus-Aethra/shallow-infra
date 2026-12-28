# Shallow Infra 阶段 3 架构设计文档索引

- 状态：**阶段 3 核心设计文档已收拢合入 main（2026-12-28）；并行搭建线已收口**
- 基线：`main@a485502`（shallow-infra memory/HBM 互换 PR #6；NexusDB vram-engine PR #78 @ `ea40744`；PR #1–#5 已合并）
- 统一上下文来源：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`（若本文档与共享基线冲突，以共享基线及用户最新澄清为准）
- 适用范围：阶段 3 “GPU 连续执行 + 预测驱动专家段置换 + 运行时状态软件虚拟分页”的架构设计与实现约束。阶段 2 已合入的代码是当前基线，不是目标形态。

## 1. 文档目录与并行所有权

| 文件 | 主题 | 负责人/工作线 | worktree / 分支 | 当前状态 |
|---|---|---|---|---|
| `README.md` | 目录、状态、决策记录、阅读顺序 | 架构文档协调线（`o_000qvVYtl73`） | `/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs` | 本文件（建设中） |
| `00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md` | 架构原则、目标模型、当前基线差距（file:line） | 架构文档协调线 | `/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs` | 建设中 |
| `01_MEMORY_TIERS_AND_VIRTUAL_PAGING.md` | 显存分层、物理页池/页表抽象（模型无关库）、VramPagePool | 并行 Organizer `o_000qyptXeLg` | 由该线自行创建独立 worktree | 由该线负责，本文档不重复 |
| `02_EXPERT_SEGMENT_SWAP_AND_PREDICTOR.md` | 非专家常驻、专家粗粒度 segment/slot 双缓冲、97% 预测器提前预取 | 子代理并行线 A（`s_000qbvj2luX`） | `/home/wpp/si-wt/expert-segment-design` · `gpu/design-expert-segment` | 已提交并 push（commit `99ef45794bbbebc43ca0f65a068d19e14f6e56cc`，446 行） |
| `03_CONTINUOUS_GPU_EXECUTION_AND_DEVICE_ROUTING.md` | GPU 连续执行、设备路由/段表/页表消费、逐层同步消除、MTP/错误统计 | 子代理并行线 B（`s_000qbvj2ACW`） | `/home/wpp/si-wt/continuous-exec-design` · `gpu/design-continuous-exec` | 已提交并 push（commit `91ac703781536a99d13339149df99e7c8eb89484`，438 行） |
| `04_SYNC_D2H_INVENTORY_AND_HARD_FENCES.md` | 逐点 D2H/H2D/host sync 清单、消除方案与硬边界 | 架构文档协调线 | `/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs` | 建设中 |
| `05_STATE_PAGING_KV_GDN_INDEXER.md` | GDN state、QSA KV、QSA indexer 分页、协同生命周期/驱逐/重建 | 并行 Organizer `o_000qyptXeLg` | 由该线自行创建独立 worktree | 由该线负责，本文档不重复 |
| `06_TEST_ACCEPTANCE_AND_BENCHMARK_GATES.md` | 验收硬指标、静态扫描、测试命令、质量/预测/显存/性能门 | 子代理并行线 C（`s_000qvVYVupk`） | `/home/wpp/si-wt/test-gates-design` · `gpu/design-test-gates` | 已提交并 push（commit `8ae23fbd5153f82f6794b2a2d9ad0250ccc9936f`，344 行；含 97.10% 口径校正） |
| `07_CLEVIS_DIRECT_ABI_AND_MEMORY_SERVICE.md` | Clevis 可信直连动态库/纯 C ABI/加载期校验/生命周期/HostServices + 显存独立共享库与 direct wrapper | 架构文档协调线 | `/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs` | 已提交并 push（随 `gpu/design-arch-docs`） |
| `10_BACKEND_DRIVER_AND_MODEL_SLOTS.md` | Backend driver contract、ModelMemoryService、ModelSlot 抽象与参数导入 | Main/实现线 | `/home/wpp/si-wt/backend-slot` · `feat/backend-driver-model-slots` | 实现并测试（2026-12-29） |
| `11_BACKEND_AUTOMATION_LAYER.md` | Backend 自动化层：声明式 tensor/op 组装、op registry、连续脚本 runToken | Main/实现线 | `/home/wpp/si-wt/backend-automation` · `feat/backend-automation` | 实现并测试（2026-12-29） |
| `08_ENGINE_MODEL_BACKEND_PLUGIN_LAYOUT.md` | 主 engine / 模型子插件 / 硬件子插件分解、所有权、bundle/v-kernel 逻辑分层与 primary group | 架构文档协调线 | `/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs` | 已提交并 push（随 `gpu/design-arch-docs`） |
| `DESIGN_LOG.md` | 设计决策留痕（D-001…）、口径变更、superseded 记录 | 架构文档协调线 | `/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs` | 随本批维护 |

> 并行约束：01/05 与 VramPagePool POC 归 `o_000qyptXeLg`；本线只负责 README/00/04/DESIGN_LOG 及旧文档 superseded 标注，不写入 01/05，避免双写冲突。02/03/06 各落独立文件、独立 worktree/分支，便于独立审核和 PR 拆分。

## 2. 阅读顺序

1. `00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`：先明确“目标是什么、当前差在哪、哪些旧口径作废”。
2. `01`（内存页池/页表）与 `05`（KV/GDN/indexer 状态分页）：运行时状态虚拟分页的底层契约。
3. `02`（专家 segment/预测预取）与 `03`（连续 GPU 执行/设备路由）：推理数据面两大主线。
4. `04`（同步/D2H 清单与硬边界）：任何实现 PR 必须逐项收敛的同步债务账本。
5. `06`（测试/验收门）：定义“什么时候算达标”的可重复测量方法。

## 3. 阶段 3 核心口径（摘要，详见 00 与共享基线）

- **GPU 连续执行**：一个 token 的 40 层主体在 GPU 显存内连续算完；激活、KV/GDN state、HC/PLE 残差、router top-k、slot/页表都设备常驻；层间不把中间量 D2H 回 host、不等 host 决策。
- **只用当前显存常驻专家**：GPU 只用当前活跃显存槽位/段表里的专家完成本层，不向 CPU 发 expert miss 请求、不等临时专家 H2D；CPU 不做 miss 补救。
- **CPU 只做预测与提前置换**：CPU 用预测模型（目标 97% 命中，现有预测矩阵实测口径见 02/06）预测下一组专家，通过 copy stream 在 GPU 当前计算时间窗内把下一组专家段异步搬到非活跃显存槽位，更新下一版段表；token 边界 event/fence 切换 generation。
- **显存分层**：非专家参数固定常驻不分页；专家参数按粗粒度 segment/slot 双缓冲置换（不做细粒度专家 VMM，不依赖硬件 VMM）；运行时状态（GDN state、QSA KV、QSA indexer 派生缓存）做软件虚拟分页，按 session/layer 逻辑页→物理页映射并由设备侧查询。
- **通信边界**：普通 decode 每 token 仅允许必要 token 边界同步（最终 logits/token 回传；可进一步 GPU 采样只回 token id）；每层 `downloadSync`/host decision 归零；错误/统计设备侧累积、token 边界读取。
- **插件形态（07/08）**：Clevis 增加可信直连动态库（加载期一次性校验签名/哈希/ABI/接口/符号后发放纯 C ABI 函数表，热路径绕过 HostApi/bincode/路由；仅同进程 NativeBackend，worker/Process/plugin-bridge 禁止）；插件演进为主 engine（唯一拥有 VramManager/页池/页表/段表/调度/事件流）+ 模型子插件（纯描述/可选 CPU ref，不分配显存）+ 硬件子插件（IMemoryBackend/kernel 函数表，不做全局显存策略），以 bundle/v-kernel + import/provide 逻辑分层，无正式父子插件；显存库独立共享库打包 + 可选 direct wrapper。
- **术语约束**：不再使用“模糊专家”描述该架构；不做 rank9+ 替补或 skip+renorm 作为关键路径，不做 demand-miss CPU 补救。

## 4. 已废止/降级口径（superseded）

| 旧口径/旧文档 | 旧内容摘要 | 处置 | 备注 |
|---|---|---|---|
| `docs/QWEN4_HIP_BACKEND_ANALYSIS.md` §2.5(6) | “预测只是 hint，miss 仍由 demand 路径兜底” | **superseded**，已在原节加标注 | 阶段 2 旧基线，仅历史参考；目标架构中 GPU 不发起 demand/miss 请求 |
| `docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md` | A2 异步 demand、per-layer `planLayer`/`slot_map` 过渡路径 | **superseded**，已在文首加标注 | 保留为阶段 2 实现记录；阶段 3 目标不是 demand 异步化 |
| 分支 `gpu/stage3-p0-demand` / worktree `/home/wpp/si-wt/stage3-p0-demand` | 旧 P0-1 “demand miss 改异步”方向 | **停止并忽略** | 保持干净停在 `a1625bc`，无改动/无 push/无 PR |
| 旧设计稿 `STAGE3_TRUE_ASYNC_GPU_FUSION_DESIGN_20261228.md` | 旧“真异步 demand / 21M predictor”设计 | 仅作历史参考，不覆盖新目标 | 新目标以共享基线及 `docs/design/` 为准 |

## 5. 变更与评审流程

1. 所有设计/实现均在独立 worktree + 独立分支进行，不直接改主工作区 `main`；普通 push，禁止 force。
2. 每个实现 PR 必须引用对应设计文档章节、测试证据、同步计数 before/after 与失败模式检查；文档变更与代码变更可拆 PR，但不得互相矛盾。
3. GPU 测试严格 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行；不启动 llama-server（默认关闭并核验 :8080 free）；不读/改 `docs/SSH.md`。
4. 单文件软目标 600–800 行、硬上限 900 行；动态 ModelConfig，不写死 Qwen4 几何/路径。
5. 独立审核（开发与审核分离），由 Main 决定合并；任何指标以下降/放宽阈值换取通过均视为回退，必须记录于 `DESIGN_LOG.md` 并重新决策。

## 6. 决策记录入口

所有架构决策、口径变化、旧文档替代关系与开放问题状态统一记录在 `DESIGN_LOG.md`。当前关键决策编号：
- `D-001` 阶段 3 采用“GPU 连续执行 + 当前常驻专家 + CPU 预测异步段置换 + 状态软件页表”
- `D-002` 专家置换粒度为 segment/slot，不做细粒度专家虚拟页，不依赖硬件 VMM
- `D-003` 非专家参数固定常驻，不参与分页置换
- `D-004` CPU 不做 per-layer 决策、不处理 miss、不参与 Key 路径
- `D-005` 运行时状态分页必须双缓冲 generation + 设备侧页表查询
- `D-006` 旧 `demand` 兜底与 `W4_EXPERT_DEVICEPLAN_CONTRACT` 降级为 superseded
- `D-007` 验收双口径：legacy 回归保留 + 新 default 零层内同步硬门（见 06）