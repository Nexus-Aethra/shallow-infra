# Shallow Infra 插件拆分与插件清单设计

- **文档版本**：v0.1-draft（2026-12-26）
- **依据**：`docs/ARCHITECTURE.md` v0.6、`docs/STATE.md`、插件组 spike 结论，以及近期关于“自研运行时、NexusDB 页存储、KV page + 前缀树、模糊专家/专家预取”的讨论
- **定位**：跟进设计文档，给出 **插件列表、拆分边界、组/进程映射、接口与阶段落地顺序**；不修改 v0.6 已冻结决策，若与后续架构 v0.7 拍板冲突，以新拍板为准

---

## 0. 结论摘要

1. **不要按“每个模块一个插件”拆。** Shallow Infra 的原生插件只保留两个真正需要替换/隔离的稳定边界：**后端插件（backend）** 和 **模型插件（model）**；其余核心逻辑留在 `shallow-infra-engine` 同进程核心中。
2. **热路径只有一个进程组：`engine` 主组。** 调度器、KV/SSM 页管理、前缀树、嵌入式 NexusDB/PLE、专家维护服务、专家预测调度服务、专家缓存/槽位、采样、HTTP/SSE 都在 `engine` 主组；backend/model 也必须与核心同在 `engine` 组，走同进程 C ABI 直调。
3. **KV/前缀树/NexusDB/专家服务不做插件。** 它们是 core crate 或 core 内部服务/线程，避免每 token/每页/每专家跨插件或跨进程调用，也避免把逻辑所有权拆成两份。
4. **Clevis 侧只保留薄控制/UI 插件 + kernel-public 内嵌宿主安装件。** 它们不加入原生插件组、不拿权重/KV 指针、不代理 token 流。
5. **近期方向对齐**：不使用 llama.cpp 作为运行时；Nexus 作为统一存储/页服务（`shallow-infra-store` 适配层静态编入核心）；后端插件从一开始就是 **gfx906 专用 HIP 强化适配版 `shallow-infra-backend-hip-gfx906`**，不再使用泛化的 `backend-amd` 命名；首版实现即按 gfx906 的 wave64/LDS/packed math/HBM 特性组织内核与布局，性能目标从第一遍纳入验收，不做“先通用后改造”。当前先以一个 Clevis 可加载的 gfx906 HIP 适配插件验证构建/加载/运行闭环，再在同一 ABI 内填充推理内核。模糊专家/专家预取由 core 内的专家维护服务 + 专家预测调度服务承载，不拆成独立进程插件。

---

## 1. 拆分原则

1. **热边界窄、冷边界宽**：加载期可以多几次模型/后端 ABI 调用；运行期每 scheduler step 只经过 backend 的 `compile_plan/execute_step` 一次，不按层、不按算子、不按 token 回调。
2. **可替换者才做插件**：硬件后端和模型架构插件需要独立演进；KV 页管理、前缀树、NexusDB 适配、专家预取器属于引擎系统能力，做成插件只会增加 ABI/生命周期负担。
3. **指针级接口强制同组**：`direct` 接口只能存在于同一 `engine` 组内；跨组只用声明的 shm ring/tensor，RPC 仅用于冷控制/监控。
4. **单一所有者**：嵌入式 NexusDB、KV/SSM 逻辑页表、prefix 索引、PLE 映射、GPU expert cache/槽位、预测器状态均由 `shallow-infra-engine` 持有；aux 组、Clevis 插件不得访问。
5. **默认不拆进程**：首版 GPU 热路径全部在 primary 组；只有部署配置显式声明的 `aux` 组才允许拆到 `shallow-infra-worker`。
6. **与 Clevis 插件解耦**：Shallow Infra 原生插件不是 Clevis 插件；不要把 backend/model 放进 Clevis 插件组或 `plugin-bridge` worker 中逐层调用。

---

## 2. 对象模型与进程拓扑

### 2.1 三层对象

| 层 | 对象 | 是否插件 | 运行位置 |
|---|---|---|---|
| Clevis 控制/集成层 | `shallow-infra-control`、可选 `shallow-infra-ui` | Clevis v-kernel 插件 | `clevis-host` |
| Clevis 内嵌宿主层 | `shallow-infra-embedded` | kernel-public 安装件（cdylib，不是普通插件） | `clevis-host` 内，永不 `dlclose` |
| 原生推理层 | `shallow-infra-backend-hip-gfx906`、`shallow-infra-model-qwen4-moe` 等 | Shallow Infra 原生插件 | `engine` 主组（primary 进程） |
| 原生核心层 | `shallow-infra-engine` 及 `core/scheduler/kv/store/...` | **不是插件** | `engine` 主组（primary 进程） |

### 2.2 首版拓扑（standalone / embedded 共用一套核心）

```text
Clevis host（控制面，不代理 token 流）
├─ v-kernel: shallow-infra-control        （P3 接真实 Clevis；P1 定义接口）
├─ v-kernel: shallow-infra-ui             （可选）
└─ 可选 kernel-public: shallow-infra-embedded
         │  同一 EngineRuntime（embedded 时在此宿主内；standalone 时为独立进程）
         ▼
┌──────────────────────── engine 主组（primary，同进程 direct C ABI）────────────────────────┐
│ shallow-infra-engine（Rust 核心）                                                         │
│  ├─ Scheduler / continuous batching / MTP 调度                                           │
│  ├─ KV/SSM Manager + Prefix Tree + COW/lease（逻辑页与索引）                              │
│  ├─ shallow-infra-store（NexusDB 嵌入式 PageSpace / ExpertStore / PLE 运行期临时映射适配）│
│  ├─ Qwen4 MoE 专家维护服务 + 专家预测调度服务（核心服务/线程）                           │
│  ├─ Expert Cache / Slot Map / 异步 Load path（核心模块 + backend 拷贝/内存 API）           │
│  ├─ Tokenizer / Chat Template / Sampler / HTTP+SSE / Metrics                              │
│  ├─ 原生插件加载器：Backend ABI v1、Model ABI v1                                          │
│  ├─ [direct] shallow-infra-backend-hip-gfx906      （gfx906 首版真实后端）                       │
│  ├─ [direct] shallow-infra-model-qwen4-moe  （Qwen4 图/权重映射/PLE/MTP/预测器声明）       │
│  └─ [direct] shallow-infra-backend-ref/mock （CI/对拍/故障注入，按构建启用）              │
└────────────────────────────────────────────────────────────────────────────────────────────┘
可选 aux 组（默认不启用）：shallow-infra-worker 进程，经声明 shm ring/tensor 或冷 RPC
```

关键点：**Clevis 的 `plugin-bridge`/worker 不是 Shallow Infra `engine` 主组的拆分方式。** 如果未来使用 Clevis `plugin-bridge`，只能承载外部控制/aux 服务，不能把 backend/model/KV/predictor 分散到多个 worker。

---

## 3. 插件清单

### 3.1 P1 必需/基线原生插件

| plugin_id | kind | group / process | ABI / 接口 | 热路径 | 阶段 | 职责与边界 |
|---|---|---|---|---|---|---|
| `shallow-infra-backend-hip-gfx906` | backend | `engine` / primary | Backend ABI v1；`backend` direct；当前 Clevis 适配插件提供 `info/smoke` 预检接口 | 是（每 step 一次 `execute_step`） | P1 必需 | **gfx906 专用 HIP 强化适配后端**（不是通用 AMD 后端）：编译目标固定 `--offload-arch=gfx906`，从第一版起围绕 wave64、LDS、packed math、HBM 访问和 MoE 专家块布局组织内核；负责设备/HBM/stream/event、KV/state 布局、plan 编译执行、量化权重 kernel、MoE slot map/router probs 导出、专家 H2D/拷贝 API、遥测。首版先以独立 Clevis 适配插件验证 HIP device/alloc/vector-add kernel 闭环，再在同一边界内接入推理内核；性能与正确性同为首版验收项 |
| `shallow-infra-model-qwen4-moe` | model | `engine` / primary | Model ABI v1；`model-builder` direct | 否（仅加载/建图期） | P1 必需 | Qwen4-35B-A3B 模型家族：GGUF/模型 config 解析、tensor 角色映射、规范图 IR（30 GDN/SSM + 10 QSA + hyper-connection + 256 专家 MoE + PLE + L40 MTP）、tokenizer/chat template 元数据、量化需求、预测器声明。不直接做文件 I/O、不实现 GPU kernel、不实现 PLE loader |
| `shallow-infra-backend-ref` | backend | `engine` / primary（CI/对拍） | Backend ABI v1；`backend` direct | 测试用 | P1 必需（CI） | 纯 CPU 参考后端：全部规范算子/量化反量化、确定性输出；作为语义 oracle 与无 GPU CI 的 backend |
| `shallow-infra-backend-mock` | backend | `engine` / primary（CI/故障注入） | Backend ABI v1；`backend` direct | 测试用 | P1 必需（CI） | 假设备/假 stream，可注入 OOM、launch error、超时、sticky error、乱序完成；不验证数值 |

### 3.2 可选/后置原生插件（P1 不做，或默认不拆）

| plugin_id | kind | group / process | ABI / 接口 | 阶段 | 说明 |
|---|---|---|---|---|---|
| `shallow-infra-model-llama` | model | `engine` / primary | Model ABI v1 | P4 可选 | 7–8B dense GQA 简化回归/对拍，不是首版主轴；用于验证模型插件可替换性 |
| `shallow-infra-sampler` | sampler | 默认 `engine` 核心内部；仅特殊部署拆 `aux` 组 | Sampler ABI v1 预留；拆组时 `logits-ring` shm + `control-rpc` | P4 预留 | P1 采样器放在 core 内部（logits D2H 后 CPU 采样，不单独拆进程）；只有当需要独立采样服务/GPU 采样时再启用插件化 |
| `shallow-infra-observability` | observability | 默认 core 内置 `/metrics`；拆组时 `aux` | `control-rpc` 或批量 shm | P4 预留 | 核心指标、Prometheus 文本、日志默认为 core 能力；可选 OTLP exporter 才考虑独立 aux 组 |

> 说明：`sampler`、`tokenizer`、`observability` 在架构 §2.11 中属于“可同组或显式 aux 拆分”的候选，并非首版必须拆出的插件。首版将它们留在 `engine` 核心，减少热路径跨边界。

### 3.3 Clevis 侧插件/安装件

| 对象 | 类型 | 位置 | 接口/通道 | 阶段 | 职责与边界 |
|---|---|---|---|---|---|
| `shallow-infra-control` | Clevis v-kernel 插件（普通 trust） | `clevis-host` | `control-rpc`：standalone Unix socket / embedded `kernel_service_call`；mount `/shallow-infra` | P1 定义接口，P3 接真实 Clevis | 薄控制面适配器：`engine.status`、`model.validate/load/unload/activate/rollback/list`、`request.cancel`、`engine.drain/resume`、`metrics_snapshot`、`config_get/set`；不拿权重/KV/PLE/GPU 路径，不代理 token 流，不 `dlopen` embedded 库 |
| `shallow-infra-ui` | Clevis v-kernel 插件（可选） | `clevis-host` | 经 `shallow-infra-control`/Clevis UI bridge | P3/P4 可选 | 设置页、状态、模型管理、指标展示；只读控制面，不直接访问引擎数据面 |
| `shallow-infra-embedded` | Clevis kernel-public 安装件（cdylib，system trust） | `clevis-host` 内 kernel-public 服务 | C ABI：`create/call/endpoint/drain/destroy`；低频控制；HTTP/SSE 仍由内嵌引擎自己的 loopback 端点提供 | P1 host harness；P3 真实 Clevis 集成 | 内嵌宿主 shell：驱动同一 `EngineRuntime`，与 `clevis-host` 同生共死；不放进 `bundle.clevis`；永不 `dlclose`；不作为原生 plugin group 成员 |

### 3.4 明确不拆成插件的核心模块

| 模块/组件 | 形态 | 原因 |
|---|---|---|
| `shallow-infra-engine` / `shallow-infra-core` | Rust rlib，核心 | 唯一 EngineRuntime/生命周期/插件组编排；两种宿主共用，不能拆成独立进程 |
| `shallow-infra-scheduler` | core crate/模块 | 调度与 KV 页分配、prefix lookahead、专家预算强耦合；每 step 与 backend 直接对接 |
| `shallow-infra-kv` + 前缀树（Radix/块哈希/COW/lease/LRU） | core crate/模块 | 逻辑页表、前缀索引、MTP tentative 事务必须与 NexusDB 和调度器同进程同事务视图；不跨插件 |
| `shallow-infra-store`（NexusDB PageSpace/PLE 适配） + 嵌入式 `nexusdb`/`ple` crates | core 静态编译 | 主引擎独占 `runtime_root/store/` 与临时 `.ple` 映射；不可跨进程 RPC；本机单实例锁 |
| 专家缓存 / Slot Map / 异步 Load path | core 模块 + backend 提供拷贝/内存接口 | 专家槽状态机、双缓冲 slot map、`IN_USE` 保护与 `execute_step` 共享同一张 step 参数/内存视图；做成独立插件会产生指针/生命周期跨边界问题 |
| NexusDB `ExpertStore` 嵌入式接口 | `shallow-infra-store` core 内嵌接口 | 直接按 `(model_digest, layer, expert_id)` 调入/调出/预取/常驻 pin 专家块；避免通用表/事务路径和每 token DB 查询；对外暴露稳定的专家级 PageStore 语义 |
| Qwen4 MoE 专家维护服务 | core 服务（同进程，默认任意时刻可调用） | 管理专家目录、校验/版本、宿主内存常驻池（第一阶段可全量常驻 RAM）、加载/卸载/pin/健康状态与统计；与专家存储交互，延迟低，不受 GPU slot 数量限制 |
| Qwen4 MoE 专家预测调度服务 | core 服务/线程 + backend probs 接口 | 消费逐层 router probs / 预测器输出，生成下一层/下一 token 的专家预取、驻留与 H2D 调度计划；与专家维护服务、slot map/load path 协同；不影响正确性，可独立禁用 |
| CPU 专家预测 sidecar（逐层 MLP） | core 内专用 CPU 线程（非插件、非进程） | 读取 router probs 异步小缓冲、输出预取建议；不占显存；第一阶段专家已常驻 RAM，因此预测主要决定 H2D 槽位/预取顺序而非磁盘读取；跨进程只会引入 probs 回传延迟 |
| Tokenizer / Chat Template / Detokenizer | core 模块 | 请求级 CPU 路径，且 prompt 模板/特殊 token 与模型插件元数据强绑定；P1 无需独立插件/进程 |
| Sampler | core 内部默认实现 | 每 step logits D2H 后 CPU 采样；P1 跨进程/跨插件反而增加延迟；仅保留 P4 aux 组槽位 |
| HTTP/OpenAI+SSE Server / `/metrics` / 基础日志 | core 模块 | 对外数据面边界；Clevis 不代理 token 流；作为 core 自带能力，不做插件 |
| 量化 codec | core 枚举/布局 + backend/ref 实现 | v0.6 明确不做动态 per-tensor codec 回调；新增 codec 走 IR/QuantType 版本流程 |

---

## 4. 原生插件接口与依赖

### 4.1 依赖方向

```text
shallow-infra-engine（core）
   ├── 加载期 → model 插件（Model ABI v1）
   │      输出：ModelConfig、WeightMap、Graph IR、tokenizer/template 元数据、Quant 需求、PLE 角色、预测器声明
   ├── 加载期 → backend 插件（Backend ABI v1）
   │      输入：graph_view、weights binding、kv_layout、limits
   │      输出：Plan、HBM/stream/buffer 资源、kv_layout_for
   └── 运行期 → backend 插件（每 scheduler step 1 次 execute_step）
          输入：固定宽度 StepParams（block table、seq meta、token/positions、logits 行、v1.1 slot_map_dev/router_probs_out）
          输出：异步 GPU 完成事件 / logits / 可选 router probs 小缓冲
```

- **model 不直接调用 backend**：模型插件只产出规范图/角色映射；融合、tiling、量化布局由 backend 在 `compile_plan` 内决定。
- **core 不认识单个 GPU kernel**：只调用 Backend ABI；不暴露逐算子回调，不做运行时 fallback。
- **control 不进入热路径**：控制/状态/RPC 仅在低频边界；token 流只走 core 的 HTTP/SSE。

### 4.2 近期新增系统能力在插件边界中的位置

| 能力 | 归属 | 与插件的关系 |
|---|---|---|
| NexusDB PageSpace + 参数/KV/SSM/PLE 存储 | `shallow-infra-store`（core 静态 crate） | 不拆插件；模型插件只声明 PLE 角色/来源张量，backend 只提供 HBM KV/state 布局；I/O、lease、prefix 索引、MTP savepoint 在 core 内完成。权重仍按 v0.6 用只读 GGUF 分片 hardlink/mmap 注册，Nexus 记录 manifest/extent 描述；不把 33.7 GiB 权重复制进事务库 |
| KV page + 前缀树（类 SGLang RadixAttention） | `shallow-infra-kv`（core） | 不拆插件；页粒度由 `KvLayoutDesc` 协商，prefix hash/COW/lease/LRU 在 core；backend 提供 `kv_layout_for` 和 HBM slab 访问 |
| 参数/专家调入调出 | core `shallow-infra-store`（NexusDB `ExpertStore`）+ 专家维护服务 + backend `copy_async`；第一阶段 host expert tier 全量常驻 RAM | 不拆插件；权重/专家块按 `(model_digest, layer, expert_id)` 走专家级嵌入式接口，支持直接 `load/unload/pin/prefetch`；活跃专家第一阶段全量放宿主内存并在装载时按需/预热，后续 H2D 与专家维护由 core 编排、backend 执行 |
| 专家预取预测服务 | core 服务/线程：`ExpertMaintenanceService` + `ExpertPrefetchScheduler` | 不拆插件；模型插件/manifest 只声明预测器元数据，backend 异步导出 router probs；预测调度输出只进预取/驻留/H2D 队列，不影响正确性；第一阶段宿主内存充足，专家常驻 RAM，调度重点是降低 H2D 延迟与选择正确的专家驻留/预取顺序 |
| 模糊专家/兜底 | core 策略开关 + backend 执行 | 不拆插件；默认 `fallback=none`；`rawsub/skip_renorm/lowp_resident` 留 P3+ 可选评估，不能进入 P1 正确性路径 |
| MTP 草稿/验证 | model 声明子图 + core 调度/事务 + backend `ATTENTION_VERIFY`/`MTP_DRAFT` | 不新增插件；tentative KV/SSM checkpoint/commit/rollback 在 core + store；MTP 逻辑归核心 |
| 新版 Qwen4 稀疏注意力 / 4-token QSA block 适配 | core KV 页布局 + backend attention kernel | 不新增插件；作为 `KvLayoutDesc` 与 kernel 的内建能力演进，不拆 storage plugin |

### 4.3 NexusDB 专家存储接口与 Qwen4 MoE 专家服务（P1 新增）

**定位**：在嵌入式 NexusDB 内增加专家级直接接口；由 core 的 `shallow-infra-store` 适配，不把它做成通用 SQL/表查询，也不拆成独立进程插件。第一阶段 RAM 充足，所有 Qwen4 专家可以在启动/预热后常驻宿主内存（host expert tier），NexusDB 只负责初次读取/校验/元数据/可选持久化，压力显著下降；但接口仍支持显式调入/调出，保证后续扩展不换契约。

#### 4.3.1 NexusDB `ExpertStore` 嵌入式接口

建议在 `shallow-infra-store` 中定义并直接绑定 NexusDB 的专家级原语（`ExpertStore`）：

```text
ExpertStore（嵌入 core 的同步/异步低层接口）
├─ open_model(model_digest, layout_version) -> ExpertCatalog
├─ list_experts(layer) -> [ExpertDesc]
├─ load_expert(layer, expert_id, target=Tier::HostRam) -> ExpertHandle
├─ load_layer(layer, target=Tier::HostRam) -> [ExpertHandle]
├─ unload_expert(layer, expert_id) -> status
├─ pin_expert(handle) / unpin_expert(handle)
├─ prefetch_experts(ids, target) -> request_id
├─ expert_status(handle) -> {tier, bytes, state, checksum}
└─ load_all_host_resident() -> ExpertMaintenanceReport   // P1 可全量预热
```

- **键与内容**：`(model_digest, expert_layout_version, layer, expert_id)` → 专家块（gate/up/down 量化权重 + scales/zero-points 按 `ExpertDesc` 布局）；所有块校验和、版本由 `ExpertCatalog` 定义。
- **语义**：`load_expert`/`load_layer` 是直接专家级调入，不是 `Table::get/set`；返回的 `ExpertHandle` 是专家维护服务的所有权句柄，供 H2D 上传使用；`pin` 表示第一阶段不参与驻留驱逐（由于 RAM 足够，P1 默认 pin 全部常驻）。
- **与 NexusDB 的关系**：物理专家块可由 NexusDB 嵌入式 PageSpace/Extent 承载，或由 `shallow-infra-store` 将只读 GGUF 分片中的专家区间注册为 Nexus 管理的只读 extent；两者共用 `ExpertStore` 契约，不改上层调用。禁止每 token 查 NexusDB 或每专家做事务提交。

#### 4.3.2 Qwen4 MoE 专家维护服务（`ExpertMaintenanceService`）

- **归属**：`shallow-infra-engine` 内 core 服务（同进程；不依赖 Clevis、不拆插件）。
- **职责**：
  1. 维护 Qwen4 全部路由专家目录（40 层 × 256 专家）、共享专家特殊常驻标记、量化布局/校验和/版本；
  2. 管理三级驻留状态：`COLD`（Nexus/GGUF）→ `HOST_RAM`（第一阶段常驻池）→ `HBM_SLOT`（由 backend/slot map 分配）；
  3. 执行加载/卸载/预取/pin/unpin 请求，批量合并、幂等、错误隔离；
  4. 统计每专家访问次数、命中率、上传字节、加载延迟、校验失败；向指标/管理 API 暴露；
  5. 冷启动/预热：P1 可选择 `preload_all_host_resident = true`，在模型加载完成前并行把全部 Qwen4 路由专家载入宿主内存并 pin 住；因内存充足，不再把“host expert cache miss”当瓶颈。
- **边界**：不拥有 GPU 内存分配；需要 H2D 时通过 backend `copy_async` 和 slot map 的 `load path` 完成；不直接调用 CUDA/HIP。

#### 4.3.3 Qwen4 MoE 专家预测调度服务（`ExpertPrefetchScheduler`）

- **归属**：`shallow-infra-engine` 内 core 服务 + CPU 预测线程；与专家维护服务、backend 协作。
- **职责**：
  1. 从 backend 异步小缓冲读取当前层 router probs / top-k 结果，以及预测器（逐层 MLP/one-token-ahead）候选；
  2. 生成每层/下一 token 的专家预取计划：目标专家集、优先级、需要的 `HBM_SLOT`/staging、截止时间；
  3. 与 `ExpertMaintenanceService` 对齐专家所在 tier（P1 全部在 `HOST_RAM`，重点变成 H2D 预取与双缓冲 slot map 排程）；
  4. 合并同批/相邻序列的相同专家请求，避免重复上传；维护 epoch/generation 防止过期预取覆盖 `IN_USE` 槽；
  5. 输出预取命中/丢弃/等待/上传字节等指标；可禁用，禁用时只退化为按需加载，不影响输出正确性。
- **边界**：不直接执行 GPU kernel；所有 H2D/拷贝通过 backend API 和 slot map 执行；预测/调度结果只是建议，真正执行以路由结果为准。

#### 4.3.4 第一阶段“全量常驻宿主内存”策略

- 计算站 RAM 充足（P0 记录 60 GiB 级可用；Qwen4 路由专家 L0–L39 约 19.922 GiB），P1 默认策略：
  - **启动预热**：`load_all_host_resident()` 将全部路由专家加载进 host 常驻池并 pin；共享专家/非专家权重仍按 v0.6 驻留 HBM；
  - **运行期**：专家维护服务对 resident expert 只做句柄/引用与 H2D 上传，不再访问 Nexus/磁盘；预测调度服务只决定 H2D 预取顺序与槽位双缓冲；
  - **NexusDB 压力**：只在冷启动/重启/显式卸载/可选持久化时发生页读取；P1 不做 per-token 专家存储 I/O，不要求专家页缓存压力优化；
  - **后续**：若 RAM 收紧或模型增大，`ExpertMaintenanceService` 的 pin/evict 策略可切回部分驻留/分层，不改插件接口与上层调度。

---

## 5. 热路径与冷路径时序

### 5.1 推理热路径（不经过 Clevis/RPC/JSON）

```text
客户端 → core HTTP/SSE
  → tokenize（core）
  → scheduler / 准入（model + KV 配额）
  → KV/Prefix Manager（core + NexusDB PageSpace 逻辑视图）：
       prefix lookup/lease → 分配/COW block table → 组装 StepParams
  → [可选] 专家预测调度服务 / 专家维护服务 / Load path：
       router probs 异步回传 → 预测计划 → Host RAM 常驻专家 → staging/空闲槽/next map（P1 默认专家全量常驻 host RAM）
  → backend.execute_step(plan, StepParams, compute_stream)   // 每 step 一次 C ABI
  → GPU kernels（backend 内部）
  → 完成事件 → D2H logits（按行）→ core CPU 采样 → SSE 输出
  → step 边界批量提交 KV/SSM/prefix 元数据与 lease
```

### 5.2 冷路径

```text
Clevis control/UI
  → control-rpc（standalone Unix socket / embedded kernel_service_call）
  → core 管理 API（status/model_*/metrics_snapshot/drain）
  → 审计/低频指标快照；不代理 token 流
```

### 5.3 可选 aux 组（P4，默认不启用）

```text
engine core ⇄ shallow-infra-worker（aux 组）
  仅通过 release manifest 声明的 shm ring/tensor 或冷 control-rpc；
  GPU 热路径默认不跨进程；HIP IPC 验证通过前不启用 GPU 跨进程拆分。
```

---

## 6. 与近期讨论的对齐及需要明确的点

### 6.1 已对齐的方向

- **不使用 llama.cpp 作为运行时**：llama.cpp 仅作为正确性 golden/性能对照组；本仓库不添加 `llama.cpp/ggml` 运行时插件；自研模型图、调度器、KV/前缀/专家系统由 core + backend/model 插件实现。
- **Nexus 负责存储/读取**：`shallow-infra-store` 作为唯一适配层；KV/SSM 逻辑页/前缀索引/配额/事务与 PLE 运行期临时图像走嵌入式 NexusDB；权重保持只读 GGUF 分片 hardlink/mmap（v0.6 边界），由 core 统一索引/校验/解码。
- **后端不是通用 AMD，而是 gfx906 专用 HIP 强化适配**：`shallow-infra-backend-hip-gfx906` 编译目标固定 gfx906，按 wave64/LDS/packed math/HBM/MoE 块布局设计内核；首版实现就按性能目标组织，不做“先泛化再改造”。当前先以 Clevis 可加载的 gfx906 HIP 适配插件验证 HIP device/alloc/kernel 闭环，之后同一 ABI 内填充完整推理内核。
- **专家存储/服务**：NexusDB 增加嵌入式 `ExpertStore` 直接专家级调入/调出接口；`shallow-infra-store` 适配；Qwen4 专家维护服务和专家预测调度服务作为 core 服务，不拆进程插件。第一阶段 RAM 充足，全部路由专家可常驻宿主内存并 pin，NexusDB 仅在冷启动/重启/可选持久化时承担压力；预测调度重点转为 H2D 预取与 slot map 顺序优化。
- **专家预取/模糊专家不作为独立插件**：专家维护服务、预测调度服务、slot pool、load path、fallback 策略均在 core/backend 边界内协同；model 只声明元数据。

### 6.2 需要后续拍板/同步到架构 v0.7 的点

1. **KV 逻辑块/物理页粒度**：v0.6 当前 `block_tokens=16`；近期讨论指出 QSA indexer 按 4-token block 选 top-512，若物理页以 64/16 token 搬运可能读放大。建议在 P2 前用实际 QSA 访问轨迹评估：
   - 方案 A：16-token 逻辑 block 保持 prefix/COW 粒度，内部拆 4-token 物理 sub-page + scatter/gather（推荐优先评估）；
   - 方案 B：4-token leaf page + 大 extent 合并传输；
   - 方案 C：维持 16-token 整块搬运（实现简单，接受读放大）。
   该决策落在 `KvLayoutDesc`/core KV manager，不影响插件列表。
2. **SSM/GDN state 调出策略**：活跃序列 state 常驻 HBM（当前约 68 MiB/序列量级，需 P1 按实际布局核实）；仅空闲会话/checkpoint 走 host/Nexus 快照；不把活跃 state 放进 KV 页 LRU。
3. **Nexus 对权重的职责范围**：本设计按 v0.6 采用“weights = 只读 GGUF mmap/hardlink + manifest/extent 索引，KV/SSM/PLE = NexusDB 嵌入式页存储”；若后续要求权重也经 NexusDB PageSpace 存储，需要新增只读 WeightExtentStore 能力，不能复制 33.7 GiB 或让每层权重读走数据库事务。
4. **sampler/tokenizer/observability 是否在 P4 插件化**：P1 明确内置 core；只有实测到需要独立服务/隔离时再拆 aux 组。
5. **Clevis v2.1/kernel-public 契约**：`shallow-infra-control`/`shallow-infra-embedded` 的真实集成按架构 §1.9 三点推进；插件拆分不替代该外部契约工作。

---

## 7. 发布清单/目录落点

建议保持与 `docs/ARCHITECTURE.md` §1.6 一致的物理目录，不新增无意义的插件层级：

```text
shallow-infra/
├─ plugins/
│  ├─ shallow-infra-control/          # Clevis v-kernel 插件（P3 接真实 Clevis）
│  └─ shallow-infra-ui/               # 可选 Clevis UI
├─ engine/
│  ├─ crates/
│  │  ├─ shallow-infra-engine/        # 核心 runtime 编排
│  │  ├─ shallow-infra-core/
│  │  ├─ shallow-infra-scheduler/
│  │  ├─ shallow-infra-kv/            # KV/SSM 页管理 + prefix tree（core）
│  │  ├─ shallow-infra-store/         # NexusDB PageSpace/PLE 适配（core）
│  │  ├─ shallow-infra-model/
│  │  ├─ shallow-infra-abi/
│  │  ├─ shallow-infra-server/ client/ transport/
│  ├─ backends/
│  │  ├─ shallow-infra-backend-hip-gfx906/  # gfx906 专用 HIP 强化适配后端（P1）
│  │  ├─ shallow-infra-backend-ref/   # CI/对拍
│  │  └─ shallow-infra-backend-mock/  # 故障注入
│  ├─ models/
│  │  └─ shallow-infra-model-qwen4-moe/  # 原生插件 .so（P1）
│  ├─ hosts/
│  │  ├─ shallow-infra-standalone/    # bin，非插件
│  │  └─ shallow-infra-embedded/      # kernel-public cdylib，非原生插件
│  └─ workers/
│     └─ shallow-infra-worker/        # 可选 aux 进程（P4，默认不启动）
├─ packaging/
│  └─ kernel-public/shallow-infra-embedded/  # 系统信任安装件，不在 bundle.clevis
└─ bundle.clevis                      # 仅列 control/ui 普通 v-kernel 插件
```

P1 release manifest 的最小 `groups/plugins` 示例：

```json
{
  "schema_version": 1,
  "release": "0.1.0",
  "groups": [
    {"id": "engine", "role": "primary", "hot": true, "process": "primary"}
  ],
  "plugins": [
    {"id": "shallow-infra-backend-hip-gfx906", "kind": "backend", "group": "engine", "abi": "backend-1",
     "interfaces": [{"name": "backend", "transport": "direct"}]},
    {"id": "shallow-infra-model-qwen4-moe", "kind": "model", "group": "engine", "abi": "model-1",
     "interfaces": [{"name": "model-builder", "transport": "direct"}]},
    {"id": "shallow-infra-backend-ref", "kind": "backend", "group": "engine", "abi": "backend-1",
     "interfaces": [{"name": "backend", "transport": "direct"}], "profiles": ["test"]},
    {"id": "shallow-infra-backend-mock", "kind": "backend", "group": "engine", "abi": "backend-1",
     "interfaces": [{"name": "backend", "transport": "direct"}], "profiles": ["test"]}
  ],
  "channels": []
}
```

> `profiles` 为文档示意字段；实际以 `shallow-infra-release.json` schema 最终定义为准。P1 默认不声明 aux 组/channel；P4 若要启用 `sampler`/`observability` aux 拆分，再按 §2.11 的 manifest/channel 合同追加。

---

## 8. 阶段与验收

| 阶段 | 插件/边界交付 | 验收要点 |
|---|---|---|
| **P1** | `backend-hip-gfx906`、`model-qwen4-moe`、`backend-ref/mock`；`engine` primary 同进程 direct；`standalone` + `embedded` host harness；`shallow-infra-store`（含 NexusDB `ExpertStore`）/KV-前缀/专家维护服务/专家预测调度服务作为 core 内部模块；Clevis 可加载的 gfx906 HIP 适配插件先行验证 | ABI/放置校验通过；`execute_step` 每 step 一次；热路径无 JSON/RPC/Clevis HostApi；Qwen4 在 15.984 GiB VRAM 内生成；ref/mock CPU-only CI；KV/SSM/prefix/MTP 回滚在嵌入式 NexusDB；PLE 临时转/映射/unlink 正确；`ExpertStore` 可直接按 `(layer, expert_id)` 调入/调出/pin/prefetch，第一阶段全量路由专家可常驻 host RAM 并 pin；专家维护服务/预测调度服务启用/禁用输出一致；无 aux 跨进程也可运行 |
| **P2** | 不新增插件；backend-hip-gfx906 按 gfx906 目标做内核/流水优化（wave64/LDS/packed math/量化 MoE/attention）；core 集成专家预测调度/双缓冲 slot map、KV 页粒度/QSA-aware 调度、专家缓存档位 | 与 llama-server 同配置性能对比（decode/prefill ≥ 基线 90% 起步，目标追平/超过）；gfx906 专用内核正确性与性能同验；predictor 禁用/启用输出不变（无质量损失模式）；无 in-use 槽驱逐；页等待/上传字节/命中率指标可解释；MTP3 正确性 |
| **P3** | `shallow-infra-control`、可选 `ui`、真实 `shallow-infra-embedded` kernel-public 接入；`bundle.clevis` 只含普通 v-kernel 插件 | 仅 owner vk 可调 embedded；控制插件不拿物理路径/不代理 token；standalone 控制插件升级不影响生成；embedded 升级走 drain/destroy/重启 host，无 `dlclose`；审计/指标快照可用 |
| **P4** | 可选 `model-llama`、可选 `sampler`/`observability` aux 组、GPU IPC 验证；按需新增其他 backend 插件 | 新模型/后端不改 core；aux 组 shm 通道/epoch/故障恢复；GPU 跨进程 IPC 未验证前不启用；可选插件不影响 P1 主路径 |

---

## 9. 一句话结论

**Shallow Infra 的插件拆分应是“两个原生插件边界（backend/model）+ 两个 Clevis 控制/宿主边界（control/embedded）+ 一个默认同进程的 engine 核心”。** KV page、前缀树、NexusDB/PageStore、专家缓存/预取/模糊兜底、采样、HTTP 都应留在 `shallow-infra-engine` 核心内部；这样既保住热路径直调与单一所有权，又保留换后端、换模型、接 Clevis 控制面的必要扩展点。