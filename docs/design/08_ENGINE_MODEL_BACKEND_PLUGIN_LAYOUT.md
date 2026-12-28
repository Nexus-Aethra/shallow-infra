# 主 Engine / 模型子插件 / 硬件子插件三分解布局

- 状态：**设计稿 v1（2026-12-28）**
- 适用基线：Shallow Infra `main@a1625bc`；Clevis `/home/wpp/nexus/clevis` `1b65220`
- 负责人：架构文档协调线（`/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs`）
- 关联文档：`07_CLEVIS_DIRECT_ABI_AND_MEMORY_SERVICE.md`（加载期校验的纯 C ABI 直连、HostServices、句柄/代际/失败模式）；`01`/`05`（页池/页表与状态分页）；`02`/`03`/`04`（专家段预取、连续执行、同步边界）；`06`（验收门）。

---

## 1. 目标与非目标

### 1.1 目标整体形态

```
Clevis bundle / v-kernel（无正式父子插件，逻辑分层 + import/provide）
├── 主 engine 插件（engine-primary，单实例 per primary group/process）
│     ├── 拥有：VramManager、PhysicalPagePool、PageTable、ExpertSegmentTable
│     ├── 拥有：调度器/事件池/流策略（compute/copy/predictor）、连续执行 command graph、
│     │        预测预取控制器、参数加载/缓存、会话与状态生命周期
│     └── 通过 direct ABI 调用 ↓（同进程 NativeBackend，加载期一次性校验）
├── 模型子插件（model，可替换）：ModelSpec / 层图 / 算子描述 / 状态布局 / 量化布局 /
│     预测器元数据 / 可选 CPU reference；不分配显存、不拥有 VramManager/页表/流
└── 硬件子插件（backend，可替换）：IMemoryBackend 原始分配/拷贝/event/stream/device ptr
      + 算子 kernel 函数表；不做全局显存策略、不驱逐/分页/调度
```

核心约束：

1. **主 engine 插件是唯一显存/调度权威**：每个 primary group（同进程 engine 实例）只有一个 VramManager、一个物理页池/页表集合、一个 ExpertSegmentTable、一套流/事件策略与调度器；任何模型/硬件插件不得创建、复制或旁路这些策略对象。
2. **模型插件是纯描述 + 可选参考实现**：提供 `ModelSpec`/层图/算子描述/状态布局/量化布局/预测器元数据；可以带可选 CPU reference（用于正确性对拍），不得调用 `device_alloc`/`VramManager::init`/创建流或页表；不直接分配显存。
3. **硬件插件是纯能力后端**：提供 `IMemoryBackend`（设备原始 alloc/free/mem_info、host staging、H2D/D2H/D2D/memset、stream/event/device ptr）与算子 kernel 函数表；按 engine 传入的 device pointer/shape/stride/stream/event 启动 kernel；不做全局显存预算、页回收、专家置换/调度决策。
4. **三者同进程 NativeBackend/v-kernel/engine primary group，经加载期校验的纯 C ABI 函数表直连**：复用 07 的 `ClevisDirectDescriptor`/`HostServices`/`DirectRegistry`；engine→model、engine→backend 热路径不经过 `HostApi.invoke`/bincode/路由/per-call 授权。
5. **Clevis 无正式父子插件**：利用现有 bundle + v-kernel + manifest `import`/`provide` 做逻辑分层与加载/校验/授权编排；不新增“父子继承/子插件生命周期 API”。禁止把 model/backend 路由到 worker 进程后仍走直连（07 规则：Process/plugin-bridge/worker/group 一律不发布 direct 表，加载失败）。
6. **可替换性**：新模型开发者只提交模型子插件（+可选模型资源/manifest 元数据），不改主 engine/内存库；新 GPU 开发者只提交硬件子插件，不改主 engine/内存库/模型插件；外部仓库可按 07 直接链接 `libshallow_infra_memory`/后端库，不 vendor 整个 Shallow Infra 仓库。

### 1.2 非目标

- 不把主 engine 拆成多个等价调度权威（两个 VramManager/两套页表/两个预测器控制器会导致显存账与代际冲突）；多主 engine 仅允许不同 primary group/不同进程（独立显存域）并明确隔离。
- 不让模型插件直接加载权重到设备或自行分配显存（即使它有 CPU ref）；不暴露 `VramManager*`/`DevicePageTable*` 裸指针给模型插件跨越所有权边界。
- 不让硬件插件实现全局调度/预测器/页淘汰/专家预算策略；不把模型/引擎配置写死在 GPU 后端。
- 不把 model/backend 放到 `ProcessBackend` 或 `plugin-bridge` worker group 再声称 direct 直连；不引入 Clevis 正式父子插件模型。
- 不改变当前 v-kernel 现有 bundle/manifest 语义；若需要 bundle 内角色约束，以附加 manifest 字段/校验实现，不发明隐藏父子关系。

---

## 2. 现状与差距（file:line 证据）

| 域 | 现状 | 证据 | 差距 |
|---|---|---|---|
| Clevis 无父子插件，只有 bundle/v-kernel/import-provide | bundle 只是列出插件目录；v-kernel 负责加载排序；插件间依赖由 manifest imports/provides 和运行期权限表达，没有 parent/child 所有权 | `crates/foundation/clevis-manifest/src/bundle.rs:7-25,60-170`（`bundle.clevis` 列出 plugin path）；`crates/runtime/clevis-core/src/vkernel/lifecycle.rs:710-800`（按 order 加载插件并逐个 `verify_library`/`load_plugin`）；`crates/foundation/clevis-manifest/src/lib.rs:46-120`（`imports`/`provides`/`PluginMeta`）；`doc/clevis-design.md:237,707`（挂载冲突/授权绑定 plugin id，不是父子） | 需要定义 bundle/v-kernel 内的 engine-primary/model/backend 逻辑角色与启动/关闭顺序、跨 import/provide 的 direct link 配对；**不新增父子 API** |
| 远程/worker 执行与 native 可被 policy 混用 | 若 `BridgeClient.resolve_target(spec.services)` 返回 `ExecutionTarget::Group`，插件被送 worker；只有 `Local` 才 `NativeLoader::load`；worker 内再 dlopen 原生 cdylib 并通过 socket 隧道 HostApi | `crates/runtime/clevis-core/src/runtime/lifecycle.rs:228-292`（Group→`ensure_remote`/Remote generation；Local→`NativeLoader::load`）；`crates/runtime/clevis-core/src/runtime/mod.rs:102-114,306-330`（Remote 与 Local execution 分支）；`crates/app/clevis-worker/src/unix.rs:1-8,380-560` | 必须把 engine/model/backend 声明为 same-process native primary group；若 policy 路由到 Group/worker，须直接拒绝整个主组启动（不能 remote 后再走 direct） |
| 单体 qwen4 插件把 engine+ModelSpec+调度+VramManager 全塞在一个插件 | `plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp:240-...` `Qwen4CoreHandler`；`:298-366` `ensure_loaded` 解析 payload→加载 GGUF/ModelSpec→构造 `EngineRuntime`；`:553-565` 成员同时持 `runtime_`/`model_`/`tok_`/`engine_`；`:558` 注释明确 engine 拥有 VramManager/GpuHandle，且析构顺序依赖 | 单体插件：换模型/换 GPU 难以独立替换；`ModelSpec`、Qwen4 配置、engine 代码与 Clevis RPC 入口耦合；需要拆成 engine-primary + model + backend 三个可独立产物 |
| 主 engine 已具备动态 ModelSpec 与单一 VramManager 所有权的雏形 | `engine/engine_runtime.hpp:4-11` 注释：`EngineRuntime` 是 standalone engine 与 plugin runtime 共用的单一 VramManager 所有者、ModelSpec 驱动、无 Qwen4 常量；`:73-102` `loadSpecFile/initialize/spec/manager`；`:130-133` 成员 `ModelSpec spec_; mem::VramManager manager_;`；`engine/engine_runtime.cpp:299-468` `initialize` 建 budget plan/`manager_.init(plan,backend)` / `gpu_set_vram_manager(&manager_)` / `gpu_create_hip` / `PageManager`/`SessionManager`/`ExpertCache`；`:602-629` poll_reap/stats | 需要把 ModelSpec/层图/布局从 engine 源码/模型 preset 变成模型插件提供的只读描述；engine 保留 VramManager/页表/segment/调度所有权；backend 从 `gpu_create_hip` 编译期绑定改为可加载 C ABI 插件 |
| 模型相关配置仍在 engine/插件内置 | `engine/model_spec.hpp:152` `struct ModelSpec` 编译进 engine；`engine/qwen4_config.cpp`、`engine/qwen4_forward.cpp` 等 Qwen4 路径/层逻辑在 engine；`plugins/shallow-infra-qwen4-core/cpp/clevis_plugin_entry.cpp:337-356` 直接加载 `ModelSpec` 并调 `EngineRuntime`；`engine/vram_plan_builder.hpp:1-16` 依 ModelSpec/布局计算预算 | 需要 `ModelPluginApi` 纯 C 描述接口（层图/算子描述/状态布局/量化布局/预测器元数据/可选 CPU ref），engine 只按描述动态执行/预算；Qwen4 只是模型插件 preset |
| 后端插件目前只是 probe/校验 helper，不是内存/算子 C ABI 插件 | `plugins/shallow-infra-backend-hip-gfx906/cpp/clevis_plugin_entry.cpp:29-58,129-168` 仅 dlopen `libshallow_infra_hip_gfx906.so` 查 `si_hip_gfx906_info_json/smoke_json/microbench_json/executor_selftest_json`；`gfx906_memory_abi.h:1-70` 已有 C ABI 内存/流/event 导出；`gfx906_memory.cpp` 实现 `IMemoryBackend`；`engine/gpu_hip.cpp:135-160` `ensure_vram_manager/gpu_set_vram_manager` 仍直接编译/链接 HIP 后端 | 需要硬件子插件正式导出 `BackendApiV1`（IMemoryBackend C 表 + kernel function table），engine 通过 direct ABI 使用；移除 engine 对 `gpu_create_hip`/具体 GPU 库的编译期强依赖；backend 只做原始分配/拷贝/流/事件/kernel |
| 显存库当前静态编入 mono 插件，易产生多份 VramManager | `plugins/shallow-infra-qwen4-core/build_clevis_plugin.sh` 将 `memory/src/*.cpp` 编译进插件 `MEM_OBJS`（“Every model plugin / standalone engine links the SAME memory library; here it is compiled statically into the .so”）；`memory/README.md` 说明独立 `.a` 直接调用零 RPC；`memory/include/shallow_infra/memory/vram_manager.hpp:35-120` C++ API 非稳定 C ABI | 按 07 §8 改为独立版本化共享库或 Clevis direct wrapper；engine-primary 单实例持有 VramManager；模型/后端插件不得静态内嵌第二份显存管理器（或至少不得初始化/使用） |

---

## 3. 角色与边界（所有权矩阵）

| 能力/对象 | 主 engine 插件（唯一） | 模型子插件 | 硬件子插件 | 说明 |
|---|---|---|---|---|
| VramManager 实例、物理页池/页表、ExpertSegmentTable | **拥有/创建/管理** | 否 | 否 | engine 初始化时由后端提供 `IMemoryBackend`，在 engine 内建池/页表/段表 |
| 全局显存预算/池划分/驱逐/分页/段置换/预取调度 | **拥有** | 否 | 否 | 预算来自 `ModelSpec/StateLayout` 与后端 `mem_info`，由 engine 统一计算；后端不做策略 |
| 设备内存原始 alloc/free、mem_info | 调用方（经 C ABI lease） | 否 | **实现** | 后端按 engine 请求分配/释放原始设备内存；不缓存策略/不自行决定池 |
| H2D/D2H/D2D/memset、stream/event/device ptr | 提交/依赖管理 | 否 | **实现/返回** | 后端提供原语；engine 选择流、事件依赖、预取时序；kernel 只接收 device ptr |
| 算子 kernel（QKV/GDN/QSA/MoE/router/PLE/HC/MTP 等） | 调用/调度/kernel 生命周期绑定 | 只提供算子**描述/层图语义** | **实现/提供函数表** | engine 依据 model 描述的 op/quant/shape 选择 backend kernel，直接 C 函数表调用 |
| ModelSpec/层图/算子描述/状态布局/量化布局 | 校验/编译为执行计划 | **提供**（只读） | 消费其 shape/quant 要求（只读） | 动态、无 Qwen4 写死；engine 用 ModelSpec/StateLayout 计算预算、页 class、段大小 |
| 预测器元数据/可选 CPU reference | 运行预测器/预取（目标 97%） | **提供元数据/可选 CPU ref** | 否 | 预测器运行时状态/预取队列归 engine；模型只描述特征/结构/参考实现，不分配显存 |
| 权重文件读取/参数加载到 HBM/segment | **拥有加载与布局** | 提供 tensor 名称/量化布局/层图映射（可读文件列表由 engine 管） | 原始拷贝原语 | 模型插件不得直接写 HBM；engine 按描述把权重放入固定常驻区或专家段 |
| 会话/state 页生命周期（GDN/QSA KV/indexer） | **拥有** | 描述 StateLayout/逻辑页/压缩/对齐需求 | 原始分配/拷贝原语 | 页表/代际/驱逐由 engine（配合 01/05）管理 |
| 事件池/流策略/command graph | **拥有** | 否 | 暴露 stream/event 创建/记录/等待/销毁原语 | engine 维持 compute/copy/predictor 多流与 token 边界双缓冲；后端不重排调度 |
| direct 函数表（Clevis） | 导出 engine 服务 / 导入 model+backend 表 | 导出 `ModelPluginApi` | 导出 `BackendApiV1` | 按 07 仅同进程 trusted-native；加载期校验一次 |
| CPU reference | 否 | **可选提供**（测试/对拍） | 否 | 不参与热路径；不分配 GPU 显存 |

### 3.1 显式禁止（所有权红线）

1. 模型插件不得调用设备 `alloc`/创建 VramManager/page table/stream；不得持有 `VramManager*`/`DevicePageTable*` 写权限；不得直接把权重写入 HBM。
2. 硬件插件不得实现全局显存预算、页淘汰、专家 segment 置换、预测/调度；kernel 不得自行分配持久显存（只能使用 engine 传入的 scratch/lease；编译期 kernel 资源若需 alloc 必须经 engine 控制面在初始化时完成）。
3. 不允许第二个 engine 实例在同一 primary group/进程共享同一显存上下文；若同进程确需多 engine（多 GPU/多租户），必须显式独立 primary group/独立设备上下文与预算，不共享 VramManager。
4. 模型与后端不得绕过 engine 互调 direct 表；任何跨层配置由 engine 校验/中转（例如启动时 engine 读取 model 的 quant/shape 描述，匹配 backend 能力后创建 kernel）。

---

## 4. 纯 C ABI 接口（与 07 direct ABI 配套）

所有结构 `#[repr(C)]`、固定宽度整数、opaque handle、ptr+len；表首含 `struct_size`/`abi_version`；所有函数返回稳定整数状态码（对齐 07 §7.2，不跨边界抛异常/panic）；生命周期/线程能力显式声明。

### 4.1 模型子插件 `ModelPluginApi`（建议最小面）

```c
typedef struct ModelPluginInfo {
    uint32_t struct_size;
    uint32_t abi_version;            // MODEL_PLUGIN_ABI_V1
    const uint8_t* model_family; size_t model_family_len; // e.g. "qwen4" — 仅标识，engine 不写死
    const uint8_t* plugin_id; size_t plugin_id_len;
    uint32_t max_layers;             // 0 = 动态枚举
    uint64_t capabilities;           // HAS_CPU_REF / HAS_PREDICTOR_META / ...
} ModelPluginInfo;

typedef struct ModelPluginApi {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t (*describe)(void* model_ctx, ModelPluginInfo* out_info);
    // 枚举/查询层图与算子描述（只读、不可变至 generation 结束或显式重编译）
    int32_t (*layer_count)(void* model_ctx, uint32_t* out_count);
    int32_t (*describe_layer)(void* model_ctx, uint32_t layer, LayerDesc* out);
    int32_t (*describe_op)(void* model_ctx, uint32_t layer, uint32_t op_idx, OpDesc* out);
    int32_t (*describe_state_layout)(void* model_ctx, StateLayoutDesc* out);
    int32_t (*describe_quant_layout)(void* model_ctx, uint32_t layer, QuantLayoutDesc* out);
    int32_t (*describe_predictor)(void* model_ctx, PredictorMeta* out);
    // 可选 CPU reference（仅测试/正确性对拍；无 GPU 分配）
    int32_t (*cpu_ref_forward)(void* model_ctx, const int32_t* ids, size_t n_ids,
                               const float* weights_cpu, CpuRefOutput* out);
    int32_t (*destroy)(void* model_ctx);
} ModelPluginApi;
```

- **内容**：`LayerDesc` 描述 layer kind（GDN/QSA/MoE/… 由模型预设描述，engine 使用统一 op 枚举/动态分发）、tensor 名称与用途、权重 shape/stride/量化布局索引、expert 布局（每层专家数/FFN 维度/segment 子段 gate/up/down）、共享专家/路由/PLE/HC/MTP 等连接关系；`OpDesc` 描述 op kind、输入输出语义、shape/stride 公式、量化兼容要求；`StateLayoutDesc` 描述 GDN ssm/conv_hist、QSA KV/indexer 的逻辑页大小/对齐/压缩比/kpool/page_tokens/生命周期依赖；`QuantLayoutDesc` 描述 GGUF block/超块大小、row_bytes、对齐/tile 边界；`PredictorMeta` 描述预测器输入/特征/层映射/输出集合语义（实现目标见 02/05）。
- **所有权**：`model_ctx`/描述数据由模型插件拥有，生命周期覆盖 generation；engine 不修改或长期保存裸指针（复制/序列化到自身执行计划）；`destroy` 由 engine 在所有引用释放后调用一次。
- **禁止**：接口不提供 device ptr/VramManager/stream/event 创建函数；CPU ref 只使用传入 host 缓冲。

### 4.2 硬件子插件 `BackendApiV1`（内存 + kernel 函数表）

```c
typedef struct BackendApiV1 {
    uint32_t struct_size;
    uint32_t abi_version;          // BACKEND_ABI_V1
    int32_t (*probe)(BackendInfo* out);               // 设备名/架构/显存信息/支持量化
    int32_t (*memory_backend)(void** out_backend);    // 返回 IMemoryBackend 纯 C 表（或直接内嵌）
    int32_t (*kernel_query)(const KernelKey* key, KernelInfo* out); // op/quant/shape 支持性
    int32_t (*kernel_load)(const KernelKey* key, void** out_kernel); // 由 backend 管理模块/缓存
    int32_t (*kernel_destroy)(void* kernel);
    int32_t (*kernel_launch)(void* kernel, const KernelArgs* args, StreamHandle stream);
    /* 原始流/事件/设备指针能力由 memory_backend 表或并列函数提供 */
} BackendApiV1;
```

- **IMemoryBackend C 表**对齐 `memory/include/shallow_infra/memory/backend.hpp:15-65` 与 `gfx906_memory_abi.h:1-70`：`device_alloc/free/mem_info`、`host_alloc/free`、`h2d/d2h/d2d/memset`、`stream_create/destroy/record/query/wait`、`event_create/destroy/record/wait/ready`、`device_ptr` opaque 表示（固定宽度 uintptr/uint64 句柄，避免跨 ABI 指针歧义；或明确 `void*` 仅在进程内使用）。
- **KernelKey**：op kind、quant layout id、shape/stride、dtype、架构能力（warp size/LDS 等可由 backend 内部判断，engine 不写死 gfx906）；返回函数表/launch 函数与线程安全/stream 要求。`KernelArgs` 仅含 device ptr/整数 shape/stride/stream/event/scratch ptr，全部由 engine 分配/拥有。
- **所有权**：`memory_backend`/kernel 句柄归 backend 插件会话语义，engine 负责在 generation 结束时 `kernel_destroy`/backend destroy/release；device ptr 归 engine 的 VramManager lease 逻辑所有（backend 仅执行 alloc/free 原语并报告 mem_info）；backend 不缓存/复用已释放指针，不维护可驱逐池。

### 4.3 主 engine 插件：唯一编排者

- 启动握手（全部同进程 direct）：
  1. Clevis 加载/校验 bundle/v-kernel 内三个插件（07：hash/签名/descriptor/direct symbol/import-provide 配对；非 native/worker/group 拒绝）。
  2. engine 调 backend `probe`/`memory_backend` 获取设备能力与原始分配器。
  3. engine 调 model `describe`/枚举层图/状态布局/量化布局/预测器元数据，构建动态执行计划/预算/页 class/segment 布局；校验 model 要求的量化和 op 是否被 backend 支持。
  4. engine 创建唯一 VramManager（输入 `IMemoryBackend` + budget plan）、physical page pool/page table/segment table、streams/events、command graph/predictor 控制器。
  5. engine 根据 model 布局加载 GGUF 权重（经 backend 原始拷贝原语）到非专家常驻区/专家段；失败时逆序释放，不发布 engine。
  6. 发布 engine generation；model/backend 表指针被冻结在 engine 执行计划中；热路径直接函数表调用，无 HostApi/bincode/路由。
- 运行期：engine 拥有全部调度/连续执行/预测预取/状态分页；模型插件只读描述/可选 CPU ref；硬件插件只执行 kernel/原始内存操作。错误码由 backend/model 返回，engine 设备侧累积/token 边界读取（04/06）。

---

## 5. 逻辑分层与 Clevis 编排（无正式父子插件）

### 5.1 bundle/v-kernel + import/provide

- **bundle**（`bundle.clevis`）列出同一发布包内 engine-primary、model、backend 插件目录（复用 `clevis-manifest/src/bundle.rs:7-25`）；bundle 不赋予父子所有权，只保证分发/安装/版本集合。
- **v-kernel**：启动一个 v-kernel 并选择三个插件；manifest 用现有 `provide`/`import` 声明逻辑依赖，例如：
  - engine 声明 `import /shallow-infra/model/qwen4 1 ... required`、`import /shallow-infra/backend/hip-gfx906 1 ... required`、`direct import ... trust trusted-native`（语法见 07 §4）；
  - model 声明 `provide /shallow-infra/model/qwen4 1` + `direct provide ... abi 1 trust trusted-native symbol ...`；
  - backend 声明 `provide /shallow-infra/backend/hip-gfx906 1` + `direct provide ...`；
  - 附加 role 元数据（`role engine-primary|model|backend`、`engine_group <bundle/vk id>` 等，具体字段由 Clevis manifest owner 定稿并纳入 interface hash）。
- **角色唯一性校验**：同一 v-kernel/primary group 内必须恰好一个 `engine-primary`、至少一个 `model`、至少一个 `backend`；多个 engine-primary 或重复 model 路径默认拒绝（除非显式多实例隔离配置，见开放问题）。
- **加载排序/事务**：v-kernel 按依赖拓扑加载（可复用 `order_plugins` 思路，vkernel/lifecycle.rs:710-745）；先全部校验 model/backend/engine 的签名/hash/ABI/direct 表，再允许 engine 发布初始化；任何一环失败→逆序释放已加载资源，不发布 engine/不对外提供 RPC/句柄。禁止“部分启动的 engine”。
- **执行域强制**：bundle/v-kernel 启动时固定要求同进程 native primary group；若 Clevis 的 `ExecutionPolicy`/`resolve_target` 把任一成员解析为 `ExecutionTarget::Group` 或 backend 非 native/worker，则整个 primary group 启动失败（错误 `DIRECT_REQUIRES_LOCAL_NATIVE`），不得退化到 worker RPC 或仅部分直连。worker/plugin-bridge 内不发布任何 model/backend direct 表。
- **非父子**：Clevis 不提供 `parent_plugin/spawn_child/children` 生命周期；engine 不拥有 model/backend 的加载器生命周期，只拥有**显存/调度/执行计划**所有权。关闭顺序由 v-kernel/primary group 按反向依赖执行：engine drain→释放页/段/kernel/显存→backend destroy→model destroy；engine 崩溃/退出后 model/backend 句柄随 group 清理。

### 5.2 primary group 的定义边界

- “primary group”指同一 v-kernel/同一进程内由 Clevis 加载并由同一个 engine-primary 实例编排的 `{engine, model, backend}` 集合；一个 group 对应一份设备上下文/VramManager/页表/段表/事件池。
- 同进程多 group（多 GPU/多模型实例）需各自独立 engine 实例和独立 VramManager/设备上下文，不共享 device ptr/事件池；Clevis 以独立 v-kernel 或显式 group 隔离，不能在同一 group 内塞两个 engine-primary。
- 进程外/worker 的模型/后端只可用于非直连的兼容/实验路径，不得与 primary group direct 混用；阶段 3 默认只支持本地 primary group。

---

## 6. 生命周期、reload 与所有权时序

1. **加载（单次校验）**：按 07 §5 完成 hash/签名/descriptor/direct ABI/asset 校验；v-kernel 记录三插件 generation/artifact hash。engine 初始化的 budget/plan/页 class/segment table 由 model 描述 + backend `mem_info` 生成并审计记录（便于复现与对比）。
2. **兼容性校验**：model 声明的 state layout/量化/op 必须被 backend 支持且与 engine 支持的 op 语义集合匹配；不匹配在加载期失败（不进入半初始化）；动态 `ModelSpec` 不允许写死 Qwen4 几何/路径（沿用偏好：换模型只换模型插件/ModelSpec，换卡只换 backend）。
3. **reload**：
   - **模型插件 reload（新 generation）**：engine 仍持有唯一 VramManager/页表/段表；若 StateLayout/量化/层图不兼容（页 class/segment 布局/scratch 变化），engine 需 drain 现存会话→释放/重建相关页池/段表/执行计划→重新加载权重或迁移旧权重（仅在布局兼容时允许复用物理页/lease；否则显式全量重建）；旧 model generation 在新 generation 校验通过且引用清零后 destroy。若仅描述/预测器元数据兼容变化，可避免重建显存但需 generation 校验与回滚。
   - **后端插件 reload**：backend 拥有设备上下文与原始内存分配，reload 必须视为新设备 generation：旧 engine 先 drain、释放 leases/页/段/kernel、释放所有由旧 backend 分配的 device memory；再加载新 backend、探测、重建 engine VramManager/页表/kernel/权重。**禁止**保留旧 device ptr 跨 backend generation（即使同 GPU 地址碰巧复用也视为无效，防 UAF/错配）。
   - **engine 插件 reload**：退出/销毁整个 primary group（按反向顺序），由新 engine generation 重建；不接受“旧 model/backend 指针继续喂新 engine”除非走完整重新校验与 generation 绑定。
4. **unload/失败**：任何 consumer/调用进行中，engine/group unload 返回 `BUSY` 或进入 ResidentRetired（Native best-effort 不可强行卸载，见 07 §7.1）；所有 lease 在 GPU fence 后按 `release_after`/`poll_reap` 回收，KFD/VRAM 归零基线；事件池不泄漏。
5. **跨代句柄**：model/backend 的直接表/上下文句柄绑定 generation；engine 执行计划持有对应 generation 引用；drain 后旧句柄返回 `STALE_GENERATION`，不得调用已释放 kernel/显存。

---

## 7. 失败模式与防护

| 失败模式 | 触发/例子 | 防护/检测 |
|---|---|---|
| 多份 VramManager/显存账本分裂 | model/backend 静态内嵌 memory 并各自 init，或 qwen4 插件继续静态编译 memory 副本 | 单一 engine-primary 初始化 VramManager；model/backend manifest 禁止 memory init 权限；代码审查/符号扫描禁止模型/后端链接 `VramManager::init`/私有 memory 副本；07 §8 共享库打包 |
| 模型插件直接分配显存/偷写 HBM | 模型为省事在 describe/CPU ref 里调 device_alloc 或缓存 device ptr | ModelPluginApi 不暴露 alloc/device ptr；静态扫描/ABI 无 alloc 导出；运行时 VA/内存统计核对仅 engine 使能 VramManager |
| 后端做全局策略/驱逐/预算 | backend 自建页池/缓存策略，导致与 engine 冲突 | BackendApiV1 仅原语/kernel；engine 传入全部 device ptr/stream/event；审查 backend 不持页表/预算态；测试换 backend 不改变显存预算语义 |
| model/backend 放 worker/Group 仍想直连 | ExecutionPolicy 将某成员路由到 group/ProcessBackend，或未来支持进程隔离 | manifest direct 校验 + 运行期 `resolve_target` 检查；primary group 任何成员 remote/非 Native 直接拒绝启动 `DIRECT_REQUIRES_LOCAL_NATIVE`；worker 拒绝 direct descriptor |
| 两个 engine-primary 同组/同进程 | 配置错误或 bundle 重复 | v-kernel/bundle 加载期唯一性校验；多实例走独立 primary group/独立显存上下文 |
| 接口/版本不匹配 | model 层图新 op/quant 后端不支持；StateLayout 与 engine 页 class 不符 | 启动握手校验 op/quant/state/ABI；失败即事务回滚；禁止静默忽略未知 op 或降级 |
| 生命周期顺序错/UAF | model reload 后 engine 仍持旧 vtable；backend reload 后旧 device ptr 被使用 | generation 句柄/引用计数；backend reload 强制全量重建显存；drain/fence 后释放；stale 返回 `STALE_GENERATION`；压测/ASAN |
| 部分启动/半发布 | model/backend 校验失败但 engine 已注册/对外 RPC 已监听 | 事务式启动：全校验+engine init 成功后才发布；失败逆序释放；v-kernel 清理 loaded 列表 |
| 配置/预测器耦合 | 模型插件持有预测器状态/预取队列；或预测器要求每层 RPC | 预测器运行时/队列归 engine；模型只提供元数据/可选 CPU ref；按 02/03/04/07 热路径直连，无 HostApi |
| 跨仓库 vendor/耦合 | 新模型/GPU 必须改 engine 或复制整个仓库 | 新模型只出 model 插件+ModelSpec 描述；新 GPU 只出 backend 插件；外部仓库按 07 只依赖安装头+共享库；验收含“仅换子插件”测试 |
| 兼容旧单体 qwen4 插件 | 迁移期同时存在单体插件与新三件套，显存/服务冲突 | 阶段开关/互斥：同一 v-kernel 不同时启用新旧 engine；旧单体降级 legacy 诊断；迁移完成前默认单一路径 |

---

## 8. 迁移计划与验收

### 8.1 阶段

- **P0（设计，本批）**：本文与 07 定稿；冻结角色/所有权矩阵、primary group 约束、`ModelPluginApi`/`BackendApiV1` 草案；Clevis owner 评审 bundle/v-kernel role 字段与 manifest direct 语法。
- **P1（库与接口纯 C ABI）**：`shallow-infra-memory` 独立共享库 + 纯 C 头（07 §8）；`ModelSpec`/层图/状态布局/量化布局 C 描述头；`BackendApiV1`（复用/扩展现有 `gfx906_memory_abi.h` 与 kernel 函数表）；host-mock 单测，不改变当前默认推理。
- **P2（硬件子插件化）**：把 `shallow-infra-backend-hip-gfx906` 从 probe-only 改为导出 `BackendApiV1`/IMemoryBackend/kernel 表的 native direct 子插件；engine 通过 backend 表执行 GPU 初始化/拷贝/kernel，移除对 `gpu_create_hip` 具体实现的编译期硬绑定（保留兼容适配层）；验证 W1–W5 等现有 GPU 单测/基线。
- **P3（模型子插件化）**：将 Qwen4 preset（ModelSpec/层图/状态布局/量化布局/预测器元数据/可选 CPU ref）移入模型子插件，engine 只依赖通用动态描述/执行计划；新模型（另一 preset/测试模型）在不改 engine/内存库条件下加载通过最小推理/CPU ref 对拍。
- **P4（engine-primary 编排 + primary group）**：主 engine 插件统一持有 VramManager/物理页池/页表/segment 表/调度器/事件流；bundle/v-kernel 编排 engine+model+backend 同进程 direct；移除 qwen4 单体默认路径；接入 03/02 连续执行与预测预取、01/05 状态页表。
- **P5（收尾）**：旧单体插件/legacy RPC 路径清理或仅保留诊断；外部仓库仅链接库的打包发布验证；独立审核/PR。

### 8.2 验收硬门（摘要，具体命令见 06 及后续补充）

1. **单实例所有权**：同一 primary group 只存在 1 个 VramManager/页池/段表；测试/日志统计 `VramManager::init` 次数=1；model/backend 二进制无 `VramManager::init`/私有显存池初始化符号；显存统计由 engine 统一报告。
2. **可替换性**：
   - 新模型插件：只新增/替换 model 插件（不改 engine/内存库源码）即可完成加载、层图/状态/量化描述校验与 CPU ref/最小推理对拍；
   - 新 GPU/后端（可用 mock/不同配置后端）：只替换 backend 插件即可通过 `BackendApiV1` 探测/内存/kernel 接口测试，engine/模型/内存库不变；
   - 外部模型/GPU 仓库构建仅使用安装头+共享库，不访问/vendor 本仓库源码（07 §10.2 门）。
3. **直连与执行域**：engine↔model、engine↔backend 热路径 `HostApi.invoke`/bincode 计数 delta=0；model/backend 若被路由到 Group/worker/Process/Wasm → 启动失败（负例测试）；direct 校验失败（签名/hash/ABI/symbol/import）→ 不发布 engine/句柄。
4. **生命周期/事务**：任一子插件失败→engine 不发布且无残留线程/映射/显存；model reload（兼容/不兼容两种）、backend reload、engine reload、unload with active call 均按 §6 行为（stale/BUSY/ResidentRetired）；无 UAF/死锁；VRAM 回基线、KFD=0、:8080 free、events 不泄漏。
5. **语义/质量**：拆分前后 Qwen4 输出 ids/text 与基线一致（或用户接受范围）；模型 CPU ref 与 GPU/legacy 对拍通过；连续执行/预测预取/同步指标不因插件拆分回退（04/06 门继续生效）。
6. **安全/审计**：bundle/v-kernel/manifest 明确记录三角色、版本、artifact hash、direct link 授权与 signer；Process/Wasm/worker 禁止 direct；无隐式父子关系/暗门。

---

## 9. 开放问题

1. **Clevis role/primary group 表达**：在现有 manifest 中是新增 `role engine-primary|model|backend` 字段、bundle 内约定，还是用 `provide` capability/path 约定？需要 Clevis manifest/runtime owner 定稿；不得发明隐藏父子生命周期。
2. **“primary group”实现载体**：是 1 个 v-kernel 即 1 个 primary group，还是允许单 v-kernel 多 group（多 GPU/多模型）？多 group 需要显式 group id 与独立 engine/VramManager，避免默认共享显存账。
3. **ModelPluginApi 的描述粒度**：层图/算子是完全声明式（engine 解释执行）还是允许模型插件提供“图编译/计划回调”（仍不分配显存）；预测器元数据是否包含小型权重 sidecar 的文件/布局引用，谁加载到 CPU/GPU（建议 engine 管显存；CPU sidecar 可由模型或 engine 加载但需归属明确）。
4. **BackendApiV1 kernel 表粒度**：按 op/quant/shape 动态查询+加载（本设计）还是启动一次性静态表；kernel 编译/缓存由 backend 内部负责是否允许在 `kernel_load` 时分配临时/持久显存（若允许须经 engine 的 alloc 接口/lease，不直连）。
5. **内存共享库与 backend 库关系**：`IMemoryBackend` 是独立共享库（如 HIP 后端库）还是 backend 插件内嵌；Clevis 校验是否覆盖被 dlopen 的独立库（07 多资产校验问题）；首版可把 memory 实现静态链入 wrapper/backend 以减少多资产，但长期共享需版本化 ABI。
6. **多设备/多 GPU**：engine-primary 是 per-device 还是 per-process？若一进程多 GPU，是多 primary group/多 engine 实例还是 engine 管理多后端上下文（影响单 VramManager 约束的表述与 device id 路由）。
7. **热重载边界**：是否支持 model/backend 热重载（本稿给出代际规则）还是首版禁止、只支持整 primary group 重启；需用户确认以简化 P0 生命周期实现。
8. **旧单体 qwen4 插件迁移退出时点**：新三件套与旧插件并行切换策略、旧 RPC API 是否保留兼容 facade、既有 `plugin.clevis` 是否在 P4 重写或新增。
9. **Tokenizer/资源文件归属**：Tokenizer 是模型插件附带、engine 通用服务还是独立资源插件；模型权重文件路径/manifest 由谁解析（建议 engine 拥有加载，模型提供逻辑 tensor/布局映射）。
10. **Windows/macOS 动态库**：backend 插件导出符号可见性/调用约定与 Linux 差异（参考 Clevis `doc/windows-support.md`）；是否首版 Linux 优先。
---

## 10. 实现落点（2026-12-28 拆分首版）

本次已把旧的 `shallow-infra-qwen4-core` 单体插件拆成三插件 + 通用 engine core 共享库：

| 组件 | 目录 | 产物 / ABI | 所有权 |
|---|---|---|---|
| 通用 engine 核心 | `engine/`（去掉 `qwen4*`） | `engine/build_engine_core.sh` → `build/engine/libshallow_infra_engine_core.so` | `EngineRuntime`、`VramManager` legacy 兼容对象、session/expert/page/scheduler；链接 `libshallow_infra_memory.so.0` 与 per-card MI50 backend plugin |
| engine 插件 | `plugins/shallow-infra-engine/` | `libclevis_shallow_infra_engine.so`，服务 `/shallow-infra/engine` | 进程内唯一 engine 实例；`dlopen` model 插件走 `si_model_qwen4_*` 纯 C ABI；通过 backend plugin 绑定 `card=<n>` |
| Qwen4 模型插件 | `plugins/shallow-infra-model-qwen4/`（`cpp/model/qwen4*`） | `libclevis_shallow_infra_model_qwen4.so`；`model_qwen4_api.h` 导出 `si_model_qwen4_*` | 只拥有 GGUF/Tokenizer/Qwen4Engine/层图/状态/量化描述；接收 engine 传入的 opaque `EngineRuntime*`，不构造 runtime、不碰 memory/backend |
| MI50 每卡后端插件 | `plugins/shallow-infra-backend-mi50/`（原 `...-hip-gfx906`） | `libclevis_shallow_infra_backend_mi50.so`；编译内置全部 `gfx906_*.cpp`，导出 `si_hip_gfx906_*` + `si_mi50_card_*`；`card=<n>`/`SI_MI50_CARD_INDEX` | 每物理卡一个插件实例，拥有 raw device/copy/event/kernel C ABI；不链接 memory、不做逻辑页/驱逐策略 |

`bundle.clevis` 已改为列出上述三个插件；CPU-only 合同门禁为
`plugins/shallow-infra-engine/tests/run_split_contract.sh`（构建四件产物、检查 manifest/NEEDED 边界、
dlopen 三插件、模型插件不构造 EngineRuntime/VramManager、后端不嵌入 memory）。
