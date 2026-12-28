# Clevis 可信直连动态库（Direct ABI）与显存服务打包设计

- 状态：**设计稿 v1（2026-12-28）**
- 适用仓库：Clevis（当前基线 `/home/wpp/nexus/clevis` `1b65220`；下称 Clevis）与 Shallow Infra（`main@a1625bc`）
- 负责人：架构文档协调线（`/home/wpp/si-wt/arch-docs` · `gpu/design-arch-docs`）
- 关联文档：`00_ARCH_PRINCIPLES_AND_CURRENT_GAP.md`、`07` 与 `08_ENGINE_MODEL_BACKEND_PLUGIN_LAYOUT.md` 配套；显存库/页表设计见 `01`/`05`。
- 目标一句话：**Clevis 在插件加载/准入期一次性完成签名、哈希、ABI、接口版本与信任校验后，向同一进程内的可信 NativeBackend 调用方发放纯 C ABI 函数表/动态库符号句柄；热路径直接函数指针调用，不再经过 `HostApi.invoke`、路由、授权检查或 bincode 编解码。** 显存管理优先做成独立共享库 + 可选 Clevis direct wrapper，绝不把热路径塞进 Clevis RPC。

---

## 1. 目标与非目标

### 1.1 目标

1. **加载期一次性校验（load-time gate）**：插件加载/准入时由 Clevis 校验可执行产物 SHA-256、Ed25519 签名（按 trust policy/trust store）、`PluginDescriptor` 大小/ABI/API 范围/id/version/interface hash/state schema/artifact hash、direct ABI 版本、导出符号与函数表边界、manifest 声明与 import/provide 关系；通过后缓存校验结果与绑定，热路径不再重复校验。
2. **纯 C ABI 直连**：插件导出固定符号（如 `clevis_plugin_direct_v1`）返回 `const ClevisDirectApi*` 函数表；所有跨库类型为 `#[repr(C)]`/C 固定宽度整数、`ptr+len`、opaque handle，不依赖 Rust ABI、C++ STL/异常/虚表跨库；字段带 `size`/`abi_version`/`interface_hash` 等可校验元数据，append-only 扩展。
3. **热路径绕过 Clevis 调用栈**：通过校验后，调用方持有 `DirectServiceHandle` 直接调用函数指针；不构造 `RpcRequest`、不 bincode 编解码、不查路由表、不做 per-call 授权/代际检查、不经过 `lease.generation.invoke` 的通用实例池锁（除非具体函数语义需要）。
4. **信任范围严格限定**：只允许**同进程 NativeBackend** 的可信插件/受信宿主代码直连；`ProcessBackend`、`plugin-bridge`/`clevis-worker` 分组远程执行一律禁止直连（manifest 声明直接失败；runtime 发现 remote/group 目标拒绝发布 direct handle）。
5. **生命周期安全**：direct 句柄绑定 `(plugin_id, generation_id, interface_hash, direct_abi_version, process_instance)`；reload 产生新 generation，旧句柄在 retire/drain 期间行为明确（可继续完成或返回 retired，不 UAF）；dlclose 只在所有 generation/句柄/库缓存强引用归零后 best-effort 执行；显存租约/页表/segment table 代际与插件代际解耦但联动失效。
6. **HostServices 直接注入**：加载期向 direct 插件注入 versioned `HostServices` 纯 C 表（日志/错误上报/计数器/宿主上下文），不要求热路径回调 `HostApi.invoke`；回调重入/线程/锁规则显式定义。
7. **显存管理独立共享库打包**：`shallow-infra-memory` 以稳定 ABI 共享库 + 安装头文件 + CMake/pkg-config 包分发；外部模型/GPU 仓库只链接库即可，不引入 Shallow Infra 整仓、不依赖 Clevis runtime；提供可选 Clevis direct wrapper 插件用于发现/校验/生命周期，热路径仍是纯 C 直连函数表，不是 Clevis RPC。

### 1.2 非目标

- 不把 direct ABI 开放给 `ProcessBackend`/Wasm/**worker 内插件**；不跨进程传递裸函数指针/device pointer；不通过直连绕过签名与准入。
- 不改变 NativeBackend “完全信任、无逐操作沙箱”的既有定位（`doc/clevis-design.md:232-234,985-998`），直连不是安全沙箱，只是校验完整性与调用开销优化；不承诺不可信代码隔离。
- 不替换现有 `HostApi`/`PluginApi` 通用 RPC 路径；通用/低频/跨进程/需要逐调用授权语义的接口继续走 HostApi。
- 不把显存管理实现为 Clevis RPC service 或 plugin-bridge worker 服务；不要求外部仓库 vendor 整个 Shallow Infra 源码树。
- 不一次性重构全部插件；先在显存库/engine-model-backend 边界落地，其他热点按清单逐步引入（见 §8）。

---

## 2. 现状与差距（file:line 证据）

### 2.1 Clevis 后端与加载路径

| 现状 | 证据（Clevis `1b65220` / Shallow Infra `a1625bc`） | 差距 |
|---|---|---|
| 后端类型与信任定位 | `crates/runtime/clevis-core/src/backend.rs:13-34` `BackendKind::{Native,Process,Wasm}`；`:37-41` `runtime_supported()` 仅 Native；`:51-69` `PluginBackendInfo` 称 Native `isolation: "none (trusted native code)"`、Process/Wasm 运行时尚不可用 | 无 direct/trusted 动态库类型/声明；direct 必须限定 Native 且显式 reject Process/Wasm/worker |
| Native 加载只做 artifact 哈希 + descriptor/ABI 检查 | `crates/runtime/clevis-core/src/loader.rs:224-292` `NativeLoader::load`：`:232-234` 计算 `artifact_hash_hex`，`:242-270` 取 `clevis_plugin_entry`、校验 ABI、`validate_library`；`:337-390` 核对 id/version/interface_hash/state_schema/layer；`:444-501` `validate_descriptor` 核对 descriptor_size/ABI/api 范围/embedded artifact hash | 核心 loader 未内置签名校验，而是宿主/准入侧另行调用 `clevis_trust::verify_library`（见下）；direct 需要“加载期单入口统一校验”并防止绕过 |
| 签名/哈希校验分散在宿主/控制面/vkernel | `crates/foundation/clevis-trust/src/lib.rs:363-412` `verify_library`（Ed25519、Strict 无签名拒绝、artifact hash 上报）；调用点：`crates/runtime/clevis-core/src/vkernel/lifecycle.rs:737,821`、`crates/app/clevis-host/src/control/install.rs:63`、`crates/app/clevis-host/src/system/mod.rs:312`、`crates/runtime/clevis-core/src/kernel/services.rs:258` 等 | 准入/加载/运行多处分散；direct handle 发布前必须确保同一 generation 已通过全部校验；避免某路径只调 `NativeLoader::load` 未经签名即拿到 direct 表 |
| 每次跨插件调用走 HostApi + bincode | `plugins/common/cpp/clevis_plugin.hpp:97-175` `HostApi`（v11，33 回调，`invoke` 在偏移 8）；`crates/runtime/clevis-core/src/loader.rs:49-64` `PluginInstance::invoke` 先 `encode_request` 调用 `api.invoke` 再 `decode_response`；`crates/runtime/clevis-core/src/host_api/invoke.rs:1-70` `host_invoke` 解码 `RpcRequest`→`runtime.invoke`→编码 `RpcResponse`；`crates/runtime/clevis-core/src/runtime/invoke.rs:22-36` 每调用 `allows` + `authorize_interface` + `acquire` + lease | 即使同进程 NativeBackend 插件间热点调用也承担 bincode/路由/授权/RPC 开销；需要 direct 函数表绕过 |
| 路由/授权/租约在通用调用点 | `crates/runtime/clevis-core/src/runtime/invoke.rs:22-36`；`crates/runtime/clevis-core/src/runtime/routing.rs` route/authorization；`crates/runtime/clevis-core/src/runtime/mod.rs:306-330` `with_instance` 每调用 checkout 实例池 lease | direct 授权在加载/准入期完成并记入 direct link registry；热路径不做 per-call 授权/实例池锁（除非 direct API 明确需要并发实例） |
| Process/plugin-bridge/worker 路径 | `crates/runtime/clevis-core/src/runtime/lifecycle.rs:241-289`：`ExecutionTarget::Group` 走 `BridgeClient` 远端加载/调用，`Local` 才走 `NativeLoader::load`；`crates/foundation/clevis-bridge-protocol/src/lib.rs:10-16,38-66` 协议全部 bincode、`ExecutionTarget::Local/Group`；`crates/runtime/clevis-core/src/host_api/bridge.rs:1-75` `host_bridge_call` 只允许 system `plugin-bridge` 重放 worker HostApi；`crates/app/clevis-worker/src/unix.rs:1-8,380-560` worker 通过 Unix socket 隧道 HostApi | 必须禁止 remote/group 的 direct export/import；worker 内即使 dlopen 原生 cdylib 也不得发布 direct vtable；ProcessBackend 仅可继续 HostApi/bridge |
| Manifest 无 direct/trusted 声明 | `crates/foundation/clevis-manifest/src/lib.rs:46-70` `Manifest`/`PluginMeta`（id/version/description/mount/layer/requires/state_schema/priority/concurrency/backend/build_backend/artifact）；`crates/foundation/clevis-manifest/src/parse.rs:74-218` 解析 `plugin/layer/requires/mount/state/priority/concurrency/backend/build/artifact`；`crates/foundation/clevis-manifest/src/validate.rs:59-65` 仅允许 backend native/process/wasm；`layer.rs:1-35` 仅 v-kernel/kernel-public/kernel-internal | 缺少 direct 导出/导入、trust 要求、direct ABI 版本/符号、依赖 artifact 校验声明，需要新增解析/校验与 hash 纳入 interface hash |
| LibraryCache/unload 语义可复用 | `crates/runtime/clevis-core/src/library_cache.rs:13-26,44-118` 以 `(artifact_sha256, abi_version, target)` 共享 `Arc<LibraryEntry>`，弱引用缓存，强引用归零才 `dlclose`；`loader.rs:35-47` `PluginInstance` 持 `Arc<LibraryEntry>`；`runtime/mod.rs:102-114,228-269` Generation Local/Remote 与 `with_instance` | direct 句柄/consumer lease 需成为 library 强引用链的一部分；reload/unload 要与 generation drain、direct handle refcount 联动，避免 dlclose 后调用悬空函数指针 |
| 原生插件文档已确认信任模型与 best-effort unload | `doc/clevis-design.md:201,232-234,566,895,985-998,1046-1060,1155`：NativeBackend 完全信任、不做逐操作检查、best-effort unload；Process/Wasm 才能强制能力；C ABI descriptor/vtable 设计 | direct ABI 是信任模型内加速，需在文档/清单/UI 明示“仅可信原生同进程”；不改变 Native 不可可靠强制卸载的事实（不配合时进入 ResidentRetired） |

### 2.2 Shallow Infra 显存库现状

| 现状 | 证据（Shallow Infra `a1625bc`） | 差距/方向 |
|---|---|---|
| 已是模型/后端无关静态库，直接调用零 RPC | `memory/README.md`：`libshallow_infra_memory.a`、`VramManager`、消费方“same archive, in-process direct calls, zero RPC”；`memory/build_memory.sh` 仅编 `memory/src/*.cpp` 为 `.a`；`memory/include/shallow_infra/memory/backend.hpp:15-65` 抽象 `IMemoryBackend`（device alloc/free/mem_info、host staging、H2D/D2H/D2D/memset、stream/event） | 静态 `.a` + C++ ABI 不适合作跨仓库稳定二进制分发；需要稳定纯 C ABI 共享库 + 安装头 + 包配置；外部仓库无需 vendor 源码 |
| C++ API 非纯 C ABI | `memory/include/shallow_infra/memory/vram_manager.hpp:35-120` `class VramManager`（`init_from_layout`、`alloc/alloc_slot/retain/release/release_after/poll_reap`、`activate/deactivate/pin/unpin`、`begin_load/spill`、`commit_speculative/rollback_speculative`、`lease_info/lease_valid/refcount/generation/stats`，注释 `:35` control-plane only NOT thread-safe unless noted）；`types.hpp:87-197` `PoolSpec/StateLayout/Lease/ResidencyState/HostBacking` | 需定义稳定 C ABI wrapper（opaque context/lease/event 整数/固定宽类型/status 码），内部继续用 C++ `VramManager`；不要跨库传 `std::function`/`std::vector`/异常 |
| 物理后端通过 C 工厂导出，但含 HIP 的具体库与策略混在 plugin 构建 | `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory_abi.h:1-70` 冻结 C ABI：`si_hip_gfx906_memory_backend()`、rem alloc/free/info、host alloc/free、h2d/d2h/d2d/memset、stream/event；`gfx906_memory.cpp` 实现 `IMemoryBackend`；`plugins/shallow-infra-qwen4-core/build_clevis_plugin.sh` 将 `memory/src/*.cpp` 静态编译进 qwen4 插件 `.so`（`MEM_OBJS`），且引擎对象与 memory 对象同库 | 拆分稳定共享库 + 独立 backend 共享库；qwen4 插件/外部模型改链接共享库（或受校验的 wrapper），不重复静态编译 memory 源码；`gfx906_memory_abi.h` 可作为 backend C ABI 基础，但需明确版本/所有权/错误码/线程语义 |
| 已有显存/lease/generation 语义可复用 | `memory/include/shallow_infra/memory/vram_manager.hpp:59-120`：lease/generation、`release_after(lease,fence_event)`、`poll_reap(event_ready)`、`activate/deactivate/pin/unpin`、`begin_load/begin_spill`、`commit_speculative/rollback_speculative`；`types.hpp:134-150` `Lease` 含 `generation`、ptr、owner/purpose/session | direct C ABI 应直接暴露这些能力，保留 generation/lease/fence 语义；句柄不得无限寿命，卸载/reload/会话结束时必须 drain/reap |
| 当前热点跨插件仍需 RPC | 若外部/模型插件通过 Clevis 调显存插件，则每次调用走 `HostApi.invoke`/bincode/路由/授权（见 §2.1）；仅 qwen4 在进程内直接链接 memory 对象才避开 | 目标：显存库直接链接或 Clevis direct wrapper 导出纯 C 表，加载期校验一次，热路径零 Clevis RPC |

---

## 3. 纯 C ABI Direct Contract 设计

### 3.1 信任等级与适用域

| trust level | 允许 backend | 允许执行目标 | 校验要求 | 说明 |
|---|---|---|---|---|
| `trusted-native`（direct 唯一允许） | `native` | 同进程 Local（与 engine/host 同进程；后续可扩展到同一 primary engine process group 内的模型/设备子插件，见 08） | manifest `direct` 声明 + artifact SHA-256 + Ed25519 签名（Strict 或 system 受管路径策略）+ descriptor/ABI/interface hash + direct ABI 校验 + import/provide 授权 | 用户显式声明的可信插件；NativeBackend 已共享地址空间，直连不新增隔离边界，但必须保留准入完整性记录 |
| 普通 Native 插件（未声明 direct） | `native` | 同进程 | 现状加载校验（签名由准入路径） | 继续 HostApi invoke；不发放 direct 表 |
| Process / Wasm / worker 分组 / plugin-bridge | process/wasm/remote | 跨进程/worker | **禁止** direct | manifest 校验失败；runtime 若 `is_remote`/`remote_group`/`ExecutionTarget::Group` 直接返回 `NOT_SUPPORTED`；worker 拒绝加载/发布 direct 符号（即使其内部 dlopen 了 cdylib） |

> 重要：NativeBackend 已可执行任意原生代码（`doc/clevis-design.md:232-234,985-998`），所以 per-call 授权在 Native 内不是安全边界；但 direct 仍必须要求 manifest 显式声明 + 加载期完整性校验 + 同进程约束，避免把“默认信任”误用为“默认直连”。

### 3.2 Descriptor 与函数表（建议布局）

所有结构 `#[repr(C)]`，固定宽度整数，指针+长度，opaque handle；字段带 size/version 以支持 append-only 兼容。符号建议：

```c
/* 由直接插件导出 */
const ClevisDirectDescriptor* clevis_plugin_direct_v1(void);
```

```c
typedef struct ClevisDirectDescriptor {
    uint32_t struct_size;          // sizeof(ClevisDirectDescriptor)
    uint32_t direct_abi_version;   // 1
    uint64_t interface_hash;       // 必须等于 manifest 计算的 interface hash
    uint8_t  artifact_hash[32];    // 可选嵌入；若非零须等于加载器计算 SHA-256
    const uint8_t* plugin_id_ptr;  // UTF-8
    size_t plugin_id_len;
    const uint8_t* version_ptr;
    size_t version_len;
    uint64_t capabilities;         // bitmask: THREAD_SAFE / REENTRANT / HOST_SERVICES_REQUIRED ...
    uint32_t service_count;
    const ClevisDirectService* services; // {service_path, api_version, vtable_ptr, vtable_size}
    uint32_t host_services_abi;    // 要求的最低 HostServices ABI 版本；0=不需要
    uint32_t reserved;
} ClevisDirectDescriptor;

typedef struct ClevisDirectService {
    uint32_t struct_size;
    uint32_t api_version;          // 服务接口版本（与 manifest import/provide 对齐）
    const uint8_t* path_ptr;       // e.g. "/shallow-infra/memory"
    size_t path_len;
    const void* vtable;            // 指向纯 C 函数表（按服务类型定义）
    size_t vtable_size;
    uint64_t capabilities;
} ClevisDirectService;
```

- **函数表**：每个服务定义独立纯 C 头文件（如 `shallow_infra_memory_direct.h`），表首为 `uint32_t struct_size; uint32_t abi_version;`，其后为函数指针；新增函数只能追加并提升 minor/abi 版本，旧调用方按 `struct_size` 检查；函数不得抛异常/panic 跨边界。
- **实例/上下文**：`create(HostServices*, config_ptr, config_len, out_ctx)` 返回 opaque `void*`；`destroy(ctx)`；表函数显式接收 `ctx` 或要求 ctx 线程安全由实现声明；不得返回库内部可变全局指针。
- **HostServices**（宿主注入，见 §5）：

```c
typedef struct ClevisHostServices {
    uint32_t struct_size;
    uint32_t abi_version;
    void* host_ctx;
    uint64_t plugin_generation;
    const uint8_t* plugin_id_ptr; size_t plugin_id_len;
    void (*log)(void* host_ctx, int level, const uint8_t* msg, size_t len);
    void (*metric_add)(void* host_ctx, const uint8_t* name, size_t name_len, int64_t delta);
    void (*report_error)(void* host_ctx, int32_t status, const uint8_t* msg, size_t len);
    /* 低频/初始化控制面；热路径不得强制调用 */
} ClevisHostServices;
```

### 3.3 显存服务 Direct API（建议最小面）

以现有 `memory/include/shallow_infra/memory/vram_manager.hpp` 能力为基准，C ABI 表可按资源域拆分（避免一个巨型表），核心语义：

- **Context/Pool**：`context_create/ destroy`（注入 HostServices + 预算/StateLayout 描述）、`pool_create/destroy`/`init_from_layout`、`stats_snapshot`。
- **Lease**：`alloc/alloc_slot/retain/release/release_after(lease, fence_event)`、`poll_reap(event_ready_fn/opaque)`、`activate/deactivate`、`pin/unpin`、`begin_load/begin_spill`、`commit_speculative/rollback_speculative`、`lease_info/lease_valid/refcount/generation`。
- **物理后端**：`memory_backend_create` 返回 `IMemoryBackend` 风格 C 表或由设备插件提供独立 C 表；`device_alloc/free/memory_info/host_alloc/free/h2d/d2h/d2d/memset/stream_*/event_*`（对齐 `gfx906_memory_abi.h`）。
- **错误码固定**：`SI_MEMORY_OK=0`、`INVALID_ARG`、`NOT_FOUND`、`PERMISSION_DENIED`、`UNSUPPORTED_VERSION`、`STALE_GENERATION/LEASE`、`BUSY`、`OOM`、`DEVICE_ERROR`、`INTERNAL`；不返回 errno 猜测；错误详情通过 HostServices/log 或可选 `last_error` 固定缓冲（不得要求调用方走 RPC）。
- **所有权**：函数表/静态 descriptor 归插件库；`ctx`/pool/lease/stream/event 归 context 管理；调用方不释放库内指针；`release_after` 使用设备 event/fence 保证异步回收；跨库不得传宿主私有结构。

---

## 4. Manifest 声明与校验规则

### 4.1 建议新增语法（向后兼容；仅为设计，未实现）

```text
plugin shallow-infra-memory-direct 0.1.0
description Trusted direct wrapper for shallow-infra-memory
layer v-kernel
backend native
artifact libshallow_infra_memory_direct.so

# 导出 direct 服务：路径、接口版本、direct ABI 版本、信任等级、导出符号、依赖 artifact 哈希
direct provide /shallow-infra/memory 1 abi 1 trust trusted-native symbol clevis_plugin_direct_v1 {
  asset sha256 <hex> path libshallow_infra_memory.so.1
}

provide /shallow-infra/memory 1 {
  description Shallow Infra memory direct ABI
  rpc stats(bytes) -> bytes   # 低频 generic 回退接口可选
}
```

```text
plugin shallow-infra-qwen4-core 0.1.0
description Qwen4 model/engine plugin
backend native
# 声明只直连同进程可信动态库；required 缺失则加载失败，optional 可回退 HostApi
direct import /shallow-infra/memory 1 abi 1 trust trusted-native from shallow-infra-memory-direct required
```

- 语法可最终由 Clevis manifest owner 定稿；核心字段不可省：**path、api_version、direct_abi_version、trust=trusted-native、symbol、required/optional**；导出侧还需声明依赖资产（若 wrapper dlopen 子库）的 SHA-256 或直接把子库静态链入 wrapper 使 Clevis 校验整包。
- `interface_hash` 计算必须纳入 direct 导出/导入声明（`clevis-manifest/src/hash.rs` 当前 FNV64 覆盖 provides/imports methods；扩展需稳定序列化字段，避免老 manifest 变化）。
- 解析/校验（`clevis-manifest/src/parse.rs`、`validate.rs`）新增规则：
  1. 现有 `backend` 必须为 `native`；`direct` 声明遇 `process`/`wasm` 直接 `ManifestError::Invalid`。
  2. 仅允许 `layer` 为允许受信层的插件（至少 `v-kernel`；是否允许 `kernel-public/internal` 由 Clevis 安全 owner 定夺，默认仅 v-kernel 或显式白名单）。
  3. 导出与导入路径必须在对应 `provide`/`import` 中存在且版本匹配；import 必须声明 required/optional；同插件不得 import 自己的 direct 服务造成循环。
  4. 任何 direct 声明进入 manifest 冻结字段；运行期不得通过 config/env 动态开启（防止未声明接口被直连）。
  5. worker/plugin-bridge/Group 策略校验：`direct` 插件若被 ExecutionPolicy 路由到 `group:*`，加载期返回错误 `DIRECT_REQUIRES_LOCAL_NATIVE`；不得静默降级为 worker HostApi（除非 import 标记 optional 且策略显式允许 fallback，须审计）。

---

## 5. 加载期校验与 Direct Registry

建议在 Clevis core 新增统一 `DirectLoader`/`DirectRegistry`（Rust 侧），所有 direct 句柄必须经其发放：

1. **输入**：解析后的 `Manifest`、插件 artifact 路径、`PluginSpec`、`TrustStore`、`TrustMode`、是否系统插件、目标 generation_id。
2. **一次性校验顺序（fail-closed）**：
   - 校验 manifest 结构/哈希，确认 direct provide/import 声明合法且 backend=native、非 remote/group。
   - 读取 artifact 字节并计算 SHA-256；与 manifest/安装记录/artifact_hash 比对（复用 `clevis_trust::artifact_hash_hex`/`verify_library` 语义）。
   - 签名校验：按 `TrustMode` 与 trust store 验证 Ed25519 签名；Strict 下普通插件无签名/坏签名必须失败；系统受管插件按现有 system 规则校验（`verify_library(..., is_system=true)` 语义，但必须与 direct 准入点统一记录，不得仅靠路径信任）。
   - 若有 `asset` 依赖（wrapper dlopen 的内存共享库等）：逐个计算哈希并比对 manifest 声明；校验失败不加载/不发布任何 direct 表；加载后记录实际 loaded artifact hash 防路径替换（参考 worker `unix.rs:380-431` 的 inode/hash 一致性思路）。
   - 复用现有 descriptor 校验：size/ABI/api_min/api_max/id/version/interface_hash/state_schema/embedded artifact hash（`loader.rs:444-501`）。
   - 解析 `clevis_plugin_direct_v1` 符号（`dlsym`/`libloading::Symbol`），校验 callback 返回非空指针、`struct_size >= 最低要求`、`direct_abi_version` 精确匹配、`interface_hash` 匹配、plugin_id/version 匹配、`service_count`/路径/版本/表大小合法、每个函数指针非空、`HostServices` 要求受支持。
   - 核对 import/provide 配对：调用方 manifest 的 direct import 必须匹配目标插件 direct provide 的 path/api_version/abi；grant/挂载权限在准入时记录；required import 缺失即失败。
   - 检查 `plugin-bridge`/worker 目标、`ExecutionTarget::Group`、`BackendKind!=Native`：立即返回 `NotSupported`/`Policy`，绝不发布 direct handle。
3. **发布**：生成 `DirectServiceHandle`（进程内 opaque id/结构），写入 `DirectRegistry`，键 `(caller_plugin_id, service_path, target_plugin_id, target_generation_id)`；同时登记审计事件（plugin id、generation、artifact hash、signer、interface hash、direct abi、import path、time）。句柄持有 `Arc<LibraryEntry>`/generation strong reference 与 consumer refcount。
4. **热路径查询**：仅从 registry 一次取 handle/函数表指针（加载/激活期完成）；之后调用直接走 `ClevisDirectService.vtable` 函数指针。**禁止**在热路径每次查 registry、重算 hash、调 `verify_library`、bincode 或 `Runtime::invoke`。
5. **失败回退**：`required` direct import 校验失败 → 加载失败（不静默走 RPC）；`optional` 可退回 HostApi 通用接口，但必须在 stats/审计标 `direct_fallback=true` 并受显式配置许可（默认即使 optional 也 fail-closed，需策略开启 fallback）。

---

## 6. 授权、HostServices 与调用语义

### 6.1 授权语义

- 通用 HostApi 的 per-call `allows/authorize_interface`（`runtime/invoke.rs:22-36`）对 direct 热路径不再执行；授权收敛为**准入期一次性 direct link 授权**：manifest import+provide 匹配 + 调用方/目标同进程 native 可信 + grant/mount 策略（若有）+ 加载期完整校验。
- NativeBackend 下插件本身可任意系统调用/内存访问（`doc/clevis-design.md:232-234,985-998`），所以 direct 不能也不声称提供 per-call 能力隔离；若需要能力隔离必须用 Process/Wasm backend，且这些 backend 不提供 direct。
- 审计要求：direct link 建立/断开、generation swap、reload/unload、fallback 必须产生 Clevis 审计记录（加载期一次，不增加热路径开销）。

### 6.2 HostServices 直接注入

- 由宿主在 `create` 时把 `ClevisHostServices` 表传给 direct 插件；表内存归宿主/ generation 所有，生命周期 ≥ 插件 generation；插件不得缓存后跨 generation 使用。
- 只放低频/非热路径能力：错误上报、日志、计数器/指标、generation/plugin 元数据；热路径统计尽量写共享原子计数器/设备侧计数器，token/批边界汇总，不得每次调用 `log()` 触发锁或 RPC。
- 回调规则：宿主回调不得在持内部锁时重入插件；插件不得在 `HostServices` 回调里调用 `HostApi.invoke` 形成同步环（除非该 op 明确声明可重入）；回调必须 `catch_unwind`/no-unwind 跨 C ABI。

---

## 7. 生命周期、句柄、错误码与线程安全

### 7.1 生命周期状态与句柄

```text
Load -> Verify(manifest/hash/signature/descriptor/direct symbol/assets/import) -> Publish(generation)
  -> Active（热路径直接调用）
  -> Retiring/Draining（reload/unload/disable：新 lookup 拒绝，旧句柄按 consumer refcount/lease 完成）
  -> Retired（旧句柄调用返回 STALE_GENERATION；不再新增引用）
  -> Unloaded（consumer refs=0 + generation refs=0 + LibraryEntry Arc 归零才 dlclose，best-effort）
```

- **DirectServiceHandle 字段**：magic/struct_size、`process_instance_id`、`plugin_id`、`target_generation_id`、`service_path`、`api_version`、`direct_abi_version`、`interface_hash`、`vtable` 指针、`services_ctx`、`refcount`/lease。调用方可复制只读 vtable 指针使用，但**必须**在 consumer lease 有效期内调用；句柄释放/代际检查由调用方按 API 约定持有（如 memory 服务可用 `lease_id+generation` 校验；C ABI 热路径不隐式加锁）。
- **Reload**：新 generation 完整走 §5 校验后发布；旧 generation 进入 draining；registry 以新 generation 更新 lookup；已持有旧 handle 的调用方直至 release 才失效；禁止就地覆盖函数表/共享库代码（同一路径文件必须按 artifact hash 视为不同版本；LibraryCache 仅在 hash 相同时共享 dlopen）。内存服务 reload 时旧 VramManager/池/页表/lease 的处置见 08 与 07 §9：新 engine/exec 实例创建新 context；旧 lease 在 drain/GPU fence 后释放，stale lease 返回 `STALE_GENERATION`；不可让旧 context 释放后新代码解引用旧指针。
- **Unload**：NativeBackend 插件若自建线程不退出，best-effort dlclose 可能不生效（`doc/clevis-design.md:895,1046-1060`）→ generation 进入 ResidentRetired 并禁止再调用；direct handle 在 unload 后一律失效。宿主必须保证所有 direct 调用已返回（active call refcount/drain）后才允许释放 vtable 所在 library；未满足时 unload 返回 `BUSY`/标记 ResidentRetired，不强行释放。
- **代际安全**：句柄/表绑定 generation；`target_generation_id != current` 时新 lookup 失败；直接函数接收显存 `lease_id/generation` 时由显存库校验 lease 有效/generation 匹配（见 08 内存所有权）。

### 7.2 错误码（纯 C，固定数值）

建议统一 `enum ClevisDirectStatus`（与 Clevis `STATUS_*` 分离，避免误作 HostApi 返回）：

| 值 | 名称 | 语义 |
|---:|---|---|
| 0 | `OK` | 成功 |
| 1 | `INVALID_ARGUMENT` | 空指针/越界/size 不匹配/版本字段非法 |
| 2 | `NOT_FOUND` | 服务/路径/lease 不存在 |
| 3 | `PERMISSION_DENIED` | 未授权 direct link/grant 不满足/跨信任域 |
| 4 | `UNSUPPORTED_VERSION` | ABI/direct ABI/api_version/interface hash 不匹配 |
| 5 | `STALE_GENERATION` | 句柄 generation 已 retire / lease 过期 |
| 6 | `BUSY` | 仍有活跃引用/正在 drain，不能 unload/destroy |
| 7 | `OUT_OF_MEMORY` | 显存/宿主分配失败 |
| 8 | `DEVICE_ERROR` | 设备/kernel/拷贝错误（详情由错误码/设备 err buffer/HostServices 提供） |
| 9 | `NOT_SUPPORTED` | 该 backend/执行目标禁止 direct 或方法未实现 |
| 10 | `INTERNAL` | 未知内部错误；不得跨 ABI 传播 panic/exception |

- 所有错误返回必须通过返回值显式告知；错误详情写固定缓冲或 HostServices，不动态分配跨库字符串所有权；C++ wrapper 内部 `try/catch` 或 `noexcept`，Rust 侧 `catch_unwind`。
- 设备异步错误：内存/kernel 函数若启动异步任务，错误可写设备侧 err 计数/状态；由调用方在 fence/批边界读取（不得每调用同步回读）。

### 7.3 线程安全与重入

- 函数表声明 `capabilities` 标志：`DIRECT_THREAD_SAFE`（多个线程可并发调用同一函数表）、`DIRECT_REENTRANT_CALLBACKS`（HostServices 回调可重入）等；调用方按声明使用。未声明线程安全时调用方串行化，不得静默并发。
- 与现有 `VramManager` 对齐：`vram_manager.hpp:35` 明示 control-plane only NOT thread-safe unless noted；因此 direct 内存 API 明确区分：
  - **热路径**：读取 `lease.ptr`/generation/引用计数等只读或原子操作可并发无锁；设备流/事件按调用方/engine 调度器串行或显式事件依赖。
  - **控制面**（alloc/release/evict/reload/stats snapshot）：按 context 外部锁或库内部 mutex 串行；不得在持锁时调用 GPU sync 或 HostServices 回调。
- 禁止在 direct 函数内回调调用方提供的通用 RPC/HostApi.invoke；跨流依赖用显式 event/fence，host 同步只允许在 fail-closed/token 边界（与 04 硬边界一致）。

---

## 8. 显存管理作为独立共享库 + 可选 Clevis Direct Wrapper

### 8.1 打包形态

目标产物（Shallow Infra 独立版本化发布，不依赖 engine/qwen4/plugins 源码）：

```text
shallow-infra-memory/
  include/shallow_infra/memory_direct.h      # 纯 C ABI（context/lease/pool/backend）
  include/shallow_infra/memory/{types,backend,vram_manager}.hpp  # 可选 C++17 内部/高级 API
  lib/libshallow_infra_memory.so.1(.x)       # SONAME libshallow_infra_memory.so.1；C++ 实现 + 纯 C 导出
  lib/cmake/shallow_infra_memory/...         # CMake package config
  lib/pkgconfig/shallow_infra_memory.pc      # 或等价包元数据
  licenses/...
```

- **后端**仍由独立设备库提供：`libshallow_infra_hip_gfx906.so`（或未来其他 GPU 后端）导出 `si_hip_gfx906_memory_backend()` 与纯 C 物理内存/流/事件表（现有 `gfx906_memory_abi.h` 可作为 v1 基础，补版本结构/错误码/线程语义）；显存库不链接 HIP 头。
- 外部模型/GPU 仓库构建时只需 `find_package(shallow_infra_memory)` + include/link，**不需要** Shallow Infra 整仓、不编 `engine/qwen4*.cpp`、不复制 `plugins/`；C++ API 可选，长期跨编译器消费者走 `memory_direct.h`。
- qwen4 插件不再静态编译 `memory/src/*.cpp`（当前 `build_clevis_plugin.sh` 的 `MEM_OBJS` 做法改为链接共享库或通过 direct wrapper）；多份静态副本会各自维护 VramManager 状态，违反“单实例拥有显存”原则（见 08）。
- 版本策略：SONAME major；每个 C 结构带 `struct_size` + `abi_version`；新增函数只追加，删除/改义必须升 major；库启动/首次 create 时校验调用方头文件 ABI 与运行库 ABI 一致，否则返回 `UNSUPPORTED_VERSION`。

### 8.2 可选 Clevis direct wrapper

两种消费模式：

1. **直接链接模式（无 Clevis 依赖）**：外部模型/推理仓库/独立进程直接链接 `libshallow_infra_memory` + 设备后端库，按 C ABI 调用。Clevis 不参与；适合作为通用基础库分发。
2. **Clevis 可信 direct wrapper（需要 Clevis 校验/发现/生命周期时）**：
   - 新增轻量插件（建议 `shallow-infra-memory-direct`）：manifest 声明 `direct provide /shallow-infra/memory 1 abi 1 trust trusted-native symbol clevis_plugin_direct_v1`；其 `.so` 导出纯 C `ClevisDirectDescriptor`/vtable，内部转发到 `libshallow_infra_memory`（静态链入 wrapper 或 manifest 声明 asset 哈希并由 loader 校验后 dlopen；后者必须校验子库哈希，不可只验 wrapper）。推荐首版**静态链入同一 wrapper artifact**以复用 Clevis 单 artifact 哈希/签名，高阶再支持多 asset。
   - 模型/engine 插件 manifest 声明 `direct import /shallow-infra/memory 1 ... from shallow-infra-memory-direct`；Clevis 加载期校验通过后把 vtable 直接交给调用方插件；热路径调用直接进入显存库函数，不经过 `HostApi.invoke`/bincode/路由。
   - 通用低频管理接口仍可保留 `provide /shallow-infra/memory 1 { rpc stats... }` 走 HostApi 作为调试/管理/非热点回退；但显存分配/lease/激活/事件绑定等热路径必须 direct，禁止落到 RPC。
   - Clevis 不托管显存策略：wrapper 只做 ABI 导出与信任边界；VramManager/页池/页表/调度所有权归主 engine 实例（见 08）。

---

## 9. 失败模式与防护

| 失败模式 | 触发 | 防护/检测 |
|---|---|---|
| 未验签/错签名/哈希不符仍拿到 direct 表 | loader 仅做 descriptor 校验；准入路径分散 | 统一 `DirectLoader` 单入口门控：manifest+hash+签名+descriptor+direct symbol+asset；单测覆盖 unsigned/bad sig/hash mismatch；发布 handle 必须带验证记录 |
| ABI/接口版本错配 | 插件与调用方头文件/符号版本不一致 | `struct_size`+`direct_abi_version`+`api_version`+`interface_hash` 全匹配；未知/过新版本 fail-closed `UNSUPPORTED_VERSION` |
| 空/坏函数指针/越界表 | descriptor/vtable 被截断或恶意伪造 | 校验 service_count/vtable_size/每指针非空/路径 UTF-8/长度上限；dlsym 失败即拒绝 |
| worker/进程外误直连 | ExecutionPolicy 路由到 group 或插件强制 Process | manifest 校验 + runtime 检查 `is_remote`/`ExecutionTarget::Group`/backend；worker 绝不发布 direct；失败 `DIRECT_REQUIRES_LOCAL_NATIVE` |
| 热路径偷偷退化回 HostApi RPC | 调用方未缓存 vtable 或 fallback 误用 | 验收计数：direct 调用前后 `host_syncs`/HostApi invoke 计数 delta=0；无 bincode encode/decode；性能 microbench 对比；required import 缺失则加载失败 |
| reload/unload 后旧函数指针/UAF | dlclose 时仍有调用或句柄未失效 | generation + consumer refcount + `Arc<LibraryEntry>` 强引用；unload drain/`BUSY`；stale handle 返回 `STALE_GENERATION`；压测/ASAN/TSAN + 并发 reload 测试 |
| 显存 lease/页表在插件重载后悬空 | 新代码访问旧 VramManager/页表/lease | 主 engine 单实例持所有权（08）；插件 reload 不重建/不释放 engine 显存上下文；lease 带 generation，失效返回 `STALE_GENERATION`；GPU fence 后释放 |
| 外部仓库被迫 vendor 整仓/静态重复 | 只发布 `.a` 或源码，外部复制 memory 源文件 | 版本化共享库 + 安装头/CMake/pkg-config；外部仓库构建测试在无源仓目录完成；qwen4 不再静态编 memory 副本 |
| 跨 C ABI 抛异常/panic/释放方错配 | Rust panic/C++ exception/allocator 不同 | `noexcept`/`catch_unwind`；纯 C 返回码；库内分配库内释放（destroy/release）；固定缓冲详情不返回库内动态字符串 |
| 回调重入死锁/持锁回调 | HostServices 在库锁内调用 | 文档+lint/测试；回调必须无锁调用；可重入标志显式 |
| 签名与系统受管策略绕过 | 系统插件路径信任或 config 覆盖 | 统一策略检查，记录 signer/artifact hash；direct 声明不可通过 env 动态开启 |

---

## 10. 分阶段迁移与验收

### 10.1 迁移阶段

- **P0（设计/规范，本批）**：落地本文与 08；冻结 `ClevisDirectDescriptor`/`HostServices`/错误码/线程标志；冻结 memory C ABI v1 范围；Clevis 安全 owner 审核 manifest 语法与 TrustMode 策略。
- **P1（纯库与打包）**：`shallow-infra-memory` 改为可安装共享库（SONAME/CMake/pkg-config/纯 C 头）；保留静态 `.a` 兼容；外部消费 smoke 工程仅 include/link 安装目录；单测覆盖 C ABI 与 C++ API 行为一致（复用 `memory/tests/run_tests.sh` 语义）。
- **P2（Clevis Direct 机制）**：`clevis-abi` 新增 direct 结构；`clevis-manifest` 新增 direct directives 解析/校验/hash；`clevis-core` 新增 `DirectLoader`/`DirectRegistry` 并接入 `runtime/lifecycle.rs` 的 Local Native 路径；worker/Process/Group 明确拒绝；`host_api/bridge.rs` 不变；fixtures 覆盖全部负例。
- **P3（显存 direct wrapper + 首个消费者）**：发布 `shallow-infra-memory-direct` Clevis 插件（纯 C vtable）；engine/model 插件通过 direct import 获取函数表；热路径 HostApi invoke 计数归零；对比 generic RPC wrapper 的调用延迟/分配次数；保留 generic 低频管理接口。
- **P4（推广）**：其他热点组件（如连续执行 core/engine 与 model/backend 子插件，见 08）按同一机制接入；direct handle/lifecycle 压测、reload/unload、跨版本兼容矩阵；审计/UI 展示 direct 关系与信任签名。

### 10.2 验收门（建议，详细见 06/后续测试规范）

1. **完整性**：未签名（Strict）、坏签名、artifact hash 不符、embedded hash 不符、descriptor size/ABI mismatch、interface hash mismatch、direct ABI/symbol 缺失、vtable 指针越界、asset hash 不符 → 加载失败且不发布 handle；Process/Wasm/worker/group 目标 → 明确拒绝。
2. **直连生效**：一次 direct 调用序列中 `HostApi.invoke` 计数 delta=0、无 bincode 分配；相同操作 direct 调用延迟显著低于 generic invoke（给出同机微基准，不预设虚数）；功能结果与 HostApi/参考实现逐位/逐字段一致。
3. **生命周期**：reload 后新 generation 成功发布，旧句柄按规则失效/完成；旧 lease 返回 `STALE_GENERATION`；unload 在 consumer 未释放时返回 `BUSY`/ResidentRetired，不 dlclose；并发调用+reload 无 UAF/死锁/崩溃；事件/租约统计归零。
4. **所有权/线程**：多线程并发只读热路径 + 控制面串行压力测试；TSAN/ASAN（或平台等效）无竞态/越界；回调无锁重入测试；无跨库异常/panic。
5. **外部仓库独立构建**：在空目录仅用安装前缀（头文件+库+CMake/pkg-config）构建最小模型/GPU 消费程序，不访问 Shallow Infra 源码树；证明无需 vendor 整仓；链接后不引入 engine/qwen4 符号。
6. **显存**：wrapper/直接链接模式运行现有 memory 单测与 VRAM 容量烟测，VRAM 回基线、无 lease/event 泄漏；热路径零 Clevis RPC、GPU 同步边界满足 04/06 要求（不把 Clevis 校验/日志塞进每 token 路径）。

---

## 11. 开放问题

1. **Manifest 最终语法与字段**：`direct provide/import ... trust ... symbol ...` 的精确语法、是否允许 block 内多 `asset`、是否强制 `required` 默认；需 Clevis manifest/security owner 定稿并纳入 interface hash 版本迁移。
2. **系统插件签名策略**：`TrustMode::Strict` 下系统受管插件（host-managed path）是否可无签名直连，还是系统插件也必须签名；建议默认也要求签名/受管哈希记录，需用户确认。
3. **多资产校验**：wrapper dlopen 子库时 Clevis 是否扩展“manifest asset 列表 + loader 校验 + dlopen 后 inode/hash 再核对”；首版可静态链入 wrapper 规避，但共享库复用（同一 memory .so 被多 wrapper/直接链接共用）需要版本/所有权规则。
4. **direct 作用域**：是否只允许 `v-kernel` 层，还是 `kernel-public/internal` 系统插件也可导出 direct；与 08 的 engine/model/backend 主插件组关系需一并定稿。
5. **句柄暴露给谁**：只对 Clevis 同进程 native 插件发放，还是向外部直接链接 C/C++ 宿主也提供 `clevis_direct_lookup` 纯 C API；后者需决定是否引入 Clevis 运行时依赖与进程内初始化责任。
6. **内存 C ABI 范围**：是否暴露完整 VramManager 控制面（alloc/spill/commit_speculative 等）还是只暴露 engine 所需的子集 + 设备后端表；完整暴露可复用最大化，但 ABI 面大、长期兼容成本高。
7. **锁与并发粒度**：VramManager 控制面当前声明非线程安全（`vram_manager.hpp:35`）；是否在 C ABI wrapper 内部加 per-context mutex，还是要求调用方（主 engine）单线程提交；建议主 engine 单线程控制面 + 热路径无锁 lease，需确认。
8. **热重载语义**：显存/engine 插件是否支持热重载，还是 load-once + 进程重启；若支持，DirectRegistry 与 VramManager/page table/segment table 的代际/资产替换规则需进 08 细化。
9. **Windows 平台**：DLL 导出符号/调用约定/加载路径与 `open_library` 已有差异（`doc/windows-support.md`）；direct ABI 需要 Windows CI；是否首版仅 Linux 需确认。