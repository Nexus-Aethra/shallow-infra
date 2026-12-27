# GPU 统一显存管理器（VramManager）设计 — 2026-12-27

状态：**生效（冻结契约）**。适用分支 `gpu/execution-chain` 及 W1–W6 全部工作包。
关联文档：`docs/GPU_EXECUTION_PLAN_20261227.md`、`docs/GPU_WORK_CONVENTIONS_20261227.md`。
接口实现：`engine/vram_manager.hpp` / `engine/vram_manager.cpp` / `engine/vram_manager_hip.cpp`，
CPU 单测：`engine/tests/test_vram_manager.cpp`（56 checks 通过）。

## 1. 决策与硬规则

用户结论：显存管理按**“统一显存管理器”**方向执行。五条不可违反的规则：

1. **唯一物理分配点**：在 DeviceBackend / engine primary 进程内设唯一 `si::VramManager`（进程级单例）。
   只允许它（经 `VramPlatform` hooks，唯一实现 `engine/vram_manager_hip.cpp`）调用 `hipMalloc` / `hipFree`
   （以及用 `hipMemGetInfo` 查询显存）。所有插件/模块/内核/测试一律通过统一 API 申请 lease 并标注
   `owner` / `purpose` / `session_id` / `generation`，禁止各自独立物理分配。
2. **启动预分配 arena/slab 池**：启动时按 `ModelSpec`（层数、hidden、heads、KV 维度、专家数/FF、
   GDN state 尺寸……）和实测 HBM 预算（16GB 卡：总 `17163091968 B` = 15.984 GiB，可用约 **15.493 GiB**，
   由 `hipMemGetInfo` / `rocm-smi --showmeminfo vram` 现场取值；**禁止**用 `rocm-smi --showproductname`
   的 "32GB" SKU 字符串）一次性预分配池：静态权重、固定大小专家槽、QSA KV 页、GDN state 槽、
   indexer cache 段、workspace/激活、MTP tentative（以及 UploadStaging / TestScratch 兼容槽）。
   热路径只返回 `device ptr + offset + size`（`VramLease.ptr`），内核直接读写；
   **不做每 token / 每层分配，不做管理器 RPC**。
3. **控制面统一、数据面直连**：metadata / tag / 配额 / 延迟回收只在 host 侧，`alloc` / `release`
   只发生在 session 创建、页分配、专家装载等低频点；释放必须等 GPU 完成（event / fence），
   支持 `pin` / `refcount` / `generation`（复用槽位时 generation 递增，旧句柄/旧 slot_map 可用它判失效）。
4. **分配器与淘汰策略分离**：`VramManager` 管物理池 / 配额 / 生命周期 / 统计；
   `ExpertSlotManager`（W4 `ExpertCache`）/ `PageManager` / `SessionManager` 决定预取、COW、
   准入与淘汰，它们只调用 VramManager 的 lease API。
5. **跨进程插件组不做默认共享 HBM**：首版 GPU 热路径全部留在 engine 主组（单进程）。未来若跨组拆分，
   必须显式静态分区 + IPC 验证；**禁止** per-step 中央显存服务进程。

## 2. 接口（`engine/vram_manager.hpp`，冻结）

```cpp
// 平台钩子：唯一持有物理内存操作的地方（HIP 实现见 vram_manager_hip.cpp）
struct VramPlatform { void* ctx; alloc; free; query; };
VramPlatform vram_platform_hip();

// 预算计划：由 W5 启动时按 ModelSpec + hipMemGetInfo 构造
struct VramPoolSpec { name; VramPurpose purpose; VramPoolKind kind; bytes; slot_bytes; alignment; };
struct VramBudgetPlan { usable_bytes; reserve_bytes; pools; };

// 租约（控制面句柄 + 数据面指针）
struct VramLease { id; pool_index; slot_index; offset; bytes; ptr; generation; purpose; owner; session_id; };

// 进程级单例
class VramManager {
  static VramManager& instance();
  bool init(const VramBudgetPlan&, const VramPlatform&, std::string* err); // 一次性预分配所有池
  uint64_t alloc(owner, purpose, session_id, bytes, alignment=0);          // arena 子区间
  uint64_t alloc_in_pool(pool_index, owner, purpose, session_id, bytes, alignment=0);
  uint64_t alloc_slot(pool_index, owner, session_id, slot_index=-1);       // FixedSlot 单槽
  void retain(id); bool release(id); bool release_after(id, fence_event);  // refcount + fence 延迟回收
  size_t poll_reap(event_ready);  size_t reap_all();                       // token/verify-block 边界调用
  bool pin/unpin/pinned/generation/lease_info/lease_valid/refcount;
  void* pool_base(pool_index); size_t pool_bytes(pool_index); int find_pool(name);
  void stats(VramStats*);
}; // 定义见 vram_manager.hpp，调用方不得绕过它直接 hipMalloc
```

`VramPurpose`：`StaticWeights / ExpertSlotPool / QsaKvPages / GdnStateSlots / IndexerCache /
WorkspaceActivations / MtpTentative / UploadStaging / TestScratch / Custom`。
`VramOwner`：`Engine / DeviceBackend / ExpertCache / PageManager / SessionManager / QsaIndexer /
QsaAttention / Vec / Gdn / Ple / Mtp / Plugin / Test`。

### 2.1 池布局（由 W5 启动时生成，数值来自配置 + 实测）

| 池 purpose | kind | 容量来源 | 使用者 |
|---|---|---|---|
| StaticWeights | Arena | 权重字节数（按 GGUF 元数据估算，保留 H2D 驻留上限） | weights loader / matmul |
| ExpertSlotPool | FixedSlot（slot=gate/up `ff×hidden` + down `hidden×ff` 的量化字节） | 专家池预算（16GB 口径，如默认 8 GiB 内）÷ slot 大小 | ExpertCache → `gpu_moe_grouped` |
| QsaKvPages | FixedSlot（slot=`page_tokens*2*kv_dim*elem_bytes`） | 页数 × slot（按 15.493 GiB 可用预算规划） | PageManager → QSA attention |
| GdnStateSlots | FixedSlot（slot=state+conv_hist 字节数） | 并发 session 数 × slot | SessionManager → GDN step |
| IndexerCache | Arena/FixedSlot | per-attn-layer indexer raw tail + pooled k cache | QsaIndexer / SessionManager |
| WorkspaceActivations | Arena | per-step 最大激活/scratch（bump） | 所有算子临时输出 |
| MtpTentative | Arena/FixedSlot | MTP draft verify 块 tentative 状态与 COW 页 | W4 PageManager/SessionManager / W5 |
| UploadStaging | Arena (host-visible) | 异步 H2D 暂存 | copy path（可选） |
| TestScratch | Arena | 测试/兼容 `gpu_alloc` | 单测、W1 兼容层 |

池字节总和 + `reserve_bytes` 必须 ≤ `usable_bytes`，超限 `init()` 直接失败且不做任何物理分配。

## 3. 生命周期与 fencing

- **创建**：`alloc / alloc_slot` 在启动、session 创建、页分配、专家装载等低频点调用；返回 lease id，
  `lease.ptr` 即 device pointer，交给 kernel wrapper（`gpu_matmul` / W2/W3 ABI 的 device 指针参数）。
- **引用**：`retain` 增加引用（如页面被多个 snapshot / tentative 事务共享）；`pin` 仅标记保护位。
- **释放**：热路径末尾不释放；在 token / verify-block 边界，用 `gpu_compute_marker(h)` 取得本次计算
  完成事件，然后 `release_after(lease_id, fence_event)`；随后 `poll_reap([h](ev){return gpu_event_ready(h,ev);})`
  回收就绪 lease。`release()`（无 fence）等价 fence=0，仅用于已完成同步的路径。
- **复用与 generation**：槽位/区间回收后再次分配时 `generation` 单调递增（`VramStats.generation_bumps`），
  内核/管理器可用 `generation` 判定过期的 slot_map、旧页表引用。
- **安全不变量**：`poll_reap` 之前，已释放但未完成 fence 的 bytes 仍计入 `used_bytes` 与 `retired_bytes`，
  池不会超分；slot 在 reaped 前不可被再次 `alloc_slot`。

## 4. 与 ExpertCache / PageManager / SessionManager 的边界

- `ExpertCache`：启动时读出每个 layer 的 slot pool（`FixedSlot`）；专家装载 = 拿 lease（或复用已 pin 的 slot），
  `lease.ptr + slot_index*stride` 直接填 `GpuMoeGroupedArgs.gate_slots/up_slots/down_slots`；淘汰/换出 =
  在计算边界 `release_after(slot_lease, marker_event)`；它**不调用** `hipMalloc/hipFree`，也**不**直接发起
  `gpu_alloc`。淘汰顺序/预取策略由 ExpertCache 自己决定。
- `PageManager`：KV 页池 = 一个 `QsaKvPages` FixedSlot 池（或每 attention 层一个池，名字带 layer 后缀）；
  COW 新页 = `alloc_slot`；回滚 = `release_after`。
- `SessionManager`：GDN state 槽 = `GdnStateSlots` `alloc_slot`；session 销毁 = 批量 `release_after`。
- 若 W4 用 `ICopyBackend` 抽象做 mock 测试：**真实 GPU 后端**（`GpuHandle* != nullptr`）的
  `alloc / allocZero / free_buf` 必须走 `VramManager` 的 lease（`free_buf` → `release` + 边界 reap），
  CPU mock 后端允许用 host 内存但不进入任何 HIP 调用。

## 5. DeviceBackend（W1）适配要求

- `engine/gpu_hip.cpp` 中 **移除**直接 `hipMalloc` / `hipFree` / `hipMemGetInfo` 调用：
  * `gpu_alloc(h, n)` → `VramManager::instance().alloc(VramOwner::DeviceBackend, VramPurpose::TestScratch, 0, n, 256)`
    返回 lease 的 `ptr`（保留指针→lease id 映射以支持 `gpu_free`）；
  * `gpu_free(h, p, n)` → `release(lease_id)` + `reap_all()`（或排队到同步边界后 reap）；
  * `gpu_upload(...)` → 先用 `gpu_alloc` 取 device 缓冲再 `hipMemcpy`。
  * `gpu_create_hip`：若 `VramManager` 尚未 `init()`（W1 单测场景），用 `vram_platform_hip().query()`
    取 `(free,total)`，按 `usable = min(free, 15.493 GiB) - reserve` 初始化一个最小计划
    （至少 `TestScratch` Arena 池 + `WorkspaceActivations` 池）；W5 正式启动时先 `init()` 完整计划，
    `gpu_create_hip` 看到已初始化就不再初始化。
- `engine/vram_manager_hip.cpp` 是新引擎**唯一**允许出现 `hipMalloc`/`hipFree`/`hipMemGetInfo` 的源文件。
- `gpu.hpp` 的 `gpu_alloc/gpu_free/gpu_upload` 保留为兼容/测试入口，但实现必须经过 VramManager，
  并计入同一 `VramStats` 用量。

## 6. 现有代码独立 `hipMalloc` 审计（2026-12-27）

| 位置 | 现状 | 处置 |
|---|---|---|
| `engine/gpu_hip.cpp`（W1 分支） | `gpu_alloc`/`gpu_upload` 直接 `hipMalloc`；`gpu_free` 直接 `hipFree` | **W1 必须改为经 VramManager**（见 §5）；改完后该文件不得再有 `hipMalloc/hipFree/hipMemGetInfo` |
| `engine/vram_manager_hip.cpp`（新增） | 唯一 `hipMalloc/hipFree/hipMemGetInfo` | 保留，唯一物理分配点 |
| `engine/qwen4.cpp:549`（旧引擎 `--gpu` 路径） | 旧 `ExpertSlotManager` 直接 `hipMalloc` 专家槽 | 旧 v1 路径，W5 新执行链不再使用；W6 审核标记为 legacy，待 W5 切换后删除/禁用；不得在新代码引用 |
| `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_kernels.cpp`、`gfx906_executor.cpp`、`gfx906_hip.cpp` | 旧 v1 插件自管 `hipMalloc/hipFree/hipHostMalloc`（含 smoke/json 入口与旧 executor 槽池） | 旧 ABI 路径，**新内核文件（gfx906_gemm*/gfx906_qsa*/gfx906_vec*/gfx906_gdn*/gfx906_moe*/gfx906_ple*）禁止新增任何 hip 分配调用**；W6 审核静态扫描新文件；W5 完成切换后旧路径不再被 engine 调用 |
| W2/W3/W4 新模块 | 未发现直接 `hipMalloc/hipFree`；W2/W3 测试通过 `gpu_alloc`，W4 经 `ICopyBackend` | W1 改完后自动收口；W4 需补真实 GPU `ICopyBackend` 走 VramManager；W6 复核 |
| `engine/tests/test_device_backend.cpp`、W2/W3 测试 | 用 `gpu_alloc` 申请测试缓冲 | 保留；经 VramManager TestScratch 池，受预算约束 |

W6 审核必须执行：`grep -rn 'hipMalloc\|hipFree\|hipHostMalloc\|hipHostFree\|hipMallocManaged' engine plugins`，
确认新引擎源文件中只命中 `engine/vram_manager_hip.cpp`（旧 v1 legacy 文件单列白名单并注明原因）。

## 7. 验证与门禁

- CPU 单测：`g++ -O2 -std=c++17 -Wall -Wextra -Iengine engine/vram_manager.cpp engine/tests/test_vram_manager.cpp -o /tmp/test_vram_manager && /tmp/test_vram_manager`
  → `test_vram_manager: OK (56 checks)`（含超预算拒绝、0 物理分配、对齐/合并、FixedSlot 复用 generation 递增、
  fence 未就绪不回收/reap 后可复用、pin/refcount、stats、shutdown 释放全部物理池）。
- GPU 门禁（W5/W6）：`VramStats.pool_total_bytes <= usable_bytes`；启动日志打印总显存/可用/预留/各池容量
  与 `hipMemGetInfo` 读数；单测峰值显存 < 4 GiB；热路径 `VramStats.alloc_calls` 在 token 循环内不增长
  （只允许边界回收 `poll_reap`）；`device_bytes_peak` 不超预算。
- 编译门禁：grep 新引擎源文件无直接 `hipMalloc/hipFree`（§6）。