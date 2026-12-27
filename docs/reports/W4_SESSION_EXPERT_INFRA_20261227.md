# W4 交付报告：SessionManager / PageManager / ExpertCache / PredictorBridge + VramManager Residency 接线

- 日期：2026-12-27
- 工作树：`/home/wpp/si-wt/w4`（分支 `gpu/w4-session-expert`，基线 `8422c38`，cherry-pick 顶层 `memory/` 独立库后 HEAD `b45fa7c`，本提交为 W4 自有文件）
- 对应审核：`/home/wpp/si-wt/reviews/W6_PRELIM_AUDIT_20261227.md`（W6 初审，快照 19:40，早于本批修复）
- 构建/测试环境：`wpp-To-be-filled-by-O-E-M`（192.168.31.121），ROCm 6.3.3 env（`/home/wpp/shallow-infra-p0/env.sh`），g++ 13，CPU mock 后端；未持 GPU 锁、未启动 llama-server

---

## 1. 结论摘要

W4 四套主机可测基础设施（`SessionManager/SessionState`、`PageManager` 分页 KV+页池+预取+COW、`ExpertCache` 连续 slot 池+异步预取+slot_map 双缓冲+路由参数、`PredictorBridge` probs ring+CPU sidecar+文件/管道/mock 源）已全部接入顶层独立库 `shallow-infra-memory`（`si::memory::VramManager`，构造注入，无单例）的 lease/fence/Residency 状态机；W6 初审的 B3（编译断点）、B2（Residency 未接入）与 M1–M6 全部在代码层闭环，并新增 375 checks 的 fake-backend 集成测试覆盖审核要求的六类验收场景。

**CPU 测试结果（`bash engine/tests/run_w4_tests.sh`，退出码 0）：**

| 测试二进制 | checks | 覆盖 |
|---|---:|---|
| `test_session_state` | 115 | 会话生命周期、GDN/QSA/PLE/MTP 布局、mock 分配/释放、spill 语义 |
| `test_page_manager` | 207 | 页表、LRU 驱逐、host cold tier、预取、COW/tentative、双缓冲 block table |
| `test_expert_cache` | 95 | LRU/保护、slot_map 双缓冲、异步预取、路由参数、fence 扩容 |
| `test_predictor_bridge` | 60 | ring、sidecar、文件/FIFO/管道/mock 源、反馈计数 |
| `test_vram_w4_integration`（新增） | 375 | 真实 `VramManager` 状态机 + `FakeBackend` + mock copy 后端，9 组场景 |
| **合计 W4** | **852** | 全部 OK，`-Wall -Wextra` 零警告（W4 TU） |

memory 独立库回归：`bash memory/tests/run_tests.sh` → `test_vram_manager: OK (59 checks)`、`test_vram_residency: OK (55 checks)`，合计 **114 checks**（本批未改 `memory/` 任何文件）。

**真机状态（如实说明）**：W1 的 `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp` 与 `si_hip_gfx906_memory_backend()` 工厂在本工作树仍不存在，`engine/gpu_hip.cpp` 仍是 W1 改造前的直接 HIP 版本，helper `.so` 无 `gfx906_memory` 符号。因此真实 MI50 上 `VramManager::init` 没有 `IMemoryBackend` 实现可注入，**GPU 迁移/拷贝冒烟阻塞于 W1**；本批用 `memory/tests/fake_backend.hpp`（host `aligned_alloc`、即时 event）驱动同一份 `VramManager` 状态机与全部 W4 生产代码，状态机语义、lease 记账、generation、fence/reap、speculative 生命周期均在 CPU 侧验证。W1 落地后 W5 可直接按第 8 节顺序做真机冒烟，W4 不需要改接口。

---

## 2. W6 初审问题逐条修复对照

| 审核 ID | 初审问题 | 本批修复 | 证据/测试 |
|---|---|---|---|
| **B3** 编译断点 | `vram_lease.hpp:20`、`vram_plan_builder.hpp:17` include 已删除的旧 `memory/vram_manager.hpp`；旧 `si::VramManager`、`instance()` | 两个头（及 `vram_host_backing.hpp`、`kv_page_store.cpp`）统一 `#include "shallow_infra/memory/vram_manager.hpp"`，namespace `si::memory`（文件内 `namespace mem = si::memory`）；全仓 W4 代码无 `VramManager::instance()`、无旧 `memory/vram_manager.hpp` 路径；`VramManager*` 全部构造注入（`SessionManager/PageManager/ExpertCache` 末参，默认 `nullptr` 走 mock） | `g++ -std=c++17 -I../memory/include` 全量编译；`grep -rn "VramManager::instance\|#include \"memory/vram" engine/*.cpp engine/*.hpp` 无命中（新路径 `shallow_infra/memory/...` 不算旧路径） |
| **B2** Residency 未真正接入 | PM/Expert/Session 只有字段占位，未调用状态机 | 三模块生产路径实际调用 `begin_load/begin_spill/poll_transitions/commit_speculative/rollback_speculative/release_after/poll_reap/set_tag/mark_dirty/activate/deactivate/pin/unpin`；`VramLeaseBroker` 统一封装，`broker_.poll()` 在 step/拷贝/销毁边界驱动 `poll_transitions + poll_reap`（`event_ready` 回调接 `ICopyBackend::eventReady`） | 接线点统计：PM 12 处、Expert 7 处、Session 7 处状态机调用，12 处边界 `broker_.poll()`；集成测试 ③④⑤⑥⑦⑧⑨ |
| **M1** `TestScratch` 误标 | `kv_page_store.cpp` 把多类分配统一记成 `TestScratch` | `ICopyBackend` 新增 `allocTagged(nbytes,Purpose,Owner,session)`（默认转 `alloc`）与 `pollRetired()`；`GpuCopyBackend::alloc` 走 `allocTagged(Custom, DeviceBackend, 0)`，**不再使用 `TestScratch`**；策略模块全部经 `VramLeaseBroker::acquireSlot/allocArena` 进入 `w4_*` 命名池并带正确 `Purpose`（KV→`KVCachePages`、GDN→`RecurrentStateSlots`、indexer→`IndexerCache`、MTP shadow→`SpeculativeState`、专家→`ExpertSlotPool`、控制面→`Custom`） | `grep TestScratch engine/*.cpp engine/*.hpp` 无代码命中（仅审核/注释历史说明）；集成测试 ② 校验池 `slot_bytes`，④⑦⑧ 校验池级 `live_leases/used_bytes` |
| **M2** 立即 `poll_reap(nullptr)` | `free_buf` 用 `release_after(id,0)+poll_reap(nullptr)` 立即回收，缺异步 fence | 删除 `poll_reap(nullptr)`；`free_buf` 仅在**同步释放路径** `release_after(id,0)`（调用方已 drain），reap 统一由 `broker_.poll()`/`pollRetired()` 在边界以 `eventReady` 回调驱动；异步路径一律 `release_after(id, copy_event)` / `freeArena(ptr,bytes,id,fence)` / `releaseSlot(id,fence)`，fence 未就绪不 reap | 集成测试 ③：fence=0x5151 时 `poll_reap(非就绪)` 返回 0、lease 仍在（Evicting、`live_slots==1`），fence ready 后才 reap；`memory` 库自带 fence 测试 55 checks |
| **M3** 专家 assignment 热路径扩容/释放 | `ensureAssignmentCapacity` 每 token/每层可能 alloc/free，且旧 buffer 释放未等 event | 容量倍增扩容（`max(cap*2, top_k*8)` 起步），扩容时旧 Arena lease 以当前 `p.assign_event` 为 fence 调 `freeArena(...,fence)` 再 `poll()`，不是每 token 分配；稳态 token 循环零 `alloc_calls` 增长 | 集成测试 ⑦：预热后记录 `vm.stats().alloc_calls` 与 `w4_control` 池 `used_bytes/live_leases`，30 轮 `planLayer+flushSlotMapAsync+pollSlotMap+setAssignmentsHost` 后三者完全不变（审核要求的 `stats().alloc_calls` 稳态不增长） |
| **M4** COW 逐页 host sync + 建序不足 | `cowTouchPage` D2D 后立即 `eventSync`，copy/compute stream 无依赖 | COW/tentative 拆到 `page_manager_tentative.cpp`（161 行）：D2D 前 `computeMarker()` + `eventWaitCopy(marker)` 让 copy stream 等 compute 旧写，D2D 后 `eventWaitCompute(ev)` 让后续 compute 等拷贝；**删除逐页 `eventSync`**，仅在 `commitTentative` 的 `waitCopies()` 边界排空；事件挂到新 PhysPage（Loading）由 `pollCopies` 释放 | 代码审查 + 集成测试 ⑤（rollback 后原页内容逐字节不变、新 lease 已回收、旧 lease generation 不变且不 dirty）；真实跨 stream 延迟仍待 W1/GPU 回归 |
| **M5** MTP shadow 临时 alloc/free | `session_state_alloc.cpp` 逐次 `be_->alloc` + host sync，未走 speculative 账本 | shadow 全部改走 `w4_mtp_tentative` Arena（`Purpose::SpeculativeState`，`allocArena` 带 lease，大小由 builder 按 `sessions*bytesPerSessionDevice*5/4+4096` 预留 256B 对齐 headroom）；`beginTentative` 用 marker+`eventWaitCopy` 建序、D2D 后 `eventWaitCompute`，无逐 shadow host sync；`commit` 调 `commitSpeculative`（清 dirty + generation++）后 `freeArena`；`rollback` 用 restore 事件向量逐个 `rollbackSpeculative(lease, fence)`（丢脏不写回、fence 后回收），再 `broker_.poll()` | 集成测试 ⑨：begin 后 tentative 池 `live_leases>0`；rollback 后池归零且 GDN marker 恢复 0x11、再次 rollback 安全 no-op；commit 后池归零且 0x33 修改保留 |
| **M6** 无 `HostBacking` 实现；GDN/indexer spill/resume 未闭环 | 未发现 `public HostBacking`；无 session/generation 迁移 ticket 与恢复测试 | 新增 `VramHostBacking : si::memory::HostBacking`（`vram_host_backing.hpp/.cpp`，52+48 行）：`alloc_host/free_host` 优先走 `IMemoryBackend::host_alloc/host_free`（真机 pinned host），无 backend 时 256B 对齐回退；`load_to_device/store_from_device` 解析 lease 指针+offset 后走 `ICopyBackend` 异步拷贝并返回与 `broker_.poll()` 同一套 event token；SessionManager 的 GDN/indexer/PLE/MTP spill/resume 实际经由该适配器传输，状态机调用留在 SessionManager（符合 `HostBacking` 契约注释）。冷 indexer 常驻策略 `spillColdIndexers(active_ids)` 落地：只 spill 非活跃会话 indexer，GDN 等其余状态不动 | 集成测试 ⑧：session a spill 后 `sessionLeaseCount==0`、`isSessionSpilled`、指针置空；resume 后 lease 数恢复、GDN marker 逐字节一致；`spillColdIndexers({a})` 只回收 session b 的 QSA/MTP indexer，b 的 GDN 指针不变，活跃 a 的 indexer 受保护 |
| 验收：session 释放无泄漏 | 审核 §5.3 | 批量 create×2 + alloc，destroy×2 后全局 `live_leases==0/used_bytes==0` 且每个 PoolStats `live_leases==0/used_bytes==0`；`vm.shutdown()` 后 `FakeBackend.live_bytes==0`（池容量在 manager shutdown 才释放） | 集成测试 ④ |
| 验收：MTP/COW rollback 无脏页 | 同上 | PM COW 与 Session MTP shadow 两条 speculative 路径分别覆盖（⑤⑨） | ⑤⑨ |
| 验收：页面置换内容一致 | 同上 | active=2 池，增长触发 lp0 D2H 驱逐（`markDirty+beginSpill`，完成后 `release_after` 回收），`prefetchPlan/applyCopies/waitCopies` reload 后逐字节 pattern 一致；新物理页 lease `generation>=2`、tag `block_id=逻辑页号`、`layer=2`、state=Ready | 集成测试 ⑥ |
| 验收：专家 eviction→reload 一致 + 旧 map 失效判据 | 同上 | 3 槽池确定性驱逐（`{1,2,3}`→`{4,5,6}`→reload 1 回到 slot0）；reload 后 `slotLeaseGeneration` 严格增大（全局单调 generation），slot_map host 中被驱逐专家为 -1、reload 后恢复；gate 前 128B 与 host canonical tier 逐字节一致。旧 map 条目必须结合 `(expert_id, slot, generation)` 判失效，不能只看 slot 下标复用 | 集成测试 ⑦ |
| 验收：PINNED/ACTIVE 拒绝 | 同上 | `pin` 后 `release_after` 返回 false 且 `pinned()`；`activate` 后同样拒绝，`deactivate` 后放行；fence 未就绪不 reap（见 M2） | 集成测试 ③ |
| 验收：fence 未就绪不 reap | 同上 | 见 M2 | ③ |
| 其余要求 | 禁词、ModelSpec 推导、文件拆分 | W4 新代码无任何 `hipMalloc/hipFree/hipHostMalloc/hipHostFree/hipMemGetInfo` **调用**（grep 命中仅为注释文字，见第 6 节）；池几何全部来自 `ModelSpec`/`StateLayout`，无 Qwen4 常量硬编码；COW 与 tentative 已拆 TU，最大生产文件 `page_manager.cpp` 682 行、`session_state_alloc.cpp` 拆分后 566 行 | 第 5、6 节 |

### 2.1 集成过程中额外发现并修复的真实缺陷

1. **专家池名悬垂指针（use-after-free）**：`expert_slot_pool.cpp` 的 `initPool` 用 `struct PoolBind { const char* name; }` 保存 `vram_pool::expertGate(L).c_str()` 等临时 `std::string` 的指针，初始化列表结束即悬垂（集成测试首次运行即抛 `missing pool ''`）；`issueExpertLoad` 的 `const char* pool_names[3]` 同样问题。已改为持有 `std::string` 成员/数组。该缺陷在 mock 单测中因池名查找路径未被 VRAM 分支覆盖而漏网，由 fake-backend 集成测试捕获。
2. **broker 释放路径在 manager 先 shutdown 时误走 copy 后端**：`VramLeaseBroker::freeArena` 在 `vram()==false`（manager 已 shutdown）但带非 0 lease 时回退 `be_->free_buf`，会对 `FakeBackend`/HBM 指针调 host `free`（集成测试析构顺序触发 SIGSEGV）。已收紧为：**只要带 lease_id，就只可能由 manager 释放；manager 不在时直接放弃，绝不路由到 copy 后端**；组合根必须保证模块先于 `VramManager` 析构（测试用 `VmCtx` 析构顺序固化该约束）。
3. **FIFO 源首个 writer 打开前永久 EOF（既有 bug）**：`predictor_sources.cpp` 对 FIFO 在首个 writer 打开前的非阻塞 `read()` 返回 0 被误判 EOF 并 latch，writer 后数据全丢。已按 `fstat` 识别 FIFO，n==0/错误不 latch eof，`poll()` 每次重试 `readAvailable()`；普通文件保持 tail-follow 语义。

---

## 3. 两层结构与 Residency/迁移接线

### 3.1 分层与依赖方向

```text
W4 策略层（engine/，namespace si）
  SessionManager / PageManager / ExpertCache / PredictorBridge
        │  构造注入 mem::VramManager*（可空=mock 模式）
        ▼
VramLeaseBroker（engine/vram_lease.*）—— lease/池名/事件 的薄封装与 poll 边界
VramHostBacking（engine/vram_host_backing.*）—— mem::HostBacking 适配器（拷贝+host staging）
        │  只依赖 memory 库公共头
        ▼
shallow-infra-memory（memory/，namespace si::memory，本提交未改）
  VramManager（lease/pool/generation/fence/Residency/统计）
  IMemoryBackend（device/host alloc、copy、stream/event）—— W1 提供 HIP 实现
        ▲
ICopyBackend（engine/kv_page_store.*）：W4 模块实际使用的拷贝/事件抽象
  ├─ MockCopyBackend（CPU 测试，host memcpy + 即时 event token）
  └─ GpuCopyBackend（W1 gpu_* C ABI；allocTagged 进 VramManager 命名池）
```

- 无单例：`VramManager` 默认构造，`init(BudgetPlan, IMemoryBackend*, err)` / `init_from_layout(...)` 注入；W4 三个资源型模块构造函数末参均为 `mem::VramManager* vram = nullptr`，`nullptr` 时全部回退 mock 分配，现有 4 套 mock 测试无需初始化 manager。
- 控制面/数据面分离：`VramManager` 只做账本与状态机，不 include `engine/`、不依赖 HIP；W4 策略决定"何时 load/spill/驱逐"，manager 决定"lease 处于什么状态、何时可回收"。

### 3.2 池名与容量契约（`engine/vram_pool_names.hpp`，唯一命名来源）

| 池名（`vram_pool::`） | Kind | Purpose | 使用者 | slot_bytes 契约 |
|---|---|---|---|---|
| `w4_control` | Arena | Custom | block table 双缓冲、slot_map 双缓冲、token assignment、专家 map | builder 估算（double buffer + 25% headroom，可 `control_bytes` 覆盖） |
| `w4_mtp_tentative` | Arena | SpeculativeState | MTP 事务 device shadow | builder 按会话设备态 5/4 + 4096 预留 |
| `w4_kv_L<layer>` | FixedSlot | KVCachePages | PageManager（每 attention 层一个 PM） | `page_bytes`（PM 构造强校验 `spec.slot_bytes==pageBytes()`、`bytes==pageBytes()*active_pool_pages`，不符即 throw） |
| `w4_gdn_L<layer>` | FixedSlot | RecurrentStateSlots | SessionManager GDN 层（state+conv 同一 slot，conv 指针=base+state_bytes） | `gdn_state_bytes+gdn_conv_bytes` |
| `w4_indexer_L<layer>` | FixedSlot | IndexerCache | SessionManager QSA indexer（raw tail 在前、pools 在后） | `indexer_total_bytes` |
| `w4_ple` | FixedSlot | RecurrentStateSlots | PLE history（tiny 关闭） | `ple_bytes` |
| `w4_indexer_mtp` | FixedSlot | IndexerCache | MTP draft indexer | MTP indexer 总字节 |
| `w4_mtp_state` | FixedSlot | SpeculativeState | MTP h_next+res_hist（每 block 一 slot） | `h_next_bytes+res_hist_bytes`，slot 数 `mtp_slots*n_blocks` |
| `w4_expert_gate_L<l>` / `_up_` / `_down_` | FixedSlot | ExpertSlotPool | ExpertCache 三矩阵，cache slot 下标 == manager slot 下标 | 单矩阵 stride；`bytes=stride*slots_per_layer`，构造时强校验 |

`VramPlanBuilder`（`vram_plan_builder.*`）是池容量的唯一推导入口：`ModelSpec` → `ModelLayout`（`session_state_layout.*`，W4 既有）→ `StateLayout`（layer=0 镜像，`to_pool_specs()` 再按 layer 追加后缀，避免双重命名）+ `BudgetPlan`（具名池列表）。W5 的 `EngineRuntime` 应只调用 builder，不再手写池容量。

### 3.3 lease / fence / Residency 生命周期（接线实况）

- **分配**：FixedSlot 用 `alloc_slot(pool, owner, session, hint)`（hint 为会话 id / 物理页号 / 专家 cache slot，便于复用同槽），Arena 用 `alloc_in_pool`；返回全局单调 generation 的 lease id，`set_tag(layer, block_id, expert_id)` 写标签。
- **H2D 装载**：拷贝入队后 `begin_load(lease, event)`（Ready/Reserved→Loading），`poll_transitions(event_ready)` 在事件完成时转 Ready；demand 同步路径在边界 `eventSync` 后立即 poll，prefetch 路径由 `poll()` 推进。
- **D2H 驱逐/spill**：`mark_dirty(true)` + `begin_spill(lease, event)`（仅 Ready→Spilling），完成回调清 dirty 并转 Ready；随后 `release_after(id, fence)` 进入 Retiring/Evicting，`poll_reap(event_ready)` 确认 fence 后才真正回收 slot。**fence=0 仅用于调用方已在边界 drain copy stream 的同步释放**（如会话销毁 `copySync()` 后、专家不可变权重驱逐）。
- **COW / MTP speculative**：新页/shadow 为独立 lease，`mark_dirty(true)`；`commit_speculative(id)` 清 dirty 并返回新 generation（lease 保留）；`rollback_speculative(id, fence)` 丢弃脏数据、不写回，fence 后回收，原 lease 与页表映射不变。
- **保护**：`pin/unpin` 与 `activate/deactivate` 联动——Pinned/Active lease 被 `release_after` 拒绝（集成测试 ③ 固化）；专家 demand 期间 `activate`，`endStep()` 统一 `deactivate` 后才允许 LRU 驱逐。
- **回收边界**：`VramLeaseBroker::poll()` = `poll_transitions(eventReady)` + `poll_reap(eventReady)`，调用点包括 PM `pollCopies`/`reapRetired`、Expert `completeSlot`/`evictSlot`、Session spill/resume/freeOne/tentative 与各 step 边界；不存在 `poll_reap(nullptr)`。

### 3.4 三模块迁移要点

**PageManager（`page_manager.cpp` 682 行 + `page_manager_tentative.cpp` 161 行）**

- VRAM 模式构造时强绑定 `w4_kv_L<layer>` 池，`pool_dev_` 即池基址；`allocPhysical` 成功返回前 `acquirePageLease`（显式 hint=物理页号，tag `(layer, logical_page, -1)`）。
- 驱逐受害者：D2H 入队 → `markDirty+beginSpill` → 完成后 `releaseSlot` 回收；H2D 预取入队后 `beginLoad`，`pollCopies` 推进状态并在 D2H 完成后回收旧 lease。
- block table 双缓冲走 `w4_control` Arena（`bt_lease[2]`），初始全 -1 表 H2D；COW 见 M4。
- 复用被驱逐槽位前先 `eventSync(victim.event)+pollCopies()` 完成 D2H 与旧 lease 回收，不存在双 lease/UAF。

**ExpertCache（`expert_cache.cpp` 210 + `expert_slot_pool.cpp` 573 + `expert_cache.hpp` 288）**

- 每个 MoE 层三个 FixedSlot 池（gate/up/down），`initPool` 校验 `slot_bytes/bytes` 与配置一致；`ESlot` 持有三矩阵 lease 与 up/down 索引，`LayerPool` 持有 map 双缓冲 lease 与 token assignment Arena lease。
- `issueExpertLoad`：装载前 `acquireSlot(hint=cache slot)` 三矩阵 lease + `set_tag(layer,-1,expert)`，H2D 后 `beginLoad`；demand 同步后 `broker_.poll()+activate`，prefetch 由 `completeSlot` poll 转 Ready。
- 驱逐：Ready 槽 `deactivate` + 三矩阵 `releaseSlot(0)`（专家权重不可变，无需写回）+ poll；重载获得**新 generation**，`slotLeaseGeneration(layer,slot)` 供 kernel/上层判定 slot_map 旧条目失效（旧 `(expert→slot)` 映射必须与 generation 一起校验）。
- host canonical 源由 `setHostSource(layer, ExpertHostSource)` 注入（测试用 `makeExpertTier` 填充 Q8_0 字节）；设备侧只缓存，不持有权威副本。
- assignment 缓冲倍增扩容且旧 lease 以 `p.assign_event` 为 fence 释放（M3）。

**SessionManager（`session_state.cpp` 323 + `session_state_alloc.cpp` 566 + `session_state_tentative.cpp` 208 + `session_state_layout.cpp` 180 + `session_state.hpp` 393）**

- 每个 GDN/QSA/PLE/MTP 缓冲为命名池 lease，`SessionState` 保存 `lease/host_backing/spilled` 等字段；`freeOne` 先 `copySync()` 再批量 release、统一 poll。
- spill/resume（`spillLeaseToHost/resumeLeaseFromHost`，经 `VramHostBacking`）：compute marker 建序 → D2H → `markDirty+beginSpill` → 冷边界 eventSync + poll 完成 SPILLING→Ready → `releaseSlot(0)`+poll 回收 HBM；host 缓冲保留在 `host_backing`；resume 重新 `acquireSlot(hint=session id)` → H2D → `beginLoad` → sync/poll → 释放 host 缓冲。
- 常驻策略：`spillColdIndexers(active_ids)` 只 spill 非活跃会话的 QSA/MTP indexer（长上下文活跃会话 indexer 优先常驻 HBM），GDN/PLE/MTP state 不被该策略触动；`spillSessionState(id, include_indexer=true)` 为整会话冷迁移。
- MTP tentative 见 M5，独立 TU。
- 说明：`spillSessionState` 目前是**冷会话/显式调用**的迁移能力，尚未接 LRU 自动策略（W5 由调度器按会话活跃时间与显存水位调用）；审核提到的"迁移 ticket"在本实现中体现为 `host_backing` 指针 + lease 标签（session id/layer）+ generation，W5 若需要跨进程/重启 ticket，可在 `VramHostBacking` 上扩展序列化，不影响当前接口。

**PredictorBridge（`predictor_bridge.*` + `predictor_sources.cpp`）**：纯 CPU ring/sidecar/源，不分配显存，不参与 Residency；FIFO 修复见 2.1。

---

## 4. 显存口径与预算推导（16GB MI50）

### 4.1 权威口径（禁止使用 `rocm-smi --showproductname` 的 "Radeon Instinct MI50 32GB" 误标字符串）

- `rocm-smi --showmeminfo vram`：total **17,163,091,968 B**（15.984 GiB），baseline used **97,353,728 B**。
- 规划可用常量 `kMi50PlanningUsableBytes = 16,635,482,079 B`（**15.493 GiB**，`vram_plan_builder.cpp` 内精确字面量；旧 `15GiB+493MiB`=16,623,075,328 少约 12.4 MB，已修正并保留注释）。
- 生产启动时 `VramPlanParams.usable_bytes=0` 会采用该常量；W5 真机应优先用 `IMemoryBackend::memory_info()` 的实时 free 值并以该常量做上限钳制，reserve 默认 512 MiB。

### 4.2 推导顺序（`buildVramBudgetPlan`）

1. `usable = params.usable_bytes ?: 16,635,482,079`；`reserve` 默认 512 MiB；`usable <= reserve` 直接失败且**不创建任何池**（manager init 同样校验，超预算 `FakeBackend.alloc_calls==0`，集成测试 ①）。
2. static weights（W5 填真实 GGUF 驻留字节，默认 0）。
3. 专家几何：`gate_up_slot_bytes = type_row_bytes(wtype, hidden)*expert_ff`，`down_slot_bytes = type_row_bytes(wtype, expert_ff)*hidden`，单专家三矩阵 `2*gate_up + down`；每 MoE 层一个三池组。`expert_slots_per_layer` 显式给定或按 `min(remaining*45%, 8GiB)` 预算自动推导，且**不得小于 `moe.top_k`**（否则拒绝：一个 token 的 top-k 专家必须同时可驻留）。
4. 每会话状态池：GDN/QSA indexer/PLE/MTP indexer/MTP state，slot 数默认 `max_sessions`（MTP state 乘 `n_blocks`）。
5. `w4_control` Arena：每会话每注意力层 2 份 block table（`max_logical_pages*4B`）+ MTP 表余量，加专家 slot_map 双缓冲与 token assignment（`top_k*8` cap），`×5/4+4096` 后 256B 对齐；可显式覆盖。
6. workspace（默认 256 MiB）/staging（默认 64 MiB）Arena，可关。
7. `w4_mtp_tentative` Arena：默认 `roundUp(sessions*bytesPerSessionDevice*5/4+4096,256)`。
8. 固定小计 `fixed_non_kv_expert_bytes`（static+会话态+control+workspace+staging+tentative）；`remaining = usable - reserve - fixed`，无符号下溢保护。
9. 专家槽位（显式或预算）；剩余预算给 KV：`kv_pages_per_layer` 显式或 `kv_budget/(Σ attention 层 page_bytes)` 自动，少于 `max_logical_pages` 时给 warning（PM 运行期驱逐/spill）。
10. 输出 `BudgetPlan`（喂 `VramManager::init`）、`StateLayout`（`to_pool_specs()` 与池名镜像）、`ModelLayout`（模块几何）与 `warnings`。

### 4.3 两例几何数字（测试固化，防止漂移）

**tiny-synth（`configs/tiny-synth.json`，max_seq=512；Q8_0 专家，因 tiny hidden192/ff96 对 Q4_K 的 256B 行对齐不满足，测试显式 `expert_w_type=8`）**

- 6 层；MoE 层 0–4；注意力层 2、4；循环层 0/1/3/5；hidden 192，MoE 12 专家/top3/ff96。
- L2 KV page = 8192 B（kv_heads2×hd64×page8×4B）；L4 = 4096 B（kv_heads1）。
- GDN slot = state 24576 + conv 4096 = **28672 B**；L4 QSA indexer = raw tail 576 + pools 32768 = **33408 B**。
- MTP（1 block）：indexer 33408 B，state（h_next1536+res_hist1536）= **3072 B**。
- `bytesPerSessionDevice = 184576 B`（集成测试断言）。
- 专家 Q8_0：`type_row_bytes(8,192)=204 B`，gate/up stride = 204×96 = **19584 B**，down 同；单专家三矩阵 **58752 B**。

**Qwen4-35B-A3B（`configs/qwen4-35b-a3b.json`，`max_positions=400000`，Q4_K=12；集成测试只构建 plan 不 init，避免 16GB 整机超配）**

- 40 层；注意力层 10（3,7,…,39），循环层 30；hidden 2048，16 attn heads/2 KV/hd256/page16；indexer 4×128/top2048/ratio4；recurrent 32v/16k/hd128/state128/conv4；hc4；MoE 256/top8/ff512；PLE on layer1；MTP 1 block first_block40。
- KV page = **65536 B**；QSA indexer/层 = raw 2048 + pool 51,200,000 = **51,202,048 B**。
- GDN slot = 2,097,152 + 98,304 = **2,195,456 B**；MTP state = 32768+32768 = **65536 B**。
- `bytesPerSessionDevice = 629,446,656 B`（600.29 MiB，测试断言）。
- 专家 Q4_K：`type_row_bytes(12,2048)=1152 B/行`，gate/up = 1152×512 = **589,824 B**，down = 288×2048 = 589,824 B；单专家三矩阵 **1,769,472 B**（1.6875 MiB）。
- 容量提示：400K 上下文下仅 indexer 池（10 层 ×51.2 MB × 会话数）与 KV 页池就需要严格按预算分配，builder 的 warning 与 PM 驱逐/spill 是预期运行形态，不允许在 W5 用硬编码常量绕过。

---

## 5. 文件清单与体量自检（`wc -l`，2026-12-27 最终）

生产代码（`engine/`，合计约 6,090 行含头文件）：

| 文件 | 行数 | 职责 |
|---|---:|---|
| `vram_pool_names.hpp` | 64 | 全部 `w4_*` 池名唯一来源 |
| `vram_lease.hpp/.cpp` | 97/174 | `VramLeaseBroker`：lease/Arena 封装、tag/dirty/load/spill/speculative/poll |
| `vram_plan_builder.hpp/.cpp` | 135/344 | `BudgetPlan`+`StateLayout`+几何/预算推导 |
| `vram_host_backing.hpp/.cpp` | 52/48 | `mem::HostBacking` 适配器（host staging + lease 偏移拷贝） |
| `kv_page_store.hpp/.cpp` | 153/305 | `ICopyBackend`、mock/GPU 实现、`HostPageStore`、allocTagged/pollRetired |
| `page_manager.hpp/.cpp` | 301/682 | 分页 KV 池/页表/LRU/预取/spill/block table 双缓冲 |
| `page_manager_tentative.cpp` | 161 | COW touch/commit/rollback + compute/copy event 建序（从 PM 拆出） |
| `session_state.hpp/.cpp` | 393/323 | 会话状态结构、生命周期、构造注入 |
| `session_state_layout.cpp` | 180 | ModelSpec→会话设备几何 |
| `session_state_alloc.cpp` | 566 | 设备分配/释放、GDN/indexer/PLE/MTP spill/resume、冷 indexer 策略 |
| `session_state_tentative.cpp` | 208 | MTP shadow 事务 commit/rollback（从 alloc 拆出） |
| `expert_cache.hpp/.cpp` | 288/210 | 专家缓存门面、plan、slot_map、路由参数 |
| `expert_slot_pool.cpp` | 573 | 三矩阵 slot 池、异步装载/驱逐、双缓冲、assignment Arena |
| `predictor_bridge.hpp/.cpp` | 259/353 | probs ring、sidecar、源抽象、反馈 |
| `predictor_sources.cpp` | 221 | 文件/FIFO/管道/mock 源（含 FIFO EOF 修复） |

测试与脚本：`tests/test_session_state.cpp` 223、`test_page_manager.cpp` 242、`test_expert_cache.cpp` 466、`test_predictor_bridge.cpp` 259、`test_vram_w4_integration.cpp` 761、`w4_test_util.hpp` 73、`run_w4_tests.sh` 113。

体量结论：最大生产文件 `page_manager.cpp` 682 行（审核快照 687，COW 已拆出 161 行）；`session_state_alloc.cpp` 经本批拆分后 566 行（tentative 208 行独立 TU）；`expert_slot_pool.cpp` 573 行。均在单文件 ~600–800 行软目标内；测试文件 `test_vram_w4_integration.cpp` 761 行但为 9 个独立场景的线性夹具，W5 可按场景再拆，不阻断。

---

## 6. 合规自检

### 6.1 禁止直接 HIP 调用

对全部 W4 自有 `.hpp/.cpp`（排除 W1 的 `gpu_hip.cpp` 与 `memory/` 库）执行：

```bash
grep -nE "hipMalloc|hipFree|hipHostMalloc|hipHostFree|hipMemGetInfo" \
  engine/vram_* engine/kv_page_store.* engine/page_manager* \
  engine/session_state* engine/expert_* engine/predictor_* engine/tests/test_*.cpp
```

命中仅 5 行且全部是**注释/错误文案**（`vram_plan_builder.hpp` 说明口径、`kv_page_store.cpp/.hpp` 说明物理分配经 VramManager/helper ABI），无任何调用语句。W4 设备内存全部经 `si::memory::VramManager` lease；拷贝经 `ICopyBackend`（mock 或 W1 `gpu_*` C ABI 薄封装）。

### 6.2 旧 API / 单例

- 无 `VramManager::instance()`；无 `#include "memory/vram_manager.hpp"`（旧 `engine/memory/` 布局）；统一 `shallow_infra/memory/vram_manager.hpp`。
- 无 `TestScratch` 目的的代码分配（grep 仅注释）。
- 无 Qwen4 层/专家/hidden 硬编码：所有几何来自 `ModelSpec`/`ModelLayout`，tiny 与 Qwen4 两例由同一 builder 推导并由测试固化。

### 6.3 构建与测试复现

```bash
cd /home/wpp/si-wt/w4/engine
source /home/wpp/shallow-infra-p0/env.sh
bash tests/run_w4_tests.sh            # 5 套 852 checks，退出码 0
# 单独重编集成测试（脚本已含同样参数）：
g++ -O2 -std=c++17 -Wall -Wextra -I. -I../memory/include -I../memory/tests \
  -I../plugins/shallow-infra-backend-hip-gfx906/cpp \
  tests/test_vram_w4_integration.cpp \
  kv_page_store.cpp page_manager.cpp page_manager_tentative.cpp \
  session_state.cpp session_state_layout.cpp session_state_alloc.cpp \
  session_state_tentative.cpp expert_cache.cpp expert_slot_pool.cpp \
  predictor_bridge.cpp predictor_sources.cpp model_spec.cpp \
  vram_lease.cpp vram_plan_builder.cpp vram_host_backing.cpp \
  ../build/w4/gpu_hip.o ../memory/build/libshallow_infra_memory.a \
  -L../plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906 \
  -lshallow_infra_hip_gfx906 -L$ROCM_LIB -lamdhip64 \
  -Wl,-rpath,... -o /tmp/w4bin/test_vram_w4_integration
```

`run_w4_tests.sh` 已更新：`W4_SRCS` 补入 `page_manager_tentative/vram_lease/vram_plan_builder/vram_host_backing/session_state_tentative`；编译加 `-I../memory/include -I../memory/tests`；链接 `memory/build/libshallow_infra_memory.a`（缺失时自动 `bash ../memory/build_memory.sh`）；`TESTS` 加入 `test_vram_w4_integration`；原有 hipcc 编 `gpu_hip.o` 与 `--gpu` flock 段保留（W1 落地前 `--gpu` 段的 expert mock 冒烟仍可在无 GPU 后端情况下运行，因为 `test_expert_cache` 默认 mock 模式）。

`engine/build_engine.sh` 用 `for src in *.cpp` glob 收集 TU 且 cherry-pick 已含 memory 库 include/链接，新增 5 个 TU 自动纳入，无需改脚本。

---

## 7. 真机状态、清理确认与已知限制

### 7.1 真机阻塞（归属 W1，不属 W4 缺陷）

- 本工作树无 `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp`，无 `si_hip_gfx906_memory_backend()` 工厂；`gpu_hip.cpp` 仍为直接 HIP 的 W1 前版本，helper `.so`（161K）无 `gfx906_memory` 符号。
- 因此 `VramManager` 无法在 MI50 上 `init`（缺 `IMemoryBackend`），真机 H2D/D2H/D2D、跨 stream event 排序、显存水位与性能均未验证；本报告所有"迁移"结论限定为**状态机与记账语义在 fake backend 上的 CPU 验证**，不声称 GPU 链路已通。
- 未获取 `/home/wpp/si-wt/.gpu_test.lock`（0 字节锁文件，未创建/删除）；结束时 `pgrep -x llama-server` 无进程、`ss -ltnp | grep :8080` 无监听、无 `shallow-infra-engine` 残留。

### 7.2 已知限制

1. **真机后端缺失**：见 7.1；W1 工厂 + `gpu_hip.cpp` 薄封装（去 `instance()`/旧 `engine/memory` 路径）是 W5 接线前置。
2. **MTP shadow 全量复制**：`beginTentative` 对每会话全部可变 buffer 做 D2D shadow（Qwen4 约 600 MiB/会话量级，builder 按 1.25× 预留 tentative Arena）；W5 可按 verify 块改为逐 buffer/逐页双缓冲，API 不变。
3. **`VramManager` 控制面非线程安全**：所有 lease/状态机调用约定在同一控制线程（token 边界）；`PredictorBridge` 的 CPU sidecar 线程只通过 ring 传递预测，不直接碰 lease。
4. **ring 为可页主机内存**：`PredictorBridge` probs ring 当前用普通 host 内存（CPU sidecar 共享），未使用 pinned host；若 W5 要零拷贝 DMA 需另接 `HostBacking::alloc_host(pinned=true)`。
5. **`gpu_moe_grouped` 等 kernel 为 W1 stub**：ExpertCache 只负责权重/槽位/路由参数与事件，MoE kernel 调用在 W1/W2 集成。
6. **tiny 配置 Q4_K 不对齐**：tiny hidden192/ff96 不满足 Q4_K 行 256B 对齐，builder 会明确报错并提示 `expert_w_type=8`；这是配置约束而非 bug。
7. **旧 `engine/build_engine.sh` 的 memory 路径循环**：审核提到脚本内仍有旧 `memory/*.cpp` 路径残留（与 cherry-pick 带入的新 `MEMORY_INC/MEM_LIB` 并存），属 W5 构建清理范围；W4 测试脚本与 `memory/build_memory.sh` 路径已验证可用。
8. **`docs/STATE.md` 未更新**：按冻结要求 W4 不修改该文件，由 W5 统一更新状态索引。
9. **`HostBacking` 采用内联+适配器而非策略类继承体系**：SessionManager 的 spill/resume 经由 `VramHostBacking` 适配器完成；PageManager 的 host cold tier 与 Expert host source 目前是各自的 `ICopyBackend`/host 指针实现（语义等价但未强制继承 `HostBacking`），W5 可在不改变状态机的前提下让三者统一到该接口。
10. **专家 eviction 不写回**：专家权重为不可变 host canonical 副本，驱逐只释放 lease（无 D2H）；这是设计语义，不是遗漏。

---

## 8. W5 对接顺序建议

1. **W1 落地**：提交 `gfx906_memory.cpp`（实现 `IMemoryBackend` 全部方法 + `si_hip_gfx906_memory_backend()` 工厂，物理 `hipMalloc/hipFree/hipHostMalloc/hipHostFree/hipMemGetInfo` 只允许出现在该文件），`gpu_hip.cpp` 改为经 C ABI 的薄封装并注入 `si::memory::VramManager*`，移除单例与旧 `engine/memory` include。
2. **EngineRuntime 组合根**：`IMemoryBackend*`（工厂返回）→ `VramManager::init(buildVramBudgetPlan(...).plan, backend, err)`（`usable_bytes=0` 走 15.493 GiB 常量、真机以 `memory_info()` 钳制）→ `GpuCopyBackend(vm)`（或等价 `ICopyBackend`）→ 把同一 `vm` 与 copy backend 注入 `SessionManager/PageManager/ExpertCache`；构造顺序：manager → copy backend → PM（按 attention 层）→ SessionManager（attach PM）→ ExpertCache。
3. **池名/容量契约验收**：启动日志打印 `BudgetPlan` 每池 `name/purpose/kind/slot_bytes/bytes` 与 `StateLayout` 几何；PM/Expert 构造期的强校验作为第一道断言。
4. **真机迁移冒烟（持 `/home/wpp/si-wt/.gpu_test.lock` flock）**：先跑 `memory/tests` 与 W4 五套（mock 不变），再为 `test_vram_w4_integration` 增加后端选择（`W4_MEM_BACKEND=gfx906` 时用工厂替换 `FakeBackend`，断言逻辑不变），覆盖审核 §10.2 的 H2D/D2H/D2D、COW/MTP rollback、专家 evict/reload、fence 回收与会话销毁水位。
5. **策略接线**：调度器按会话活跃时间调用 `spillColdIndexers/spillSessionState`，按显存水位调用 PM prefetch/evict 与 ExpertCache `planLayer`；指标接 `VramManager::stats()`（`live_leases/retired_leases/used_bytes/alloc_calls/generation_bumps`）与模块 `layerStats/globalStats`。
6. **构建收口**：清理 `build_engine.sh` 旧 memory 路径循环；确认 qwen4-core 插件静态编入 `memory/src/*.cpp` 与链接 `.a` 的等价性（审核 m5）；`bundle.clevis` 仍保持两个插件，不新增 memory 插件。

---

## 9. 提交与清理

- 本提交仅 `git add` W4 自有文件：`engine/vram_*`、`engine/kv_page_store.*`、`engine/page_manager*`、`engine/session_state*`、`engine/expert_*`、`engine/predictor_*`、`engine/tests/*` 与本报告；cherry-pick 已提交的 `memory/` 与 docs 不重复 add。
- `memory/build/`、`build/` 被 `.gitignore`（`**/build/`、`*.o`、`*.so`）忽略，构建产物不入库；`/tmp/w4o`、`/tmp/w4bin`、`/tmp/dbg*` 为临时编译产物，不影响工作树。
- 未 `push`；提交后 `git status` 应只剩被忽略产物与 W5/其他 Agent 的未跟踪文件（若有）。
