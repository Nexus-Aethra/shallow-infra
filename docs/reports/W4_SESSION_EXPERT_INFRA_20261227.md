# W4 交付报告：SessionManager / PageManager / ExpertCache / PredictorBridge + VramManager Residency 接线

- 日期：2026-12-27（晚间按 W6 Merge2 复审 `W6_MERGE2_W1234_AUDIT_20261227.md` 完成 Blocker/Major 修复并真机回归，见 §2.2）
- 工作树：`/home/wpp/si-wt/w4`（分支 `gpu/w4-session-expert`；已 fast-forward 合入 `gpu/execution-chain@0cd2858`，该合并态含 W1 `5320cff` + W2 `d7ca3fe` + W3 `8dff175` + W4 `a7a208a`/`db0670e`，以及 `d7d479b`/`0cd2858` 对 runner/编译的修复；本轮修复提交在 `0cd2858` 之上，**未 push**）
- 对应审核：`/home/wpp/si-wt/reviews/W6_PRELIM_AUDIT_20261227.md`（W6 初审）；`/home/wpp/si-wt/reviews/W6_MERGE2_W1234_AUDIT_20261227.md`（W6 Merge2 合并态复审，本轮关闭其 N-W4-GPU-SMOKE / N-W4-STREAM-ORDER / N-W4-REPORT-DRIFT）
- 构建/测试环境：`wpp-To-be-filled-by-O-E-M`（192.168.31.121，MI50 16GB gfx906），ROCm 6.3.3 env（`/home/wpp/shallow-infra-p0/env.sh`），g++ 15；CPU mock 后端 + 真机 gfx906 后端；真机步骤持 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock`，全程未启动 llama-server

---

## 1. 结论摘要

W4 四套主机可测基础设施（`SessionManager/SessionState`、`PageManager` 分页 KV+页池+预取+COW、`ExpertCache` 连续 slot 池+异步预取+slot_map 双缓冲+路由参数、`PredictorBridge` probs ring+CPU sidecar+文件/管道/mock 源）已全部接入顶层独立库 `shallow-infra-memory`（`si::memory::VramManager`，构造注入，无单例）的 lease/fence/Residency 状态机；W6 初审的 B3（编译断点）、B2（Residency 未接入）与 M1–M6 全部在代码层闭环。W6 Merge2 复审点名的 **N-W4-GPU-SMOKE（Blocker）与 N-W4-STREAM-ORDER（Major，W5 终审阻塞）已在本轮关闭**（修复对照见 §2.2），fake-backend 集成测试由 375 增至 **456 checks**（新增 81 个跨 stream 顺序/fence 断言），并新增真实 MI50 后端的 `--gpu` smoke（141 checks，rc=0）。

**CPU 测试结果（`bash engine/tests/run_w4_tests.sh`，退出码 0；日志 `reviews/logs/W6_MERGE3_20261227/01_w4_cpu.log`）：**

| 测试二进制 | checks | 覆盖 |
|---|---:|---|
| `test_session_state` | 115 | 会话生命周期、GDN/QSA/PLE/MTP 布局、mock 分配/释放、spill 语义 |
| `test_page_manager` | 207 | 页表、LRU 驱逐、host cold tier、预取、COW/tentative、双缓冲 block table |
| `test_expert_cache` | 95 | LRU/保护、slot_map 双缓冲、异步预取、路由参数、fence 扩容 |
| `test_predictor_bridge` | 60 | ring、sidecar、文件/FIFO/管道/mock 源、反馈计数 |
| `test_vram_w4_integration` | 456 | 真实 `VramManager` 状态机 + `FakeBackend` + mock copy 后端，14 组场景（原 10 组 + 新增 4 个跨 stream 顺序/fence 场景） |
| **合计 W4** | **933** | 全部 OK，`-Wall -Wextra` 零警告（W4 TU，日志 grep `warning:` 为 0） |

memory 独立库回归：`bash memory/tests/run_tests.sh` → `test_vram_manager: OK (59 checks)`、`test_vram_residency: OK (55 checks)`，合计 **114 checks**（本轮未改 `memory/` 任何文件）。

**真机状态（2026-12-27 晚实测，不再阻塞于 W1）**：合并态 `0cd2858` 已含 W1 真实后端 `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp` 与 `si_hip_gfx906_memory_backend()` 工厂；`run_w4_tests.sh --gpu` 在持锁下 **rc=0**（完整日志 `reviews/logs/W6_MERGE3_20261227/02_w4_gpu.log`）：真机 `backend=hip-gfx906 total=17,163,091,968 B free=17,142,120,448 B`，tiny 小 plan `VramManager init pools=26 pool_total=9,491,328 B`；专家 gate H2D 往返（19,584 B）+ 驱逐/重载 generation 递增、页面 D2H 驱逐/H2D prefetch 往返（8,192 B）、会话 GDN spill/resume 往返（4,096 B）、MTP commit shadow fence 释放全部通过；退出前断言 `live_leases=0 / used_bytes=0`，结束后 hygiene 全 OK（No KFD PIDs、VRAM 88,506,368 B 回到基线、无 engine 进程、`:8080` 未监听）。真机覆盖的是**小几何迁移链路与事件/fence 建序**，不等同 Qwen4-35B 全量性能/容量验收（后者归 W5）。

---

## 2. W6 初审问题逐条修复对照

| 审核 ID | 初审问题 | 本批修复 | 证据/测试 |
|---|---|---|---|
| **B3** 编译断点 | `vram_lease.hpp:20`、`vram_plan_builder.hpp:17` include 已删除的旧 `memory/vram_manager.hpp`；旧 `si::VramManager`、`instance()` | 两个头（及 `vram_host_backing.hpp`、`kv_page_store.cpp`）统一 `#include "shallow_infra/memory/vram_manager.hpp"`，namespace `si::memory`（文件内 `namespace mem = si::memory`）；全仓 W4 代码无 `VramManager::instance()`、无旧 `memory/vram_manager.hpp` 路径；`VramManager*` 全部构造注入（`SessionManager/PageManager/ExpertCache` 末参，默认 `nullptr` 走 mock） | `g++ -std=c++17 -I../memory/include` 全量编译；`grep -rn "VramManager::instance\|#include \"memory/vram" engine/*.cpp engine/*.hpp` 无命中（新路径 `shallow_infra/memory/...` 不算旧路径） |
| **B2** Residency 未真正接入 | PM/Expert/Session 只有字段占位，未调用状态机 | 三模块生产路径实际调用 `begin_load/begin_spill/poll_transitions/commit_speculative/rollback_speculative/release_after/poll_reap/set_tag/mark_dirty/activate/deactivate/pin/unpin`；`VramLeaseBroker` 统一封装，`broker_.poll()` 在 step/拷贝/销毁边界驱动 `poll_transitions + poll_reap`（`event_ready` 回调接 `ICopyBackend::eventReady`） | 接线点统计：PM 12 处、Expert 7 处、Session 7 处状态机调用，12 处边界 `broker_.poll()`；集成测试 ③④⑤⑥⑦⑧⑨ |
| **M1** `TestScratch` 误标 | `kv_page_store.cpp` 把多类分配统一记成 `TestScratch` | `ICopyBackend` 新增 `allocTagged(nbytes,Purpose,Owner,session)`（默认转 `alloc`）与 `pollRetired()`；`GpuCopyBackend::alloc` 走 `allocTagged(Custom, DeviceBackend, 0)`，**不再使用 `TestScratch`**；策略模块全部经 `VramLeaseBroker::acquireSlot/allocArena` 进入 `w4_*` 命名池并带正确 `Purpose`（KV→`KVCachePages`、GDN→`RecurrentStateSlots`、indexer→`IndexerCache`、MTP shadow→`SpeculativeState`、专家→`ExpertSlotPool`、控制面→`Custom`） | `grep TestScratch engine/*.cpp engine/*.hpp` 无代码命中（仅审核/注释历史说明）；集成测试 ② 校验池 `slot_bytes`，④⑦⑧ 校验池级 `live_leases/used_bytes` |
| **M2** 立即 `poll_reap(nullptr)` | `free_buf` 用 `release_after(id,0)+poll_reap(nullptr)` 立即回收，缺异步 fence | 删除 `poll_reap(nullptr)`；`free_buf` 仅在**同步释放路径** `release_after(id,0)`（调用方已 drain），reap 统一由 `broker_.poll()`/`pollRetired()` 在边界以 `eventReady` 回调驱动；异步路径一律 `release_after(id, copy_event)` / `freeArena(ptr,bytes,id,fence)` / `releaseSlot(id,fence)`，fence 未就绪不 reap | 集成测试 ③：fence=0x5151 时 `poll_reap(非就绪)` 返回 0、lease 仍在（Evicting、`live_slots==1`），fence ready 后才 reap；`memory` 库自带 fence 测试 55 checks |
| **M3** 专家 assignment 热路径扩容/释放 | `ensureAssignmentCapacity` 每 token/每层可能 alloc/free，且旧 buffer 释放未等 event | 容量倍增扩容（`max(cap*2, top_k*8)` 起步），扩容时旧 Arena lease 以当前 `p.assign_event` 为 fence 调 `freeArena(...,fence)` 再 `poll()`，不是每 token 分配；稳态 token 循环零 `alloc_calls` 增长 | 集成测试 ⑦：预热后记录 `vm.stats().alloc_calls` 与 `w4_control` 池 `used_bytes/live_leases`，30 轮 `planLayer+flushSlotMapAsync+pollSlotMap+setAssignmentsHost` 后三者完全不变（审核要求的 `stats().alloc_calls` 稳态不增长） |
| **M4** COW 逐页 host sync + 建序不足 | `cowTouchPage` D2D 后立即 `eventSync`，copy/compute stream 无依赖 | COW/tentative 拆到 `page_manager_tentative.cpp`（161 行）：D2D 前 `computeMarker()` + `eventWaitCopy(marker)` 让 copy stream 等 compute 旧写，D2D 后 `eventWaitCompute(ev)` 让后续 compute 等拷贝；**删除逐页 `eventSync`**，仅在 `commitTentative` 的 `waitCopies()` 边界排空；事件挂到新 PhysPage（Loading）由 `pollCopies` 释放 | 代码审查 + 集成测试 ⑤（rollback 后原页内容逐字节不变、新 lease 已回收、旧 lease generation 不变且不 dirty）；Merge2 又补齐驱逐/H2D 路径建序并经真机 smoke 验证（见 §2.2 缺口①） |
| **M5** MTP shadow 临时 alloc/free | `session_state_alloc.cpp` 逐次 `be_->alloc` + host sync，未走 speculative 账本 | shadow 全部改走 `w4_mtp_tentative` Arena（`Purpose::SpeculativeState`，`allocArena` 带 lease，大小由 builder 按 `sessions*bytesPerSessionDevice*5/4+4096` 预留 256B 对齐 headroom）；`beginTentative` 用 marker+`eventWaitCopy` 建序、D2D 后 `eventWaitCompute`，无逐 shadow host sync；`commit` 调 `commitSpeculative`（清 dirty + generation++）后 `freeArena`（**Merge2 起改为 shadow D2D event fence，见 §2.2 缺口③**）；`rollback` 用 restore 事件向量逐个 `rollbackSpeculative(lease, fence)`（丢脏不写回、fence 后回收），再 `broker_.poll()` | 集成测试 ⑨ + Merge2 `test_mtp_commit_stream_fence`：begin 后 tentative 池 `live_leases>0`；rollback 后池归零且 GDN marker 恢复 0x11、再次 rollback 安全 no-op；commit 后池归零且 0x33 修改保留 |
| **M6** 无 `HostBacking` 实现；GDN/indexer spill/resume 未闭环 | 未发现 `public HostBacking`；无 session/generation 迁移 ticket 与恢复测试 | 新增 `VramHostBacking : si::memory::HostBacking`（`vram_host_backing.hpp/.cpp`，52+48 行）：`alloc_host/free_host` 优先走 `IMemoryBackend::host_alloc/host_free`（真机 pinned host），无 backend 时 256B 对齐回退；`load_to_device/store_from_device` 解析 lease 指针+offset 后走 `ICopyBackend` 异步拷贝并返回与 `broker_.poll()` 同一套 event token；SessionManager 的 GDN/indexer/PLE/MTP spill/resume 实际经由该适配器传输，状态机调用留在 SessionManager（符合 `HostBacking` 契约注释）。冷 indexer 常驻策略 `spillColdIndexers(active_ids)` 落地：只 spill 非活跃会话 indexer，GDN 等其余状态不动 | 集成测试 ⑧：session a spill 后 `sessionLeaseCount==0`、`isSessionSpilled`、指针置空；resume 后 lease 数恢复、GDN marker 逐字节一致；`spillColdIndexers({a})` 只回收 session b 的 QSA/MTP indexer，b 的 GDN 指针不变，活跃 a 的 indexer 受保护 |
| 验收：session 释放无泄漏 | 审核 §5.3 | 批量 create×2 + alloc，destroy×2 后全局 `live_leases==0/used_bytes==0` 且每个 PoolStats `live_leases==0/used_bytes==0`；`vm.shutdown()` 后 `FakeBackend.live_bytes==0`（池容量在 manager shutdown 才释放） | 集成测试 ④ |
| 验收：MTP/COW rollback 无脏页 | 同上 | PM COW 与 Session MTP shadow 两条 speculative 路径分别覆盖（⑤⑨） | ⑤⑨ |
| 验收：页面置换内容一致 | 同上 | active=2 池，增长触发 lp0 D2H 驱逐（`markDirty+beginSpill`，完成后 `release_after` 回收），`prefetchPlan/applyCopies/waitCopies` reload 后逐字节 pattern 一致；新物理页 lease `generation>=2`、tag `block_id=逻辑页号`、`layer=2`、state=Ready | 集成测试 ⑥ |
| 验收：专家 eviction→reload 一致 + 旧 map 失效判据 | 同上 | 3 槽池确定性驱逐（`{1,2,3}`→`{4,5,6}`→reload 1 回到 slot0）；reload 后 `slotLeaseGeneration` 严格增大（全局单调 generation），slot_map host 中被驱逐专家为 -1、reload 后恢复；gate 前 128B 与 host canonical tier 逐字节一致。旧 map 条目必须结合 `(expert_id, slot, generation)` 判失效，不能只看 slot 下标复用 | 集成测试 ⑦ |
| 验收：PINNED/ACTIVE 拒绝 | 同上 | `pin` 后 `release_after` 返回 false 且 `pinned()`；`activate` 后同样拒绝，`deactivate` 后放行；fence 未就绪不 reap（见 M2） | 集成测试 ③ |
| 验收：fence 未就绪不 reap | 同上 | 见 M2 | ③ |
| 其余要求 | 禁词、ModelSpec 推导、文件拆分 | W4 新代码无任何 `hipMalloc/hipFree/hipHostMalloc/hipHostFree/hipMemGetInfo` **调用**（grep 命中仅为注释文字，见第 6 节）；池几何全部来自 `ModelSpec`/`StateLayout`，无 Qwen4 常量硬编码；COW 与 tentative 已拆 TU，最大生产文件 `page_manager.cpp` 705 行（Merge2 fence 修复后）、`session_state_alloc.cpp` 566 行 | 第 5、6 节 |

### 2.1 集成过程中额外发现并修复的真实缺陷

1. **专家池名悬垂指针（use-after-free）**：`expert_slot_pool.cpp` 的 `initPool` 用 `struct PoolBind { const char* name; }` 保存 `vram_pool::expertGate(L).c_str()` 等临时 `std::string` 的指针，初始化列表结束即悬垂（集成测试首次运行即抛 `missing pool ''`）；`issueExpertLoad` 的 `const char* pool_names[3]` 同样问题。已改为持有 `std::string` 成员/数组。该缺陷在 mock 单测中因池名查找路径未被 VRAM 分支覆盖而漏网，由 fake-backend 集成测试捕获。
2. **broker 释放路径在 manager 先 shutdown 时误走 copy 后端**：`VramLeaseBroker::freeArena` 在 `vram()==false`（manager 已 shutdown）但带非 0 lease 时回退 `be_->free_buf`，会对 `FakeBackend`/HBM 指针调 host `free`（集成测试析构顺序触发 SIGSEGV）。已收紧为：**只要带 lease_id，就只可能由 manager 释放；manager 不在时直接放弃，绝不路由到 copy 后端**；组合根必须保证模块先于 `VramManager` 析构（测试用 `VmCtx` 析构顺序固化该约束）。
3. **FIFO 源首个 writer 打开前永久 EOF（既有 bug）**：`predictor_sources.cpp` 对 FIFO 在首个 writer 打开前的非阻塞 `read()` 返回 0 被误判 EOF 并 latch，writer 后数据全丢。已按 `fstat` 识别 FIFO，n==0/错误不 latch eof，`poll()` 每次重试 `readAvailable()`；普通文件保持 tail-follow 语义。

### 2.2 W6 Merge2 复审修复（2026-12-27 晚，关闭 N-W4-GPU-SMOKE / N-W4-STREAM-ORDER / N-W4-REPORT-DRIFT）

合并态 `0cd2858` 上复审指出 2 个必须关闭项，本轮全部修复并真机回归：

| 审核 ID | 问题（合并态位置） | 修复 | 证据 |
|---|---|---|---|
| **N-W4-GPU-SMOKE（Blocker）** | `test_expert_cache.cpp:353-406` 的 `--gpu` smoke 以 `make_gpu_copy_backend(h)`（`vram=nullptr`）构造，被 `kv_page_store.cpp:38-47` 拒绝裸分配，抛 `ExpertCache: slot pool allocation failed`，进程 rc=134；runner 在 `set -e` 下于 GPU 段直接退出，hygiene 不执行 | 整体重写 `gpu_smoke()`：① `si_hip_gfx906_memory_backend()` 取真实 `IMemoryBackend*`，`memory_info()` 读实时 free 并按 16GB 规划常量 `16,635,482,079 B` 钳制、`reserve=256 MiB` 构建 tiny-synth 小 plan（`max_sessions=1/kv_pages=3/expert_slots=3/Q8_0/control=4MiB/tentative=4MiB`，关 workspace/staging）；② `VramManager vm; vm.init(plan, backend, &err)`；③ **同一 `vm`** 经 `gpu_set_vram_manager(&vm)`（先于 `gpu_create_hip`，使其复用而非自初始化 W1 test-scratch fallback）、`make_gpu_copy_backend(h,&vm)` 注入 `ExpertCache/PageManager/SessionManager`；④ 模块置于独立作用域，退出顺序 `be.reset()→gpu_destroy→gpu_set_vram_manager(nullptr)`，随后断言 `vm.stats()` 的 `live_leases=0/used_bytes=0` 才 `vm.shutdown()`；⑤ smoke 覆盖专家 gate 往返 + `{0,1}→{3,4,5}→{0}` 驱逐/重载（含 generation 递增与字节比对）、页面 D2H 驱逐/H2D prefetch 往返、会话 GDN spill/resume、MTP begin/commit fence 释放，每个 plan 后 `endStep()` 释放 demand pin（否则槽位 InUse/pins=1 不可驱逐） | 真机日志 `02_w4_gpu.log`：`GPU smoke rc=0`、`test_expert_cache: OK (141 checks)`；`live_leases=0/used_bytes=0` 断言通过；结束 `No KFD PIDs`、VRAM 88,506,368 B、`:8080 not listening`、`GPU hygiene clean`。runner 改造：helper `.so` 缺失**或** `nm -D` 无 `si_hip_gfx906_memory_backend` 符号时自动重建（旧 161K stale `.so` 缺 memory 符号）；`--gpu` 段 `set +e` 捕获 `GPU_RC` 后 `set -e`，**hygiene 始终执行**；KFD PID 用 `^[[:space:]]*[0-9]+[[:space:]]+` 判数据行，VRAM 用 `awk '/Used Memory/{print $NF;exit}'` 解析并按基线 97,353,728 B +256 MiB 容差判泄漏，`pgrep -af '[s]hallow-infra-engine'` 括号技巧防自匹配（`-x` 对超 15 字符 comm 失效），`ss -ltnp | grep :8080` 复核 |
| **N-W4-STREAM-ORDER（Major，W5 终审阻塞）** 缺口①：页面 D2H/H2D 建序 | `page_manager.cpp` 驱逐 D2H 未等 compute marker；H2D 完成后未 arm compute wait；D2H lease 以 fence=0 立即复用 | `evictVictim()` D2H 入队前 `computeMarker()`+`eventWaitCopy(marker)`（copy stream 等此前 compute 写），`d2hAsync` 后立即 `eventRelease(marker)`（wait 已由 copy stream 持有；失败路径也释放）；`applyCopies()` 的 H2D 成功后 `eventWaitCompute(op.event)`、D2D_COW 同样 arm compute wait、通用 D2H 分支补 marker→waitCopy→d2h；`pollCopies()` 完成分支重构事件生命周期：D2H 先 `releaseSlot(lid, ev)`（**fence=D2H event，不再是 0**）→ `broker_.poll()`（循环顶部已观测 `eventReady(ev)`，同次 reap）→ `eventRelease(ev)`；H2D/D2D 完成先 `eventWaitCompute(ev)` 再 release，然后置 Active，杜绝 compute 读到未完成页/槽位被立即复用 | 新增 `test_page_stream_order`（延迟事件下断言 marker→waitCopy→d2h 顺序；H2D 未 ready 时 `pollCopies()` 返回 false 且 loading_pages=1，ready 后 Active 且字节正确）与 `test_broker_fence_gated_release`（fence pending 时 `leaseReaped=false` 且同 hint `acquireSlot` 失败，ready+poll 后 reap 且可重取）；真机 page evict/prefetch 8,192 B 往返通过 |
| **N-W4-STREAM-ORDER** 缺口②：专家权重驱逐/重载 | `expert_cache.cpp` 驱逐 Ready 槽直接 `releaseSlot(...,0)+poll()`；`ExpertCache::waitForCompute()`（`expert_slot_pool.cpp:322-333`）已实现但**全仓零调用点**，copy stream 可能在 MoE compute 仍读权重时覆盖同槽 | `evictSlot` lambda 的 VRAM 块：驱逐前 `computeMarker()`+`eventWaitCopy(compute_fence)`（保证替换 H2D 不覆盖 MoE 仍在读的权重），三矩阵 `releaseSlot(..., compute_fence)` fence 释放；`broker_.poll()` 后若 marker 未 ready 则 `eventSync(marker)` 再 poll（槽位会被同 plan 的 load 经 `alloc_slot(hint)` 立即重取，必须先 reap；这是每个驱逐边界一次的同步，**不是逐 token 热路径同步**），最后 release marker。`planLayer()` 末尾（重建 slot_map host 后、return 前）调用 `waitForCompute(layer)`，为仍 Loading 的 prefetch H2D 事件 arm compute stream wait | 新增 `test_expert_stream_order`（prefetch `{2,3}` 触发 6 个 `eventWaitCompute`；驱逐时 marker→waitCopy→h2d 顺序断言）；真机 `{0,1}→{3,4,5}→{0}` 驱逐/重载 gen bump + 19,584 B 字节一致，且 smoke 显式调用一次 `waitForCompute(0)` 验证 W5 边界 API 可调用 |
| **N-W4-STREAM-ORDER** 缺口③：MTP commit shadow fence=0 | `session_state_tentative.cpp` commit 对 shadow lease `commitSpeculative()` 后立即 `freeArena(...,0)`，未保留/等待 shadow D2D event；rollback 路径已有 fence，commit 未对齐 | `DeviceShadow` 新增 `uint64_t copy_event` 保存 begin 时 shadow D2D 事件；`commitTentative()` 对每个 shadow：`commitSpeculative` → verify block 边界 `eventSync(s.copy_event)`（排空该 shadow D2D，fence 随即 ready）→ `freeArena(dev,bytes,lease,s.copy_event)`（**event fence，禁止 fence=0**）→ `broker_.poll()` → `eventRelease`；mock 分支同样 release 事件。`rollbackTentative()` 对齐并修事件泄漏：restore D2D 入队并 `eventWaitCompute` 后先 `eventSync` 全部 restore event，再 `rollbackSpeculative(lease, restore_ev)`（保留 fence 语义）+ poll，最后统一 release restore event 与原 shadow `copy_event`；begin 的两个分配/拷贝失败清理路径在 `copySync()` 排空后以 fence=0 释放（同步后合法）并释放事件 | 新增 `test_mtp_commit_stream_fence`（begin 的 D2D 后有 `eventWaitCompute`；commit 时每个 shadow event 先 sync 后 release；tentative 池 live=0）；真机 begin/commit 路径无崩溃、结束全局 `live_leases=0` |
| **N-W4-REPORT-DRIFT（Minor/文档）** | 旧报告仍写"W1 `gfx906_memory.cpp` 不存在、`gpu_hip.cpp` 是旧直连 HIP、GPU 冒烟阻塞于 W1、852 checks"，与 `0cd2858` 合并态不符；未标注真机/fence 残留 | 本报告 §1/§5/§6.3/§7/§8/§9 全部按合并态改写：W1–W4 已合入、CPU 933 checks、GPU smoke 真机 rc=0 实测数字与日志路径、三处 fence 修复说明、W5 保留约束（见 §8） | 本文件 |

**统一建序原语**：全部走 `ICopyBackend` 的 `computeMarker()` + `eventWaitCopy(marker)`（copy stream 等 compute marker，用于 D2H/权重驱逐前）与 `eventWaitCompute(event)`（compute stream 等 copy 事件，用于 H2D/D2D/COW/shadow restore 后）；事件 token 生命周期统一为"入队→fence 持有→`eventReady`/边界 `eventSync`→`broker_.poll()` reap→`eventRelease`"，禁止在异步路径 `release_after/freezeArena/releaseSlot` 传 fence=0（仅调用方已 `copySync/eventSync` 排空的同步释放路径允许）。fake 后端（`OrderBackend`，host memcpy + 结构化 `Rec{op,ev}` 日志 + 可延迟事件集合）在 CPU 侧把上述顺序固化为断言，不依赖真机时序。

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
shallow-infra-memory（memory/，namespace si::memory，W4 两轮提交均未改）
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
- **D2H 驱逐/spill（Merge2 补建序）**：入队 D2H 前先 `computeMarker()` + `eventWaitCopy(marker)`，保证 copy stream 在此前 compute 写（attention/KV kernel）完成后才读页；随后 `mark_dirty(true)` + `begin_spill(lease, d2h_event)`（仅 Ready→Spilling），完成回调清 dirty 并转 Ready；`pollCopies()` 观测到 `eventReady(d2h_event)` 后以 **d2h_event 为 fence** 调 `releaseSlot(id, ev)` 进入 Retiring/Evicting，同次 `broker_.poll()` reap 后才 `eventRelease(ev)`，槽位携带新 generation 复用。
- **H2D/D2D 完成建序（Merge2 补）**：H2D prefetch、D2D COW 入队后立即 `eventWaitCompute(copy_event)`，`pollCopies()` 完成分支再次 arm 同一 wait（幂等）后才置 Active；compute stream 不会在拷贝完成前读页/读 COW 目标。
- **专家驱逐 fence（Merge2 补）**：专家权重不可变、驱逐无 D2H，但驱逐/替换 H2D 前必须让 copy stream 等该层 compute marker（上一 token MoE 可能仍在读旧权重），三矩阵 lease 以该 marker 为 fence 释放；`planLayer()` 末尾统一对仍 Loading 的 prefetch H2D arm `waitForCompute(layer)`。
- **fence=0 的合法范围**：仅用于调用方已在边界 `copySync()/eventSync()` 排空 copy stream 的同步释放（如会话销毁 `copySync()` 后、beginTentative 失败清理）；任何异步 D2H/H2D/D2D/shadow 路径禁止 fence=0。
- **COW / MTP speculative**：新页/shadow 为独立 lease，`mark_dirty(true)`；`commit_speculative(id)` 清 dirty 并返回新 generation（lease 保留），commit 路径在 verify block 边界 `eventSync(shadow_d2d_event)` 后以**该 event 为 fence** `freeArena`（Merge2 起禁止 fence=0）；`rollback_speculative(id, restore_event)` 丢弃脏数据、不写回，restore D2D 先 arm compute wait、边界 sync 后再以 event fence 回收，原 lease 与页表映射不变。
- **保护**：`pin/unpin` 与 `activate/deactivate` 联动——Pinned/Active lease 被 `release_after` 拒绝（集成测试 ③ 固化）；专家 demand 期间 `activate`，`endStep()` 统一 `deactivate` 后才允许 LRU 驱逐。
- **回收边界**：`VramLeaseBroker::poll()` = `poll_transitions(eventReady)` + `poll_reap(eventReady)`，调用点包括 PM `pollCopies`/`reapRetired`、Expert `completeSlot`/`evictSlot`、Session spill/resume/freeOne/tentative 与各 step 边界；不存在 `poll_reap(nullptr)`。

### 3.4 三模块迁移要点

**PageManager（`page_manager.cpp` 705 行 + `page_manager_tentative.cpp` 161 行）**

- VRAM 模式构造时强绑定 `w4_kv_L<layer>` 池，`pool_dev_` 即池基址；`allocPhysical` 成功返回前 `acquirePageLease`（显式 hint=物理页号，tag `(layer, logical_page, -1)`）。
- 驱逐受害者（Merge2 建序）：`computeMarker`→copy stream `eventWaitCopy`→D2H 入队 → `markDirty+beginSpill(d2h_ev)`；`pollCopies` 观测 eventReady 后以 `d2h_ev` 为 fence `releaseSlot` + 同次 poll reap + release event，槽位才回 free_list。H2D 预取入队后 `beginLoad(h2d_ev)` 且 compute stream `eventWaitCompute(h2d_ev)`，`pollCopies` 完成分支再次 arm wait 后置 Active。
- block table 双缓冲走 `w4_control` Arena（`bt_lease[2]`），初始全 -1 表 H2D；COW 见 M4（D2D 前后 marker/wait 建序，`eventWaitCompute` 收尾）。
- 复用被驱逐槽位前 `waitCopies()`/`pollCopies()` 已完成 D2H 与 fence 回收，不存在双 lease/UAF；fence 未就绪时 `releaseSlot` 只进 Retiring，`acquireSlot(hint)` 对未 reap hint 返回 0（集成测试 `test_broker_fence_gated_release` 固化）。

**ExpertCache（`expert_cache.cpp` 229 + `expert_slot_pool.cpp` 573 + `expert_cache.hpp` 288）**

- 每个 MoE 层三个 FixedSlot 池（gate/up/down），`initPool` 校验 `slot_bytes/bytes` 与配置一致；`ESlot` 持有三矩阵 lease 与 up/down 索引，`LayerPool` 持有 map 双缓冲 lease 与 token assignment Arena lease。
- `issueExpertLoad`：装载前 `acquireSlot(hint=cache slot)` 三矩阵 lease + `set_tag(layer,-1,expert)`，H2D 后 `beginLoad`；demand 同步后 `broker_.poll()+activate`，prefetch 由 `completeSlot` poll 转 Ready。
- 驱逐（Merge2 建序）：Ready 槽 `deactivate` 后打 `computeMarker` 并让 copy stream `eventWaitCopy(marker)`（等该层上一 token MoE compute 读完权重），三矩阵 `releaseSlot(marker)` fence 释放；poll 后若 marker 未 ready 则在该驱逐边界 `eventSync(marker)` 再 poll，保证同 plan 紧随的 `alloc_slot(hint)` 能取回槽位（每驱逐一次边界等待，非逐 token）；专家权重不可变、无 D2H 写回。重载获得**新 generation**，`slotLeaseGeneration(layer,slot)` 供 kernel/上层判定 slot_map 旧条目失效（旧 `(expert→slot)` 映射必须与 generation 一起校验）。
- `planLayer()` 末尾自动调用 `waitForCompute(layer)`（`expert_slot_pool.cpp:322-333`，遍历该层 Loading 槽事件 arm compute wait，幂等）；W5 若在 `planLayer` 与 MoE launch 之间自行 `poll()` 把槽位置 Ready，仍须在 launch 边界再调一次 `ExpertCache::waitForCompute(layer)`（见 §8）。
- host canonical 源由 `setHostSource(layer, ExpertHostSource)` 注入（测试用 `makeExpertTier` 填充 Q8_0 字节）；设备侧只缓存，不持有权威副本。
- assignment 缓冲倍增扩容且旧 lease 以 `p.assign_event` 为 fence 释放（M3）。

**SessionManager（`session_state.cpp` 323 + `session_state_alloc.cpp` 566 + `session_state_tentative.cpp` 229 + `session_state_layout.cpp` 180 + `session_state.hpp` 394）**

- 每个 GDN/QSA/PLE/MTP 缓冲为命名池 lease，`SessionState` 保存 `lease/host_backing/spilled` 等字段；`freeOne` 先 `copySync()` 再批量 release、统一 poll。
- spill/resume（`spillLeaseToHost/resumeLeaseFromHost`，经 `VramHostBacking`）：compute marker 建序 → D2H → `markDirty+beginSpill` → 冷边界 eventSync + poll 完成 SPILLING→Ready → `releaseSlot(0)`+poll 回收 HBM；host 缓冲保留在 `host_backing`；resume 重新 `acquireSlot(hint=session id)` → H2D → `beginLoad` → sync/poll → 释放 host 缓冲。
- 常驻策略：`spillColdIndexers(active_ids)` 只 spill 非活跃会话的 QSA/MTP indexer（长上下文活跃会话 indexer 优先常驻 HBM），GDN/PLE/MTP state 不被该策略触动；`spillSessionState(id, include_indexer=true)` 为整会话冷迁移。
- MTP tentative 见 M5，独立 TU；Merge2 起 `DeviceShadow` 保存 shadow D2D `copy_event`，commit 在 verify block 边界 sync 后以该 event 为 fence `freeArena`（禁止 fence=0），rollback 的 restore D2D event 同样作为 `rollbackSpeculative` fence，且所有 event token（restore + 原 shadow）在 reap 后统一 release，修复原先事件 token 不释放的泄漏。
- 说明：`spillSessionState` 目前是**冷会话/显式调用**的迁移能力，尚未接 LRU 自动策略（W5 由调度器按会话活跃时间与显存水位调用）；审核提到的"迁移 ticket"在本实现中体现为 `host_backing` 指针 + lease 标签（session id/layer）+ generation，W5 若需要跨进程/重启 ticket，可在 `VramHostBacking` 上扩展序列化，不影响当前接口。

**PredictorBridge（`predictor_bridge.*` + `predictor_sources.cpp`）**：纯 CPU ring/sidecar/源，不分配显存，不参与 Residency；FIFO 修复见 2.1。

---

## 4. 显存口径与预算推导（16GB MI50）

### 4.1 权威口径（禁止使用 `rocm-smi --showproductname` 的 "Radeon Instinct MI50 32GB" 误标字符串）

- `rocm-smi --showmeminfo vram`：total **17,163,091,968 B**（15.984 GiB）；Merge2 审计时 idle baseline used **97,353,728 B**（runner hygiene 阈值沿用该值 +256 MiB），本轮修复后两次实测跑前/跑后均为 **88,506,368 B**（驱动/桌面占用的正常波动，均远低于阈值）。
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

生产代码（`engine/`，合计 **6,154 行**含头文件，Merge2 fence 修复后）：

| 文件 | 行数 | 职责 |
|---|---:|---|
| `vram_pool_names.hpp` | 64 | 全部 `w4_*` 池名唯一来源 |
| `vram_lease.hpp/.cpp` | 97/174 | `VramLeaseBroker`：lease/Arena 封装、tag/dirty/load/spill/speculative/poll |
| `vram_plan_builder.hpp/.cpp` | 135/344 | `BudgetPlan`+`StateLayout`+几何/预算推导 |
| `vram_host_backing.hpp/.cpp` | 52/48 | `mem::HostBacking` 适配器（host staging + lease 偏移拷贝） |
| `kv_page_store.hpp/.cpp` | 153/305 | `ICopyBackend`、mock/GPU 实现、`HostPageStore`、allocTagged/pollRetired |
| `page_manager.hpp/.cpp` | 301/705 | 分页 KV 池/页表/LRU/预取/spill/block table 双缓冲；Merge2 补 D2H/H2D/D2D 跨 stream 建序与 event fence 释放 |
| `page_manager_tentative.cpp` | 161 | COW touch/commit/rollback + compute/copy event 建序（从 PM 拆出） |
| `session_state.hpp/.cpp` | 394/323 | 会话状态结构（`DeviceShadow.copy_event`）、生命周期、构造注入 |
| `session_state_layout.cpp` | 180 | ModelSpec→会话设备几何 |
| `session_state_alloc.cpp` | 566 | 设备分配/释放、GDN/indexer/PLE/MTP spill/resume、冷 indexer 策略 |
| `session_state_tentative.cpp` | 229 | MTP shadow 事务 commit/rollback（从 alloc 拆出）；Merge2 改 event fence 释放并修事件泄漏 |
| `expert_cache.hpp/.cpp` | 288/229 | 专家缓存门面、plan、slot_map、路由参数；Merge2 补驱逐 compute marker 建序与 planLayer 末尾 waitForCompute |
| `expert_slot_pool.cpp` | 573 | 三矩阵 slot 池、异步装载/驱逐、双缓冲、assignment Arena |
| `predictor_bridge.hpp/.cpp` | 259/353 | probs ring、sidecar、源抽象、反馈 |
| `predictor_sources.cpp` | 221 | 文件/FIFO/管道/mock 源（含 FIFO EOF 修复） |

测试与脚本：`tests/test_session_state.cpp` 223、`test_page_manager.cpp` 242、`test_expert_cache.cpp` 615（含真实 MI50 `gpu_smoke()`）、`test_predictor_bridge.cpp` 259、`test_vram_w4_integration.cpp` 1,098（14 组场景，含 `OrderBackend` 延迟事件顺序夹具）、`w4_test_util.hpp` 73、`run_w4_tests.sh` 167。

体量结论：最大生产文件 `page_manager.cpp` 705 行（Merge2 fence 修复 +23 行；COW 已拆出 161 行）；`session_state_alloc.cpp` 566 行（tentative 229 行独立 TU）；`expert_slot_pool.cpp` 573 行。均在单文件 ~600–800 行软目标内；测试文件 `test_vram_w4_integration.cpp` 1,098 行但为 14 个独立场景的线性夹具，W5 可按场景再拆，不阻断。

---

## 6. 合规自检

### 6.1 禁止直接 HIP 调用

对全部 W4 自有 `.hpp/.cpp`（排除 W1 的 `gpu_hip.cpp` 与 `memory/` 库）执行：

```bash
cd /home/wpp/si-wt/w4/engine
grep -nE "hipMalloc|hipFree|hipHostMalloc|hipHostFree|hipMemGetInfo" \
  vram_* kv_page_store.* page_manager* session_state* expert_* predictor_* \
  tests/test_*.cpp
```

合并态下命中 6 行且全部是**注释**（`vram_plan_builder.hpp` 3 行说明口径、`kv_page_store.cpp/.hpp` 各 1 行说明物理分配经 VramManager/helper ABI、W2/W3 带入的 `tests/test_gpu_qsa_attention.cpp` 1 行注释），无任何调用语句；Merge2 新增的 fence 代码只使用 `ICopyBackend` 的 event/marker 抽象，未引入 HIP 调用。W4 设备内存全部经 `si::memory::VramManager` lease；拷贝经 `ICopyBackend`（mock 或 W1 `gpu_*` C ABI 薄封装）。

### 6.2 旧 API / 单例

- 无 `VramManager::instance()`；无 `#include "memory/vram_manager.hpp"`（旧 `engine/memory/` 布局）；统一 `shallow_infra/memory/vram_manager.hpp`。
- 无 `TestScratch` 目的的代码分配（grep 仅注释）。
- 无 Qwen4 层/专家/hidden 硬编码：所有几何来自 `ModelSpec`/`ModelLayout`，tiny 与 Qwen4 两例由同一 builder 推导并由测试固化。

### 6.3 构建与测试复现

```bash
cd /home/wpp/si-wt/w4/engine
source /home/wpp/shallow-infra-p0/env.sh
bash tests/run_w4_tests.sh            # CPU 5 套 933 checks，退出码 0
bash tests/run_w4_tests.sh --gpu      # CPU 933 + 真机 smoke 141 checks，持 flock，结束 hygiene
```

runner 是唯一权威构建入口：`W4_SRCS` 含 16 个 TU（`page_manager_tentative/vram_lease/vram_plan_builder/vram_host_backing/session_state_tentative/gpu_matmul_ops` 等），g++ 编 `gpu_hip.cpp` 为 `build/w4/gpu_hip.o`（`-I. -I../memory/include -I../plugins/.../cpp`），链接 `memory/build/libshallow_infra_memory.a`（缺失自动 `bash ../memory/build_memory.sh`）与 helper `libshallow_infra_hip_gfx906.so`（缺失或 `nm -D` 无 `si_hip_gfx906_memory_backend` 符号时自动 `bash ../plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh` 重建），RPATH 指向 helper 与 `$ROCM_PATH/lib`。单独重编某测试时复用脚本内同一组参数与 `W4_SRCS`，不要漏 `gpu_matmul_ops.cpp`。

`--gpu` 段（Merge2 改造）：`set +e` 捕获 flock 内 smoke 的 `GPU_RC` 后恢复 `set -e`；无论 smoke 成败都执行 hygiene（KFD PID 正则、VRAM 基线容差 256 MiB、`pgrep -af '[s]hallow-infra-engine'`、`:8080` 监听），任一失败置 `FAIL=1` 并在末尾统一 `exit 1`，不会被 `set -e` 提前跳过。`test_expert_cache` 默认仍走 mock；仅当环境变量 `W4_GPU_TEST=1` 时执行真实 MI50 `gpu_smoke()`（runner 在 flock 子 shell 内传入）。

`engine/build_engine.sh` 用 `for src in *.cpp` glob 收集 TU 且 cherry-pick 已含 memory 库 include/链接，新增 TU 自动纳入，无需改脚本；其旧 `memory/*.cpp` 路径残留见 §7.2 第 7 条（W5 清理）。

---

## 7. 真机状态、清理确认与已知限制

### 7.1 真机回归结果（2026-12-27 晚，Merge2 修复后）

- 命令：`flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c '...'`（由 `run_w4_tests.sh --gpu` 在 flock 子 shell 内执行 smoke；未在 runner 外套同锁，避免子进程新 fd 与外层互斥死锁），完整日志 `/home/wpp/si-wt/reviews/logs/W6_MERGE3_20261227/02_w4_gpu.log`；CPU 全量日志 `01_w4_cpu.log`。
- 设备口径：`si_hip_gfx906_memory_backend()` 返回 `name=hip-gfx906`，`memory_info()` total=17,163,091,968 B（15.984 GiB）、smoke 启动时 free=17,142,120,448 B；tiny plan `VramManager init pools=26 pool_total=9,491,328 B`，注入后日志 `used=0 B live_leases=0`。
- 真机迁移项全部通过：专家 gate 槽 H2D 回读 19,584 B 逐字节一致；`{0,1}→{3,4,5}→{0}` 驱逐/重载后 `slotOfExpert(0,0)` 有效且 lease generation 严格增大、回读一致；页面增长触发 lp0 D2H 驱逐（`evictions_to_host=1`）后 H2D prefetch 回读 8,192 B 一致；会话 GDN 4,096 B spill/resume 一致；MTP begin/commit 走真实 shadow D2D + event fence 释放无异常。
- 释放断言：模块作用域结束、`gpu_destroy` 并解除注入后，`vm.stats()` 断言 `live_leases=0` 且 `used_bytes=0` 通过，随后 `vm.shutdown()`；进程退出后 hygiene：`rocm-smi --showpids` → **No KFD PIDs currently running**；`--showmeminfo vram` Used=**88,506,368 B**（与跑前基线一致，runner 阈值 97,353,728+256 MiB）；`pgrep -af '[s]hallow-infra-engine'` 无残留；`ss -ltnp | grep :8080` 无监听；全程未启动 llama-server。
- 边界说明：真机 smoke 用 tiny-synth 小几何（池总量约 9.5 MB）验证**链路、事件建序与 lease 生命周期**；未覆盖 Qwen4-35B 真实权重体量、400K 上下文水位、多会话与性能指标，这些属 W5 集成与容量验收。`gpu_hip.cpp` 进程退出后 HIP context 由驱动回收（rocm-smi 已回基线），不构成 lease 泄漏。

### 7.2 已知限制

1. **W5 管理器所有权（B-W5-MANAGER-OWNERSHIP，不归 W4 改 `gpu_hip.cpp`）**：合并态 `gpu_hip.cpp` 仍保留文件静态 `s_default_vram`（:84）与注入空指针 fallback（:186）、`gpu_alloc()` 的 `TestScratch` 兼容池（:272-276）以及多处 `reap_all()`（:228/:263/:281/:300）。W4 smoke 已通过 `gpu_set_vram_manager(&vm)` 在 `gpu_create_hip` 前注入外部 manager 绕过该 fallback，且 `gpu_destroy` 不 shutdown 外部 manager；W5 须由 EngineRuntime 唯一持有正式 `VramManager`（ModelSpec/StateLayout + 实时 `memory_info()` 钳制的正式 plan），移除或严格限制 test lane fallback，热路径不得沿用 `reap_all()`（依赖调用方同步）。
2. **MTP shadow 全量复制**：`beginTentative` 对每会话全部可变 buffer 做 D2D shadow（Qwen4 约 600 MiB/会话量级，builder 按 1.25× 预留 tentative Arena）；W5 可按 verify 块改为逐 buffer/逐页双缓冲，API 不变。
3. **`VramManager` 控制面非线程安全**：所有 lease/状态机调用约定在同一控制线程（token 边界）；`PredictorBridge` 的 CPU sidecar 线程只通过 ring 传递预测，不直接碰 lease。
4. **ring 为可页主机内存**：`PredictorBridge` probs ring 当前用普通 host 内存（CPU sidecar 共享），未使用 pinned host；若 W5 要零拷贝 DMA 需另接 `HostBacking::alloc_host(pinned=true)`。
5. **MoE kernel 与 W4 缓存的 launch 接线归 W5**：合并态 `gpu_moe_grouped`（`gpu_hip.cpp:489`，支持 Q8_0/Q4_K/Q5_K/Q6_K）已由 W2/W3 提供；ExpertCache 只负责权重/槽位/路由参数与事件，W5 在 MoE launch 边界把 `buildMoeArgs()` 的槽位/映射交给 kernel，并必须在 launch 前调用 `ExpertCache::waitForCompute(layer)`（见 §8）。
6. **tiny 配置 Q4_K 不对齐**：tiny hidden192/ff96 不满足 Q4_K 行 256B 对齐，builder 会明确报错并提示 `expert_w_type=8`；这是配置约束而非 bug。
7. **旧 `engine/build_engine.sh` 的 memory 路径循环**：审核提到脚本内仍有旧 `memory/*.cpp` 路径残留（与 cherry-pick 带入的新 `MEMORY_INC/MEM_LIB` 并存），属 W5 构建清理范围；W4 测试脚本与 `memory/build_memory.sh` 路径已验证可用。
8. **`docs/STATE.md` 未更新**：按冻结要求 W4 不修改该文件，由 W5 统一更新状态索引。
9. **`HostBacking` 采用内联+适配器而非策略类继承体系**：SessionManager 的 spill/resume 经由 `VramHostBacking` 适配器完成；PageManager 的 host cold tier 与 Expert host source 目前是各自的 `ICopyBackend`/host 指针实现（语义等价但未强制继承 `HostBacking`），W5 可在不改变状态机的前提下让三者统一到该接口。
10. **专家 eviction 不写回**：专家权重为不可变 host canonical 副本，驱逐只释放 lease（无 D2H）；这是设计语义，不是遗漏。

---

## 8. W5 对接顺序建议

1. **W1 已合入（`0cd2858`），W5 承接管理器所有权（B-W5-MANAGER-OWNERSHIP）**：`gfx906_memory.cpp`（`IMemoryBackend` 全部方法 + `si_hip_gfx906_memory_backend()` 工厂，物理 `hipMalloc/hipFree/hipHostMalloc/hipHostFree/hipMemGetInfo` 只允许出现在该文件）与 `gpu_hip.cpp` 薄封装均已在合并态。W5 须让 EngineRuntime 唯一持有正式 `VramManager`，在 `gpu_create_hip` **之前** `gpu_set_vram_manager(&vm)` 注入（W4 smoke 已验证该顺序：gpu_hip 复用外部 manager，`gpu_destroy` 不 shutdown 它），并移除/严格限制 `gpu_hip.cpp` 的文件静态 `s_default_vram` 空指针 fallback、`gpu_alloc()` 的 `TestScratch` 兼容池与各错误/销毁路径的 `reap_all()`；W4 未改 `gpu_hip.cpp`，该收口归 W5。
2. **EngineRuntime 组合根**：`IMemoryBackend*`（工厂返回）→ `memory_info()` 取实时 free 并以 `kMi50PlanningUsableBytes=16,635,482,079` 钳制 → `VramManager::init(buildVramBudgetPlan(...).plan, backend, err)`（`usable_bytes=0` 走 15.493 GiB 常量，reserve 按 W5 正式口径，不再用 smoke 的 256 MiB 小 reserve）→ `GpuCopyBackend(h, &vm)`（或等价 `ICopyBackend`）→ 把同一 `vm` 与 copy backend 注入 `SessionManager/PageManager/ExpertCache`；构造顺序：manager → copy backend → `gpu_create_hip` → PM（按 attention 层）→ SessionManager（attach PM）→ ExpertCache。
3. **池名/容量契约验收**：启动日志打印 `BudgetPlan` 每池 `name/purpose/kind/slot_bytes/bytes` 与 `StateLayout` 几何；PM/Expert 构造期的强校验作为第一道断言。Qwen4 正式 plan（400K 上下文、Q4_K 专家）按 §4.3 几何核算，indexer 池与 KV 页池超配时依赖运行期驱逐/spill，不得用硬编码绕过。
4. **真机迁移验收（持 `/home/wpp/si-wt/.gpu_test.lock` flock，不启动 llama-server）**：W4 `run_w4_tests.sh --gpu` 已通过 tiny 几何真机 smoke（见 §7.1，日志 `02_w4_gpu.log`）；W5 在此之上补 Qwen4 量级/多会话/长上下文：H2D/D2H/D2D、COW/MTP rollback、专家 evict/reload（expert_id+generation）、GDN/indexer/PLE/MTP spill/resume、会话销毁水位与 `live_leases=0/used_bytes=0`，并保留结束 hygiene（No KFD PIDs、`:8080` 未监听、VRAM 回基线）。可选：为 `test_vram_w4_integration` 增加 `W4_MEM_BACKEND=gfx906` 选择，用真实工厂替换 `FakeBackend`，断言逻辑不变。
5. **【硬约束】MoE launch 边界必须调用 `ExpertCache::waitForCompute(layer)`**：`planLayer()` 末尾已自动为仍 Loading 的 prefetch H2D arm compute stream wait（`expert_cache.cpp`），但该方法只覆盖 plan 时刻的事件；若 W5 在 `planLayer` 之后、MoE kernel launch 之前调用 `cache.poll()`/`completeSlot` 把槽位置 Ready（或存在跨层/跨 step 的在途 H2D），**必须在每个 MoE 层 kernel launch 前显式调用 `ExpertCache::waitForCompute(layer)`**（`expert_slot_pool.cpp:322-333`，幂等，返回 arm 的等待数），确保 compute stream 等待该层全部专家 H2D 事件；专家驱逐侧的 marker→`eventWaitCopy` 建序已在 W4 落地，W5 不得绕过 `evictSlot` 直接 `releaseSlot(...,0)` 复用槽位。同理，任何页面/会话 copy 完成后由 compute 读取的边界，依赖 `eventWaitCompute` 已在 `applyCopies/pollCopies` 与 tentative commit/rollback 内 arm，W5 不要在未等待时直接复用 lease。
6. **策略接线**：调度器按会话活跃时间调用 `spillColdIndexers/spillSessionState`，按显存水位调用 PM prefetch/evict 与 ExpertCache `planLayer`；指标接 `VramManager::stats()`（`live_leases/retired_leases/used_bytes/alloc_calls/generation_bumps`）与模块 `layerStats/globalStats`。N-W4-INDEXER-POLICY（长上下文热度/配额排序）与 N-W4-HOSTBACKING-SCOPE（三类 host tier 是否统一 `HostBacking` 契约）为 W5/后续设计项，不在本轮修复范围。
7. **构建收口**：清理 `build_engine.sh` 旧 memory 路径循环；确认 qwen4-core 插件静态编入 `memory/src/*.cpp` 与链接 `.a` 的等价性（审核 m5）；`bundle.clevis` 仍保持两个插件，不新增 memory 插件。

---

## 9. 提交与清理

- 初审提交（`db0670e`，已在合并历史）仅含 W4 自有文件：`engine/vram_*`、`engine/kv_page_store.*`、`engine/page_manager*`、`engine/session_state*`、`engine/expert_*`、`engine/predictor_*`、`engine/tests/*` 与本报告。
- **Merge2 修复提交（本轮，位于 `0cd2858` 之上，未 push）仅改动 7 个代码/测试文件 + 本报告**：`engine/page_manager.cpp`、`engine/expert_cache.cpp`、`engine/session_state.hpp`、`engine/session_state_tentative.cpp`、`engine/tests/test_vram_w4_integration.cpp`、`engine/tests/test_expert_cache.cpp`、`engine/tests/run_w4_tests.sh`、`docs/reports/W4_SESSION_EXPERT_INFRA_20261227.md`。未改禁改文件 `engine/qwen4.cpp`、`engine/main.cpp`、`engine/gpu_hip.cpp`，未改 `memory/` 库、`expert_slot_pool.cpp`（`waitForCompute` 原已存在，仅新增调用点）、主仓 `/home/wpp/shallow-infra` 与 w1/w2/w3/w5 worktree。
- 实测日志在 worktree 外（不入库）：`/home/wpp/si-wt/reviews/logs/W6_MERGE3_20261227/01_w4_cpu.log`（CPU 933 checks rc=0）、`02_w4_gpu.log`（`--gpu` rc=0、smoke 141 checks、hygiene 全 OK）；更早的 fence 开发期日志 `w4_cpu_after_fence.log` 已被 `01_w4_cpu.log` 取代。
- `memory/build/`、`build/`、helper `.so`（`plugins/.../build/`）被 `.gitignore`（`**/build/`、`*.o`、`*.so`）忽略，构建产物不入库；临时编译日志 `/tmp/w4_helper_build.log` 不影响工作树。
- 未 `push`；提交后 `git status` 应只剩被忽略构建产物（W5 在 `/home/wpp/si-wt/w5` 独立 worktree 构建，与本树无关）。
