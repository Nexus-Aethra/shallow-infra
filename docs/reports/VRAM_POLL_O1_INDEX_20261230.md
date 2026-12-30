# VramManager Poll O(活跃待办) 精确索引优化（消除红黑树全表扫描）

## 1. 背景与根因
模式 A 下，每个 token 中 `VramLeaseBroker::poll()` 被高频调用（10 个 QSA 层 `PageManager::pollCopies()` 首行、专家槽位池分配/加载/淘汰等路径）。
`VramManager::poll_transitions()` 与 `poll_reap()` 原本每次都全表遍历 `impl_->leases`（`std::map<uint64_t, LeaseRec>` 红黑树）：
- `poll_transitions` 扫描所有 live lease 跳过 `!has_pending`；
- `poll_reap` 再次扫描所有 lease 跳过 `live`；
即使没有任何迁移或待回收租约，每次调用仍要对数万条散落内存的红黑树节点做两轮 cache miss 遍历，单次实测约 550 µs（细分探针实测 `waitCopies` 中 `eventSync` 调用次数为 0、`Loading` 页数为 0，550 µs 全部落在 `pollCopies -> broker_.poll()` 内）。

## 2. 改动（仅 `memory/src/vram_manager.cpp`）
在 `Impl` 内维护两个精确增量有序集合：
- `std::set<uint64_t> pending_ids`：精确等于当前 `live && has_pending` 的 lease id 集合；
- `std::set<uint64_t> dead_ids`：精确等于当前 `!live` 的 retired lease id 集合。

维护点覆盖全部状态变更路径（shutdown 清空、retire_locked、free_resources_locked、begin_load、begin_spill、poll_transitions、poll_transition）。`poll_transitions` 与 `poll_reap` 只遍历上述小集合，且集合为 `std::set`（key 升序），遍历顺序、event_ready 查询顺序、状态迁移顺序、返回值与原版红黑树中序遍历 100% 等价。pending 为空时 `poll_transitions` 直接 O(1) 返回。

## 3. 测试与验证
- **官方 W4 CPU 单元测试**：7/7 全部 PASS（`test_session_state`、`test_page_manager`、`test_expert_cache`、`test_predictor_bridge`、`test_vram_w4_integration`、`test_w7_expert_sync`、`test_moe_slotmap_opt`），全部链接含本次改动的 `libshallow_infra_memory.a`（worktree 需先以 `SI_MEMORY_BUILD_LEGACY_STATIC=1` 生成 `.a` 再编译运行 7 个测试二进制；未预生成 `.a` 直接跑 `run_w4_tests.sh` 会因脚本未自动带该 env 报 `.a` 找不到，单独编译出的 7 个测试二进制随后均已全绿）。
- **20 万步随机差分模糊测试**：对原版 `vram_manager.cpp` 与优化版在相同随机种子下交错执行 `alloc/release/release_after/release_now/begin_load/begin_spill/poll_*/commit_speculative/rollback_speculative` 及 3 次 shutdown/reinit，每步滚动哈希所有操作返回值与周期抽样的 lease_info/lease_valid/pool_bytes：
  - 原版、优化版、优化版(ASan+UBSan `-fno-sanitize-recover=all` + LSAN) 三者 `FINAL_HASH=ab5c588cad796f8d` 完全一致，`fake_live=0`（零泄漏），Sanitizer 0 报告。
- **整模型纯墙钟 A/B**（Qwen4-35B-A3B、MI50、模式 A、PR #44–#47 已合并正式主干后端 `.so`；`LD_LIBRARY_PATH` 切换仅重链 `vram_manager.cpp` 不同的 `libshallow_infra_engine_core.so`，sha256 不同；`MEAS_TOKENS=340 SI_W5_POSITIONS=512`；单次 flock 锁内 A1 B1…A5 B5 交错、零 `LD_PRELOAD`）：
  - BASE 逐轮 ms：20.035, 20.466, 21.124, 21.125, 20.989（均值 20.7478 ms，对应 20.748 → 19.815 ms/token 中 BASE 均值 20.748 ms，按 1000/ms 折算 TPS 48.20）
  - OPT 逐轮 ms：19.691, 19.790, 19.729, 19.969, 19.897（均值 19.8152 ms，即 20.748 → 19.815 ms/token，按 1000/ms 折算 TPS 50.47）
  - **净省 0.9325 ms/token（+4.71% TPS）**，且 `max(OPT)=19.969 < min(BASE)=20.035` 两组完全不重叠。
  - 10 轮（5 BASE + 5 OPT）全部 340 个 greedy `ids` 100% 一致，`runtime.expert_cache.mode_a_enabled=true`，两组 `mode_a_steps` 均为 13120。

## 4. 非阻塞说明与后续演进
- `pending_ids`/`dead_ids` 使用 `std::set`，在插入时会做一次小内存分配（仅在有 pending/dead 项时发生；稳态下集合常为空，零分配）。
- 后续若做进一步数据结构演进，可将 `LeaseRec` 放入连续 slab 池并改用侵入式双向链表挂接 pending/retired 头，进一步消除分配并保持 O(1) 挂接/摘除；或演进为独立后台 event reaper 线程做 push 驱动（需严格管理 event 生命周期竞态与锁顺序）。


## 5. Follow-up：强异常安全（P0-2）加固（修复审核 B1–B3）
PR #48 原 `std::set`/`vector` 堆分配在极端 `bad_alloc` 下若发生在字段部分改写之后会留下撕裂态。本修复保证所有可抛分配均先于任何状态修改并 `try/catch` 捕获：
- `begin_load` / `begin_spill`：先 `try { pending_ids.insert(id); } catch (...) { return false; }` 再改任何 `rec` 字段；
- `retire_locked` 改返回 `bool`：函数首行 `try { dead_ids.insert(id); } catch (...) { return false; }`（先于 `live`/`pending_ids`/`state` 修改），三个调用方 `release`/`release_after`/`rollback_speculative` 均改为 `retire_locked` 成功后再写 `refcount=0` / `dirty=false`（失败直接 `return false`，状态与调用前完全一致）；
- `poll_transitions`：`done.reserve` + `push_back` 收集段包 `try/catch (...) { return 0; }`，抛出时不做任何状态迁移直接返回 0；
- `init` 在 `leases.clear()` 旁防御性补 `pending_ids.clear(); dead_ids.clear();`。

新增常驻测试 `memory/tests/test_vram_manager_poll_throw.cpp`（仿照 `test_vram_adapter_throw.cpp` 的 one-shot `operator new` 倒计时注入）：
- 覆盖 `begin_load`/`begin_spill`/`release`/`release_after`/`rollback_speculative`/`poll_transitions` 全部注入点，验证无异常逃逸、失败后所有 `lease_info` 字段（含 `state`/`dirty`/`generation`）和池字节统计不变、不提前置 Ready、重试可正常完成并回收；
- 普通构建与 ASan+UBSan+LSan 构建均 **125 checks 全过、0 报告**；同一测试链接未修复的 PR #48 `vram_manager.cpp` 时实测复现失败退出（非零退出码），证明测试可有效拦截 B1–B3；
- 修复后正常路径 20 万步差分模糊测试 `FINAL_HASH` 仍与原版完全一致（`ab5c588cad796f8d`）。
