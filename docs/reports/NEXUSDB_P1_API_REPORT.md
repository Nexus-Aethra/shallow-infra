# NexusDB P1 API / 事务 / 持久化 / PLE 支撑实现报告

- 日期：2026-12-25（CST）
- 仓库：`/home/wpp/nexus/NexusDB`，独立 worktree `/home/wpp/nexus/NexusDB/.worktrees/feat-auto-20261225-462e21a1`，分支 `feat/auto-20261225-462e21a1`
- 基线：main `2263b60b7e88ca54aca3326b3e1bc404fff1e28e`（未改 main；本轮只在新 worktree/分支开发）
- 本地提交 / PR：本地提交 `33cdd591f70f908f81aa1748d36592fae557a256`；已推送 `origin/feat/auto-20261225-462e21a1`，创建 draft PR #76：https://github.com/Nexus-Aethra/NexusDB/pull/76 （`isDraft=true`/`OPEN`/base=`main`；未合并；详见 §9）
- 目标：在 NexusDB 仓库直接实现 ARCHITECTURE §10 的 P1 能力缺口（不等待上游、不在 Shallow Infra 内 fork、不实现 Shallow Infra 运行时）

## 0. 结论摘要

| 完成标准 | 状态 | 证据 |
|---|---|---|
| 新 worktree/分支本地提交并推送 feature 分支、创建 draft PR；main/其他仓库未动、未合并 | **完成** | commit `33cdd59`；远端 `feat/auto-20261225-462e21a1`=`33cdd59`；draft PR #76 https://github.com/Nexus-Aethra/NexusDB/pull/76；`origin/main`/本地 main=`2263b60`；未合并、未改 main、未删分支（§9） |
| 公开 PageSpace 固定页 class/lease/借用视图/批量读写/并发 epoch 回收/统计与错误码；测试无 UAF/泄漏/字节精确/并发；对比 Table 基准 | **通过** | `src/page_space/*`；`tests/p1_pagespace.rs` 7/7；`examples/p1_bench.rs` 真实 3 轮数据（§5） |
| ephemeral/relaxed 模式、多键原子批写、savepoint/rollback、namespace 配额/回收与指标；原子性/回滚/无盘写/无 fsync 测试 | **通过** | `tests/p1_transactions.rs` 8/8；fault injection 逐点；strace 证据（§6） |
| 根 `nexusdb` 重导出 PLE、热 lookup/prefetch；单张量 `--tensor`/`pack_tensor`；合成 GGUF/safetensors 构建/原子文件/mmap/prefetch/CRC 测试 | **通过（合成小张量）** | `src/ple_support.rs`；`crates/ple/src/import/pack.rs`、`bin/ple_tool.rs`；`tests/p1_ple.rs` 1/1；`ple` crate 测试 11+12+9 通过 |
| 报告记录 API/语义/兼容性/基准/限制/未验证项，全部声明有命令/输出证据 | **本报告** | 各节命令与原始输出摘录；真实 Qwen4 大表 pack **未验证**（§7） |
| 现有测试不回归 | **通过** | `cargo test --workspace --no-fail-fast` exit 0（§4）；`cargo check --lib --no-default-features` exit 0 |

关键结论：

1. 新增**独立于 BTree/Table value tag** 的一等固定页空间/事务层（根 crate 直接导出），未把页塞进 `Table` Vec 路径；旧 `NexusDb`/`Database`/`Table`/`SqlSession` 公开 API 未改动。
2. `Durability::Ephemeral/Relaxed/Strict` 为 `PageStoreOptions` 上的新枚举；旧 `EmbeddedOptions.wal_mode`（`WalMode::Off/Periodic/Strict`）语义与实现未改。
3. PLE 保持 `.ple` v1 格式不变，无新 loader；新增单张量 `pack_tensor` / `ple_tool pack --tensor per_layer_token_embd.weight`，以及根 crate `nexusdb::ple` / `PleTable` 轻封装。
4. **未在真实 Qwen4 10.7 GiB 张量上执行 pack**：本轮只有合成小 GGUF/safetensors 验证（含 IQ4_NL、dim=128、layers=1）；预期 Qwen4 映射仅按公式计算并写入文档，真实 pack 仍待 MI50/后续任务。

## 1. 交付文件（仓库内）

新增：

- `src/page_space/mod.rs`：公开类型与模块导出
- `src/page_space/error.rs`：`PageError` + 稳定 `code()`
- `src/page_space/metrics.rs`：`StoreMetrics` 与原子计数
- `src/page_space/space.rs`：匿名 mmap 页背衬、页元数据/access 位域、lease、epoch、alloc/free/reclaim 内核
- `src/page_space/store.rs`：`PageStore`/`PageSpace`/`PageLease::with_bytes_mut`、namespace/quota/meta、savepoint/undo、原子批、WAL/checkpoint、file lock、load/replay
- `src/page_space/format.rs`：WAL frame 与 checkpoint snapshot 编解码/CRC32C
- `src/ple_support.rs`：`PleTable`/`PleStats`
- `tests/p1_pagespace.rs`（7 tests）、`tests/p1_transactions.rs`（8 tests）、`tests/p1_ple.rs`（1 test）
- `examples/p1_bench.rs`（微基准）、`examples/p1_io_probe.rs`（strace/指标探针）
- `docs/PAGE-SPACE-P1.md`（完整 API/语义/限制/命令）

修改：

- `Cargo.toml`：新增 `ple` 依赖（`default-features = false`）与 feature `default = ["ple-import"]`、`ple-import = ["ple/import"]`（`Cargo.lock` 只新增根包对 `ple` 的依赖一行）
- `src/lib.rs`：`pub mod page_space`、`mod ple_support`、`pub use ple`、`PleTable`/`PleStats` 与 page_space 类型顶层重导出
- `crates/ple/src/import/pack.rs`：新增 `TensorPackSpec`/`pack_tensor`，复用原打包逻辑；`PackSpec` 字段和 `pack()` 行为未改
- `crates/ple/src/import/mod.rs`：导出 `TensorPackSpec`/`pack_tensor`
- `crates/ple/src/bin/ple_tool.rs`：`pack` 支持 `--tensor <name>`，与 `--pattern` 互斥；`--layers` 对 `--tensor` 只能为 1
- `crates/ple/tests/import_tests.rs`：新增单张量 safetensors/GGUF（含 IQ4_NL）/CLI/原子失败测试（7 -> 9 tests）
- `docs/EMBEDDED-KV.md`：追加 P1 页面/事务/PLE 章节并链接到 `docs/PAGE-SPACE-P1.md`

未改动：`main`、`origin/main`、其他仓库、MI50 主机；未 push main/未合并/未删分支（push 与 draft PR 见文末）。

## 2. API 语义与不变量

### 2.1 固定页 PageSpace（G-KV-01/02/03/04/06/07/08）

- 类：`PageClass::{Page4K, Page8K, Page16K, Page32K}`，固定 `size_bytes()=4096/8192/16384/32768`；每个 `PageSpace` 创建时固定 class 与 `capacity_pages`（不可 grow/shrink）；不跨 class。
- 背衬：Unix 匿名 `mmap`（`PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS`），页对齐；非 Unix 为 `Box<[u8]>` 回退（未在 Windows 实测）。页地址在 space 生命周期内稳定；`Drop` 时 munmap。
- 分配/释放：`alloc() -> Result<PageId, PageError>` 从 free-list 取或推进 `next_unused`，分配时清零固定页并递增每槽 `generation_seq`；`free(PageId)` 校验 state/generation，转 Retired 入队并按 epoch grace 立即/延迟回收；均摊 O(1)。
- `PageId { index: u32, generation: u64 }`：generation 来自每槽单调 `generation_seq`（即使事务回滚/undo alloc 也绝不回退），旧 PageId 返回 `StaleGeneration` 或 `PageNotAllocated`，防 ABA。
- Lease：`lease_page(id, Read|Write) -> PageLease`。
  - `Read`：共享，多个可共存；保持字节稳定并拒绝 free/写（`PageLeased`）；`PageSpace::with_page`/`read_into`/其他 Read lease 可并发。
  - `Write`：独占（已有任何 lease 时 `LeaseConflict`）；`with_bytes_mut(|&mut [u8]|)` 可写；其他 lease/视图访问返回 `LeaseConflict`/`PageLeased`。
  - `PageLease::Drop` 释放 pin；`as_slice()->&[u8]` 零拷贝借用；`with_bytes` 闭包借用。
- 借用视图（避免 Vec）：`with_page(id, |&[u8]|)`、`with_page_mut(id, |&mut [u8]|)`、`read_into(id, &mut [u8])`、`write_from(id, &[u8])`；所有长度校验失败返回 `InvalidBufferLen`。
- 批量：`read_pages_into(&[PageId], &mut [&mut [u8]]) -> Result<Vec<Result<usize, PageError>>, PageError>`（单次 store 锁、逐项结果/错误隔离，调用方 buffer 无 Vec）；`write_pages(&[(PageId, &[u8])]) -> Vec<Result<(), PageError>>`（单次 store 锁，逐项错误隔离，非原子；原子性用 `atomic_batch`）。
- 并发/epoch：页访问用每页原子 `access` 位域（低 30 位 reader 数，bit30 FREE_LOCK，bit31 WRITER）；读路径不拿 store mutation 锁。`pin_epoch() -> EpochGuard` 捕获当前 epoch（256 槽表）；`free` 在 retire 时递增 epoch 并把槽入 retired 队列；只有当无活跃 guard 的 epoch ≤ retire_epoch 时（或 `reclaim()`/下一次 alloc）才回收进 free-list；guard drop 自动尝试回收。
- 统计：`PageSpace::stats() -> PageSpaceStats` 包含 `allocated_pages/free_pages/retired_pages/leased_pages/lease_count/total_leases/allocated_bytes/capacity_bytes/reclaimed_pages/retired_total`；`PageStore::stats()` 汇总并含 `classes: [ClassStats; 4]`；`free_pages = capacity - allocated - retired`（派生，读写原子快照）。
- 与 Table 隔离：PageSpace 无 BTree 键/值 tag/BTree 键空间；`PageId` 直接寻址；元数据通过 `PageStore::meta_*`（namespace 内 `BTreeMap<Vec<u8>, Vec<u8>>`），与 `Table::get/set` 完全分离。

### 2.2 持久化/生命周期（G-TX-01/02/03/04/08）

- `Durability`：
  - `Ephemeral`（默认）：不读/不创建/不锁 `data_dir`、无文件、无 WAL、无 fsync；`flush()`/`checkpoint()` 为无磁盘写 no-op（仍计 metrics `flushes`；`checkpoint` 返回零信息且不改变 `fsync_count`）；`close()` 要求无外部 PageSpace/Lease/EpochGuard（否则 `ActiveHandles`），成功后清空 state、drop spaces（munmap）；`data_dir` 即使显式配置也被忽略。
  - `Relaxed`：要求 `data_dir`；`create_dir_all` + `nexusdb.lock`（Unix `flock(LOCK_EX|LOCK_NB)`）；`OpenOptions` 懒创建 `wal.log`（首次 `flush`/`Strict` 写时才落盘）；提交只把 CRC WAL frame 追加到内存 `wal.buffer`（`wal_bytes_buffered` 增），读立即可见，**无 write syscall/无 fsync/无 per-commit 落盘**；`flush()` 追加 buffer 到 `wal.log` + `sync_all`（1 次 fsync，`wal_bytes_buffered` 清零），`checkpoint()` 写快照 + 截断 WAL + fsync；未 flush 的提交在 close/崩溃后丢失（测试验证）。
  - `Strict`：要求 `data_dir`；每次直接变更/原子批/回滚补偿写一个 CRC WAL frame 到 `wal.log` 并 `sync_all` 后才返回（`fsync_count`/`wal_bytes_written`/`wal_frames_written`/`disk_write_calls` 递增）；重开先加载 `checkpoint.bin` 再重放 WAL（跳过 `lsn <= snapshot.last_lsn`），尾部半帧/CRC 错帧忽略并在打开时 truncate 回有效长度。
- 与旧 `WalMode::{Off, Periodic, Strict}` 边界：旧 API 仍由 `ShardManager`/`storage::wal` 实现，`NexusDb::open(EmbeddedOptions)` 路径未改；`WalMode::Off` 仍打开持久目录/锁文件，不等价于 `Ephemeral`；旧 `Periodic` 约 1s 后台 fsync 也未改。新 `Durability` 只作用于 `PageStore`。
- 文件布局：`data_dir/nexusdb.lock`（0 字节，flock 互斥；第二个实例打开同目录返回 `Locked`，错误码 `LOCKED`；不同 data_dir 可同进程并存，测试验证隔离）；`data_dir/wal.log`（8 字节 magic `NXPWAL01` + frames `[len u32 LE][crc32c u32 LE][payload]`）；`data_dir/checkpoint.bin`（magic `NXP1` + version=1 + last_lsn + namespaces/quotas/generations/meta + spaces(class/capacity/generation_seq 表/allocated pages+bytes) + 末尾 CRC32C）。快照写 `checkpoint.bin.tmp` -> `sync_all` -> rename -> parent dir `sync_all`；然后 WAL `set_len(0)` + `sync_all`。
- WAL 事件：`CreateNamespace`、`CreateSpace`、`DropSpace`、`DropNamespace`、`SetNamespaceQuota`、`MetaPut`、`MetaDelete`、`PageAlloc { space,index,generation,init? }`、`PageFree`、`PageWrite`；每个 frame 带 namespace 与 generation（重开恢复 CAS 基准）。一个 `atomic_batch` = 一个 frame（全有或全无重放）；savepoint 回滚把逆操作作为补偿 frame 写入以保证重开一致。
- Savepoint（namespace 级、嵌套 LIFO）：`savepoint(ns) -> SavepointId`、`rollback_to(sp)`、`release(sp)`/`release_savepoint(sp)`。Undo 覆盖：meta put/delete、页 alloc/free、页 write（含旧数据）；`rollback_to` 先预检查受影响槽是否有 lease/access（有则 `PageLeased`，不改状态），再逆序恢复，保留 `sp` 有效并删除更晚 savepoint；`release` 保留变更并删除 `sp` 及更晚 savepoint；无 savepoint 时清空 undo 日志。`rollback_to`/`release` 无效 id 返回 `SavepointNotFound`。
- 原子批：`atomic_batch(ns, &[BatchOp])` / `atomic_batch_if(ns, expected_generation, &[BatchOp])`；`BatchOp::{MetaPut, MetaDelete, PageAlloc{init}, PageFree, PageWrite}`；提交前在单 store 锁下逐项应用并记录 undo，任何错误/注入故障逆序回滚（含 page 内容、meta、配额/global used、namespace generation）；`CommitToken { namespace_generation, allocated: Vec<PageId>, ops_applied }`；expected generation 不匹配返回 `Conflict { expected, actual }`。`atomic_batch_with_fault(..., fail_after_op)` 是确定性故障注入测试钩子（`InjectedFault { after_op }`），用于证明 0..=ops.len() 每个提交点失败后无部分状态。
- Namespace/配额/回收：`create_namespace(name, Option<Quota>)`、`ensure_namespace`、`drop_namespace`、`create_page_space(namespace, name, class, capacity)`、`page_space`、`drop_page_space`、`list_*`、`set_namespace_quota`、`namespace_usage`。`Quota { max_pages, max_bytes }` 同时支持 namespace 级（创建时指定或默认）和全局级；`alloc`/批内 `PageAlloc` 超限返回 `QuotaExceeded`（scope=`namespace:<name>` 或 `global`），不分配/不改状态；`drop_namespace` 在存在活跃 savepoint 时返回 `SavepointActive`；否则标记所有 space dropped、移除 namespace/meta/savepoints、释放 namespace/global 用量，返回 `DropReport { spaces_dropped, pages_freed, bytes_freed, pages_deferred, meta_entries_removed }`；有活跃 lease 的页计入 `pages_deferred`，旧 lease 仍可 `as_slice()` 安全读取旧背衬（不 UAF/不释放），新句柄操作返回 `SpaceDropped`/`NamespaceDropped`。
- 基础指标（`PageStore::metrics()`）：`ops/read_ops/write_ops/allocs/frees/metadata_ops/batches_committed/batches_failed/savepoints_created/rollbacks/leased_pages/total_leases/fsync_count/wal_bytes_total/wal_bytes_written/wal_bytes_buffered/wal_frames_written/disk_write_calls/checkpoints/flushes/reclaimed_pages/errors`。`errors` 对失败的公开 API 调用递增；`leased_pages` 为当前有 ≥1 lease 的页数（跨 space 汇总到全局原子）。
- 嵌入安全：新模块无全局 signal handler、无 panic hook、无 logger、无全局可变 static；每个 `PageStore` 独立拥有文件锁、WAL 文件、metrics 与状态；`Defaults::ephemeral` 不触碰文件系统。同进程两个不同 data_dir 实例测试通过（`namespace_quota_drop_recycle_deferred_lease_and_two_instance_isolation`）。

### 2.3 错误码（`PageError::code()`）

`OUT_OF_PAGES`、`QUOTA_EXCEEDED`、`PAGE_LEASED`、`LEASE_CONFLICT`、`STALE_GENERATION`、`PAGE_NOT_ALLOCATED`、`INVALID_PAGE_ID`、`INVALID_BUFFER_LEN`、`INVALID_PAGE_CLASS`、`INVALID_CAPACITY`、`NAMESPACE_NOT_FOUND`、`NAMESPACE_ALREADY_EXISTS`、`NAMESPACE_DROPPED`、`SPACE_NOT_FOUND`、`SPACE_ALREADY_EXISTS`、`SPACE_DROPPED`、`STORE_CLOSED`、`ACTIVE_HANDLES`、`SAVEPOINT_NOT_FOUND`、`SAVEPOINT_ACTIVE`、`BATCH_OP_FAILED`、`INJECTED_FAULT`、`CONFLICT`、`MISSING_DATA_DIR`、`LOCKED`、`IO_ERROR`、`CORRUPT`、`UNSUPPORTED_FORMAT`、`INTERNAL`。

### 2.4 PLE 运行时接口与单张量打包（G-PLE-01/02/05）

- 根 `nexusdb`：`pub use ple;`（因此 `nexusdb::ple::*` 可用）；同时顶层重导出 `PleImage`、`PleBuilder`、`PleHeader`、`PleError`、`RowLayout`、`QuantId`、`Scalar`、`PleOpenOptions`；并新增 `PleTable`/`PleStats`（`src/ple_support.rs`）：
  - `PleTable::open(path)` / `open_with(path, opts)` / `from_image(image)`；
  - `token(token_id)->Result<&[u8]>`、`layer(token_id, layer)->Result<&[u8]>`（沿用 `PleImage` 的 `(token, layer)` 顺序，零拷贝借用）；
  - `prefetch_token(token)`、`prefetch_tokens(&[u32])`、`warmup()->usize`（触页数，mmap 时实测 >0）、`verify_data_crc()`、`is_locked()`、`generation()`、`rows/layers/dim/layer_bytes/stride/vocab/layout`；
  - `stats()->PleStats`（path/rows/layers/dim/vocab/layer_bytes/stride/generation/layout/locked/file_bytes，无数据拷贝）。`PleTable` 已编译期断言 `Send+Sync`。
- feature：根包 `default = ["ple-import"]` 启用 `ple/import`（serde_json）；`cargo check --lib --no-default-features` 已验证运行时-only 编译通过（无 import 依赖也可 `PleTable`/`PleImage` 读取）。
- `ple` crate 导入器：新增 `TensorPackSpec { layers, dim, rows, vocab }` 与 `pack_tensor(input, output, tensor_name, &spec)`；当 `layers` 给出时必须为 1；packing 仍走既有 `PleBuilder`（临时文件 + fsync + 原子 rename，v1 header 128B / DATA_OFFSET 4096 / token-major / stride align64 / header+data CRC32C 均未改）；`PackSpec` 字段与 `pack()` 未改。
- CLI：`ple_tool pack --in <model> --out <file.ple> --tensor <name> [--layers 1] [--dim N] [--rows N] [--vocab N]`；`--pattern` 与 `--tensor` 必须二选一（同时给出报错）；`--tensor` + `--layers != 1` 报错；`--tensor` 缺失 tensor 报 not found；失败不覆盖已有输出、不残留 `.tmp`（测试验证）。
- Qwen4 映射（文档/公式，**未在真实 10.7GiB 张量上打包**）：`per_layer_token_embd.weight` 单张量、GGUF dims `[128, 160003584]`、IQ4_NL code 20；`layer_bytes=(128/32)*18=72`，`stride=align64(1*72)=128`，文件长 `4096 + 160003584*128 = 20,480,462,848` bytes（≈19.07 GiB）；`layers=1`、`dim=128`。合成测试用 rows=8/12、dim=128、IQ4_NL 验证了相同字段与字节精确往返（当前不声称真实 Qwen4 `.ple` 已生成/验证）。

## 3. 兼容性/约束检查

- 旧 `NexusDb`/`EmbeddedOptions`/`Database`/`Table`/SQL/vector API 未改；`src/lib.rs` 仅新增模块/重导出；旧 `WalMode` 未改。
- `crates/ple` 的 `PackSpec` 结构字段未变（无 struct literal 破坏），`pack()` 既有行为/测试保留；`.ple` v1 格式、magic/version/header/CRC 未改。
- 新代码无新增外部第三方依赖（严格仅 workspace `ple` 已存在 crate + 既有 `libc`/`thiserror`）；`Cargo.lock` 只多根包对 `ple` 的依赖项。
- 限制/取舍（详见 `docs/PAGE-SPACE-P1.md`）：
  - store mutation 单锁串行化结构性变更与持久化写入；读路径并发但共享 metrics 原子计数在 4 线程下存在争用（见基准）。
  - `with_page_mut` / `PageLease::with_bytes_mut` 在用户闭包执行期间持 store 锁；闭包内不得回调 store（否则死锁）。
  - `write_pages` 逐项错误隔离、非原子；16–256 批量在本次实现中未体现明显批摊销收益（逐项校验/结果构造为主），原子多键用 `atomic_batch`。
  - 页内容持久化经 WAL/checkpoint 序列化，不是 file-backed mmap；checkpoint 全量序列化、每槽 generation_seq 表大小 `8B * capacity`。
  - Strict 模式下 savepoint 内 tentative 操作会即时写 WAL 并 fsync（回滚写补偿），若在 Strict savepoint 打开期间崩溃重开可能重放 tentative 状态；MTP tentative 流程应使用 Relaxed/Ephemeral（或后续增加 deferred-savepoint WAL）。
  - epoch 槽固定 256；超过时 `pin_epoch` 自旋等待；非 Unix 文件锁/ mmap 回退未实测。

## 4. 测试证据（真实命令/结果）

环境：Ubuntu 26.04.1 LTS，Linux 7.0.0-48-generic x86_64；AMD Ryzen AI 9 H 365 w/ Radeon 880M（20 线程，max 5090.9 MHz，无绑核/无 governor 控制），30 GiB RAM；rustc/cargo 1.100.1；gh CLI 已登录 `wpplight`；strace 可用。

1) 全工作区测试（不回归）：

```sh
cargo test --workspace --no-fail-fast
# exit 0；全部 target 均 `test result: ok`；包含 storage 全套、ple format 11 / image 12 / import 9、
# 根 crate 原有 embedded/orm/sql/vector 测试与 doc-tests，全通过。
```

2) 新增 P1 测试（明确计数）：

```sh
cargo test --test p1_pagespace --test p1_transactions --test p1_ple -q
# p1_pagespace: 7 passed; 0 failed
# p1_ple:       1 passed; 0 failed
# p1_transactions: 8 passed; 0 failed
cargo test -p ple -q
# format_tests 11 passed；image_tests 12 passed；import_tests 9 passed；bench_latency 1 ignored（既有）
cargo check --lib --no-default-features
# exit 0（运行时-only，不启用 ple-import/serde_json）
```

覆盖明细：

- `tests/p1_pagespace.rs`：alloc/free/reuse、generation/ABA/stale/invalid id、bytes 精确往返（write_from/read_into/with_page/with_page_mut/lease as_slice/with_bytes_mut）、`OutOfPages`、namespace/global `QuotaExceeded`、lease 保护与冲突、批量 gather/scatter 逐项错误隔离与 16 项往返、epoch guard 延迟回收/reclaim/复用、6 线程并发读 + 2 写线程（含 lease 冲突重试、epoch 抖动）无撕裂/UAF、1500 轮压力无泄漏、stats/classes/指标。
- `tests/p1_transactions.rs`：ephemeral 无目录/文件、无 WAL/无 fsync/无 disk write、close ActiveHandles 与全回收；Relaxed 提交立即可见且 fsync=0/disk_write=0/wal.log 不创建、同目录第二实例 Locked、flush 后落盘重开恢复、未 flush close 重开丢失；Relaxed checkpoint 快照+截断 WAL+后续 WAL tail 重放；Strict 每提交 fsync、WAL 重放、模拟 torn WAL tail truncate 恢复、checkpoint 后新WAL重放；atomic_batch 5 个 op 的 6 个注入点（0..=5）全部回滚无部分状态、leased free 失败回滚、quota 失败回滚、CAS 成功/`Conflict`、Strict 注入失败无新增 fsync/WAL 字节；嵌套 savepoint、rollback 恢复 free page 数据/write/meta、release 保留、released/rolled-back id 返回 SavepointNotFound、lease 阻断 rollback 且不变更、40 轮 K<=3 MTP 混合 accept/reject/partial 无泄漏；namespace quota、drop_namespace（含 active savepoint 拒绝、带 lease 页 deferred 安全读取、配额/global 回收、重建复用）、两持久实例隔离；metrics 各计数与错误计数。
- `tests/p1_ple.rs` + `crates/ple/tests/import_tests.rs`：合成单张量 GGUF（IQ4_NL，`per_layer_token_embd.weight`，layers=1，dim=128，rows 小规模）与 safetensors（BF16）打包、header/layout/stride/file_len/CRC/逐 token 与逐 layer 字节对拍、`PleTable` token/layer 借用、prefetch/warmup/verify_crc/stats、坏 CRC 检测、坏文件失败、失败不覆盖旧输出且无 `.tmp` 残留；CLI `--tensor` 成功/互斥/`--layers 2` 拒绝/缺 tensor 拒绝。

## 5. 微基准（真实 3 轮数据 + 局限）

命令：`cargo run --release --example p1_bench`（release 构建：`Finished release profile [optimized] target(s) in 35.31s`）。
配置：PageSpace = `Durability::Ephemeral`、16 KiB class、匿名 mmap 内存页；Table = 现有 `NexusDb` embedded 默认选项（`EmbeddedOptions::new(temp_dir)`，默认 1 shard、chunk_cache_size=4、默认 Periodic WAL、持久临时 data_dir），`Table::set/get` 返回/写入 `Vec<u8>`。运行 3 次（host CPU 共享、未绑核、单次测量，非统计严格中位数）：

| 指标（16 KiB 值/页） | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| PageSpace alloc+free pair (ns/pair) | 423.2 | 562.4 | 578.6 |
| PageSpace lease Read + as_slice[0] (ns/op) | 121.1 | 147.8 | 144.4 |
| PageSpace with_page read closure (ns/op) | 36.3 | 39.4 | 42.6 |
| PageSpace write_from (ns/op) | 254.9 | 297.6 | 290.1 |
| PageSpace write_from bandwidth | 64.26 GB/s | 55.06 GB/s | 56.48 GB/s |
| PageSpace read_into (ns/op) | 138.7 | 160.2 | 161.4 |
| PageSpace read_into bandwidth | 118.14 GB/s | 102.30 GB/s | 101.54 GB/s |
| write_pages batch=16 (ns/page) | 241.3 | 252.0 | 278.4 |
| write_pages batch=64 (ns/page) | 376.0 | 508.6 | 424.6 |
| write_pages batch=256 (ns/page) | 419.3 | 547.8 | 455.4 |
| read_pages_into batch=16 (ns/page) | 279.6 | 310.8 | 323.5 |
| read_pages_into batch=64 (ns/page) | 362.8 | 405.7 | 413.7 |
| read_pages_into batch=256 (ns/page) | 364.4 | 411.2 | 405.0 |
| concurrent reads 4 threads, 400k ops (ns/op wall) | 122.1 | 148.3 | 139.4 |
| concurrent reads throughput (M ops/s) | 8.19 | 6.74 | 7.17 |
| Table::set 16 KiB, 300 iters (ns/op) | 68,137.0 | 98,917.8 | 77,713.9 |
| Table::get 16 KiB, 3000 iters (ns/op) | 7,570.7 | 16,016.8 | 8,849.4 |
| Table::get bandwidth | 2.16 GB/s | 1.02 GB/s | 1.85 GB/s |
| PageSpace ephemeral metrics (fsync / WAL / disk write / errors) | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |

解读与局限（不要当成同口径性能承诺）：

- PageSpace `write_from` 约 255–298 ns/op，Table::set 约 68–99 µs/op（本机约 230–390×；Table 包含 shard 线程/通道、BTree/段存储/值 tag、持久目录/Persistent WAL 与 Vec 分配拷贝，PageSpace 是无键值查找、无 tag、无 WAL/落盘的内存固定页直接 memcpy，语义不同，不能直接外推磁盘持久化或 GPU/PCIe 性能）。
- PageSpace `read_into` 139–161 ns/op vs Table::get 7.6–16 µs/op（约 47–116×）；`with_page` 零拷贝闭包 36–43 ns/op；lease 读视图 121–148 ns/op（每页原子 lease_count/access 操作开销）。
- 批量 API 在 16–256 页未体现随 batch 增大的摊销收益（每页 ~240–550 ns，且受 host 噪声影响大）；当前实现按 item 做校验、结果枚举与锁内访问，主要收益是单次调用/单次锁/无额外 syscall 语义，而非吞吐放大。
- 4 线程并发 `with_page` 总吞吐 ~6.7–8.2 M ops/s，并未随线程线性扩展；读路径本身无 store 锁，但每页 reader 位 CAS 与共享 `Metrics` atomic 计数（ops/read_ops 同一 cacheline）在 4 线程争用；这是已知 P1 局限（后续可 shard metrics / 读计数批量化）。
- 表中数值是共享开发机 3 次单轮运行（系统有其他负载、CPU 频率动态）；未做 pinning/多轮中位数/方差统计/ASAN/TSAN/Miri；仅作为 P1 实现真实可复现基准数据，非 MI50 GPU 或生产 SLA 承诺。

## 6. 持久化/原子性/strace 实证

### 6.1 ephemeral / relaxed 无盘写、无 fsync

探针命令（已实际执行）：

```sh
# 1) ephemeral：带显式 data_dir（必须被忽略），输出
./target/release/examples/p1_io_probe ephemeral "$PWD/target/p1-probe-ephemeral"
# probe mode=ephemeral data_dir_exists=false wal_exists=false checkpoint_exists=false
#   fsync_count=0 wal_bytes_total=0 wal_bytes_written=0 wal_bytes_buffered=0 disk_write_calls=0
# EPHEMERAL_DIR_EXISTS=no（过程后该路径仍不存在）

# 2) relaxed 未 flush
./target/release/examples/p1_io_probe relaxed "$PWD/target/p1-probe-relaxed"
# probe mode=relaxed data_dir_exists=true wal_exists=false checkpoint_exists=false
#   fsync_count=0 wal_bytes_total=8552 wal_bytes_written=0 wal_bytes_buffered=8552 disk_write_calls=0

# 3) relaxed 显式 flush
./target/release/examples/p1_io_probe relaxed "$PWD/target/p1-probe-relaxed-flush" --flush
# probe mode=relaxed data_dir_exists=true wal_exists=true checkpoint_exists=false
#   fsync_count=1 wal_bytes_total=8552 wal_bytes_written=8552 wal_bytes_buffered=0 disk_write_calls=1
# nexusdb.lock 0
# wal.log 8560   (8-byte magic + 8552-byte frames)
```

strace 详细日志（`target/p1-trace-ephemeral.log`、`target/p1-trace-relaxed.log`，命令见 docs；`--quiet` 探针无 stdout write）：

- ephemeral trace 全部内容（5 行）：

```text
openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3
openat(AT_FDCWD, "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1", O_RDONLY|O_CLOEXEC) = 3
openat(AT_FDCWD, "/usr/lib/x86_64-linux-gnu/libc.so.6", O_RDONLY|O_CLOEXEC) = 3
openat(AT_FDCWD, "/proc/self/maps", O_RDONLY|O_CLOEXEC) = 3
+++ exited with 0 +++
```

无 `write`/`pwrite64`/`fsync`/`fdatasync`/`msync`/`sync_file_range`/`ftruncate`/`fallocate` syscall，也无 probe data_dir 路径的 openat/mkdir。

- relaxed 未 flush trace 全部 7 行：

```text
openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3
openat(AT_FDCWD, "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1", O_RDONLY|O_CLOEXEC) = 3
openat(AT_FDCWD, "/usr/lib/x86_64-linux-gnu/libc.so.6", O_RDONLY|O_CLOEXEC) = 3
openat(AT_FDCWD, "/proc/self/maps", O_RDONLY|O_CLOEXEC) = 3
openat(AT_FDCWD, ".../target/p1-probe-trace-relaxed/nexusdb.lock", O_RDWR|O_CREAT|O_CLOEXEC, 0666) = 3
openat(AT_FDCWD, ".../target/p1-probe-trace-relaxed", O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_DIRECTORY) = 3
+++ exited with 0 +++
```

只有 lock 文件 `openat(O_CREAT)`（未 write）与探针收尾 remove_dir_all 的目录打开；无 WAL/checkpoint 文件创建，无 write/pwrite/fsync/fdatasync/msync/ftruncate/fallocate。单元测试同时断言 Relaxed 提交后 `wal.log` 不存在、`fsync_count=0/disk_write_calls=0/wal_bytes_written=0/wal_bytes_buffered>0`，flush 后 `wal.log` 出现且 `wal_bytes_written=8552`，重开恢复数据。

### 6.2 原子性/故障注入/崩溃恢复等价证明

- `atomic_batch_with_fault` 对 5 个 op 的 6 个注入点（0..=5）逐一运行：每个点断言 `InjectedFault { after_op }`，并校验 meta、page0 字节、page1 仍可读、allocated/free、global_used、namespace_generation 与注入前完全一致（`tests/p1_transactions.rs::atomic_batch_all_or_nothing_fault_injection_cas_and_errors`）。
- 真实 op 失败：leased page free 在 batch 第 3 项失败（`BatchOpFailed{index:2, source: PageLeased}`）回滚前面 meta 与 page alloc；quota 超限在 batch 第 2 项失败回滚 meta 与配额/generation；CAS 旧 generation 返回 `Conflict` 且不写 meta；Strict 注入失败前后 `fsync_count`/`wal_bytes_written` 不变（未产生 WAL frame）。
- WAL 崩溃模拟：Strict 正常 close 后在 `wal.log` 末尾追加 7 字节残头 + bogus len/crc 的 partial frame；reopen 自动把 WAL truncate 回有效长度，已提交数据全部恢复；checkpoint 后继续写 WAL 再重开，快照+WAL tail 均恢复（`strict_commits_fsync_and_recover_with_partial_wal_tail_and_checkpoint`）。
- Relaxed 未 flush 的提交在正常 close 后重开为空（唯一 WAL 未写盘）；`flush()`/`checkpoint()` 后重开恢复（`relaxed_commits_visible_no_disk_until_flush_then_reopen_and_lock`、`relaxed_checkpoint_persists_snapshot_and_then_wal_tail`）。
- 说明：未做真实子进程 kill -9 注入；本轮用“每步注入故障 + 回滚断言 + partial WAL tail + 重新打开恢复”作为等价原子性/持久恢复证明；完整 kill -9 矩阵与崩溃恢复 harness 属后续（G-OBS-03/P2）。

## 7. 未验证项/局限（明确不声称）

1. **真实 Qwen4 PLE pack 未验证**：本地任务范围只有合成小 GGUF/safetensors；未读取 MI50 上 33.740 GiB 分片或 10.7 GiB 的 `per_layer_token_embd.weight`，未生成真实 ~19.07 GiB `.ple`，未对真实表做反量化/字节对拍或 MI50 mmap/缺页/PLE lookup 延迟实测。真实 Qwen4 pack/校验/benchmark 需 MI50/后续任务；本任务只验证单张量 API/CLI/格式映射在合成数据上的正确性。
2. 未实现（ARCHITECTURE §10 其他/后续项）：GPU/pinned/registered/DMA 缓冲、异步 prefetch 完成接口、COW 快照/overlay/branch、完整持久化 checkpoint 恢复协议（本报告只做显式 snapshot+WAL reload）、多租户细粒度隔离、持久 PLE catalog/GC/pin/compact、Shallow Infra 运行时接入/跨进程 IPC。
3. 未做真实子进程 kill -9、ASAN/TSAN/Miri、跨进程压力/性能重复统计、Windows 原生编译/锁/README 要求的 Windows smoke、非 Unix mmap 回退实测。
4. 未在 MI50/ROCm/HIP 上执行任何测试/基准；所有微基准均为 host CPU x86_64。
5. Strict savepoint tentative 崩溃窗口（见 §3 限制）；`write_pages` 非原子；bench 批量无显著摊销；metrics 争用；checkpoint 全量序列化；单 store mutation 锁；epoch 256 槽。
6. `ple` 根包默认启用 `ple-import`（serde_json）以直接提供单张量导入 API；`--no-default-features` 可关闭，已验证 `check --lib`，但未对无默认 feature 的 CLI/测试单独跑全套。

## 8. 复现命令汇总

```sh
# 仓库/分支状态
git status --short
git rev-parse main   # 应仍为 2263b60b7e88ca54aca3326b3e1bc404fff1e28e
git branch --show-current

# 测试
cargo test --workspace --no-fail-fast
cargo test --test p1_pagespace --test p1_transactions --test p1_ple
cargo test -p ple
cargo check --lib --no-default-features

# 基准与探针
cargo run --release --example p1_bench
cargo build --release --example p1_io_probe
target/release/examples/p1_io_probe ephemeral "$PWD/target/p1-probe-ephemeral"
target/release/examples/p1_io_probe relaxed "$PWD/target/p1-probe-relaxed"
target/release/examples/p1_io_probe relaxed "$PWD/target/p1-probe-relaxed-flush" --flush
strace -f -e trace=fsync,fdatasync,msync,sync_file_range,ftruncate,fallocate,write,pwrite64,openat \
  -o target/p1-trace-ephemeral.log \
  target/release/examples/p1_io_probe ephemeral "$PWD/target/p1-probe-trace-ephemeral" --quiet
strace -f -e trace=fsync,fdatasync,msync,sync_file_range,ftruncate,fallocate,write,pwrite64,openat \
  -o target/p1-trace-relaxed.log \
  target/release/examples/p1_io_probe relaxed "$PWD/target/p1-probe-trace-relaxed" --quiet
```

## 9. 提交与 PR（最终状态）

- 工作树：`/home/wpp/nexus/NexusDB/.worktrees/feat-auto-20261225-462e21a1`；分支：`feat/auto-20261225-462e21a1`。
- 本地提交：`33cdd591f70f908f81aa1748d36592fae557a256`（`feat(page-space): add P1 fixed page spaces, transactions, durability and PLE support`）。
- 网络恢复后收尾（2026-12-25 CST）：
  - `git fetch origin` 成功；`origin/main` 仍为 `2263b60b7e88ca54aca3326b3e1bc404fff1e28e`，与本分支基线一致，无需 rebase（未改 main）。
  - `git push -u origin feat/auto-20261225-462e21a1` 成功（`PUSH_RC=0`）；远端新分支 `feat/auto-20261225-462e21a1` 指向 `33cdd591f70f908f81aa1748d36592fae557a256`。
  - `gh pr create --draft --base main --head feat/auto-20261225-462e21a1 --title "feat(page-space): add P1 fixed page spaces, transactions, durability and PLE runtime support" --body-file target/pr-body.md` 成功（`PR_CREATE_RC=0`），创建 **draft PR #76**：https://github.com/Nexus-Aethra/NexusDB/pull/76
  - `gh pr view 76 --json url,isDraft,state,baseRefName,headRefName,headRefOid,title,mergeStateStatus` 核验：`isDraft=true`、`state=OPEN`、`baseRefName=main`、`headRefName=feat/auto-20261225-462e21a1`、`headRefOid=33cdd591f70f908f81aa1748d36592fae557a256`、`mergeStateStatus=UNSTABLE`（draft/检查状态；不合并）、URL 与标题同上。
- 当前状态：本地 `main` 保持 `2263b60b7e88ca54aca3326b3e1bc404fff1e28e`；未推送/合并 main、未自动关闭 PR、未删除分支、未动其他仓库或 MI50；本地工作树 clean（`git status --short` 为空；本报告位于仓库外 artifacts 目录，`target/pr-body.md` 为忽略的构建临时文件）。
- 早前网络不可达记录（已恢复）：曾出现 `git fetch`（约 133s）与 `git push`（约 135s）`Failed to connect to github.com port 443`；网络恢复后按上述步骤成功完成。备注：最后 `git ls-remote origin refs/heads/main refs/heads/feat/auto-20261225-462e21a1` 复查 60s 超时（`LS_RC=124`），但 `git push` 成功输出、远端跟踪 ref 与 `gh pr view` 的 `headRefOid` 均确认远端分支提交为 `33cdd59`。
- PR 描述已包含：§10 gap 映射与 API 语义、已实现/未实现（明确真实 Qwen4 10.7GiB PLE 未 pack）、测试与 3 轮基准结果/strace/故障注入证据、兼容性与限制、下节 5 个待拍板点。

### 待用户拍板的点（供 draft PR 讨论）

1. P1 API 放置：当前作为根 `nexusdb` 新增 `page_space` 模块 + 顶层重导出（旧 `NexusDb`/`Table` 完全不变）；是否后续合并进现有 `storage` 模块/统一 `EmbeddedOptions`？
2. `PleTable`/`nexusdb::ple` 与 `ple-import` 默认 feature：是否保持默认开启 `ple-import`（serde_json 依赖）以直接提供单张量打包 API，还是改回运行时默认关闭、仅工具/feature 开启？
3. MTP/Strict savepoint：当前 Strict 下 tentative 操作逐条写 WAL（回滚补偿）；是否接受由调用方使用 Relaxed/Ephemeral 做 tentative，还是需要 P2 优先实现 deferred-savepoint WAL？
4. P2 优先级：GPU/pinned/DMA、COW snapshot/overlay、持久 PLE catalog/GC/compact、真实 Qwen4 10.7GiB 张量 pack 与 MI50 实测的排期。
5. 真实 Qwen4 `.ple` pack（~19.07 GiB）需在 MI50/有模型分片的机器上执行并校验；本任务未做，是否安排后续任务。
