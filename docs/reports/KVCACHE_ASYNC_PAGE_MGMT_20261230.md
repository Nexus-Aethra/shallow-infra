# KV Cache 异步页管理第一阶段：非阻塞拷贝围栏、按脏位块表刷新与页池预算参数化

日期：2026-12-30
分支：`perf/kvcache-async-page-mgmt`（基点为远端 `main@a1a74e2`，含已合并的 FP16 KV PR #52）

## 1. 目标与改动范围

本阶段属于 KV Cache 长上下文（32K–300K）工程的第一步，只改明面上确定有益、低风险的同步与容量参数问题，
不改变注意力数学公式、不改变默认参数下的数据类型与专家池行为。

1. **去掉 QSA decode 层内的 host 阻塞 `waitCopies()`**
   - 原 `qwen4_qsa.cpp` 每个 QSA 层 decode 开头调用 `pm->waitCopies()`，内部对所有 `Loading` 页执行
     `be_->eventSync()`（CPU host 阻塞等待 DMA 完成）并全表扫描物理页状态。
   - 事实上 `PageManager` 在发射拷贝（`applyCopies`）时已经把 `eventWaitCompute` 挂到了 compute stream 上，
     本层随后的 `kv_append` 与 `attention` 也运行在同一 compute stream 上，本不需要 CPU 阻塞等待。
   - 新增 `PageManager::drainCopiesOnComputeStream()`：对在途 `Loading` 页通过 `eventWaitCompute` 在
     compute stream 上排好依赖围栏，再用非阻塞 `pollCopies()`（内部仅 `eventReady` 查询）推进状态机。
     **从不调用 `eventSync`，返回值 false 仅代表底层 API 失败，不代表拷贝在飞。**
2. **块表按脏位刷新（`only_dirty`）**
   - `PageManager` 内部本已在所有修改逻辑→物理映射的路径（跨页分配、COW、截断等）维护 `bt_dirty=true`，
     但 `flushBlockTableAsync` 未读取该标志，导致每 token 每层都重复上传内容完全未变的块表。
   - 给 `flushBlockTableAsync(int session_id, bool only_dirty = false)` 增加可选参数（默认 `false` 完全保持
     原有行为和返回值契约，`test_w5_engine_runtime` 等原测试无需改动）。
   - QSA decode 热路径传 `only_dirty=true`：映射未变（页内 token 增长，16 token 才跨一页）时返回 `0` 跳过上传，
     直接复用当前设备块表指针；因前序 compute-stream 工作已排在最近一次块表上传之后，同流顺序天然保证可见性。
3. **KV 物理页池独立预算旋钮 `SI_KV_PAGES_PER_LAYER`**
   - 原有 `SI_W5_POSITIONS` 控制 `max_positions`（进而决定 `max_logical_pages`），默认物理页池给 `2*max_logical_pages`。
   - 新增环境变量 `SI_KV_PAGES_PER_LAYER`（正整数）在 `engine_runtime` 规划显存预算时显式覆盖每层 KV 物理页数，
     复用已有的 `plan_` 预算重算分支保证池几何与预算一致。未设置时行为与主干完全一致。
4. **RoPE 长位置精度核查（本次不改 kernel）**
   - 当前 `rope_neox` 以 float `theta_scale`/`powf` 计算 `theta = pos * theta_scale^i`，与仓库 oracle 严格对齐。
   - Python float32 模拟对比精确 double 相位：在 32K 位置最大 `|sin(theta_f32) - sin(theta_exact)|` 仅 **0.00039**，
     100K 位置约 **0.0023**——32K 内的相位误差比 FP16 KV 自身舍入精度还小，不值得为此改动已对齐 oracle 的 kernel。
     未来冲击 300K 时若需外推精度再评估 double 角度规约。

## 2. 正确性验证

- 新增 2 个单测到 `engine/tests/test_page_manager.cpp`（文件总计 ~336 行，远小于 900 行硬限）：
  - `test_block_table_only_dirty`：跨页首次上传非零 → 同页内 append 触发 `only_dirty` 返回 0 且复用原块表指针 →
    默认参数仍返回非零保持旧契约 → 再次跨页恢复非零上传且块表内容正确。
  - `test_drain_copies_on_compute_stream_nonblocking`：用门控包装 backend 模拟拷贝在飞（`eventReady=false`），
    实测 `drainCopiesOnComputeStream()` 在在途拷贝未完成时立即返回、**`eventSync` 调用增量严格为 0**、
    `eventWaitCompute` 调用次数严格增加，放开闸门后状态机正常推进完成。
- **W1 与 W4 单测分开实测**：`run_w1_tests.sh`（GPU/VRAM 测试集，不含 `test_page_manager`）→ ALL GREEN；
  本 PR 新增/修改的 `test_page_manager` 属于 W4 测试集，已在 `run_w4_tests.sh`（及直接编译二进制）单独实测全绿。
- 整模型默认 FP32（`SI_W5_POSITIONS=512`, `MEAS_TOKENS=340`, 锁内 4×4 严格交错、零 `LD_PRELOAD`）：
  - 主干正式三件套 A：均值 **20.197 ms/token（49.51 TPS）**；
  - 候选三件套 B：均值 **20.017 ms/token（49.96 TPS）**，净快 0.18 ms，B 的 340 个 greedy IDs 与 A **100% 一致**。

## 3. 长上下文配置与稀疏分支实测

1. **放开 `max_positions` 到 32K 无副作用**（`SI_KV_FP16=1`，统一 `MEAS_TOKENS=340` 口径）：
   - `SI_W5_POSITIONS=512`：19.72 / 19.38 ms/token（50.7–51.6 TPS）；
   - `SI_W5_POSITIONS=32768`：19.50 / 19.40 ms/token（51.3–51.6 TPS）。
   - 说明把容量上限放大本身不会在短上下文 decode 引入惩罚；稳态下非阻塞页管理与按需块表刷新不劣化。
2. **首次真机端到端跑通超过 `indexer_top_k=2048` 的稀疏选择分支**：
   - 约 2.3K token 的真实 prompt（`SI_W5_POSITIONS=4096`, `SI_KV_FP16=1`）：
     完成生成，`qsa.sparse_select_queries = 2740`，`ERR_TABLE` 错误为 0、无任何崩溃。
     这验证了非阻塞页管理与按脏位块表刷新在 indexer 真正选出稀疏 `cells` 时也完全正确。
   - 注意：harness JSON 中的 `ms_per_generated_token` 是 `elapsed_ms / 生成数`，而 `elapsed_ms` **包含 prompt 的
     prefill 时间**。该 2.3K prompt 总墙钟 46.2s（其中 prefill 约 39s，12 个 decode token 仅约 0.3s），
     因此不能直接把该字段当长上下文 decode TPS。

## 4. 本阶段查明的重要长上下文瓶颈（供下一阶段排期）

- **Prefill 当前是逐 token 串行 forward**：向 `generate` 传入数千 token 的 prompt 时，引擎对每个 prompt token
  单独执行一次完整的前向（包含逐层专家加载/置换）。实测 2.3K prompt 的 prefill 耗时约 **39 秒**（约 17 ms/token）。
  若按此外推，100K 输入的 prefill 会耗时 **约 30 分钟量级**——这比 decode 掉速严重得多。
  因此长上下文工程的下一步，除了之前规划的 indexer 多 CU 并行 select（100K 预计可把 indexer 的 ~4 ms/token
  压到零点几毫秒），还必须把 **prefill 改为 `m>1` 批量矩阵计算 + 批量 KV 写入**。
