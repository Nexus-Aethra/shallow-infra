# 2026-12-29：并行 H2D 拷贝工作池（expert gate/up/down batch）

## 问题

main `6aa539d`（PR #29 后）16-token harness 为 137.055 ms/generated-token
（`elapsed_ms=2192.88`，20 forward ≈109.6 ms/forward）。`SI_MOE_TRACE` /
`SI_PLAN_TRACE` / `SI_LOAD_TRACE` 细分（800 次 MoE 调用 / 20 tokens）：

- MoE host 路径 1905.5 ms；其中 `planLayer` 1271.3 ms，`demand_load` 1240.6 ms，
  `issueExpertLoad` 内 3 次 pageable `hipMemcpyAsync` 合计 1165.7 ms
  （1961 个专家 × 3 张量 = 5883 次拷贝，约 198 µs/次）。
- 每次 pageable `hipMemcpyAsync` 会阻塞调用它的 host 线程直到驱动 staging
  拷贝完成（单次 640KB 实测 152 µs，持续带宽仅 4.27 GB/s）；同一专家的
  gate/up/down 三个张量在 `issueExpertLoad` 里顺序提交，完全串行。
- 并行化验证（/tmp/h2d_mt_bench，620KB × 600 次，pageable 源，多线程各自
  独立 stream）：1 线程 4.27 GB/s、2 线程 7.42 GB/s、4 线程 11.42 GB/s
  （2.67×），说明 pageable staging 的 host 侧阻塞可以跨线程重叠。

## 改动

1. `engine/gpu.hpp` / `engine/gpu_hip.cpp`：新增
   `gpu_h2d_async_batch(h, count<=8, dst[], src[], nbytes[], out_events[])`：
   - 惰性创建 3 个 H2D copy worker（`SI_H2D_COPY_WORKERS` 可调 1..8），每个
     worker 持有一条独立非阻塞 HIP stream；
   - 每个任务在 worker 上执行 `hipMemcpyAsync` + `hipEventRecord`，事件语义
     与原单拷贝完全一致（函数返回前事件已在对应 stream 上 record，GPU 完成
     仍不等待）；
   - 批内所有 worker 提交完成即返回（host 等待的是提交，不是 GPU 完成）；
   - 保证 stream 顺序：每次 batch 前在 canonical `copy_stream` 上 record
     一个持久 fence 事件 `copy_fence_ev`，worker 在拷贝前
     `stream_wait_event(worker_stream, copy_fence_ev)`，使 worker 拷贝
     FIFO-after `copy_stream` 上已入队的所有依赖（如 evictSlot 的
     compute-fence wait、D2H/H2D 排序）；
   - `gpu_destroy` 先停 worker、join、sync/destroy worker streams 与 fence
     事件；worker 池不可用时回退到顺序 `gpu_h2d_async`。失败时释放已创建
     事件并清零输出。
2. `engine/kv_page_store.hpp` / `.cpp`：`ICopyBackend::h2dAsyncBatch` 默认
   顺序回退（mock 单测路径不变），`GpuCopyBackend` 覆盖调用
   `gpu_h2d_async_batch`。
3. `engine/expert_slot_pool_load.cpp`：`issueExpertLoad` 把同一专家的
   gate/up/down 三个 H2D 改为一次 `h2dAsyncBatch(3, ...)`，事件、broker
   `beginLoad`、`ExpertCopyTask`、h2d 统计逐项保持原样。

## 验证（wpp MI50，flock 串行）

- 干净重建插件栈 RC=0（memory shared/static、hip-gfx906、backend/model/engine）。
- `engine/tests/run_w4_tests.sh`：`W4_TESTS: ALL PASSED`（含
  `test_w7_expert_sync` OK 802 checks）；所有 ExpertCache 单测通过 mock 的
  `h2dAsyncBatch` 默认路径覆盖 `issueExpertLoad` 批提交；GPU worker 路径由
  端到端 harness 覆盖。
- `check_w5_stats.py`：`W5_STATS_OK`、`W7_SYNC_OK`。
- 端到端 A/B（同 harness、16 generated tokens）：
  - main `6aa539d`：137.055 ms/generated-token，`elapsed_ms=2192.88`。
  - 本改动默认（3 worker）：109.723 / 110.357 ms/generated-token
    （`elapsed_ms=1755.56 / 1765.71`，**-19.7%，1.25×**）。
  - ids 逐字一致 `[11751,13,561,6511,314,9338,369,524,6924,13,14833,11,279,6511,314,9338]`，
    text 逐字一致；`demand_hits=4439`、`demand_loads=1961`、`prefetch_loads=0`、
    `evictions=0`、`h2d_bytes_decode=4,098,555,904`、`host_syncs=7205`
    （host_sync_reasons 不变）与 main 完全一致。
  - 可选 `SI_W5_EXPERT_ASYNC_DEMAND=1`（配合本改动）：109.747ms，
    `host_syncs=1322`，与默认等价，维持默认关闭。
- 未在 16-token 窗口触发 eviction（evictions=0）；evict/reload 的 worker
  stream 顺序由 `copy_fence_ev` 在 canonical copy_stream 上建立，并保留旧
  computeMarker/eventWaitCopy 契约。

## 审查修复（NO-GO B1：fence 失败 fail-closed）与补充验证

- 审查指出 `copy_fence_ev` 创建/record 失败时 worker 会跳过 stream wait 执行
  无序 H2D。已修：
  - `ensure_copy_workers()` 先创建 fence 事件，失败则保持 `copy_workers`
    为空并走顺序回退；`SI_H2D_COPY_WORKERS=0` 显式禁用 worker 池。
  - `gpu_h2d_async_batch()` 在分配任务事件前检查 `copy_fence_ev != nullptr`
    且 `event_record(copy_fence_ev, copy_stream) == 0`，否则整体回退到
    sequential copy_stream 路径（保持既有顺序）；worker loop 中缺少 fence 时
    直接令任务失败（`rc=-1`），不再跳过 wait。
  - 注释说明 `copy_fence_ev` 跨 batch 重录的例外：`hipStreamWaitEvent` 在
    入队时捕获事件状态，且每个 batch 返回前已等待所有 worker 的 wait 入队。
- 补充 GPU smoke（wpp，flock 串行，同 harness）：
  - 默认（3 worker，修复后）：113.039 ms/generated-token，ids/text 一致。
  - 强制淘汰 `SI_W5_EXPERT_SLOTS=24`：122.312 ms，`evictions=1588`、
    `evict_async_markers=1588`，ids/text 与基准逐字一致（实际执行
    evict/reload + `copy_fence_ev` 流序路径）。
  - `SI_H2D_COPY_WORKERS=0`（顺序回退）：134.208 ms，ids/text 一致，回到
    PR #29 基线水平，确认 fallback 可用。
  - MTP GPU smoke（`engine/tests/run_mtp_gpu_tests.sh`）未在本轮执行，列为
    后续验证项。

## 后续

本 PR 是 PR-A 的第一步（把单专家 3 张量拷贝从主线程串行变成并行，主线程
仍在 `waitForCompute`/`eventSync` 处等 GPU 完成）。剩余大头：每层 router
`downloadSync`（800 次 host sync，约 25 ms/forward）与 device 侧
router→slot_map 解析；以及把下一 token 的搬运彻底放到后台 worker 与计算
重叠（需要先提升预测覆盖/质量）。