# 内置时间轴观测（Timeline Tracing）设计

日期：2026-12-30
分支：`feat/timeline-tracing`
状态：设计基线

## 1. 动机：现有可观测性为什么不够用

在定位单 token ~20.8 ms 耗时分布时暴露出现有观测手段的系统性缺陷：

1. **口径不统一、靠外部 hook 拼凑**：`steady_tok.so` 靠“相邻 >10ms 同步间隔”猜测 token 边界；`LD_PRELOAD` 逐 kernel 插 event 会把每对 event 的入队地板（~8–12 µs）算进 kernel 时长，导致小 kernel 时长虚高；外部 gdb 栈采样干扰 Clevis RPC。
2. **CPU 耗时与 GPU 执行混在同一计时器**：`perf_ms(tp)` 只测 host 发射墙钟（Mode A 中 `moe_routed` 计时区间还包含 router/shared/stepPool），无法区分“GPU 在算”与“CPU 在发射/被背压阻塞”。
3. **看不到并行与因果包容关系**：CPU 主线程、CPU 预测器线程、GPU `compute_stream`、GPU `copy_stream` 各自独立推进，单点计数无法回答“这段 CPU 开销是否被 GPU 并行掩盖”“GPU 空转时在等哪一次拷贝或哪次 CPU 发射”。

## 2. 设计目标

- **内置、跨插件边界统一汇聚**：在 `libshallow_infra_engine_core.so` 中实现唯一 `TimelineTracer` 单例；model 插件经直接 C ABI 调用；backend 插件通过注册 C 回调 + 链接期 `--wrap` 注入 GPU 事件，**backend 不反向依赖 engine core**（无循环链接）。
- **默认关闭、热路径近零开销**：关闭时 CPU span 为 1 次 `std::atomic<int>` relaxed 读即返回；backend `hipLaunchKernel` wrapper 同样仅 1 次 relaxed 原子读。关闭时稳态 TPS 与基线一致。
- **可动态开关 + 自动窗口采集**：
  - 运行时 RPC：`engine` 插件新增 `method = "timeline_trace"`（适用于按 step 调用、可穿插 RPC 的场景）；
  - 直接 C ABI：`si_timeline_start/stop/token_tick`（适用于单次长 `generate` 内部）；
  - 环境变量自动采集（推荐整模型稳态测量）：`SI_TIMELINE_TRACE=<out.json>`、`SI_TIMELINE_START_POS`（默认 0）、`SI_TIMELINE_TOKENS`（默认 12，达到后自动停并写 JSON）、`SI_TIMELINE_GPU_KERNELS`（默认 1）、`SI_TIMELINE_GPU_COPIES`（默认 1）。自动采集在指定 token `pos` 边界启动、采集满 N 个 token 后的下一个 token 边界停止，避开 Clevis RPC 长锁 `mu_`，且启停均不在采集窗口内引入停顿。

## 3. 时间模型与统一时钟

- **CPU 时间戳**：`std::chrono::steady_clock`（`CLOCK_MONOTONIC`）毫秒双精度。所有 CPU span 使用 `pid=1`（`CPU Threads`），按线程分 `tid` 轨道，同名嵌套由 Chrome Trace `"ph":"X"` 自动表达父子包容关系。
- **GPU 时间戳（真实 GPU 执行区间）**：backend 在每个 `hipLaunchKernel` / `hipMemcpyAsync` / `hipMemsetAsync` 前后在**目标 stream 本身**插入预分配池中的 `hipEventRecord` 首尾事件。读回时：
  - 采集开始前记录锚点事件 `A0` 并 `hipEventSynchronize(A0)`，记录其后 host 时刻 `H0`；
  - 停止采集时记录 `A1` 并 `hipEventSynchronize(A1)`，记录其后 host 时刻 `H1`，再用 `hipEventElapsedTime` 求 `A0..A1` 的 GPU 时钟跨度 `G`；
  - 对任意 GPU 事件 `E`：`host_ms(E) = H0 + elapsed(A0, E) * ((H1 - H0) / G)`。
  - 这样所有 GPU 区间精确落在统一 host 时间轴上，并消除 GPU globaltimer 与 host clock 之间的线性漂移；同步只发生在启停锚点各一次（GPU span 事件间不做任何 host sync，不做整流排空）。
- **GPU 轨道**：`pid=2`（`GPU Streams`），`compute_stream`、`copy_stream` 显式命名注册，其余 worker stream 自动分配独立轨道（按 stream 指针映射固定轨道号）。
- **跨轨 flow 箭头（CPU→GPU 因果链）**：每个 GPU span 同时记录其发射线程的 `tid` 与 host 发射时刻 `t_enq`；导出 Chrome Trace flow 事件（`"ph":"s"` 位于 CPU 轨 `t_enq`，`"ph":"f"` 位于 GPU 轨 `t_gpu_start`，同一 `id` 配对）。箭头长度直观显示 CPU 提前发射了多久、GPU 何时才真正执行到该 kernel。

## 4. 观测内容与分派

### CPU 泳道（嵌套 span）
- `forward`（外层 token span，`arg=pos`）
  - 外层 `forward`（token 根 span，`args.arg` 为 token 位置）
  - `preamble_ple`
  - 每层 `layer`（`arg=il`）：
    - `hc_mix`（attn / ffn 两处）
    - `gdn` 或 `qsa`（按层类型 `L.recr` 区分，`args.arg` 记录层号）
    - `moe_fwd` → `moe_router` / `moe_shared` / `stepModeAPool`（内部嵌套 `ma_poll`/`ma_harv`/`ma_d2h`/`ma_adm`/`ma_map`）/ `moe_topk` / `moe_grouped`
  - `head_lm`（lm_head GEMV 发射段）与 `head_downloadSync`（D2H + host 同步等待段）
- 独立并行线程轨道：`CPU expert predictor`（`predictor_step` 每次 `runOnce`，不含 sleep）、`CPU H2D copy worker`（`h2d_worker_job`，锁内 pop 任务不计入 span，只记录锁外 H2D 提交与 batch 通知）、其他调用 `si_timeline_name_thread` 的线程（默认未命名发射线程标 `CPU launch/copy 线程`）。`arm` 触发条件为 `pos >= start_pos`（到达或越过起始位置的第一个 token 触发），自动停止在第 `tokens` 个 `token_tick` 边界。

### GPU 泳道（backend `--wrap` 采集）
- `hipLaunchKernel`：GPU kernel 真实执行区间（名称由 backend 自身 ELF `.symtab` 精确解析 `__device_stub__*`（`STT_FUNC`）与 kernel 占位对象（`STT_OBJECT`、`_Z`/`_ZN` mangled 名）精确地址符号并 demangle（去返回类型与参数表），覆盖 HIP fatbin 的两种函数指针形态）。
- `hipMemcpyAsync` / `hipMemsetAsync`：GPU 拷贝（H2D/D2H/D2D）与 memset 区间，独立 category（`gpu_copy` / `gpu_memset`）。

### 容量与溢出保护
- 默认预分配 `CPU spans` 1,000,000 条、`GPU spans` 24,000 条（可用 `SI_TIMELINE_MAX_CPU_SPANS` / `SI_TIMELINE_MAX_GPU_SPANS` 调整）；事件池在 `start` 时一次性按需扩容并跨多次采集缓存复用，**采集过程中不分配/创建 HIP event**。
- 超过容量的新 span 计入 `dropped_cpu` / `dropped_gpu`（每次溢出只计一次，不重复累加 `used - max`），写入 `otherData` 与 stderr 汇总，绝不越界；若某 GPU span 未完成或时间戳无效（`done!=2` / elapsed 失败 / anchor 未就绪）则跳过输出并在 `otherData.gpu_skipped` 显式计数，绝不用 `ts=0` 兜底污染时间轴。

## 5. 输出与可视化

1. 标准 **Chrome Trace Event Format JSON**（`{"traceEvents":[...]}`）：可直接拖入 [Perfetto UI](https://ui.perfetto.dev) 或 Chrome `chrome://tracing` 打开（Perfetto 支持 flow 箭头高亮）。
2. 自带离线单文件 HTML 查看器 `tools/timeline_viewer.html`（无外部依赖，支持文件选择/拖拽加载，提供内嵌 trace 的打包 HTML 亦可直接双击打开）：
   - 按 `pid`/`tid` 分泳道、按时间嵌套深度分子行（父子包含上下叠放、不同流/线程横向并行）；
   - 鼠标滚轮缩放、拖拽平移、span 悬浮显示名称/起止/时长/参数、点击或悬停高亮 flow 连接；
   - category 配色与按名称过滤高亮（如输入 `moe`）。
2.1 命令行汇总脚本 `python3 tools/timeline_summary.py trace.json`：直接打印 CPU 各线程各 span 次数/累计/均时与 GPU 各流各 kernel 次数/累计/均时，方便脚本化分析。
3. 仅影响观测与输出文件，**不改任何计算路径、路由/池策略或数值结果**；开启采集会产生额外 `hipEventRecord` 开销（属采集开销，关闭时为零），报告中开启态 TPS 仅作观测参考，不与无观测基线混比。

### 并发安全模型（首轮独立审核 B1 整改后）
- `gpu_span_begin_cb` 先 `inflight.fetch_add(1, seq_cst)` 再 `enabled.load(seq_cst)` 二次确认（`stopLocked` 先关 backend `mode=0` 再 `enabled.exchange(0, seq_cst)`），配对 `stop` 自旋必然看到所有已进入临界区的引用。
- 每个非空 GPU handle 自 `begin` 成功持有 `inflight` 引用直到 `end_cb` 录完 `e1` 并 `done.store(2, release)` 后才释放；`begin` 所有失败/关闭路径返回 `nullptr` 前自行释放引用。wrapper 无条件 `end(h)`（`h` 为空立即返回），故引用严格 1:1 平衡。
- 槽位字段只由同一线程 `begin` 写入、程序顺序进入同线程 `end_cb`，`end_cb` 最后 release-store `done=2`；`stop` 只在 acquire-load `done==2` 后读取字段，构成单一 release/acquire happens-before 链（TSan 验证零告警）。`stop` 有 2 秒兜底超时，超时未完成槽因 `done!=2` 被跳过，不会解引用未初始化 `name`。
- GPU 回调绝不获取 `ctrl_mu`（anchor 只在 `startLocked` 锁内初始化，RPC 路径在 `start` 前先注册 compute/copy stream），`cached_events` 首次扩容到 `2*max_gpu` 后不再重分配。
- CPU `tls.stack` 每次成功 `begin` 严格 push 一项、`span_end` 严格 LIFO pop 一项（跨 gen 项只丢弃自身、绝不 `clear()` 栈），跨代手动 `stop/start` 不破坏嵌套配对。
- 口径说明：tracer 内部的 `hipEventSynchronize` 经 `dlsym` 直调（不在 engine `note_host_sync` 计数内）：采集中途热路径零 host sync；host sync 仅发生在 `start` 锚点 `anchor0`（1 次）与 `stop` 时各被测流尾事件排空 + `anchor1`（共流数次，非每 token、非每 kernel）。当前仅拦截首个命中的 backend `.so`（标准运行只用 `libclevis_shallow_infra_backend_mi50.so`）。
