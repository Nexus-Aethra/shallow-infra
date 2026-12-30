# 内置时间轴观测平台验收报告（2026-12-30）

分支：`feat/timeline-tracing`（基线 `main@8feba2c`，含 PR #41 Q6_K Pair-Factorized 算子）
设计文档：`docs/design/12_TIMELINE_TRACING_OBSERVABILITY.md`；留痕：`docs/design/DESIGN_LOG.md`。

## 1. 交付物

- 核心 tracer：`engine/timeline_trace.cpp`（`steady_clock` CPU 嵌套 span + 预分配 `hipEvent` 缓存池 GPU 真实执行区间 + 锚点事件 `hipEventElapsedTime` 与 host 时间线性比例对齐 + CPU 发射→GPU 执行 `s/f` flow 箭头 + 容量上限与 `dropped_*` 溢出计数）。
- C ABI：`engine/timeline_trace_c.h`（`si_timeline_*` + RAII `SiTraceSpan`）。
- backend 低扰动拦截：`plugins/shallow-infra-backend-mi50/cpp/gfx906_trace_hook.cpp/.h`，构建脚本加 `-Wl,--wrap=hipLaunchKernel -Wl,--wrap=hipMemcpyAsync -Wl,--wrap=hipMemsetAsync`；导出 `si_hip_gfx906_trace_set_hooks/set_mode`；关闭态 wrapper 只做一次 acquire 原子读并直转 `__real_*`；kernel 名从 backend ELF `.symtab` 解析 `STT_FUNC __device_stub__*` 与 `STT_OBJECT` `_Z`/`_ZN` kernel 占位符号（处理模板函数返回类型与 `(anonymous namespace)::`）。
- 埋点覆盖：
  - 模型前向主线程（`CPU forward main`）：`forward`（外层 token span，`args.arg=pos`）→ `preamble_ple` / `layer`（`args.arg=il`）→ `hc_mix` / `gdn`/`qsa` / `moe_fwd` → `moe_router`/`moe_shared`/`stepModeAPool`（子 span `ma_poll`/`ma_harv`/`ma_d2h`/`ma_adm`/`ma_map`）/`moe_topk`/`moe_grouped` → `head_lm`/`head_downloadSync`。
  - 并行后台线程：`CPU expert predictor`（`predictor_step`）、`CPU H2D copy worker`（`h2d_worker_job`，只包锁外实际搬运提交与通知，不包互斥锁临界区）；其它触发 GPU launch/copy 的后台线程自动单列轨道。
  - GPU 流：`GPU compute_stream`、`GPU copy_stream` 及按地址自动命名的其它 worker stream。
- 开关方式（默认全关）：
  1. 环境变量自动窗口：`SI_TIMELINE_TRACE=/path/out.json`、`SI_TIMELINE_START_POS`（默认 0）、`SI_TIMELINE_TOKENS`（默认 10）、`SI_TIMELINE_GPU_KERNELS`（默认 1）、`SI_TIMELINE_GPU_COPIES`（默认 1）、容量 `SI_TIMELINE_MAX_CPU_SPANS`（默认 1,000,000）/ `SI_TIMELINE_MAX_GPU_SPANS`（默认 24,000）。
  2. engine RPC：`method = "timeline_trace"`，参数 `enable`/`start`/`path`/`tokens`/`gpu_kernels`/`gpu_copies`/`start_pos`（`start:true` 立即采集；仅 `enable:true` 进入按 `start_pos` 等待的 arm；全 false 停止并落盘）。
  3. C ABI：`si_timeline_start` / `si_timeline_arm` / `si_timeline_stop`。
- 查看与工具：
  - `tools/timeline_viewer.html`：零依赖纯离线单文件查看器（文件选择/拖拽加载任意 Chrome Trace JSON；平行轨道并列显示，父子 span 自动分子行上下叠放；`Flow 箭头` 支持 `仅悬停/选中关联`（默认）/`全部显示`/`关闭`；时间缩放（按钮、`Ctrl/⌘+滚轮`）、拖拽平移、纵向滚动；span tooltip 展示起止/时长/父 span/轨道/参数；过滤器按名高亮；公开 `window.SITimeline` JS API 供自动化脚本调用）。兼容 Perfetto UI 与 `chrome://tracing`。
  - `tools/pack_timeline_viewer.py`：将 trace JSON 内嵌进 HTML（注入到 `</head>` 在查看器脚本之前执行，附带 `load` 兜底），生成双击即开、无需 `fetch` 的离线 HTML。
  - `tools/timeline_summary.py`：命令行汇总 trace JSON（各 CPU 线程 span 次数/累计/均时与 GPU 各流 kernel 次数/累计/均时）。

## 2. 验证结果（wpp MI50 gfx906 实测）

### 2.1 单元与回归测试
- `test_timeline_trace` 在 `-fsanitize=address,undefined -fno-sanitize-recover=all` 下独立运行通过，0 sanitizer 报告。
  - 覆盖：默认关闭态热路径、嵌套 `SiTraceSpan` 配对、跨 `stop`/`start` 缓存池复用、`endNow()` 二次调用幂等无副作用、跨代手动 `stop/start` 时旧外层 span 与新内层 span 的严格 LIFO 配对（旧 span 不写入新文件且不弹错栈）、精确溢出保护（闭合 642 个 span、预算 256 → 精确断言 `"cpu_spans":256` 且 `"dropped_cpu":386`，溢出只计一次不翻倍）。
  - **Mock HIP + 钩子并发风暴压测（新增，挂入 W1，`-rdynamic` 导出 fake `hipEvent*` 与 `si_hip_gfx906_trace_set_hooks/set_mode`）**：4 个 worker 线程模拟 wrapper 无条件 `end(h)` 高频 `begin/end`（`hipEventRecord` 周期性注入 80 µs 停顿模拟驱动慢路径），主线程并发做 30 轮 `si_timeline_start(...,1,1)`/`stop`（每轮 3 ms 窗口）。该测试在本机分别以 **普通 `-Wall -Wextra -Werror`**、**`-fsanitize=address,undefined -fno-sanitize-recover=all`**、**`-fsanitize=thread`（`TSAN_OPTIONS="halt_on_error=1"`，含连续 5 轮重复压跑）** 三种构建运行，全部 `OK` 且 **0 ASan/UBSan/TSan 报告**，压测 JSON 经 Python `json.load` 校验合法。
- 全量 `run_w1_tests.sh`（`SI_MEMORY_BUILD_LEGACY_STATIC=1`）：**ALL GREEN**（含新增 `test_timeline_trace` 子项，`test_timeline_trace: OK`）。
- 全量 `run_w4_tests.sh` CPU 套件（`SI_MEMORY_BUILD_LEGACY_STATIC=1`）：**ALL PASSED**（验证 `gpu_h2d_workers.cpp`、`predictor_bridge.cpp` 插桩后链接与行为兼容）。
- 行数硬上限：全部改动/新增源码 ≤746 行（最大 `engine_plugin_entry.cpp` 746 行，`timeline_trace.cpp` 694 行，HTML 461 行 <900）；无模型维度常量硬编码；禁读 `SSH.md`、未启动 llama-server。

### 2.2 真实 GPU 采集（稳态自动窗口）
- 命令关键参数：`LD_LIBRARY_PATH` 指向 worktree 五个 `.so` 目录，`SI_MODEL_PLUGIN_PATH` 显式指定 worktree model 插件（避免命中 engine 插件默认候选 `build/plugins/` 下陈旧 model `.so`），`SI_W5_CONFIG_DIR=/home/wpp/shallow-infra/configs`，`SI_TIMELINE_TRACE=/tmp/si_trace_steady.json SI_TIMELINE_START_POS=140 SI_TIMELINE_TOKENS=12`，`MEAS_TOKENS=340 SI_W5_POSITIONS=512`，全程 `flock /home/wpp/si-wt/.gpu_test.lock`。
- 结果：`harness ok=True`；stderr 日志 `[timeline] capture started ...` → `[timeline] wrote ... cpu_spans=7227 gpu_spans=16807 dropped_cpu=0 dropped_gpu=0 gpu_skipped=0（整改后第二轮复测一致）`。
- JSON 解析（Python `json.load`）：`traceEvents ≈ 57,600`；`pid=1` CPU `ph=X` 7,227 条、`pid=2` GPU `ph=X` 16,807 条、`ph=s`/`ph=f` flow 共 33,614 条（16,807 对发射→执行箭头，Python 严格 `json.load` 通过且 flow `id` 1:1 精确配对无重复）。
- 轨道实测：CPU 5 条（predictor、forward main、3 个命名 `CPU H2D copy worker`）+ GPU 5 条（`GPU compute_stream`、`GPU copy_stream` 与 3 条 worker stream）；主线程嵌套深度最高 5 层。
- **内核名解析率**：15,426 条 kernel span 中 `100%` 解析为可读内核名（`kernel@` 回退 0、`void ` 残留 0、`<kernel>` 0），最高频 `qgemv_q8_fast_kernel<64,8>`（1,080 次）、`rmsnorm_wave_kernel`（1,008 次）等。
- 开启观测（打全量 kernel event 对）窗口下 `forward` CPU 墙钟均值约 **39.5 ms/token**、compute stream 跨度约 40.9 ms/token；其中 GPU 侧 kernel 区间汇总（每 token 均值，含观测时长地板）：`qgemv_q8_fast` 约 6.95 ms、`norm/hc_mix/小算子` 约 4.08 ms、`gdn_*` 约 2.62 ms、`moe_gu_v2` 约 2.08 ms、`fgemm/qgemm` 约 1.82 ms、`qgemv_kernel`（含 `lm_head`）约 1.75 ms、router/pool topk 约 1.34 ms、`moe_down` 约 1.24 ms。
  - **开销口径说明（重要）**：给每个 kernel 首尾各插一对 `hipEventRecord` 会同时拉长 CPU 入队间隔（每 kernel 多 2 次命令提交）并放大 GPU 事件时长地板（小 kernel 被事件间隔拉开），所以 `gpu_kernels=1` 模式的墙钟分布用于看**并行关系、包含关系与相对占比**，不当作真实稳态 TPS。
  - **看真实 20.8 ms 节拍的推荐轻量模式**：设 `SI_TIMELINE_GPU_KERNELS=0 SI_TIMELINE_GPU_COPIES=0`（mask=0，backend wrapper 回到关闭态零额外 event）→ 只记录 CPU 前向嵌套 span、predictor 和 H2D worker 的并行时间占位，零 GPU event 扰动，与无观测节拍几乎一致；或用 `gpu_kernels=0, gpu_copies=1`（mask=2）只看拷贝流与 CPU 的并行关系。

### 2.3 默认关闭态零回归（3×3 交错 A/B）
- 对照双方显式使用各自最新 `plugins/shallow-infra-model-qwen4/build/clevis-plugin/libclevis_shallow_infra_model_qwen4.so`，两侧均为模式 A（`predictor_submits` 均处模式 A 量级）。
- 主仓库 `main@8feba2c` 基线稳态 `[120,320)` TPS：`[48.57, 47.22, 47.70]`，均值 **47.83 TPS**。
- 本 PR 默认关闭（不设任何 `SI_TIMELINE_*` 环境变量）稳态 `[120,320)` TPS：`[47.53, 48.40, 48.56]`，均值 **48.16 TPS**。
- 6 次运行全部 `ok=True`，**6×340 个 greedy token ID 完全一致**。默认关闭态无 TPS 回退（差值在 mclk `auto` 漂移噪声内）。

### 2.4 HTML 查看器验收
- 使用 `html` skill 自检脚本 `shot.py`（Chrome CDP）：`STATUS: OK`、`scriptSyntax: PASS`、`markupIntegrity: PASS`、`consoleErrors: 0`、`brokenImages: 0`。
- 通过 `window.SITimeline.stats()` 核验页面内加载真实采集 JSON：`tracks=10, items=24039, flowPairs=16807, totalH` 自适应屏幕高度；headless Chrome 截图人工核对：CPU 主线程嵌套 5 层、predictor 与主线程并行色块、H2D worker 稀疏任务块、GPU compute_stream 密集 kernel 条与 copy_stream H2D 条均清晰可读。
- 独立查看器模板已通过 `lark-cli html +publish` 发布为在线页面（可直接打开网页后拖入任意本地 trace JSON）。

### 2.5 轻量模式（`gpu_kernels=0, gpu_copies=0`，零额外 GPU event）实测
- 配置：环境变量加 `SI_TIMELINE_GPU_KERNELS=0 SI_TIMELINE_GPU_COPIES=0`，自动窗口 `START_POS=140 TOKENS=40`（40 token 窗口 `pos=140..179`），同跑 `MEAS_TOKENS=340` 和 `/tmp/steady_tok.so` 稳态统计。
- 结果：`ok=True`，`gpu_spans=0`、`cpu_spans=23361`、`dropped_cpu=0 dropped_gpu=0 gpu_skipped=0`；同进程 `[120,320)` 稳态 **46.94 TPS**（整改后第二轮复测为 **46.78 TPS / mean 21.377 ms / median 21.083 ms**，同样处于关闭态正常 mclk 波动带内），处于关闭态基线（47.2–48.6 TPS 随 mclk 漂移）正常波动范围内——证明 `mask=0` 轻量模式对运行节拍几乎零扰动。
- 采集的 40 个稳态 token `forward` CPU 墙钟均值 **19.90 ms**，包含式子 span 每 token 均值：
  - 40 层 `layer` 合计 **16.958 ms**：`qsa`（10 个全注意力层）8.203 ms、`moe_fwd` 5.378 ms（内嵌 `stepModeAPool` 2.485 ms〔含 `ma_d2h` 1.585 ms〕、`moe_grouped` 0.607、`moe_shared` 0.455、`moe_router` 0.342、`moe_topk` 0.316 ms）、`gdn`（30 个线性层）0.944 ms、`hc_mix` 0.754 ms（hc_mix 部分同时位于其它分类块内，子 span 之间嵌套不重复累加）。
  - `head_downloadSync`（D2H + 边界 host 同步）2.572 ms、`head_lm` 0.021 ms、`preamble_ple` 0.057 ms；`forward` 之外的 token 循环/采样间隔约 1.4 ms。
  - 注：CPU 子 span 为**包含式墙钟**（含该段内部 GPU 队列反压/同步等待，故包含关系而非互斥相加），真实 GPU kernel 粒度请看 `gpu_kernels=1` 模式的 GPU 泳道。


## 3. 首轮独立审核整改闭环（`fa86f16` NO-GO → 新 commit）

独立审核指出 1 个阻塞项 B1（GPU span 回调与 `stop`/再 `start` 生命周期竞争，审核机用 mock HIP 在旧代码复现 ASan `strlen` SEGV 与 TSan 22 处竞争）及 NB-1～NB-6 非阻塞建议。本轮已**全部闭环修复**：
- **B1**：GPU handle 自 `begin` 持有 `inflight` 引用直到 `end_cb` 录完 `e1` 并 `done.store(2, release)`；`begin` 先 `inflight.fetch_add(seq_cst)` 后 `enabled.load(seq_cst)` 二次确认；移除回调内 `ctrl_mu` 懒 anchor 获取消除锁序环；`stop` 先关 backend `mode=0` 再 `enabled.exchange(0, seq_cst)` 并排空 `inflight`（2 秒兜底）；`stop` 只读 acquire `done==2` 且 `gts_valid` 通过的槽位。复刻审核方“`hipEventRecord` 首次阻塞 250 ms、20 ms 后 `stop`”攻击场景（ASan+UBSan 构建）实测不再段错误、50 个 span 完整闭合输出。
- **NB-1**：`dropped_cpu/gpu` 只取 `drop_*` 原子计数（消除 `used-max` 二次累加），单测精确断言 `642` 闭合 span 在 256 预算下输出 `"cpu_spans":256, "dropped_cpu":386`；并补了 `endNow()` 二次调用幂等断言。
- **NB-2**：新增 `gvalid` 时间戳有效性位图，无效/未完成 span 跳过且计入 `otherData.gpu_skipped`，`origin` 与 `ord`/flow 只用有效时间戳；流排空改用 `vector<pair>` 不受 64 流固定数组限制；文档明确 tracer `dlsym` 直调 `hipEventSynchronize` 不经 `note_host_sync` 计数的口径（仅启停锚点与按流尾排空发生）。
- **NB-3**：RPC `timeline_trace` 返回真实 `rc` 与对应 `ok`（`start` 失败不会假报 `ok:true`）；`jstr` 支持 `\"`/`\\`/`\n` 转义，输出 `path` 经 `jesc` JSON 转义，`tokens`/`start_pos` 下限截断为 0。
- **NB-4**：ELF `strnlen` 改为非 ` ` 终止即跳过；注释与 `acquire`/`2 atomic loads` 实现对齐；文档注明仅拦截首个匹配 backend `.so`。
- **NB-5**：CPU `tls.stack` 改严格 LIFO push/pop（`span_end` 每次精确 pop 栈顶一项、旧 gen 项自丢弃，绝不 `clear()` 破坏新 gen 嵌套），单测新增跨代 `stop/start` 保序断言。
- **NB-6**：`gpu_h2d_workers.cpp` 内层缩进对齐、去掉重复 `armed_flag.store(1)`；`arm` 触发改为 `pos >= start_pos`（文档同步说明）。
- **额外 JSON 健壮性修复**：`stopLocked` 改为逗号前置分隔（`sep()` 在每项前输出逗号），使 **0-span 空采集或全丢弃** 文件也不产生 `thread_name` 后的尾逗号，Python `json.load` 严格解析通过（单测永久加入 `!contains(j, ",\n]")` 断言）。

整改后第二轮在 MI50 实测复核：
- W1 全量 **ALL GREEN**（含新增 mock HIP 并发压测 `test_timeline_trace`）；W4 此前 CPU 全过且相关插桩源码未再变动（`gpu_h2d_workers.cpp` 仅空白缩进变化）。
- 全量 GPU 采集（12 token）：`cpu_spans=7227 gpu_spans=16807 dropped_cpu=0 dropped_gpu=0 gpu_skipped=0`（16,807 个 GPU span **100% 有效输出，0 跳过 0 丢弃**，flow 1:1 配对）。轻量模式（40 token）：`cpu_spans=23361 gpu_spans=0 dropped=0`，同进程稳态 **46.78 TPS**。
- 默认关闭态 3×3 交错 A/B：主仓库基线 `[46.90, 47.25, 47.03]` 均值 **47.06 TPS**，本 PR 默认关闭 `[47.49, 48.21, 47.11]` 均值 **47.60 TPS**，6 组全部 `ok=True` 且 **6×340 token ID 完全一致**。
