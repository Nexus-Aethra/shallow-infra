# MoE 专家 GEMV V3 集中访存优化报告（纯算子等价）

日期：2026-12-30
范围：`plugins/shallow-infra-backend-mi50` 的 `gpu_moe_grouped`（row-parallel V2 接管路径之上），不改路由、不改专家池/置换策略、不做精度近似。
分支：`perf/moe-expert-gemv-bandwidth`（基于 `main@ab4ec37`）。

## 1. 定位与动机

在模式 A（PR #39 起）+ MoE V2（PR #39 / #40 / #41）之后，对 MoE 专家 GEMV 做分项微基准拆解（`hidden=2048, ff=512, top_k=8`，`n_slots=64` 模拟分散常驻槽位映射，每次含调用方 `hipMemsetAsync(out)` 与 ABI `gpu_moe_grouped` 调用）：

- V2 分阶段耗时（净 kernel + 一次小 memset）：Q4_K gate/up 约 **38.9 µs**，Q5_K gate/up 约 **57.0 µs**，Q5_K down（RPW=4）约 **30.2 µs**，Q6_K pair down 约 **22.3 µs**。
- 同形状纯权重读取 roofline：扁平 16.3 MB `uint4` 连续读在 MI50 上可达 **~800 GB/s（~20.3 µs）**，说明 V2 的访存仍有较大余量。
- 根因分析：gfx906（GCN）wavefront **指令严格顺序发射**。V2 `gu_dots_qk` 与 `down_dot_qk` 的内层循环里，`d/dmin`（fp16）、`scales`（多次 u32 标量读）和 `qs/qh`（uint4）的读取与 fp16 转换、scale 提取算术交错排列，被拆成多波串行 `s_waitcnt` 等待，HBM 延迟未能合并重叠。

## 2. 优化设计（`gfx906_moe_grouped_v3.h`）

1. **GU 循环顶集中发射全部全局 load（`gu_dot_batch_v3`）**：在每轮 superblock 循环体最开头一次性发射 `d`、`dmin`（`__builtin_memcpy` 2B 读）、12B `scales`（3 个 4B 对齐 u32 读）和 `qs/qh`（16B `uint4` memcpy 读），随后统一做 fp16 转换、scale 提取与 FMA 点积。所有全局 load 共享同一个内存等待点，并发在飞。**点积累加顺序、LDS `sh_x`/`sh_xsum` 排布、16 lanes/row shuffle 归约与 SwiGLU 公式与 V2 完全一致（GU 分项 `relL2 = 0.00`）**。循环固定 `#pragma unroll 1`（实测 `unroll 2` 因 VGPR 增加反而退化）。
2. **Q5_K down 集中 load + `RPW=8`**（`moe_down_q5_v3_kernel`）：同样采用循环顶集中 load；同时把每行 lane 数从 16 改为 8（每 warp 8 行，`b_step=1` 遍历全部 `nb` 个 superblock，8 个 lane 各读连续 16B `qs` 拼满一个 256 元素 superblock），提高 `nb=2`（`ff=512`）时的每 lane 工作量与 occupancy。
3. **严格保留 V2 守卫与回退**：
   - 所有原 `launch_fast_pair` 分派条件（`KindGu∈{1,2}`、`KindDown∈{2,3}`、`hidden%256==0 && ff%256==0`、`gu_lds/d_lds ≤ 48 KiB`、`use_q6k_pair` LDS 判定）完全不变。
   - **Q6_K pair down 保留原 V2 `moe_down_q6k_pair_kernel` 不动**（实测它已优于普通 `moe_down_v2_kernel`）。
   - `KindDown == 3` 非 pair 分支也保持原 V2 `moe_down_v2_kernel` 路径。
   - 新增运行时回滚开关 **`SI_MOE_V3_GEMV=0`**：设为 `0` 时精确走原 V2 GU 与 V2 down 代码路径；未设或为其它值时默认启用 V3。原有 `SI_MOE_FAST_GEMV=0`（回退到 V2 之前的 row-pair 基线）继续有效。
   - 不引入任何额外 host 同步或 H2D/D2H（与 V2 一样纯异步 kernel launch + 调用方 memset）。

## 3. 微基准（ABI `si_hip_gfx906_moe_grouped_on_stream`，`hidden=2048, ff=512, top_k=8, n_slots=64`，含 memset，同库内分进程交错 `V3=0` / `V3=1` × 2 轮，每轮 7×100 次均值，GPU flock 串行）

| 组合 (gu / down) | V2（关 V3） | V3 | 提速 | V3 vs V2 relL2 |
|---|---|---|---|---|
| Q4_K / Q6_K | 60.85 µs | **57.50 µs** | 1.058× | 5.4e-8 |
| Q4_K / Q5_K | 70.90 µs | **62.63 µs** | 1.132× | 4.6e-8 |
| Q5_K / Q6_K | 79.29 µs | **74.08 µs** | 1.070× | 5.6e-8 |
| Q5_K / Q5_K | 89.22 µs | **78.80 µs** | 1.132× | 3.0e-8 |
| 均值 | 75.07 µs | **68.25 µs** | 1.100× | < 6e-8 |

- V3 vs V2 输出 `relL2` 在 3.0e-8 ~ 5.6e-8 之间（远小于 1e-4 容差，比 V2 对原始基线的 ~3e-7 更小；Q5K down RPW 变化仅改变浮点归约次序与 atomicAdd 次序的 ULP 舍入）。
- 分项独立微基准（7 轮交错，精度对齐 V2）：Q4_K GU 38.9→35.0 µs、Q5_K GU 57.0→51.0 µs（`relL2=0`）、Q5_K down RPW8 集中 load 26.0 µs（V2 RPW4 为 30.2 µs）。


## 4. W1 官方回归测试与端到端 A/B 验收（诚实结论）

### W1 测试
- `SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh`（在 worktree 下执行、未套外层 flock）：**ALL GREEN（exit=0）**。`test_moe_grouped` 覆盖 Q4_K/Q5_K/Q6_K/Q8_0 混合量化、非标准块数（如 `H=1024 F=768`）、槽位跳过与回退路径全部通过，输出精度 `scale_rel` 在 1.7e-7 ~ 6.4e-7。测试后 `No KFD PIDs`、8080 未监听。

### 端到端测试方法一（带 `/tmp/steady_tok.so` 钩子 + `LD_PRELOAD` 候选库）：发现测量口径失真，作废
- 在稳态窗口 `[120,320)` 的 `[ss]` 行里 `B_v3` 曾报 51.36 TPS vs 基线 `A_main` 50.62 TPS（看似 +0.73 TPS），但**同一份运行的 JSON 纯墙钟 `elapsed_ms` 却显示 `B_v3` 比基线慢 1.6–2.5 TPS**。
- 根因：`steady_tok.so` 的 `mark_sync` 只记录**相邻两次同步间隔 >10 ms** 的点，随后用 `(sync_end[320]-sync_end[120])/200` 计算间隔。当被测内核耗时改变使部分同步间隔跌破 10 ms 被过滤后，`sync_end` 下标不再一一对应真实 token 序号，分母固定 200 而实际跨越 token 数 <200，导致伪造出偏高的 TPS。此外 `LD_PRELOAD` 注入 backend 与目标插件原本的 `RUNPATH` 加载方式不同，会扰动符号绑定与代码段布局。

### 端到端测试方法二（零 `LD_PRELOAD` 钩子，`LD_LIBRARY_PATH` 整库原生切换，`ldd` 核实解析路径，纯墙钟统计）：采纳该口径
基线/候选两臂均含已合入的 PR #44（`lm_head` 优化），候选分支合入了 `e52fc087` 后用 18 路并行重编候选与主仓库 `.so`（官方 nm 门禁全过），GPU 独占 flock 内 3×3 交错（顺序 `A B C` × 3 轮），`MEAS_TOKENS=340, SI_W5_POSITIONS=512`：

| 组别 | 配置 | 三次 `ms_per_generated_token`（含 5-token prefill） | 均值 | 全程 TPS 均值 | 340 greedy IDs |
|---|---|---|---|---|---|
| A | 主仓库基线（`LD_LIBRARY_PATH` 主仓库 backend） | 22.202 / 22.820 / 22.566 ms | **22.529 ms** | 44.39 TPS | 基准 |
| B | 候选库 V3 开启（`SI_MOE_V3_GEMV=1`） | 22.406 / 22.718 / 22.656 ms | **22.594 ms** | 44.26 TPS | **与 A 100% 一致** |
| C | 同一候选库关闭 V3（`SI_MOE_V3_GEMV=0`） | 22.898 / 22.824 / 23.320 ms | **23.014 ms** | 43.46 TPS | **与 A 100% 一致** |

- **结论**：MoE V3 在算子/ABI 层面确有其效（四种组合提速 5.8%–13.2%、精度 `relL2` < 6e-8、greedy token IDs 100% 等价、W1 全绿、带一键回滚开关），但**在整模型 ~20 ms/token 的解码链路中，E2E 净收益未能在运行噪声中显现（B 与 A 差仅 0.065 ms，约 ±0.13 TPS，远小于 C 同库关 V3 时的 0.42 ms 二进制排布/频率波动）**。微基准省下的约 6.7 µs/层大概率被层间发射间隙与代码对齐噪声吸收。
- **处置决定**：作为备查优化分支保留（可继续用 `SI_MOE_V3_GEMV=0` 对照实验，或在后续消除层间气泡/推关键路径后再评估），**不合并入 `main`**，避免给主干引入无可测量收益的热路径改动。

