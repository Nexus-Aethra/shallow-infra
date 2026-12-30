# Q8_0 非专家 GEMV 窄 shape 带宽专项报告（2026-12-30）

- 分支 / Worktree：`perf/q8-narrow-gemv` / `/home/wpp/si-wt/q8-narrow-gemv`
- 基点：`main@9f68937`（已含 PR #44–#48）
- 结论先行（如实总结）：
  - **微基准局部有效收益**：
    - `8192×256`（HC `up` / `head_up` 真实投影，HC `cols=256` 唯一真实 `case 0` shape）：单 buffer 循环（hot）有效带宽 **370.0 → 396.7 GB/s（1.072×，+7.2%）**，多 buffer >72MB 轮转（cold）**314.5 → 328.5 GB/s（1.045×）**，**未达 480 GB/s 目标**。
    - `cols=256` 较小非目标 rows（main 原先回退到 `launch_q8_variant<8,8>`）：`2048×256` hot **120.6 → 145.2 GB/s**、cold **89.1 → 120.0 GB/s**；`512×256` hot **32.9 → 39.7 GB/s**、cold **23.1 → 35.5 GB/s**；`4096×256` 与 `4097×256` hot 基本持平（4.4 µs 发射下限）、cold 提升 **3.7%–5.2%**。
    - `cols=512` 特定行窗口修复了基线严重的 gfx906/ROCm 启动网格停顿病理（`grid = ceil(rows/8) ∈ [505,514]`，即 `rows ∈ [4033,4112]`）：`4096×512` 从 **48.9 GB/s（45.6 µs，病理停顿）→ 396 GB/s 左右（~5.6 µs，约 8.0×）**，非整行 `4103×512` 从 **~92 GB/s → ~399 GB/s（约 4.3×）**，窗口端点 `4033×512`、`4112×512` 也分别提升 1.87× / 1.61×。窗口外（如 `2048×512`、`1024×512`）保持基线配置不动（实测 0.98×–1.00× 持平，在噪声内）。
    - **`260×8192`（`hc_*_down_inject` 窄行矩阵）未能突破**：PR #47 的 `<1,64,256,512,4>` 基线实测 hot **~294 GB/s**、cold **~260 GB/s**（用户口径下 ~297 GB/s 同源），本专项尝试 10 类不同访存/归约架构、约 50+ 模板与启动变体均未稳定超过它（详见第 4 节 roofline 分析），故**保持原分派不变**（微基准 B/A = 0.998×，逐位输出 `diff_words=0`），**430+ GB/s 目标未达成**。
  - **整模型 5×5 E2E（干净 LD_LIBRARY_PATH、零 LD_PRELOAD、锁内纯墙钟）：无显著正收益，统计上持平**。A（基线）均值 `20.1992 ms/token`（纯墙钟均值 TPS `49.557`），B（候选）均值 `20.3055 ms/token`（TPS `49.289`），均值差 **+0.1063 ms（+0.53%）**，两组分布完全重叠（A: 19.171–21.142 ms，B: 19.643–21.098 ms；组内标准差 ~0.6 ms）。**不将 E2E 持平描述为提升，是否合并由主会话/审核裁决**。
  - **正确性 / 回退 / 安全硬指标全部通过**：
    - 12 轮（含 C1/C2 `SI_Q8_FAST_GEMV=0` 回滚对照轮）340 个 greedy `ids` **100% 一致**，`generated_tokens=340`，`mode_a_enabled=true`（`runtime.expert_cache.mode_a_enabled`），`gpu_chain.cpu_matvec_calls=0`。
    - 专家缓存搬运统计各轮完全一致（`h2d_loads=2472`、`evictions=180`、`mean_ready=99.19`），排除了专家驻留行为差异，确认 E2E 波动来自时序/mclk 噪声。
    - W1 单测 `SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh`（外层未套 flock）：**ALL GREEN**（`test_device_backend`、`test_gemm_ops`、`test_moe_grouped`、3 个 CPU 测试全部 OK）。
    - `SI_Q8_FAST_GEMV=0` 微基准在全部 19 个测试 shape 上与主仓库基线 `=0` **逐位一致（`diff_words=0`）**；非目标 shape 在默认开关下也与基线逐位一致（`diff_words=0`）。全程 8080 未监听，结束 `rocm-smi --showpids` 无 KFD 残留，主仓库正式 `.so` 的 SHA256 测试前后未变。

## 1. 真实调用链与非专家 shape 核实

调用链：模型插件 `chain->matvecDev(w, type, rows, cols, ...)` → backend `matvecDev`（`w_type=8` 即 Q8_0）→ `gfx906_gemm_kernels.cpp` 中 `launch_gemv_on(stream, kind=0, ...)` 的 **`case 0`**。当 `SI_Q8_FAST_GEMV` 未设为 `'0'` 且 `(cols & 31) == 0` 时调用 `si_q8_matvec_opt::try_launch(...)`（`gfx906_matvec_q8_opt.h`）。

- `try_launch` 只被 `gfx906_gemm_kernels.cpp:172`（`case 0`）调用；专家 GEMV 走 `gfx906_moe_grouped*`（未改也不调用 `try_launch`），`lm_head` 为 Q6_K（不进入 `w_type=8` 分支）。本 PR **只修改 `gfx906_matvec_q8_opt.h`**（218 行，<900），未改 `gfx906_gemm_kernels.cpp`、`gfx906_moe_grouped*`、`gfx906_vec_kernels.cpp`、`gfx906_kernels.cpp`、model/engine 插件。
- `SI_Q8_FAST_GEMV=0` 在 `try_launch` 内直接 `return false`，同时 `launch_gemv_on` 自身的 `q8_fast` 静态开关也会跳过 PR #47 的 tile 选择，精确回滚到原始 `case 0` 内核（C1/C2 实测 E2E 均值 29.62 ms/token，且输出 IDs 与基线完全一致）。

### HC 在 `case 0` 的真实 Q8_0 shape 与权重字节占比

由 `qwen4_hc.cpp:12,42-48`（`hc_dim = cfg.hc * cfg.hidden = 4*2048 = 8192`，`hc_lr = 256`，`li_rows = hc_lr + (down_inject ? hc : 0)`）、`qwen4_forward.cpp:115,147,191` 及 `qwen4_config.cpp:148,151,214,239,242,280` 核实：

| 权重 | rows × cols | 单张量权重字节（Q8_0 `34/32` B/元素） | 每 token 调用次数 | 每 token 权重字节 | 调用来源 |
|---|---|---|---|---|---|
| `hc_*_down_inject` | `260 × 8192` | 2,263,040 B（2.159 MiB） | 80（40 层 × `hc_attn`/`hc_ffn`） | **181.04 MB** | `hc_mix_launch` → `matvecDev` |
| `hc_*_up` | `8192 × 256` | 2,228,224 B（2.125 MiB） | 80（层内 HC up） | **180.49 MB**（含 `head_up` 共 81 次） | 同上 |
| `output_hc_down`（`head_down`） | `256 × 8192` | 2,228,224 B | 1 | **2.23 MB** | `head` HC mix（`down_inject=nullptr`） |
| `output_hc_up`（`head_up`） | `8192 × 256` | 2,228,224 B | 1 | 计入上行 81 次合计 | `head` HC mix |

- HC 的 `case 0` Q8_0 权重合计 **363.76 MB/token**，占全部 `case 0` Q8_0 权重字节（约 **1704.88 MB/token**）的 **21.3%**，占全部 Q8_0 总读取量（约 **1860.85 MB/token**）的 **19.55%**。
- 模型中**不存在 `rows` 很小而 `cols` 非 8192/256 的 HC Q8_0 投影**。
- **重要澄清**：`cols=512` 相关的 `512×2048`（shexp gate/up）与 `2048×512`（shexp down）在 GGUF 中虽然是 Q8_0，但在 `qwen4_moe.cpp:88-112` 中走 `gpu_moe_shared_expert_f32` / `gpu_moe_shared_expert_async_f32`，**不经过 `case 0` / `si_hip_gfx906_qgemv_on_stream`**。因此 `cols=512` 的用户指定微基准测试 shape 属于非 HC 的 `case 0` 形状（不过分派优化本身对所有走 `case 0` 的对应形状生效）。`4096×512` 也不是模型真实 shape，其 45.6 µs 停顿修复属于消除 `case 0` 通用路径上的驱动/硬件病理。
- 其它 `case 0` Q8_0 shape（大 shape / 其它 cols）：`12288×2048` ×30（attn_qkv_gate，~26.74 MB/张）、`8192×2048` ×10（attn_q）、`2048×4096` ×40（GDN `ssm_out` ×30 + QSA `wo` ×10）、`64×2048` ×30（GDN `ssm_beta_alpha`）。这些路径的 `try_launch` 分派完全未改动。

## 2. 代码改动与运行时阈值分派

文件：`plugins/shallow-infra-backend-mi50/cpp/gfx906_matvec_q8_opt.h`（仅 `try_launch` 中 `case 256` 与 `case 512` 分派分支改动，+10/-2 行，原 `q8_opt_gemv_kernel` 模板零改动，未新增 kernel）。

1. `cols == 256`：
   - 基线：`rows >= 4096` 用 `launch_one<2, 16, 8, 256, 16>`（`R=2, LPR=16, BLK=256`），`rows < 4096` 返回 `false`（落回 `<8,8>` tile 变体）。
   - 候选：`rows >= 128` 使用 `launch_one<2, 8, 8, 128, 16>`（`R=2, LPR=8, NB=8, BLK=128, UNR=16`）。`LPR=8` 使每块覆盖行数更少、块数扩大约 4 倍（`8192×256` 从 128 块增至 256 块，分摊到全部 60 个 CU），每 lane 的列方向链更短且双行累加交错提升访存并行度；`rows < 128` 保持原回退。
2. `cols == 512`：
   - 基线：`rows >= 1024` 一律 `launch_one<1, 32, 16, 256, 16>`（`BLK=256`，每块 8 行，启动网格 `grid = ceil(rows/8)`）。
   - 候选：仅当 `grid` 落在 `[505, 514]`（`rows ∈ [4033, 4112]`）时改用 `launch_one<2, 16, 16, 128, 16>`（`R=2, LPR=16, BLK=128`），其余 `rows >= 1024` 原样使用基线 `<1,32,16,256,16>`。
3. 其它所有 `cols`（`2048 / 4096 / 8192` 等）及非整 32 倍数 `cols`：完全未动。权重 34B 块读取沿用原 kernel 的 `__builtin_memcpy`（无 `uint4*` 强转 UB），动态 LDS 沿用原 `cols*4` 字节（`cols=256` 为 1 KiB、`cols=512` 为 2 KiB，远小于 48 KiB），不新增任何 host sync / memset / H2D。

## 3. 微基准方法学与结果

### 方法学

- 直接对真实 backend `.so` 导出符号 `si_hip_gfx906_qgemv_on_stream`（`w_type=8`）测量，无测试 hook 混入正式代码：同一进程分别 `dlopen`（`RTLD_NOW|RTLD_LOCAL`）主仓库基线 `.so`（`/tmp/q8n_lib_base` 同源，SHA256 前缀 `bfe26ba666f914c7`）与候选 `.so`（SHA256 前缀 `cda9430eb0f9d32d`），分别取函数指针避免符号绑定混用。
- 全程在同一把 `/home/wpp/si-wt/.gpu_test.lock` flock 内运行；所有计时前做精度与越界检查。
- 精度参考：CPU 将每块 fp16 scale 与 32 个 int8 权重精确反量化后以 **double 累加**点积；输出 buffer 末尾附加 64 个 `12345.25f` 哨兵验证不越界（guard）。
- 带宽口径（与 PR #47 / 用户引用的 297、377 GB/s 一致，并补充 cold-cache）：
  - **hot**：同一权重 buffer 循环 1000 次（先 50 次 warmup），HIP event 计时取 7 次中位数；窄 shape 权重约 2.2 MB，驻留在 MI50 4MB L2 内。下方报告 3 次独立重复运行的均值。
  - **cold**：轮转 N 份不同权重的独立 buffer 使工作集 >72 MB（超出 L2），每次 256 次迭代取 5 次中位数均值。

### 精度、越界与回滚

- 全部 19 个测试 shape（含非整 tile 行数 `259×8192`、`4097×256`、`4103×512` 等）：`guardA=guardB=1`，无 HIP 错误、无越界。
- `max_abs` 均在 `4.3e-6 ~ 1.75e-5` 区间，基线与候选同数量级（部分候选略小）。`max_rel`（对 `|ref|+1e-6` 相对误差）A/B 均在同一量级（部分点因点积真值接近 0 而相对误差放大至 ~1e-3–9e-3，A/B 数值几乎一致，如 `8192×256` 两者均为 `9.238e-3`）。

| shape | max_abs A（基线） | max_abs B（候选） | max_rel A | max_rel B | 越界 guard A/B | `SI_Q8_FAST_GEMV=0` 时与基线逐位一致 |
|---|---|---|---|---|---|---|
| `260×8192` | 3.821e-5 | 3.821e-5 | 9.513e-4 | 9.513e-4 | OK / OK | 是（`diff_words=0`） |
| `259×8192`（非整行） | 3.564e-5 | 3.564e-5 | 3.812e-5 | 3.812e-5 | OK / OK | 是 |
| `8192×256` | 1.266e-5 | 8.845e-6 | 9.238e-3 | 9.238e-3 | OK / OK | 是 |
| `4096×256` | 7.610e-6 | 8.396e-6 | 5.590e-4 | 7.620e-4 | OK / OK | 是 |
| `4097×256`（非整行） | 1.088e-5 | 9.922e-6 | 1.821e-4 | 1.821e-4 | OK / OK | 是 |
| `2048×256` | 5.796e-6 | 7.635e-6 | 4.325e-4 | 4.501e-4 | OK / OK | 是 |
| `512×256` | 4.758e-6 | 7.321e-6 | 5.370e-6 | 1.275e-5 | OK / OK | 是 |
| `2048×512` | 1.236e-5 | 1.236e-5 | 6.789e-4 | 6.789e-4 | OK / OK | 是 |
| `4096×512` | 1.753e-5 | 1.552e-5 | 6.866e-4 | 7.259e-4 | OK / OK | 是 |
| `4103×512`（非整行） | 1.329e-5 | 1.329e-5 | 2.352e-3 | 1.915e-3 | OK / OK | 是 |
| `4033×512` | 1.460e-5 | 1.227e-5 | 2.266e-3 | 5.515e-3 | OK / OK | 是 |
| `4112×512` | 1.462e-5 | 1.640e-5 | 7.545e-4 | 5.283e-4 | OK / OK | 是 |
| `1024×512` | 1.290e-5 | 1.290e-5 | 1.948e-4 | 1.948e-4 | OK / OK | 是 |

### 带宽结果（3 次独立运行均值，GB/s）

| shape | 是否本 PR 改分派 | A hot | B hot | hot B/A | A cold | B cold | cold B/A | 备注 |
|---|---|---|---|---|---|---|---|---|
| `260×8192` | 否（探索后保留原最优配置） | 294.1 | 293.3 | 0.998×（持平） | 259.8 | 258.5 | 0.995× | 目标 430+ 未达成 |
| `256×8192` | 否 | 290.5 | 290.6 | 1.000× | 254.5 | 256.0 | 1.006× | 输出逐位一致 |
| `259×8192`（非整行） | 否 | 292.5 | 292.9 | 1.001× | 258.5 | 257.0 | 0.994× | 输出逐位一致 |
| `8192×256` | 是（`rows>=128`） | **370.0** | **396.7** | **1.072×** | **314.5** | **328.5** | **1.045×** | HC 真实 up 投影；480 目标未达 |
| `4096×256` | 是 | 253.4 | 250.5 | 0.988× | 196.9 | 207.1 | 1.052× | hot 在 4.4 µs 发射下限附近 |
| `4097×256`（非整行） | 是 | 251.6 | 251.8 | 1.001× | 199.2 | 206.6 | 1.037× | guard OK |
| `2048×256` | 是（基线回退 `<8,8>`） | 120.6 | 145.2 | 1.20× | 89.1 | 120.0 | 1.35× | 非目标较小 rows |
| `512×256` | 是（基线回退 `<8,8>`） | 32.9 | 39.7 | 1.21× | 23.1 | 35.5 | 1.54× | 非目标较小 rows |
| `2048×512` | 否（窗口外保持原分派） | 259.9 | 259.2 | 0.997× | 217.6 | 218.2 | 1.003× | 输出逐位一致 |
| `4096×512` | 是（病理窗口内） | **48.9** | **393.2** | **8.04×** | **48.9** | **340.1** | **6.96×** | 消除 45.6 µs 停顿 |
| `4103×512`（非整行） | 是 | 92.3 | 399.2 | **4.33×** | 93.4 | 341.1 | **3.65×** | guard OK |
| `4033×512` | 是（窗口下界） | 212.0 | 396.1 | 1.87× | 197.9 | 339.1 | 1.71× | 基线处于 10 µs 停顿带 |
| `4112×512` | 是（窗口上界） | 250.2 | 401.7 | 1.61× | 153.3 | 342.7 | 2.24× | 基线处于残余停顿带 |
| `1024×512` | 否（窗口外） | 151.1 | 148.8 | 0.984× | 131.2 | 131.3 | 1.000× | 逐轮波动约 ±3% |
| `12288×2048`（大 shape 对照） | 否 | 633.8 | 634.0 | 1.000× | 632.7 | 633.2 | 1.001× | 输出逐位一致 |
| `8192×2048` / `2048×4096` / `64×2048` / `63×2048`（非目标对照） | 否 | — | — | 0.998×–1.001× | — | — | 0.996×–1.006× | 输出均逐位一致（`diff_words=0`） |

### 回滚对照（`SI_Q8_FAST_GEMV=0`，全新进程避免 static 缓存）

`SI_Q8_FAST_GEMV=0` 下，候选 `.so` 与基线 `.so` 在全部 19 个 shape 上的输出 **逐位一致（`diff_words=0`）**，带宽亦一致（例如 `260×8192` 均约 130.6 GB/s、`8192×256` 均约 37.9 GB/s、`12288×2048` 均约 233 GB/s）。说明回滚开关精确回到原版 `case 0` 实现，未受本 PR 新分派残留影响。

## 4. 为什么 `260×8192` 未达 430 GB/s（roofline 与探索记录）

`260×8192` 的 Q8_0 权重为 2,263,040 B。PR #47 在 `cols=8192, rows<4096` 上使用的 `<1,64,256,512,4>`（`LPR=64` pair-load + LDS `x` swizzle + `__shfl_xor` 归约）已把原始 `case 0` 的 **131 GB/s** 提升到 **~294 GB/s（7.7 µs）**。

本专项在正式 `.so` 入口或同等内核上测试了以下 10 类架构方向（合计 50+ 配置）：

1. 现有 `q8_opt_gemv_kernel` 的 `LPR ∈ {32,64,128}`、`R ∈ {1,2,4}`、`BLK ∈ {64,128,256,512}`、`UNR ∈ {4,8,16}` 全网格扫描；
2. `swz3` / `swz4` LDS bank 布局与不同 `float4` 宽度变体；
3. 无 LDS 直读全局 `x`（标量与 `float4` 向量化两种，`t_nolds` / `n7.cpp`）：131–279 GB/s，均低于基线（lane 跨 32B 步长导致 L1 sector 重放/事务开销高于 LDS staging）；
4. 寄存器常驻 `x` 复用多行（`q8_xreg` / `xregb`）：最高约 232 GB/s（`cols=8192`）；
5. 列方向切分 + 两段 kernel / 原子归约（多 warp / split-column）：233 GB/s 左右，受额外 workspace 写回/清零与发射开销拖累；
6. 权重 `uint2`/`uint4` 8B 集中预读进寄存器再进 barrier（`t_wpre`）：修正索引后最高 ~269 GB/s，不及基线；
7. barrier 后立即整批 8×`uint4` 预载并插编译器内存栅栏强制发射（`t_allburst`，`localSizeBytes=0`）：solo 152–263 GB/s；
8. 跨 4 个 wavefront 每行 128 lanes 小 LDS 归约（`t_w128`）：最高 ~238 GB/s；
9. 扁平连续 `uint4` 纯读 roofline 探针：纯权重平坦读可达 **4.93 µs（~459 GB/s）**，但按 Q8_0 34B 块（2B scale + 32B qs）对齐的 pair-load 纯权重读 roofline 为 **7.08 µs（~320 GB/s）**，两者相差约 2.1 µs；
10. 45 µs 停顿病理专项诊断（`diag45*` / `grid_sweep*`）：确认停顿与特定 kernel 代码/VGPR 形态及特定 `grid` 窗口强相关（`BLK=256` 且 `grid` 在 505–514 区间，`4096×512` 稳定在 45.5–46.3 µs，混合其它 kernel 交替跑仍保持 ~45 µs 自身耗时），而同类配置 `BLK=128, R=2, LPR=16` 在完全相同 shape 上为 5.5–5.7 µs。

**物理解释**：`260×8192` 只有 260 行，LPR=64 时每块 8 行 → `grid=33` 块（60 个 CU 中只有 33 个 CU 分到块），每块还需把 32 KB 的 `x` 搬进 LDS（33 × 32 KB ≈ 1.06 MB 的额外 L2 `x` 读取，外加每块 32 KB LDS 写入和 barrier），而权重本身仅 2.26 MB。减小 `LPR` 虽然能把 `grid` 提到 65/130 块提高 CU 利用率，但 LDS `x` 流量按块数成倍放大（130 块 × 32 KB = 4.16 MB 的 `x` L2 流量，接近权重本身 2 倍），得不偿失。最终 K11 完整计算已做到 ~7.7 µs，距离按 34B 块对齐纯读下限 7.08 µs 只剩 ~0.6 µs；要达到 430 GB/s 需 ≤5.26 µs，必须打破 34B 块对齐 pair-load 走向扁平连续 `uint4` 读且几乎不付 `x` 归约/LDS 代价——在本次探索中未找到兼顾精确归约与平坦读的实现，因此选择保留原最优分派，不硬塞一个更差的配置。

## 5. W1 单测结果

命令（外层未套 flock，脚本内部自带 `/home/wpp/si-wt/.gpu_test.lock`）：

```bash
cd /home/wpp/si-wt/q8-narrow-gemv
source /home/wpp/shallow-infra-p0/env.sh
SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh
```

结果：**`W1 test runner: ALL GREEN`（exit 0）**

- `test_vram_manager: OK (62 checks)`
- `test_vram_residency: OK (60 checks)`
- `test_timeline_trace: OK (max_gpu_spans_per_cycle=164)`
- `test_device_backend: OK`
- `test_gemm_ops: OK`
- `test_moe_grouped: OK`

## 6. 整模型 5×5 干净交错 A/B（零 LD_PRELOAD，纯 LD_LIBRARY_PATH 整库切换）

### 配置核验

- A（基线）：`/tmp/q8n_lib_base/libclevis_shallow_infra_backend_mi50.so` → 软链至主仓库正式 backend `.so`（SHA256 前缀 `bfe26ba666f914c7`，mtime `2026-12-30 16:20:30`，测试后 SHA256 完全未变）。
- B（候选）：`/tmp/q8n_lib_cand/libclevis_shallow_infra_backend_mi50.so` → 软链至 18 路并行编译（20.2s，官方 nm 门禁通过）的候选 `.so`（SHA256 前缀 `cda9430eb0f9d32d`）。
- `readelf -d` 确认 engine 插件 `DT_NEEDED` 含 `libclevis_shallow_infra_backend_mi50.so`；`ldd` 在两组 `LD_LIBRARY_PATH` 下分别解析到 `/tmp/q8n_lib_base/...` 与 `/tmp/q8n_lib_cand/...`。
- 环境变量：`SI_MODEL_PLUGIN_PATH=/home/wpp/shallow-infra/plugins/shallow-infra-model-qwen4/build/clevis-plugin/libclevis_shallow_infra_model_qwen4.so`、`SI_W5_CONFIG_DIR=/home/wpp/shallow-infra/configs`、`MEAS_TOKENS=340`、`SI_W5_POSITIONS=512`，cwd `/home/wpp/shallow-infra`；`env -u LD_PRELOAD` 且未挂载 `/tmp/steady_tok.so`。
- 在同一次 `flock -w 1200 /home/wpp/si-wt/.gpu_test.lock` 内顺序运行 `A1 B1 A2 B2 A3 B3 A4 B4 A5 B5`，随后同锁运行 2 轮回滚对照 `C1 C2`（B 库 + `SI_Q8_FAST_GEMV=0`）。每次运行后检查 8080 端口（全程 0），另有后台 2s 周期只读巡检（无告警文件产生），锁末 `rocm-smi --showpids` 显示 `No KFD PIDs currently running`。

### 逐轮完整明细

| 轮次 | `ms_per_generated_token` | `elapsed_ms` | 纯墙钟 TPS `340/(elapsed_ms/1000)` | IDs 数 | IDs 与 A1 一致 | `mode_a_enabled` | `cpu_matvec_calls` | 8080 |
|---|---|---|---|---|---|---|---|---|
| A1（基线） | 19.1715 | 6518.29 | 52.161 | 340 | True | True | 0 | 未监听 |
| B1（候选） | 20.2252 | 6876.58 | 49.443 | 340 | True | True | 0 | 未监听 |
| A2 | 20.3557 | 6920.94 | 49.126 | 340 | True | True | 0 | 未监听 |
| B2 | 21.0981 | 7173.35 | 47.398 | 340 | True | True | 0 | 未监听 |
| A3 | 21.1424 | 7188.41 | 47.298 | 340 | True | True | 0 | 未监听 |
| B3 | 19.7074 | 6700.53 | 50.742 | 340 | True | True | 0 | 未监听 |
| A4 | 20.3336 | 6913.41 | 49.180 | 340 | True | True | 0 | 未监听 |
| B4 | 20.8539 | 7090.33 | 47.953 | 340 | True | True | 0 | 未监听 |
| A5 | 19.9930 | 6797.63 | 50.017 | 340 | True | True | 0 | 未监听 |
| B5 | 19.6430 | 6678.63 | 50.909 | 340 | True | True | 0 | 未监听 |
| C1（B 库 `SI_Q8_FAST_GEMV=0`） | 29.8179 | 10138.10 | 33.537 | 340 | True | True | 0 | 未监听 |
| C2（B 库 `SI_Q8_FAST_GEMV=0`） | 29.4195 | 10002.60 | 33.991 | 340 | True | True | 0 | 未监听 |

### 统计汇总（如实结论）

| 组 | n | `ms_per_generated_token` 均值 | 中位数 | 标准差 | 最小值 | 最大值 | 纯墙钟 TPS 均值 |
|---|---|---|---|---|---|---|---|
| A（主仓库基线） | 5 | **20.1992 ms** | 20.3336 ms | 0.6373 | 19.1715 | 21.1424 | **49.557 TPS** |
| B（候选默认开关） | 5 | **20.3055 ms** | 20.2252 ms | 0.5886 | 19.6430 | 21.0981 | **49.289 TPS** |
| C（候选 + `SI_Q8_FAST_GEMV=0`） | 2 | 29.6187 ms | 29.6187 ms | 0.1992 | 29.4195 | 29.8179 | 33.764 TPS |

- **B − A 均值差 = +0.1063 ms/token（+0.53%）**，即均值上 B 略慢 0.11 ms，但两组数值范围高度重叠（`max(B)=21.10` vs `max(A)=21.14`，`min(B)=19.64` vs `min(A)=19.17`），逐对 `(A_i − B_i)` 差值为 `[-1.0537, -0.7424, +1.4350, -0.5203, +0.3500]`（均值 -0.1063 ms），**E2E 属于统计持平/无显著差异，不能认定为正收益**。
- 与理论量级一致：HC `up` 投影每 token 81 次，微基准每次调用节省约 0.45 µs，理论累计收益仅 ~0.036 ms/token，远小于本机 `mclk=auto` 下约 ±0.6 ms/token 的运行间波动。
- 回滚组 C 均值 29.62 ms/token（比 PR #47 基线慢约 9.4 ms/token）说明 `SI_Q8_FAST_GEMV=0` 回滚确实生效（回到 PR #47 之前的原始 `case 0` 慢内核），且所有轮次 greedy `ids` 与 A1 完全一致，验证了数值等价性。
