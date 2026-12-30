# MoE 专家 GEMV 算子 V2 优化报告（方向 1：纯算子级，模式 A 之上）

日期：2026-12-30
范围：`plugins/shallow-infra-backend-mi50` 的 `gpu_moe_grouped`（row-parallel 路径），不改路由、不改专家池/置换策略、不做精度近似。
分支：`perf/moe-expert-gemv`，基于 `main@0421819`（模式 A 合并态）。

## 1. 动机与瓶颈

模式 A 合并后稳态约 **45 TPS**（22.2 ms/token）。稳态专家搬运量已经很小，主要瓶颈转向每 token 每层 routed expert GEMV 对专家权重的 HBM 读取与反量化开销：

- 模型 `Qwen4-35B-A3B-UD-Q4_K_XL`（hidden=2048, ff=512, top_k=8, 256 专家）的 `ffn_gate_exps`/`ffn_up_exps` 实际为 **Q4_K(12) 与 Q5_K(13) 跨层混排**，`ffn_down_exps` 实际为 **Q5_K(13) 与 Q6_K(14) 混排**。
- 基线 `launch_row_pair` 跑 row-parallel 双 kernel（gate_up + down，外加调用方 `hipMemsetAsync` 清零 `out`）。微基准（3 轮均值）：
  - `(Q4_K, Q6_K)`：90.0 µs；`(Q4_K, Q5_K)`：88.7 µs；`(Q5_K, Q6_K)`：109.4 µs；`(Q5_K, Q5_K)`：107.9 µs。
  - 有效带宽约 150–198 GB/s，相对 MI50 HBM 理论 ~1024 GB/s 还有明显余量。

## 2. 优化设计（纯数学/访存等价变换）

新增 `cpp/gfx906_moe_grouped_fast.h`（namespace `siw1_fast`），在 `launch_row_pair` 入口优先尝试接管；不满足条件或 `SI_MOE_FAST_GEMV=0` 时原样回退基线代码。

1. **K-quant 点积代数因式分解**
   对每个 16 元素子块，把 $\sum (d\cdot sc\cdot q - d_{\min}\cdot m)\,x$ 拆成 $d\cdot sc \sum (q\cdot x) - d_{\min}\cdot m \sum x$。主循环内只做**纯整数 nibble × 浮点 x 的 FMA 累加**（不逐元素乘 `d*sc` 也不逐元素减 `min`），每 16 元素子块只做一次 scale/min 校正（用预计算的 16 元素块和 `sh_xsum`）。
2. **LDS 暂存输入与 16 元素块和**
   `x`（gate_up）或 `hbuf`（down）协作加载进动态共享内存 `sh_x`（`float4` 读），并预计算 `sh_xsum16 = sum(sh_x[16*i..16*i+15])`。与 lane 内两段连续 16 元素权重布局（`bl..bl+15` 与 `bl+32..bl+47`）精确对应。
   - Q6_K down 不需要 `sh_xsum`，通过 `stage_x_lds<NeedSum>` 模板参数跳过其计算与一次 `__syncthreads()`，并节省 LDS 分配。
3. **gate/up 共享 `x` 加载与 4 行/warp 联合计算**
   同一循环同时算 gate 与 up，共享 LDS 中 `xl/xh` 的读取；每 warp 处理 4 行（每行 16 lane，`b_step=2`），`float4` 多累加器独立 FMA 链；归约只需 4 步 `warp_allreduce_sum_width(val, 16)` shuffle，4 行并行写出（带 `row < rows` 边界保护）。
4. **Q6_K down 向量化加载**
   基线 `dot_quant_row_width` 对 Q6_K 做 32 次独立 `uint16_t` 2B 标量读；V2 改为 **4 次 `uint4`（16B）向量读**（`ql` 2 个、`qh` 2 个）进寄存器后按位移解包，索引与基线 `ql_words`/`qh_words` 逐元素一致。
5. **scale/min 32-bit 字读取**
   `scales`（偏移 4，Q4_K/Q5_K superblock 尺寸 144/176 均 4B 对齐）用 3 个 `uint32_t` 读入寄存器，按 `get_scale_min_k4` 同式移位掩码提取 6-bit scale/min，避免逐字节访存。
   - 注：原型曾测试 `b` 循环 `#pragma unroll 2`，因寄存器压力反而变慢（gate_up Q4_K 34.5→37.5 µs），正式版未采用。

### 分派条件与回退
- 编译期仅实例化 `KindGu ∈ {1,2}`（Q4_K/Q5_K）、`KindDown ∈ {2,3}`（Q5_K/Q6_K）的 `if constexpr` 组合，恰好覆盖模型所有 routed expert 层；其他类型组合（含 Q8_0 等）直接返回 false 走基线。
- 运行时条件：环境变量 `SI_MOE_FAST_GEMV` 未设为 `0`（默认开启）；`hidden % 256 == 0 && ff % 256 == 0`；动态 LDS 预算 `≤ 48 KiB`。不满足则回退基线，不写死任何模型常量。
- 无效专家槽（`slot < 0 || slot >= n_slots`）整块直接跳过，与原基线行为一致（`out` 由调用方预先清零，不写 `scratch`）。

## 3. 性能与正确性验证（MI50 gfx906）

### 3.1 ABI 微基准（`gpu_moe_grouped` 直接调用，hidden=2048, ff=512, top_k=8，含 `hipMemsetAsync`，交错 300 次 × 3 轮均值）

| 组合 (gu / down) | 基线 (µs) | V2 (µs) | 加速比 | 与基线输出 relL2 |
|---|---|---|---|---|
| Q4_K / Q6_K | 90.01 | 73.42 | **1.226×** | 3.31e-7 |
| Q4_K / Q5_K | 88.65 | 70.01 | **1.266×** | 9.16e-8 |
| Q5_K / Q6_K | 109.35 | 91.54 | **1.195×** | 3.75e-7 |
| Q5_K / Q5_K | 107.92 | 88.36 | **1.221×** | 7.17e-8 |

分相原型：gate_up Q4_K 45.04→34.45 µs（-23.5%）、gate_up Q5_K 65.33→50.87 µs（-22.2%）、down Q5_K 38.69→32.00 µs（-17.3%）、down Q6_K 41.21→41.28 µs（持平，向量加载抵消了拆解开销）。

### 3.2 独立算子正确性（对比基线 `launch_row_pair`）
- 4 种 shape `(H=2048,F=512,nt=1,tk=8)` / `(2048,512,nt=3,tk=6)` / `(1024,768,nt=2,tk=4)` / `(1536,512,nt=1,tk=5)` × 4 种类型组合 × 4 种每 warp 行数变体 = 64 组全部 PASS（容差 `relL2 < 1e-4 && max_abs/max_ref < 1e-4`），含 25% `slot_map=-1` 空洞与随机重复专家 id。

### 3.3 整模型稳态 E2E（`trace_harness` greedy，prompt 5 token，MEAS_TOKENS=340，稳态窗口 `[120,320)`，3 配置 × 3 轮交错，GPU flock 串行）

| 配置 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 平均 TPS | 平均 ms/token |
|---|---|---|---|---|---|
| 主仓库基线 backend（`main@0421819`） | 44.99 | 45.46 | 44.92 | **45.12** | 22.163 |
| V2 默认开启 | 47.56 | 46.16 | 47.96 | **47.23**（+4.7%） | 21.181（-0.98 ms） |
| V2 `SI_MOE_FAST_GEMV=0`（回滚） | 44.90 | 44.98 | 44.89 | **44.92** | 22.260 |

- 正确性：3 组共 9 次运行 `ok=true`，**340 个 greedy 生成 token ID 与基线 100% 完全相同**。
- 回滚开关 `SI_MOE_FAST_GEMV=0` 精确回到基线速度与输出。

### 3.4 单元测试与回归（W1）
- `SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh`：**全部通过（exit 0）**。`test_vram_manager`、`test_vram_residency`、`test_device_backend`、`test_gemm_ops`、`test_moe_grouped`（含 `bench`）全部 OK。
- 新增混合量化用例（模型实际 4 种 `(gu,down)` 组合 `(Q4_K,Q5_K)/(Q4_K,Q6_K)/(Q5_K,Q5_K)/(Q5_K,Q6_K)`，模型维度 `H=2048,F=512` 下 `nt=1,4`，以及 `Q5_K/Q4_K` 非覆盖组合回退）：对比 CPU oracle 全部 OK，`scale_rel` 为 `1.6e-7 ~ 2.7e-7`（远低于 `1e-4` 容差）。
- `SI_MOE_FAST_GEMV=0` 下重跑 `test_moe_grouped`：**OK**，且 `host_syncs` 计数与默认开启完全相同（kernel 不引入任何额外 host 同步）。


## 4. 回滚与后续方向

- 回滚：运行时设 `SI_MOE_FAST_GEMV=0`，或关闭非本系列后端插件；代码层面完全隔离在 `gfx906_moe_grouped_fast.h` 与 `launch_row_pair` 一处 early-return。
- 后续方向（本次未做，供后续单独立项）：
  1. Q6_K down 的权重解包/归约进一步融合，缩小其与 Q5_K 的差距（当前 Q6_K 仅持平）；
  2. 调用方 `hipMemsetAsync(out)` 的消除（由 down kernel 对有效槽原子加/首写覆盖或专门小 kernel 合并）；
  3. `launch_row_pair` 之外的 MoE launch/slot_map 提交开销合并；池共享层数（如 2 层一池）对照实验。
