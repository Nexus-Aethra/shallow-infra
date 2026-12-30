# Q6_K down GEMV Pair-Factorized（成对因式分解）算子专项报告

日期：2026-12-30
范围：`plugins/shallow-infra-backend-mi50` 的 `gpu_moe_grouped` 中 `KindDown == 3`（Q6_K）down 分支；不改路由、不改专家池/置换策略、不做精度近似（纯代数恒等变换 + 等价重排）。
分支：`perf/q6k-down-gemv`，基于 `main@8b4f7ee`（PR #40 MoE GEMV V2 合并态）。

## 1. 背景与问题定位

PR #40（MoE 专家 GEMV V2）合并后，主仓库基线稳态约 **46.55 TPS**。其中：

- gate/up（Q4_K/Q5_K）与 down 的 Q5_K 分支采用了因式分解 $\sum(d\cdot sc\cdot q - d_{\min}\cdot m)x = d\cdot sc\sum qx - d_{\min}\cdot m\sum x$ + LDS 预计算 `sh_xsum`，提速明显（1.19–1.27×）。
- **Q6_K down 分支**（`ffn_down_exps` 混排中的 Q6_K 部分）在 PR #40 中仅将 `ql/qh` 改成 4 次 `uint4` 向量读（后续改为 `__builtin_memcpy` 消除 210B 块大小的对齐 UB），仍保留逐元素 `-32` 偏置与逐元素运行时移位解包：
  - 没有用 LDS `sh_xsum` 因式分解（每 16 个元素就要乘一次 `d*sc` 并在内层逐元素处理 `-32`）；
  - `BlockQ6K` 为 `ql[128] + qh[64] + scales[16] + d`（共 210B，`d` 在偏移 208），4 个 lane 负责一行、每 lane 串行处理 8 个 superblock，单线程依赖链长、内层指令数高（每元素约 15 条指令），成为 down kernel 中唯一未吃到 V2 因式分解红利的部分。

## 2. Pair-Factorized 设计

### 2.1 Q6_K 去偏置因式分解

对每个 16 元素 scale 组，利用 $q6 \in [0,63]$ 为无符号整数，恒等式：

$$\sum_{i=0}^{15} d\cdot sc\,(q6_i - 32)\,x_i = \bigl(d\cdot sc\bigr)\sum_{i=0}^{15} q6_i x_i - \Bigl(32\,d\cdot sc\Bigr)\sum_{i=0}^{15} x_i$$

`sh_xsum` 在 LDS 初始化阶段一次算好所有 16 元素组之和，内层只对无符号 `q6`（0..63，无需减 32）做纯 FMA 累加，每个 16 元素组只做一次 `d*sc` 乘法和一次 `d*sc*32` 减法校正（用独立 `acc_main` / `acc_min` 双累加器）。

### 2.2 ql 字节双用配对（1 个 16B `ql` 读服务两组 16 元素）

`BlockQ6K` 每个 16 元素组的 scale 下标为 `sc_idx = half*8 + c`（`half ∈ {0,1}`，`c ∈ {0,1,2,3}`，`c` 即半块内 16 元素组序号）。把 lane 与 8 个 `(half, c)` 组一一对应（固定 **8 lanes/行**，`lir = lane & 7`，`row` 由 `lane >> 3` 得到，每 warp 8 行、每 256 线程 block 32 行）：

- `ql_off = half*64 + c*16`：读取 1 个 16B `uint4`（`__builtin_memcpy` 读，UB-free，ISA 实测为单条 `global_load_dwordx4`）。
- `qh_off = half*32 + (c&1)*16`：读取对应 1 个 16B `uint4`。
- **A 组**（`x` 偏移 `xbase = b*256 + half*128 + c*16`，scale `scA = half*8 + c`）：取 `ql` **低 4 bit**，`qh` 右移 `shA = (c>>1)*2` 取 2 bit 拼成高 2 位。
- **B 组**（`x` 偏移 `xbase + 64`，scale `scB = scA + 4`）：恰好对应 `quarter_B = quarter_A + 2`，因此 `ql` 字节索引与 A **完全相同**（同余奇偶的 `quarter&1`、相同 `m`），只需取 `ql` **高 4 bit**，`qh` 移位 `shB = shA + 4` 即可得到 B 组的高 2 位！

即：**同一份 `ql` 16B 与 `qh` 16B 寄存器加载同时产出相邻两组 32 个权重**（A 用低 nibble、B 用高 nibble），访存次数减半且每组 16 个元素共享一个 scale。

### 2.3 SWAR 字节打包解包 + 无展开依赖链

对 4 字节 `uint32_t l, h`：

```text
qa = (l & 0x0F0F0F0Fu) | (((h >> shA) & 0x03030303u) << 4)   // 4 个字节各自直接是无符号 q6（0..63）
qb = ((l >> 4) & 0x0F0F0F0Fu) | (((h >> shB) & 0x03030303u) << 4)
```

随后把 4 个字节直接转 float 与 LDS 中对应的 `float4` 做纯 FMA 累加。每个 32 权重 pair 只需 2 次 16B 向量加载 + 少量位运算 + 32 次无偏移 FMA，内层每元素指令数从 ~15 压到 ~4–5。

### 2.4 LDS 与同步

- LDS 布局：`sh_x`（`ff` 个 float）紧接 `sh_xsum`（`ff/16` 个 float），共 `(ff + ff/16)*4` 字节，在 launch 前校验 `≤ 48 KiB`（`ff=512` 时仅 8.5 KiB）。
- `sh_xsum` 采用 4 路部分和并行求和减少加法依赖链；全程仅 2 次块内 `__syncthreads()`（均在 block-uniform 路径上，无发散；无效专家槽 block 统一提前返回）。
- 试过对 `b` 循环 `#pragma unroll 2` 展开，实测反而变慢（DW4 下 24.8→30.1 µs），不采用；也对比过 `DW=4` 与 `DW=16`，8 lanes/行（`DW=8`）在目标 shape 下最优。

### 2.5 回退开关与约束

- `SI_MOE_Q6K_PAIR`（默认开，`=0` 关闭）：关闭后 `KindDown == 3` 回到 PR #40 的 `moe_down_v2_kernel<3,4>`（LDS 也相应回到 `ff*4` 并跳过 `sh_xsum`）。
- `SI_MOE_FAST_GEMV=0` 仍可整体关闭全部 V2 快速 kernel。
- 分派不依赖任何模型常量：只要求 `KindDown == 3`、外层统一的 `hidden/ff` 为 256 倍数、LDS ≤ 48 KiB。`nb` 任意正整数（含奇数 `nb=3`）均按 `for (b = 0; b < nb; ++b)` 步长 1 处理。

## 3. 验证结果

### 3.1 原型与映射正确性

- Python 逐元素模拟新 `(half, c, byte_idx)` → 基线 `(half, quarter, m)` 映射：**256/256 个元素覆盖唯一，映射错误 0**。
- 独立 CPU Q6_K 反量化参考对比（32 专家槽轮换、L2 冷数据微基准）：V1 与 V3-DW8 的 `relL2` 均在 `1.2e-7 ~ 2.5e-7`（纯浮点累加顺序差）。

### 3.2 正式集成 ABI 微基准（`gpu_moe_grouped`，与主仓库 `main@8b4f7ee` 对比）

H=2048、F=512（`nb=2`）、top-8、3 轮中位：

| 组合 (gu / down) | 基线 `main@8b4f7ee` | 本轮候选（Q6K pair 开） | 加速比 | `relL2` |
|---|---:|---:|---:|---:|
| Q4_K (12) / Q6_K (14) | 73.83 µs | **60.35 µs** | **1.223×**（较 PR #40 再快 22.3%） | 2.52e-7 |
| Q4_K (12) / Q5_K (13) | 71.81 µs | 70.89 µs（未改动分支） | 1.013× | 0 |
| Q5_K (13) / Q6_K (14) | 91.55 µs | **78.38 µs** | **1.168×**（较 PR #40 再快 16.8%） | 2.50e-7 |
| Q5_K (13) / Q5_K (13) | 89.39 µs | 88.97 µs（未改动分支） | 1.005× | 0 |

叠加 PR #40 前的原始基线（Q4_K/Q6_K 90.0 µs），该组合累计 90.0 → 60.35 µs（**1.49×**）。

`SI_MOE_Q6K_PAIR=0` 回滚组与主仓库基线同速（4 组 speedup 均在 1.001–1.009× 噪声内），证明回退干净且本轮收益完全来自 Q6_K pair 路径。

### 3.3 整模型 3×3 交错稳态 E2E

环境：模式 A 默认配置，`MEAS_TOKENS=340`、`LD_PRELOAD=/tmp/steady_tok.so`，稳态窗口 `[120, 320)`；基线指向主仓库 `main@8b4f7ee` 正式重编产物，候选与 `k0` 指向同一 worktree 二进制（`k0` 仅多设 `SI_MOE_Q6K_PAIR=0`）。显式 `SI_W5_CONFIG_DIR=/home/wpp/shallow-infra/configs` 固定配置目录。

| 组别 | 3 轮稳态 TPS | 均值 TPS | 均值时延 | 340 token greedy IDs |
|---|---|---:|---:|---|
| `base`（主仓库 PR #40） | 46.18 / 47.01 / 46.46 | **46.55** | 21.482 ms | 与基线 100% 一致 |
| `cand`（Q6K pair 开） | 48.42 / 47.53 / 48.26 | **48.07** | 20.803 ms | 与基线 100% 一致 |
| `k0`（同二进制 `SI_MOE_Q6K_PAIR=0`） | 47.59 / 46.07 / 46.67 | **46.78** | 21.383 ms | 与基线 100% 一致 |

- 相对基线净提升 **+1.52 TPS（+3.27%）**，单 token 稳态耗时下降 0.68 ms（-3.2%）；与同二进制紧邻对照 `k0`（46.78 TPS）相比提升 +1.29 TPS，进一步排除跨轮环境波动干扰。
- 全部 9 次运行 `ok=true`，输出 340 个 greedy token ID 在 9 次运行间**完全一致**。
- 累计对比方向 1 起点（PR #40 前约 45.1 TPS）：45.1 → 48.07 TPS，两轮纯算子优化合计提升约 +6.6%。

### 3.4 回归测试与代码规模

- 新增单测：`test_moe_grouped.cpp` 增加 `H=1024, F=768`（奇数 `nb=3`）、gu=Q4_K、down=Q6_K 混合量化用例，打印 `[MOE] Q6K ODD NB ...` 并校验输出。
- W1 全量测试（`SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh`）：**ALL GREEN**；新增奇数 `nb=3` Q6_K 用例实测 `max_abs=4.59e-6, scale_rel=6.39e-7`，混合类型与回退单测全过；测试后 hygiene 干净（No KFD PIDs、8080 未监听、无残留 engine 进程）。
- 文件行数：`gfx906_moe_grouped_fast.h` 541 行，`engine/tests/test_moe_grouped.cpp` <600 行，均远低于 900 行硬上限。
