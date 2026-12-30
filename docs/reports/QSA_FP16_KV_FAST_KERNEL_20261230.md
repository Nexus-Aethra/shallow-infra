# FP16 KV Cache + Split-K Vectorized QSA Attention Kernel (2026-12-30)

## 1. 动机与定位

面向 **300K 长上下文目标**与显存带宽优化：在 MI50（16 GB HBM）上，10 层 QSA 的 KV 维度为
`n_kv_heads=2, head_dim=256`（`kv_dim=512`）。每历史 token 每层 K+V 在 FP32 下为 `4 KB`（10 层 `40 KB/token`）：

- **300K 上下文全量 KV 显存估算**：FP32 约需 **12 GB** HBM（扣除非专家权重后无法常驻 16 GB 卡）；
  FP16 减半至约 **6 GB**，配合 PageManager 已有的 LRU 换出到主机冷层机制，是 300K 能落地的显存前提。
- 本 PR 默认行为保持 **FP32 KV 完全不变（零回归）**；开启 FP16 KV（`SI_KV_FP16=1` 或配置
  `attention.kv_dtype: 1`）后自动搭配新的高并发快 attention kernel，避免 FP16 因慢 kernel 反而降低收益。

## 2. 为什么旧 kernel 在 256 上下文内 FP16 无加速

实测纯 kernel（`qsa_attn_f32_kernel`）：pos=128 为 31.3 µs、pos=256 为 55.7 µs、pos=500 为 101.6 µs。
原因：
1. 256 以内 KV 池总量约 1–2 MB，已完全驻留片上 L2，本身不走 HBM；
2. 旧 kernel 每 token 串行执行 6 次 `wave_sum` shuffle、`expf` 软件指数与 LDS 累加器读写，
   瓶颈在指令与归约延迟，与 K/V 读 4B 还是 2B 无关；
3. decode（M=1）发射网格仅 `M*n_heads=16` 个 block，60 个 CU 中 44 个闲置。

## 3. 实现

- **启用方式**：
  - `SI_KV_FP16=1`（运行时开关），或将配置 `attention.kv_dtype` 设为 `1`（`PageManager` 原生支持 `kv_elem_bytes=2`）。
  - 默认关闭（`kv_dtype=0`），默认路径调用原 FP32 kernel 与原参数，行为 bitwise 不变。
- **MTP 隔离**：MTP draft 拥有独立的私有 KV `PageManager`，本 PR 将其 `kv_dtype`/`elem` 固定为 FP32（4 字节），
  不随主干 `kv_dtype` 改变而报错或改变几何。
- **多实例安全与零泄漏**：FP16 默认搭配的 Split-K 快 kernel 所需的 partial scratch 由每层模型侧
  `QsaDeviceState::part_scratch` 通过 `ensure_qsa_device_temps` 的 `gpu_alloc` 分配并经参数显式传入，
  **backend 内无任何全局可变 buffer 或互斥锁**，多实例并发 decode 不互相覆盖。生命周期与既有
  `QsaDeviceState` 成员一致：主干由引擎关闭时统一回收；MTP 侧已将 `part_scratch` 加入
  `MtpGpuState::release()` 的显式 `qs[]` 释放列表，MTP 反复 `release()`/`init()` 不会新增租约泄漏。
- **kernel 文件**（原 FP32 kernel 零改动）：
  - `gfx906_qsa_attention_fp16.cpp`：FP16 朴素参考 kernel（`SI_QSA_FAST=0` 时的回退路径）。
  - `gfx906_qsa_attention_fast.cpp`：Split-K 快 kernel（同时提供 f32/fp16 入口；FP32 下可设 `SI_QSA_FAST=1` 测试）。
    - grid = `M * n_heads * S`（S 按可见长度与 head 数动态计算，最多 16；上下文 >=96 时目标 ~64 个 block 填满 CU）；
    - block = 256 线程（4 wave），累加器全部放寄存器（每 lane DPL=1/2/4 个 float），按 DPL 特化的标量/`float2`/`float4`/`uint2` 向量读 K/V（带 `kv_dim`/`page_stride` 4 元素对齐守卫，不满足回退原 kernel）；
    - 非支持 shape（如 `head_dim` 非 64/128/256）或 scratch 不足干净回退原 kernel。
    - 快 kernel 内指数仍用精确 `expf`（未使用 `__expf` 近似），保证数值收敛性。

## 4. 验收数据

### 4.1 纯 kernel 微基准（同池同输入，`float` 累加）

| 上下文 pos | 原 FP32 kernel | 朴素 FP16 kernel | 新快 FP16 kernel | 快 FP16 vs 原 FP32 | relL2(快16 vs 精确32) |
|---|---:|---:|---:|---:|---|
| 128 | 31.24 µs | 31.39 µs | **21.75 µs** | **1.44×** | 1.18e-3 |
| 256 | 55.80 µs | 55.85 µs | **31.79 µs** | **1.76×** | 8.95e-4 |
| 500 | 102.06 µs | 101.95 µs | **51.13 µs** | **2.00×** | 1.37e-3 |
| 2000（全量） | 493.13 µs | 389.77 µs | **169.09 µs** | **2.92×** | 2.05e-3 |

真实整模型 GPU kernel trace（`pos≈150` 窗口）：朴素 FP16 attention kernel 平均 **59.54 µs/层**，新快 FP16
（split 28.09 µs + reduce 13.44 µs）平均 **41.53 µs/层**，纯 GPU kernel 每层省约 **18 µs**。

### 4.2 W1 回归与整模型干净 A/B

- `SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh`：**ALL GREEN（exit 0）**。
- 锁内 A → C → B 交错 5 轮，340-token，`SI_W5_POSITIONS=512`，零 `LD_PRELOAD`、零 `steady_tok.so`：
  - **A**（主仓库正式库，FP32）：均值 **19.799 ms/token（50.54 TPS）**；
  - **C**（候选三库默认配置，FP32）：均值 **20.403 ms/token（49.02 TPS）**，与 A 的 **340 IDs 100% 一致**（默认零回归）；
  - **B**（候选三库，`SI_KV_FP16=1`，FP16 池 + 新快 kernel）：均值 **20.522 ms/token（48.73 TPS）**，逐轮 20.29–21.01；
  - **S**（候选三库，`SI_KV_FP16=1 SI_QSA_FAST=0`，朴素 FP16 kernel 2 轮参考）：均值 **21.136 ms/token（47.34 TPS）**。
- **B 与 S 的全部 340 个 greedy IDs 100% 一致**（新快 kernel 未改变 FP16 自身的输出轨迹）。
- **诚实口径**：在当前 512 上下文下，开启 FP16 KV（B）相比同库 FP32（C）E2E **基本持平**（kernel 省的时间在
  19–20 ms 整模型中约占 0.1 ms 量级，被机器 mclk/CPU 波动覆盖），但**消除了朴素 FP16 kernel 的劣势**（S 21.14 → B 20.52），
  并将 KV 池显存占用减半（测试配置 10 层 KV 池从每层 4 MB 降至 2 MB，共省 20 MB）。相对 FP32 基线，FP16 前 234 个生成 token（0-based 索引 0–233）IDs 与 FP32 完全一致，自第 235 个生成 token（0-based 索引 234）起出现 greedy 分叉（FP16 舍入固有特性，非 bitwise 等价）。

## 5. 通往 300K 上下文的后续衔接项（本 PR 范围之外）

1. **选中页驻留与异步预取链**：当前稀疏 QSA attention kernel 要求选中 token 所在物理页已在 HBM
   （遇到无效 `block_table[lp]` 会报 `ERR_TABLE`）。300K 下 HBM 物理池放不下 18,750 个逻辑页，必须在
   indexer 选出 `sel_pools` 后，检查选中页驻留并异步从主机冷层（RAM）拉回 HBM 再执行 attention。
2. **超长上下文下 indexer 打分/select 吞吐**：300K 对应 `kpool=4` 约 75,000 个池化块，当前
   `idx_select_kernel` 单 block 处理一个 query 的 select/compaction 需实测在该规模下的耗时并评估多 block 并行。
3. **max_positions / 上下文配置与 prefill**：`max_seq`/`SI_W5_POSITIONS` 需扩至 300K 并验证 RoPE 与内存预算。


## 4.3 审核整改与补充验证（PR #52 复审增量）

针对初审 B1/B2/B3 完成修复并实测：
- **B1**：`qsa_attn_split_kernel` 在预载共享内存 `sq` 后、任何读取与提前 return 前补充了 `__syncthreads()` 屏障，
  消除 wave 间非确定性读写竞争。修复后同候选库 3×3 整模型重复测试 B 组 3 轮 340 greedy IDs 完全自一致。
- **B2**：向量读改为按模板参数 `DPL` 精确特化（`DPL=1` 标量读取、`DPL=2` 读 `float2` / 4B 双 half、`DPL=4` 读
  `float4` / 8B `uint2`），严格只写 `v[0..DPL-1]`；增加 `kv_dim % 4 == 0 && page_stride % 4 == 0` 对齐守卫
  （上层 `gpu_qsa_attention` 与 kernel 入口双层守卫），不满足对齐时上层干净回退到原 FP16/FP32 kernel。
  - GPU 实机对拍：`head_dim ∈ {64, 128}`（另含 `256`）× 多种 `n_heads/n_kv_heads` × `pos ∈ {5,40,128,333}` ×
    `{dense, sparse}` 共 **40 组用例全部通过**：对精确 double 参考最大 `relL2 = 3.2e-4`，新快 FP16 与朴素 FP16
    相对差最大 **`2.96e-7`**，64 个输出尾部哨兵全部完好（零越界）；
  - 非对齐守卫测试：奇数 `page_stride=1025` 传入 fast ABI 精确返回 `SI_QSA_ATTN_ERR_DIM (-1002)`。
- **B3**：MTP `MtpGpuState::release()` 的显式释放列表 `qs[]` 已补入 `qd.part_scratch`；报告生命周期描述已修正为
  与代码一致的“主干由引擎生命周期统一管理，MTP 在 `release()` 中显式释放”。
- 整改后复测：W1 全量回归 **ALL GREEN**；锁内 3×3 交错 C（默认 FP32）均值 **20.71 ms**、B（FP16 + 快 kernel）
  均值 **20.56 ms**，C 与主干 FP32 IDs 100% 一致。
