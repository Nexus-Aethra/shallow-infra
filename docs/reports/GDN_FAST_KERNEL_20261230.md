# GDN delta 与 gated RMSNorm 单 wave 快速内核优化报告

日期：2026-12-30
分支：`perf/fusion-bubble`
范围：仅修改 `plugins/shallow-infra-backend-mi50/cpp/gfx906_gdn_kernels.cpp`（改后约 271 行，<900 行限制），不改任何 C ABI 签名、不碰 model/engine/moe/qgemv 文件。

## 1. 定位与负结果复盘（诚实记录）
- 通过对 QSA / MoE 做细粒度计时与两轮整模型消融（`pollCopies` 替换 `waitCopies`、直接删除 `waitCopies`），证实：**把 CPU 侧的阻塞等待挪走对整模型墙钟无收益（22.6~22.9 ms 噪声内波动），因为 CPU 等的是 GPU 本身未执行完的前置工作**。因此方向 ②（消气泡/融合）必须直接减少 GPU 端 kernel 的计算与访存开销。
- 直接测 `gdn_delta_f32_kernel`（纯 ABI，无 trace）：每次约 **15.4 µs**，30 个 GDN 层每层一次。

## 2. 优化内容（数学等价、带运行时守卫与一键回滚）
新增环境开关 `SI_GDN_FAST`（默认开；`SI_GDN_FAST=0` 时 100% 走原内核）。不满足形状或指针对齐条件时自动回退原内核，不写死模型常量（按运行时 `qk_dim/state_cols/v_dim` 判断）：

1. **`gdn_delta_fast128_kernel`（仅 `qk_dim==128 && state_cols==128 && state_rows==v_dim` 且指针 8B 对齐时启用）**：
   - 每 256 线程 block 含 4 个独立 wave，每 wave（64 lane）处理一行（`lane*2` 处 `float2` 覆盖全部 128 个元素），**wave 之间零依赖、无共享内存、无 `__syncthreads()`**（原版在每行中间插入 block 级 `__syncthreads()`，导致同一 block 内一行必须等其它行）。
   - 原版把 `row*dcy` 写回全局内存后，跨 barrier 又重新从全局读 `row` 加 `d*kh` 再写回（`state` 2 读 2 写、`kh` 2 读）。新版用寄存器保存 `rs = row*dcy` 与 `kv`、`qv`，**`state` 仅 1 读 1 写、`kh/q` 仅 1 读**，蝶形 `__shfl_xor` 归约由全部 lane 直接持有 `dot`。
2. **`gdn_gated_rmsnorm_fast128_kernel`（`v_dim==128`、指针 8B 对齐、`w_row_stride%2==0`）**：原版用 256 线程（`v_dim=128` 时一半线程闲置）+ 跨 warp 共享内存归约（2 次 `__syncthreads`）；新版改为单 wave 64 lane `float2` + `__shfl_xor` 归约，零 block barrier。

## 3. 微基准（10 步连续状态演化精度对拍 + 7 轮×300 次纯 kernel 计时）
- `gdn_delta`：**15.44 / 15.45 µs → 9.94 / 10.00 µs**（快 ~36%，每次省 5.5 µs）。
- `gdn_gated_rmsnorm`：**3.59 µs → 3.03 µs**（省 0.56 µs）。
- 10 步连续状态演化（同一初始状态）新版 vs 基线 `relL2 = 2.5e-7`（浮点归约次序重排的 ULP 级差异）。

## 4. 整模型验收（零 `LD_PRELOAD` 钩子，`LD_LIBRARY_PATH` 整库切换，GPU 独占 flock，3 配置 5 轮交错共 15 次，`MEAS_TOKENS=340, SI_W5_POSITIONS=512`）
- A：主仓库基线；B：候选库 `SI_GDN_FAST=1`；C：同一候选库 `SI_GDN_FAST=0`（回滚对照）。
- 结果（`ms_per_generated_token` 纯墙钟均值，含 5-token prefill）：
  - A：`22.800, 23.067, 22.068, 22.534, 22.687` → 中位数 **22.687 ms**，均值 22.631 ms；
  - B：`21.278, 21.544, 22.164, 22.355, 23.492` → 中位数 **22.164 ms**，均值 **22.167 ms**；
  - C：`22.760, 23.624, 22.873, 22.713, 22.731` → 中位数 **22.760 ms**，均值 22.940 ms。
- **B 相比 A 中位数降低 0.523 ms/token（均值降低 0.464 ms/token，全程均值 TPS +2.1%）**；C（关开关）精确回到基线水平，证明增量来自新内核本身。
- **15 次运行 340 个 greedy token IDs 与基线 100% 一致**。
