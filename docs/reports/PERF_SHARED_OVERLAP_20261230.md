# D-041 shared expert 预计算与 planLayer/H2D 重叠报告（2026-12-30）

## 方案
- 默认开启：shared expert 写入独立清零缓冲 `kSlotMoeSharedOvOut`（与 routed 输出解耦），与随后 `run_w4_routed_experts` 的 host `planLayer` / PCIe H2D 在 compute stream 上并发；完成后用 `gpu_residual_add_f32` 合并到 `routed_dev` 并满足 `*out_dev = routed_dev`。
- 开关：`SI_W5_MOE_OVERLAP_SHARED=0` 回退旧路径；core 零改动（仅 model 插件）。

## 实测（wpp MI50 gfx906，flock 串行）
- 交替 16-token harness（内置严格 ids/text 断言）3 轮 × 2 模式 = 6/6 PASS。
- 48-token 同二进制交替 4 轮：
  - legacy 样本：66.07, 65.99, 61.32, 61.28 ms/token（中位 63.65）
  - overlap 样本：60.92, 60.75, 67.91, 62.63 ms/token（中位 61.78）
  - 中位加速比 1.030×，ids/text 逐字一致。
- 评估：收益温和，shared expert 计算窗口不足以覆盖全部 planLayer+H2D 串行耗时；后续主要杠杆仍是跨层提前量预取与层内去同步。
