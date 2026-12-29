# D-041 shared expert 预计算与 planLayer/H2D 重叠报告（2026-12-30）

## 方案
- 旧路径：`moe_route_w3`（含层内 `downloadSync` 排空）→ `run_w4_routed_experts`（`planLayer` + H2D + grouped MoE）→ shared expert 累加。
- 新路径（默认开）：`moe_route_w3` → 清零 `sh_tmp` 并在 compute stream 先发射 shared expert（写 `sh_tmp`）→ `run_w4_routed_experts` 在 host 做 `planLayer`/H2D 提交（此时 shared expert 正在 GPU 执行）→ `gpu_residual_add_f32` 合并回 `routed_dev` → 严格设置 `*out_dev = routed_dev`（`keep_device` 契约）。
- 开关：`SI_W5_MOE_OVERLAP_SHARED=0` 走旧路径。

## 验证（wpp MI50 gfx906，flock 串行）
- 交替 16-token harness（`plugin_path_harness_main16`，内置严格固定 ids/text 断言）3 轮 × 2 模式 = 6/6 PASS。
- 48-token 同二进制交替 4 轮（`MEAS_TOKENS=48`）：
  - legacy 样本：66.07, 65.99, 61.32, 61.28 ms/token（中位 63.65）
  - overlap 样本：60.92, 60.75, 67.91, 62.63 ms/token（中位 61.78）
  - 中位加速比 1.030×；ids/text 逐字一致。
- 定位：收益温和（受 host 线程本身在 planLayer 的串行工作限制，shared expert 计算窗口不足以覆盖全部 planLayer+H2D 时间），后续主要收益仍依赖跨层/跨 token 提前量预取与层内去同步。
