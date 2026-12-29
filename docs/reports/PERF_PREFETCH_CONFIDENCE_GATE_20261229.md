# 2026-12-29：Prefetch 置信度门限默认值（5/n_experts）

## 问题

PR #27 + #28 合并后（main `f65156f`），端到端 16-token harness 约
200.6 ms/token。`SI_LOAD_TRACE=1` 细分计时（800 次 MoE 调用 / 20 tokens）：
`issueExpertLoad` 内 3 次 pageable `hipMemcpyAsync` 合计 **2047.6 ms**
（3505 个专家 = 10515 次拷贝，约 584 µs/专家），而 `broker_.tag` 18.2 ms、
`broker_.beginLoad` 20.4 ms、tail 12.6 ms，GPU kernel launch 仅约 21 ms。
也就是说专家 H2D 拷贝已是主机侧关键路径。

进一步分析 20 tokens 的搬运构成：
- 需求加载 `demand_loads=1489`（3.1 GB），命中率 76.7%；
- 预取加载 `prefetch_loads=2016`（约 4.2 GB），后续仅 `prefetch_hits=472`
  被消费（命中率 23.4%），**1544 次为无效的 speculative 搬运（约 3.2 GB）**；
- 槽位替换 `evictions=11`，不是全量替换；3045 个槽位中约 90/层被填充。

即低置信度尾部候选的预取在当前同步 pageable H2D 路径上是净负收益：每次
预取拷贝同样阻塞前向主线程（约 584 µs/专家），且占用 copy stream 带宽。

## 改动

`engine/engine_runtime.cpp`：`EngineRuntime::createW4Infra()` 构造
`PredictorConfig` 时，若 `min_confidence` 仍为 0（未显式配置），设为模型
自适应默认值 **`5.0 / spec_.moe.n_experts`**（Qwen4 n_experts=256 时约
0.01953，即只对未来概率显著高于均匀分布 1/n 的候选做预取）。
`PredictorBridge` 构造中的 `SI_W5_PREDICT_MIN_PROB` 环境变量仍可覆盖
（包括显式设为 0 关闭门限）。

选择依据（同一 harness，16 tokens，wpp MI50，flock 串行）：

| SI_W5_PREDICT_MIN_PROB | ms/token | prefetch_loads | demand_loads | H2D bytes (expert) |
|---|---|---|---|---|
| 0（旧默认） | 200.571 | 2016 | 1489 | 7.31 GB |
| 0.005 | 201.657 | 2016 | 1489 | 7.31 GB |
| 0.01 | 142.301 | 85 | 1935 | 4.22 GB |
| 0.02 | 135.970 | 0 | 1961 | 4.22 GB |
| **5/256≈0.01953（新默认）** | **137.055 / 132.800** | **0** | **1961** | **4.10 GB** |

0.02 与 5/n 结果一致；0.005 与旧默认完全相同（说明旧默认把所有 top-16
候选都当高置信度预取）。

## 验证（wpp，flock 串行）

- `engine/tests/run_w4_tests.sh`：`W4_TESTS: ALL PASSED`（含
  `test_w7_expert_sync` OK 802 checks）；`test_predictor_bridge` 等单元
  测试构造 `PredictorBridge` 时直接指定 `cfg.min_confidence`，不受默认值
  影响；`min_confidence=0.5` 过滤用例仍通过。
- 干净插件栈重建 RC=0（memory shared/static、hip-gfx906、backend/model/
  engine 插件）。
- 端到端 A/B（同 harness、16 tokens）：
  - main `f65156f`：200.571 ms/token；ids/text 与基准逐字一致。
  - 本改动（默认无环境变量）：137.055 / 132.800 ms/token（中位 134.9，
    **-32.7%，1.49×**）；ids/text 逐字一致
    `" Paris. The capital of France is not London. Therefore, the capital of France"`；
    `demand_hits=4439`、`demand_loads=1961`、`prefetch_hits=0`、
    `prefetch_loads=0`、`evictions=0`、`prefetch_throttled=0`、
    `h2d_bytes_decode=4,098,555,904`（vs 7,308,361,728，-44%）；
    `host_syncs=7205`（demand 1961×3=5883 eventSync + 502 + 800 + 20）。
- `engine/tests/check_w5_stats.py`：`W5_STATS_OK`（prefetch_loads=0 时
  `prefetch_hits_strict<=loads`、funlen 闭合）；`W7_SYNC_OK`。
- 说明：`prefetch_loads=0` 是 16-token 窗口内该门限下预测候选均已被常驻
  覆盖或被门限过滤；外置概率预测器在更长生成/更锐利分布下仍会发布高于
  门限的候选并触发真实预取。

## 结论与后续

- 该改动只修改预测预取的准入默认值，不动专家语义（GPU 仍只用常驻槽位
  top-8，无缺失/补救路径），无新 API，可回退。
- 当前瓶颈结论不变：剩余 ~133 ms/token 中仍以同步 pageable H2D（需求
  加载 1961 次 ≈ 1.2 s/20tok）与每层 router `downloadSync`（800 次
  host sync / ~26 ms per token）为主；下一步 PR-A 做非阻塞
  `LayerPlan/PlanTicket` + pinned/异步搬运线程，本门限在异步路径落地后
  可重新评估（可经 `SI_W5_PREDICT_MIN_PROB` 调整）。