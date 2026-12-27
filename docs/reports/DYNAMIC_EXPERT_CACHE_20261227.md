# 预测驱动的动态专家槽位缓存（A3）— 设计区分与实测（2026-12-27）

## 0. 最重要的口径：预测策略 ≠ 缓存/槽位管理

用户在本轮明确纠正：动态专家缓存**不是**一个独立通用 LRU 缓存。它在架构上分为两层，职责严格分离：

1. **预测策略（“下一轮要用哪些专家”）——只产生候选集合，不持有槽位、不决定淘汰。**
   - 主策略：**CPU 异步预测 sidecar，one-token-ahead**。预测模型在 CPU 侧提前给出下一轮每层专家集合，经 `Qwen4Engine::set_expert_prediction()`（或 RPC/文件注入钩子）送入引擎，驱动 admission/prefetch/pin。
   - 内置 `RecencyPredictor`（MRU + 当前集合持久化扩展，候选数 `SI_EXPERT_PREFETCH_K`，默认 16）只是**无 sidecar/无外部预测时的兜底预测器**，不是主策略。
   - `SI_EXPERT_PREDICTOR=none` 可关闭预测，退化为纯 demand。
2. **缓存/槽位管理（“固定 GPU 槽预算怎么驻留、搬运、pin、置换”）——唯一的准入/淘汰/状态机权威。**
   - `engine/expert_slot_manager.hpp`（由旧 `plugins/shallow-infra-qwen4-core/src/param.rs` 的 `ExpertSlotManager` 忠实移植为 C++17）。
   - 固定 GPU 槽预算（默认 `SI_GPU_EXPERT_CACHE_MB=8192` MiB，按真实专家字节推导每层槽数，clamp 8..138；8192 MiB 实测 112 槽/层 ×40 层 = 4480 槽）。
   - 槽状态机 `Free / Loading / Ready / InUse`；`current`（本轮 top8）∪ `next`（预测的下一轮集合）保护；最小置换（优先淘汰既非 current 也非 next、且 `Ready && !InUse` 的槽）；在途 copy-stream/event 完成后才转 `Ready`；L40 MTP 层静态驻留（当前 MTP 未启用，见 MTP 报告）。
   - **LRU 仅作为“预测 miss / 无预测候选”时同优先级的 eviction tie-break（兜底淘汰基线），不是主策略，也没有独立的通用 LRU 缓存组件。** 旧的独立 `engine/lru_cache.hpp` 已删除，避免口径混淆。

一句话：**预测器回答“该提前搬谁”，槽位状态机回答“槽位够不够、保护谁、淘汰谁、何时可安全覆盖”；LRU 只在预测失效时帮忙选一个最久未用的牺牲品。**

## 1. 数据流与异步搬运

- 每个 token：`forward()` 开头 `begin_token_experts()` → 40 层循环内 `moe_forward` 得到 router top8（current）→ `ExpertSlotManager::plan_layer(layer, current, predicted_override)` → `execute_expert_ops` 发起 H2D 拷贝（`gpu_hip.cpp` 独立 copy stream + event）→ 专家 GEMV 优先走 slot 设备指针（gate/up/down），失败回退 CPU `matvec_raw` → `wait_demand_events` 仅在 demand 命中仍在途的槽时等待 → 层结束 `end_token_experts()` 做 step 收尾与统计。
- 逐层 one-token-ahead 预测覆盖：`plan_layer` 的 `predicted_override` 参数支持 sidecar 逐层给集合；`nullptr` 时回退 `begin_token` 注入的全局 map。
- 异步开关：`SI_GPU_ASYNC_PREFETCH=0` 退化为同步拷贝（正确性对照）。
- 外部 sidecar 注入钩子（本轮无真实预测模型服务，用文件模拟）：`SI_EXPERT_PREDICT_FILE=/path/to/pred.txt`，每行 `<layer>:e1,e2,...`，`#` 注释，40 层；每个 token 重新应用，模拟 one-token-ahead sidecar。RPC 侧 `set_expert_prediction` 已在引擎公开 API 暴露，供后续 Clevis/sidecar 进程调用。
- 旧 `SI_GPU_EXPERT_LAYERS=N|all`（静态前 N 层）已废弃：设置时仅打印 deprecation 并忽略，统一走动态槽位预算。

## 2. 统计口径（`expert_stats_json`）

- 顶层：`enabled/predictor(external_file|external|recency|none)/async_prefetch/slots_per_layer/total_slots/free/loading/ready/in_use/resident_experts/inflight_uploads/inflight_bytes/completed_uploads/gpu_bytes_used/gpu_calls_total/cpu_calls_total/prefetch_k/steps`。
- `cumulative`（跨 step 累计）：`overlap, demand_hits, demand_loads, demand_hit_rate, prefetch_hits, prefetch_loads, prefetch_hit_rate, prefetch_dropped, evictions, evicted_next_predicted, inflight_demand_waits`。
- `last_step`：最近一个 token 的同组计数与 `working_set_guard`（槽过小、预测预取被 current∪next 保护策略丢弃时为 true）。

## 3. 实测（MI50 / gfx906，ROCm 6.3.3，UD-Q4_K_XL，prompt `The capital of France is`，temp 0，threads 10）

### 3.1 外部 sidecar 预测文件驱动异步预取（关键链路证据）

命令：

```bash
SI_EXPERT_PREDICT_FILE=/tmp/pred16.txt \
./build/shallow-infra-engine --model-dir <M> \
  --prompt "The capital of France is" --max-tokens 16 --threads 10 --gpu \
  --stats-out /tmp/extpred_stats.json --verbose
```

`/tmp/pred16.txt`：40 行，每层预测专家 `0..15`（模拟 sidecar 给出的 next 集合）。

结果：

- `predictor="external_file"`，启动日志 `loaded static expert prediction file: 40 layers`。
- `prefetch_loads=613`（由外部预测集合真实发起的异步预取上传），`prefetch_hits=12187`，`prefetch_hit_rate=0.9521`，`prefetch_dropped=0`；`completed_uploads=613`（copy-stream→event→poll→`complete_upload` 全链路完成，`inflight_uploads=0`）。
- demand：`demand_loads=1875`，`demand_hits=4525`，`demand_hit_rate=0.707`；`evictions=0`（8192 MiB 大池未装满）。
- 显存：`gpu_bytes_used=7,473,889,280 B`（含非专家权重约 2,172 MiB；专家约 2.0 MiB/个）。
- 正确性：16 token ids 与 CPU 基线**完全一致**（见下）；进程退出后无 KFD 进程。

### 3.2 默认预算 + 内置 recency 兜底（32 token）

- 默认 `slots_per_layer=112`、`total_slots=4480`、`async_prefetch=true`；32 token 后 `resident_experts=2829`、`gpu_bytes_used=8,196,169,728 B`（约 7.63 GiB 专家+权重口径），`evictions=0`（池未满）。
- `cumulative.demand_hit_rate=0.7544`（demand_loads=2829 / demand_hits=8691）；`prefetch_hit_rate=1.0`，但 **`prefetch_loads=0`**：大槽位下内置 recency 候选集（当前集合持久化 + MRU 扩展，k=16）恰好等于已驻留工作集，预取全部命中，因此默认配置下没有新的预取拷贝。**这不是“预取加速”的证据**；真实异步搬运路径由 §3.1（外部预测）与 §3.3（小槽位）证明。
- 32 token ids 与 CPU 基线逐 token 一致；`total=8496.5 ms`（36 次 forward = 4 prompt + 32 生成，含首批 H2D 上传）；稳态 last-8 `forward_ms` 约 **169–208 ms/token**（均值约 187），同机 CPU32 last-8 约 **548–617 ms/token**（均值约 581），短 prompt 下约 **3.1×**。**该对比含 H2D 上传、短上下文、非通用吞吐基准，不能外推为长上下文/批处理性能。**

### 3.3 小槽位 + 外部预测（24 槽/层，32 token，强制置换与保护）

- `SI_GPU_EXPERT_SLOTS_PER_LAYER=24`（960 槽）+ 外部预测文件：`resident_experts=960`、`completed_uploads=613`、`evictions=140`、`last_step.working_set_guard=true`、`prefetch_dropped` 出现（槽太小，预测预取被 current∪next 保护策略丢弃），`gpu_bytes_used=4,283,424,768 B`；32 token ids 仍与 CPU 完全一致（置换/淘汰不影响数值正确性，因为被淘汰的都是当前/下一轮未用专家，需要时按需重新上传）。
- 同步对照 `SI_GPU_ASYNC_PREFETCH=0` 下输出与 CPU 前 16 token 逐字一致（同一批上传走同步等待）。

### 3.4 正确性基线（CPU greedy32，temp 0，threads 10，prompt `The capital of France is`）

```
11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338
369 524 6924 13 271 1919 369 264 2610 19214 37557 13 1049 10695 279 1304
```

文本：` Paris. The capital of France is not London. Therefore, the capital of France is not London.\n\nThis is a valid logical deduction. It follows the form`。

GPU 默认/小槽/外部预测/同步各模式均与该序列逐 token 相同（16/24/32 token 长度按运行截取）。

## 4. 单元测试

`engine/tests/test_expert_slot_manager.cpp`（ASan/UBSan 与普通构建均 `ALL SLOT TESTS PASSED`，11 个场景）：状态机流转、current∪next 保护、最小置换、LRU 仅兜底、在途事件完成、`predicted_override` 逐层覆盖、L40 静态层、统计累计等。

## 5. 限制与未验证项

- 本轮**没有接入真实训练好的 CPU 预测 sidecar 模型**（21.04M 参数的 v2 checkpoint）；`SI_EXPERT_PREDICT_FILE` 与 `set_expert_prediction` 是注入/模拟钩子，验证的是“预测集合如何驱动槽位与搬运”，不是预测模型本身的召回率/延迟。离线召回/权重损失代理见 `docs/STATE.md` §4.3，仍非真实生成质量。
- 默认 8192 MiB 预算在短上下文下池未满、`evictions=0`，**未在默认预算下观测到置换**；置换路径由 24 槽小预算强制触发并验证正确性。
- 预取收益（隐藏 H2D 延迟、`inflight_demand_waits` 下降）**未做严格 A/B 计时**：当前短上下文 + 同步 GEMV 主路径下，预取更多是“提前搬运”，没有稳定的端到端加速比结论；`inflight_demand_waits=0` 表示这些运行里 demand 基本未被在途拷贝阻塞，但不能外推到大上下文/高 miss。
- 专家槽是 GPU 缓存，淘汰后按需重传，不改变数值；但**模糊替补/丢弃专家**（rawsub/skip-renorm）不在本缓存层范围内，其质量实验见 `docs/reports/MOE_EXPERT_FALLBACK_REPORT.md`，且默认关闭。
- 多序列/多会话共享同一专家池、前缀树、跨进程（Clevis worker）槽位共享与 vkernel 兼容性未实现。
- 清理：每次 GPU 进程/host 退出后 `rocm-smi --showpids` 无 KFD 进程，VRAM 回到空闲基线 **97,353,728 B**（同机同时刻实测；驱动侧读数有波动）。
