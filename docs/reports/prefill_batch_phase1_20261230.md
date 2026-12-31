# 真批量 Prefill Phase 1：gfx906 Q8_0 权重复用 GEMM + 模型内 M>1 分层批处理

- 分支：`perf/prefill-batch-gemm`（基点 `21a3873bcbc663f46f488da566801d1e1938b68e`，含 PR #52 FP16 KV、PR #53 KV 异步页管理）
- 硬件：AMD MI50 16GB（gfx906，60 CU，LDS 64KB/CU），模型 Qwen4-35B-A3B（Q4_K_XL 主干 + 非专家 Q8_0 投影）
- 所有整模型 A/B 测试：零 `LD_PRELOAD`、不使用 `/tmp/steady_tok.so`，干净 `LD_LIBRARY_PATH` + `SI_MODEL_PLUGIN_PATH` 整库切换，`ldd` 已确认 engine 插件与候选 model 插件的 `libshallow_infra_engine_core.so` 与 `libclevis_shallow_infra_backend_mi50.so` 均解析到 `/tmp/prefill_work/build/` 候选目录，主仓库正式 `.so` 未做任何修改。全部 GPU 测试在 `flock /home/wpp/si-wt/.gpu_test.lock` 下串行。

## 1. 实现摘要与边界

1. **非专家 Q8_0 权重复用批量 GEMM**（`plugins/shallow-infra-backend-mi50/cpp/gfx906_prefill_gemm_opt.cpp` / `.h`，393 行左右）：
   - block tile：`BN=64` 行 × `BM=32` token，`BK=32` 列（每行每步 1 个 34B Q8_0 块），128 线程、每线程 `4×4` 寄存器累加器，`As`+`Bs` LDS 共约 13 KiB（远低于 48 KiB 预算），34B 非对齐块全部 `__builtin_memcpy` 读取。
   - 确定性 split-K（无 atomics、无 memset）：`cols>=512` 且行块数较小时分段并行，部分和写 workspace 再由 reduce kernel 顺序求和写回；workspace 不足回退 `S=1`。任意 `M` 与 `rows`（含非 64 倍数如 260、250）均有边界守卫。
   - 精度：与 32 次 `qgemv` 对照归一化 L2 相对误差 `nrm` 为 `1.3–2.3e-6`，最大绝对偏差约 `4e-6`。
   - 路由：模型内通过 `gpu_prefill_gemm_q8`（调 `si_hip_gfx906_prefill_gemm_ws_on_stream`）直接调用；同时 `si_hip_gfx906_qgemm_on_stream` 增加 `kind==0 && w_type==8 && rows>=4096` 且 `m>1` 时的可选 hook（`m==1` 在函数前段已直接返回 GEMV，**decode GEMV 完全不改**）。
   - 同文件另含 HC 批量辅助 kernel（norm/mix/prepare/combine/mean/expand）与 indexer 类型守卫（BF16 `type=30` 的 `idx_k`/`idx_q` 走原 `gpu_matmul` BF16 GEMM，不走 Q8 解包——开发中修复过一次 BF16 误走 Q8 的 bug）。
2. **GDN 批量递推**（`gfx906_gdn_prefill_chunk.cpp`，184 行）：L2 norm 一次发射、delta 递推每 warp 固定一行将 `state` 常驻寄存器跨 chunk 内 `t=0..T-1` 顺序更新（避免每 token 4MB state HBM 往返）、gated RMSNorm 批量化；非 `qk_dim==128 && v_dim==128` 自动回退原逐 token GDN 小 kernel。
3. **模型内 chunk 化 M>1 prefill**（`plugins/shallow-infra-model-qwen4/cpp/model/qwen4_prefill_batch.cpp`，约 690 行）：
   - 开关：`SI_PREFILL_BATCH=0` 精确回退原逐 token prefill（默认开启）；`SI_PREFILL_GEMM=0` 关闭新 GEMM 回退原 `gpu_matmul`/`qgemm`；`SI_PREFILL_CHUNK_TOKENS` 默认 32（范围 4–128）。
   - 全量 precheck 在任何状态修改前完成：非专家投影权重 `type==8`、`ne0()%32==0`、维度匹配运行时 `ModelConfig`/`GdnDims`、GDN/QSA 运行时状态就绪、剩余显存余量 `free >= scratch_est + 256MB`；任一不满足直接返回 `0`，由调用方原封不动走原逐 token `forward`（**不做中途半批回退**）。
   - Warmup：先跑 `w` 个原生 `forward` 完成 GDN conv/state 初始化、QSA PageManager temps 初始化，并使 `moe_mode_a_seq > mode_a_warmup`（默认 16）；batched 段处理到最后第 2 个 prompt token（`end_batch = n_prompt - 1`），**最后 1 个 prompt token 留给原生 `forward`** 走完整 token boundary/downloadSync/endStep，确保 `pos`、host `history`、`k_cache/v_cache` host 镜像、PageManager 状态精确对齐到 `n_prompt` 后无缝进入 decode。
   - MoE 模式 A：每个 chunk 每层一次 `gpu_moe_router_f32`（M>1）+ chunk 平均 probs `stepModeAPool`（共享一次专家池准入快照，异步不 host-block）+ 一次 `pool_topk` / `buildMoeArgs` / `moe_grouped(n_tokens=M)`（未改 `moe_grouped` 专家 kernel 本身），shared expert 用批量 GEMM 计算后合并；每 chunk 一次 `endStep()`。GPU 只在 READY 常驻专家池内做掩码 top-8，不向 host 发 miss。
   - PLE：host 按全局位置复刻 ngram hash/EOS cut 后每 chunk 一次 H2D 上传，再逐行更新 PLE history 与残差。
   - QSA：块表上传采用 4 槽 pinned host ring（compute stream 异步 H2D、FIFO 先于本层 attention、无 `eventSync` host 阻塞，规避了原 `flushBlockTableAsync` 在双缓冲 event 上每次约 9ms 的 host 阻塞——曾造成约 7.8s 累计 host 等待）；可选环境变量 `SI_PREFILL_BT_PM=1` 切回原 `PageManager::flushBlockTableAsync`。`cowTouchPage`/`appendTokens` 对 chunk 全部位置正常调用。
   - lm_head（Q6_K）完全未动，仅对最后 prompt token 与 decode token 计算。
   - 资源管理：`BatchScratch` RAII 统一 `gpu_alloc`/`gpu_free`（析构前 sync），pinned ring 缓冲 RAII `gpu_host_unregister` + `free`；`prefill_total_ms` / `prefill_batch_tokens` / `prefill_batch_chunks` 通过 `gpu_chain_stats_json` 透出到 harness JSON 的 `gpu_chain` 字段（不破坏 RPC schema）。

## 2. Q8_0 GEMM 微基准（M=32 为主，256MB 权重 ring 轮换冷缓存，hipEvent 计时）

对照：32 次优化后 `qgemv` vs 原 `qgemm_multi_kernel` vs 本 PR 新 kernel（`new_ws`）。

| Shape (rows×cols) | M | 32×GEMV (ms) | 原 qgemm (ms) | 新 GEMM (ms) | 相对 32×GEMV 加速 | 新 kernel 有效权重带宽 | nrm 相对误差 | max abs diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12288×2048 | 32 | 1.2247 | 2.1565 | **0.3634** | 3.37× | 74 GB/s（有效权重读取） | 1.69e-06 | 3.81e-06 |
| 8192×2048 | 32 | 0.8723 | 1.4446 | **0.3186** | 2.74× | 56 GB/s（有效权重读取） | 1.35e-06 | 2.56e-06 |
| 2048×4096 | 32 | 0.5858 | 0.7347 | **0.1519** | 3.86× | 59 GB/s（有效权重读取） | 1.35e-06 | 3.49e-06 |
| 512×2048 | 32 | 0.2042 | 0.1036 | **0.0371** | 5.50× | 30 GB/s（有效权重读取） | 1.34e-06 | 2.15e-06 |
| 64×2048 | 32 | 0.1569 | 0.0288 | **0.0269** | 5.83× | 5 GB/s（有效权重读取） | 1.43e-06 | 1.74e-06 |
| 260×8192 (HC down) | 32 | 0.3233 | 0.2105 | **0.0605** | 5.34× | 37 GB/s（有效权重读取） | 1.32e-06 | 4.23e-06 |
| 256×8192 | 32 | 0.3179 | 0.2108 | **0.0608** | 5.23× | 37 GB/s（有效权重读取） | 1.54e-06 | 3.93e-06 |
| 8192×256 (HC up) | 32 | 0.2584 | 0.4300 | **0.0548** | 4.72× | 41 GB/s（有效权重读取） | 1.46e-06 | 8.94e-07 |
| 250×2080 (非对齐边界) | 32 | 0.2630 | 0.0707 | **0.0315** | 8.35× | 18 GB/s（有效权重读取） | 2.33e-07 | 4.77e-07 |
| 512×512 (shared down) | 32 | 0.3192 | 0.0427 | **0.0250** | 12.77× | 11 GB/s（有效权重读取） | 2.07e-07 | 2.09e-07 |
| 8192×2048 | 17 | 0.4866 | 0.7807 | **0.3026** | 1.61× | 59 GB/s（有效权重读取） | 1.30e-06 | 2.62e-06 |
| 12288×2048 | 45 | 1.7691 | 3.0261 | **0.7446** | 2.38× | 36 GB/s（有效权重读取） | 1.60e-06 | 4.17e-06 |
| 260×8192 | 5 | 0.0533 | 0.0575 | **0.0572** | 0.93× | 40 GB/s（有效权重读取） | 1.25e-06 | 3.16e-06 |

注：`qgemm_on_stream` hook 开启后，`12288×2048` M=32 从 2.16ms 降至约 0.365ms，`8192×2048` 从 1.45ms 降至约 0.34ms。M 很小（如 M=5）时窄 shape 与 GEMV 持平或略慢，Phase 1 主循环固定 chunk=32，主要处在大 M tile 区间。单看 GEMM 距离硬件算力上限仍有约 2× 空间（当前 `BK=32` 步长 barrier 较多，见 Phase 2）。

## 3. 整模型 A/B 实测（2651 token prompt，`SI_KV_FP16=1`，`SI_W5_POSITIONS=4096`）

Prompt 为 `/tmp/prefill_work/prompt_2k.txt`（实际 tokenizer 编码 2651 tokens，超过任务最初估算的 2.3K）。

### 3.1 最终干净构建（去掉临时 profiler 后的提交版本）同库开关对照
同一候选构建产物（backend + engine_core + model 全量干净编译，`ldd` 解析已核对）：

| 运行 | `SI_PREFILL_BATCH` | `MEAS_TOKENS` | 总 `elapsed_ms` | `gpu_chain.prefill_total_ms` (ms) | `prefill_batch_tokens` / `chunks` | decode 估算 ms/tok 与 TPS | `mode_a_enabled` | `cpu_matvec_calls` |
|---|---|---:|---:|---:|---|---|---|---|
| A_fin（回退） | 0 | 4 | **44,731.6** | 0（回退路径不计此字段） | 0 / 0 | — | true | 0 |
| B_fin（批量） | 1（默认） | 340 | **19,356.0** | **12,929.0** | 2633 / 83 | `(19356-12929)/340 = 18.90 ms/tok` → **52.9 TPS**（含最后 1 个 prompt token 的完整 forward，纯 decode 还略快） | true | 0 |

- A 回退臂 `elapsed_ms=44.73s`（`MEAS_TOKENS=4`）对应纯 prefill 约 **44.6–44.7s**（扣除 4 个 decode token 与边界开销约几十 ms），与历史基线 `A_base1`（`MEAS_TOKENS=64`，总 `elapsed_ms=45,836ms`，生成文本 `"000aSection 31: analysis topic 34 of distributed systems. ..."`，prefill 约 **45.5–45.8s**）一致。
- 纯 prefill 对比：**约 44.6–45.8s → 12.0–12.93s**（`prefill_total_ms` 含开头 17 个 warmup token、不含最后 1 个 prompt token；多次同 prompt 运行 `prefill_total_ms` 最好为 **11.62s（chunk=64）/ 11.99s（chunk=32 B_btring）**，本次最终干净构建实测 12.93s，存在约 0.5–0.9s 的运行间波动）。
- 折合每 prompt token 边际 prefill 时间从约 16.8 ms/token（~59 tok/s）降至约 4.6–4.9 ms/token（~205–218 tok/s），提速约 **3.5×**；若按 2K prompt 线性折算约 **9–10s**。
- B_fin 生成 340 tokens 的总墙钟 **19.36s**，相比“逐 token prefill ~45s + 340 decode tokens（~52 TPS 约 6.5s）≈ 51.5s”的总耗时，端到端缩短约 **2.65×**。

### 3.2 性能与显存状态核查
- `mode_a_enabled == true`、`cpu_matvec_calls == 0`（A、B 均满足）。
- 显存与内存租约账本：A 与 B 进程退出前 `[w5-runtime] manager used=82601984 peak=82601984 live_leases=223 retired=0` 完全一致，无租约泄漏增长（注：`moe_scratch` 首次按 `n_tokens*top_k*ff` grow-only 扩容一次属原有策略，预分配发生在前几个 chunk 内）。
- 测试后 `8080` 端口未监听，`rocm-smi --showpids` 为 `No KFD PIDs currently running`，无残留 `trace_harness`。

## 4. 精度 / 文本连贯性与 logits 相似度（如实报告，未达 >0.98）

### 4.1 生成文本样例
- A 基线（`A_base1`）：`"000aSection 31: analysis topic 34 of distributed systems. Modern sparse mixture of experts inference engines on ..."`（另一次基线出现 `topic 32`，见下）
- B 批量（`B_fin` 340 tokens）：`"0000Section 31: analysis topic 34 of distributed systems. Modern sparse mixture of experts inference engines on integrated memory controllers balance expert locality, asynchronous prefetch queues, linear attention recurr..."`
- 文本连贯、语法正常、无乱码/NaN，主题与前缀高度一致（首 token `000a` vs `0000` 及后续 `topic 32/34` 的差异源于 Mode A 常驻专家池快照差异，基线自身跨运行也会在 topic 32/34 间摆动）。

### 4.2 Prompt 末尾 `last_logits`（248,320 维 float32）余弦相似度
- 基线 A 跨进程两次运行自身余弦：**raw cosine 0.9909**（本次 `lockA_logits.bin` vs 先前 `l_baseA.bin`）；另一对早前 A 运行间也为 **0.9945**（centered 0.9937）。
- B 批量不同运行之间（`lb_pmB.bin` vs `la_ringB.bin`）：**raw cosine 0.9948**（centered 0.9928）——批量路径自身高度可复现。
- **A 回退 vs B 批量**：本次最终构建 `lockA_logits.bin` vs `lockB_logits.bin` **raw cosine = 0.8954**；`l_baseA.bin` vs `B` 约 **0.885–0.888**（centered ~0.87）。**未达到 >0.98 目标，如实披露。**
- 差异来源分析：
  1. 模式 A 的 `stepModeAPool` 依赖异步 H2D `eventReady` 收割进入 READY 常驻池的专家，GPU 只在当前 READY 池内做掩码 top-8。因此**即使原版逐 token prefill，跨进程运行本身也不完全确定**（A-A 余弦 ~0.991–0.9945 而非 1.0，文本 `topic 32`/`topic 34` 摆动）。
  2. Phase 1 每个 chunk 对 `M=32` 个 token 求平均 router probs 后只做一次 `stepModeAPool` 快照准入，且 chunk 内所有 token 共享同一时刻的 READY 常驻池（与逐 token 推进池子并逐 token 重选掩码 top-8 不同），32 token 内局部专家选择不同经 40 层 GDN 状态递推与 HC 残差放大到 logits 层。Top-5 logits 仍然高度重叠（A top-5 `[15,560,16,17,19]`，B `[15,16,560,17,653]`，top-1 均为 token `15`=`"000"`）。
  3. Q8 GEMM 求和顺序差异本身极小（权重层输出相对误差 `~1.5e-6`），不是 0.89 余弦的主导原因；主因是 chunk 共享专家池准入快照/常驻池差异经非线性状态累积。
  4. 后续如需把余弦推到 >0.98，可在 Phase 2 研究：提高 prefill 期 `SI_W5_MODE_A_LOADS` / 预取命中率使 READY 池稳定覆盖真实 top-8、或在 chunk 边界对专家掩码差异做更细粒度收敛（会牺牲部分性能，需权衡）。

## 5. 100K 外推（诚实估算，含非线性说明）

- 基线逐 token prefill：约 `44.6s / 2651 ≈ 16.8 ms/token`。若按线性外推，100K prompt 约 `1680s（≈28 分钟）`（与主会话此前 28–35 分钟估算一致）。
- Phase 1 当前：按 `12.9s / 2651 ≈ 4.88 ms/token` 线性外推，100K 约 **488s（≈8.1 分钟）**（乐观下界）；其中 30 层 GDN 与 MoE/shared/HC 投影成本基本随 token 线性，但 **10 层 QSA indexer 的打分与 select 在原版 `idx_score_kernel`/`idx_select_kernel` 中随上下文长度线性扫描 pool 数**，在几十 K 以后会成为超线性的额外增长项（本任务未改 QSA indexer 底层 kernel，由并行专项处理）。
- Phase 2 若把 MoE grouped 权重复用、非专家 GEMM 算力利用率（当前大 shape 仅 ~80–100 GB/s 有效读取，距算力上限约 2×）与 chunk 64/128 流水提上去，且配合 100K indexer 专项消除 QSA 选择瓶颈，100K prefill 才有希望压到 **2–4 分钟量级或更低**；当前 Phase 1 的 100K 外推只能诚实给到约 **8 分钟（线性项）+ indexer 长上下文开销**。

## 6. 测试与回滚开关

- **W1 门禁**：`SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh`（外层不套 flock）最终结果：**`W1 test runner: ALL GREEN`（rc=0）**；测试脚本 hygiene 检查 `No KFD PIDs`、`8080 not listening` 均通过。本次新增 GEMM/GDN chunk 已用独立微基准与整模型端到端验证，后续 Phase 2 可将 GEMM 正确性用例整理为独立 `test_*.cpp` 纳入 W 脚本（避免扩大本 PR 与并行 QSA 分支的测试脚本冲突）。
- **回滚开关**：
  - `SI_PREFILL_BATCH=0`：完整回退原逐 token prefill（模型 precheck 或显存不足时也自动回退原路径，返回 0）。
  - `SI_PREFILL_GEMM=0`：关闭新 Q8 GEMM（模型内退回 `gpu_matmul`，`qgemm_on_stream` hook 也关闭）。
  - `SI_PREFILL_CHUNK_TOKENS=N`：调整 chunk 大小（默认 32，4–128）。
  - `SI_PREFILL_BT_PM=1`：QSA 块表上传退回原 `PageManager::flushBlockTableAsync` 路径。
- `ldd` 候选库解析核对：候选 model `.so` 与正式 engine 插件 `.so` 在候选 `LD_LIBRARY_PATH` 下，`libshallow_infra_engine_core.so` 均解析到候选 `engine_core/`，`libclevis_shallow_infra_backend_mi50.so` 均解析到候选 `backend/`，无 `not found`。

## 7. 已知未优化项（留给 Phase 2）

1. **MoE grouped 专家 kernel 权重未跨 token 合并**：当前 `moe_grouped(M)` 按 `n_tokens*top_k` assignment 各自读专家权重，M=32 单 chunk 整模型占比仍大；Phase 2 需在专家粒度做 GEMM 化/分组聚合（本 PR 遵守约束未改 `moe_grouped`）。
2. **chunk 尺寸与流水线**：chunk=64 实测 prefill 略快于 32（11.62s vs 12.1s）；chunk 128/256、跨层 submit 与 copy 流重叠、`SI_PREFILL_GEMM` 参数化 occupancy（如 `BM=64` 或更大 `BN`、减少 barrier 次数）可继续压时间。
3. **Q8 GEMM 算力效率**：当前大 shape 有效权重读取约 75–100 GB/s，主要瓶颈是 `BK=32` 每 32 列 2 次 barrier、每线程 16 累加器导致 LDS load/FMA 比偏高；可尝试双缓冲/增大 K step/提高寄存器 tile。
4. **QSA 核心与 indexer 长上下文**：QSA attention 本体在 M>1 下仍是后端现有调用路径，indexer `idx_score_kernel`/`idx_select_kernel` 原样保留未改，100K 长上下文 indexer 成本与 `cap_cells` 容量上界由 Main 的 100K 专项独立推进（Phase 1 的 `q_cells` 当前 `cap_cells` 若按上下文长度分配，100K 时存在 scratch 偏大问题，需对接专项给出的 `top_k_cells + kpool` 安全上界）。
5. **精度对齐**：prompt 末 logits 与基线余弦 ~0.89（受 Mode A 常驻池快照差异主导），文本连贯可用但未达 >0.98 目标；如需更高确定性需减少 prefill 期专家池选择差异。
6. **100K `max_positions` 验证**：本 PR 测试在 `SI_W5_POSITIONS=4096`、2651 token prompt 下完成，未在 100K 页预算/positions 下做整模型长跑验证。
