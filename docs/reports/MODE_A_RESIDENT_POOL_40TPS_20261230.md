# 模式 A（常驻专家池掩码路由）新推理架构实现与 40+ TPS 实测报告

日期：2026-12-30  
分支：`perf/mode-a-device-pool`（基于 main `1ba700d`）  
硬件：AMD MI50 16GB（gfx906，HBM mclk auto 350/800/1000 MHz，sclk 最高 1700 MHz），64GB RAM，ROCm 6.3.3  
模型：Qwen4-35B-A3B UD-Q4_K_XL（40 层 MoE，256 专家 top-8，hidden=2048，30 GDN + 10 QSA，HC 超连接）

## 1. 结论摘要

- **模式 A 已实现并默认开启**（`SI_W5_MODE_A` 默认开，`SI_W5_MODE_A=0` 回退精确全专家路由）：只在当前 HBM `READY` 常驻槽位内由 GPU 设备侧掩码 top-8 完成 MoE 路由，**计算流从不为专家 H2D 发起等待**，后台异步预取池按 router 概率 EMA 在空闲槽/低分槽间滚动置换。
- **纯默认参数（无任何 `SI_W5_MODE_A*` env 调参）稳态 TPS**：

| 轮次（全新进程） | 稳态区间 | 平均 ms/token | 中位 ms/token | p90 ms/token | **稳态 TPS** | mean READY | evictions | d2h_skips |
|---|---|---|---|---|---|---|---|---|
| 1 | token [120,300) | 22.174 | 22.157 | 22.504 | **45.10** | 99.0 | 179 | 0 |
| 2 | token [120,300) | 22.220 | 22.191 | 22.606 | **45.00** | 99.0 | 179 | 0 |
| 3 | token [120,300) | 22.047 | 22.037 | 22.365 | **45.36** | 99.0 | 179 | 0 |
| 4（7/7 单测修复后） | token [120,300) | 22.153 | 22.161 | 22.586 | **45.14** | 99.0 | 179 | 0 |
| 5（同上） | token [120,300) | 22.239 | 22.191 | 22.665 | **44.97** | 99.0 | 179 | 0 |
| 6（同上） | token [120,300) | 22.150 | 22.123 | 22.534 | **45.15** | 99.0 | 179 | 0 |

  6 轮独立全新进程输出文本尾部逐字一致（`...ited Kingdom, not France. Therefore`），全部达到并稳定超出 **40 TPS** 目标（最低 44.97 TPS，超目标 +12.4%）。此前调参窗口中亦观察到 64–74 TPS 的短时峰值（对应 mclk 处于 1000 MHz 高带宽档的窗口），本报告不以短时峰值为交付依据，以 6 轮纯默认可复现均值为依据。
- **首轮审核修复后复测**（纯默认、不设任何 `SI_W5_MODE_A*`，3 个全新进程稳态 `[120,300)` 单进程均值）：**45.15 / 45.21 / 45.72 TPS**（22.151 / 22.120 / 21.873 ms），`evictions=179` 三次完全一致，输出尾部均为 `' of the United Kingdom, not France. Therefore'`。首轮审查 B1/B2 与 N1–N6 全部整改；`run_w1_tests.sh`（ALL GREEN）、`run_w2_tests.sh`（PASSED）、`run_w3_tests.sh`（PASSED）、`run_w7_sync_pipeline.sh`（ALL GREEN）及 W4 CPU 单测 7/7 PASS 均实测通过。
- **对照精确模式**（`SI_W5_MODE_A=0`）：跨进程稳态斜率 27.60–33.87 ms/token（约 **29.5–36.2 TPS**），`evictions=5832`。模式 A 相对精确路由提速约 **1.25–1.5×**。

## 2. 为什么之前「算的时候搬」还是慢（瓶颈定位）

1. **模式 A 的搬运本身确实已经隐藏**：GPU 只对 `slot_map` 中标记为 READY 的槽位做掩码 top-8，未就绪槽位被屏蔽，不参与本层计算，因此 GPU 计算不阻塞在专家 H2D 上。
2. **真正残留的是 host 侧串行阻塞与算子效率**：
   - **预测概率 D2H 挤在 `copy_stream` 上**：每层 1KB 概率 D2H 排在正在搬大权重（数十 MB）的 `copy_stream` 之后，外加每层 `computeMarker` + `eventWaitCopy` 跨流交接，CPU 侧 `pool_step` 每 token 花 ~3.5 ms 处理阻塞与排队。改为在 `compute_stream` 同流直接 `d2hAsyncOnStream` 到固定页 ring（FIFO 排在 router kernel 之后），CPU 仅用 `eventReady` 非阻塞收割，host `pool_step` 降至 ~1.2–1.7 ms/token，彻底与专家权重搬运流解耦。
   - **token 边界 pageable D2H 在 HIP 内同步排空**：`downloadSync` 将 ~993KB logits 及 residual/QSA 状态直接拷入 pageable `std::vector`，`hipMemcpyAsync` 内部走 staging 并同步等待流排空（实测平均单次 ~8.8 ms）。改为先下载进统一的 page-locked slab（64B 对齐，`hipHostRegister`），一次事件等待后 CPU `memcpy` 分发，字节等价，稳态净省 ~0.6 ms/token（44.18 → 45.4 TPS）。
   - **设备侧路由零读回**：`moe_pool_topk_wave_kernel` 直接在显存读 `probs` 与 `slot_map`，屏蔽非 READY 槽位并算出 top-8 ids/weights 写进 `tokenExperts`/`tokenWeights`，紧接着 `gpu_moe_grouped` 消费，省掉 router 权重回传、host top-k 和 host slot 拼装。
   - **kernel 微架构升级**：
     - 单 wavefront（64 线程）`moe_pool_topk_wave_kernel` / `moe_router_topk_wave_kernel`：64 位打包 key + `__shfl_xor` max 归约，零 `__syncthreads` 归一化，pool topk 7.78 µs（原 ~37 µs），router topk 9.47 µs（原 ~38 µs）；独立单测 20 组（含并列与不足 top-8）与参考逐位 EXACT MATCH。
     - `qgemv_q8_fast_kernel` 双累加器打断 FMA 依赖链，按运行时 `cols` 选择 tile（`<8,8>` / `<64,4>` / `<64,8>` / `<32,8>`）；GDN 主投影（12288×2048）实测 ~57 µs（~470 GB/s）。
     - wavefront `rmsnorm` / `l2norm`（完整指针 16B 对齐与 stride%4 守卫，不满足回退通用 kernel），`fp16_to_f32` 改硬件 `__half2float`。
3. **外部时钟漂移导致的 wall-clock 波动**：工作站 `power_dpm_force_performance_level` 为 `auto` 且仅 root 可写，mclk 在 350↔1000 MHz 间漂移使 HBM 带宽呈秒级快慢窗口变化；叠加后台常驻游戏服进程周期 tick。跨进程两点斜率采样会把窗口差异放大成 39–57 TPS 的假波动，因此本 PR 的验收口径统一采用**单进程内第 120–300 个 token 边界事件同步时间戳的均值**。

## 3. 多 Prompt 质量对比（80 tokens，`SI_W5_POSITIONS=512`）

| Prompt | 模式 A（默认） | 精确模式 `SI_W5_MODE_A=0` | 对比结论 |
|---|---|---|---|
| `The capital of France is` | `Paris. The capital of France is not London...` | `Paris... modus tollens...` | 核心事实（Paris）均正确，模式 A 后续论证略重复但连贯 |
| `Explain why the sky appears blue in clear weather.` | 正确解释 Rayleigh scattering 与光谱散射 | 正确解释 Rayleigh scattering 与分子尺度 | 物理结论一致、解释完整；模式 A 有一处多余 `and` |
| `If 3x + 5 = 20, solve for x step by step.` | `3x = 15. Then, divide both sides by 3: x = 5.`（并给出后续变式） | 完整分步化简到 x=5 | 数学推导与答案 x=5 均正确 |
| `Write a short poem about autumn rain.` | 意象描述连贯（`evive` 轻微拼写瑕疵） | 意象描述连贯 | 两者均未直接写诗（base 模型倾向散文式描述），模式 A 词形略粗糙 |

**质量定位说明**：模式 A 是面向吞吐的常驻池近似路由（用极高 EMA 命中率保证池内即最优候选池），不承诺与精确全专家 top-8 逐 token 一致；实测 `D2H_EVERY` 必须保持 1（默认即 1，`4` 会因 EMA 采样过慢导致池漂移退化）。

## 4. 开关与环境变量速查

| 开关 | 默认 | 说明 |
|---|---|---|
| `SI_W5_MODE_A` | `1`（开） | `=0` 使用原精确 W4 全专家路由（`mode_a_warmup=16` 后才进入模式 A） |

> 回滚口径说明：`SI_W5_MODE_A=0` 只回退路由结构，不回退默认开启的 `SI_FAST_TOPK`/`SI_FAST_NORM`/`SI_Q8_FAST_GEMV`/`SI_W5_MOE_OVERLAP_SHARED`。若要与旧 kernel 做严格对照，需同时设 `SI_FAST_TOPK=0 SI_FAST_NORM=0 SI_Q8_FAST_GEMV=0 SI_W5_MOE_OVERLAP_SHARED=0`（新 kernel 与旧 kernel 仅 ULP 级浮点归约差）。另外 `run_w5_tests.sh --max-tokens 16` 的 16 token 恰好等于 `mode_a_warmup=16`（第 16 token 仍走 legacy warmup），因此 `check_w5_stats.py` 默认门禁覆盖的是 legacy 路径；Mode A 专属指标在 `runtime.expert_cache.mode_a_*`（含 `mode_a_h2d_loads`、`mode_a_evictions`），不写入 legacy `prefetch_loads` 漏斗。
| `SI_W5_MODE_A_ALPHA` | `0.08` | EMA 平滑系数 |
| `SI_W5_MODE_A_BETA` | `4.0` | 淘汰新候选所需的分数倍率（迟滞保护） |
| `SI_W5_MODE_A_LOADS` | `2` | 每层每步最大新准入专家数 |
| `SI_W5_MODE_A_D2H_EVERY` | `1` | 每层概率 D2H 采样间隔（须保持 1） |
| `SI_W5_BOUNDARY_PIN` | `1`（开） | token 边界 pinned slab D2H，`0` 回退原 pageable 直写 |
| `SI_FAST_TOPK` / `SI_FAST_NORM` / `SI_Q8_FAST_GEMV` | `1`（开） | gfx906 kernel 加速开关，均可 `=0` 回退 |
| `SI_W5_SM_COMPUTE_RING` / `SI_W5_BT_COMPUTE_RING` | `0`（关） | compute_stream 控制面 ring 实验开关（默认关闭，释放逻辑完备） |

## 5. 测试与工程验证

- W4 CPU 单测 **7/7 PASS**（`test_session_state` 115 checks、`test_page_manager` 207、`test_expert_cache` 166、`test_predictor_bridge` 86、`test_vram_w4_integration` 506、`test_w7_expert_sync` 802、`test_moe_slotmap_opt` 全过）。`W4_SRCS` 补入 `expert_mode_a.cpp`、`gpu_h2d_workers.cpp`；静态 memory 库由官方 `SI_MEMORY_BUILD_LEGACY_STATIC=1` 开关构建。
- 官方 `engine/build_engine_core.sh` 独立目录全新构建通过；backend `build_hip_gfx906.sh` 与 `build_clevis_plugin.sh` 重编通过且 `nm -C` 确认新 kernel 符号编入插件 `.so`。
- 全部改动与新增源码文件行数 ≤ 886（硬上限 900）；无模型 shape/层数硬编码进 kernel 分派（仅按 `cols/n_experts` 阈值选 tile）。
