## 背景 / 目标

Qwen4-35B-A3B 的模型几何（n_layer=40、hidden=2048、n_experts=256、topk=8、30 GDN + 10 QSA、MTP 块等）与运行时路径/容量参数应从 ModelConfig/JSON、GGUF 元数据或运行时查询动态获取。本 PR 清理 E 线核查出的 legacy 硬编码与机器相关绝对路径，**不改变 Qwen4 默认配置下的数值行为**（W5 ids/text 对拍通过）。不新增 Clevis 插件。

基于 `main@a7c2f36`（PR #1 之后）。注意：打开 PR 期间 `main` 已合入 PR #2（MTP GPU adapter，c98d945），与本分支在 `engine/main.cpp`、`engine/qwen4_impl.hpp` 有重叠，将随后合入 `origin/main` 解决冲突并复跑测试（merge commit，不 force push）。

## 改动清单（12 files, +299/-99）

| 位置 | 原硬编码 | 清理后来源 |
|---|---|---|
| `engine/qwen4_gpu_runtime.cpp` | MTP 块前缀 `"blk.40."` | `spec.mtp.first_block`（启用时）否则 `cfg.n_layer` 动态拼接；verbose 专家池日志改报 runtime `ExpertCache` 真实槽位/池字节（原 runtime 路径误打 138/0 MiB 默认值） |
| `engine/qwen4_config.cpp` | 层型推断 `i % 4 != 3` | 优先 GGUF `qwen4exp.attention.recurrent_layers` 掩码；否则 ModelSpec `layers[].kind`（Recurrent/Attention）；两者皆无显式报错，不再按 3+1 规律猜测。`compress_ratio=4` 改为 GGUF 标量 → `spec.attention.compress_ratio` → 结构默认值 |
| `engine/main.cpp` | 固定 2 分片 `-0000%d-of-00002.gguf` | 扫描目录中 `-NNNNN-of-NNNNN.gguf` 分片组（任意片数、零填充任意宽度），校验 1..N 连续；非分片命名回退为全部 `*.gguf`；`mmproj-*.gguf` 等非权重文件在存在分片组时自动排除 |
| `engine/engine_runtime.cpp` | 绝对路径 `/home/wpp/si-wt/w5/configs` | 删除；仅保留 `SI_W5_CONFIG_DIR`、`<exe>/../configs`、`<cwd>/configs`、`SI_W5_REPO_ROOT` 候选 |
| `engine/expert_slot_manager.hpp` | `kQwen4NumLayers=41/Main=40/Mtp=40/NumExperts=256/DefaultSlots=138/DefaultCacheMib=11000` | 全部删除；几何与 MTP 层改为构造函数显式参数（新增 `mtp_layer`，-1 表示无 MTP），`ParamManagerState` 默认值中性化 |
| `engine/qwen4_impl.hpp` | `slots_per_layer_cfg=138`；`RecencyPredictor` 写死 256；`kpool=4`/`hc_dim=8192` 死默认 | 0/构造注入 `max_experts`；结构默认仅在 parse_config 赋值前占位（均会被覆盖） |
| `engine/qwen4_legacy_expert.cpp` | 138 槽上限、floor 8、prefetch_k=16、40/41/256 常量 | 全部改 `cfg.n_layer/n_experts/n_experts_used`：槽位上限 `min(预算推算, n_experts)`、floor `n_experts_used`、prefetch `2*topk` 并受 n_experts 约束；MTP 层走 spec/cfg |
| `engine/qwen4_moe.cpp` | `il < kQwen4MainLayers` | `il < cfg.n_layer` |
| `engine/vram_plan_builder.hpp` | 头文件硬编码 `16,635,482,079 B` | 头文件移除该字面量，仅保留策略声明 |
| `engine/vram_plan_builder.cpp` | `planningUsableBytes(free, total)` 忽略 `hip_total`，恒定 16.635 GB 上限 | 使用 `hip_total_bytes` 按校准的 headroom 比例（MI50 实测 527,609,889/17,163,091,968 ≈ 3.074%）缩放，适配 16/32GB SKU；`total=0`（CPU/fake 后端）时回退到 .cpp 内带出处的 MI50 实测值。**MI50 实机 total=17,163,091,968 下输出仍精确为 16,635,482,079 B，W5 规划几何不变** |
| `engine/gguf.hpp` | — | `GgufModel::shard_dir()` 供无 runtime 注入时定位同目录 ModelSpec |
| `engine/tests/test_expert_slot_manager.cpp` | 依赖被删的 `kQwen4*` | 改为测试夹具常量 + `make_fixture_mgr()` 显式传几何 |

## 行为一致性 / 验证（flock 串行，MI50 gfx906，未启动 llama-server）

- `engine/tests/run_w1_tests.sh` → **W1 test runner: ALL GREEN**（rc=0）
- `run_w2_tests.sh` → **W2 TESTS PASSED**（rc=0）
- `run_w3_tests.sh` → **W3 TESTS PASSED**（rc=0，含 :8080 未监听检查）
- `run_w4_tests.sh` → **W4_TESTS: ALL PASSED**（rc=0，含 test_expert_cache / test_w7_expert_sync 721 checks 等）
- 独立 CPU 用例 `test_expert_slot_manager`：**ALL SLOT TESTS PASSED**
- `run_w5_tests.sh` → **W5_TESTS: ALL PASSED**（rc=0）：
  - `[w5-runtime] free=17142120448 total=17163091968 usable_plan=16635482079 reserve=536870912`（与改动前规划字节一致）
  - Qwen4 16-token：`generated ids: 11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`，文本与 `baseline/cpu_base16.out` diff 一致
  - host-free Clevis 插件 harness：`PLUGIN_PATH_HARNESS_PASS ids=16`
  - MTP smoke：`W5_MTP_STATS_OK ... ids=[同上16个]`，acceptance 0.7
  - VRAM：运行前/后 `VRAM Total Used Memory (B): 90603520`（完全回基线；脚本容差 +256MiB），`:8080 not listening`
- 另按指定命令格式在 `flock -w 3600 .gpu_test.lock` 下单独复跑普通 16-token GPU 推理：**IDS_MATCH**，前后 VRAM 均 90,603,520 B，端口空闲，无 llama-server 进程。

## 行数卫生

大文件均在软目标 600–800 / 硬上限 900 内：`expert_slot_manager.hpp` 759、`engine_runtime.cpp` 731、`qwen4_impl.hpp` 608；其余 ≤400。

## 备注 / 后续

- `plugins/.../gfx906_kernels.cpp` 的 `kQwen4GdnStateDim=128` 是 gfx906 内核瓦片特化常量（非 ModelConfig 层几何），本次未动，建议后续随内核参数化处理。
- GGUF 元数据缺失时 `meta_u64(..., 2048)` 等结构默认值仍保留为最后兜底；真实模型元数据齐全，且层型/压缩比已改为显式来源优先。
- 合入最新 `origin/main`（PR #2）后会在本 PR 追加 merge commit 并复跑测试；不 force push。

---

## 最终更新（2026-12-28 13:58 CST）：已合入最新 main 并全量复验，HEAD `a00c063`

**分支提交**：`314730d`（功能清理，12 files +299/-99）→ `b942b86`（普通 merge `origin/main`@`c98d945`，PR #2 MTP GPU adapter；无冲突标记，仅 `engine/main.cpp`、`engine/qwen4_impl.hpp` 文本重叠由 git 自动合并）→ `f8757a2`（修复合并树 `-Wreorder` 初始化列表顺序）→ `a00c063`（删除 `tests/w4_test_util.hpp` 两条本机绝对 configs 兜底路径）。全程普通 push，**未 force push**。

**合并后全量测试（flock 串行，日志 `/tmp/e-line-logs/pm_w1.log`…`pm_w5.log`、`pm_rc.txt`）**：
- W1 `W1 test runner: ALL GREEN`（rc=0，13:38:09）；W2 `W2 TESTS PASSED`（rc=0，13:39:50）；W3 `W3 TESTS PASSED`（rc=0，13:43:49，含 :8080 检查）；W4 `W4_TESTS: ALL PASSED`（rc=0，13:46:46，6 个测试二进制 1689 checks，含 test_w7_expert_sync 721）；W5 `W5_TESTS: ALL PASSED`（rc=0，13:53:08）。
- W5 含 PR #2 新增 `--mtp --mtp-gpu` 用例：`mtp_gpu.enabled=true committed_forwards=24 mtp_layer=40 session_valid=true`；`W5_MTP_STATS_OK` ids 与基线逐字一致、`acceptance_rate=0.7`；`PLUGIN_PATH_HARNESS_PASS ids=16 compute_ops=10860`。
- W5 规划几何不变：`free=17142120448 total=17163091968 usable_plan=16635482079 reserve=536870912`；动态专家池 `4080 slots x 102/layer, budget 8096 MiB`。
- `a00c063` 测试辅助清理后单独重跑 W4：`W4_TESTS: ALL PASSED`（`/tmp/e-line-logs/pm2_w4.log`）。
- 合并树按任务指定格式 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash ...` 单独复跑普通 16-token GPU 推理（`/tmp/e-line-logs/pm_manual_gpu16.log`）：**IDS_MATCH**，`generated ids: 11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`，rc=0。

**卫生 / 运行态**：W5 后与末次 W4 smoke 后 VRAM `VRAM Total Used Memory (B): 90603520`（pre 同值，total 17,163,091,968 B，回基线）；`:8080` 空闲；无 llama-server 进程（未启动）；无残留测试进程/KFD PIDs。PR diff 为 **13 files changed, +301/-102**（three-dot vs `origin/main`），全部为 `engine/` 源与测试文件，无 `build/`、缓存或日志入库；工作区 clean。行数：`expert_slot_manager.hpp` 759、`engine_runtime.cpp` 731、`qwen4_impl.hpp` 624（合并 PR#2 后），其余 ≤461，均 < 硬上限 900。

**遗留（非本次范围）**：`gfx906_kernels.cpp` 的 `kQwen4GdnStateDim=128` 为 gfx906 内核瓦片特化常量；GGUF 缺键时的 `meta_u64(...,2048)` 等结构兜底默认值保留；`run_w*.sh` 中 `/home/wpp/si-wt/.gpu_test.lock` 为任务指定的共享 GPU 串行锁路径（环境设施，非 ModelConfig 硬编码）。

