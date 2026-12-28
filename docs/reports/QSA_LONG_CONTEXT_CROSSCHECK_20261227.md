# QSA >2048 长上下文真实性对拍报告（2026-12-27 深夜）

- 分支：`feat/qwen4-next`
- 机器：MI50 计算站 `wpp-To-be-filled-by-O-E-M`（gfx906，60 CU，ROCm 6.3.3 前缀 `/home/wpp/shallow-infra-p0`）
- 模型：`/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/`（`qwen4exp`，Q4_K_XL 两分片，24,719,106,144 + 11,520,258,240 B）
- 结论一句话：**在 2246 token 真实前缀上，自研引擎与只读 llama.cpp CPU oracle 在首次真实丢块边界（p2051）及之后 6 个 dump 点、10 个 QSA 层上整体高度一致；密集边界 p2047 的最终选中 cell 集合 10/10 层完全相同（Jaccard=1.000），6 个位置 logits argmax 全部一致。>2048 后残余差异是 top-512 截止线上的整块（4 cell）近 tie 互换，并随长度经隐藏状态反馈缓慢放大，未发现块偏移/尾块/掩码布局类结构性错误。**

> 本报告闭合 `QSA_INDEXER_20261227.md` 中“>2048 仅单测、未做超长整模型数值对拍”的未验证边界。

---

## 1. 要回答的问题

短上下文（p4/p12，见 `QSA_INDEXER_20261227.md`）已验证 indexer 张量绑定与激活计数，但：

1. 位置越过 `top_k=2048` cells（`kpool=4`，即 512 个 pool）后，会出现**首次真实丢块**（p2051：513 个 pool 选 512，丢 1 个完整 4-cell 块）；
2. 尾块（`n % 4 != 0` 时最后一个不足 4 cell 的 pool）按 llama.cpp 语义恒保留；
3. 长上下文下 indexer 的 query/pooled key/score/top-k/最终 mask 与 logits 是否仍与参考实现一致。

本次用 **2246 token 固定前缀**，在 `p = 2047, 2051, 2052, 2055, 2100, 2200` 六个位置 dump，覆盖：

- p2047：`n=2048`，512 pool，**全选**（密集边界，无丢块）；
- p2051：`n=2052`，513 pool，**首次丢 1 个完整块**；
- p2052：`n=2053`，514 pool，1 个尾 cell 恒保留（选中 2049）；
- p2055：`n=2056`，514 pool，整除、无尾块（选中 2048）；
- p2100：`n=2101`，526 pool，尾 1 cell；
- p2200：`n=2201`，551 pool，尾 1 cell（本次最长 dump，距 4096 仍有距离）。

## 2. 方法与权威参考

### 2.1 Oracle（只读 llama.cpp，纯 CPU）

- 参考实现：`/home/wpp/llama-src/src/models/qwen4exp.cpp`（只读，未修改），重点 `build_qsa_sel` / `build_qsa_mask` / `build_attn_qsa`。
- 自研只读驱动 `/tmp/qsa_cross/llama_oracle.cpp`（证据外的临时工具，未提交）：顺序单 token `llama_decode`，`mp.n_gpu_layers = 0`。
- 实测后端：日志明确 `offloaded 0/42 layers to GPU`、`CPU_Mapped model buffer`、`flash_attn = disabled`、`n_ctx = 4096`；Vulkan 虽被枚举并预留 compute buffer，但**没有任何层 offload 到 GPU**，计算在 CPU（f32 KV）。
- 关键命令（参数来自驱动解析器与运行日志）：

```bash
/tmp/qsa_cross/llama_oracle \
  --model /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ids-file /tmp/qsa_cross/ids.csv \
  --dump-dir /tmp/qsa_cross/ref_long \
  --dump-pos 2047,2051,2052,2055,2100,2200 \
  --threads 10 --ctx 4096 --fa 0 --kv f32
# 日志：[oracle] prefix n=2246 ... [oracle] prefix done n=2246
```

- 每个位置 × 10 个 QSA 层（真实层号 `3,7,…,39`）dump：`indexer_q`(512)、`indexer_k`(容量 576 pool×128，pool-major)、`indexer_score`(容量 576)、`indexer_top_k`(i32×512，**未排序**)、`indexer_sel`(容量 cell 数，`0=选中 / -inf=屏蔽`)，以及 `logits_p{P}.f32`(248320)。

### 2.2 引擎（自研 C++17，CPU 路径）

- 同一份 `ids.csv`（2246 个 id，固定 RNG seed `20261227` 生成的 185 句英文长文本 `long.txt`），`--once --threads 10`，CPU 前向（日志 `gpu_calls=0 cpu_calls=1435`，专家缓存 `enabled=false`）。
- dump 钩子由 `SI_QSA_DUMP_DIR` / `SI_QSA_DUMP_POS` 开启（提交 `be7576c`），命名 `qsa_p{P}_L{il}_{q,pools_all,scores,pools_sel,cells}.f32/i32` 与 `logits_p{P}.f32`。
- 命令：

```bash
source /home/wpp/shallow-infra-p0/env.sh
cd /home/wpp/shallow-infra
SI_QSA_DUMP_DIR=/tmp/qsa_cross/eng_long \
SI_QSA_DUMP_POS=2047,2051,2052,2055,2100,2200 \
OMP_NUM_THREADS=10 \
./build/shallow-infra-engine \
  --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL \
  --ids-file /tmp/qsa_cross/ids.csv --once --threads 10 --verbose \
  --stats-out /tmp/qsa_cross/eng_long_stats.json
```

- 运行耗时（`/usr/bin/time -v`）：墙钟 **22 分 12 秒**，User 12727 s（10 线程），最大 RSS **18,242,680 KiB（≈17.4 GiB）**，`Exit status: 0`；引擎统计 `queries=22460`（=2246 位置 ×10 层）。

### 2.3 比较器

`assets/qsa_long_20261227/cmp_long.py`（`/usr/bin/python3` + numpy 2.3.5；注意交互 shell 默认 `python3` 是无 numpy 的沙箱 shim）。对 6 位置 ×10 层 = **60 对**比较：

- query 向量余弦；pooled key 展平余弦 + 逐行余弦中位数/最小值；
- pool score 余弦与 Pearson；top-k pool 集合 Jaccard；
- 最终选中 **cell 集合 Jaccard**（oracle `indexer_sel` 只取前 `P+1` 行，避免容量缓冲填充被误判）；
- logits 余弦、maxabs/meanabs、argmax、top-10 重叠、top1/top2 margin。

完整逐对结果：`cmp_long_result.json`；汇总：`cmp_long_stdout.txt`。

## 3. 结果

### 3.1 聚合（60 个 位置×层 对）

| 指标 | min | median | mean |
|---|---:|---:|---:|
| query 余弦 | 0.973422 | 0.998409 | 0.995810 |
| pooled key 展平余弦 | 0.988445 | 0.996260 | 0.995483 |
| pool score 余弦 | 0.993993 | 0.999574 | 0.999213 |
| **cell 集合 Jaccard** | **0.961704** | **0.996103** | **0.995031** |
| logits 余弦（6 位置） | 0.995019 | 0.997873 | 0.997426 |

- cell Jaccard：48/60 对 ≥ 0.99，29/60 对 ≥ 0.999；最低 0.9617 出现在 p2200 / L35。
- 6 个 dump 位置 **logits argmax 全部一致**（eng/oracle 同一 token id），top-10 重叠 8–10/10。

### 3.2 分位置

| P | n / pool 数 | logits cos | argmax eng/ora | top10 | score cos min/med | cell J min/med | 差异规模（每层最多） |
|---:|---:|---:|:---:|---:|---:|---:|---|
| 2047 | 2048 / 512 | 0.997167 | 314 / 314 ✓ | 8/10 | 0.99756 / 0.99952 | **1.0000 / 1.0000** | 0 块（10/10 层完全相同，2048 cells） |
| 2051 | 2052 / 513 | 0.997742 | 561 / 561 ✓ | 9/10 | 0.99782 / 0.99974 | 0.9961 / 1.0000 | 5/10 层各互换 **1 个 4-cell 块**（4 cells） |
| 2052 | 2053 / 514 | 0.998572 | 3177 / 3177 ✓ | 10/10 | 0.99732 / 0.99976 | 0.9961 / 1.0000 | 2/10 层各 1 块（尾 cell 保留，总数 2049） |
| 2055 | 2056 / 514 | 0.998003 | 3018 / 3018 ✓ | 10/10 | 0.99399 / 0.99970 | 0.9961 / 1.0000 | 5/10 层各 1 块 |
| 2100 | 2101 / 526 | 0.998051 | 561 / 561 ✓ | 9/10 | 0.99782 / 0.99967 | 0.9807 / 0.9922 | 9/10 层有差异，最多 5 块（20 cells） |
| 2200 | 2201 / 551 | 0.995019 | 364 / 364 ✓ | 8/10 | 0.99836 / 0.99961 | 0.9617 / 0.9884 | 10/10 层有差异，最多 10 块（40 cells，L35） |

### 3.3 全量选择计数的解析闭合（独立于 dump 点）

引擎 `eng_long_stats.json` 报 `queries=22460 / pools_scored=6,300,030 / cells_selected=25,039,770`。

按语义解析：每个位置 `n=P+1`，选中 cell 数 = `min(n,2048)`，当 `n>2048 且 n%4!=0` 时再 + `n%4`（尾块恒保留）。对 `n=1..2246` 求和：

- 每层：基础 `Σ min(n,2048) = 2,503,680`，尾块额外 `297`，合计 **2,503,977**；
- ×10 个 QSA 层 = **25,039,770**，与引擎实测**逐整数相等（diff=0）**。

`pools_scored=6,300,030` 同样等于 10 层 × `Σ ceil(n/4)`（`n=1..2246`）。这说明**全 2246 位置、所有层的 pool 计数与“top-512 池 + 尾块保留”计数规则完全正确**，不只是被 dump 的 6 个点。

## 4. 如何解读 >2048 的残余差异（不夸大、也不回避）

1. **密集边界精确一致**：p2047 尚未发生丢块，10 层最终 cell 集合 Jaccard 全为 1.000、top-k pool 集合也为 1.000；L3 score 余弦 0.999983、top3 pool 完全相同。说明 indexer 的 q/k 投影、RMSNorm、RoPE、pooling（4 个 raw key 均值→norm→块首 RoPE）、score 与 mask 编码在长上下文下没有布局/偏移错误。
2. **首次丢块起，差异是“截止线整块互换”**：p2051 只有 5/10 层出现差异，且每层恰好是 **1 个完整 4-cell pool 块**的互换（引擎选 `[1000..1003]`、oracle 选 `[556..559]` 一类），双方选中总数都是 2048、score 余弦约 0.99998。这是 top-512 硬阈值在**分数近 tie 的第 512/513 名 pool** 上，因 f32 归约顺序/线程调度导致的微小分数差而翻转，属于离散选择边界的正常数值敏感性，不是掩码逻辑错误。
3. **随长度缓慢放大，且呈级联特征**：p2100/p2200 差异块数增多（p2200 最差层 10 块 / 2049 cells），同期个别 pooled key 行余弦最低到 0.867（展平余弦仍 ≥0.9884）。原因是 indexer 的 query/key 来自隐藏状态，而隐藏状态又受更早位置“选了哪些块”影响；边界块的少量翻转会沿 2200 个位置反馈累积。但 **pool score 余弦始终 ≥0.994、展平 key 余弦 ≥0.988、logits 余弦 ≥0.995 且 argmax 全一致**，模型输出对这些边际块互换不敏感（top1/top2 margin 在 p2200 约 16，远大于 logits 最大绝对差 2.2）。
4. **未发现的问题类型**：没有出现非 4 对齐的零散 cell 差异（那种会指向 gather/掩码偏移 bug）；没有出现选中数量错误（3.3 全量计数闭合）；没有出现尾块丢失或越界；没有出现某层整体失配（最差层也有 0.96+ Jaccard、0.998+ score 余弦）。

## 5. 诚实局限

- 参考是 **CPU f32 顺序 oracle**（0/42 层 offload），与引擎同为 Q4_K_XL 量化权重，比较的是“同权重下两套实现的一致性”，**不是对 BF16/FP32 真值或质量的验证**；量化误差为两者共有。
- 只 dump 了 6 个位置（覆盖首次丢块与尾块，但未覆盖 4096、8192 及更长）；未跑 4096+ 整模型，也未在 GPU 路径上做长上下文对拍（本次引擎为 CPU；GPU 长上下文受 16GB 显存与专家/ KV 预算约束，需另立实验）。
- 未做多 seed / 多线程数复跑，因此“近 tie 翻转”的频率与阈值稳定性只在本次固定 RNG、固定 10 线程归约顺序下观测；不同归约顺序可能改变具体被换的块，但预期仍是截止线附近的少量整块互换。
- 只比较了 indexer 中间张量、最终 mask 与 logits；未逐层对拍 attention 输出、GDN/SSM state、MoE combine 与最终采样文本的长文质量/困惑度。
- 长上下文 CPU 运行耗时 22 分 12 秒、RSS≈17.4 GiB，仅作正确性证据，**不是性能基准**；`pools_scored` 为全扫 indexer 的计数，符合“indexer 全扫、主 K/V 稀疏读取”的设计。

## 6. 复现与证据

```bash
# 1) oracle（只读 llama.cpp，CPU）
/tmp/qsa_cross/llama_oracle --model <gguf-00001> --ids-file /tmp/qsa_cross/ids.csv \
  --dump-dir /tmp/qsa_cross/ref_long --dump-pos 2047,2051,2052,2055,2100,2200 \
  --threads 10 --ctx 4096 --fa 0 --kv f32
# 2) 引擎（CPU，同 ids）
SI_QSA_DUMP_DIR=/tmp/qsa_cross/eng_long SI_QSA_DUMP_POS=2047,2051,2052,2055,2100,2200 \
  OMP_NUM_THREADS=10 ./build/shallow-infra-engine --model-dir <model-dir> \
  --ids-file /tmp/qsa_cross/ids.csv --once --threads 10 --verbose \
  --stats-out /tmp/qsa_cross/eng_long_stats.json
# 3) 比较
/usr/bin/python3 docs/reports/assets/qsa_long_20261227/cmp_long.py
```

归档证据（本目录 `assets/qsa_long_20261227/`）：

- `cmp_long.py`：比较器（含容量缓冲/尾块/排序与未排序 top-k 的处理）；
- `cmp_long_result.json`：60 对 + 6 位置 logits 的全量指标；
- `cmp_long_stdout.txt`：人类可读汇总表；
- `eng_long_stats.json`：引擎全量计数（`cells_selected=25039770` 等）；
- `oracle_ref_long.log`：oracle 运行日志（含 `offloaded 0/42`、`n_ctx=4096`、`prefix n=2246` 与各位置 top5 logits）。

> 原始二进制 dump（`ref_long/` 547 文件、`eng_long/` 306 文件，约 50 MB）保留在计算站 `/tmp/qsa_cross/`，未提交 git；需要复跑比较器时按上面命令重新生成。

## 7. 清理

引擎为 CPU 进程，正常退出（`ENG_RC=0`）；测试期间未启动 llama-server、未监听 8080；结束后 `pgrep` 无 `shallow-infra-engine`/`llama_oracle` 残留。
