# MoE 专家兜底方案实测：skip+renorm（专家丢弃） vs rank9+ 替补（rawsub）

> 来源：MI50 环境（`wpp-To-be-filled-by-O-E-M`）`/home/wpp/moe-exp/RESULTS.md` 的 wpp 侧存档副本（2026-12-26）；实验在真实 Qwen4-35B-A3B-UD-Q4_K_XL + llama.cpp 上完成，**不是 Shallow Infra 引擎实测**，`[I8]` 引用此文件。实验结束后原 llama-server 曾用 `/home/wpp/launch_server.sh` 原样恢复（pid 150814，`127.0.0.1:8080/health` ok，不带实验环境变量）；**2026-12-26 用户要求 llama-server 默认关闭，现已停止（8080 未监听、VRAM 已释放、无自启动项），仅按需启动**。

日期：2026-12-26　机器：wpp-To-be-filled-by-O-E-M（AMD MI50 16GB / 60GB RAM）
模型：Qwen4-35B-A3B-UD-Q4_K_XL（gguf 分片 00001-of-00002，256 专家 / top-8 / 40 层 MoE）

## 方法

- 在 `/home/wpp/llama-src/src/llama-graph.cpp` 的 `llm_graph_context::build_moe_ffn` 中加入环境变量开关（补丁：`/home/wpp/moe-exp/moe_exp.patch`）：
  - `LLAMA_MOE_EXP_MODE = none | skip_renorm | rawsub`
  - `LLAMA_MOE_EXP_RATE = <每个被选槽位被视为 cache miss 的概率>`（默认 0）
  - `LLAMA_MOE_EXP_SEED = <u64>`（默认 12345）
- 仅作用于主栈 0..39 层（`il < hparams.n_layer()`，排除 L40 MTP nextn 层），`probs_in==nullptr && selected_experts_in==nullptr` 时生效。
- miss 掩码 `M[8, n_tokens]`（1=miss）：host 侧按 `splitmix64(seed, layer, position, slot)` 生成均匀随机数并与 RATE 比较；**同一 (layer, position, slot) 的掩码与 batching/MTP 无关**，且 skip_renorm 与 rawsub 使用完全相同的掩码（配对对照）。
- `skip_renorm`：`w_i ← w_i·(1−M_i)`，再对存活的 7/8 个专家权重重归一化（sum clamp 6.1e-5）；8 个全 miss 时权重全 0，该层 MoE 分支输出 0（仅剩 residual + shared expert）。
  （在 `norm_w` 之后、`w_scale` 之前插入；本模型 `expert_weights_scale∈{0,1}` 不产生缩放。）
- `rawsub`：对 probs 的拷贝用 `ggml_set_rows` 把被 miss 的 top-8 专家概率置为 `p−1e9`，重新 `ggml_argsort_top_k(8)`：空出的槽位依次由未入选专家中排名最高的（rank 9、10、…，互不重复）补上；权重取新专家的**原始 router 概率**，再由 `norm_w` 在 8 个（新）专家上归一化。用补丁作者已确认 Vulkan/CPU 可用的 `ggml_set_rows / ggml_argsort_top_k / ggml_dup` 实现。
- 校验：`LLAMA_MOE_EXP_RATE=0` 时结果与 baseline 完全一致（KL=0.000000，PPL 比 0.999999，top-1 一致 100%）。
- 评测配置：与生产 `/home/wpp/launch_server.sh` 相同（`-ngl 99 --n-cpu-moe 40 --moe-cache-mib 11000 -fa on -ctk f16 -ctv f16 -t 20 -ot per_layer_token_embd=CPU --load-mode none --lazy-mode on`），perplexity 额外用 `-c 512 -b 512 -ub 512`（不走 MTP）；greedy 生成用 llama-server 原样参数（含 `--spec-type draft-mtp --spec-draft-n-max 3`）。
- 语料：`corpus/corpus.txt`（81.8 KB；中文散文 + 数学题解 + 英文 README/文档 + C++ 源码 + docs/build.md），切 46 个 512-token chunk = 23,552 token，评测位置为每 chunk 后 255 个 token，共 **11,730 个 next-token 位置**。
- 指标：llama-perplexity `--kl-divergence`（相对 baseline 保存的 log-prob 文件，uint16 量化，noise floor ≈5e-5）：
  - `PPL(Q)/PPL(base)`、`ln(PPL(Q)/PPL(base))`（=每 token 交叉熵增量，nats）
  - `KLD = KL(p_base ‖ p_Q)`（按 p_base 加权）
  - `Same top p`：variant 与 baseline argmax next-token 相同比例
  - `Δp RMS`：实际下一个 token 概率变化 p_Q(tok) − p_base(tok) 的 RMS
- baseline 直接跑：PPL = **3.4682 ± 0.0781**；KL 模式内的 base（量化后）PPL = 3.4596，以下比值均以同一 KL 运行的 base 为分母。

## 结果

| 模拟 miss 率（每槽） | 实际 miss 专家/token | 方案 | PPL(Q) | PPL(Q)/PPL(base) | ln ratio | KL(p_base‖p_Q) | top-1 一致 | Δp RMS | mean Δp |
|---|---|---|---|---|---|---|---|---|---|
| 0 (基准) | 0 | baseline | 3.4596 | 1.0000 | 0 | 0 | 100% | — | — |
| 3% | 9.7 | skip_renorm | 3.6420 | 1.0527 ± 0.0085 | 0.0514 ± 0.0081 | 0.1945 ± 0.0051 | 88.39% | 13.84% | −1.09% |
| 3% | 9.7 | rawsub | 3.5500 | 1.0261 ± 0.0080 | 0.0258 ± 0.0078 | 0.1829 ± 0.0048 | 88.65% | 13.62% | −0.73% |
| 7.5% | 24.1 | skip_renorm | 3.8241 | 1.1054 ± 0.0116 | 0.1002 ± 0.0105 | 0.3332 ± 0.0077 | 84.27% | 17.62% | −2.51% |
| 7.5% | 24.1 | rawsub | 3.7113 | 1.0728 ± 0.0110 | 0.0702 ± 0.0102 | 0.3170 ± 0.0075 | 84.85% | 17.05% | −1.91% |
| 20%（压力） | 64.3 | skip_renorm | 4.7860 | 1.3834 ± 0.0214 | 0.3245 ± 0.0154 | 0.6823 ± 0.0128 | 76.17% | 25.23% | −7.02% |
| 20%（压力） | 64.3 | rawsub | 4.2990 | 1.2426 ± 0.0179 | 0.2172 ± 0.0144 | 0.5914 ± 0.0119 | 78.59% | 23.05% | −4.87% |

配对（同掩码、同 chunk，46 chunk 级差异）：

| 每槽 miss 率 | Δln ratio (skip − rawsub) | ΔKL (skip − rawsub) | Δtop1 (skip − rawsub) |
|---|---|---|---|
| 3% | +0.0256 ± 0.0063（t=4.1，70% chunk skip 更差） | +0.0116 ± 0.0034（t=3.4） | −0.26 ± 0.20 pp（n.s.） |
| 7.5% | +0.0299 ± 0.0082（t=3.6，67% chunk） | +0.0162 ± 0.0067（t=2.4） | −0.58 ± 0.31 pp（t=−1.9） |
| 20% | +0.1073 ± 0.0147（t=7.3，87% chunk） | +0.0908 ± 0.0110（t=8.3） | −2.41 ± 0.38 pp（t=−6.4） |

**主要结论**：在相同的真实模型、相同的模拟 miss 掩码下，**rank9+ 替补（rawsub）对 PPL 的破坏明显小于 skip+renorm（专家丢弃）**——PPL 增幅约为 skip 的 50%（3%）、69%（7.5%）、63%（20% 压力）。KL、top-1 一致性、实际 token 概率变化方向一致但差距小一些。这与离线"独立等方差代理"（曾估计 rawsub 误差比 skip 大 21–26%）方向相反：真实模型上 rank9+ 专家虽非原专家，但仍是高相关候选（离线自身统计替代者权重均值 8.23%，约为被丢专家的 83%），比"丢掉并放大剩余 7 个专家权重"更好。

## greedy 生成抽测（定性）

4 条固定 prompt（MoE 解释 / 注水题 / Fibonacci 代码 / 英文续写），temperature 0，max_tokens=384，生产 llama-server 参数（含 MTP3），baseline 与 6 个变体：
- 所有变体与 baseline 的续写在很早处即分叉（与 baseline 的公共前缀仅 0–198 字符），说明 greedy 轨迹对微小 logit 扰动很敏感，字符相似度不能作为质量指标。
- 未见明显错答：注水题在 7 个配置下都得到"24 小时"并给出检验；Fibonacci 代码在生成完整的配置（base、rawsub@20%）可正常执行返回 `[0,1,1,2,3,5,8,13]`，其余配置在 384 token 时仍在 reasoning 阶段被截断（非答错）。样本量极小，仅作定性参考。

## 局限

1. **miss 模式是均匀随机模拟**，不是真实 GPU expert cache/LRU + 预测器轨迹；未模拟时间相关性、热点动态、MTP3 并集放大。但漏检率按离线口径校准：3% 槽位 ≈ 9.7 miss/token（对齐离线 v2 val cold demand miss 9.28/token）；7.5% ≈ 24.1 miss/token（对齐本地生产旧测 ~7.4%、23–24 专家/token）；20% 为压力档。配对设计可直接比较两种兜底规则。
2. **rawsub 是乐观上界**：替补者直接从全 256 softmax 的未入选专家中取 rank 9、10…，未考虑"候选是否真的驻留在 GPU cache"（离线统计 rank9 已缓存 84.6%，其余时候真实系统只能取更低 rank 或退回 skip）。真实 rawsub 应介于本次 rawsub 与 skip 之间。未测 slotsub（保留原权重给替补）。
3. 所有 miss 掩码在同一 chunk 内按 position 固定，46 个 chunk 位置模式重复；chunk 级标准误可能低估真实方差；只用了 1 个 seed。
4. 指标是固定语料上的 distribution-shift（PPL/KL/top-1），不是任务准确率评测；语料混合（中文/数学/英文文档/代码），不同领域敏感度可能不同。
5. 未评估性能/工程收益（省上传、额外 top-16 排序成本、替补需驻留）；仅质量维度。
6. 实验只覆盖主栈 40 层 MoE，L40 MTP nextn 层未加掩码（与设计"L40 GPU 常驻无 miss"一致）；perplexity 用 ctx 512（生产 8192），生成用生产参数。

## 复现文件

- 补丁：`/home/wpp/moe-exp/moe_exp.patch`（原文件备份 `llama-graph.cpp.orig` / `llama-graph.h.orig`）
- 语料：`/home/wpp/moe-exp/corpus/corpus.txt`
- 日志：`/home/wpp/moe-exp/logs/{base,skip_renorm_*,rawsub_*}.log`
- 生成样本：`/home/wpp/moe-exp/results/gen_*.json`
- 基线 log-prob 文件：`/home/wpp/moe-exp/results/base_logits.bin`（5.8 GB，可删）
- 配对统计：`/home/wpp/moe-exp/results/paired_diff.json`