# QSA 长上下文稀疏 indexer：绑定修复、实现与验证边界（2026-12-27）

> **【2026-12-27 深夜更新：>2048 真实性对拍已闭合】** 本报告写作时“未做 >2048 整模型数值对拍”的边界，已由 **2246 token 真实前缀 vs 只读 llama.cpp CPU oracle** 的长上下文对拍闭合：6 个位置（含首次真实丢块 p2051）×10 个 QSA 层，密集边界 p2047 cell 集合 10/10 层完全一致，6 位置 logits argmax 全一致，全量 `cells_selected=25,039,770` 与解析账逐整数相等；>2048 残余差异为 top-512 截止线附近整块（4-cell）近 tie 互换 + 级联漂移（cell Jaccard 0.962–1.000），非布局/偏移结构 bug。详见 **`QSA_LONG_CONTEXT_CROSSCHECK_20261227.md`** 与 `assets/qsa_long_20261227/`。下文“未验证边界”第 1、2 条仅保留为当时（短上下文阶段）的历史陈述，最新结论以长上下文报告为准；第 3、4 条（key cache 分层量化、稀疏性能）仍未验证。

## 结论

- 本轮**定位并修复了 indexer 从未真正加载的根因**：GGUF 中 indexer 权重张量名是点号分段 `blk.N.indexer.q_proj.weight` / `indexer.k_proj.weight` / `indexer.q_norm.weight` / `indexer.k_norm.weight`，而 `engine/qwen4.cpp` 旧绑定写成下划线 `indexer_q_proj.weight` 等，导致 `L.qsa.idx_q/idx_k` 恒为 `nullptr`，`qsa_forward()` 始终走 dense cell 分支，统计 `qsa.queries=0`。
- 修正命名后，真实 BF16 indexer 权重（`q_proj [2048,512]`、`k_proj [2048,128]`，type=30 BF16；norm 为 F32 `[128]`）成功绑定，块稀疏 indexer 在真实模型上运行；16 token GPU greedy 输出与 CPU 基线**逐 token 一致**，统计计数与解析求和精确吻合。
- `pos>=2048 直接抛错` 已删除；选择逻辑支持任意长度（单元测试覆盖到 4096 与 2048/2049–2052 边界）。**但未做 >2048 的整模型超长 prefill 数值对拍**（原因见“未验证边界”），因此“超长上下文端到端正确性/性能”仍属未验证项，不做宣称。

## 算法与代码

- 纯逻辑实现：`engine/qsa_indexer.hpp`
  - 每 `kpool=4` 个原始 indexer key 均值池化一个块 key；块 key 经 `index_k_norm` RMSNorm，并在块首位置做 NeoX RoPE（dim=64，base=1e7）。
  - query：`index_q_proj` 得 `4×128`，逐头 `index_q_norm` + RoPE。
  - 块分：`score_b = 1/√128 · Σ_h ReLU(q_h · k_b)`（4 头）。
  - 选块：取 `min(n_pool, top_k/kpool)` 个完整块（`top_k=2048` → 512 块）；未完成的尾块 cell 始终保留，避免丢尾。
  - 稀疏 GQA：仅对选中块覆盖的主 K/V cell 做 attention（`attend_head_sparse`），其余注意力算子（Q/K/V/O proj、主 K/V RMSNorm+RoPE、gate sigmoid）与 dense 路径一致。
- 接线：`engine/qwen4.cpp`
  - 权重绑定（约 798–809 行）改为点号名；`qsa_forward()`（约 1131–1230 行）每 token 追加 raw key、按 4 池化、打分、选块、构造 `cells`，并累加 `idx_queries / idx_pools_total / idx_selected_cells_total`。
  - `SI_QSA_DENSE=1` 强制全 cell（调试/参考）；`SI_DUMP_DIR` 可 dump 中间张量。
- 与 llama.cpp 参考对应：`/home/wpp/llama-src/src/models/qwen4exp.cpp` 的 `build_qsa_sel`（约 975–1230 行）、`ggml/src/ggml-cpu/ops.cpp` 的 `lightning_indexer`（约 12936 行）、`src/llama-graph.cpp` 的 `build_rope`（约 1880–1990 行）。

## 实测（MI50 / gfx906，ROCm 6.3.3，UD-Q4_K_XL）

命令：

```bash
source /home/wpp/shallow-infra-p0/env.sh
cd /home/wpp/shallow-infra
./build/shallow-infra-engine --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL \
  --prompt "The capital of France is" --max-tokens 16 --threads 10 --gpu \
  --stats-out /tmp/qsa_fix_stats.json --verbose
```

结果（16 token = 4 prompt + 16 生成，共 20 个位置，10 个 QSA 层）：

- 生成 ids 与 CPU32 基线前 16 个完全相同：
  `11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338`
  文本：` Paris. The capital of France is not London. Therefore, the capital of France`
- `qsa` 统计：`indexer_layers=10, queries=200, pools_scored=450, cells_selected=2100, avg_cells_per_query=10.5, top_k_cells=2048`
  - `queries=200 = 20 位置 × 10 层`。
  - `pools_scored=450`：单层对 n=1..20 求和 `floor(n/4)=45`，×10 层 = 450。
  - `cells_selected=2100`：n≤2048 时所有块都选中，cell 列表恰为 `0..n-1`，单层 `Σn=210`，×10 = 2100。
  - 这同时证明：真实权重参与了池化/打分（即使短上下文选择结果是“全选”），且选中 cell 集合完整、attention 数值路径未被破坏。

单元测试（ASan/UBSan 与普通构建均通过，`engine/tests/test_qsa_indexer.cpp`）：

- 暴力 oracle 对拍池化/打分/选块/稀疏注意力；
- 边界：`n=2048`（全选，与 dense 等价）、`2049/2050/2051`（尾块保留）、`2052`（513 池选 512，首次丢弃完整块）、`4096`；
- 尾块 cell 始终保留、选中块顺序与去重。

## 未验证边界（诚实声明）

1. **【已部分闭合，见顶部横幅与 `QSA_LONG_CONTEXT_CROSSCHECK_20261227.md`】** 短上下文阶段未做 >2048 整模型 prefill 数值对拍；深夜已用 CPU oracle 跑完 2246 token（覆盖首次丢块 p2051 与尾块），但 **4096+ 与 GPU 超长整模型仍未跑**，稀疏 attention 本身仍在 CPU 侧 `attend_head_sparse`、`--gpu` 只 offload 量化 GEMV。
2. **【已闭合到 2246 token】** “真正发生丢弃”的 >2048 区间已获得真实模型权重下与 llama.cpp 的 6 位置×10 层 dump 对拍背书（结论见长上下文报告）；但尚未覆盖 4096+、多 seed/多线程归约顺序与逐层 attention/logits 全量对拍，长上下文召回率/精度的统计结论仍有限。
3. indexer key cache 目前随引擎进程内存增长（`idx_raw/idx_pools` 与主 K/V 同生命周期），尚未做 §5.9 设想的 HBM 常驻/INT8 量化/两级 offload 与异步块搬运；400K 上下文的容量账未闭合。
4. `SI_QSA_DENSE=1` 与稀疏路径在 >2048 的性能差异未测量（CPU attention 下稀疏收益主要体现在长上下文，需先有可承受的长 prefill 或 GPU attention 内核）。

## 后续建议（按优先级）

1. 用 llama.cpp 参考对一个 **2052–4096 token** 的短长 prompt 导出 `build_qsa_sel` 的选中块/稀疏 attention 输出做逐层 dump 对拍（可在 CPU 上缩小层数/head 或用 `SI_QSA_DENSE` 对照）。
2. 为 QSA attention 增加 GPU 内核（或先在 CPU 上做分块/并行），使 4096+ prefill 可在 MI50 上承受。
3. indexer key cache 量化与 HBM/host 分层、块异步预取，再测长上下文召回与 tok/s。
