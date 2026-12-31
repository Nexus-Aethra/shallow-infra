# 批量 Prefill 精度问题 Handoff（2026-12-31 中断点）

> 状态：**未解决（NO-GO 延续）**。本分支仅固化已完成的并发修复与诊断工具，供后续接手者从确定的证据继续，不要重复已排除的假设。

## 1. 基线事实

| 项目 | 值 |
| --- | --- |
| 仓库 / worktree | `Nexus-Aethra/shallow-infra` / `/home/wpp/si-wt/prefill-gemm` |
| 稳定版 PR | **#55**，head `6496f58710f59fc835b3cd749f7a3eca197c3529`（本 WIP 分支不改动它） |
| 稳定版性能 | 2651 token prompt：纯 prefill 44.6–45.8s → **11.99–12.93s（~3.5–3.8×）**；折合 2K 约 9–10s；prefill 后 decode ~52.9 TPS |
| 独立审核结论 | **NO-GO**（review 6562608875）：并发竞争 + 精度不达标 + W2–W5 未覆盖新路径 |

## 2. 精度实测数字（全部为实测，非估算）

对比对象为最终 prompt token 的 248320 维 logits，余弦相似度：

| 实验 | prompt | 结果 | 结论 |
| --- | --- | --- | --- |
| A（canonical）重复跑 vs 自身 | 382 tok | **0.99988** | 基线确定性良好，可作参照 |
| B（batch）vs A | 382 tok | **0.694** | 短上下文偏差极大，可快速复现 |
| B vs A | 2651 tok | **0.89536**（审核员独立复算 0.8953596604） | 与报告一致 |
| B 关闭新 Q8 GEMM | 2651 tok | 0.8933 | **排除** Q8 GEMM 为主因 |
| B 切 PageManager 块表路径 | 2651 tok | 0.8879 | **排除** ring 数据内容为主因（竞争仍要修） |
| B 强制旧 GDN chunk 递推 | 2651 tok | 0.8924 | **排除** GDN fast kernel 为主因 |
| B 每 token MoE 池演化 | 2651 tok | 0.8807 | **未恢复**；且该诊断本身改变了时序，结论受限 |
| B 强制 dense QSA | 2651 tok | 0.8877 | **排除** indexer 选择为主因 |
| B chunk=4 | 382 tok | **0.848** | 误差随 chunk 内 token 数增大，指向跨 token 状态而非单个数学式 |
| 首个 batch token（pos17） | — | 40 层各阶段近似一致 | 批量 GEMM/GDN/QSA/HC 主公式在单 token 上正确；分叉发生在后续 token |

补充：A 自身跨进程重复也有漂移（同一 dense 配置下 A 之间 0.9753），因此**不要用不同进程的 A 结果做小数点级比较**；短 prompt 的 A/B 对照（0.694 vs A 自重复 0.99988）才是最干净的判别实验。

## 3. 本分支已完成的真实修复（与精度问题独立，建议保留）

1. **块表 pinned ring 数据竞争**（审核阻塞项 1）
   - 4 个 host slot 复用时先 `gpu_event_sync` 对应 H2D 事件再 `memcpy`；上传改用 `gpu_h2d_async_on` 记录事件；`BtRing` 析构时同步并释放全部事件。
2. **pinned host 提前释放 UAF**（审核阻塞项 2）
   - `PinnedHostBuf::~PinnedHostBuf()` 在 `unregister/free` 前 drain compute stream。
3. **MoE scratch 扩容 UAF**
   - `gpu_moe_grouped()` 在 `need > moe_scratch_cap` 需要重新分配时，先 `gpu_compute_sync` 再 free 旧 buffer（仅扩容路径，不进入热路径）。
4. **100K 显存浪费收敛**
   - `q_cells` / `q_sel` 的 `cells_stride` 从「按上下文长度 `cap_cells`」收敛到 `min(cap_cells, indexer_top_k + kpool - 1)`（kpool=4 时约 2051），dense 阶段仍满足 `position+m <= top_k_cells` 边界。
5. **诊断工具（默认关闭，零性能影响）**
   - `SI_PREFILL_DEBUG_DIR=<dir>`：导出每 token 每层 `mixa / blocka / mixf / resf / moe / shared` 到 `.bin`（canonical 侧仅 `pos <= 33`）。
   - `SI_PREFILL_GDN_CANONICAL=1`：强制跳过 GDN chunk fast kernel。

## 4. 未证实的怀疑点（接手起点，按优先级）

1. **跨 token 状态语义**：chunk 越小余弦越高，且首个 token 完全一致 → 优先核对 QSA raw_cache/pool 状态推进、`v_cache` host shadow、GDN state 在 chunk 边界的演化是否与逐 token 完全等价。
2. **MoE 专家池准入快照**：canonical 每个 token 每层 `stepModeAPool`，batch 每 chunk 共享一次快照；虽然 per-token 诊断未恢复余弦，但该诊断在 2651 token 长链上引入了额外同步，需要用短 prompt（382 token）重做同判别实验再下结论。
3. **`endStep()` 调用位置**：canonical 在整个 token 40 层结束后调用一次；batch 每层调用，可能改变槽位 READY/IN_USE 生命周期。
4. **QSA attention 的 `cells_stride` 与 kv view 绑定**：本分支已收敛 stride，需确认下游 attention 的 `cells` 读取没有隐式假设旧 stride。

## 5. 推荐接手方法（低成本）

1. 用 382-token 短 prompt + `mtokens=4`，单轮约 10s，先建立「A 自重复 0.99988」的参照。
2. 用 `SI_PREFILL_DEBUG_DIR` 只导出第 18、19 个 token 的 `resf`（残差），确认分叉出现在第几个 token；再二分到层。
3. 每次只改一个语义假设，优先在短 prompt 上验证，**不要**直接跑 2651 token（每轮 20–45s，且 A 自身有漂移，容易误判）。
4. 判定标准：短 prompt 余弦 >0.999 后再回到 2651 token 复核。

## 6. 红线

- 不 kill / SIGSTOP 游戏服务器 PID 2019、215944。
- GPU 测试一律 `flock -w 600 /home/wpp/si-wt/.gpu_test.lock`。
- 单文件 <900 行；不写死模型常量；不开 `llama-server`（结束确认 8080 未监听）。
- 合并 PR 前必须 `gh api` 核实存在首行 `GO` 且 `commit_id == head.sha` 的正式 review。

## 7. 复现命令

```bash
source /home/wpp/shallow-infra-p0/env.sh
# 正确性对拍（216 用例）与短 prompt A/B 见 /tmp/prefill_work/run_ab.py
flock -w 600 /home/wpp/si-wt/.gpu_test.lock python3 -c "import sys; sys.path.insert(0,'/tmp/prefill_work'); import run_ab; ..."
```
