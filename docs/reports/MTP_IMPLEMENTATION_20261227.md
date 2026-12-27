# MTP（blk.40 + nextn.*）多 token 推测解码：实现与实测（2026-12-27）

**状态：已实现并通过 greedy 逐 token 等价验证（D=3 16/32 token、D=4 16 token CPU；D=3 8 token GPU smoke）。**
本报告是 `MTP_LANDING_PLAN_20261227.md`（落地设计，当时标注“未实现”）的落地结果；旧文件保留为设计存档，其“未实现/未验证”声明以本报告为准。

- 代码：`engine/qwen4.hpp`、`engine/qwen4.cpp`、`engine/main.cpp`
- 原始证据：`docs/reports/assets/mtp_20261227/`（各次运行的原始 JSON、stdout、`transcript.txt`）
- 模型：`/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`（33.740 GiB 两分片）
- 主机：wpp 计算站，gfx906 / MI50 16GB，ROCm 6.3.3（`source /home/wpp/shallow-infra-p0/env.sh`）

---

## 1. 结论速览（含诚实的性能口径）

1. **功能闭环已打通**：绑定 `blk.40` 全套张量与 6 个 `nextn.*`，实现 MTP 层前向（draft logits/token）与 D≥3 的 greedy 多 token 推测解码；target 为唯一权威，MTP 用私有 QSA 状态起草，target 校验后按接受前缀提交、对被拒后缀做**快照回滚**。
2. **正确性硬验收通过**：在 prompt `The capital of France is` 上，MTP 输出 id 与文本和无 MTP greedy **逐 token 完全一致**：
   - CPU D=3：16 token、32 token 均一致；D=4：16 token 一致；
   - `--gpu`（`SI_GPU_EXPERT_CACHE=0` 隔离）D=3：8 token 一致；
   - 32 token id 与历史基线 `docs/reports/assets/` 之外的 `/tmp/cpu32.log`（同 prompt、temp=0、threads=10）完全相同。
3. **接受率（本重复型 prompt，非质量基准）**：D=3 时 16 token **10/24 = 0.417**、32 token **19/42 = 0.452**；D=4 16 token **11/28 = 0.393**。平均每轮接受约 1.25–1.57 个 draft。
4. **本轮不加速、反而更慢（如实报告，不做虚假性能宣称）**：同口径背靠背墙钟，16 token 无 MTP **10.14 s** vs MTP D=3 **22.94 s**（约 **2.26×**）；32 token **15.72 s** vs **34.38 s**（约 **2.19×**）。target 前向调用数不降反增（32 token：无 MTP 36 次 vs MTP 61 次）。**根因是当前引擎只有单 token matvec（M=1）内核，且 40 层中 30 层是必须逐 token 顺序更新状态的递归 GDN；标准推测解码依赖的“多候选一次批量验证 GEMM”在本引擎不存在**（详见 §6）。本轮交付的是**结构忠实、事务正确、可回滚的实现与接受率/调用数/耗时基线**，不是吞吐优化。
5. **清理已确认**：GPU smoke 后无 KFD 进程、VRAM 回到本机会话基线 **97,353,728 B**、8080 未监听、无残留 `shallow-infra-engine`/`clevis-host` 进程。

---

## 2. 实现内容

### 2.1 权重绑定（`Impl::bind_mtp()`）

- 绑定 `blk.40` 全套与 trunk 同构的张量：`attn_q/k/v/output`、`attn_q/k_norm`、`indexer.q/k_proj`（BF16）与 `indexer.q/k_norm`、MoE（256 专家 top8 + shared expert）、`hc_attn/hc_ffn`（norm / down_inject / up）。`blk.40` 是非递归 **QSA** 层（`recurrent_layers[40]=false`，`compress_ratios[40]=4`，`kpool=4`）。
- 绑定 6 个 MTP 专用张量：`nextn.eh_proj.weight [4096,2048]`（Q5_K）、`nextn.enorm.weight [2048]`、`nextn.hnorm.weight [8192]`、`nextn.hc_head_norm.weight [8192]`、`nextn.hc_head_down.weight [8192,256]`、`nextn.hc_head_up.weight [256,8192]`。
- 复用既有 `LayerW / HcW / QsaW / MoeW` 结构与 `matvec / hc_mix / hc_combine / qsa_forward / moe_forward / rmsnorm`，不引入新的量化或算子实现。
- 若模型缺少 `blk.40/nextn.*`，`mtp.ok=false`，`generate_greedy_mtp()` 自动回退为普通 greedy 循环（`MtpStats.enabled=0`），不影响主路径。

### 2.2 MTP 单步前向（`Impl::mtp_run(token, h_in)`）

严格按 `/home/wpp/llama-src/src/models/qwen4exp.cpp` 的 `graph_mtp`（约 597–690 行）语义：

1. `e_norm = RMSNorm(token_embd[token], nextn.enorm)`（2048）；
2. `h_norm = RMSNorm(h_in, nextn.hnorm)`，**对整个 8192 宽 HC 残差做一次 RMS**，再视为 4 个 2048 流；
3. 每流构造 `eh_in_c = concat(e_norm[2048], h_norm_c[2048])`（4096），各自过 `nextn.eh_proj [4096,2048]`，得到 4×2048 的 `res_hc[8192]`（布局与 ggml `concat(dim=0)` + `reshape [2048,4]` 一致：4 个连续 4096 块，块 c = `[e; h_c]`）；
4. 跑完整 `blk.40`：`hc_attn` mix → **QSA（MTP 私有 `QsaState`，独立 KV/indexer，位置用 `mtp_pos`）** → combine；`hc_ffn` mix → **MoE（`il=40`，自动走 CPU 专家，不进 trunk 槽位管理）** → combine；
5. `mtp_h = res_hc` 作为下一步反馈的 `h_nextn`；
6. 用 `nextn.hc_head_{norm,down,up}` 做与 trunk output head 同构的 HC head 得 2048，再用**共享的 `output.weight`** 出 draft logits。

MTP 图**不调用 `build_cvec`、无 PLE、无递归 GDN**（本模型无 cvec，`build_cvec` 为 identity，与现有引擎省略它仍逐 token 一致的事实相符）。

### 2.3 `qsa_forward` 参数化

原 `qsa_forward(L, il)` 内部固定取 `qsa_states[L.qsa_idx]` 与全局 `pos`，无法供 MTP 私有状态使用。改为：

```cpp
std::vector<float> qsa_forward(const LayerW & L, QsaState & st, int position, int il);
```

trunk 调用传 `qsa_states[L.qsa_idx], pos`；MTP 传 `mtp_qsa, mtp_pos`。函数体内 RoPE、KV 同步校验、`n=position+1`、indexer 池化/选择全部改用传入的 `position`/`st`。trunk 数值路径不变（仅参数化，编译无警告，32 token 基线复跑一致）。

### 2.4 trunk 宽残差历史 `trunk_res_hist`

在 `forward()` 层循环结束、output HC head 之前，把 8192 宽 `res`（即 llama.cpp 的 `t_h_nextn = res_hc` 来源）按处理位置保存一份。它有两个用途：

- MTP 前缀播种时，为每个已处理 token 提供其 **trunk 残差 h**（`graph_mtp` 前缀 prefill 用 target `h_nextn`）；
- 边界 MTP 调用使用最后一个已处理 token 的 trunk 残差。

`reset_state()` 与 target 快照都会清空/回滚该历史。

### 2.5 Target 快照 / 恢复（`TargetSnapshot`）

` snapshot_target() / restore_target()` 深拷贝并恢复权威 target 的全部可变状态：

- `gdn_states`（30 个 GDN 层的 `conv_hist` + `ssm`）；
- `qsa_states`（10 个 QSA 层的 `k_cache/v_cache`、`idx_raw/idx_pools` 与全部计数）；
- `ple_hist`、`history`、`logits`、`pos`、`trunk_res_hist`。

**刻意不快照专家槽 `expert_mgr` / `slot_dev` / copy event / MRU 预测器**：它们是可重建的 GPU 驻留/搬运缓存，不是模型状态，且槽位 GEMV 与 CPU 回退数值等价；回滚 token 状态不应让槽位状态机产生悬垂事件或重复上传。CPU 路径 `expert_mgr=nullptr`，是本轮正确性主验证路径。

### 2.6 MTP 私有 QSA 缓存与前缀播种（`mtp_seed_to`）

- `mtp_qsa` 是独立 `QsaState`，`mtp_pos` 为其 KV 单元格数/下一位置，**不进 target 快照**（draft 私有）。
- 每轮起草前把 MTP 缓存对齐到“除最后一个已处理 token 外的前缀”长度 `pos-1`：
  - 若 `mtp_pos > target_len`（上一轮草稿后缀在拒绝后残留），按 `kv_dim = n_kv_heads*head_dim = 512`、`idim = indexer_head_dim = 128`、`kpool=4` 截断 `k/v/idx_raw/idx_pools`（`idx_pools` 长度 `floor(L/kp)`）；
  - 若不足，则用 `history[i] + trunk_res_hist[i]` 重放 `mtp_run` 补齐缺失前缀（首次为 prompt 前缀，实测 `seed_forwards=4`，之后多为纯截断、无重放）。
- 随后边界调用处理最后一个已处理 token（位置 `pos-1`，喂 trunk 残差），再进入自回归 draft 链。

### 2.7 事务式推测解码循环（`generate_greedy_mtp`）

每轮（`D` 个 draft，greedy）：

1. `y0 = argmax(target.logits)`（权威首个 token）。
2. 对齐 MTP 缓存到 `pos-1`；边界 `mtp_run(history.back(), trunk_res_hist.back())` 得到 `m0`（诊断用，不参与输出）；随后：
   - 喂 `y0` + 上一步 `mtp_h` → `d1`；
   - 喂 `d1` + 反馈 `mtp_h` → `d2`；…… 共 **D 次** draft 调用，得到 `d1..dD`。
3. **事务式 target 校验（over-feed + 快照）**：依次喂候选 `f0=y0, f1=d1, …, f_{D-1}=d_{D-1}`，每次 feed 前存快照 `S_0..S_{D-1}`，记录 `o1..oD = argmax(target.logits)`。
4. 求连续匹配长度 `a`（`o_j == d_j` 的前缀，`0≤a≤D`）。
5. 提交/回滚：
   - `a < D`：`restore_target(S_a)`，丢弃 `d_a` 之后（含首个失配位置）的全部 over-feed 副作用；
   - `a == D`：保留当前状态（已喂 `y0,d1..d_{D-1}`）。
6. 对恢复点/当前 logits 的 `pending`（`a=0` 时为 `y0`，否则为 `d_a`）再做**一次权威 commit feed**，使 target 状态恰好处理完本轮发射块 `[y0,d1..d_a]`，并给出下一轮 logits；`out` 追加该块。
7. 遇 EOS 截断；`max_tokens` 后返回（最后一轮会整块提交，可能多处理至多 `D+1` 个 token，返回前 `resize(max_tokens)`，引擎随即丢弃，见 §7 局限）。

**等价性论证**：所有输出 token 都来自 target 的 argmax；MTP draft 只决定“提前喂哪些候选”，从不直接写入 `out`。回滚把 target 状态恢复到接受前缀边界，commit feed 与无 MTP 逐 token 循环喂入的 token 序列相同，因此后续 logits/状态与基线逐 token 一致。实测 id/文本完全相同是该论证的经验确认。

### 2.8 CLI / API

- 新增引擎公共方法（`engine/qwen4.hpp`）：
  ```cpp
  struct MtpStats { int enabled,draft_d,rounds;
      uint64_t drafts_proposed,drafts_accepted,mtp_forwards,target_forwards,seed_forwards;
      double acceptance_rate,total_ms,mtp_ms,target_ms; int final_pos; };
  std::vector<int> generate_greedy_mtp(const std::vector<int>& prompt_ids,
                                        int max_tokens, int draft_d,
                                        MtpStats* stats = nullptr);
  ```
- `main.cpp` 新增 `--mtp D`（强制 greedy；`temp>0` 不用于 MTP 路径）与 `--mtp-stats-out FILE`；stdout 打印解码文本，stderr 打印稳定的 `[mtp] ids:` 行与 `[mtp] stats {...}` JSON（含 `mtp/expert/qsa`）。
- 示例：
  ```bash
  cd /home/wpp/shallow-infra
  source /home/wpp/shallow-infra-p0/env.sh
  ./build/shallow-infra-engine \
    --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL \
    --prompt "The capital of France is" --max-tokens 32 --threads 10 \
    --mtp 3 --mtp-stats-out /tmp/mtp_d3_32.json
  ```

---

## 3. 实测数据（CPU，threads=10，temp=0，同 prompt；原始 JSON 见 assets）

Prompt 编码为 **5** 个 token；下表“target 调用数”是 `forward()` 调用次数（含被快照回滚的 over-feed 与 commit），“final_pos”是回滚后净提交位置。

| 运行 | 生成 token | D | 轮数 | proposed | accepted | 接受率 | MTP fwd | target fwd | seed fwd | MTP ms | target ms | total ms | 墙钟(s) | final_pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 无 MTP 基线 | 16 | – | – | – | – | – | 0 | 20 | 0 | – | – | 9,991.8（engine total） | 10.14 | 20 |
| MTP | 16 | 3 | 8 | 24 | 10 | **0.4167** | 32 | 37 | 4 | 4,170.1 | 17,741.6 | 22,525.0 | 22.94 | 23 |
| 无 MTP 基线 | 32 | – | – | – | – | – | 0 | 36 | 0 | – | – | 15,556.7（engine total） | 15.72 | 36 |
| MTP | 32 | 3 | 14 | 42 | 19 | **0.4524** | 56 | 61 | 4 | 6,387.4 | 26,678.5 | 33,981.9 | 34.38 | 38 |
| MTP | 16 | 4 | 7 | 28 | 11 | 0.3929 | 35 | 40 | 4 | 4,183.4 | 17,965.9 | 22,852.0 | 23.28 | 23 |
| MTP `--gpu` smoke（专家槽关） | 8 | 3 | 4 | 12 | 4 | 0.3333 | 16 | 21 | 4 | 355.1 | 4,983.2 | 5,730.4 | 7.32 | 13 |
| MTP 分支覆盖 | 16 | 1 | 10 | 10 | 7 | 0.7000 | 20 | 25 | 4 | 3,441.3 | 14,508.4 | 18,226.7 | – | 22 |

说明：

- 无 MTP 基线的 target 次数 = 5 prefill + 生成循环次数（最后一个生成 token 不再 feed）：16 token 为 5+15=20，32 token 为 5+31=36。
- MTP 每轮固定 `D` 次校验 feed + 1 次 commit feed（D=3 为 4 次），故 32 token：5 + 14×4 = 61；`seed_forwards=4` 仅来自首轮 prompt 前缀重播，后续轮次只截断不重播。
- `final_pos` 比 `max_tokens` 略大（23 vs 16、38 vs 32）是“最后一轮整块提交、返回前截断”的尾部 overshoot（最多 D+1 个 token），不影响返回 id；引擎进程随即退出。
- **QSA 回滚旁证**：32 token MTP 的 trunk `qsa.queries=380 = 38（净提交位置）× 10 个 QSA 层`，说明被回滚的 over-feed 所增加的 QSA 计数/状态也随快照恢复。
- 墙钟为 `date +%s.%N` 整进程口径；`total_ms` 为引擎内 `generate_greedy_mtp` 计时（不含模型加载/分词），两者口径不同，勿混算。GPU smoke 的 `mtp_ms` 异常低是短运行 + 页缓存预热 + 专家槽关闭所致，**不作为性能结论**；且 `blk.40.*` 不上传 GPU（`init_gpu` 显式 `continue`），MTP 计算本身仍在 CPU。
- “接受率”按**连续前缀接受的 draft 数 / 提议 draft 数**定义（标准投机解码口径：首个失配位置之后的草稿不计入接受），因此 D 越大、前缀越长，该比值通常越低；D=1 时退化为首个 draft 命中率（16 token 为 7/10=0.70）。D=1 运行同时覆盖了 `a==D`（全接受、不恢复，7 轮）与 `a<D`（快照恢复，3 轮）两条分支，输出仍逐 token 一致。

### 逐 token 对拍（32 token，MTP D=3 == 无 MTP == 历史 CPU32 基线）

```
11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338
369 524 6924 13 271 1919 369 264 2610 19214 37557 13 1049 10695 279 1304
```

解码文本（两边 `diff` 为空）：

```
 Paris. The capital of France is not London. Therefore, the capital of France is not London.

This is a valid logical deduction. It follows the form
```

---

## 4. 快照/回滚面与状态一致性

- **已覆盖（target 权威状态）**：30 个 GDN 层 conv/SSM、10 个 QSA 层 K/V + indexer raw/pool + 计数、PLE hist、`history`、`pos`、`logits`、`trunk_res_hist`。
- **不覆盖（可重建缓存）**：GPU 专家槽驻留表、copy event、MRU/预测器。理由见 §2.5；CPU 主验证路径无专家槽。
- **MTP 私有状态不进 target 快照**：`mtp_qsa / mtp_pos / mtp_h / mtp_logits` 由草稿链自行管理；拒绝后通过 `mtp_seed_to()` 截断到新的提交前缀并在边界调用时重建，与 target 回滚解耦。
- 回滚是**深拷贝**（短上下文成本可忽略，32 token 下每轮 D 份快照）；这不是为 400K 上下文设计的 COW/分页快照（见 §7）。

---

## 5. 与 llama.cpp 参考的对应关系（只读参考，未改动 `/home/wpp/llama-src`）

- `src/models/qwen4exp.cpp` `graph_mtp`（约 597–690 行）：`h_norm` 对 8192 一次 RMS → reshape `[2048,4]`；`e_norm` repeat 4 流；`eh_in=concat(e,h)` 后 `eh_proj` 每流 matvec；完整 `blk.40`（HC-attn/QSA + HC-FFN/MoE）；`t_h_nextn=res_hc` 反馈；`nextn.hc_head_*` + 共享 `output.weight` 出 draft logits。
- trunk 侧 `t_h_nextn = res_hc`（约 572–575 行，output HC head 之前）对应本实现 `trunk_res_hist`。
- QSA 选择/索引器复用 `qsa_indexer.hpp` 与 `qsa_forward`，MTP 层 `kpool=4`、indexer 4 头×128、`top_k=2048`，短上下文 `n≤2048` 时选择等价 dense 全选。
- 未启动/未依赖 llama-server；**未做 MTP 逐层 logits dump 数值对拍**（无现成 MTP 参考 dump，且按用户要求不常开 llama-server）。正确性以“target 权威 + 输出 id 逐 token 一致”为硬验收。

---

## 6. 为什么本轮不加速（工程结论，避免误读）

1. **没有批量验证内核**：标准投机解码的加速来自把 D 个候选 token 一次性喂给 target，用一次 `M=D` 的批量 GEMM 验证；本引擎只有 `M=1` 的 `matvec`（量化 GEMV），验证阶段是 D 次完整 40 层 `forward()`，计算量随 D 线性增长。
2. **GDN 递归层是顺序地板**：40 层中 30 层是 GDN（conv + SSM delta-rule 状态），接受 token 也必须按位置顺序更新状态，无法像纯注意力那样对候选位置并行；即使补齐批量 attention/FFN GEMM，这 30 层仍需顺序推进。
3. **MTP 草稿是纯增量开销**：本轮额外执行 56 次 `blk.40` 前向（32 token D=3）与前缀播种，且 `blk.40` 权重当前在 CPU（`init_gpu` 跳过 `blk.40.*`）。
4. **事务式 over-feed + 回滚有重复计算**：被拒后缀的校验 feed 与 commit 边界 feed 会重复执行（计入 `target_forwards`），这是“先整段验证再恢复前缀”的直接成本；它换来了清晰、可证明正确的回滚语义。

**真正获得加速的前置工作（后续 P1/P2）**：① 多 token 批量 prefill/verify 内核（候选块 GEMM，含 QSA/FFN/HC）并在 GPU 上执行；② 评估 GDN 顺序状态更新的批量/融合内核或 MTP 专用核；③ 将 `blk.40` 非专家权重与 MTP QSA 缓存纳入 GPU/显存预算；④ 用真实 CPU 预测 sidecar / 更长、更非重复的 prompt 评估接受率与端到端 tok/s；⑤ 若需要，再做 llama.cpp MTP 逐层 logits 对拍校准 draft 数值。

---

## 7. 局限与未验证项（诚实清单）

- **仅 greedy（temp=0）、单序列、短上下文**（实测净位置 ≤38）；未实现采样/RNG 投机，未测长上下文下 MTP QSA 稀疏选择（短上下文 indexer 走 dense 全选）。
- **接受率不可外推**：测试 prompt 高度重复（“capital of France” 循环），0.33–0.45 的接受率是该 prompt + 本自洽 MTP 缓存实现下的结果，不是通用质量/速度指标；未做跨 prompt 统计。
- **未做 draft logits 逐层数值对拍**；MTP 前缀播种按 `graph_mtp` 语义用 trunk 残差自洽重放，可能与 llama.cpp 运行时 MTP 缓存的具体提交/截断时机存在细节差异（不影响 target 权威下的输出等价，但可能影响接受率）。
- **Clevis RPC 未暴露 MTP**：本轮仅引擎 C++ API + CLI；`plugins/shallow-infra-qwen4-core` 的 RPC 方法集与 descriptor 不变（插件已用新 `qwen4.cpp` 重新编译通过，仅两个 C 入口符号，`.so` 被 gitignore）。后续可在 v11 方法集内增加 `mtp_draft_tokens / acceptance_rate / mtp_forwards` 字段（需与 Clevis 统一 C++ 入口模板对齐，等待 Clevis 侧通知，本轮不改 `/home/wpp/nexus/clevis`）。
- **GPU + 动态专家槽缓存 + MTP 组合未做 E2E**：GPU smoke 显式 `SI_GPU_EXPERT_CACHE=0`；快照有意不回滚专家槽状态机，槽位簿记在“over-feed 回滚”轨迹下未做压力测试（数值上槽位 GEMV 与 CPU 回退等价，A3 已单独验证槽位缓存正确性）。
- **快照内存/扩展性**：每候选深拷贝整份 GDN/QSA/history/res_hist，短上下文可忽略；400K 上下文需改为 COW 或分页快照（与 KV 分页/NexusDB 路线合并），MTP 私有 QSA KV/indexer 也需单独显存/内存预算。
- **尾部 overshoot**：最后一轮整块提交后再截断到 `max_tokens`，会多处理至多 D+1 token（CLI 进程随即退出，无状态泄漏到后续请求；若未来接入常驻 RPC，需要改成“按剩余预算裁剪块并只提交到预算边界”）。
- 性能数字为主机功能实测，非优化基准；冷/热页缓存、CPU 调频与后台负载会影响毫秒数，已在表中区分墙钟与引擎内计时。

---

## 8. 复现命令与清理

```bash
cd /home/wpp/shallow-infra
source /home/wpp/shallow-infra-p0/env.sh
bash engine/build_engine.sh
M=/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL
# 无 MTP 基线
./build/shallow-infra-engine --model-dir $M --prompt "The capital of France is" \
  --max-tokens 32 --threads 10 --verbose
# MTP D=3
./build/shallow-infra-engine --model-dir $M --prompt "The capital of France is" \
  --max-tokens 32 --threads 10 --mtp 3 --mtp-stats-out /tmp/mtp_d3_32.json
# D=4 / GPU smoke（专家槽关闭以隔离）
./build/shallow-infra-engine --model-dir $M --prompt "The capital of France is" \
  --max-tokens 16 --threads 10 --mtp 4 --mtp-stats-out /tmp/mtp_d4_16.json
SI_GPU_EXPERT_CACHE=0 ./build/shallow-infra-engine --gpu --model-dir $M \
  --prompt "The capital of France is" --max-tokens 8 --threads 10 --mtp 3
```

清理/核对（测试后实测）：

```bash
pgrep -x shallow-infra-engine || echo "no engine"
rocm-smi --showpids                 # No KFD PIDs currently running
rocm-smi --showmeminfo vram         # VRAM Total Used Memory (B): 97353728
ss -ltnp | grep :8080 || echo "8080 not listening"
```

`docs/SSH.md`、`build/`、`target/`、`*.so`、`*.o`、`*.pid` 均未纳入提交；`docs/reports/assets/mtp_20261227/` 仅为文本/JSON 证据。
