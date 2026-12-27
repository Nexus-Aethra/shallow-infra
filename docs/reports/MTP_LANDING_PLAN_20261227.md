# MTP（blk.40 多 token 推测解码）落地设计与“本轮未实现”边界（2026-12-27）

> **【2026-12-27 晚更新：已实现并通过 greedy 逐 token 等价验证】**
> 本文件是落地**设计存档**，其下方“状态：未实现、未验证”与“本轮没有加入 MTP 前向”等表述**已过时**。
> 实现、实测接受率/调用数/耗时、快照回滚面与诚实性能结论（当前单 token kernel + 递归 GDN 下**不加速、约 2.2× 更慢**）见
> **[`MTP_IMPLEMENTATION_20261227.md`](./MTP_IMPLEMENTATION_20261227.md)**，原始证据见
> `docs/reports/assets/mtp_20261227/`。下文张量图、算法与验收计划仍可作为设计参考；验收标准 1（D=3/4、16/32 token 逐 token 一致）已达成，验收标准 2/3/5 的范围与未做项以实现报告 §3/§7 为准。

## 状态（历史）：未实现、未验证（不提交未验证代码）

本轮**没有**在 `engine/qwen4.cpp` 中加入 MTP 前向或推测解码循环，也没有任何 MTP 数值/接受率实测。原因不是遗漏，而是在剩余预算内无法诚实保证“≥3 draft 与无 MTP greedy 逐 token 一致”这一验收：

1. 当前 `Qwen4Engine::forward()` 是单体 40 层循环，**没有任何 target 状态快照/回滚基础设施**；MTP 草稿与被拒绝草稿需要回滚 40 层 KV、30 个 GDN 层的卷积/SSM 状态、10 个 QSA 层的 key/pool/选择状态、PLE 历史以及位置/计数，遗漏任一状态都会导致后续 token 分叉且难以定位。
2. `blk.40` 全套张量（含 `nextn.*`）尚未绑定，也没有 MTP 参考 dump 可做逐层数值对拍；在无法跑超长/多 token 参考的情况下，静默提交一个“看起来能跑”的 MTP 会污染已验证的 greedy 主路径。
3. 现有引擎只在 CPU 上跑 attention/GDN 等算子，MTP 额外前向会显著增加 CPU 时间，本轮没有可用于接受率/性能的可信测量窗口。

因此按“正确性优先、不虚报”的要求，本轮只交付**可执行的落地设计与验收计划**（本报告），MTP 功能标记为 **未完成**，不写入 STATE 的“已完成”清单。

## 模型侧事实（GGUF 实测，shard1 offset≈23.99GB 起）

- 共 41 个 block：trunk `blk.0..39`，MTP 为 `blk.40`。
- `blk.40` 含与 trunk 同构的 attention / MoE / hyper-connection（HC）全套张量，外加 MTP 专用：
  - `nextn.eh_proj.weight` `[4096,2048]` Q5_K（输入为 4 路 `e_norm` 各 2048 + 4 路 `h_norm` 各 2048，共 4096）；
  - `nextn.enorm.weight` `[2048]` F32；`nextn.hnorm.weight` `[8192]` F32；
  - `nextn.hc_head_down.weight` `[8192,256]` Q5_K；`nextn.hc_head_norm.weight` `[8192]` F32；`nextn.hc_head_up.weight` `[256,8192]` Q5_K。
- 参考实现：`/home/wpp/llama-src/src/models/qwen4exp.cpp`
  - `graph_mtp` 约 597–700 行（MTP 图构造、`eh_proj`/HC head、draft logits、反馈）；
  - QSA 选择 `build_qsa_sel` 约 975–1230 行（MTP 层同样是 QSA 层，需要独立 indexer/KV 状态）。
- 主输出：trunk 最终 HC 残差 `res_hc[8192]`（output HC head 之前）经 output head 出主 logits。

## 算法设计（保守：target 权威 + 草稿仅加速）

### 1. 输入与隐状态

- 每个候选位置 `t`，MTP 输入 = `eh_proj( concat( e_norm(embedding(token_t) ×4), h_norm(trunk_res_hc ×4) ) )`，投影到与 trunk 一致的流宽，再跑完整 `blk.40`（attention/MoE/HC）。
- `blk.40` 输出经 `nextn.hc_head_down/norm/up` 的 HC head 与主 `output.weight` 得到 draft logits，采样（greedy=argmax）出 `draft_{t+1}`。
- 自回归反馈：下一个 MTP 位置把“上一 MTP 的 `res_hc`”与“预测 token 的 embedding”按同样 `eh_proj` 组合送入，而不是复用 trunk 中间层。

### 2. 推测解码循环（target 权威，保证等价）

对每个主 token：

1. 用已确认的 trunk 状态（位置 `p`）跑 1 次 target `forward` 得到 `next_token` 与新的 `res_hc`（这是权威结果）。
2. 以该 `res_hc` + `next_token` 为起点，用 **MTP 私有克隆状态**连续生成 `D` 个 draft（目标 `D≥3`），每个 draft 记录：token id、MTP 各层 KV/GDN/QSA/PLE 增量、`res_hc`、位置。
3. 把 draft 序列作为候选，**逐个用 target 验证**（可一次 prefill 多个候选位置，或逐 token 前向）：
   - 从第 1 个 draft 起比较 target argmax 与 draft；遇到第一个不匹配位置 `k` 即停止；
   - 接受前 `k` 个 draft，用 target 在 `k` 处的修正 token 作为下一个权威 token；
   - 丢弃未接受 draft 对 target 状态的任何影响（target 侧只提交被接受的前缀对应的状态增量，或用快照回滚）。
4. 接受的 draft token 直接作为输出，跳过对应次数的完整 trunk 前向；未接受部分回滚。
5. 统计 `draft_proposed / draft_accepted / acceptance_rate / 每 token 前向数 / 端到端 tok/s`。

> 等价性依据：只要 target 对“已接受前缀 + 修正 token”的前向结果与无 MTP 的逐 token greedy 完全一致，草稿只决定“提前算哪些候选”，不参与最终 argmax 选择，输出就必然逐 token 相同。实现上优先采用“target 状态快照 + 提交前缀”而不是让 draft 污染权威状态。

### 3. 必须的状态快照/回滚面（当前缺失，工作量主体）

对每个可回滚点，需要深拷贝或 COW（copy-on-write）：

- **KV cache**：40 个 trunk 层 + `blk.40`（若 MTP 与 trunk 共享或独立，需按 llama.cpp 实际布局确认；Q4_K_XL 下主 KV 为 Q8，规模可观，建议分页/分块引用计数而非整段 memcpy）。
- **GDN 线性注意力**：30 个 GDN 层的卷积状态 `conv_state` 与 SSM `ssm_state`（每层多组，大小随 head_dim/state_dim）。
- **QSA**：10 个 QSA 层的 `idx_raw`（原始 key）、`idx_pools`（池化块 key）、RoPE 位置、已选块集合/计数；以及主 K/V 中被 QSA 引用的部分（若与主 KV 同存储则随 KV 回滚）。
- **PLE/临时**：PLE hash/hist、`ple_*` 工作缓冲、路由历史、`history`/`pos`/`seq_len`、`kv_len`、采样器 RNG 状态（greedy 下 RNG 不影响 argmax，但仍需保持确定性）。
- **专家槽位**：MTP 草稿前向会触发专家加载/置换，回滚时**不应回滚 GPU 槽位驻留表**（槽位是可重建缓存，不是模型状态）；只需保证槽位状态机计数/在途事件与实际拷贝一致，避免回滚后重复上传或悬垂事件。
- 建议接口：`StateSnapshot snapshot()` / `void restore(const StateSnapshot&)` / `void commitPrefix(int n)`；先在 CPU 路径用小上下文（如 ≤64 token、D=3）做正确性开发，再上 GPU。

### 4. 权重与内存

- 绑定 `blk.40` 标准 attn/moe/HC 张量与 6 个 `nextn.*` 张量（Q5_K/F32），复用 `quant.hpp` 的 Q5_K row_dot 与 `moe_forward`；MTP 专家可复用同一套 `ExpertSlotManager`（`L40` 当前按静态驻留处理，MTP 启用后应纳入同一预算或单列预算，避免与 trunk 争抢 16 GB）。
- 16 GB 预算：trunk 权重 Q4_K_XL + 主 KV Q8 + 专家槽（默认约 8 GiB 上限）已占大头；MTP 额外权重（`eh_proj/hc_head_*` 等，Q5_K 约数十 MiB 级）与 MTP 私有 KV/GDN/QSA 状态需要单独核算，可能要下调 `SI_GPU_EXPERT_CACHE_MB` 或限制 `D` 与上下文。

## 验收标准（达到才算完成）

1. **greedy 等价**：在同一 prompt（至少 `The capital of France is` 与一个长 prompt）、`D=3/4/5` 下，MTP 输出 ids 与无 MTP CPU/GPU greedy 基线**逐 token 一致**（现有 32 token 基线见 `DYNAMIC_EXPERT_CACHE_20261227.md` §3.4；建议另存 ≥128 token 基线）。
2. **接受率与性能诚实报告**：报告 `acceptance_rate`（接受 draft 数/提议数）、平均接受长度、target 前向次数下降比例、端到端 tok/s 与无 MTP 对照；短上下文接受率可能很低，不得用单次最佳数字外推。
3. **回滚正确性**：在“全部拒绝 / 部分接受 / 全部接受”三种注入场景下，回滚后继续生成与无 MTP 完全一致（可加确定性测试：用固定 logits 或强制拒绝）。
4. **资源清理**：GPU 进程退出后无 KFD、VRAM 回基线、8080 无监听；MTP 状态快照内存峰值与专家槽/显存占用纳入报告。
5. **可选**：若能临时启动 llama-server 做参考（用完即停、确认 8080 关闭、VRAM 回基线），导出 `blk.40` 中间 logits 做逐层对拍；否则必须在报告中声明“未做 llama.cpp MTP 数值对拍，仅保证 target 权威下的输出等价”。

## 本轮可复用的已就绪基础

- `engine/qsa_indexer.hpp` 的块选择与 `qwen4.cpp` 的 QSA 状态结构（MTP QSA 层可复用，需独立实例）。
- `engine/expert_slot_manager.hpp` 的槽位/置换/异步搬运（MTP 专家复用，槽位不随 token 回滚）。
- `engine/gpu_hip.cpp` 的量化 GEMV、copy-stream/event（MTP 前向可直接走同一后端）。
- Clevis RPC `step` 已支持有状态单步与自包含生成，未来可增加 `mtp_draft_tokens / acceptance_rate` 返回字段而不改 plugin.clevis 主方法集（或在 v12 扩展）。

## 建议实施顺序

1. 先在 **CPU、短上下文、D=1（仅验证 MTP 前向 logits 与 target 对齐）** 绑定 `blk.40`，用 llama.cpp 参考 dump 对拍 `eh_proj`/HC head/logits。
2. 实现 `snapshot/restore`（先只覆盖 KV+GDN+QSA+位置），做“草稿不提交”的纯验证循环，保证输出逐 token 一致。
3. 加入接受前缀提交与 `D=3`，再扩到 `D=4/5`；接入 GPU 与专家槽。
4. 性能/接受率测量、显存账、文档与报告更新、git 提交。
