# 阶段 3 架构原则与当前基线差距

- 状态：**设计稿 v1（2026-12-28）**
- 基线：`main@a1625bc`（PR #1–#5 已合并，2026-12-28；本地与 origin 一致）
- 负责人：架构文档协调线（worktree `/home/wpp/si-wt/arch-docs`，分支 `gpu/design-arch-docs`）
- 统一上下文：`/home/wpp/si-wt/design-brief/SHARED_STAGE3_ARCH_BRIEF.md`；若与旧文档冲突，以共享基线及用户澄清为准
- 替代关系：本文替代旧“async demand/P0-1”问题定义；`docs/QWEN4_HIP_BACKEND_ANALYSIS.md §2.5(6)` 与 `docs/reports/W4_EXPERT_DEVICEPLAN_CONTRACT.md` 中 demand 兜底口径为 superseded

---

## 1. 目标与非目标

### 1.1 目标（阶段 3 终态）

1. **GPU 连续执行**：一个 token 的 40 层主体在 GPU 显存内连续算完。激活、KV/GDN state、HC/PLE 残差、router top-k 结果、slot/段表/页表全部设备常驻；层与层之间不把中间量 D2H 回 host，不等 host 决策。
2. **GPU 每次只用当前显存常驻专家**：本层计算只读取当前活跃 generation 的专家段表/页表里已有的专家权重完成本层；不向 CPU 发 expert miss 请求，不等临时专家 H2D，不出现“CPU 临时搬专家补救”。
3. **CPU 只做预测与提前置换**：CPU 用预测模型基于已生成 token/历史预测下一组专家（目标 97% 命中；准确口径：predictor-fix 离线 v2 缓存回放 `unified_pred80`（H=0/B=80/thr=0.01/138 槽每层）的驻留命中率 97.10%，包含 demand 上传补齐，且 MLP recall@8=0.5371/WR@69=0.9452，非在线运行时/非质量结论；在线当前 TopKArgmax per-id 交集重叠 57.04%，两者不可混比，见 02/06）；通过 copy stream 在 GPU 当前计算窗口内异步把下一组专家段搬到非活跃显存槽位，更新 inactive generation 段表；token 边界用 event/fence 切换 active generation。
4. **双缓冲/代际隔离**：GPU 当前计算读冻结的 active generation；CPU/predictor 只写 inactive generation 的 free/可回收段或页；不淘汰 IN_USE/当前活跃保护集；切换点严格落在 token 边界。
5. **显存分层**：
   - 非专家参数固定常驻：embedding、attention/GDN/QSA 投影、HC 权重、PLE 小投影/门控/conv、router、shared expert、norm、lm_head、MTP 固定权重启动时一次性驻留 HBM，不参与分页/置换。
   - 专家参数按段置换：每层每专家 gate/up/down 连续段（或连续专家块三子段）做粗粒度 segment/slot 双缓冲，不做细粒度专家虚拟页表，不依赖硬件 GPU VMM。
   - 运行时状态软件虚拟分页：GDN state（SSM + conv history）、QSA KV cache、QSA indexer（raw cache/pools/scores/cells 等）按 per-session/layer 逻辑页→物理页映射，设备侧查表，双缓冲 generation/lease，KV 与关联 indexer 页协同生命周期/驱逐/重建。
6. **通信边界**：普通 decode 每 token 只允许必要 token 边界通信（最终 logits/token 结果；可进一步 GPU 采样只回传 token id）。目标每 token `host_syncs` 近 1（仅 token 边界），每层 `downloadSync` 归零；错误/统计设备侧累积、token 边界读取。
7. **预测驱动异步置换不是“模糊专家”**：术语不再使用“模糊专家”；不做 miss 后 CPU 补救，不做 rank9+ 替补或 skip+renorm 作为关键路径。可参考 SGLang Paged Experts 的软件 K-slot/页表 + GPU graph 内执行思路，但不依赖 CUDA、不引入 demand-miss CPU 补救。

### 1.2 非目标（阶段 3 明确不做）

- 不把“旧 demand miss 改异步”当作阶段 3 目标；旧 P0-1 方向废止（`gpu/stage3-p0-demand` 干净停在 `a1625bc`）。
- 不引入 GPU→CPU per-layer demand request-response、CPU 处理 miss、模糊专家由 CPU 补救。
- 不做非专家参数分页/置换；不做专家细粒度虚拟页表；不把硬件 GPU VMM 作为主路径（MI50/gfx906 仅做静态探测，见 §5）。
- 第一阶段不强行把全模型做成单一 mega-kernel；优先 command graph/主机预排 enqueue 整 token 内核序列 + 设备侧表查询，热点 MoE/GDN/HC 可后续 persistent/fused。
- 不改变模型数学语义/量化格式；任何精度/输出差异须单独由用户接受并记录于 06/设计日志。
- 不主动启动 llama-server（保护 GPU/机器寿命），仅可作为正确性/性能对照但默认关闭且需明确核验 :8080。

---

## 2. 架构原则（不可违背的硬约束）

### P1. 数据面设备驻留，host 只做提交与 token 边界采样
- 层间接口不得是 `std::vector<float>` 或 host copy；激活/残差/router ids/weights/slot 表/页表均为 device pointer/device 内存。
- host 侧只负责 enqueue 命令、token 边界收口与 session 控制面；绝不参与每层计算决策。

### P2. 当前计算与预测预取解耦（预测不是依赖）
- GPU 当前 token 只读取冻结 active generation 的段表/页表；CPU/predictor 只写 inactive generation。
- 预测错误不能造成当前 token 等 H2D；缺失专家按目标语义由设备侧处理（具体语义在 02/03 定义并由用户定稿），不得转化为 per-layer CPU 请求。
- 只有 token 边界执行 generation swap/fence；active 表/页在 token 计算期间不可被复用/覆盖。

### P3. 软件页表/段表模型无关、动态配置
- 内存页池/物理页分配属于独立 `shallow-infra-memory` 库（01 线 `o_000qyptXeLg` 负责），不绑 Qwen4/GPU 后端；页 class 由运行时 `StateLayout`/`ModelSpec` 计算。
- kernel/backend 读取运行时 ModelSpec/StateLayout 的 shape/stride/grid；Qwen4 仅 preset config，不写死 40 层、hidden=2048、n_experts=256 等模型几何。
- 段大小按层量化 `rows×row_bytes` 自动规划，对齐 GGUF quant block/tile 边界与 DMA 对齐；预算按剩余显存自动推导，禁止 `top_k*2` 等魔法最小默认。

### P4. fail-closed 与代际安全
- 未映射页/段返回 `-1`/错误码并 fail-closed；不得静默读脏数据或回退 CPU 计算。
- 页/段状态机（FREE/LOADING/READY/IN_USE/EVICTABLE…）只允许回收非活跃且非 IN_USE/保护集的页；CPU 不得覆盖 GPU 正在读的代际；event/lease 不泄漏。
- 所有跨流依赖用 event/fence 显式表达；禁止用 host 同步“碰巧正确”。

### P5. 同步债务可计量、单调收敛
- 每个实现 PR 必须报告 `host_syncs` 分桶、`downloadSync` 站点清单、边界数、等待/回退计数、VRAM/event 残留；任何新同步必须说明归属 reason 并给出消除计划。
- 不允许以关闭功能/省略检查伪装同步下降；质量、统计、错误码不得被静默丢弃，只能迁移到设备侧累积或 token 边界读取。

### P6. 可审计、可回退
- 各实现线独立 worktree/分支，独立审核后由 Main 合并；关键路径可阶段开关灰度，但默认目标路径必须无 demand/per-layer host 决策。
- 旧 host/CPU 路径仅保留调试/参考，不作为性能验收路径。

---

## 3. 目标执行模型（总览）

```text
GPU compute stream（连续 DAG，一个 token）:
  embedding -> [layer i:
      HC mix (device residual)
      -> GDN state 或 QSA attention（经设备页表查 KV/indexer 物理页）
      -> MoE: device router top-k -> device ExpertSegmentTable lookup -> grouped expert kernels + shared expert combine
      -> HC combine] x N_layer
    -> head / lm_head -> sampling (可选 GPU 采样只回 token id)
  - 激活固定 device scratch/ring，不回 host
  - router ids/weights 留设备；probs 可经异步 D2H ring 给 CPU predictor（只用于下一 token）
  - 错误码/计数器写入 device memory，token 边界读取/校验
  - 同 compute stream 顺序保证层间数据依赖；event/fence 管理 copy/跨流依赖

CPU predictor/prefetch（并行流，不阻塞 GPU）:
  读取已生成 token/历史（+上一 token probs 异步 ring）
    -> 97% 预测矩阵 -> 预测下一 token/窗口每层专家集合
    -> 找 inactive/free segment slots 与 state pages
    -> copy stream 异步 H2D 预取专家段/状态页
    -> 写 inactive segment/page table generation
    -> token 边界 event/fence swap active generation
    -> 不碰 active/IN_USE 槽位/页；不处理 miss；不等每层 GPU

唯一常规边界：token 边界 logits/token 回传（或 GPU sampling 只回 token id）
冷启动/长上下文页换入换出/会话恢复：异步/可重叠，不阻塞当前 active token 关键路径
```

可选实现形态（03 详述）：host 预排整 token 内核命令 batch enqueue（同一 compute stream）+ 设备侧 task/segment/page table；热点 MoE/GDN/HC 进一步 persistent/fused kernel，但避免一开始强上全模型 mega-kernel。

---

## 4. 当前基线（main@a1625bc）与逐项差距

### 4.1 已有基础（可复用，不是从零开始）

- **GPU 算子**：QSA paged attention/prefill/indexer、GDN state、PLE、MoE grouped、router top-k、HC mix/combine、MTP GPU opt-in（默认 CPU）。
- **显存/事件基础**：`memory/` 的 `VramManager`/租约/代际/residency；expert slot cache（102 槽/层、总 4080）；事件池；W7 sync pipeline；deferred eviction；动态 ModelConfig/GGUF 几何。
- **状态/KV 基础**：`engine/page_manager.hpp/cpp` 已有 per-attention-layer `PageManager`、`PageTable`（逻辑页→物理页、双缓冲设备 `bt_dev[2]`、COW tentative、LRU、`HostPageStore` cold tier）；`engine/kv_page_store.hpp` 的 `ICopyBackend`+`HostPageStore`；`engine/session_state*.cpp` 分配 GDN state 与 QSA indexer pools。
- **预测器接口骨架**：`engine/predictor_bridge.*` 已有 SPSC ring + copy stream `d2hAsync`（`submitAsync`，当前全仓零调用），以及 `TopKArgmaxPredictor` 现状实现。
- **W5 实测（20 forwards canonical）**：ids/text 零漂移；VRAM 回 90,603,520 B；cleanup events=140；decode 约 2.3–2.5 TPS。

### 4.2 关键差距与 file:line 证据（main@a1625bc）

| 域 | 当前实现/证据（file:line） | 与目标差距 |
|---|---|---|
| host 层循环 | `engine/qwen4_forward.cpp:36,68,78-94,100-132,140,148-174,195`：`trunk_res_hist`、`cur_/res/mixed_`、每层按 `dev_act` 分支调用 host 接口；token 边界 `downloadSync` | 目标无 host 循环数据接力；整个 40 层在 device scratch/ring 上连续执行 |
| HC mix/combine | `engine/qwen4_hc.cpp:64-78`（`mixed_` 总下载，keep_inject_device 时省 inject）；`:130-140` legacy combine 下载 `res`；`:143-164` `hc_combine_device` 仅部分路径；`SI_W7_DEVICE_ACT=1` 后仍下载 `mixed` 80/fwd | 目标 HC mix/combine 完全 device pointer 链，零 D2H；`inject`/`mixed`/`res` 留 device scratch |
| GDN state | `engine/qwen4_gdn.cpp:108-124`：每层 `st.ssm`/`st.conv_hist`/`out` 下载 `downloadSync`（30/fwd）；`:134-145` `sync_gdn_device_from_host` MTP 回滚镜像 | 目标 state 留 device，按 session 页表访问；禁止每层 host mirror 与回滚 upload；页换出/换入走页表 |
| QSA attention | `engine/qwen4_qsa.cpp:8-30` `ensure_qsa_device_temps` per-forward 大分配；`:137` `qsaIndexerPoolsDev`；`:266-279` 每层 `st.k_cache/v_cache` host 镜像 + `downloadSync(reqs,5)`（err/stats/K/V/out，10/fwd）；`:283-294` host 统计 | 目标 K/V/out/indexer 全 device；KV/indexer 走设备页表查物理页；错误/统计设备侧累积 token 边界读取 |
| MoE router | `engine/qwen4_moe.cpp:6-35` `moe_route_w3`：router ids/weights/probs `downloadSync(reqs,3)`（40/fwd）；`:99,112,123` host probs/predictor 提交 | 目标 router ids/weights 留设备直接喂 device segment table；probs 只经异步 D2H ring 给 CPU 预测 |
| MoE shared expert | `engine/qwen4_moe.cpp:38-70` `run_w3_shared_expert`：输出 `downloadSync`（40/fwd） | 目标 shared expert 在 device 与 routed 输出合并，不回 host |
| MoE slot/plan | `engine/qwen4_moe.cpp:142` `cache->planLayer(il, current, predicted)`；`:146-153` `setAssignmentsDevice`/`flushSlotMapAsync`/`waitComputePreferred`；`:160` `waitForCompute`；`:168` `gpu_moe_grouped`；`:221` `endStep()` | 目标无 per-layer host planLayer/slot_map 构建同步；设备侧读冻结段表；token 边界统一 drain/poll |
| demand 阻塞 | `engine/expert_slot_pool_load.cpp:113-122` async/v1 host-blocked `eventSync`；`:235-249` wait compute/fallback `eventSync`；`:296` eventSync；`engine/expert_cache.cpp:174-178,232-237` 驱逐/回收 fallback；`engine/expert_slot_map.cpp:19-65` map 忙 host sync | 旧 demand 路径与阻塞是阶段 2 过渡实现；目标路径不触发 demand，旧路径仅调试或删除；新路径不得调用 |
| PLE | `engine/qwen4_ple.cpp:43-97` `apply_ple_w3` 每层 upload emb/res + 下载 `res`/`ple_hist`（`downloadSync(reqs,2)`，1/fwd）；host apply 路径 `:99+` | 目标 PLE 小投影/门控/conv 在 device，残差链接与 hist 留 device/session 状态；仅大表 hash 可留 CPU |
| token 边界 | `engine/qwen4_forward.cpp:148-166` `hc_mix_launch` + `matvecDev` + `downloadSync(reqs,2)` 下载 logits/res（1/fwd）；`history.push_back` `:195`；`:174-180` legacy head | 目标仅 token 边界 logits/token 回传（或 GPU 采样只回 token id），其余全部设备侧 |
| 统计/错误 | `engine/qwen4_stats.cpp:28-90` host 聚合 `host_sync_reasons`、sync_pipeline counters；QSA/GDN err 当前随层下载 | 目标错误码/计数器 device memory 累积，token 边界读取一次；statsJson 可不变但计数口径升级 |
| 事件/流水线 | `qwen4_moe.cpp:149-153` `flushSlotMapAsync` 后 `waitComputePreferred`；`expert_slot_map.cpp:25,55,65` fallback `eventSync`；`expert_slot_pool_load.cpp:117,243,296` | 目标 event/fence 全程非阻塞；`wait_fallbacks=0`（当前 async demand 已实测 0，需持续保持并消除新路径 host 等待） |
| MTP GPU | `engine/qwen4_mtp_gpu.cpp:24,278,374,392,414` 同步 H2D/matvec/输出；`qwen4_mtp_gpu_qsa.cpp:49-75,187-199` 每层多次 `gpu_h2d_sync`/`gpu_compute_sync`/`gpu_d2h_sync`；`qwen4_mtp_gpu_moe.cpp:35-81` 私有 cache demand/同步 | MTP GPU 默认 opt-in；目标接入连续链/设备表，设备 checkpoint/快照回滚，私有同步链不可作为新主路径；见 03 |
| 页面基础设施 | `engine/page_manager.hpp/cpp` 已实现 per-attention-layer `PageManager`/`PageTable`/`HostPageStore`；`memory/` `VramManager`/`FixedSlot` arena lease/gen/residency | 尚未统一成模型无关 `PhysicalPagePool` + 通用 `DevicePageTable`；GDN/QSA indexer/session state 尚未全部接入页表；设备查表 kernel/生命周期协同未完成（01/05 负责） |

### 4.3 同步基线数字（证据来源：`docs/reports/W9B_REPORT_20261228.md`、W5/W7 运行统计、PR #4 C3 独立验证报告）

- main 默认 20 forward：`host_syncs=10629` → 531.45/fwd；分桶 `[other 502, chain 5640, token 20, moe_assign 0, demand 4467, ...]`；`host_boundaries=5660`（283/fwd）；`compute_waits=1600`；`wait_fallbacks=0`；`events_live=323`。
- `SI_W7_DEVICE_ACT=1`：`host_syncs=9029`（451.45/fwd）；分桶 chain 4040、demand 4467；剩余 CHAIN 202/fwd 构成：hc_mix 80 + GDN 30 + QSA 10 + router 40 + shared 40 + PLE 1 + PLE res refresh 1。
- `SI_W5_EXPERT_ASYNC_DEMAND=1`（已合并的旧过渡口径）：`host_syncs=6162`；demand 4467 归零；async 阻塞等待 428.113ms/4467 次→0；`blocking_loads 1489→0`；ids/text 逐字一致 sha16 `264a18a0c0e4c3ef`。
- 静态扫描（旧阶段 3 baseline，见 `gpu-audit` 扫描器 `engine/tests/perf/check_async_blocking.py`）：active=43 条（P0×2 / P1×21 / P2×20），净消除 ASYNC-002 evictSlot P0，剩余 P0×2 为存量 ASYNC-001；这些是**旧 demand 口径扫描**，新架构需新硬门（见 06），不能以旧扫描通过代替连续执行目标。

> 注意：async demand 把 demand syncs 归零是阶段 2 收口成果，不等于阶段 3 达标；阶段 3 目标是连 chain 202/fwd 及 host 层循环都消除，而非仅把 demand 变异步。

### 4.4 预测器现状与差距（证据：`engine/predictor_bridge.cpp`、`W9B_REPORT_20261228.md`）

- 已有 `MlpSidecarPredictor` 类骨架、SPSC ring、`submitAsync`（copy stream `d2hAsync`，line ~170-229）但**全仓零调用**；生产走 `qwen4_moe.cpp:123 submitHostProbs` + `moe_route_w3:27-33 downloadSync`。
- 默认 `TopKArgmaxPredictor`（`predictor_bridge.cpp:52-70`，k=16）实测 `compared=6080, hits=3469 ≈57.1%`，prefetch loads 2016/hits 472 → yield 23.4%，prediction_hits 6675；`MlpSidecarPredictor` 仅注释无实现；consumer 1ms 轮询；latency 未序列化。
- 关键断点 G2：预测虽然提前一 token，但 prefetch H2D 仍在消费当层 `planLayer` 才发出，提前量≈0；需要层收尾 `endStep(il)` 或 token 边界用新预测提前发下一 token 预取（02 详述）。
- 97% 预测命中口径：现有证据中 **97.10%** 是 predictor-fix 线离线 v2 缓存回放 `unified_pred80` 的**驻留命中率**（H=0、B=80、threshold=0.01、138 槽/层；demand miss 9.28/token、上传 17.36 专家/token≈34.58 MiB/token、权重损失代理 2.358%；包含 demand 上传补齐，**不是** MLP recall（recall@8=0.5371、WR@69=0.9452）、不是 MI50 运行时实测、不是 PPL/质量结论；来源 `predictor-fix/docs/STATE.md:45,75`、`ARCHITECTURE.md:40,1019,1095,2040`）；**57.04%** 是当前在线 TopKArgmax per-id 交集重叠（`predictor_bridge.cpp:407-425`），另 strict prefetch yield 472/2016=23.4%。两者不可混比；且取消 demand 补救后 97.10% 的纯预取覆盖需重新回放/实测；最终运行时目标口径（per-token/per-layer/top-k overlap/窗口）未固化，必须在 02/06 定义并按同一口径复测，禁止把 57% 现状与 97% 目标混报（06 已列为 PRED/Q3/PRED-01 待决项）。

---

## 5. 运行时状态与硬件 VMM 边界

- **状态分页归属**：01/05（`o_000qyptXeLg`）定义 `PhysicalPagePool`/`DevicePageTable` 与 GDN/QSA KV/indexer 页化；本文只约定接口边界：kernel 侧必须能在设备内存直接读页表/句柄完成访存，CPU 不参与每 token 地址翻译。
- **KV/indexer 协同**：逻辑 state chunk（按 page_tokens/compress_ratio/kpool 对齐）是协同生命周期单位，绑定 KV 与派生 indexer 页；驱逐整组/重建派生页并递增 generation；未映射 fail-closed（05 详述）。
- **硬件 VMM 探测**：已静态检查 ROCm 6.3.3 头文件 `/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3/include/hip/hip_runtime_api.h` 存在 `hipMemAddressReserve/hipMemCreate/hipMemGetAllocationGranularity/hipMemMap/hipMemSetAccess/hipMemUnmap/hipMemRelease` 与 `hipDeviceAttributeVirtualMemoryManagementSupported` 声明；MI50/gfx906 运行时支持尚未实测。设计主路径为**软件页表 + VramManager**，硬件 VMM 仅可选后背，不作为阶段 3 依赖或验收前提。

---

## 6. 失败模式与不变量（顶层层级，细节在各专题文档）

| 失败模式 | 后果 | 必须满足的不变量/防护 |
|---|---|---|
| 层间 host roundtrip 回潮 | 每层 stall、TPS 崩塌、host_syncs 反弹 | 层间只允许 device pointer；CI 静态扫描+运行时 reason 分桶双门；默认路径每层 downloadSync=0 |
| 预测预取与当前计算写同槽/同页 | 数据竞争/UAF/错误输出 | active/inactive generation 严格隔离；只回收非活跃且非 IN_USE/保护集；lease/consumer marker 保护；token 边界 fence swap |
| 预测 miss 误触发 CPU demand | 回到 demand 补救、违背用户目标 | GPU 计算路径无 host 请求/无等待；缺省语义由设备侧按既定语义处理，不调用 CPU 补救；`demand_reason` 必须=0 |
| 未映射页/段读取 | 脏数据、隐式回退 | 表项 `-1`/错误码 fail-closed；设备侧检查并置错误，token 边界报错 |
| 事件/lease 泄漏 | 长上下文/多 session 耗尽 | cleanup events 基线稳定；events_live 无增长；每 token 统计释放数；token 边界收口 |
| 设备侧错误未观测 | 静默错误输出 | 错误码/计数器 device 累积；token 边界读取并 fail-fast；不得省略 err 检查换同步下降 |
| 页表代际过期/CPU 覆盖 | 读到半更新页/旧 generation | 双缓冲表 + generation/version 校验；旧表由 consumer compute marker→copy wait 保护 |
| 冷启动/长上下文换页阻塞关键路径 | token latency 抖动 | 冷启动/换入换出异步重叠；当前 active token 不等待非必要页；容量账/驱逐策略明确 |
| MTP 私有同步链/私有 cache | 新主路径混入旧 demand/同步 | MTP 明确隔离并逐步接设备表/快照回滚；未达标前默认关闭或标记 opt-in；不计入主路径验收 |

---

## 7. 分阶段迁移计划（总体；各文档细化）

- **Phase 0（文档与基线固化，本批）**：完成 `docs/design/00-06` 与 `DESIGN_LOG.md`；旧文档 superseded 标注；确定 01/05 接口、02/03/04/06 交叉引用；不写实现。
- **Phase 1（模型无关页池/段表库 + 单测）**：落地 `PhysicalPagePool`/`DevicePageTable`/`ExpertSegmentTable` 纯库/单测（独立 worktree，不经 GPU 或仅 host-mock）；保持 legacy 行为零变化。
- **Phase 2（状态 POC 与 expert 预取 POC）**：GDN/QSA KV/indexer 接页表（01/05 POC）；CPU predictor 用异步 probs ring + 提前一 token 预取到 inactive 段；双缓冲 generation/swap 单测与端到端质量/一致性验证。
- **Phase 3（连续 GPU 执行 POC）**：消除层间 host vector/逐层 downloadSync（HC/GDN/QSA/PLE/MoE/router/shared），host 预排整 token 命令；保持 ids/text 对齐，逐域合并。
- **Phase 4（MTP/边界/性能收口）**：MTP 接设备链/快照；统计错误 token 边界；清理旧 demand 路径/开关；TPS benchmark 分阶段汇报；独立审核后由 Main 合并。

---

## 8. 开放问题（需用户/后续设计定稿）

1. **预测 miss 的精确语义**：目标禁止 CPU demand 补救；当预测集合与实际 top-k 不完全重合时，当前 token 缺失专家按何种设备侧语义处理（例如仅 partial compute/质量降级如何界定、是否允许极低概率 fallback 由 token 边界异步补，但不阻塞当前 token）？需用户明确质量容忍与指标。
2. **97% 命中口径**：per-token 全部层 top-k 交集覆盖率？per-layer 平均？窗口 lookahead？现有 57% 与目标 97% 必须统一口径后重测（见 02/06）。
3. **1 token host sync 收口形态**：保留 host 采样（lm_head logits D2H -> host sample）还是 GPU 采样只回 token id？后者需定义采样策略一致性/温度/top-p 迁移。
4. **01/05 接口定稿**：`PhysicalPagePool`/`DevicePageTable`/`ExpertSegmentTable` 字段、页 class 划分、预算公式与 `VramManager` 集成由 `o_000qyptXeLg` 输出后需与 02/03/04 对齐。
5. **质量基线/参考**：ids/text 零漂移是否在全部目标量化/页换出条件下保持；logits Δ/cosine、PPL 数据源与阈值待定。
6. **硬件 VMM**：MI50 运行时是否支持 HIP VMM 仅属可选探测，不阻塞软件页表主路径；是否需要投入实测待 Phases 2 后评估。
7. **性能目标路径**：60 TPS 是方向还是硬目标；分阶段（POC 连续链、段预取、页表）各阶段最低 TPS/延迟改善与可重复 benchmark 口径待 06 明确。