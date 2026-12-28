# 阶段 3 真异步 GPU 融合 — D 线性能门计划与候选复审规程

- 日期：2026-12-28
- 审计线：D（`gpu/gpu-audit`，worktree `/home/wpp/si-wt/gpu-audit`，只读审计 + 本线 harness/门/报告）
- 基线树：`a7c2f360285a9a3200d52290845e7614f2fe26f6`（PR#1 纯 merge，树 = `857d691`）
- harness 提交：阶段 2 末 `a1ff9f2`；本文件与阶段 3 门扩展在其后追加提交
- 上游设计稿：`/home/wpp/.local/share/doubao_cli/agent_mode/181870134038259/workspace/.sessions/38461941681990402/agents/o_000qvVYtl73/STAGE3_TRUE_ASYNC_GPU_FUSION_DESIGN_20261228.md`

> 纠偏（用户 2026-12-28）：**2.5 TPS 是假异步/宿主阻塞链造成的，不是 MI50 硬件上限，
> 不得把 2.5 TPS 当作性能目标或上限接受。** 阶段 3 的验收核心是"宿主阻塞链被拆除"
> （host sync / demand wait / eviction drain / 逐层 D2H 清零），TPS 只做对 before
> 基线的回归保护（回落 >10% FAIL），**不设任何绝对 TPS 地板**。

---

## 1. 目标与 D 线边界

1. 在 `engine/tests/perf/` 扩展 perf harness / parser / gates，新增阶段 3 验收指标与
   "仍存在宿主阻塞"的自动检测（静态检查 + 运行时 counters 双保险）。
2. **只改 D 线**：不修改 `engine/*.cpp` 主实现，不修改 A/B/C 任何 worktree，不 push、
   不 merge main。
3. 旧 w6 门、容量门、异步门**三者分开报告，阈值互不修改**；旧门与容量门的冻结阈值
   （`DEFAULT_THRESHOLDS` / `CAPACITY_DEFAULTS`）不得借阶段 3 偷改。
4. 候选（A=`gpu/sync-pipeline`、B=`gpu/w4-expert`、C=`gpu/mtp-gpu`）进入复审后，
   以**独立只读复审 + flock 串行实测 before/after 表 + GO/NO-GO + file:line 阻断缺陷**
   回报父 agent；D 线不代改候选实现。
5. 本轮（准备阶段）**不抢 GPU**：所有校准均为纯 CPU 离线重放已提交套件与静态扫描。

---

## 2. a7c2 before 清单（阶段 3 起点，全部来自已提交套件 A 的 `metrics.json`）

套件：`docs/reports/perf_runs/20261228_111957_a7c2f36_capgate/`
（3 canonical + cap_n1/8/20/32/36 + once + n36 探针；provenance 见 W10 报告）。
canonical 中位数（3 轮）：

| 指标 | a7c2 实测 | 口径/备注 |
|---|---:|---|
| decode 中位时延 | 400.0 ms/token（p95 504.6） | 15 decode forward / 轮 |
| decode TPS | **2.500 TPS** | 1000/400ms；阻塞链产物，非上限 |
| prefill 中位 | 598.1 ms/forward | 5 prefill forward |
| wall total（含加载） | 10,384 ms | `[engine] total`，main.cpp 加载前起算 |
| host_syncs 总计 | 42,589（2,129.45/fwd） | `runtime.gpu.host_syncs`，全口径含 prefill |
| host_syncs / decode-token **粗上界** | **2,839.27 / token** | 42,589/15；含 prefill，仅上界，不能当 decode 实测 |
| H2D 字节总计 | 10,093,243,208 B（9.40 GiB） | 全口径；粗上界 641.71 MiB/decode-token |
| D2H 字节总计 | 1,521,224,480 B（1.42 GiB） | 全口径 |
| demand_hits / demand_loads | 4,911 / **1,489** | 粗上界 99.27 demand loads/decode-token（设计目标 ≈10/token） |
| prefetch hits / loads / yield | 472 / 2,016 / **0.2341** | `strict-lifecycle-v2` 口径；dropped=0 |
| prediction_hits | 6,675（resident rate 0.768） | planning 漏斗，非有效预取 yield |
| evictions | 11 | 全套件 |
| events_live cleanup | 140（n1/8/20/32/36 恒定，slope 0） | 池化事件基线，W7-03 已修 |
| live_leases cleanup | 11,077（canonical）；6,012/8,820/11,680/12,737/12,764 @ n1/8/20/32/36 | 结构顶 13,224 / 硬顶 12,240 |
| memory peak（stats） | 9,798,181,836 B（9.125 GiB） | 池口径；物理 VRAM 峰 11.346 GiB（11,618.1 MiB，1Hz 探针） |
| expert H2D / device bytes | 7,308,361,728 B / 9,798,181,836 B | expert 子系统 |
| ids / text | 16 ids 固定序列；stdout sha16 `264a18a0c0e4c3ef`，3 轮一致 | 文本前缀 `" Paris. The capital of France is not London..."` |

**关键口径警告**：a7c2 stats 没有 `async` 块、没有 `host_sync_breakdown`、没有
`demand_miss_wait` / eviction drain 字段。因此任何"decode 分口径"数字在 before 树上
都不存在；门对这些行只能给 WARN/UNKNOWN，**禁止**用 total/decode_n 上界冒充达标值，
也禁止据此判 FAIL（上界高是口径问题，不是候选回归）。

### 2.1 静态扫描 before 结果（`baselines/a7c2f36_async_static.json`，冻结）

检查器 `engine/tests/perf/check_async_blocking.py` 对 a7c2 树（引擎源码 = `a7c2f36`）
的结果：**verdict=BLOCKED，63 findings = P0×3 / P1×52 / P2×8**（active=63，无 allowlist）。
冻结 JSON 的 `git_head` 为生成时 D 线 harness 提交 `7f61cdb`（该提交只改
`engine/tests/perf/` 与文档，`engine/*.cpp` 与 `a7c2f36` 逐字节相同；扫描范围排除
`engine/tests`），`git_dirty=false`；`untracked_count` 仅为构建日志与
`__pycache__` 等刻意不提交的本地产物。

P0（宿主阻塞，必须清零或走 allowlist 书面豁免）：

| 位置 | 符号 | 证据行 | 阻塞内容 |
|---|---|---|---|
| `engine/expert_slot_pool.cpp:311` | `ExpertCache::issueExpertLoad(demand=true)` | 311, 315 | demand 分支对 3 个权重矩阵 `eventSync` 后 `broker_.poll()` |
| `engine/expert_cache.cpp:116` | `evictSlot` lambda | 116, 126, 128, 129 | 驱逐时 `eventSync` 排空 compute marker、`poll`、再 `eventSync`+`poll` |
| `engine/expert_cache.cpp:144` | `ExpertCache::planLayer` demand-pin Loading 排空 | 144, 148 | **第二个 demand 阻塞点**：槽位处于 Loading 时逐层 `eventSync`+`broker_.poll()` |

P1 构成：

- ASYNC-003 逐层同步调用点 **50 个**：`qwen4_moe.cpp` 14、`qwen4_hc.cpp` 9、
  `qwen4_gdn.cpp` 10、`qwen4_qsa.cpp` 12、`qwen4_ple.cpp` 5。
  边界分布（by_boundary）：router_d2h×3、moe_compute_sync×3、shared_expert_boundary×2、
  slotmap_assign_event_sync×2、moe_h2d_sync/moe_d2h_sync/moe_activation_h2d/
  moe_output_d2h 各 1；hc h2d×4/compute×2/d2h×3；gdn h2d×6/compute×1/d2h×3；
  qsa h2d×6/compute×1/d2h×5；ple h2d×2/compute×1/d2h×2。
- ASYNC-004 ×2：`qwen4_expert_cache.cpp:18` `make_unique<TopKArgmaxPredictor>`；
  `qwen4_moe.cpp:136` 热路径 `predictor->submitHostProbs(...)`。
  （`predictor_bridge.cpp/.hpp` 的定义/声明已排除，避免误报。）

P2：ASYNC-005 `qwen4_moe.cpp:147` 逐层 `cache->poll(il)`；ASYNC-007 ×7：
`expert_slot_pool.cpp:96,332(completeSlot),338(poll),373(waitForCompute fail-closed
回退),407(flushSlotMapAsync 旧 map event 等待),468/475(ensureAssignmentCapacity
容量增长路径，注释称 prefill 批路径)。ASYNC-006（直连 HIP/CUDA 同步 API）= 0。

---

## 3. 运行时异步契约（候选埋点规范，`shallow-infra-async/v1`）

候选在 `stats.json` 顶层输出 `"async"` 对象（parser 依次回退
`runtime.async`、`runtime.gpu.async`）。**所有计数为单次进程运行的累计值；
decode 分口径字段只统计普通 decode（不含 prefill / 容量探针批）。** 缺失字段由门
判 WARN/UNKNOWN，不得用 0 冒充。

```jsonc
{
  "schema": "shallow-infra-async/v1",
  "scope": "decode",                 // "decode" | "total"；非 decode 口径必须显式声明
  "decode_tokens": 15,               // 与 stderr decode forward 数一致（= max_tokens-1 等）
  "host_syncs_total": 15,            // 本 scope 内 gpu host-visible sync 调用总数
  "host_syncs_decode": 15,           // scope=decode 时同 total；scope=total 时为 decode 子集
  "host_syncs_prefill": 0,
  "host_sync_breakdown": {           // 按 boundary 分类的调用次数（不是字节、不是毫秒）
    "logits_sample": 15,             // 唯一允许的逐 token 宿主同步：logits/sampling 边界
    "expert_demand_load": 0,         // demand miss 加载路径内的 eventSync/poll（必须 0）
    "expert_evict_slot_reuse": 0,    // evictSlot 复用槽位时的宿主排空（必须 0）
    "expert_broker_batch_poll": 1,   // token 边界批量 drainDemandLoads 的非阻塞 poll（软限）
    "layer_router_d2h": 0,
    "layer_shared_expert_d2h": 0,
    "layer_hc_d2h": 0,
    "layer_gdn_d2h": 0,
    "layer_qsa_d2h": 0,
    "layer_ple_d2h": 0,
    "layer_moe_compute_sync": 0,
    "predictor_probs_d2h": 0,        // submitHostProbs 逐层 D2H（阶段3 应消失，改 token 边界 ring）
    "slotmap_assign_sync": 0,
    "other": 0
  },
  "demand_miss": {
    "count": 150,                    // decode 期 demand miss 次数（含 warmup 前若干 token）
    "wait_ms_total": 0.1,            // demand 路径宿主等待总时长（eventSync+poll 阻塞时间）
    "wait_ms_max": 0.01,
    "steady_state_count": 0,         // warmup 结束后仍发生的阻塞 demand 次数（必须 0）
    "steady_state_wait_ms": 0.0,     // warmup 后阻塞等待总时长
    "warmup_tokens": 5,              // warmup 定义（如首批槽位填充 token 数），需在报告说明
    "async_loads": 150,              // h2dAsync + event + compute stream wait 的非阻塞加载
    "blocking_loads": 0              // 仍走宿主 eventSync/poll 的 demand 加载（稳态必须 0）
  },
  "eviction": {
    "host_drained_count": 0,         // evict 内宿主 eventSync/poll 排空次数（必须 0）
    "async_marker_count": 11,        // compute marker + copy stream wait / EVICTING 延迟回收次数
    "host_drain_wait_ms": 0.0
  },
  "h2d_bytes_decode": 0,             // decode 期 H2D 字节（不含 prefill）
  "d2h_bytes_decode": 0,             // decode 期 D2H 字节（probs/ids/weights ring 等）
  "prefetch": { "hits": 1200, "loads": 2016, "dropped": 0, "yield": 0.595, "async": true },
  "events_live_slope": 0.0,          // 每生成 token 的 cleanup events_live 斜率（可与 cap 序列互证）
  "predictor": {
    "kind": "MlpSidecar21M",         // MlpSidecar21M | TopKArgmaxPredictor | ...
    "params": 21040000,              // 21.04M int8 ≈ 21 MB CPU sidecar（或更强可验证模型）
    "probs_d2h_per_token": 0.0       // token 边界异步 D2H ring 的 probs 字节/调用；0=无逐层 D2H
  }
}
```

### 3.1 boundary 分类与门判定

parser 对 `host_sync_breakdown` 的分类（按 key 正则，兼容候选命名微调）：

- **允许类**：key 匹配 `^logits`（`logits_sample` 等）——每 token ≤1，超了 FAIL。
- **软限类**：key 匹配 `broker.*poll|batch.*poll`（token 边界批量 poll）——
  ≤2 次/token，超出 WARN（批量 drain 是设计允许的冷/边界动作，但不得在
  demand/evict 循环内逐个 poll）。
- **阻塞类**：其余全部 key（含 `expert_demand_load`、`expert_evict_slot_reuse`、
  各 `layer_*_d2h`、`layer_moe_compute_sync`、`predictor_probs_d2h`、
  `slotmap_assign_sync`、`other`）——合计 **≤1 次/token**，超出 FAIL。
- 有 `host_syncs_decode` 但无 breakdown：按 decode 总数 ≤1/token 硬判，同时 WARN
  要求补 boundary 拆分。
- 两者皆无：WARN/UNKNOWN，只展示 total/decode_n **粗上界**，不得判 PASS 或 FAIL。

### 3.2 计数器实现要求（给 B/A 线的契约提示，D 线不实现）

- `host_syncs` 口径沿用 `gpu_hip.cpp:88 note_host_sync`（`:188/:194/:295/:305/:408`
  五处自增）；新增 breakdown 计数应在同一批 wrapper 调用点按调用上下文归类，
  或在调用侧用 RAII scope 累加，避免重复/遗漏。
- `demand_miss.wait_ms_*` 用单调钟测量宿主实际阻塞时长；`steady_state_*` 以
  `warmup_tokens` 为界（warmup 判定需在报告中写明，建议槽位首轮填充完成后）。
- 异步 demand：`h2dAsync` 返回 event → 槽位置 Loading → compute stream 仅
  `gpu_event_wait_compute`（设备侧等待）；`broker_.poll()` 只在 token 边界批量
  `drainDemandLoads`。eviction：compute marker + copy stream wait，或 generation
  延迟回收（EVICTING 状态），不得 `eventSync` 排空 compute_fence。
- `prefetch.yield = hits/loads` 必须与旧口径同语义（strict-lifecycle-v2），
  跨版本比较时在报告注明；`dropped` 需附原因计数（置信门/槽位满/过期）。

---

## 4. 异步门阈值表（`ASYNC_DEFAULTS`，冻结于本文件，改动需父 agent 批准）

| # | 门行 | 阈值/判定 | 级别 |
|---|---|---|---|
| 1 | 静态 P0（ASYNC-001/002）active 数 | =0；allowlist 须有 reason/owner/expires 且保留证据 | FAIL |
| 2 | 静态 P1（ASYNC-003/004） | 清单展示；需 runtime boundary 对账清零或入 allowlist | WARN |
| 3 | 静态 P2（ASYNC-005/006/007） | 清单展示；逐一确认热路径 | WARN |
| 4 | decode 阻塞类 host_syncs/token（breakdown 全口径） | ≤1.0 | FAIL |
| 5 | logits/sampling 边界 syncs/token | ≤1.0 | FAIL |
| 6 | broker 批量 poll/token | ≤2.0（软限） | WARN |
| 7 | 无 breakdown 时 decode host_syncs/token | ≤1.0（总数口径），并 WARN 补埋点 | FAIL+WARN |
| 8 | 无任何 decode 分口径 | 仅粗上界展示，UNKNOWN | WARN（不假 PASS） |
| 9 | 稳态 demand_miss 阻塞次数 | `steady_state_count = 0` | FAIL |
| 10 | 稳态 demand_miss 等待 | ≤1.0 ms/token | FAIL |
| 11 | blocking_loads（含 warmup） | 稳态为 0；非 0 单列 WARN | WARN |
| 12 | demand miss/token（预测器质量目标） | ≤15 不告警；设计目标 ≈10/token，超出 WARN | WARN |
| 13 | eviction `host_drained_count` | =0 | FAIL |
| 14 | H2D bytes/token | 同口径对 a7c2 ref 超 +15% | WARN |
| 15 | prefetch yield/hits/loads/dropped | 全量报告；dropped>0 WARN；yield 应显著高于 0.2341 | WARN |
| 16 | events_live 斜率 | 复用 cap 序列：`|slope|≤0.1/tok` 且极差 ≤2；候选自报 slope 同阈 | FAIL |
| 17 | lease 无增长/无泄漏 | 复用 `gate_capacity` 结论，不重复判定、不改其阈值 | FAIL 联动 |
| 18 | decode TPS 对 a7c2 before 基线 | 回落 >10% FAIL；**无绝对地板**；ref 缺失仅记录 | FAIL |
| 19 | ids 精确对拍 | 跨轮一致 + 等于固定 16 ids | FAIL |
| 20 | text 精确对拍 | stdout sha 跨轮一致 + 期望片段逐字命中（空白归一化） | FAIL |
| 21 | 物理 VRAM 峰值 | ≤14 GiB（1Hz 探针） | FAIL |
| 22 | 套件后 VRAM 回基线 | before→after delta ≤256 MiB（硬不变量：同套件 delta=0） | FAIL |
| 23 | 预测器形态 | 仍为 `TopKArgmaxPredictor`/逐层 probs D2H → WARN；21M MLP/异步 ring → PASS | WARN |

门总 verdict：任一 FAIL → `FAIL`（parser 退出码 2，`gate_async.exit=2`）；
无 FAIL 但有 WARN → `WARN`；全 PASS → `PASS`；埋点整体缺失时为 WARN/UNKNOWN，
**不得**出现"无 async 块却 PASS"。门行按数据存在性条件输出：a7c2 before 树
（无 async 块、无 breakdown）实际输出 17 行，缺失埋点由 WARN/UNKNOWN 占位行覆盖；
候选实现完整契约后，breakdown 子行、steady miss、eviction、预测器等行全部出现。

### 4.1 三门分离（禁止互相覆盖阈值）

| 门 | 常量/产物 | 参照基线 | 套件 rc 语义 |
|---|---|---|---|
| 旧 w6 门 | `DEFAULT_THRESHOLDS`（冻结，2026-12-28 前已存在）→ `gate_old_w6.*` | `04408ad_fresh_metrics.json` | `--capacity-gate` 模式下**隔离**：其两项容量口径预期 FAIL 不翻转套件 rc，仅独立出 `gate_old_w6.exit`；其他模式保留 parser rc |
| 容量门 | `CAPACITY_DEFAULTS`（冻结）→ `gate_capacity.*` | `a7c2f36_fresh_metrics.json` | `--capacity-gate` 模式下 FAIL→rc=2 |
| 异步门 | `ASYNC_DEFAULTS`（本文件新增）→ `gate_async.*` | `a7c2f36_stage3_async_baseline.json` | 任何模式下 FAIL→rc=2 |

离线重放验证（2026-12-28，套件 A 9 个 run 目录）：新 parser 重解析后
`gate_old_w6.json` 与已提交版本**逐字节一致**；`gate_capacity.json` 在补齐
`--vram-probe-json/--vram-delta-bytes` 后**逐字节一致**（未传探针时仅 VRAM 行
WARN，属预期）。套件 B（mtp_sweep，无 canonical 组）重解析不崩溃，异步门正常
输出 11 行并因静态 P0 判 FAIL。

---

## 5. harness 变更清单（D 线提交）

1. `engine/tests/perf/check_async_blocking.py`（新增，纯标准库只读）
   - 规则 ASYNC-001..007；注释/字符串剥离且保留行号；`--allowlist`
     （`{allow:[{rule,file,line,symbol,reason,owner,expires}]}`，rule+file+line
     或 symbol 匹配，命中保留证据）；输出 schema
     `shallow-infra-async-static/v1` JSON + Markdown；记录 git head/dirty；
     扫描 `<repo>/engine`，排除 build/tests/__pycache__/.git；扫描成功退出 0。
2. `engine/tests/perf/perf_metrics.py`
   - `extract_stats`：透传 `async` 块（顶层/`runtime.async`/`runtime.gpu.async`），
     并防御性拾取 `gpu.host_syncs_decode/h2d_bytes_decode/d2h_bytes_decode`。
   - `build_run`：新增 `async` 与 `async_derived`（decode 归一化粗上界，显式标注
     upper bound）。
   - `aggregate`：async 数值叶子通用中值化（`async_flat`，前向兼容新字段）、
     `async_strings`、`async_breakdown` 逐 boundary 中值、decode_n 与粗上界中值。
   - 新增 `ASYNC_DEFAULTS`、`run_async_check`、`_async_ref_median`；
     `render_markdown` 新增"## 8. 异步门"，原复现章顺延 §9；
     `--extract-gates` 增 `gate_async.json/md`；main 增
     `--async-check/--async-static-json/--expected-text/--async-vram-limit-gib/
     --async-tps-regress-tol`，async FAIL 退出码 2。
3. `engine/tests/perf/run_perf.sh`
   - 新参数 `--async-gate/--async-repo/--async-baseline/--async-static-json/
     --async-allowlist/--expected-text/--no-expected-text`；
   - `--async-gate` 时先跑检查器写 `$OUT_ROOT/async_static.{json,md}`（可复用
     外部 JSON），再把基线/静态/文本期望传入 parser；
   - gate exit 循环增 `gate_async`；最终 rc：引擎失败→2；capacity 模式隔离旧 w6
     但同时强制 capacity+async；async-only 模式保留 parser rc 并强制 async exit。
   - 固定期望文本片段默认 `"Paris. The capital of France is not London"`
     （`--no-expected-text` 可关），ids 默认沿用固定 16 序列。
4. `engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json`（新增）：
   canonical 中值子集 + `stage3_async_observed` 粗口径 before +
   `acceptance_targets`（含"不设绝对 TPS 地板"策略声明）。
5. `engine/tests/perf/baselines/a7c2f36_async_static.json`（新增，冻结扫描产物）。
6. `engine/tests/perf/README.md`：新增"阶段 3 异步门"章节。
7. 本报告。

不提交：`__pycache__/`、`docs/reports/assets/build_*.log`（沿用阶段 2 刻意忽略项）、
`/tmp/async_static_*.{json,md}` 等临时校准产物。

### 5.1 离线校准命令（不占 GPU）

```bash
cd /home/wpp/si-wt/gpu-audit
# 1) 静态扫描任意候选树
python3 engine/tests/perf/check_async_blocking.py --repo /home/wpp/si-wt/gpu-audit \
  --json-out /tmp/async_static.json --md-out /tmp/async_static.md
# 2) 对已提交套件 A 重放三门（纯 CPU）
SUITE=docs/reports/perf_runs/20261228_111957_a7c2f36_capgate
python3 engine/tests/perf/perf_metrics.py "$SUITE" \
  --check engine/tests/perf/baselines/04408ad_fresh_metrics.json \
  --capacity-check engine/tests/perf/baselines/a7c2f36_fresh_metrics.json \
  --vram-probe-json "$SUITE/vram_probe/vram_summary.json" --vram-delta-bytes 0 \
  --async-check engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \
  --async-static-json engine/tests/perf/baselines/a7c2f36_async_static.json \
  --expected-ids "11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338" \
  --expected-text "Paris. The capital of France is not London" \
  --out-json /tmp/agg.json --out-md /tmp/report.md
python3 engine/tests/perf/perf_metrics.py --extract-gates /tmp/agg.json --out-dir /tmp/gates
```

---

## 6. 候选复审规程（A/B/C，逐候选只读）

### 6.1 顺序与锁

1. 等待父 agent 通知后**逐候选**进行，不并行抢 GPU；GPU 命令一律经
   `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行（A/B/C 也排队）；
   探测可用 `flock -n`，拿不到锁就等待并记录，不杀其他 agent 进程。
2. 复审只读：`git -C <cand-wt> log/diff/show/grep`、Read 源码与候选报告；
   **不得**在 A/B/C worktree 内修改/提交/构建产物。
3. 实测构建隔离方式（二选一，优先 a）：
   - a) 在 D 线 worktree 内 `git worktree add --detach .review-<cand> <cand-ref>`
     （目录位于 `/home/wpp/si-wt/gpu-audit` 内，测后
     `git worktree remove --force .review-<cand>` 并 `git worktree prune`），
     在该临时 worktree 构建运行；
   - b) 经父 agent 明确同意后，把候选分支 merge 到本地 `gpu/gpu-audit`
     临时评审提交（**不 push**），测后 `git reset` 回 D 线提交。
   禁止 merge 到 main、禁止 push 任何远端。
4. 候选若改了 stats schema，必须兼容旧字段；D 线 parser 对未知字段前向兼容
   （`async_flat` 通用展开），但候选需在其报告中给出字段说明。

### 6.2 实测套件（固定负载，与 before 完全一致）

- 模型 `/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL`（2 分片 Q4_K_XL）；
  spec `configs/qwen4-35b-a3b.json`；
  `--ids 760,6511,314,9338,369 --max-tokens 16 --temp 0 --verbose --gpu --stats-out`。
- 主套件：`run_perf.sh --capacity-gate --async-gate
  --async-baseline engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json
  --expected-ids <16 ids>`（含 3 canonical + cap 序列 + n36 探针 + 静态扫描）。
- C 线 MTP 收尾另跑 `--mtp-sweep 1,2,3,4`（可同一次持锁串行，分开输出目录）；
  A 线融合内核若改变 forward 结构，仍以同一 ids/text 对拍为正确性前提。
- 每个候选至少一次完整套件；如候选声称修复某阻塞点（如 B 的 demand 异步化），
  必须有对应 `async` 埋点行 + 静态 P0 清零双重证据；只有静态清零而无 runtime
  counters（或反之）只能给 CONDITIONAL/NO-GO。
- 候选若尚未实现 `async` 契约埋点（例如 A 先做融合），异步门的 WARN/UNKNOWN 行
  照实记录，**不得**用 D 线基线 JSON 或手工填数代替候选实测。

### 6.3 before/after 表模板（每候选一张，写入复审报告并回报）

| 指标 | before a7c2f36（套件 A） | after `<cand>@<short-sha>` | Δ/判定 | 证据（run 目录/stats.json:字段/file:line） |
|---|---:|---:|---|---|
| decode TPS / ms-per-token | 2.500 / 400.0ms | 实测 | 对 before 回落 >10% FAIL；提升需与阻塞等待下降同时成立 | |
| host_syncs/token（decode，分 boundary） | 无分口径；全口径上界 2839.3 | 实测 breakdown | 阻塞类 ≤1；logits ≤1；broker poll 软限 | |
| demand miss count / wait ms（steady） | 未埋点；demand_loads 1489（上界 99.3/tok） | 实测 | steady count=0、≤1ms/tok；miss/tok 目标≈10 | |
| eviction host_drained / async_marker | 未埋点；evictions=11 | 实测 | drained=0 | |
| H2D / D2H bytes/token | 641.71 MiB 粗上界 / 96.0 MiB 粗上界 | 实测 decode 口径 | 同口径 +15% WARN | |
| prefetch yield/hits/loads/dropped | 0.2341 / 472 / 2016 / 0 | 实测 | yield 提升且 dropped 可解释 | |
| events_live slope / cleanup leases | 0.000 / 140；11,077 canonical | 实测 | 斜率≤0.1；容量门 PASS | |
| 静态 P0/P1/P2 | 3 / 52 / 8 | 扫描结果 | P0=0；P1 对账/allowlist | async_static.json |
| ids / text 对拍 | 固定序列 + `264a18a0c0e4c3ef` | 实测 | 必须逐字一致 | |
| VRAM 峰值 / 套件 delta | 11.346 GiB / 0 B | 实测 | ≤14 GiB；delta=0（±256MiB 门） | |
| 卫生：残留进程/KFD/:8080/VRAM 回基线 | 见 §7 | 测后只读复核 | 全绿才 GO | |

### 6.4 GO / NO-GO 判定

- **GO**：异步门 verdict ≠ FAIL（P0 清零、阻塞类 sync ≤1/token、steady wait=0、
  eviction drained=0、ids/text 精确一致、VRAM/卫生达标），容量门不回归，
  旧 w6 门差异与 before 同口径可解释；候选专项缺陷清单无阻断项。
- **CONDITIONAL GO**：仅余 WARN（埋点不全、P1 已对账但未清零、预测器质量未达
  ≈10 miss/tok 等），需父 agent 明确接受并记录 owner/后续 PR；**不得**把
  WARN 写成 PASS。
- **NO-GO**：任一 FAIL：静态 P0 仍在且无 allowlist、runtime 仍有宿主阻塞
  （含 demand/evict/逐层 sync 超阈）、ids/text 不一致、VRAM 越限或套件后不回
  基线、事件/lease 泄漏斜率为正、或存在 file:line 级正确性/生命周期阻断缺陷。
- 回报必须包含：候选 commit、测试 run 目录、三门 verdict 与 exit 文件、
  before/after 表、**阻断缺陷清单（file:line + 问题 + 复现证据）**、卫生复核
  输出、未覆盖项（如未跑长上下文/多会话，需注明）。

### 6.5 候选专项审查要点（行号为 a7c2 树约值，复审时以 `grep -n` 复核）

**A 线 `gpu/sync-pipeline`（阶段 2 收尾 + 阶段 3 P2 DeviceActivation/融合）**

- 逐层同步风暴：`qwen4_moe.cpp:20,30,35,36,38,64,65,79,81,136,147,153,156,165,175,179`
  与 hc/gdn/qsa/ple 共 50 个 ASYNC-003 调用点是否真正移除/设备化；
  重点 `:153/:156` map/assign eventSync、`:175` grouped MoE compute_sync、
  `:179` moe_out D2H。
- 历史教训（W7-01）：perf-act 参考实现曾把 host_syncs 降到约 16,558（−65%），
  但 wall 538.5→552.3 ms/token 基本不变——**sync 计数下降不等于 TPS 提升**，
  必须同时核对阻塞 wait 时间、H2D overlap 与 wall/TPS，防止"删了 sync 但串行
  等待换了个位置"。
- P2 DeviceActivation：激活张量驻留 device、token 边界才回收 host；融合内核
  （router+topk+slotmap/assign、grouped MoE gate/up/SwiGLU/down/combine、
  QSA/GDN/HC/PLE 驻留 HBM、wave64/LDS）不得改变数值结果；保持 `ModelConfig`
  动态（不得硬编码 102 槽/层数/专家数）；文件行数软目标 600 / 硬上限 900
  （阶段 3 设计稿口径，候选若超需在报告说明）；更新 `docs/SYNC_PIPELINE_DESIGN`。
- 融合后若仍有逐层 D2H（probs/ids/weights），异步门阻塞类行应 FAIL 并给
  file:line。

**B 线 `gpu/w4-expert`（真异步 demand/eviction/device plan/predictor 21M）**

- demand：`expert_slot_pool.cpp:308-322`（eventSync 首行 :311、poll :315）
  与 `expert_cache.cpp:143-149`（:144/:148）两个阻塞点都要消失；
  `h2dAsync` + 槽位 Loading + compute stream `gpu_event_wait_compute`；
  `broker_.poll()` 仅 token 边界批量 drain。
- eviction：`expert_cache.cpp:86-131` lambda（:116 fail-closed eventSync、
  :126/:129 poll、:128 eventSync）替换为 compute marker + copy stream wait /
  EVICTING generation 延迟回收；注意 fail-closed 语义不能丢（event wait 失败
  必须拒绝让 compute 读未完成 H2D，参考 `expert_slot_pool.cpp:365-380`
  waitForCompute 回退）。
- device-side planning：host top-k ids 逐层消费（qwen4_moe.cpp:35-38 D2H）
  应改为 device 侧规划；slot_map 双缓冲 generation（`flushSlotMapAsync`
  `expert_slot_pool.cpp:398` 起，:407 旧 event 等待）与 assign 容量增长路径
  （:468/:475，prefill 批）的边界要分清，decode 热路径不得触发容量增长同步。
- 预测器：`qwen4_expert_cache.cpp:18` 的 TopKArgmax 与 `predictor_bridge.*`
  的 `submitHostProbs`（热路径 qwen4_moe.cpp:136）替换为 **21.04M int8 ≈21MB
  CPU sidecar MLP**（或先上可验证更强模型并说明），probs 走 token 边界异步
  D2H ring；报告实测 yield（before 0.2341）与 miss/token（目标≈10）；
  预测只影响预取、**不影响正确性**，必须过 ids/text 对拍与 miss 后替补/丢弃
  质量对照（设计稿 §2.2 要求的替补专家 vs 丢弃方案实测质量，若 B 线覆盖需给
  表；未覆盖则标未决，不阻塞异步机制 GO 但要登记）。
- 回归 W9-01..10 与 W7-02/03/04b/c/08 修复是否保留（prefill 节流、槽位扫描、
  准入、event 生命周期、fail-closed）；`expert_slot_pool.cpp`（a7c2 656 行）
  等超 600 软目标文件需在报告说明拆分计划，硬上限 900。

**C 线 `gpu/mtp-gpu`（MTP 收尾 + 内核清单/microbench）**

- MQ（multi-query？以 C 线报告定义为准）复用 W1/W2/W3/W4 已修路径，不得另起
  私有事件/lease 副本；重点核 W7-03 event 修复是否被 MTP 私有 EC 副本继承。
- draft blk.40 私有 QSA/MoE 硬编码（`qwen4_gpu_runtime.cpp:35` 等，行号需
  grep 复核）必须改为动态 `ModelConfig`，否则换模型/配置即错。
- tentative COW 回滚语义：`page_manager.hpp:115-120,201-208`、
  `page_manager_tentative.cpp`、`session_state_tentative.cpp`——回滚后 lease/
  event/页引用必须完整归还，跨会话 sid/借用池在 embedded 前为必修（W8-02）。
- 流同步/event/fence 生命周期、VRAM lease 归属、teardown fence（W8-03）、
  可观测性（W8-04）；MTP stats schema 变化需兼容 parser（`mtp.*` 已支持，
  新字段走 `async_flat` 或显式 pick）。
- 复测 D=1..4：ids/sha 与非 MTP greedy 完全一致；阶段 2 套件 B 已记录
  D=1..4 rc0、ids/sha 一致但**无提速**，C 线收尾需解释（draft 接受率/
  target 与 mtp wall 分解），不得用异步门替代 MTP 自身正确性门。
- 文件行数硬上限（engine_runtime.cpp 约 730、expert_slot_manager.hpp 约 752、
  page_manager.cpp 约 705、expert_slot_pool.cpp 约 656，均需以候选树复核）。

---

## 7. 卫生与安全口径（每次实测前后只读复核）

1. 锁：`flock -n /home/wpp/si-wt/.gpu_test.lock` 探测；持锁命令用
   `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c '...'`，禁止并发抢 GPU。
2. 进程：`pgrep -x shallow-infra-e`（comm 截断 15 字符，**不要**用 `pgrep -af`）；
   测后必须无残留；残留只记录不擅杀（先回报父 agent）。
3. KFD：`ls /sys/class/kfd/kfd/proc` 下无新进程目录（阶段 2 基线为 0）。
4. 端口：`:8080` 空闲（`ss -ltnp | grep :8080` 或等效只读检查）；**禁止启动
   llama-server**（用户在意 MI50 寿命，非 systemd、无自启动；仅父 agent 明确
   要求的对照实验才可按需启动并在用完后停止确认）。
5. VRAM：`source /home/wpp/shallow-infra-p0/env.sh` 后 `rocm-smi --showmeminfo vram`；
   历史空闲基线 **88,506,368 B**；2026-12-28 实测稳定空闲 **90,603,520 B**
   （+2,097,152 B，无 KFD 进程，判驱动保留偏移，W10-O4 已记录）。**不为 2 MiB
   偏移杀进程或重启驱动**；硬不变量是**同一套件 before→after delta=0**（门限
   ±256 MiB），物理峰值 ≤14 GiB（before 实测峰 11.346 GiB）。
6. 不 push、不 merge main、不碰其他 worktree 与主仓；`docs/SSH.md` 绝不读取、
   复制、提交或在报告/聊天中提及。
7. 测后保留完整 run 目录（stdout/stderr/stats/manifest/vram 探针/门 JSON+MD+exit），
   提交到 `docs/reports/perf_runs/<timestamp>_<cand>_<mode>/`（与阶段 2 同惯例），
   临时脚本放 `/tmp`，不提交。

---

## 8. 已知限制与后续

- a7c2 before 树无异步埋点，异步门对 runtime 行只能 WARN；before 报告的"2839.3
  syncs/token、99.3 demand loads/token、641.71 MiB H2D/token"均为**全口径粗上界**，
  不得在候选报告中与 decode 分口径实测值直接做百分比对比（门的 H2D/TPS 回归行
  已做同口径处理：ref 缺 decode 字段时退回粗上界对粗上界并在 detail 标注）。
- 静态检查器基于语法/花括号配平与命名模式，可能漏报宏展开、间接调用与新封装
  wrapper；它是**必要非充分**证据，runtime counters + 实测 wall 才是最终判据。
  新增同步封装时需同步更新 `SYNC_CALL_RE` / 规则。
- 多会话/多请求方向（设计稿 §3 Bevy runahead/batching）、跨组 shm 与 RPC 冷路径
  不在本门 v1 范围；本门只覆盖单请求固定负载的普通 decode 热路径。
- 候选若引入新的 `async` 叶子字段，parser 通用展开自动聚合（`async_flat`），
  但门行阈值与 boundary 分类更新需走 D 线提交并在本文件记录。
