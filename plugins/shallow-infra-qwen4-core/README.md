# shallow-infra-qwen4-core

Clevis 原型插件：为 Qwen4-35B-A3B（`qwen4exp`，30 GDN 线性层 + 10 QSA 块稀疏全注意力层 + L40 MTP + 41 层 MoE）提供：

- 按参数类型/位置管理的参数目录与专家槽状态机（L0–L39 10,240 个路由专家常驻宿主 RAM，GPU 默认 40×138=5,520 槽，L40 静态驻留）；
- 页式 KV（16-token/32 KiB/层）与 30 层 GDN 状态（2 MiB/层/序列，FP32 recurrent）管理器，支持序列 step commit/abort 与 MTP tentative reserve/commit/rollback；
- 逐 step 专家 pin/prefetch 调度、当前与下一轮预测重合统计、最小置换保护；
- 面向 gfx906 HIP helper 的执行计划生成与 dry-run 校验（当前不提交到 GPU kernel）。

服务路径：`/shallow-infra/qwen4-core`。当前是核心逻辑的 Clevis 集成/验证壳，最终核心将下沉为嵌入式库 + gfx906 原生执行器；接口与设计说明见仓库 `docs/QWEN4_HIP_BACKEND_ANALYSIS.md`。

## 构建与测试

```bash
cd /home/wpp/shallow-infra/plugins/shallow-infra-qwen4-core
# 计算站在线环境若默认 crates 源不可达，用临时 TUNA 源覆盖
cargo --config 'source.crates-io.replace-with="tuna-sparse"' test --release --offline
cargo --config 'source.crates-io.replace-with="tuna-sparse"' build --release --offline
```

产物：`target/release/libclevis_shallow_infra_qwen4_core.so`。若修改了 RPC 定义，先在插件目录执行：

```bash
/home/wpp/shallow-infra-runtime/clevis/bin/clevis rpc generate .
/home/wpp/shallow-infra-runtime/clevis/bin/clevis rpc check .
```

## 安装到计算站 Clevis runtime

```bash
RT=/home/wpp/shallow-infra-runtime/clevis
mkdir -p "$RT/plugins/shallow-infra/qwen4-core"
cp plugin.clevis "$RT/plugins/shallow-infra/qwen4-core/plugin.clevis"
cp target/release/libclevis_shallow_infra_qwen4_core.so "$RT/plugins/shallow-infra/qwen4-core/"
# 确保该目录只有这一个 .so
# 重启 host（run_host.sh 会 source /home/wpp/shallow-infra-p0/env.sh 并配置 HIP helper 路径）
if [[ -f "$RT/host.pid" ]] && kill -0 "$(cat "$RT/host.pid")" 2>/dev/null; then kill "$(cat "$RT/host.pid")"; fi
nohup "$RT/run_host.sh" > "$RT/host.log" 2>&1 & echo $! > "$RT/host.pid"
sleep 2
"$RT/bin/clevis" plugin status --socket "$RT/control.sock"
"$RT/bin/clevis" grant cli /shallow-infra/qwen4-core --socket "$RT/control.sock"
```

## 调用示例

```bash
RT=/home/wpp/shallow-infra-runtime/clevis
CALL="$RT/bin/clevis"
SOCK="$RT/control.sock"

$CALL call /shallow-infra/qwen4-core info --payload '{}' --as cli --socket "$SOCK"

# 一步调度：current 专家 demand pin + next_predicted 异步预取；返回 41 层计划和 dry-run HIP receipt
$CALL call /shallow-infra/qwen4-core step --as cli --socket "$SOCK" --payload '{
  "seq_id": 1, "tokens": 1, "tag": "demo",
  "current_experts": {"0": [1,2,3,4,5,6,7,8], "3": [10,11,12,13,14,15,16,17], "40": [1,2]},
  "next_predicted": {"0": [3,4,5,6,7,8,9,10], "3": [11,12,13,14,15,16,17,18], "40": [2,3]}
}'

# MTP tentative KV/SSM 预留、回滚
$CALL call /shallow-infra/qwen4-core kv_tentative --as cli --socket "$SOCK" --payload '{"seq_id":1,"op":"reserve","k":3}'
$CALL call /shallow-infra/qwen4-core kv_tentative --as cli --socket "$SOCK" --payload '{"seq_id":1,"op":"rollback"}'

# Nexus 全量映射宿主层（只读全文件 mmap），以及显式异步上传事件完成
$CALL call /shallow-infra/qwen4-core nexus_map_attach --as cli --socket "$SOCK" \
  --payload '{"path":"/path/to/expert_manifest_blob.bin"}'
$CALL call /shallow-infra/qwen4-core upload_complete --as cli --socket "$SOCK" --payload '{}'
$CALL call /shallow-infra/qwen4-core nexus_map_detach --as cli --socket "$SOCK"

# 真实 gfx906 探针（会加载 HIP runtime；执行后建议停 host 释放显存）
$CALL call /shallow-infra/qwen4-core hip_info --as cli --socket "$SOCK" \
  --payload '{"lib_path":"/home/wpp/shallow-infra-runtime/hip-gfx906/libshallow_infra_hip_gfx906.so"}'
```

## 当前状态与限制

- 23 个单元测试通过（`qwen4`/`param`/`kv`/`nexus_map`/`hip_bridge`/`scheduler`）。
- 计算站 Clevis 端到端已验证 `info`、`step`（41 层计划、专家 demand/prefetch、KV/SSM metadata）、`kv_tentative` reserve/rollback、`hip_info`（AMD Radeon Pro VII，gfx906，warp 64，60 CU）。
- `step` 目前只生成并校验 HIP 执行计划（`execution_mode=plan_validated_not_submitted_to_gpu`）；**没有真实 Qwen4 数值 kernel 执行、权重 HBM 分配或 PCIe 搬运**（gfx906 原生执行器 ABI 与双线预取已在 `backend-hip-gfx906.executor_selftest` 验证，逐层计划接入待下一步）。
- 专家参数管理器现已支持双线异步预取：`end_step` 不自动把在途 `Loading` 槽提升为 `Ready`，需 `upload_complete` 单事件/全部完成；若在途 prefetch 被下一步 demand 命中，会复用已有事件并加入该层 `KernelGroup.depends_on_events`。`nexus_map_attach` 可把 host 参数层切到只读全文件 `mmap`（`host_tier_mapping=nexus_full_mapped`），H2D 计划源切换为 `nexus.fullmap.expert.*`。
- 尚未实现：类 SGLang 前缀树 KV 共享、KV LRU/offload、NexusDB 逻辑页接入、专家预测器 sidecar 通信、conv/hyper/indexer state 精确字节布局、host pinned staging（受 8 MiB memlock 限制）。
- 测试完请停止 Clevis host，确认 `rocm-smi --showpids` 无残留；`hip_info` 触发过 HIP 初始化，host 停止后显存释放。