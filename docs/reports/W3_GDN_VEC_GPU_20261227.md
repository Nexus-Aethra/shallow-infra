# W3 GDN / 向量 / HC / MoE router / PLE GPU 算子报告

- 日期：2026-12-27
- 工作树：`/home/wpp/si-wt/w3`
- 分支：`gpu/w3-gdn-vec`
- 基线：`8422c38`
- 范围：GDN 融合算子、向量/HC 算子、MoE router/combine/shared expert、PLE 算子的 HIP kernel、engine wrapper、GPU oracle 测试、一键脚本与本报告。
- 提交约束：只提交到 `gpu/w3-gdn-vec`，不 push，不写主仓或其他 worktree。

---

## 1. 结论

W3 自有算子、engine wrapper 与 GPU oracle 测试已完成并在 MI50 / gfx906 上通过：

| 测试程序 | checks | failures | 数值比较最大 `max_abs` |
|---|---:|---:|---:|
| `test_gpu_vec` | 76 | 0 | `2.384186e-07` |
| `test_gpu_gdn` | 72 | 0 | `8.344650e-07` |
| `test_gpu_moe` | 38 | 0 | `2.384186e-07` |
| `test_gpu_ple` | 70 | 0 | `4.768372e-07` |
| **合计** | **256** | **0** | 所有数值用例均低于对应容差 |

最终一键脚本：

```bash
source /home/wpp/shallow-infra-p0/env.sh
cd /home/wpp/si-wt/w3
bash engine/tests/run_w3_tests.sh
```

本次最终 stdout：`/tmp/w3-run6.out`；脚本内测试日志：`/tmp/w3-tests.YGhZl0.log`。

所有生产 wrapper 均只接收 device pointer、运行时 dims/stride 和 `gpu_compute_stream(h)`，内部没有 H2D/D2H、`hipStreamSynchronize` 或 host 同步；测试边界的 upload/download/sync 只存在于 `engine/tests/`。

---

## 2. MI50 显存口径与实测

### 2.1 口径纠正

本报告及 W3 所有 buffer 预算、测试上限和验收数字统一按 **16GB 级 MI50 / 保守可用 15.493 GiB** 口径执行。设备产品系列/SKU 字符串不作为显存容量依据，本报告只采用 `rocm-smi --showmeminfo vram` 与运行时 `hipMemGetInfo` 的实测值。

代码和测试没有按任何更大的显存容量设置 buffer 上限；W3 测试全部是小 buffer，实测分配峰值远低于 4 GiB 测试约束。

### 2.2 本次实测

测试结束后在 GPU 锁内重新读取：

```text
$ rocm-smi --showmeminfo vram
GPU[0] : VRAM Total Memory (B): 17163091968
GPU[0] : VRAM Total Used Memory (B): 97353728

$ /tmp/w3_meminfo
device=0 free_bytes=17142120448 total_bytes=17163091968
free_gib=15.964844 total_gib=15.984375
```

换算：

- `17163091968 B = 15.984375 GiB` 总显存。
- `rocm-smi` 当时显示 used `97353728 B = 92.8438 MiB`。
- `hipMemGetInfo` 当时返回 free `17142120448 B = 15.964844 GiB`。
- `rocm-smi` 的 used 记账与 HIP `hipMemGetInfo` 的 free 口径不完全相同；预算仍按任务指定的保守可用 **15.493 GiB** 执行，不把瞬时 `hipMemGetInfo` free 当作可无限扩张的余量。

### 2.3 W3 测试实际分配峰值

测试进程结束前通过冻结的 `gpu_stats()` 读取：

| 测试程序 | 分配峰值 `device_bytes_peak` | 约 MiB |
|---|---:|---:|
| `test_gpu_vec` | 147,456 B | 0.141 MiB |
| `test_gpu_gdn` | 10,032,896 B | 9.568 MiB |
| `test_gpu_moe` | 540,672 B | 0.516 MiB |
| `test_gpu_ple` | 131,136 B | 0.125 MiB |

这些是测试 allocator 的累计峰值，不是整卡显存；最大项仍不到 10 MiB。

---

## 3. 交付文件与规模

W3 新增代码共 25 个文件、3154 行（不含本报告），单文件均低于 900 行硬上限；最大文件为 `engine/tests/test_gpu_gdn.cpp`（267 行）。

### 3.1 HIP kernel 与 C ABI：11 个文件，1029 行

- `plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_w3_common.h`（127）
- Vec：`gfx906_vec_abi.h`（58）、`gfx906_vec_kernels.cpp`（201）
- HC：`gfx906_hc_abi.h`（31）、`gfx906_hc_kernels.cpp`（83）
- GDN：`gfx906_gdn_abi.h`（53）、`gfx906_gdn_kernels.cpp`（153）
- MoE ops：`gfx906_moe_ops_abi.h`（43）、`gfx906_moe_ops_kernels.cpp`（163）
- PLE：`gfx906_ple_abi.h`（32）、`gfx906_ple_kernels.cpp`（85）

### 3.2 engine wrapper：8 个文件，865 行

- `engine/gpu_vec.hpp`（98）、`engine/gpu_vec.cpp`（125）
- `engine/gpu_gdn.hpp`（103）、`engine/gpu_gdn.cpp`（221）
- `engine/gpu_moe_ops.hpp`（73）、`engine/gpu_moe_ops.cpp`（105）
- `engine/gpu_ple.hpp`（55）、`engine/gpu_ple.cpp`（85）

### 3.3 测试与脚本：6 个文件，1260 行

- `engine/tests/w3_test_util.hpp`（211）
- `engine/tests/test_gpu_vec.cpp`（258）
- `engine/tests/test_gpu_gdn.cpp`（267）
- `engine/tests/test_gpu_moe.cpp`（222）
- `engine/tests/test_gpu_ple.cpp`（212）
- `engine/tests/run_w3_tests.sh`（90）

没有修改冻结的 `engine/gpu.hpp`、`engine/gpu_hip.cpp`、`gfx906_kernels.cpp`、`gfx906_executor.cpp`、`engine/qwen4.*`、`docs/STATE.md` 或其他包文件。

---

## 4. 实测微基准

以下为最终一轮（`/tmp/w3-run6.out`）数字。计时方式为：先做一次 warmup，`gpu_compute_sync()` 后循环 N 次 wrapper，再同步并按总墙钟时间除以 N；因此包含 kernel launch、多 kernel 链和少量 host enqueue 开销，不是纯设备 kernel 时长，也不能直接当作 HBM 峰值带宽。

| 基准 | 迭代数 | 平均耗时 |
|---|---:|---:|
| `rmsnorm_2048`（1×2048，共享权重） | 200 | 9.203 µs |
| `swiglu_4096` | 200 | 2.823 µs |
| `hc_mix_C4_D2048` | 200 | 4.445 µs |
| GDN step tiny：nv=8, qk=32, v=24, state=24×32, conv_k=3 | 50 | 41.287 µs |
| GDN step Qwen-style：nv=32, qk=128, v=128, state=128×128, conv_k=4 | 50 | 245.445 µs |
| MoE softmax+top-k+renorm：T=256, E=256, K=8 | 50 | 1279.996 µs |
| PLE step tiny：C=2, D=64, conv_k=3, ngram=2 | 100 | 20.699 µs |
| PLE step Qwen-style：C=4, D=256, conv_k=4, ngram=3 | 100 | 23.129 µs |

简单逐元素算子的最小读写流量估算：

- RMSNorm 2048：读 x + 读 weight + 写 y ≈ 24 KiB，约 2.67 GB/s 等价带宽；小 shape 下 launch/归约开销占主导。
- SwiGLU 4096：约 48 KiB，约 17.41 GB/s。
- HC mix C4/D2048：约 72 KiB，约 16.59 GB/s。
- Qwen-style GDN step 的 state 读+写下限为 4 MiB（2 MiB state × 2），约 17.09 GB/s；该数字未计入 q/k/v、conv、gate、gated norm 等流量。
- MoE router 的 softmax/top-k 最小流量约 0.766 MiB，约 0.627 GB/s；当前 top-k 是正确性优先的每 token 单 block/线程选择实现，瓶颈在串行比较而非 HBM 带宽。

这些数字用于 W5 判断集成后的调用链开销，不代表最终优化上限。

---

## 5. 测试覆盖与 oracle 结果

所有 oracle 均在 CPU 上按同一数学语义实现；GPU 结果通过测试边界的 `gpu_d2h_sync()` 取回后比较。整数 top-k/argmax 使用精确相等检查，tie 一律选择较小 id。

### 5.1 Vec / HC

覆盖：

- RMSNorm：共享权重、逐行权重、奇数宽度、非 2 幂维度。
- 原地 L2Norm、SwiGLU、gated RMSNorm、partial NeoX RoPE、residual add、异步 fill zero、device argmax。
- HC：`hc_norm`、`hc_prepare`（含/不含 down_inject 两种布局）、`hc_mix`、`hc_combine`。
- 合成配置：C=2/D=192/L=16；Qwen-style：C=4/D=256/L=32。

实际最大误差：`2.384186e-07`。

### 5.2 GDN

覆盖：

- beta / decay gate：`beta=sigmoid(ba)`，`decay=exp(softplus(ba_alpha+dt_bias)*ssm_a)`。
- depthwise conv1d + SiLU + 历史滑动。
- q/k 按 q/k head 分组做 L2Norm，v head 按 `hv % n_k_heads` 共享 q/k head。
- delta-rule state update 与 `attn_scale` 输出。
- gated RMSNorm：`sigmoid(z) * RMSNorm(delta_out) * ssm_norm`。
- T=1 顺序 step 与 T=4 chunk scan 对拍，包含非平凡初始 state/history。
- 合成矩形配置：nv=8、nk=4、qk=32、v=24、state=24×32、conv_k=3、group=4。
- Qwen-style 方形配置：nv=32、nk=16、qk=128、v=128、state=128×128、conv_k=4。

实际最大误差：`8.344650e-07`。T=1 step 与 T>1 chunk 的 state、history、gated 输出连续性检查通过。

修复点：

1. chunk conv 现在显式接收 `x_row_stride` 与 `out_row_stride`；T>1 时从 packed `qkvz` 行步长读取，不再把第二 token 误当作紧凑行。
2. gated RMSNorm ABI/kernel 支持 `w_row_stride`：`0` 表示所有 v-head 共享 `[v_dim]` 权重，非 0 表示 `[n_v_heads][w_row_stride]`。当前 engine step/chunk 默认使用共享 `[v_dim]`，与 `qwen4.cpp` 的 Qwen 参考路径一致。

### 5.3 MoE router / combine / shared expert

覆盖：

- stable softmax。
- 确定性 top-k、tie 小 id、选中概率 renorm、低概率 floor。
- 通用 weighted combine 的 initialize 与 accumulate 两种模式。
- shared expert gate、shared scale-add。
- 合成配置 T=5/E=12/K=3；Qwen-style T=3/E=256/K=8；另有 T=256/E=256/K=8 微基准。

实际最大误差：`2.384186e-07`。

### 5.4 PLE

覆盖：

- key/query RMSNorm。
- `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` PLE gate。
- gated value、conv 前 RMSNorm。
- depthwise conv1d + SiLU + ngram 历史滑动 + residual 更新。
- 合成配置 C=2/D=64/emb=64/conv_k=3/ngram=2；Qwen-style C=4/D=256/emb=2048/conv_k=4/ngram=3。

实际最大误差：`4.768372e-07`。

---

## 6. 测试边界拷贝与同步计数

`gpu_stats()` 的累计计数如下；这些计数包含测试初始化上传、oracle 取回、warmup/benchmark 同步，不代表生产热路径：

| 测试 | H2D bytes | D2H bytes | `host_syncs` |
|---|---:|---:|---:|
| vec | 176,876 | 42,356 | 22 |
| gdn | 4,792,736 | 4,998,784 | 8 |
| moe | 323,452 | 18,532 | 11 |
| ple | 150,272 | 80,480 | 4 |

W3 生产 wrapper 内没有 copy/sync 调用。`compute_ops=0` 是因为该统计字段只在冻结的 `gpu_matmul()` 成功路径递增；W3 设备阶段直接 launch 自己的 C ABI kernel，不能把这个 0 解释为没有 kernel launch。

---

## 7. W5 集成接口与调用顺序

### 7.1 通用规则

- engine 侧头文件：`engine/gpu_vec.hpp`、`engine/gpu_gdn.hpp`、`engine/gpu_moe_ops.hpp`、`engine/gpu_ple.hpp`。
- C ABI 头文件：`plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_*_abi.h`。
- 所有 C ABI 第一个参数是 `void * stream`；engine wrapper 内部传 `gpu_compute_stream(h)`。
- 所有指针均为 device pointer；shape/stride 由调用方从 `ModelSpec` 或运行时 buffer 布局传入。
- wrapper 异步 enqueue；同一 compute stream 上的顺序由 stream 保证，跨 stream 需使用冻结的 event 接口。

### 7.2 Vec / HC 调用顺序

普通向量算子可直接调用：

```cpp
gpu_rmsnorm_f32(h, x, w, y, rows, n, eps, w_row_stride);
gpu_l2norm_inplace_f32(h, x, rows, n, eps);
gpu_swiglu_f32(h, gate, up, out, n);
gpu_gated_rmsnorm_f32(h, x, z, w, y, heads, head_dim, eps, w_row_stride);
gpu_rope_partial_f32(h, x, pos_dev, pos_base, rows, heads, head_dim,
                     rope_dim, freq_base);
gpu_residual_add_f32(h, out, a, b, n);
gpu_fill_zero_f32(h, x, n);
gpu_argmax_f32(h, x, out_idx, rows, n);
```

HC 单 token 链：

```text
gpu_hc_norm_f32
  -> W1 gpu_matmul(down/head_down)
  -> gpu_hc_prepare_f32
  -> W1 gpu_matmul(up)
  -> gpu_hc_mix_from_gate_f32
  -> 执行 attention/GDN block
  -> gpu_hc_combine_f32
```

`gpu_hc_mix_f32()` 已把 norm、两次 matmul、prepare、mix 串起来；`gpu_hc_combine_f32()` 在 block 输出后更新 residual。

### 7.3 GDN step / chunk

先由 W1 matmul 准备投影：

```text
qkvz = qkv_gate_weight * x   // [T][gdn_qkvz_width(d)]
ba   = beta_alpha_weight * x  // [T][2*n_v_heads]
```

T=1 decode：

```cpp
gpu_gdn_step_f32(
    h, qkvz, ba, dt_bias, ssm_a, conv_w, ssm_norm,
    state, conv_hist,
    beta, decay, conv_out, delta_out, gated, d);

// 随后由 W1 gpu_matmul 做 ssm_out 投影：
// out = ssm_out_weight * gated
```

T>1 chunk / prefill：

```cpp
gpu_gdn_chunk_f32(
    h,
    qkvz, qkvz_stride,   // packed qkvz 通常传 gdn_qkvz_width(d)
    ba, ba_stride,        // packed ba 通常传 2 * n_v_heads
    dt_bias, ssm_a, conv_w, ssm_norm,
    state, conv_hist,
    beta, decay, conv_out, delta_out, gated,
    tokens, d);

// 再做 ssm_out 投影；state/conv_hist 已原地更新。
```

`gpu_gdn_forward_f32()` 是包含 qkv、ba、step/chunk、ssm_out 的完整 wrapper；但它依赖 W1 的 F32/BF16 或 `m>1` matmul 能力。当前 W1 scaffold 不支持时返回 `false`，不会 host sync。

GDN state 与 history 大小：

```text
state_elements     = n_v_heads * state_rows * state_cols
state_bytes        = state_elements * sizeof(float)
conv_hist_elements = gdn_conv_channels(d) * (conv_k - 1)
```

### 7.4 MoE router → W1 grouped GEMM → combine/shared

推荐集成顺序：

```text
gpu_moe_router_f32()
  或 W1 matmul(logits) + gpu_moe_softmax_f32() + gpu_moe_topk_renorm_f32()
        ↓
W1 gpu_moe_grouped(GpuMoeGroupedArgs)
        ↓
shared expert：gpu_moe_shared_expert_f32()
  或 gpu_moe_shared_gate_f32() + gpu_moe_shared_scale_add_f32()
```

注意：冻结的 `gpu_moe_grouped()` 契约规定它会在 entry 清零 `out` 并完成 routed experts 的 weighted combine；因此 W5 不应在 grouped 成功后再调用 `gpu_moe_weighted_combine_f32(initialize=false)` 重复累加。`gpu_moe_weighted_combine_f32()` 保留给非 grouped fallback、测试或外部已算好 `expert_down` 的路径。

如果使用 generic fallback：

```cpp
gpu_moe_weighted_combine_f32(h, out, expert_down, topk_weights,
                             tokens, top_k, hidden, /*initialize=*/true);
gpu_moe_shared_scale_add_f32(h, out, shared_down, shared_gate,
                             tokens, hidden);
```

`gpu_moe_shared_expert_f32()` 内部依次执行 gate/up matmul、SwiGLU、down matmul、shared gate 和 scale-add；`out` 必须已由 grouped 清零或由调用方初始化，因为最后一步是累加。

### 7.5 PLE

CPU 仍负责 hash 查表和行反量化，产出 f32 device `emb`。完整 device 链：

```cpp
gpu_ple_apply_f32(
    h, emb,
    key_weight, key_weight_type,
    value_weight, value_weight_type,
    ple_norm_key, ple_norm_query, ple_norm_conv, conv_w,
    hist, res,
    key, value, qnorm, gated, xnorm, conv_out, gate_vals, d);
```

当前完整 wrapper 的 key/value 投影走 `gpu_matmul()`；W1 不支持对应 F32/BF16 或 `m>1` 时返回 `false`。设备阶段也可单独调用：

```text
key/value projection
  -> key RMSNorm
  -> query RMSNorm(res)
  -> gpu_ple_gate_f32
  -> gated RMSNorm
  -> gpu_ple_conv_residual_f32（更新 hist 与 res）
```

`hist` 布局为 `[hc*hidden][(conv_k-1)*ngram]`，`res` 为 `[hc*hidden]` 并原地更新。

---

## 8. 显存/状态容量估算

W3 测试峰值已实测小于 10 MiB。生产会话状态按运行时维度计算，不能把下列 Qwen-style 数字写进通用 kernel：

- Qwen-style GDN：`32 × 128 × 128 × 4 B = 2 MiB/层` state。
- 30 个 recurrent 层约 `60 MiB` state。
- 同配置 conv channels 为 8192，`conv_k=4` 时 history 为 `8192 × 3 × 4 B = 96 KiB/层`，30 层约 `2.81 MiB`。
- 合计 GDN state + conv history 约 `62.8 MiB`，与执行计划中的量级一致；实际层数和维度必须从 `ModelSpec` 读取。

---

## 9. 与 W1 的依赖和当前能力边界

冻结的 `gpu_matmul()` 当前实现只支持：

- `m == 1` decode GEMV；
- `Q8_0 / Q4_K / Q5_K / Q6_K` 权重类型。

因此下列完整 projection wrapper 在当前 W1 scaffold 上会按设计返回 `false`：

- `gpu_gdn_forward_f32()` 的 F32/BF16 投影与 T>1 `m>1` GEMM。
- `gpu_hc_mix_f32()` 的 F32/BF16 down/up 投影。
- `gpu_moe_router_f32()` 的 F32 router 投影。
- `gpu_moe_shared_expert_f32()` 的 F32/BF16 shared expert 投影。
- `gpu_ple_apply_f32()` 的 F32/BF16 key/value 投影。

W3 已用 CPU 预计算投影或直接调用设备阶段 kernel 的方式，验证了投影之后的全部设备语义；`false` 是能力门控，不是数值 oracle 失败。

此外，冻结的 `gpu_moe_grouped()` 当前返回 `false`；W1 合入后，W5 可直接按 `GpuMoeGroupedArgs` 接入，W3 router/combine/shared 接口不需要改 ABI。

---

## 10. 已知限制与需 W5/Organizer 确认的语义

1. **GDN 矩形维度解释需确认。** 冻结的 `RecurrentSpec` 同时有一个 `head_dim` 和一个 `state_dim`，但其注释与 `conv_channels()/ssm_out_dim()` 仍以 `head_dim` 表示 v/output 宽度；Qwen 参考路径中方阵 `head_dim == state_dim == 128`，两种解释一致。W3 的 `make_gdn_dims()` 为让 tiny-synth 的 `head_dim=32, state_dim=24` 可运行，采用：
   - q/k 宽 `qk_dim = head_dim`；
   - v/output 宽 `v_dim = state_dim`；
   - state 布局 `[n_v_heads][state_rows=state_dim][state_cols=head_dim]`。

   W5 接入真实模型前，请以 GGUF 张量形状和 `qwen4.cpp` 投影宽度复核；若真实语义是 v/output 也恒为 `head_dim`、仅 state 行数为 `state_dim`，只需调整 `GdnDims` 映射，kernel ABI 已支持独立 `v_dim/state_rows/state_cols`。

2. **MoE top-k 为正确性优先实现。** 当前每 token 一个 block、单线程完成 O(K·E) 选择；T256/E256/K8 约 1.28 ms。后续可改为 warp/block 并行选择、分桶或复用 W1 router 实现，但不影响当前 tie-break 与 renorm 语义。

3. **GDN chunk scan 按 token 顺序 enqueue。** state 存在递归依赖，当前依赖同一 compute stream 的顺序执行；没有实现并行 scan 或多 stream 拆分。

4. **W3 元素算子目前为 f32。** 量化只通过 W1 的量化 `gpu_matmul` 权重路径进入；W3 不自行解析 GGUF block，也不做量化激活。

5. **PLE 大表 hash/反量化仍在 CPU。** W3 只消费已经准备好的 f32 `emb`，这与执行计划的职责划分一致。

6. **微基准不是最终性能验收。** 当前数字包含 launch 开销，且未做 CUDA Graph、workspace arena、event overlap、kernel 融合或多实例并行优化。

---

## 11. 测试后清理确认

最终脚本结束时输出：

```text
rocm-smi --showpids: No KFD PIDs currently running
OK: no shallow-infra-engine process
OK: port 8080 not listening
W3 TESTS PASSED
```

本次没有启动 `llama-server`，没有加载完整模型，没有运行 engine 主程序，也没有访问 8080 服务。

---

## 12. 提交说明

W3 自有 kernel、engine wrapper、测试、脚本与本报告均提交到 `gpu/w3-gdn-vec`；不 push。提交前只 `git add` W3 路径，不添加 build 产物或其他 agent 文件。
