# hipHostRegister 页段边界跨界 H2D 修复报告（D-036）

日期：2026-12-29  
分支：`fix/expert-pin-partial-svm`（基于已合并 PR #32 内容 `f5ba3c2`）  
关联：PR #31（D-034 `hipHostRegister`）的 MTP 回归修复；顺带清理 event_query NotReady last-error。

## 1. 现象

D-034 合并（main `c71cdc1` / 含 PR #32 的 `bc795fc`）后，补跑 `engine/tests/run_mtp_gpu_tests.sh`：
- `SI_MTP_GPU=0`（CPU MTP）及 fault_init/session/step 全部 PASS；
- `SI_MTP_GPU=ab` 与 `SI_MTP_GPU=1`（D=1..4）以及 `reset_check` 全部非零退出（rc=134，抛异常），报错均为：

```
[mtp-gpu] ready layer=40 ... slots=62 ...
terminate called after throwing an instance of 'std::runtime_error'
  what():  W3 MoE router/top-k failed
```

对照实验：
- 干净 main `94f0525` 跑 `SI_MTP_GPU=1`：`rc=0`，ids 全对；
- `host-reg-h2`（含 PR #31 页固定）`SI_W5_EXPERT_PIN_HOST=0`：`rc=0`；`SI_W5_EXPERT_PIN_HOST=1`：rc=134。
确认是 `hipHostRegister` 页固定引入的 MTP 路径回归（非 MTP 插件 harness 未覆盖 MTP 私有链路）。

## 2. 根因定位（逐层插桩 + 独立微基准）

1. `MtpGpu` 私有 draft 步调用 `e.moe_route_w3(e.mtp.layer, moe_x)`，其中 MTP `L.moe.router` 权重未在 `gpu_weights` 预上传，`device_tensor(rw)` 走 `chain->constant(t.data, t.nbytes)`（`nbytes=2,097,152` B）懒上传。
2. `constant` 内部调用 `gpu_h2d_sync(h_, dev, host, bytes)` → `si_hip_gfx906_mem_h2d`（默认流 `hipMemcpy`）。
3. 插桩实测该次拷贝返回 `rc=-1`（`hipErrorInvalidValue`）：`stream_sync` 成功、`mem_h2d` 失败，`device_tensor` 返回 `w=(nil)`。
4. 原因：`t.data` 落在相邻专家 gate/up/down 页对齐注册区间 `[lo, hi)` 的**边界页内部**，而 `t.data + 2MB` **超出了 `hi`**。
5. 独立微基准确认 ROCm 6.3.3 SVM memobj 查找规则：
   - 起点 `< lo`、区间跨入注册范围：正常（按普通 pageable 处理）；
   - 起点在 `[lo, hi)` 内、**结束地址 > `hi`**：SVM 查找到起点所在 memobj 后判定区间越界，`hipMemcpy` 与 `hipMemcpyAsync` 均返回 `hipErrorInvalidValue`。
6. 非专家张量（router 等）的指针落在相邻专家边界页内并跨出 `hi` 属正常内存布局，必须兼容。

## 3. 修复方案

集中在 `plugins/shallow-infra-backend-mi50/cpp/gfx906_memory.cpp`：

1. `mem_h2d` 跨界 SVM 自动 bounce 回退：
   - 首次 `hipMemcpy` / `hipMemcpyAsync` 若返回 `hipErrorInvalidValue` 且 `src_host` 在 `in_registered_host_range()`（本进程 `g_reg_ranges` 精确区间表）内，先清 `hipGetLastError()`，再用普通未注册 host 缓冲（`malloc(bytes)` + `memcpy` + `hipMemcpy` 或 `hipMemcpyAsync`+`hipStreamSynchronize` + `free`）重拷。
   - 普通 `malloc` 页不属于 SVM memobj，不受注册区间边界限制，必走正常 staging/DMA；非本进程注册区间的指针不做 bounce，原样返回错误码，绝不掩盖非法 host 指针。
2. `g_reg_ranges` 区间表维护：
   - `si_hip_gfx906_mem_host_register` 仅在 `hipSuccess`（新注册 owned）时记录 `{ptr, ptr+bytes}`；`AlreadyRegistered`（返回 1，非 owned）不重复记录；
   - `si_hip_gfx906_mem_host_unregister` 在 `hipSuccess` 时移除精确基址匹配项。
3. `si_hip_gfx906_event_query` 卫生修复：
   - `hipEventQuery` 返回 `hipErrorNotReady` 时显式 `(void)hipGetLastError()`，清除线程局部 last-error，避免后续 kernel launch 末尾 `hipGetLastError()` 拿到残留 `NotReady` 误判失败。

性能影响：正常专家 H2D（完整落在注册区间内）首次拷贝即成功，零额外分支以外的开销；bounce 回退只在边界非专家小权重首次懒上传时触发（一次性、毫秒级）。

## 4. 验证结果

- C ABI 微基准（`/tmp/abi_h2d_test`）：`reg=0 cross_boundary_h2d=0 inside_h2d=0`。
- 完整 MTP GPU 回归（`run_mtp_gpu_tests.sh` 内层 `MTP_GPU_TEST_LOCKED=1`，wpp flock）：
  - `PASS: MTP GPU shadow logits align with CPU reference`（`worst_cos=1.0`、`argmax_match=28/28`）；
  - `strict MTP` GPU D=1..4 与 CPU D=1..4 共 8 组全部 PASS（ids 与 greedy 参考逐字一致、W4 COW 语义保持）；
  - `fault_init` / `fault_session` / `fault_step` 回退与 `reset_check` 全部 PASS；
  - 4 组 `no meaningful cleanup events_live delta` 与 `events_live is flat across D` 全部 PASS；
  - 无残留引擎进程、无 llama-server、`:8080` 未监听。
  - 关于脚本末尾 `WARNING: VRAM did not return near baseline`：脚本把基线写死为 `88,506,368 B`（无桌面占用假设），而当前机器 GNOME 桌面跑在同一 MI50 上，测试前基线即 **408,883,200 B**。实测套件结束后稳定 VRAM 精确回到 **408,883,200 B**，逐字节等于测试前基线，确认零显存泄漏。
- W4 测试（`run_w4_tests.sh`）：
  - CPU：`test_expert_cache` 166 checks、`test_predictor_bridge` 86、`test_vram_w4_integration` 506、`test_w7_expert_sync` 802 全 OK。
  - GPU smoke（`--gpu` 实机）：新增 `W4_GPU_SMOKE: partial-SVM cross-boundary H2D OK`（含跨界 H2D + D2H `memcmp` 字节校验），`test_expert_cache` OK（219 checks），其余 expert gate 轮替/淘汰重载/页换入换出/GDN 迁移全部 OK；结束后 VRAM 精确回到 408,883,200 B（同样高于脚本写死的 97MB 无桌面基线）。
