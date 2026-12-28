# shallow-infra-backend-hip-gfx906

Shallow Infra 的 gfx906 专用 HIP 强化适配后端（Clevis 插件入口）。

## 当前阶段

> **架构约束**：本插件是硬件算子/后端执行方，不是内存管理主体；构建与运行期**禁止**链接或嵌入 `shallow-infra-memory` 库、编译 `memory/src/*`、实例化 `MemoryInstance`/`VramManager` 或调用 `si_memory_instance_create/destroy`。唯一 memory 服务由 engine 插件（或宿主）持有并只加载一次，本插件只使用 engine 注入的句柄/函数表或共享库 C ABI 消费者符号。

这是一个可加载到 Clevis 的 **gfx906 HIP 适配/验证插件**：

- 插件 ID：`shallow-infra-backend-hip-gfx906`
- Clevis mount：`/shallow-infra/backend-hip-gfx906`
- RPC：`info(bytes) -> bytes`、`smoke(bytes) -> bytes`、`microbench(bytes) -> bytes`、`executor_selftest(bytes) -> bytes`
- 实际 HIP 代码：
  - `cpp/gfx906_hip.cpp`：设备探针、HBM 分配、H2D/D2H 与 vector-add smoke；
  - `cpp/gfx906_kernels.cpp`：Qwen4 P1 真实内核包（RMSNorm、SwiGLU、Q8_0/Q4_K/Q5_K/Q6_K GEMV、grouped Q8_0 专家 GEMV、GDN 单 token delta-rule）、流式 grouped 启动入口与确定性微基准；
  - `cpp/gfx906_executor.cpp`：原生执行器 ABI v1（非阻塞 compute/copy 双 stream、事件池、slot-map/assignments 双缓冲、异步槽/map/x 上传、grouped 提交与双线自测）。
- **Clevis 插件入口已改为纯 C++17**（2026-12-27）：`cpp/clevis_plugin_entry.cpp` 直接实现 Clevis ABI v6（`PluginDescriptor`/`PluginApi` 导出符号、bincode RPC 编解码、descriptor 校验）并复用 `clevis sdk generate --lang cpp` 生成的 `generated/cpp/shallow_infra_backend_hip_gfx906.hpp`；不再构建或部署 Rust cdylib 薄壳（原 Rust 壳仅归档在 `legacy/rust-shell/`，不参与构建/运行）。
- 必须用 `hipcc --offload-arch=gfx906` 在目标机编译为 `libshallow_infra_hip_gfx906.so`；纯 C++ Clevis 插件通过 `dlopen` 懒加载该 helper 并转发 JSON RPC，不在插件加载/health 时初始化 GPU，且插件本身不链接 ROCm（无 ROCm 环境也可被 Clevis 加载）。

`smoke` 会检查目标 GPU 是 gfx906（warpSize=64、gcnArchName 包含 gfx906），然后做 HBM 分配、H2D、gfx906 编译的 vector-add kernel、D2H 和结果校验，并返回 kernel 耗时与有效带宽。

`microbench` 使用合成确定性权重与 CPU 双精度参考校验 8 个内核，返回约 1.6 KB JSON（`passed=true` 表示全部通过）；输出缓冲为 65536 B。

`executor_selftest` 创建只读全文件 mmap 的合成专家宿主层，验证 compute stream 上的 generation 0 计算与 copy stream 上的 generation 1 专家槽/map/assignments 异步预取真实重叠、双缓冲隔离与两代数值正确性；返回约 1.3 KB JSON（`passed=true`）。

## 构建

```bash
# 1) 在目标计算站构建 HIP helper（需要先 source /home/wpp/shallow-infra-p0/env.sh）
./build_hip_gfx906.sh

# 2) 构建纯 C++ Clevis 插件（g++ C++17；可选设置 CLEVIS_CLI 以重新生成 SDK 头）
CLEVIS_CLI=/home/wpp/nexus/clevis/.worktrees/feat-codegen-cpp/target/debug/clevis \
  ./build_clevis_plugin.sh
```

`build_hip_gfx906.sh` 会同时编译 `cpp/gfx906_hip.cpp`、`cpp/gfx906_kernels.cpp` 与 `cpp/gfx906_executor.cpp`。`build_clevis_plugin.sh` 将 `cpp/clevis_plugin_entry.cpp` 编译为 `libclevis_shallow_infra_backend_hip_gfx906.so`（只依赖 libstdc++/libdl，不链接 ROCm），生成物位于 `build/clevis-plugin/`。部署时 Clevis 插件目录只放该 `.so` 与 `plugin.clevis`；`libshallow_infra_hip_gfx906.so` 放到单独 lib 目录，通过 `SHALLOW_INFRA_HIP_GFX906_LIB` 环境变量或插件 config（路径或 `path=/absolute/path`）指定。

修改 `plugin.clevis` 后需重新生成 RPC/SDK 绑定：在 Clevis 仓库运行 `clevis rpc generate .` 或 `clevis sdk generate . --lang cpp --mode server --out <dir>`；更新后的 C++ SDK 头保存在本插件 `generated/cpp/`。

## Clevis 调用

Clevis 默认拒绝 `cli` 访问普通插件服务，首次使用需授权该服务路径：

```bash
clevis grant cli /shallow-infra/backend-hip-gfx906 --socket <control.sock>
clevis call /shallow-infra/backend-hip-gfx906 info --payload '{}' --as cli --socket <control.sock>
clevis call /shallow-infra/backend-hip-gfx906 smoke --payload '{}' --as cli --socket <control.sock>
clevis call /shallow-infra/backend-hip-gfx906 microbench --payload '{}' --as cli --socket <control.sock>
clevis call /shallow-infra/backend-hip-gfx906 executor_selftest --payload '{}' --as cli --socket <control.sock>
```

## 计算站部署与验证记录（2026-12-27）

在 MI50（识别为 `AMD Radeon Pro VII`，`gfx906:sramecc+:xnack-`、warpSize=64、60 CU）计算站已完成：

- `build_hip_gfx906.sh` 使用 `hipcc 6.3.42134` 同时编译三个 cpp（`gfx906_hip.cpp`、`gfx906_kernels.cpp`、`gfx906_executor.cpp`），helper 含全部 `si_hip_gfx906_*` 导出（含 `si_hip_gfx906_executor_selftest_json`）；
- 插件安装到 `/home/wpp/shallow-infra-runtime/clevis/plugins/shallow-infra/backend-hip-gfx906/`，helper 安装到 `/home/wpp/shallow-infra-runtime/hip-gfx906/`；
- Clevis host 启动后插件状态 `accepting`；`info` 识别到 1 张 gfx906 GPU；`smoke` 的 `verify_ok=true, max_abs_error=0`；
- `microbench` 经 Clevis 调用返回 `ok=true, passed=true`（8/8 内核通过）；
- 测试后已停止 host，`rocm-smi --showpids` 无 KFD 进程，显存回到桌面空闲基线 482,975,744 B；`llama-server` 保持关闭。
- **纯 C++ 插件端点实测（2026-12-27 追加）**：`build_clevis_plugin.sh` 生成 53 KiB C++ `.so`，`ldd` 无 ROCm 依赖；替换安装后 Clevis host 加载插件状态 `accepting`，`info`/`smoke`/`microbench`/`executor_selftest` 四个 RPC 均返回 `ok=true`（microbench `passed=true`，executor_selftest `passed=true`）；另以 `unset LD_LIBRARY_PATH` 无 ROCm 环境启动 host，插件仍加载为 `accepting`（验证懒加载边界）。测试后无 `clevis-host`/KFD 进程，显存回到 482,975,744 B，8080 未监听。完整记录见 `docs/reports/CLEVIS_CPP_NATIVE_PLUGIN_20261227.md`。

### 微基准摘要（2048×2048，50 iters）

| kernel | 耗时/迭代 | 有效带宽 | 最大绝对误差 |
|---|---:|---:|---:|
| `rmsnorm_f32` (4×2048) | 6.548 µs | — | 1.19e-7 |
| `swiglu_f32` (4096) | 2.398 µs | — | 1.19e-7 |
| `gemv_q8_0_f32` | 49.584 µs | 90.21 GB/s | 7.63e-6 |
| `gemv_q4_K_f32` | 19.258 µs | 123.36 GB/s | 6.96e-5 |
| `gemv_q5_K_f32` | 21.491 µs | 134.94 GB/s | 1.68e-4 |
| `gemv_q6_K_f32` | 27.133 µs | 127.41 GB/s | 1.14e-5 |
| `grouped_gemv_q8_0_f32` | 132.179 µs | 269.72 GB/s | 7.63e-6 |
| `gdn_step_f32` | 9.974 µs | 425.44 GB/s | out 6.98e-10 / state 7.45e-9 |

完整结果归档于仓库 `docs/reports/GFX906_P1_KERNEL_MICROBENCH_20261227.json`。

## 原生执行器 ABI v1 自测记录（2026-12-27 追加）

- 执行器：独立 `compute_stream` / `copy_stream`（均 `hipStreamNonBlocking`）；slot-map 与 assignments 均按 generation 双缓冲；`compute_wait_event` 只在显式要求切换代际时插入，预取 upload 不与当前 compute 互斥。
- 自测在 MI50 上使用只读全文件 mmap（`hipHostRegister(read_only)`，4,456,448 B）直接异步上传 8 个下一 generation 专家槽，期间 generation 0 在 compute stream 上重复执行 grouped Q8_0 专家计算：
  - phase1 max_abs_error `3.54e-06`，phase2 `3.62e-06`（tol `0.002`）；
  - prefetch 2,228,224 B：`0.27984 ms` / `7.96 GB/s`；compute generation 0：`6.363 ms`；
  - `prefetch_overlapped_compute=true`（`compute_start_to_prefetch_done=0.12928 ms`），两代结果均与 CPU 参考一致。
- 经 Clevis `executor_selftest` RPC 调用返回 `passed=true`；归档 `docs/reports/GFX906_EXECUTOR_SELFTEST_20261227.json`。测试后 host 已停止、GPU 回到空闲基线。
