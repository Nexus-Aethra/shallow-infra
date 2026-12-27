# W1 报告：DeviceBackend v2 落地 + 量化/浮点 GEMV/GEMM + grouped MoE GEMM（gfx906 / MI50）

- 日期：2026-12-27
- 工作树：`/home/wpp/si-wt/w1`，分支 `gpu/w1-device-gemm`，基线提交 `8422c38`
- 负责人：W1（GPU 执行链）
- 硬件：AMD Radeon Instinct MI50（gfx906），ROCm 6.3.3（`/home/wpp/shallow-infra-p0/env.sh`）
- 冻结契约：`engine/gpu.hpp` v2（**未修改**，逐函数实现）；`engine/model_spec.hpp` 只读消费
- 测试方式：CPU 账本测试（59+55 checks）+ 全部 GPU 用例经共享锁 `flock -w 3600 /home/wpp/si-wt/.gpu_test.lock` 串行执行，一键脚本 `engine/tests/run_w1_tests.sh`（run7：`ALL GREEN` / `RUNNER_EXIT=0`）
- 显存管理：接入独立模型/后端无关库 `memory/`（`si::memory::VramManager`，无单例、可注入）+ gfx906 物理适配器 `gfx906_memory.cpp`（`IMemoryBackend` + C 工厂），详见 §9

---

## 0. 显存口径（16 GB 卡，紧急纠正已落实）

### 0.1 唯一采用的实测依据（`rocm-smi --showmeminfo vram` / 物理层 `si_hip_gfx906_mem_info`）

| 指标 | 数值（字节） | GiB（/2³⁰） | 来源 |
|---|---:|---:|---|
| VRAM Total Memory | 17,163,091,968 | **15.984** | `rocm-smi --showmeminfo vram` |
| VRAM Total Used Memory（空闲基线） | 97,353,728 | 0.091 | 同上（测试前空闲） |
| 测试进程 `memory_info` total | 17,163,091,968 | 15.984 | 物理层 `si_hip_gfx906_mem_info`（`si_hip_gfx906_device_meminfo` 与 `IMemoryBackend::memory_info` 均转发到它；进程启动、`gpu_create` 之前） |
| 测试进程 `memory_info` free（启动，run7） | 17,142,120,448 | **15.965** | 同上（每个新测试进程启动时均回到该值） |
| 测试进程 `memory_info` free（自初始化 1.125 GiB 池之后，run7） | 15,772,680,192 / 15,774,777,344 | **14.689 / 14.691** | GEMM / MoE 进程；池在 `VramManager::init` 时 eager 物理分配，`gpu_destroy` 不 shutdown 管理器，故进程退出前维持该水位（见 §9） |

- 物理总容量 = **15.984 GiB（十进制 17.16 GB），即 16 GB 显存卡**。
- `rocm-smi --showproductname` 输出中的产品系列/SKU 字符串与实测容量不一致，**按紧急纠正要求不作为任何显存预算依据，本报告不引用其容量字段**；所有容量结论只来自 `--showmeminfo vram` 与运行时 `si_hip_gfx906_mem_info`（其物理实现是 W1 新链路唯一的 `hipMemGetInfo` 调用点（位于 `gfx906_memory.cpp`；legacy 白名单文件中的旧调用不在本包范围，见 §9.4）。
- **预算口径**：按纠正要求，W1 全部 slot 数量、expert cache、HBM 分配、测试 buffer 上限与验收数字统一按 **16 GB 物理容量 / 保守可用规划线 15.49 GiB** 执行（在实测空闲 15.9 GiB 之上预留约 0.4–0.5 GiB 给驱动、HIP primary context、代码对象与其他租户）。
- 实测占用远低于 4 GiB 测试上限：本包 handle 记账的**单进程峰值** `device_bytes_peak`：
  - `test_gemm_ops`：**4,235,264 B = 4.04 MiB**（全部 92 个 GEMM 用例的高水位，用例间释放）；
  - `test_moe_grouped`：**107,021,568 B = 102.06 MiB**（Q8_0、32 slots、2048×512 最大池：gate+up+down 三池合计）；
  - `test_device_backend`：peak 65,536 B（workspace 竞技场）。
- `gpu_destroy` 后 handle 的 `device_bytes_live=0`（所有经 handle 的 lease 均 `release`+`reap_all`，`gpu_bytes_used()==0`）。接入 VramManager 后，`VramManager::init` 会 eager 物理分配两个 Arena 池（合计 1.125 GiB），且按进程级所有权设计 `gpu_destroy` **不** `shutdown` 全局/注入的管理器，因此进程内 `memory_info` free 在池初始化后降到约 14.69 GiB 并维持到进程退出；这 1.125 GiB 是管理器池容量（`Stats.pool_total_bytes`），不是 handle 泄漏——handle `live=0`、管理器 `used_bytes=0`（lease 全部 reap），池物理内存随进程退出由驱动归还（每个新测试进程启动 free 都回到 15.965 GiB 可佐证）。另有约 150 MiB 为 HIP primary context / code object 的驱动侧常驻，同样进程退出即归还。W5 由 EngineRuntime 持有管理器并在整机退出时统一 `shutdown()`。

### 0.2 纠正落实说明

纠正消息到达时，W1 尚未写任何实现代码，因此**不存在基于 32 GB 口径的 slot 计算、代码常量或报告数字需要撤回**。本次交付的全部预算、测试与文档均按上述 16 GB 实测口径；三个 GPU 测试二进制启动时都经物理层容量查询（`si_hip_gfx906_device_meminfo` 或 `IMemoryBackend::memory_info`，最终都到 `si_hip_gfx906_mem_info`）打印 total/free，GEMM/MoE 用例在 `gpu_destroy` 后再打印一次，VramManager 自初始化还会打印 cap/reserve/usable 与两池容量，便于审核复算（见 §9.5）。

---

## 1. 交付文件清单与规模自检

硬上限 900 行、建议 ≤500–700 行；本次 W1 自有文件**最大为 `engine/gpu_hip.cpp` 578 行**（薄封装，机械的 C ABI/lease 映射），其次 `gfx906_quant_common.h` 506 行，全部在建议带内、远低于硬上限。未修改禁改的旧 v1 文件 `gfx906_kernels.cpp`（1306 行）、`gfx906_executor.cpp`、`gfx906_hip.cpp`、`qwen4.cpp/hpp`、`main.cpp`、`docs/STATE.md`、`README.md`，未改冻结的 `engine/gpu.hpp`。

### 1.1 新增 kernel 层（`plugins/shallow-infra-backend-hip-gfx906/cpp/`）

| 文件 | 行数 | 职责 |
|---|---:|---|
| `gfx906_quant_common.h` | 506 | 内部共享设备头（namespace `siw1`）：GGUF block 结构与 `static_assert`（Q8_0=34B / Q4_K=144B / Q5_K=176B / Q6_K=210B）、fp16/bf16 转换、`get_scale_min_k4`、warp reduce、`kind_from_wtype`、`row_bytes_for_kind`、单 token `dot_quant_row<Kind>`（从旧 kernel 逐行移植）与多 token 复用版 `dot_quant_row_multi<Kind,TM>` |
| `gfx906_memory.cpp` | 286 | **全栈新链路唯一物理层**：实现冻结 `gfx906_memory_abi.h` 的 20 个底层 C ABI（9 个 mem：device/host alloc/free/info、H2D/D2H/D2D/memset；4 个 stream_* + `device_sync`；6 个 event；全部转 HIP runtime），并实现 `si::memory::IMemoryBackend` 适配器类与 C 工厂 `si_hip_gfx906_memory_backend()`（返回进程静态实例）；详见 §9 |
| `gfx906_gemm_abi.h` | 52 | 量化 GEMV/GEMM 与 `device_meminfo` 的 C ABI（首参 `void* stream`）；`device_meminfo` 仅转发 `si_hip_gfx906_mem_info` |
| `gfx906_gemm_kernels.cpp` | 202 | m==1 `qgemv_kernel<Kind>`（一 warp 一行，4 warp/block）；m>1 `qgemm_multi_kernel<Kind,TM>`（一 warp 一行×TM token，权重解码一次、TM token 复用，尾组掩码）；host 校验/launch/错误码；只读容量查询转发 memory ABI，本 TU 无 `hipMalloc/hipFree/hipMemGetInfo` |
| `gfx906_float_gemm.cpp` | 113 | F32(0)/F16(1)/BF16(30) GEMV/GEMM，x/y 恒 f32，lane 跨步合并访存 |
| `gfx906_moe_grouped_abi.h` | 62 | `SiGfxMoeGroupedArgs`（字段与冻结 `GpuMoeGroupedArgs` 对应，另加 `scratch/scratch_bytes` 大 ff 回退）+ C ABI；注释明确输出清零由调用方在同流完成 |
| `gfx906_moe_grouped.cpp` | 182 | 融合 grouped MoE：一 block 一个 (token,top_k) assignment；phase1 gate/up matvec→`silu(g)*u` 写共享内存；`__syncthreads`；phase2 down matvec + `atomicAdd(out, d*w)`；**不再内部 memset**，输出清零上移 engine 经 `si_hip_gfx906_mem_memset` 在同 compute stream 入队；ff×4≤32 KiB 用 dynamic LDS，否则每 assignment 独立全局 scratch；严格 stride 校验 |

### 1.2 engine 层（`engine/`）

| 文件 | 行数 | 状态 | 职责 |
|---|---:|---|---|
| `gpu_hip.cpp` | 578 | 修改（整体重写为薄封装，接口不变） | **不 include `<hip/hip_runtime.h>`、无任何 `hipXxx(` 运行时调用**；stream/event/copy/memset 全部走 `gfx906_memory_abi.h` 的 `si_hip_gfx906_*`；设备内存全部经 `si::memory::VramManager` lease（`si::memory::Owner::DeviceBackend` + `Purpose::TestScratch`/`WorkspaceActivations`），ptr→lease 映射 + 记账；独立 non-blocking compute/copy 双流；256B 对齐 workspace 竞技场；`gpu_moe_grouped`（校验、stride 严格比对、大 ff scratch 增长复用、同流 memset 清零、调 MoE ABI）；compute 入队钩子 `gpu_w1_note_compute_enqueue`；destroy 先双流 sync、销毁事件、释放本 handle 全部 lease 并 `reap_all()`、销毁流，**不 shutdown 管理器** |
| `gpu_vram_inject.hpp` | 27 | 新增 | W5 注入点：`gpu_set_vram_manager(si::memory::VramManager*)` / `gpu_get_vram_manager()`；未注入时 `gpu_hip.cpp` 用文件静态默认实例并按 16 GB 口径自初始化最小计划（见 §9） |
| `gpu_matmul_ops.cpp` | 74 | 新增 | g++ 编译（不 include HIP）：`gpu_matmul` 校验 dtype/维度/块对齐，`type_row_bytes` 同时强制 Q8 cols%32、K 量化 cols%256；float 走 fgemm，量化 m==1 走 qgemv、m>1 走 qgemm；失败返回 false 不抛异常；成功计一次 compute_ops |
| `gpu.hpp` | 162 | **未修改** | 冻结契约 |

### 1.3 测试与脚本（`engine/tests/`）

| 文件 | 行数 | 状态 | 覆盖 |
|---|---:|---|---|
| `test_gemm_ops.cpp` | 427 | 新增 | 4 量化 × m{1,2,4,16,32} × 多 shape（含 96×192/192×192/97×192、96×256/192×256/97×512、512×2048）+ F32/F16/BF16 × m{1,4}；stats 零拷贝/零同步断言；负例；`bench` 子命令 |
| `test_moe_grouped.cpp` | 496 | 新增 | Q8 tiny 12/top3/192/96/5 槽；Q4_K 小对齐 768/256；Q4_K Qwen 风格 256/top8/2048/512/16 槽；Q8_0 256 专家/32 槽；n_tokens{1,4,16}；slot_map=-1 与非法 expert 跳过；全 absent 清零；负例；`bench` |
| `test_device_backend.cpp` | 168 | 修改（扩展） | 保留原 Q8 对拍；新增 copy-stream H2D→`gpu_event_wait_compute`→kernel 顺序、compute marker→`gpu_event_wait_copy`→async D2H 顺序、workspace/事件/stats/alloc-free 归零、meminfo 打印；去除旧版重复 `gpu_event_release` |
| `run_w1_tests.sh` | 148 | 新增（两轮 VramManager 接入后更新） | source env→构建 helper .so（`nm -D` 校验 `si_hip_gfx906_mem_alloc` 与 `si_hip_gfx906_memory_backend` 导出）→`memory/build_memory.sh` 构建 `libshallow_infra_memory.a`→g++ 编译 `gpu_hip.o`（证明无 HIP 头依赖）等 3 对象→编译 3 个 GPU 测试 + 2 个 CPU memory 测试→`flock` 串行跑 7 个程序（CPU 59+55 checks、3 GPU 测试、2 bench）→rocm-smi/8080/进程清理检查；日志 `build/w1/logs/`（gitignored） |

合计 W1 自有代码与脚本 **14 个文件**（不含本报告），另在 `docs/GPU_EXECUTION_PLAN_20261227.md` 恢复了一条 cherry-pick 链丢失的上游 16GB 纠正 bullet（内容与 `4adb349` 完全一致，非 W1 原创）。

---

## 2. 公开接口与实现要点

### 2.1 C ABI（`extern "C"`，首参均为 `void* stream`，异步、不 host 同步）

```c
int si_hip_gfx906_qgemv_on_stream(void* stream, int w_type,
    const void* w_dev, const float* x_dev, float* y_dev,
    int rows, int cols, size_t row_bytes);                 // m==1
int si_hip_gfx906_qgemm_on_stream(void* stream, int w_type,
    const void* w_dev, const float* x_dev, float* y_dev,
    int rows, int cols, int m, size_t row_bytes);          // m>1
int si_hip_gfx906_fgemm_on_stream(void* stream, int w_type,
    const void* w_dev, const float* x_dev, float* y_dev,
    int rows, int cols, int m, size_t row_bytes);          // F32/F16/BF16
int si_hip_gfx906_device_meminfo(size_t* free_bytes, size_t* total_bytes);
int si_hip_gfx906_moe_grouped_on_stream(void* stream, const SiGfxMoeGroupedArgs* args);
```

- `w_type` 数值与 `si::GgufType` 一致：F32=0、F16=1、Q8_0=8、Q4_K=12、Q5_K=13、Q6_K=14、BF16=30。IQ4_NL(20) 本次未实现，`gpu_matmul` 与 MoE 均返回 `false`（见 §7 限制）。
- 权重行按 GGUF 块布局紧凑存储，`row_bytes = (cols/block_elems)*block_bytes`，由 `engine/quant.hpp::type_row_bytes` 统一计算并做对齐校验。
- 错误码：`-1001` 空指针、`-1002` 维度/对齐非法、`-1003` 不支持类型、`-1004` stride 计算为 0、`-1005` MoE stride 与布局不符、`-1006` scratch 不足；`-1000-hipError` 为 launch/运行时错误（launch 后 `hipGetLastError` 清除 sticky 错误）。

### 2.2 engine 层语义（对照冻结 `gpu.hpp`）

- **双流**：`gpu_create_hip` 经 C ABI `si_hip_gfx906_stream_create(&s, /*nonblocking=*/1)` 创建两个非阻塞流——`compute_stream`（所有 matmul/MoE/marker 入队，包代码只经 `gpu_compute_stream(h)` 取，绝不使用 null stream）与 `copy_stream`（async H2D/D2H/D2D）；`GpuHandle` 内流/事件均为 `void*` 不透明句柄，`gpu_hip.cpp` 不 include HIP 头。
- **零拷贝/零算子内同步**：`gpu_matmul`、`gpu_moe_grouped` 只做校验与 enqueue；测试在调用前后快照 `GpuBackendStats`，断言 `h2d_bytes/d2h_bytes/copy_ops/host_syncs` 不变、`compute_ops +1`（MoE 同理）。
- **跨流依赖**：async copy 经 `si_hip_gfx906_event_create/record` 产生事件（物理层以 `hipEventDisableTiming` 创建）；`gpu_event_wait_compute(ev)` 经 `si_hip_gfx906_stream_wait_event` 让 compute 流等待 copy 事件（无 host 阻塞），`gpu_event_wait_copy(ev)` 反之；`gpu_compute_marker` 在 compute 流上打完成标记。
- **MoE 布局强校验**：`slot_stride_gate_up` 必须等于 `ff * type_row_bytes(hidden)`，`slot_stride_down` 必须等于 `hidden * type_row_bytes(ff)`，不符返回 false（`-1005`），防止 W4 上传布局错位导致越界读。
- **大 ff 回退**：当 `ff*4 > 32 KiB`（超过常用 LDS 预算），engine 经 `gpu_alloc` 增长一块 handle 私有、注册进 allocs 的 scratch（容量 `n_tokens*top_k*ff*4` 字节，复用不反复分配），传入 ABI；常规 Qwen ff=512（2 KiB）与 tiny ff=96（384 B）都走 dynamic shared memory。
- **统计口径说明（比 `gpu.hpp` 注释更严格，需 W6 知晓）**：`host_syncs` 除注释列举的 `gpu_compute_sync / gpu_event_sync / gpu_copy_sync` 外，**还计入 `gpu_h2d_sync / gpu_d2h_sync / gpu_d2d_sync`**（这三个同步拷贝 API 内部先阻塞 compute 流再做同步 memcpy，属于真实 host 阻塞）。不计入：`gpu_upload`（建缓冲阶段的阻塞分配+拷贝，属 setup，不计入每 token 热路径指标）、`gpu_destroy` 的清理 drain、`gpu_event_wait_*`（仅入队等待、不阻塞 host）、`gpu_event_ready`（非阻塞查询）。M0 关心的“每 token 边界同步次数”由调用方在 token 边界用 `gpu_compute_sync` 打点，算子内部增量为 0，测试已锁定该性质。
- `compute_ops` 按冻结注释把 `gpu_compute_marker` 也计为一次入队（`test_device_backend` 中 matmul+marker 后为 2）。

---

## 3. 复现方式（持锁、可脚本化）

```bash
source /home/wpp/shallow-infra-p0/env.sh
cd /home/wpp/si-wt/w1
bash engine/tests/run_w1_tests.sh              # 全量构建 + 7 个程序（2 CPU + 3 GPU + 2 bench），自动 flock
# 增量（helper .so / memory 库 / engine 对象已构建时）：
bash engine/tests/run_w1_tests.sh --skip-build
```

脚本依次执行（全部在同一把 `flock -w 3600` 内串行，避免与其他 W 包争用 GPU）：

1. `plugins/.../build_hip_gfx906.sh` 用 hipcc glob 编译 `cpp/gfx906_*.cpp`（含新 `gfx906_memory.cpp`，已带 `-I$REPO/memory/include`）→ `libshallow_infra_hip_gfx906.so`，并 `nm -D` 校验 `si_hip_gfx906_mem_alloc` 与工厂 `si_hip_gfx906_memory_backend` 导出；
2. `bash memory/build_memory.sh build/w1/memory` 用 g++ 构建独立库 `build/w1/memory/libshallow_infra_memory.a`（`si::memory`，纯 CPU 账本/布局，无 HIP 依赖）；
3. **用 g++（不是 hipcc）** 编译 `gpu_hip.cpp` 为 `gpu_hip.o`（只 include `gfx906_memory_abi.h` 与 `shallow_infra/memory/vram_manager.hpp`，从编译层面证明无 `<hip/hip_runtime.h>` 依赖），另编译 `gpu_matmul_ops.cpp`、`model_spec.cpp`（`qwen4.cpp` 未适配新 `gpu.hpp`，按计划不参与 W1 测试构建，`engine/build_engine.sh` 已改为自动构建/链接 memory 库，其 qwen4 既有预期失败与本包无关）；
4. 编译 2 个 CPU 测试（`memory/tests/test_vram_manager.cpp`、`test_vram_residency.cpp`，链 memory 静态库）+ 3 个 GPU 测试二进制到 `build/w1/`（GPU 测试链 `libshallow_infra_memory.a` 与 helper `.so`）；
5. 依次运行 CPU `test_vram_manager`（59 checks）、`test_vram_residency`（55 checks），再运行 `test_device_backend`、`test_gemm_ops`、`test_gemm_ops bench`、`test_moe_grouped`、`test_moe_grouped bench`，日志在 `build/w1/logs/`（`build/` 已 gitignore）；
6. 收尾检查 `rocm-smi --showpids`（须 `No KFD PIDs`）、`ss -ltnp :8080`（须空，不启动 llama-server）、`pgrep -af shallow-infra-engine`（须无残留）。

也可手动复跑单个程序（二进制与 rpath 已由脚本链接好）：

```bash
# CPU 账本测试（不占 GPU，可直接跑）：
bash memory/tests/run_tests.sh
# GPU 程序：
flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c 'build/w1/test_device_backend; build/w1/test_gemm_ops; build/w1/test_gemm_ops bench; build/w1/test_moe_grouped; build/w1/test_moe_grouped bench'
```

---

## 4. 正确性实测结果（MI50 持锁，全部 RC=0）

### 4.1 `test_device_backend`（stream/event/workspace/stats）

```
[meminfo] total=15.984 GiB free=15.965 GiB (17163091968 / 17142120448 B)
q8_0 gemv m=1 rows=6 cols=64 max_abs=5.960e-08 row_bytes=68
stats: live=688 peak=65536 h2d=664 d2h=24 uploads=1 compute=2 syncs=1
test_device_backend: OK
```

覆盖：workspace 256B 对齐/reset/OOM；async H2D 在 copy 流入队 → compute 流 `wait_event` → 立即 enqueue matmul（中间无 host 同步）；compute marker → copy 流 `wait_copy` → async D2H；event ready/sync/release 后 `events_live=0`；全部 free 后 `gpu_bytes_used=0`。

### 4.2 `test_gemm_ops`：92 个用例全部通过

CPU oracle：用 `engine/quant.hpp::dequantize_row` 把同一批量化权重反量化到 f32，再做双精度点积；GPU 与 oracle 消费**完全相同的量化字节**，因此差异仅来自 f32 结合顺序与 f16 scale 解码。

判定容差（`tests/test_gemm_ops.cpp`）：`tol_rel` F32=2e-5、F16=2e-4、BF16 与量化=2e-3；`tol_abs=max(2e-3, max_ref*tol_rel*4)`；`max_rel` 分母取 `max(1e-3, |ref|)`，**rel 或 abs 任一满足即通过**。近零输出（抵消后绝对值接近 0）会使 rel 数值偏大，但 `max_abs` 仍在 1e-5 量级，由 abs 分支兜底——审核时请以 `max_abs` 与输出尺度归一化误差为准。

按类型汇总的**全 shape 最坏 `max_abs`**（92 用例，含 m=1/2/4/16/32；下表数值已由最终代码的 run7 日志 `test_gemm_ops.log` 逐行复算，92 行 `max_abs` 齐全、各类型 worst 与下表完全一致）：

| 类型 | 全局最坏 max_abs | 出现 shape / m | 备注 |
|---|---:|---|---|
| Q8_0 | **3.815e-06** | 512×2048, m=32 | 小 shape 多为 9.5e-07 |
| Q4_K | **3.052e-05** | 512×2048, m=16/32 | 小 shape ≤1.62e-05 |
| Q5_K | **9.155e-05** | 512×2048, m=1 | 量化中误差最大，仍为 1e-4 量级 |
| Q6_K | **7.629e-06** | 512×2048, m=1 | 小 shape ≤2.15e-06 |
| F32 | **2.980e-07** | 512×2048, m=4 | 与 f32 结合误差一致 |
| F16 | **3.576e-07** | 512×2048, m=4 | x/y 恒 f32，权重 f16 解码 |
| BF16 | **2.718e-07** | 512×2048, m=4 | 同上 |

各 shape 最坏值（`max_abs`，跨 m 取最大）：

| 类型 | 96×192 / 96×256 | 192×192 / 192×256 | 97×192 / 97×512 | 512×2048 |
|---|---:|---:|---:|---:|
| Q8_0 | 9.537e-07 | 9.537e-07 | 9.537e-07 | 3.815e-06 |
| Q4_K | 1.526e-05 (96×256) | 1.621e-05 (192×256) | 1.526e-05 (97×512) | 3.052e-05 |
| Q5_K | 2.289e-05 | 3.052e-05 | 3.052e-05 | 9.155e-05 |
| Q6_K | 1.907e-06 | 2.146e-06 | 2.146e-06 | 7.629e-06 |

负例全部正确拒绝且 stats 不动：Q4_K `cols=192`（不满足 256 对齐）、Q8_0 `cols=100`（不满足 32 对齐）、`w_type=99/20`、零维度、空指针。

### 4.3 `test_moe_grouped`：9 个正确性场景 + 负例全部通过

CPU oracle：每个 resident slot 的 gate/up/down 用 `dequantize_row` 预反量化到 f32；对每个 (token,rank) 做 gate/up matvec→`silu(g)*u`→down matvec→乘路由权重并累加（double 累加）。设备端与 oracle 消费相同量化字节。

合成权重采用接近真实 GGUF 的校准量级（Q8 block scale 0.005；K 量化 d=0.004/dmin=0.001、6-bit 子 scale=4；Q6 d=0.002、int8 子 scale 1–5），激活为 O(1) 量级。`scale_rel = max|y-ref| / max|ref|`（相对输出全局尺度，比逐元素 rel 更稳健）。

```
[MOE] Q8_0 tiny  E=12 K=3 H=192 F=96 slots=5 nt=1  active=3 skip=0 max_abs=2.861e-06 scale_rel=1.552e-07
[MOE] Q8_0 tiny  E=12 K=3 H=192 F=96 slots=5 nt=4  active=9  skip=3  max_abs=2.861e-06 scale_rel=1.827e-07
[MOE] Q8_0 tiny  E=12 K=3 H=192 F=96 slots=5 nt=16 active=35 skip=13 max_abs=2.861e-06 scale_rel=1.362e-07
[MOE] Q8_0 tiny all-absent nt=4 max_abs=0.000e+00 (expect 0)
[MOE] Q4_K small E=12 K=3 H=768 F=256 slots=5 nt=4  max_abs=3.815e-06 scale_rel=2.106e-07
[MOE] Q4_K qwen E=256 K=8 H=2048 F=512 slots=16 nt=1  active=5  skip=3  max_abs=2.742e-06 scale_rel=6.963e-07
[MOE] Q4_K qwen E=256 K=8 H=2048 F=512 slots=16 nt=4  active=20 skip=12 max_abs=1.526e-05 scale_rel=2.236e-07
[MOE] Q4_K qwen E=256 K=8 H=2048 F=512 slots=16 nt=16 active=93 skip=35 max_abs=1.221e-04 scale_rel=1.991e-07
[MOE] Q8_0 qwen E=256 K=8 H=2048 F=512 slots=32 nt=4 active=20 skip=12 max_abs=1.221e-04 scale_rel=2.152e-07
[neg] moe stride/type/dim/null rejection OK
test_moe_grouped: OK
```

> run7（最终代码）9 个场景全部 OK；上表为 run7 逐行输出。Q8 tiny nt=1 等个别场景的 `max_abs/scale_rel` 与早期 run5 有末位差异（如 3.815e-06/2.069e-07 → 2.861e-06/1.552e-07），来自多 block 对同一 `out` 做 `atomicAdd` 时 f32 归约顺序的运行时不确定性，量级与容差结论不变（最大仍为 Q4/Q8 qwen nt=16 的 1.221e-04）。

要点：

- **动态适配**：tiny-synth 真实配置（12 专家/top3/hidden192/ff96，从 `configs/tiny-synth.json` 加载）与 Qwen4 风格（256/top8/2048/512，从 `configs/qwen4-35b-a3b.json` 加载）都通过；另有 768/256 小 K 对齐合成 shape 与 256 专家/32 槽任意性用例，证明无模型硬编码。
- **跳过与清零**：`slot_map=-1`、非法 expert、全 absent 三种情况均正确跳过；全 absent 时输出严格为 0（同流 memset 后无任何 atomic 命中）。
- **stats 契约**：每次 `gpu_moe_grouped` 前后 `h2d/d2h/host_syncs/copy_ops` 不变、`compute_ops+1`；`compute_sync` 后才 d2h 读回。
- 负例：stride+1、`w_type=20`、`n_tokens=0`、空指针均返回 false，且失败调用不增加 `compute_ops`。

### 4.4 为什么 tiny 192/96 的 MoE 用 Q8_0（GGUF 块对齐约束，非漏测）

GGUF K 量化（Q4_K/Q5_K/Q6_K）每个块固定 256 个元素，要求 `cols % 256 == 0`。tiny-synth 的 gate/up 权重 `cols=hidden=192`、down 权重 `cols=ff=96`，均不满足；Q8_0 块宽 32，192 与 96 都整除。因此：

- **非 Qwen4 动态 shape（192/96）用 Q8_0 覆盖**，证明任意运行时维度与槽位间接寻址正确；
- **K 量化用 Qwen 风格 2048/512（均 256 对齐）+ 额外 768/256 合成 shape 覆盖**，证明 K 量化路径同样无模型常量。

这是 GGUF 存储格式的硬约束；W4/W5 上传真实 GGUF 专家权重时，K 量化模型的专家 ff/hidden 本身就会按 256 对齐（Qwen4 为 2048/512），tiny 合成模型若要测 K 量化需先把维度补到块对齐。

---

## 5. 微基准实测（本次 MI50 实测，非引用历史数字）

方法学：每档先 10 次 warmup，计时区 N 次 enqueue 后一次 `gpu_compute_sync`（GEMV/GEMM：m=1 为 100 次、m=16/32 为 50 次；MoE 为 30 次），`chrono` 测墙钟；包含 kernel 启动开销（m=1 小 kernel 时启动占比不可忽略，与旧基线同口径）。带宽字节口径：GEMM 为权重+ x + y 的算法字节（m>1 时未按 token 组重复读权重放大，故表中 GB/s 偏低，应以 TFLOPS 看算力）；MoE 为“每个 assignment 重新读其 slot 的 gate+up+down”的逻辑字节（`2*stride_gu+stride_d`，1,769,472 B Q4 / 3,342,336 B Q8）×assignment 数，与 kernel 实际流量一致（未计跨 assignment 的 L2 复用）。

### 5.1 m=1 解码 GEMV（2048×2048，本次实测）

| 类型 | run7 µs/iter | run7 GB/s | 任务书历史基线 µs / GB/s（仅对照，非本次实测） |
|---|---:|---:|---:|
| Q8_0 | 49.30 | 90.7 | 49.58 / 90 |
| Q4_K | 19.19 | 123.8 | 19.26 / 123 |
| Q5_K | 20.46 | 141.8 | 21.49 / 135 |
| Q6_K | 26.88 | 128.6 | 27.13 / 127 |

run7（VramManager 两层接入后最终代码）复测值与 run5 及已验证旧基线在噪声内一致（±3%），说明显存管理层与 C ABI 转发未损失解码 GEMV 性能（计时区为 enqueue+一次 sync，管理器只在 alloc/free 路径，热路径不经过账本外的额外调用）。

### 5.2 m>1 多 token GEMM（2048×2048，本次实测）

| m | 类型 | run7 µs/iter | run7 TFLOPS | 算法字节 GB/s |
|---:|---|---:|---:|---:|
| 16 | Q8_0 | 211.73 | 0.63 | 22.3 |
| 16 | Q4_K | 213.31 | 0.63 | 12.3 |
| 16 | Q5_K | 215.69 | 0.62 | 14.6 |
| 16 | Q6_K | 212.92 | 0.63 | 17.4 |
| 32 | Q8_0 | 387.52 | 0.69 | 12.9 |
| 32 | Q4_K | 393.11 | 0.68 | 7.3 |
| 32 | Q5_K | 399.81 | 0.67 | 8.5 |
| 32 | Q6_K | 399.76 | 0.67 | 9.9 |

解读（如实说明，不做美化）：m>1 kernel 是**正确优先**的 warp-per-row×TM 设计（TM 按运行时 m 选 2/4/8），无寄存器 spill（`-Rpass-analysis=kernel-resource-usage`：TM=8 时 VGPR 64–95、occupancy 2–4 waves/SIMD、ScratchSize=0）。时间随 token 组近似线性（m=16 两组、m=32 四组，每组都要重新解码一遍权重），且四类量化耗时趋同，说明瓶颈在权重解码/加载与低占用下的延迟隐藏，而非 FMA 峰值；0.6–0.7 TFLOPS 远低于 MI50 FP32 峰值。**自回归解码热路径是 m=1（已与旧基线持平）**；m>1 服务 prefill/MTP-verify，其性能优化（shared-memory tiling、MFMA、跨 token 组权重驻留、更大 TM 与占用率平衡）列为后续 W5/W6 之后的专项，不在 W1 正确性门禁内。

### 5.3 grouped MoE（Qwen 风格 H=2048/F=512，nt=16/top8/slots=16，本次实测）

| 类型 | run7 µs/call | run7 逻辑带宽 | 备注 |
|---|---:|---:|---|
| Q4_K | **3,549.55** | 63.8 GB/s | 128 个 assignment，每 assignment 1.77 MB 逻辑权重 |
| Q8_0 | **2,339.81** | 182.8 GB/s | 每 assignment 3.34 MB（Q8 块更大但解码更简单） |

该 kernel 一 block 一个 assignment（128 block × 4 warp），block 间不共享 slot 权重、phase 间有 `__syncthreads` 与 atomic 合并，属于**正确优先实现**；未做同 slot 多 assignment 的 L2/共享内存复用、未做 grouped GEMM 的 tile 调度。按 40 层全 MoE 粗算，单层该规模约 2.3–3.5 ms（nt=16 的 verify/prefill 口径），解码 nt=1 时 assignment 数与耗时近似按比例下降；真实 TPS 需 W5 集成后按层实测，本报告不据此外推端到端性能。

---

## 6. 测试后清理确认（脚本自动检查，实测）

run7（最终代码，日志 `build/w1/logs/all_runs.log` 与 `/tmp/w1_run7.log`）收尾：

```
test_vram_manager: OK (59 checks)
test_vram_residency: OK (55 checks)
test_device_backend: OK
test_gemm_ops: OK
test_moe_grouped: OK
rocm-smi --showpids  →  No KFD PIDs currently running
ss -ltnp | grep :8080 → 8080 not listening（全程未启动 llama-server）
pgrep -af '[s]hallow-infra-engine' → no shallow-infra-engine process
W1 test runner: ALL GREEN（RUNNER_EXIT=0）
```

未触碰主仓 `/home/wpp/shallow-infra`（只读核对），未碰 w3/w4 worktree；W2 合并提交 `d7ca3fe` 按范围决策**未** merge/cherry-pick 进本分支（见 §9.6）；未 push、未切分支、未 rebase。

---

## 7. 已知限制与未做项

1. **IQ4_NL（w_type=20）未实现**：`gpu_matmul`/`gpu_moe_grouped` 对其返回 `false`（`-1003`），符合 gpu.hpp“可由 W1 可选支持”的措辞；PLE 表若使用 IQ4_NL 需后续补 kernel 或在 CPU 侧反量化。
2. **K 量化块对齐**：Q4_K/Q5_K/Q6_K 要求 `cols%256==0`，192/96 等 tiny 非对齐维度只能用 Q8_0；这是 GGUF 格式约束，不是 kernel 限制。
3. **m>1 GEMM 与 grouped MoE 为正确优先实现**：未使用 MFMA/矩阵指令、未做 shared-memory tiling、MoE 未做跨 assignment 的 slot 权重 L2 复用与 grouped 调度；数字见 §5，优化另立专项。
4. **MoE 路由**：kernel 只做 slot 间接、SwiGLU 与加权 combine；router matmul/softmax/top-k/renorm 属 W3，`token_weights` 由调用方（W3/W5）保证已归一化。
5. **共享专家**：按 `gpu.hpp` 注释不在 `gpu_moe_grouped` 内，由调用方另发 dense matmul + swiglu + combine（W3）。
6. **`host_syncs` 口径**：比 `gpu.hpp` 枚举更严，额外计入三个 `*_sync` 拷贝 API（见 §2.2）；`gpu_upload` 的 setup 期阻塞不计入热路径计数。
7. 未运行 `engine/main.cpp` 与 8080 服务（按约束不启动 llama-server、不加载 33GB 全模型）；未跑 `engine/build_engine.sh`（`qwen4.cpp` 尚未适配新 `gpu.hpp`，属 W5 集成范围）。
8. 构建 helper `.so` 时会看到**既有旧文件** `gfx906_kernels.cpp` / `gfx906_hip.cpp` / `gfx906_executor.cpp` 的 `-Wunused-result` 等警告（共约 126 条），这些文件为禁改的既有代码；W1 新增/修改的全部文件与三个测试、engine 对象**零警告**（已逐一过滤确认）。
9. **`gpu_free` 立即 `reap_all()` 的 fence 前提（W6 §4.2 提醒，如实声明）**：当前 `gpu_free` 在 `release(lease)` 后立即 `reap_all()` 把物理块归还 Arena。W1 所有调用方（测试与 `gpu_destroy`）都保证释放前已 `gpu_compute_sync`/双流 `stream_sync`，且 `gpu_destroy` 先 drain 双流再释放，因此不存在“kernel 仍在使用已归还块”的 UAF。**W5 热路径不能照搬**：异步释放应改用 `VramManager` 的 `release_after(fence)`（或等价的 stream/event fence 延迟 retire）+ 周期 `poll_reap()`，避免把仍在 compute stream 上被引用的 lease 提前回收；这是 W5 集成项，本包的同步释放语义不覆盖该场景。
10. **自初始化最小计划仅服务测试 lane（W6 m4）**：`gpu_create_hip` 在未注入 manager 时硬编码两个 Arena 池（`TestScratch` 1 GiB + `WorkspaceActivations` 128 MiB），这是为让 3 个 GPU 测试二进制（另有 2 个纯 CPU memory 测试不初始化 GPU、不经过该计划）零配置可跑的最小计划，**不是**生产容量规划。W5 必须由 EngineRuntime 用 `ModelSpec`/`StateLayout` 构造完整 `BudgetPlan`（StaticWeights/ExpertSlotPool/KVCachePages/RecurrentStateSlots/IndexerCache 等 purpose），**先 `init`/`init_from_layout` 再**经 `gpu_set_vram_manager()` 注入；`gpu_create_hip` 见 `initialized()==true` 即走 external 复用分支，不会用最小计划覆盖（若注入的是未初始化实例，当前实现会对其执行同一套测试最小计划自初始化，W5 不应依赖该兜底）。
11. **未合并 W2 `d7ca3fe`**：主仓 `gpu/execution-chain` tip 已含 W2（`gfx906_qsa_*`、`engine/gpu_qsa_*`、`run_w2_tests.sh` 等 15 个纯新增文件，与 W1 无文件名/共享文件冲突），但本分支基线为 `8422c38`，按“只交付 W1、不 rebase/不 merge”的约束未合入，避免 runner glob 连带编译未在本包验证的 W2 代码；最终分支集成与联合回归由 Organizer/W6 统一处理。`4adb349`（memory 库上游提交，`d7ca3fe` 的祖先）已 cherry-pick 为 `a5cd7fa`。

---

## 8. 给 W5（Engine 集成）的用法示例

### 8.1 按层构建 gate/up/down 三个连续 slot pool（W4 ExpertCache 提供 slot 分配，W1 只消费布局）

```cpp
using namespace si;

// 1) 运行时维度全部来自 ModelSpec（qwen4: hidden=2048, ff=512, n_slots=16；
//    tiny: hidden=192, ff=96, n_slots=5）。
const size_t rb_gu = type_row_bytes((GgufType)w_type, hidden); // gate/up 行字节
const size_t rb_d  = type_row_bytes((GgufType)w_type, ff);    // down 行字节
const size_t stride_gu = (size_t)ff * rb_gu;
const size_t stride_d  = (size_t)hidden * rb_d;

// 2) 每个矩阵一个连续 pool：n_slots 个 slot 背靠背。
void* gate_pool = gpu_alloc(h, (size_t)n_slots * stride_gu);
void* up_pool   = gpu_alloc(h, (size_t)n_slots * stride_gu);
void* down_pool = gpu_alloc(h, (size_t)n_slots * stride_d);

// 3) 上传某个 expert 的量化矩阵到 slot s 的偏移（可走 copy stream 异步预取）。
//    host_slot_* 指向该 expert 对应矩阵的连续 GGUF 字节（ff×hidden / hidden×ff）。
uint64_t ev = gpu_h2d_async(h,
    (char*)gate_pool + (size_t)s * stride_gu, host_gate_slot, stride_gu);
gpu_event_wait_compute(h, ev);   // 计算流在 MoE launch 前等待该拷贝（无 host 阻塞）
// up/down 同理；三个拷贝可各自在 copy stream 入队，最后统一 wait_compute。
```

### 8.2 填 `GpuMoeGroupedArgs` 并 launch（device 指针 + 运行时维度）

```cpp
// slot_map[n_experts]：expert id -> 常驻 slot，-1 表示未常驻（kernel 跳过）。
// token_experts[n_tokens*top_k]、token_weights[...]：W3 router 输出（device）。
// x[n_tokens*hidden] f32；out[n_tokens*hidden] f32。engine 在 launch 前已在同一
// compute stream 用 si_hip_gfx906_mem_memset 把 out 清零（kernel 内不再 memset）。
GpuMoeGroupedArgs a{};
a.gate_slots = gate_pool; a.up_slots = up_pool; a.down_slots = down_pool;
a.slot_map = slot_map_d; a.token_experts = experts_d; a.token_weights = weights_d;
a.w_type = w_type;
a.n_tokens = n_tokens; a.top_k = top_k; a.n_slots = n_slots; a.n_experts = n_experts;
a.hidden = hidden; a.ff = ff;
a.slot_stride_gate_up = stride_gu; a.slot_stride_down = stride_d;
a.x = x_d; a.out = out_d;

if (!gpu_moe_grouped(h, a)) { /* 校验/launch 失败：检查 stride、对齐、指针 */ }
// 异步：返回时 kernel 已在 compute stream 入队，未做任何 host 同步。
```

### 8.3 与其它 kernel 的流依赖、读回与同步边界

```cpp
// 同一 compute stream 上的前后 kernel 天然有序（如 router -> moe -> combine）。
// 若 MoE 输出要经 copy stream 读回：
uint64_t marker = gpu_compute_marker(h);
gpu_event_wait_copy(h, marker);                       // copy 流等 compute 完成
uint64_t ev_d2h = gpu_d2h_async(h, host_out, out_d, n_tokens*hidden*sizeof(float));
gpu_event_sync(h, ev_d2h);                           // token 边界唯一 host 阻塞点之一
gpu_event_release(h, ev_d2h); gpu_event_release(h, marker);

// 热路径计数检查（M0）：一次 gpu_moe_grouped 的 stats 增量必须是
// compute_ops +1、h2d/d2h/copy_ops/host_syncs 全 0；host 同步只允许出现在
// token / MTP-verify-block 边界的 gpu_compute_sync / gpu_event_sync。
```

### 8.4 注意事项

- 权重类型与 stride 必须与实际 GGUF 一致；K 量化维度需 256 对齐，否则 `gpu_moe_grouped`/`gpu_matmul` 返回 false（不要在调用侧绕过校验）。
- `slot_map` 与路由数组是 device 指针；更新 slot 映射（W4 置换）后需保证新映射的 H2D 事件被 compute 流等待，再 launch MoE。
- 大 `ff`（>8192，使 `ff*4>32KiB`）时 engine 自动使用内部 scratch，无需调用方提供；scratch 按最大需求增长并在 `gpu_destroy` 释放。
- 多实例/多会话共享同一 `GpuHandle` 时，当前 scratch 为 handle 私有、按 compute stream 顺序复用；W4 若引入多 compute stream 并行，需要把 scratch 改为 per-stream/per-session（届时再扩展 ABI，不影响本报告冻结字段）。

---

## 9. VramManager 两层接入（独立 `shallow-infra-memory` 库 + gfx906 物理适配器）

> 本节对应 W6 初审 Blocker B1/B2 的关闭证据，以及主仓 `4adb349` 重构（顶层 `memory/`、namespace `si::memory`、无单例、`IMemoryBackend` 抽象）。该提交已 cherry-pick 为 `a5cd7fa`。

### 9.1 两层职责与依赖方向

```
engine/gpu_hip.cpp（薄封装，g++ 编译，不 include HIP 头）
   ├─ 业务语义：GpuHandle、compute/copy 双流、lease→ptr 映射、workspace 竞技场、MoE 清零/校验
   ├─ #include "shallow_infra/memory/vram_manager.hpp"   ← 逻辑层（模型/后端无关，纯 C++17）
   │     si::memory::VramManager（无 instance() 单例；由 engine/EngineRuntime 持有，可注入）
   │       └─ 依赖抽象 si::memory::IMemoryBackend（backend.hpp，21 个纯虚方法：name + 20 物理操作）
   └─ #include "gfx906_memory_abi.h"                     ← 物理 C ABI（void* 句柄）
                 ▲ 实现/转发
plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp（hipcc 编译进 helper .so）
   ├─ 20 个 extern "C" 底层函数：唯一出现 hipMalloc/hipFree/hipHostMalloc/hipHostFree/
   │     hipMemGetInfo 及 hip stream/event/copy/memset 运行时调用的文件
   └─ class Gfx906MemoryBackend final : public si::memory::IMemoryBackend（21 个 override，
         每个方法转发到同文件 C ABI）+ extern "C" void* si_hip_gfx906_memory_backend(void) 工厂
```

- **逻辑层 `memory/`（上游 `4adb349`，非 W1 原创，本包只消费与链接）**：`types.hpp`（`Purpose`/`Owner`/`PoolKind`/`PoolSpec`/`BudgetPlan`/`StateLayout`/`Lease`/`PoolStats`/`Stats`/`ResidencyState`/`HostBacking`）、`backend.hpp`（`IMemoryBackend` + `MemoryInfo`）、`vram_manager.hpp`（`init(BudgetPlan, IMemoryBackend*, std::string*)` / `init_from_layout(...)`、`alloc(Owner,Purpose,session,bytes,align)`、`lease_info`、`release`（仅 retire）、`reap_all`、`stats`、`initialized`）。`memory/src` 与 `memory/include` **零 HIP 符号**（`grep -rnE 'hipMalloc|hipFree|hipHostMalloc|hipMemGetInfo' memory/src memory/include | wc -l` = **0**）。
- **物理层 `gfx906_memory.cpp`（W1 新增，286 行）**：C ABI 与 `IMemoryBackend` 适配器同文件共存，适配器方法全部转发到 C ABI（`name()` 返回 `"hip-gfx906"`）；注意 `event_wait(event, stream)` 与 `stream_wait_event(stream, event)` 参数顺序相反，已分别正确转发。工厂返回函数内 `static Gfx906MemoryBackend` 实例的 `IMemoryBackend*`（进程生命周期，无堆分配、无删除）。
- **所有权/注入**：`engine/gpu_vram_inject.hpp`（27 行）声明 `si::gpu_set_vram_manager(si::memory::VramManager*)` 与 `gpu_get_vram_manager()`，作为 W5 注入点（不 include 冻结的 `gpu.hpp`）。`gpu_hip.cpp` 内文件静态 `s_default_vram` 与 `s_injected_vram` 指针：getter 优先返回注入实例，否则返回默认实例。`ensure_vram_manager()` 对**当前 manager（注入或默认）**先查 `initialized()`：已初始化则打印 `[vram] using externally initialised VramManager: pools=...` 并直接复用；未初始化则经 HIP 工厂取 `IMemoryBackend` 按 16 GB 口径自初始化最小计划（因此 W5 必须在 `gpu_create_hip` **之前**注入已用完整 `BudgetPlan`/`StateLayout` `init` 好的 manager，否则未初始化的注入实例也会被最小计划初始化）。`gpu_destroy` 只释放本 handle 的 lease/流/事件，**不 shutdown、不 delete** 全局或注入的 manager（W5 由 EngineRuntime 在整机退出时统一 shutdown）。

### 9.2 构建与链接

- helper `.so`：`build_hip_gfx906.sh` glob `cpp/gfx906_*.cpp`（含 `gfx906_memory.cpp`），上游已加 `-I$REPO/memory/include`，hipcc 编译。
- memory 静态库：`bash memory/build_memory.sh build/w1/memory` → `build/w1/memory/libshallow_infra_memory.a`（g++ `-std=c++17 -fPIC -fopenmp`）。
- `gpu_hip.o` 与 3 个 GPU 测试均用 **g++** 编译并链 `libshallow_infra_memory.a` + helper `.so`；`engine/build_engine.sh`（上游 `4adb349`）已改为自动构建/链接该库，W1 runner 以等价步骤独立驱动，不依赖未适配的 `qwen4.cpp`。
- CPU 测试直接编译上游 `memory/tests/test_vram_manager.cpp`、`test_vram_residency.cpp`（`-I memory/include -I memory/tests`，链 archive），不在 W1 内复制副本。

### 9.3 物理 ABI 与工厂导出（`nm -D --defined-only` 实测 21 个）

```
$ nm -D --defined-only libshallow_infra_hip_gfx906.so | awk '{print $3}' \
    | grep -E '^si_hip_gfx906_(mem_|stream_|event_)|^si_hip_gfx906_device_sync$|^si_hip_gfx906_memory_backend$' | sort
si_hip_gfx906_device_sync
si_hip_gfx906_event_create      si_hip_gfx906_event_destroy   si_hip_gfx906_event_query
si_hip_gfx906_event_record      si_hip_gfx906_event_sync       si_hip_gfx906_event_wait
si_hip_gfx906_mem_alloc         si_hip_gfx906_mem_d2d          si_hip_gfx906_mem_d2h
si_hip_gfx906_mem_free          si_hip_gfx906_mem_h2d          si_hip_gfx906_mem_host_alloc
si_hip_gfx906_mem_host_free     si_hip_gfx906_mem_info         si_hip_gfx906_mem_memset
si_hip_gfx906_memory_backend
si_hip_gfx906_stream_create     si_hip_gfx906_stream_destroy   si_hip_gfx906_stream_sync
si_hip_gfx906_stream_wait_event
```

共 **21** 个：9 个 `mem_*`（alloc/free/info/host_alloc/host_free/h2d/d2h/d2d/memset）+ 5 个 stream/device（create/destroy/sync/wait_event + `device_sync`，注意 `device_sync` 前缀不是 `stream_`，简单正则会漏，已单独列入）+ 6 个 event + 1 个工厂 `si_hip_gfx906_memory_backend`。runner 在构建后用 `nm -D` 同时校验 `si_hip_gfx906_mem_alloc` 与工厂符号存在（缺失即构建失败），完整清单存 `build/w1/logs/helper_memory_exports.txt`。

### 9.4 全栈 HIP 运行时调用收口的 grep 证据（run7 最终代码）

**(1) `engine/gpu_hip.cpp` 无任何 HIP 运行时函数调用：**

```
$ grep -nE '\bhip[A-Z][A-Za-z0-9_]*[[:space:]]*\(' engine/gpu_hip.cpp
（无输出，grep 退出码 1）
$ grep -niE 'hip' engine/gpu_hip.cpp | grep -vE 'si_hip_gfx906_'
仅命中文件头注释（3-20 行，说明 THIN wrapper / NO HIP runtime header）与
函数名 gpu_create_hip（196 行，本仓既有 C 接口名，非 hip* 运行时调用）。
```

该文件由 g++（非 hipcc）编译为 `gpu_hip.o` 且不 include `<hip/hip_runtime.h>`，从编译层面独立证明。

**(2) 分配/容量查询类符号在 W1 自有文件 + `memory/` 全集合中的实际调用点，仅物理层一个文件：**

```
$ grep -rnE '\b(hipMalloc|hipFree|hipHostMalloc|hipHostFree|hipMemGetInfo)[[:space:]]*\(' \
    engine plugins/shallow-infra-backend-hip-gfx906/cpp memory \
    | grep -vE 'gfx906_kernels.cpp|gfx906_hip.cpp|gfx906_executor.cpp'
gfx906_memory.cpp:44  hipMalloc(&ptr, bytes)
gfx906_memory.cpp:52  hipFree(ptr)
gfx906_memory.cpp:58  hipMemGetInfo(&fb, &tb)
gfx906_memory.cpp:74  hipHostMalloc(&ptr, bytes, hipHostMallocDefault)
gfx906_memory.cpp:82  hipHostFree(ptr)
```

（另有 `gfx906_memory.cpp` 文件头 5-6 行注释提及这些符号名，非调用。）`memory/` 库本身 0 命中。

**(3) stream/event/copy/memset 运行时调用同样收口**：三个 kernel TU（`gfx906_gemm_kernels.cpp`/`gfx906_float_gemm.cpp`/`gfx906_moe_grouped.cpp`）中 `hipMemcpy/hipMemset/hipEvent*/hipStream*` 形式的**函数调用为 0**（grep 退出码 1）；它们仅保留 `hipStream_t` 句柄类型用于 `hipLaunchKernelGGL`（11 处类型/`reinterpret_cast`，属 kernel launch 必需，不是流生命周期或拷贝 API）。`gfx906_gemm_kernels.cpp` 的只读容量查询 `si_hip_gfx906_device_meminfo` 已改为转发 `si_hip_gfx906_mem_info`，不再直接 `hipMemGetInfo`；MoE TU 内的 `hipMemsetAsync` 已删除，清零上移 engine（见 §2.2）。

**(4) 其余命中均为非 W1 所有权、按约束未改**：冻结头 `gfx906_memory_abi.h` 顶部注释提到已删的 `vram_platform_helper.cpp`（上游文件，W6 m1，不改）；legacy 白名单 `gfx906_hip.cpp`/`gfx906_kernels.cpp`/`gfx906_executor.cpp`（禁改，W1 未向其新增任何 hip 调用）；`engine/qwen4.cpp:549` 的 `hipMemGetInfo` 是 `throw` 字符串字面量而非调用（W6 §4.3 已纠正）。

### 9.5 16 GB 口径自初始化实测（run7，每个 GPU 测试进程一致）

测试中未注入 manager，`gpu_create_hip` 对文件静态默认实例执行 `ensure_vram_manager()`：未初始化时经工厂取 `IMemoryBackend`，先 `memory_info()` 读 `free/total`，再按保守口径 `cap = min(free, 15.493 GiB)`、`reserve = 256 MiB`、`usable = cap - reserve` 构造最小计划（两个 Arena 池：`TestScratch` 1 GiB、`WorkspaceActivations` 128 MiB），`vm.init(plan, backend, &err)`（`init` 校验 `sum(pool.bytes)+reserve <= usable`，失败零物理分配）。实测日志（`[vram]` 四行在 `test_gemm_ops.log` / `test_moe_grouped.log` / `test_device_backend.log` 三个进程中逐字相同；首行 meminfo 标签在 GEMM 用例为 `[meminfo] backend memory_info ...`，device/MoE 用例为 `[meminfo] total=...`，数值一致。以下为 GEMM 进程输出）：

```
[meminfo] backend memory_info total=15.984 GiB free=15.965 GiB (17163091968 / 17142120448 B)
[vram] self-init minimal plan (16 GB / 15.493 GiB basis): backend=hip-gfx906
        total=17163091968 B (15.984 GiB) free=17142120448 B (15.965 GiB)
        cap=15.493 GiB reserve=268435456 B usable=16367046623 B
[vram]   pool w1_test_scratch            purpose=8 kind=0 capacity=1073741824 B (1024.000 MiB)
[vram]   pool w1_workspace_activations   purpose=5 kind=0 capacity=134217728 B (128.000 MiB)
```

- 唯一显存口径为 `rocm-smi --showmeminfo vram` 的 Total 17,163,091,968 B（15.984 GiB）；**不引用** `showproductname` 字符串里的 "32GB" SKU 字样。
- 池 eager 分配后进程内 free：GEMM 进程 14.689 GiB（15,772,680,192 B），bench/MoE 进程 14.691 GiB（15,774,777,344 B）。相对启动 free 下降约 1.27 GiB = 1.125 GiB 两池 + 约 150 MiB HIP context/code object 常驻。
- `gpu_destroy` 不 shutdown manager，故该水位维持到进程退出；测试断言 handle `live=0`、`Stats.used_bytes=0`（lease 全部 `release`+`reap_all`），池物理容量属管理器预留而非 handle 泄漏；进程退出时文件静态 `VramManager`/backend 析构经 `hipFree` 归还；run7 七次程序运行（2 个 CPU 测试 + 5 次 GPU 调用，其中 bench 为同一二进制的不同模式）退出码均为 0、收尾 `No KFD PIDs`，佐证静态析构路径安全。W5 注入的管理器生命周期由 EngineRuntime 掌控，不在 `gpu_destroy` 释放。

### 9.6 CPU 账本测试与 run7 全量回归

- 独立 `bash memory/tests/run_tests.sh` 与 W1 runner 内的两个 CPU 程序均通过：`test_vram_manager: OK (59 checks)`、`test_vram_residency: OK (55 checks)`（覆盖 BudgetPlan 校验、Arena 分配/对齐/复用、lease 生命周期、residency 状态机与 fence/reap 语义）。
- run7（`build/w1/logs/all_runs.log`，外层 `/tmp/w1_run7.log`）：59+55 CPU + `test_device_backend` / `test_gemm_ops` / `test_moe_grouped` 三个 GPU 测试 + GEMM/MoE 两个 bench 全部 `OK`，`W1 test runner: ALL GREEN`、`RUNNER_EXIT=0`；GEMM `[stats] tracked live=0 peak=4235264 B (4.04 MiB); h2d=37906288 d2h=825840 compute=92 host_syncs=184`，MoE `[stats] tracked live=0 peak=107021568 B (102.06 MiB); h2d=195084552 d2h=236288 compute=10 host_syncs=19`。
- **W6 初审 Blocker 关闭映射**：B1（缺 `gfx906_memory.cpp` 工厂与 `IMemoryBackend` 实现）→ 本文件 286 行、21 override、工厂在 283 行、`nm` 21 符号见 §9.3；B2（`gpu_hip.cpp` 仍 include 已删 `memory/vram_manager.hpp`、用 `VramManager::instance()` 单例）→ 已整体重写为 `#include "shallow_infra/memory/vram_manager.hpp"` + `namespace si::memory` + 注入/默认实例（无 `instance()`），g++ 编译、零 HIP 调用见 §9.4。

### 9.7 已知边界（与 §7 对应）

- 测试 lane 的两个硬编码池仅为零配置跑通用例（W6 m4）；W5 必须用 `ModelSpec`/`StateLayout` 经 `gpu_set_vram_manager()` 注入完整 `BudgetPlan`（StaticWeights/ExpertSlotPool/KVCachePages/RecurrentStateSlots/IndexerCache 等 purpose）。
- 当前 `gpu_free` 立即 `reap_all()` 依赖调用方先同步（W1 全部满足，`gpu_destroy` 先 drain）；W5 异步热路径改用 `release_after(fence)` + `poll_reap()`，见 §7 第 9 条。
- 本分支未合并 W2 `d7ca3fe`（范围决策，见 §7 第 11 条）；`4adb349` 已通过 `a5cd7fa` 同步。

---

## 10. 提交与复现产物

- 提交与范围：全程在 `gpu/w1-device-gemm`，**不 push、不切分支、不 rebase**。分支累计 W1 自有 **14 个代码/脚本 + 本报告**（`2c3cceb` 12 个，最终接入提交新增 `engine/gpu_vram_inject.hpp` 与 `gfx906_memory.cpp` 2 个）；`memory/` 全目录、`gfx906_memory_abi.h`、两个构建脚本、`engine/build_engine.sh` 及 `docs/GPU_*` 等为 cherry-pick 上游提交带入，非 W1 原创。最终接入提交（分支 HEAD）含 11 个路径：2 新增 + 7 个 W1 文件修改（`gpu_hip.cpp`、`run_w1_tests.sh`、`test_gemm_ops.cpp`、`gfx906_gemm_abi.h`、`gfx906_gemm_kernels.cpp`、`gfx906_moe_grouped.cpp`、`gfx906_moe_grouped_abi.h`）+ 本报告 + `docs/GPU_EXECUTION_PLAN_20261227.md`（仅恢复 cherry-pick 链丢失的 1 行上游 16GB bullet，内容与 `4adb349` 字节一致）。
- 提交链：`8422c38`（基线）→ `2c3cceb`（W1 kernel/engine/测试/报告初版）→ `5ee04df`（cherry-pick `33fa4bc`，单层中间架构，已被取代）→ `597421f`（cherry-pick `553e04e`，engine/memory 两层中间架构，已被取代）→ `a5cd7fa`（cherry-pick `4adb349`，顶层独立 `memory/` 库最终契约）→ 本次 W1 两层接入与报告定稿提交（分支 HEAD，hash 见提交汇报）。旧单层 WIP 保留在 `stash@{0}: w1-vram-one-layer-wip-superseded` 备查（已被最终两层架构取代，不影响提交与构建；其内容亦可由 `5ee04df`/`597421f` 找回），本包不执行 drop。
- 原始日志（gitignored，可复现）：`build/w1/logs/{all_runs,test_vram_manager,test_vram_residency,test_device_backend,test_gemm_ops,test_gemm_bench,test_moe_grouped,test_moe_bench,helper_memory_exports}.log/txt` 与各 `*_build.log`；memory 静态库 `build/w1/memory/libshallow_infra_memory.a`；helper `.so`：`plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906/libshallow_infra_hip_gfx906.so`（`nm -D` 21 个 memory ABI/工厂符号，见 §9.3）。
- 本报告所有性能、误差、显存与导出数字均来自 2026-12-27 MI50 持锁实测（run7 为最终代码回归）；历史基线数字已显式标注“任务书历史基线、非本次实测”。
