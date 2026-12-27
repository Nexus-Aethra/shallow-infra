# MI50 P0 基线报告：用户前缀 HIP 工具链、gfx906 微基准与 Qwen4-35B-A3B 预算

- **生成时间**：2026-12-25 22:03 CST（目标机本地时钟 +08:00）
- **目标机**：`wpp@192.168.31.121`（SSH 端口 22，密码认证；host key 已校验）
- **执行范围**：主机直装/用户前缀工具链（无容器、无 sudo、无系统包/系统配置修改）+ gfx906 HIP 最小可行性 + HBM/GEMV/GEMM 微基准 + 只读 GGUF 分析 + 直部署就绪度。
- **脱敏声明**：本报告不包含 SSH 密码、私钥、token 或任何凭据；密码仅用于 SSH 握手，未写入任何文件、命令历史或报告。所有改动仅位于 `/home/wpp/shallow-infra-p0/` 与临时目录 `/tmp`。

---

## 1. 结论摘要

1. **HIP 主路线在 MI50 (gfx906) 上打通**：无需容器、无需 sudo，已从 AMD 官方 ROCm 6.3.3 (Ubuntu noble) 包解包到 `~/shallow-infra-p0/rocm/opt/rocm-6.3.3`（约 1.2GB），补齐两个 Ubuntu 24.04 用户态依赖（`libxml2.so.2`、`libicu74`，解包到 `~/shallow-infra-p0/syslibs`），`hipcc 6.3.42134`、`rocminfo`、`rocm-smi` 均可用；`rocminfo` 直接识别 `gfx906`（无需 `HSA_OVERRIDE_GFX_VERSION`，该变量仅原 `~/q4train/env.sh` 为 PyTorch 设置）。
2. **基准窗口成功且服务已恢复**：2026-12-25 22:00:45–22:01:11 CST（26s）内停止原 `llama-server`（PID 83784），确认 8080 端口释放、VRAM 从 14.783 GiB 降至空闲 0.491 GiB；运行 `hip_bench` 3s 后按原启动脚本与保存的原进程 environ 恢复，新 PID **108326**，`/health` 返回 `{"status":"ok"}`（21s 就绪），命令行/环境/显存状态与停服前一致，launch 脚本与二进制 sha256 未变。
3. **HBM 实测**：读取峰值 **837.62 GB/s**（256MiB，约 1024 GB/s 理论峰值的 81.8%）；2GiB 读取 822.50 GB/s（80.3%）；copy 758–759 GB/s（74%，按读+写计）；写带宽约 605–612 GB/s（约 59%）。理论峰值 1024 GB/s 由运行时报告的 mclk 1000MHz × 4096-bit HBM2 推算，与 MI50 规格一致（规格值未独立实测）。
4. **FP16 GEMV/GEMM 原型正确性通过**：所有 shape 相对 CPU FP64 参考最大相对误差约 1e-6～5e-6。GEMV 最高 415.88 GB/s（0.415 TFLOPS，约 1024 GB/s 的 40.6%、实测读峰值的 49.7%）；GEMM 最高 **2.955 TFLOPS**（约 26.5 TFLOPS 标称 FP16 峰值的 11.2%）。均为未优化的朴素 kernel（warp-per-row GEMV、64×64×16 单缓冲 tiled GEMM），优化空间大。
5. **ISA 检查**：gfx906 编译产物中 `v_mfma`=0（gfx906 本身无矩阵核）、`v_dot2`=0、`v_dot4`=0、`v_pk_fma_f16`=0；FP16→FP32 乘加由 258 条 `v_fma_mix_f32` 完成；global load/store 与 ds_read/write 正常。gfx906 ISA 本身支持 dot/混合精度指令，但编译器未自动生成 `v_dot2/v_dot4`，可作为后续优化点。
6. **Qwen4 真实模型不是普通 7–8B dense，而是 `qwen4exp` 混合 SSM/注意力 + 超连接 + PLE 的 256 专家 MoE**：41 层（30 SSM/递归层 + 10 全注意力层 L3,7,…,39 + 1 MTP 层 L40），hidden=2048，256 专家/top-8，expert FFN=512，KV heads=2，head_dim=256；两分片权重合计 **33.740 GiB**。其中 MoE 专家 **20.438 GiB**（40 层在 CPU 19.922 GiB + L40 在 GPU 0.516 GiB），第二分片是单个 **10.729 GiB** 的 `per_layer_token_embd.weight [128, 160003584]` IQ4_NL 大表（PLE）。
7. **16GB 显存预算结论（并修正审计表述）**：33.740 GiB 权重是 15.984 GiB VRAM 的 2.11 倍，无法全量驻留 GPU。现行启动脚本中 `--moe-cache-mib 11000` 的官方 help 明确是 **CPU 侧 MoE 专家在 GPU 上的缓存**（GPU VRAM 缓存 10.742 GiB，覆盖全部专家的 52.6%），不是“11GiB host cache”；CPU 侧 GTT 实测 20.239 GiB ≈ L0–39 专家权重 19.922 GiB + 0.316 GiB 杂项。llama-server 实测 VRAM 14.263 GiB（非 MoE 2.574 + L40 专家 0.516 + GPU MoE 缓存 10.742 = 13.832 GiB，余 0.431 GiB 为 KV/工作区）；PLE 大表 10.729 GiB 通过 `-ot per_layer_token_embd=CPU` + lazy/mmamp 留在磁盘/页缓存（进程 RSS 仅 274 MiB）。
8. **直部署就绪度**：Rust `rustc/cargo 1.96.0`、`git 2.53.0`、`cmake 4.2.3`、`gcc/cc 15.2.0`、`make 4.4.1`、`ninja 1.13.2`、`python3 3.14.4` 已装；系统 `clang` 缺失但用户前缀有 ROCm clang/lld 18；磁盘剩余 **216 GiB**，内存 60 GiB（可用 35 GiB），GitHub `git ls-remote`、index.crates.io、repo.radeon.com 可达。主要缺口：`ulimit -l=8192 kB`（pinned memory 受限）、sudo 需交互密码、16GB VRAM 与现有 llama-server 共享需停服窗口、无系统 clang（可用 ROCm clang/gcc）、外网大文件下载偏慢。

---

## 2. 访问方式与合规说明

| 项目 | 内容 |
|---|---|
| 连接方式 | `ssh wpp@192.168.31.121`（端口 22，密码认证；`StrictHostKeyChecking=yes`，known_hosts 已有记录） |
| 认证来源 | 历史会话 `mvs_7c459dd51a8c471693168e35df3fe695`；密码仅在 SSH 握手时通过本地 pexpect 注入，**未写入任何文件**（本地辅助脚本 `/tmp/rssh.py` 不含密码，运行时读取环境变量） |
| 远程 shell 调用 | 每次命令以 base64 pipe 到远端 `bash -s`，避免 zsh 转义问题 |
| 未改动 | `/home/wpp/llama-src`、`/home/wpp/models`、`/home/wpp/launch_server.sh`、`~/.bashrc`/`~/.profile`/`/etc/*`、系统软件包、Clevis 仓库均未改动；未使用 sudo、未使用容器 |
| 新建目录 | `/home/wpp/shallow-infra-p0/`（可整体删除）：`rocm/` 1.2G、`syslibs/` 49M、`debs/` 378M、`src/` 5.4M、`bin/` 88K、`logs/` 28K、`env.sh`、`fetch_rocm.sh`、`meta/`、`gguf_summary.json` |

---

## 3. 基准窗口：llama-server 停止 / 恢复记录

原始启动脚本 `/home/wpp/launch_server.sh`（sha256 `4e5cbeff…e27689`，526 B，未修改）：

```bash
#!/usr/bin/env bash
set -euo pipefail
pkill -x llama-server 2>/dev/null || true
sleep 1
exec /home/wpp/llama-src/build/bin/llama-server \
  -m /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --load-mode none --lazy-mode on --cache-ram 0 \
  -ot "per_layer_token_embd=CPU" \
  -ngl 99 --n-cpu-moe 40 \
  --moe-cache-mib 11000 \
  -c 8192 -fa on --jinja -np 1 \
  -ctk f16 -ctv f16 -b 2048 -ub 1024 -t 20 \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --host 127.0.0.1 --port 8080
```

| 阶段 | 实测状态 |
|---|---|
| 停服前（22:00:45） | PID 83784（PPID 1）、health `{"status":"ok"}`、监听 127.0.0.1:8080、VRAM used **14.783 GiB** / free 1.201 GiB / total 15.984 GiB、GTT used 20.414 GiB / total 30.236 GiB、sclk 1700MHz / mclk 1000MHz / dpm high / 35°C；llama-server 二进制 sha256 `2c5a681c…dda7cc` |
| 停止操作 | 记录原进程 cmdline 与 `/proc/83784/environ`；`kill -TERM 83784`；进程 1.0s 内退出；8080 端口 0.5s 内释放；VRAM 0.5s 内释放（<2GiB 阈值） |
| 空闲基线（停服后） | VRAM used **0.491 GiB** / free **15.493 GiB** / total 15.984 GiB；GTT used 5.532 GiB（刚退出，页回收前），bench 后回落到 0.043 GiB；GPU sclk 1700MHz / mclk 1000MHz / dpm high / 35°C |
| 基准执行 | `timeout 180 ~/shallow-infra-p0/bin/hip_bench`，bench_rc=0，耗时 3s；结束前 VRAM used 0.491 GiB、GTT 0.043 GiB（无泄漏） |
| 恢复操作 | 使用保存的原进程 environ（`subprocess.Popen`，`cwd=/home/wpp`，stdin `/dev/null`，stdout/stderr 追加到 `/home/wpp/llama_server.log`，`start_new_session=True`）执行 `/home/wpp/launch_server.sh`；等待 health；恢复后删除 environ 临时副本 |
| 恢复后（22:01:11，后续 22:03:14 复核） | 新 PID **108326**（PPID 1），health `{"status":"ok"}`（21s 就绪），监听 127.0.0.1:8080；cmdline 与停服前逐字一致；renderD128 FD=2；过滤 HSA/ROCM/HIP/VK/SHALLOW 环境变量为空；VRAM used **14.754 GiB** / free 1.230 GiB、GTT used 20.280 GiB；launch 脚本与二进制 sha256 与停服前一致；服务 22:03:14 复核仍 health ok |
| 窗口时长 | 22:00:45 → 22:01:11 CST，共 26s |

> 说明：恢复时使用原进程保存的 environ 启动，避免把本次 ROCm 的 `LD_LIBRARY_PATH`/`PATH` 带入 llama-server 进程；实测恢复后进程环境过滤结果为空，与停服前一致。原 PID 83784 变为 108326 属正常重启。

---

## 4. 用户前缀 HIP 工具链（无 sudo / 无容器）

### 4.1 安装内容与来源

- **ROCm 6.3.3 (Ubuntu 24.04 noble) 官方 deb 包**，从 `https://repo.radeon.com/rocm/apt/6.3.3/` 下载，用 `dpkg-deb -x` 解包到 `/home/wpp/shallow-infra-p0/rocm/`（实际路径 `rocm/opt/rocm-6.3.3`）：
  - `rocm-core 6.3.3.60303-74~24.04`、`rocm-llvm 18.0.0.25012.60303-74~24.04`（325MB）、`rocm-device-libs 1.0.0.60303-74~24.04`、`comgr 2.8.0.60303-74~24.04`、`hsa-rocr 1.14.0.60303-74~24.04`、`hsa-rocr-dev`、`hip-runtime-amd 6.3.42134.60303-74~24.04`、`hip-dev`、`hipcc 1.1.1.60303-74~24.04`、`rocminfo 1.0.0.60303-74~24.04`、`rocm-smi-lib 7.4.0.60303-74~24.04`、`rocprofiler-register 0.4.0.60303-74~24.04`。
  - 包列表与版本记录在 `/home/wpp/shallow-infra-p0/debs/list.txt`；deb 缓存 378MB 保留在 `debs/`（可删除）。
- **额外用户态依赖（仅解包到前缀，不安装系统包）**：
  - 主机 Ubuntu 26.04 只有 `libxml2.so.16`，ROCm 自带 `lld` 需要 `libxml2.so.2`；从 Ubuntu 24.04 (noble) 镜像下载 `libxml2_2.9.14+dfsg-1.3ubuntu3_amd64.deb` 解包到 `~/shallow-infra-p0/syslibs/root`。
  - 该 libxml2 依赖 `libicuuc.so.74`；下载 `libicu74_74.2-1ubuntu3.3_amd64.deb` 解包到同一前缀。
  - 通过 `LD_LIBRARY_PATH` 仅在本工具链 env 中加载，未改动系统 `/usr/lib`、`/etc/ld.so.conf.d`。
- **环境脚本** `/home/wpp/shallow-infra-p0/env.sh`（未写入 `~/.bashrc`/`~/.profile`）：

```bash
export SHALLOW_P0=/home/wpp/shallow-infra-p0
export ROCM_PATH=$SHALLOW_P0/rocm/opt/rocm-6.3.3
export HIP_PATH=$ROCM_PATH
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/lib64:$ROCM_PATH/hip/lib:$SHALLOW_P0/syslibs/root/usr/lib/x86_64-linux-gnu
# Uncomment only if gfx906 agent is not auto-detected by runtime:
# export HSA_OVERRIDE_GFX_VERSION=9.0.6
```

### 4.2 验证结果

| 验证项 | 输出/结果 |
|---|---|
| `hipcc --version` | HIP version 6.3.42134-a9a80e791；AMD clang 18.0.0git (roc-6.3.3 25012 e5bf7e5)；Target x86_64-unknown-linux-gnu |
| `hipcc` 目标编译 | `hipcc -O3 --offload-arch=gfx906 -std=c++17 -o hip_smoke hip_smoke.cpp` 成功 |
| HIP 运行冒烟 | `HIP_SMOKE value=42 last_err=no error`，device kernel 启动/回读正常（在 llama-server 运行时完成，未占大显存） |
| `rocminfo` | 无 `HSA_OVERRIDE` 直接识别 Agent 2: Name `gfx906`、Marketing Name `AMD Radeon Pro VII`、ISA `amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-`、CU 60、Wavefront Size 64 |
| `rocm-smi` | `--showproductname --showmeminfo vram` 正常输出；Card Model 0x66a1、GFX Version gfx9006、VRAM Total 15.984 GiB（16,760,832 KiB） |
| `lld` | 补齐 syslibs 后 `ldd` 无 not found，AMD LLD 18.0.0 可执行 |
| `HSA_OVERRIDE_GFX_VERSION` | 本报告所有 HIP/rocminfo/rocm-smi 运行均**未设置**该变量；`~/q4train/env.sh` 保持原样未修改 |

### 4.3 可复现命令

```bash
# 1) 下载并解包 ROCm 6.3.3（包列表见 ~/shallow-infra-p0/debs/list.txt）
cd ~/shallow-infra-p0/debs
while read -r fn name ver size; do
  curl -sS -L --fail --retry 3 -C - -o "$(basename "$fn")" "https://repo.radeon.com/rocm/apt/6.3.3/$fn"
done < list.txt
for f in ~/shallow-infra-p0/debs/*.deb; do dpkg-deb -x "$f" ~/shallow-infra-p0/rocm; done
# 2) 补齐 libxml2.so.2 / libicu74 到用户前缀（Ubuntu 24.04 noble deb）
#    libxml2_2.9.14+dfsg-1.3ubuntu3_amd64.deb, libicu74_74.2-1ubuntu3.3_amd64.deb
for f in ~/shallow-infra-p0/syslibs/deb/*.deb; do dpkg-deb -x "$f" ~/shallow-infra-p0/syslibs/root; done
# 3) 使用
source ~/shallow-infra-p0/env.sh
hipcc --version && rocminfo | grep -A3 'Name:.*gfx906'
hipcc -O3 --offload-arch=gfx906 -std=c++17 -o ~/shallow-infra-p0/bin/hip_bench ~/shallow-infra-p0/src/hip_bench.cpp
```

---

## 5. gfx906 实测设备参数

来源：`rocminfo`（完整输出 `~/shallow-infra-p0/logs/rocminfo.txt`）、HIP `hipGetDeviceProperties` 与 `hipMemGetInfo`（idle 状态）：

| 参数 | 实测值 | 备注 |
|---|---|---|
| 设备名 / ISA | `AMD Radeon Pro VII` / `gfx906:sramecc+:xnack-` | PCI 1002:66a1、Vega20、MI50 16GB 级 |
| Compute Units | **60**（4 SIMD/CU，4 Shader Engines） | rocminfo |
| Warp/Wavefront Size | **64** | rocminfo + hipDeviceProp |
| Max Waves/CU / Max Work-items/CU | 40 / 2560 | rocminfo |
| Workgroup 上限 | 1024 threads | 每维 1024 |
| LDS | **64 KiB / CU**（Pool 3 GROUP 65536 B） | `sharedMemPerBlock=65536`；hipDeviceProp 的 `sharedMemPerMP=3932160` 是 60×64KiB 聚合显示 |
| L1 / L2 | L1 16 KiB / **L2 8 MiB**（8,388,608 B） | rocminfo L2 8192KB；hipDeviceProp 8MiB |
| 寄存器 | `regsPerBlock=65536`，`regsPerMP=65536`（32-bit 单位） | 对应 256 KiB VGPR/寄存器文件每 CU（Vega20 架构文档值，运行时只给 65536 单位） |
| GPU 频率 / DPM | 1700 MHz（当前 = 最高档），`power_dpm_force_performance_level=high` | 未修改 DPM 设置 |
| 显存 | **15.984 GiB 总**（17,163,091,968 B）；idle sysfs used 0.491 GiB；HIP `totalGlobalMem`=15.984 GiB，idle free=15.964 GiB | 16GB 级 MI50；空闲 0.491 GiB 为桌面占用（不体现在 hipMemGetInfo free 中） |
| 显存时钟 / 位宽 | **1000 MHz / 4096 bit** | 推算理论峰值 = 1.0GHz × 2 × 512B = **1024 GB/s**（与 MI50 规格一致；未独立实测） |
| FP16 峰值（规格） | **26.5 TFLOPS**（AMD MI50 标称；按 60CU×64lanes×4 FLOP/cycle×1.7GHz 推算约 26.1 TFLOPS） | 标称未独立验证，仅用于占比参考 |
| 温度 | 35–37°C（暂停/空闲），bench 后 37°C | hwmon amdgpu |
| HIP runtime/driver 版本号 | 60342134 / 60342134 | hipRuntimeGetVersion / hipDriverGetVersion |

> **未验证项**：持续满载下的功耗/温度/降频、PCIe 双向带宽、LDS 实际峰值、VGPR 每线程上限的运行时枚举、FP16 峰值 26.5 TFLOPS 的独立校准。gfx906 无 MFMA/矩阵核属已知架构事实，并由 ISA 检查确认。

---

## 6. 微基准方法与结果

### 6.1 方法

- 源码：`/home/wpp/shallow-infra-p0/src/hip_bench.cpp`（421 行）；编译：`hipcc -O3 --offload-arch=gfx906 -std=c++17`；运行：`~/shallow-infra-p0/bin/hip_bench`（单次总耗时约 3s）。
- 计时：hipEvent 记录，每个配置先热身（3 次），再取 5 个重复窗口的中位数；每个窗口内循环 `iters` 次取平均（`iters` 按数据量自动选 3–80，使窗口约 8GB 访问量）。空 kernel 异步发射 20000 次/事件窗口；同步往返用 200 次“发射+deviceSynchronize”墙钟。
- HBM 带宽：`uint4` (16B) 向量化 grid-stride 访问，480 blocks × 256 threads（60 CU × 8 blocks）；read 内核每线程 XOR 汇总并无条件写回 8B（避免被编译器消除；曾用条件写被编译器证明恒假而优化掉整个循环，已通过 ISA 检查发现并修复，修复后汇编含 `global_load_dwordx4`）；write 内核写常量 `uint4`；copy 内核 16B load/store。copy 带宽按 2×buffer 字节计时。
- GEMV：warp-per-row（wave64），每行 64 线程沿 K 方向步进，`__half2` 读取 + FP32 FMA 累加 + wave shuffle 归约；输出 FP32。形状来自 GGUF 实际 shape：attn_q `[2048,8192]`（N=8192,K=2048）、8 个专家 gate/up 融合（N=4096,K=2048）、ssm_out `[4096,2048]`（N=2048,K=4096）、单专家 gate（N=512,K=2048）。
- GEMM：`C[M,N]=A[M,K]×W[N,K]^T`，FP16 输入/FP32 累加/FP32 输出；朴素 tile `BM=64,BN=64,BK=16`，256 线程，每线程 4×4=16 累加器，单缓冲 shared（含 PAD=8 减少 bank 冲突）。
- 正确性：主机端生成随机 half 值（[-0.5,0.5)，确定性 PRNG）；CPU 端用 double 精度逐元素参考（GEMV 全量 N 校验；GEMM 每个 shape 随机 64 点校验，另加 M=16,N=64,K=256 全量逐元素校验）。报告 `max_abs` 与 `max_rel = |err| / max(1, |ref|)`。

### 6.2 空 kernel / launch 开销

| 测试 | 实测 | 说明 |
|---|---:|---|
| 空 kernel 异步发射（1 block × 1 thread） | **1.806 µs/launch** | 20000 次连续发射的平均 |
| 空 kernel 异步发射（480 blocks × 256 threads） | **2.551 µs/launch** | 满 CU 网格空 kernel |
| 空 kernel 同步往返（1×1，含 hipDeviceSynchronize） | **12.572 µs/launch** | 墙钟，200 次 |

### 6.3 HBM 带宽（峰值占比按 1024 GB/s 理论峰值）

| 方向 | 大小 | 时间 (ms) | 带宽 (GB/s) | 峰值占比 |
|---|---:|---:|---:|---:|
| read | 256 MiB | 0.3205 | **837.62** | 81.8% |
| read | 512 MiB | 0.6477 | 828.86 | 80.9% |
| read | 1 GiB | 1.2992 | 826.43 | 80.7% |
| read | 2 GiB | 2.6109 | 822.50 | 80.3% |
| write | 256 MiB | 0.4389 | 611.63 | 59.7% |
| write | 512 MiB | 0.8824 | 608.41 | 59.4% |
| write | 1 GiB | 1.7719 | 606.00 | 59.2% |
| write | 2 GiB | 3.5510 | 604.76 | 59.1% |
| copy (读+写) | 256 MiB | 0.7079 | 758.45 | 74.1% |
| copy (读+写) | 512 MiB | 1.4141 | 759.29 | 74.1% |
| copy (读+写) | 1 GiB | 2.8346 | 757.61 | 74.0% |
| copy (读+写) | 2 GiB | 5.6598 | 758.86 | 74.1% |

观察：read 在 256MiB–2GiB 稳定在 822–838 GB/s（随容量增大略降，L2 8MiB 无影响，纯 HBM 主导）；write 仅 ~60% 峰值，可能是朴素写内核的 store 策略/写分配效应，未针对非临时存储优化；copy 按读+写计 74% 峰值。未进行长时间满载稳定性与功耗测试（bench 后温度 37°C，无降频迹象）。

### 6.4 FP16 GEMV 原型

| 形状（Qwen4 对应） | 时间 (ms) | 有效带宽 (GB/s) | 占 1024 GB/s | 占实测读峰值 | TFLOPS | max_abs | max_rel | 校验 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| attn_q_like N=8192,K=2048（33.6MB） | 0.0808 | **415.88** | 40.6% | 49.7% | 0.415 | 1.62e-06 | 1.34e-06 | OK |
| 8×MoE gate/up 融合 N=4096,K=2048（16.8MB） | 0.0564 | 297.89 | 29.1% | 35.6% | 0.298 | 1.46e-06 | 9.55e-07 | OK |
| ssm_out_like N=2048,K=4096（16.8MB） | 0.0877 | 191.54 | 18.7% | 22.9% | 0.191 | 2.07e-06 | 1.86e-06 | OK |
| 单 MoE 专家 gate N=512,K=2048（2.1MB） | 0.0103 | 204.76 | 20.0% | 24.4% | 0.204 | 1.29e-06 | 9.79e-07 | OK |

说明：GEMV 为带宽受限原型，warp-per-row 每线程只发 4B `global_load_dword`（half2），未做 16B 向量加载/多行复用/unroll；最高仅达到实测读峰值的约一半；`K=4096` 形状（row stride 8KiB）明显更慢（191.5 GB/s），怀疑 stride/通道映射与加载宽度问题，待后续优化验证。所有形状对 FP64 参考的误差在 1e-6 量级，正确性可靠。

### 6.5 FP16 GEMM 原型

| M×N×K | grid | 时间 (ms) | TFLOPS | 占 26.5 TFLOPS | 有效带宽 (GB/s) | max_rel | 校验 |
|---|---|---:|---:|---:|---:|---:|---|
| 16×64×256（全量校验） | 1×1 | 0.0348 | 0.015 | 0.06% | 1.30 | 1.53e-06 | OK |
| 8×8192×2048 | 128×1 | 0.6767 | 0.397 | 1.50% | 50.02 | 4.80e-06 | OK |
| 32×8192×2048 | 128×1 | 0.7861 | 1.366 | 5.15% | 44.18 | 4.51e-06 | OK |
| 64×8192×2048 | 128×1 | 0.9703 | 2.213 | 8.35% | 37.01 | 3.79e-06 | OK |
| 128×8192×2048 | 128×2 | 1.4537 | **2.955** | **11.15%** | 26.33 | 3.33e-06 | OK |
| 256×2048×2048 | 32×4 | 0.8724 | 2.462 | 9.29% | 13.22 | 4.45e-06 | OK |
| 512×2048×2048 | 32×8 | 1.6294 | 2.636 | 9.95% | 9.01 | 2.66e-06 | OK |

说明：所有 shape 均通过 CPU FP64 抽样校验（max_rel < 5e-6）；这是未优化的朴素单缓冲 tile 内核，最高 2.955 TFLOPS（11.2% 标称峰值）；gfx906 无 MFMA，后续需依赖 `v_fma_mix_f32`/packed FP16/手写 dot2/dot4 指令与更好分块优化。

### 6.6 ISA 检查（gfx906 设备汇编）

生成方式：`hipcc -O3 --offload-arch=gfx906 -std=c++17 --save-temps -c hip_bench.cpp`，检查 `hip_bench-hip-amdgcn-amd-amdhsa-gfx906.s`（1829 行，保存于 `~/shallow-infra-p0/src/isa_tmp/`，计数见 `~/shallow-infra-p0/logs/isa_check.txt`）：

| 指令/模式 | 次数 | 结论 |
|---|---:|---|
| `v_mfma*` | **0** | 无 MFMA（gfx906 本身无矩阵核，符合预期） |
| `v_dot2*` | **0** | 编译器未生成 FP16 dot2 |
| `v_dot4*` | **0** | 未生成 INT8 dot4 |
| `v_dot8*` | 0 | — |
| `v_pk_fma_f16` / `v_fma_f16` / `v_fmac_f16` / `v_mac_f16` / `v_mul_f16` / `v_pk_mul_f16` | 0 | 未使用 packed FP16 指令 |
| `v_fma_mix_f32` | **258** | FP16×FP16→FP32 混合精度 FMA（Vega20 支持） |
| `global_load` | 8 | 含 read/copy 的 `global_load_dwordx4` 与 GEMV 的 `global_load_dword` |
| `global_store` | 20 | write/copy/GEMM 输出等 |
| `ds_read` / `ds_write` | 48 / 8 | GEMM shared 读写正常 |

> 备注：`k_gemv` 中每个 `v_fma_mix_f32` 由 `global_load_dword` 之后的 half2 数据驱动；GEMM 中 shared tile 读入后同样生成 `v_fma_mix_f32`。gfx906 ISA 支持 dot2/dot4，但本原型的普通 HIP C++ 未触发这些指令，列为后续优化验证项。

---

## 7. Qwen4-35B-A3B-UD-Q4_K_XL 只读解析与 16GB/11GiB 预算

> 全程只读：Python 解析 GGUF header + KV metadata + 张量表（不读张量数据、不加载模型到 GPU/CPU 内存）；JSON 摘要保存于 `~/shallow-infra-p0/gguf_summary.json`（164 KB）。

### 7.1 文件与权重总量

| 文件 | 大小 | 张量数 | 说明 |
|---|---:|---:|---|
| `...-00001-of-00002.gguf` | 23.021 GiB（24,719,106,144 B） | 911 | 全部 41 层权重（header 10.5 MiB，张量数据 23.011 GiB） |
| `...-00002-of-00002.gguf` | 10.729 GiB（11,520,258,240 B） | 1 | `per_layer_token_embd.weight [128, 160003584]` IQ4_NL（20.48B 参数，PLE 大表） |
| 两分片权重合计 | **33.740 GiB**（36.24 GB） | 912 | 另有 `mmproj-BF16.gguf` 0.84 GiB（视觉投影，未启用，未计入） |

### 7.2 关键架构 metadata（`general.architecture = qwen4exp`）

| 字段 | 值 |
|---|---|
| `general.name` / `general.file_type` | Qwen4-35B-A3B / 15（MOSTLY_Q4_K_M，Unsloth UD-Q4_K_XL 混合量化） |
| `qwen4exp.block_count` | **41**（0..40） |
| `qwen4exp.embedding_length` | **2048** |
| `qwen4exp.context_length` | 1,048,576（训练上下文；运行配置 8192） |
| `qwen4exp.attention.head_count` / `head_count_kv` | **16 / 2**（GQA） |
| `key_length` / `value_length` / `rope.dimension_count` | **256 / 256 / 64**，`rope.freq_base=1e7` |
| `expert_count` / `expert_used_count` | **256 / 8**（top-8 MoE） |
| `expert_feed_forward_length` / `expert_shared_feed_forward_length` | **512 / 512** |
| `ssm.inner_size` / `state_size` / `group_count` / `time_step_rank` | 4096 / 128 / 16 / 32；conv_kernel=4 |
| 层类型（`recurrent_layers` / `compress_ratios` / `full_attention_interval`） | 30 个 SSM/递归层 + **10 个全注意力层（L3,7,11,…,39，compress_ratio=4）** + **L40 全注意力 MTP/nextn 层**；`full_attention_interval=4`，`nextn_predict_layers=1` |
| 超连接 `hyper_connection` | count=4、low_rank=256（每层 `hc_attn_*`/`hc_ffn_*` 张量） |
| PLE（per-layer input embedding） | `embedding_length_per_layer_input=128`、`ngram_size=3`、`heads_per_ngram=8`、`ple.layers=[1]`、16 个 head，每 head vocab ≈ 10,000,019–10,000,189（`head_offsets` 从 0 到 ~150M），对应 `per_layer_token_embd.weight [128, 160003584]` |
| 其他 | `embedding_length_per_layer_input=128`；`ple.heads_per_ngram=8`；`attention.indexer.head_count=4, key_length=128, top_k=2048`；`tokenizer.ggml.model=gpt2`、248320 tokens / 247587 merges |

### 7.3 量化类型分布（按张量字节数，精确由 offset 差值得到）

**分片 1（23.011 GiB 张量数据）**：

| 类型 | 张量数 | 体积 (GiB) | 说明 |
|---|---:|---:|---|
| Q5_K | 65 | 8.799 | 专家 down（L0–15）与 L24–40 gate/up/down 等 |
| Q4_K | 48 | 6.750 | 专家 gate/up（L0–23）等 |
| Q6_K | 25 | 5.310 | 专家 down（L16–39）等 |
| Q8_0 | 412 | 1.733 | attention/SSM/超连接/shared expert 等 |
| IQ4_NL | 1 | 0.266 | `token_embd.weight`（词嵌入） |
| BF16 | 24 | 0.066 | indexer/PLE key/value 等 |
| F32 | 335 | 0.087 | norm/router/bias/small tensors |
| F16 | 1 | 0.00006 | ple_conv1d 等 |

**分片 2**：1 个张量 `per_layer_token_embd.weight [128, 160003584]`，类型 **IQ4_NL**，10.729 GiB（20.48B 参数）。

**MoE 专家逐层量化（40+1 层，全部带 `ffn_*_exps.weight`）**：

| 层范围 | gate/up | down | 每层专家体积 |
|---|---|---|---:|
| L0–L15（16 层） | Q4_K | Q5_K | 464 MiB |
| L16–L23（8 层） | Q4_K | Q6_K | 480 MiB |
| L24–L39（16 层） | Q5_K | Q6_K | 544 MiB |
| L40（MTP 层） | Q5_K | Q5_K | 528 MiB |

合计：MoE 专家 **20.4375 GiB**（20,928 MiB）；其中 L0–L39 = **19.9219 GiB**（20,400 MiB），L40 = **0.5156 GiB**（528 MiB）。分片 1 非 MoE 权重合计 **2.5737 GiB**（attention 1.0343、embedding/output 0.6591、ssm_out 0.2490、shared_expert 0.1268、hc_* 0.3402、router 0.0801、indexer/ple/nextn/ssm 小项等）。

### 7.4 16GB 显存 / 10.74GiB GPU MoE cache / 11GiB 关系（实测对照）

**事实基础**：
- 总权重 33.740 GiB，是 VRAM 总量 15.984 GiB 的 **2.11 倍**，超出 17.756 GiB → 全量驻留 GPU 不可能。
- 现行服务参数语义（`llama-server --help` 实测）：
  - `--n-cpu-moe 40`：**前 40 层（L0–L39）的 MoE 专家权重留在 CPU**；L40 专家（0.516 GiB）仍在 GPU。
  - `--moe-cache-mib 11000`：**“GPU cache size in MiB for the MoE experts kept in the CPU”** —— 即 CPU 上 MoE 专家在 **GPU VRAM** 上的缓存，11000 MiB = **10.742 GiB**；覆盖全部 20.438 GiB 专家的 **52.6%**（覆盖 CPU 侧 19.922 GiB 的 53.9%），未命中部分由 CPU/内存流式提供。
  - `-ot per_layer_token_embd=CPU` + `--load-mode none --lazy-mode on --cache-ram 0`：PLE 大表（10.729 GiB）放 CPU 侧并懒加载（进程 maps 显示两个 GGUF 的 `r--s` 文件映射，RSS 仅 274 MiB，不占 10.7 GiB 常驻内存）。
- 实测资源（停服前 PID 83784 与恢复后 PID 108326 一致）：
  - 停止时 idle：VRAM used **0.491 GiB** / free 15.493 GiB（total 15.984 GiB）。
  - 运行时 sysfs：VRAM used **14.783 GiB**（停服前）/ 14.754 GiB（恢复后）；GTT used **20.414 / 20.280 GiB**。
  - 恢复后 DRM fdinfo（PID 108326）：`drm-memory-vram = 14,955,936 KiB`（**14.263 GiB**）、`drm-memory-gtt = 21,221,456 KiB`（**20.239 GiB**）、`drm-memory-cpu=0`；sysfs 的差值为桌面占用约 0.491 GiB（VRAM）/0.041 GiB（GTT）。
- 预算对账（估算，来自 metadata + help 语义 + fdinfo，非 allocator 逐张量日志）：
  - **GPU VRAM 14.263 GiB** ≈ 非 MoE 权重 2.574 GiB + L40 专家 0.516 GiB + `--moe-cache-mib 11000` GPU 缓存 10.742 GiB = **13.832 GiB**；余 **0.431 GiB** 为 KV cache + 计算图/工作区。KV 未压缩上界估算：11 个全注意力层 × 2 KV heads × 256 dim × 2(K/V) × 2B(f16) × 8192 tokens = **176 MiB**（若 compress_ratio=4 生效则更小），余约 0.25 GiB 为图/临时缓冲。
  - **CPU/GTT 20.239 GiB** ≈ CPU 侧 MoE 专家 L0–L39 **19.922 GiB** + 0.316 GiB 杂项/对齐开销。
  - **PLE 大表 10.729 GiB** 走磁盘 mmap 懒加载（未计入 GTT/RSS 常驻）。
  - 主机内存：总共 60 GiB，运行中 used ~25 GiB / available ~35 GiB；60 GiB 主机内存足以容纳 CPU MoE 19.9 GiB + 页缓存，不是瓶颈。
- **结论**：现行 llama-server 可运行的关键不是“16GB 装下 35B”，而是三层存储：GPU 14.26 GiB（非 MoE + L40 专家 + 10.74 GiB 专家缓存 + KV/工作区）+ 主机 GTT 20.24 GiB（L0–39 专家）+ 磁盘/页缓存懒加载 10.73 GiB PLE。**审计文档中“11GiB host MoE cache”表述应修正为“11GiB GPU MoE 缓存（对应 CPU 侧专家）”。** 对 Shallow Infra 的直接含义：首版后端必须原生支持 CPU/GPU 分层专家管理（含 GPU 缓存/预取/淘汰）、PLE 懒加载，以及 16GB VRAM 与 60GiB host RAM 的明确预算；不能假设模型全量驻留显存。

---

## 8. Clevis + Shallow Infra 直接部署就绪度（只读检查，未克隆/未构建 Clevis）

| 项目 | 实测结果 | 就绪度 |
|---|---|---|
| Rust | `rustc 1.96.0 (ac68faa20 2026-05-25)`、`cargo 1.96.0 (30a34c682 2026-05-25)` 已安装 | 就绪（无需安装 Rust） |
| Git | `git 2.53.0` | 就绪 |
| CMake / Make / Ninja | `cmake 4.2.3`、`GNU Make 4.4.1`、`ninja 1.13.2` | 就绪 |
| C/C++ 编译器 | `cc/gcc/g++ 15.2.0`；系统 `clang/clang++` **MISSING**；但 ROCm 前缀内有 `clang 18.0.0git` 与 `ld.lld 18.0.0`（`source ~/shallow-infra-p0/env.sh` 后可用） | 基本就绪（C/C++ 可用 gcc 或前缀 clang） |
| Python / pkg-config | `Python 3.14.4`、`pkg-config 2.5.1` | 就绪 |
| 磁盘 | `/` 469G 总，已用 229G，**可用 216 GiB（52%）**；`/tmp` tmpfs 31G 可用 | 就绪（本次工具链占约 1.7G） |
| 内存 / Swap | 60 GiB 总，运行中可用约 35 GiB；swap 11 GiB 几乎未用 | 就绪 |
| 网络（只读探测） | `repo.radeon.com` HTTP 200（~1.6s）；`github.com` HEAD 200（~0.27s），`git ls-remote https://github.com/rust-lang/rust.git HEAD` 成功；`index.crates.io/config.json` HTTP 200（~2.25s）；`static.rust-lang.org` HEAD 200（~2.5s）；部分大文件下载较慢（ROCm 325MB 包约 0.8MB/s 且有中断，pypi 大索引超时） | 基本就绪（Cargo/GitHub 可达；大依赖拉取慢，建议保留缓存/镜像选项） |
| GPU 工具链 | `~/shallow-infra-p0/env.sh` 下 hipcc/rocminfo/rocm-smi/HIP runtime 可用；`/dev/kfd` 与 `/dev/dri/renderD128` 对 wpp 有 ACL 读写权限 | 就绪（首个 gfx906 后端） |
| 服务共存 | 现有 `llama-server` 占 14.26 GiB VRAM + 20.24 GiB GTT + 端口 8080；无 systemd/autostart，手动脚本启动；用户授权可停，但串行基准/推理需窗口或迁移 | 需协调（已有停止→恢复流程验证 26s 完成） |
| 权限 / 限制 | 无免密 sudo（`sudo` 需交互密码）；`ulimit -l = 8192 kB`（pinned/locked memory 仅 8 MiB）；open files 1024 | 部分受限（大 pinned 共享内存/零拷贝需在 8 MiB 内设计，或后续由用户/管理员调高） |
| 容器 | 按用户决定不使用 Docker/容器；`docker` 组存在但未使用 | 符合要求 |

**就绪度结论**：主机具备直接部署 Clevis + Shallow Infra 的基础（Rust/C++/Git/CMake/216G 磁盘/GPU 用户前缀 HIP 工具链/网络可达）；无需系统安装 Rust 或容器。需要提前处理：`ulimit -l=8MiB` 对 pinned shared memory/IPC 的限制、现有 llama-server 的 VRAM 共存、Cargo 依赖拉取速度、以及系统 clang 缺失（可依赖 ROCm clang 或 gcc）。

---

## 9. 障碍与下一步

### 9.1 障碍 / 风险

1. **gfx906 无矩阵核（无 MFMA）**：FP16 计算只能靠 VALU/混合精度 FMA，朴素 GEMM 仅 2.955 TFLOPS（11.2% 标称峰值）；必须做寄存器分块、双缓冲、`v_fma_mix_f32`/packed FP16 以及可能的 `v_dot2/v_dot4` 手写优化。
2. **朴素 GEMV 只有 19–41% 理论带宽**（最高 415.88 GB/s）：需要 16B 向量加载、多行/warp 复用、预取与 unroll；`K=4096` 形状存在明显 stride/通道效应待查。
3. **真实权重是量化格式（Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL）**：本 P0 的 GEMV/GEMM 还是 FP16 原型，尚未实现 dequant+GEMV/GEMM；这是 Shallow Infra 热路径的下一步重点。
4. **16GB VRAM 放不下 33.74 GiB 模型**：必须实现 CPU/GPU 分层专家缓存（当前引擎用 10.74 GiB GPU 缓存 + 20.24 GiB GTT + 10.73 GiB PLE 懒加载）；自研框架需要自己的专家缓存/预取/淘汰策略与 KV/SSM 状态管理。
5. **主机 pinned memory 限制**：`ulimit -l=8MiB` 会限制 pinned shared memory / 零拷贝 / GPU IPC 设计；目前不能无 sudo 修改；需在架构上规避或请用户在主机侧调整（不索要密码）。
6. **工具链依赖 2 个 Ubuntu 24.04 用户态库**：ROCm lld 需要 `libxml2.so.2` + `libicu74`（已解包到前缀并通过 env.sh 注入）；若脱离 env.sh 直接调用 hipcc 会报缺库，需要始终 source env.sh。
7. **外网大文件慢/偶发断流**：本次 325MB ROCm 包多次续传；后续拉取 Rust crates/大依赖需预留时间或配置镜像/缓存。

### 9.2 下一步（建议按优先级）

1. **量化 GEMV/GEMV-MoE 微基准**：在 gfx906 上实现 Q4_K/Q5_K/Q6_K 反量化 + dot（FP32 累加），按 Qwen4 实际 shape（256 专家 × 512×2048、gate/up/down）测有效带宽与正确性；对照 837 GB/s 实测读峰值。
2. **优化 FP16 GEMM/GEMV**：向量化 16B load、register blocking、shared double-buffer、`__builtin_amdgcn_sdot2`/dot4 或 `v_fma_mix_f32` 定向优化，并验证 ISA 是否生成 dot2/dot4；目标先逼近 VALU FP16 峰值的 40–60%。
3. **测量 PCIe / host↔GPU 传输带宽**：CPU 专家（19.92 GiB）与 GPU 10.74 GiB 缓存之间的换入/预取速率决定 decode 上限；同时测 host RAM 读带宽。
4. **设计 KV/SSM 混合状态布局与 PLE 懒加载**：Qwen4 是 30 SSM 层 + 10 全注意力层 + 1 MTP 层；KV 仅约 176 MiB（未压缩上界），大部分状态是 SSM 状态与 PLE 表；按层类型设计 KV/状态池与 PLE 查表缓存。
5. **Clevis + Shallow Infra 试点**：在 `~/shallow-infra-p0` 用户目录内做只构建验证（cargo build/check，不污染系统），验证 `ulimit -l=8MiB` 下的共享内存 ring buffer 方案；如需提升 memlock，整理具体命令交用户/管理员决定。
6. **收尾清理选项**：`~/shallow-infra-p0/debs`（378MB）与 `meta/` 可在确认工具链稳定后删除以节省空间；`rocm/` + `syslibs/`（约 1.25GB）是运行 hipcc 所需，应保留。

---

## 10. 附录：关键原始输出与证据路径

### 10.1 基准窗口原始输出（节选，完整日志在 MI50 `/home/wpp/shallow-infra-p0/logs/bench_window_20261225-220045.log`）

```text
DEVICE name=AMD Radeon Pro VII gcn=gfx906:sramecc+:xnack-
DEVICE cu=60 warpSize=64 maxThreadsPerBlock=1024 maxThreadsPerMP=2560
DEVICE sharedMemPerBlock=65536 sharedMemPerMP=3932160 regsPerBlock=65536 regsPerMP=65536
DEVICE l2CacheSize=8388608 clockRate_kHz=1700000 memClockRate_kHz=1000000 memBusWidth_bits=4096
DEVICE hipRuntime=60342134 hipDriver=60342134
EMPTY async_1x1_us=1.806
EMPTY async_480x256_us=2.551
EMPTY sync_roundtrip_1x1_us=12.572
BANDWIDTH blocks=480 threads=256 peak_spec_GBps=1024.0
BW_READ bytes=268435456 iters=29 ms=0.3205 GBps=837.62 pct_peak=81.8
BW_WRITE bytes=268435456 iters=29 ms=0.4389 GBps=611.63 pct_peak=59.7
BW_COPY bytes=268435456 iters=29 ms=0.7079 GBps=758.45 pct_peak=74.1
BW_READ bytes=2147483648 iters=3 ms=2.6109 GBps=822.50 pct_peak=80.3
BW_WRITE bytes=2147483648 iters=3 ms=3.5510 GBps=604.76 pct_peak=59.1
BW_COPY bytes=2147483648 iters=3 ms=5.6598 GBps=758.86 pct_peak=74.1
GEMV shape=attn_q_like[8192x2048] N=8192 K=2048 ms=0.0808 GBps=415.88 pct_peak_bw=40.6 TFLOPS=0.415 max_abs=1.621e-06 max_rel=1.336e-06
GEMV shape=8x_moe_gate_up[4096x2048] N=4096 K=2048 ms=0.0564 GBps=297.89 pct_peak_bw=29.1 TFLOPS=0.298 max_abs=1.458e-06 max_rel=9.548e-07
GEMV shape=ssm_out_like[2048x4096] N=2048 K=4096 ms=0.0877 GBps=191.54 pct_peak_bw=18.7 TFLOPS=0.191 max_abs=2.072e-06 max_rel=1.862e-06
GEMV shape=1x_moe_expert_gate[512x2048] N=512 K=2048 ms=0.0103 GBps=204.76 pct_peak_bw=20.0 TFLOPS=0.204 max_abs=1.286e-06 max_rel=9.792e-07
GEMM M=16 N=64 K=256 grid=1x1 ms=0.0348 TFLOPS=0.015 ... max_rel=1.525e-06 CHECK_OK
GEMM M=8 N=8192 K=2048 grid=128x1 ms=0.6767 TFLOPS=0.397 ... max_rel=4.801e-06 CHECK_OK
GEMM M=32 N=8192 K=2048 grid=128x1 ms=0.7861 TFLOPS=1.366 ... max_rel=4.509e-06 CHECK_OK
GEMM M=64 N=8192 K=2048 grid=128x1 ms=0.9703 TFLOPS=2.213 ... max_rel=3.787e-06 CHECK_OK
GEMM M=128 N=8192 K=2048 grid=128x2 ms=1.4537 TFLOPS=2.955 ... max_rel=3.330e-06 CHECK_OK
GEMM M=256 N=2048 K=2048 grid=32x4 ms=0.8724 TFLOPS=2.462 ... max_rel=4.447e-06 CHECK_OK
GEMM M=512 N=2048 K=2048 grid=32x8 ms=1.6294 TFLOPS=2.636 ... max_rel=2.656e-06 CHECK_OK
```

### 10.2 证据文件（均在 MI50 用户前缀或本机 artifacts）

| 路径 | 内容 |
|---|---|
| MI50 `/home/wpp/shallow-infra-p0/env.sh` | 工具链环境脚本（无凭据） |
| MI50 `/home/wpp/shallow-infra-p0/debs/list.txt` | ROCm 6.3.3 包清单/版本/大小 |
| MI50 `/home/wpp/shallow-infra-p0/src/hip_bench.cpp`、`src/hip_smoke.cpp` | 基准源码 |
| MI50 `/home/wpp/shallow-infra-p0/bin/hip_bench`、`bin/hip_smoke` | 编译产物（gfx906） |
| MI50 `/home/wpp/shallow-infra-p0/logs/bench_window_20261225-220045.log` | 停服/恢复/基准完整原始日志 |
| MI50 `/home/wpp/shallow-infra-p0/logs/rocminfo.txt` | 完整 rocminfo 输出 |
| MI50 `/home/wpp/shallow-infra-p0/logs/isa_check.txt` | ISA 指令计数摘要 |
| MI50 `/home/wpp/shallow-infra-p0/src/isa_tmp/hip_bench-hip-amdgcn-amd-amdhsa-gfx906.s` | gfx906 设备汇编（1829 行） |
| MI50 `/home/wpp/shallow-infra-p0/gguf_summary.json` | GGUF metadata/张量表解析结果 |
| 本机 `/home/wpp/.minimax/bunny/artifacts/inference-framework/MI50_P0_BASELINE.md` | 本报告 |

### 10.3 合规复核

- 未使用 sudo / 未输入或保存 sudo 密码；未安装/卸载系统包；未改 `/etc`、`~/.bashrc`、`~/.profile`、systemd、udev、sysfs 或驱动参数。
- 未使用 Docker/容器；未克隆或修改 Clevis 仓库；未修改 `/home/wpp/llama-src`、`/home/wpp/models`、`/home/wpp/launch_server.sh`。
- 唯一停服操作已完整恢复并验证 `http://127.0.0.1:8080/health` ok；恢复后服务进程、端口、VRAM/GTT、环境变量与原服务一致。
- 密码/密钥未出现在任何远程文件、日志、报告或最终回复中；本地辅助脚本 `/tmp/rssh.py` 无凭据。
