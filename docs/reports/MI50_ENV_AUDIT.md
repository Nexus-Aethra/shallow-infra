# MI50 环境只读审计报告

- **审计时间**：2026-12-25 21:20–21:23（CST，目标机本地时钟 +08:00）
- **目标机**：`wpp@192.168.31.121`（SSH 端口 22；无 SSH config 别名）
- **采集方式**：仅通过 SSH 执行只读命令；未安装软件、未重启服务、未修改系统配置或文件、未启动任何 GPU 计算/基准任务；未使用 sudo 修改，也未读取任何密码、私钥或 token 文件。
- **脱敏声明**：本文不包含 SSH 密码、私钥、API key、临时 token 或 Clevis 仓库内容；只记录主机/路径/版本/配置项等环境事实。

---

## 1. SSH 连接方式（来源：历史会话 `mvs_7c459dd51a8c471693168e35df3fe695`）

| 项目 | 实际值 |
|---|---|
| 目标地址 | `192.168.31.121`（局域网 MI50 计算站） |
| 用户 | `wpp`（uid 1000） |
| 端口 | `22`（默认） |
| SSH config 别名 | **无**。`~/.ssh/config` 中仅有 `Host 43.138.57.105`（root，云主机，**不是** MI50，本审计未连接它） |
| 认证方式 | **密码认证**；本机默认 `~/.ssh/id_ed25519` 公钥登录被拒（`Permission denied (publickey,password)`） |
| host key | `~/.ssh/known_hosts` 已有 `192.168.31.121` 记录；连接时使用 `StrictHostKeyChecking=yes` 成功 |
| 秘密 | 密码来自历史会话，仅在连接时使用，**不写入本报告，也不在聊天中展示** |

补充说明（来自历史会话）：
- 会话中的 `43.138.57.105` 经当时实际登录确认是云主机 `VM-0-6-ubuntu`（Xeon 8255C、3.3GiB 内存、Cirrus 虚拟显卡），**不是 MI50**。
- 会话也使用了 AMD Radeon Cloud / `rcc` 云端 W7900D 实例 `rgapi-one-click-60394-2d497f15`（通过 `rcc instance ssh` / JupyterLab 访问），与本地 MI50 不是同一目标；本次审计未接触云端实例，也未使用 rcc。
- 未发现名为 `ssh_machine` 的 SSH config 别名；“MI50 的 SSH 连接”实际对应上述 `wpp@192.168.31.121`。

---

## 2. 系统基线

| 项目 | 实测结果 |
|---|---|
| 主机名 | `wpp-To-be-filled-by-O-E-M` |
| 发行版 | Ubuntu 26.04 LTS（Resolute Raccoon），`ID=ubuntu`、`VERSION_ID=26.04` |
| 内核 | `7.0.0-56-generic`（`#56-Ubuntu SMP PREEMPT_DYNAMIC`，x86_64） |
| CPU | Intel Xeon E5-2670 v2 @ 2.50GHz；1 路 10 核 20 线程（20 个在线 CPU）；指令集含 AVX/F16C，不含 AVX2/AVX-512 |
| 内存 | 总计 60GiB（63,409,604 kB）；审计时已用 25GiB、可用 35GiB；Swap 11GiB（几乎未用） |
| 根盘 | `/dev/nvme0n1p2` ext4，469G 总容量，已用 228G，**可用 218G（52%）**；NVMe 型号 PC601 SK hynix 512GB |
| 挂载/外置盘 | 当前仅 nvme + snap loop 挂载；会话中的外置 `/dev/sda1` 已不在 `lsblk` 中 |
| `ulimit -l` | **8192 kB（8 MiB）** max locked memory |
| 其他 limit | open files 1024；stack 8192 kB；core 0；virtual memory unlimited |
| 当前用户 | `wpp`（uid=1000, gid=1000）；附加组：adm、cdrom、sudo、dip、plugdev、users、lpadmin、lxd、docker |
| sudo 情况 | 用户属于 `sudo` 组（`sudo:x:27:wpp,juicez`）；**无免密 sudo**（`sudo -n true` 返回 `sudo: interactive authentication is required`）；需交互密码。本次采集未使用 sudo |
| `render`/`video` 组 | 用户本身不在 `render` 或 `video` 组；但 `/dev/kfd`、`/dev/dri/renderD128`、`/dev/dri/card1` 的 POSIX ACL 显式授予 `wpp` 读写权限 |

---

## 3. GPU / ROCm / HIP

### 3.1 GPU 识别与 gfx906/16GB 证据

| 项目 | 实测结果 |
|---|---|
| PCI 设备 | `05:00.0`，`1002:66a1`（AMD/ATI Vega 20 系列），subsystem `1002:081e`，rev 06 |
| `lspci` 描述 | `Vega 20 [Radeon Pro VII/Radeon Instinct MI50 32GB]`（这是通用 PCI 名称，**不代表实际显存为 32GB**） |
| 驱动 | `amdgpu`（内核 7.0.0-56-generic 内置模块，in use）；固件 `linux-firmware-amd-graphics 20260319` 含 vega20 固件；vbios `113-D1640600-104` |
| 实际 VRAM | `mem_info_vram_total = 17,163,091,968` 字节 = **15.98 GiB（约 16GB 档）** |
| PCIe | `16.0 GT/s PCIe x16`（current 与 max 相同） |
| gfx906 证据 | 本机无 `rocminfo`，无法输出 ISA 字样；证据为 PCI ID `1002:66a1` + Vega 20 + RADV `VEGA20` + 前序会话 Unsloth 实际检测到 `gfx906 (MI50 / Radeon VII)`。可确认这是 **Vega 20 / gfx906 的 MI50 16GB 级设备** |
| Vulkan 视角名称 | `AMD Radeon Pro VII (RADV VEGA20)`（Mesa RADV 对同一 0x66a1 设备的命名，不等于 Radeon Pro VII 零售卡） |
| 其他 AMD PCI | `03:00.0`、`04:00.0` 为 AMD PCI bridge（GPU 上游链路） |

### 3.2 显存 / 时钟 / 温度 / 功耗（审计时快照）

| 指标 | 实测值 |
|---|---|
| VRAM total / used | **15.98 GiB total；14.78 GiB used（92.5%）**；仅剩约 1.20 GiB |
| GTT total / used | 30.24 GiB total；20.41 GiB used（67.5%） |
| DPM 性能档 | `power_dpm_force_performance_level=high`；`power_dpm_state=performance` |
| GPU 频率 | 当前 sclk 1700 MHz（表项最高 1700 MHz）；mclk 1000 MHz（表项最高 1000 MHz）；hwmon freq1 1699 MHz |
| 温度 | edge 36.0°C；junction 39.0°C；mem 38.0°C（crit 约 94–110°C） |
| 功耗 / 风扇 | PPT 27.00 W（cap 190.00 W）；风扇 36 RPM（pwm 12%）；vddgfx 1.01 V |

> 说明：审计时已有 `llama-server` 常驻占用显存，因此上述 used/GTT 不是空闲基线；温度与功耗处于低负载状态，未做压力测试。

### 3.3 ROCm / HIP 用户态现状

| 工具/组件 | 结果 |
|---|---|
| `rocminfo` | **MISSING** |
| `rocm-smi` | **MISSING** |
| `amd-smi` | **MISSING** |
| `hipcc` | **MISSING** |
| `hipconfig` | **MISSING** |
| `/opt/rocm*` | **不存在** |
| `dpkg -l` | 无 ROCm/HIP 软件包（匹配到的 20 个包均为 Mesa/Vulkan/libdrm/固件/NVIDIA 等）；无 `rocm-*`/`hip-*`/`amdgpu-dkms` |
| 系统级计算栈 | 未安装系统 ROCm；仅内核 `amdgpu` + Mesa Vulkan RADV 可用 |

**但存在一套便携的 PyTorch/ROCm 训练环境（非系统 ROCm）：**

| 项目 | 实测结果 |
|---|---|
| 路径 | `/home/wpp/q4train`（约 24G） |
| Python | 自带便携 Python 3.13.18 + venv（`~/q4train/python`、`~/q4train/venv`） |
| PyTorch | `torch 2.7.0+rocm6.3`（`torch/version.py`: `hip = 6.3.42131-fa1d09cbd`） |
| 自带 ROCm 库 | `~/q4train/venv/lib/python3.13/site-packages/torch/lib/` 内含 `libamdhip64.so`、`libhsa-runtime64.so`、`librocblas.so`、`libMIOpen.so`、`librocsolver.so`、`libroctx64.so` 等（无 `/opt/rocm`、无 `hipcc` 可执行文件） |
| 其他包 | transformers 5.27.1、unsloth 2026.12.16、unsloth_zoo 2026.12.13、pytorch-triton-rocm 3.3.0、peft 0.18.1、trl 1.20.0、accelerate 1.16.0、datasets 5.2.0、torchao 0.15.0 |
| env.sh | 内容包含：`ROCR_VISIBLE_DEVICES=0`、`HIP_VISIBLE_DEVICES=0`、**`HSA_OVERRIDE_GFX_VERSION=9.0.6`**、`TORCHDYNAMO_DISABLE=1`、`TORCH_INDUCTOR_DISABLE=1`、`TORCH_COMPILE_DISABLE=1`、`VIRTUAL_ENV=/home/wpp/q4train/venv`、`PATH=.../venv/bin:$PATH` |
| 历史验证 | 前序会话记录：`source ~/q4train/env.sh` 后 `torch.cuda.is_available()=True`，MI50 上 FP16 矩阵乘通过，Unsloth 识别 gfx906（本次未重新运行 GPU 测试以避免抢占显存） |

**HSA_OVERRIDE 环境设置检查：**
- 当前非交互 SSH shell 的 `env` 中没有 HSA/ROCM/HIP/VK/VULKAN/LLAMA 变量。
- `~/.bashrc`、`~/.zshrc`、`~/.profile`、`~/.zshenv`、`/etc/environment`、`/etc/profile`、`/etc/profile.d` 中未发现 HSA/ROCM/HIP 设置。
- 仅 `/home/wpp/q4train/env.sh` 中显式设置 `HSA_OVERRIDE_GFX_VERSION=9.0.6`（以及上述 `ROCR_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`）。
- 正在运行的 `llama-server` 进程 environ 中没有 HSA/HIP/ROCM/VK/LLAMA 环境变量（它走 Vulkan，不依赖 HSA_OVERRIDE）。

### 3.4 设备节点与权限

```
crw-rw----+ 1 root render 234, 0  /dev/kfd
crw-rw----+ 1 root video  226, 1  /dev/dri/card1
crw-rw----+ 1 root render 226, 128 /dev/dri/renderD128
/dev/dri/by-path/pci-0000:05:00.0-card -> ../card1
/dev/dri/by-path/pci-0000:05:00.0-render -> ../renderD128
```

`getfacl` 显示 `user:wpp:rw-` 对上述三个节点均生效，因此 `wpp` 无需加入 render/video 组即可打开设备。

### 3.5 dmesg

- `dmesg` 被权限拒绝：`dmesg: 读取内核缓冲区失败: 不允许的操作`（`dmesg_rc=1`）。
- 按要求跳过并注明；未使用 sudo 绕过。

---

## 4. Vulkan 与现有推理站现状

### 4.1 Vulkan 可用性

| 项目 | 实测结果 |
|---|---|
| `vulkaninfo` | `/usr/bin/vulkaninfo` 存在；`vulkaninfo --summary` 退出码 0 |
| Vulkan 实例版本 | 1.4.341 |
| GPU0 | `AMD Radeon Pro VII (RADV VEGA20)`，vendorID `0x1002`，deviceID `0x66a1`，discrete GPU，Mesa RADV 26.0.3-1ubuntu1 |
| GPU1 | `llvmpipe (LLVM 21.1.8, 256 bits)` CPU 设备 |
| 已安装包 | `mesa-vulkan-drivers 26.0.3-1ubuntu1`、`vulkan-tools 1.4.341.0+dfsg1-1`、`libvulkan1/libvulkan-dev 1.4.341.0-1` |
| ICD | `/usr/share/vulkan/icd.d/radeon_icd.json` 存在；加载器同时扫描到 NVIDIA ICD 并报一条 `libGLX_nvidia.so.0` 的 loader 警告（不影响 RADV 枚举到 MI50） |

### 4.2 llama.cpp 安装与后端判定

| 项目 | 实测结果 |
|---|---|
| PATH 中命令 | `llama-server` / `llama-cli` / `llama-bench` / `llama-perplexity` / `ollama` 均 **不在 PATH** |
| 实际二进制 | `/home/wpp/llama-src/build/bin/llama-server`（17,864 字节，可执行；另有 `libggml-*.so`、`libllama*.so`、`libmtmd.so`、`libllama-server-impl.so`） |
| 其他工具 | 构建目录中只有 `llama-server`，没有 `llama-cli` / `llama-bench` |
| 版本 | `version: 1.2.0-dev (build 0, commit unknown)`，GNU 15.2.0 构建；源码来自 `llama.cpp` v1.2.0 tarball，解压至 `/home/wpp/llama-src`（无 `.git` 元数据） |
| 后端判定 | **Vulkan，不是 HIP**。三重证据：1) `CMakeCache.txt` 中 `GGML_VULKAN:BOOL=ON`、`GGML_HIP:BOOL=OFF`、`GGML_CUDA:BOOL=OFF`、`GGML_OPENCL:BOOL=OFF`、`GGML_BLAS:BOOL=OFF`；2) `ldd` 链接 `libggml-vulkan.so.1` 与 `libvulkan.so.1`；3) 运行进程 maps 含 `libggml-vulkan.so.1.3.0`、`libvulkan_radeon.so`、`libvulkan_lvp.so`，FD 为 `/dev/dri/renderD128`×2，无 `/dev/kfd` |
| 构建脚本/日志 | `/home/wpp/llama_build3.sh`（935 B，`-rwxrwxr-x`，运行 cmake `-DGGML_VULKAN=ON -DLLAMA_BUILD_SERVER=ON ...`）；`llama_build.log` 194 B、`llama_build2.log` 15,485 B、`llama_build3.log` 58,640 B、`llama_diag.log` 37,394 B、`llama_server.log` 6,682 B；`llama-v1.2.0.tar.gz` 41,286,370 B |

### 4.3 当前常驻推理服务（审计时存在，未停止/未重启）

| 项目 | 实测结果 |
|---|---|
| 进程 | PID `83784`，PPID `1`，用户 `wpp`，状态 `S`（sleeping），started `Fri 2026-12-25 12:24:56 CST`，已运行约 **8 小时 56 分** |
| 资源 | RSS 358,388 kB（约 350 MiB）；VSIZE 74,577,464 kB（约 71 GiB，lazy/mmap 映射）；46 线程；VmSwap 0 |
| 监听 | `127.0.0.1:8080`（**仅回环地址**），PID 83784 `llama-server`；`ss -ltnp` 确认 |
| 健康检查 | `GET http://127.0.0.1:8080/health` → `{"status":"ok"}`（只读 HTTP GET，无推理请求） |
| `/props` 摘要 | `n_ctx=8192`，`total_slots=1`，`model_ftype="Q4_K - Medium"`，`model_path=/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`，`modalities.vision=false`，chat template 为 Qwen4 Jinja 模板 |
| 启动方式 | 进程 PPID=1，stdout/stderr 指向 `/home/wpp/llama_server.log`；启动脚本 `/home/wpp/launch_server.sh`（526 B，`-rwxrwxr-x`，mtime 12:24）存在；**无 systemd unit、无 autostart、无 crontab**；当前不是 systemd 托管服务 |
| 进程 FD / GPU | `fd 3,4 -> /dev/dri/renderD128`，`fd 0 -> /dev/null`，`fd 1,2 -> /home/wpp/llama_server.log`，`fd -> /dev/udmabuf`；**无 `/dev/kfd` 打开** |
| 运行环境 | `/proc/83784/environ` 过滤 HSA/ROCM/HIP/VK/VULKAN/GPU/LLAMA/MESA/RADV 后为空 |

**启动脚本/进程实际命令行参数：**

```
/home/wpp/llama-src/build/bin/llama-server \
  -m /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --load-mode none --lazy-mode on --cache-ram 0 \
  -ot "per_layer_token_embd=CPU" \
  -ngl 99 --n-cpu-moe 40 --moe-cache-mib 11000 \
  -c 8192 -fa on --jinja -np 1 \
  -ctk f16 -ctv f16 -b 2048 -ub 1024 -t 20 \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --host 127.0.0.1 --port 8080
```

要点：Vulkan 全量 offload（`-ngl 99`）但 40 层 MoE 使用 `--n-cpu-moe 40` 与 `--moe-cache-mib 11000` 的 host MoE cache；`-ot per_layer_token_embd=CPU` 将 per-layer token embedding 放 CPU；开启 MTP 投机解码（draft-n-max 3）；F16 KV cache；单 slot、8K 上下文。

服务日志中有安全提示：`security: no API key is set and CORS allows all origins`；但服务绑定在 `127.0.0.1`，未监听外网。未读取/修改任何 API key。

### 4.4 模型文件

目录：`/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL/`（权限 `drwxr-xr-x wpp:wpp`）

| 文件 | 大小（字节） | 约合 | 权限 | mtime |
|---|---:|---:|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | 23.02 GiB | `-rwxr-xr-x` | 2026-12-24 20:05 |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | 10.73 GiB | `-rwxr-xr-x` | 2026-12-24 20:16 |
| `mmproj-BF16.gguf` | 902,822,144 | 861 MiB（0.84 GiB） | `-rwxr-xr-x` | 2026-12-24 20:18 |
| **目录合计** | **37,142,186,528** | **34.59 GiB（37.14 GB）** | `du -sh` 显示 35G | |

- 量化：文件命名标注 `UD-Q4_K_XL`；运行中 server 的 `/props` 报告 `model_ftype = "Q4_K - Medium"`。
- 分片结构：`00001-of-00002.gguf` 为主模型（24.72 GB），`00002-of-00002.gguf` 为 11.52 GB 第二分片（前序会话确认其为 engram/ngram 表；本次未重新解析张量表）；`mmproj-BF16.gguf` 为视觉投影（当前 server 未启用 vision）。
- 其他模型目录：
  - `/home/wpp/models/Qwen2.5-0.5B`（27M）：其中 `model.safetensors.incomplete`（16,490,596 B）显示该模型下载不完整；
  - `/home/wpp/models/ms_cache`（12M）：ModelScope 缓存。
- 全盘 home 下未发现其他 Qwen4/推理 GGUF（除 `llama-src/models/ggml-vocab-*.gguf` 的分词器测试词表，几十 KB–15MB）。

### 4.5 端口/服务/定时任务

- `ss -ltnp` 中与推理相关只有 `127.0.0.1:8080 llama-server pid=83784`。
- 其他监听端口：22（sshd）、53（systemd-resolved）、631（CUPS）、3389（gnome-remote-desktop）、2233/49152（mcode-webui）、49374（opencode-cli）；均非推理服务。
- `systemctl` 运行服务列表中无 llama/inference/ollama/vllm/sglang；用户级 systemd 也无相关单元；`~/.config/autostart` 无 llama 条目；`crontab -l` 无任务。
- 当前打开 `/dev/dri/renderD128` 的进程：GNOME 相关进程（5971、6012、6580、7049、7069、8201 等）以及 `llama-server` PID 83784；无其他推理进程。

---

## 5. 已确认事实与未知项

### 5.1 已确认

1. 目标机为 `wpp@192.168.31.121`（端口 22），密码认证；不是云主机 `43.138.57.105`，也不是 AMD Radeon Cloud 的 W7900D 实例。
2. OS：Ubuntu 26.04 LTS，内核 `7.0.0-56-generic`；Intel Xeon E5-2670 v2 10C/20T；60GiB 内存 + 11GiB swap；NVMe 根盘 469G，剩 218G；`ulimit -l = 8192 kB`。
3. GPU：PCI `05:00.0`，AMD Vega 20 `[1002:66a1]`，子系统 `1002:081e`，`amdgpu` 内核驱动；实际 VRAM total 17,163,091,968 B ≈ **16 GiB**；Vulkan/RADV 识别为 VEGA20；历史会话与架构组合支持 **gfx906 MI50 16GB** 结论。
4. 当前显存快照：VRAM 已用 14.78 GiB（92.5%，仅剩约 1.20 GiB）；GTT 已用 20.41 GiB；GPU 1654/1700MHz、温度 36–39°C、PPT 27W（低负载态，非空闲基线）。
5. 系统 ROCm 未安装（无 rocminfo/rocm-smi/amd-smi/hipcc/hipconfig，无 /opt/rocm，无 ROCm deb 包）；只有便携 PyTorch 2.7.0+rocm6.3 环境 `~/q4train`（自带 ROCm 6.3 动态库），且仅 `~/q4train/env.sh` 设置 `HSA_OVERRIDE_GFX_VERSION=9.0.6`。
6. Vulkan 可用：Mesa RADV 26.0.3，Vulkan 1.4.341，RADV VEGA20（deviceID 0x66a1）。
7. 当前 llama.cpp 是 **llama.cpp v1.2.0-dev + Vulkan 后端（GGML_VULKAN=ON、GGML_HIP=OFF）**，非 HIP；二进制位于 `/home/wpp/llama-src/build/bin/llama-server`，仅构建了 llama-server，无 llama-cli/llama-bench。
8. 已有常驻 `llama-server`（PID 83784，12:24:56 启动，监听 127.0.0.1:8080，health ok），使用 `Qwen4-35B-A3B-UD-Q4_K_XL` 两分片 + mmproj BF16，`--n-cpu-moe 40 --moe-cache-mib 11000 --spec-type draft-mtp`；非 systemd 服务，由 `/home/wpp/launch_server.sh` 脚本启动。
9. sudo 需密码（用户在 sudo 组，但无 NOPASSWD）；本次未使用 sudo。

### 5.2 未知/未验证（本次只读审计无法确认）

| 项 | 原因 / 影响 |
|---|---|
| `dmesg` 中 amdgpu/kfd/gfx 初始化与告警 | `dmesg` 对 wpp 返回“不允许的操作”（无权限），未用 sudo 绕过 |
| `rocminfo` 输出的精确 gfx target / LDS / CU 数 | 机器上无 rocminfo 命令，系统 ROCm 未安装 |
| 空闲状态下显存/频率/温度/功耗基线 | 现有 llama-server 常驻占用 VRAM 15.87GB；未停止/重启服务 |
| 持续负载下 tok/s、prefill/decode 延迟、温度/功耗/降频 | 本次严格只读、不做 GPU 基准或长跑任务 |
| 00001/00002 GGUF 内部张量/逐层量化类型比例 | 本次只查文件、server props 与元数据；未重新解析 GGUF 张量表 |
| 当前运行服务的吞吐/并发/最大可用上下文 | 未发送生成请求；`/props` 显示 n_ctx=8192、单 slot |
| 仅靠密码认证是否可长期维持 | 本机公钥登录被拒；如需免密，需要用户授权在目标机装公钥 |

---

## 6. P0 微基准 / 下一步需要用户确认的缺口

1. **现有服务占用与基准窗口**：当前 `llama-server` 占用 14.78 GiB VRAM（仅余约 1.2 GiB）和约 20.4 GiB GTT / 约 25 GiB host RAM。P0 微基准（Vulkan 计算/拷贝、HIP kernel、KV/专家缓存实验）不能与它抢占显存而不影响测试。需要用户确认：
   - 是否允许在某个时间窗口停止/重启现有服务以获取空闲基线？还是要求全程不动现有服务、只在剩余资源内做小规模测试？
   - 是否允许向现有 `127.0.0.1:8080` 发少量只读/短推理探测（当前只做了 `/health`、`/props`）？
2. **ROCm/HIP 工具链缺失**：系统没有 `/opt/rocm`、`hipcc`、`rocminfo`、`rocm-smi`、`amd-smi`；现有 gfx906 计算仅靠 `~/q4train` 的 PyTorch 自带 ROCm 6.3 运行库。若要编译/运行自研 HIP kernel 或使用 `rocminfo/rocm-smi`，需要安装 ROCm 开发包或提供工具链。需要用户确认：
   - 是否允许安装系统 ROCm/HIP 工具链（以及具体版本/来源，gfx906 是否要维持 HSA_OVERRIDE_GFX_VERSION=9.0.6）？
   - 若不允许安装，P0 是否先以 **Vulkan/RADV** 后端做微基准（当前已可用），HIP 路径暂缓？
3. **编译与短基准执行权限**：P0 需要编译最小测试程序/llama.cpp 变体并在目标机运行短时基准。需要用户确认：
   - 是否允许在 MI50 上创建目录、编译代码（写 NVMe，剩余 218G）、运行秒级到分钟级测试进程？
   - 推荐先构建在现有源码树外的新目录（如 `~/p0-bench`）还是允许使用现有 `~/llama-src`？现有服务器从 `llama-src` 运行，修改该目录可能影响生产二进制，建议避免改动。
4. **资源限制**：`ulimit -l` 仅 8192 kB、`open files` 1024。若 P0 需要 pinned host memory（大 MoE cache / DMA / RDMA / zero-copy）或大量 mmap 文件，需要确认是否允许提高 memlock/nofile（单进程 or 系统级配置）；这通常需要 sudo 或用户会话配置修改。
5. **sudo 与系统改动**：`wpp` 在 sudo 组但需要交互密码；dmesg 也被限制。任何驱动参数（如 `ppfeaturemask`、性能档）、sysctl、systemd 服务、ROCm 安装、udev 规则都需要用户明确授权和 sudo（或由用户本人执行）。
6. **正常推理基线**：如要冻结 OS/ROCm 基线，需在无当前服务占用时确认 `rocminfo` 的 gfx906 输出、显存空闲值、以及 saves 当前 `llama-server` 参数作为对照；本次已记录现状参数与启动脚本，但未做性能测量。

---

## 7. 只读合规说明

- 全程只在目标机执行读取类命令：读取系统信息、sysfs/procfs、软件包列表、配置/环境变量、文件路径/大小/权限、进程/端口、Vulkan 查询、只读 HTTP GET(`/health`, `/props`)。
- **未**安装或卸载任何软件包；**未**创建/修改/删除目标机上的文件；**未**修改环境变量/profile/sudoers/驱动参数；**未**重启或停止任何服务；**未**执行任何生成请求或 GPU 压测。
- 密码/密钥/token 未写入报告；报告不含任何凭据。
