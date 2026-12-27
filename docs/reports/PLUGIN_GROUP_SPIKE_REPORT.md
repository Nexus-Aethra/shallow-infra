# Shallow Infra 插件组 / 进程分裂 / 共享内存传输最小 Spike 报告

- 日期：2026-12-25
- 范围：Shallow Infra 架构 v0.3 §2.11（2.11.1–2.11.6）关键假设的**本地 Linux 原型验证**
- 状态：spike 原型，**不是**生产级插件组运行时；未做 GPU/HIP IPC、未集成 Clevis；本任务未写入 `ARCHITECTURE.md` / Clevis 仓库 / MI50 主机（仅只读参考 §2.11；运行期间观察到 `ARCHITECTURE.md` 被并发的架构修订任务更新，与本任务无关）
- 运行环境（本机，非 MI50）：Ubuntu 26.04.1 LTS，内核 `7.0.0-48-generic` x86_64，`nproc=20`，rustc/cargo `1.100.1`（`logs/env.log`）。本机 `ulimit -l=unlimited`；另在子 shell 中把 `ulimit -l` 降到 `8192` KiB（8 MiB）复测，见 §5。

本目录是独立 spike，与 Clevis / MI50 P0 任务无文件交集；报告里的所有吞吐/延迟都是**本机单次实测**，仅作相对参考，不是生产承诺。

---

## 1. 结论摘要

1. **组/manifest + 部署校验原型完成**：解析 `manifests/release.json` 与部署 JSON，按 §2.11.3 顺序做 fail-closed 校验；`PLACEMENT_VIOLATION / INVALID_PLACEMENT / HOT_RPC_FORBIDDEN / CHANNEL_MISMATCH / CHANNEL_HANDSHAKE_FAILED` 五类错误码均有正/负测试覆盖（33 个放置测试）。默认全组在 primary 同进程、显式 aux 组拆到 worker 均合法；`engine` 进 worker、把 aux 组放进 v-kernel 空间等被拒绝。
2. **同组 direct C ABI 动态加载示例可运行**：3 个真实 cdylib（`libsi_spike_plugin_a/b/cross.so`）由 host 通过 `dlopen/dlsym` 加载；B 通过 C 函数表 + `SiDirectStepV1` 借用指针 + 不透明句柄直调 A（无 JSON/serde/socket）；跨组同 ABI 插件（`sampler-aux`）被 B 的组校验以 `PLACEMENT_VIOLATION`（`SI_ERR_PLACEMENT=-2`）拒绝。发布构建下 B→A 转发约 **17.72 ns/call**（n=64，3,000,000 次），host→A 约 **11.49 ns/call**；仅作同组调用相对参考（同一主机重复运行会在十几 ns 范围内波动）。
3. **跨组两进程 shm 通道打通**：owner + worker 为同一测试二进制的两个进程；owner 在 `memfd_create` 区域中初始化 `si_shm_region_v1` 头 + 双向 SPSC ring + 4 个 tensor 槽，经 Unix `SOCK_SEQPACKET` + `SCM_RIGHTS` 传 memfd fd；worker 校验 magic/ABI/layout_hash/channel_id/slot 配置/epoch 后回 ready。**握手完成后两端关闭并 unlink bootstrap socket**，数据路径只持有映射指针（函数签名不接收 socket）；worker 死亡由共享内存心跳超时检测（无 socket EOF 可用）。
4. **数据/背压/故障测试全部通过**：1KiB ring 帧、64KiB tensor、4MiB tensor 内容与 checksum 全部校验；ring 回绕不覆盖未消费槽（满时 `Full` 超时）、tensor 槽耗尽返回 `NoSlot`、worker 中途死亡在 ~193 ms 内被检测、owner 心跳停止后 worker 自行退出、超限帧/张量拒绝、坏 checksum 被 worker 拒绝并 poison 通道、旧 seq 被拒绝。
5. **基准（release，本机，单次；主机噪声导致重复运行波动明显）**：1KiB ring 1.46M msg/s / 1.50 GB/s，p50 RTT 0.82 µs；64KiB tensor 8.54 GB/s，p50 RTT 10.31 µs；4MiB tensor 8.64 GB/s（2,060 msg/s），p50 RTT 569.3 µs。本地 memcpy 59.3 GB/s（4MiB）、checksum 14.7 GB/s（4MiB）作为成本分解基线。
6. **MI50 P0 的 `ulimit -l = 8 MiB` 约束（新增说明）**：本 spike 的 memfd + SCM_RIGHTS ring/tensor **不依赖 mlock / MAP_LOCKED**（源码 grep 为空，且把 `ulimit -l` 设为 8192 KiB 后 12/12 场景 + 16.86 MB 区域基准全部通过）；但如果后续 GPU/pinned 传输使用 `hipHostRegister`/HSA 锁页，8 MiB 上限会影响 pinned 区规模，降级/调参路线见 §5。
7. 复现脚本 `scripts/run_all.sh` 全部真实退出码为 0（`logs/exit_codes.txt`），`cargo test --workspace` debug 与 release 均 58 个测试全绿。

---

## 2. 目录结构与复现

```
plugin-group-spike/
├── Cargo.toml / Cargo.lock
├── manifests/
│   ├── release.json                 # 组/插件/接口/通道声明（spike 最小 schema）
│   ├── deployment.default.json      # 默认：全组在 primary 同进程
│   └── deployment.aux-split.json    # 显式：sampler/observability 拆到 aux-0 worker
├── crates/
│   ├── si-spike-abi/                # 跨 dylib 的 #[repr(C)] C ABI（vtable/handle/step）
│   ├── si-spike-plugin-a/           # cdylib：provider 插件（group engine）
│   ├── si-spike-plugin-b/           # cdylib：consumer 插件（group engine，含同组校验）
│   ├── si-spike-plugin-cross/       # cdylib：跨组诱饵（group sampler-aux）
│   ├── si-spike-core/               # 校验器、SHA-256、shm 布局/ring/tensor、bootstrap
│   ├── si-spike-direct/             # dlopen + direct 调用 demo/benchmark
│   └── si-spike-shm/                # owner/worker 两进程 shm 场景 + benchmark
├── scripts/run_all.sh               # 构建+测试+selftest+bench+8MiB memlock 复测
├── logs/                            # 真实命令输出与退出码（见 §7）
└── REPORT.md / README.md
```

复现（任选其一）：

```bash
cd plugin-group-spike
./scripts/run_all.sh                 # 全流程；退出码 0 表示所有步骤通过
# 或分步：
cargo build --workspace
cargo test --workspace               # 58 tests（debug）
cargo test --workspace --release
cargo build --workspace --release
./target/release/si-spike-direct --plugin-dir target/release
./target/release/si-spike-shm selftest
./target/release/si-spike-shm bench
bash -c 'ulimit -l 8192; ./target/release/si-spike-shm selftest'   # 8 MiB memlock 约束复测
```

依赖仅 `libc`（raw syscall/dlopen）与 `serde_json`（只在冷路径 manifest 解析用）；Linux 原语：`memfd_create`、`mmap(MAP_SHARED)`、`AF_UNIX/SOCK_SEQPACKET + SCM_RIGHTS`、`futex`、`poll`、`dlopen`。

---

## 3. 设计与实现

### 3.1 Manifest / 部署校验（§2.11.2–2.11.3）

- `ReleaseManifest`：`groups[{id, role:primary|aux, hot, process?}]`、`plugins[{id, kind, group, abi, interfaces[{name, direction:provide|require, transport:direct|shm|control-rpc, channel?, pointer_level?, hot?, expect?}]}]`、`channels[{id, abi, layout_hash, producer, consumer, ring_slots, max_frame_bytes, tensor_slots, tensor_slot_bytes, tensor_transports[]}]`。
- `Deployment`：`host_mode: standalone|embedded`、`processes[{id, kind: standalone|clevis-host|worker|vk-plugin, binary?}]`、`placements{group→process}`；部署 JSON 顶层出现 `channels/channel_overrides/layout_hash/abi/ring_slots/max_frame_bytes/tensor_slots/tensor_slot_bytes/slot_size/overrides` 任一键即拒绝（部署只能选进程，不能改 ABI/布局）。
- 校验顺序与错误码：

| 阶段 | 规则 | 错误码 | 测试示例（`crates/si-spike-core/tests/placement_tests.rs`） |
| --- | --- | --- | --- |
| 组图 | 同名 opposite-direction 接口中任一是 `direct`，两端插件必须同组；`pointer_level` 接口必须 `direct`，跨组同码；指针级接口声明 `shm/control-rpc` 拒绝 | `PLACEMENT_VIOLATION` | 普通 direct 跨组、pointer-level direct 跨组、pointer-level+shm、pointer-level+control-rpc |
| 组图 | `hot`（接口 `hot` 缺省继承组 `hot`）接口声明 `control-rpc` | `HOT_RPC_FORBIDDEN` | sampler hot 数据接口改 control-rpc；observability 组改 hot 且去掉接口 cold 覆盖 |
| 结构/放置 | `engine` 必须存在且 role=primary；其他组不得 primary；plugin.group 必须存在；组必须映射到已声明进程；`engine`/primary 组不得进 worker；任何组不得映射到 `vk-plugin` 进程；worker 进程必须有非空 `binary`；host_mode 与 primary 进程 kind 必须匹配（standalone→standalone；embedded→clevis-host）；唯一 primary 进程；重复 group/plugin/process/channel id 拒绝；未知组/进程映射拒绝 | `INVALID_PLACEMENT` | engine role 改 aux、engine 放 aux-0、未知进程、embedded 下映射 vk-plugin、host_mode 混用、缺 binary、缺映射、重复 id、第二 primary 组等 16 项 |
| 通道 | 频道 `abi==si_shm_v1`；`layout_hash` 必须等于按 slot 配置计算的 canonical SHA-256；producer/consumer 为不同合法组；ring_slots/tensor_slots/tensor_slot_bytes 为 2 的幂；`align(32+max_frame_bytes,128)`（即 ring slot stride）为 2 的幂；`tensor_transports` 必须含 `shm`；每个 shm 接口必须引用已声明 channel，方向与端点组匹配（provide→producer / require→consumer），每个 channel 恰好一对 provide/require（缺边、重复边拒绝）；接口 `expect` 中 abi/layout_hash/ring_slots/max_frame_bytes/tensor_slots/tensor_slot_bytes/direction/producer/consumer 必须与 channel 完全一致；direct/control-rpc 接口不得绑定 channel | `CHANNEL_MISMATCH` | layout_hash/abi/direction/ring_slots/tensor_slot_bytes 期望不一致；channel 配置与 hash 不一致；方向/端点错；缺 channel 引用；缺 consumer 边；重复 channel；无 shm transport；部署加 `channel_overrides` |
| 运行握手 | 见 §3.3 | `CHANNEL_HANDSHAKE_FAILED` | 5 个字段注入（layout_hash/abi/magic/slot_config/epoch）真实两进程被拒，owner exit 6 |

- 合法基线：`deployment.default.json`（engine+sampler+observability 全在 primary）通过；`deployment.aux-split.json`（sampler/observability→aux-0 worker）通过；embedded（primary=`clevis-host` + aux worker）通过；缺 `placements` 时回退到 manifest group.process 也通过。
- 说明：spike 校验器未实现签名 release 校验、IR/量化/后端架构校验、`DEVICE_BUSY`、`HOST_MODE_UNSUPPORTED`、完整 Clevis host-mode 能力检查（见 §6）。

### 3.2 同组 direct C ABI（真实 cdylib）

- 共享 ABI（`si-spike-abi`，无 Rust trait 跨库）：
  - `SiProviderVtableV1 { struct_size, abi_major/minor, group_id, plugin_id, create_handle(seed)->*mut c_void, eval_handle(handle, const SiDirectStepV1*)->i32, destroy_handle(handle) }`
  - `SiDirectStepV1 { step_id, input:*const f32, input_len, output:*mut f32, output_len }`（借用指针，只在同步调用期间有效）
  - `SiConsumerApiV1 { group_id, wire_provider(vtable)->i32, forward(input,output,len)->i32, opaque_roundtrip(seed,...)->u64, unwire() }`
- `plugin-a`（provider，group `engine`）：导出 `si_plugin_descriptor_v1`；opaque state 由 `create_handle` `Box::into_raw` 创建，`eval_handle` 对 `out[i]=in[i]*scale+bias` 原地计算；`destroy_handle` 释放。
- `plugin-b`（consumer，group `engine`）：`wire_provider` 先检查 `struct_size/abi/group_id`；provider group 不等于自身 `engine` 即返回 `SI_ERR_PLACEMENT` 且保持未接线（fail-closed）。成功后 `forward` 在栈上构造 `SiDirectStepV1` 直接调用 vtable；`opaque_roundtrip` 调 `create/eval/destroy` 不透明句柄。
- host `si-spike-direct`：`dlopen(RTLD_NOW|RTLD_LOCAL)` 三个 cdylib，`dlsym("si_plugin_descriptor_v1")`；验证 A/B 同组后接线；校验前向输出（n=64，seed 7）与 opaque handle checksum；unwire 后 forward 返回 `SI_ERR_UNWIRED(-3)`；再尝试接 cross 插件（group `sampler-aux`，同 ABI）→ `wire_rc=-2 (PLACEMENT_VIOLATION)`，forward 仍 `-3`；重新接 A 后恢复正常。
- 符号证据（`logs/plugin_symbols.log`）：3 个 cdylib 导出仅 `si_plugin_descriptor_v1`；未定义动态符号只有 std/libc 运行库（malloc/memcpy/.../`syscall@GLIBC`），**没有** `serde/json/socket/connect/sendmsg/recvmsg/memfd/shm_open`。
- 实测（`logs/direct_demo.log`，release，本机，3,000,000 次，n=64，含 64 元素乘加变换；仅相对参考）：

| 调用路径 | ns/call | calls/s | 说明 |
| --- | ---: | ---: | --- |
| B（consumer）→ A（provider vtable）`forward` | 17.72 | 56,441,439 | 经 C 函数指针 + 对栈上 `SiDirectStepV1` 的借用指针 |
| host → A `eval_handle`（opaque handle） | 11.49 | 87,007,980 | 直接 vtable 调用基线 |
| B→A 批量分布（5000×40） | min 17.27 / p50 17.52 / p90 18.27 / p99 30.05 / max 239.45 | — | 偶发 max 为调度抖动；本轮主机负载高于 §4.2 低负载轮次 |

### 3.3 跨组两进程 shm 通道

**角色与启动（冷路径）**

- 单一二进制 `si-spike-shm`：`owner` 与 `worker` 两个角色，owner 用 `current_exe()` spawn worker。
- owner 创建 0700 临时目录 + AF_UNIX `SOCK_SEQPACKET` listener（socket 文件 0600）；`memfd_create("si_shm_region_v1", MFD_CLOEXEC|MFD_ALLOW_SEALING)` → `ftruncate(16,859,136)` → best-effort `F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_SEAL` → `mmap(PROT_READ|PROT_WRITE, MAP_SHARED)` → 初始化 header/rings/tensor 描述符。
- owner spawn worker 后 `accept`；用一次 `sendmsg` 在 `SCM_RIGHTS` 控制消息里传 memfd fd，并附固定 176 字节 `SiHandshakeV1` 请求（magic/version/kind/status/abi/layout_hash/channel_id/epoch/ring_slots/max_frame_bytes/slot_size/tensor_slots/tensor_slot_bytes/region_size/owner_pid/worker_pid）。发送后 owner 立即关闭自己的 memfd fd（仅保留映射）。
- worker `connect` → `recvmsg(MSG_CMSG_CLOEXEC)` 取 fd 与消息；按本地期望（由 args 构造，含注入扰动）校验请求字段 → `mmap` 收到的 fd → 校验 region header、ring header、4 个 tensor 描述符状态。任一失败发送带 `reject_field` 的拒绝响应并退出 20；owner 收到拒绝/超时打印 `ERROR CHANNEL_HANDSHAKE_FAILED field=...` 并退出 6。
- 校验通过：worker 回 `HS_STATUS_OK` + worker_pid + 全部字段回显；随后 **worker drop socket**；owner 校验回显后 drop socket/listener 并删除 socket 目录；owner 置 region state `READY→RUNNING`。此后所有 `push_frame / wait_frame / tensor_write / tensor_begin_read` 只接受 `&ShmRegion`（映射指针），没有 socket 参数——这是“热路径不依赖 bootstrap socket”的结构性证据；失败/死亡检测改用共享内存心跳（worker 线程每 5–10 ms 写 `heartbeat_worker_ns`，owner 在 wait/重试循环里写 `heartbeat_owner_ns`）。

**共享区布局（默认配置，总 16,859,136 B ≈ 16.08 MiB）**

| 区域 | 偏移范围 | 大小 | 说明 |
| --- | --- | ---: | --- |
| `SiShmRegionV1` header | 0..4096 | 4 KiB | magic `SISHMR01`、ABI 1.0、state、epoch、channel_id[32]、layout_hash[32]、slot 参数、各段 offset、心跳、last_reject |
| req ring header `SiShmRingV1` | 4096..8192 | 4 KiB | magic `SIRING01`、ABI/epoch/channel/hash、slot 参数、head/tail/credits（各占独立 128B cache line） |
| resp ring header | 8192..12288 | 4 KiB | worker→owner ACK 方向 |
| req slot 数组 | 12288..45056 | 8×4096 | 每槽 = 32B `SiShmFrameV1` + ≤4064B inline payload |
| resp slot 数组 | 45056..77824 | 8×4096 | ACK 40B payload |
| tensor 描述符表 | 77824..81920 | 4×256B（占 4 KiB） | `SiShmTensorDescV1` |
| tensor 数据槽 | 81920..16859136 | 4×4 MiB | 每槽 4MiB；4KiB 对齐；存的是相对 offset |

- **默认 `ChannelLayout`**：`ring_slots=8, max_frame_bytes=4064, ring_slot_size=4096 (2^12), tensor_slots=4, tensor_slot_bytes=4MiB`；canonical 字符串 `si_shm_layout_v1;frame_header=32;ring_slots=8;max_frame_bytes=4064;slot_size=4096;tensor_slots=4;tensor_slot_bytes=4194304;tensor_align=4096;tensor_transports=shm`，`layout_hash=sha256:ec6a38…bc91`（与 `manifests/release.json` 一致并做静态一致性校验）。`channel_id=sha256("si-spike/logits-ring/release-0.1.0-spike/placement-default")`。
- **为什么 64KiB 走 tensor 槽而不是 ring**：按 §2.11.5 的 32B frame header 中 `payload_len` 是 `u16`，且我们保持 ring slot stride 为 2 的幂（4096），所以 ring 内联只到 4064B（1KiB 帧走 ring）；64KiB/4MiB 均通过 tensor 槽（producer 一次 memcpy 进槽，consumer 原位校验，零拷贝读取）。如果未来要求 64KiB 内联 ring，需要 ABI 调整（`payload_len: u32` 或 64KiB+ 槽 stride），见 §6。
- 共享结构只存 offset/slot id/seq，不存裸地址；两端映射地址可以不同（同一 memfd 两进程各自 mmap）。
- **SPSC ring 语义**：`head`（consumer 索引）/ `tail`（producer 索引）为单调 u32（回绕安全，差值 ≤ slot_count），`credits` 原子计数同步维护。producer：`tail-head < slot_count` 才取槽 → 写 32B frame（`seq=tail+1, kind, flags, payload_len, tensor_slot, aux`）+ payload → `credits--` → `tail.store(Release)` → `FUTEX_WAKE`。consumer：acquire 读 tail → 校验 `seq == head+1`（旧/重复 seq 直接 `ProtocolViolation` + `state=FAILED`）、payload_len ≤ max、kind 与 tensor_slot 合法性 → 读槽内数据 → release 写 `head+1`、`credits++`，满时唤醒 producer。满时 producer 只做有界等待（deadline），绝不覆盖未消费槽。
- **帧/ACK**：req ring `KIND_DATA`（inline，`aux=checksum64(payload)`）或 `KIND_TENSOR`（`payload_len=0, tensor_slot, aux=desc.seq`）；worker 回 resp ring `KIND_ACK`，payload 为 40B `SiAckV1 {req_seq, status, kind_echo, checksum, nbytes, tensor_slot, reserved}`。owner 校验 `frame.aux==ack.req_seq` 与 checksum/nbytes/slot。
- **tensor 槽状态机**：`FREE →(CAS) WRITING → READY → READING → FREE`。producer `tensor_write`：查 FREE 槽 CAS→WRITING，写数据（单次 memcpy）、填 `epoch/seq/offset/nbytes/dtype/rank/dims[8]/strides[8]/checksum`，release-store READY；consumer `tensor_begin_read`：acquire READY，校验 transport=host-shm、epoch、seq==frame.aux、offset==槽预期偏移、nbytes∈(0,slot_bytes]、dtype=f32、dims 连乘×4==nbytes、strides 连续、在槽内原位重算 checksum==desc.checksum，然后 READY→READING；`finish` 置 FREE。校验失败 → `mark_failed`（state=FAILED, last_reject 记录状态码），旧 epoch/旧槽不复用。`epoch` 在 region header 与两个 ring header 冗余保存，每次重启由 owner 传入新 epoch 建新 memfd。
- **等待策略（避免 100% 忙等）**：空 ring 时 consumer 先做 512 次 `spin_loop` 的有界短自旋（微秒级），然后 `FUTEX_WAIT`（跨进程共享映射，非 PRIVATE 变体）等待 `tail` 变化，切片 ≤10 ms（用于心跳/状态检查）；producer 满时在 `head` 上 `FUTEX_WAIT`（切片 ≤2 ms）；写入/释放只在需要时 `FUTEX_WAKE`（consumer 释放时仅当释放前 ring 满才 wake）。worker 心跳线程每 5–10 ms 更新一次时间戳；owner 等待循环更新 owner 心跳。
- **内存序**：所有 head/tail/credits/state/心跳/desc.state 使用 `Acquire/Release` 原子；数据字段在 release-store 发布后由对端 acquire 读取；初始化结束 `fence(SeqCst)`。未做形式化验证（spike 局限）。
- **校验/负向注入**：worker 参数 `--bad-layout-hash / --bad-abi / --bad-magic / --bad-ring-slots / --bad-epoch` 分别扰动本地期望，由握手/头校验以对应 `reject_field` 拒绝；`--die-on-first-frame-ms N` 在收到首帧后不 ack 并 `_exit(99)`；`--stall-first-ms` 用于背压；`--owner-timeout-ms` 用于 owner 死亡检测。

### 3.4 场景与错误码（真实两进程）

| 场景 | 行为 / 实测输出 | 退出码 | 日志 |
| --- | --- | ---: | --- |
| `basic` | 握手；1KiB ring ×12（跨 8 槽回绕）、4064B 最大内联 ×2、64KiB tensor ×8（2 批×4 槽流水）、4MiB tensor ×5（4 流水 + 1 复用）；所有 seq 单调、ACK checksum 全对、槽全释放、正常 shutdown | 0 | `logs/shm_selftest.log` |
| `basic --epoch 2` | 新 memfd、新 epoch 的独立通道重跑通过 | 0 | 同上 |
| `backpressure` | 小布局（ring 2 槽 / tensor 2 槽）；worker 先停 300 ms；第 3 个 ring 帧 25.1 ms 超时返回 `Full`，重试 ~275.0 ms 后成功；第 3 个 64KiB tensor 25.0 ms 超时 `NoSlot`，重试 ~275.1 ms 后成功；5 个 ring 帧 / 3 个 tensor 的 checksum 全部吻合（未被覆盖/丢失） | 0 | 同上 |
| `death` | 首帧后 worker 40 ms 不 ack 并 `_exit(99)`；owner 心跳超时 150 ms，在 `detected_ms=193.4` 判定 `PeerDead`（worker_exit=Some(99)），期间无 socket 可读 | 7（预期错误） | 同上 |
| `idle` | 600 ms 无数据；worker CPU ticks=0，`cpu_pct=0.00`（阈值 5%） | 0 | 同上 |
| `oversize` | 内联 4065B > 4064 返回 `TooLarge`；tensor 4MiB+1 返回 `TooLarge`（本地发布前拒绝） | 8（预期错误） | 同上 |
| `corrupt` | owner 故意传错误 checksum，worker 校验不符：回 `ack_status=1`（CHECKSUM_MISMATCH）、`channel_state=5 (FAILED)`、`last_reject=1`、worker exit 21；owner 收到拒绝 ACK | 9（预期错误） | 同上 |
| `handshake-mismatch --bad-*` | 5 个字段分别被 worker 拒绝（见下表），owner `ERROR CHANNEL_HANDSHAKE_FAILED field=…` | 6（预期错误） | 同上 |
| `owner-death` | owner 停止更新心跳（e2e 中直接 SIGKILL owner）；worker 在 150 ms 心跳超时后自行退出 30；测试轮询 `/proc` 确认 worker 消失 | 0（正常跑）/ e2e 杀 owner | `logs/test_debug.log` / `test_release.log` |

握手字段注入对应实测：

| worker 注入 | owner 观察到 | owner exit |
| --- | --- | ---: |
| `--bad-layout-hash` | `CHANNEL_HANDSHAKE_FAILED field=layout_hash` | 6 |
| `--bad-abi` | `field=abi` | 6 |
| `--bad-magic` | `field=magic`（region header magic 不符） | 6 |
| `--bad-ring-slots` | `field=slot_config` | 6 |
| `--bad-epoch` | `field=epoch` | 6 |

核心库单元测试额外覆盖：握手消息逐字段破坏（magic/abi/layout_hash/ring_slots/tensor_slot_bytes/epoch/channel_id）、region header 逐字段破坏、ring 回绕与满时不覆盖、stale seq 拒绝并 poison、超限 payload/bad tensor slot、64KiB/4MiB tensor 写入→零拷贝读→复用、tensor 槽耗尽与恢复、tensor 位翻转被 checksum 捕获、心跳单调性。

---

## 4. 测试与基准结果（真实输出）

### 4.1 测试

`cargo test --workspace`（debug 与 release 均通过，`logs/test_debug.log` / `logs/test_release.log`）：

| 测试集 | 数量 | 结果 |
| --- | ---: | --- |
| `si-spike-core` 单元测试（sha256 / layout / checksum / bootstrap / ring / tensor） | 15 | ok |
| `si-spike-core` `placement_tests`（正/负错误码） | 33 | ok |
| `si-spike-direct` `direct_e2e`（dlopen、同组接线、跨组拒绝、bench） | 1 | ok |
| `si-spike-shm` `e2e`（basic/epoch2、backpressure、death、idle、oversize、corrupt、5 种握手 mismatch、owner-death、selftest） | 9 | ok |
| **合计** | **58** | **全绿** |

`si-spike-shm selftest`：12/12 PASS（`SELFTEST_SUMMARY total=12 failed=0`，`logs/shm_selftest.log`）。

### 4.2 吞吐与延迟（`logs/shm_bench.log`，release，本机，单次）

条件：同一二进制两进程（owner + worker），memfd 区域 16,859,136 B；每帧都在 worker 校验 checksum 并 ACK，owner 校验 ACK；吞吐循环带窗口流水（1KiB：window=8 槽；64KiB/4MiB：window=4 tensor 槽）；延迟为单帧在途 RTT（发送→ACK 收到，含 producer 拷贝/checksum 与 worker checksum/ACK）。GB/s 为十进制（bytes/ns）。

本地基线（同进程单线程，`pattern` buffer）：

| 基线 | 64KiB | 4MiB |
| --- | ---: | ---: |
| `memcpy` | 80.11 GB/s | 59.26 GB/s |
| `checksum64`（4-lane 非加密） | 13.97 GB/s | 14.71 GB/s |

跨进程通道：

| 大小/路径 | 吞吐 | 延迟 RTT（µs） | 备注 |
| --- | --- | --- | --- |
| 1KiB inline ring | 1,462,529 msg/s；1.498 GB/s（300,000 帧 / 205.12 ms） | min 0.65 / p50 0.82 / p90 1.10 / p99 1.17 / max 8.74 / mean 0.92（2000 样本） | 2×futex wake + 每帧 1024B checksum + 40B ACK |
| 64KiB tensor 槽 | 130,327 msg/s；8.541 GB/s（24,000 帧 / 184.15 ms） | min 9.79 / p50 10.31 / p90 10.64 / p99 13.34 / max 16.74 / mean 10.40（800 样本） | producer 单次 memcpy 进槽；worker 原位 checksum |
| 4MiB tensor 槽 | 2,060 msg/s；8.641 GB/s（512 帧 / 248.52 ms） | min 486.36 / p50 569.33 / p90 1041.74 / p99 1301.82 / max 1382.54 / mean 676.41（200 样本） | 同上；4 槽流水 |

解读与限制（不夸大）：

- 4MiB 端到端 8.64 GB/s 远低于同轮单线程 `memcpy` 基线 59.3 GB/s：数据路径包含 **producer 一次 memcpy 进槽 + worker 对整块 4MiB 重算 checksum + ring/ACK/futex 同步**；同轮 worker checksum 基线 14.7 GB/s（4MiB）是单侧硬上限之一，且两进程同时读写同一块内存会争用带宽/缓存。即“单次拷贝进共享槽、consumer 零拷贝读”，不是双端零拷贝，也不能与裸 memcpy 比较。
- 64KiB 单帧 RTT p50 10.31 µs ≈ 64KiB memcpy + checksum + 两进程调度/futex/ACK 开销。1KiB p50 0.82 µs 表明小帧热路径接近内存级同步往返。
- 4MiB RTT 分布有长尾（p50 0.57 ms vs p90 1.04 ms）：与两进程调度、首次触及页、DDR 带宽波动有关；本次未绑核、未预 fault、未调 realtime 优先级。
- 采样次数有限（1KiB 2000、64KiB 800、4MiB 200 次延迟样本；吞吐单次运行 ~0.15–0.25 s）；仅作本机相对参考，**不是生产承诺**。
- 测试机是 agent 主机（非 MI50，无 GPU），本机负载有波动：**同一主机重复运行时数值波动明显（可达约 2×，如 1KiB 吞吐 1.46M vs 2.39M msg/s、4MiB memcpy 基线 59 vs 93 GB/s）**；报告表格引用的是当前 `logs/shm_bench.log` 这一轮的单次结果。

---

## 5. MI50 P0 约束补充：`ulimit -l = 8 MiB` 与 memlock 分析

背景补充（来自 MI50 P0 实测）：目标 MI50 主机 `ulimit -l = 8 MiB`（8192 KiB），且无免密 sudo；跨进程共享内存/pinned tensor 区如后续需要 memlock/注册会受 8 MiB 限制。**memfd/shmem 的页缓存路径不等同于锁页**。

1. **本 spike 是否依赖 mlock**：不依赖。代码只调用 `memfd_create(MFD_CLOEXEC|MFD_ALLOW_SEALING)`、`ftruncate`、`mmap(MAP_SHARED, PROT_READ|PROT_WRITE)`、`SCM_RIGHTS` fd 传递、futex；没有 `mlock/mlockall/MAP_LOCKED/SHM_LOCK/SHM_HUGETLB`。`logs/mlock_scan.log` 为空，脚本记录 `mlock_scan exit=0`；`logs/plugin_symbols.log` 中插件没有 memfd/socket/sendmsg/recvmsg 相关导入（未定义符号仅 std 运行库与 libc 通用项，如 `memcpy/malloc/syscall@GLIBC`）。
2. **8 MiB memlock 下实测可用**：在子 shell 里 `ulimit -l 8192`（日志显示 `memlock_kib_after_set=8192`）后运行：
   - `si-spike-shm selftest`：12/12 PASS（exit 0，`logs/shm_selftest_ulimit8m.log`）；
   - `si-spike-shm bench`：exit 0，**16,859,136 B（≈16.08 MiB）memfd 区域 > 8 MiB 仍完整工作**；1KiB 2,393,440 msg/s / 2.451 GB/s、64KiB 10.902 GB/s、4MiB 9.782 GB/s；p50 RTT 0.82 / 10.28 / 564.36 µs（`logs/shm_bench_ulimit8m.log`；与 §4.2 的差异属于共享主机负载波动，不代表解除 memlock 带来性能提升，不作绝对值承诺）。
   - 这说明该 shm 路径只占用普通 shmem/tmpfs 页（按需 fault，可被回收/换出到 swap），不占 `RLIMIT_MEMLOCK`，不需要 `CAP_IPC_LOCK` 或 sudo。**注意**：本复测是在 agent 主机上通过降低 soft limit 模拟；未在 MI50 主机上实际执行（按任务要求本轮不碰 MI50）。
3. **对后续 GPU / pinned 路径的影响与降级/用户调参项**：
   - 若未来把 host tensor 区改为 `hipHostRegister`/HSA 锁页或 `mlock` 的 pinned 区，通常会计入 `RLIMIT_MEMLOCK`（Linux 上 pinned user pages 计入 memlock；HIP/HSA 在 ROCm 6.3.3 + MI50 上的具体记账行为**未验证**，需 P0/P4 实测）。在 8 MiB 上限下，扣除进程已有锁页后，可用 pinned 区显著小于 4×4 MiB=16 MiB，更远小于 11 GiB host MoE cache。
   - 因此默认降级顺序应为：① **host 侧跨进程大张量走 memfd/shmem 非锁页共享区**（本 spike 已验证路径，零 memlock，单次 memcpy 进槽、对端零拷贝读）；② **pinned 预算只保留小块**（≤8 MiB 内，如 doorbell/描述符/小 staging 环，建议 manifest 声明 pinned 上限并在握手时读取 `RLIMIT_MEMLOCK` 校验，超出即拒绝而不是静默失败）；③ 需要 GPU 显存共享时走 HIP IPC handle（设备显存映射通常不占 host `RLIMIT_MEMLOCK`，但跨进程同步/event 能力在 MI50+ROCm 6.3.3 上仍待 P0/P4 验证）；④ 若确实需要更大 pinned 区：由用户授权通过 systemd unit `LimitMEMLOCK=infinity` 或登录 `limits.conf` 调高（MI50 无免密 sudo，属**用户调参/授权项**，不能由运行时静默提权）；或接受 pinned 不足时显式走非锁页 shm + H2D/D2H 拷贝并把拷贝带宽计入预算，若都不满足则该通道拆分应被启动校验拒绝（manifest `tensor_transports` 已声明 `["shm","hip-ipc","pinned-shm"]`，建议未来加 `CHANNEL_TRANSPORT_UNAVAILABLE`）。
   - spike 的 manifest 校验要求 `tensor_transports` 含 `shm`，正是为了保证在 pinned/GPU IPC 不可用或被 memlock 限制时仍有可用的 host 共享路径；GPU 热路径默认仍留在 `engine` 同组同进程，不依赖跨进程拆分。

---

## 6. 未包含 / 局限

- **未做 GPU/HIP IPC**：未调用 HIP/ROCm/HSA，未验证 `hipIpcGetMemHandle/hipIpcOpenMemHandle`、跨进程 event/stream 同步、pinned memory 或显存映射；manifest 中的 `hip-ipc`/`pinned-shm` 仅是声明与校验占位，运行时只实现 host `shm`。GPU 跨进程能力需等 P0/P4。
- **未做 Clevis 集成**：未改 Clevis 仓库，未实现 embedded `clevis-host` / kernel-public 服务 / v-kernel 白名单的运行时接入；embedded 只是 placement 校验层的 host_mode/process kind 规则。
- **不是 Shallow Infra 运行时**：没有真实插件注册/生命周期、没有多级调度、没有 KV cache/MoE/模型执行、没有多通道/动态通道/多租户、没有签名 release 校验；`manifests/release.json` 是手写最小结构。
- **Linux/Unix-only**：依赖 `memfd_create`、`SCM_RIGHTS`、`SOCK_SEQPACKET`、`futex`、`mmap MAP_SHARED`、`dlopen`；未在 Android/macOS/Windows 验证，不保证可移植。`memfd`/SCM_RIGHTS 依赖内核与同 UID 权限（socket 目录 0700、socket 0600、memfd CLOEXEC）；未做跨 UID/安全沙箱隔离。
- **无硬件内存保护**：两端都把整块 region 映射为 `PROT_READ|PROT_WRITE`（双方都要写自己的 ring head/tail/ACK、tensor 槽状态），未把 consumer 的 tensor 数据段单独 `mprotect(PROT_READ)`；协议校验能发现越界描述符/长度/校验和错误，但不能阻止同 UID 恶意 peer 写坏共享区。
- **故障检测**：为了证明热路径不依赖 socket，握手后关闭了 bootstrap socket，因此死亡检测用共享内存心跳超时（150 ms 测试阈值，检测实测 ~193 ms）而非 socket EOF 即时通知；未做 `SIGKILL` 下写一半的 tensor 槽恢复实演（只有 stale seq / checksum / state 校验单测与 worker `_exit` 注入），未做完整 supervisor 自动重启/新 epoch 恢复流程；心跳线程用 `sleep`，不是实时调度。
- **吞吐/延迟测量**：单次运行、未绑核、未预 fault、未用 perf/硬件计数器；checksum 为非加密 64-bit hash（仅检测撕裂/损坏）；延迟是 RTT 而非单向；4MiB 走 tensor 槽而非 inline ring；64KiB 走 tensor 槽（见 §3.3 说明）；本机有噪声，结果仅作相对参考。
- **校验器细节**：接口配对按同名 opposite-direction 配对，未覆盖真实 release 中更复杂的能力/版本协商；`layout_hash` 采用 spike 自定义 canonical 字符串的 SHA-256（真实系统应含布局+op set 等）；deployment 覆盖检测仅扫描顶层禁用键；无 `DEVICE_BUSY`、`HOST_MODE_UNSUPPORTED` 等其余错误码实现。
- **资源/限制**：本机 `ulimit -l=unlimited`，已在子 shell 降为 8192 KiB 复测通过；未做低内存 cgroup / OOM / swap 压力测试；未测 hugepage/NUMA 绑定。
- **代码规模/工程化**：单通道单实例、手写 CLI/JSON 解析、少量 `unsafe` 共享内存访问（已用 const assert 固定结构大小 32/40/176/256/512 字节），未做 fuzz/loom/模型检验；无 CI 集成。

---

## 7. 复现结果与日志索引

`scripts/run_all.sh` 真实退出码（`logs/exit_codes.txt`）：

| 步骤 | 命令 | exit |
| --- | --- | ---: |
| build_debug | `cargo build --workspace` | 0 |
| test_debug | `cargo test --workspace` | 0 |
| build_release | `cargo build --workspace --release` | 0 |
| test_release | `cargo test --workspace --release` | 0 |
| direct_demo | `target/release/si-spike-direct --plugin-dir target/release` | 0 |
| shm_selftest | `target/release/si-spike-shm selftest` | 0 |
| shm_bench | `target/release/si-spike-shm bench` | 0 |
| shm_selftest_ulimit8m | `ulimit -l 8192; si-spike-shm selftest` | 0 |
| shm_bench_ulimit8m | `ulimit -l 8192; si-spike-shm bench` | 0 |
| plugin_symbol_check | 扫描 cdylib 未定义符号（无 serde/json/socket/sendmsg/recvmsg/memfd） | 0 |
| mlock_scan | 扫描 crates/ 源码（无 mlock/MAP_LOCKED/SHM_LOCK） | 0 |
| **OVERALL** | | **0** |

单项失败场景（预期非零退出码）已在 selftest / e2e 中验证：oversize=8、corrupt=9、death=7、5 种 handshake-mismatch=6。

日志文件（`logs/`）：

- `env.log`：环境（内核、rustc/cargo、nproc、ulimit）
- `build_debug.log` / `build_release.log` / `test_debug.log` / `test_release.log`
- `direct_demo.log`：dlopen/direct 调用、跨组拒绝、direct benchmark
- `shm_selftest.log` / `shm_bench.log`
- `shm_selftest_ulimit8m.log` / `shm_bench_ulimit8m.log`（8 MiB memlock 约束复测）
- `plugin_symbols.log`：cdylib 导出/未定义动态符号
- `mlock_scan.log`（空，表示无 mlock 调用）
- `exit_codes.txt` / `commands.log`

---

## 8. 后续建议

1. **MI50 P0/P4 专项**：在目标机 ROCm 6.3.3 + gfx906 上验证 HIP IPC handle 映射与跨进程同步（event/stream 或 device→host doorbell），同时实测 `hipHostRegister`/pinned staging 与 `RLIMIT_MEMLOCK=8MiB` 的相互作用；若 pinned 申请失败或 GPU IPC 不同步，按 §5 降级为非锁页 memfd shm + 显式 H2D/D2H，并在启动校验拒绝无可用 transport 的拆分。
2. **运行时集成**：把本校验器思路并入真实 release manifest 签名/验证管线，补 `CHANNEL_TRANSPORT_UNAVAILABLE / DEVICE_BUSY / HOST_MODE_UNSUPPORTED`；接入 standalone 主进程 + `shallow-infra-worker` supervisor 的 epoch 重启/清理；默认保持 engine 主组同进程，只对显式声明的 aux 组（sampler/observability 等）启用 shm 拆分。
3. **shm ABI 强化**：若需要 >4KiB inline ring 帧（如 64KiB ring），评估将 `payload_len` 扩为 u32 或使用多档 ring 槽；增加 consumer 只读 tensor 映射（分段 mprotect）、写入半帧/崩溃恢复的故障注入测试、prefault/绑核后的稳定性 benchmark、长稳/背压压力测试；可选把每帧 futex wake 改为批量 doorbell 或混合自旋策略，但需保留 idle CPU 约束。
4. **对照组**：在真实 sampler aux 拆分时，记录同组 direct 与跨进程 shm 的每 step 开销差与端到端 token 延迟影响；验证 GPU 热路径留在 engine 组时的数值/性能一致性。

---

*本报告只声明已实际运行并记录于 `logs/` 的结果；所有未验证项（GPU IPC、MI50 真机 8MiB 复测、Clevis 集成等）均按“未包含/待验证”列出，不宣称生产完成。*
