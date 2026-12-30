# 官方构建脚本并行化报告（2026-12-30）

## 背景
此前官方构建脚本（`memory/build_memory.sh`、`engine/build_engine_core.sh`、`model`/`backend` 的 `build_clevis_plugin.sh`）均用 shell `for` 循环逐个串行编译 `.o` / `.cpp`：backend 全量约 2.5–3.5 分钟，model 全量约 2.5 分钟，`engine_core`（含自动重编 memory 与两个 legacy 大 TU）叠加 model 重编一次要 5–8 分钟，严重阻碍迭代速度。

## 方案
1. 新增共享 bash 库 `scripts/parallel_build_lib.sh`（62 行）：
   - `si_parallel_jobs`：读取 `BUILD_JOBS` 环境变量（默认 `min(nproc, 20)`），非法值（非正整数）明确报错退出。
   - `si_parallel_run <jobs> <log_dir> <array_name>`：用 nameref 读取命令字符串数组，按每批不超过 `jobs` 个子进程并发执行；任一批次出现非零退出时，打印所有失败任务的完整 stderr 并返回 1（脚本 `set -e` 随即终止链接）。所有批次结束才进入链接，产物只在编译全过后生成。
   - 命令字符串由调用方用 `printf -v qcmd '%q ' "${cmd[@]}"` 对参数数组做 bash 安全转义生成，无引号拼接或空格注入风险。
2. 接入 4 个多 TU 构建脚本：
   - 链接顺序严格保持原脚本定义：调用方按原顺序独立构造 `OBJS`（不按任务完成顺序），链接参数一字不变；engine_core 仍把 `mem_legacy_vram_manager.o` / `mem_vram_adapter.o` 排在 `${OBJS[@]}` 之后。
   - 保持每次全量重编语义（不做未追踪头文件依赖的增量跳编），避免跨 TU 结构体 ABI 混用。
   - backend 从“源码一次传给链接命令”改为先并行 `hipcc -c` 生成 `.o`（编译 flag 与原完全一致），再用原链接 flag 与 `-Wl,--wrap=hip*` 单次链接。
   - 所有既有 `nm` 导出符号门禁原封保留。
   - engine 插件本身只有 1 个 `.cpp`，未改脚本，自动受益于 `ensure_engine_core.sh` / backend / model 并行化。

## 实测编译耗时（同一台 20 核工作站）
- backend 全量：**24.1 s**（`user` CPU 时间 170 s，原串行约 150–210 s）。
- model 触发 engine_core（含 memory）自动重编 + model 全量：**49.5 s**（原串行约 300–480 s）。
- engine 插件完整构建链（触发 core + model + engine 插件编译，缓存已存在 backend）：**32.6 s**。

## 验证
1. **边界与失败传播**：`BUILD_JOBS=abc/0` 正确拒绝、`BUILD_JOBS=3` 生效；注入 `exit 7` 编译失败时 `si_parallel_run` 返回非零且输出捕获到 `stderr` 文本。
2. **W1 测试**：`SI_MEMORY_BUILD_LEGACY_STATIC=1 bash engine/tests/run_w1_tests.sh`（覆盖静态库并行分支）→ `ALL GREEN`。
3. **ABI 等价**：并行构建产物与主仓库串行正式 `.so` 对比 `nm -D --defined-only`：
   - model 导出符号 **0 差异**；
   - backend 除 HIP 编译器按编译单元生成的内部 BSS 注册句柄 `__hip_cuid_*`（两侧均为 28 个，因 TU 内部临时文件名哈希不同而不同）外，**其余动态符号 0 差异**。
4. **整模型 A/B（340 greedy tokens，零 LD_PRELOAD，GPU flock 内 A1 B1 A2 B2）**：
   - 主仓库串行产物 A1/A2：19.138 / 19.816 ms/token（52.25 / 50.46 TPS）；
   - 并行构建产物 B1/B2：19.949 / 19.778 ms/token（50.13 / 50.56 TPS）；
   - 4 轮 340 个 greedy `ids` **100% 一致**，`mode_a_enabled=true`。
