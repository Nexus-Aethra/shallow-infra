# Qwen4 自研推理引擎（CPU 参考 + gfx906 HIP 热路径）— 2026-12-27

> **2026-12-27 晚更新（优先阅读）**：本报告为白天的引擎首通记录。晚间已完成：① QSA indexer 张量名根因修复并在真实权重下激活（见 `QSA_INDEXER_20261227.md`）；② 专家静态前 N 层 `SI_GPU_EXPERT_LAYERS` 已被**预测驱动的动态专家槽位缓存**取代（该变量废弃，见 `DYNAMIC_EXPERT_CACHE_20261227.md`，注意区分预测策略与槽位管理、LRU 仅兜底）；③ 引擎已内嵌进纯 C++ qwen4-core 插件并完成 v11 Clevis RPC E2E（见 `CPP_PLUGIN_V11_QWEN4_CORE_20261227.md`）。**MTP 仍未实现**（见 `MTP_LANDING_PLAN_20261227.md`）。下文关于 `SI_GPU_EXPERT_LAYERS=all`、“QSA/MTP/动态缓存/RPC 待实现”的表述为当时状态，保留作历史，以晚间四份报告与 `docs/STATE.md` §4.5.1 为准。

## 结论

- 位于 `/home/wpp/shallow-infra/engine/` 的 C++17 自研引擎已能在 Qwen4-35B-A3B（`qwen4exp`，UD-Q4_K_XL 两分片 GGUF）上完成真实前向与 greedy 生成；模型结构、量化反量化、tokenizer 全部为 Shallow Infra 自有代码，不链接/调用 ggml/llama.cpp。
- 修复了 MoE routed 分支的根因：`quant.hpp` 中 Q5_K 的 `qh`（32 B）与 `qs`（128 B）指针顺序写反，导致 `ffn_down_exps`（Q5_K）全错。修正后 `ffn_moe_out` 与 llama.cpp 参考 cosine 0.9998+，最终 logits argmax 与参考一致。
- 在 MI50（gfx906/AMD Radeon Pro VII，16 GB）上新增 `--gpu` 可选热路径：将非专家量化权重（413 个 tensor，2,172 MiB）上传到 HBM，复用 gfx906 helper 的 Q8_0/Q4_K/Q5_K/Q6_K GEMV；可用环境变量 `SI_GPU_EXPERT_LAYERS=N|all` 再按层上传 routed experts（实测可装入 27 层，合计约 15.3 GB）。
- 验证：prompt `"The capital of France is"`，16 token greedy 输出与 llama.cpp CPU 参考完全一致：` Paris. The capital of France is not London. Therefore, the capital of France`；GPU 结果与 CPU 结果的 logits cosine 1.000000000、max abs diff ≤2.0e-5（--gpu） / 1.6e-5（--gpu + 27 expert layers），生成输出逐 token 一致。
- 性能（10 线程 CPU；MI50 单卡）：CPU 参考约 430 ms/token；`--gpu`（非专家）约 230 ms/token（gpu_calls=383，cpu_calls=1032）；`--gpu` + `SI_GPU_EXPERT_LAYERS=all`（27 层专家）约 170–200 ms/token（gpu_calls=1031，cpu_calls=384），启动加载约 5.7 s（含约 15 GB 权重上传）。单次进程退出后无 KFD 进程与引擎进程残留；`rocm-smi --showmeminfo vram` 的 Used 读数在驱动侧有波动（实测约 10–100 MB，此前同机基线记录为 482,975,744 B），应按同机同时刻读数核对。

## CPU 参考引擎

- 文件：`engine/quant.hpp`、`gguf.hpp`、`tokenizer.hpp`、`qwen4.hpp`、`qwen4.cpp`、`main.cpp`、`gpu.hpp`、`gpu_hip.cpp`、`build_engine.sh`。
- 40 层 trunk（忽略 MTP layer 40）：HC attention/FFN mix、30 层 GDN（delta-rule + 因果 dilated conv）、10 层 QSA（dense causal attention <=2048 token）、MoE 256 选 8 + 共享专家、PLE（ngram=3，16 heads，dilated conv K=4/dil=3）、输出 head 248,320 logits。
- 算法/数值核对：与 llama.cpp 逐中间张量对照（参考 dumper 在 `/tmp/ref_dump.cpp`，仅用于开发期只读 oracle）：PLE/HC/共享专家/GDN cosine ≥0.9998，MoE routed 修复后各层 cosine ≈0.9997–0.9999，最终 logits cosine 0.9953（输入量化激活漂移，argmax 一致）。
- 已知限制：QSA 长上下文稀疏 indexer（top-k=2048 之外）尚未实现，当前 `pos >= 2048` 显式抛错；MTP/多 token 预测未实现；tokenizer 已覆盖 GPT-2 byte-level BPE + Qwen4 预分词 + 特殊 token。

## gfx906 GPU offload（引擎内热路径）

- `gpu.hpp` / `gpu_hip.cpp`：`namespace si` 的 C++ 接口（`gpu_hip.cpp` 内部调用 helper 的 C ABI）；`gpu_hip.cpp` 用 hipcc 编译，链接 `/home/wpp/shallow-infra-runtime/hip-gfx906/libshallow_infra_hip_gfx906.so` 与 ROCm `libamdhip64`，运行时通过 `hipMalloc`/`hipMemcpy` 管理权重与激活缓冲，调用 helper 的 `si_hip_gfx906_gemv_q{8_0,4_K,5_K,6_K}_f32`。
- `qwen4.cpp`：启动时上传所有非专家 Q8_0/Q4_K/Q5_K/Q6_K 权重（排除 `blk.40.*` 与 `_exps.weight`，跳过 <64 KiB）；`matvec_raw` 命中 GPU 权重表且 `use_gpu && gpu && cols<=1048576 && rows<=1048576 && cols*rows >= 262144` 时走 GPU，否则回退 CPU OpenMP；`SI_GPU_EXPERT_LAYERS` 控制额外上传前 N 层全部 routed expert 张量（每层 3 个张量；映射 256×3 个专家切片指针），装入失败时回滚该层并停止，已装层继续使用。
- 验证命令：
  - 构建：`cd /home/wpp/shallow-infra/engine && ./build_engine.sh`（需先有 `shallow-infra-p0/env.sh` 中的 HIPCC/ROCM_PATH，脚本会自动 source；脚本开头校验 `$SHALLOW_HIP_RUNTIME/libshallow_infra_hip_gfx906.so` 存在，缺失会提示先用插件目录的 `build_hip_gfx906.sh` 构建并部署）
  - CPU：`./build/shallow-infra-engine --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL --prompt "The capital of France is" --once --threads 10`
  - GPU：`./build/shallow-infra-engine --model-dir /home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL --prompt "The capital of France is" --max-tokens 16 --temp 0 --threads 10 --gpu`
  - 专家层：`SI_GPU_EXPERT_LAYERS=all ./build/shallow-infra-engine ... --gpu`
- 已知限制：当前每个 GEMV 同步 H2D/D2H（未批处理 stream），CPU 仍有 384 次小 matvec（低阈值算子）与最后 13 层 routed experts 在 CPU；GPU 专家缓存为静态前 N 层，非 LRU/预测器；尚未接入 Clevis/`qwen4-core` RPC 与 400K 稀疏 attention。

## 回归/清理

- CPU 与 GPU 生成 diff 为空；运行时结束后检查 `pgrep` 无引擎/服务残留、`rocm-smi --showpids` 无 KFD 进程、8080 未监听。
- 调试 dump 通过 `SI_DUMP_DIR` 显式开启，默认关闭，不影响正常推理路径。
