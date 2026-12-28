# 容量感知门（capacity gate，102 槽口径）

**总体结论: PASS**

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| 物理 VRAM 峰值 (1Hz rocm-smi) | 11.347 GiB | ≤ 14 GiB | **PASS** | samples=17 peak_mib=11619.8 |
| cleanup events_live 斜率≈0 (W7-03) | range=0, slope=+0.0000/tok, values=[140, 140, 140, 140, 140] | range≤2, abs(slope)≤0.1 | **PASS** | 恒定 140 = 池化/事件基线；随 N 线性增长即 event 泄漏回归 |
| 专家池槽位硬顶 (每池 ≤ slots_per_layer) | expert_pools=120, slots=102, max_total=12764@n36 | 每池 ≤ 102；cleanup≤stats 逐池归还 | **PASS** |  |
| cleanup lease 结构性容量上限 | max=12764@n36 | ≤ 13224 (expert 12240 + 非专家余量) | **PASS** |  |
| 末段 lease 斜率观察（专家槽位填充期，不判 FAIL） | n32->n36 slope=+6.75/tok, proj@64=12953, expert=12132->12159/12240 (prev_at_cap=False, last_at_cap=False) | 填充期允许增长；硬顶/逐池 cap/归还口径始终生效 | **PASS** | 末段仍在填充 expert 槽位或仅末端到顶，斜率不构成泄漏证据；若下一台阶两端点均满后仍增长再判 FAIL。硬顶与归还口径已单独校验。 |
| decode 时延中位 | 436.1 | ref 399.3 (+9.2%, 阈 ≤+10%) | **PASS** |  |
| 每 forward host_syncs | 531.5 | ref 2129 (-75.0%, 阈 ≤+5%) | **PASS** |  |
| 每 forward H2D | 5.006e+08 | ref 5.047e+08 (-0.8%, 阈 ≤+5%) | **PASS** |  |
| 每 forward D2H | 7.32e+07 | ref 7.606e+07 (-3.8%, 阈 ≤+5%) | **PASS** |  |
| 每 forward demand load | 74.45 | ref 74.45 (+0.0%, 阈 ≤+15%) | **PASS** |  |
| 每 forward eviction | 0.55 | ref 0.55 (+0.0%, 阈 ≤+20%) | **PASS** |  |
| canonical ids 确定性/一致性 | runs=3, cross-rep=same, vs expected=match | 跨轮一致且等于固定 expected ids | **PASS** |  |
| 套件后 VRAM 回到基线 (before→after) | delta=0 B (0.0 MiB) | ≤ 256 MiB | **PASS** |  |
