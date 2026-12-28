# 旧 w6 性能门（DEFAULT_THRESHOLDS，阈值未改）

**总体结论: FAIL**

| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |
|---|---|---|:--:|---|
| decode 时延 | 436.1 | ≤ +15% | **PASS** | +0.6% |
| 每 forward host_syncs | 531.5 | ≤ +10% | **PASS** | -77.8% |
| 每 forward H2D 字节 | 5.006e+08 | ≤ +10% | **PASS** | +0.1% |
| 每 forward D2H 字节 | 7.32e+07 | ≤ +10% | **PASS** | -3.8% |
| 每 forward 专家 demand load | 74.45 | ≤ +15% | **PASS** | -52.9% |
| 每 forward 专家驱逐 | 0.55 | ≤ +15% | **PASS** | -99.6% |
| VRAM 峰值 | 9.798e+09 | ≤ +5% | **FAIL** | +154.6% |
| cleanup 残留 event | 140 | ≤ +10% | **PASS** | -91.8% |
| cleanup 残留 lease | 1.108e+04 | ≤ +10% | **FAIL** | +340.4% |
