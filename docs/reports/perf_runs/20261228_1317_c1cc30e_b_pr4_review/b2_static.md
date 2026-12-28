# Stage-3 真异步阻塞点静态检查（check_async_blocking.py）

- 仓库: `/home/wpp/si-wt/gpu-audit/.review-b2`
- HEAD: `c1cc30e1d898928659a4baa68c853e8fcf6ffbcd`（dirty=False）
- 总体结论: **BLOCKED** （active 68/68；P0 2/2，P1 52/52，P2 14/14）
- 逐层同步调用点清单: 50 （{"qwen4_moe.cpp": 14, "qwen4_hc.cpp": 9, "qwen4_gdn.cpp": 10, "qwen4_qsa.cpp": 12, "qwen4_ple.cpp": 5}）

| 规则 | 级别 | 位置 | 符号/边界 | 状态 |
|---|---|---|---|---|
| ASYNC-001 | P0 | `engine/expert_slot_pool.cpp:394-399` | ExpertCache::issueExpertLoad(demand=true) / expert_demand_load | ACTIVE |
| ASYNC-001 | P0 | `engine/expert_cache.cpp:232-237` | ExpertCache::planLayer demand-pin Loading drain / expert_demand_load | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:132` | ExpertCache::applyEnvPolicy / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:145` | ExpertCache::applyEnvPolicy / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:422` | ExpertCache::completeSlot / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:463` | ExpertCache::poll / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:493` | ExpertCache::pollGlobal / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:520` | ExpertCache::waitForCompute / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:573` | ExpertCache::drainDemandLoads / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:594` | ExpertCache::drainDemandLoads / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:656` | ExpertCache::flushSlotMapAsync / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:686` | ExpertCache::flushSlotMapAsyncFenced / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:696` | ExpertCache::flushSlotMapAsyncFenced / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:773` | ExpertCache::ensureAssignmentCapacity / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:782` | ExpertCache::ensureAssignmentCapacity / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:20` | gpu_h2d_sync / moe_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:30` | gpu_compute_sync / moe_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:35` | gpu_d2h_sync / router_d2h | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:36` | gpu_d2h_sync / router_d2h | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:38` | gpu_d2h_sync / router_d2h | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:64` | gpu_h2d_sync / shared_expert_boundary | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:65` | gpu_h2d_sync / shared_expert_boundary | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:79` | gpu_compute_sync / moe_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:81` | gpu_d2h_sync / moe_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:153` | gpu_event_sync / slotmap_assign_event_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:156` | gpu_event_sync / slotmap_assign_event_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:165` | gpu_h2d_sync / moe_activation_h2d | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:175` | gpu_compute_sync / moe_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_moe.cpp:179` | gpu_d2h_sync / moe_output_d2h | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:27` | gpu_h2d_sync / hc_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:50` | gpu_compute_sync / hc_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:51` | gpu_d2h_sync / hc_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:54` | gpu_d2h_sync / hc_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:122` | gpu_h2d_sync / hc_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:123` | gpu_h2d_sync / hc_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:124` | gpu_h2d_sync / hc_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:128` | gpu_compute_sync / hc_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_hc.cpp:129` | gpu_d2h_sync / hc_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:50` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:51` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:57` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:58` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:78` | gpu_compute_sync / gdn_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:83` | gpu_d2h_sync / gdn_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:92` | gpu_d2h_sync / gdn_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:93` | gpu_d2h_sync / gdn_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:113` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:116` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:34` | gpu_h2d_sync / qsa_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:90` | gpu_h2d_sync / qsa_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:91` | gpu_h2d_sync / qsa_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:92` | gpu_h2d_sync / qsa_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:112` | gpu_h2d_sync / qsa_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:113` | gpu_h2d_sync / qsa_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:226` | gpu_compute_sync / qsa_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:229` | gpu_d2h_sync / qsa_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:246` | gpu_d2h_sync / qsa_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:250` | gpu_d2h_sync / qsa_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:255` | gpu_d2h_sync / qsa_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:257` | gpu_d2h_sync / qsa_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_ple.cpp:68` | gpu_h2d_sync / ple_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_ple.cpp:69` | gpu_h2d_sync / ple_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_ple.cpp:93` | gpu_compute_sync / ple_compute_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_ple.cpp:94` | gpu_d2h_sync / ple_d2h_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_ple.cpp:97` | gpu_d2h_sync / ple_d2h_sync | ACTIVE |
| ASYNC-004 | P1 | `engine/qwen4_expert_cache.cpp:18` | TopKArgmaxPredictor / predictor_fake_topk | ACTIVE |
| ASYNC-004 | P1 | `engine/qwen4_moe.cpp:136` | PredictorBridge::submitHostProbs / predictor_probs_d2h | ACTIVE |
| ASYNC-005 | P2 | `engine/qwen4_moe.cpp:147` | ExpertCache::poll(layer) / per_layer_cache_poll | ACTIVE |

## ASYNC-001 P0 `engine/expert_slot_pool.cpp:394` — demand 加载路径内 host eventSync + poll（每次 miss 阻塞宿主）

```cpp
394:             be_->eventSync(ev);
395:             ++p.stats.demand_blocking_syncs;
396:             be_->eventRelease(ev);
397:         }
398:         s.events.clear();
399:         broker_.poll(); // finish LOADING -> Ready transitions
```
证据行: engine/expert_slot_pool.cpp:394,399

## ASYNC-001 P0 `engine/expert_cache.cpp:232` — demand 加载路径内 host eventSync + poll（每次 miss 阻塞宿主）

```cpp
232:                     be_->eventSync(ev);
233:                     ++p->stats.demand_pin_drain_syncs;
234:                     be_->eventRelease(ev);
235:                 }
236:                 s.events.clear();
237:                 broker_.poll();
```
证据行: engine/expert_cache.cpp:232,237

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:132` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
132:                 be_->eventSync(ev);
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:145` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
145:         broker_.poll();
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:422` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
422:     if (broker_.vram()) broker_.poll(); // LOADING -> Ready
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:463` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
463:         broker_.poll();
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:493` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
493:         broker_.poll();
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:520` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
520:             if (!be_->eventSync(ev))
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:573` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
573:                 if (!be_->eventSync(ev))
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:594` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
594:         broker_.poll();
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:656` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
656:             be_->eventSync(p->map_event[target]);
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:686` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
686:                 if (!be_->eventSync(consumer_compute_event))
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:696` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
696:                 be_->eventSync(p->map_event[target]);
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:773` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
773:         if (!be_->eventSync(p.assign_event))
```

## ASYNC-007 P2 `engine/expert_slot_pool.cpp:782` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
782:     broker_.poll(); // reap if the fence is already complete (CPU/fake events)
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:20` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
20:         bool ok = gpu_h2d_sync(gpu, x, cur_.data(), x_bytes);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:30` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
30:         if (ok) ok = gpu_compute_sync(gpu);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:35` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
35:         if (ok) ok = gpu_d2h_sync(gpu, route.probs.data(), probs, p_bytes);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:36` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
36:         if (ok) ok = gpu_d2h_sync(gpu, route.experts.data(), ids,
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:38` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
38:         if (ok) ok = gpu_d2h_sync(gpu, route.weights.data(), weights, k_bytes);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:64` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
64:         bool ok = gpu_h2d_sync(gpu, x, cur_.data(), h_bytes);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:65` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
65:         if (ok) ok = gpu_h2d_sync(gpu, out, routed.data(), h_bytes);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:79` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
79:         if (ok) ok = gpu_compute_sync(gpu);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:81` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
81:         if (ok) ok = gpu_d2h_sync(gpu, result.data(), out, h_bytes);
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:153` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
153:         if (map_event && !gpu_event_sync(gpu, map_event))
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:156` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
156:         if (assign_event && !gpu_event_sync(gpu, assign_event))
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:165` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
165:         if (!gpu_h2d_sync(gpu, moe_x_dev, cur_.data(),
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:175` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
175:         if (!gpu_compute_sync(gpu))
```

## ASYNC-003 P1 `engine/qwen4_moe.cpp:179` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
179:         if (!gpu_d2h_sync(gpu, out.data(), moe_out_dev,
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:27` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
27:         bool ok = gpu_h2d_sync(gpu, res_dev, res.data(), hc_bytes);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:50` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
50:         if (ok) ok = gpu_compute_sync(gpu);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:51` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
51:         if (ok) ok = gpu_d2h_sync(gpu, mixed_.data(), mixed_dev, hc_bytes);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:54` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
54:             ok = gpu_d2h_sync(gpu, inject.data(), inj_dev, inj_bytes);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:122` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
122:         if (ok) ok = gpu_h2d_sync(gpu, res_dev, res.data(), hc_bytes);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:123` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
123:         if (ok) ok = gpu_h2d_sync(gpu, block_dev, block.data(), block_bytes);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:124` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
124:         if (ok) ok = gpu_h2d_sync(gpu, inj_dev, inject.data(), inj_bytes);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:128` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
128:         if (ok) ok = gpu_compute_sync(gpu);
```

## ASYNC-003 P1 `engine/qwen4_hc.cpp:129` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
129:         if (ok) ok = gpu_d2h_sync(gpu, res.data(), res_dev, hc_bytes);
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:50` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
50:             if (!gpu_h2d_sync(gpu, state_dev, zeros.data(), state_bytes) ||
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:51` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
51:                 !gpu_h2d_sync(gpu, conv_dev, zeros.data(), conv_bytes))
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:57` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
57:         if (!gpu_h2d_sync(gpu, gd.qkvz, qkvz_host.data(), qkvz_host.size() * sizeof(float)) ||
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:58` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
58:             !gpu_h2d_sync(gpu, gd.ba, ba_host.data(), ba_host.size() * sizeof(float)))
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:78` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
78:         if (!ok || !gpu_compute_sync(gpu))
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:83` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
83:         if (!gpu_d2h_sync(gpu, gated.data(), gd.gated, gated.size() * sizeof(float)))
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:92` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
92:         if (!gpu_d2h_sync(gpu, st.ssm.data(), state_dev, state_bytes) ||
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:93` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
93:             !gpu_d2h_sync(gpu, st.conv_hist.data(), conv_dev, conv_bytes))
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:113` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
113:             gpu_h2d_sync(gpu, state, st.ssm.data(), gdn_state_bytes(d));
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:116` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
116:             gpu_h2d_sync(gpu, conv, st.conv_hist.data(), gdn_conv_hist_bytes(d));
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:34` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
34:         if (!gpu_h2d_sync(gpu, qd.err, &zero_err, sizeof(int32_t)))
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:90` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
90:         if (!gpu_h2d_sync(gpu, qd.q, qpacked.data(), qpacked.size() * sizeof(float)) ||
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:91` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
91:             !gpu_h2d_sync(gpu, qd.k, kcur.data(), kcur.size() * sizeof(float)) ||
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:92` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
92:             !gpu_h2d_sync(gpu, qd.v, vcur.data(), vcur.size() * sizeof(float)))
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:112` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
112:             if (!gpu_h2d_sync(gpu, qd.idx_k, ik.data(), ik.size() * sizeof(float)) ||
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:113` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
113:                 !gpu_h2d_sync(gpu, qd.idx_q, iq.data(), iq.size() * sizeof(float)))
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:226` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
226:         if (!gpu_compute_sync(gpu)) throw std::runtime_error("W2 attention sync failed");
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:229` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
229:         if (!gpu_d2h_sync(gpu, indexer_stats, qd.stats, sizeof(indexer_stats)))
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:246` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
246:         if (!gpu_d2h_sync(gpu, &err_code, qd.err, sizeof(int32_t)) || err_code != 0)
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:250` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
250:         if (!gpu_d2h_sync(gpu, attn.data(), qd.attn_out, attn.size() * sizeof(float)))
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:255` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
255:         if (!gpu_d2h_sync(gpu, st.k_cache.data() + (size_t)position * kv_dim,
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:257` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
257:             !gpu_d2h_sync(gpu, st.v_cache.data() + (size_t)position * kv_dim,
```

## ASYNC-003 P1 `engine/qwen4_ple.cpp:68` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
68:         bool ok = gpu_h2d_sync(gpu, emb_dev, emb.data(), emb_bytes);
```

## ASYNC-003 P1 `engine/qwen4_ple.cpp:69` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
69:         if (ok) ok = gpu_h2d_sync(gpu, res_dev, res.data(), hc_bytes);
```

## ASYNC-003 P1 `engine/qwen4_ple.cpp:93` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
93:         if (ok) ok = gpu_compute_sync(gpu);
```

## ASYNC-003 P1 `engine/qwen4_ple.cpp:94` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
94:         if (ok) ok = gpu_d2h_sync(gpu, res.data(), res_dev, hc_bytes);
```

## ASYNC-003 P1 `engine/qwen4_ple.cpp:97` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
97:             ok = gpu_d2h_sync(gpu, ple_hist.data(), hist, hist_bytes);
```

## ASYNC-004 P1 `engine/qwen4_expert_cache.cpp:18` — host probs 预测器 / TopKArgmax 假异步预测器

```cpp
18:             std::make_unique<TopKArgmaxPredictor>(candidate_k));
```

## ASYNC-004 P1 `engine/qwen4_moe.cpp:136` — host probs 预测器 / TopKArgmax 假异步预测器

```cpp
136:             predictor->submitHostProbs(static_cast<uint64_t>(pos), il,
```

## ASYNC-005 P2 `engine/qwen4_moe.cpp:147` — 逐层 poll 宿主边界（应改为 token 边界批量 drain）

```cpp
147:         cache->poll(il);
```
