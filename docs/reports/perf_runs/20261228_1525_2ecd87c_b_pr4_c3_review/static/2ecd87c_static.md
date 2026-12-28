# Stage-3 真异步阻塞点静态检查（check_async_blocking.py）

- 仓库: `/home/wpp/si-wt/gpu-audit/.review-c3`
- HEAD: `2ecd87cc35e9d61c3c489dcbfcce012d4d077808`（dirty=False）
- 总体结论: **BLOCKED** （active 43/43；P0 2/2，P1 21/21，P2 20/20）
- 逐层同步调用点清单: 5 （{"qwen4_gdn.cpp": 4, "qwen4_qsa.cpp": 1}）

| 规则 | 级别 | 位置 | 符号/边界 | 状态 |
|---|---|---|---|---|
| ASYNC-001 | P0 | `engine/expert_slot_pool_load.cpp:117-122` | ExpertCache::issueExpertLoad(demand=true) / expert_demand_load | ACTIVE |
| ASYNC-001 | P0 | `engine/expert_cache.cpp:232-237` | ExpertCache::planLayer demand-pin Loading drain / expert_demand_load | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:132` | ExpertCache::applyEnvPolicy / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool.cpp:145` | ExpertCache::applyEnvPolicy / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool_load.cpp:145` | ExpertCache::completeSlot / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool_load.cpp:186` | ExpertCache::poll / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool_load.cpp:216` | ExpertCache::pollGlobal / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool_load.cpp:243` | ExpertCache::waitForCompute / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool_load.cpp:296` | ExpertCache::drainDemandLoads / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_pool_load.cpp:317` | ExpertCache::drainDemandLoads / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_map.cpp:25` | ExpertCache::flushSlotMapAsync / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_map.cpp:55` | ExpertCache::flushSlotMapAsyncFenced / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_slot_map.cpp:65` | ExpertCache::flushSlotMapAsyncFenced / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_assignment.cpp:38` | ExpertCache::ensureAssignmentCapacity / expert_subsystem_eventSync | ACTIVE |
| ASYNC-007 | P2 | `engine/expert_assignment.cpp:47` | ExpertCache::ensureAssignmentCapacity / expert_subsystem_broker.poll | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:48` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:49` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:142` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_gdn.cpp:145` | gpu_h2d_sync / gdn_h2d_sync | ACTIVE |
| ASYNC-003 | P1 | `engine/qwen4_qsa.cpp:34` | gpu_h2d_sync / qsa_h2d_sync | ACTIVE |
| ASYNC-009 | P2 | `engine/qwen4_mtp_gpu.cpp:24` | allocZero / mtp_adapter_teardown_init_rollback | ACTIVE |
| ASYNC-009 | P2 | `engine/qwen4_mtp_gpu.cpp:278` | release / mtp_adapter_teardown_init_rollback | ACTIVE |
| ASYNC-009 | P2 | `engine/qwen4_mtp_gpu.cpp:279` | release / mtp_adapter_teardown_init_rollback | ACTIVE |
| ASYNC-009 | P2 | `engine/qwen4_mtp_gpu.cpp:282` | release / mtp_adapter_teardown_init_rollback | ACTIVE |
| ASYNC-009 | P2 | `engine/qwen4_mtp_gpu.cpp:283` | release / mtp_adapter_teardown_init_rollback | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu.cpp:392` | memcpy / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-009 | P2 | `engine/qwen4_mtp_gpu.cpp:440` | truncate_to / mtp_adapter_teardown_init_rollback | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_moe.cpp:66` | moe_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_moe.cpp:69` | moe_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_moe.cpp:78` | moe_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_moe.cpp:81` | moe_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:18` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:57` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:58` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:59` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:74` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:75` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:187` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:190` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-008 | P1 | `engine/qwen4_mtp_gpu_qsa.cpp:194` | qsa_gpu / mtp_adapter_draft_step_host_sync | ACTIVE |
| ASYNC-004 | P1 | `engine/qwen4_expert_cache.cpp:18` | TopKArgmaxPredictor / predictor_fake_topk | ACTIVE |
| ASYNC-004 | P1 | `engine/qwen4_moe.cpp:123` | PredictorBridge::submitHostProbs / predictor_probs_d2h | ACTIVE |
| ASYNC-005 | P2 | `engine/qwen4_moe.cpp:141` | ExpertCache::poll(layer) / per_layer_cache_poll | ACTIVE |

## ASYNC-001 P0 `engine/expert_slot_pool_load.cpp:117` — demand 加载路径内 host eventSync + poll（每次 miss 阻塞宿主）

```cpp
117:             be_->eventSync(ev);
118:             ++p.stats.demand_blocking_syncs;
119:             be_->eventRelease(ev);
120:         }
121:         s.events.clear();
122:         broker_.poll(); // finish LOADING -> Ready transitions
```
证据行: engine/expert_slot_pool_load.cpp:117,122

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

## ASYNC-007 P2 `engine/expert_slot_pool_load.cpp:145` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
145:     if (broker_.vram()) broker_.poll(); // LOADING -> Ready
```

## ASYNC-007 P2 `engine/expert_slot_pool_load.cpp:186` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
186:         broker_.poll();
```

## ASYNC-007 P2 `engine/expert_slot_pool_load.cpp:216` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
216:         broker_.poll();
```

## ASYNC-007 P2 `engine/expert_slot_pool_load.cpp:243` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
243:             if (!be_->eventSync(ev))
```

## ASYNC-007 P2 `engine/expert_slot_pool_load.cpp:296` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
296:                 if (!be_->eventSync(ev))
```

## ASYNC-007 P2 `engine/expert_slot_pool_load.cpp:317` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
317:         broker_.poll();
```

## ASYNC-007 P2 `engine/expert_slot_map.cpp:25` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
25:             be_->eventSync(p->map_event[target]);
```

## ASYNC-007 P2 `engine/expert_slot_map.cpp:55` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
55:                 if (!be_->eventSync(consumer_compute_event))
```

## ASYNC-007 P2 `engine/expert_slot_map.cpp:65` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
65:                 be_->eventSync(p->map_event[target]);
```

## ASYNC-007 P2 `engine/expert_assignment.cpp:38` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
38:         if (!be_->eventSync(p.assign_event))
```

## ASYNC-007 P2 `engine/expert_assignment.cpp:47` — expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）

```cpp
47:     broker_.poll(); // reap if the fence is already complete (CPU/fake events)
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:48` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
48:             if (!gpu_h2d_sync(gpu, state_dev, zeros.data(), state_bytes) ||
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:49` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
49:                 !gpu_h2d_sync(gpu, conv_dev, zeros.data(), conv_bytes))
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:142` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
142:             gpu_h2d_sync(gpu, state, st.ssm.data(), gdn_state_bytes(d));
```

## ASYNC-003 P1 `engine/qwen4_gdn.cpp:145` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
145:             gpu_h2d_sync(gpu, conv, st.conv_hist.data(), gdn_conv_hist_bytes(d));
```

## ASYNC-003 P1 `engine/qwen4_qsa.cpp:34` — 逐层同步 GPU 边界（D2H/compute/H2D/event sync）

```cpp
34:         if (!gpu_h2d_sync(gpu, qd.err, &zero_err, sizeof(int32_t)))
```

## ASYNC-009 P2 `engine/qwen4_mtp_gpu.cpp:24` — MTP GPU adapter teardown/init/rollback 排空（非热路径，仅清点）

```cpp
24:     if (!gpu_h2d_sync(g_, p, zero.data(), nbytes)) {
```

## ASYNC-009 P2 `engine/qwen4_mtp_gpu.cpp:278` — MTP GPU adapter teardown/init/rollback 排空（非热路径，仅清点）

```cpp
278:         gpu_compute_sync(g);
```

## ASYNC-009 P2 `engine/qwen4_mtp_gpu.cpp:279` — MTP GPU adapter teardown/init/rollback 排空（非热路径，仅清点）

```cpp
279:         gpu_copy_sync(g);
```

## ASYNC-009 P2 `engine/qwen4_mtp_gpu.cpp:282` — MTP GPU adapter teardown/init/rollback 排空（非热路径，仅清点）

```cpp
282:         be->computeSync();
```

## ASYNC-009 P2 `engine/qwen4_mtp_gpu.cpp:283` — MTP GPU adapter teardown/init/rollback 排空（非热路径，仅清点）

```cpp
283:         be->copySync();
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu.cpp:392` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
392:     if (!gpu_h2d_sync(g, moe_x, e.cur_.data(),
```

## ASYNC-009 P2 `engine/qwen4_mtp_gpu.cpp:440` — MTP GPU adapter teardown/init/rollback 排空（非热路径，仅清点）

```cpp
440:         pm->waitCopies();
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_moe.cpp:66` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
66:     ec->waitForCompute(mtp_il);
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_moe.cpp:69` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
69:     if (!gpu_h2d_sync(g, moe_x, e.cur_.data(), h_bytes))
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_moe.cpp:78` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
78:     if (!gpu_compute_sync(g)) throw std::runtime_error("mtp W4 grouped MoE sync failed");
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_moe.cpp:81` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
81:     if (!gpu_d2h_sync(g, out.data(), moe_out, h_bytes))
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:18` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
18:     if (!page_mgr->waitCopies())
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:57` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
57:     if (!gpu_h2d_sync(g, qd.q, qpacked.data(), qpacked.size() * sizeof(float)) ||
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:58` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
58:         !gpu_h2d_sync(g, qd.k, kcur.data(), kcur.size() * sizeof(float)) ||
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:59` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
59:         !gpu_h2d_sync(g, qd.v, vcur.data(), vcur.size() * sizeof(float)))
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:74` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
74:         if (!gpu_h2d_sync(g, qd.idx_k, ik.data(), ik.size() * sizeof(float)) ||
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:75` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
75:             !gpu_h2d_sync(g, qd.idx_q, iq.data(), iq.size() * sizeof(float)))
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:187` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
187:     if (!gpu_compute_sync(g)) throw std::runtime_error("mtp W2 attention sync failed");
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:190` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
190:     if (!gpu_d2h_sync(g, &err_code, qd.err, sizeof(int32_t)) || err_code != 0)
```

## ASYNC-008 P1 `engine/qwen4_mtp_gpu_qsa.cpp:194` — MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）

```cpp
194:     if (!gpu_d2h_sync(g, attn.data(), qd.attn_out, attn.size() * sizeof(float)))
```

## ASYNC-004 P1 `engine/qwen4_expert_cache.cpp:18` — host probs 预测器 / TopKArgmax 假异步预测器

```cpp
18:             std::make_unique<TopKArgmaxPredictor>(candidate_k));
```

## ASYNC-004 P1 `engine/qwen4_moe.cpp:123` — host probs 预测器 / TopKArgmax 假异步预测器

```cpp
123:             predictor->submitHostProbs(static_cast<uint64_t>(pos), il,
```

## ASYNC-005 P2 `engine/qwen4_moe.cpp:141` — 逐层 poll 宿主边界（应改为 token 边界批量 drain）

```cpp
141:             cache->poll(il);
```
