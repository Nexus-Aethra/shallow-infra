//! Qwen4 per-step scheduler connecting typed parameter management, KV/SSM
//! state management, and the HIP command/stream/event plan.

use crate::hip_bridge::{
    probe_hip_info, DryRunHipBridge, HipBridgeStatus, HipCommand, HipSubmitReceipt,
    COMPUTE_STREAM, COPY_STREAM,
};
use crate::kv::{
    KvCommitReport, KvConfig, KvManager, KvManagerState, KvStepHandles, TentativeFinishReport,
    TentativeReserveReport,
};
use crate::nexus_map::{NexusFullMapping, NexusMapReport};
use crate::param::{
    ExpertEndReport, ExpertSlotRef, ExpertStepReport, ParamManagerState, ParameterManager,
    UploadCompleteReport,
};
use crate::qwen4::{
    all_layer_specs, architecture_summary, global_param_roles, hip_kernel_checklist, layer_spec,
    ArchitectureSummary, LayerSpec, ParamMemoryMode, Qwen4Config, MTP_LAYER, NUM_LAYERS,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize, Default)]
pub struct StepRequest {
    #[serde(default)]
    pub seq_id: Option<u64>,
    #[serde(default)]
    pub tokens: Option<usize>,
    #[serde(default)]
    pub current_experts: BTreeMap<String, Vec<u16>>,
    #[serde(default)]
    pub next_predicted: BTreeMap<String, Vec<u16>>,
    #[serde(default)]
    pub tag: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct NexusMapRequest {
    pub path: String,
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct UploadCompleteRequest {
    #[serde(default)]
    pub event_id: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct NexusMapAttachResponse {
    pub ok: bool,
    pub mapping: NexusMapReport,
    pub state: CoreState,
}

#[derive(Clone, Debug, Serialize)]
pub struct NexusMapDetachResponse {
    pub ok: bool,
    pub state: CoreState,
}

#[derive(Clone, Debug, Serialize)]
pub struct UploadCompleteResponse {
    pub ok: bool,
    pub mode: &'static str,
    pub completed: Vec<UploadCompleteReport>,
    pub state: CoreState,
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct KvTentativeRequest {
    pub seq_id: u64,
    pub op: String,
    #[serde(default)]
    pub k: usize,
    #[serde(default)]
    pub accepted: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlannedLayer {
    pub layer: usize,
    pub kind: String,
    pub kernels: Vec<String>,
    pub kv_block_slots: Option<Vec<usize>>,
    pub ssm_state_slot: Option<usize>,
    pub pinned_slots: Vec<ExpertSlotRef>,
    pub next_slot_map: Vec<ExpertSlotRef>,
    pub inflight_demand_waits: Vec<u64>,
    pub slot_map_generation: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepPlan {
    pub step_id: u64,
    pub seq_id: u64,
    pub tag: Option<String>,
    pub tokens: usize,
    pub committed_tokens_before: usize,
    pub projected_tokens: usize,
    pub active_slot_map_generation: u64,
    pub next_slot_map_generation: u64,
    pub host_tier_mapping: String,
    pub dual_line_mode: &'static str,
    pub planned_layers: Vec<PlannedLayer>,
    pub hip_commands: Vec<HipCommand>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BeginStepResponse {
    pub ok: bool,
    pub plan: StepPlan,
    pub expert: ExpertStepReport,
    pub kv_handles: KvStepHandles,
    pub hip_receipt: HipSubmitReceipt,
}

#[derive(Clone, Debug, Serialize)]
pub struct EndStepResponse {
    pub ok: bool,
    pub expert_end: ExpertEndReport,
    pub kv_commit: KvCommitReport,
    pub state: CoreState,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepResponse {
    pub ok: bool,
    pub plan: StepPlan,
    pub expert: ExpertStepReport,
    pub expert_end: ExpertEndReport,
    pub kv_handles: KvStepHandles,
    pub kv_commit: KvCommitReport,
    pub hip_receipt: HipSubmitReceipt,
    pub state: CoreState,
}

#[derive(Clone, Debug, Serialize)]
pub struct CoreState {
    pub model: ArchitectureSummary,
    pub qwen4_config: Qwen4Config,
    pub param: ParamManagerState,
    pub kv: KvManagerState,
    pub nexus_mapping: Option<NexusMapReport>,
    pub hip_bridge: HipBridgeStatus,
    pub pending_step: Option<u64>,
    pub last_step_id: Option<u64>,
    pub last_overlap_total: usize,
    pub last_evictions_total: usize,
    pub last_demand_loads_total: usize,
    pub last_prefetch_loads_total: usize,
    pub last_prefetch_dropped_total: usize,
    pub last_working_set_guard_passed: bool,
    pub global_param_roles: Vec<crate::qwen4::ParamRoleSpec>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CoreInfo {
    pub plugin: &'static str,
    pub model: ArchitectureSummary,
    pub qwen4_config: Qwen4Config,
    pub layers: Vec<LayerSpec>,
    pub global_param_roles: Vec<crate::qwen4::ParamRoleSpec>,
    pub hip_bridge: HipBridgeStatus,
    pub hip_kernel_checklist: Vec<&'static str>,
    pub param_state: ParamManagerState,
    pub kv_state: KvManagerState,
}

#[derive(Clone, Debug, Serialize)]
pub struct HipInfoResponse {
    pub bridge: HipBridgeStatus,
    pub native_probe: Value,
    pub note: &'static str,
}

#[derive(Clone, Debug)]
struct PendingMeta {
    step_id: u64,
    seq_id: u64,
    tokens: usize,
}

pub struct Qwen4Scheduler {
    config: Qwen4Config,
    param: ParameterManager,
    kv: KvManager,
    bridge: DryRunHipBridge,
    pending: Option<PendingMeta>,
    nexus_mapping: Option<NexusFullMapping>,
}

impl Qwen4Scheduler {
    pub fn new(config: Qwen4Config) -> Self {
        let kv_config = KvConfig {
            max_context_tokens: config.max_context_tokens,
            max_sequences: config.max_sequences,
            ..KvConfig::default()
        };
        Self {
            param: ParameterManager::new(config.clone()),
            kv: KvManager::new(kv_config),
            config,
            bridge: DryRunHipBridge::new(),
            pending: None,
            nexus_mapping: None,
        }
    }

    pub fn reset(&mut self, config: Qwen4Config) {
        *self = Self::new(config);
    }

    pub fn nexus_map_attach(&mut self, path: &str) -> Result<NexusMapAttachResponse, String> {
        if let Some(pending) = self.pending.as_ref() {
            return Err(format!(
                "STEP_PENDING: finish step {} before attaching Nexus mapping",
                pending.step_id
            ));
        }
        let mapping = NexusFullMapping::attach(path)?;
        let report = mapping.report(self.param.host_expert_count());
        let mapped_path = mapping.path();
        let mapped_bytes = mapping.len() as u64;
        self.param.set_nexus_full_mapped(mapped_path, mapped_bytes);
        self.config.param_memory_mode = ParamMemoryMode::NexusFullMapped;
        self.nexus_mapping = Some(mapping);
        Ok(NexusMapAttachResponse {
            ok: true,
            mapping: report,
            state: self.state(),
        })
    }

    pub fn nexus_map_detach(&mut self) -> Result<NexusMapDetachResponse, String> {
        if let Some(pending) = self.pending.as_ref() {
            return Err(format!(
                "STEP_PENDING: finish step {} before detaching Nexus mapping",
                pending.step_id
            ));
        }
        self.nexus_mapping = None;
        self.param.clear_nexus_full_mapped();
        self.config.param_memory_mode = ParamMemoryMode::HostRamPinned;
        Ok(NexusMapDetachResponse {
            ok: true,
            state: self.state(),
        })
    }

    pub fn complete_uploads(
        &mut self,
        req: UploadCompleteRequest,
    ) -> Result<UploadCompleteResponse, String> {
        let (mode, completed) = match req.event_id {
            Some(event_id) => ("single_event", vec![self.param.complete_upload(event_id)?]),
            None => ("all_inflight", self.param.complete_all_uploads()?),
        };
        Ok(UploadCompleteResponse {
            ok: true,
            mode,
            completed,
            state: self.state(),
        })
    }

    pub fn nexus_mapping_report(&self) -> Option<NexusMapReport> {
        self.nexus_mapping
            .as_ref()
            .map(|mapping| mapping.report(self.param.host_expert_count()))
    }

    pub fn info(&self) -> CoreInfo {
        CoreInfo {
            plugin: "shallow-infra-qwen4-core",
            model: architecture_summary(),
            qwen4_config: self.config.clone(),
            layers: all_layer_specs(),
            global_param_roles: global_param_roles(),
            hip_bridge: self.bridge.status(),
            hip_kernel_checklist: hip_kernel_checklist(),
            param_state: self.param.state(),
            kv_state: self.kv.state(),
        }
    }

    pub fn state(&self) -> CoreState {
        let last = self.param.last_report();
        CoreState {
            model: architecture_summary(),
            qwen4_config: self.config.clone(),
            param: self.param.state(),
            kv: self.kv.state(),
            nexus_mapping: self.nexus_mapping_report(),
            hip_bridge: self.bridge.status(),
            pending_step: self.pending.as_ref().map(|p| p.step_id),
            last_step_id: last.map(|r| r.step_id),
            last_overlap_total: last.map(|r| r.overlap_current_next_total).unwrap_or(0),
            last_evictions_total: last.map(|r| r.evictions_total).unwrap_or(0),
            last_demand_loads_total: last.map(|r| r.demand_loads_total).unwrap_or(0),
            last_prefetch_loads_total: last.map(|r| r.prefetch_loads_total).unwrap_or(0),
            last_prefetch_dropped_total: last.map(|r| r.prefetch_dropped_total).unwrap_or(0),
            last_working_set_guard_passed: last
                .map(|r| r.working_set_guard_passed)
                .unwrap_or(true),
            global_param_roles: global_param_roles(),
        }
    }

    pub fn begin_step(&mut self, req: StepRequest) -> Result<BeginStepResponse, String> {
        if self.pending.is_some() {
            return Err("STEP_ALREADY_PENDING: end_step must be called first".into());
        }
        let seq_id = req.seq_id.unwrap_or(1);
        let tokens = req.tokens.unwrap_or(1);
        if tokens == 0 {
            return Err("INVALID_TOKEN_COUNT: tokens must be >= 1".into());
        }
        let current = parse_expert_map(&req.current_experts)?;
        let predicted = parse_expert_map(&req.next_predicted)?;

        let kv_handles = self.kv.prepare_step(seq_id, tokens)?;
        let expert_report = match self.param.begin_step(&current, &predicted) {
            Ok(report) => report,
            Err(error) => {
                let _ = self.kv.abort_step(seq_id);
                return Err(error);
            }
        };

        let mut hip_commands = Vec::new();
        let mut metadata_events = Vec::new();
        let mut total_kv_block_entries = 0usize;
        for table in kv_handles.kv_block_table.values() {
            total_kv_block_entries += table.len();
        }
        let kv_meta_event = 1u64;
        let ssm_meta_event = 2u64;
        let copy_id = self.bridge.next_command_id();
        hip_commands.push(HipCommand::H2dCopy {
            id: copy_id,
            stream: COPY_STREAM,
            src: format!("host.kv_block_table.seq_{seq_id}"),
            dst: format!("hbm.kv_block_table.step_{}", expert_report.step_id),
            bytes: total_kv_block_entries as u64 * 4,
            event_id: kv_meta_event,
            wait_before_compute: true,
            overlap_with_compute: false,
        });
        let copy_id = self.bridge.next_command_id();
        hip_commands.push(HipCommand::H2dCopy {
            id: copy_id,
            stream: COPY_STREAM,
            src: format!("host.ssm_state_slots.seq_{seq_id}"),
            dst: format!("hbm.ssm_state_slots.step_{}", expert_report.step_id),
            bytes: kv_handles.ssm_state_slots.len() as u64 * 4,
            event_id: ssm_meta_event,
            wait_before_compute: true,
            overlap_with_compute: false,
        });
        for event_id in [kv_meta_event, ssm_meta_event] {
            let id = self.bridge.next_command_id();
            hip_commands.push(HipCommand::EventWait {
                id,
                stream: COMPUTE_STREAM,
                event_id,
            });
            metadata_events.push(event_id);
        }

        for op in &expert_report.copy_ops {
            let id = self.bridge.next_command_id();
            let src = if op.source_memory_mode == ParamMemoryMode::NexusFullMapped.as_str() {
                format!(
                    "nexus.fullmap.expert.layer_{}.expert_{}",
                    op.layer, op.expert_id
                )
            } else {
                format!("host.expert.layer_{}.expert_{}", op.layer, op.expert_id)
            };
            hip_commands.push(HipCommand::H2dCopy {
                id,
                stream: COPY_STREAM,
                src,
                dst: format!("hbm.expert.layer_{}.slot_{}", op.layer, op.slot),
                bytes: op.bytes,
                event_id: op.event_id,
                wait_before_compute: op.wait_before_compute,
                overlap_with_compute: op.overlap_with_compute,
            });
        }

        let mut planned_layers = Vec::with_capacity(NUM_LAYERS);
        for layer in 0..NUM_LAYERS {
            let spec = layer_spec(layer).expect("layer in range");
            let kernels: Vec<String> = spec.ops.iter().map(|s| s.to_string()).collect();
            let layer_expert = &expert_report.layers[layer];
            let demand_events: Vec<u64> = expert_report
                .copy_ops
                .iter()
                .filter(|op| op.layer == layer && op.wait_before_compute)
                .map(|op| op.event_id)
                .collect();
            let mut depends_on_events = Vec::new();
            if layer == 0 {
                depends_on_events.extend(metadata_events.iter().copied());
            }
            depends_on_events.extend(demand_events);
            depends_on_events.extend(layer_expert.inflight_demand_waits.iter().copied());
            let id = self.bridge.next_command_id();
            hip_commands.push(HipCommand::KernelGroup {
                id,
                stream: COMPUTE_STREAM,
                layer,
                kernels: kernels.clone(),
                depends_on_events,
            });
            planned_layers.push(PlannedLayer {
                layer,
                kind: spec.kind.as_str().to_string(),
                kernels,
                kv_block_slots: kv_handles.kv_block_table.get(&layer).cloned(),
                ssm_state_slot: kv_handles.ssm_state_slots.get(&layer).copied(),
                pinned_slots: layer_expert.pinned_slots.clone(),
                next_slot_map: layer_expert.next_slot_map.clone(),
                inflight_demand_waits: layer_expert.inflight_demand_waits.clone(),
                slot_map_generation: if layer == MTP_LAYER {
                    0
                } else {
                    expert_report.active_slot_map_generation
                },
            });
        }

        let hip_receipt = match self.bridge.submit(&hip_commands) {
            Ok(receipt) => receipt,
            Err(error) => {
                let _ = self.param.end_step();
                let _ = self.kv.abort_step(seq_id);
                return Err(error);
            }
        };

        let plan = StepPlan {
            step_id: expert_report.step_id,
            seq_id,
            tag: req.tag,
            tokens,
            committed_tokens_before: kv_handles.committed_before,
            projected_tokens: kv_handles.projected_tokens,
            active_slot_map_generation: expert_report.active_slot_map_generation,
            next_slot_map_generation: expert_report.next_slot_map_generation,
            host_tier_mapping: expert_report.host_tier_mapping.clone(),
            dual_line_mode: "gpu_compute_line+host_prefetch_line",
            planned_layers,
            hip_commands,
        };
        self.pending = Some(PendingMeta {
            step_id: expert_report.step_id,
            seq_id,
            tokens,
        });
        Ok(BeginStepResponse {
            ok: true,
            plan,
            expert: expert_report,
            kv_handles,
            hip_receipt,
        })
    }

    pub fn end_step(&mut self) -> Result<EndStepResponse, String> {
        let pending = self
            .pending
            .take()
            .ok_or_else(|| "NO_PENDING_STEP: begin_step must be called first".to_string())?;
        let expert_end = self.param.end_step()?;
        let kv_commit = self.kv.commit_step(pending.seq_id, pending.tokens)?;
        Ok(EndStepResponse {
            ok: true,
            expert_end,
            kv_commit,
            state: self.state(),
        })
    }

    pub fn step(&mut self, req: StepRequest) -> Result<StepResponse, String> {
        let begin = self.begin_step(req)?;
        // Synchronous convenience: model the copy line finishing before
        // end_step.  Async callers use begin_step/end_step + upload_complete.
        self.param.complete_all_uploads()?;
        let end = self.end_step()?;
        Ok(StepResponse {
            ok: true,
            plan: begin.plan,
            expert: begin.expert,
            expert_end: end.expert_end,
            kv_handles: begin.kv_handles,
            kv_commit: end.kv_commit,
            hip_receipt: begin.hip_receipt,
            state: end.state,
        })
    }

    pub fn kv_tentative(&mut self, req: KvTentativeRequest) -> Result<Value, String> {
        if self.pending.is_some() {
            return Err("STEP_PENDING: finish begin_step before tentative checkpoint ops".into());
        }
        let result = match req.op.as_str() {
            "reserve" => {
                let report: TentativeReserveReport = self.kv.reserve_tentative(req.seq_id, req.k)?;
                serde_json::to_value(report).map_err(|e| e.to_string())?
            }
            "commit" => {
                let accepted = if req.accepted == 0 { req.k } else { req.accepted };
                let report: TentativeFinishReport =
                    self.kv.commit_tentative(req.seq_id, accepted)?;
                serde_json::to_value(report).map_err(|e| e.to_string())?
            }
            "rollback" => {
                let report: TentativeFinishReport = self.kv.rollback_tentative(req.seq_id)?;
                serde_json::to_value(report).map_err(|e| e.to_string())?
            }
            other => return Err(format!("INVALID_TENTATIVE_OP: {other}")),
        };
        Ok(serde_json::json!({"ok": true, "result": result, "state": self.state()}))
    }

    pub fn hip_info(&self, override_path: Option<&str>) -> Result<HipInfoResponse, String> {
        let native_probe = probe_hip_info(override_path)?;
        Ok(HipInfoResponse {
            bridge: self.bridge.status(),
            native_probe,
            note: "HIP native probe is live; gfx906 executor ABI v1 is verified by backend-hip-gfx906.executor_selftest; qwen4-core layer plans remain dry-run validated until per-layer kernels are wired",
        })
    }
}

fn parse_expert_map(map: &BTreeMap<String, Vec<u16>>) -> Result<BTreeMap<usize, Vec<u16>>, String> {
    let mut out = BTreeMap::new();
    for (key, values) in map {
        let layer = key
            .parse::<usize>()
            .map_err(|_| format!("INVALID_LAYER_KEY: {key:?}"))?;
        if layer >= NUM_LAYERS {
            return Err(format!("INVALID_LAYER: {layer} out of range 0..{NUM_LAYERS}"));
        }
        out.insert(layer, values.clone());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(
        seq_id: u64,
        tokens: usize,
        current: &[(&str, &[u16])],
        next: &[(&str, &[u16])],
    ) -> StepRequest {
        StepRequest {
            seq_id: Some(seq_id),
            tokens: Some(tokens),
            current_experts: current
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_vec()))
                .collect(),
            next_predicted: next
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_vec()))
                .collect(),
            tag: Some("test".into()),
        }
    }

    #[test]
    fn step_plan_has_all_qwen4_layers_kv_and_hip_commands() {
        let mut sched = Qwen4Scheduler::new(Qwen4Config::default());
        let response = sched
            .step(req(
                1,
                1,
                &[("0", &[1, 2]), ("3", &[10]), ("40", &[7])],
                &[("0", &[2, 3]), ("3", &[10, 11]), ("40", &[7])],
            ))
            .unwrap();
        assert_eq!(response.plan.planned_layers.len(), 41);
        assert_eq!(response.plan.planned_layers[0].kind, "gdn_linear");
        assert_eq!(response.plan.planned_layers[3].kind, "qsa_full_attention");
        assert_eq!(response.plan.planned_layers[40].kind, "mtp_full_attention");
        assert!(response.plan.planned_layers[0].kv_block_slots.is_none());
        assert!(response.plan.planned_layers[0].ssm_state_slot.is_some());
        assert_eq!(
            response.plan.planned_layers[3].kv_block_slots.as_ref().unwrap().len(),
            1
        );
        assert_eq!(
            response.plan.planned_layers[40].kv_block_slots.as_ref().unwrap().len(),
            1
        );
        assert_eq!(response.expert.overlap_current_next_total, 3);
        assert_eq!(response.expert.prefetch_loads_total, 2);
        assert_eq!(response.expert.evicted_next_predicted_total, 0);
        assert!(response.hip_receipt.accepted_commands > 41);
        assert_eq!(response.hip_receipt.kernel_groups, 41);
        let prefetch_count = response
            .plan
            .hip_commands
            .iter()
            .filter(|cmd| matches!(cmd, HipCommand::H2dCopy { overlap_with_compute: true, .. }))
            .count();
        assert_eq!(prefetch_count, 2);
        assert_eq!(response.kv_commit.committed_tokens_after, 1);
        assert_eq!(response.state.param.in_use_slots, 0);
        assert!(response.state.last_working_set_guard_passed);
    }

    #[test]
    fn begin_and_end_step_are_two_phase() {
        let mut sched = Qwen4Scheduler::new(Qwen4Config::default());
        let begin = sched.begin_step(req(1, 2, &[("0", &[5])], &[])).unwrap();
        assert_eq!(begin.plan.step_id, 1);
        assert_eq!(sched.state().pending_step, Some(1));
        assert_eq!(sched.state().param.in_use_slots, 1);
        assert!(sched.begin_step(req(1, 1, &[], &[])).is_err());
        let end = sched.end_step().unwrap();
        assert_eq!(end.expert_end.in_use_slots, 0);
        assert_eq!(end.kv_commit.committed_tokens_after, 2);
        assert!(sched.state().pending_step.is_none());
    }

    #[test]
    fn tentative_kv_ops_roundtrip_and_rollback() {
        let mut sched = Qwen4Scheduler::new(Qwen4Config::default());
        sched.step(req(1, 17, &[], &[])).unwrap();
        let reserved = sched
            .kv_tentative(KvTentativeRequest {
                seq_id: 1,
                op: "reserve".into(),
                k: 3,
                accepted: 0,
            })
            .unwrap();
        assert_eq!(reserved["result"]["kv_cow_tail_blocks"], 11);
        let rolled = sched
            .kv_tentative(KvTentativeRequest {
                seq_id: 1,
                op: "rollback".into(),
                k: 0,
                accepted: 0,
            })
            .unwrap();
        assert_eq!(rolled["result"]["committed_tokens_after"], 17);
        assert_eq!(rolled["state"]["kv"]["kv_tentative_slots"], 0);
    }

    #[test]
    fn hip_info_missing_library_is_reported_not_panicked() {
        let sched = Qwen4Scheduler::new(Qwen4Config::default());
        let err = sched.hip_info(Some("/definitely/not/exist.so")).unwrap_err();
        assert!(err.contains("HIP_LIB_LOAD_FAILED"));
    }
}