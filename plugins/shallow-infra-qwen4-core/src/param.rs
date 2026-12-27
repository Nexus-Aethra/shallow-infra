//! Typed parameter catalog + GPU expert cache state machine.
//!
//! First-stage policy: all L0-L39 routed experts are host-RAM resident and
//! pinned.  The HBM expert slot pool (default 138 slots/layer, 40 layers) uses:
//! `Free -> Loading -> Ready -> InUse -> Ready` and only `Ready && pin_count==0`
//! slots can return to `Free`.  Prefetch only evicts outside
//! `current ∪ next_predicted`; demand may evict a next-predicted non-current
//! slot only when no slot outside the working set exists.

use crate::qwen4::{
    ParamMemoryMode, APPROX_EXPERT_SLOT_BYTES, DYNAMIC_EXPERT_LAYERS, MTP_LAYER, NUM_EXPERTS,
    NUM_LAYERS, Qwen4Config,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SlotState {
    Free,
    Loading,
    Ready,
    InUse,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CopyReason {
    Demand,
    Prefetch,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HostExpertState {
    PinnedHostRam,
    NexusFullMapped,
}

#[derive(Clone, Debug, Serialize)]
pub struct HostExpertEntry {
    pub layer: u16,
    pub expert_id: u16,
    pub state: HostExpertState,
}

#[derive(Clone, Debug)]
struct ExpertSlot {
    expert_id: Option<u16>,
    state: SlotState,
    pin_count: u32,
    generation: u64,
    last_used_step: u64,
}

impl Default for ExpertSlot {
    fn default() -> Self {
        Self {
            expert_id: None,
            state: SlotState::Free,
            pin_count: 0,
            generation: 0,
            last_used_step: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct LayerExpertCache {
    slots: Vec<ExpertSlot>,
    resident: HashMap<u16, usize>,
}

impl LayerExpertCache {
    fn new(slots_per_layer: usize) -> Self {
        Self {
            slots: (0..slots_per_layer).map(|_| ExpertSlot::default()).collect(),
            resident: HashMap::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ExpertSlotRef {
    pub expert_id: u16,
    pub slot: usize,
    pub state: SlotState,
    pub generation: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExpertCopyOp {
    pub layer: usize,
    pub expert_id: u16,
    pub slot: usize,
    pub destination_generation: u64,
    pub reason: CopyReason,
    pub bytes: u64,
    pub source_memory_mode: String,
    pub wait_before_compute: bool,
    pub overlap_with_compute: bool,
    pub event_id: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct InflightUpload {
    pub event_id: u64,
    pub layer: usize,
    pub expert_id: u16,
    pub slot: usize,
    pub destination_generation: u64,
    pub bytes: u64,
    pub step_id: u64,
    pub reason: CopyReason,
}

#[derive(Clone, Debug, Serialize)]
pub struct UploadCompleteReport {
    pub event_id: u64,
    pub layer: Option<usize>,
    pub expert_id: Option<u16>,
    pub slot: Option<usize>,
    pub destination_generation: Option<u64>,
    pub promoted_to_ready: bool,
    pub already_completed: bool,
    pub inflight_remaining: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct EvictionRecord {
    pub layer: usize,
    pub slot: usize,
    pub evicted_expert: u16,
    pub replaced_by: u16,
    pub reason: CopyReason,
    pub evicted_was_next_predicted: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct DroppedPrefetch {
    pub expert_id: u16,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct LayerExpertStep {
    pub layer: usize,
    pub static_gpu_resident: bool,
    pub current: Vec<u16>,
    pub next_predicted: Vec<u16>,
    pub overlap_current_next: Vec<u16>,
    pub pinned: Vec<u16>,
    pub pinned_slots: Vec<ExpertSlotRef>,
    pub next_slot_map: Vec<ExpertSlotRef>,
    pub resident_count_before: usize,
    pub resident_count_after: usize,
    pub demand_hits: usize,
    pub demand_loads: usize,
    pub prefetch_hits: usize,
    pub prefetch_loads: usize,
    pub prefetch_dropped: Vec<DroppedPrefetch>,
    pub evictions: Vec<EvictionRecord>,
    pub evicted_next_predicted: usize,
    pub inflight_demand_waits: Vec<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExpertStepReport {
    pub step_id: u64,
    pub active_slot_map_generation: u64,
    pub next_slot_map_generation: u64,
    pub total_layers_reported: usize,
    pub current_experts_total: usize,
    pub overlap_current_next_total: usize,
    pub demand_hits_total: usize,
    pub demand_loads_total: usize,
    pub prefetch_hits_total: usize,
    pub prefetch_loads_total: usize,
    pub prefetch_dropped_total: usize,
    pub evictions_total: usize,
    pub evicted_next_predicted_total: usize,
    pub demand_inflight_waits_total: usize,
    pub host_tier_mapping: String,
    pub working_set_guard_passed: bool,
    pub copy_ops: Vec<ExpertCopyOp>,
    pub layers: Vec<LayerExpertStep>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExpertEndReport {
    pub step_id: u64,
    pub active_slot_map_generation: u64,
    pub next_slot_map_generation: u64,
    pub free_slots: usize,
    pub loading_slots: usize,
    pub ready_slots: usize,
    pub in_use_slots: usize,
    pub resident_experts: usize,
    pub inflight_prefetch_uploads: usize,
    pub inflight_prefetch_bytes: u64,
    pub completed_uploads_total: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ParamManagerState {
    pub dynamic_layers: usize,
    pub slots_per_layer: usize,
    pub total_slots: usize,
    pub free_slots: usize,
    pub loading_slots: usize,
    pub ready_slots: usize,
    pub in_use_slots: usize,
    pub resident_experts: usize,
    pub host_experts: usize,
    pub host_pinned_experts: usize,
    pub host_tier_mapping: String,
    pub host_mapped_file: Option<String>,
    pub host_mapped_bytes: u64,
    pub host_mapped_experts: usize,
    pub dual_line_mode: String,
    pub inflight_prefetch_uploads: usize,
    pub inflight_prefetch_bytes: u64,
    pub inflight_upload_events: Vec<u64>,
    pub completed_uploads_total: u64,
    pub gpu_expert_cache_mib: u64,
    pub slot_bytes_approx: u64,
    pub active_slot_map_generation: u64,
    pub next_slot_map_generation: u64,
    pub pending_step: Option<u64>,
    pub last_step_id: Option<u64>,
    pub last_step_overlap_total: usize,
    pub last_step_demand_loads: usize,
    pub last_step_prefetch_loads: usize,
    pub last_step_evictions: usize,
    pub last_step_prefetch_dropped: usize,
    pub last_step_working_set_guard_passed: bool,
}

struct PendingStep {
    step_id: u64,
}

pub struct ParameterManager {
    config: Qwen4Config,
    host_experts: Vec<HostExpertEntry>,
    layers: Vec<LayerExpertCache>,
    active_generation: u64,
    next_generation: u64,
    event_counter: u64,
    step_counter: u64,
    pending: Option<PendingStep>,
    last_report: Option<ExpertStepReport>,
    host_mapping_file: Option<String>,
    host_mapping_bytes: u64,
    inflight_uploads: BTreeMap<u64, InflightUpload>,
    completed_upload_events: BTreeSet<u64>,
    completed_uploads_total: u64,
}

impl ParameterManager {
    pub fn new(config: Qwen4Config) -> Self {
        let slots_per_layer = config.slots_per_layer.max(1);
        let layers = (0..DYNAMIC_EXPERT_LAYERS)
            .map(|_| LayerExpertCache::new(slots_per_layer))
            .collect();
        let host_state = match config.param_memory_mode {
            ParamMemoryMode::HostRamPinned => HostExpertState::PinnedHostRam,
            ParamMemoryMode::NexusFullMapped => HostExpertState::NexusFullMapped,
        };
        let mut host_experts = Vec::with_capacity(DYNAMIC_EXPERT_LAYERS * NUM_EXPERTS);
        for layer in 0..DYNAMIC_EXPERT_LAYERS {
            for expert_id in 0..NUM_EXPERTS {
                host_experts.push(HostExpertEntry {
                    layer: layer as u16,
                    expert_id: expert_id as u16,
                    state: host_state,
                });
            }
        }
        Self {
            config,
            host_experts,
            layers,
            active_generation: 1,
            next_generation: 2,
            event_counter: 100,
            step_counter: 0,
            pending: None,
            last_report: None,
            host_mapping_file: None,
            host_mapping_bytes: 0,
            inflight_uploads: BTreeMap::new(),
            completed_upload_events: BTreeSet::new(),
            completed_uploads_total: 0,
        }
    }

    pub fn slots_per_layer(&self) -> usize {
        self.config.slots_per_layer.max(1)
    }

    pub fn memory_mode_label(&self) -> &'static str {
        self.config.param_memory_mode.as_str()
    }

    pub fn host_expert_count(&self) -> usize {
        self.host_experts.len()
    }

    pub fn set_nexus_full_mapped(&mut self, path: String, mapped_bytes: u64) {
        self.config.param_memory_mode = ParamMemoryMode::NexusFullMapped;
        self.host_mapping_file = Some(path);
        self.host_mapping_bytes = mapped_bytes;
        for entry in &mut self.host_experts {
            entry.state = HostExpertState::NexusFullMapped;
        }
    }

    pub fn clear_nexus_full_mapped(&mut self) {
        self.config.param_memory_mode = ParamMemoryMode::HostRamPinned;
        self.host_mapping_file = None;
        self.host_mapping_bytes = 0;
        for entry in &mut self.host_experts {
            entry.state = HostExpertState::PinnedHostRam;
        }
    }

    pub fn begin_step(
        &mut self,
        current_by_layer: &BTreeMap<usize, Vec<u16>>,
        next_by_layer: &BTreeMap<usize, Vec<u16>>,
    ) -> Result<ExpertStepReport, String> {
        if self.pending.is_some() {
            return Err("STEP_ALREADY_PENDING: end_step must be called before begin_step".into());
        }
        validate_layer_map(current_by_layer)?;
        validate_layer_map(next_by_layer)?;

        self.step_counter += 1;
        let step_id = self.step_counter;
        let active_before = self.active_generation;
        let next_generation = self.next_generation;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let mut copy_ops = Vec::new();
        let mut total_current = 0usize;
        let mut total_overlap = 0usize;
        let mut total_demand_hits = 0usize;
        let mut total_demand_loads = 0usize;
        let mut total_prefetch_hits = 0usize;
        let mut total_prefetch_loads = 0usize;
        let mut total_prefetch_dropped = 0usize;
        let mut total_evictions = 0usize;
        let mut total_evicted_next = 0usize;
        let mut total_inflight_waits = 0usize;
        let mut working_set_guard_passed = true;
        let source_memory_mode = self.memory_mode_label().to_string();

        for layer in 0..NUM_LAYERS {
            let current = normalized_experts(current_by_layer.get(&layer));
            let predicted = normalized_experts(next_by_layer.get(&layer));
            let current_set: BTreeSet<u16> = current.iter().copied().collect();
            let predicted_set: BTreeSet<u16> = predicted.iter().copied().collect();
            let overlap: Vec<u16> = current
                .iter()
                .copied()
                .filter(|expert| predicted_set.contains(expert))
                .collect();

            total_current += current.len();
            total_overlap += overlap.len();

            if layer == MTP_LAYER {
                let pinned = current.clone();
                let next_slot_map = current
                    .iter()
                    .chain(predicted.iter())
                    .copied()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .map(|expert_id| ExpertSlotRef {
                        expert_id,
                        slot: 0,
                        state: SlotState::Ready,
                        generation: 0,
                    })
                    .collect();
                layers.push(LayerExpertStep {
                    layer,
                    static_gpu_resident: true,
                    current,
                    next_predicted: predicted,
                    overlap_current_next: overlap,
                    pinned,
                    pinned_slots: Vec::new(),
                    next_slot_map,
                    resident_count_before: NUM_EXPERTS,
                    resident_count_after: NUM_EXPERTS,
                    demand_hits: 0,
                    demand_loads: 0,
                    prefetch_hits: 0,
                    prefetch_loads: 0,
                    prefetch_dropped: Vec::new(),
                    evictions: Vec::new(),
                    evicted_next_predicted: 0,
                    inflight_demand_waits: Vec::new(),
                });
                continue;
            }

            let mut event_counter = self.event_counter;
            let cache = &mut self.layers[layer];
            let resident_before = cache.resident.len();
            let mut demand_hits = 0usize;
            let mut demand_loads = 0usize;
            let mut prefetch_hits = 0usize;
            let mut prefetch_loads = 0usize;
            let mut prefetch_dropped = Vec::new();
            let mut evictions = Vec::new();
            let mut evicted_next_predicted = 0usize;
            let mut pinned_slots = Vec::new();
            let mut inflight_demand_waits = Vec::new();

            if current.len() > cache.slots.len() {
                return Err(format!(
                    "EXPERT_SLOT_EXHAUSTED: layer {layer} current set has {} experts but only {} slots",
                    current.len(),
                    cache.slots.len()
                ));
            }

            // 1) Demand path: pin current experts; never evict current.
            for &expert_id in &current {
                if let Some(&slot_idx) = cache.resident.get(&expert_id) {
                    if cache.slots[slot_idx].state == SlotState::Loading {
                        // Prefetch upload from an earlier step is still in
                        // flight but is now demanded by compute.  Keep the
                        // existing copy, record an explicit compute-side event
                        // wait, and promote the slot to InUse without issuing a
                        // duplicate H2D copy.
                        let slot_generation = cache.slots[slot_idx].generation;
                        let event_id = self
                            .inflight_uploads
                            .iter()
                            .find(|(_, upload)| {
                                upload.layer == layer
                                    && upload.expert_id == expert_id
                                    && upload.slot == slot_idx
                                    && upload.destination_generation == slot_generation
                            })
                            .map(|(&id, _)| id)
                            .ok_or_else(|| {
                                format!(
                                    "EXPERT_LOADING_WITHOUT_EVENT: layer {layer} expert {expert_id} slot {slot_idx}"
                                )
                            })?;
                        self.inflight_uploads.remove(&event_id);
                        self.completed_upload_events.insert(event_id);
                        inflight_demand_waits.push(event_id);
                        let slot = &mut cache.slots[slot_idx];
                        slot.state = SlotState::InUse;
                        slot.pin_count = slot.pin_count.saturating_add(1);
                        slot.last_used_step = step_id;
                        demand_hits += 1;
                        pinned_slots.push(ExpertSlotRef {
                            expert_id,
                            slot: slot_idx,
                            state: slot.state,
                            generation: slot.generation,
                        });
                        continue;
                    }
                    let slot = &mut cache.slots[slot_idx];
                    slot.state = SlotState::InUse;
                    slot.pin_count = slot.pin_count.saturating_add(1);
                    slot.last_used_step = step_id;
                    demand_hits += 1;
                    pinned_slots.push(ExpertSlotRef {
                        expert_id,
                        slot: slot_idx,
                        state: slot.state,
                        generation: slot.generation,
                    });
                    continue;
                }

                let slot_idx = find_free_slot(cache).or_else(|| {
                    find_eviction_slot(cache, &current_set, &predicted_set, true)
                });
                let Some(slot_idx) = slot_idx else {
                    return Err(format!(
                        "EXPERT_SLOT_EXHAUSTED: layer {layer} has no evictable slot for demand expert {expert_id}"
                    ));
                };

                if let Some(evicted_expert) = cache.slots[slot_idx].expert_id {
                    let was_next = predicted_set.contains(&evicted_expert);
                    if was_next {
                        evicted_next_predicted += 1;
                    }
                    cache.resident.remove(&evicted_expert);
                    evictions.push(EvictionRecord {
                        layer,
                        slot: slot_idx,
                        evicted_expert,
                        replaced_by: expert_id,
                        reason: CopyReason::Demand,
                        evicted_was_next_predicted: was_next,
                    });
                }

                demand_loads += 1;
                event_counter += 1;
                let slot = &mut cache.slots[slot_idx];
                slot.generation += 1;
                slot.expert_id = Some(expert_id);
                slot.state = SlotState::InUse;
                slot.pin_count = 1;
                slot.last_used_step = step_id;
                let generation = slot.generation;
                cache.resident.insert(expert_id, slot_idx);
                copy_ops.push(ExpertCopyOp {
                    layer,
                    expert_id,
                    slot: slot_idx,
                    destination_generation: generation,
                    reason: CopyReason::Demand,
                    bytes: APPROX_EXPERT_SLOT_BYTES,
                    source_memory_mode: source_memory_mode.clone(),
                    wait_before_compute: true,
                    overlap_with_compute: false,
                    event_id: event_counter,
                });
                pinned_slots.push(ExpertSlotRef {
                    expert_id,
                    slot: slot_idx,
                    state: SlotState::InUse,
                    generation,
                });
            }

            // 2) Prefetch path: only free slots or Ready slots outside current∪next.
            let mut next_slot_map = BTreeMap::new();
            for &expert_id in &current {
                if let Some(&slot_idx) = cache.resident.get(&expert_id) {
                    let slot = &cache.slots[slot_idx];
                    next_slot_map.insert(
                        expert_id,
                        ExpertSlotRef {
                            expert_id,
                            slot: slot_idx,
                            state: slot.state,
                            generation: slot.generation,
                        },
                    );
                }
            }

            for &expert_id in &predicted {
                if current_set.contains(&expert_id) {
                    prefetch_hits += 1;
                    continue;
                }
                if let Some(&slot_idx) = cache.resident.get(&expert_id) {
                    let slot = &mut cache.slots[slot_idx];
                    slot.last_used_step = step_id;
                    prefetch_hits += 1;
                    next_slot_map.insert(
                        expert_id,
                        ExpertSlotRef {
                            expert_id,
                            slot: slot_idx,
                            state: slot.state,
                            generation: slot.generation,
                        },
                    );
                    continue;
                }

                let candidate = find_free_slot(cache).or_else(|| {
                    find_eviction_slot(cache, &current_set, &predicted_set, false)
                });
                let Some(slot_idx) = candidate else {
                    prefetch_dropped.push(DroppedPrefetch {
                        expert_id,
                        reason: "NO_SLOT_OUTSIDE_PROTECTED_WORKING_SET".into(),
                    });
                    continue;
                };

                if let Some(evicted_expert) = cache.slots[slot_idx].expert_id {
                    let was_next = predicted_set.contains(&evicted_expert);
                    if was_next {
                        working_set_guard_passed = false;
                        evicted_next_predicted += 1;
                    }
                    cache.resident.remove(&evicted_expert);
                    evictions.push(EvictionRecord {
                        layer,
                        slot: slot_idx,
                        evicted_expert,
                        replaced_by: expert_id,
                        reason: CopyReason::Prefetch,
                        evicted_was_next_predicted: was_next,
                    });
                }

                prefetch_loads += 1;
                event_counter += 1;
                let slot = &mut cache.slots[slot_idx];
                slot.generation += 1;
                slot.expert_id = Some(expert_id);
                slot.state = SlotState::Loading;
                slot.pin_count = 0;
                slot.last_used_step = step_id;
                let generation = slot.generation;
                cache.resident.insert(expert_id, slot_idx);
                self.inflight_uploads.insert(
                    event_counter,
                    InflightUpload {
                        event_id: event_counter,
                        layer,
                        expert_id,
                        slot: slot_idx,
                        destination_generation: generation,
                        bytes: APPROX_EXPERT_SLOT_BYTES,
                        step_id,
                        reason: CopyReason::Prefetch,
                    },
                );
                copy_ops.push(ExpertCopyOp {
                    layer,
                    expert_id,
                    slot: slot_idx,
                    destination_generation: generation,
                    reason: CopyReason::Prefetch,
                    bytes: APPROX_EXPERT_SLOT_BYTES,
                    source_memory_mode: source_memory_mode.clone(),
                    wait_before_compute: false,
                    overlap_with_compute: true,
                    event_id: event_counter,
                });
                next_slot_map.insert(
                    expert_id,
                    ExpertSlotRef {
                        expert_id,
                        slot: slot_idx,
                        state: SlotState::Loading,
                        generation,
                    },
                );
            }

            self.event_counter = event_counter;
            let resident_after = cache.resident.len();
            let pinned: Vec<u16> = pinned_slots.iter().map(|s| s.expert_id).collect();
            let next_slot_map: Vec<ExpertSlotRef> = next_slot_map.into_values().collect();

            if evictions
                .iter()
                .any(|record| current_set.contains(&record.evicted_expert))
            {
                working_set_guard_passed = false;
            }

            total_demand_hits += demand_hits;
            total_demand_loads += demand_loads;
            total_prefetch_hits += prefetch_hits;
            total_prefetch_loads += prefetch_loads;
            total_prefetch_dropped += prefetch_dropped.len();
            total_evictions += evictions.len();
            total_evicted_next += evicted_next_predicted;
            total_inflight_waits += inflight_demand_waits.len();

            layers.push(LayerExpertStep {
                layer,
                static_gpu_resident: false,
                current,
                next_predicted: predicted,
                overlap_current_next: overlap,
                pinned,
                pinned_slots,
                next_slot_map,
                resident_count_before: resident_before,
                resident_count_after: resident_after,
                demand_hits,
                demand_loads,
                prefetch_hits,
                prefetch_loads,
                prefetch_dropped,
                evictions,
                evicted_next_predicted,
                inflight_demand_waits,
            });
        }

        let report = ExpertStepReport {
            step_id,
            active_slot_map_generation: active_before,
            next_slot_map_generation: next_generation,
            total_layers_reported: layers.len(),
            current_experts_total: total_current,
            overlap_current_next_total: total_overlap,
            demand_hits_total: total_demand_hits,
            demand_loads_total: total_demand_loads,
            prefetch_hits_total: total_prefetch_hits,
            prefetch_loads_total: total_prefetch_loads,
            prefetch_dropped_total: total_prefetch_dropped,
            evictions_total: total_evictions,
            evicted_next_predicted_total: total_evicted_next,
            demand_inflight_waits_total: total_inflight_waits,
            host_tier_mapping: source_memory_mode,
            working_set_guard_passed,
            copy_ops,
            layers,
        };

        self.pending = Some(PendingStep { step_id });
        self.last_report = Some(report.clone());
        Ok(report)
    }

    pub fn end_step(&mut self) -> Result<ExpertEndReport, String> {
        let pending = self
            .pending
            .take()
            .ok_or_else(|| "NO_PENDING_STEP: begin_step must be called first".to_string())?;
        for cache in &mut self.layers {
            for slot in &mut cache.slots {
                match slot.state {
                    SlotState::InUse => {
                        slot.state = SlotState::Ready;
                        slot.pin_count = 0;
                    }
                    // Prefetch uploads continue on the copy line after the
                    // compute step ends; only complete_upload(event_id)
                    // promotes Loading -> Ready.
                    SlotState::Loading | SlotState::Free | SlotState::Ready => {}
                }
            }
        }
        self.active_generation = self.next_generation;
        self.next_generation += 1;
        let counts = self.slot_counts();
        let (inflight_count, inflight_bytes) = self.inflight_summary();
        let report = ExpertEndReport {
            step_id: pending.step_id,
            active_slot_map_generation: self.active_generation,
            next_slot_map_generation: self.next_generation,
            free_slots: counts.0,
            loading_slots: counts.1,
            ready_slots: counts.2,
            in_use_slots: counts.3,
            resident_experts: self.total_resident_experts(),
            inflight_prefetch_uploads: inflight_count,
            inflight_prefetch_bytes: inflight_bytes,
            completed_uploads_total: self.completed_uploads_total,
        };
        Ok(report)
    }

    /// Complete one asynchronous prefetch upload when its copy-stream event
    /// has been signaled.  Idempotent for events already consumed by a
    /// demand-side wait or a previous completion call.
    pub fn complete_upload(&mut self, event_id: u64) -> Result<UploadCompleteReport, String> {
        if let Some(upload) = self.inflight_uploads.remove(&event_id) {
            self.completed_upload_events.insert(event_id);
            let mut promoted = false;
            if upload.layer < self.layers.len() {
                let cache = &mut self.layers[upload.layer];
                if let Some(&slot_idx) = cache.resident.get(&upload.expert_id) {
                    let slot = &mut cache.slots[slot_idx];
                    if slot.generation == upload.destination_generation
                        && slot.state == SlotState::Loading
                    {
                        slot.state = SlotState::Ready;
                        promoted = true;
                        self.completed_uploads_total += 1;
                    }
                }
            }
            return Ok(UploadCompleteReport {
                event_id,
                layer: Some(upload.layer),
                expert_id: Some(upload.expert_id),
                slot: Some(upload.slot),
                destination_generation: Some(upload.destination_generation),
                promoted_to_ready: promoted,
                already_completed: false,
                inflight_remaining: self.inflight_uploads.len(),
            });
        }
        if self.completed_upload_events.contains(&event_id) {
            return Ok(UploadCompleteReport {
                event_id,
                layer: None,
                expert_id: None,
                slot: None,
                destination_generation: None,
                promoted_to_ready: false,
                already_completed: true,
                inflight_remaining: self.inflight_uploads.len(),
            });
        }
        Err(format!("UNKNOWN_UPLOAD_EVENT: {event_id}"))
    }

    /// Complete all currently in-flight prefetch uploads (used by synchronous
    /// `step()` convenience and by tests that model the copy line finishing).
    pub fn complete_all_uploads(&mut self) -> Result<Vec<UploadCompleteReport>, String> {
        let ids: Vec<u64> = self.inflight_uploads.keys().copied().collect();
        let mut reports = Vec::with_capacity(ids.len());
        for id in ids {
            reports.push(self.complete_upload(id)?);
        }
        Ok(reports)
    }

    fn inflight_summary(&self) -> (usize, u64) {
        let bytes = self
            .inflight_uploads
            .values()
            .map(|upload| upload.bytes)
            .sum();
        (self.inflight_uploads.len(), bytes)
    }

    fn slot_counts(&self) -> (usize, usize, usize, usize) {
        let mut free = 0usize;
        let mut loading = 0usize;
        let mut ready = 0usize;
        let mut in_use = 0usize;
        for cache in &self.layers {
            for slot in &cache.slots {
                match slot.state {
                    SlotState::Free => free += 1,
                    SlotState::Loading => loading += 1,
                    SlotState::Ready => ready += 1,
                    SlotState::InUse => in_use += 1,
                }
            }
        }
        (free, loading, ready, in_use)
    }

    fn total_resident_experts(&self) -> usize {
        self.layers.iter().map(|cache| cache.resident.len()).sum()
    }

    pub fn state(&self) -> ParamManagerState {
        let (free, loading, ready, in_use) = self.slot_counts();
        let total_slots = free + loading + ready + in_use;
        let last = self.last_report.as_ref();
        let host_pinned = self
            .host_experts
            .iter()
            .filter(|entry| entry.state == HostExpertState::PinnedHostRam)
            .count();
        let host_mapped = self
            .host_experts
            .iter()
            .filter(|entry| entry.state == HostExpertState::NexusFullMapped)
            .count();
        let (inflight_count, inflight_bytes) = self.inflight_summary();
        let inflight_events: Vec<u64> = self.inflight_uploads.keys().copied().collect();
        ParamManagerState {
            dynamic_layers: self.layers.len(),
            slots_per_layer: self.slots_per_layer(),
            total_slots,
            free_slots: free,
            loading_slots: loading,
            ready_slots: ready,
            in_use_slots: in_use,
            resident_experts: self.total_resident_experts(),
            host_experts: self.host_experts.len(),
            host_pinned_experts: host_pinned,
            host_tier_mapping: self.memory_mode_label().to_string(),
            host_mapped_file: self.host_mapping_file.clone(),
            host_mapped_bytes: self.host_mapping_bytes,
            host_mapped_experts: host_mapped,
            dual_line_mode: "gpu_compute_line+host_prefetch_line".into(),
            inflight_prefetch_uploads: inflight_count,
            inflight_prefetch_bytes: inflight_bytes,
            inflight_upload_events: inflight_events,
            completed_uploads_total: self.completed_uploads_total,
            gpu_expert_cache_mib: self.config.gpu_expert_cache_mib,
            slot_bytes_approx: APPROX_EXPERT_SLOT_BYTES,
            active_slot_map_generation: self.active_generation,
            next_slot_map_generation: self.next_generation,
            pending_step: self.pending.as_ref().map(|p| p.step_id),
            last_step_id: last.map(|r| r.step_id),
            last_step_overlap_total: last.map(|r| r.overlap_current_next_total).unwrap_or(0),
            last_step_demand_loads: last.map(|r| r.demand_loads_total).unwrap_or(0),
            last_step_prefetch_loads: last.map(|r| r.prefetch_loads_total).unwrap_or(0),
            last_step_evictions: last.map(|r| r.evictions_total).unwrap_or(0),
            last_step_prefetch_dropped: last.map(|r| r.prefetch_dropped_total).unwrap_or(0),
            last_step_working_set_guard_passed: last
                .map(|r| r.working_set_guard_passed)
                .unwrap_or(true),
        }
    }

    pub fn last_report(&self) -> Option<&ExpertStepReport> {
        self.last_report.as_ref()
    }
}

fn validate_layer_map(map: &BTreeMap<usize, Vec<u16>>) -> Result<(), String> {
    for (&layer, experts) in map {
        if layer >= NUM_LAYERS {
            return Err(format!("INVALID_LAYER: {layer} out of range 0..{NUM_LAYERS}"));
        }
        for &expert in experts {
            if expert as usize >= NUM_EXPERTS {
                return Err(format!(
                    "INVALID_EXPERT: layer {layer} expert {expert} out of range 0..{NUM_EXPERTS}"
                ));
            }
        }
    }
    Ok(())
}

fn normalized_experts(input: Option<&Vec<u16>>) -> Vec<u16> {
    let Some(values) = input else {
        return Vec::new();
    };
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for &value in values {
        if seen.insert(value) {
            out.push(value);
        }
    }
    out
}

fn find_free_slot(cache: &LayerExpertCache) -> Option<usize> {
    cache
        .slots
        .iter()
        .position(|slot| slot.state == SlotState::Free && slot.expert_id.is_none())
}

fn find_eviction_slot(
    cache: &LayerExpertCache,
    current_set: &BTreeSet<u16>,
    predicted_set: &BTreeSet<u16>,
    allow_next_predicted: bool,
) -> Option<usize> {
    let mut best: Option<((u8, u64, usize), usize)> = None;
    for (slot_idx, slot) in cache.slots.iter().enumerate() {
        if slot.state != SlotState::Ready || slot.pin_count != 0 {
            continue;
        }
        let Some(expert_id) = slot.expert_id else {
            continue;
        };
        if current_set.contains(&expert_id) {
            continue;
        }
        let priority = if predicted_set.contains(&expert_id) {
            if !allow_next_predicted {
                continue;
            }
            1u8
        } else {
            0u8
        };
        let key = (priority, slot.last_used_step, slot_idx);
        if best.map(|(b, _)| key < b).unwrap_or(true) {
            best = Some((key, slot_idx));
        }
    }
    best.map(|(_, slot_idx)| slot_idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(usize, &[u16])]) -> BTreeMap<usize, Vec<u16>> {
        entries
            .iter()
            .map(|(layer, values)| (*layer, values.to_vec()))
            .collect()
    }

    #[test]
    fn overlap_is_reused_and_prefetch_overlaps_demand_copy() {
        let config = Qwen4Config {
            slots_per_layer: 4,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        let report = mgr
            .begin_step(&map(&[(0, &[1, 2])]), &map(&[(0, &[2, 3])]))
            .unwrap();
        assert_eq!(report.overlap_current_next_total, 1);
        assert_eq!(report.demand_loads_total, 2);
        assert_eq!(report.prefetch_loads_total, 1);
        assert_eq!(report.evictions_total, 0);
        assert_eq!(report.evicted_next_predicted_total, 0);
        assert!(report.working_set_guard_passed);
        let layer = &report.layers[0];
        assert_eq!(layer.pinned, vec![1, 2]);
        assert_eq!(layer.overlap_current_next, vec![2]);
        assert!(layer.prefetch_dropped.is_empty());
        let demand: Vec<_> = report
            .copy_ops
            .iter()
            .filter(|c| c.reason == CopyReason::Demand)
            .collect();
        let prefetch: Vec<_> = report
            .copy_ops
            .iter()
            .filter(|c| c.reason == CopyReason::Prefetch)
            .collect();
        assert_eq!(demand.len(), 2);
        assert!(demand.iter().all(|c| c.wait_before_compute && !c.overlap_with_compute));
        assert_eq!(prefetch.len(), 1);
        assert!(prefetch.iter().all(|c| !c.wait_before_compute && c.overlap_with_compute));
        assert_eq!(mgr.state().inflight_prefetch_uploads, 1);

        // The prefetch copy is still in flight at end_step; completion is an
        // explicit copy-line event and must be reported through upload_complete.
        let completed = mgr.complete_all_uploads().unwrap();
        assert_eq!(completed.len(), 1);
        assert!(completed[0].promoted_to_ready);
        assert_eq!(mgr.state().inflight_prefetch_uploads, 0);

        let end = mgr.end_step().unwrap();
        assert_eq!(end.loading_slots, 0);
        assert_eq!(end.in_use_slots, 0);
        assert_eq!(end.ready_slots, 3);
        assert_eq!(end.free_slots, DYNAMIC_EXPERT_LAYERS * 4 - 3);
        assert_eq!(end.active_slot_map_generation, 2);
        assert_eq!(end.next_slot_map_generation, 3);
    }

    #[test]
    fn prefetch_does_not_evict_current_or_next_predicted() {
        let config = Qwen4Config {
            slots_per_layer: 2,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        let report = mgr
            .begin_step(&map(&[(0, &[1, 2])]), &map(&[(0, &[2, 3])]))
            .unwrap();
        assert_eq!(report.demand_loads_total, 2);
        assert_eq!(report.prefetch_loads_total, 0);
        assert_eq!(report.prefetch_dropped_total, 1);
        assert_eq!(report.evictions_total, 0);
        assert!(report.working_set_guard_passed);
        assert_eq!(report.layers[0].pinned, vec![1, 2]);
        assert!(report.layers[0].prefetch_dropped[0].reason.contains("NO_SLOT"));
        mgr.end_step().unwrap();
        assert_eq!(mgr.state().in_use_slots, 0);
        assert_eq!(mgr.state().ready_slots, 2);
    }

    #[test]
    fn demand_prefers_evicting_outside_working_set_and_lru() {
        let config = Qwen4Config {
            slots_per_layer: 4,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        mgr.begin_step(&map(&[(0, &[10, 11, 12, 13])]), &BTreeMap::new()).unwrap();
        mgr.end_step().unwrap();
        mgr.begin_step(&map(&[(0, &[10, 11])]), &BTreeMap::new()).unwrap();
        mgr.end_step().unwrap();
        let report = mgr
            .begin_step(&map(&[(0, &[20, 21])]), &map(&[(0, &[20, 21])]))
            .unwrap();
        assert_eq!(report.demand_loads_total, 2);
        assert_eq!(report.evictions_total, 2);
        assert_eq!(report.evicted_next_predicted_total, 0);
        let evicted: BTreeSet<u16> = report.layers[0]
            .evictions
            .iter()
            .map(|e| e.evicted_expert)
            .collect();
        assert_eq!(evicted, [12u16, 13u16].into_iter().collect());
        assert!(report.working_set_guard_passed);
        assert_eq!(report.layers[0].resident_count_after, 4);
        mgr.end_step().unwrap();
    }

    #[test]
    fn demand_may_evict_next_predicted_only_when_no_outside_slot() {
        let config = Qwen4Config {
            slots_per_layer: 2,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        mgr.begin_step(&map(&[(0, &[1, 2])]), &BTreeMap::new()).unwrap();
        mgr.end_step().unwrap();
        // current={3}, predicted={1,2}: working set size 3 > 2 slots, so one
        // next-predicted slot must be evicted for mandatory demand; LRU picks 1.
        let report = mgr
            .begin_step(&map(&[(0, &[3])]), &map(&[(0, &[1, 2])]))
            .unwrap();
        assert_eq!(report.demand_loads_total, 1);
        assert_eq!(report.evictions_total, 1);
        assert_eq!(report.evicted_next_predicted_total, 1);
        assert!(report.working_set_guard_passed);
        assert_eq!(report.layers[0].evictions[0].evicted_expert, 1);
        mgr.end_step().unwrap();
    }

    #[test]
    fn l40_is_static_gpu_resident_not_dynamic_slot() {
        let config = Qwen4Config {
            slots_per_layer: 4,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        let report = mgr
            .begin_step(&map(&[(40, &[5, 6])]), &map(&[(40, &[6, 7])]))
            .unwrap();
        assert!(report.copy_ops.is_empty());
        let l40 = &report.layers[MTP_LAYER];
        assert!(l40.static_gpu_resident);
        assert_eq!(l40.overlap_current_next, vec![6]);
        assert_eq!(l40.next_slot_map.len(), 3);
        mgr.end_step().unwrap();
    }

    #[test]
    fn prefetch_stays_loading_until_upload_event_completes() {
        let config = Qwen4Config {
            slots_per_layer: 4,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        let report = mgr
            .begin_step(&map(&[(0, &[1])]), &map(&[(0, &[2])]))
            .unwrap();
        let prefetch = report
            .copy_ops
            .iter()
            .find(|op| op.reason == CopyReason::Prefetch)
            .unwrap();
        assert_eq!(prefetch.source_memory_mode, "host_ram_pinned");
        let event_id = prefetch.event_id;
        assert_eq!(mgr.state().inflight_prefetch_uploads, 1);
        assert_eq!(mgr.state().inflight_upload_events, vec![event_id]);

        // Compute step ends while copy line is still in flight.
        let end = mgr.end_step().unwrap();
        assert_eq!(end.loading_slots, 1);
        assert_eq!(end.ready_slots, 1);
        assert_eq!(end.inflight_prefetch_uploads, 1);

        let completed = mgr.complete_upload(event_id).unwrap();
        assert!(completed.promoted_to_ready);
        assert_eq!(completed.inflight_remaining, 0);
        assert_eq!(mgr.state().loading_slots, 0);
        assert_eq!(mgr.state().ready_slots, 2);
        assert_eq!(mgr.state().completed_uploads_total, 1);

        // Idempotent late completion.
        let again = mgr.complete_upload(event_id).unwrap();
        assert!(again.already_completed);
    }

    #[test]
    fn demanded_loading_slot_waits_existing_event_without_duplicate_copy() {
        let config = Qwen4Config {
            slots_per_layer: 4,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        let first = mgr
            .begin_step(&map(&[(0, &[1])]), &map(&[(0, &[2])]))
            .unwrap();
        let event_id = first
            .copy_ops
            .iter()
            .find(|op| op.reason == CopyReason::Prefetch)
            .unwrap()
            .event_id;
        mgr.end_step().unwrap();
        let second = mgr
            .begin_step(&map(&[(0, &[2])]), &BTreeMap::new())
            .unwrap();
        assert_eq!(second.demand_hits_total, 1);
        assert_eq!(second.demand_loads_total, 0);
        assert_eq!(second.demand_inflight_waits_total, 1);
        assert_eq!(second.layers[0].inflight_demand_waits, vec![event_id]);
        assert!(second.copy_ops.is_empty());
        assert_eq!(mgr.state().inflight_prefetch_uploads, 0);
        let completed = mgr.complete_upload(event_id).unwrap();
        assert!(completed.already_completed);
        mgr.end_step().unwrap();
    }

    #[test]
    fn nexus_full_mapped_mode_marks_host_tier_and_uses_mapped_source() {
        let config = Qwen4Config {
            slots_per_layer: 4,
            ..Qwen4Config::default()
        };
        let mut mgr = ParameterManager::new(config);
        assert_eq!(mgr.state().host_pinned_experts, DYNAMIC_EXPERT_LAYERS * NUM_EXPERTS);
        mgr.set_nexus_full_mapped("/tmp/nexus_expert_blob.bin".into(), 4096);
        let state = mgr.state();
        assert_eq!(state.host_tier_mapping, "nexus_full_mapped");
        assert_eq!(state.host_mapped_experts, DYNAMIC_EXPERT_LAYERS * NUM_EXPERTS);
        assert_eq!(state.host_pinned_experts, 0);
        assert_eq!(state.host_mapped_bytes, 4096);
        let report = mgr
            .begin_step(&map(&[(0, &[7])]), &map(&[(0, &[8])]))
            .unwrap();
        assert_eq!(report.host_tier_mapping, "nexus_full_mapped");
        assert!(report
            .copy_ops
            .iter()
            .all(|op| op.source_memory_mode == "nexus_full_mapped"));
        assert!(report.copy_ops.len() == 2);
        mgr.complete_all_uploads().unwrap();
        mgr.end_step().unwrap();
    }

}