//! KV paged cache + 30-layer GDN recurrent state manager skeleton.
//!
//! 11 full-attention layers (L3,7,...,39 + L40 MTP): 16-token blocks, F16,
//! 2 KV heads x 256 dim -> 32 KiB/block/layer. 8K single-sequence payload is
//! 512 blocks x 11 layers x 32 KiB = 176 MiB.
//! 30 GDN layers: 2 MiB FP32 recurrent state/layer -> 60 MiB/sequence core.
//! Conv/workspace extra bytes are kept configurable (not fabricated).

use crate::qwen4::{
    full_attention_layers, linear_attention_layers, GDN_RECURRENT_BYTES_PER_LAYER, HEAD_DIM,
    KV_BLOCK_TOKENS, KV_DTYPE_BYTES, KV_HEADS,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KvConfig {
    pub block_tokens: usize,
    pub max_context_tokens: usize,
    pub max_sequences: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub dtype_bytes: usize,
    pub gdn_recurrent_bytes_per_layer: u64,
    pub gdn_conv_bytes_per_layer: u64,
}

impl Default for KvConfig {
    fn default() -> Self {
        Self {
            block_tokens: KV_BLOCK_TOKENS,
            max_context_tokens: 8192,
            max_sequences: 1,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            dtype_bytes: KV_DTYPE_BYTES,
            gdn_recurrent_bytes_per_layer: GDN_RECURRENT_BYTES_PER_LAYER,
            gdn_conv_bytes_per_layer: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KvBlockState {
    Free,
    Active,
    Tentative,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SsmSlotState {
    Free,
    Active,
    Tentative,
}

#[derive(Clone, Debug)]
struct KvBlock {
    state: KvBlockState,
    seq_id: Option<u64>,
    generation: u64,
}

impl Default for KvBlock {
    fn default() -> Self {
        Self {
            state: KvBlockState::Free,
            seq_id: None,
            generation: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct LayerPool {
    blocks: Vec<KvBlock>,
}

impl LayerPool {
    fn new(blocks_per_layer: usize) -> Self {
        Self {
            blocks: vec![KvBlock::default(); blocks_per_layer],
        }
    }
}

#[derive(Clone, Debug)]
struct SsmSlot {
    state: SsmSlotState,
    layer: usize,
    seq_id: Option<u64>,
    generation: u64,
}

impl Default for SsmSlot {
    fn default() -> Self {
        Self {
            state: SsmSlotState::Free,
            layer: 0,
            seq_id: None,
            generation: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct TentativeState {
    checkpoint_generation: u64,
    base_tokens: usize,
    reserved_tokens: usize,
    kv_cow_tail: BTreeMap<usize, Option<usize>>,
    kv_new_blocks: BTreeMap<usize, Vec<usize>>,
    ssm_tentative: BTreeMap<usize, usize>,
}

#[derive(Clone, Debug)]
struct SequenceState {
    seq_id: u64,
    committed_tokens: usize,
    committed_kv: BTreeMap<usize, Vec<usize>>,
    committed_ssm: BTreeMap<usize, usize>,
    tentative: Option<TentativeState>,
    generation: u64,
}

#[derive(Clone, Debug)]
struct ReservedStep {
    seq_id: u64,
    tokens: usize,
    new_blocks: BTreeMap<usize, Vec<usize>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct KvStepHandles {
    pub seq_id: u64,
    pub committed_before: usize,
    pub tokens: usize,
    pub projected_tokens: usize,
    pub kv_block_table: BTreeMap<usize, Vec<usize>>,
    pub ssm_state_slots: BTreeMap<usize, usize>,
    pub kv_block_bytes_per_layer: usize,
    pub ssm_state_bytes_per_sequence: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct KvCommitReport {
    pub seq_id: u64,
    pub tokens_committed: usize,
    pub committed_tokens_after: usize,
    pub newly_committed_blocks: usize,
    pub generation: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TentativeReserveReport {
    pub seq_id: u64,
    pub checkpoint_generation: u64,
    pub base_tokens: usize,
    pub reserved_tokens: usize,
    pub kv_cow_tail_blocks: usize,
    pub kv_new_blocks: usize,
    pub ssm_tentative_slots: usize,
    pub tentative_kv_bytes: u64,
    pub tentative_ssm_bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TentativeFinishReport {
    pub seq_id: u64,
    pub action: String,
    pub accepted_tokens: usize,
    pub committed_tokens_after: usize,
    pub kv_blocks_promoted: usize,
    pub kv_blocks_freed: usize,
    pub ssm_slots_promoted: usize,
    pub ssm_slots_freed: usize,
    pub generation: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SequenceSummary {
    pub seq_id: u64,
    pub committed_tokens: usize,
    pub committed_blocks_total: usize,
    pub committed_block_bytes: u64,
    pub ssm_active_slots: usize,
    pub generation: u64,
    pub has_tentative: bool,
    pub tentative_reserved_tokens: usize,
    pub tentative_checkpoint_generation: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct KvManagerState {
    pub block_tokens: usize,
    pub max_context_tokens: usize,
    pub max_sequences: usize,
    pub kv_layers: Vec<usize>,
    pub linear_layers: Vec<usize>,
    pub kv_block_bytes_per_layer: usize,
    pub kv_blocks_per_layer_pool: usize,
    pub kv_8k_single_seq_payload_bytes: u64,
    pub kv_total_slots: usize,
    pub kv_free_slots: usize,
    pub kv_active_slots: usize,
    pub kv_tentative_slots: usize,
    pub kv_total_bytes: u64,
    pub kv_active_bytes: u64,
    pub kv_tentative_bytes: u64,
    pub kv_free_bytes: u64,
    pub ssm_slots_total: usize,
    pub ssm_slots_free: usize,
    pub ssm_slots_active: usize,
    pub ssm_slots_tentative: usize,
    pub ssm_state_bytes_per_layer: u64,
    pub ssm_state_bytes_per_sequence: u64,
    pub ssm_total_bytes: u64,
    pub ssm_active_bytes: u64,
    pub ssm_tentative_bytes: u64,
    pub pending_step_seq_id: Option<u64>,
    pub pending_step_tokens: Option<usize>,
    pub sequences: Vec<SequenceSummary>,
}

pub struct KvManager {
    config: KvConfig,
    full_layers: Vec<usize>,
    linear_layers: Vec<usize>,
    pools: BTreeMap<usize, LayerPool>,
    ssm_slots: Vec<SsmSlot>,
    sequences: BTreeMap<u64, SequenceState>,
    reserved_step: Option<ReservedStep>,
    checkpoint_counter: u64,
}

impl KvManager {
    pub fn new(config: KvConfig) -> Self {
        let block_tokens = config.block_tokens.max(1);
        let max_sequences = config.max_sequences.max(1);
        let max_context_tokens = config.max_context_tokens.max(1);
        let full_layers = full_attention_layers();
        let linear_layers = linear_attention_layers();
        let base_blocks_per_layer = div_ceil(max_context_tokens, block_tokens);
        let pool_blocks_per_layer = base_blocks_per_layer * max_sequences + 2 * max_sequences;
        let pools = full_layers
            .iter()
            .map(|&layer| (layer, LayerPool::new(pool_blocks_per_layer)))
            .collect();
        let ssm_slot_capacity = linear_layers.len() * max_sequences * 2;
        let ssm_slots = (0..ssm_slot_capacity).map(|_| SsmSlot::default()).collect();
        Self {
            config: KvConfig {
                block_tokens,
                max_sequences,
                max_context_tokens,
                ..config
            },
            full_layers,
            linear_layers,
            pools,
            ssm_slots,
            sequences: BTreeMap::new(),
            reserved_step: None,
            checkpoint_counter: 0,
        }
    }

    pub fn kv_block_bytes_per_layer(&self) -> usize {
        self.config.block_tokens
            * self.config.kv_heads
            * self.config.head_dim
            * 2
            * self.config.dtype_bytes
    }

    pub fn ssm_state_bytes_per_layer(&self) -> u64 {
        self.config.gdn_recurrent_bytes_per_layer + self.config.gdn_conv_bytes_per_layer
    }

    pub fn ssm_state_bytes_per_sequence(&self) -> u64 {
        self.ssm_state_bytes_per_layer() * self.linear_layers.len() as u64
    }

    fn blocks_per_layer_pool(&self) -> usize {
        self.pools.values().next().map(|p| p.blocks.len()).unwrap_or(0)
    }

    pub fn create_sequence(&mut self, seq_id: u64) -> Result<SequenceSummary, String> {
        if self.sequences.contains_key(&seq_id) {
            return self
                .sequence_summary(seq_id)
                .ok_or_else(|| "SEQUENCE_MISSING".to_string());
        }
        if self.sequences.len() >= self.config.max_sequences {
            return Err(format!(
                "SEQ_LIMIT_REACHED: max_sequences={}",
                self.config.max_sequences
            ));
        }
        let needed_ssm = self.linear_layers.len();
        let free_ssm = self
            .ssm_slots
            .iter()
            .filter(|s| s.state == SsmSlotState::Free)
            .count();
        if free_ssm < needed_ssm {
            return Err("SSM_STATE_POOL_EXHAUSTED".into());
        }

        let mut committed_ssm = BTreeMap::new();
        let linear_layers = self.linear_layers.clone();
        for &layer in &linear_layers {
            let slot_idx = self
                .alloc_ssm_slot(layer, seq_id, SsmSlotState::Active)
                .ok_or_else(|| "SSM_STATE_POOL_EXHAUSTED".to_string())?;
            committed_ssm.insert(layer, slot_idx);
        }
        let committed_kv = self
            .full_layers
            .iter()
            .map(|&layer| (layer, Vec::new()))
            .collect();
        self.sequences.insert(
            seq_id,
            SequenceState {
                seq_id,
                committed_tokens: 0,
                committed_kv,
                committed_ssm,
                tentative: None,
                generation: 1,
            },
        );
        self.sequence_summary(seq_id)
            .ok_or_else(|| "SEQUENCE_MISSING".to_string())
    }

    fn ensure_sequence(&mut self, seq_id: u64) -> Result<(), String> {
        if !self.sequences.contains_key(&seq_id) {
            self.create_sequence(seq_id)?;
        }
        Ok(())
    }

    pub fn prepare_step(&mut self, seq_id: u64, tokens: usize) -> Result<KvStepHandles, String> {
        if tokens == 0 {
            return Err("INVALID_TOKEN_COUNT: tokens must be >= 1".into());
        }
        self.ensure_sequence(seq_id)?;
        if self.reserved_step.is_some() {
            return Err("STEP_ALREADY_PREPARED: commit/abort previous step first".into());
        }
        let (base_tokens, has_tentative) = {
            let seq = self.sequences.get(&seq_id).expect("sequence exists");
            (seq.committed_tokens, seq.tentative.is_some())
        };
        if has_tentative {
            return Err("TENTATIVE_ACTIVE: commit or rollback tentative checkpoint first".into());
        }
        let projected_tokens = base_tokens
            .checked_add(tokens)
            .ok_or_else(|| "TOKEN_OVERFLOW".to_string())?;
        if projected_tokens > self.config.max_context_tokens {
            return Err(format!(
                "CONTEXT_LIMIT: projected {projected_tokens} > max_context {}",
                self.config.max_context_tokens
            ));
        }

        let existing_blocks = div_ceil(base_tokens, self.config.block_tokens);
        let needed_blocks = div_ceil(projected_tokens, self.config.block_tokens);
        let extra_blocks = needed_blocks.saturating_sub(existing_blocks);

        let mut new_blocks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut allocated: Vec<(usize, usize)> = Vec::new();
        let mut failure: Option<String> = None;
        let full_layers = self.full_layers.clone();
        'layers: for &layer in &full_layers {
            let mut layer_new = Vec::new();
            for _ in 0..extra_blocks {
                match self.alloc_kv_slot(layer, seq_id, KvBlockState::Active) {
                    Some(slot_idx) => {
                        layer_new.push(slot_idx);
                        allocated.push((layer, slot_idx));
                    }
                    None => {
                        failure = Some(format!(
                            "KV_POOL_EXHAUSTED: layer {layer} needs {extra_blocks} more blocks"
                        ));
                        break 'layers;
                    }
                }
            }
            new_blocks.insert(layer, layer_new);
        }
        if let Some(err) = failure {
            for (layer, slot_idx) in allocated {
                self.free_kv_slot(layer, slot_idx);
            }
            return Err(err);
        }

        let seq = self.sequences.get(&seq_id).expect("sequence exists");
        let mut projected_tables: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &layer in &self.full_layers {
            let mut table = seq.committed_kv.get(&layer).cloned().unwrap_or_default();
            table.extend(new_blocks.get(&layer).cloned().unwrap_or_default());
            projected_tables.insert(layer, table);
        }
        let handles = KvStepHandles {
            seq_id,
            committed_before: base_tokens,
            tokens,
            projected_tokens,
            kv_block_table: projected_tables,
            ssm_state_slots: seq.committed_ssm.clone(),
            kv_block_bytes_per_layer: self.kv_block_bytes_per_layer(),
            ssm_state_bytes_per_sequence: self.ssm_state_bytes_per_sequence(),
        };
        self.reserved_step = Some(ReservedStep {
            seq_id,
            tokens,
            new_blocks,
        });
        Ok(handles)
    }

    pub fn commit_step(&mut self, seq_id: u64, tokens: usize) -> Result<KvCommitReport, String> {
        let reserved = self
            .reserved_step
            .take()
            .ok_or_else(|| "NO_PREPARED_STEP".to_string())?;
        if reserved.seq_id != seq_id || reserved.tokens != tokens {
            return Err(format!(
                "PREPARED_STEP_MISMATCH: prepared seq={} tokens={}, got seq={} tokens={}",
                reserved.seq_id, reserved.tokens, seq_id, tokens
            ));
        }
        let mut committed_blocks = 0usize;
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or_else(|| "SEQUENCE_MISSING".to_string())?;
        for (layer, blocks) in reserved.new_blocks {
            committed_blocks += blocks.len();
            seq.committed_kv.entry(layer).or_default().extend(blocks);
        }
        seq.committed_tokens += tokens;
        seq.generation += 1;
        Ok(KvCommitReport {
            seq_id,
            tokens_committed: tokens,
            committed_tokens_after: seq.committed_tokens,
            newly_committed_blocks: committed_blocks,
            generation: seq.generation,
        })
    }

    pub fn abort_step(&mut self, seq_id: u64) -> Result<usize, String> {
        let reserved = self
            .reserved_step
            .take()
            .ok_or_else(|| "NO_PREPARED_STEP".to_string())?;
        if reserved.seq_id != seq_id {
            return Err("PREPARED_STEP_MISMATCH".into());
        }
        let mut freed = 0usize;
        for (layer, blocks) in reserved.new_blocks {
            for slot_idx in blocks {
                self.free_kv_slot(layer, slot_idx);
                freed += 1;
            }
        }
        Ok(freed)
    }

    pub fn reserve_tentative(
        &mut self,
        seq_id: u64,
        reserved_tokens: usize,
    ) -> Result<TentativeReserveReport, String> {
        if reserved_tokens == 0 {
            return Err("INVALID_TENTATIVE_TOKENS: must be >= 1".into());
        }
        if self.reserved_step.is_some() {
            return Err("STEP_ACTIVE: finish prepared step before tentative reserve".into());
        }
        let base_tokens = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or_else(|| "SEQUENCE_MISSING".to_string())?;
            if seq.tentative.is_some() {
                return Err("TENTATIVE_ALREADY_ACTIVE".into());
            }
            seq.committed_tokens
        };
        let projected = base_tokens
            .checked_add(reserved_tokens)
            .ok_or_else(|| "TOKEN_OVERFLOW".to_string())?;
        if projected > self.config.max_context_tokens {
            return Err(format!(
                "CONTEXT_LIMIT: tentative projected {projected} > max_context {}",
                self.config.max_context_tokens
            ));
        }

        let old_n = div_ceil(base_tokens, self.config.block_tokens);
        let new_n = div_ceil(projected, self.config.block_tokens);
        let need_new_blocks = new_n.saturating_sub(old_n);
        let need_cow_tail = base_tokens % self.config.block_tokens != 0 && old_n > 0;

        let mut kv_cow_tail: BTreeMap<usize, Option<usize>> = BTreeMap::new();
        let mut kv_new_blocks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut allocated_kv: Vec<(usize, usize)> = Vec::new();
        let mut failure: Option<String> = None;

        let full_layers = self.full_layers.clone();
        'kv_alloc: for &layer in &full_layers {
            let cow = if need_cow_tail {
                match self.alloc_kv_slot(layer, seq_id, KvBlockState::Tentative) {
                    Some(slot_idx) => {
                        allocated_kv.push((layer, slot_idx));
                        Some(slot_idx)
                    }
                    None => {
                        failure = Some(format!("KV_POOL_EXHAUSTED: tentative COW layer {layer}"));
                        break 'kv_alloc;
                    }
                }
            } else {
                None
            };
            kv_cow_tail.insert(layer, cow);
            let mut new_blocks = Vec::new();
            for _ in 0..need_new_blocks {
                match self.alloc_kv_slot(layer, seq_id, KvBlockState::Tentative) {
                    Some(slot_idx) => {
                        new_blocks.push(slot_idx);
                        allocated_kv.push((layer, slot_idx));
                    }
                    None => {
                        failure = Some(format!("KV_POOL_EXHAUSTED: tentative new block layer {layer}"));
                        break 'kv_alloc;
                    }
                }
            }
            kv_new_blocks.insert(layer, new_blocks);
        }
        if let Some(err) = failure {
            for (layer, slot_idx) in allocated_kv {
                self.free_kv_slot(layer, slot_idx);
            }
            return Err(err);
        }

        let free_ssm = self
            .ssm_slots
            .iter()
            .filter(|s| s.state == SsmSlotState::Free)
            .count();
        if free_ssm < self.linear_layers.len() {
            for (layer, slot_idx) in allocated_kv {
                self.free_kv_slot(layer, slot_idx);
            }
            return Err("SSM_STATE_POOL_EXHAUSTED: cannot allocate tentative checkpoints".into());
        }
        let mut ssm_tentative = BTreeMap::new();
        let linear_layers = self.linear_layers.clone();
        for &layer in &linear_layers {
            let slot = self
                .alloc_ssm_slot(layer, seq_id, SsmSlotState::Tentative)
                .ok_or_else(|| "SSM_STATE_POOL_EXHAUSTED".to_string())?;
            ssm_tentative.insert(layer, slot);
        }
        self.checkpoint_counter += 1;
        let checkpoint_generation = self.checkpoint_counter;
        let kv_cow_count = kv_cow_tail.values().filter(|v| v.is_some()).count();
        let kv_new_count: usize = kv_new_blocks.values().map(Vec::len).sum();
        let report = TentativeReserveReport {
            seq_id,
            checkpoint_generation,
            base_tokens,
            reserved_tokens,
            kv_cow_tail_blocks: kv_cow_count,
            kv_new_blocks: kv_new_count,
            ssm_tentative_slots: ssm_tentative.len(),
            tentative_kv_bytes: (kv_cow_count + kv_new_count) as u64
                * self.kv_block_bytes_per_layer() as u64,
            tentative_ssm_bytes: ssm_tentative.len() as u64 * self.ssm_state_bytes_per_layer(),
        };
        let seq = self.sequences.get_mut(&seq_id).expect("sequence exists");
        seq.tentative = Some(TentativeState {
            checkpoint_generation,
            base_tokens,
            reserved_tokens,
            kv_cow_tail,
            kv_new_blocks,
            ssm_tentative,
        });
        Ok(report)
    }

    pub fn commit_tentative(
        &mut self,
        seq_id: u64,
        accepted_tokens: usize,
    ) -> Result<TentativeFinishReport, String> {
        let tentative = {
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or_else(|| "SEQUENCE_MISSING".to_string())?;
            seq.tentative
                .take()
                .ok_or_else(|| "NO_TENTATIVE_CHECKPOINT".to_string())?
        };
        if accepted_tokens > tentative.reserved_tokens {
            self.sequences.get_mut(&seq_id).unwrap().tentative = Some(tentative);
            return Err("ACCEPTED_EXCEEDS_RESERVED".into());
        }
        if accepted_tokens == 0 {
            let freed = self.release_tentative(tentative);
            let seq = self.sequences.get(&seq_id).expect("sequence exists");
            return Ok(TentativeFinishReport {
                seq_id,
                action: "rollback_empty_accept".into(),
                accepted_tokens: 0,
                committed_tokens_after: seq.committed_tokens,
                kv_blocks_promoted: 0,
                kv_blocks_freed: freed.0,
                ssm_slots_promoted: 0,
                ssm_slots_freed: freed.1,
                generation: seq.generation,
            });
        }

        let base_tokens = tentative.base_tokens;
        let old_n = div_ceil(base_tokens, self.config.block_tokens);
        let new_n = div_ceil(base_tokens + accepted_tokens, self.config.block_tokens);
        let needed_new = new_n.saturating_sub(old_n);

        let mut kv_blocks_promoted = 0usize;
        let mut kv_blocks_freed = 0usize;
        let mut ssm_slots_promoted = 0usize;
        let mut ssm_slots_freed = 0usize;

        let full_layers = self.full_layers.clone();
        for &layer in &full_layers {
            let mut new_blocks = tentative
                .kv_new_blocks
                .get(&layer)
                .cloned()
                .unwrap_or_default();
            let take_n = needed_new.min(new_blocks.len());
            let promote_blocks: Vec<usize> = new_blocks.drain(..take_n).collect();
            for slot_idx in new_blocks {
                self.free_kv_slot(layer, slot_idx);
                kv_blocks_freed += 1;
            }
            if let Some(Some(cow_slot)) = tentative.kv_cow_tail.get(&layer).copied() {
                if base_tokens % self.config.block_tokens != 0 && old_n > 0 {
                    let old_tail_slot = {
                        let seq = self.sequences.get_mut(&seq_id).unwrap();
                        let table = seq.committed_kv.entry(layer).or_default();
                        if let Some(last) = table.last_mut() {
                            let old = *last;
                            *last = cow_slot;
                            Some(old)
                        } else {
                            None
                        }
                    };
                    if let Some(old) = old_tail_slot {
                        self.free_kv_slot(layer, old);
                        kv_blocks_freed += 1;
                    }
                    if let Some(pool) = self.pools.get_mut(&layer) {
                        if let Some(block) = pool.blocks.get_mut(cow_slot) {
                            block.state = KvBlockState::Active;
                        }
                    }
                    kv_blocks_promoted += 1;
                } else {
                    self.free_kv_slot(layer, cow_slot);
                    kv_blocks_freed += 1;
                }
            }
            for slot_idx in promote_blocks {
                if let Some(pool) = self.pools.get_mut(&layer) {
                    if let Some(block) = pool.blocks.get_mut(slot_idx) {
                        block.state = KvBlockState::Active;
                    }
                }
                self.sequences
                    .get_mut(&seq_id)
                    .unwrap()
                    .committed_kv
                    .entry(layer)
                    .or_default()
                    .push(slot_idx);
                kv_blocks_promoted += 1;
            }
        }

        let linear_layers = self.linear_layers.clone();
        for &layer in &linear_layers {
            if let Some(&tentative_slot) = tentative.ssm_tentative.get(&layer) {
                let old_slot = self
                    .sequences
                    .get_mut(&seq_id)
                    .unwrap()
                    .committed_ssm
                    .insert(layer, tentative_slot);
                if let Some(slot) = self.ssm_slots.get_mut(tentative_slot) {
                    slot.state = SsmSlotState::Active;
                }
                ssm_slots_promoted += 1;
                if let Some(old) = old_slot {
                    self.free_ssm_slot(old);
                    ssm_slots_freed += 1;
                }
            }
        }

        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.committed_tokens = base_tokens + accepted_tokens;
        seq.generation += 1;
        Ok(TentativeFinishReport {
            seq_id,
            action: "commit".into(),
            accepted_tokens,
            committed_tokens_after: seq.committed_tokens,
            kv_blocks_promoted,
            kv_blocks_freed,
            ssm_slots_promoted,
            ssm_slots_freed,
            generation: seq.generation,
        })
    }

    pub fn rollback_tentative(&mut self, seq_id: u64) -> Result<TentativeFinishReport, String> {
        let tentative = {
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or_else(|| "SEQUENCE_MISSING".to_string())?;
            seq.tentative
                .take()
                .ok_or_else(|| "NO_TENTATIVE_CHECKPOINT".to_string())?
        };
        let (kv_blocks_freed, ssm_slots_freed) = self.release_tentative(tentative);
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.generation += 1;
        Ok(TentativeFinishReport {
            seq_id,
            action: "rollback".into(),
            accepted_tokens: 0,
            committed_tokens_after: seq.committed_tokens,
            kv_blocks_promoted: 0,
            kv_blocks_freed,
            ssm_slots_promoted: 0,
            ssm_slots_freed,
            generation: seq.generation,
        })
    }

    fn release_tentative(&mut self, tentative: TentativeState) -> (usize, usize) {
        let mut kv_freed = 0usize;
        for (layer, cow) in tentative.kv_cow_tail {
            if let Some(slot) = cow {
                self.free_kv_slot(layer, slot);
                kv_freed += 1;
            }
        }
        for (layer, blocks) in tentative.kv_new_blocks {
            for slot in blocks {
                self.free_kv_slot(layer, slot);
                kv_freed += 1;
            }
        }
        let mut ssm_freed = 0usize;
        for (_layer, slot) in tentative.ssm_tentative {
            self.free_ssm_slot(slot);
            ssm_freed += 1;
        }
        (kv_freed, ssm_freed)
    }

    fn alloc_kv_slot(&mut self, layer: usize, seq_id: u64, state: KvBlockState) -> Option<usize> {
        let pool = self.pools.get_mut(&layer)?;
        let (slot_idx, block) = pool
            .blocks
            .iter_mut()
            .enumerate()
            .find(|(_, block)| block.state == KvBlockState::Free)?;
        block.generation += 1;
        block.state = state;
        block.seq_id = Some(seq_id);
        Some(slot_idx)
    }

    fn free_kv_slot(&mut self, layer: usize, slot_idx: usize) {
        if let Some(pool) = self.pools.get_mut(&layer) {
            if let Some(block) = pool.blocks.get_mut(slot_idx) {
                block.state = KvBlockState::Free;
                block.seq_id = None;
                block.generation += 1;
            }
        }
    }

    fn alloc_ssm_slot(&mut self, layer: usize, seq_id: u64, state: SsmSlotState) -> Option<usize> {
        let (slot_idx, slot) = self
            .ssm_slots
            .iter_mut()
            .enumerate()
            .find(|(_, slot)| slot.state == SsmSlotState::Free)?;
        slot.generation += 1;
        slot.state = state;
        slot.layer = layer;
        slot.seq_id = Some(seq_id);
        Some(slot_idx)
    }

    fn free_ssm_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = self.ssm_slots.get_mut(slot_idx) {
            slot.state = SsmSlotState::Free;
            slot.seq_id = None;
            slot.generation += 1;
        }
    }

    fn sequence_summary(&self, seq_id: u64) -> Option<SequenceSummary> {
        let seq = self.sequences.get(&seq_id)?;
        let committed_blocks_total: usize = seq.committed_kv.values().map(Vec::len).sum();
        Some(SequenceSummary {
            seq_id: seq.seq_id,
            committed_tokens: seq.committed_tokens,
            committed_blocks_total,
            committed_block_bytes: committed_blocks_total as u64
                * self.kv_block_bytes_per_layer() as u64,
            ssm_active_slots: seq.committed_ssm.len(),
            generation: seq.generation,
            has_tentative: seq.tentative.is_some(),
            tentative_reserved_tokens: seq
                .tentative
                .as_ref()
                .map(|t| t.reserved_tokens)
                .unwrap_or(0),
            tentative_checkpoint_generation: seq.tentative.as_ref().map(|t| t.checkpoint_generation),
        })
    }

    pub fn state(&self) -> KvManagerState {
        let mut kv_free = 0usize;
        let mut kv_active = 0usize;
        let mut kv_tentative = 0usize;
        for pool in self.pools.values() {
            for block in &pool.blocks {
                match block.state {
                    KvBlockState::Free => kv_free += 1,
                    KvBlockState::Active => kv_active += 1,
                    KvBlockState::Tentative => kv_tentative += 1,
                }
            }
        }
        let kv_total = kv_free + kv_active + kv_tentative;
        let kv_block_bytes = self.kv_block_bytes_per_layer() as u64;
        let mut ssm_free = 0usize;
        let mut ssm_active = 0usize;
        let mut ssm_tentative = 0usize;
        for slot in &self.ssm_slots {
            match slot.state {
                SsmSlotState::Free => ssm_free += 1,
                SsmSlotState::Active => ssm_active += 1,
                SsmSlotState::Tentative => ssm_tentative += 1,
            }
        }
        let ssm_slot_bytes = self.ssm_state_bytes_per_layer();
        let sequences = self
            .sequences
            .keys()
            .filter_map(|&seq_id| self.sequence_summary(seq_id))
            .collect();
        let payload_8k_blocks = div_ceil(8192, self.config.block_tokens);
        let payload_8k_bytes = payload_8k_blocks as u64
            * self.full_layers.len() as u64
            * kv_block_bytes;
        KvManagerState {
            block_tokens: self.config.block_tokens,
            max_context_tokens: self.config.max_context_tokens,
            max_sequences: self.config.max_sequences,
            kv_layers: self.full_layers.clone(),
            linear_layers: self.linear_layers.clone(),
            kv_block_bytes_per_layer: kv_block_bytes as usize,
            kv_blocks_per_layer_pool: self.blocks_per_layer_pool(),
            kv_8k_single_seq_payload_bytes: payload_8k_bytes,
            kv_total_slots: kv_total,
            kv_free_slots: kv_free,
            kv_active_slots: kv_active,
            kv_tentative_slots: kv_tentative,
            kv_total_bytes: kv_total as u64 * kv_block_bytes,
            kv_active_bytes: kv_active as u64 * kv_block_bytes,
            kv_tentative_bytes: kv_tentative as u64 * kv_block_bytes,
            kv_free_bytes: kv_free as u64 * kv_block_bytes,
            ssm_slots_total: self.ssm_slots.len(),
            ssm_slots_free: ssm_free,
            ssm_slots_active: ssm_active,
            ssm_slots_tentative: ssm_tentative,
            ssm_state_bytes_per_layer: ssm_slot_bytes,
            ssm_state_bytes_per_sequence: self.ssm_state_bytes_per_sequence(),
            ssm_total_bytes: self.ssm_slots.len() as u64 * ssm_slot_bytes,
            ssm_active_bytes: ssm_active as u64 * ssm_slot_bytes,
            ssm_tentative_bytes: ssm_tentative as u64 * ssm_slot_bytes,
            pending_step_seq_id: self.reserved_step.as_ref().map(|r| r.seq_id),
            pending_step_tokens: self.reserved_step.as_ref().map(|r| r.tokens),
            sequences,
        }
    }
}

fn div_ceil(a: usize, b: usize) -> usize {
    if b == 0 {
        0
    } else {
        a.div_ceil(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_and_state_layout_matches_qwen4_numbers() {
        let mgr = KvManager::new(KvConfig::default());
        assert_eq!(mgr.full_layers.len(), 11);
        assert_eq!(mgr.linear_layers.len(), 30);
        assert_eq!(mgr.kv_block_bytes_per_layer(), 32 * 1024);
        assert_eq!(mgr.ssm_state_bytes_per_layer(), 2 * 1024 * 1024);
        assert_eq!(mgr.ssm_state_bytes_per_sequence(), 60 * 1024 * 1024);
        let state = mgr.state();
        assert_eq!(state.kv_8k_single_seq_payload_bytes, 176 * 1024 * 1024);
    }

    #[test]
    fn sequence_append_allocates_32k_blocks_per_full_layer() {
        let mut mgr = KvManager::new(KvConfig::default());
        let seq = mgr.create_sequence(1).unwrap();
        assert_eq!(seq.committed_tokens, 0);
        assert_eq!(seq.ssm_active_slots, 30);
        let handles = mgr.prepare_step(1, 16).unwrap();
        assert_eq!(handles.kv_block_table.len(), 11);
        assert!(handles.kv_block_table.values().all(|t| t.len() == 1));
        assert_eq!(handles.ssm_state_slots.len(), 30);
        let committed = mgr.commit_step(1, 16).unwrap();
        assert_eq!(committed.committed_tokens_after, 16);
        assert_eq!(committed.newly_committed_blocks, 11);
        assert_eq!(
            mgr.sequence_summary(1).unwrap().committed_block_bytes,
            11 * 32 * 1024
        );
        let handles = mgr.prepare_step(1, 1).unwrap();
        assert!(handles.kv_block_table.values().all(|t| t.len() == 2));
        mgr.commit_step(1, 1).unwrap();
        assert_eq!(mgr.sequence_summary(1).unwrap().committed_tokens, 17);
        assert_eq!(mgr.sequence_summary(1).unwrap().committed_blocks_total, 22);
    }

    #[test]
    fn abort_step_frees_reserved_blocks() {
        let mut mgr = KvManager::new(KvConfig::default());
        mgr.create_sequence(1).unwrap();
        mgr.prepare_step(1, 16).unwrap();
        let freed = mgr.abort_step(1).unwrap();
        assert_eq!(freed, 11);
        assert_eq!(mgr.state().kv_active_slots, 0);
        assert_eq!(mgr.sequence_summary(1).unwrap().committed_tokens, 0);
    }

    #[test]
    fn tentative_rollback_restores_committed_state() {
        let mut mgr = KvManager::new(KvConfig::default());
        mgr.create_sequence(1).unwrap();
        mgr.prepare_step(1, 17).unwrap();
        mgr.commit_step(1, 17).unwrap();
        let before = mgr.sequence_summary(1).unwrap();
        let reserve = mgr.reserve_tentative(1, 3).unwrap();
        assert_eq!(reserve.kv_cow_tail_blocks, 11);
        assert_eq!(reserve.ssm_tentative_slots, 30);
        assert!(mgr.state().kv_tentative_slots > 0);
        let rollback = mgr.rollback_tentative(1).unwrap();
        assert_eq!(rollback.kv_blocks_freed, 11);
        assert_eq!(rollback.ssm_slots_freed, 30);
        let after = mgr.sequence_summary(1).unwrap();
        assert_eq!(after.committed_tokens, before.committed_tokens);
        assert_eq!(after.committed_blocks_total, before.committed_blocks_total);
        assert_eq!(mgr.state().kv_tentative_slots, 0);
        assert_eq!(mgr.state().ssm_slots_tentative, 0);
        assert_eq!(mgr.state().ssm_slots_active, 30);
    }

    #[test]
    fn tentative_commit_partial_and_full_cross_block() {
        let mut mgr = KvManager::new(KvConfig::default());
        mgr.create_sequence(1).unwrap();
        mgr.prepare_step(1, 17).unwrap();
        mgr.commit_step(1, 17).unwrap();
        let r = mgr.reserve_tentative(1, 8).unwrap();
        assert_eq!(r.kv_cow_tail_blocks, 11);
        assert_eq!(r.kv_new_blocks, 0);
        let c = mgr.commit_tentative(1, 3).unwrap();
        assert_eq!(c.accepted_tokens, 3);
        assert_eq!(c.committed_tokens_after, 20);
        assert_eq!(c.kv_blocks_promoted, 11);
        assert_eq!(mgr.sequence_summary(1).unwrap().committed_blocks_total, 22);
        assert_eq!(mgr.state().ssm_slots_active, 30);
        assert_eq!(mgr.state().ssm_slots_tentative, 0);

        let r2 = mgr.reserve_tentative(1, 16).unwrap();
        assert_eq!(r2.kv_cow_tail_blocks, 11);
        assert_eq!(r2.kv_new_blocks, 11);
        let c2 = mgr.commit_tentative(1, 16).unwrap();
        assert_eq!(c2.committed_tokens_after, 36);
        assert_eq!(mgr.sequence_summary(1).unwrap().committed_blocks_total, 33);
        assert_eq!(mgr.state().kv_tentative_slots, 0);
    }
}