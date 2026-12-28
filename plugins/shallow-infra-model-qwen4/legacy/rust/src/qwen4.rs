//! Qwen4-35B-A3B (`qwen4exp`) architecture catalog for Shallow Infra.

use serde::{Deserialize, Serialize};

pub const MODEL_NAME: &str = "Qwen4-35B-A3B-UD-Q4_K_XL";
pub const MODEL_ARCH: &str = "qwen4exp";
pub const NUM_LAYERS: usize = 41;
pub const MAIN_LAYERS: usize = 40;
pub const GDN_LAYER_COUNT: usize = 30;
pub const FULL_ATTENTION_LAYER_COUNT: usize = 10;
pub const MTP_LAYER: usize = 40;
pub const FULL_ATTENTION_INTERVAL: usize = 4;

pub const HIDDEN_SIZE: usize = 2048;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const EXPERT_FFN: usize = 512;
pub const SHARED_EXPERT_FFN: usize = 512;

pub const ATTN_HEADS: usize = 16;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const ROPE_DIM: usize = 64;

pub const GDN_INNER_SIZE: usize = 4096;
pub const GDN_STATE_SIZE: usize = 128;
pub const GDN_GROUP_COUNT: usize = 16;
pub const GDN_TIME_STEP_RANK: usize = 32;
pub const GDN_CONV_KERNEL: usize = 4;
/// 32 value heads x 128 key dim x 128 value dim x fp32 = 2 MiB/layer.
pub const GDN_RECURRENT_BYTES_PER_LAYER: u64 = 2 * 1024 * 1024;

pub const HYPER_CONNECTION_COUNT: usize = 4;
pub const HYPER_CONNECTION_LOW_RANK: usize = 256;

pub const INDEXER_HEADS: usize = 4;
pub const INDEXER_KEY_LENGTH: usize = 128;
pub const INDEXER_TOP_K: usize = 2048;

pub const PLE_DIM: usize = 128;
pub const PLE_NGRAM_SIZE: usize = 3;
pub const PLE_HEADS_PER_NGRAM: usize = 8;
pub const PLE_HEADS: usize = 16;
pub const PLE_ROWS: u64 = 160_003_584;

pub const KV_BLOCK_TOKENS: usize = 16;
pub const KV_DTYPE_BYTES: usize = 2;

pub const DEFAULT_EXPERT_SLOTS_PER_LAYER: usize = 138;
pub const DYNAMIC_EXPERT_LAYERS: usize = 40;
pub const DEFAULT_TOTAL_EXPERT_SLOTS: usize = DYNAMIC_EXPERT_LAYERS * DEFAULT_EXPERT_SLOTS_PER_LAYER;
pub const DEFAULT_GPU_EXPERT_CACHE_MIB: u64 = 11_000;
pub const APPROX_EXPERT_SLOT_BYTES: u64 =
    (DEFAULT_GPU_EXPERT_CACHE_MIB * 1024 * 1024) / (DEFAULT_TOTAL_EXPERT_SLOTS as u64);

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    GdnLinear,
    QsaFullAttention,
    MtpFullAttention,
}

impl LayerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GdnLinear => "gdn_linear",
            Self::QsaFullAttention => "qsa_full_attention",
            Self::MtpFullAttention => "mtp_full_attention",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParamCategory {
    Embedding,
    OutputHead,
    Norm,
    GdnProj,
    GdnConv,
    GdnStateParams,
    GdnOut,
    QsaQkv,
    QsaIndexer,
    QsaOut,
    HyperConnection,
    MoeRouter,
    MoeSharedExpert,
    MoeRoutedExpert,
    PleTable,
    MtpHead,
    KvPool,
    SsmStatePool,
    ExpertGpuSlot,
    Workspace,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParamLocation {
    GpuResident,
    HostRamPinned,
    GpuExpertCache,
    HostMmapLazy,
    HbmKvPool,
    HbmStatePool,
    HbmWorkspace,
}

#[derive(Clone, Debug, Serialize)]
pub struct ParamRoleSpec {
    pub role: &'static str,
    pub category: ParamCategory,
    pub location: ParamLocation,
    pub quant_note: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct LayerSpec {
    pub index: usize,
    pub kind: LayerKind,
    pub has_kv_cache: bool,
    pub has_gdn_state: bool,
    pub dynamic_expert_cache: bool,
    pub ops: Vec<&'static str>,
    pub param_roles: Vec<ParamRoleSpec>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParamMemoryMode {
    HostRamPinned,
    NexusFullMapped,
}

impl Default for ParamMemoryMode {
    fn default() -> Self {
        Self::HostRamPinned
    }
}

impl ParamMemoryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HostRamPinned => "host_ram_pinned",
            Self::NexusFullMapped => "nexus_full_mapped",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub slots_per_layer: usize,
    pub max_sequences: usize,
    pub max_context_tokens: usize,
    pub host_experts_pinned: bool,
    pub gpu_expert_cache_mib: u64,
    #[serde(default)]
    pub param_memory_mode: ParamMemoryMode,
}

impl Default for Qwen4Config {
    fn default() -> Self {
        Self {
            slots_per_layer: DEFAULT_EXPERT_SLOTS_PER_LAYER,
            max_sequences: 1,
            max_context_tokens: 8192,
            host_experts_pinned: true,
            gpu_expert_cache_mib: DEFAULT_GPU_EXPERT_CACHE_MIB,
            param_memory_mode: ParamMemoryMode::HostRamPinned,
        }
    }
}

pub fn is_full_attention_layer(layer: usize) -> bool {
    layer == MTP_LAYER || (layer < MAIN_LAYERS && layer % FULL_ATTENTION_INTERVAL == 3)
}

pub fn layer_kind(layer: usize) -> Option<LayerKind> {
    if layer >= NUM_LAYERS {
        return None;
    }
    if layer == MTP_LAYER {
        Some(LayerKind::MtpFullAttention)
    } else if is_full_attention_layer(layer) {
        Some(LayerKind::QsaFullAttention)
    } else {
        Some(LayerKind::GdnLinear)
    }
}

pub fn full_attention_layers() -> Vec<usize> {
    (0..NUM_LAYERS).filter(|&l| is_full_attention_layer(l)).collect()
}

pub fn linear_attention_layers() -> Vec<usize> {
    (0..NUM_LAYERS).filter(|&l| !is_full_attention_layer(l)).collect()
}

pub fn all_layer_specs() -> Vec<LayerSpec> {
    (0..NUM_LAYERS)
        .map(|layer| layer_spec(layer).expect("layer in range"))
        .collect()
}

pub fn layer_spec(layer: usize) -> Option<LayerSpec> {
    let kind = layer_kind(layer)?;
    let is_mtp = layer == MTP_LAYER;
    let is_full = is_full_attention_layer(layer);
    let dynamic_expert_cache = !is_mtp;

    let mut ops = Vec::new();
    let mut roles = Vec::new();
    roles.push(ParamRoleSpec {
        role: "input_norm",
        category: ParamCategory::Norm,
        location: ParamLocation::GpuResident,
        quant_note: "F32/F16 small tensor",
    });

    match kind {
        LayerKind::GdnLinear => {
            ops.extend_from_slice(&[
                "rmsnorm",
                "gdn_in_proj",
                "gdn_conv1d_update",
                "gdn_delta_rule_scan",
                "gdn_gate_norm",
                "gdn_out_proj",
                "residual_add",
            ]);
            roles.extend([
                ParamRoleSpec {
                    role: "gdn_in_proj",
                    category: ParamCategory::GdnProj,
                    location: ParamLocation::GpuResident,
                    quant_note: "Q8_0/Q5_K/Q4_K per GGUF tensor",
                },
                ParamRoleSpec {
                    role: "gdn_conv1d",
                    category: ParamCategory::GdnConv,
                    location: ParamLocation::GpuResident,
                    quant_note: "F16/F32 depthwise conv kernel=4",
                },
                ParamRoleSpec {
                    role: "gdn_dt_a_beta",
                    category: ParamCategory::GdnStateParams,
                    location: ParamLocation::GpuResident,
                    quant_note: "small F16/F32 state-update params",
                },
                ParamRoleSpec {
                    role: "gdn_norm",
                    category: ParamCategory::Norm,
                    location: ParamLocation::GpuResident,
                    quant_note: "F16/F32",
                },
                ParamRoleSpec {
                    role: "gdn_out_proj",
                    category: ParamCategory::GdnOut,
                    location: ParamLocation::GpuResident,
                    quant_note: "Q8_0/Q5_K/Q4_K per GGUF tensor",
                },
            ]);
        }
        LayerKind::QsaFullAttention | LayerKind::MtpFullAttention => {
            ops.extend_from_slice(&[
                "rmsnorm",
                "qkv_proj",
                "qk_norm",
                "rope",
                "kv_cache_write",
                "indexer_key_cache_write",
                "indexer_score_scan",
                "indexer_topk_blocks",
                "paged_sparse_attention",
                "attn_out_proj",
                "residual_add",
            ]);
            if is_mtp {
                ops.push("mtp_verify_attention_mask");
                ops.push("mtp_head");
            }
            roles.extend([
                ParamRoleSpec {
                    role: "attn_qkv",
                    category: ParamCategory::QsaQkv,
                    location: ParamLocation::GpuResident,
                    quant_note: "Q8_0/Q5_K/Q4_K per GGUF tensor",
                },
                ParamRoleSpec {
                    role: "attn_qk_norm",
                    category: ParamCategory::Norm,
                    location: ParamLocation::GpuResident,
                    quant_note: "F16/F32",
                },
                ParamRoleSpec {
                    role: "attn_indexer",
                    category: ParamCategory::QsaIndexer,
                    location: ParamLocation::GpuResident,
                    quant_note: "BF16/F16/F32 small tensors",
                },
                ParamRoleSpec {
                    role: "attn_out",
                    category: ParamCategory::QsaOut,
                    location: ParamLocation::GpuResident,
                    quant_note: "Q8_0/Q5_K/Q4_K per GGUF tensor",
                },
                ParamRoleSpec {
                    role: "kv_block_pool",
                    category: ParamCategory::KvPool,
                    location: ParamLocation::HbmKvPool,
                    quant_note: "F16 KV, 16-token blocks, 2 KV heads x 256",
                },
            ]);
            if is_mtp {
                roles.push(ParamRoleSpec {
                    role: "mtp_head",
                    category: ParamCategory::MtpHead,
                    location: ParamLocation::GpuResident,
                    quant_note: "nextn / MTP small tensors",
                });
            }
        }
    }

    if kind == LayerKind::GdnLinear {
        roles.push(ParamRoleSpec {
            role: "gdn_recurrent_state",
            category: ParamCategory::SsmStatePool,
            location: ParamLocation::HbmStatePool,
            quant_note: "FP32 recurrent state, 2 MiB/layer/seq (conv state TBD)",
        });
    }

    roles.extend([
        ParamRoleSpec {
            role: "hyper_connection",
            category: ParamCategory::HyperConnection,
            location: ParamLocation::GpuResident,
            quant_note: "count=4 low_rank=256, F16/F32",
        },
        ParamRoleSpec {
            role: "moe_router",
            category: ParamCategory::MoeRouter,
            location: ParamLocation::GpuResident,
            quant_note: "Q8_0/Q5_K small router tensor",
        },
        ParamRoleSpec {
            role: "shared_expert",
            category: ParamCategory::MoeSharedExpert,
            location: ParamLocation::GpuResident,
            quant_note: "FFN=512, Q4_K/Q5_K/Q6_K mixed",
        },
    ]);

    if dynamic_expert_cache {
        roles.push(ParamRoleSpec {
            role: "routed_experts_l0_39",
            category: ParamCategory::MoeRoutedExpert,
            location: ParamLocation::GpuExpertCache,
            quant_note: "40 layers x 256 experts, host pinned + GPU slot map; Q4_K/Q5_K/Q6_K",
        });
        roles.push(ParamRoleSpec {
            role: "routed_experts_host_tier",
            category: ParamCategory::MoeRoutedExpert,
            location: ParamLocation::HostRamPinned,
            quant_note: "all L0-L39 routed experts resident in host RAM; NexusDB cold path only",
        });
    } else {
        roles.push(ParamRoleSpec {
            role: "routed_experts_l40",
            category: ParamCategory::MoeRoutedExpert,
            location: ParamLocation::GpuResident,
            quant_note: "L40 MTP experts resident in HBM (0.516 GiB)",
        });
    }

    ops.extend_from_slice(&[
        "hyper_connection",
        "moe_router_gemm",
        "moe_softmax_topk8",
        "moe_router_probs_export_async",
        "moe_shared_expert_swiglu",
        "moe_grouped_expert_gemv",
        "moe_combine",
    ]);

    if is_full {
        // Qwen4 full-attention layers are block-sparse: indexer top-k first,
        // then exact attention only over selected KV blocks.
    }

    Some(LayerSpec {
        index: layer,
        kind,
        has_kv_cache: is_full,
        has_gdn_state: !is_full,
        dynamic_expert_cache,
        ops,
        param_roles: roles,
    })
}

pub fn global_param_roles() -> Vec<ParamRoleSpec> {
    vec![
        ParamRoleSpec {
            role: "token_embd",
            category: ParamCategory::Embedding,
            location: ParamLocation::GpuResident,
            quant_note: "IQ4_NL 0.266 GiB",
        },
        ParamRoleSpec {
            role: "final_norm",
            category: ParamCategory::Norm,
            location: ParamLocation::GpuResident,
            quant_note: "F16/F32 small",
        },
        ParamRoleSpec {
            role: "lm_head",
            category: ParamCategory::OutputHead,
            location: ParamLocation::GpuResident,
            quant_note: "output projection, Q8_0/Q5_K",
        },
        ParamRoleSpec {
            role: "per_layer_token_embd",
            category: ParamCategory::PleTable,
            location: ParamLocation::HostMmapLazy,
            quant_note: "PLE [128,160003584] IQ4_NL; runtime .ple temp image via NexusDB ple crate",
        },
        ParamRoleSpec {
            role: "kv_block_pool",
            category: ParamCategory::KvPool,
            location: ParamLocation::HbmKvPool,
            quant_note: "11 full-attention layers including L40, 8K/F16 upper bound ~176 MiB",
        },
        ParamRoleSpec {
            role: "gdn_state_pool",
            category: ParamCategory::SsmStatePool,
            location: ParamLocation::HbmStatePool,
            quant_note: "30 GDN layers, recurrent FP32 = 60 MiB/seq, conv/workspace TBD",
        },
        ParamRoleSpec {
            role: "workspace",
            category: ParamCategory::Workspace,
            location: ParamLocation::HbmWorkspace,
            quant_note: "preallocated per-step scratch",
        },
    ]
}

#[derive(Clone, Debug, Serialize)]
pub struct ArchitectureSummary {
    pub model: &'static str,
    pub arch: &'static str,
    pub num_layers: usize,
    pub main_layers: usize,
    pub gdn_layers: usize,
    pub full_attention_layers: usize,
    pub mtp_layer: usize,
    pub full_attention_layer_ids: Vec<usize>,
    pub linear_attention_layer_ids: Vec<usize>,
    pub hidden: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_ffn: usize,
    pub shared_expert_ffn: usize,
    pub attn_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub gdn_inner_size: usize,
    pub gdn_state_size: usize,
    pub gdn_group_count: usize,
    pub gdn_time_step_rank: usize,
    pub gdn_conv_kernel: usize,
    pub hyper_connection_count: usize,
    pub hyper_connection_low_rank: usize,
    pub indexer_heads: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub ple_dim: usize,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_heads: usize,
    pub ple_rows: u64,
}

pub fn architecture_summary() -> ArchitectureSummary {
    ArchitectureSummary {
        model: MODEL_NAME,
        arch: MODEL_ARCH,
        num_layers: NUM_LAYERS,
        main_layers: MAIN_LAYERS,
        gdn_layers: GDN_LAYER_COUNT,
        full_attention_layers: FULL_ATTENTION_LAYER_COUNT,
        mtp_layer: MTP_LAYER,
        full_attention_layer_ids: full_attention_layers(),
        linear_attention_layer_ids: linear_attention_layers(),
        hidden: HIDDEN_SIZE,
        num_experts: NUM_EXPERTS,
        top_k: TOP_K,
        expert_ffn: EXPERT_FFN,
        shared_expert_ffn: SHARED_EXPERT_FFN,
        attn_heads: ATTN_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rope_dim: ROPE_DIM,
        gdn_inner_size: GDN_INNER_SIZE,
        gdn_state_size: GDN_STATE_SIZE,
        gdn_group_count: GDN_GROUP_COUNT,
        gdn_time_step_rank: GDN_TIME_STEP_RANK,
        gdn_conv_kernel: GDN_CONV_KERNEL,
        hyper_connection_count: HYPER_CONNECTION_COUNT,
        hyper_connection_low_rank: HYPER_CONNECTION_LOW_RANK,
        indexer_heads: INDEXER_HEADS,
        indexer_key_length: INDEXER_KEY_LENGTH,
        indexer_top_k: INDEXER_TOP_K,
        ple_dim: PLE_DIM,
        ple_ngram_size: PLE_NGRAM_SIZE,
        ple_heads_per_ngram: PLE_HEADS_PER_NGRAM,
        ple_heads: PLE_HEADS,
        ple_rows: PLE_ROWS,
    }
}

pub fn hip_kernel_checklist() -> Vec<&'static str> {
    vec![
        "runtime_info_and_device_props",
        "hbm_alloc_free",
        "stream_create",
        "h2d_async",
        "d2h_async",
        "event_record_wait",
        "rmsnorm",
        "quant_matvec_q4k_q5k_q6k_q8_0_iq4nl",
        "gdn_in_proj",
        "gdn_conv1d_update",
        "gdn_delta_rule_scan",
        "gdn_gate_norm",
        "gdn_out_proj",
        "qkv_proj",
        "qk_norm_rope",
        "kv_cache_write",
        "indexer_key_cache_write",
        "indexer_score_scan",
        "indexer_topk_blocks",
        "paged_sparse_attention",
        "attn_out_proj",
        "hyper_connection",
        "moe_router_gemm",
        "moe_softmax_topk8",
        "moe_router_probs_export_async",
        "moe_shared_expert_swiglu",
        "moe_grouped_expert_gemv",
        "moe_combine",
        "ple_host_lookup_h2d",
        "mtp_verify_attention_mask",
        "mtp_head",
        "sample_topk",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_layer_split_is_30_plus_10_plus_mtp() {
        let linear = linear_attention_layers();
        let full = full_attention_layers();
        assert_eq!(linear.len(), 30);
        assert_eq!(full, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40]);
        assert_eq!(layer_kind(3), Some(LayerKind::QsaFullAttention));
        assert_eq!(layer_kind(4), Some(LayerKind::GdnLinear));
        assert_eq!(layer_kind(40), Some(LayerKind::MtpFullAttention));
        assert_eq!(layer_kind(41), None);
    }

    #[test]
    fn all_layers_have_moe_and_expected_ops() {
        let specs = all_layer_specs();
        assert_eq!(specs.len(), 41);
        for spec in &specs {
            assert!(spec.ops.contains(&"moe_router_gemm"));
            assert!(spec.ops.contains(&"moe_grouped_expert_gemv"));
            assert!(spec.param_roles.iter().any(|r| r.category == ParamCategory::MoeRouter));
        }
        assert!(specs[0].ops.contains(&"gdn_delta_rule_scan"));
        assert!(specs[3].ops.contains(&"indexer_topk_blocks"));
        assert!(specs[3].ops.contains(&"paged_sparse_attention"));
        assert!(specs[40].ops.contains(&"mtp_head"));
    }
}