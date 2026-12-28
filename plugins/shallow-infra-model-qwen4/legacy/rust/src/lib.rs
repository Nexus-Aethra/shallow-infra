//! Shallow Infra Qwen4 core skeleton Clevis plugin.
//!
//! This plugin is the integration shell for three components that will later
//! live in the embedded core:
//! - typed parameter manager + GPU expert slot/pin/prefetch state machine
//! - KV paged pool + 30-layer GDN recurrent state manager (with MTP tentative)
//! - per-step HIP command/stream/event scheduler (plan validated in dry-run mode)
//!
//! It never initializes the GPU during plugin load/health; only `hip_info`
//! dynamically loads the native gfx906 helper to probe device metadata.

#[rustfmt::skip]
#[path = "generated/rpc/mod.rs"]
mod rpc;

mod hip_bridge;
mod kv;
mod nexus_map;
mod param;
mod qwen4;
mod scheduler;

use clevis_plugin_sdk::{export_plugin, HostContext, Plugin};
use clevis_rpc::{RpcError, RpcRequest};
use qwen4::Qwen4Config;
use scheduler::{
    KvTentativeRequest, NexusMapRequest, Qwen4Scheduler, StepRequest, UploadCompleteRequest,
};
use serde::de::DeserializeOwned;
use serde::Deserialize;

const SERVICE_PATH: &str = "/shallow-infra/qwen4-core";

#[derive(Debug, Deserialize, Default)]
struct HipInfoRequest {
    #[serde(default)]
    lib_path: Option<String>,
}

struct Qwen4CorePlugin {
    _host: HostContext,
    scheduler: Qwen4Scheduler,
}

impl Qwen4CorePlugin {
    fn ok_json<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, RpcError> {
        serde_json::to_vec(value)
            .map_err(|e| RpcError::new("SERIALIZE_FAILED", format!("serialize response: {e}")))
    }

    fn parse_request<T: DeserializeOwned + Default>(payload: &[u8], name: &str) -> Result<T, RpcError> {
        let text = std::str::from_utf8(payload)
            .map_err(|_| RpcError::new("BAD_REQUEST", format!("{name} payload is not UTF-8")))?;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(T::default());
        }
        serde_json::from_str(trimmed)
            .map_err(|e| RpcError::new("BAD_REQUEST", format!("invalid {name} JSON: {e}")))
    }

    fn call(&mut self, method: &str, payload: &[u8]) -> Result<Vec<u8>, RpcError> {
        match method {
            "info" => {
                let info = self.scheduler.info();
                Self::ok_json(&info)
            }
            "state" => {
                let state = self.scheduler.state();
                Self::ok_json(&state)
            }
            "reset" => {
                let config: Qwen4Config = Self::parse_request(payload, "reset")?;
                if config.slots_per_layer == 0
                    || config.max_sequences == 0
                    || config.max_context_tokens == 0
                {
                    return Err(RpcError::new(
                        "BAD_REQUEST",
                        "slots_per_layer, max_sequences, max_context_tokens must be >= 1",
                    ));
                }
                self.scheduler.reset(config);
                Self::ok_json(&serde_json::json!({
                    "ok": true,
                    "state": self.scheduler.state(),
                }))
            }
            "begin_step" => {
                let req: StepRequest = Self::parse_request(payload, "begin_step")?;
                let response = self
                    .scheduler
                    .begin_step(req)
                    .map_err(|e| RpcError::new("STEP_FAILED", e))?;
                Self::ok_json(&response)
            }
            "end_step" => {
                let response = self
                    .scheduler
                    .end_step()
                    .map_err(|e| RpcError::new("END_STEP_FAILED", e))?;
                Self::ok_json(&response)
            }
            "step" => {
                let req: StepRequest = Self::parse_request(payload, "step")?;
                let response = self
                    .scheduler
                    .step(req)
                    .map_err(|e| RpcError::new("STEP_FAILED", e))?;
                Self::ok_json(&response)
            }
            "kv_tentative" => {
                let req: KvTentativeRequest = Self::parse_request(payload, "kv_tentative")?;
                let response = self
                    .scheduler
                    .kv_tentative(req)
                    .map_err(|e| RpcError::new("KV_TENTATIVE_FAILED", e))?;
                Self::ok_json(&response)
            }
            "hip_info" => {
                let req: HipInfoRequest = Self::parse_request(payload, "hip_info")?;
                let response = self
                    .scheduler
                    .hip_info(req.lib_path.as_deref())
                    .map_err(|e| RpcError::new("HIP_PROBE_FAILED", e))?;
                Self::ok_json(&response)
            }
            "nexus_map_attach" => {
                let req: NexusMapRequest = Self::parse_request(payload, "nexus_map_attach")?;
                let response = self
                    .scheduler
                    .nexus_map_attach(&req.path)
                    .map_err(|e| RpcError::new("NEXUS_MAP_FAILED", e))?;
                Self::ok_json(&response)
            }
            "nexus_map_detach" => {
                let response = self
                    .scheduler
                    .nexus_map_detach()
                    .map_err(|e| RpcError::new("NEXUS_MAP_FAILED", e))?;
                Self::ok_json(&response)
            }
            "upload_complete" => {
                let req: UploadCompleteRequest = Self::parse_request(payload, "upload_complete")?;
                let response = self
                    .scheduler
                    .complete_uploads(req)
                    .map_err(|e| RpcError::new("UPLOAD_COMPLETE_FAILED", e))?;
                Self::ok_json(&response)
            }
            other => Err(RpcError::new(
                "NOT_FOUND",
                format!("unknown qwen4-core method: {other}"),
            )),
        }
    }
}

impl Plugin for Qwen4CorePlugin {
    const INTERFACE_HASH: u64 = rpc::INTERFACE_HASH;
    const STATE_SCHEMA: u32 = rpc::STATE_SCHEMA;
    const CAPABILITIES: u64 = clevis_plugin_sdk::clevis_abi::CAP_SYNC;

    fn new(host: HostContext, _config: &[u8]) -> Result<Self, RpcError> {
        Ok(Self {
            _host: host,
            scheduler: Qwen4Scheduler::new(Qwen4Config::default()),
        })
    }

    fn invoke(&mut self, request: RpcRequest) -> Result<Vec<u8>, RpcError> {
        if request.service != SERVICE_PATH {
            return Err(RpcError::new("NOT_FOUND", "unknown service path"));
        }
        self.call(&request.method, &request.payload)
    }

    fn health(&mut self) -> Result<(), RpcError> {
        Ok(())
    }
}

export_plugin!(Qwen4CorePlugin, "shallow-infra-qwen4-core", "0.1.0");