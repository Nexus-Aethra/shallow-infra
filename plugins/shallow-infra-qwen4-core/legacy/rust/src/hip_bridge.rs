//! Scheduler <-> HIP bridge seam.
//!
//! Scheduler emits an explicit stream/event/kernel command plan.  This plugin
//! validates it in `dry_run_plan_only` mode while the native gfx906 helper is
//! probed through `libshallow_infra_hip_gfx906.so` for device metadata.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::ffi::c_char;

pub const COMPUTE_STREAM: u32 = 0;
pub const COPY_STREAM: u32 = 1;
pub const HIP_LIB_ENV: &str = "SHALLOW_INFRA_HIP_GFX906_LIB";
pub const DEFAULT_HIP_LIB: &str = "libshallow_infra_hip_gfx906.so";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HipCommand {
    H2dCopy {
        id: u64,
        stream: u32,
        src: String,
        dst: String,
        bytes: u64,
        event_id: u64,
        wait_before_compute: bool,
        overlap_with_compute: bool,
    },
    KernelGroup {
        id: u64,
        stream: u32,
        layer: usize,
        kernels: Vec<String>,
        depends_on_events: Vec<u64>,
    },
    EventWait {
        id: u64,
        stream: u32,
        event_id: u64,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct HipSubmitReceipt {
    pub bridge: String,
    pub execution_mode: String,
    pub accepted_commands: usize,
    pub kernel_groups: usize,
    pub h2d_copies: usize,
    pub event_waits: usize,
    pub demand_copy_bytes: u64,
    pub prefetch_copy_bytes: u64,
    pub compute_stream: u32,
    pub copy_stream: u32,
    pub note: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct HipBridgeStatus {
    pub mode: String,
    pub compute_stream: u32,
    pub copy_stream: u32,
    pub native_library_env: String,
    pub native_library_default: String,
    pub note: String,
}

pub struct DryRunHipBridge {
    command_counter: u64,
    submitted_steps: u64,
}

impl Default for DryRunHipBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl DryRunHipBridge {
    pub fn new() -> Self {
        Self {
            command_counter: 0,
            submitted_steps: 0,
        }
    }

    pub fn status(&self) -> HipBridgeStatus {
        HipBridgeStatus {
            mode: "dry_run_plan_only".into(),
            compute_stream: COMPUTE_STREAM,
            copy_stream: COPY_STREAM,
            native_library_env: HIP_LIB_ENV.into(),
            native_library_default: DEFAULT_HIP_LIB.into(),
            note: "scheduler emits HIP stream/event/kernel plan; native kernel executor C ABI is the next wiring step".into(),
        }
    }

    pub fn next_command_id(&mut self) -> u64 {
        self.command_counter += 1;
        self.command_counter
    }

    pub fn submit(&mut self, commands: &[HipCommand]) -> Result<HipSubmitReceipt, String> {
        if commands.is_empty() {
            return Err("EMPTY_HIP_PLAN".into());
        }
        let mut kernel_groups = 0usize;
        let mut h2d_copies = 0usize;
        let mut event_waits = 0usize;
        let mut demand_bytes = 0u64;
        let mut prefetch_bytes = 0u64;
        let mut seen_ids = std::collections::BTreeSet::new();
        for command in commands {
            let (id, is_kernel, is_copy, is_wait) = match command {
                HipCommand::H2dCopy {
                    id,
                    stream,
                    bytes,
                    wait_before_compute,
                    overlap_with_compute,
                    ..
                } => {
                    if *stream != COPY_STREAM && *stream != COMPUTE_STREAM {
                        return Err(format!("INVALID_STREAM: copy command {id} stream {stream}"));
                    }
                    if *wait_before_compute && *overlap_with_compute {
                        return Err(format!(
                            "INVALID_COPY_FLAGS: command {id} cannot both wait and overlap"
                        ));
                    }
                    if *wait_before_compute {
                        demand_bytes += *bytes;
                    } else if *overlap_with_compute {
                        prefetch_bytes += *bytes;
                    }
                    (*id, false, true, false)
                }
                HipCommand::KernelGroup { id, stream, .. } => {
                    if *stream != COMPUTE_STREAM {
                        return Err(format!(
                            "INVALID_STREAM: kernel group {id} must use compute stream"
                        ));
                    }
                    (*id, true, false, false)
                }
                HipCommand::EventWait { id, .. } => (*id, false, false, true),
            };
            if !seen_ids.insert(id) {
                return Err(format!("DUPLICATE_COMMAND_ID: {id}"));
            }
            if is_kernel {
                kernel_groups += 1;
            }
            if is_copy {
                h2d_copies += 1;
            }
            if is_wait {
                event_waits += 1;
            }
        }
        if kernel_groups == 0 {
            return Err("HIP_PLAN_HAS_NO_KERNELS".into());
        }
        self.submitted_steps += 1;
        Ok(HipSubmitReceipt {
            bridge: "dry_run_plan_only".into(),
            execution_mode: "plan_validated_not_submitted_to_gpu".into(),
            accepted_commands: commands.len(),
            kernel_groups,
            h2d_copies,
            event_waits,
            demand_copy_bytes: demand_bytes,
            prefetch_copy_bytes: prefetch_bytes,
            compute_stream: COMPUTE_STREAM,
            copy_stream: COPY_STREAM,
            note: format!(
                "validated {} HIP plan(s); native gfx906 kernel executor not wired yet",
                self.submitted_steps
            ),
        })
    }
}

pub fn probe_hip_info(override_path: Option<&str>) -> Result<Value, String> {
    let path = override_path
        .map(|s| s.to_string())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var(HIP_LIB_ENV).ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| DEFAULT_HIP_LIB.to_string());
    type InfoFn = unsafe extern "C" fn(*mut c_char, usize) -> i32;

    unsafe {
        let lib = libloading::Library::new(&path)
            .map_err(|e| format!("HIP_LIB_LOAD_FAILED: {path}: {e}"))?;
        let func: libloading::Symbol<InfoFn> = lib
            .get(b"si_hip_gfx906_info_json\0")
            .map_err(|e| format!("HIP_SYMBOL_MISSING: si_hip_gfx906_info_json: {e}"))?;
        let mut buf = vec![0u8; 16384];
        let rc = func(buf.as_mut_ptr() as *mut c_char, buf.len());
        if rc < 0 {
            return Err(format!("HIP_INFO_CALL_FAILED: rc={rc}"));
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let text = String::from_utf8_lossy(&buf[..end]);
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| format!("HIP_INFO_INVALID_JSON: {e}: {text}"))?;
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_validation_counts_demand_and_prefetch_bytes() {
        let mut bridge = DryRunHipBridge::new();
        let commands = vec![
            HipCommand::H2dCopy {
                id: 1,
                stream: COPY_STREAM,
                src: "host".into(),
                dst: "hbm".into(),
                bytes: 100,
                event_id: 1,
                wait_before_compute: true,
                overlap_with_compute: false,
            },
            HipCommand::H2dCopy {
                id: 2,
                stream: COPY_STREAM,
                src: "host".into(),
                dst: "slot".into(),
                bytes: 200,
                event_id: 2,
                wait_before_compute: false,
                overlap_with_compute: true,
            },
            HipCommand::KernelGroup {
                id: 3,
                stream: COMPUTE_STREAM,
                layer: 0,
                kernels: vec!["rmsnorm".into()],
                depends_on_events: vec![1],
            },
        ];
        let receipt = bridge.submit(&commands).unwrap();
        assert_eq!(receipt.kernel_groups, 1);
        assert_eq!(receipt.h2d_copies, 2);
        assert_eq!(receipt.demand_copy_bytes, 100);
        assert_eq!(receipt.prefetch_copy_bytes, 200);
    }

    #[test]
    fn duplicate_command_id_is_rejected() {
        let mut bridge = DryRunHipBridge::new();
        let commands = vec![
            HipCommand::KernelGroup {
                id: 1,
                stream: COMPUTE_STREAM,
                layer: 0,
                kernels: vec!["rmsnorm".into()],
                depends_on_events: vec![],
            },
            HipCommand::EventWait {
                id: 1,
                stream: COMPUTE_STREAM,
                event_id: 9,
            },
        ];
        assert!(bridge.submit(&commands).unwrap_err().contains("DUPLICATE"));
    }
}