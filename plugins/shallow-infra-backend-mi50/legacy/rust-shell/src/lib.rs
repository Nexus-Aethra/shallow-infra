//! Shallow Infra gfx906-specific HIP backend Clevis plugin.
//!
//! The Clevis plugin shell is deliberately thin: device probing and kernel
//! execution live in `libshallow_infra_hip_gfx906.so`, compiled on the target
//! machine with `hipcc --offload-arch=gfx906`.  This keeps HIP/ROCm out of the
//! Rust plugin link path and allows the kernel library to be recompiled or
//! tuned independently while Clevis keeps the same plugin ABI.

#[rustfmt::skip]
#[path = "generated/rpc/mod.rs"]
mod rpc;

use clevis_plugin_sdk::{export_plugin, HostContext, Plugin};
use clevis_rpc::{RpcError, RpcRequest};
use libloading::Library;
use std::ffi::{c_char, c_int, CStr};
use std::path::Path;

const ENV_HIP_LIB: &str = "SHALLOW_INFRA_HIP_GFX906_LIB";
const DEFAULT_HIP_LIB: &str = "libshallow_infra_hip_gfx906.so";
const OUTPUT_CAPACITY: usize = 65536;

type InfoJsonFn = unsafe extern "C" fn(*mut c_char, usize) -> c_int;
type SmokeJsonFn = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> c_int;
type MicrobenchJsonFn = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> c_int;
type ExecutorSelftestJsonFn = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> c_int;

struct HipApi {
    _library: Library,
    info_json: InfoJsonFn,
    smoke_json: SmokeJsonFn,
    microbench_json: MicrobenchJsonFn,
    executor_selftest_json: ExecutorSelftestJsonFn,
}

impl HipApi {
    fn load(override_path: Option<&str>) -> Result<Self, String> {
        let path = override_path
            .filter(|value| !value.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| std::env::var(ENV_HIP_LIB).ok().filter(|v| !v.trim().is_empty()))
            .unwrap_or_else(|| DEFAULT_HIP_LIB.to_owned());

        let library = unsafe { Library::new(&path) }
            .map_err(|error| format!("failed to load HIP gfx906 library '{path}': {error}"))?;

        let info_json = unsafe {
            *library
                .get::<InfoJsonFn>(b"si_hip_gfx906_info_json\0")
                .map_err(|error| format!("missing si_hip_gfx906_info_json in '{path}': {error}"))?
        };
        let smoke_json = unsafe {
            *library
                .get::<SmokeJsonFn>(b"si_hip_gfx906_smoke_json\0")
                .map_err(|error| format!("missing si_hip_gfx906_smoke_json in '{path}': {error}"))?
        };
        let microbench_json = unsafe {
            *library
                .get::<MicrobenchJsonFn>(b"si_hip_gfx906_microbench_json\0")
                .map_err(|error| format!("missing si_hip_gfx906_microbench_json in '{path}': {error}"))?
        };
        let executor_selftest_json = unsafe {
            *library
                .get::<ExecutorSelftestJsonFn>(b"si_hip_gfx906_executor_selftest_json\0")
                .map_err(|error| format!("missing si_hip_gfx906_executor_selftest_json in '{path}': {error}"))?
        };

        Ok(Self {
            _library: library,
            info_json,
            smoke_json,
            microbench_json,
            executor_selftest_json,
        })
    }
}

struct BackendHipGfx906 {
    host: HostContext,
    config_lib_path: Option<String>,
    hip: Option<HipApi>,
}

impl BackendHipGfx906 {
    fn ensure_hip(&mut self) -> Result<&HipApi, RpcError> {
        if self.hip.is_none() {
            let api = HipApi::load(self.config_lib_path.as_deref()).map_err(|message| {
                RpcError::new("HIP_LIB_UNAVAILABLE", message)
            })?;
            self.hip = Some(api);
        }
        Ok(self.hip.as_ref().expect("HIP API was just initialized"))
    }

    fn call_native(
        &mut self,
        method: &str,
        payload: &[u8],
    ) -> Result<Vec<u8>, RpcError> {
        let api = self.ensure_hip()?;
        let mut output = vec![0 as c_char; OUTPUT_CAPACITY];

        let rc = unsafe {
            match method {
                "info" => (api.info_json)(output.as_mut_ptr(), output.len()),
                "smoke" => {
                    let payload = std::ffi::CString::new(payload)
                        .map_err(|_| RpcError::new("BAD_REQUEST", "smoke payload contains NUL"))?;
                    (api.smoke_json)(payload.as_ptr(), output.as_mut_ptr(), output.len())
                }
                "microbench" => {
                    let payload = std::ffi::CString::new(payload)
                        .map_err(|_| RpcError::new("BAD_REQUEST", "microbench payload contains NUL"))?;
                    (api.microbench_json)(payload.as_ptr(), output.as_mut_ptr(), output.len())
                }
                "executor_selftest" => {
                    let payload = std::ffi::CString::new(payload)
                        .map_err(|_| RpcError::new("BAD_REQUEST", "executor_selftest payload contains NUL"))?;
                    (api.executor_selftest_json)(payload.as_ptr(), output.as_mut_ptr(), output.len())
                }
                _ => return Err(RpcError::new("NOT_FOUND", "unknown backend method")),
            }
        };

        if rc < 0 {
            return Err(RpcError::new(
                "HIP_PROBE_FAILED",
                format!("native HIP gfx906 helper returned {rc}"),
            ));
        }

        let text = unsafe { CStr::from_ptr(output.as_ptr()) };
        match text.to_str() {
            Ok(value) if !value.is_empty() => Ok(value.as_bytes().to_vec()),
            _ => Err(RpcError::new(
                "HIP_PROBE_FAILED",
                "native HIP gfx906 helper returned non-UTF8 or empty output",
            )),
        }
    }
}

impl Plugin for BackendHipGfx906 {
    const INTERFACE_HASH: u64 = rpc::INTERFACE_HASH;
    const STATE_SCHEMA: u32 = rpc::STATE_SCHEMA;
    const CAPABILITIES: u64 = clevis_plugin_sdk::clevis_abi::CAP_SYNC;

    fn new(host: HostContext, config: &[u8]) -> Result<Self, RpcError> {
        // Optional config: a UTF-8 path to libshallow_infra_hip_gfx906.so,
        // or "path=/absolute/path".  Empty config falls back to env/default.
        let text = String::from_utf8_lossy(config).trim().to_owned();
        let config_lib_path = if text.is_empty() {
            None
        } else if let Some(path) = text.strip_prefix("path=") {
            Some(path.trim().to_owned())
        } else if Path::new(&text).is_absolute() {
            Some(text)
        } else {
            None
        };

        Ok(Self {
            host,
            config_lib_path,
            hip: None,
        })
    }

    fn invoke(&mut self, request: RpcRequest) -> Result<Vec<u8>, RpcError> {
        if request.service != "/shallow-infra/backend-hip-gfx906" {
            return Err(RpcError::new("NOT_FOUND", "unknown service path"));
        }
        match request.method.as_str() {
            "info" => self.call_native("info", &request.payload),
            "smoke" => self.call_native("smoke", &request.payload),
            "microbench" => self.call_native("microbench", &request.payload),
            "executor_selftest" => self.call_native("executor_selftest", &request.payload),
            other => Err(RpcError::new(
                "NOT_FOUND",
                format!("unknown backend-hip-gfx906 method: {other}"),
            )),
        }
    }

    fn health(&mut self) -> Result<(), RpcError> {
        // Do not touch the GPU during host load/health checks: plugin loading
        // must succeed even on machines where ROCm is not in LD_LIBRARY_PATH.
        let _ = &self.host;
        Ok(())
    }
}

export_plugin!(
    BackendHipGfx906,
    "shallow-infra-backend-hip-gfx906",
    "0.1.0"
);