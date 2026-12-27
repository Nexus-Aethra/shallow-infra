//! Nexus full-mapped host parameter tier.
//!
//! The first-stage expert tier can either sit in the process heap/RAM or be a
//! single read-only full-file mapping.  The full-mapped mode exposes all host
//! expert extents through one read-only mapping; the native executor uploads
//! expert slots directly from those mapped addresses (no per-expert heap copy).

use serde::Serialize;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

#[derive(Clone, Debug, Serialize)]
pub struct NexusMapReport {
    pub mode: &'static str,
    pub path: String,
    pub mapped_bytes: u64,
    pub page_aligned: bool,
    pub read_only: bool,
    pub host_experts_covered: usize,
}

pub struct NexusFullMapping {
    file: File,
    ptr: *mut c_void,
    len: usize,
    path: PathBuf,
}

// The mapping is immutable after attach; moving ownership across threads is
// safe, and the mapping is unmapped exactly once in Drop.
unsafe impl Send for NexusFullMapping {}

impl NexusFullMapping {
    pub fn attach(path: &str) -> Result<Self, String> {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return Err("NEXUS_MAP_BAD_PATH: path must not be empty".into());
        }
        let path_buf = PathBuf::from(trimmed);
        let file = File::open(&path_buf)
            .map_err(|e| format!("NEXUS_MAP_OPEN_FAILED: {}: {e}", path_buf.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("NEXUS_MAP_STAT_FAILED: {}: {e}", path_buf.display()))?;
        if !meta.is_file() {
            return Err(format!(
                "NEXUS_MAP_NOT_REGULAR_FILE: {}",
                path_buf.display()
            ));
        }
        let len = usize::try_from(meta.len())
            .map_err(|_| "NEXUS_MAP_TOO_LARGE: file size exceeds usize".to_string())?;
        if len == 0 {
            return Err(format!("NEXUS_MAP_EMPTY_FILE: {}", path_buf.display()));
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == usize::MAX as *mut c_void || ptr.is_null() {
            return Err(format!(
                "NEXUS_MAP_MMAP_FAILED: {}: {}",
                path_buf.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self {
            file,
            ptr,
            len,
            path: PathBuf::from(Path::new(trimmed)),
        })
    }

    pub fn path(&self) -> String {
        self.path.display().to_string()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    #[allow(dead_code)]
    pub fn base_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    pub fn page_aligned(&self) -> bool {
        (self.ptr as usize) % 4096 == 0
    }

    pub fn report(&self, host_experts: usize) -> NexusMapReport {
        NexusMapReport {
            mode: "nexus_read_only_full_mmap",
            path: self.path(),
            mapped_bytes: self.len as u64,
            page_aligned: self.page_aligned(),
            read_only: true,
            host_experts_covered: host_experts,
        }
    }
}

impl Drop for NexusFullMapping {
    fn drop(&mut self) {
        unsafe {
            let _ = munmap(self.ptr, self.len);
        }
        let _ = &self.file;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn attach_full_maps_a_read_only_file_and_cleans_up() {
        let mut path = std::env::temp_dir();
        path.push(format!("si_nexus_map_test_{}.bin", std::process::id()));
        {
            let mut file = File::create(&path).unwrap();
            file.write_all(&[0x5au8; 8192]).unwrap();
        }
        let mapping = NexusFullMapping::attach(path.to_str().unwrap()).unwrap();
        assert_eq!(mapping.len(), 8192);
        assert!(mapping.page_aligned());
        let report = mapping.report(10240);
        assert_eq!(report.mode, "nexus_read_only_full_mmap");
        assert_eq!(report.mapped_bytes, 8192);
        assert_eq!(report.host_experts_covered, 10240);
        drop(mapping);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn attach_rejects_empty_and_missing() {
        assert!(NexusFullMapping::attach("").is_err());
        assert!(NexusFullMapping::attach("/definitely/missing/si_nexus.bin").is_err());
    }
}
