//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch19_ext`):
//! closes missing Win64 exports discovered during CLI Batch 19
//! (`advapi32.dll!RegSetKeyValueW`, unlocking `proto.exe`).
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::{default_os_ext, read_wstr_bounded};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::slice;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_INVALID_PARAMETER: u32 = 87;
const MAX_REG_PATH_UNITS: usize = 512;
const MAX_REG_VALUE_BYTES: usize = 16 * 1024 * 1024;

macro_rules! cli19_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch19_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch19_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

/// Sandboxed pure-Rust state for `cli_batch19_ext`.
#[derive(Debug)]
pub struct CliBatch19State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for CliBatch19State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch19State {
    /// Creates an isolated state instance for `cli_batch19_ext`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
        }
    }

    pub(super) fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    pub(super) fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    pub(super) fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets per-session state between guest executions.
    pub fn reset(&self) {
        self.last_error_fallback.store(0, Ordering::Release);
    }

    /// Returns the most recent Win32 status code recorded by `cli_batch19_ext`.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(err);
        }
    }

    fn recorder_clone(&self) -> Option<Arc<FlightRecorder>> {
        self.attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(Arc::clone)
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self.recorder_clone() {
            rec.record_hle_call(dll, sym, disp);
        }
    }
}

cli19_abi_fn!(pub hle_reg_set_key_value_w(
    h_key: usize,
    lp_sub_key: *const u16,
    lp_value_name: *const u16,
    dw_type: u32,
    lp_data: *const c_void,
    cb_data: u32,
) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch19_ext;
    st.record_call(ADVAPI32_DLL, "RegSetKeyValueW", HleCallDisposition::Handled);

    let data_len = cb_data as usize;
    if data_len > MAX_REG_VALUE_BYTES || (data_len > 0 && !is_valid_guest_ptr(lp_data)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ERROR_INVALID_PARAMETER as i32;
    }

    let subkey = if is_valid_guest_ptr(lp_sub_key) {
        match unsafe { read_wstr_bounded(lp_sub_key, MAX_REG_PATH_UNITS) } {
            Some(s) if !s.is_empty() => Some(s),
            Some(_) => None,
            None => {
                st.set_last_error(ERROR_INVALID_PARAMETER);
                return ERROR_INVALID_PARAMETER as i32;
            }
        }
    } else {
        None
    };

    let value_name = if is_valid_guest_ptr(lp_value_name) {
        match unsafe { read_wstr_bounded(lp_value_name, MAX_REG_PATH_UNITS) } {
            Some(s) => Some(s),
            None => {
                st.set_last_error(ERROR_INVALID_PARAMETER);
                return ERROR_INVALID_PARAMETER as i32;
            }
        }
    } else {
        None
    };

    let rec = st.recorder_clone();
    let rec_ref = rec.as_deref();

    let (target_hkey, opened_temp) = match subkey.as_deref() {
        Some(path) => match os.advapi32.reg_create_key(h_key, path, true, rec_ref) {
            Ok((handle, _disp)) => (handle, true),
            Err(err) => {
                st.set_last_error(err);
                return err as i32;
            }
        },
        None => (h_key, false),
    };

    let data = if data_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(lp_data.cast::<u8>(), data_len) }
    };

    let status = os.advapi32.reg_set_value(
        target_hkey,
        value_name.as_deref(),
        dw_type,
        data,
        true,
        rec_ref,
    );
    if opened_temp {
        let _ = os.advapi32.reg_close_key(target_hkey, rec_ref);
    }

    st.set_last_error(status);
    status as i32
});

/// Classifies `cli_batch19_ext` exports for static PE64 import auditing.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "RegSetKeyValueW") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer for `cli_batch19_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "RegSetKeyValueW") => hle_reg_set_key_value_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{lock_global_os_ext_for_test, ERROR_SUCCESS};
    use std::ptr;

    const HKEY_CURRENT_USER: usize = 0x8000_0001;
    const REG_SZ: u32 = 1;

    #[test]
    fn cli_batch19_exports_classify_and_resolve() {
        assert_eq!(
            classify_export("advapi32.dll", "RegSetKeyValueW"),
            Some(ImportResolution::HleImplemented)
        );
        assert!(lookup_export("advapi32.dll", "RegSetKeyValueW").is_some());
        assert!(lookup_export("advapi32.dll", "__nonexistent_cli19__").is_none());
    }

    #[test]
    fn cli_batch19_reg_set_key_value_w_roundtrip_and_validation() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch19_ext.reset();

        let subkey_w: Vec<u16> = "Software\\AnotherLayerTestCli19\0".encode_utf16().collect();
        let valname_w: Vec<u16> = "ProtoBinDir\0".encode_utf16().collect();
        let data_w: Vec<u16> = "C:\\proto\\bin\0".encode_utf16().collect();
        let data_bytes = data_w.len() * 2;

        // Invalid non-zero cb_data with null pointer fails cleanly.
        let rc_bad = unsafe {
            hle_reg_set_key_value_w(
                HKEY_CURRENT_USER,
                subkey_w.as_ptr(),
                valname_w.as_ptr(),
                REG_SZ,
                ptr::null(),
                data_bytes as u32,
            )
        };
        assert_eq!(rc_bad, ERROR_INVALID_PARAMETER as i32);
        assert_eq!(os.cli_batch19_ext.last_error(), ERROR_INVALID_PARAMETER);

        // Valid write succeeds and roundtrips via Advapi32State::reg_query_value.
        let rc_ok = unsafe {
            hle_reg_set_key_value_w(
                HKEY_CURRENT_USER,
                subkey_w.as_ptr(),
                valname_w.as_ptr(),
                REG_SZ,
                data_w.as_ptr().cast::<c_void>(),
                data_bytes as u32,
            )
        };
        assert_eq!(rc_ok, ERROR_SUCCESS as i32);
        assert_eq!(os.cli_batch19_ext.last_error(), ERROR_SUCCESS);

        let hk = os
            .advapi32
            .reg_open_key(
                HKEY_CURRENT_USER,
                Some("Software\\AnotherLayerTestCli19"),
                true,
                None,
            )
            .expect("subkey created by RegSetKeyValueW should open");
        let (reg_type, out) = os
            .advapi32
            .reg_query_value(hk, Some("ProtoBinDir"), true, None)
            .expect("value written by RegSetKeyValueW should read back");
        assert_eq!(reg_type, REG_SZ);
        let units: Vec<u16> = out
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(units, data_w);
        assert_eq!(os.advapi32.reg_close_key(hk, None), ERROR_SUCCESS);
    }
}
