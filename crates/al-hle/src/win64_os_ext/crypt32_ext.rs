//! Pure-Rust, strictly offline, sandboxed Win64 ABI HLE exports for `crypt32.dll`
//! (`CryptStringToBinaryA`/`W`, `CryptBinaryToStringW`, `CertGetCertificateChain`,
//! `CertFreeCertificateChain`, `CertVerifyCertificateChainPolicy`,
//! `CertGetNameStringA`/`W`, `CertFindCertificateInStore`,
//! `CertDuplicateCertificateContext`, `CertCreateCertificateContext`),
//! built from public Windows SDK specs with zero external crates and zero host
//! certificate store or network access.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/

use super::{
    default_os_ext, read_cstr_bounded, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_SUCCESS,
};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fmt::Write as _;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const CRYPT32_DLL: &str = "crypt32.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_CRYPT_STRING_UNITS: usize = 16 * 1024 * 1024;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code set by `crypt32_ext` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

/// Win32 error: invalid data (`13`).
pub const ERROR_INVALID_DATA: u32 = 13;
/// Win32 error: request not supported (`50`).
pub const ERROR_NOT_SUPPORTED: u32 = 50;
/// CryptoAPI status: object or property not found (`0x80092004`).
pub const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;
/// CryptoAPI trust status: untrusted root certificate (`0x800B0109`).
pub const CERT_E_UNTRUSTEDROOT: u32 = 0x800B_0109;

/// `CryptStringToBinary` / `CryptBinaryToString`: Base64 with PEM certificate header/footer (`0`).
pub const CRYPT_STRING_BASE64HEADER: u32 = 0x0000_0000;
/// `CryptStringToBinary` / `CryptBinaryToString`: raw Base64 (`1`).
pub const CRYPT_STRING_BASE64: u32 = 0x0000_0001;
/// `CryptStringToBinary` / `CryptBinaryToString`: raw binary (`2`).
pub const CRYPT_STRING_BINARY: u32 = 0x0000_0002;
/// `CryptStringToBinary` / `CryptBinaryToString`: Base64 with certificate request header (`3`).
pub const CRYPT_STRING_BASE64REQUESTHEADER: u32 = 0x0000_0003;
/// `CryptStringToBinary` / `CryptBinaryToString`: space-separated hex (`4`).
pub const CRYPT_STRING_HEX: u32 = 0x0000_0004;
/// `CryptStringToBinary` / `CryptBinaryToString`: hex with ASCII column (`5`).
pub const CRYPT_STRING_HEXASCII: u32 = 0x0000_0005;
/// `CryptStringToBinary`: Base64 with or without PEM header (`6`).
pub const CRYPT_STRING_BASE64ANY: u32 = 0x0000_0006;
/// `CryptStringToBinary`: any supported Base64 or Hex encoding (`7`).
pub const CRYPT_STRING_ANY: u32 = 0x0000_0007;
/// `CryptStringToBinary`: any supported Hex encoding (`8`).
pub const CRYPT_STRING_HEX_ANY: u32 = 0x0000_0008;
/// `CryptStringToBinary` / `CryptBinaryToString`: Base64 with X.509 CRL header (`9`).
pub const CRYPT_STRING_BASE64X509CRLHEADER: u32 = 0x0000_0009;
/// `CryptStringToBinary` / `CryptBinaryToString`: hex with address column (`10`).
pub const CRYPT_STRING_HEXADDR: u32 = 0x0000_000A;
/// `CryptStringToBinary` / `CryptBinaryToString`: hex with address and ASCII columns (`11`).
pub const CRYPT_STRING_HEXASCIIADDR: u32 = 0x0000_000B;
/// `CryptStringToBinary` / `CryptBinaryToString`: contiguous raw hex (`12`).
pub const CRYPT_STRING_HEXRAW: u32 = 0x0000_000C;
/// `CryptBinaryToString`: omit CR/LF line endings (`0x40000000`).
pub const CRYPT_STRING_NOCRLF: u32 = 0x4000_0000;
/// `CryptBinaryToString`: use LF (`\n`) instead of CRLF (`\r\n`) (`0x80000000`).
pub const CRYPT_STRING_NOCR: u32 = 0x8000_0000;

/// C-ABI `CERT_CHAIN_POLICY_STATUS` matching Win64 `wincrypt.h` (`24` bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CertChainPolicyStatus {
    pub cbSize: u32,
    pub dwError: u32,
    pub lChainIndex: i32,
    pub lElementIndex: i32,
    pub pvExtraPolicyStatus: *mut c_void,
}

/// C-ABI `CERT_CONTEXT` matching Win64 `wincrypt.h` (`40` bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CertContext {
    pub dwCertEncodingType: u32,
    pub pbCertEncoded: *mut u8,
    pub cbCertEncoded: u32,
    pub pCertInfo: *mut c_void,
    pub hCertStore: *mut c_void,
}

#[derive(Debug)]
struct OwnedCertAlloc {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: Tracked allocations are owned exclusively by `Crypt32ExtState` under a `Mutex`
// and freed when explicitly released or when the state resets/drops.
unsafe impl Send for OwnedCertAlloc {}

/// Thread-safe, strictly offline `crypt32.dll` extension state.
#[derive(Debug)]
pub struct Crypt32ExtState {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    next_chain_engine: AtomicUsize,
    chain_engines: Mutex<BTreeSet<usize>>,
    cert_allocs: Mutex<BTreeMap<usize, OwnedCertAlloc>>,
    cert_props: Mutex<BTreeMap<(usize, u32), Vec<u8>>>,
}

impl Default for Crypt32ExtState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Crypt32ExtState {
    fn drop(&mut self) {
        self.clear_cert_allocs();
    }
}

impl Crypt32ExtState {
    /// Creates an isolated, strictly offline `crypt32.dll` extension state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
            next_chain_engine: AtomicUsize::new(0xC300_0001),
            chain_engines: Mutex::new(BTreeSet::new()),
            cert_allocs: Mutex::new(BTreeMap::new()),
            cert_props: Mutex::new(BTreeMap::new()),
        }
    }

    fn clear_cert_allocs(&self) {
        let mut allocs = self
            .cert_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (_, item) in std::mem::take(&mut *allocs) {
            // SAFETY: Allocated with `alloc_zeroed(item.layout)`.
            unsafe { dealloc(item.ptr, item.layout) };
        }
    }

    pub(super) fn free_cert_context_if_owned(&self, p_cert_context: *const c_void) {
        if p_cert_context.is_null() {
            return;
        }
        let key = p_cert_context as usize;
        self.cert_props
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&(ctx, _), _| ctx != key);
        if let Some(item) = self
            .cert_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
        {
            // SAFETY: Allocated with `alloc_zeroed(item.layout)`.
            unsafe { dealloc(item.ptr, item.layout) };
        }
    }

    /// Attaches an optional [`FlightRecorder`] for Win64 ABI HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks and resets error state.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.reset();
    }

    /// Resets last-error tracking state and transient certificate/engine handles.
    pub fn reset(&self) {
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
        self.chain_engines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.cert_props
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.clear_cert_allocs();
    }

    /// Returns the most recent Win32 error recorded by this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        THREAD_LAST_ERROR.with(|c| c.set(code));
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    fn record_call(&self, symbol: &str, disp: HleCallDisposition, detail: String, status: i64) {
        let attached = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = attached.as_deref() {
            rec.record_hle_call(CRYPT32_DLL, symbol, disp);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            fields.insert("status_code".to_owned(), TelemetryValue::I64(status));
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.crypt32_ext",
                None,
                detail,
                fields,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn crypt_string_to_binary_common<T: CharUnit>(
        &self,
        symbol: &str,
        psz_string: *const T,
        cch_string: u32,
        dw_flags: u32,
        pb_binary: *mut u8,
        pcb_binary: *mut u32,
        pdw_skip: *mut u32,
        pdw_flags: *mut u32,
    ) -> i32 {
        if !is_valid_guest_ptr(psz_string) || !is_valid_guest_ptr(pcb_binary) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} invalid pointer"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        if (!pdw_skip.is_null() && !is_valid_guest_ptr(pdw_skip))
            || (!pdw_flags.is_null() && !is_valid_guest_ptr(pdw_flags))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} invalid optional output pointer"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }

        // SAFETY: `psz_string` was validated via `is_valid_guest_ptr`.
        let Ok(input) = (unsafe { read_crypt_string_input(psz_string, cch_string) }) else {
            self.set_last_error(ERROR_INVALID_DATA);
            self.record_call(
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} invalid input string encoding"),
                i64::from(ERROR_INVALID_DATA),
            );
            return 0;
        };

        let decoded = match decode_crypt_string(&input, dw_flags) {
            Ok(d) => d,
            Err(err_code) => {
                self.set_last_error(err_code);
                self.record_call(
                    symbol,
                    HleCallDisposition::Handled,
                    format!("{symbol}(flags=0x{dw_flags:x}) failed"),
                    i64::from(err_code),
                );
                return 0;
            }
        };

        let Ok(needed) = u32::try_from(decoded.bytes.len()) else {
            self.set_last_error(ERROR_INVALID_DATA);
            return 0;
        };

        if pb_binary.is_null() {
            // SAFETY: `pcb_binary`, `pdw_skip`, and `pdw_flags` were validated.
            unsafe {
                ptr::write_unaligned(pcb_binary, needed);
                if !pdw_skip.is_null() {
                    ptr::write_unaligned(pdw_skip, decoded.skip);
                }
                if !pdw_flags.is_null() {
                    ptr::write_unaligned(pdw_flags, decoded.matched_flags);
                }
            }
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} size query -> {needed} bytes"),
                i64::from(ERROR_SUCCESS),
            );
            return 1;
        }

        if !is_valid_guest_ptr(pb_binary) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        // SAFETY: `pcb_binary` was validated.
        let cap = unsafe { ptr::read_unaligned(pcb_binary) };
        if cap < needed {
            // SAFETY: `pcb_binary` was validated; report required byte capacity.
            unsafe { ptr::write_unaligned(pcb_binary, needed) };
            self.set_last_error(ERROR_MORE_DATA);
            self.record_call(
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} buffer too small ({cap} < {needed})"),
                i64::from(ERROR_MORE_DATA),
            );
            return 0;
        }

        // SAFETY: `pb_binary` is non-null and caller provided `cap >= decoded.bytes.len()`.
        unsafe {
            if !decoded.bytes.is_empty() {
                ptr::copy_nonoverlapping(decoded.bytes.as_ptr(), pb_binary, decoded.bytes.len());
            }
            ptr::write_unaligned(pcb_binary, needed);
            if !pdw_skip.is_null() {
                ptr::write_unaligned(pdw_skip, decoded.skip);
            }
            if !pdw_flags.is_null() {
                ptr::write_unaligned(pdw_flags, decoded.matched_flags);
            }
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            symbol,
            HleCallDisposition::Handled,
            format!("{symbol} decoded {needed} bytes"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `crypt32.dll!CryptStringToBinaryA`.
    ///
    /// # Safety
    /// Guest pointers must reference valid memory when non-null.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn crypt_string_to_binary_a(
        &self,
        psz_string: *const u8,
        cch_string: u32,
        dw_flags: u32,
        pb_binary: *mut u8,
        pcb_binary: *mut u32,
        pdw_skip: *mut u32,
        pdw_flags: *mut u32,
    ) -> i32 {
        // SAFETY: `crypt_string_to_binary_common` validates all guest pointers.
        unsafe {
            self.crypt_string_to_binary_common(
                "CryptStringToBinaryA",
                psz_string,
                cch_string,
                dw_flags,
                pb_binary,
                pcb_binary,
                pdw_skip,
                pdw_flags,
            )
        }
    }

    /// `crypt32.dll!CryptStringToBinaryW`.
    ///
    /// # Safety
    /// Guest pointers must reference valid memory when non-null.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn crypt_string_to_binary_w(
        &self,
        psz_string: *const u16,
        cch_string: u32,
        dw_flags: u32,
        pb_binary: *mut u8,
        pcb_binary: *mut u32,
        pdw_skip: *mut u32,
        pdw_flags: *mut u32,
    ) -> i32 {
        // SAFETY: `crypt_string_to_binary_common` validates all guest pointers.
        unsafe {
            self.crypt_string_to_binary_common(
                "CryptStringToBinaryW",
                psz_string,
                cch_string,
                dw_flags,
                pb_binary,
                pcb_binary,
                pdw_skip,
                pdw_flags,
            )
        }
    }

    /// `crypt32.dll!CryptBinaryToStringW`.
    ///
    /// # Safety
    /// Guest pointers must reference valid memory when non-null.
    pub unsafe fn crypt_binary_to_string_w(
        &self,
        pb_binary: *const u8,
        cb_binary: u32,
        dw_flags: u32,
        psz_string: *mut u16,
        pcch_string: *mut u32,
    ) -> i32 {
        if !is_valid_guest_ptr(pcch_string) || (cb_binary > 0 && !is_valid_guest_ptr(pb_binary)) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "CryptBinaryToStringW",
                HleCallDisposition::Handled,
                "CryptBinaryToStringW invalid parameter".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        let slice = if cb_binary == 0 {
            &[]
        } else {
            // SAFETY: `pb_binary` passed `is_valid_guest_ptr` and `cb_binary > 0`.
            unsafe { std::slice::from_raw_parts(pb_binary, cb_binary as usize) }
        };
        let Some(formatted) = format_crypt_binary(slice, dw_flags) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "CryptBinaryToStringW",
                HleCallDisposition::Handled,
                format!("CryptBinaryToStringW unsupported flags 0x{dw_flags:x}"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        };
        let wide_units: Vec<u16> = String::from_utf8_lossy(&formatted).encode_utf16().collect();
        let Ok(len_no_nul) = u32::try_from(wide_units.len()) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let len_with_nul = len_no_nul.saturating_add(1);

        if psz_string.is_null() {
            // SAFETY: `pcch_string` validated; Win32 size query returns count including NUL.
            unsafe { ptr::write_unaligned(pcch_string, len_with_nul) };
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                "CryptBinaryToStringW",
                HleCallDisposition::Handled,
                format!("CryptBinaryToStringW size query -> {len_with_nul} units"),
                i64::from(ERROR_SUCCESS),
            );
            return 1;
        }
        if !is_valid_guest_ptr(psz_string) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `pcch_string` validated.
        let cap = unsafe { ptr::read_unaligned(pcch_string) };
        if cap < len_with_nul {
            // SAFETY: `pcch_string` validated; report required capacity including NUL.
            unsafe { ptr::write_unaligned(pcch_string, len_with_nul) };
            self.set_last_error(ERROR_MORE_DATA);
            self.record_call(
                "CryptBinaryToStringW",
                HleCallDisposition::Handled,
                format!("CryptBinaryToStringW buffer too small ({cap} < {len_with_nul})"),
                i64::from(ERROR_MORE_DATA),
            );
            return 0;
        }
        // SAFETY: `psz_string` has capacity `cap >= wide_units.len() + 1`.
        unsafe {
            for (idx, &unit) in wide_units.iter().enumerate() {
                ptr::write_unaligned(psz_string.add(idx), unit);
            }
            ptr::write_unaligned(psz_string.add(wide_units.len()), 0);
            ptr::write_unaligned(pcch_string, len_no_nul);
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CryptBinaryToStringW",
            HleCallDisposition::Handled,
            format!("CryptBinaryToStringW formatted {len_no_nul} units"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `crypt32.dll!CertGetCertificateChain` (strictly offline).
    ///
    /// # Safety
    /// Non-null `pp_chain_context` must point to writable guest pointer storage.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cert_get_certificate_chain(
        &self,
        _h_chain_engine: *mut c_void,
        _p_cert_context: *const c_void,
        _p_time: *const c_void,
        _h_additional_store: *mut c_void,
        _p_chain_para: *const c_void,
        _dw_flags: u32,
        _pv_reserved: *mut c_void,
        pp_chain_context: *mut *const c_void,
    ) -> i32 {
        if !pp_chain_context.is_null() {
            if !is_valid_guest_ptr(pp_chain_context) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                self.record_call(
                    "CertGetCertificateChain",
                    HleCallDisposition::Handled,
                    "CertGetCertificateChain invalid ppChainContext".to_owned(),
                    i64::from(ERROR_INVALID_PARAMETER),
                );
                return 0;
            }
            // SAFETY: `pp_chain_context` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pp_chain_context, ptr::null()) };
        }
        self.set_last_error(CRYPT_E_NOT_FOUND);
        self.record_call(
            "CertGetCertificateChain",
            HleCallDisposition::Handled,
            "CertGetCertificateChain (offline) -> CRYPT_E_NOT_FOUND".to_owned(),
            i64::from(CRYPT_E_NOT_FOUND),
        );
        0
    }

    /// `crypt32.dll!CertFreeCertificateChain` (safe no-op).
    pub fn cert_free_certificate_chain(&self, _p_chain_context: *const c_void) -> i32 {
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertFreeCertificateChain",
            HleCallDisposition::Handled,
            "CertFreeCertificateChain -> 0".to_owned(),
            i64::from(ERROR_SUCCESS),
        );
        0
    }

    /// `crypt32.dll!CertVerifyCertificateChainPolicy` (strictly offline).
    ///
    /// # Safety
    /// Non-null `p_policy_status` must point to writable `CERT_CHAIN_POLICY_STATUS` storage.
    pub unsafe fn cert_verify_certificate_chain_policy(
        &self,
        _psz_policy_oid: *const u8,
        p_chain_context: *const c_void,
        _p_policy_para: *const c_void,
        p_policy_status: *mut CertChainPolicyStatus,
    ) -> i32 {
        if !is_valid_guest_ptr(p_chain_context) || !is_valid_guest_ptr(p_policy_status) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "CertVerifyCertificateChainPolicy",
                HleCallDisposition::Handled,
                "CertVerifyCertificateChainPolicy null/invalid pointer".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        // SAFETY: `p_policy_status` passed `is_valid_guest_ptr`.
        let cb_size = unsafe { ptr::read_unaligned(&raw const (*p_policy_status).cbSize) };
        if cb_size != 0 && cb_size < 8 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "CertVerifyCertificateChainPolicy",
                HleCallDisposition::Handled,
                format!("CertVerifyCertificateChainPolicy invalid cbSize={cb_size}"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        // SAFETY: `p_policy_status` is valid and `cb_size == 0 || cb_size >= 8`.
        unsafe {
            ptr::write_unaligned(&raw mut (*p_policy_status).dwError, CERT_E_UNTRUSTEDROOT);
            if usize::try_from(cb_size).unwrap_or(0) >= size_of::<CertChainPolicyStatus>() {
                ptr::write_unaligned(&raw mut (*p_policy_status).lChainIndex, 0);
                ptr::write_unaligned(&raw mut (*p_policy_status).lElementIndex, 0);
            }
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertVerifyCertificateChainPolicy",
            HleCallDisposition::Handled,
            "CertVerifyCertificateChainPolicy (offline) -> CERT_E_UNTRUSTEDROOT".to_owned(),
            i64::from(CERT_E_UNTRUSTEDROOT),
        );
        1
    }

    unsafe fn cert_get_name_string_common<T: CharUnit>(
        &self,
        symbol: &str,
        p_cert_context: *const c_void,
        psz_name_string: *mut T,
        cch_name_string: u32,
    ) -> u32 {
        if !is_valid_guest_ptr(p_cert_context) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} invalid cert context"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        if psz_name_string.is_null() {
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} size query -> 1"),
                i64::from(ERROR_SUCCESS),
            );
            return 1;
        }
        if !is_valid_guest_ptr(psz_name_string) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if cch_name_string == 0 {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: `psz_name_string` passed `is_valid_guest_ptr` and `cch_name_string >= 1`.
        unsafe { ptr::write_unaligned(psz_name_string, T::ZERO) };
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            symbol,
            HleCallDisposition::Handled,
            format!("{symbol} (offline) -> empty string (1)"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `crypt32.dll!CertGetNameStringA` (sandboxed empty-name fallback).
    ///
    /// # Safety
    /// Guest pointers must reference valid memory when non-null.
    pub unsafe fn cert_get_name_string_a(
        &self,
        p_cert_context: *const c_void,
        _dw_type: u32,
        _dw_flags: u32,
        _pv_type_para: *mut c_void,
        psz_name_string: *mut u8,
        cch_name_string: u32,
    ) -> u32 {
        // SAFETY: Helper validates `p_cert_context` and `psz_name_string`.
        unsafe {
            self.cert_get_name_string_common(
                "CertGetNameStringA",
                p_cert_context,
                psz_name_string,
                cch_name_string,
            )
        }
    }

    /// `crypt32.dll!CertGetNameStringW` (sandboxed empty-name fallback).
    ///
    /// # Safety
    /// Guest pointers must reference valid memory when non-null.
    pub unsafe fn cert_get_name_string_w(
        &self,
        p_cert_context: *const c_void,
        _dw_type: u32,
        _dw_flags: u32,
        _pv_type_para: *mut c_void,
        psz_name_string: *mut u16,
        cch_name_string: u32,
    ) -> u32 {
        // SAFETY: Helper validates `p_cert_context` and `psz_name_string`.
        unsafe {
            self.cert_get_name_string_common(
                "CertGetNameStringW",
                p_cert_context,
                psz_name_string,
                cch_name_string,
            )
        }
    }

    /// `crypt32.dll!CertFindCertificateInStore` (strictly offline empty store).
    pub fn cert_find_certificate_in_store(
        &self,
        h_cert_store: *mut c_void,
        _dw_cert_encoding_type: u32,
        _dw_find_flags: u32,
        _dw_find_type: u32,
        _pv_find_para: *const c_void,
        _p_prev_cert_context: *const c_void,
    ) -> *const c_void {
        let valid = !h_cert_store.is_null()
            && default_os_ext()
                .godot_batch2
                .has_cert_store(h_cert_store as usize);
        let code = if valid {
            CRYPT_E_NOT_FOUND
        } else {
            ERROR_INVALID_HANDLE
        };
        self.set_last_error(code);
        self.record_call(
            "CertFindCertificateInStore",
            HleCallDisposition::Stubbed,
            format!("CertFindCertificateInStore -> NULL (0x{code:x})"),
            i64::from(code),
        );
        ptr::null()
    }

    /// `crypt32.dll!CertDuplicateCertificateContext`.
    pub fn cert_duplicate_certificate_context(
        &self,
        p_cert_context: *const c_void,
    ) -> *const c_void {
        if p_cert_context.is_null() {
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                "CertDuplicateCertificateContext",
                HleCallDisposition::Stubbed,
                "CertDuplicateCertificateContext(NULL) -> NULL".to_owned(),
                i64::from(ERROR_SUCCESS),
            );
            return ptr::null();
        }
        if !is_valid_guest_ptr(p_cert_context) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null();
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertDuplicateCertificateContext",
            HleCallDisposition::Stubbed,
            "CertDuplicateCertificateContext -> passthrough".to_owned(),
            i64::from(ERROR_SUCCESS),
        );
        p_cert_context
    }

    /// `crypt32.dll!CertDuplicateStore`.
    pub fn cert_duplicate_store(&self, h_cert_store: *mut c_void) -> *mut c_void {
        if h_cert_store.is_null() {
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                "CertDuplicateStore",
                HleCallDisposition::Handled,
                "CertDuplicateStore(NULL) -> NULL".to_owned(),
                i64::from(ERROR_SUCCESS),
            );
            return ptr::null_mut();
        }
        let dup = default_os_ext()
            .godot_batch2
            .duplicate_cert_store(h_cert_store);
        let err = if dup.is_null() {
            ERROR_INVALID_HANDLE
        } else {
            ERROR_SUCCESS
        };
        self.set_last_error(err);
        self.record_call(
            "CertDuplicateStore",
            HleCallDisposition::Handled,
            format!("CertDuplicateStore -> 0x{:x}", dup as usize),
            i64::from(err),
        );
        dup
    }

    /// `crypt32.dll!CertDuplicateCertificateChain`.
    pub fn cert_duplicate_certificate_chain(
        &self,
        p_chain_context: *const c_void,
    ) -> *const c_void {
        if p_chain_context.is_null() {
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                "CertDuplicateCertificateChain",
                HleCallDisposition::Stubbed,
                "CertDuplicateCertificateChain(NULL) -> NULL".to_owned(),
                i64::from(ERROR_SUCCESS),
            );
            return ptr::null();
        }
        if !is_valid_guest_ptr(p_chain_context) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return ptr::null();
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertDuplicateCertificateChain",
            HleCallDisposition::Stubbed,
            "CertDuplicateCertificateChain -> passthrough".to_owned(),
            i64::from(ERROR_SUCCESS),
        );
        p_chain_context
    }

    /// `crypt32.dll!CertAddCertificateContextToStore` (strictly offline in-memory store).
    ///
    /// # Safety
    /// Non-null `p_cert_context` and `pp_store_context` must point to valid guest memory.
    pub unsafe fn cert_add_certificate_context_to_store(
        &self,
        h_cert_store: *mut c_void,
        p_cert_context: *const c_void,
        _dw_add_disposition: u32,
        pp_store_context: *mut *const c_void,
    ) -> i32 {
        let valid_store = !h_cert_store.is_null()
            && default_os_ext()
                .godot_batch2
                .has_cert_store(h_cert_store as usize);
        if !valid_store {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !is_valid_guest_ptr(p_cert_context) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if !pp_store_context.is_null() {
            if !is_valid_guest_ptr(pp_store_context) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: `pp_store_context` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pp_store_context, p_cert_context) };
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertAddCertificateContextToStore",
            HleCallDisposition::Handled,
            "CertAddCertificateContextToStore -> 1".to_owned(),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `crypt32.dll!CertCreateCertificateContext` (strictly offline sandboxed).
    pub fn cert_create_certificate_context(
        &self,
        _dw_cert_encoding_type: u32,
        pb_cert_encoded: *const u8,
        cb_cert_encoded: u32,
    ) -> *const c_void {
        if cb_cert_encoded == 0 || !is_valid_guest_ptr(pb_cert_encoded) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "CertCreateCertificateContext",
                HleCallDisposition::Stubbed,
                "CertCreateCertificateContext invalid parameter".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ptr::null();
        }
        self.set_last_error(ERROR_NOT_SUPPORTED);
        self.record_call(
            "CertCreateCertificateContext",
            HleCallDisposition::Stubbed,
            "CertCreateCertificateContext (offline) -> NULL".to_owned(),
            i64::from(ERROR_NOT_SUPPORTED),
        );
        ptr::null()
    }

    /// `crypt32.dll!CertOpenStore` (strictly offline sandboxed store).
    ///
    /// # Safety
    /// `lpsz_store_provider` may be an integer atom (`<= 0xFFFF`) or a NUL-terminated C string.
    pub unsafe fn cert_open_store(
        &self,
        lpsz_store_provider: *const u8,
        _dw_encoding_type: u32,
        _h_crypt_prov: usize,
        _dw_flags: u32,
        _pv_para: *const c_void,
    ) -> *mut c_void {
        let raw = lpsz_store_provider as usize;
        let store_name = if raw <= 0xFFFF {
            format!("store_prov#{raw:#x}")
        } else {
            let Some(s) = (unsafe { read_cstr_bounded(lpsz_store_provider, 256) }) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                self.record_call(
                    "CertOpenStore",
                    HleCallDisposition::Handled,
                    "CertOpenStore invalid provider pointer".to_owned(),
                    i64::from(ERROR_INVALID_PARAMETER),
                );
                return ptr::null_mut();
            };
            if s.is_empty() {
                "memory".to_owned()
            } else {
                s
            }
        };
        let handle = default_os_ext()
            .godot_batch2
            .open_sandbox_cert_store_named(store_name);
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertOpenStore",
            HleCallDisposition::Handled,
            format!("CertOpenStore -> 0x{:x}", handle as usize),
            i64::from(ERROR_SUCCESS),
        );
        handle
    }

    /// `crypt32.dll!CertCreateCertificateChainEngine` (strictly offline).
    ///
    /// # Safety
    /// `p_config` and `ph_chain_engine` must be valid guest pointers.
    pub unsafe fn cert_create_certificate_chain_engine(
        &self,
        p_config: *const u32,
        ph_chain_engine: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(p_config) || !is_valid_guest_ptr(ph_chain_engine) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "CertCreateCertificateChainEngine",
                HleCallDisposition::Handled,
                "CertCreateCertificateChainEngine invalid pointer".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        // SAFETY: `p_config` passed `is_valid_guest_ptr`.
        let cb_size = unsafe { ptr::read_unaligned(p_config) };
        if cb_size < 4 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let handle = self.next_chain_engine.fetch_add(1, Ordering::Relaxed);
        self.chain_engines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle);
        // SAFETY: `ph_chain_engine` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(ph_chain_engine, handle as *mut c_void) };
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertCreateCertificateChainEngine",
            HleCallDisposition::Handled,
            format!("CertCreateCertificateChainEngine -> 0x{handle:x}"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `crypt32.dll!CertFreeCertificateChainEngine`.
    pub fn cert_free_certificate_chain_engine(&self, h_chain_engine: *mut c_void) {
        if !h_chain_engine.is_null() {
            self.chain_engines
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&(h_chain_engine as usize));
        }
        self.record_call(
            "CertFreeCertificateChainEngine",
            HleCallDisposition::Handled,
            "CertFreeCertificateChainEngine".to_owned(),
            i64::from(ERROR_SUCCESS),
        );
    }

    /// `crypt32.dll!CertSetCertificateContextProperty`.
    ///
    /// # Safety
    /// `p_cert_context` must be a valid readable guest pointer.
    pub unsafe fn cert_set_certificate_context_property(
        &self,
        p_cert_context: *const c_void,
        dw_prop_id: u32,
        _dw_flags: u32,
        pv_data: *const c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(p_cert_context) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let key = (p_cert_context as usize, dw_prop_id);
        let mut props = self
            .cert_props
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pv_data.is_null() {
            props.remove(&key);
        } else {
            if !is_valid_guest_ptr(pv_data) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // Store up to 16 bytes for `CRYPT_DATA_BLOB` tracking in-memory.
            let mut buf = [0u8; 16];
            // SAFETY: `pv_data` passed `is_valid_guest_ptr`.
            unsafe { ptr::copy_nonoverlapping(pv_data.cast::<u8>(), buf.as_mut_ptr(), buf.len()) };
            props.insert(key, buf.to_vec());
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertSetCertificateContextProperty",
            HleCallDisposition::Handled,
            format!("CertSetCertificateContextProperty(prop={dw_prop_id}) -> 1"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `crypt32.dll!CertAddEncodedCertificateToStore` (strictly offline in-memory store).
    ///
    /// # Safety
    /// Non-null `pb_cert_encoded` and `pp_cert_context` must point to valid guest memory.
    pub unsafe fn cert_add_encoded_certificate_to_store(
        &self,
        h_cert_store: *mut c_void,
        dw_cert_encoding_type: u32,
        pb_cert_encoded: *const u8,
        cb_cert_encoded: u32,
        _dw_add_disposition: u32,
        pp_cert_context: *mut *const c_void,
    ) -> i32 {
        let valid_store = !h_cert_store.is_null()
            && default_os_ext()
                .godot_batch2
                .has_cert_store(h_cert_store as usize);
        if !valid_store {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if cb_cert_encoded == 0 || !is_valid_guest_ptr(pb_cert_encoded) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if !pp_cert_context.is_null() {
            if !is_valid_guest_ptr(pp_cert_context) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let total_bytes = size_of::<CertContext>().saturating_add(cb_cert_encoded as usize);
            let Ok(layout) = Layout::from_size_align(total_bytes, 8) else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            // SAFETY: `total_bytes >= size_of::<CertContext>()` and alignment is 8.
            let raw_mem = unsafe { alloc_zeroed(layout) };
            if raw_mem.is_null() {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: `raw_mem` has `size_of::<CertContext>() + cb_cert_encoded` writable bytes.
            unsafe {
                let blob_ptr = raw_mem.add(size_of::<CertContext>());
                ptr::copy_nonoverlapping(pb_cert_encoded, blob_ptr, cb_cert_encoded as usize);
                ptr::write_unaligned(
                    raw_mem.cast::<CertContext>(),
                    CertContext {
                        dwCertEncodingType: dw_cert_encoding_type,
                        pbCertEncoded: blob_ptr,
                        cbCertEncoded: cb_cert_encoded,
                        pCertInfo: ptr::null_mut(),
                        hCertStore: h_cert_store,
                    },
                );
                ptr::write_unaligned(pp_cert_context, raw_mem.cast::<c_void>());
            }
            self.cert_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(
                    raw_mem as usize,
                    OwnedCertAlloc {
                        ptr: raw_mem,
                        layout,
                    },
                );
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "CertAddEncodedCertificateToStore",
            HleCallDisposition::Handled,
            format!("CertAddEncodedCertificateToStore(bytes={cb_cert_encoded}) -> 1"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }
}

// ---- Pure-Rust Base64 & Hex Encoding / Decoding Helpers ----

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

trait CharUnit: Copy + PartialEq + Eq {
    const ZERO: Self;
    fn to_u16(self) -> u16;
}

impl CharUnit for u8 {
    const ZERO: Self = 0;
    fn to_u16(self) -> u16 {
        u16::from(self)
    }
}

impl CharUnit for u16 {
    const ZERO: Self = 0;
    fn to_u16(self) -> u16 {
        self
    }
}

unsafe fn read_crypt_string_input<T: CharUnit>(
    ptr_val: *const T,
    cch_string: u32,
) -> Result<String, u32> {
    let mut units = Vec::new();
    if cch_string == 0 {
        for i in 0..MAX_CRYPT_STRING_UNITS {
            // SAFETY: Caller verified `ptr_val` is non-null and above `MIN_VALID_GUEST_PTR`.
            let u = unsafe { ptr::read_unaligned(ptr_val.add(i)) };
            if u == T::ZERO {
                break;
            }
            units.push(u.to_u16());
        }
    } else {
        let len = cch_string as usize;
        if len > MAX_CRYPT_STRING_UNITS {
            return Err(ERROR_INVALID_PARAMETER);
        }
        units.reserve(len);
        for i in 0..len {
            // SAFETY: Caller verified `ptr_val` is non-null and `len` bounded.
            let u = unsafe { ptr::read_unaligned(ptr_val.add(i)) };
            if u == T::ZERO {
                return Err(ERROR_INVALID_DATA);
            }
            units.push(u.to_u16());
        }
    }
    let mut ascii = String::with_capacity(units.len());
    for u in units {
        let Ok(byte) = u8::try_from(u) else {
            return Err(ERROR_INVALID_DATA);
        };
        if !byte.is_ascii() {
            return Err(ERROR_INVALID_DATA);
        }
        ascii.push(byte as char);
    }
    Ok(ascii)
}

/// Decoded CryptoAPI string output from `CryptStringToBinaryA`/`W`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedCryptString {
    pub bytes: Vec<u8>,
    pub skip: u32,
    pub matched_flags: u32,
}

#[must_use]
pub fn encode_base64_bytes(bytes: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3).saturating_mul(4));
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        let v = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TBL[((v >> 18) & 0x3F) as usize] as char);
        out.push(TBL[((v >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TBL[((v >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TBL[(v & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Formats raw bytes into a Windows CryptoAPI string representation (`CryptBinaryToStringA`/`W`).
#[must_use]
pub fn format_crypt_binary(bytes: &[u8], dw_flags: u32) -> Option<Vec<u8>> {
    let eol = if (dw_flags & CRYPT_STRING_NOCRLF) != 0 {
        ""
    } else if (dw_flags & CRYPT_STRING_NOCR) != 0 {
        "\n"
    } else {
        "\r\n"
    };
    let mode = dw_flags & 0x0FFF_FFFF;
    let mut out = String::new();
    match mode {
        CRYPT_STRING_BASE64HEADER
        | CRYPT_STRING_BASE64
        | CRYPT_STRING_BASE64REQUESTHEADER
        | CRYPT_STRING_BASE64X509CRLHEADER => {
            let b64 = encode_base64_bytes(bytes);
            if mode == CRYPT_STRING_BASE64HEADER {
                out.push_str("-----BEGIN CERTIFICATE-----");
                out.push_str(if eol.is_empty() { "\r\n" } else { eol });
            } else if mode == CRYPT_STRING_BASE64REQUESTHEADER {
                out.push_str("-----BEGIN NEW CERTIFICATE REQUEST-----");
                out.push_str(if eol.is_empty() { "\r\n" } else { eol });
            } else if mode == CRYPT_STRING_BASE64X509CRLHEADER {
                out.push_str("-----BEGIN X509 CRL-----");
                out.push_str(if eol.is_empty() { "\r\n" } else { eol });
            }
            if eol.is_empty() {
                out.push_str(&b64);
                if mode != CRYPT_STRING_BASE64 {
                    out.push_str("\r\n");
                }
            } else {
                for line in b64.as_bytes().chunks(64) {
                    out.push_str(std::str::from_utf8(line).unwrap_or_default());
                    out.push_str(eol);
                }
            }
            if mode == CRYPT_STRING_BASE64HEADER {
                out.push_str("-----END CERTIFICATE-----");
                out.push_str(eol);
            } else if mode == CRYPT_STRING_BASE64REQUESTHEADER {
                out.push_str("-----END NEW CERTIFICATE REQUEST-----");
                out.push_str(eol);
            } else if mode == CRYPT_STRING_BASE64X509CRLHEADER {
                out.push_str("-----END X509 CRL-----");
                out.push_str(eol);
            }
        }
        CRYPT_STRING_BINARY => {
            out.push_str(&String::from_utf8_lossy(bytes));
        }
        CRYPT_STRING_HEX
        | CRYPT_STRING_HEXASCII
        | CRYPT_STRING_HEXADDR
        | CRYPT_STRING_HEXASCIIADDR => {
            let chunk_sep = if !eol.is_empty() {
                eol
            } else if mode == CRYPT_STRING_HEX {
                " "
            } else {
                "\r\n"
            };
            for (idx, chunk) in bytes.chunks(16).enumerate() {
                if idx > 0 && eol.is_empty() {
                    out.push_str(chunk_sep);
                }
                if matches!(mode, CRYPT_STRING_HEXADDR | CRYPT_STRING_HEXASCIIADDR) {
                    let _ = write!(out, "{:04x}  ", idx * 16);
                }
                for (i, b) in chunk.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{b:02x}");
                }
                if matches!(mode, CRYPT_STRING_HEXASCII | CRYPT_STRING_HEXASCIIADDR) {
                    out.push_str("  ");
                    for &b in chunk {
                        let ch = if b.is_ascii_graphic() || b == b' ' {
                            b as char
                        } else {
                            '.'
                        };
                        out.push(ch);
                    }
                }
                out.push_str(eol);
            }
        }
        CRYPT_STRING_HEXRAW => {
            for b in bytes {
                let _ = write!(out, "{b:02x}");
            }
            if !bytes.is_empty() {
                out.push_str(eol);
            }
        }
        _ => return None,
    }
    Some(out.into_bytes())
}

#[inline]
fn base64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub fn decode_base64_str(input: &str) -> Result<Vec<u8>, u32> {
    let filtered: Vec<u8> = input
        .bytes()
        .filter(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .collect();
    if filtered.is_empty() || filtered.len() % 4 != 0 {
        return Err(ERROR_INVALID_DATA);
    }

    let mut out = Vec::with_capacity((filtered.len() / 4) * 3);
    let num_chunks = filtered.len() / 4;
    for (idx, chunk) in filtered.chunks_exact(4).enumerate() {
        let is_last = idx + 1 == num_chunks;
        let pad_count = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad_count > 2 || (pad_count > 0 && !is_last) {
            return Err(ERROR_INVALID_DATA);
        }
        let v0 = base64_val(chunk[0]).ok_or(ERROR_INVALID_DATA)?;
        let v1 = base64_val(chunk[1]).ok_or(ERROR_INVALID_DATA)?;
        let v2 = if chunk[2] == b'=' {
            if pad_count != 2 {
                return Err(ERROR_INVALID_DATA);
            }
            0
        } else {
            base64_val(chunk[2]).ok_or(ERROR_INVALID_DATA)?
        };
        let v3 = if chunk[3] == b'=' {
            0
        } else {
            base64_val(chunk[3]).ok_or(ERROR_INVALID_DATA)?
        };

        out.push((v0 << 2) | (v1 >> 4));
        if chunk[2] != b'=' {
            out.push((v1 << 4) | (v2 >> 2));
        }
        if chunk[3] != b'=' {
            out.push((v2 << 6) | v3);
        }
    }
    Ok(out)
}

pub fn decode_base64_header_str(
    input: &str,
    matched_flags: u32,
) -> Result<DecodedCryptString, u32> {
    let begin_marker = "-----BEGIN ";
    let mut search_from = 0usize;
    let (begin_idx, header_end_idx, label_owned) = loop {
        let Some(rel) = input[search_from..].find(begin_marker) else {
            return Err(ERROR_INVALID_DATA);
        };
        let idx = search_from + rel;
        let at_line_start = idx == 0
            || input.as_bytes()[..idx]
                .last()
                .is_some_and(|&b| b == b'\n' || b == b'\r');
        if !at_line_start {
            search_from = idx + begin_marker.len();
            continue;
        }
        let line_tail = &input[idx..];
        let line_len = line_tail.find('\n').unwrap_or(line_tail.len());
        let line_trimmed = line_tail[..line_len].trim_end_matches(['\r', ' ', '\t']);
        if let Some(rest) = line_trimmed
            .strip_prefix(begin_marker)
            .and_then(|s| s.strip_suffix("-----"))
        {
            if !rest.is_empty() {
                let body_start =
                    idx + line_len + usize::from(line_tail[line_len..].starts_with('\n'));
                break (idx, body_start, rest.to_owned());
            }
        }
        search_from = idx + begin_marker.len();
    };

    let end_marker = format!("-----END {label_owned}-----");
    let after_header = &input[header_end_idx..];
    let mut end_search = 0usize;
    let body_end_rel = loop {
        let Some(rel) = after_header[end_search..].find(&end_marker) else {
            return Err(ERROR_INVALID_DATA);
        };
        let pos = end_search + rel;
        let at_line_start = pos == 0
            || after_header.as_bytes()[..pos]
                .last()
                .is_some_and(|&b| b == b'\n' || b == b'\r');
        if !at_line_start {
            end_search = pos + end_marker.len();
            continue;
        }
        let tail = &after_header[pos + end_marker.len()..];
        let tail_line = tail.split('\n').next().unwrap_or("");
        if tail_line.trim().is_empty() {
            break pos;
        }
        end_search = pos + end_marker.len();
    };

    let bytes = decode_base64_str(&after_header[..body_end_rel])?;
    let skip = u32::try_from(begin_idx).map_err(|_| ERROR_INVALID_DATA)?;
    Ok(DecodedCryptString {
        bytes,
        skip,
        matched_flags,
    })
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex_pair(hi: u8, lo: u8) -> Result<u8, u32> {
    let h = hex_nibble(hi).ok_or(ERROR_INVALID_DATA)?;
    let l = hex_nibble(lo).ok_or(ERROR_INVALID_DATA)?;
    Ok((h << 4) | l)
}

pub fn decode_hex_spaced_tokens(text: &str) -> Result<Vec<u8>, u32> {
    let mut out = Vec::new();
    for tok in text.split_ascii_whitespace() {
        let bytes = tok.as_bytes();
        if bytes.len() != 2 {
            return Err(ERROR_INVALID_DATA);
        }
        out.push(decode_hex_pair(bytes[0], bytes[1])?);
    }
    if out.is_empty() {
        return Err(ERROR_INVALID_DATA);
    }
    Ok(out)
}

pub fn decode_hex_raw_str(input: &str) -> Result<Vec<u8>, u32> {
    let digits: Vec<u8> = input
        .bytes()
        .filter(|b| !matches!(b, b'\r' | b'\n'))
        .collect();
    if digits.is_empty() || digits.len() % 2 != 0 {
        return Err(ERROR_INVALID_DATA);
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    for pair in digits.chunks_exact(2) {
        out.push(decode_hex_pair(pair[0], pair[1])?);
    }
    Ok(out)
}

pub fn decode_hex_ascii_str(input: &str) -> Result<Vec<u8>, u32> {
    let mut out = Vec::new();
    let mut saw_line = false;
    for raw_line in input.split('\n') {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        saw_line = true;
        let Some((hex_part, ascii_part)) = line.split_once("  ") else {
            return Err(ERROR_INVALID_DATA);
        };
        let line_bytes = decode_hex_spaced_tokens(hex_part)?;
        if line_bytes.len() > 16 || ascii_part.len() != line_bytes.len() {
            return Err(ERROR_INVALID_DATA);
        }
        out.extend_from_slice(&line_bytes);
    }
    if !saw_line || out.is_empty() {
        return Err(ERROR_INVALID_DATA);
    }
    Ok(out)
}

pub fn decode_crypt_string(input: &str, dw_flags: u32) -> Result<DecodedCryptString, u32> {
    let mode = dw_flags & 0x0FFF_FFFF;
    match mode {
        CRYPT_STRING_BASE64HEADER
        | CRYPT_STRING_BASE64REQUESTHEADER
        | CRYPT_STRING_BASE64X509CRLHEADER => decode_base64_header_str(input, mode),
        CRYPT_STRING_BASE64 => Ok(DecodedCryptString {
            bytes: decode_base64_str(input)?,
            skip: 0,
            matched_flags: CRYPT_STRING_BASE64,
        }),
        CRYPT_STRING_BASE64ANY => decode_base64_header_str(input, CRYPT_STRING_BASE64HEADER)
            .or_else(|_| {
                Ok(DecodedCryptString {
                    bytes: decode_base64_str(input)?,
                    skip: 0,
                    matched_flags: CRYPT_STRING_BASE64,
                })
            }),
        CRYPT_STRING_HEX => Ok(DecodedCryptString {
            bytes: decode_hex_spaced_tokens(input)?,
            skip: 0,
            matched_flags: CRYPT_STRING_HEX,
        }),
        CRYPT_STRING_HEXASCII => Ok(DecodedCryptString {
            bytes: decode_hex_ascii_str(input)?,
            skip: 0,
            matched_flags: CRYPT_STRING_HEXASCII,
        }),
        CRYPT_STRING_HEXRAW => Ok(DecodedCryptString {
            bytes: decode_hex_raw_str(input)?,
            skip: 0,
            matched_flags: CRYPT_STRING_HEXRAW,
        }),
        CRYPT_STRING_HEX_ANY => decode_hex_spaced_tokens(input)
            .map(|bytes| DecodedCryptString {
                bytes,
                skip: 0,
                matched_flags: CRYPT_STRING_HEX,
            })
            .or_else(|_| {
                decode_hex_raw_str(input).map(|bytes| DecodedCryptString {
                    bytes,
                    skip: 0,
                    matched_flags: CRYPT_STRING_HEXRAW,
                })
            })
            .or_else(|_| {
                decode_hex_ascii_str(input).map(|bytes| DecodedCryptString {
                    bytes,
                    skip: 0,
                    matched_flags: CRYPT_STRING_HEXASCII,
                })
            }),
        CRYPT_STRING_ANY => decode_crypt_string(input, CRYPT_STRING_BASE64ANY)
            .or_else(|_| decode_crypt_string(input, CRYPT_STRING_HEX_ANY)),
        _ => Err(ERROR_INVALID_PARAMETER),
    }
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_crypt_string_to_binary_a(
    psz_string: *const u8,
    cch_string: u32,
    dw_flags: u32,
    pb_binary: *mut u8,
    pcb_binary: *mut u32,
    pdw_skip: *mut u32,
    pdw_flags: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `CryptStringToBinaryA` parameters.
    unsafe {
        default_os_ext().crypt32_ext.crypt_string_to_binary_a(
            psz_string,
            cch_string,
            dw_flags,
            pb_binary,
            pcb_binary,
            pdw_skip,
            pdw_flags,
        )
    }
});

win64_abi_fn!(hle_crypt_string_to_binary_w(
    psz_string: *const u16,
    cch_string: u32,
    dw_flags: u32,
    pb_binary: *mut u8,
    pcb_binary: *mut u32,
    pdw_skip: *mut u32,
    pdw_flags: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `CryptStringToBinaryW` parameters.
    unsafe {
        default_os_ext().crypt32_ext.crypt_string_to_binary_w(
            psz_string,
            cch_string,
            dw_flags,
            pb_binary,
            pcb_binary,
            pdw_skip,
            pdw_flags,
        )
    }
});

win64_abi_fn!(hle_crypt_binary_to_string_w(
    pb_binary: *const u8,
    cb_binary: u32,
    dw_flags: u32,
    psz_string: *mut u16,
    pcch_string: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `CryptBinaryToStringW` parameters.
    unsafe {
        default_os_ext().crypt32_ext.crypt_binary_to_string_w(
            pb_binary,
            cb_binary,
            dw_flags,
            psz_string,
            pcch_string,
        )
    }
});

win64_abi_fn!(hle_cert_get_certificate_chain(
    h_chain_engine: *mut c_void,
    p_cert_context: *const c_void,
    p_time: *const c_void,
    h_additional_store: *mut c_void,
    p_chain_para: *const c_void,
    dw_flags: u32,
    pv_reserved: *mut c_void,
    pp_chain_context: *mut *const c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `CertGetCertificateChain` parameters.
    unsafe {
        default_os_ext().crypt32_ext.cert_get_certificate_chain(
            h_chain_engine,
            p_cert_context,
            p_time,
            h_additional_store,
            p_chain_para,
            dw_flags,
            pv_reserved,
            pp_chain_context,
        )
    }
});

win64_abi_fn!(hle_cert_free_certificate_chain(p_chain_context: *const c_void) -> i32 {
    default_os_ext()
        .crypt32_ext
        .cert_free_certificate_chain(p_chain_context)
});

win64_abi_fn!(hle_cert_verify_certificate_chain_policy(
    psz_policy_oid: *const u8,
    p_chain_context: *const c_void,
    p_policy_para: *const c_void,
    p_policy_status: *mut CertChainPolicyStatus,
) -> i32 {
    // SAFETY: Caller passes Win64 `CertVerifyCertificateChainPolicy` parameters.
    unsafe {
        default_os_ext()
            .crypt32_ext
            .cert_verify_certificate_chain_policy(
                psz_policy_oid,
                p_chain_context,
                p_policy_para,
                p_policy_status,
            )
    }
});

win64_abi_fn!(hle_cert_get_name_string_a(
    p_cert_context: *const c_void,
    dw_type: u32,
    dw_flags: u32,
    pv_type_para: *mut c_void,
    psz_name_string: *mut u8,
    cch_name_string: u32,
) -> u32 {
    // SAFETY: Caller passes Win64 `CertGetNameStringA` parameters.
    unsafe {
        default_os_ext().crypt32_ext.cert_get_name_string_a(
            p_cert_context,
            dw_type,
            dw_flags,
            pv_type_para,
            psz_name_string,
            cch_name_string,
        )
    }
});

win64_abi_fn!(hle_cert_get_name_string_w(
    p_cert_context: *const c_void,
    dw_type: u32,
    dw_flags: u32,
    pv_type_para: *mut c_void,
    psz_name_string: *mut u16,
    cch_name_string: u32,
) -> u32 {
    // SAFETY: Caller passes Win64 `CertGetNameStringW` parameters.
    unsafe {
        default_os_ext().crypt32_ext.cert_get_name_string_w(
            p_cert_context,
            dw_type,
            dw_flags,
            pv_type_para,
            psz_name_string,
            cch_name_string,
        )
    }
});

win64_abi_fn!(hle_cert_find_certificate_in_store(
    h_cert_store: *mut c_void,
    dw_cert_encoding_type: u32,
    dw_find_flags: u32,
    dw_find_type: u32,
    pv_find_para: *const c_void,
    p_prev_cert_context: *const c_void,
) -> *const c_void {
    default_os_ext().crypt32_ext.cert_find_certificate_in_store(
        h_cert_store,
        dw_cert_encoding_type,
        dw_find_flags,
        dw_find_type,
        pv_find_para,
        p_prev_cert_context,
    )
});

win64_abi_fn!(hle_cert_duplicate_certificate_context(
    p_cert_context: *const c_void,
) -> *const c_void {
    default_os_ext()
        .crypt32_ext
        .cert_duplicate_certificate_context(p_cert_context)
});

win64_abi_fn!(hle_cert_create_certificate_context(
    dw_cert_encoding_type: u32,
    pb_cert_encoded: *const u8,
    cb_cert_encoded: u32,
) -> *const c_void {
    default_os_ext().crypt32_ext.cert_create_certificate_context(
        dw_cert_encoding_type,
        pb_cert_encoded,
        cb_cert_encoded,
    )
});

win64_abi_fn!(hle_cert_open_store(
    lpsz_store_provider: *const u8,
    dw_encoding_type: u32,
    h_crypt_prov: usize,
    dw_flags: u32,
    pv_para: *const c_void,
) -> *mut c_void {
    unsafe {
        default_os_ext().crypt32_ext.cert_open_store(
            lpsz_store_provider,
            dw_encoding_type,
            h_crypt_prov,
            dw_flags,
            pv_para,
        )
    }
});

win64_abi_fn!(hle_cert_create_certificate_chain_engine(
    p_config: *const u32,
    ph_chain_engine: *mut *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .crypt32_ext
            .cert_create_certificate_chain_engine(p_config, ph_chain_engine)
    }
});

win64_abi_fn!(hle_cert_free_certificate_chain_engine(h_chain_engine: *mut c_void) -> () {
    default_os_ext()
        .crypt32_ext
        .cert_free_certificate_chain_engine(h_chain_engine);
});

win64_abi_fn!(hle_cert_set_certificate_context_property(
    p_cert_context: *const c_void,
    dw_prop_id: u32,
    dw_flags: u32,
    pv_data: *const c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .crypt32_ext
            .cert_set_certificate_context_property(p_cert_context, dw_prop_id, dw_flags, pv_data)
    }
});

win64_abi_fn!(hle_cert_add_encoded_certificate_to_store(
    h_cert_store: *mut c_void,
    dw_cert_encoding_type: u32,
    pb_cert_encoded: *const u8,
    cb_cert_encoded: u32,
    dw_add_disposition: u32,
    pp_cert_context: *mut *const c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .crypt32_ext
            .cert_add_encoded_certificate_to_store(
                h_cert_store,
                dw_cert_encoding_type,
                pb_cert_encoded,
                cb_cert_encoded,
                dw_add_disposition,
                pp_cert_context,
            )
    }
});

win64_abi_fn!(hle_cert_add_certificate_context_to_store(
    h_cert_store: *mut c_void,
    p_cert_context: *const c_void,
    dw_add_disposition: u32,
    pp_store_context: *mut *const c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .crypt32_ext
            .cert_add_certificate_context_to_store(
                h_cert_store,
                p_cert_context,
                dw_add_disposition,
                pp_store_context,
            )
    }
});

win64_abi_fn!(hle_cert_duplicate_store(h_cert_store: *mut c_void) -> *mut c_void {
    default_os_ext()
        .crypt32_ext
        .cert_duplicate_store(h_cert_store)
});

win64_abi_fn!(hle_cert_duplicate_certificate_chain(
    p_chain_context: *const c_void,
) -> *const c_void {
    default_os_ext()
        .crypt32_ext
        .cert_duplicate_certificate_chain(p_chain_context)
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "CryptStringToBinaryA" => hle_crypt_string_to_binary_a as *const () as usize,
        "CryptStringToBinaryW" => hle_crypt_string_to_binary_w as *const () as usize,
        "CryptBinaryToStringW" => hle_crypt_binary_to_string_w as *const () as usize,
        "CertGetCertificateChain" => hle_cert_get_certificate_chain as *const () as usize,
        "CertFreeCertificateChain" => hle_cert_free_certificate_chain as *const () as usize,
        "CertVerifyCertificateChainPolicy" => {
            hle_cert_verify_certificate_chain_policy as *const () as usize
        }
        "CertGetNameStringA" => hle_cert_get_name_string_a as *const () as usize,
        "CertGetNameStringW" => hle_cert_get_name_string_w as *const () as usize,
        "CertFindCertificateInStore" => hle_cert_find_certificate_in_store as *const () as usize,
        "CertDuplicateCertificateContext" => {
            hle_cert_duplicate_certificate_context as *const () as usize
        }
        "CertCreateCertificateContext" => hle_cert_create_certificate_context as *const () as usize,
        "CertOpenStore" => hle_cert_open_store as *const () as usize,
        "CertCreateCertificateChainEngine" => {
            hle_cert_create_certificate_chain_engine as *const () as usize
        }
        "CertFreeCertificateChainEngine" => {
            hle_cert_free_certificate_chain_engine as *const () as usize
        }
        "CertSetCertificateContextProperty" => {
            hle_cert_set_certificate_context_property as *const () as usize
        }
        "CertAddEncodedCertificateToStore" => {
            hle_cert_add_encoded_certificate_to_store as *const () as usize
        }
        "CertAddCertificateContextToStore" => {
            hle_cert_add_certificate_context_to_store as *const () as usize
        }
        "CertDuplicateStore" => hle_cert_duplicate_store as *const () as usize,
        "CertDuplicateCertificateChain" => {
            hle_cert_duplicate_certificate_chain as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn crypt32_ext_all_11_symbols_classify_and_resolve() {
        let syms = [
            "CryptStringToBinaryA",
            "CryptStringToBinaryW",
            "CryptBinaryToStringW",
            "CertGetCertificateChain",
            "CertFreeCertificateChain",
            "CertVerifyCertificateChainPolicy",
            "CertGetNameStringA",
            "CertGetNameStringW",
            "CertFindCertificateInStore",
            "CertDuplicateCertificateContext",
            "CertCreateCertificateContext",
        ];
        for sym in syms {
            assert_eq!(
                classify_import(
                    "crypt32.dll",
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented,
                "classification mismatch for crypt32.dll!{sym}"
            );
            assert!(
                lookup_win64_os_export("crypt32.dll", sym).is_some(),
                "missing export lookup for crypt32.dll!{sym}"
            );
        }
    }

    #[test]
    fn crypt32_base64_and_pem_roundtrip_a_and_w() {
        let bin_to_a: abi_fn!(fn(*const u8, u32, u32, *mut u8, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptBinaryToStringA").unwrap() as usize,
            )
        };
        let bin_to_w: abi_fn!(fn(*const u8, u32, u32, *mut u16, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptBinaryToStringW").unwrap() as usize,
            )
        };
        let str_to_a: abi_fn!(
            fn(*const u8, u32, u32, *mut u8, *mut u32, *mut u32, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptStringToBinaryA").unwrap() as usize,
            )
        };
        let str_to_w: abi_fn!(
            fn(*const u16, u32, u32, *mut u8, *mut u32, *mut u32, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptStringToBinaryW").unwrap() as usize,
            )
        };

        let payload = b"AnotherLayer-Crypt32-Roundtrip-Payload-2026!";

        // 1. Base64 + NOCRLF via W, two-call size query, ERROR_MORE_DATA, then decode via W & A
        unsafe {
            let mut needed = 0u32;
            assert_eq!(
                bin_to_w(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                    ptr::null_mut(),
                    &mut needed,
                ),
                1
            );
            assert!(needed > 1);

            let mut small = vec![0u16; (needed - 1) as usize];
            let mut small_cap = needed - 1;
            assert_eq!(
                bin_to_w(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                    small.as_mut_ptr(),
                    &mut small_cap,
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_MORE_DATA);
            assert_eq!(small_cap, needed);

            let mut wide_buf = vec![0u16; needed as usize];
            let mut actual_len = needed;
            assert_eq!(
                bin_to_w(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                    wide_buf.as_mut_ptr(),
                    &mut actual_len,
                ),
                1
            );
            // Actual write returns count EXCLUDING NUL terminator.
            assert_eq!(actual_len, needed - 1);
            assert_eq!(wide_buf[actual_len as usize], 0);
            assert!(!wide_buf[..actual_len as usize]
                .iter()
                .any(|&u| u == b'\r' as u16 || u == b'\n' as u16));

            // Decode W with cchString == 0 (NUL-terminated) and two-call size query
            let mut dec_len = 0u32;
            let mut skip = 99u32;
            let mut matched = 99u32;
            assert_eq!(
                str_to_w(
                    wide_buf.as_ptr(),
                    0,
                    CRYPT_STRING_BASE64ANY,
                    ptr::null_mut(),
                    &mut dec_len,
                    &mut skip,
                    &mut matched,
                ),
                1
            );
            assert_eq!(dec_len as usize, payload.len());
            assert_eq!(skip, 0);
            assert_eq!(matched, CRYPT_STRING_BASE64);

            let mut too_small = vec![0u8; payload.len() - 1];
            let mut too_small_cap = (payload.len() - 1) as u32;
            assert_eq!(
                str_to_w(
                    wide_buf.as_ptr(),
                    0,
                    CRYPT_STRING_BASE64,
                    too_small.as_mut_ptr(),
                    &mut too_small_cap,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_MORE_DATA);
            assert_eq!(too_small_cap as usize, payload.len());

            let mut decoded = vec![0u8; dec_len as usize];
            let mut dec_cap = dec_len;
            assert_eq!(
                str_to_w(
                    wide_buf.as_ptr(),
                    actual_len,
                    CRYPT_STRING_BASE64,
                    decoded.as_mut_ptr(),
                    &mut dec_cap,
                    &mut skip,
                    &mut matched,
                ),
                1
            );
            assert_eq!(decoded, payload);
            assert_eq!(matched, CRYPT_STRING_BASE64);
        }

        // 2. PEM header via CryptBinaryToStringA (with NOCR -> \n) and decode with leading prefix -> pdwSkip
        unsafe {
            let mut pem_len = 0u32;
            assert_eq!(
                bin_to_a(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64HEADER | CRYPT_STRING_NOCR,
                    ptr::null_mut(),
                    &mut pem_len,
                ),
                1
            );
            let mut pem_buf = vec![0u8; pem_len as usize];
            let mut pem_cap = pem_len;
            assert_eq!(
                bin_to_a(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64HEADER | CRYPT_STRING_NOCR,
                    pem_buf.as_mut_ptr(),
                    &mut pem_cap,
                ),
                1
            );
            let pem_str = std::str::from_utf8(&pem_buf[..pem_cap as usize]).unwrap();
            assert!(pem_str.starts_with("-----BEGIN CERTIFICATE-----\n"));
            assert!(!pem_str.contains("\r\n"));
            assert!(pem_str.ends_with("-----END CERTIFICATE-----\n"));

            let prefixed = format!("Comment line\n{pem_str}\0");
            let mut out = vec![0u8; payload.len()];
            let mut out_len = payload.len() as u32;
            let mut skip = 0u32;
            let mut matched = 99u32;
            assert_eq!(
                str_to_a(
                    prefixed.as_ptr(),
                    0,
                    CRYPT_STRING_BASE64ANY,
                    out.as_mut_ptr(),
                    &mut out_len,
                    &mut skip,
                    &mut matched,
                ),
                1
            );
            assert_eq!(out_len as usize, payload.len());
            assert_eq!(out, payload);
            assert_eq!(skip, "Comment line\n".len() as u32);
            assert_eq!(matched, CRYPT_STRING_BASE64HEADER);
        }
    }

    #[test]
    fn crypt32_hex_hexraw_hexascii_and_malformed_errors() {
        let bin_to_a: abi_fn!(fn(*const u8, u32, u32, *mut u8, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptBinaryToStringA").unwrap() as usize,
            )
        };
        let bin_to_w: abi_fn!(fn(*const u8, u32, u32, *mut u16, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptBinaryToStringW").unwrap() as usize,
            )
        };
        let str_to_a: abi_fn!(
            fn(*const u8, u32, u32, *mut u8, *mut u32, *mut u32, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptStringToBinaryA").unwrap() as usize,
            )
        };
        let str_to_w: abi_fn!(
            fn(*const u16, u32, u32, *mut u8, *mut u32, *mut u32, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptStringToBinaryW").unwrap() as usize,
            )
        };

        let sample = b"\x00\xDE\xAD\xBE\xEFMan!";

        unsafe {
            // CRYPT_STRING_HEX roundtrip
            let mut hex_cap = 0u32;
            assert_eq!(
                bin_to_w(
                    sample.as_ptr(),
                    sample.len() as u32,
                    CRYPT_STRING_HEX | CRYPT_STRING_NOCRLF,
                    ptr::null_mut(),
                    &mut hex_cap,
                ),
                1
            );
            let mut hex_w = vec![0u16; hex_cap as usize];
            let mut hex_len = hex_cap;
            assert_eq!(
                bin_to_w(
                    sample.as_ptr(),
                    sample.len() as u32,
                    CRYPT_STRING_HEX | CRYPT_STRING_NOCRLF,
                    hex_w.as_mut_ptr(),
                    &mut hex_len,
                ),
                1
            );
            assert_eq!(
                String::from_utf16_lossy(&hex_w[..hex_len as usize]),
                "00 de ad be ef 4d 61 6e 21"
            );
            let mut dec = vec![0u8; sample.len()];
            let mut dec_len = sample.len() as u32;
            let mut matched = 0u32;
            assert_eq!(
                str_to_w(
                    hex_w.as_ptr(),
                    0,
                    CRYPT_STRING_HEX,
                    dec.as_mut_ptr(),
                    &mut dec_len,
                    ptr::null_mut(),
                    &mut matched,
                ),
                1
            );
            assert_eq!(dec, sample);
            assert_eq!(matched, CRYPT_STRING_HEX);

            // CRYPT_STRING_HEXRAW via A and W (NOCRLF and default CRLF)
            let mut raw_cap = 0u32;
            assert_eq!(
                bin_to_a(
                    sample.as_ptr(),
                    sample.len() as u32,
                    CRYPT_STRING_HEXRAW | CRYPT_STRING_NOCRLF,
                    ptr::null_mut(),
                    &mut raw_cap,
                ),
                1
            );
            let mut raw_a = vec![0u8; raw_cap as usize];
            let mut raw_len = raw_cap;
            assert_eq!(
                bin_to_a(
                    sample.as_ptr(),
                    sample.len() as u32,
                    CRYPT_STRING_HEXRAW | CRYPT_STRING_NOCRLF,
                    raw_a.as_mut_ptr(),
                    &mut raw_len,
                ),
                1
            );
            assert_eq!(&raw_a[..raw_len as usize], b"00deadbeef4d616e21");

            let mut dec_raw = vec![0u8; sample.len()];
            let mut dec_raw_len = sample.len() as u32;
            assert_eq!(
                str_to_a(
                    raw_a.as_ptr(),
                    0,
                    CRYPT_STRING_HEXRAW,
                    dec_raw.as_mut_ptr(),
                    &mut dec_raw_len,
                    ptr::null_mut(),
                    &mut matched,
                ),
                1
            );
            assert_eq!(dec_raw, sample);
            assert_eq!(matched, CRYPT_STRING_HEXRAW);

            // CRYPT_STRING_HEXASCII roundtrip
            let mut ha_cap = 0u32;
            assert_eq!(
                bin_to_a(
                    sample.as_ptr(),
                    sample.len() as u32,
                    CRYPT_STRING_HEXASCII,
                    ptr::null_mut(),
                    &mut ha_cap,
                ),
                1
            );
            let mut ha_buf = vec![0u8; ha_cap as usize];
            let mut ha_len = ha_cap;
            assert_eq!(
                bin_to_a(
                    sample.as_ptr(),
                    sample.len() as u32,
                    CRYPT_STRING_HEXASCII,
                    ha_buf.as_mut_ptr(),
                    &mut ha_len,
                ),
                1
            );
            let mut dec_ha = vec![0u8; sample.len()];
            let mut dec_ha_len = sample.len() as u32;
            assert_eq!(
                str_to_a(
                    ha_buf.as_ptr(),
                    ha_len,
                    CRYPT_STRING_HEXASCII,
                    dec_ha.as_mut_ptr(),
                    &mut dec_ha_len,
                    ptr::null_mut(),
                    &mut matched,
                ),
                1
            );
            assert_eq!(dec_ha, sample);
            assert_eq!(matched, CRYPT_STRING_HEXASCII);

            // Malformed inputs -> ERROR_INVALID_DATA (13)
            for &(bad, flag) in &[
                (c"not!base64!".as_ptr().cast::<u8>(), CRYPT_STRING_BASE64),
                (c"TWFu".as_ptr().cast::<u8>(), CRYPT_STRING_BASE64HEADER),
                (
                    c"-----BEGIN CERTIFICATE-----\nTWFu\n".as_ptr().cast::<u8>(),
                    CRYPT_STRING_BASE64HEADER,
                ),
                (c"TW=u".as_ptr().cast::<u8>(), CRYPT_STRING_BASE64),
                (c"abc".as_ptr().cast::<u8>(), CRYPT_STRING_HEXRAW),
                (c"zzzz".as_ptr().cast::<u8>(), CRYPT_STRING_HEXRAW),
                (c"de ad g1".as_ptr().cast::<u8>(), CRYPT_STRING_HEX),
                (c"de ad  x".as_ptr().cast::<u8>(), CRYPT_STRING_HEXASCII),
                (c"de zz  xx".as_ptr().cast::<u8>(), CRYPT_STRING_HEXASCII),
                (c"de ad".as_ptr().cast::<u8>(), CRYPT_STRING_HEXASCII),
                (c"".as_ptr().cast::<u8>(), CRYPT_STRING_BASE64),
            ] {
                let mut cb = 0u32;
                assert_eq!(
                    str_to_a(
                        bad,
                        0,
                        flag,
                        ptr::null_mut(),
                        &mut cb,
                        ptr::null_mut(),
                        ptr::null_mut()
                    ),
                    0
                );
                assert_eq!(thread_last_error(), ERROR_INVALID_DATA);
            }

            // Non-ASCII UTF-16 input -> ERROR_INVALID_DATA (13)
            let non_ascii_w = [0x00E9u16, 0x0041, 0x0042, 0x0043, 0];
            let mut cb = 0u32;
            assert_eq!(
                str_to_w(
                    non_ascii_w.as_ptr(),
                    0,
                    CRYPT_STRING_BASE64,
                    ptr::null_mut(),
                    &mut cb,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_DATA);
        }
    }

    #[test]
    fn crypt32_offline_cert_chain_and_context_safety() {
        let get_chain: abi_fn!(
            fn(
                *mut c_void,
                *const c_void,
                *const c_void,
                *mut c_void,
                *const c_void,
                u32,
                *mut c_void,
                *mut *const c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertGetCertificateChain").unwrap() as usize,
            )
        };
        let free_chain: abi_fn!(fn(*const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertFreeCertificateChain").unwrap() as usize,
            )
        };
        let verify_policy: abi_fn!(
            fn(*const u8, *const c_void, *const c_void, *mut CertChainPolicyStatus) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertVerifyCertificateChainPolicy").unwrap()
                    as usize,
            )
        };
        let get_name_a: abi_fn!(fn(*const c_void, u32, u32, *mut c_void, *mut u8, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertGetNameStringA").unwrap() as usize,
            )
        };
        let get_name_w: abi_fn!(fn(*const c_void, u32, u32, *mut c_void, *mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertGetNameStringW").unwrap() as usize,
            )
        };
        let find_cert: abi_fn!(
            fn(*mut c_void, u32, u32, u32, *const c_void, *const c_void) -> *const c_void
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertFindCertificateInStore").unwrap()
                    as usize,
            )
        };
        let dup_cert: abi_fn!(fn(*const c_void) -> *const c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertDuplicateCertificateContext").unwrap()
                    as usize,
            )
        };
        let create_cert: abi_fn!(fn(u32, *const u8, u32) -> *const c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertCreateCertificateContext").unwrap()
                    as usize,
            )
        };
        let open_store_w: abi_fn!(fn(usize, *const u16) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertOpenSystemStoreW").unwrap() as usize,
            )
        };
        let close_store: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertCloseStore").unwrap() as usize,
            )
        };

        unsafe {
            // CertGetCertificateChain strictly offline -> zeroes ppChainContext, returns 0, CRYPT_E_NOT_FOUND
            let mut chain_ctx = 0xDEAD_BEEFusize as *const c_void;
            assert_eq!(
                get_chain(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    &mut chain_ctx,
                ),
                0
            );
            assert!(chain_ctx.is_null());
            assert_eq!(thread_last_error(), CRYPT_E_NOT_FOUND);

            // Safe no-op CertFreeCertificateChain -> 0
            assert_eq!(free_chain(ptr::null()), 0);
            assert_eq!(free_chain(0x1234_5678usize as *const c_void), 0);

            // CertVerifyCertificateChainPolicy null validation & untrusted root status
            let dummy_chain = [0u64; 4];
            let mut status = CertChainPolicyStatus {
                cbSize: size_of::<CertChainPolicyStatus>() as u32,
                dwError: 0,
                lChainIndex: -1,
                lElementIndex: -1,
                pvExtraPolicyStatus: ptr::null_mut(),
            };
            assert_eq!(
                verify_policy(
                    1usize as *const u8,
                    dummy_chain.as_ptr().cast(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(
                verify_policy(1usize as *const u8, ptr::null(), ptr::null(), &mut status),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(
                verify_policy(
                    4usize as *const u8, // CERT_CHAIN_POLICY_SSL
                    dummy_chain.as_ptr().cast(),
                    ptr::null(),
                    &mut status,
                ),
                1
            );
            assert_eq!(status.dwError, CERT_E_UNTRUSTEDROOT);
            assert_eq!(status.lChainIndex, 0);
            assert_eq!(status.lElementIndex, 0);

            // CertGetNameStringA/W
            let dummy_cert = [0u8; 64];
            assert_eq!(
                get_name_a(ptr::null(), 1, 0, ptr::null_mut(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(
                get_name_a(
                    dummy_cert.as_ptr().cast(),
                    1,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                1
            );
            let mut name_a = [0xAAu8; 8];
            assert_eq!(
                get_name_a(
                    dummy_cert.as_ptr().cast(),
                    1,
                    0,
                    ptr::null_mut(),
                    name_a.as_mut_ptr(),
                    8
                ),
                1
            );
            assert_eq!(name_a[0], 0);
            let mut name_w = [0xAAAAu16; 8];
            assert_eq!(
                get_name_w(
                    dummy_cert.as_ptr().cast(),
                    1,
                    0,
                    ptr::null_mut(),
                    name_w.as_mut_ptr(),
                    8
                ),
                1
            );
            assert_eq!(name_w[0], 0);

            // CertFindCertificateInStore on valid empty store & invalid store
            assert!(find_cert(ptr::null_mut(), 1, 0, 0, ptr::null(), ptr::null()).is_null());
            assert_eq!(thread_last_error(), ERROR_INVALID_HANDLE);
            let root_w = wide_z("ROOT");
            let store = open_store_w(0, root_w.as_ptr());
            assert!(!store.is_null());
            assert!(find_cert(store, 1, 0, 0, ptr::null(), ptr::null()).is_null());
            assert_eq!(thread_last_error(), CRYPT_E_NOT_FOUND);
            assert_eq!(close_store(store, 0), 1);

            // CertDuplicateCertificateContext & CertCreateCertificateContext
            assert!(dup_cert(ptr::null()).is_null());
            assert_eq!(
                dup_cert(dummy_cert.as_ptr().cast()),
                dummy_cert.as_ptr().cast()
            );
            let fake_der = [0x30u8, 0x03, 0x02, 0x01, 0x01];
            assert!(create_cert(1, fake_der.as_ptr(), fake_der.len() as u32).is_null());
            assert_eq!(thread_last_error(), ERROR_NOT_SUPPORTED);
            assert!(create_cert(1, ptr::null(), 0).is_null());
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
        }
    }
}
