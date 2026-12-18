//! Pure-Rust, strictly offline, sandboxed Win64 ABI HLE exports for `secur32.dll` and
//! `sspicli.dll` (`GetUserNameExA`/`W`, `GetComputerObjectNameA`/`W`,
//! `AcquireCredentialsHandleA`/`W`, `FreeCredentialsHandle`, `InitializeSecurityContextA`/`W`,
//! `DeleteSecurityContext`, `QueryContextAttributesA`/`W`, `EnumerateSecurityPackagesA`/`W`,
//! `QuerySecurityPackageInfoA`/`W`, `FreeContextBuffer`), built from public Windows SDK specs
//! with zero external crates, zero host credential/identity access, and zero host network access.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/secext/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sspi/

use super::{default_os_ext, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_SUCCESS};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const SECUR32_DLL: &str = "secur32.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const HANDLE_BASE: usize = 0x5343_0001;
const CRED_UPPER_TAG: usize = 0x5343_4352_0000_0000;
const CTXT_UPPER_TAG: usize = 0x5343_4354_0000_0000;
const MAX_PKG_NAME_UNITS: usize = 512;

/// `EXTENDED_NAME_FORMAT`: Unknown name type (`0`).
pub const NAME_UNKNOWN: u32 = 0;
/// `EXTENDED_NAME_FORMAT`: Fully qualified distinguished name (`1`).
pub const NAME_FULLY_QUALIFIED_DN: u32 = 1;
/// `EXTENDED_NAME_FORMAT`: SAM-compatible domain\user (`2`).
pub const NAME_SAM_COMPATIBLE: u32 = 2;
/// `EXTENDED_NAME_FORMAT`: Human-readable display name (`3`).
pub const NAME_DISPLAY: u32 = 3;
/// `EXTENDED_NAME_FORMAT`: Unique GUID identifier (`6`).
pub const NAME_UNIQUE_ID: u32 = 6;
/// `EXTENDED_NAME_FORMAT`: Canonical name (`7`).
pub const NAME_CANONICAL: u32 = 7;
/// `EXTENDED_NAME_FORMAT`: User principal name (`8`).
pub const NAME_USER_PRINCIPAL: u32 = 8;
/// `EXTENDED_NAME_FORMAT`: Extended canonical name (`9`).
pub const NAME_CANONICAL_EX: u32 = 9;
/// `EXTENDED_NAME_FORMAT`: Service principal name (`10`).
pub const NAME_SERVICE_PRINCIPAL: u32 = 10;
/// `EXTENDED_NAME_FORMAT`: DNS domain name (`12`).
pub const NAME_DNS_DOMAIN: u32 = 12;
/// `EXTENDED_NAME_FORMAT`: Given name (`13`).
pub const NAME_GIVEN_NAME: u32 = 13;
/// `EXTENDED_NAME_FORMAT`: Surname (`14`).
pub const NAME_SURNAME: u32 = 14;

/// SSPI status: success (`0`).
pub const SEC_E_OK: i32 = 0;
/// SSPI status: invalid handle (`0x80090301`).
pub const SEC_E_INVALID_HANDLE: i32 = 0x8009_0301u32 as i32;
/// SSPI status: unsupported function (`0x80090302`).
pub const SEC_E_UNSUPPORTED_FUNCTION: i32 = 0x8009_0302u32 as i32;
/// SSPI status: requested security package not found (`0x80090305`).
pub const SEC_E_SECPKG_NOT_FOUND: i32 = 0x8009_0305u32 as i32;
/// SSPI status: no credentials available (`0x8009030E`).
pub const SEC_E_NO_CREDENTIALS: i32 = 0x8009_030Eu32 as i32;

/// Deterministic privacy-safe sandbox user identity strings.
const SANDBOX_USER: &str = "AnotherLayerUser";
const SANDBOX_SAM_USER: &str = "ANOTHERLAYER\\AnotherLayerUser";
const SANDBOX_DOMAIN: &str = "anotherlayer.local";
const SANDBOX_UPN: &str = "AnotherLayerUser@anotherlayer.local";
const SANDBOX_DN: &str = "CN=AnotherLayerUser,CN=Users,DC=anotherlayer,DC=local";
const SANDBOX_UNIQUE_ID: &str = "{414e4f54-4845-524c-4159-455255534552}";
const SANDBOX_CANONICAL: &str = "anotherlayer.local/Users/AnotherLayerUser";
const SANDBOX_CANONICAL_EX: &str = "anotherlayer.local/Users\nAnotherLayerUser";
const SANDBOX_SPN: &str = "AnotherLayerUser/anotherlayer.local";
const SANDBOX_GIVEN_NAME: &str = "AnotherLayer";
const SANDBOX_SURNAME: &str = "User";

/// Deterministic privacy-safe sandbox computer account strings.
const SANDBOX_COMP_SAM: &str = "ANOTHERLAYER$";
const SANDBOX_COMP_DN: &str = "CN=ANOTHERLAYER,CN=Computers,DC=anotherlayer,DC=local";
const SANDBOX_COMP_UNIQUE_ID: &str = "{414e4f54-4845-524c-4159-4552484f5354}";
const SANDBOX_COMP_CANONICAL: &str = "anotherlayer.local/Computers/ANOTHERLAYER";
const SANDBOX_COMP_UPN: &str = "ANOTHERLAYER$@anotherlayer.local";
const SANDBOX_COMP_CANONICAL_EX: &str = "anotherlayer.local/Computers\nANOTHERLAYER";
const SANDBOX_COMP_SPN: &str = "HOST/anotherlayer.local";

/// C-ABI `SecHandle` (`CredHandle` / `CtxtHandle`) matching Win64 `sspi.h` (`16` bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SecHandle {
    pub dwLower: usize,
    pub dwUpper: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct CredEntry {
    package: String,
    principal: Option<String>,
    credential_use: u32,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct CtxtEntry {
    cred_lower: usize,
    target_name: Option<String>,
}

#[derive(Debug)]
struct Secur32Table {
    next_id: usize,
    credentials: BTreeMap<usize, CredEntry>,
    contexts: BTreeMap<usize, CtxtEntry>,
    context_buffers: BTreeMap<usize, Box<[u8]>>,
    lsa_buffers: BTreeMap<usize, Box<[u64]>>,
}

impl Default for Secur32Table {
    fn default() -> Self {
        Self {
            next_id: HANDLE_BASE,
            credentials: BTreeMap::new(),
            contexts: BTreeMap::new(),
            context_buffers: BTreeMap::new(),
            lsa_buffers: BTreeMap::new(),
        }
    }
}

impl Secur32Table {
    fn allocate_id(&mut self) -> Option<usize> {
        let id = self.next_id;
        self.next_id = self.next_id.checked_add(1)?;
        Some(id)
    }

    fn reset(&mut self) {
        self.next_id = HANDLE_BASE;
        self.credentials.clear();
        self.contexts.clear();
        self.context_buffers.clear();
        self.lsa_buffers.clear();
    }
}

/// Thread-safe, strictly offline, privacy-safe `secur32.dll` / `sspicli.dll` HLE state.
///
/// Tracks opaque `CredHandle` / `CtxtHandle` (`SecHandle`) entries and optional
/// `FreeContextBuffer` allocations in memory without touching host credentials or sockets.
#[derive(Debug)]
pub struct Secur32State {
    table: Mutex<Secur32Table>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for Secur32State {
    fn default() -> Self {
        Self::new()
    }
}

impl Secur32State {
    /// Creates an isolated, offline `secur32.dll` / `sspicli.dll` HLE state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            table: Mutex::new(Secur32Table::default()),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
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

    /// Detaches runtime-scoped hooks and resets tracked SSPI handles/buffers.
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

    /// Clears all tracked `CredHandle` / `CtxtHandle` entries and context buffers.
    pub fn reset(&self) {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset();
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
    }

    /// Returns the number of currently open `CredHandle` entries.
    #[must_use]
    pub fn open_cred_count(&self) -> usize {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .credentials
            .len()
    }

    /// Returns the number of currently open `CtxtHandle` entries.
    #[must_use]
    pub fn open_context_count(&self) -> usize {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contexts
            .len()
    }

    /// Returns the number of tracked `FreeContextBuffer` allocations.
    #[must_use]
    pub fn tracked_buffer_count(&self) -> usize {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .context_buffers
            .len()
    }

    /// Returns the most recent Win32 error recorded by this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    fn record_call(&self, symbol: &str, detail: String, status_code: i64) {
        let attached = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = attached.as_deref() {
            rec.record_hle_call(SECUR32_DLL, symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            fields.insert("status_code".to_owned(), TelemetryValue::I64(status_code));
            rec.emit_event(SubsystemDomain::Hle, "hle.secur32", None, detail, fields);
        }
    }

    fn fail_win32(&self, symbol: &str, err: u32, detail: String) -> u8 {
        self.set_last_error(err);
        self.record_call(symbol, detail, i64::from(err));
        0
    }

    fn succeed_win32(&self, symbol: &str, detail: String) -> u8 {
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(symbol, detail, i64::from(ERROR_SUCCESS));
        1
    }

    #[cfg(test)]
    fn insert_synthetic_context(&self, target_name: Option<&str>) -> SecHandle {
        let mut table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = table.allocate_id().expect("handle space");
        let handle = SecHandle {
            dwLower: id,
            dwUpper: CTXT_UPPER_TAG ^ id,
        };
        table.contexts.insert(
            id,
            CtxtEntry {
                cred_lower: 0,
                target_name: target_name.map(str::to_owned),
            },
        );
        handle
    }

    #[cfg(test)]
    fn alloc_tracked_buffer(&self, bytes: &[u8]) -> *mut c_void {
        let mut boxed = bytes.to_vec().into_boxed_slice();
        let addr = boxed.as_mut_ptr() as usize;
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .context_buffers
            .insert(addr, boxed);
        addr as *mut c_void
    }

    /// `GetUserNameExA` -> returns deterministic privacy-safe sandbox user identity.
    ///
    /// # Safety
    /// `lpn_size` must be a valid writable `u32` pointer, and when `lp_name_buffer` is non-null
    /// it must reference at least `*lpn_size` writable bytes.
    pub unsafe fn get_user_name_ex_a(
        &self,
        name_format: u32,
        lp_name_buffer: *mut u8,
        lpn_size: *mut u32,
    ) -> u8 {
        let Some(identity) = sandbox_user_identity(name_format) else {
            return self.fail_win32(
                "GetUserNameExA",
                ERROR_INVALID_PARAMETER,
                format!("GetUserNameExA(format={name_format}) -> ERROR_INVALID_PARAMETER"),
            );
        };
        // SAFETY: Helper validates `lpn_size` and `lp_name_buffer` before writing.
        unsafe { self.write_name_a("GetUserNameExA", identity, lp_name_buffer, lpn_size) }
    }

    /// `GetUserNameExW` -> returns deterministic privacy-safe sandbox user identity.
    ///
    /// # Safety
    /// `lpn_size` must be a valid writable `u32` pointer, and when `lp_name_buffer` is non-null
    /// it must reference at least `*lpn_size` writable `u16` units.
    pub unsafe fn get_user_name_ex_w(
        &self,
        name_format: u32,
        lp_name_buffer: *mut u16,
        lpn_size: *mut u32,
    ) -> u8 {
        let Some(identity) = sandbox_user_identity(name_format) else {
            return self.fail_win32(
                "GetUserNameExW",
                ERROR_INVALID_PARAMETER,
                format!("GetUserNameExW(format={name_format}) -> ERROR_INVALID_PARAMETER"),
            );
        };
        // SAFETY: Helper validates `lpn_size` and `lp_name_buffer` before writing.
        unsafe { self.write_name_w("GetUserNameExW", identity, lp_name_buffer, lpn_size) }
    }

    /// `GetComputerObjectNameA` -> returns deterministic privacy-safe sandbox computer name.
    ///
    /// # Safety
    /// `lpn_size` must be a valid writable `u32` pointer, and when `lp_name_buffer` is non-null
    /// it must reference at least `*lpn_size` writable bytes.
    pub unsafe fn get_computer_object_name_a(
        &self,
        name_format: u32,
        lp_name_buffer: *mut u8,
        lpn_size: *mut u32,
    ) -> u8 {
        let Some(identity) = sandbox_computer_identity(name_format) else {
            return self.fail_win32(
                "GetComputerObjectNameA",
                ERROR_INVALID_PARAMETER,
                format!("GetComputerObjectNameA(format={name_format}) -> ERROR_INVALID_PARAMETER"),
            );
        };
        // SAFETY: Helper validates `lpn_size` and `lp_name_buffer` before writing.
        unsafe { self.write_name_a("GetComputerObjectNameA", identity, lp_name_buffer, lpn_size) }
    }

    /// `GetComputerObjectNameW` -> returns deterministic privacy-safe sandbox computer name.
    ///
    /// # Safety
    /// `lpn_size` must be a valid writable `u32` pointer, and when `lp_name_buffer` is non-null
    /// it must reference at least `*lpn_size` writable `u16` units.
    pub unsafe fn get_computer_object_name_w(
        &self,
        name_format: u32,
        lp_name_buffer: *mut u16,
        lpn_size: *mut u32,
    ) -> u8 {
        let Some(identity) = sandbox_computer_identity(name_format) else {
            return self.fail_win32(
                "GetComputerObjectNameW",
                ERROR_INVALID_PARAMETER,
                format!("GetComputerObjectNameW(format={name_format}) -> ERROR_INVALID_PARAMETER"),
            );
        };
        // SAFETY: Helper validates `lpn_size` and `lp_name_buffer` before writing.
        unsafe { self.write_name_w("GetComputerObjectNameW", identity, lp_name_buffer, lpn_size) }
    }

    unsafe fn write_name_a(
        &self,
        symbol: &str,
        value: &str,
        lp_name_buffer: *mut u8,
        lpn_size: *mut u32,
    ) -> u8 {
        let bytes = value.as_bytes();
        let len_no_nul = bytes.len() as u32;
        let required_with_nul = (bytes.len() + 1) as u32;

        if !is_valid_guest_ptr(lpn_size) {
            return self.fail_win32(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid lpnSize pointer"),
            );
        }
        // SAFETY: `lpn_size` passed `is_valid_guest_ptr`.
        let capacity = unsafe { ptr::read_unaligned(lpn_size) };

        if lp_name_buffer.is_null() {
            if capacity < required_with_nul {
                // SAFETY: `lpn_size` passed `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(lpn_size, required_with_nul) };
                return self.fail_win32(
                    symbol,
                    ERROR_MORE_DATA,
                    format!("{symbol} size query -> ERROR_MORE_DATA({required_with_nul})"),
                );
            }
            return self.fail_win32(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} null output buffer with non-zero size"),
            );
        }
        if !is_valid_guest_ptr(lp_name_buffer) {
            return self.fail_win32(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid output buffer pointer"),
            );
        }
        if capacity < required_with_nul {
            // SAFETY: `lpn_size` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpn_size, required_with_nul) };
            return self.fail_win32(
                symbol,
                ERROR_MORE_DATA,
                format!("{symbol} buffer too small ({capacity} < {required_with_nul})"),
            );
        }

        // SAFETY: `lp_name_buffer` passed `is_valid_guest_ptr` and `capacity >= required_with_nul`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), lp_name_buffer, bytes.len());
            ptr::write_unaligned(lp_name_buffer.add(bytes.len()), 0);
            ptr::write_unaligned(lpn_size, len_no_nul);
        }
        self.succeed_win32(symbol, format!("{symbol} -> {value:?} (len={len_no_nul})"))
    }

    unsafe fn write_name_w(
        &self,
        symbol: &str,
        value: &str,
        lp_name_buffer: *mut u16,
        lpn_size: *mut u32,
    ) -> u8 {
        let units: Vec<u16> = value.encode_utf16().collect();
        let len_no_nul = units.len() as u32;
        let required_with_nul = (units.len() + 1) as u32;

        if !is_valid_guest_ptr(lpn_size) {
            return self.fail_win32(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid lpnSize pointer"),
            );
        }
        // SAFETY: `lpn_size` passed `is_valid_guest_ptr`.
        let capacity = unsafe { ptr::read_unaligned(lpn_size) };

        if lp_name_buffer.is_null() {
            if capacity < required_with_nul {
                // SAFETY: `lpn_size` passed `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(lpn_size, required_with_nul) };
                return self.fail_win32(
                    symbol,
                    ERROR_MORE_DATA,
                    format!("{symbol} size query -> ERROR_MORE_DATA({required_with_nul})"),
                );
            }
            return self.fail_win32(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} null output buffer with non-zero size"),
            );
        }
        if !is_valid_guest_ptr(lp_name_buffer) {
            return self.fail_win32(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid output buffer pointer"),
            );
        }
        if capacity < required_with_nul {
            // SAFETY: `lpn_size` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpn_size, required_with_nul) };
            return self.fail_win32(
                symbol,
                ERROR_MORE_DATA,
                format!("{symbol} buffer too small ({capacity} < {required_with_nul})"),
            );
        }

        for (i, &u) in units.iter().enumerate() {
            // SAFETY: `lp_name_buffer` passed `is_valid_guest_ptr` and `capacity >= required_with_nul`.
            unsafe { ptr::write_unaligned(lp_name_buffer.add(i), u) };
        }
        // SAFETY: Write trailing NUL unit and output character length excluding NUL.
        unsafe {
            ptr::write_unaligned(lp_name_buffer.add(units.len()), 0);
            ptr::write_unaligned(lpn_size, len_no_nul);
        }
        self.succeed_win32(symbol, format!("{symbol} -> {value:?} (len={len_no_nul})"))
    }

    /// `AcquireCredentialsHandleA` -> allocates an offline sandbox `CredHandle` for supported SSPI packages.
    ///
    /// # Safety
    /// Non-null pointers must reference valid guest memory matching `AcquireCredentialsHandleA`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn acquire_credentials_handle_a(
        &self,
        psz_principal: *const u8,
        psz_package: *const u8,
        f_credential_use: u32,
        _pv_logon_id: *const c_void,
        _p_auth_data: *const c_void,
        _p_get_key_fn: *const c_void,
        _pv_get_key_argument: *const c_void,
        ph_credential: *mut SecHandle,
        pts_expiry: *mut i64,
    ) -> i32 {
        // SAFETY: `acquire_credentials_impl` validates all pointers before dereferencing.
        unsafe {
            self.acquire_credentials_impl(
                "AcquireCredentialsHandleA",
                psz_principal,
                psz_package,
                f_credential_use,
                ph_credential,
                pts_expiry,
            )
        }
    }

    /// `AcquireCredentialsHandleW` -> allocates an offline sandbox `CredHandle` for supported SSPI packages.
    ///
    /// # Safety
    /// Non-null pointers must reference valid guest memory matching `AcquireCredentialsHandleW`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn acquire_credentials_handle_w(
        &self,
        psz_principal: *const u16,
        psz_package: *const u16,
        f_credential_use: u32,
        _pv_logon_id: *const c_void,
        _p_auth_data: *const c_void,
        _p_get_key_fn: *const c_void,
        _pv_get_key_argument: *const c_void,
        ph_credential: *mut SecHandle,
        pts_expiry: *mut i64,
    ) -> i32 {
        // SAFETY: `acquire_credentials_impl` validates all pointers before dereferencing.
        unsafe {
            self.acquire_credentials_impl(
                "AcquireCredentialsHandleW",
                psz_principal,
                psz_package,
                f_credential_use,
                ph_credential,
                pts_expiry,
            )
        }
    }

    unsafe fn acquire_credentials_impl<T: CharUnit>(
        &self,
        symbol: &str,
        psz_principal: *const T,
        psz_package: *const T,
        f_credential_use: u32,
        ph_credential: *mut SecHandle,
        pts_expiry: *mut i64,
    ) -> i32 {
        if !is_valid_guest_ptr(ph_credential) {
            self.record_call(
                symbol,
                format!("{symbol} invalid phCredential -> SEC_E_INVALID_HANDLE"),
                i64::from(SEC_E_INVALID_HANDLE),
            );
            return SEC_E_INVALID_HANDLE;
        }
        // SAFETY: Helper validates null and `MIN_VALID_GUEST_PTR`.
        let Ok(principal) = (unsafe { read_optional_str(psz_principal, MAX_PKG_NAME_UNITS) })
        else {
            self.record_call(
                symbol,
                format!("{symbol} invalid principal pointer -> SEC_E_SECPKG_NOT_FOUND"),
                i64::from(SEC_E_SECPKG_NOT_FOUND),
            );
            return SEC_E_SECPKG_NOT_FOUND;
        };
        // SAFETY: Helper validates `MIN_VALID_GUEST_PTR` before reading.
        let Some(package) = (unsafe { read_required_str(psz_package, MAX_PKG_NAME_UNITS) }) else {
            self.record_call(
                symbol,
                format!("{symbol} null/invalid package -> SEC_E_SECPKG_NOT_FOUND"),
                i64::from(SEC_E_SECPKG_NOT_FOUND),
            );
            return SEC_E_SECPKG_NOT_FOUND;
        };

        if !is_supported_package(&package) {
            self.record_call(
                symbol,
                format!("{symbol}(package={package:?}) -> SEC_E_SECPKG_NOT_FOUND"),
                i64::from(SEC_E_SECPKG_NOT_FOUND),
            );
            return SEC_E_SECPKG_NOT_FOUND;
        }

        let mut table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(id) = table.allocate_id() else {
            self.record_call(
                symbol,
                format!("{symbol} handle space exhausted -> SEC_E_INVALID_HANDLE"),
                i64::from(SEC_E_INVALID_HANDLE),
            );
            return SEC_E_INVALID_HANDLE;
        };
        let handle = SecHandle {
            dwLower: id,
            dwUpper: CRED_UPPER_TAG ^ id,
        };
        table.credentials.insert(
            id,
            CredEntry {
                package: package.clone(),
                principal,
                credential_use: f_credential_use,
            },
        );
        drop(table);

        // SAFETY: `ph_credential` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(ph_credential, handle) };
        if is_valid_guest_ptr(pts_expiry) {
            // SAFETY: `pts_expiry` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pts_expiry, i64::MAX) };
        }

        self.record_call(
            symbol,
            format!("{symbol}(package={package:?}, use={f_credential_use}) -> SEC_E_OK(0x{id:x})"),
            i64::from(SEC_E_OK),
        );
        SEC_E_OK
    }

    /// `FreeCredentialsHandle` -> frees a valid `CredHandle` or returns `SEC_E_INVALID_HANDLE`.
    ///
    /// # Safety
    /// `ph_credential` must point to a readable `SecHandle` when non-null.
    pub unsafe fn free_credentials_handle(&self, ph_credential: *const SecHandle) -> i32 {
        if !is_valid_guest_ptr(ph_credential) {
            self.record_call(
                "FreeCredentialsHandle",
                "FreeCredentialsHandle(invalid ptr) -> SEC_E_INVALID_HANDLE".to_owned(),
                i64::from(SEC_E_INVALID_HANDLE),
            );
            return SEC_E_INVALID_HANDLE;
        }
        // SAFETY: `ph_credential` passed `is_valid_guest_ptr`.
        let handle = unsafe { ptr::read_unaligned(ph_credential) };
        let expected_upper = CRED_UPPER_TAG ^ handle.dwLower;
        let removed = if handle.dwUpper == expected_upper {
            self.table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .credentials
                .remove(&handle.dwLower)
                .is_some()
        } else {
            false
        };

        if removed {
            self.record_call(
                "FreeCredentialsHandle",
                format!("FreeCredentialsHandle(0x{:x}) -> SEC_E_OK", handle.dwLower),
                i64::from(SEC_E_OK),
            );
            SEC_E_OK
        } else {
            self.record_call(
                "FreeCredentialsHandle",
                format!(
                    "FreeCredentialsHandle(0x{:x}) -> SEC_E_INVALID_HANDLE",
                    handle.dwLower
                ),
                i64::from(SEC_E_INVALID_HANDLE),
            );
            SEC_E_INVALID_HANDLE
        }
    }

    /// `InitializeSecurityContextA` -> strictly offline; validates handles and returns
    /// `SEC_E_UNSUPPORTED_FUNCTION` or `SEC_E_NO_CREDENTIALS` without touching host TLS/sockets.
    ///
    /// # Safety
    /// Non-null handle/output pointers must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn initialize_security_context_a(
        &self,
        ph_credential: *const SecHandle,
        ph_context: *const SecHandle,
        psz_target_name: *const u8,
        f_context_req: u32,
        reserved1: u32,
        target_data_rep: u32,
        p_input: *const c_void,
        reserved2: u32,
        ph_new_context: *mut SecHandle,
        p_output: *mut c_void,
        pf_context_attr: *mut u32,
        pts_expiry: *mut i64,
    ) -> i32 {
        // SAFETY: `initialize_security_context_impl` validates all pointers before access.
        unsafe {
            self.initialize_security_context_impl(
                "InitializeSecurityContextA",
                ph_credential,
                ph_context,
                psz_target_name,
                f_context_req,
                reserved1,
                target_data_rep,
                p_input,
                reserved2,
                ph_new_context,
                p_output,
                pf_context_attr,
                pts_expiry,
            )
        }
    }

    /// `InitializeSecurityContextW` -> strictly offline; validates handles and returns
    /// `SEC_E_UNSUPPORTED_FUNCTION` or `SEC_E_NO_CREDENTIALS` without touching host TLS/sockets.
    ///
    /// # Safety
    /// Non-null handle/output pointers must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn initialize_security_context_w(
        &self,
        ph_credential: *const SecHandle,
        ph_context: *const SecHandle,
        psz_target_name: *const u16,
        f_context_req: u32,
        reserved1: u32,
        target_data_rep: u32,
        p_input: *const c_void,
        reserved2: u32,
        ph_new_context: *mut SecHandle,
        p_output: *mut c_void,
        pf_context_attr: *mut u32,
        pts_expiry: *mut i64,
    ) -> i32 {
        // SAFETY: `initialize_security_context_impl` validates all pointers before access.
        unsafe {
            self.initialize_security_context_impl(
                "InitializeSecurityContextW",
                ph_credential,
                ph_context,
                psz_target_name,
                f_context_req,
                reserved1,
                target_data_rep,
                p_input,
                reserved2,
                ph_new_context,
                p_output,
                pf_context_attr,
                pts_expiry,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn initialize_security_context_impl<T: CharUnit>(
        &self,
        symbol: &str,
        ph_credential: *const SecHandle,
        ph_context: *const SecHandle,
        psz_target_name: *const T,
        _f_context_req: u32,
        _reserved1: u32,
        _target_data_rep: u32,
        _p_input: *const c_void,
        _reserved2: u32,
        _ph_new_context: *mut SecHandle,
        _p_output: *mut c_void,
        pf_context_attr: *mut u32,
        _pts_expiry: *mut i64,
    ) -> i32 {
        if is_valid_guest_ptr(pf_context_attr) {
            // SAFETY: `pf_context_attr` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pf_context_attr, 0) };
        }

        if !ph_context.is_null() {
            if !is_valid_guest_ptr(ph_context) {
                self.record_call(
                    symbol,
                    format!("{symbol} invalid context pointer -> SEC_E_INVALID_HANDLE"),
                    i64::from(SEC_E_INVALID_HANDLE),
                );
                return SEC_E_INVALID_HANDLE;
            }
            // SAFETY: `ph_context` passed `is_valid_guest_ptr`.
            let ctxt = unsafe { ptr::read_unaligned(ph_context) };
            let valid_ctxt = ctxt.dwUpper == (CTXT_UPPER_TAG ^ ctxt.dwLower)
                && self
                    .table
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .contexts
                    .contains_key(&ctxt.dwLower);
            if !valid_ctxt {
                self.record_call(
                    symbol,
                    format!(
                        "{symbol} unknown context 0x{:x} -> SEC_E_INVALID_HANDLE",
                        ctxt.dwLower
                    ),
                    i64::from(SEC_E_INVALID_HANDLE),
                );
                return SEC_E_INVALID_HANDLE;
            }
        }

        if ph_credential.is_null() {
            if ph_context.is_null() {
                self.record_call(
                    symbol,
                    format!("{symbol}(phCredential=NULL) -> SEC_E_NO_CREDENTIALS"),
                    i64::from(SEC_E_NO_CREDENTIALS),
                );
                return SEC_E_NO_CREDENTIALS;
            }
        } else {
            if !is_valid_guest_ptr(ph_credential) {
                self.record_call(
                    symbol,
                    format!("{symbol} invalid cred pointer -> SEC_E_INVALID_HANDLE"),
                    i64::from(SEC_E_INVALID_HANDLE),
                );
                return SEC_E_INVALID_HANDLE;
            }
            // SAFETY: `ph_credential` passed `is_valid_guest_ptr`.
            let cred = unsafe { ptr::read_unaligned(ph_credential) };
            let valid_cred = cred.dwUpper == (CRED_UPPER_TAG ^ cred.dwLower)
                && self
                    .table
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .credentials
                    .contains_key(&cred.dwLower);
            if !valid_cred {
                self.record_call(
                    symbol,
                    format!(
                        "{symbol} unknown cred 0x{:x} -> SEC_E_INVALID_HANDLE",
                        cred.dwLower
                    ),
                    i64::from(SEC_E_INVALID_HANDLE),
                );
                return SEC_E_INVALID_HANDLE;
            }
        }

        // SAFETY: Helper validates null and `MIN_VALID_GUEST_PTR`.
        let target = unsafe { read_optional_str(psz_target_name, MAX_PKG_NAME_UNITS) }
            .ok()
            .flatten();
        let target_desc = target.as_deref().unwrap_or("<none>");
        self.record_call(
            symbol,
            format!("{symbol}(target={target_desc:?}) offline -> SEC_E_UNSUPPORTED_FUNCTION"),
            i64::from(SEC_E_UNSUPPORTED_FUNCTION),
        );
        SEC_E_UNSUPPORTED_FUNCTION
    }

    /// `DeleteSecurityContext` -> frees a valid `CtxtHandle` or returns `SEC_E_INVALID_HANDLE`.
    ///
    /// # Safety
    /// `ph_context` must point to a readable `SecHandle` when non-null.
    pub unsafe fn delete_security_context(&self, ph_context: *const SecHandle) -> i32 {
        if !is_valid_guest_ptr(ph_context) {
            self.record_call(
                "DeleteSecurityContext",
                "DeleteSecurityContext(invalid ptr) -> SEC_E_INVALID_HANDLE".to_owned(),
                i64::from(SEC_E_INVALID_HANDLE),
            );
            return SEC_E_INVALID_HANDLE;
        }
        // SAFETY: `ph_context` passed `is_valid_guest_ptr`.
        let handle = unsafe { ptr::read_unaligned(ph_context) };
        let expected_upper = CTXT_UPPER_TAG ^ handle.dwLower;
        let removed = if handle.dwUpper == expected_upper {
            self.table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contexts
                .remove(&handle.dwLower)
                .is_some()
        } else {
            false
        };

        if removed {
            self.record_call(
                "DeleteSecurityContext",
                format!("DeleteSecurityContext(0x{:x}) -> SEC_E_OK", handle.dwLower),
                i64::from(SEC_E_OK),
            );
            SEC_E_OK
        } else {
            self.record_call(
                "DeleteSecurityContext",
                format!(
                    "DeleteSecurityContext(0x{:x}) -> SEC_E_INVALID_HANDLE",
                    handle.dwLower
                ),
                i64::from(SEC_E_INVALID_HANDLE),
            );
            SEC_E_INVALID_HANDLE
        }
    }

    /// `QueryContextAttributesA` -> returns `SEC_E_INVALID_HANDLE` cleanly.
    pub fn query_context_attributes_a(
        &self,
        _ph_context: *const SecHandle,
        ul_attribute: u32,
        _p_buffer: *mut c_void,
    ) -> i32 {
        self.record_call(
            "QueryContextAttributesA",
            format!("QueryContextAttributesA(attr={ul_attribute}) -> SEC_E_INVALID_HANDLE"),
            i64::from(SEC_E_INVALID_HANDLE),
        );
        SEC_E_INVALID_HANDLE
    }

    /// `QueryContextAttributesW` -> returns `SEC_E_INVALID_HANDLE` cleanly.
    pub fn query_context_attributes_w(
        &self,
        _ph_context: *const SecHandle,
        ul_attribute: u32,
        _p_buffer: *mut c_void,
    ) -> i32 {
        self.record_call(
            "QueryContextAttributesW",
            format!("QueryContextAttributesW(attr={ul_attribute}) -> SEC_E_INVALID_HANDLE"),
            i64::from(SEC_E_INVALID_HANDLE),
        );
        SEC_E_INVALID_HANDLE
    }

    /// `EnumerateSecurityPackagesA` -> writes `0` packages and `NULL` if non-null, returns `SEC_E_OK`.
    ///
    /// # Safety
    /// Non-null output pointers must reference writable guest memory.
    pub unsafe fn enumerate_security_packages_a(
        &self,
        pc_packages: *mut u32,
        pp_package_info: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Helper validates pointers before writing.
        unsafe {
            self.enumerate_security_packages_impl(
                "EnumerateSecurityPackagesA",
                pc_packages,
                pp_package_info,
            )
        }
    }

    /// `EnumerateSecurityPackagesW` -> writes `0` packages and `NULL` if non-null, returns `SEC_E_OK`.
    ///
    /// # Safety
    /// Non-null output pointers must reference writable guest memory.
    pub unsafe fn enumerate_security_packages_w(
        &self,
        pc_packages: *mut u32,
        pp_package_info: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Helper validates pointers before writing.
        unsafe {
            self.enumerate_security_packages_impl(
                "EnumerateSecurityPackagesW",
                pc_packages,
                pp_package_info,
            )
        }
    }

    unsafe fn enumerate_security_packages_impl(
        &self,
        symbol: &str,
        pc_packages: *mut u32,
        pp_package_info: *mut *mut c_void,
    ) -> i32 {
        if is_valid_guest_ptr(pc_packages) {
            // SAFETY: `pc_packages` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pc_packages, 0) };
        }
        if is_valid_guest_ptr(pp_package_info) {
            // SAFETY: `pp_package_info` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pp_package_info, ptr::null_mut()) };
        }
        self.record_call(
            symbol,
            format!("{symbol}() -> 0 packages, SEC_E_OK"),
            i64::from(SEC_E_OK),
        );
        SEC_E_OK
    }

    /// `QuerySecurityPackageInfoA` -> writes `NULL` if non-null and returns `SEC_E_SECPKG_NOT_FOUND`.
    ///
    /// # Safety
    /// When non-null, `pp_package_info` must point to writable pointer-sized guest memory.
    pub unsafe fn query_security_package_info_a(
        &self,
        psz_package_name: *const u8,
        pp_package_info: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Helper validates pointers before reading/writing.
        unsafe {
            self.query_security_package_info_impl(
                "QuerySecurityPackageInfoA",
                psz_package_name,
                pp_package_info,
            )
        }
    }

    /// `QuerySecurityPackageInfoW` -> writes `NULL` if non-null and returns `SEC_E_SECPKG_NOT_FOUND`.
    ///
    /// # Safety
    /// When non-null, `pp_package_info` must point to writable pointer-sized guest memory.
    pub unsafe fn query_security_package_info_w(
        &self,
        psz_package_name: *const u16,
        pp_package_info: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Helper validates pointers before reading/writing.
        unsafe {
            self.query_security_package_info_impl(
                "QuerySecurityPackageInfoW",
                psz_package_name,
                pp_package_info,
            )
        }
    }

    unsafe fn query_security_package_info_impl<T: CharUnit>(
        &self,
        symbol: &str,
        psz_package_name: *const T,
        pp_package_info: *mut *mut c_void,
    ) -> i32 {
        if is_valid_guest_ptr(pp_package_info) {
            // SAFETY: `pp_package_info` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pp_package_info, ptr::null_mut()) };
        }
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR`.
        let pkg = unsafe { read_optional_str(psz_package_name, MAX_PKG_NAME_UNITS) }
            .ok()
            .flatten();
        let pkg_desc = pkg.as_deref().unwrap_or("<none>");
        self.record_call(
            symbol,
            format!("{symbol}({pkg_desc:?}) -> SEC_E_SECPKG_NOT_FOUND"),
            i64::from(SEC_E_SECPKG_NOT_FOUND),
        );
        SEC_E_SECPKG_NOT_FOUND
    }

    /// `FreeContextBuffer` -> frees any tracked context buffer and returns `SEC_E_OK`.
    pub fn free_context_buffer(&self, pv_context_buffer: *mut c_void) -> i32 {
        let addr = pv_context_buffer as usize;
        let freed = if addr != 0 {
            self.table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .context_buffers
                .remove(&addr)
                .is_some()
        } else {
            false
        };
        self.record_call(
            "FreeContextBuffer",
            format!("FreeContextBuffer(0x{addr:x}, tracked={freed}) -> SEC_E_OK"),
            i64::from(SEC_E_OK),
        );
        SEC_E_OK
    }

    fn is_tracked_context(&self, ph_context: *const SecHandle) -> bool {
        if !is_valid_guest_ptr(ph_context) {
            return false;
        }
        // SAFETY: `ph_context` passed `is_valid_guest_ptr`.
        let handle = unsafe { ptr::read_unaligned(ph_context) };
        if handle.dwUpper != (CTXT_UPPER_TAG ^ handle.dwLower) {
            return false;
        }
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contexts
            .contains_key(&handle.dwLower)
    }

    /// `AcceptSecurityContext` (offline SSPI -> `SEC_E_UNSUPPORTED_FUNCTION` or `SEC_E_INVALID_HANDLE`).
    ///
    /// # Safety
    /// Non-null output pointers must point to writable guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn accept_security_context(
        &self,
        ph_credential: *const SecHandle,
        _ph_context: *const SecHandle,
        _p_input: *const c_void,
        _f_context_req: u32,
        _target_data_rep: u32,
        _ph_new_context: *mut SecHandle,
        _p_output: *mut c_void,
        pf_context_attr: *mut u32,
        pts_expiry: *mut i64,
    ) -> i32 {
        if is_valid_guest_ptr(pf_context_attr) {
            // SAFETY: `pf_context_attr` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pf_context_attr, 0) };
        }
        if is_valid_guest_ptr(pts_expiry) {
            // SAFETY: `pts_expiry` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pts_expiry, 0) };
        }
        let code = if !is_valid_guest_ptr(ph_credential) {
            SEC_E_INVALID_HANDLE
        } else {
            SEC_E_UNSUPPORTED_FUNCTION
        };
        self.record_call(
            "AcceptSecurityContext",
            format!("AcceptSecurityContext (offline) -> 0x{code:08x}"),
            i64::from(code),
        );
        code
    }

    /// `EncryptMessage` (offline SSPI).
    pub fn encrypt_message(
        &self,
        ph_context: *const SecHandle,
        _f_qop: u32,
        p_message: *mut c_void,
        _message_seq_no: u32,
    ) -> i32 {
        let code = if !self.is_tracked_context(ph_context) || !is_valid_guest_ptr(p_message) {
            SEC_E_INVALID_HANDLE
        } else {
            SEC_E_UNSUPPORTED_FUNCTION
        };
        self.record_call(
            "EncryptMessage",
            format!("EncryptMessage (offline) -> 0x{code:08x}"),
            i64::from(code),
        );
        code
    }

    /// `DecryptMessage` (offline SSPI).
    ///
    /// # Safety
    /// Non-null `pf_qop` must point to writable guest memory.
    pub unsafe fn decrypt_message(
        &self,
        ph_context: *const SecHandle,
        p_message: *mut c_void,
        _message_seq_no: u32,
        pf_qop: *mut u32,
    ) -> i32 {
        if is_valid_guest_ptr(pf_qop) {
            // SAFETY: `pf_qop` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pf_qop, 0) };
        }
        let code = if !self.is_tracked_context(ph_context) || !is_valid_guest_ptr(p_message) {
            SEC_E_INVALID_HANDLE
        } else {
            SEC_E_UNSUPPORTED_FUNCTION
        };
        self.record_call(
            "DecryptMessage",
            format!("DecryptMessage (offline) -> 0x{code:08x}"),
            i64::from(code),
        );
        code
    }

    /// `CompleteAuthToken` -> validates `SecHandle` and returns `SEC_E_OK` or `SEC_E_INVALID_HANDLE`.
    pub fn complete_auth_token(&self, ph_context: *const SecHandle, p_token: *const c_void) -> i32 {
        let code = if !self.is_tracked_context(ph_context) || !is_valid_guest_ptr(p_token) {
            SEC_E_INVALID_HANDLE
        } else {
            SEC_E_OK
        };
        self.record_call(
            "CompleteAuthToken",
            format!("CompleteAuthToken -> 0x{code:08x}"),
            i64::from(code),
        );
        code
    }

    /// `LsaEnumerateLogonSessions` -> returns one deterministic synthetic sandbox session LUID.
    ///
    /// # Safety
    /// `count_out` and `sessions_out` must point to writable guest memory.
    pub unsafe fn lsa_enumerate_logon_sessions(
        &self,
        count_out: *mut u32,
        sessions_out: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(count_out) || !is_valid_guest_ptr(sessions_out) {
            self.record_call(
                "LsaEnumerateLogonSessions",
                "LsaEnumerateLogonSessions invalid ptr -> STATUS_INVALID_PARAMETER".to_owned(),
                i64::from(0xC000_000Du32 as i32),
            );
            return 0xC000_000Du32 as i32;
        }
        // One LUID = { LowPart: 0x3E7, HighPart: 0 } packed into one u64.
        let mut buf = vec![0x0000_0000_0000_03E7u64].into_boxed_slice();
        let ptr_val = buf.as_mut_ptr().cast::<c_void>();
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .lsa_buffers
            .insert(ptr_val as usize, buf);
        // SAFETY: Output pointers validated above.
        unsafe {
            ptr::write_unaligned(count_out, 1);
            ptr::write_unaligned(sessions_out, ptr_val);
        }
        self.record_call(
            "LsaEnumerateLogonSessions",
            "LsaEnumerateLogonSessions -> 1 synthetic session".to_owned(),
            0,
        );
        0
    }

    /// `LsaGetLogonSessionData` -> returns deterministic synthetic `SECURITY_LOGON_SESSION_DATA`.
    ///
    /// # Safety
    /// `logon_id` and `pp_data` must point to valid guest memory.
    pub unsafe fn lsa_get_logon_session_data(
        &self,
        logon_id: *const u64,
        pp_data: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(pp_data) {
            return 0xC000_000Du32 as i32;
        }
        // SAFETY: `pp_data` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(pp_data, ptr::null_mut()) };
        if !is_valid_guest_ptr(logon_id) {
            return 0xC000_000Du32 as i32;
        }
        // SAFETY: `logon_id` passed `is_valid_guest_ptr`.
        let luid_raw = unsafe { ptr::read_unaligned(logon_id) };

        // SECURITY_LOGON_SESSION_DATA is 160 bytes (20 u64s). Append strings + 12-byte SID after it.
        const HEADER_BYTES: usize = 160;
        let user_u16: Vec<u16> = SANDBOX_USER
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let dom_u16: Vec<u16> = "ANOTHERLAYER"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let pkg_u16: Vec<u16> = "Negotiate"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let dns_u16: Vec<u16> = SANDBOX_DOMAIN
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let upn_u16: Vec<u16> = SANDBOX_UPN
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let sid_bytes: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0]; // S-1-5-18

        let total_bytes = HEADER_BYTES
            + (user_u16.len() + dom_u16.len() + pkg_u16.len() + dns_u16.len() + upn_u16.len()) * 2
            + sid_bytes.len();
        let u64_len = total_bytes.div_ceil(8);
        let mut buf = vec![0u64; u64_len].into_boxed_slice();
        let base = buf.as_mut_ptr().cast::<u8>();
        let mut cursor = HEADER_BYTES;

        let mut push_wstr = |units: &[u16]| -> (u16, u16, usize) {
            let byte_len = (units.len() - 1) * 2;
            let max_len = units.len() * 2;
            let dst = unsafe { base.add(cursor) };
            // SAFETY: `buf` has enough capacity for all strings and trailing SID.
            unsafe { ptr::copy_nonoverlapping(units.as_ptr().cast::<u8>(), dst, max_len) };
            cursor += max_len;
            (byte_len as u16, max_len as u16, dst as usize)
        };

        let (u_len, u_max, u_ptr) = push_wstr(&user_u16);
        let (d_len, d_max, d_ptr) = push_wstr(&dom_u16);
        let (p_len, p_max, p_ptr) = push_wstr(&pkg_u16);
        let (dns_len, dns_max, dns_ptr) = push_wstr(&dns_u16);
        let (upn_len, upn_max, upn_ptr) = push_wstr(&upn_u16);
        let sid_ptr = unsafe { base.add(cursor) };
        unsafe { ptr::copy_nonoverlapping(sid_bytes.as_ptr(), sid_ptr, sid_bytes.len()) };

        // SAFETY: Writing fields within 160-byte SECURITY_LOGON_SESSION_DATA header.
        unsafe {
            ptr::write_unaligned(base.cast::<u32>(), HEADER_BYTES as u32);
            ptr::write_unaligned(base.add(8).cast::<u64>(), luid_raw);
            let write_us = |off: usize, len: u16, max_len: u16, p: usize| {
                ptr::write_unaligned(base.add(off).cast::<u16>(), len);
                ptr::write_unaligned(base.add(off + 2).cast::<u16>(), max_len);
                ptr::write_unaligned(base.add(off + 8).cast::<usize>(), p);
            };
            write_us(0x10, u_len, u_max, u_ptr);
            write_us(0x20, d_len, d_max, d_ptr);
            write_us(0x30, p_len, p_max, p_ptr);
            ptr::write_unaligned(base.add(0x40).cast::<u32>(), 2); // Interactive
            ptr::write_unaligned(base.add(0x44).cast::<u32>(), 1); // Session
            ptr::write_unaligned(base.add(0x48).cast::<usize>(), sid_ptr as usize);
            ptr::write_unaligned(base.add(0x50).cast::<i64>(), 133_500_000_000_000_000);
            write_us(0x58, d_len, d_max, d_ptr);
            write_us(0x68, dns_len, dns_max, dns_ptr);
            write_us(0x78, upn_len, upn_max, upn_ptr);
        }

        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .lsa_buffers
            .insert(base as usize, buf);
        // SAFETY: `pp_data` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(pp_data, base.cast::<c_void>()) };
        self.record_call(
            "LsaGetLogonSessionData",
            "LsaGetLogonSessionData -> synthetic sandbox session".to_owned(),
            0,
        );
        0
    }

    /// `LsaFreeReturnBuffer` -> frees tracked LSA buffer and returns `STATUS_SUCCESS`.
    pub fn lsa_free_return_buffer(&self, buffer: *mut c_void) -> i32 {
        let addr = buffer as usize;
        if addr != 0 {
            self.table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .lsa_buffers
                .remove(&addr);
        }
        self.record_call(
            "LsaFreeReturnBuffer",
            format!("LsaFreeReturnBuffer(0x{addr:x}) -> STATUS_SUCCESS"),
            0,
        );
        0
    }
}

fn sandbox_user_identity(name_format: u32) -> Option<&'static str> {
    match name_format {
        NAME_FULLY_QUALIFIED_DN => Some(SANDBOX_DN),
        NAME_SAM_COMPATIBLE => Some(SANDBOX_SAM_USER),
        NAME_DISPLAY => Some(SANDBOX_USER),
        NAME_UNIQUE_ID => Some(SANDBOX_UNIQUE_ID),
        NAME_CANONICAL => Some(SANDBOX_CANONICAL),
        NAME_USER_PRINCIPAL => Some(SANDBOX_UPN),
        NAME_CANONICAL_EX => Some(SANDBOX_CANONICAL_EX),
        NAME_SERVICE_PRINCIPAL => Some(SANDBOX_SPN),
        NAME_DNS_DOMAIN => Some(SANDBOX_DOMAIN),
        NAME_GIVEN_NAME => Some(SANDBOX_GIVEN_NAME),
        NAME_SURNAME => Some(SANDBOX_SURNAME),
        _ => None,
    }
}

fn sandbox_computer_identity(name_format: u32) -> Option<&'static str> {
    match name_format {
        NAME_FULLY_QUALIFIED_DN => Some(SANDBOX_COMP_DN),
        NAME_SAM_COMPATIBLE | NAME_DISPLAY | NAME_GIVEN_NAME | NAME_SURNAME => {
            Some(SANDBOX_COMP_SAM)
        }
        NAME_UNIQUE_ID => Some(SANDBOX_COMP_UNIQUE_ID),
        NAME_CANONICAL => Some(SANDBOX_COMP_CANONICAL),
        NAME_USER_PRINCIPAL => Some(SANDBOX_COMP_UPN),
        NAME_CANONICAL_EX => Some(SANDBOX_COMP_CANONICAL_EX),
        NAME_SERVICE_PRINCIPAL => Some(SANDBOX_COMP_SPN),
        NAME_DNS_DOMAIN => Some(SANDBOX_DOMAIN),
        _ => None,
    }
}

fn is_supported_package(package: &str) -> bool {
    let trimmed = package.trim();
    trimmed.eq_ignore_ascii_case("Microsoft Unified Security Protocol Provider")
        || trimmed.eq_ignore_ascii_case("Schannel")
        || trimmed.eq_ignore_ascii_case("Negotiate")
        || trimmed.eq_ignore_ascii_case("NTLM")
}

trait CharUnit: Copy + PartialEq {
    const ZERO: Self;
    fn decode_lossy(units: &[Self]) -> String;
}

impl CharUnit for u8 {
    const ZERO: Self = 0;

    fn decode_lossy(units: &[Self]) -> String {
        String::from_utf8_lossy(units).into_owned()
    }
}

impl CharUnit for u16 {
    const ZERO: Self = 0;

    fn decode_lossy(units: &[Self]) -> String {
        String::from_utf16_lossy(units)
    }
}

fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_required_str<T: CharUnit>(ptr: *const T, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: `ptr` passed `is_valid_guest_ptr`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == T::ZERO {
            break;
        }
        units.push(u);
    }
    Some(T::decode_lossy(&units))
}

unsafe fn read_optional_str<T: CharUnit>(
    ptr: *const T,
    max_units: usize,
) -> Result<Option<String>, ()> {
    if ptr.is_null() {
        return Ok(None);
    }
    if !is_valid_guest_ptr(ptr) {
        return Err(());
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: `ptr` passed `is_valid_guest_ptr`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == T::ZERO {
            break;
        }
        units.push(u);
    }
    Ok(Some(T::decode_lossy(&units)))
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_get_user_name_ex_a(
    name_format: u32,
    lp_name_buffer: *mut u8,
    lpn_size: *mut u32,
) -> u8 {
    // SAFETY: Caller passes Win64 `GetUserNameExA` parameters.
    unsafe {
        default_os_ext()
            .secur32_ext
            .get_user_name_ex_a(name_format, lp_name_buffer, lpn_size)
    }
});

win64_abi_fn!(hle_get_user_name_ex_w(
    name_format: u32,
    lp_name_buffer: *mut u16,
    lpn_size: *mut u32,
) -> u8 {
    // SAFETY: Caller passes Win64 `GetUserNameExW` parameters.
    unsafe {
        default_os_ext()
            .secur32_ext
            .get_user_name_ex_w(name_format, lp_name_buffer, lpn_size)
    }
});

win64_abi_fn!(hle_get_computer_object_name_a(
    name_format: u32,
    lp_name_buffer: *mut u8,
    lpn_size: *mut u32,
) -> u8 {
    // SAFETY: Caller passes Win64 `GetComputerObjectNameA` parameters.
    unsafe {
        default_os_ext().secur32_ext.get_computer_object_name_a(
            name_format,
            lp_name_buffer,
            lpn_size,
        )
    }
});

win64_abi_fn!(hle_get_computer_object_name_w(
    name_format: u32,
    lp_name_buffer: *mut u16,
    lpn_size: *mut u32,
) -> u8 {
    // SAFETY: Caller passes Win64 `GetComputerObjectNameW` parameters.
    unsafe {
        default_os_ext().secur32_ext.get_computer_object_name_w(
            name_format,
            lp_name_buffer,
            lpn_size,
        )
    }
});

win64_abi_fn!(hle_acquire_credentials_handle_a(
    psz_principal: *const u8,
    psz_package: *const u8,
    f_credential_use: u32,
    pv_logon_id: *const c_void,
    p_auth_data: *const c_void,
    p_get_key_fn: *const c_void,
    pv_get_key_argument: *const c_void,
    ph_credential: *mut SecHandle,
    pts_expiry: *mut i64,
) -> i32 {
    // SAFETY: Caller passes Win64 `AcquireCredentialsHandleA` parameters.
    unsafe {
        default_os_ext().secur32_ext.acquire_credentials_handle_a(
            psz_principal,
            psz_package,
            f_credential_use,
            pv_logon_id,
            p_auth_data,
            p_get_key_fn,
            pv_get_key_argument,
            ph_credential,
            pts_expiry,
        )
    }
});

win64_abi_fn!(hle_acquire_credentials_handle_w(
    psz_principal: *const u16,
    psz_package: *const u16,
    f_credential_use: u32,
    pv_logon_id: *const c_void,
    p_auth_data: *const c_void,
    p_get_key_fn: *const c_void,
    pv_get_key_argument: *const c_void,
    ph_credential: *mut SecHandle,
    pts_expiry: *mut i64,
) -> i32 {
    // SAFETY: Caller passes Win64 `AcquireCredentialsHandleW` parameters.
    unsafe {
        default_os_ext().secur32_ext.acquire_credentials_handle_w(
            psz_principal,
            psz_package,
            f_credential_use,
            pv_logon_id,
            p_auth_data,
            p_get_key_fn,
            pv_get_key_argument,
            ph_credential,
            pts_expiry,
        )
    }
});

win64_abi_fn!(hle_free_credentials_handle(ph_credential: *const SecHandle) -> i32 {
    // SAFETY: Caller passes Win64 `FreeCredentialsHandle` parameter.
    unsafe {
        default_os_ext()
            .secur32_ext
            .free_credentials_handle(ph_credential)
    }
});

win64_abi_fn!(hle_initialize_security_context_a(
    ph_credential: *const SecHandle,
    ph_context: *const SecHandle,
    psz_target_name: *const u8,
    f_context_req: u32,
    reserved1: u32,
    target_data_rep: u32,
    p_input: *const c_void,
    reserved2: u32,
    ph_new_context: *mut SecHandle,
    p_output: *mut c_void,
    pf_context_attr: *mut u32,
    pts_expiry: *mut i64,
) -> i32 {
    // SAFETY: Caller passes Win64 `InitializeSecurityContextA` parameters.
    unsafe {
        default_os_ext().secur32_ext.initialize_security_context_a(
            ph_credential,
            ph_context,
            psz_target_name,
            f_context_req,
            reserved1,
            target_data_rep,
            p_input,
            reserved2,
            ph_new_context,
            p_output,
            pf_context_attr,
            pts_expiry,
        )
    }
});

win64_abi_fn!(hle_initialize_security_context_w(
    ph_credential: *const SecHandle,
    ph_context: *const SecHandle,
    psz_target_name: *const u16,
    f_context_req: u32,
    reserved1: u32,
    target_data_rep: u32,
    p_input: *const c_void,
    reserved2: u32,
    ph_new_context: *mut SecHandle,
    p_output: *mut c_void,
    pf_context_attr: *mut u32,
    pts_expiry: *mut i64,
) -> i32 {
    // SAFETY: Caller passes Win64 `InitializeSecurityContextW` parameters.
    unsafe {
        default_os_ext().secur32_ext.initialize_security_context_w(
            ph_credential,
            ph_context,
            psz_target_name,
            f_context_req,
            reserved1,
            target_data_rep,
            p_input,
            reserved2,
            ph_new_context,
            p_output,
            pf_context_attr,
            pts_expiry,
        )
    }
});

win64_abi_fn!(hle_delete_security_context(ph_context: *const SecHandle) -> i32 {
    // SAFETY: Caller passes Win64 `DeleteSecurityContext` parameter.
    unsafe {
        default_os_ext()
            .secur32_ext
            .delete_security_context(ph_context)
    }
});

win64_abi_fn!(hle_query_context_attributes_a(
    ph_context: *const SecHandle,
    ul_attribute: u32,
    p_buffer: *mut c_void,
) -> i32 {
    default_os_ext()
        .secur32_ext
        .query_context_attributes_a(ph_context, ul_attribute, p_buffer)
});

win64_abi_fn!(hle_query_context_attributes_w(
    ph_context: *const SecHandle,
    ul_attribute: u32,
    p_buffer: *mut c_void,
) -> i32 {
    default_os_ext()
        .secur32_ext
        .query_context_attributes_w(ph_context, ul_attribute, p_buffer)
});

win64_abi_fn!(hle_enumerate_security_packages_a(
    pc_packages: *mut u32,
    pp_package_info: *mut *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `EnumerateSecurityPackagesA` parameters.
    unsafe {
        default_os_ext()
            .secur32_ext
            .enumerate_security_packages_a(pc_packages, pp_package_info)
    }
});

win64_abi_fn!(hle_enumerate_security_packages_w(
    pc_packages: *mut u32,
    pp_package_info: *mut *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `EnumerateSecurityPackagesW` parameters.
    unsafe {
        default_os_ext()
            .secur32_ext
            .enumerate_security_packages_w(pc_packages, pp_package_info)
    }
});

win64_abi_fn!(hle_query_security_package_info_a(
    psz_package_name: *const u8,
    pp_package_info: *mut *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `QuerySecurityPackageInfoA` parameters.
    unsafe {
        default_os_ext()
            .secur32_ext
            .query_security_package_info_a(psz_package_name, pp_package_info)
    }
});

win64_abi_fn!(hle_query_security_package_info_w(
    psz_package_name: *const u16,
    pp_package_info: *mut *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `QuerySecurityPackageInfoW` parameters.
    unsafe {
        default_os_ext()
            .secur32_ext
            .query_security_package_info_w(psz_package_name, pp_package_info)
    }
});

win64_abi_fn!(hle_free_context_buffer(pv_context_buffer: *mut c_void) -> i32 {
    default_os_ext()
        .secur32_ext
        .free_context_buffer(pv_context_buffer)
});

win64_abi_fn!(hle_accept_security_context(
    ph_credential: *const SecHandle,
    ph_context: *const SecHandle,
    p_input: *const c_void,
    f_context_req: u32,
    target_data_rep: u32,
    ph_new_context: *mut SecHandle,
    p_output: *mut c_void,
    pf_context_attr: *mut u32,
    pts_expiry: *mut i64,
) -> i32 {
    unsafe {
        default_os_ext().secur32_ext.accept_security_context(
            ph_credential,
            ph_context,
            p_input,
            f_context_req,
            target_data_rep,
            ph_new_context,
            p_output,
            pf_context_attr,
            pts_expiry,
        )
    }
});

win64_abi_fn!(hle_encrypt_message(
    ph_context: *const SecHandle,
    f_qop: u32,
    p_message: *mut c_void,
    message_seq_no: u32,
) -> i32 {
    default_os_ext().secur32_ext.encrypt_message(
        ph_context,
        f_qop,
        p_message,
        message_seq_no,
    )
});

win64_abi_fn!(hle_decrypt_message(
    ph_context: *const SecHandle,
    p_message: *mut c_void,
    message_seq_no: u32,
    pf_qop: *mut u32,
) -> i32 {
    unsafe {
        default_os_ext().secur32_ext.decrypt_message(
            ph_context,
            p_message,
            message_seq_no,
            pf_qop,
        )
    }
});

win64_abi_fn!(hle_complete_auth_token(
    ph_context: *const SecHandle,
    p_token: *const c_void,
) -> i32 {
    default_os_ext()
        .secur32_ext
        .complete_auth_token(ph_context, p_token)
});

win64_abi_fn!(hle_lsa_enumerate_logon_sessions(
    logon_session_count: *mut u32,
    logon_session_list: *mut *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .secur32_ext
            .lsa_enumerate_logon_sessions(logon_session_count, logon_session_list)
    }
});

win64_abi_fn!(hle_lsa_get_logon_session_data(
    logon_id: *const u64,
    pp_logon_session_data: *mut *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .secur32_ext
            .lsa_get_logon_session_data(logon_id, pp_logon_session_data)
    }
});

win64_abi_fn!(hle_lsa_free_return_buffer(buffer: *mut c_void) -> i32 {
    default_os_ext().secur32_ext.lsa_free_return_buffer(buffer)
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "GetUserNameExA" => hle_get_user_name_ex_a as *const () as usize,
        "GetUserNameExW" => hle_get_user_name_ex_w as *const () as usize,
        "GetComputerObjectNameA" => hle_get_computer_object_name_a as *const () as usize,
        "GetComputerObjectNameW" => hle_get_computer_object_name_w as *const () as usize,
        "AcquireCredentialsHandleA" => hle_acquire_credentials_handle_a as *const () as usize,
        "AcquireCredentialsHandleW" => hle_acquire_credentials_handle_w as *const () as usize,
        "FreeCredentialsHandle" => hle_free_credentials_handle as *const () as usize,
        "InitializeSecurityContextA" => hle_initialize_security_context_a as *const () as usize,
        "InitializeSecurityContextW" => hle_initialize_security_context_w as *const () as usize,
        "DeleteSecurityContext" => hle_delete_security_context as *const () as usize,
        "QueryContextAttributesA" => hle_query_context_attributes_a as *const () as usize,
        "QueryContextAttributesW" => hle_query_context_attributes_w as *const () as usize,
        "EnumerateSecurityPackagesA" => hle_enumerate_security_packages_a as *const () as usize,
        "EnumerateSecurityPackagesW" => hle_enumerate_security_packages_w as *const () as usize,
        "QuerySecurityPackageInfoA" => hle_query_security_package_info_a as *const () as usize,
        "QuerySecurityPackageInfoW" => hle_query_security_package_info_w as *const () as usize,
        "FreeContextBuffer" => hle_free_context_buffer as *const () as usize,
        "AcceptSecurityContext" => hle_accept_security_context as *const () as usize,
        "EncryptMessage" => hle_encrypt_message as *const () as usize,
        "DecryptMessage" => hle_decrypt_message as *const () as usize,
        "CompleteAuthToken" => hle_complete_auth_token as *const () as usize,
        "LsaEnumerateLogonSessions" => hle_lsa_enumerate_logon_sessions as *const () as usize,
        "LsaGetLogonSessionData" => hle_lsa_get_logon_session_data as *const () as usize,
        "LsaFreeReturnBuffer" => hle_lsa_free_return_buffer as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export, Win64OsExtContext};
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_loader::ImportSymbol;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::atomic::AtomicU32 as TestAtomicU32;
    use std::sync::MutexGuard;

    static SECUR32_ABI_TEST_LOCK: Mutex<()> = Mutex::new(());
    static HOOK_LAST_ERROR: TestAtomicU32 = TestAtomicU32::new(0);

    fn test_last_error_hook(code: u32) {
        HOOK_LAST_ERROR.store(code, Ordering::SeqCst);
    }

    struct ScopedDefaultSecur32Guard<'a> {
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> ScopedDefaultSecur32Guard<'a> {
        fn acquire() -> Self {
            let lock = SECUR32_ABI_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ext = &default_os_ext().secur32_ext;
            ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
            ext.attach_last_error_setter(Some(test_last_error_hook));
            Self { _lock: lock }
        }
    }

    impl Drop for ScopedDefaultSecur32Guard<'_> {
        fn drop(&mut self) {
            default_os_ext().secur32_ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
        }
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn utf16_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn ansi_z(s: &str) -> Vec<u8> {
        s.as_bytes()
            .iter()
            .copied()
            .chain(std::iter::once(0))
            .collect()
    }

    unsafe fn decode_wstr_z(ptr: *const u16) -> String {
        let mut units = Vec::new();
        let mut i = 0;
        loop {
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            units.push(u);
            i += 1;
        }
        String::from_utf16_lossy(&units)
    }

    unsafe fn decode_astr_z(ptr: *const u8) -> String {
        let mut bytes = Vec::new();
        let mut i = 0;
        loop {
            let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if b == 0 {
                break;
            }
            bytes.push(b);
            i += 1;
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[test]
    fn sec_handle_layout_matches_win64_sdk() {
        assert_eq!(size_of::<SecHandle>(), 16);
        assert_eq!(align_of::<SecHandle>(), align_of::<usize>());
        assert_eq!(offset_of!(SecHandle, dwLower), 0);
        assert_eq!(offset_of!(SecHandle, dwUpper), size_of::<usize>());
    }

    #[test]
    fn resolver_and_export_lookup_cover_secur32_and_sspicli_symbols() {
        let symbols = [
            "GetUserNameExA",
            "GetUserNameExW",
            "GetComputerObjectNameA",
            "GetComputerObjectNameW",
            "AcquireCredentialsHandleA",
            "AcquireCredentialsHandleW",
            "FreeCredentialsHandle",
            "InitializeSecurityContextA",
            "InitializeSecurityContextW",
            "DeleteSecurityContext",
            "QueryContextAttributesA",
            "QueryContextAttributesW",
            "EnumerateSecurityPackagesA",
            "EnumerateSecurityPackagesW",
            "QuerySecurityPackageInfoA",
            "QuerySecurityPackageInfoW",
            "FreeContextBuffer",
        ];
        assert_eq!(symbols.len(), 17);

        for dll in ["secur32.dll", "sspicli.dll"] {
            let stem = dll.strip_suffix(".dll").unwrap();
            for sym in symbols {
                let import_sym = ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                };
                assert_eq!(
                    classify_import(dll, &import_sym),
                    ImportResolution::HleImplemented,
                    "classify_import failed for {dll}!{sym}"
                );
                assert_eq!(
                    classify_win64_os_symbol(stem, sym),
                    Some(ImportResolution::HleImplemented),
                    "classify_win64_os_symbol failed for {dll}!{sym}"
                );
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "lookup_win64_os_export missing {dll}!{sym}"
                );
            }
        }
        assert_eq!(lookup_win64_os_export("secur32.dll", "BogusSspiFn"), None);
        assert_eq!(lookup_win64_os_export("sspicli.dll", "BogusSspiFn"), None);
    }

    #[test]
    fn get_user_name_ex_a_and_w_size_query_more_data_and_exact_outputs() {
        let state = Secur32State::new();

        for (fmt, expected) in [
            (NAME_SAM_COMPATIBLE, "ANOTHERLAYER\\AnotherLayerUser"),
            (NAME_DISPLAY, "AnotherLayerUser"),
            (NAME_USER_PRINCIPAL, "AnotherLayerUser@anotherlayer.local"),
            (NAME_DNS_DOMAIN, "anotherlayer.local"),
        ] {
            // ANSI size query
            let mut size_a: u32 = 0;
            assert_eq!(
                unsafe { state.get_user_name_ex_a(fmt, ptr::null_mut(), &mut size_a) },
                0
            );
            assert_eq!(state.last_error(), ERROR_MORE_DATA);
            assert_eq!(size_a, (expected.len() + 1) as u32);

            // ANSI ERROR_MORE_DATA with undersized buffer
            let mut small_a = [0xAAu8; 4];
            let mut small_sz_a: u32 = small_a.len() as u32;
            assert_eq!(
                unsafe { state.get_user_name_ex_a(fmt, small_a.as_mut_ptr(), &mut small_sz_a) },
                0
            );
            assert_eq!(state.last_error(), ERROR_MORE_DATA);
            assert_eq!(small_sz_a, (expected.len() + 1) as u32);

            // ANSI exact-fit output -> returns 1 and writes length excluding NUL
            let mut buf_a = vec![0xFFu8; size_a as usize];
            let mut out_sz_a = size_a;
            assert_eq!(
                unsafe { state.get_user_name_ex_a(fmt, buf_a.as_mut_ptr(), &mut out_sz_a) },
                1
            );
            assert_eq!(state.last_error(), ERROR_SUCCESS);
            assert_eq!(out_sz_a, expected.len() as u32);
            assert_eq!(unsafe { decode_astr_z(buf_a.as_ptr()) }, expected);

            // Wide size query + ERROR_MORE_DATA + exact-fit output
            let expected_u16_len = expected.encode_utf16().count();
            let mut size_w: u32 = 0;
            assert_eq!(
                unsafe { state.get_user_name_ex_w(fmt, ptr::null_mut(), &mut size_w) },
                0
            );
            assert_eq!(state.last_error(), ERROR_MORE_DATA);
            assert_eq!(size_w, (expected_u16_len + 1) as u32);

            let mut small_w = [0xAAAAu16; 3];
            let mut small_sz_w: u32 = small_w.len() as u32;
            assert_eq!(
                unsafe { state.get_user_name_ex_w(fmt, small_w.as_mut_ptr(), &mut small_sz_w) },
                0
            );
            assert_eq!(state.last_error(), ERROR_MORE_DATA);
            assert_eq!(small_sz_w, (expected_u16_len + 1) as u32);

            let mut buf_w = vec![0xFFFFu16; size_w as usize];
            let mut out_sz_w = size_w;
            assert_eq!(
                unsafe { state.get_user_name_ex_w(fmt, buf_w.as_mut_ptr(), &mut out_sz_w) },
                1
            );
            assert_eq!(state.last_error(), ERROR_SUCCESS);
            assert_eq!(out_sz_w, expected_u16_len as u32);
            assert_eq!(unsafe { decode_wstr_z(buf_w.as_ptr()) }, expected);
        }

        // NameUnknown fails cleanly with ERROR_INVALID_PARAMETER
        let mut sz = 64u32;
        let mut buf = [0u16; 64];
        assert_eq!(
            unsafe { state.get_user_name_ex_w(NAME_UNKNOWN, buf.as_mut_ptr(), &mut sz) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn get_computer_object_name_w_and_a_semantics() {
        let state = Secur32State::new();

        let mut sz_w: u32 = 0;
        assert_eq!(
            unsafe {
                state.get_computer_object_name_w(NAME_SAM_COMPATIBLE, ptr::null_mut(), &mut sz_w)
            },
            0
        );
        assert_eq!(state.last_error(), ERROR_MORE_DATA);
        assert_eq!(sz_w, ("ANOTHERLAYER$".len() + 1) as u32);

        let mut small_w = [0u16; 4];
        let mut small_sz = small_w.len() as u32;
        assert_eq!(
            unsafe {
                state.get_computer_object_name_w(
                    NAME_SAM_COMPATIBLE,
                    small_w.as_mut_ptr(),
                    &mut small_sz,
                )
            },
            0
        );
        assert_eq!(state.last_error(), ERROR_MORE_DATA);
        assert_eq!(small_sz, ("ANOTHERLAYER$".len() + 1) as u32);

        let mut buf_w = vec![0u16; sz_w as usize];
        let mut out_sz_w = sz_w;
        assert_eq!(
            unsafe {
                state.get_computer_object_name_w(
                    NAME_SAM_COMPATIBLE,
                    buf_w.as_mut_ptr(),
                    &mut out_sz_w,
                )
            },
            1
        );
        assert_eq!(state.last_error(), ERROR_SUCCESS);
        assert_eq!(out_sz_w, "ANOTHERLAYER$".len() as u32);
        assert_eq!(unsafe { decode_wstr_z(buf_w.as_ptr()) }, "ANOTHERLAYER$");

        let mut buf_a = [0u8; 32];
        let mut sz_a = buf_a.len() as u32;
        assert_eq!(
            unsafe {
                state.get_computer_object_name_a(NAME_DISPLAY, buf_a.as_mut_ptr(), &mut sz_a)
            },
            1
        );
        assert_eq!(sz_a, "ANOTHERLAYER$".len() as u32);
        assert_eq!(unsafe { decode_astr_z(buf_a.as_ptr()) }, "ANOTHERLAYER$");
    }

    #[test]
    fn acquire_initialize_free_and_error_paths() {
        let state = Secur32State::new();

        for pkg in [
            "Microsoft Unified Security Protocol Provider",
            "Schannel",
            "Negotiate",
            "NTLM",
        ] {
            let pkg_w = utf16_z(pkg);
            let mut cred = SecHandle::default();
            let mut expiry: i64 = 0;
            let status = unsafe {
                state.acquire_credentials_handle_w(
                    ptr::null(),
                    pkg_w.as_ptr(),
                    2, // SECPKG_CRED_OUTBOUND
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &mut cred,
                    &mut expiry,
                )
            };
            assert_eq!(status, SEC_E_OK, "package {pkg} should succeed");
            assert_ne!(cred.dwLower, 0);
            assert_ne!(cred.dwUpper, 0);
            assert_eq!(expiry, i64::MAX);
            assert_eq!(state.open_cred_count(), 1);

            let target_w = utf16_z("offline.invalid");
            let mut attrs = 0xDEAD_BEEFu32;
            let init_status = unsafe {
                state.initialize_security_context_w(
                    &cred,
                    ptr::null(),
                    target_w.as_ptr(),
                    0,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut attrs,
                    ptr::null_mut(),
                )
            };
            assert_eq!(init_status, SEC_E_UNSUPPORTED_FUNCTION);
            assert_eq!(attrs, 0);

            assert_eq!(unsafe { state.free_credentials_handle(&cred) }, SEC_E_OK);
            assert_eq!(state.open_cred_count(), 0);
            // Double-free returns SEC_E_INVALID_HANDLE
            assert_eq!(
                unsafe { state.free_credentials_handle(&cred) },
                SEC_E_INVALID_HANDLE
            );
        }

        // Unknown package -> SEC_E_SECPKG_NOT_FOUND
        let bad_pkg_w = utf16_z("BogusSecurityPackage");
        let mut cred_bad = SecHandle::default();
        assert_eq!(
            unsafe {
                state.acquire_credentials_handle_w(
                    ptr::null(),
                    bad_pkg_w.as_ptr(),
                    2,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &mut cred_bad,
                    ptr::null_mut(),
                )
            },
            SEC_E_SECPKG_NOT_FOUND
        );

        // InitializeSecurityContext with NULL cred and NULL context -> SEC_E_NO_CREDENTIALS
        assert_eq!(
            unsafe {
                state.initialize_security_context_w(
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            SEC_E_NO_CREDENTIALS
        );

        // InitializeSecurityContext with bogus cred -> SEC_E_INVALID_HANDLE
        let bogus_cred = SecHandle {
            dwLower: 0xDEAD,
            dwUpper: 0xBEEF,
        };
        assert_eq!(
            unsafe {
                state.initialize_security_context_w(
                    &bogus_cred,
                    ptr::null(),
                    ptr::null(),
                    0,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            SEC_E_INVALID_HANDLE
        );

        // DeleteSecurityContext: valid synthetic handle frees, invalid returns SEC_E_INVALID_HANDLE
        let ctxt = state.insert_synthetic_context(Some("offline.invalid"));
        assert_eq!(state.open_context_count(), 1);
        assert_eq!(unsafe { state.delete_security_context(&ctxt) }, SEC_E_OK);
        assert_eq!(state.open_context_count(), 0);
        assert_eq!(
            unsafe { state.delete_security_context(&ctxt) },
            SEC_E_INVALID_HANDLE
        );
        assert_eq!(
            unsafe { state.delete_security_context(ptr::null()) },
            SEC_E_INVALID_HANDLE
        );

        // QueryContextAttributesA / W -> SEC_E_INVALID_HANDLE
        assert_eq!(
            state.query_context_attributes_a(&bogus_cred, 1, ptr::null_mut()),
            SEC_E_INVALID_HANDLE
        );
        assert_eq!(
            state.query_context_attributes_w(&bogus_cred, 1, ptr::null_mut()),
            SEC_E_INVALID_HANDLE
        );

        // EnumerateSecurityPackagesA / W -> 0 packages, NULL, SEC_E_OK
        let mut count = 99u32;
        let mut info_ptr = 0x1234usize as *mut c_void;
        assert_eq!(
            unsafe { state.enumerate_security_packages_w(&mut count, &mut info_ptr) },
            SEC_E_OK
        );
        assert_eq!(count, 0);
        assert!(info_ptr.is_null());

        count = 55;
        info_ptr = 0x5678usize as *mut c_void;
        assert_eq!(
            unsafe { state.enumerate_security_packages_a(&mut count, &mut info_ptr) },
            SEC_E_OK
        );
        assert_eq!(count, 0);
        assert!(info_ptr.is_null());

        // QuerySecurityPackageInfoA / W -> SEC_E_SECPKG_NOT_FOUND
        let schannel_a = ansi_z("Schannel");
        let schannel_w = utf16_z("Schannel");
        let mut pkg_info = 0x1234usize as *mut c_void;
        assert_eq!(
            unsafe { state.query_security_package_info_a(schannel_a.as_ptr(), &mut pkg_info) },
            SEC_E_SECPKG_NOT_FOUND
        );
        assert!(pkg_info.is_null());
        pkg_info = 0x1234usize as *mut c_void;
        assert_eq!(
            unsafe { state.query_security_package_info_w(schannel_w.as_ptr(), &mut pkg_info) },
            SEC_E_SECPKG_NOT_FOUND
        );
        assert!(pkg_info.is_null());

        // FreeContextBuffer -> SEC_E_OK (both tracked and arbitrary/null)
        let tracked = state.alloc_tracked_buffer(b"sspi-buf");
        assert_eq!(state.tracked_buffer_count(), 1);
        assert_eq!(state.free_context_buffer(tracked), SEC_E_OK);
        assert_eq!(state.tracked_buffer_count(), 0);
        assert_eq!(state.free_context_buffer(ptr::null_mut()), SEC_E_OK);
    }

    #[test]
    fn win64_abi_secur32_and_sspicli_roundtrip() {
        let _guard = ScopedDefaultSecur32Guard::acquire();

        let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "secur32-abi-test",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        default_os_ext()
            .secur32_ext
            .attach_recorder(Arc::clone(&recorder));

        let get_user_w: abi_fn!(fn(u32, *mut u16, *mut u32) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("secur32.dll", "GetUserNameExW").unwrap() as usize,
            )
        };
        let get_comp_w: abi_fn!(fn(u32, *mut u16, *mut u32) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("sspicli.dll", "GetComputerObjectNameW").unwrap() as usize,
            )
        };
        let acq_cred_a: abi_fn!(
            fn(
                *const u8,
                *const u8,
                u32,
                *const c_void,
                *const c_void,
                *const c_void,
                *const c_void,
                *mut SecHandle,
                *mut i64,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("secur32.dll", "AcquireCredentialsHandleA").unwrap()
                    as usize,
            )
        };
        let init_ctx_a: abi_fn!(
            fn(
                *const SecHandle,
                *const SecHandle,
                *const u8,
                u32,
                u32,
                u32,
                *const c_void,
                u32,
                *mut SecHandle,
                *mut c_void,
                *mut u32,
                *mut i64,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("sspicli.dll", "InitializeSecurityContextA").unwrap()
                    as usize,
            )
        };
        let free_cred: abi_fn!(fn(*const SecHandle) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("secur32.dll", "FreeCredentialsHandle").unwrap() as usize,
            )
        };
        let enum_pkgs_w: abi_fn!(fn(*mut u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("secur32.dll", "EnumerateSecurityPackagesW").unwrap()
                    as usize,
            )
        };
        let free_buf: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("sspicli.dll", "FreeContextBuffer").unwrap() as usize,
            )
        };

        unsafe {
            let mut u_buf = [0u16; 64];
            let mut u_sz = u_buf.len() as u32;
            assert_eq!(
                get_user_w(NAME_SAM_COMPATIBLE, u_buf.as_mut_ptr(), &mut u_sz),
                1
            );
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_SUCCESS);
            assert_eq!(
                decode_wstr_z(u_buf.as_ptr()),
                "ANOTHERLAYER\\AnotherLayerUser"
            );

            let mut c_buf = [0u16; 32];
            let mut c_sz = c_buf.len() as u32;
            assert_eq!(
                get_comp_w(NAME_SAM_COMPATIBLE, c_buf.as_mut_ptr(), &mut c_sz),
                1
            );
            assert_eq!(decode_wstr_z(c_buf.as_ptr()), "ANOTHERLAYER$");

            let pkg_a = ansi_z("Negotiate");
            let mut cred = SecHandle::default();
            assert_eq!(
                acq_cred_a(
                    ptr::null(),
                    pkg_a.as_ptr(),
                    3,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &mut cred,
                    ptr::null_mut(),
                ),
                SEC_E_OK
            );
            assert_eq!(default_os_ext().secur32_ext.open_cred_count(), 1);
            assert_eq!(
                init_ctx_a(
                    &cred,
                    ptr::null(),
                    ptr::null(),
                    0,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                SEC_E_UNSUPPORTED_FUNCTION
            );
            assert_eq!(free_cred(&cred), SEC_E_OK);
            assert_eq!(default_os_ext().secur32_ext.open_cred_count(), 0);

            let mut pkg_count = 7u32;
            let mut pkg_info = 1usize as *mut c_void;
            assert_eq!(enum_pkgs_w(&mut pkg_count, &mut pkg_info), SEC_E_OK);
            assert_eq!(pkg_count, 0);
            assert!(pkg_info.is_null());
            assert_eq!(free_buf(ptr::null_mut()), SEC_E_OK);
        }

        let summary = recorder.snapshot(16).to_summary_json();
        assert!(summary.contains("secur32.dll"));
    }

    #[test]
    fn context_detach_runtime_hooks_resets_handles() {
        let ctx = Win64OsExtContext::new();
        let pkg = utf16_z("Schannel");
        let mut cred = SecHandle::default();
        assert_eq!(
            unsafe {
                ctx.secur32_ext.acquire_credentials_handle_w(
                    ptr::null(),
                    pkg.as_ptr(),
                    2,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &mut cred,
                    ptr::null_mut(),
                )
            },
            SEC_E_OK
        );
        let _ctxt = ctx.secur32_ext.insert_synthetic_context(None);
        let _buf = ctx.secur32_ext.alloc_tracked_buffer(b"buf");
        assert_eq!(ctx.secur32_ext.open_cred_count(), 1);
        assert_eq!(ctx.secur32_ext.open_context_count(), 1);
        assert_eq!(ctx.secur32_ext.tracked_buffer_count(), 1);

        ctx.detach_runtime_hooks();
        assert_eq!(ctx.secur32_ext.open_cred_count(), 0);
        assert_eq!(ctx.secur32_ext.open_context_count(), 0);
        assert_eq!(ctx.secur32_ext.tracked_buffer_count(), 0);
        assert_eq!(
            unsafe { ctx.secur32_ext.free_credentials_handle(&cred) },
            SEC_E_INVALID_HANDLE
        );
    }
}
