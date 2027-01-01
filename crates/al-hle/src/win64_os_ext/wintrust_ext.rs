//! Pure-Rust, strictly offline, sandboxed Win64 ABI HLE exports for `wintrust.dll`
//! (`WinVerifyTrust`, `WinVerifyTrustEx`, `WTHelperProvDataFromStateData`,
//! `WTHelperGetProvSignerFromChain`, `WTHelperGetProvCertFromChain`,
//! `CryptCATAdminAcquireContext`, `CryptCATAdminAcquireContext2`,
//! `CryptCATAdminReleaseContext`, `CryptCATAdminEnumCatalogFromHash`,
//! `CryptCATAdminReleaseCatalogContext`, `CryptCATCatalogInfoFromContext`) and
//! `imagehlp.dll` (`CheckSumMappedFile`, `ImageNtHeader`,
//! `MakeSureDirectoryPathExists`), built from public Windows SDK specs with zero
//! external crates, zero host certificate store or catalog access, zero network
//! access, and zero host filesystem access.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wintrust/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mscat/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/imagehlp/

use super::{
    default_os_ext, read_cstr_bounded, read_guid_unaligned, ERROR_ACCESS_DENIED,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_INVALIDARG,
};
use crate::d3d12_com::Guid;
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const WINTRUST_DLL: &str = "wintrust.dll";
const IMAGEHLP_DLL: &str = "imagehlp.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_GUEST_USER_ADDR: usize = 0x0000_7FFF_FFFF_FFFF;
const HCATADMIN_HANDLE_BASE: usize = 0x5754_0001;
const MAX_CAT_ADMIN_HANDLES: usize = 4096;

const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;
const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;
const IMAGE_NT_OPTIONAL_HDR32_MAGIC: u16 = 0x010B;
const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;
const DOS_HEADER_SIZE: usize = 0x40;
const DOS_LFANEW_OFFSET: usize = 0x3C;
const NT_COFF_OFFSET: usize = 4;
const NT_OPTIONAL_HEADER_OFFSET: usize = 24;
const OPTIONAL_HEADER_CHECKSUM_OFFSET: usize = 64;
const MIN_PE_OPTIONAL_HEADER_CHECKSUM_END: usize = OPTIONAL_HEADER_CHECKSUM_OFFSET + 4;
const MAX_E_LFANEW: u32 = 0x0010_0000;

/// WinTrust status: no signature was present in the subject (`0x800B0100`).
pub const TRUST_E_NOSIGNATURE: u32 = 0x800B_0100;
/// Win32 error: invalid format (`11`).
pub const ERROR_BAD_FORMAT: u32 = 11;
/// Win32 error: element not found (`1168`).
pub const ERROR_NOT_FOUND: u32 = 1168;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code set by `wintrust_ext` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

#[derive(Debug)]
struct CatAdminHandleTable {
    next_handle: usize,
    handles: BTreeSet<usize>,
}

impl Default for CatAdminHandleTable {
    fn default() -> Self {
        Self {
            next_handle: HCATADMIN_HANDLE_BASE,
            handles: BTreeSet::new(),
        }
    }
}

impl CatAdminHandleTable {
    fn allocate(&mut self) -> Option<usize> {
        if self.handles.len() >= MAX_CAT_ADMIN_HANDLES {
            return None;
        }
        let handle = self.next_handle;
        self.next_handle = self.next_handle.checked_add(1)?;
        self.handles.insert(handle);
        Some(handle)
    }

    fn contains(&self, handle: usize) -> bool {
        self.handles.contains(&handle)
    }

    fn release(&mut self, handle: usize) -> bool {
        self.handles.remove(&handle)
    }

    fn reset(&mut self) {
        self.next_handle = HCATADMIN_HANDLE_BASE;
        self.handles.clear();
    }
}

/// Thread-safe, strictly offline `wintrust.dll` and `imagehlp.dll` HLE state.
///
/// Tracks opaque sandboxed `HCATADMIN` handles in memory and provides pure-Rust
/// PE/COFF checksum and NT-header helpers with zero host certificate store,
/// network, or host filesystem access.
#[derive(Debug)]
pub struct WinTrustState {
    cat_admins: Mutex<CatAdminHandleTable>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for WinTrustState {
    fn default() -> Self {
        Self::new()
    }
}

impl WinTrustState {
    /// Creates an isolated, strictly offline `wintrust.dll` / `imagehlp.dll` HLE state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cat_admins: Mutex::new(CatAdminHandleTable::default()),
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

    /// Detaches runtime-scoped hooks and resets tracked catalog admin handles.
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

    /// Clears all tracked `HCATADMIN` handles and resets error tracking state.
    pub fn reset(&self) {
        self.cat_admins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset();
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
    }

    /// Returns the number of currently open sandboxed `HCATADMIN` handles.
    #[must_use]
    pub fn open_cat_admin_count(&self) -> usize {
        self.cat_admins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .handles
            .len()
    }

    /// Returns whether `handle` is an active tracked `HCATADMIN` handle.
    #[must_use]
    pub fn has_cat_admin_handle(&self, handle: usize) -> bool {
        self.cat_admins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(handle)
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

    fn record_call(
        &self,
        dll: &str,
        symbol: &str,
        disp: HleCallDisposition,
        detail: String,
        status: i64,
    ) {
        let attached = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = attached.as_deref() {
            rec.record_hle_call(dll, symbol, disp);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            fields.insert("status_code".to_owned(), TelemetryValue::I64(status));
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.wintrust_ext",
                None,
                detail,
                fields,
            );
        }
    }

    // ---- wintrust.dll ----

    unsafe fn win_verify_trust_common(
        &self,
        symbol: &str,
        _hwnd: *mut c_void,
        pg_action_id: *mut Guid,
        p_wvt_data: *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(pg_action_id) || !is_valid_guest_ptr(p_wvt_data) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                WINTRUST_DLL,
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} invalid pointer -> E_INVALIDARG"),
                i64::from(E_INVALIDARG),
            );
            return E_INVALIDARG;
        }
        // Validate readability of action GUID without trusting or executing host catalogs.
        // SAFETY: `pg_action_id` passed `is_valid_guest_ptr`.
        let _action = unsafe { read_guid_unaligned(pg_action_id) };
        self.set_last_error(TRUST_E_NOSIGNATURE);
        self.record_call(
            WINTRUST_DLL,
            symbol,
            HleCallDisposition::Handled,
            format!("{symbol} (offline) -> TRUST_E_NOSIGNATURE"),
            i64::from(TRUST_E_NOSIGNATURE),
        );
        TRUST_E_NOSIGNATURE as i32
    }

    /// `wintrust.dll!WinVerifyTrust` (strictly offline).
    ///
    /// # Safety
    /// Guest pointers `pg_action_id` and `p_wvt_data` must reference readable memory when non-null.
    pub unsafe fn win_verify_trust(
        &self,
        hwnd: *mut c_void,
        pg_action_id: *mut Guid,
        p_wvt_data: *mut c_void,
    ) -> i32 {
        // SAFETY: Delegated to common pointer-validated helper.
        unsafe { self.win_verify_trust_common("WinVerifyTrust", hwnd, pg_action_id, p_wvt_data) }
    }

    /// `wintrust.dll!WinVerifyTrustEx` (strictly offline).
    ///
    /// # Safety
    /// Guest pointers `pg_action_id` and `p_win_trust_data` must reference readable memory when non-null.
    pub unsafe fn win_verify_trust_ex(
        &self,
        hwnd: *mut c_void,
        pg_action_id: *mut Guid,
        p_win_trust_data: *mut c_void,
    ) -> i32 {
        // SAFETY: Delegated to common pointer-validated helper.
        unsafe {
            self.win_verify_trust_common("WinVerifyTrustEx", hwnd, pg_action_id, p_win_trust_data)
        }
    }

    /// `wintrust.dll!WTHelperProvDataFromStateData` (strictly offline).
    pub fn wt_helper_prov_data_from_state_data(&self, h_state_data: *mut c_void) -> *mut c_void {
        let code = if h_state_data.is_null() {
            ERROR_INVALID_PARAMETER
        } else {
            ERROR_NOT_FOUND
        };
        self.set_last_error(code);
        self.record_call(
            WINTRUST_DLL,
            "WTHelperProvDataFromStateData",
            HleCallDisposition::Stubbed,
            "WTHelperProvDataFromStateData -> NULL".to_owned(),
            i64::from(code),
        );
        ptr::null_mut()
    }

    /// `wintrust.dll!WTHelperGetProvSignerFromChain` (strictly offline).
    pub fn wt_helper_get_prov_signer_from_chain(
        &self,
        p_prov_data: *mut c_void,
        _idx_signer: u32,
        _f_counter_signer: i32,
        _idx_counter_signer: u32,
    ) -> *mut c_void {
        let code = if is_valid_guest_ptr(p_prov_data) {
            ERROR_NOT_FOUND
        } else {
            ERROR_INVALID_PARAMETER
        };
        self.set_last_error(code);
        self.record_call(
            WINTRUST_DLL,
            "WTHelperGetProvSignerFromChain",
            HleCallDisposition::Stubbed,
            "WTHelperGetProvSignerFromChain -> NULL".to_owned(),
            i64::from(code),
        );
        ptr::null_mut()
    }

    /// `wintrust.dll!WTHelperGetProvCertFromChain` (strictly offline).
    pub fn wt_helper_get_prov_cert_from_chain(
        &self,
        p_sgnr: *mut c_void,
        _idx_cert: u32,
    ) -> *mut c_void {
        let code = if is_valid_guest_ptr(p_sgnr) {
            ERROR_NOT_FOUND
        } else {
            ERROR_INVALID_PARAMETER
        };
        self.set_last_error(code);
        self.record_call(
            WINTRUST_DLL,
            "WTHelperGetProvCertFromChain",
            HleCallDisposition::Stubbed,
            "WTHelperGetProvCertFromChain -> NULL".to_owned(),
            i64::from(code),
        );
        ptr::null_mut()
    }

    unsafe fn acquire_cat_admin_common(
        &self,
        symbol: &str,
        ph_cat_admin: *mut *mut c_void,
        pg_subsystem: *const Guid,
        optional_extra_ptrs: &[*const c_void],
    ) -> i32 {
        if !is_valid_guest_ptr(ph_cat_admin)
            || (!pg_subsystem.is_null() && !is_valid_guest_ptr(pg_subsystem))
            || optional_extra_ptrs
                .iter()
                .any(|&p| !p.is_null() && !is_valid_guest_ptr(p))
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                WINTRUST_DLL,
                symbol,
                HleCallDisposition::Handled,
                format!("{symbol} invalid parameter"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        let Some(handle) = self
            .cat_admins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .allocate()
        else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: `ph_cat_admin` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(ph_cat_admin, handle as *mut c_void) };
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            WINTRUST_DLL,
            symbol,
            HleCallDisposition::Handled,
            format!("{symbol} -> handle 0x{handle:x}"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `wintrust.dll!CryptCATAdminAcquireContext` (sandboxed handle).
    ///
    /// # Safety
    /// `ph_cat_admin` must point to writable `HCATADMIN` storage.
    pub unsafe fn crypt_cat_admin_acquire_context(
        &self,
        ph_cat_admin: *mut *mut c_void,
        pg_subsystem: *const Guid,
        _dw_flags: u32,
    ) -> i32 {
        // SAFETY: Validated inside `acquire_cat_admin_common`.
        unsafe {
            self.acquire_cat_admin_common(
                "CryptCATAdminAcquireContext",
                ph_cat_admin,
                pg_subsystem,
                &[],
            )
        }
    }

    /// `wintrust.dll!CryptCATAdminAcquireContext2` (sandboxed handle).
    ///
    /// # Safety
    /// `ph_cat_admin` must point to writable `HCATADMIN` storage.
    pub unsafe fn crypt_cat_admin_acquire_context2(
        &self,
        ph_cat_admin: *mut *mut c_void,
        pg_subsystem: *const Guid,
        pwsz_hash_algorithm: *const u16,
        p_strong_hash_policy: *const c_void,
        _dw_flags: u32,
    ) -> i32 {
        // SAFETY: Validated inside `acquire_cat_admin_common`.
        unsafe {
            self.acquire_cat_admin_common(
                "CryptCATAdminAcquireContext2",
                ph_cat_admin,
                pg_subsystem,
                &[pwsz_hash_algorithm.cast(), p_strong_hash_policy],
            )
        }
    }

    /// `wintrust.dll!CryptCATAdminReleaseContext`.
    pub fn crypt_cat_admin_release_context(&self, h_cat_admin: *mut c_void, _dw_flags: u32) -> i32 {
        let addr = h_cat_admin as usize;
        if h_cat_admin.is_null()
            || !self
                .cat_admins
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .release(addr)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                WINTRUST_DLL,
                "CryptCATAdminReleaseContext",
                HleCallDisposition::Handled,
                format!("CryptCATAdminReleaseContext invalid handle 0x{addr:x}"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            WINTRUST_DLL,
            "CryptCATAdminReleaseContext",
            HleCallDisposition::Handled,
            format!("CryptCATAdminReleaseContext(0x{addr:x}) -> 1"),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `wintrust.dll!CryptCATAdminEnumCatalogFromHash` (strictly offline empty catalog).
    ///
    /// # Safety
    /// Non-null `ph_prev_cat_info` must point to writable storage.
    pub unsafe fn crypt_cat_admin_enum_catalog_from_hash(
        &self,
        h_cat_admin: *mut c_void,
        pb_hash: *const u8,
        cb_hash: u32,
        _dw_flags: u32,
        ph_prev_cat_info: *mut *mut c_void,
    ) -> *mut c_void {
        if !ph_prev_cat_info.is_null() {
            if !is_valid_guest_ptr(ph_prev_cat_info) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                self.record_call(
                    WINTRUST_DLL,
                    "CryptCATAdminEnumCatalogFromHash",
                    HleCallDisposition::Handled,
                    "CryptCATAdminEnumCatalogFromHash invalid phPrevCatInfo".to_owned(),
                    i64::from(ERROR_INVALID_PARAMETER),
                );
                return ptr::null_mut();
            }
            // SAFETY: `ph_prev_cat_info` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(ph_prev_cat_info, ptr::null_mut()) };
        }
        if h_cat_admin.is_null()
            || !self.has_cat_admin_handle(h_cat_admin as usize)
            || cb_hash == 0
            || !is_valid_guest_ptr(pb_hash)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                WINTRUST_DLL,
                "CryptCATAdminEnumCatalogFromHash",
                HleCallDisposition::Handled,
                "CryptCATAdminEnumCatalogFromHash invalid parameter/handle".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ptr::null_mut();
        }
        self.set_last_error(ERROR_NOT_FOUND);
        self.record_call(
            WINTRUST_DLL,
            "CryptCATAdminEnumCatalogFromHash",
            HleCallDisposition::Handled,
            "CryptCATAdminEnumCatalogFromHash (offline) -> NULL (ERROR_NOT_FOUND)".to_owned(),
            i64::from(ERROR_NOT_FOUND),
        );
        ptr::null_mut()
    }

    /// `wintrust.dll!CryptCATAdminReleaseCatalogContext` (safe no-op).
    pub fn crypt_cat_admin_release_catalog_context(
        &self,
        _h_cat_admin: *mut c_void,
        _h_cat_info: *mut c_void,
        _dw_flags: u32,
    ) -> i32 {
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            WINTRUST_DLL,
            "CryptCATAdminReleaseCatalogContext",
            HleCallDisposition::Handled,
            "CryptCATAdminReleaseCatalogContext -> 1".to_owned(),
            i64::from(ERROR_SUCCESS),
        );
        1
    }

    /// `wintrust.dll!CryptCATCatalogInfoFromContext` (strictly offline).
    pub fn crypt_cat_catalog_info_from_context(
        &self,
        _h_cat_info: *mut c_void,
        _ps_cat_info: *mut c_void,
        _dw_flags: u32,
    ) -> i32 {
        self.set_last_error(ERROR_INVALID_PARAMETER);
        self.record_call(
            WINTRUST_DLL,
            "CryptCATCatalogInfoFromContext",
            HleCallDisposition::Handled,
            "CryptCATCatalogInfoFromContext -> 0 (ERROR_INVALID_PARAMETER)".to_owned(),
            i64::from(ERROR_INVALID_PARAMETER),
        );
        0
    }

    // ---- imagehlp.dll ----

    /// `imagehlp.dll!CheckSumMappedFile` (pure-Rust PE/COFF 16-bit end-around-carry checksum).
    ///
    /// # Safety
    /// Caller must ensure `base_address` covers `file_length` readable bytes and `header_sum` /
    /// `check_sum` point to writable `u32` storage when non-null.
    pub unsafe fn check_sum_mapped_file(
        &self,
        base_address: *const c_void,
        file_length: u32,
        header_sum: *mut u32,
        check_sum: *mut u32,
    ) -> *mut c_void {
        if !is_valid_guest_ptr(base_address)
            || !is_valid_guest_ptr(header_sum)
            || !is_valid_guest_ptr(check_sum)
            || file_length == 0
            || (base_address as usize)
                .checked_add(file_length as usize)
                .map_or(true, |end| end > MAX_GUEST_USER_ADDR)
            || (header_sum as usize)
                .checked_add(4)
                .map_or(true, |end| end > MAX_GUEST_USER_ADDR)
            || (check_sum as usize)
                .checked_add(4)
                .map_or(true, |end| end > MAX_GUEST_USER_ADDR)
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                IMAGEHLP_DLL,
                "CheckSumMappedFile",
                HleCallDisposition::Handled,
                "CheckSumMappedFile invalid pointer/length".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ptr::null_mut();
        }

        // SAFETY: `base_address` and `file_length` were checked for guest pointer validity and non-wrap.
        let bytes =
            unsafe { std::slice::from_raw_parts(base_address.cast::<u8>(), file_length as usize) };
        let result = compute_pe_checksum(bytes);

        // SAFETY: `header_sum` and `check_sum` passed `is_valid_guest_ptr`.
        unsafe {
            ptr::write_unaligned(header_sum, result.header_sum);
            ptr::write_unaligned(check_sum, result.check_sum);
        }

        if let Some(nt_offset) = result.nt_offset {
            self.set_last_error(ERROR_SUCCESS);
            self.record_call(
                IMAGEHLP_DLL,
                "CheckSumMappedFile",
                HleCallDisposition::Handled,
                format!(
                    "CheckSumMappedFile(len={file_length}) -> header=0x{:08x} calc=0x{:08x}",
                    result.header_sum, result.check_sum
                ),
                i64::from(ERROR_SUCCESS),
            );
            // SAFETY: `nt_offset` is within `bytes` (`0..file_length`).
            return unsafe {
                base_address
                    .cast::<u8>()
                    .add(nt_offset)
                    .cast_mut()
                    .cast::<c_void>()
            };
        }

        self.set_last_error(ERROR_BAD_FORMAT);
        self.record_call(
            IMAGEHLP_DLL,
            "CheckSumMappedFile",
            HleCallDisposition::Handled,
            format!(
                "CheckSumMappedFile(len={file_length}, non-PE) -> calc=0x{:08x}",
                result.check_sum
            ),
            i64::from(ERROR_BAD_FORMAT),
        );
        ptr::null_mut()
    }

    /// `imagehlp.dll!ImageNtHeader`.
    ///
    /// # Safety
    /// Caller must pass a valid readable PE image base when `base` is non-null.
    pub unsafe fn image_nt_header(&self, base: *const c_void) -> *mut c_void {
        if !is_valid_guest_ptr(base) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                IMAGEHLP_DLL,
                "ImageNtHeader",
                HleCallDisposition::Handled,
                "ImageNtHeader invalid base pointer".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ptr::null_mut();
        }

        let base_u8 = base.cast::<u8>();
        let base_addr = base as usize;
        if base_addr
            .checked_add(DOS_HEADER_SIZE)
            .map_or(true, |end| end > MAX_GUEST_USER_ADDR)
        {
            self.set_last_error(ERROR_BAD_FORMAT);
            return ptr::null_mut();
        }

        // SAFETY: `base` passed `is_valid_guest_ptr` and `base_addr + DOS_HEADER_SIZE` does not wrap.
        let e_magic = unsafe { ptr::read_unaligned(base_u8.cast::<u16>()) };
        if e_magic != IMAGE_DOS_SIGNATURE {
            self.set_last_error(ERROR_BAD_FORMAT);
            self.record_call(
                IMAGEHLP_DLL,
                "ImageNtHeader",
                HleCallDisposition::Handled,
                format!("ImageNtHeader invalid DOS magic 0x{e_magic:04x}"),
                i64::from(ERROR_BAD_FORMAT),
            );
            return ptr::null_mut();
        }

        // SAFETY: `DOS_LFANEW_OFFSET + 4 <= DOS_HEADER_SIZE`.
        let e_lfanew = unsafe { ptr::read_unaligned(base_u8.add(DOS_LFANEW_OFFSET).cast::<u32>()) };
        if !(DOS_HEADER_SIZE as u32..=MAX_E_LFANEW).contains(&e_lfanew) {
            self.set_last_error(ERROR_BAD_FORMAT);
            self.record_call(
                IMAGEHLP_DLL,
                "ImageNtHeader",
                HleCallDisposition::Handled,
                format!("ImageNtHeader e_lfanew out of bounds: 0x{e_lfanew:08x}"),
                i64::from(ERROR_BAD_FORMAT),
            );
            return ptr::null_mut();
        }

        let nt_off = e_lfanew as usize;
        if base_addr
            .checked_add(nt_off.saturating_add(NT_OPTIONAL_HEADER_OFFSET))
            .map_or(true, |end| end > MAX_GUEST_USER_ADDR)
        {
            self.set_last_error(ERROR_BAD_FORMAT);
            return ptr::null_mut();
        }

        // SAFETY: `nt_off` is bounded in `0x40..=MAX_E_LFANEW` and does not wrap `usize`.
        let nt_ptr = unsafe { base_u8.add(nt_off) };
        // SAFETY: `nt_ptr` has at least 24 bytes without address wrap.
        let nt_sig = unsafe { ptr::read_unaligned(nt_ptr.cast::<u32>()) };
        if nt_sig != IMAGE_NT_SIGNATURE {
            self.set_last_error(ERROR_BAD_FORMAT);
            self.record_call(
                IMAGEHLP_DLL,
                "ImageNtHeader",
                HleCallDisposition::Handled,
                format!("ImageNtHeader invalid PE signature 0x{nt_sig:08x}"),
                i64::from(ERROR_BAD_FORMAT),
            );
            return ptr::null_mut();
        }

        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            IMAGEHLP_DLL,
            "ImageNtHeader",
            HleCallDisposition::Handled,
            format!("ImageNtHeader -> +0x{nt_off:x}"),
            i64::from(ERROR_SUCCESS),
        );
        nt_ptr.cast_mut().cast::<c_void>()
    }

    /// `imagehlp.dll!MakeSureDirectoryPathExists` (strictly sandboxed denial).
    ///
    /// # Safety
    /// Non-null `dir_path` must point to a NUL-terminated ANSI/UTF-8 string.
    pub unsafe fn make_sure_directory_path_exists(&self, dir_path: *const u8) -> i32 {
        if !is_valid_guest_ptr(dir_path) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                IMAGEHLP_DLL,
                "MakeSureDirectoryPathExists",
                HleCallDisposition::Handled,
                "MakeSureDirectoryPathExists invalid pointer".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return 0;
        }
        // SAFETY: `dir_path` passed `is_valid_guest_ptr`.
        let label = unsafe { read_cstr_bounded(dir_path, 512) }.unwrap_or_default();
        self.set_last_error(ERROR_ACCESS_DENIED);
        self.record_call(
            IMAGEHLP_DLL,
            "MakeSureDirectoryPathExists",
            HleCallDisposition::Handled,
            format!("MakeSureDirectoryPathExists({label:?}) denied (sandbox)"),
            i64::from(ERROR_ACCESS_DENIED),
        );
        0
    }
}

// ---- Pure-Rust PE/COFF Checksum Helpers ----

/// Computed PE/COFF checksum summary (`CheckSumMappedFile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeChecksumResult {
    pub header_sum: u32,
    pub check_sum: u32,
    pub nt_offset: Option<usize>,
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    let addr = ptr as usize;
    let size = std::mem::size_of::<T>().max(1);
    addr >= MIN_VALID_GUEST_PTR
        && addr
            .checked_add(size)
            .is_some_and(|end| end <= MAX_GUEST_USER_ADDR)
}

#[inline]
fn read_le_u16(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Locates `(nt_offset, checksum_offset)` inside a PE32/PE32+ image buffer, if valid.
#[must_use]
pub fn find_pe_checksum_location(bytes: &[u8]) -> Option<(usize, usize)> {
    if bytes.len() < DOS_HEADER_SIZE {
        return None;
    }
    if read_le_u16(bytes, 0)? != IMAGE_DOS_SIGNATURE {
        return None;
    }
    let e_lfanew = read_le_u32(bytes, DOS_LFANEW_OFFSET)?;
    if !(DOS_HEADER_SIZE as u32..=MAX_E_LFANEW).contains(&e_lfanew) {
        return None;
    }
    let nt_off = e_lfanew as usize;
    let opt_off = nt_off.checked_add(NT_OPTIONAL_HEADER_OFFSET)?;
    if opt_off.checked_add(MIN_PE_OPTIONAL_HEADER_CHECKSUM_END)? > bytes.len() {
        return None;
    }
    if read_le_u32(bytes, nt_off)? != IMAGE_NT_SIGNATURE {
        return None;
    }
    let size_of_opt = read_le_u16(bytes, nt_off + NT_COFF_OFFSET + 16)? as usize;
    if size_of_opt < MIN_PE_OPTIONAL_HEADER_CHECKSUM_END {
        return None;
    }
    let opt_magic = read_le_u16(bytes, opt_off)?;
    if opt_magic != IMAGE_NT_OPTIONAL_HDR32_MAGIC && opt_magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
        return None;
    }
    let checksum_off = opt_off + OPTIONAL_HEADER_CHECKSUM_OFFSET;
    Some((nt_off, checksum_off))
}

#[inline]
fn accumulate_words_u16(bytes: &[u8], acc: &mut u64) {
    let mut chunks = bytes.chunks_exact(2);
    for pair in &mut chunks {
        *acc += u64::from(u16::from_le_bytes([pair[0], pair[1]]));
    }
    if let Some(&rem) = chunks.remainder().first() {
        *acc += u64::from(rem);
    }
}

/// Computes the standard PE/COFF 16-bit one's-complement checksum (`CheckSumMappedFile`).
#[must_use]
pub fn compute_pe_checksum(bytes: &[u8]) -> PeChecksumResult {
    let pe_loc = find_pe_checksum_location(bytes);
    let header_sum = pe_loc
        .and_then(|(_, cs_off)| read_le_u32(bytes, cs_off))
        .unwrap_or(0);

    let mut acc: u64 = 0;
    match pe_loc {
        Some((_, cs_off)) if cs_off % 2 == 0 => {
            accumulate_words_u16(&bytes[..cs_off], &mut acc);
            accumulate_words_u16(&bytes[cs_off + 4..], &mut acc);
        }
        Some((_, cs_off)) => {
            let skip_end = cs_off + 4;
            let mut i = 0usize;
            while i < bytes.len() {
                let b0 = if (cs_off..skip_end).contains(&i) {
                    0
                } else {
                    bytes[i]
                };
                let b1 = if i + 1 < bytes.len() && !(cs_off..skip_end).contains(&(i + 1)) {
                    bytes[i + 1]
                } else {
                    0
                };
                acc += u64::from(u16::from_le_bytes([b0, b1]));
                i += 2;
            }
        }
        None => {
            accumulate_words_u16(bytes, &mut acc);
        }
    }

    while acc > 0xFFFF {
        acc = (acc & 0xFFFF) + (acc >> 16);
    }
    let file_len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    let check_sum = (acc as u32).wrapping_add(file_len);

    PeChecksumResult {
        header_sum,
        check_sum,
        nt_offset: pe_loc.map(|(nt_off, _)| nt_off),
    }
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_win_verify_trust(
    hwnd: *mut c_void,
    pg_action_id: *mut Guid,
    p_wvt_data: *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `WinVerifyTrust` arguments.
    unsafe {
        default_os_ext()
            .wintrust_ext
            .win_verify_trust(hwnd, pg_action_id, p_wvt_data)
    }
});

win64_abi_fn!(hle_win_verify_trust_ex(
    hwnd: *mut c_void,
    pg_action_id: *mut Guid,
    p_win_trust_data: *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `WinVerifyTrustEx` arguments.
    unsafe {
        default_os_ext()
            .wintrust_ext
            .win_verify_trust_ex(hwnd, pg_action_id, p_win_trust_data)
    }
});

win64_abi_fn!(hle_wt_helper_prov_data_from_state_data(
    h_state_data: *mut c_void,
) -> *mut c_void {
    default_os_ext()
        .wintrust_ext
        .wt_helper_prov_data_from_state_data(h_state_data)
});

win64_abi_fn!(hle_wt_helper_get_prov_signer_from_chain(
    p_prov_data: *mut c_void,
    idx_signer: u32,
    f_counter_signer: i32,
    idx_counter_signer: u32,
) -> *mut c_void {
    default_os_ext()
        .wintrust_ext
        .wt_helper_get_prov_signer_from_chain(
            p_prov_data,
            idx_signer,
            f_counter_signer,
            idx_counter_signer,
        )
});

win64_abi_fn!(hle_wt_helper_get_prov_cert_from_chain(
    p_sgnr: *mut c_void,
    idx_cert: u32,
) -> *mut c_void {
    default_os_ext()
        .wintrust_ext
        .wt_helper_get_prov_cert_from_chain(p_sgnr, idx_cert)
});

win64_abi_fn!(hle_crypt_cat_admin_acquire_context(
    ph_cat_admin: *mut *mut c_void,
    pg_subsystem: *const Guid,
    dw_flags: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `CryptCATAdminAcquireContext` arguments.
    unsafe {
        default_os_ext()
            .wintrust_ext
            .crypt_cat_admin_acquire_context(ph_cat_admin, pg_subsystem, dw_flags)
    }
});

win64_abi_fn!(hle_crypt_cat_admin_acquire_context2(
    ph_cat_admin: *mut *mut c_void,
    pg_subsystem: *const Guid,
    pwsz_hash_algorithm: *const u16,
    p_strong_hash_policy: *const c_void,
    dw_flags: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `CryptCATAdminAcquireContext2` arguments.
    unsafe {
        default_os_ext()
            .wintrust_ext
            .crypt_cat_admin_acquire_context2(
                ph_cat_admin,
                pg_subsystem,
                pwsz_hash_algorithm,
                p_strong_hash_policy,
                dw_flags,
            )
    }
});

win64_abi_fn!(hle_crypt_cat_admin_release_context(
    h_cat_admin: *mut c_void,
    dw_flags: u32,
) -> i32 {
    default_os_ext()
        .wintrust_ext
        .crypt_cat_admin_release_context(h_cat_admin, dw_flags)
});

win64_abi_fn!(hle_crypt_cat_admin_enum_catalog_from_hash(
    h_cat_admin: *mut c_void,
    pb_hash: *const u8,
    cb_hash: u32,
    dw_flags: u32,
    ph_prev_cat_info: *mut *mut c_void,
) -> *mut c_void {
    // SAFETY: Caller passes Win64 `CryptCATAdminEnumCatalogFromHash` arguments.
    unsafe {
        default_os_ext()
            .wintrust_ext
            .crypt_cat_admin_enum_catalog_from_hash(
                h_cat_admin,
                pb_hash,
                cb_hash,
                dw_flags,
                ph_prev_cat_info,
            )
    }
});

win64_abi_fn!(hle_crypt_cat_admin_release_catalog_context(
    h_cat_admin: *mut c_void,
    h_cat_info: *mut c_void,
    dw_flags: u32,
) -> i32 {
    default_os_ext()
        .wintrust_ext
        .crypt_cat_admin_release_catalog_context(h_cat_admin, h_cat_info, dw_flags)
});

win64_abi_fn!(hle_crypt_cat_catalog_info_from_context(
    h_cat_info: *mut c_void,
    ps_cat_info: *mut c_void,
    dw_flags: u32,
) -> i32 {
    default_os_ext()
        .wintrust_ext
        .crypt_cat_catalog_info_from_context(h_cat_info, ps_cat_info, dw_flags)
});

win64_abi_fn!(hle_check_sum_mapped_file(
    base_address: *const c_void,
    file_length: u32,
    header_sum: *mut u32,
    check_sum: *mut u32,
) -> *mut c_void {
    // SAFETY: Caller passes Win64 `CheckSumMappedFile` arguments.
    unsafe {
        default_os_ext()
            .wintrust_ext
            .check_sum_mapped_file(base_address, file_length, header_sum, check_sum)
    }
});

win64_abi_fn!(hle_image_nt_header(base: *const c_void) -> *mut c_void {
    // SAFETY: Caller passes Win64 `ImageNtHeader` arguments.
    unsafe { default_os_ext().wintrust_ext.image_nt_header(base) }
});

win64_abi_fn!(hle_make_sure_directory_path_exists(dir_path: *const u8) -> i32 {
    // SAFETY: Caller passes Win64 `MakeSureDirectoryPathExists` arguments.
    unsafe {
        default_os_ext()
            .wintrust_ext
            .make_sure_directory_path_exists(dir_path)
    }
});

pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        ("wintrust.dll", "WinVerifyTrust") => hle_win_verify_trust as *const () as usize,
        ("wintrust.dll", "WinVerifyTrustEx") => hle_win_verify_trust_ex as *const () as usize,
        ("wintrust.dll", "WTHelperProvDataFromStateData") => {
            hle_wt_helper_prov_data_from_state_data as *const () as usize
        }
        ("wintrust.dll", "WTHelperGetProvSignerFromChain") => {
            hle_wt_helper_get_prov_signer_from_chain as *const () as usize
        }
        ("wintrust.dll", "WTHelperGetProvCertFromChain") => {
            hle_wt_helper_get_prov_cert_from_chain as *const () as usize
        }
        ("wintrust.dll", "CryptCATAdminAcquireContext") => {
            hle_crypt_cat_admin_acquire_context as *const () as usize
        }
        ("wintrust.dll", "CryptCATAdminAcquireContext2") => {
            hle_crypt_cat_admin_acquire_context2 as *const () as usize
        }
        ("wintrust.dll", "CryptCATAdminReleaseContext") => {
            hle_crypt_cat_admin_release_context as *const () as usize
        }
        ("wintrust.dll", "CryptCATAdminEnumCatalogFromHash") => {
            hle_crypt_cat_admin_enum_catalog_from_hash as *const () as usize
        }
        ("wintrust.dll", "CryptCATAdminReleaseCatalogContext") => {
            hle_crypt_cat_admin_release_catalog_context as *const () as usize
        }
        ("wintrust.dll", "CryptCATCatalogInfoFromContext") => {
            hle_crypt_cat_catalog_info_from_context as *const () as usize
        }
        ("imagehlp.dll", "CheckSumMappedFile") => hle_check_sum_mapped_file as *const () as usize,
        ("imagehlp.dll", "ImageNtHeader") => hle_image_nt_header as *const () as usize,
        ("imagehlp.dll", "MakeSureDirectoryPathExists") => {
            hle_make_sure_directory_path_exists as *const () as usize
        }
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
    use std::sync::atomic::AtomicU32 as TestAtomicU32;
    use std::sync::MutexGuard;

    static WINTRUST_ABI_TEST_LOCK: Mutex<()> = Mutex::new(());
    static HOOK_LAST_ERROR: TestAtomicU32 = TestAtomicU32::new(0);

    fn test_last_error_hook(code: u32) {
        HOOK_LAST_ERROR.store(code, Ordering::SeqCst);
    }

    struct ScopedDefaultGuard<'a> {
        _os_ext_lock: MutexGuard<'static, ()>,
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> ScopedDefaultGuard<'a> {
        fn acquire() -> Self {
            let os_ext_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
            let lock = WINTRUST_ABI_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ext = &default_os_ext().wintrust_ext;
            ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
            ext.attach_last_error_setter(Some(test_last_error_hook));
            Self {
                _os_ext_lock: os_ext_lock,
                _lock: lock,
            }
        }
    }

    impl Drop for ScopedDefaultGuard<'_> {
        fn drop(&mut self) {
            default_os_ext().wintrust_ext.detach_runtime_hooks();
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

    fn build_synthetic_pe64(e_lfanew: usize, total_len: usize, initial_checksum: u32) -> Vec<u8> {
        assert!(total_len >= e_lfanew + 24 + 240);
        let mut img = vec![0u8; total_len];
        img[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
        img[DOS_LFANEW_OFFSET..DOS_LFANEW_OFFSET + 4]
            .copy_from_slice(&(e_lfanew as u32).to_le_bytes());

        img[e_lfanew..e_lfanew + 4].copy_from_slice(&IMAGE_NT_SIGNATURE.to_le_bytes());
        let coff = e_lfanew + NT_COFF_OFFSET;
        img[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
        img[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        img[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
        img[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // Characteristics

        let opt = e_lfanew + NT_OPTIONAL_HEADER_OFFSET;
        img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        // Add sample deterministic payload bytes across headers/body to exercise 16-bit carries.
        img[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
        img[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
        img[opt + 60..opt + 64].copy_from_slice(&0x0400u32.to_le_bytes()); // SizeOfHeaders
        img[opt + OPTIONAL_HEADER_CHECKSUM_OFFSET..opt + OPTIONAL_HEADER_CHECKSUM_OFFSET + 4]
            .copy_from_slice(&initial_checksum.to_le_bytes());
        if total_len > 0x208 {
            img[0x200..0x208].copy_from_slice(&[0xFF, 0xFF, 0x34, 0x12, 0xAB, 0xCD, 0x05, 0x00]);
        }
        img
    }

    #[test]
    fn wintrust_and_imagehlp_classification_and_export_registration() {
        let expected: &[(&str, &str)] = &[
            ("wintrust.dll", "WinVerifyTrust"),
            ("wintrust.dll", "WinVerifyTrustEx"),
            ("wintrust.dll", "WTHelperProvDataFromStateData"),
            ("wintrust.dll", "WTHelperGetProvSignerFromChain"),
            ("wintrust.dll", "WTHelperGetProvCertFromChain"),
            ("wintrust.dll", "CryptCATAdminAcquireContext"),
            ("wintrust.dll", "CryptCATAdminAcquireContext2"),
            ("wintrust.dll", "CryptCATAdminReleaseContext"),
            ("wintrust.dll", "CryptCATAdminEnumCatalogFromHash"),
            ("wintrust.dll", "CryptCATAdminReleaseCatalogContext"),
            ("wintrust.dll", "CryptCATCatalogInfoFromContext"),
            ("imagehlp.dll", "CheckSumMappedFile"),
            ("imagehlp.dll", "ImageNtHeader"),
            ("imagehlp.dll", "MakeSureDirectoryPathExists"),
        ];

        for &(dll, sym) in expected {
            let stem = dll.strip_suffix(".dll").unwrap_or(dll);
            assert_eq!(
                classify_win64_os_symbol(stem, sym),
                Some(ImportResolution::HleImplemented),
                "classify_win64_os_symbol failed for {dll}!{sym}"
            );
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented,
                "classify_import failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup_win64_os_export for {dll}!{sym}"
            );
        }

        assert_eq!(classify_win64_os_symbol("wintrust", "UnknownTrustFn"), None);
        assert!(lookup_win64_os_export("imagehlp.dll", "UnknownImageHlpFn").is_none());
    }

    #[test]
    fn wintrust_winverifytrust_and_helper_offline_denial() {
        let _guard = ScopedDefaultGuard::acquire();
        let rec = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "wintrust-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        default_os_ext()
            .wintrust_ext
            .attach_recorder(Arc::clone(&rec));

        let verify: abi_fn!(fn(*mut c_void, *mut Guid, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "WinVerifyTrust").unwrap() as usize,
            )
        };
        let verify_ex: abi_fn!(fn(*mut c_void, *mut Guid, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "WinVerifyTrustEx").unwrap() as usize,
            )
        };
        let prov_from_state: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "WTHelperProvDataFromStateData").unwrap()
                    as usize,
            )
        };
        let signer_from_chain: abi_fn!(fn(*mut c_void, u32, i32, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "WTHelperGetProvSignerFromChain").unwrap()
                    as usize,
            )
        };
        let cert_from_chain: abi_fn!(fn(*mut c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "WTHelperGetProvCertFromChain").unwrap()
                    as usize,
            )
        };

        let mut action_guid = Guid::new(
            0x00AA_C56B,
            0xCD44,
            0x11D0,
            [0x8C, 0xC2, 0, 0xC0, 0x4F, 0xC2, 0x95, 0xEE],
        );
        let mut dummy_wvt_data = [0u64; 12];

        unsafe {
            // Invalid pointers are rejected cleanly.
            assert_eq!(
                verify(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    dummy_wvt_data.as_mut_ptr().cast()
                ),
                E_INVALIDARG
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(
                verify_ex(ptr::null_mut(), &mut action_guid, ptr::null_mut()),
                E_INVALIDARG
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // Valid pointers with NULL or INVALID_HANDLE_VALUE hwnd return TRUST_E_NOSIGNATURE.
            let res = verify(
                ptr::null_mut(),
                &mut action_guid,
                dummy_wvt_data.as_mut_ptr().cast(),
            );
            assert_eq!(res as u32, TRUST_E_NOSIGNATURE);
            assert_eq!(thread_last_error(), TRUST_E_NOSIGNATURE);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), TRUST_E_NOSIGNATURE);

            let res_ex = verify_ex(
                usize::MAX as *mut c_void,
                &mut action_guid,
                dummy_wvt_data.as_mut_ptr().cast(),
            );
            assert_eq!(res_ex as u32, TRUST_E_NOSIGNATURE);
            assert_eq!(thread_last_error(), TRUST_E_NOSIGNATURE);

            // WTHelper* functions always return NULL safely.
            assert!(prov_from_state(ptr::null_mut()).is_null());
            assert!(prov_from_state(0x20000usize as *mut c_void).is_null());
            assert!(signer_from_chain(ptr::null_mut(), 0, 0, 0).is_null());
            assert!(signer_from_chain(dummy_wvt_data.as_mut_ptr().cast(), 0, 0, 0).is_null());
            assert!(cert_from_chain(ptr::null_mut(), 0).is_null());
            assert!(cert_from_chain(dummy_wvt_data.as_mut_ptr().cast(), 0).is_null());
        }

        let snap = rec.snapshot(16);
        assert_eq!(snap.rows_lost, 0);
        let summary = snap.to_summary_json();
        assert!(summary.contains("wintrust.dll"));
        assert!(summary.contains("WinVerifyTrust"));
        assert!(summary.contains("WinVerifyTrustEx"));
    }

    #[test]
    fn wintrust_cat_admin_context_lifecycle_and_reset() {
        let _guard = ScopedDefaultGuard::acquire();

        let acquire: abi_fn!(fn(*mut *mut c_void, *const Guid, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "CryptCATAdminAcquireContext").unwrap()
                    as usize,
            )
        };
        let acquire2: abi_fn!(
            fn(*mut *mut c_void, *const Guid, *const u16, *const c_void, u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "CryptCATAdminAcquireContext2").unwrap()
                    as usize,
            )
        };
        let release: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "CryptCATAdminReleaseContext").unwrap()
                    as usize,
            )
        };
        let enum_cat: abi_fn!(
            fn(*mut c_void, *const u8, u32, u32, *mut *mut c_void) -> *mut c_void
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "CryptCATAdminEnumCatalogFromHash").unwrap()
                    as usize,
            )
        };
        let release_cat: abi_fn!(fn(*mut c_void, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "CryptCATAdminReleaseCatalogContext")
                    .unwrap() as usize,
            )
        };
        let cat_info: abi_fn!(fn(*mut c_void, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wintrust.dll", "CryptCATCatalogInfoFromContext").unwrap()
                    as usize,
            )
        };

        let mut h_admin: *mut c_void = ptr::null_mut();
        let mut h_admin2: *mut c_void = ptr::null_mut();
        let subsystem = Guid::new(
            0xF750_E6C3,
            0x38EE,
            0x11D1,
            [0x85, 0xE5, 0, 0xC0, 0x4F, 0xC2, 0x95, 0xEE],
        );
        let sha256_w: Vec<u16> = "SHA256\0".encode_utf16().collect();
        let digest = [0x11u8; 32];

        unsafe {
            assert_eq!(acquire(ptr::null_mut(), ptr::null(), 0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(acquire(&mut h_admin, ptr::null(), 0), 1);
            assert!(!h_admin.is_null());
            assert_eq!(default_os_ext().wintrust_ext.open_cat_admin_count(), 1);

            assert_eq!(
                acquire2(&mut h_admin2, &subsystem, sha256_w.as_ptr(), ptr::null(), 0),
                1
            );
            assert!(!h_admin2.is_null());
            assert_ne!(h_admin, h_admin2);
            assert_eq!(default_os_ext().wintrust_ext.open_cat_admin_count(), 2);

            let mut prev_info = 0x1234_5678usize as *mut c_void;
            assert!(enum_cat(
                h_admin,
                digest.as_ptr(),
                digest.len() as u32,
                0,
                &mut prev_info
            )
            .is_null());
            assert!(prev_info.is_null());
            assert_eq!(thread_last_error(), ERROR_NOT_FOUND);

            // Invalid handle/hash rejection on EnumCatalogFromHash.
            assert!(enum_cat(
                0xDEAD_BEEFusize as *mut c_void,
                digest.as_ptr(),
                digest.len() as u32,
                0,
                ptr::null_mut(),
            )
            .is_null());
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(release_cat(h_admin, ptr::null_mut(), 0), 1);
            assert_eq!(thread_last_error(), ERROR_SUCCESS);

            let mut info_buf = [0u8; 64];
            assert_eq!(
                cat_info(0x20000usize as *mut c_void, info_buf.as_mut_ptr().cast(), 0),
                0
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // Release h_admin, verify double-release and bogus handle rejection.
            assert_eq!(release(h_admin, 0), 1);
            assert_eq!(thread_last_error(), ERROR_SUCCESS);
            assert_eq!(release(h_admin, 0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(release(ptr::null_mut(), 0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(release(0x5754_FFFFusize as *mut c_void, 0), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
        }

        // Verify Win64OsExtContext::detach_runtime_hooks / reset clears remaining handles.
        assert_eq!(default_os_ext().wintrust_ext.open_cat_admin_count(), 1);
        let isolated = Win64OsExtContext::new();
        let mut isolated_h: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                isolated.wintrust_ext.crypt_cat_admin_acquire_context(
                    &mut isolated_h,
                    ptr::null(),
                    0
                ),
                1
            );
        }
        assert_eq!(isolated.wintrust_ext.open_cat_admin_count(), 1);
        isolated.wintrust_ext.reset();
        assert_eq!(isolated.wintrust_ext.open_cat_admin_count(), 0);
        assert_eq!(
            isolated
                .wintrust_ext
                .crypt_cat_admin_release_context(isolated_h, 0),
            0
        );
    }

    #[test]
    fn imagehlp_checksum_mapped_file_pe64_roundtrip_and_non_pe() {
        let _guard = ScopedDefaultGuard::acquire();

        let checksum_fn: abi_fn!(fn(*const c_void, u32, *mut u32, *mut u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imagehlp.dll", "CheckSumMappedFile").unwrap() as usize,
            )
        };
        let nt_hdr_fn: abi_fn!(fn(*const c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imagehlp.dll", "ImageNtHeader").unwrap() as usize,
            )
        };
        let mkdir_fn: abi_fn!(fn(*const u8) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imagehlp.dll", "MakeSureDirectoryPathExists").unwrap()
                    as usize,
            )
        };

        // 1. Construct a synthetic PE64 image with initial CheckSum = 0x11223344.
        let e_lfanew = 0x80usize;
        let mut pe = build_synthetic_pe64(e_lfanew, 0x241, 0x1122_3344);
        // Compute expected 16-bit end-around-carry checksum independently by reference loop.
        let cs_off = e_lfanew + NT_OPTIONAL_HEADER_OFFSET + OPTIONAL_HEADER_CHECKSUM_OFFSET;
        let mut expected_sum: u32 = 0;
        let mut idx = 0usize;
        while idx < pe.len() {
            let b0 = if (cs_off..cs_off + 4).contains(&idx) {
                0
            } else {
                pe[idx]
            };
            let b1 = if idx + 1 < pe.len() && !(cs_off..cs_off + 4).contains(&(idx + 1)) {
                pe[idx + 1]
            } else {
                0
            };
            expected_sum += u32::from(u16::from_le_bytes([b0, b1]));
            expected_sum = (expected_sum & 0xFFFF) + (expected_sum >> 16);
            idx += 2;
        }
        expected_sum = (expected_sum & 0xFFFF) + (expected_sum >> 16);
        let expected_total = expected_sum + (pe.len() as u32);

        let mut hdr_sum = 0u32;
        let mut calc_sum = 0u32;
        unsafe {
            let nt_ptr = checksum_fn(
                pe.as_ptr().cast(),
                pe.len() as u32,
                &mut hdr_sum,
                &mut calc_sum,
            );
            assert_eq!(nt_ptr, pe.as_ptr().add(e_lfanew).cast_mut().cast());
            assert_eq!(thread_last_error(), ERROR_SUCCESS);
            assert_eq!(hdr_sum, 0x1122_3344);
            assert_eq!(calc_sum, expected_total);

            // Roundtrip: write calculated CheckSum back into PE64 header -> HeaderSum == CheckSum.
            pe[cs_off..cs_off + 4].copy_from_slice(&calc_sum.to_le_bytes());
            let mut hdr_sum_rt = 0u32;
            let mut calc_sum_rt = 0u32;
            let nt_ptr_rt = checksum_fn(
                pe.as_ptr().cast(),
                pe.len() as u32,
                &mut hdr_sum_rt,
                &mut calc_sum_rt,
            );
            assert_eq!(nt_ptr_rt, pe.as_ptr().add(e_lfanew).cast_mut().cast());
            assert_eq!(hdr_sum_rt, expected_total);
            assert_eq!(calc_sum_rt, expected_total);

            // ImageNtHeader valid vs non-PE vs null.
            assert_eq!(
                nt_hdr_fn(pe.as_ptr().cast()),
                pe.as_ptr().add(e_lfanew).cast_mut().cast()
            );
            assert_eq!(thread_last_error(), ERROR_SUCCESS);

            assert!(nt_hdr_fn(ptr::null()).is_null());
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            let mut bad_pe = pe.clone();
            bad_pe[e_lfanew] = b'X';
            assert!(nt_hdr_fn(bad_pe.as_ptr().cast()).is_null());
            assert_eq!(thread_last_error(), ERROR_BAD_FORMAT);

            let non_pe = [0xFFu8, 0xFF, 0x02, 0x00];
            let mut non_pe_hdr = 99u32;
            let mut non_pe_calc = 0u32;
            assert!(checksum_fn(
                non_pe.as_ptr().cast(),
                non_pe.len() as u32,
                &mut non_pe_hdr,
                &mut non_pe_calc,
            )
            .is_null());
            assert_eq!(non_pe_hdr, 0);
            // 0xFFFF + 0x0002 -> fold = 2, + 4 = 6.
            assert_eq!(non_pe_calc, 6);

            // Null/zero inputs -> NULL + ERROR_INVALID_PARAMETER.
            assert!(checksum_fn(ptr::null(), 16, &mut non_pe_hdr, &mut non_pe_calc).is_null());
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
            assert!(
                checksum_fn(pe.as_ptr().cast(), 0, &mut non_pe_hdr, &mut non_pe_calc).is_null()
            );
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);

            // MakeSureDirectoryPathExists strictly denied without touching host FS.
            let dir = c"C:\\Temp\\AnotherLayerDeniedDir\\";
            assert_eq!(mkdir_fn(dir.as_ptr().cast()), 0);
            assert_eq!(thread_last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(mkdir_fn(ptr::null()), 0);
            assert_eq!(thread_last_error(), ERROR_INVALID_PARAMETER);
        }
    }
}
