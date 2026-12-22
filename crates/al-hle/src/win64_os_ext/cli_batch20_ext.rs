//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch20_ext`):
//! closes missing Win64 exports discovered during CLI Batch 20:
//! - `kernel32.dll!lstrcmpA` (unlocks `wizer.exe`)
//! - `kernel32.dll!GetConsoleScreenBufferInfoEx` (unlocks `edit.exe`)
//! - `kernel32.dll!OpenJobObjectW` (helps `pitchfork.exe`)
//! - `ntdll.dll!NtOpenProcess` (unlocks `cargo-about.exe`)
//! - `netapi32.dll!NetLocalGroupEnum` (unlocks `binsider.exe`)
//! - `iphlpapi.dll!GetIpForwardTable2` (unlocks `naabu.exe`)
//! - `iphlpapi.dll!GetExtendedTcpTable` (helps `pitchfork.exe`)
//! - `iphlpapi.dll!GetExtendedUdpTable` (helps `pitchfork.exe`)
//! - `advapi32.dll!CryptImportKey` (unlocks `feroxbuster.exe`)
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::default_os_ext;
use super::godot_kernel32_batch6::ConsoleScreenBufferInfo;
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const NETAPI32_DLL: &str = "netapi32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const NERR_SUCCESS: u32 = 0;
const NTE_BAD_DATA: u32 = 0x8009_0005;

const NTSTATUS_INVALID_CID: i32 = 0xC000_000Bu32 as i32;
const NTSTATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;
const NTSTATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;

const MAX_LSTRCMP_BYTES: usize = 1024 * 1024;
const AF_UNSPEC: u16 = 0;
const AF_INET: u16 = 2;
const AF_INET6: u16 = 23;

const DEFAULT_POPUP_ATTRIBUTES: u16 = 0x00F5;
const CONSOLE_SCREEN_BUFFER_INFOEX_SIZE: u32 = 96;

/// Classic Windows console 16-color palette (COLORREF 0x00BBGGRR).
const DEFAULT_COLOR_TABLE: [u32; 16] = [
    0x0000_0000, // black
    0x0080_0000, // dark blue
    0x0000_8000, // dark green
    0x0080_8000, // dark cyan
    0x0000_0080, // dark red
    0x0080_0080, // dark magenta
    0x0000_8080, // dark yellow
    0x00C0_C0C0, // gray
    0x0080_8080, // dark gray
    0x00FF_0000, // blue
    0x0000_FF00, // green
    0x00FF_FF00, // cyan
    0x0000_00FF, // red
    0x00FF_00FF, // magenta
    0x0000_FFFF, // yellow
    0x00FF_FFFF, // white
];

/// Win64 ABI `CONSOLE_SCREEN_BUFFER_INFOEX` (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ConsoleScreenBufferInfoEx {
    pub cb_size: u32,
    pub dw_size: [i16; 2],
    pub dw_cursor_position: [i16; 2],
    pub w_attributes: u16,
    pub sr_window: [i16; 4],
    pub dw_maximum_window_size: [i16; 2],
    pub w_popup_attributes: u16,
    pub b_fullscreen_supported: i32,
    pub color_table: [u32; 16],
}

/// Win64 ABI `CLIENT_ID` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NtClientId {
    pub unique_process: usize,
    pub unique_thread: usize,
}

macro_rules! cli20_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch20_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch20_ext`).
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

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

/// Sandboxed pure-Rust state for `cli_batch20_ext`.
#[derive(Debug)]
pub struct CliBatch20State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for CliBatch20State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch20State {
    /// Creates an isolated state instance for `cli_batch20_ext`.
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

    /// Returns the most recent Win32 status code recorded by `cli_batch20_ext`.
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

// ---- 1. kernel32.dll ----

cli20_abi_fn!(pub hle_lstrcmp_a(
    lp_string1: *const u8,
    lp_string2: *const u8,
) -> i32 {
    let st = &default_os_ext().cli_batch20_ext;
    st.record_call(KERNEL32_DLL, "lstrcmpA", HleCallDisposition::Handled);

    let p1_valid = is_valid_guest_ptr(lp_string1);
    let p2_valid = is_valid_guest_ptr(lp_string2);
    if !p1_valid && !p2_valid {
        return 0;
    }
    if !p1_valid {
        return -1;
    }
    if !p2_valid {
        return 1;
    }

    for i in 0..MAX_LSTRCMP_BYTES {
        // SAFETY: Both pointers passed `is_valid_guest_ptr` and scanning stops at NUL or bound.
        let b1 = unsafe { ptr::read_unaligned(lp_string1.add(i)) };
        let b2 = unsafe { ptr::read_unaligned(lp_string2.add(i)) };
        if b1 != b2 {
            return i32::from(b1) - i32::from(b2);
        }
        if b1 == 0 {
            return 0;
        }
    }
    0
});

cli20_abi_fn!(pub hle_get_console_screen_buffer_info_ex(
    h_console_output: *mut c_void,
    lp_info_ex: *mut ConsoleScreenBufferInfoEx,
) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch20_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetConsoleScreenBufferInfoEx",
        HleCallDisposition::Handled,
    );

    if !is_valid_guest_mut_ptr(lp_info_ex) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    // SAFETY: Caller passes a valid writable `CONSOLE_SCREEN_BUFFER_INFOEX`.
    let caller_size = unsafe { ptr::read_unaligned(&raw const (*lp_info_ex).cb_size) };
    if caller_size < CONSOLE_SCREEN_BUFFER_INFOEX_SIZE {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let mut base = ConsoleScreenBufferInfo {
        dw_size: super::godot_kernel32_batch6::Coord { x: 0, y: 0 },
        dw_cursor_position: super::godot_kernel32_batch6::Coord { x: 0, y: 0 },
        w_attributes: 0,
        sr_window: super::godot_kernel32_batch6::SmallRect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        dw_maximum_window_size: super::godot_kernel32_batch6::Coord { x: 0, y: 0 },
    };
    let ok = unsafe {
        os.godot_kernel32_batch6
            .get_console_screen_buffer_info(h_console_output, &raw mut base)
    };
    if ok == 0 {
        return 0;
    }

    let info_ex = ConsoleScreenBufferInfoEx {
        cb_size: CONSOLE_SCREEN_BUFFER_INFOEX_SIZE,
        dw_size: [base.dw_size.x, base.dw_size.y],
        dw_cursor_position: [base.dw_cursor_position.x, base.dw_cursor_position.y],
        w_attributes: base.w_attributes,
        sr_window: [
            base.sr_window.left,
            base.sr_window.top,
            base.sr_window.right,
            base.sr_window.bottom,
        ],
        dw_maximum_window_size: [base.dw_maximum_window_size.x, base.dw_maximum_window_size.y],
        w_popup_attributes: DEFAULT_POPUP_ATTRIBUTES,
        b_fullscreen_supported: 0,
        color_table: DEFAULT_COLOR_TABLE,
    };
    // SAFETY: `lp_info_ex` passed `is_valid_guest_mut_ptr` and `cb_size >= 96`.
    unsafe { ptr::write_unaligned(lp_info_ex, info_ex) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli20_abi_fn!(pub hle_open_job_object_w(
    _dw_desired_access: u32,
    _b_inherit_handle: i32,
    _lp_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch20_ext;
    st.record_call(KERNEL32_DLL, "OpenJobObjectW", HleCallDisposition::Handled);
    // Sandboxed runtime never exposes external job objects.
    st.set_last_error(ERROR_FILE_NOT_FOUND);
    ptr::null_mut()
});

// ---- 2. ntdll.dll ----

cli20_abi_fn!(pub hle_nt_open_process(
    process_handle: *mut usize,
    _desired_access: u32,
    _object_attributes: *const c_void,
    client_id: *const NtClientId,
) -> i32 {
    let st = &default_os_ext().cli_batch20_ext;
    st.record_call(NTDLL_DLL, "NtOpenProcess", HleCallDisposition::Handled);

    if !is_valid_guest_mut_ptr(process_handle) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // SAFETY: `process_handle` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(process_handle, 0) };

    if !is_valid_guest_ptr(client_id) {
        return NTSTATUS_INVALID_CID;
    }
    // Sandboxed runtime does not open host or foreign processes.
    NTSTATUS_ACCESS_DENIED
});

// ---- 3. netapi32.dll ----

cli20_abi_fn!(pub hle_net_local_group_enum(
    servername: *const u16,
    _level: u32,
    bufptr: *mut *mut u8,
    _prefmaxlen: u32,
    entriesread: *mut u32,
    totalentries: *mut u32,
    resumehandle: *mut usize,
) -> u32 {
    let st = &default_os_ext().cli_batch20_ext;
    st.record_call(
        NETAPI32_DLL,
        "NetLocalGroupEnum",
        HleCallDisposition::Handled,
    );

    if !servername.is_null() && !is_valid_guest_ptr(servername) {
        return ERROR_INVALID_PARAMETER;
    }
    if !is_valid_guest_mut_ptr(bufptr)
        || !is_valid_guest_mut_ptr(entriesread)
        || !is_valid_guest_mut_ptr(totalentries)
    {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Output pointers passed `is_valid_guest_mut_ptr`.
    unsafe {
        ptr::write_unaligned(bufptr, ptr::null_mut());
        ptr::write_unaligned(entriesread, 0);
        ptr::write_unaligned(totalentries, 0);
        if is_valid_guest_mut_ptr(resumehandle) {
            ptr::write_unaligned(resumehandle, 0);
        }
    }
    NERR_SUCCESS
});

// ---- 4. iphlpapi.dll ----

cli20_abi_fn!(pub hle_get_ip_forward_table2(
    family: u16,
    table: *mut *mut c_void,
) -> u32 {
    let os = default_os_ext();
    let st = &os.cli_batch20_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "GetIpForwardTable2",
        HleCallDisposition::Handled,
    );

    if !is_valid_guest_mut_ptr(table) {
        return ERROR_INVALID_PARAMETER;
    }
    if !matches!(family, AF_UNSPEC | AF_INET | AF_INET6) {
        return ERROR_INVALID_PARAMETER;
    }

    // MIB_IPFORWARD_TABLE2 header (16 bytes: NumEntries = 0, pad = 0).
    let mut words = vec![0u64; 2].into_boxed_slice();
    let ptr_val = words.as_mut_ptr().cast::<c_void>();
    os.cli_batch3_ext
        .register_mib_table(ptr_val as usize, words);
    // SAFETY: `table` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(table, ptr_val) };
    ERROR_SUCCESS
});

fn empty_extended_socket_table(
    dll: &str,
    sym: &str,
    p_table: *mut c_void,
    pdw_size: *mut u32,
) -> u32 {
    let st = &default_os_ext().cli_batch20_ext;
    st.record_call(dll, sym, HleCallDisposition::Handled);

    if !is_valid_guest_mut_ptr(pdw_size) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: `pdw_size` passed `is_valid_guest_mut_ptr`.
    let cap = unsafe { ptr::read_unaligned(pdw_size) };
    if !is_valid_guest_mut_ptr(p_table) || cap < 8 {
        unsafe { ptr::write_unaligned(pdw_size, 8) };
        return ERROR_INSUFFICIENT_BUFFER;
    }
    // Write `dwNumEntries = 0` and 4 bytes of padding.
    // SAFETY: `p_table` passed `is_valid_guest_mut_ptr` and `cap >= 8`.
    unsafe {
        ptr::write_unaligned(p_table.cast::<u64>(), 0u64);
        ptr::write_unaligned(pdw_size, 8);
    }
    ERROR_SUCCESS
}

cli20_abi_fn!(pub hle_get_extended_tcp_table(
    p_tcp_table: *mut c_void,
    pdw_size: *mut u32,
    _b_order: i32,
    _ul_af: u32,
    _table_class: u32,
    _reserved: u32,
) -> u32 {
    empty_extended_socket_table(IPHLPAPI_DLL, "GetExtendedTcpTable", p_tcp_table, pdw_size)
});

cli20_abi_fn!(pub hle_get_extended_udp_table(
    p_udp_table: *mut c_void,
    pdw_size: *mut u32,
    _b_order: i32,
    _ul_af: u32,
    _table_class: u32,
    _reserved: u32,
) -> u32 {
    empty_extended_socket_table(IPHLPAPI_DLL, "GetExtendedUdpTable", p_udp_table, pdw_size)
});

// ---- 5. advapi32.dll ----

cli20_abi_fn!(pub hle_crypt_import_key(
    _h_prov: usize,
    pb_data: *const u8,
    dw_data_len: u32,
    _h_pub_key: usize,
    _dw_flags: u32,
    ph_key: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch20_ext;
    st.record_call(ADVAPI32_DLL, "CryptImportKey", HleCallDisposition::Stubbed);

    if is_valid_guest_mut_ptr(ph_key) {
        // SAFETY: `ph_key` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(ph_key, 0) };
    }
    if dw_data_len == 0 || !is_valid_guest_ptr(pb_data) || !is_valid_guest_mut_ptr(ph_key) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(NTE_BAD_DATA);
    0
});

/// Classifies `cli_batch20_ext` exports for static PE64 import auditing.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (KERNEL32_DLL, "lstrcmpA" | "GetConsoleScreenBufferInfoEx" | "OpenJobObjectW")
        | (NTDLL_DLL, "NtOpenProcess")
        | (NETAPI32_DLL, "NetLocalGroupEnum")
        | (IPHLPAPI_DLL, "GetIpForwardTable2" | "GetExtendedTcpTable" | "GetExtendedUdpTable") => {
            Some(ImportResolution::HleImplemented)
        }
        (ADVAPI32_DLL, "CryptImportKey") => Some(ImportResolution::HleStubbed),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer for `cli_batch20_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (KERNEL32_DLL, "lstrcmpA") => hle_lstrcmp_a as *const () as usize,
        (KERNEL32_DLL, "GetConsoleScreenBufferInfoEx") => {
            hle_get_console_screen_buffer_info_ex as *const () as usize
        }
        (KERNEL32_DLL, "OpenJobObjectW") => hle_open_job_object_w as *const () as usize,
        (NTDLL_DLL, "NtOpenProcess") => hle_nt_open_process as *const () as usize,
        (NETAPI32_DLL, "NetLocalGroupEnum") => hle_net_local_group_enum as *const () as usize,
        (IPHLPAPI_DLL, "GetIpForwardTable2") => hle_get_ip_forward_table2 as *const () as usize,
        (IPHLPAPI_DLL, "GetExtendedTcpTable") => hle_get_extended_tcp_table as *const () as usize,
        (IPHLPAPI_DLL, "GetExtendedUdpTable") => hle_get_extended_udp_table as *const () as usize,
        (ADVAPI32_DLL, "CryptImportKey") => hle_crypt_import_key as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::cli_batch3_ext::hle_free_mib_table;
    use crate::win64_os_ext::lock_global_os_ext_for_test;
    use std::mem::size_of;

    #[test]
    fn cli_batch20_struct_sizes_match_win64_abi() {
        assert_eq!(size_of::<ConsoleScreenBufferInfoEx>(), 96);
        assert_eq!(size_of::<NtClientId>(), 16);
    }

    #[test]
    fn cli_batch20_exports_classify_and_resolve() {
        let handled = [
            ("kernel32.dll", "lstrcmpA"),
            ("kernel32.dll", "GetConsoleScreenBufferInfoEx"),
            ("kernel32.dll", "OpenJobObjectW"),
            ("ntdll.dll", "NtOpenProcess"),
            ("netapi32.dll", "NetLocalGroupEnum"),
            ("iphlpapi.dll", "GetIpForwardTable2"),
            ("iphlpapi.dll", "GetExtendedTcpTable"),
            ("iphlpapi.dll", "GetExtendedUdpTable"),
        ];
        for (dll, sym) in handled {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "expected HleImplemented for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "expected lookup_export hit for {dll}!{sym}"
            );
        }
        assert_eq!(
            classify_export("advapi32.dll", "CryptImportKey"),
            Some(ImportResolution::HleStubbed)
        );
        assert!(lookup_export("advapi32.dll", "CryptImportKey").is_some());
        assert!(lookup_export("kernel32.dll", "__nonexistent_cli20__").is_none());
    }

    #[test]
    fn cli_batch20_lstrcmp_a_and_open_job_object_w() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch20_ext.reset();
        os.cli_batch_ext.reset();

        unsafe {
            assert_eq!(hle_lstrcmp_a(ptr::null(), ptr::null()), 0);
            assert!(hle_lstrcmp_a(ptr::null(), c"a".as_ptr().cast::<u8>()) < 0);
            assert!(hle_lstrcmp_a(c"a".as_ptr().cast::<u8>(), ptr::null()) > 0);
            assert_eq!(
                hle_lstrcmp_a(
                    c"alpha".as_ptr().cast::<u8>(),
                    c"alpha".as_ptr().cast::<u8>()
                ),
                0
            );
            assert!(
                hle_lstrcmp_a(
                    c"alpha".as_ptr().cast::<u8>(),
                    c"beta".as_ptr().cast::<u8>()
                ) < 0
            );
            assert!(hle_lstrcmp_a(c"zoo".as_ptr().cast::<u8>(), c"ant".as_ptr().cast::<u8>()) > 0);

            let job = hle_open_job_object_w(0, 0, ptr::null());
            assert!(job.is_null());
            assert_eq!(os.cli_batch20_ext.last_error(), ERROR_FILE_NOT_FOUND);
        }
    }

    #[test]
    fn cli_batch20_console_info_ex_and_nt_open_process() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch20_ext.reset();
        os.cli_batch_ext.reset();

        let mut info = ConsoleScreenBufferInfoEx {
            cb_size: 0,
            dw_size: [0, 0],
            dw_cursor_position: [0, 0],
            w_attributes: 0,
            sr_window: [0, 0, 0, 0],
            dw_maximum_window_size: [0, 0],
            w_popup_attributes: 0,
            b_fullscreen_supported: 1,
            color_table: [0; 16],
        };
        let stdout_handle = os.godot_kernel32_batch6.get_std_handle(-11);

        unsafe {
            // Too-small cbSize fails cleanly.
            assert_eq!(
                hle_get_console_screen_buffer_info_ex(stdout_handle, &raw mut info),
                0
            );
            assert_eq!(os.cli_batch20_ext.last_error(), ERROR_INVALID_PARAMETER);

            info.cb_size = CONSOLE_SCREEN_BUFFER_INFOEX_SIZE;
            assert_eq!(
                hle_get_console_screen_buffer_info_ex(stdout_handle, &raw mut info),
                1
            );
            assert_eq!(info.cb_size, 96);
            assert_eq!(info.dw_size[0], 120);
            assert_eq!(info.w_popup_attributes, DEFAULT_POPUP_ATTRIBUTES);
            assert_eq!(info.color_table[15], 0x00FF_FFFF);

            let mut handle = 0xDEADusize;
            assert_eq!(
                hle_nt_open_process(ptr::null_mut(), 0, ptr::null(), ptr::null()),
                NTSTATUS_INVALID_PARAMETER
            );
            assert_eq!(
                hle_nt_open_process(&raw mut handle, 0, ptr::null(), ptr::null()),
                NTSTATUS_INVALID_CID
            );
            assert_eq!(handle, 0);

            let cid = NtClientId {
                unique_process: 4242,
                unique_thread: 0,
            };
            assert_eq!(
                hle_nt_open_process(&raw mut handle, 0x0400, ptr::null(), &raw const cid),
                NTSTATUS_ACCESS_DENIED
            );
            assert_eq!(handle, 0);
        }
    }

    #[test]
    fn cli_batch20_net_ip_and_crypt_exports() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch20_ext.reset();
        os.cli_batch_ext.reset();

        unsafe {
            let mut buf: *mut u8 = usize::MAX as *mut u8;
            let mut read = 99u32;
            let mut total = 99u32;
            let mut resume = 77usize;
            assert_eq!(
                hle_net_local_group_enum(
                    ptr::null(),
                    0,
                    &raw mut buf,
                    u32::MAX,
                    &raw mut read,
                    &raw mut total,
                    &raw mut resume
                ),
                NERR_SUCCESS
            );
            assert!(buf.is_null());
            assert_eq!(read, 0);
            assert_eq!(total, 0);
            assert_eq!(resume, 0);

            let mut fwd: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_get_ip_forward_table2(99, &raw mut fwd),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                hle_get_ip_forward_table2(AF_INET, &raw mut fwd),
                ERROR_SUCCESS
            );
            assert!(!fwd.is_null());
            assert_eq!(ptr::read_unaligned(fwd.cast::<u32>()), 0);
            hle_free_mib_table(fwd);

            let mut sz = 0u32;
            assert_eq!(
                hle_get_extended_tcp_table(ptr::null_mut(), &raw mut sz, 0, 2, 5, 0),
                ERROR_INSUFFICIENT_BUFFER
            );
            assert_eq!(sz, 8);
            let mut tbl = [0xAAu8; 8];
            assert_eq!(
                hle_get_extended_tcp_table(tbl.as_mut_ptr().cast(), &raw mut sz, 0, 2, 5, 0),
                ERROR_SUCCESS
            );
            assert_eq!(tbl, [0u8; 8]);
            assert_eq!(
                hle_get_extended_udp_table(tbl.as_mut_ptr().cast(), &raw mut sz, 0, 2, 1, 0),
                ERROR_SUCCESS
            );

            let mut key = 123usize;
            let dummy = [1u8, 2, 3, 4];
            assert_eq!(
                hle_crypt_import_key(0, dummy.as_ptr(), dummy.len() as u32, 0, 0, &raw mut key),
                0
            );
            assert_eq!(key, 0);
            assert_eq!(os.cli_batch20_ext.last_error(), NTE_BAD_DATA);
        }
    }
}
