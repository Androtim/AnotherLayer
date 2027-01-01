//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch22_ext`):
//! closes missing Win64 OS/CRT/WinRT/network exports discovered during CLI Batch 22:
//! - `ntdll.dll!RtlInitUnicodeString` (unlocks `rmz.exe`, `projclean.exe`)
//! - `ntdll.dll!NtCreateKeyedEvent` (resolves `csv2json.exe`)
//! - `ntdll.dll!NtWaitForKeyedEvent` (resolves `csv2json.exe`)
//! - `ucrtbase.dll!wcscat` / `msvcrt.dll!wcscat` (unlocks `koji.exe`)
//! - `ucrtbase.dll!iswspace` / `msvcrt.dll!iswspace` (unlocks `cbfmt.exe`)
//! - `ucrtbase.dll!_invalid_parameter_noinfo_noreturn` (unlocks `cbfmt.exe`)
//! - `kernel32.dll!GetCurrentConsoleFont` (unlocks `dysk.exe`)
//! - `combase.dll!RoOriginateErrorW` / `api-ms-win-core-winrt-error-l1-1-0.dll` (unlocks `dysk.exe`)
//! - `kernel32.dll!SystemTimeToTzSpecificLocalTimeEx` (unlocks `hatchzip.exe`)
//! - `kernel32.dll!TzSpecificLocalTimeToSystemTimeEx` (unlocks `hatchzip.exe`)
//! - `advapi32.dll!IsValidAcl` (unlocks `hatchzip.exe`)
//! - `kernel32.dll!GetSystemFirmwareTable` (unlocks `mirador.exe`)
//! - `advapi32.dll!GetUserNameA` (unlocks `macchina.exe`)
//! - `kernel32.dll!GetComputerNameExA` (unlocks `macchina.exe`)
//! - `iphlpapi.dll!GetIpForwardTable` (unlocks `macchina.exe`)
//! - `user32.dll!IsDialogMessageW` (unlocks `gup.exe`)
//!
//! Built with Rust `std` only: zero external crates, zero host leaks,
//! and zero GPU dependencies.

use super::cli_batch11_ext::hle_wcscat;
use super::cli_batch7_ext::hle_crt_iswspace_l;
use super::default_os_ext;
use super::godot_kernel32_batch6::{FileTime, SystemTimeWin32};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const COMBASE_DLL: &str = "combase.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_UNICODE_STRING_UNITS: usize = 32_767;
const KEYED_EVENT_HANDLE_BASE: usize = 0x00C2_2200;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_MORE_DATA: u32 = 234;
const ERROR_NOT_FOUND: u32 = 1168;

const NTSTATUS_SUCCESS: i32 = 0;
const NTSTATUS_TIMEOUT: i32 = 0x0000_0102;
const NTSTATUS_INVALID_HANDLE: i32 = 0xC000_0008u32 as i32;
const NTSTATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;

const SANDBOX_USERNAME_A: &[u8] = b"AnotherLayer";
const SANDBOX_COMPUTER_NETBIOS_A: &[u8] = b"ANOTHERLAYER";
const SANDBOX_COMPUTER_DNS_A: &[u8] = b"anotherlayer";
const SANDBOX_DOMAIN_A: &[u8] = b"local";

const COMPUTER_NAME_NETBIOS: u32 = 0;
const COMPUTER_NAME_DNS_HOSTNAME: u32 = 1;
const COMPUTER_NAME_DNS_DOMAIN: u32 = 2;
const COMPUTER_NAME_DNS_FULLY_QUALIFIED: u32 = 3;
const COMPUTER_NAME_PHYS_NETBIOS: u32 = 4;
const COMPUTER_NAME_PHYS_DNS_HOSTNAME: u32 = 5;
const COMPUTER_NAME_PHYS_DNS_DOMAIN: u32 = 6;
const COMPUTER_NAME_PHYS_DNS_FULLY_QUALIFIED: u32 = 7;

const ACL_REVISION: u8 = 2;
const ACL_REVISION_DS: u8 = 4;
const MIN_ACL_SIZE: u16 = 8;

/// Win32 `UNICODE_STRING` layout (`x86_64`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct UnicodeString {
    pub length: u16,
    pub maximum_length: u16,
    pub buffer: *mut u16,
}

/// Win32 `COORD` layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleCoord {
    pub x: i16,
    pub y: i16,
}

/// Win32 `CONSOLE_FONT_INFO` layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleFontInfo {
    pub n_font: u32,
    pub dw_font_size: ConsoleCoord,
}

/// Win32 `ACL` header layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Win32AclHeader {
    pub acl_revision: u8,
    pub sbz1: u8,
    pub acl_size: u16,
    pub ace_count: u16,
    pub sbz2: u16,
}

/// Win32 `MIB_IPFORWARDROW` layout (56 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MibIpForwardRow {
    pub dw_forward_dest: u32,
    pub dw_forward_mask: u32,
    pub dw_forward_policy: u32,
    pub dw_forward_next_hop: u32,
    pub dw_forward_if_index: u32,
    pub dw_forward_type: u32,
    pub dw_forward_proto: u32,
    pub dw_forward_age: u32,
    pub dw_forward_next_hop_as: u32,
    pub dw_forward_metric1: u32,
    pub dw_forward_metric2: u32,
    pub dw_forward_metric3: u32,
    pub dw_forward_metric4: u32,
    pub dw_forward_metric5: u32,
}

/// Win32 `MIB_IPFORWARDTABLE` header + single row placeholder (60 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MibIpForwardTable {
    pub dw_num_entries: u32,
    pub table: [MibIpForwardRow; 1],
}

macro_rules! cli22_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch22_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch22_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn is_valid_guest_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

fn time_bias_minutes(tz_info_ptr: *const c_void) -> i64 {
    if !is_valid_guest_ptr(tz_info_ptr) {
        return 0;
    }
    // Both TIME_ZONE_INFORMATION and DYNAMIC_TIME_ZONE_INFORMATION begin with `Bias: i32`.
    // SAFETY: Pointer was validated non-null and above minimum guest address.
    unsafe { ptr::read_unaligned(tz_info_ptr.cast::<i32>()) as i64 }
}

fn convert_system_time_with_bias(
    src: *const SystemTimeWin32,
    dst: *mut SystemTimeWin32,
    delta_bias_minutes: i64,
) -> bool {
    let batch6 = &default_os_ext().godot_kernel32_batch6;
    let mut ft = FileTime {
        dw_low_date_time: 0,
        dw_high_date_time: 0,
    };
    // SAFETY: Caller validates `src` and `dst` guest pointers.
    if unsafe { batch6.system_time_to_file_time(src, &raw mut ft) } == 0 {
        return false;
    }
    let ft_u64 = u64::from(ft.dw_low_date_time) | (u64::from(ft.dw_high_date_time) << 32);
    let delta_100ns = delta_bias_minutes.saturating_mul(60 * 10_000_000);
    let out_100ns = if delta_100ns >= 0 {
        ft_u64.saturating_add(delta_100ns as u64)
    } else {
        ft_u64.saturating_sub((-delta_100ns) as u64)
    };
    let out_ft = FileTime {
        dw_low_date_time: out_100ns as u32,
        dw_high_date_time: (out_100ns >> 32) as u32,
    };
    // SAFETY: Caller validates `dst` guest pointer.
    unsafe { batch6.file_time_to_system_time(&raw const out_ft, dst) != 0 }
}

/// Sandboxed pure-Rust state for `cli_batch22_ext`.
#[derive(Debug)]
pub struct CliBatch22State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_setter: RwLock<Option<fn(u32)>>,
    last_error: AtomicU32,
    next_keyed_event_handle: AtomicUsize,
}

impl Default for CliBatch22State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch22State {
    /// Creates an isolated state instance for `cli_batch22_ext`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_setter: RwLock::new(None),
            last_error: AtomicU32::new(ERROR_SUCCESS),
            next_keyed_event_handle: AtomicUsize::new(KEYED_EVENT_HANDLE_BASE + 1),
        }
    }

    /// Attaches a telemetry [`FlightRecorder`].
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches the runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets per-session handle and error state.
    pub fn reset(&self) {
        self.last_error.store(ERROR_SUCCESS, Ordering::Relaxed);
        self.next_keyed_event_handle
            .store(KEYED_EVENT_HANDLE_BASE + 1, Ordering::Relaxed);
    }

    /// Returns the most recent Win32 error recorded by `cli_batch22_ext`.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error.load(Ordering::Relaxed)
    }

    fn record_call(&self, module: &str, symbol: &str, disposition: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(module, symbol, disposition);
        }
    }

    fn set_last_error(&self, code: u32) {
        self.last_error.store(code, Ordering::Relaxed);
        if let Some(setter) = *self
            .last_error_setter
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(code);
        }
    }

    fn alloc_keyed_event_handle(&self) -> usize {
        self.next_keyed_event_handle.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn is_keyed_event_handle(handle: usize) -> bool {
        (KEYED_EVENT_HANDLE_BASE + 1..KEYED_EVENT_HANDLE_BASE + 0x10_000).contains(&handle)
    }
}

// ---------------------------------------------------------------------------
// ntdll.dll
// ---------------------------------------------------------------------------

cli22_abi_fn!(pub hle_rtl_init_unicode_string(
    destination_string: *mut UnicodeString,
    source_string: *const u16,
) -> () {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(NTDLL_DLL, "RtlInitUnicodeString", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(destination_string) {
        return;
    }
    if source_string.is_null() {
        let out = UnicodeString {
            length: 0,
            maximum_length: 0,
            buffer: ptr::null_mut(),
        };
        // SAFETY: `destination_string` was validated above.
        unsafe { ptr::write_unaligned(destination_string, out) };
        return;
    }
    if !is_valid_guest_ptr(source_string) {
        let out = UnicodeString {
            length: 0,
            maximum_length: 0,
            buffer: ptr::null_mut(),
        };
        unsafe { ptr::write_unaligned(destination_string, out) };
        return;
    }
    let mut len_units = 0usize;
    while len_units < MAX_UNICODE_STRING_UNITS {
        // SAFETY: Bounded scan of NUL-terminated UTF-16 string.
        let ch = unsafe { ptr::read_unaligned(source_string.add(len_units)) };
        if ch == 0 {
            break;
        }
        len_units += 1;
    }
    let byte_len = (len_units * 2).min(u16::MAX as usize - 2) as u16;
    let out = UnicodeString {
        length: byte_len,
        maximum_length: byte_len.saturating_add(2),
        buffer: source_string.cast_mut(),
    };
    // SAFETY: `destination_string` was validated above.
    unsafe { ptr::write_unaligned(destination_string, out) };
});

cli22_abi_fn!(pub hle_nt_create_keyed_event(
    keyed_event_handle: *mut *mut c_void,
    _desired_access: u32,
    _object_attributes: *const c_void,
    flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(NTDLL_DLL, "NtCreateKeyedEvent", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(keyed_event_handle) || flags != 0 {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let handle = st.alloc_keyed_event_handle();
    // SAFETY: `keyed_event_handle` was validated above.
    unsafe { ptr::write_unaligned(keyed_event_handle, handle as *mut c_void) };
    NTSTATUS_SUCCESS
});

cli22_abi_fn!(pub hle_nt_wait_for_keyed_event(
    keyed_event_handle: *mut c_void,
    _key_value: *const c_void,
    _alertable: u8,
    timeout: *const i64,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(NTDLL_DLL, "NtWaitForKeyedEvent", HleCallDisposition::Handled);
    if !keyed_event_handle.is_null() && !CliBatch22State::is_keyed_event_handle(keyed_event_handle as usize) {
        return NTSTATUS_INVALID_HANDLE;
    }
    if is_valid_guest_ptr(timeout) {
        // SAFETY: `timeout` validated non-null and above minimum guest address.
        let t = unsafe { ptr::read_unaligned(timeout) };
        if t <= 0 {
            return NTSTATUS_TIMEOUT;
        }
    }
    NTSTATUS_TIMEOUT
});

// ---------------------------------------------------------------------------
// ucrtbase.dll / msvcrt.dll
// ---------------------------------------------------------------------------

cli22_abi_fn!(pub hle_crt_wcscat(dst: *mut u16, src: *const u16) -> *mut u16 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(UCRTBASE_DLL, "wcscat", HleCallDisposition::Handled);
    // SAFETY: Forwards directly to existing bounded `cli_batch11_ext::hle_wcscat`.
    unsafe { hle_wcscat(dst, src) }
});

cli22_abi_fn!(pub hle_crt_iswspace(wc: u16) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(UCRTBASE_DLL, "iswspace", HleCallDisposition::Handled);
    // SAFETY: Forwards directly to existing `cli_batch7_ext::hle_crt_iswspace_l`.
    unsafe { hle_crt_iswspace_l(wc, ptr::null_mut()) }
});

cli22_abi_fn!(pub hle_crt_invalid_parameter_noinfo_noreturn() -> () {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(
        UCRTBASE_DLL,
        "_invalid_parameter_noinfo_noreturn",
        HleCallDisposition::Handled,
    );
    st.set_last_error(ERROR_INVALID_PARAMETER);
    if let Some(hooks) = super::cli_batch7_ext::active_hooks() {
        (hooks.exit_process)(0xC000_000Du32);
    }
});

// ---------------------------------------------------------------------------
// kernel32.dll / kernelbase.dll
// ---------------------------------------------------------------------------

cli22_abi_fn!(pub hle_get_current_console_font(
    _console_output: *mut c_void,
    _maximum_window: i32,
    console_current_font: *mut ConsoleFontInfo,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(KERNEL32_DLL, "GetCurrentConsoleFont", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(console_current_font) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let info = ConsoleFontInfo {
        n_font: 0,
        dw_font_size: ConsoleCoord { x: 8, y: 16 },
    };
    // SAFETY: `console_current_font` was validated above.
    unsafe { ptr::write_unaligned(console_current_font, info) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli22_abi_fn!(pub hle_system_time_to_tz_specific_local_time_ex(
    tz_info: *const c_void,
    universal_time: *const SystemTimeWin32,
    local_time: *mut SystemTimeWin32,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(
        KERNEL32_DLL,
        "SystemTimeToTzSpecificLocalTimeEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(universal_time) || !is_valid_guest_mut_ptr(local_time) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // UTC -> Local subtracts bias minutes (`local = utc - bias`).
    let bias = time_bias_minutes(tz_info);
    if !convert_system_time_with_bias(universal_time, local_time, bias.saturating_neg()) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli22_abi_fn!(pub hle_tz_specific_local_time_to_system_time_ex(
    tz_info: *const c_void,
    local_time: *const SystemTimeWin32,
    universal_time: *mut SystemTimeWin32,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(
        KERNEL32_DLL,
        "TzSpecificLocalTimeToSystemTimeEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(local_time) || !is_valid_guest_mut_ptr(universal_time) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Local -> UTC adds bias minutes (`utc = local + bias`).
    let bias = time_bias_minutes(tz_info);
    if !convert_system_time_with_bias(local_time, universal_time, bias) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli22_abi_fn!(pub hle_get_system_firmware_table(
    _provider_sig: u32,
    _table_id: u32,
    _buffer: *mut u8,
    _buffer_size: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(KERNEL32_DLL, "GetSystemFirmwareTable", HleCallDisposition::Handled);
    // Privacy-safe sandbox: do not expose host SMBIOS/ACPI firmware tables.
    st.set_last_error(ERROR_NOT_FOUND);
    0
});

cli22_abi_fn!(pub hle_get_computer_name_ex_a(
    name_type: u32,
    lp_buffer: *mut u8,
    n_size: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(KERNEL32_DLL, "GetComputerNameExA", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(n_size) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let val = match name_type {
        COMPUTER_NAME_NETBIOS | COMPUTER_NAME_PHYS_NETBIOS => SANDBOX_COMPUTER_NETBIOS_A,
        COMPUTER_NAME_DNS_HOSTNAME | COMPUTER_NAME_PHYS_DNS_HOSTNAME => SANDBOX_COMPUTER_DNS_A,
        COMPUTER_NAME_DNS_DOMAIN | COMPUTER_NAME_PHYS_DNS_DOMAIN => SANDBOX_DOMAIN_A,
        COMPUTER_NAME_DNS_FULLY_QUALIFIED | COMPUTER_NAME_PHYS_DNS_FULLY_QUALIFIED => {
            b"anotherlayer.local"
        }
        _ => {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };
    let needed_with_nul = (val.len() + 1) as u32;
    // SAFETY: `n_size` was validated above.
    let cap = unsafe { ptr::read_unaligned(n_size) };
    if lp_buffer.is_null() || cap < needed_with_nul {
        unsafe { ptr::write_unaligned(n_size, needed_with_nul) };
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_buffer` holds at least `val.len() + 1` bytes.
    unsafe {
        ptr::copy_nonoverlapping(val.as_ptr(), lp_buffer, val.len());
        ptr::write_unaligned(lp_buffer.add(val.len()), 0);
        ptr::write_unaligned(n_size, val.len() as u32);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---------------------------------------------------------------------------
// advapi32.dll
// ---------------------------------------------------------------------------

cli22_abi_fn!(pub hle_is_valid_acl(p_acl: *const Win32AclHeader) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(ADVAPI32_DLL, "IsValidAcl", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(p_acl) {
        return 0;
    }
    // SAFETY: `p_acl` validated non-null and above minimum guest address.
    let hdr = unsafe { ptr::read_unaligned(p_acl) };
    let valid_rev = hdr.acl_revision == ACL_REVISION || hdr.acl_revision == ACL_REVISION_DS;
    let valid_size = hdr.acl_size >= MIN_ACL_SIZE && (hdr.acl_size % 4 == 0);
    i32::from(valid_rev && valid_size)
});

cli22_abi_fn!(pub hle_get_user_name_a(lp_buffer: *mut u8, pcb_buffer: *mut u32) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(ADVAPI32_DLL, "GetUserNameA", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pcb_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let needed = (SANDBOX_USERNAME_A.len() + 1) as u32;
    // SAFETY: `pcb_buffer` validated above.
    let cap = unsafe { ptr::read_unaligned(pcb_buffer) };
    unsafe { ptr::write_unaligned(pcb_buffer, needed) };
    if lp_buffer.is_null() || cap < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_buffer` holds at least `needed` bytes.
    unsafe {
        ptr::copy_nonoverlapping(SANDBOX_USERNAME_A.as_ptr(), lp_buffer, SANDBOX_USERNAME_A.len());
        ptr::write_unaligned(lp_buffer.add(SANDBOX_USERNAME_A.len()), 0);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---------------------------------------------------------------------------
// combase.dll (api-ms-win-core-winrt-error-l1-1-0.dll)
// ---------------------------------------------------------------------------

cli22_abi_fn!(pub hle_ro_originate_error_w(
    error: i32,
    _cch_max: u32,
    _message: *const u16,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(COMBASE_DLL, "RoOriginateErrorW", HleCallDisposition::Handled);
    // WinRT contract: returns FALSE if HRESULT is S_OK (0), TRUE otherwise.
    i32::from(error < 0)
});

// ---------------------------------------------------------------------------
// iphlpapi.dll
// ---------------------------------------------------------------------------

cli22_abi_fn!(pub hle_get_ip_forward_table(
    p_ip_forward_table: *mut MibIpForwardTable,
    pdw_size: *mut u32,
    _b_order: i32,
) -> u32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(IPHLPAPI_DLL, "GetIpForwardTable", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pdw_size) {
        return ERROR_INVALID_PARAMETER;
    }
    let min_size = std::mem::size_of::<MibIpForwardTable>() as u32;
    // SAFETY: `pdw_size` validated above.
    let cap = unsafe { ptr::read_unaligned(pdw_size) };
    if p_ip_forward_table.is_null() || cap < min_size {
        unsafe { ptr::write_unaligned(pdw_size, min_size) };
        return ERROR_INSUFFICIENT_BUFFER;
    }
    if !is_valid_guest_mut_ptr(p_ip_forward_table) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: `p_ip_forward_table` holds at least `size_of::<MibIpForwardTable>()` bytes.
    unsafe { ptr::write_unaligned(p_ip_forward_table, MibIpForwardTable::default()) };
    unsafe { ptr::write_unaligned(pdw_size, min_size) };
    ERROR_SUCCESS
});

// ---------------------------------------------------------------------------
// user32.dll
// ---------------------------------------------------------------------------

cli22_abi_fn!(pub hle_is_dialog_message_w(
    _h_dlg: *mut c_void,
    lp_msg: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch22_ext;
    st.record_call(USER32_DLL, "IsDialogMessageW", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_msg) {
        return 0;
    }
    0
});

// ---------------------------------------------------------------------------
// Export classification & lookup
// ---------------------------------------------------------------------------

/// Classifies Win64 OS/CRT exports owned by `cli_batch22_ext`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (NTDLL_DLL, "RtlInitUnicodeString" | "NtCreateKeyedEvent" | "NtWaitForKeyedEvent")
        | (
            UCRTBASE_DLL | MSVCRT_DLL,
            "wcscat" | "iswspace" | "_invalid_parameter_noinfo_noreturn",
        )
        | (
            KERNEL32_DLL | KERNELBASE_DLL,
            "GetCurrentConsoleFont"
            | "SystemTimeToTzSpecificLocalTimeEx"
            | "TzSpecificLocalTimeToSystemTimeEx"
            | "GetSystemFirmwareTable"
            | "GetComputerNameExA",
        )
        | (ADVAPI32_DLL, "IsValidAcl" | "GetUserNameA")
        | (COMBASE_DLL, "RoOriginateErrorW")
        | (IPHLPAPI_DLL, "GetIpForwardTable")
        | (USER32_DLL, "IsDialogMessageW") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer for `cli_batch22_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let ptr = match (canonical_dll, sym_name) {
        (NTDLL_DLL, "RtlInitUnicodeString") => hle_rtl_init_unicode_string as *const () as usize,
        (NTDLL_DLL, "NtCreateKeyedEvent") => hle_nt_create_keyed_event as *const () as usize,
        (NTDLL_DLL, "NtWaitForKeyedEvent") => hle_nt_wait_for_keyed_event as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "wcscat") => hle_crt_wcscat as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "iswspace") => hle_crt_iswspace as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_invalid_parameter_noinfo_noreturn") => {
            hle_crt_invalid_parameter_noinfo_noreturn as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCurrentConsoleFont") => {
            hle_get_current_console_font as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SystemTimeToTzSpecificLocalTimeEx") => {
            hle_system_time_to_tz_specific_local_time_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "TzSpecificLocalTimeToSystemTimeEx") => {
            hle_tz_specific_local_time_to_system_time_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetSystemFirmwareTable") => {
            hle_get_system_firmware_table as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetComputerNameExA") => {
            hle_get_computer_name_ex_a as *const () as usize
        }
        (ADVAPI32_DLL, "IsValidAcl") => hle_is_valid_acl as *const () as usize,
        (ADVAPI32_DLL, "GetUserNameA") => hle_get_user_name_a as *const () as usize,
        (COMBASE_DLL, "RoOriginateErrorW") => hle_ro_originate_error_w as *const () as usize,
        (IPHLPAPI_DLL, "GetIpForwardTable") => hle_get_ip_forward_table as *const () as usize,
        (USER32_DLL, "IsDialogMessageW") => hle_is_dialog_message_w as *const () as usize,
        _ => return None,
    };
    Some(ptr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    struct DetachGuard;
    impl Drop for DetachGuard {
        fn drop(&mut self) {
            let os = default_os_ext();
            os.cli_batch22_ext.detach_runtime_hooks();
            os.cli_batch22_ext.reset();
        }
    }

    #[test]
    fn cli_batch22_exports_are_classified_and_resolvable() {
        let cases = [
            ("ntdll.dll", "RtlInitUnicodeString"),
            ("ntdll.dll", "NtCreateKeyedEvent"),
            ("ntdll.dll", "NtWaitForKeyedEvent"),
            ("ucrtbase.dll", "wcscat"),
            ("ucrtbase.dll", "iswspace"),
            ("ucrtbase.dll", "_invalid_parameter_noinfo_noreturn"),
            ("kernel32.dll", "GetCurrentConsoleFont"),
            ("kernel32.dll", "SystemTimeToTzSpecificLocalTimeEx"),
            ("kernel32.dll", "TzSpecificLocalTimeToSystemTimeEx"),
            ("kernel32.dll", "GetSystemFirmwareTable"),
            ("kernel32.dll", "GetComputerNameExA"),
            ("advapi32.dll", "IsValidAcl"),
            ("advapi32.dll", "GetUserNameA"),
            ("combase.dll", "RoOriginateErrorW"),
            ("iphlpapi.dll", "GetIpForwardTable"),
            ("user32.dll", "IsDialogMessageW"),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn ntdll_unicode_and_keyed_event_behave_per_spec() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = DetachGuard;
        default_os_ext().cli_batch22_ext.reset();
        let src: Vec<u16> = "hello".encode_utf16().chain(std::iter::once(0)).collect();
        let mut us = UnicodeString {
            length: 99,
            maximum_length: 99,
            buffer: ptr::null_mut(),
        };
        unsafe {
            hle_rtl_init_unicode_string(&mut us, src.as_ptr());
            assert_eq!(us.length, 10);
            assert_eq!(us.maximum_length, 12);
            assert_eq!(us.buffer, src.as_ptr().cast_mut());

            hle_rtl_init_unicode_string(&mut us, ptr::null());
            assert_eq!(us.length, 0);
            assert_eq!(us.maximum_length, 0);
            assert!(us.buffer.is_null());

            let mut handle: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_nt_create_keyed_event(&mut handle, 0, ptr::null(), 1),
                NTSTATUS_INVALID_PARAMETER
            );
            assert_eq!(
                hle_nt_create_keyed_event(&mut handle, 0, ptr::null(), 0),
                NTSTATUS_SUCCESS
            );
            assert!(!handle.is_null());
            let timeout = 0i64;
            assert_eq!(
                hle_nt_wait_for_keyed_event(handle, ptr::null(), 0, &timeout),
                NTSTATUS_TIMEOUT
            );
            assert_eq!(
                hle_nt_wait_for_keyed_event(0x1234usize as *mut c_void, ptr::null(), 0, &timeout),
                NTSTATUS_INVALID_HANDLE
            );
        }
    }

    #[test]
    fn identity_console_acl_firmware_and_route_helpers_are_sandboxed() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = DetachGuard;
        default_os_ext().cli_batch22_ext.reset();
        unsafe {
            // GetUserNameA
            let mut size = 0u32;
            assert_eq!(hle_get_user_name_a(ptr::null_mut(), &mut size), 0);
            assert_eq!(size as usize, SANDBOX_USERNAME_A.len() + 1);
            let mut buf = vec![0u8; size as usize];
            assert_eq!(hle_get_user_name_a(buf.as_mut_ptr(), &mut size), 1);
            assert_eq!(&buf[..SANDBOX_USERNAME_A.len()], SANDBOX_USERNAME_A);

            // GetComputerNameExA
            let mut csize = 0u32;
            assert_eq!(
                hle_get_computer_name_ex_a(COMPUTER_NAME_NETBIOS, ptr::null_mut(), &mut csize),
                0
            );
            let mut cbuf = vec![0u8; csize as usize];
            assert_eq!(
                hle_get_computer_name_ex_a(COMPUTER_NAME_NETBIOS, cbuf.as_mut_ptr(), &mut csize),
                1
            );
            assert_eq!(csize as usize, SANDBOX_COMPUTER_NETBIOS_A.len());
            assert_eq!(&cbuf[..csize as usize], SANDBOX_COMPUTER_NETBIOS_A);

            // GetCurrentConsoleFont
            let mut font = ConsoleFontInfo {
                n_font: 7,
                dw_font_size: ConsoleCoord { x: 0, y: 0 },
            };
            assert_eq!(
                hle_get_current_console_font(ptr::null_mut(), 0, &mut font),
                1
            );
            assert_eq!(font.dw_font_size, ConsoleCoord { x: 8, y: 16 });

            // GetSystemFirmwareTable
            assert_eq!(
                hle_get_system_firmware_table(0x5253_4D42, 0, ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                default_os_ext().cli_batch22_ext.last_error(),
                ERROR_NOT_FOUND
            );

            // IsValidAcl
            let valid_acl = Win32AclHeader {
                acl_revision: ACL_REVISION,
                sbz1: 0,
                acl_size: 8,
                ace_count: 0,
                sbz2: 0,
            };
            let bad_acl = Win32AclHeader {
                acl_revision: 9,
                sbz1: 0,
                acl_size: 6,
                ace_count: 0,
                sbz2: 0,
            };
            assert_eq!(hle_is_valid_acl(&valid_acl), 1);
            assert_eq!(hle_is_valid_acl(&bad_acl), 0);
            assert_eq!(hle_is_valid_acl(ptr::null()), 0);

            // GetIpForwardTable
            let mut tbl_size = 0u32;
            assert_eq!(
                hle_get_ip_forward_table(ptr::null_mut(), &mut tbl_size, 0),
                ERROR_INSUFFICIENT_BUFFER
            );
            let mut tbl = MibIpForwardTable {
                dw_num_entries: 99,
                ..Default::default()
            };
            assert_eq!(
                hle_get_ip_forward_table(&mut tbl, &mut tbl_size, 0),
                ERROR_SUCCESS
            );
            assert_eq!(tbl.dw_num_entries, 0);

            // RoOriginateErrorW + IsDialogMessageW
            assert_eq!(hle_ro_originate_error_w(0, 0, ptr::null()), 0);
            assert_eq!(
                hle_ro_originate_error_w(0x8000_4005u32 as i32, 0, ptr::null()),
                1
            );
            assert_eq!(hle_is_dialog_message_w(ptr::null_mut(), ptr::null()), 0);
        }
    }

    #[test]
    fn timezone_ex_and_crt_forwards_round_trip() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = DetachGuard;
        default_os_ext().cli_batch22_ext.reset();
        let utc = SystemTimeWin32 {
            w_year: 2026,
            w_month: 6,
            w_day_of_week: 0,
            w_day: 15,
            w_hour: 12,
            w_minute: 0,
            w_second: 0,
            w_milliseconds: 0,
        };
        let bias_neg_60: i32 = -60; // UTC+1
        let mut local = SystemTimeWin32 {
            w_year: 0,
            w_month: 0,
            w_day_of_week: 0,
            w_day: 0,
            w_hour: 0,
            w_minute: 0,
            w_second: 0,
            w_milliseconds: 0,
        };
        let mut roundtrip = local;
        unsafe {
            assert_eq!(
                hle_system_time_to_tz_specific_local_time_ex(
                    (&raw const bias_neg_60).cast::<c_void>(),
                    &raw const utc,
                    &raw mut local,
                ),
                1
            );
            assert_eq!(local.w_hour, 13);
            assert_eq!(
                hle_tz_specific_local_time_to_system_time_ex(
                    (&raw const bias_neg_60).cast::<c_void>(),
                    &raw const local,
                    &raw mut roundtrip,
                ),
                1
            );
            assert_eq!(roundtrip.w_hour, 12);

            // CRT forwards
            assert_ne!(hle_crt_iswspace(b' ' as u16), 0);
            assert_eq!(hle_crt_iswspace(b'A' as u16), 0);
            let mut wbuf = [b'a' as u16, 0, 0, 0, 0];
            let suffix = [b'b' as u16, 0];
            assert_eq!(
                hle_crt_wcscat(wbuf.as_mut_ptr(), suffix.as_ptr()),
                wbuf.as_mut_ptr()
            );
            assert_eq!(wbuf[0], b'a' as u16);
            assert_eq!(wbuf[1], b'b' as u16);
            assert_eq!(wbuf[2], 0);
        }
    }
}
