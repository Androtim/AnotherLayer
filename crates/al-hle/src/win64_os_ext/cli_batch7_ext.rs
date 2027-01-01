//! Sandboxed pure-Rust Win64 HLE extensions for CLI/toolchain targets (`cli_batch7_ext`):
//! covers `procs.exe`, `ouch.exe`, `zig.exe`, and `node.exe` imports across
//! `kernel32`/`kernelbase`, `psapi`, `iphlpapi`, `user32`, `advapi32`, `ws2_32`,
//! `dbghelp`, `msvcp140`, `vcruntime140`, `ucrtbase`/`msvcrt`, and `ntdll`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment reads, and zero GPU/Vulkan dependencies.

use super::advapi32::hle_reg_enum_key_ex_w;
use super::bgfx_wgpu_100::{hle_k32_enum_process_modules, CrtTm};
use super::cli_batch2_ext::hle_crt_getchar;
use super::cli_batch4_ext::hle_initialize_acl;
use super::cli_batch5_ext::hle_rtl_capture_stack_back_trace;
use super::cli_batch6_ext::hle_get_module_base_name_w;
use super::cli_batch_ext::hle_ws2_wsa_socket_w;
use super::engine_ui_sys::hle_ver_set_condition_mask;
use super::godot_batch4::{hle_crt_strtod, parse_guest_sockaddr};
use super::godot_kernel32_batch6::{
    hle_file_time_to_system_time, hle_system_time_to_file_time, FileTime, SystemTimeWin32,
};
use super::godot_msvcrt_gdi_final::{
    hle_crt_gmtime64, hle_ws2_freeaddrinfo, resolve_addrinfo_common, AddrInfoA,
};
use super::sdl3_raylib_wgpu::hle_read_console_w;
use super::ucrt_cli_ext::hle_crt_wcrtomb;
use super::uv_ext::{
    io_err_to_ntstatus, read_unicode_string, resolve_relative_under_dir, strip_nt_or_dos_prefix,
    win32_err_to_ntstatus, write_io_status_block, IoStatusBlock, ObjectAttributes, Overlapped,
    UnicodeString,
};
use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_MORE_DATA, ERROR_NO_MORE_ITEMS, ERROR_SUCCESS, NTSTATUS_INVALID_HANDLE,
    NTSTATUS_INVALID_PARAMETER, NTSTATUS_NOT_SUPPORTED, NTSTATUS_SUCCESS, NTSTATUS_UNSUCCESSFUL,
};
use crate::resolver::ImportResolution;
use crate::threading::ThreadingRuntime;
use crate::vfs::VfsRouter;
use crate::winsock_sandbox::{SandboxSockAddr, WinsockSandbox};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, SystemTime as StdSystemTime, UNIX_EPOCH};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const PSAPI_DLL: &str = "psapi.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const USER32_DLL: &str = "user32.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const NTDLL_DLL: &str = "ntdll.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const PAGE_SIZE_BYTES: usize = 4096;

const STATUS_TIMEOUT_NT: i32 = 0x0000_0102;
const STATUS_ALERTED_NT: i32 = 0x0000_0101;
const STATUS_PENDING_NT: usize = 0x0000_0103;
const STATUS_ABANDONED_WAIT_0_NT: i32 = 0x0000_0080;
const STATUS_INFO_LENGTH_MISMATCH_NT: i32 = 0xC000_0004u32 as i32;
const STATUS_NO_MEMORY_NT: i32 = 0xC000_0017u32 as i32;
const STATUS_BUFFER_TOO_SMALL_NT: i32 = 0xC000_0023u32 as i32;
const STATUS_OBJECT_NAME_NOT_FOUND_NT: i32 = 0xC000_0034u32 as i32;
const STATUS_PRIVILEGE_NOT_HELD_NT: i32 = 0xC000_0061u32 as i32;
const STATUS_PROCEDURE_NOT_FOUND_NT: i32 = 0xC000_007Au32 as i32;
const STATUS_DLL_NOT_FOUND_NT: i32 = 0xC000_0135u32 as i32;
const STATUS_NOT_A_REPARSE_POINT_NT: i32 = 0xC000_0275u32 as i32;
const STATUS_CANCELLED_NT: i32 = 0xC000_0120u32 as i32;

const ERROR_NETWORK_UNREACHABLE: u32 = 1231;
const ERROR_IO_INCOMPLETE: u32 = 996;
const NTE_NO_KEY: u32 = 0x8009_000Du32;
const NTE_BAD_KEY: u32 = 0x8009_0003u32;
const NTE_NOT_SUPPORTED: u32 = 0x8009_0029u32;

const SOCKET_ERROR: i32 = -1;
const WSAEFAULT: i32 = 10014;
const WSAEINVAL: i32 = 10022;
const WSAENOTSOCK: i32 = 10038;
const WSANO_DATA: i32 = 11004;
const WSA_IO_INCOMPLETE: i32 = 996;

const HKEY_CURRENT_USER_VAL: usize = 0x8000_0001;
const HKEY_LOCAL_MACHINE_VAL: usize = 0x8000_0002;
const HKEY_USERS_VAL: usize = 0x8000_0003;

const EINVAL_CRT: i32 = 22;
const ERANGE_CRT: i32 = 34;
const HEAP_END: i32 = -5;

const WINSTA_PSEUDO_HANDLE: usize = 0x0001_0001;
const EVENT_LOG_HANDLE_BASE: usize = 0x5345_0000;
const MIB_NOTIFY_HANDLE_BASE: usize = 0x4E49_0000;

#[cfg(target_arch = "x86_64")]
macro_rules! cli7_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! cli7_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

/// Hook signature for `NtQueryDirectoryFile` forwarding.
pub type NtQueryDirectoryFileHookFn = fn(
    h_file: *mut c_void,
    event: *mut c_void,
    apc_routine: *mut c_void,
    apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *mut u8,
    length: u32,
    file_info_class: u32,
    return_single_entry: u8,
    file_name: *const u8,
    restart_scan: u8,
) -> i32;

/// Optional runtime hooks bridging `cli_batch7_ext` with live `al-runtime` Linux execution state.
pub struct CliBatch7RuntimeHooks {
    pub virtual_alloc:
        fn(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void,
    pub virtual_free: fn(addr: *mut c_void, size: usize, free_type: u32) -> i32,
    pub create_file_mapping_w: fn(
        file: *mut c_void,
        sec_attrs: *mut c_void,
        protect: u32,
        max_high: u32,
        max_low: u32,
        name: *const u16,
    ) -> *mut c_void,
    pub open_file_mapping_w:
        fn(desired_access: u32, inherit_handle: i32, name: *const u16) -> *mut c_void,
    pub map_view_of_file_ex: fn(
        mapping: *mut c_void,
        desired_access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes_to_map: usize,
        base_addr: *mut c_void,
    ) -> *mut c_void,
    pub unmap_view_of_file: fn(base_addr: *const c_void) -> i32,
    pub close_handle: fn(handle: *mut c_void) -> i32,
    pub sleep_ms: fn(ms: u32),
    pub wait_for_single_object: fn(handle: *mut c_void, timeout_ms: u32) -> u32,
    pub load_library_w: fn(name: *const u16) -> *mut c_void,
    pub free_library: fn(h_module: *mut c_void) -> i32,
    pub get_proc_address: fn(h_module: *mut c_void, proc_name: *const u8) -> *const c_void,
    pub create_thread: fn(
        attrs: *mut c_void,
        stack_size: usize,
        start_addr: *const c_void,
        param: *mut c_void,
        creation_flags: u32,
        out_tid: *mut u32,
    ) -> *mut c_void,
    pub resume_thread: fn(h_thread: *mut c_void) -> u32,
    pub terminate_process: fn(h_process: *mut c_void, exit_code: u32) -> i32,
    pub exit_process: fn(exit_code: u32) -> !,
    pub query_performance_counter: fn(out: *mut i64) -> i32,
    pub query_performance_frequency: fn(out: *mut i64) -> i32,
    pub get_current_directory_w: fn(len: u32, buf: *mut u16) -> u32,
    pub set_current_directory_w: fn(path: *const u16) -> i32,
    pub get_full_path_name_w:
        fn(file_name: *const u16, buf_len: u32, buf: *mut u16, file_part: *mut *mut u16) -> u32,
    pub flush_file_buffers: fn(h_file: *mut c_void) -> i32,
    pub get_file_attributes_ex_w: fn(name: *const u16, info_level: u32, info: *mut u8) -> i32,
    pub nt_query_directory_file: NtQueryDirectoryFileHookFn,
    pub expand_environment_strings_w: fn(src: *const u16, dst: *mut u16, size: u32) -> u32,
    pub create_empty_temp_file_w: fn(path: *const u16) -> bool,
    pub current_pid: fn() -> u32,
    pub current_tid: fn() -> u32,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static CliBatch7RuntimeHooks>> = RwLock::new(None);

/// Installs or clears active runtime hooks for `cli_batch7_ext`.
pub fn set_runtime_hooks(hooks: Option<&'static CliBatch7RuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

pub(crate) fn active_hooks() -> Option<&'static CliBatch7RuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AnsiString {
    length: u16,
    maximum_length: u16,
    buffer: *const u8,
}

const _: () = assert!(size_of::<AnsiString>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

const _: () = assert!(size_of::<GroupAffinity>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

const _: () = assert!(size_of::<SystemTime>() == 16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TimeZoneInformation {
    bias: i32,
    standard_name: [u16; 32],
    standard_date: SystemTime,
    standard_bias: i32,
    daylight_name: [u16; 32],
    daylight_date: SystemTime,
    daylight_bias: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WsaBuf {
    len: u32,
    buf: *mut u8,
}

const _: () = assert!(size_of::<WsaBuf>() == 16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StdExceptionData {
    what: *mut u8,
    do_free: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ServentStorage {
    s_name: *const u8,
    s_aliases: *const *const u8,
    s_port: i16,
    s_proto: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CrtLocaleData {
    locinfo: *mut c_void,
    mbcinfo: *mut c_void,
}

const _: () = assert!(size_of::<CrtLocaleData>() == 16);

#[repr(C)]
#[derive(Clone, Copy)]
struct UserObjectFlags {
    f_inherit: i32,
    f_reserved: i32,
    dw_flags: u32,
}

const _: () = assert!(size_of::<UserObjectFlags>() == 12);

#[derive(Debug)]
struct OwnedAlloc {
    ptr: usize,
    layout: Layout,
}

/// Sandboxed state for `cli_batch7_ext`.
#[derive(Debug)]
pub struct CliBatch7State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    fallback_recorder: FlightRecorder,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_winsock: RwLock<Option<Arc<WinsockSandbox>>>,
    standalone_winsock: WinsockSandbox,
    attached_threading: RwLock<Option<Arc<ThreadingRuntime>>>,
    last_error_setter: RwLock<Option<fn(u32)>>,
    last_error: AtomicU32,
    last_ntstatus: AtomicI32,
    wsa_last_error: AtomicI32,
    next_handle: AtomicUsize,
    temp_seq: AtomicU32,
    event_logs: Mutex<BTreeSet<usize>>,
    mib_notifies: Mutex<BTreeSet<usize>>,
    standalone_vm: Mutex<BTreeMap<usize, Layout>>,
    standalone_acl_allocs: Mutex<BTreeMap<usize, OwnedAlloc>>,
    exception_dups: Mutex<BTreeMap<usize, Layout>>,
    thread_alerts: Arc<(Mutex<BTreeMap<u64, bool>>, Condvar)>,
    standalone_cwd: Mutex<String>,
}

impl Default for CliBatch7State {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CliBatch7State {
    fn drop(&mut self) {
        self.reset();
    }
}

impl CliBatch7State {
    /// Creates an isolated sandboxed state instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            fallback_recorder: FlightRecorder::new(ProvenanceMetadata::new(
                "win64-os-ext-cli-batch7",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
            attached_vfs: RwLock::new(None),
            attached_winsock: RwLock::new(None),
            standalone_winsock: WinsockSandbox::new(),
            attached_threading: RwLock::new(None),
            last_error_setter: RwLock::new(None),
            last_error: AtomicU32::new(ERROR_SUCCESS),
            last_ntstatus: AtomicI32::new(NTSTATUS_SUCCESS),
            wsa_last_error: AtomicI32::new(0),
            next_handle: AtomicUsize::new(1),
            temp_seq: AtomicU32::new(1),
            event_logs: Mutex::new(BTreeSet::new()),
            mib_notifies: Mutex::new(BTreeSet::new()),
            standalone_vm: Mutex::new(BTreeMap::new()),
            standalone_acl_allocs: Mutex::new(BTreeMap::new()),
            exception_dups: Mutex::new(BTreeMap::new()),
            thread_alerts: Arc::new((Mutex::new(BTreeMap::new()), Condvar::new())),
            standalone_cwd: Mutex::new(r"C:\".to_owned()),
        }
    }

    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    pub fn attach_winsock(&self, winsock: Arc<WinsockSandbox>) {
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(winsock);
    }

    pub fn attach_threading(&self, threading: Arc<ThreadingRuntime>) {
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(threading);
    }

    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets tracked sandbox allocations and handles.
    pub fn reset(&self) {
        self.event_logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.mib_notifies
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let vm_entries = std::mem::take(
            &mut *self
                .standalone_vm
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (addr, layout) in vm_entries {
            // SAFETY: Allocated with `alloc_zeroed(layout)`.
            unsafe { dealloc(addr as *mut u8, layout) };
        }
        let acl_entries = std::mem::take(
            &mut *self
                .standalone_acl_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, alloc) in acl_entries {
            // SAFETY: Allocated with `alloc_zeroed(alloc.layout)`.
            unsafe { dealloc(alloc.ptr as *mut u8, alloc.layout) };
        }
        let exc_entries = std::mem::take(
            &mut *self
                .exception_dups
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (addr, layout) in exc_entries {
            // SAFETY: Allocated with `alloc_zeroed(layout)`.
            unsafe { dealloc(addr as *mut u8, layout) };
        }
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disp);
        } else {
            self.fallback_recorder.record_hle_call(dll, sym, disp);
        }
    }

    fn set_last_error(&self, err: u32) {
        self.last_error.store(err, Ordering::Release);
        if let Some(setter) = *self
            .last_error_setter
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(err);
        }
    }

    fn set_ntstatus(&self, status: i32) -> i32 {
        self.last_ntstatus.store(status, Ordering::Release);
        status
    }

    fn with_winsock<R>(&self, f: impl FnOnce(&WinsockSandbox, &FlightRecorder) -> R) -> R {
        let rec_guard = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rec = rec_guard.as_deref().unwrap_or(&self.fallback_recorder);
        let ws_guard = self
            .attached_winsock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ws = ws_guard.as_deref().unwrap_or(&self.standalone_winsock);
        f(ws, rec)
    }
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

fn current_sandbox_pid() -> u32 {
    if let Some(hooks) = active_hooks() {
        (hooks.current_pid)().max(2)
    } else {
        std::process::id().max(2)
    }
}

fn current_sandbox_tid() -> u32 {
    if let Some(hooks) = active_hooks() {
        (hooks.current_tid)().max(1)
    } else {
        1
    }
}

fn current_filetime_100ns() -> i64 {
    let unix_ns = StdSystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    ((unix_ns / 100) as i64).saturating_add(116_444_736_000_000_000)
}

unsafe fn write_wide_cstr(dst: *mut u16, cap: usize, text: &str) -> Result<usize, usize> {
    let units: Vec<u16> = text.encode_utf16().collect();
    if cap < units.len() + 1 {
        return Err(units.len() + 1);
    }
    if !units.is_empty() {
        // SAFETY: Caller verified `dst` holds at least `cap` u16 units.
        unsafe { ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len()) };
    }
    // SAFETY: `units.len() < cap`.
    unsafe { ptr::write_unaligned(dst.add(units.len()), 0) };
    Ok(units.len())
}

unsafe fn write_ansi_cstr(dst: *mut u8, cap: usize, text: &str) -> Result<usize, usize> {
    let bytes = text.as_bytes();
    if cap < bytes.len() + 1 {
        return Err(bytes.len() + 1);
    }
    if !bytes.is_empty() {
        // SAFETY: Caller verified `dst` holds at least `cap` bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
    }
    // SAFETY: `bytes.len() < cap`.
    unsafe { ptr::write_unaligned(dst.add(bytes.len()), 0) };
    Ok(bytes.len())
}

// ---- 1. kernel32 / kernelbase / psapi (17 symbols) ----

cli7_abi_fn!(pub hle_k32_enum_processes(
    lpid_process: *mut u32,
    cb: u32,
    lpcb_needed: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(KERNEL32_DLL, "K32EnumProcesses", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lpcb_needed) || (cb > 0 && !is_valid_guest_mut_ptr(lpid_process)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let pids = [current_sandbox_pid(), 1u32];
    let needed = (pids.len() * size_of::<u32>()) as u32;
    // SAFETY: Validated writable `lpcb_needed`.
    unsafe { ptr::write_unaligned(lpcb_needed, needed) };
    let cap = (cb as usize) / size_of::<u32>();
    if is_valid_guest_mut_ptr(lpid_process) {
        for (idx, &pid) in pids.iter().take(cap).enumerate() {
            // SAFETY: `idx < cap` ensures write stays inside `cb` bytes.
            unsafe { ptr::write_unaligned(lpid_process.add(idx), pid) };
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_enum_processes(
    lpid_process: *mut u32,
    cb: u32,
    lpcb_needed: *mut u32,
) -> i32 {
    unsafe { hle_k32_enum_processes(lpid_process, cb, lpcb_needed) }
});

cli7_abi_fn!(pub hle_k32_enum_process_modules_ex(
    h_process: *mut c_void,
    lph_module: *mut *mut c_void,
    cb: u32,
    lpcb_needed: *mut u32,
    _dw_filter_flag: u32,
) -> i32 {
    unsafe { hle_k32_enum_process_modules(h_process, lph_module, cb, lpcb_needed) }
});

cli7_abi_fn!(pub hle_enum_process_modules_ex(
    h_process: *mut c_void,
    lph_module: *mut *mut c_void,
    cb: u32,
    lpcb_needed: *mut u32,
    _dw_filter_flag: u32,
) -> i32 {
    unsafe { hle_k32_enum_process_modules(h_process, lph_module, cb, lpcb_needed) }
});

cli7_abi_fn!(pub hle_k32_get_module_base_name_w(
    h_process: *mut c_void,
    h_module: *mut c_void,
    lp_base_name: *mut u16,
    n_size: u32,
) -> u32 {
    unsafe { hle_get_module_base_name_w(h_process, h_module, lp_base_name, n_size) }
});

cli7_abi_fn!(pub hle_get_process_group_affinity(
    h_process: *mut c_void,
    group_count: *mut u16,
    group_array: *mut u16,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetProcessGroupAffinity",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() || !is_valid_guest_mut_ptr(group_count) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable `group_count`.
    let cap = unsafe { ptr::read_unaligned(group_count) };
    // SAFETY: Validated writable `group_count`.
    unsafe { ptr::write_unaligned(group_count, 1) };
    if cap < 1 {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(group_array) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable `group_array` with capacity >= 1.
    unsafe { ptr::write_unaligned(group_array, 0) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_set_thread_group_affinity(
    h_thread: *mut c_void,
    group_affinity: *const GroupAffinity,
    previous_group_affinity: *mut GroupAffinity,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetThreadGroupAffinity",
        HleCallDisposition::Handled,
    );
    if h_thread.is_null() || !is_valid_guest_ptr(group_affinity) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !previous_group_affinity.is_null() {
        if !is_valid_guest_mut_ptr(previous_group_affinity) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable `previous_group_affinity`.
        unsafe {
            ptr::write_unaligned(
                previous_group_affinity,
                GroupAffinity {
                    mask: 1,
                    group: 0,
                    reserved: [0; 3],
                },
            );
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_is_dbcs_lead_byte(_test_char: u8) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(KERNEL32_DLL, "IsDBCSLeadByte", HleCallDisposition::Handled);
    0
});

cli7_abi_fn!(pub hle_local_file_time_to_file_time(
    lp_local_file_time: *const u64,
    lp_file_time: *mut u64,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        KERNEL32_DLL,
        "LocalFileTimeToFileTime",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_local_file_time) || !is_valid_guest_mut_ptr(lp_file_time) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandbox operates in UTC (bias = 0).
    // SAFETY: Both pointers passed guest validation.
    let val = unsafe { ptr::read_unaligned(lp_local_file_time) };
    // SAFETY: Validated writable `lp_file_time`.
    unsafe { ptr::write_unaligned(lp_file_time, val) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_tz_specific_local_time_to_system_time(
    lp_time_zone_information: *const TimeZoneInformation,
    lp_local_time: *const SystemTime,
    lp_universal_time: *mut SystemTime,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        KERNEL32_DLL,
        "TzSpecificLocalTimeToSystemTime",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_local_time) || !is_valid_guest_mut_ptr(lp_universal_time) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bias_minutes = if is_valid_guest_ptr(lp_time_zone_information) {
        // SAFETY: Validated readable `TimeZoneInformation`.
        unsafe { ptr::read_unaligned(lp_time_zone_information).bias as i64 }
    } else {
        0
    };
    let mut ft = FileTime {
        dw_low_date_time: 0,
        dw_high_date_time: 0,
    };
    if unsafe {
        hle_system_time_to_file_time(
            lp_local_time.cast::<SystemTimeWin32>(),
            &raw mut ft,
        )
    } == 0
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ft_u64 = u64::from(ft.dw_low_date_time) | (u64::from(ft.dw_high_date_time) << 32);
    let delta_100ns = bias_minutes.saturating_mul(60 * 10_000_000);
    let utc_100ns = if delta_100ns >= 0 {
        ft_u64.saturating_add(delta_100ns as u64)
    } else {
        ft_u64.saturating_sub((-delta_100ns) as u64)
    };
    let utc_ft = FileTime {
        dw_low_date_time: utc_100ns as u32,
        dw_high_date_time: (utc_100ns >> 32) as u32,
    };
    if unsafe {
        hle_file_time_to_system_time(
            &raw const utc_ft,
            lp_universal_time.cast::<SystemTimeWin32>(),
        )
    } == 0
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_fold_string_w(
    dw_map_flags: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_dest_str: *mut u16,
    cch_dest: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(KERNEL32_DLL, "FoldStringW", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_src_str) || cch_dest < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let src_units: Vec<u16> = if cch_src < 0 {
        let mut units = Vec::new();
        for i in 0..32768usize {
            // SAFETY: Validated `lp_src_str` reading until NUL terminator.
            let u = unsafe { ptr::read_unaligned(lp_src_str.add(i)) };
            units.push(u);
            if u == 0 {
                break;
            }
        }
        units
    } else {
        let len = (cch_src as usize).min(32768);
        // SAFETY: Validated `lp_src_str` of `len` units.
        unsafe { std::slice::from_raw_parts(lp_src_str, len) }.to_vec()
    };
    const MAP_FOLDDIGITS: u32 = 0x0010;
    let mapped: Vec<u16> = if (dw_map_flags & MAP_FOLDDIGITS) != 0 {
        src_units
            .into_iter()
            .map(|u| {
                if (0xFF10..=0xFF19).contains(&u) {
                    b'0' as u16 + (u - 0xFF10)
                } else {
                    u
                }
            })
            .collect()
    } else {
        src_units
    };
    let needed = mapped.len() as i32;
    if cch_dest == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_guest_mut_ptr(lp_dest_str) || cch_dest < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `lp_dest_str` holds at least `cch_dest >= mapped.len()` units.
    unsafe { ptr::copy_nonoverlapping(mapped.as_ptr(), lp_dest_str, mapped.len()) };
    st.set_last_error(ERROR_SUCCESS);
    needed
});

cli7_abi_fn!(pub hle_create_remote_thread(
    h_process: *mut c_void,
    lp_thread_attributes: *mut c_void,
    dw_stack_size: usize,
    lp_start_address: *const c_void,
    lp_parameter: *mut c_void,
    dw_creation_flags: u32,
    lp_thread_id: *mut u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateRemoteThread",
        HleCallDisposition::Handled,
    );
    let h_val = h_process as usize;
    let self_pid = current_sandbox_pid() as usize;
    if h_val != INVALID_HANDLE_VAL && h_val != self_pid {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return ptr::null_mut();
    }
    if let Some(hooks) = active_hooks() {
        return (hooks.create_thread)(
            lp_thread_attributes,
            dw_stack_size,
            lp_start_address,
            lp_parameter,
            dw_creation_flags,
            lp_thread_id,
        );
    }
    st.set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

cli7_abi_fn!(pub hle_expand_environment_strings_a(
    lp_src: *const u8,
    lp_dst: *mut u8,
    n_size: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        KERNEL32_DLL,
        "ExpandEnvironmentStringsA",
        HleCallDisposition::Handled,
    );
    let Some(src) = (unsafe { read_cstr_bounded(lp_src, 32768) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let expanded = if let Some(hooks) = active_hooks() {
        let src_w: Vec<u16> = src.encode_utf16().chain(std::iter::once(0)).collect();
        let needed_w = (hooks.expand_environment_strings_w)(src_w.as_ptr(), ptr::null_mut(), 0);
        if needed_w == 0 {
            src
        } else {
            let mut buf_w = vec![0u16; needed_w as usize];
            let written_w =
                (hooks.expand_environment_strings_w)(src_w.as_ptr(), buf_w.as_mut_ptr(), needed_w);
            let actual = (written_w as usize).min(buf_w.len());
            let end = buf_w[..actual]
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(actual);
            String::from_utf16_lossy(&buf_w[..end])
        }
    } else {
        super::cli_batch3_ext::expand_env_vars_with(&src, |_| None)
    };
    let bytes = expanded.as_bytes();
    let needed = (bytes.len() + 1) as u32;
    if lp_dst.is_null() || n_size < needed {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_guest_mut_ptr(lp_dst) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_dst` validated writable with `n_size >= bytes.len() + 1`.
    unsafe {
        let _ = write_ansi_cstr(lp_dst, n_size as usize, &expanded);
    }
    st.set_last_error(ERROR_SUCCESS);
    needed
});

cli7_abi_fn!(pub hle_fill_console_output_character_w(
    h_console_output: *mut c_void,
    _c_character: u16,
    n_length: u32,
    _dw_write_coord: u32,
    lp_number_of_chars_written: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        KERNEL32_DLL,
        "FillConsoleOutputCharacterW",
        HleCallDisposition::Handled,
    );
    if h_console_output.is_null() || h_console_output as usize == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !lp_number_of_chars_written.is_null() {
        if !is_valid_guest_mut_ptr(lp_number_of_chars_written) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable `lp_number_of_chars_written`.
        unsafe { ptr::write_unaligned(lp_number_of_chars_written, n_length) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_get_temp_file_name_w(
    lp_path_name: *const u16,
    lp_prefix_string: *const u16,
    u_unique: u32,
    lp_temp_file_name: *mut u16,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(KERNEL32_DLL, "GetTempFileNameW", HleCallDisposition::Handled);
    let Some(base_path) = (unsafe { read_wstr_bounded(lp_path_name, 512) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let prefix_raw = if is_valid_guest_ptr(lp_prefix_string) {
        unsafe { read_wstr_bounded(lp_prefix_string, 64) }.unwrap_or_default()
    } else {
        String::new()
    };
    if !is_valid_guest_mut_ptr(lp_temp_file_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut prefix: String = prefix_raw.chars().take(3).collect();
    if prefix.is_empty() {
        prefix = "tmp".to_owned();
    }
    let id_u16 = if u_unique != 0 {
        (u_unique & 0xFFFF).max(1) as u16
    } else {
        let seq = st.temp_seq.fetch_add(1, Ordering::Relaxed);
        ((seq & 0xFFFF) as u16).max(1)
    };
    let trimmed = base_path.trim_end_matches(['\\', '/']);
    let full = format!("{trimmed}\\{prefix}{id_u16:04X}.TMP");
    let units: Vec<u16> = full.encode_utf16().chain(std::iter::once(0)).collect();
    if units.len() > 260 {
        st.set_last_error(ERROR_BUFFER_TOO_SMALL);
        return 0;
    }
    // SAFETY: Caller provides at least `MAX_PATH` (`260`) `u16` units per Win32 contract.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), lp_temp_file_name, units.len()) };
    if u_unique == 0 {
        if let Some(hooks) = active_hooks() {
            let _ = (hooks.create_empty_temp_file_w)(lp_temp_file_name);
        } else if let Some(vfs) = st
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            if let Ok((_, host_p)) = vfs.resolve_guest_path(&full) {
                if let Some(parent) = host_p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(false)
                    .open(host_p);
            }
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    u32::from(id_u16)
});

const ERROR_BUFFER_TOO_SMALL: u32 = 122;

cli7_abi_fn!(pub hle_open_file_mapping_w(
    dw_desired_access: u32,
    b_inherit_handle: i32,
    lp_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(KERNEL32_DLL, "OpenFileMappingW", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    if let Some(hooks) = active_hooks() {
        return (hooks.open_file_mapping_w)(dw_desired_access, b_inherit_handle, lp_name);
    }
    st.set_last_error(ERROR_FILE_NOT_FOUND);
    ptr::null_mut()
});

cli7_abi_fn!(pub hle_read_console_a(
    h_console_input: *mut c_void,
    lp_buffer: *mut u8,
    n_number_of_chars_to_read: u32,
    lp_number_of_chars_read: *mut u32,
    p_input_control: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(KERNEL32_DLL, "ReadConsoleA", HleCallDisposition::Handled);
    if is_valid_guest_mut_ptr(lp_number_of_chars_read) {
        // SAFETY: Validated writable `lp_number_of_chars_read`.
        unsafe { ptr::write_unaligned(lp_number_of_chars_read, 0) };
    }
    if n_number_of_chars_to_read > 0 && !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut wide_buf = vec![0u16; n_number_of_chars_to_read as usize];
    let mut wide_read = 0u32;
    let ok = unsafe {
        hle_read_console_w(
            h_console_input,
            if wide_buf.is_empty() {
                ptr::null_mut()
            } else {
                wide_buf.as_mut_ptr()
            },
            n_number_of_chars_to_read,
            &raw mut wide_read,
            p_input_control,
        )
    };
    if ok == 0 {
        return 0;
    }
    let chars_n = (wide_read as usize).min(wide_buf.len());
    let utf8 = String::from_utf16_lossy(&wide_buf[..chars_n]);
    let copy_n = utf8.len().min(n_number_of_chars_to_read as usize);
    if copy_n > 0 {
        // SAFETY: `lp_buffer` validated writable for at least `n_number_of_chars_to_read` bytes.
        unsafe { ptr::copy_nonoverlapping(utf8.as_ptr(), lp_buffer, copy_n) };
    }
    if is_valid_guest_mut_ptr(lp_number_of_chars_read) {
        // SAFETY: Validated writable `lp_number_of_chars_read`.
        unsafe { ptr::write_unaligned(lp_number_of_chars_read, copy_n as u32) };
    }
    1
});

// ---- 2. iphlpapi.dll (7 symbols) ----

cli7_abi_fn!(pub hle_get_tcp6_table2(
    tcp_table: *mut u8,
    size_pointer: *mut u32,
    _order: i32,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(IPHLPAPI_DLL, "GetTcp6Table2", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(size_pointer) {
        return ERROR_INVALID_PARAMETER;
    }
    let needed = 8u32;
    // SAFETY: Validated writable `size_pointer`.
    let cap = unsafe { ptr::read_unaligned(size_pointer) };
    if tcp_table.is_null() || cap < needed {
        // SAFETY: Validated writable `size_pointer`.
        unsafe { ptr::write_unaligned(size_pointer, needed) };
        return ERROR_INSUFFICIENT_BUFFER;
    }
    if !is_valid_guest_mut_ptr(tcp_table) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Validated writable buffer of size >= 8.
    unsafe {
        ptr::write_bytes(tcp_table, 0, needed as usize);
        ptr::write_unaligned(size_pointer, needed);
    }
    ERROR_SUCCESS
});

cli7_abi_fn!(pub hle_convert_interface_index_to_luid(
    interface_index: u32,
    interface_luid: *mut u64,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "ConvertInterfaceIndexToLuid",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(interface_luid) {
        return ERROR_INVALID_PARAMETER;
    }
    if interface_index == 0 || interface_index > 2 {
        return ERROR_FILE_NOT_FOUND;
    }
    // IF_TYPE_SOFTWARE_LOOPBACK (24) in bits 48..63, NetLuidIndex in bits 24..47.
    let luid = (24u64 << 48) | (u64::from(interface_index - 1) << 24);
    // SAFETY: Validated writable `interface_luid`.
    unsafe { ptr::write_unaligned(interface_luid, luid) };
    ERROR_SUCCESS
});

cli7_abi_fn!(pub hle_convert_interface_luid_to_name_w(
    interface_luid: *const u64,
    interface_name: *mut u16,
    length: usize,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "ConvertInterfaceLuidToNameW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(interface_luid) || !is_valid_guest_mut_ptr(interface_name) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Validated readable `interface_luid`.
    let luid = unsafe { ptr::read_unaligned(interface_luid) };
    let idx = (luid >> 24) & 0x00FF_FFFF;
    let name = format!("loopback_{idx}");
    // SAFETY: `interface_name` validated writable for `length` u16 units.
    match unsafe { write_wide_cstr(interface_name, length, &name) } {
        Ok(_) => ERROR_SUCCESS,
        Err(_) => ERROR_INSUFFICIENT_BUFFER,
    }
});

cli7_abi_fn!(pub hle_if_indextoname(interface_index: u32, interface_name: *mut u8) -> *mut u8 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(IPHLPAPI_DLL, "if_indextoname", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(interface_name) || interface_index == 0 || interface_index > 2 {
        return ptr::null_mut();
    }
    let name = format!("loopback_{}", interface_index - 1);
    // SAFETY: Caller provides at least `IF_NAMESIZE` (256) bytes per POSIX/WinSock spec.
    unsafe {
        let _ = write_ansi_cstr(interface_name, 256, &name);
    }
    interface_name
});

cli7_abi_fn!(pub hle_get_best_route2(
    _interface_luid: *const u64,
    _interface_index: u32,
    _source_address: *const u8,
    destination_address: *const u8,
    _address_sort_options: u32,
    best_route: *mut u8,
    best_source_address: *mut u8,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(IPHLPAPI_DLL, "GetBestRoute2", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(destination_address) || !is_valid_guest_mut_ptr(best_route) {
        return ERROR_INVALID_PARAMETER;
    }
    let Ok(dest) = parse_guest_sockaddr(destination_address, 28) else {
        return ERROR_INVALID_PARAMETER;
    };
    let is_loopback = match dest {
        SandboxSockAddr::V4 { ip, .. } => ip[0] == 127,
        SandboxSockAddr::V6 { ip, .. } => ip == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    };
    if !is_loopback {
        return ERROR_NETWORK_UNREACHABLE;
    }
    // MIB_IPFORWARD_ROW2 is 104 bytes on Win64.
    // SAFETY: Caller provides a `MIB_IPFORWARD_ROW2` buffer (`104` bytes).
    unsafe {
        ptr::write_bytes(best_route, 0, 104);
        // InterfaceLuid at offset 0 (loopback 0), InterfaceIndex at offset 8 = 1.
        ptr::write_unaligned(best_route.cast::<u64>(), 24u64 << 48);
        ptr::write_unaligned(best_route.add(8).cast::<u32>(), 1);
    }
    if is_valid_guest_mut_ptr(best_source_address) {
        // SAFETY: Caller provides `SOCKADDR_INET` (`28` bytes).
        unsafe {
            ptr::write_bytes(best_source_address, 0, 28);
            match dest {
                SandboxSockAddr::V4 { .. } => {
                    ptr::write_unaligned(best_source_address.cast::<u16>(), 2);
                    ptr::copy_nonoverlapping([127u8, 0, 0, 1].as_ptr(), best_source_address.add(4), 4);
                }
                SandboxSockAddr::V6 { .. } => {
                    ptr::write_unaligned(best_source_address.cast::<u16>(), 23);
                    ptr::write_unaligned(best_source_address.add(23), 1);
                }
            }
        }
    }
    ERROR_SUCCESS
});

cli7_abi_fn!(pub hle_notify_ip_interface_change(
    _family: u16,
    _callback: *const c_void,
    _caller_context: *const c_void,
    _initial_notification: u8,
    notification_handle: *mut *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "NotifyIpInterfaceChange",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(notification_handle) {
        return ERROR_INVALID_PARAMETER;
    }
    let h = MIB_NOTIFY_HANDLE_BASE + st.next_handle.fetch_add(1, Ordering::Relaxed);
    st.mib_notifies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    // SAFETY: Validated writable `notification_handle`.
    unsafe { ptr::write_unaligned(notification_handle, h as *mut c_void) };
    ERROR_SUCCESS
});

cli7_abi_fn!(pub hle_notify_unicast_ip_address_change(
    _family: u16,
    _callback: *const c_void,
    _caller_context: *const c_void,
    _initial_notification: u8,
    notification_handle: *mut *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "NotifyUnicastIpAddressChange",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(notification_handle) {
        return ERROR_INVALID_PARAMETER;
    }
    let h = MIB_NOTIFY_HANDLE_BASE + st.next_handle.fetch_add(1, Ordering::Relaxed);
    st.mib_notifies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    unsafe { ptr::write_unaligned(notification_handle, h as *mut c_void) };
    ERROR_SUCCESS
});

cli7_abi_fn!(pub hle_notify_route_change2(
    _family: u16,
    _callback: *const c_void,
    _caller_context: *const c_void,
    _initial_notification: u8,
    notification_handle: *mut *mut c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "NotifyRouteChange2",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(notification_handle) {
        return ERROR_INVALID_PARAMETER;
    }
    let h = MIB_NOTIFY_HANDLE_BASE + st.next_handle.fetch_add(1, Ordering::Relaxed);
    st.mib_notifies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    unsafe { ptr::write_unaligned(notification_handle, h as *mut c_void) };
    ERROR_SUCCESS
});

cli7_abi_fn!(pub hle_cancel_mib_change_notify2(notification_handle: *mut c_void) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "CancelMibChangeNotify2",
        HleCallDisposition::Handled,
    );
    let h = notification_handle as usize;
    if h == 0 {
        return ERROR_INVALID_PARAMETER;
    }
    st.mib_notifies
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h);
    ERROR_SUCCESS
});

// ---- 3. user32.dll (9 symbols) ----

unsafe fn copy_ansi_str_safe(src: *const u8, dst: *mut u8) -> i32 {
    if !is_valid_guest_ptr(src) || !is_valid_guest_mut_ptr(dst) {
        return 0;
    }
    if std::ptr::eq(src, dst) {
        return 1;
    }
    let Some(s) = (unsafe { read_cstr_bounded(src, 32768) }) else {
        return 0;
    };
    let bytes = s.as_bytes();
    // SAFETY: Caller provides sufficient destination buffer per Win32 CharToOemA/OemToCharA contract.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        ptr::write_unaligned(dst.add(bytes.len()), 0);
    }
    1
}

cli7_abi_fn!(pub hle_char_to_oem_a(p_src: *const u8, p_dst: *mut u8) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(USER32_DLL, "CharToOemA", HleCallDisposition::Handled);
    unsafe { copy_ansi_str_safe(p_src, p_dst) }
});

cli7_abi_fn!(pub hle_oem_to_char_a(p_src: *const u8, p_dst: *mut u8) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(USER32_DLL, "OemToCharA", HleCallDisposition::Handled);
    unsafe { copy_ansi_str_safe(p_src, p_dst) }
});

cli7_abi_fn!(pub hle_oem_to_char_buff_a(
    lpsz_src: *const u8,
    lpsz_dst: *mut u8,
    cch_dst_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(USER32_DLL, "OemToCharBuffA", HleCallDisposition::Handled);
    if cch_dst_length == 0 {
        return 1;
    }
    if !is_valid_guest_ptr(lpsz_src) || !is_valid_guest_mut_ptr(lpsz_dst) {
        return 0;
    }
    if !std::ptr::eq(lpsz_src, lpsz_dst) {
        // SAFETY: Validated non-null readable/writable buffers of `cch_dst_length` bytes.
        unsafe { ptr::copy(lpsz_src, lpsz_dst, cch_dst_length as usize) };
    }
    1
});

cli7_abi_fn!(pub hle_char_to_oem_buff_w(
    lpsz_src: *const u16,
    lpsz_dst: *mut u8,
    cch_dst_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(USER32_DLL, "CharToOemBuffW", HleCallDisposition::Handled);
    if cch_dst_length == 0 {
        return 1;
    }
    if !is_valid_guest_ptr(lpsz_src) || !is_valid_guest_mut_ptr(lpsz_dst) {
        return 0;
    }
    for i in 0..(cch_dst_length as usize) {
        // SAFETY: Both buffers validated for `cch_dst_length` elements.
        let ch = unsafe { ptr::read_unaligned(lpsz_src.add(i)) };
        let b = if ch <= 0xFF { ch as u8 } else { b'?' };
        // SAFETY: Validated writable `lpsz_dst`.
        unsafe { ptr::write_unaligned(lpsz_dst.add(i), b) };
    }
    1
});

unsafe fn transform_wide_case(lpsz: *mut u16, upper: bool) -> *mut u16 {
    let val = lpsz as usize;
    if val <= 0xFFFF {
        let ch = char::from_u32(val as u32).unwrap_or('\0');
        let mapped = if upper {
            ch.to_uppercase().next().unwrap_or(ch)
        } else {
            ch.to_lowercase().next().unwrap_or(ch)
        };
        let mut buf = [0u16; 2];
        let enc = mapped.encode_utf16(&mut buf);
        return (enc.first().copied().unwrap_or(val as u16) as usize) as *mut u16;
    }
    if !is_valid_guest_mut_ptr(lpsz) {
        return lpsz;
    }
    for i in 0..32768usize {
        // SAFETY: Validated readable/writable NUL-terminated UTF-16 string.
        let u = unsafe { ptr::read_unaligned(lpsz.add(i)) };
        if u == 0 {
            break;
        }
        if let Some(ch) = char::from_u32(u32::from(u)) {
            let mapped = if upper {
                ch.to_uppercase().next().unwrap_or(ch)
            } else {
                ch.to_lowercase().next().unwrap_or(ch)
            };
            let mut buf = [0u16; 2];
            let enc = mapped.encode_utf16(&mut buf);
            if enc.len() == 1 {
                // SAFETY: Validated writable `lpsz`.
                unsafe { ptr::write_unaligned(lpsz.add(i), enc[0]) };
            }
        }
    }
    lpsz
}

cli7_abi_fn!(pub hle_char_upper_w(lpsz: *mut u16) -> *mut u16 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(USER32_DLL, "CharUpperW", HleCallDisposition::Handled);
    unsafe { transform_wide_case(lpsz, true) }
});

cli7_abi_fn!(pub hle_char_lower_w(lpsz: *mut u16) -> *mut u16 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(USER32_DLL, "CharLowerW", HleCallDisposition::Handled);
    unsafe { transform_wide_case(lpsz, false) }
});

cli7_abi_fn!(pub hle_char_upper_a(lpsz: *mut u8) -> *mut u8 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(USER32_DLL, "CharUpperA", HleCallDisposition::Handled);
    let val = lpsz as usize;
    if val <= 0xFFFF {
        let up = (val as u8).to_ascii_uppercase();
        return (up as usize) as *mut u8;
    }
    if !is_valid_guest_mut_ptr(lpsz) {
        return lpsz;
    }
    for i in 0..32768usize {
        // SAFETY: Validated NUL-terminated ANSI string.
        let b = unsafe { ptr::read_unaligned(lpsz.add(i)) };
        if b == 0 {
            break;
        }
        let up = b.to_ascii_uppercase();
        if up != b {
            // SAFETY: Validated writable `lpsz`.
            unsafe { ptr::write_unaligned(lpsz.add(i), up) };
        }
    }
    lpsz
});

cli7_abi_fn!(pub hle_get_process_window_station() -> *mut c_void {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        USER32_DLL,
        "GetProcessWindowStation",
        HleCallDisposition::Handled,
    );
    st.set_last_error(ERROR_SUCCESS);
    WINSTA_PSEUDO_HANDLE as *mut c_void
});

cli7_abi_fn!(pub hle_get_user_object_information_w(
    h_obj: *mut c_void,
    n_index: i32,
    pv_info: *mut c_void,
    n_length: u32,
    lpn_length_needed: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        USER32_DLL,
        "GetUserObjectInformationW",
        HleCallDisposition::Handled,
    );
    if h_obj as usize != WINSTA_PSEUDO_HANDLE {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let write_needed = |needed: u32| {
        if is_valid_guest_mut_ptr(lpn_length_needed) {
            // SAFETY: Validated writable `lpn_length_needed`.
            unsafe { ptr::write_unaligned(lpn_length_needed, needed) };
        }
    };
    match n_index {
        1 => {
            // UOI_FLAGS: USEROBJECTFLAGS (12 bytes), WSF_VISIBLE = 1
            let needed = size_of::<UserObjectFlags>() as u32;
            write_needed(needed);
            if n_length < needed || !is_valid_guest_mut_ptr(pv_info) {
                st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: Validated writable `pv_info` >= 12 bytes.
            unsafe {
                ptr::write_unaligned(
                    pv_info.cast::<UserObjectFlags>(),
                    UserObjectFlags {
                        f_inherit: 0,
                        f_reserved: 0,
                        dw_flags: 1,
                    },
                );
            }
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        2 | 3 => {
            let text = if n_index == 2 {
                "WinSta0"
            } else {
                "WindowStation"
            };
            let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
            let needed = (units.len() * 2) as u32;
            write_needed(needed);
            if n_length < needed || !is_valid_guest_mut_ptr(pv_info) {
                st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: Validated writable `pv_info` >= `needed` bytes.
            unsafe { ptr::copy_nonoverlapping(units.as_ptr(), pv_info.cast::<u16>(), units.len()) };
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        _ => {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
});

// ---- 4. advapi32.dll (16 symbols) ----

cli7_abi_fn!(pub hle_set_file_security_w(
    lp_file_name: *const u16,
    _security_information: u32,
    p_security_descriptor: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "SetFileSecurityW", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_file_name) || !is_valid_guest_ptr(p_security_descriptor) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_reg_enum_key_ex_a(
    h_key: usize,
    dw_index: u32,
    lp_name: *mut u8,
    lpcch_name: *mut u32,
    lp_reserved: *mut u32,
    lp_class: *mut u8,
    lpcch_class: *mut u32,
    lpft_last_write_time: *mut u64,
) -> i32 {
    if !is_valid_guest_mut_ptr(lp_name) || !is_valid_guest_mut_ptr(lpcch_name) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let mut name_w = vec![0u16; 512];
    let mut name_len_w = name_w.len() as u32;
    let mut class_w = vec![0u16; 256];
    let mut class_len_w = class_w.len() as u32;
    let rc = unsafe {
        hle_reg_enum_key_ex_w(
            h_key,
            dw_index,
            name_w.as_mut_ptr(),
            &raw mut name_len_w,
            lp_reserved,
            if lp_class.is_null() {
                ptr::null_mut()
            } else {
                class_w.as_mut_ptr()
            },
            if lpcch_class.is_null() {
                ptr::null_mut()
            } else {
                &raw mut class_len_w
            },
            lpft_last_write_time,
        )
    };
    if rc != ERROR_SUCCESS as i32 {
        return rc;
    }
    let name = String::from_utf16_lossy(&name_w[..(name_len_w as usize).min(name_w.len())]);
    // SAFETY: Validated writable `lpcch_name`.
    let cap = unsafe { ptr::read_unaligned(lpcch_name) } as usize;
    // SAFETY: Validated writable `lp_name`.
    match unsafe { write_ansi_cstr(lp_name, cap, &name) } {
        Ok(n) => {
            // SAFETY: Validated writable `lpcch_name`.
            unsafe { ptr::write_unaligned(lpcch_name, n as u32) };
        }
        Err(_) => return ERROR_MORE_DATA as i32,
    }
    if is_valid_guest_mut_ptr(lp_class) && is_valid_guest_mut_ptr(lpcch_class) {
        // SAFETY: Validated writable `lpcch_class` / `lp_class`.
        let class_cap = unsafe { ptr::read_unaligned(lpcch_class) };
        if class_cap > 0 {
            // SAFETY: Validated writable `lp_class`.
            unsafe {
                ptr::write_unaligned(lp_class, 0);
                ptr::write_unaligned(lpcch_class, 0);
            }
        }
    }
    ERROR_SUCCESS as i32
});

cli7_abi_fn!(pub hle_reg_notify_change_key_value(
    h_key: usize,
    _b_watch_subtree: i32,
    _dw_notify_filter: u32,
    h_event: *mut c_void,
    f_asynchronous: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        ADVAPI32_DLL,
        "RegNotifyChangeKeyValue",
        HleCallDisposition::Handled,
    );
    if h_key == 0 {
        return ERROR_INVALID_HANDLE as i32;
    }
    if f_asynchronous != 0 && h_event.is_null() {
        return ERROR_INVALID_PARAMETER as i32;
    }
    ERROR_SUCCESS as i32
});

cli7_abi_fn!(pub hle_crypt_enum_providers_w(
    dw_index: u32,
    _pdw_reserved: *mut u32,
    _dw_flags: u32,
    pdw_prov_type: *mut u32,
    psz_prov_name: *mut u16,
    pcb_prov_name: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        ADVAPI32_DLL,
        "CryptEnumProvidersW",
        HleCallDisposition::Handled,
    );
    if dw_index > 0 {
        st.set_last_error(ERROR_NO_MORE_ITEMS);
        return 0;
    }
    if !is_valid_guest_mut_ptr(pcb_prov_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if is_valid_guest_mut_ptr(pdw_prov_type) {
        // PROV_RSA_AES = 24
        // SAFETY: Validated writable `pdw_prov_type`.
        unsafe { ptr::write_unaligned(pdw_prov_type, 24) };
    }
    let name = "Microsoft Enhanced RSA and AES Cryptographic Provider";
    let units: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    let needed_bytes = (units.len() * 2) as u32;
    // SAFETY: Validated writable `pcb_prov_name`.
    let cap_bytes = unsafe { ptr::read_unaligned(pcb_prov_name) };
    // SAFETY: Validated writable `pcb_prov_name`.
    unsafe { ptr::write_unaligned(pcb_prov_name, needed_bytes) };
    if psz_prov_name.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_guest_mut_ptr(psz_prov_name) || cap_bytes < needed_bytes {
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    // SAFETY: Validated writable `psz_prov_name` >= `needed_bytes`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), psz_prov_name, units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_crypt_destroy_key(h_key: usize) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "CryptDestroyKey", HleCallDisposition::Handled);
    if h_key == 0 {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_crypt_get_user_key(
    h_prov: usize,
    _dw_key_spec: u32,
    ph_user_key: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "CryptGetUserKey", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(ph_user_key) {
        // SAFETY: Validated writable `ph_user_key`.
        unsafe { ptr::write_unaligned(ph_user_key, 0) };
    }
    st.set_last_error(if h_prov == 0 {
        ERROR_INVALID_HANDLE
    } else {
        NTE_NO_KEY
    });
    0
});

cli7_abi_fn!(pub hle_crypt_get_prov_param(
    h_prov: usize,
    dw_param: u32,
    pb_data: *mut u8,
    pdw_data_len: *mut u32,
    _dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        ADVAPI32_DLL,
        "CryptGetProvParam",
        HleCallDisposition::Handled,
    );
    if h_prov == 0 || !is_valid_guest_mut_ptr(pdw_data_len) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // PP_NAME = 4, PP_CONTAINER = 6, PP_PROVTYPE = 16
    match dw_param {
        4 | 6 => {
            let text = if dw_param == 4 {
                "Microsoft Enhanced RSA and AES Cryptographic Provider"
            } else {
                "AnotherLayerSandbox"
            };
            let needed = (text.len() + 1) as u32;
            // SAFETY: Validated writable `pdw_data_len`.
            let cap = unsafe { ptr::read_unaligned(pdw_data_len) };
            // SAFETY: Validated writable `pdw_data_len`.
            unsafe { ptr::write_unaligned(pdw_data_len, needed) };
            if pb_data.is_null() {
                st.set_last_error(ERROR_SUCCESS);
                return 1;
            }
            if !is_valid_guest_mut_ptr(pb_data) || cap < needed {
                st.set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            // SAFETY: Validated writable `pb_data` >= `needed`.
            unsafe {
                let _ = write_ansi_cstr(pb_data, cap as usize, text);
            }
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        16 => {
            // SAFETY: Validated writable `pdw_data_len`.
            let cap = unsafe { ptr::read_unaligned(pdw_data_len) };
            // SAFETY: Validated writable `pdw_data_len`.
            unsafe { ptr::write_unaligned(pdw_data_len, 4) };
            if pb_data.is_null() {
                st.set_last_error(ERROR_SUCCESS);
                return 1;
            }
            if !is_valid_guest_mut_ptr(pb_data) || cap < 4 {
                st.set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            // SAFETY: Validated writable `pb_data` >= 4 bytes.
            unsafe { ptr::write_unaligned(pb_data.cast::<u32>(), 24) };
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        _ => {
            st.set_last_error(ERROR_NO_MORE_ITEMS);
            0
        }
    }
});

cli7_abi_fn!(pub hle_crypt_decrypt(
    _h_key: usize,
    _h_hash: usize,
    _final_block: i32,
    _dw_flags: u32,
    _pb_data: *mut u8,
    _pdw_data_len: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "CryptDecrypt", HleCallDisposition::Stubbed);
    st.set_last_error(NTE_BAD_KEY);
    0
});

cli7_abi_fn!(pub hle_crypt_export_key(
    _h_key: usize,
    _h_exp_key: usize,
    _dw_blob_type: u32,
    _dw_flags: u32,
    _pb_data: *mut u8,
    pdw_data_len: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "CryptExportKey", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(pdw_data_len) {
        // SAFETY: Validated writable `pdw_data_len`.
        unsafe { ptr::write_unaligned(pdw_data_len, 0) };
    }
    st.set_last_error(NTE_BAD_KEY);
    0
});

cli7_abi_fn!(pub hle_crypt_set_hash_param(
    _h_hash: usize,
    _dw_param: u32,
    _pb_data: *const u8,
    _dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "CryptSetHashParam", HleCallDisposition::Stubbed);
    st.set_last_error(NTE_NOT_SUPPORTED);
    0
});

cli7_abi_fn!(pub hle_crypt_sign_hash_w(
    _h_hash: usize,
    _dw_key_spec: u32,
    _sz_description: *const u16,
    _dw_flags: u32,
    _pb_signature: *mut u8,
    pdw_sig_len: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "CryptSignHashW", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(pdw_sig_len) {
        // SAFETY: Validated writable `pdw_sig_len`.
        unsafe { ptr::write_unaligned(pdw_sig_len, 0) };
    }
    st.set_last_error(NTE_NO_KEY);
    0
});

cli7_abi_fn!(pub hle_register_event_source_w(
    _lp_unc_server_name: *const u16,
    lp_source_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        ADVAPI32_DLL,
        "RegisterEventSourceW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_source_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let h = EVENT_LOG_HANDLE_BASE + st.next_handle.fetch_add(1, Ordering::Relaxed);
    st.event_logs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    st.set_last_error(ERROR_SUCCESS);
    h as *mut c_void
});

cli7_abi_fn!(pub hle_deregister_event_source(h_event_log: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        ADVAPI32_DLL,
        "DeregisterEventSource",
        HleCallDisposition::Handled,
    );
    let h = h_event_log as usize;
    if h == 0
        || !st
            .event_logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_report_event_w(
    h_event_log: *mut c_void,
    _w_type: u16,
    _w_category: u16,
    _dw_event_id: u32,
    _lp_user_sid: *const c_void,
    _w_num_strings: u16,
    _dw_data_size: u32,
    _lp_strings: *const *const u16,
    _lp_raw_data: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "ReportEventW", HleCallDisposition::Handled);
    let h = h_event_log as usize;
    if h == 0 {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli7_abi_fn!(pub hle_set_entries_in_acl_a(
    _c_count_of_explicit_entries: u32,
    _p_list_of_explicit_entries: *const c_void,
    _old_acl: *const u8,
    new_acl: *mut *mut u8,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "SetEntriesInAclA", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(new_acl) {
        return ERROR_INVALID_PARAMETER;
    }
    let Ok(layout) = Layout::from_size_align(8, 8) else {
        return ERROR_INVALID_PARAMETER;
    };
    // SAFETY: Non-zero 8-byte aligned layout for an empty `ACL` header.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return ERROR_INSUFFICIENT_BUFFER;
    }
    // SAFETY: Freshly allocated 8-byte ACL header (`ACL_REVISION = 2`).
    unsafe {
        let _ = hle_initialize_acl(raw, 8, 2);
    }
    st.standalone_acl_allocs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            raw as usize,
            OwnedAlloc {
                ptr: raw as usize,
                layout,
            },
        );
    // SAFETY: Validated writable `new_acl`.
    unsafe { ptr::write_unaligned(new_acl, raw) };
    ERROR_SUCCESS
});

cli7_abi_fn!(pub hle_set_security_info(
    handle: *mut c_void,
    _object_type: u32,
    _security_info: u32,
    _psid_owner: *const c_void,
    _psid_group: *const c_void,
    _p_dacl: *const c_void,
    _p_sacl: *const c_void,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(ADVAPI32_DLL, "SetSecurityInfo", HleCallDisposition::Handled);
    if handle.is_null() {
        return ERROR_INVALID_HANDLE;
    }
    ERROR_SUCCESS
});

// ---- 5. ws2_32.dll (7 symbols) ----

cli7_abi_fn!(pub hle_get_addr_info_w(
    p_node_name: *const u16,
    p_service_name: *const u16,
    p_hints: *const AddrInfoA,
    pp_result: *mut *mut AddrInfoA,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(WS2_32_DLL, "GetAddrInfoW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pp_result) {
        st.wsa_last_error.store(WSAEFAULT, Ordering::Release);
        return WSAEFAULT;
    }
    // SAFETY: Validated writable `pp_result`.
    unsafe { ptr::write_unaligned(pp_result, ptr::null_mut()) };
    if p_node_name.is_null() && p_service_name.is_null() {
        return 11001; // WSAHOST_NOT_FOUND
    }
    if (!p_node_name.is_null() && !is_valid_guest_ptr(p_node_name))
        || (!p_service_name.is_null() && !is_valid_guest_ptr(p_service_name))
        || (!p_hints.is_null() && !is_valid_guest_ptr(p_hints))
    {
        return WSAEFAULT;
    }
    let node_str = unsafe { read_wstr_bounded(p_node_name, 512) };
    let svc_str = unsafe { read_wstr_bounded(p_service_name, 128) };
    let (ai_flags, af_hint, sock_type_hint) = if p_hints.is_null() {
        (0, 0, 1)
    } else {
        // SAFETY: Validated readable `p_hints` (`ADDRINFOW` matches `ADDRINFOA` layout).
        let h = unsafe { ptr::read_unaligned(p_hints) };
        (h.ai_flags, h.ai_family, h.ai_socktype)
    };
    resolve_addrinfo_common(
        node_str.as_deref(),
        svc_str.as_deref(),
        ai_flags,
        af_hint,
        sock_type_hint,
        true,
        pp_result,
    )
});

cli7_abi_fn!(pub hle_free_addr_info_w(p_addr_info: *mut AddrInfoA) -> () {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(WS2_32_DLL, "FreeAddrInfoW", HleCallDisposition::Handled);
    unsafe { hle_ws2_freeaddrinfo(p_addr_info) };
});

cli7_abi_fn!(pub hle_wsa_socket_a(
    af: i32,
    sock_type: i32,
    protocol: i32,
    lp_protocol_info: *const c_void,
    g: u32,
    dw_flags: u32,
) -> usize {
    unsafe { hle_ws2_wsa_socket_w(af, sock_type, protocol, lp_protocol_info, g, dw_flags) }
});

cli7_abi_fn!(pub hle_wsa_get_overlapped_result(
    s: usize,
    lp_overlapped: *const Overlapped,
    lpcb_transfer: *mut u32,
    _f_wait: i32,
    lpdw_flags: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        WS2_32_DLL,
        "WSAGetOverlappedResult",
        HleCallDisposition::Handled,
    );
    if s == INVALID_HANDLE_VAL || !is_valid_guest_ptr(lp_overlapped) || !is_valid_guest_mut_ptr(lpcb_transfer)
    {
        st.wsa_last_error.store(WSAEINVAL, Ordering::Release);
        st.set_last_error(WSAEINVAL as u32);
        return 0;
    }
    // SAFETY: Validated readable `lp_overlapped`.
    let ov = unsafe { ptr::read_unaligned(lp_overlapped) };
    if (ov.internal & 0xFFFF_FFFF) == STATUS_PENDING_NT {
        st.wsa_last_error
            .store(WSA_IO_INCOMPLETE, Ordering::Release);
        st.set_last_error(ERROR_IO_INCOMPLETE);
        return 0;
    }
    // SAFETY: Validated writable `lpcb_transfer`.
    unsafe { ptr::write_unaligned(lpcb_transfer, ov.internal_high as u32) };
    if is_valid_guest_mut_ptr(lpdw_flags) {
        // SAFETY: Validated writable `lpdw_flags`.
        unsafe { ptr::write_unaligned(lpdw_flags, 0) };
    }
    st.wsa_last_error.store(0, Ordering::Release);
    1
});

cli7_abi_fn!(pub hle_wsa_send_to(
    s: usize,
    lp_buffers: *const WsaBuf,
    dw_buffer_count: u32,
    lp_number_of_bytes_sent: *mut u32,
    _dw_flags: u32,
    lp_to: *const u8,
    i_tolen: i32,
    lp_overlapped: *mut Overlapped,
    _lp_completion_routine: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(WS2_32_DLL, "WSASendTo", HleCallDisposition::Handled);
    if s == INVALID_HANDLE_VAL {
        st.wsa_last_error.store(WSAENOTSOCK, Ordering::Release);
        st.set_last_error(WSAENOTSOCK as u32);
        return SOCKET_ERROR;
    }
    if dw_buffer_count > 0 && !is_valid_guest_ptr(lp_buffers) {
        st.wsa_last_error.store(WSAEFAULT, Ordering::Release);
        st.set_last_error(WSAEFAULT as u32);
        return SOCKET_ERROR;
    }
    let to_addr = if !lp_to.is_null() && i_tolen > 0 {
        let Ok(addr) = parse_guest_sockaddr(lp_to, i_tolen) else {
            st.wsa_last_error.store(WSAEINVAL, Ordering::Release);
            st.set_last_error(WSAEINVAL as u32);
            return SOCKET_ERROR;
        };
        Some(addr)
    } else {
        None
    };
    let mut combined = Vec::new();
    for i in 0..(dw_buffer_count as usize).min(1024) {
        // SAFETY: Validated `lp_buffers` of `dw_buffer_count` entries.
        let wb = unsafe { ptr::read_unaligned(lp_buffers.add(i)) };
        if wb.len > 0 {
            if !is_valid_guest_ptr(wb.buf) {
                st.wsa_last_error.store(WSAEFAULT, Ordering::Release);
                return SOCKET_ERROR;
            }
            let take = (wb.len as usize).min(1024 * 1024);
            // SAFETY: Validated readable guest buffer.
            let slice = unsafe { std::slice::from_raw_parts(wb.buf, take) };
            combined.extend_from_slice(slice);
        }
    }
    let sent = st.with_winsock(|ws, rec| {
        let n = if let Some(addr) = to_addr {
            ws.sendto(s as u64, &combined, addr, rec)
        } else {
            ws.send(s as u64, &combined, rec)
        };
        if n < 0 {
            let err = ws.get_last_error();
            st.wsa_last_error.store(err, Ordering::Release);
            st.set_last_error(err as u32);
        }
        n
    });
    if sent < 0 {
        return SOCKET_ERROR;
    }
    if is_valid_guest_mut_ptr(lp_number_of_bytes_sent) {
        // SAFETY: Validated writable `lp_number_of_bytes_sent`.
        unsafe { ptr::write_unaligned(lp_number_of_bytes_sent, sent as u32) };
    }
    if is_valid_guest_mut_ptr(lp_overlapped) {
        // SAFETY: Validated writable `lp_overlapped`.
        unsafe {
            ptr::write_unaligned(&raw mut (*lp_overlapped).internal, 0);
            ptr::write_unaligned(&raw mut (*lp_overlapped).internal_high, sent as usize);
        }
    }
    st.wsa_last_error.store(0, Ordering::Release);
    0
});

#[repr(transparent)]
struct SyncStaticCell<T>(std::cell::UnsafeCell<T>);

// SAFETY: Used strictly for fixed-layout static Win64 CRT/Winsock stub descriptors
// whose addresses are handed to guest code via ABI pointers (`getservbyname` / `_create_locale`).
unsafe impl<T> Sync for SyncStaticCell<T> {}

impl<T> SyncStaticCell<T> {
    const fn new(val: T) -> Self {
        Self(std::cell::UnsafeCell::new(val))
    }

    fn as_mut_ptr(&self) -> *mut T {
        self.0.get()
    }
}

static SERVENT_ALIASES_EMPTY: [usize; 1] = [0];
static SERVENT_HTTP: SyncStaticCell<ServentStorage> = SyncStaticCell::new(ServentStorage {
    s_name: c"http".as_ptr().cast(),
    s_aliases: (&raw const SERVENT_ALIASES_EMPTY).cast(),
    s_port: 80i16.to_be(),
    s_proto: c"tcp".as_ptr().cast(),
});
static SERVENT_HTTPS: SyncStaticCell<ServentStorage> = SyncStaticCell::new(ServentStorage {
    s_name: c"https".as_ptr().cast(),
    s_aliases: (&raw const SERVENT_ALIASES_EMPTY).cast(),
    s_port: 443i16.to_be(),
    s_proto: c"tcp".as_ptr().cast(),
});
static SERVENT_DOMAIN: SyncStaticCell<ServentStorage> = SyncStaticCell::new(ServentStorage {
    s_name: c"domain".as_ptr().cast(),
    s_aliases: (&raw const SERVENT_ALIASES_EMPTY).cast(),
    s_port: 53i16.to_be(),
    s_proto: c"udp".as_ptr().cast(),
});

cli7_abi_fn!(pub hle_getservbyname(name: *const u8, _proto: *const u8) -> *mut c_void {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(WS2_32_DLL, "getservbyname", HleCallDisposition::Handled);
    let Some(s) = (unsafe { read_cstr_bounded(name, 128) }) else {
        st.wsa_last_error.store(WSANO_DATA, Ordering::Release);
        st.set_last_error(WSANO_DATA as u32);
        return ptr::null_mut();
    };
    match s.to_ascii_lowercase().as_str() {
        "http" | "www" => SERVENT_HTTP.as_mut_ptr().cast::<c_void>(),
        "https" => SERVENT_HTTPS.as_mut_ptr().cast::<c_void>(),
        "domain" => SERVENT_DOMAIN.as_mut_ptr().cast::<c_void>(),
        _ => {
            st.wsa_last_error.store(WSANO_DATA, Ordering::Release);
            st.set_last_error(WSANO_DATA as u32);
            ptr::null_mut()
        }
    }
});

cli7_abi_fn!(pub hle_getservbyport(port: i32, _proto: *const u8) -> *mut c_void {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(WS2_32_DLL, "getservbyport", HleCallDisposition::Handled);
    let host_port = u16::from_be(port as u16);
    match host_port {
        80 => SERVENT_HTTP.as_mut_ptr().cast::<c_void>(),
        443 => SERVENT_HTTPS.as_mut_ptr().cast::<c_void>(),
        53 => SERVENT_DOMAIN.as_mut_ptr().cast::<c_void>(),
        _ => {
            st.wsa_last_error.store(WSANO_DATA, Ordering::Release);
            st.set_last_error(WSANO_DATA as u32);
            ptr::null_mut()
        }
    }
});

// ---- 6. dbghelp / msvcp140 / vcruntime140 (5 symbols) ----

cli7_abi_fn!(pub hle_undecorate_symbol_name(
    name: *const u8,
    output_string: *mut u8,
    max_string_length: u32,
    _flags: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        DBGHELP_DLL,
        "UnDecorateSymbolName",
        HleCallDisposition::Handled,
    );
    let Some(raw) = (unsafe { read_cstr_bounded(name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !is_valid_guest_mut_ptr(output_string) || max_string_length == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let clean = raw
        .strip_prefix('?')
        .and_then(|rest| rest.split('@').next())
        .filter(|s| !s.is_empty())
        .unwrap_or(&raw);
    let take = clean.len().min((max_string_length as usize).saturating_sub(1));
    // SAFETY: `output_string` validated writable for at least `max_string_length` bytes.
    unsafe {
        if take > 0 {
            ptr::copy_nonoverlapping(clean.as_ptr(), output_string, take);
        }
        ptr::write_unaligned(output_string.add(take), 0);
    }
    st.set_last_error(ERROR_SUCCESS);
    take as u32
});

fn raise_std_error(sym: &str, msg: *const u8) -> ! {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(MSVCP140_DLL, sym, HleCallDisposition::Handled);
    let _msg = unsafe { read_cstr_bounded(msg, 512) };
    if let Some(hooks) = active_hooks() {
        (hooks.exit_process)(3);
    }
    std::process::abort();
}

cli7_abi_fn!(pub hle_std_xlength_error(msg: *const u8) -> ! {
    raise_std_error("?_Xlength_error@std@@YAXPEBD@Z", msg)
});

cli7_abi_fn!(pub hle_std_xout_of_range(msg: *const u8) -> ! {
    raise_std_error("?_Xout_of_range@std@@YAXPEBD@Z", msg)
});

cli7_abi_fn!(pub hle_std_exception_copy(
    from: *const StdExceptionData,
    to: *mut StdExceptionData,
) -> () {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        VCRUNTIME140_DLL,
        "__std_exception_copy",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(from) || !is_valid_guest_mut_ptr(to) {
        return;
    }
    // SAFETY: Both pointers passed guest validation.
    let src = unsafe { ptr::read_unaligned(from) };
    if src.do_free != 0 && is_valid_guest_ptr(src.what) {
        if let Some(text) = unsafe { read_cstr_bounded(src.what, 4096) } {
            let mut bytes = text.into_bytes();
            bytes.push(0);
            if let Ok(layout) = Layout::from_size_align(bytes.len(), 1) {
                // SAFETY: Non-zero layout.
                let raw = unsafe { alloc_zeroed(layout) };
                if !raw.is_null() {
                    // SAFETY: `raw` holds `bytes.len()` writable bytes.
                    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len()) };
                    st.exception_dups
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(raw as usize, layout);
                    // SAFETY: Validated writable `to`.
                    unsafe {
                        ptr::write_unaligned(
                            to,
                            StdExceptionData {
                                what: raw,
                                do_free: 1,
                            },
                        );
                    }
                    return;
                }
            }
        }
    }
    // SAFETY: Validated writable `to`.
    unsafe {
        ptr::write_unaligned(
            to,
            StdExceptionData {
                what: src.what,
                do_free: 0,
            },
        );
    }
});

cli7_abi_fn!(pub hle_std_exception_destroy(data: *mut StdExceptionData) -> () {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        VCRUNTIME140_DLL,
        "__std_exception_destroy",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(data) {
        return;
    }
    // SAFETY: Validated writable `data`.
    let cur = unsafe { ptr::read_unaligned(data) };
    if cur.do_free != 0 && !cur.what.is_null() {
        if let Some(layout) = st
            .exception_dups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(cur.what as usize))
        {
            // SAFETY: Allocated with `alloc_zeroed(layout)`.
            unsafe { dealloc(cur.what, layout) };
        }
    }
    // SAFETY: Validated writable `data`.
    unsafe {
        ptr::write_unaligned(
            data,
            StdExceptionData {
                what: ptr::null_mut(),
                do_free: 0,
            },
        );
    }
});

// ---- 7. ucrtbase / msvcrt (37 symbols) ----

const fn build_pctype_table() -> [u16; 257] {
    const UPPER: u16 = 0x0001;
    const LOWER: u16 = 0x0002;
    const DIGIT: u16 = 0x0004;
    const SPACE: u16 = 0x0008;
    const PUNCT: u16 = 0x0010;
    const CONTROL: u16 = 0x0020;
    const BLANK: u16 = 0x0040;
    const HEX: u16 = 0x0080;

    let mut tbl = [0u16; 257];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut mask = 0u16;
        if b < 0x20 || b == 0x7F {
            mask |= CONTROL;
        }
        if b == b' ' || (b >= 0x09 && b <= 0x0D) {
            mask |= SPACE;
        }
        if b == b' ' || b == b'\t' {
            mask |= BLANK;
        }
        if b.is_ascii_uppercase() {
            mask |= UPPER;
        }
        if b.is_ascii_lowercase() {
            mask |= LOWER;
        }
        if b.is_ascii_digit() {
            mask |= DIGIT;
        }
        if b.is_ascii_hexdigit() {
            mask |= HEX;
        }
        if b.is_ascii_punctuation() {
            mask |= PUNCT;
        }
        tbl[i + 1] = mask;
        i += 1;
    }
    tbl
}

static PCTYPE_TABLE: [u16; 257] = build_pctype_table();
static SYS_NERR_VAL: i32 = 132;
// Public prefix of UCRT `__crt_locale_data_public` so inline `isdigit_l` / `isctype`
// macros read a valid C-locale table instead of dereferencing NULL.
#[repr(C)]
#[derive(Clone, Copy)]
struct CrtLocinfoPublic {
    locale_pctype: *const u16,
    locale_mb_cur_max: i32,
    locale_lc_codepage: u32,
    _reserved: [u8; 496],
}

const _: () = assert!(size_of::<CrtLocinfoPublic>() == 512);

static LOCINFO_STUB: SyncStaticCell<CrtLocinfoPublic> = SyncStaticCell::new(CrtLocinfoPublic {
    locale_pctype: PCTYPE_TABLE.as_ptr().wrapping_add(1),
    locale_mb_cur_max: 1,
    locale_lc_codepage: 0,
    _reserved: [0u8; 496],
});
static MBCINFO_STUB: SyncStaticCell<[u8; 512]> = SyncStaticCell::new([0u8; 512]);
static DEFAULT_LOCALE_DATA: SyncStaticCell<CrtLocaleData> = SyncStaticCell::new(CrtLocaleData {
    locinfo: LOCINFO_STUB.0.get().cast(),
    mbcinfo: MBCINFO_STUB.0.get().cast(),
});

cli7_abi_fn!(pub hle_crt_getch() -> i32 {
    unsafe { hle_crt_getchar() }
});

cli7_abi_fn!(pub hle_crt_wcspbrk(str_ptr: *const u16, control_ptr: *const u16) -> *const u16 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "wcspbrk", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(str_ptr) || !is_valid_guest_ptr(control_ptr) {
        return ptr::null();
    }
    let mut ctrl = Vec::new();
    for i in 0..4096usize {
        // SAFETY: Validated readable NUL-terminated `control_ptr`.
        let u = unsafe { ptr::read_unaligned(control_ptr.add(i)) };
        if u == 0 {
            break;
        }
        ctrl.push(u);
    }
    for i in 0..32768usize {
        // SAFETY: Validated readable NUL-terminated `str_ptr`.
        let u = unsafe { ptr::read_unaligned(str_ptr.add(i)) };
        if u == 0 {
            break;
        }
        if ctrl.contains(&u) {
            // SAFETY: `i` is within the NUL-terminated `str_ptr`.
            return unsafe { str_ptr.add(i) };
        }
    }
    ptr::null()
});

cli7_abi_fn!(pub hle_crt_callnewh(_size: usize) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "_callnewh", HleCallDisposition::Handled);
    0
});

cli7_abi_fn!(pub hle_crt_rotl64(value: u64, shift: i32) -> u64 {
    value.rotate_left((shift as u32) & 63)
});

cli7_abi_fn!(pub hle_crt_strtod_l(
    nptr: *const u8,
    endptr: *mut *const u8,
    _locale: *mut c_void,
) -> f64 {
    unsafe { hle_crt_strtod(nptr, endptr) }
});

cli7_abi_fn!(pub hle_crt_strtof(nptr: *const u8, endptr: *mut *const u8) -> f32 {
    unsafe { hle_crt_strtod(nptr, endptr) as f32 }
});

cli7_abi_fn!(pub hle_crt_wcrtomb_s(
    p_retval: *mut usize,
    dst: *mut u8,
    size_in_bytes: usize,
    wc: u16,
    mbstate: *mut u64,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "wcrtomb_s", HleCallDisposition::Handled);
    if is_valid_guest_mut_ptr(p_retval) {
        // SAFETY: Validated writable `p_retval`.
        unsafe { ptr::write_unaligned(p_retval, usize::MAX) };
    }
    if dst.is_null() && size_in_bytes == 0 {
        if is_valid_guest_mut_ptr(p_retval) {
            // SAFETY: Validated writable `p_retval`.
            unsafe { ptr::write_unaligned(p_retval, 1) };
        }
        return 0;
    }
    if !is_valid_guest_mut_ptr(dst) || size_in_bytes == 0 {
        return EINVAL_CRT;
    }
    let mut tmp = [0u8; 8];
    let n = unsafe { hle_crt_wcrtomb(tmp.as_mut_ptr(), wc, mbstate) };
    if n == usize::MAX {
        return 42; // EILSEQ
    }
    if n > size_in_bytes {
        // SAFETY: Validated writable `dst`.
        unsafe { ptr::write_unaligned(dst, 0) };
        return ERANGE_CRT;
    }
    // SAFETY: `n <= size_in_bytes` and `dst` is writable.
    unsafe { ptr::copy_nonoverlapping(tmp.as_ptr(), dst, n) };
    if is_valid_guest_mut_ptr(p_retval) {
        // SAFETY: Validated writable `p_retval`.
        unsafe { ptr::write_unaligned(p_retval, n) };
    }
    0
});

cli7_abi_fn!(pub hle_crt_heapwalk(_entry_info: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "_heapwalk", HleCallDisposition::Handled);
    HEAP_END
});

cli7_abi_fn!(pub hle_crt_pctype_func() -> *const u16 {
    // SAFETY: Points to index 1 of static 257-element `PCTYPE_TABLE`.
    unsafe { PCTYPE_TABLE.as_ptr().add(1) }
});

cli7_abi_fn!(pub hle_crt_create_locale(_category: i32, _locale: *const u8) -> *mut c_void {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "_create_locale", HleCallDisposition::Handled);
    DEFAULT_LOCALE_DATA.as_mut_ptr().cast::<c_void>()
});

cli7_abi_fn!(pub hle_crt_free_locale(_locale: *mut c_void) -> () {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "_free_locale", HleCallDisposition::Handled);
});

cli7_abi_fn!(pub hle_crt_sys_nerr() -> *const i32 {
    &raw const SYS_NERR_VAL
});

fn errno_message(errnum: i32) -> &'static str {
    match errnum {
        0 => "No error",
        1 => "Operation not permitted",
        2 => "No such file or directory",
        5 => "Input/output error",
        9 => "Bad file descriptor",
        12 => "Not enough space",
        13 => "Permission denied",
        17 => "File exists",
        22 => "Invalid argument",
        24 => "Too many open files",
        28 => "No space left on device",
        34 => "Result too large",
        42 => "Illegal byte sequence",
        _ => "Unknown error",
    }
}

cli7_abi_fn!(pub hle_crt_strerror_s(buf: *mut u8, size_in_bytes: usize, errnum: i32) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "strerror_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(buf) || size_in_bytes == 0 {
        return EINVAL_CRT;
    }
    let msg = errno_message(errnum);
    let take = msg.len().min(size_in_bytes.saturating_sub(1));
    // SAFETY: `buf` validated writable for `size_in_bytes`.
    unsafe {
        if take > 0 {
            ptr::copy_nonoverlapping(msg.as_ptr(), buf, take);
        }
        ptr::write_unaligned(buf.add(take), 0);
    }
    0
});

fn is_wctype_pred(wc: u16, pred: impl FnOnce(char) -> bool) -> i32 {
    if wc == 0xFFFF {
        return 0;
    }
    match char::from_u32(u32::from(wc)) {
        Some(ch) if pred(ch) => 1,
        _ => 0,
    }
}

cli7_abi_fn!(pub hle_crt_iswalpha_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, char::is_alphabetic)
});
cli7_abi_fn!(pub hle_crt_iswcntrl_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, char::is_control)
});
cli7_abi_fn!(pub hle_crt_iswdigit_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, |c| c.is_ascii_digit())
});
cli7_abi_fn!(pub hle_crt_iswlower_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, char::is_lowercase)
});
cli7_abi_fn!(pub hle_crt_iswprint_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, |c| !c.is_control())
});
cli7_abi_fn!(pub hle_crt_iswpunct_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, |c| c.is_ascii_punctuation())
});
cli7_abi_fn!(pub hle_crt_iswspace_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, char::is_whitespace)
});
cli7_abi_fn!(pub hle_crt_iswupper_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, char::is_uppercase)
});
cli7_abi_fn!(pub hle_crt_iswxdigit_l(wc: u16, _loc: *mut c_void) -> i32 {
    is_wctype_pred(wc, |c| c.is_ascii_hexdigit())
});

cli7_abi_fn!(pub hle_crt_isblank(c: i32) -> i32 {
    i32::from(c == i32::from(b' ') || c == i32::from(b'\t'))
});

cli7_abi_fn!(pub hle_crt_tolower_l(c: i32, _loc: *mut c_void) -> i32 {
    if (0..=255).contains(&c) {
        i32::from((c as u8).to_ascii_lowercase())
    } else {
        c
    }
});

cli7_abi_fn!(pub hle_crt_toupper_l(c: i32, _loc: *mut c_void) -> i32 {
    if (0..=255).contains(&c) {
        i32::from((c as u8).to_ascii_uppercase())
    } else {
        c
    }
});

cli7_abi_fn!(pub hle_crt_towlower_l(wc: u16, _loc: *mut c_void) -> u16 {
    if wc == 0xFFFF {
        return wc;
    }
    char::from_u32(u32::from(wc))
        .and_then(|c| c.to_lowercase().next())
        .and_then(|c| u16::try_from(c as u32).ok())
        .unwrap_or(wc)
});

cli7_abi_fn!(pub hle_crt_towupper_l(wc: u16, _loc: *mut c_void) -> u16 {
    if wc == 0xFFFF {
        return wc;
    }
    char::from_u32(u32::from(wc))
        .and_then(|c| c.to_uppercase().next())
        .and_then(|c| u16::try_from(c as u32).ok())
        .unwrap_or(wc)
});

cli7_abi_fn!(pub hle_crt_strcoll_l(
    s1: *const u8,
    s2: *const u8,
    _loc: *mut c_void,
) -> i32 {
    let a = unsafe { read_cstr_bounded(s1, 65536) }.unwrap_or_default();
    let b = unsafe { read_cstr_bounded(s2, 65536) }.unwrap_or_default();
    match a.as_bytes().cmp(b.as_bytes()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
});

cli7_abi_fn!(pub hle_crt_strxfrm_l(
    dst: *mut u8,
    src: *const u8,
    max_count: usize,
    _loc: *mut c_void,
) -> usize {
    let Some(s) = (unsafe { read_cstr_bounded(src, 65536) }) else {
        return 0;
    };
    let len = s.len();
    if max_count > 0 && is_valid_guest_mut_ptr(dst) {
        let take = len.min(max_count - 1);
        // SAFETY: `dst` validated writable for at least `max_count` bytes.
        unsafe {
            if take > 0 {
                ptr::copy_nonoverlapping(s.as_ptr(), dst, take);
            }
            ptr::write_unaligned(dst.add(take), 0);
        }
    }
    len
});

cli7_abi_fn!(pub hle_crt_wcscoll_l(
    s1: *const u16,
    s2: *const u16,
    _loc: *mut c_void,
) -> i32 {
    let a = unsafe { read_wstr_bounded(s1, 32768) }.unwrap_or_default();
    let b = unsafe { read_wstr_bounded(s2, 32768) }.unwrap_or_default();
    match a.encode_utf16().cmp(b.encode_utf16()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
});

cli7_abi_fn!(pub hle_crt_wcsxfrm_l(
    dst: *mut u16,
    src: *const u16,
    max_count: usize,
    _loc: *mut c_void,
) -> usize {
    let Some(s) = (unsafe { read_wstr_bounded(src, 32768) }) else {
        return 0;
    };
    let units: Vec<u16> = s.encode_utf16().collect();
    if max_count > 0 && is_valid_guest_mut_ptr(dst) {
        let take = units.len().min(max_count - 1);
        // SAFETY: `dst` validated writable for `max_count` u16 units.
        unsafe {
            if take > 0 {
                ptr::copy_nonoverlapping(units.as_ptr(), dst, take);
            }
            ptr::write_unaligned(dst.add(take), 0);
        }
    }
    units.len()
});

cli7_abi_fn!(pub hle_crt_mbrlen(s: *const u8, n: usize, _ps: *mut u64) -> usize {
    if s.is_null() {
        return 0;
    }
    if !is_valid_guest_ptr(s) || n == 0 {
        return usize::MAX - 1;
    }
    // SAFETY: Validated `s` with `n >= 1`.
    let b0 = unsafe { ptr::read_unaligned(s) };
    if b0 == 0 {
        return 0;
    }
    if b0 < 0x80 {
        1
    } else {
        let expected = if (b0 & 0xE0) == 0xC0 {
            2
        } else if (b0 & 0xF0) == 0xE0 {
            3
        } else if (b0 & 0xF8) == 0xF0 {
            4
        } else {
            return usize::MAX;
        };
        if n < expected {
            usize::MAX - 1
        } else {
            expected
        }
    }
});

cli7_abi_fn!(pub hle_crt_mbtowc_l(
    pwc: *mut u16,
    s: *const u8,
    n: usize,
    _loc: *mut c_void,
) -> i32 {
    if s.is_null() {
        return 0;
    }
    if !is_valid_guest_ptr(s) || n == 0 {
        return -1;
    }
    // SAFETY: Validated `s` with `n >= 1`.
    let b0 = unsafe { ptr::read_unaligned(s) };
    if b0 == 0 {
        if is_valid_guest_mut_ptr(pwc) {
            // SAFETY: Validated writable `pwc`.
            unsafe { ptr::write_unaligned(pwc, 0) };
        }
        return 0;
    }
    let take = n.min(4);
    let mut buf = [0u8; 4];
    for (idx, slot) in buf.iter_mut().take(take).enumerate() {
        // SAFETY: `idx < n` and `s` validated.
        *slot = unsafe { ptr::read_unaligned(s.add(idx)) };
    }
    for len in 1..=take {
        if let Ok(text) = std::str::from_utf8(&buf[..len]) {
            if let Some(ch) = text.chars().next() {
                if is_valid_guest_mut_ptr(pwc) {
                    let mut u16_buf = [0u16; 2];
                    let enc = ch.encode_utf16(&mut u16_buf);
                    // SAFETY: Validated writable `pwc`.
                    unsafe { ptr::write_unaligned(pwc, enc[0]) };
                }
                return len as i32;
            }
        }
    }
    -1
});

cli7_abi_fn!(pub hle_crt_gmtime64_s(
    tm_dest: *mut CrtTm,
    source_time: *const i64,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "_gmtime64_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(tm_dest) || !is_valid_guest_ptr(source_time) {
        return EINVAL_CRT;
    }
    let tm_ptr = unsafe { hle_crt_gmtime64(source_time.cast::<c_void>().cast()) };
    if tm_ptr.is_null() {
        return EINVAL_CRT;
    }
    // SAFETY: `tm_ptr` points to TLS `CrtTm` and `tm_dest` is validated writable.
    unsafe { ptr::write_unaligned(tm_dest, ptr::read_unaligned(tm_ptr)) };
    0
});

cli7_abi_fn!(pub hle_crt_strftime_l(
    str_dest: *mut u8,
    maxsize: usize,
    format: *const u8,
    timeptr: *const CrtTm,
    _loc: *mut c_void,
) -> usize {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(UCRTBASE_DLL, "_strftime_l", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(str_dest)
        || maxsize == 0
        || !is_valid_guest_ptr(format)
        || !is_valid_guest_ptr(timeptr)
    {
        return 0;
    }
    let Some(fmt) = (unsafe { read_cstr_bounded(format, 4096) }) else {
        return 0;
    };
    // SAFETY: Validated readable `timeptr`.
    let tm = unsafe { ptr::read_unaligned(timeptr) };
    let mut out = String::new();
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let Some(spec) = chars.next() else {
            break;
        };
        let spec = if spec == '#' || spec == 'E' || spec == 'O' {
            chars.next().unwrap_or(spec)
        } else {
            spec
        };
        const WDAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
        const WDAYS_FULL: [&str; 7] = [
            "Sunday",
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
        ];
        const MONTHS_SHORT: [&str; 12] = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];
        const MONTHS_FULL: [&str; 12] = [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ];
        let year = tm.tm_year.saturating_add(1900);
        let mon = (tm.tm_mon.clamp(0, 11)) as usize;
        let mday = tm.tm_mday.clamp(1, 31);
        let wday = (tm.tm_wday.clamp(0, 6)) as usize;
        let hour = tm.tm_hour.clamp(0, 23);
        let min = tm.tm_min.clamp(0, 59);
        let sec = tm.tm_sec.clamp(0, 60);
        match spec {
            '%' => out.push('%'),
            'a' => out.push_str(WDAYS_SHORT[wday]),
            'A' => out.push_str(WDAYS_FULL[wday]),
            'b' | 'h' => out.push_str(MONTHS_SHORT[mon]),
            'B' => out.push_str(MONTHS_FULL[mon]),
            'Y' => out.push_str(&format!("{year:04}")),
            'y' => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            'm' => out.push_str(&format!("{:02}", mon + 1)),
            'd' => out.push_str(&format!("{mday:02}")),
            'e' => out.push_str(&format!("{mday:2}")),
            'H' => out.push_str(&format!("{hour:02}")),
            'I' => {
                let h12 = match hour % 12 {
                    0 => 12,
                    v => v,
                };
                out.push_str(&format!("{h12:02}"));
            }
            'M' => out.push_str(&format!("{min:02}")),
            'S' => out.push_str(&format!("{sec:02}")),
            'p' => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            'j' => out.push_str(&format!("{:03}", tm.tm_yday.clamp(0, 365) + 1)),
            'w' => out.push_str(&format!("{wday}")),
            'F' => out.push_str(&format!("{year:04}-{:02}-{mday:02}", mon + 1)),
            'T' | 'X' => out.push_str(&format!("{hour:02}:{min:02}:{sec:02}")),
            'R' => out.push_str(&format!("{hour:02}:{min:02}")),
            'D' | 'x' => out.push_str(&format!("{:02}/{mday:02}/{:02}", mon + 1, year.rem_euclid(100))),
            'Z' => out.push_str("UTC"),
            'z' => out.push_str("+0000"),
            'c' => out.push_str(&format!(
                "{} {} {:2} {hour:02}:{min:02}:{sec:02} {year:04}",
                WDAYS_SHORT[wday], MONTHS_SHORT[mon], mday
            )),
            other => {
                out.push('%');
                out.push(other);
            }
        }
    }
    if out.len() + 1 > maxsize {
        // SAFETY: Validated writable `str_dest` with `maxsize >= 1`.
        unsafe { ptr::write_unaligned(str_dest, 0) };
        return 0;
    }
    // SAFETY: `out.len() + 1 <= maxsize` and `str_dest` is writable.
    unsafe { write_ansi_cstr(str_dest, maxsize, &out).unwrap_or(0) }
});

cli7_abi_fn!(pub hle_crt_lround(x: f64) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let r = x.round();
    if r >= f64::from(i32::MAX) {
        i32::MAX
    } else if r <= f64::from(i32::MIN) {
        i32::MIN
    } else {
        r as i32
    }
});

cli7_abi_fn!(pub hle_crt_rint(x: f64) -> f64 {
    x.round_ties_even()
});

// ---- 8. ntdll.dll (49 symbols) ----

cli7_abi_fn!(pub hle_ntdll_rtl_capture_stack_back_trace(
    frames_to_skip: u32,
    frames_to_capture: u32,
    back_trace: *mut *mut c_void,
    back_trace_hash: *mut u32,
) -> u16 {
    unsafe {
        hle_rtl_capture_stack_back_trace(
            frames_to_skip,
            frames_to_capture,
            back_trace,
            back_trace_hash,
        )
    }
});

cli7_abi_fn!(pub hle_ntdll_ver_set_condition_mask(
    condition_mask: u64,
    type_mask: u32,
    condition: u8,
) -> u64 {
    unsafe { hle_ver_set_condition_mask(condition_mask, type_mask, condition) }
});

cli7_abi_fn!(pub hle_nt_allocate_virtual_memory(
    _process_handle: *mut c_void,
    base_address: *mut *mut c_void,
    _zero_bits: usize,
    region_size: *mut usize,
    allocation_type: u32,
    protect: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtAllocateVirtualMemory",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(base_address) || !is_valid_guest_mut_ptr(region_size) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Both pointers passed guest validation.
    let req_base = unsafe { ptr::read_unaligned(base_address) };
    // SAFETY: Validated readable/writable `region_size`.
    let req_size = unsafe { ptr::read_unaligned(region_size) };
    if req_size == 0 {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    let aligned_size = req_size.next_multiple_of(PAGE_SIZE_BYTES);
    let allocated = if let Some(hooks) = active_hooks() {
        (hooks.virtual_alloc)(req_base, aligned_size, allocation_type, protect)
    } else if req_base.is_null() {
        if let Ok(layout) = Layout::from_size_align(aligned_size, PAGE_SIZE_BYTES) {
            // SAFETY: Non-zero aligned layout.
            let raw = unsafe { alloc_zeroed(layout) };
            if raw.is_null() {
                ptr::null_mut()
            } else {
                st.standalone_vm
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(raw as usize, layout);
                raw.cast::<c_void>()
            }
        } else {
            ptr::null_mut()
        }
    } else {
        req_base
    };
    if allocated.is_null() {
        return st.set_ntstatus(STATUS_NO_MEMORY_NT);
    }
    // SAFETY: Both pointers validated writable above.
    unsafe {
        ptr::write_unaligned(base_address, allocated);
        ptr::write_unaligned(region_size, aligned_size);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_free_virtual_memory(
    _process_handle: *mut c_void,
    base_address: *mut *mut c_void,
    region_size: *mut usize,
    free_type: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtFreeVirtualMemory", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(base_address) || !is_valid_guest_mut_ptr(region_size) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Both pointers validated above.
    let addr = unsafe { ptr::read_unaligned(base_address) };
    // SAFETY: Validated readable `region_size`.
    let sz = unsafe { ptr::read_unaligned(region_size) };
    if addr.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    let ok = if let Some(hooks) = active_hooks() {
        (hooks.virtual_free)(addr, sz, free_type) != 0
    } else if (free_type & 0x8000) != 0 {
        if let Some(layout) = st
            .standalone_vm
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(addr as usize))
        {
            // SAFETY: Allocated with `alloc_zeroed(layout)`.
            unsafe { dealloc(addr.cast::<u8>(), layout) };
        }
        true
    } else {
        true
    };
    if ok {
        st.set_ntstatus(NTSTATUS_SUCCESS)
    } else {
        st.set_ntstatus(NTSTATUS_INVALID_PARAMETER)
    }
});

cli7_abi_fn!(pub hle_nt_set_information_virtual_memory(
    _process_handle: *mut c_void,
    _vm_information_class: u32,
    _number_of_entries: usize,
    virtual_addresses: *const c_void,
    _vm_information: *const c_void,
    _vm_information_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtSetInformationVirtualMemory",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(virtual_addresses) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_create_section(
    section_handle: *mut *mut c_void,
    _desired_access: u32,
    object_attributes: *const ObjectAttributes,
    maximum_size: *const i64,
    section_page_protection: u32,
    _allocation_attributes: u32,
    file_handle: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtCreateSection", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(section_handle) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `section_handle`.
    unsafe { ptr::write_unaligned(section_handle, ptr::null_mut()) };
    let max_sz = if is_valid_guest_ptr(maximum_size) {
        // SAFETY: Validated readable `maximum_size`.
        unsafe { ptr::read_unaligned(maximum_size) }.max(0) as u64
    } else {
        0
    };
    let name_w = if is_valid_guest_ptr(object_attributes) {
        // SAFETY: Validated readable `object_attributes`.
        let oa = unsafe { ptr::read_unaligned(object_attributes) };
        unsafe { read_unicode_string(oa.object_name) }
    } else {
        None
    };
    let name_buf: Option<Vec<u16>> = name_w
        .as_deref()
        .map(|s| s.encode_utf16().chain(std::iter::once(0)).collect());
    if let Some(hooks) = active_hooks() {
        let h = (hooks.create_file_mapping_w)(
            if file_handle.is_null() {
                INVALID_HANDLE_VAL as *mut c_void
            } else {
                file_handle
            },
            ptr::null_mut(),
            section_page_protection,
            (max_sz >> 32) as u32,
            max_sz as u32,
            name_buf.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
        );
        if h.is_null() {
            return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
        }
        // SAFETY: Validated writable `section_handle`.
        unsafe { ptr::write_unaligned(section_handle, h) };
        return st.set_ntstatus(NTSTATUS_SUCCESS);
    }
    st.set_ntstatus(NTSTATUS_NOT_SUPPORTED)
});

cli7_abi_fn!(pub hle_nt_map_view_of_section(
    section_handle: *mut c_void,
    _process_handle: *mut c_void,
    base_address: *mut *mut c_void,
    _zero_bits: usize,
    _commit_size: usize,
    section_offset: *mut i64,
    view_size: *mut usize,
    _inherit_disposition: u32,
    _allocation_type: u32,
    win32_protect: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtMapViewOfSection", HleCallDisposition::Handled);
    if section_handle.is_null()
        || !is_valid_guest_mut_ptr(base_address)
        || !is_valid_guest_mut_ptr(view_size)
    {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    let offset = if is_valid_guest_ptr(section_offset) {
        // SAFETY: Validated readable `section_offset`.
        unsafe { ptr::read_unaligned(section_offset) }.max(0) as u64
    } else {
        0
    };
    // SAFETY: Both pointers validated above.
    let req_base = unsafe { ptr::read_unaligned(base_address) };
    // SAFETY: Validated readable `view_size`.
    let req_view = unsafe { ptr::read_unaligned(view_size) };
    let desired_access = match win32_protect {
        0x04 | 0x08 | 0x40 | 0x80 => 0x0002,
        0x20 => 0x0020,
        _ => 0x0004,
    };
    if let Some(hooks) = active_hooks() {
        let mapped = (hooks.map_view_of_file_ex)(
            section_handle,
            desired_access,
            (offset >> 32) as u32,
            offset as u32,
            req_view,
            req_base,
        );
        if mapped.is_null() {
            return st.set_ntstatus(NTSTATUS_UNSUCCESSFUL);
        }
        // SAFETY: Validated writable `base_address`.
        unsafe { ptr::write_unaligned(base_address, mapped) };
        return st.set_ntstatus(NTSTATUS_SUCCESS);
    }
    st.set_ntstatus(NTSTATUS_NOT_SUPPORTED)
});

cli7_abi_fn!(pub hle_nt_unmap_view_of_section(
    _process_handle: *mut c_void,
    base_address: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtUnmapViewOfSection",
        HleCallDisposition::Handled,
    );
    if base_address.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    if let Some(hooks) = active_hooks() {
        if (hooks.unmap_view_of_file)(base_address) != 0 {
            return st.set_ntstatus(NTSTATUS_SUCCESS);
        }
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_close(handle: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtClose", HleCallDisposition::Handled);
    if handle.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    if let Some(hooks) = active_hooks() {
        if (hooks.close_handle)(handle) != 0 {
            return st.set_ntstatus(NTSTATUS_SUCCESS);
        }
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

fn nt_timeout_to_ms(timeout: *const i64) -> Option<u32> {
    if !is_valid_guest_ptr(timeout) {
        return None;
    }
    // SAFETY: Validated readable `timeout`.
    let val = unsafe { ptr::read_unaligned(timeout) };
    if val == i64::MIN {
        // Windows NT treats `LARGE_INTEGER::QuadPart == i64::MIN` as an infinite relative wait.
        None
    } else if val <= 0 {
        let ms = (val.unsigned_abs() / 10_000).min(u64::from(u32::MAX - 1)) as u32;
        Some(ms)
    } else {
        Some(0)
    }
}

cli7_abi_fn!(pub hle_nt_delay_execution(_alertable: u8, delay_interval: *const i64) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtDelayExecution", HleCallDisposition::Handled);
    let ms = nt_timeout_to_ms(delay_interval).unwrap_or(0);
    if let Some(hooks) = active_hooks() {
        (hooks.sleep_ms)(ms);
    } else if ms > 0 {
        std::thread::sleep(Duration::from_millis(u64::from(ms)));
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_wait_for_single_object(
    handle: *mut c_void,
    _alertable: u8,
    timeout: *const i64,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtWaitForSingleObject",
        HleCallDisposition::Handled,
    );
    let ms = nt_timeout_to_ms(timeout).unwrap_or(u32::MAX);
    if let Some(hooks) = active_hooks() {
        let res = (hooks.wait_for_single_object)(handle, ms);
        let status = match res {
            0 => NTSTATUS_SUCCESS,
            0x0000_0080 => STATUS_ABANDONED_WAIT_0_NT,
            0x0000_0102 => STATUS_TIMEOUT_NT,
            _ => NTSTATUS_INVALID_HANDLE,
        };
        return st.set_ntstatus(status);
    }
    st.set_ntstatus(NTSTATUS_INVALID_HANDLE)
});

cli7_abi_fn!(pub hle_nt_alert_thread(thread_handle: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtAlertThread", HleCallDisposition::Handled);
    if thread_handle.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_alert_thread_by_thread_id(thread_id: usize) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtAlertThreadByThreadId",
        HleCallDisposition::Handled,
    );
    let tid = if thread_id == 0 {
        u64::from(current_sandbox_tid())
    } else {
        thread_id as u64
    };
    let (lock, cv) = &*st.thread_alerts;
    let mut map = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    map.insert(tid, true);
    cv.notify_all();
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_wait_for_alert_by_thread_id(
    _address: *const c_void,
    timeout: *const i64,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtWaitForAlertByThreadId",
        HleCallDisposition::Handled,
    );
    let tid = u64::from(current_sandbox_tid());
    let timeout_ms = nt_timeout_to_ms(timeout);
    let (lock, cv) = &*st.thread_alerts;
    let mut map = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.remove(&tid).unwrap_or(false) {
        return st.set_ntstatus(STATUS_ALERTED_NT);
    }
    match timeout_ms {
        Some(0) => st.set_ntstatus(STATUS_TIMEOUT_NT),
        Some(ms) => {
            let dur = Duration::from_millis(u64::from(ms));
            let (mut guard, res) = cv
                .wait_timeout_while(map, dur, |m| !m.get(&tid).copied().unwrap_or(false))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.remove(&tid).unwrap_or(false) {
                st.set_ntstatus(STATUS_ALERTED_NT)
            } else if res.timed_out() {
                st.set_ntstatus(STATUS_TIMEOUT_NT)
            } else {
                st.set_ntstatus(STATUS_ALERTED_NT)
            }
        }
        None => {
            let mut guard = cv
                .wait_while(map, |m| !m.get(&tid).copied().unwrap_or(false))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.remove(&tid);
            st.set_ntstatus(STATUS_ALERTED_NT)
        }
    }
});

cli7_abi_fn!(pub hle_nt_flush_buffers_file(
    file_handle: *mut c_void,
    io_status_block: *mut IoStatusBlock,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtFlushBuffersFile", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        let ok = (hooks.flush_file_buffers)(file_handle) != 0;
        let status = if ok {
            NTSTATUS_SUCCESS
        } else {
            NTSTATUS_INVALID_HANDLE
        };
        unsafe { write_io_status_block(io_status_block, status, 0) };
        return st.set_ntstatus(status);
    }
    unsafe { write_io_status_block(io_status_block, NTSTATUS_SUCCESS, 0) };
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_lock_file(
    file_handle: *mut c_void,
    _event: *mut c_void,
    _apc_routine: *const c_void,
    _apc_context: *const c_void,
    io_status_block: *mut IoStatusBlock,
    _byte_offset: *const i64,
    _length: *const i64,
    _key: u32,
    _fail_immediately: u8,
    _exclusive_lock: u8,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtLockFile", HleCallDisposition::Handled);
    if file_handle.is_null() {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_HANDLE, 0) };
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    unsafe { write_io_status_block(io_status_block, NTSTATUS_SUCCESS, 0) };
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_unlock_file(
    file_handle: *mut c_void,
    io_status_block: *mut IoStatusBlock,
    _byte_offset: *const i64,
    _length: *const i64,
    _key: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtUnlockFile", HleCallDisposition::Handled);
    if file_handle.is_null() {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_HANDLE, 0) };
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    unsafe { write_io_status_block(io_status_block, NTSTATUS_SUCCESS, 0) };
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_cancel_synchronous_io_file(
    thread_handle: *mut c_void,
    _io_request_to_cancel: *mut IoStatusBlock,
    io_status_block: *mut IoStatusBlock,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtCancelSynchronousIoFile",
        HleCallDisposition::Handled,
    );
    let status = if thread_handle.is_null() {
        NTSTATUS_INVALID_HANDLE
    } else {
        STATUS_CANCELLED_NT
    };
    unsafe { write_io_status_block(io_status_block, status, 0) };
    st.set_ntstatus(status)
});

cli7_abi_fn!(pub hle_nt_fs_control_file(
    file_handle: *mut c_void,
    _event: *mut c_void,
    _apc_routine: *const c_void,
    _apc_context: *const c_void,
    io_status_block: *mut IoStatusBlock,
    fs_control_code: u32,
    _input_buffer: *const c_void,
    _input_buffer_length: u32,
    _output_buffer: *mut c_void,
    _output_buffer_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtFsControlFile", HleCallDisposition::Handled);
    if file_handle.is_null() {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_HANDLE, 0) };
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    // FSCTL_GET_REPARSE_POINT (0x0009_00A8)
    let status = if fs_control_code == 0x0009_00A8 {
        STATUS_NOT_A_REPARSE_POINT_NT
    } else {
        NTSTATUS_NOT_SUPPORTED
    };
    unsafe { write_io_status_block(io_status_block, status, 0) };
    st.set_ntstatus(status)
});

cli7_abi_fn!(pub hle_nt_query_attributes_file(
    object_attributes: *const ObjectAttributes,
    file_information: *mut u8,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtQueryAttributesFile",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(object_attributes) || !is_valid_guest_mut_ptr(file_information) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated readable `object_attributes`.
    let oa = unsafe { ptr::read_unaligned(object_attributes) };
    let Some(raw) = (unsafe { read_unicode_string(oa.object_name) }) else {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    };
    let mut win32_info = [0u8; 36]; // WIN32_FILE_ATTRIBUTE_DATA
    if oa.root_directory != 0 {
        let Some(base_dir) = default_os_ext()
            .uv_ext
            .resolve_handle_host_path(oa.root_directory)
        else {
            return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
        };
        let joined = match resolve_relative_under_dir(&base_dir, &raw) {
            Ok(p) => p,
            Err(nts) => return st.set_ntstatus(nts),
        };
        if let Some(hooks) = active_hooks() {
            let joined_str = joined.to_string_lossy();
            let wide: Vec<u16> = joined_str.encode_utf16().chain(std::iter::once(0)).collect();
            if (hooks.get_file_attributes_ex_w)(wide.as_ptr(), 0, win32_info.as_mut_ptr()) == 0 {
                return st.set_ntstatus(STATUS_OBJECT_NAME_NOT_FOUND_NT);
            }
        } else {
            let meta = match std::fs::metadata(&joined) {
                Ok(m) => m,
                Err(err) => return st.set_ntstatus(io_err_to_ntstatus(&err, &joined)),
            };
            let attrs: u32 = if meta.is_dir() { 0x10 } else { 0x80 };
            win32_info[0..4].copy_from_slice(&attrs.to_le_bytes());
        }
    } else {
        let clean = strip_nt_or_dos_prefix(&raw);
        if let Some(hooks) = active_hooks() {
            let wide: Vec<u16> = clean.encode_utf16().chain(std::iter::once(0)).collect();
            if (hooks.get_file_attributes_ex_w)(wide.as_ptr(), 0, win32_info.as_mut_ptr()) == 0 {
                return st.set_ntstatus(STATUS_OBJECT_NAME_NOT_FOUND_NT);
            }
        } else if let Some(vfs) = st
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            let Ok((_, host_path)) = vfs.resolve_guest_path(clean) else {
                return st.set_ntstatus(STATUS_OBJECT_NAME_NOT_FOUND_NT);
            };
            let Ok(meta) = std::fs::metadata(host_path) else {
                return st.set_ntstatus(STATUS_OBJECT_NAME_NOT_FOUND_NT);
            };
            let attrs: u32 = if meta.is_dir() { 0x10 } else { 0x80 };
            win32_info[0..4].copy_from_slice(&attrs.to_le_bytes());
        } else {
            return st.set_ntstatus(STATUS_OBJECT_NAME_NOT_FOUND_NT);
        }
    }
    // FILE_BASIC_INFORMATION (40 bytes): CreationTime, LastAccessTime, LastWriteTime, ChangeTime, FileAttributes
    // SAFETY: `file_information` validated writable for 40 bytes.
    unsafe {
        ptr::write_bytes(file_information, 0, 40);
        // Copy CreationTime (8 bytes @ 4), LastAccessTime (8 bytes @ 12), LastWriteTime (8 bytes @ 20).
        ptr::copy_nonoverlapping(win32_info[4..12].as_ptr(), file_information, 8);
        ptr::copy_nonoverlapping(win32_info[12..20].as_ptr(), file_information.add(8), 8);
        ptr::copy_nonoverlapping(win32_info[20..28].as_ptr(), file_information.add(16), 8);
        ptr::copy_nonoverlapping(win32_info[20..28].as_ptr(), file_information.add(24), 8);
        ptr::copy_nonoverlapping(win32_info[0..4].as_ptr(), file_information.add(32), 4);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_ntdll_query_directory_file(
    h_file: *mut c_void,
    event: *mut c_void,
    apc_routine: *mut c_void,
    apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *mut u8,
    length: u32,
    file_info_class: u32,
    return_single_entry: u8,
    file_name: *const u8,
    restart_scan: u8,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    if let Some(hooks) = active_hooks() {
        return (hooks.nt_query_directory_file)(
            h_file,
            event,
            apc_routine,
            apc_context,
            io_status_block,
            file_information,
            length,
            file_info_class,
            return_single_entry,
            file_name,
            restart_scan,
        );
    }
    st.record_call(
        NTDLL_DLL,
        "NtQueryDirectoryFile",
        HleCallDisposition::Handled,
    );
    st.set_ntstatus(NTSTATUS_INVALID_HANDLE)
});

cli7_abi_fn!(pub hle_nt_query_object(
    handle: *mut c_void,
    object_information_class: u32,
    object_information: *mut u8,
    object_information_length: u32,
    return_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtQueryObject", HleCallDisposition::Handled);
    let write_ret_len = |len: u32| {
        if is_valid_guest_mut_ptr(return_length) {
            // SAFETY: Validated writable `return_length`.
            unsafe { ptr::write_unaligned(return_length, len) };
        }
    };
    if handle.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    match object_information_class {
        0 => {
            // ObjectBasicInformation (56 bytes)
            let needed = 56u32;
            write_ret_len(needed);
            if object_information_length < needed || !is_valid_guest_mut_ptr(object_information) {
                return st.set_ntstatus(STATUS_INFO_LENGTH_MISMATCH_NT);
            }
            // SAFETY: Validated writable `object_information` >= 56 bytes.
            unsafe { ptr::write_bytes(object_information, 0, needed as usize) };
            st.set_ntstatus(NTSTATUS_SUCCESS)
        }
        1 | 2 => {
            let text = if object_information_class == 1 {
                let mut path_buf = vec![0u16; 512];
                let n = unsafe {
                    super::godot_batch3::hle_get_final_path_name_by_handle_w(
                        handle,
                        path_buf.as_mut_ptr(),
                        path_buf.len() as u32,
                        0,
                    )
                };
                if n > 0 && (n as usize) < path_buf.len() {
                    let s = String::from_utf16_lossy(&path_buf[..n as usize]);
                    super::human_cpp_batch19::format_nt_object_name(&s)
                } else {
                    super::human_cpp_batch19::FALLBACK_NT_VOLUME_NAME.to_owned()
                }
            } else {
                "File".to_owned()
            };
            let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
            let byte_len = (units.len() - 1) * 2;
            let hdr_sz = if object_information_class == 1 {
                16usize
            } else {
                104usize
            };
            let needed = (hdr_sz + units.len() * 2) as u32;
            write_ret_len(needed);
            if object_information_length < needed || !is_valid_guest_mut_ptr(object_information) {
                return st.set_ntstatus(STATUS_INFO_LENGTH_MISMATCH_NT);
            }
            // SAFETY: Validated writable `object_information` >= `needed`.
            unsafe {
                ptr::write_bytes(object_information, 0, hdr_sz);
                let str_dst = object_information.add(hdr_sz).cast::<u16>();
                ptr::copy_nonoverlapping(units.as_ptr(), str_dst, units.len());
                ptr::write_unaligned(
                    object_information.cast::<UnicodeString>(),
                    UnicodeString {
                        length: byte_len as u16,
                        maximum_length: (units.len() * 2) as u16,
                        buffer: str_dst,
                    },
                );
            }
            st.set_ntstatus(NTSTATUS_SUCCESS)
        }
        _ => st.set_ntstatus(NTSTATUS_NOT_SUPPORTED),
    }
});

cli7_abi_fn!(pub hle_nt_set_information_object(
    handle: *mut c_void,
    object_information_class: u32,
    object_information: *const u8,
    object_information_length: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtSetInformationObject",
        HleCallDisposition::Handled,
    );
    if handle.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    if object_information_class == 4 && (object_information_length < 2 || !is_valid_guest_ptr(object_information)) {
        return st.set_ntstatus(STATUS_INFO_LENGTH_MISMATCH_NT);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_ldr_load_dll(
    _path_to_file: *const u16,
    _flags: *const u32,
    module_file_name: *const UnicodeString,
    module_handle: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "LdrLoadDll", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(module_handle) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `module_handle`.
    unsafe { ptr::write_unaligned(module_handle, ptr::null_mut()) };
    let Some(name) = (unsafe { read_unicode_string(module_file_name) }) else {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    };
    let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    if let Some(hooks) = active_hooks() {
        let h = (hooks.load_library_w)(wide.as_ptr());
        if h.is_null() {
            return st.set_ntstatus(STATUS_DLL_NOT_FOUND_NT);
        }
        // SAFETY: Validated writable `module_handle`.
        unsafe { ptr::write_unaligned(module_handle, h) };
        return st.set_ntstatus(NTSTATUS_SUCCESS);
    }
    st.set_ntstatus(STATUS_DLL_NOT_FOUND_NT)
});

cli7_abi_fn!(pub hle_ldr_unload_dll(module_handle: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "LdrUnloadDll", HleCallDisposition::Handled);
    if module_handle.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    if let Some(hooks) = active_hooks() {
        let _ = (hooks.free_library)(module_handle);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_ldr_get_procedure_address(
    module_handle: *mut c_void,
    function_name: *const AnsiString,
    ordinal: u32,
    function_address: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "LdrGetProcedureAddress",
        HleCallDisposition::Handled,
    );
    if module_handle.is_null() || !is_valid_guest_mut_ptr(function_address) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `function_address`.
    unsafe { ptr::write_unaligned(function_address, ptr::null_mut()) };
    let mut name_buf = Vec::new();
    let proc_arg: *const u8 = if is_valid_guest_ptr(function_name) {
        // SAFETY: Validated readable `function_name`.
        let astr = unsafe { ptr::read_unaligned(function_name) };
        if astr.length == 0 || !is_valid_guest_ptr(astr.buffer) {
            return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
        }
        let len = (astr.length as usize).min(4096);
        // SAFETY: `astr.buffer` validated for `len` bytes.
        let slice = unsafe { std::slice::from_raw_parts(astr.buffer, len) };
        name_buf.extend_from_slice(slice);
        name_buf.push(0);
        name_buf.as_ptr()
    } else if ordinal <= 0xFFFF && ordinal != 0 {
        (ordinal as usize) as *const u8
    } else {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    };
    if let Some(hooks) = active_hooks() {
        let addr = (hooks.get_proc_address)(module_handle, proc_arg);
        if addr.is_null() {
            return st.set_ntstatus(STATUS_PROCEDURE_NOT_FOUND_NT);
        }
        // SAFETY: Validated writable `function_address`.
        unsafe { ptr::write_unaligned(function_address, addr.cast_mut()) };
        return st.set_ntstatus(NTSTATUS_SUCCESS);
    }
    st.set_ntstatus(STATUS_PROCEDURE_NOT_FOUND_NT)
});

cli7_abi_fn!(pub hle_nt_create_thread_ex(
    thread_handle: *mut *mut c_void,
    _desired_access: u32,
    _object_attributes: *const ObjectAttributes,
    _process_handle: *mut c_void,
    start_routine: *const c_void,
    argument: *mut c_void,
    create_flags: u32,
    _zero_bits: usize,
    stack_size: usize,
    _maximum_stack_size: usize,
    _attribute_list: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtCreateThreadEx", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(thread_handle) || start_routine.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `thread_handle`.
    unsafe { ptr::write_unaligned(thread_handle, ptr::null_mut()) };
    let win32_flags = if (create_flags & 1) != 0 { 0x0000_0004 } else { 0 };
    if let Some(hooks) = active_hooks() {
        let h = (hooks.create_thread)(
            ptr::null_mut(),
            stack_size,
            start_routine,
            argument,
            win32_flags,
            ptr::null_mut(),
        );
        if h.is_null() {
            return st.set_ntstatus(NTSTATUS_UNSUCCESSFUL);
        }
        // SAFETY: Validated writable `thread_handle`.
        unsafe { ptr::write_unaligned(thread_handle, h) };
        return st.set_ntstatus(NTSTATUS_SUCCESS);
    }
    st.set_ntstatus(NTSTATUS_NOT_SUPPORTED)
});

cli7_abi_fn!(pub hle_nt_open_thread(
    thread_handle: *mut *mut c_void,
    _desired_access: u32,
    _object_attributes: *const ObjectAttributes,
    client_id: *const [usize; 2],
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtOpenThread", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(thread_handle) || !is_valid_guest_ptr(client_id) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated readable `client_id`.
    let cid = unsafe { ptr::read_unaligned(client_id) };
    let tid = cid[1] as u32;
    let h = unsafe { super::cli_batch6_ext::hle_open_thread(0x001F_FFFF, 0, tid) };
    if h.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    // SAFETY: Validated writable `thread_handle`.
    unsafe { ptr::write_unaligned(thread_handle, h) };
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_resume_thread(
    thread_handle: *mut c_void,
    previous_suspend_count: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtResumeThread", HleCallDisposition::Handled);
    if thread_handle.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    let prev = if let Some(hooks) = active_hooks() {
        (hooks.resume_thread)(thread_handle)
    } else {
        0
    };
    if is_valid_guest_mut_ptr(previous_suspend_count) {
        // SAFETY: Validated writable `previous_suspend_count`.
        unsafe {
            ptr::write_unaligned(
                previous_suspend_count,
                if prev == u32::MAX { 0 } else { prev },
            );
        }
    }
    if prev == u32::MAX {
        st.set_ntstatus(NTSTATUS_INVALID_HANDLE)
    } else {
        st.set_ntstatus(NTSTATUS_SUCCESS)
    }
});

cli7_abi_fn!(pub hle_nt_query_information_thread(
    thread_handle: *mut c_void,
    thread_information_class: u32,
    thread_information: *mut u8,
    thread_information_length: u32,
    return_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtQueryInformationThread",
        HleCallDisposition::Handled,
    );
    if thread_handle.is_null() {
        return st.set_ntstatus(NTSTATUS_INVALID_HANDLE);
    }
    let write_ret = |len: u32| {
        if is_valid_guest_mut_ptr(return_length) {
            // SAFETY: Validated writable `return_length`.
            unsafe { ptr::write_unaligned(return_length, len) };
        }
    };
    match thread_information_class {
        0 => {
            // THREAD_BASIC_INFORMATION (48 bytes on Win64)
            let needed = 48u32;
            write_ret(needed);
            if thread_information_length < needed || !is_valid_guest_mut_ptr(thread_information) {
                return st.set_ntstatus(STATUS_INFO_LENGTH_MISMATCH_NT);
            }
            // SAFETY: Validated writable `thread_information` >= 48 bytes.
            unsafe {
                ptr::write_bytes(thread_information, 0, 48);
                ptr::write_unaligned(
                    thread_information.add(16).cast::<usize>(),
                    current_sandbox_pid() as usize,
                );
                ptr::write_unaligned(
                    thread_information.add(24).cast::<usize>(),
                    current_sandbox_tid() as usize,
                );
                ptr::write_unaligned(thread_information.add(32).cast::<usize>(), 1usize);
            }
            st.set_ntstatus(NTSTATUS_SUCCESS)
        }
        1 => {
            // KERNEL_USER_TIMES (32 bytes)
            let needed = 32u32;
            write_ret(needed);
            if thread_information_length < needed || !is_valid_guest_mut_ptr(thread_information) {
                return st.set_ntstatus(STATUS_INFO_LENGTH_MISMATCH_NT);
            }
            // SAFETY: Validated writable `thread_information` >= 32 bytes.
            unsafe {
                ptr::write_bytes(thread_information, 0, 32);
                ptr::write_unaligned(
                    thread_information.cast::<i64>(),
                    current_filetime_100ns(),
                );
            }
            st.set_ntstatus(NTSTATUS_SUCCESS)
        }
        _ => st.set_ntstatus(NTSTATUS_NOT_SUPPORTED),
    }
});

cli7_abi_fn!(pub hle_nt_terminate_process(
    process_handle: *mut c_void,
    exit_status: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "NtTerminateProcess",
        HleCallDisposition::Handled,
    );
    if process_handle.is_null() {
        return st.set_ntstatus(NTSTATUS_SUCCESS);
    }
    if let Some(hooks) = active_hooks() {
        let _ = (hooks.terminate_process)(process_handle, exit_status as u32);
    }
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_rtl_exit_user_process(exit_status: u32) -> ! {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "RtlExitUserProcess", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        (hooks.exit_process)(exit_status);
    }
    std::process::exit(exit_status as i32)
});

cli7_abi_fn!(pub hle_rtl_report_silent_process_exit(
    _process_handle: *mut c_void,
    _exit_status: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlReportSilentProcessExit",
        HleCallDisposition::Handled,
    );
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

fn map_nt_registry_path(root: usize, raw_path: &str) -> Option<(usize, String)> {
    if root != 0 {
        return Some((root, raw_path.trim_start_matches('\\').to_owned()));
    }
    let lower = raw_path.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix(r"\registry\machine\") {
        let orig = &raw_path[r"\registry\machine\".len()..];
        let _ = rest;
        return Some((HKEY_LOCAL_MACHINE_VAL, orig.to_owned()));
    }
    if lower == r"\registry\machine" {
        return Some((HKEY_LOCAL_MACHINE_VAL, String::new()));
    }
    if let Some(rest) = lower.strip_prefix(r"\registry\user\") {
        let orig = &raw_path[r"\registry\user\".len()..];
        if let Some((_, sub)) = orig.split_once('\\') {
            return Some((HKEY_CURRENT_USER_VAL, sub.to_owned()));
        }
        let _ = rest;
        return Some((HKEY_USERS_VAL, orig.to_owned()));
    }
    None
}

cli7_abi_fn!(pub hle_rtl_open_current_user(_desired_access: u32, key_handle: *mut usize) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlOpenCurrentUser",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(key_handle) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `key_handle`.
    unsafe { ptr::write_unaligned(key_handle, HKEY_CURRENT_USER_VAL) };
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_nt_open_key_ex(
    key_handle: *mut usize,
    _desired_access: u32,
    object_attributes: *const ObjectAttributes,
    _open_options: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtOpenKeyEx", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(key_handle) || !is_valid_guest_ptr(object_attributes) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `key_handle`.
    unsafe { ptr::write_unaligned(key_handle, 0) };
    // SAFETY: Validated readable `object_attributes`.
    let oa = unsafe { ptr::read_unaligned(object_attributes) };
    let Some(raw_name) = (unsafe { read_unicode_string(oa.object_name) }) else {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    };
    let Some((hive, sub)) = map_nt_registry_path(oa.root_directory, &raw_name) else {
        return st.set_ntstatus(STATUS_OBJECT_NAME_NOT_FOUND_NT);
    };
    let ctx = default_os_ext();
    match ctx.advapi32.reg_open_key(hive, Some(&sub), true, ctx.recorder()) {
        Ok(opened) => {
            // SAFETY: Validated writable `key_handle`.
            unsafe { ptr::write_unaligned(key_handle, opened) };
            st.set_ntstatus(NTSTATUS_SUCCESS)
        }
        Err(err) => st.set_ntstatus(win32_err_to_ntstatus(err)),
    }
});

cli7_abi_fn!(pub hle_nt_query_value_key(
    key_handle: usize,
    value_name: *const UnicodeString,
    key_value_information_class: u32,
    key_value_information: *mut u8,
    length: u32,
    result_length: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtQueryValueKey", HleCallDisposition::Handled);
    let Some(vname) = (unsafe { read_unicode_string(value_name) }) else {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    };
    let ctx = default_os_ext();
    let (reg_type, data) = match ctx
        .advapi32
        .reg_query_value(key_handle, Some(&vname), true, ctx.recorder())
    {
        Ok(val) => val,
        Err(err) => return st.set_ntstatus(win32_err_to_ntstatus(err)),
    };
    let write_res_len = |val: u32| {
        if is_valid_guest_mut_ptr(result_length) {
            // SAFETY: Validated writable `result_length`.
            unsafe { ptr::write_unaligned(result_length, val) };
        }
    };
    match key_value_information_class {
        2 => {
            // KeyValuePartialInformation (12 + data.len())
            let needed = (12 + data.len()) as u32;
            write_res_len(needed);
            if length < needed || !is_valid_guest_mut_ptr(key_value_information) {
                return st.set_ntstatus(STATUS_BUFFER_TOO_SMALL_NT);
            }
            // SAFETY: Validated writable `key_value_information` >= `needed`.
            unsafe {
                ptr::write_unaligned(key_value_information.cast::<u32>(), 0);
                ptr::write_unaligned(key_value_information.add(4).cast::<u32>(), reg_type);
                ptr::write_unaligned(
                    key_value_information.add(8).cast::<u32>(),
                    data.len() as u32,
                );
                if !data.is_empty() {
                    ptr::copy_nonoverlapping(data.as_ptr(), key_value_information.add(12), data.len());
                }
            }
            st.set_ntstatus(NTSTATUS_SUCCESS)
        }
        1 => {
            // KeyValueFullInformation (20 + name_bytes + data)
            let name_u16: Vec<u16> = vname.encode_utf16().collect();
            let name_bytes = name_u16.len() * 2;
            let data_off = (20 + name_bytes).next_multiple_of(4);
            let needed = (data_off + data.len()) as u32;
            write_res_len(needed);
            if length < needed || !is_valid_guest_mut_ptr(key_value_information) {
                return st.set_ntstatus(STATUS_BUFFER_TOO_SMALL_NT);
            }
            // SAFETY: Validated writable `key_value_information` >= `needed`.
            unsafe {
                ptr::write_bytes(key_value_information, 0, needed as usize);
                ptr::write_unaligned(key_value_information.add(4).cast::<u32>(), reg_type);
                ptr::write_unaligned(key_value_information.add(8).cast::<u32>(), data_off as u32);
                ptr::write_unaligned(
                    key_value_information.add(12).cast::<u32>(),
                    data.len() as u32,
                );
                ptr::write_unaligned(
                    key_value_information.add(16).cast::<u32>(),
                    name_bytes as u32,
                );
                if !name_u16.is_empty() {
                    ptr::copy_nonoverlapping(
                        name_u16.as_ptr(),
                        key_value_information.add(20).cast::<u16>(),
                        name_u16.len(),
                    );
                }
                if !data.is_empty() {
                    ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        key_value_information.add(data_off),
                        data.len(),
                    );
                }
            }
            st.set_ntstatus(NTSTATUS_SUCCESS)
        }
        _ => st.set_ntstatus(NTSTATUS_NOT_SUPPORTED),
    }
});

cli7_abi_fn!(pub hle_nt_load_key_ex(
    _target_key: *const ObjectAttributes,
    _source_file: *const ObjectAttributes,
    _flags: u32,
    _trust_class_key: *mut c_void,
    _event: *mut c_void,
    _desired_access: u32,
    _root_handle: *mut *mut c_void,
    _io_status: *mut IoStatusBlock,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(NTDLL_DLL, "NtLoadKeyEx", HleCallDisposition::Stubbed);
    st.set_ntstatus(STATUS_PRIVILEGE_NOT_HELD_NT)
});

cli7_abi_fn!(pub hle_rtl_get_current_directory_u(n_buffer_length: u32, lp_buffer: *mut u16) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlGetCurrentDirectory_U",
        HleCallDisposition::Handled,
    );
    let wchar_cap = n_buffer_length / 2;
    if let Some(hooks) = active_hooks() {
        let chars_res = (hooks.get_current_directory_w)(wchar_cap, lp_buffer);
        // `GetCurrentDirectoryW` returns chars without NUL if fitted, or chars WITH NUL if too small.
        return chars_res.saturating_mul(2);
    }
    let cwd = st
        .standalone_cwd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let units: Vec<u16> = cwd.encode_utf16().collect();
    let bytes_without_nul = (units.len() * 2) as u32;
    let bytes_with_nul = ((units.len() + 1) * 2) as u32;
    if wchar_cap < (units.len() + 1) as u32 || !is_valid_guest_mut_ptr(lp_buffer) {
        return bytes_with_nul;
    }
    // SAFETY: `lp_buffer` validated writable for at least `units.len() + 1` u16 units.
    unsafe {
        let _ = write_wide_cstr(lp_buffer, wchar_cap as usize, &cwd);
    }
    bytes_without_nul
});

cli7_abi_fn!(pub hle_rtl_set_current_directory_u(path_name: *const UnicodeString) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlSetCurrentDirectory_U",
        HleCallDisposition::Handled,
    );
    let Some(path) = (unsafe { read_unicode_string(path_name) }) else {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    };
    if let Some(hooks) = active_hooks() {
        let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
        if (hooks.set_current_directory_w)(wide.as_ptr()) != 0 {
            return st.set_ntstatus(NTSTATUS_SUCCESS);
        }
        return st.set_ntstatus(STATUS_OBJECT_NAME_NOT_FOUND_NT);
    }
    *st
        .standalone_cwd
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = path;
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_rtl_get_full_path_name_u(
    file_name: *const u16,
    n_buffer_length: u32,
    lp_buffer: *mut u16,
    lp_file_part: *mut *mut u16,
) -> u32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlGetFullPathName_U",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(file_name) {
        return 0;
    }
    let wchar_cap = n_buffer_length / 2;
    if let Some(hooks) = active_hooks() {
        let chars_res = (hooks.get_full_path_name_w)(file_name, wchar_cap, lp_buffer, lp_file_part);
        return chars_res.saturating_mul(2);
    }
    let Some(name) = (unsafe { read_wstr_bounded(file_name, 32768) }) else {
        return 0;
    };
    let full = if name.contains(':') || name.starts_with(['\\', '/']) {
        name.replace('/', "\\")
    } else {
        let cwd = st
            .standalone_cwd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        format!(
            "{}\\{}",
            cwd.trim_end_matches(['\\', '/']),
            name.replace('/', "\\")
        )
    };
    let units: Vec<u16> = full.encode_utf16().collect();
    let bytes_without_nul = (units.len() * 2) as u32;
    let bytes_with_nul = ((units.len() + 1) * 2) as u32;
    if wchar_cap < (units.len() + 1) as u32 || !is_valid_guest_mut_ptr(lp_buffer) {
        return bytes_with_nul;
    }
    // SAFETY: `lp_buffer` validated writable for at least `units.len() + 1` u16 units.
    unsafe {
        let _ = write_wide_cstr(lp_buffer, wchar_cap as usize, &full);
    }
    if is_valid_guest_mut_ptr(lp_file_part) {
        let file_off = full.rfind('\\').map_or(0, |p| p + 1);
        let u16_off = full[..file_off].encode_utf16().count();
        // SAFETY: `lp_file_part` validated writable and `u16_off <= units.len()`.
        unsafe { ptr::write_unaligned(lp_file_part, lp_buffer.add(u16_off)) };
    }
    bytes_without_nul
});

cli7_abi_fn!(pub hle_rtl_get_last_nt_status() -> i32 {
    default_os_ext()
        .cli_batch7_ext
        .last_ntstatus
        .load(Ordering::Acquire)
});

cli7_abi_fn!(pub hle_rtl_get_system_time_precise() -> i64 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlGetSystemTimePrecise",
        HleCallDisposition::Handled,
    );
    current_filetime_100ns()
});

cli7_abi_fn!(pub hle_rtl_query_performance_counter(out: *mut i64) -> u8 {
    if let Some(hooks) = active_hooks() {
        return u8::from((hooks.query_performance_counter)(out) != 0);
    }
    if !is_valid_guest_mut_ptr(out) {
        return 0;
    }
    let ns = StdSystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as i64;
    // SAFETY: Validated writable `out`.
    unsafe { ptr::write_unaligned(out, ns) };
    1
});

cli7_abi_fn!(pub hle_rtl_query_performance_frequency(out: *mut i64) -> u8 {
    if let Some(hooks) = active_hooks() {
        return u8::from((hooks.query_performance_frequency)(out) != 0);
    }
    if !is_valid_guest_mut_ptr(out) {
        return 0;
    }
    // SAFETY: Validated writable `out`.
    unsafe { ptr::write_unaligned(out, 1_000_000_000) };
    1
});

cli7_abi_fn!(pub hle_rtl_equal_unicode_string(
    string1: *const UnicodeString,
    string2: *const UnicodeString,
    case_in_sensitive: u8,
) -> u8 {
    let Some(s1) = (unsafe { read_unicode_string(string1) }) else {
        return 0;
    };
    let Some(s2) = (unsafe { read_unicode_string(string2) }) else {
        return 0;
    };
    if case_in_sensitive != 0 {
        u8::from(s1.to_lowercase() == s2.to_lowercase())
    } else {
        u8::from(s1 == s2)
    }
});

cli7_abi_fn!(pub hle_rtl_upcase_unicode_char(source_character: u16) -> u16 {
    char::from_u32(u32::from(source_character))
        .and_then(|c| c.to_uppercase().next())
        .and_then(|c| u16::try_from(c as u32).ok())
        .unwrap_or(source_character)
});

cli7_abi_fn!(pub hle_rtl_get_active_activation_context(
    activation_context: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlGetActiveActivationContext",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(activation_context) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `activation_context`.
    unsafe { ptr::write_unaligned(activation_context, ptr::null_mut()) };
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_rtl_activate_activation_context_ex(
    _flags: u32,
    _teb: *mut c_void,
    _activation_context: *mut c_void,
    cookie: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlActivateActivationContextEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(cookie) {
        return st.set_ntstatus(NTSTATUS_INVALID_PARAMETER);
    }
    // SAFETY: Validated writable `cookie`.
    unsafe { ptr::write_unaligned(cookie, 1) };
    st.set_ntstatus(NTSTATUS_SUCCESS)
});

cli7_abi_fn!(pub hle_rtl_release_activation_context(_activation_context: *mut c_void) -> () {
    let st = &default_os_ext().cli_batch7_ext;
    st.record_call(
        NTDLL_DLL,
        "RtlReleaseActivationContext",
        HleCallDisposition::Handled,
    );
});

// ---- Export Classification & Lookup ----

/// Classifies Win64 OS imports implemented by `cli_batch7_ext`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "K32EnumProcesses"
            | "K32EnumProcessModulesEx"
            | "K32GetModuleBaseNameW"
            | "GetProcessGroupAffinity"
            | "SetThreadGroupAffinity"
            | "IsDBCSLeadByte"
            | "LocalFileTimeToFileTime"
            | "TzSpecificLocalTimeToSystemTime"
            | "FoldStringW"
            | "CreateRemoteThread"
            | "ExpandEnvironmentStringsA"
            | "FillConsoleOutputCharacterW"
            | "GetTempFileNameW"
            | "OpenFileMappingW"
            | "ReadConsoleA",
        )
        | (PSAPI_DLL, "EnumProcesses" | "EnumProcessModulesEx")
        | (
            IPHLPAPI_DLL,
            "GetTcp6Table2"
            | "CancelMibChangeNotify2"
            | "ConvertInterfaceIndexToLuid"
            | "ConvertInterfaceLuidToNameW"
            | "GetBestRoute2"
            | "NotifyIpInterfaceChange"
            | "NotifyUnicastIpAddressChange"
            | "NotifyRouteChange2"
            | "if_indextoname",
        )
        | (
            USER32_DLL,
            "CharToOemA"
            | "CharUpperW"
            | "OemToCharBuffA"
            | "OemToCharA"
            | "CharToOemBuffW"
            | "CharLowerW"
            | "CharUpperA"
            | "GetProcessWindowStation"
            | "GetUserObjectInformationW",
        )
        | (
            ADVAPI32_DLL,
            "SetFileSecurityW"
            | "RegEnumKeyExA"
            | "RegNotifyChangeKeyValue"
            | "CryptDestroyKey"
            | "CryptEnumProvidersW"
            | "CryptGetProvParam"
            | "DeregisterEventSource"
            | "RegisterEventSourceW"
            | "ReportEventW"
            | "SetEntriesInAclA"
            | "SetSecurityInfo",
        )
        | (
            WS2_32_DLL | WSOCK32_DLL,
            "GetAddrInfoW"
            | "FreeAddrInfoW"
            | "WSAGetOverlappedResult"
            | "WSASendTo"
            | "WSASocketA"
            | "getservbyname"
            | "getservbyport",
        )
        | (DBGHELP_DLL, "UnDecorateSymbolName")
        | (MSVCP140_DLL, "?_Xlength_error@std@@YAXPEBD@Z" | "?_Xout_of_range@std@@YAXPEBD@Z")
        | (
            VCRUNTIME140_DLL | VCRUNTIME140_1_DLL,
            "__std_exception_copy" | "__std_exception_destroy",
        )
        | (
            UCRTBASE_DLL | MSVCRT_DLL,
            "_getch" | "wcspbrk" | "_callnewh" | "_rotl64" | "_strtod_l" | "strtof" | "wcrtomb_s"
            | "_heapwalk" | "__pctype_func" | "_create_locale" | "_free_locale" | "__sys_nerr"
            | "strerror_s" | "_iswalpha_l" | "_iswcntrl_l" | "_iswdigit_l" | "_iswlower_l"
            | "_iswprint_l" | "_iswpunct_l" | "_iswspace_l" | "_iswupper_l" | "_iswxdigit_l"
            | "_strcoll_l" | "_strxfrm_l" | "_tolower_l" | "_toupper_l" | "_towlower_l"
            | "_towupper_l" | "_wcscoll_l" | "_wcsxfrm_l" | "isblank" | "mbrlen" | "_gmtime64_s"
            | "_strftime_l" | "lround" | "rint" | "_mbtowc_l",
        )
        | (
            NTDLL_DLL,
            "RtlCaptureStackBackTrace"
            | "VerSetConditionMask"
            | "LdrGetProcedureAddress"
            | "LdrLoadDll"
            | "LdrUnloadDll"
            | "NtAlertThread"
            | "NtAlertThreadByThreadId"
            | "NtAllocateVirtualMemory"
            | "NtCancelSynchronousIoFile"
            | "NtClose"
            | "NtCreateSection"
            | "NtCreateThreadEx"
            | "NtDelayExecution"
            | "NtFlushBuffersFile"
            | "NtFreeVirtualMemory"
            | "NtFsControlFile"
            | "NtLockFile"
            | "NtMapViewOfSection"
            | "NtOpenKeyEx"
            | "NtOpenThread"
            | "NtQueryAttributesFile"
            | "NtQueryDirectoryFile"
            | "NtQueryInformationThread"
            | "NtQueryObject"
            | "NtQueryValueKey"
            | "NtResumeThread"
            | "NtSetInformationObject"
            | "NtSetInformationVirtualMemory"
            | "NtTerminateProcess"
            | "NtUnlockFile"
            | "NtUnmapViewOfSection"
            | "NtWaitForAlertByThreadId"
            | "NtWaitForSingleObject"
            | "RtlActivateActivationContextEx"
            | "RtlEqualUnicodeString"
            | "RtlExitUserProcess"
            | "RtlGetActiveActivationContext"
            | "RtlGetCurrentDirectory_U"
            | "RtlGetFullPathName_U"
            | "RtlGetLastNtStatus"
            | "RtlGetSystemTimePrecise"
            | "RtlOpenCurrentUser"
            | "RtlQueryPerformanceCounter"
            | "RtlQueryPerformanceFrequency"
            | "RtlReleaseActivationContext"
            | "RtlReportSilentProcessExit"
            | "RtlSetCurrentDirectory_U"
            | "RtlUpcaseUnicodeChar",
        ) => Some(ImportResolution::HleImplemented),
        (
            ADVAPI32_DLL,
            "CryptDecrypt" | "CryptExportKey" | "CryptGetUserKey" | "CryptSetHashParam"
            | "CryptSignHashW",
        )
        | (NTDLL_DLL, "NtLoadKeyEx") => Some(ImportResolution::HleStubbed),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "K32EnumProcesses") => {
            hle_k32_enum_processes as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32EnumProcessModulesEx") => {
            hle_k32_enum_process_modules_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetModuleBaseNameW") => {
            hle_k32_get_module_base_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetProcessGroupAffinity") => {
            hle_get_process_group_affinity as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetThreadGroupAffinity") => {
            hle_set_thread_group_affinity as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "IsDBCSLeadByte") => {
            hle_is_dbcs_lead_byte as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LocalFileTimeToFileTime") => {
            hle_local_file_time_to_file_time as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "TzSpecificLocalTimeToSystemTime") => {
            hle_tz_specific_local_time_to_system_time as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FoldStringW") => hle_fold_string_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateRemoteThread") => {
            hle_create_remote_thread as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ExpandEnvironmentStringsA") => {
            hle_expand_environment_strings_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FillConsoleOutputCharacterW") => {
            hle_fill_console_output_character_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTempFileNameW") => {
            hle_get_temp_file_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "OpenFileMappingW") => {
            hle_open_file_mapping_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadConsoleA") => hle_read_console_a as *const () as usize,

        (PSAPI_DLL, "EnumProcesses") => hle_enum_processes as *const () as usize,
        (PSAPI_DLL, "EnumProcessModulesEx") => hle_enum_process_modules_ex as *const () as usize,

        (IPHLPAPI_DLL, "GetTcp6Table2") => hle_get_tcp6_table2 as *const () as usize,
        (IPHLPAPI_DLL, "CancelMibChangeNotify2") => {
            hle_cancel_mib_change_notify2 as *const () as usize
        }
        (IPHLPAPI_DLL, "ConvertInterfaceIndexToLuid") => {
            hle_convert_interface_index_to_luid as *const () as usize
        }
        (IPHLPAPI_DLL, "ConvertInterfaceLuidToNameW") => {
            hle_convert_interface_luid_to_name_w as *const () as usize
        }
        (IPHLPAPI_DLL, "GetBestRoute2") => hle_get_best_route2 as *const () as usize,
        (IPHLPAPI_DLL, "NotifyIpInterfaceChange") => {
            hle_notify_ip_interface_change as *const () as usize
        }
        (IPHLPAPI_DLL, "NotifyUnicastIpAddressChange") => {
            hle_notify_unicast_ip_address_change as *const () as usize
        }
        (IPHLPAPI_DLL, "NotifyRouteChange2") => hle_notify_route_change2 as *const () as usize,
        (IPHLPAPI_DLL, "if_indextoname") => hle_if_indextoname as *const () as usize,

        (USER32_DLL, "CharToOemA") => hle_char_to_oem_a as *const () as usize,
        (USER32_DLL, "CharUpperW") => hle_char_upper_w as *const () as usize,
        (USER32_DLL, "OemToCharBuffA") => hle_oem_to_char_buff_a as *const () as usize,
        (USER32_DLL, "OemToCharA") => hle_oem_to_char_a as *const () as usize,
        (USER32_DLL, "CharToOemBuffW") => hle_char_to_oem_buff_w as *const () as usize,
        (USER32_DLL, "CharLowerW") => hle_char_lower_w as *const () as usize,
        (USER32_DLL, "CharUpperA") => hle_char_upper_a as *const () as usize,
        (USER32_DLL, "GetProcessWindowStation") => {
            hle_get_process_window_station as *const () as usize
        }
        (USER32_DLL, "GetUserObjectInformationW") => {
            hle_get_user_object_information_w as *const () as usize
        }

        (ADVAPI32_DLL, "SetFileSecurityW") => hle_set_file_security_w as *const () as usize,
        (ADVAPI32_DLL, "RegEnumKeyExA") => hle_reg_enum_key_ex_a as *const () as usize,
        (ADVAPI32_DLL, "RegNotifyChangeKeyValue") => {
            hle_reg_notify_change_key_value as *const () as usize
        }
        (ADVAPI32_DLL, "CryptDecrypt") => hle_crypt_decrypt as *const () as usize,
        (ADVAPI32_DLL, "CryptDestroyKey") => hle_crypt_destroy_key as *const () as usize,
        (ADVAPI32_DLL, "CryptEnumProvidersW") => hle_crypt_enum_providers_w as *const () as usize,
        (ADVAPI32_DLL, "CryptExportKey") => hle_crypt_export_key as *const () as usize,
        (ADVAPI32_DLL, "CryptGetProvParam") => hle_crypt_get_prov_param as *const () as usize,
        (ADVAPI32_DLL, "CryptGetUserKey") => hle_crypt_get_user_key as *const () as usize,
        (ADVAPI32_DLL, "CryptSetHashParam") => hle_crypt_set_hash_param as *const () as usize,
        (ADVAPI32_DLL, "CryptSignHashW") => hle_crypt_sign_hash_w as *const () as usize,
        (ADVAPI32_DLL, "DeregisterEventSource") => {
            hle_deregister_event_source as *const () as usize
        }
        (ADVAPI32_DLL, "RegisterEventSourceW") => hle_register_event_source_w as *const () as usize,
        (ADVAPI32_DLL, "ReportEventW") => hle_report_event_w as *const () as usize,
        (ADVAPI32_DLL, "SetEntriesInAclA") => hle_set_entries_in_acl_a as *const () as usize,
        (ADVAPI32_DLL, "SetSecurityInfo") => hle_set_security_info as *const () as usize,

        (WS2_32_DLL | WSOCK32_DLL, "GetAddrInfoW") => hle_get_addr_info_w as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "FreeAddrInfoW") => hle_free_addr_info_w as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSAGetOverlappedResult") => {
            hle_wsa_get_overlapped_result as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "WSASendTo") => hle_wsa_send_to as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSASocketA") => hle_wsa_socket_a as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "getservbyname" | "#55") => {
            hle_getservbyname as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "getservbyport" | "#56") => {
            hle_getservbyport as *const () as usize
        }

        (DBGHELP_DLL, "UnDecorateSymbolName") => hle_undecorate_symbol_name as *const () as usize,

        (MSVCP140_DLL, "?_Xlength_error@std@@YAXPEBD@Z") => {
            hle_std_xlength_error as *const () as usize
        }
        (MSVCP140_DLL, "?_Xout_of_range@std@@YAXPEBD@Z") => {
            hle_std_xout_of_range as *const () as usize
        }

        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__std_exception_copy") => {
            hle_std_exception_copy as *const () as usize
        }
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__std_exception_destroy") => {
            hle_std_exception_destroy as *const () as usize
        }

        (UCRTBASE_DLL | MSVCRT_DLL, "_getch") => hle_crt_getch as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "wcspbrk") => hle_crt_wcspbrk as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_callnewh") => hle_crt_callnewh as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_rotl64") => hle_crt_rotl64 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_strtod_l") => hle_crt_strtod_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "strtof") => hle_crt_strtof as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "wcrtomb_s") => hle_crt_wcrtomb_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_heapwalk") => hle_crt_heapwalk as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__pctype_func") => hle_crt_pctype_func as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_create_locale") => {
            hle_crt_create_locale as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_free_locale") => hle_crt_free_locale as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__sys_nerr") => hle_crt_sys_nerr as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "strerror_s") => hle_crt_strerror_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswalpha_l") => hle_crt_iswalpha_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswcntrl_l") => hle_crt_iswcntrl_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswdigit_l") => hle_crt_iswdigit_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswlower_l") => hle_crt_iswlower_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswprint_l") => hle_crt_iswprint_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswpunct_l") => hle_crt_iswpunct_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswspace_l") => hle_crt_iswspace_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswupper_l") => hle_crt_iswupper_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_iswxdigit_l") => hle_crt_iswxdigit_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_strcoll_l") => hle_crt_strcoll_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_strxfrm_l") => hle_crt_strxfrm_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_tolower_l") => hle_crt_tolower_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_toupper_l") => hle_crt_toupper_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_towlower_l") => hle_crt_towlower_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_towupper_l") => hle_crt_towupper_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wcscoll_l") => hle_crt_wcscoll_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wcsxfrm_l") => hle_crt_wcsxfrm_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "isblank") => hle_crt_isblank as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "mbrlen") => hle_crt_mbrlen as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_gmtime64_s") => hle_crt_gmtime64_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_strftime_l") => hle_crt_strftime_l as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "lround") => hle_crt_lround as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "rint") => hle_crt_rint as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_mbtowc_l") => hle_crt_mbtowc_l as *const () as usize,

        (NTDLL_DLL, "RtlCaptureStackBackTrace") => {
            hle_ntdll_rtl_capture_stack_back_trace as *const () as usize
        }
        (NTDLL_DLL, "VerSetConditionMask") => {
            hle_ntdll_ver_set_condition_mask as *const () as usize
        }
        (NTDLL_DLL, "LdrGetProcedureAddress") => {
            hle_ldr_get_procedure_address as *const () as usize
        }
        (NTDLL_DLL, "LdrLoadDll") => hle_ldr_load_dll as *const () as usize,
        (NTDLL_DLL, "LdrUnloadDll") => hle_ldr_unload_dll as *const () as usize,
        (NTDLL_DLL, "NtAlertThread") => hle_nt_alert_thread as *const () as usize,
        (NTDLL_DLL, "NtAlertThreadByThreadId") => {
            hle_nt_alert_thread_by_thread_id as *const () as usize
        }
        (NTDLL_DLL, "NtAllocateVirtualMemory") => {
            hle_nt_allocate_virtual_memory as *const () as usize
        }
        (NTDLL_DLL, "NtCancelSynchronousIoFile") => {
            hle_nt_cancel_synchronous_io_file as *const () as usize
        }
        (NTDLL_DLL, "NtClose") => hle_nt_close as *const () as usize,
        (NTDLL_DLL, "NtCreateSection") => hle_nt_create_section as *const () as usize,
        (NTDLL_DLL, "NtCreateThreadEx") => hle_nt_create_thread_ex as *const () as usize,
        (NTDLL_DLL, "NtDelayExecution") => hle_nt_delay_execution as *const () as usize,
        (NTDLL_DLL, "NtFlushBuffersFile") => hle_nt_flush_buffers_file as *const () as usize,
        (NTDLL_DLL, "NtFreeVirtualMemory") => hle_nt_free_virtual_memory as *const () as usize,
        (NTDLL_DLL, "NtFsControlFile") => hle_nt_fs_control_file as *const () as usize,
        (NTDLL_DLL, "NtLoadKeyEx") => hle_nt_load_key_ex as *const () as usize,
        (NTDLL_DLL, "NtLockFile") => hle_nt_lock_file as *const () as usize,
        (NTDLL_DLL, "NtMapViewOfSection") => hle_nt_map_view_of_section as *const () as usize,
        (NTDLL_DLL, "NtOpenKeyEx") => hle_nt_open_key_ex as *const () as usize,
        (NTDLL_DLL, "NtOpenThread") => hle_nt_open_thread as *const () as usize,
        (NTDLL_DLL, "NtQueryAttributesFile") => hle_nt_query_attributes_file as *const () as usize,
        (NTDLL_DLL, "NtQueryDirectoryFile") => hle_ntdll_query_directory_file as *const () as usize,
        (NTDLL_DLL, "NtQueryInformationThread") => {
            hle_nt_query_information_thread as *const () as usize
        }
        (NTDLL_DLL, "NtQueryObject") => hle_nt_query_object as *const () as usize,
        (NTDLL_DLL, "NtQueryValueKey") => hle_nt_query_value_key as *const () as usize,
        (NTDLL_DLL, "NtResumeThread") => hle_nt_resume_thread as *const () as usize,
        (NTDLL_DLL, "NtSetInformationObject") => {
            hle_nt_set_information_object as *const () as usize
        }
        (NTDLL_DLL, "NtSetInformationVirtualMemory") => {
            hle_nt_set_information_virtual_memory as *const () as usize
        }
        (NTDLL_DLL, "NtTerminateProcess") => hle_nt_terminate_process as *const () as usize,
        (NTDLL_DLL, "NtUnlockFile") => hle_nt_unlock_file as *const () as usize,
        (NTDLL_DLL, "NtUnmapViewOfSection") => hle_nt_unmap_view_of_section as *const () as usize,
        (NTDLL_DLL, "NtWaitForAlertByThreadId") => {
            hle_nt_wait_for_alert_by_thread_id as *const () as usize
        }
        (NTDLL_DLL, "NtWaitForSingleObject") => hle_nt_wait_for_single_object as *const () as usize,
        (NTDLL_DLL, "RtlActivateActivationContextEx") => {
            hle_rtl_activate_activation_context_ex as *const () as usize
        }
        (NTDLL_DLL, "RtlEqualUnicodeString") => hle_rtl_equal_unicode_string as *const () as usize,
        (NTDLL_DLL, "RtlExitUserProcess") => hle_rtl_exit_user_process as *const () as usize,
        (NTDLL_DLL, "RtlGetActiveActivationContext") => {
            hle_rtl_get_active_activation_context as *const () as usize
        }
        (NTDLL_DLL, "RtlGetCurrentDirectory_U") => {
            hle_rtl_get_current_directory_u as *const () as usize
        }
        (NTDLL_DLL, "RtlGetFullPathName_U") => hle_rtl_get_full_path_name_u as *const () as usize,
        (NTDLL_DLL, "RtlGetLastNtStatus") => hle_rtl_get_last_nt_status as *const () as usize,
        (NTDLL_DLL, "RtlGetSystemTimePrecise") => {
            hle_rtl_get_system_time_precise as *const () as usize
        }
        (NTDLL_DLL, "RtlOpenCurrentUser") => hle_rtl_open_current_user as *const () as usize,
        (NTDLL_DLL, "RtlQueryPerformanceCounter") => {
            hle_rtl_query_performance_counter as *const () as usize
        }
        (NTDLL_DLL, "RtlQueryPerformanceFrequency") => {
            hle_rtl_query_performance_frequency as *const () as usize
        }
        (NTDLL_DLL, "RtlReleaseActivationContext") => {
            hle_rtl_release_activation_context as *const () as usize
        }
        (NTDLL_DLL, "RtlReportSilentProcessExit") => {
            hle_rtl_report_silent_process_exit as *const () as usize
        }
        (NTDLL_DLL, "RtlSetCurrentDirectory_U") => {
            hle_rtl_set_current_directory_u as *const () as usize
        }
        (NTDLL_DLL, "RtlUpcaseUnicodeChar") => hle_rtl_upcase_unicode_char as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch7_all_147_exports_classify_and_resolve() {
        let pairs: &[(&str, &str, ImportResolution)] = &[
            (
                "kernel32.dll",
                "K32EnumProcesses",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "K32EnumProcessModulesEx",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "K32GetModuleBaseNameW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetProcessGroupAffinity",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "SetThreadGroupAffinity",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "IsDBCSLeadByte",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "LocalFileTimeToFileTime",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "TzSpecificLocalTimeToSystemTime",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "FoldStringW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "CreateRemoteThread",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "ExpandEnvironmentStringsA",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "FillConsoleOutputCharacterW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetTempFileNameW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "OpenFileMappingW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "ReadConsoleA",
                ImportResolution::HleImplemented,
            ),
            (
                "psapi.dll",
                "EnumProcesses",
                ImportResolution::HleImplemented,
            ),
            (
                "psapi.dll",
                "EnumProcessModulesEx",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "GetTcp6Table2",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "CancelMibChangeNotify2",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "ConvertInterfaceIndexToLuid",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "ConvertInterfaceLuidToNameW",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "GetBestRoute2",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "NotifyIpInterfaceChange",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "if_indextoname",
                ImportResolution::HleImplemented,
            ),
            ("user32.dll", "CharToOemA", ImportResolution::HleImplemented),
            ("user32.dll", "CharUpperW", ImportResolution::HleImplemented),
            (
                "user32.dll",
                "OemToCharBuffA",
                ImportResolution::HleImplemented,
            ),
            ("user32.dll", "OemToCharA", ImportResolution::HleImplemented),
            (
                "user32.dll",
                "CharToOemBuffW",
                ImportResolution::HleImplemented,
            ),
            ("user32.dll", "CharLowerW", ImportResolution::HleImplemented),
            ("user32.dll", "CharUpperA", ImportResolution::HleImplemented),
            (
                "user32.dll",
                "GetProcessWindowStation",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "GetUserObjectInformationW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "SetFileSecurityW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegEnumKeyExA",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegNotifyChangeKeyValue",
                ImportResolution::HleImplemented,
            ),
            ("advapi32.dll", "CryptDecrypt", ImportResolution::HleStubbed),
            (
                "advapi32.dll",
                "CryptDestroyKey",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "CryptEnumProvidersW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "CryptExportKey",
                ImportResolution::HleStubbed,
            ),
            (
                "advapi32.dll",
                "CryptGetProvParam",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "CryptGetUserKey",
                ImportResolution::HleStubbed,
            ),
            (
                "advapi32.dll",
                "CryptSetHashParam",
                ImportResolution::HleStubbed,
            ),
            (
                "advapi32.dll",
                "CryptSignHashW",
                ImportResolution::HleStubbed,
            ),
            (
                "advapi32.dll",
                "DeregisterEventSource",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegisterEventSourceW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "ReportEventW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "SetEntriesInAclA",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "SetSecurityInfo",
                ImportResolution::HleImplemented,
            ),
            (
                "ws2_32.dll",
                "GetAddrInfoW",
                ImportResolution::HleImplemented,
            ),
            (
                "ws2_32.dll",
                "FreeAddrInfoW",
                ImportResolution::HleImplemented,
            ),
            (
                "ws2_32.dll",
                "WSAGetOverlappedResult",
                ImportResolution::HleImplemented,
            ),
            ("ws2_32.dll", "WSASendTo", ImportResolution::HleImplemented),
            ("ws2_32.dll", "WSASocketA", ImportResolution::HleImplemented),
            (
                "ws2_32.dll",
                "getservbyname",
                ImportResolution::HleImplemented,
            ),
            (
                "ws2_32.dll",
                "getservbyport",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "UnDecorateSymbolName",
                ImportResolution::HleImplemented,
            ),
            (
                "msvcp140.dll",
                "?_Xlength_error@std@@YAXPEBD@Z",
                ImportResolution::HleImplemented,
            ),
            (
                "msvcp140.dll",
                "?_Xout_of_range@std@@YAXPEBD@Z",
                ImportResolution::HleImplemented,
            ),
            (
                "vcruntime140.dll",
                "__std_exception_copy",
                ImportResolution::HleImplemented,
            ),
            (
                "vcruntime140.dll",
                "__std_exception_destroy",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-conio-l1-1-0.dll",
                "_getch",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "wcspbrk",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-heap-l1-1-0.dll",
                "_callnewh",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-utility-l1-1-0.dll",
                "_rotl64",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-convert-l1-1-0.dll",
                "_strtod_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-convert-l1-1-0.dll",
                "strtof",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-convert-l1-1-0.dll",
                "wcrtomb_s",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-heap-l1-1-0.dll",
                "_heapwalk",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-locale-l1-1-0.dll",
                "__pctype_func",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-locale-l1-1-0.dll",
                "_create_locale",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-locale-l1-1-0.dll",
                "_free_locale",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "__sys_nerr",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "strerror_s",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswalpha_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswcntrl_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswdigit_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswlower_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswprint_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswpunct_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswspace_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswupper_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_iswxdigit_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_strcoll_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_strxfrm_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_tolower_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_toupper_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_towlower_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_towupper_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_wcscoll_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "_wcsxfrm_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "isblank",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-string-l1-1-0.dll",
                "mbrlen",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-time-l1-1-0.dll",
                "_gmtime64_s",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-time-l1-1-0.dll",
                "_strftime_l",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "lround",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "rint",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-multibyte-l1-1-0.dll",
                "_mbtowc_l",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlCaptureStackBackTrace",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "VerSetConditionMask",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "LdrGetProcedureAddress",
                ImportResolution::HleImplemented,
            ),
            ("ntdll.dll", "LdrLoadDll", ImportResolution::HleImplemented),
            (
                "ntdll.dll",
                "LdrUnloadDll",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtAlertThread",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtAlertThreadByThreadId",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtAllocateVirtualMemory",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtCancelSynchronousIoFile",
                ImportResolution::HleImplemented,
            ),
            ("ntdll.dll", "NtClose", ImportResolution::HleImplemented),
            (
                "ntdll.dll",
                "NtCreateSection",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtCreateThreadEx",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtDelayExecution",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtFlushBuffersFile",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtFreeVirtualMemory",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtFsControlFile",
                ImportResolution::HleImplemented,
            ),
            ("ntdll.dll", "NtLoadKeyEx", ImportResolution::HleStubbed),
            ("ntdll.dll", "NtLockFile", ImportResolution::HleImplemented),
            (
                "ntdll.dll",
                "NtMapViewOfSection",
                ImportResolution::HleImplemented,
            ),
            ("ntdll.dll", "NtOpenKeyEx", ImportResolution::HleImplemented),
            (
                "ntdll.dll",
                "NtOpenThread",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtQueryAttributesFile",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtQueryDirectoryFile",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtQueryInformationThread",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtQueryObject",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtQueryValueKey",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtResumeThread",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtSetInformationObject",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtSetInformationVirtualMemory",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtTerminateProcess",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtUnlockFile",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtUnmapViewOfSection",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtWaitForAlertByThreadId",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "NtWaitForSingleObject",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlActivateActivationContextEx",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlEqualUnicodeString",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlExitUserProcess",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlGetActiveActivationContext",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlGetCurrentDirectory_U",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlGetFullPathName_U",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlGetLastNtStatus",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlGetSystemTimePrecise",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlOpenCurrentUser",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlQueryPerformanceCounter",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlQueryPerformanceFrequency",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlReleaseActivationContext",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlReportSilentProcessExit",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlSetCurrentDirectory_U",
                ImportResolution::HleImplemented,
            ),
            (
                "ntdll.dll",
                "RtlUpcaseUnicodeChar",
                ImportResolution::HleImplemented,
            ),
        ];
        assert_eq!(pairs.len(), 147);
        for &(dll, sym, expected) in pairs {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                expected,
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
        assert!(lookup_win64_os_export("ws2_32.dll", "#55").is_some());
        assert!(lookup_win64_os_export("ws2_32.dll", "#56").is_some());
    }

    #[test]
    fn cli_batch7_functional_win32_crt_and_ntdll_contracts() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        unsafe {
            // 1. K32EnumProcesses + GetProcessGroupAffinity + FoldStringW + TzSpecificLocalTimeToSystemTime
            let mut pids = [0u32; 4];
            let mut needed = 0u32;
            assert_eq!(
                hle_k32_enum_processes(pids.as_mut_ptr(), 16, &raw mut needed),
                1
            );
            assert_eq!(needed, 8);
            assert!(pids[0] >= 2);

            let mut groups = [0u16; 2];
            let mut gcount = 2u16;
            assert_eq!(
                hle_get_process_group_affinity(
                    INVALID_HANDLE_VAL as *mut c_void,
                    &raw mut gcount,
                    groups.as_mut_ptr(),
                ),
                1
            );
            assert_eq!(gcount, 1);
            assert_eq!(groups[0], 0);

            let digits_fw = [0xFF14u16, 0xFF12u16, 0u16];
            let mut folded = [0u16; 4];
            assert_eq!(
                hle_fold_string_w(0x0010, digits_fw.as_ptr(), 3, folded.as_mut_ptr(), 4),
                3
            );
            assert_eq!(&folded[..3], &[b'4' as u16, b'2' as u16, 0]);

            let local_st = SystemTime {
                year: 2026,
                month: 12,
                day_of_week: 5,
                day: 18,
                hour: 10,
                minute: 30,
                second: 0,
                milliseconds: 0,
            };
            let mut utc_st = SystemTime::default();
            assert_eq!(
                hle_tz_specific_local_time_to_system_time(
                    ptr::null(),
                    &raw const local_st,
                    &raw mut utc_st
                ),
                1
            );
            assert_eq!(utc_st.year, 2026);
            assert_eq!(utc_st.hour, 10);

            // 2. iphlpapi GetTcp6Table2 + ConvertInterfaceIndexToLuid + GetBestRoute2
            let mut sz6 = 0u32;
            assert_eq!(
                hle_get_tcp6_table2(ptr::null_mut(), &raw mut sz6, 0),
                ERROR_INSUFFICIENT_BUFFER
            );
            assert_eq!(sz6, 8);
            let mut tbl6 = [0xFFu8; 8];
            assert_eq!(
                hle_get_tcp6_table2(tbl6.as_mut_ptr(), &raw mut sz6, 0),
                ERROR_SUCCESS
            );
            assert_eq!(&tbl6[..4], &[0, 0, 0, 0]);

            let mut luid = 0u64;
            assert_eq!(hle_convert_interface_index_to_luid(1, &raw mut luid), 0);
            let mut if_name = [0u16; 32];
            assert_eq!(
                hle_convert_interface_luid_to_name_w(&raw const luid, if_name.as_mut_ptr(), 32),
                0
            );
            assert_eq!(String::from_utf16_lossy(&if_name[..10]), "loopback_0");

            // 3. user32 CharUpperW / CharLowerW / CharToOemBuffW / GetUserObjectInformationW
            let mut wbuf = wide_z("Abc");
            hle_char_upper_w(wbuf.as_mut_ptr());
            assert_eq!(String::from_utf16_lossy(&wbuf[..3]), "ABC");
            hle_char_lower_w(wbuf.as_mut_ptr());
            assert_eq!(String::from_utf16_lossy(&wbuf[..3]), "abc");

            let wsta = hle_get_process_window_station();
            let mut uflags = UserObjectFlags {
                f_inherit: 0,
                f_reserved: 0,
                dw_flags: 0,
            };
            let mut ulen = 0u32;
            assert_eq!(
                hle_get_user_object_information_w(
                    wsta,
                    1,
                    (&raw mut uflags).cast::<c_void>(),
                    size_of::<UserObjectFlags>() as u32,
                    &raw mut ulen,
                ),
                1
            );
            assert_eq!(uflags.dw_flags, 1);

            // 4. ws2_32 GetAddrInfoW / FreeAddrInfoW / getservbyname / getservbyport
            let gfinal_ws = default_os_ext().godot_msvcrt_gdi_final.standalone_winsock();
            let _ =
                gfinal_ws.wsa_startup(0x0202, &default_os_ext().cli_batch7_ext.fallback_recorder);
            let host_w = wide_z("localhost");
            let svc_w = wide_z("8080");
            let mut res_w: *mut AddrInfoA = ptr::null_mut();
            assert_eq!(
                hle_get_addr_info_w(host_w.as_ptr(), svc_w.as_ptr(), ptr::null(), &raw mut res_w),
                0
            );
            assert!(!res_w.is_null());
            hle_free_addr_info_w(res_w);

            assert!(!hle_getservbyname(c"https".as_ptr().cast(), ptr::null()).is_null());
            assert!(!hle_getservbyport(i32::from(80i16.to_be()), ptr::null()).is_null());

            // 5. vcruntime __std_exception_copy / destroy + UCRT helpers
            let what = c"boom".as_ptr().cast_mut().cast::<u8>();
            let src_exc = StdExceptionData { what, do_free: 1 };
            let mut dst_exc = StdExceptionData {
                what: ptr::null_mut(),
                do_free: 0,
            };
            hle_std_exception_copy(&raw const src_exc, &raw mut dst_exc);
            assert_eq!(dst_exc.do_free, 1);
            assert!(!dst_exc.what.is_null());
            hle_std_exception_destroy(&raw mut dst_exc);
            assert!(dst_exc.what.is_null());
            assert_eq!(dst_exc.do_free, 0);

            let pctype = hle_crt_pctype_func();
            assert_ne!(*pctype.add(usize::from(b'A')) & 0x0001, 0);
            assert_ne!(*pctype.add(usize::from(b'9')) & 0x0004, 0);
            let loc = hle_crt_create_locale(0, c"C".as_ptr().cast::<u8>()).cast::<CrtLocaleData>();
            assert!(!loc.is_null());
            let locinfo = (*loc).locinfo.cast::<CrtLocinfoPublic>();
            assert!(!locinfo.is_null());
            assert_eq!((*locinfo).locale_pctype, pctype);
            assert_eq!((*locinfo).locale_mb_cur_max, 1);
            assert_eq!((*locinfo).locale_lc_codepage, 0);
            assert_ne!(*(*locinfo).locale_pctype.add(usize::from(b'1')) & 0x0004, 0);
            assert_ne!(*(*locinfo).locale_pctype.add(usize::from(b'z')) & 0x0002, 0);
            hle_crt_free_locale(loc.cast::<c_void>());
            assert_eq!(hle_crt_lround(41.6), 42);
            assert_eq!(hle_crt_rint(2.5), 2.0);
            assert_eq!(hle_crt_rotl64(1, 3), 8);

            let mut err_buf = [0u8; 64];
            assert_eq!(hle_crt_strerror_s(err_buf.as_mut_ptr(), 64, 22), 0);
            assert_eq!(
                read_cstr_bounded(err_buf.as_ptr(), 64).as_deref(),
                Some("Invalid argument")
            );

            let ts: i64 = 1_700_000_000;
            let mut tm = CrtTm {
                tm_sec: 0,
                tm_min: 0,
                tm_hour: 0,
                tm_mday: 0,
                tm_mon: 0,
                tm_year: 0,
                tm_wday: 0,
                tm_yday: 0,
                tm_isdst: 0,
            };
            assert_eq!(hle_crt_gmtime64_s(&raw mut tm, &raw const ts), 0);
            let mut sbuf = [0u8; 64];
            let slen = hle_crt_strftime_l(
                sbuf.as_mut_ptr(),
                64,
                c"%Y-%m-%d".as_ptr().cast(),
                &raw const tm,
                ptr::null_mut(),
            );
            assert_eq!(slen, 10);
            assert_eq!(
                read_cstr_bounded(sbuf.as_ptr(), 64).as_deref(),
                Some("2023-11-14")
            );

            // 6. ntdll NtAllocateVirtualMemory / NtFreeVirtualMemory / RtlEqualUnicodeString / Alert
            let mut vm_base: *mut c_void = ptr::null_mut();
            let mut vm_size: usize = 100;
            assert_eq!(
                hle_nt_allocate_virtual_memory(
                    INVALID_HANDLE_VAL as *mut c_void,
                    &raw mut vm_base,
                    0,
                    &raw mut vm_size,
                    0x3000,
                    0x04,
                ),
                0
            );
            assert!(!vm_base.is_null());
            assert_eq!(vm_size, 4096);
            assert_eq!(
                hle_nt_free_virtual_memory(
                    INVALID_HANDLE_VAL as *mut c_void,
                    &raw mut vm_base,
                    &raw mut vm_size,
                    0x8000,
                ),
                0
            );

            let u1_w = wide_z("ZigLang");
            let u2_w = wide_z("ziglang");
            let us1 = UnicodeString {
                length: 14,
                maximum_length: 16,
                buffer: u1_w.as_ptr(),
            };
            let us2 = UnicodeString {
                length: 14,
                maximum_length: 16,
                buffer: u2_w.as_ptr(),
            };
            assert_eq!(
                hle_rtl_equal_unicode_string(&raw const us1, &raw const us2, 0),
                0
            );
            assert_eq!(
                hle_rtl_equal_unicode_string(&raw const us1, &raw const us2, 1),
                1
            );

            assert_eq!(hle_nt_alert_thread_by_thread_id(0), 0);
            assert_eq!(
                hle_nt_wait_for_alert_by_thread_id(ptr::null(), ptr::null()),
                STATUS_ALERTED_NT
            );
        }
    }

    #[test]
    fn nt_query_attributes_file_respects_root_directory_and_sandbox() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os_ext = default_os_ext();
        os_ext.uv_ext.reset();
        os_ext.cli_batch7_ext.reset();
        super::super::uv_ext::set_runtime_hooks(None);
        set_runtime_hooks(None);

        let dir =
            std::env::temp_dir().join(format!("al_nt_query_attrs_rootdir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib_common = dir.join("lib-common");
        let sub = lib_common.join("sub");
        std::fs::create_dir_all(&sub).expect("create test dirs");
        std::fs::write(lib_common.join("ntdll.def.in"), "LIBRARY ntdll\n")
            .expect("write ntdll.def.in");
        std::fs::write(sub.join("child.def"), "EXPORTS\n").expect("write child.def");

        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            1,
        ))));
        vfs.mount_root("C:\\", &dir).expect("mount C:");
        os_ext.uv_ext.attach_vfs(Arc::clone(&vfs));
        os_ext.cli_batch7_ext.attach_vfs(vfs);

        let make_oa = |root: usize, units: &[u16]| -> (UnicodeString, ObjectAttributes) {
            let us = UnicodeString {
                length: (units.len() * 2) as u16,
                maximum_length: (units.len() * 2) as u16,
                buffer: if units.is_empty() {
                    ptr::null()
                } else {
                    units.as_ptr()
                },
            };
            let oa = ObjectAttributes {
                length: size_of::<ObjectAttributes>() as u32,
                root_directory: root,
                object_name: ptr::null(),
                attributes: 0,
                security_descriptor: 0,
                security_quality_of_service: 0,
            };
            (us, oa)
        };

        let query = |root: usize, name: &str| -> (i32, u32) {
            let units: Vec<u16> = name.encode_utf16().collect();
            let (us, mut oa) = make_oa(root, &units);
            oa.object_name = &us;
            let mut info = [0u8; 40];
            let status = unsafe { hle_nt_query_attributes_file(&oa, info.as_mut_ptr()) };
            let attrs = u32::from_le_bytes(info[32..36].try_into().unwrap());
            (status, attrs)
        };

        // Open lib-common directory handle via NtCreateFile (FallbackHandle::Dir on Windows).
        let dir_units: Vec<u16> = r"\??\C:\lib-common".encode_utf16().collect();
        let (dir_us, mut dir_oa) = make_oa(0, &dir_units);
        dir_oa.object_name = &dir_us;
        let mut dir_h: *mut c_void = ptr::null_mut();
        let mut iosb = IoStatusBlock::default();
        let open_status = unsafe {
            super::super::uv_ext::hle_nt_create_file(
                &mut dir_h,
                0x0010_0001,
                &dir_oa,
                &mut iosb,
                ptr::null(),
                0,
                7,
                1,      // FILE_OPEN
                0x0001, // FILE_DIRECTORY_FILE
                ptr::null(),
                0,
            )
        };
        assert_eq!(open_status, NTSTATUS_SUCCESS);
        let root = dir_h as usize;

        // Relative file, relative subdir, nested backslash path, and empty name (self).
        assert_eq!(query(root, "ntdll.def.in"), (NTSTATUS_SUCCESS, 0x80));
        assert_eq!(query(root, "sub"), (NTSTATUS_SUCCESS, 0x10));
        assert_eq!(query(root, r"sub\child.def"), (NTSTATUS_SUCCESS, 0x80));
        assert_eq!(query(root, ""), (NTSTATUS_SUCCESS, 0x10));

        // Missing file vs missing parent directory.
        assert_eq!(
            query(root, "missing.def").0,
            STATUS_OBJECT_NAME_NOT_FOUND_NT
        );
        assert_eq!(query(root, r"no_such\missing.def").0, 0xC000_003Au32 as i32);

        // Sandbox escapes and invalid root handles are rejected.
        assert_eq!(query(root, r"..\escape").0, 0xC000_0022u32 as i32);
        assert_eq!(query(root, r"\lib-common").0, 0xC000_0022u32 as i32);
        assert_eq!(
            query(root, r"C:\lib-common\ntdll.def.in").0,
            0xC000_0022u32 as i32
        );
        assert_eq!(
            query(0xDEAD_BEEF, "ntdll.def.in").0,
            NTSTATUS_INVALID_HANDLE
        );

        // Absolute lookup with root_directory == 0 still works through VFS.
        assert_eq!(
            query(0, r"\??\C:\lib-common\ntdll.def.in"),
            (NTSTATUS_SUCCESS, 0x80)
        );

        os_ext.uv_ext.reset();
        os_ext.cli_batch7_ext.reset();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nt_timeout_to_ms_handles_i64_min_without_overflow() {
        let inf = i64::MIN;
        assert_eq!(nt_timeout_to_ms(&inf), None);
        let rel_50ms = -500_000i64;
        assert_eq!(nt_timeout_to_ms(&rel_50ms), Some(50));
        let zero = 0i64;
        assert_eq!(nt_timeout_to_ms(&zero), Some(0));
        let abs = 123_456i64;
        assert_eq!(nt_timeout_to_ms(&abs), Some(0));
        assert_eq!(nt_timeout_to_ms(ptr::null()), None);
    }
}
