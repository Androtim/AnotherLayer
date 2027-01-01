//! Sandboxed pure-Rust Win64 HLE extensions closing remaining `kernel32`, `ntdll`,
//! `shlwapi`, and `ucrtbase` (`api-ms-win-crt-*`) standalone Linux imports for CLI
//! utilities (`ripgrep`, `jq`, and UCRT console/math binaries).
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname reads, and zero GPU/Vulkan dependencies.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/crt-alphabetical-function-reference
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getcomputernameexw
// Spec: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntqueryvolumeinformationfile

use super::bgfx_wgpu_100::CrtTm;
use super::crt_gdi_ext::CrtStat64;
use super::godot_msvcrt_gdi_final::hle_crt_nextafter;
use super::{
    default_os_ext, read_cstr_bounded, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_SUCCESS,
    NTSTATUS_INVALID_HANDLE, NTSTATUS_INVALID_PARAMETER, NTSTATUS_NOT_IMPLEMENTED,
    NTSTATUS_SUCCESS,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::pin::Pin;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;

const EBADF: i32 = 9;
const ENOENT: i32 = 2;
const EINVAL: i32 = 22;
const EDOM: i32 = 33;
const ERANGE: i32 = 34;
const EILSEQ: i32 = 42;

const O_TEXT_MODE: i32 = 0x4000;
const O_BINARY_MODE: i32 = 0x8000;
const O_WTEXT_MODE: i32 = 0x10000;
const O_U16TEXT_MODE: i32 = 0x20000;
const O_U8TEXT_MODE: i32 = 0x40000;

const SIG_INT: i32 = 2;
const SIG_ILL: i32 = 4;
const SIG_FPE: i32 = 8;
const SIG_SEGV: i32 = 11;
const SIG_TERM: i32 = 15;
const SIG_BREAK: i32 = 21;
const SIG_ABRT: i32 = 22;

const SIG_DFL_VAL: usize = 0;
const SIG_IGN_VAL: usize = 1;

pub(super) const CRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR: u64 = 0x0002;
const MAX_TIME64_SECS: i64 = 32_535_215_999; // 3000-12-31 23:59:59 UTC

const STATUS_BUFFER_OVERFLOW: i32 = 0x8000_0005u32 as i32;
const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;

const SANDBOX_COMPUTER_NAME: &str = "ANOTHERLAYER";
const SANDBOX_VOLUME_LABEL: &str = "AnotherLayer";

thread_local! {
    static TLS_ERRNO: Cell<i32> = const { Cell::new(0) };
    static TLS_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
    static TLS_RAND_STATE: Cell<u64> = const { Cell::new(0) };
    static TLS_STRTOK_NEXT: Cell<usize> = const { Cell::new(0) };
}

#[cfg(target_arch = "x86_64")]
macro_rules! ucrt_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK / UCRT contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! ucrt_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK / UCRT contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type GuestSignalHandler = unsafe extern "win64" fn(i32);
#[cfg(not(target_arch = "x86_64"))]
type GuestSignalHandler = unsafe extern "system" fn(i32);

/// Runtime hooks bridging `ucrt_cli_ext` to an active `al-runtime` guest process.
#[derive(Clone, Copy)]
pub struct UcrtCliRuntimeHooks {
    pub get_environ_ptr: fn() -> *mut *const *const u8,
    pub get_wenviron_ptr: fn() -> *mut *const *const u16,
    pub get_daylight_ptr: fn() -> *mut i32,
    pub get_timezone_ptr: fn() -> *mut i32,
    pub get_tzname_ptr: fn() -> *mut *const u8,
    pub write_crt_stream: fn(stream: *mut c_void, bytes: &[u8]) -> bool,
    pub clearerr_stream: fn(stream: *mut c_void),
    pub is_valid_fd: fn(fd: i32) -> bool,
    pub resolve_host_path: fn(raw: &str) -> Option<PathBuf>,
    pub getcwd_w: fn() -> Option<String>,
    pub crt_malloc: fn(size: usize) -> *mut c_void,
    pub set_errno: fn(code: i32),
    pub set_last_error: fn(code: u32),
    pub take_signal_handler: fn(sig: i32) -> Option<usize>,
    pub exit_on_signal: fn(code: u32) -> !,
}

static RUNTIME_HOOKS: AtomicPtr<UcrtCliRuntimeHooks> = AtomicPtr::new(ptr::null_mut());

/// Installs or clears active runtime hooks for `ucrt_cli_ext`.
pub fn set_runtime_hooks(hooks: Option<&'static UcrtCliRuntimeHooks>) {
    let ptr = hooks.map_or(ptr::null_mut(), |h| ptr::from_ref(h).cast_mut());
    RUNTIME_HOOKS.store(ptr, Ordering::Release);
}

#[inline]
fn active_hooks() -> Option<&'static UcrtCliRuntimeHooks> {
    let ptr = RUNTIME_HOOKS.load(Ordering::Acquire);
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Pointer is either null or `&'static UcrtCliRuntimeHooks`.
        Some(unsafe { &*ptr })
    }
}

#[derive(Debug, Default)]
struct FileLockTable {
    locks: Mutex<BTreeMap<usize, (u64, usize)>>,
    cv: Condvar,
}

struct SyncedEnvironCache {
    entries: Vec<String>,
    env_a_cstrs: Vec<Pin<Box<[u8]>>>,
    env_a_ptrs: Pin<Box<[*const u8]>>,
    env_w_strs: Vec<Pin<Box<[u16]>>>,
    env_w_ptrs: Pin<Box<[*const u16]>>,
    retired_a_ptrs: Vec<Pin<Box<[*const u8]>>>,
    retired_w_ptrs: Vec<Pin<Box<[*const u16]>>>,
    retired_a_cstrs: Vec<Pin<Box<[u8]>>>,
    retired_w_strs: Vec<Pin<Box<[u16]>>>,
}

impl std::fmt::Debug for SyncedEnvironCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyncedEnvironCache")
            .field("entry_count", &self.entries.len())
            .finish()
    }
}

// SAFETY: Pointers inside `env_a_ptrs`/`env_w_ptrs` and retired slices only reference pinned heap buffers owned by this struct.
unsafe impl Send for SyncedEnvironCache {}

impl SyncedEnvironCache {
    fn new(empty_a: Pin<Box<[*const u8]>>, empty_w: Pin<Box<[*const u16]>>) -> Self {
        Self {
            entries: Vec::new(),
            env_a_cstrs: Vec::new(),
            env_a_ptrs: empty_a,
            env_w_strs: Vec::new(),
            env_w_ptrs: empty_w,
            retired_a_ptrs: Vec::new(),
            retired_w_ptrs: Vec::new(),
            retired_a_cstrs: Vec::new(),
            retired_w_strs: Vec::new(),
        }
    }
}

/// Merges base sandbox environment entries (`KEY=VALUE`) with host variables,
/// preserving base entry precedence and deduplicating keys ASCII case-insensitively.
pub(crate) fn merge_environ_entries(
    base_entries: &[String],
    host_vars: &[(String, String)],
) -> Vec<String> {
    let mut out = Vec::with_capacity(base_entries.len() + host_vars.len());
    let mut seen_keys: Vec<String> = Vec::with_capacity(base_entries.len() + host_vars.len());

    for entry in base_entries {
        if entry.is_empty() || entry.contains('\0') {
            continue;
        }
        let Some((key, _)) = entry.split_once('=') else {
            continue;
        };
        if key.is_empty() {
            continue;
        }
        let lower = key.to_ascii_lowercase();
        if !seen_keys.contains(&lower) {
            seen_keys.push(lower);
            out.push(entry.clone());
        }
    }

    for (key, val) in host_vars {
        if key.is_empty() || key.contains('=') || key.contains('\0') || val.contains('\0') {
            continue;
        }
        let lower = key.to_ascii_lowercase();
        if !seen_keys.contains(&lower) {
            seen_keys.push(lower);
            out.push(format!("{key}={val}"));
        }
    }

    out
}

/// Thread-safe sandboxed state for `ucrt_cli_ext` Win64 OS/UCRT HLE exports.
#[derive(Debug)]
pub struct UcrtCliState {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    last_errno: AtomicI32,
    cwd: Mutex<String>,
    fd_modes: Mutex<BTreeMap<i32, i32>>,
    signal_handlers: Mutex<BTreeMap<i32, usize>>,
    file_locks: FileLockTable,
    synced_env_a_ptr: AtomicPtr<*const u8>,
    synced_env_w_ptr: AtomicPtr<*const u16>,
    synced_env_cache: Mutex<SyncedEnvironCache>,
    standalone_daylight: Box<i32>,
    standalone_timezone: Box<i32>,
    _standalone_tz_std: Pin<Box<[u8; 4]>>,
    _standalone_tz_dst: Pin<Box<[u8; 4]>>,
    standalone_tzname: Box<[*const u8; 2]>,
    standalone_allocs: Mutex<Vec<(usize, usize)>>,
    rand_seq: AtomicU64,
}

// SAFETY: Standalone raw pointers inside `UcrtCliState` point to pinned heap allocations owned by `UcrtCliState`.
unsafe impl Send for UcrtCliState {}
// SAFETY: Synchronized via `Mutex`/`RwLock`/atomics or immutable pinned buffers.
unsafe impl Sync for UcrtCliState {}

impl Default for UcrtCliState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for UcrtCliState {
    fn drop(&mut self) {
        let allocs = std::mem::take(
            &mut *self
                .standalone_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (addr, len) in allocs {
            if let Ok(layout) = std::alloc::Layout::from_size_align(len.max(1), 1) {
                // SAFETY: Allocated in `standalone_alloc_bytes` with the exact same `layout`.
                unsafe { std::alloc::dealloc(addr as *mut u8, layout) };
            }
        }
    }
}

impl UcrtCliState {
    /// Creates a new isolated sandboxed state for `ucrt_cli_ext`.
    #[must_use]
    pub fn new() -> Self {
        let env_a_null: Pin<Box<[*const u8]>> = Box::pin([ptr::null()]);
        let env_a_ptr = AtomicPtr::new(env_a_null.as_ptr().cast_mut());
        let env_w_null: Pin<Box<[*const u16]>> = Box::pin([ptr::null()]);
        let env_w_ptr = AtomicPtr::new(env_w_null.as_ptr().cast_mut());
        let tz_std = Box::pin(*b"UTC\0");
        let tz_dst = Box::pin(*b"UTC\0");
        let tzname = Box::new([tz_std.as_ptr(), tz_dst.as_ptr()]);
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
            last_errno: AtomicI32::new(0),
            cwd: Mutex::new("T:\\".to_owned()),
            fd_modes: Mutex::new(BTreeMap::new()),
            signal_handlers: Mutex::new(BTreeMap::new()),
            file_locks: FileLockTable::default(),
            synced_env_a_ptr: env_a_ptr,
            synced_env_w_ptr: env_w_ptr,
            synced_env_cache: Mutex::new(SyncedEnvironCache::new(env_a_null, env_w_null)),
            standalone_daylight: Box::new(0),
            standalone_timezone: Box::new(0),
            _standalone_tz_std: tz_std,
            _standalone_tz_dst: tz_dst,
            standalone_tzname: tzname,
            standalone_allocs: Mutex::new(Vec::new()),
            rand_seq: AtomicU64::new(0x9E37_79B9_7F4A_7C15),
        }
    }

    /// Attaches a [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a [`VfsRouter`] for standalone `_stat64` path resolution.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped hooks and telemetry attachments.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        set_runtime_hooks(None);
    }

    fn record_call(&self, dll: &str, sym: &str, disposition: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disposition);
        }
    }

    fn set_last_error(&self, code: u32) {
        TLS_LAST_ERROR.with(|c| c.set(code));
        self.last_error_fallback.store(code, Ordering::Relaxed);
        if let Some(hooks) = active_hooks() {
            (hooks.set_last_error)(code);
            return;
        }
        if let Some(cb) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            cb(code);
        }
    }

    fn set_errno(&self, code: i32) {
        TLS_ERRNO.with(|c| c.set(code));
        self.last_errno.store(code, Ordering::Relaxed);
        if let Some(hooks) = active_hooks() {
            (hooks.set_errno)(code);
        }
    }

    /// Returns the last CRT `errno` recorded in standalone mode.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        TLS_ERRNO.with(Cell::get)
    }

    /// Returns the last Win32 error recorded in standalone mode.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        TLS_LAST_ERROR.with(Cell::get)
    }

    fn standalone_alloc_bytes(&self, len: usize) -> *mut u8 {
        const MAX_STANDALONE_ALLOC_BYTES: usize = 16 * 1024 * 1024;
        const MAX_STANDALONE_ALLOC_COUNT: usize = 4_096;
        if len > MAX_STANDALONE_ALLOC_BYTES {
            return ptr::null_mut();
        }
        {
            let allocs = self
                .standalone_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if allocs.len() >= MAX_STANDALONE_ALLOC_COUNT {
                return ptr::null_mut();
            }
        }
        let Ok(layout) = std::alloc::Layout::from_size_align(len.max(1), 1) else {
            return ptr::null_mut();
        };
        // SAFETY: Non-zero layout.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        if !raw.is_null() {
            self.standalone_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((raw as usize, len));
        }
        raw
    }
}

#[inline]
fn is_valid_guest_ptr<T>(p: *const T) -> bool {
    super::is_canonical_user_ptr(p as usize)
}

#[inline]
fn is_valid_guest_mut_ptr<T>(p: *mut T) -> bool {
    super::is_canonical_user_ptr(p as usize)
}

#[inline]
fn current_thread_tag() -> u64 {
    let tid = std::thread::current().id();
    // Hash `ThreadId` deterministically without unstable `as_u64`.
    let formatted = format!("{tid:?}");
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for b in formatted.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash.max(1)
}

fn system_time_to_unix_secs(res: std::io::Result<SystemTime>) -> i64 {
    match res {
        Ok(ts) => match ts.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_secs().min(i64::MAX as u64) as i64,
            Err(e) => -(e.duration().as_secs().min(i64::MAX as u64) as i64),
        },
        Err(_) => 0,
    }
}

// ---- 1. kernel32.dll!GetComputerNameExW ----

ucrt_abi_fn!(pub hle_get_computer_name_ex_w(
    name_type: u32,
    lp_buffer: *mut u16,
    n_size: *mut u32,
) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(KERNEL32_DLL, "GetComputerNameExW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(n_size) || name_type > 7 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let text = match name_type {
        // ComputerNameDnsDomain (2), ComputerNamePhysicalDnsDomain (6)
        2 | 6 => "",
        _ => SANDBOX_COMPUTER_NAME,
    };
    let units: Vec<u16> = text.encode_utf16().collect();
    let needed_with_nul = (units.len() + 1) as u32;
    // SAFETY: `n_size` passed `is_valid_guest_mut_ptr`.
    let cap = unsafe { ptr::read_unaligned(n_size) };
    if !is_valid_guest_mut_ptr(lp_buffer) || cap < needed_with_nul {
        // SAFETY: `n_size` is valid and writable.
        unsafe { ptr::write_unaligned(n_size, needed_with_nul) };
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    for (idx, &unit) in units.iter().enumerate() {
        // SAFETY: `cap >= needed_with_nul` verified above.
        unsafe { ptr::write_unaligned(lp_buffer.add(idx), unit) };
    }
    // SAFETY: `units.len() < cap`.
    unsafe { ptr::write_unaligned(lp_buffer.add(units.len()), 0) };
    // SAFETY: `n_size` is valid and writable.
    unsafe { ptr::write_unaligned(n_size, units.len() as u32) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. ntdll.dll!NtQueryVolumeInformationFile ----

ucrt_abi_fn!(pub hle_nt_query_volume_information_file(
    file_handle: *mut c_void,
    io_status_block: *mut [u64; 2],
    fs_information: *mut u8,
    length: u32,
    fs_information_class: u32,
) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(
        NTDLL_DLL,
        "NtQueryVolumeInformationFile",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(io_status_block) || !is_valid_guest_mut_ptr(fs_information) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let handle_val = file_handle as usize;
    if handle_val == 0 || handle_val == INVALID_HANDLE_VAL {
        // SAFETY: `io_status_block` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(io_status_block, [NTSTATUS_INVALID_HANDLE as i64 as u64, 0]) };
        return NTSTATUS_INVALID_HANDLE;
    }

    let cap = length as usize;
    // SAFETY: Caller supplied writable `fs_information` buffer of `cap` bytes.
    let buf = unsafe { std::slice::from_raw_parts_mut(fs_information, cap) };

    match fs_information_class {
        // FileFsVolumeInformation = 1
        1 => {
            const HEADER_LEN: usize = 18;
            if cap < HEADER_LEN {
                unsafe {
                    ptr::write_unaligned(
                        io_status_block,
                        [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0],
                    );
                }
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            buf.fill(0);
            let label_units: Vec<u16> = SANDBOX_VOLUME_LABEL.encode_utf16().collect();
            let label_bytes = label_units.len() * 2;
            let creation_time: i64 = 132_000_000_000_000_000;
            let serial: u32 = 0x414C_0129;
            buf[0..8].copy_from_slice(&creation_time.to_le_bytes());
            buf[8..12].copy_from_slice(&serial.to_le_bytes());
            buf[12..16].copy_from_slice(&(label_bytes as u32).to_le_bytes());
            buf[16] = 0; // SupportsObjects = FALSE
            let avail_units = (cap - HEADER_LEN) / 2;
            let copy_units = avail_units.min(label_units.len());
            for (idx, &u) in label_units[..copy_units].iter().enumerate() {
                let off = HEADER_LEN + idx * 2;
                buf[off..off + 2].copy_from_slice(&u.to_le_bytes());
            }
            let written = HEADER_LEN + copy_units * 2;
            let status = if copy_units < label_units.len() {
                STATUS_BUFFER_OVERFLOW
            } else {
                NTSTATUS_SUCCESS
            };
            unsafe {
                ptr::write_unaligned(io_status_block, [status as i64 as u64, written as u64]);
            }
            status
        }
        // FileFsSizeInformation = 3
        3 => {
            const SIZE_LEN: usize = 24;
            if cap < SIZE_LEN {
                unsafe {
                    ptr::write_unaligned(
                        io_status_block,
                        [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0],
                    );
                }
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            let total_units: i64 = 16_777_216; // 64 GiB @ 4 KiB
            let avail_units: i64 = 8_388_608;
            let sectors_per_unit: u32 = 8;
            let bytes_per_sector: u32 = 512;
            buf[0..8].copy_from_slice(&total_units.to_le_bytes());
            buf[8..16].copy_from_slice(&avail_units.to_le_bytes());
            buf[16..20].copy_from_slice(&sectors_per_unit.to_le_bytes());
            buf[20..24].copy_from_slice(&bytes_per_sector.to_le_bytes());
            unsafe {
                ptr::write_unaligned(
                    io_status_block,
                    [NTSTATUS_SUCCESS as i64 as u64, SIZE_LEN as u64],
                );
            }
            NTSTATUS_SUCCESS
        }
        // FileFsDeviceInformation = 4
        4 => {
            const DEV_LEN: usize = 8;
            if cap < DEV_LEN {
                unsafe {
                    ptr::write_unaligned(
                        io_status_block,
                        [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0],
                    );
                }
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            let device_type: u32 = 7; // FILE_DEVICE_DISK
            let characteristics: u32 = 0x0000_0020; // FILE_DEVICE_IS_MOUNTED
            buf[0..4].copy_from_slice(&device_type.to_le_bytes());
            buf[4..8].copy_from_slice(&characteristics.to_le_bytes());
            unsafe {
                ptr::write_unaligned(
                    io_status_block,
                    [NTSTATUS_SUCCESS as i64 as u64, DEV_LEN as u64],
                );
            }
            NTSTATUS_SUCCESS
        }
        // FileFsAttributeInformation = 5
        5 => {
            const HEADER_LEN: usize = 12;
            if cap < HEADER_LEN {
                unsafe {
                    ptr::write_unaligned(
                        io_status_block,
                        [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0],
                    );
                }
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            buf.fill(0);
            let fs_name: [u16; 4] = [b'N' as u16, b'T' as u16, b'F' as u16, b'S' as u16];
            let fs_name_bytes = (fs_name.len() * 2) as u32;
            let fs_attrs: u32 = 0x0000_0007; // CASE_SENSITIVE | CASE_PRESERVED | UNICODE_ON_DISK
            let max_component: i32 = 255;
            buf[0..4].copy_from_slice(&fs_attrs.to_le_bytes());
            buf[4..8].copy_from_slice(&max_component.to_le_bytes());
            buf[8..12].copy_from_slice(&fs_name_bytes.to_le_bytes());
            let avail_units = (cap - HEADER_LEN) / 2;
            let copy_units = avail_units.min(fs_name.len());
            for (idx, &u) in fs_name[..copy_units].iter().enumerate() {
                let off = HEADER_LEN + idx * 2;
                buf[off..off + 2].copy_from_slice(&u.to_le_bytes());
            }
            let written = HEADER_LEN + copy_units * 2;
            let status = if copy_units < fs_name.len() {
                STATUS_BUFFER_OVERFLOW
            } else {
                NTSTATUS_SUCCESS
            };
            unsafe {
                ptr::write_unaligned(io_status_block, [status as i64 as u64, written as u64]);
            }
            status
        }
        // FileFsFullSizeInformation = 7
        7 => {
            const FULL_SIZE_LEN: usize = 32;
            if cap < FULL_SIZE_LEN {
                unsafe {
                    ptr::write_unaligned(
                        io_status_block,
                        [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0],
                    );
                }
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            let total_units: i64 = 16_777_216;
            let avail_units: i64 = 8_388_608;
            let sectors_per_unit: u32 = 8;
            let bytes_per_sector: u32 = 512;
            buf[0..8].copy_from_slice(&total_units.to_le_bytes());
            buf[8..16].copy_from_slice(&avail_units.to_le_bytes());
            buf[16..24].copy_from_slice(&avail_units.to_le_bytes());
            buf[24..28].copy_from_slice(&sectors_per_unit.to_le_bytes());
            buf[28..32].copy_from_slice(&bytes_per_sector.to_le_bytes());
            unsafe {
                ptr::write_unaligned(
                    io_status_block,
                    [NTSTATUS_SUCCESS as i64 as u64, FULL_SIZE_LEN as u64],
                );
            }
            NTSTATUS_SUCCESS
        }
        _ => {
            unsafe {
                ptr::write_unaligned(
                    io_status_block,
                    [NTSTATUS_NOT_IMPLEMENTED as i64 as u64, 0],
                );
            }
            NTSTATUS_NOT_IMPLEMENTED
        }
    }
});

// ---- 3. shlwapi.dll!PathIsRelativeA ----

ucrt_abi_fn!(pub hle_path_is_relative_a(psz_path: *const u8) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(SHLWAPI_DLL, "PathIsRelativeA", HleCallDisposition::Handled);
    let Some(path) = (unsafe { read_cstr_bounded(psz_path, 4096) }) else {
        return 1;
    };
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return 1;
    }
    if bytes[0] == b'\\' || bytes[0] == b'/' {
        return 0;
    }
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return 0;
    }
    1
});

// ---- 4. UCRT Multibyte / Widechar Conversions (mbrtowc, mbsrtowcs, wcrtomb) ----

pub fn utf8_seq_len(b0: u8) -> Option<usize> {
    if b0 < 0x80 {
        Some(1)
    } else if (0xC2..=0xDF).contains(&b0) {
        Some(2)
    } else if (0xE0..=0xEF).contains(&b0) {
        Some(3)
    } else if (0xF0..=0xF4).contains(&b0) {
        Some(4)
    } else {
        None
    }
}

ucrt_abi_fn!(pub hle_crt_mbrtowc(
    pwc: *mut u16,
    s: *const u8,
    n: usize,
    ps: *mut u64,
) -> usize {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "mbrtowc", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(s) {
        if is_valid_guest_mut_ptr(ps) {
            // SAFETY: `ps` passed `is_valid_guest_mut_ptr`.
            unsafe { ptr::write_unaligned(ps, 0) };
        }
        return 0;
    }
    if n == 0 {
        return (-2isize) as usize;
    }

    let state_val = if is_valid_guest_mut_ptr(ps) {
        // SAFETY: `ps` is valid.
        unsafe { ptr::read_unaligned(ps) }
    } else {
        0
    };
    let mut have = ((state_val >> 24) & 0xFF) as usize;
    let mut expected = ((state_val >> 32) & 0xFF) as usize;
    let mut buf = [
        (state_val & 0xFF) as u8,
        ((state_val >> 8) & 0xFF) as u8,
        ((state_val >> 16) & 0xFF) as u8,
        0u8,
    ];

    let mut consumed = 0usize;
    if have == 0 {
        // SAFETY: `n > 0` and `s` is valid.
        let b0 = unsafe { *s };
        if b0 == 0 {
            if is_valid_guest_mut_ptr(pwc) {
                unsafe { ptr::write_unaligned(pwc, 0) };
            }
            if is_valid_guest_mut_ptr(ps) {
                unsafe { ptr::write_unaligned(ps, 0) };
            }
            return 0;
        }
        let Some(exp) = utf8_seq_len(b0) else {
            st.set_errno(EILSEQ);
            return usize::MAX;
        };
        if exp == 1 {
            if is_valid_guest_mut_ptr(pwc) {
                unsafe { ptr::write_unaligned(pwc, u16::from(b0)) };
            }
            if is_valid_guest_mut_ptr(ps) {
                unsafe { ptr::write_unaligned(ps, 0) };
            }
            return 1;
        }
        buf[0] = b0;
        have = 1;
        expected = exp;
        consumed = 1;
    }

    if !(2..=4).contains(&expected) || have >= expected {
        st.set_errno(EILSEQ);
        return usize::MAX;
    }

    while have < expected && consumed < n {
        // SAFETY: `consumed < n` within caller-supplied slice.
        let b = unsafe { *s.add(consumed) };
        if (b & 0xC0) != 0x80 {
            st.set_errno(EILSEQ);
            return usize::MAX;
        }
        buf[have] = b;
        have += 1;
        consumed += 1;
    }

    if have < expected {
        if is_valid_guest_mut_ptr(ps) {
            let next_state = ((expected as u64) << 32)
                | ((have as u64) << 24)
                | u64::from(buf[0])
                | (u64::from(buf[1]) << 8)
                | (u64::from(buf[2]) << 16);
            unsafe { ptr::write_unaligned(ps, next_state) };
        }
        return (-2isize) as usize;
    }

    let Ok(decoded) = std::str::from_utf8(&buf[..expected]) else {
        st.set_errno(EILSEQ);
        return usize::MAX;
    };
    let Some(ch) = decoded.chars().next() else {
        st.set_errno(EILSEQ);
        return usize::MAX;
    };
    let out_unit = if (ch as u32) <= 0xFFFF {
        ch as u16
    } else {
        0xFFFD
    };
    if is_valid_guest_mut_ptr(pwc) {
        unsafe { ptr::write_unaligned(pwc, out_unit) };
    }
    if is_valid_guest_mut_ptr(ps) {
        unsafe { ptr::write_unaligned(ps, 0) };
    }
    consumed
});

ucrt_abi_fn!(pub hle_crt_mbsrtowcs(
    dst: *mut u16,
    src: *mut *const u8,
    len: usize,
    ps: *mut u64,
) -> usize {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "mbsrtowcs", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(src) {
        st.set_errno(EINVAL);
        return usize::MAX;
    }
    // SAFETY: `src` passed `is_valid_guest_mut_ptr`.
    let start_ptr = unsafe { ptr::read_unaligned(src) };
    if !is_valid_guest_ptr(start_ptr) {
        st.set_errno(EINVAL);
        return usize::MAX;
    }
    if is_valid_guest_mut_ptr(ps) {
        unsafe { ptr::write_unaligned(ps, 0) };
    }

    const MAX_MBSRTOWCS_SCAN: usize = 1024 * 1024;
    let write_out = is_valid_guest_mut_ptr(dst);
    let mut byte_idx = 0usize;
    let mut unit_idx = 0usize;

    loop {
        if write_out && unit_idx >= len {
            // SAFETY: `src` is valid and writable.
            unsafe { ptr::write_unaligned(src, start_ptr.add(byte_idx)) };
            return unit_idx;
        }
        if byte_idx >= MAX_MBSRTOWCS_SCAN {
            if write_out {
                unsafe { ptr::write_unaligned(src, start_ptr.add(byte_idx)) };
            }
            return unit_idx;
        }
        // SAFETY: Scanning NUL-terminated multibyte string `start_ptr`.
        let b0 = unsafe { *start_ptr.add(byte_idx) };
        if b0 == 0 {
            if write_out {
                // SAFETY: `unit_idx < len`.
                unsafe { ptr::write_unaligned(dst.add(unit_idx), 0) };
                unsafe { ptr::write_unaligned(src, ptr::null()) };
            }
            return unit_idx;
        }
        let Some(seq_len) = utf8_seq_len(b0) else {
            if write_out {
                unsafe { ptr::write_unaligned(src, start_ptr.add(byte_idx)) };
            }
            st.set_errno(EILSEQ);
            return usize::MAX;
        };
        let mut seq = [b0, 0, 0, 0];
        for (j, slot) in seq.iter_mut().enumerate().take(seq_len).skip(1) {
            // SAFETY: Stop cleanly if NUL is encountered mid-sequence.
            let bj = unsafe { *start_ptr.add(byte_idx + j) };
            if (bj & 0xC0) != 0x80 {
                if write_out {
                    unsafe { ptr::write_unaligned(src, start_ptr.add(byte_idx)) };
                }
                st.set_errno(EILSEQ);
                return usize::MAX;
            }
            *slot = bj;
        }
        let Ok(s) = std::str::from_utf8(&seq[..seq_len]) else {
            if write_out {
                unsafe { ptr::write_unaligned(src, start_ptr.add(byte_idx)) };
            }
            st.set_errno(EILSEQ);
            return usize::MAX;
        };
        let Some(ch) = s.chars().next() else {
            st.set_errno(EILSEQ);
            return usize::MAX;
        };
        let mut utf16 = [0u16; 2];
        let encoded = ch.encode_utf16(&mut utf16);
        if write_out {
            if unit_idx + encoded.len() > len {
                unsafe { ptr::write_unaligned(src, start_ptr.add(byte_idx)) };
                return unit_idx;
            }
            for (k, &u) in encoded.iter().enumerate() {
                unsafe { ptr::write_unaligned(dst.add(unit_idx + k), u) };
            }
        }
        unit_idx += encoded.len();
        byte_idx += seq_len;
    }
});

ucrt_abi_fn!(pub hle_crt_wcrtomb(s: *mut u8, wc: u16, ps: *mut u64) -> usize {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "wcrtomb", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(s) {
        if is_valid_guest_mut_ptr(ps) {
            unsafe { ptr::write_unaligned(ps, 0) };
        }
        return 1;
    }
    if wc == 0 {
        // SAFETY: `s` is valid and writable.
        unsafe { ptr::write_unaligned(s, 0) };
        if is_valid_guest_mut_ptr(ps) {
            unsafe { ptr::write_unaligned(ps, 0) };
        }
        return 1;
    }
    if wc < 0x80 {
        unsafe { ptr::write_unaligned(s, wc as u8) };
        if is_valid_guest_mut_ptr(ps) {
            unsafe { ptr::write_unaligned(ps, 0) };
        }
        return 1;
    }
    let pending_hi = if is_valid_guest_mut_ptr(ps) {
        unsafe { ptr::read_unaligned(ps) }
    } else {
        0
    };
    if (0xD800..=0xDBFF).contains(&wc) {
        if is_valid_guest_mut_ptr(ps) {
            unsafe { ptr::write_unaligned(ps, u64::from(wc)) };
        }
        return 0;
    }
    let ch = if (0xDC00..=0xDFFF).contains(&wc) {
        if (0xD800..=0xDBFF).contains(&pending_hi) {
            let hi = (pending_hi as u32) - 0xD800;
            let lo = u32::from(wc) - 0xDC00;
            if is_valid_guest_mut_ptr(ps) {
                unsafe { ptr::write_unaligned(ps, 0) };
            }
            let Some(cp) = char::from_u32(0x10000 + ((hi << 10) | lo)) else {
                st.set_errno(EILSEQ);
                return usize::MAX;
            };
            cp
        } else {
            st.set_errno(EILSEQ);
            return usize::MAX;
        }
    } else {
        if pending_hi != 0 {
            st.set_errno(EILSEQ);
            return usize::MAX;
        }
        let Some(cp) = char::from_u32(u32::from(wc)) else {
            st.set_errno(EILSEQ);
            return usize::MAX;
        };
        cp
    };
    let mut utf8 = [0u8; 4];
    let bytes = ch.encode_utf8(&mut utf8).as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        // SAFETY: `s` holds at least `MB_CUR_MAX` bytes per `wcrtomb` contract.
        unsafe { ptr::write_unaligned(s.add(idx), b) };
    }
    bytes.len()
});

// ---- 5. UCRT Environment Pointers (__p__environ, __p__wenviron) ----

impl UcrtCliState {
    fn read_base_env_entries_a(base_ptr: *const *const u8) -> Vec<String> {
        let mut out = Vec::new();
        if base_ptr.is_null() {
            return out;
        }
        for i in 0..4096usize {
            // SAFETY: `base_ptr` comes from the runtime's null-terminated `environ` table.
            let entry_ptr = unsafe { *base_ptr.add(i) };
            if entry_ptr.is_null() {
                break;
            }
            // SAFETY: `entry_ptr` is a NUL-terminated C string in the runtime's `environ` table.
            if let Some(s) = unsafe { read_cstr_bounded(entry_ptr, 32768) } {
                out.push(s);
            }
        }
        out
    }

    fn read_base_env_entries_w(base_ptr: *const *const u16) -> Vec<String> {
        let mut out = Vec::new();
        if base_ptr.is_null() {
            return out;
        }
        for i in 0..4096usize {
            // SAFETY: `base_ptr` comes from the runtime's null-terminated `wenviron` table.
            let entry_ptr = unsafe { *base_ptr.add(i) };
            if entry_ptr.is_null() {
                break;
            }
            let mut units = Vec::new();
            for j in 0..32768usize {
                // SAFETY: `entry_ptr` is a NUL-terminated UTF-16 string in the runtime's table.
                let ch = unsafe { *entry_ptr.add(j) };
                if ch == 0 {
                    break;
                }
                units.push(ch);
            }
            out.push(String::from_utf16_lossy(&units));
        }
        out
    }

    fn sync_environ(&self) {
        let base_entries = if let Some(hooks) = active_hooks() {
            let p_a = (hooks.get_environ_ptr)();
            if !p_a.is_null() {
                // SAFETY: Runtime hook returns a valid readable pointer to the base `environ` table pointer.
                let table_a = unsafe { *p_a };
                Self::read_base_env_entries_a(table_a)
            } else {
                let p_w = (hooks.get_wenviron_ptr)();
                if !p_w.is_null() {
                    // SAFETY: Runtime hook returns a valid readable pointer to the base `wenviron` table pointer.
                    let table_w = unsafe { *p_w };
                    Self::read_base_env_entries_w(table_w)
                } else {
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        let host_vars: Vec<(String, String)> = std::env::vars_os()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.to_string_lossy().into_owned(),
                )
            })
            .collect();
        let merged = merge_environ_entries(&base_entries, &host_vars);

        let mut cache = self
            .synced_env_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.entries == merged {
            return;
        }

        let mut a_cstrs = Vec::with_capacity(merged.len());
        let mut w_strs = Vec::with_capacity(merged.len());
        for entry in &merged {
            let mut bytes = entry.as_bytes().to_vec();
            bytes.push(0);
            a_cstrs.push(Pin::new(bytes.into_boxed_slice()));
            let mut wide: Vec<u16> = entry.encode_utf16().collect();
            wide.push(0);
            w_strs.push(Pin::new(wide.into_boxed_slice()));
        }

        let mut a_ptrs_vec: Vec<*const u8> = a_cstrs.iter().map(|s| s.as_ptr()).collect();
        a_ptrs_vec.push(ptr::null());
        let a_ptrs = Pin::new(a_ptrs_vec.into_boxed_slice());

        let mut w_ptrs_vec: Vec<*const u16> = w_strs.iter().map(|s| s.as_ptr()).collect();
        w_ptrs_vec.push(ptr::null());
        let w_ptrs = Pin::new(w_ptrs_vec.into_boxed_slice());

        let new_a_ptr = a_ptrs.as_ptr().cast_mut();
        let new_w_ptr = w_ptrs.as_ptr().cast_mut();

        let old_a_ptrs = std::mem::replace(&mut cache.env_a_ptrs, a_ptrs);
        let old_w_ptrs = std::mem::replace(&mut cache.env_w_ptrs, w_ptrs);
        let mut old_a_cstrs = std::mem::replace(&mut cache.env_a_cstrs, a_cstrs);
        let mut old_w_strs = std::mem::replace(&mut cache.env_w_strs, w_strs);
        cache.retired_a_ptrs.push(old_a_ptrs);
        cache.retired_w_ptrs.push(old_w_ptrs);
        cache.retired_a_cstrs.append(&mut old_a_cstrs);
        cache.retired_w_strs.append(&mut old_w_strs);
        cache.entries = merged;

        self.synced_env_a_ptr.store(new_a_ptr, Ordering::Release);
        self.synced_env_w_ptr.store(new_w_ptr, Ordering::Release);
    }
}

ucrt_abi_fn!(pub hle_crt_p_environ() -> *mut *const *const u8 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "__p__environ", HleCallDisposition::Handled);
    st.sync_environ();
    st.synced_env_a_ptr.as_ptr().cast::<*const *const u8>()
});

ucrt_abi_fn!(pub hle_crt_p_wenviron() -> *mut *const *const u16 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "__p__wenviron", HleCallDisposition::Handled);
    st.sync_environ();
    st.synced_env_w_ptr.as_ptr().cast::<*const *const u16>()
});

// ---- 6. UCRT Filesystem & Locking (_fullpath, _stat64, _lock_file, _unlock_file) ----

pub fn normalize_win_or_posix_fullpath(cwd: &str, rel: &str) -> String {
    let trimmed = rel.trim();
    if trimmed.is_empty() {
        return cwd.to_owned();
    }
    let is_posix = trimmed.starts_with('/') && !trimmed.starts_with("//");
    if is_posix {
        let mut parts: Vec<&str> = Vec::new();
        for seg in trimmed.split(['/', '\\']) {
            match seg {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                s => parts.push(s),
            }
        }
        return format!("/{}", parts.join("/"));
    }

    let bytes = trimmed.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let (drive, mut parts, rest): (char, Vec<&str>, &str) = if has_drive {
        let drv = bytes[0].to_ascii_uppercase() as char;
        let tail = &trimmed[2..];
        if let Some(abs) = tail.strip_prefix(['\\', '/']) {
            (drv, Vec::new(), abs)
        } else {
            let cwd_bytes = cwd.as_bytes();
            if cwd_bytes.len() >= 2
                && cwd_bytes[0].to_ascii_uppercase() as char == drv
                && cwd_bytes[1] == b':'
            {
                let cwd_parts = cwd[2..]
                    .split(['\\', '/'])
                    .filter(|s| !s.is_empty() && *s != ".")
                    .collect();
                (drv, cwd_parts, tail)
            } else {
                (drv, Vec::new(), tail)
            }
        }
    } else if cwd.starts_with('/') && !trimmed.starts_with(['\\', '/']) {
        let mut parts: Vec<&str> = cwd
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();
        for seg in trimmed.split(['\\', '/']) {
            match seg {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                s => parts.push(s),
            }
        }
        return format!("/{}", parts.join("/"));
    } else if let Some(abs) = trimmed.strip_prefix(['\\', '/']) {
        let drv = cwd
            .as_bytes()
            .first()
            .copied()
            .filter(u8::is_ascii_alphabetic)
            .map_or('T', |c| c.to_ascii_uppercase() as char);
        (drv, Vec::new(), abs)
    } else {
        let drv = cwd
            .as_bytes()
            .first()
            .copied()
            .filter(u8::is_ascii_alphabetic)
            .map_or('T', |c| c.to_ascii_uppercase() as char);
        let cwd_tail = if cwd.len() >= 2 && cwd.as_bytes()[1] == b':' {
            &cwd[2..]
        } else {
            cwd
        };
        let cwd_parts = cwd_tail
            .split(['\\', '/'])
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();
        (drv, cwd_parts, trimmed)
    };

    for seg in rest.split(['\\', '/']) {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        format!("{drive}:\\")
    } else {
        format!("{drive}:\\{}", parts.join("\\"))
    }
}

ucrt_abi_fn!(pub hle_crt_fullpath(
    abs_path: *mut u8,
    rel_path: *const u8,
    max_length: usize,
) -> *mut u8 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_fullpath", HleCallDisposition::Handled);
    let Some(rel) = (unsafe { read_cstr_bounded(rel_path, 4096) }) else {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    };
    let cwd = if let Some(hooks) = active_hooks() {
        (hooks.getcwd_w)().unwrap_or_else(|| "T:\\".to_owned())
    } else {
        st.cwd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    };
    let full = normalize_win_or_posix_fullpath(&cwd, &rel);
    let bytes = full.as_bytes();
    let needed = bytes.len() + 1;

    if abs_path.is_null() {
        let alloc_len = needed.max(max_length);
        let out = if let Some(hooks) = active_hooks() {
            (hooks.crt_malloc)(alloc_len).cast::<u8>()
        } else {
            st.standalone_alloc_bytes(alloc_len)
        };
        if out.is_null() {
            st.set_errno(12); // ENOMEM
            return ptr::null_mut();
        }
        // SAFETY: `out` has `alloc_len >= needed` bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
            *out.add(bytes.len()) = 0;
        }
        st.set_errno(0);
        return out;
    }

    if !is_valid_guest_mut_ptr(abs_path) || max_length == 0 {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    }
    if needed > max_length {
        st.set_errno(ERANGE);
        return ptr::null_mut();
    }
    // SAFETY: Caller verified `abs_path` holds at least `max_length >= needed` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), abs_path, bytes.len());
        *abs_path.add(bytes.len()) = 0;
    }
    st.set_errno(0);
    abs_path
});

ucrt_abi_fn!(pub hle_crt_stat64(path: *const u8, buffer: *mut CrtStat64) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_stat64", HleCallDisposition::Handled);
    let Some(raw) = (unsafe { read_cstr_bounded(path, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    if !is_valid_guest_mut_ptr(buffer) {
        st.set_errno(EINVAL);
        return -1;
    }
    let trimmed = match super::human_cpp_batch17::unwrap_extended_local_path(&raw) {
        Ok(p) => p,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    let stripped = if trimmed.len() > 3 && (trimmed.ends_with('\\') || trimmed.ends_with('/')) {
        &trimmed[..trimmed.len() - 1]
    } else {
        trimmed
    };
    let host_path = if let Some(hooks) = active_hooks() {
        match (hooks.resolve_host_path)(stripped) {
            Some(p) => p,
            None => {
                st.set_errno(ENOENT);
                return -1;
            }
        }
    } else {
        let cwd = st
            .cwd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let guest = normalize_win_or_posix_fullpath(&cwd, stripped);
        let vfs_guard = st
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(vfs) = vfs_guard.as_ref() else {
            st.set_errno(ENOENT);
            return -1;
        };
        let Ok((_, hp)) = vfs.resolve_guest_path(&guest) else {
            st.set_errno(ENOENT);
            return -1;
        };
        hp
    };

    let Ok(meta) = fs::metadata(&host_path) else {
        st.set_errno(ENOENT);
        return -1;
    };
    let st_mode = if meta.is_dir() { 0o040755 } else { 0o100644 };
    let stat_val = CrtStat64 {
        st_dev: 0,
        st_ino: 0,
        st_mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: 0,
        st_size: meta.len() as i64,
        st_atime: system_time_to_unix_secs(meta.accessed()),
        st_mtime: system_time_to_unix_secs(meta.modified()),
        st_ctime: system_time_to_unix_secs(meta.created().or_else(|_| meta.modified())),
    };
    // SAFETY: `buffer` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(buffer, stat_val) };
    st.set_errno(0);
    0
});

ucrt_abi_fn!(pub hle_crt_lock_file(stream: *mut c_void) -> () {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_lock_file", HleCallDisposition::Handled);
    let key = stream as usize;
    if key == 0 {
        return;
    }
    let tid = current_thread_tag();
    let mut locks = st
        .file_locks
        .locks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    loop {
        match locks.get_mut(&key) {
            None => {
                locks.insert(key, (tid, 1));
                break;
            }
            Some((owner, depth)) if *owner == tid => {
                *depth = depth.saturating_add(1);
                break;
            }
            Some(_) => {
                locks = st
                    .file_locks
                    .cv
                    .wait(locks)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
    }
});

ucrt_abi_fn!(pub hle_crt_unlock_file(stream: *mut c_void) -> () {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_unlock_file", HleCallDisposition::Handled);
    let key = stream as usize;
    if key == 0 {
        return;
    }
    let tid = current_thread_tag();
    let mut locks = st
        .file_locks
        .locks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((owner, depth)) = locks.get_mut(&key) {
        if *owner == tid {
            if *depth <= 1 {
                locks.remove(&key);
                st.file_locks.cv.notify_all();
            } else {
                *depth -= 1;
            }
        }
    }
});

// ---- 7. Pure-Rust IEEE-754 Bessel & Math Functions ----

const BESSEL_ASYMP_THRESHOLD: f64 = 15.0;
const EULER_GAMMA: f64 = 0.5772_1566_4901_5329;
const FRAC_2_PI: f64 = core::f64::consts::FRAC_2_PI;

fn bessel_hankel_pq(n: i32, x: f64) -> (f64, f64) {
    let mu = 4.0 * f64::from(n) * f64::from(n);
    let eight_x = 8.0 * x;
    let mut p = 1.0;
    let mut q = 0.0;
    let mut term = 1.0;
    let mut prev_abs = f64::INFINITY;
    for m in 1..=28 {
        let k = (2 * m - 1) as f64;
        let factor = (mu - k * k) / ((m as f64) * eight_x);
        let next = term * factor;
        let next_abs = next.abs();
        if next_abs > prev_abs && m > 2 {
            break;
        }
        prev_abs = next_abs;
        term = next;
        if m % 2 == 1 {
            let sign = if (m / 2) % 2 == 0 { 1.0 } else { -1.0 };
            q += sign * term;
        } else {
            let sign = if (m / 2) % 2 == 0 { 1.0 } else { -1.0 };
            p += sign * term;
        }
        if next_abs <= 1e-17 {
            break;
        }
    }
    (p, q)
}

fn pure_j0(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return 0.0;
    }
    if ax <= BESSEL_ASYMP_THRESHOLD {
        let z = 0.25 * ax * ax;
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1..=45 {
            let kf = k as f64;
            term *= -z / (kf * kf);
            sum += term;
            if term.abs() <= 1e-17 && k > 8 {
                break;
            }
        }
        sum
    } else {
        let (p, q) = bessel_hankel_pq(0, ax);
        let theta = ax - core::f64::consts::FRAC_PI_4;
        let (sin_t, cos_t) = theta.sin_cos();
        (FRAC_2_PI / ax).sqrt() * (p * cos_t - q * sin_t)
    }
}

fn pure_j1(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return 0.0;
    }
    let mag = if ax <= BESSEL_ASYMP_THRESHOLD {
        let half = 0.5 * ax;
        let z = half * half;
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1..=45 {
            let kf = k as f64;
            term *= -z / (kf * (kf + 1.0));
            sum += term;
            if term.abs() <= 1e-17 && k > 8 {
                break;
            }
        }
        half * sum
    } else {
        let (p, q) = bessel_hankel_pq(1, ax);
        let theta = ax - 3.0 * core::f64::consts::FRAC_PI_4;
        let (sin_t, cos_t) = theta.sin_cos();
        (FRAC_2_PI / ax).sqrt() * (p * cos_t - q * sin_t)
    };
    if x < 0.0 {
        -mag
    } else {
        mag
    }
}

fn pure_jn(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if n == 0 {
        return pure_j0(x);
    }
    let neg_n = n < 0;
    let m = n.unsigned_abs();
    if m == 1 {
        let v = pure_j1(x);
        return if neg_n { -v } else { v };
    }
    if x.is_infinite() || x == 0.0 {
        return 0.0;
    }
    let ax = x.abs();
    let mag = if f64::from(m) <= ax {
        let mut b_prev = pure_j0(ax);
        let mut b_curr = pure_j1(ax);
        for k in 1..m {
            let b_next = (2.0 * f64::from(k) / ax) * b_curr - b_prev;
            b_prev = b_curr;
            b_curr = b_next;
        }
        b_curr
    } else {
        let extra = ((40.0 * f64::from(m)).sqrt() as u32).max(24);
        let mut top = m + extra;
        if top % 2 == 1 {
            top += 1;
        }
        let mut b_next = 0.0f64;
        let mut b_curr = 1.0f64;
        let mut target = 0.0f64;
        let mut norm = 0.0f64;
        for k in (1..=top).rev() {
            let b_prev = (2.0 * f64::from(k) / ax) * b_curr - b_next;
            b_next = b_curr;
            b_curr = b_prev;
            // Rescale periodically to prevent overflow in Miller downward recurrence.
            if b_curr.abs() > 1e100 {
                b_curr *= 1e-100;
                b_next *= 1e-100;
                target *= 1e-100;
                norm *= 1e-100;
            }
            let k_prev = k - 1;
            if k_prev == m {
                target = b_curr;
            }
            if k_prev == 0 {
                norm += b_curr;
            } else if k_prev % 2 == 0 {
                norm += 2.0 * b_curr;
            }
        }
        if norm == 0.0 {
            0.0
        } else {
            target / norm
        }
    };
    let sign_flip = (x < 0.0 || neg_n) && (m % 2 == 1) && !(x < 0.0 && neg_n);
    if sign_flip {
        -mag
    } else {
        mag
    }
}

fn pure_y0(x: f64) -> (f64, i32) {
    if x.is_nan() {
        return (x, 0);
    }
    if x < 0.0 {
        return (f64::NAN, EDOM);
    }
    if x == 0.0 {
        return (f64::NEG_INFINITY, ERANGE);
    }
    if x.is_infinite() {
        return (0.0, 0);
    }
    if x <= BESSEL_ASYMP_THRESHOLD {
        let half = 0.5 * x;
        let z = half * half;
        let mut j0_val = 1.0;
        let mut j_term = 1.0;
        let mut harm = 0.0;
        let mut series = 0.0;
        for k in 1..=45 {
            let kf = k as f64;
            j_term *= -z / (kf * kf);
            j0_val += j_term;
            harm += 1.0 / kf;
            let s_term = j_term * harm;
            series += s_term;
            if j_term.abs() <= 1e-17 && s_term.abs() <= 1e-17 && k > 8 {
                break;
            }
        }
        (FRAC_2_PI * ((half.ln() + EULER_GAMMA) * j0_val - series), 0)
    } else {
        let (p, q) = bessel_hankel_pq(0, x);
        let theta = x - core::f64::consts::FRAC_PI_4;
        let (sin_t, cos_t) = theta.sin_cos();
        ((FRAC_2_PI / x).sqrt() * (p * sin_t + q * cos_t), 0)
    }
}

fn pure_y1(x: f64) -> (f64, i32) {
    if x.is_nan() {
        return (x, 0);
    }
    if x < 0.0 {
        return (f64::NAN, EDOM);
    }
    if x == 0.0 {
        return (f64::NEG_INFINITY, ERANGE);
    }
    if x.is_infinite() {
        return (0.0, 0);
    }
    if x <= BESSEL_ASYMP_THRESHOLD {
        let half = 0.5 * x;
        let z = half * half;
        let mut j1_series = 1.0;
        let mut j_term = 1.0;
        let mut h_k1 = 1.0;
        let mut series = 1.0; // k=0: 1 * (0 + 1)
        for k in 1..=45 {
            let kf = k as f64;
            j_term *= -z / (kf * (kf + 1.0));
            j1_series += j_term;
            let h_k = h_k1;
            h_k1 += 1.0 / (kf + 1.0);
            let s_term = j_term * (h_k + h_k1);
            series += s_term;
            if j_term.abs() <= 1e-17 && s_term.abs() <= 1e-17 && k > 8 {
                break;
            }
        }
        let j1_val = half * j1_series;
        let y1_val = FRAC_2_PI * (half.ln() + EULER_GAMMA) * j1_val
            - FRAC_2_PI / x
            - (half / core::f64::consts::PI) * series;
        (y1_val, 0)
    } else {
        let (p, q) = bessel_hankel_pq(1, x);
        let theta = x - 3.0 * core::f64::consts::FRAC_PI_4;
        let (sin_t, cos_t) = theta.sin_cos();
        ((FRAC_2_PI / x).sqrt() * (p * sin_t + q * cos_t), 0)
    }
}

fn pure_yn(n: i32, x: f64) -> (f64, i32) {
    if x.is_nan() {
        return (x, 0);
    }
    if x < 0.0 {
        return (f64::NAN, EDOM);
    }
    if x == 0.0 {
        return (f64::NEG_INFINITY, ERANGE);
    }
    if x.is_infinite() {
        return (0.0, 0);
    }
    if n == 0 {
        return pure_y0(x);
    }
    let neg_n = n < 0;
    let m = n.unsigned_abs();
    if m == 1 {
        let (v, err) = pure_y1(x);
        return (if neg_n { -v } else { v }, err);
    }
    let (mut y_prev, err0) = pure_y0(x);
    if err0 != 0 {
        return (y_prev, err0);
    }
    let (mut y_curr, err1) = pure_y1(x);
    if err1 != 0 {
        return (y_curr, err1);
    }
    for k in 1..m {
        let y_next = (2.0 * f64::from(k) / x) * y_curr - y_prev;
        y_prev = y_curr;
        y_curr = y_next;
        if y_curr.is_infinite() {
            break;
        }
    }
    let out = if neg_n && (m % 2 == 1) {
        -y_curr
    } else {
        y_curr
    };
    if out.is_infinite() {
        (out, ERANGE)
    } else {
        (out, 0)
    }
}

ucrt_abi_fn!(pub hle_crt_j0(x: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "_j0", HleCallDisposition::Handled);
    pure_j0(x)
});

ucrt_abi_fn!(pub hle_crt_j1(x: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "_j1", HleCallDisposition::Handled);
    pure_j1(x)
});

ucrt_abi_fn!(pub hle_crt_jn(n: i32, x: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "_jn", HleCallDisposition::Handled);
    pure_jn(n, x)
});

ucrt_abi_fn!(pub hle_crt_y0(x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_y0", HleCallDisposition::Handled);
    let (val, err) = pure_y0(x);
    if err != 0 {
        st.set_errno(err);
    }
    val
});

ucrt_abi_fn!(pub hle_crt_y1(x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_y1", HleCallDisposition::Handled);
    let (val, err) = pure_y1(x);
    if err != 0 {
        st.set_errno(err);
    }
    val
});

ucrt_abi_fn!(pub hle_crt_yn(n: i32, x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_yn", HleCallDisposition::Handled);
    let (val, err) = pure_yn(n, x);
    if err != 0 {
        st.set_errno(err);
    }
    val
});

// Pure-Rust IEEE-754 `erf` / `erfc` (Abramowitz & Stegun / rational Chebyshev + asymptotic tail).
fn pure_erfc_pos(x: f64) -> f64 {
    if x < 0.85 {
        1.0 - pure_erf(x)
    } else if x > 28.0 {
        0.0
    } else {
        // Continued fraction (Lentz's method) for erfc(x) = (exp(-x^2) / sqrt(pi)) * (1 / (x + (1/2)/(x + (2/2)/(x + ...))))
        let tiny = 1e-300;
        let mut f = x;
        let mut c = f;
        let mut d = 0.0;
        for k in 1..=200 {
            let ak = 0.5 * (k as f64);
            d = x + ak * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = x + ak / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        ((-x * x).exp() * core::f64::consts::FRAC_2_SQRT_PI * 0.5) / f
    }
}

fn pure_erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 1.0 } else { -1.0 };
    }
    let ax = x.abs();
    let mag = if ax < 0.85 {
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for k in 1..=40 {
            term *= -x2 / (k as f64);
            let add = term / (2.0 * (k as f64) + 1.0);
            sum += add;
            if add.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        sum * core::f64::consts::FRAC_2_SQRT_PI
    } else {
        1.0 - pure_erfc_pos(ax)
    };
    if x < 0.0 {
        -mag
    } else {
        mag
    }
}

fn pure_erfc(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 0.0 } else { 2.0 };
    }
    if x < 0.0 {
        2.0 - pure_erfc_pos(-x)
    } else {
        pure_erfc_pos(x)
    }
}

// Lanczos gamma approximation (g = 7, n = 9) with exact small positive integer fast-path.
fn pure_tgamma(x: f64) -> (f64, i32) {
    const LANCZOS_COEFFS: [f64; 9] = [
        0.9999_9999_9999_8099,
        676.5203_6812_1885_1,
        -1259.1392_1672_2402_8,
        771.3234_2877_7653_1,
        -176.6150_2916_2140_6,
        12.5073_4327_8686_905,
        -0.1385_7109_5265_7201_2,
        9.9843_6957_8019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x.is_nan() {
        return (x, 0);
    }
    if x == 0.0 {
        return (
            if x.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            ERANGE,
        );
    }
    if x.is_infinite() {
        return if x.is_sign_positive() {
            (f64::INFINITY, 0)
        } else {
            (f64::NAN, EDOM)
        };
    }
    if x < 0.0 && x.fract() == 0.0 {
        return (f64::NAN, EDOM);
    }
    if x > 0.0 && x <= 23.0 && x.fract() == 0.0 {
        let n = x as u32;
        let mut prod = 1.0f64;
        for k in 2..n {
            prod *= f64::from(k);
        }
        return (prod, 0);
    }
    if x < 0.5 {
        let (g1mx, _) = pure_tgamma(1.0 - x);
        let sin_pix = (core::f64::consts::PI * x).sin();
        if sin_pix == 0.0 {
            return (f64::NAN, EDOM);
        }
        let res = core::f64::consts::PI / (sin_pix * g1mx);
        return if res.is_infinite() {
            (res, ERANGE)
        } else {
            (res, 0)
        };
    }
    let z = x - 1.0;
    let mut sum = LANCZOS_COEFFS[0];
    for (idx, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + (idx as f64));
    }
    let t = z + 7.5;
    let sqrt_2pi = (2.0 * core::f64::consts::PI).sqrt();
    let res = sqrt_2pi * t.powf(z + 0.5) * (-t).exp() * sum;
    if res.is_infinite() {
        (res, ERANGE)
    } else {
        (res, 0)
    }
}

ucrt_abi_fn!(pub hle_crt_acosh(x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "acosh", HleCallDisposition::Handled);
    if x < 1.0 {
        st.set_errno(EDOM);
    }
    x.acosh()
});

ucrt_abi_fn!(pub hle_crt_asinh(x: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "asinh", HleCallDisposition::Handled);
    x.asinh()
});

ucrt_abi_fn!(pub hle_crt_atanh(x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "atanh", HleCallDisposition::Handled);
    let ax = x.abs();
    if ax > 1.0 {
        st.set_errno(EDOM);
    } else if ax == 1.0 {
        st.set_errno(ERANGE);
    }
    x.atanh()
});

ucrt_abi_fn!(pub hle_crt_erf(x: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "erf", HleCallDisposition::Handled);
    pure_erf(x)
});

ucrt_abi_fn!(pub hle_crt_erfc(x: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "erfc", HleCallDisposition::Handled);
    pure_erfc(x)
});

ucrt_abi_fn!(pub hle_crt_expm1(x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "expm1", HleCallDisposition::Handled);
    let res = x.exp_m1();
    if x.is_finite() && res.is_infinite() {
        st.set_errno(ERANGE);
    }
    res
});

ucrt_abi_fn!(pub hle_crt_fdim(x: f64, y: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "fdim", HleCallDisposition::Handled);
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x > y {
        x - y
    } else {
        0.0
    }
});

ucrt_abi_fn!(pub hle_crt_fmax(x: f64, y: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "fmax", HleCallDisposition::Handled);
    x.max(y)
});

ucrt_abi_fn!(pub hle_crt_fmaxf(x: f32, y: f32) -> f32 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "fmaxf", HleCallDisposition::Handled);
    x.max(y)
});

ucrt_abi_fn!(pub hle_crt_fmin(x: f64, y: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "fmin", HleCallDisposition::Handled);
    x.min(y)
});

ucrt_abi_fn!(pub hle_crt_fminf(x: f32, y: f32) -> f32 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "fminf", HleCallDisposition::Handled);
    x.min(y)
});

ucrt_abi_fn!(pub hle_crt_frexp(x: f64, exp: *mut i32) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "frexp", HleCallDisposition::Handled);
    if x == 0.0 || !x.is_finite() {
        if is_valid_guest_mut_ptr(exp) {
            // SAFETY: `exp` passed `is_valid_guest_mut_ptr`.
            unsafe { ptr::write_unaligned(exp, 0) };
        }
        return x;
    }
    let mut bits = x.to_bits();
    let mut e_adj = 0i32;
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    if exp_bits == 0 {
        // Subnormal: scale by 2^54 into normal range first.
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000);
        bits = scaled.to_bits();
        e_adj = -54;
    }
    let norm_exp = ((bits >> 52) & 0x7FF) as i32;
    let out_exp = norm_exp - 1022 + e_adj;
    let mant_bits = (bits & 0x800F_FFFF_FFFF_FFFF) | 0x3FE0_0000_0000_0000;
    if is_valid_guest_mut_ptr(exp) {
        // SAFETY: `exp` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(exp, out_exp) };
    }
    f64::from_bits(mant_bits)
});

ucrt_abi_fn!(pub hle_crt_logb(x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "logb", HleCallDisposition::Handled);
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        st.set_errno(ERANGE);
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut bits = x.to_bits();
    let mut e_adj = 0i32;
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    if exp_bits == 0 {
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000);
        bits = scaled.to_bits();
        e_adj = -54;
    }
    let norm_exp = ((bits >> 52) & 0x7FF) as i32;
    f64::from(norm_exp - 1023 + e_adj)
});

ucrt_abi_fn!(pub hle_crt_modf(x: f64, iptr: *mut f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "modf", HleCallDisposition::Handled);
    if x.is_nan() {
        if is_valid_guest_mut_ptr(iptr) {
            unsafe { ptr::write_unaligned(iptr, x) };
        }
        return x;
    }
    if x.is_infinite() {
        if is_valid_guest_mut_ptr(iptr) {
            unsafe { ptr::write_unaligned(iptr, x) };
        }
        return 0.0f64.copysign(x);
    }
    let int_part = x.trunc();
    if is_valid_guest_mut_ptr(iptr) {
        unsafe { ptr::write_unaligned(iptr, int_part) };
    }
    (x - int_part).copysign(x)
});

ucrt_abi_fn!(pub hle_crt_nearbyint(x: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "nearbyint", HleCallDisposition::Handled);
    x.round_ties_even()
});

ucrt_abi_fn!(pub hle_crt_ucrt_nextafter(x: f64, y: f64) -> f64 {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "nextafter", HleCallDisposition::Handled);
    // SAFETY: Delegates directly to the shared IEEE-754 `nextafter` implementation.
    unsafe { hle_crt_nextafter(x, y) }
});

ucrt_abi_fn!(pub hle_crt_remainder(x: f64, y: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "remainder", HleCallDisposition::Handled);
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x.is_infinite() || y == 0.0 {
        st.set_errno(EDOM);
        return f64::NAN;
    }
    if y.is_infinite() {
        return x;
    }
    let ay = y.abs();
    let ax = x.abs();
    // Standard IEEE-754 remainder: reduce `ax` modulo `ay`, then fold to `[-ay/2, ay/2]`.
    let mut r = ax % ay;
    let half_y = 0.5 * ay;
    if r > half_y || (r == half_y && ((ax / ay).trunc() % 2.0) != 0.0) {
        r -= ay;
    }
    if x < 0.0 {
        -r
    } else {
        r
    }
});

ucrt_abi_fn!(pub hle_crt_tgamma(x: f64) -> f64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "tgamma", HleCallDisposition::Handled);
    let (val, err) = pure_tgamma(x);
    if err != 0 {
        st.set_errno(err);
    }
    val
});

// ---- 8. UCRT Private/Runtime/Signal (__intrinsic_setjmp, raise) ----

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
/// Win64 ABI HLE export entrypoint (`__intrinsic_setjmp`).
///
/// # Safety
/// Caller must pass a valid Win64 `jmp_buf` pointer (`>= 256` bytes).
pub unsafe extern "win64" fn hle_crt_intrinsic_setjmp(_buf: *mut u8, _frame: *mut c_void) -> i32 {
    core::arch::naked_asm!(
        "mov [rcx + 0x00], rdx",
        "mov [rcx + 0x08], rbx",
        "lea rax, [rsp + 8]",
        "mov [rcx + 0x10], rax",
        "mov [rcx + 0x18], rbp",
        "mov [rcx + 0x20], rsi",
        "mov [rcx + 0x28], rdi",
        "mov [rcx + 0x30], r12",
        "mov [rcx + 0x38], r13",
        "mov [rcx + 0x40], r14",
        "mov [rcx + 0x48], r15",
        "mov rax, [rsp]",
        "mov [rcx + 0x50], rax",
        "stmxcsr dword ptr [rcx + 0x58]",
        "movdqu [rcx + 0x60], xmm6",
        "movdqu [rcx + 0x70], xmm7",
        "movdqu [rcx + 0x80], xmm8",
        "movdqu [rcx + 0x90], xmm9",
        "movdqu [rcx + 0xA0], xmm10",
        "movdqu [rcx + 0xB0], xmm11",
        "movdqu [rcx + 0xC0], xmm12",
        "movdqu [rcx + 0xD0], xmm13",
        "movdqu [rcx + 0xE0], xmm14",
        "movdqu [rcx + 0xF0], xmm15",
        "xor eax, eax",
        "ret",
    );
}

#[cfg(not(target_arch = "x86_64"))]
ucrt_abi_fn!(pub hle_crt_intrinsic_setjmp(_buf: *mut u8, _frame: *mut c_void) -> i32 {
    0
});

ucrt_abi_fn!(pub hle_crt_raise(sig: i32) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "raise", HleCallDisposition::Handled);
    if !matches!(
        sig,
        SIG_INT | SIG_ILL | SIG_FPE | SIG_SEGV | SIG_TERM | SIG_BREAK | SIG_ABRT
    ) {
        st.set_errno(EINVAL);
        return -1;
    }

    let handler_addr = if let Some(hooks) = active_hooks() {
        (hooks.take_signal_handler)(sig).unwrap_or(SIG_DFL_VAL)
    } else {
        st.signal_handlers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(sig, SIG_DFL_VAL)
            .unwrap_or(SIG_DFL_VAL)
    };

    if handler_addr == SIG_IGN_VAL {
        return 0;
    }
    if handler_addr >= MIN_VALID_GUEST_PTR {
        // SAFETY: `handler_addr` is a guest function pointer registered via `signal()`.
        let func: GuestSignalHandler = unsafe { std::mem::transmute(handler_addr) };
        unsafe { func(sig) };
        return 0;
    }

    if let Some(hooks) = active_hooks() {
        if matches!(
            sig,
            SIG_INT | SIG_ILL | SIG_FPE | SIG_SEGV | SIG_TERM | SIG_BREAK | SIG_ABRT
        ) {
            (hooks.exit_on_signal)(3);
        }
    }
    0
});

// ---- 9. UCRT Stdio & Console (__stdio_common_vfprintf, __stdio_common_vsprintf, _isatty, _setmode, clearerr) ----

#[inline]
unsafe fn read_va_arg(ap: *const u64, idx: &mut usize) -> u64 {
    if !is_valid_guest_ptr(ap) {
        return 0;
    }
    // SAFETY: Caller passed valid Win64 `va_list` (pointer to 8-byte arg slots).
    let val = unsafe { ptr::read_unaligned(ap.add(*idx)) };
    *idx += 1;
    val
}

const MAX_PRINTF_WIDTH: usize = 65_536;
const MAX_PRINTF_PRECISION: usize = 65_536;
/// Hard upper bound on total formatted bytes emitted by a single UCRT printf call (1 MiB).
pub const MAX_PRINTF_OUTPUT_BYTES: usize = 1024 * 1024;

/// Pure-Rust argument representation for safe `format_ucrt_printf_safe` testing and formatting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafePrintfArg {
    Scalar(u64),
    Str(String),
    WStr(Vec<u16>),
    Null,
}

trait PrintfArgSource {
    fn next_scalar(&mut self) -> u64;
    fn read_narrow_str(&mut self, max_bytes: usize) -> String;
    fn read_wide_str(&mut self, max_units: usize) -> String;
    fn write_written_count(&mut self, count: i32);
}

struct GuestVaListSource {
    ap: *const u64,
    idx: usize,
}

impl PrintfArgSource for GuestVaListSource {
    fn next_scalar(&mut self) -> u64 {
        // SAFETY: `self.ap` was supplied by the Win64 `va_list` caller and `read_va_arg`
        // validates pointer alignment/bounds with `is_valid_guest_ptr`.
        unsafe { read_va_arg(self.ap, &mut self.idx) }
    }

    fn read_narrow_str(&mut self, max_bytes: usize) -> String {
        let p = self.next_scalar() as usize as *const u8;
        if is_valid_guest_ptr(p) {
            let mut raw_bytes = Vec::new();
            for idx in 0..max_bytes {
                // SAFETY: Bounded read until NUL or `max_bytes`.
                let b = unsafe { ptr::read_unaligned(p.add(idx)) };
                if b == 0 {
                    break;
                }
                raw_bytes.push(b);
            }
            String::from_utf8_lossy(&raw_bytes).into_owned()
        } else {
            "(null)".to_owned()
        }
    }

    fn read_wide_str(&mut self, max_units: usize) -> String {
        let p = self.next_scalar() as usize as *const u16;
        if is_valid_guest_ptr(p) {
            let mut units = Vec::new();
            for idx in 0..max_units {
                // SAFETY: Bounded read until NUL or `max_units`.
                let u = unsafe { ptr::read_unaligned(p.add(idx)) };
                if u == 0 {
                    break;
                }
                units.push(u);
            }
            String::from_utf16_lossy(&units)
        } else {
            "(null)".to_owned()
        }
    }

    fn write_written_count(&mut self, count: i32) {
        let ptr_val = self.next_scalar() as usize as *mut i32;
        if is_valid_guest_mut_ptr(ptr_val) {
            // SAFETY: Validated writable guest `int*` pointer for `%n`.
            unsafe { ptr::write_unaligned(ptr_val, count) };
        }
    }
}

struct SafeSliceSource<'a> {
    args: &'a [SafePrintfArg],
    idx: usize,
    written_counts: Vec<i32>,
}

impl<'a> SafeSliceSource<'a> {
    fn next_arg(&mut self) -> Option<&'a SafePrintfArg> {
        let arg = self.args.get(self.idx);
        self.idx += 1;
        arg
    }
}

impl PrintfArgSource for SafeSliceSource<'_> {
    fn next_scalar(&mut self) -> u64 {
        match self.next_arg() {
            Some(SafePrintfArg::Scalar(v)) => *v,
            _ => 0,
        }
    }

    fn read_narrow_str(&mut self, max_bytes: usize) -> String {
        match self.next_arg() {
            Some(SafePrintfArg::Str(s)) => {
                let bytes = s.as_bytes();
                let take = bytes.len().min(max_bytes);
                String::from_utf8_lossy(&bytes[..take]).into_owned()
            }
            Some(SafePrintfArg::WStr(units)) => {
                let take = units.len().min(max_bytes);
                String::from_utf16_lossy(&units[..take])
            }
            _ => "(null)".to_owned(),
        }
    }

    fn read_wide_str(&mut self, max_units: usize) -> String {
        match self.next_arg() {
            Some(SafePrintfArg::WStr(units)) => {
                let take = units.len().min(max_units);
                String::from_utf16_lossy(&units[..take])
            }
            Some(SafePrintfArg::Str(s)) => s.chars().take(max_units).collect(),
            _ => "(null)".to_owned(),
        }
    }

    fn write_written_count(&mut self, count: i32) {
        let _ = self.next_arg();
        self.written_counts.push(count);
    }
}

/// Pads a formatted UCRT printf token up to `width` (clamped to [`MAX_PRINTF_WIDTH`]).
#[must_use]
pub fn pad_formatted(raw: String, width: usize, left_align: bool, zero_pad: bool) -> String {
    let width = width.min(MAX_PRINTF_WIDTH);
    if raw.len() >= width {
        return raw;
    }
    let pad_len = width - raw.len();
    let pad_ch = if zero_pad && !left_align { '0' } else { ' ' };
    let mut out = String::with_capacity(width);
    if left_align {
        out.push_str(&raw);
        for _ in 0..pad_len {
            out.push(' ');
        }
    } else if zero_pad && (raw.starts_with('-') || raw.starts_with('+') || raw.starts_with(' ')) {
        let first = raw.chars().next().unwrap_or(' ');
        out.push(first);
        for _ in 0..pad_len {
            out.push('0');
        }
        out.push_str(&raw[1..]);
    } else if zero_pad && (raw.starts_with("0x") || raw.starts_with("0X")) {
        out.push_str(&raw[..2]);
        for _ in 0..pad_len {
            out.push('0');
        }
        out.push_str(&raw[2..]);
    } else {
        for _ in 0..pad_len {
            out.push(pad_ch);
        }
        out.push_str(&raw);
    }
    out
}

/// Pure-Rust UCRT printf formatter over bounded safe [`SafePrintfArg`] values.
#[must_use]
pub fn format_ucrt_printf_safe(fmt: &str, args: &[SafePrintfArg]) -> String {
    let mut src = SafeSliceSource {
        args,
        idx: 0,
        written_counts: Vec::new(),
    };
    format_ucrt_printf_impl(fmt, &mut src, false)
}

pub(super) unsafe fn format_ucrt_printf(fmt: &str, ap: *const u64) -> String {
    let mut src = GuestVaListSource { ap, idx: 0 };
    format_ucrt_printf_impl(fmt, &mut src, false)
}

pub(super) unsafe fn format_ucrt_wprintf(fmt: &str, ap: *const u64) -> String {
    let mut src = GuestVaListSource { ap, idx: 0 };
    format_ucrt_printf_impl(fmt, &mut src, true)
}

fn format_ucrt_printf_impl<S: PrintfArgSource>(
    fmt: &str,
    src: &mut S,
    wide_default: bool,
) -> String {
    use std::fmt::Write as _;
    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len().saturating_add(32).min(MAX_PRINTF_OUTPUT_BYTES));
    let mut i = 0usize;

    while i < bytes.len() && out.len() < MAX_PRINTF_OUTPUT_BYTES {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push_str(&String::from_utf8_lossy(&bytes[start..i]));
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        let mut left_align = false;
        let mut plus_sign = false;
        let mut space_sign = false;
        let mut alt_form = false;
        let mut zero_pad = false;
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left_align = true,
                b'+' => plus_sign = true,
                b' ' => space_sign = true,
                b'#' => alt_form = true,
                b'0' => zero_pad = true,
                _ => break,
            }
            i += 1;
        }

        let mut width = 0usize;
        if i < bytes.len() && bytes[i] == b'*' {
            let w = src.next_scalar() as i32;
            if w < 0 {
                left_align = true;
                width = (w.unsigned_abs() as usize).min(MAX_PRINTF_WIDTH);
            } else {
                width = (w as usize).min(MAX_PRINTF_WIDTH);
            }
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                width = width
                    .saturating_mul(10)
                    .saturating_add(usize::from(bytes[i] - b'0'))
                    .min(MAX_PRINTF_WIDTH);
                i += 1;
            }
        }

        let mut precision: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                let p = src.next_scalar() as i32;
                precision = if p >= 0 {
                    Some((p as usize).min(MAX_PRINTF_PRECISION))
                } else {
                    None
                };
                i += 1;
            } else {
                let mut p = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add(usize::from(bytes[i] - b'0'))
                        .min(MAX_PRINTF_PRECISION);
                    i += 1;
                }
                precision = Some(p);
            }
        }

        let mut is_64 = false;
        let mut is_long = false;
        let mut is_short = false;
        if bytes.get(i..i + 3) == Some(b"I64") {
            is_64 = true;
            i += 3;
        } else if bytes.get(i..i + 3) == Some(b"I32") {
            i += 3;
        } else {
            let mut l_count = 0usize;
            while i < bytes.len() && matches!(bytes[i], b'l' | b'h' | b'z' | b't' | b'j' | b'I') {
                match bytes[i] {
                    b'l' => {
                        l_count += 1;
                        is_long = true;
                    }
                    b'h' => is_short = true,
                    b'z' | b't' | b'j' | b'I' => is_64 = true,
                    _ => {}
                }
                i += 1;
            }
            if l_count >= 2 {
                is_64 = true;
            }
        }

        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;

        if spec == b'n' {
            src.write_written_count(out.len() as i32);
            continue;
        }

        if matches!(spec, b's' | b'S') {
            let is_wide = if wide_default {
                (spec == b's' && !is_short) || (spec == b'S' && is_long)
            } else {
                (spec == b'S' && !is_short) || (spec == b's' && is_long)
            };
            let max_chars = precision
                .unwrap_or(MAX_PRINTF_PRECISION)
                .min(MAX_PRINTF_PRECISION);
            let mut s = if is_wide {
                src.read_wide_str(max_chars)
            } else {
                src.read_narrow_str(max_chars)
            };
            if let Some(prec) = precision {
                if !is_wide && s.len() > prec && s != "(null)" {
                    let mut cut = prec;
                    while cut > 0 && !s.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    s.truncate(cut);
                }
            }
            out.push_str(&pad_formatted(s, width, left_align, false));
            continue;
        }

        let arg = src.next_scalar();
        match spec {
            b'd' | b'i' => {
                let v = if is_64 {
                    arg as i64
                } else {
                    i64::from(arg as i32)
                };
                let mut s = if v < 0 {
                    format!("{v}")
                } else if plus_sign {
                    format!("+{v}")
                } else if space_sign {
                    format!(" {v}")
                } else {
                    format!("{v}")
                };
                if let Some(prec) = precision {
                    let digits_start = usize::from(s.starts_with(['-', '+', ' ']));
                    let dlen = s.len() - digits_start;
                    if dlen < prec {
                        let mut padded = String::with_capacity(digits_start.saturating_add(prec));
                        padded.push_str(&s[..digits_start]);
                        for _ in 0..(prec - dlen) {
                            padded.push('0');
                        }
                        padded.push_str(&s[digits_start..]);
                        s = padded;
                    }
                }
                out.push_str(&pad_formatted(
                    s,
                    width,
                    left_align,
                    zero_pad && precision.is_none(),
                ));
            }
            b'u' | b'o' | b'x' | b'X' => {
                let v = if is_64 { arg } else { u64::from(arg as u32) };
                let mut s = match spec {
                    b'u' => format!("{v}"),
                    b'o' => {
                        if alt_form && v != 0 {
                            format!("0{v:o}")
                        } else {
                            format!("{v:o}")
                        }
                    }
                    b'x' => {
                        if alt_form && v != 0 {
                            format!("0x{v:x}")
                        } else {
                            format!("{v:x}")
                        }
                    }
                    _ => {
                        if alt_form && v != 0 {
                            format!("0X{v:X}")
                        } else {
                            format!("{v:X}")
                        }
                    }
                };
                if let Some(prec) = precision {
                    let prefix_len = if s.starts_with("0x") || s.starts_with("0X") {
                        2
                    } else {
                        0
                    };
                    let dlen = s.len() - prefix_len;
                    if dlen < prec {
                        let mut padded = String::with_capacity(prefix_len.saturating_add(prec));
                        padded.push_str(&s[..prefix_len]);
                        for _ in 0..(prec - dlen) {
                            padded.push('0');
                        }
                        padded.push_str(&s[prefix_len..]);
                        s = padded;
                    }
                }
                out.push_str(&pad_formatted(
                    s,
                    width,
                    left_align,
                    zero_pad && precision.is_none(),
                ));
            }
            b'p' => {
                let s = format!("{arg:016X}");
                out.push_str(&pad_formatted(s, width, left_align, false));
            }
            b'c' | b'C' => {
                let ch = char::from_u32((arg as u32) & 0xFFFF).unwrap_or('?');
                let s = if spec == b'c' && !is_long {
                    String::from((arg as u8) as char)
                } else {
                    ch.to_string()
                };
                out.push_str(&pad_formatted(s, width, left_align, false));
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let v = f64::from_bits(arg);
                let mut s = String::new();
                if v.is_nan() {
                    s.push_str(if matches!(spec, b'E'..=b'G') {
                        "NAN"
                    } else {
                        "nan"
                    });
                } else if v.is_infinite() {
                    if v.is_sign_negative() {
                        s.push('-');
                    } else if plus_sign {
                        s.push('+');
                    } else if space_sign {
                        s.push(' ');
                    }
                    s.push_str(if matches!(spec, b'E'..=b'G') {
                        "INF"
                    } else {
                        "inf"
                    });
                } else {
                    if v.is_sign_negative() {
                        // Sign included by formatting `v` below unless zero.
                    } else if plus_sign {
                        s.push('+');
                    } else if space_sign {
                        s.push(' ');
                    }
                    let prec = precision.unwrap_or(6).min(1_024);
                    match spec {
                        b'f' | b'F' => {
                            let _ = write!(s, "{v:.prec$}");
                        }
                        b'e' => {
                            let _ = write!(s, "{v:.prec$e}");
                        }
                        b'E' => {
                            let _ = write!(s, "{v:.prec$E}");
                        }
                        _ => {
                            let _ = write!(s, "{v}");
                        }
                    }
                }
                out.push_str(&pad_formatted(s, width, left_align, zero_pad));
            }
            other => {
                out.push('%');
                out.push(other as char);
            }
        }
    }
    if out.len() > MAX_PRINTF_OUTPUT_BYTES {
        let mut cut = MAX_PRINTF_OUTPUT_BYTES;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
    }
    out
}

ucrt_abi_fn!(pub hle_crt_stdio_common_vfprintf(
    _options: u64,
    stream: *mut c_void,
    format: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(
        UCRTBASE_DLL,
        "__stdio_common_vfprintf",
        HleCallDisposition::Handled,
    );
    let Some(fmt) = (unsafe { read_cstr_bounded(format, 65536) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let formatted = unsafe { format_ucrt_printf(&fmt, arglist) };
    let ok = if let Some(hooks) = active_hooks() {
        (hooks.write_crt_stream)(stream, formatted.as_bytes())
    } else {
        std::io::stdout().write_all(formatted.as_bytes()).is_ok()
    };
    if ok {
        formatted.len() as i32
    } else {
        -1
    }
});

ucrt_abi_fn!(pub hle_crt_stdio_common_vsscanf(
    _options: u64,
    buffer: *const u8,
    buffer_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(
        UCRTBASE_DLL,
        "__stdio_common_vsscanf",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(buffer) || !is_valid_guest_ptr(format) {
        st.set_errno(EINVAL);
        return -1;
    }
    let mut arg_idx = 0usize;
    unsafe {
        super::godot_batch4::sscanf_impl(buffer, buffer_count, format, || {
            if !is_valid_guest_ptr(arglist) {
                return None;
            }
            let val = ptr::read_unaligned(arglist.add(arg_idx));
            arg_idx += 1;
            Some(val as usize as *mut c_void)
        })
    }
});

ucrt_abi_fn!(pub hle_crt_stdio_common_vsprintf(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(
        UCRTBASE_DLL,
        "__stdio_common_vsprintf",
        HleCallDisposition::Handled,
    );
    let Some(fmt) = (unsafe { read_cstr_bounded(format, 65536) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let formatted = unsafe { format_ucrt_printf(&fmt, arglist) };
    let bytes = formatted.as_bytes();
    let standard_snprintf = (options & CRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR) != 0;

    if !buffer.is_null() && !is_valid_guest_mut_ptr(buffer) {
        st.set_errno(EINVAL);
        return -1;
    }

    if buffer.is_null() {
        if buffer_count == 0 {
            return bytes.len() as i32;
        }
        st.set_errno(EINVAL);
        return -1;
    }

    if buffer_count == 0 {
        return if standard_snprintf {
            bytes.len() as i32
        } else {
            -1
        };
    }

    let copy_len = bytes.len().min(buffer_count - 1);
    // SAFETY: `buffer` is valid for at least `buffer_count > copy_len` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_len);
        *buffer.add(copy_len) = 0;
    }

    if bytes.len() < buffer_count || standard_snprintf {
        bytes.len() as i32
    } else {
        -1
    }
});

ucrt_abi_fn!(pub hle_crt_isatty(fd: i32) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_isatty", HleCallDisposition::Handled);
    match fd {
        0 => i32::from(std::io::stdin().is_terminal()),
        1 => i32::from(std::io::stdout().is_terminal()),
        2 => i32::from(std::io::stderr().is_terminal()),
        _ => {
            let valid = if let Some(hooks) = active_hooks() {
                (hooks.is_valid_fd)(fd)
            } else {
                fd >= 3
            };
            if !valid {
                st.set_errno(EBADF);
            }
            0
        }
    }
});

ucrt_abi_fn!(pub hle_crt_setmode(fd: i32, mode: i32) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_setmode", HleCallDisposition::Handled);
    let valid_fd = matches!(fd, 0..=2)
        || if let Some(hooks) = active_hooks() {
            (hooks.is_valid_fd)(fd)
        } else {
            fd >= 3
        };
    if !valid_fd {
        st.set_errno(EBADF);
        return -1;
    }
    if !matches!(
        mode,
        O_TEXT_MODE | O_BINARY_MODE | O_WTEXT_MODE | O_U16TEXT_MODE | O_U8TEXT_MODE
    ) {
        st.set_errno(EINVAL);
        return -1;
    }
    let prev = st
        .fd_modes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(fd, mode)
        .unwrap_or(O_TEXT_MODE);
    st.set_errno(0);
    prev
});

ucrt_abi_fn!(pub hle_crt_clearerr(stream: *mut c_void) -> () {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "clearerr", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(stream) {
        st.set_errno(EINVAL);
        return;
    }
    if let Some(hooks) = active_hooks() {
        (hooks.clearerr_stream)(stream);
    }
});

// ---- 10. UCRT String Functions (strspn, wcsnlen) ----

unsafe fn build_delim_table(control_ptr: *const u8) -> [bool; 256] {
    const MAX_DELIM_SCAN: usize = 65_536;
    let mut table = [false; 256];
    let mut idx = 0usize;
    while idx < MAX_DELIM_SCAN {
        // SAFETY: `control_ptr` is NUL-terminated.
        let b = unsafe { *control_ptr.add(idx) };
        if b == 0 {
            break;
        }
        table[usize::from(b)] = true;
        idx += 1;
    }
    table
}

ucrt_abi_fn!(pub hle_crt_strspn(str_ptr: *const u8, control_ptr: *const u8) -> usize {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "strspn", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(str_ptr) || !is_valid_guest_ptr(control_ptr) {
        return 0;
    }
    let table = unsafe { build_delim_table(control_ptr) };
    let mut s_idx = 0usize;
    loop {
        // SAFETY: `str_ptr` is NUL-terminated.
        let b = unsafe { *str_ptr.add(s_idx) };
        if b == 0 || !table[usize::from(b)] {
            return s_idx;
        }
        s_idx += 1;
    }
});

ucrt_abi_fn!(pub hle_crt_strtok(str_ptr: *mut u8, delim_ptr: *const u8) -> *mut u8 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(MSVCRT_DLL, "strtok", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(delim_ptr) {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    }
    let mut cur = if !str_ptr.is_null() {
        if !is_valid_guest_mut_ptr(str_ptr) {
            st.set_errno(EINVAL);
            return ptr::null_mut();
        }
        str_ptr
    } else {
        let saved = TLS_STRTOK_NEXT.with(Cell::get);
        if saved == 0 {
            return ptr::null_mut();
        }
        saved as *mut u8
    };
    let table = unsafe { build_delim_table(delim_ptr) };
    loop {
        // SAFETY: `cur` points within a valid NUL-terminated guest C string.
        let b = unsafe { *cur };
        if b == 0 {
            TLS_STRTOK_NEXT.with(|c| c.set(0));
            return ptr::null_mut();
        }
        if !table[usize::from(b)] {
            break;
        }
        cur = unsafe { cur.add(1) };
    }
    let token_start = cur;
    loop {
        // SAFETY: `cur` advances within the same NUL-terminated buffer.
        let b = unsafe { *cur };
        if b == 0 {
            TLS_STRTOK_NEXT.with(|c| c.set(0));
            return token_start;
        }
        if table[usize::from(b)] {
            unsafe { *cur = 0 };
            TLS_STRTOK_NEXT.with(|c| c.set(unsafe { cur.add(1) } as usize));
            return token_start;
        }
        cur = unsafe { cur.add(1) };
    }
});

ucrt_abi_fn!(pub hle_crt_wcsnlen(str_ptr: *const u16, max_count: usize) -> usize {
    default_os_ext()
        .ucrt_cli_ext
        .record_call(UCRTBASE_DLL, "wcsnlen", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(str_ptr) {
        return 0;
    }
    let mut n = 0usize;
    while n < max_count {
        // SAFETY: Bounded read up to `max_count` or NUL.
        if unsafe { ptr::read_unaligned(str_ptr.add(n)) } == 0 {
            break;
        }
        n += 1;
    }
    n
});

// ---- 11. UCRT Time Functions (__daylight, __timezone, __tzname, _localtime64_s, _mkgmtime64, _mktime64) ----

ucrt_abi_fn!(pub hle_crt_fn_daylight() -> *mut i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "__daylight", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        let p = (hooks.get_daylight_ptr)();
        if !p.is_null() {
            return p;
        }
    }
    ptr::from_ref(&*st.standalone_daylight).cast_mut()
});

ucrt_abi_fn!(pub hle_crt_fn_timezone() -> *mut i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "__timezone", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        let p = (hooks.get_timezone_ptr)();
        if !p.is_null() {
            return p;
        }
    }
    ptr::from_ref(&*st.standalone_timezone).cast_mut()
});

ucrt_abi_fn!(pub hle_crt_fn_tzname() -> *mut *const u8 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "__tzname", HleCallDisposition::Handled);
    if let Some(hooks) = active_hooks() {
        let p = (hooks.get_tzname_ptr)();
        if !p.is_null() {
            return p;
        }
    }
    st.standalone_tzname.as_ptr().cast_mut()
});

pub fn unix_secs_to_utc_tm(secs: i64) -> Option<CrtTm> {
    if !(0..=MAX_TIME64_SECS).contains(&secs) {
        return None;
    }
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let tm_hour = (rem / 3600) as i32;
    let tm_min = ((rem % 3600) / 60) as i32;
    let tm_sec = (rem % 60) as i32;
    let tm_wday = (days + 4).rem_euclid(7) as i32;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    const CUM_DAYS: [i32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let is_leap = (year % 4 == 0) && (year % 100 != 0 || year % 400 == 0);
    let leap_adj = i32::from(is_leap && m > 2);
    let tm_yday = CUM_DAYS[(m - 1) as usize] + leap_adj + (d as i32) - 1;

    Some(CrtTm {
        tm_sec,
        tm_min,
        tm_hour,
        tm_mday: d as i32,
        tm_mon: (m - 1) as i32,
        tm_year: (year - 1900) as i32,
        tm_wday,
        tm_yday,
        tm_isdst: 0,
    })
}

fn days_from_civil(year: i64, month_1_12: i64, day_1_31: i64) -> i64 {
    let y = year - i64::from(month_1_12 <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m_adj = if month_1_12 > 2 {
        month_1_12 - 3
    } else {
        month_1_12 + 9
    };
    let doy = (153 * m_adj + 2) / 5 + day_1_31 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

pub fn normalize_tm_to_unix_secs(tm: &mut CrtTm) -> Option<i64> {
    let total_months = i64::from(tm.tm_year)
        .checked_mul(12)?
        .checked_add(i64::from(tm.tm_mon))?;
    let norm_mon = total_months.rem_euclid(12);
    let norm_year = 1900 + total_months.div_euclid(12);

    let base_days = days_from_civil(norm_year, norm_mon + 1, 1);
    let day_offset = i64::from(tm.tm_mday).checked_sub(1)?;
    let secs = (base_days.checked_add(day_offset)?)
        .checked_mul(86_400)?
        .checked_add(i64::from(tm.tm_hour).checked_mul(3600)?)?
        .checked_add(i64::from(tm.tm_min).checked_mul(60)?)?
        .checked_add(i64::from(tm.tm_sec))?;

    let normalized = unix_secs_to_utc_tm(secs)?;
    *tm = normalized;
    Some(secs)
}

ucrt_abi_fn!(pub hle_crt_localtime64_s(tm_dest: *mut CrtTm, source_time: *const i64) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_localtime64_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(tm_dest) {
        st.set_errno(EINVAL);
        return EINVAL;
    }
    if !is_valid_guest_ptr(source_time) {
        // SAFETY: `tm_dest` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(tm_dest, CrtTm {
            tm_sec: -1,
            tm_min: -1,
            tm_hour: -1,
            tm_mday: -1,
            tm_mon: -1,
            tm_year: -1,
            tm_wday: -1,
            tm_yday: -1,
            tm_isdst: -1,
        }) };
        st.set_errno(EINVAL);
        return EINVAL;
    }
    // SAFETY: `source_time` passed `is_valid_guest_ptr`.
    let secs = unsafe { ptr::read_unaligned(source_time) };
    let Some(tm) = unix_secs_to_utc_tm(secs) else {
        unsafe { ptr::write_unaligned(tm_dest, CrtTm {
            tm_sec: -1,
            tm_min: -1,
            tm_hour: -1,
            tm_mday: -1,
            tm_mon: -1,
            tm_year: -1,
            tm_wday: -1,
            tm_yday: -1,
            tm_isdst: -1,
        }) };
        st.set_errno(EINVAL);
        return EINVAL;
    };
    unsafe { ptr::write_unaligned(tm_dest, tm) };
    st.set_errno(0);
    0
});

ucrt_abi_fn!(pub hle_crt_mkgmtime64(tm_ptr: *mut CrtTm) -> i64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_mkgmtime64", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(tm_ptr) {
        st.set_errno(EINVAL);
        return -1;
    }
    // SAFETY: `tm_ptr` passed `is_valid_guest_mut_ptr`.
    let mut tm = unsafe { ptr::read_unaligned(tm_ptr) };
    let Some(secs) = normalize_tm_to_unix_secs(&mut tm) else {
        st.set_errno(EINVAL);
        return -1;
    };
    unsafe { ptr::write_unaligned(tm_ptr, tm) };
    st.set_errno(0);
    secs
});

ucrt_abi_fn!(pub hle_crt_mktime64(tm_ptr: *mut CrtTm) -> i64 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "_mktime64", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(tm_ptr) {
        st.set_errno(EINVAL);
        return -1;
    }
    // SAFETY: `tm_ptr` passed `is_valid_guest_mut_ptr`.
    let mut tm = unsafe { ptr::read_unaligned(tm_ptr) };
    let Some(secs) = normalize_tm_to_unix_secs(&mut tm) else {
        st.set_errno(EINVAL);
        return -1;
    };
    unsafe { ptr::write_unaligned(tm_ptr, tm) };
    st.set_errno(0);
    secs
});

// ---- 12. UCRT Utility (rand_s) ----

ucrt_abi_fn!(pub hle_crt_rand_s(random_value: *mut u32) -> i32 {
    let st = &default_os_ext().ucrt_cli_ext;
    st.record_call(UCRTBASE_DLL, "rand_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(random_value) {
        st.set_errno(EINVAL);
        return EINVAL;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seq = st.rand_seq.fetch_add(1, Ordering::Relaxed);
    let mut x = TLS_RAND_STATE.with(|cell| {
        let cur = cell.get();
        let next = if cur == 0 {
            nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        } else {
            cur.wrapping_add(0x9E37_79B9_7F4A_7C15) ^ seq
        };
        cell.set(next);
        next
    });
    // SplitMix64 mixing step.
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // SAFETY: `random_value` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(random_value, (x >> 16) as u32) };
    st.set_errno(0);
    0
});

// ---- Classification & Export Dispatch ----

/// Classifies all `ucrt_cli_ext` symbols for `al-hle::resolver::classify_import`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "GetComputerNameExW") => {
            Some(ImportResolution::HleImplemented)
        }
        (NTDLL_DLL, "NtQueryVolumeInformationFile") => Some(ImportResolution::HleImplemented),
        (SHLWAPI_DLL, "PathIsRelativeA") => Some(ImportResolution::HleImplemented),
        (
            UCRTBASE_DLL | MSVCRT_DLL,
            "mbrtowc"
            | "mbsrtowcs"
            | "wcrtomb"
            | "__p__environ"
            | "__p__wenviron"
            | "_fullpath"
            | "_lock_file"
            | "_stat64"
            | "_unlock_file"
            | "_j0"
            | "_j1"
            | "_jn"
            | "_y0"
            | "_y1"
            | "_yn"
            | "acosh"
            | "asinh"
            | "atanh"
            | "erf"
            | "erfc"
            | "expm1"
            | "fdim"
            | "fmax"
            | "fmaxf"
            | "fmin"
            | "fminf"
            | "frexp"
            | "logb"
            | "modf"
            | "nearbyint"
            | "nextafter"
            | "remainder"
            | "tgamma"
            | "__intrinsic_setjmp"
            | "raise"
            | "__stdio_common_vfprintf"
            | "__stdio_common_vsprintf"
            | "__stdio_common_vsscanf"
            | "_isatty"
            | "_setmode"
            | "clearerr"
            | "strspn"
            | "strtok"
            | "wcsnlen"
            | "__daylight"
            | "__timezone"
            | "__tzname"
            | "_localtime64_s"
            | "_mkgmtime64"
            | "_mktime64"
            | "rand_s",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "GetComputerNameExW") => {
            hle_get_computer_name_ex_w as *const () as usize
        }
        (NTDLL_DLL, "NtQueryVolumeInformationFile") => {
            hle_nt_query_volume_information_file as *const () as usize
        }
        (SHLWAPI_DLL, "PathIsRelativeA") => hle_path_is_relative_a as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "mbrtowc") => hle_crt_mbrtowc as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "mbsrtowcs") => hle_crt_mbsrtowcs as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "wcrtomb") => hle_crt_wcrtomb as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__p__environ") => hle_crt_p_environ as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__p__wenviron") => hle_crt_p_wenviron as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_fullpath") => hle_crt_fullpath as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_lock_file") => hle_crt_lock_file as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_stat64") => hle_crt_stat64 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_unlock_file") => hle_crt_unlock_file as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_j0") => hle_crt_j0 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_j1") => hle_crt_j1 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_jn") => hle_crt_jn as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_y0") => hle_crt_y0 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_y1") => hle_crt_y1 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_yn") => hle_crt_yn as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "acosh") => hle_crt_acosh as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "asinh") => hle_crt_asinh as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "atanh") => hle_crt_atanh as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "erf") => hle_crt_erf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "erfc") => hle_crt_erfc as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "expm1") => hle_crt_expm1 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "fdim") => hle_crt_fdim as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "fmax") => hle_crt_fmax as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "fmaxf") => hle_crt_fmaxf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "fmin") => hle_crt_fmin as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "fminf") => hle_crt_fminf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "frexp") => hle_crt_frexp as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "logb") => hle_crt_logb as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "modf") => hle_crt_modf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "nearbyint") => hle_crt_nearbyint as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "nextafter") => hle_crt_ucrt_nextafter as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "remainder") => hle_crt_remainder as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "tgamma") => hle_crt_tgamma as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__intrinsic_setjmp") => {
            hle_crt_intrinsic_setjmp as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "raise") => hle_crt_raise as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__stdio_common_vfprintf") => {
            hle_crt_stdio_common_vfprintf as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "__stdio_common_vsprintf") => {
            hle_crt_stdio_common_vsprintf as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "__stdio_common_vsscanf") => {
            hle_crt_stdio_common_vsscanf as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_isatty") => hle_crt_isatty as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_setmode") => hle_crt_setmode as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "clearerr") => hle_crt_clearerr as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "strspn") => hle_crt_strspn as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "strtok") => hle_crt_strtok as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "wcsnlen") => hle_crt_wcsnlen as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__daylight") => hle_crt_fn_daylight as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__timezone") => hle_crt_fn_timezone as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__tzname") => hle_crt_fn_tzname as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_localtime64_s") => {
            hle_crt_localtime64_s as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_mkgmtime64") => hle_crt_mkgmtime64 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_mktime64") => hle_crt_mktime64 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "rand_s") => hle_crt_rand_s as *const () as usize,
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

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static SIGNAL_HIT: AtomicI32 = AtomicI32::new(0);

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn test_signal_cb(sig: i32) {
        SIGNAL_HIT.store(sig, Ordering::SeqCst);
    }

    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn test_signal_cb(sig: i32) {
        SIGNAL_HIT.store(sig, Ordering::SeqCst);
    }

    #[test]
    fn all_50_ucrt_cli_exports_resolve_and_classify() {
        let cases: &[(&str, &str)] = &[
            ("kernel32.dll", "GetComputerNameExW"),
            ("ntdll.dll", "NtQueryVolumeInformationFile"),
            ("SHLWAPI.dll", "PathIsRelativeA"),
            ("api-ms-win-crt-convert-l1-1-0.dll", "mbrtowc"),
            ("api-ms-win-crt-convert-l1-1-0.dll", "mbsrtowcs"),
            ("api-ms-win-crt-convert-l1-1-0.dll", "wcrtomb"),
            ("api-ms-win-crt-environment-l1-1-0.dll", "__p__environ"),
            ("api-ms-win-crt-environment-l1-1-0.dll", "__p__wenviron"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_fullpath"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_lock_file"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_stat64"),
            ("api-ms-win-crt-filesystem-l1-1-0.dll", "_unlock_file"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_j0"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_j1"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_jn"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_y0"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_y1"),
            ("api-ms-win-crt-math-l1-1-0.dll", "_yn"),
            ("api-ms-win-crt-math-l1-1-0.dll", "acosh"),
            ("api-ms-win-crt-math-l1-1-0.dll", "asinh"),
            ("api-ms-win-crt-math-l1-1-0.dll", "atanh"),
            ("api-ms-win-crt-math-l1-1-0.dll", "erf"),
            ("api-ms-win-crt-math-l1-1-0.dll", "erfc"),
            ("api-ms-win-crt-math-l1-1-0.dll", "expm1"),
            ("api-ms-win-crt-math-l1-1-0.dll", "fdim"),
            ("api-ms-win-crt-math-l1-1-0.dll", "fmax"),
            ("api-ms-win-crt-math-l1-1-0.dll", "fmin"),
            ("api-ms-win-crt-math-l1-1-0.dll", "frexp"),
            ("api-ms-win-crt-math-l1-1-0.dll", "logb"),
            ("api-ms-win-crt-math-l1-1-0.dll", "modf"),
            ("api-ms-win-crt-math-l1-1-0.dll", "nearbyint"),
            ("api-ms-win-crt-math-l1-1-0.dll", "nextafter"),
            ("api-ms-win-crt-math-l1-1-0.dll", "remainder"),
            ("api-ms-win-crt-math-l1-1-0.dll", "tgamma"),
            ("api-ms-win-crt-private-l1-1-0.dll", "__intrinsic_setjmp"),
            ("api-ms-win-crt-runtime-l1-1-0.dll", "raise"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vfprintf"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vsprintf"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "_isatty"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "_setmode"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "clearerr"),
            ("api-ms-win-crt-string-l1-1-0.dll", "strspn"),
            ("api-ms-win-crt-string-l1-1-0.dll", "wcsnlen"),
            ("api-ms-win-crt-time-l1-1-0.dll", "__daylight"),
            ("api-ms-win-crt-time-l1-1-0.dll", "__timezone"),
            ("api-ms-win-crt-time-l1-1-0.dll", "__tzname"),
            ("api-ms-win-crt-time-l1-1-0.dll", "_localtime64_s"),
            ("api-ms-win-crt-time-l1-1-0.dll", "_mkgmtime64"),
            ("api-ms-win-crt-time-l1-1-0.dll", "_mktime64"),
            ("api-ms-win-crt-utility-l1-1-0.dll", "rand_s"),
        ];
        assert_eq!(cases.len(), 50);
        for &(dll, sym) in cases {
            let imp = ImportSymbol::ByName {
                hint: 0,
                name: sym.to_owned(),
            };
            assert_eq!(
                classify_import(dll, &imp),
                ImportResolution::HleImplemented,
                "classify failed for {dll}!{sym}"
            );
            let canonical = al_loader::canonical_module_name(dll);
            assert!(
                lookup_win64_os_export(&canonical, sym).is_some(),
                "lookup_win64_os_export missing {canonical}!{sym}"
            );
        }
    }

    #[test]
    fn computer_name_volume_info_and_path_is_relative() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = TEST_LOCK.lock().unwrap();
        let mut needed = 0u32;
        assert_eq!(
            unsafe { hle_get_computer_name_ex_w(0, ptr::null_mut(), &mut needed) },
            0
        );
        assert_eq!(needed, 13);
        assert_eq!(default_os_ext().ucrt_cli_ext.last_error(), ERROR_MORE_DATA);

        let mut buf = [0u16; 32];
        let mut cap = buf.len() as u32;
        assert_eq!(
            unsafe { hle_get_computer_name_ex_w(1, buf.as_mut_ptr(), &mut cap) },
            1
        );
        assert_eq!(
            String::from_utf16_lossy(&buf[..cap as usize]),
            SANDBOX_COMPUTER_NAME
        );

        let mut iosb = [0u64; 2];
        let mut fs_attr = [0u8; 64];
        let st = unsafe {
            hle_nt_query_volume_information_file(
                0x1001 as *mut c_void,
                &mut iosb,
                fs_attr.as_mut_ptr(),
                fs_attr.len() as u32,
                5,
            )
        };
        assert_eq!(st, NTSTATUS_SUCCESS);
        assert_eq!(iosb[1], 20);
        assert_eq!(u32::from_le_bytes(fs_attr[8..12].try_into().unwrap()), 8);

        assert_eq!(
            unsafe { hle_path_is_relative_a(c"foo/bar.jq".as_ptr().cast()) },
            1
        );
        assert_eq!(
            unsafe { hle_path_is_relative_a(c"C:\\foo.jq".as_ptr().cast()) },
            0
        );
        assert_eq!(
            unsafe { hle_path_is_relative_a(c"/tmp/foo.jq".as_ptr().cast()) },
            0
        );
    }

    #[test]
    fn multibyte_widechar_roundtrip() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut state = 0u64;
        let mut wc = 0u16;
        // UTF-8 'é' = [0xC3, 0xA9]
        assert_eq!(
            unsafe { hle_crt_mbrtowc(&mut wc, [0xC3u8].as_ptr(), 1, &mut state) },
            (-2isize) as usize
        );
        assert_eq!(
            unsafe { hle_crt_mbrtowc(&mut wc, [0xA9u8].as_ptr(), 1, &mut state) },
            1
        );
        assert_eq!(wc, 0x00E9);

        let utf8_src = b"hi \xE2\x82\xAC!\0";
        let mut p_src = utf8_src.as_ptr();
        let mut wide = [0u16; 16];
        let count = unsafe { hle_crt_mbsrtowcs(wide.as_mut_ptr(), &mut p_src, 16, &mut state) };
        assert_eq!(count, 5);
        assert!(p_src.is_null());
        assert_eq!(
            &wide[..6],
            &[
                b'h' as u16,
                b'i' as u16,
                b' ' as u16,
                0x20AC,
                b'!' as u16,
                0
            ]
        );

        let mut out_mb = [0u8; 8];
        let n = unsafe { hle_crt_wcrtomb(out_mb.as_mut_ptr(), 0x20AC, &mut state) };
        assert_eq!(n, 3);
        assert_eq!(&out_mb[..3], &[0xE2, 0x82, 0xAC]);
    }

    #[test]
    fn bessel_and_math_accuracy() {
        let _g = TEST_LOCK.lock().unwrap();
        assert!((unsafe { hle_crt_j0(0.0) } - 1.0).abs() < 1e-15);
        assert!((unsafe { hle_crt_j0(2.404825557695773) }).abs() < 1e-13);
        assert!((unsafe { hle_crt_j0(20.0) } - 0.16702466434058315).abs() < 1e-12);
        assert!((unsafe { hle_crt_j1(1.0) } - 0.44005058574493355).abs() < 1e-14);
        assert!((unsafe { hle_crt_j1(20.0) } - 0.06683312417585004).abs() < 1e-12);
        assert!((unsafe { hle_crt_jn(3, 5.0) } - 0.364831230613667).abs() < 1e-12);
        assert!((unsafe { hle_crt_jn(3, 20.0) } - (-0.09890139456044966)).abs() < 1e-12);
        assert!((unsafe { hle_crt_y0(1.0) } - 0.08825696421567698).abs() < 1e-13);
        assert!((unsafe { hle_crt_y0(20.0) } - 0.06264059680938382).abs() < 1e-12);
        assert!((unsafe { hle_crt_y1(1.0) } - (-0.7812128213002887)).abs() < 1e-13);
        assert!((unsafe { hle_crt_yn(2, 2.0) } - (-0.6174081041906827)).abs() < 1e-12);
        assert!(unsafe { hle_crt_y0(0.0) }.is_infinite() && unsafe { hle_crt_y0(0.0) } < 0.0);
        assert!(unsafe { hle_crt_y0(-1.0) }.is_nan());

        assert!((unsafe { hle_crt_erf(1.0) } - 0.8427007929497149).abs() < 1e-12);
        assert!((unsafe { hle_crt_erfc(2.0) } - 0.004677734981047266).abs() < 1e-12);
        assert!((unsafe { hle_crt_tgamma(5.0) } - 24.0).abs() < 1e-12);
        assert!((unsafe { hle_crt_tgamma(0.5) } - core::f64::consts::PI.sqrt()).abs() < 1e-12);

        let mut exp_val = 0i32;
        let mant = unsafe { hle_crt_frexp(12.0, &mut exp_val) };
        assert_eq!(mant, 0.75);
        assert_eq!(exp_val, 4);
        assert_eq!(unsafe { hle_crt_logb(8.0) }, 3.0);
        let mut ipart = 0.0f64;
        assert!((unsafe { hle_crt_modf(-3.25, &mut ipart) } - (-0.25)).abs() < 1e-15);
        assert_eq!(ipart, -3.0);
        assert_eq!(unsafe { hle_crt_nearbyint(2.5) }, 2.0);
        assert_eq!(unsafe { hle_crt_remainder(5.5, 2.0) }, -0.5);
        assert_eq!(
            unsafe { hle_crt_ucrt_nextafter(1.0, 2.0) },
            1.0 + f64::EPSILON
        );
    }

    #[test]
    fn stdio_common_printf_fullpath_stat_time_and_signal() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = TEST_LOCK.lock().unwrap();
        struct SignalHandlerGuard;
        impl Drop for SignalHandlerGuard {
            fn drop(&mut self) {
                default_os_ext()
                    .ucrt_cli_ext
                    .signal_handlers
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&SIG_INT);
            }
        }
        let _sig_guard = SignalHandlerGuard;
        let mut out = [0u8; 64];
        let args = [3u64, c"abcdef".as_ptr() as u64, 42u64];
        let n = unsafe {
            hle_crt_stdio_common_vsprintf(
                CRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR,
                out.as_mut_ptr(),
                out.len(),
                c"%.*s:%04d".as_ptr().cast(),
                ptr::null_mut(),
                args.as_ptr(),
            )
        };
        assert_eq!(n, 8);
        assert_eq!(&out[..8], b"abc:0042");

        let mut buf = [0u8; 128];
        let fp = unsafe {
            hle_crt_fullpath(
                buf.as_mut_ptr(),
                c"sub/../ok.json".as_ptr().cast(),
                buf.len(),
            )
        };
        assert_eq!(fp, buf.as_mut_ptr());
        assert_eq!(
            unsafe { read_cstr_bounded(buf.as_ptr(), 128) }.as_deref(),
            Some("T:\\ok.json")
        );

        let mut dummy_stream = 0u64;
        let stream_ptr = ptr::from_mut(&mut dummy_stream).cast::<c_void>();
        unsafe {
            hle_crt_lock_file(stream_ptr);
            hle_crt_lock_file(stream_ptr);
            hle_crt_unlock_file(stream_ptr);
            hle_crt_unlock_file(stream_ptr);
        }

        assert_eq!(
            unsafe { hle_crt_strspn(c"123abc".as_ptr().cast(), c"0123456789".as_ptr().cast()) },
            3
        );
        let wide_hi = [b'A' as u16, b'B' as u16, 0];
        assert_eq!(unsafe { hle_crt_wcsnlen(wide_hi.as_ptr(), 10) }, 2);
        assert_eq!(unsafe { hle_crt_wcsnlen(wide_hi.as_ptr(), 1) }, 1);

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
        assert_eq!(unsafe { hle_crt_localtime64_s(&mut tm, &ts) }, 0);
        assert_eq!(unsafe { hle_crt_mkgmtime64(&mut tm) }, ts);
        assert_eq!(unsafe { hle_crt_mktime64(&mut tm) }, ts);

        let mut r = 0u32;
        assert_eq!(unsafe { hle_crt_rand_s(&mut r) }, 0);

        SIGNAL_HIT.store(0, Ordering::SeqCst);
        default_os_ext()
            .ucrt_cli_ext
            .signal_handlers
            .lock()
            .unwrap()
            .insert(SIG_INT, test_signal_cb as *const () as usize);
        assert_eq!(unsafe { hle_crt_raise(SIG_INT) }, 0);
        assert_eq!(SIGNAL_HIT.load(Ordering::SeqCst), SIG_INT);
    }

    #[test]
    fn fmaxf_fminf_strtok_and_vsscanf_work() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe {
            assert_eq!(hle_crt_fmaxf(1.5, 3.25), 3.25);
            assert_eq!(hle_crt_fmaxf(f32::NAN, 2.0), 2.0);
            assert_eq!(hle_crt_fminf(1.5, 3.25), 1.5);
            assert_eq!(hle_crt_fminf(f32::NAN, 2.0), 2.0);

            let mut buf = *b"alpha,beta,,gamma\0";
            let t1 = hle_crt_strtok(buf.as_mut_ptr(), c",".as_ptr().cast());
            assert_eq!(read_cstr_bounded(t1, 16).as_deref(), Some("alpha"));
            let t2 = hle_crt_strtok(ptr::null_mut(), c",".as_ptr().cast());
            assert_eq!(read_cstr_bounded(t2, 16).as_deref(), Some("beta"));
            let t3 = hle_crt_strtok(ptr::null_mut(), c",".as_ptr().cast());
            assert_eq!(read_cstr_bounded(t3, 16).as_deref(), Some("gamma"));
            assert!(hle_crt_strtok(ptr::null_mut(), c",".as_ptr().cast()).is_null());

            let mut maj = 0i32;
            let mut min = 0i32;
            let args = [&raw mut maj as usize as u64, &raw mut min as usize as u64];
            let matched = hle_crt_stdio_common_vsscanf(
                0,
                c"3.5".as_ptr().cast(),
                usize::MAX,
                c"%d.%d".as_ptr().cast(),
                ptr::null_mut(),
                args.as_ptr(),
            );
            assert_eq!(matched, 2);
            assert_eq!((maj, min), (3, 5));
        }
    }

    #[test]
    fn merge_environ_entries_dedups_and_preserves_base_precedence() {
        let base = vec![
            "PATH=C:\\Windows\\System32".to_owned(),
            "USERPROFILE=C:\\Users\\AnotherLayer".to_owned(),
            "EMPTY_IGNORED".to_owned(),
            "=BAD".to_owned(),
        ];
        let host = vec![
            ("path".to_owned(), "/usr/bin".to_owned()),
            ("AL_TCC_TEST".to_owned(), "jit_ok_660".to_owned()),
            ("al_tcc_test".to_owned(), "dup_ignored".to_owned()),
            ("BAD=KEY".to_owned(), "x".to_owned()),
            ("NUL_VAL".to_owned(), "a\0b".to_owned()),
        ];
        let merged = merge_environ_entries(&base, &host);
        assert_eq!(
            merged,
            vec![
                "PATH=C:\\Windows\\System32".to_owned(),
                "USERPROFILE=C:\\Users\\AnotherLayer".to_owned(),
                "AL_TCC_TEST=jit_ok_660".to_owned(),
            ]
        );
    }
}
