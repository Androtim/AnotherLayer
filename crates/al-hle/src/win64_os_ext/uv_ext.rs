//! Sandboxed pure-Rust Win64 HLE extensions closing remaining `ntdll`,
//! `advapi32` credential, `kernel32`, `user32`, and `ws2_32` imports for
//! `uv.exe` standalone Linux execution.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! keyring/username/hostname reads, and zero GPU/Vulkan dependencies.

use super::{
    default_os_ext, read_wstr_bounded, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, NTSTATUS_INVALID_HANDLE,
    NTSTATUS_INVALID_PARAMETER, NTSTATUS_NOT_SUPPORTED, NTSTATUS_SUCCESS, NTSTATUS_UNSUCCESSFUL,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use crate::winsock_sandbox::{
    SandboxSockAddr, WinsockSandbox, AF_INET, AF_INET6, FIONBIO, FIONREAD, SOCKET_ERROR, WSAEINVAL,
    WSAENOTSOCK, WSAEWOULDBLOCK, WSA_SUCCESS,
};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const NTDLL_DLL: &str = "ntdll.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const USER32_DLL: &str = "user32.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const UV_HANDLE_BASE: usize = 0xC400_0001;

const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_LOCK_VIOLATION: u32 = 33;
const ERROR_FILE_EXISTS: u32 = 80;
const ERROR_NOT_LOCKED: u32 = 158;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_BAD_EXE_FORMAT: u32 = 193;
const ERROR_NOT_FOUND: u32 = 1168;

const STATUS_INFO_LENGTH_MISMATCH_NT: i32 = 0xC000_0004u32 as i32;
const STATUS_ACCESS_DENIED_NT: i32 = 0xC000_0022u32 as i32;
const STATUS_OBJECT_NAME_NOT_FOUND_NT: i32 = 0xC000_0034u32 as i32;
const STATUS_OBJECT_NAME_COLLISION_NT: i32 = 0xC000_0035u32 as i32;
const STATUS_OBJECT_PATH_NOT_FOUND_NT: i32 = 0xC000_003Au32 as i32;
const STATUS_FILE_IS_A_DIRECTORY_NT: i32 = 0xC000_00BAu32 as i32;
const STATUS_DIRECTORY_NOT_EMPTY_NT: i32 = 0xC000_0101u32 as i32;
const STATUS_NOT_A_DIRECTORY_NT: i32 = 0xC000_0103u32 as i32;
const STATUS_NOT_A_REPARSE_POINT_NT: i32 = 0xC000_0275u32 as i32;

const FILE_RENAME_INFORMATION_CLASS: u32 = 10;
const FILE_DISPOSITION_INFORMATION_CLASS: u32 = 13;
const FILE_DISPOSITION_INFORMATION_EX_CLASS: u32 = 64;
const FILE_RENAME_INFORMATION_EX_CLASS: u32 = 65;

const FILE_RENAME_REPLACE_IF_EXISTS: u32 = 0x0000_0001;
const FILE_DISPOSITION_DELETE: u32 = 0x0000_0001;

const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;

const FILE_OPENED_INFO: usize = 1;
const FILE_CREATED_INFO: usize = 2;
const FILE_OVERWRITTEN_INFO: usize = 3;

const FSCTL_GET_REPARSE_POINT: u32 = 0x0009_00A8;
const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;

const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
const LOCKFILE_VALID_MASK: u32 = LOCKFILE_FAIL_IMMEDIATELY | LOCKFILE_EXCLUSIVE_LOCK;

const FILE_SKIP_COMPLETION_PORT_ON_SUCCESS: u8 = 0x01;
const FILE_SKIP_SET_EVENT_ON_HANDLE: u8 = 0x02;
const FILE_COMPLETION_VALID_MASK: u8 =
    FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE;

const SCS_32BIT_BINARY: u32 = 0;
const SCS_64BIT_BINARY: u32 = 6;

const WSAEFAULT: i32 = 10014;
const WSAEOPNOTSUPP: i32 = 10045;
const ERROR_IO_PENDING: u32 = 997;
const STATUS_PENDING_NT: u64 = 0x0000_0103;
const STATUS_CANCELLED_NT: u64 = 0xC000_0120;
const SIO_BSP_HANDLE: u32 = 0x4800_001B;
const SIO_BSP_HANDLE_SELECT: u32 = 0x4800_001C;
const SIO_BSP_HANDLE_POLL: u32 = 0x4800_001D;
const SIO_BASE_HANDLE: u32 = 0x4800_0022;
const SIO_GET_EXTENSION_FUNCTION_POINTER: u32 = 0xC800_0006;
const SIO_KEEPALIVE_VALS: u32 = 0x9800_0004;
const SIO_UDP_CONNRESET: u32 = 0x9800_000C;
const SIO_UDP_NETRESET: u32 = 0x9800_000F;
const SIO_TCP_INITIAL_RTO: u32 = 0x9800_0011;

// Standard MSWSock.h extension function GUIDs (little-endian wire format).
const WSAID_ACCEPTEX: [u8; 16] = [
    0xf1, 0x7d, 0x36, 0xb5, 0xac, 0xcb, 0xcf, 0x11, 0x95, 0xca, 0x00, 0x80, 0x5f, 0x48, 0xa1, 0x92,
];
const WSAID_CONNECTEX: [u8; 16] = [
    0xb9, 0x07, 0xa2, 0x25, 0xf3, 0xdd, 0x60, 0x46, 0x8e, 0xe9, 0x76, 0xe5, 0x8c, 0x74, 0x06, 0x3e,
];
const WSAID_GETACCEPTEXSOCKADDRS: [u8; 16] = [
    0xf2, 0x7d, 0x36, 0xb5, 0xac, 0xcb, 0xcf, 0x11, 0x95, 0xca, 0x00, 0x80, 0x5f, 0x48, 0xa1, 0x92,
];
const WSAID_DISCONNECTEX: [u8; 16] = [
    0x11, 0x2e, 0xda, 0x7f, 0x30, 0x86, 0x6f, 0x43, 0xa0, 0x31, 0xf5, 0x36, 0xa6, 0xee, 0xc1, 0x57,
];

const SOL_SOCKET: i32 = 0xFFFF;
const SO_TYPE: i32 = 0x1008;

#[cfg(target_arch = "x86_64")]
macro_rules! uv_abi_fn {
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
macro_rules! uv_abi_fn {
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

/// Runtime hooks bridging `uv_ext` to an active `al-runtime` guest process.
#[derive(Clone, Copy)]
pub struct UvExtRuntimeHooks {
    pub resolve_host_path: fn(&str) -> Option<PathBuf>,
    pub open_file_handle: fn(&str, u32, u32) -> Result<usize, u32>,
    pub open_afd_handle: fn() -> Result<usize, u32>,
    pub is_known_file_handle: fn(usize) -> bool,
    pub file_lock_key: fn(usize) -> Option<String>,
    pub cancel_io_ex: fn(usize, *const c_void) -> Result<(), u32>,
    pub send_message_w: fn(*mut c_void, u32, u64, i64) -> isize,
    pub set_last_error: fn(u32),
    pub post_iocp_completion: fn(usize, *mut c_void, u64, u32),
}

static RUNTIME_HOOKS: AtomicPtr<UvExtRuntimeHooks> = AtomicPtr::new(ptr::null_mut());

/// Installs or clears active runtime hooks for `uv_ext`.
pub fn set_runtime_hooks(hooks: Option<&'static UvExtRuntimeHooks>) {
    let ptr = hooks.map_or(ptr::null_mut(), |h| ptr::from_ref(h).cast_mut());
    RUNTIME_HOOKS.store(ptr, Ordering::Release);
}

#[inline]
fn active_hooks() -> Option<&'static UvExtRuntimeHooks> {
    let ptr = RUNTIME_HOOKS.load(Ordering::Acquire);
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Installed via `set_runtime_hooks` from a `'static` table.
        Some(unsafe { &*ptr })
    }
}

/// Win64 `UNICODE_STRING` (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct UnicodeString {
    pub length: u16,
    pub maximum_length: u16,
    pub buffer: *const u16,
}

const _: () = assert!(size_of::<UnicodeString>() == 16);

/// Win64 `OBJECT_ATTRIBUTES` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ObjectAttributes {
    pub length: u32,
    pub root_directory: usize,
    pub object_name: *const UnicodeString,
    pub attributes: u32,
    pub security_descriptor: usize,
    pub security_quality_of_service: usize,
}

const _: () = assert!(size_of::<ObjectAttributes>() == 48);

/// Win64 `IO_STATUS_BLOCK` (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoStatusBlock {
    pub status: usize,
    pub information: usize,
}

const _: () = assert!(size_of::<IoStatusBlock>() == 16);

/// Win64 `OVERLAPPED` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Overlapped {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: u32,
    pub offset_high: u32,
    pub h_event: usize,
}

const _: () = assert!(size_of::<Overlapped>() == 32);

/// Win64 `WSABUF` (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WsaBuf {
    pub len: u32,
    pub buf: *mut u8,
}

const _: () = assert!(size_of::<WsaBuf>() == 16);

/// Win64 `CREDENTIAL_ATTRIBUTEW` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CredentialAttributeW {
    pub keyword: *mut u16,
    pub flags: u32,
    pub value_size: u32,
    pub value: *mut u8,
}

const _: () = assert!(size_of::<CredentialAttributeW>() == 24);

/// Win64 `CREDENTIALW` (`80` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CredentialW {
    pub flags: u32,
    pub cred_type: u32,
    pub target_name: *mut u16,
    pub comment: *mut u16,
    pub last_written: u64,
    pub credential_blob_size: u32,
    pub credential_blob: *mut u8,
    pub persist: u32,
    pub attribute_count: u32,
    pub attributes: *mut CredentialAttributeW,
    pub target_alias: *mut u16,
    pub user_name: *mut u16,
}

const _: () = assert!(size_of::<CredentialW>() == 80);

#[derive(Debug, Clone)]
struct StoredCredAttr {
    keyword: String,
    flags: u32,
    value: Vec<u8>,
}

#[derive(Debug, Clone)]
struct StoredCredential {
    flags: u32,
    cred_type: u32,
    target_name: String,
    comment: Option<String>,
    last_written: u64,
    blob: Vec<u8>,
    persist: u32,
    attributes: Vec<StoredCredAttr>,
    target_alias: Option<String>,
    user_name: Option<String>,
}

#[derive(Debug)]
struct OwnedAlloc {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: Tracked allocations are owned exclusively by `UvExtState` under a `Mutex`
// and freed by `CredFree` or when the state resets/drops.
unsafe impl Send for OwnedAlloc {}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileLockRange {
    handle: usize,
    file_key: Option<String>,
    start: u64,
    end: u64,
    exclusive: bool,
}

#[derive(Debug)]
enum FallbackHandle {
    File(#[allow(dead_code)] Option<File>, PathBuf),
    Dir(PathBuf),
    Afd,
    Cng,
}

const IOCTL_KSEC_RNG: u32 = 0x0039_0004;
const IOCTL_KSEC_RANDOM_FILL_BUFFER: u32 = 0x0039_0008;

#[derive(Debug, Clone)]
struct PendingAcceptEx {
    listen_sock: u64,
    accept_sock: u64,
    output_buffer: usize,
    recv_data_len: u32,
    local_addr_len: u32,
    remote_addr_len: u32,
    overlapped: usize,
}

#[derive(Debug, Clone)]
struct PendingWsaRecv {
    sock: u64,
    bufs: Vec<(usize, usize)>,
    overlapped: usize,
}

/// Stateful sandboxed HLE store for `uv_ext`.
#[derive(Debug)]
pub struct UvExtState {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_winsock: RwLock<Option<Arc<WinsockSandbox>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    fallback_winsock: WinsockSandbox,
    credentials: Mutex<BTreeMap<(String, u32), StoredCredential>>,
    cred_allocs: Mutex<BTreeMap<usize, OwnedAlloc>>,
    next_handle: AtomicUsize,
    fallback_handles: Mutex<BTreeMap<usize, FallbackHandle>>,
    afd_handles: Mutex<BTreeSet<usize>>,
    completion_modes: Mutex<BTreeMap<usize, u8>>,
    file_locks: Mutex<Vec<FileLockRange>>,
    pending_accepts: Mutex<Vec<PendingAcceptEx>>,
    pending_recvs: Mutex<Vec<PendingWsaRecv>>,
}

impl Default for UvExtState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for UvExtState {
    fn drop(&mut self) {
        self.clear_cred_allocs();
    }
}

impl UvExtState {
    /// Creates an isolated `UvExtState`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            attached_winsock: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
            fallback_winsock: WinsockSandbox::new(),
            credentials: Mutex::new(BTreeMap::new()),
            cred_allocs: Mutex::new(BTreeMap::new()),
            next_handle: AtomicUsize::new(UV_HANDLE_BASE),
            fallback_handles: Mutex::new(BTreeMap::new()),
            afd_handles: Mutex::new(BTreeSet::new()),
            completion_modes: Mutex::new(BTreeMap::new()),
            file_locks: Mutex::new(Vec::new()),
            pending_accepts: Mutex::new(Vec::new()),
            pending_recvs: Mutex::new(Vec::new()),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional [`VfsRouter`] for sandboxed path resolution.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional [`WinsockSandbox`] for `WSAIoctl` / `WSASend`.
    pub fn attach_winsock(&self, winsock: Arc<WinsockSandbox>) {
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(winsock);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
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
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets transient credentials, handles, file locks, and allocations.
    pub fn reset(&self) {
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
        self.credentials
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.fallback_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.afd_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.completion_modes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.file_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.pending_accepts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.pending_recvs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.clear_cred_allocs();
    }

    /// Returns the most recent Win32 error recorded by this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Registers a synthetic or fallback handle for unit testing.
    pub fn register_fallback_handle(&self, handle: usize) {
        self.fallback_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, FallbackHandle::Afd);
    }

    fn clear_cred_allocs(&self) {
        let mut allocs = self
            .cred_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (_, item) in std::mem::take(&mut *allocs) {
            // SAFETY: Allocated with `alloc_zeroed(item.layout)`.
            unsafe { dealloc(item.ptr, item.layout) };
        }
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(hooks) = active_hooks() {
            (hooks.set_last_error)(err);
        } else if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(err);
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
        }
    }

    fn recorder_clone(&self) -> FlightRecorder {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            return (**rec).clone();
        }
        FlightRecorder::new(ProvenanceMetadata::new(
            "uv-ext",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    /// Allocates a synthetic handle representing `\Device\CNG` or `\Device\KsecDD`.
    pub fn open_cng_handle(&self) -> usize {
        let h = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.fallback_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, FallbackHandle::Cng);
        h
    }

    fn is_cng_handle(&self, h: usize) -> bool {
        matches!(
            self.fallback_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h),
            Some(FallbackHandle::Cng)
        )
    }

    fn is_known_handle(&self, h: usize) -> bool {
        if h == 0 || h == INVALID_HANDLE_VAL {
            return false;
        }
        if let Some(hooks) = active_hooks() {
            if (hooks.is_known_file_handle)(h) {
                return true;
            }
        }
        if self
            .afd_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&h)
        {
            return true;
        }
        self.fallback_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h)
    }

    fn resolve_sandbox_path(&self, raw: &str) -> Result<PathBuf, u32> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(ERROR_INVALID_PARAMETER);
        }
        if let Some(hooks) = active_hooks() {
            if let Some(p) = (hooks.resolve_host_path)(trimmed) {
                return Ok(p);
            }
        }
        let vfs = self
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let Some(vfs) = vfs else {
            return Err(ERROR_ACCESS_DENIED);
        };
        let stripped = strip_nt_or_dos_prefix(trimmed);
        vfs.resolve_guest_path(stripped)
            .map(|(_, host)| host)
            .map_err(|_| ERROR_ACCESS_DENIED)
    }

    pub(super) fn resolve_handle_host_path(&self, handle: usize) -> Option<PathBuf> {
        active_hooks()
            .and_then(|hooks| (hooks.file_lock_key)(handle))
            .map(PathBuf::from)
            .or_else(|| {
                self.fallback_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&handle)
                    .and_then(|fh| match fh {
                        FallbackHandle::File(_, path) | FallbackHandle::Dir(path) => {
                            Some(path.clone())
                        }
                        FallbackHandle::Afd | FallbackHandle::Cng => None,
                    })
            })
    }
}

fn has_parent_traversal(raw_name: &str) -> bool {
    raw_name.replace('\\', "/").split('/').any(|seg| {
        let trimmed = seg.trim_end_matches(' ');
        trimmed == ".." || (trimmed.contains("..") && trimmed.trim_matches('.').is_empty())
    })
}

pub(super) fn io_err_to_ntstatus(err: &std::io::Error, path: &Path) -> i32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => {
            if path.parent().is_some_and(|p| !p.exists()) {
                STATUS_OBJECT_PATH_NOT_FOUND_NT
            } else {
                STATUS_OBJECT_NAME_NOT_FOUND_NT
            }
        }
        std::io::ErrorKind::PermissionDenied => STATUS_ACCESS_DENIED_NT,
        std::io::ErrorKind::AlreadyExists => STATUS_OBJECT_NAME_COLLISION_NT,
        std::io::ErrorKind::InvalidInput => NTSTATUS_INVALID_PARAMETER,
        _ => match err.raw_os_error() {
            Some(20) => STATUS_NOT_A_DIRECTORY_NT,     // ENOTDIR
            Some(21) => STATUS_FILE_IS_A_DIRECTORY_NT, // EISDIR
            Some(39) => STATUS_DIRECTORY_NOT_EMPTY_NT, // ENOTEMPTY
            _ => STATUS_ACCESS_DENIED_NT,
        },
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

pub(super) fn resolve_relative_under_dir(base_dir: &Path, raw_name: &str) -> Result<PathBuf, i32> {
    if raw_name.contains('\0') {
        return Err(NTSTATUS_INVALID_PARAMETER);
    }
    let normalized = raw_name.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(STATUS_ACCESS_DENIED_NT);
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(STATUS_ACCESS_DENIED_NT);
    }
    let mut out = base_dir.to_path_buf();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        let seg_trimmed = seg.trim_end_matches(' ');
        if seg_trimmed == ".."
            || (seg_trimmed.contains("..") && seg_trimmed.trim_matches('.').is_empty())
        {
            return Err(STATUS_ACCESS_DENIED_NT);
        }
        out.push(seg);
    }
    Ok(out)
}

pub(super) fn strip_nt_or_dos_prefix(raw: &str) -> &str {
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with(r"\??\") || lower.starts_with(r"\\?\") || lower.starts_with(r"\\.\") {
        let rest = &raw[4..];
        let rest_lower = rest.to_ascii_lowercase();
        if rest_lower.starts_with("unc\\") {
            return &rest[4..];
        }
        return rest;
    }
    if lower.starts_with(r"\dosdevices\") {
        return &raw[12..];
    }
    raw
}

pub(super) fn win32_err_to_ntstatus(err: u32) -> i32 {
    match err {
        ERROR_SUCCESS => NTSTATUS_SUCCESS,
        ERROR_FILE_NOT_FOUND => STATUS_OBJECT_NAME_NOT_FOUND_NT,
        ERROR_PATH_NOT_FOUND => STATUS_OBJECT_PATH_NOT_FOUND_NT,
        ERROR_ACCESS_DENIED => STATUS_ACCESS_DENIED_NT,
        ERROR_INVALID_HANDLE => NTSTATUS_INVALID_HANDLE,
        ERROR_INVALID_PARAMETER => NTSTATUS_INVALID_PARAMETER,
        ERROR_FILE_EXISTS | ERROR_ALREADY_EXISTS => STATUS_OBJECT_NAME_COLLISION_NT,
        _ => NTSTATUS_UNSUCCESSFUL,
    }
}

fn io_err_to_win32(err: &std::io::Error) -> u32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        std::io::ErrorKind::InvalidInput => ERROR_INVALID_PARAMETER,
        _ => ERROR_ACCESS_DENIED,
    }
}

fn nt_disp_to_win32(nt_disp: u32) -> Option<(u32, usize)> {
    match nt_disp {
        0 => Some((2, FILE_OVERWRITTEN_INFO)), // FILE_SUPERSEDE -> CREATE_ALWAYS
        1 => Some((3, FILE_OPENED_INFO)),      // FILE_OPEN -> OPEN_EXISTING
        2 => Some((1, FILE_CREATED_INFO)),     // FILE_CREATE -> CREATE_NEW
        3 => Some((4, FILE_OPENED_INFO)),      // FILE_OPEN_IF -> OPEN_ALWAYS
        4 => Some((5, FILE_OVERWRITTEN_INFO)), // FILE_OVERWRITE -> TRUNCATE_EXISTING
        5 => Some((2, FILE_OVERWRITTEN_INFO)), // FILE_OVERWRITE_IF -> CREATE_ALWAYS
        _ => None,
    }
}

pub(super) unsafe fn read_unicode_string(us_ptr: *const UnicodeString) -> Option<String> {
    if !is_valid_guest_ptr(us_ptr) {
        return None;
    }
    // SAFETY: Validated non-null aligned/unaligned readable `UNICODE_STRING`.
    let us = unsafe { ptr::read_unaligned(us_ptr) };
    if us.length == 0 {
        return Some(String::new());
    }
    if us.length % 2 != 0 || !is_valid_guest_ptr(us.buffer) {
        return None;
    }
    let count = (us.length / 2) as usize;
    if count > 32768 {
        return None;
    }
    // SAFETY: `us.buffer` is valid for `count` `u16` code units per NT contract.
    let slice = unsafe { std::slice::from_raw_parts(us.buffer, count) };
    Some(String::from_utf16_lossy(slice))
}

pub(super) unsafe fn write_io_status_block(iosb: *mut IoStatusBlock, status: i32, info: usize) {
    if is_valid_guest_mut_ptr(iosb) {
        // SAFETY: Validated writable `IO_STATUS_BLOCK`.
        unsafe {
            ptr::write_unaligned(
                iosb,
                IoStatusBlock {
                    status: status as isize as usize,
                    information: info,
                },
            );
        }
    }
}

// ---- 1. ntdll.dll (3 symbols) ----

uv_abi_fn!(pub hle_nt_create_file(
    file_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *const ObjectAttributes,
    io_status_block: *mut IoStatusBlock,
    _allocation_size: *const i64,
    _file_attributes: u32,
    _share_access: u32,
    create_disposition: u32,
    create_options: u32,
    _ea_buffer: *const c_void,
    _ea_length: u32,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(NTDLL_DLL, "NtCreateFile", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(file_handle)
        || !is_valid_guest_ptr(object_attributes)
        || !is_valid_guest_mut_ptr(io_status_block)
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(file_handle, ptr::null_mut()) };

    let oa = unsafe { ptr::read_unaligned(object_attributes) };
    if oa.length < size_of::<ObjectAttributes>() as u32 {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_PARAMETER, 0) };
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(raw_name) = (unsafe { read_unicode_string(oa.object_name) }) else {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_PARAMETER, 0) };
        return NTSTATUS_INVALID_PARAMETER;
    };
    let Some((win32_disp, default_info)) = nt_disp_to_win32(create_disposition) else {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_PARAMETER, 0) };
        return NTSTATUS_INVALID_PARAMETER;
    };

    let mut rel_target_path: Option<PathBuf> = None;
    let mut rel_target_str: Option<String> = None;
    if oa.root_directory != 0 {
        let base_dir = active_hooks()
            .and_then(|hooks| (hooks.file_lock_key)(oa.root_directory))
            .map(PathBuf::from)
            .or_else(|| {
                st.fallback_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&oa.root_directory)
                    .and_then(|fh| match fh {
                        FallbackHandle::File(_, path) | FallbackHandle::Dir(path) => {
                            Some(path.clone())
                        }
                        FallbackHandle::Afd | FallbackHandle::Cng => None,
                    })
            });
        let Some(base_dir) = base_dir else {
            unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_HANDLE, 0) };
            return NTSTATUS_INVALID_HANDLE;
        };
        let joined = match resolve_relative_under_dir(&base_dir, &raw_name) {
            Ok(p) => p,
            Err(nts) => {
                unsafe { write_io_status_block(io_status_block, nts, 0) };
                return nts;
            }
        };
        rel_target_str = Some(joined.to_string_lossy().into_owned());
        rel_target_path = Some(joined);
    }

    if oa.root_directory == 0 {
        let lower = raw_name.replace('/', "\\").to_ascii_lowercase();
        if lower.starts_with(r"\device\afd") || lower == r"\device\null" {
            if let Some(hooks) = active_hooks() {
                match (hooks.open_afd_handle)() {
                    Ok(h) => {
                        st.afd_handles
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(h);
                        unsafe {
                            ptr::write_unaligned(file_handle, h as *mut c_void);
                            write_io_status_block(io_status_block, NTSTATUS_SUCCESS, FILE_OPENED_INFO);
                        }
                        return NTSTATUS_SUCCESS;
                    }
                    Err(e) => {
                        let nts = win32_err_to_ntstatus(e);
                        unsafe { write_io_status_block(io_status_block, nts, 0) };
                        return nts;
                    }
                }
            }
            let h = st.next_handle.fetch_add(1, Ordering::Relaxed);
            st.fallback_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h, FallbackHandle::Afd);
            st.afd_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h);
            unsafe {
                ptr::write_unaligned(file_handle, h as *mut c_void);
                write_io_status_block(io_status_block, NTSTATUS_SUCCESS, FILE_OPENED_INFO);
            }
            return NTSTATUS_SUCCESS;
        }
    }

    let stripped = if let Some(rel) = rel_target_str.as_deref() {
        rel
    } else {
        strip_nt_or_dos_prefix(&raw_name)
    };
    // Opening an existing directory via NtCreateFile on Linux must stay read-only,
    // and FILE_DIRECTORY_FILE must create directories rather than 0-byte regular files.
    let mut effective_access = desired_access;
    let mut effective_disp = win32_disp;
    let mut effective_info = default_info;
    let is_dir_flag = (create_options & FILE_DIRECTORY_FILE) != 0;
    let is_non_dir_flag = (create_options & FILE_NON_DIRECTORY_FILE) != 0;
    let resolved_path = if let Some(p) = rel_target_path {
        Ok(p)
    } else {
        st.resolve_sandbox_path(stripped)
    };
    if is_dir_flag {
        let host_path = match resolved_path {
            Ok(p) => p,
            Err(e) => {
                let nts = win32_err_to_ntstatus(e);
                unsafe { write_io_status_block(io_status_block, nts, 0) };
                return nts;
            }
        };
        if host_path.is_dir() {
            if create_disposition == 2 {
                // FILE_CREATE fails when the directory already exists.
                unsafe {
                    write_io_status_block(io_status_block, STATUS_OBJECT_NAME_COLLISION_NT, 0);
                }
                return STATUS_OBJECT_NAME_COLLISION_NT;
            }
            if matches!(create_disposition, 0 | 4 | 5) {
                unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_PARAMETER, 0) };
                return NTSTATUS_INVALID_PARAMETER;
            }
            effective_access = 0x8000_0000;
            effective_disp = 3; // OPEN_EXISTING
            effective_info = FILE_OPENED_INFO;
        } else if host_path.exists() {
            unsafe { write_io_status_block(io_status_block, STATUS_NOT_A_DIRECTORY_NT, 0) };
            return STATUS_NOT_A_DIRECTORY_NT;
        } else {
            match create_disposition {
                // FILE_CREATE | FILE_OPEN_IF
                2 | 3 => {
                    if let Err(err) = fs::create_dir(&host_path) {
                        let win32_err = match err.kind() {
                            std::io::ErrorKind::NotFound => ERROR_PATH_NOT_FOUND,
                            _ => io_err_to_win32(&err),
                        };
                        let nts = win32_err_to_ntstatus(win32_err);
                        unsafe { write_io_status_block(io_status_block, nts, 0) };
                        return nts;
                    }
                    effective_access = 0x8000_0000;
                    effective_disp = 3; // OPEN_EXISTING
                    effective_info = FILE_CREATED_INFO;
                }
                // FILE_OPEN
                1 => {
                    let nts = if host_path.parent().is_some_and(|p| !p.exists()) {
                        STATUS_OBJECT_PATH_NOT_FOUND_NT
                    } else {
                        STATUS_OBJECT_NAME_NOT_FOUND_NT
                    };
                    unsafe { write_io_status_block(io_status_block, nts, 0) };
                    return nts;
                }
                // FILE_SUPERSEDE | FILE_OVERWRITE | FILE_OVERWRITE_IF
                _ => {
                    unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_PARAMETER, 0) };
                    return NTSTATUS_INVALID_PARAMETER;
                }
            }
        }
        if let Some(hooks) = active_hooks() {
            match (hooks.open_file_handle)(stripped, effective_access, effective_disp) {
                Ok(h) => {
                    unsafe {
                        ptr::write_unaligned(file_handle, h as *mut c_void);
                        write_io_status_block(io_status_block, NTSTATUS_SUCCESS, effective_info);
                    }
                    return NTSTATUS_SUCCESS;
                }
                Err(e) => {
                    let nts = win32_err_to_ntstatus(e);
                    unsafe { write_io_status_block(io_status_block, nts, 0) };
                    return nts;
                }
            }
        }
        let h = st.next_handle.fetch_add(1, Ordering::Relaxed);
        st.fallback_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, FallbackHandle::Dir(host_path));
        unsafe {
            ptr::write_unaligned(file_handle, h as *mut c_void);
            write_io_status_block(io_status_block, NTSTATUS_SUCCESS, effective_info);
        }
        return NTSTATUS_SUCCESS;
    } else if resolved_path.as_ref().is_ok_and(|p| p.is_dir()) {
        if is_non_dir_flag {
            unsafe { write_io_status_block(io_status_block, STATUS_FILE_IS_A_DIRECTORY_NT, 0) };
            return STATUS_FILE_IS_A_DIRECTORY_NT;
        }
        effective_access = 0x8000_0000;
    }

    if let Some(hooks) = active_hooks() {
        match (hooks.open_file_handle)(stripped, effective_access, effective_disp) {
            Ok(h) => {
                unsafe {
                    ptr::write_unaligned(file_handle, h as *mut c_void);
                    write_io_status_block(io_status_block, NTSTATUS_SUCCESS, effective_info);
                }
                return NTSTATUS_SUCCESS;
            }
            Err(e) => {
                let nts = win32_err_to_ntstatus(e);
                unsafe { write_io_status_block(io_status_block, nts, 0) };
                return nts;
            }
        }
    }

    let host_path = match resolved_path {
        Ok(p) => p,
        Err(e) => {
            let nts = win32_err_to_ntstatus(e);
            unsafe { write_io_status_block(io_status_block, nts, 0) };
            return nts;
        }
    };
    if host_path.is_dir() {
        let h = st.next_handle.fetch_add(1, Ordering::Relaxed);
        st.fallback_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, FallbackHandle::Dir(host_path));
        unsafe {
            ptr::write_unaligned(file_handle, h as *mut c_void);
            write_io_status_block(io_status_block, NTSTATUS_SUCCESS, effective_info);
        }
        return NTSTATUS_SUCCESS;
    }
    let mut opts = OpenOptions::new();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
        opts.share_mode(0x7);
    }
    let want_write = (effective_access & 0x5000_0002) != 0;
    opts.read(true).write(want_write);
    match effective_disp {
        1 => {
            opts.write(true).create_new(true);
        }
        2 => {
            opts.write(true).create(true).truncate(true);
        }
        3 => {}
        4 => {
            opts.write(true).create(true);
        }
        5 => {
            opts.write(true).truncate(true);
        }
        _ => {}
    }
    match opts.open(&host_path) {
        Ok(file) => {
            let h = st.next_handle.fetch_add(1, Ordering::Relaxed);
            st.fallback_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(h, FallbackHandle::File(Some(file), host_path));
            unsafe {
                ptr::write_unaligned(file_handle, h as *mut c_void);
                write_io_status_block(io_status_block, NTSTATUS_SUCCESS, effective_info);
            }
            NTSTATUS_SUCCESS
        }
        Err(err) => {
            let nts = win32_err_to_ntstatus(io_err_to_win32(&err));
            unsafe { write_io_status_block(io_status_block, nts, 0) };
            nts
        }
    }
});

uv_abi_fn!(pub hle_nt_device_io_control_file(
    file_handle: *mut c_void,
    _event: *mut c_void,
    _apc_routine: *const c_void,
    _apc_context: *mut c_void,
    io_status_block: *mut IoStatusBlock,
    io_control_code: u32,
    input_buffer: *const c_void,
    input_buffer_length: u32,
    output_buffer: *mut c_void,
    output_buffer_length: u32,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(
        NTDLL_DLL,
        "NtDeviceIoControlFile",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(io_status_block)
        || (input_buffer_length > 0 && !is_valid_guest_ptr(input_buffer))
        || (output_buffer_length > 0 && !is_valid_guest_mut_ptr(output_buffer))
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let h = file_handle as usize;
    if !st.is_known_handle(h) {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_HANDLE, 0) };
        return NTSTATUS_INVALID_HANDLE;
    }

    match io_control_code {
        FSCTL_SET_SPARSE => {
            unsafe { write_io_status_block(io_status_block, NTSTATUS_SUCCESS, 0) };
            NTSTATUS_SUCCESS
        }
        FSCTL_GET_REPARSE_POINT => {
            unsafe { write_io_status_block(io_status_block, STATUS_NOT_A_REPARSE_POINT_NT, 0) };
            STATUS_NOT_A_REPARSE_POINT_NT
        }
        IOCTL_KSEC_RNG | IOCTL_KSEC_RANDOM_FILL_BUFFER => {
            let is_runtime_file =
                active_hooks().is_some_and(|hooks| (hooks.is_known_file_handle)(h));
            if !st.is_cng_handle(h) && !is_runtime_file {
                unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_HANDLE, 0) };
                return NTSTATUS_INVALID_HANDLE;
            }
            let len = output_buffer_length as usize;
            if len > 0 {
                // SAFETY: `output_buffer` passed `is_valid_guest_mut_ptr` and `len == output_buffer_length`.
                let out_slice = unsafe { std::slice::from_raw_parts_mut(output_buffer.cast::<u8>(), len) };
                if super::bcrypt::fill_os_csprng(out_slice).is_err() {
                    unsafe { write_io_status_block(io_status_block, NTSTATUS_NOT_SUPPORTED, 0) };
                    return NTSTATUS_NOT_SUPPORTED;
                }
            }
            unsafe { write_io_status_block(io_status_block, NTSTATUS_SUCCESS, len) };
            NTSTATUS_SUCCESS
        }
        _ => {
            unsafe { write_io_status_block(io_status_block, NTSTATUS_NOT_SUPPORTED, 0) };
            NTSTATUS_NOT_SUPPORTED
        }
    }
});

uv_abi_fn!(pub hle_nt_cancel_io_file_ex(
    file_handle: *mut c_void,
    io_request_to_cancel: *const c_void,
    io_status_block: *mut IoStatusBlock,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(NTDLL_DLL, "NtCancelIoFileEx", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(io_status_block) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if !io_request_to_cancel.is_null() && !is_valid_guest_ptr(io_request_to_cancel) {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_PARAMETER, 0) };
        return NTSTATUS_INVALID_PARAMETER;
    }
    let h = file_handle as usize;
    if let Some(hooks) = active_hooks() {
        if (hooks.is_known_file_handle)(h) {
            match (hooks.cancel_io_ex)(h, io_request_to_cancel) {
                Ok(()) => {
                    unsafe { write_io_status_block(io_status_block, NTSTATUS_SUCCESS, 0) };
                    return NTSTATUS_SUCCESS;
                }
                Err(e) => {
                    let nts = win32_err_to_ntstatus(e);
                    unsafe { write_io_status_block(io_status_block, nts, 0) };
                    return nts;
                }
            }
        }
    }
    if !st.is_known_handle(h) {
        unsafe { write_io_status_block(io_status_block, NTSTATUS_INVALID_HANDLE, 0) };
        return NTSTATUS_INVALID_HANDLE;
    }
    unsafe { write_io_status_block(io_status_block, NTSTATUS_SUCCESS, 0) };
    NTSTATUS_SUCCESS
});

fn nt_set_file_rename(
    st: &UvExtState,
    file_handle: usize,
    file_information: *const u8,
    length: u32,
    is_ex: bool,
) -> i32 {
    if length < 24 {
        return STATUS_INFO_LENGTH_MISMATCH_NT;
    }
    let replace_if_exists = if is_ex {
        // SAFETY: Validated readable `length >= 24` bytes.
        let flags = unsafe { ptr::read_unaligned(file_information.cast::<u32>()) };
        (flags & FILE_RENAME_REPLACE_IF_EXISTS) != 0
    } else {
        // SAFETY: Validated readable `length >= 24` bytes.
        unsafe { ptr::read_unaligned(file_information) != 0 }
    };
    // SAFETY: `RootDirectory` sits at offset 8 and `FileNameLength` at offset 16 on Win64.
    let root_directory = unsafe { ptr::read_unaligned(file_information.add(8).cast::<usize>()) };
    let file_name_length = unsafe { ptr::read_unaligned(file_information.add(16).cast::<u32>()) };
    if file_name_length == 0 || file_name_length % 2 != 0 {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(end_offset) = 20usize.checked_add(file_name_length as usize) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    if end_offset > length as usize {
        return STATUS_INFO_LENGTH_MISMATCH_NT;
    }
    let unit_count = (file_name_length / 2) as usize;
    let mut units = Vec::with_capacity(unit_count);
    // SAFETY: `20 + file_name_length <= length` and `file_information` is guest-validated.
    let name_ptr = unsafe { file_information.add(20) };
    for i in 0..unit_count {
        units.push(unsafe { ptr::read_unaligned(name_ptr.add(i * 2).cast::<u16>()) });
    }
    let raw_name = String::from_utf16_lossy(&units);
    if raw_name.is_empty() || raw_name.contains('\0') {
        return NTSTATUS_INVALID_PARAMETER;
    }

    let Some(src_path) = st.resolve_handle_host_path(file_handle) else {
        return NTSTATUS_INVALID_HANDLE;
    };
    let src_meta = match fs::symlink_metadata(&src_path) {
        Ok(m) => m,
        Err(err) => return io_err_to_ntstatus(&err, &src_path),
    };

    let dst_path = if root_directory != 0 {
        let Some(base_dir) = st.resolve_handle_host_path(root_directory) else {
            return NTSTATUS_INVALID_HANDLE;
        };
        let joined = match resolve_relative_under_dir(&base_dir, &raw_name) {
            Ok(p) => p,
            Err(nts) => return nts,
        };
        if joined == base_dir {
            return NTSTATUS_INVALID_PARAMETER;
        }
        let Some(parent) = joined.parent() else {
            return STATUS_OBJECT_PATH_NOT_FOUND_NT;
        };
        if !parent.exists() {
            return STATUS_OBJECT_PATH_NOT_FOUND_NT;
        }
        if let (Ok(canon_base), Ok(canon_parent)) =
            (fs::canonicalize(&base_dir), fs::canonicalize(parent))
        {
            if !canon_parent.starts_with(&canon_base) {
                return STATUS_ACCESS_DENIED_NT;
            }
        }
        joined
    } else {
        let stripped = strip_nt_or_dos_prefix(&raw_name);
        if stripped.is_empty() {
            return NTSTATUS_INVALID_PARAMETER;
        }
        if has_parent_traversal(stripped) {
            return STATUS_ACCESS_DENIED_NT;
        }
        let resolved = match st.resolve_sandbox_path(stripped) {
            Ok(p) => p,
            Err(e) => return win32_err_to_ntstatus(e),
        };
        if !resolved.parent().is_some_and(Path::exists) {
            return STATUS_OBJECT_PATH_NOT_FOUND_NT;
        }
        resolved
    };

    if src_path == dst_path {
        return NTSTATUS_SUCCESS;
    }

    if let Ok(dst_meta) = fs::symlink_metadata(&dst_path) {
        if !replace_if_exists {
            return STATUS_OBJECT_NAME_COLLISION_NT;
        }
        if src_meta.is_dir() && !dst_meta.is_dir() {
            return STATUS_NOT_A_DIRECTORY_NT;
        }
        if !src_meta.is_dir() && dst_meta.is_dir() {
            return STATUS_FILE_IS_A_DIRECTORY_NT;
        }
        if src_meta.is_dir()
            && dst_meta.is_dir()
            && fs::read_dir(&dst_path).is_ok_and(|mut it| it.next().is_some())
        {
            return STATUS_DIRECTORY_NOT_EMPTY_NT;
        }
    }

    #[cfg(windows)]
    {
        // Release held OS file handles for source/target before renaming so Windows
        // does not reject the rename or hold a delete-pending entry open.
        let mut handles = st
            .fallback_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for fh in handles.values_mut() {
            if let FallbackHandle::File(file_opt, path) = fh {
                if *path == src_path || *path == dst_path {
                    file_opt.take();
                }
            }
        }
    }

    if let Err(err) = fs::rename(&src_path, &dst_path) {
        return io_err_to_ntstatus(&err, &dst_path);
    }

    if let Some(FallbackHandle::File(_, stored_path) | FallbackHandle::Dir(stored_path)) = st
        .fallback_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(&file_handle)
    {
        *stored_path = dst_path;
    }
    NTSTATUS_SUCCESS
}

fn nt_set_file_disposition(
    st: &UvExtState,
    file_handle: usize,
    file_information: *const u8,
    length: u32,
    is_ex: bool,
) -> i32 {
    let should_delete = if is_ex {
        if length < 4 {
            return STATUS_INFO_LENGTH_MISMATCH_NT;
        }
        // SAFETY: Validated readable `length >= 4` bytes.
        let flags = unsafe { ptr::read_unaligned(file_information.cast::<u32>()) };
        (flags & FILE_DISPOSITION_DELETE) != 0
    } else {
        if length < 1 {
            return STATUS_INFO_LENGTH_MISMATCH_NT;
        }
        // SAFETY: Validated readable `length >= 1` byte.
        unsafe { ptr::read_unaligned(file_information) != 0 }
    };
    let Some(host_path) = st.resolve_handle_host_path(file_handle) else {
        return NTSTATUS_INVALID_HANDLE;
    };
    if !should_delete {
        return NTSTATUS_SUCCESS;
    }
    let meta = match fs::symlink_metadata(&host_path) {
        Ok(m) => m,
        Err(err) => return io_err_to_ntstatus(&err, &host_path),
    };
    if meta.is_dir() {
        if fs::read_dir(&host_path).is_ok_and(|mut it| it.next().is_some()) {
            return STATUS_DIRECTORY_NOT_EMPTY_NT;
        }
        if let Err(err) = fs::remove_dir(&host_path) {
            return io_err_to_ntstatus(&err, &host_path);
        }
    } else {
        #[cfg(windows)]
        {
            // Release held OS file handles for this path before deleting so Windows
            // removes the directory entry immediately instead of leaving it delete-pending.
            let mut handles = st
                .fallback_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for fh in handles.values_mut() {
                if let FallbackHandle::File(file_opt, path) = fh {
                    if *path == host_path {
                        file_opt.take();
                    }
                }
            }
        }
        if let Err(err) = fs::remove_file(&host_path) {
            return io_err_to_ntstatus(&err, &host_path);
        }
    }
    NTSTATUS_SUCCESS
}

uv_abi_fn!(pub hle_nt_set_information_file(
    file_handle: *mut c_void,
    io_status_block: *mut IoStatusBlock,
    file_information: *const u8,
    length: u32,
    file_information_class: u32,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(
        NTDLL_DLL,
        "NtSetInformationFile",
        HleCallDisposition::Handled,
    );
    let h = file_handle as usize;
    if h == 0 || h == INVALID_HANDLE_VAL {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_guest_mut_ptr(io_status_block)
        || (length > 0 && !is_valid_guest_ptr(file_information))
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let status = match file_information_class {
        FILE_RENAME_INFORMATION_CLASS => {
            nt_set_file_rename(st, h, file_information, length, false)
        }
        FILE_RENAME_INFORMATION_EX_CLASS => {
            nt_set_file_rename(st, h, file_information, length, true)
        }
        FILE_DISPOSITION_INFORMATION_CLASS => {
            nt_set_file_disposition(st, h, file_information, length, false)
        }
        FILE_DISPOSITION_INFORMATION_EX_CLASS => {
            nt_set_file_disposition(st, h, file_information, length, true)
        }
        _ => NTSTATUS_SUCCESS,
    };
    unsafe { write_io_status_block(io_status_block, status, 0) };
    status
});

// ---- 2. advapi32.dll Credentials (4 symbols) ----

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn push_utf16_nul(buf: &mut Vec<u8>, s: &str) -> usize {
    let off = buf.len();
    for unit in s.encode_utf16().chain(std::iter::once(0)) {
        buf.extend_from_slice(&unit.to_le_bytes());
    }
    off
}

uv_abi_fn!(pub hle_cred_write_w(credential: *const CredentialW, flags: u32) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(ADVAPI32_DLL, "CredWriteW", HleCallDisposition::Handled);
    if flags != 0 || !is_valid_guest_ptr(credential) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cred = unsafe { ptr::read_unaligned(credential) };
    let Some(target_name) = (unsafe { read_wstr_bounded(cred.target_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if target_name.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cred.credential_blob_size > 0 && !is_valid_guest_ptr(cred.credential_blob) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cred.attribute_count > 64
        || (cred.attribute_count > 0 && !is_valid_guest_ptr(cred.attributes))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let blob = if cred.credential_blob_size == 0 {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(cred.credential_blob, cred.credential_blob_size as usize)
        }
        .to_vec()
    };
    let comment = if cred.comment.is_null() {
        None
    } else {
        unsafe { read_wstr_bounded(cred.comment, 4096) }
    };
    let target_alias = if cred.target_alias.is_null() {
        None
    } else {
        unsafe { read_wstr_bounded(cred.target_alias, 4096) }
    };
    let user_name = if cred.user_name.is_null() {
        None
    } else {
        unsafe { read_wstr_bounded(cred.user_name, 4096) }
    };

    let mut attributes = Vec::with_capacity(cred.attribute_count as usize);
    for i in 0..(cred.attribute_count as usize) {
        let attr = unsafe { ptr::read_unaligned(cred.attributes.add(i)) };
        let Some(keyword) = (unsafe { read_wstr_bounded(attr.keyword, 1024) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if attr.value_size > 0 && !is_valid_guest_ptr(attr.value) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let value = if attr.value_size == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(attr.value, attr.value_size as usize) }.to_vec()
        };
        attributes.push(StoredCredAttr {
            keyword,
            flags: attr.flags,
            value,
        });
    }

    let key = (target_name.to_ascii_lowercase(), cred.cred_type);
    st.credentials
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            key,
            StoredCredential {
                flags: cred.flags,
                cred_type: cred.cred_type,
                target_name,
                comment,
                last_written: cred.last_written,
                blob,
                persist: cred.persist,
                attributes,
                target_alias,
                user_name,
            },
        );
    st.set_last_error(ERROR_SUCCESS);
    1
});

struct PackedCredOffsets {
    struct_off: usize,
    attr_array_off: usize,
    target_off: usize,
    comment_off: Option<usize>,
    alias_off: Option<usize>,
    user_off: Option<usize>,
    blob_off: Option<usize>,
    attr_offs: Vec<(usize, u32, u32, Option<usize>)>,
}

fn push_packed_credential(payload: &mut Vec<u8>, entry: &StoredCredential) -> PackedCredOffsets {
    let pad = align_up(payload.len(), 8) - payload.len();
    payload.resize(payload.len() + pad, 0);
    let struct_off = payload.len();
    let attr_array_off = struct_off + size_of::<CredentialW>();
    let struct_and_attrs_end =
        attr_array_off + entry.attributes.len() * size_of::<CredentialAttributeW>();
    payload.resize(struct_and_attrs_end, 0);

    let target_off = push_utf16_nul(payload, &entry.target_name);
    let comment_off = entry.comment.as_deref().map(|s| push_utf16_nul(payload, s));
    let alias_off = entry
        .target_alias
        .as_deref()
        .map(|s| push_utf16_nul(payload, s));
    let user_off = entry
        .user_name
        .as_deref()
        .map(|s| push_utf16_nul(payload, s));

    let blob_off = if entry.blob.is_empty() {
        None
    } else {
        let off = payload.len();
        payload.extend_from_slice(&entry.blob);
        Some(off)
    };

    let mut attr_offs = Vec::with_capacity(entry.attributes.len());
    for attr in &entry.attributes {
        let pad = align_up(payload.len(), 2) - payload.len();
        payload.resize(payload.len() + pad, 0);
        let kw_off = push_utf16_nul(payload, &attr.keyword);
        let val_off = if attr.value.is_empty() {
            None
        } else {
            let off = payload.len();
            payload.extend_from_slice(&attr.value);
            Some(off)
        };
        attr_offs.push((kw_off, attr.flags, attr.value.len() as u32, val_off));
    }

    PackedCredOffsets {
        struct_off,
        attr_array_off,
        target_off,
        comment_off,
        alias_off,
        user_off,
        blob_off,
        attr_offs,
    }
}

unsafe fn write_packed_credential(
    raw: *mut u8,
    entry: &StoredCredential,
    offs: PackedCredOffsets,
) -> *mut CredentialW {
    let attrs_ptr = if entry.attributes.is_empty() {
        ptr::null_mut()
    } else {
        unsafe { raw.add(offs.attr_array_off) }.cast::<CredentialAttributeW>()
    };
    for (idx, (kw_off, attr_flags, val_len, val_off)) in offs.attr_offs.into_iter().enumerate() {
        unsafe {
            ptr::write_unaligned(
                attrs_ptr.add(idx),
                CredentialAttributeW {
                    keyword: raw.add(kw_off).cast::<u16>(),
                    flags: attr_flags,
                    value_size: val_len,
                    value: val_off.map_or(ptr::null_mut(), |o| raw.add(o)),
                },
            );
        }
    }
    let out = CredentialW {
        flags: entry.flags,
        cred_type: entry.cred_type,
        target_name: unsafe { raw.add(offs.target_off) }.cast::<u16>(),
        comment: offs
            .comment_off
            .map_or(ptr::null_mut(), |o| unsafe { raw.add(o) }.cast::<u16>()),
        last_written: entry.last_written,
        credential_blob_size: entry.blob.len() as u32,
        credential_blob: offs
            .blob_off
            .map_or(ptr::null_mut(), |o| unsafe { raw.add(o) }),
        persist: entry.persist,
        attribute_count: entry.attributes.len() as u32,
        attributes: attrs_ptr,
        target_alias: offs
            .alias_off
            .map_or(ptr::null_mut(), |o| unsafe { raw.add(o) }.cast::<u16>()),
        user_name: offs
            .user_off
            .map_or(ptr::null_mut(), |o| unsafe { raw.add(o) }.cast::<u16>()),
    };
    let cred_ptr = unsafe { raw.add(offs.struct_off) }.cast::<CredentialW>();
    unsafe { ptr::write_unaligned(cred_ptr, out) };
    cred_ptr
}

fn cred_target_matches(target: &str, filter: &str) -> bool {
    let t = target.to_ascii_lowercase();
    let f = filter.to_ascii_lowercase();
    if let Some(prefix) = f.strip_suffix('*') {
        t.starts_with(prefix)
    } else {
        t == f
    }
}

impl UvExtState {
    pub(super) fn enumerate_credentials_raw(
        &self,
        filter: Option<&str>,
    ) -> Result<Option<(*mut *mut CredentialW, u32)>, u32> {
        let matches: Vec<StoredCredential> = self
            .credentials
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .filter(|c| filter.map_or(true, |f| cred_target_matches(&c.target_name, f)))
            .cloned()
            .collect();
        if matches.is_empty() {
            return Ok(None);
        }
        let ptr_table_bytes = matches.len() * size_of::<*mut CredentialW>();
        let mut payload = vec![0u8; ptr_table_bytes];
        let mut all_offs = Vec::with_capacity(matches.len());
        for entry in &matches {
            all_offs.push(push_packed_credential(&mut payload, entry));
        }
        let Ok(layout) = Layout::from_size_align(payload.len(), 8) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            return Err(ERROR_INVALID_PARAMETER);
        }
        unsafe {
            ptr::copy_nonoverlapping(payload.as_ptr(), raw, payload.len());
            let ptr_table = raw.cast::<*mut CredentialW>();
            for (idx, (entry, offs)) in matches.iter().zip(all_offs).enumerate() {
                let cred_ptr = write_packed_credential(raw, entry, offs);
                ptr::write_unaligned(ptr_table.add(idx), cred_ptr);
            }
        }
        self.cred_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(raw as usize, OwnedAlloc { ptr: raw, layout });
        Ok(Some((raw.cast::<*mut CredentialW>(), matches.len() as u32)))
    }
}

uv_abi_fn!(pub hle_cred_read_w(
    target_name: *const u16,
    cred_type: u32,
    flags: u32,
    credential: *mut *mut CredentialW,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(ADVAPI32_DLL, "CredReadW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(credential) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(credential, ptr::null_mut()) };
    if flags != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(target) = (unsafe { read_wstr_bounded(target_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if target.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let stored = st
        .credentials
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(target.to_ascii_lowercase(), cred_type))
        .cloned();
    let Some(entry) = stored else {
        st.set_last_error(ERROR_NOT_FOUND);
        return 0;
    };

    let mut payload = Vec::new();
    let offs = push_packed_credential(&mut payload, &entry);
    let Ok(layout) = Layout::from_size_align(payload.len(), 8) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    unsafe {
        ptr::copy_nonoverlapping(payload.as_ptr(), raw, payload.len());
        let cred_ptr = write_packed_credential(raw, &entry, offs);
        ptr::write_unaligned(credential, cred_ptr);
    }
    st.cred_allocs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(raw as usize, OwnedAlloc { ptr: raw, layout });
    st.set_last_error(ERROR_SUCCESS);
    1
});

uv_abi_fn!(pub hle_cred_delete_w(target_name: *const u16, cred_type: u32, flags: u32) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(ADVAPI32_DLL, "CredDeleteW", HleCallDisposition::Handled);
    if flags != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(target) = (unsafe { read_wstr_bounded(target_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if target.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let removed = st
        .credentials
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(target.to_ascii_lowercase(), cred_type))
        .is_some();
    if removed {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_NOT_FOUND);
        0
    }
});

uv_abi_fn!(pub hle_cred_free(buffer: *mut c_void) -> () {
    let st = &default_os_ext().uv_ext;
    st.record_call(ADVAPI32_DLL, "CredFree", HleCallDisposition::Handled);
    if buffer.is_null() {
        return;
    }
    if let Some(item) = st
        .cred_allocs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(buffer as usize))
    {
        // SAFETY: Allocated by `hle_cred_read_w` via `alloc_zeroed(item.layout)`.
        unsafe { dealloc(item.ptr, item.layout) };
    }
});

// ---- 3. kernel32.dll (5 symbols) ----

impl UvExtState {
    /// Releases all byte-range file locks associated with a closed handle.
    pub fn release_handle_locks(&self, handle: usize) {
        self.file_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|entry| entry.handle != handle);
    }

    fn current_file_lock_key(&self, handle: usize) -> Option<String> {
        active_hooks().and_then(|hooks| (hooks.file_lock_key)(handle))
    }

    /// Shared file-byte-range locking helper for `LockFile` and `LockFileEx`.
    pub(super) fn lock_file_range(
        &self,
        h_file: *mut c_void,
        start: u64,
        len: u64,
        exclusive: bool,
    ) -> bool {
        let h = h_file as usize;
        if !self.is_known_handle(h) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return false;
        }
        let file_key = self.current_file_lock_key(h);
        let end = start.saturating_add(len);
        let mut locks = self
            .file_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if len > 0 {
            let conflict = locks.iter().any(|existing| {
                let same_file = match (&existing.file_key, &file_key) {
                    (Some(a), Some(b)) => a == b,
                    (None, None) => true,
                    _ => false,
                };
                same_file
                    && existing.handle != h
                    && existing.start < end
                    && start < existing.end
                    && (exclusive || existing.exclusive)
            });
            if conflict {
                self.set_last_error(ERROR_LOCK_VIOLATION);
                return false;
            }
        }
        locks.push(FileLockRange {
            handle: h,
            file_key,
            start,
            end,
            exclusive,
        });
        self.set_last_error(ERROR_SUCCESS);
        true
    }

    fn unlock_file_range(&self, h_file: *mut c_void, start: u64, len: u64) -> i32 {
        let h = h_file as usize;
        if !self.is_known_handle(h) {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let end = start.saturating_add(len);
        let mut locks = self
            .file_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = locks
            .iter()
            .position(|l| l.handle == h && l.start == start && l.end == end)
        {
            locks.remove(pos);
            self.set_last_error(ERROR_SUCCESS);
            1
        } else {
            self.set_last_error(ERROR_NOT_LOCKED);
            0
        }
    }
}

uv_abi_fn!(pub hle_lock_file_ex(
    h_file: *mut c_void,
    dw_flags: u32,
    dw_reserved: u32,
    n_bytes_low: u32,
    n_bytes_high: u32,
    lp_overlapped: *mut Overlapped,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(KERNEL32_DLL, "LockFileEx", HleCallDisposition::Handled);
    if dw_reserved != 0
        || (dw_flags & !LOCKFILE_VALID_MASK) != 0
        || !is_valid_guest_mut_ptr(lp_overlapped)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ov = unsafe { ptr::read_unaligned(lp_overlapped) };
    let start = (u64::from(ov.offset_high) << 32) | u64::from(ov.offset);
    let len = (u64::from(n_bytes_high) << 32) | u64::from(n_bytes_low);
    let exclusive = (dw_flags & LOCKFILE_EXCLUSIVE_LOCK) != 0;
    if !st.lock_file_range(h_file, start, len, exclusive) {
        return 0;
    }
    unsafe {
        let mut updated = ov;
        updated.internal = 0;
        updated.internal_high = 0;
        ptr::write_unaligned(lp_overlapped, updated);
    }
    1
});

uv_abi_fn!(pub hle_unlock_file(
    h_file: *mut c_void,
    dw_offset_low: u32,
    dw_offset_high: u32,
    n_bytes_low: u32,
    n_bytes_high: u32,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(KERNEL32_DLL, "UnlockFile", HleCallDisposition::Handled);
    let start = (u64::from(dw_offset_high) << 32) | u64::from(dw_offset_low);
    let len = (u64::from(n_bytes_high) << 32) | u64::from(n_bytes_low);
    st.unlock_file_range(h_file, start, len)
});

uv_abi_fn!(pub hle_unlock_file_ex(
    h_file: *mut c_void,
    dw_reserved: u32,
    n_bytes_low: u32,
    n_bytes_high: u32,
    lp_overlapped: *mut Overlapped,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(KERNEL32_DLL, "UnlockFileEx", HleCallDisposition::Handled);
    if dw_reserved != 0 || !is_valid_guest_mut_ptr(lp_overlapped) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_overlapped` passed `is_valid_guest_mut_ptr`.
    let ov = unsafe { ptr::read_unaligned(lp_overlapped) };
    let start = (u64::from(ov.offset_high) << 32) | u64::from(ov.offset);
    let len = (u64::from(n_bytes_high) << 32) | u64::from(n_bytes_low);
    st.unlock_file_range(h_file, start, len)
});

uv_abi_fn!(pub hle_set_file_completion_notification_modes(
    file_handle: *mut c_void,
    flags: u8,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetFileCompletionNotificationModes",
        HleCallDisposition::Handled,
    );
    if (flags & !FILE_COMPLETION_VALID_MASK) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = file_handle as usize;
    let known_socket = {
        let rec = st.recorder_clone();
        let ws_guard = st
            .attached_winsock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);
        ws.get_sock_opt(h as u64, SOL_SOCKET, SO_TYPE, &rec).is_ok()
    };
    if !st.is_known_handle(h) && !known_socket {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.completion_modes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, flags);
    st.set_last_error(ERROR_SUCCESS);
    1
});

uv_abi_fn!(pub hle_create_hard_link_w(
    lp_file_name: *const u16,
    lp_existing_file_name: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateHardLinkW",
        HleCallDisposition::Handled,
    );
    let Some(new_raw) = (unsafe { read_wstr_bounded(lp_file_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(existing_raw) = (unsafe { read_wstr_bounded(lp_existing_file_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let new_host = match st.resolve_sandbox_path(&new_raw) {
        Ok(p) => p,
        Err(e) => {
            st.set_last_error(e);
            return 0;
        }
    };
    let existing_host = match st.resolve_sandbox_path(&existing_raw) {
        Ok(p) => p,
        Err(e) => {
            st.set_last_error(e);
            return 0;
        }
    };
    let Ok(meta) = fs::metadata(&existing_host) else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    if meta.is_dir() {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    match fs::hard_link(&existing_host, &new_host) {
        Ok(()) => {
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        Err(err) => {
            st.set_last_error(io_err_to_win32(&err));
            0
        }
    }
});

fn detect_pe_binary_type(path: &Path) -> Result<u32, u32> {
    let mut f = File::open(path).map_err(|e| io_err_to_win32(&e))?;
    let mut hdr = [0u8; 4096];
    let n = f.read(&mut hdr).map_err(|e| io_err_to_win32(&e))?;
    if n < 0x40 || hdr[0] != b'M' || hdr[1] != b'Z' {
        return Err(ERROR_BAD_EXE_FORMAT);
    }
    let e_lfanew = u32::from_le_bytes([hdr[0x3C], hdr[0x3D], hdr[0x3E], hdr[0x3F]]) as usize;
    if e_lfanew + 6 > n {
        return Err(ERROR_BAD_EXE_FORMAT);
    }
    if &hdr[e_lfanew..e_lfanew + 4] != b"PE\0\0" {
        return Err(ERROR_BAD_EXE_FORMAT);
    }
    let machine = u16::from_le_bytes([hdr[e_lfanew + 4], hdr[e_lfanew + 5]]);
    match machine {
        0x8664 => Ok(SCS_64BIT_BINARY),
        0x014C => Ok(SCS_32BIT_BINARY),
        _ => Err(ERROR_BAD_EXE_FORMAT),
    }
}

uv_abi_fn!(pub hle_get_binary_type_w(
    lp_application_name: *const u16,
    lp_binary_type: *mut u32,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    st.record_call(KERNEL32_DLL, "GetBinaryTypeW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_binary_type) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(app_raw) = (unsafe { read_wstr_bounded(lp_application_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let host_path = match st.resolve_sandbox_path(&app_raw) {
        Ok(p) => p,
        Err(e) => {
            st.set_last_error(e);
            return 0;
        }
    };
    match detect_pe_binary_type(&host_path) {
        Ok(ty) => {
            unsafe { ptr::write_unaligned(lp_binary_type, ty) };
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        Err(e) => {
            st.set_last_error(e);
            0
        }
    }
});

// ---- 4. user32.dll (1 symbol) ----

uv_abi_fn!(pub hle_send_message_timeout_w(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
    _fu_flags: u32,
    _u_timeout: u32,
    lpdw_result: *mut usize,
) -> isize {
    let st = &default_os_ext().uv_ext;
    st.record_call(
        USER32_DLL,
        "SendMessageTimeoutW",
        HleCallDisposition::Handled,
    );
    if !lpdw_result.is_null() && !is_valid_guest_mut_ptr(lpdw_result) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let res = if hwnd as usize == 0xFFFF || hwnd.is_null() {
        1
    } else if let Some(hooks) = active_hooks() {
        (hooks.send_message_w)(hwnd, msg, wparam, lparam)
    } else {
        0
    };
    if !lpdw_result.is_null() {
        unsafe { ptr::write_unaligned(lpdw_result, res as usize) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 5. ws2_32.dll (2 symbols + extension functions & IOCP completion dispatch) ----

fn skip_iocp_on_success(sock: usize) -> bool {
    let st = &default_os_ext().uv_ext;
    let mode = st
        .completion_modes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&sock)
        .copied()
        .unwrap_or(0);
    (mode & FILE_SKIP_COMPLETION_PORT_ON_SUCCESS) != 0
}

fn complete_socket_overlapped(
    sock: usize,
    overlapped: *mut c_void,
    nt_status: u64,
    bytes: u32,
    post_iocp: bool,
) {
    if !is_valid_guest_mut_ptr(overlapped) {
        return;
    }
    if post_iocp {
        if let Some(hooks) = active_hooks() {
            (hooks.post_iocp_completion)(sock, overlapped, nt_status, bytes);
            return;
        }
    }
    // SAFETY: Caller supplies a valid writable Win64 `OVERLAPPED` structure.
    unsafe {
        let ov_u64 = overlapped.cast::<u64>();
        ptr::write_unaligned(ov_u64, nt_status);
        ptr::write_unaligned(ov_u64.add(1), u64::from(bytes));
    }
}

fn write_sandbox_sockaddr_bytes(dst: *mut u8, cap: usize, addr: SandboxSockAddr) -> usize {
    if !is_valid_guest_mut_ptr(dst) {
        return 0;
    }
    match addr {
        SandboxSockAddr::V4 { ip, port } => {
            if cap < 16 {
                return 0;
            }
            // SAFETY: Validated writable buffer of at least 16 bytes.
            unsafe {
                ptr::write_bytes(dst, 0, 16);
                ptr::write_unaligned(dst.cast::<u16>(), AF_INET as u16);
                ptr::write_unaligned(dst.add(2).cast::<u16>(), port.to_be());
                ptr::copy_nonoverlapping(ip.as_ptr(), dst.add(4), 4);
            }
            16
        }
        SandboxSockAddr::V6 { ip, port } => {
            if cap < 28 {
                return 0;
            }
            // SAFETY: Validated writable buffer of at least 28 bytes.
            unsafe {
                ptr::write_bytes(dst, 0, 28);
                ptr::write_unaligned(dst.cast::<u16>(), AF_INET6 as u16);
                ptr::write_unaligned(dst.add(2).cast::<u16>(), port.to_be());
                ptr::copy_nonoverlapping(ip.as_ptr(), dst.add(8), 16);
            }
            28
        }
    }
}

fn write_accept_ex_addrs(p: &PendingAcceptEx, local: SandboxSockAddr, remote: SandboxSockAddr) {
    if p.output_buffer < MIN_VALID_GUEST_PTR {
        return;
    }
    let base = p.output_buffer as *mut u8;
    let local_off = p.recv_data_len as usize;
    let remote_off = local_off.saturating_add(p.local_addr_len as usize);
    // SAFETY: Guest passed `lpOutputBuffer` covering `recv_data_len + local_addr_len + remote_addr_len`.
    unsafe {
        write_sandbox_sockaddr_bytes(base.add(local_off), p.local_addr_len as usize, local);
        write_sandbox_sockaddr_bytes(base.add(remote_off), p.remote_addr_len as usize, remote);
    }
}

fn parse_sockaddr_arg(name: *const u8, namelen: i32) -> Option<SandboxSockAddr> {
    if !is_valid_guest_ptr(name) || namelen < 8 {
        return None;
    }
    // SAFETY: Validated readable pointer of `namelen` bytes.
    let slice = unsafe { std::slice::from_raw_parts(name, namelen as usize) };
    SandboxSockAddr::from_sockaddr_bytes(slice).ok()
}

/// Attempts to pair a queued loopback connection on `listen_sock` with a pending `AcceptEx`.
pub fn try_complete_pending_accept(
    ws: &WinsockSandbox,
    listen_sock: u64,
    rec: &FlightRecorder,
) -> bool {
    let st = &default_os_ext().uv_ext;
    let mut completed_any = false;
    loop {
        let pending = {
            let mut q = st
                .pending_accepts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(pos) = q.iter().position(|p| p.listen_sock == listen_sock) else {
                break;
            };
            q.remove(pos)
        };
        match ws.try_pop_accept_into(listen_sock, pending.accept_sock, rec) {
            Ok((local, remote)) => {
                write_accept_ex_addrs(&pending, local, remote);
                complete_socket_overlapped(
                    pending.listen_sock as usize,
                    pending.overlapped as *mut c_void,
                    0,
                    0,
                    true,
                );
                completed_any = true;
            }
            Err(WSAENOTSOCK) => {
                complete_socket_overlapped(
                    pending.listen_sock as usize,
                    pending.overlapped as *mut c_void,
                    STATUS_CANCELLED_NT,
                    0,
                    true,
                );
            }
            Err(WSAEWOULDBLOCK) => {
                let mut q = st
                    .pending_accepts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.insert(0, pending);
                break;
            }
            Err(_) => {
                complete_socket_overlapped(
                    pending.listen_sock as usize,
                    pending.overlapped as *mut c_void,
                    STATUS_CANCELLED_NT,
                    0,
                    true,
                );
            }
        }
    }
    completed_any
}

/// Notifies `uv_ext` after a synchronous `connect` so any waiting `AcceptEx` completes immediately.
pub fn on_socket_connect_complete(ws: &WinsockSandbox, client_sock: u64, rec: &FlightRecorder) {
    if let Some(lid) = ws.pending_listener(client_sock) {
        let _ = try_complete_pending_accept(ws, lid, rec);
    }
}

/// Wakes any pending overlapped `WSARecv` requests on `sock` when bytes or EOF become available.
pub fn notify_socket_readable(ws: &WinsockSandbox, sock: u64, rec: &FlightRecorder) {
    if !ws.has_readable_or_eof(sock) {
        return;
    }
    let st = &default_os_ext().uv_ext;
    let ready: Vec<PendingWsaRecv> = {
        let mut q = st
            .pending_recvs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(q.len());
        for item in q.drain(..) {
            if item.sock == sock {
                out.push(item);
            } else {
                keep.push(item);
            }
        }
        *q = keep;
        out
    };
    for req in ready {
        if req.bufs.is_empty() {
            complete_socket_overlapped(sock as usize, req.overlapped as *mut c_void, 0, 0, true);
            continue;
        }
        let total_cap: usize = req.bufs.iter().map(|(_, len)| *len).sum();
        match ws.recv(sock, total_cap, rec) {
            Ok(data) => {
                let mut offset = 0usize;
                for (ptr_addr, len) in req.bufs {
                    if offset >= data.len() {
                        break;
                    }
                    let take = len.min(data.len() - offset);
                    if take > 0 && ptr_addr >= MIN_VALID_GUEST_PTR {
                        // SAFETY: Validated guest buffer pointer from pending `WSARecv`.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                data.as_ptr().add(offset),
                                ptr_addr as *mut u8,
                                take,
                            );
                        }
                        offset += take;
                    }
                }
                complete_socket_overlapped(
                    sock as usize,
                    req.overlapped as *mut c_void,
                    0,
                    offset as u32,
                    true,
                );
            }
            Err(WSAEWOULDBLOCK) => {
                st.pending_recvs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(req);
            }
            Err(_) => {
                complete_socket_overlapped(
                    sock as usize,
                    req.overlapped as *mut c_void,
                    STATUS_CANCELLED_NT,
                    0,
                    true,
                );
            }
        }
    }
}

/// Cancels pending overlapped `AcceptEx` / `WSARecv` entries on `sock` (and wakes peer EOF on close).
pub fn on_socket_closed(
    ws: &WinsockSandbox,
    sock: u64,
    peer_sock: Option<u64>,
    rec: &FlightRecorder,
) {
    let st = &default_os_ext().uv_ext;
    let cancelled_accepts: Vec<PendingAcceptEx> = {
        let mut q = st
            .pending_accepts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(q.len());
        for item in q.drain(..) {
            if item.listen_sock == sock || item.accept_sock == sock {
                out.push(item);
            } else {
                keep.push(item);
            }
        }
        *q = keep;
        out
    };
    for p in cancelled_accepts {
        complete_socket_overlapped(
            p.listen_sock as usize,
            p.overlapped as *mut c_void,
            STATUS_CANCELLED_NT,
            0,
            true,
        );
    }

    let cancelled_recvs: Vec<PendingWsaRecv> = {
        let mut q = st
            .pending_recvs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(q.len());
        for item in q.drain(..) {
            if item.sock == sock {
                out.push(item);
            } else {
                keep.push(item);
            }
        }
        *q = keep;
        out
    };
    for r in cancelled_recvs {
        complete_socket_overlapped(
            sock as usize,
            r.overlapped as *mut c_void,
            STATUS_CANCELLED_NT,
            0,
            true,
        );
    }

    st.completion_modes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(sock as usize));

    if let Some(peer) = peer_sock {
        notify_socket_readable(ws, peer, rec);
    }
}

/// Cancels pending overlapped socket operations matching `sock` (and optional `overlapped`).
pub fn cancel_socket_io(sock: u64, overlapped: *const c_void) -> usize {
    let st = &default_os_ext().uv_ext;
    let target_ov = overlapped as usize;
    let cancelled_accepts: Vec<PendingAcceptEx> = {
        let mut q = st
            .pending_accepts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(q.len());
        for item in q.drain(..) {
            if item.listen_sock == sock && (target_ov == 0 || item.overlapped == target_ov) {
                out.push(item);
            } else {
                keep.push(item);
            }
        }
        *q = keep;
        out
    };
    let mut count = 0usize;
    for p in cancelled_accepts {
        complete_socket_overlapped(
            p.listen_sock as usize,
            p.overlapped as *mut c_void,
            STATUS_CANCELLED_NT,
            0,
            true,
        );
        count += 1;
    }

    let cancelled_recvs: Vec<PendingWsaRecv> = {
        let mut q = st
            .pending_recvs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(q.len());
        for item in q.drain(..) {
            if item.sock == sock && (target_ov == 0 || item.overlapped == target_ov) {
                out.push(item);
            } else {
                keep.push(item);
            }
        }
        *q = keep;
        out
    };
    for r in cancelled_recvs {
        complete_socket_overlapped(
            sock as usize,
            r.overlapped as *mut c_void,
            STATUS_CANCELLED_NT,
            0,
            true,
        );
        count += 1;
    }
    count
}

uv_abi_fn!(pub hle_ws2_accept_ex(
    s_listen_socket: usize,
    s_accept_socket: usize,
    lp_output_buffer: *mut c_void,
    dw_receive_data_length: u32,
    dw_local_address_length: u32,
    dw_remote_address_length: u32,
    lpdw_bytes_received: *mut u32,
    lp_overlapped: *mut c_void,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    let rec = st.recorder_clone();
    rec.record_hle_call(WS2_32_DLL, "AcceptEx", HleCallDisposition::Handled);
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);

    if !is_valid_guest_mut_ptr(lp_overlapped) {
        ws.set_last_error(WSAEINVAL);
        st.set_last_error(WSAEINVAL as u32);
        return 0;
    }
    if is_valid_guest_mut_ptr(lpdw_bytes_received) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lpdw_bytes_received, 0) };
    }
    if dw_receive_data_length > 0 && !is_valid_guest_mut_ptr(lp_output_buffer) {
        ws.set_last_error(WSAEFAULT);
        st.set_last_error(WSAEFAULT as u32);
        return 0;
    }
    let pending = PendingAcceptEx {
        listen_sock: s_listen_socket as u64,
        accept_sock: s_accept_socket as u64,
        output_buffer: lp_output_buffer as usize,
        recv_data_len: dw_receive_data_length,
        local_addr_len: dw_local_address_length,
        remote_addr_len: dw_remote_address_length,
        overlapped: lp_overlapped as usize,
    };
    match ws.try_pop_accept_into(s_listen_socket as u64, s_accept_socket as u64, &rec) {
        Ok((local, remote)) => {
            write_accept_ex_addrs(&pending, local, remote);
            let skip = skip_iocp_on_success(s_listen_socket);
            complete_socket_overlapped(s_listen_socket, lp_overlapped, 0, 0, !skip);
            ws.set_last_error(WSA_SUCCESS);
            st.set_last_error(ERROR_SUCCESS);
            1
        }
        Err(WSAEWOULDBLOCK) => {
            complete_socket_overlapped(s_listen_socket, lp_overlapped, STATUS_PENDING_NT, 0, false);
            st.pending_accepts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(pending);
            // Re-check after insert so a concurrent connect cannot miss the wakeup.
            let _ = try_complete_pending_accept(ws, s_listen_socket as u64, &rec);
            ws.set_last_error(ERROR_IO_PENDING as i32);
            st.set_last_error(ERROR_IO_PENDING);
            0
        }
        Err(err) => {
            ws.set_last_error(err);
            st.set_last_error(err as u32);
            0
        }
    }
});

uv_abi_fn!(pub hle_ws2_connect_ex(
    s: usize,
    name: *const u8,
    namelen: i32,
    lp_send_buffer: *const c_void,
    dw_send_data_length: u32,
    lpdw_bytes_sent: *mut u32,
    lp_overlapped: *mut c_void,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    let rec = st.recorder_clone();
    rec.record_hle_call(WS2_32_DLL, "ConnectEx", HleCallDisposition::Handled);
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);

    if !is_valid_guest_mut_ptr(lp_overlapped) {
        ws.set_last_error(WSAEINVAL);
        st.set_last_error(WSAEINVAL as u32);
        return 0;
    }
    if is_valid_guest_mut_ptr(lpdw_bytes_sent) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lpdw_bytes_sent, 0) };
    }
    let Some(sa) = parse_sockaddr_arg(name, namelen) else {
        ws.set_last_error(WSAEINVAL);
        st.set_last_error(WSAEINVAL as u32);
        return 0;
    };
    if dw_send_data_length > 0 && !is_valid_guest_ptr(lp_send_buffer) {
        ws.set_last_error(WSAEFAULT);
        st.set_last_error(WSAEFAULT as u32);
        return 0;
    }

    if ws.connect(s as u64, sa, &rec) != 0 {
        let err = ws.get_last_error();
        st.set_last_error(err as u32);
        return 0;
    }

    let mut sent = 0u32;
    if dw_send_data_length > 0 {
        // SAFETY: Validated non-null readable buffer of `dw_send_data_length` bytes.
        let slice = unsafe {
            std::slice::from_raw_parts(lp_send_buffer.cast::<u8>(), dw_send_data_length as usize)
        };
        let n = ws.send(s as u64, slice, &rec);
        if n > 0 {
            sent = n as u32;
        }
    }
    if is_valid_guest_mut_ptr(lpdw_bytes_sent) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lpdw_bytes_sent, sent) };
    }

    on_socket_connect_complete(ws, s as u64, &rec);
    if sent > 0 {
        if let Some(peer) = ws.peer_socket(s as u64) {
            notify_socket_readable(ws, peer, &rec);
        }
    }

    let skip = skip_iocp_on_success(s);
    if skip {
        complete_socket_overlapped(s, lp_overlapped, 0, sent, false);
        ws.set_last_error(WSA_SUCCESS);
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        complete_socket_overlapped(s, lp_overlapped, 0, sent, true);
        ws.set_last_error(ERROR_IO_PENDING as i32);
        st.set_last_error(ERROR_IO_PENDING);
        0
    }
});

uv_abi_fn!(pub hle_ws2_get_accept_ex_sockaddrs(
    lp_output_buffer: *mut c_void,
    dw_receive_data_length: u32,
    dw_local_address_length: u32,
    dw_remote_address_length: u32,
    local_sockaddr: *mut *mut u8,
    local_sockaddr_length: *mut i32,
    remote_sockaddr: *mut *mut u8,
    remote_sockaddr_length: *mut i32,
) -> () {
    let st = &default_os_ext().uv_ext;
    st.record_call(
        WS2_32_DLL,
        "GetAcceptExSockaddrs",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_output_buffer) {
        return;
    }
    let base = lp_output_buffer.cast::<u8>();
    // SAFETY: Caller supplies `lpOutputBuffer` written by `AcceptEx`.
    unsafe {
        let local_ptr = base.add(dw_receive_data_length as usize);
        let remote_ptr = local_ptr.add(dw_local_address_length as usize);
        let local_fam = ptr::read_unaligned(local_ptr.cast::<u16>()) as i32;
        let remote_fam = ptr::read_unaligned(remote_ptr.cast::<u16>()) as i32;
        let local_sz = if local_fam == AF_INET6 { 28i32 } else { 16i32 };
        let remote_sz = if remote_fam == AF_INET6 { 28i32 } else { 16i32 };
        if is_valid_guest_mut_ptr(local_sockaddr) {
            ptr::write_unaligned(local_sockaddr, local_ptr);
        }
        if is_valid_guest_mut_ptr(local_sockaddr_length) {
            ptr::write_unaligned(
                local_sockaddr_length,
                local_sz.min(dw_local_address_length as i32),
            );
        }
        if is_valid_guest_mut_ptr(remote_sockaddr) {
            ptr::write_unaligned(remote_sockaddr, remote_ptr);
        }
        if is_valid_guest_mut_ptr(remote_sockaddr_length) {
            ptr::write_unaligned(
                remote_sockaddr_length,
                remote_sz.min(dw_remote_address_length as i32),
            );
        }
    }
});

uv_abi_fn!(pub hle_ws2_disconnect_ex(
    h_socket: usize,
    lp_overlapped: *mut c_void,
    _dw_flags: u32,
    _dw_reserved: u32,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    let rec = st.recorder_clone();
    rec.record_hle_call(WS2_32_DLL, "DisconnectEx", HleCallDisposition::Handled);
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);
    let peer = ws.peer_socket(h_socket as u64);
    if ws.shutdown(h_socket as u64, 2, &rec) != 0 {
        let err = ws.get_last_error();
        st.set_last_error(err as u32);
        return 0;
    }
    if let Some(p) = peer {
        notify_socket_readable(ws, p, &rec);
    }
    if is_valid_guest_mut_ptr(lp_overlapped) {
        let skip = skip_iocp_on_success(h_socket);
        complete_socket_overlapped(h_socket, lp_overlapped, 0, 0, !skip);
    }
    ws.set_last_error(WSA_SUCCESS);
    st.set_last_error(ERROR_SUCCESS);
    1
});

uv_abi_fn!(pub hle_ws2_wsa_ioctl(
    s: usize,
    dw_io_control_code: u32,
    lpv_in_buffer: *const c_void,
    cb_in_buffer: u32,
    lpv_out_buffer: *mut c_void,
    cb_out_buffer: u32,
    lpcb_bytes_returned: *mut u32,
    lp_overlapped: *mut c_void,
    _lp_completion_routine: *const c_void,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    let rec = st.recorder_clone();
    rec.record_hle_call(WS2_32_DLL, "WSAIoctl", HleCallDisposition::Handled);
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);

    if (lp_overlapped.is_null() && !is_valid_guest_mut_ptr(lpcb_bytes_returned))
        || (!lpcb_bytes_returned.is_null() && !is_valid_guest_mut_ptr(lpcb_bytes_returned))
        || (cb_in_buffer > 0 && !is_valid_guest_ptr(lpv_in_buffer))
        || (cb_out_buffer > 0 && !is_valid_guest_mut_ptr(lpv_out_buffer))
    {
        ws.set_last_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if ws
        .get_sock_opt(s as u64, SOL_SOCKET, SO_TYPE, &rec)
        .is_err()
    {
        return SOCKET_ERROR;
    }
    if !lpcb_bytes_returned.is_null() {
        unsafe { ptr::write_unaligned(lpcb_bytes_returned, 0) };
    }

    match dw_io_control_code {
        SIO_BASE_HANDLE | SIO_BSP_HANDLE | SIO_BSP_HANDLE_SELECT | SIO_BSP_HANDLE_POLL => {
            if !lpcb_bytes_returned.is_null() {
                unsafe { ptr::write_unaligned(lpcb_bytes_returned, 8) };
            }
            if cb_out_buffer < 8 || !is_valid_guest_mut_ptr(lpv_out_buffer) {
                ws.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            unsafe { ptr::write_unaligned(lpv_out_buffer.cast::<u64>(), s as u64) };
            ws.set_last_error(WSA_SUCCESS);
            0
        }
        code if code == FIONBIO as u32 => {
            if cb_in_buffer < 4 || !is_valid_guest_ptr(lpv_in_buffer) {
                ws.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            let val = unsafe { ptr::read_unaligned(lpv_in_buffer.cast::<u32>()) };
            match ws.ioctlsocket(s as u64, FIONBIO, val, &rec) {
                Ok(_) => 0,
                Err(_) => SOCKET_ERROR,
            }
        }
        code if code == FIONREAD as u32 => {
            if cb_out_buffer < 4 || !is_valid_guest_mut_ptr(lpv_out_buffer) {
                ws.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            match ws.ioctlsocket(s as u64, FIONREAD, 0, &rec) {
                Ok(val) => {
                    unsafe {
                        ptr::write_unaligned(lpv_out_buffer.cast::<u32>(), val);
                        if !lpcb_bytes_returned.is_null() {
                            ptr::write_unaligned(lpcb_bytes_returned, 4);
                        }
                    }
                    0
                }
                Err(_) => SOCKET_ERROR,
            }
        }
        SIO_UDP_CONNRESET | SIO_UDP_NETRESET => {
            if cb_in_buffer < 4 || !is_valid_guest_ptr(lpv_in_buffer) {
                ws.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            ws.set_last_error(WSA_SUCCESS);
            0
        }
        SIO_GET_EXTENSION_FUNCTION_POINTER => {
            if cb_in_buffer < 16
                || !is_valid_guest_ptr(lpv_in_buffer)
                || cb_out_buffer < 8
                || !is_valid_guest_mut_ptr(lpv_out_buffer)
            {
                ws.set_last_error(WSAEFAULT);
                st.set_last_error(WSAEFAULT as u32);
                return SOCKET_ERROR;
            }
            // SAFETY: Validated 16-byte GUID input and 8-byte function pointer output.
            let guid = unsafe { std::slice::from_raw_parts(lpv_in_buffer.cast::<u8>(), 16) };
            let fn_addr: usize = match guid {
                g if g == WSAID_ACCEPTEX => hle_ws2_accept_ex as *const () as usize,
                g if g == WSAID_CONNECTEX => hle_ws2_connect_ex as *const () as usize,
                g if g == WSAID_GETACCEPTEXSOCKADDRS => {
                    hle_ws2_get_accept_ex_sockaddrs as *const () as usize
                }
                g if g == WSAID_DISCONNECTEX => hle_ws2_disconnect_ex as *const () as usize,
                _ => {
                    ws.set_last_error(WSAEOPNOTSUPP);
                    st.set_last_error(WSAEOPNOTSUPP as u32);
                    return SOCKET_ERROR;
                }
            };
            // SAFETY: Validated writable 8-byte output buffer.
            unsafe {
                ptr::write_unaligned(lpv_out_buffer.cast::<u64>(), fn_addr as u64);
                if !lpcb_bytes_returned.is_null() {
                    ptr::write_unaligned(lpcb_bytes_returned, 8);
                }
            }
            ws.set_last_error(WSA_SUCCESS);
            st.set_last_error(ERROR_SUCCESS);
            0
        }
        SIO_TCP_INITIAL_RTO => {
            if cb_in_buffer < 4 || !is_valid_guest_ptr(lpv_in_buffer) {
                ws.set_last_error(WSAEFAULT);
                st.set_last_error(WSAEFAULT as u32);
                return SOCKET_ERROR;
            }
            ws.set_last_error(WSA_SUCCESS);
            st.set_last_error(ERROR_SUCCESS);
            0
        }
        SIO_KEEPALIVE_VALS => {
            if cb_in_buffer < 12 || !is_valid_guest_ptr(lpv_in_buffer) {
                ws.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            ws.set_last_error(WSA_SUCCESS);
            0
        }
        _ => {
            ws.set_last_error(WSAEOPNOTSUPP);
            SOCKET_ERROR
        }
    }
});

uv_abi_fn!(pub hle_ws2_wsa_send(
    s: usize,
    lp_buffers: *const WsaBuf,
    dw_buffer_count: u32,
    lp_number_of_bytes_sent: *mut u32,
    _dw_flags: u32,
    lp_overlapped: *mut c_void,
    _lp_completion_routine: *const c_void,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    let rec = st.recorder_clone();
    rec.record_hle_call(WS2_32_DLL, "WSASend", HleCallDisposition::Handled);
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);

    if lp_overlapped.is_null() && !is_valid_guest_mut_ptr(lp_number_of_bytes_sent) {
        ws.set_last_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if dw_buffer_count > 1024 || (dw_buffer_count > 0 && !is_valid_guest_ptr(lp_buffers)) {
        ws.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }

    let mut gathered = Vec::new();
    for i in 0..(dw_buffer_count as usize) {
        let wb = unsafe { ptr::read_unaligned(lp_buffers.add(i)) };
        if wb.len > 0 {
            if !is_valid_guest_ptr(wb.buf) {
                ws.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            let chunk = unsafe { std::slice::from_raw_parts(wb.buf, wb.len as usize) };
            gathered.extend_from_slice(chunk);
        }
    }

    let sent = ws.send(s as u64, &gathered, &rec);
    if sent < 0 {
        st.set_last_error(ws.get_last_error() as u32);
        return SOCKET_ERROR;
    }
    if is_valid_guest_mut_ptr(lp_number_of_bytes_sent) {
        unsafe { ptr::write_unaligned(lp_number_of_bytes_sent, sent as u32) };
    }
    if let Some(peer) = ws.peer_socket(s as u64) {
        notify_socket_readable(ws, peer, &rec);
    }
    if is_valid_guest_mut_ptr(lp_overlapped) {
        let skip = skip_iocp_on_success(s);
        complete_socket_overlapped(s, lp_overlapped, 0, sent as u32, !skip);
    }
    ws.set_last_error(WSA_SUCCESS);
    st.set_last_error(ERROR_SUCCESS);
    0
});

uv_abi_fn!(pub hle_ws2_wsa_recv(
    s: usize,
    lp_buffers: *const WsaBuf,
    dw_buffer_count: u32,
    lp_number_of_bytes_recvd: *mut u32,
    lp_flags: *mut u32,
    lp_overlapped: *mut c_void,
    _lp_completion_routine: *const c_void,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    let rec = st.recorder_clone();
    rec.record_hle_call(WS2_32_DLL, "WSARecv", HleCallDisposition::Handled);
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);

    if lp_overlapped.is_null() && !is_valid_guest_mut_ptr(lp_number_of_bytes_recvd) {
        ws.set_last_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if !lp_flags.is_null() && !is_valid_guest_mut_ptr(lp_flags) {
        ws.set_last_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if dw_buffer_count > 1024 || (dw_buffer_count > 0 && !is_valid_guest_ptr(lp_buffers)) {
        ws.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }

    let mut total_cap: usize = 0;
    for i in 0..(dw_buffer_count as usize) {
        // SAFETY: `lp_buffers` validated for `dw_buffer_count` elements.
        let wb = unsafe { ptr::read_unaligned(lp_buffers.add(i)) };
        if wb.len > 0 {
            if !is_valid_guest_mut_ptr(wb.buf) {
                ws.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            total_cap = total_cap.saturating_add(wb.len as usize);
        }
    }

    if is_valid_guest_mut_ptr(lp_overlapped) {
        if ws.socket_family(s as u64).is_none() {
            ws.set_last_error(WSAENOTSOCK);
            st.set_last_error(WSAENOTSOCK as u32);
            return SOCKET_ERROR;
        }
        if !ws.has_readable_or_eof(s as u64) {
            let mut bufs_meta = Vec::new();
            if total_cap > 0 {
                for i in 0..(dw_buffer_count as usize) {
                    // SAFETY: `lp_buffers` validated above.
                    let wb = unsafe { ptr::read_unaligned(lp_buffers.add(i)) };
                    if wb.len > 0 {
                        bufs_meta.push((wb.buf as usize, wb.len as usize));
                    }
                }
            }
            if is_valid_guest_mut_ptr(lp_flags) {
                // SAFETY: Validated non-null writable pointer.
                unsafe { ptr::write_unaligned(lp_flags, 0) };
            }
            complete_socket_overlapped(s, lp_overlapped, STATUS_PENDING_NT, 0, false);
            st.pending_recvs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(PendingWsaRecv {
                    sock: s as u64,
                    bufs: bufs_meta,
                    overlapped: lp_overlapped as usize,
                });
            // Re-check after insert so a concurrent send/close cannot miss the wakeup.
            notify_socket_readable(ws, s as u64, &rec);
            ws.set_last_error(ERROR_IO_PENDING as i32);
            st.set_last_error(ERROR_IO_PENDING);
            return SOCKET_ERROR;
        }
        if total_cap == 0 {
            if is_valid_guest_mut_ptr(lp_number_of_bytes_recvd) {
                // SAFETY: Validated non-null writable pointer.
                unsafe { ptr::write_unaligned(lp_number_of_bytes_recvd, 0) };
            }
            if is_valid_guest_mut_ptr(lp_flags) {
                // SAFETY: Validated non-null writable pointer.
                unsafe { ptr::write_unaligned(lp_flags, 0) };
            }
            let skip = skip_iocp_on_success(s);
            complete_socket_overlapped(s, lp_overlapped, 0, 0, !skip);
            ws.set_last_error(WSA_SUCCESS);
            st.set_last_error(ERROR_SUCCESS);
            return 0;
        }
    }

    let data = match ws.recv(s as u64, total_cap, &rec) {
        Ok(bytes) => bytes,
        Err(err) => {
            st.set_last_error(err as u32);
            return SOCKET_ERROR;
        }
    };
    let mut offset = 0usize;
    for i in 0..(dw_buffer_count as usize) {
        if offset >= data.len() {
            break;
        }
        // SAFETY: `lp_buffers` and `wb.buf` validated above.
        let wb = unsafe { ptr::read_unaligned(lp_buffers.add(i)) };
        let take = (wb.len as usize).min(data.len() - offset);
        if take > 0 {
            unsafe { ptr::copy_nonoverlapping(data.as_ptr().add(offset), wb.buf, take) };
            offset += take;
        }
    }
    if is_valid_guest_mut_ptr(lp_number_of_bytes_recvd) {
        // SAFETY: Validated non-null writable pointer.
        unsafe { ptr::write_unaligned(lp_number_of_bytes_recvd, offset as u32) };
    }
    if is_valid_guest_mut_ptr(lp_flags) {
        // SAFETY: Validated non-null writable pointer.
        unsafe { ptr::write_unaligned(lp_flags, 0) };
    }
    if is_valid_guest_mut_ptr(lp_overlapped) {
        let skip = skip_iocp_on_success(s);
        complete_socket_overlapped(s, lp_overlapped, 0, offset as u32, !skip);
    }
    ws.set_last_error(WSA_SUCCESS);
    st.set_last_error(ERROR_SUCCESS);
    0
});

uv_abi_fn!(pub hle_ws2_wsa_duplicate_socket_w(
    s: usize,
    _dw_process_id: u32,
    lp_protocol_info: *mut u8,
) -> i32 {
    let st = &default_os_ext().uv_ext;
    let rec = st.recorder_clone();
    rec.record_hle_call(
        WS2_32_DLL,
        "WSADuplicateSocketW",
        HleCallDisposition::Handled,
    );
    let ws_guard = st
        .attached_winsock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ws = ws_guard.as_deref().unwrap_or(&st.fallback_winsock);
    if !is_valid_guest_mut_ptr(lp_protocol_info) {
        ws.set_last_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    let sock_type = match ws.get_sock_opt(s as u64, SOL_SOCKET, SO_TYPE, &rec) {
        Ok(bytes) if bytes.len() >= 4 => {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        }
        Ok(_) => 1,
        Err(_) => return SOCKET_ERROR,
    };
    // WSAPROTOCOL_INFOW is 628 bytes on Win64.
    const WSAPROTOCOL_INFOW_SIZE: usize = 628;
    // SAFETY: Caller supplies a `WSAPROTOCOL_INFOW`-sized writable buffer.
    unsafe { ptr::write_bytes(lp_protocol_info, 0, WSAPROTOCOL_INFOW_SIZE) };
    let proto = if sock_type == 2 { 17i32 } else { 6i32 };
    unsafe {
        // iVersion = 2 (offset 72), iAddressFamily = AF_INET(2) (offset 76),
        // iSocketType (offset 84), iProtocol (offset 88).
        ptr::write_unaligned(lp_protocol_info.add(72).cast::<i32>(), 2);
        ptr::write_unaligned(lp_protocol_info.add(76).cast::<i32>(), 2);
        ptr::write_unaligned(lp_protocol_info.add(84).cast::<i32>(), sock_type);
        ptr::write_unaligned(lp_protocol_info.add(88).cast::<i32>(), proto);
    }
    ws.set_last_error(0);
    0
});

// ---- Classification & Export Lookup ----

/// Classifies Win64 OS imports implemented by `uv_ext`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (NTDLL_DLL, "NtCreateFile" | "NtDeviceIoControlFile" | "NtCancelIoFileEx") => {
            Some(ImportResolution::HleImplemented)
        }
        (ADVAPI32_DLL, "CredWriteW" | "CredReadW" | "CredDeleteW" | "CredFree") => {
            Some(ImportResolution::HleImplemented)
        }
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "LockFileEx"
            | "UnlockFile"
            | "UnlockFileEx"
            | "SetFileCompletionNotificationModes"
            | "CreateHardLinkW"
            | "GetBinaryTypeW",
        ) => Some(ImportResolution::HleImplemented),
        (USER32_DLL, "SendMessageTimeoutW") => Some(ImportResolution::HleImplemented),
        (WS2_32_DLL | WSOCK32_DLL, "WSAIoctl" | "WSASend" | "WSARecv" | "WSADuplicateSocketW") => {
            Some(ImportResolution::HleImplemented)
        }
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (NTDLL_DLL, "NtCreateFile") => hle_nt_create_file as *const () as usize,
        (NTDLL_DLL, "NtDeviceIoControlFile") => hle_nt_device_io_control_file as *const () as usize,
        (NTDLL_DLL, "NtCancelIoFileEx") => hle_nt_cancel_io_file_ex as *const () as usize,

        (ADVAPI32_DLL, "CredWriteW") => hle_cred_write_w as *const () as usize,
        (ADVAPI32_DLL, "CredReadW") => hle_cred_read_w as *const () as usize,
        (ADVAPI32_DLL, "CredDeleteW") => hle_cred_delete_w as *const () as usize,
        (ADVAPI32_DLL, "CredFree") => hle_cred_free as *const () as usize,

        (KERNEL32_DLL | KERNELBASE_DLL, "LockFileEx") => hle_lock_file_ex as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "UnlockFile") => hle_unlock_file as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "UnlockFileEx") => hle_unlock_file_ex as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SetFileCompletionNotificationModes") => {
            hle_set_file_completion_notification_modes as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateHardLinkW") => {
            hle_create_hard_link_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetBinaryTypeW") => {
            hle_get_binary_type_w as *const () as usize
        }

        (USER32_DLL, "SendMessageTimeoutW") => hle_send_message_timeout_w as *const () as usize,

        (WS2_32_DLL | WSOCK32_DLL, "WSAIoctl") => hle_ws2_wsa_ioctl as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSASend") => hle_ws2_wsa_send as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSARecv") => hle_ws2_wsa_recv as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSADuplicateSocketW") => {
            hle_ws2_wsa_duplicate_socket_w as *const () as usize
        }

        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::lookup_win64_os_export;
    use crate::winsock_sandbox::{
        SandboxSockAddr, AF_INET, IPPROTO_TCP, SOCK_STREAM, WINSOCK_VERSION_2_2,
    };
    use al_loader::ImportSymbol;

    static UV_EXT_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn utf16z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn uv_ext_all_15_symbols_classify_and_lookup() {
        let symbols = [
            ("ntdll.dll", "NtCreateFile"),
            ("ntdll.dll", "NtDeviceIoControlFile"),
            ("ntdll.dll", "NtCancelIoFileEx"),
            ("advapi32.dll", "CredWriteW"),
            ("advapi32.dll", "CredReadW"),
            ("advapi32.dll", "CredDeleteW"),
            ("advapi32.dll", "CredFree"),
            ("kernel32.dll", "LockFileEx"),
            ("kernel32.dll", "UnlockFile"),
            ("kernel32.dll", "SetFileCompletionNotificationModes"),
            ("kernel32.dll", "CreateHardLinkW"),
            ("kernel32.dll", "GetBinaryTypeW"),
            ("user32.dll", "SendMessageTimeoutW"),
            ("ws2_32.dll", "WSAIoctl"),
            ("ws2_32.dll", "WSASend"),
        ];
        for (dll, sym) in symbols {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned()
                    }
                ),
                ImportResolution::HleImplemented,
                "classification mismatch for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup missing for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn uv_ext_credentials_roundtrip_and_free() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = UV_EXT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.uv_ext.reset();

        let target = utf16z("uv:https://pypi.org");
        let user = utf16z("token-user");
        let comment = utf16z("sandboxed");
        let secret = b"secret-token-value".to_vec();
        let kw = utf16z("scope");
        let mut attr_val = b"read".to_vec();
        let mut attr = CredentialAttributeW {
            keyword: kw.as_ptr().cast_mut(),
            flags: 1,
            value_size: attr_val.len() as u32,
            value: attr_val.as_mut_ptr(),
        };
        let cred = CredentialW {
            flags: 0,
            cred_type: 1,
            target_name: target.as_ptr().cast_mut(),
            comment: comment.as_ptr().cast_mut(),
            last_written: 42,
            credential_blob_size: secret.len() as u32,
            credential_blob: secret.as_ptr().cast_mut(),
            persist: 2,
            attribute_count: 1,
            attributes: &mut attr,
            target_alias: ptr::null_mut(),
            user_name: user.as_ptr().cast_mut(),
        };

        unsafe {
            assert_eq!(hle_cred_write_w(&cred, 0), 1);
            let mut out: *mut CredentialW = ptr::null_mut();
            assert_eq!(hle_cred_read_w(target.as_ptr(), 1, 0, &mut out), 1);
            assert!(!out.is_null());
            let read_cred = ptr::read_unaligned(out);
            assert_eq!(read_cred.credential_blob_size, secret.len() as u32);
            let read_blob = std::slice::from_raw_parts(
                read_cred.credential_blob,
                read_cred.credential_blob_size as usize,
            );
            assert_eq!(read_blob, secret.as_slice());
            assert_eq!(
                read_wstr_bounded(read_cred.user_name, 64).as_deref(),
                Some("token-user")
            );
            assert_eq!(read_cred.attribute_count, 1);
            let read_attr = ptr::read_unaligned(read_cred.attributes);
            assert_eq!(
                read_wstr_bounded(read_attr.keyword, 64).as_deref(),
                Some("scope")
            );
            hle_cred_free(out.cast());

            assert_eq!(hle_cred_delete_w(target.as_ptr(), 1, 0), 1);
            assert_eq!(hle_cred_read_w(target.as_ptr(), 1, 0, &mut out), 0);
            assert!(out.is_null());
            assert_eq!(os_ext.uv_ext.last_error(), ERROR_NOT_FOUND);
        }
    }

    #[test]
    fn uv_ext_nt_file_afd_locks_hardlink_and_binary_type() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = UV_EXT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.uv_ext.reset();

        let dir = std::env::temp_dir().join(format!("al_uv_ext_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");

        let vfs = VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(1)));
        vfs.mount_root("C:", &dir).expect("mount");
        os_ext.uv_ext.attach_vfs(Arc::new(vfs));

        // 1. NtCreateFile for \Device\Afd\Endpoint + SetFileCompletionNotificationModes + NtDeviceIoControlFile + NtCancelIoFileEx
        let afd_units: Vec<u16> = r"\Device\Afd\Endpoint".encode_utf16().collect();
        let afd_us = UnicodeString {
            length: (afd_units.len() * 2) as u16,
            maximum_length: (afd_units.len() * 2) as u16,
            buffer: afd_units.as_ptr(),
        };
        let afd_oa = ObjectAttributes {
            length: size_of::<ObjectAttributes>() as u32,
            root_directory: 0,
            object_name: &afd_us,
            attributes: 0,
            security_descriptor: 0,
            security_quality_of_service: 0,
        };
        let mut afd_handle: *mut c_void = ptr::null_mut();
        let mut iosb = IoStatusBlock::default();
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut afd_handle,
                    0x8000_0000,
                    &afd_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    0,
                    1,
                    0,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
            assert!(!afd_handle.is_null());
            assert_eq!(iosb.information, FILE_OPENED_INFO);
            assert_eq!(
                hle_set_file_completion_notification_modes(
                    afd_handle,
                    FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE
                ),
                1
            );
            assert_eq!(
                hle_nt_device_io_control_file(
                    afd_handle,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut iosb,
                    FSCTL_SET_SPARSE,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(
                hle_nt_cancel_io_file_ex(afd_handle, ptr::null(), &mut iosb),
                NTSTATUS_SUCCESS
            );
        }

        // 2. NtCreateFile on VFS path + LockFileEx / UnlockFile + CreateHardLinkW + GetBinaryTypeW
        let pe_path = dir.join("sample.exe");
        let mut pe_stub = vec![0u8; 256];
        pe_stub[0] = b'M';
        pe_stub[1] = b'Z';
        pe_stub[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe_stub[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe_stub[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        fs::write(&pe_path, &pe_stub).expect("write pe stub");

        let file_units: Vec<u16> = r"\??\C:\sample.exe".encode_utf16().collect();
        let file_us = UnicodeString {
            length: (file_units.len() * 2) as u16,
            maximum_length: (file_units.len() * 2) as u16,
            buffer: file_units.as_ptr(),
        };
        let file_oa = ObjectAttributes {
            length: size_of::<ObjectAttributes>() as u32,
            root_directory: 0,
            object_name: &file_us,
            attributes: 0,
            security_descriptor: 0,
            security_quality_of_service: 0,
        };
        let mut fh1: *mut c_void = ptr::null_mut();
        let mut fh2: *mut c_void = ptr::null_mut();
        let mut ov = Overlapped::default();
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut fh1,
                    0xC000_0000,
                    &file_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    0,
                    1,
                    0,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(
                hle_nt_create_file(
                    &mut fh2,
                    0xC000_0000,
                    &file_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    0,
                    1,
                    0,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(
                hle_lock_file_ex(
                    fh1,
                    LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                    0,
                    64,
                    0,
                    &mut ov
                ),
                1
            );
            assert_eq!(
                hle_lock_file_ex(
                    fh2,
                    LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                    0,
                    64,
                    0,
                    &mut ov
                ),
                0
            );
            assert_eq!(os_ext.uv_ext.last_error(), ERROR_LOCK_VIOLATION);
            assert_eq!(hle_unlock_file(fh1, 0, 0, 64, 0), 1);

            let link_w = utf16z(r"C:\linked.exe");
            let orig_w = utf16z(r"C:\sample.exe");
            assert_eq!(
                hle_create_hard_link_w(link_w.as_ptr(), orig_w.as_ptr(), ptr::null()),
                1
            );

            let mut bin_type = 0u32;
            assert_eq!(hle_get_binary_type_w(link_w.as_ptr(), &mut bin_type), 1);
            assert_eq!(bin_type, SCS_64BIT_BINARY);

            let mut msg_res = 0usize;
            assert_eq!(
                hle_send_message_timeout_w(
                    0xFFFFusize as *mut c_void,
                    0x001A,
                    0,
                    0,
                    0,
                    100,
                    &mut msg_res
                ),
                1
            );
            assert_eq!(msg_res, 1);
        }

        os_ext.uv_ext.reset();
        os_ext.uv_ext.detach_runtime_hooks();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn uv_ext_wsa_ioctl_and_wsa_send_on_sandbox() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = UV_EXT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let os_ext = default_os_ext();
        os_ext.uv_ext.reset();
        let ws = Arc::new(WinsockSandbox::new());
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "uv-ext-ws",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec)
            .expect("wsa startup");

        let listener = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(listener, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            0
        );
        assert_eq!(ws.listen(listener, 4, &rec), 0);
        let addr = ws.bound_addr(listener).expect("bound addr");
        let client = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(ws.connect(client, addr, &rec), 0);
        let (server, _) = ws.accept(listener, &rec).expect("accept");

        os_ext.uv_ext.attach_winsock(Arc::clone(&ws));
        unsafe {
            let mut base_sock = 0u64;
            let mut bytes = 0u32;
            assert_eq!(
                hle_ws2_wsa_ioctl(
                    client as usize,
                    SIO_BASE_HANDLE,
                    ptr::null(),
                    0,
                    (&raw mut base_sock).cast(),
                    8,
                    &mut bytes,
                    ptr::null_mut(),
                    ptr::null(),
                ),
                0
            );
            assert_eq!(base_sock, client);
            assert_eq!(bytes, 8);

            let mut part1 = *b"hello ";
            let mut part2 = *b"uv";
            let bufs = [
                WsaBuf {
                    len: part1.len() as u32,
                    buf: part1.as_mut_ptr(),
                },
                WsaBuf {
                    len: part2.len() as u32,
                    buf: part2.as_mut_ptr(),
                },
            ];
            let mut sent = 0u32;
            assert_eq!(
                hle_ws2_wsa_send(
                    client as usize,
                    bufs.as_ptr(),
                    2,
                    &mut sent,
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                ),
                0
            );
            assert_eq!(sent, 8);
            let received = ws.recv(server, 16, &rec).expect("recv");
            assert_eq!(received, b"hello uv");
        }
        os_ext.uv_ext.detach_runtime_hooks();
    }

    #[test]
    fn uv_ext_file_lock_key_isolation_and_close_cleanup() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = UV_EXT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        struct HooksResetGuard;
        impl Drop for HooksResetGuard {
            fn drop(&mut self) {
                default_os_ext().uv_ext.reset();
                set_runtime_hooks(None);
            }
        }
        static HOOKS: UvExtRuntimeHooks = UvExtRuntimeHooks {
            resolve_host_path: |_| None,
            open_file_handle: |_, _, _| Err(5),
            open_afd_handle: || Err(5),
            is_known_file_handle: |h| matches!(h, 0x5101..=0x5103),
            file_lock_key: |h| match h {
                0x5101 | 0x5102 => Some("C:\\sandbox\\cache_a.db".to_owned()),
                0x5103 => Some("C:\\sandbox\\cache_b.db".to_owned()),
                _ => None,
            },
            cancel_io_ex: |_, _| Ok(()),
            send_message_w: |_, _, _, _| 0,
            set_last_error: |_| {},
            post_iocp_completion: |_, _, _, _| {},
        };
        let os_ext = default_os_ext();
        os_ext.uv_ext.reset();
        set_runtime_hooks(Some(&HOOKS));
        let _hooks_guard = HooksResetGuard;
        assert!(os_ext
            .uv_ext
            .lock_file_range(0x5101usize as *mut c_void, 0x4000_0010, 510, true));
        // Distinct host files never collide at the same byte range.
        assert!(os_ext
            .uv_ext
            .lock_file_range(0x5103usize as *mut c_void, 0x4000_0010, 510, true));
        // Same host file still conflicts on exclusive lock until released.
        assert!(!os_ext.uv_ext.lock_file_range(
            0x5102usize as *mut c_void,
            0x4000_0010,
            510,
            false
        ));
        os_ext.uv_ext.release_handle_locks(0x5101usize);
        assert!(os_ext
            .uv_ext
            .lock_file_range(0x5102usize as *mut c_void, 0x4000_0010, 510, true));
    }

    #[test]
    fn uv_ext_wsa_ioctl_extensions_acceptex_connectex_iocp_echo() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = UV_EXT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        static COMPLETIONS: Mutex<Vec<(usize, usize, u64, u32)>> = Mutex::new(Vec::new());
        fn record_iocp(sock: usize, ov: *mut c_void, status: u64, bytes: u32) {
            unsafe {
                let ov_u64 = ov.cast::<u64>();
                ptr::write_unaligned(ov_u64, status);
                ptr::write_unaligned(ov_u64.add(1), u64::from(bytes));
            }
            COMPLETIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((sock, ov as usize, status, bytes));
        }
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                default_os_ext().uv_ext.reset();
                default_os_ext().uv_ext.detach_runtime_hooks();
                set_runtime_hooks(None);
            }
        }
        static HOOKS: UvExtRuntimeHooks = UvExtRuntimeHooks {
            resolve_host_path: |_| None,
            open_file_handle: |_, _, _| Err(5),
            open_afd_handle: || Err(5),
            is_known_file_handle: |_| false,
            file_lock_key: |_| None,
            cancel_io_ex: |_, _| Ok(()),
            send_message_w: |_, _, _, _| 0,
            set_last_error: |_| {},
            post_iocp_completion: record_iocp,
        };
        COMPLETIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let os_ext = default_os_ext();
        os_ext.uv_ext.reset();
        set_runtime_hooks(Some(&HOOKS));
        let _reset = ResetGuard;

        let ws = Arc::new(WinsockSandbox::new());
        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "uv-ext-iocp",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        ws.wsa_startup(WINSOCK_VERSION_2_2, &rec)
            .expect("wsa startup");
        os_ext.uv_ext.attach_winsock(Arc::clone(&ws));

        let listener = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(listener, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            0
        );
        assert_eq!(ws.listen(listener, 4, &rec), 0);
        let listen_addr = ws.bound_addr(listener).expect("bound addr");
        let accept_sock = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        let client_sock = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
        assert_eq!(
            ws.bind(client_sock, SandboxSockAddr::ipv4([127, 0, 0, 1], 0), &rec),
            0
        );

        unsafe {
            // Query all 4 extension function pointers via WSAIoctl.
            for (guid, expected) in [
                (WSAID_ACCEPTEX, hle_ws2_accept_ex as *const () as u64),
                (WSAID_CONNECTEX, hle_ws2_connect_ex as *const () as u64),
                (
                    WSAID_GETACCEPTEXSOCKADDRS,
                    hle_ws2_get_accept_ex_sockaddrs as *const () as u64,
                ),
                (
                    WSAID_DISCONNECTEX,
                    hle_ws2_disconnect_ex as *const () as u64,
                ),
            ] {
                let mut fn_ptr = 0u64;
                let mut ret = 0u32;
                assert_eq!(
                    hle_ws2_wsa_ioctl(
                        listener as usize,
                        SIO_GET_EXTENSION_FUNCTION_POINTER,
                        guid.as_ptr().cast(),
                        16,
                        (&raw mut fn_ptr).cast(),
                        8,
                        &mut ret,
                        ptr::null_mut(),
                        ptr::null(),
                    ),
                    0
                );
                assert_eq!(ret, 8);
                assert_eq!(fn_ptr, expected);
            }

            // SO_PROTOCOL_INFOW reports XP1_IFS_HANDLES.
            let proto_info = ws
                .get_sock_opt(listener, SOL_SOCKET, 0x2005, &rec)
                .expect("proto info");
            assert_eq!(proto_info.len(), 628);
            let svc_flags =
                u32::from_le_bytes([proto_info[0], proto_info[1], proto_info[2], proto_info[3]]);
            assert_ne!(svc_flags & 0x0002_0000, 0);

            // Post pending AcceptEx before any client connects.
            let mut accept_buf = [0u8; 256];
            let mut accept_ov = Overlapped::default();
            let mut bytes = 0u32;
            assert_eq!(
                hle_ws2_accept_ex(
                    listener as usize,
                    accept_sock as usize,
                    accept_buf.as_mut_ptr().cast(),
                    0,
                    64,
                    64,
                    &mut bytes,
                    (&raw mut accept_ov).cast(),
                ),
                0
            );
            assert_eq!(ws.get_last_error(), ERROR_IO_PENDING as i32);
            assert_eq!(accept_ov.internal as u64, STATUS_PENDING_NT);

            // ConnectEx completes both ConnectEx and the waiting AcceptEx on IOCP.
            let mut sa_bytes = [0u8; 16];
            sa_bytes[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
            sa_bytes[2..4].copy_from_slice(&listen_addr.port().to_be_bytes());
            sa_bytes[4..8].copy_from_slice(&[127, 0, 0, 1]);
            let mut conn_ov = Overlapped::default();
            assert_eq!(
                hle_ws2_connect_ex(
                    client_sock as usize,
                    sa_bytes.as_ptr(),
                    16,
                    ptr::null(),
                    0,
                    &mut bytes,
                    (&raw mut conn_ov).cast(),
                ),
                0
            );
            assert_eq!(accept_ov.internal, 0);
            assert_eq!(conn_ov.internal, 0);

            // GetAcceptExSockaddrs decodes local and remote pointers.
            let mut loc_ptr: *mut u8 = ptr::null_mut();
            let mut loc_len = 0i32;
            let mut rem_ptr: *mut u8 = ptr::null_mut();
            let mut rem_len = 0i32;
            hle_ws2_get_accept_ex_sockaddrs(
                accept_buf.as_mut_ptr().cast(),
                0,
                64,
                64,
                &mut loc_ptr,
                &mut loc_len,
                &mut rem_ptr,
                &mut rem_len,
            );
            assert_eq!(loc_len, 16);
            assert_eq!(rem_len, 16);
            assert_eq!(loc_ptr, accept_buf.as_mut_ptr());
            assert_eq!(rem_ptr, accept_buf.as_mut_ptr().add(64));

            // Zero-byte overlapped WSARecv waits with ERROR_IO_PENDING until WSASend wakes it.
            let mut zero_byte = [0u8; 1];
            let zbuf = WsaBuf {
                len: 0,
                buf: zero_byte.as_mut_ptr(),
            };
            let mut recv_ov = Overlapped::default();
            let mut flags = 0u32;
            assert_eq!(
                hle_ws2_wsa_recv(
                    accept_sock as usize,
                    &zbuf,
                    1,
                    &mut bytes,
                    &mut flags,
                    (&raw mut recv_ov).cast(),
                    ptr::null(),
                ),
                SOCKET_ERROR
            );
            assert_eq!(ws.get_last_error(), ERROR_IO_PENDING as i32);

            let mut msg = *b"ping-iocp";
            let sbuf = WsaBuf {
                len: msg.len() as u32,
                buf: msg.as_mut_ptr(),
            };
            let mut send_ov = Overlapped::default();
            assert_eq!(
                hle_ws2_wsa_send(
                    client_sock as usize,
                    &sbuf,
                    1,
                    &mut bytes,
                    0,
                    (&raw mut send_ov).cast(),
                    ptr::null(),
                ),
                0
            );
            assert_eq!(bytes, 9);
            assert_eq!(recv_ov.internal, 0);

            // Sync WSARecv drains the payload.
            let mut rx = [0u8; 16];
            let rbuf = WsaBuf {
                len: rx.len() as u32,
                buf: rx.as_mut_ptr(),
            };
            assert_eq!(
                hle_ws2_wsa_recv(
                    accept_sock as usize,
                    &rbuf,
                    1,
                    &mut bytes,
                    &mut flags,
                    ptr::null_mut(),
                    ptr::null(),
                ),
                0
            );
            assert_eq!(&rx[..bytes as usize], b"ping-iocp");

            // Closing a preallocated accept socket cancels its pending AcceptEx on IOCP.
            let spare_accept = ws.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP, &rec);
            let mut cancel_ov = Overlapped::default();
            assert_eq!(
                hle_ws2_accept_ex(
                    listener as usize,
                    spare_accept as usize,
                    accept_buf.as_mut_ptr().cast(),
                    0,
                    64,
                    64,
                    &mut bytes,
                    (&raw mut cancel_ov).cast(),
                ),
                0
            );
            on_socket_closed(&ws, spare_accept, None, &rec);
            assert_eq!(cancel_ov.internal as u64, STATUS_CANCELLED_NT);

            // DisconnectEx succeeds cleanly.
            let mut disc_ov = Overlapped::default();
            assert_eq!(
                hle_ws2_disconnect_ex(client_sock as usize, (&raw mut disc_ov).cast(), 0, 0,),
                1
            );
            assert_eq!(disc_ov.internal, 0);
        }

        let comps = COMPLETIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            comps.len() >= 5,
            "expected IOCP completions, got {}",
            comps.len()
        );
    }

    #[test]
    fn nt_create_file_directory_flag_creates_dirs_and_enforces_type() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _uv_guard = UV_EXT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().uv_ext;
        st.reset();
        let dir = std::env::temp_dir().join(format!("al_nt_create_dir_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            1,
        ))));
        vfs.mount_root("C:\\", &dir).expect("mount C:");
        set_runtime_hooks(None);
        st.attach_vfs(vfs);

        let make_oa = |units: &[u16]| -> (UnicodeString, ObjectAttributes) {
            let us = UnicodeString {
                length: (units.len() * 2) as u16,
                maximum_length: (units.len() * 2) as u16,
                buffer: units.as_ptr(),
            };
            let oa = ObjectAttributes {
                length: size_of::<ObjectAttributes>() as u32,
                root_directory: 0,
                object_name: ptr::null(),
                attributes: 0,
                security_descriptor: 0,
                security_quality_of_service: 0,
            };
            (us, oa)
        };

        let mut iosb = IoStatusBlock {
            status: 0,
            information: 0,
        };
        let mut h: *mut c_void = ptr::null_mut();

        // 1. FILE_CREATE + FILE_DIRECTORY_FILE creates a real directory, not a 0-byte file.
        let cache_units: Vec<u16> = r"\??\C:\zig-cache".encode_utf16().collect();
        let (us, mut oa) = make_oa(&cache_units);
        oa.object_name = &us;
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x0010_0001,
                    &oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    2, // FILE_CREATE
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
        }
        assert!(dir.join("zig-cache").is_dir());
        assert_eq!(iosb.information, FILE_CREATED_INFO);

        // 2. Repeating FILE_CREATE on existing dir returns STATUS_OBJECT_NAME_COLLISION.
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x0010_0001,
                    &oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    2, // FILE_CREATE
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                STATUS_OBJECT_NAME_COLLISION_NT
            );
        }

        // 3. FILE_OPEN_IF on existing dir returns FILE_OPENED_INFO.
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x0010_0001,
                    &oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    3, // FILE_OPEN_IF
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
        }
        assert_eq!(iosb.information, FILE_OPENED_INFO);

        // 4. FILE_NON_DIRECTORY_FILE on existing dir returns STATUS_FILE_IS_A_DIRECTORY.
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x8000_0000,
                    &oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    1, // FILE_OPEN
                    FILE_NON_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                STATUS_FILE_IS_A_DIRECTORY_NT
            );
        }

        // 5. FILE_OPEN_IF + FILE_DIRECTORY_FILE creates nested child directory.
        let sub_units: Vec<u16> = r"\??\C:\zig-cache\h".encode_utf16().collect();
        let (sub_us, mut sub_oa) = make_oa(&sub_units);
        sub_oa.object_name = &sub_us;
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x0010_0001,
                    &sub_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    3, // FILE_OPEN_IF
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
        }
        assert!(dir.join("zig-cache").join("h").is_dir());
        assert_eq!(iosb.information, FILE_CREATED_INFO);

        // 6. FILE_OPEN + FILE_DIRECTORY_FILE on missing child returns OBJECT_NAME_NOT_FOUND,
        //    and on missing parent returns OBJECT_PATH_NOT_FOUND.
        let missing_units: Vec<u16> = r"\??\C:\missing-dir".encode_utf16().collect();
        let (missing_us, mut missing_oa) = make_oa(&missing_units);
        missing_oa.object_name = &missing_us;
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x0010_0001,
                    &missing_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    1, // FILE_OPEN
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                STATUS_OBJECT_NAME_NOT_FOUND_NT
            );
        }
        let missing_parent_units: Vec<u16> = r"\??\C:\no-parent\child".encode_utf16().collect();
        let (mp_us, mut mp_oa) = make_oa(&missing_parent_units);
        mp_oa.object_name = &mp_us;
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x0010_0001,
                    &mp_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    1, // FILE_OPEN
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                STATUS_OBJECT_PATH_NOT_FOUND_NT
            );
        }

        // 7. FILE_OPEN + FILE_DIRECTORY_FILE on regular file returns STATUS_NOT_A_DIRECTORY.
        let file_path = dir.join("plain.txt");
        fs::write(&file_path, b"abc").expect("write plain.txt");
        let plain_units: Vec<u16> = r"\??\C:\plain.txt".encode_utf16().collect();
        let (plain_us, mut plain_oa) = make_oa(&plain_units);
        plain_oa.object_name = &plain_us;
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x0010_0001,
                    &plain_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    1, // FILE_OPEN
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                STATUS_NOT_A_DIRECTORY_NT
            );
        }

        // 8. Relative NtCreateFile with root_directory != 0 creates subdirectories and files.
        let mut cache_h: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut cache_h,
                    0x0010_0001,
                    &oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    1, // FILE_OPEN
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
        }
        let rel_dir_units: Vec<u16> = "rel-sub".encode_utf16().collect();
        let (rel_dir_us, mut rel_dir_oa) = make_oa(&rel_dir_units);
        rel_dir_oa.root_directory = cache_h as usize;
        rel_dir_oa.object_name = &rel_dir_us;
        let mut rel_dir_h: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut rel_dir_h,
                    0x0010_0001,
                    &rel_dir_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    3, // FILE_OPEN_IF
                    FILE_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
        }
        assert!(dir.join("zig-cache").join("rel-sub").is_dir());
        assert_eq!(iosb.information, FILE_CREATED_INFO);

        let rel_file_units: Vec<u16> = "entry.txt".encode_utf16().collect();
        let (rel_file_us, mut rel_file_oa) = make_oa(&rel_file_units);
        rel_file_oa.root_directory = rel_dir_h as usize;
        rel_file_oa.object_name = &rel_file_us;
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0xC000_0000,
                    &rel_file_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    2, // FILE_CREATE
                    FILE_NON_DIRECTORY_FILE,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_SUCCESS
            );
        }
        assert!(dir
            .join("zig-cache")
            .join("rel-sub")
            .join("entry.txt")
            .is_file());

        // Traversal via '..' and invalid root_directory handle are rejected.
        let esc_units: Vec<u16> = r"..\escape".encode_utf16().collect();
        let (esc_us, mut esc_oa) = make_oa(&esc_units);
        esc_oa.root_directory = cache_h as usize;
        esc_oa.object_name = &esc_us;
        unsafe {
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x8000_0000,
                    &esc_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    1,
                    0,
                    ptr::null(),
                    0,
                ),
                STATUS_ACCESS_DENIED_NT
            );
            esc_oa.root_directory = 0xDEAD_BEEF;
            assert_eq!(
                hle_nt_create_file(
                    &mut h,
                    0x8000_0000,
                    &esc_oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    1,
                    0,
                    ptr::null(),
                    0,
                ),
                NTSTATUS_INVALID_HANDLE
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nt_set_information_file_rename_and_disposition() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        set_runtime_hooks(None);

        let dir = std::env::temp_dir().join(format!(
            "al_uv_nt_set_info_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("out")).expect("create out dir");

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root(r"T:\", &dir).expect("mount T:");
        let st = &default_os_ext().uv_ext;
        st.attach_vfs(vfs);

        let make_oa = |units: &[u16]| {
            let us = UnicodeString {
                length: (units.len() * 2) as u16,
                maximum_length: (units.len() * 2) as u16,
                buffer: units.as_ptr(),
            };
            let oa = ObjectAttributes {
                length: size_of::<ObjectAttributes>() as u32,
                root_directory: 0,
                object_name: ptr::null(),
                attributes: 0,
                security_descriptor: 0,
                security_quality_of_service: 0,
            };
            (us, oa)
        };
        let open_path = |guest: &str, disp: u32, opts: u32| -> *mut c_void {
            let units: Vec<u16> = guest.encode_utf16().collect();
            let (us, mut oa) = make_oa(&units);
            oa.object_name = &us;
            let mut h: *mut c_void = ptr::null_mut();
            let mut iosb = IoStatusBlock::default();
            let rc = unsafe {
                hle_nt_create_file(
                    &mut h,
                    0xC000_0000,
                    &oa,
                    &mut iosb,
                    ptr::null(),
                    0,
                    7,
                    disp,
                    opts,
                    ptr::null(),
                    0,
                )
            };
            assert_eq!(rc, NTSTATUS_SUCCESS, "open failed for {guest}");
            h
        };
        let make_rename_buf = |flags: u32, root_dir: usize, name: &str| -> Vec<u8> {
            let units: Vec<u16> = name.encode_utf16().collect();
            let name_bytes = units.len() * 2;
            let total = (20 + name_bytes).max(24);
            let mut buf = vec![0u8; total];
            buf[0..4].copy_from_slice(&flags.to_le_bytes());
            buf[8..16].copy_from_slice(&root_dir.to_le_bytes());
            buf[16..20].copy_from_slice(&(name_bytes as u32).to_le_bytes());
            for (i, u) in units.iter().enumerate() {
                buf[20 + i * 2..20 + i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
            buf
        };

        // 1. Rename via cli_batch5_ext forwarder with NT \??\ path (class 10).
        fs::write(dir.join("tmp_a.obj"), b"coff-a").expect("write tmp_a");
        let h_a = open_path(r"\??\T:\tmp_a.obj", 1, FILE_NON_DIRECTORY_FILE);
        let mut iosb = IoStatusBlock::default();
        let short_buf = [0u8; 16];
        assert_eq!(
            unsafe {
                super::super::cli_batch5_ext::hle_nt_set_information_file(
                    h_a,
                    (&mut iosb as *mut IoStatusBlock).cast::<u64>(),
                    short_buf.as_ptr(),
                    short_buf.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            STATUS_INFO_LENGTH_MISMATCH_NT
        );
        let rename_abs = make_rename_buf(0, 0, r"\??\T:\out\add_win.obj");
        assert_eq!(
            unsafe {
                super::super::cli_batch5_ext::hle_nt_set_information_file(
                    h_a,
                    (&mut iosb as *mut IoStatusBlock).cast::<u64>(),
                    rename_abs.as_ptr(),
                    rename_abs.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert!(!dir.join("tmp_a.obj").exists());
        assert_eq!(
            fs::read(dir.join("out").join("add_win.obj")).expect("read renamed"),
            b"coff-a"
        );

        // Self-rename is a no-op returning SUCCESS.
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_a,
                    &mut iosb,
                    rename_abs.as_ptr(),
                    rename_abs.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            NTSTATUS_SUCCESS
        );

        // 2. ReplaceIfExists + RootDirectory + FileRenameInformationEx (Zig flags 0x42 / 0x43).
        fs::write(dir.join("tmp_b.obj"), b"coff-b").expect("write tmp_b");
        let h_b = open_path(r"\??\T:\tmp_b.obj", 1, FILE_NON_DIRECTORY_FILE);
        let h_out = open_path(r"\??\T:\out", 1, FILE_DIRECTORY_FILE);
        let no_replace = make_rename_buf(0x42, h_out as usize, "add_win.obj");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    no_replace.as_ptr(),
                    no_replace.len() as u32,
                    FILE_RENAME_INFORMATION_EX_CLASS,
                )
            },
            STATUS_OBJECT_NAME_COLLISION_NT
        );
        let with_replace = make_rename_buf(0x43, h_out as usize, "add_win.obj");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    with_replace.as_ptr(),
                    with_replace.len() as u32,
                    FILE_RENAME_INFORMATION_EX_CLASS,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert!(!dir.join("tmp_b.obj").exists());
        assert_eq!(
            fs::read(dir.join("out").join("add_win.obj")).expect("read replaced"),
            b"coff-b"
        );

        // 3. Traversal, drive prefix under RootDirectory, and invalid RootDirectory fail cleanly.
        let esc_rel = make_rename_buf(0, h_out as usize, r"..\escape.obj");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    esc_rel.as_ptr(),
                    esc_rel.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            STATUS_ACCESS_DENIED_NT
        );
        let drv_rel = make_rename_buf(0, h_out as usize, r"C:\escape.obj");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    drv_rel.as_ptr(),
                    drv_rel.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            STATUS_ACCESS_DENIED_NT
        );
        let bad_root = make_rename_buf(0, 0xDEAD_BEEF, "nope.obj");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    bad_root.as_ptr(),
                    bad_root.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            NTSTATUS_INVALID_HANDLE
        );
        let esc_abs = make_rename_buf(0, 0, r"\??\T:\..\escape.obj");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    esc_abs.as_ptr(),
                    esc_abs.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            STATUS_ACCESS_DENIED_NT
        );

        // 4. Directory rename & non-empty dir collision / file-vs-dir mismatch.
        fs::create_dir_all(dir.join("dir_src")).expect("create dir_src");
        fs::write(dir.join("dir_src").join("child.txt"), b"x").expect("write child");
        let h_dir_src = open_path(r"\??\T:\dir_src", 1, FILE_DIRECTORY_FILE);
        let rename_dir_over_file = make_rename_buf(0x43, h_out as usize, "add_win.obj");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_dir_src,
                    &mut iosb,
                    rename_dir_over_file.as_ptr(),
                    rename_dir_over_file.len() as u32,
                    FILE_RENAME_INFORMATION_EX_CLASS,
                )
            },
            STATUS_NOT_A_DIRECTORY_NT
        );
        let rename_dir = make_rename_buf(0, 0, r"\??\T:\dir_dst");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_dir_src,
                    &mut iosb,
                    rename_dir.as_ptr(),
                    rename_dir.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert!(!dir.join("dir_src").exists());
        assert!(dir.join("dir_dst").join("child.txt").is_file());

        // Overwriting a non-empty directory fails with STATUS_DIRECTORY_NOT_EMPTY.
        fs::create_dir_all(dir.join("dir_other")).expect("create dir_other");
        let h_dir_other = open_path(r"\??\T:\dir_other", 1, FILE_DIRECTORY_FILE);
        let overwrite_nonempty = make_rename_buf(1, 0, r"\??\T:\dir_dst");
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_dir_other,
                    &mut iosb,
                    overwrite_nonempty.as_ptr(),
                    overwrite_nonempty.len() as u32,
                    FILE_RENAME_INFORMATION_CLASS,
                )
            },
            STATUS_DIRECTORY_NOT_EMPTY_NT
        );

        // 5. FileDispositionInformation (13) and FileDispositionInformationEx (64).
        let del_false = [0u8];
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    del_false.as_ptr(),
                    1,
                    FILE_DISPOSITION_INFORMATION_CLASS,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert!(dir.join("out").join("add_win.obj").exists());
        let del_ex_flags = (FILE_DISPOSITION_DELETE | 0x02 | 0x10).to_le_bytes();
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_b,
                    &mut iosb,
                    del_ex_flags.as_ptr(),
                    4,
                    FILE_DISPOSITION_INFORMATION_EX_CLASS,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert!(!dir.join("out").join("add_win.obj").exists());

        // Non-empty directory delete fails; empty directory delete succeeds.
        let del_true = [1u8];
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_dir_src,
                    &mut iosb,
                    del_true.as_ptr(),
                    1,
                    FILE_DISPOSITION_INFORMATION_CLASS,
                )
            },
            STATUS_DIRECTORY_NOT_EMPTY_NT
        );
        assert_eq!(
            unsafe {
                hle_nt_set_information_file(
                    h_dir_other,
                    &mut iosb,
                    del_true.as_ptr(),
                    1,
                    FILE_DISPOSITION_INFORMATION_CLASS,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert!(!dir.join("dir_other").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cng_device_ioctl_fills_csprng_and_rejects_non_cng_handle() {
        let st = &default_os_ext().uv_ext;
        let cng_h = st.open_cng_handle() as *mut c_void;
        let mut iosb = IoStatusBlock {
            status: usize::MAX,
            information: 0,
        };
        let mut buf1 = [0u8; 32];
        let mut buf2 = [0u8; 32];
        assert_eq!(
            unsafe {
                hle_nt_device_io_control_file(
                    cng_h,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut iosb,
                    IOCTL_KSEC_RANDOM_FILL_BUFFER,
                    ptr::null(),
                    0,
                    buf1.as_mut_ptr().cast(),
                    buf1.len() as u32,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert_eq!(iosb.status, NTSTATUS_SUCCESS as usize);
        assert_eq!(iosb.information, 32);

        assert_eq!(
            unsafe {
                hle_nt_device_io_control_file(
                    cng_h,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut iosb,
                    IOCTL_KSEC_RNG,
                    ptr::null(),
                    0,
                    buf2.as_mut_ptr().cast(),
                    buf2.len() as u32,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert_eq!(iosb.information, 32);
        assert_ne!(buf1, [0u8; 32]);
        assert_ne!(buf1, buf2);

        let fake_afd_h = 0x5555_0001usize;
        st.register_fallback_handle(fake_afd_h);
        assert_eq!(
            unsafe {
                hle_nt_device_io_control_file(
                    fake_afd_h as *mut c_void,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut iosb,
                    IOCTL_KSEC_RANDOM_FILL_BUFFER,
                    ptr::null(),
                    0,
                    buf1.as_mut_ptr().cast(),
                    buf1.len() as u32,
                )
            },
            NTSTATUS_INVALID_HANDLE
        );
    }
}
