//! Sandboxed pure-Rust Win64 HLE extensions closing remaining non-WGL standalone Linux
//! gaps for `bgfx` (`msvcrt.dll`, `kernel32.dll`) and `wgpu-native` (`setupapi.dll`,
//! `kernel32.dll`, `oleaut32.dll`, `user32.dll`, `vcruntime140.dll`, and `api-ms-win-crt-*`
//! via `ucrtbase.dll`), with zero external crates and zero host process or filesystem escapes.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/crt-alphabetical-function-reference
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/psapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-geterrorinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getclassinfoexa

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_NO_MORE_ITEMS, ERROR_SUCCESS, E_INVALIDARG, E_POINTER, S_FALSE, S_OK,
};
use crate::vfs::VfsRouter;
use crate::window::WindowRuntime;
use al_core::{FlightRecorder, HleCallDisposition};
#[cfg(test)]
use std::cell::RefCell;
use std::cell::{Cell, UnsafeCell};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::mem::size_of;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::ThreadId;
use std::time::{SystemTime, UNIX_EPOCH};

macro_rules! bw_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK / UCRT contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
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

const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";
const USER32_DLL: &str = "user32.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";

const EBADF: i32 = 9;
const EACCES: i32 = 13;
const EEXIST: i32 = 17;
const ENOENT: i32 = 2;
const EINVAL: i32 = 22;
const EDOM: i32 = 33;
const ERANGE: i32 = 34;
const ENOTEMPTY: i32 = 41;
const EILSEQ: i32 = 42;

const STILL_ACTIVE: u32 = 259;
const ERROR_CLASS_DOES_NOT_EXIST: u32 = 1411;
const ERROR_INVALID_DATA: u32 = 13;

const LARGE_PAGE_MIN_BYTES: usize = 2 * 1024 * 1024;
const MAX_TIME64_SECS: i64 = 32_535_215_999; // 3000-12-31 23:59:59 UTC
const PROCESS_OPEN_HANDLE_BASE: usize = 0x4000_0001;
const STANDALONE_DEFAULT_MODULE: usize = 0x0001_4000_0000;
const SETUPAPI_DEVINFO_BASE: usize = 0x5345_0001;
const STANDALONE_FD_BASE: i32 = 0x1000;

const HANDLE_FLAGS_VALID_MASK: u32 = 0x0000_0003; // INHERIT (1) | PROTECT_FROM_CLOSE (2)
const SEM_VALID_MASK: u32 = 0x0001 | 0x0002 | 0x0004 | 0x8000;

const PROC_THREAD_ATTR_MAGIC: u64 = 0x414C_5054_414C_0001;
const PROC_THREAD_ATTR_HEADER_BYTES: usize = 32;
const PROC_THREAD_ATTR_ENTRY_BYTES: usize = 24;
const PROC_THREAD_ATTR_MAX_COUNT: u32 = 1024;
const PROCESS_INFO_BYTES: usize = 24;
const SP_DEVINFO_DATA_BYTES: u32 = 32;

/// Win64 UCRT/MSVCRT `struct tm` layout (36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrtTm {
    pub tm_sec: i32,
    pub tm_min: i32,
    pub tm_hour: i32,
    pub tm_mday: i32,
    pub tm_mon: i32,
    pub tm_year: i32,
    pub tm_wday: i32,
    pub tm_yday: i32,
    pub tm_isdst: i32,
}

const _: () = assert!(size_of::<CrtTm>() == 36);

/// Win64 `WNDCLASSEXA` layout (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WndClassExA {
    pub cb_size: u32,
    pub style: u32,
    pub lpfn_wnd_proc: usize,
    pub cb_cls_extra: i32,
    pub cb_wnd_extra: i32,
    pub h_instance: usize,
    pub h_icon: usize,
    pub h_cursor: usize,
    pub hbr_background: usize,
    pub lpsz_menu_name: usize,
    pub lpsz_class_name: usize,
    pub h_icon_sm: usize,
}

const _: () = assert!(size_of::<WndClassExA>() == 80);

/// Win64 `SP_DEVINFO_DATA` prefix layout (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpDevinfoData {
    pub cb_size: u32,
    pub class_guid: [u8; 16],
    pub dev_inst: u32,
    pub reserved: usize,
}

const _: () = assert!(size_of::<SpDevinfoData>() == 32);

/// Win64 MSVC `__type_info_node` layout (16-byte `_SLIST_HEADER`).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TypeInfoNode {
    pub header: [u64; 2],
}

const _: () = assert!(size_of::<TypeInfoNode>() == 16);

/// Window class metadata returned by active runtime hooks for `GetClassInfoExA`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeWindowClassMeta {
    pub atom: u16,
    pub wndproc: usize,
    pub class_name: String,
}

/// Parameters extracted from `CreateProcessW` when `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE` is set.
#[derive(Debug, Clone)]
pub struct ConPtySpawnRequest {
    pub hpcon: usize,
    pub app_name: Option<String>,
    pub cmd_line: Option<String>,
    pub current_dir: Option<String>,
}

/// Win32 `PROCESS_INFORMATION` handles and IDs returned by a ConPTY runtime spawn hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConPtySpawnResult {
    pub h_process: usize,
    pub h_thread: usize,
    pub process_id: u32,
    pub thread_id: u32,
}

/// Callback installed by the runtime to spawn a ConPTY child process on Linux.
pub type SpawnConPtyProcessFn = fn(&ConPtySpawnRequest) -> Result<ConPtySpawnResult, u32>;

/// Runtime hooks bridging `bgfx_wgpu_100` with an active `al-runtime` Linux PE64 execution.
pub struct BgfxWgpuRuntimeHooks {
    pub set_errno: fn(code: i32),
    pub open_osfhandle: fn(osfhandle: isize, flags: i32) -> Result<Option<i32>, i32>,
    pub close_fd: fn(fd: i32) -> Result<bool, i32>,
    pub enum_modules: fn() -> Vec<usize>,
    pub module_base_name: fn(h_module: *mut c_void) -> Option<String>,
    pub mapped_file_guest_path: fn(addr: usize) -> Option<String>,
    pub lookup_window_class: fn(key: Result<&str, u16>) -> Option<RuntimeWindowClassMeta>,
    pub spawn_conpty_process: Option<SpawnConPtyProcessFn>,
    pub get_exit_code_process: Option<fn(usize) -> Option<u32>>,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static BgfxWgpuRuntimeHooks>> = RwLock::new(None);

/// Installs or clears active runtime hooks for `bgfx_wgpu_100`.
pub fn set_runtime_hooks(hooks: Option<&'static BgfxWgpuRuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static BgfxWgpuRuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

thread_local! {
    static TLS_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
    static TLS_LAST_ERRNO: Cell<i32> = const { Cell::new(0) };
    static TLS_THREAD_ERROR_MODE: Cell<u32> = const { Cell::new(0) };
    static TLS_ERROR_INFO: Cell<usize> = const { Cell::new(0) };
    #[cfg(test)]
    static TLS_TEST_VFS: RefCell<Option<Arc<VfsRouter>>> = const { RefCell::new(None) };
    static TLS_LOCALTIME_TM: UnsafeCell<CrtTm> = const {
        UnsafeCell::new(CrtTm {
            tm_sec: 0,
            tm_min: 0,
            tm_hour: 0,
            tm_mday: 1,
            tm_mon: 0,
            tm_year: 70,
            tm_wday: 4,
            tm_yday: 0,
            tm_isdst: 0,
        })
    };
}

#[derive(Debug, Default)]
struct ReentrantCrtLock {
    state: Mutex<(Option<ThreadId>, usize)>,
    cv: Condvar,
}

#[derive(Debug, Clone, Copy)]
struct TrackedOsfFd {
    osfhandle: isize,
    flags: i32,
}

#[derive(Debug, Clone, Copy)]
struct TrackedAttrList {
    capacity: u32,
    count: u32,
}

#[derive(Debug, Clone)]
struct StandaloneClassEntry {
    atom: u16,
    style: u32,
    wndproc: usize,
    h_instance: usize,
}

#[derive(Debug, Clone)]
struct StandaloneModuleEntry {
    base_name: String,
    mapped_guest_path: Option<String>,
}

/// Thread-safe state for `bgfx` and `wgpu-native` Win64 HLE handlers.
#[derive(Debug)]
pub struct BgfxWgpu100State {
    last_errno: AtomicI32,
    last_error_fallback: AtomicU32,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    sandbox_cwd: Mutex<String>,
    crt_locks: Mutex<BTreeMap<i32, Arc<ReentrantCrtLock>>>,
    standalone_fds: Mutex<BTreeMap<i32, TrackedOsfFd>>,
    next_fd: AtomicI32,
    handle_flags: Mutex<BTreeMap<usize, u32>>,
    dll_directory: Mutex<Option<String>>,
    console_hwnd: AtomicUsize,
    attr_lists: Mutex<BTreeMap<usize, TrackedAttrList>>,
    devinfo_sets: Mutex<BTreeMap<usize, u32>>,
    next_devinfo: AtomicUsize,
    test_processes: Mutex<BTreeMap<usize, Option<u32>>>,
    test_modules: Mutex<BTreeMap<usize, StandaloneModuleEntry>>,
    standalone_classes: Mutex<BTreeMap<String, StandaloneClassEntry>>,
    standalone_class_atoms: Mutex<BTreeMap<u16, String>>,
    next_class_atom: AtomicU32,
}

impl Default for BgfxWgpu100State {
    fn default() -> Self {
        Self::new()
    }
}

impl BgfxWgpu100State {
    /// Creates an isolated, sandboxed state container for `bgfx_wgpu_100` handlers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            last_errno: AtomicI32::new(0),
            last_error_fallback: AtomicU32::new(0),
            attached_vfs: RwLock::new(None),
            attached_windows: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            sandbox_cwd: Mutex::new("T:\\".to_owned()),
            crt_locks: Mutex::new(BTreeMap::new()),
            standalone_fds: Mutex::new(BTreeMap::new()),
            next_fd: AtomicI32::new(STANDALONE_FD_BASE),
            handle_flags: Mutex::new(BTreeMap::new()),
            dll_directory: Mutex::new(None),
            console_hwnd: AtomicUsize::new(0),
            attr_lists: Mutex::new(BTreeMap::new()),
            devinfo_sets: Mutex::new(BTreeMap::new()),
            next_devinfo: AtomicUsize::new(SETUPAPI_DEVINFO_BASE),
            test_processes: Mutex::new(BTreeMap::new()),
            test_modules: Mutex::new(BTreeMap::new()),
            standalone_classes: Mutex::new(BTreeMap::new()),
            standalone_class_atoms: Mutex::new(BTreeMap::new()),
            next_class_atom: AtomicU32::new(0xC100),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a sandboxed [`VfsRouter`] for `_wmkdir` / `_wremove` / `_wrmdir`.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Detaches the [`VfsRouter`] attached to `bgfx_wgpu`.
    pub fn detach_vfs(&self) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Attaches a [`WindowRuntime`] instance.
    pub fn attach_windows(&self, windows: Arc<WindowRuntime>) {
        *self
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(windows);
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
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Returns the most recent CRT `errno` recorded in standalone mode.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        self.last_errno.load(Ordering::Relaxed)
    }

    /// Returns the most recent CRT `errno` recorded on the calling thread.
    #[must_use]
    pub fn thread_last_errno() -> i32 {
        TLS_LAST_ERRNO.with(Cell::get)
    }

    /// Returns the most recent Win32 error recorded on the calling thread.
    #[must_use]
    pub fn thread_last_error() -> u32 {
        TLS_LAST_ERROR.with(Cell::get)
    }

    /// Returns the current thread error mode set via `SetThreadErrorMode`.
    #[must_use]
    pub fn current_thread_error_mode() -> u32 {
        TLS_THREAD_ERROR_MODE.with(Cell::get)
    }

    /// Returns the current thread `IErrorInfo*` address without clearing it.
    #[must_use]
    pub fn peek_thread_error_info() -> usize {
        TLS_ERROR_INFO.with(Cell::get)
    }

    /// Sets the sandbox CWD used for relative `_wmkdir` / `_wremove` / `_wrmdir` paths.
    pub fn set_sandbox_cwd(&self, cwd: &str) {
        *self
            .sandbox_cwd
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = cwd.to_owned();
    }

    /// Returns the current sandbox DLL search directory configured via `SetDllDirectoryA`.
    #[must_use]
    pub fn dll_directory(&self) -> Option<String> {
        self.dll_directory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Sets or clears the synthetic console HWND returned by `GetConsoleWindow`.
    pub fn set_console_window(&self, hwnd: usize) {
        self.console_hwnd.store(hwnd, Ordering::Relaxed);
    }

    /// Returns the recorded handle flags from `SetHandleInformation`.
    #[must_use]
    pub fn get_handle_flags(&self, handle: *mut c_void) -> Option<u32> {
        self.handle_flags
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(handle as usize))
            .copied()
    }

    /// Returns active standalone fd count.
    #[must_use]
    pub fn open_fd_count(&self) -> usize {
        self.standalone_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `(osfhandle, flags)` for a standalone fd allocated by `_open_osfhandle`.
    #[must_use]
    pub fn standalone_fd_info(&self, fd: i32) -> Option<(isize, i32)> {
        self.standalone_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&fd)
            .map(|entry| (entry.osfhandle, entry.flags))
    }

    /// Returns active `SetupDiGetClassDevsW` device info set count.
    #[must_use]
    pub fn active_devinfo_count(&self) -> usize {
        self.devinfo_sets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns active `InitializeProcThreadAttributeList` allocation count.
    #[must_use]
    pub fn attr_list_count(&self) -> usize {
        self.attr_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Registers a synthetic process handle for standalone `GetExitCodeProcess` testing.
    pub fn register_test_process(&self, handle: usize, exit_code: Option<u32>) {
        self.test_processes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, exit_code);
    }

    /// Unregisters a synthetic process handle.
    pub fn unregister_test_process(&self, handle: usize) {
        self.test_processes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle);
    }

    /// Registers a synthetic module for standalone `K32*` tests.
    pub fn register_test_module(
        &self,
        h_module: usize,
        base_name: &str,
        mapped_guest_path: Option<&str>,
    ) {
        self.test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                h_module,
                StandaloneModuleEntry {
                    base_name: base_name.to_owned(),
                    mapped_guest_path: mapped_guest_path.map(str::to_owned),
                },
            );
    }

    /// Unregisters a synthetic module.
    pub fn unregister_test_module(&self, h_module: usize) {
        self.test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h_module);
    }

    /// Registers a standalone window class for `GetClassInfoExA` testing.
    pub fn register_standalone_class(
        &self,
        name: &str,
        wndproc: usize,
        style: u32,
        h_instance: usize,
    ) -> u16 {
        let key = name.to_ascii_lowercase();
        let atom = self.next_class_atom.fetch_add(1, Ordering::Relaxed) as u16;
        self.standalone_classes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                key.clone(),
                StandaloneClassEntry {
                    atom,
                    style,
                    wndproc,
                    h_instance,
                },
            );
        self.standalone_class_atoms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(atom, key);
        atom
    }

    /// Unregisters a standalone window class.
    pub fn unregister_standalone_class(&self, name: &str) {
        let key = name.to_ascii_lowercase();
        if let Some(entry) = self
            .standalone_classes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
        {
            self.standalone_class_atoms
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&entry.atom);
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

    fn set_errno(&self, code: i32) {
        self.last_errno.store(code, Ordering::Relaxed);
        TLS_LAST_ERRNO.with(|c| c.set(code));
        if let Some(hooks) = active_hooks() {
            (hooks.set_errno)(code);
        }
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Relaxed);
        TLS_LAST_ERROR.with(|c| c.set(code));
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    pub(super) fn resolve_sandbox_vfs_path(
        &self,
        raw_path: &str,
    ) -> Result<(PathBuf, PathBuf), i32> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(ENOENT);
        }
        if trimmed.starts_with("\\\\") || trimmed.starts_with("//") || trimmed.starts_with("\\??\\")
        {
            return Err(EACCES);
        }
        let norm = trimmed.replace('\\', "/");
        if norm.split('/').any(|seg| seg == "..") {
            return Err(EACCES);
        }
        let guest = if has_drive_prefix(&norm) || norm.starts_with('/') {
            trimmed.to_owned()
        } else {
            let cwd = self
                .sandbox_cwd
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let base = cwd.trim_end_matches(['\\', '/']);
            format!("{base}\\{trimmed}")
        };
        #[cfg(test)]
        if let Some(vfs) = TLS_TEST_VFS.with(|cell| cell.borrow().clone()) {
            return vfs.resolve_guest_path(&guest).map_err(|_| EACCES);
        }
        let vfs_guard = self
            .attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(vfs) = vfs_guard.as_ref() else {
            return Err(EACCES);
        };
        vfs.resolve_guest_path(&guest).map_err(|_| EACCES)
    }

    fn alloc_standalone_fd(&self, osfhandle: isize, flags: i32) -> i32 {
        let fd = self.next_fd.fetch_add(1, Ordering::Relaxed);
        self.standalone_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(fd, TrackedOsfFd { osfhandle, flags });
        fd
    }

    fn lock_crt(&self, locknum: i32) {
        let entry = {
            let mut locks = self
                .crt_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(
                locks
                    .entry(locknum)
                    .or_insert_with(|| Arc::new(ReentrantCrtLock::default())),
            )
        };
        let me = std::thread::current().id();
        let mut guard = entry
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.0.is_some() && guard.0 != Some(me) {
            guard = entry
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.0 = Some(me);
        guard.1 += 1;
    }

    fn unlock_crt(&self, locknum: i32) {
        let entry = {
            let locks = self
                .crt_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            locks.get(&locknum).cloned()
        };
        let Some(entry) = entry else {
            return;
        };
        let me = std::thread::current().id();
        let mut guard = entry
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.0 == Some(me) && guard.1 > 0 {
            guard.1 -= 1;
            if guard.1 == 0 {
                guard.0 = None;
                entry.cv.notify_one();
            }
        }
    }
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

fn has_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn has_unsafe_path_escape(path: &str) -> bool {
    let trimmed = path.trim();
    if trimmed.contains('\0')
        || trimmed.starts_with("\\\\")
        || trimmed.starts_with("//")
        || trimmed.starts_with("\\??\\")
    {
        return true;
    }
    trimmed.replace('\\', "/").split('/').any(|seg| seg == "..")
}

fn map_io_err_to_errno(err: &std::io::Error) -> i32 {
    match err.kind() {
        std::io::ErrorKind::NotFound => ENOENT,
        std::io::ErrorKind::AlreadyExists => EEXIST,
        std::io::ErrorKind::PermissionDenied => EACCES,
        std::io::ErrorKind::DirectoryNotEmpty => ENOTEMPTY,
        _ => EACCES,
    }
}

fn is_valid_process_handle(st: &BgfxWgpu100State, h_process: *mut c_void) -> bool {
    if h_process.is_null() {
        return false;
    }
    let val = h_process as usize;
    val == usize::MAX
        || val == PROCESS_OPEN_HANDLE_BASE
        || st
            .test_processes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&val)
}

fn dos_drive_to_nt_device(drive_upper: u8) -> Option<&'static str> {
    match drive_upper {
        b'C' => Some(r"\Device\HarddiskVolume1"),
        b'D' => Some(r"\Device\HarddiskVolume2"),
        b'T' => Some(r"\Device\HarddiskVolume3"),
        _ => None,
    }
}

fn guest_path_to_nt_device_path(guest_path: &str) -> String {
    let trimmed = guest_path.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        let drive = bytes[0].to_ascii_uppercase();
        if let Some(dev) = dos_drive_to_nt_device(drive) {
            let rest = trimmed[2..].replace('/', "\\");
            if rest.starts_with('\\') {
                return format!("{dev}{rest}");
            }
            return format!("{dev}\\{rest}");
        }
    }
    if trimmed.starts_with('\\') {
        format!(r"\Device\HarddiskVolume3{trimmed}")
    } else {
        format!(r"\Device\HarddiskVolume3\{}", trimmed.replace('/', "\\"))
    }
}

unsafe fn write_cstr_truncated(buf: *mut u8, cap: usize, text: &str) -> u32 {
    if cap == 0 || !is_valid_guest_mut_ptr(buf) {
        return 0;
    }
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(cap.saturating_sub(1));
    // SAFETY: Caller verified `buf` is writable for `cap` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
        *buf.add(copy_len) = 0;
    }
    copy_len as u32
}

unsafe fn write_wstr_truncated(buf: *mut u16, cap_units: usize, text: &str) -> (u32, bool) {
    if cap_units == 0 || !is_valid_guest_mut_ptr(buf) {
        return (0, true);
    }
    let units: Vec<u16> = text.encode_utf16().collect();
    let truncated = units.len() >= cap_units;
    let copy_len = units.len().min(cap_units.saturating_sub(1));
    // SAFETY: Caller verified `buf` is writable for `cap_units` `u16` elements.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buf, copy_len);
        *buf.add(copy_len) = 0;
    }
    (copy_len as u32, truncated)
}

fn unix_secs_to_utc_tm(secs: i64) -> Option<CrtTm> {
    if !(0..=MAX_TIME64_SECS).contains(&secs) {
        return None;
    }
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let tm_hour = (rem / 3600) as i32;
    let tm_min = ((rem % 3600) / 60) as i32;
    let tm_sec = (rem % 60) as i32;
    let tm_wday = (days + 4).rem_euclid(7) as i32;

    // Civil-from-days calendar conversion (Howard Hinnant algorithm).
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

// ---- 1. bgfx msvcrt.dll / ucrtbase.dll Helpers (15 symbols) ----

bw_abi_fn!(pub hle_crt_close(fd: i32) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_close", HleCallDisposition::Handled);
    if fd < 0 {
        st.set_errno(EBADF);
        return -1;
    }
    if matches!(fd, 0..=2) {
        st.set_errno(0);
        return 0;
    }
    if let Some(hooks) = active_hooks() {
        match (hooks.close_fd)(fd) {
            Ok(true) => {
                st.set_errno(0);
                return 0;
            }
            Ok(false) => {}
            Err(err) => {
                st.set_errno(err);
                return -1;
            }
        }
    }
    let removed = st
        .standalone_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&fd)
        .is_some();
    if removed {
        st.set_errno(0);
        0
    } else {
        st.set_errno(EBADF);
        -1
    }
});

bw_abi_fn!(pub hle_crt_open_osfhandle(osfhandle: isize, flags: i32) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_open_osfhandle", HleCallDisposition::Handled);
    if osfhandle == 0 || osfhandle == -1 {
        st.set_errno(EINVAL);
        return -1;
    }
    if let Some(hooks) = active_hooks() {
        match (hooks.open_osfhandle)(osfhandle, flags) {
            Ok(Some(fd)) => {
                st.set_errno(0);
                return fd;
            }
            Ok(None) => {}
            Err(err) => {
                st.set_errno(err);
                return -1;
            }
        }
    }
    let fd = st.alloc_standalone_fd(osfhandle, flags);
    st.set_errno(0);
    fd
});

bw_abi_fn!(pub hle_crt_pipe(pfds: *mut i32, psize: u32, textmode: i32) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(UCRTBASE_DLL, "_pipe", HleCallDisposition::Handled);
    if pfds.is_null() {
        st.set_errno(EINVAL);
        return -1;
    }
    let mut h_read: *mut c_void = ptr::null_mut();
    let mut h_write: *mut c_void = ptr::null_mut();
    // SAFETY: Valid local writable HANDLE slots for `CreatePipe`.
    let created = unsafe {
        default_os_ext()
            .godot_batch3
            .create_pipe(&mut h_read, &mut h_write, ptr::null_mut(), psize)
    };
    if created == 0 || h_read.is_null() || h_write.is_null() {
        st.set_errno(24); // EMFILE
        return -1;
    }
    let rfd = unsafe { hle_crt_open_osfhandle(h_read as isize, textmode) };
    if rfd < 0 {
        st.set_errno(24);
        return -1;
    }
    let wfd = unsafe { hle_crt_open_osfhandle(h_write as isize, textmode) };
    if wfd < 0 {
        let _ = unsafe { hle_crt_close(rfd) };
        st.set_errno(24);
        return -1;
    }
    // SAFETY: Caller supplies a writable `int[2]` array.
    unsafe {
        ptr::write_unaligned(pfds, rfd);
        ptr::write_unaligned(pfds.add(1), wfd);
    }
    st.set_errno(0);
    0
});

bw_abi_fn!(pub hle_crt_lock(locknum: i32) -> () {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_lock", HleCallDisposition::Handled);
    st.lock_crt(locknum);
});

bw_abi_fn!(pub hle_crt_unlock(locknum: i32) -> () {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_unlock", HleCallDisposition::Handled);
    st.unlock_crt(locknum);
});

bw_abi_fn!(pub hle_crt_time64(timer: *mut i64) -> i64 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_time64", HleCallDisposition::Handled);
    if !timer.is_null() && !is_valid_guest_mut_ptr(timer) {
        st.set_errno(EINVAL);
        return -1;
    }
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    if !timer.is_null() {
        // SAFETY: Caller passed a valid writable `int64_t*`.
        unsafe { ptr::write_unaligned(timer, secs) };
    }
    secs
});

bw_abi_fn!(pub hle_crt_localtime64(timer: *const i64) -> *mut CrtTm {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_localtime64", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(timer) {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    }
    // SAFETY: Caller passed a valid readable `int64_t*`.
    let secs = unsafe { ptr::read_unaligned(timer) };
    let Some(tm) = unix_secs_to_utc_tm(secs) else {
        st.set_errno(EINVAL);
        return ptr::null_mut();
    };
    TLS_LOCALTIME_TM.with(|cell| {
        // SAFETY: `TLS_LOCALTIME_TM` is thread-local and only mutated here.
        unsafe {
            *cell.get() = tm;
        }
        cell.get()
    })
});

bw_abi_fn!(pub hle_crt_strtoi64(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> i64 {
    default_os_ext()
        .bgfx_wgpu
        .record_call(MSVCRT_DLL, "_strtoi64", HleCallDisposition::Handled);
    // SAFETY: Identical Win64 ABI contract to `godot_batch4::hle_crt_strtoll`.
    unsafe { super::godot_batch4::hle_crt_strtoll(nptr, endptr, base) }
});

bw_abi_fn!(pub hle_crt_strtoui64(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> u64 {
    default_os_ext()
        .bgfx_wgpu
        .record_call(MSVCRT_DLL, "_strtoui64", HleCallDisposition::Handled);
    // SAFETY: Identical Win64 ABI contract to `godot_batch4::hle_crt_strtoull`.
    unsafe { super::godot_batch4::hle_crt_strtoull(nptr, endptr, base) }
});

bw_abi_fn!(pub hle_crt_wmkdir(dirname: *const u16) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_wmkdir", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(dirname) {
        st.set_errno(EINVAL);
        return -1;
    }
    let Some(raw) = (unsafe { read_wstr_bounded(dirname, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let (_, host_path) = match st.resolve_sandbox_vfs_path(&raw) {
        Ok(paths) => paths,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    match fs::create_dir(&host_path) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

bw_abi_fn!(pub hle_crt_wremove(path: *const u16) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_wremove", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(path) {
        st.set_errno(EINVAL);
        return -1;
    }
    let Some(raw) = (unsafe { read_wstr_bounded(path, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let (_, host_path) = match st.resolve_sandbox_vfs_path(&raw) {
        Ok(paths) => paths,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    match fs::remove_file(&host_path) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

bw_abi_fn!(pub hle_crt_wrmdir(dirname: *const u16) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_wrmdir", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(dirname) {
        st.set_errno(EINVAL);
        return -1;
    }
    let Some(raw) = (unsafe { read_wstr_bounded(dirname, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let (mount_root, host_path) = match st.resolve_sandbox_vfs_path(&raw) {
        Ok(paths) => paths,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    if host_path == mount_root {
        st.set_errno(EACCES);
        return -1;
    }
    match fs::remove_dir(&host_path) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

bw_abi_fn!(pub hle_crt_rmdir(dirname: *const u8) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "_rmdir", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(dirname) {
        st.set_errno(EINVAL);
        return -1;
    }
    let Some(raw) = (unsafe { super::read_cstr_bounded(dirname, 4096) }) else {
        st.set_errno(EINVAL);
        return -1;
    };
    let (mount_root, host_path) = match st.resolve_sandbox_vfs_path(&raw) {
        Ok(paths) => paths,
        Err(err) => {
            st.set_errno(err);
            return -1;
        }
    };
    if host_path == mount_root {
        st.set_errno(EACCES);
        return -1;
    }
    match fs::remove_dir(&host_path) {
        Ok(()) => {
            st.set_errno(0);
            0
        }
        Err(err) => {
            st.set_errno(map_io_err_to_errno(&err));
            -1
        }
    }
});

bw_abi_fn!(pub hle_crt_isprint(c: i32) -> i32 {
    i32::from((0x20..=0x7E).contains(&c))
});

bw_abi_fn!(pub hle_crt_isxdigit(c: i32) -> i32 {
    i32::from(
        (b'0' as i32..=b'9' as i32).contains(&c)
            || (b'A' as i32..=b'F' as i32).contains(&c)
            || (b'a' as i32..=b'f' as i32).contains(&c),
    )
});

bw_abi_fn!(pub hle_crt_mbstowcs(
    wcstr: *mut u16,
    mbstr: *const u8,
    count: usize,
) -> usize {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "mbstowcs", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(mbstr) {
        st.set_errno(EINVAL);
        return usize::MAX;
    }
    let mut raw = Vec::new();
    for i in 0..1_048_576usize {
        // SAFETY: Caller passed a NUL-terminated narrow string `mbstr`.
        let b = unsafe { ptr::read_unaligned(mbstr.add(i)) };
        if b == 0 {
            break;
        }
        raw.push(b);
    }
    let Ok(text) = std::str::from_utf8(&raw) else {
        st.set_errno(EILSEQ);
        return usize::MAX;
    };
    let units: Vec<u16> = text.encode_utf16().collect();
    if wcstr.is_null() {
        return units.len();
    }
    if !is_valid_guest_mut_ptr(wcstr) {
        st.set_errno(EINVAL);
        return usize::MAX;
    }
    let written = units.len().min(count);
    // SAFETY: Caller passed a writable `wcstr` buffer of at least `count` `u16` elements.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), wcstr, written);
        if units.len() < count {
            *wcstr.add(units.len()) = 0;
        }
    }
    written
});

bw_abi_fn!(pub hle_crt_wcstombs(
    mbstr: *mut u8,
    wcstr: *const u16,
    count: usize,
) -> usize {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(MSVCRT_DLL, "wcstombs", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(wcstr) {
        st.set_errno(EINVAL);
        return usize::MAX;
    }
    let mut units = Vec::new();
    for i in 0..1_048_576usize {
        // SAFETY: Caller passed a NUL-terminated wide string `wcstr`.
        let u = unsafe { ptr::read_unaligned(wcstr.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    let mut utf8 = String::with_capacity(units.len());
    for res in char::decode_utf16(units) {
        let Ok(ch) = res else {
            st.set_errno(EILSEQ);
            return usize::MAX;
        };
        utf8.push(ch);
    }
    let bytes = utf8.as_bytes();
    if mbstr.is_null() {
        return bytes.len();
    }
    if !is_valid_guest_mut_ptr(mbstr) {
        st.set_errno(EINVAL);
        return usize::MAX;
    }
    let written = bytes.len().min(count);
    // SAFETY: Caller passed a writable `mbstr` buffer of at least `count` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), mbstr, written);
        if bytes.len() < count {
            *mbstr.add(bytes.len()) = 0;
        }
    }
    written
});

// ---- 2. bgfx kernel32.dll Helpers (14 symbols) ----

unsafe fn sandbox_create_process_denied(
    sym_name: &str,
    lp_process_information: *mut c_void,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(KERNEL32_DLL, sym_name, HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(lp_process_information) {
        // SAFETY: Caller provided writable 24-byte `PROCESS_INFORMATION` buffer.
        unsafe { ptr::write_bytes(lp_process_information.cast::<u8>(), 0, PROCESS_INFO_BYTES) };
    }
    st.set_last_error(ERROR_ACCESS_DENIED);
    0
}

bw_abi_fn!(pub hle_create_process_a(
    _lp_application_name: *const u8,
    _lp_command_line: *mut u8,
    _lp_process_attributes: *mut c_void,
    _lp_thread_attributes: *mut c_void,
    _b_inherit_handles: i32,
    _dw_creation_flags: u32,
    _lp_environment: *mut c_void,
    _lp_current_directory: *const u8,
    _lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    // SAFETY: `lp_process_information` is pointer-validated before zeroing.
    unsafe { sandbox_create_process_denied("CreateProcessA", lp_process_information) }
});

unsafe fn extract_pseudoconsole_from_startupinfoex(
    dw_creation_flags: u32,
    lp_startup_info: *mut c_void,
) -> Option<usize> {
    if (dw_creation_flags & super::conpty_linux::EXTENDED_STARTUPINFO_PRESENT) == 0
        || !is_valid_guest_ptr(lp_startup_info)
    {
        return None;
    }
    let si_base = lp_startup_info.cast::<u8>();
    // STARTUPINFOEXW.StartupInfo.cb is at offset 0; lpAttributeList is at offset 104 (sizeof = 112).
    // SAFETY: Caller supplied a valid `STARTUPINFOEXW` pointer.
    let cb = unsafe { ptr::read_unaligned(si_base.cast::<u32>()) };
    if cb < 112 {
        return None;
    }
    // SAFETY: `cb >= 112`, so offset 104..112 is within bounds.
    let attr_list = unsafe { ptr::read_unaligned(si_base.add(104).cast::<usize>()) };
    if attr_list == 0 || !is_valid_guest_ptr(attr_list as *const c_void) {
        return None;
    }
    let base = attr_list as *const u8;
    // SAFETY: Checking header magic written by `InitializeProcThreadAttributeList`.
    let magic = unsafe { ptr::read_unaligned(base.cast::<u64>()) };
    if magic != PROC_THREAD_ATTR_MAGIC {
        return None;
    }
    // SAFETY: Reading attribute count from header offset 12.
    let count = unsafe { ptr::read_unaligned(base.add(12).cast::<u32>()) };
    let max_count = count.min(PROC_THREAD_ATTR_MAX_COUNT);
    for idx in 0..max_count {
        let slot_off =
            PROC_THREAD_ATTR_HEADER_BYTES + (idx as usize) * PROC_THREAD_ATTR_ENTRY_BYTES;
        // SAFETY: `UpdateProcThreadAttribute` populated `count` entries of 24 bytes each.
        let attribute = unsafe { ptr::read_unaligned(base.add(slot_off).cast::<usize>()) };
        let cb_size = unsafe { ptr::read_unaligned(base.add(slot_off + 8).cast::<usize>()) };
        let lp_value = unsafe { ptr::read_unaligned(base.add(slot_off + 16).cast::<usize>()) };
        if attribute == super::conpty_linux::PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE
            && cb_size >= 4
            && lp_value != 0
        {
            return Some(lp_value);
        }
    }
    None
}

bw_abi_fn!(pub hle_create_process_w(
    lp_application_name: *const u16,
    lp_command_line: *mut u16,
    _lp_process_attributes: *mut c_void,
    _lp_thread_attributes: *mut c_void,
    _b_inherit_handles: i32,
    dw_creation_flags: u32,
    _lp_environment: *mut c_void,
    lp_current_directory: *const u16,
    lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    // SAFETY: `lp_startup_info` is pointer-validated before reading `STARTUPINFOEXW`.
    if let Some(hpcon) =
        unsafe { extract_pseudoconsole_from_startupinfoex(dw_creation_flags, lp_startup_info) }
    {
        if let Some(spawn_fn) = active_hooks().and_then(|h| h.spawn_conpty_process) {
            let st = &default_os_ext().bgfx_wgpu;
            st.record_call(KERNEL32_DLL, "CreateProcessW", HleCallDisposition::Handled);
            let app_name = (!lp_application_name.is_null()
                && is_valid_guest_ptr(lp_application_name))
            .then(|| unsafe { read_wstr_bounded(lp_application_name, 32768) })
            .flatten();
            let cmd_line = (!lp_command_line.is_null()
                && is_valid_guest_ptr(lp_command_line.cast_const()))
            .then(|| unsafe { read_wstr_bounded(lp_command_line.cast_const(), 32768) })
            .flatten();
            let current_dir = (!lp_current_directory.is_null()
                && is_valid_guest_ptr(lp_current_directory))
            .then(|| unsafe { read_wstr_bounded(lp_current_directory, 32768) })
            .flatten();
            let req = ConPtySpawnRequest {
                hpcon,
                app_name,
                cmd_line,
                current_dir,
            };
            match spawn_fn(&req) {
                Ok(res) => {
                    if is_valid_guest_mut_ptr(lp_process_information) {
                        let out = lp_process_information.cast::<u8>();
                        // SAFETY: Caller supplied writable 24-byte `PROCESS_INFORMATION` buffer.
                        unsafe {
                            ptr::write_unaligned(out.cast::<usize>(), res.h_process);
                            ptr::write_unaligned(out.add(8).cast::<usize>(), res.h_thread);
                            ptr::write_unaligned(out.add(16).cast::<u32>(), res.process_id);
                            ptr::write_unaligned(out.add(20).cast::<u32>(), res.thread_id);
                        }
                    }
                    st.set_last_error(ERROR_SUCCESS);
                    return 1;
                }
                Err(win32_err) => {
                    if is_valid_guest_mut_ptr(lp_process_information) {
                        // SAFETY: Caller provided writable 24-byte `PROCESS_INFORMATION` buffer.
                        unsafe {
                            ptr::write_bytes(lp_process_information.cast::<u8>(), 0, PROCESS_INFO_BYTES)
                        };
                    }
                    st.set_last_error(win32_err);
                    return 0;
                }
            }
        }
    }
    // SAFETY: `lp_process_information` is pointer-validated before zeroing.
    unsafe { sandbox_create_process_denied("CreateProcessW", lp_process_information) }
});

bw_abi_fn!(pub hle_get_exit_code_process(
    h_process: *mut c_void,
    lp_exit_code: *mut u32,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(KERNEL32_DLL, "GetExitCodeProcess", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_exit_code) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let val = h_process as usize;
    let code = if val == usize::MAX || val == PROCESS_OPEN_HANDLE_BASE {
        STILL_ACTIVE
    } else if let Some(entry) = st
        .test_processes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&val)
        .copied()
    {
        entry.unwrap_or(STILL_ACTIVE)
    } else if let Some(code) = active_hooks()
        .and_then(|h| h.get_exit_code_process)
        .and_then(|f| f(val))
    {
        code
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: Caller supplied writable `LPDWORD`.
    unsafe { ptr::write_unaligned(lp_exit_code, code) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

bw_abi_fn!(pub hle_initialize_proc_thread_attribute_list(
    lp_attribute_list: *mut c_void,
    dw_attribute_count: u32,
    dw_flags: u32,
    lp_size: *mut usize,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "InitializeProcThreadAttributeList",
        HleCallDisposition::Handled,
    );
    if dw_flags != 0
        || dw_attribute_count > PROC_THREAD_ATTR_MAX_COUNT
        || !is_valid_guest_mut_ptr(lp_size)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let required = PROC_THREAD_ATTR_HEADER_BYTES
        + (dw_attribute_count as usize) * PROC_THREAD_ATTR_ENTRY_BYTES;
    // SAFETY: Caller provided readable/writable `PSIZE_T`.
    let provided = unsafe { ptr::read_unaligned(lp_size) };
    // SAFETY: Caller provided writable `PSIZE_T`.
    unsafe { ptr::write_unaligned(lp_size, required) };
    if lp_attribute_list.is_null() || provided < required {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_attribute_list) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_attribute_list` has at least `required` writable bytes.
    unsafe {
        let base = lp_attribute_list.cast::<u8>();
        ptr::write_bytes(base, 0, required);
        ptr::write_unaligned(base.cast::<u64>(), PROC_THREAD_ATTR_MAGIC);
        ptr::write_unaligned(base.add(8).cast::<u32>(), dw_attribute_count);
    }
    st.attr_lists
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            lp_attribute_list as usize,
            TrackedAttrList {
                capacity: dw_attribute_count,
                count: 0,
            },
        );
    st.set_last_error(ERROR_SUCCESS);
    1
});

bw_abi_fn!(pub hle_update_proc_thread_attribute(
    lp_attribute_list: *mut c_void,
    dw_flags: u32,
    attribute: usize,
    lp_value: *const c_void,
    cb_size: usize,
    lp_previous_value: *mut c_void,
    lp_return_size: *mut usize,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "UpdateProcThreadAttribute",
        HleCallDisposition::Handled,
    );
    if dw_flags != 0
        || !lp_previous_value.is_null()
        || !lp_return_size.is_null()
        || !is_valid_guest_mut_ptr(lp_attribute_list)
        || (cb_size > 0 && lp_value.is_null())
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let base = lp_attribute_list.cast::<u8>();
    // SAFETY: Caller passed a valid initialized `LPPROC_THREAD_ATTRIBUTE_LIST`.
    let magic = unsafe { ptr::read_unaligned(base.cast::<u64>()) };
    if magic != PROC_THREAD_ATTR_MAGIC {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut lists = st
        .attr_lists
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = lists.get_mut(&(lp_attribute_list as usize)) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if entry.count >= entry.capacity {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let slot_off = PROC_THREAD_ATTR_HEADER_BYTES
        + (entry.count as usize) * PROC_THREAD_ATTR_ENTRY_BYTES;
    // SAFETY: Buffer was sized for `capacity` entries of 24 bytes each.
    unsafe {
        ptr::write_unaligned(base.add(slot_off).cast::<usize>(), attribute);
        ptr::write_unaligned(base.add(slot_off + 8).cast::<usize>(), cb_size);
        ptr::write_unaligned(base.add(slot_off + 16).cast::<usize>(), lp_value as usize);
    }
    entry.count += 1;
    // SAFETY: Header is at least 16 bytes.
    unsafe { ptr::write_unaligned(base.add(12).cast::<u32>(), entry.count) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

bw_abi_fn!(pub hle_delete_proc_thread_attribute_list(lp_attribute_list: *mut c_void) -> () {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "DeleteProcThreadAttributeList",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_attribute_list) {
        return;
    }
    st.attr_lists
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(lp_attribute_list as usize));
    let base = lp_attribute_list.cast::<u8>();
    // SAFETY: `lp_attribute_list` is valid for its header magic check.
    if unsafe { ptr::read_unaligned(base.cast::<u64>()) } == PROC_THREAD_ATTR_MAGIC {
        // SAFETY: Clearing the header magic/count on delete.
        unsafe { ptr::write_bytes(base, 0, PROC_THREAD_ATTR_HEADER_BYTES) };
    }
});

bw_abi_fn!(pub hle_get_console_window() -> *mut c_void {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(KERNEL32_DLL, "GetConsoleWindow", HleCallDisposition::Handled);
    st.console_hwnd.load(Ordering::Relaxed) as *mut c_void
});

bw_abi_fn!(pub hle_get_large_page_minimum() -> usize {
    default_os_ext().bgfx_wgpu.record_call(
        KERNEL32_DLL,
        "GetLargePageMinimum",
        HleCallDisposition::Handled,
    );
    LARGE_PAGE_MIN_BYTES
});

bw_abi_fn!(pub hle_k32_enum_process_modules(
    h_process: *mut c_void,
    lph_module: *mut *mut c_void,
    cb: u32,
    lpcb_needed: *mut u32,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "K32EnumProcessModules",
        HleCallDisposition::Handled,
    );
    if !is_valid_process_handle(st, h_process) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lpcb_needed) || (cb > 0 && !is_valid_guest_mut_ptr(lph_module)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut modules = if let Some(hooks) = active_hooks() {
        (hooks.enum_modules)()
    } else {
        let mut list: Vec<usize> = st
            .test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .copied()
            .collect();
        if list.is_empty() {
            list.push(STANDALONE_DEFAULT_MODULE);
        }
        list
    };
    if modules.is_empty() {
        modules.push(STANDALONE_DEFAULT_MODULE);
    }
    let needed = (modules.len() * size_of::<usize>()) as u32;
    // SAFETY: Caller passed writable `LPDWORD`.
    unsafe { ptr::write_unaligned(lpcb_needed, needed) };
    let cap = (cb as usize) / size_of::<usize>();
    if is_valid_guest_mut_ptr(lph_module) {
        for (idx, &hmod) in modules.iter().take(cap).enumerate() {
            // SAFETY: `idx < cap` guarantees `lph_module.add(idx)` fits inside `cb` bytes.
            unsafe { ptr::write_unaligned(lph_module.add(idx), hmod as *mut c_void) };
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

bw_abi_fn!(pub hle_k32_get_mapped_file_name_w(
    h_process: *mut c_void,
    lpv: *const c_void,
    lp_filename: *mut u16,
    n_size: u32,
) -> u32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "K32GetMappedFileNameW",
        HleCallDisposition::Handled,
    );
    if !is_valid_process_handle(st, h_process) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if n_size == 0 {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_filename) || lpv.is_null() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let addr = lpv as usize;
    let guest_path = if let Some(hooks) = active_hooks() {
        (hooks.mapped_file_guest_path)(addr)
    } else {
        let mods = st
            .test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        mods.iter()
            .find(|(&base, _)| addr >= base && addr < base.saturating_add(0x10000))
            .and_then(|(_, entry)| entry.mapped_guest_path.clone())
    };
    let Some(guest) = guest_path else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let nt_path = guest_path_to_nt_device_path(&guest);
    // SAFETY: `lp_filename` is valid for `n_size` `u16` elements.
    let (written, truncated) = unsafe { write_wstr_truncated(lp_filename, n_size as usize, &nt_path) };
    st.set_last_error(if truncated {
        ERROR_INSUFFICIENT_BUFFER
    } else {
        ERROR_SUCCESS
    });
    written
});

bw_abi_fn!(pub hle_k32_get_module_base_name_a(
    h_process: *mut c_void,
    h_module: *mut c_void,
    lp_base_name: *mut u8,
    n_size: u32,
) -> u32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "K32GetModuleBaseNameA",
        HleCallDisposition::Handled,
    );
    if !is_valid_process_handle(st, h_process) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if n_size == 0 || !is_valid_guest_mut_ptr(lp_base_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let name = if let Some(hooks) = active_hooks() {
        (hooks.module_base_name)(h_module)
    } else {
        let mods = st
            .test_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if h_module.is_null() {
            mods.get(&STANDALONE_DEFAULT_MODULE)
                .map(|m| m.base_name.clone())
                .or_else(|| Some("guest.exe".to_owned()))
        } else {
            mods.get(&(h_module as usize))
                .map(|m| m.base_name.clone())
        }
    };
    let Some(base_name) = name else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: `lp_base_name` is valid for `n_size` bytes.
    let written = unsafe { write_cstr_truncated(lp_base_name, n_size as usize, &base_name) };
    let truncated = base_name.len() >= n_size as usize;
    st.set_last_error(if truncated {
        ERROR_INSUFFICIENT_BUFFER
    } else {
        ERROR_SUCCESS
    });
    written
});

bw_abi_fn!(pub hle_query_dos_device_w(
    lp_device_name: *const u16,
    lp_target_path: *mut u16,
    ucch_max: u32,
) -> u32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(KERNEL32_DLL, "QueryDosDeviceW", HleCallDisposition::Handled);
    if ucch_max == 0 || !is_valid_guest_mut_ptr(lp_target_path) {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let mut out_units: Vec<u16> = Vec::new();
    if lp_device_name.is_null() {
        for dev in ["C:", "D:", "T:"] {
            out_units.extend(dev.encode_utf16());
            out_units.push(0);
        }
        out_units.push(0);
    } else {
        if !is_valid_guest_ptr(lp_device_name) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(dev) = (unsafe { read_wstr_bounded(lp_device_name, 512) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if dev.ends_with(['\\', '/']) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let target = if dev.len() == 2 && dev.as_bytes()[1] == b':' {
            let drive = dev.as_bytes()[0].to_ascii_uppercase();
            dos_drive_to_nt_device(drive)
        } else if dev.eq_ignore_ascii_case("NUL") {
            Some(r"\Device\Null")
        } else {
            None
        };
        let Some(nt_target) = target else {
            st.set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        };
        out_units.extend(nt_target.encode_utf16());
        out_units.push(0);
        out_units.push(0);
    }
    if (ucch_max as usize) < out_units.len() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller passed writable `lp_target_path` of at least `ucch_max` `u16` elements.
    unsafe { ptr::copy_nonoverlapping(out_units.as_ptr(), lp_target_path, out_units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    out_units.len() as u32
});

bw_abi_fn!(pub hle_set_dll_directory_a(lp_path_name: *const u8) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(KERNEL32_DLL, "SetDllDirectoryA", HleCallDisposition::Handled);
    if lp_path_name.is_null() {
        *st.dll_directory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_guest_ptr(lp_path_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = (unsafe { read_cstr_bounded(lp_path_name, 4096) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let trimmed = path.trim();
    if trimmed.is_empty() {
        *st.dll_directory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if has_unsafe_path_escape(trimmed) {
        st.set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    *st.dll_directory
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(trimmed.to_owned());
    st.set_last_error(ERROR_SUCCESS);
    1
});

bw_abi_fn!(pub hle_set_handle_information(
    h_object: *mut c_void,
    dw_mask: u32,
    dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "SetHandleInformation",
        HleCallDisposition::Handled,
    );
    if h_object.is_null() || (h_object as usize) == usize::MAX {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if (dw_mask & !HANDLE_FLAGS_VALID_MASK) != 0 || (dw_flags & !HANDLE_FLAGS_VALID_MASK) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut flags_map = st
        .handle_flags
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = flags_map.entry(h_object as usize).or_insert(0);
    *entry = (*entry & !dw_mask) | (dw_flags & dw_mask);
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. wgpu-native Remaining Non-WGL Helpers (20 symbols) ----

// 3a. setupapi.dll (4 empty/no-device stubs, zero host hardware ID leakage)

bw_abi_fn!(pub hle_setup_di_get_class_devs_w(
    _class_guid: *const c_void,
    _enumerator: *const u16,
    _hwnd_parent: *mut c_void,
    flags: u32,
) -> *mut c_void {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(SETUPAPI_DLL, "SetupDiGetClassDevsW", HleCallDisposition::Stubbed);
    let handle = st.next_devinfo.fetch_add(1, Ordering::Relaxed);
    st.devinfo_sets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, flags);
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

bw_abi_fn!(pub hle_setup_di_enum_device_info(
    device_info_set: *mut c_void,
    _member_index: u32,
    device_info_data: *mut SpDevinfoData,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiEnumDeviceInfo",
        HleCallDisposition::Stubbed,
    );
    let h = device_info_set as usize;
    if device_info_set.is_null()
        || h == usize::MAX
        || !st
            .devinfo_sets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(device_info_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller passed a valid `PSP_DEVINFO_DATA`.
    let cb_size = unsafe { ptr::read_unaligned(&raw const (*device_info_data).cb_size) };
    if cb_size != SP_DEVINFO_DATA_BYTES {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

bw_abi_fn!(pub hle_setup_di_get_device_registry_property_w(
    device_info_set: *mut c_void,
    device_info_data: *const SpDevinfoData,
    _property: u32,
    property_reg_data_type: *mut u32,
    _property_buffer: *mut u8,
    _property_buffer_size: u32,
    required_size: *mut u32,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiGetDeviceRegistryPropertyW",
        HleCallDisposition::Stubbed,
    );
    if is_valid_guest_mut_ptr(property_reg_data_type) {
        // SAFETY: Valid writable out pointer.
        unsafe { ptr::write_unaligned(property_reg_data_type, 0) };
    }
    if is_valid_guest_mut_ptr(required_size) {
        // SAFETY: Valid writable out pointer.
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    let h = device_info_set as usize;
    if device_info_set.is_null()
        || h == usize::MAX
        || !st
            .devinfo_sets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(device_info_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_INVALID_DATA);
    0
});

bw_abi_fn!(pub hle_setup_di_destroy_device_info_list(device_info_set: *mut c_void) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiDestroyDeviceInfoList",
        HleCallDisposition::Stubbed,
    );
    let h = device_info_set as usize;
    if device_info_set.is_null() || h == usize::MAX {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let removed = st
        .devinfo_sets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h)
        .is_some();
    if removed {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        0
    }
});

// 3b. kernel32.dll (2 symbols)

bw_abi_fn!(pub hle_disable_thread_library_calls(_h_lib_module: *mut c_void) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "DisableThreadLibraryCalls",
        HleCallDisposition::Handled,
    );
    st.set_last_error(ERROR_SUCCESS);
    1
});

bw_abi_fn!(pub hle_set_thread_error_mode(dw_new_mode: u32, lp_old_mode: *mut u32) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(
        KERNEL32_DLL,
        "SetThreadErrorMode",
        HleCallDisposition::Handled,
    );
    if (dw_new_mode & !SEM_VALID_MASK) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !lp_old_mode.is_null() && !is_valid_guest_mut_ptr(lp_old_mode) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let prev = TLS_THREAD_ERROR_MODE.with(|c| c.replace(dw_new_mode));
    if !lp_old_mode.is_null() {
        // SAFETY: Valid writable `LPDWORD`.
        unsafe { ptr::write_unaligned(lp_old_mode, prev) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// 3c. oleaut32.dll (2 symbols)

bw_abi_fn!(pub hle_get_error_info(dw_reserved: u32, pp_errinfo: *mut *mut c_void) -> i32 {
    default_os_ext().bgfx_wgpu.record_call(
        OLEAUT32_DLL,
        "GetErrorInfo",
        HleCallDisposition::Handled,
    );
    if dw_reserved != 0 || pp_errinfo.is_null() {
        if is_valid_guest_mut_ptr(pp_errinfo) {
            // SAFETY: Valid writable out pointer.
            unsafe { ptr::write_unaligned(pp_errinfo, ptr::null_mut()) };
        }
        return E_INVALIDARG;
    }
    if !is_valid_guest_mut_ptr(pp_errinfo) {
        return E_POINTER;
    }
    let prev = TLS_ERROR_INFO.with(|c| c.replace(0));
    // SAFETY: Valid writable `IErrorInfo**`.
    unsafe { ptr::write_unaligned(pp_errinfo, prev as *mut c_void) };
    if prev == 0 {
        S_FALSE
    } else {
        S_OK
    }
});

bw_abi_fn!(pub hle_set_error_info(dw_reserved: u32, p_errinfo: *mut c_void) -> i32 {
    default_os_ext().bgfx_wgpu.record_call(
        OLEAUT32_DLL,
        "SetErrorInfo",
        HleCallDisposition::Handled,
    );
    if dw_reserved != 0 {
        return E_INVALIDARG;
    }
    if !p_errinfo.is_null() && !is_valid_guest_ptr(p_errinfo) {
        return E_INVALIDARG;
    }
    TLS_ERROR_INFO.with(|c| c.set(p_errinfo as usize));
    S_OK
});

// 3d. user32.dll (1 symbol)

fn is_standard_win32_system_class(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "button"
            | "edit"
            | "static"
            | "listbox"
            | "combobox"
            | "scrollbar"
            | "mdiclient"
            | "#32770"
    )
}

bw_abi_fn!(pub hle_get_class_info_ex_a(
    h_instance: *mut c_void,
    lpsz_class: *const u8,
    lpwcx: *mut WndClassExA,
) -> i32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(USER32_DLL, "GetClassInfoExA", HleCallDisposition::Handled);
    if lpsz_class.is_null() || !is_valid_guest_mut_ptr(lpwcx) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let raw_val = lpsz_class as usize;
    let lookup_key: Result<String, u16> = if raw_val <= 0xFFFF {
        Err(raw_val as u16)
    } else {
        let Some(name) = (unsafe { read_cstr_bounded(lpsz_class, 512) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if name.is_empty() {
            st.set_last_error(ERROR_CLASS_DOES_NOT_EXIST);
            return 0;
        }
        Ok(name)
    };

    let found: Option<(u16, u32, usize, usize)> = if let Some(hooks) = active_hooks() {
        let res = match &lookup_key {
            Ok(s) => (hooks.lookup_window_class)(Ok(s.as_str())),
            Err(atom) => (hooks.lookup_window_class)(Err(*atom)),
        };
        res.map(|meta| (meta.atom, 0x0003, meta.wndproc, h_instance as usize))
    } else {
        match &lookup_key {
            Ok(s) => {
                let classes = st
                    .standalone_classes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                classes
                    .get(&s.to_ascii_lowercase())
                    .map(|e| (e.atom, e.style, e.wndproc, e.h_instance))
            }
            Err(atom) => {
                let name_opt = st
                    .standalone_class_atoms
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(atom)
                    .cloned();
                name_opt.and_then(|name| {
                    st.standalone_classes
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get(&name)
                        .map(|e| (e.atom, e.style, e.wndproc, e.h_instance))
                })
            }
        }
    }
    .or_else(|| match &lookup_key {
        Ok(s) if is_standard_win32_system_class(s) => Some((0x8001, 0x0003, 0x7F00_0001, 0)),
        _ => None,
    });

    let Some((atom, style, wndproc, inst)) = found else {
        st.set_last_error(ERROR_CLASS_DOES_NOT_EXIST);
        return 0;
    };

    let info = WndClassExA {
        cb_size: size_of::<WndClassExA>() as u32,
        style,
        lpfn_wnd_proc: wndproc,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: if inst != 0 { inst } else { h_instance as usize },
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: 0,
        lpsz_class_name: if raw_val > 0xFFFF { raw_val } else { 0 },
        h_icon_sm: 0,
    };
    // SAFETY: Caller passed writable 80-byte `LPWNDCLASSEXA`.
    unsafe { ptr::write_unaligned(lpwcx, info) };
    st.set_last_error(ERROR_SUCCESS);
    i32::from(atom)
});

// 3e. vcruntime140.dll (1 symbol)

bw_abi_fn!(pub hle_std_type_info_destroy_list(root_node: *mut TypeInfoNode) -> () {
    default_os_ext().bgfx_wgpu.record_call(
        VCRUNTIME140_DLL,
        "__std_type_info_destroy_list",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(root_node) {
        // SAFETY: Caller provided a writable 16-byte `__type_info_node` `_SLIST_HEADER`.
        unsafe { ptr::write_unaligned(root_node, TypeInfoNode::default()) };
    }
});

// 3f. api-ms-win-crt-runtime-l1-1-0.dll -> ucrtbase.dll (1 symbol)

bw_abi_fn!(pub hle_crt_seh_filter_dll(
    _exception_num: u32,
    _exception_ptr: *mut c_void,
) -> i32 {
    default_os_ext().bgfx_wgpu.record_call(
        UCRTBASE_DLL,
        "_seh_filter_dll",
        HleCallDisposition::Stubbed,
    );
    0 // EXCEPTION_CONTINUE_SEARCH
});

// 3g. api-ms-win-crt-math-l1-1-0.dll -> ucrtbase.dll (9 symbols)

fn check_range_f64(sym: &str, finite_in: bool, out: f64) -> f64 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(UCRTBASE_DLL, sym, HleCallDisposition::Handled);
    if finite_in && out.is_infinite() {
        st.set_errno(ERANGE);
    }
    out
}

fn check_range_f32(sym: &str, finite_in: bool, out: f32) -> f32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(UCRTBASE_DLL, sym, HleCallDisposition::Handled);
    if finite_in && out.is_infinite() {
        st.set_errno(ERANGE);
    }
    out
}

bw_abi_fn!(pub hle_crt_underscore_hypot(x: f64, y: f64) -> f64 {
    check_range_f64("_hypot", x.is_finite() && y.is_finite(), x.hypot(y))
});

bw_abi_fn!(pub hle_crt_cosh(x: f64) -> f64 {
    check_range_f64("cosh", x.is_finite(), x.cosh())
});

bw_abi_fn!(pub hle_crt_coshf(x: f32) -> f32 {
    check_range_f32("coshf", x.is_finite(), x.cosh())
});

bw_abi_fn!(pub hle_crt_fma(x: f64, y: f64, z: f64) -> f64 {
    check_range_f64(
        "fma",
        x.is_finite() && y.is_finite() && z.is_finite(),
        x.mul_add(y, z),
    )
});

bw_abi_fn!(pub hle_crt_fmaf(x: f32, y: f32, z: f32) -> f32 {
    check_range_f32(
        "fmaf",
        x.is_finite() && y.is_finite() && z.is_finite(),
        x.mul_add(y, z),
    )
});

bw_abi_fn!(pub hle_crt_log1p(x: f64) -> f64 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(UCRTBASE_DLL, "log1p", HleCallDisposition::Handled);
    if x < -1.0 {
        st.set_errno(EDOM);
    } else if x == -1.0 {
        st.set_errno(ERANGE);
    }
    x.ln_1p()
});

bw_abi_fn!(pub hle_crt_log1pf(x: f32) -> f32 {
    let st = &default_os_ext().bgfx_wgpu;
    st.record_call(UCRTBASE_DLL, "log1pf", HleCallDisposition::Handled);
    if x < -1.0 {
        st.set_errno(EDOM);
    } else if x == -1.0 {
        st.set_errno(ERANGE);
    }
    x.ln_1p()
});

bw_abi_fn!(pub hle_crt_sinh(x: f64) -> f64 {
    check_range_f64("sinh", x.is_finite(), x.sinh())
});

bw_abi_fn!(pub hle_crt_sinhf(x: f32) -> f32 {
    check_range_f32("sinhf", x.is_finite(), x.sinh())
});

/// Resolves Win64 ABI export function addresses for `bgfx_wgpu_100` symbols.
#[must_use]
pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (MSVCRT_DLL | UCRTBASE_DLL, "_close") => hle_crt_close as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_open_osfhandle") => {
            hle_crt_open_osfhandle as *const () as usize
        }
        (MSVCRT_DLL | UCRTBASE_DLL, "_pipe") => hle_crt_pipe as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_lock") => hle_crt_lock as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_unlock") => hle_crt_unlock as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_time64") => hle_crt_time64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_localtime64") => hle_crt_localtime64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_strtoi64") => hle_crt_strtoi64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_strtoui64") => hle_crt_strtoui64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wmkdir") => hle_crt_wmkdir as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wremove") => hle_crt_wremove as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wrmdir") => hle_crt_wrmdir as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_rmdir") => hle_crt_rmdir as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "isprint") => hle_crt_isprint as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "isxdigit") => hle_crt_isxdigit as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "mbstowcs") => hle_crt_mbstowcs as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "wcstombs") => hle_crt_wcstombs as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_seh_filter_dll") => {
            hle_crt_seh_filter_dll as *const () as usize
        }
        (MSVCRT_DLL | UCRTBASE_DLL, "_hypot") => hle_crt_underscore_hypot as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "cosh") => hle_crt_cosh as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "coshf") => hle_crt_coshf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "fma") => hle_crt_fma as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "fmaf") => hle_crt_fmaf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "log1p") => hle_crt_log1p as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "log1pf") => hle_crt_log1pf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "sinh") => hle_crt_sinh as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "sinhf") => hle_crt_sinhf as *const () as usize,

        (KERNEL32_DLL | KERNELBASE_DLL, "CreateProcessA") => {
            hle_create_process_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateProcessW") => {
            hle_create_process_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetExitCodeProcess") => {
            hle_get_exit_code_process as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "InitializeProcThreadAttributeList") => {
            hle_initialize_proc_thread_attribute_list as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "UpdateProcThreadAttribute") => {
            hle_update_proc_thread_attribute as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "DeleteProcThreadAttributeList") => {
            hle_delete_proc_thread_attribute_list as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetConsoleWindow") => {
            hle_get_console_window as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLargePageMinimum") => {
            hle_get_large_page_minimum as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32EnumProcessModules") => {
            hle_k32_enum_process_modules as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetMappedFileNameW") => {
            hle_k32_get_mapped_file_name_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetModuleBaseNameA") => {
            hle_k32_get_module_base_name_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "QueryDosDeviceW") => {
            hle_query_dos_device_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetDllDirectoryA") => {
            hle_set_dll_directory_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetHandleInformation") => {
            hle_set_handle_information as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "DisableThreadLibraryCalls") => {
            hle_disable_thread_library_calls as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetThreadErrorMode") => {
            hle_set_thread_error_mode as *const () as usize
        }

        (SETUPAPI_DLL, "SetupDiGetClassDevsW") => {
            hle_setup_di_get_class_devs_w as *const () as usize
        }
        (SETUPAPI_DLL, "SetupDiEnumDeviceInfo") => {
            hle_setup_di_enum_device_info as *const () as usize
        }
        (SETUPAPI_DLL, "SetupDiGetDeviceRegistryPropertyW") => {
            hle_setup_di_get_device_registry_property_w as *const () as usize
        }
        (SETUPAPI_DLL, "SetupDiDestroyDeviceInfoList") => {
            hle_setup_di_destroy_device_info_list as *const () as usize
        }

        (OLEAUT32_DLL, "GetErrorInfo") => hle_get_error_info as *const () as usize,
        (OLEAUT32_DLL, "SetErrorInfo") => hle_set_error_info as *const () as usize,

        (USER32_DLL, "GetClassInfoExA") => hle_get_class_info_ex_a as *const () as usize,

        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__std_type_info_destroy_list") => {
            hle_std_type_info_destroy_list as *const () as usize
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
    use std::sync::atomic::AtomicU64;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "win64" fn($($t),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "system" fn($($t),*) };
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_49_symbols() {
        let expected: &[(&str, &str, ImportResolution)] = &[
            ("msvcrt.dll", "_close", ImportResolution::HleImplemented),
            (
                "msvcrt.dll",
                "_localtime64",
                ImportResolution::HleImplemented,
            ),
            ("msvcrt.dll", "_lock", ImportResolution::HleImplemented),
            (
                "msvcrt.dll",
                "_open_osfhandle",
                ImportResolution::HleImplemented,
            ),
            ("msvcrt.dll", "_strtoi64", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_strtoui64", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_time64", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_unlock", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_wmkdir", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_wremove", ImportResolution::HleImplemented),
            ("msvcrt.dll", "_wrmdir", ImportResolution::HleImplemented),
            ("msvcrt.dll", "isprint", ImportResolution::HleImplemented),
            ("msvcrt.dll", "isxdigit", ImportResolution::HleImplemented),
            ("msvcrt.dll", "mbstowcs", ImportResolution::HleImplemented),
            ("msvcrt.dll", "wcstombs", ImportResolution::HleImplemented),
            (
                "kernel32.dll",
                "CreateProcessA",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "CreateProcessW",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "DeleteProcThreadAttributeList",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetConsoleWindow",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetExitCodeProcess",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetLargePageMinimum",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "InitializeProcThreadAttributeList",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "K32EnumProcessModules",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "K32GetMappedFileNameW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "K32GetModuleBaseNameA",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "QueryDosDeviceW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "SetDllDirectoryA",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "SetHandleInformation",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "UpdateProcThreadAttribute",
                ImportResolution::HleImplemented,
            ),
            (
                "setupapi.dll",
                "SetupDiDestroyDeviceInfoList",
                ImportResolution::HleStubbed,
            ),
            (
                "setupapi.dll",
                "SetupDiEnumDeviceInfo",
                ImportResolution::HleStubbed,
            ),
            (
                "setupapi.dll",
                "SetupDiGetClassDevsW",
                ImportResolution::HleStubbed,
            ),
            (
                "setupapi.dll",
                "SetupDiGetDeviceRegistryPropertyW",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "DisableThreadLibraryCalls",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "SetThreadErrorMode",
                ImportResolution::HleImplemented,
            ),
            (
                "oleaut32.dll",
                "GetErrorInfo",
                ImportResolution::HleImplemented,
            ),
            (
                "oleaut32.dll",
                "SetErrorInfo",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "GetClassInfoExA",
                ImportResolution::HleImplemented,
            ),
            (
                "vcruntime140.dll",
                "__std_type_info_destroy_list",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "_seh_filter_dll",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "_hypot",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "cosh",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "coshf",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "fma",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "fmaf",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "log1p",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "log1pf",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "sinh",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "sinhf",
                ImportResolution::HleImplemented,
            ),
        ];
        assert_eq!(expected.len(), 49);
        for &(dll, sym, expected_res) in expected {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                expected_res,
                "classification mismatch for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing export lookup for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn bgfx_msvcrt_fd_lock_time_ctype_int64_and_mb_wc_roundtrips() {
        let f_open_osf: abi_fn!(fn(isize, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("msvcrt.dll", "_open_osfhandle").unwrap() as usize,
            )
        };
        let f_close: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_close").unwrap() as usize)
        };
        let f_lock: abi_fn!(fn(i32)) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_lock").unwrap() as usize)
        };
        let f_unlock: abi_fn!(fn(i32)) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_unlock").unwrap() as usize)
        };
        let f_time64: abi_fn!(fn(*mut i64) -> i64) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_time64").unwrap() as usize)
        };
        let f_localtime64: abi_fn!(fn(*const i64) -> *mut CrtTm) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("msvcrt.dll", "_localtime64").unwrap() as usize,
            )
        };
        let f_strtoi64: abi_fn!(fn(*const u8, *mut *const u8, i32) -> i64) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_strtoi64").unwrap() as usize)
        };
        let f_strtoui64: abi_fn!(fn(*const u8, *mut *const u8, i32) -> u64) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_strtoui64").unwrap() as usize)
        };
        let f_isprint: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "isprint").unwrap() as usize)
        };
        let f_isxdigit: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "isxdigit").unwrap() as usize)
        };
        let f_mbstowcs: abi_fn!(fn(*mut u16, *const u8, usize) -> usize) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "mbstowcs").unwrap() as usize)
        };
        let f_wcstombs: abi_fn!(fn(*mut u8, *const u16, usize) -> usize) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "wcstombs").unwrap() as usize)
        };

        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().bgfx_wgpu;
        let base_fds = st.open_fd_count();
        unsafe {
            // _open_osfhandle + _close
            assert_eq!(f_open_osf(-1, 0), -1);
            assert_eq!(st.last_errno(), EINVAL);
            assert_eq!(f_open_osf(0, 0), -1);
            assert_eq!(st.last_errno(), EINVAL);

            let fd = f_open_osf(0x5000_1234, 0x8000);
            assert!(fd >= 3);
            assert_eq!(st.open_fd_count(), base_fds + 1);
            assert_eq!(st.standalone_fd_info(fd), Some((0x5000_1234, 0x8000)));
            assert_eq!(f_close(fd), 0);
            assert_eq!(st.open_fd_count(), base_fds);
            assert_eq!(st.standalone_fd_info(fd), None);
            assert_eq!(f_close(fd), -1);
            assert_eq!(st.last_errno(), EBADF);
            assert_eq!(f_close(-5), -1);
            assert_eq!(f_close(1), 0);

            // _pipe allocates two distinct fds and rejects null pointer
            let f_pipe: abi_fn!(fn(*mut i32, u32, i32) -> i32) = std::mem::transmute(
                lookup_win64_os_export("ucrtbase.dll", "_pipe").unwrap() as usize,
            );
            assert_eq!(f_pipe(ptr::null_mut(), 4096, 0x8000), -1);
            assert_eq!(st.last_errno(), EINVAL);
            let mut pfds = [-1i32; 2];
            assert_eq!(f_pipe(pfds.as_mut_ptr(), 65536, 0x8000), 0);
            assert!(pfds[0] >= 3 && pfds[1] >= 3 && pfds[0] != pfds[1]);
            assert_eq!(f_close(pfds[0]), 0);
            assert_eq!(f_close(pfds[1]), 0);

            // Reentrant _lock / _unlock + unmatched unlock no-op
            f_lock(7);
            f_lock(7);
            f_unlock(7);
            f_unlock(7);
            f_unlock(99);

            // _time64 + _localtime64
            let mut now = 0i64;
            let ret_now = f_time64(&mut now);
            assert!(ret_now > 1_700_000_000);
            assert_eq!(ret_now, now);
            assert!(f_time64(ptr::null_mut()) >= ret_now);

            let epoch = 0i64;
            let tm_epoch = *f_localtime64(&epoch);
            assert_eq!(tm_epoch.tm_year, 70);
            assert_eq!(tm_epoch.tm_mon, 0);
            assert_eq!(tm_epoch.tm_mday, 1);
            assert_eq!(tm_epoch.tm_wday, 4);
            assert_eq!(tm_epoch.tm_yday, 0);

            // 2000-02-29 12:34:56 UTC = 951827696
            let leap = 951_827_696i64;
            let tm_leap = *f_localtime64(&leap);
            assert_eq!(tm_leap.tm_year, 100);
            assert_eq!(tm_leap.tm_mon, 1);
            assert_eq!(tm_leap.tm_mday, 29);
            assert_eq!(tm_leap.tm_hour, 12);
            assert_eq!(tm_leap.tm_min, 34);
            assert_eq!(tm_leap.tm_sec, 56);
            assert_eq!(tm_leap.tm_wday, 2); // Tuesday
            assert_eq!(tm_leap.tm_yday, 59);

            let neg = -1i64;
            assert!(f_localtime64(&neg).is_null());
            assert_eq!(st.last_errno(), EINVAL);
            let too_big = MAX_TIME64_SECS + 1;
            assert!(f_localtime64(&too_big).is_null());
            assert_eq!(st.last_errno(), EINVAL);

            // _strtoi64 / _strtoui64
            let mut end: *const u8 = ptr::null();
            assert_eq!(f_strtoi64(c"  -0x10z".as_ptr().cast(), &mut end, 0), -16);
            assert_eq!(*end, b'z');
            assert_eq!(
                f_strtoui64(c"0xdeadbeef1234!".as_ptr().cast(), &mut end, 16),
                0xDEAD_BEEF_1234
            );
            assert_eq!(*end, b'!');
            assert_eq!(f_strtoi64(c"123".as_ptr().cast(), &mut end, 99), 0);
            assert_eq!(default_os_ext().godot_batch4.last_errno(), EINVAL);
            assert_eq!(
                f_strtoi64(c"99999999999999999999999".as_ptr().cast(), &mut end, 10),
                i64::MAX
            );
            assert_eq!(default_os_ext().godot_batch4.last_errno(), ERANGE);
            assert_eq!(f_strtoui64(c"123".as_ptr().cast(), &mut end, 99), 0);
            assert_eq!(default_os_ext().godot_batch4.last_errno(), EINVAL);
            assert_eq!(
                f_strtoui64(c"99999999999999999999999".as_ptr().cast(), &mut end, 10),
                u64::MAX
            );
            assert_eq!(default_os_ext().godot_batch4.last_errno(), ERANGE);

            // isprint / isxdigit
            assert_ne!(f_isprint(b' ' as i32), 0);
            assert_ne!(f_isprint(b'~' as i32), 0);
            assert_eq!(f_isprint(0x1F), 0);
            assert_eq!(f_isprint(0x7F), 0);
            assert_eq!(f_isprint(-1), 0);

            for ch in b"09afAF" {
                assert_ne!(f_isxdigit(i32::from(*ch)), 0);
            }
            assert_eq!(f_isxdigit(b'g' as i32), 0);
            assert_eq!(f_isxdigit(-1), 0);

            // mbstowcs / wcstombs
            let src = "bgfx_αβ".as_bytes();
            let mut src_z = src.to_vec();
            src_z.push(0);
            let needed_w = f_mbstowcs(ptr::null_mut(), src_z.as_ptr(), 0);
            assert_eq!(needed_w, 7);
            let mut wbuf = [0xFFFFu16; 16];
            assert_eq!(f_mbstowcs(wbuf.as_mut_ptr(), src_z.as_ptr(), 16), 7);
            assert_eq!(wbuf[7], 0);
            assert_eq!(String::from_utf16_lossy(&wbuf[..7]), "bgfx_αβ");

            // Exact count fills without NUL
            let mut exact_w = [0xFFFFu16; 7];
            assert_eq!(f_mbstowcs(exact_w.as_mut_ptr(), src_z.as_ptr(), 7), 7);
            assert_eq!(String::from_utf16_lossy(&exact_w), "bgfx_αβ");

            let needed_mb = f_wcstombs(ptr::null_mut(), wbuf.as_ptr(), 0);
            assert_eq!(needed_mb, src.len());
            let mut mbbuf = [0xFFu8; 32];
            assert_eq!(f_wcstombs(mbbuf.as_mut_ptr(), wbuf.as_ptr(), 32), src.len());
            assert_eq!(mbbuf[src.len()], 0);
            assert_eq!(&mbbuf[..src.len()], src);

            // Invalid UTF-8 / unpaired surrogate
            let bad_utf8 = [0xFFu8, 0];
            assert_eq!(
                f_mbstowcs(wbuf.as_mut_ptr(), bad_utf8.as_ptr(), 4),
                usize::MAX
            );
            assert_eq!(st.last_errno(), EILSEQ);
            let bad_utf16 = [0xD800u16, 0];
            assert_eq!(
                f_wcstombs(mbbuf.as_mut_ptr(), bad_utf16.as_ptr(), 4),
                usize::MAX
            );
            assert_eq!(st.last_errno(), EILSEQ);
        }
    }

    #[test]
    fn bgfx_msvcrt_sandboxed_wmkdir_wremove_wrmdir() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tmp = std::env::temp_dir().join(format!("al-bw100-fs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x7000))));
        vfs.mount_root("T:\\", &tmp).unwrap();
        struct ScopedTestVfs;
        impl Drop for ScopedTestVfs {
            fn drop(&mut self) {
                TLS_TEST_VFS.with(|cell| *cell.borrow_mut() = None);
            }
        }
        TLS_TEST_VFS.with(|cell| *cell.borrow_mut() = Some(Arc::clone(&vfs)));
        let _vfs_guard = ScopedTestVfs;

        let f_wmkdir: abi_fn!(fn(*const u16) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_wmkdir").unwrap() as usize)
        };
        let f_wremove: abi_fn!(fn(*const u16) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_wremove").unwrap() as usize)
        };
        let f_wrmdir: abi_fn!(fn(*const u16) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "_wrmdir").unwrap() as usize)
        };

        let dir_w = wide_z("T:\\shaders");
        let file_w = wide_z("T:\\shaders\\tmp.bin");
        let escape_w = wide_z("T:\\..\\escape");
        let unc_w = wide_z("\\\\evil\\share\\x");
        let root_w = wide_z("T:\\");
        let st = &default_os_ext().bgfx_wgpu;

        unsafe {
            assert_eq!(f_wmkdir(dir_w.as_ptr()), 0);
            assert!(tmp.join("shaders").is_dir());
            assert_eq!(f_wmkdir(dir_w.as_ptr()), -1);
            assert_eq!(st.last_errno(), EEXIST);

            fs::write(tmp.join("shaders").join("tmp.bin"), b"data").unwrap();
            assert_eq!(f_wrmdir(dir_w.as_ptr()), -1);
            assert_eq!(st.last_errno(), ENOTEMPTY);

            assert_eq!(f_wremove(file_w.as_ptr()), 0);
            assert!(!tmp.join("shaders").join("tmp.bin").exists());
            assert_eq!(f_wremove(file_w.as_ptr()), -1);
            assert_eq!(st.last_errno(), ENOENT);

            assert_eq!(f_wrmdir(dir_w.as_ptr()), 0);
            assert!(!tmp.join("shaders").exists());

            // Sandbox escapes and root deletion rejected
            assert_eq!(f_wmkdir(escape_w.as_ptr()), -1);
            assert_eq!(st.last_errno(), EACCES);
            assert_eq!(f_wmkdir(unc_w.as_ptr()), -1);
            assert_eq!(st.last_errno(), EACCES);
            assert_eq!(f_wrmdir(root_w.as_ptr()), -1);
            assert_eq!(st.last_errno(), EACCES);

            // Narrow ANSI _rmdir round-trip and sandbox escape check
            let f_rmdir: abi_fn!(fn(*const u8) -> i32) = std::mem::transmute(
                lookup_win64_os_export("ucrtbase.dll", "_rmdir").unwrap() as usize,
            );
            assert_eq!(f_wmkdir(dir_w.as_ptr()), 0);
            assert_eq!(f_rmdir(c"T:\\shaders".as_ptr().cast()), 0);
            assert!(!tmp.join("shaders").exists());
            assert_eq!(f_rmdir(c"T:\\shaders".as_ptr().cast()), -1);
            assert_eq!(st.last_errno(), ENOENT);
            assert_eq!(f_rmdir(c"T:\\".as_ptr().cast()), -1);
            assert_eq!(st.last_errno(), EACCES);
            assert_eq!(f_rmdir(c"T:\\..\\escape".as_ptr().cast()), -1);
            assert_eq!(st.last_errno(), EACCES);
        }

        drop(_vfs_guard);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bgfx_kernel32_sandboxed_process_attrs_modules_dos_dll_and_handles() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let f_cp_a: abi_fn!(
            fn(
                *const u8,
                *mut u8,
                *mut c_void,
                *mut c_void,
                i32,
                u32,
                *mut c_void,
                *const u8,
                *mut c_void,
                *mut c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CreateProcessA").unwrap() as usize,
            )
        };
        let f_cp_w: abi_fn!(
            fn(
                *const u16,
                *mut u16,
                *mut c_void,
                *mut c_void,
                i32,
                u32,
                *mut c_void,
                *const u16,
                *mut c_void,
                *mut c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CreateProcessW").unwrap() as usize,
            )
        };
        let f_exit_code: abi_fn!(fn(*mut c_void, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetExitCodeProcess").unwrap() as usize,
            )
        };
        let f_init_attr: abi_fn!(fn(*mut c_void, u32, u32, *mut usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "InitializeProcThreadAttributeList").unwrap()
                    as usize,
            )
        };
        let f_upd_attr: abi_fn!(
            fn(*mut c_void, u32, usize, *const c_void, usize, *mut c_void, *mut usize) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "UpdateProcThreadAttribute").unwrap()
                    as usize,
            )
        };
        let f_del_attr: abi_fn!(fn(*mut c_void)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "DeleteProcThreadAttributeList").unwrap()
                    as usize,
            )
        };
        let f_con_win: abi_fn!(fn() -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetConsoleWindow").unwrap() as usize,
            )
        };
        let f_large_page: abi_fn!(fn() -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetLargePageMinimum").unwrap() as usize,
            )
        };
        let f_enum_mods: abi_fn!(fn(*mut c_void, *mut *mut c_void, u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32EnumProcessModules").unwrap() as usize,
            )
        };
        let f_mapped_name: abi_fn!(fn(*mut c_void, *const c_void, *mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32GetMappedFileNameW").unwrap() as usize,
            )
        };
        let f_base_name: abi_fn!(fn(*mut c_void, *mut c_void, *mut u8, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "K32GetModuleBaseNameA").unwrap() as usize,
            )
        };
        let f_query_dos: abi_fn!(fn(*const u16, *mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "QueryDosDeviceW").unwrap() as usize,
            )
        };
        let f_set_dll_dir: abi_fn!(fn(*const u8) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetDllDirectoryA").unwrap() as usize,
            )
        };
        let f_set_handle_info: abi_fn!(fn(*mut c_void, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetHandleInformation").unwrap() as usize,
            )
        };

        let st = &default_os_ext().bgfx_wgpu;
        let cur_proc = usize::MAX as *mut c_void;
        let mut proc_info = [0xAAu8; PROCESS_INFO_BYTES];
        let mut exit_code = 0u32;

        unsafe {
            // CreateProcessA / CreateProcessW return sandboxed ERROR_ACCESS_DENIED
            assert_eq!(
                f_cp_a(
                    c"cmd.exe".as_ptr().cast(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    proc_info.as_mut_ptr().cast(),
                ),
                0
            );
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(proc_info, [0u8; PROCESS_INFO_BYTES]);

            let cmd_w = wide_z("notepad.exe");
            proc_info.fill(0x55);
            assert_eq!(
                f_cp_w(
                    cmd_w.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    proc_info.as_mut_ptr().cast(),
                ),
                0
            );
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(proc_info, [0u8; PROCESS_INFO_BYTES]);

            // GetExitCodeProcess
            assert_eq!(f_exit_code(cur_proc, &mut exit_code), 1);
            assert_eq!(exit_code, STILL_ACTIVE);
            st.register_test_process(0x4111_0001, Some(42));
            assert_eq!(
                f_exit_code(0x4111_0001usize as *mut c_void, &mut exit_code),
                1
            );
            assert_eq!(exit_code, 42);
            st.unregister_test_process(0x4111_0001);
            assert_eq!(f_exit_code(ptr::null_mut(), &mut exit_code), 0);
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_INVALID_HANDLE);

            // ProcThreadAttributeList lifecycle
            let base_attrs = st.attr_list_count();
            let mut sz = 0usize;
            assert_eq!(f_init_attr(ptr::null_mut(), 2, 0, &mut sz), 0);
            assert_eq!(
                BgfxWgpu100State::thread_last_error(),
                ERROR_INSUFFICIENT_BUFFER
            );
            assert!(sz >= PROC_THREAD_ATTR_HEADER_BYTES + 2 * PROC_THREAD_ATTR_ENTRY_BYTES);
            let mut attr_buf = vec![0u8; sz];
            assert_eq!(f_init_attr(attr_buf.as_mut_ptr().cast(), 2, 0, &mut sz), 1);
            assert_eq!(st.attr_list_count(), base_attrs + 1);
            let attr_val = 0x1234usize;
            assert_eq!(
                f_upd_attr(
                    attr_buf.as_mut_ptr().cast(),
                    0,
                    0x2_0002,
                    (&raw const attr_val).cast(),
                    size_of::<usize>(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(
                f_upd_attr(
                    attr_buf.as_mut_ptr().cast(),
                    0,
                    0x2_0003,
                    (&raw const attr_val).cast(),
                    size_of::<usize>(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                1
            );
            // Overflow capacity fails with ERROR_INSUFFICIENT_BUFFER
            assert_eq!(
                f_upd_attr(
                    attr_buf.as_mut_ptr().cast(),
                    0,
                    0x2_0004,
                    (&raw const attr_val).cast(),
                    size_of::<usize>(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                BgfxWgpu100State::thread_last_error(),
                ERROR_INSUFFICIENT_BUFFER
            );
            f_del_attr(attr_buf.as_mut_ptr().cast());
            assert_eq!(st.attr_list_count(), base_attrs);

            // GetConsoleWindow + GetLargePageMinimum
            assert!(f_con_win().is_null());
            st.set_console_window(0xC001);
            assert_eq!(f_con_win() as usize, 0xC001);
            st.set_console_window(0);
            assert_eq!(f_large_page(), 2 * 1024 * 1024);

            // K32EnumProcessModules + K32GetModuleBaseNameA + K32GetMappedFileNameW + QueryDosDeviceW
            st.register_test_module(
                0x7000_0000,
                "example-01-cubesRelease.exe",
                Some("T:\\example-01-cubesRelease.exe"),
            );
            let mut mods = [ptr::null_mut::<c_void>(); 4];
            let mut needed = 0u32;
            assert_eq!(f_enum_mods(cur_proc, mods.as_mut_ptr(), 32, &mut needed), 1);
            assert!(needed >= 8);
            assert!(mods.iter().any(|&m| m as usize == 0x7000_0000));

            let mut base_buf = [0u8; 64];
            let blen = f_base_name(
                cur_proc,
                0x7000_0000usize as *mut c_void,
                base_buf.as_mut_ptr(),
                64,
            );
            assert_eq!(
                std::str::from_utf8(&base_buf[..blen as usize]).unwrap(),
                "example-01-cubesRelease.exe"
            );

            let mut map_buf = [0u16; 128];
            let mlen = f_mapped_name(
                cur_proc,
                0x7000_0100usize as *const c_void,
                map_buf.as_mut_ptr(),
                128,
            );
            let nt_mapped = String::from_utf16_lossy(&map_buf[..mlen as usize]);
            assert_eq!(
                nt_mapped,
                r"\Device\HarddiskVolume3\example-01-cubesRelease.exe"
            );

            let drive_t = wide_z("T:");
            let mut dos_buf = [0u16; 64];
            let dlen = f_query_dos(drive_t.as_ptr(), dos_buf.as_mut_ptr(), 64);
            assert!(dlen >= 24);
            let dev_prefix = String::from_utf16_lossy(&dos_buf[..(dlen as usize) - 2]);
            assert_eq!(dev_prefix, r"\Device\HarddiskVolume3");
            assert!(nt_mapped.starts_with(&dev_prefix));

            let drive_z = wide_z("Z:");
            assert_eq!(f_query_dos(drive_z.as_ptr(), dos_buf.as_mut_ptr(), 64), 0);
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_FILE_NOT_FOUND);
            st.unregister_test_module(0x7000_0000);

            // SetDllDirectoryA
            assert_eq!(f_set_dll_dir(c"T:\\bin".as_ptr().cast()), 1);
            assert_eq!(st.dll_directory().as_deref(), Some("T:\\bin"));
            assert_eq!(f_set_dll_dir(c"C:\\..\\bad".as_ptr().cast()), 0);
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_ACCESS_DENIED);
            assert_eq!(f_set_dll_dir(ptr::null()), 1);
            assert_eq!(st.dll_directory(), None);

            // SetHandleInformation
            let h = 0x5555_0001usize as *mut c_void;
            assert_eq!(f_set_handle_info(h, 0x3, 0x1), 1);
            assert_eq!(st.get_handle_flags(h), Some(0x1));
            assert_eq!(f_set_handle_info(h, 0x1, 0x0), 1);
            assert_eq!(st.get_handle_flags(h), Some(0x0));
            assert_eq!(f_set_handle_info(ptr::null_mut(), 0x1, 0x1), 0);
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_INVALID_HANDLE);
            assert_eq!(f_set_handle_info(h, 0x10, 0x0), 0);
            assert_eq!(
                BgfxWgpu100State::thread_last_error(),
                ERROR_INVALID_PARAMETER
            );
        }
    }

    #[test]
    fn wgpu_native_setupapi_kernel32_oleaut32_user32_vcruntime_and_crt_math() {
        let f_get_devs: abi_fn!(fn(*const c_void, *const u16, *mut c_void, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("setupapi.dll", "SetupDiGetClassDevsW").unwrap() as usize,
            )
        };
        let f_enum_dev: abi_fn!(fn(*mut c_void, u32, *mut SpDevinfoData) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("setupapi.dll", "SetupDiEnumDeviceInfo").unwrap() as usize,
            )
        };
        let f_get_prop: abi_fn!(
            fn(*mut c_void, *const SpDevinfoData, u32, *mut u32, *mut u8, u32, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("setupapi.dll", "SetupDiGetDeviceRegistryPropertyW").unwrap()
                    as usize,
            )
        };
        let f_destroy_dev: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("setupapi.dll", "SetupDiDestroyDeviceInfoList").unwrap()
                    as usize,
            )
        };
        let f_disable_tls: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "DisableThreadLibraryCalls").unwrap()
                    as usize,
            )
        };
        let f_set_err_mode: abi_fn!(fn(u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetThreadErrorMode").unwrap() as usize,
            )
        };
        let f_get_err_info: abi_fn!(fn(u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "GetErrorInfo").unwrap() as usize,
            )
        };
        let f_set_err_info: abi_fn!(fn(u32, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SetErrorInfo").unwrap() as usize,
            )
        };
        let f_get_class_a: abi_fn!(fn(*mut c_void, *const u8, *mut WndClassExA) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetClassInfoExA").unwrap() as usize,
            )
        };
        let f_destroy_rtti: abi_fn!(fn(*mut TypeInfoNode)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("vcruntime140.dll", "__std_type_info_destroy_list").unwrap()
                    as usize,
            )
        };
        let f_seh_dll: abi_fn!(fn(u32, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-runtime-l1-1-0.dll", "_seh_filter_dll")
                    .unwrap() as usize,
            )
        };
        let f_hypot: abi_fn!(fn(f64, f64) -> f64) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "_hypot").unwrap()
                    as usize,
            )
        };
        let f_cosh: abi_fn!(fn(f64) -> f64) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "cosh").unwrap() as usize,
            )
        };
        let f_coshf: abi_fn!(fn(f32) -> f32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "coshf").unwrap() as usize,
            )
        };
        let f_fma: abi_fn!(fn(f64, f64, f64) -> f64) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "fma").unwrap() as usize,
            )
        };
        let f_fmaf: abi_fn!(fn(f32, f32, f32) -> f32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "fmaf").unwrap() as usize,
            )
        };
        let f_log1p: abi_fn!(fn(f64) -> f64) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "log1p").unwrap() as usize,
            )
        };
        let f_log1pf: abi_fn!(fn(f32) -> f32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "log1pf").unwrap()
                    as usize,
            )
        };
        let f_sinh: abi_fn!(fn(f64) -> f64) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "sinh").unwrap() as usize,
            )
        };
        let f_sinhf: abi_fn!(fn(f32) -> f32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "sinhf").unwrap() as usize,
            )
        };

        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().bgfx_wgpu;
        let base_dev = st.active_devinfo_count();

        unsafe {
            // setupapi empty/no-device lifecycle
            let hdev = f_get_devs(ptr::null(), ptr::null(), ptr::null_mut(), 0x12);
            assert!(!hdev.is_null() && (hdev as usize) != usize::MAX);
            assert_eq!(st.active_devinfo_count(), base_dev + 1);

            let mut devinfo = SpDevinfoData {
                cb_size: SP_DEVINFO_DATA_BYTES,
                ..Default::default()
            };
            assert_eq!(f_enum_dev(hdev, 0, &mut devinfo), 0);
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_NO_MORE_ITEMS);

            let mut reg_ty = 99u32;
            let mut req_sz = 99u32;
            let mut prop_buf = [0u8; 32];
            assert_eq!(
                f_get_prop(
                    hdev,
                    &devinfo,
                    0,
                    &mut reg_ty,
                    prop_buf.as_mut_ptr(),
                    32,
                    &mut req_sz,
                ),
                0
            );
            assert_eq!(reg_ty, 0);
            assert_eq!(req_sz, 0);
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_INVALID_DATA);

            assert_eq!(f_destroy_dev(hdev), 1);
            assert_eq!(st.active_devinfo_count(), base_dev);
            assert_eq!(f_destroy_dev(hdev), 0);
            assert_eq!(BgfxWgpu100State::thread_last_error(), ERROR_INVALID_HANDLE);

            // DisableThreadLibraryCalls & SetThreadErrorMode
            assert_eq!(f_disable_tls(0x1_0000usize as *mut c_void), 1);
            let mut old_mode = 0u32;
            assert_eq!(f_set_err_mode(0x0001 | 0x8000, &mut old_mode), 1);
            assert_eq!(BgfxWgpu100State::current_thread_error_mode(), 0x8001);
            assert_eq!(f_set_err_mode(0, &mut old_mode), 1);
            assert_eq!(old_mode, 0x8001);
            assert_eq!(f_set_err_mode(0x0040, &mut old_mode), 0);
            assert_eq!(
                BgfxWgpu100State::thread_last_error(),
                ERROR_INVALID_PARAMETER
            );

            // GetErrorInfo / SetErrorInfo
            let mut out_err: *mut c_void = 1usize as *mut c_void;
            assert_eq!(f_get_err_info(0, &mut out_err), S_FALSE);
            assert!(out_err.is_null());

            let fake_err = 0x2222_0000usize as *mut c_void;
            assert_eq!(f_set_err_info(0, fake_err), S_OK);
            assert_eq!(BgfxWgpu100State::peek_thread_error_info(), 0x2222_0000);
            assert_eq!(f_get_err_info(0, &mut out_err), S_OK);
            assert_eq!(out_err, fake_err);
            assert_eq!(f_get_err_info(0, &mut out_err), S_FALSE);
            assert!(out_err.is_null());
            assert_eq!(f_set_err_info(1, ptr::null_mut()), E_INVALIDARG);

            // GetClassInfoExA
            let mut wc = WndClassExA::default();
            assert_eq!(
                f_get_class_a(ptr::null_mut(), c"NoSuchClass".as_ptr().cast(), &mut wc),
                0
            );
            assert_eq!(
                BgfxWgpu100State::thread_last_error(),
                ERROR_CLASS_DOES_NOT_EXIST
            );
            let atom = st.register_standalone_class("WgpuSurface", 0x1400_5555, 0x20, 0x1400_0000);
            assert_ne!(
                f_get_class_a(
                    0x1400_0000usize as *mut c_void,
                    c"wgpusurface".as_ptr().cast(),
                    &mut wc
                ),
                0
            );
            assert_eq!(wc.cb_size, 80);
            assert_eq!(wc.style, 0x20);
            assert_eq!(wc.lpfn_wnd_proc, 0x1400_5555);
            assert_ne!(
                f_get_class_a(ptr::null_mut(), usize::from(atom) as *const u8, &mut wc),
                0
            );
            st.unregister_standalone_class("WgpuSurface");
            assert_ne!(
                f_get_class_a(ptr::null_mut(), c"STATIC".as_ptr().cast(), &mut wc),
                0
            );

            // __std_type_info_destroy_list & _seh_filter_dll
            let mut node = TypeInfoNode {
                header: [0x1111_2222, 0x3333_4444],
            };
            f_destroy_rtti(&mut node);
            assert_eq!(node.header, [0, 0]);
            assert_eq!(f_seh_dll(0xC000_0005, ptr::null_mut()), 0);

            // Math functions
            assert!((f_hypot(3.0, 4.0) - 5.0).abs() < 1e-12);
            assert!((f_cosh(0.0) - 1.0).abs() < 1e-12);
            assert!((f_coshf(0.0) - 1.0).abs() < 1e-6);
            assert!((f_fma(2.0, 3.0, 4.0) - 10.0).abs() < 1e-12);
            assert!((f_fmaf(2.0, 3.0, 4.0) - 10.0).abs() < 1e-6);
            assert!((f_log1p(1e-12) - 1e-12).abs() < 1e-22);
            assert!((f_log1pf(1e-6) - 1e-6).abs() < 1e-11);
            assert!((f_sinh(1.0) - 1.0f64.sinh()).abs() < 1e-12);
            assert!((f_sinhf(1.0) - 1.0f32.sinh()).abs() < 1e-6);
            assert!(f_log1p(-2.0).is_nan());
            assert_eq!(st.last_errno(), EDOM);
        }
    }
}
