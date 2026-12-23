//! Sandboxed pure-Rust Win64 HLE extensions closing the remaining standalone
//! Linux import coverage required by `Alacritty` (`kernel32.dll`, `advapi32.dll`,
//! `ntdll.dll`, `opengl32.dll` WGL stubs, `user32.dll`, `imm32.dll`, and
//! `ucrtbase.dll!_hypotf`), built from public Windows SDK specs with zero
//! external crates, zero `std::net`, and zero host registry/credential escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::conpty_linux::LinuxPty;
use super::{
    default_os_ext, engine_ui_sys, lookup_win64_os_export, ERROR_ACCESS_DENIED,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_FAIL, E_INVALIDARG,
    NTSTATUS_INVALID_PARAMETER, NTSTATUS_SUCCESS, S_OK,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use crate::window::WindowRuntime;
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const IMM32_DLL: &str = "imm32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const OPENGL32_DLL: &str = "opengl32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const STD_OUTPUT_SENTINEL: usize = (-11isize) as usize;
const STD_ERROR_SENTINEL: usize = (-12isize) as usize;
const STD_OUTPUT_U32: usize = 0xFFFF_FFF5;
const STD_ERROR_U32: usize = 0xFFFF_FFF4;
const PROCESS_OPEN_HANDLE_LINUX64: usize = 0x4000_0001;
const PROCESS_OPEN_HANDLE_BGFX: usize = 0x4000_1001;

const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const E_HANDLE: i32 = 0x8007_0006u32 as i32;

const STATUS_PENDING: usize = 0x0000_0103;
const NTSTATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;
const NTSTATUS_OBJECT_NAME_INVALID: i32 = 0xC000_0033u32 as i32;
const NTSTATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xC000_0034u32 as i32;
const FILE_OPENED: u64 = 1;
const FILE_CREATED: u64 = 2;

const WAIT_FAILED: u32 = 0xFFFF_FFFF;
const MWMO_WAITALL: u32 = 0x0001;
const MWMO_VALID_MASK: u32 = 0x0007;

const RDW_INVALIDATE: u32 = 0x0001;
const RDW_VALIDATE: u32 = 0x0008;

const IACE_VALID_MASK: u32 = 0x0031;

const WAIT_HANDLE_BASE: usize = 0x5741_0001;
const HPCON_HANDLE_BASE: usize = 0x4350_0001;
const PIPE_HANDLE_BASE: usize = 0x5049_0001;
const SYS_MENU_HANDLE_BASE: usize = 0x4D45_8001;
const TEST_FILE_HANDLE_BASE: usize = 0x4649_0001;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

#[cfg(target_arch = "x86_64")]
macro_rules! win64_fn_ptr {
    (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! win64_fn_ptr {
    (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
}

/// Win32 `RECT` layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

const _: () = assert!(std::mem::size_of::<Rect>() == 16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WaitRegistration {
    object: usize,
    callback: usize,
    context: usize,
    milliseconds: u32,
    flags: u32,
}

#[derive(Debug, Clone)]
struct PseudoConsoleEntry {
    cols: i16,
    rows: i16,
    h_input: usize,
    h_output: usize,
    flags: u32,
    pty: Option<Arc<LinuxPty>>,
}

/// Callback installed by the runtime to wire Win32 pipe handles to a live [`LinuxPty`].
pub type StartConPtyBridgeFn = fn(usize, usize, usize, Arc<LinuxPty>);

/// Runtime hooks supplied by `al-runtime` (`linux64_exec`) while executing an external PE64 guest.
#[derive(Clone, Copy)]
pub struct AlacrittyExtRuntimeHooks {
    pub is_known_window: fn(u64) -> bool,
    pub window_class_name: fn(u64) -> Option<String>,
    pub set_dirty_paint: fn(u64),
    pub clear_dirty_paint: fn(u64),
    pub write_file: fn(*mut c_void, *const u8, u32, *mut u32, *mut c_void) -> i32,
    pub get_last_error: fn() -> u32,
    pub open_existing_file: fn(&str, u32) -> Result<u64, u32>,
    pub create_named_pipe: fn(&str) -> Option<u64>,
    pub start_conpty_bridge: Option<StartConPtyBridgeFn>,
    pub stop_conpty_bridge: Option<fn(usize)>,
}

static RUNTIME_HOOKS: AtomicPtr<AlacrittyExtRuntimeHooks> = AtomicPtr::new(ptr::null_mut());

/// Installs or clears runtime hooks for `alacritty_ext` Win64 ABI exports.
pub fn set_runtime_hooks(hooks: Option<&'static AlacrittyExtRuntimeHooks>) {
    let ptr = hooks.map_or(ptr::null_mut(), |h| std::ptr::from_ref(h).cast_mut());
    RUNTIME_HOOKS.store(ptr, Ordering::Release);
}

#[inline]
fn active_hooks() -> Option<&'static AlacrittyExtRuntimeHooks> {
    let ptr = RUNTIME_HOOKS.load(Ordering::Acquire);
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Pointer comes only from `&'static AlacrittyExtRuntimeHooks` or null.
        Some(unsafe { &*ptr })
    }
}

/// Thread-safe sandboxed state for `alacritty_ext` Win64 OS HLE extensions.
#[derive(Debug)]
pub struct AlacrittyExtState {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    impersonating: AtomicBool,
    next_wait_handle: AtomicUsize,
    wait_handles: Mutex<BTreeMap<usize, WaitRegistration>>,
    next_hpcon_handle: AtomicUsize,
    pseudo_consoles: Mutex<BTreeMap<usize, PseudoConsoleEntry>>,
    next_pipe_handle: AtomicUsize,
    named_pipes: Mutex<BTreeMap<usize, String>>,
    next_menu_handle: AtomicUsize,
    sys_menus: Mutex<BTreeMap<u64, usize>>,
    imm_contexts: Mutex<BTreeMap<u64, usize>>,
    test_processes: Mutex<BTreeMap<usize, u32>>,
    next_test_file_handle: AtomicUsize,
    test_files: Mutex<BTreeMap<usize, Vec<u8>>>,
    standalone_windows: Mutex<BTreeMap<u64, String>>,
}

impl Default for AlacrittyExtState {
    fn default() -> Self {
        Self::new()
    }
}

impl AlacrittyExtState {
    /// Creates an isolated, sandboxed `alacritty_ext` state instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            attached_windows: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
            impersonating: AtomicBool::new(false),
            next_wait_handle: AtomicUsize::new(WAIT_HANDLE_BASE),
            wait_handles: Mutex::new(BTreeMap::new()),
            next_hpcon_handle: AtomicUsize::new(HPCON_HANDLE_BASE),
            pseudo_consoles: Mutex::new(BTreeMap::new()),
            next_pipe_handle: AtomicUsize::new(PIPE_HANDLE_BASE),
            named_pipes: Mutex::new(BTreeMap::new()),
            next_menu_handle: AtomicUsize::new(SYS_MENU_HANDLE_BASE),
            sys_menus: Mutex::new(BTreeMap::new()),
            imm_contexts: Mutex::new(BTreeMap::new()),
            test_processes: Mutex::new(BTreeMap::new()),
            next_test_file_handle: AtomicUsize::new(TEST_FILE_HANDLE_BASE),
            test_files: Mutex::new(BTreeMap::new()),
            standalone_windows: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches an optional [`FlightRecorder`].
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional [`VfsRouter`].
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional [`WindowRuntime`].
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

    /// Resets all tracked handles and transient per-execution state.
    pub fn reset(&self) {
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
        self.impersonating.store(false, Ordering::Release);
        self.next_wait_handle
            .store(WAIT_HANDLE_BASE, Ordering::Release);
        self.wait_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_hpcon_handle
            .store(HPCON_HANDLE_BASE, Ordering::Release);
        let removed_pcs: Vec<(usize, PseudoConsoleEntry)> = {
            let mut guard = self
                .pseudo_consoles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entries = std::mem::take(&mut *guard);
            entries.into_iter().collect()
        };
        let stop_hook = active_hooks().and_then(|h| h.stop_conpty_bridge);
        for (hpcon, entry) in removed_pcs {
            if let Some(stop) = stop_hook {
                stop(hpcon);
            }
            if let Some(pty) = entry.pty {
                pty.close();
            }
        }
        self.next_pipe_handle
            .store(PIPE_HANDLE_BASE, Ordering::Release);
        self.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_menu_handle
            .store(SYS_MENU_HANDLE_BASE, Ordering::Release);
        self.sys_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.test_processes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_test_file_handle
            .store(TEST_FILE_HANDLE_BASE, Ordering::Release);
        self.test_files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Detaches runtime-scoped hooks and resets tracked transient state.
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
        self.reset();
    }

    /// Returns the most recent Win32 error recorded on the calling thread.
    #[must_use]
    pub fn thread_last_error() -> u32 {
        THREAD_LAST_ERROR.with(Cell::get)
    }

    /// Returns whether thread impersonation is currently active.
    #[must_use]
    pub fn is_impersonating(&self) -> bool {
        self.impersonating.load(Ordering::Acquire)
    }

    pub(crate) fn set_impersonating(&self, active: bool) {
        self.impersonating.store(active, Ordering::Release);
    }

    /// Returns the number of currently active registered waits.
    #[must_use]
    pub fn active_wait_count(&self) -> usize {
        self.wait_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the current dimensions `(cols, rows)` of a tracked pseudoconsole handle.
    #[must_use]
    pub fn pseudo_console_size(&self, hpcon: usize) -> Option<(i16, i16)> {
        self.pseudo_consoles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hpcon)
            .map(|entry| (entry.cols, entry.rows))
    }

    /// Returns the live [`LinuxPty`] associated with `hpcon`, if any.
    #[must_use]
    pub fn pseudo_console_pty(&self, hpcon: usize) -> Option<Arc<LinuxPty>> {
        self.pseudo_consoles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hpcon)
            .and_then(|entry| entry.pty.clone())
    }

    /// Returns the raw `(h_input, h_output, flags)` recorded for a tracked pseudoconsole.
    #[must_use]
    pub fn pseudo_console_pipes(&self, hpcon: usize) -> Option<(usize, usize, u32)> {
        self.pseudo_consoles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hpcon)
            .map(|entry| (entry.h_input, entry.h_output, entry.flags))
    }

    /// Registers a standalone window handle and class name for unit testing.
    pub fn register_standalone_window(&self, hwnd: u64, class_name: &str) {
        if hwnd != 0 {
            self.standalone_windows
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(hwnd, class_name.to_owned());
        }
    }

    /// Registers a synthetic process handle -> PID mapping for unit testing.
    pub fn register_test_process(&self, handle: usize, pid: u32) {
        if handle != 0 {
            self.test_processes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(handle, pid);
        }
    }

    /// Allocates an in-memory test file handle for standalone `WriteFileEx` testing.
    #[must_use]
    pub fn allocate_test_file(&self) -> usize {
        let h = self.next_test_file_handle.fetch_add(1, Ordering::Relaxed);
        self.test_files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, Vec::new());
        h
    }

    /// Reads bytes written to a standalone in-memory test file handle.
    #[must_use]
    pub fn read_test_file(&self, handle: usize) -> Option<Vec<u8>> {
        self.test_files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned()
    }

    /// Returns the associated `HIMC` for `hwnd` if set by `ImmAssociateContextEx`.
    #[must_use]
    pub fn imm_context_for(&self, hwnd: u64) -> Option<usize> {
        self.imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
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

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_deref()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    fn windows(&self) -> Option<Arc<WindowRuntime>> {
        self.attached_windows
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn is_known_window(&self, hwnd: u64) -> bool {
        if hwnd == 0 {
            return false;
        }
        if self
            .windows()
            .is_some_and(|w| w.window_state(hwnd).is_some())
        {
            return true;
        }
        if active_hooks().is_some_and(|h| (h.is_known_window)(hwnd)) {
            return true;
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hwnd)
    }

    fn resolve_window_class_name(&self, hwnd: u64) -> Option<String> {
        if let Some(name) = self
            .windows()
            .and_then(|w| w.window_state(hwnd))
            .map(|ws| ws.class_name)
            .filter(|name| !name.is_empty())
        {
            return Some(name);
        }
        if let Some(name) = active_hooks()
            .and_then(|h| (h.window_class_name)(hwnd))
            .filter(|name| !name.is_empty())
        {
            return Some(name);
        }
        self.standalone_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .cloned()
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

fn copy_utf16_bounded(dst: *mut u16, cap_units: usize, text: &str) -> usize {
    if cap_units == 0 {
        return 0;
    }
    let mut written = 0usize;
    for unit in text.encode_utf16() {
        if written + 1 >= cap_units {
            break;
        }
        // SAFETY: Caller verified `dst` holds at least `cap_units` writable `u16` elements.
        unsafe { ptr::write_unaligned(dst.add(written), unit) };
        written += 1;
    }
    // SAFETY: `written < cap_units`.
    unsafe { ptr::write_unaligned(dst.add(written), 0) };
    written
}

/// Reads `OBJECT_ATTRIBUTES.ObjectName` (`UNICODE_STRING`) on Win64.
///
/// # Safety
/// Caller ensures `object_attributes` passed `is_valid_guest_ptr`.
unsafe fn read_object_attributes_name(object_attributes: *const c_void) -> Option<String> {
    // Win64 `OBJECT_ATTRIBUTES`:
    //   +0x00: Length: u32
    //   +0x08: RootDirectory: HANDLE
    //   +0x10: ObjectName: PUNICODE_STRING
    let base = object_attributes.cast::<u8>();
    // SAFETY: `object_attributes` passed guest pointer validation.
    let len = unsafe { ptr::read_unaligned(base.cast::<u32>()) };
    if len < 24 {
        return None;
    }
    // SAFETY: Offset 0x10 lies within validated `OBJECT_ATTRIBUTES` (>= 24 bytes).
    let uni_ptr = unsafe { ptr::read_unaligned(base.add(0x10).cast::<usize>()) };
    if uni_ptr < MIN_VALID_GUEST_PTR {
        return None;
    }
    let uni = uni_ptr as *const u8;
    // Win64 `UNICODE_STRING`:
    //   +0x00: Length: u16 (bytes)
    //   +0x02: MaximumLength: u16 (bytes)
    //   +0x08: Buffer: PWSTR
    // SAFETY: `uni_ptr >= MIN_VALID_GUEST_PTR`.
    let byte_len = unsafe { ptr::read_unaligned(uni.cast::<u16>()) } as usize;
    // SAFETY: Offset 0x08 holds `Buffer` pointer.
    let buf_ptr = unsafe { ptr::read_unaligned(uni.add(0x08).cast::<usize>()) };
    if byte_len == 0 {
        return Some(String::new());
    }
    if buf_ptr < MIN_VALID_GUEST_PTR || byte_len % 2 != 0 {
        return None;
    }
    let unit_len = (byte_len / 2).min(4096);
    let buf = buf_ptr as *const u16;
    let mut units = Vec::with_capacity(unit_len);
    for idx in 0..unit_len {
        // SAFETY: Bounded read across `unit_len` UTF-16LE code units.
        units.push(unsafe { ptr::read_unaligned(buf.add(idx)) });
    }
    Some(String::from_utf16_lossy(&units))
}

fn nt_path_to_win32(nt_path: &str) -> String {
    if let Some(rest) = nt_path.strip_prefix(r"\??\") {
        return rest.to_owned();
    }
    if let Some(rest) = nt_path.strip_prefix(r"\DosDevices\") {
        return rest.to_owned();
    }
    if let Some(rest) = nt_path.strip_prefix(r"\Device\NamedPipe\") {
        return format!(r"\\.\pipe\{rest}");
    }
    nt_path.to_owned()
}

fn write_io_status(io_status_block: *mut [u64; 2], status: i32, info: u64) {
    // SAFETY: Caller verified `is_valid_guest_mut_ptr(io_status_block)`.
    unsafe {
        ptr::write_unaligned(io_status_block, [status as i64 as u64, info]);
    }
}

// ---- 1. kernel32.dll / kernelbase.dll (9 symbols) ----

win64_abi_fn!(hle_get_process_id(process: *mut c_void) -> u32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(KERNEL32_DLL, "GetProcessId", HleCallDisposition::Handled);
    if process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let raw = process as usize;
    if raw == INVALID_HANDLE_VAL
        || raw == PROCESS_OPEN_HANDLE_LINUX64
        || raw == PROCESS_OPEN_HANDLE_BGFX
    {
        st.set_last_error(ERROR_SUCCESS);
        return std::process::id().max(1);
    }
    if let Some(&pid) = st
        .test_processes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&raw)
    {
        st.set_last_error(ERROR_SUCCESS);
        return pid;
    }
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_register_wait_for_single_object(
    ph_new_wait_object: *mut *mut c_void,
    object: *mut c_void,
    callback: *const c_void,
    context: *mut c_void,
    dw_milliseconds: u32,
    dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        KERNEL32_DLL,
        "RegisterWaitForSingleObject",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ph_new_wait_object) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `ph_new_wait_object` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(ph_new_wait_object, ptr::null_mut()) };
    if object.is_null() || object as usize == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(callback) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let handle = st.next_wait_handle.fetch_add(1, Ordering::Relaxed);
    st.wait_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            WaitRegistration {
                object: object as usize,
                callback: callback as usize,
                context: context as usize,
                milliseconds: dw_milliseconds,
                flags: dw_flags,
            },
        );
    // SAFETY: `ph_new_wait_object` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(ph_new_wait_object, handle as *mut c_void) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

fn unregister_wait_common(
    wait_handle: *mut c_void,
    completion_event: *mut c_void,
    sym: &str,
) -> i32 {
    let _ = completion_event;
    let st = &default_os_ext().alacritty_ext;
    st.record_call(KERNEL32_DLL, sym, HleCallDisposition::Handled);
    if wait_handle.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let removed = st
        .wait_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(wait_handle as usize))
        .is_some();
    if !removed {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
}

win64_abi_fn!(hle_unregister_wait(wait_handle: *mut c_void) -> i32 {
    unregister_wait_common(wait_handle, ptr::null_mut(), "UnregisterWait")
});

win64_abi_fn!(hle_unregister_wait_ex(
    wait_handle: *mut c_void,
    completion_event: *mut c_void,
) -> i32 {
    unregister_wait_common(wait_handle, completion_event, "UnregisterWaitEx")
});

win64_abi_fn!(hle_read_directory_changes_w(
    h_directory: *mut c_void,
    lp_buffer: *mut c_void,
    n_buffer_length: u32,
    b_watch_subtree: i32,
    dw_notify_filter: u32,
    lp_bytes_returned: *mut u32,
    lp_overlapped: *mut c_void,
    lp_completion_routine: *const c_void,
) -> i32 {
    let _ = (b_watch_subtree, lp_completion_routine);
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        KERNEL32_DLL,
        "ReadDirectoryChangesW",
        HleCallDisposition::Stubbed,
    );
    if h_directory.is_null() || h_directory as usize == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) || n_buffer_length < 12 || dw_notify_filter == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if is_valid_guest_mut_ptr(lp_bytes_returned) {
        // SAFETY: `lp_bytes_returned` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(lp_bytes_returned, 0) };
    }
    if lp_overlapped.is_null() {
        st.set_last_error(ERROR_NOT_SUPPORTED);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_overlapped) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `OVERLAPPED` begins with `Internal: usize` and `InternalHigh: usize`.
    unsafe {
        ptr::write_unaligned(lp_overlapped.cast::<usize>(), STATUS_PENDING);
        ptr::write_unaligned(lp_overlapped.cast::<usize>().add(1), 0usize);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_write_file_ex(
    h_file: *mut c_void,
    lp_buffer: *const u8,
    n_number_of_bytes_to_write: u32,
    lp_overlapped: *mut c_void,
    lp_completion_routine: *const c_void,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(KERNEL32_DLL, "WriteFileEx", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_overlapped)
        || (n_number_of_bytes_to_write > 0 && !is_valid_guest_ptr(lp_buffer))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if h_file.is_null() || h_file as usize == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }

    let (err, transferred) = if let Some(hooks) = active_hooks() {
        let mut written = 0u32;
        let ok = (hooks.write_file)(
            h_file,
            lp_buffer,
            n_number_of_bytes_to_write,
            &raw mut written,
            lp_overlapped,
        );
        if ok == 0 {
            return 0;
        }
        ((hooks.get_last_error)(), written)
    } else {
        let raw = h_file as usize;
        // SAFETY: `lp_buffer` was pointer-validated when `n_number_of_bytes_to_write > 0`.
        let slice = if n_number_of_bytes_to_write == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(lp_buffer, n_number_of_bytes_to_write as usize) }
        };
        if raw == STD_OUTPUT_SENTINEL
            || raw == STD_ERROR_SENTINEL
            || raw == STD_OUTPUT_U32
            || raw == STD_ERROR_U32
        {
            // Accept standard output/error sentinels cleanly in standalone mode.
        } else if let Some(buf) = st
            .test_files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&raw)
        {
            buf.extend_from_slice(slice);
        } else {
            st.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        // SAFETY: `lp_overlapped` passed `is_valid_guest_mut_ptr`.
        unsafe {
            ptr::write_unaligned(lp_overlapped.cast::<usize>(), 0);
            ptr::write_unaligned(
                lp_overlapped.cast::<usize>().add(1),
                n_number_of_bytes_to_write as usize,
            );
        }
        st.set_last_error(ERROR_SUCCESS);
        (ERROR_SUCCESS, n_number_of_bytes_to_write)
    };

    if is_valid_guest_ptr(lp_completion_routine) {
        // SAFETY: Caller provides Win64 `LPOVERLAPPED_COMPLETION_ROUTINE(dwErrorCode, dwNumberOfBytesTransfered, lpOverlapped)`.
        let cb: win64_fn_ptr!(fn(u32, u32, *mut c_void) -> ()) =
            unsafe { std::mem::transmute(lp_completion_routine as usize) };
        unsafe { cb(err, transferred, lp_overlapped) };
    }
    1
});

win64_abi_fn!(hle_get_windows_directory_w(lp_buffer: *mut u16, u_size: u32) -> u32 {
    const WINDOWS_DIR: &str = r"C:\Windows";
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetWindowsDirectoryW",
        HleCallDisposition::Handled,
    );
    let len_units = WINDOWS_DIR.encode_utf16().count();
    let needed = len_units + 1;
    if lp_buffer.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return needed as u32;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (u_size as usize) < needed {
        st.set_last_error(ERROR_SUCCESS);
        return needed as u32;
    }
    let copied = copy_utf16_bounded(lp_buffer, u_size as usize, WINDOWS_DIR);
    st.set_last_error(ERROR_SUCCESS);
    copied as u32
});

fn decode_coord(packed: u32) -> (i16, i16) {
    let cols = (packed & 0xFFFF) as u16 as i16;
    let rows = ((packed >> 16) & 0xFFFF) as u16 as i16;
    (cols, rows)
}

win64_abi_fn!(hle_create_pseudo_console(
    size: u32,
    h_input: *mut c_void,
    h_output: *mut c_void,
    dw_flags: u32,
    ph_pc: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreatePseudoConsole",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ph_pc) {
        return E_INVALIDARG;
    }
    // SAFETY: `ph_pc` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(ph_pc, ptr::null_mut()) };
    let (cols, rows) = decode_coord(size);
    let known_flags = super::conpty_linux::PSEUDOCONSOLE_INHERIT_CURSOR
        | super::conpty_linux::PSEUDOCONSOLE_RESIZE_QUIRK
        | super::conpty_linux::PSEUDOCONSOLE_WIN32_INPUT_MODE
        | super::conpty_linux::PSEUDOCONSOLE_PASSTHROUGH_MODE;
    if cols <= 0
        || rows <= 0
        || (dw_flags & !known_flags) != 0
        || h_input.is_null()
        || h_input as usize == INVALID_HANDLE_VAL
        || h_output.is_null()
        || h_output as usize == INVALID_HANDLE_VAL
    {
        return E_INVALIDARG;
    }
    let pty = match LinuxPty::open(cols, rows) {
        Ok(p) => Some(Arc::new(p)),
        Err(_) => {
            st.set_last_error(ERROR_ACCESS_DENIED);
            return E_FAIL;
        }
    };
    let handle = st.next_hpcon_handle.fetch_add(1, Ordering::Relaxed);
    st.pseudo_consoles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            PseudoConsoleEntry {
                cols,
                rows,
                h_input: h_input as usize,
                h_output: h_output as usize,
                flags: dw_flags,
                pty: pty.clone(),
            },
        );
    if let (Some(hooks), Some(pty_arc)) = (active_hooks(), pty) {
        if let Some(start) = hooks.start_conpty_bridge {
            start(handle, h_input as usize, h_output as usize, pty_arc);
        }
    }
    // SAFETY: `ph_pc` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(ph_pc, handle as *mut c_void) };
    st.set_last_error(ERROR_SUCCESS);
    S_OK
});

win64_abi_fn!(hle_resize_pseudo_console(h_pc: *mut c_void, size: u32) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        KERNEL32_DLL,
        "ResizePseudoConsole",
        HleCallDisposition::Handled,
    );
    let (cols, rows) = decode_coord(size);
    if cols <= 0 || rows <= 0 {
        return E_INVALIDARG;
    }
    if h_pc.is_null() {
        return E_HANDLE;
    }
    let pty = {
        let mut pcs = st
            .pseudo_consoles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = pcs.get_mut(&(h_pc as usize)) else {
            return E_HANDLE;
        };
        entry.cols = cols;
        entry.rows = rows;
        entry.pty.clone()
    };
    if let Some(pty) = pty {
        if pty.resize(cols, rows).is_err() {
            return E_FAIL;
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    S_OK
});

win64_abi_fn!(hle_close_pseudo_console(h_pc: *mut c_void) -> () {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        KERNEL32_DLL,
        "ClosePseudoConsole",
        HleCallDisposition::Handled,
    );
    if !h_pc.is_null() {
        let hpcon = h_pc as usize;
        let removed = st
            .pseudo_consoles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hpcon);
        if let Some(entry) = removed {
            if let Some(stop) = active_hooks().and_then(|h| h.stop_conpty_bridge) {
                stop(hpcon);
            }
            if let Some(pty) = entry.pty {
                pty.close();
            }
        }
    }
});

// ---- 2. advapi32.dll (2 symbols) ----

win64_abi_fn!(hle_revert_to_self() -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(ADVAPI32_DLL, "RevertToSelf", HleCallDisposition::Handled);
    st.impersonating.store(false, Ordering::Release);
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_impersonate_anonymous_token(thread_handle: *mut c_void) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        ADVAPI32_DLL,
        "ImpersonateAnonymousToken",
        HleCallDisposition::Handled,
    );
    if thread_handle.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.impersonating.store(true, Ordering::Release);
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. ntdll.dll (2 symbols) ----

win64_abi_fn!(hle_nt_open_file(
    file_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *const c_void,
    io_status_block: *mut [u64; 2],
    _share_access: u32,
    _open_options: u32,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(NTDLL_DLL, "NtOpenFile", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(file_handle)
        || !is_valid_guest_ptr(object_attributes)
        || !is_valid_guest_mut_ptr(io_status_block)
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // SAFETY: `file_handle` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(file_handle, ptr::null_mut()) };
    // SAFETY: `object_attributes` passed `is_valid_guest_ptr`.
    let Some(raw_name) = (unsafe { read_object_attributes_name(object_attributes) }) else {
        write_io_status(io_status_block, NTSTATUS_OBJECT_NAME_INVALID, 0);
        return NTSTATUS_OBJECT_NAME_INVALID;
    };
    if raw_name.is_empty() {
        write_io_status(io_status_block, NTSTATUS_OBJECT_NAME_INVALID, 0);
        return NTSTATUS_OBJECT_NAME_INVALID;
    }
    let normalized_dev = raw_name.replace('/', "\\").to_ascii_lowercase();
    if normalized_dev == r"\device\cng" || normalized_dev == r"\device\ksecdd" {
        let handle = default_os_ext().uv_ext.open_cng_handle();
        // SAFETY: `file_handle` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(file_handle, handle as *mut c_void) };
        write_io_status(io_status_block, NTSTATUS_SUCCESS, FILE_OPENED);
        return NTSTATUS_SUCCESS;
    }
    let win32_path = nt_path_to_win32(&raw_name);
    if let Some(hooks) = active_hooks() {
        match (hooks.open_existing_file)(&win32_path, desired_access) {
            Ok(handle) => {
                // SAFETY: `file_handle` passed `is_valid_guest_mut_ptr`.
                unsafe { ptr::write_unaligned(file_handle, handle as usize as *mut c_void) };
                write_io_status(io_status_block, NTSTATUS_SUCCESS, FILE_OPENED);
                return NTSTATUS_SUCCESS;
            }
            Err(err) => {
                let status = match err {
                    ERROR_ACCESS_DENIED => NTSTATUS_ACCESS_DENIED,
                    ERROR_INVALID_PARAMETER => NTSTATUS_INVALID_PARAMETER,
                    _ => NTSTATUS_OBJECT_NAME_NOT_FOUND,
                };
                write_io_status(io_status_block, status, 0);
                return status;
            }
        }
    }
    if let Some(vfs) = st.vfs() {
        if let Ok((_, host_path)) = vfs.resolve_guest_path(&win32_path) {
            if host_path.exists() {
                let handle = st.allocate_test_file();
                // SAFETY: `file_handle` passed `is_valid_guest_mut_ptr`.
                unsafe { ptr::write_unaligned(file_handle, handle as *mut c_void) };
                write_io_status(io_status_block, NTSTATUS_SUCCESS, FILE_OPENED);
                return NTSTATUS_SUCCESS;
            }
        }
    }
    write_io_status(io_status_block, NTSTATUS_OBJECT_NAME_NOT_FOUND, 0);
    NTSTATUS_OBJECT_NAME_NOT_FOUND
});

win64_abi_fn!(hle_nt_create_named_pipe_file(
    file_handle: *mut *mut c_void,
    _desired_access: u32,
    object_attributes: *const c_void,
    io_status_block: *mut [u64; 2],
    _share_access: u32,
    _create_disposition: u32,
    _create_options: u32,
    _named_pipe_type: u32,
    _read_mode: u32,
    _completion_mode: u32,
    _maximum_instances: u32,
    _inbound_quota: u32,
    _outbound_quota: u32,
    _default_timeout: *const i64,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        NTDLL_DLL,
        "NtCreateNamedPipeFile",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(file_handle)
        || !is_valid_guest_ptr(object_attributes)
        || !is_valid_guest_mut_ptr(io_status_block)
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // SAFETY: `file_handle` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(file_handle, ptr::null_mut()) };
    // SAFETY: `object_attributes` passed `is_valid_guest_ptr`.
    let Some(raw_name) = (unsafe { read_object_attributes_name(object_attributes) }) else {
        write_io_status(io_status_block, NTSTATUS_OBJECT_NAME_INVALID, 0);
        return NTSTATUS_OBJECT_NAME_INVALID;
    };
    if raw_name.is_empty() {
        write_io_status(io_status_block, NTSTATUS_OBJECT_NAME_INVALID, 0);
        return NTSTATUS_OBJECT_NAME_INVALID;
    }
    let pipe_name = nt_path_to_win32(&raw_name);
    let handle = if let Some(h) = active_hooks().and_then(|hooks| (hooks.create_named_pipe)(&pipe_name)) {
        h as usize
    } else {
        let h = st.next_pipe_handle.fetch_add(1, Ordering::Relaxed);
        st.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, pipe_name);
        h
    };
    // SAFETY: `file_handle` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(file_handle, handle as *mut c_void) };
    write_io_status(io_status_block, NTSTATUS_SUCCESS, FILE_CREATED);
    NTSTATUS_SUCCESS
});

// ---- 4. opengl32.dll WGL stubs (2 symbols) ----

win64_abi_fn!(hle_wgl_share_lists(hglrc1: *mut c_void, hglrc2: *mut c_void) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(OPENGL32_DLL, "wglShareLists", HleCallDisposition::Stubbed);
    if hglrc1.is_null() || hglrc2.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
    } else {
        st.set_last_error(ERROR_NOT_SUPPORTED);
    }
    0
});

win64_abi_fn!(hle_wgl_get_current_dc() -> *mut c_void {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(OPENGL32_DLL, "wglGetCurrentDC", HleCallDisposition::Stubbed);
    st.set_last_error(ERROR_SUCCESS);
    ptr::null_mut()
});

// ---- 5. user32.dll (7 symbols) ----

win64_abi_fn!(hle_get_class_name_w(
    hwnd: *mut c_void,
    lp_class_name: *mut u16,
    n_max_count: i32,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(USER32_DLL, "GetClassNameW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(lp_class_name) || n_max_count <= 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    let class_name = st
        .resolve_window_class_name(h)
        .unwrap_or_else(|| "AnotherLayerWindow".to_owned());
    let copied = copy_utf16_bounded(lp_class_name, n_max_count as usize, &class_name);
    st.set_last_error(ERROR_SUCCESS);
    copied as i32
});

win64_abi_fn!(hle_redraw_window(
    hwnd: *mut c_void,
    _lprc_update: *const Rect,
    _hrgn_update: *mut c_void,
    flags: u32,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(USER32_DLL, "RedrawWindow", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if h != 0 && !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if h != 0 {
        if (flags & RDW_INVALIDATE) != 0 {
            if let Some(hooks) = active_hooks() {
                (hooks.set_dirty_paint)(h);
            }
        } else if (flags & RDW_VALIDATE) != 0 {
            default_os_ext()
                .godot_user32_final_a_m
                .set_update_rect(h, None);
            if let Some(hooks) = active_hooks() {
                (hooks.clear_dirty_paint)(h);
            }
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_monitor_from_rect(lprc: *const Rect, dw_flags: u32) -> *mut c_void {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(USER32_DLL, "MonitorFromRect", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lprc) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    // SAFETY: `lprc` passed `is_valid_guest_ptr`.
    let rect = unsafe { ptr::read_unaligned(lprc) };
    let intersects_primary = rect.left < engine_ui_sys::VIRTUAL_DISPLAY_WIDTH
        && rect.right > 0
        && rect.top < engine_ui_sys::VIRTUAL_DISPLAY_HEIGHT
        && rect.bottom > 0;
    let default_primary_or_nearest = (dw_flags
        & (engine_ui_sys::MONITOR_DEFAULTTOPRIMARY | engine_ui_sys::MONITOR_DEFAULTTONEAREST))
        != 0;
    st.set_last_error(ERROR_SUCCESS);
    if intersects_primary || default_primary_or_nearest {
        engine_ui_sys::PRIMARY_HMONITOR as *mut c_void
    } else {
        ptr::null_mut()
    }
});

win64_abi_fn!(hle_map_virtual_key_ex_w(
    u_code: u32,
    u_map_type: u32,
    dwhkl: *mut c_void,
) -> u32 {
    default_os_ext().alacritty_ext.record_call(
        USER32_DLL,
        "MapVirtualKeyExW",
        HleCallDisposition::Handled,
    );
    default_os_ext().godot_user32_final_a_m.map_virtual_key_ex(u_code, u_map_type, dwhkl)
});

win64_abi_fn!(hle_msg_wait_for_multiple_objects_ex(
    n_count: u32,
    p_handles: *const *mut c_void,
    dw_milliseconds: u32,
    dw_wake_mask: u32,
    dw_flags: u32,
) -> u32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        USER32_DLL,
        "MsgWaitForMultipleObjectsEx",
        HleCallDisposition::Handled,
    );
    if (dw_flags & !MWMO_VALID_MASK) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    let f_wait_all = i32::from((dw_flags & MWMO_WAITALL) != 0);
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "MsgWaitForMultipleObjects") {
        // SAFETY: `MsgWaitForMultipleObjects` matches `fn(u32, *const *mut c_void, i32, u32, u32) -> u32`.
        let f: win64_fn_ptr!(fn(u32, *const *mut c_void, i32, u32, u32) -> u32) =
            unsafe { std::mem::transmute(addr as usize) };
        return unsafe { f(n_count, p_handles, f_wait_all, dw_milliseconds, dw_wake_mask) };
    }
    WAIT_FAILED
});

win64_abi_fn!(hle_get_system_menu(hwnd: *mut c_void, b_revert: i32) -> *mut c_void {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(USER32_DLL, "GetSystemMenu", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return ptr::null_mut();
    }
    let mut menus = st
        .sys_menus
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if b_revert != 0 {
        menus.remove(&h);
        st.set_last_error(ERROR_SUCCESS);
        return ptr::null_mut();
    }
    let hmenu = *menus
        .entry(h)
        .or_insert_with(|| st.next_menu_handle.fetch_add(1, Ordering::Relaxed));
    st.set_last_error(ERROR_SUCCESS);
    hmenu as *mut c_void
});

win64_abi_fn!(hle_invalidate_rgn(
    hwnd: *mut c_void,
    _h_rgn: *mut c_void,
    _b_erase: i32,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(USER32_DLL, "InvalidateRgn", HleCallDisposition::Handled);
    let h = hwnd as usize as u64;
    if h != 0 && !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if h != 0 {
        if let Some(hooks) = active_hooks() {
            (hooks.set_dirty_paint)(h);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 6. imm32.dll (1 symbol) ----

win64_abi_fn!(hle_imm_associate_context_ex(
    hwnd: *mut c_void,
    h_imc: *mut c_void,
    dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().alacritty_ext;
    st.record_call(
        IMM32_DLL,
        "ImmAssociateContextEx",
        HleCallDisposition::Handled,
    );
    let h = hwnd as usize as u64;
    if !st.is_known_window(h) {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if (dw_flags & !IACE_VALID_MASK) != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.imm_contexts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, h_imc as usize);
    default_os_ext()
        .comctl_comdlg_imm
        .imm_associate_context_ex(hwnd, h_imc, dw_flags);
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 7. ucrtbase.dll / msvcrt.dll math (1 symbol) ----

win64_abi_fn!(hle_crt_underscore_hypotf(x: f32, y: f32) -> f32 {
    default_os_ext().alacritty_ext.record_call(
        UCRTBASE_DLL,
        "_hypotf",
        HleCallDisposition::Handled,
    );
    x.hypot(y)
});

// ---- Dispatch & Classification ----

/// Classifies symbols owned by `alacritty_ext` for `al-hle::resolver::classify_import`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "GetProcessId"
            | "RegisterWaitForSingleObject"
            | "UnregisterWait"
            | "UnregisterWaitEx"
            | "WriteFileEx"
            | "GetWindowsDirectoryW"
            | "CreatePseudoConsole"
            | "ResizePseudoConsole"
            | "ClosePseudoConsole",
        ) => Some(ImportResolution::HleImplemented),
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadDirectoryChangesW") => {
            Some(ImportResolution::HleStubbed)
        }
        (ADVAPI32_DLL, "RevertToSelf" | "ImpersonateAnonymousToken") => {
            Some(ImportResolution::HleImplemented)
        }
        (NTDLL_DLL, "NtOpenFile" | "NtCreateNamedPipeFile") => {
            Some(ImportResolution::HleImplemented)
        }
        (OPENGL32_DLL, "wglShareLists" | "wglGetCurrentDC") => Some(ImportResolution::HleStubbed),
        (
            USER32_DLL,
            "GetClassNameW"
            | "RedrawWindow"
            | "MonitorFromRect"
            | "MapVirtualKeyExW"
            | "MsgWaitForMultipleObjectsEx"
            | "GetSystemMenu"
            | "InvalidateRgn",
        ) => Some(ImportResolution::HleImplemented),
        (IMM32_DLL, "ImmAssociateContextEx") => Some(ImportResolution::HleImplemented),
        (UCRTBASE_DLL | MSVCRT_DLL, "_hypotf") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "GetProcessId") => hle_get_process_id as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "RegisterWaitForSingleObject") => {
            hle_register_wait_for_single_object as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "UnregisterWait") => {
            hle_unregister_wait as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "UnregisterWaitEx") => {
            hle_unregister_wait_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadDirectoryChangesW") => {
            hle_read_directory_changes_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WriteFileEx") => hle_write_file_ex as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetWindowsDirectoryW") => {
            hle_get_windows_directory_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreatePseudoConsole") => {
            hle_create_pseudo_console as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ResizePseudoConsole") => {
            hle_resize_pseudo_console as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ClosePseudoConsole") => {
            hle_close_pseudo_console as *const () as usize
        }

        (ADVAPI32_DLL, "RevertToSelf") => hle_revert_to_self as *const () as usize,
        (ADVAPI32_DLL, "ImpersonateAnonymousToken") => {
            hle_impersonate_anonymous_token as *const () as usize
        }

        (NTDLL_DLL, "NtOpenFile") => hle_nt_open_file as *const () as usize,
        (NTDLL_DLL, "NtCreateNamedPipeFile") => hle_nt_create_named_pipe_file as *const () as usize,

        (OPENGL32_DLL, "wglShareLists") => hle_wgl_share_lists as *const () as usize,
        (OPENGL32_DLL, "wglGetCurrentDC") => hle_wgl_get_current_dc as *const () as usize,

        (USER32_DLL, "GetClassNameW") => hle_get_class_name_w as *const () as usize,
        (USER32_DLL, "RedrawWindow") => hle_redraw_window as *const () as usize,
        (USER32_DLL, "MonitorFromRect") => hle_monitor_from_rect as *const () as usize,
        (USER32_DLL, "MapVirtualKeyExW") => hle_map_virtual_key_ex_w as *const () as usize,
        (USER32_DLL, "MsgWaitForMultipleObjectsEx") => {
            hle_msg_wait_for_multiple_objects_ex as *const () as usize
        }
        (USER32_DLL, "GetSystemMenu") => hle_get_system_menu as *const () as usize,
        (USER32_DLL, "InvalidateRgn") => hle_invalidate_rgn as *const () as usize,

        (IMM32_DLL, "ImmAssociateContextEx") => hle_imm_associate_context_ex as *const () as usize,

        (UCRTBASE_DLL | MSVCRT_DLL, "_hypotf") => hle_crt_underscore_hypotf as *const () as usize,

        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use al_loader::ImportSymbol;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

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

    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        _pad: u32,
        buffer: *const u16,
    }

    #[repr(C)]
    struct ObjectAttributes {
        length: u32,
        _pad: u32,
        root_directory: *mut c_void,
        object_name: *const UnicodeString,
        attributes: u32,
        _pad2: u32,
        security_descriptor: *mut c_void,
        security_quality_of_service: *mut c_void,
    }

    #[test]
    fn all_24_alacritty_exports_resolve_and_classify() {
        let cases: &[(&str, &str, ImportResolution)] = &[
            (
                "kernel32.dll",
                "GetProcessId",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "RegisterWaitForSingleObject",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "UnregisterWait",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "ReadDirectoryChangesW",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "WriteFileEx",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "GetWindowsDirectoryW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "CreatePseudoConsole",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "ResizePseudoConsole",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "ClosePseudoConsole",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RevertToSelf",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "ImpersonateAnonymousToken",
                ImportResolution::HleImplemented,
            ),
            ("ntdll.dll", "NtOpenFile", ImportResolution::HleImplemented),
            (
                "ntdll.dll",
                "NtCreateNamedPipeFile",
                ImportResolution::HleImplemented,
            ),
            (
                "opengl32.dll",
                "wglShareLists",
                ImportResolution::HleStubbed,
            ),
            (
                "opengl32.dll",
                "wglGetCurrentDC",
                ImportResolution::HleStubbed,
            ),
            (
                "user32.dll",
                "GetClassNameW",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "RedrawWindow",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "MonitorFromRect",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "MapVirtualKeyExW",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "MsgWaitForMultipleObjectsEx",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "GetSystemMenu",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "InvalidateRgn",
                ImportResolution::HleImplemented,
            ),
            (
                "imm32.dll",
                "ImmAssociateContextEx",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-crt-math-l1-1-0.dll",
                "_hypotf",
                ImportResolution::HleImplemented,
            ),
        ];
        assert_eq!(cases.len(), 24);
        for &(dll, sym, expected) in cases {
            let imp = ImportSymbol::ByName {
                hint: 0,
                name: sym.to_owned(),
            };
            assert_eq!(classify_import(dll, &imp), expected, "{dll}!{sym}");
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup_win64_os_export({dll}, {sym})"
            );
        }
    }

    #[test]
    fn kernel32_process_wait_dir_conpty_and_writefileex_semantics() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().alacritty_ext;
        st.reset();

        let f_get_pid: abi_fn!(fn(*mut c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetProcessId").unwrap() as usize,
            )
        };
        let f_reg_wait: abi_fn!(
            fn(*mut *mut c_void, *mut c_void, *const c_void, *mut c_void, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "RegisterWaitForSingleObject").unwrap()
                    as usize,
            )
        };
        let f_unreg_wait: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "UnregisterWait").unwrap() as usize,
            )
        };
        let f_read_dir: abi_fn!(
            fn(
                *mut c_void,
                *mut c_void,
                u32,
                i32,
                u32,
                *mut u32,
                *mut c_void,
                *const c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "ReadDirectoryChangesW").unwrap() as usize,
            )
        };
        let f_write_ex: abi_fn!(
            fn(*mut c_void, *const u8, u32, *mut c_void, *const c_void) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "WriteFileEx").unwrap() as usize,
            )
        };
        let f_win_dir: abi_fn!(fn(*mut u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetWindowsDirectoryW").unwrap() as usize,
            )
        };
        let f_create_pc: abi_fn!(fn(u32, *mut c_void, *mut c_void, u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CreatePseudoConsole").unwrap() as usize,
            )
        };
        let f_resize_pc: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "ResizePseudoConsole").unwrap() as usize,
            )
        };
        let f_close_pc: abi_fn!(fn(*mut c_void) -> ()) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "ClosePseudoConsole").unwrap() as usize,
            )
        };

        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn wait_cb(_ctx: *mut c_void, _timed_out: u8) {}
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn wait_cb(_ctx: *mut c_void, _timed_out: u8) {}

        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn write_apc_cb(err: u32, bytes: u32, ov: *mut c_void) {
            assert_eq!(err, 0);
            assert_eq!(bytes, 5);
            let slot = ov.cast::<usize>().add(2);
            ptr::write_unaligned(slot, 0xCAFE_BEEF);
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn write_apc_cb(err: u32, bytes: u32, ov: *mut c_void) {
            assert_eq!(err, 0);
            assert_eq!(bytes, 5);
            let slot = ov.cast::<usize>().add(2);
            ptr::write_unaligned(slot, 0xCAFE_BEEF);
        }

        unsafe {
            assert_eq!(f_get_pid(ptr::null_mut()), 0);
            assert_eq!(AlacrittyExtState::thread_last_error(), ERROR_INVALID_HANDLE);
            let pid = f_get_pid(INVALID_HANDLE_VAL as *mut c_void);
            assert!(pid > 0);
            assert_eq!(AlacrittyExtState::thread_last_error(), ERROR_SUCCESS);

            st.register_test_process(0x5555_0001, 4242);
            assert_eq!(f_get_pid(0x5555_0001usize as *mut c_void), 4242);

            let mut wait_h: *mut c_void = ptr::null_mut();
            assert_eq!(
                f_reg_wait(
                    &raw mut wait_h,
                    0x1111usize as *mut c_void,
                    wait_cb as *const c_void,
                    ptr::null_mut(),
                    u32::MAX,
                    0x8
                ),
                1
            );
            assert!(!wait_h.is_null());
            assert_eq!(st.active_wait_count(), 1);
            assert_eq!(f_unreg_wait(wait_h), 1);
            assert_eq!(st.active_wait_count(), 0);
            assert_eq!(f_unreg_wait(wait_h), 0);
            assert_eq!(AlacrittyExtState::thread_last_error(), ERROR_INVALID_HANDLE);

            let mut dir_buf = [0u8; 64];
            let mut bytes_ret = 99u32;
            let mut ov = [0usize; 4];
            assert_eq!(
                f_read_dir(
                    0x2222usize as *mut c_void,
                    dir_buf.as_mut_ptr().cast(),
                    64,
                    1,
                    0x1F,
                    &raw mut bytes_ret,
                    ov.as_mut_ptr().cast(),
                    ptr::null(),
                ),
                1
            );
            assert_eq!(bytes_ret, 0);
            assert_eq!(ov[0], STATUS_PENDING);
            assert_eq!(
                f_read_dir(
                    0x2222usize as *mut c_void,
                    dir_buf.as_mut_ptr().cast(),
                    64,
                    0,
                    0x1F,
                    &raw mut bytes_ret,
                    ptr::null_mut(),
                    ptr::null(),
                ),
                0
            );
            assert_eq!(AlacrittyExtState::thread_last_error(), ERROR_NOT_SUPPORTED);

            let tf = st.allocate_test_file();
            let mut ov_write = [0usize; 4];
            assert_eq!(
                f_write_ex(
                    tf as *mut c_void,
                    b"hello".as_ptr(),
                    5,
                    ov_write.as_mut_ptr().cast(),
                    write_apc_cb as *const c_void,
                ),
                1
            );
            assert_eq!(ov_write[2], 0xCAFE_BEEF);
            assert_eq!(st.read_test_file(tf).as_deref(), Some(b"hello".as_slice()));

            assert_eq!(f_win_dir(ptr::null_mut(), 0), 11);
            let mut wbuf = [0u16; 32];
            let n = f_win_dir(wbuf.as_mut_ptr(), 32);
            assert_eq!(n, 10);
            assert_eq!(String::from_utf16_lossy(&wbuf[..n as usize]), r"C:\Windows");

            let packed_80x24 = (24u32 << 16) | 80u32;
            let packed_120x40 = (40u32 << 16) | 120u32;
            let mut hpcon: *mut c_void = ptr::null_mut();
            assert_eq!(
                f_create_pc(
                    packed_80x24,
                    0x1001usize as *mut c_void,
                    0x1002usize as *mut c_void,
                    0,
                    &raw mut hpcon,
                ),
                S_OK
            );
            assert!(!hpcon.is_null());
            assert_eq!(st.pseudo_console_size(hpcon as usize), Some((80, 24)));
            assert_eq!(f_resize_pc(hpcon, packed_120x40), S_OK);
            assert_eq!(st.pseudo_console_size(hpcon as usize), Some((120, 40)));
            f_close_pc(hpcon);
            assert_eq!(st.pseudo_console_size(hpcon as usize), None);
            assert_eq!(f_resize_pc(hpcon, packed_80x24), E_HANDLE);
        }
    }

    #[test]
    fn advapi32_ntdll_wgl_user32_imm32_and_math_semantics() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = &default_os_ext().alacritty_ext;
        st.reset();
        st.register_standalone_window(0x0044_0001, "Window Class");

        let f_imp: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "ImpersonateAnonymousToken").unwrap()
                    as usize,
            )
        };
        let f_rev: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RevertToSelf").unwrap() as usize,
            )
        };
        let f_nt_open: abi_fn!(
            fn(*mut *mut c_void, u32, *const c_void, *mut [u64; 2], u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_win64_os_export("ntdll.dll", "NtOpenFile").unwrap() as usize)
        };
        let f_nt_pipe: abi_fn!(
            fn(
                *mut *mut c_void,
                u32,
                *const c_void,
                *mut [u64; 2],
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                *const i64,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ntdll.dll", "NtCreateNamedPipeFile").unwrap() as usize,
            )
        };
        let f_wgl_share: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("opengl32.dll", "wglShareLists").unwrap() as usize,
            )
        };
        let f_wgl_dc: abi_fn!(fn() -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("opengl32.dll", "wglGetCurrentDC").unwrap() as usize,
            )
        };
        let f_cls_name: abi_fn!(fn(*mut c_void, *mut u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetClassNameW").unwrap() as usize,
            )
        };
        let f_redraw: abi_fn!(fn(*mut c_void, *const Rect, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "RedrawWindow").unwrap() as usize,
            )
        };
        let f_mon_rect: abi_fn!(fn(*const Rect, u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MonitorFromRect").unwrap() as usize,
            )
        };
        let f_map_vk: abi_fn!(fn(u32, u32, *mut c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MapVirtualKeyExW").unwrap() as usize,
            )
        };
        let f_msg_wait: abi_fn!(fn(u32, *const *mut c_void, u32, u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "MsgWaitForMultipleObjectsEx").unwrap()
                    as usize,
            )
        };
        let f_sys_menu: abi_fn!(fn(*mut c_void, i32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetSystemMenu").unwrap() as usize,
            )
        };
        let f_inv_rgn: abi_fn!(fn(*mut c_void, *mut c_void, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "InvalidateRgn").unwrap() as usize,
            )
        };
        let f_imm_assoc: abi_fn!(fn(*mut c_void, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmAssociateContextEx").unwrap() as usize,
            )
        };
        let f_hypotf: abi_fn!(fn(f32, f32) -> f32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "_hypotf").unwrap()
                    as usize,
            )
        };

        let file_w: Vec<u16> = r"\??\C:\missing.txt".encode_utf16().collect();
        let file_uni = UnicodeString {
            length: (file_w.len() * 2) as u16,
            maximum_length: (file_w.len() * 2) as u16,
            _pad: 0,
            buffer: file_w.as_ptr(),
        };
        let file_oa = ObjectAttributes {
            length: std::mem::size_of::<ObjectAttributes>() as u32,
            _pad: 0,
            root_directory: ptr::null_mut(),
            object_name: &raw const file_uni,
            attributes: 0,
            _pad2: 0,
            security_descriptor: ptr::null_mut(),
            security_quality_of_service: ptr::null_mut(),
        };

        let pipe_w: Vec<u16> = r"\Device\NamedPipe\alacritty-test".encode_utf16().collect();
        let pipe_uni = UnicodeString {
            length: (pipe_w.len() * 2) as u16,
            maximum_length: (pipe_w.len() * 2) as u16,
            _pad: 0,
            buffer: pipe_w.as_ptr(),
        };
        let pipe_oa = ObjectAttributes {
            length: std::mem::size_of::<ObjectAttributes>() as u32,
            _pad: 0,
            root_directory: ptr::null_mut(),
            object_name: &raw const pipe_uni,
            attributes: 0,
            _pad2: 0,
            security_descriptor: ptr::null_mut(),
            security_quality_of_service: ptr::null_mut(),
        };

        unsafe {
            assert_eq!(f_imp(ptr::null_mut()), 0);
            assert_eq!(f_imp((-2isize) as *mut c_void), 1);
            assert!(st.is_impersonating());
            assert_eq!(f_rev(), 1);
            assert!(!st.is_impersonating());

            let mut out_file: *mut c_void = ptr::null_mut();
            let mut iosb = [0u64; 2];
            assert_eq!(
                f_nt_open(
                    &raw mut out_file,
                    0x8000_0000,
                    (&raw const file_oa).cast(),
                    &raw mut iosb,
                    0,
                    0
                ),
                NTSTATUS_OBJECT_NAME_NOT_FOUND
            );
            assert!(out_file.is_null());

            let mut out_pipe: *mut c_void = ptr::null_mut();
            assert_eq!(
                f_nt_pipe(
                    &raw mut out_pipe,
                    0xC000_0000,
                    (&raw const pipe_oa).cast(),
                    &raw mut iosb,
                    0,
                    2,
                    0,
                    0,
                    0,
                    0,
                    1,
                    4096,
                    4096,
                    ptr::null(),
                ),
                NTSTATUS_SUCCESS
            );
            assert!(!out_pipe.is_null());
            assert_eq!(iosb[1], FILE_CREATED);

            assert_eq!(f_wgl_share(ptr::null_mut(), ptr::null_mut()), 0);
            assert!(f_wgl_dc().is_null());

            let hwnd = 0x0044_0001usize as *mut c_void;
            let mut cname = [0u16; 32];
            let clen = f_cls_name(hwnd, cname.as_mut_ptr(), 32);
            assert_eq!(clen, 12);
            assert_eq!(
                String::from_utf16_lossy(&cname[..clen as usize]),
                "Window Class"
            );

            assert_eq!(
                f_redraw(hwnd, ptr::null(), ptr::null_mut(), RDW_INVALIDATE),
                1
            );
            assert_eq!(f_inv_rgn(hwnd, ptr::null_mut(), 1), 1);

            let rect = Rect {
                left: 10,
                top: 10,
                right: 100,
                bottom: 100,
            };
            assert_eq!(
                f_mon_rect(&raw const rect, engine_ui_sys::MONITOR_DEFAULTTONULL) as usize,
                engine_ui_sys::PRIMARY_HMONITOR
            );
            let offscreen = Rect {
                left: 5000,
                top: 5000,
                right: 5100,
                bottom: 5100,
            };
            assert!(
                f_mon_rect(&raw const offscreen, engine_ui_sys::MONITOR_DEFAULTTONULL).is_null()
            );
            assert_eq!(
                f_mon_rect(
                    &raw const offscreen,
                    engine_ui_sys::MONITOR_DEFAULTTOPRIMARY
                ) as usize,
                engine_ui_sys::PRIMARY_HMONITOR
            );

            assert_eq!(
                f_map_vk(0x41, 0 /* MAPVK_VK_TO_VSC */, ptr::null_mut()),
                0x1E
            );
            assert_eq!(
                f_msg_wait(0, ptr::null(), 0, 0xFF, 0),
                0x0102 /* WAIT_TIMEOUT */
            );
            assert_eq!(f_msg_wait(0, ptr::null(), 0, 0, 0x80), WAIT_FAILED);

            let hm = f_sys_menu(hwnd, 0);
            assert!(!hm.is_null());
            assert_eq!(f_sys_menu(hwnd, 0), hm);
            assert!(f_sys_menu(hwnd, 1).is_null());

            assert_eq!(f_imm_assoc(hwnd, 0x3333usize as *mut c_void, 0x0010), 1);
            assert_eq!(st.imm_context_for(0x0044_0001), Some(0x3333));

            assert!((f_hypotf(3.0, 4.0) - 5.0).abs() < 1e-6);
        }
        st.reset();
    }
}
