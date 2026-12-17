//! Sandboxed pure-Rust Win64 HLE extensions (Batch 5) closing the remaining
//! `dwmapi`, `shell32`, `shlwapi`, and `oleaut32` imports for `Godot 4.8`
//! (`DwmEnableBlurBehindWindow`, 8 `shell32` APIs, 4 `shlwapi` APIs, and 3
//! `oleaut32` `SafeArray*`/`SysAllocStringLen` APIs, excluding `GetErrorInfo` /
//! `SetErrorInfo`), built from public Windows SDK specifications with zero
//! external crates and zero host registry, process, or filesystem escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dwmapi/nf-dwmapi-dwmenableblurbehindwindow
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shellapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shobjidl_core/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/

use super::ole32::ComRuntimeState;
use super::{
    default_os_ext, read_cstr_bounded, read_guid_unaligned, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_FAIL, E_INVALIDARG,
    E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, HRESULT_FILE_NOT_FOUND, S_FALSE, S_OK,
};
use crate::d3d12_com::{Guid, IID_IUNKNOWN};
use crate::vfs::VfsRouter;
use crate::window::WindowRuntime;
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

macro_rules! batch5_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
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

const DWMAPI_DLL: &str = "dwmapi.dll";
const SHELL32_DLL: &str = "shell32.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";

const E_HANDLE: i32 = 0x8007_0006u32 as i32;
const STRSAFE_E_INSUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;
const HRESULT_NO_ASSOCIATION: i32 = 0x8007_0483u32 as i32;
const DISP_E_BADINDEX: i32 = 0x8002_000Bu32 as i32;

const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_ALREADY_EXISTS: u32 = 183;

// ---- dwmapi constants ----

pub const DWM_BB_ENABLE: u32 = 0x0000_0001;
pub const DWM_BB_BLURREGION: u32 = 0x0000_0002;
pub const DWM_BB_TRANSITIONONMAXIMIZED: u32 = 0x0000_0004;
const DWM_BB_VALID_MASK: u32 = DWM_BB_ENABLE | DWM_BB_BLURREGION | DWM_BB_TRANSITIONONMAXIMIZED;

// ---- shell32 constants ----

const MAX_APP_USER_MODEL_ID_CHARS: usize = 128;
const MAX_CHANGE_HISTORY: usize = 256;

const SHCNF_TYPE_MASK: u32 = 0x00FF;
const SHCNF_PATHA: u32 = 0x0001;
const SHCNF_PRINTERA: u32 = 0x0002;
const SHCNF_PATHW: u32 = 0x0005;
const SHCNF_PRINTERW: u32 = 0x0006;

pub const FO_MOVE: u32 = 1;
pub const FO_COPY: u32 = 2;
pub const FO_DELETE: u32 = 3;
pub const FO_RENAME: u32 = 4;

pub const FOF_MULTIDESTFILES: u16 = 0x0001;
pub const FOF_ALLOWUNDO: u16 = 0x0040;

pub const NIM_ADD: u32 = 0x0000_0000;
pub const NIM_MODIFY: u32 = 0x0000_0001;
pub const NIM_DELETE: u32 = 0x0000_0002;
pub const NIM_SETFOCUS: u32 = 0x0000_0003;
pub const NIM_SETVERSION: u32 = 0x0000_0004;

const NIF_MESSAGE: u32 = 0x0000_0001;
const NIF_ICON: u32 = 0x0000_0002;
const NIF_TIP: u32 = 0x0000_0004;
const NIF_STATE: u32 = 0x0000_0008;
const NIF_GUID: u32 = 0x0000_0020;

const NOTIFYICONDATAW_V1_SIZE: u32 = 168;
const NOTIFYICONDATAW_V2_SIZE: u32 = 952;
const NOTIFYICONDATAW_V3_SIZE: u32 = 968;

const SFGAO_FOLDER: u32 = 0x2000_0000;
const SFGAO_FILESYSTEM: u32 = 0x4000_0000;
const SIGDN_NORMALDISPLAY: u32 = 0x0000_0000;
const SIGDN_PARENTRELATIVEPARSING: u32 = 0x8001_8001;
const SIGDN_PARENTRELATIVEFORADDRESSBAR: u32 = 0x8007_C001;
const SIGDN_PARENTRELATIVE: u32 = 0x8008_0001;
const SIGDN_PARENTRELATIVEEDITING: u32 = 0x8003_1001;

/// `IID_IShellItem` (`{43826D1E-E718-42EE-BC55-A1E261C37BFE}`).
pub const IID_ISHELL_ITEM: Guid = Guid::new(
    0x4382_6D1E,
    0xE718,
    0x42EE,
    [0xBC, 0x55, 0xA1, 0xE2, 0x61, 0xC3, 0x7B, 0xFE],
);

/// `IID_IShellItem2` (`{7E9FB0D3-919F-4307-AB2E-9B1860310C93}`).
pub const IID_ISHELL_ITEM2: Guid = Guid::new(
    0x7E9F_B0D3,
    0x919F,
    0x4307,
    [0xAB, 0x2E, 0x9B, 0x18, 0x60, 0x31, 0x0C, 0x93],
);

/// `IID_IPropertyStore` (`{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}`).
pub const IID_IPROPERTY_STORE: Guid = Guid::new(
    0x886D_8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);

const BATCH5_COM_MAGIC: u64 = 0x414C_4235_434F_4D31;

// ---- shlwapi constants ----

pub const ASSOCSTR_COMMAND: i32 = 1;
pub const ASSOCSTR_EXECUTABLE: i32 = 2;
pub const ASSOCSTR_FRIENDLYDOCNAME: i32 = 3;
pub const ASSOCSTR_FRIENDLYAPPNAME: i32 = 4;
pub const ASSOCSTR_CONTENTTYPE: i32 = 15;
pub const ASSOCSTR_DEFAULTICON: i32 = 16;
pub const ASSOCSTR_APPID: i32 = 20;

// ---- oleaut32 constants ----

const VT_EMPTY: u16 = 0;
const VT_NULL: u16 = 1;
const VT_I2: u16 = 2;
const VT_I4: u16 = 3;
const VT_R4: u16 = 4;
const VT_R8: u16 = 5;
const VT_CY: u16 = 6;
const VT_DATE: u16 = 7;
const VT_BSTR: u16 = 8;
const VT_DISPATCH: u16 = 9;
const VT_ERROR: u16 = 10;
const VT_BOOL: u16 = 11;
const VT_VARIANT: u16 = 12;
const VT_UNKNOWN: u16 = 13;
const VT_DECIMAL: u16 = 14;
const VT_I1: u16 = 16;
const VT_UI1: u16 = 17;
const VT_UI2: u16 = 18;
const VT_UI4: u16 = 19;
const VT_I8: u16 = 20;
const VT_UI8: u16 = 21;
const VT_INT: u16 = 22;
const VT_UINT: u16 = 23;
const VT_LPWSTR: u16 = 31;

const FADF_HAVEVARTYPE: u16 = 0x0080;
const FADF_BSTR: u16 = 0x0100;
const FADF_UNKNOWN: u16 = 0x0200;
const FADF_DISPATCH: u16 = 0x0400;
const FADF_VARIANT: u16 = 0x0800;

const MAX_SAFE_ARRAY_BYTES: usize = 64 * 1024 * 1024;
const MAX_BSTR_LEN: usize = 1_048_576;

// ---- Win64 ABI C-Compatible Structs ----

/// Win64 `DWM_BLURBEHIND` layout (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwmBlurBehind {
    pub dw_flags: u32,
    pub f_enable: i32,
    pub h_rgn_blur: *mut c_void,
    pub f_transition_on_maximized: i32,
}

const _: () = assert!(std::mem::size_of::<DwmBlurBehind>() == 24);

/// Win64 `SHFILEOPSTRUCTW` layout (56 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ShFileOpStructW {
    pub hwnd: *mut c_void,
    pub w_func: u32,
    pub p_from: *const u16,
    pub p_to: *const u16,
    pub f_flags: u16,
    pub f_any_operations_aborted: i32,
    pub h_name_mappings: *mut c_void,
    pub lpsz_progress_title: *const u16,
}

const _: () = assert!(std::mem::size_of::<ShFileOpStructW>() == 56);

/// Win64 `NOTIFYICONIDENTIFIER` layout (40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NotifyIconIdentifier {
    pub cb_size: u32,
    pub hwnd: *mut c_void,
    pub u_id: u32,
    pub guid_item: Guid,
}

const _: () = assert!(std::mem::size_of::<NotifyIconIdentifier>() == 40);

/// Win64 `QITAB` entry layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QiTab {
    pub piid: *const Guid,
    pub dw_offset: u32,
}

const _: () = assert!(std::mem::size_of::<QiTab>() == 16);

/// Win64 `PROPERTYKEY` layout (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropertyKey {
    pub fmtid: Guid,
    pub pid: u32,
}

const _: () = assert!(std::mem::size_of::<PropertyKey>() == 20);

/// Win64 `SAFEARRAYBOUND` layout (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SafeArrayBound {
    pub c_elements: u32,
    pub l_lbound: i32,
}

const _: () = assert!(std::mem::size_of::<SafeArrayBound>() == 8);

/// Win64 `SAFEARRAY` layout (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SafeArray {
    pub c_dims: u16,
    pub f_features: u16,
    pub cb_elements: u32,
    pub c_locks: u32,
    pub pv_data: *mut c_void,
    pub rgsabound: [SafeArrayBound; 1],
}

const _: () = assert!(std::mem::size_of::<SafeArray>() == 32);

// ---- Internal State & Tracked Allocations ----

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DwmBlurBehindRecord {
    pub enabled: bool,
    pub h_rgn_blur: usize,
    pub transition_on_maximized: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellChangeItem {
    None,
    Path(String),
    Raw(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellChangeRecord {
    pub event_id: i32,
    pub flags: u32,
    pub item1: ShellChangeItem,
    pub item2: ShellChangeItem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NotifyIconKey {
    HwndId(u64, u32),
    Guid([u8; 16]),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotifyIconRecord {
    pub hwnd: u64,
    pub u_id: u32,
    pub callback_message: u32,
    pub h_icon: usize,
    pub tip: String,
    pub state: u32,
    pub version: u32,
    pub guid: Option<Guid>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PropKeyOrder {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
    pid: u32,
}

impl From<PropertyKey> for PropKeyOrder {
    fn from(k: PropertyKey) -> Self {
        Self {
            data1: k.fmtid.data1,
            data2: k.fmtid.data2,
            data3: k.fmtid.data3,
            data4: k.fmtid.data4,
            pid: k.pid,
        }
    }
}

impl From<PropKeyOrder> for PropertyKey {
    fn from(k: PropKeyOrder) -> Self {
        Self {
            fmtid: Guid::new(k.data1, k.data2, k.data3, k.data4),
            pid: k.pid,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StoredPropValue {
    Empty,
    WideStr { vt: u16, text: String },
    Scalar { vt: u16, payload: [u8; 16] },
}

#[derive(Debug, Clone)]
struct SafeArrayAlloc {
    header_base: NonNull<u8>,
    header_layout: Layout,
    data_ptr: Option<(NonNull<u8>, Layout)>,
    vt: u16,
    c_elements: u32,
}

// SAFETY: Managed strictly behind `Mutex` and deallocated on `safe_array_destroy` or `Drop`.
unsafe impl Send for SafeArrayAlloc {}

type PropertyMap = Arc<Mutex<BTreeMap<PropKeyOrder, StoredPropValue>>>;

/// Thread-safe state for Batch 5 `dwmapi`, `shell32`, `shlwapi`, and `oleaut32` handlers.
#[derive(Debug)]
pub struct GodotBatch5State {
    blur_behind: Mutex<BTreeMap<u64, DwmBlurBehindRecord>>,
    drag_accept_windows: Mutex<BTreeMap<u64, bool>>,
    change_notifications: Mutex<VecDeque<ShellChangeRecord>>,
    app_user_model_id: Mutex<Option<String>>,
    notify_icons: Mutex<BTreeMap<NotifyIconKey, NotifyIconRecord>>,
    window_prop_stores: Mutex<BTreeMap<u64, PropertyMap>>,
    assoc_entries: RwLock<BTreeMap<(String, i32), String>>,
    indirect_strings: RwLock<BTreeMap<String, String>>,
    safe_arrays: Mutex<BTreeMap<usize, SafeArrayAlloc>>,
    live_com_objects: Arc<AtomicUsize>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_windows: RwLock<Option<Arc<WindowRuntime>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    fallback_recorder: FlightRecorder,
}

impl Default for GodotBatch5State {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for GodotBatch5State {
    fn drop(&mut self) {
        let arrays = std::mem::take(
            &mut *self
                .safe_arrays
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, entry) in arrays {
            // SAFETY: Both `data_ptr` and `header_base` were allocated via `alloc_zeroed`
            // with their stored layouts and are owned exclusively by `safe_arrays`.
            unsafe {
                if let Some((dp, dl)) = entry.data_ptr {
                    dealloc(dp.as_ptr(), dl);
                }
                dealloc(entry.header_base.as_ptr(), entry.header_layout);
            }
        }
    }
}

impl GodotBatch5State {
    /// Creates an isolated, sandboxed state container for Batch 5 handlers.
    #[must_use]
    pub fn new() -> Self {
        let mut assocs = BTreeMap::new();
        for (ext, str_kind, value) in [
            (
                ".txt",
                ASSOCSTR_COMMAND,
                "\"C:\\Windows\\System32\\notepad.exe\" \"%1\"",
            ),
            (
                ".txt",
                ASSOCSTR_EXECUTABLE,
                "C:\\Windows\\System32\\notepad.exe",
            ),
            (".txt", ASSOCSTR_FRIENDLYDOCNAME, "Text Document"),
            (".txt", ASSOCSTR_FRIENDLYAPPNAME, "Notepad"),
            (".txt", ASSOCSTR_CONTENTTYPE, "text/plain"),
            (
                ".html",
                ASSOCSTR_COMMAND,
                "\"C:\\Program Files\\AnotherLayer\\browser.exe\" \"%1\"",
            ),
            (
                ".html",
                ASSOCSTR_EXECUTABLE,
                "C:\\Program Files\\AnotherLayer\\browser.exe",
            ),
            (".html", ASSOCSTR_FRIENDLYDOCNAME, "HTML Document"),
            (".html", ASSOCSTR_FRIENDLYAPPNAME, "AnotherLayer Web Viewer"),
            (".html", ASSOCSTR_CONTENTTYPE, "text/html"),
            (
                ".htm",
                ASSOCSTR_COMMAND,
                "\"C:\\Program Files\\AnotherLayer\\browser.exe\" \"%1\"",
            ),
            (
                ".htm",
                ASSOCSTR_EXECUTABLE,
                "C:\\Program Files\\AnotherLayer\\browser.exe",
            ),
            (".htm", ASSOCSTR_FRIENDLYDOCNAME, "HTML Document"),
            (".htm", ASSOCSTR_CONTENTTYPE, "text/html"),
            (
                "http",
                ASSOCSTR_COMMAND,
                "\"C:\\Program Files\\AnotherLayer\\browser.exe\" \"%1\"",
            ),
            (
                "http",
                ASSOCSTR_EXECUTABLE,
                "C:\\Program Files\\AnotherLayer\\browser.exe",
            ),
            (
                "http",
                ASSOCSTR_FRIENDLYDOCNAME,
                "URL:HyperText Transfer Protocol",
            ),
            ("http", ASSOCSTR_FRIENDLYAPPNAME, "AnotherLayer Web Viewer"),
            (
                "https",
                ASSOCSTR_COMMAND,
                "\"C:\\Program Files\\AnotherLayer\\browser.exe\" \"%1\"",
            ),
            (
                "https",
                ASSOCSTR_EXECUTABLE,
                "C:\\Program Files\\AnotherLayer\\browser.exe",
            ),
            (
                "https",
                ASSOCSTR_FRIENDLYDOCNAME,
                "URL:HyperText Transfer Protocol with Privacy",
            ),
            ("https", ASSOCSTR_FRIENDLYAPPNAME, "AnotherLayer Web Viewer"),
            (".json", ASSOCSTR_FRIENDLYDOCNAME, "JSON File"),
            (".json", ASSOCSTR_CONTENTTYPE, "application/json"),
            (".png", ASSOCSTR_FRIENDLYDOCNAME, "PNG Image"),
            (".png", ASSOCSTR_CONTENTTYPE, "image/png"),
            (".exe", ASSOCSTR_FRIENDLYDOCNAME, "Application"),
            (".exe", ASSOCSTR_COMMAND, "\"%1\" %*"),
        ] {
            assocs.insert((ext.to_owned(), str_kind), value.to_owned());
        }

        let mut indirect = BTreeMap::new();
        for (key, value) in [
            ("@%systemroot%\\system32\\input.dll,-5000", "US"),
            ("@c:\\windows\\system32\\input.dll,-5000", "US"),
            ("@input.dll,-5000", "US"),
            ("@%systemroot%\\system32\\shell32.dll,-21769", "Desktop"),
            ("@shell32.dll,-21769", "Desktop"),
            ("@%systemroot%\\system32\\shell32.dll,-21770", "Documents"),
            ("@shell32.dll,-21770", "Documents"),
            ("@%systemroot%\\system32\\shell32.dll,-21790", "AppData"),
            ("@shell32.dll,-21790", "AppData"),
        ] {
            indirect.insert(key.to_owned(), value.to_owned());
        }

        Self {
            blur_behind: Mutex::new(BTreeMap::new()),
            drag_accept_windows: Mutex::new(BTreeMap::new()),
            change_notifications: Mutex::new(VecDeque::new()),
            app_user_model_id: Mutex::new(None),
            notify_icons: Mutex::new(BTreeMap::new()),
            window_prop_stores: Mutex::new(BTreeMap::new()),
            assoc_entries: RwLock::new(assocs),
            indirect_strings: RwLock::new(indirect),
            safe_arrays: Mutex::new(BTreeMap::new()),
            live_com_objects: Arc::new(AtomicUsize::new(0)),
            attached_vfs: RwLock::new(None),
            attached_windows: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            fallback_recorder: FlightRecorder::new(ProvenanceMetadata::new(
                "win64-os-ext-godot-batch5",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        }
    }

    /// Attaches a sandboxed [`VfsRouter`] for `SHCreateItemFromParsingName` and `SHFileOperationW`.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an external [`WindowRuntime`].
    pub fn attach_windows(&self, windows: Arc<WindowRuntime>) {
        *self
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(windows);
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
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

    /// Detaches runtime-scoped hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_windows
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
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

    /// Returns the most recent Win32 error recorded on this state container.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        let guard = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rec = guard.as_deref().unwrap_or(&self.fallback_recorder);
        rec.record_hle_call(dll, sym, disp);
    }

    /// Returns stored `DwmEnableBlurBehindWindow` state for `hwnd`.
    #[must_use]
    pub fn blur_behind_state(&self, hwnd: u64) -> Option<DwmBlurBehindRecord> {
        self.blur_behind
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    /// Returns whether `DragAcceptFiles` enabled file drop for `hwnd`.
    #[must_use]
    pub fn is_drag_accepted(&self, hwnd: u64) -> bool {
        self.drag_accept_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
            .unwrap_or(false)
    }

    /// Returns recorded `SHChangeNotify` events in order.
    #[must_use]
    pub fn change_notifications(&self) -> Vec<ShellChangeRecord> {
        self.change_notifications
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Returns the process explicit AppUserModelID set via `SetCurrentProcessExplicitAppUserModelID`.
    #[must_use]
    pub fn app_user_model_id(&self) -> Option<String> {
        self.app_user_model_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns count of currently registered tray icons (`Shell_NotifyIconW`).
    #[must_use]
    pub fn notify_icon_count(&self) -> usize {
        self.notify_icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns count of active COM objects created by `SHCreateItemFromParsingName` / `SHGetPropertyStoreForWindow`.
    #[must_use]
    pub fn live_com_object_count(&self) -> usize {
        self.live_com_objects.load(Ordering::Acquire)
    }

    /// Returns count of currently tracked `SafeArray` allocations.
    #[must_use]
    pub fn safe_array_count(&self) -> usize {
        self.safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns whether `psa` is currently tracked as a live `SafeArray`.
    #[must_use]
    pub fn is_tracked_safe_array(&self, psa: *const SafeArray) -> bool {
        if psa.is_null() {
            return false;
        }
        self.safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(psa as usize))
    }

    /// Registers a sandboxed file association entry for `AssocQueryStringA`.
    pub fn register_assoc_entry(&self, assoc: &str, str_kind: i32, value: &str) {
        self.assoc_entries
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                (assoc.trim().to_ascii_lowercase(), str_kind),
                value.to_owned(),
            );
    }

    /// Registers a sandboxed indirect resource string for `SHLoadIndirectString`.
    pub fn register_indirect_string(&self, key: &str, value: &str) {
        self.indirect_strings
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.trim().to_ascii_lowercase(), value.to_owned());
    }

    // ---- 1. dwmapi.dll ----

    /// `dwmapi.dll!DwmEnableBlurBehindWindow`.
    ///
    /// # Safety
    /// `p_blur_behind` must point to a readable 24-byte `DWM_BLURBEHIND` struct.
    pub unsafe fn dwm_enable_blur_behind_window(
        &self,
        hwnd: *mut c_void,
        p_blur_behind: *const DwmBlurBehind,
    ) -> i32 {
        self.record_call(
            DWMAPI_DLL,
            "DwmEnableBlurBehindWindow",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() {
            return E_HANDLE;
        }
        if !is_valid_guest_ptr(p_blur_behind) {
            return E_INVALIDARG;
        }
        // SAFETY: Caller provides a valid readable 24-byte `DwmBlurBehind`.
        let bb = unsafe { ptr::read_unaligned(p_blur_behind) };
        if (bb.dw_flags & !DWM_BB_VALID_MASK) != 0 {
            return E_INVALIDARG;
        }
        let mut map = self
            .blur_behind
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map.entry(hwnd as usize as u64).or_default();
        if (bb.dw_flags & DWM_BB_ENABLE) != 0 {
            entry.enabled = bb.f_enable != 0;
        }
        if (bb.dw_flags & DWM_BB_BLURREGION) != 0 {
            entry.h_rgn_blur = bb.h_rgn_blur as usize;
        }
        if (bb.dw_flags & DWM_BB_TRANSITIONONMAXIMIZED) != 0 {
            entry.transition_on_maximized = bb.f_transition_on_maximized != 0;
        }
        let _ = &self.attached_windows;
        S_OK
    }

    // ---- 2. shell32.dll ----

    /// `shell32.dll!DragAcceptFiles`.
    pub fn drag_accept_files(&self, hwnd: *mut c_void, f_accept: i32) {
        self.record_call(SHELL32_DLL, "DragAcceptFiles", HleCallDisposition::Handled);
        if hwnd.is_null() {
            self.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return;
        }
        self.drag_accept_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd as usize as u64, f_accept != 0);
        self.set_last_error(ERROR_SUCCESS);
    }

    /// `shell32.dll!SHChangeNotify`.
    ///
    /// # Safety
    /// If `u_flags` specifies path pointers (`SHCNF_PATHA`/`SHCNF_PATHW`), `dw_item1`/`dw_item2`
    /// must be valid NUL-terminated guest strings when non-null.
    pub unsafe fn sh_change_notify(
        &self,
        w_event_id: i32,
        u_flags: u32,
        dw_item1: *const c_void,
        dw_item2: *const c_void,
    ) {
        self.record_call(SHELL32_DLL, "SHChangeNotify", HleCallDisposition::Handled);
        let item_type = u_flags & SHCNF_TYPE_MASK;
        let parse_item = |ptr: *const c_void| -> ShellChangeItem {
            if ptr.is_null() {
                return ShellChangeItem::None;
            }
            match item_type {
                SHCNF_PATHA | SHCNF_PRINTERA => {
                    if let Some(s) = unsafe { read_cstr_bounded(ptr.cast::<u8>(), 4096) } {
                        ShellChangeItem::Path(s)
                    } else {
                        ShellChangeItem::Raw(ptr as usize)
                    }
                }
                SHCNF_PATHW | SHCNF_PRINTERW => {
                    if let Some(s) = unsafe { read_wstr_bounded(ptr.cast::<u16>(), 4096) } {
                        ShellChangeItem::Path(s)
                    } else {
                        ShellChangeItem::Raw(ptr as usize)
                    }
                }
                _ => ShellChangeItem::Raw(ptr as usize),
            }
        };
        let record = ShellChangeRecord {
            event_id: w_event_id,
            flags: u_flags,
            item1: parse_item(dw_item1),
            item2: parse_item(dw_item2),
        };
        let mut queue = self
            .change_notifications
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if queue.len() >= MAX_CHANGE_HISTORY {
            queue.pop_front();
        }
        queue.push_back(record);
    }

    /// `shell32.dll!SetCurrentProcessExplicitAppUserModelID`.
    ///
    /// # Safety
    /// If non-null, `app_id` must point to a valid NUL-terminated UTF-16LE string.
    pub unsafe fn set_current_process_explicit_app_user_model_id(&self, app_id: *const u16) -> i32 {
        self.record_call(
            SHELL32_DLL,
            "SetCurrentProcessExplicitAppUserModelID",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(app_id) {
            return E_INVALIDARG;
        }
        let Some(units) = (unsafe { read_wunits_bounded(app_id, MAX_APP_USER_MODEL_ID_CHARS + 2) })
        else {
            return E_INVALIDARG;
        };
        if units.is_empty() || units.len() > MAX_APP_USER_MODEL_ID_CHARS {
            return E_INVALIDARG;
        }
        let id = String::from_utf16_lossy(&units);
        *self
            .app_user_model_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(id);
        S_OK
    }

    /// `shell32.dll!SHCreateItemFromParsingName`.
    ///
    /// # Safety
    /// `psz_path`, `riid`, and `ppv` must satisfy Win64 ABI pointer contracts.
    pub unsafe fn sh_create_item_from_parsing_name(
        &self,
        psz_path: *const u16,
        _pbc: *mut c_void,
        riid: *const Guid,
        ppv: *mut *mut c_void,
        shell: &super::shell32::ShellSandboxState,
    ) -> i32 {
        self.record_call(
            SHELL32_DLL,
            "SHCreateItemFromParsingName",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_mut_ptr(ppv) {
            return E_POINTER;
        }
        // SAFETY: `ppv` is a valid writable guest pointer.
        unsafe { *ppv = ptr::null_mut() };
        let Some(raw_path) = (unsafe { read_wstr_bounded(psz_path, 4096) }) else {
            return E_INVALIDARG;
        };
        let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
            return E_INVALIDARG;
        };
        let Some(sanitized) = sanitize_dos_device_prefix(&raw_path) else {
            return HRESULT_FILE_NOT_FOUND;
        };
        if sanitized.trim().is_empty() {
            return E_INVALIDARG;
        }

        let mut found_is_dir = None;
        if let Some(vfs) = self.vfs() {
            if let Ok((_, host_path)) = vfs.resolve_guest_path(sanitized) {
                if host_path.exists() {
                    found_is_dir = Some(host_path.is_dir());
                }
            }
        }
        if found_is_dir.is_none() && shell.path_file_exists(sanitized, None) {
            let last_seg = sanitized.rsplit(['\\', '/']).next().unwrap_or(sanitized);
            found_is_dir = Some(!last_seg.contains('.'));
        }
        let Some(is_dir) = found_is_dir else {
            return HRESULT_FILE_NOT_FOUND;
        };

        if iid != IID_IUNKNOWN && iid != IID_ISHELL_ITEM && iid != IID_ISHELL_ITEM2 {
            return E_NOINTERFACE;
        }

        let obj = alloc_shell_item(
            sanitized.to_owned(),
            is_dir,
            Arc::clone(&self.live_com_objects),
        );
        // SAFETY: `ppv` is writable.
        unsafe { *ppv = obj.cast::<c_void>() };
        S_OK
    }

    /// `shell32.dll!SHFileOperationW`.
    ///
    /// # Safety
    /// `lp_file_op` must point to a readable/writable 56-byte `SHFILEOPSTRUCTW`.
    pub unsafe fn sh_file_operation_w(&self, lp_file_op: *mut ShFileOpStructW) -> i32 {
        self.record_call(SHELL32_DLL, "SHFileOperationW", HleCallDisposition::Handled);
        if !is_valid_guest_mut_ptr(lp_file_op) {
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: Caller provides a valid 56-byte `ShFileOpStructW`.
        let mut op = unsafe { ptr::read_unaligned(lp_file_op) };
        op.f_any_operations_aborted = 0;
        // SAFETY: `lp_file_op` is writable.
        unsafe { ptr::write_unaligned(lp_file_op, op) };

        let Some(from_paths) = (unsafe { read_double_nul_wstrs(op.p_from, 65536) }) else {
            return ERROR_INVALID_PARAMETER as i32;
        };
        if from_paths.is_empty() {
            return ERROR_INVALID_PARAMETER as i32;
        }

        let Some(vfs) = self.vfs() else {
            return ERROR_ACCESS_DENIED as i32;
        };

        match op.w_func {
            FO_DELETE => {
                for raw_src in &from_paths {
                    let Some(clean_src) = sanitize_dos_device_prefix(raw_src) else {
                        return ERROR_ACCESS_DENIED as i32;
                    };
                    if clean_src.contains('*') || clean_src.contains('?') {
                        return ERROR_INVALID_PARAMETER as i32;
                    }
                    let Ok((_, src_host)) = vfs.resolve_guest_path(clean_src) else {
                        return ERROR_ACCESS_DENIED as i32;
                    };
                    let Ok(meta) = fs::symlink_metadata(&src_host) else {
                        return ERROR_FILE_NOT_FOUND as i32;
                    };
                    let res = if meta.file_type().is_symlink() || meta.is_file() {
                        fs::remove_file(&src_host)
                    } else if meta.is_dir() {
                        remove_dir_sandboxed(&src_host)
                    } else {
                        fs::remove_file(&src_host)
                    };
                    if res.is_err() {
                        return ERROR_ACCESS_DENIED as i32;
                    }
                }
                ERROR_SUCCESS as i32
            }
            FO_MOVE | FO_COPY | FO_RENAME => {
                let Some(to_paths) = (unsafe { read_double_nul_wstrs(op.p_to, 65536) }) else {
                    return ERROR_INVALID_PARAMETER as i32;
                };
                if to_paths.is_empty() {
                    return ERROR_INVALID_PARAMETER as i32;
                }
                if op.w_func == FO_RENAME && (from_paths.len() != 1 || to_paths.len() != 1) {
                    return ERROR_INVALID_PARAMETER as i32;
                }
                let multi_dest = (op.f_flags & FOF_MULTIDESTFILES) != 0 && to_paths.len() > 1;
                if multi_dest && to_paths.len() != from_paths.len() {
                    return ERROR_INVALID_PARAMETER as i32;
                }

                for (idx, raw_src) in from_paths.iter().enumerate() {
                    let Some(clean_src) = sanitize_dos_device_prefix(raw_src) else {
                        return ERROR_ACCESS_DENIED as i32;
                    };
                    let raw_dst = if multi_dest {
                        &to_paths[idx]
                    } else {
                        &to_paths[0]
                    };
                    let Some(clean_dst) = sanitize_dos_device_prefix(raw_dst) else {
                        return ERROR_ACCESS_DENIED as i32;
                    };
                    if clean_src.contains('*')
                        || clean_src.contains('?')
                        || clean_dst.contains('*')
                        || clean_dst.contains('?')
                    {
                        return ERROR_INVALID_PARAMETER as i32;
                    }
                    let Ok((_, src_host)) = vfs.resolve_guest_path(clean_src) else {
                        return ERROR_ACCESS_DENIED as i32;
                    };
                    let Ok((_, mut dst_host)) = vfs.resolve_guest_path(clean_dst) else {
                        return ERROR_ACCESS_DENIED as i32;
                    };
                    let Ok(src_meta) = fs::symlink_metadata(&src_host) else {
                        return ERROR_FILE_NOT_FOUND as i32;
                    };
                    if src_meta.file_type().is_symlink() {
                        return ERROR_ACCESS_DENIED as i32;
                    }
                    if dst_host.is_dir() && (from_paths.len() > 1 || op.w_func != FO_RENAME) {
                        let Some(name) = src_host.file_name() else {
                            return ERROR_INVALID_PARAMETER as i32;
                        };
                        dst_host = dst_host.join(name);
                    }
                    if op.w_func == FO_RENAME && dst_host.exists() {
                        return ERROR_ALREADY_EXISTS as i32;
                    }
                    let res = match op.w_func {
                        FO_MOVE | FO_RENAME => move_sandboxed(&src_host, &dst_host),
                        FO_COPY => copy_sandboxed(&src_host, &dst_host),
                        _ => Ok(()),
                    };
                    if let Err(code) = res {
                        return code as i32;
                    }
                }
                ERROR_SUCCESS as i32
            }
            _ => ERROR_INVALID_PARAMETER as i32,
        }
    }

    /// `shell32.dll!SHGetPropertyStoreForWindow`.
    ///
    /// # Safety
    /// `riid` and `ppv` must satisfy Win64 ABI pointer contracts.
    pub unsafe fn sh_get_property_store_for_window(
        &self,
        hwnd: *mut c_void,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> i32 {
        self.record_call(
            SHELL32_DLL,
            "SHGetPropertyStoreForWindow",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_mut_ptr(ppv) {
            return E_POINTER;
        }
        // SAFETY: `ppv` is writable.
        unsafe { *ppv = ptr::null_mut() };
        if hwnd.is_null() {
            return E_INVALIDARG;
        }
        let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
            return E_INVALIDARG;
        };
        if iid != IID_IUNKNOWN && iid != IID_IPROPERTY_STORE {
            return E_NOINTERFACE;
        }
        let store = self
            .window_prop_stores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(hwnd as usize as u64)
            .or_insert_with(|| Arc::new(Mutex::new(BTreeMap::new())))
            .clone();
        let obj = alloc_property_store(store, Arc::clone(&self.live_com_objects));
        // SAFETY: `ppv` is writable.
        unsafe { *ppv = obj.cast::<c_void>() };
        S_OK
    }

    /// `shell32.dll!Shell_NotifyIconW`.
    ///
    /// # Safety
    /// `lp_data` must point to a readable `NOTIFYICONDATAW` whose `cbSize >= 168`.
    pub unsafe fn shell_notify_icon_w(&self, dw_message: u32, lp_data: *const c_void) -> i32 {
        self.record_call(
            SHELL32_DLL,
            "Shell_NotifyIconW",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(lp_data) {
            return 0;
        }
        let base = lp_data.cast::<u8>();
        // SAFETY: `lp_data` is a valid guest pointer to `NOTIFYICONDATAW`.
        let cb_size = unsafe { ptr::read_unaligned(base.cast::<u32>()) };
        if cb_size < NOTIFYICONDATAW_V1_SIZE {
            return 0;
        }
        // SAFETY: `cb_size >= 168` covers `hWnd` (8), `uID` (16), `uFlags` (20), `uCallbackMessage` (24), `hIcon` (32), `szTip` (40..).
        let hwnd = unsafe { ptr::read_unaligned(base.add(8).cast::<usize>()) } as u64;
        let u_id = unsafe { ptr::read_unaligned(base.add(16).cast::<u32>()) };
        let u_flags = unsafe { ptr::read_unaligned(base.add(20).cast::<u32>()) };
        let u_callback = unsafe { ptr::read_unaligned(base.add(24).cast::<u32>()) };
        let h_icon = unsafe { ptr::read_unaligned(base.add(32).cast::<usize>()) };

        let guid_opt = if (u_flags & NIF_GUID) != 0 && cb_size >= NOTIFYICONDATAW_V3_SIZE {
            // SAFETY: `cb_size >= 968` covers `guidItem` at offset 952..968.
            unsafe { read_guid_unaligned(base.add(952).cast::<Guid>()) }
        } else {
            None
        };
        if hwnd == 0 && guid_opt.is_none() {
            return 0;
        }
        let key = if let Some(g) = guid_opt {
            NotifyIconKey::Guid(guid_to_bytes(&g))
        } else {
            NotifyIconKey::HwndId(hwnd, u_id)
        };

        let tip_cap = if cb_size >= NOTIFYICONDATAW_V2_SIZE {
            128
        } else {
            64
        };
        let tip = if (u_flags & NIF_TIP) != 0 {
            unsafe { read_wstr_bounded(base.add(40).cast::<u16>(), tip_cap) }.unwrap_or_default()
        } else {
            String::new()
        };
        let dw_state = if (u_flags & NIF_STATE) != 0 && cb_size >= 304 {
            // SAFETY: `cb_size >= 304` covers `dwState` (296) and `dwStateMask` (300).
            let state = unsafe { ptr::read_unaligned(base.add(296).cast::<u32>()) };
            let mask = unsafe { ptr::read_unaligned(base.add(300).cast::<u32>()) };
            Some((state, mask))
        } else {
            None
        };
        let u_version = if cb_size >= 820 {
            // SAFETY: `cb_size >= 820` covers `uVersion` at offset 816.
            unsafe { ptr::read_unaligned(base.add(816).cast::<u32>()) }
        } else {
            0
        };

        let mut icons = self
            .notify_icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        match dw_message {
            NIM_ADD => {
                if icons.contains_key(&key) {
                    return 0;
                }
                let initial_state = dw_state.map_or(0, |(s, m)| s & m);
                icons.insert(
                    key,
                    NotifyIconRecord {
                        hwnd,
                        u_id,
                        callback_message: if (u_flags & NIF_MESSAGE) != 0 {
                            u_callback
                        } else {
                            0
                        },
                        h_icon: if (u_flags & NIF_ICON) != 0 { h_icon } else { 0 },
                        tip,
                        state: initial_state,
                        version: 0,
                        guid: guid_opt,
                    },
                );
                1
            }
            NIM_MODIFY => {
                let Some(entry) = icons.get_mut(&key) else {
                    return 0;
                };
                if (u_flags & NIF_MESSAGE) != 0 {
                    entry.callback_message = u_callback;
                }
                if (u_flags & NIF_ICON) != 0 {
                    entry.h_icon = h_icon;
                }
                if (u_flags & NIF_TIP) != 0 {
                    entry.tip = tip;
                }
                if let Some((s, m)) = dw_state {
                    entry.state = (entry.state & !m) | (s & m);
                }
                1
            }
            NIM_DELETE => i32::from(icons.remove(&key).is_some()),
            NIM_SETFOCUS => i32::from(icons.contains_key(&key)),
            NIM_SETVERSION => {
                let Some(entry) = icons.get_mut(&key) else {
                    return 0;
                };
                entry.version = u_version;
                1
            }
            _ => 0,
        }
    }

    /// `shell32.dll!Shell_NotifyIconGetRect`.
    ///
    /// # Safety
    /// `identifier` and `icon_location` must satisfy Win64 ABI pointer contracts.
    pub unsafe fn shell_notify_icon_get_rect(
        &self,
        identifier: *const NotifyIconIdentifier,
        icon_location: *mut [i32; 4],
    ) -> i32 {
        self.record_call(
            SHELL32_DLL,
            "Shell_NotifyIconGetRect",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_mut_ptr(icon_location) {
            return E_POINTER;
        }
        // SAFETY: `icon_location` is writable for 16 bytes.
        unsafe { ptr::write_unaligned(icon_location, [0, 0, 0, 0]) };
        if !is_valid_guest_ptr(identifier) {
            return E_INVALIDARG;
        }
        // SAFETY: `identifier` is readable for 40 bytes.
        let id = unsafe { ptr::read_unaligned(identifier) };
        if id.cb_size != std::mem::size_of::<NotifyIconIdentifier>() as u32 {
            return E_INVALIDARG;
        }
        let guid_bytes = guid_to_bytes(&id.guid_item);
        let key = if guid_bytes != [0u8; 16] {
            NotifyIconKey::Guid(guid_bytes)
        } else {
            NotifyIconKey::HwndId(id.hwnd as usize as u64, id.u_id)
        };
        let found = self
            .notify_icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&key);
        if !found {
            return E_FAIL;
        }
        // Deterministic 24x24 tray slot in bottom-right corner of 1920x1080 virtual desktop.
        // SAFETY: `icon_location` is writable.
        unsafe { ptr::write_unaligned(icon_location, [1800, 1040, 1824, 1064]) };
        S_OK
    }

    // ---- 3. shlwapi.dll ----

    /// `shlwapi.dll!AssocQueryStringA`.
    ///
    /// # Safety
    /// Guest string/length pointers must satisfy Win64 ABI contracts.
    pub unsafe fn assoc_query_string_a(
        &self,
        _flags: u32,
        str_kind: i32,
        psz_assoc: *const u8,
        _psz_extra: *const u8,
        psz_out: *mut u8,
        pcch_out: *mut u32,
    ) -> i32 {
        self.record_call(
            SHLWAPI_DLL,
            "AssocQueryStringA",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(psz_assoc) || !is_valid_guest_mut_ptr(pcch_out) {
            return E_INVALIDARG;
        }
        let Some(assoc) = (unsafe { read_cstr_bounded(psz_assoc, 1024) }) else {
            return E_INVALIDARG;
        };
        let norm_assoc = assoc.trim().to_ascii_lowercase();
        if norm_assoc.is_empty() {
            return E_INVALIDARG;
        }

        let found = self
            .assoc_entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(norm_assoc, str_kind))
            .cloned();
        let Some(val) = found else {
            // SAFETY: `pcch_out` is writable.
            unsafe { ptr::write_unaligned(pcch_out, 0) };
            return HRESULT_NO_ASSOCIATION;
        };

        let bytes = val.as_bytes();
        let Ok(needed) = u32::try_from(bytes.len() + 1) else {
            return E_FAIL;
        };
        if psz_out.is_null() {
            // SAFETY: `pcch_out` is writable.
            unsafe { ptr::write_unaligned(pcch_out, needed) };
            return S_FALSE;
        }
        if !is_valid_guest_mut_ptr(psz_out) {
            return E_INVALIDARG;
        }
        // SAFETY: `pcch_out` is readable/writable.
        let cap = unsafe { ptr::read_unaligned(pcch_out) };
        unsafe { ptr::write_unaligned(pcch_out, needed) };
        if cap < needed {
            return E_POINTER;
        }
        // SAFETY: `psz_out` has at least `needed` writable bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), psz_out, bytes.len());
            *psz_out.add(bytes.len()) = 0;
        }
        S_OK
    }

    /// `shlwapi.dll!QISearch`.
    ///
    /// # Safety
    /// `that`, `pqit`, `riid`, and `ppv` must satisfy Win32 `QISearch` contracts.
    pub unsafe fn qi_search(
        &self,
        that: *mut c_void,
        pqit: *const QiTab,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> i32 {
        self.record_call(SHLWAPI_DLL, "QISearch", HleCallDisposition::Handled);
        if !is_valid_guest_mut_ptr(ppv) {
            return E_POINTER;
        }
        // SAFETY: `ppv` is writable.
        unsafe { *ppv = ptr::null_mut() };
        if !is_valid_guest_ptr(that) || !is_valid_guest_ptr(pqit) {
            return E_INVALIDARG;
        }
        let Some(target_iid) = (unsafe { read_guid_unaligned(riid) }) else {
            return E_INVALIDARG;
        };

        let mut first_offset: Option<u32> = None;
        for idx in 0..256usize {
            // SAFETY: Bounded scan over guest `QITAB` array terminated by `{ NULL, 0 }`.
            let entry = unsafe { ptr::read_unaligned(pqit.add(idx)) };
            if entry.piid.is_null() {
                break;
            }
            if idx == 0 {
                first_offset = Some(entry.dw_offset);
            }
            let Some(entry_iid) = (unsafe { read_guid_unaligned(entry.piid) }) else {
                break;
            };
            if entry_iid == target_iid {
                let iface = (that as *mut u8)
                    .wrapping_add(entry.dw_offset as usize)
                    .cast::<c_void>();
                unsafe { invoke_guest_add_ref(iface) };
                unsafe { *ppv = iface };
                return S_OK;
            }
        }

        if target_iid == IID_IUNKNOWN {
            if let Some(off0) = first_offset {
                let iface = (that as *mut u8)
                    .wrapping_add(off0 as usize)
                    .cast::<c_void>();
                unsafe { invoke_guest_add_ref(iface) };
                unsafe { *ppv = iface };
                return S_OK;
            }
        }
        E_NOINTERFACE
    }

    /// `shlwapi.dll!SHLoadIndirectString`.
    ///
    /// # Safety
    /// `psz_source` and `psz_out_buf` must satisfy Win64 ABI pointer/buffer contracts.
    pub unsafe fn sh_load_indirect_string(
        &self,
        psz_source: *const u16,
        psz_out_buf: *mut u16,
        cch_out_buf: u32,
        _ppv_reserved: *mut *mut c_void,
    ) -> i32 {
        self.record_call(
            SHLWAPI_DLL,
            "SHLoadIndirectString",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_mut_ptr(psz_out_buf) || cch_out_buf == 0 {
            return E_INVALIDARG;
        }
        if !is_valid_guest_ptr(psz_source) {
            // SAFETY: `psz_out_buf` has at least 1 writable `u16`.
            unsafe { *psz_out_buf = 0 };
            return E_INVALIDARG;
        }
        let Some(src_units) = (unsafe { read_wunits_bounded(psz_source, 4096) }) else {
            unsafe { *psz_out_buf = 0 };
            return E_INVALIDARG;
        };

        if src_units.first().copied() != Some(b'@' as u16) {
            return unsafe { write_wide_out_buf(&src_units, psz_out_buf, cch_out_buf) };
        }

        let key = String::from_utf16_lossy(&src_units)
            .trim()
            .to_ascii_lowercase();
        let resolved = self
            .indirect_strings
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned();
        let Some(text) = resolved else {
            unsafe { *psz_out_buf = 0 };
            return HRESULT_FILE_NOT_FOUND;
        };
        let out_units: Vec<u16> = text.encode_utf16().collect();
        unsafe { write_wide_out_buf(&out_units, psz_out_buf, cch_out_buf) }
    }

    /// `shlwapi.dll!SHStrDupW`.
    ///
    /// # Safety
    /// `psz` and `ppwsz` must satisfy Win64 ABI contracts.
    pub unsafe fn sh_str_dup_w(
        &self,
        psz: *const u16,
        ppwsz: *mut *mut u16,
        com: &ComRuntimeState,
    ) -> i32 {
        self.record_call(SHLWAPI_DLL, "SHStrDupW", HleCallDisposition::Handled);
        if !is_valid_guest_mut_ptr(ppwsz) {
            return E_INVALIDARG;
        }
        // SAFETY: `ppwsz` is writable.
        unsafe { *ppwsz = ptr::null_mut() };
        if !is_valid_guest_ptr(psz) {
            return E_INVALIDARG;
        }
        let Some(units) = (unsafe { read_wunits_bounded(psz, MAX_BSTR_LEN) }) else {
            return E_INVALIDARG;
        };
        let Some(byte_len) = units.len().checked_add(1).and_then(|n| n.checked_mul(2)) else {
            return E_OUTOFMEMORY;
        };
        let raw = com.task_mem_alloc(byte_len, None).cast::<u16>();
        if raw.is_null() {
            return E_OUTOFMEMORY;
        }
        // SAFETY: `raw` points to `units.len() + 1` writable `u16` elements.
        unsafe {
            if !units.is_empty() {
                ptr::copy_nonoverlapping(units.as_ptr(), raw, units.len());
            }
            *raw.add(units.len()) = 0;
            *ppwsz = raw;
        }
        S_OK
    }

    // ---- 4. oleaut32.dll ----

    /// `oleaut32.dll!SysAllocStringLen` delegating into `EngineUiSysState` so
    /// `SysStringLen`, `SysFreeString`, and `VariantClear` recognize every allocated `BSTR`.
    ///
    /// # Safety
    /// If non-null, `str_in` must point to at least `ui` readable `u16` units.
    pub unsafe fn sys_alloc_string_len(
        &self,
        com: &ComRuntimeState,
        engine_ui: &super::engine_ui_sys::EngineUiSysState,
        str_in: *const u16,
        ui: u32,
    ) -> *mut u16 {
        self.record_call(
            OLEAUT32_DLL,
            "SysAllocStringLen",
            HleCallDisposition::Handled,
        );
        if !str_in.is_null() && !is_valid_guest_ptr(str_in) {
            return ptr::null_mut();
        }
        let len = ui as usize;
        if len > MAX_BSTR_LEN {
            return ptr::null_mut();
        }
        if len == 0 {
            let empty = [0u16; 1];
            return unsafe { engine_ui.sys_alloc_string(com, empty.as_ptr()) };
        }

        let mut units = vec![0u16; len];
        let mut has_embedded_nul = str_in.is_null();
        if !str_in.is_null() {
            for (idx, dst) in units.iter_mut().enumerate() {
                // SAFETY: Caller supplies `len` readable `u16` units in `str_in`.
                let u = unsafe { ptr::read_unaligned(str_in.add(idx)) };
                if u == 0 {
                    has_embedded_nul = true;
                }
                *dst = u;
            }
        }

        if !has_embedded_nul {
            let mut with_nul = units;
            with_nul.push(0);
            return unsafe { engine_ui.sys_alloc_string(com, with_nul.as_ptr()) };
        }

        // Register exact `len` in `EngineUiSysState` via non-zero placeholder, then write exact units.
        let mut placeholder = vec![0x0020u16; len + 1];
        placeholder[len] = 0;
        let bstr = unsafe { engine_ui.sys_alloc_string(com, placeholder.as_ptr()) };
        if !bstr.is_null() {
            // SAFETY: `bstr` holds `len` writable `u16`s followed by NUL.
            unsafe {
                ptr::copy_nonoverlapping(units.as_ptr(), bstr, len);
                *bstr.add(len) = 0;
            }
        }
        bstr
    }

    /// `oleaut32.dll!SafeArrayCreateVector`.
    pub fn safe_array_create_vector(
        &self,
        vt: u16,
        l_lbound: i32,
        c_elements: u32,
    ) -> *mut SafeArray {
        self.record_call(
            OLEAUT32_DLL,
            "SafeArrayCreateVector",
            HleCallDisposition::Handled,
        );
        let Some((cb_elements, type_features)) = safe_array_vt_layout(vt) else {
            return ptr::null_mut();
        };
        let Some(total_bytes) = (c_elements as usize).checked_mul(cb_elements as usize) else {
            return ptr::null_mut();
        };
        if total_bytes > MAX_SAFE_ARRAY_BYTES {
            return ptr::null_mut();
        }

        // Reserve 16-byte prefix before `SAFEARRAY` so `((u32*)psa)[-1] == vt as u32`.
        let Ok(header_layout) = Layout::from_size_align(16 + std::mem::size_of::<SafeArray>(), 16)
        else {
            return ptr::null_mut();
        };
        // SAFETY: `header_layout` has non-zero size and 16-byte alignment.
        let header_raw = unsafe { alloc_zeroed(header_layout) };
        let Some(header_base) = NonNull::new(header_raw) else {
            return ptr::null_mut();
        };

        let data_alloc = if total_bytes > 0 {
            let Ok(dl) = Layout::from_size_align(total_bytes, 16) else {
                unsafe { dealloc(header_base.as_ptr(), header_layout) };
                return ptr::null_mut();
            };
            // SAFETY: `dl` has non-zero size and 16-byte alignment.
            let dr = unsafe { alloc_zeroed(dl) };
            let Some(dp) = NonNull::new(dr) else {
                unsafe { dealloc(header_base.as_ptr(), header_layout) };
                return ptr::null_mut();
            };
            Some((dp, dl))
        } else {
            None
        };

        let pv_data = data_alloc.map_or(ptr::null_mut(), |(dp, _)| dp.as_ptr().cast::<c_void>());
        // SAFETY: `header_raw` has 48 bytes (`16` prefix + `32` SafeArray).
        let psa = unsafe {
            ptr::copy_nonoverlapping(u32::from(vt).to_le_bytes().as_ptr(), header_raw.add(12), 4);
            let sa_ptr = header_raw.add(16).cast::<SafeArray>();
            ptr::write(
                sa_ptr,
                SafeArray {
                    c_dims: 1,
                    f_features: FADF_HAVEVARTYPE | type_features,
                    cb_elements,
                    c_locks: 0,
                    pv_data,
                    rgsabound: [SafeArrayBound {
                        c_elements,
                        l_lbound,
                    }],
                },
            );
            sa_ptr
        };

        self.safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                psa as usize,
                SafeArrayAlloc {
                    header_base,
                    header_layout,
                    data_ptr: data_alloc,
                    vt,
                    c_elements,
                },
            );
        psa
    }

    unsafe fn dup_bstr_or_empty(
        &self,
        com: &ComRuntimeState,
        engine_ui: &super::engine_ui_sys::EngineUiSysState,
        src_bstr: *const u16,
    ) -> *mut u16 {
        let slen = engine_ui.sys_string_len(src_bstr);
        let eff_len = if slen > 0 {
            slen
        } else {
            unsafe { read_wunits_bounded(src_bstr, MAX_BSTR_LEN) }.map_or(0, |v| v.len() as u32)
        };
        unsafe { self.sys_alloc_string_len(com, engine_ui, src_bstr, eff_len) }
    }

    /// `oleaut32.dll!SafeArrayPutElement`.
    ///
    /// # Safety
    /// `psa`, `rg_indices`, and `pv` must satisfy Win64 `SafeArrayPutElement` contracts.
    pub unsafe fn safe_array_put_element(
        &self,
        com: &ComRuntimeState,
        engine_ui: &super::engine_ui_sys::EngineUiSysState,
        psa: *mut SafeArray,
        rg_indices: *const i32,
        pv: *const c_void,
    ) -> i32 {
        self.record_call(
            OLEAUT32_DLL,
            "SafeArrayPutElement",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(psa) || !is_valid_guest_ptr(rg_indices) {
            return E_INVALIDARG;
        }
        // SAFETY: `psa` is a valid guest pointer to `SafeArray`.
        let hdr = unsafe { ptr::read_unaligned(psa) };
        if hdr.c_dims == 0 || hdr.c_dims > 64 || hdr.cb_elements == 0 {
            return E_INVALIDARG;
        }

        let tracked = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(psa as usize))
            .map(|e| (e.vt, e.c_elements));

        let c_dims = hdr.c_dims as usize;
        let bounds_base = (psa as *const u8).wrapping_add(24).cast::<SafeArrayBound>();
        let mut linear_idx = 0usize;
        let mut stride = 1usize;
        for rev in 0..c_dims {
            let dim_idx = c_dims - 1 - rev;
            // SAFETY: Caller supplies `c_dims` `i32` indices and `c_dims` `SafeArrayBound`s.
            let index_val = unsafe { ptr::read_unaligned(rg_indices.add(dim_idx)) };
            let bound = unsafe { ptr::read_unaligned(bounds_base.add(rev)) };
            let delta = i64::from(index_val) - i64::from(bound.l_lbound);
            if delta < 0 || delta >= i64::from(bound.c_elements) {
                return DISP_E_BADINDEX;
            }
            let Some(step) = (delta as usize).checked_mul(stride) else {
                return DISP_E_BADINDEX;
            };
            let Some(next_lin) = linear_idx.checked_add(step) else {
                return DISP_E_BADINDEX;
            };
            linear_idx = next_lin;
            let Some(next_stride) = stride.checked_mul(bound.c_elements as usize) else {
                return DISP_E_BADINDEX;
            };
            stride = next_stride;
        }

        if let Some((_, tracked_elems)) = tracked {
            if linear_idx >= tracked_elems as usize {
                return DISP_E_BADINDEX;
            }
        }
        if !is_valid_guest_mut_ptr(hdr.pv_data) {
            return E_INVALIDARG;
        }
        let Some(byte_off) = linear_idx.checked_mul(hdr.cb_elements as usize) else {
            return DISP_E_BADINDEX;
        };
        let slot_ptr = hdr.pv_data.cast::<u8>().wrapping_add(byte_off);

        let vt_opt = tracked.map(|(vt, _)| vt).or_else(|| {
            if (hdr.f_features & FADF_HAVEVARTYPE) != 0 {
                // SAFETY: `FADF_HAVEVARTYPE` promises 4-byte `VARTYPE` prefix right before `psa`.
                let raw_vt =
                    unsafe { ptr::read_unaligned((psa as *const u8).sub(4).cast::<u32>()) };
                u16::try_from(raw_vt).ok()
            } else {
                None
            }
        });

        let is_bstr = (hdr.f_features & FADF_BSTR) != 0 || vt_opt == Some(VT_BSTR);
        let is_iface = (hdr.f_features & (FADF_UNKNOWN | FADF_DISPATCH)) != 0
            || matches!(vt_opt, Some(VT_UNKNOWN | VT_DISPATCH));
        let is_variant = (hdr.f_features & FADF_VARIANT) != 0 || vt_opt == Some(VT_VARIANT);

        if is_bstr {
            if !pv.is_null() && !is_valid_guest_ptr(pv) {
                return E_INVALIDARG;
            }
            if hdr.cb_elements as usize != std::mem::size_of::<usize>() {
                return E_INVALIDARG;
            }
            let new_bstr = if pv.is_null() {
                ptr::null_mut()
            } else {
                unsafe { self.dup_bstr_or_empty(com, engine_ui, pv.cast::<u16>()) }
            };
            if !pv.is_null() && new_bstr.is_null() {
                return E_OUTOFMEMORY;
            }
            // SAFETY: `slot_ptr` holds a `BSTR` pointer slot.
            let old_bstr = unsafe { ptr::read_unaligned(slot_ptr.cast::<usize>()) } as *mut u16;
            if !old_bstr.is_null() {
                engine_ui.sys_free_string(com, old_bstr);
            }
            unsafe { ptr::write_unaligned(slot_ptr.cast::<usize>(), new_bstr as usize) };
            return S_OK;
        }

        if is_iface {
            if !pv.is_null() && !is_valid_guest_ptr(pv) {
                return E_INVALIDARG;
            }
            if hdr.cb_elements as usize != std::mem::size_of::<usize>() {
                return E_INVALIDARG;
            }
            let new_ptr = pv.cast_mut();
            if !new_ptr.is_null() {
                unsafe { invoke_guest_add_ref(new_ptr) };
            }
            // SAFETY: `slot_ptr` holds a COM interface pointer slot.
            let old_ptr = unsafe { ptr::read_unaligned(slot_ptr.cast::<*mut c_void>()) };
            if !old_ptr.is_null() {
                unsafe { invoke_guest_release(old_ptr) };
            }
            unsafe { ptr::write_unaligned(slot_ptr.cast::<usize>(), new_ptr as usize) };
            return S_OK;
        }

        if !is_valid_guest_ptr(pv) {
            return E_INVALIDARG;
        }

        if is_variant {
            if hdr.cb_elements != 24 {
                return E_INVALIDARG;
            }
            // SAFETY: `slot_ptr` holds a 24-byte `VARIANT`.
            let _ = unsafe { engine_ui.variant_clear(com, slot_ptr.cast::<c_void>()) };
            let mut var_bytes = [0u8; 24];
            // SAFETY: `pv` points to 24 readable bytes.
            unsafe { ptr::copy_nonoverlapping(pv.cast::<u8>(), var_bytes.as_mut_ptr(), 24) };
            let elem_vt = u16::from_le_bytes([var_bytes[0], var_bytes[1]]);
            if elem_vt == VT_BSTR {
                let src_bstr = usize::from_le_bytes(var_bytes[8..16].try_into().unwrap_or([0; 8]))
                    as *const u16;
                if !src_bstr.is_null() && is_valid_guest_ptr(src_bstr) {
                    let dup = unsafe { self.dup_bstr_or_empty(com, engine_ui, src_bstr) };
                    if dup.is_null() {
                        return E_OUTOFMEMORY;
                    }
                    var_bytes[8..16].copy_from_slice(&(dup as usize as u64).to_le_bytes());
                }
            }
            // SAFETY: `slot_ptr` holds 24 writable bytes.
            unsafe { ptr::copy_nonoverlapping(var_bytes.as_ptr(), slot_ptr, 24) };
            return S_OK;
        }

        // Scalar / fixed-size value: `pv` points to `cb_elements` readable bytes.
        // SAFETY: Both `pv` and `slot_ptr` cover `cb_elements` valid bytes.
        unsafe {
            ptr::copy_nonoverlapping(pv.cast::<u8>(), slot_ptr, hdr.cb_elements as usize);
        }
        S_OK
    }

    /// Destroys a tracked `SafeArray` cleanly (freeing contained `BSTR`s / releasing `IUnknown`s).
    ///
    /// # Safety
    /// `psa` must be null or a valid `SafeArray` created by `safe_array_create_vector`.
    pub unsafe fn safe_array_destroy(
        &self,
        com: &ComRuntimeState,
        engine_ui: &super::engine_ui_sys::EngineUiSysState,
        psa: *mut SafeArray,
    ) -> i32 {
        if psa.is_null() {
            return S_OK;
        }
        let Some(entry) = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(psa as usize))
        else {
            return E_INVALIDARG;
        };
        if let Some((dp, dl)) = entry.data_ptr {
            let base = dp.as_ptr();
            match entry.vt {
                VT_BSTR => {
                    for i in 0..(entry.c_elements as usize) {
                        let b =
                            unsafe { ptr::read_unaligned(base.cast::<usize>().add(i)) } as *mut u16;
                        if !b.is_null() {
                            engine_ui.sys_free_string(com, b);
                        }
                    }
                }
                VT_UNKNOWN | VT_DISPATCH => {
                    for i in 0..(entry.c_elements as usize) {
                        let p = unsafe { ptr::read_unaligned(base.cast::<*mut c_void>().add(i)) };
                        if !p.is_null() {
                            unsafe { invoke_guest_release(p) };
                        }
                    }
                }
                VT_VARIANT => {
                    for i in 0..(entry.c_elements as usize) {
                        let vp = base.wrapping_add(i * 24).cast::<c_void>();
                        let _ = unsafe { engine_ui.variant_clear(com, vp) };
                    }
                }
                _ => {}
            }
            // SAFETY: `dp` was allocated with `alloc_zeroed(dl)` and removed from map.
            unsafe { dealloc(base, dl) };
        }
        // SAFETY: `header_base` was allocated with `alloc_zeroed(header_layout)` and removed.
        unsafe { dealloc(entry.header_base.as_ptr(), entry.header_layout) };
        S_OK
    }
}

// ---- Pure-Rust Helpers ----

fn safe_array_vt_layout(vt: u16) -> Option<(u32, u16)> {
    match vt {
        VT_I1 | VT_UI1 => Some((1, 0)),
        VT_I2 | VT_UI2 | VT_BOOL => Some((2, 0)),
        VT_I4 | VT_UI4 | VT_INT | VT_UINT | VT_R4 | VT_ERROR => Some((4, 0)),
        VT_I8 | VT_UI8 | VT_R8 | VT_CY | VT_DATE => Some((8, 0)),
        VT_DECIMAL => Some((16, 0)),
        VT_BSTR => Some((std::mem::size_of::<usize>() as u32, FADF_BSTR)),
        VT_UNKNOWN => Some((std::mem::size_of::<usize>() as u32, FADF_UNKNOWN)),
        VT_DISPATCH => Some((std::mem::size_of::<usize>() as u32, FADF_DISPATCH)),
        VT_VARIANT => Some((24, FADF_VARIANT)),
        _ => None,
    }
}

fn guid_to_bytes(g: &Guid) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&g.data1.to_le_bytes());
    out[4..6].copy_from_slice(&g.data2.to_le_bytes());
    out[6..8].copy_from_slice(&g.data3.to_le_bytes());
    out[8..16].copy_from_slice(&g.data4);
    out
}

fn sanitize_dos_device_prefix(raw: &str) -> Option<&str> {
    if raw.contains('\0') {
        return None;
    }
    if let Some(after) = raw.strip_prefix(r"\\?\") {
        let bytes = after.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'\\' || bytes[2] == b'/')
        {
            return Some(after);
        }
        return None;
    }
    if raw.starts_with(r"\\") || raw.starts_with("//") {
        return None;
    }
    Some(raw)
}

unsafe fn read_wunits_bounded(ptr: *const u16, max_units: usize) -> Option<Vec<u16>> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller supplies a NUL-terminated UTF-16LE pointer.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(units)
}

unsafe fn read_double_nul_wstrs(ptr: *const u16, max_units: usize) -> Option<Vec<String>> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < max_units && out.len() < 1024 {
        let mut units = Vec::new();
        while offset < max_units {
            // SAFETY: Caller supplies a double-NUL-terminated UTF-16LE list.
            let u = unsafe { ptr::read_unaligned(ptr.add(offset)) };
            offset += 1;
            if u == 0 {
                break;
            }
            units.push(u);
        }
        if units.is_empty() {
            break;
        }
        out.push(String::from_utf16_lossy(&units));
    }
    Some(out)
}

unsafe fn write_wide_out_buf(src_units: &[u16], dst: *mut u16, cch_dst: u32) -> i32 {
    let cap = cch_dst as usize;
    if cap == 0 || !is_valid_guest_mut_ptr(dst) {
        return E_INVALIDARG;
    }
    if src_units.len() + 1 > cap {
        let copy_len = cap - 1;
        // SAFETY: `dst` has `cap` writable `u16`s.
        unsafe {
            if copy_len > 0 {
                ptr::copy_nonoverlapping(src_units.as_ptr(), dst, copy_len);
            }
            *dst.add(copy_len) = 0;
        }
        return STRSAFE_E_INSUFFICIENT_BUFFER;
    }
    // SAFETY: `dst` has at least `src_units.len() + 1` writable `u16`s.
    unsafe {
        if !src_units.is_empty() {
            ptr::copy_nonoverlapping(src_units.as_ptr(), dst, src_units.len());
        }
        *dst.add(src_units.len()) = 0;
    }
    S_OK
}

fn remove_dir_sandboxed(dir: &Path) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let child = entry.path();
        let meta = fs::symlink_metadata(&child)?;
        if meta.file_type().is_symlink() || meta.is_file() {
            fs::remove_file(&child)?;
        } else if meta.is_dir() {
            remove_dir_sandboxed(&child)?;
        }
    }
    fs::remove_dir(dir)
}

fn copy_sandboxed(src: &Path, dst: &Path) -> Result<(), u32> {
    let meta = fs::symlink_metadata(src).map_err(|_| ERROR_FILE_NOT_FOUND)?;
    if meta.file_type().is_symlink() {
        return Err(ERROR_ACCESS_DENIED);
    }
    if meta.is_file() {
        if let Some(parent) = dst.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent).map_err(|_| ERROR_ACCESS_DENIED)?;
            }
        }
        fs::copy(src, dst).map_err(|_| ERROR_ACCESS_DENIED)?;
        return Ok(());
    }
    if meta.is_dir() {
        fs::create_dir_all(dst).map_err(|_| ERROR_ACCESS_DENIED)?;
        for entry in fs::read_dir(src).map_err(|_| ERROR_ACCESS_DENIED)? {
            let entry = entry.map_err(|_| ERROR_ACCESS_DENIED)?;
            copy_sandboxed(&entry.path(), &dst.join(entry.file_name()))?;
        }
        return Ok(());
    }
    Err(ERROR_ACCESS_DENIED)
}

fn move_sandboxed(src: &Path, dst: &Path) -> Result<(), u32> {
    if let Some(parent) = dst.parent() {
        if !parent.exists() {
            fs::create_dir_all(parent).map_err(|_| ERROR_ACCESS_DENIED)?;
        }
    }
    if fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    copy_sandboxed(src, dst)?;
    let meta = fs::symlink_metadata(src).map_err(|_| ERROR_ACCESS_DENIED)?;
    if meta.is_dir() {
        remove_dir_sandboxed(src).map_err(|_| ERROR_ACCESS_DENIED)
    } else {
        fs::remove_file(src).map_err(|_| ERROR_ACCESS_DENIED)
    }
}

unsafe fn invoke_guest_vtable_slot_u32(obj: *mut c_void, slot: usize) -> Option<u32> {
    if !is_valid_guest_ptr(obj) {
        return None;
    }
    // SAFETY: Caller passes a potential COM interface pointer (`IUnknown**` vtable).
    let vtbl = unsafe { ptr::read_unaligned(obj.cast::<*const *const c_void>()) };
    if !is_valid_guest_ptr(vtbl) {
        return None;
    }
    // SAFETY: `vtbl` is a valid guest pointer array.
    let fn_ptr = unsafe { ptr::read_unaligned(vtbl.add(slot)) };
    if !is_valid_guest_ptr(fn_ptr) {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    let func: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(fn_ptr as usize) };
    #[cfg(not(target_arch = "x86_64"))]
    let func: unsafe extern "system" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(fn_ptr as usize) };
    Some(unsafe { func(obj) })
}

unsafe fn invoke_guest_add_ref(obj: *mut c_void) {
    let _ = unsafe { invoke_guest_vtable_slot_u32(obj, 1) };
}

unsafe fn invoke_guest_release(obj: *mut c_void) {
    let _ = unsafe { invoke_guest_vtable_slot_u32(obj, 2) };
}

// ---- Sandboxed COM Objects (`IShellItem` & `IPropertyStore`) ----

#[derive(Clone)]
enum Batch5ComPayload {
    ShellItem { parsing_path: String, is_dir: bool },
    PropertyStore { props: PropertyMap },
}

/// Binary Win64 COM object wrapper for `IShellItem` and `IPropertyStore`.
#[repr(C)]
pub struct Batch5ComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    live_counter: Arc<AtomicUsize>,
    payload: Batch5ComPayload,
}

#[repr(transparent)]
struct SyncVtbl<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for SyncVtbl<N> {}

macro_rules! b5_com_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
    };
}

fn alloc_shell_item(
    parsing_path: String,
    is_dir: bool,
    live_counter: Arc<AtomicUsize>,
) -> *mut Batch5ComObject {
    live_counter.fetch_add(1, Ordering::AcqRel);
    Box::into_raw(Box::new(Batch5ComObject {
        lp_vtbl: VTBL_ISHELL_ITEM.0.as_ptr(),
        magic: BATCH5_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        live_counter,
        payload: Batch5ComPayload::ShellItem {
            parsing_path,
            is_dir,
        },
    }))
}

fn alloc_property_store(
    props: PropertyMap,
    live_counter: Arc<AtomicUsize>,
) -> *mut Batch5ComObject {
    live_counter.fetch_add(1, Ordering::AcqRel);
    Box::into_raw(Box::new(Batch5ComObject {
        lp_vtbl: VTBL_IPROPERTY_STORE.0.as_ptr(),
        magic: BATCH5_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        live_counter,
        payload: Batch5ComPayload::PropertyStore { props },
    }))
}

unsafe fn valid_b5_com<'a>(ptr: *mut Batch5ComObject) -> Option<&'a Batch5ComObject> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    // SAFETY: Caller passes a potential `Batch5ComObject` pointer.
    let obj = unsafe { &*ptr };
    (obj.magic == BATCH5_COM_MAGIC).then_some(obj)
}

unsafe fn b5_qi_impl(this: *mut Batch5ComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { *ppv = ptr::null_mut() };
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    let ok = match &obj.payload {
        Batch5ComPayload::ShellItem { .. } => {
            iid == IID_IUNKNOWN || iid == IID_ISHELL_ITEM || iid == IID_ISHELL_ITEM2
        }
        Batch5ComPayload::PropertyStore { .. } => iid == IID_IUNKNOWN || iid == IID_IPROPERTY_STORE,
    };
    if ok {
        obj.ref_count.fetch_add(1, Ordering::Relaxed);
        unsafe { *ppv = this.cast() };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe fn b5_add_ref_impl(this: *mut Batch5ComObject) -> u32 {
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return 0;
    };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe fn b5_release_impl(this: *mut Batch5ComObject) -> u32 {
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return 0;
    };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        obj.live_counter.fetch_sub(1, Ordering::AcqRel);
        // SAFETY: `this` was allocated via `Box::into_raw` and refcount just reached zero.
        unsafe { drop(Box::from_raw(this)) };
        return 0;
    }
    prev.saturating_sub(1)
}

unsafe fn shell_item_bind_to_handler_impl(
    _this: *mut Batch5ComObject,
    _pbc: *mut c_void,
    _bhid: *const Guid,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_guest_mut_ptr(ppv) {
        unsafe { *ppv = ptr::null_mut() };
    }
    E_NOTIMPL
}

unsafe fn shell_item_get_parent_impl(this: *mut Batch5ComObject, ppsi: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(ppsi) {
        return E_POINTER;
    }
    unsafe { *ppsi = ptr::null_mut() };
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Batch5ComPayload::ShellItem { parsing_path, .. } = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut units: Vec<u16> = parsing_path.encode_utf16().collect();
    if !super::shell32::path_remove_file_spec_units(&mut units) || units.is_empty() {
        return E_FAIL;
    }
    let parent_str = String::from_utf16_lossy(&units);
    if parent_str == *parsing_path {
        return E_FAIL;
    }
    let parent = alloc_shell_item(parent_str, true, Arc::clone(&obj.live_counter));
    unsafe { *ppsi = parent.cast::<c_void>() };
    S_OK
}

unsafe fn shell_item_get_display_name_impl(
    this: *mut Batch5ComObject,
    sigdn_name: u32,
    ppsz_name: *mut *mut u16,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppsz_name) {
        return E_POINTER;
    }
    unsafe { *ppsz_name = ptr::null_mut() };
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Batch5ComPayload::ShellItem { parsing_path, .. } = &obj.payload else {
        return E_NOINTERFACE;
    };
    let text = match sigdn_name {
        SIGDN_NORMALDISPLAY
        | SIGDN_PARENTRELATIVE
        | SIGDN_PARENTRELATIVEPARSING
        | SIGDN_PARENTRELATIVEFORADDRESSBAR
        | SIGDN_PARENTRELATIVEEDITING => {
            let trimmed = parsing_path.trim_end_matches(['\\', '/']);
            let leaf = trimmed
                .rsplit(['\\', '/'])
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or(parsing_path.as_str());
            leaf.to_owned()
        }
        _ => parsing_path.clone(),
    };
    let out = default_os_ext().com.alloc_wide_string(&text, None);
    if out.is_null() {
        return E_OUTOFMEMORY;
    }
    unsafe { *ppsz_name = out };
    S_OK
}

unsafe fn shell_item_get_attributes_impl(
    this: *mut Batch5ComObject,
    sfgao_mask: u32,
    psfgao_attribs: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(psfgao_attribs) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Batch5ComPayload::ShellItem { is_dir, .. } = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut attrs = SFGAO_FILESYSTEM;
    if *is_dir {
        attrs |= SFGAO_FOLDER;
    }
    let masked = attrs & sfgao_mask;
    unsafe { ptr::write_unaligned(psfgao_attribs, masked) };
    if masked == sfgao_mask {
        S_OK
    } else {
        S_FALSE
    }
}

unsafe fn shell_item_compare_impl(
    this: *mut Batch5ComObject,
    psi: *mut Batch5ComObject,
    _hint: u32,
    pi_order: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pi_order) {
        return E_POINTER;
    }
    let (Some(a), Some(b)) = (unsafe { valid_b5_com(this) }, unsafe { valid_b5_com(psi) }) else {
        return E_INVALIDARG;
    };
    let (
        Batch5ComPayload::ShellItem {
            parsing_path: pa, ..
        },
        Batch5ComPayload::ShellItem {
            parsing_path: pb, ..
        },
    ) = (&a.payload, &b.payload)
    else {
        return E_INVALIDARG;
    };
    let ord = pa.to_ascii_lowercase().cmp(&pb.to_ascii_lowercase());
    let num = match ord {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    };
    unsafe { ptr::write_unaligned(pi_order, num) };
    if num == 0 {
        S_OK
    } else {
        S_FALSE
    }
}

unsafe fn prop_store_get_count_impl(this: *mut Batch5ComObject, c_props: *mut u32) -> i32 {
    if !is_valid_guest_mut_ptr(c_props) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Batch5ComPayload::PropertyStore { props } = &obj.payload else {
        return E_NOINTERFACE;
    };
    let count = props
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len() as u32;
    unsafe { ptr::write_unaligned(c_props, count) };
    S_OK
}

unsafe fn prop_store_get_at_impl(
    this: *mut Batch5ComObject,
    i_prop: u32,
    pkey: *mut PropertyKey,
) -> i32 {
    if !is_valid_guest_mut_ptr(pkey) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Batch5ComPayload::PropertyStore { props } = &obj.payload else {
        return E_NOINTERFACE;
    };
    let guard = props
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some((k, _)) = guard.iter().nth(i_prop as usize) else {
        return E_INVALIDARG;
    };
    unsafe { ptr::write_unaligned(pkey, (*k).into()) };
    S_OK
}

unsafe fn prop_store_get_value_impl(
    this: *mut Batch5ComObject,
    key: *const PropertyKey,
    pv: *mut u8,
) -> i32 {
    if !is_valid_guest_mut_ptr(pv) {
        return E_POINTER;
    }
    // SAFETY: `pv` is a writable 24-byte `PROPVARIANT`.
    unsafe { ptr::write_bytes(pv, 0, 24) };
    if !is_valid_guest_ptr(key) {
        return E_INVALIDARG;
    }
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Batch5ComPayload::PropertyStore { props } = &obj.payload else {
        return E_NOINTERFACE;
    };
    let pk = unsafe { ptr::read_unaligned(key) };
    let val_opt = props
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&PropKeyOrder::from(pk))
        .cloned();
    let Some(val) = val_opt else {
        return S_OK;
    };
    match val {
        StoredPropValue::Empty => S_OK,
        StoredPropValue::WideStr { vt, text } => {
            let ctx = default_os_ext();
            let ptr_val = if vt == VT_BSTR {
                let units: Vec<u16> = text.encode_utf16().collect();
                unsafe {
                    ctx.godot_batch5.sys_alloc_string_len(
                        &ctx.com,
                        &ctx.engine_ui,
                        units.as_ptr(),
                        units.len() as u32,
                    )
                }
            } else {
                ctx.com.alloc_wide_string(&text, None)
            };
            if ptr_val.is_null() {
                return E_OUTOFMEMORY;
            }
            // SAFETY: `pv` is writable for 24 bytes.
            unsafe {
                ptr::copy_nonoverlapping(vt.to_le_bytes().as_ptr(), pv, 2);
                let ptr_bytes = (ptr_val as usize as u64).to_le_bytes();
                ptr::copy_nonoverlapping(ptr_bytes.as_ptr(), pv.add(8), 8);
            }
            S_OK
        }
        StoredPropValue::Scalar { vt, payload } => {
            // SAFETY: `pv` is writable for 24 bytes.
            unsafe {
                ptr::copy_nonoverlapping(vt.to_le_bytes().as_ptr(), pv, 2);
                ptr::copy_nonoverlapping(payload.as_ptr(), pv.add(8), 16);
            }
            S_OK
        }
    }
}

unsafe fn prop_store_set_value_impl(
    this: *mut Batch5ComObject,
    key: *const PropertyKey,
    propvar: *const u8,
) -> i32 {
    if !is_valid_guest_ptr(key) || !is_valid_guest_ptr(propvar) {
        return E_INVALIDARG;
    }
    let Some(obj) = (unsafe { valid_b5_com(this) }) else {
        return E_INVALIDARG;
    };
    let Batch5ComPayload::PropertyStore { props } = &obj.payload else {
        return E_NOINTERFACE;
    };
    let pk = unsafe { ptr::read_unaligned(key) };
    // SAFETY: `propvar` is a readable 24-byte `PROPVARIANT`.
    let vt = unsafe { u16::from_le_bytes([*propvar, *propvar.add(1)]) };
    let stored = match vt {
        VT_EMPTY | VT_NULL => StoredPropValue::Empty,
        VT_LPWSTR | VT_BSTR => {
            let str_ptr =
                unsafe { ptr::read_unaligned(propvar.add(8).cast::<usize>()) } as *const u16;
            let text = unsafe { read_wstr_bounded(str_ptr, 65536) }.unwrap_or_default();
            StoredPropValue::WideStr { vt, text }
        }
        _ => {
            let mut payload = [0u8; 16];
            // SAFETY: Offset 8..24 is readable inside `PROPVARIANT`.
            unsafe { ptr::copy_nonoverlapping(propvar.add(8), payload.as_mut_ptr(), 16) };
            StoredPropValue::Scalar { vt, payload }
        }
    };
    props
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(PropKeyOrder::from(pk), stored);
    S_OK
}

unsafe fn prop_store_commit_impl(this: *mut Batch5ComObject) -> i32 {
    if unsafe { valid_b5_com(this) }.is_none() {
        return E_INVALIDARG;
    }
    S_OK
}

b5_com_fn!(b5_com_qi(this: *mut Batch5ComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => b5_qi_impl);
b5_com_fn!(b5_com_add_ref(this: *mut Batch5ComObject) -> u32 => b5_add_ref_impl);
b5_com_fn!(b5_com_release(this: *mut Batch5ComObject) -> u32 => b5_release_impl);

b5_com_fn!(shell_item_bind_to_handler(this: *mut Batch5ComObject, pbc: *mut c_void, bhid: *const Guid, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => shell_item_bind_to_handler_impl);
b5_com_fn!(shell_item_get_parent(this: *mut Batch5ComObject, ppsi: *mut *mut c_void) -> i32 => shell_item_get_parent_impl);
b5_com_fn!(shell_item_get_display_name(this: *mut Batch5ComObject, sigdn: u32, ppsz: *mut *mut u16) -> i32 => shell_item_get_display_name_impl);
b5_com_fn!(shell_item_get_attributes(this: *mut Batch5ComObject, mask: u32, attribs: *mut u32) -> i32 => shell_item_get_attributes_impl);
b5_com_fn!(shell_item_compare(this: *mut Batch5ComObject, psi: *mut Batch5ComObject, hint: u32, pi_order: *mut i32) -> i32 => shell_item_compare_impl);

b5_com_fn!(prop_store_get_count(this: *mut Batch5ComObject, c_props: *mut u32) -> i32 => prop_store_get_count_impl);
b5_com_fn!(prop_store_get_at(this: *mut Batch5ComObject, i_prop: u32, pkey: *mut PropertyKey) -> i32 => prop_store_get_at_impl);
b5_com_fn!(prop_store_get_value(this: *mut Batch5ComObject, key: *const PropertyKey, pv: *mut u8) -> i32 => prop_store_get_value_impl);
b5_com_fn!(prop_store_set_value(this: *mut Batch5ComObject, key: *const PropertyKey, propvar: *const u8) -> i32 => prop_store_set_value_impl);
b5_com_fn!(prop_store_commit(this: *mut Batch5ComObject) -> i32 => prop_store_commit_impl);

static VTBL_ISHELL_ITEM: SyncVtbl<8> = SyncVtbl([
    b5_com_qi as *const c_void,
    b5_com_add_ref as *const c_void,
    b5_com_release as *const c_void,
    shell_item_bind_to_handler as *const c_void,
    shell_item_get_parent as *const c_void,
    shell_item_get_display_name as *const c_void,
    shell_item_get_attributes as *const c_void,
    shell_item_compare as *const c_void,
]);

static VTBL_IPROPERTY_STORE: SyncVtbl<8> = SyncVtbl([
    b5_com_qi as *const c_void,
    b5_com_add_ref as *const c_void,
    b5_com_release as *const c_void,
    prop_store_get_count as *const c_void,
    prop_store_get_at as *const c_void,
    prop_store_get_value as *const c_void,
    prop_store_set_value as *const c_void,
    prop_store_commit as *const c_void,
]);

// ---- Win64 ABI Exports ----

batch5_abi_fn!(pub hle_dwm_enable_blur_behind_window(
    hwnd: *mut c_void,
    p_blur_behind: *const DwmBlurBehind,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch5
            .dwm_enable_blur_behind_window(hwnd, p_blur_behind)
    }
});

batch5_abi_fn!(pub hle_drag_accept_files(hwnd: *mut c_void, f_accept: i32) -> () {
    default_os_ext()
        .godot_batch5
        .drag_accept_files(hwnd, f_accept);
});

batch5_abi_fn!(pub hle_sh_change_notify(
    w_event_id: i32,
    u_flags: u32,
    dw_item1: *const c_void,
    dw_item2: *const c_void,
) -> () {
    unsafe {
        default_os_ext()
            .godot_batch5
            .sh_change_notify(w_event_id, u_flags, dw_item1, dw_item2);
    }
});

batch5_abi_fn!(pub hle_sh_create_item_from_parsing_name(
    psz_path: *const u16,
    pbc: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.godot_batch5
            .sh_create_item_from_parsing_name(psz_path, pbc, riid, ppv, &ctx.shell)
    }
});

batch5_abi_fn!(pub hle_sh_file_operation_w(lp_file_op: *mut ShFileOpStructW) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch5
            .sh_file_operation_w(lp_file_op)
    }
});

batch5_abi_fn!(pub hle_sh_get_property_store_for_window(
    hwnd: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch5
            .sh_get_property_store_for_window(hwnd, riid, ppv)
    }
});

batch5_abi_fn!(pub hle_set_current_process_explicit_app_user_model_id(app_id: *const u16) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch5
            .set_current_process_explicit_app_user_model_id(app_id)
    }
});

batch5_abi_fn!(pub hle_shell_notify_icon_get_rect(
    identifier: *const NotifyIconIdentifier,
    icon_location: *mut [i32; 4],
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch5
            .shell_notify_icon_get_rect(identifier, icon_location)
    }
});

batch5_abi_fn!(pub hle_shell_notify_icon_w(dw_message: u32, lp_data: *const c_void) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch5
            .shell_notify_icon_w(dw_message, lp_data)
    }
});

batch5_abi_fn!(pub hle_assoc_query_string_a(
    flags: u32,
    str_kind: i32,
    psz_assoc: *const u8,
    psz_extra: *const u8,
    psz_out: *mut u8,
    pcch_out: *mut u32,
) -> i32 {
    unsafe {
        default_os_ext().godot_batch5.assoc_query_string_a(
            flags,
            str_kind,
            psz_assoc,
            psz_extra,
            psz_out,
            pcch_out,
        )
    }
});

batch5_abi_fn!(pub hle_qi_search(
    that: *mut c_void,
    pqit: *const QiTab,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext()
            .godot_batch5
            .qi_search(that, pqit, riid, ppv)
    }
});

batch5_abi_fn!(pub hle_sh_load_indirect_string(
    psz_source: *const u16,
    psz_out_buf: *mut u16,
    cch_out_buf: u32,
    ppv_reserved: *mut *mut c_void,
) -> i32 {
    unsafe {
        default_os_ext().godot_batch5.sh_load_indirect_string(
            psz_source,
            psz_out_buf,
            cch_out_buf,
            ppv_reserved,
        )
    }
});

batch5_abi_fn!(pub hle_sh_str_dup_w(psz: *const u16, ppwsz: *mut *mut u16) -> i32 {
    let ctx = default_os_ext();
    unsafe { ctx.godot_batch5.sh_str_dup_w(psz, ppwsz, &ctx.com) }
});

batch5_abi_fn!(pub hle_safe_array_create_vector(
    vt: u16,
    l_lbound: i32,
    c_elements: u32,
) -> *mut SafeArray {
    default_os_ext()
        .godot_batch5
        .safe_array_create_vector(vt, l_lbound, c_elements)
});

batch5_abi_fn!(pub hle_safe_array_put_element(
    psa: *mut SafeArray,
    rg_indices: *const i32,
    pv: *const c_void,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.godot_batch5
            .safe_array_put_element(&ctx.com, &ctx.engine_ui, psa, rg_indices, pv)
    }
});

batch5_abi_fn!(pub hle_sys_alloc_string_len(str_in: *const u16, ui: u32) -> *mut u16 {
    let ctx = default_os_ext();
    unsafe {
        ctx.godot_batch5
            .sys_alloc_string_len(&ctx.com, &ctx.engine_ui, str_in, ui)
    }
});

/// Resolves Win64 ABI export function addresses for `godot_batch5` symbols.
pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (DWMAPI_DLL, "DwmEnableBlurBehindWindow") => {
            hle_dwm_enable_blur_behind_window as *const () as usize
        }
        (SHELL32_DLL, "DragAcceptFiles") => hle_drag_accept_files as *const () as usize,
        (SHELL32_DLL, "SHChangeNotify") => hle_sh_change_notify as *const () as usize,
        (SHELL32_DLL, "SHCreateItemFromParsingName") => {
            hle_sh_create_item_from_parsing_name as *const () as usize
        }
        (SHELL32_DLL, "SHFileOperationW") => hle_sh_file_operation_w as *const () as usize,
        (SHELL32_DLL, "SHGetPropertyStoreForWindow") => {
            hle_sh_get_property_store_for_window as *const () as usize
        }
        (SHELL32_DLL, "SetCurrentProcessExplicitAppUserModelID") => {
            hle_set_current_process_explicit_app_user_model_id as *const () as usize
        }
        (SHELL32_DLL, "Shell_NotifyIconGetRect") => {
            hle_shell_notify_icon_get_rect as *const () as usize
        }
        (SHELL32_DLL, "Shell_NotifyIconW") => hle_shell_notify_icon_w as *const () as usize,
        (SHLWAPI_DLL, "AssocQueryStringA") => hle_assoc_query_string_a as *const () as usize,
        (SHLWAPI_DLL, "QISearch") => hle_qi_search as *const () as usize,
        (SHLWAPI_DLL, "SHLoadIndirectString") => hle_sh_load_indirect_string as *const () as usize,
        (SHLWAPI_DLL, "SHStrDupW") => hle_sh_str_dup_w as *const () as usize,
        (OLEAUT32_DLL, "SafeArrayCreateVector") => {
            hle_safe_array_create_vector as *const () as usize
        }
        (OLEAUT32_DLL, "SafeArrayPutElement") => hle_safe_array_put_element as *const () as usize,
        (OLEAUT32_DLL, "SysAllocStringLen") => hle_sys_alloc_string_len as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::{lookup_win64_os_export, Win64OsExtContext};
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

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn double_wide_z(items: &[&str]) -> Vec<u16> {
        let mut out = Vec::new();
        for s in items {
            out.extend(s.encode_utf16());
            out.push(0);
        }
        out.push(0);
        out
    }

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1);
        std::env::temp_dir().join(format!("al_godot_batch5_{tag}_{nanos}"))
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_16_batch5_symbols() {
        let expected: &[(&str, &str)] = &[
            ("dwmapi.dll", "DwmEnableBlurBehindWindow"),
            ("shell32.dll", "DragAcceptFiles"),
            ("shell32.dll", "SHChangeNotify"),
            ("shell32.dll", "SHCreateItemFromParsingName"),
            ("shell32.dll", "SHFileOperationW"),
            ("shell32.dll", "SHGetPropertyStoreForWindow"),
            ("shell32.dll", "SetCurrentProcessExplicitAppUserModelID"),
            ("shell32.dll", "Shell_NotifyIconGetRect"),
            ("shell32.dll", "Shell_NotifyIconW"),
            ("shlwapi.dll", "AssocQueryStringA"),
            ("shlwapi.dll", "QISearch"),
            ("shlwapi.dll", "SHLoadIndirectString"),
            ("shlwapi.dll", "SHStrDupW"),
            ("oleaut32.dll", "SafeArrayCreateVector"),
            ("oleaut32.dll", "SafeArrayPutElement"),
            ("oleaut32.dll", "SysAllocStringLen"),
        ];
        assert_eq!(expected.len(), 16);

        for &(dll, sym) in expected {
            let res = classify_import(
                dll,
                &ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                },
            );
            assert_eq!(res, ImportResolution::HleImplemented, "{dll}!{sym}");
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup_win64_os_export for {dll}!{sym}"
            );
        }

        // Verify all Godot 4.8 imports for dwmapi/shell32/shlwapi and non-errorinfo oleaut32 resolve.
        for &(dll, sym) in &[
            ("dwmapi.dll", "DwmGetWindowAttribute"),
            ("dwmapi.dll", "DwmSetWindowAttribute"),
            ("shell32.dll", "CommandLineToArgvW"),
            ("shell32.dll", "DragQueryFileW"),
            ("shell32.dll", "SHGetFolderPathW"),
            ("shell32.dll", "SHGetKnownFolderPath"),
            ("shell32.dll", "ShellExecuteW"),
            ("oleaut32.dll", "SysAllocString"),
            ("oleaut32.dll", "SysFreeString"),
            ("oleaut32.dll", "SysStringLen"),
            ("oleaut32.dll", "VariantInit"),
            ("oleaut32.dll", "VariantClear"),
        ] {
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "existing export missing for {dll}!{sym}"
            );
        }

        // Ensure godot_batch5 leaves GetErrorInfo/SetErrorInfo to Entry #78 (bgfx_wgpu_100).
        assert!(lookup_export("oleaut32.dll", "GetErrorInfo").is_none());
        assert!(lookup_export("oleaut32.dll", "SetErrorInfo").is_none());
        assert!(lookup_win64_os_export("oleaut32.dll", "GetErrorInfo").is_some());
        assert!(lookup_win64_os_export("oleaut32.dll", "SetErrorInfo").is_some());
    }

    #[test]
    fn dwm_blur_behind_drag_accept_notify_app_id_and_tray_icons() {
        let f_blur: abi_fn!(fn(*mut c_void, *const DwmBlurBehind) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dwmapi.dll", "DwmEnableBlurBehindWindow").unwrap() as usize,
            )
        };
        let f_drag: abi_fn!(fn(*mut c_void, i32)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "DragAcceptFiles").unwrap() as usize,
            )
        };
        let f_change: abi_fn!(fn(i32, u32, *const c_void, *const c_void)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "SHChangeNotify").unwrap() as usize,
            )
        };
        let f_app_id: abi_fn!(fn(*const u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "SetCurrentProcessExplicitAppUserModelID")
                    .unwrap() as usize,
            )
        };
        let f_notify: abi_fn!(fn(u32, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "Shell_NotifyIconW").unwrap() as usize,
            )
        };
        let f_rect: abi_fn!(fn(*const NotifyIconIdentifier, *mut [i32; 4]) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "Shell_NotifyIconGetRect").unwrap() as usize,
            )
        };

        let hwnd = 0x0001_2222usize as *mut c_void;
        let hrgn = 0x0004_3333usize as *mut c_void;
        let st = &default_os_ext().godot_batch5;

        unsafe {
            assert_eq!(f_blur(ptr::null_mut(), ptr::null()), E_HANDLE);
            let bad_bb = DwmBlurBehind {
                dw_flags: 0x80,
                f_enable: 1,
                h_rgn_blur: ptr::null_mut(),
                f_transition_on_maximized: 0,
            };
            assert_eq!(f_blur(hwnd, &bad_bb), E_INVALIDARG);

            let bb1 = DwmBlurBehind {
                dw_flags: DWM_BB_ENABLE | DWM_BB_BLURREGION,
                f_enable: 1,
                h_rgn_blur: hrgn,
                f_transition_on_maximized: 0,
            };
            assert_eq!(f_blur(hwnd, &bb1), S_OK);
            let rec1 = st.blur_behind_state(hwnd as usize as u64).unwrap();
            assert!(rec1.enabled);
            assert_eq!(rec1.h_rgn_blur, hrgn as usize);
            assert!(!rec1.transition_on_maximized);

            // Partial flag update preserves prior region.
            let bb2 = DwmBlurBehind {
                dw_flags: DWM_BB_TRANSITIONONMAXIMIZED,
                f_enable: 0,
                h_rgn_blur: ptr::null_mut(),
                f_transition_on_maximized: 1,
            };
            assert_eq!(f_blur(hwnd, &bb2), S_OK);
            let rec2 = st.blur_behind_state(hwnd as usize as u64).unwrap();
            assert!(rec2.enabled);
            assert_eq!(rec2.h_rgn_blur, hrgn as usize);
            assert!(rec2.transition_on_maximized);

            f_drag(ptr::null_mut(), 1);
            assert_eq!(st.last_error(), ERROR_INVALID_WINDOW_HANDLE);
            f_drag(hwnd, 1);
            assert!(st.is_drag_accepted(hwnd as usize as u64));
            f_drag(hwnd, 0);
            assert!(!st.is_drag_accepted(hwnd as usize as u64));

            let p1 = wide_z("T:\\assets\\scene.tscn");
            f_change(0x0000_1000, SHCNF_PATHW, p1.as_ptr().cast(), ptr::null());
            f_change(0x0800_0000, 0x0000, 1usize as *const c_void, ptr::null());
            let events = st.change_notifications();
            assert!(events.iter().any(|e| {
                e.item1 == ShellChangeItem::Path("T:\\assets\\scene.tscn".to_owned())
            }));
            assert!(events.iter().any(|e| e.item1 == ShellChangeItem::Raw(1)));

            assert_eq!(f_app_id(ptr::null()), E_INVALIDARG);
            let too_long = wide_z(&"a".repeat(129));
            assert_eq!(f_app_id(too_long.as_ptr()), E_INVALIDARG);
            let app = wide_z("org.godotengine.Godot4");
            assert_eq!(f_app_id(app.as_ptr()), S_OK);
            assert_eq!(
                st.app_user_model_id().as_deref(),
                Some("org.godotengine.Godot4")
            );

            // Shell_NotifyIconW + Shell_NotifyIconGetRect lifecycle.
            let mut nid = [0u8; 976];
            nid[0..4].copy_from_slice(&976u32.to_le_bytes());
            nid[8..16].copy_from_slice(&(hwnd as usize as u64).to_le_bytes());
            nid[16..20].copy_from_slice(&7u32.to_le_bytes());
            nid[20..24].copy_from_slice(&(NIF_MESSAGE | NIF_TIP | NIF_ICON).to_le_bytes());
            nid[24..28].copy_from_slice(&0x8001u32.to_le_bytes());
            nid[32..40].copy_from_slice(&0x5555u64.to_le_bytes());
            let tip = wide_z("Godot Tray");
            ptr::copy_nonoverlapping(
                tip.as_ptr().cast::<u8>(),
                nid.as_mut_ptr().add(40),
                tip.len() * 2,
            );

            let ident = NotifyIconIdentifier {
                cb_size: std::mem::size_of::<NotifyIconIdentifier>() as u32,
                hwnd,
                u_id: 7,
                guid_item: Guid::new(0, 0, 0, [0; 8]),
            };
            let mut rect = [0i32; 4];
            assert_eq!(f_rect(&ident, &mut rect), E_FAIL);

            assert_eq!(f_notify(NIM_ADD, nid.as_ptr().cast()), 1);
            assert_eq!(f_notify(NIM_ADD, nid.as_ptr().cast()), 0);
            assert_eq!(f_notify(NIM_MODIFY, nid.as_ptr().cast()), 1);
            nid[816..820].copy_from_slice(&4u32.to_le_bytes());
            assert_eq!(f_notify(NIM_SETVERSION, nid.as_ptr().cast()), 1);
            assert_eq!(f_notify(NIM_SETFOCUS, nid.as_ptr().cast()), 1);
            assert_eq!(f_rect(&ident, &mut rect), S_OK);
            assert_eq!(rect, [1800, 1040, 1824, 1064]);
            assert_eq!(f_notify(NIM_DELETE, nid.as_ptr().cast()), 1);
            assert_eq!(f_notify(NIM_DELETE, nid.as_ptr().cast()), 0);
            assert_eq!(f_rect(&ident, &mut rect), E_FAIL);
        }
    }

    #[test]
    fn sh_create_item_property_store_and_sh_file_operation_sandbox() {
        let dir = unique_temp_dir("vfs");
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("sub").join("alpha.txt"), b"hello-batch5").unwrap();

        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x7000_0000))));
        vfs.mount_root("T:\\", &dir).unwrap();

        let ctx = Win64OsExtContext::new();
        ctx.attach_vfs(Arc::clone(&vfs));

        let item_path = wide_z("T:\\sub\\alpha.txt");
        let missing_path = wide_z("T:\\sub\\missing.txt");
        let escape_path = wide_z("T:\\..\\outside.txt");
        let unc_path = wide_z("\\\\server\\share\\file.txt");

        let mut item_ptr: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                ctx.godot_batch5.sh_create_item_from_parsing_name(
                    escape_path.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut item_ptr,
                    &ctx.shell,
                ),
                HRESULT_FILE_NOT_FOUND
            );
            assert_eq!(
                ctx.godot_batch5.sh_create_item_from_parsing_name(
                    unc_path.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut item_ptr,
                    &ctx.shell,
                ),
                HRESULT_FILE_NOT_FOUND
            );
            assert_eq!(
                ctx.godot_batch5.sh_create_item_from_parsing_name(
                    missing_path.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut item_ptr,
                    &ctx.shell,
                ),
                HRESULT_FILE_NOT_FOUND
            );
            assert_eq!(
                ctx.godot_batch5.sh_create_item_from_parsing_name(
                    item_path.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut item_ptr,
                    &ctx.shell,
                ),
                S_OK
            );
            assert!(!item_ptr.is_null());
            assert_eq!(ctx.godot_batch5.live_com_object_count(), 1);

            let com_obj = item_ptr.cast::<Batch5ComObject>();
            let vtbl = (*com_obj).lp_vtbl;
            let f_get_name: abi_fn!(fn(*mut c_void, u32, *mut *mut u16) -> i32) =
                std::mem::transmute(*vtbl.add(5) as usize);
            let f_get_attrs: abi_fn!(fn(*mut c_void, u32, *mut u32) -> i32) =
                std::mem::transmute(*vtbl.add(6) as usize);
            let f_get_parent: abi_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) =
                std::mem::transmute(*vtbl.add(4) as usize);

            let mut disp_ptr: *mut u16 = ptr::null_mut();
            assert_eq!(
                f_get_name(item_ptr, SIGDN_NORMALDISPLAY, &mut disp_ptr),
                S_OK
            );
            assert_eq!(
                read_wstr_bounded(disp_ptr, 64).as_deref(),
                Some("alpha.txt")
            );
            ctx.com.task_mem_free(disp_ptr.cast(), None);

            assert_eq!(f_get_name(item_ptr, 0x8005_8000, &mut disp_ptr), S_OK);
            assert_eq!(
                read_wstr_bounded(disp_ptr, 128).as_deref(),
                Some("T:\\sub\\alpha.txt")
            );
            ctx.com.task_mem_free(disp_ptr.cast(), None);

            let mut attrs = 0u32;
            assert_eq!(
                f_get_attrs(item_ptr, SFGAO_FILESYSTEM | SFGAO_FOLDER, &mut attrs),
                S_FALSE
            );
            assert_eq!(attrs, SFGAO_FILESYSTEM);

            let mut parent_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(f_get_parent(item_ptr, &mut parent_ptr), S_OK);
            assert_eq!(ctx.godot_batch5.live_com_object_count(), 2);
            invoke_guest_release(parent_ptr);
            invoke_guest_release(item_ptr);
            assert_eq!(ctx.godot_batch5.live_com_object_count(), 0);
        }

        // Virtual known folder works even without host VFS file.
        let docs_path = wide_z("C:\\Users\\AnotherLayer\\Documents");
        let mut docs_item: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                ctx.godot_batch5.sh_create_item_from_parsing_name(
                    docs_path.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM2,
                    &mut docs_item,
                    &ctx.shell,
                ),
                S_OK
            );
            invoke_guest_release(docs_item);
            assert_eq!(ctx.godot_batch5.live_com_object_count(), 0);
        }

        // SHGetPropertyStoreForWindow COM roundtrip via QISearch compatibility.
        let hwnd = 0x0001_8888usize as *mut c_void;
        let mut store_ptr: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                ctx.godot_batch5.sh_get_property_store_for_window(
                    hwnd,
                    &IID_IPROPERTY_STORE,
                    &mut store_ptr,
                ),
                S_OK
            );
            assert_eq!(ctx.godot_batch5.live_com_object_count(), 1);
            let com_obj = store_ptr.cast::<Batch5ComObject>();
            let vtbl = (*com_obj).lp_vtbl;
            let f_count: abi_fn!(fn(*mut c_void, *mut u32) -> i32) =
                std::mem::transmute(*vtbl.add(3) as usize);
            let f_get_val: abi_fn!(fn(*mut c_void, *const PropertyKey, *mut u8) -> i32) =
                std::mem::transmute(*vtbl.add(5) as usize);
            let f_set_val: abi_fn!(fn(*mut c_void, *const PropertyKey, *const u8) -> i32) =
                std::mem::transmute(*vtbl.add(6) as usize);
            let f_commit: abi_fn!(fn(*mut c_void) -> i32) =
                std::mem::transmute(*vtbl.add(7) as usize);

            let key = PropertyKey {
                fmtid: Guid::new(
                    0x9F4C_2855,
                    0x9F79,
                    0x4B39,
                    [0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3],
                ),
                pid: 5,
            };
            let mut pv_out = [0u8; 24];
            assert_eq!(f_get_val(store_ptr, &key, pv_out.as_mut_ptr()), S_OK);
            assert_eq!(u16::from_le_bytes([pv_out[0], pv_out[1]]), VT_EMPTY);

            let val_w = wide_z("GodotAppId");
            let mut pv_in = [0u8; 24];
            pv_in[0..2].copy_from_slice(&VT_LPWSTR.to_le_bytes());
            pv_in[8..16].copy_from_slice(&(val_w.as_ptr() as usize as u64).to_le_bytes());
            assert_eq!(f_set_val(store_ptr, &key, pv_in.as_ptr()), S_OK);
            assert_eq!(f_commit(store_ptr), S_OK);

            let mut cnt = 0u32;
            assert_eq!(f_count(store_ptr, &mut cnt), S_OK);
            assert_eq!(cnt, 1);

            assert_eq!(f_get_val(store_ptr, &key, pv_out.as_mut_ptr()), S_OK);
            assert_eq!(u16::from_le_bytes([pv_out[0], pv_out[1]]), VT_LPWSTR);
            let got_w = usize::from_le_bytes(pv_out[8..16].try_into().unwrap()) as *const u16;
            assert_eq!(read_wstr_bounded(got_w, 64).as_deref(), Some("GodotAppId"));
            ctx.com.task_mem_free(got_w.cast_mut().cast(), None);

            invoke_guest_release(store_ptr);
            assert_eq!(ctx.godot_batch5.live_com_object_count(), 0);
        }

        // SHFileOperationW copy -> rename -> delete strictly within VFS sandbox.
        let copy_from = double_wide_z(&["T:\\sub\\alpha.txt"]);
        let copy_to = double_wide_z(&["T:\\sub\\beta.txt"]);
        let mut op_copy = ShFileOpStructW {
            hwnd: ptr::null_mut(),
            w_func: FO_COPY,
            p_from: copy_from.as_ptr(),
            p_to: copy_to.as_ptr(),
            f_flags: 0,
            f_any_operations_aborted: 1,
            h_name_mappings: ptr::null_mut(),
            lpsz_progress_title: ptr::null(),
        };
        unsafe {
            assert_eq!(ctx.godot_batch5.sh_file_operation_w(&mut op_copy), 0);
            assert_eq!(op_copy.f_any_operations_aborted, 0);
        }
        assert_eq!(
            fs::read(dir.join("sub").join("beta.txt")).unwrap(),
            b"hello-batch5"
        );

        let ren_to = double_wide_z(&["T:\\sub\\gamma.txt"]);
        let mut op_ren = ShFileOpStructW {
            hwnd: ptr::null_mut(),
            w_func: FO_RENAME,
            p_from: copy_to.as_ptr(),
            p_to: ren_to.as_ptr(),
            f_flags: 0,
            f_any_operations_aborted: 0,
            h_name_mappings: ptr::null_mut(),
            lpsz_progress_title: ptr::null(),
        };
        unsafe { assert_eq!(ctx.godot_batch5.sh_file_operation_w(&mut op_ren), 0) };
        assert!(!dir.join("sub").join("beta.txt").exists());
        assert!(dir.join("sub").join("gamma.txt").exists());

        let mut op_del = ShFileOpStructW {
            hwnd: ptr::null_mut(),
            w_func: FO_DELETE,
            p_from: ren_to.as_ptr(),
            p_to: ptr::null(),
            f_flags: FOF_ALLOWUNDO,
            f_any_operations_aborted: 0,
            h_name_mappings: ptr::null_mut(),
            lpsz_progress_title: ptr::null(),
        };
        unsafe { assert_eq!(ctx.godot_batch5.sh_file_operation_w(&mut op_del), 0) };
        assert!(!dir.join("sub").join("gamma.txt").exists());

        // Sandbox escape attempt rejected cleanly.
        let esc_from = double_wide_z(&["T:\\..\\outside.txt"]);
        let mut op_esc = ShFileOpStructW {
            hwnd: ptr::null_mut(),
            w_func: FO_DELETE,
            p_from: esc_from.as_ptr(),
            p_to: ptr::null(),
            f_flags: 0,
            f_any_operations_aborted: 0,
            h_name_mappings: ptr::null_mut(),
            lpsz_progress_title: ptr::null(),
        };
        unsafe {
            assert_ne!(ctx.godot_batch5.sh_file_operation_w(&mut op_esc), 0);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shlwapi_assoc_qisearch_indirect_string_and_shstrdup() {
        let f_assoc: abi_fn!(fn(u32, i32, *const u8, *const u8, *mut u8, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shlwapi.dll", "AssocQueryStringA").unwrap() as usize,
            )
        };
        let f_qi: abi_fn!(fn(*mut c_void, *const QiTab, *const Guid, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("shlwapi.dll", "QISearch").unwrap() as usize)
        };
        let f_indirect: abi_fn!(fn(*const u16, *mut u16, u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shlwapi.dll", "SHLoadIndirectString").unwrap() as usize,
            )
        };
        let f_strdup: abi_fn!(fn(*const u16, *mut *mut u16) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("shlwapi.dll", "SHStrDupW").unwrap() as usize)
        };

        unsafe {
            // AssocQueryStringA: query length -> small buffer -> exact copy -> missing ext.
            let mut len = 0u32;
            assert_eq!(
                f_assoc(
                    0,
                    ASSOCSTR_EXECUTABLE,
                    c".txt".as_ptr().cast(),
                    c"open".as_ptr().cast(),
                    ptr::null_mut(),
                    &mut len,
                ),
                S_FALSE
            );
            assert!(len > 10);
            let mut tiny = [0u8; 4];
            let mut tiny_len = 4u32;
            assert_eq!(
                f_assoc(
                    0,
                    ASSOCSTR_EXECUTABLE,
                    c".txt".as_ptr().cast(),
                    ptr::null(),
                    tiny.as_mut_ptr(),
                    &mut tiny_len,
                ),
                E_POINTER
            );
            assert_eq!(tiny_len, len);

            let mut out = vec![0u8; len as usize];
            let mut out_len = len;
            assert_eq!(
                f_assoc(
                    0,
                    ASSOCSTR_EXECUTABLE,
                    c".txt".as_ptr().cast(),
                    ptr::null(),
                    out.as_mut_ptr(),
                    &mut out_len,
                ),
                S_OK
            );
            assert_eq!(
                read_cstr_bounded(out.as_ptr(), out.len()).as_deref(),
                Some("C:\\Windows\\System32\\notepad.exe")
            );
            assert_eq!(
                f_assoc(
                    0,
                    ASSOCSTR_EXECUTABLE,
                    c".nonexistent_ext".as_ptr().cast(),
                    ptr::null(),
                    out.as_mut_ptr(),
                    &mut out_len,
                ),
                HRESULT_NO_ASSOCIATION
            );

            // QISearch with multi-interface table + IID_IUnknown fallback + AddRef verification.
            let ctx = default_os_ext();
            let mut raw_item: *mut c_void = ptr::null_mut();
            let docs = wide_z("C:\\Users\\AnotherLayer\\Documents");
            assert_eq!(
                ctx.godot_batch5.sh_create_item_from_parsing_name(
                    docs.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut raw_item,
                    &ctx.shell,
                ),
                S_OK
            );
            let qit = [
                QiTab {
                    piid: &IID_ISHELL_ITEM,
                    dw_offset: 0,
                },
                QiTab {
                    piid: ptr::null(),
                    dw_offset: 0,
                },
            ];
            let mut qi_out: *mut c_void = ptr::null_mut();
            assert_eq!(
                f_qi(raw_item, qit.as_ptr(), &IID_ISHELL_ITEM, &mut qi_out),
                S_OK
            );
            assert_eq!(qi_out, raw_item);
            let mut unk_out: *mut c_void = ptr::null_mut();
            assert_eq!(
                f_qi(raw_item, qit.as_ptr(), &IID_IUNKNOWN, &mut unk_out),
                S_OK
            );
            assert_eq!(unk_out, raw_item);
            let mut miss_out: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                f_qi(raw_item, qit.as_ptr(), &IID_IPROPERTY_STORE, &mut miss_out),
                E_NOINTERFACE
            );
            assert!(miss_out.is_null());
            // Refcount was bumped twice by QISearch (1 + 2 = 3 releases to zero).
            assert_eq!(invoke_guest_vtable_slot_u32(raw_item, 2), Some(2));
            assert_eq!(invoke_guest_vtable_slot_u32(raw_item, 2), Some(1));
            assert_eq!(invoke_guest_vtable_slot_u32(raw_item, 2), Some(0));

            // SHLoadIndirectString: direct copy, truncation, known @resource, missing @resource.
            let direct = wide_z("DirectLabel");
            let mut wbuf = [0u16; 32];
            assert_eq!(
                f_indirect(direct.as_ptr(), wbuf.as_mut_ptr(), 32, ptr::null_mut()),
                S_OK
            );
            assert_eq!(
                read_wstr_bounded(wbuf.as_ptr(), 32).as_deref(),
                Some("DirectLabel")
            );

            let mut small = [0u16; 7];
            assert_eq!(
                f_indirect(direct.as_ptr(), small.as_mut_ptr(), 7, ptr::null_mut()),
                STRSAFE_E_INSUFFICIENT_BUFFER
            );
            assert_eq!(
                read_wstr_bounded(small.as_ptr(), 7).as_deref(),
                Some("Direct")
            );

            let res_us = wide_z("@%SystemRoot%\\system32\\input.dll,-5000");
            assert_eq!(
                f_indirect(res_us.as_ptr(), wbuf.as_mut_ptr(), 32, ptr::null_mut()),
                S_OK
            );
            assert_eq!(read_wstr_bounded(wbuf.as_ptr(), 32).as_deref(), Some("US"));

            let res_missing = wide_z("@unknown.dll,-999");
            assert_eq!(
                f_indirect(res_missing.as_ptr(), wbuf.as_mut_ptr(), 32, ptr::null_mut()),
                HRESULT_FILE_NOT_FOUND
            );

            // SHStrDupW + CoTaskMemFree roundtrip (verified per-pointer so parallel tests do not interfere).
            let src_dup = wide_z("DupedString_48");
            let mut dup_out: *mut u16 = ptr::null_mut();
            assert_eq!(f_strdup(src_dup.as_ptr(), &mut dup_out), S_OK);
            assert!(!dup_out.is_null());
            assert_ne!(dup_out, src_dup.as_ptr().cast_mut());
            assert!(ctx.com.is_tracked_ptr(dup_out.cast()));
            assert_eq!(
                read_wstr_bounded(dup_out, 64).as_deref(),
                Some("DupedString_48")
            );
            ctx.com.task_mem_free(dup_out.cast(), None);
            assert!(!ctx.com.is_tracked_ptr(dup_out.cast()));
        }
    }

    #[test]
    fn oleaut32_sys_alloc_string_len_and_safe_array_vector_put_element() {
        let f_alloc_len: abi_fn!(fn(*const u16, u32) -> *mut u16) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SysAllocStringLen").unwrap() as usize,
            )
        };
        let f_str_len: abi_fn!(fn(*const u16) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SysStringLen").unwrap() as usize,
            )
        };
        let f_free_str: abi_fn!(fn(*mut u16)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SysFreeString").unwrap() as usize,
            )
        };
        let f_sa_vec: abi_fn!(fn(u16, i32, u32) -> *mut SafeArray) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SafeArrayCreateVector").unwrap() as usize,
            )
        };
        let f_sa_put: abi_fn!(fn(*mut SafeArray, *const i32, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "SafeArrayPutElement").unwrap() as usize,
            )
        };

        let ctx = default_os_ext();

        unsafe {
            // SysAllocStringLen: null buffer, zero length, embedded NUL preservation, prefix check.
            let b_zero = f_alloc_len(ptr::null(), 0);
            assert!(!b_zero.is_null());
            assert_eq!(f_str_len(b_zero), 0);
            f_free_str(b_zero);

            let b_null_5 = f_alloc_len(ptr::null(), 5);
            assert!(!b_null_5.is_null());
            assert_eq!(f_str_len(b_null_5), 5);
            assert_eq!(std::slice::from_raw_parts(b_null_5, 6), &[0u16; 6]);
            f_free_str(b_null_5);

            let embedded: [u16; 5] = [b'A' as u16, 0, b'B' as u16, b'C' as u16, b'Z' as u16];
            let b_emb = f_alloc_len(embedded.as_ptr(), 4);
            assert_eq!(f_str_len(b_emb), 4);
            assert_eq!(ptr::read_unaligned(b_emb.cast::<u32>().sub(1)), 8);
            assert_eq!(
                std::slice::from_raw_parts(b_emb, 5),
                &[b'A' as u16, 0, b'B' as u16, b'C' as u16, 0]
            );
            f_free_str(b_emb);

            // SafeArrayCreateVector + SafeArrayPutElement for VT_I4 with non-zero lower bound.
            let sa_i4 = f_sa_vec(VT_I4, -2, 3);
            assert!(!sa_i4.is_null());
            assert!(ctx.godot_batch5.is_tracked_safe_array(sa_i4));
            assert_eq!((*sa_i4).c_dims, 1);
            assert_eq!((*sa_i4).cb_elements, 4);
            assert_eq!(
                (*sa_i4).rgsabound[0],
                SafeArrayBound {
                    c_elements: 3,
                    l_lbound: -2
                }
            );
            assert_eq!(
                ptr::read_unaligned((sa_i4 as *const u8).sub(4).cast::<u32>()),
                u32::from(VT_I4)
            );

            let mut idx = -2i32;
            let val0 = 111i32;
            assert_eq!(f_sa_put(sa_i4, &idx, (&raw const val0).cast()), S_OK);
            idx = 0;
            let val2 = 333i32;
            assert_eq!(f_sa_put(sa_i4, &idx, (&raw const val2).cast()), S_OK);
            idx = 1;
            assert_eq!(
                f_sa_put(sa_i4, &idx, (&raw const val2).cast()),
                DISP_E_BADINDEX
            );
            idx = -3;
            assert_eq!(
                f_sa_put(sa_i4, &idx, (&raw const val2).cast()),
                DISP_E_BADINDEX
            );

            let i4_slice = std::slice::from_raw_parts((*sa_i4).pv_data.cast::<i32>(), 3);
            assert_eq!(i4_slice, &[111, 0, 333]);
            assert_eq!(
                ctx.godot_batch5
                    .safe_array_destroy(&ctx.com, &ctx.engine_ui, sa_i4),
                S_OK
            );
            assert!(!ctx.godot_batch5.is_tracked_safe_array(sa_i4));

            // SafeArrayCreateVector + SafeArrayPutElement for VT_BSTR (pv IS BSTR, duplicated & freed).
            let sa_bstr = f_sa_vec(VT_BSTR, 0, 2);
            assert!(!sa_bstr.is_null());
            let src_b1 = f_alloc_len(wide_z("NodeOne").as_ptr(), 7);
            let src_b2 = f_alloc_len(wide_z("NodeTwo").as_ptr(), 7);
            let i0 = 0i32;
            let i1 = 1i32;
            assert_eq!(f_sa_put(sa_bstr, &i0, src_b1.cast()), S_OK);
            assert_eq!(f_sa_put(sa_bstr, &i0, src_b2.cast()), S_OK);
            assert_eq!(f_sa_put(sa_bstr, &i1, ptr::null()), S_OK);
            f_free_str(src_b1);
            f_free_str(src_b2);
            let stored0 = ptr::read_unaligned((*sa_bstr).pv_data.cast::<*const u16>());
            assert_eq!(read_wstr_bounded(stored0, 32).as_deref(), Some("NodeTwo"));
            assert_eq!(f_str_len(stored0), 7);
            assert_eq!(
                ctx.godot_batch5
                    .safe_array_destroy(&ctx.com, &ctx.engine_ui, sa_bstr),
                S_OK
            );
            assert!(!ctx.godot_batch5.is_tracked_safe_array(sa_bstr));

            // SafeArrayCreateVector + SafeArrayPutElement for VT_UNKNOWN (AddRef on put, Release on destroy).
            // Run on an isolated Win64OsExtContext so live_com_object_count and active_alloc_count are deterministic.
            let iso = Win64OsExtContext::new();
            let sa_unk = iso.godot_batch5.safe_array_create_vector(VT_UNKNOWN, 0, 1);
            assert!(!sa_unk.is_null());
            let mut item_ptr: *mut c_void = ptr::null_mut();
            let docs = wide_z("C:\\Users\\AnotherLayer\\Documents");
            assert_eq!(
                iso.godot_batch5.sh_create_item_from_parsing_name(
                    docs.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut item_ptr,
                    &iso.shell,
                ),
                S_OK
            );
            assert_eq!(iso.godot_batch5.live_com_object_count(), 1);
            assert_eq!(
                iso.godot_batch5.safe_array_put_element(
                    &iso.com,
                    &iso.engine_ui,
                    sa_unk,
                    &i0,
                    item_ptr
                ),
                S_OK
            );
            // Release caller's own ref; SafeArray still holds 1 ref via AddRef.
            invoke_guest_release(item_ptr);
            assert_eq!(iso.godot_batch5.live_com_object_count(), 1);
            assert_eq!(
                iso.godot_batch5
                    .safe_array_destroy(&iso.com, &iso.engine_ui, sa_unk),
                S_OK
            );
            assert_eq!(iso.godot_batch5.live_com_object_count(), 0);
            assert_eq!(iso.godot_batch5.safe_array_count(), 0);
            assert_eq!(iso.com.active_alloc_count(), 0);

            // Invalid/empty SafeArray edge cases.
            assert!(f_sa_vec(VT_EMPTY, 0, 4).is_null());
            let sa_zero = f_sa_vec(VT_R8, 0, 0);
            assert!(!sa_zero.is_null());
            let d = 1.5f64;
            assert_eq!(
                f_sa_put(sa_zero, &i0, (&raw const d).cast()),
                DISP_E_BADINDEX
            );
            assert_eq!(
                ctx.godot_batch5
                    .safe_array_destroy(&ctx.com, &ctx.engine_ui, sa_zero),
                S_OK
            );

            // SafeArrayCreateVector + SafeArrayPutElement for VT_VARIANT (VT_BSTR + VT_R8) & VariantClear interop.
            let sa_var = iso.godot_batch5.safe_array_create_vector(VT_VARIANT, 0, 2);
            assert!(!sa_var.is_null());
            let b_var = iso.godot_batch5.sys_alloc_string_len(
                &iso.com,
                &iso.engine_ui,
                wide_z("VarBstr").as_ptr(),
                7,
            );
            let mut var_bstr = [0u8; 24];
            var_bstr[0..2].copy_from_slice(&VT_BSTR.to_le_bytes());
            var_bstr[8..16].copy_from_slice(&(b_var as usize as u64).to_le_bytes());
            assert_eq!(
                iso.godot_batch5.safe_array_put_element(
                    &iso.com,
                    &iso.engine_ui,
                    sa_var,
                    &i0,
                    var_bstr.as_ptr().cast()
                ),
                S_OK
            );
            assert_eq!(
                iso.engine_ui
                    .variant_clear(&iso.com, var_bstr.as_mut_ptr().cast()),
                S_OK
            );

            let mut var_r8 = [0u8; 24];
            var_r8[0..2].copy_from_slice(&VT_R8.to_le_bytes());
            var_r8[8..16].copy_from_slice(&42.25f64.to_le_bytes());
            assert_eq!(
                iso.godot_batch5.safe_array_put_element(
                    &iso.com,
                    &iso.engine_ui,
                    sa_var,
                    &i1,
                    var_r8.as_ptr().cast()
                ),
                S_OK
            );
            assert_eq!(
                iso.godot_batch5
                    .safe_array_destroy(&iso.com, &iso.engine_ui, sa_var),
                S_OK
            );
            assert_eq!(iso.com.active_alloc_count(), 0);
            assert_eq!(iso.godot_batch5.safe_array_count(), 0);

            // Also verify ABI VariantClear clears SysAllocStringLen BSTR on default_os_ext.
            let f_var_clear: abi_fn!(fn(*mut c_void) -> i32) = std::mem::transmute(
                lookup_win64_os_export("oleaut32.dll", "VariantClear").unwrap() as usize,
            );
            let b_abi = f_alloc_len(wide_z("AbiClear").as_ptr(), 8);
            let mut var_abi = [0u8; 24];
            var_abi[0..2].copy_from_slice(&VT_BSTR.to_le_bytes());
            var_abi[8..16].copy_from_slice(&(b_abi as usize as u64).to_le_bytes());
            assert_eq!(f_var_clear(var_abi.as_mut_ptr().cast()), S_OK);
            assert_eq!(u16::from_le_bytes([var_abi[0], var_abi[1]]), VT_EMPTY);
        }
    }

    #[test]
    fn qi_search_offset_adjustment_notify_guid_and_move_dir_sandbox() {
        #[repr(C)]
        struct DualComObj {
            vtbl_primary: *const *const c_void,
            vtbl_secondary: *const *const c_void,
            ref_count: AtomicU32,
        }
        unsafe fn dual_add_ref_primary_impl(this: *mut c_void) -> u32 {
            let obj = &*(this.cast::<DualComObj>());
            obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
        }
        unsafe fn dual_add_ref_secondary_impl(this: *mut c_void) -> u32 {
            let base = (this as *mut u8)
                .sub(std::mem::size_of::<*const c_void>())
                .cast::<DualComObj>();
            (*base).ref_count.fetch_add(1, Ordering::Relaxed) + 1
        }
        b5_com_fn!(dual_add_ref_primary(this: *mut c_void) -> u32 => dual_add_ref_primary_impl);
        b5_com_fn!(dual_add_ref_secondary(this: *mut c_void) -> u32 => dual_add_ref_secondary_impl);
        static VTBL_A: SyncVtbl<3> = SyncVtbl([
            ptr::null(),
            dual_add_ref_primary as *const c_void,
            ptr::null(),
        ]);
        static VTBL_B: SyncVtbl<3> = SyncVtbl([
            ptr::null(),
            dual_add_ref_secondary as *const c_void,
            ptr::null(),
        ]);

        let mut dual = DualComObj {
            vtbl_primary: VTBL_A.0.as_ptr(),
            vtbl_secondary: VTBL_B.0.as_ptr(),
            ref_count: AtomicU32::new(1),
        };
        let qit = [
            QiTab {
                piid: &IID_ISHELL_ITEM,
                dw_offset: 0,
            },
            QiTab {
                piid: &IID_IPROPERTY_STORE,
                dw_offset: std::mem::size_of::<*const c_void>() as u32,
            },
            QiTab {
                piid: ptr::null(),
                dw_offset: 0,
            },
        ];
        let ctx = Win64OsExtContext::new();
        let mut out_secondary: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                ctx.godot_batch5.qi_search(
                    (&raw mut dual).cast(),
                    qit.as_ptr(),
                    &IID_IPROPERTY_STORE,
                    &mut out_secondary,
                ),
                S_OK
            );
            assert_eq!(
                out_secondary as usize,
                (&raw mut dual as usize) + std::mem::size_of::<*const c_void>()
            );
            assert_eq!(dual.ref_count.load(Ordering::Relaxed), 2);
        }

        // NotifyIcon NIF_GUID + Shell_NotifyIconGetRect by GUID.
        let icon_guid = Guid::new(0x1122_3344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
        let mut nid = [0u8; 976];
        nid[0..4].copy_from_slice(&976u32.to_le_bytes());
        nid[20..24].copy_from_slice(&NIF_GUID.to_le_bytes());
        nid[952..968].copy_from_slice(&guid_to_bytes(&icon_guid));
        let ident = NotifyIconIdentifier {
            cb_size: std::mem::size_of::<NotifyIconIdentifier>() as u32,
            hwnd: ptr::null_mut(),
            u_id: 0,
            guid_item: icon_guid,
        };
        let mut rect = [0i32; 4];
        unsafe {
            assert_eq!(
                ctx.godot_batch5
                    .shell_notify_icon_w(NIM_ADD, nid.as_ptr().cast()),
                1
            );
            assert_eq!(ctx.godot_batch5.notify_icon_count(), 1);
            assert_eq!(
                ctx.godot_batch5
                    .shell_notify_icon_get_rect(&ident, &mut rect),
                S_OK
            );
            assert_eq!(rect, [1800, 1040, 1824, 1064]);
            assert_eq!(
                ctx.godot_batch5
                    .shell_notify_icon_w(NIM_DELETE, nid.as_ptr().cast()),
                1
            );
            assert_eq!(ctx.godot_batch5.notify_icon_count(), 0);
        }

        // Custom AssocQueryStringA & SHLoadIndirectString + FO_MOVE / recursive FO_DELETE.
        ctx.godot_batch5
            .register_assoc_entry(".tscn", ASSOCSTR_FRIENDLYDOCNAME, "Godot Scene");
        ctx.godot_batch5
            .register_indirect_string("@custom.dll,-42", "CustomLabel");
        let mut abuf = [0u8; 32];
        let mut alen = 32u32;
        let mut wbuf = [0u16; 32];
        unsafe {
            assert_eq!(
                ctx.godot_batch5.assoc_query_string_a(
                    0,
                    ASSOCSTR_FRIENDLYDOCNAME,
                    c".tscn".as_ptr().cast(),
                    ptr::null(),
                    abuf.as_mut_ptr(),
                    &mut alen,
                ),
                S_OK
            );
            assert_eq!(
                read_cstr_bounded(abuf.as_ptr(), 32).as_deref(),
                Some("Godot Scene")
            );
            assert_eq!(
                ctx.godot_batch5.sh_load_indirect_string(
                    wide_z("@custom.dll,-42").as_ptr(),
                    wbuf.as_mut_ptr(),
                    32,
                    ptr::null_mut(),
                ),
                S_OK
            );
            assert_eq!(
                read_wstr_bounded(wbuf.as_ptr(), 32).as_deref(),
                Some("CustomLabel")
            );
        }

        let dir = unique_temp_dir("move_del");
        fs::create_dir_all(dir.join("src_dir").join("nested")).unwrap();
        fs::write(dir.join("src_dir").join("nested").join("f.txt"), b"123").unwrap();
        let vfs = Arc::new(VfsRouter::new(Arc::new(AtomicU64::new(0x7100_0000))));
        vfs.mount_root("T:\\", &dir).unwrap();
        ctx.attach_vfs(vfs);

        let from_mv = double_wide_z(&["T:\\src_dir"]);
        let to_mv = double_wide_z(&["T:\\dst_dir"]);
        let mut op_mv = ShFileOpStructW {
            hwnd: ptr::null_mut(),
            w_func: FO_MOVE,
            p_from: from_mv.as_ptr(),
            p_to: to_mv.as_ptr(),
            f_flags: 0,
            f_any_operations_aborted: 0,
            h_name_mappings: ptr::null_mut(),
            lpsz_progress_title: ptr::null(),
        };
        unsafe { assert_eq!(ctx.godot_batch5.sh_file_operation_w(&mut op_mv), 0) };
        assert!(!dir.join("src_dir").exists());
        assert!(dir.join("dst_dir").join("nested").join("f.txt").exists());

        let mut op_del = ShFileOpStructW {
            hwnd: ptr::null_mut(),
            w_func: FO_DELETE,
            p_from: to_mv.as_ptr(),
            p_to: ptr::null(),
            f_flags: 0,
            f_any_operations_aborted: 0,
            h_name_mappings: ptr::null_mut(),
            lpsz_progress_title: ptr::null(),
        };
        unsafe { assert_eq!(ctx.godot_batch5.sh_file_operation_w(&mut op_del), 0) };
        assert!(!dir.join("dst_dir").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
