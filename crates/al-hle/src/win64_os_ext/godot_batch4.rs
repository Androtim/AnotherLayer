//! Sandboxed pure-Rust Win64 HLE extensions (Batch 4) closing remaining
//! `msvcrt`/`ucrtbase`, `gdi32`, `ws2_32`, `ole32`, and `ntdll` standalone Linux gaps
//! with zero external crates and zero host network, filesystem, or shell escapes.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/crt-alphabetical-function-reference
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winsock2/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ws2tcpip/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ole2/
// Spec: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntqueryinformationfile

use super::{
    default_os_ext, read_cstr_bounded, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_INVALIDARG, NTSTATUS_INVALID_HANDLE,
    NTSTATUS_INVALID_PARAMETER, NTSTATUS_NOT_IMPLEMENTED, NTSTATUS_SUCCESS, S_OK,
};
use crate::winsock_sandbox::{
    SandboxSockAddr, WinsockSandbox, AF_INET, AF_INET6, SOCKET_ERROR, WSAEAFNOSUPPORT,
    WSAEHOSTUNREACH, WSAEINVAL, WSA_SUCCESS,
};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

macro_rules! batch4_abi_fn {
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
const GDI32_DLL: &str = "gdi32.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const OLE32_DLL: &str = "ole32.dll";
const NTDLL_DLL: &str = "ntdll.dll";

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

const WSAEFAULT: i32 = 10014;
const NI_NUMERICHOST: i32 = 0x02;
const NI_NUMERICSERV: i32 = 0x08;

const DRAGDROP_E_NOTREGISTERED: i32 = 0x8004_0100u32 as i32;
const DRAGDROP_E_ALREADYREGISTERED: i32 = 0x8004_0101u32 as i32;
const DRAGDROP_E_INVALIDHWND: i32 = 0x8004_0102u32 as i32;
const COINIT_APARTMENTTHREADED_FLAG: u32 = 0x2;

const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;

const FILE_BASIC_INFORMATION: u32 = 4;
const FILE_STANDARD_INFORMATION: u32 = 5;
const FILE_ACCESS_INFORMATION: u32 = 8;
const FILE_POSITION_INFORMATION: u32 = 14;
const FILE_MODE_INFORMATION: u32 = 16;
const FILE_ALL_INFORMATION: u32 = 18;
const FILE_END_OF_FILE_INFORMATION: u32 = 20;

const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_ARCHIVE: u32 = 0x20;

// GDI handle ranges chosen to avoid colliding with `crt_gdi_ext` (`0x0003_1000..`)
// while keeping stock handles `< 0x0003_1000` so `DeleteObject` is a safe no-op on stock handles.
const STOCK_OBJECT_HANDLE_BASE: usize = 0x0003_0100;
const GDI_BATCH4_DYNAMIC_HANDLE_BASE: usize = 0x4744_0001;
const GDI_CLR_INVALID: u32 = 0xFFFF_FFFF;
const GDI_TRANSPARENT: i32 = 1;
const GDI_OPAQUE: i32 = 2;

const BS_SOLID: u32 = 0;
const BS_NULL: u32 = 1;
const PS_SOLID: u32 = 0;
const PS_NULL: u32 = 5;

const STOCK_WHITE_BRUSH: i32 = 0;
const STOCK_LTGRAY_BRUSH: i32 = 1;
const STOCK_GRAY_BRUSH: i32 = 2;
const STOCK_DKGRAY_BRUSH: i32 = 3;
const STOCK_BLACK_BRUSH: i32 = 4;
const STOCK_NULL_BRUSH: i32 = 5;
const STOCK_WHITE_PEN: i32 = 6;
const STOCK_BLACK_PEN: i32 = 7;
const STOCK_NULL_PEN: i32 = 8;
const STOCK_OEM_FIXED_FONT: i32 = 10;
const STOCK_ANSI_FIXED_FONT: i32 = 11;
const STOCK_ANSI_VAR_FONT: i32 = 12;
const STOCK_SYSTEM_FONT: i32 = 13;
const STOCK_DEVICE_DEFAULT_FONT: i32 = 14;
const STOCK_DEFAULT_PALETTE: i32 = 15;
const STOCK_SYSTEM_FIXED_FONT: i32 = 16;
const STOCK_DEFAULT_GUI_FONT: i32 = 17;
const STOCK_DC_BRUSH: i32 = 18;
const STOCK_DC_PEN: i32 = 19;

/// Default display DPI returned by `GetDeviceCaps(LOGPIXELSX / LOGPIXELSY)`.
pub const DEFAULT_GDI_DPI: i32 = 96;
/// Default color depth returned by `GetDeviceCaps(BITSPIXEL)`.
pub const DEFAULT_GDI_BPP: i32 = 32;
/// Default horizontal resolution returned by `GetDeviceCaps(HORZRES / DESKTOPHORZRES)`.
pub const DEFAULT_GDI_WIDTH: i32 = 1920;
/// Default vertical resolution returned by `GetDeviceCaps(VERTRES / DESKTOPVERTRES)`.
pub const DEFAULT_GDI_HEIGHT: i32 = 1080;

/// Win64 `LOGFONTW` layout (92 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogFontW {
    pub lf_height: i32,
    pub lf_width: i32,
    pub lf_escapement: i32,
    pub lf_orientation: i32,
    pub lf_weight: i32,
    pub lf_italic: u8,
    pub lf_underline: u8,
    pub lf_strike_out: u8,
    pub lf_char_set: u8,
    pub lf_out_precision: u8,
    pub lf_clip_precision: u8,
    pub lf_quality: u8,
    pub lf_pitch_and_family: u8,
    pub lf_face_name: [u16; 32],
}

const _: () = assert!(std::mem::size_of::<LogFontW>() == 92);

impl Default for LogFontW {
    fn default() -> Self {
        Self {
            lf_height: -12,
            lf_width: 0,
            lf_escapement: 0,
            lf_orientation: 0,
            lf_weight: 400,
            lf_italic: 0,
            lf_underline: 0,
            lf_strike_out: 0,
            lf_char_set: 1,
            lf_out_precision: 0,
            lf_clip_precision: 0,
            lf_quality: 0,
            lf_pitch_and_family: 0,
            lf_face_name: [0; 32],
        }
    }
}

/// Win64 `LOGBRUSH` layout (16 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LogBrush {
    pub lb_style: u32,
    pub lb_color: u32,
    pub lb_hatch: usize,
}

const _: () = assert!(std::mem::size_of::<LogBrush>() == 16);

/// Win64 `LOGPEN` layout (16 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LogPen {
    pub lopn_style: u32,
    pub lopn_width: [i32; 2],
    pub lopn_color: u32,
}

const _: () = assert!(std::mem::size_of::<LogPen>() == 16);

/// Win64 `STGMEDIUM` layout (24 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StgMedium {
    pub tymed: u32,
    pub payload: *mut c_void,
    pub p_unk_for_release: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<StgMedium>() == 24);

/// Open file metadata returned to `NtQueryInformationFile`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpenFileBasicMeta {
    pub size: u64,
    pub cursor: u64,
    pub delete_on_close: bool,
    pub is_dir: bool,
    pub created_100ns: u64,
    pub accessed_100ns: u64,
    pub modified_100ns: u64,
    pub access_mask: u32,
    pub mode_flags: u32,
}

/// Runtime hooks bridging `godot_batch4` with an active `al-runtime` Linux PE64 execution.
pub struct GodotBatch4RuntimeHooks {
    pub set_errno: fn(code: i32),
    pub winsock_connect: fn(sock: u64, addr: SandboxSockAddr) -> i32,
    pub winsock_set_last_error: fn(err: i32),
    pub query_open_file_info: fn(handle: u64) -> Option<OpenFileBasicMeta>,
}

static ACTIVE_RUNTIME_HOOKS: RwLock<Option<&'static GodotBatch4RuntimeHooks>> = RwLock::new(None);

/// Installs or clears active runtime hooks for `godot_batch4`.
pub fn set_runtime_hooks(hooks: Option<&'static GodotBatch4RuntimeHooks>) {
    *ACTIVE_RUNTIME_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_hooks() -> Option<&'static GodotBatch4RuntimeHooks> {
    *ACTIVE_RUNTIME_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

thread_local! {
    static TLS_OLE_INIT_DEPTH: Cell<u32> = const { Cell::new(0) };
    static TLS_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

#[derive(Debug, Clone, Copy)]
enum GdiTrackedObject {
    Brush(LogBrush),
    Pen(LogPen),
    Font(LogFontW),
    Palette(u16),
}

#[derive(Debug, Clone, Copy)]
struct GdiDcAttributes {
    bk_mode: i32,
    text_color: u32,
    bk_color: u32,
    dc_brush_color: u32,
    dc_pen_color: u32,
    selected_brush: usize,
    selected_pen: usize,
    selected_font: usize,
    clip_rect: Option<[i32; 4]>,
    cur_x: i32,
    cur_y: i32,
}

impl Default for GdiDcAttributes {
    fn default() -> Self {
        Self {
            bk_mode: GDI_OPAQUE,
            text_color: 0,
            bk_color: 0x00FF_FFFF,
            dc_brush_color: 0x00FF_FFFF,
            dc_pen_color: 0x0000_0000,
            selected_brush: STOCK_OBJECT_HANDLE_BASE + STOCK_WHITE_BRUSH as usize,
            selected_pen: STOCK_OBJECT_HANDLE_BASE + STOCK_BLACK_PEN as usize,
            selected_font: STOCK_OBJECT_HANDLE_BASE + STOCK_SYSTEM_FONT as usize,
            clip_rect: None,
            cur_x: 0,
            cur_y: 0,
        }
    }
}

/// Thread-safe state for `godot_batch4` CRT, GDI32, Winsock2, OLE2, and NTDLL handlers.
#[derive(Debug)]
pub struct GodotBatch4State {
    last_errno: AtomicI32,
    wsa_last_error: AtomicI32,
    last_error_fallback: AtomicU32,
    standalone_winsock: WinsockSandbox,
    gdi_objects: Mutex<BTreeMap<usize, GdiTrackedObject>>,
    next_gdi_handle: AtomicUsize,
    gdi_dc_attrs: Mutex<BTreeMap<usize, GdiDcAttributes>>,
    gdi_dc_stacks: Mutex<BTreeMap<usize, Vec<GdiDcAttributes>>>,
    drag_drop_targets: Mutex<BTreeMap<usize, usize>>,
    test_file_meta: Mutex<BTreeMap<u64, OpenFileBasicMeta>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    fallback_recorder: FlightRecorder,
}

impl Default for GodotBatch4State {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotBatch4State {
    /// Creates an isolated, sandboxed state container for `godot_batch4` handlers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            last_errno: AtomicI32::new(0),
            wsa_last_error: AtomicI32::new(0),
            last_error_fallback: AtomicU32::new(0),
            standalone_winsock: WinsockSandbox::new(),
            gdi_objects: Mutex::new(BTreeMap::new()),
            next_gdi_handle: AtomicUsize::new(GDI_BATCH4_DYNAMIC_HANDLE_BASE),
            gdi_dc_attrs: Mutex::new(BTreeMap::new()),
            gdi_dc_stacks: Mutex::new(BTreeMap::new()),
            drag_drop_targets: Mutex::new(BTreeMap::new()),
            test_file_meta: Mutex::new(BTreeMap::new()),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            fallback_recorder: FlightRecorder::new(ProvenanceMetadata::new(
                "win64-os-ext-godot-batch4",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback (PE64 TEB `LastError`).
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped recorder and error hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Returns the most recent standalone CRT `errno` recorded by `godot_batch4`.
    #[must_use]
    pub fn last_errno(&self) -> i32 {
        self.last_errno.load(Ordering::Relaxed)
    }

    /// Returns the most recent Winsock error recorded by `godot_batch4` in standalone mode.
    #[must_use]
    pub fn last_wsa_error(&self) -> i32 {
        self.wsa_last_error.load(Ordering::Relaxed)
    }

    /// Returns the most recent Win32 error recorded by `godot_batch4` on the calling thread.
    #[must_use]
    pub fn thread_last_error() -> u32 {
        TLS_LAST_ERROR.with(Cell::get)
    }

    /// Returns the current per-thread `OleInitialize` nesting depth.
    #[must_use]
    pub fn current_thread_ole_depth() -> u32 {
        TLS_OLE_INIT_DEPTH.with(Cell::get)
    }

    /// Returns the standalone `WinsockSandbox` for direct CPU unit tests.
    #[must_use]
    pub fn standalone_winsock(&self) -> &WinsockSandbox {
        &self.standalone_winsock
    }

    /// Registers synthetic open file metadata for unit-testing `NtQueryInformationFile`.
    pub fn register_test_file_meta(&self, handle: u64, meta: OpenFileBasicMeta) {
        self.test_file_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, meta);
    }

    /// Removes synthetic open file metadata used in tests.
    pub fn unregister_test_file_meta(&self, handle: u64) {
        self.test_file_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle);
    }

    /// Number of tracked dynamic GDI objects (`CreateSolidBrush`, `CreateFontIndirectW`).
    #[must_use]
    pub fn gdi_object_count(&self) -> usize {
        self.gdi_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of registered drag-drop window targets.
    #[must_use]
    pub fn drag_drop_target_count(&self) -> usize {
        self.drag_drop_targets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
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

    pub(super) fn set_errno(&self, code: i32) {
        self.last_errno.store(code, Ordering::Relaxed);
        if let Some(hooks) = active_hooks() {
            (hooks.set_errno)(code);
        }
    }

    pub(super) fn set_wsa_error(&self, err: i32) {
        self.wsa_last_error.store(err, Ordering::Relaxed);
        self.standalone_winsock.set_last_error(err);
        if let Some(hooks) = active_hooks() {
            (hooks.winsock_set_last_error)(err);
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
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[inline]
fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

fn parse_digit(ch: u8, radix: u32) -> Option<u32> {
    let d = match ch {
        b'0'..=b'9' => u32::from(ch - b'0'),
        b'a'..=b'z' => u32::from(ch - b'a') + 10,
        b'A'..=b'Z' => u32::from(ch - b'A') + 10,
        _ => return None,
    };
    (d < radix).then_some(d)
}

// ---- 1. msvcrt.dll / ucrtbase.dll Helpers ----

unsafe fn parse_u64_radix(
    ctx: &GodotBatch4State,
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
    signed_64: bool,
) -> (u64, bool, bool) {
    let set_end = |p: *const u8| {
        if is_valid_guest_mut_ptr(endptr) {
            // SAFETY: Caller passed a writable `endptr`.
            unsafe { *endptr = p };
        }
    };
    if !is_valid_guest_ptr(nptr) || (base != 0 && !(2..=36).contains(&base)) {
        set_end(nptr);
        ctx.set_errno(EINVAL);
        return (0, false, false);
    }

    let mut i = 0usize;
    // SAFETY: Caller guarantees NUL-terminated `nptr`.
    while is_c_space(unsafe { *nptr.add(i) }) {
        i += 1;
    }

    let mut neg = false;
    // SAFETY: Reading within NUL-terminated `nptr`.
    let sign = unsafe { *nptr.add(i) };
    if sign == b'-' {
        neg = true;
        i += 1;
    } else if sign == b'+' {
        i += 1;
    }

    let mut radix = base as u32;
    // SAFETY: Reading within NUL-terminated `nptr`.
    let cur = unsafe { *nptr.add(i) };
    if radix == 0 {
        if cur == b'0' {
            // SAFETY: `cur == b'0' != 0`, so `i + 1` is in-bounds.
            let next = unsafe { *nptr.add(i + 1) };
            let next2 = if next != 0 {
                // SAFETY: `next != 0`, so `i + 2` is in-bounds.
                unsafe { *nptr.add(i + 2) }
            } else {
                0
            };
            if matches!(next, b'x' | b'X') && parse_digit(next2, 16).is_some() {
                radix = 16;
                i += 2;
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16 && cur == b'0' {
        // SAFETY: `cur == b'0' != 0`, so `i + 1` is in-bounds.
        let next = unsafe { *nptr.add(i + 1) };
        let next2 = if next != 0 {
            // SAFETY: `next != 0`, so `i + 2` is in-bounds.
            unsafe { *nptr.add(i + 2) }
        } else {
            0
        };
        if matches!(next, b'x' | b'X') && parse_digit(next2, 16).is_some() {
            i += 2;
        }
    }

    let limit: u64 = if signed_64 {
        if neg {
            (i64::MAX as u64) + 1
        } else {
            i64::MAX as u64
        }
    } else {
        u64::MAX
    };

    let radix64 = u64::from(radix);
    let mut acc: u64 = 0;
    let mut any = false;
    let mut overflow = false;

    loop {
        // SAFETY: Scanning until NUL or non-digit.
        let ch = unsafe { *nptr.add(i) };
        let Some(d) = parse_digit(ch, radix) else {
            break;
        };
        any = true;
        if !overflow {
            match acc
                .checked_mul(radix64)
                .and_then(|m| m.checked_add(u64::from(d)))
            {
                Some(next) if next <= limit => acc = next,
                _ => {
                    overflow = true;
                    acc = limit;
                }
            }
        }
        i += 1;
    }

    if !any {
        set_end(nptr);
        return (0, false, false);
    }
    // SAFETY: `nptr.add(i)` points to the terminating byte or first unconsumed byte.
    set_end(unsafe { nptr.add(i) });
    (acc, neg, overflow)
}

fn scale_pow2(val: f64, exp2: i32) -> f64 {
    if val == 0.0 || !val.is_finite() || exp2 == 0 {
        return val;
    }
    let mut out = val;
    let mut rem = exp2;
    while rem > 512 {
        out *= (2.0f64).powi(512);
        rem -= 512;
        if out.is_infinite() {
            return out;
        }
    }
    while rem < -512 {
        out *= (2.0f64).powi(-512);
        rem += 512;
        if out == 0.0 {
            return out;
        }
    }
    out * (2.0f64).powi(rem)
}

#[must_use]
pub fn parse_strtod_bytes(bytes: &[u8]) -> Option<(f64, usize, bool)> {
    let mut i = 0usize;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }

    let mut neg = false;
    let sign_start = i;
    if bytes[i] == b'-' {
        neg = true;
        i += 1;
    } else if bytes[i] == b'+' {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }

    // Check INF / INFINITY
    let rest = &bytes[i..];
    if rest.len() >= 3 && rest[..3].eq_ignore_ascii_case(b"inf") {
        let mut consumed = i + 3;
        if rest.len() >= 8 && rest[..8].eq_ignore_ascii_case(b"infinity") {
            consumed = i + 8;
        }
        let val = if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        return Some((val, consumed, false));
    }

    // Check NAN / NAN(n-char-seq)
    if rest.len() >= 3 && rest[..3].eq_ignore_ascii_case(b"nan") {
        let mut consumed = i + 3;
        if consumed < bytes.len() && bytes[consumed] == b'(' {
            let mut j = consumed + 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b')' {
                consumed = j + 1;
            }
        }
        let val = if neg { -f64::NAN } else { f64::NAN };
        return Some((val, consumed, false));
    }

    // Check hex float 0x...p...
    if rest.len() >= 2 && rest[0] == b'0' && matches!(rest[1], b'x' | b'X') {
        let mut j = i + 2;
        let mut mant: u64 = 0;
        let mut mant_bits = 0u32;
        let mut extra_exp2: i32 = 0;
        let mut any_hex = false;
        let mut any_nonzero = false;

        while j < bytes.len() {
            let Some(d) = parse_digit(bytes[j], 16) else {
                break;
            };
            any_hex = true;
            if d != 0 || any_nonzero {
                any_nonzero = true;
                if mant_bits <= 56 {
                    mant = (mant << 4) | u64::from(d);
                    mant_bits += 4;
                } else {
                    extra_exp2 = extra_exp2.saturating_add(4);
                }
            }
            j += 1;
        }
        if j < bytes.len() && bytes[j] == b'.' {
            j += 1;
            while j < bytes.len() {
                let Some(d) = parse_digit(bytes[j], 16) else {
                    break;
                };
                any_hex = true;
                if d != 0 || any_nonzero {
                    any_nonzero = true;
                    if mant_bits <= 56 {
                        mant = (mant << 4) | u64::from(d);
                        mant_bits += 4;
                        extra_exp2 = extra_exp2.saturating_sub(4);
                    }
                } else {
                    extra_exp2 = extra_exp2.saturating_sub(4);
                }
                j += 1;
            }
        }
        if any_hex {
            let mut bin_exp: i32 = 0;
            if j < bytes.len() && matches!(bytes[j], b'p' | b'P') {
                let mut k = j + 1;
                let mut exp_neg = false;
                if k < bytes.len() && (bytes[k] == b'-' || bytes[k] == b'+') {
                    exp_neg = bytes[k] == b'-';
                    k += 1;
                }
                let mut any_exp_digit = false;
                let mut exp_acc: i32 = 0;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    any_exp_digit = true;
                    exp_acc = exp_acc
                        .saturating_mul(10)
                        .saturating_add(i32::from(bytes[k] - b'0'));
                    k += 1;
                }
                if any_exp_digit {
                    bin_exp = if exp_neg {
                        exp_acc.saturating_neg()
                    } else {
                        exp_acc
                    };
                    j = k;
                }
            }
            if !any_nonzero {
                return Some((if neg { -0.0 } else { 0.0 }, j, false));
            }
            let total_exp = bin_exp.saturating_add(extra_exp2);
            let mag = scale_pow2(mant as f64, total_exp);
            let range_err = mag.is_infinite() || mag == 0.0;
            return Some((if neg { -mag } else { mag }, j, range_err));
        }
    }

    // Decimal float
    let mut j = i;
    let mut any_digit = false;
    let mut any_nonzero = false;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        any_digit = true;
        if bytes[j] != b'0' {
            any_nonzero = true;
        }
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'.' {
        j += 1;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            any_digit = true;
            if bytes[j] != b'0' {
                any_nonzero = true;
            }
            j += 1;
        }
    }
    if !any_digit {
        return None;
    }
    if j < bytes.len() && matches!(bytes[j], b'e' | b'E') {
        let mut k = j + 1;
        if k < bytes.len() && (bytes[k] == b'+' || bytes[k] == b'-') {
            k += 1;
        }
        let exp_digit_start = k;
        while k < bytes.len() && bytes[k].is_ascii_digit() {
            k += 1;
        }
        if k > exp_digit_start {
            j = k;
        }
    }

    let num_str = std::str::from_utf8(&bytes[sign_start..j]).ok()?;
    let val = num_str.parse::<f64>().ok()?;
    let range_err = val.is_infinite() || (any_nonzero && val == 0.0);
    Some((val, j, range_err))
}

batch4_abi_fn!(pub hle_crt_strtod(nptr: *const u8, endptr: *mut *const u8) -> f64 {
    let ctx = &default_os_ext().godot_batch4;
    let set_end = |p: *const u8| {
        if is_valid_guest_mut_ptr(endptr) {
            // SAFETY: Caller passed a writable `endptr`.
            unsafe { *endptr = p };
        }
    };
    if !is_valid_guest_ptr(nptr) {
        set_end(nptr);
        ctx.set_errno(EINVAL);
        return 0.0;
    }
    let mut len = 0usize;
    while len < 4096 {
        // SAFETY: Scanning bounded NUL-terminated string.
        if unsafe { *nptr.add(len) } == 0 {
            break;
        }
        len += 1;
    }
    // SAFETY: `nptr` is valid for at least `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(nptr, len) };
    let Some((val, consumed, range_err)) = parse_strtod_bytes(bytes) else {
        set_end(nptr);
        return 0.0;
    };
    // SAFETY: `consumed <= len` within `nptr`.
    set_end(unsafe { nptr.add(consumed) });
    if range_err {
        ctx.set_errno(ERANGE);
    }
    val
});

batch4_abi_fn!(pub hle_crt_strtoull(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> u64 {
    let ctx = &default_os_ext().godot_batch4;
    let (acc, neg, overflow) = unsafe { parse_u64_radix(ctx, nptr, endptr, base, false) };
    if overflow {
        ctx.set_errno(ERANGE);
        return u64::MAX;
    }
    if neg {
        acc.wrapping_neg()
    } else {
        acc
    }
});

batch4_abi_fn!(pub hle_crt_strtoll(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> i64 {
    let ctx = &default_os_ext().godot_batch4;
    let (acc, neg, overflow) = unsafe { parse_u64_radix(ctx, nptr, endptr, base, true) };
    if overflow {
        ctx.set_errno(ERANGE);
        return if neg { i64::MIN } else { i64::MAX };
    }
    if neg {
        if acc == (i64::MAX as u64) + 1 {
            i64::MIN
        } else {
            -(acc as i64)
        }
    } else {
        acc as i64
    }
});

batch4_abi_fn!(pub hle_crt_atoi(nptr: *const u8) -> i32 {
    unsafe { hle_crt_atol(nptr) }
});

batch4_abi_fn!(pub hle_crt_atol(nptr: *const u8) -> i32 {
    let ctx = &default_os_ext().godot_batch4;
    if !is_valid_guest_ptr(nptr) {
        ctx.set_errno(EINVAL);
        return 0;
    }
    let (acc, neg, overflow) =
        unsafe { parse_u64_radix(ctx, nptr, ptr::null_mut(), 10, true) };
    if overflow {
        return if neg { i32::MIN } else { i32::MAX };
    }
    let signed = if neg {
        if acc == (i64::MAX as u64) + 1 {
            i64::MIN
        } else {
            -(acc as i64)
        }
    } else {
        acc as i64
    };
    signed.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
});

batch4_abi_fn!(pub hle_crt_atof(nptr: *const u8) -> f64 {
    unsafe { hle_crt_strtod(nptr, ptr::null_mut()) }
});

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanLength {
    Default,
    Char,
    Short,
    Long,
    LongLong,
}

#[must_use]
pub fn match_scanset(fmt_bytes: &[u8], mut fidx: usize) -> Option<(bool, [bool; 256], usize)> {
    let mut table = [false; 256];
    let mut negate = false;
    if fidx < fmt_bytes.len() && fmt_bytes[fidx] == b'^' {
        negate = true;
        fidx += 1;
    }
    let first_start = fidx;
    while fidx < fmt_bytes.len() {
        let ch = fmt_bytes[fidx];
        if ch == b']' && fidx > first_start {
            return Some((negate, table, fidx + 1));
        }
        if fidx + 2 < fmt_bytes.len() && fmt_bytes[fidx + 1] == b'-' && fmt_bytes[fidx + 2] != b']'
        {
            let lo = ch;
            let hi = fmt_bytes[fidx + 2];
            if lo <= hi {
                for b in lo..=hi {
                    table[usize::from(b)] = true;
                }
            } else {
                table[usize::from(lo)] = true;
                table[usize::from(b'-')] = true;
                table[usize::from(hi)] = true;
            }
            fidx += 3;
        } else {
            table[usize::from(ch)] = true;
            fidx += 1;
        }
    }
    None
}

unsafe fn write_scan_int(out_ptr: *mut c_void, val: i64, unsigned: bool, len: ScanLength) {
    if !is_valid_guest_mut_ptr(out_ptr) {
        return;
    }
    // SAFETY: Caller passed a valid writable pointer matching the requested format width.
    unsafe {
        match (len, unsigned) {
            (ScanLength::Char, _) => ptr::write_unaligned(out_ptr.cast::<u8>(), val as u8),
            (ScanLength::Short, _) => ptr::write_unaligned(out_ptr.cast::<u16>(), val as u16),
            (ScanLength::Default | ScanLength::Long, false) => {
                ptr::write_unaligned(out_ptr.cast::<i32>(), val as i32)
            }
            (ScanLength::Default | ScanLength::Long, true) => {
                ptr::write_unaligned(out_ptr.cast::<u32>(), val as u32)
            }
            (ScanLength::LongLong, _) => ptr::write_unaligned(out_ptr.cast::<i64>(), val),
        }
    }
}

#[must_use]
pub fn scan_integer_token(slice: &[u8], radix_req: u32) -> Option<(i64, usize)> {
    if slice.is_empty() {
        return None;
    }
    let mut k = 0usize;
    let mut neg = false;
    if slice[k] == b'-' {
        neg = true;
        k += 1;
    } else if slice[k] == b'+' {
        k += 1;
    }
    if k >= slice.len() {
        return None;
    }
    let mut radix = radix_req;
    if radix == 0 {
        if slice[k] == b'0' {
            if k + 2 < slice.len()
                && matches!(slice[k + 1], b'x' | b'X')
                && parse_digit(slice[k + 2], 16).is_some()
            {
                radix = 16;
                k += 2;
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    } else if radix == 16
        && k + 2 < slice.len()
        && slice[k] == b'0'
        && matches!(slice[k + 1], b'x' | b'X')
        && parse_digit(slice[k + 2], 16).is_some()
    {
        k += 2;
    }

    let mut acc: u64 = 0;
    let mut any = false;
    let radix64 = u64::from(radix);
    while k < slice.len() {
        let Some(d) = parse_digit(slice[k], radix) else {
            break;
        };
        any = true;
        acc = acc.wrapping_mul(radix64).wrapping_add(u64::from(d));
        k += 1;
    }
    if !any {
        return None;
    }
    let val = if neg {
        acc.wrapping_neg() as i64
    } else {
        acc as i64
    };
    Some((val, k))
}

/// Shared `sscanf` / `__stdio_common_vsscanf` core scanner.
///
/// # Safety
/// `src` and `fmt` must be valid guest NUL-terminated strings, and `next_arg` must
/// yield valid destination pointers corresponding to format specifiers.
pub(crate) unsafe fn sscanf_impl(
    src: *const u8,
    max_src_bytes: usize,
    fmt: *const u8,
    mut next_ptr: impl FnMut() -> Option<*mut c_void>,
) -> i32 {
    let ctx = &default_os_ext().godot_batch4;
    let bounded_src = max_src_bytes.min(65_536);
    let (Some(src_str), Some(fmt_str)) = (unsafe { read_cstr_bounded(src, bounded_src) }, unsafe {
        read_cstr_bounded(fmt, 8_192)
    }) else {
        ctx.set_errno(EINVAL);
        return -1;
    };

    let s = src_str.as_bytes();
    let f = fmt_str.as_bytes();
    let mut si = 0usize;
    let mut fi = 0usize;
    let mut assigned = 0i32;
    let mut any_conversion = false;

    while fi < f.len() {
        if is_c_space(f[fi]) {
            while fi < f.len() && is_c_space(f[fi]) {
                fi += 1;
            }
            while si < s.len() && is_c_space(s[si]) {
                si += 1;
            }
            continue;
        }
        if f[fi] != b'%' {
            if si >= s.len() {
                return if assigned == 0 && !any_conversion {
                    -1
                } else {
                    assigned
                };
            }
            if s[si] != f[fi] {
                return assigned;
            }
            si += 1;
            fi += 1;
            continue;
        }

        fi += 1;
        if fi >= f.len() {
            break;
        }
        if f[fi] == b'%' {
            if si >= s.len() {
                return if assigned == 0 && !any_conversion {
                    -1
                } else {
                    assigned
                };
            }
            if s[si] != b'%' {
                return assigned;
            }
            si += 1;
            fi += 1;
            continue;
        }

        let mut suppress = false;
        if f[fi] == b'*' {
            suppress = true;
            fi += 1;
        }

        let mut width: Option<usize> = None;
        while fi < f.len() && f[fi].is_ascii_digit() {
            let cur = width.unwrap_or(0);
            width = Some(
                cur.saturating_mul(10)
                    .saturating_add(usize::from(f[fi] - b'0')),
            );
            fi += 1;
        }

        let mut len_mod = ScanLength::Default;
        if f.get(fi..fi + 3) == Some(b"I64") {
            len_mod = ScanLength::LongLong;
            fi += 3;
        } else if f.get(fi..fi + 2) == Some(b"hh") {
            len_mod = ScanLength::Char;
            fi += 2;
        } else if f.get(fi..fi + 2) == Some(b"ll") {
            len_mod = ScanLength::LongLong;
            fi += 2;
        } else if fi < f.len() {
            match f[fi] {
                b'h' => {
                    len_mod = ScanLength::Short;
                    fi += 1;
                }
                b'l' => {
                    len_mod = ScanLength::Long;
                    fi += 1;
                }
                b'L' | b'z' | b't' => {
                    len_mod = ScanLength::LongLong;
                    fi += 1;
                }
                _ => {}
            }
        }

        if fi >= f.len() {
            break;
        }
        let spec = f[fi];
        fi += 1;

        if spec == b'n' {
            if !suppress {
                if let Some(out) = next_ptr() {
                    unsafe { write_scan_int(out, si as i64, false, len_mod) };
                }
            }
            continue;
        }

        // Specifiers other than `%c` and `%[...]` skip leading whitespace.
        if !matches!(spec, b'c' | b'[') {
            while si < s.len() && is_c_space(s[si]) {
                si += 1;
            }
        }

        if si >= s.len() {
            return if assigned == 0 && !any_conversion {
                -1
            } else {
                assigned
            };
        }
        any_conversion = true;

        let max_w = width.unwrap_or(usize::MAX);
        let avail = &s[si..s.len().min(si.saturating_add(max_w))];

        match spec {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                let (radix, signed) = match spec {
                    b'd' => (10, true),
                    b'i' => (0, true),
                    b'u' => (10, false),
                    b'o' => (8, false),
                    b'x' | b'X' | b'p' => (16, false),
                    _ => (10, true),
                };
                let eff_len = if spec == b'p' {
                    ScanLength::LongLong
                } else {
                    len_mod
                };
                let Some((val, used)) = scan_integer_token(avail, radix) else {
                    return assigned;
                };
                si += used;
                if !suppress {
                    let Some(out) = next_ptr() else {
                        return assigned;
                    };
                    unsafe { write_scan_int(out, val, !signed, eff_len) };
                    assigned += 1;
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let Some((val, used, _)) = parse_strtod_bytes(avail) else {
                    return assigned;
                };
                si += used;
                if !suppress {
                    let Some(out) = next_ptr() else {
                        return assigned;
                    };
                    if is_valid_guest_mut_ptr(out) {
                        // SAFETY: Caller passed writable `float*` or `double*`.
                        unsafe {
                            if matches!(len_mod, ScanLength::Long | ScanLength::LongLong) {
                                ptr::write_unaligned(out.cast::<f64>(), val);
                            } else {
                                ptr::write_unaligned(out.cast::<f32>(), val as f32);
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b's' => {
                let mut take = 0usize;
                while take < avail.len() && !is_c_space(avail[take]) {
                    take += 1;
                }
                if take == 0 {
                    return assigned;
                }
                if !suppress {
                    let Some(out) = next_ptr() else {
                        return assigned;
                    };
                    let dst = out.cast::<u8>();
                    if is_valid_guest_mut_ptr(dst) {
                        // SAFETY: Caller provides writable destination buffer for `%s`.
                        unsafe {
                            ptr::copy_nonoverlapping(avail.as_ptr(), dst, take);
                            *dst.add(take) = 0;
                        }
                    }
                    assigned += 1;
                }
                si += take;
            }
            b'c' => {
                let count = width.unwrap_or(1);
                if s.len() - si < count {
                    return if assigned == 0 { -1 } else { assigned };
                }
                if !suppress {
                    let Some(out) = next_ptr() else {
                        return assigned;
                    };
                    let dst = out.cast::<u8>();
                    if is_valid_guest_mut_ptr(dst) && count > 0 {
                        // SAFETY: Caller provides writable buffer of at least `count` bytes.
                        unsafe {
                            ptr::copy_nonoverlapping(s.as_ptr().add(si), dst, count);
                        }
                    }
                    assigned += 1;
                }
                si += count;
            }
            b'[' => {
                let Some((negate, table, next_fi)) = match_scanset(f, fi) else {
                    return assigned;
                };
                fi = next_fi;
                let mut take = 0usize;
                while take < avail.len() {
                    let in_set = table[usize::from(avail[take])];
                    let ok = if negate { !in_set } else { in_set };
                    if !ok {
                        break;
                    }
                    take += 1;
                }
                if take == 0 {
                    return assigned;
                }
                if !suppress {
                    let Some(out) = next_ptr() else {
                        return assigned;
                    };
                    let dst = out.cast::<u8>();
                    if is_valid_guest_mut_ptr(dst) {
                        // SAFETY: Caller provides writable destination buffer for scanset.
                        unsafe {
                            ptr::copy_nonoverlapping(avail.as_ptr(), dst, take);
                            *dst.add(take) = 0;
                        }
                    }
                    assigned += 1;
                }
                si += take;
            }
            _ => return assigned,
        }
    }

    assigned
}

batch4_abi_fn!(pub hle_crt_sscanf(
    src: *const u8,
    fmt: *const u8,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
) -> i32 {
    let args = [a1, a2, a3, a4, a5, a6, a7, a8];
    let mut arg_idx = 0usize;
    unsafe {
        sscanf_impl(src, 65_536, fmt, || {
            let val = args.get(arg_idx).copied()?;
            arg_idx += 1;
            Some(val as usize as *mut c_void)
        })
    }
});

batch4_abi_fn!(pub hle_crt_toupper(c: i32) -> i32 {
    if (b'a' as i32..=b'z' as i32).contains(&c) {
        c - 32
    } else {
        c
    }
});

batch4_abi_fn!(pub hle_crt_isspace(c: i32) -> i32 {
    i32::from(matches!(c, 0x20 | 0x09..=0x0D))
});

batch4_abi_fn!(pub hle_crt_isdigit(c: i32) -> i32 {
    i32::from((b'0' as i32..=b'9' as i32).contains(&c))
});

batch4_abi_fn!(pub hle_crt_isalpha(c: i32) -> i32 {
    i32::from(
        (b'A' as i32..=b'Z' as i32).contains(&c) || (b'a' as i32..=b'z' as i32).contains(&c),
    )
});

batch4_abi_fn!(pub hle_crt_isalnum(c: i32) -> i32 {
    i32::from(
        (b'0' as i32..=b'9' as i32).contains(&c)
            || (b'A' as i32..=b'Z' as i32).contains(&c)
            || (b'a' as i32..=b'z' as i32).contains(&c),
    )
});

batch4_abi_fn!(pub hle_crt_strrchr(s: *const u8, c: i32) -> *mut u8 {
    if !is_valid_guest_ptr(s) {
        return ptr::null_mut();
    }
    let target = c as u8;
    let mut last: *mut u8 = ptr::null_mut();
    let mut i = 0usize;
    loop {
        // SAFETY: Caller provides NUL-terminated string `s`.
        let p = unsafe { s.add(i) };
        let b = unsafe { *p };
        if b == target {
            last = p.cast_mut();
        }
        if b == 0 {
            return last;
        }
        i += 1;
    }
});

batch4_abi_fn!(pub hle_crt_strstr(haystack: *const u8, needle: *const u8) -> *mut u8 {
    if !is_valid_guest_ptr(haystack) || !is_valid_guest_ptr(needle) {
        return ptr::null_mut();
    }
    // SAFETY: `needle` is non-null valid guest pointer to NUL-terminated string.
    if unsafe { *needle } == 0 {
        return haystack.cast_mut();
    }
    let mut h_len = 0usize;
    while unsafe { *haystack.add(h_len) } != 0 {
        h_len += 1;
    }
    let mut n_len = 0usize;
    while unsafe { *needle.add(n_len) } != 0 {
        n_len += 1;
    }
    if n_len > h_len {
        return ptr::null_mut();
    }
    // SAFETY: Both slices are valid for `h_len` and `n_len` bytes.
    let h_slice = unsafe { std::slice::from_raw_parts(haystack, h_len) };
    let n_slice = unsafe { std::slice::from_raw_parts(needle, n_len) };
    h_slice
        .windows(n_len)
        .position(|w| w == n_slice)
        .map_or(ptr::null_mut(), |off| unsafe { haystack.add(off).cast_mut() })
});

batch4_abi_fn!(pub hle_crt_strnicmp(a: *const u8, b: *const u8, count: usize) -> i32 {
    if count == 0 {
        return 0;
    }
    match (is_valid_guest_ptr(a), is_valid_guest_ptr(b)) {
        (false, false) => return 0,
        (false, true) => return -1,
        (true, false) => return 1,
        (true, true) => {}
    }
    for i in 0..count {
        // SAFETY: Both pointers are valid guest NUL-terminated strings.
        let ca = unsafe { *a.add(i) }.to_ascii_lowercase();
        let cb = unsafe { *b.add(i) }.to_ascii_lowercase();
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
    }
    0
});

// ---- 2. gdi32.dll Helpers ----

fn stock_object_definition(index: i32) -> Option<GdiTrackedObject> {
    let make_font = |name: &str, height: i32, weight: i32| -> LogFontW {
        let mut lf = LogFontW {
            lf_height: height,
            lf_weight: weight,
            ..LogFontW::default()
        };
        let units: Vec<u16> = name.encode_utf16().take(31).collect();
        lf.lf_face_name[..units.len()].copy_from_slice(&units);
        lf
    };
    let obj = match index {
        STOCK_WHITE_BRUSH => GdiTrackedObject::Brush(LogBrush {
            lb_style: BS_SOLID,
            lb_color: 0x00FF_FFFF,
            lb_hatch: 0,
        }),
        STOCK_LTGRAY_BRUSH => GdiTrackedObject::Brush(LogBrush {
            lb_style: BS_SOLID,
            lb_color: 0x00C0_C0C0,
            lb_hatch: 0,
        }),
        STOCK_GRAY_BRUSH => GdiTrackedObject::Brush(LogBrush {
            lb_style: BS_SOLID,
            lb_color: 0x0080_8080,
            lb_hatch: 0,
        }),
        STOCK_DKGRAY_BRUSH => GdiTrackedObject::Brush(LogBrush {
            lb_style: BS_SOLID,
            lb_color: 0x0040_4040,
            lb_hatch: 0,
        }),
        STOCK_BLACK_BRUSH => GdiTrackedObject::Brush(LogBrush {
            lb_style: BS_SOLID,
            lb_color: 0x0000_0000,
            lb_hatch: 0,
        }),
        STOCK_NULL_BRUSH => GdiTrackedObject::Brush(LogBrush {
            lb_style: BS_NULL,
            lb_color: 0,
            lb_hatch: 0,
        }),
        STOCK_WHITE_PEN => GdiTrackedObject::Pen(LogPen {
            lopn_style: PS_SOLID,
            lopn_width: [1, 0],
            lopn_color: 0x00FF_FFFF,
        }),
        STOCK_BLACK_PEN | STOCK_DC_PEN => GdiTrackedObject::Pen(LogPen {
            lopn_style: PS_SOLID,
            lopn_width: [1, 0],
            lopn_color: 0x0000_0000,
        }),
        STOCK_NULL_PEN => GdiTrackedObject::Pen(LogPen {
            lopn_style: PS_NULL,
            lopn_width: [0, 0],
            lopn_color: 0,
        }),
        STOCK_OEM_FIXED_FONT | STOCK_ANSI_FIXED_FONT | STOCK_SYSTEM_FIXED_FONT => {
            GdiTrackedObject::Font(make_font("Fixedsys", -12, 400))
        }
        STOCK_ANSI_VAR_FONT | STOCK_DEVICE_DEFAULT_FONT => {
            GdiTrackedObject::Font(make_font("MS Sans Serif", -11, 400))
        }
        STOCK_SYSTEM_FONT => GdiTrackedObject::Font(make_font("System", -16, 700)),
        STOCK_DEFAULT_PALETTE => GdiTrackedObject::Palette(20),
        STOCK_DEFAULT_GUI_FONT => GdiTrackedObject::Font(make_font("Segoe UI", -12, 400)),
        STOCK_DC_BRUSH => GdiTrackedObject::Brush(LogBrush {
            lb_style: BS_SOLID,
            lb_color: 0x00FF_FFFF,
            lb_hatch: 0,
        }),
        _ => return None,
    };
    Some(obj)
}

batch4_abi_fn!(pub hle_gdi32_get_device_caps(_hdc: *mut c_void, index: i32) -> i32 {
    default_os_ext()
        .godot_batch4
        .record_call(GDI32_DLL, "GetDeviceCaps", HleCallDisposition::Handled);
    match index {
        0 => 0x4000,               // DRIVERVERSION
        2 => 1,                    // TECHNOLOGY: DT_RASDISPLAY
        4 => 508,                  // HORZSIZE (mm at 96 DPI for 1920px)
        6 => 286,                  // VERTSIZE (mm at 96 DPI for 1080px)
        8 => DEFAULT_GDI_WIDTH,    // HORZRES
        10 => DEFAULT_GDI_HEIGHT,  // VERTRES
        12 => DEFAULT_GDI_BPP,     // BITSPIXEL
        14 => 1,                   // PLANES
        16 | 18 | 24 => -1,        // NUMBRUSHES / NUMPENS / NUMCOLORS
        22 => 0,                   // NUMFONTS
        26 => 0,                   // PDEVICESIZE
        28 => 0x01FF,              // CURVECAPS
        30 => 0x00FE,              // LINECAPS
        32 => 0x00FF,              // POLYGONALCAPS
        34 => 0x7807,              // TEXTCAPS
        36 => 1,                   // CLIPCAPS
        38 => 0x7E99,              // RASTERCAPS
        40 | 42 => 36,             // ASPECTX / ASPECTY
        44 => 51,                  // ASPECTXY
        88 | 90 => DEFAULT_GDI_DPI,// LOGPIXELSX / LOGPIXELSY
        104 => 0,                  // SIZEPALETTE
        106 => 20,                 // NUMRESERVED
        108 => 24,                 // COLORRES
        116 => 60,                 // VREFRESH
        117 => DEFAULT_GDI_HEIGHT, // DESKTOPVERTRES
        118 => DEFAULT_GDI_WIDTH,  // DESKTOPHORZRES
        119 => 0,                  // BLTALIGNMENT
        120 => 3,                  // SHADEBLENDCAPS (SB_CONST_ALPHA | SB_PIXEL_ALPHA)
        121 => 0,                  // COLORMGMTCAPS
        _ => 0,
    }
});

/// Resolves the solid Win32 `COLORREF` (`0x00BB_GGRR`) of a tracked, stock, or system `HBRUSH`.
#[must_use]
pub fn lookup_brush_colorref(hbr: *mut c_void) -> Option<u32> {
    if hbr.is_null() {
        return None;
    }
    let key = hbr as usize;
    // Standard Win32 `(HBRUSH)(COLOR_* + 1)` tokens (1..=31).
    if (1..=31).contains(&key) {
        return Some(unsafe { super::gui_apps_batch2::hle_get_sys_color((key - 1) as i32) });
    }
    // `gui_apps_batch10::hle_get_sys_color_brush` synthetic tokens.
    const SYNTHETIC_SYS_BRUSH_BASE: usize = 0x5B00_0001;
    if key >= SYNTHETIC_SYS_BRUSH_BASE {
        let off = key - SYNTHETIC_SYS_BRUSH_BASE;
        if off % 0x10 == 0 {
            let idx = off / 0x10;
            if idx <= 30 {
                return Some(unsafe { super::gui_apps_batch2::hle_get_sys_color(idx as i32) });
            }
        }
    }
    let obj = if (STOCK_OBJECT_HANDLE_BASE..STOCK_OBJECT_HANDLE_BASE + 32).contains(&key) {
        stock_object_definition((key - STOCK_OBJECT_HANDLE_BASE) as i32)
    } else {
        default_os_ext()
            .godot_batch4
            .gdi_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .copied()
    }?;
    match obj {
        GdiTrackedObject::Brush(lb) if lb.lb_style == BS_SOLID => Some(lb.lb_color & 0x00FF_FFFF),
        _ => None,
    }
}

batch4_abi_fn!(pub hle_gdi32_get_stock_object(i: i32) -> *mut c_void {
    let st = &default_os_ext().godot_batch4;
    st.record_call(GDI32_DLL, "GetStockObject", HleCallDisposition::Handled);
    if stock_object_definition(i).is_none() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    st.set_last_error(ERROR_SUCCESS);
    (STOCK_OBJECT_HANDLE_BASE + (i as usize)) as *mut c_void
});

batch4_abi_fn!(pub hle_gdi32_create_solid_brush(color: u32) -> *mut c_void {
    let st = &default_os_ext().godot_batch4;
    st.record_call(GDI32_DLL, "CreateSolidBrush", HleCallDisposition::Handled);
    let handle = st.next_gdi_handle.fetch_add(1, Ordering::Relaxed);
    st.gdi_objects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            GdiTrackedObject::Brush(LogBrush {
                lb_style: BS_SOLID,
                lb_color: color & 0x00FF_FFFF,
                lb_hatch: 0,
            }),
        );
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

batch4_abi_fn!(pub hle_gdi32_create_font_indirect_w(lplf: *const LogFontW) -> *mut c_void {
    let st = &default_os_ext().godot_batch4;
    st.record_call(
        GDI32_DLL,
        "CreateFontIndirectW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lplf) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    // SAFETY: Caller passed a valid readable `LOGFONTW`.
    let lf = unsafe { ptr::read_unaligned(lplf) };
    let handle = st.next_gdi_handle.fetch_add(1, Ordering::Relaxed);
    st.gdi_objects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, GdiTrackedObject::Font(lf));
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

batch4_abi_fn!(pub hle_gdi32_get_object_w(h: *mut c_void, c: i32, pv: *mut c_void) -> i32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(GDI32_DLL, "GetObjectW", HleCallDisposition::Handled);
    if h.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let key = h as usize;
    let obj = if (STOCK_OBJECT_HANDLE_BASE..STOCK_OBJECT_HANDLE_BASE + 32).contains(&key) {
        let stock_idx = (key - STOCK_OBJECT_HANDLE_BASE) as i32;
        stock_object_definition(stock_idx)
    } else {
        st.gdi_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .copied()
    };
    let Some(obj) = obj else {
        if let Some(bm) = default_os_ext()
            .godot_msvcrt_gdi_final
            .query_bitmap_object(key)
        {
            if pv.is_null() {
                st.set_last_error(ERROR_SUCCESS);
                return bm.len() as i32;
            }
            if c <= 0 {
                st.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let copy_len = (c as usize).min(bm.len());
            unsafe {
                ptr::copy_nonoverlapping(bm.as_ptr(), pv.cast::<u8>(), copy_len);
            }
            st.set_last_error(ERROR_SUCCESS);
            return copy_len as i32;
        }
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };

    let (struct_size, bytes_vec): (usize, Vec<u8>) = match obj {
        GdiTrackedObject::Font(lf) => {
            let sz = std::mem::size_of::<LogFontW>();
            // SAFETY: `LogFontW` is `#[repr(C)]` plain data with no padding holes.
            let slice = unsafe { std::slice::from_raw_parts((&raw const lf).cast::<u8>(), sz) };
            (sz, slice.to_vec())
        }
        GdiTrackedObject::Brush(lb) => {
            let sz = std::mem::size_of::<LogBrush>();
            let mut buf = vec![0u8; sz];
            buf[0..4].copy_from_slice(&lb.lb_style.to_le_bytes());
            buf[4..8].copy_from_slice(&lb.lb_color.to_le_bytes());
            buf[8..16].copy_from_slice(&(lb.lb_hatch as u64).to_le_bytes());
            (sz, buf)
        }
        GdiTrackedObject::Pen(lp) => {
            let sz = std::mem::size_of::<LogPen>();
            let mut buf = vec![0u8; sz];
            buf[0..4].copy_from_slice(&lp.lopn_style.to_le_bytes());
            buf[4..8].copy_from_slice(&lp.lopn_width[0].to_le_bytes());
            buf[8..12].copy_from_slice(&lp.lopn_width[1].to_le_bytes());
            buf[12..16].copy_from_slice(&lp.lopn_color.to_le_bytes());
            (sz, buf)
        }
        GdiTrackedObject::Palette(entries) => (2, entries.to_le_bytes().to_vec()),
    };

    if pv.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return struct_size as i32;
    }
    if !is_valid_guest_mut_ptr(pv) || c <= 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let copy_len = (c as usize).min(bytes_vec.len());
    // SAFETY: Caller passed writable `pv` with at least `c` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes_vec.as_ptr(), pv.cast::<u8>(), copy_len);
    }
    st.set_last_error(ERROR_SUCCESS);
    copy_len as i32
});

batch4_abi_fn!(pub hle_gdi32_set_bk_mode(hdc: *mut c_void, mode: i32) -> i32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(GDI32_DLL, "SetBkMode", HleCallDisposition::Handled);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if mode != GDI_TRANSPARENT && mode != GDI_OPAQUE {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut attrs = st
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc as usize).or_default();
    let prev = entry.bk_mode;
    entry.bk_mode = mode;
    st.set_last_error(ERROR_SUCCESS);
    prev
});

batch4_abi_fn!(pub hle_gdi32_set_text_color(hdc: *mut c_void, color: u32) -> u32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(GDI32_DLL, "SetTextColor", HleCallDisposition::Handled);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return GDI_CLR_INVALID;
    }
    let mut attrs = st
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc as usize).or_default();
    let prev = entry.text_color;
    entry.text_color = color & 0x00FF_FFFF;
    st.set_last_error(ERROR_SUCCESS);
    prev
});

/// Returns `(text_colorref, bk_colorref, opaque)` for `hdc`.
#[must_use]
pub fn lookup_dc_text_attrs(hdc: usize) -> (u32, u32, bool) {
    let attrs = default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let a = attrs.get(&hdc).copied().unwrap_or_default();
    (a.text_color, a.bk_color, a.bk_mode == GDI_OPAQUE)
}

/// Returns the current background mode (`TRANSPARENT = 1` or `OPAQUE = 2`) for `hdc`.
#[must_use]
pub fn lookup_dc_bk_mode(hdc: usize) -> i32 {
    default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&hdc)
        .map_or(GDI_OPAQUE, |a| a.bk_mode)
}

/// Updates the background color for `hdc` and returns the previous color (`COLORREF`).
pub fn set_dc_bk_color(hdc: usize, color: u32) -> u32 {
    let mut attrs = default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc).or_default();
    let prev = entry.bk_color;
    entry.bk_color = color & 0x00FF_FFFF;
    prev
}

/// Updates the current pen position for `hdc` and returns the previous `(x, y)`.
pub fn move_dc_cursor(hdc: usize, x: i32, y: i32) -> (i32, i32) {
    let mut attrs = default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc).or_default();
    let prev = (entry.cur_x, entry.cur_y);
    entry.cur_x = x;
    entry.cur_y = y;
    prev
}

/// Registers a pen created by another GDI32 module so `SelectObject` and drawing
/// primitives resolve its color, style, and width consistently.
pub fn register_pen_object(handle: usize, style: u32, width: i32, color: u32) {
    if handle == 0 {
        return;
    }
    default_os_ext()
        .godot_batch4
        .gdi_objects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            GdiTrackedObject::Pen(LogPen {
                lopn_style: style,
                lopn_width: [width, 0],
                lopn_color: color & 0x00FF_FFFF,
            }),
        );
}

/// Updates the `DC_BRUSH` color for `hdc` and returns the previous color (`COLORREF`).
pub fn set_dc_brush_color(hdc: usize, color: u32) -> u32 {
    let mut attrs = default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc).or_default();
    let prev = entry.dc_brush_color;
    entry.dc_brush_color = color & 0x00FF_FFFF;
    prev
}

/// Updates the `DC_PEN` color for `hdc` and returns the previous color (`COLORREF`).
pub fn set_dc_pen_color(hdc: usize, color: u32) -> u32 {
    let mut attrs = default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc).or_default();
    let prev = entry.dc_pen_color;
    entry.dc_pen_color = color & 0x00FF_FFFF;
    prev
}

/// Selects a brush, pen, or font handle into the matching typed slot on `hdc`.
/// Returns `Some(previous_handle)` when `handle` is a recognized brush, pen, or font.
#[must_use]
pub fn select_dc_object(hdc: usize, handle: usize) -> Option<usize> {
    let st = &default_os_ext().godot_batch4;
    let obj = if (STOCK_OBJECT_HANDLE_BASE..STOCK_OBJECT_HANDLE_BASE + 32).contains(&handle) {
        stock_object_definition((handle - STOCK_OBJECT_HANDLE_BASE) as i32)
    } else {
        st.gdi_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .copied()
    };
    let mut attrs = st
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc).or_default();
    match obj {
        Some(GdiTrackedObject::Brush(_)) => {
            let prev = entry.selected_brush;
            entry.selected_brush = handle;
            Some(prev)
        }
        Some(GdiTrackedObject::Pen(_)) => {
            let prev = entry.selected_pen;
            entry.selected_pen = handle;
            Some(prev)
        }
        Some(GdiTrackedObject::Font(_)) => {
            let prev = entry.selected_font;
            entry.selected_font = handle;
            Some(prev)
        }
        Some(GdiTrackedObject::Palette(_)) => Some(handle),
        None if (0x464E_0001..0x464F_0000).contains(&handle) => {
            // Fonts created via `gui_apps_ext::hle_create_font_a/w`.
            let prev = entry.selected_font;
            entry.selected_font = handle;
            Some(prev)
        }
        None if (0x4252_0001..0x4253_0000).contains(&handle) => {
            let prev = entry.selected_brush;
            entry.selected_brush = handle;
            Some(prev)
        }
        None => None,
    }
}

/// Resolves the active fill brush `COLORREF` for `hdc` (`None` for `NULL_BRUSH`).
#[must_use]
pub fn resolve_dc_brush(hdc: usize) -> Option<u32> {
    let st = &default_os_ext().godot_batch4;
    let (hbr, dc_color) = {
        let attrs = st
            .gdi_dc_attrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let a = attrs.get(&hdc).copied().unwrap_or_default();
        (a.selected_brush, a.dc_brush_color)
    };
    if hbr == STOCK_OBJECT_HANDLE_BASE + STOCK_DC_BRUSH as usize {
        return Some(dc_color & 0x00FF_FFFF);
    }
    if hbr == STOCK_OBJECT_HANDLE_BASE + STOCK_NULL_BRUSH as usize {
        return None;
    }
    lookup_brush_colorref(hbr as *mut c_void)
}

/// Resolves the active pen `(COLORREF, width_px)` for `hdc` (`None` for `NULL_PEN`).
#[must_use]
pub fn resolve_dc_pen(hdc: usize) -> Option<(u32, i32)> {
    let st = &default_os_ext().godot_batch4;
    let (hpen, dc_color) = {
        let attrs = st
            .gdi_dc_attrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let a = attrs.get(&hdc).copied().unwrap_or_default();
        (a.selected_pen, a.dc_pen_color)
    };
    if hpen == STOCK_OBJECT_HANDLE_BASE + STOCK_DC_PEN as usize {
        return Some((dc_color & 0x00FF_FFFF, 1));
    }
    if hpen == STOCK_OBJECT_HANDLE_BASE + STOCK_NULL_PEN as usize {
        return None;
    }
    let obj = if (STOCK_OBJECT_HANDLE_BASE..STOCK_OBJECT_HANDLE_BASE + 32).contains(&hpen) {
        stock_object_definition((hpen - STOCK_OBJECT_HANDLE_BASE) as i32)
    } else {
        st.gdi_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hpen)
            .copied()
    }?;
    match obj {
        GdiTrackedObject::Pen(lp) if (lp.lopn_style & 0x000F) == PS_NULL => None,
        GdiTrackedObject::Pen(lp) => Some((lp.lopn_color & 0x00FF_FFFF, lp.lopn_width[0].max(1))),
        _ => None,
    }
}

/// Returns the current clipping rectangle for `hdc`, if any.
#[must_use]
pub fn lookup_dc_clip_rect(hdc: usize) -> Option<[i32; 4]> {
    default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&hdc)
        .and_then(|a| a.clip_rect)
}

/// Replaces the clipping rectangle for `hdc` (`None` clears clipping).
pub fn set_dc_clip_rect(hdc: usize, clip: Option<[i32; 4]>) {
    let mut attrs = default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    attrs.entry(hdc).or_default().clip_rect = clip;
}

/// Intersects the clipping rectangle for `hdc` with `[left, top, right, bottom)`.
pub fn intersect_dc_clip_rect(hdc: usize, left: i32, top: i32, right: i32, bottom: i32) {
    let mut attrs = default_os_ext()
        .godot_batch4
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = attrs.entry(hdc).or_default();
    entry.clip_rect =
        super::gdi_raster::intersect_clip_rects(entry.clip_rect, Some([left, top, right, bottom]));
}

/// Pushes a snapshot of `hdc`'s drawing attributes and returns the 1-based stack depth.
pub fn save_dc_state(hdc: usize) -> i32 {
    let st = &default_os_ext().godot_batch4;
    let cur = st
        .gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&hdc)
        .copied()
        .unwrap_or_default();
    let mut stacks = st
        .gdi_dc_stacks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let stack = stacks.entry(hdc).or_default();
    stack.push(cur);
    stack.len() as i32
}

/// Restores a previously saved DC attribute snapshot (`n_saved < 0` is relative).
pub fn restore_dc_state(hdc: usize, n_saved: i32) -> bool {
    let st = &default_os_ext().godot_batch4;
    let restored = {
        let mut stacks = st
            .gdi_dc_stacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(stack) = stacks.get_mut(&hdc) else {
            return false;
        };
        let target_len = if n_saved < 0 {
            let pop_count = n_saved.unsigned_abs() as usize;
            if pop_count == 0 || pop_count > stack.len() {
                return false;
            }
            stack.len() - pop_count
        } else if n_saved > 0 {
            let idx = (n_saved as usize) - 1;
            if idx >= stack.len() {
                return false;
            }
            idx
        } else {
            return false;
        };
        let snap = stack[target_len];
        stack.truncate(target_len);
        snap
    };
    st.gdi_dc_attrs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hdc, restored);
    true
}

// ---- 3. ws2_32.dll Helpers (Pure Rust IPv4/IPv6 + Loopback-Only Sandbox) ----

pub(super) unsafe fn parse_guest_sockaddr(
    addr: *const u8,
    addrlen: i32,
) -> Result<SandboxSockAddr, i32> {
    if !is_valid_guest_ptr(addr) {
        return Err(WSAEFAULT);
    }
    if addrlen < 8 {
        return Err(WSAEINVAL);
    }
    // SAFETY: Caller supplies readable `sockaddr` bytes up to `addrlen`.
    let bytes = unsafe { std::slice::from_raw_parts(addr, (addrlen as usize).min(128)) };
    SandboxSockAddr::from_sockaddr_bytes(bytes)
}

#[must_use]
pub fn parse_ipv4_strict(s: &str) -> Option<[u8; 4]> {
    let mut out = [0u8; 4];
    let mut count = 0usize;
    for part in s.split('.') {
        if count >= 4 || part.is_empty() || part.len() > 3 {
            return None;
        }
        if part.len() > 1 && part.starts_with('0') {
            return None;
        }
        if !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let val = part.parse::<u16>().ok()?;
        if val > 255 {
            return None;
        }
        out[count] = val as u8;
        count += 1;
    }
    (count == 4).then_some(out)
}

fn parse_ipv6_hextet_group(group: &str, out: &mut Vec<u16>) -> bool {
    if group.is_empty() {
        return true;
    }
    let parts: Vec<&str> = group.split(':').collect();
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            return false;
        }
        if part.contains('.') {
            if idx + 1 != parts.len() {
                return false;
            }
            let Some(v4) = parse_ipv4_strict(part) else {
                return false;
            };
            out.push(u16::from_be_bytes([v4[0], v4[1]]));
            out.push(u16::from_be_bytes([v4[2], v4[3]]));
        } else {
            if part.len() > 4 || !part.bytes().all(|b| b.is_ascii_hexdigit()) {
                return false;
            }
            let Ok(h) = u16::from_str_radix(part, 16) else {
                return false;
            };
            out.push(h);
        }
    }
    true
}

#[must_use]
pub fn parse_ipv6_strict(s: &str) -> Option<[u8; 16]> {
    if s.is_empty() || s.contains(":::") {
        return None;
    }
    let words: [u16; 8] = if let Some((left, right)) = s.split_once("::") {
        if right.contains("::") || left.contains('.') {
            return None;
        }
        let mut lwords = Vec::with_capacity(8);
        let mut rwords = Vec::with_capacity(8);
        if !parse_ipv6_hextet_group(left, &mut lwords)
            || !parse_ipv6_hextet_group(right, &mut rwords)
        {
            return None;
        }
        let total = lwords.len() + rwords.len();
        if total >= 8 {
            return None;
        }
        let mut arr = [0u16; 8];
        arr[..lwords.len()].copy_from_slice(&lwords);
        let rstart = 8 - rwords.len();
        arr[rstart..].copy_from_slice(&rwords);
        arr
    } else {
        let mut all = Vec::with_capacity(8);
        if !parse_ipv6_hextet_group(s, &mut all) || all.len() != 8 {
            return None;
        }
        all.try_into().ok()?
    };

    let mut out = [0u8; 16];
    for (idx, w) in words.iter().enumerate() {
        out[idx * 2..idx * 2 + 2].copy_from_slice(&w.to_be_bytes());
    }
    Some(out)
}

#[must_use]
pub fn format_ipv4(bytes: [u8; 4]) -> String {
    format!("{}.{}.{}.{}", bytes[0], bytes[1], bytes[2], bytes[3])
}

#[must_use]
pub fn format_ipv6_rfc5952(bytes: [u8; 16]) -> String {
    use std::fmt::Write as _;
    let mut words = [0u16; 8];
    for i in 0..8 {
        words[i] = u16::from_be_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
    }
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut cur_start = 0usize;
    let mut cur_len = 0usize;
    for (i, &w) in words.iter().enumerate() {
        if w == 0 {
            if cur_len == 0 {
                cur_start = i;
            }
            cur_len += 1;
            if cur_len > best_len {
                best_start = cur_start;
                best_len = cur_len;
            }
        } else {
            cur_len = 0;
        }
    }
    if best_len < 2 {
        best_len = 0;
    }

    let mut out = String::with_capacity(39);
    let mut i = 0usize;
    while i < 8 {
        if best_len > 0 && i == best_start {
            out.push_str("::");
            i += best_len;
            continue;
        }
        if i > 0 && !(best_len > 0 && i == best_start + best_len) {
            out.push(':');
        }
        let _ = write!(out, "{:x}", words[i]);
        i += 1;
    }
    out
}

batch4_abi_fn!(pub hle_ws2_wsa_connect(
    s: usize,
    name: *const u8,
    namelen: i32,
    _lp_caller_data: *const c_void,
    _lp_callee_data: *mut c_void,
    _lp_sqos: *const c_void,
    _lp_gqos: *const c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch4;
    let sa = match unsafe { parse_guest_sockaddr(name, namelen) } {
        Ok(sa) => sa,
        Err(err) => {
            st.set_wsa_error(err);
            return SOCKET_ERROR;
        }
    };
    if let Some(hooks) = active_hooks() {
        return (hooks.winsock_connect)(s as u64, sa);
    }
    let guard = st
        .attached_recorder
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rec = guard.as_deref().unwrap_or(&st.fallback_recorder);
    let res = st.standalone_winsock.connect(s as u64, sa, rec);
    st.wsa_last_error
        .store(st.standalone_winsock.get_last_error(), Ordering::Relaxed);
    res
});

/// Resolves loopback `sockaddr` host/service strings for `getnameinfo` / `GetNameInfoW`.
///
/// # Safety
/// Caller must pass a valid `p_sockaddr` pointer of `sockaddr_length` bytes.
pub(super) unsafe fn resolve_sockaddr_nameinfo_strings(
    st: &GodotBatch4State,
    p_sockaddr: *const u8,
    sockaddr_length: i32,
    flags: i32,
) -> Result<(String, String), i32> {
    let sa = match unsafe { parse_guest_sockaddr(p_sockaddr, sockaddr_length) } {
        Ok(sa) => sa,
        Err(err) => {
            st.set_wsa_error(err);
            return Err(err);
        }
    };
    if !sa.is_loopback() {
        st.record_call(
            WS2_32_DLL,
            "getnameinfo_blocked_ext",
            HleCallDisposition::Handled,
        );
        st.set_wsa_error(WSAEHOSTUNREACH);
        return Err(WSAEHOSTUNREACH);
    }
    let host_str = if (flags & NI_NUMERICHOST) != 0 {
        match sa {
            SandboxSockAddr::V4 { ip, .. } => format_ipv4(ip),
            SandboxSockAddr::V6 { ip, .. } => format_ipv6_rfc5952(ip),
        }
    } else {
        "localhost".to_owned()
    };
    let port = sa.port();
    let svc_str = if (flags & NI_NUMERICSERV) != 0 {
        port.to_string()
    } else {
        match port {
            80 => "http".to_owned(),
            443 => "https".to_owned(),
            _ => port.to_string(),
        }
    };
    Ok((host_str, svc_str))
}

batch4_abi_fn!(pub hle_ws2_getnameinfo(
    p_sockaddr: *const u8,
    sockaddr_length: i32,
    p_node_buffer: *mut u8,
    node_buffer_size: u32,
    p_service_buffer: *mut u8,
    service_buffer_size: u32,
    flags: i32,
) -> i32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(WS2_32_DLL, "getnameinfo", HleCallDisposition::Handled);
    let (host_str, svc_str) =
        match unsafe { resolve_sockaddr_nameinfo_strings(st, p_sockaddr, sockaddr_length, flags) } {
            Ok(pair) => pair,
            Err(err) => return err,
        };

    if !p_node_buffer.is_null() {
        if !is_valid_guest_mut_ptr(p_node_buffer) {
            st.set_wsa_error(WSAEFAULT);
            return WSAEFAULT;
        }
        let bytes = host_str.as_bytes();
        if (node_buffer_size as usize) <= bytes.len() {
            st.set_wsa_error(WSAEFAULT);
            return WSAEFAULT;
        }
        // SAFETY: `node_buffer_size > bytes.len()` and `p_node_buffer` is writable.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), p_node_buffer, bytes.len());
            *p_node_buffer.add(bytes.len()) = 0;
        }
    }

    if !p_service_buffer.is_null() {
        if !is_valid_guest_mut_ptr(p_service_buffer) {
            st.set_wsa_error(WSAEFAULT);
            return WSAEFAULT;
        }
        let bytes = svc_str.as_bytes();
        if (service_buffer_size as usize) <= bytes.len() {
            st.set_wsa_error(WSAEFAULT);
            return WSAEFAULT;
        }
        // SAFETY: `service_buffer_size > bytes.len()` and `p_service_buffer` is writable.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), p_service_buffer, bytes.len());
            *p_service_buffer.add(bytes.len()) = 0;
        }
    }

    st.set_wsa_error(WSA_SUCCESS);
    WSA_SUCCESS
});

batch4_abi_fn!(pub hle_ws2_inet_pton(
    family: i32,
    psz_addr_string: *const u8,
    p_addr_buf: *mut u8,
) -> i32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(WS2_32_DLL, "inet_pton", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(p_addr_buf) {
        st.set_wsa_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    let Some(text) = (unsafe { read_cstr_bounded(psz_addr_string, 128) }) else {
        st.set_wsa_error(WSAEFAULT);
        return SOCKET_ERROR;
    };
    match family {
        AF_INET => {
            if let Some(ip4) = parse_ipv4_strict(&text) {
                // SAFETY: Caller provides at least 4 writable bytes in `p_addr_buf`.
                unsafe { ptr::copy_nonoverlapping(ip4.as_ptr(), p_addr_buf, 4) };
                st.set_wsa_error(WSA_SUCCESS);
                1
            } else {
                0
            }
        }
        AF_INET6 => {
            if let Some(ip6) = parse_ipv6_strict(&text) {
                // SAFETY: Caller provides at least 16 writable bytes in `p_addr_buf`.
                unsafe { ptr::copy_nonoverlapping(ip6.as_ptr(), p_addr_buf, 16) };
                st.set_wsa_error(WSA_SUCCESS);
                1
            } else {
                0
            }
        }
        _ => {
            st.set_wsa_error(WSAEAFNOSUPPORT);
            SOCKET_ERROR
        }
    }
});

batch4_abi_fn!(pub hle_ws2_inet_ntop(
    family: i32,
    p_addr: *const u8,
    p_string_buf: *mut u8,
    string_buf_size: usize,
) -> *const u8 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(WS2_32_DLL, "inet_ntop", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(p_addr) || !is_valid_guest_mut_ptr(p_string_buf) {
        st.set_wsa_error(WSAEFAULT);
        return ptr::null();
    }
    let formatted = match family {
        AF_INET => {
            // SAFETY: Caller supplies readable 4-byte `in_addr`.
            let ip4 = unsafe { [ptr::read(p_addr), *p_addr.add(1), *p_addr.add(2), *p_addr.add(3)] };
            format_ipv4(ip4)
        }
        AF_INET6 => {
            let mut ip6 = [0u8; 16];
            // SAFETY: Caller supplies readable 16-byte `in6_addr`.
            unsafe { ptr::copy_nonoverlapping(p_addr, ip6.as_mut_ptr(), 16) };
            format_ipv6_rfc5952(ip6)
        }
        _ => {
            st.set_wsa_error(WSAEAFNOSUPPORT);
            return ptr::null();
        }
    };
    let bytes = formatted.as_bytes();
    if string_buf_size <= bytes.len() {
        st.set_wsa_error(ERROR_INSUFFICIENT_BUFFER as i32);
        return ptr::null();
    }
    // SAFETY: `string_buf_size > bytes.len()` and `p_string_buf` is writable.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), p_string_buf, bytes.len());
        *p_string_buf.add(bytes.len()) = 0;
    }
    st.set_wsa_error(WSA_SUCCESS);
    p_string_buf.cast_const()
});

// ---- 4. ole32.dll Helpers ----

batch4_abi_fn!(pub hle_ole_initialize(pv_reserved: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    ctx.godot_batch4
        .record_call(OLE32_DLL, "OleInitialize", HleCallDisposition::Handled);
    if !pv_reserved.is_null() {
        return E_INVALIDARG;
    }
    let hr = ctx
        .com
        .co_initialize_ex(ptr::null_mut(), COINIT_APARTMENTTHREADED_FLAG, ctx.recorder());
    if hr >= 0 {
        TLS_OLE_INIT_DEPTH.with(|c| c.set(c.get().saturating_add(1)));
    }
    hr
});

batch4_abi_fn!(pub hle_ole_uninitialize() -> () {
    let ctx = default_os_ext();
    ctx.godot_batch4
        .record_call(OLE32_DLL, "OleUninitialize", HleCallDisposition::Handled);
    let was_init = TLS_OLE_INIT_DEPTH.with(|c| {
        let cur = c.get();
        if cur > 0 {
            c.set(cur - 1);
            true
        } else {
            false
        }
    });
    if was_init {
        ctx.com.co_uninitialize(ctx.recorder());
    }
});

batch4_abi_fn!(pub hle_ole_register_drag_drop(
    hwnd: *mut c_void,
    p_drop_target: *mut c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(OLE32_DLL, "RegisterDragDrop", HleCallDisposition::Handled);
    if hwnd.is_null() {
        return DRAGDROP_E_INVALIDHWND;
    }
    if p_drop_target.is_null() {
        return E_INVALIDARG;
    }
    let mut map = st
        .drag_drop_targets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.contains_key(&(hwnd as usize)) {
        return DRAGDROP_E_ALREADYREGISTERED;
    }
    map.insert(hwnd as usize, p_drop_target as usize);
    S_OK
});

batch4_abi_fn!(pub hle_ole_revoke_drag_drop(hwnd: *mut c_void) -> i32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(OLE32_DLL, "RevokeDragDrop", HleCallDisposition::Handled);
    if hwnd.is_null() {
        return DRAGDROP_E_INVALIDHWND;
    }
    let removed = st
        .drag_drop_targets
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(hwnd as usize))
        .is_some();
    if removed {
        S_OK
    } else {
        DRAGDROP_E_NOTREGISTERED
    }
});

batch4_abi_fn!(pub hle_ole_release_stg_medium(pmedium: *mut StgMedium) -> () {
    let ctx = default_os_ext();
    ctx.godot_batch4
        .record_call(OLE32_DLL, "ReleaseStgMedium", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pmedium) {
        return;
    }
    // SAFETY: Caller passes writable 24-byte `STGMEDIUM`.
    let med = unsafe { ptr::read_unaligned(pmedium) };
    if med.tymed == 1 && !med.payload.is_null() && ctx.com.is_tracked_ptr(med.payload) {
        // Free tracked `CoTaskMem` allocation safely when `pUnkForRelease` is null.
        if med.p_unk_for_release.is_null() {
            ctx.com.task_mem_free(med.payload, ctx.recorder());
        }
    }
    // SAFETY: Clear struct fields after release to prevent double-free by callers.
    unsafe {
        ptr::write_unaligned(
            pmedium,
            StgMedium {
                tymed: 0,
                payload: ptr::null_mut(),
                p_unk_for_release: ptr::null_mut(),
            },
        );
    }
});

// ---- 5. ntdll.dll Helpers ----

batch4_abi_fn!(pub hle_nt_query_information_file(
    file_handle: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *mut u8,
    length: u32,
    file_information_class: u32,
) -> i32 {
    let st = &default_os_ext().godot_batch4;
    st.record_call(
        NTDLL_DLL,
        "NtQueryInformationFile",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(io_status_block) || !is_valid_guest_mut_ptr(file_information) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let h = file_handle as usize as u64;
    if h == 0 || h == u64::MAX {
        // SAFETY: `io_status_block` is writable.
        unsafe { *io_status_block = [NTSTATUS_INVALID_HANDLE as i64 as u64, 0] };
        return NTSTATUS_INVALID_HANDLE;
    }

    let meta_opt = if let Some(hooks) = active_hooks() {
        (hooks.query_open_file_info)(h)
    } else {
        st.test_file_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h)
            .copied()
    };

    let Some(meta) = meta_opt else {
        let status = if active_hooks().is_some() {
            NTSTATUS_INVALID_HANDLE
        } else {
            NTSTATUS_NOT_IMPLEMENTED
        };
        // SAFETY: `io_status_block` is writable.
        unsafe { *io_status_block = [status as i64 as u64, 0] };
        return status;
    };

    match file_information_class {
        FILE_BASIC_INFORMATION => {
            if (length as usize) < 40 {
                // SAFETY: `io_status_block` is writable.
                unsafe { *io_status_block = [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0] };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            // SAFETY: Caller supplies at least 40 writable bytes in `file_information`.
            let buf = unsafe { std::slice::from_raw_parts_mut(file_information, 40) };
            buf.fill(0);
            buf[0..8].copy_from_slice(&meta.created_100ns.to_le_bytes());
            buf[8..16].copy_from_slice(&meta.accessed_100ns.to_le_bytes());
            buf[16..24].copy_from_slice(&meta.modified_100ns.to_le_bytes());
            buf[24..32].copy_from_slice(&meta.modified_100ns.to_le_bytes());
            let attrs = if meta.is_dir {
                FILE_ATTRIBUTE_DIRECTORY
            } else {
                FILE_ATTRIBUTE_ARCHIVE
            };
            buf[32..36].copy_from_slice(&attrs.to_le_bytes());
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [0, 40] };
            NTSTATUS_SUCCESS
        }
        FILE_STANDARD_INFORMATION => {
            if (length as usize) < 24 {
                // SAFETY: `io_status_block` is writable.
                unsafe { *io_status_block = [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0] };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            // SAFETY: Caller supplies at least 24 writable bytes in `file_information`.
            let buf = unsafe { std::slice::from_raw_parts_mut(file_information, 24) };
            buf.fill(0);
            let alloc_sz = meta.size.div_ceil(4096).saturating_mul(4096);
            buf[0..8].copy_from_slice(&alloc_sz.to_le_bytes());
            buf[8..16].copy_from_slice(&meta.size.to_le_bytes());
            buf[16..20].copy_from_slice(&1u32.to_le_bytes());
            buf[20] = u8::from(meta.delete_on_close);
            buf[21] = u8::from(meta.is_dir);
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [0, 24] };
            NTSTATUS_SUCCESS
        }
        FILE_POSITION_INFORMATION => {
            if (length as usize) < 8 {
                // SAFETY: `io_status_block` is writable.
                unsafe { *io_status_block = [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0] };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            // SAFETY: Caller supplies at least 8 writable bytes in `file_information`.
            let buf = unsafe { std::slice::from_raw_parts_mut(file_information, 8) };
            buf.copy_from_slice(&meta.cursor.to_le_bytes());
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [0, 8] };
            NTSTATUS_SUCCESS
        }
        FILE_END_OF_FILE_INFORMATION => {
            if (length as usize) < 8 {
                // SAFETY: `io_status_block` is writable.
                unsafe { *io_status_block = [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0] };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            // SAFETY: Caller supplies at least 8 writable bytes in `file_information`.
            let buf = unsafe { std::slice::from_raw_parts_mut(file_information, 8) };
            buf.copy_from_slice(&meta.size.to_le_bytes());
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [0, 8] };
            NTSTATUS_SUCCESS
        }
        FILE_ACCESS_INFORMATION => {
            if (length as usize) < 4 {
                // SAFETY: `io_status_block` is writable.
                unsafe { *io_status_block = [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0] };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            // SAFETY: Caller supplies at least 4 writable bytes in `file_information`.
            let buf = unsafe { std::slice::from_raw_parts_mut(file_information, 4) };
            let access = if meta.access_mask != 0 {
                meta.access_mask
            } else {
                0x0012_019F
            };
            buf.copy_from_slice(&access.to_le_bytes());
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [0, 4] };
            NTSTATUS_SUCCESS
        }
        FILE_MODE_INFORMATION => {
            if (length as usize) < 4 {
                // SAFETY: `io_status_block` is writable.
                unsafe { *io_status_block = [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0] };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            // SAFETY: Caller supplies at least 4 writable bytes in `file_information`.
            let buf = unsafe { std::slice::from_raw_parts_mut(file_information, 4) };
            buf.copy_from_slice(&meta.mode_flags.to_le_bytes());
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [0, 4] };
            NTSTATUS_SUCCESS
        }
        FILE_ALL_INFORMATION => {
            // Fixed header is 100 bytes (Basic 40 + Standard 24 + Internal 8 + Ea 4
            // + Access 4 + Position 8 + Mode 4 + Alignment 4 + NameLength 4).
            const ALL_HEADER_LEN: usize = 100;
            let cap = length as usize;
            if cap < ALL_HEADER_LEN {
                // SAFETY: `io_status_block` is writable.
                unsafe { *io_status_block = [STATUS_INFO_LENGTH_MISMATCH as i64 as u64, 0] };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            let write_len = cap.min(104);
            // SAFETY: Caller supplies at least `write_len` writable bytes in `file_information`.
            let buf = unsafe { std::slice::from_raw_parts_mut(file_information, write_len) };
            buf.fill(0);
            let attrs = if meta.is_dir {
                FILE_ATTRIBUTE_DIRECTORY
            } else {
                FILE_ATTRIBUTE_ARCHIVE
            };
            let alloc_sz = meta.size.div_ceil(4096).saturating_mul(4096);
            let access = if meta.access_mask != 0 {
                meta.access_mask
            } else {
                0x0012_019F
            };
            // BasicInformation [0..40]
            buf[0..8].copy_from_slice(&meta.created_100ns.to_le_bytes());
            buf[8..16].copy_from_slice(&meta.accessed_100ns.to_le_bytes());
            buf[16..24].copy_from_slice(&meta.modified_100ns.to_le_bytes());
            buf[24..32].copy_from_slice(&meta.modified_100ns.to_le_bytes());
            buf[32..36].copy_from_slice(&attrs.to_le_bytes());
            // StandardInformation [40..64]
            buf[40..48].copy_from_slice(&alloc_sz.to_le_bytes());
            buf[48..56].copy_from_slice(&meta.size.to_le_bytes());
            buf[56..60].copy_from_slice(&1u32.to_le_bytes());
            buf[60] = u8::from(meta.delete_on_close);
            buf[61] = u8::from(meta.is_dir);
            // InternalInformation [64..72]
            buf[64..72].copy_from_slice(&h.to_le_bytes());
            // AccessInformation [76..80]
            buf[76..80].copy_from_slice(&access.to_le_bytes());
            // PositionInformation [80..88]
            buf[80..88].copy_from_slice(&meta.cursor.to_le_bytes());
            // ModeInformation [88..92]
            buf[88..92].copy_from_slice(&meta.mode_flags.to_le_bytes());
            // AlignmentInformation [92..96] = 0, NameInformation.FileNameLength [96..100] = 0
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [0, ALL_HEADER_LEN as u64] };
            NTSTATUS_SUCCESS
        }
        _ => {
            // SAFETY: `io_status_block` is writable.
            unsafe { *io_status_block = [NTSTATUS_NOT_IMPLEMENTED as i64 as u64, 0] };
            NTSTATUS_NOT_IMPLEMENTED
        }
    }
});

/// Resolves Win64 ABI export function addresses for `godot_batch4` symbols.
pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (MSVCRT_DLL | UCRTBASE_DLL, "strtod") => hle_crt_strtod as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "strtoull") => hle_crt_strtoull as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "strtoll") => hle_crt_strtoll as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "atoi") => hle_crt_atoi as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "atol") => hle_crt_atol as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "atof") => hle_crt_atof as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "sscanf") => hle_crt_sscanf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "toupper") => hle_crt_toupper as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "isspace") => hle_crt_isspace as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "isdigit") => hle_crt_isdigit as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "isalpha") => hle_crt_isalpha as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "isalnum") => hle_crt_isalnum as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "strrchr") => hle_crt_strrchr as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL | "vcruntime140.dll", "strstr") => {
            hle_crt_strstr as *const () as usize
        }
        (MSVCRT_DLL | UCRTBASE_DLL, "_strnicmp" | "strnicmp") => {
            hle_crt_strnicmp as *const () as usize
        }

        (GDI32_DLL, "GetDeviceCaps") => hle_gdi32_get_device_caps as *const () as usize,
        (GDI32_DLL, "GetObjectW") => hle_gdi32_get_object_w as *const () as usize,
        (GDI32_DLL, "CreateFontIndirectW") => {
            hle_gdi32_create_font_indirect_w as *const () as usize
        }
        (GDI32_DLL, "CreateSolidBrush") => hle_gdi32_create_solid_brush as *const () as usize,
        (GDI32_DLL, "GetStockObject") => hle_gdi32_get_stock_object as *const () as usize,
        (GDI32_DLL, "SetBkMode") => hle_gdi32_set_bk_mode as *const () as usize,
        (GDI32_DLL, "SetTextColor") => hle_gdi32_set_text_color as *const () as usize,

        (WS2_32_DLL | WSOCK32_DLL, "WSAConnect") => hle_ws2_wsa_connect as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "getnameinfo") => hle_ws2_getnameinfo as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "inet_pton") => hle_ws2_inet_pton as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "inet_ntop") => hle_ws2_inet_ntop as *const () as usize,

        (OLE32_DLL, "OleInitialize") => hle_ole_initialize as *const () as usize,
        (OLE32_DLL, "OleUninitialize") => hle_ole_uninitialize as *const () as usize,
        (OLE32_DLL, "RegisterDragDrop") => hle_ole_register_drag_drop as *const () as usize,
        (OLE32_DLL, "RevokeDragDrop") => hle_ole_revoke_drag_drop as *const () as usize,
        (OLE32_DLL, "ReleaseStgMedium") => hle_ole_release_stg_medium as *const () as usize,

        (NTDLL_DLL, "NtQueryInformationFile") => {
            hle_nt_query_information_file as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::{lookup_win64_os_export, RPC_E_CHANGED_MODE, S_FALSE};
    use crate::winsock_sandbox::{SOCK_STREAM, WINSOCK_VERSION_2_2};
    use al_loader::ImportSymbol;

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

    #[test]
    fn resolver_and_export_lookup_cover_all_32_batch4_symbols() {
        let expected: &[(&str, &str)] = &[
            ("msvcrt.dll", "strtod"),
            ("ucrtbase.dll", "strtoull"),
            ("msvcrt.dll", "strtoll"),
            ("msvcrt.dll", "atoi"),
            ("msvcrt.dll", "atol"),
            ("msvcrt.dll", "atof"),
            ("ucrtbase.dll", "sscanf"),
            ("msvcrt.dll", "toupper"),
            ("msvcrt.dll", "isspace"),
            ("msvcrt.dll", "isdigit"),
            ("msvcrt.dll", "isalpha"),
            ("msvcrt.dll", "isalnum"),
            ("msvcrt.dll", "strrchr"),
            ("msvcrt.dll", "strstr"),
            ("ucrtbase.dll", "_strnicmp"),
            ("gdi32.dll", "GetDeviceCaps"),
            ("gdi32.dll", "GetObjectW"),
            ("gdi32.dll", "CreateFontIndirectW"),
            ("gdi32.dll", "CreateSolidBrush"),
            ("gdi32.dll", "GetStockObject"),
            ("gdi32.dll", "SetBkMode"),
            ("gdi32.dll", "SetTextColor"),
            ("ws2_32.dll", "WSAConnect"),
            ("ws2_32.dll", "getnameinfo"),
            ("ws2_32.dll", "inet_pton"),
            ("ws2_32.dll", "inet_ntop"),
            ("ole32.dll", "OleInitialize"),
            ("ole32.dll", "OleUninitialize"),
            ("ole32.dll", "RegisterDragDrop"),
            ("ole32.dll", "RevokeDragDrop"),
            ("ole32.dll", "ReleaseStgMedium"),
            ("ntdll.dll", "NtQueryInformationFile"),
        ];
        assert_eq!(expected.len(), 32);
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
    }

    #[test]
    fn crt_strtod_strtoull_strtoll_atoi_atol_atof_and_overflow_handling() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let f_strtod: abi_fn!(fn(*const u8, *mut *const u8) -> f64) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "strtod").unwrap() as usize)
        };
        let f_strtoull: abi_fn!(fn(*const u8, *mut *const u8, i32) -> u64) = unsafe {
            std::mem::transmute(lookup_win64_os_export("ucrtbase.dll", "strtoull").unwrap() as usize)
        };
        let f_strtoll: abi_fn!(fn(*const u8, *mut *const u8, i32) -> i64) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "strtoll").unwrap() as usize)
        };
        let f_strtol: abi_fn!(fn(*const u8, *mut *const u8, i32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "strtol").unwrap() as usize)
        };

        unsafe {
            let mut end = ptr::null();
            assert!((f_strtod(c"  -12.5e2px".as_ptr().cast(), &mut end) + 1250.0).abs() < 1e-12);
            assert_eq!(*end, b'p');

            assert!((f_strtod(c"0x1.8p3!".as_ptr().cast(), &mut end) - 12.0).abs() < 1e-12);
            assert_eq!(*end, b'!');

            assert_eq!(
                f_strtod(c"  +INFtail".as_ptr().cast(), &mut end),
                f64::INFINITY
            );
            assert_eq!(*end, b't');
            assert!(f_strtod(c"nan(abc)z".as_ptr().cast(), &mut end).is_nan());
            assert_eq!(*end, b'z');

            // Invalid exponent does not consume 'e'
            assert!((f_strtod(c"3.5exyz".as_ptr().cast(), &mut end) - 3.5).abs() < 1e-12);
            assert_eq!(*end, b'e');

            // Overflow and underflow set ERANGE
            default_os_ext().godot_batch4.set_errno(0);
            assert_eq!(f_strtod(c"1e500".as_ptr().cast(), &mut end), f64::INFINITY);
            assert_eq!(default_os_ext().godot_batch4.last_errno(), ERANGE);
            default_os_ext().godot_batch4.set_errno(0);
            assert_eq!(f_strtod(c"1e-400".as_ptr().cast(), &mut end), 0.0);
            assert_eq!(default_os_ext().godot_batch4.last_errno(), ERANGE);
            assert!((f_strtod(c"-0x1.0p-2".as_ptr().cast(), &mut end) + 0.25).abs() < 1e-12);
            let bad = c"abc".as_ptr().cast::<u8>();
            assert_eq!(f_strtod(bad, &mut end), 0.0);
            assert_eq!(end, bad);

            // strtoull & strtoll
            assert_eq!(f_strtoull(c"  0xyz".as_ptr().cast(), &mut end, 0), 0);
            assert_eq!(*end, b'x');
            assert_eq!(
                f_strtoull(c"  0xdeadbeef_cafebabeZ".as_ptr().cast(), &mut end, 0),
                0xDEAD_BEEFu64
            );
            assert_eq!(*end, b'_');
            assert_eq!(
                f_strtoull(c"  0xdeadbeefcafebabeZ".as_ptr().cast(), &mut end, 0),
                0xDEAD_BEEF_CAFE_BABEu64
            );
            assert_eq!(*end, b'Z');
            assert_eq!(f_strtoull(c"-1".as_ptr().cast(), &mut end, 10), u64::MAX);

            default_os_ext().godot_batch4.set_errno(0);
            assert_eq!(
                f_strtoull(c"999999999999999999999999".as_ptr().cast(), &mut end, 10),
                u64::MAX
            );
            assert_eq!(default_os_ext().godot_batch4.last_errno(), ERANGE);

            assert_eq!(
                f_strtoll(c"-9223372036854775808".as_ptr().cast(), &mut end, 10),
                i64::MIN
            );
            default_os_ext().godot_batch4.set_errno(0);
            assert_eq!(
                f_strtoll(c"-9223372036854775809".as_ptr().cast(), &mut end, 10),
                i64::MIN
            );
            assert_eq!(default_os_ext().godot_batch4.last_errno(), ERANGE);

            // Cross-check sibling strtol (LLP64 32-bit long) and atoi/atol/atof
            assert_eq!(f_strtol(c"  +77".as_ptr().cast(), &mut end, 10), 77);
            assert_eq!(hle_crt_atoi(c"  -4096abc".as_ptr().cast()), -4096);
            assert_eq!(hle_crt_atol(c"  1048576".as_ptr().cast()), 1_048_576);
            assert!((hle_crt_atof(c"  0.125".as_ptr().cast()) - 0.125).abs() < 1e-12);
        }
    }

    #[test]
    fn crt_sscanf_ctype_and_strrchr_strstr_strnicmp_and_trig() {
        unsafe {
            // sscanf multi-field parsing (ints, hex, float, string, scanset, %n)
            let mut a = 0i32;
            let mut b = 0u32;
            let mut c = 0.0f64;
            let mut word = [0u8; 32];
            let mut n_read = 0i32;
            let matched = hle_crt_sscanf(
                c"v=42 hex=0x2A f=3.25 tag:godot_48!".as_ptr().cast(),
                c"v=%d hex=%x f=%lf tag:%[^!]!%n".as_ptr().cast(),
                (&raw mut a) as usize as u64,
                (&raw mut b) as usize as u64,
                (&raw mut c) as usize as u64,
                word.as_mut_ptr() as usize as u64,
                (&raw mut n_read) as usize as u64,
                0,
                0,
                0,
            );
            assert_eq!(matched, 4);
            assert_eq!(a, 42);
            assert_eq!(b, 0x2A);
            assert!((c - 3.25).abs() < 1e-12);
            assert_eq!(
                read_cstr_bounded(word.as_ptr(), 32).as_deref(),
                Some("godot_48")
            );
            assert_eq!(n_read, 34);
            assert_eq!(
                hle_crt_sscanf(
                    c"".as_ptr().cast(),
                    c"%d".as_ptr().cast(),
                    (&raw mut a) as usize as u64,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0
                ),
                -1
            );

            // sscanf: %*d suppression, %i auto-base, %3s bounded, %2c raw chars
            let mut oct_v = 0i32;
            let mut s3 = [0xFFu8; 8];
            let mut c2 = [0u8; 2];
            let matched2 = hle_crt_sscanf(
                c"999 077 hello XY".as_ptr().cast(),
                c"%*d %i %3s %2c".as_ptr().cast(),
                (&raw mut oct_v) as usize as u64,
                s3.as_mut_ptr() as usize as u64,
                c2.as_mut_ptr() as usize as u64,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(matched2, 3);
            assert_eq!(oct_v, 63);
            assert_eq!(&s3[..4], b"hel\0");
            assert_eq!(&c2, b"lo");

            // ctype helpers
            assert_eq!(hle_crt_toupper(b'm' as i32), b'M' as i32);
            assert_eq!(hle_crt_toupper(-1), -1);
            assert_ne!(hle_crt_isspace(b'\t' as i32), 0);
            assert_eq!(hle_crt_isspace(b'a' as i32), 0);
            assert_ne!(hle_crt_isdigit(b'7' as i32), 0);
            assert_eq!(hle_crt_isdigit(b'x' as i32), 0);
            assert_ne!(hle_crt_isalpha(b'Z' as i32), 0);
            assert_eq!(hle_crt_isalpha(b'9' as i32), 0);
            assert_ne!(hle_crt_isalnum(b'9' as i32), 0);
            assert_eq!(hle_crt_isalnum(b'_' as i32), 0);

            // strrchr / strstr / _strnicmp
            let path = b"assets/shaders/main.hlsl\0";
            let last_slash = hle_crt_strrchr(path.as_ptr(), b'/' as i32);
            assert_eq!(last_slash as usize - path.as_ptr() as usize, 14);
            let nul_ptr = hle_crt_strrchr(path.as_ptr(), 0);
            assert_eq!(nul_ptr as usize - path.as_ptr() as usize, 24);
            assert!(hle_crt_strrchr(path.as_ptr(), b'?' as i32).is_null());

            let found = hle_crt_strstr(path.as_ptr(), c"shaders".as_ptr().cast());
            assert_eq!(found as usize - path.as_ptr() as usize, 7);
            assert_eq!(
                hle_crt_strstr(path.as_ptr(), c"".as_ptr().cast()),
                path.as_ptr().cast_mut()
            );
            assert!(hle_crt_strstr(path.as_ptr(), c"missing".as_ptr().cast()).is_null());

            assert_eq!(
                hle_crt_strnicmp(
                    c"AnotherLayer_DX12".as_ptr().cast(),
                    c"anotherlayer_vk".as_ptr().cast(),
                    12,
                ),
                0
            );
            assert!(hle_crt_strnicmp(c"alpha".as_ptr().cast(), c"BETA".as_ptr().cast(), 4,) < 0);

            // Sibling trig export sanity check via lookup_win64_os_export
            let f_atan: abi_fn!(fn(f64) -> f64) =
                std::mem::transmute(lookup_win64_os_export("msvcrt.dll", "atan").unwrap() as usize);
            assert!((f_atan(1.0) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
        }
    }

    #[test]
    fn gdi32_device_caps_stock_brush_font_get_object_and_dc_colors() {
        let f_caps: abi_fn!(fn(*mut c_void, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "GetDeviceCaps").unwrap() as usize,
            )
        };
        let f_stock: abi_fn!(fn(i32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "GetStockObject").unwrap() as usize,
            )
        };
        let f_brush: abi_fn!(fn(u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreateSolidBrush").unwrap() as usize,
            )
        };
        let f_font: abi_fn!(fn(*const LogFontW) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreateFontIndirectW").unwrap() as usize,
            )
        };
        let f_get_obj: abi_fn!(fn(*mut c_void, i32, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("gdi32.dll", "GetObjectW").unwrap() as usize)
        };

        unsafe {
            assert_eq!(f_caps(ptr::null_mut(), 8), 1920); // HORZRES
            assert_eq!(f_caps(ptr::null_mut(), 10), 1080); // VERTRES
            assert_eq!(f_caps(ptr::null_mut(), 12), 32); // BITSPIXEL
            assert_eq!(f_caps(ptr::null_mut(), 14), 1); // PLANES
            assert_eq!(f_caps(ptr::null_mut(), 88), 96); // LOGPIXELSX
            assert_eq!(f_caps(ptr::null_mut(), 90), 96); // LOGPIXELSY
            assert_eq!(f_caps(ptr::null_mut(), 116), 60); // VREFRESH
            assert_eq!(f_caps(ptr::null_mut(), 9999), 0);

            let stock_font = f_stock(STOCK_DEFAULT_GUI_FONT);
            assert!(!stock_font.is_null());
            assert_eq!(f_get_obj(stock_font, 0, ptr::null_mut()), 92);
            let mut lf_out = LogFontW::default();
            assert_eq!(f_get_obj(stock_font, 92, (&raw mut lf_out).cast()), 92);
            assert_eq!(lf_out.lf_weight, 400);
            let stock_white = f_stock(STOCK_WHITE_BRUSH);
            assert!(!stock_white.is_null());
            let mut lb_white = LogBrush::default();
            assert_eq!(f_get_obj(stock_white, 16, (&raw mut lb_white).cast()), 16);
            assert_eq!(lb_white.lb_style, BS_SOLID);
            assert_eq!(lb_white.lb_color, 0x00FF_FFFF);
            assert_eq!(
                f_get_obj(ptr::null_mut(), 16, (&raw mut lb_white).cast()),
                0
            );
            assert!(f_stock(999).is_null());

            let brush = f_brush(0x0033_6699);
            assert!(!brush.is_null());
            let mut lb_out = LogBrush::default();
            assert_eq!(f_get_obj(brush, 16, (&raw mut lb_out).cast()), 16);
            assert_eq!(lb_out.lb_style, BS_SOLID);
            assert_eq!(lb_out.lb_color, 0x0033_6699);

            let mut lf_in = LogFontW {
                lf_height: -24,
                lf_weight: 700,
                lf_italic: 1,
                ..LogFontW::default()
            };
            let face: Vec<u16> = "Consolas".encode_utf16().collect();
            lf_in.lf_face_name[..face.len()].copy_from_slice(&face);
            let hfont = f_font(&lf_in);
            assert!(!hfont.is_null());
            let mut lf_got = LogFontW::default();
            assert_eq!(f_get_obj(hfont, 92, (&raw mut lf_got).cast()), 92);
            assert_eq!(lf_got.lf_height, -24);
            assert_eq!(lf_got.lf_weight, 700);
            assert_eq!(lf_got.lf_italic, 1);

            let hdc = 0x0002_1234usize as *mut c_void;
            assert_eq!(hle_gdi32_set_bk_mode(hdc, GDI_TRANSPARENT), GDI_OPAQUE);
            assert_eq!(hle_gdi32_set_bk_mode(hdc, GDI_OPAQUE), GDI_TRANSPARENT);
            assert_eq!(hle_gdi32_set_bk_mode(hdc, 99), 0);
            assert_eq!(hle_gdi32_set_text_color(hdc, 0x0011_2233), 0);
            assert_eq!(hle_gdi32_set_text_color(hdc, 0x0044_5566), 0x0011_2233);
            assert_eq!(
                hle_gdi32_set_text_color(ptr::null_mut(), 0),
                GDI_CLR_INVALID
            );
        }
    }

    #[test]
    fn ws2_inet_pton_ntop_getnameinfo_and_wsa_connect_sandbox() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        unsafe {
            // IPv4 inet_pton / inet_ntop roundtrip + leading-zero/invalid rejection
            let mut v4_bin = [0u8; 4];
            assert_eq!(
                hle_ws2_inet_pton(AF_INET, c"127.0.0.1".as_ptr().cast(), v4_bin.as_mut_ptr()),
                1
            );
            assert_eq!(v4_bin, [127, 0, 0, 1]);
            assert_eq!(
                hle_ws2_inet_pton(AF_INET, c"01.2.3.4".as_ptr().cast(), v4_bin.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_ws2_inet_pton(AF_INET, c"256.0.0.1".as_ptr().cast(), v4_bin.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_ws2_inet_pton(AF_INET, c"not.an.ip".as_ptr().cast(), v4_bin.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_ws2_inet_pton(AF_INET, c"1.2.3".as_ptr().cast(), v4_bin.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_ws2_inet_pton(AF_INET, c"1.2.3.4.5".as_ptr().cast(), v4_bin.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_ws2_inet_pton(AF_INET, c"".as_ptr().cast(), v4_bin.as_mut_ptr()),
                0
            );

            let mut str_buf = [0u8; 64];
            assert!(
                !hle_ws2_inet_ntop(AF_INET, v4_bin.as_ptr(), str_buf.as_mut_ptr(), 64).is_null()
            );
            assert_eq!(
                read_cstr_bounded(str_buf.as_ptr(), 64).as_deref(),
                Some("127.0.0.1")
            );
            // Too small buffer fails cleanly
            assert!(hle_ws2_inet_ntop(AF_INET, v4_bin.as_ptr(), str_buf.as_mut_ptr(), 4).is_null());

            // IPv6 inet_pton / inet_ntop (loopback, embedded IPv4, RFC 5952 compression, invalid)
            let mut v6_bin = [0u8; 16];
            assert_eq!(
                hle_ws2_inet_pton(AF_INET6, c"::1".as_ptr().cast(), v6_bin.as_mut_ptr()),
                1
            );
            assert_eq!(v6_bin, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
            assert!(
                !hle_ws2_inet_ntop(AF_INET6, v6_bin.as_ptr(), str_buf.as_mut_ptr(), 64).is_null()
            );
            assert_eq!(
                read_cstr_bounded(str_buf.as_ptr(), 64).as_deref(),
                Some("::1")
            );

            assert_eq!(
                hle_ws2_inet_pton(
                    AF_INET6,
                    c"2001:0db8:0000:0000:0001::192.0.2.33".as_ptr().cast(),
                    v6_bin.as_mut_ptr()
                ),
                1
            );
            assert_eq!(&v6_bin[12..16], &[192, 0, 2, 33]);
            assert!(
                !hle_ws2_inet_ntop(AF_INET6, v6_bin.as_ptr(), str_buf.as_mut_ptr(), 64).is_null()
            );
            assert_eq!(
                read_cstr_bounded(str_buf.as_ptr(), 64).as_deref(),
                Some("2001:db8::1:0:c000:221")
            );

            assert_eq!(
                hle_ws2_inet_pton(AF_INET6, c"1::2::3".as_ptr().cast(), v6_bin.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_ws2_inet_pton(AF_INET6, c":::".as_ptr().cast(), v6_bin.as_mut_ptr()),
                0
            );
            assert_eq!(
                hle_ws2_inet_pton(AF_INET6, c":1".as_ptr().cast(), v6_bin.as_mut_ptr()),
                0
            );
            // Single zero hextet is NOT shortened per RFC 5952
            assert_eq!(
                hle_ws2_inet_pton(
                    AF_INET6,
                    c"2001:db8:0:1:1:1:1:1".as_ptr().cast(),
                    v6_bin.as_mut_ptr()
                ),
                1
            );
            assert!(
                !hle_ws2_inet_ntop(AF_INET6, v6_bin.as_ptr(), str_buf.as_mut_ptr(), 64).is_null()
            );
            assert_eq!(
                read_cstr_bounded(str_buf.as_ptr(), 64).as_deref(),
                Some("2001:db8:0:1:1:1:1:1")
            );
            // Unspecified :: roundtrip
            assert_eq!(
                hle_ws2_inet_pton(AF_INET6, c"::".as_ptr().cast(), v6_bin.as_mut_ptr()),
                1
            );
            assert!(
                !hle_ws2_inet_ntop(AF_INET6, v6_bin.as_ptr(), str_buf.as_mut_ptr(), 64).is_null()
            );
            assert_eq!(
                read_cstr_bounded(str_buf.as_ptr(), 64).as_deref(),
                Some("::")
            );
            assert_eq!(
                hle_ws2_inet_pton(99, c"::1".as_ptr().cast(), v6_bin.as_mut_ptr()),
                SOCKET_ERROR
            );

            // getnameinfo: loopback succeeds, external IP blocked
            let mut sa4_loop = [0u8; 16];
            sa4_loop[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
            sa4_loop[2..4].copy_from_slice(&8080u16.to_be_bytes());
            sa4_loop[4..8].copy_from_slice(&[127, 0, 0, 1]);
            let mut host_buf = [0u8; 64];
            let mut svc_buf = [0u8; 16];
            assert_eq!(
                hle_ws2_getnameinfo(
                    sa4_loop.as_ptr(),
                    16,
                    host_buf.as_mut_ptr(),
                    64,
                    svc_buf.as_mut_ptr(),
                    16,
                    0
                ),
                0
            );
            assert_eq!(
                read_cstr_bounded(host_buf.as_ptr(), 64).as_deref(),
                Some("localhost")
            );
            assert_eq!(
                read_cstr_bounded(svc_buf.as_ptr(), 16).as_deref(),
                Some("8080")
            );
            assert_eq!(
                hle_ws2_getnameinfo(
                    sa4_loop.as_ptr(),
                    16,
                    host_buf.as_mut_ptr(),
                    64,
                    ptr::null_mut(),
                    0,
                    NI_NUMERICHOST
                ),
                0
            );
            assert_eq!(
                read_cstr_bounded(host_buf.as_ptr(), 64).as_deref(),
                Some("127.0.0.1")
            );

            let mut sa4_ext = sa4_loop;
            sa4_ext[4..8].copy_from_slice(&[8, 8, 8, 8]);
            assert_eq!(
                hle_ws2_getnameinfo(
                    sa4_ext.as_ptr(),
                    16,
                    host_buf.as_mut_ptr(),
                    64,
                    ptr::null_mut(),
                    0,
                    0
                ),
                WSAEHOSTUNREACH
            );

            // WSAConnect loopback-only sandbox
            let st = &default_os_ext().godot_batch4;
            let rec = &st.fallback_recorder;
            st.standalone_winsock()
                .wsa_startup(WINSOCK_VERSION_2_2, rec)
                .unwrap();
            let sock = st.standalone_winsock().socket(AF_INET, SOCK_STREAM, 6, rec);
            assert_eq!(
                hle_ws2_wsa_connect(
                    sock as usize,
                    sa4_ext.as_ptr(),
                    16,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                ),
                SOCKET_ERROR
            );
            assert_eq!(st.last_wsa_error(), WSAEHOSTUNREACH);
            assert_eq!(
                hle_ws2_wsa_connect(
                    sock as usize,
                    sa4_loop.as_ptr(),
                    16,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                ),
                0
            );
            assert_eq!(st.standalone_winsock().closesocket(sock, rec), 0);
            assert_eq!(st.standalone_winsock().wsa_cleanup(rec), 0);
        }
    }

    #[test]
    fn ole32_initialize_drag_drop_release_stg_medium_and_nt_query_info() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        unsafe {
            assert_eq!(hle_ole_initialize(ptr::null_mut()), S_OK);
            assert_eq!(GodotBatch4State::current_thread_ole_depth(), 1);
            assert_eq!(hle_ole_initialize(ptr::null_mut()), S_FALSE);
            assert_eq!(GodotBatch4State::current_thread_ole_depth(), 2);
            hle_ole_uninitialize();
            assert_eq!(GodotBatch4State::current_thread_ole_depth(), 1);
            hle_ole_uninitialize();
            assert_eq!(GodotBatch4State::current_thread_ole_depth(), 0);

            // Verify COM apartment conflict detection (`RPC_E_CHANGED_MODE`)
            assert_eq!(
                default_os_ext()
                    .com
                    .co_initialize_ex(ptr::null_mut(), 0x0, None),
                S_OK
            );
            assert_eq!(hle_ole_initialize(ptr::null_mut()), RPC_E_CHANGED_MODE);
            assert_eq!(GodotBatch4State::current_thread_ole_depth(), 0);
            default_os_ext().com.co_uninitialize(None);

            let hwnd = 0x0001_5555usize as *mut c_void;
            let drop_target = 0x0002_6666usize as *mut c_void;
            assert_eq!(hle_ole_register_drag_drop(hwnd, drop_target), S_OK);
            assert_eq!(
                hle_ole_register_drag_drop(hwnd, drop_target),
                DRAGDROP_E_ALREADYREGISTERED
            );
            assert_eq!(hle_ole_revoke_drag_drop(hwnd), S_OK);
            assert_eq!(hle_ole_revoke_drag_drop(hwnd), DRAGDROP_E_NOTREGISTERED);

            let alloc_ptr = default_os_ext().com.task_mem_alloc(64, None);
            assert!(default_os_ext().com.is_tracked_ptr(alloc_ptr));
            let mut med = StgMedium {
                tymed: 1,
                payload: alloc_ptr,
                p_unk_for_release: ptr::null_mut(),
            };
            hle_ole_release_stg_medium(&mut med);
            assert_eq!(med.tymed, 0);
            assert!(med.payload.is_null());
            assert!(!default_os_ext().com.is_tracked_ptr(alloc_ptr));

            // NtQueryInformationFile
            let st = &default_os_ext().godot_batch4;
            let test_h = 0x5555_0001u64;
            st.register_test_file_meta(
                test_h,
                OpenFileBasicMeta {
                    size: 5000,
                    cursor: 128,
                    delete_on_close: true,
                    is_dir: false,
                    created_100ns: 100,
                    accessed_100ns: 200,
                    modified_100ns: 300,
                    access_mask: 0x0012_0089,
                    mode_flags: 0x20,
                },
            );
            let mut iosb = [0u64; 2];
            let mut std_info = [0u8; 24];
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    std_info.as_mut_ptr(),
                    24,
                    FILE_STANDARD_INFORMATION,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(iosb[1], 24);
            assert_eq!(u64::from_le_bytes(std_info[0..8].try_into().unwrap()), 8192);
            assert_eq!(
                u64::from_le_bytes(std_info[8..16].try_into().unwrap()),
                5000
            );
            assert_eq!(std_info[20], 1);

            let mut pos_info = [0u8; 8];
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    pos_info.as_mut_ptr(),
                    8,
                    FILE_POSITION_INFORMATION,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(u64::from_le_bytes(pos_info), 128);

            let mut basic_info = [0u8; 40];
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    basic_info.as_mut_ptr(),
                    40,
                    FILE_BASIC_INFORMATION,
                ),
                NTSTATUS_SUCCESS
            );
            let mut access_info = [0u8; 4];
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    access_info.as_mut_ptr(),
                    4,
                    FILE_ACCESS_INFORMATION,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(u32::from_le_bytes(access_info), 0x0012_0089);
            let mut mode_info = [0u8; 4];
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    mode_info.as_mut_ptr(),
                    4,
                    FILE_MODE_INFORMATION,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(u32::from_le_bytes(mode_info), 0x20);
            assert_eq!(
                u64::from_le_bytes(basic_info[0..8].try_into().unwrap()),
                100
            );
            assert_eq!(
                u32::from_le_bytes(basic_info[32..36].try_into().unwrap()),
                FILE_ATTRIBUTE_ARCHIVE
            );

            let mut eof_info = [0u8; 8];
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    eof_info.as_mut_ptr(),
                    8,
                    FILE_END_OF_FILE_INFORMATION,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(u64::from_le_bytes(eof_info), 5000);

            let mut all_info = [0u8; 104];
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    all_info.as_mut_ptr(),
                    all_info.len() as u32,
                    FILE_ALL_INFORMATION,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(iosb[1], 100);
            assert_eq!(
                u64::from_le_bytes(all_info[48..56].try_into().unwrap()),
                5000
            );
            assert_eq!(u32::from_le_bytes(all_info[56..60].try_into().unwrap()), 1);
            assert_eq!(
                u64::from_le_bytes(all_info[64..72].try_into().unwrap()),
                test_h
            );
            assert_eq!(
                u64::from_le_bytes(all_info[80..88].try_into().unwrap()),
                128
            );
            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    all_info.as_mut_ptr(),
                    64,
                    FILE_ALL_INFORMATION,
                ),
                STATUS_INFO_LENGTH_MISMATCH
            );

            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    std_info.as_mut_ptr(),
                    4,
                    FILE_STANDARD_INFORMATION,
                ),
                STATUS_INFO_LENGTH_MISMATCH
            );

            assert_eq!(
                hle_nt_query_information_file(
                    test_h as usize as *mut c_void,
                    &mut iosb,
                    std_info.as_mut_ptr(),
                    24,
                    999,
                ),
                NTSTATUS_NOT_IMPLEMENTED
            );
            assert_eq!(
                hle_nt_query_information_file(
                    ptr::null_mut(),
                    &mut iosb,
                    std_info.as_mut_ptr(),
                    24,
                    FILE_STANDARD_INFORMATION,
                ),
                NTSTATUS_INVALID_HANDLE
            );
            st.unregister_test_file_meta(test_h);
        }
    }
}
