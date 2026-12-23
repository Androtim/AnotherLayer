//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_ext`) closing real Win32 GUI,
//! GDI, User32, DWM, DirectComposition, SetupAPI, WinMM, and CRT gaps surfaced while
//! bringing up unmodified permissive open-source Win64 desktop GUI applications on Linux:
//! - `riconpacker.exe`, `rguilayout.exe`, `rguistyler.exe`, `rfxgen.exe` (Zlib, raylib/raygui)
//! - `neovide.exe` (MIT, Rust GUI editor)
//! - `lite-xl.exe` (MIT, SDL2/C+Lua desktop code editor)
//! - `lite.exe` + sidecar `SDL2.dll` (MIT / Zlib, C+Lua desktop code editor)
//!
//! Zero external crates, zero host registry/device escapes, zero GPU dependencies, and
//! pure Rust `std` only. Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::{
    default_os_ext, lookup_win64_os_export, read_cstr_bounded, read_wstr_bounded,
    ERROR_ACCESS_DENIED, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
    E_INVALIDARG, E_POINTER, NTSTATUS_INVALID_PARAMETER, NTSTATUS_SUCCESS, S_OK,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::path::{Component, Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const DCOMP_DLL: &str = "dcomp.dll";
const DWMAPI_DLL: &str = "dwmapi.dll";
const GDI32_DLL: &str = "gdi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const RPCRT4_DLL: &str = "rpcrt4.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";
const SHELL32_DLL: &str = "shell32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";
const UXTHEME_DLL: &str = "uxtheme.dll";
const WINHTTP_DLL: &str = "winhttp.dll";
const WINMM_DLL: &str = "winmm.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_CSTR_LEN: usize = 32_768;
const MAX_WSTR_UNITS: usize = 16_384;
const ERROR_FILE_NOT_FOUND_UINT: u32 = 2;
const ERROR_OLD_WIN_VERSION: u32 = 1150;
const NTSTATUS_REVISION_MISMATCH: i32 = 0xC000_0059u32 as i32;

const MMSYSERR_NOERROR: u32 = 0;
const MMSYSERR_BADDEVICEID: u32 = 2;
const MMSYSERR_INVALHANDLE: u32 = 5;
const MMSYSERR_INVALPARAM: u32 = 11;

const DWM_TIMING_INFO_SIZE: usize = 292;
const _S_IFDIR: u16 = 0x4000;
const _S_IFREG: u16 = 0x8000;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const EOF_VAL: i32 = -1;

const ICON_HANDLE_BASE: usize = 0x4943_0001;
const FONT_HANDLE_BASE: usize = 0x464E_0001;
const PEN_HANDLE_BASE: usize = 0x504E_0001;
const FIND64_HANDLE_BASE: usize = 0x4636_0001;
const ACCEL_HANDLE_BASE: usize = 0x4143_0001;
const SCREEN_DC_HANDLE: usize = 0x0002_0001;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_INVALID_MENU_HANDLE: u32 = 1401;
const ERROR_INVALID_ACCEL_HANDLE: u32 = 1404;
const MF_GRAYED: u32 = 0x0001;
const MF_DISABLED: u32 = 0x0002;
const MF_BITMAP: u32 = 0x0004;
const MF_CHECKED: u32 = 0x0008;
const MF_POPUP: u32 = 0x0010;
const MF_OWNERDRAW: u32 = 0x0100;
const MF_SEPARATOR: u32 = 0x0800;
const MFS_DISABLED: u32 = 0x0003;
const MFS_CHECKED: u32 = 0x0008;
const MENUBARINFO_SIZE: u32 = 48;
const OBJID_MENU: i32 = -3;
const OBJID_SYSMENU: i32 = -1;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
    static THREAD_ERRNO: Cell<i32> = const { Cell::new(0) };
}

#[cfg(target_arch = "x86_64")]
macro_rules! gui_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! gui_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type VerifyVersionInfoWFn = unsafe extern "win64" fn(*mut c_void, u32, u64) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type VerifyVersionInfoWFn = unsafe extern "system" fn(*mut c_void, u32, u64) -> i32;

/// Win32 `RECT` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GuiRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

const _: () = assert!(std::mem::size_of::<GuiRect>() == 16);

/// MSVC `_stat` / `_stat32` layout (36 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrtStat32 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: i16,
    pub st_rdev: u32,
    pub st_size: i32,
    pub st_atime: i32,
    pub st_mtime: i32,
    pub st_ctime: i32,
}

const _: () = assert!(std::mem::size_of::<CrtStat32>() == 36);

/// MSVC `struct __finddata64_t` layout (`corecrt_io.h`, 304 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FindData64 {
    pub attrib: u32,
    pub _pad0: u32,
    pub time_create: i64,
    pub time_access: i64,
    pub time_write: i64,
    pub size: i64,
    pub name: [u8; 260],
    pub _pad1: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<FindData64>() == 304);

impl Default for FindData64 {
    fn default() -> Self {
        Self {
            attrib: 0,
            _pad0: 0,
            time_create: 0,
            time_access: 0,
            time_write: 0,
            size: 0,
            name: [0; 260],
            _pad1: [0; 4],
        }
    }
}

/// Tracked logical icon allocated by `CreateIcon`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuiIconRecord {
    pub width: i32,
    pub height: i32,
    pub planes: u8,
    pub bits_pixel: u8,
    pub and_len: usize,
    pub xor_len: usize,
}

/// Tracked logical font allocated by `CreateFontW`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuiFontRecord {
    pub height: i32,
    pub width: i32,
    pub weight: i32,
    pub italic: bool,
    pub face_name: String,
}

/// Tracked logical pen allocated by `CreatePen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuiPenRecord {
    pub style: i32,
    pub width: i32,
    pub color: u32,
}

#[derive(Debug, Clone)]
struct Find64Cursor {
    entries: Vec<FindData64>,
    next_index: usize,
}

/// Thread-safe state backing `gui_apps_ext`.
#[derive(Debug)]
pub struct GuiAppsExtState {
    next_icon: AtomicUsize,
    next_font: AtomicUsize,
    next_pen: AtomicUsize,
    next_find64: AtomicUsize,
    next_accel: AtomicUsize,
    icons: Mutex<BTreeMap<usize, GuiIconRecord>>,
    fonts: Mutex<BTreeMap<usize, GuiFontRecord>>,
    pens: Mutex<BTreeMap<usize, GuiPenRecord>>,
    invalidated_hwnds: Mutex<BTreeMap<usize, Option<GuiRect>>>,
    dirty_all_hwnds: Mutex<BTreeSet<usize>>,
    find64_handles: Mutex<BTreeMap<usize, Find64Cursor>>,
    window_menus: Mutex<BTreeMap<usize, usize>>,
    accel_tables: Mutex<BTreeMap<usize, Vec<[u8; 6]>>>,
    draw_rect_calls: AtomicU64,
    ext_text_out_calls: AtomicU64,
    vfs: RwLock<Option<Arc<VfsRouter>>>,
    recorder: RwLock<Option<Arc<FlightRecorder>>>,
    call_counts: Mutex<BTreeMap<(String, String), (u64, HleCallDisposition)>>,
}

impl Default for GuiAppsExtState {
    fn default() -> Self {
        Self::new()
    }
}

impl GuiAppsExtState {
    /// Creates a fresh sandboxed [`GuiAppsExtState`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_icon: AtomicUsize::new(ICON_HANDLE_BASE),
            next_font: AtomicUsize::new(FONT_HANDLE_BASE),
            next_pen: AtomicUsize::new(PEN_HANDLE_BASE),
            next_find64: AtomicUsize::new(FIND64_HANDLE_BASE),
            next_accel: AtomicUsize::new(ACCEL_HANDLE_BASE),
            icons: Mutex::new(BTreeMap::new()),
            fonts: Mutex::new(BTreeMap::new()),
            pens: Mutex::new(BTreeMap::new()),
            invalidated_hwnds: Mutex::new(BTreeMap::new()),
            dirty_all_hwnds: Mutex::new(BTreeSet::new()),
            find64_handles: Mutex::new(BTreeMap::new()),
            window_menus: Mutex::new(BTreeMap::new()),
            accel_tables: Mutex::new(BTreeMap::new()),
            draw_rect_calls: AtomicU64::new(0),
            ext_text_out_calls: AtomicU64::new(0),
            vfs: RwLock::new(None),
            recorder: RwLock::new(None),
            call_counts: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches an optional sandboxed [`VfsRouter`] for `_wfullpath`, `_wstat`, `_chdir`, and `_findfirst64`.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call diagnostics.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Detaches runtime hooks (used by teardown and parallel test isolation guards).
    pub fn detach_runtime_hooks(&self) {
        *self
            .vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Clears tracked handles and counters (for test isolation).
    pub fn reset_tracked_state(&self) {
        self.icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.fonts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.pens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.invalidated_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.dirty_all_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.find64_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.window_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.accel_tables
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.draw_rect_calls.store(0, Ordering::Relaxed);
        self.ext_text_out_calls.store(0, Ordering::Relaxed);
    }

    /// Returns the last error recorded by `gui_apps_ext` on this thread.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        THREAD_LAST_ERROR.with(Cell::get)
    }

    /// Returns the menu handle attached via `SetMenu(hwnd, hmenu)` (or `0` if none).
    #[must_use]
    pub fn window_menu(&self, hwnd: usize) -> usize {
        self.window_menus
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
            .unwrap_or(0)
    }

    fn set_last_error(&self, err: u32) {
        THREAD_LAST_ERROR.with(|c| c.set(err));
    }

    fn set_errno(&self, err: i32) {
        THREAD_ERRNO.with(|c| c.set(err));
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        let mut counts = self
            .call_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = counts
            .entry((dll.to_owned(), sym.to_owned()))
            .or_insert((0, disp));
        entry.0 = entry.0.saturating_add(1);
        drop(counts);
        if let Some(rec) = self
            .recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    /// Returns the count of tracked logical fonts.
    #[must_use]
    pub fn font_count(&self) -> usize {
        self.fonts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of tracked logical pens.
    #[must_use]
    pub fn pen_count(&self) -> usize {
        self.pens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of tracked logical icons.
    #[must_use]
    pub fn icon_count(&self) -> usize {
        self.icons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns whether `hwnd` currently has a pending invalidated region.
    #[must_use]
    pub fn is_hwnd_invalidated(&self, hwnd: usize) -> bool {
        self.invalidated_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hwnd)
    }

    /// Atomically drains pending `InvalidateRect` window handles and reports
    /// whether `InvalidateRect(NULL, ...)` requested repainting all live windows.
    #[must_use]
    pub fn take_invalidated_hwnds(&self) -> (Vec<usize>, bool) {
        let mut map = self
            .invalidated_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hwnds: Vec<usize> = map.keys().copied().collect();
        map.clear();
        let mut all = self
            .dirty_all_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dirty_all = !all.is_empty();
        all.clear();
        (hwnds, dirty_all)
    }

    /// Returns total `gdi32.dll!Rectangle` calls handled.
    #[must_use]
    pub fn draw_rect_call_count(&self) -> u64 {
        self.draw_rect_calls.load(Ordering::Relaxed)
    }

    /// Returns total `gdi32.dll!ExtTextOutW` calls handled.
    #[must_use]
    pub fn ext_text_out_call_count(&self) -> u64 {
        self.ext_text_out_calls.load(Ordering::Relaxed)
    }
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

fn system_time_to_unix_i64(t: Result<SystemTime, std::io::Error>) -> i64 {
    t.ok()
        .and_then(|st| st.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64)
}

fn normalize_lexical_path(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn glob_match(pattern: &str, name: &str) -> bool {
    let pat = pattern.as_bytes();
    let txt = name.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == b'?' || pat[pi].eq_ignore_ascii_case(&txt[ti])) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn format_unsigned_radix(mut val: u64, radix: i32) -> Option<String> {
    if !(2..=36).contains(&radix) {
        return None;
    }
    let r = radix as u64;
    if val == 0 {
        return Some("0".to_owned());
    }
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut buf = [0u8; 65];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = digits[(val % r) as usize];
        val /= r;
    }
    Some(String::from_utf8_lossy(&buf[i..]).into_owned())
}

fn format_signed_radix(val: i64, radix: i32) -> Option<String> {
    if !(2..=36).contains(&radix) {
        return None;
    }
    if val < 0 && radix == 10 {
        let abs = val.unsigned_abs();
        let mut s = String::from("-");
        s.push_str(&format_unsigned_radix(abs, 10)?);
        Some(s)
    } else {
        format_unsigned_radix(val as u64, radix)
    }
}

unsafe fn write_cstr_out(dst: *mut u8, s: &str) -> *mut u8 {
    if !is_valid_mut_ptr(dst) {
        return ptr::null_mut();
    }
    let bytes = s.as_bytes();
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        ptr::write_unaligned(dst.add(bytes.len()), 0);
    }
    dst
}

fn format_printf_simple(fmt: &str, args: &[u64]) -> String {
    let mut out = String::with_capacity(fmt.len() + 16);
    let chars: Vec<char> = fmt.chars().collect();
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    while i < chars.len() {
        if chars[i] != '%' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= chars.len() {
            break;
        }
        if chars[i] == '%' {
            out.push('%');
            i += 1;
            continue;
        }
        // Flags
        let mut left_align = false;
        let mut zero_pad = false;
        let mut plus_sign = false;
        let mut space_sign = false;
        while i < chars.len() {
            match chars[i] {
                '-' => left_align = true,
                '0' => zero_pad = true,
                '+' => plus_sign = true,
                ' ' => space_sign = true,
                '#' => {}
                _ => break,
            }
            i += 1;
        }
        // Width
        let mut width: usize = 0;
        if i < chars.len() && chars[i] == '*' {
            width = args.get(arg_idx).copied().unwrap_or(0) as usize;
            arg_idx += 1;
            i += 1;
        } else {
            while i < chars.len() && chars[i].is_ascii_digit() {
                width = width
                    .saturating_mul(10)
                    .saturating_add((chars[i] as u8 - b'0') as usize);
                i += 1;
            }
        }
        // Precision
        let mut prec: Option<usize> = None;
        if i < chars.len() && chars[i] == '.' {
            i += 1;
            if i < chars.len() && chars[i] == '*' {
                prec = Some(args.get(arg_idx).copied().unwrap_or(0) as usize);
                arg_idx += 1;
                i += 1;
            } else {
                let mut p = 0usize;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add((chars[i] as u8 - b'0') as usize);
                    i += 1;
                }
                prec = Some(p);
            }
        }
        // Length modifier
        let mut is_64 = false;
        while i < chars.len() {
            match chars[i] {
                'l' | 'z' | 't' | 'j' => {
                    is_64 = true;
                    i += 1;
                }
                'h' => i += 1,
                'I' => {
                    if chars.get(i + 1) == Some(&'6') && chars.get(i + 2) == Some(&'4') {
                        is_64 = true;
                        i += 3;
                    } else if chars.get(i + 1) == Some(&'3') && chars.get(i + 2) == Some(&'2') {
                        i += 3;
                    } else {
                        is_64 = true;
                        i += 1;
                    }
                }
                _ => break,
            }
        }
        if i >= chars.len() {
            break;
        }
        let spec = chars[i];
        i += 1;
        let raw = args.get(arg_idx).copied().unwrap_or(0);
        arg_idx += 1;
        let piece = match spec {
            'd' | 'i' => {
                let v = if is_64 { raw as i64 } else { raw as i32 as i64 };
                let sign = if v < 0 {
                    "-"
                } else if plus_sign {
                    "+"
                } else if space_sign {
                    " "
                } else {
                    ""
                };
                format!("{sign}{}", v.unsigned_abs())
            }
            'u' => {
                let v = if is_64 { raw } else { u64::from(raw as u32) };
                format!("{v}")
            }
            'x' => {
                let v = if is_64 { raw } else { u64::from(raw as u32) };
                format!("{v:x}")
            }
            'X' => {
                let v = if is_64 { raw } else { u64::from(raw as u32) };
                format!("{v:X}")
            }
            'o' => {
                let v = if is_64 { raw } else { u64::from(raw as u32) };
                format!("{v:o}")
            }
            'p' => format!("0x{raw:016x}"),
            'c' => {
                let ch = (raw as u8) as char;
                ch.to_string()
            }
            's' => {
                let s = unsafe { read_cstr_bounded(raw as usize as *const u8, MAX_CSTR_LEN) }
                    .unwrap_or_else(|| "(null)".to_owned());
                if let Some(p) = prec {
                    s.chars().take(p).collect()
                } else {
                    s
                }
            }
            'S' => {
                let s = unsafe { read_wstr_bounded(raw as usize as *const u16, MAX_WSTR_UNITS) }
                    .unwrap_or_else(|| "(null)".to_owned());
                if let Some(p) = prec {
                    s.chars().take(p).collect()
                } else {
                    s
                }
            }
            'f' | 'F' | 'g' | 'G' | 'e' | 'E' => {
                let f = f64::from_bits(raw);
                let p = prec.unwrap_or(6).min(12);
                format!("{f:.p$}")
            }
            other => format!("%{other}"),
        };
        if width > piece.len() {
            let pad = width - piece.len();
            if left_align {
                out.push_str(&piece);
                for _ in 0..pad {
                    out.push(' ');
                }
            } else {
                let ch = if zero_pad && !matches!(spec, 's' | 'S' | 'c') {
                    '0'
                } else {
                    ' '
                };
                for _ in 0..pad {
                    out.push(ch);
                }
                out.push_str(&piece);
            }
        } else {
            out.push_str(&piece);
        }
    }
    out
}

// ============================================================================
// 1. ntdll.dll
// ============================================================================

gui_abi_fn!(pub hle_rtl_verify_version_info(
    lp_version_info: *mut c_void,
    dw_type_mask: u32,
    dwl_condition_mask: u64,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(NTDLL_DLL, "RtlVerifyVersionInfo", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(lp_version_info) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(addr) = lookup_win64_os_export(KERNEL32_DLL, "VerifyVersionInfoW") else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    // SAFETY: `VerifyVersionInfoW` matches `(ptr, u32, u64) -> i32` ABI.
    let f: VerifyVersionInfoWFn = unsafe { std::mem::transmute(addr as usize) };
    let ok = unsafe { f(lp_version_info, dw_type_mask, dwl_condition_mask) };
    if ok != 0 {
        NTSTATUS_SUCCESS
    } else if default_os_ext().engine_ui.last_error() == ERROR_OLD_WIN_VERSION {
        NTSTATUS_REVISION_MISMATCH
    } else {
        NTSTATUS_INVALID_PARAMETER
    }
});

// ============================================================================
// 2. kernel32.dll / kernelbase.dll
// ============================================================================

gui_abi_fn!(pub hle_peek_console_input_a(
    _h_console_input: *mut c_void,
    lp_buffer: *mut c_void,
    n_length: u32,
    lp_number_of_events_read: *mut u32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "PeekConsoleInputA", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(lp_number_of_events_read) || (n_length > 0 && !is_valid_mut_ptr(lp_buffer))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(lp_number_of_events_read, 0) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

gui_abi_fn!(pub hle_debug_break_process(h_process: *mut c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "DebugBreakProcess", HleCallDisposition::Handled);
    if h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    // Sandboxed: refuse to signal external or host debugger traps.
    st.set_last_error(ERROR_ACCESS_DENIED);
    0
});

gui_abi_fn!(pub hle_win_exec(lp_cmd_line: *const u8, _u_cmd_show: u32) -> u32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "WinExec", HleCallDisposition::Handled);
    let _ = unsafe { read_cstr_bounded(lp_cmd_line, MAX_CSTR_LEN) };
    // Sandboxed: never launch arbitrary host shells from guest GUI apps.
    st.set_last_error(ERROR_FILE_NOT_FOUND_UINT);
    ERROR_FILE_NOT_FOUND_UINT
});

gui_abi_fn!(pub hle_lstrcat_w(lp_string1: *mut u16, lp_string2: *const u16) -> *mut u16 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "lstrcatW", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(lp_string1) || !is_valid_ptr(lp_string2) {
        return ptr::null_mut();
    }
    unsafe {
        let mut len1 = 0usize;
        while len1 < MAX_WSTR_UNITS && ptr::read_unaligned(lp_string1.add(len1)) != 0 {
            len1 += 1;
        }
        let mut len2 = 0usize;
        while len1 + len2 + 1 < MAX_WSTR_UNITS {
            let u = ptr::read_unaligned(lp_string2.add(len2));
            ptr::write_unaligned(lp_string1.add(len1 + len2), u);
            if u == 0 {
                break;
            }
            len2 += 1;
        }
        ptr::write_unaligned(lp_string1.add(len1 + len2), 0);
    }
    lp_string1
});

// ============================================================================
// 3. user32.dll
// ============================================================================

gui_abi_fn!(pub hle_create_icon(
    _h_instance: *mut c_void,
    n_width: i32,
    n_height: i32,
    c_planes: u8,
    c_bits_pixel: u8,
    lpb_and_bits: *const u8,
    lpb_xor_bits: *const u8,
) -> *mut c_void {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "CreateIcon", HleCallDisposition::Handled);
    if n_width <= 0 || n_height <= 0 || !is_valid_ptr(lpb_and_bits) || !is_valid_ptr(lpb_xor_bits) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let and_row = (n_width as usize).div_ceil(16) * 2;
    let xor_row = ((n_width as usize) * usize::from(c_bits_pixel.max(1))).div_ceil(16) * 2;
    let rec = GuiIconRecord {
        width: n_width,
        height: n_height,
        planes: c_planes,
        bits_pixel: c_bits_pixel,
        and_len: and_row.saturating_mul(n_height as usize),
        xor_len: xor_row.saturating_mul(n_height as usize),
    };
    let h = st.next_icon.fetch_add(1, Ordering::Relaxed);
    st.icons
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, rec);
    st.set_last_error(ERROR_SUCCESS);
    h as *mut c_void
});

gui_abi_fn!(pub hle_invalidate_rect(
    hwnd: *mut c_void,
    lp_rect: *const GuiRect,
    _b_erase: i32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "InvalidateRect", HleCallDisposition::Handled);
    if hwnd.is_null() {
        st.dirty_all_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(0);
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    let rect = if is_valid_ptr(lp_rect) {
        Some(unsafe { ptr::read_unaligned(lp_rect) })
    } else {
        None
    };
    let mut map = st
        .invalidated_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = map.entry(hwnd as usize).or_insert(rect);
    match (entry, rect) {
        (Some(cur), Some(r)) => {
            cur.left = cur.left.min(r.left);
            cur.top = cur.top.min(r.top);
            cur.right = cur.right.max(r.right);
            cur.bottom = cur.bottom.max(r.bottom);
        }
        (e, None) => *e = None,
        (None, Some(_)) => {}
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

gui_abi_fn!(pub hle_close_window(hwnd: *mut c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "CloseWindow", HleCallDisposition::Handled);
    if hwnd.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

gui_abi_fn!(pub hle_get_pointer_device_rects(
    device: *mut c_void,
    pointer_device_rect: *mut GuiRect,
    display_rect: *mut GuiRect,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        USER32_DLL,
        "GetPointerDeviceRects",
        HleCallDisposition::Handled,
    );
    if device.is_null() || !is_valid_mut_ptr(pointer_device_rect) || !is_valid_mut_ptr(display_rect)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

gui_abi_fn!(pub hle_is_rect_empty(lprc: *const GuiRect) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "IsRectEmpty", HleCallDisposition::Handled);
    if !is_valid_ptr(lprc) {
        return 1;
    }
    let rc = unsafe { ptr::read_unaligned(lprc) };
    i32::from(rc.right <= rc.left || rc.bottom <= rc.top)
});

gui_abi_fn!(pub hle_adjust_window_rect_ex_for_dpi(
    lp_rect: *mut GuiRect,
    dw_style: u32,
    b_menu: i32,
    dw_ex_style: u32,
    dpi: u32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        USER32_DLL,
        "AdjustWindowRectExForDpi",
        HleCallDisposition::Handled,
    );
    if !is_valid_mut_ptr(lp_rect) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let scale = (dpi.max(96) as f64) / 96.0;
    let has_caption = (dw_style & 0x00C0_0000) == 0x00C0_0000;
    let has_thick = (dw_style & 0x0004_0000) != 0;
    let has_border = (dw_style & 0x0080_0000) != 0;
    let has_client_edge = (dw_ex_style & 0x0000_0200) != 0;
    let frame_x = if has_thick {
        (8.0 * scale).round() as i32
    } else if has_border {
        (1.0 * scale).round() as i32
    } else {
        0
    } + if has_client_edge {
        (2.0 * scale).round() as i32
    } else {
        0
    };
    let frame_y = if has_thick {
        (8.0 * scale).round() as i32
    } else if has_border {
        (1.0 * scale).round() as i32
    } else {
        0
    } + if has_client_edge {
        (2.0 * scale).round() as i32
    } else {
        0
    };
    let caption = if has_caption {
        (23.0 * scale).round() as i32
    } else {
        0
    };
    let menu = if b_menu != 0 {
        (20.0 * scale).round() as i32
    } else {
        0
    };
    unsafe {
        let mut rc = ptr::read_unaligned(lp_rect);
        rc.left = rc.left.saturating_sub(frame_x);
        rc.right = rc.right.saturating_add(frame_x);
        rc.top = rc.top.saturating_sub(frame_y + caption + menu);
        rc.bottom = rc.bottom.saturating_add(frame_y);
        ptr::write_unaligned(lp_rect, rc);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

gui_abi_fn!(pub hle_enable_non_client_dpi_scaling(_hwnd: *mut c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        USER32_DLL,
        "EnableNonClientDpiScaling",
        HleCallDisposition::Handled,
    );
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ============================================================================
// 4. dwmapi.dll & dcomp.dll
// ============================================================================

gui_abi_fn!(pub hle_dwm_get_composition_timing_info(
    _hwnd: *mut c_void,
    p_timing_info: *mut u8,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        DWMAPI_DLL,
        "DwmGetCompositionTimingInfo",
        HleCallDisposition::Handled,
    );
    if !is_valid_mut_ptr(p_timing_info) {
        return E_POINTER;
    }
    let cb_size = unsafe { ptr::read_unaligned(p_timing_info.cast::<u32>()) } as usize;
    if cb_size != DWM_TIMING_INFO_SIZE {
        return E_INVALIDARG;
    }
    unsafe {
        ptr::write_bytes(p_timing_info, 0, DWM_TIMING_INFO_SIZE);
        ptr::write_unaligned(p_timing_info.cast::<u32>(), DWM_TIMING_INFO_SIZE as u32);
        // rateRefresh (offset 4): UNSIGNED_RATIO { uiNumerator = 60, uiDenominator = 1 }
        ptr::write_unaligned(p_timing_info.add(4).cast::<u32>(), 60);
        ptr::write_unaligned(p_timing_info.add(8).cast::<u32>(), 1);
        // qpcRefreshPeriod (offset 12): ~16.666 ms at 10 MHz QPC
        ptr::write_unaligned(p_timing_info.add(12).cast::<u64>(), 166_667);
        // rateCompose (offset 20): 60 / 1
        ptr::write_unaligned(p_timing_info.add(20).cast::<u32>(), 60);
        ptr::write_unaligned(p_timing_info.add(24).cast::<u32>(), 1);
    }
    S_OK
});

gui_abi_fn!(pub hle_dcomposition_create_device2(
    rendering_device: *mut c_void,
    iid: *const c_void,
    dcomposition_device: *mut *mut c_void,
) -> i32 {
    unsafe {
        crate::dcomp_com::hle_dcomposition_create_device2(
            rendering_device,
            iid,
            dcomposition_device,
        )
    }
});

// ============================================================================
// 5. gdi32.dll
// ============================================================================

gui_abi_fn!(pub hle_create_font_w(
    c_height: i32,
    c_width: i32,
    _c_escapement: i32,
    _c_orientation: i32,
    c_weight: i32,
    b_italic: u32,
    _b_underline: u32,
    _b_strike_out: u32,
    _i_char_set: u32,
    _i_out_precision: u32,
    _i_clip_precision: u32,
    _i_quality: u32,
    _i_pitch_and_family: u32,
    psz_face_name: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(GDI32_DLL, "CreateFontW", HleCallDisposition::Handled);
    let face_name = unsafe { read_wstr_bounded(psz_face_name, 64) }.unwrap_or_default();
    let h = st.next_font.fetch_add(1, Ordering::Relaxed);
    st.fonts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            GuiFontRecord {
                height: c_height,
                width: c_width,
                weight: c_weight,
                italic: b_italic != 0,
                face_name,
            },
        );
    h as *mut c_void
});

gui_abi_fn!(pub hle_create_pen(i_style: i32, c_width: i32, color: u32) -> *mut c_void {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(GDI32_DLL, "CreatePen", HleCallDisposition::Handled);
    let h = st.next_pen.fetch_add(1, Ordering::Relaxed);
    st.pens
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            GuiPenRecord {
                style: i_style,
                width: c_width,
                color,
            },
        );
    super::godot_batch4::register_pen_object(h, i_style as u32, c_width, color);
    h as *mut c_void
});

gui_abi_fn!(pub hle_rectangle(
    hdc: *mut c_void,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(GDI32_DLL, "Rectangle", HleCallDisposition::Handled);
    if hdc.is_null() {
        return 0;
    }
    st.draw_rect_calls.fetch_add(1, Ordering::Relaxed);
    let key = hdc as usize;
    let store = super::gdi_framebuffer::GdiFramebufferStore::global();
    let brush = super::godot_batch4::resolve_dc_brush(key);
    let pen = super::godot_batch4::resolve_dc_pen(key);
    let clip = super::godot_batch4::lookup_dc_clip_rect(key);
    super::gdi_raster::draw_rect_with_brush_pen(
        store, key, left, top, right, bottom, brush, pen, clip,
    );
    1
});

gui_abi_fn!(pub hle_ext_text_out_w(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    options: u32,
    lprect: *const GuiRect,
    lp_string: *const u16,
    c: u32,
    _lp_dx: *const i32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(GDI32_DLL, "ExtTextOutW", HleCallDisposition::Handled);
    if hdc.is_null() || (c > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    st.ext_text_out_calls.fetch_add(1, Ordering::Relaxed);
    const ETO_OPAQUE: u32 = 0x0002;
    const ETO_CLIPPED: u32 = 0x0004;
    let key = hdc as usize;
    let store = super::gdi_framebuffer::GdiFramebufferStore::global();
    let (fg, bg, bk_opaque) = super::godot_batch4::lookup_dc_text_attrs(key);
    let dc_clip = super::godot_batch4::lookup_dc_clip_rect(key);
    let rect = if is_valid_ptr(lprect) {
        let r = unsafe { ptr::read_unaligned(lprect) };
        Some([r.left, r.top, r.right, r.bottom])
    } else {
        None
    };
    if (options & ETO_OPAQUE) != 0 {
        if let Some([l, t, r, b]) = rect {
            super::gdi_raster::fill_rect_clipped(store, key, l, t, r, b, bg, dc_clip);
        }
    }
    if c > 0 {
        let count = (c as usize).min(4096);
        let units = unsafe { std::slice::from_raw_parts(lp_string, count) };
        let text = String::from_utf16_lossy(units);
        let opt_clip = if (options & ETO_CLIPPED) != 0 {
            rect
        } else {
            None
        };
        let clip = super::gdi_raster::intersect_clip_rects(dc_clip, opt_clip);
        super::gdi_raster::draw_text_at(
            store,
            key,
            x,
            y,
            &text,
            fg,
            bg,
            bk_opaque,
            None,
            clip,
        );
    }
    1
});

// ============================================================================
// 6. msvcrt.dll / ucrtbase.dll
// ============================================================================

gui_abi_fn!(pub hle_itoa(value: i32, buffer: *mut u8, radix: i32) -> *mut u8 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_itoa", HleCallDisposition::Handled);
    let Some(s) = format_signed_radix(i64::from(value), radix) else {
        st.set_errno(22);
        return ptr::null_mut();
    };
    unsafe { write_cstr_out(buffer, &s) }
});

gui_abi_fn!(pub hle_ltoa(value: i32, buffer: *mut u8, radix: i32) -> *mut u8 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_ltoa", HleCallDisposition::Handled);
    let Some(s) = format_signed_radix(i64::from(value), radix) else {
        st.set_errno(22);
        return ptr::null_mut();
    };
    unsafe { write_cstr_out(buffer, &s) }
});

gui_abi_fn!(pub hle_i64toa(value: i64, buffer: *mut u8, radix: i32) -> *mut u8 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_i64toa", HleCallDisposition::Handled);
    let Some(s) = format_signed_radix(value, radix) else {
        st.set_errno(22);
        return ptr::null_mut();
    };
    unsafe { write_cstr_out(buffer, &s) }
});

gui_abi_fn!(pub hle_ultoa(value: u32, buffer: *mut u8, radix: i32) -> *mut u8 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_ultoa", HleCallDisposition::Handled);
    let Some(s) = format_unsigned_radix(u64::from(value), radix) else {
        st.set_errno(22);
        return ptr::null_mut();
    };
    unsafe { write_cstr_out(buffer, &s) }
});

gui_abi_fn!(pub hle_ui64toa(value: u64, buffer: *mut u8, radix: i32) -> *mut u8 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_ui64toa", HleCallDisposition::Handled);
    let Some(s) = format_unsigned_radix(value, radix) else {
        st.set_errno(22);
        return ptr::null_mut();
    };
    unsafe { write_cstr_out(buffer, &s) }
});

gui_abi_fn!(pub hle_strrev(s: *mut u8) -> *mut u8 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_strrev", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(s) {
        return s;
    }
    unsafe {
        let mut len = 0usize;
        while len < MAX_CSTR_LEN && ptr::read_unaligned(s.add(len)) != 0 {
            len += 1;
        }
        let mut lo = 0usize;
        let mut hi = len;
        while lo + 1 < hi {
            hi -= 1;
            let a = ptr::read_unaligned(s.add(lo));
            let b = ptr::read_unaligned(s.add(hi));
            ptr::write_unaligned(s.add(lo), b);
            ptr::write_unaligned(s.add(hi), a);
            lo += 1;
        }
    }
    s
});

gui_abi_fn!(pub hle_wcsrev(s: *mut u16) -> *mut u16 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(UCRTBASE_DLL, "_wcsrev", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(s) {
        return s;
    }
    unsafe {
        let mut len = 0usize;
        while len < MAX_CSTR_LEN && ptr::read_unaligned(s.add(len)) != 0 {
            len += 1;
        }
        let mut lo = 0usize;
        let mut hi = len;
        while lo + 1 < hi {
            hi -= 1;
            let a = ptr::read_unaligned(s.add(lo));
            let b = ptr::read_unaligned(s.add(hi));
            ptr::write_unaligned(s.add(lo), b);
            ptr::write_unaligned(s.add(hi), a);
            lo += 1;
        }
    }
    s
});

gui_abi_fn!(pub hle_difftime(time1: i64, time0: i64) -> f64 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "difftime", HleCallDisposition::Handled);
    time1.wrapping_sub(time0) as f64
});

gui_abi_fn!(pub hle_wcsstr(haystack: *const u16, needle: *const u16) -> *const u16 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "wcsstr", HleCallDisposition::Handled);
    if !is_valid_ptr(haystack) || !is_valid_ptr(needle) {
        return ptr::null();
    }
    unsafe {
        if ptr::read_unaligned(needle) == 0 {
            return haystack;
        }
        let mut nlen = 0usize;
        while nlen < MAX_WSTR_UNITS && ptr::read_unaligned(needle.add(nlen)) != 0 {
            nlen += 1;
        }
        let mut i = 0usize;
        while i < MAX_WSTR_UNITS {
            let h = ptr::read_unaligned(haystack.add(i));
            if h == 0 {
                break;
            }
            let mut matched = true;
            for j in 0..nlen {
                let hc = ptr::read_unaligned(haystack.add(i + j));
                let nc = ptr::read_unaligned(needle.add(j));
                if hc != nc {
                    matched = false;
                    break;
                }
            }
            if matched {
                return haystack.add(i);
            }
            i += 1;
        }
    }
    ptr::null()
});

gui_abi_fn!(pub hle_wfullpath(
    abs_path: *mut u16,
    rel_path: *const u16,
    max_length: usize,
) -> *mut u16 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_wfullpath", HleCallDisposition::Handled);
    let Some(rel) = (unsafe { read_wstr_bounded(rel_path, MAX_WSTR_UNITS) }) else {
        st.set_errno(22);
        return ptr::null_mut();
    };
    let resolved = if let Some(vfs) = st.vfs() {
        let cwd = vfs.guest_cwd().unwrap_or_else(|| "D:\\".to_owned());
        super::ucrt_cli_ext::normalize_win_or_posix_fullpath(&cwd, &rel)
    } else if Path::new(&rel).is_absolute() {
        normalize_lexical_path(Path::new(&rel))
            .to_string_lossy()
            .into_owned()
    } else {
        std::env::current_dir()
            .map(|cwd| normalize_lexical_path(&cwd.join(&rel)))
            .unwrap_or_else(|_| normalize_lexical_path(Path::new(&rel)))
            .to_string_lossy()
            .into_owned()
    };
    let units: Vec<u16> = resolved.encode_utf16().collect();
    if abs_path.is_null() {
        let mut boxed = units;
        boxed.push(0);
        let ptr_out = boxed.as_mut_ptr();
        std::mem::forget(boxed);
        st.set_errno(0);
        return ptr_out;
    }
    if !is_valid_mut_ptr(abs_path) || units.len() + 1 > max_length {
        st.set_errno(34);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), abs_path, units.len());
        ptr::write_unaligned(abs_path.add(units.len()), 0);
    }
    st.set_errno(0);
    abs_path
});

fn stat32_write_for_path(st: &GuiAppsExtState, p_str: &str, buffer: *mut CrtStat32) -> i32 {
    if p_str.is_empty() {
        st.set_errno(2);
        return -1;
    }
    let host_path = if let Some(vfs) = st.vfs() {
        let Ok((_, hp)) = vfs.resolve_guest_path(p_str) else {
            st.set_errno(2);
            return -1;
        };
        hp
    } else {
        PathBuf::from(p_str)
    };
    let Ok(meta) = std::fs::metadata(&host_path) else {
        st.set_errno(2);
        return -1;
    };
    let mode = if meta.is_dir() {
        _S_IFDIR | 0o755
    } else {
        _S_IFREG | 0o644
    };
    let out = CrtStat32 {
        st_dev: 0,
        st_ino: 0,
        st_mode: mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        _pad0: 0,
        st_rdev: 0,
        st_size: meta.len().min(i32::MAX as u64) as i32,
        st_atime: system_time_to_unix_i64(meta.accessed())
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        st_mtime: system_time_to_unix_i64(meta.modified())
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        st_ctime: system_time_to_unix_i64(meta.created())
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
    };
    unsafe { ptr::write_unaligned(buffer, out) };
    st.set_errno(0);
    0
}

gui_abi_fn!(pub hle_stat(path: *const u8, buffer: *mut CrtStat32) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_stat", HleCallDisposition::Handled);
    if !is_valid_ptr(path) || !is_valid_mut_ptr(buffer) {
        st.set_errno(22);
        return -1;
    }
    let Some(p_str) = (unsafe { read_cstr_bounded(path, MAX_CSTR_LEN) }) else {
        st.set_errno(2);
        return -1;
    };
    stat32_write_for_path(st, &p_str, buffer)
});

gui_abi_fn!(pub hle_wstat(path: *const u16, buffer: *mut CrtStat32) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_wstat", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(buffer) {
        st.set_errno(22);
        return -1;
    }
    let Some(p_str) = (unsafe { read_wstr_bounded(path, MAX_WSTR_UNITS) }) else {
        st.set_errno(2);
        return -1;
    };
    stat32_write_for_path(st, &p_str, buffer)
});

gui_abi_fn!(pub hle_chdir(dirname: *const u8) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_chdir", HleCallDisposition::Handled);
    let Some(dir) = (unsafe { read_cstr_bounded(dirname, MAX_CSTR_LEN) }) else {
        st.set_errno(2);
        return -1;
    };
    let target = if let Some(vfs) = st.vfs() {
        match vfs.resolve_guest_path(&dir) {
            Ok((_, hp)) => hp,
            Err(_) => {
                st.set_errno(2);
                return -1;
            }
        }
    } else {
        PathBuf::from(dir)
    };
    if !target.is_dir() {
        st.set_errno(2);
        return -1;
    }
    if std::env::set_current_dir(&target).is_ok() {
        0
    } else {
        st.set_errno(2);
        -1
    }
});

gui_abi_fn!(pub hle_findfirst64(filespec: *const u8, fileinfo: *mut FindData64) -> isize {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_findfirst64", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(fileinfo) {
        st.set_errno(22);
        return -1;
    }
    let Some(spec) = (unsafe { read_cstr_bounded(filespec, MAX_CSTR_LEN) }) else {
        st.set_errno(2);
        return -1;
    };
    let norm = spec.replace('\\', "/");
    let (dir_str, pat) = match norm.rsplit_once('/') {
        Some((d, f)) => (if d.is_empty() { "/" } else { d }, f),
        None => (".", norm.as_str()),
    };
    let host_dir = if let Some(vfs) = st.vfs() {
        let Ok((_, hp)) = vfs.resolve_guest_path(dir_str) else {
            st.set_errno(2);
            return -1;
        };
        hp
    } else {
        PathBuf::from(dir_str)
    };
    let Ok(rd) = std::fs::read_dir(&host_dir) else {
        st.set_errno(2);
        return -1;
    };
    let mut entries = Vec::new();
    for item in rd.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        if !glob_match(pat, &name) {
            continue;
        }
        let Ok(meta) = item.metadata() else {
            continue;
        };
        let mut fd = FindData64 {
            attrib: if meta.is_dir() {
                FILE_ATTRIBUTE_DIRECTORY
            } else {
                FILE_ATTRIBUTE_NORMAL
            },
            time_create: system_time_to_unix_i64(meta.created()),
            time_access: system_time_to_unix_i64(meta.accessed()),
            time_write: system_time_to_unix_i64(meta.modified()),
            size: meta.len() as i64,
            ..FindData64::default()
        };
        let nb = name.as_bytes();
        let copy_n = nb.len().min(fd.name.len() - 1);
        fd.name[..copy_n].copy_from_slice(&nb[..copy_n]);
        entries.push(fd);
    }
    let Some(first) = entries.first().copied() else {
        st.set_errno(2);
        return -1;
    };
    unsafe { ptr::write_unaligned(fileinfo, first) };
    let h = st.next_find64.fetch_add(1, Ordering::Relaxed);
    st.find64_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            Find64Cursor {
                entries,
                next_index: 1,
            },
        );
    h as isize
});

gui_abi_fn!(pub hle_findnext64(handle: isize, fileinfo: *mut FindData64) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_findnext64", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(fileinfo) || handle <= 0 {
        st.set_errno(22);
        return -1;
    }
    let mut map = st
        .find64_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(cursor) = map.get_mut(&(handle as usize)) else {
        st.set_errno(22);
        return -1;
    };
    let Some(item) = cursor.entries.get(cursor.next_index).copied() else {
        st.set_errno(2);
        return -1;
    };
    cursor.next_index += 1;
    unsafe { ptr::write_unaligned(fileinfo, item) };
    0
});

gui_abi_fn!(pub hle_sprintf(
    buf: *mut u8,
    fmt: *const u8,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "sprintf", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(buf) {
        return -1;
    }
    let Some(fmt_str) = (unsafe { read_cstr_bounded(fmt, MAX_CSTR_LEN) }) else {
        return -1;
    };
    let formatted = format_printf_simple(&fmt_str, &[a1, a2, a3, a4, a5, a6]);
    let bytes = formatted.as_bytes();
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
        ptr::write_unaligned(buf.add(bytes.len()), 0);
    }
    bytes.len() as i32
});

gui_abi_fn!(pub hle_snwprintf(
    buf: *mut u16,
    count: usize,
    fmt: *const u16,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "_snwprintf", HleCallDisposition::Handled);
    if count > 0 && !is_valid_mut_ptr(buf) {
        return -1;
    }
    let Some(fmt_str) = (unsafe { read_wstr_bounded(fmt, MAX_WSTR_UNITS) }) else {
        return -1;
    };
    let formatted = format_printf_simple(&fmt_str, &[a1, a2, a3, a4, a5]);
    let units: Vec<u16> = formatted.encode_utf16().collect();
    if count > 0 {
        let copy_n = units.len().min(count);
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), buf, copy_n);
            if copy_n < count {
                ptr::write_unaligned(buf.add(copy_n), 0);
            }
        }
    }
    if units.len() <= count {
        units.len() as i32
    } else {
        -1
    }
});

gui_abi_fn!(pub hle_fscanf(
    stream: *mut c_void,
    fmt: *const u8,
    _a1: u64,
    _a2: u64,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(MSVCRT_DLL, "fscanf", HleCallDisposition::Handled);
    if stream.is_null() || !is_valid_ptr(fmt) {
        return EOF_VAL;
    }
    // Headless safe fallback: signal end-of-input without blocking on stdin.
    EOF_VAL
});

// ============================================================================
// 7. setupapi.dll
// ============================================================================

gui_abi_fn!(pub hle_setup_di_get_device_interface_detail_a(
    device_info_set: *mut c_void,
    device_interface_data: *mut c_void,
    _detail_data: *mut c_void,
    _detail_size: u32,
    required_size: *mut u32,
    _device_info_data: *mut c_void,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiGetDeviceInterfaceDetailA",
        HleCallDisposition::Handled,
    );
    if is_valid_mut_ptr(required_size) {
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    if device_info_set.is_null() || device_interface_data.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
    }
    0
});

gui_abi_fn!(pub hle_setup_di_get_device_registry_property_a(
    device_info_set: *mut c_void,
    device_info_data: *mut c_void,
    _property: u32,
    _property_reg_data_type: *mut u32,
    _property_buffer: *mut u8,
    _property_buffer_size: u32,
    required_size: *mut u32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        SETUPAPI_DLL,
        "SetupDiGetDeviceRegistryPropertyA",
        HleCallDisposition::Handled,
    );
    if is_valid_mut_ptr(required_size) {
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    if device_info_set.is_null() || device_info_data.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
    }
    0
});

// ============================================================================
// 8. winmm.dll waveOut* / waveIn*
// ============================================================================

gui_abi_fn!(pub hle_wave_out_get_num_devs() -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutGetNumDevs", HleCallDisposition::Handled);
    crate::audio_wasapi::winmm_waveout::wave_out_get_num_devs()
});

gui_abi_fn!(pub hle_wave_in_get_num_devs() -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveInGetNumDevs", HleCallDisposition::Handled);
    0
});

gui_abi_fn!(pub hle_wave_out_get_dev_caps_a(id: usize, pwoc: *mut c_void, cb: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutGetDevCapsA", HleCallDisposition::Handled);
    unsafe { crate::audio_wasapi::winmm_waveout::wave_out_get_dev_caps_a(id, pwoc, cb) }
});

gui_abi_fn!(pub hle_wave_in_get_dev_caps_a(_id: usize, _pwic: *mut c_void, _cb: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveInGetDevCapsA", HleCallDisposition::Handled);
    MMSYSERR_BADDEVICEID
});

gui_abi_fn!(pub hle_wave_out_get_dev_caps_w(id: usize, pwoc: *mut c_void, cb: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutGetDevCapsW", HleCallDisposition::Handled);
    unsafe { crate::audio_wasapi::winmm_waveout::wave_out_get_dev_caps_w(id, pwoc, cb) }
});

gui_abi_fn!(pub hle_wave_in_get_dev_caps_w(_id: usize, _pwic: *mut c_void, _cb: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveInGetDevCapsW", HleCallDisposition::Handled);
    MMSYSERR_BADDEVICEID
});

gui_abi_fn!(pub hle_wave_out_get_error_text_w(mmr_error: u32, psz_text: *mut u16, cch_text: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutGetErrorTextW", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(psz_text) || cch_text == 0 {
        return MMSYSERR_INVALPARAM;
    }
    let msg = match mmr_error {
        MMSYSERR_NOERROR => "No error",
        MMSYSERR_BADDEVICEID => "Specified device identifier is out of range",
        MMSYSERR_INVALHANDLE => "Specified device handle is invalid",
        _ => "Wave audio error",
    };
    let units: Vec<u16> = msg.encode_utf16().collect();
    let copy_n = units.len().min((cch_text as usize) - 1);
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), psz_text, copy_n);
        ptr::write_unaligned(psz_text.add(copy_n), 0);
    }
    MMSYSERR_NOERROR
});

gui_abi_fn!(pub hle_wave_out_open(
    phwo: *mut *mut c_void,
    u_device_id: u32,
    pwfx: *const c_void,
    dw_callback: usize,
    dw_instance: usize,
    fdw_open: u32,
) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutOpen", HleCallDisposition::Handled);
    unsafe {
        crate::audio_wasapi::winmm_waveout::wave_out_open(
            phwo,
            u_device_id,
            pwfx,
            dw_callback,
            dw_instance,
            fdw_open,
        )
    }
});

gui_abi_fn!(pub hle_wave_in_open(
    phwi: *mut *mut c_void,
    _u_device_id: u32,
    _pwfx: *const c_void,
    _dw_callback: usize,
    _dw_instance: usize,
    _fdw_open: u32,
) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveInOpen", HleCallDisposition::Handled);
    if is_valid_mut_ptr(phwi) {
        unsafe { ptr::write_unaligned(phwi, ptr::null_mut()) };
    }
    MMSYSERR_BADDEVICEID
});

macro_rules! wave_handle_fn {
    ($fn_name:ident, $sym:literal, ($($arg:ident : $ty:ty),*)) => {
        gui_abi_fn!(pub $fn_name(handle: *mut c_void $(, $arg: $ty)*) -> u32 {
            default_os_ext()
                .gui_apps_ext
                .record_call(WINMM_DLL, $sym, HleCallDisposition::Handled);
            if handle.is_null() {
                MMSYSERR_INVALHANDLE
            } else {
                MMSYSERR_INVALHANDLE
            }
        });
    };
}

gui_abi_fn!(pub hle_wave_out_close(handle: *mut c_void) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutClose", HleCallDisposition::Handled);
    crate::audio_wasapi::winmm_waveout::wave_out_close(handle)
});
gui_abi_fn!(pub hle_wave_out_prepare_header(handle: *mut c_void, pwh: *mut c_void, cbwh: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutPrepareHeader", HleCallDisposition::Handled);
    unsafe { crate::audio_wasapi::winmm_waveout::wave_out_prepare_header(handle, pwh, cbwh) }
});
gui_abi_fn!(pub hle_wave_out_unprepare_header(handle: *mut c_void, pwh: *mut c_void, cbwh: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutUnprepareHeader", HleCallDisposition::Handled);
    unsafe { crate::audio_wasapi::winmm_waveout::wave_out_unprepare_header(handle, pwh, cbwh) }
});
gui_abi_fn!(pub hle_wave_out_reset(handle: *mut c_void) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutReset", HleCallDisposition::Handled);
    crate::audio_wasapi::winmm_waveout::wave_out_reset(handle)
});
gui_abi_fn!(pub hle_wave_out_write(handle: *mut c_void, pwh: *mut c_void, cbwh: u32) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(WINMM_DLL, "waveOutWrite", HleCallDisposition::Handled);
    unsafe { crate::audio_wasapi::winmm_waveout::wave_out_write(handle, pwh, cbwh) }
});

wave_handle_fn!(hle_wave_in_close, "waveInClose", ());
wave_handle_fn!(
    hle_wave_in_prepare_header,
    "waveInPrepareHeader",
    (_pwh: *mut c_void, _cbwh: u32)
);
wave_handle_fn!(
    hle_wave_in_unprepare_header,
    "waveInUnprepareHeader",
    (_pwh: *mut c_void, _cbwh: u32)
);
wave_handle_fn!(hle_wave_in_reset, "waveInReset", ());
wave_handle_fn!(hle_wave_in_start, "waveInStart", ());
wave_handle_fn!(
    hle_wave_in_add_buffer,
    "waveInAddBuffer",
    (_pwh: *mut c_void, _cbwh: u32)
);

// ============================================================================
// Entry #237: Additional permissive desktop GUI / terminal exports
// (winhttp.dll, rpcrt4.dll, kernel32.dll comm/dll, user32.dll, gdi32.dll, uxtheme.dll)
// ============================================================================

const GDI_ERROR: u32 = 0xFFFF_FFFF;
const ERROR_NOT_FOUND_HR: i32 = 0x8007_0490u32 as i32;
const RPC_S_OK: i32 = 0;
const RPC_S_INVALID_ARG: i32 = 87;
const LOGFONTW_SIZE: usize = 92;

static UUID_COUNTER: AtomicU64 = AtomicU64::new(1);

win64_abi_fn!(hle_winhttp_set_credentials(
    _h_request: *mut c_void,
    _auth_targets: u32,
    _auth_scheme: u32,
    _user_name: *const u16,
    _password: *const u16,
    _auth_params: *mut c_void,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(WINHTTP_DLL, "WinHttpSetCredentials", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_winhttp_query_auth_schemes(
    _h_request: *mut c_void,
    supported_schemes: *mut u32,
    first_scheme: *mut u32,
    auth_target: *mut u32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(WINHTTP_DLL, "WinHttpQueryAuthSchemes", HleCallDisposition::Handled);
    if is_valid_mut_ptr(supported_schemes) {
        unsafe { ptr::write_unaligned(supported_schemes, 0) };
    }
    if is_valid_mut_ptr(first_scheme) {
        unsafe { ptr::write_unaligned(first_scheme, 0) };
    }
    if is_valid_mut_ptr(auth_target) {
        unsafe { ptr::write_unaligned(auth_target, 0) };
    }
    st.set_last_error(ERROR_INVALID_PARAMETER);
    0
});

win64_abi_fn!(hle_winhttp_set_status_callback(
    _h_internet: *mut c_void,
    _callback: *mut c_void,
    _notification_flags: u32,
    _reserved: usize,
) -> *mut c_void {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(WINHTTP_DLL, "WinHttpSetStatusCallback", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    ptr::null_mut()
});

win64_abi_fn!(hle_uuid_create(uuid: *mut u8) -> i32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(RPCRT4_DLL, "UuidCreate", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(uuid) {
        return RPC_S_INVALID_ARG;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos()) as u64;
    let seq = UUID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut a = nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(seq);
    a ^= a >> 30;
    a = a.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    a ^= a >> 27;
    let mut b = seq.wrapping_mul(0x94D0_49BB_1331_11EB) ^ nanos.rotate_left(17);
    b ^= b >> 31;
    let mut bytes = [0u8; 16];
    bytes[0..8].copy_from_slice(&a.to_le_bytes());
    bytes[8..16].copy_from_slice(&b.to_le_bytes());
    // Stamp RFC 4122 version 4 and variant 1 bits.
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), uuid, 16) };
    RPC_S_OK
});

win64_abi_fn!(hle_get_comm_modem_status(_h_file: *mut c_void, _modem_stat: *mut u32) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "GetCommModemStatus", HleCallDisposition::Handled);
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_set_comm_timeouts(_h_file: *mut c_void, _timeouts: *const c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "SetCommTimeouts", HleCallDisposition::Handled);
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_set_comm_state(_h_file: *mut c_void, _dcb: *const c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "SetCommState", HleCallDisposition::Handled);
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_get_comm_state(_h_file: *mut c_void, _dcb: *mut c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(KERNEL32_DLL, "GetCommState", HleCallDisposition::Handled);
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_set_default_dll_directories(_flags: u32) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetDefaultDllDirectories",
        HleCallDisposition::Handled,
    );
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_set_keyboard_state(lp_key_state: *const u8) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "SetKeyboardState", HleCallDisposition::Handled);
    if !is_valid_ptr(lp_key_state) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_font_data(
    _hdc: *mut c_void,
    _dw_table: u32,
    _dw_offset: u32,
    _pv_buffer: *mut c_void,
    _cj_buffer: u32,
) -> u32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(GDI32_DLL, "GetFontData", HleCallDisposition::Handled);
    GDI_ERROR
});

win64_abi_fn!(hle_get_theme_font(
    _h_theme: *mut c_void,
    _hdc: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    _i_prop_id: i32,
    p_font: *mut u8,
) -> i32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(UXTHEME_DLL, "GetThemeFont", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(p_font) {
        return E_POINTER;
    }
    ERROR_NOT_FOUND_HR
});

win64_abi_fn!(hle_get_theme_sys_font(
    _h_theme: *mut c_void,
    _i_font_id: i32,
    p_lf: *mut u8,
) -> i32 {
    default_os_ext()
        .gui_apps_ext
        .record_call(UXTHEME_DLL, "GetThemeSysFont", HleCallDisposition::Handled);
    if !is_valid_mut_ptr(p_lf) {
        return E_POINTER;
    }
    let mut lf = [0u8; LOGFONTW_SIZE];
    lf[0..4].copy_from_slice(&(-16i32).to_le_bytes()); // lfHeight
    lf[16..20].copy_from_slice(&400i32.to_le_bytes()); // lfWeight = FW_NORMAL
    // lfFaceName starts at offset 28 (32 UTF-16 code units).
    for (i, ch) in "Segoe UI".encode_utf16().enumerate() {
        let off = 28 + i * 2;
        lf[off..off + 2].copy_from_slice(&ch.to_le_bytes());
    }
    unsafe { ptr::copy_nonoverlapping(lf.as_ptr(), p_lf, LOGFONTW_SIZE) };
    S_OK
});

// ============================================================================
// Entry #245: Lapce / desktop GUI user32 menu, accelerator, icon, DC, and coord exports
// ============================================================================

/// Win32 `MENUBARINFO` layout (48 bytes on Win64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GuiMenuBarInfo {
    pub cb_size: u32,
    pub rc_bar: GuiRect,
    pub h_menu: usize,
    pub hwnd_menu: usize,
    pub flags: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<GuiMenuBarInfo>() == MENUBARINFO_SIZE as usize);

#[cfg(target_arch = "x86_64")]
type CoordTransformFn = unsafe extern "win64" fn(*mut c_void, *mut [i32; 2]) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type CoordTransformFn = unsafe extern "system" fn(*mut c_void, *mut [i32; 2]) -> i32;

win64_abi_fn!(hle_create_menu() -> *mut c_void {
    let os = default_os_ext();
    os.gui_apps_ext
        .record_call(USER32_DLL, "CreateMenu", HleCallDisposition::Handled);
    let h = os.godot_user32_final_a_m.create_popup_menu();
    os.gui_apps_ext.set_last_error(ERROR_SUCCESS);
    h
});

win64_abi_fn!(hle_append_menu_w(
    h_menu: *mut c_void,
    u_flags: u32,
    u_id_new_item: usize,
    lp_new_item: *const u16,
) -> i32 {
    let os = default_os_ext();
    let st = &os.gui_apps_ext;
    st.record_call(USER32_DLL, "AppendMenuW", HleCallDisposition::Handled);
    if h_menu.is_null() {
        st.set_last_error(ERROR_INVALID_MENU_HANDLE);
        return 0;
    }
    let mut info = super::godot_user32_final_a_m::MenuItemInfoW {
        f_mask: super::godot_user32_final_a_m::MIIM_FTYPE
            | super::godot_user32_final_a_m::MIIM_STATE,
        ..Default::default()
    };
    if (u_flags & MF_SEPARATOR) != 0 {
        info.f_type |= super::godot_user32_final_a_m::MFT_SEPARATOR;
    } else if (u_flags & MF_BITMAP) != 0 {
        info.f_type |= super::godot_user32_final_a_m::MFT_BITMAP;
    } else if (u_flags & MF_OWNERDRAW) != 0 {
        info.f_type |= super::godot_user32_final_a_m::MFT_OWNERDRAW;
    } else {
        info.f_type |= super::godot_user32_final_a_m::MFT_STRING;
        if is_valid_ptr(lp_new_item) {
            info.f_mask |= super::godot_user32_final_a_m::MIIM_STRING;
            info.dw_type_data = lp_new_item as *mut u16;
        }
    }
    if (u_flags & (MF_GRAYED | MF_DISABLED)) != 0 {
        info.f_state |= MFS_DISABLED;
    }
    if (u_flags & MF_CHECKED) != 0 {
        info.f_state |= MFS_CHECKED;
    }
    if (u_flags & MF_POPUP) != 0 {
        info.f_mask |= super::godot_user32_final_a_m::MIIM_SUBMENU;
        info.h_sub_menu = u_id_new_item as *mut c_void;
    } else {
        info.f_mask |= super::godot_user32_final_a_m::MIIM_ID;
        info.w_id = u_id_new_item as u32;
    }
    let ok = unsafe {
        os.godot_user32_final_a_m
            .insert_menu_item_w(h_menu, u32::MAX, 1, &info)
    };
    if ok == 0 {
        st.set_last_error(ERROR_INVALID_MENU_HANDLE);
    } else {
        st.set_last_error(ERROR_SUCCESS);
    }
    ok
});

win64_abi_fn!(hle_set_menu(h_wnd: *mut c_void, h_menu: *mut c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "SetMenu", HleCallDisposition::Handled);
    let hwnd = h_wnd as usize;
    if hwnd == 0 {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    let mut map = st
        .window_menus
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if h_menu.is_null() {
        map.remove(&hwnd);
    } else {
        map.insert(hwnd, h_menu as usize);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_draw_menu_bar(h_wnd: *mut c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "DrawMenuBar", HleCallDisposition::Handled);
    let hwnd = h_wnd as usize;
    if hwnd == 0 {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    st.dirty_all_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hwnd);
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_menu_bar_info(
    h_wnd: *mut c_void,
    id_object: i32,
    _id_item: i32,
    pmbi: *mut GuiMenuBarInfo,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "GetMenuBarInfo", HleCallDisposition::Handled);
    let hwnd = h_wnd as usize;
    if hwnd == 0 {
        st.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(pmbi) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cb = unsafe { ptr::read_unaligned(pmbi as *const u32) };
    if cb != MENUBARINFO_SIZE {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if id_object != OBJID_MENU && id_object != OBJID_SYSMENU {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h_menu = st
        .window_menus
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&hwnd)
        .copied()
        .unwrap_or(0);
    if h_menu == 0 && id_object == OBJID_MENU {
        st.set_last_error(ERROR_INVALID_MENU_HANDLE);
        return 0;
    }
    let out = GuiMenuBarInfo {
        cb_size: MENUBARINFO_SIZE,
        rc_bar: GuiRect::default(),
        h_menu,
        hwnd_menu: 0,
        flags: 0,
        _pad: 0,
    };
    unsafe { ptr::write_unaligned(pmbi, out) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_create_accelerator_table_w(paccel: *const [u8; 6], c_accel: i32) -> *mut c_void {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        USER32_DLL,
        "CreateAcceleratorTableW",
        HleCallDisposition::Handled,
    );
    if c_accel < 0 || (c_accel > 0 && !is_valid_ptr(paccel)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let count = (c_accel as usize).min(4096);
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        entries.push(unsafe { ptr::read_unaligned(paccel.add(i)) });
    }
    let handle = st.next_accel.fetch_add(1, Ordering::Relaxed);
    st.accel_tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, entries);
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

win64_abi_fn!(hle_destroy_accelerator_table(h_accel: *mut c_void) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        USER32_DLL,
        "DestroyAcceleratorTable",
        HleCallDisposition::Handled,
    );
    let key = h_accel as usize;
    let removed = st
        .accel_tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key)
        .is_some();
    if removed {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_ACCEL_HANDLE);
        0
    }
});

win64_abi_fn!(hle_draw_icon_ex(
    hdc: *mut c_void,
    _x_left: i32,
    _y_top: i32,
    _h_icon: *mut c_void,
    _cx_width: i32,
    _cy_width: i32,
    _istep_if_ani_cur: u32,
    _hbr_flicker_free_draw: *mut c_void,
    _di_flags: u32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "DrawIconEx", HleCallDisposition::Handled);
    if hdc.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_get_window_dc(h_wnd: *mut c_void) -> *mut c_void {
    let os = default_os_ext();
    os.gui_apps_ext
        .record_call(USER32_DLL, "GetWindowDC", HleCallDisposition::Handled);
    let h = h_wnd as usize as u64;
    if h == 0 {
        os.gui_apps_ext.set_last_error(ERROR_SUCCESS);
        return SCREEN_DC_HANDLE as *mut c_void;
    }
    let hdc = os.godot_user32_final_n_z.acquire_window_dc(h);
    super::wgl_linux_bridge::register_dc_hwnd(hdc as usize, h);
    os.gui_apps_ext.set_last_error(ERROR_SUCCESS);
    hdc
});

win64_abi_fn!(hle_map_window_points(
    h_wnd_from: *mut c_void,
    h_wnd_to: *mut c_void,
    lp_points: *mut [i32; 2],
    c_points: u32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(USER32_DLL, "MapWindowPoints", HleCallDisposition::Handled);
    if c_points == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return 0;
    }
    if !is_valid_mut_ptr(lp_points) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut origin = [0i32; 2];
    if !h_wnd_from.is_null() {
        if let Some(addr) = lookup_win64_os_export(USER32_DLL, "ClientToScreen") {
            let f: CoordTransformFn = unsafe { std::mem::transmute(addr as usize) };
            let _ = unsafe { f(h_wnd_from, &mut origin) };
        }
    }
    if !h_wnd_to.is_null() {
        if let Some(addr) = lookup_win64_os_export(USER32_DLL, "ScreenToClient") {
            let f: CoordTransformFn = unsafe { std::mem::transmute(addr as usize) };
            let _ = unsafe { f(h_wnd_to, &mut origin) };
        }
    }
    let dx = origin[0];
    let dy = origin[1];
    let count = (c_points as usize).min(65_536);
    for i in 0..count {
        let ptr_i = unsafe { lp_points.add(i) };
        let mut pt = unsafe { ptr::read_unaligned(ptr_i) };
        pt[0] = pt[0].wrapping_add(dx);
        pt[1] = pt[1].wrapping_add(dy);
        unsafe { ptr::write_unaligned(ptr_i, pt) };
    }
    st.set_last_error(ERROR_SUCCESS);
    ((dx as u16 as u32) | ((dy as u16 as u32) << 16)) as i32
});

// ============================================================================
// Entry #256: Additional Win32 & UCRT helpers for FlashTester, Oculante, Rio
// ============================================================================

const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

static DUMMY_STREAM_BASE: AtomicUsize = AtomicUsize::new(0);
static DUMMY_STREAM_PTR: AtomicUsize = AtomicUsize::new(0);
static DUMMY_STREAM_CNT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

gui_abi_fn!(pub hle_set_file_valid_data(_h_file: *mut c_void, _valid_data_length: i64) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetFileValidData",
        HleCallDisposition::Handled,
    );
    // Requires SE_MANAGE_VOLUME_NAME privilege; callers fall back cleanly to normal writes.
    st.set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
});

gui_abi_fn!(pub hle_is_user_an_admin() -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(SHELL32_DLL, "IsUserAnAdmin", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    0
});

gui_abi_fn!(pub hle_get_numa_highest_node_number(highest_node_number: *mut u32) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetNumaHighestNodeNumber",
        HleCallDisposition::Handled,
    );
    if !is_valid_mut_ptr(highest_node_number) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(highest_node_number, 0) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

gui_abi_fn!(pub hle_get_numa_node_processor_mask_ex(
    node: u16,
    processor_mask: *mut GroupAffinity,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetNumaNodeProcessorMaskEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_mut_ptr(processor_mask) || node != 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(usize::BITS as usize);
    let mask = if cpus >= usize::BITS as usize {
        usize::MAX
    } else {
        (1usize << cpus) - 1
    };
    unsafe {
        ptr::write_unaligned(
            processor_mask,
            GroupAffinity {
                mask,
                group: 0,
                reserved: [0; 3],
            },
        );
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

gui_abi_fn!(pub hle_open_file_mapping_a(
    dw_desired_access: u32,
    b_inherit_handle: i32,
    lp_name: *const u8,
) -> *mut c_void {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        KERNEL32_DLL,
        "OpenFileMappingA",
        HleCallDisposition::Handled,
    );
    let Some(name) = (unsafe { read_cstr_bounded(lp_name, MAX_CSTR_LEN) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let mut wide: Vec<u16> = name.encode_utf16().collect();
    wide.push(0);
    unsafe {
        super::cli_batch7_ext::hle_open_file_mapping_w(
            dw_desired_access,
            b_inherit_handle,
            wide.as_ptr(),
        )
    }
});

gui_abi_fn!(pub hle_get_stream_buffer_pointers(
    _stream: *mut c_void,
    base_out: *mut *mut *mut u8,
    ptr_out: *mut *mut *mut u8,
    cnt_out: *mut *mut i32,
) -> i32 {
    let st = &default_os_ext().gui_apps_ext;
    st.record_call(
        UCRTBASE_DLL,
        "_get_stream_buffer_pointers",
        HleCallDisposition::Handled,
    );
    if is_valid_mut_ptr(base_out) {
        DUMMY_STREAM_BASE.store(0, std::sync::atomic::Ordering::Release);
        unsafe {
            ptr::write_unaligned(base_out, (&raw const DUMMY_STREAM_BASE) as *mut *mut u8);
        }
    }
    if is_valid_mut_ptr(ptr_out) {
        DUMMY_STREAM_PTR.store(0, std::sync::atomic::Ordering::Release);
        unsafe {
            ptr::write_unaligned(ptr_out, (&raw const DUMMY_STREAM_PTR) as *mut *mut u8);
        }
    }
    if is_valid_mut_ptr(cnt_out) {
        DUMMY_STREAM_CNT.store(0, std::sync::atomic::Ordering::Release);
        unsafe {
            ptr::write_unaligned(cnt_out, (&raw const DUMMY_STREAM_CNT) as *mut i32);
        }
    }
    0
});

// ============================================================================
// Classification & Export Lookup
// ============================================================================

/// Returns the [`ImportResolution`] classification for exports handled by `gui_apps_ext`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (NTDLL_DLL, "RtlVerifyVersionInfo")
        | (
            KERNEL32_DLL | KERNELBASE_DLL,
            "PeekConsoleInputA"
            | "DebugBreakProcess"
            | "WinExec"
            | "lstrcatW"
            | "SetFileValidData"
            | "GetNumaHighestNodeNumber"
            | "GetNumaNodeProcessorMaskEx"
            | "OpenFileMappingA",
        )
        | (SHELL32_DLL, "IsUserAnAdmin")
        | (
            USER32_DLL,
            "CreateIcon"
            | "InvalidateRect"
            | "CloseWindow"
            | "GetPointerDeviceRects"
            | "IsRectEmpty"
            | "AdjustWindowRectExForDpi"
            | "EnableNonClientDpiScaling",
        )
        | (DWMAPI_DLL, "DwmGetCompositionTimingInfo")
        | (DCOMP_DLL, "DCompositionCreateDevice2")
        | (GDI32_DLL, "CreateFontW" | "CreatePen" | "Rectangle" | "ExtTextOutW")
        | (
            MSVCRT_DLL | UCRTBASE_DLL,
            "_itoa"
            | "_ltoa"
            | "_i64toa"
            | "_ultoa"
            | "_ui64toa"
            | "_strrev"
            | "_wcsrev"
            | "difftime"
            | "wcsstr"
            | "_wfullpath"
            | "_stat"
            | "_wstat"
            | "_chdir"
            | "_findfirst64"
            | "_findnext64"
            | "sprintf"
            | "_snwprintf"
            | "fscanf"
            | "_get_stream_buffer_pointers",
        )
        | (
            SETUPAPI_DLL,
            "SetupDiGetDeviceInterfaceDetailA" | "SetupDiGetDeviceRegistryPropertyA",
        )
        | (
            WINMM_DLL,
            "waveOutGetNumDevs"
            | "waveInGetNumDevs"
            | "waveOutGetDevCapsA"
            | "waveOutGetDevCapsW"
            | "waveInGetDevCapsA"
            | "waveInGetDevCapsW"
            | "waveOutGetErrorTextW"
            | "waveOutOpen"
            | "waveInOpen"
            | "waveOutClose"
            | "waveOutPrepareHeader"
            | "waveOutUnprepareHeader"
            | "waveOutReset"
            | "waveOutWrite"
            | "waveInClose"
            | "waveInPrepareHeader"
            | "waveInUnprepareHeader"
            | "waveInReset"
            | "waveInStart"
            | "waveInAddBuffer",
        )
        | (
            WINHTTP_DLL,
            "WinHttpSetCredentials" | "WinHttpQueryAuthSchemes" | "WinHttpSetStatusCallback",
        )
        | (RPCRT4_DLL, "UuidCreate")
        | (
            KERNEL32_DLL | KERNELBASE_DLL,
            "GetCommModemStatus"
            | "SetCommTimeouts"
            | "SetCommState"
            | "GetCommState"
            | "SetDefaultDllDirectories",
        )
        | (USER32_DLL, "SetKeyboardState")
        | (
            USER32_DLL,
            "CreateMenu"
            | "AppendMenuW"
            | "SetMenu"
            | "DrawMenuBar"
            | "GetMenuBarInfo"
            | "CreateAcceleratorTableW"
            | "DestroyAcceleratorTable"
            | "DrawIconEx"
            | "GetWindowDC"
            | "MapWindowPoints",
        )
        | (GDI32_DLL, "GetFontData")
        | (UXTHEME_DLL, "GetThemeFont" | "GetThemeSysFont") => {
            Some(ImportResolution::HleImplemented)
        }
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for exports handled by `gui_apps_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (NTDLL_DLL, "RtlVerifyVersionInfo") => hle_rtl_verify_version_info as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "PeekConsoleInputA") => {
            hle_peek_console_input_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "DebugBreakProcess") => {
            hle_debug_break_process as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WinExec") => hle_win_exec as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "lstrcatW") => hle_lstrcat_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SetFileValidData") => {
            hle_set_file_valid_data as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNumaHighestNodeNumber") => {
            hle_get_numa_highest_node_number as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNumaNodeProcessorMaskEx") => {
            hle_get_numa_node_processor_mask_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "OpenFileMappingA") => {
            hle_open_file_mapping_a as *const () as usize
        }
        (SHELL32_DLL, "IsUserAnAdmin") => hle_is_user_an_admin as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_get_stream_buffer_pointers") => {
            hle_get_stream_buffer_pointers as *const () as usize
        }
        (USER32_DLL, "CreateIcon") => hle_create_icon as *const () as usize,
        (USER32_DLL, "InvalidateRect") => hle_invalidate_rect as *const () as usize,
        (USER32_DLL, "CloseWindow") => hle_close_window as *const () as usize,
        (USER32_DLL, "GetPointerDeviceRects") => hle_get_pointer_device_rects as *const () as usize,
        (USER32_DLL, "IsRectEmpty") => hle_is_rect_empty as *const () as usize,
        (USER32_DLL, "AdjustWindowRectExForDpi") => {
            hle_adjust_window_rect_ex_for_dpi as *const () as usize
        }
        (USER32_DLL, "EnableNonClientDpiScaling") => {
            hle_enable_non_client_dpi_scaling as *const () as usize
        }
        (DWMAPI_DLL, "DwmGetCompositionTimingInfo") => {
            hle_dwm_get_composition_timing_info as *const () as usize
        }
        (DCOMP_DLL, "DCompositionCreateDevice2") => {
            hle_dcomposition_create_device2 as *const () as usize
        }
        (GDI32_DLL, "CreateFontW") => hle_create_font_w as *const () as usize,
        (GDI32_DLL, "CreatePen") => hle_create_pen as *const () as usize,
        (GDI32_DLL, "Rectangle") => hle_rectangle as *const () as usize,
        (GDI32_DLL, "ExtTextOutW") => hle_ext_text_out_w as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_itoa") => hle_itoa as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_ltoa") => hle_ltoa as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_i64toa") => hle_i64toa as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_ultoa") => hle_ultoa as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_ui64toa") => hle_ui64toa as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_strrev") => hle_strrev as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wcsrev") => hle_wcsrev as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "difftime") => hle_difftime as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "wcsstr") => hle_wcsstr as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wfullpath") => hle_wfullpath as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_stat") => hle_stat as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_wstat") => hle_wstat as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_chdir") => hle_chdir as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_findfirst64") => hle_findfirst64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_findnext64") => hle_findnext64 as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "sprintf") => hle_sprintf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "_snwprintf") => hle_snwprintf as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "fscanf") => hle_fscanf as *const () as usize,
        (SETUPAPI_DLL, "SetupDiGetDeviceInterfaceDetailA") => {
            hle_setup_di_get_device_interface_detail_a as *const () as usize
        }
        (SETUPAPI_DLL, "SetupDiGetDeviceRegistryPropertyA") => {
            hle_setup_di_get_device_registry_property_a as *const () as usize
        }
        (WINMM_DLL, "waveOutGetNumDevs") => hle_wave_out_get_num_devs as *const () as usize,
        (WINMM_DLL, "waveInGetNumDevs") => hle_wave_in_get_num_devs as *const () as usize,
        (WINMM_DLL, "waveOutGetDevCapsA") => hle_wave_out_get_dev_caps_a as *const () as usize,
        (WINMM_DLL, "waveInGetDevCapsA") => hle_wave_in_get_dev_caps_a as *const () as usize,
        (WINMM_DLL, "waveOutGetDevCapsW") => hle_wave_out_get_dev_caps_w as *const () as usize,
        (WINMM_DLL, "waveInGetDevCapsW") => hle_wave_in_get_dev_caps_w as *const () as usize,
        (WINMM_DLL, "waveOutGetErrorTextW") => hle_wave_out_get_error_text_w as *const () as usize,
        (WINMM_DLL, "waveOutOpen") => hle_wave_out_open as *const () as usize,
        (WINMM_DLL, "waveInOpen") => hle_wave_in_open as *const () as usize,
        (WINMM_DLL, "waveOutClose") => hle_wave_out_close as *const () as usize,
        (WINMM_DLL, "waveOutPrepareHeader") => hle_wave_out_prepare_header as *const () as usize,
        (WINMM_DLL, "waveOutUnprepareHeader") => {
            hle_wave_out_unprepare_header as *const () as usize
        }
        (WINMM_DLL, "waveOutReset") => hle_wave_out_reset as *const () as usize,
        (WINMM_DLL, "waveOutWrite") => hle_wave_out_write as *const () as usize,
        (WINMM_DLL, "waveInClose") => hle_wave_in_close as *const () as usize,
        (WINMM_DLL, "waveInPrepareHeader") => hle_wave_in_prepare_header as *const () as usize,
        (WINMM_DLL, "waveInUnprepareHeader") => hle_wave_in_unprepare_header as *const () as usize,
        (WINMM_DLL, "waveInReset") => hle_wave_in_reset as *const () as usize,
        (WINMM_DLL, "waveInStart") => hle_wave_in_start as *const () as usize,
        (WINMM_DLL, "waveInAddBuffer") => hle_wave_in_add_buffer as *const () as usize,
        (WINHTTP_DLL, "WinHttpSetCredentials") => hle_winhttp_set_credentials as *const () as usize,
        (WINHTTP_DLL, "WinHttpQueryAuthSchemes") => {
            hle_winhttp_query_auth_schemes as *const () as usize
        }
        (WINHTTP_DLL, "WinHttpSetStatusCallback") => {
            hle_winhttp_set_status_callback as *const () as usize
        }
        (RPCRT4_DLL, "UuidCreate") => hle_uuid_create as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCommModemStatus") => {
            hle_get_comm_modem_status as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetCommTimeouts") => {
            hle_set_comm_timeouts as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetCommState") => hle_set_comm_state as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCommState") => hle_get_comm_state as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SetDefaultDllDirectories") => {
            hle_set_default_dll_directories as *const () as usize
        }
        (USER32_DLL, "SetKeyboardState") => hle_set_keyboard_state as *const () as usize,
        (USER32_DLL, "CreateMenu") => hle_create_menu as *const () as usize,
        (USER32_DLL, "AppendMenuW") => hle_append_menu_w as *const () as usize,
        (USER32_DLL, "SetMenu") => hle_set_menu as *const () as usize,
        (USER32_DLL, "DrawMenuBar") => hle_draw_menu_bar as *const () as usize,
        (USER32_DLL, "GetMenuBarInfo") => hle_get_menu_bar_info as *const () as usize,
        (USER32_DLL, "CreateAcceleratorTableW") => {
            hle_create_accelerator_table_w as *const () as usize
        }
        (USER32_DLL, "DestroyAcceleratorTable") => {
            hle_destroy_accelerator_table as *const () as usize
        }
        (USER32_DLL, "DrawIconEx") => hle_draw_icon_ex as *const () as usize,
        (USER32_DLL, "GetWindowDC") => hle_get_window_dc as *const () as usize,
        (USER32_DLL, "MapWindowPoints") => hle_map_window_points as *const () as usize,
        (GDI32_DLL, "GetFontData") => hle_get_font_data as *const () as usize,
        (UXTHEME_DLL, "GetThemeFont") => hle_get_theme_font as *const () as usize,
        (UXTHEME_DLL, "GetThemeSysFont") => hle_get_theme_sys_font as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    struct DetachGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
    }
    impl DetachGuard {
        fn lock() -> Self {
            let _lock = crate::win64_os_ext::lock_global_os_ext_for_test();
            default_os_ext().gui_apps_ext.reset_tracked_state();
            Self { _lock }
        }
    }
    impl Drop for DetachGuard {
        fn drop(&mut self) {
            let st = &default_os_ext().gui_apps_ext;
            st.detach_runtime_hooks();
            st.reset_tracked_state();
        }
    }

    #[test]
    fn rtl_verify_version_info_checks_win10_15063_and_rejects_invalid() {
        let _guard = DetachGuard::lock();
        let mut osvi = [0u8; 284];
        osvi[0..4].copy_from_slice(&284u32.to_le_bytes());
        osvi[4..8].copy_from_slice(&10u32.to_le_bytes());
        osvi[8..12].copy_from_slice(&0u32.to_le_bytes());
        osvi[12..16].copy_from_slice(&15063u32.to_le_bytes());
        // VER_GREATER_EQUAL (3) for major (bit 0), minor (bit 3), build (bit 6).
        let cond_mask = (3u64) | (3u64 << 3) | (3u64 << 6);
        let status = unsafe { hle_rtl_verify_version_info(osvi.as_mut_ptr().cast(), 7, cond_mask) };
        assert_eq!(status, NTSTATUS_SUCCESS);

        // Require build 99999 -> NTSTATUS_REVISION_MISMATCH
        osvi[12..16].copy_from_slice(&99999u32.to_le_bytes());
        let status_hi =
            unsafe { hle_rtl_verify_version_info(osvi.as_mut_ptr().cast(), 7, cond_mask) };
        assert_eq!(status_hi, NTSTATUS_REVISION_MISMATCH);

        let status_null = unsafe { hle_rtl_verify_version_info(ptr::null_mut(), 7, cond_mask) };
        assert_eq!(status_null, NTSTATUS_INVALID_PARAMETER);
    }

    #[test]
    fn kernel32_and_user32_gui_helpers_work_safely() {
        let _guard = DetachGuard::lock();
        let mut read = 77u32;
        let mut buf = [0u8; 32];
        assert_eq!(
            unsafe {
                hle_peek_console_input_a(
                    0x1234 as *mut c_void,
                    buf.as_mut_ptr().cast(),
                    1,
                    &mut read,
                )
            },
            1
        );
        assert_eq!(read, 0);
        assert_eq!(unsafe { hle_debug_break_process(ptr::null_mut()) }, 0);
        assert_eq!(unsafe { hle_debug_break_process(0x1 as *mut c_void) }, 0);
        assert_eq!(
            unsafe { hle_win_exec(c"cmd.exe".as_ptr().cast(), 1) },
            ERROR_FILE_NOT_FOUND_UINT
        );

        let mut wide = [0u16; 32];
        for (i, u) in "hi ".encode_utf16().enumerate() {
            wide[i] = u;
        }
        let suf: Vec<u16> = "gui\0".encode_utf16().collect();
        let ret = unsafe { hle_lstrcat_w(wide.as_mut_ptr(), suf.as_ptr()) };
        assert_eq!(ret, wide.as_mut_ptr());
        let got = unsafe { read_wstr_bounded(wide.as_ptr(), 32) }.unwrap();
        assert_eq!(got, "hi gui");

        let and_bits = [0u8; 64];
        let xor_bits = [0u8; 1024];
        let icon = unsafe {
            hle_create_icon(
                ptr::null_mut(),
                16,
                16,
                1,
                32,
                and_bits.as_ptr(),
                xor_bits.as_ptr(),
            )
        };
        assert!(!icon.is_null());
        assert_eq!(default_os_ext().gui_apps_ext.icon_count(), 1);

        let rc = GuiRect {
            left: 10,
            top: 20,
            right: 100,
            bottom: 80,
        };
        assert_eq!(unsafe { hle_is_rect_empty(&rc) }, 0);
        let empty = GuiRect {
            left: 10,
            top: 20,
            right: 10,
            bottom: 80,
        };
        assert_eq!(unsafe { hle_is_rect_empty(&empty) }, 1);
        assert_eq!(unsafe { hle_is_rect_empty(ptr::null()) }, 1);

        assert_eq!(
            unsafe { hle_invalidate_rect(0x9001 as *mut c_void, &rc, 1) },
            1
        );
        assert!(default_os_ext().gui_apps_ext.is_hwnd_invalidated(0x9001));

        let mut win_rc = GuiRect {
            left: 100,
            top: 100,
            right: 900,
            bottom: 700,
        };
        assert_eq!(
            unsafe {
                hle_adjust_window_rect_ex_for_dpi(&mut win_rc, 0x00CF_0000, 0, 0x0004_0000, 96)
            },
            1
        );
        assert!(win_rc.left < 100 && win_rc.top < 100 && win_rc.right > 900 && win_rc.bottom > 700);
        assert_eq!(
            unsafe { hle_enable_non_client_dpi_scaling(0x9001 as *mut c_void) },
            1
        );
    }

    #[test]
    fn dwm_dcomp_and_gdi32_helpers_validate_and_track() {
        let _guard = DetachGuard::lock();
        let mut timing = [0u8; DWM_TIMING_INFO_SIZE];
        timing[0..4].copy_from_slice(&(DWM_TIMING_INFO_SIZE as u32).to_le_bytes());
        assert_eq!(
            unsafe { hle_dwm_get_composition_timing_info(ptr::null_mut(), timing.as_mut_ptr()) },
            S_OK
        );
        assert_eq!(u32::from_le_bytes(timing[4..8].try_into().unwrap()), 60);
        assert_eq!(u32::from_le_bytes(timing[8..12].try_into().unwrap()), 1);

        let mut bad_timing = [0u8; 64];
        bad_timing[0..4].copy_from_slice(&64u32.to_le_bytes());
        assert_eq!(
            unsafe {
                hle_dwm_get_composition_timing_info(ptr::null_mut(), bad_timing.as_mut_ptr())
            },
            E_INVALIDARG
        );

        let mut out_dev: *mut c_void = 0x1234 as *mut c_void;
        assert_eq!(
            unsafe { hle_dcomposition_create_device2(ptr::null_mut(), ptr::null(), &mut out_dev) },
            E_INVALIDARG
        );
        assert!(out_dev.is_null());
        assert_eq!(
            unsafe {
                hle_dcomposition_create_device2(
                    ptr::null_mut(),
                    (&crate::dcomp_com::IID_IDCOMPOSITION_DESKTOP_DEVICE
                        as *const crate::d3d12_com::Guid)
                        .cast(),
                    &mut out_dev,
                )
            },
            S_OK
        );
        assert!(!out_dev.is_null());
        unsafe {
            let vtbl = *(out_dev as *const *const *const c_void);
            #[cfg(target_arch = "x86_64")]
            let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            #[cfg(not(target_arch = "x86_64"))]
            let release: unsafe extern "C" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            assert_eq!(release(out_dev), 0);
        }

        let face: Vec<u16> = "Consolas\0".encode_utf16().collect();
        let font =
            unsafe { hle_create_font_w(16, 8, 0, 0, 400, 0, 0, 0, 0, 0, 0, 0, 0, face.as_ptr()) };
        assert!(!font.is_null());
        assert_eq!(default_os_ext().gui_apps_ext.font_count(), 1);

        let pen = unsafe { hle_create_pen(0, 2, 0x00FF_00AA) };
        assert!(!pen.is_null());
        assert_eq!(default_os_ext().gui_apps_ext.pen_count(), 1);

        assert_eq!(
            unsafe { hle_rectangle(0x42 as *mut c_void, 0, 0, 10, 10) },
            1
        );
        assert_eq!(default_os_ext().gui_apps_ext.draw_rect_call_count(), 1);
        let text: Vec<u16> = "Hello".encode_utf16().collect();
        assert_eq!(
            unsafe {
                hle_ext_text_out_w(
                    0x42 as *mut c_void,
                    0,
                    0,
                    0,
                    ptr::null(),
                    text.as_ptr(),
                    text.len() as u32,
                    ptr::null(),
                )
            },
            1
        );
        assert_eq!(default_os_ext().gui_apps_ext.ext_text_out_call_count(), 1);
    }

    #[test]
    fn crt_conversions_format_stat_and_findfirst64_work() {
        let _guard = DetachGuard::lock();
        let mut buf = [0u8; 128];
        unsafe {
            assert!(!hle_itoa(-42, buf.as_mut_ptr(), 10).is_null());
            assert_eq!(CStr::from_ptr(buf.as_ptr().cast()).to_str().unwrap(), "-42");
            assert!(!hle_ltoa(255, buf.as_mut_ptr(), 16).is_null());
            assert_eq!(CStr::from_ptr(buf.as_ptr().cast()).to_str().unwrap(), "ff");
            assert!(!hle_i64toa(-1234567890123, buf.as_mut_ptr(), 10).is_null());
            assert_eq!(
                CStr::from_ptr(buf.as_ptr().cast()).to_str().unwrap(),
                "-1234567890123"
            );
            assert!(!hle_ultoa(15, buf.as_mut_ptr(), 2).is_null());
            assert_eq!(
                CStr::from_ptr(buf.as_ptr().cast()).to_str().unwrap(),
                "1111"
            );
            assert!(!hle_ui64toa(u64::MAX, buf.as_mut_ptr(), 16).is_null());
            assert_eq!(
                CStr::from_ptr(buf.as_ptr().cast()).to_str().unwrap(),
                "ffffffffffffffff"
            );

            let mut rev = *b"abcd\0";
            hle_strrev(rev.as_mut_ptr());
            assert_eq!(&rev, b"dcba\0");

            let mut wrev: Vec<u16> = "ab12Z\0".encode_utf16().collect();
            let wret = hle_wcsrev(wrev.as_mut_ptr());
            assert_eq!(wret, wrev.as_mut_ptr());
            assert_eq!(wrev, "Z21ba\0".encode_utf16().collect::<Vec<u16>>());
            let mut wempty = [0u16];
            assert_eq!(hle_wcsrev(wempty.as_mut_ptr()), wempty.as_mut_ptr());
            assert_eq!(wempty, [0u16]);
            assert!(hle_wcsrev(ptr::null_mut()).is_null());

            assert!((hle_difftime(100, 40) - 60.0).abs() < f64::EPSILON);

            let hay: Vec<u16> = "alpha beta\0".encode_utf16().collect();
            let nee: Vec<u16> = "beta\0".encode_utf16().collect();
            let found = hle_wcsstr(hay.as_ptr(), nee.as_ptr());
            assert_eq!(found, hay.as_ptr().add(6));

            let s_fmt = c"id=%d hex=%04x name=%s";
            let name = c"lite";
            let n = hle_sprintf(
                buf.as_mut_ptr(),
                s_fmt.as_ptr().cast(),
                7,
                0x2a,
                name.as_ptr() as usize as u64,
                0,
                0,
                0,
            );
            let out = std::str::from_utf8(&buf[..n as usize]).unwrap();
            assert_eq!(out, "id=7 hex=002a name=lite");

            let mut wbuf = [0u16; 64];
            let wfmt: Vec<u16> = "n=%d\0".encode_utf16().collect();
            let wn = hle_snwprintf(wbuf.as_mut_ptr(), wbuf.len(), wfmt.as_ptr(), 9, 0, 0, 0, 0);
            assert_eq!(wn, 3);
            assert_eq!(read_wstr_bounded(wbuf.as_ptr(), 64).unwrap(), "n=9");

            assert_eq!(
                hle_fscanf(0x1 as *mut c_void, c"%d".as_ptr().cast(), 0, 0),
                EOF_VAL
            );
        }

        // _wstat + _findfirst64/_findnext64 against a temp dir.
        let dir = std::env::temp_dir().join(format!("al_gui_ext_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f1 = dir.join("a.txt");
        let f2 = dir.join("b.txt");
        std::fs::write(&f1, b"hello").unwrap();
        std::fs::write(&f2, b"world!").unwrap();

        let mut st_buf = CrtStat32::default();
        let f1_w: Vec<u16> = f1.to_string_lossy().encode_utf16().chain([0]).collect();
        assert_eq!(unsafe { hle_wstat(f1_w.as_ptr(), &mut st_buf) }, 0);
        assert_eq!(st_buf.st_size, 5);
        assert_ne!(st_buf.st_mode & _S_IFREG, 0);

        let pat = format!("{}/*.txt\0", dir.to_string_lossy());
        let mut fd = FindData64::default();
        let h = unsafe { hle_findfirst64(pat.as_ptr(), &mut fd) };
        assert!(h > 0);
        let mut seen = vec![unsafe {
            CStr::from_ptr(fd.name.as_ptr().cast())
                .to_string_lossy()
                .into_owned()
        }];
        while unsafe { hle_findnext64(h, &mut fd) } == 0 {
            seen.push(unsafe {
                CStr::from_ptr(fd.name.as_ptr().cast())
                    .to_string_lossy()
                    .into_owned()
            });
        }
        seen.sort();
        assert_eq!(seen, vec!["a.txt", "b.txt"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wfullpath_with_attached_vfs_returns_guest_path_not_host_root() {
        let _guard = DetachGuard::lock();
        let dir =
            std::env::temp_dir().join(format!("al_wfullpath_vfs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sample = dir.join("sample.c");
        std::fs::write(&sample, b"int main(void) { return 0; }\n").unwrap();

        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            0x6000_0000,
        ))));
        vfs.mount_root(r"D:\", &dir).unwrap();
        vfs.set_guest_cwd(r"D:\sub");
        default_os_ext().gui_apps_ext.attach_vfs(vfs);

        let rel: Vec<u16> = r"..\sample.c".encode_utf16().chain([0]).collect();
        let mut out = [0u16; 260];
        let ret = unsafe { hle_wfullpath(out.as_mut_ptr(), rel.as_ptr(), out.len()) };
        assert_eq!(ret, out.as_mut_ptr());
        let resolved = unsafe { read_wstr_bounded(out.as_ptr(), out.len()) }.unwrap();
        assert_eq!(resolved, r"D:\sample.c");
        let host_root_str = dir.to_string_lossy();
        assert!(!resolved.contains(host_root_str.as_ref()));

        // Confirm `_wstat` resolves the path returned by `_wfullpath`.
        let mut st_buf = CrtStat32::default();
        assert_eq!(unsafe { hle_wstat(out.as_ptr(), &mut st_buf) }, 0);
        assert_ne!(st_buf.st_mode & _S_IFREG, 0);
        assert!(st_buf.st_size > 0);

        default_os_ext().gui_apps_ext.detach_runtime_hooks();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stat_resolves_files_dirs_and_validates_errors() {
        let _guard = DetachGuard::lock();
        let dir = std::env::temp_dir().join(format!("al_stat32_vfs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("nested");
        std::fs::create_dir_all(&sub).unwrap();
        let payload = b"hello mingw stat!";
        std::fs::write(sub.join("data.bin"), payload).unwrap();

        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            0x6100_0000,
        ))));
        vfs.mount_root(r"S:\", &dir).unwrap();
        default_os_ext().gui_apps_ext.attach_vfs(vfs);

        assert_eq!(
            classify_export("msvcrt.dll", "_stat"),
            Some(ImportResolution::HleImplemented)
        );
        assert_eq!(
            classify_export("ucrtbase.dll", "_stat"),
            Some(ImportResolution::HleImplemented)
        );
        assert!(lookup_win64_os_export("msvcrt.dll", "_stat").is_some());
        assert!(lookup_win64_os_export("ucrtbase.dll", "_stat").is_some());
        assert_eq!(std::mem::size_of::<CrtStat32>(), 36);

        let mut st_buf = CrtStat32::default();
        assert_eq!(
            unsafe { hle_stat(c"S:\\nested\\data.bin".as_ptr().cast(), &mut st_buf) },
            0
        );
        assert_ne!(st_buf.st_mode & _S_IFREG, 0);
        assert_eq!(st_buf.st_mode & _S_IFDIR, 0);
        assert_eq!(st_buf.st_nlink, 1);
        assert_eq!(st_buf.st_size, payload.len() as i32);
        assert!(st_buf.st_mtime > 0);
        assert_eq!(THREAD_ERRNO.with(std::cell::Cell::get), 0);

        let mut dir_buf = CrtStat32::default();
        assert_eq!(
            unsafe { hle_stat(c"S:\\nested".as_ptr().cast(), &mut dir_buf) },
            0
        );
        assert_ne!(dir_buf.st_mode & _S_IFDIR, 0);
        assert_eq!(dir_buf.st_mode & _S_IFREG, 0);
        assert_eq!(THREAD_ERRNO.with(std::cell::Cell::get), 0);

        assert_eq!(
            unsafe { hle_stat(c"S:\\nested\\missing.bin".as_ptr().cast(), &mut st_buf) },
            -1
        );
        assert_eq!(THREAD_ERRNO.with(std::cell::Cell::get), 2);

        assert_eq!(unsafe { hle_stat(c"".as_ptr().cast(), &mut st_buf) }, -1);
        assert_eq!(THREAD_ERRNO.with(std::cell::Cell::get), 2);

        assert_eq!(unsafe { hle_stat(ptr::null(), &mut st_buf) }, -1);
        assert_eq!(THREAD_ERRNO.with(std::cell::Cell::get), 22);

        assert_eq!(
            unsafe { hle_stat(c"S:\\nested\\data.bin".as_ptr().cast(), ptr::null_mut()) },
            -1
        );
        assert_eq!(THREAD_ERRNO.with(std::cell::Cell::get), 22);

        default_os_ext().gui_apps_ext.detach_runtime_hooks();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn winmm_setupapi_and_lookup_table_cover_all_exports() {
        let _guard = DetachGuard::lock();
        assert_eq!(unsafe { hle_wave_out_get_num_devs() }, 1);
        assert_eq!(unsafe { hle_wave_in_get_num_devs() }, 0);
        assert_eq!(
            unsafe { hle_wave_out_get_dev_caps_w(0, ptr::null_mut(), 0) },
            MMSYSERR_INVALPARAM
        );
        assert_eq!(
            unsafe { hle_wave_out_get_dev_caps_w(99, ptr::null_mut(), 0) },
            MMSYSERR_BADDEVICEID
        );
        assert_eq!(
            unsafe { hle_wave_in_get_dev_caps_w(0, ptr::null_mut(), 0) },
            MMSYSERR_BADDEVICEID
        );
        let mut err_buf = [0u16; 64];
        assert_eq!(
            unsafe {
                hle_wave_out_get_error_text_w(MMSYSERR_BADDEVICEID, err_buf.as_mut_ptr(), 64)
            },
            MMSYSERR_NOERROR
        );
        assert!(unsafe { read_wstr_bounded(err_buf.as_ptr(), 64) }
            .unwrap()
            .contains("device"));

        let mut h_out: *mut c_void = 0x1 as *mut c_void;
        assert_eq!(
            unsafe { hle_wave_out_open(&mut h_out, 0, ptr::null(), 0, 0, 0) },
            MMSYSERR_INVALPARAM
        );
        assert!(h_out.is_null());
        assert_eq!(
            unsafe { hle_wave_out_open(&mut h_out, 99, ptr::null(), 0, 0, 0) },
            MMSYSERR_BADDEVICEID
        );
        assert!(h_out.is_null());

        let mut req = 99u32;
        assert_eq!(
            unsafe {
                hle_setup_di_get_device_interface_detail_a(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    &mut req,
                    ptr::null_mut(),
                )
            },
            0
        );
        assert_eq!(req, 0);

        let all = [
            ("ntdll.dll", "RtlVerifyVersionInfo"),
            ("kernel32.dll", "PeekConsoleInputA"),
            ("kernel32.dll", "DebugBreakProcess"),
            ("kernel32.dll", "WinExec"),
            ("kernel32.dll", "lstrcatW"),
            ("user32.dll", "CreateIcon"),
            ("user32.dll", "InvalidateRect"),
            ("user32.dll", "CloseWindow"),
            ("user32.dll", "GetPointerDeviceRects"),
            ("user32.dll", "IsRectEmpty"),
            ("user32.dll", "AdjustWindowRectExForDpi"),
            ("user32.dll", "EnableNonClientDpiScaling"),
            ("dwmapi.dll", "DwmGetCompositionTimingInfo"),
            ("dcomp.dll", "DCompositionCreateDevice2"),
            ("gdi32.dll", "CreateFontW"),
            ("gdi32.dll", "CreatePen"),
            ("gdi32.dll", "Rectangle"),
            ("gdi32.dll", "ExtTextOutW"),
            ("msvcrt.dll", "_itoa"),
            ("msvcrt.dll", "_ltoa"),
            ("msvcrt.dll", "_i64toa"),
            ("msvcrt.dll", "_ultoa"),
            ("msvcrt.dll", "_ui64toa"),
            ("msvcrt.dll", "_strrev"),
            ("msvcrt.dll", "_wcsrev"),
            ("ucrtbase.dll", "_wcsrev"),
            ("msvcrt.dll", "difftime"),
            ("msvcrt.dll", "wcsstr"),
            ("msvcrt.dll", "_wfullpath"),
            ("msvcrt.dll", "_wstat"),
            ("msvcrt.dll", "_chdir"),
            ("msvcrt.dll", "_findfirst64"),
            ("msvcrt.dll", "_findnext64"),
            ("msvcrt.dll", "sprintf"),
            ("msvcrt.dll", "_snwprintf"),
            ("msvcrt.dll", "fscanf"),
            ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailA"),
            ("setupapi.dll", "SetupDiGetDeviceRegistryPropertyA"),
            ("winmm.dll", "waveOutGetNumDevs"),
            ("winmm.dll", "waveInGetNumDevs"),
            ("winmm.dll", "waveOutGetDevCapsA"),
            ("winmm.dll", "waveOutGetDevCapsW"),
            ("winmm.dll", "waveInGetDevCapsA"),
            ("winmm.dll", "waveInGetDevCapsW"),
            ("winmm.dll", "waveOutGetErrorTextW"),
            ("winmm.dll", "waveOutOpen"),
            ("winmm.dll", "waveInOpen"),
            ("winmm.dll", "waveOutClose"),
            ("winmm.dll", "waveOutPrepareHeader"),
            ("winmm.dll", "waveOutUnprepareHeader"),
            ("winmm.dll", "waveOutReset"),
            ("winmm.dll", "waveOutWrite"),
            ("winmm.dll", "waveInClose"),
            ("winmm.dll", "waveInPrepareHeader"),
            ("winmm.dll", "waveInUnprepareHeader"),
            ("winmm.dll", "waveInReset"),
            ("winmm.dll", "waveInStart"),
            ("winmm.dll", "waveInAddBuffer"),
            ("winhttp.dll", "WinHttpSetCredentials"),
            ("winhttp.dll", "WinHttpQueryAuthSchemes"),
            ("winhttp.dll", "WinHttpSetStatusCallback"),
            ("rpcrt4.dll", "UuidCreate"),
            ("kernel32.dll", "GetCommModemStatus"),
            ("kernel32.dll", "SetCommTimeouts"),
            ("kernel32.dll", "SetCommState"),
            ("kernel32.dll", "GetCommState"),
            ("kernel32.dll", "SetDefaultDllDirectories"),
            ("user32.dll", "SetKeyboardState"),
            ("gdi32.dll", "GetFontData"),
            ("uxtheme.dll", "GetThemeFont"),
            ("uxtheme.dll", "GetThemeSysFont"),
            ("user32.dll", "CreateMenu"),
            ("user32.dll", "AppendMenuW"),
            ("user32.dll", "SetMenu"),
            ("user32.dll", "DrawMenuBar"),
            ("user32.dll", "GetMenuBarInfo"),
            ("user32.dll", "CreateAcceleratorTableW"),
            ("user32.dll", "DestroyAcceleratorTable"),
            ("user32.dll", "DrawIconEx"),
            ("user32.dll", "GetWindowDC"),
            ("user32.dll", "MapWindowPoints"),
        ];
        assert_eq!(all.len(), 81);
        for (dll, sym) in all {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "{dll}!{sym}"
            );
            assert!(lookup_export(dll, sym).is_some(), "{dll}!{sym}");
        }
    }

    #[test]
    fn wezterm_support_exports_behave_safely() {
        let _guard = DetachGuard::lock();
        let mut u1 = [0u8; 16];
        let mut u2 = [0u8; 16];
        unsafe {
            assert_eq!(hle_uuid_create(ptr::null_mut()), RPC_S_INVALID_ARG);
            assert_eq!(hle_uuid_create(u1.as_mut_ptr()), RPC_S_OK);
            assert_eq!(hle_uuid_create(u2.as_mut_ptr()), RPC_S_OK);
            assert_ne!(u1, u2);
            assert_eq!(u1[6] >> 4, 4);
            assert_eq!(u1[8] >> 6, 2);

            assert_eq!(
                hle_winhttp_set_credentials(
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                1
            );
            let mut sch = 9u32;
            assert_eq!(
                hle_winhttp_query_auth_schemes(
                    ptr::null_mut(),
                    &mut sch,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(sch, 0);
            assert!(
                hle_winhttp_set_status_callback(ptr::null_mut(), ptr::null_mut(), 0, 0).is_null()
            );

            assert_eq!(
                hle_get_comm_modem_status(ptr::null_mut(), ptr::null_mut()),
                0
            );
            assert_eq!(hle_set_comm_timeouts(ptr::null_mut(), ptr::null()), 0);
            assert_eq!(hle_set_comm_state(ptr::null_mut(), ptr::null()), 0);
            assert_eq!(hle_get_comm_state(ptr::null_mut(), ptr::null_mut()), 0);
            assert_eq!(hle_set_default_dll_directories(0x800), 1);

            let ks = [0u8; 256];
            assert_eq!(hle_set_keyboard_state(ptr::null()), 0);
            assert_eq!(hle_set_keyboard_state(ks.as_ptr()), 1);
            assert_eq!(
                hle_get_font_data(ptr::null_mut(), 0, 0, ptr::null_mut(), 0),
                GDI_ERROR
            );

            let mut lf = [0u8; LOGFONTW_SIZE];
            assert_eq!(
                hle_get_theme_font(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                hle_get_theme_font(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, lf.as_mut_ptr()),
                ERROR_NOT_FOUND_HR
            );
            assert_eq!(
                hle_get_theme_sys_font(ptr::null_mut(), 801, ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                hle_get_theme_sys_font(ptr::null_mut(), 801, lf.as_mut_ptr()),
                S_OK
            );
            assert_eq!(i32::from_le_bytes(lf[0..4].try_into().unwrap()), -16);
            assert_eq!(i32::from_le_bytes(lf[16..20].try_into().unwrap()), 400);
        }
    }

    #[test]
    fn lapce_menu_accel_icon_dc_and_coord_exports_work() {
        let _guard = DetachGuard::lock();
        unsafe {
            let menu = hle_create_menu();
            assert!(!menu.is_null());
            let sub = hle_create_menu();
            let label: Vec<u16> = "&File\0".encode_utf16().collect();
            assert_eq!(
                hle_append_menu_w(menu, MF_POPUP, sub as usize, label.as_ptr()),
                1
            );
            assert_eq!(hle_append_menu_w(menu, MF_SEPARATOR, 0, ptr::null()), 1);
            let hwnd = 0x10_1234usize as *mut c_void;
            assert_eq!(hle_set_menu(hwnd, menu), 1);
            assert_eq!(hle_draw_menu_bar(hwnd), 1);
            assert_eq!(
                default_os_ext().gui_apps_ext.window_menu(hwnd as usize),
                menu as usize
            );

            let mut mbi = GuiMenuBarInfo {
                cb_size: MENUBARINFO_SIZE,
                ..Default::default()
            };
            assert_eq!(hle_get_menu_bar_info(hwnd, OBJID_MENU, 0, &mut mbi), 1);
            assert_eq!(mbi.h_menu, menu as usize);
            assert_eq!(hle_set_menu(hwnd, ptr::null_mut()), 1);
            assert_eq!(hle_get_menu_bar_info(hwnd, OBJID_MENU, 0, &mut mbi), 0);

            assert_eq!(
                default_os_ext().godot_user32_final_a_m.destroy_menu(menu),
                1
            );

            let accels = [[0x09u8, 0, b'S', 0, 1, 0], [0x09u8, 0, b'Q', 0, 2, 0]];
            let h_acc = hle_create_accelerator_table_w(accels.as_ptr(), 2);
            assert!(!h_acc.is_null());
            assert_eq!(hle_destroy_accelerator_table(h_acc), 1);
            assert_eq!(hle_destroy_accelerator_table(h_acc), 0);

            let dc = hle_get_window_dc(ptr::null_mut());
            assert_eq!(dc as usize, SCREEN_DC_HANDLE);
            assert_eq!(
                hle_draw_icon_ex(
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    16,
                    16,
                    0,
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(
                hle_draw_icon_ex(dc, 0, 0, ptr::null_mut(), 16, 16, 0, ptr::null_mut(), 0),
                1
            );

            let mut pts = [[10i32, 20], [30, 40]];
            let delta =
                hle_map_window_points(ptr::null_mut(), ptr::null_mut(), pts.as_mut_ptr(), 2);
            assert_eq!(delta, 0);
            assert_eq!(pts, [[10, 20], [30, 40]]);
        }
    }

    #[test]
    fn entry520_invalidate_rect_drains_close_window_and_pointer_rects() {
        let _guard = DetachGuard::lock();
        let st = &default_os_ext().gui_apps_ext;
        st.reset_tracked_state();
        unsafe {
            let hwnd = 0x5200_1111usize as *mut c_void;
            assert_eq!(hle_invalidate_rect(hwnd, ptr::null(), 1), 1);
            assert!(st.is_hwnd_invalidated(hwnd as usize));
            let (hwnds, dirty_all) = st.take_invalidated_hwnds();
            assert_eq!(hwnds, vec![hwnd as usize]);
            assert!(!dirty_all);
            assert!(!st.is_hwnd_invalidated(hwnd as usize));

            assert_eq!(hle_invalidate_rect(ptr::null_mut(), ptr::null(), 1), 1);
            let (hwnds2, dirty_all2) = st.take_invalidated_hwnds();
            assert!(hwnds2.is_empty());
            assert!(dirty_all2);

            assert_eq!(hle_close_window(ptr::null_mut()), 0);
            assert_eq!(hle_close_window(hwnd), 1);

            let mut r1 = GuiRect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            let mut r2 = r1;
            assert_eq!(
                hle_get_pointer_device_rects(ptr::null_mut(), &mut r1, &mut r2),
                0
            );
            assert_eq!(hle_get_pointer_device_rects(hwnd, &mut r1, &mut r2), 0);
        }
    }
}
