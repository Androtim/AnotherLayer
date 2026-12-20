//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch1`) closing classic native Win32,
//! GDI, ANSI dialog/menu, UxTheme, UCRT, and MSVC atomic-wait gaps surfaced while bringing up
//! established human-written permissive C and C++ desktop applications on Linux Wayland for
//! Entry #365:
//! - `putty.exe`, `puttygen.exe`, `pterm.exe`, `pageant.exe` (MIT, C native Win32)
//! - `SciTE.exe` (HPND/MIT-like, C++ native Win32)
//! - `love.exe` (Zlib, C++ SDL2/OpenGL, unblocking MSVCR120 cascade)
//! - `SHADERed.exe` (MIT, C++ Dear ImGui/SDL2/OpenGL, unblocking SDL2 cascade)
//! - `tracy-profiler.exe` (BSD-3-Clause, C++ Dear ImGui/OpenGL)
//!
//! Zero external crates, zero host device/registry/system-clock escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK, UCRT, and C++20 STL ABI documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::default_os_ext;
use super::gui_apps_ext;
use super::read_cstr_bounded;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NO_MORE_ITEMS: u32 = 259;
const S_OK: i32 = 0;
const E_POINTER: i32 = -2147467261; // 0x80004003
const E_FAIL: i32 = -2147467259; // 0x80004005

const MM_TEXT: i32 = 1;
const TRANSPARENT_BK: i32 = 1;
const SIMPLEREGION: i32 = 2;
const ERROR_RGN: i32 = 0;
const CLR_INVALID: u32 = 0xFFFF_FFFF;
const CP_ACP: u32 = 1252;
const DEFAULT_CHAR_WIDTH_PX: i32 = 8;
const DEFAULT_CHAR_HEIGHT_PX: i32 = 16;

const PALETTE_HANDLE_BASE: usize = 0x5041_0001;
const ACCEL_HANDLE_BASE: usize = 0x4143_0001;
const DWP_HANDLE_BASE: usize = 0x4457_0001;
const BRUSH_HANDLE_BASE: usize = 0x4252_0001;
const PEN_HANDLE_BASE: usize = 0x5045_0001;
const TIMERQ_HANDLE_BASE: usize = 0x5451_0001;

static NEXT_PALETTE_HANDLE: AtomicUsize = AtomicUsize::new(PALETTE_HANDLE_BASE);
static NEXT_ACCEL_HANDLE: AtomicUsize = AtomicUsize::new(ACCEL_HANDLE_BASE);
static NEXT_DWP_HANDLE: AtomicUsize = AtomicUsize::new(DWP_HANDLE_BASE);
static NEXT_BRUSH_HANDLE: AtomicUsize = AtomicUsize::new(BRUSH_HANDLE_BASE);
static NEXT_PEN_HANDLE: AtomicUsize = AtomicUsize::new(PEN_HANDLE_BASE);
static NEXT_TIMERQ_HANDLE: AtomicUsize = AtomicUsize::new(TIMERQ_HANDLE_BASE);
static CURRENT_MAP_MODE: AtomicUsize = AtomicUsize::new(MM_TEXT as usize);

static DLG_CHECK_STATE: OnceLock<Mutex<BTreeMap<(usize, i32), u32>>> = OnceLock::new();
static DLG_TEXT_STATE: OnceLock<Mutex<BTreeMap<(usize, i32), String>>> = OnceLock::new();
static PALETTE_ENTRIES: OnceLock<Mutex<BTreeMap<usize, Vec<u32>>>> = OnceLock::new();
static LAST_ATOMIC_NOTIFY_COUNT: AtomicU64 = AtomicU64::new(0);

fn dlg_check_state() -> &'static Mutex<BTreeMap<(usize, i32), u32>> {
    DLG_CHECK_STATE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn dlg_text_state() -> &'static Mutex<BTreeMap<(usize, i32), String>> {
    DLG_TEXT_STATE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn palette_entries() -> &'static Mutex<BTreeMap<usize, Vec<u32>>> {
    PALETTE_ENTRIES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn atomic_wait_lock() -> &'static (Mutex<u64>, Condvar) {
    static LOCK: OnceLock<(Mutex<u64>, Condvar)> = OnceLock::new();
    LOCK.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_user32_batch6.set_last_error(code);
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb1_abi_fn {
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb1_abi_fn {
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- Win32 ABI Structs ----

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinPoint {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinSize {
    pub cx: i32,
    pub cy: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryStatus {
    pub dw_length: u32,
    pub dw_memory_load: u32,
    pub dw_total_phys: usize,
    pub dw_avail_phys: usize,
    pub dw_total_page_file: usize,
    pub dw_avail_page_file: usize,
    pub dw_total_virtual: usize,
    pub dw_avail_virtual: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LogFontA {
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
    pub lf_face_name: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextMetricA {
    pub tm_height: i32,
    pub tm_ascent: i32,
    pub tm_descent: i32,
    pub tm_internal_leading: i32,
    pub tm_external_leading: i32,
    pub tm_ave_char_width: i32,
    pub tm_max_char_width: i32,
    pub tm_weight: i32,
    pub tm_overhang: i32,
    pub tm_digitized_aspect_x: i32,
    pub tm_digitized_aspect_y: i32,
    pub tm_first_char: u8,
    pub tm_last_char: u8,
    pub tm_default_char: u8,
    pub tm_break_char: u8,
    pub tm_italic: u8,
    pub tm_underlined: u8,
    pub tm_struck_out: u8,
    pub tm_pitch_and_family: u8,
    pub tm_char_set: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AbcFloat {
    pub abcf_a: f32,
    pub abcf_b: f32,
    pub abcf_c: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LogPaletteHeader {
    pub pal_version: u16,
    pub pal_num_entries: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CharsetInfo {
    pub ci_charset: u32,
    pub ci_acp: u32,
    pub fs_usb: [u32; 4],
    pub fs_csb: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GcpResultsW {
    pub l_struct_size: u32,
    pub lp_out_string: *mut u16,
    pub lp_order: *mut u32,
    pub lp_dx: *mut i32,
    pub lp_caret_pos: *mut i32,
    pub lp_class: *mut u8,
    pub lp_glyphs: *mut u16,
    pub n_glyphs: u32,
    pub n_max_fit: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ScrollInfo {
    pub cb_size: u32,
    pub f_mask: u32,
    pub n_min: i32,
    pub n_max: i32,
    pub n_page: u32,
    pub n_pos: i32,
    pub n_track_pos: i32,
}

unsafe fn write_cstr_buf(dst: *mut u8, cap: usize, text: &str) -> usize {
    if !is_valid_mut_ptr(dst) || cap == 0 {
        return 0;
    }
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(cap - 1);
    if copy_len > 0 {
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy_len) };
    }
    unsafe { ptr::write_unaligned(dst.add(copy_len), 0) };
    copy_len
}

unsafe fn read_utf16_z(src: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(src) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = unsafe { ptr::read_unaligned(src.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

// ---- 1. advapi32.dll (Legacy ANSI registry wrappers -> sandboxed advapi32 state) ----

hcb1_abi_fn!(pub hle_reg_open_key_a(
    h_key: usize,
    lp_sub_key: *const u8,
    phk_result: *mut usize,
) -> u32 {
    if !is_valid_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER;
    }
    let sub = unsafe { read_cstr_bounded(lp_sub_key, 1024) };
    match default_os_ext()
        .advapi32
        .reg_open_key(h_key, sub.as_deref(), false, None)
    {
        Ok(handle) => {
            unsafe { ptr::write_unaligned(phk_result, handle) };
            ERROR_SUCCESS
        }
        Err(err) => {
            unsafe { ptr::write_unaligned(phk_result, 0) };
            err
        }
    }
});

hcb1_abi_fn!(pub hle_reg_delete_key_a(
    h_key: usize,
    lp_sub_key: *const u8,
) -> u32 {
    let Some(sub) = (unsafe { read_cstr_bounded(lp_sub_key, 1024) }) else {
        return ERROR_INVALID_PARAMETER;
    };
    let _ = (h_key, sub);
    // Do not touch host registry; report not found in clean sandbox hive.
    ERROR_FILE_NOT_FOUND
});

hcb1_abi_fn!(pub hle_reg_enum_key_a(
    _h_key: usize,
    _dw_index: u32,
    lp_name: *mut u8,
    cch_name: u32,
) -> u32 {
    if is_valid_mut_ptr(lp_name) && cch_name > 0 {
        unsafe { ptr::write_unaligned(lp_name, 0) };
    }
    ERROR_NO_MORE_ITEMS
});

// ---- 2. kernel32.dll ----

hcb1_abi_fn!(pub hle_global_memory_status(lp_buffer: *mut MemoryStatus) -> () {
    if !is_valid_mut_ptr(lp_buffer) {
        return;
    }
    let total_phys: usize = 8 * 1024 * 1024 * 1024;
    let avail_phys: usize = 4 * 1024 * 1024 * 1024;
    let status = MemoryStatus {
        dw_length: std::mem::size_of::<MemoryStatus>() as u32,
        dw_memory_load: 50,
        dw_total_phys: total_phys,
        dw_avail_phys: avail_phys,
        dw_total_page_file: total_phys * 2,
        dw_avail_page_file: avail_phys * 2,
        dw_total_virtual: 0x7FFF_FFFF,
        dw_avail_virtual: 0x7000_0000,
    };
    unsafe { ptr::write_unaligned(lp_buffer, status) };
});

hcb1_abi_fn!(pub hle_set_local_time(_lp_system_time: *const u16) -> i32 {
    // Sandboxed: never alter the host OS clock.
    set_last_error(ERROR_SUCCESS);
    1
});

hcb1_abi_fn!(pub hle_create_timer_queue() -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    NEXT_TIMERQ_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

// ---- 3. shell32.dll ----

hcb1_abi_fn!(pub hle_shell_notify_icon_a(_dw_message: u32, lp_data: *const c_void) -> i32 {
    if !is_valid_ptr(lp_data) {
        return 0;
    }
    1
});

#[repr(C)]
#[allow(dead_code)]
struct ImallocVtable {
    query_interface: usize,
    add_ref: usize,
    release: usize,
    alloc: usize,
    realloc: usize,
    free: usize,
    get_size: usize,
    did_alloc: usize,
    heap_minimize: usize,
}

hcb1_abi_fn!(imalloc_qi(_this: *mut c_void, _riid: *const c_void, ppv: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(ppv) {
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    E_FAIL
});
hcb1_abi_fn!(imalloc_add_ref(_this: *mut c_void) -> u32 { 1 });
hcb1_abi_fn!(imalloc_release(_this: *mut c_void) -> u32 { 1 });
hcb1_abi_fn!(imalloc_alloc(_this: *mut c_void, cb: usize) -> *mut c_void {
    unsafe { super::ole32::hle_co_task_mem_alloc(cb) }
});
hcb1_abi_fn!(imalloc_realloc(_this: *mut c_void, pv: *mut c_void, cb: usize) -> *mut c_void {
    unsafe {
        super::ole32::hle_co_task_mem_free(pv);
        super::ole32::hle_co_task_mem_alloc(cb)
    }
});
hcb1_abi_fn!(imalloc_free(_this: *mut c_void, pv: *mut c_void) -> () {
    unsafe { super::ole32::hle_co_task_mem_free(pv) };
});
hcb1_abi_fn!(imalloc_get_size(_this: *mut c_void, _pv: *const c_void) -> usize { usize::MAX });
hcb1_abi_fn!(imalloc_did_alloc(_this: *mut c_void, _pv: *const c_void) -> i32 { -1 });
hcb1_abi_fn!(imalloc_heap_minimize(_this: *mut c_void) -> () {});

static IMALLOC_OBJ: OnceLock<usize> = OnceLock::new();

fn sandbox_imalloc_ptr() -> *mut c_void {
    let addr = *IMALLOC_OBJ.get_or_init(|| {
        let vt = Box::leak(Box::new(ImallocVtable {
            query_interface: imalloc_qi as *const () as usize,
            add_ref: imalloc_add_ref as *const () as usize,
            release: imalloc_release as *const () as usize,
            alloc: imalloc_alloc as *const () as usize,
            realloc: imalloc_realloc as *const () as usize,
            free: imalloc_free as *const () as usize,
            get_size: imalloc_get_size as *const () as usize,
            did_alloc: imalloc_did_alloc as *const () as usize,
            heap_minimize: imalloc_heap_minimize as *const () as usize,
        }));
        let obj = Box::leak(Box::new(vt as *const ImallocVtable as usize));
        obj as *mut usize as usize
    });
    addr as *mut c_void
}

hcb1_abi_fn!(pub hle_sh_get_malloc(pp_malloc: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_malloc) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_malloc, sandbox_imalloc_ptr()) };
    S_OK
});

// ---- 4. gdi32.dll ----

hcb1_abi_fn!(pub hle_create_font_a(
    c_height: i32,
    c_width: i32,
    c_escapement: i32,
    c_orientation: i32,
    c_weight: i32,
    b_italic: u32,
    b_underline: u32,
    b_strike_out: u32,
    i_char_set: u32,
    i_out_precision: u32,
    i_clip_precision: u32,
    i_quality: u32,
    i_pitch_and_family: u32,
    psz_face_name: *const u8,
) -> *mut c_void {
    let face = unsafe { read_cstr_bounded(psz_face_name, 64) }.unwrap_or_default();
    let mut wide: Vec<u16> = face.encode_utf16().collect();
    wide.push(0);
    unsafe {
        gui_apps_ext::hle_create_font_w(
            c_height,
            c_width,
            c_escapement,
            c_orientation,
            c_weight,
            b_italic,
            b_underline,
            b_strike_out,
            i_char_set,
            i_out_precision,
            i_clip_precision,
            i_quality,
            i_pitch_and_family,
            wide.as_ptr(),
        )
    }
});

hcb1_abi_fn!(pub hle_create_font_indirect_a(lplf: *const LogFontA) -> *mut c_void {
    if !is_valid_ptr(lplf) {
        return ptr::null_mut();
    }
    let lf = unsafe { ptr::read_unaligned(lplf) };
    let nul = lf
        .lf_face_name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(lf.lf_face_name.len());
    let mut face_buf = [0u8; 33];
    face_buf[..nul].copy_from_slice(&lf.lf_face_name[..nul]);
    unsafe {
        hle_create_font_a(
            lf.lf_height,
            lf.lf_width,
            lf.lf_escapement,
            lf.lf_orientation,
            lf.lf_weight,
            u32::from(lf.lf_italic),
            u32::from(lf.lf_underline),
            u32::from(lf.lf_strike_out),
            u32::from(lf.lf_char_set),
            u32::from(lf.lf_out_precision),
            u32::from(lf.lf_clip_precision),
            u32::from(lf.lf_quality),
            u32::from(lf.lf_pitch_and_family),
            face_buf.as_ptr(),
        )
    }
});

hcb1_abi_fn!(pub hle_create_palette(plpal: *const LogPaletteHeader) -> *mut c_void {
    if !is_valid_ptr(plpal) {
        return ptr::null_mut();
    }
    let hdr = unsafe { ptr::read_unaligned(plpal) };
    let n = hdr.pal_num_entries as usize;
    let base = unsafe { plpal.cast::<u8>().add(4).cast::<u32>() };
    let mut entries = Vec::with_capacity(n);
    for i in 0..n {
        entries.push(unsafe { ptr::read_unaligned(base.add(i)) });
    }
    let h = NEXT_PALETTE_HANDLE.fetch_add(1, Ordering::Relaxed);
    palette_entries()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, entries);
    h as *mut c_void
});

hcb1_abi_fn!(pub hle_select_palette(
    _hdc: *mut c_void,
    h_pal: *mut c_void,
    _b_force_bkgd: i32,
) -> *mut c_void {
    h_pal
});

hcb1_abi_fn!(pub hle_realize_palette(_hdc: *mut c_void) -> u32 { 0 });
hcb1_abi_fn!(pub hle_unrealize_object(_h: *mut c_void) -> i32 { 1 });
hcb1_abi_fn!(pub hle_update_colors(_hdc: *mut c_void) -> i32 { 1 });

hcb1_abi_fn!(pub hle_set_palette_entries(
    h_pal: *mut c_void,
    i_start: u32,
    c_entries: u32,
    p_pal_entries: *const u32,
) -> u32 {
    if h_pal.is_null() || (c_entries > 0 && !is_valid_ptr(p_pal_entries)) {
        return 0;
    }
    let mut guard = palette_entries()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(vec) = guard.get_mut(&(h_pal as usize)) else {
        return 0;
    };
    let start = i_start as usize;
    let mut written = 0u32;
    for i in 0..c_entries as usize {
        if start + i >= vec.len() {
            break;
        }
        vec[start + i] = unsafe { ptr::read_unaligned(p_pal_entries.add(i)) };
        written += 1;
    }
    written
});

hcb1_abi_fn!(pub hle_ext_text_out_a(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    options: u32,
    lprect: *const gui_apps_ext::GuiRect,
    lp_string: *const u8,
    c: u32,
    lp_dx: *const i32,
) -> i32 {
    if hdc.is_null() || (c > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    let mut wide = Vec::with_capacity(c as usize);
    for i in 0..c as usize {
        let b = unsafe { ptr::read_unaligned(lp_string.add(i)) };
        wide.push(u16::from(b));
    }
    unsafe {
        gui_apps_ext::hle_ext_text_out_w(hdc, x, y, options, lprect, wide.as_ptr(), c, lp_dx)
    }
});

hcb1_abi_fn!(pub hle_text_out_a(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    lp_string: *const u8,
    c: i32,
) -> i32 {
    if c < 0 {
        return 0;
    }
    unsafe {
        hle_ext_text_out_a(
            hdc,
            x,
            y,
            0,
            ptr::null(),
            lp_string,
            c as u32,
            ptr::null(),
        )
    }
});

hcb1_abi_fn!(pub hle_get_bk_mode(_hdc: *mut c_void) -> i32 { TRANSPARENT_BK });

hcb1_abi_fn!(pub hle_get_text_metrics_a(_hdc: *mut c_void, lptm: *mut TextMetricA) -> i32 {
    if !is_valid_mut_ptr(lptm) {
        return 0;
    }
    let tm = TextMetricA {
        tm_height: DEFAULT_CHAR_HEIGHT_PX,
        tm_ascent: 13,
        tm_descent: 3,
        tm_internal_leading: 2,
        tm_external_leading: 0,
        tm_ave_char_width: DEFAULT_CHAR_WIDTH_PX,
        tm_max_char_width: DEFAULT_CHAR_WIDTH_PX,
        tm_weight: 400,
        tm_overhang: 0,
        tm_digitized_aspect_x: 96,
        tm_digitized_aspect_y: 96,
        tm_first_char: 32,
        tm_last_char: 255,
        tm_default_char: b'?',
        tm_break_char: b' ',
        tm_italic: 0,
        tm_underlined: 0,
        tm_struck_out: 0,
        tm_pitch_and_family: 0,
        tm_char_set: 0,
    };
    unsafe { ptr::write_unaligned(lptm, tm) };
    1
});

hcb1_abi_fn!(pub hle_get_outline_text_metrics_a(
    _hdc: *mut c_void,
    cj_copy: u32,
    potm: *mut u8,
) -> u32 {
    const OTM_MIN_SIZE: u32 = 212;
    if potm.is_null() || cj_copy == 0 {
        return OTM_MIN_SIZE;
    }
    if !is_valid_mut_ptr(potm) {
        return 0;
    }
    let n = (cj_copy as usize).min(OTM_MIN_SIZE as usize);
    unsafe { ptr::write_bytes(potm, 0, n) };
    if cj_copy >= 4 {
        unsafe { ptr::write_unaligned(potm.cast::<u32>(), OTM_MIN_SIZE) };
    }
    if cj_copy >= 4 + std::mem::size_of::<TextMetricA>() as u32 {
        unsafe { hle_get_text_metrics_a(ptr::null_mut(), potm.add(4).cast::<TextMetricA>()) };
    }
    n as u32
});

hcb1_abi_fn!(pub hle_get_char_width_32_a(
    _hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(lp_buffer) || i_last < i_first {
        return 0;
    }
    let count = (i_last - i_first + 1).min(65536) as usize;
    for i in 0..count {
        unsafe { ptr::write_unaligned(lp_buffer.add(i), DEFAULT_CHAR_WIDTH_PX) };
    }
    1
});

hcb1_abi_fn!(pub hle_get_char_width_32_w(
    hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    unsafe { hle_get_char_width_32_a(hdc, i_first, i_last, lp_buffer) }
});

hcb1_abi_fn!(pub hle_get_char_width_a(
    hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    unsafe { hle_get_char_width_32_a(hdc, i_first, i_last, lp_buffer) }
});

hcb1_abi_fn!(pub hle_get_char_width_w(
    hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    unsafe { hle_get_char_width_32_a(hdc, i_first, i_last, lp_buffer) }
});

hcb1_abi_fn!(pub hle_get_char_abc_widths_float_a(
    _hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_abcf: *mut AbcFloat,
) -> i32 {
    if !is_valid_mut_ptr(lp_abcf) || i_last < i_first {
        return 0;
    }
    let count = (i_last - i_first + 1).min(65536) as usize;
    let abc = AbcFloat {
        abcf_a: 0.0,
        abcf_b: DEFAULT_CHAR_WIDTH_PX as f32,
        abcf_c: 0.0,
    };
    for i in 0..count {
        unsafe { ptr::write_unaligned(lp_abcf.add(i), abc) };
    }
    1
});

hcb1_abi_fn!(pub hle_get_character_placement_w(
    _hdc: *mut c_void,
    lp_string: *const u16,
    n_count: i32,
    n_mex_extent: i32,
    lp_results: *mut GcpResultsW,
    _dw_flags: u32,
) -> u32 {
    if !is_valid_ptr(lp_string) || n_count < 0 {
        return 0;
    }
    let mut fit = n_count;
    if n_mex_extent > 0 {
        fit = fit.min(n_mex_extent / DEFAULT_CHAR_WIDTH_PX);
    }
    let total_w = (fit * DEFAULT_CHAR_WIDTH_PX).max(0) as u32;
    if is_valid_mut_ptr(lp_results) {
        let mut res = unsafe { ptr::read_unaligned(lp_results) };
        let cap = (res.n_glyphs as usize).min(n_count as usize);
        for i in 0..cap {
            if is_valid_mut_ptr(res.lp_out_string) {
                let ch = unsafe { ptr::read_unaligned(lp_string.add(i)) };
                unsafe { ptr::write_unaligned(res.lp_out_string.add(i), ch) };
            }
            if is_valid_mut_ptr(res.lp_order) {
                unsafe { ptr::write_unaligned(res.lp_order.add(i), i as u32) };
            }
            if is_valid_mut_ptr(res.lp_dx) {
                unsafe { ptr::write_unaligned(res.lp_dx.add(i), DEFAULT_CHAR_WIDTH_PX) };
            }
            if is_valid_mut_ptr(res.lp_caret_pos) {
                unsafe {
                    ptr::write_unaligned(res.lp_caret_pos.add(i), (i as i32) * DEFAULT_CHAR_WIDTH_PX)
                };
            }
            if is_valid_mut_ptr(res.lp_glyphs) {
                let ch = unsafe { ptr::read_unaligned(lp_string.add(i)) };
                unsafe { ptr::write_unaligned(res.lp_glyphs.add(i), ch) };
            }
        }
        res.n_glyphs = cap as u32;
        res.n_max_fit = fit;
        unsafe { ptr::write_unaligned(lp_results, res) };
    }
    total_w | ((DEFAULT_CHAR_HEIGHT_PX as u32) << 16)
});

hcb1_abi_fn!(pub hle_get_text_extent_point_a(
    _hdc: *mut c_void,
    lp_string: *const u8,
    c: i32,
    lpsz: *mut WinSize,
) -> i32 {
    if !is_valid_mut_ptr(lpsz) || c < 0 || (c > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    let sz = WinSize {
        cx: c.saturating_mul(DEFAULT_CHAR_WIDTH_PX),
        cy: DEFAULT_CHAR_HEIGHT_PX,
    };
    unsafe { ptr::write_unaligned(lpsz, sz) };
    1
});

hcb1_abi_fn!(pub hle_get_text_extent_ex_point_a(
    hdc: *mut c_void,
    lp_string: *const u8,
    cch_string: i32,
    n_max_extent: i32,
    lpn_fit: *mut i32,
    lpn_dx: *mut i32,
    lp_size: *mut WinSize,
) -> i32 {
    if cch_string < 0 || (cch_string > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    if is_valid_mut_ptr(lpn_fit) {
        let fit = if n_max_extent > 0 {
            cch_string.min(n_max_extent / DEFAULT_CHAR_WIDTH_PX)
        } else {
            0
        };
        unsafe { ptr::write_unaligned(lpn_fit, fit) };
    }
    if is_valid_mut_ptr(lpn_dx) {
        for i in 0..cch_string as usize {
            unsafe {
                ptr::write_unaligned(lpn_dx.add(i), ((i as i32) + 1) * DEFAULT_CHAR_WIDTH_PX)
            };
        }
    }
    unsafe { hle_get_text_extent_point_a(hdc, lp_string, cch_string, lp_size) }
});

hcb1_abi_fn!(pub hle_intersect_clip_rect(
    hdc: *mut c_void,
    _left: i32,
    _top: i32,
    _right: i32,
    _bottom: i32,
) -> i32 {
    if hdc.is_null() {
        return ERROR_RGN;
    }
    SIMPLEREGION
});

hcb1_abi_fn!(pub hle_polyline(hdc: *mut c_void, apt: *const WinPoint, cpt: i32) -> i32 {
    if hdc.is_null() || cpt < 2 || !is_valid_ptr(apt) {
        return 0;
    }
    1
});

hcb1_abi_fn!(pub hle_polygon(hdc: *mut c_void, apt: *const WinPoint, cpt: i32) -> i32 {
    if hdc.is_null() || cpt < 2 || !is_valid_ptr(apt) {
        return 0;
    }
    1
});

hcb1_abi_fn!(pub hle_set_map_mode(_hdc: *mut c_void, i_mode: i32) -> i32 {
    CURRENT_MAP_MODE.swap(i_mode as usize, Ordering::Relaxed) as i32
});

hcb1_abi_fn!(pub hle_dp_to_lp(_hdc: *mut c_void, lppt: *mut WinPoint, c: i32) -> i32 {
    if c > 0 && !is_valid_mut_ptr(lppt) {
        return 0;
    }
    // In MM_TEXT (1:1 pixel mapping), device points equal logical points.
    1
});

hcb1_abi_fn!(pub hle_gdi_transparent_blt(
    hdc_dest: *mut c_void,
    _x_dest: i32,
    _y_dest: i32,
    w_dest: i32,
    h_dest: i32,
    hdc_src: *mut c_void,
    _x_src: i32,
    _y_src: i32,
    _w_src: i32,
    _h_src: i32,
    _cr_transparent: u32,
) -> i32 {
    if hdc_dest.is_null() || hdc_src.is_null() || w_dest < 0 || h_dest < 0 {
        return 0;
    }
    1
});

hcb1_abi_fn!(pub hle_get_nearest_color(hdc: *mut c_void, color: u32) -> u32 {
    if hdc.is_null() {
        return CLR_INVALID;
    }
    color & 0x00FF_FFFF
});

hcb1_abi_fn!(pub hle_translate_charset_info(
    lp_src: *const u32,
    lp_cs: *mut CharsetInfo,
    dw_flags: u32,
) -> i32 {
    if !is_valid_mut_ptr(lp_cs) {
        return 0;
    }
    // TCI_SRCCHARSET = 1, TCI_SRCCODEPAGE = 2, TCI_SRCFONTSIG = 3
    let raw = if dw_flags == 3 {
        if is_valid_ptr(lp_src) {
            unsafe { ptr::read_unaligned(lp_src) }
        } else {
            return 0;
        }
    } else {
        lp_src as usize as u32
    };
    let (charset, acp) = match dw_flags {
        1 => (raw, CP_ACP),
        2 => (0, raw),
        _ => (0, CP_ACP),
    };
    let info = CharsetInfo {
        ci_charset: charset,
        ci_acp: acp,
        fs_usb: [1, 0, 0, 0],
        fs_csb: [1, 0],
    };
    unsafe { ptr::write_unaligned(lp_cs, info) };
    1
});

hcb1_abi_fn!(pub hle_get_bitmap_bits(_hbm: *mut c_void, cb: i32, lpv_bits: *mut u8) -> i32 {
    if cb < 0 || !is_valid_mut_ptr(lpv_bits) {
        return 0;
    }
    unsafe { ptr::write_bytes(lpv_bits, 0, cb as usize) };
    cb
});

hcb1_abi_fn!(pub hle_create_pattern_brush(hbm: *mut c_void) -> *mut c_void {
    if hbm.is_null() {
        return ptr::null_mut();
    }
    NEXT_BRUSH_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

hcb1_abi_fn!(pub hle_ext_create_pen(
    _i_pen_style: u32,
    _c_width: u32,
    plbrush: *const c_void,
    _c_style: u32,
    _pstyle: *const u32,
) -> *mut c_void {
    if !is_valid_ptr(plbrush) {
        return ptr::null_mut();
    }
    NEXT_PEN_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

hcb1_abi_fn!(pub hle_gdi_alpha_blend(
    hdc_dest: *mut c_void,
    _x_dest: i32,
    _y_dest: i32,
    w_dest: i32,
    h_dest: i32,
    hdc_src: *mut c_void,
    _x_src: i32,
    _y_src: i32,
    w_src: i32,
    h_src: i32,
    _ftn: u32,
) -> i32 {
    if hdc_dest.is_null() || hdc_src.is_null() || w_dest < 0 || h_dest < 0 || w_src < 0 || h_src < 0 {
        return 0;
    }
    1
});

hcb1_abi_fn!(pub hle_get_text_extent_ex_point_w(
    _hdc: *mut c_void,
    lp_string: *const u16,
    cch_string: i32,
    n_max_extent: i32,
    lpn_fit: *mut i32,
    lpn_dx: *mut i32,
    lp_size: *mut WinSize,
) -> i32 {
    if cch_string < 0 || (cch_string > 0 && !is_valid_ptr(lp_string)) || !is_valid_mut_ptr(lp_size) {
        return 0;
    }
    if is_valid_mut_ptr(lpn_fit) {
        let fit = if n_max_extent > 0 {
            cch_string.min(n_max_extent / DEFAULT_CHAR_WIDTH_PX)
        } else {
            0
        };
        unsafe { ptr::write_unaligned(lpn_fit, fit) };
    }
    if is_valid_mut_ptr(lpn_dx) {
        for i in 0..cch_string as usize {
            unsafe {
                ptr::write_unaligned(lpn_dx.add(i), ((i as i32) + 1) * DEFAULT_CHAR_WIDTH_PX)
            };
        }
    }
    let sz = WinSize {
        cx: cch_string.saturating_mul(DEFAULT_CHAR_WIDTH_PX),
        cy: DEFAULT_CHAR_HEIGHT_PX,
    };
    unsafe { ptr::write_unaligned(lp_size, sz) };
    1
});

hcb1_abi_fn!(pub hle_imm_escape_w(
    _hkl: *mut c_void,
    _himc: *mut c_void,
    _u_escape: u32,
    _lp_data: *mut c_void,
) -> isize {
    0
});

// ---- 5. user32.dll ----

hcb1_abi_fn!(pub hle_append_menu_a(
    h_menu: *mut c_void,
    _u_flags: u32,
    _u_id_new_item: usize,
    _lp_new_item: *const u8,
) -> i32 {
    if h_menu.is_null() { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_insert_menu_a(
    h_menu: *mut c_void,
    _u_position: u32,
    _u_flags: u32,
    _u_id_new_item: usize,
    _lp_new_item: *const u8,
) -> i32 {
    if h_menu.is_null() { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_insert_menu_item_a(
    h_menu: *mut c_void,
    _item: u32,
    _f_by_position: i32,
    lpmi: *const c_void,
) -> i32 {
    if h_menu.is_null() || !is_valid_ptr(lpmi) { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_get_menu_item_info_a(
    h_menu: *mut c_void,
    _item: u32,
    _f_by_position: i32,
    lpmii: *mut c_void,
) -> i32 {
    if h_menu.is_null() || !is_valid_mut_ptr(lpmii) {
        set_last_error(ERROR_INVALID_PARAMETER);
    }
    0
});

hcb1_abi_fn!(pub hle_get_menu_default_item(
    _h_menu: *mut c_void,
    _f_by_pos: u32,
    _gmdi_flags: u32,
) -> u32 {
    u32::MAX
});

hcb1_abi_fn!(pub hle_get_menu_state(_h_menu: *mut c_void, _u_id: u32, _u_flags: u32) -> u32 {
    0
});

hcb1_abi_fn!(pub hle_check_menu_radio_item(
    h_menu: *mut c_void,
    _first: u32,
    _last: u32,
    _check: u32,
    _flags: u32,
) -> i32 {
    if h_menu.is_null() { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_check_dlg_button(h_dlg: *mut c_void, id_button: i32, u_check: u32) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_button), u_check);
    1
});

hcb1_abi_fn!(pub hle_check_radio_button(
    h_dlg: *mut c_void,
    id_first: i32,
    id_last: i32,
    id_check: i32,
) -> i32 {
    if h_dlg.is_null() || id_last < id_first {
        return 0;
    }
    let mut guard = dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for id in id_first..=id_last {
        guard.insert((h_dlg as usize, id), u32::from(id == id_check));
    }
    1
});

hcb1_abi_fn!(pub hle_is_dlg_button_checked(h_dlg: *mut c_void, id_button: i32) -> u32 {
    if h_dlg.is_null() {
        return 0;
    }
    dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg as usize, id_button))
        .copied()
        .unwrap_or(0)
});

hcb1_abi_fn!(pub hle_set_dlg_item_text_a(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_string: *const u8,
) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    let text = unsafe { read_cstr_bounded(lp_string, 4096) }.unwrap_or_default();
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_dlg_item), text);
    1
});

hcb1_abi_fn!(pub hle_set_dlg_item_text_w(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_string: *const u16,
) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    let text = unsafe { read_utf16_z(lp_string, 4096) }.unwrap_or_default();
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_dlg_item), text);
    1
});

hcb1_abi_fn!(pub hle_get_dlg_item_text_a(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_string: *mut u8,
    cch_max: i32,
) -> u32 {
    if h_dlg.is_null() || !is_valid_mut_ptr(lp_string) || cch_max <= 0 {
        return 0;
    }
    let text = dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg as usize, id_dlg_item))
        .cloned()
        .unwrap_or_default();
    unsafe { write_cstr_buf(lp_string, cch_max as usize, &text) as u32 }
});

hcb1_abi_fn!(pub hle_set_dlg_item_int(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    u_value: u32,
    b_signed: i32,
) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    let text = if b_signed != 0 {
        format!("{}", u_value as i32)
    } else {
        format!("{u_value}")
    };
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_dlg_item), text);
    1
});

hcb1_abi_fn!(pub hle_get_dlg_item_int(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_translated: *mut i32,
    b_signed: i32,
) -> u32 {
    if h_dlg.is_null() {
        if is_valid_mut_ptr(lp_translated) {
            unsafe { ptr::write_unaligned(lp_translated, 0) };
        }
        return 0;
    }
    let text = dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg as usize, id_dlg_item))
        .cloned()
        .unwrap_or_default();
    let trimmed = text.trim();
    let parsed = if b_signed != 0 {
        trimmed.parse::<i32>().ok().map(|v| v as u32)
    } else {
        trimmed.parse::<u32>().ok()
    };
    match parsed {
        Some(v) => {
            if is_valid_mut_ptr(lp_translated) {
                unsafe { ptr::write_unaligned(lp_translated, 1) };
            }
            v
        }
        None => {
            if is_valid_mut_ptr(lp_translated) {
                unsafe { ptr::write_unaligned(lp_translated, 0) };
            }
            0
        }
    }
});

hcb1_abi_fn!(pub hle_send_dlg_item_message_a(
    _h_dlg: *mut c_void,
    _id_dlg_item: i32,
    _msg: u32,
    _w_param: usize,
    _l_param: isize,
) -> isize {
    0
});

hcb1_abi_fn!(pub hle_send_dlg_item_message_w(
    _h_dlg: *mut c_void,
    _id_dlg_item: i32,
    _msg: u32,
    _w_param: usize,
    _l_param: isize,
) -> isize {
    0
});

hcb1_abi_fn!(pub hle_get_window_text_a(
    h_wnd: *mut c_void,
    lp_string: *mut u8,
    n_max_count: i32,
) -> i32 {
    if h_wnd.is_null() || !is_valid_mut_ptr(lp_string) || n_max_count <= 0 {
        return 0;
    }
    unsafe { ptr::write_unaligned(lp_string, 0) };
    0
});

hcb1_abi_fn!(pub hle_get_window_text_length_a(_h_wnd: *mut c_void) -> i32 { 0 });

hcb1_abi_fn!(pub hle_create_dialog_param_a(
    _h_instance: *mut c_void,
    _lp_template_name: *const u8,
    _h_wnd_parent: *mut c_void,
    _lp_dialog_func: *const c_void,
    _dw_init_param: isize,
) -> *mut c_void {
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_create_dialog_param_w(
    _h_instance: *mut c_void,
    _lp_template_name: *const u16,
    _h_wnd_parent: *mut c_void,
    _lp_dialog_func: *const c_void,
    _dw_init_param: isize,
) -> *mut c_void {
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_dialog_box_param_a(
    _h_instance: *mut c_void,
    _lp_template_name: *const u8,
    _h_wnd_parent: *mut c_void,
    _lp_dialog_func: *const c_void,
    _dw_init_param: isize,
) -> isize {
    -1
});

hcb1_abi_fn!(pub hle_dialog_box_param_w(
    _h_instance: *mut c_void,
    _lp_template_name: *const u16,
    _h_wnd_parent: *mut c_void,
    _lp_dialog_func: *const c_void,
    _dw_init_param: isize,
) -> isize {
    -1
});

hcb1_abi_fn!(pub hle_def_dlg_proc_a(
    _h_dlg: *mut c_void,
    _msg: u32,
    _w_param: usize,
    _l_param: isize,
) -> isize {
    0
});

hcb1_abi_fn!(pub hle_is_dialog_message_a(_h_dlg: *mut c_void, _lp_msg: *const c_void) -> i32 { 0 });

hcb1_abi_fn!(pub hle_get_next_dlg_tab_item(
    _h_dlg: *mut c_void,
    _h_ctl: *mut c_void,
    _b_previous: i32,
) -> *mut c_void {
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_map_dialog_rect(_h_dlg: *mut c_void, lp_rect: *mut WinRect) -> i32 {
    if !is_valid_mut_ptr(lp_rect) {
        return 0;
    }
    let mut r = unsafe { ptr::read_unaligned(lp_rect) };
    // Standard 96-DPI dialog unit conversion (baseUnitX=8 => /4, baseUnitY=16 => /8).
    r.left = (r.left * DEFAULT_CHAR_WIDTH_PX) / 4;
    r.right = (r.right * DEFAULT_CHAR_WIDTH_PX) / 4;
    r.top = (r.top * DEFAULT_CHAR_HEIGHT_PX) / 8;
    r.bottom = (r.bottom * DEFAULT_CHAR_HEIGHT_PX) / 8;
    unsafe { ptr::write_unaligned(lp_rect, r) };
    1
});

hcb1_abi_fn!(pub hle_draw_edge(
    hdc: *mut c_void,
    qrc: *mut WinRect,
    _edge: u32,
    _grf_flags: u32,
) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(qrc) { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_draw_focus_rect(hdc: *mut c_void, lprc: *const WinRect) -> i32 {
    if hdc.is_null() || !is_valid_ptr(lprc) { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_draw_frame_control(
    hdc: *mut c_void,
    lprc: *mut WinRect,
    _u_type: u32,
    _u_state: u32,
) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(lprc) { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_load_accelerators_w(
    _h_instance: *mut c_void,
    _lp_table_name: *const u16,
) -> *mut c_void {
    NEXT_ACCEL_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

hcb1_abi_fn!(pub hle_load_image_a(
    _h_inst: *mut c_void,
    _name: *const u8,
    _typ: u32,
    _cx: i32,
    _cy: i32,
    _fu_load: u32,
) -> *mut c_void {
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_message_box_indirect_w(_lpmbp: *const c_void) -> i32 {
    // Return IDOK (1) without blocking unattended execution.
    1
});

hcb1_abi_fn!(pub hle_set_class_long_ptr_a(
    _h_wnd: *mut c_void,
    _n_index: i32,
    _dw_new_long: isize,
) -> isize {
    0
});

hcb1_abi_fn!(pub hle_set_scroll_info(
    _h_wnd: *mut c_void,
    _n_bar: i32,
    lpsi: *const ScrollInfo,
    _redraw: i32,
) -> i32 {
    if !is_valid_ptr(lpsi) {
        return 0;
    }
    unsafe { ptr::read_unaligned(lpsi).n_pos }
});

hcb1_abi_fn!(pub hle_show_caret(_h_wnd: *mut c_void) -> i32 { 1 });

hcb1_abi_fn!(pub hle_tabbed_text_out_a(
    hdc: *mut c_void,
    _x: i32,
    _y: i32,
    lp_string: *const u8,
    ch_count: i32,
    _n_tab_positions: i32,
    _lpn_tab_stop_positions: *const i32,
    _n_tab_origin: i32,
) -> i32 {
    if hdc.is_null() || ch_count < 0 || (ch_count > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    let w = ch_count.saturating_mul(DEFAULT_CHAR_WIDTH_PX);
    w | (DEFAULT_CHAR_HEIGHT_PX << 16)
});

hcb1_abi_fn!(pub hle_to_ascii_ex(
    u_virt_key: u32,
    _u_scan_code: u32,
    _lp_key_state: *const u8,
    lp_char: *mut u16,
    _u_flags: u32,
    _dwhkl: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(lp_char) {
        return 0;
    }
    if (0x20..=0x7E).contains(&u_virt_key) {
        unsafe { ptr::write_unaligned(lp_char, u_virt_key as u16) };
        1
    } else {
        0
    }
});

hcb1_abi_fn!(pub hle_begin_defer_window_pos(_n_num_windows: i32) -> *mut c_void {
    NEXT_DWP_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

hcb1_abi_fn!(pub hle_defer_window_pos(
    h_win_pos_info: *mut c_void,
    _h_wnd: *mut c_void,
    _h_wnd_insert_after: *mut c_void,
    _x: i32,
    _y: i32,
    _cx: i32,
    _cy: i32,
    _u_flags: u32,
) -> *mut c_void {
    h_win_pos_info
});

hcb1_abi_fn!(pub hle_end_defer_window_pos(h_win_pos_info: *mut c_void) -> i32 {
    if h_win_pos_info.is_null() { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_get_class_info_w(
    _h_instance: *mut c_void,
    _lp_class_name: *const u16,
    lp_wnd_class: *mut u8,
) -> i32 {
    if !is_valid_mut_ptr(lp_wnd_class) {
        return 0;
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

hcb1_abi_fn!(pub hle_win_help_w(
    _h_wnd_main: *mut c_void,
    _lpsz_help: *const u16,
    _u_command: u32,
    _dw_data: usize,
) -> i32 {
    1
});

hcb1_abi_fn!(pub hle_get_update_rgn(
    _h_wnd: *mut c_void,
    _h_rgn: *mut c_void,
    _b_erase: i32,
) -> i32 {
    // NULLREGION (1)
    1
});

hcb1_abi_fn!(pub hle_inflate_rect(lprc: *mut WinRect, dx: i32, dy: i32) -> i32 {
    if !is_valid_mut_ptr(lprc) {
        return 0;
    }
    let mut r = unsafe { ptr::read_unaligned(lprc) };
    r.left = r.left.saturating_sub(dx);
    r.top = r.top.saturating_sub(dy);
    r.right = r.right.saturating_add(dx);
    r.bottom = r.bottom.saturating_add(dy);
    unsafe { ptr::write_unaligned(lprc, r) };
    1
});

hcb1_abi_fn!(pub hle_notify_win_event(
    _event: u32,
    _hwnd: *mut c_void,
    _id_object: i32,
    _id_child: i32,
) -> () {});

// ---- 6. uxtheme.dll ----

hcb1_abi_fn!(pub hle_draw_theme_background(
    h_theme: *mut c_void,
    hdc: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    p_rect: *const WinRect,
    _p_clip_rect: *const WinRect,
) -> i32 {
    if h_theme.is_null() || hdc.is_null() || !is_valid_ptr(p_rect) {
        return E_POINTER;
    }
    S_OK
});

hcb1_abi_fn!(pub hle_draw_theme_parent_background(
    h_wnd: *mut c_void,
    hdc: *mut c_void,
    _prc: *const WinRect,
) -> i32 {
    if h_wnd.is_null() || hdc.is_null() {
        return E_POINTER;
    }
    S_OK
});

hcb1_abi_fn!(pub hle_get_theme_background_content_rect(
    _h_theme: *mut c_void,
    _hdc: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    p_bounding_rect: *const WinRect,
    p_content_rect: *mut WinRect,
) -> i32 {
    if !is_valid_ptr(p_bounding_rect) || !is_valid_mut_ptr(p_content_rect) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(p_content_rect, ptr::read_unaligned(p_bounding_rect)) };
    S_OK
});

// ---- 7. ucrtbase.dll (CRT string, float, locale, time helpers) ----

hcb1_abi_fn!(pub hle_strtok_s(
    str_ptr: *mut u8,
    delimiters: *const u8,
    context: *mut *mut u8,
) -> *mut u8 {
    if !is_valid_ptr(delimiters) || !is_valid_mut_ptr(context) {
        return ptr::null_mut();
    }
    let mut cur = if !str_ptr.is_null() {
        if !is_valid_mut_ptr(str_ptr) {
            return ptr::null_mut();
        }
        str_ptr
    } else {
        unsafe { ptr::read_unaligned(context) }
    };
    if !is_valid_mut_ptr(cur) {
        return ptr::null_mut();
    }
    let delim_str = unsafe { read_cstr_bounded(delimiters, 256) }.unwrap_or_default();
    let delim_bytes = delim_str.as_bytes();
    // Skip leading delimiters.
    loop {
        let b = unsafe { ptr::read_unaligned(cur) };
        if b == 0 {
            unsafe { ptr::write_unaligned(context, cur) };
            return ptr::null_mut();
        }
        if !delim_bytes.contains(&b) {
            break;
        }
        cur = unsafe { cur.add(1) };
    }
    let token_start = cur;
    loop {
        let b = unsafe { ptr::read_unaligned(cur) };
        if b == 0 {
            unsafe { ptr::write_unaligned(context, cur) };
            break;
        }
        if delim_bytes.contains(&b) {
            unsafe {
                ptr::write_unaligned(cur, 0);
                ptr::write_unaligned(context, cur.add(1));
            }
            break;
        }
        cur = unsafe { cur.add(1) };
    }
    token_start
});

hcb1_abi_fn!(pub hle_asctime(_tm_ptr: *const c_void) -> *const u8 {
    static DEFAULT_ASCTIME: &[u8] = b"Sun Dec 20 12:00:00 2026\n\0";
    DEFAULT_ASCTIME.as_ptr()
});

hcb1_abi_fn!(pub hle_ecvt_s(
    buffer: *mut u8,
    size_in_bytes: usize,
    value: f64,
    count: i32,
    dec: *mut i32,
    sign: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(buffer)
        || size_in_bytes == 0
        || !is_valid_mut_ptr(dec)
        || !is_valid_mut_ptr(sign)
    {
        return 22; // EINVAL
    }
    let is_neg = value.is_sign_negative() && value != 0.0;
    unsafe { ptr::write_unaligned(sign, i32::from(is_neg)) };
    let abs_v = value.abs();
    let prec = count.clamp(0, (size_in_bytes.saturating_sub(1)).min(64) as i32) as usize;
    if abs_v == 0.0 {
        let zeros = "0".repeat(prec);
        unsafe {
            ptr::write_unaligned(dec, 0);
            write_cstr_buf(buffer, size_in_bytes, &zeros);
        }
        return 0;
    }
    let exp = abs_v.log10().floor() as i32;
    let formatted = format!("{abs_v:.prec$e}", prec = prec.saturating_sub(1));
    let digits: String = formatted
        .split('e')
        .next()
        .unwrap_or("0")
        .chars()
        .filter(|c| c.is_ascii_digit())
        .take(prec)
        .collect();
    unsafe {
        ptr::write_unaligned(dec, exp + 1);
        write_cstr_buf(buffer, size_in_bytes, &digits);
    }
    0
});

hcb1_abi_fn!(pub hle_lc_collate_cp_func() -> u32 { CP_ACP });

hcb1_abi_fn!(pub hle_lc_locale_name_func() -> *const *const u16 {
    static EN_US: [u16; 6] = [b'e' as u16, b'n' as u16, b'-' as u16, b'U' as u16, b'S' as u16, 0];
    static LOCALE_NAMES: OnceLock<[usize; 6]> = OnceLock::new();
    let arr = LOCALE_NAMES.get_or_init(|| [EN_US.as_ptr() as usize; 6]);
    arr.as_ptr().cast::<*const u16>()
});

hcb1_abi_fn!(pub hle_finite(x: f64) -> i32 { i32::from(x.is_finite()) });
hcb1_abi_fn!(pub hle_isnan(x: f64) -> i32 { i32::from(x.is_nan()) });

hcb1_abi_fn!(pub hle_mbsnbcmp(s1: *const u8, s2: *const u8, max_count: usize) -> i32 {
    if max_count == 0 {
        return 0;
    }
    if !is_valid_ptr(s1) || !is_valid_ptr(s2) {
        return 0;
    }
    for i in 0..max_count {
        let a = unsafe { ptr::read_unaligned(s1.add(i)) };
        let b = unsafe { ptr::read_unaligned(s2.add(i)) };
        if a != b {
            return i32::from(a) - i32::from(b);
        }
        if a == 0 {
            return 0;
        }
    }
    0
});

// ---- 8. msvcp140_atomic_wait.dll (C++20 std::atomic::wait/notify ABI) ----

hcb1_abi_fn!(pub hle_std_atomic_wait_direct(
    storage: *const u8,
    comparand: *const u8,
    size: usize,
    timeout_ms: u32,
) -> i32 {
    if !is_valid_ptr(storage) || !is_valid_ptr(comparand) || size == 0 || size > 16 {
        return 0;
    }
    let matches = |a: *const u8, b: *const u8, n: usize| unsafe {
        std::slice::from_raw_parts(a, n) == std::slice::from_raw_parts(b, n)
    };
    if !matches(storage, comparand, size) {
        return 1;
    }
    let (mu, cv) = atomic_wait_lock();
    let guard = mu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let epoch = *guard;
    let wait_dur = if timeout_ms == u32::MAX {
        Duration::from_millis(50)
    } else {
        Duration::from_millis(u64::from(timeout_ms))
    };
    let _ = cv.wait_timeout_while(guard, wait_dur, |g| {
        *g == epoch && matches(storage, comparand, size)
    });
    1
});

hcb1_abi_fn!(pub hle_std_atomic_notify_one_direct(_storage: *const u8) -> () {
    let (mu, cv) = atomic_wait_lock();
    let mut guard = mu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = guard.wrapping_add(1);
    LAST_ATOMIC_NOTIFY_COUNT.fetch_add(1, Ordering::Relaxed);
    cv.notify_all();
});

hcb1_abi_fn!(pub hle_std_atomic_notify_all_direct(_storage: *const u8) -> () {
    unsafe { hle_std_atomic_notify_one_direct(_storage) };
});

// ---- Classification & Export Lookup ----

pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr: usize = match (canonical.as_str(), sym_name) {
        // advapi32.dll
        ("advapi32.dll", "RegOpenKeyA") => hle_reg_open_key_a as *const () as usize,
        ("advapi32.dll", "RegDeleteKeyA") => hle_reg_delete_key_a as *const () as usize,
        ("advapi32.dll", "RegEnumKeyA") => hle_reg_enum_key_a as *const () as usize,
        // kernel32.dll / kernelbase.dll
        ("kernel32.dll" | "kernelbase.dll", "GlobalMemoryStatus") => {
            hle_global_memory_status as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetLocalTime") => {
            hle_set_local_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateTimerQueue") => {
            hle_create_timer_queue as *const () as usize
        }
        // shell32.dll
        ("shell32.dll", "Shell_NotifyIconA") => hle_shell_notify_icon_a as *const () as usize,
        ("shell32.dll", "SHGetMalloc") => hle_sh_get_malloc as *const () as usize,
        // gdi32.dll
        ("gdi32.dll", "CreateFontA") => hle_create_font_a as *const () as usize,
        ("gdi32.dll", "CreateFontIndirectA") => hle_create_font_indirect_a as *const () as usize,
        ("gdi32.dll", "CreatePalette") => hle_create_palette as *const () as usize,
        ("gdi32.dll", "SelectPalette") => hle_select_palette as *const () as usize,
        ("gdi32.dll", "RealizePalette") => hle_realize_palette as *const () as usize,
        ("gdi32.dll", "UnrealizeObject") => hle_unrealize_object as *const () as usize,
        ("gdi32.dll", "UpdateColors") => hle_update_colors as *const () as usize,
        ("gdi32.dll", "SetPaletteEntries") => hle_set_palette_entries as *const () as usize,
        ("gdi32.dll", "ExtTextOutA") => hle_ext_text_out_a as *const () as usize,
        ("gdi32.dll", "TextOutA") => hle_text_out_a as *const () as usize,
        ("gdi32.dll", "GetBkMode") => hle_get_bk_mode as *const () as usize,
        ("gdi32.dll", "GetTextMetricsA") => hle_get_text_metrics_a as *const () as usize,
        ("gdi32.dll", "GetOutlineTextMetricsA") => {
            hle_get_outline_text_metrics_a as *const () as usize
        }
        ("gdi32.dll", "GetCharWidth32A") => hle_get_char_width_32_a as *const () as usize,
        ("gdi32.dll", "GetCharWidth32W") => hle_get_char_width_32_w as *const () as usize,
        ("gdi32.dll", "GetCharWidthA") => hle_get_char_width_a as *const () as usize,
        ("gdi32.dll", "GetCharWidthW") => hle_get_char_width_w as *const () as usize,
        ("gdi32.dll", "GetCharABCWidthsFloatA") => {
            hle_get_char_abc_widths_float_a as *const () as usize
        }
        ("gdi32.dll", "GetCharacterPlacementW") => {
            hle_get_character_placement_w as *const () as usize
        }
        ("gdi32.dll", "GetTextExtentPointA") => hle_get_text_extent_point_a as *const () as usize,
        ("gdi32.dll", "GetTextExtentExPointA") => {
            hle_get_text_extent_ex_point_a as *const () as usize
        }
        ("gdi32.dll", "IntersectClipRect") => hle_intersect_clip_rect as *const () as usize,
        ("gdi32.dll", "Polyline") => hle_polyline as *const () as usize,
        ("gdi32.dll", "Polygon") => hle_polygon as *const () as usize,
        ("gdi32.dll", "SetMapMode") => hle_set_map_mode as *const () as usize,
        ("gdi32.dll", "DPtoLP") => hle_dp_to_lp as *const () as usize,
        ("gdi32.dll", "GdiTransparentBlt") => hle_gdi_transparent_blt as *const () as usize,
        ("gdi32.dll", "GetNearestColor") => hle_get_nearest_color as *const () as usize,
        ("gdi32.dll", "TranslateCharsetInfo") => hle_translate_charset_info as *const () as usize,
        ("gdi32.dll", "GetBitmapBits") => hle_get_bitmap_bits as *const () as usize,
        ("gdi32.dll", "CreatePatternBrush") => hle_create_pattern_brush as *const () as usize,
        ("gdi32.dll", "ExtCreatePen") => hle_ext_create_pen as *const () as usize,
        ("gdi32.dll", "GdiAlphaBlend") => hle_gdi_alpha_blend as *const () as usize,
        ("gdi32.dll", "GetTextExtentExPointW") => {
            hle_get_text_extent_ex_point_w as *const () as usize
        }
        // imm32.dll
        ("imm32.dll", "ImmEscapeW") => hle_imm_escape_w as *const () as usize,
        // user32.dll
        ("user32.dll", "AppendMenuA") => hle_append_menu_a as *const () as usize,
        ("user32.dll", "InsertMenuA") => hle_insert_menu_a as *const () as usize,
        ("user32.dll", "InsertMenuItemA") => hle_insert_menu_item_a as *const () as usize,
        ("user32.dll", "GetMenuItemInfoA") => hle_get_menu_item_info_a as *const () as usize,
        ("user32.dll", "GetMenuDefaultItem") => hle_get_menu_default_item as *const () as usize,
        ("user32.dll", "GetMenuState") => hle_get_menu_state as *const () as usize,
        ("user32.dll", "CheckMenuRadioItem") => hle_check_menu_radio_item as *const () as usize,
        ("user32.dll", "CheckDlgButton") => hle_check_dlg_button as *const () as usize,
        ("user32.dll", "CheckRadioButton") => hle_check_radio_button as *const () as usize,
        ("user32.dll", "IsDlgButtonChecked") => hle_is_dlg_button_checked as *const () as usize,
        ("user32.dll", "SetDlgItemTextA") => hle_set_dlg_item_text_a as *const () as usize,
        ("user32.dll", "SetDlgItemTextW") => hle_set_dlg_item_text_w as *const () as usize,
        ("user32.dll", "GetDlgItemTextA") => hle_get_dlg_item_text_a as *const () as usize,
        ("user32.dll", "SetDlgItemInt") => hle_set_dlg_item_int as *const () as usize,
        ("user32.dll", "GetDlgItemInt") => hle_get_dlg_item_int as *const () as usize,
        ("user32.dll", "SendDlgItemMessageA") => hle_send_dlg_item_message_a as *const () as usize,
        ("user32.dll", "SendDlgItemMessageW") => hle_send_dlg_item_message_w as *const () as usize,
        ("user32.dll", "GetWindowTextA") => hle_get_window_text_a as *const () as usize,
        ("user32.dll", "GetWindowTextLengthA") => {
            hle_get_window_text_length_a as *const () as usize
        }
        ("user32.dll", "CreateDialogParamA") => hle_create_dialog_param_a as *const () as usize,
        ("user32.dll", "CreateDialogParamW") => hle_create_dialog_param_w as *const () as usize,
        ("user32.dll", "DialogBoxParamA") => hle_dialog_box_param_a as *const () as usize,
        ("user32.dll", "DialogBoxParamW") => hle_dialog_box_param_w as *const () as usize,
        ("user32.dll", "DefDlgProcA") => hle_def_dlg_proc_a as *const () as usize,
        ("user32.dll", "IsDialogMessageA") => hle_is_dialog_message_a as *const () as usize,
        ("user32.dll", "GetNextDlgTabItem") => hle_get_next_dlg_tab_item as *const () as usize,
        ("user32.dll", "MapDialogRect") => hle_map_dialog_rect as *const () as usize,
        ("user32.dll", "DrawEdge") => hle_draw_edge as *const () as usize,
        ("user32.dll", "DrawFocusRect") => hle_draw_focus_rect as *const () as usize,
        ("user32.dll", "DrawFrameControl") => hle_draw_frame_control as *const () as usize,
        ("user32.dll", "LoadAcceleratorsW") => hle_load_accelerators_w as *const () as usize,
        ("user32.dll", "LoadImageA") => hle_load_image_a as *const () as usize,
        ("user32.dll", "MessageBoxIndirectW") => hle_message_box_indirect_w as *const () as usize,
        ("user32.dll", "SetClassLongPtrA") => hle_set_class_long_ptr_a as *const () as usize,
        ("user32.dll", "SetScrollInfo") => hle_set_scroll_info as *const () as usize,
        ("user32.dll", "ShowCaret") => hle_show_caret as *const () as usize,
        ("user32.dll", "TabbedTextOutA") => hle_tabbed_text_out_a as *const () as usize,
        ("user32.dll", "ToAsciiEx") => hle_to_ascii_ex as *const () as usize,
        ("user32.dll", "BeginDeferWindowPos") => hle_begin_defer_window_pos as *const () as usize,
        ("user32.dll", "DeferWindowPos") => hle_defer_window_pos as *const () as usize,
        ("user32.dll", "EndDeferWindowPos") => hle_end_defer_window_pos as *const () as usize,
        ("user32.dll", "GetClassInfoW") => hle_get_class_info_w as *const () as usize,
        ("user32.dll", "WinHelpW") => hle_win_help_w as *const () as usize,
        ("user32.dll", "GetUpdateRgn") => hle_get_update_rgn as *const () as usize,
        ("user32.dll", "InflateRect") => hle_inflate_rect as *const () as usize,
        ("user32.dll", "NotifyWinEvent") => hle_notify_win_event as *const () as usize,
        // uxtheme.dll
        ("uxtheme.dll", "DrawThemeBackground") => hle_draw_theme_background as *const () as usize,
        ("uxtheme.dll", "DrawThemeParentBackground") => {
            hle_draw_theme_parent_background as *const () as usize
        }
        ("uxtheme.dll", "GetThemeBackgroundContentRect") => {
            hle_get_theme_background_content_rect as *const () as usize
        }
        // ucrtbase.dll / msvcrt.dll
        ("ucrtbase.dll" | "msvcrt.dll", "strtok_s") => hle_strtok_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "asctime") => hle_asctime as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_ecvt_s") => hle_ecvt_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "___lc_collate_cp_func") => {
            hle_lc_collate_cp_func as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "___lc_locale_name_func") => {
            hle_lc_locale_name_func as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "_finite") => hle_finite as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_isnan") => hle_isnan as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_mbsnbcmp") => hle_mbsnbcmp as *const () as usize,
        // msvcp140_atomic_wait.dll
        ("msvcp140_atomic_wait.dll", "__std_atomic_wait_direct") => {
            hle_std_atomic_wait_direct as *const () as usize
        }
        ("msvcp140_atomic_wait.dll", "__std_atomic_notify_one_direct") => {
            hle_std_atomic_notify_one_direct as *const () as usize
        }
        ("msvcp140_atomic_wait.dll", "__std_atomic_notify_all_direct") => {
            hle_std_atomic_notify_all_direct as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_and_lookup_cover_expected_exports() {
        let samples = [
            ("advapi32.dll", "RegOpenKeyA"),
            ("kernel32.dll", "GlobalMemoryStatus"),
            ("kernel32.dll", "SetLocalTime"),
            ("shell32.dll", "SHGetMalloc"),
            ("gdi32.dll", "CreateFontA"),
            ("gdi32.dll", "GetTextExtentPointA"),
            ("user32.dll", "AppendMenuA"),
            ("user32.dll", "MapDialogRect"),
            ("uxtheme.dll", "DrawThemeBackground"),
            ("ucrtbase.dll", "strtok_s"),
            ("ucrtbase.dll", "_ecvt_s"),
            ("msvcp140_atomic_wait.dll", "__std_atomic_wait_direct"),
        ];
        for (dll, sym) in samples {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented)
            );
            assert!(lookup_export(dll, sym).is_some());
        }
        assert!(lookup_export("kernel32.dll", "DefinitelyMissingExport").is_none());
    }

    #[test]
    fn strtok_s_splits_tokens_in_place() {
        let mut buf = *b"alpha,beta;gamma\0";
        let delim = b",;\0";
        let mut ctx: *mut u8 = ptr::null_mut();
        unsafe {
            let t1 = hle_strtok_s(buf.as_mut_ptr(), delim.as_ptr(), &mut ctx);
            assert_eq!(read_cstr_bounded(t1, 32).as_deref(), Some("alpha"));
            let t2 = hle_strtok_s(ptr::null_mut(), delim.as_ptr(), &mut ctx);
            assert_eq!(read_cstr_bounded(t2, 32).as_deref(), Some("beta"));
            let t3 = hle_strtok_s(ptr::null_mut(), delim.as_ptr(), &mut ctx);
            assert_eq!(read_cstr_bounded(t3, 32).as_deref(), Some("gamma"));
            let t4 = hle_strtok_s(ptr::null_mut(), delim.as_ptr(), &mut ctx);
            assert!(t4.is_null());
        }
    }

    #[test]
    fn ecvt_s_and_float_helpers_work() {
        let mut buf = [0u8; 32];
        let mut dec = 0i32;
        let mut sign = 0i32;
        unsafe {
            assert_eq!(
                hle_ecvt_s(buf.as_mut_ptr(), buf.len(), -12.34, 4, &mut dec, &mut sign),
                0
            );
            assert_eq!(sign, 1);
            assert_eq!(dec, 2);
            assert_eq!(read_cstr_bounded(buf.as_ptr(), 32).as_deref(), Some("1234"));
            assert_eq!(hle_finite(1.0), 1);
            assert_eq!(hle_finite(f64::INFINITY), 0);
            assert_eq!(hle_isnan(f64::NAN), 1);
            assert_eq!(hle_isnan(3.5), 0);
        }
    }

    #[test]
    fn mbsnbcmp_and_dialog_state_roundtrip() {
        let a = b"abcXYZ\0";
        let b = b"abc123\0";
        unsafe {
            assert_eq!(hle_mbsnbcmp(a.as_ptr(), b.as_ptr(), 3), 0);
            assert!(hle_mbsnbcmp(a.as_ptr(), b.as_ptr(), 4) > 0);
        }
        let dlg = 0x5555_0001usize as *mut c_void;
        unsafe {
            assert_eq!(hle_check_radio_button(dlg, 10, 12, 11), 1);
            assert_eq!(hle_is_dlg_button_checked(dlg, 10), 0);
            assert_eq!(hle_is_dlg_button_checked(dlg, 11), 1);
            assert_eq!(hle_set_dlg_item_int(dlg, 20, 42, 0), 1);
            let mut ok = 0i32;
            assert_eq!(hle_get_dlg_item_int(dlg, 20, &mut ok, 0), 42);
            assert_eq!(ok, 1);
        }
    }

    #[test]
    fn gdi_metrics_map_dialog_rect_and_atomic_notify() {
        let mut sz = WinSize::default();
        let mut r = WinRect {
            left: 4,
            top: 8,
            right: 40,
            bottom: 24,
        };
        unsafe {
            assert_eq!(
                hle_get_text_extent_point_a(ptr::null_mut(), b"hello".as_ptr(), 5, &mut sz),
                1
            );
            assert_eq!(sz.cx, 40);
            assert_eq!(sz.cy, 16);
            assert_eq!(hle_map_dialog_rect(ptr::null_mut(), &mut r), 1);
            assert_eq!((r.left, r.top, r.right, r.bottom), (8, 16, 80, 48));
            assert_eq!(hle_inflate_rect(&mut r, 2, 4), 1);
            assert_eq!((r.left, r.top, r.right, r.bottom), (6, 12, 82, 52));
            assert!(!hle_create_timer_queue().is_null());
            assert_eq!(hle_set_local_time(ptr::null()), 1);
            let before = LAST_ATOMIC_NOTIFY_COUNT.load(Ordering::Relaxed);
            hle_std_atomic_notify_all_direct(ptr::null());
            assert!(LAST_ATOMIC_NOTIFY_COUNT.load(Ordering::Relaxed) > before);
            let mut ms = std::mem::zeroed::<MemoryStatus>();
            hle_global_memory_status(&mut ms);
            assert!(ms.dw_total_phys > 0);
        }
    }
}
