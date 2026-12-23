//! Sandboxed pure-Rust Win64 HLE extensions (`wezterm_ext`):
//! closes the remaining Linux HLE import gaps across the official prebuilt
//! `wez/wezterm` Windows x64 distribution (`OpenConsole.exe`, `conpty.dll`,
//! `libGLESv2.dll`, and `mesa/opengl32.dll`):
//! - `d3d9.dll`: `D3DPERF_BeginEvent`, `D3DPERF_EndEvent`, `D3DPERF_GetStatus`,
//!   `D3DPERF_SetMarker`, `Direct3DCreate9` (delay imports of `libGLESv2.dll`)
//! - `usp10.dll`: `ScriptIsComplex`
//! - `advapi32.dll`: `EventActivityIdControl`
//! - `combase.dll`: `IIDFromString` (forward), `RoOriginateError`,
//!   `RoRegisterActivationFactories`, `RoRevokeActivationFactories`,
//!   `WindowsIsStringEmpty`, `WindowsStringHasEmbeddedNull`
//! - `ucrtbase.dll` / `msvcrt.dll`: `_lock_locales`, `_unlock_locales`, `__strncnt`
//! - `kernel32.dll` / `kernelbase.dll`: `GetDiskFreeSpaceExA`,
//!   `WaitForThreadpoolWaitCallbacks`, canonical API-set forwards for
//!   `CreateProcessAsUserW`, `LoadStringW`, `PathFileExistsW`,
//!   `PathFindFileNameW`, and `PathIsSameRootW`, and the five
//!   `ext-ms-win-uiacore-l1-1-{0,1}.dll` forwards to `engine_ui_sys`
//! - `shcore.dll`: `CommandLineToArgvW` (from `api-ms-win-shcore-obsolete-l1-1-0.dll`)
//!   forwarded to `shell32`
//! - `gdi32.dll`: `GetCharABCWidthsW`, `GetOutlineTextMetricsW`
//! - `user32.dll`: `EnableScrollBar`, `InvertRect`, `ScrollDC`,
//!   `ScrollWindowEx`, `SendNotifyMessageW`
//! - `oleaut32.dll`: ordinals `#6` (`SysFreeString`), `#9` (`VariantClear`),
//!   `#26` (`SafeArrayPutElement`), and `#411` (`SafeArrayCreateVector`)
//!   forwarding to `crate::oleaut32_com`
//! - `shell32.dll`: ordinal `#102` (`SHCoCreateInstance`)
//!
//! Built with Rust `std` only: zero external crates, zero host leaks, and
//! zero GPU dependencies.

use super::{
    cli_batch17_ext, default_os_ext, engine_ui_sys, gui_apps_batch2, gui_apps_batch6,
    human_cpp_batch5, read_cstr_bounded, shell32, shlwapi_ext, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, E_NOINTERFACE, E_NOTIMPL, E_POINTER, S_FALSE, S_OK,
};
use crate::resolver::ImportResolution;
use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const ADVAPI32_DLL: &str = "advapi32.dll";
const COMBASE_DLL: &str = "combase.dll";
const D3D9_DLL: &str = "d3d9.dll";
const GDI32_DLL: &str = "gdi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";
const SHCORE_DLL: &str = "shcore.dll";
const SHELL32_DLL: &str = "shell32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const USER32_DLL: &str = "user32.dll";
const USP10_DLL: &str = "usp10.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_GLYPH_RANGE: u32 = 0x1_0000;
const MAX_COMPLEX_SCAN_UNITS: usize = 1_048_576;

const EVENT_ACTIVITY_CTRL_GET_ID: u32 = 1;
const EVENT_ACTIVITY_CTRL_SET_ID: u32 = 2;
const EVENT_ACTIVITY_CTRL_CREATE_ID: u32 = 3;
const EVENT_ACTIVITY_CTRL_GET_SET_ID: u32 = 4;
const EVENT_ACTIVITY_CTRL_CREATE_SET_ID: u32 = 5;

const NULLREGION: i32 = 1;

static LOCALE_LOCK_DEPTH: AtomicUsize = AtomicUsize::new(0);
static NEXT_ACTIVITY_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD_ACTIVITY_ID: RefCell<[u8; 16]> = const { RefCell::new([0u8; 16]) };
}

#[cfg(target_arch = "x86_64")]
macro_rules! wt_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! wt_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// System ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid guest pointers conforming to Windows SDK contracts.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        /// System ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid guest pointers conforming to Windows SDK contracts.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

fn next_deterministic_activity_id() -> [u8; 16] {
    let seq = NEXT_ACTIVITY_ID.fetch_add(1, Ordering::Relaxed);
    let mut guid = [0u8; 16];
    // Stable synthetic prefix ("ALEV") with monotonic counter in trailing 8 bytes.
    guid[0..4].copy_from_slice(&0x414C_4556u32.to_le_bytes());
    guid[6] = 0x40; // version 4 nibble
    guid[8] = 0x80; // RFC 4122 variant
    guid[8..16].copy_from_slice(&(seq | (0x80u64 << 56)).to_be_bytes());
    guid
}

/// Win32 `ABC` glyph width structure (12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AbcWidth {
    pub abc_a: i32,
    pub abc_b: u32,
    pub abc_c: i32,
}

const _: () = assert!(std::mem::size_of::<AbcWidth>() == 12);

/// Win32 `TEXTMETRICW` layout (60 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TextMetricW {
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
    pub tm_first_char: u16,
    pub tm_last_char: u16,
    pub tm_default_char: u16,
    pub tm_break_char: u16,
    pub tm_italic: u8,
    pub tm_underlined: u8,
    pub tm_struck_out: u8,
    pub tm_pitch_and_family: u8,
    pub tm_char_set: u8,
}

const _: () = assert!(std::mem::size_of::<TextMetricW>() == 60);

/// Win32 `RECT` layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WinRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

const _: () = assert!(std::mem::size_of::<WinRect>() == 16);

/// Win32 `POINT` layout (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WinPoint {
    pub x: i32,
    pub y: i32,
}

const _: () = assert!(std::mem::size_of::<WinPoint>() == 8);

/// Win64 `OUTLINETEXTMETRICW` layout (232 bytes on MSVC x64).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OutlineTextMetricW {
    pub otm_size: u32,
    pub otm_text_metrics: TextMetricW,
    pub otm_filler: u8,
    pub otm_panose_number: [u8; 10],
    pub otm_fs_selection: u32,
    pub otm_fs_type: u32,
    pub otms_char_slope_rise: i32,
    pub otms_char_slope_run: i32,
    pub otm_italic_angle: i32,
    pub otm_em_square: u32,
    pub otm_ascent: i32,
    pub otm_descent: i32,
    pub otm_line_gap: u32,
    pub otms_cap_em_height: u32,
    pub otms_x_height: u32,
    pub otmrc_font_box: WinRect,
    pub otm_mac_ascent: i32,
    pub otm_mac_descent: i32,
    pub otm_mac_line_gap: u32,
    pub otmus_minimum_ppem: u32,
    pub otmpt_subscript_size: WinPoint,
    pub otmpt_subscript_offset: WinPoint,
    pub otmpt_superscript_size: WinPoint,
    pub otmpt_superscript_offset: WinPoint,
    pub otms_strikeout_size: u32,
    pub otms_strikeout_position: i32,
    pub otms_underscore_size: i32,
    pub otms_underscore_position: i32,
    pub otmp_family_name: usize,
    pub otmp_face_name: usize,
    pub otmp_style_name: usize,
    pub otmp_full_name: usize,
}

const _: () = assert!(std::mem::size_of::<OutlineTextMetricW>() == 232);

fn is_complex_utf16_unit(unit: u16) -> bool {
    matches!(
        unit,
        0x0300..=0x036F // Combining Diacritical Marks
        | 0x0590..=0x08FF // Hebrew, Arabic, Syriac, Thaana, NKo, Samaritan, Arabic Extended
        | 0x0900..=0x0DFF // Indic scripts and Sinhala
        | 0x0E00..=0x0EFF // Thai and Lao
        | 0x0F00..=0x109F // Tibetan and Myanmar
        | 0x1780..=0x17FF // Khmer
        | 0x200C..=0x200F // ZWNJ, ZWJ, LRM, RLM
        | 0x202A..=0x202E // Bidi embedding/override controls
        | 0x2066..=0x2069 // Bidi isolate controls
        | 0xD800..=0xDFFF // UTF-16 surrogates
        | 0xFB1D..=0xFEFF // Alphabetic/Arabic presentation forms
    )
}

// ---- 1. d3d9.dll (delay-loaded by ANGLE libGLESv2.dll) ----

wt_abi_fn!(pub hle_d3dperf_begin_event(_col: u32, _wsz_name: *const u16) -> i32 {
    0
});

wt_abi_fn!(pub hle_d3dperf_end_event() -> i32 {
    0
});

wt_abi_fn!(pub hle_d3dperf_get_status() -> u32 {
    0
});

wt_abi_fn!(pub hle_d3dperf_set_marker(_col: u32, _wsz_name: *const u16) {});

wt_abi_fn!(pub hle_direct3d_create9(_sdk_version: u32) -> *mut c_void {
    ptr::null_mut()
});

// ---- 2. usp10.dll ----

wt_abi_fn!(pub hle_script_is_complex(
    pwc_in_chars: *const u16,
    c_in_chars: i32,
    _dw_flags: u32,
) -> i32 {
    if c_in_chars <= 0 || !is_valid_ptr(pwc_in_chars) {
        return S_FALSE;
    }
    let count = (c_in_chars as usize).min(MAX_COMPLEX_SCAN_UNITS);
    for i in 0..count {
        // SAFETY: Caller passes a readable UTF-16 buffer of `c_in_chars` units.
        let ch = unsafe { ptr::read_unaligned(pwc_in_chars.add(i)) };
        if is_complex_utf16_unit(ch) {
            return S_OK;
        }
    }
    S_FALSE
});

// ---- 3. advapi32.dll ----

wt_abi_fn!(pub hle_event_activity_id_control(
    control_code: u32,
    activity_id: *mut [u8; 16],
) -> u32 {
    if !is_valid_mut_ptr(activity_id) {
        return ERROR_INVALID_PARAMETER;
    }
    match control_code {
        EVENT_ACTIVITY_CTRL_GET_ID => {
            let cur = THREAD_ACTIVITY_ID.with(|cell| *cell.borrow());
            // SAFETY: Validated non-null writable 16-byte GUID buffer.
            unsafe { ptr::write_unaligned(activity_id, cur) };
            ERROR_SUCCESS
        }
        EVENT_ACTIVITY_CTRL_SET_ID => {
            // SAFETY: Validated non-null readable 16-byte GUID buffer.
            let next = unsafe { ptr::read_unaligned(activity_id) };
            THREAD_ACTIVITY_ID.with(|cell| *cell.borrow_mut() = next);
            ERROR_SUCCESS
        }
        EVENT_ACTIVITY_CTRL_CREATE_ID => {
            let fresh = next_deterministic_activity_id();
            // SAFETY: Validated non-null writable 16-byte GUID buffer.
            unsafe { ptr::write_unaligned(activity_id, fresh) };
            ERROR_SUCCESS
        }
        EVENT_ACTIVITY_CTRL_GET_SET_ID => {
            // SAFETY: Validated non-null read/write 16-byte GUID buffer.
            let next = unsafe { ptr::read_unaligned(activity_id) };
            let prev = THREAD_ACTIVITY_ID.with(|cell| {
                let mut slot = cell.borrow_mut();
                let old = *slot;
                *slot = next;
                old
            });
            unsafe { ptr::write_unaligned(activity_id, prev) };
            ERROR_SUCCESS
        }
        EVENT_ACTIVITY_CTRL_CREATE_SET_ID => {
            let fresh = next_deterministic_activity_id();
            let prev = THREAD_ACTIVITY_ID.with(|cell| {
                let mut slot = cell.borrow_mut();
                let old = *slot;
                *slot = fresh;
                old
            });
            // SAFETY: Validated non-null writable 16-byte GUID buffer.
            unsafe { ptr::write_unaligned(activity_id, prev) };
            ERROR_SUCCESS
        }
        _ => ERROR_INVALID_PARAMETER,
    }
});

// ---- 4. combase.dll (WinRT error / activation / string helpers) ----

wt_abi_fn!(pub hle_ro_originate_error(_error: i32, _message: *mut c_void) -> i32 {
    1
});

wt_abi_fn!(pub hle_ro_register_activation_factories(
    _activatable_class_ids: *const *mut c_void,
    _activation_factory_callbacks: *const usize,
    _count: u32,
    cookie: *mut usize,
) -> i32 {
    if !is_valid_mut_ptr(cookie) {
        return E_POINTER;
    }
    // SAFETY: Validated writable cookie pointer.
    unsafe { ptr::write_unaligned(cookie, 0) };
    E_NOTIMPL
});

wt_abi_fn!(pub hle_ro_revoke_activation_factories(_cookie: usize) {});

wt_abi_fn!(pub hle_windows_is_string_empty(string: *mut c_void) -> i32 {
    // SAFETY: `windows_get_string_len` validates null, pool handles, and fast-pass headers.
    let len = unsafe { default_os_ext().api_set_ext.windows_get_string_len(string) };
    i32::from(len == 0)
});

wt_abi_fn!(pub hle_windows_string_has_embedded_null(
    string: *mut c_void,
    has_embed_null: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(has_embed_null) {
        return E_POINTER;
    }
    let mut len: u32 = 0;
    // SAFETY: `windows_get_string_raw_buffer` validates null, pool handles, and fast-pass headers.
    let buf = unsafe {
        default_os_ext()
            .api_set_ext
            .windows_get_string_raw_buffer(string, &mut len)
    };
    let mut found = 0i32;
    if len > 0 && is_valid_ptr(buf) {
        let scan_len = (len as usize).min(MAX_COMPLEX_SCAN_UNITS);
        for i in 0..scan_len {
            // SAFETY: Validated HSTRING backing slice of length `len`.
            let unit = unsafe { ptr::read_unaligned(buf.add(i)) };
            if unit == 0 {
                found = 1;
                break;
            }
        }
    }
    // SAFETY: Validated writable BOOL output pointer.
    unsafe { ptr::write_unaligned(has_embed_null, found) };
    S_OK
});

// ---- 5. ucrtbase.dll / msvcrt.dll ----

wt_abi_fn!(pub hle_lock_locales() {
    LOCALE_LOCK_DEPTH.fetch_add(1, Ordering::AcqRel);
});

wt_abi_fn!(pub hle_unlock_locales() {
    let mut cur = LOCALE_LOCK_DEPTH.load(Ordering::Acquire);
    while cur > 0 {
        match LOCALE_LOCK_DEPTH.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
});

wt_abi_fn!(pub hle_strncnt(str_ptr: *const u8, count: usize) -> usize {
    if count == 0 || !is_valid_ptr(str_ptr) {
        return 0;
    }
    let limit = count.min(MAX_COMPLEX_SCAN_UNITS);
    for i in 0..limit {
        // SAFETY: Caller supplies a readable buffer up to `count` bytes or NUL terminator.
        let b = unsafe { ptr::read_unaligned(str_ptr.add(i)) };
        if b == 0 {
            return i;
        }
    }
    limit
});

// ---- 6. kernel32.dll / kernelbase.dll ----

wt_abi_fn!(pub hle_wait_for_threadpool_wait_callbacks(
    _pwa: *mut c_void,
    _f_cancel_pending_callbacks: i32,
) {});

wt_abi_fn!(pub hle_get_disk_free_space_ex_a(
    lp_directory_name: *const u8,
    lp_free_bytes_available_to_caller: *mut u64,
    lp_total_number_of_bytes: *mut u64,
    lp_total_number_of_free_bytes: *mut u64,
) -> i32 {
    let wide_storage: Option<Vec<u16>> = if lp_directory_name.is_null() {
        None
    } else {
        if !is_valid_ptr(lp_directory_name) {
            return 0;
        }
        let Some(s) = (unsafe { read_cstr_bounded(lp_directory_name, 1024) }) else {
            return 0;
        };
        let mut units: Vec<u16> = s.encode_utf16().collect();
        units.push(0);
        Some(units)
    };
    let wide_ptr = wide_storage.as_ref().map_or(ptr::null(), |v| v.as_ptr());
    // SAFETY: Delegates directly to `godot_batch3::get_disk_free_space_ex_w` with validated pointers.
    unsafe {
        default_os_ext().godot_batch3.get_disk_free_space_ex_w(
            wide_ptr,
            lp_free_bytes_available_to_caller,
            lp_total_number_of_bytes,
            lp_total_number_of_free_bytes,
        )
    }
});

// ---- 7. gdi32.dll ----

wt_abi_fn!(pub hle_get_char_abc_widths_w(
    hdc: *mut c_void,
    w_first: u32,
    w_last: u32,
    lp_abc: *mut AbcWidth,
) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(lp_abc) || w_first > w_last || w_last >= MAX_GLYPH_RANGE {
        return 0;
    }
    let count = (w_last - w_first + 1) as usize;
    let default_abc = AbcWidth {
        abc_a: 0,
        abc_b: 8,
        abc_c: 0,
    };
    for i in 0..count {
        // SAFETY: Caller supplies writable `ABC[w_last - w_first + 1]` buffer.
        unsafe { ptr::write_unaligned(lp_abc.add(i), default_abc) };
    }
    1
});

wt_abi_fn!(pub hle_get_outline_text_metrics_w(
    hdc: *mut c_void,
    cj_copy: u32,
    potm: *mut OutlineTextMetricW,
) -> u32 {
    if hdc.is_null() {
        return 0;
    }
    let full_size = std::mem::size_of::<OutlineTextMetricW>() as u32;
    if cj_copy == 0 || potm.is_null() {
        return full_size;
    }
    if !is_valid_mut_ptr(potm) {
        return 0;
    }
    let metric = OutlineTextMetricW {
        otm_size: full_size,
        otm_text_metrics: TextMetricW {
            tm_height: 16,
            tm_ascent: 12,
            tm_descent: 4,
            tm_ave_char_width: 8,
            tm_max_char_width: 8,
            tm_weight: 400,
            tm_digitized_aspect_x: 96,
            tm_digitized_aspect_y: 96,
            tm_first_char: 32,
            tm_last_char: 255,
            tm_default_char: 63,
            tm_break_char: 32,
            ..TextMetricW::default()
        },
        otm_em_square: 1000,
        otm_ascent: 800,
        otm_descent: -200,
        otm_line_gap: 100,
        otms_cap_em_height: 700,
        otms_x_height: 500,
        otm_mac_ascent: 800,
        otm_mac_descent: -200,
        otm_mac_line_gap: 100,
        otms_strikeout_size: 50,
        otms_strikeout_position: 300,
        otms_underscore_size: 50,
        otms_underscore_position: -100,
        ..OutlineTextMetricW::default()
    };
    let copy_bytes = (cj_copy as usize).min(full_size as usize);
    let src_bytes = (&metric as *const OutlineTextMetricW).cast::<u8>();
    // SAFETY: Caller supplies writable buffer of at least `cj_copy` bytes.
    unsafe { ptr::copy_nonoverlapping(src_bytes, potm.cast::<u8>(), copy_bytes) };
    copy_bytes as u32
});

// ---- 8. user32.dll ----

wt_abi_fn!(pub hle_enable_scroll_bar(hwnd: *mut c_void, _w_sb_flags: u32, _w_arrows: u32) -> i32 {
    if hwnd.is_null() {
        return 0;
    }
    0
});

wt_abi_fn!(pub hle_invert_rect(hdc: *mut c_void, lprc: *const WinRect) -> i32 {
    i32::from(!hdc.is_null() && is_valid_ptr(lprc))
});

wt_abi_fn!(pub hle_scroll_dc(
    hdc: *mut c_void,
    _dx: i32,
    _dy: i32,
    _lprc_scroll: *const WinRect,
    _lprc_clip: *const WinRect,
    _hrgn_update: *mut c_void,
    lprc_update: *mut WinRect,
) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    if is_valid_mut_ptr(lprc_update) {
        // SAFETY: Validated writable RECT output pointer.
        unsafe { ptr::write_unaligned(lprc_update, WinRect::default()) };
    }
    1
});

wt_abi_fn!(pub hle_scroll_window_ex(
    hwnd: *mut c_void,
    _dx: i32,
    _dy: i32,
    _prc_scroll: *const WinRect,
    _prc_clip: *const WinRect,
    _hrgn_update: *mut c_void,
    prc_update: *mut WinRect,
    _flags: u32,
) -> i32 {
    if hwnd.is_null() {
        return 0;
    }
    if is_valid_mut_ptr(prc_update) {
        // SAFETY: Validated writable RECT output pointer.
        unsafe { ptr::write_unaligned(prc_update, WinRect::default()) };
    }
    NULLREGION
});

wt_abi_fn!(pub hle_send_notify_message_w(
    hwnd: *mut c_void,
    _msg: u32,
    _wparam: usize,
    _lparam: isize,
) -> i32 {
    i32::from(!hwnd.is_null())
});

// ---- 9. shell32.dll ordinal #102 (SHCoCreateInstance) ----

wt_abi_fn!(pub hle_sh_co_create_instance(
    _psz_clsid: *const u16,
    _pclsid: *const c_void,
    _punk_outer: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    // SAFETY: Validated writable COM interface pointer slot.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    E_NOINTERFACE
});

/// Classifies `(canonical_dll, sym_name)` exports handled by `wezterm_ext`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (
            D3D9_DLL,
            "D3DPERF_BeginEvent" | "D3DPERF_EndEvent" | "D3DPERF_GetStatus" | "D3DPERF_SetMarker"
            | "Direct3DCreate9",
        )
        | (SHELL32_DLL, "#102")
        | (
            KERNEL32_DLL | KERNELBASE_DLL,
            "UiaHostProviderFromHwnd"
            | "UiaReturnRawElementProvider"
            | "UiaGetReservedMixedAttributeValue"
            | "UiaGetReservedNotSupportedValue"
            | "UiaRaiseAutomationEvent",
        )
        | (
            USER32_DLL,
            "EnableScrollBar" | "InvertRect" | "ScrollDC" | "ScrollWindowEx" | "SendNotifyMessageW",
        ) => Some(ImportResolution::HleStubbed),
        _ => lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented),
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        // d3d9.dll delay imports (libGLESv2.dll)
        (D3D9_DLL, "D3DPERF_BeginEvent") => hle_d3dperf_begin_event as *const () as usize,
        (D3D9_DLL, "D3DPERF_EndEvent") => hle_d3dperf_end_event as *const () as usize,
        (D3D9_DLL, "D3DPERF_GetStatus") => hle_d3dperf_get_status as *const () as usize,
        (D3D9_DLL, "D3DPERF_SetMarker") => hle_d3dperf_set_marker as *const () as usize,
        (D3D9_DLL, "Direct3DCreate9") => hle_direct3d_create9 as *const () as usize,
        // usp10.dll
        (USP10_DLL, "ScriptIsComplex") => hle_script_is_complex as *const () as usize,
        // advapi32.dll
        (ADVAPI32_DLL, "EventActivityIdControl") => {
            hle_event_activity_id_control as *const () as usize
        }
        // combase.dll
        (COMBASE_DLL, "IIDFromString") => {
            return gui_apps_batch6::lookup_export("ole32.dll", "IIDFromString");
        }
        (COMBASE_DLL, "RoOriginateError") => hle_ro_originate_error as *const () as usize,
        (COMBASE_DLL, "RoRegisterActivationFactories") => {
            hle_ro_register_activation_factories as *const () as usize
        }
        (COMBASE_DLL, "RoRevokeActivationFactories") => {
            hle_ro_revoke_activation_factories as *const () as usize
        }
        (COMBASE_DLL, "WindowsIsStringEmpty") => hle_windows_is_string_empty as *const () as usize,
        (COMBASE_DLL, "WindowsStringHasEmbeddedNull") => {
            hle_windows_string_has_embedded_null as *const () as usize
        }
        // ucrtbase.dll / msvcrt.dll
        (UCRTBASE_DLL | MSVCRT_DLL, "_lock_locales") => hle_lock_locales as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_unlock_locales") => hle_unlock_locales as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__strncnt") => hle_strncnt as *const () as usize,
        // kernel32.dll / kernelbase.dll
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDiskFreeSpaceExA") => {
            hle_get_disk_free_space_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WaitForThreadpoolWaitCallbacks") => {
            hle_wait_for_threadpool_wait_callbacks as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateProcessAsUserW") => {
            return cli_batch17_ext::lookup_export(ADVAPI32_DLL, "CreateProcessAsUserW");
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LoadStringW") => {
            return gui_apps_batch2::lookup_export(USER32_DLL, "LoadStringW");
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PathFileExistsW") => {
            return shell32::lookup_export("shlwapi.dll", "PathFileExistsW");
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PathFindFileNameW") => {
            return shlwapi_ext::lookup_export("shlwapi.dll", "PathFindFileNameW");
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PathIsSameRootW") => {
            return human_cpp_batch5::lookup_export("shlwapi.dll", "PathIsSameRootW");
        }
        // ext-ms-win-uiacore-l1-1-{0,1}.dll (canonicalized to kernel32.dll)
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "UiaHostProviderFromHwnd"
            | "UiaReturnRawElementProvider"
            | "UiaGetReservedMixedAttributeValue"
            | "UiaGetReservedNotSupportedValue"
            | "UiaRaiseAutomationEvent",
        ) => {
            return engine_ui_sys::lookup_export("uiautomationcore.dll", sym_name);
        }
        // shcore.dll (from api-ms-win-shcore-obsolete-l1-1-0.dll)
        (SHCORE_DLL, "CommandLineToArgvW") => {
            return shell32::lookup_export(SHELL32_DLL, "CommandLineToArgvW");
        }
        // gdi32.dll
        (GDI32_DLL, "GetCharABCWidthsW") => hle_get_char_abc_widths_w as *const () as usize,
        (GDI32_DLL, "GetOutlineTextMetricsW") => {
            hle_get_outline_text_metrics_w as *const () as usize
        }
        // user32.dll
        (USER32_DLL, "EnableScrollBar") => hle_enable_scroll_bar as *const () as usize,
        (USER32_DLL, "InvertRect") => hle_invert_rect as *const () as usize,
        (USER32_DLL, "ScrollDC") => hle_scroll_dc as *const () as usize,
        (USER32_DLL, "ScrollWindowEx") => hle_scroll_window_ex as *const () as usize,
        (USER32_DLL, "SendNotifyMessageW") => hle_send_notify_message_w as *const () as usize,
        // oleaut32.dll ordinal forwards verified against Win64 SDK / Wine spec:
        // #6 = SysFreeString, #9 = VariantClear, #26 = SafeArrayPutElement,
        // #411 = SafeArrayCreateVector
        (OLEAUT32_DLL, "#6") => {
            return crate::oleaut32_com::lookup_export("SysFreeString");
        }
        (OLEAUT32_DLL, "#9") => {
            return crate::oleaut32_com::lookup_export("VariantClear");
        }
        (OLEAUT32_DLL, "#26") => {
            return crate::oleaut32_com::lookup_export("SafeArrayPutElement");
        }
        (OLEAUT32_DLL, "#411") => {
            return crate::oleaut32_com::lookup_export("SafeArrayCreateVector");
        }
        // shell32.dll ordinal #102 = SHCoCreateInstance
        (SHELL32_DLL, "#102") => hle_sh_co_create_instance as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    #[test]
    fn wezterm_ext_exports_classify_and_resolve() {
        for (dll, sym, expected) in [
            (
                "d3d9.dll",
                "D3DPERF_BeginEvent",
                ImportResolution::HleStubbed,
            ),
            ("d3d9.dll", "D3DPERF_EndEvent", ImportResolution::HleStubbed),
            (
                "d3d9.dll",
                "D3DPERF_GetStatus",
                ImportResolution::HleStubbed,
            ),
            (
                "d3d9.dll",
                "D3DPERF_SetMarker",
                ImportResolution::HleStubbed,
            ),
            ("d3d9.dll", "Direct3DCreate9", ImportResolution::HleStubbed),
            (
                "usp10.dll",
                "ScriptIsComplex",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "EventActivityIdControl",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "IIDFromString",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "RoOriginateError",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "RoRegisterActivationFactories",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "RoRevokeActivationFactories",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "WindowsIsStringEmpty",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "WindowsStringHasEmbeddedNull",
                ImportResolution::HleImplemented,
            ),
            (
                "ucrtbase.dll",
                "_lock_locales",
                ImportResolution::HleImplemented,
            ),
            (
                "ucrtbase.dll",
                "_unlock_locales",
                ImportResolution::HleImplemented,
            ),
            (
                "ucrtbase.dll",
                "__strncnt",
                ImportResolution::HleImplemented,
            ),
            ("msvcrt.dll", "__strncnt", ImportResolution::HleImplemented),
            (
                "kernel32.dll",
                "GetDiskFreeSpaceExA",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "WaitForThreadpoolWaitCallbacks",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "CreateProcessAsUserW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "LoadStringW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "PathFileExistsW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "PathFindFileNameW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "PathIsSameRootW",
                ImportResolution::HleImplemented,
            ),
            (
                "kernel32.dll",
                "UiaHostProviderFromHwnd",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "UiaReturnRawElementProvider",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "UiaGetReservedMixedAttributeValue",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "UiaGetReservedNotSupportedValue",
                ImportResolution::HleStubbed,
            ),
            (
                "kernel32.dll",
                "UiaRaiseAutomationEvent",
                ImportResolution::HleStubbed,
            ),
            (
                "shcore.dll",
                "CommandLineToArgvW",
                ImportResolution::HleImplemented,
            ),
            (
                "gdi32.dll",
                "GetCharABCWidthsW",
                ImportResolution::HleImplemented,
            ),
            (
                "gdi32.dll",
                "GetOutlineTextMetricsW",
                ImportResolution::HleImplemented,
            ),
            (
                "user32.dll",
                "EnableScrollBar",
                ImportResolution::HleStubbed,
            ),
            ("user32.dll", "InvertRect", ImportResolution::HleStubbed),
            ("user32.dll", "ScrollDC", ImportResolution::HleStubbed),
            ("user32.dll", "ScrollWindowEx", ImportResolution::HleStubbed),
            (
                "user32.dll",
                "SendNotifyMessageW",
                ImportResolution::HleStubbed,
            ),
            ("oleaut32.dll", "#6", ImportResolution::HleImplemented),
            ("oleaut32.dll", "#9", ImportResolution::HleImplemented),
            ("oleaut32.dll", "#26", ImportResolution::HleImplemented),
            ("oleaut32.dll", "#411", ImportResolution::HleImplemented),
            ("shell32.dll", "#102", ImportResolution::HleStubbed),
        ] {
            assert_eq!(classify_export(dll, sym), Some(expected), "{dll}!{sym}");
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup_win64_os_export failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn script_is_complex_and_strncnt_behave() {
        let ascii: Vec<u16> = "Hello, terminal!".encode_utf16().collect();
        let arabic: Vec<u16> = "hi \u{0633}\u{0644}\u{0627}\u{0645}"
            .encode_utf16()
            .collect();
        unsafe {
            assert_eq!(
                hle_script_is_complex(ascii.as_ptr(), ascii.len() as i32, 0),
                S_FALSE
            );
            assert_eq!(
                hle_script_is_complex(arabic.as_ptr(), arabic.len() as i32, 0),
                S_OK
            );
            assert_eq!(hle_script_is_complex(ptr::null(), 5, 0), S_FALSE);
            assert_eq!(hle_strncnt(b"abc\0def".as_ptr(), 7), 3);
            assert_eq!(hle_strncnt(b"abcdef".as_ptr(), 4), 4);
            assert_eq!(hle_strncnt(ptr::null(), 10), 0);
        }
    }

    #[test]
    fn event_activity_id_control_round_trips() {
        let mut id = [0u8; 16];
        let custom = [0x11u8; 16];
        unsafe {
            assert_eq!(
                hle_event_activity_id_control(EVENT_ACTIVITY_CTRL_CREATE_ID, &mut id),
                ERROR_SUCCESS
            );
            assert_ne!(id, [0u8; 16]);
            assert_eq!(
                hle_event_activity_id_control(EVENT_ACTIVITY_CTRL_SET_ID, &mut custom.clone()),
                ERROR_SUCCESS
            );
            let mut got = [0u8; 16];
            assert_eq!(
                hle_event_activity_id_control(EVENT_ACTIVITY_CTRL_GET_ID, &mut got),
                ERROR_SUCCESS
            );
            assert_eq!(got, custom);
            assert_eq!(
                hle_event_activity_id_control(99, &mut got),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                hle_event_activity_id_control(EVENT_ACTIVITY_CTRL_GET_ID, ptr::null_mut()),
                ERROR_INVALID_PARAMETER
            );
        }
    }

    #[test]
    fn gdi_metrics_and_disk_free_space_a_behave() {
        let hdc = 0x1234_5678usize as *mut c_void;
        let mut abc = [AbcWidth::default(); 3];
        let mut otm = OutlineTextMetricW::default();
        let mut free_avail = 0u64;
        let mut total = 0u64;
        let mut free_total = 0u64;
        unsafe {
            assert_eq!(
                hle_get_char_abc_widths_w(hdc, b'A' as u32, b'C' as u32, abc.as_mut_ptr()),
                1
            );
            assert_eq!(
                abc[0],
                AbcWidth {
                    abc_a: 0,
                    abc_b: 8,
                    abc_c: 0
                }
            );
            assert_eq!(hle_get_outline_text_metrics_w(hdc, 0, ptr::null_mut()), 232);
            assert_eq!(hle_get_outline_text_metrics_w(hdc, 232, &mut otm), 232);
            assert_eq!(otm.otm_size, 232);
            assert_eq!(otm.otm_text_metrics.tm_height, 16);
            assert_eq!(
                hle_get_disk_free_space_ex_a(
                    c"C:\\".as_ptr().cast::<u8>(),
                    &mut free_avail,
                    &mut total,
                    &mut free_total
                ),
                1
            );
            assert!(total > 0 && free_avail == free_total && free_avail <= total);
        }
    }

    #[test]
    fn d3d9_and_hstring_helpers_behave() {
        unsafe {
            assert!(hle_direct3d_create9(32).is_null());
            assert_eq!(hle_d3dperf_get_status(), 0);
            assert_eq!(hle_d3dperf_begin_event(0, ptr::null()), 0);
            assert_eq!(hle_d3dperf_end_event(), 0);
            assert_eq!(hle_windows_is_string_empty(ptr::null_mut()), 1);
            let mut has_null = 9i32;
            assert_eq!(
                hle_windows_string_has_embedded_null(ptr::null_mut(), &mut has_null),
                S_OK
            );
            assert_eq!(has_null, 0);
            let mut cookie = 42usize;
            assert_eq!(
                hle_ro_register_activation_factories(ptr::null(), ptr::null(), 0, &mut cookie),
                E_NOTIMPL
            );
            assert_eq!(cookie, 0);
            let mut ppv = 1usize as *mut c_void;
            assert_eq!(
                hle_sh_co_create_instance(
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    &mut ppv
                ),
                E_NOINTERFACE
            );
            assert!(ppv.is_null());
            hle_lock_locales();
            hle_unlock_locales();
        }
    }
}
