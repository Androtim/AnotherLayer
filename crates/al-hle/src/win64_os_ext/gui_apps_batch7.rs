//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch7`) closing remaining
//! Win32, DirectComposition, Shell COM, WCS color-profile (`mscms`), MIDI input (`winmm`),
//! `kernel32`, `vcruntime140`, and `ucrtbase` exports surfaced while retesting Zed GPUI
//! (`GitHalo.exe`) and growing live pixel-verified unmodified strictly permissive Win64
//! desktop GUI applications on Linux from 52 to 60+:
//! - `GitHalo.exe` (Apache-2.0, Zed GPUI multi-repo Git client)
//! - `lightcraft.exe` (Apache-2.0, non-destructive photo editor)
//! - `soundcraft.exe` (Apache-2.0, digital audio workstation / DAW)
//! - `scrap.exe` (Zlib, raylib block-based programming IDE)
//! - `sdof_dynamics.exe` (MIT, SDOF vibration physics plotting tool)
//!
//! Zero external crates, zero host hardware/device escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 / DirectComposition / Shell COM / WCS /
//! WinMM / UCRT / MSVC runtime specs.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::default_os_ext;
use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const S_OK: i32 = 0;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const CLASS_E_NOAGGREGATION: i32 = 0x8004_0110u32 as i32;

// Win32 error codes
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

// WinMM MIDI error codes
const MMSYSERR_BADDEVICEID: u32 = 2;
const MMSYSERR_INVALHANDLE: u32 = 5;

// MSVC ctype classification flags (public corecrt_wctype.h / ctype.h)
const _UPPER: i32 = 0x0001;
const _LOWER: i32 = 0x0002;
const _DIGIT: i32 = 0x0004;
const _SPACE: i32 = 0x0008;
const _PUNCT: i32 = 0x0010;
const _CONTROL: i32 = 0x0020;
const _BLANK: i32 = 0x0040;
const _HEX: i32 = 0x0080;
const _ALPHA: i32 = 0x0100 | _UPPER | _LOWER;

// Default x64 MSVC floating-point control word (_MCW_EM masked + round-to-nearest)
const DEFAULT_FPU_CONTROL_WORD: u32 = 0x0008_001F;

const DEFAULT_COLOR_DIR_W: &str = "C:\\Windows\\System32\\spool\\drivers\\color\0";
const UNKNOWN_TYPE_INFO_NAME: &[u8] = b"unknown\0";
const DEFAULT_LOCALE_HEX: &[u8] = b"00000409\0";

const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
const CLSID_DRAG_DROP_HELPER: Guid = Guid::new(
    0x4657_278A,
    0x411B,
    0x11D2,
    [0x83, 0x9A, 0x00, 0xC0, 0x4F, 0xD9, 0x18, 0xD0],
);
const IID_IDROP_TARGET_HELPER: Guid = Guid::new(
    0x4657_278B,
    0x411B,
    0x11D2,
    [0x83, 0x9A, 0x00, 0xC0, 0x4F, 0xD9, 0x18, 0xD0],
);

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_user32_batch6.set_last_error(code);
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[cfg(target_arch = "x86_64")]
macro_rules! b7_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b7_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- IDropTargetHelper (CLSID_DragDropHelper) ----

#[repr(C)]
struct DropTargetHelperVtbl {
    #[cfg(target_arch = "x86_64")]
    query_interface: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    #[cfg(not(target_arch = "x86_64"))]
    query_interface: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    #[cfg(target_arch = "x86_64")]
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    #[cfg(not(target_arch = "x86_64"))]
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    #[cfg(target_arch = "x86_64")]
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    #[cfg(not(target_arch = "x86_64"))]
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    #[cfg(target_arch = "x86_64")]
    drag_enter:
        unsafe extern "win64" fn(*mut c_void, usize, *mut c_void, *const c_void, u32) -> i32,
    #[cfg(not(target_arch = "x86_64"))]
    drag_enter:
        unsafe extern "system" fn(*mut c_void, usize, *mut c_void, *const c_void, u32) -> i32,
    #[cfg(target_arch = "x86_64")]
    drag_leave: unsafe extern "win64" fn(*mut c_void) -> i32,
    #[cfg(not(target_arch = "x86_64"))]
    drag_leave: unsafe extern "system" fn(*mut c_void) -> i32,
    #[cfg(target_arch = "x86_64")]
    drag_over: unsafe extern "win64" fn(*mut c_void, *const c_void, u32) -> i32,
    #[cfg(not(target_arch = "x86_64"))]
    drag_over: unsafe extern "system" fn(*mut c_void, *const c_void, u32) -> i32,
    #[cfg(target_arch = "x86_64")]
    drop_item: unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void, u32) -> i32,
    #[cfg(not(target_arch = "x86_64"))]
    drop_item: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, u32) -> i32,
    #[cfg(target_arch = "x86_64")]
    show: unsafe extern "win64" fn(*mut c_void, i32) -> i32,
    #[cfg(not(target_arch = "x86_64"))]
    show: unsafe extern "system" fn(*mut c_void, i32) -> i32,
}

#[repr(C)]
struct DropTargetHelperObj {
    vtbl: *const DropTargetHelperVtbl,
    ref_count: AtomicU32,
}

static DROP_TARGET_HELPER_VTBL: DropTargetHelperVtbl = DropTargetHelperVtbl {
    query_interface: drop_target_helper_qi,
    add_ref: drop_target_helper_add_ref,
    release: drop_target_helper_release,
    drag_enter: drop_target_helper_drag_enter,
    drag_leave: drop_target_helper_drag_leave,
    drag_over: drop_target_helper_drag_over,
    drop_item: drop_target_helper_drop,
    show: drop_target_helper_show,
};

b7_abi_fn!(pub drop_target_helper_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if !is_valid_mut_ptr(this) || !is_valid_ptr(riid) {
        return E_NOINTERFACE;
    }
    let iid = unsafe { ptr::read_unaligned(riid) };
    if iid == IID_IUNKNOWN || iid == IID_IDROP_TARGET_HELPER {
        let obj = unsafe { &*(this as *const DropTargetHelperObj) };
        obj.ref_count.fetch_add(1, Ordering::Relaxed);
        unsafe { ptr::write_unaligned(ppv, this) };
        S_OK
    } else {
        E_NOINTERFACE
    }
});

b7_abi_fn!(pub drop_target_helper_add_ref(this: *mut c_void) -> u32 {
    if !is_valid_mut_ptr(this) {
        return 0;
    }
    let obj = unsafe { &*(this as *const DropTargetHelperObj) };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
});

b7_abi_fn!(pub drop_target_helper_release(this: *mut c_void) -> u32 {
    if !is_valid_mut_ptr(this) {
        return 0;
    }
    let obj = unsafe { &*(this as *const DropTargetHelperObj) };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe {
            drop(Box::from_raw(this as *mut DropTargetHelperObj));
        }
        0
    } else {
        prev.saturating_sub(1)
    }
});

b7_abi_fn!(pub drop_target_helper_drag_enter(
    _this: *mut c_void,
    _hwnd_target: usize,
    _p_data_object: *mut c_void,
    _ppt: *const c_void,
    _dw_effect: u32,
) -> i32 {
    S_OK
});

b7_abi_fn!(pub drop_target_helper_drag_leave(_this: *mut c_void) -> i32 {
    S_OK
});

b7_abi_fn!(pub drop_target_helper_drag_over(
    _this: *mut c_void,
    _ppt: *const c_void,
    _dw_effect: u32,
) -> i32 {
    S_OK
});

b7_abi_fn!(pub drop_target_helper_drop(
    _this: *mut c_void,
    _p_data_object: *mut c_void,
    _ppt: *const c_void,
    _dw_effect: u32,
) -> i32 {
    S_OK
});

b7_abi_fn!(pub drop_target_helper_show(_this: *mut c_void, _f_show: i32) -> i32 {
    S_OK
});

/// Handles `CoCreateInstance(CLSID_DragDropHelper, ..., IID_IDropTargetHelper)`
/// for shell drag-and-drop callers such as Zed GPUI.
///
/// # Safety
/// Caller must pass a valid writable `ppv` guest pointer.
pub unsafe fn try_co_create_drop_target_helper(
    clsid: &Guid,
    p_unk_outer: *mut c_void,
    riid: &Guid,
    ppv: *mut *mut c_void,
) -> Option<i32> {
    if *clsid != CLSID_DRAG_DROP_HELPER {
        return None;
    }
    if !p_unk_outer.is_null() {
        return Some(CLASS_E_NOAGGREGATION);
    }
    if !is_valid_mut_ptr(ppv) {
        return Some(E_POINTER);
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if *riid != IID_IUNKNOWN && *riid != IID_IDROP_TARGET_HELPER {
        return Some(E_NOINTERFACE);
    }
    let obj = Box::new(DropTargetHelperObj {
        vtbl: &DROP_TARGET_HELPER_VTBL,
        ref_count: AtomicU32::new(1),
    });
    unsafe { ptr::write_unaligned(ppv, Box::into_raw(obj) as *mut c_void) };
    Some(S_OK)
}

// ---- dcomp.dll ----

b7_abi_fn!(pub hle_dcomposition_create_device(
    dxgi_device: *mut c_void,
    iid: *const c_void,
    dcomposition_device: *mut *mut c_void,
) -> i32 {
    unsafe {
        crate::dcomp_com::hle_dcomposition_create_device(dxgi_device, iid, dcomposition_device)
    }
});

// ---- mscms.dll (lightcraft.exe WCS color profile fallback) ----

b7_abi_fn!(pub hle_wcs_get_use_per_user_profiles(
    _p_device_name: *const u16,
    _dw_device_class: u32,
    p_use_per_user_profiles: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(p_use_per_user_profiles) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_unaligned(p_use_per_user_profiles, 0) };
    1
});

b7_abi_fn!(pub hle_wcs_get_default_color_profile_size(
    _scope: u32,
    _p_device_name: *const u16,
    _cpt_type: u32,
    _cpst_subtype: u32,
    _dw_profile_id: u32,
    pcb_profile_name: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_profile_name) {
        unsafe { ptr::write_unaligned(pcb_profile_name, 0) };
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

b7_abi_fn!(pub hle_wcs_get_default_color_profile(
    _scope: u32,
    _p_device_name: *const u16,
    _cpt_type: u32,
    _cpst_subtype: u32,
    _dw_profile_id: u32,
    _cb_profile_name: u32,
    p_profile_name: *mut u16,
) -> i32 {
    if is_valid_mut_ptr(p_profile_name) {
        unsafe { ptr::write_unaligned(p_profile_name, 0) };
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

b7_abi_fn!(pub hle_get_color_directory_w(
    _p_machine_name: *const u16,
    p_buffer: *mut u16,
    pdw_size: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pdw_size) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let utf16: Vec<u16> = DEFAULT_COLOR_DIR_W.encode_utf16().collect();
    let needed_bytes = (utf16.len() * 2) as u32;
    let avail = unsafe { ptr::read_unaligned(pdw_size) };
    unsafe { ptr::write_unaligned(pdw_size, needed_bytes) };
    if !is_valid_mut_ptr(p_buffer) || avail < needed_bytes {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(utf16.as_ptr(), p_buffer, utf16.len());
    }
    1
});

// ---- winmm.dll (soundcraft.exe MIDI input) ----

b7_abi_fn!(pub hle_midi_in_get_dev_caps_w(
    _u_device_id: usize,
    _pmic: *mut c_void,
    _cbmic: u32,
) -> u32 {
    MMSYSERR_BADDEVICEID
});

b7_abi_fn!(pub hle_midi_in_message(
    _hmi: *mut c_void,
    _u_msg: u32,
    _dw1: usize,
    _dw2: usize,
) -> u32 {
    MMSYSERR_INVALHANDLE
});

b7_abi_fn!(pub hle_midi_in_reset(_hmi: *mut c_void) -> u32 {
    MMSYSERR_INVALHANDLE
});

b7_abi_fn!(pub hle_midi_in_prepare_header(
    _hmi: *mut c_void,
    _pmh: *mut c_void,
    _cbmh: u32,
) -> u32 {
    MMSYSERR_INVALHANDLE
});

b7_abi_fn!(pub hle_midi_in_unprepare_header(
    _hmi: *mut c_void,
    _pmh: *mut c_void,
    _cbmh: u32,
) -> u32 {
    MMSYSERR_INVALHANDLE
});

b7_abi_fn!(pub hle_midi_in_add_buffer(
    _hmi: *mut c_void,
    _pmh: *mut c_void,
    _cbmh: u32,
) -> u32 {
    MMSYSERR_INVALHANDLE
});

// ---- kernel32.dll (scrap.exe) ----

b7_abi_fn!(pub hle_beep(_dw_freq: u32, _dw_duration: u32) -> i32 {
    1
});

b7_abi_fn!(pub hle_enum_resource_languages_a(
    _h_module: usize,
    _lp_type: *const c_void,
    _lp_name: *const c_void,
    _lp_enum_func: *const c_void,
    _l_param: isize,
) -> i32 {
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

b7_abi_fn!(pub hle_enum_system_locales_a(lp_locale_enum_proc: usize, _dw_flags: u32) -> i32 {
    if lp_locale_enum_proc >= MIN_VALID_GUEST_PTR {
        #[cfg(target_arch = "x86_64")]
        let cb: unsafe extern "win64" fn(*const u8) -> i32 =
            unsafe { std::mem::transmute(lp_locale_enum_proc) };
        #[cfg(not(target_arch = "x86_64"))]
        let cb: unsafe extern "system" fn(*const u8) -> i32 =
            unsafe { std::mem::transmute(lp_locale_enum_proc) };
        unsafe {
            let _ = cb(DEFAULT_LOCALE_HEX.as_ptr());
        }
    }
    1
});

b7_abi_fn!(pub hle_get_thread_locale() -> u32 {
    0x0409
});

// ---- vcruntime140.dll (sdof_dynamics.exe) ----

b7_abi_fn!(pub hle_uncaught_exceptions() -> i32 {
    0
});

b7_abi_fn!(pub hle_rt_typeid(_inptr: *mut c_void) -> *mut c_void {
    ptr::null_mut()
});

b7_abi_fn!(pub hle_rt_dynamic_cast(
    _inptr: *mut c_void,
    _vfdelta: i32,
    _src_type: *mut c_void,
    _target_type: *mut c_void,
    _is_reference: i32,
) -> *mut c_void {
    ptr::null_mut()
});

b7_abi_fn!(pub hle_std_type_info_name(_data: *mut c_void, _list: *mut c_void) -> *const i8 {
    UNKNOWN_TYPE_INFO_NAME.as_ptr().cast::<i8>()
});

// ---- ucrtbase.dll / api-ms-win-crt-* (scrap.exe & sdof_dynamics.exe) ----

b7_abi_fn!(pub hle_putenv(_env_string: *const i8) -> i32 {
    // Sandboxed: avoid unsynchronized process environment mutation across threads.
    0
});

b7_abi_fn!(pub hle_access(path: *const i8, mode: i32) -> i32 {
    if !is_valid_ptr(path) {
        return -1;
    }
    let mut bytes = Vec::with_capacity(64);
    for i in 0..4096 {
        let b = unsafe { ptr::read_unaligned(path.add(i).cast::<u8>()) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    if bytes.is_empty() {
        return -1;
    }
    let path_str = String::from_utf8_lossy(&bytes);
    let normalized = path_str.replace('\\', "/");
    match std::fs::metadata(&*normalized) {
        Ok(meta) => {
            // Mode bits: 0 = exists, 2 = write, 4 = read, 6 = read+write
            if (mode & 2) != 0 && meta.permissions().readonly() {
                -1
            } else {
                0
            }
        }
        Err(_) => -1,
    }
});

b7_abi_fn!(pub hle_fstat64i32(_fd: i32, buf: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(buf) {
        return -1;
    }
    // Zero-initialize the 48-byte MSVC `struct _stat64i32` safely for unsupported CRT fds.
    unsafe { ptr::write_bytes(buf.cast::<u8>(), 0, 48) };
    -1
});

b7_abi_fn!(pub hle_nextafterf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x == y {
        return y;
    }
    if x == 0.0 {
        let bits = 1u32 | (y.to_bits() & 0x8000_0000);
        return f32::from_bits(bits);
    }
    let ux = x.to_bits();
    let next = if (x < y) == (x > 0.0) {
        ux.wrapping_add(1)
    } else {
        ux.wrapping_sub(1)
    };
    f32::from_bits(next)
});

b7_abi_fn!(pub hle_modff(x: f32, iptr: *mut f32) -> f32 {
    let ip = x.trunc();
    if is_valid_mut_ptr(iptr) {
        unsafe { ptr::write_unaligned(iptr, ip) };
    }
    if x.is_infinite() {
        0.0f32.copysign(x)
    } else {
        x - ip
    }
});

b7_abi_fn!(pub hle_isctype_l(c: i32, desc: i32, _locale: *mut c_void) -> i32 {
    if !(0..=255).contains(&c) {
        return 0;
    }
    let b = c as u8;
    let mut mask = 0i32;
    if b.is_ascii_uppercase() {
        mask |= _UPPER;
    }
    if b.is_ascii_lowercase() {
        mask |= _LOWER;
    }
    if b.is_ascii_digit() {
        mask |= _DIGIT;
    }
    if matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') {
        mask |= _SPACE;
    }
    if b.is_ascii_punctuation() {
        mask |= _PUNCT;
    }
    if b.is_ascii_control() {
        mask |= _CONTROL;
    }
    if matches!(b, b' ' | b'\t') {
        mask |= _BLANK;
    }
    if b.is_ascii_hexdigit() {
        mask |= _HEX;
    }
    if b.is_ascii_alphabetic() {
        mask |= _ALPHA;
    }
    i32::from((mask & desc) != 0)
});

thread_local! {
    static FPU_CONTROL_WORD: std::cell::Cell<u32> = const { std::cell::Cell::new(DEFAULT_FPU_CONTROL_WORD) };
}

fn update_fpu_control_word(new_control: u32, mask: u32) -> u32 {
    FPU_CONTROL_WORD.with(|cell| {
        let cur = cell.get();
        let updated = if mask == 0 {
            cur
        } else {
            (cur & !mask) | (new_control & mask)
        };
        cell.set(updated);
        updated
    })
}

b7_abi_fn!(pub hle_controlfp_s(
    current_control: *mut u32,
    new_control: u32,
    mask: u32,
) -> i32 {
    let updated = update_fpu_control_word(new_control, mask);
    if is_valid_mut_ptr(current_control) {
        unsafe { ptr::write_unaligned(current_control, updated) };
    }
    0
});

b7_abi_fn!(pub hle_controlfp(new_control: u32, mask: u32) -> u32 {
    update_fpu_control_word(new_control, mask)
});

unsafe fn read_ascii_for_parse(nptr: *const i8) -> Option<Vec<u8>> {
    if !is_valid_ptr(nptr) {
        return None;
    }
    let mut out = Vec::with_capacity(64);
    for i in 0..1024 {
        let b = unsafe { ptr::read_unaligned(nptr.add(i).cast::<u8>()) };
        if b == 0 {
            break;
        }
        out.push(b);
    }
    Some(out)
}

fn parse_int_prefix(bytes: &[u8], mut base: i32, signed: bool) -> (i128, usize, bool) {
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() {
        if bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    if base == 0 {
        if i + 1 < bytes.len() && bytes[i] == b'0' && matches!(bytes[i + 1], b'x' | b'X') {
            base = 16;
            i += 2;
        } else if i < bytes.len() && bytes[i] == b'0' {
            base = 8;
        } else {
            base = 10;
        }
    } else if base == 16
        && i + 1 < bytes.len()
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X')
    {
        i += 2;
    }
    if !(2..=36).contains(&base) {
        return (0, 0, false);
    }
    let mut val: u128 = 0;
    let mut digits = 0usize;
    let base_u = base as u128;
    while i < bytes.len() {
        let d = match bytes[i] {
            b'0'..=b'9' => (bytes[i] - b'0') as u128,
            b'a'..=b'z' => (bytes[i] - b'a' + 10) as u128,
            b'A'..=b'Z' => (bytes[i] - b'A' + 10) as u128,
            _ => break,
        };
        if d >= base_u {
            break;
        }
        val = val.saturating_mul(base_u).saturating_add(d);
        digits += 1;
        i += 1;
    }
    if digits == 0 {
        return (0, 0, false);
    }
    if signed {
        let signed_val = if neg {
            -(val.min((i64::MAX as u128) + 1) as i128)
        } else {
            val.min(i64::MAX as u128) as i128
        };
        (signed_val, i, true)
    } else {
        let unsigned_val = if neg {
            (val as u64).wrapping_neg() as i128
        } else {
            val.min(u64::MAX as u128) as i128
        };
        (unsigned_val, i, true)
    }
}

fn parse_float_prefix(bytes: &[u8]) -> (f64, usize) {
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r') {
        i += 1;
    }
    let start = i;
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }
    let mut has_digits = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return (0.0, 0);
    }
    let exp_save = i;
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_digits_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_digits_start {
            i = exp_save;
        }
    }
    let s = std::str::from_utf8(&bytes[start..i]).unwrap_or("0");
    (s.parse::<f64>().unwrap_or(0.0), i)
}

b7_abi_fn!(pub hle_strtoi64_l(
    nptr: *const i8,
    endptr: *mut *const i8,
    base: i32,
    _locale: *mut c_void,
) -> i64 {
    let Some(bytes) = (unsafe { read_ascii_for_parse(nptr) }) else {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr) };
        }
        return 0;
    };
    let (val, consumed, _) = parse_int_prefix(&bytes, base, true);
    if is_valid_mut_ptr(endptr) {
        unsafe { ptr::write_unaligned(endptr, nptr.add(consumed)) };
    }
    val.clamp(i64::MIN as i128, i64::MAX as i128) as i64
});

b7_abi_fn!(pub hle_strtoui64_l(
    nptr: *const i8,
    endptr: *mut *const i8,
    base: i32,
    _locale: *mut c_void,
) -> u64 {
    let Some(bytes) = (unsafe { read_ascii_for_parse(nptr) }) else {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr) };
        }
        return 0;
    };
    let (val, consumed, _) = parse_int_prefix(&bytes, base, false);
    if is_valid_mut_ptr(endptr) {
        unsafe { ptr::write_unaligned(endptr, nptr.add(consumed)) };
    }
    val as u64
});

b7_abi_fn!(pub hle_strtof_l(
    nptr: *const i8,
    endptr: *mut *const i8,
    _locale: *mut c_void,
) -> f32 {
    let Some(bytes) = (unsafe { read_ascii_for_parse(nptr) }) else {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr) };
        }
        return 0.0;
    };
    let (val, consumed) = parse_float_prefix(&bytes);
    if is_valid_mut_ptr(endptr) {
        unsafe { ptr::write_unaligned(endptr, nptr.add(consumed)) };
    }
    val as f32
});

b7_abi_fn!(pub hle_strtold_l(
    nptr: *const i8,
    endptr: *mut *const i8,
    _locale: *mut c_void,
) -> f64 {
    let Some(bytes) = (unsafe { read_ascii_for_parse(nptr) }) else {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr) };
        }
        return 0.0;
    };
    let (val, consumed) = parse_float_prefix(&bytes);
    if is_valid_mut_ptr(endptr) {
        unsafe { ptr::write_unaligned(endptr, nptr.add(consumed)) };
    }
    val
});

b7_abi_fn!(pub hle_mb_cur_max_l_func(_locale: *mut c_void) -> i32 {
    1
});

b7_abi_fn!(pub hle_crt_div(numer: i32, denom: i32) -> u64 {
    if denom == 0 {
        return 0;
    }
    let quot = numer.wrapping_div(denom);
    let rem = numer.wrapping_rem(denom);
    (quot as u32 as u64) | ((rem as u32 as u64) << 32)
});

// ---- gdi32.dll (photocraft.exe) ----

b7_abi_fn!(pub hle_line_to(hdc: usize, x: i32, y: i32) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let (x0, y0) = super::godot_batch4::move_dc_cursor(hdc, x, y);
    if let Some((fg, w)) = super::godot_batch4::resolve_dc_pen(hdc) {
        let clip = super::godot_batch4::lookup_dc_clip_rect(hdc);
        super::gdi_raster::draw_line_thick(
            super::gdi_framebuffer::GdiFramebufferStore::global(),
            hdc,
            x0,
            y0,
            x,
            y,
            fg,
            w,
            clip,
        );
    }
    1
});

b7_abi_fn!(pub hle_move_to_ex(
    hdc: usize,
    x: i32,
    y: i32,
    lppt: *mut i32,
) -> i32 {
    let (prev_x, prev_y) = super::godot_batch4::move_dc_cursor(hdc, x, y);
    if is_valid_mut_ptr(lppt) {
        unsafe {
            ptr::write_unaligned(lppt, prev_x);
            ptr::write_unaligned(lppt.add(1), prev_y);
        }
    }
    1
});

b7_abi_fn!(pub hle_set_brush_org_ex(
    _hdc: usize,
    _x: i32,
    _y: i32,
    lppt: *mut i32,
) -> i32 {
    if is_valid_mut_ptr(lppt) {
        unsafe {
            ptr::write_unaligned(lppt, 0);
            ptr::write_unaligned(lppt.add(1), 0);
        }
    }
    1
});

b7_abi_fn!(pub hle_set_stretch_blt_mode(_hdc: usize, _mode: i32) -> i32 {
    1
});

b7_abi_fn!(pub hle_set_icm_mode(_hdc: usize, _mode: i32) -> i32 {
    1
});

b7_abi_fn!(pub hle_ellipse(
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let brush = super::godot_batch4::resolve_dc_brush(hdc);
    let pen = super::godot_batch4::resolve_dc_pen(hdc);
    let clip = super::godot_batch4::lookup_dc_clip_rect(hdc);
    super::gdi_raster::draw_ellipse(
        super::gdi_framebuffer::GdiFramebufferStore::global(),
        hdc,
        left,
        top,
        right,
        bottom,
        brush,
        pen,
        clip,
    );
    1
});

// ---- combase.dll (photocraft.exe) ----

b7_abi_fn!(pub hle_ro_get_agile_reference(
    _options: u32,
    _riid: *const Guid,
    _p_unk: *mut c_void,
    pp_agile_reference: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_agile_reference) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_agile_reference, ptr::null_mut()) };
    E_NOTIMPL
});

// ---- Entry #286: shell32 / user32 / gdi32 / imm32 / cfgmgr32 / setupapi ----

const E_FAIL: i32 = 0x8000_4005u32 as i32;
const CR_NO_SUCH_DEVNODE: u32 = 0x0000_000D;
const INVALID_HANDLE_VALUE: usize = usize::MAX;

b7_abi_fn!(pub hle_sh_add_to_recent_docs(_flags: u32, _pv: *const c_void) -> () {
});

b7_abi_fn!(pub hle_sh_parse_display_name(
    _psz_name: *const u16,
    _pbc: *mut c_void,
    ppidl: *mut *mut c_void,
    _sfgao_in: u32,
    psfgao_out: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(ppidl) {
        unsafe { ptr::write_unaligned(ppidl, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(psfgao_out) {
        unsafe { ptr::write_unaligned(psfgao_out, 0) };
    }
    E_NOTIMPL
});

b7_abi_fn!(pub hle_get_current_process_explicit_app_user_model_id(
    app_id: *mut *mut u16,
) -> i32 {
    if !is_valid_mut_ptr(app_id) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(app_id, ptr::null_mut()) };
    E_FAIL
});

b7_abi_fn!(pub hle_copy_icon(h_icon: usize) -> usize {
    h_icon
});

b7_abi_fn!(pub hle_set_system_cursor(h_cur: usize, _id: u32) -> i32 {
    i32::from(h_cur != 0)
});

b7_abi_fn!(pub hle_get_dpi_for_system() -> u32 {
    96
});

b7_abi_fn!(pub hle_print_window(_hwnd: usize, _hdc_blt: usize, _flags: u32) -> i32 {
    0
});

b7_abi_fn!(pub hle_gdi_flush() -> i32 {
    1
});

b7_abi_fn!(pub hle_create_di_bitmap(
    _hdc: usize,
    _lpbmih: *const c_void,
    _fdw_init: u32,
    _lpb_init: *const c_void,
    _lpbmi: *const c_void,
    _fu_usage: u32,
) -> usize {
    0
});

b7_abi_fn!(pub hle_set_enh_meta_file_bits(_n_size: u32, _pb: *const u8) -> usize {
    0
});

b7_abi_fn!(pub hle_delete_enh_meta_file(h_emf: usize) -> i32 {
    i32::from(h_emf != 0)
});

b7_abi_fn!(pub hle_imm_get_virtual_key(_hwnd: usize) -> u32 {
    0
});

b7_abi_fn!(pub hle_cm_get_dev_node_status(
    pul_status: *mut u32,
    pul_problem_number: *mut u32,
    _dn_dev_inst: u32,
    _ul_flags: u32,
) -> u32 {
    if is_valid_mut_ptr(pul_status) {
        unsafe { ptr::write_unaligned(pul_status, 0) };
    }
    if is_valid_mut_ptr(pul_problem_number) {
        unsafe { ptr::write_unaligned(pul_problem_number, 0) };
    }
    CR_NO_SUCH_DEVNODE
});

b7_abi_fn!(pub hle_setup_di_open_dev_reg_key(
    _device_info_set: *mut c_void,
    _device_info_data: *mut c_void,
    _scope: u32,
    _hw_profile: u32,
    _key_type: u32,
    _sam_desired: u32,
) -> usize {
    set_last_error(ERROR_INVALID_PARAMETER);
    INVALID_HANDLE_VALUE
});

b7_abi_fn!(pub hle_setup_di_get_device_instance_id_w(
    _device_info_set: *mut c_void,
    _device_info_data: *mut c_void,
    _device_instance_id: *mut u16,
    _device_instance_id_size: u32,
    required_size: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(required_size) {
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    set_last_error(ERROR_INVALID_PARAMETER);
    0
});

b7_abi_fn!(pub hle_setup_di_class_guids_from_name_w(
    _class_name: *const u16,
    _class_guid_list: *mut Guid,
    _class_guid_list_size: u32,
    required_size: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(required_size) {
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    set_last_error(ERROR_INVALID_PARAMETER);
    0
});

// ---- Dispatch tables ----

/// Classifies exports owned by `gui_apps_batch7`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves an `extern "win64"` export pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match (canonical.as_str(), sym_name) {
        // dcomp.dll
        ("dcomp.dll", "DCompositionCreateDevice") => {
            hle_dcomposition_create_device as *const () as usize
        }
        // mscms.dll
        ("mscms.dll", "WcsGetUsePerUserProfiles") => {
            hle_wcs_get_use_per_user_profiles as *const () as usize
        }
        ("mscms.dll", "WcsGetDefaultColorProfileSize") => {
            hle_wcs_get_default_color_profile_size as *const () as usize
        }
        ("mscms.dll", "WcsGetDefaultColorProfile") => {
            hle_wcs_get_default_color_profile as *const () as usize
        }
        ("mscms.dll", "GetColorDirectoryW") => hle_get_color_directory_w as *const () as usize,
        // winmm.dll
        ("winmm.dll", "midiInGetDevCapsW") => hle_midi_in_get_dev_caps_w as *const () as usize,
        ("winmm.dll", "midiInMessage") => hle_midi_in_message as *const () as usize,
        ("winmm.dll", "midiInReset") => hle_midi_in_reset as *const () as usize,
        ("winmm.dll", "midiInPrepareHeader") => hle_midi_in_prepare_header as *const () as usize,
        ("winmm.dll", "midiInUnprepareHeader") => {
            hle_midi_in_unprepare_header as *const () as usize
        }
        ("winmm.dll", "midiInAddBuffer") => hle_midi_in_add_buffer as *const () as usize,
        // kernel32.dll / kernelbase.dll
        ("kernel32.dll" | "kernelbase.dll", "Beep") => hle_beep as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "EnumResourceLanguagesA") => {
            hle_enum_resource_languages_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "EnumSystemLocalesA") => {
            hle_enum_system_locales_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadLocale") => {
            hle_get_thread_locale as *const () as usize
        }
        // vcruntime140.dll
        ("vcruntime140.dll", "__uncaught_exceptions") => {
            hle_uncaught_exceptions as *const () as usize
        }
        ("vcruntime140.dll", "__RTtypeid") => hle_rt_typeid as *const () as usize,
        ("vcruntime140.dll", "__RTDynamicCast") => hle_rt_dynamic_cast as *const () as usize,
        ("vcruntime140.dll", "__std_type_info_name") => {
            hle_std_type_info_name as *const () as usize
        }
        // ucrtbase.dll / api-ms-win-crt-*
        ("ucrtbase.dll", "_putenv") => hle_putenv as *const () as usize,
        ("ucrtbase.dll", "_access") => hle_access as *const () as usize,
        ("ucrtbase.dll", "_fstat64i32") => hle_fstat64i32 as *const () as usize,
        ("ucrtbase.dll", "nextafterf") => hle_nextafterf as *const () as usize,
        ("ucrtbase.dll", "modff") => hle_modff as *const () as usize,
        ("ucrtbase.dll", "_isctype_l") => hle_isctype_l as *const () as usize,
        ("ucrtbase.dll", "_controlfp_s") => hle_controlfp_s as *const () as usize,
        ("ucrtbase.dll", "_controlfp") => hle_controlfp as *const () as usize,
        ("ucrtbase.dll", "_strtoi64_l") => hle_strtoi64_l as *const () as usize,
        ("ucrtbase.dll", "_strtoui64_l") => hle_strtoui64_l as *const () as usize,
        ("ucrtbase.dll", "_strtof_l") => hle_strtof_l as *const () as usize,
        ("ucrtbase.dll", "_strtold_l") => hle_strtold_l as *const () as usize,
        ("ucrtbase.dll", "___mb_cur_max_l_func") => hle_mb_cur_max_l_func as *const () as usize,
        ("ucrtbase.dll", "div") => hle_crt_div as *const () as usize,
        // gdi32.dll
        ("gdi32.dll", "LineTo") => hle_line_to as *const () as usize,
        ("gdi32.dll", "MoveToEx") => hle_move_to_ex as *const () as usize,
        ("gdi32.dll", "SetBrushOrgEx") => hle_set_brush_org_ex as *const () as usize,
        ("gdi32.dll", "SetStretchBltMode") => hle_set_stretch_blt_mode as *const () as usize,
        ("gdi32.dll", "SetICMMode") => hle_set_icm_mode as *const () as usize,
        ("gdi32.dll", "Ellipse") => hle_ellipse as *const () as usize,
        // combase.dll / ole32.dll
        ("combase.dll" | "ole32.dll", "RoGetAgileReference") => {
            hle_ro_get_agile_reference as *const () as usize
        }
        // Entry #286: shell32 / user32 / gdi32 / imm32 / cfgmgr32 / setupapi
        ("shell32.dll", "SHAddToRecentDocs") => hle_sh_add_to_recent_docs as *const () as usize,
        ("shell32.dll", "SHParseDisplayName") => hle_sh_parse_display_name as *const () as usize,
        ("shell32.dll", "GetCurrentProcessExplicitAppUserModelID") => {
            hle_get_current_process_explicit_app_user_model_id as *const () as usize
        }
        ("user32.dll", "CopyIcon") => hle_copy_icon as *const () as usize,
        ("user32.dll", "SetSystemCursor") => hle_set_system_cursor as *const () as usize,
        ("user32.dll", "GetDpiForSystem") => hle_get_dpi_for_system as *const () as usize,
        ("user32.dll", "PrintWindow") => hle_print_window as *const () as usize,
        ("gdi32.dll", "GdiFlush") => hle_gdi_flush as *const () as usize,
        ("gdi32.dll", "CreateDIBitmap") => hle_create_di_bitmap as *const () as usize,
        ("gdi32.dll", "SetEnhMetaFileBits") => hle_set_enh_meta_file_bits as *const () as usize,
        ("gdi32.dll", "DeleteEnhMetaFile") => hle_delete_enh_meta_file as *const () as usize,
        ("imm32.dll", "ImmGetVirtualKey") => hle_imm_get_virtual_key as *const () as usize,
        ("cfgmgr32.dll", "CM_Get_DevNode_Status") => {
            hle_cm_get_dev_node_status as *const () as usize
        }
        ("setupapi.dll", "SetupDiOpenDevRegKey") => {
            hle_setup_di_open_dev_reg_key as *const () as usize
        }
        ("setupapi.dll", "SetupDiGetDeviceInstanceIdW") => {
            hle_setup_di_get_device_instance_id_w as *const () as usize
        }
        ("setupapi.dll", "SetupDiClassGuidsFromNameW") => {
            hle_setup_di_class_guids_from_name_w as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::E_INVALIDARG;

    #[test]
    fn batch7_dcomp_and_drop_target_helper() {
        let mut dev: *mut c_void = 0x20000usize as *mut c_void;
        unsafe {
            assert_eq!(
                hle_dcomposition_create_device(ptr::null_mut(), ptr::null(), &mut dev),
                E_INVALIDARG
            );
            assert!(dev.is_null());
            assert_eq!(
                hle_dcomposition_create_device(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(
                hle_dcomposition_create_device(
                    ptr::null_mut(),
                    (&crate::dcomp_com::IID_IDCOMPOSITION_DEVICE as *const crate::d3d12_com::Guid)
                        .cast(),
                    &mut dev,
                ),
                S_OK
            );
            assert!(!dev.is_null());
            let vtbl = *(dev as *const *const *const c_void);
            #[cfg(target_arch = "x86_64")]
            let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            #[cfg(not(target_arch = "x86_64"))]
            let release: unsafe extern "C" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            assert_eq!(release(dev), 0);

            let mut helper: *mut c_void = ptr::null_mut();
            let hr = try_co_create_drop_target_helper(
                &CLSID_DRAG_DROP_HELPER,
                ptr::null_mut(),
                &IID_IDROP_TARGET_HELPER,
                &mut helper,
            );
            assert_eq!(hr, Some(S_OK));
            assert!(!helper.is_null());

            let vtbl = *(helper as *const *const DropTargetHelperVtbl);
            assert_eq!(((*vtbl).add_ref)(helper), 2);
            assert_eq!(
                ((*vtbl).drag_enter)(helper, 0x100, ptr::null_mut(), ptr::null(), 0),
                S_OK
            );
            assert_eq!(((*vtbl).drag_over)(helper, ptr::null(), 0), S_OK);
            assert_eq!(
                ((*vtbl).drop_item)(helper, ptr::null_mut(), ptr::null(), 0),
                S_OK
            );
            assert_eq!(((*vtbl).drag_leave)(helper), S_OK);
            assert_eq!(((*vtbl).show)(helper, 1), S_OK);

            let mut unk: *mut c_void = ptr::null_mut();
            assert_eq!(
                ((*vtbl).query_interface)(helper, &IID_IUNKNOWN, &mut unk),
                S_OK
            );
            assert_eq!(unk, helper);
            assert_eq!(((*vtbl).release)(unk), 2);
            assert_eq!(((*vtbl).release)(helper), 1);
            assert_eq!(((*vtbl).release)(helper), 0);
        }
    }

    #[test]
    fn batch7_wcs_midi_kernel32_crt_contracts() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();

        let mut use_user = 1i32;
        let mut sz = 0u32;
        let mut buf = [0u16; 128];
        let mut cw = 0u32;
        let mut ip = 0.0f32;
        unsafe {
            assert_eq!(
                hle_wcs_get_use_per_user_profiles(ptr::null(), 0, &mut use_user),
                1
            );
            assert_eq!(use_user, 0);
            assert_eq!(
                hle_wcs_get_default_color_profile_size(0, ptr::null(), 0, 0, 0, &mut sz),
                0
            );
            assert_eq!(
                hle_get_color_directory_w(ptr::null(), ptr::null_mut(), &mut sz),
                0
            );
            assert!(sz > 0);
            assert_eq!(
                hle_get_color_directory_w(ptr::null(), buf.as_mut_ptr(), &mut sz),
                1
            );
            let s = String::from_utf16_lossy(&buf[..buf.iter().position(|&c| c == 0).unwrap()]);
            assert_eq!(s, "C:\\Windows\\System32\\spool\\drivers\\color");

            assert_eq!(
                hle_midi_in_get_dev_caps_w(0, ptr::null_mut(), 0),
                MMSYSERR_BADDEVICEID
            );
            assert_eq!(hle_midi_in_reset(ptr::null_mut()), MMSYSERR_INVALHANDLE);
            assert_eq!(hle_beep(440, 100), 1);
            assert_eq!(hle_get_thread_locale(), 0x0409);
            assert_eq!(hle_uncaught_exceptions(), 0);
            assert_eq!(hle_mb_cur_max_l_func(ptr::null_mut()), 1);
            assert_eq!(hle_controlfp_s(&mut cw, 0, 0), 0);
            assert_eq!(cw, DEFAULT_FPU_CONTROL_WORD);
            let orig_cw = hle_controlfp(0, 0);
            assert_eq!(orig_cw, DEFAULT_FPU_CONTROL_WORD);
            let updated_cw = hle_controlfp(0x0000_0300, 0x0000_0300);
            assert_eq!(
                updated_cw,
                (DEFAULT_FPU_CONTROL_WORD & !0x0000_0300) | 0x0000_0300
            );
            assert_eq!(hle_controlfp_s(&mut cw, 0, 0), 0);
            assert_eq!(cw, updated_cw);
            // Restore default thread-local FP control word after test check.
            assert_eq!(
                hle_controlfp(orig_cw, 0xFFFF_FFFF),
                DEFAULT_FPU_CONTROL_WORD
            );

            let n1 = hle_nextafterf(1.0f32, 2.0f32);
            assert!(n1 > 1.0f32 && (n1 - 1.0f32) < 1e-6);
            assert_eq!(hle_nextafterf(0.0f32, -1.0f32).to_bits(), 0x8000_0001);
            let frac = hle_modff(3.25f32, &mut ip);
            assert_eq!(ip, 3.0f32);
            assert!((frac - 0.25f32).abs() < 1e-6);

            assert_eq!(hle_isctype_l(b'A' as i32, _UPPER, ptr::null_mut()), 1);
            assert_eq!(hle_isctype_l(b'7' as i32, _DIGIT, ptr::null_mut()), 1);
            assert_eq!(hle_isctype_l(b' ' as i32, _ALPHA, ptr::null_mut()), 0);

            let s_hex = b"  -0x2a!\0";
            let mut end: *const i8 = ptr::null();
            assert_eq!(
                hle_strtoi64_l(s_hex.as_ptr().cast(), &mut end, 0, ptr::null_mut()),
                -42
            );
            assert_eq!(*end as u8, b'!');
            let s_u = b"18446744073709551615x\0";
            assert_eq!(
                hle_strtoui64_l(s_u.as_ptr().cast(), &mut end, 10, ptr::null_mut()),
                u64::MAX
            );
            assert_eq!(*end as u8, b'x');
            let s_f = b" 12.5e-1z\0";
            assert!(
                (hle_strtold_l(s_f.as_ptr().cast(), &mut end, ptr::null_mut()) - 1.25).abs()
                    < 1e-12
            );
            assert_eq!(*end as u8, b'z');

            let d = hle_crt_div(17, 5);
            assert_eq!((d & 0xFFFF_FFFF) as i32, 3);
            assert_eq!((d >> 32) as i32, 2);

            let mut pt = [7i32, 9i32];
            assert_eq!(hle_line_to(1, 10, 20), 1);
            assert_eq!(hle_move_to_ex(1, 10, 20, pt.as_mut_ptr()), 1);
            assert_eq!(pt, [10, 20]);
            pt = [3, 4];
            assert_eq!(hle_set_brush_org_ex(1, 2, 2, pt.as_mut_ptr()), 1);
            assert_eq!(pt, [0, 0]);
            assert_eq!(hle_set_stretch_blt_mode(1, 3), 1);
            assert_eq!(hle_set_icm_mode(1, 1), 1);
            assert_eq!(hle_ellipse(1, 0, 0, 10, 10), 1);
            let mut agile: *mut c_void = 0x20000usize as *mut c_void;
            assert_eq!(
                hle_ro_get_agile_reference(0, ptr::null(), ptr::null_mut(), &mut agile),
                E_NOTIMPL
            );
            assert!(agile.is_null());

            // Entry #286 exports
            hle_sh_add_to_recent_docs(0, ptr::null());
            let mut pidl: *mut c_void = 0x20000usize as *mut c_void;
            let mut sfgao = 7u32;
            assert_eq!(
                hle_sh_parse_display_name(ptr::null(), ptr::null_mut(), &mut pidl, 0, &mut sfgao),
                E_NOTIMPL
            );
            assert!(pidl.is_null());
            assert_eq!(sfgao, 0);
            let mut app_id: *mut u16 = 0x20000usize as *mut u16;
            assert_eq!(
                hle_get_current_process_explicit_app_user_model_id(&mut app_id),
                E_FAIL
            );
            assert!(app_id.is_null());
            assert_eq!(hle_copy_icon(0x1234), 0x1234);
            assert_eq!(hle_set_system_cursor(0x1234, 32512), 1);
            assert_eq!(hle_set_system_cursor(0, 32512), 0);
            assert_eq!(hle_get_dpi_for_system(), 96);
            assert_eq!(hle_print_window(0, 0, 0), 0);
            assert_eq!(hle_gdi_flush(), 1);
            assert_eq!(
                hle_create_di_bitmap(0, ptr::null(), 0, ptr::null(), ptr::null(), 0),
                0
            );
            assert_eq!(hle_set_enh_meta_file_bits(0, ptr::null()), 0);
            assert_eq!(hle_delete_enh_meta_file(1), 1);
            assert_eq!(hle_delete_enh_meta_file(0), 0);
            assert_eq!(hle_imm_get_virtual_key(0), 0);
            let mut st = 5u32;
            let mut prob = 5u32;
            assert_eq!(
                hle_cm_get_dev_node_status(&mut st, &mut prob, 0, 0),
                CR_NO_SUCH_DEVNODE
            );
            assert_eq!((st, prob), (0, 0));
            assert_eq!(
                hle_setup_di_open_dev_reg_key(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, 0),
                INVALID_HANDLE_VALUE
            );
            let mut req_sz = 9u32;
            assert_eq!(
                hle_setup_di_get_device_instance_id_w(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    &mut req_sz,
                ),
                0
            );
            assert_eq!(req_sz, 0);
            req_sz = 9;
            assert_eq!(
                hle_setup_di_class_guids_from_name_w(ptr::null(), ptr::null_mut(), 0, &mut req_sz),
                0
            );
            assert_eq!(req_sz, 0);
        }
    }
}
