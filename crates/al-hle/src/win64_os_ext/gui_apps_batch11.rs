//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch11`) closing focused Win32,
//! GDI32, Kernel32, and UCRT/MSVCRT exports surfaced while bringing up unmodified strictly
//! permissive Win64 desktop GUI applications (including multi-DLL apps) on Linux Wayland
//! for Entry #341.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NO_MORE_ITEMS: u32 = 259;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const DRAGDROP_S_CANCEL: i32 = 0x0004_0101;

const SYNTHETIC_CURSOR_BASE: usize = 0x5C00_0001;
const SYNTHETIC_RGN_BASE: usize = 0x5C10_0001;
const SYNTHETIC_PROCESS_HEAP: usize = 0x1000_0000;

static NEXT_CURSOR_SEQ: AtomicUsize = AtomicUsize::new(0);
static NEXT_RGN_SEQ: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn set_last_error(code: u32) {
    super::default_os_ext()
        .godot_user32_batch6
        .set_last_error(code);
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
macro_rules! b11_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b11_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- 1. user32.dll!CreateCursor ----

b11_abi_fn!(pub hle_create_cursor(
    _h_inst: *mut c_void,
    _x_hot_spot: i32,
    _y_hot_spot: i32,
    n_width: i32,
    n_height: i32,
    pv_and_plane: *const c_void,
    pv_xor_plane: *const c_void,
) -> *mut c_void {
    if n_width <= 0 || n_height <= 0 || !is_valid_ptr(pv_and_plane) || !is_valid_ptr(pv_xor_plane) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let seq = NEXT_CURSOR_SEQ.fetch_add(1, Ordering::Relaxed) & 0x0FFF;
    set_last_error(ERROR_SUCCESS);
    (SYNTHETIC_CURSOR_BASE + seq * 0x10) as *mut c_void
});

// ---- 2. gdi32.dll!FillRgn ----

b11_abi_fn!(pub hle_fill_rgn(
    hdc: *mut c_void,
    hrgn: *mut c_void,
    hbr: *mut c_void,
) -> i32 {
    if hdc.is_null() || hrgn.is_null() || hbr.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. gdi32.dll!CreateRoundRectRgn ----

b11_abi_fn!(pub hle_create_round_rect_rgn(
    _x1: i32,
    _y1: i32,
    _x2: i32,
    _y2: i32,
    _w: i32,
    _h: i32,
) -> *mut c_void {
    let seq = NEXT_RGN_SEQ.fetch_add(1, Ordering::Relaxed) & 0xFFFF;
    set_last_error(ERROR_SUCCESS);
    (SYNTHETIC_RGN_BASE + seq * 0x10) as *mut c_void
});

// ---- 4. gdi32.dll!EnumFontFamiliesW ----

b11_abi_fn!(pub hle_enum_font_families_w(
    hdc: *mut c_void,
    _lp_logfont: *const u16,
    _lp_proc: usize,
    _l_param: isize,
) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 5. kernel32.dll!GetThreadPreferredUILanguages ----

b11_abi_fn!(pub hle_get_thread_preferred_ui_languages(
    _dw_flags: u32,
    pul_num_languages: *mut u32,
    pwsz_languages_buffer: *mut u16,
    pcch_languages_buffer: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pul_num_languages) || !is_valid_mut_ptr(pcch_languages_buffer) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // "en-US\0\0" (7 UTF-16 code units).
    const EN_US_MULTI_SZ: [u16; 7] = [b'e' as u16, b'n' as u16, b'-' as u16, b'U' as u16, b'S' as u16, 0, 0];
    let required = EN_US_MULTI_SZ.len() as u32;
    let cap = ptr::read_unaligned(pcch_languages_buffer);
    if pwsz_languages_buffer.is_null() || cap == 0 {
        ptr::write_unaligned(pul_num_languages, 1);
        ptr::write_unaligned(pcch_languages_buffer, required);
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_mut_ptr(pwsz_languages_buffer) || cap < required {
        ptr::write_unaligned(pcch_languages_buffer, required);
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    ptr::copy_nonoverlapping(EN_US_MULTI_SZ.as_ptr(), pwsz_languages_buffer, EN_US_MULTI_SZ.len());
    ptr::write_unaligned(pul_num_languages, 1);
    ptr::write_unaligned(pcch_languages_buffer, required);
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 6. kernel32.dll!SetComputerNameExW ----

b11_abi_fn!(pub hle_set_computer_name_ex_w(
    _name_type: i32,
    lp_buffer: *const u16,
) -> i32 {
    if !is_valid_ptr(lp_buffer) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Strictly sandboxed: never mutate host OS hostname.
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// ---- 7. kernel32.dll!GetProcessHandleCount ----

b11_abi_fn!(pub hle_get_process_handle_count(
    h_process: *mut c_void,
    pdw_handle_count: *mut u32,
) -> i32 {
    if h_process.is_null() || !is_valid_mut_ptr(pdw_handle_count) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(pdw_handle_count, 16);
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 8. kernel32.dll!GetProcessHeaps ----

b11_abi_fn!(pub hle_get_process_heaps(
    number_of_heaps: u32,
    process_heaps: *mut *mut c_void,
) -> u32 {
    if number_of_heaps > 0 && is_valid_mut_ptr(process_heaps) {
        ptr::write_unaligned(process_heaps, SYNTHETIC_PROCESS_HEAP as *mut c_void);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 9. kernel32.dll!HeapSetInformation ----

b11_abi_fn!(pub hle_heap_set_information(
    _heap_handle: *mut c_void,
    _heap_information_class: i32,
    _heap_information: *const c_void,
    _heap_information_length: usize,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 10. kernel32.dll!GetNamedPipeClientSessionId / GetNamedPipeServerSessionId ----

b11_abi_fn!(pub hle_get_named_pipe_client_session_id(
    pipe: *mut c_void,
    session_id: *mut u32,
) -> i32 {
    if pipe.is_null() || !is_valid_mut_ptr(session_id) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(session_id, 1);
    set_last_error(ERROR_SUCCESS);
    1
});

b11_abi_fn!(pub hle_get_named_pipe_server_session_id(
    pipe: *mut c_void,
    session_id: *mut u32,
) -> i32 {
    hle_get_named_pipe_client_session_id(pipe, session_id)
});

// ---- 11. user32.dll!GetDlgCtrlID ----

b11_abi_fn!(pub hle_get_dlg_ctrl_id(_hwnd: *mut c_void) -> i32 {
    set_last_error(ERROR_SUCCESS);
    0
});

// ---- 12. user32.dll!InternalGetWindowText ----

b11_abi_fn!(pub hle_internal_get_window_text(
    hwnd: *mut c_void,
    lp_string: *mut u16,
    n_max_count: i32,
) -> i32 {
    let copied = super::default_os_ext()
        .godot_user32_batch6
        .get_window_text_w(hwnd, lp_string, n_max_count);
    if copied == 0 && n_max_count > 0 && is_valid_mut_ptr(lp_string) {
        ptr::write_unaligned(lp_string, 0u16);
    }
    copied
});

// ---- 13. user32.dll!LookupIconIdFromDirectoryEx ----

b11_abi_fn!(pub hle_lookup_icon_id_from_directory_ex(
    presbits: *const u8,
    f_icon: i32,
    cx_desired: i32,
    cy_desired: i32,
    _flags: u32,
) -> i32 {
    if !is_valid_ptr(presbits) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // NEWHEADER: reserved(u16), res_type(u16: 1=icon, 2=cursor), res_count(u16).
    let res_type = u16::from_le_bytes([ptr::read_unaligned(presbits.add(2)), ptr::read_unaligned(presbits.add(3))]);
    let expected = if f_icon != 0 { 1u16 } else { 2u16 };
    let count = u16::from_le_bytes([ptr::read_unaligned(presbits.add(4)), ptr::read_unaligned(presbits.add(5))]) as usize;
    if res_type != expected || count == 0 || count > 256 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let want_w = if cx_desired > 0 { cx_desired } else { 32 };
    let want_h = if cy_desired > 0 { cy_desired } else { 32 };
    let mut best_id = 0i32;
    let mut best_score = i64::MAX;
    for i in 0..count {
        // Each GRPICONDIRENTRY is 14 bytes starting at offset 6.
        let off = 6 + i * 14;
        let b_width = ptr::read_unaligned(presbits.add(off));
        let b_height = ptr::read_unaligned(presbits.add(off + 1));
        let w = if b_width == 0 { 256 } else { i32::from(b_width) };
        let h = if b_height == 0 { 256 } else { i32::from(b_height) };
        let n_id = u16::from_le_bytes([
            ptr::read_unaligned(presbits.add(off + 12)),
            ptr::read_unaligned(presbits.add(off + 13)),
        ]);
        let score = i64::from((w - want_w).abs()) + i64::from((h - want_h).abs());
        if score < best_score {
            best_score = score;
            best_id = i32::from(n_id);
        }
    }
    set_last_error(ERROR_SUCCESS);
    best_id
});

// ---- 14. user32.dll!SetWindowCompositionAttribute ----

b11_abi_fn!(pub hle_set_window_composition_attribute(
    hwnd: *mut c_void,
    pwcad: *const c_void,
) -> i32 {
    if hwnd.is_null() || !is_valid_ptr(pwcad) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 15. user32.dll!SwitchToThisWindow ----

b11_abi_fn!(pub hle_switch_to_this_window(_hwnd: *mut c_void, _f_unknown: i32) -> () {
    set_last_error(ERROR_SUCCESS);
});

// ---- 16. user32.dll!ShutdownBlockReasonCreate / ShutdownBlockReasonDestroy ----

b11_abi_fn!(pub hle_shutdown_block_reason_create(
    hwnd: *mut c_void,
    pwsz_reason: *const u16,
) -> i32 {
    if hwnd.is_null() || !is_valid_ptr(pwsz_reason) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

b11_abi_fn!(pub hle_shutdown_block_reason_destroy(hwnd: *mut c_void) -> i32 {
    if hwnd.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 17. ucrtbase.dll / msvcrt.dll !erff ----

/// Pure-Rust IEEE-754 `erff(x)` using Abramowitz & Stegun formula 7.1.26
/// (max absolute error < 1.5e-7 across all finite single-precision inputs).
fn pure_erff(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x.is_sign_negative() { -1.0 } else { 1.0 };
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x.is_sign_negative() {
        -1.0_f64
    } else {
        1.0_f64
    };
    let ax = f64::from(x.abs());
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t) - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    (sign * y) as f32
}

b11_abi_fn!(pub hle_crt_erff(x: f32) -> f32 {
    pure_erff(x)
});

// ---- 18. shell32.dll!SHAssocEnumHandlers / SHGetPropertyStoreFromParsingName ----

b11_abi_fn!(pub hle_sh_assoc_enum_handlers(
    psz_extra: *const u16,
    _af_filter: u32,
    pp_enum_handler: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_enum_handler) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(pp_enum_handler, ptr::null_mut());
    if !is_valid_ptr(psz_extra) {
        return E_INVALIDARG;
    }
    E_NOINTERFACE
});

b11_abi_fn!(pub hle_sh_get_property_store_from_parsing_name(
    psz_path: *const u16,
    _pbc: *mut c_void,
    _flags: u32,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    if !is_valid_ptr(psz_path) {
        return E_INVALIDARG;
    }
    E_NOINTERFACE
});

// ---- 19. shell32.dll!SHDoDragDrop (ordinal #88) ----

b11_abi_fn!(pub hle_sh_do_drag_drop(
    _hwnd: *mut c_void,
    _pdtobj: *mut c_void,
    _pdsrc: *mut c_void,
    _dw_effect: u32,
    pdw_effect: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pdw_effect) {
        ptr::write_unaligned(pdw_effect, 0);
    }
    DRAGDROP_S_CANCEL
});

// ---- 20. kernel32.dll!GetActiveProcessorGroupCount ----

b11_abi_fn!(pub hle_get_active_processor_group_count() -> u16 {
    1
});

// ---- 21. kernel32.dll!HeapWalk ----

b11_abi_fn!(pub hle_heap_walk(_h_heap: *mut c_void, lp_entry: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(lp_entry) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Report end of heap enumeration cleanly so callers never dereference synthetic blocks.
    set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

// ---- 22. powrprof.dll!PowerGetActiveScheme ----

// GUID_TYPICAL_POWER_SAVINGS / Balanced scheme (381b4222-f694-41f0-9685-ff5bb260df2e).
const GUID_BALANCED_POWER_SCHEME: [u8; 16] = [
    0x22, 0x42, 0x1B, 0x38, 0x94, 0xF6, 0xF0, 0x41, 0x96, 0x85, 0xFF, 0x5B, 0xB2, 0x60, 0xDF, 0x2E,
];

b11_abi_fn!(pub hle_power_get_active_scheme(
    _user_root_power_key: *mut c_void,
    active_policy_guid: *mut *mut c_void,
) -> u32 {
    if !is_valid_mut_ptr(active_policy_guid) {
        return ERROR_INVALID_PARAMETER;
    }
    let buf = super::default_os_ext()
        .com
        .task_mem_alloc(16, None)
        .cast::<u8>();
    if buf.is_null() {
        ptr::write_unaligned(active_policy_guid, ptr::null_mut());
        return ERROR_ACCESS_DENIED;
    }
    ptr::copy_nonoverlapping(GUID_BALANCED_POWER_SCHEME.as_ptr(), buf, 16);
    ptr::write_unaligned(active_policy_guid, buf.cast::<c_void>());
    ERROR_SUCCESS
});

// ---- 23. advapi32.dll!QueryServiceStatus ----

b11_abi_fn!(pub hle_query_service_status(
    h_service: *mut c_void,
    lp_service_status: *mut u32,
) -> i32 {
    if h_service.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(lp_service_status) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SERVICE_STATUS has 7 DWORD fields (28 bytes); report stopped/minimal sandboxed status.
    ptr::write_bytes(lp_service_status, 0, 7);
    ptr::write_unaligned(lp_service_status, 0x0000_0010); // SERVICE_WIN32_OWN_PROCESS
    ptr::write_unaligned(lp_service_status.add(1), 0x0000_0001); // SERVICE_STOPPED
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- Dispatch tables ----

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr: usize = match (canonical.as_str(), sym_name) {
        ("user32.dll", "CreateCursor") => hle_create_cursor as *const () as usize,
        ("gdi32.dll", "FillRgn") => hle_fill_rgn as *const () as usize,
        ("gdi32.dll", "CreateRoundRectRgn") => hle_create_round_rect_rgn as *const () as usize,
        ("gdi32.dll", "EnumFontFamiliesW") => hle_enum_font_families_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetThreadPreferredUILanguages") => {
            hle_get_thread_preferred_ui_languages as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetComputerNameExW") => {
            hle_set_computer_name_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessHandleCount") => {
            hle_get_process_handle_count as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessHeaps") => {
            hle_get_process_heaps as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapSetInformation") => {
            hle_heap_set_information as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeClientSessionId") => {
            hle_get_named_pipe_client_session_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeServerSessionId") => {
            hle_get_named_pipe_server_session_id as *const () as usize
        }
        ("user32.dll", "GetDlgCtrlID") => hle_get_dlg_ctrl_id as *const () as usize,
        ("user32.dll", "InternalGetWindowText") => {
            hle_internal_get_window_text as *const () as usize
        }
        ("user32.dll", "LookupIconIdFromDirectoryEx") => {
            hle_lookup_icon_id_from_directory_ex as *const () as usize
        }
        ("user32.dll", "SetWindowCompositionAttribute") => {
            hle_set_window_composition_attribute as *const () as usize
        }
        ("user32.dll", "SwitchToThisWindow") => hle_switch_to_this_window as *const () as usize,
        ("user32.dll", "ShutdownBlockReasonCreate") => {
            hle_shutdown_block_reason_create as *const () as usize
        }
        ("user32.dll", "ShutdownBlockReasonDestroy") => {
            hle_shutdown_block_reason_destroy as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "erff") => hle_crt_erff as *const () as usize,
        ("shell32.dll", "SHAssocEnumHandlers") => hle_sh_assoc_enum_handlers as *const () as usize,
        ("shell32.dll", "SHGetPropertyStoreFromParsingName") => {
            hle_sh_get_property_store_from_parsing_name as *const () as usize
        }
        ("shell32.dll", "SHDoDragDrop" | "#88") => hle_sh_do_drag_drop as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetActiveProcessorGroupCount") => {
            hle_get_active_processor_group_count as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapWalk") => hle_heap_walk as *const () as usize,
        ("powrprof.dll", "PowerGetActiveScheme") => {
            hle_power_get_active_scheme as *const () as usize
        }
        ("advapi32.dll", "QueryServiceStatus") => hle_query_service_status as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry341_lookup_covers_all_batch11_exports() {
        let cases = [
            ("user32.dll", "CreateCursor"),
            ("gdi32.dll", "FillRgn"),
            ("gdi32.dll", "CreateRoundRectRgn"),
            ("gdi32.dll", "EnumFontFamiliesW"),
            ("kernel32.dll", "GetThreadPreferredUILanguages"),
            ("kernelbase.dll", "GetThreadPreferredUILanguages"),
            ("kernel32.dll", "SetComputerNameExW"),
            ("kernel32.dll", "GetProcessHandleCount"),
            ("kernel32.dll", "GetProcessHeaps"),
            ("kernel32.dll", "HeapSetInformation"),
            ("kernel32.dll", "GetNamedPipeClientSessionId"),
            ("kernel32.dll", "GetNamedPipeServerSessionId"),
            ("user32.dll", "GetDlgCtrlID"),
            ("user32.dll", "InternalGetWindowText"),
            ("user32.dll", "LookupIconIdFromDirectoryEx"),
            ("user32.dll", "SetWindowCompositionAttribute"),
            ("user32.dll", "SwitchToThisWindow"),
            ("user32.dll", "ShutdownBlockReasonCreate"),
            ("user32.dll", "ShutdownBlockReasonDestroy"),
            ("ucrtbase.dll", "erff"),
            ("msvcrt.dll", "erff"),
            ("shell32.dll", "SHAssocEnumHandlers"),
            ("shell32.dll", "SHGetPropertyStoreFromParsingName"),
            ("shell32.dll", "SHDoDragDrop"),
            ("shell32.dll", "#88"),
            ("kernel32.dll", "GetActiveProcessorGroupCount"),
            ("kernel32.dll", "HeapWalk"),
            ("powrprof.dll", "PowerGetActiveScheme"),
            ("advapi32.dll", "QueryServiceStatus"),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn entry341_batch11_exports_behave_safely() {
        unsafe {
            let and_plane = [0xFFu8; 32];
            let xor_plane = [0x00u8; 32];
            let cur = hle_create_cursor(
                ptr::null_mut(),
                0,
                0,
                16,
                16,
                and_plane.as_ptr().cast(),
                xor_plane.as_ptr().cast(),
            );
            assert!(!cur.is_null());
            assert!(hle_create_cursor(
                ptr::null_mut(),
                0,
                0,
                0,
                16,
                and_plane.as_ptr().cast(),
                xor_plane.as_ptr().cast(),
            )
            .is_null());

            let rgn = hle_create_round_rect_rgn(0, 0, 100, 50, 8, 8);
            assert!(!rgn.is_null());
            assert_eq!(
                hle_fill_rgn(1usize as *mut c_void, rgn, 1usize as *mut c_void),
                1
            );
            assert_eq!(hle_fill_rgn(ptr::null_mut(), rgn, 1usize as *mut c_void), 0);
            assert_eq!(
                hle_enum_font_families_w(1usize as *mut c_void, ptr::null(), 0, 0),
                1
            );

            // GetThreadPreferredUILanguages query then write.
            let mut num = 0u32;
            let mut cch = 0u32;
            assert_eq!(
                hle_get_thread_preferred_ui_languages(0, &mut num, ptr::null_mut(), &mut cch),
                1
            );
            assert_eq!(num, 1);
            assert_eq!(cch, 7);
            let mut buf = [0u16; 8];
            assert_eq!(
                hle_get_thread_preferred_ui_languages(0, &mut num, buf.as_mut_ptr(), &mut cch),
                1
            );
            assert_eq!(
                &buf[..5],
                &[
                    b'e' as u16,
                    b'n' as u16,
                    b'-' as u16,
                    b'U' as u16,
                    b'S' as u16
                ]
            );

            // SetComputerNameExW strictly stays sandboxed.
            let name: Vec<u16> = "HOST\0".encode_utf16().collect();
            assert_eq!(hle_set_computer_name_ex_w(0, name.as_ptr()), 0);

            let mut count = 0u32;
            assert_eq!(
                hle_get_process_handle_count(1usize as *mut c_void, &mut count),
                1
            );
            assert_eq!(count, 16);

            let mut heaps = [ptr::null_mut(); 2];
            assert_eq!(hle_get_process_heaps(2, heaps.as_mut_ptr()), 1);
            assert!(!heaps[0].is_null());
            assert_eq!(hle_heap_set_information(heaps[0], 0, ptr::null(), 0), 1);

            let mut sid = 0u32;
            assert_eq!(
                hle_get_named_pipe_client_session_id(1usize as *mut c_void, &mut sid),
                1
            );
            assert_eq!(sid, 1);
            sid = 0;
            assert_eq!(
                hle_get_named_pipe_server_session_id(1usize as *mut c_void, &mut sid),
                1
            );
            assert_eq!(sid, 1);

            assert_eq!(hle_get_dlg_ctrl_id(ptr::null_mut()), 0);
            let mut title_buf = [0xFFFFu16; 16];
            let written = hle_internal_get_window_text(
                0x9999_9999usize as *mut c_void,
                title_buf.as_mut_ptr(),
                title_buf.len() as i32,
            );
            assert_eq!(written, 0);
            assert_eq!(title_buf[0], 0);

            // LookupIconIdFromDirectoryEx picks the 32x32 entry (id=7) over 16x16 (id=3).
            let mut dir = [0u8; 6 + 2 * 14];
            dir[2..4].copy_from_slice(&1u16.to_le_bytes()); // icon
            dir[4..6].copy_from_slice(&2u16.to_le_bytes()); // 2 entries
            dir[6] = 16;
            dir[7] = 16;
            dir[6 + 12..6 + 14].copy_from_slice(&3u16.to_le_bytes());
            dir[20] = 32;
            dir[21] = 32;
            dir[20 + 12..20 + 14].copy_from_slice(&7u16.to_le_bytes());
            assert_eq!(
                hle_lookup_icon_id_from_directory_ex(dir.as_ptr(), 1, 32, 32, 0),
                7
            );

            assert_eq!(
                hle_set_window_composition_attribute(1usize as *mut c_void, dir.as_ptr().cast()),
                1
            );
            hle_switch_to_this_window(1usize as *mut c_void, 1);
            let reason: Vec<u16> = "Saving\0".encode_utf16().collect();
            assert_eq!(
                hle_shutdown_block_reason_create(1usize as *mut c_void, reason.as_ptr()),
                1
            );
            assert_eq!(hle_shutdown_block_reason_destroy(1usize as *mut c_void), 1);

            // erff IEEE accuracy spot checks.
            assert_eq!(hle_crt_erff(0.0), 0.0);
            assert!((hle_crt_erff(1.0) - 0.842_700_8).abs() < 1e-5);
            assert!((hle_crt_erff(-1.0) + 0.842_700_8).abs() < 1e-5);
            assert_eq!(hle_crt_erff(f32::INFINITY), 1.0);
            assert_eq!(hle_crt_erff(f32::NEG_INFINITY), -1.0);
            assert!(hle_crt_erff(f32::NAN).is_nan());

            let ext: Vec<u16> = ".png\0".encode_utf16().collect();
            let mut out_ptr = 1usize as *mut c_void;
            assert_eq!(
                hle_sh_assoc_enum_handlers(ext.as_ptr(), 0, &mut out_ptr),
                E_NOINTERFACE
            );
            assert!(out_ptr.is_null());
            out_ptr = 1usize as *mut c_void;
            assert_eq!(
                hle_sh_get_property_store_from_parsing_name(
                    ext.as_ptr(),
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    &mut out_ptr
                ),
                E_NOINTERFACE
            );
            assert!(out_ptr.is_null());
            let mut drop_effect = 7u32;
            assert_eq!(
                hle_sh_do_drag_drop(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    1,
                    &mut drop_effect
                ),
                DRAGDROP_S_CANCEL
            );
            assert_eq!(drop_effect, 0);

            assert_eq!(hle_get_active_processor_group_count(), 1);
            let mut heap_entry = [0u8; 40];
            assert_eq!(
                hle_heap_walk(1usize as *mut c_void, heap_entry.as_mut_ptr().cast()),
                0
            );
            let mut guid_ptr = ptr::null_mut();
            assert_eq!(
                hle_power_get_active_scheme(ptr::null_mut(), &mut guid_ptr),
                ERROR_SUCCESS
            );
            assert!(!guid_ptr.is_null());
            let got_guid = std::slice::from_raw_parts(guid_ptr.cast::<u8>(), 16);
            assert_eq!(got_guid, &GUID_BALANCED_POWER_SCHEME);
            super::super::default_os_ext()
                .com
                .task_mem_free(guid_ptr, None);

            let mut svc_status = [0u32; 7];
            assert_eq!(
                hle_query_service_status(1usize as *mut c_void, svc_status.as_mut_ptr()),
                1
            );
            assert_eq!(svc_status[1], 1); // SERVICE_STOPPED
        }
    }
}
