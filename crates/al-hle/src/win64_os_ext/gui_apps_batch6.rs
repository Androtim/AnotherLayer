//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch6`) closing remaining
//! `cfgmgr32`, `kernelbase`/`api-ms-win-core-path`, `winspool.drv`, `user32`, `gdi32`,
//! `kernel32`, `shell32`, `ole32`, `icuuc`, and `winusb` gaps surfaced while bringing up
//! additional unmodified strictly permissive Win64 desktop GUI applications on Linux
//! (crossing 50+ live pixel-verified desktop GUI apps):
//! - `fieldcraft.exe` (Apache-2.0, structures, heat, and fluids simulation CAD)
//! - `pdfcraft.exe` (Apache-2.0, PDF viewer and editor)
//! - `figcraft.exe` (Apache-2.0, vector and interface design editor)
//! - `wordcraft.exe` (Apache-2.0, word processor)
//! - `GitHalo.exe` (Apache-2.0, GPUI multi-repo Git client)
//! - `ownoscope.exe` (MIT, USB oscilloscope viewer with FFT and protocol decoder)
//!
//! Zero external crates, zero host hardware/USB/serial/printer escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 / PathCch / CfgMgr32 / WinUSB / Shell / COM / ICU specs.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::{default_os_ext, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER};
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const CO_E_IIDSTRING: i32 = 0x8004_01F3u32 as i32;

// CfgMgr32 CONFIGRET values.
const CR_SUCCESS: u32 = 0;
const CR_INVALID_POINTER: u32 = 3;
const CR_NO_SUCH_DEVNODE: u32 = 13;
const CR_NO_SUCH_VALUE: u32 = 37;
const CR_BUFFER_SMALL: u32 = 26;
const CR_FAILURE: u32 = 19;
const CR_INVALID_DEVNODE: u32 = 5;
const CR_INVALID_DATA: u32 = 31;

// Win32 error codes used by CM_MapCrToWin32Err.
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NOT_FOUND: u32 = 1168;
const ERROR_GEN_FAILURE: u32 = 31;
const ERROR_FILE_NOT_FOUND: u32 = 2;

const KL_NAMELENGTH: usize = 9;
const MAX_PATHCCH_WCHARS: usize = 32768;

static NEXT_SYNTHETIC_SUSPEND_HANDLE: AtomicUsize = AtomicUsize::new(0x0062_0001);
static NEXT_SYNTHETIC_TP_IO: AtomicUsize = AtomicUsize::new(0x0063_0001);
static NEXT_SYNTHETIC_CM_NOTIFY: AtomicUsize = AtomicUsize::new(0x0064_0001);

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
macro_rules! b6_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b6_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- cfgmgr32.dll ----

b6_abi_fn!(pub hle_cm_map_cr_to_win32_err(cr: u32, default_err: u32) -> u32 {
    match cr {
        CR_SUCCESS => 0,
        CR_INVALID_DEVNODE | CR_NO_SUCH_DEVNODE => ERROR_FILE_NOT_FOUND,
        CR_INVALID_POINTER | CR_INVALID_DATA => ERROR_INVALID_PARAMETER,
        CR_BUFFER_SMALL => ERROR_INSUFFICIENT_BUFFER,
        CR_NO_SUCH_VALUE => ERROR_NOT_FOUND,
        CR_FAILURE => ERROR_GEN_FAILURE,
        51 => ERROR_ACCESS_DENIED, // CR_ACCESS_DENIED
        _ => default_err,
    }
});

b6_abi_fn!(pub hle_cm_register_notification(
    p_filter: *const c_void,
    _p_context: *mut c_void,
    _p_callback: *const c_void,
    p_notify_context: *mut usize,
) -> u32 {
    if !is_valid_ptr(p_filter) || !is_valid_mut_ptr(p_notify_context) {
        return CR_INVALID_POINTER;
    }
    let handle = NEXT_SYNTHETIC_CM_NOTIFY.fetch_add(1, Ordering::Relaxed);
    unsafe { ptr::write_unaligned(p_notify_context, handle) };
    // Sandboxed headless run: registration succeeds, no host PnP events delivered.
    CR_SUCCESS
});

b6_abi_fn!(pub hle_cm_unregister_notification(notify_context: usize) -> u32 {
    if notify_context == 0 {
        return CR_INVALID_POINTER;
    }
    CR_SUCCESS
});

b6_abi_fn!(pub hle_cm_get_sibling(
    pdn_dev_inst: *mut u32,
    _dn_dev_inst: u32,
    _ul_flags: u32,
) -> u32 {
    if !is_valid_mut_ptr(pdn_dev_inst) {
        return CR_INVALID_POINTER;
    }
    unsafe { ptr::write_unaligned(pdn_dev_inst, 0) };
    CR_NO_SUCH_DEVNODE
});

b6_abi_fn!(pub hle_cm_get_child(
    pdn_dev_inst: *mut u32,
    _dn_dev_inst: u32,
    _ul_flags: u32,
) -> u32 {
    if !is_valid_mut_ptr(pdn_dev_inst) {
        return CR_INVALID_POINTER;
    }
    unsafe { ptr::write_unaligned(pdn_dev_inst, 0) };
    CR_NO_SUCH_DEVNODE
});

b6_abi_fn!(pub hle_cm_open_dev_node_key(
    _dn_dev_node: u32,
    _sam_desired: u32,
    _ul_hardware_profile: u32,
    _disposition: u32,
    phk_device: *mut usize,
    _ul_flags: u32,
) -> u32 {
    if !is_valid_mut_ptr(phk_device) {
        return CR_INVALID_POINTER;
    }
    unsafe { ptr::write_unaligned(phk_device, 0) };
    CR_NO_SUCH_VALUE
});

// ---- kernel32.dll / kernelbase.dll (PathCch + Threadpool I/O + Comm) ----

fn read_u16_at(base: *const u16, idx: usize) -> u16 {
    unsafe { ptr::read_unaligned(base.add(idx)) }
}

fn eq_ascii_ci_u16(ch: u16, ascii: u8) -> bool {
    ch < 128 && (ch as u8).eq_ignore_ascii_case(&ascii)
}

b6_abi_fn!(pub hle_path_cch_strip_prefix(psz_path: *mut u16, cch_path: usize) -> i32 {
    if !is_valid_mut_ptr(psz_path) || cch_path == 0 || cch_path > MAX_PATHCCH_WCHARS {
        return E_INVALIDARG;
    }
    // Check bounded NUL terminator.
    let mut len = 0usize;
    while len < cch_path && read_u16_at(psz_path, len) != 0 {
        len += 1;
    }
    if len == cch_path {
        return E_INVALIDARG;
    }
    // Check for "\\?\" extended-length prefix.
    let has_ext = len >= 4
        && read_u16_at(psz_path, 0) == b'\\' as u16
        && read_u16_at(psz_path, 1) == b'\\' as u16
        && read_u16_at(psz_path, 2) == b'?' as u16
        && read_u16_at(psz_path, 3) == b'\\' as u16;
    if !has_ext {
        return S_FALSE;
    }
    // Check for "\\?\UNC\" -> replace prefix with "\\".
    let is_unc = len >= 8
        && eq_ascii_ci_u16(read_u16_at(psz_path, 4), b'U')
        && eq_ascii_ci_u16(read_u16_at(psz_path, 5), b'N')
        && eq_ascii_ci_u16(read_u16_at(psz_path, 6), b'C')
        && read_u16_at(psz_path, 7) == b'\\' as u16;
    unsafe {
        if is_unc {
            // Keep leading "\\", copy tail starting at index 8 (including NUL) to index 2.
            let tail_len = len - 8 + 1;
            ptr::copy(psz_path.add(8), psz_path.add(2), tail_len);
        } else {
            // Strip "\\?\" (4 chars), keeping remainder including NUL.
            let tail_len = len - 4 + 1;
            ptr::copy(psz_path.add(4), psz_path, tail_len);
        }
    }
    S_OK
});

b6_abi_fn!(pub hle_try_submit_threadpool_callback(
    pfns: usize,
    pv: usize,
    _pcbe: usize,
) -> i32 {
    if pfns < MIN_VALID_GUEST_PTR {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    type TpSimpleCb = unsafe extern "win64" fn(*mut c_void, *mut c_void);
    #[cfg(not(target_arch = "x86_64"))]
    type TpSimpleCb = unsafe extern "system" fn(*mut c_void, *mut c_void);

    let spawned = std::thread::Builder::new()
        .name("al-tp-simple".into())
        .spawn(move || unsafe {
            let cb: TpSimpleCb = std::mem::transmute(pfns);
            cb(ptr::null_mut(), pv as *mut c_void);
        });
    if spawned.is_ok() {
        1
    } else {
        set_last_error(ERROR_NOT_SUPPORTED);
        0
    }
});

b6_abi_fn!(pub hle_create_threadpool_io(
    fl: usize,
    _pfnio: usize,
    _pv: usize,
    _pcbe: usize,
) -> *mut c_void {
    if fl == 0 || fl == usize::MAX {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    }
    NEXT_SYNTHETIC_TP_IO.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

b6_abi_fn!(pub hle_start_threadpool_io(_pio: *mut c_void) -> () {});
b6_abi_fn!(pub hle_cancel_threadpool_io(_pio: *mut c_void) -> () {});
b6_abi_fn!(pub hle_close_threadpool_io(_pio: *mut c_void) -> () {});

b6_abi_fn!(pub hle_escape_comm_function(_hfile: usize, _dw_func: u32) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_set_comm_break(_hfile: usize) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_clear_comm_break(_hfile: usize) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_purge_comm(_hfile: usize, _dw_flags: u32) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_clear_comm_error(
    _hfile: usize,
    lp_errors: *mut u32,
    lp_stat: *mut [u32; 3],
) -> i32 {
    if is_valid_mut_ptr(lp_errors) {
        unsafe { ptr::write_unaligned(lp_errors, 0) };
    }
    if is_valid_mut_ptr(lp_stat) {
        unsafe { ptr::write_unaligned(lp_stat, [0u32; 3]) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// ---- winspool.drv.dll ----

b6_abi_fn!(pub hle_get_printer_driver_w(
    _h_printer: usize,
    _p_environment: *const u16,
    _level: u32,
    _p_driver_info: *mut u8,
    _cb_buf: u32,
    pcb_needed: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_needed) {
        unsafe { ptr::write_unaligned(pcb_needed, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_get_printer_w(
    _h_printer: usize,
    _level: u32,
    _p_printer: *mut u8,
    _cb_buf: u32,
    pcb_needed: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_needed) {
        unsafe { ptr::write_unaligned(pcb_needed, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// ---- user32.dll ----

b6_abi_fn!(pub hle_find_window_ex_w(
    _hwnd_parent: usize,
    _hwnd_child_after: usize,
    _lpsz_class: *const u16,
    _lpsz_window: *const u16,
) -> usize {
    0
});

b6_abi_fn!(pub hle_show_window_async(hwnd: usize, _n_cmd_show: i32) -> i32 {
    if hwnd == 0 { 0 } else { 1 }
});

b6_abi_fn!(pub hle_register_suspend_resume_notification(
    h_recipient: usize,
    _flags: u32,
) -> *mut c_void {
    if h_recipient == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    NEXT_SYNTHETIC_SUSPEND_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

b6_abi_fn!(pub hle_unregister_suspend_resume_notification(handle: *mut c_void) -> i32 {
    if handle.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        0
    } else {
        1
    }
});

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getkeyboardlayoutnamew
b6_abi_fn!(pub hle_get_keyboard_layout_name_w(pwsz_klid: *mut u16) -> i32 {
    if !is_valid_mut_ptr(pwsz_klid) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(layout) = default_os_ext().godot_user32_final_a_m.standard_layout(0) else {
        set_last_error(ERROR_NOT_FOUND);
        return 0;
    };
    let mut klid = [0u16; KL_NAMELENGTH];
    let mut value = layout;
    for digit in klid[..KL_NAMELENGTH - 1].iter_mut().rev() {
        *digit = u16::from(b"0123456789ABCDEF"[usize::from(value & 0xF)]);
        value >>= 4;
    }
    // SAFETY: The caller provides nine writable UTF-16 units. Copying bytes
    // allows an unaligned guest buffer, which cannot overlap the local array.
    unsafe {
        ptr::copy_nonoverlapping(
            klid.as_ptr().cast::<u8>(),
            pwsz_klid.cast::<u8>(),
            std::mem::size_of_val(&klid),
        )
    };
    1
});

// ---- gdi32.dll ----

b6_abi_fn!(pub hle_add_font_resource_w(_lp_file_name: *const u16) -> i32 {
    0
});

b6_abi_fn!(pub hle_remove_font_resource_w(_lp_file_name: *const u16) -> i32 {
    0
});

b6_abi_fn!(pub hle_get_enh_meta_file_bits(
    _hemf: usize,
    _n_size: u32,
    _lp_data: *mut u8,
) -> u32 {
    0
});

// ---- shell32.dll ----

b6_abi_fn!(pub hle_sh_get_desktop_folder(ppshf: *mut *mut c_void) -> i32 {
    unsafe { super::human_cpp_batch5::create_stub_desktop_folder(ppshf) }
});

// ---- icuuc.dll ----

b6_abi_fn!(pub hle_icu_u_strlen(s: *const u16) -> i32 {
    if !is_valid_ptr(s) {
        return 0;
    }
    let mut len = 0usize;
    while len < 1_048_576 {
        if unsafe { ptr::read_unaligned(s.add(len)) } == 0 {
            break;
        }
        len += 1;
    }
    len.min(i32::MAX as usize) as i32
});

// ---- ole32.dll ----

fn hex_digit_u16(ch: u16) -> Option<u8> {
    if ch > 127 {
        return None;
    }
    match ch as u8 {
        b'0'..=b'9' => Some((ch as u8) - b'0'),
        b'a'..=b'f' => Some((ch as u8) - b'a' + 10),
        b'A'..=b'F' => Some((ch as u8) - b'A' + 10),
        _ => None,
    }
}

fn parse_hex_u8(s: &[u16], idx: usize) -> Option<u8> {
    let hi = hex_digit_u16(*s.get(idx)?)?;
    let lo = hex_digit_u16(*s.get(idx + 1)?)?;
    Some((hi << 4) | lo)
}

fn parse_guid_w(s: &[u16; 38]) -> Option<[u8; 16]> {
    if s[0] != b'{' as u16
        || s[9] != b'-' as u16
        || s[14] != b'-' as u16
        || s[19] != b'-' as u16
        || s[24] != b'-' as u16
        || s[37] != b'}' as u16
    {
        return None;
    }
    let mut out = [0u8; 16];
    // Data1 (little-endian u32)
    out[3] = parse_hex_u8(s, 1)?;
    out[2] = parse_hex_u8(s, 3)?;
    out[1] = parse_hex_u8(s, 5)?;
    out[0] = parse_hex_u8(s, 7)?;
    // Data2 (little-endian u16)
    out[5] = parse_hex_u8(s, 10)?;
    out[4] = parse_hex_u8(s, 12)?;
    // Data3 (little-endian u16)
    out[7] = parse_hex_u8(s, 15)?;
    out[6] = parse_hex_u8(s, 17)?;
    // Data4 (big-endian 8 bytes)
    out[8] = parse_hex_u8(s, 20)?;
    out[9] = parse_hex_u8(s, 22)?;
    out[10] = parse_hex_u8(s, 25)?;
    out[11] = parse_hex_u8(s, 27)?;
    out[12] = parse_hex_u8(s, 29)?;
    out[13] = parse_hex_u8(s, 31)?;
    out[14] = parse_hex_u8(s, 33)?;
    out[15] = parse_hex_u8(s, 35)?;
    Some(out)
}

b6_abi_fn!(pub hle_iid_from_string(lpsz: *const u16, lpiid: *mut [u8; 16]) -> i32 {
    if !is_valid_mut_ptr(lpiid) {
        return E_POINTER;
    }
    if !is_valid_ptr(lpsz) {
        return E_INVALIDARG;
    }
    let mut buf = [0u16; 38];
    for (i, slot) in buf.iter_mut().enumerate() {
        let ch = unsafe { ptr::read_unaligned(lpsz.add(i)) };
        if ch == 0 {
            return CO_E_IIDSTRING;
        }
        *slot = ch;
    }
    if unsafe { ptr::read_unaligned(lpsz.add(38)) } != 0 {
        return CO_E_IIDSTRING;
    }
    match parse_guid_w(&buf) {
        Some(guid) => {
            unsafe { ptr::write_unaligned(lpiid, guid) };
            S_OK
        }
        None => CO_E_IIDSTRING,
    }
});

// ---- winusb.dll (sandboxed: zero host USB hardware access) ----

b6_abi_fn!(pub hle_winusb_initialize(
    _device_handle: usize,
    interface_handle: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(interface_handle) {
        unsafe { ptr::write_unaligned(interface_handle, ptr::null_mut()) };
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b6_abi_fn!(pub hle_winusb_free(_interface_handle: *mut c_void) -> i32 {
    1
});

b6_abi_fn!(pub hle_winusb_get_associated_interface(
    _interface_handle: *mut c_void,
    _associated_interface_index: u8,
    associated_interface_handle: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(associated_interface_handle) {
        unsafe { ptr::write_unaligned(associated_interface_handle, ptr::null_mut()) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_winusb_set_pipe_policy(
    _interface_handle: *mut c_void,
    _pipe_id: u8,
    _policy_type: u32,
    _value_length: u32,
    _value: *const c_void,
) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_winusb_reset_pipe(_interface_handle: *mut c_void, _pipe_id: u8) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_winusb_control_transfer(
    _interface_handle: *mut c_void,
    _setup_packet: u64,
    _buffer: *mut u8,
    _buffer_length: u32,
    length_transferred: *mut u32,
    _overlapped: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(length_transferred) {
        unsafe { ptr::write_unaligned(length_transferred, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_winusb_read_pipe(
    _interface_handle: *mut c_void,
    _pipe_id: u8,
    _buffer: *mut u8,
    _buffer_length: u32,
    length_transferred: *mut u32,
    _overlapped: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(length_transferred) {
        unsafe { ptr::write_unaligned(length_transferred, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b6_abi_fn!(pub hle_winusb_write_pipe(
    _interface_handle: *mut c_void,
    _pipe_id: u8,
    _buffer: *const u8,
    _buffer_length: u32,
    length_transferred: *mut u32,
    _overlapped: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(length_transferred) {
        unsafe { ptr::write_unaligned(length_transferred, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// ---- Dispatch tables ----

/// Classifies exports owned by `gui_apps_batch6`.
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
        // cfgmgr32.dll
        ("cfgmgr32.dll", "CM_MapCrToWin32Err") => hle_cm_map_cr_to_win32_err as *const () as usize,
        ("cfgmgr32.dll", "CM_Register_Notification") => {
            hle_cm_register_notification as *const () as usize
        }
        ("cfgmgr32.dll", "CM_Unregister_Notification") => {
            hle_cm_unregister_notification as *const () as usize
        }
        ("cfgmgr32.dll", "CM_Get_Sibling") => hle_cm_get_sibling as *const () as usize,
        ("cfgmgr32.dll", "CM_Get_Child") => hle_cm_get_child as *const () as usize,
        ("cfgmgr32.dll", "CM_Open_DevNode_Key") => hle_cm_open_dev_node_key as *const () as usize,
        // kernel32.dll / kernelbase.dll / api-ms-win-core-path-l1-1-0.dll
        (
            "kernel32.dll" | "kernelbase.dll" | "api-ms-win-core-path-l1-1-0.dll",
            "PathCchStripPrefix",
        ) => hle_path_cch_strip_prefix as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "TrySubmitThreadpoolCallback") => {
            hle_try_submit_threadpool_callback as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateThreadpoolIo") => {
            hle_create_threadpool_io as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "StartThreadpoolIo") => {
            hle_start_threadpool_io as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CancelThreadpoolIo") => {
            hle_cancel_threadpool_io as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CloseThreadpoolIo") => {
            hle_close_threadpool_io as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "EscapeCommFunction") => {
            hle_escape_comm_function as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetCommBreak") => {
            hle_set_comm_break as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ClearCommBreak") => {
            hle_clear_comm_break as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "PurgeComm") => hle_purge_comm as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "ClearCommError") => {
            hle_clear_comm_error as *const () as usize
        }
        // winspool.drv.dll
        ("winspool.drv.dll", "GetPrinterDriverW") => hle_get_printer_driver_w as *const () as usize,
        ("winspool.drv.dll", "GetPrinterW") => hle_get_printer_w as *const () as usize,
        // user32.dll
        ("user32.dll", "FindWindowExW") => hle_find_window_ex_w as *const () as usize,
        ("user32.dll", "ShowWindowAsync") => hle_show_window_async as *const () as usize,
        ("user32.dll", "RegisterSuspendResumeNotification") => {
            hle_register_suspend_resume_notification as *const () as usize
        }
        ("user32.dll", "UnregisterSuspendResumeNotification") => {
            hle_unregister_suspend_resume_notification as *const () as usize
        }
        ("user32.dll", "GetKeyboardLayoutNameW") => {
            hle_get_keyboard_layout_name_w as *const () as usize
        }
        // gdi32.dll
        ("gdi32.dll", "AddFontResourceW") => hle_add_font_resource_w as *const () as usize,
        ("gdi32.dll", "RemoveFontResourceW") => hle_remove_font_resource_w as *const () as usize,
        ("gdi32.dll", "GetEnhMetaFileBits") => hle_get_enh_meta_file_bits as *const () as usize,
        // shell32.dll
        ("shell32.dll", "SHGetDesktopFolder") => hle_sh_get_desktop_folder as *const () as usize,
        // icuuc.dll
        ("icuuc.dll", "u_strlen") => hle_icu_u_strlen as *const () as usize,
        // ole32.dll
        ("ole32.dll", "IIDFromString") => hle_iid_from_string as *const () as usize,
        // winusb.dll
        ("winusb.dll", "WinUsb_Initialize") => hle_winusb_initialize as *const () as usize,
        ("winusb.dll", "WinUsb_Free") => hle_winusb_free as *const () as usize,
        ("winusb.dll", "WinUsb_GetAssociatedInterface") => {
            hle_winusb_get_associated_interface as *const () as usize
        }
        ("winusb.dll", "WinUsb_SetPipePolicy") => hle_winusb_set_pipe_policy as *const () as usize,
        ("winusb.dll", "WinUsb_ResetPipe") => hle_winusb_reset_pipe as *const () as usize,
        ("winusb.dll", "WinUsb_ControlTransfer") => {
            hle_winusb_control_transfer as *const () as usize
        }
        ("winusb.dll", "WinUsb_ReadPipe") => hle_winusb_read_pipe as *const () as usize,
        ("winusb.dll", "WinUsb_WritePipe") => hle_winusb_write_pipe as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    static TP_RAN: AtomicBool = AtomicBool::new(false);

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn test_tp_cb(_inst: *mut c_void, ctx: *mut c_void) {
        let flag = ctx as *const AtomicBool;
        if !flag.is_null() {
            unsafe { (*flag).store(true, Ordering::SeqCst) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn test_tp_cb(_inst: *mut c_void, ctx: *mut c_void) {
        let flag = ctx as *const AtomicBool;
        if !flag.is_null() {
            unsafe { (*flag).store(true, Ordering::SeqCst) };
        }
    }

    #[test]
    fn batch6_path_cch_and_iid_and_icu_work() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();

        let mut ext: Vec<u16> = "\\\\?\\C:\\data\\a.pdf\0".encode_utf16().collect();
        unsafe {
            assert_eq!(hle_path_cch_strip_prefix(ext.as_mut_ptr(), ext.len()), S_OK);
            let out = String::from_utf16_lossy(&ext[..ext.iter().position(|&c| c == 0).unwrap()]);
            assert_eq!(out, "C:\\data\\a.pdf");

            let mut unc: Vec<u16> = "\\\\?\\UNC\\srv\\share\\f.docx\0".encode_utf16().collect();
            assert_eq!(hle_path_cch_strip_prefix(unc.as_mut_ptr(), unc.len()), S_OK);
            let out_u = String::from_utf16_lossy(&unc[..unc.iter().position(|&c| c == 0).unwrap()]);
            assert_eq!(out_u, "\\\\srv\\share\\f.docx");

            let mut plain: Vec<u16> = "C:\\plain.txt\0".encode_utf16().collect();
            assert_eq!(
                hle_path_cch_strip_prefix(plain.as_mut_ptr(), plain.len()),
                S_FALSE
            );
            assert_eq!(hle_path_cch_strip_prefix(ptr::null_mut(), 8), E_INVALIDARG);
        }

        let iid_str: Vec<u16> = "{00000001-0002-0003-0405-060708090A0B}\0"
            .encode_utf16()
            .collect();
        let mut guid = [0u8; 16];
        unsafe {
            assert_eq!(hle_iid_from_string(iid_str.as_ptr(), &mut guid), S_OK);
            assert_eq!(
                guid,
                [
                    0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x05, 0x06, 0x07, 0x08,
                    0x09, 0x0A, 0x0B
                ]
            );
            let bad: Vec<u16> = "not-a-guid\0".encode_utf16().collect();
            assert_eq!(hle_iid_from_string(bad.as_ptr(), &mut guid), CO_E_IIDSTRING);
            assert_eq!(hle_icu_u_strlen(iid_str.as_ptr()), 38);
            assert_eq!(hle_icu_u_strlen(ptr::null()), 0);
        }
    }

    #[test]
    fn batch6_sandboxed_devices_and_threadpool_contracts() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();

        TP_RAN.store(false, Ordering::SeqCst);
        let mut klid = [0u16; KL_NAMELENGTH];
        let mut dev_inst = 99u32;
        let mut handle = 0usize;
        let mut if_ptr: *mut c_void = 0x20000usize as *mut c_void;
        let mut xfer = 55u32;
        let mut needed = 123u32;
        let mut desktop: *mut c_void = 0x20000usize as *mut c_void;

        unsafe {
            assert_eq!(hle_cm_map_cr_to_win32_err(CR_SUCCESS, 999), 0);
            assert_eq!(
                hle_cm_map_cr_to_win32_err(CR_BUFFER_SMALL, 999),
                ERROR_INSUFFICIENT_BUFFER
            );
            assert_eq!(hle_cm_map_cr_to_win32_err(0xDEAD, 777), 777);

            assert_eq!(hle_cm_get_child(&mut dev_inst, 1, 0), CR_NO_SUCH_DEVNODE);
            assert_eq!(dev_inst, 0);
            assert_eq!(
                hle_cm_register_notification(
                    0x20000usize as *const c_void,
                    ptr::null_mut(),
                    ptr::null(),
                    &mut handle
                ),
                CR_SUCCESS
            );
            assert_ne!(handle, 0);
            assert_eq!(hle_cm_unregister_notification(handle), CR_SUCCESS);

            assert_eq!(hle_get_keyboard_layout_name_w(klid.as_mut_ptr()), 1);
            assert_eq!(String::from_utf16_lossy(&klid[..8]), "00000409");
            assert_eq!(klid[8], 0);

            assert_eq!(
                hle_get_printer_driver_w(1, ptr::null(), 1, ptr::null_mut(), 0, &mut needed),
                0
            );
            assert_eq!(needed, 0);
            assert_eq!(hle_find_window_ex_w(0, 0, ptr::null(), ptr::null()), 0);
            assert_eq!(hle_show_window_async(0x1000, 5), 1);
            assert_eq!(hle_sh_get_desktop_folder(&mut desktop), S_OK);
            assert!(!desktop.is_null());

            assert_eq!(hle_winusb_initialize(1, &mut if_ptr), 0);
            assert!(if_ptr.is_null());
            assert_eq!(hle_winusb_free(ptr::null_mut()), 1);
            assert_eq!(
                hle_winusb_read_pipe(
                    ptr::null_mut(),
                    1,
                    ptr::null_mut(),
                    0,
                    &mut xfer,
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(xfer, 0);

            let tp_io = hle_create_threadpool_io(0x1000, 0, 0, 0);
            assert!(!tp_io.is_null());
            hle_start_threadpool_io(tp_io);
            hle_cancel_threadpool_io(tp_io);
            hle_close_threadpool_io(tp_io);

            assert_eq!(
                hle_try_submit_threadpool_callback(
                    test_tp_cb as *const () as usize,
                    (&TP_RAN as *const AtomicBool) as usize,
                    0
                ),
                1
            );
        }

        for _ in 0..100 {
            if TP_RAN.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(TP_RAN.load(Ordering::SeqCst));
    }
}
