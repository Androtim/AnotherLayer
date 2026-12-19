//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch4`) closing remaining
//! `crypt32`, `ntdll`, `gdi32`, `kernel32`, `user32`, and `cfgmgr32` gaps surfaced
//! while bringing up additional unmodified strictly permissive Win64 desktop GUI
//! applications on Linux (crossing 30+ live pixel-verified desktop GUI apps):
//! - `tabletist.exe` (MIT, native database GUI)
//! - `jsonquery_gui.exe` (MIT, JSON browser and query GUI)
//! - `rhex.exe` (Apache-2.0, hex editor)
//! - `solidcraft.exe` (Apache-2.0, parametric 3D CAD editor)
//!
//! Zero external crates, zero host printer/device/hardware escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 / NTDLL / GDI32 / Crypt32 / CfgMgr32 SDK specs.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::{bcrypt, default_os_ext, gui_apps_ext, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA};
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const CRYPTPROTECTMEMORY_BLOCK_SIZE: usize = 16;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_IO_INCOMPLETE: u32 = 996;
const STATUS_PENDING: usize = 0x0000_0103;
const SP_ERROR: i32 = -1;
const CALG_SHA1: u32 = 0x0000_8004;
const CALG_SHA_256: u32 = 0x0000_800C;

// CfgMgr32 CONFIGRET status codes.
const CR_SUCCESS: u32 = 0;
const CR_INVALID_POINTER: u32 = 3;
const CR_NO_SUCH_DEVNODE: u32 = 13;
const CR_BUFFER_SMALL: u32 = 26;
const CR_NO_SUCH_VALUE: u32 = 37;

// Deterministic sandboxed XOR keystream seed for CryptProtectMemory (16 bytes).
const SANDBOX_MEM_PROTECT_KEY: [u8; 16] = [
    0xA5, 0x3C, 0x91, 0x7E, 0x42, 0xD8, 0x6F, 0x14, 0xB3, 0x5A, 0x8C, 0x27, 0xE1, 0x09, 0x76, 0x4D,
];

fn class_long_store() -> &'static Mutex<HashMap<(usize, i32), usize>> {
    static STORE: OnceLock<Mutex<HashMap<(usize, i32), usize>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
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
macro_rules! b4_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b4_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- crypt32.dll ----

b4_abi_fn!(pub hle_crypt_protect_memory(
    p_data_in: *mut u8,
    cb_data_in: u32,
    _dw_flags: u32,
) -> i32 {
    let len = cb_data_in as usize;
    if !is_valid_mut_ptr(p_data_in) || len % CRYPTPROTECTMEMORY_BLOCK_SIZE != 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Symmetric sandboxed transform with no host credential/DPAPI escape.
    for i in 0..len {
        let byte_ptr = unsafe { p_data_in.add(i) };
        let val = unsafe { ptr::read_unaligned(byte_ptr) };
        let k = SANDBOX_MEM_PROTECT_KEY[i & 15] ^ ((i >> 4) as u8).wrapping_mul(0x1D);
        unsafe { ptr::write_unaligned(byte_ptr, val ^ k) };
    }
    set_last_error(0);
    1
});

b4_abi_fn!(pub hle_crypt_hash_certificate(
    _h_crypt_prov: usize,
    algid: u32,
    _dw_flags: u32,
    pb_encoded: *const u8,
    cb_encoded: u32,
    pb_computed_hash: *mut u8,
    pcb_computed_hash: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pcb_computed_hash) || (cb_encoded > 0 && !is_valid_ptr(pb_encoded)) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let effective_alg = if algid == 0 { CALG_SHA1 } else { algid };
    let data = if cb_encoded == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(pb_encoded, cb_encoded as usize) }
    };
    let digest: Vec<u8> = match effective_alg {
        CALG_SHA1 => {
            let mut h = bcrypt::Sha1::new();
            h.update(data);
            h.finalize().to_vec()
        }
        CALG_SHA_256 => {
            let mut h = bcrypt::Sha256::new();
            h.update(data);
            h.finalize().to_vec()
        }
        _ => {
            set_last_error(ERROR_NOT_SUPPORTED);
            return 0;
        }
    };
    let cap = unsafe { ptr::read_unaligned(pcb_computed_hash) } as usize;
    unsafe { ptr::write_unaligned(pcb_computed_hash, digest.len() as u32) };
    if pb_computed_hash.is_null() {
        set_last_error(0);
        return 1;
    }
    if !is_valid_mut_ptr(pb_computed_hash) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cap < digest.len() {
        set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(digest.as_ptr(), pb_computed_hash, digest.len()) };
    set_last_error(0);
    1
});

// ---- ucrtbase.dll math helpers ----

b4_abi_fn!(pub hle_ucrt_nan(_tagp: *const u8) -> f64 {
    f64::NAN
});

b4_abi_fn!(pub hle_ucrt_remquo(x: f64, y: f64, quo: *mut i32) -> f64 {
    if y == 0.0 || x.is_nan() || y.is_nan() || x.is_infinite() {
        if is_valid_mut_ptr(quo) {
            unsafe { ptr::write_unaligned(quo, 0) };
        }
        return f64::NAN;
    }
    if y.is_infinite() {
        if is_valid_mut_ptr(quo) {
            unsafe { ptr::write_unaligned(quo, 0) };
        }
        return x;
    }
    let q = (x / y).round_ties_even();
    let rem = x - q * y;
    let q_mod = (q.abs().rem_euclid(8.0)) as i32;
    let q_signed = if (x.is_sign_negative()) ^ (y.is_sign_negative()) {
        -q_mod
    } else {
        q_mod
    };
    if is_valid_mut_ptr(quo) {
        unsafe { ptr::write_unaligned(quo, q_signed) };
    }
    rem
});

// ---- ntdll.dll math exports (re-exported by MinGW/Rust UCRT glue) ----

b4_abi_fn!(pub hle_ntdll_atan(x: f64) -> f64 { x.atan() });
b4_abi_fn!(pub hle_ntdll_ceil(x: f64) -> f64 { x.ceil() });
b4_abi_fn!(pub hle_ntdll_cos(x: f64) -> f64 { x.cos() });
b4_abi_fn!(pub hle_ntdll_floor(x: f64) -> f64 { x.floor() });
b4_abi_fn!(pub hle_ntdll_pow(x: f64, y: f64) -> f64 { x.powf(y) });
b4_abi_fn!(pub hle_ntdll_sin(x: f64) -> f64 { x.sin() });
b4_abi_fn!(pub hle_ntdll_tan(x: f64) -> f64 { x.tan() });

// ---- gdi32.dll ----

b4_abi_fn!(pub hle_text_out_w(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    lp_string: *const u16,
    c: i32,
) -> i32 {
    if c < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { gui_apps_ext::hle_ext_text_out_w(hdc, x, y, 0, ptr::null(), lp_string, c as u32, ptr::null()) }
});

b4_abi_fn!(pub hle_enum_font_families_ex_w(
    hdc: *mut c_void,
    _lp_logfont: *const c_void,
    _lp_proc: *const c_void,
    _l_param: isize,
    _dw_flags: u32,
) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    1
});

b4_abi_fn!(pub hle_start_doc_w(_hdc: *mut c_void, _lpdi: *const c_void) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    SP_ERROR
});

b4_abi_fn!(pub hle_end_doc(_hdc: *mut c_void) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    SP_ERROR
});

b4_abi_fn!(pub hle_abort_doc(hdc: *mut c_void) -> i32 {
    if hdc.is_null() {
        return SP_ERROR;
    }
    1
});

b4_abi_fn!(pub hle_start_page(_hdc: *mut c_void) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    SP_ERROR
});

b4_abi_fn!(pub hle_end_page(_hdc: *mut c_void) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    SP_ERROR
});

// ---- kernel32.dll ----

/// Minimal Win64 `OVERLAPPED` header prefix (first two `ULONG_PTR` fields).
#[repr(C)]
pub struct OverlappedPrefix {
    internal: usize,
    internal_high: usize,
}

b4_abi_fn!(pub hle_get_overlapped_result_ex(
    _h_file: *mut c_void,
    lp_overlapped: *const OverlappedPrefix,
    lp_number_of_bytes_transferred: *mut u32,
    _dw_milliseconds: u32,
    _b_alertable: i32,
) -> i32 {
    if !is_valid_ptr(lp_overlapped) || !is_valid_mut_ptr(lp_number_of_bytes_transferred) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ov = unsafe { ptr::read_unaligned(lp_overlapped) };
    if ov.internal == STATUS_PENDING {
        set_last_error(ERROR_IO_INCOMPLETE);
        return 0;
    }
    unsafe { ptr::write_unaligned(lp_number_of_bytes_transferred, ov.internal_high as u32) };
    if ov.internal != 0 {
        set_last_error(ov.internal as u32);
        return 0;
    }
    set_last_error(0);
    1
});

// ---- user32.dll ----

b4_abi_fn!(pub hle_get_current_input_message_source(
    input_message_source: *mut [u32; 2],
) -> i32 {
    if !is_valid_mut_ptr(input_message_source) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // IMDT_UNAVAILABLE (0), IMO_UNAVAILABLE (0).
    unsafe { ptr::write_unaligned(input_message_source, [0, 0]) };
    1
});

b4_abi_fn!(pub hle_set_class_long_ptr_w(
    hwnd: usize,
    n_index: i32,
    dw_new_long: isize,
) -> usize {
    if hwnd == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut map = class_long_store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prev = map.insert((hwnd, n_index), dw_new_long as usize).unwrap_or(0);
    set_last_error(0);
    prev
});

// ---- cfgmgr32.dll ----

b4_abi_fn!(pub hle_cm_locate_dev_node_w(
    _pdn_dev_inst: *mut u32,
    _p_device_id: *const u16,
    _ul_flags: u32,
) -> u32 {
    CR_NO_SUCH_DEVNODE
});

b4_abi_fn!(pub hle_cm_get_device_interface_list_size_w(
    pul_len: *mut u32,
    _interface_class_guid: *const c_void,
    _p_device_id: *const u16,
    _ul_flags: u32,
) -> u32 {
    if !is_valid_mut_ptr(pul_len) {
        return CR_INVALID_POINTER;
    }
    // Empty double-NUL-terminated WCHAR list has length 1.
    unsafe { ptr::write_unaligned(pul_len, 1) };
    CR_SUCCESS
});

b4_abi_fn!(pub hle_cm_get_device_interface_list_w(
    _interface_class_guid: *const c_void,
    _p_device_id: *const u16,
    buffer: *mut u16,
    buffer_len: u32,
    _ul_flags: u32,
) -> u32 {
    if !is_valid_mut_ptr(buffer) {
        return CR_INVALID_POINTER;
    }
    if buffer_len == 0 {
        return CR_BUFFER_SMALL;
    }
    unsafe { ptr::write_unaligned(buffer, 0u16) };
    CR_SUCCESS
});

b4_abi_fn!(pub hle_cm_get_device_interface_property_w(
    _psz_device_interface: *const u16,
    _property_key: *const c_void,
    _property_type: *mut u32,
    _property_buffer: *mut u8,
    property_buffer_size: *mut u32,
    _ul_flags: u32,
) -> u32 {
    if is_valid_mut_ptr(property_buffer_size) {
        unsafe { ptr::write_unaligned(property_buffer_size, 0) };
    }
    CR_NO_SUCH_VALUE
});

b4_abi_fn!(pub hle_cm_get_dev_node_property_w(
    _dn_dev_inst: u32,
    _property_key: *const c_void,
    _property_type: *mut u32,
    _property_buffer: *mut u8,
    property_buffer_size: *mut u32,
    _ul_flags: u32,
) -> u32 {
    if is_valid_mut_ptr(property_buffer_size) {
        unsafe { ptr::write_unaligned(property_buffer_size, 0) };
    }
    CR_NO_SUCH_VALUE
});

// ---- Dispatch tables ----

/// Classifies exports owned by `gui_apps_batch4`.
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
        ("crypt32.dll", "CryptProtectMemory") => hle_crypt_protect_memory as *const () as usize,
        ("crypt32.dll", "CryptHashCertificate") => hle_crypt_hash_certificate as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "nan") => hle_ucrt_nan as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "remquo") => hle_ucrt_remquo as *const () as usize,
        ("ntdll.dll", "atan") => hle_ntdll_atan as *const () as usize,
        ("ntdll.dll", "ceil") => hle_ntdll_ceil as *const () as usize,
        ("ntdll.dll", "cos") => hle_ntdll_cos as *const () as usize,
        ("ntdll.dll", "floor") => hle_ntdll_floor as *const () as usize,
        ("ntdll.dll", "pow") => hle_ntdll_pow as *const () as usize,
        ("ntdll.dll", "sin") => hle_ntdll_sin as *const () as usize,
        ("ntdll.dll", "tan") => hle_ntdll_tan as *const () as usize,
        ("gdi32.dll", "TextOutW") => hle_text_out_w as *const () as usize,
        ("gdi32.dll", "EnumFontFamiliesExW") => hle_enum_font_families_ex_w as *const () as usize,
        ("gdi32.dll", "StartDocW") => hle_start_doc_w as *const () as usize,
        ("gdi32.dll", "EndDoc") => hle_end_doc as *const () as usize,
        ("gdi32.dll", "AbortDoc") => hle_abort_doc as *const () as usize,
        ("gdi32.dll", "StartPage") => hle_start_page as *const () as usize,
        ("gdi32.dll", "EndPage") => hle_end_page as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetOverlappedResultEx") => {
            hle_get_overlapped_result_ex as *const () as usize
        }
        ("user32.dll", "GetCurrentInputMessageSource") => {
            hle_get_current_input_message_source as *const () as usize
        }
        ("user32.dll", "SetClassLongPtrW") => hle_set_class_long_ptr_w as *const () as usize,
        ("cfgmgr32.dll", "CM_Locate_DevNodeW") => hle_cm_locate_dev_node_w as *const () as usize,
        ("cfgmgr32.dll", "CM_Get_Device_Interface_List_SizeW") => {
            hle_cm_get_device_interface_list_size_w as *const () as usize
        }
        ("cfgmgr32.dll", "CM_Get_Device_Interface_ListW") => {
            hle_cm_get_device_interface_list_w as *const () as usize
        }
        ("cfgmgr32.dll", "CM_Get_Device_Interface_PropertyW") => {
            hle_cm_get_device_interface_property_w as *const () as usize
        }
        ("cfgmgr32.dll", "CM_Get_DevNode_PropertyW") => {
            hle_cm_get_dev_node_property_w as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch4_crypt_protect_memory_validates_block_size_and_transforms() {
        let mut bad = [0u8; 15];
        unsafe {
            assert_eq!(hle_crypt_protect_memory(bad.as_mut_ptr(), 15, 0), 0);
        }
        let orig = *b"0123456789ABCDEF";
        let mut buf = orig;
        unsafe {
            assert_eq!(hle_crypt_protect_memory(buf.as_mut_ptr(), 16, 0), 1);
            assert_ne!(buf, orig);
            // Symmetric sandbox transform restores bytes on second pass.
            assert_eq!(hle_crypt_protect_memory(buf.as_mut_ptr(), 16, 0), 1);
            assert_eq!(buf, orig);
        }
    }

    #[test]
    fn batch4_ntdll_math_exports_match_ieee754() {
        unsafe {
            assert!((hle_ntdll_atan(1.0) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
            assert_eq!(hle_ntdll_ceil(1.2), 2.0);
            assert_eq!(hle_ntdll_floor(1.8), 1.0);
            assert!((hle_ntdll_cos(0.0) - 1.0).abs() < 1e-12);
            assert!((hle_ntdll_sin(0.0) - 0.0).abs() < 1e-12);
            assert!((hle_ntdll_tan(0.0) - 0.0).abs() < 1e-12);
            assert_eq!(hle_ntdll_pow(2.0, 10.0), 1024.0);
        }
    }

    #[test]
    fn batch4_gdi_print_and_text_helpers_stay_sandboxed() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let hdc = 0x20000usize as *mut c_void;
        let text: Vec<u16> = "AB".encode_utf16().collect();
        unsafe {
            assert_eq!(hle_text_out_w(hdc, 0, 0, text.as_ptr(), 2), 1);
            assert_eq!(hle_text_out_w(hdc, 0, 0, text.as_ptr(), -1), 0);
            assert_eq!(
                hle_enum_font_families_ex_w(hdc, ptr::null(), ptr::null(), 0, 0),
                1
            );
            assert_eq!(hle_start_doc_w(hdc, ptr::null()), SP_ERROR);
            assert_eq!(hle_start_page(hdc), SP_ERROR);
            assert_eq!(hle_end_page(hdc), SP_ERROR);
            assert_eq!(hle_end_doc(hdc), SP_ERROR);
            assert_eq!(hle_abort_doc(hdc), 1);
        }
    }

    #[test]
    fn batch4_overlapped_user32_and_cfgmgr32_contracts() {
        let ov_done = OverlappedPrefix {
            internal: 0,
            internal_high: 42,
        };
        let ov_pending = OverlappedPrefix {
            internal: STATUS_PENDING,
            internal_high: 0,
        };
        let mut bytes = 0u32;
        let mut ims = [9u32, 9u32];
        let mut len = 0u32;
        let mut ch = 7u16;
        let mut prop_sz = 99u32;
        unsafe {
            assert_eq!(
                hle_get_overlapped_result_ex(ptr::null_mut(), &ov_done, &mut bytes, 0, 0),
                1
            );
            assert_eq!(bytes, 42);
            assert_eq!(
                hle_get_overlapped_result_ex(ptr::null_mut(), &ov_pending, &mut bytes, 0, 0),
                0
            );
            assert_eq!(hle_get_current_input_message_source(&mut ims), 1);
            assert_eq!(ims, [0, 0]);
            let prev = hle_set_class_long_ptr_w(0x1001_2000, -10, 0x55AA);
            let cur = hle_set_class_long_ptr_w(0x1001_2000, -10, prev as isize);
            assert_eq!(cur, 0x55AA);
            assert_eq!(
                hle_cm_get_device_interface_list_size_w(&mut len, ptr::null(), ptr::null(), 0),
                CR_SUCCESS
            );
            assert_eq!(len, 1);
            assert_eq!(
                hle_cm_get_device_interface_list_w(ptr::null(), ptr::null(), &mut ch, 1, 0),
                CR_SUCCESS
            );
            assert_eq!(ch, 0);
            assert_eq!(
                hle_cm_locate_dev_node_w(ptr::null_mut(), ptr::null(), 0),
                CR_NO_SUCH_DEVNODE
            );
            assert_eq!(
                hle_cm_get_device_interface_property_w(
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut prop_sz,
                    0
                ),
                CR_NO_SUCH_VALUE
            );
            assert_eq!(prop_sz, 0);
            prop_sz = 55;
            assert_eq!(
                hle_cm_get_dev_node_property_w(
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut prop_sz,
                    0
                ),
                CR_NO_SUCH_VALUE
            );
            assert_eq!(prop_sz, 0);
        }
    }

    #[test]
    fn batch4_crypt_hash_certificate_and_ucrt_math() {
        let msg = b"abc";
        let mut out_len = 0u32;
        let mut out = [0u8; 32];
        unsafe {
            assert_eq!(
                hle_crypt_hash_certificate(
                    0,
                    CALG_SHA_256,
                    0,
                    msg.as_ptr(),
                    msg.len() as u32,
                    ptr::null_mut(),
                    &mut out_len
                ),
                1
            );
            assert_eq!(out_len, 32);
            assert_eq!(
                hle_crypt_hash_certificate(
                    0,
                    CALG_SHA_256,
                    0,
                    msg.as_ptr(),
                    msg.len() as u32,
                    out.as_mut_ptr(),
                    &mut out_len
                ),
                1
            );
            assert_eq!(out[..4], [0xBA, 0x78, 0x16, 0xBF]);
            assert!(hle_ucrt_nan(ptr::null()).is_nan());
            let mut q = 0i32;
            let r = hle_ucrt_remquo(10.0, 3.0, &mut q);
            assert!((r - 1.0).abs() < 1e-12);
            assert_eq!(q, 3);
        }
    }
}
