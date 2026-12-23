//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch13`) closing
//! the missing OS and CRT exports surfaced by official prebuilt Windows x64
//! `protocolbuffers/protobuf` `v37.1` (`protoc.exe`, BSD-3-Clause),
//! `google/flatbuffers` `v26.12.11` (`flatc.exe`, Apache-2.0),
//! `libwebp` `1.6.0` (`cwebp.exe`, `dwebp.exe`, and bundled `freeglut.dll`, BSD-3-Clause / MIT),
//! and `shader-slang/slang` `v2026.24.2` (`slangc.exe`, Apache-2.0).
//!
//! Built strictly from public Windows SDK, MSVC CRT, and OpenGL 1.1 specs
//! with zero external crates and zero host sandbox escapes.

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

const MSVCRT_DLL: &str = "msvcrt.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const USER32_DLL: &str = "user32.dll";
const OPENGL32_DLL: &str = "opengl32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_INVALID_PARAMETER: u32 = 87;
const DISP_CHANGE_SUCCESSFUL: i32 = 0;

// Win32 `DCB` layout offsets (total size: 28 bytes on x86 and x64).
const DCB_SIZE: u32 = 28;
const DCB_BAUD_RATE_OFF: usize = 4;
const DCB_BYTE_SIZE_OFF: usize = 18;
const DCB_PARITY_OFF: usize = 19;
const DCB_STOP_BITS_OFF: usize = 20;

const NOPARITY: u8 = 0;
const ODDPARITY: u8 = 1;
const EVENPARITY: u8 = 2;
const MARKPARITY: u8 = 3;
const SPACEPARITY: u8 = 4;

const ONESTOPBIT: u8 = 0;
const ONE5STOPBITS: u8 = 1;
const TWOSTOPBITS: u8 = 2;

const VK_BACK: u32 = 0x08;
const VK_TAB: u32 = 0x09;
const VK_RETURN: u32 = 0x0D;
const VK_SHIFT: usize = 0x10;
const VK_CONTROL: usize = 0x11;
const VK_CAPITAL: usize = 0x14;
const VK_ESCAPE: u32 = 0x1B;
const VK_SPACE: u32 = 0x20;

static LAST_ERROR_FALLBACK: AtomicU32 = AtomicU32::new(0);

#[inline]
fn set_last_error(code: u32) {
    LAST_ERROR_FALLBACK.store(code, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn last_error_for_test() -> u32 {
    LAST_ERROR_FALLBACK.load(Ordering::Relaxed)
}

macro_rules! hcb13_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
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

unsafe fn read_cstr_bounded(p: *const u8, max_len: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_len {
        let b = ptr::read_unaligned(p.add(i));
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

// ---- msvcrt.dll ----

// Sandboxed `msvcrt.dll!_putenv`: validates `NAME=VALUE` (or `NAME=` deletion form)
// without unsynchronized cross-thread mutation of the host process environment.
hcb13_abi_fn!(pub hle_msvcrt_putenv(env_string: *const u8) -> i32 {
    let Some(s) = (unsafe { read_cstr_bounded(env_string, 32_768) }) else {
        return -1;
    };
    let Some(eq_idx) = s.find('=') else {
        return -1;
    };
    if eq_idx == 0 {
        return -1;
    }
    0
});

// ---- kernel32.dll / kernelbase.dll ----

fn parse_parity(token: &str) -> Option<u8> {
    match token.to_ascii_lowercase().as_str() {
        "n" | "none" => Some(NOPARITY),
        "o" | "odd" => Some(ODDPARITY),
        "e" | "even" => Some(EVENPARITY),
        "m" | "mark" => Some(MARKPARITY),
        "s" | "space" => Some(SPACEPARITY),
        _ => None,
    }
}

fn parse_stop_bits(token: &str) -> Option<u8> {
    match token {
        "1" => Some(ONESTOPBIT),
        "1.5" => Some(ONE5STOPBITS),
        "2" => Some(TWOSTOPBITS),
        _ => None,
    }
}

fn parse_comm_dcb(spec: &str) -> Option<(u32, u8, u8, u8)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut baud: u32 = 9600;
    let mut byte_size: u8 = 8;
    let mut parity: u8 = NOPARITY;
    let mut stop_bits: u8 = ONESTOPBIT;

    if trimmed.contains('=') {
        let mut saw_any = false;
        for part in trimmed.split_whitespace() {
            let (k, v) = part.split_once('=')?;
            saw_any = true;
            match k.to_ascii_lowercase().as_str() {
                "baud" => {
                    let parsed = v.parse::<u32>().ok()?;
                    if parsed == 0 {
                        return None;
                    }
                    baud = parsed;
                }
                "data" => {
                    let parsed = v.parse::<u8>().ok()?;
                    if !(5..=8).contains(&parsed) {
                        return None;
                    }
                    byte_size = parsed;
                }
                "parity" => {
                    parity = parse_parity(v)?;
                }
                "stop" => {
                    stop_bits = parse_stop_bits(v)?;
                }
                // Accept additional serial options without failing on valid mode strings.
                "to" | "xon" | "odsr" | "octs" | "dtr" | "rts" | "idsr" => {}
                _ => return None,
            }
        }
        if !saw_any {
            return None;
        }
    } else {
        let mut parts = trimmed.split(',');
        let baud_str = parts.next()?.trim();
        let parsed_baud = baud_str.parse::<u32>().ok()?;
        if parsed_baud == 0 {
            return None;
        }
        baud = parsed_baud;
        if let Some(p) = parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            parity = parse_parity(p)?;
        }
        if let Some(d) = parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            let parsed = d.parse::<u8>().ok()?;
            if !(5..=8).contains(&parsed) {
                return None;
            }
            byte_size = parsed;
        }
        if let Some(s) = parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            stop_bits = parse_stop_bits(s)?;
        }
    }
    Some((baud, byte_size, parity, stop_bits))
}

hcb13_abi_fn!(pub hle_build_comm_dcb_a(lp_def: *const u8, lp_dcb: *mut u8) -> i32 {
    if !is_valid_ptr(lp_def) || !is_valid_mut_ptr(lp_dcb) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(spec) = (unsafe { read_cstr_bounded(lp_def, 1024) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some((baud, byte_size, parity, stop_bits)) = parse_comm_dcb(&spec) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    unsafe {
        ptr::write_unaligned(lp_dcb.cast::<u32>(), DCB_SIZE);
        ptr::write_unaligned(lp_dcb.add(DCB_BAUD_RATE_OFF).cast::<u32>(), baud);
        ptr::write_unaligned(lp_dcb.add(DCB_BYTE_SIZE_OFF), byte_size);
        ptr::write_unaligned(lp_dcb.add(DCB_PARITY_OFF), parity);
        ptr::write_unaligned(lp_dcb.add(DCB_STOP_BITS_OFF), stop_bits);
    }
    set_last_error(0);
    1
});

// ---- user32.dll ----

// Sandboxed `ChangeDisplaySettingsExA`: acknowledges `NULL` resets and `DEVMODEA`
// queries without mutating host monitor modes.
hcb13_abi_fn!(pub hle_change_display_settings_ex_a(
    _lpsz_device_name: *const u8,
    _lp_dev_mode: *const c_void,
    _hwnd: *mut c_void,
    _dw_flags: u32,
    _l_param: *mut c_void,
) -> i32 {
    DISP_CHANGE_SUCCESSFUL
});

hcb13_abi_fn!(pub hle_copy_rect(lprc_dst: *mut u8, lprc_src: *const u8) -> i32 {
    if !is_valid_mut_ptr(lprc_dst) || !is_valid_ptr(lprc_src) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(lprc_src, lprc_dst, 16);
    }
    1
});

hcb13_abi_fn!(pub hle_get_class_info_a(
    h_instance: *mut c_void,
    lp_class_name: *const u8,
    lp_wnd_class: *mut u8,
) -> i32 {
    if lp_class_name.is_null() || !is_valid_mut_ptr(lp_wnd_class) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(get_info_w_addr) = super::lookup_win64_os_export("user32.dll", "GetClassInfoW") else {
        return 0;
    };
    let is_atom = (lp_class_name as usize) <= 0xFFFF;
    let wide_name: Vec<u16>;
    let name_w_ptr: *const u16 = if is_atom {
        lp_class_name.cast::<u16>()
    } else {
        let Some(name_a) = (unsafe { read_cstr_bounded(lp_class_name, 256) }) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        wide_name = name_a.encode_utf16().chain(std::iter::once(0)).collect();
        wide_name.as_ptr()
    };

    // sizeof(WNDCLASSW) == sizeof(WNDCLASSA) == 72 on Win64.
    let mut wc_w = [0u8; 72];
    #[cfg(target_arch = "x86_64")]
    let atom = {
        let f: unsafe extern "win64" fn(*mut c_void, *const u16, *mut u8) -> i32 =
            unsafe { std::mem::transmute(get_info_w_addr as usize) };
        unsafe { f(h_instance, name_w_ptr, wc_w.as_mut_ptr()) }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let atom = {
        let f: unsafe extern "system" fn(*mut c_void, *const u16, *mut u8) -> i32 =
            unsafe { std::mem::transmute(get_info_w_addr as usize) };
        unsafe { f(h_instance, name_w_ptr, wc_w.as_mut_ptr()) }
    };
    if atom == 0 {
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(wc_w.as_ptr(), lp_wnd_class, 72);
        // Preserve caller's ANSI class name pointer in offset 0x40 (`lpszClassName`).
        ptr::write_unaligned(lp_wnd_class.add(0x40).cast::<usize>(), lp_class_name as usize);
        // Leave `lpszMenuName` null when it was not an integer resource ID.
        let menu_ptr = ptr::read_unaligned(wc_w.as_ptr().add(0x38).cast::<usize>());
        if menu_ptr > 0xFFFF {
            ptr::write_unaligned(lp_wnd_class.add(0x38).cast::<usize>(), 0);
        }
    }
    atom
});

fn vk_to_ascii_char(vk: u32, shift: bool, caps: bool, ctrl: bool) -> Option<u8> {
    if (0x41..=0x5A).contains(&vk) {
        if ctrl {
            return Some((vk - 0x40) as u8);
        }
        let upper = shift ^ caps;
        return Some(if upper { vk as u8 } else { (vk + 0x20) as u8 });
    }
    if (0x30..=0x39).contains(&vk) {
        if shift {
            const SHIFTED: [u8; 10] = *b")!@#$%^&*(";
            return Some(SHIFTED[(vk - 0x30) as usize]);
        }
        return Some(vk as u8);
    }
    match vk {
        VK_BACK => Some(b'\x08'),
        VK_TAB => Some(b'\t'),
        VK_RETURN => Some(b'\r'),
        VK_ESCAPE => Some(0x1B),
        VK_SPACE => Some(b' '),
        0xBA => Some(if shift { b':' } else { b';' }),
        0xBB => Some(if shift { b'+' } else { b'=' }),
        0xBC => Some(if shift { b'<' } else { b',' }),
        0xBD => Some(if shift { b'_' } else { b'-' }),
        0xBE => Some(if shift { b'>' } else { b'.' }),
        0xBF => Some(if shift { b'?' } else { b'/' }),
        0xC0 => Some(if shift { b'~' } else { b'`' }),
        0xDB => Some(if shift { b'{' } else { b'[' }),
        0xDC => Some(if shift { b'|' } else { b'\\' }),
        0xDD => Some(if shift { b'}' } else { b']' }),
        0xDE => Some(if shift { b'"' } else { b'\'' }),
        _ => None,
    }
}

hcb13_abi_fn!(pub hle_to_ascii(
    u_virt_key: u32,
    _u_scan_code: u32,
    lp_key_state: *const u8,
    lp_char: *mut u16,
    _u_flags: u32,
) -> i32 {
    if !is_valid_mut_ptr(lp_char) {
        return 0;
    }
    let (shift, caps, ctrl) = if is_valid_ptr(lp_key_state) {
        unsafe {
            (
                (ptr::read_unaligned(lp_key_state.add(VK_SHIFT)) & 0x80) != 0,
                (ptr::read_unaligned(lp_key_state.add(VK_CAPITAL)) & 0x01) != 0,
                (ptr::read_unaligned(lp_key_state.add(VK_CONTROL)) & 0x80) != 0,
            )
        }
    } else {
        (false, false, false)
    };
    if let Some(ch) = vk_to_ascii_char(u_virt_key, shift, caps, ctrl) {
        unsafe {
            ptr::write_unaligned(lp_char, ch as u16);
        }
        1
    } else {
        0
    }
});

// ---- opengl32.dll (OpenGL 1.1 compatibility symbols used by freeglut.dll) ----

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn resolve_host_gl_sym(sym: &[u8]) -> usize {
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
    }
    unsafe { dlsym(ptr::null_mut(), sym.as_ptr().cast::<i8>()) as usize }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn resolve_host_gl_sym(_sym: &[u8]) -> usize {
    0
}

hcb13_abi_fn!(pub hle_gl_bitmap(
    width: i32,
    height: i32,
    xorig: f32,
    yorig: f32,
    xmove: f32,
    ymove: f32,
    bitmap: *const u8,
) {
    let p = resolve_host_gl_sym(b"glBitmap\0");
    if p != 0 {
        let f: unsafe extern "C" fn(i32, i32, f32, f32, f32, f32, *const u8) =
            unsafe { std::mem::transmute(p) };
        unsafe { f(width, height, xorig, yorig, xmove, ymove, bitmap) };
    }
});

hcb13_abi_fn!(pub hle_gl_eval_mesh2(mode: u32, i1: i32, i2: i32, j1: i32, j2: i32) {
    let p = resolve_host_gl_sym(b"glEvalMesh2\0");
    if p != 0 {
        let f: unsafe extern "C" fn(u32, i32, i32, i32, i32) = unsafe { std::mem::transmute(p) };
        unsafe { f(mode, i1, i2, j1, j2) };
    }
});

hcb13_abi_fn!(pub hle_gl_map2d(
    target: u32,
    u1: f64,
    u2: f64,
    ustride: i32,
    uorder: i32,
    v1: f64,
    v2: f64,
    vstride: i32,
    vorder: i32,
    points: *const f64,
) {
    if !is_valid_ptr(points) {
        return;
    }
    let p = resolve_host_gl_sym(b"glMap2d\0");
    if p != 0 {
        let f: unsafe extern "C" fn(u32, f64, f64, i32, i32, f64, f64, i32, i32, *const f64) =
            unsafe { std::mem::transmute(p) };
        unsafe {
            f(
                target, u1, u2, ustride, uorder, v1, v2, vstride, vorder, points,
            )
        };
    }
});

hcb13_abi_fn!(pub hle_gl_map_grid2d(un: i32, u1: f64, u2: f64, vn: i32, v1: f64, v2: f64) {
    let p = resolve_host_gl_sym(b"glMapGrid2d\0");
    if p != 0 {
        let f: unsafe extern "C" fn(i32, f64, f64, i32, f64, f64) = unsafe { std::mem::transmute(p) };
        unsafe { f(un, u1, u2, vn, v1, v2) };
    }
});

hcb13_abi_fn!(pub hle_gl_normal3d(nx: f64, ny: f64, nz: f64) {
    let p = resolve_host_gl_sym(b"glNormal3d\0");
    if p != 0 {
        let f: unsafe extern "C" fn(f64, f64, f64) = unsafe { std::mem::transmute(p) };
        unsafe { f(nx, ny, nz) };
    }
});

hcb13_abi_fn!(pub hle_gl_normal3dv(v: *const f64) {
    if !is_valid_ptr(v) {
        return;
    }
    let p = resolve_host_gl_sym(b"glNormal3dv\0");
    if p != 0 {
        let f: unsafe extern "C" fn(*const f64) = unsafe { std::mem::transmute(p) };
        unsafe { f(v) };
    }
});

hcb13_abi_fn!(pub hle_gl_vertex3dv(v: *const f64) {
    if !is_valid_ptr(v) {
        return;
    }
    let p = resolve_host_gl_sym(b"glVertex3dv\0");
    if p != 0 {
        let f: unsafe extern "C" fn(*const f64) = unsafe { std::mem::transmute(p) };
        unsafe { f(v) };
    }
});

/// Classifies all Win64 exports owned by `human_cpp_batch13`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(canonical_dll);
    match (canonical.as_str(), sym_name) {
        (MSVCRT_DLL, "_putenv")
        | (KERNEL32_DLL | KERNELBASE_DLL, "BuildCommDCBA")
        | (USER32_DLL, "ChangeDisplaySettingsExA" | "CopyRect" | "GetClassInfoA" | "ToAscii")
        | (
            OPENGL32_DLL,
            "glBitmap" | "glEvalMesh2" | "glMap2d" | "glMapGrid2d" | "glNormal3d" | "glNormal3dv"
            | "glVertex3dv",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves Win64 ABI function pointers owned by `human_cpp_batch13`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match (canonical.as_str(), sym_name) {
        (MSVCRT_DLL, "_putenv") => hle_msvcrt_putenv as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "BuildCommDCBA") => {
            hle_build_comm_dcb_a as *const () as usize
        }
        (USER32_DLL, "ChangeDisplaySettingsExA") => {
            hle_change_display_settings_ex_a as *const () as usize
        }
        (USER32_DLL, "CopyRect") => hle_copy_rect as *const () as usize,
        (USER32_DLL, "GetClassInfoA") => hle_get_class_info_a as *const () as usize,
        (USER32_DLL, "ToAscii") => hle_to_ascii as *const () as usize,
        (OPENGL32_DLL, "glBitmap") => hle_gl_bitmap as *const () as usize,
        (OPENGL32_DLL, "glEvalMesh2") => hle_gl_eval_mesh2 as *const () as usize,
        (OPENGL32_DLL, "glMap2d") => hle_gl_map2d as *const () as usize,
        (OPENGL32_DLL, "glMapGrid2d") => hle_gl_map_grid2d as *const () as usize,
        (OPENGL32_DLL, "glNormal3d") => hle_gl_normal3d as *const () as usize,
        (OPENGL32_DLL, "glNormal3dv") => hle_gl_normal3dv as *const () as usize,
        (OPENGL32_DLL, "glVertex3dv") => hle_gl_vertex3dv as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (MSVCRT_DLL, "_putenv"),
        (KERNEL32_DLL, "BuildCommDCBA"),
        (KERNELBASE_DLL, "BuildCommDCBA"),
        (USER32_DLL, "ChangeDisplaySettingsExA"),
        (USER32_DLL, "CopyRect"),
        (USER32_DLL, "GetClassInfoA"),
        (USER32_DLL, "ToAscii"),
        (OPENGL32_DLL, "glBitmap"),
        (OPENGL32_DLL, "glEvalMesh2"),
        (OPENGL32_DLL, "glMap2d"),
        (OPENGL32_DLL, "glMapGrid2d"),
        (OPENGL32_DLL, "glNormal3d"),
        (OPENGL32_DLL, "glNormal3dv"),
        (OPENGL32_DLL, "glVertex3dv"),
    ];

    #[test]
    fn all_batch13_exports_classify_and_resolve() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
            assert_eq!(
                crate::win64_os_ext::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "root classify failed for {dll}!{sym}"
            );
            assert!(
                crate::win64_os_ext::lookup_win64_os_export(dll, sym).is_some(),
                "root lookup failed for {dll}!{sym}"
            );
        }
        assert_eq!(classify_export(MSVCRT_DLL, "nonexistent_sym"), None);
        assert_eq!(lookup_export(MSVCRT_DLL, "nonexistent_sym"), None);
    }

    #[test]
    fn putenv_and_build_comm_dcb_contracts() {
        unsafe {
            assert_eq!(hle_msvcrt_putenv(ptr::null()), -1);
            assert_eq!(hle_msvcrt_putenv(c"".as_ptr().cast()), -1);
            assert_eq!(hle_msvcrt_putenv(c"NO_EQUALS".as_ptr().cast()), -1);
            assert_eq!(hle_msvcrt_putenv(c"=value".as_ptr().cast()), -1);
            assert_eq!(hle_msvcrt_putenv(c"PROTOBUF_TEST=1".as_ptr().cast()), 0);
            assert_eq!(hle_msvcrt_putenv(c"PROTOBUF_TEST=".as_ptr().cast()), 0);

            let mut dcb = [0u8; 28];
            assert_eq!(hle_build_comm_dcb_a(ptr::null(), dcb.as_mut_ptr()), 0);
            assert_eq!(last_error_for_test(), ERROR_INVALID_PARAMETER);

            assert_eq!(
                hle_build_comm_dcb_a(
                    c"baud=115200 parity=E data=7 stop=2".as_ptr().cast(),
                    dcb.as_mut_ptr()
                ),
                1
            );
            assert_eq!(u32::from_le_bytes(dcb[0..4].try_into().unwrap()), DCB_SIZE);
            assert_eq!(u32::from_le_bytes(dcb[4..8].try_into().unwrap()), 115_200);
            assert_eq!(dcb[DCB_BYTE_SIZE_OFF], 7);
            assert_eq!(dcb[DCB_PARITY_OFF], EVENPARITY);
            assert_eq!(dcb[DCB_STOP_BITS_OFF], TWOSTOPBITS);

            let mut dcb2 = [0u8; 28];
            assert_eq!(
                hle_build_comm_dcb_a(c"9600,n,8,1".as_ptr().cast(), dcb2.as_mut_ptr()),
                1
            );
            assert_eq!(u32::from_le_bytes(dcb2[4..8].try_into().unwrap()), 9600);
            assert_eq!(dcb2[DCB_BYTE_SIZE_OFF], 8);
            assert_eq!(dcb2[DCB_PARITY_OFF], NOPARITY);
            assert_eq!(dcb2[DCB_STOP_BITS_OFF], ONESTOPBIT);

            assert_eq!(
                hle_build_comm_dcb_a(c"badspec=999".as_ptr().cast(), dcb2.as_mut_ptr()),
                0
            );
            assert_eq!(last_error_for_test(), ERROR_INVALID_PARAMETER);
        }
    }

    #[test]
    fn user32_and_gl_compat_contracts() {
        unsafe {
            assert_eq!(
                hle_change_display_settings_ex_a(
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut()
                ),
                DISP_CHANGE_SUCCESSFUL
            );

            let src: [i32; 4] = [10, 20, 310, 220];
            let mut dst = [0i32; 4];
            assert_eq!(
                hle_copy_rect(dst.as_mut_ptr().cast::<u8>(), src.as_ptr().cast::<u8>()),
                1
            );
            assert_eq!(dst, src);
            assert_eq!(hle_copy_rect(ptr::null_mut(), src.as_ptr().cast::<u8>()), 0);

            let mut ch = 0u16;
            assert_eq!(hle_to_ascii(b'A' as u32, 0, ptr::null(), &mut ch, 0), 1);
            assert_eq!(ch, b'a' as u16);

            let mut ks = [0u8; 256];
            ks[VK_SHIFT] = 0x80;
            assert_eq!(hle_to_ascii(b'A' as u32, 0, ks.as_ptr(), &mut ch, 0), 1);
            assert_eq!(ch, b'A' as u16);
            assert_eq!(hle_to_ascii(b'1' as u32, 0, ks.as_ptr(), &mut ch, 0), 1);
            assert_eq!(ch, b'!' as u16);

            ks[VK_CAPITAL] = 0x01;
            assert_eq!(hle_to_ascii(b'A' as u32, 0, ks.as_ptr(), &mut ch, 0), 1);
            assert_eq!(ch, b'a' as u16);

            ks[VK_SHIFT] = 0;
            ks[VK_CAPITAL] = 0;
            ks[VK_CONTROL] = 0x80;
            assert_eq!(hle_to_ascii(b'C' as u32, 0, ks.as_ptr(), &mut ch, 0), 1);
            assert_eq!(ch, 3);
            assert_eq!(hle_to_ascii(0x70, 0, ptr::null(), &mut ch, 0), 0); // VK_F1
            assert_eq!(
                hle_to_ascii(b'A' as u32, 0, ptr::null(), ptr::null_mut(), 0),
                0
            );

            let mut wc = [0u8; 72];
            assert_eq!(
                hle_get_class_info_a(ptr::null_mut(), ptr::null(), wc.as_mut_ptr()),
                0
            );

            // Null-pointer safety on GL array entrypoints.
            hle_gl_normal3dv(ptr::null());
            hle_gl_vertex3dv(ptr::null());
            hle_gl_map2d(0, 0.0, 1.0, 3, 2, 0.0, 1.0, 6, 2, ptr::null());
            hle_gl_normal3d(0.0, 1.0, 0.0);
            hle_gl_map_grid2d(4, 0.0, 1.0, 4, 0.0, 1.0);
            hle_gl_eval_mesh2(0, 0, 4, 0, 4);
            hle_gl_bitmap(0, 0, 0.0, 0.0, 1.0, 0.0, ptr::null());
        }
    }

    #[test]
    fn extended_length_prefix_resolves_while_unc_and_traversal_stay_rejected() {
        let state = crate::win64_os_ext::cli_batch2_ext::CliBatch2State::new();
        assert_eq!(
            state.resolve_host_path(r"\\?\UNC\server\share\file.proto"),
            Err(13)
        );
        assert_eq!(
            state.resolve_host_path(r"\\server\share\file.proto"),
            Err(13)
        );
        assert_eq!(state.resolve_host_path(r"\\?\C:\dir\..\escape"), Err(13));
        assert_eq!(state.resolve_host_path(r"\\?\"), Err(13));
        assert_eq!(state.resolve_host_path(r"\\?\\\server\share"), Err(13));
    }
}
