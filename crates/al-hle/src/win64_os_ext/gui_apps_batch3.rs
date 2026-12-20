//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch3`) closing remaining CRT,
//! Win32, USER32, PSAPI, and MSVCP140 gaps surfaced while bringing up additional
//! unmodified strictly permissive Win64 desktop GUI applications on Linux:
//! - `md-viewer.exe` (MIT, Markdown viewer with LaTeX and diagram rendering)
//! - `xuan.exe` (MIT, image editor)
//! - `newera-gui.exe` (Apache-2.0, 3D floor plan and home design editor)
//! - `csprite.exe` + `SDL2.dll` (MIT at tag `old-master-rev2`, pixel art editor)
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 / UCRT / MSVC ABI documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::{default_os_ext, godot_kernel32_final, read_cstr_bounded, ERROR_INVALID_PARAMETER};
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_NOT_SUPPORTED: u32 = 50;
const DRIVE_NO_ROOT_DIR: u32 = 1;
const DRIVE_FIXED: u32 = 3;
const IOS_EOFBIT: i32 = 1;
const IOS_FAILBIT: i32 = 2;
const IOS_BADBIT: i32 = 4;
const EOF: i32 = -1;

static PURECALL_HANDLER: AtomicUsize = AtomicUsize::new(0);
static EMPTY_NARROW_CMDLINE: [u8; 1] = [0];
static COPY_IMAGE_HANDLE_SEQ: AtomicUsize = AtomicUsize::new(0x4349_0001);

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[cfg(target_arch = "x86_64")]
macro_rules! b3_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32/CRT SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32/CRT SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b3_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32/CRT SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32/CRT SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

// ---- ucrtbase.dll ----

b3_abi_fn!(pub hle_lrotl(value: u32, shift: i32) -> u32 {
    // On Win64 `unsigned long` is 32 bits.
    value.rotate_left(shift as u32)
});

b3_abi_fn!(pub hle_get_narrow_winmain_command_line() -> *mut u8 {
    EMPTY_NARROW_CMDLINE.as_ptr() as *mut u8
});

b3_abi_fn!(pub hle_wcsrtombs(
    dst: *mut u8,
    src: *mut *const u16,
    len: usize,
    _ps: *mut c_void,
) -> usize {
    if !is_valid_mut_ptr(src) {
        return usize::MAX;
    }
    let start = unsafe { ptr::read_unaligned(src) };
    if !is_valid_ptr(start) {
        return usize::MAX;
    }
    let mut i = 0usize;
    let mut units = Vec::new();
    while i < 65_536 {
        let u = unsafe { ptr::read_unaligned(start.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
        i += 1;
    }
    let mut utf8_bytes = Vec::with_capacity(units.len());
    let mut consumed_units = 0usize;
    let mut iter = units.iter().copied();
    while let Some(u) = iter.next() {
        let ch = if (0xD800..=0xDBFF).contains(&u) {
            let Some(low) = iter.next() else {
                return usize::MAX;
            };
            if !(0xDC00..=0xDFFF).contains(&low) {
                return usize::MAX;
            }
            let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
            let Some(c) = char::from_u32(cp) else {
                return usize::MAX;
            };
            if is_valid_mut_ptr(dst) {
                let mut enc = [0u8; 4];
                let enc_len = c.encode_utf8(&mut enc).len();
                if utf8_bytes.len() + enc_len > len {
                    break;
                }
                utf8_bytes.extend_from_slice(&enc[..enc_len]);
            } else {
                utf8_bytes.resize(utf8_bytes.len() + c.len_utf8(), 0);
            }
            consumed_units += 2;
            continue;
        } else {
            let Some(c) = char::from_u32(u as u32) else {
                return usize::MAX;
            };
            c
        };
        let mut enc = [0u8; 4];
        let enc_len = ch.encode_utf8(&mut enc).len();
        if is_valid_mut_ptr(dst) && utf8_bytes.len() + enc_len > len {
            break;
        }
        if is_valid_mut_ptr(dst) {
            utf8_bytes.extend_from_slice(&enc[..enc_len]);
        } else {
            utf8_bytes.resize(utf8_bytes.len() + enc_len, 0);
        }
        consumed_units += 1;
    }

    if !is_valid_mut_ptr(dst) {
        return utf8_bytes.len();
    }
    let written = utf8_bytes.len();
    if written > 0 {
        unsafe { ptr::copy_nonoverlapping(utf8_bytes.as_ptr(), dst, written) };
    }
    if consumed_units == units.len() && written < len {
        unsafe { ptr::write_unaligned(dst.add(written), 0) };
        unsafe { ptr::write_unaligned(src, ptr::null()) };
    } else {
        unsafe { ptr::write_unaligned(src, start.add(consumed_units)) };
    }
    written
});

// ---- vcruntime140.dll ----

b3_abi_fn!(pub hle_set_purecall_handler(handler: usize) -> usize {
    PURECALL_HANDLER.swap(handler, Ordering::SeqCst)
});

// ---- user32.dll ----

b3_abi_fn!(pub hle_get_pointer_pen_info_history(
    _pointer_id: u32,
    entries_count: *mut u32,
    _pen_info: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(entries_count) {
        unsafe { ptr::write_unaligned(entries_count, 0) };
    }
    default_os_ext()
        .godot_user32_batch6
        .set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b3_abi_fn!(pub hle_skip_pointer_frame_messages(_pointer_id: u32) -> i32 {
    1
});

b3_abi_fn!(pub hle_copy_image(
    h_image: *mut c_void,
    _image_type: u32,
    _cx: i32,
    _cy: i32,
    _flags: u32,
) -> *mut c_void {
    if h_image.is_null() {
        return COPY_IMAGE_HANDLE_SEQ.fetch_add(1, Ordering::Relaxed) as *mut c_void;
    }
    h_image
});

b3_abi_fn!(pub hle_set_prop_a(
    h_wnd: *mut c_void,
    lp_string: *const u8,
    h_data: *mut c_void,
) -> i32 {
    let raw = lp_string as usize;
    if raw == 0 {
        default_os_ext()
            .godot_user32_batch6
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if raw <= 0xFFFF {
        return unsafe {
            default_os_ext()
                .godot_user32_batch6
                .set_prop_w(h_wnd, raw as *const u16, h_data)
        };
    }
    let Some(s) = (unsafe { read_cstr_bounded(lp_string, 512) }) else {
        default_os_ext()
            .godot_user32_batch6
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let mut wide: Vec<u16> = s.encode_utf16().collect();
    wide.push(0);
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .set_prop_w(h_wnd, wide.as_ptr(), h_data)
    }
});

b3_abi_fn!(pub hle_get_prop_a(h_wnd: *mut c_void, lp_string: *const u8) -> *mut c_void {
    let raw = lp_string as usize;
    if raw == 0 {
        default_os_ext()
            .godot_user32_batch6
            .set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    if raw <= 0xFFFF {
        return unsafe {
            default_os_ext()
                .godot_user32_batch6
                .get_prop_w(h_wnd, raw as *const u16)
        };
    }
    let Some(s) = (unsafe { read_cstr_bounded(lp_string, 512) }) else {
        default_os_ext()
            .godot_user32_batch6
            .set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let mut wide: Vec<u16> = s.encode_utf16().collect();
    wide.push(0);
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .get_prop_w(h_wnd, wide.as_ptr())
    }
});

// ---- kernel32.dll ----

b3_abi_fn!(pub hle_get_drive_type_a(root_path: *const u8) -> u32 {
    if !is_valid_ptr(root_path) {
        return DRIVE_FIXED;
    }
    let Some(s) = (unsafe { read_cstr_bounded(root_path, 64) }) else {
        return DRIVE_NO_ROOT_DIR;
    };
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return DRIVE_FIXED;
    }
    let drive = bytes[0].to_ascii_uppercase();
    if drive == b'C' && (bytes.len() == 1 || bytes[1] == b':') {
        DRIVE_FIXED
    } else {
        DRIVE_NO_ROOT_DIR
    }
});

b3_abi_fn!(pub hle_get_logical_drive_strings_a(buf_len: u32, buf: *mut u8) -> u32 {
    const DRIVES: &[u8] = b"C:\\\0\0";
    let needed_without_final_nul = (DRIVES.len() - 1) as u32;
    if buf_len == 0 || !is_valid_mut_ptr(buf) {
        return needed_without_final_nul;
    }
    if (buf_len as usize) < DRIVES.len() {
        return DRIVES.len() as u32;
    }
    unsafe { ptr::copy_nonoverlapping(DRIVES.as_ptr(), buf, DRIVES.len()) };
    needed_without_final_nul
});

// ---- msvcp140.dll (ios_base / basic_ios / basic_istream / basic_streambuf) ----

b3_abi_fn!(pub hle_ios_base_ctor(this: *mut u8) -> *mut u8 {
    if is_valid_mut_ptr(this) {
        // MSVC x64 `ios_base::_Mystate` sits at offset 16.
        unsafe { ptr::write_unaligned(this.add(16).cast::<i32>(), 0) };
    }
    this
});

b3_abi_fn!(pub hle_ios_base_dtor(_this: *mut c_void) {});

b3_abi_fn!(pub hle_ios_base_fail(this: *const u8) -> u8 {
    if !is_valid_ptr(this) {
        return 1;
    }
    let state = unsafe { ptr::read_unaligned(this.add(16).cast::<i32>()) };
    u8::from((state & (IOS_FAILBIT | IOS_BADBIT)) != 0)
});

b3_abi_fn!(pub hle_ios_init(this: *mut u8, sb: *mut c_void, _is_std: u8) {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let state = if sb.is_null() { IOS_BADBIT } else { 0 };
    unsafe {
        ptr::write_unaligned(this.add(16).cast::<i32>(), state);
        ptr::write_unaligned(this.add(72).cast::<*mut c_void>(), sb);
    }
});

b3_abi_fn!(pub hle_istream_ipfx(this: *mut u8, _noskip: u8) -> u8 {
    if is_valid_mut_ptr(this) {
        // `this` is a `basic_istream*` whose virtual base `basic_ios` sits at `this + vbtable[1]`.
        let vbtable = unsafe { ptr::read_unaligned(this.cast::<*const i32>()) };
        let ios_ptr = if is_valid_ptr(vbtable) {
            let ios_off = unsafe { ptr::read_unaligned(vbtable.add(1)) };
            if (0..=4096).contains(&ios_off) {
                unsafe { this.add(ios_off as usize) }
            } else {
                this
            }
        } else {
            this
        };
        let state = unsafe { ptr::read_unaligned(ios_ptr.add(16).cast::<i32>()) };
        if state == 0 {
            return 1;
        }
        let _ = IOS_EOFBIT;
    }
    0
});

// MSVC x64 `std::basic_streambuf<char>` get-area indirect pointers:
// `+0x38`: `_IGnext` (`char**`), `+0x50`: `_IGcount` (`int*`).
const SB_IGNEXT_OFF: usize = 0x38;
const SB_IGCOUNT_OFF: usize = 0x50;

unsafe fn streambuf_peek_char(this: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(this) {
        return EOF;
    }
    let base = this.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(SB_IGNEXT_OFF).cast::<*mut *mut u8>());
    let ig_count = ptr::read_unaligned(base.add(SB_IGCOUNT_OFF).cast::<*mut i32>());
    if !is_valid_mut_ptr(ig_next) || !is_valid_mut_ptr(ig_count) {
        return EOF;
    }
    let cnt = ptr::read_unaligned(ig_count);
    let cur = ptr::read_unaligned(ig_next);
    if cnt > 0 && is_valid_mut_ptr(cur) {
        return i32::from(ptr::read_unaligned(cur));
    }
    EOF
}

unsafe fn streambuf_bump_char(this: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(this) {
        return EOF;
    }
    let base = this.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(SB_IGNEXT_OFF).cast::<*mut *mut u8>());
    let ig_count = ptr::read_unaligned(base.add(SB_IGCOUNT_OFF).cast::<*mut i32>());
    if !is_valid_mut_ptr(ig_next) || !is_valid_mut_ptr(ig_count) {
        return EOF;
    }
    let cnt = ptr::read_unaligned(ig_count);
    let cur = ptr::read_unaligned(ig_next);
    if cnt > 0 && is_valid_mut_ptr(cur) {
        let ch = ptr::read_unaligned(cur);
        ptr::write_unaligned(ig_next, cur.add(1));
        ptr::write_unaligned(ig_count, cnt - 1);
        return i32::from(ch);
    }
    EOF
}

b3_abi_fn!(pub hle_streambuf_sbumpc(this: *mut c_void) -> i32 {
    unsafe { streambuf_bump_char(this) }
});

b3_abi_fn!(pub hle_streambuf_sgetc(this: *mut c_void) -> i32 {
    unsafe { streambuf_peek_char(this) }
});

b3_abi_fn!(pub hle_streambuf_snextc(this: *mut c_void) -> i32 {
    if unsafe { streambuf_bump_char(this) } == EOF {
        return EOF;
    }
    unsafe { streambuf_peek_char(this) }
});

// ---- Dispatch tables ----

/// Classifies exports owned by `gui_apps_batch3`.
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
        ("ucrtbase.dll" | "msvcrt.dll", "_lrotl") => hle_lrotl as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_get_narrow_winmain_command_line") => {
            hle_get_narrow_winmain_command_line as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "wcsrtombs") => hle_wcsrtombs as *const () as usize,
        ("vcruntime140.dll" | "vcruntime140_1.dll", "_set_purecall_handler") => {
            hle_set_purecall_handler as *const () as usize
        }
        ("psapi.dll", "GetModuleInformation") => {
            return godot_kernel32_final::lookup_export("kernel32.dll", "K32GetModuleInformation");
        }
        ("user32.dll", "GetPointerPenInfoHistory") => {
            hle_get_pointer_pen_info_history as *const () as usize
        }
        ("user32.dll", "SkipPointerFrameMessages") => {
            hle_skip_pointer_frame_messages as *const () as usize
        }
        ("user32.dll", "CopyImage") => hle_copy_image as *const () as usize,
        ("user32.dll", "SetPropA") => hle_set_prop_a as *const () as usize,
        ("user32.dll", "GetPropA") => hle_get_prop_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetDriveTypeA") => {
            hle_get_drive_type_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetLogicalDriveStringsA") => {
            hle_get_logical_drive_strings_a as *const () as usize
        }
        ("msvcp140.dll", "??0ios_base@std@@IEAA@XZ") => hle_ios_base_ctor as *const () as usize,
        ("msvcp140.dll", "??1ios_base@std@@UEAA@XZ") => hle_ios_base_dtor as *const () as usize,
        ("msvcp140.dll", "?fail@ios_base@std@@QEBA_NXZ") => {
            hle_ios_base_fail as *const () as usize
        }
        (
            "msvcp140.dll",
            "?init@?$basic_ios@DU?$char_traits@D@std@@@std@@IEAAXPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@_N@Z",
        ) => hle_ios_init as *const () as usize,
        (
            "msvcp140.dll",
            "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z",
        ) => hle_istream_ipfx as *const () as usize,
        (
            "msvcp140.dll",
            "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        ) => hle_streambuf_sbumpc as *const () as usize,
        (
            "msvcp140.dll",
            "?sgetc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        ) => hle_streambuf_sgetc as *const () as usize,
        (
            "msvcp140.dll",
            "?snextc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        ) => hle_streambuf_snextc as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch3_lrotl_and_purecall_and_drives() {
        unsafe {
            assert_eq!(hle_lrotl(0x1234_5678, 4), 0x2345_6781);
            assert_eq!(hle_purecall_roundtrip(), (0, 0x1234_5000));
            assert_eq!(hle_get_drive_type_a(c"C:\\".as_ptr().cast()), DRIVE_FIXED);
            assert_eq!(
                hle_get_drive_type_a(c"Z:\\".as_ptr().cast()),
                DRIVE_NO_ROOT_DIR
            );
            assert_eq!(hle_get_logical_drive_strings_a(0, ptr::null_mut()), 4);
            let mut buf = [0u8; 8];
            assert_eq!(hle_get_logical_drive_strings_a(8, buf.as_mut_ptr()), 4);
            assert_eq!(&buf[..5], b"C:\\\0\0");
        }
    }

    unsafe fn hle_purecall_roundtrip() -> (usize, usize) {
        let prev = hle_set_purecall_handler(0x1234_5000);
        let cur = hle_set_purecall_handler(prev);
        (prev, cur)
    }

    #[test]
    fn batch3_wcsrtombs_converts_utf16_to_utf8() {
        let wide: Vec<u16> = "Hi!".encode_utf16().chain(std::iter::once(0)).collect();
        let mut src = wide.as_ptr();
        let mut dst = [0xAAu8; 8];
        let n = unsafe { hle_wcsrtombs(dst.as_mut_ptr(), &mut src, dst.len(), ptr::null_mut()) };
        assert_eq!(n, 3);
        assert_eq!(&dst[..4], b"Hi!\0");
        assert!(src.is_null());
    }

    #[test]
    fn batch3_ios_and_streambuf_defaults() {
        let mut buf = [0u8; 128];
        unsafe {
            hle_ios_base_ctor(buf.as_mut_ptr());
            assert_eq!(hle_ios_base_fail(buf.as_ptr()), 0);
            hle_ios_init(buf.as_mut_ptr(), ptr::null_mut(), 0);
            assert_eq!(hle_ios_base_fail(buf.as_ptr()), 1);
            assert_eq!(hle_istream_ipfx(buf.as_mut_ptr(), 0), 0);
            assert_eq!(hle_streambuf_sbumpc(ptr::null_mut()), EOF);
            assert_eq!(hle_streambuf_sgetc(ptr::null_mut()), EOF);
            assert_eq!(hle_streambuf_snextc(ptr::null_mut()), EOF);
        }
    }

    #[test]
    fn batch3_streambuf_reads_get_area_and_ipfx_follows_vbtable() {
        let mut payload = *b"0.86,";
        let mut sb = [0u8; 0x70];
        let mut istream = [0u8; 0x80];
        let vbtable: [i32; 2] = [0, 0x10];
        unsafe {
            let base = sb.as_mut_ptr();
            ptr::write_unaligned(base.add(0x28).cast::<*mut u8>(), payload.as_mut_ptr());
            ptr::write_unaligned(base.add(0x38).cast::<*mut *mut u8>(), base.add(0x28).cast());
            ptr::write_unaligned(base.add(0x48).cast::<i32>(), payload.len() as i32);
            ptr::write_unaligned(base.add(0x50).cast::<*mut i32>(), base.add(0x48).cast());

            assert_eq!(hle_streambuf_sgetc(base.cast()), i32::from(b'0'));
            assert_eq!(hle_streambuf_sbumpc(base.cast()), i32::from(b'0'));
            assert_eq!(hle_streambuf_sgetc(base.cast()), i32::from(b'.'));
            assert_eq!(hle_streambuf_snextc(base.cast()), i32::from(b'8'));

            // Place non-zero bytes at `istream + 0x10` (outside `basic_ios._Mystate` which is at `istream + 0x20`).
            ptr::write_unaligned(istream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            ptr::write_unaligned(istream.as_mut_ptr().add(0x10).cast::<i32>(), 0x1234);
            ptr::write_unaligned(istream.as_mut_ptr().add(0x20).cast::<i32>(), 0);
            assert_eq!(hle_istream_ipfx(istream.as_mut_ptr(), 1), 1);
        }
    }
}
