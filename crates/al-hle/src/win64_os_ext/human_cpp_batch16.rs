//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch16`) closing
//! the missing CRT wide-format and GDI region exports surfaced by official,
//! unmodified Windows x64 open-source releases:
//! - `harfbuzz/harfbuzz` `15.2.0` (`hb-shape.exe`, `hb-info.exe`, `hb-subset.exe`,
//!   `hb-raster.exe`, `hb-view.exe`, `libglib-2.0-0.dll`, `libcairo-2.dll`; MIT)
//! - `AOMediaCodec/libavif` `v1.4.2` (`avifenc.exe`, `avifdec.exe`; BSD-2-Clause)
//! - `Cyan4973/xxHash` `v0.8.4` (`xxhsum.exe`; BSD-2-Clause)
//! - `mikefarah/yq` `v4.55.1` (`yq_windows_amd64.exe`; MIT)
//! - `libexpat/libexpat` `R_2_11_0` (`xmlwf.exe`; MIT)
//!
//! Exports added (zero duplicates across existing modules):
//! - `msvcrt.dll` / `ucrtbase.dll`: `_snwprintf_s`, `swprintf_s`
//! - `gdi32.dll`: `GetRegionData`
//!
//! Built strictly from public Win32 and MSVC CRT specifications with zero
//! external crates and zero host sandbox escapes.

use crate::resolver::ImportResolution;
use crate::win64_os_ext::default_os_ext;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;

const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const GDI32_DLL: &str = "gdi32.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;

// Win32 `RGNDATAHEADER` constants.
const RGNDATAHEADER_SIZE: usize = 32;
const RDH_RECTANGLES: u32 = 1;
const RECT_SIZE: usize = 16;

// MSVC UCRT stdio option bit matching standard `snwprintf` truncation counting.
const UCRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR: u64 = 0x02;

macro_rules! hcb16_abi_fn {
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
        pub unsafe extern "system" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

// Safe-CRT `msvcrt.dll!_snwprintf_s` / `ucrtbase.dll!_snwprintf_s`.
//
// Mirrors the MSVC contract (including `_TRUNCATE == usize::MAX` and explicit
// `count < size_of_buffer` truncation) using the existing Win64 wide formatter
// in `cli_batch8_ext::hle_crt_stdio_common_vswprintf`.
hcb16_abi_fn!(pub hle_crt_snwprintf_s(
    buffer: *mut u16,
    size_of_buffer: usize,
    count: usize,
    format: *const u16,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || size_of_buffer == 0 {
        return -1;
    }
    if !is_valid_ptr(format) {
        // SAFETY: `size_of_buffer > 0` and `buffer` passed guest-pointer validation.
        unsafe { ptr::write_unaligned(buffer, 0) };
        return -1;
    }
    if count == 0 {
        // SAFETY: `size_of_buffer > 0` and `buffer` passed guest-pointer validation.
        unsafe { ptr::write_unaligned(buffer, 0) };
        return 0;
    }
    let limit = if count == usize::MAX {
        size_of_buffer
    } else {
        count.saturating_add(1).min(size_of_buffer)
    };
    let args = [a1, a2, a3, a4, a5, a6, a7, a8];
    // SAFETY: `buffer` has `limit` writable UTF-16 code units, `format` is readable,
    // and `args` supplies 8 contiguous Win64 `va_list` slots.
    let n = unsafe {
        super::cli_batch8_ext::hle_crt_stdio_common_vswprintf(
            UCRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR,
            buffer,
            limit,
            format,
            ptr::null_mut(),
            args.as_ptr(),
        )
    };
    if n < 0 {
        // SAFETY: `size_of_buffer > 0` and `buffer` is writable.
        unsafe { ptr::write_unaligned(buffer, 0) };
        return -1;
    }
    let needed = n as usize;
    if needed < size_of_buffer && (count == usize::MAX || needed <= count) {
        return n;
    }
    if count == usize::MAX {
        // `_TRUNCATE`: formatter already wrote `size_of_buffer - 1` units + NUL.
        unsafe { ptr::write_unaligned(buffer.add(size_of_buffer - 1), 0) };
        return -1;
    }
    if count < size_of_buffer {
        // Explicit count smaller than buffer: formatter wrote `count` units + NUL.
        unsafe { ptr::write_unaligned(buffer.add(count), 0) };
        return -1;
    }
    // Buffer too small and not `_TRUNCATE`: clear destination string.
    unsafe { ptr::write_unaligned(buffer, 0) };
    -1
});

// Safe-CRT `msvcrt.dll!swprintf_s` / `ucrtbase.dll!swprintf_s`.
//
// Clears `buffer[0] = 0` and returns `-1` if the formatted output (including
// its trailing NUL) does not fit inside `size_of_buffer` UTF-16 code units.
hcb16_abi_fn!(pub hle_crt_swprintf_s(
    buffer: *mut u16,
    size_of_buffer: usize,
    format: *const u16,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || size_of_buffer == 0 {
        return -1;
    }
    if !is_valid_ptr(format) {
        // SAFETY: `size_of_buffer > 0` and `buffer` passed guest-pointer validation.
        unsafe { ptr::write_unaligned(buffer, 0) };
        return -1;
    }
    let args = [a1, a2, a3, a4, a5, a6, a7, a8];
    // SAFETY: `buffer` has `size_of_buffer` writable UTF-16 code units, `format` is readable,
    // and `args` supplies 8 contiguous Win64 `va_list` slots.
    let n = unsafe {
        super::cli_batch8_ext::hle_crt_stdio_common_vswprintf(
            UCRT_PRINTF_STANDARD_SNPRINTF_BEHAVIOR,
            buffer,
            size_of_buffer,
            format,
            ptr::null_mut(),
            args.as_ptr(),
        )
    };
    if n < 0 || (n as usize) >= size_of_buffer {
        // SAFETY: `size_of_buffer > 0` and `buffer` is writable.
        unsafe { ptr::write_unaligned(buffer, 0) };
        return -1;
    }
    n
});

// `GDI32.dll!GetRegionData(hrgn, count, lpRgnData)`.
//
// Queries or serializes the `RGNDATAHEADER` (32 bytes) followed by the
// region's `RECT` array (16 bytes each) from `godot_msvcrt_gdi_final`'s
// tracked region table.
hcb16_abi_fn!(pub hle_gdi32_get_region_data(
    hrgn: *mut c_void,
    count: u32,
    lp_rgn_data: *mut u8,
) -> u32 {
    let Some(rects) = default_os_ext().godot_msvcrt_gdi_final.region_rects(hrgn) else {
        return 0;
    };
    let Some(rgn_bytes) = rects.len().checked_mul(RECT_SIZE) else {
        return 0;
    };
    let Some(total_bytes) = RGNDATAHEADER_SIZE.checked_add(rgn_bytes) else {
        return 0;
    };
    let Ok(total_u32) = u32::try_from(total_bytes) else {
        return 0;
    };
    if lp_rgn_data.is_null() || count == 0 {
        return total_u32;
    }
    if !is_valid_mut_ptr(lp_rgn_data) || (count as usize) < total_bytes {
        return 0;
    }
    let (bound_l, bound_t, bound_r, bound_b) = if rects.is_empty() {
        (0i32, 0i32, 0i32, 0i32)
    } else {
        let mut l = i32::MAX;
        let mut t = i32::MAX;
        let mut r = i32::MIN;
        let mut b = i32::MIN;
        for rect in &rects {
            l = l.min(rect.left);
            t = t.min(rect.top);
            r = r.max(rect.right);
            b = b.max(rect.bottom);
        }
        (l, t, r, b)
    };
    let mut header = [0u8; RGNDATAHEADER_SIZE];
    header[0..4].copy_from_slice(&(RGNDATAHEADER_SIZE as u32).to_le_bytes());
    header[4..8].copy_from_slice(&RDH_RECTANGLES.to_le_bytes());
    header[8..12].copy_from_slice(&(rects.len() as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(rgn_bytes as u32).to_le_bytes());
    header[16..20].copy_from_slice(&bound_l.to_le_bytes());
    header[20..24].copy_from_slice(&bound_t.to_le_bytes());
    header[24..28].copy_from_slice(&bound_r.to_le_bytes());
    header[28..32].copy_from_slice(&bound_b.to_le_bytes());
    // SAFETY: `lp_rgn_data` is validated writable for at least `total_bytes`.
    unsafe {
        ptr::copy_nonoverlapping(header.as_ptr(), lp_rgn_data, RGNDATAHEADER_SIZE);
        let mut dst = lp_rgn_data.add(RGNDATAHEADER_SIZE);
        for rect in &rects {
            let mut raw = [0u8; RECT_SIZE];
            raw[0..4].copy_from_slice(&rect.left.to_le_bytes());
            raw[4..8].copy_from_slice(&rect.top.to_le_bytes());
            raw[8..12].copy_from_slice(&rect.right.to_le_bytes());
            raw[12..16].copy_from_slice(&rect.bottom.to_le_bytes());
            ptr::copy_nonoverlapping(raw.as_ptr(), dst, RECT_SIZE);
            dst = dst.add(RECT_SIZE);
        }
    }
    total_u32
});

/// Classifies Win64 OS exports added in batch 16.
pub fn classify_export(module_name: &str, sym_name: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(module_name);
    match (canonical.as_str(), sym_name) {
        (MSVCRT_DLL | UCRTBASE_DLL, "_snwprintf_s" | "swprintf_s")
        | (GDI32_DLL, "GetRegionData") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves Win64 OS export pointers added in batch 16.
pub fn lookup_export(module_name: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(module_name);
    let addr = match (canonical.as_str(), sym_name) {
        (MSVCRT_DLL | UCRTBASE_DLL, "_snwprintf_s") => hle_crt_snwprintf_s as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "swprintf_s") => hle_crt_swprintf_s as *const () as usize,
        (GDI32_DLL, "GetRegionData") => hle_gdi32_get_region_data as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{classify_win64_os_symbol, lookup_win64_os_export};

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn from_wide_nul(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    #[test]
    fn batch16_exports_classify_and_lookup() {
        for (dll, sym) in [
            ("msvcrt.dll", "_snwprintf_s"),
            ("ucrtbase.dll", "_snwprintf_s"),
            ("msvcrt.dll", "swprintf_s"),
            ("ucrtbase.dll", "swprintf_s"),
            ("GDI32.dll", "GetRegionData"),
        ] {
            assert_eq!(
                classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
        assert!(classify_export("msvcrt.dll", "nonexistent_sym_779").is_none());
        assert!(lookup_export("gdi32.dll", "nonexistent_sym_779").is_none());
    }

    #[test]
    fn snwprintf_s_formats_and_truncates_per_msvc_contract() {
        let fmt = to_wide_nul("hb-%d-%ls");
        let tag = to_wide_nul("ok");
        let mut buf = [0xBEEFu16; 32];
        let n = unsafe {
            hle_crt_snwprintf_s(
                buf.as_mut_ptr(),
                buf.len(),
                usize::MAX,
                fmt.as_ptr(),
                15,
                tag.as_ptr() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(n, 8);
        assert_eq!(from_wide_nul(&buf), "hb-15-ok");

        // Explicit count == 0 clears destination and returns 0.
        buf.fill(0x1111);
        let z = unsafe {
            hle_crt_snwprintf_s(
                buf.as_mut_ptr(),
                buf.len(),
                0,
                fmt.as_ptr(),
                15,
                tag.as_ptr() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(z, 0);
        assert_eq!(buf[0], 0);

        // `_TRUNCATE` fills `size - 1` units + NUL and returns -1.
        let mut small = [0x2222u16; 6];
        let trunc = unsafe {
            hle_crt_snwprintf_s(
                small.as_mut_ptr(),
                small.len(),
                usize::MAX,
                fmt.as_ptr(),
                15,
                tag.as_ptr() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(trunc, -1);
        assert_eq!(from_wide_nul(&small), "hb-15");
        assert_eq!(small[5], 0);

        // Explicit count < size truncates at `count` + NUL and returns -1.
        let mut mid = [0x3333u16; 12];
        let ct = unsafe {
            hle_crt_snwprintf_s(
                mid.as_mut_ptr(),
                mid.len(),
                4,
                fmt.as_ptr(),
                15,
                tag.as_ptr() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(ct, -1);
        assert_eq!(from_wide_nul(&mid), "hb-1");
        assert_eq!(mid[4], 0);

        // Buffer too small without `_TRUNCATE` clears buffer[0] and returns -1.
        let mut tiny = [0x4444u16; 4];
        let fail = unsafe {
            hle_crt_snwprintf_s(
                tiny.as_mut_ptr(),
                tiny.len(),
                10,
                fmt.as_ptr(),
                15,
                tag.as_ptr() as u64,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(fail, -1);
        assert_eq!(tiny[0], 0);
    }

    #[test]
    fn snwprintf_s_and_swprintf_s_reject_invalid_pointers() {
        let fmt = to_wide_nul("x=%d");
        let mut buf = [0x5555u16; 8];
        unsafe {
            assert_eq!(
                hle_crt_snwprintf_s(ptr::null_mut(), 8, 4, fmt.as_ptr(), 1, 0, 0, 0, 0, 0, 0, 0),
                -1
            );
            assert_eq!(
                hle_crt_snwprintf_s(buf.as_mut_ptr(), 0, 4, fmt.as_ptr(), 1, 0, 0, 0, 0, 0, 0, 0),
                -1
            );
            assert_eq!(
                hle_crt_snwprintf_s(buf.as_mut_ptr(), 8, 4, ptr::null(), 1, 0, 0, 0, 0, 0, 0, 0),
                -1
            );
            assert_eq!(buf[0], 0);
            buf[0] = 0x6666;
            assert_eq!(
                hle_crt_swprintf_s(buf.as_mut_ptr(), 8, ptr::null(), 1, 0, 0, 0, 0, 0, 0, 0),
                -1
            );
            assert_eq!(buf[0], 0);
        }
    }

    #[test]
    fn swprintf_s_formats_and_clears_on_overflow() {
        let fmt = to_wide_nul("%ls=%u");
        let key = to_wide_nul("dpi");
        let mut buf = [0u16; 16];
        let n = unsafe {
            hle_crt_swprintf_s(
                buf.as_mut_ptr(),
                buf.len(),
                fmt.as_ptr(),
                key.as_ptr() as u64,
                96,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(n, 6);
        assert_eq!(from_wide_nul(&buf), "dpi=96");

        let mut tiny = [0x7777u16; 6];
        let fail = unsafe {
            hle_crt_swprintf_s(
                tiny.as_mut_ptr(),
                tiny.len(),
                fmt.as_ptr(),
                key.as_ptr() as u64,
                96,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(fail, -1);
        assert_eq!(tiny[0], 0);
    }

    #[test]
    fn get_region_data_queries_and_serializes_rect_and_empty_regions() {
        let hrgn_rect = unsafe {
            super::super::godot_msvcrt_gdi_final::hle_gdi32_create_rect_rgn(10, 20, 50, 80)
        };
        let hrgn_empty =
            unsafe { super::super::godot_msvcrt_gdi_final::hle_gdi32_create_rect_rgn(5, 5, 5, 5) };
        assert!(!hrgn_rect.is_null());
        assert!(!hrgn_empty.is_null());

        // Invalid handle returns 0.
        assert_eq!(
            unsafe { hle_gdi32_get_region_data(ptr::null_mut(), 0, ptr::null_mut()) },
            0
        );
        assert_eq!(
            unsafe {
                hle_gdi32_get_region_data(0xDEAD_BEEFusize as *mut c_void, 0, ptr::null_mut())
            },
            0
        );

        // Single-rect query and write.
        let need = unsafe { hle_gdi32_get_region_data(hrgn_rect, 0, ptr::null_mut()) };
        assert_eq!(need, (RGNDATAHEADER_SIZE + RECT_SIZE) as u32);
        let mut data = vec![0xAAu8; need as usize];
        // Buffer too small returns 0.
        assert_eq!(
            unsafe { hle_gdi32_get_region_data(hrgn_rect, need - 1, data.as_mut_ptr()) },
            0
        );
        let written = unsafe { hle_gdi32_get_region_data(hrgn_rect, need, data.as_mut_ptr()) };
        assert_eq!(written, need);
        let read_u32 = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let read_i32 = |off: usize| i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        assert_eq!(read_u32(0), RGNDATAHEADER_SIZE as u32);
        assert_eq!(read_u32(4), RDH_RECTANGLES);
        assert_eq!(read_u32(8), 1);
        assert_eq!(read_u32(12), RECT_SIZE as u32);
        assert_eq!(
            (read_i32(16), read_i32(20), read_i32(24), read_i32(28)),
            (10, 20, 50, 80)
        );
        assert_eq!(
            (read_i32(32), read_i32(36), read_i32(40), read_i32(44)),
            (10, 20, 50, 80)
        );

        // Empty region returns header-only (32 bytes, nCount=0, bound=0).
        let need_empty = unsafe { hle_gdi32_get_region_data(hrgn_empty, 0, ptr::null_mut()) };
        assert_eq!(need_empty, RGNDATAHEADER_SIZE as u32);
        let mut edata = vec![0x55u8; RGNDATAHEADER_SIZE];
        assert_eq!(
            unsafe { hle_gdi32_get_region_data(hrgn_empty, need_empty, edata.as_mut_ptr()) },
            need_empty
        );
        assert_eq!(u32::from_le_bytes(edata[8..12].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(edata[12..16].try_into().unwrap()), 0);
        assert_eq!(&edata[16..32], &[0u8; 16]);
    }
}
