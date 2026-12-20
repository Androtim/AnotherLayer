//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch10`) closing focused Win32,
//! GDI32, GDI+, Shell32, UCRT/MSVCRT, and MSVCP140 exports surfaced while bringing up
//! unmodified strictly permissive Win64 desktop GUI applications (including multi-DLL
//! apps) on Linux Wayland for Entry #336.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_SCAN_UNITS: usize = 32_768;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;

/// GDI+ status codes (GdiplusEnums.h).
const GP_OK: i32 = 0;
const GP_INVALID_PARAMETER: i32 = 2;
const GP_OUT_OF_MEMORY: i32 = 3;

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
macro_rules! b10_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b10_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

unsafe fn read_wstr_bounded(ptr: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = ptr::read_unaligned(ptr.add(i));
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    None
}

// ---- Sandboxed state ----

static DLL_DIRECTORY: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static SHARED_PTR_SPIN_LOCK: AtomicBool = AtomicBool::new(false);
static LIVE_GDIP_BITMAPS: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();

fn live_gdip_bitmaps() -> &'static Mutex<BTreeSet<usize>> {
    LIVE_GDIP_BITMAPS.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn register_gdip_bitmap(ptr_val: *mut c_void) {
    if !ptr_val.is_null() {
        live_gdip_bitmaps()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ptr_val as usize);
    }
}

fn is_live_gdip_bitmap(ptr_val: *mut c_void) -> bool {
    !ptr_val.is_null()
        && live_gdip_bitmaps()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&(ptr_val as usize))
}

/// Safely disposes a bitmap allocated by `GdipCreateBitmapFromScan0` or `GdipCloneImage`.
/// Returns `true` if the pointer was tracked and freed.
pub(crate) unsafe fn try_dispose_gdip_bitmap(image: *mut c_void) -> bool {
    if image.is_null() {
        return false;
    }
    let removed = live_gdip_bitmaps()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(image as usize));
    if removed {
        let bmp = image.cast::<SandboxGdipBitmap>();
        if (*bmp).magic == GDIP_BITMAP_MAGIC {
            drop(Box::from_raw(bmp));
            return true;
        }
    }
    false
}

fn dll_directory_cell() -> &'static Mutex<Option<String>> {
    DLL_DIRECTORY.get_or_init(|| Mutex::new(None))
}

thread_local! {
    static THREAD_ERROR_MODE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

// ---- 1. kernel32.dll!SetDllDirectoryW ----

b10_abi_fn!(pub hle_set_dll_directory_w(lp_path_name: *const u16) -> i32 {
    if lp_path_name.is_null() {
        *dll_directory_cell()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    let Some(path) = read_wstr_bounded(lp_path_name, MAX_SCAN_UNITS) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    *dll_directory_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = if path.is_empty() {
        None
    } else {
        Some(path)
    };
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. kernel32.dll!GetThreadErrorMode ----

b10_abi_fn!(pub hle_get_thread_error_mode() -> u32 {
    THREAD_ERROR_MODE.with(std::cell::Cell::get)
});

// ---- 3. gdi32.dll!PatBlt ----

b10_abi_fn!(pub hle_pat_blt(
    _hdc: *mut c_void,
    _x: i32,
    _y: i32,
    w: i32,
    h: i32,
    _rop: u32,
) -> i32 {
    if w == 0 || h == 0 {
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 4. user32.dll!GetSysColorBrush ----

// Synthetic non-null HBRUSH tokens per Windows COLOR_* index (0..=30).
const SYNTHETIC_SYS_BRUSH_BASE: usize = 0x5B00_0001;

b10_abi_fn!(pub hle_get_sys_color_brush(n_index: i32) -> *mut c_void {
    if (0..=30).contains(&n_index) {
        (SYNTHETIC_SYS_BRUSH_BASE + (n_index as usize) * 0x10) as *mut c_void
    } else {
        ptr::null_mut()
    }
});

// ---- 5. user32.dll!PostThreadMessageA ----

b10_abi_fn!(pub hle_post_thread_message_a(
    id_thread: u32,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> i32 {
    super::godot_user32_final_n_z::hle_post_thread_message_w(id_thread, msg, w_param, l_param)
});

// ---- 6. ucrtbase.dll / msvcrt.dll !_statusfp ----

b10_abi_fn!(pub hle_crt_statusfp() -> u32 {
    // Returns IEEE/CRT floating-point status flags (0 = no sticky exceptions).
    0
});

// ---- 7. msvcp140.dll !_Lock_shared_ptr_spin_lock / !_Unlock_shared_ptr_spin_lock ----

b10_abi_fn!(pub hle_msvcp_lock_shared_ptr_spin_lock() -> () {
    while SHARED_PTR_SPIN_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::hint::spin_loop();
    }
});

b10_abi_fn!(pub hle_msvcp_unlock_shared_ptr_spin_lock() -> () {
    SHARED_PTR_SPIN_LOCK.store(false, Ordering::Release);
});

// ---- 8. gdiplus.dll!GdipAlloc / GdipFree / GdipCreateBitmapFromScan0 / GdipCloneImage ----

#[repr(C)]
struct GdipAllocHeader {
    size: usize,
    magic: usize,
}

const GDIP_ALLOC_MAGIC: usize = 0x4744_4950_5342_3130;

b10_abi_fn!(pub hle_gdip_alloc(size: usize) -> *mut c_void {
    let header_size = std::mem::size_of::<GdipAllocHeader>();
    let Some(total) = header_size.checked_add(size.max(1)) else {
        return ptr::null_mut();
    };
    let Ok(layout) = Layout::from_size_align(total, 16) else {
        return ptr::null_mut();
    };
    let raw = alloc_zeroed(layout);
    if raw.is_null() {
        return ptr::null_mut();
    }
    ptr::write(
        raw.cast::<GdipAllocHeader>(),
        GdipAllocHeader {
            size: total,
            magic: GDIP_ALLOC_MAGIC,
        },
    );
    raw.add(header_size).cast::<c_void>()
});

b10_abi_fn!(pub hle_gdip_free(ptr_val: *mut c_void) -> () {
    if !is_valid_mut_ptr(ptr_val) {
        return;
    }
    let header_size = std::mem::size_of::<GdipAllocHeader>();
    let raw = ptr_val.cast::<u8>().sub(header_size);
    let header = ptr::read_unaligned(raw.cast::<GdipAllocHeader>());
    if header.magic == GDIP_ALLOC_MAGIC && header.size >= header_size {
        if let Ok(layout) = Layout::from_size_align(header.size, 16) {
            dealloc(raw, layout);
        }
    }
});

#[repr(C)]
struct SandboxGdipBitmap {
    magic: u64,
    width: i32,
    height: i32,
    stride: i32,
    pixel_format: i32,
    pixels: Vec<u8>,
}

const GDIP_BITMAP_MAGIC: u64 = 0x4744_4950_424D_5031;

b10_abi_fn!(pub hle_gdip_create_bitmap_from_scan0(
    width: i32,
    height: i32,
    stride: i32,
    format: i32,
    scan0: *mut u8,
    bitmap: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(bitmap) {
        return GP_INVALID_PARAMETER;
    }
    *bitmap = ptr::null_mut();
    if width <= 0 || height <= 0 {
        return GP_INVALID_PARAMETER;
    }
    let row_bytes = if stride != 0 {
        stride.unsigned_abs() as usize
    } else {
        (width as usize).saturating_mul(4)
    };
    let Some(byte_len) = row_bytes.checked_mul(height as usize) else {
        return GP_OUT_OF_MEMORY;
    };
    if byte_len > 256 * 1024 * 1024 {
        return GP_OUT_OF_MEMORY;
    }
    let mut pixels = vec![0u8; byte_len];
    if is_valid_ptr(scan0) && stride > 0 {
        ptr::copy_nonoverlapping(scan0, pixels.as_mut_ptr(), byte_len);
    }
    let bmp = Box::new(SandboxGdipBitmap {
        magic: GDIP_BITMAP_MAGIC,
        width,
        height,
        stride: if stride != 0 { stride } else { row_bytes as i32 },
        pixel_format: format,
        pixels,
    });
    let raw_bmp = Box::into_raw(bmp).cast::<c_void>();
    register_gdip_bitmap(raw_bmp);
    *bitmap = raw_bmp;
    GP_OK
});

b10_abi_fn!(pub hle_gdip_clone_image(
    image: *mut c_void,
    clone_image: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(clone_image) {
        return GP_INVALID_PARAMETER;
    }
    *clone_image = ptr::null_mut();
    if !is_valid_ptr(image) || !is_live_gdip_bitmap(image) {
        return GP_INVALID_PARAMETER;
    }
    let src = &*(image.cast::<SandboxGdipBitmap>());
    if src.magic != GDIP_BITMAP_MAGIC {
        return GP_INVALID_PARAMETER;
    }
    let cloned = Box::new(SandboxGdipBitmap {
        magic: GDIP_BITMAP_MAGIC,
        width: src.width,
        height: src.height,
        stride: src.stride,
        pixel_format: src.pixel_format,
        pixels: src.pixels.clone(),
    });
    let raw_clone = Box::into_raw(cloned).cast::<c_void>();
    register_gdip_bitmap(raw_clone);
    *clone_image = raw_clone;
    GP_OK
});

// ---- 9. shell32.dll!ILCombine (ordinal #25) ----

unsafe fn pidl_byte_len(pidl: *const u8, max_bytes: usize) -> usize {
    if !is_valid_ptr(pidl) {
        return 0;
    }
    let mut offset = 0usize;
    while offset + 2 <= max_bytes {
        let cb = ptr::read_unaligned(pidl.add(offset).cast::<u16>()) as usize;
        if cb == 0 {
            return offset;
        }
        offset = match offset.checked_add(cb) {
            Some(next) if next <= max_bytes => next,
            _ => return 0,
        };
    }
    0
}

b10_abi_fn!(pub hle_shell32_il_combine(pidl1: *const u8, pidl2: *const u8) -> *mut u8 {
    let len1 = pidl_byte_len(pidl1, 65_536);
    let len2 = pidl_byte_len(pidl2, 65_536);
    if !is_valid_ptr(pidl1) && !is_valid_ptr(pidl2) {
        return ptr::null_mut();
    }
    let Some(total) = len1.checked_add(len2).and_then(|n| n.checked_add(2)) else {
        return ptr::null_mut();
    };
    let out = super::default_os_ext()
        .com
        .task_mem_alloc(total, None)
        .cast::<u8>();
    if out.is_null() {
        return ptr::null_mut();
    }
    if len1 > 0 && is_valid_ptr(pidl1) {
        ptr::copy_nonoverlapping(pidl1, out, len1);
    }
    if len2 > 0 && is_valid_ptr(pidl2) {
        ptr::copy_nonoverlapping(pidl2, out.add(len1), len2);
    }
    ptr::write_unaligned(out.add(len1 + len2).cast::<u16>(), 0u16);
    out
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
        ("kernel32.dll" | "kernelbase.dll", "SetDllDirectoryW") => {
            hle_set_dll_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadErrorMode") => {
            hle_get_thread_error_mode as *const () as usize
        }
        ("gdi32.dll", "PatBlt") => hle_pat_blt as *const () as usize,
        ("user32.dll", "GetSysColorBrush") => hle_get_sys_color_brush as *const () as usize,
        ("user32.dll", "PostThreadMessageA") => hle_post_thread_message_a as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_statusfp") => hle_crt_statusfp as *const () as usize,
        ("msvcp140.dll", "_Lock_shared_ptr_spin_lock") => {
            hle_msvcp_lock_shared_ptr_spin_lock as *const () as usize
        }
        ("msvcp140.dll", "_Unlock_shared_ptr_spin_lock") => {
            hle_msvcp_unlock_shared_ptr_spin_lock as *const () as usize
        }
        ("gdiplus.dll", "GdipAlloc") => hle_gdip_alloc as *const () as usize,
        ("gdiplus.dll", "GdipFree") => hle_gdip_free as *const () as usize,
        ("gdiplus.dll", "GdipCreateBitmapFromScan0") => {
            hle_gdip_create_bitmap_from_scan0 as *const () as usize
        }
        ("gdiplus.dll", "GdipCloneImage") => hle_gdip_clone_image as *const () as usize,
        ("shell32.dll", "ILCombine" | "#25") => hle_shell32_il_combine as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry336_lookup_covers_all_batch10_exports() {
        let cases = [
            ("kernel32.dll", "SetDllDirectoryW"),
            ("kernelbase.dll", "SetDllDirectoryW"),
            ("kernel32.dll", "GetThreadErrorMode"),
            ("kernelbase.dll", "GetThreadErrorMode"),
            ("gdi32.dll", "PatBlt"),
            ("user32.dll", "GetSysColorBrush"),
            ("user32.dll", "PostThreadMessageA"),
            ("ucrtbase.dll", "_statusfp"),
            ("msvcrt.dll", "_statusfp"),
            ("msvcp140.dll", "_Lock_shared_ptr_spin_lock"),
            ("msvcp140.dll", "_Unlock_shared_ptr_spin_lock"),
            ("gdiplus.dll", "GdipAlloc"),
            ("gdiplus.dll", "GdipFree"),
            ("gdiplus.dll", "GdipCreateBitmapFromScan0"),
            ("gdiplus.dll", "GdipCloneImage"),
            ("shell32.dll", "ILCombine"),
            ("shell32.dll", "#25"),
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
    fn entry336_batch10_exports_behave_safely() {
        unsafe {
            assert_eq!(hle_set_dll_directory_w(ptr::null()), 1);
            let dir: Vec<u16> = "C:\\Temp\\libs\0".encode_utf16().collect();
            assert_eq!(hle_set_dll_directory_w(dir.as_ptr()), 1);
            assert_eq!(hle_set_dll_directory_w(ptr::null()), 1);
            assert_eq!(hle_get_thread_error_mode(), 0);
            assert_eq!(hle_pat_blt(ptr::null_mut(), 0, 0, 16, 16, 0x00F0_0021), 1);
            assert!(!hle_get_sys_color_brush(0).is_null());
            assert!(hle_get_sys_color_brush(99).is_null());
            assert_eq!(hle_crt_statusfp(), 0);

            hle_msvcp_lock_shared_ptr_spin_lock();
            assert!(SHARED_PTR_SPIN_LOCK.load(Ordering::Relaxed));
            hle_msvcp_unlock_shared_ptr_spin_lock();
            assert!(!SHARED_PTR_SPIN_LOCK.load(Ordering::Relaxed));

            let p = hle_gdip_alloc(64);
            assert!(!p.is_null());
            hle_gdip_free(p);

            let mut bmp = ptr::null_mut();
            let mut src_px = vec![0xAAu8; 4 * 4 * 4];
            assert_eq!(
                hle_gdip_create_bitmap_from_scan0(
                    4,
                    4,
                    16,
                    0x26200A,
                    src_px.as_mut_ptr(),
                    &mut bmp
                ),
                GP_OK
            );
            assert!(!bmp.is_null());
            let mut cloned = ptr::null_mut();
            assert_eq!(hle_gdip_clone_image(bmp, &mut cloned), GP_OK);
            assert!(!cloned.is_null());
            assert_ne!(bmp, cloned);
            // Foreign/invalid pointer must be rejected without dereferencing.
            assert_eq!(
                hle_gdip_clone_image(0xDEAD_BEEFusize as *mut c_void, &mut cloned),
                GP_INVALID_PARAMETER
            );
            assert!(cloned.is_null());
            assert!(try_dispose_gdip_bitmap(bmp));
            assert!(!try_dispose_gdip_bitmap(bmp));
            assert_eq!(
                super::super::gui_apps_batch2::hle_gdip_dispose_image(
                    0xDEAD_BEEFusize as *mut c_void
                ),
                GP_OK
            );
            assert_eq!(
                super::super::gui_apps_batch2::hle_gdip_dispose_image(cloned),
                GP_OK
            );
            assert!(!try_dispose_gdip_bitmap(cloned));

            // ILCombine concatenates two minimal PIDLs
            let pidl1: [u8; 6] = [4, 0, 1, 2, 0, 0];
            let pidl2: [u8; 5] = [3, 0, 9, 0, 0];
            let combined = hle_shell32_il_combine(pidl1.as_ptr(), pidl2.as_ptr());
            assert!(!combined.is_null());
            let out_slice = std::slice::from_raw_parts(combined, 9);
            assert_eq!(out_slice, &[4, 0, 1, 2, 3, 0, 9, 0, 0]);
            super::super::default_os_ext()
                .com
                .task_mem_free(combined.cast(), None);
        }
    }
}
