//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch44`) for Entry #906
//! (M12 Batch 44 real human-written Win64 app compatibility verification on Linux):
//! - `hasherezade/pe-sieve` `v0.4.1.1` (`BSD-2-Clause`, C++ Win32 PE scanner)
//! - `hasherezade/hollows_hunter` `v0.4.1.1` (`BSD-2-Clause`, C++ Win32 process scanner)
//! - `TeraTermProject/teraterm` `v5.7.3` (`BSD-3-Clause`, classic C/C++ Win32 terminal suite)
//! - `orbitalquark/textadept` `13.2` (`MIT`, C/Lua/Scintilla text editor CLI)
//! - `LIJI32/SameBoy` `v1.0.5` (`MIT`, C/SDL2 Win64 app)
//!
//! Exports implemented here (26 exports across 11 DLL groups, zero duplicates
//! with earlier batches; `imagehlp.dll` forwards 7 symbol exports to `dbghelp.dll`
//! in `mod.rs`, and `resolver.rs` adds ordinals `comctl32.dll!#6`, `oleaut32.dll!#418`,
//! and `xaudio2_9redist.dll!#1`):
//! - `advapi32.dll` (1): `RegDeleteTreeA`
//! - `comctl32.dll` (2): `CreatePropertySheetPageW`, `CreateStatusWindowA` (`#6`)
//! - `comdlg32.dll` (1): `GetFileTitleW`
//! - `crypt32.dll` (1): `CryptUnprotectMemory`
//! - `gdi32.dll` (5): `EnumFontFamiliesExA`, `GetBkColor`, `GetTextColor`,
//!   `SetROP2`, `SetWindowOrgEx`
//! - `gdiplus.dll` (2): `GdipCreateBitmapFromFile`, `GdipCreateBitmapFromFileICM`
//! - `kernel32.dll` / `kernelbase.dll` (5): `CreateSymbolicLinkA`,
//!   `K32GetMappedFileNameA`, `K32QueryWorkingSet`, `LocalLock`, `QueryDosDeviceA`
//! - `msvcrt.dll` / `ucrtbase.dll` (2): `_itow`, `vsprintf`
//! - `ntdll.dll` (2): `NtSetSystemInformation`, `ZwQueryInformationFile`
//! - `oleaut32.dll` (1): `OleLoadPicture` (`#418`)
//! - `user32.dll` (4): `CascadeWindows`, `CharNextA`, `CharPrevA`, `TileWindows`
//!
//! Zero external crates, pure Rust `std` only. Zero host filesystem, registry,
//! credential, or process inspection escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/nf-winreg-regdeletetreea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/prsht/nf-prsht-createpropertysheetpagew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commctrl/nf-commctrl-createstatuswindowa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commdlg/nf-commdlg-getfiletitlew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptunprotectmemory
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-enumfontfamiliesexa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-getbkcolor
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-gettextcolor
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-setrop2
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-setwindoworgex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/gdiplusheaders/nf-gdiplusheaders-bitmap-fromfile
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createsymboliclinka
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-getmappedfilenamea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-queryworkingset
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-locallock
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-querydosdevicea
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/itoa-itow
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/vsprintf-vsprintf-l-vswprintf-vswprintf-l-vswprintf-l
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntsetsysteminformation
// Spec: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-zwqueryinformationfile
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/olectl/nf-olectl-oleloadpicture
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-cascadewindows
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-charnexta
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-charpreva
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-tilewindows

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{
    default_os_ext, godot_msvcrt_gdi_final, gui_apps_batch4, lookup_win64_os_export,
    ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, E_FAIL, E_POINTER,
};
use crate::resolver::ImportResolution;

const ADVAPI32_DLL: &str = "advapi32.dll";
const COMCTL32_DLL: &str = "comctl32.dll";
const COMDLG32_DLL: &str = "comdlg32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const GDI32_DLL: &str = "gdi32.dll";
const GDIPLUS_DLL: &str = "gdiplus.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRT_DLL: &str = "ucrtbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_CSTR_SCAN: usize = 1 << 16;
const MAX_GDI_STATE_ENTRIES: usize = 512;
const ERROR_BAD_LENGTH: u32 = 24;
const STATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;
const STATUS_NOT_IMPLEMENTED: i32 = 0xC000_0002u32 as i32;
const GDI_CLR_INVALID: u32 = 0xFFFF_FFFF;
const GDI_WHITE_BRUSH_COLOR: u32 = 0x00FF_FFFF;
const R2_COPYPEN: i32 = 13;
const LF_FACESIZE: usize = 32;
const GP_INVALID_PARAMETER: i32 = 2;
const GP_FILE_NOT_FOUND: i32 = 10;
const PROPSHEET_HANDLE_BASE: usize = 0x4400_0001;
const TRUETYPE_FONTTYPE: u32 = 0x0004;

static NEXT_PROPSHEET_HANDLE: AtomicUsize = AtomicUsize::new(PROPSHEET_HANDLE_BASE);

#[cfg(target_arch = "x86_64")]
macro_rules! hcb44_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb44_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type RegDeleteTreeWFn = unsafe extern "win64" fn(usize, *const u16) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type RegDeleteTreeWFn = unsafe extern "system" fn(usize, *const u16) -> i32;

#[cfg(target_arch = "x86_64")]
type CreateWindowExAFn = unsafe extern "win64" fn(
    u32,
    *const u8,
    *const u8,
    u32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> *mut c_void;
#[cfg(not(target_arch = "x86_64"))]
type CreateWindowExAFn = unsafe extern "system" fn(
    u32,
    *const u8,
    *const u8,
    u32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> *mut c_void;

#[cfg(target_arch = "x86_64")]
type CreateSymbolicLinkWFn = unsafe extern "win64" fn(*const u16, *const u16, u32) -> u8;
#[cfg(not(target_arch = "x86_64"))]
type CreateSymbolicLinkWFn = unsafe extern "system" fn(*const u16, *const u16, u32) -> u8;

#[cfg(target_arch = "x86_64")]
type NtQueryInformationFileFn =
    unsafe extern "win64" fn(usize, *mut c_void, *mut c_void, u32, u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type NtQueryInformationFileFn =
    unsafe extern "system" fn(usize, *mut c_void, *mut c_void, u32, u32) -> i32;

#[cfg(target_arch = "x86_64")]
type FontEnumProcAFn = unsafe extern "win64" fn(*const u8, *const u8, u32, isize) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type FontEnumProcAFn = unsafe extern "system" fn(*const u8, *const u8, u32, isize) -> i32;

#[derive(Copy, Clone, Debug)]
struct DcState {
    bk_color: u32,
    text_color: u32,
    rop2: i32,
    win_org_x: i32,
    win_org_y: i32,
}

impl Default for DcState {
    fn default() -> Self {
        Self {
            bk_color: GDI_WHITE_BRUSH_COLOR,
            text_color: 0,
            rop2: R2_COPYPEN,
            win_org_x: 0,
            win_org_y: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
struct LogFontA {
    lf_height: i32,
    lf_width: i32,
    lf_escapement: i32,
    lf_orientation: i32,
    lf_weight: i32,
    lf_italic: u8,
    lf_underline: u8,
    lf_strike_out: u8,
    lf_char_set: u8,
    lf_out_precision: u8,
    lf_clip_precision: u8,
    lf_quality: u8,
    lf_pitch_and_family: u8,
    lf_face_name: [u8; LF_FACESIZE],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct TextMetricA {
    tm_height: i32,
    tm_ascent: i32,
    tm_descent: i32,
    tm_internal_leading: i32,
    tm_external_leading: i32,
    tm_ave_char_width: i32,
    tm_max_char_width: i32,
    tm_weight: i32,
    tm_overhang: i32,
    tm_digitized_aspect_x: i32,
    tm_digitized_aspect_y: i32,
    tm_first_char: u8,
    tm_last_char: u8,
    tm_default_char: u8,
    tm_break_char: u8,
    tm_italic: u8,
    tm_underlined: u8,
    tm_struck_out: u8,
    tm_pitch_and_family: u8,
    tm_char_set: u8,
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn dc_states() -> &'static Mutex<BTreeMap<usize, DcState>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, DcState>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn with_dc_state_mut<R>(hdc: usize, f: impl FnOnce(&mut DcState) -> R) -> R {
    let mut map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= MAX_GDI_STATE_ENTRIES && !map.contains_key(&hdc) {
        if let Some((&oldest, _)) = map.iter().next() {
            map.remove(&oldest);
        }
    }
    let entry = map.entry(hdc).or_default();
    f(entry)
}

unsafe fn read_cstr_lossy(ptr: *const u8, limit: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..limit {
        let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

unsafe fn read_utf16_lossy(ptr: *const u16, limit: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..limit {
        let ch = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if ch == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(ch);
    }
    Some(String::from_utf16_lossy(&units))
}

fn to_utf16z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

// ---- 1. `advapi32.dll` ----

// `LSTATUS RegDeleteTreeA(HKEY hKey, LPCSTR lpSubKey)`
hcb44_abi_fn!(pub hle_reg_delete_tree_a(h_key: usize, lp_sub_key: *const u8) -> i32 {
    let Some(addr) = lookup_win64_os_export(ADVAPI32_DLL, "RegDeleteTreeW") else {
        return ERROR_INVALID_PARAMETER as i32;
    };
    let delete_w: RegDeleteTreeWFn = unsafe { std::mem::transmute(addr as usize) };
    if lp_sub_key.is_null() {
        return unsafe { delete_w(h_key, ptr::null()) };
    }
    let Some(sub_key) = (unsafe { read_cstr_lossy(lp_sub_key, 4096) }) else {
        return ERROR_INVALID_PARAMETER as i32;
    };
    let wide = to_utf16z(&sub_key);
    unsafe { delete_w(h_key, wide.as_ptr()) }
});

// ---- 2. `comctl32.dll` ----

// `HPROPSHEETPAGE CreatePropertySheetPageW(LPCPROPSHEETPAGEW constPropSheetPagePointer)`
hcb44_abi_fn!(pub hle_create_property_sheet_page_w(lp_psp: *const u32) -> *mut c_void {
    if !is_valid_ptr(lp_psp) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let dw_size = unsafe { ptr::read_unaligned(lp_psp) };
    if dw_size < 40 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let handle = NEXT_PROPSHEET_HANDLE.fetch_add(1, Ordering::Relaxed);
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

// `HWND CreateStatusWindowA(LONG style, LPCSTR lpszText, HWND hwndParent, UINT wID)` (ordinal `#6`)
hcb44_abi_fn!(pub hle_create_status_window_a(
    style: i32,
    lpsz_text: *const u8,
    hwnd_parent: *mut c_void,
    w_id: u32,
) -> *mut c_void {
    let Some(addr) = lookup_win64_os_export(USER32_DLL, "CreateWindowExA") else {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    };
    let create_ex: CreateWindowExAFn = unsafe { std::mem::transmute(addr as usize) };
    let class_name = b"msctls_statusbar32\0";
    unsafe {
        create_ex(
            0,
            class_name.as_ptr(),
            lpsz_text,
            style as u32,
            0,
            0,
            0,
            0,
            hwnd_parent,
            (w_id as usize) as *mut c_void,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
});

// ---- 3. `comdlg32.dll` ----

// `short GetFileTitleW(LPCWSTR lpszFile, LPWSTR Buf, WORD cchSize)`
hcb44_abi_fn!(pub hle_get_file_title_w(
    lpsz_file: *const u16,
    buf: *mut u16,
    cch_size: u16,
) -> i16 {
    let Some(path) = (unsafe { read_utf16_lossy(lpsz_file, 4096) }) else {
        return -1;
    };
    if path.is_empty() || path.ends_with(['\\', '/']) {
        return -1;
    }
    let title = path.rsplit(['\\', '/', ':']).next().unwrap_or("");
    let units: Vec<u16> = title.encode_utf16().collect();
    let needed = units.len().saturating_add(1);
    if cch_size == 0 || !is_valid_mut_ptr(buf) || (cch_size as usize) < needed {
        return needed.min(i16::MAX as usize) as i16;
    }
    for (i, &u) in units.iter().enumerate() {
        unsafe { ptr::write_unaligned(buf.add(i), u) };
    }
    unsafe { ptr::write_unaligned(buf.add(units.len()), 0) };
    0
});

// ---- 4. `crypt32.dll` ----

// `BOOL CryptUnprotectMemory(LPVOID pDataIn, DWORD cbDataIn, DWORD dwFlags)`
hcb44_abi_fn!(pub hle_crypt_unprotect_memory(
    p_data_in: *mut u8,
    cb_data_in: u32,
    dw_flags: u32,
) -> i32 {
    // `gui_apps_batch4::hle_crypt_protect_memory` is a symmetric XOR keystream transform.
    unsafe { gui_apps_batch4::hle_crypt_protect_memory(p_data_in, cb_data_in, dw_flags) }
});

// ---- 5. `gdi32.dll` ----

// `int EnumFontFamiliesExA(HDC hdc, LPLOGFONTA lpLogfont, FONTENUMPROCA lpProc, LPARAM lParam, DWORD dwFlags)`
hcb44_abi_fn!(pub hle_enum_font_families_ex_a(
    hdc: *mut c_void,
    _lp_logfont: *const c_void,
    lp_proc: *const c_void,
    l_param: isize,
    _dw_flags: u32,
) -> i32 {
    if hdc.is_null() || !is_valid_ptr(lp_proc) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let callback: FontEnumProcAFn = unsafe { std::mem::transmute(lp_proc) };
    let faces = [
        ("Consolas", 0x31u8, 400),
        ("Courier New", 0x31u8, 400),
        ("Segoe UI", 0x22u8, 400),
        ("Arial", 0x22u8, 400),
    ];
    let mut last_ret = 1i32;
    for (name, pitch, weight) in faces {
        let mut lf = LogFontA {
            lf_height: 16,
            lf_width: 0,
            lf_escapement: 0,
            lf_orientation: 0,
            lf_weight: weight,
            lf_italic: 0,
            lf_underline: 0,
            lf_strike_out: 0,
            lf_char_set: 0,
            lf_out_precision: 3,
            lf_clip_precision: 2,
            lf_quality: 1,
            lf_pitch_and_family: pitch,
            lf_face_name: [0; LF_FACESIZE],
        };
        let bytes = name.as_bytes();
        let copy_len = bytes.len().min(LF_FACESIZE - 1);
        lf.lf_face_name[..copy_len].copy_from_slice(&bytes[..copy_len]);
        let tm = TextMetricA {
            tm_height: 16,
            tm_ascent: 13,
            tm_descent: 3,
            tm_internal_leading: 2,
            tm_external_leading: 0,
            tm_ave_char_width: 8,
            tm_max_char_width: 12,
            tm_weight: weight,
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
            tm_pitch_and_family: pitch,
            tm_char_set: 0,
        };
        last_ret = unsafe {
            callback(
                (&lf as *const LogFontA).cast::<u8>(),
                (&tm as *const TextMetricA).cast::<u8>(),
                TRUETYPE_FONTTYPE,
                l_param,
            )
        };
        if last_ret == 0 {
            break;
        }
    }
    set_last_error(ERROR_SUCCESS);
    last_ret
});

// `COLORREF GetBkColor(HDC hdc)`
hcb44_abi_fn!(pub hle_get_bk_color(hdc: *mut c_void) -> u32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return GDI_CLR_INVALID;
    }
    let val = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(hdc as usize))
        .map_or(GDI_WHITE_BRUSH_COLOR, |s| s.bk_color);
    set_last_error(ERROR_SUCCESS);
    val
});

// `COLORREF GetTextColor(HDC hdc)`
hcb44_abi_fn!(pub hle_get_text_color(hdc: *mut c_void) -> u32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return GDI_CLR_INVALID;
    }
    let val = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(hdc as usize))
        .map_or(0, |s| s.text_color);
    set_last_error(ERROR_SUCCESS);
    val
});

// `int SetROP2(HDC hdc, int rop2)`
hcb44_abi_fn!(pub hle_set_rop2(hdc: *mut c_void, rop2: i32) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let prev = with_dc_state_mut(hdc as usize, |s| {
        let old = s.rop2;
        s.rop2 = rop2;
        old
    });
    set_last_error(ERROR_SUCCESS);
    prev
});

// `BOOL SetWindowOrgEx(HDC hdc, int x, int y, LPPOINT lppt)`
hcb44_abi_fn!(pub hle_set_window_org_ex(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    lppt: *mut [i32; 2],
) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let (old_x, old_y) = with_dc_state_mut(hdc as usize, |s| {
        let prev = (s.win_org_x, s.win_org_y);
        s.win_org_x = x;
        s.win_org_y = y;
        prev
    });
    if is_valid_mut_ptr(lppt) {
        unsafe { ptr::write_unaligned(lppt, [old_x, old_y]) };
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 6. `gdiplus.dll` ----

// `GpStatus GdipCreateBitmapFromFile(GDIPCONST WCHAR* filename, GpBitmap **bitmap)`
hcb44_abi_fn!(pub hle_gdip_create_bitmap_from_file(
    filename: *const u16,
    bitmap: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(bitmap) {
        return GP_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(bitmap, ptr::null_mut()) };
    if unsafe { read_utf16_lossy(filename, 4096) }.is_none() {
        return GP_INVALID_PARAMETER;
    }
    GP_FILE_NOT_FOUND
});

// `GpStatus GdipCreateBitmapFromFileICM(GDIPCONST WCHAR* filename, GpBitmap **bitmap)`
hcb44_abi_fn!(pub hle_gdip_create_bitmap_from_file_icm(
    filename: *const u16,
    bitmap: *mut *mut c_void,
) -> i32 {
    unsafe { hle_gdip_create_bitmap_from_file(filename, bitmap) }
});

// ---- 7. `kernel32.dll` / `kernelbase.dll` ----

// `BOOLEAN CreateSymbolicLinkA(LPCSTR lpSymlinkFileName, LPCSTR lpTargetFileName, DWORD dwFlags)`
hcb44_abi_fn!(pub hle_create_symbolic_link_a(
    lp_symlink_file_name: *const u8,
    lp_target_file_name: *const u8,
    dw_flags: u32,
) -> u8 {
    let Some(link) = (unsafe { read_cstr_lossy(lp_symlink_file_name, 4096) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(target) = (unsafe { read_cstr_lossy(lp_target_file_name, 4096) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(addr) = lookup_win64_os_export(KERNEL32_DLL, "CreateSymbolicLinkW") else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let create_w: CreateSymbolicLinkWFn = unsafe { std::mem::transmute(addr as usize) };
    let link_w = to_utf16z(&link);
    let target_w = to_utf16z(&target);
    unsafe { create_w(link_w.as_ptr(), target_w.as_ptr(), dw_flags) }
});

// `DWORD K32GetMappedFileNameA(HANDLE hProcess, LPVOID lpv, LPSTR lpFilename, DWORD nSize)`
hcb44_abi_fn!(pub hle_k32_get_mapped_file_name_a(
    h_process: *mut c_void,
    _lpv: *mut c_void,
    lp_filename: *mut u8,
    n_size: u32,
) -> u32 {
    if is_valid_mut_ptr(lp_filename) && n_size > 0 {
        unsafe { ptr::write_unaligned(lp_filename, 0) };
    }
    if h_process.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
    }
    0
});

// `BOOL K32QueryWorkingSet(HANDLE hProcess, PVOID pv, DWORD cb)`
hcb44_abi_fn!(pub hle_k32_query_working_set(
    h_process: *mut c_void,
    pv: *mut c_void,
    cb: u32,
) -> i32 {
    if h_process.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(pv) || (cb as usize) < std::mem::size_of::<usize>() {
        set_last_error(ERROR_BAD_LENGTH);
        return 0;
    }
    // Sandboxed: report 0 working set entries without reading host process pages.
    unsafe { ptr::write_unaligned(pv.cast::<usize>(), 0) };
    set_last_error(ERROR_SUCCESS);
    1
});

// `LPVOID LocalLock(HLOCAL hMem)`
hcb44_abi_fn!(pub hle_local_lock(h_mem: *mut c_void) -> *mut c_void {
    if h_mem.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    }
    // Matches `LMEM_FIXED` semantics alongside `LocalSize` / `LocalUnlock`.
    set_last_error(ERROR_SUCCESS);
    h_mem
});

// `DWORD QueryDosDeviceA(LPCSTR lpDeviceName, LPSTR lpTargetPath, DWORD ucchMax)`
hcb44_abi_fn!(pub hle_query_dos_device_a(
    lp_device_name: *const u8,
    lp_target_path: *mut u8,
    ucch_max: u32,
) -> u32 {
    if !is_valid_mut_ptr(lp_target_path) || ucch_max == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let payload: Vec<u8> = if lp_device_name.is_null() {
        b"C:\0D:\0T:\0\0".to_vec()
    } else {
        let Some(dev) = (unsafe { read_cstr_lossy(lp_device_name, 256) }) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let target = match dev.to_ascii_uppercase().as_str() {
            "C:" => "\\Device\\HarddiskVolume1",
            "D:" => "\\Device\\HarddiskVolume2",
            "T:" => "\\Device\\AnotherLayerTemp",
            _ => {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
        };
        let mut out = target.as_bytes().to_vec();
        out.push(0);
        out.push(0);
        out
    };
    if payload.len() > ucch_max as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(payload.as_ptr(), lp_target_path, payload.len()) };
    set_last_error(ERROR_SUCCESS);
    payload.len() as u32
});

// ---- 8. `msvcrt.dll` / `ucrtbase.dll` ----

fn format_i32_radix_wide(value: i32, radix: i32) -> String {
    if !(2..=36).contains(&radix) {
        return String::new();
    }
    let r = radix as u32;
    let negative = radix == 10 && value < 0;
    let mut n = if negative {
        (value as i64).unsigned_abs() as u32
    } else {
        value as u32
    };
    if n == 0 {
        return "0".to_string();
    }
    let mut digits = Vec::new();
    while n > 0 {
        let rem = (n % r) as u8;
        let ch = if rem < 10 {
            (b'0' + rem) as char
        } else {
            (b'a' + (rem - 10)) as char
        };
        digits.push(ch);
        n /= r;
    }
    if negative {
        digits.push('-');
    }
    digits.into_iter().rev().collect()
}

// `wchar_t* _itow(int value, wchar_t* buffer, int radix)`
hcb44_abi_fn!(pub hle_itow(value: i32, buffer: *mut u16, radix: i32) -> *mut u16 {
    if !is_valid_mut_ptr(buffer) {
        return ptr::null_mut();
    }
    let formatted = format_i32_radix_wide(value, radix);
    let mut pos = 0usize;
    for unit in formatted.encode_utf16() {
        unsafe { ptr::write_unaligned(buffer.add(pos), unit) };
        pos += 1;
    }
    unsafe { ptr::write_unaligned(buffer.add(pos), 0) };
    buffer
});

// `int vsprintf(char* buffer, const char* format, va_list argptr)`
hcb44_abi_fn!(pub hle_vsprintf(
    buffer: *mut u8,
    format: *const u8,
    argptr: *const u64,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || !is_valid_ptr(format) {
        return -1;
    }
    let Some(fmt_str) = (unsafe { read_cstr_lossy(format, MAX_CSTR_SCAN) }) else {
        return -1;
    };
    let mut arg_idx = 0usize;
    let formatted = godot_msvcrt_gdi_final::format_printf_with_reader(&fmt_str, false, || {
        if !is_valid_ptr(argptr) {
            return None;
        }
        let v = unsafe { ptr::read_unaligned(argptr.add(arg_idx)) };
        arg_idx += 1;
        Some(v)
    });
    let bytes = formatted.as_bytes();
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        ptr::write_unaligned(buffer.add(bytes.len()), 0);
    }
    bytes.len() as i32
});

// ---- 9. `ntdll.dll` ----

// `NTSTATUS NtSetSystemInformation(SYSTEM_INFORMATION_CLASS class, PVOID info, ULONG len)`
hcb44_abi_fn!(pub hle_nt_set_system_information(
    _info_class: u32,
    _info: *mut c_void,
    _len: u32,
) -> i32 {
    // Sandboxed: never allow mutating host kernel/system information.
    STATUS_ACCESS_DENIED
});

// `NTSTATUS ZwQueryInformationFile(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, FILE_INFORMATION_CLASS)`
hcb44_abi_fn!(pub hle_zw_query_information_file(
    file_handle: usize,
    io_status_block: *mut c_void,
    file_information: *mut c_void,
    length: u32,
    file_information_class: u32,
) -> i32 {
    let Some(addr) = lookup_win64_os_export(NTDLL_DLL, "NtQueryInformationFile") else {
        return STATUS_NOT_IMPLEMENTED;
    };
    let query: NtQueryInformationFileFn = unsafe { std::mem::transmute(addr as usize) };
    unsafe {
        query(
            file_handle,
            io_status_block,
            file_information,
            length,
            file_information_class,
        )
    }
});

// ---- 10. `oleaut32.dll` (ordinal `#418`) ----

// `HRESULT OleLoadPicture(LPSTREAM lpstream, LONG lSize, BOOL fRunmode, REFIID riid, LPVOID *lplpvObj)`
hcb44_abi_fn!(pub hle_ole_load_picture(
    lpstream: *mut c_void,
    _l_size: i32,
    _f_runmode: i32,
    riid: *const c_void,
    lplpv_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(lplpv_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(lplpv_obj, ptr::null_mut()) };
    if lpstream.is_null() || riid.is_null() {
        return E_POINTER;
    }
    E_FAIL
});

// ---- 11. `user32.dll` ----

// `WORD CascadeWindows(HWND hwndParent, UINT wHow, const RECT *lpRect, UINT cKids, const HWND *lpKids)`
hcb44_abi_fn!(pub hle_cascade_windows(
    _hwnd_parent: *mut c_void,
    _w_how: u32,
    _lp_rect: *const c_void,
    _c_kids: u32,
    _lp_kids: *const *mut c_void,
) -> u16 {
    0
});

// `LPSTR CharNextA(LPCSTR lpsz)`
hcb44_abi_fn!(pub hle_char_next_a(lpsz: *const u8) -> *mut u8 {
    if !is_valid_ptr(lpsz) {
        return ptr::null_mut();
    }
    let ch = unsafe { ptr::read_unaligned(lpsz) };
    if ch == 0 {
        lpsz as *mut u8
    } else {
        unsafe { lpsz.add(1) as *mut u8 }
    }
});

// `LPSTR CharPrevA(LPCSTR lpszStart, LPCSTR lpszCurrent)`
hcb44_abi_fn!(pub hle_char_prev_a(lpsz_start: *const u8, lpsz_current: *const u8) -> *mut u8 {
    if !is_valid_ptr(lpsz_current) {
        return ptr::null_mut();
    }
    if !is_valid_ptr(lpsz_start) || (lpsz_current as usize) <= (lpsz_start as usize) {
        return lpsz_start as *mut u8;
    }
    unsafe { lpsz_current.sub(1) as *mut u8 }
});

// `WORD TileWindows(HWND hwndParent, UINT wHow, const RECT *lpRect, UINT cKids, const HWND *lpKids)`
hcb44_abi_fn!(pub hle_tile_windows(
    _hwnd_parent: *mut c_void,
    _w_how: u32,
    _lp_rect: *const c_void,
    _c_kids: u32,
    _lp_kids: *const *mut c_void,
) -> u16 {
    0
});

/// Resolves a `human_cpp_batch44` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "RegDeleteTreeA") => hle_reg_delete_tree_a as *const () as usize,
        (COMCTL32_DLL, "CreatePropertySheetPageW") => {
            hle_create_property_sheet_page_w as *const () as usize
        }
        (COMCTL32_DLL, "CreateStatusWindowA") => hle_create_status_window_a as *const () as usize,
        (COMDLG32_DLL, "GetFileTitleW") => hle_get_file_title_w as *const () as usize,
        (CRYPT32_DLL, "CryptUnprotectMemory") => hle_crypt_unprotect_memory as *const () as usize,
        (GDI32_DLL, "EnumFontFamiliesExA") => hle_enum_font_families_ex_a as *const () as usize,
        (GDI32_DLL, "GetBkColor") => hle_get_bk_color as *const () as usize,
        (GDI32_DLL, "GetTextColor") => hle_get_text_color as *const () as usize,
        (GDI32_DLL, "SetROP2") => hle_set_rop2 as *const () as usize,
        (GDI32_DLL, "SetWindowOrgEx") => hle_set_window_org_ex as *const () as usize,
        (GDIPLUS_DLL, "GdipCreateBitmapFromFile") => {
            hle_gdip_create_bitmap_from_file as *const () as usize
        }
        (GDIPLUS_DLL, "GdipCreateBitmapFromFileICM") => {
            hle_gdip_create_bitmap_from_file_icm as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateSymbolicLinkA") => {
            hle_create_symbolic_link_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32GetMappedFileNameA") => {
            hle_k32_get_mapped_file_name_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32QueryWorkingSet") => {
            hle_k32_query_working_set as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LocalLock") => hle_local_lock as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "QueryDosDeviceA") => {
            hle_query_dos_device_a as *const () as usize
        }
        (MSVCRT_DLL | UCRT_DLL, "_itow") => hle_itow as *const () as usize,
        (MSVCRT_DLL | UCRT_DLL, "vsprintf") => hle_vsprintf as *const () as usize,
        (NTDLL_DLL, "NtSetSystemInformation") => {
            hle_nt_set_system_information as *const () as usize
        }
        (NTDLL_DLL, "ZwQueryInformationFile") => {
            hle_zw_query_information_file as *const () as usize
        }
        (OLEAUT32_DLL, "OleLoadPicture") => hle_ole_load_picture as *const () as usize,
        (USER32_DLL, "CascadeWindows") => hle_cascade_windows as *const () as usize,
        (USER32_DLL, "CharNextA") => hle_char_next_a as *const () as usize,
        (USER32_DLL, "CharPrevA") => hle_char_prev_a as *const () as usize,
        (USER32_DLL, "TileWindows") => hle_tile_windows as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch44` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::resolve_ordinal_symbol;

    fn utf16z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn batch44_exports_and_ordinals_resolve() {
        let ordinals = [
            ("comctl32.dll", 6, "CreateStatusWindowA"),
            ("oleaut32.dll", 418, "OleLoadPicture"),
            ("xaudio2_9redist.dll", 1, "XAudio2Create"),
        ];
        for (dll, ord, name) in ordinals {
            assert_eq!(resolve_ordinal_symbol(dll, ord), Some(name));
        }

        let expected = [
            (ADVAPI32_DLL, "RegDeleteTreeA"),
            (COMCTL32_DLL, "CreatePropertySheetPageW"),
            (COMCTL32_DLL, "CreateStatusWindowA"),
            (COMDLG32_DLL, "GetFileTitleW"),
            (CRYPT32_DLL, "CryptUnprotectMemory"),
            (GDI32_DLL, "EnumFontFamiliesExA"),
            (GDI32_DLL, "GetBkColor"),
            (GDI32_DLL, "GetTextColor"),
            (GDI32_DLL, "SetROP2"),
            (GDI32_DLL, "SetWindowOrgEx"),
            (GDIPLUS_DLL, "GdipCreateBitmapFromFile"),
            (GDIPLUS_DLL, "GdipCreateBitmapFromFileICM"),
            (KERNEL32_DLL, "CreateSymbolicLinkA"),
            (KERNEL32_DLL, "K32GetMappedFileNameA"),
            (KERNEL32_DLL, "K32QueryWorkingSet"),
            (KERNEL32_DLL, "LocalLock"),
            (KERNEL32_DLL, "QueryDosDeviceA"),
            (MSVCRT_DLL, "_itow"),
            (MSVCRT_DLL, "vsprintf"),
            (UCRT_DLL, "_itow"),
            (NTDLL_DLL, "NtSetSystemInformation"),
            (NTDLL_DLL, "ZwQueryInformationFile"),
            (OLEAUT32_DLL, "OleLoadPicture"),
            (USER32_DLL, "CascadeWindows"),
            (USER32_DLL, "CharNextA"),
            (USER32_DLL, "CharPrevA"),
            (USER32_DLL, "TileWindows"),
        ];
        for (dll, sym) in expected {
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
    fn comdlg_crypt_gdi_kernel_crt_user_behavior() {
        let mut path = utf16z("T:\\dir\\sample.txt");
        let mut out = vec![0u16; 32];
        unsafe {
            assert_eq!(
                hle_get_file_title_w(path.as_ptr(), out.as_mut_ptr(), out.len() as u16),
                0
            );
            let end = out.iter().position(|&c| c == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&out[..end]), "sample.txt");
            assert_eq!(
                hle_get_file_title_w(path.as_mut_ptr(), ptr::null_mut(), 0),
                11
            );

            let mut secret = *b"0123456789abcdef";
            let orig = secret;
            assert_eq!(
                gui_apps_batch4::hle_crypt_protect_memory(secret.as_mut_ptr(), 16, 0),
                1
            );
            assert_ne!(secret, orig);
            assert_eq!(hle_crypt_unprotect_memory(secret.as_mut_ptr(), 16, 0), 1);
            assert_eq!(secret, orig);

            let fake_dc = 0x1234_9000usize as *mut c_void;
            assert_eq!(hle_get_bk_color(ptr::null_mut()), GDI_CLR_INVALID);
            assert_eq!(hle_get_bk_color(fake_dc), GDI_WHITE_BRUSH_COLOR);
            assert_eq!(hle_get_text_color(fake_dc), 0);
            assert_eq!(hle_set_rop2(fake_dc, 7), R2_COPYPEN);
            assert_eq!(hle_set_rop2(fake_dc, R2_COPYPEN), 7);
            let mut prev = [0i32; 2];
            assert_eq!(hle_set_window_org_ex(fake_dc, 12, -34, &mut prev), 1);
            assert_eq!(prev, [0, 0]);
            assert_eq!(hle_set_window_org_ex(fake_dc, 0, 0, &mut prev), 1);
            assert_eq!(prev, [12, -34]);

            let mut bmp: *mut c_void = 0x1usize as *mut c_void;
            assert_eq!(
                hle_gdip_create_bitmap_from_file(path.as_ptr(), &mut bmp),
                GP_FILE_NOT_FOUND
            );
            assert!(bmp.is_null());

            let mut ws = 99usize;
            assert_eq!(
                hle_k32_query_working_set(
                    fake_dc,
                    (&mut ws as *mut usize).cast::<c_void>(),
                    std::mem::size_of::<usize>() as u32,
                ),
                1
            );
            assert_eq!(ws, 0);
            assert_eq!(hle_local_lock(fake_dc), fake_dc);
            assert!(hle_local_lock(ptr::null_mut()).is_null());

            let mut dos_buf = vec![0u8; 64];
            let n = hle_query_dos_device_a(
                c"T:".as_ptr().cast::<u8>(),
                dos_buf.as_mut_ptr(),
                dos_buf.len() as u32,
            );
            assert!(n > 0);
            assert!(dos_buf.starts_with(b"\\Device\\AnotherLayerTemp\0\0"));

            let mut wnum = vec![0u16; 32];
            assert!(!hle_itow(-42, wnum.as_mut_ptr(), 10).is_null());
            let wend = wnum.iter().position(|&c| c == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&wnum[..wend]), "-42");
            assert!(!hle_itow(255, wnum.as_mut_ptr(), 16).is_null());
            let wend2 = wnum.iter().position(|&c| c == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&wnum[..wend2]), "ff");

            let mut fmt_out = vec![0u8; 64];
            let args = [42u64, c"ok".as_ptr() as u64];
            let written = hle_vsprintf(
                fmt_out.as_mut_ptr(),
                c"v=%d %s".as_ptr().cast::<u8>(),
                args.as_ptr(),
            );
            assert_eq!(written, 7);
            assert_eq!(&fmt_out[..7], b"v=42 ok");

            assert_eq!(
                hle_nt_set_system_information(0, ptr::null_mut(), 0),
                STATUS_ACCESS_DENIED
            );
            let mut pic: *mut c_void = 0x1usize as *mut c_void;
            assert_eq!(
                hle_ole_load_picture(ptr::null_mut(), 0, 0, ptr::null(), &mut pic),
                E_POINTER
            );
            assert!(pic.is_null());

            let text = b"AB\0";
            let next = hle_char_next_a(text.as_ptr());
            assert_eq!(next as usize, text.as_ptr() as usize + 1);
            let prev_p = hle_char_prev_a(text.as_ptr(), next);
            assert_eq!(prev_p as usize, text.as_ptr() as usize);
            assert_eq!(
                hle_cascade_windows(ptr::null_mut(), 0, ptr::null(), 0, ptr::null()),
                0
            );
            assert_eq!(
                hle_tile_windows(ptr::null_mut(), 0, ptr::null(), 0, ptr::null()),
                0
            );
        }
    }
}
