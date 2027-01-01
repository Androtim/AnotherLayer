//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch43`) for Entry #903
//! (M12 Batch 43 real human-written Win64 app compatibility verification on Linux):
//! - `microsoft/winfile` `v10.4.0.0` (`MIT`, C Win32 classic Windows File Manager)
//!
//! Exports implemented here (24 new exports across 8 DLL groups, zero duplicates
//! with earlier batches; `oleaut32.dll!#185` maps to existing `VariantTimeToSystemTime`):
//! - `api-ms-win-crt-string-l1-1-0.dll` / `ucrtbase.dll` (2):
//!   `_wcslwr_s`, `wcsncat_s`
//! - `comctl32.dll` (2, ordinals `#2` and `#4`):
//!   `MenuHelp`, `GetEffectiveClientRect`
//! - `gdi32.dll` (2):
//!   `GetLayout`, `SetLayout`
//! - `kernel32.dll` / `kernelbase.dll` (6):
//!   `GetProfileStringW`, `LocalSize`, `LocalUnlock`, `SetThreadLocale`,
//!   `VerLanguageNameW`, `WriteProfileStringW`
//! - `ole32.dll` / `combase.dll` (1):
//!   `CoLockObjectExternal`
//! - `oleaut32.dll` (1, ordinal `#94`):
//!   `VarDateFromStr`
//! - `shell32.dll` (3, ordinals `#42` and `#66` plus named export):
//!   `IsLFNDriveW`, `IsNetDrive`, `SHFormatDrive`
//! - `user32.dll` (7):
//!   `DefFrameProcW`, `DefMDIChildProcW`, `DragObject`, `GetClassNameA`,
//!   `GetScrollPos`, `SetWindowsHookW`, `TranslateMDISysAccel`
//!
//! Zero external crates, pure Rust `std` only. Zero host filesystem, registry, or
//! drive-format escapes.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/strlwr-s-wcslwr-s-mbslwr-s-strlwr-s-l-wcslwr-s-l-mbslwr-s-l
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/strncat-s-strncat-s-l-wcsncat-s-wcsncat-s-l-mbsncat-s-mbsncat-s-l
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commctrl/nf-commctrl-menuhelp
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commctrl/nf-commctrl-geteffectiveclientrect
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-getlayout
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-setlayout
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getprofilestringw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-writeprofilestringw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-localsize
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-localunlock
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-setthreadlocale
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winver/nf-winver-verlanguagenamew
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-colockobjectexternal
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/oleauto/nf-oleauto-vardatefromstr
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlobj_core/nf-shlobj_core-shformatdrive
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-defframeprocw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-defmdichildprocw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-dragobject
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getclassnamea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getscrollpos
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowshookw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-translatemdisysaccel

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{
    default_os_ext, lookup_win64_os_export, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, E_INVALIDARG, E_POINTER, S_OK,
};
use crate::resolver::ImportResolution;

const UCRT_DLL: &str = "ucrtbase.dll";
const COMCTL32_DLL: &str = "comctl32.dll";
const GDI32_DLL: &str = "gdi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const OLE32_DLL: &str = "ole32.dll";
const COMBASE_DLL: &str = "combase.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";
const SHELL32_DLL: &str = "shell32.dll";
const USER32_DLL: &str = "user32.dll";

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;
const CRT_TRUNCATE: usize = usize::MAX;
const GDI_ERROR: u32 = u32::MAX;
const DISP_E_TYPEMISMATCH: i32 = 0x8002_0005u32 as i32;
const SHFMT_CANCEL: u32 = 0xFFFF_FFFDu32;
const SIF_POS: u32 = 0x0004;
const DEFAULT_LCID: u32 = 0x0409;
const MAX_GDI_LAYOUTS: usize = 512;
const MAX_PROFILE_ENTRIES: usize = 512;
const MAX_COM_LOCKS: usize = 1024;
const MAX_CSTR_SCAN: usize = 1 << 20;
const HOOK_HANDLE_BASE: usize = 0x4300_0001;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb43_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb43_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type DefWndProcFn = unsafe extern "win64" fn(*mut c_void, u32, usize, isize) -> isize;
#[cfg(not(target_arch = "x86_64"))]
type DefWndProcFn = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;

#[cfg(target_arch = "x86_64")]
type GetClassNameWFn = unsafe extern "win64" fn(*mut c_void, *mut u16, i32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type GetClassNameWFn = unsafe extern "system" fn(*mut c_void, *mut u16, i32) -> i32;

#[cfg(target_arch = "x86_64")]
type GetClientRectFn = unsafe extern "win64" fn(*mut c_void, *mut [i32; 4]) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type GetClientRectFn = unsafe extern "system" fn(*mut c_void, *mut [i32; 4]) -> i32;

#[cfg(target_arch = "x86_64")]
type GetScrollInfoFn = unsafe extern "win64" fn(*mut c_void, i32, *mut ScrollInfo) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type GetScrollInfoFn = unsafe extern "system" fn(*mut c_void, i32, *mut ScrollInfo) -> i32;

#[cfg(target_arch = "x86_64")]
type SetWindowsHookExWFn =
    unsafe extern "win64" fn(i32, *const c_void, *mut c_void, u32) -> *mut c_void;
#[cfg(not(target_arch = "x86_64"))]
type SetWindowsHookExWFn =
    unsafe extern "system" fn(i32, *const c_void, *mut c_void, u32) -> *mut c_void;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
struct ScrollInfo {
    cb_size: u32,
    f_mask: u32,
    n_min: i32,
    n_max: i32,
    n_page: u32,
    n_pos: i32,
    n_track_pos: i32,
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

#[inline]
fn gdi_layouts() -> &'static Mutex<BTreeMap<usize, u32>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, u32>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[inline]
fn profile_store() -> &'static Mutex<BTreeMap<(String, String), String>> {
    static MAP: OnceLock<Mutex<BTreeMap<(String, String), String>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[inline]
fn com_external_locks() -> &'static Mutex<BTreeMap<usize, u32>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, u32>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

static NEXT_HOOK_HANDLE: AtomicUsize = AtomicUsize::new(HOOK_HANDLE_BASE);

thread_local! {
    static THREAD_LOCALE_LCID: Cell<u32> = const { Cell::new(DEFAULT_LCID) };
}

unsafe fn read_utf16_lossy(ptr: *const u16, limit: usize) -> Option<String> {
    if ptr.is_null() {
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

unsafe fn write_utf16_bounded(dst: *mut u16, cap: usize, value: &str) -> u32 {
    if dst.is_null() || cap == 0 {
        return 0;
    }
    let max_units = cap - 1;
    let mut written = 0usize;
    for unit in value.encode_utf16() {
        if written >= max_units {
            break;
        }
        unsafe { ptr::write_unaligned(dst.add(written), unit) };
        written += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(written), 0) };
    written as u32
}

// ---- 1. `api-ms-win-crt-string-l1-1-0.dll` / `ucrtbase.dll` ----

// `errno_t _wcslwr_s(wchar_t *str, size_t numberOfElements)`
hcb43_abi_fn!(pub hle_wcslwr_s(str_buf: *mut u16, number_of_elements: usize) -> i32 {
    if str_buf.is_null() || number_of_elements == 0 {
        return EINVAL;
    }
    let mut len = None;
    for i in 0..number_of_elements.min(MAX_CSTR_SCAN) {
        let ch = unsafe { ptr::read_unaligned(str_buf.add(i)) };
        if ch == 0 {
            len = Some(i);
            break;
        }
    }
    let Some(str_len) = len else {
        unsafe { ptr::write_unaligned(str_buf, 0) };
        return EINVAL;
    };
    for i in 0..str_len {
        let unit = unsafe { ptr::read_unaligned(str_buf.add(i)) };
        let lower = if let Some(ch) = char::from_u32(u32::from(unit)) {
            let mut it = ch.to_lowercase();
            let first = it.next().unwrap_or(ch);
            if it.next().is_none() && u32::from(first) <= u16::MAX as u32 {
                first as u16
            } else {
                unit
            }
        } else {
            unit
        };
        unsafe { ptr::write_unaligned(str_buf.add(i), lower) };
    }
    0
});

// `errno_t wcsncat_s(wchar_t *strDest, size_t numberOfElements, const wchar_t *strSource, size_t count)`
hcb43_abi_fn!(pub hle_wcsncat_s(
    dst: *mut u16,
    dst_len: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_len == 0 {
        return EINVAL;
    }
    if count != 0 && src.is_null() {
        unsafe { ptr::write_unaligned(dst, 0) };
        return EINVAL;
    }
    let mut cur = None;
    for i in 0..dst_len.min(MAX_CSTR_SCAN) {
        let ch = unsafe { ptr::read_unaligned(dst.add(i)) };
        if ch == 0 {
            cur = Some(i);
            break;
        }
    }
    let Some(mut pos) = cur else {
        unsafe { ptr::write_unaligned(dst, 0) };
        return EINVAL;
    };
    if count == 0 || src.is_null() {
        return 0;
    }
    let truncate = count == CRT_TRUNCATE;
    let max_copy = if truncate { usize::MAX } else { count };
    let mut copied = 0usize;
    while copied < max_copy {
        let ch = unsafe { ptr::read_unaligned(src.add(copied)) };
        if ch == 0 {
            unsafe { ptr::write_unaligned(dst.add(pos), 0) };
            return 0;
        }
        if pos + 1 >= dst_len {
            if truncate {
                unsafe { ptr::write_unaligned(dst.add(pos), 0) };
                return STRUNCATE;
            }
            unsafe { ptr::write_unaligned(dst, 0) };
            return ERANGE;
        }
        unsafe { ptr::write_unaligned(dst.add(pos), ch) };
        pos += 1;
        copied += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(pos), 0) };
    0
});

// ---- 2. `comctl32.dll` (ordinals `#2` and `#4`) ----

// `void MenuHelp(UINT uMsg, WPARAM wParam, LPARAM lParam, HMENU hMainMenu, HINSTANCE hInst, HWND hwndStatus, UINT *lpwIDs)`
hcb43_abi_fn!(pub hle_menu_help(
    _u_msg: u32,
    _w_param: usize,
    _l_param: isize,
    _h_main_menu: *mut c_void,
    _h_inst: *mut c_void,
    _hwnd_status: *mut c_void,
    _lpw_ids: *const u32,
) -> () {
    // Sandboxed headless status-bar menu help handler; no host window mutation.
});

// `void GetEffectiveClientRect(HWND hWnd, LPRECT lprc, const INT *lpInfo)`
hcb43_abi_fn!(pub hle_get_effective_client_rect(
    hwnd: *mut c_void,
    lprc: *mut [i32; 4],
    lp_info: *const i32,
) -> () {
    if lprc.is_null() {
        return;
    }
    unsafe { ptr::write_unaligned(lprc, [0, 0, 0, 0]) };
    if hwnd.is_null() {
        return;
    }
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "GetClientRect") {
        let get_rect: GetClientRectFn = unsafe { std::mem::transmute(addr as usize) };
        let _ = unsafe { get_rect(hwnd, lprc) };
    }
    if !lp_info.is_null() {
        // Walk (flag, control_id) pairs up to a bounded limit; headless mode has no child bars to subtract.
        for i in 0..64 {
            let show = unsafe { ptr::read_unaligned(lp_info.add(i * 2)) };
            let ctrl_id = unsafe { ptr::read_unaligned(lp_info.add(i * 2 + 1)) };
            if show == 0 && ctrl_id == 0 {
                break;
            }
        }
    }
});

// ---- 3. `gdi32.dll` ----

// `DWORD GetLayout(HDC hdc)`
hcb43_abi_fn!(pub hle_get_layout(hdc: *mut c_void) -> u32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return GDI_ERROR;
    }
    let layout = gdi_layouts()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(hdc as usize))
        .copied()
        .unwrap_or(0);
    set_last_error(ERROR_SUCCESS);
    layout
});

// `DWORD SetLayout(HDC hdc, DWORD l)`
hcb43_abi_fn!(pub hle_set_layout(hdc: *mut c_void, layout: u32) -> u32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return GDI_ERROR;
    }
    let mut map = gdi_layouts()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= MAX_GDI_LAYOUTS && !map.contains_key(&(hdc as usize)) {
        if let Some((&oldest, _)) = map.iter().next() {
            map.remove(&oldest);
        }
    }
    let prev = map.insert(hdc as usize, layout).unwrap_or(0);
    set_last_error(ERROR_SUCCESS);
    prev
});

// ---- 4. `kernel32.dll` / `kernelbase.dll` ----

fn write_multi_sz(dst: *mut u16, cap: usize, items: &[String]) -> u32 {
    if dst.is_null() || cap == 0 {
        return 0;
    }
    if cap == 1 {
        unsafe { ptr::write_unaligned(dst, 0) };
        return 0;
    }
    if cap == 2 {
        unsafe {
            ptr::write_unaligned(dst, 0);
            ptr::write_unaligned(dst.add(1), 0);
        }
        return 0;
    }
    let max_units = cap - 2;
    let mut pos = 0usize;
    for item in items {
        for unit in item.encode_utf16() {
            if pos >= max_units {
                unsafe {
                    ptr::write_unaligned(dst.add(pos), 0);
                    ptr::write_unaligned(dst.add(pos + 1), 0);
                }
                return pos as u32;
            }
            unsafe { ptr::write_unaligned(dst.add(pos), unit) };
            pos += 1;
        }
        if pos >= max_units {
            unsafe {
                ptr::write_unaligned(dst.add(pos), 0);
                ptr::write_unaligned(dst.add(pos + 1), 0);
            }
            return pos as u32;
        }
        unsafe { ptr::write_unaligned(dst.add(pos), 0) };
        pos += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(pos), 0) };
    pos as u32
}

// `DWORD GetProfileStringW(LPCWSTR lpAppName, LPCWSTR lpKeyName, LPCWSTR lpDefault, LPWSTR lpReturnedString, DWORD nSize)`
hcb43_abi_fn!(pub hle_get_profile_string_w(
    lp_app_name: *const u16,
    lp_key_name: *const u16,
    lp_default: *const u16,
    lp_returned_string: *mut u16,
    n_size: u32,
) -> u32 {
    if lp_returned_string.is_null() || n_size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cap = n_size as usize;
    let section = unsafe { read_utf16_lossy(lp_app_name, 4096) }.map(|s| s.to_ascii_lowercase());
    let key = unsafe { read_utf16_lossy(lp_key_name, 4096) }.map(|s| s.to_ascii_lowercase());
    let map = profile_store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_last_error(ERROR_SUCCESS);
    match (section, key) {
        (None, _) => {
            let mut sections: Vec<String> = map.keys().map(|(s, _)| s.clone()).collect();
            sections.sort();
            sections.dedup();
            write_multi_sz(lp_returned_string, cap, &sections)
        }
        (Some(sec), None) => {
            let keys: Vec<String> = map
                .keys()
                .filter(|(s, _)| *s == sec)
                .map(|(_, k)| k.clone())
                .collect();
            write_multi_sz(lp_returned_string, cap, &keys)
        }
        (Some(sec), Some(k)) => {
            if let Some(val) = map.get(&(sec, k)) {
                unsafe { write_utf16_bounded(lp_returned_string, cap, val) }
            } else {
                let def = unsafe { read_utf16_lossy(lp_default, 4096) }.unwrap_or_default();
                let trimmed = def.trim_end_matches(' ');
                unsafe { write_utf16_bounded(lp_returned_string, cap, trimmed) }
            }
        }
    }
});

// `BOOL WriteProfileStringW(LPCWSTR lpAppName, LPCWSTR lpKeyName, LPCWSTR lpString)`
hcb43_abi_fn!(pub hle_write_profile_string_w(
    lp_app_name: *const u16,
    lp_key_name: *const u16,
    lp_string: *const u16,
) -> i32 {
    let Some(section) = (unsafe { read_utf16_lossy(lp_app_name, 4096) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let sec = section.to_ascii_lowercase();
    let mut map = profile_store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let key = unsafe { read_utf16_lossy(lp_key_name, 4096) }.map(|s| s.to_ascii_lowercase());
    let val = unsafe { read_utf16_lossy(lp_string, 16384) };
    match (key, val) {
        (None, _) => {
            map.retain(|(s, _), _| *s != sec);
        }
        (Some(k), None) => {
            map.remove(&(sec, k));
        }
        (Some(k), Some(v)) => {
            let entry_key = (sec, k);
            if map.len() >= MAX_PROFILE_ENTRIES && !map.contains_key(&entry_key) {
                if let Some((oldest, _)) = map.iter().next().map(|(kk, vv)| (kk.clone(), vv.len()))
                {
                    map.remove(&oldest);
                }
            }
            map.insert(entry_key, v);
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `SIZE_T LocalSize(HLOCAL hMem)`
hcb43_abi_fn!(pub hle_local_size(h_mem: *const c_void) -> usize {
    default_os_ext().godot_kernel32_batch6.global_size(h_mem)
});

// `BOOL LocalUnlock(HLOCAL hMem)`
hcb43_abi_fn!(pub hle_local_unlock(h_mem: *mut c_void) -> i32 {
    if h_mem.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    // `LMEM_FIXED` pointers always report lock count 0 (`FALSE` with `ERROR_SUCCESS`).
    0
});

// `BOOL SetThreadLocale(LCID Locale)`
hcb43_abi_fn!(pub hle_set_thread_locale(locale: u32) -> i32 {
    if locale == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    THREAD_LOCALE_LCID.with(|cell| cell.set(locale));
    set_last_error(ERROR_SUCCESS);
    1
});

// `DWORD VerLanguageNameW(DWORD wLang, LPWSTR szLang, DWORD cchLang)`
hcb43_abi_fn!(pub hle_ver_language_name_w(
    w_lang: u32,
    sz_lang: *mut u16,
    cch_lang: u32,
) -> u32 {
    if sz_lang.is_null() || cch_lang == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let name = match w_lang & 0xFFFF {
        0x0000 => "Language Neutral",
        0x0407 => "German (Germany)",
        0x0409 => "English (United States)",
        0x040A => "Spanish (Spain)",
        0x040C => "French (France)",
        0x0410 => "Italian (Italy)",
        0x0411 => "Japanese (Japan)",
        0x0416 => "Portuguese (Brazil)",
        0x0419 => "Russian (Russia)",
        0x0804 => "Chinese (Simplified, China)",
        0x0809 => "English (United Kingdom)",
        _ => "English (United States)",
    };
    set_last_error(ERROR_SUCCESS);
    unsafe { write_utf16_bounded(sz_lang, cch_lang as usize, name) }
});

// ---- 5. `ole32.dll` / `combase.dll` ----

// `HRESULT CoLockObjectExternal(LPUNKNOWN pUnk, BOOL fLock, BOOL fLastUnlockReleases)`
hcb43_abi_fn!(pub hle_co_lock_object_external(
    p_unk: *mut c_void,
    f_lock: i32,
    _f_last_unlock_releases: i32,
) -> i32 {
    if p_unk.is_null() {
        return E_INVALIDARG;
    }
    let key = p_unk as usize;
    let mut map = com_external_locks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if f_lock != 0 {
        if map.len() >= MAX_COM_LOCKS && !map.contains_key(&key) {
            if let Some((&oldest, _)) = map.iter().next() {
                map.remove(&oldest);
            }
        }
        let count = map.entry(key).or_insert(0);
        *count = count.saturating_add(1);
    } else if let Some(count) = map.get_mut(&key) {
        if *count <= 1 {
            map.remove(&key);
        } else {
            *count -= 1;
        }
    }
    S_OK
});

// ---- 6. `oleaut32.dll` (ordinal `#94`) ----

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn ymd_to_ole_date(year: i32, month: u32, day: u32, hour: u32, min: u32, sec: u32) -> Option<f64> {
    if !(100..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
        || hour > 23
        || min > 59
        || sec > 59
    {
        return None;
    }
    // Howard Hinnant civil-from-days inverse anchored at OLE epoch 1899-12-30.
    let y = year - i32::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let unix_days = i64::from(era) * 146_097 + doe as i64 - 719_468;
    // Days between 1899-12-30 and 1970-01-01 = 25569.
    let whole_days = unix_days + 25_569;
    let frac = (f64::from(hour) * 3600.0 + f64::from(min) * 60.0 + f64::from(sec)) / 86_400.0;
    if whole_days >= 0 {
        Some(whole_days as f64 + frac)
    } else {
        Some(whole_days as f64 - frac)
    }
}

fn parse_ole_date_str(input: &str) -> Option<f64> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split_whitespace();
    let date_part = parts.next()?;
    let time_part = parts.next();
    if parts.next().is_some() {
        return None;
    }
    let (year, month, day) = if date_part.contains('-') {
        let mut it = date_part.split('-');
        let y: i32 = it.next()?.parse().ok()?;
        let m: u32 = it.next()?.parse().ok()?;
        let d: u32 = it.next()?.parse().ok()?;
        if it.next().is_some() {
            return None;
        }
        (y, m, d)
    } else if date_part.contains('/') {
        let mut it = date_part.split('/');
        let m: u32 = it.next()?.parse().ok()?;
        let d: u32 = it.next()?.parse().ok()?;
        let y: i32 = it.next()?.parse().ok()?;
        if it.next().is_some() {
            return None;
        }
        (y, m, d)
    } else {
        return None;
    };
    let (hour, min, sec) = if let Some(tp) = time_part {
        let mut it = tp.split(':');
        let h: u32 = it.next()?.parse().ok()?;
        let mn: u32 = it.next()?.parse().ok()?;
        let s: u32 = it.next().unwrap_or("0").parse().ok()?;
        if it.next().is_some() {
            return None;
        }
        (h, mn, s)
    } else {
        (0, 0, 0)
    };
    ymd_to_ole_date(year, month, day, hour, min, sec)
}

// `HRESULT VarDateFromStr(LPCOLESTR strIn, LCID lcid, ULONG dwFlags, DATE *pdateOut)`
hcb43_abi_fn!(pub hle_var_date_from_str(
    str_in: *const u16,
    _lcid: u32,
    _dw_flags: u32,
    pdate_out: *mut f64,
) -> i32 {
    if pdate_out.is_null() {
        return E_POINTER;
    }
    let Some(text) = (unsafe { read_utf16_lossy(str_in, 256) }) else {
        return E_INVALIDARG;
    };
    let Some(date) = parse_ole_date_str(&text) else {
        return DISP_E_TYPEMISMATCH;
    };
    unsafe { ptr::write_unaligned(pdate_out, date) };
    S_OK
});

// ---- 7. `shell32.dll` (ordinals `#42` and `#66` plus `SHFormatDrive`) ----

// `BOOL IsLFNDriveW(LPCWSTR pszPath)`
hcb43_abi_fn!(pub hle_is_lfn_drive_w(psz_path: *const u16) -> i32 {
    if psz_path.is_null() {
        0
    } else {
        1
    }
});

// `int IsNetDrive(int iDrive)`
hcb43_abi_fn!(pub hle_is_net_drive(_i_drive: i32) -> i32 {
    0
});

// `DWORD SHFormatDrive(HWND hwnd, UINT drive, UINT fmtID, UINT options)`
hcb43_abi_fn!(pub hle_sh_format_drive(
    _hwnd: *mut c_void,
    _drive: u32,
    _fmt_id: u32,
    _options: u32,
) -> u32 {
    // Sandboxed: never format any host or guest drive.
    SHFMT_CANCEL
});

// ---- 8. `user32.dll` ----

unsafe fn call_def_window_proc_w(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "DefWindowProcW") {
        let def_proc: DefWndProcFn = unsafe { std::mem::transmute(addr as usize) };
        return unsafe { def_proc(hwnd, u_msg, w_param, l_param) };
    }
    0
}

// `LRESULT DefFrameProcW(HWND hWnd, HWND hWndMDIClient, UINT uMsg, WPARAM wParam, LPARAM lParam)`
hcb43_abi_fn!(pub hle_def_frame_proc_w(
    hwnd: *mut c_void,
    _hwnd_mdi_client: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    unsafe { call_def_window_proc_w(hwnd, u_msg, w_param, l_param) }
});

// `LRESULT DefMDIChildProcW(HWND hWnd, UINT uMsg, WPARAM wParam, LPARAM lParam)`
hcb43_abi_fn!(pub hle_def_mdi_child_proc_w(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    unsafe { call_def_window_proc_w(hwnd, u_msg, w_param, l_param) }
});

// `DWORD DragObject(HWND hwndParent, HWND hwndFrom, UINT fmt, ULONG_PTR data, HCURSOR hcur)`
hcb43_abi_fn!(pub hle_drag_object(
    _hwnd_parent: *mut c_void,
    _hwnd_from: *mut c_void,
    _fmt: u32,
    _data: usize,
    _hcur: *mut c_void,
) -> u32 {
    0
});

// `int GetClassNameA(HWND hWnd, LPSTR lpClassName, int nMaxCount)`
hcb43_abi_fn!(pub hle_get_class_name_a(
    hwnd: *mut c_void,
    lp_class_name: *mut u8,
    n_max_count: i32,
) -> i32 {
    if lp_class_name.is_null() || n_max_count <= 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(addr) = lookup_win64_os_export(USER32_DLL, "GetClassNameW") else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let get_w: GetClassNameWFn = unsafe { std::mem::transmute(addr as usize) };
    let mut wide = vec![0u16; (n_max_count as usize).min(512)];
    let copied = unsafe { get_w(hwnd, wide.as_mut_ptr(), wide.len() as i32) };
    if copied <= 0 {
        return 0;
    }
    let text = String::from_utf16_lossy(&wide[..(copied as usize).min(wide.len())]);
    let bytes = text.as_bytes();
    let max_bytes = (n_max_count - 1) as usize;
    let take = bytes.len().min(max_bytes);
    for (i, &b) in bytes[..take].iter().enumerate() {
        unsafe { ptr::write_unaligned(lp_class_name.add(i), b) };
    }
    unsafe { ptr::write_unaligned(lp_class_name.add(take), 0) };
    take as i32
});

// `int GetScrollPos(HWND hWnd, int nBar)`
hcb43_abi_fn!(pub hle_get_scroll_pos(hwnd: *mut c_void, n_bar: i32) -> i32 {
    if hwnd.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let Some(addr) = lookup_win64_os_export(USER32_DLL, "GetScrollInfo") else {
        return 0;
    };
    let get_si: GetScrollInfoFn = unsafe { std::mem::transmute(addr as usize) };
    let mut si = ScrollInfo {
        cb_size: std::mem::size_of::<ScrollInfo>() as u32,
        f_mask: SIF_POS,
        ..ScrollInfo::default()
    };
    if unsafe { get_si(hwnd, n_bar, &mut si) } != 0 {
        si.n_pos
    } else {
        0
    }
});

// `HHOOK SetWindowsHookW(int nFilterType, HOOKPROC pfnFilterProc)`
hcb43_abi_fn!(pub hle_set_windows_hook_w(
    n_filter_type: i32,
    pfn_filter_proc: *const c_void,
) -> *mut c_void {
    if pfn_filter_proc.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "SetWindowsHookExW") {
        let set_ex: SetWindowsHookExWFn = unsafe { std::mem::transmute(addr as usize) };
        let h = unsafe { set_ex(n_filter_type, pfn_filter_proc, ptr::null_mut(), 1) };
        if !h.is_null() {
            return h;
        }
    }
    let handle = NEXT_HOOK_HANDLE.fetch_add(1, Ordering::Relaxed);
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

// `BOOL TranslateMDISysAccel(HWND hWndClient, LPMSG lpMsg)`
hcb43_abi_fn!(pub hle_translate_mdi_sys_accel(
    _hwnd_client: *mut c_void,
    _lp_msg: *const c_void,
) -> i32 {
    0
});

/// Resolves a `human_cpp_batch43` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (UCRT_DLL, "_wcslwr_s") => hle_wcslwr_s as *const () as usize,
        (UCRT_DLL, "wcsncat_s") => hle_wcsncat_s as *const () as usize,
        (COMCTL32_DLL, "MenuHelp") => hle_menu_help as *const () as usize,
        (COMCTL32_DLL, "GetEffectiveClientRect") => {
            hle_get_effective_client_rect as *const () as usize
        }
        (GDI32_DLL, "GetLayout") => hle_get_layout as *const () as usize,
        (GDI32_DLL, "SetLayout") => hle_set_layout as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetProfileStringW") => {
            hle_get_profile_string_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WriteProfileStringW") => {
            hle_write_profile_string_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LocalSize") => hle_local_size as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "LocalUnlock") => hle_local_unlock as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "SetThreadLocale") => {
            hle_set_thread_locale as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "VerLanguageNameW") => {
            hle_ver_language_name_w as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, "CoLockObjectExternal") => {
            hle_co_lock_object_external as *const () as usize
        }
        (OLEAUT32_DLL, "VarDateFromStr") => hle_var_date_from_str as *const () as usize,
        (SHELL32_DLL, "IsLFNDriveW") => hle_is_lfn_drive_w as *const () as usize,
        (SHELL32_DLL, "IsNetDrive") => hle_is_net_drive as *const () as usize,
        (SHELL32_DLL, "SHFormatDrive") => hle_sh_format_drive as *const () as usize,
        (USER32_DLL, "DefFrameProcW") => hle_def_frame_proc_w as *const () as usize,
        (USER32_DLL, "DefMDIChildProcW") => hle_def_mdi_child_proc_w as *const () as usize,
        (USER32_DLL, "DragObject") => hle_drag_object as *const () as usize,
        (USER32_DLL, "GetClassNameA") => hle_get_class_name_a as *const () as usize,
        (USER32_DLL, "GetScrollPos") => hle_get_scroll_pos as *const () as usize,
        (USER32_DLL, "SetWindowsHookW") => hle_set_windows_hook_w as *const () as usize,
        (USER32_DLL, "TranslateMDISysAccel") => hle_translate_mdi_sys_accel as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch43` export as `HleImplemented`.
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
    fn batch43_exports_and_ordinals_resolve() {
        let ordinals = [
            ("comctl32.dll", 2, "MenuHelp"),
            ("comctl32.dll", 4, "GetEffectiveClientRect"),
            ("oleaut32.dll", 94, "VarDateFromStr"),
            ("oleaut32.dll", 185, "VariantTimeToSystemTime"),
            ("shell32.dll", 42, "IsLFNDriveW"),
            ("shell32.dll", 66, "IsNetDrive"),
        ];
        for (dll, ord, name) in ordinals {
            assert_eq!(resolve_ordinal_symbol(dll, ord), Some(name));
        }

        let expected = [
            (UCRT_DLL, "_wcslwr_s"),
            (UCRT_DLL, "wcsncat_s"),
            (COMCTL32_DLL, "MenuHelp"),
            (COMCTL32_DLL, "GetEffectiveClientRect"),
            (GDI32_DLL, "GetLayout"),
            (GDI32_DLL, "SetLayout"),
            (KERNEL32_DLL, "GetProfileStringW"),
            (KERNELBASE_DLL, "WriteProfileStringW"),
            (KERNEL32_DLL, "LocalSize"),
            (KERNELBASE_DLL, "LocalUnlock"),
            (KERNEL32_DLL, "SetThreadLocale"),
            (KERNEL32_DLL, "VerLanguageNameW"),
            (OLE32_DLL, "CoLockObjectExternal"),
            (COMBASE_DLL, "CoLockObjectExternal"),
            (OLEAUT32_DLL, "VarDateFromStr"),
            (SHELL32_DLL, "IsLFNDriveW"),
            (SHELL32_DLL, "IsNetDrive"),
            (SHELL32_DLL, "SHFormatDrive"),
            (USER32_DLL, "DefFrameProcW"),
            (USER32_DLL, "DefMDIChildProcW"),
            (USER32_DLL, "DragObject"),
            (USER32_DLL, "GetClassNameA"),
            (USER32_DLL, "GetScrollPos"),
            (USER32_DLL, "SetWindowsHookW"),
            (USER32_DLL, "TranslateMDISysAccel"),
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
    fn wcslwr_s_and_wcsncat_s_behavior() {
        let mut buf = utf16z("WinFile_TEST");
        unsafe {
            assert_eq!(hle_wcslwr_s(ptr::null_mut(), 4), EINVAL);
            assert_eq!(hle_wcslwr_s(buf.as_mut_ptr(), 0), EINVAL);
            assert_eq!(hle_wcslwr_s(buf.as_mut_ptr(), buf.len()), 0);
        }
        assert_eq!(
            String::from_utf16_lossy(&buf[..buf.len() - 1]),
            "winfile_test"
        );

        let mut dst = vec![0u16; 8];
        let src_a = utf16z("abc");
        let src_b = utf16z("defghi");
        unsafe {
            assert_eq!(
                hle_wcsncat_s(dst.as_mut_ptr(), dst.len(), src_a.as_ptr(), 3),
                0
            );
            assert_eq!(
                hle_wcsncat_s(dst.as_mut_ptr(), dst.len(), src_b.as_ptr(), 6),
                ERANGE
            );
            assert_eq!(dst[0], 0);
            assert_eq!(
                hle_wcsncat_s(dst.as_mut_ptr(), dst.len(), src_a.as_ptr(), 3),
                0
            );
            assert_eq!(
                hle_wcsncat_s(dst.as_mut_ptr(), dst.len(), src_b.as_ptr(), CRT_TRUNCATE),
                STRUNCATE
            );
        }
        let end = dst.iter().position(|&c| c == 0).unwrap();
        assert_eq!(String::from_utf16_lossy(&dst[..end]), "abcdefg");
    }

    #[test]
    fn gdi_profile_verlang_ole_shell_and_date() {
        let fake_dc = 0x1234_5678usize as *mut c_void;
        unsafe {
            assert_eq!(hle_get_layout(ptr::null_mut()), GDI_ERROR);
            assert_eq!(hle_set_layout(fake_dc, 1), 0);
            assert_eq!(hle_get_layout(fake_dc), 1);
            assert_eq!(hle_set_layout(fake_dc, 0), 1);

            let sec = utf16z("batch43_sec");
            let key = utf16z("greeting");
            let val = utf16z("hello");
            let def = utf16z("fallback");
            let mut out = vec![0u16; 32];
            assert_eq!(
                hle_write_profile_string_w(sec.as_ptr(), key.as_ptr(), val.as_ptr()),
                1
            );
            let n = hle_get_profile_string_w(
                sec.as_ptr(),
                key.as_ptr(),
                def.as_ptr(),
                out.as_mut_ptr(),
                out.len() as u32,
            );
            assert_eq!(String::from_utf16_lossy(&out[..n as usize]), "hello");
            assert_eq!(
                hle_write_profile_string_w(sec.as_ptr(), key.as_ptr(), ptr::null()),
                1
            );
            let n2 = hle_get_profile_string_w(
                sec.as_ptr(),
                key.as_ptr(),
                def.as_ptr(),
                out.as_mut_ptr(),
                out.len() as u32,
            );
            assert_eq!(String::from_utf16_lossy(&out[..n2 as usize]), "fallback");

            let lang_len = hle_ver_language_name_w(0x0409, out.as_mut_ptr(), out.len() as u32);
            assert_eq!(
                String::from_utf16_lossy(&out[..lang_len as usize]),
                "English (United States)"
            );
            assert_eq!(hle_set_thread_locale(0x040C), 1);
            assert_eq!(hle_set_thread_locale(0), 0);

            assert_eq!(
                hle_co_lock_object_external(ptr::null_mut(), 1, 1),
                E_INVALIDARG
            );
            let unk = 0x5555_0000usize as *mut c_void;
            assert_eq!(hle_co_lock_object_external(unk, 1, 1), S_OK);
            assert_eq!(hle_co_lock_object_external(unk, 0, 1), S_OK);

            let iso = utf16z("1970-01-01 12:00:00");
            let mut date = -1.0f64;
            assert_eq!(
                hle_var_date_from_str(iso.as_ptr(), 0x0409, 0, &mut date),
                S_OK
            );
            assert!((date - 25_569.5).abs() < 1e-9);
            let bad = utf16z("2025-02-30");
            assert_eq!(
                hle_var_date_from_str(bad.as_ptr(), 0x0409, 0, &mut date),
                DISP_E_TYPEMISMATCH
            );

            let path = utf16z("T:\\test");
            assert_eq!(hle_is_lfn_drive_w(path.as_ptr()), 1);
            assert_eq!(hle_is_lfn_drive_w(ptr::null()), 0);
            assert_eq!(hle_is_net_drive(2), 0);
            assert_eq!(hle_sh_format_drive(ptr::null_mut(), 2, 0, 0), SHFMT_CANCEL);
            assert_eq!(hle_local_unlock(fake_dc), 0);
            assert_eq!(hle_local_size(ptr::null()), 0);
            assert_eq!(
                hle_drag_object(ptr::null_mut(), ptr::null_mut(), 0, 0, ptr::null_mut()),
                0
            );
            assert_eq!(hle_translate_mdi_sys_accel(ptr::null_mut(), ptr::null()), 0);
            assert!(!hle_set_windows_hook_w(0, 0x1000usize as *const c_void).is_null());
            assert!(hle_set_windows_hook_w(0, ptr::null()).is_null());
        }
    }
}
