//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch45`) for Entry #909
//! (M12 Batch 45 real human-written Win64 app compatibility verification on Linux):
//! - `Maximus5/ConEmu` `v23.07.24` (`BSD-3-Clause`, C++ Win32 terminal suite)
//! - `hasherezade/transacted_hollowing` `1.0` (`MIT`, C++ Win32 PE utility)
//!
//! Exports implemented here (25 exports across 7 DLL groups, zero duplicates
//! with earlier batches; `resolver.rs` adds ordinal `shell32.dll!#152` -> `ILGetSize`):
//! - `advapi32.dll` (3): `CreateProcessWithLogonW`, `CreateRestrictedToken`, `LogonUserW`
//! - `comctl32.dll` (1): `ImageList_SetOverlayImage`
//! - `gdi32.dll` (8): `AddFontResourceExW`, `CreatePolyPolygonRgn`, `GdiSetBatchLimit`,
//!   `GetRgnBox`, `GetTextExtentPointW`, `OffsetRgn`, `PlayEnhMetaFile`, `RemoveFontResourceExW`
//! - `kernel32.dll` / `kernelbase.dll` (5): `CreateFileTransactedW`, `IsBadStringPtrW`,
//!   `Wow64GetThreadContext`, `Wow64SetThreadContext`, `lstrcatA`
//! - `ktmw32.dll` (1): `RollbackTransaction`
//! - `shell32.dll` (1): `ILGetSize` (`#152`)
//! - `user32.dll` (6): `DeregisterShellHookWindow`, `DrawTextExW`, `GetGuiResources`,
//!   `RegisterShellHookWindow`, `ShowScrollBar`, `mouse_event`
//!
//! Zero external crates, pure Rust `std` only. Zero host filesystem, credential,
//! token, font, or input-injection escapes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createprocesswithlogonw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/nf-securitybaseapi-createrestrictedtoken
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-logonuserw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commctrl/nf-commctrl-imagelist_setoverlayimage
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-addfontresourceexw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-createpolypolygonrgn
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-gdisetbatchlimit
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-getrgnbox
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-gettextextentpointw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-offsetrgn
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-playenhmetafile
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-removefontresourceexw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createfiletransactedw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-isbadstringptrw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wow64apiset/nf-wow64apiset-wow64getthreadcontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wow64apiset/nf-wow64apiset-wow64setthreadcontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-lstrcata
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ktmw32/nf-ktmw32-rollbacktransaction
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlobj_core/nf-shlobj_core-ilgetsize
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-deregistershellhookwindow
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-drawtextexw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getguiresources
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-registershellhookwindow
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showscrollbar
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mouse_event

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{
    default_os_ext, lookup_win64_os_export, ERROR_ACCESS_DENIED, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;

const ADVAPI32_DLL: &str = "advapi32.dll";
const COMCTL32_DLL: &str = "comctl32.dll";
const GDI32_DLL: &str = "gdi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const KTMW32_DLL: &str = "ktmw32.dll";
const SHELL32_DLL: &str = "shell32.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_CSTR_SCAN: usize = 1 << 16;
const MAX_PIDL_BYTES: usize = 1 << 16;
const INVALID_HANDLE_VALUE: isize = -1;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_LOGON_FAILURE: u32 = 1326;
const RGN_ERROR: i32 = 0;
const NULLREGION: i32 = 1;
const DEFAULT_GDI_BATCH_LIMIT: u32 = 20;

static GDI_BATCH_LIMIT: AtomicU32 = AtomicU32::new(DEFAULT_GDI_BATCH_LIMIT);

#[cfg(target_arch = "x86_64")]
macro_rules! hcb45_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb45_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
type CreateRectRgnFn = unsafe extern "win64" fn(i32, i32, i32, i32) -> *mut c_void;
#[cfg(not(target_arch = "x86_64"))]
type CreateRectRgnFn = unsafe extern "system" fn(i32, i32, i32, i32) -> *mut c_void;

#[cfg(target_arch = "x86_64")]
type GetTextExtentPoint32WFn =
    unsafe extern "win64" fn(*mut c_void, *const u16, i32, *mut [i32; 2]) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type GetTextExtentPoint32WFn =
    unsafe extern "system" fn(*mut c_void, *const u16, i32, *mut [i32; 2]) -> i32;

#[cfg(target_arch = "x86_64")]
type DrawTextWFn =
    unsafe extern "win64" fn(*mut c_void, *const u16, i32, *mut [i32; 4], u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type DrawTextWFn =
    unsafe extern "system" fn(*mut c_void, *const u16, i32, *mut [i32; 4], u32) -> i32;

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

unsafe fn has_non_empty_utf16(ptr: *const u16, limit: usize) -> bool {
    if !is_valid_ptr(ptr) {
        return false;
    }
    let first = unsafe { ptr::read_unaligned(ptr) };
    if first == 0 {
        return false;
    }
    for i in 1..limit {
        if unsafe { ptr::read_unaligned(ptr.add(i)) } == 0 {
            return true;
        }
    }
    false
}

// ---- 1. `advapi32.dll` ----

// `BOOL CreateProcessWithLogonW(...)`
hcb45_abi_fn!(pub hle_create_process_with_logon_w(
    _lp_username: *const u16,
    _lp_domain: *const u16,
    _lp_password: *const u16,
    _dw_logon_flags: u32,
    _lp_application_name: *const u16,
    _lp_command_line: *mut u16,
    _dw_creation_flags: u32,
    _lp_environment: *mut c_void,
    _lp_current_directory: *const u16,
    _lp_startup_info: *const c_void,
    lp_process_information: *mut [usize; 4],
) -> i32 {
    if is_valid_mut_ptr(lp_process_information) {
        unsafe { ptr::write_unaligned(lp_process_information, [0; 4]) };
    }
    // Sandboxed: never authenticate or spawn processes under alternate host credentials.
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// `BOOL CreateRestrictedToken(HANDLE ExistingTokenHandle, DWORD Flags, ...)`
hcb45_abi_fn!(pub hle_create_restricted_token(
    existing_token_handle: *mut c_void,
    _flags: u32,
    _disable_sid_count: u32,
    _sids_to_disable: *const c_void,
    _delete_privilege_count: u32,
    _privileges_to_delete: *const c_void,
    _restricted_sid_count: u32,
    _sids_to_restrict: *const c_void,
    new_token_handle: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(new_token_handle) {
        unsafe { ptr::write_unaligned(new_token_handle, ptr::null_mut()) };
    }
    if existing_token_handle.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        // Sandboxed: never mint host security tokens.
        set_last_error(ERROR_ACCESS_DENIED);
    }
    0
});

// `BOOL LogonUserW(LPCWSTR, LPCWSTR, LPCWSTR, DWORD, DWORD, PHANDLE)`
hcb45_abi_fn!(pub hle_logon_user_w(
    _lpsz_username: *const u16,
    _lpsz_domain: *const u16,
    _lpsz_password: *const u16,
    _dw_logon_type: u32,
    _dw_logon_provider: u32,
    ph_token: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ph_token) {
        unsafe { ptr::write_unaligned(ph_token, ptr::null_mut()) };
    }
    // Sandboxed: never verify or authenticate against host credentials.
    set_last_error(ERROR_LOGON_FAILURE);
    0
});

// ---- 2. `comctl32.dll` ----

// `BOOL ImageList_SetOverlayImage(HIMAGELIST himl, int iImage, int iOverlay)`
hcb45_abi_fn!(pub hle_image_list_set_overlay_image(
    himl: *mut c_void,
    i_image: i32,
    i_overlay: i32,
) -> i32 {
    if himl.is_null() || i_image < 0 || !(1..=15).contains(&i_overlay) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. `gdi32.dll` ----

// `int AddFontResourceExW(LPCWSTR name, DWORD fl, PVOID res)`
hcb45_abi_fn!(pub hle_add_font_resource_ex_w(
    name: *const u16,
    _fl: u32,
    res: *mut c_void,
) -> i32 {
    if !res.is_null() || !(unsafe { has_non_empty_utf16(name, 4096) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: do not install or load host font files.
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

// `HRGN CreatePolyPolygonRgn(const POINT *pptl, const INT *pc, int cPoly, int iMode)`
hcb45_abi_fn!(pub hle_create_poly_polygon_rgn(
    pptl: *const [i32; 2],
    pc: *const i32,
    c_poly: i32,
    _i_mode: i32,
) -> *mut c_void {
    if !is_valid_ptr(pptl) || !is_valid_ptr(pc) || c_poly <= 0 || c_poly > 4096 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let Some(addr) = lookup_win64_os_export(GDI32_DLL, "CreateRectRgn") else {
        set_last_error(ERROR_NOT_SUPPORTED);
        return ptr::null_mut();
    };
    let create_rect: CreateRectRgnFn = unsafe { std::mem::transmute(addr as usize) };
    let first_count = unsafe { ptr::read_unaligned(pc) };
    if first_count <= 0 {
        return unsafe { create_rect(0, 0, 0, 0) };
    }
    let clamped = (first_count as usize).min(1024);
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for i in 0..clamped {
        let [x, y] = unsafe { ptr::read_unaligned(pptl.add(i)) };
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    unsafe { create_rect(min_x, min_y, max_x, max_y) }
});

// `DWORD GdiSetBatchLimit(DWORD dw)`
hcb45_abi_fn!(pub hle_gdi_set_batch_limit(dw: u32) -> u32 {
    let next = if dw == 0 {
        DEFAULT_GDI_BATCH_LIMIT
    } else {
        dw.min(1024)
    };
    set_last_error(ERROR_SUCCESS);
    GDI_BATCH_LIMIT.swap(next, Ordering::Relaxed)
});

// `int GetRgnBox(HRGN hrgn, LPRECT lprc)`
hcb45_abi_fn!(pub hle_get_rgn_box(hrgn: *mut c_void, lprc: *mut [i32; 4]) -> i32 {
    if hrgn.is_null() || !is_valid_mut_ptr(lprc) {
        set_last_error(ERROR_INVALID_HANDLE);
        return RGN_ERROR;
    }
    unsafe { ptr::write_unaligned(lprc, [0, 0, 0, 0]) };
    set_last_error(ERROR_SUCCESS);
    NULLREGION
});

// `BOOL GetTextExtentPointW(HDC hdc, LPCWSTR lpString, int c, LPSIZE lpsz)`
hcb45_abi_fn!(pub hle_get_text_extent_point_w(
    hdc: *mut c_void,
    lp_string: *const u16,
    c: i32,
    lpsz: *mut [i32; 2],
) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(lpsz) || c < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if let Some(addr) = lookup_win64_os_export(GDI32_DLL, "GetTextExtentPoint32W") {
        let ext32: GetTextExtentPoint32WFn = unsafe { std::mem::transmute(addr as usize) };
        return unsafe { ext32(hdc, lp_string, c, lpsz) };
    }
    unsafe { ptr::write_unaligned(lpsz, [c.saturating_mul(8), 16]) };
    set_last_error(ERROR_SUCCESS);
    1
});

// `int OffsetRgn(HRGN hrgn, int x, int y)`
hcb45_abi_fn!(pub hle_offset_rgn(hrgn: *mut c_void, _x: i32, _y: i32) -> i32 {
    if hrgn.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return RGN_ERROR;
    }
    set_last_error(ERROR_SUCCESS);
    NULLREGION
});

// `BOOL PlayEnhMetaFile(HDC hdc, HENHMETAFILE hmf, const RECT *lprect)`
hcb45_abi_fn!(pub hle_play_enh_meta_file(
    hdc: *mut c_void,
    hmf: *mut c_void,
    lprect: *const [i32; 4],
) -> i32 {
    if hdc.is_null() || hmf.is_null() || !is_valid_ptr(lprect) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL RemoveFontResourceExW(LPCWSTR name, DWORD fl, PVOID pdv)`
hcb45_abi_fn!(pub hle_remove_font_resource_ex_w(
    name: *const u16,
    _fl: u32,
    pdv: *mut c_void,
) -> i32 {
    if !pdv.is_null() || !(unsafe { has_non_empty_utf16(name, 4096) }) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    0
});

// ---- 4. `kernel32.dll` / `kernelbase.dll` ----

// `HANDLE CreateFileTransactedW(...)`
hcb45_abi_fn!(pub hle_create_file_transacted_w(
    _lp_file_name: *const u16,
    _dw_desired_access: u32,
    _dw_share_mode: u32,
    _lp_security_attributes: *const c_void,
    _dw_creation_disposition: u32,
    _dw_flags_and_attributes: u32,
    _h_template_file: isize,
    h_transaction: isize,
    _pus_mini_version: *const u16,
    _lp_extended_parameter: *mut c_void,
) -> isize {
    // Matches `gui_apps_batch14::hle_create_transaction` / `hle_commit_transaction`:
    // kernel NTFS transactions (TxF) are sandboxed out of host filesystem mutations.
    if h_transaction == 0 || h_transaction == INVALID_HANDLE_VALUE {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        set_last_error(ERROR_NOT_SUPPORTED);
    }
    INVALID_HANDLE_VALUE
});

// `BOOL IsBadStringPtrW(LPCWSTR lpsz, UINT_PTR ucchMax)`
hcb45_abi_fn!(pub hle_is_bad_string_ptr_w(lpsz: *const u16, ucch_max: usize) -> i32 {
    if ucch_max == 0 {
        return 0;
    }
    if !is_valid_ptr(lpsz) {
        return 1;
    }
    let scan_len = ucch_max.min(MAX_CSTR_SCAN);
    for i in 0..scan_len {
        let ch = unsafe { ptr::read_unaligned(lpsz.add(i)) };
        if ch == 0 {
            return 0;
        }
    }
    0
});

// `BOOL Wow64GetThreadContext(HANDLE hThread, PWOW64_CONTEXT lpContext)`
hcb45_abi_fn!(pub hle_wow64_get_thread_context(
    h_thread: *mut c_void,
    lp_context: *mut c_void,
) -> i32 {
    if h_thread.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(lp_context) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: WoW64 32-bit guest thread contexts are not supported in 64-bit mode.
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// `BOOL Wow64SetThreadContext(HANDLE hThread, const WOW64_CONTEXT *lpContext)`
hcb45_abi_fn!(pub hle_wow64_set_thread_context(
    h_thread: *mut c_void,
    lp_context: *const c_void,
) -> i32 {
    if h_thread.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_ptr(lp_context) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: never overwrite arbitrary thread contexts.
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// `LPSTR lstrcatA(LPSTR lpString1, LPCSTR lpString2)`
hcb45_abi_fn!(pub hle_lstrcat_a(lp_string1: *mut u8, lp_string2: *const u8) -> *mut u8 {
    if !is_valid_mut_ptr(lp_string1) {
        return ptr::null_mut();
    }
    if !is_valid_ptr(lp_string2) {
        return lp_string1;
    }
    let mut dst_len = 0usize;
    while dst_len < MAX_CSTR_SCAN {
        if unsafe { ptr::read_unaligned(lp_string1.add(dst_len)) } == 0 {
            break;
        }
        dst_len += 1;
    }
    if dst_len >= MAX_CSTR_SCAN {
        return lp_string1;
    }
    let remaining = MAX_CSTR_SCAN - dst_len - 1;
    let mut src_len = 0usize;
    while src_len < remaining {
        let b = unsafe { ptr::read_unaligned(lp_string2.add(src_len)) };
        unsafe { ptr::write_unaligned(lp_string1.add(dst_len + src_len), b) };
        if b == 0 {
            return lp_string1;
        }
        src_len += 1;
    }
    unsafe { ptr::write_unaligned(lp_string1.add(dst_len + src_len), 0) };
    lp_string1
});

// ---- 5. `ktmw32.dll` ----

// `BOOL RollbackTransaction(HANDLE TransactionHandle)`
hcb45_abi_fn!(pub hle_rollback_transaction(_transaction_handle: isize) -> i32 {
    // Matches `gui_apps_batch14::hle_commit_transaction`.
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// ---- 6. `shell32.dll` (ordinal `#152`) ----

// `UINT ILGetSize(PCUIDLIST_RELATIVE pidl)`
hcb45_abi_fn!(pub hle_il_get_size(pidl: *const u8) -> u32 {
    if !is_valid_ptr(pidl) {
        return 0;
    }
    let mut offset = 0usize;
    while offset + 2 <= MAX_PIDL_BYTES {
        let cb = unsafe { ptr::read_unaligned(pidl.add(offset).cast::<u16>()) } as usize;
        if cb == 0 {
            return (offset + 2) as u32;
        }
        if cb < 2 || offset.saturating_add(cb) > MAX_PIDL_BYTES {
            return 0;
        }
        offset += cb;
    }
    0
});

// ---- 7. `user32.dll` ----

// `BOOL DeregisterShellHookWindow(HWND hwnd)`
hcb45_abi_fn!(pub hle_deregister_shell_hook_window(hwnd: *mut c_void) -> i32 {
    if hwnd.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `int DrawTextExW(HDC hdc, LPWSTR lpchText, int cchText, LPRECT lprc, UINT format, LPDRAWTEXTPARAMS lpdtp)`
hcb45_abi_fn!(pub hle_draw_text_ex_w(
    hdc: *mut c_void,
    lpch_text: *mut u16,
    cch_text: i32,
    lprc: *mut [i32; 4],
    format: u32,
    _lpdtp: *mut c_void,
) -> i32 {
    if hdc.is_null() || !is_valid_ptr(lpch_text) || !is_valid_mut_ptr(lprc) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if let Some(addr) = lookup_win64_os_export(USER32_DLL, "DrawTextW") {
        let draw_w: DrawTextWFn = unsafe { std::mem::transmute(addr as usize) };
        return unsafe { draw_w(hdc, lpch_text, cch_text, lprc, format) };
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// `DWORD GetGuiResources(HANDLE hProcess, DWORD uiFlags)`
hcb45_abi_fn!(pub hle_get_gui_resources(h_process: *mut c_void, ui_flags: u32) -> u32 {
    if h_process.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if ui_flags > 4 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    0
});

// `BOOL RegisterShellHookWindow(HWND hwnd)`
hcb45_abi_fn!(pub hle_register_shell_hook_window(hwnd: *mut c_void) -> i32 {
    if hwnd.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL ShowScrollBar(HWND hWnd, int wBar, BOOL bShow)`
hcb45_abi_fn!(pub hle_show_scroll_bar(hwnd: *mut c_void, w_bar: i32, _b_show: i32) -> i32 {
    if hwnd.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !(0..=3).contains(&w_bar) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `void mouse_event(DWORD dwFlags, DWORD dx, DWORD dy, DWORD dwData, ULONG_PTR dwExtraInfo)`
hcb45_abi_fn!(pub hle_mouse_event(
    _dw_flags: u32,
    _dx: u32,
    _dy: u32,
    _dw_data: u32,
    _dw_extra_info: usize,
) -> () {
    // Sandboxed: never synthesize host pointer input.
});

/// Resolves a `human_cpp_batch45` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "CreateProcessWithLogonW") => {
            hle_create_process_with_logon_w as *const () as usize
        }
        (ADVAPI32_DLL, "CreateRestrictedToken") => {
            hle_create_restricted_token as *const () as usize
        }
        (ADVAPI32_DLL, "LogonUserW") => hle_logon_user_w as *const () as usize,
        (COMCTL32_DLL, "ImageList_SetOverlayImage") => {
            hle_image_list_set_overlay_image as *const () as usize
        }
        (GDI32_DLL, "AddFontResourceExW") => hle_add_font_resource_ex_w as *const () as usize,
        (GDI32_DLL, "CreatePolyPolygonRgn") => hle_create_poly_polygon_rgn as *const () as usize,
        (GDI32_DLL, "GdiSetBatchLimit") => hle_gdi_set_batch_limit as *const () as usize,
        (GDI32_DLL, "GetRgnBox") => hle_get_rgn_box as *const () as usize,
        (GDI32_DLL, "GetTextExtentPointW") => hle_get_text_extent_point_w as *const () as usize,
        (GDI32_DLL, "OffsetRgn") => hle_offset_rgn as *const () as usize,
        (GDI32_DLL, "PlayEnhMetaFile") => hle_play_enh_meta_file as *const () as usize,
        (GDI32_DLL, "RemoveFontResourceExW") => hle_remove_font_resource_ex_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateFileTransactedW") => {
            hle_create_file_transacted_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "IsBadStringPtrW") => {
            hle_is_bad_string_ptr_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Wow64GetThreadContext") => {
            hle_wow64_get_thread_context as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Wow64SetThreadContext") => {
            hle_wow64_set_thread_context as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "lstrcatA") => hle_lstrcat_a as *const () as usize,
        (KTMW32_DLL, "RollbackTransaction") => hle_rollback_transaction as *const () as usize,
        (SHELL32_DLL, "ILGetSize") => hle_il_get_size as *const () as usize,
        (USER32_DLL, "DeregisterShellHookWindow") => {
            hle_deregister_shell_hook_window as *const () as usize
        }
        (USER32_DLL, "DrawTextExW") => hle_draw_text_ex_w as *const () as usize,
        (USER32_DLL, "GetGuiResources") => hle_get_gui_resources as *const () as usize,
        (USER32_DLL, "RegisterShellHookWindow") => {
            hle_register_shell_hook_window as *const () as usize
        }
        (USER32_DLL, "ShowScrollBar") => hle_show_scroll_bar as *const () as usize,
        (USER32_DLL, "mouse_event") => hle_mouse_event as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch45` export as `HleImplemented`.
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
    fn batch45_exports_and_ordinal_resolve() {
        assert_eq!(
            resolve_ordinal_symbol("shell32.dll", 152),
            Some("ILGetSize")
        );

        let expected = [
            (ADVAPI32_DLL, "CreateProcessWithLogonW"),
            (ADVAPI32_DLL, "CreateRestrictedToken"),
            (ADVAPI32_DLL, "LogonUserW"),
            (COMCTL32_DLL, "ImageList_SetOverlayImage"),
            (GDI32_DLL, "AddFontResourceExW"),
            (GDI32_DLL, "CreatePolyPolygonRgn"),
            (GDI32_DLL, "GdiSetBatchLimit"),
            (GDI32_DLL, "GetRgnBox"),
            (GDI32_DLL, "GetTextExtentPointW"),
            (GDI32_DLL, "OffsetRgn"),
            (GDI32_DLL, "PlayEnhMetaFile"),
            (GDI32_DLL, "RemoveFontResourceExW"),
            (KERNEL32_DLL, "CreateFileTransactedW"),
            (KERNEL32_DLL, "IsBadStringPtrW"),
            (KERNEL32_DLL, "Wow64GetThreadContext"),
            (KERNEL32_DLL, "Wow64SetThreadContext"),
            (KERNEL32_DLL, "lstrcatA"),
            (KERNELBASE_DLL, "lstrcatA"),
            (KTMW32_DLL, "RollbackTransaction"),
            (SHELL32_DLL, "ILGetSize"),
            (USER32_DLL, "DeregisterShellHookWindow"),
            (USER32_DLL, "DrawTextExW"),
            (USER32_DLL, "GetGuiResources"),
            (USER32_DLL, "RegisterShellHookWindow"),
            (USER32_DLL, "ShowScrollBar"),
            (USER32_DLL, "mouse_event"),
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
    fn batch45_sandbox_and_utility_behavior() {
        let fake_h = 0x1234_5000usize as *mut c_void;
        let path_w = utf16z("T:\\sample.ttf");
        unsafe {
            let mut token: *mut c_void = 0x1usize as *mut c_void;
            assert_eq!(
                hle_logon_user_w(ptr::null(), ptr::null(), ptr::null(), 0, 0, &mut token),
                0
            );
            assert!(token.is_null());
            let mut restricted: *mut c_void = 0x1usize as *mut c_void;
            assert_eq!(
                hle_create_restricted_token(
                    fake_h,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut restricted
                ),
                0
            );
            assert!(restricted.is_null());

            let mut pi = [1usize; 4];
            assert_eq!(
                hle_create_process_with_logon_w(
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    &mut pi
                ),
                0
            );
            assert_eq!(pi, [0; 4]);

            assert_eq!(hle_image_list_set_overlay_image(fake_h, 0, 1), 1);
            assert_eq!(hle_image_list_set_overlay_image(fake_h, 0, 0), 0);
            assert_eq!(hle_image_list_set_overlay_image(fake_h, 0, 16), 0);

            assert_eq!(
                hle_add_font_resource_ex_w(path_w.as_ptr(), 0, ptr::null_mut()),
                0
            );
            assert_eq!(
                hle_remove_font_resource_ex_w(path_w.as_ptr(), 0, ptr::null_mut()),
                0
            );

            let prev = hle_gdi_set_batch_limit(8);
            assert_eq!(hle_gdi_set_batch_limit(prev), 8);

            let mut rc = [9i32; 4];
            assert_eq!(hle_get_rgn_box(fake_h, &mut rc), NULLREGION);
            assert_eq!(rc, [0, 0, 0, 0]);
            assert_eq!(hle_offset_rgn(fake_h, 5, -3), NULLREGION);
            assert_eq!(hle_play_enh_meta_file(fake_h, fake_h, &rc), 1);

            assert_eq!(
                hle_create_file_transacted_w(
                    path_w.as_ptr(),
                    0,
                    0,
                    ptr::null(),
                    3,
                    0,
                    0,
                    1,
                    ptr::null(),
                    ptr::null_mut()
                ),
                INVALID_HANDLE_VALUE
            );
            assert_eq!(hle_rollback_transaction(1), 0);
            assert_eq!(hle_wow64_get_thread_context(fake_h, fake_h), 0);
            assert_eq!(hle_wow64_set_thread_context(fake_h, fake_h), 0);

            assert_eq!(hle_is_bad_string_ptr_w(ptr::null(), 10), 1);
            assert_eq!(hle_is_bad_string_ptr_w(ptr::null(), 0), 0);
            assert_eq!(hle_is_bad_string_ptr_w(path_w.as_ptr(), 32), 0);

            let mut buf = [0u8; 32];
            buf[..5].copy_from_slice(b"hello");
            let ret = hle_lstrcat_a(buf.as_mut_ptr(), c" world".as_ptr().cast::<u8>());
            assert_eq!(ret, buf.as_mut_ptr());
            assert_eq!(&buf[..12], b"hello world\0");

            // Valid ITEMIDLIST: two items (cb=5, cb=4) + trailing 2-byte zero terminator = 11 bytes.
            let pidl: [u8; 11] = [5, 0, 1, 2, 3, 4, 0, 4, 5, 0, 0];
            assert_eq!(hle_il_get_size(pidl.as_ptr()), 11);
            assert_eq!(hle_il_get_size(ptr::null()), 0);
            let bad_pidl: [u8; 4] = [1, 0, 0, 0];
            assert_eq!(hle_il_get_size(bad_pidl.as_ptr()), 0);

            assert_eq!(hle_register_shell_hook_window(fake_h), 1);
            assert_eq!(hle_deregister_shell_hook_window(fake_h), 1);
            assert_eq!(hle_show_scroll_bar(fake_h, 3, 1), 1);
            assert_eq!(hle_show_scroll_bar(fake_h, 9, 1), 0);
            assert_eq!(hle_get_gui_resources(fake_h, 0), 0);
            hle_mouse_event(0, 0, 0, 0, 0);
        }
    }
}
