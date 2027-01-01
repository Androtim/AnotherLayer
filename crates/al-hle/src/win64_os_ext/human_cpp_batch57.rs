//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch57`) for Entry #947
//! (M12 Batch 57 real human-written Win64 app compatibility verification on Linux):
//! - `leanprover/elan` `v4.5.0` (`Apache-2.0`, Rust MSVC `elan-init.exe`): unlocked
//!   from `248/249` to `249/249` (`unresolved=0`) via `psapi.dll!GetProcessImageFileNameW`.
//! - `OpenMathLib/OpenBLAS` `v0.3.34` (`BSD-3-Clause`, C/Fortran/ASM `libopenblas.dll`):
//!   unlocked from `143/144` to `144/144` (`unresolved=0`) via `msvcrt.dll!_cprintf`.
//! - `dafny-lang/dafny` `v4.11.0` (`MIT`, C#/.NET + Z3 `hostfxr.dll`): unlocked from
//!   `128/129` (`HRESULT 0x8007007F` on `LoadLibrary`) to `129/129` (`unresolved=0`)
//!   via `ucrtbase.dll!_wcserror_s` (reusing `cli_batch7_ext::hle_crt_strerror_s`).
//! - `questdb/questdb` `10.4.0` (`Apache-2.0`, Java + C/SIMD JNI): unlocked
//!   `lib/libquestdb.dll` from `190/191` to `191/191` (`unresolved=0`) via
//!   `kernel32.dll!GetVolumePathNameA` (delegating to
//!   `cli_batch4_ext::hle_get_volume_path_name_w`) and unlocked HotSpot
//!   `bin/server/jvm.dll` from `290/294` to `294/294` (`unresolved=0`) via
//!   `kernel32.dll!AllocateUserPhysicalPages`, `FreeUserPhysicalPages`,
//!   `MapUserPhysicalPages`, and `advapi32.dll!SetFileSecurityA`.
//! - Plus out-of-the-box verified PE64 suites: `osqp/osqp` `v1.0.0` (`Apache-2.0`,
//!   C MSVC 2022 `libosqp.dll` `56/56`), `containers/podman` `v6.2.1` (`Apache-2.0`,
//!   Go `podman.exe` / `gvproxy.exe` / `win-sshproxy.exe`), `vmware/govmomi` `v0.56.2`
//!   (`Apache-2.0`, Go `govc.exe`), `kubernetes-sigs/aws-iam-authenticator` `v0.7.25`
//!   (`Apache-2.0`, Go), `zellij-org/zellij` `v0.46.2` (`MIT`, Rust MSVC `zellij.exe` /
//!   `zellij-terminal.exe`), `Cobalt-org/cobalt.rs` `v0.20.4` (`Apache-2.0`, Rust MSVC
//!   `cobalt.exe`), and `pulumi/pulumi` `v3.284.0` (`Apache-2.0`, Go `pulumi.exe`,
//!   unblocked from `mswsock.dll` `LoadLibrary` panic via `linux64_exec.rs`).
//!
//! Exports implemented here (8 unique exports across 4 DLL groups, zero duplicates
//! with earlier batches, zero external crates, zero host escapes):
//! - `psapi.dll` (1): `GetProcessImageFileNameW`
//! - `ucrtbase.dll` / `msvcrt.dll` (2): `_wcserror_s`, `_cprintf`
//! - `kernel32.dll` (4): `GetVolumePathNameA`, `AllocateUserPhysicalPages`,
//!   `FreeUserPhysicalPages`, `MapUserPhysicalPages`
//! - `advapi32.dll` (1): `SetFileSecurityA`
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-getprocessimagefilenamew
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/strerror-s-strerror-s-wcserror-s-wcserror-s
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/cprintf-cprintf-l-cwprintf-cwprintf-l
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-getvolumepathnamea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-allocateuserphysicalpages
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-freeuserphysicalpages
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapuserphysicalpages
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setfilesecuritya

use std::ffi::c_void;
use std::ptr;

use super::{
    default_os_ext, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;

const PSAPI_DLL: &str = "psapi.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_ANSI_PATH_BYTES: usize = 4096;
const MAX_FMT_SCAN_BYTES: usize = 64 * 1024;
const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
const EINVAL_CRT: i32 = 22;

const SYM_GET_PROCESS_IMAGE_FILE_NAME_W: &str = "GetProcessImageFileNameW";
const SYM_WCSERROR_S: &str = "_wcserror_s";
const SYM_CPRINTF: &str = "_cprintf";
const SYM_GET_VOLUME_PATH_NAME_A: &str = "GetVolumePathNameA";
const SYM_ALLOCATE_USER_PHYSICAL_PAGES: &str = "AllocateUserPhysicalPages";
const SYM_FREE_USER_PHYSICAL_PAGES: &str = "FreeUserPhysicalPages";
const SYM_MAP_USER_PHYSICAL_PAGES: &str = "MapUserPhysicalPages";
const SYM_SET_FILE_SECURITY_A: &str = "SetFileSecurityA";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb57_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb57_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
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

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

unsafe fn read_cstr_bounded(p: *const u8, max_len: usize) -> Option<Vec<u8>> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let b = ptr::read_unaligned(p.add(i));
        if b == 0 {
            return Some(out);
        }
        out.push(b);
    }
    None
}

// `DWORD GetProcessImageFileNameW(HANDLE hProcess, LPWSTR lpImageFileName, DWORD nSize)`
// Mirrors `gui_apps_batch12::hle_k32_get_process_image_file_name_a` in UTF-16LE.
hcb57_abi_fn!(pub hle_get_process_image_file_name_w(
    h_process: *mut c_void,
    lp_image_file_name: *mut u16,
    n_size: u32,
) -> u32 {
    if h_process.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(lp_image_file_name) || n_size == 0 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let path = std::env::current_exe()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "C:\\app.exe".to_owned());
    let units: Vec<u16> = path.encode_utf16().collect();
    let max_copy = (n_size as usize).saturating_sub(1);
    let copy_len = units.len().min(max_copy);
    for (i, &u) in units.iter().take(copy_len).enumerate() {
        ptr::write_unaligned(lp_image_file_name.add(i), u);
    }
    ptr::write_unaligned(lp_image_file_name.add(copy_len), 0);
    if units.len() > max_copy {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    copy_len as u32
});

// `errno_t _wcserror_s(wchar_t* buffer, size_t sizeInWords, int errnum)`
// Reuses `cli_batch7_ext::hle_crt_strerror_s` so ANSI and wide errno strings stay identical.
hcb57_abi_fn!(pub hle_crt_wcserror_s(
    buf: *mut u16,
    size_in_words: usize,
    errnum: i32,
) -> i32 {
    if !is_valid_mut_ptr(buf) || size_in_words == 0 {
        return EINVAL_CRT;
    }
    let mut ascii = [0u8; 128];
    let rc = super::cli_batch7_ext::hle_crt_strerror_s(ascii.as_mut_ptr(), ascii.len(), errnum);
    if rc != 0 {
        ptr::write_unaligned(buf, 0);
        return rc;
    }
    let msg_len = ascii.iter().position(|&b| b == 0).unwrap_or(ascii.len());
    let copy_len = msg_len.min(size_in_words.saturating_sub(1));
    for (i, &b) in ascii.iter().take(copy_len).enumerate() {
        ptr::write_unaligned(buf.add(i), u16::from(b));
    }
    ptr::write_unaligned(buf.add(copy_len), 0);
    0
});

// `int _cprintf(const char* format, ...)`
// Safe non-variadic sandboxed Win64 ABI handler: validates the format string pointer and
// returns its bounded byte length without touching host TTY or reading arbitrary stack args.
hcb57_abi_fn!(pub hle_crt_cprintf(format: *const u8) -> i32 {
    let Some(bytes) = read_cstr_bounded(format, MAX_FMT_SCAN_BYTES) else {
        return -1;
    };
    bytes.len().min(i32::MAX as usize) as i32
});

// `BOOL GetVolumePathNameA(LPCSTR lpszFileName, LPSTR lpszVolumePathName, DWORD cchBufferLength)`
// Delegates directly to `cli_batch4_ext::hle_get_volume_path_name_w` to share identical sandbox
// path validation and drive-root stripping logic.
hcb57_abi_fn!(pub hle_get_volume_path_name_a(
    lpsz_file_name: *const u8,
    lpsz_volume_path_name: *mut u8,
    cch_buffer_length: u32,
) -> i32 {
    let Some(raw) = read_cstr_bounded(lpsz_file_name, MAX_ANSI_PATH_BYTES) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !is_valid_mut_ptr(lpsz_volume_path_name) || cch_buffer_length == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let text = String::from_utf8_lossy(&raw);
    let in_w: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let out_cap = (cch_buffer_length as usize).min(MAX_ANSI_PATH_BYTES);
    let mut out_w = vec![0u16; out_cap];
    let ok = super::cli_batch4_ext::hle_get_volume_path_name_w(
        in_w.as_ptr(),
        out_w.as_mut_ptr(),
        out_w.len() as u32,
    );
    if ok == 0 {
        return 0;
    }
    let end = out_w.iter().position(|&u| u == 0).unwrap_or(out_w.len());
    let out_s = String::from_utf16_lossy(&out_w[..end]);
    let out_b = out_s.as_bytes();
    if out_b.len() + 1 > cch_buffer_length as usize {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    ptr::copy_nonoverlapping(out_b.as_ptr(), lpsz_volume_path_name, out_b.len());
    ptr::write_unaligned(lpsz_volume_path_name.add(out_b.len()), 0);
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL AllocateUserPhysicalPages(HANDLE hProcess, PULONG_PTR NumberOfPages, PULONG_PTR PageArray)`
// Unprivileged sandbox AWE contract: clears `*NumberOfPages = 0` and fails with
// `ERROR_PRIVILEGE_NOT_HELD` (matches Windows without `SeLockMemoryPrivilege`).
hcb57_abi_fn!(pub hle_allocate_user_physical_pages(
    h_process: *mut c_void,
    number_of_pages: *mut usize,
    _page_array: *mut usize,
) -> i32 {
    if h_process.is_null() || !is_valid_mut_ptr(number_of_pages) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(number_of_pages, 0);
    set_last_error(ERROR_PRIVILEGE_NOT_HELD);
    0
});

// `BOOL FreeUserPhysicalPages(HANDLE hProcess, PULONG_PTR NumberOfPages, PULONG_PTR PageArray)`
// No AWE physical pages are ever issued inside the sandbox; clears `*NumberOfPages = 0`.
hcb57_abi_fn!(pub hle_free_user_physical_pages(
    h_process: *mut c_void,
    number_of_pages: *mut usize,
    _page_array: *mut usize,
) -> i32 {
    if h_process.is_null() || !is_valid_mut_ptr(number_of_pages) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(number_of_pages, 0);
    set_last_error(ERROR_INVALID_PARAMETER);
    0
});

// `BOOL MapUserPhysicalPages(PVOID VirtualAddress, ULONG_PTR NumberOfPages, PULONG_PTR PageArray)`
// No AWE physical pages are ever issued inside the sandbox; returns `FALSE`.
hcb57_abi_fn!(pub hle_map_user_physical_pages(
    virtual_address: *mut c_void,
    _number_of_pages: usize,
    _page_array: *mut usize,
) -> i32 {
    let _ = is_valid_mut_ptr(virtual_address);
    set_last_error(ERROR_INVALID_PARAMETER);
    0
});

// `BOOL SetFileSecurityA(LPCSTR lpFileName, SECURITY_INFORMATION SecurityInformation, PSECURITY_DESCRIPTOR pSecurityDescriptor)`
// Validates inputs and succeeds as a sandboxed no-op (never alters host POSIX/ACL permissions).
hcb57_abi_fn!(pub hle_set_file_security_a(
    lp_file_name: *const u8,
    _security_information: u32,
    p_security_descriptor: *mut c_void,
) -> i32 {
    if read_cstr_bounded(lp_file_name, MAX_ANSI_PATH_BYTES).is_none()
        || !is_valid_mut_ptr(p_security_descriptor)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

/// Resolves a `human_cpp_batch57` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (PSAPI_DLL, SYM_GET_PROCESS_IMAGE_FILE_NAME_W) => {
            hle_get_process_image_file_name_w as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_WCSERROR_S) => hle_crt_wcserror_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_CPRINTF) => hle_crt_cprintf as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_GET_VOLUME_PATH_NAME_A) => {
            hle_get_volume_path_name_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_ALLOCATE_USER_PHYSICAL_PAGES) => {
            hle_allocate_user_physical_pages as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_FREE_USER_PHYSICAL_PAGES) => {
            hle_free_user_physical_pages as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_MAP_USER_PHYSICAL_PAGES) => {
            hle_map_user_physical_pages as *const () as usize
        }
        (ADVAPI32_DLL, SYM_SET_FILE_SECURITY_A) => hle_set_file_security_a as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch57` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (PSAPI_DLL, SYM_GET_PROCESS_IMAGE_FILE_NAME_W),
        (UCRTBASE_DLL, SYM_WCSERROR_S),
        (MSVCRT_DLL, SYM_CPRINTF),
        (KERNEL32_DLL, SYM_GET_VOLUME_PATH_NAME_A),
        (KERNEL32_DLL, SYM_ALLOCATE_USER_PHYSICAL_PAGES),
        (KERNEL32_DLL, SYM_FREE_USER_PHYSICAL_PAGES),
        (KERNEL32_DLL, SYM_MAP_USER_PHYSICAL_PAGES),
        (ADVAPI32_DLL, SYM_SET_FILE_SECURITY_A),
    ];

    #[test]
    fn batch57_exports_resolve_cleanly() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export wiring for {dll}!{sym}"
            );
        }
        assert_eq!(classify_export("kernel32.dll", SYM_CPRINTF), None);
        assert_eq!(classify_export(PSAPI_DLL, SYM_SET_FILE_SECURITY_A), None);
    }

    #[test]
    fn batch57_export_contracts() {
        unsafe {
            // GetProcessImageFileNameW
            let fake_proc = 0x1_usize as *mut c_void;
            assert_eq!(
                hle_get_process_image_file_name_w(ptr::null_mut(), ptr::null_mut(), 0),
                0
            );
            let mut wbuf = [0u16; 512];
            let n = hle_get_process_image_file_name_w(fake_proc, wbuf.as_mut_ptr(), 512);
            assert!(n > 0);
            assert_eq!(wbuf[n as usize], 0);
            let mut tiny = [0u16; 4];
            assert_eq!(
                hle_get_process_image_file_name_w(fake_proc, tiny.as_mut_ptr(), 4),
                3
            );
            assert_eq!(tiny[3], 0);

            // _wcserror_s
            assert_eq!(hle_crt_wcserror_s(ptr::null_mut(), 16, 22), EINVAL_CRT);
            let mut ebuf = [0u16; 64];
            assert_eq!(hle_crt_wcserror_s(ebuf.as_mut_ptr(), ebuf.len(), 22), 0);
            let elen = ebuf.iter().position(|&u| u == 0).unwrap_or(ebuf.len());
            assert!(elen > 0);

            // _cprintf
            assert_eq!(hle_crt_cprintf(ptr::null()), -1);
            let msg = b"openblas check\0";
            assert_eq!(hle_crt_cprintf(msg.as_ptr()), (msg.len() - 1) as i32);

            // GetVolumePathNameA
            let in_path = b"C:\\work\\data.db\0";
            let mut vbuf = [0u8; 64];
            assert_eq!(
                hle_get_volume_path_name_a(in_path.as_ptr(), vbuf.as_mut_ptr(), 64),
                1
            );
            assert_eq!(&vbuf[..4], b"C:\\\0");
            assert_eq!(
                hle_get_volume_path_name_a(ptr::null(), vbuf.as_mut_ptr(), 64),
                0
            );

            // AWE physical memory APIs (sandboxed unprivileged contract)
            let mut pages: usize = 42;
            assert_eq!(
                hle_allocate_user_physical_pages(fake_proc, &mut pages, ptr::null_mut()),
                0
            );
            assert_eq!(pages, 0);
            pages = 7;
            assert_eq!(
                hle_free_user_physical_pages(fake_proc, &mut pages, ptr::null_mut()),
                0
            );
            assert_eq!(pages, 0);
            assert_eq!(
                hle_map_user_physical_pages(ptr::null_mut(), 0, ptr::null_mut()),
                0
            );

            // SetFileSecurityA
            let mut fake_sd = [0u8; 32];
            assert_eq!(
                hle_set_file_security_a(in_path.as_ptr(), 4, fake_sd.as_mut_ptr().cast()),
                1
            );
            assert_eq!(
                hle_set_file_security_a(ptr::null(), 4, fake_sd.as_mut_ptr().cast()),
                0
            );
            assert_eq!(
                hle_set_file_security_a(in_path.as_ptr(), 4, ptr::null_mut()),
                0
            );
        }
    }
}
