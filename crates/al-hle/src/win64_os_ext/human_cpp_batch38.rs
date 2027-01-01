//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch38`) for Entry #884
//! (M12 Batch 38 real human-written Win64 app compatibility verification on Linux):
//! - `ERGO-Code/HiGHS` `v1.16.1` (`MIT`, C++ linear/MIP optimization solver)
//! - `aardappel/lobster` `v2026.9` (`Apache-2.0`, C++ programming language & compiler)
//! - `fubark/cyber` `latest` (`MIT`, Zig scripting language compiler & VM)
//! - `oxigraph/oxigraph` `v0.5.14` (`Apache-2.0`, Rust SPARQL/RDF graph database)
//! - `ocaml/dune` `3.26.0` (`MIT`, OCaml MinGW-GNU build system)
//!
//! Exports implemented here (11 total, zero duplicates with earlier batches):
//! - `msvcp140.dll` (1):
//!   `?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z`
//! - `kernel32.dll` / `kernelbase.dll` (2):
//!   `FatalAppExitA`, `BaseGetNamedObjectDirectory`
//! - `ntdll.dll` (4):
//!   `NtProtectVirtualMemory`, `NtDuplicateObject`, `NtRaiseHardError`, `NtReleaseKeyedEvent`
//! - `rpcrt4.dll` (2):
//!   `UuidToStringA`, `RpcStringFreeA`
//! - `ucrtbase.dll` / `msvcrt.dll` (2):
//!   `_vscwprintf`, `_wexecvpe`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/basic-istream-class#get
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/errhandlingapi/nf-errhandlingapi-fatalappexita
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/rpcdce/nf-rpcdce-uuidtostringa
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/rpcdce/nf-rpcdce-rpcstringfreea
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/vscprintf-vscprintf-l-vscwprintf-vscwprintf-l
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/execvpe-wexecvpe

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Mutex, OnceLock};

use super::{
    cli_batch22_ext, cli_batch7_ext, default_os_ext, godot_msvcrt_gdi_final, human_cpp_batch7,
    msvcp140_ext, ERROR_FILE_NOT_FOUND, NTSTATUS_INVALID_HANDLE, NTSTATUS_INVALID_PARAMETER,
    NTSTATUS_SUCCESS,
};
use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;

const MSVCP140_DLL: &str = "msvcp140.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const RPCRT4_DLL: &str = "rpcrt4.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_CSTR_BYTES: usize = 1 << 16;
const MAX_WSTR_CHARS: usize = 1 << 16;
const MAX_PRINTF_ARGS: usize = 256;

const IOS_EOFBIT: i32 = 0x01;
const IOS_FAILBIT: i32 = 0x02;
const BASIC_IOS_RDBUF_OFFSET: usize = 0x48;
const BASIC_ISTREAM_CHCOUNT_OFFSET: usize = 0x08;
const PAGE_READWRITE: u32 = 0x04;
const RPC_S_OK: i32 = 0;
const RPC_S_INVALID_ARG: i32 = 87;
const NT_EOF: i32 = -1;
const STATUS_ACCESS_DENIED: i32 = 0xC000_0022u32 as i32;
const RESPONSE_OPTION_OK: u32 = 0;
const RESPONSE_OK: u32 = 6;
const BASE_NAMED_OBJECTS_PSEUDO_HANDLE: usize = 0x0000_0000_414C_4E4F;
const CURRENT_PROCESS_PSEUDO_HANDLE: isize = -1;

const SYM_ISTREAM_GET_BUF: &str =
    "?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z";
const SYM_FATAL_APP_EXIT_A: &str = "FatalAppExitA";
const SYM_BASE_GET_NAMED_OBJECT_DIR: &str = "BaseGetNamedObjectDirectory";
const SYM_NT_PROTECT_VIRTUAL_MEMORY: &str = "NtProtectVirtualMemory";
const SYM_NT_DUPLICATE_OBJECT: &str = "NtDuplicateObject";
const SYM_NT_RAISE_HARD_ERROR: &str = "NtRaiseHardError";
const SYM_NT_RELEASE_KEYED_EVENT: &str = "NtReleaseKeyedEvent";
const SYM_UUID_TO_STRING_A: &str = "UuidToStringA";
const SYM_RPC_STRING_FREE_A: &str = "RpcStringFreeA";
const SYM_VSCWPRINTF: &str = "_vscwprintf";
const SYM_WEXECVPE: &str = "_wexecvpe";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb38_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb38_abi_fn {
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

fn rpc_uuid_ansi_allocs() -> &'static Mutex<BTreeMap<usize, Box<[u8]>>> {
    static MAP: OnceLock<Mutex<BTreeMap<usize, Box<[u8]>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

// ---- 1. `msvcp140.dll` ----

// `basic_istream<char>& basic_istream<char>::get(char *str, streamsize count)`
// Extracts up to `count - 1` characters until `'\n'` (leaving `'\n'` in the stream) or EOF.
hcb38_abi_fn!(pub hle_istream_get_buf(
    this: *mut c_void,
    dst: *mut u8,
    count: i64,
) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let ios = unsafe { msvcp140_ext::resolve_ios_from_stream(this) };
    let chcount_ptr = unsafe {
        this.cast::<u8>()
            .add(BASIC_ISTREAM_CHCOUNT_OFFSET)
            .cast::<i64>()
    };
    if !is_valid_mut_ptr(dst) || count <= 0 {
        unsafe { ptr::write_unaligned(chcount_ptr, 0) };
        if is_valid_mut_ptr(ios) {
            let state_p = unsafe { ios.add(0x10).cast::<i32>() };
            let cur = unsafe { ptr::read_unaligned(state_p) };
            unsafe { ptr::write_unaligned(state_p, cur | IOS_FAILBIT) };
        }
        return this;
    }
    if count == 1 {
        unsafe {
            ptr::write_unaligned(dst, 0);
            ptr::write_unaligned(chcount_ptr, 0);
        }
        if is_valid_mut_ptr(ios) {
            let state_p = unsafe { ios.add(0x10).cast::<i32>() };
            let cur = unsafe { ptr::read_unaligned(state_p) };
            unsafe { ptr::write_unaligned(state_p, cur | IOS_FAILBIT) };
        }
        return this;
    }

    let mut extracted = 0i64;
    let mut state = if is_valid_mut_ptr(ios) {
        unsafe { ptr::read_unaligned(ios.add(0x10).cast::<i32>()) }
    } else {
        IOS_FAILBIT
    };
    let sb = if is_valid_mut_ptr(ios) {
        unsafe { ptr::read_unaligned(ios.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>()) }
    } else {
        ptr::null_mut()
    };

    if state == 0 && is_valid_mut_ptr(sb) {
        let max_chars = (count - 1).min(MAX_CSTR_BYTES as i64);
        while extracted < max_chars {
            let peek = unsafe { msvcp140_ext::streambuf_sgetc(sb) };
            if peek == NT_EOF {
                state |= IOS_EOFBIT;
                break;
            }
            if peek == i32::from(b'\n') {
                // `get(s, count)` leaves the delimiter `'\n'` unconsumed in the buffer.
                break;
            }
            let got = unsafe { msvcp140_ext::streambuf_sbumpc(sb) };
            if got == NT_EOF {
                state |= IOS_EOFBIT;
                break;
            }
            unsafe { ptr::write_unaligned(dst.add(extracted as usize), (got & 0xFF) as u8) };
            extracted += 1;
        }
    }

    unsafe {
        ptr::write_unaligned(dst.add(extracted as usize), 0);
        ptr::write_unaligned(chcount_ptr, extracted);
    }
    if extracted == 0 {
        state |= IOS_FAILBIT;
    }
    if is_valid_mut_ptr(ios) {
        unsafe { ptr::write_unaligned(ios.add(0x10).cast::<i32>(), state) };
    }
    this
});

// ---- 2. `kernel32.dll` / `kernelbase.dll` ----

// `void FatalAppExitA(UINT uAction, LPCSTR lpMessageText)`
hcb38_abi_fn!(pub hle_fatal_app_exit_a(_action: u32, message_text: *const u8) -> () {
    if is_valid_ptr(message_text) {
        let mut buf = Vec::with_capacity(128);
        for i in 0..MAX_CSTR_BYTES {
            let b = unsafe { ptr::read_unaligned(message_text.add(i)) };
            if b == 0 {
                break;
            }
            buf.push(b);
        }
        let msg = String::from_utf8_lossy(&buf);
        eprintln!("[FatalAppExitA] {msg}");
    }
    if let Some(hooks) = cli_batch7_ext::active_hooks() {
        (hooks.exit_process)(1);
    }
    set_last_error(1);
});

// `NTSTATUS BaseGetNamedObjectDirectory(PHANDLE phDir)`
hcb38_abi_fn!(pub hle_base_get_named_object_directory(ph_dir: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ph_dir) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(ph_dir, BASE_NAMED_OBJECTS_PSEUDO_HANDLE as *mut c_void) };
    NTSTATUS_SUCCESS
});

// ---- 3. `ntdll.dll` ----

// `NTSTATUS NtProtectVirtualMemory(HANDLE ProcessHandle, PVOID *BaseAddress, PSIZE_T RegionSize, ULONG NewProtect, PULONG OldProtect)`
hcb38_abi_fn!(pub hle_nt_protect_virtual_memory(
    process_handle: *mut c_void,
    base_address: *mut *mut c_void,
    region_size: *mut usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(base_address) || !is_valid_mut_ptr(region_size) || !is_valid_mut_ptr(old_protect) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if !process_handle.is_null() && process_handle as isize != CURRENT_PROCESS_PSEUDO_HANDLE {
        return STATUS_ACCESS_DENIED;
    }
    let addr = unsafe { ptr::read_unaligned(base_address) } as usize;
    let size = unsafe { ptr::read_unaligned(region_size) };
    if addr < MIN_VALID_GUEST_PTR || size == 0 || new_protect == 0 {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // Page-align base down and size up to 4 KiB boundaries per NT memory manager contract.
    let page_mask = 0xFFFusize;
    let aligned_base = addr & !page_mask;
    let Some(end) = addr.checked_add(size) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    let aligned_end = (end + page_mask) & !page_mask;
    let aligned_size = aligned_end - aligned_base;
    unsafe {
        ptr::write_unaligned(base_address, aligned_base as *mut c_void);
        ptr::write_unaligned(region_size, aligned_size);
        ptr::write_unaligned(old_protect, PAGE_READWRITE);
    }
    NTSTATUS_SUCCESS
});

// `NTSTATUS NtDuplicateObject(HANDLE SourceProcessHandle, HANDLE SourceHandle, HANDLE TargetProcessHandle, PHANDLE TargetHandle, ACCESS_MASK DesiredAccess, ULONG HandleAttributes, ULONG Options)`
hcb38_abi_fn!(pub hle_nt_duplicate_object(
    source_process: *mut c_void,
    source_handle: *mut c_void,
    target_process: *mut c_void,
    target_handle: *mut *mut c_void,
    _desired_access: u32,
    _handle_attributes: u32,
    _options: u32,
) -> i32 {
    if source_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if (!source_process.is_null() && source_process as isize != CURRENT_PROCESS_PSEUDO_HANDLE)
        || (!target_process.is_null() && target_process as isize != CURRENT_PROCESS_PSEUDO_HANDLE)
    {
        return STATUS_ACCESS_DENIED;
    }
    if is_valid_mut_ptr(target_handle) {
        // Mirror same-process pseudo/handle duplication cleanly inside the sandbox.
        unsafe { ptr::write_unaligned(target_handle, source_handle) };
        return NTSTATUS_SUCCESS;
    }
    NTSTATUS_INVALID_PARAMETER
});

// `NTSTATUS NtRaiseHardError(NTSTATUS ErrorStatus, ULONG NumberOfParameters, ULONG UnicodeStringParameterMask, PULONG_PTR Parameters, ULONG ValidResponseOptions, PULONG Response)`
hcb38_abi_fn!(pub hle_nt_raise_hard_error(
    _error_status: i32,
    _num_params: u32,
    _unicode_mask: u32,
    _parameters: *const usize,
    valid_response_options: u32,
    response: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(response) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let reply = if valid_response_options == RESPONSE_OPTION_OK {
        RESPONSE_OK
    } else {
        0
    };
    unsafe { ptr::write_unaligned(response, reply) };
    NTSTATUS_SUCCESS
});

// `NTSTATUS NtReleaseKeyedEvent(HANDLE KeyedEventHandle, PVOID KeyValue, BOOLEAN Alertable, PLARGE_INTEGER Timeout)`
hcb38_abi_fn!(pub hle_nt_release_keyed_event(
    keyed_event_handle: *mut c_void,
    _key_value: *const c_void,
    _alertable: u8,
    _timeout: *const i64,
) -> i32 {
    if !keyed_event_handle.is_null()
        && !cli_batch22_ext::CliBatch22State::is_keyed_event_handle(keyed_event_handle as usize)
    {
        return NTSTATUS_INVALID_HANDLE;
    }
    NTSTATUS_SUCCESS
});

// ---- 4. `rpcrt4.dll` ----

// `RPC_STATUS UuidToStringA(const UUID *Uuid, RPC_CSTR *StringUuid)`
hcb38_abi_fn!(pub hle_uuid_to_string_a(uuid: *const Guid, string_uuid: *mut *mut u8) -> i32 {
    if !is_valid_mut_ptr(string_uuid) {
        return RPC_S_INVALID_ARG;
    }
    unsafe { ptr::write_unaligned(string_uuid, ptr::null_mut()) };
    if !is_valid_ptr(uuid) {
        return RPC_S_INVALID_ARG;
    }
    let g = unsafe { ptr::read_unaligned(uuid) };
    let mut bytes = human_cpp_batch7::format_uuid_rfc4122(&g).into_bytes();
    bytes.push(0);
    let mut boxed = bytes.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    rpc_uuid_ansi_allocs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr as usize, boxed);
    unsafe { ptr::write_unaligned(string_uuid, ptr) };
    RPC_S_OK
});

// `RPC_STATUS RpcStringFreeA(RPC_CSTR *String)`
hcb38_abi_fn!(pub hle_rpc_string_free_a(string_uuid: *mut *mut u8) -> i32 {
    if !is_valid_mut_ptr(string_uuid) {
        return RPC_S_INVALID_ARG;
    }
    let p = unsafe { ptr::read_unaligned(string_uuid) };
    if !p.is_null() {
        let mut map = rpc_uuid_ansi_allocs()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = map.remove(&(p as usize));
        unsafe { ptr::write_unaligned(string_uuid, ptr::null_mut()) };
    }
    RPC_S_OK
});

// ---- 5. `ucrtbase.dll` / `msvcrt.dll` ----

// `int _vscwprintf(const wchar_t *format, va_list argptr)`
hcb38_abi_fn!(pub hle_vscwprintf(format: *const u16, va_list: *const u64) -> i32 {
    if !is_valid_ptr(format) {
        return -1;
    }
    let mut units = Vec::new();
    for i in 0..MAX_WSTR_CHARS {
        let u = unsafe { ptr::read_unaligned(format.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    let fmt = String::from_utf16_lossy(&units);
    let mut idx = 0usize;
    let formatted = godot_msvcrt_gdi_final::format_printf_with_reader(&fmt, true, || {
        if !is_valid_ptr(va_list) || idx >= MAX_PRINTF_ARGS {
            return None;
        }
        let val = unsafe { ptr::read_unaligned(va_list.add(idx)) };
        idx += 1;
        Some(val)
    });
    formatted.encode_utf16().count().min(i32::MAX as usize) as i32
});

// `intptr_t _wexecvpe(const wchar_t *cmdname, const wchar_t *const *argv, const wchar_t *const *envp)`
// Process replacement is disallowed inside the sandbox; fail cleanly with `-1` and `ERROR_FILE_NOT_FOUND`.
hcb38_abi_fn!(pub hle_wexecvpe(
    _cmdname: *const u16,
    _argv: *const *const u16,
    _envp: *const *const u16,
) -> isize {
    set_last_error(ERROR_FILE_NOT_FOUND);
    -1
});

/// Resolves a `human_cpp_batch38` export pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (MSVCP140_DLL, SYM_ISTREAM_GET_BUF) => hle_istream_get_buf as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_FATAL_APP_EXIT_A) => {
            hle_fatal_app_exit_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_BASE_GET_NAMED_OBJECT_DIR) => {
            hle_base_get_named_object_directory as *const () as usize
        }
        (NTDLL_DLL, SYM_NT_PROTECT_VIRTUAL_MEMORY) => {
            hle_nt_protect_virtual_memory as *const () as usize
        }
        (NTDLL_DLL, SYM_NT_DUPLICATE_OBJECT) => hle_nt_duplicate_object as *const () as usize,
        (NTDLL_DLL, SYM_NT_RAISE_HARD_ERROR) => hle_nt_raise_hard_error as *const () as usize,
        (NTDLL_DLL, SYM_NT_RELEASE_KEYED_EVENT) => hle_nt_release_keyed_event as *const () as usize,
        (RPCRT4_DLL, SYM_UUID_TO_STRING_A) => hle_uuid_to_string_a as *const () as usize,
        (RPCRT4_DLL, SYM_RPC_STRING_FREE_A) => hle_rpc_string_free_a as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_VSCWPRINTF) => hle_vscwprintf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_WEXECVPE) => hle_wexecvpe as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch38` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch38_exports_classify_and_lookup() {
        let expected = [
            (MSVCP140_DLL, SYM_ISTREAM_GET_BUF),
            (KERNEL32_DLL, SYM_FATAL_APP_EXIT_A),
            (KERNELBASE_DLL, SYM_FATAL_APP_EXIT_A),
            (KERNEL32_DLL, SYM_BASE_GET_NAMED_OBJECT_DIR),
            (KERNELBASE_DLL, SYM_BASE_GET_NAMED_OBJECT_DIR),
            (NTDLL_DLL, SYM_NT_PROTECT_VIRTUAL_MEMORY),
            (NTDLL_DLL, SYM_NT_DUPLICATE_OBJECT),
            (NTDLL_DLL, SYM_NT_RAISE_HARD_ERROR),
            (NTDLL_DLL, SYM_NT_RELEASE_KEYED_EVENT),
            (RPCRT4_DLL, SYM_UUID_TO_STRING_A),
            (RPCRT4_DLL, SYM_RPC_STRING_FREE_A),
            (UCRTBASE_DLL, SYM_VSCWPRINTF),
            (MSVCRT_DLL, SYM_VSCWPRINTF),
            (UCRTBASE_DLL, SYM_WEXECVPE),
            (MSVCRT_DLL, SYM_WEXECVPE),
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
        assert!(lookup_export(RPCRT4_DLL, SYM_NT_PROTECT_VIRTUAL_MEMORY).is_none());
        assert!(lookup_export(NTDLL_DLL, SYM_UUID_TO_STRING_A).is_none());
    }

    #[test]
    fn uuid_to_string_a_and_rpc_string_free_a_roundtrip() {
        let g = Guid {
            data1: 0x1234_5678,
            data2: 0x9ABC,
            data3: 0xDEF0,
            data4: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
        };
        let mut s_ptr: *mut u8 = ptr::null_mut();
        unsafe {
            assert_eq!(hle_uuid_to_string_a(&g, &mut s_ptr), RPC_S_OK);
            assert!(!s_ptr.is_null());
            let mut out = Vec::new();
            for i in 0..64 {
                let b = ptr::read_unaligned(s_ptr.add(i));
                if b == 0 {
                    break;
                }
                out.push(b);
            }
            assert_eq!(
                std::str::from_utf8(&out).unwrap(),
                "12345678-9abc-def0-1122-334455667788"
            );
            assert_eq!(hle_rpc_string_free_a(&mut s_ptr), RPC_S_OK);
            assert!(s_ptr.is_null());
            assert_eq!(hle_rpc_string_free_a(&mut s_ptr), RPC_S_OK);
            assert_eq!(
                hle_uuid_to_string_a(ptr::null(), &mut s_ptr),
                RPC_S_INVALID_ARG
            );
        }
    }

    #[test]
    fn vscwprintf_counts_formatted_utf16_units() {
        let fmt: Vec<u16> = "hi %ls %d\0".encode_utf16().collect();
        let word: Vec<u16> = "world\0".encode_utf16().collect();
        let args = [word.as_ptr() as u64, 42u64];
        unsafe {
            let n = hle_vscwprintf(fmt.as_ptr(), args.as_ptr());
            assert_eq!(n, "hi world 42".encode_utf16().count() as i32);
            assert_eq!(hle_vscwprintf(ptr::null(), ptr::null()), -1);
            assert_eq!(hle_wexecvpe(ptr::null(), ptr::null(), ptr::null()), -1);
        }
    }

    #[test]
    fn ntdll_and_kernel32_batch38_exports_validate_inputs() {
        let mut base = 0x2000_0123usize as *mut c_void;
        let mut size = 100usize;
        let mut old_prot = 0u32;
        let mut dir_handle: *mut c_void = ptr::null_mut();
        let mut response = 0u32;
        unsafe {
            assert_eq!(
                hle_nt_protect_virtual_memory(
                    CURRENT_PROCESS_PSEUDO_HANDLE as *mut c_void,
                    &mut base,
                    &mut size,
                    0x02,
                    &mut old_prot,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(base as usize, 0x2000_0000);
            assert_eq!(size, 0x1000);
            assert_eq!(old_prot, PAGE_READWRITE);

            assert_eq!(
                hle_nt_protect_virtual_memory(
                    0x1234usize as *mut c_void,
                    &mut base,
                    &mut size,
                    0x02,
                    &mut old_prot,
                ),
                STATUS_ACCESS_DENIED
            );
            assert_eq!(
                hle_base_get_named_object_directory(&mut dir_handle),
                NTSTATUS_SUCCESS
            );
            assert_eq!(dir_handle as usize, BASE_NAMED_OBJECTS_PSEUDO_HANDLE);
            assert_eq!(
                hle_nt_raise_hard_error(0, 0, 0, ptr::null(), RESPONSE_OPTION_OK, &mut response),
                NTSTATUS_SUCCESS
            );
            assert_eq!(response, RESPONSE_OK);
            assert_eq!(
                hle_nt_release_keyed_event(ptr::null_mut(), ptr::null(), 0, ptr::null()),
                NTSTATUS_SUCCESS
            );
            assert_eq!(
                hle_nt_release_keyed_event(
                    0xDEADBEEFusize as *mut c_void,
                    ptr::null(),
                    0,
                    ptr::null()
                ),
                NTSTATUS_INVALID_HANDLE
            );
            let mut dup_out: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_nt_duplicate_object(
                    ptr::null_mut(),
                    0x10usize as *mut c_void,
                    ptr::null_mut(),
                    &mut dup_out,
                    0,
                    0,
                    0,
                ),
                NTSTATUS_SUCCESS
            );
            assert_eq!(dup_out as usize, 0x10);
            assert_eq!(
                hle_nt_duplicate_object(
                    ptr::null_mut(),
                    0x10usize as *mut c_void,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0,
                    0,
                ),
                NTSTATUS_INVALID_PARAMETER
            );
        }
    }

    #[test]
    fn istream_get_buf_sets_chcount_and_failbit_without_stream() {
        // Contiguous fake MSVC x64 basic_istream layout: vbptr at +0x00, _Chcount at +0x08, ios at +0x20.
        let mut obj = [0u8; 0x80];
        let vbtable = [0i32, 0x20, 0, 0];
        unsafe {
            ptr::write_unaligned(obj.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            let mut dst = [0x5Au8; 16];
            hle_istream_get_buf(obj.as_mut_ptr().cast(), dst.as_mut_ptr(), 16);
            assert_eq!(dst[0], 0);
            assert_eq!(
                ptr::read_unaligned(obj.as_ptr().add(BASIC_ISTREAM_CHCOUNT_OFFSET).cast::<i64>()),
                0
            );
            let state = ptr::read_unaligned(obj.as_ptr().add(0x20 + 0x10).cast::<i32>());
            assert_ne!(state & IOS_FAILBIT, 0);
        }
    }
}
