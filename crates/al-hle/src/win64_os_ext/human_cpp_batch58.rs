//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch58`) for Entry #950
//! (M12 Batch 58 real human-written Win64 app compatibility verification on Linux):
//! - `SFML/SFML` `3.1.0` (`Zlib`, C++ MSVC 2022 multimedia/graphics/network suite):
//!   unlocks `sfml-system-3.dll` (`131/132 -> 132/132`, `unresolved=0`) and 15+ real
//!   `SFML 3.1.0` executables (`window.exe`, `win32.exe`, `vulkan.exe`, `voip.exe`,
//!   `text.exe`, `tennis.exe`, `stencil.exe`, `sound-effects.exe`, `sockets.exe`,
//!   `shader.exe`, `sftp.exe`, `raw_input.exe`, `opengl.exe`, `keyboard.exe`,
//!   `joystick.exe`) via `user32.dll!ChangeDisplaySettingsW`,
//!   `winmm.dll!joyGetDevCapsW`, `crypt32.dll!CertEnumCRLsInStore`,
//!   `msvcp140.dll!?narrow@?$ctype@_W@std@@QEBAD_WD@Z`, and
//!   `msvcp140.dll!?resetiosflags@std@@YA?AU?$_Smanip@H@1@H@Z`.
//! - `bblanchon/pdfium-binaries` (`chromium/8244`, `MIT`/`BSD-3-Clause`, C++ Clang/Chromium
//!   PDF engine `pdfium.dll`): unlocks `pdfium.dll` from `166/170` to `170/170`
//!   (`unresolved=0`) via `gdi32.dll!GdiComment`, `GetObjectType`, `GetTextFaceA`,
//!   and `StrokeAndFillPath`.
//! - `.NET` CoreCLR runtime (`PowerShell/PowerShell` `v7.7.1` `coreclr.dll`, `MIT`;
//!   `microsoft/sbom-tool` `v4.1.5`, `MIT`): resolves all 13 missing `ucrtbase.dll`
//!   and `kernel32.dll` CoreCLR imports (`_itow_s`, `_ltow_s`, `_copysign`, `_copysignf`,
//!   `_isnanf`, `iswascii`, `CopyContext`, `GetNumaProcessorNodeEx`,
//!   `GetSystemDefaultLCID`, `GetThreadIdealProcessorEx`, `SetThreadIdealProcessorEx`,
//!   `RtlInstallFunctionTableCallback`, `WerRegisterRuntimeExceptionModule`), reusing
//!   `cli_batch8_ext::hle_crt_copysign` and `gui_apps_batch8::hle_copysignf`.
//!
//! Exports implemented here (22 unique exports across 7 DLL groups, zero duplicates
//! with earlier batches, zero external crates, zero host escapes):
//! - `user32.dll` (1): `ChangeDisplaySettingsW`
//! - `winmm.dll` (1): `joyGetDevCapsW`
//! - `crypt32.dll` (1): `CertEnumCRLsInStore`
//! - `msvcp140.dll` (2): `?narrow@?$ctype@_W@std@@QEBAD_WD@Z`,
//!   `?resetiosflags@std@@YA?AU?$_Smanip@H@1@H@Z`
//! - `gdi32.dll` (4): `GdiComment`, `GetObjectType`, `GetTextFaceA`, `StrokeAndFillPath`
//! - `ucrtbase.dll` / `msvcrt.dll` (6): `_itow_s`, `_ltow_s`, `_copysign`, `_copysignf`,
//!   `_isnanf`, `iswascii`
//! - `kernel32.dll` / `kernelbase.dll` (7): `CopyContext`, `GetNumaProcessorNodeEx`,
//!   `GetSystemDefaultLCID`, `GetThreadIdealProcessorEx`, `SetThreadIdealProcessorEx`,
//!   `RtlInstallFunctionTableCallback`, `WerRegisterRuntimeExceptionModule`
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-changedisplaysettingsw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/joystickapi/nf-joystickapi-joygetdevcapsw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-certenumcrlsinstore
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/ctype-class
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/iomanip-functions
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-gdicomment
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-getobjecttype
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-gettextfacea
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-strokeandfillpath
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/itoa-s-itow-s
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/copysign-copysignf-copysignl-copysign-copysignf-copysignl
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/isnan-isnan-isnanf
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/isascii-isascii-iswascii
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-copycontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/systemtopologyapi/nf-systemtopologyapi-getnumaprocessornodeex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnls/nf-winnls-getsystemdefaultlcid
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadidealprocessorex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadidealprocessorex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlinstallfunctiontablecallback
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/werapi/nf-werapi-werregisterruntimeexceptionmodule

use std::ffi::c_void;
use std::ptr;

use super::{default_os_ext, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, S_OK};
use crate::resolver::ImportResolution;

const USER32_DLL: &str = "user32.dll";
const WINMM_DLL: &str = "winmm.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const GDI32_DLL: &str = "gdi32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const DISP_CHANGE_SUCCESSFUL: i32 = 0;
const MMSYSERR_BADDEVICEID: u32 = 2;
const MMSYSERR_NODRIVER: u32 = 6;
const MMSYSERR_INVALPARAM: u32 = 11;
const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;
const OBJ_DC: u32 = 3;
const EINVAL_CRT: i32 = 22;
const ERANGE_CRT: i32 = 34;
const DEFAULT_LCID_EN_US: u32 = 0x0409;
const DEFAULT_TEXT_FACE: &[u8] = b"Segoe UI";
// Windows x64 CONTEXT structure size (`sizeof(CONTEXT)`).
const X64_CONTEXT_SIZE: usize = 1232;
// MSVC x64 `std::ios_base::_Fmtflags` offset (matches `human_cpp_batch10`/`batch11`).
const IOS_FMTFL_OFFSET: usize = 0x18;

const SYM_CHANGE_DISPLAY_SETTINGS_W: &str = "ChangeDisplaySettingsW";
const SYM_JOY_GET_DEV_CAPS_W: &str = "joyGetDevCapsW";
const SYM_CERT_ENUM_CRLS_IN_STORE: &str = "CertEnumCRLsInStore";
const SYM_CTYPE_W_NARROW: &str = "?narrow@?$ctype@_W@std@@QEBAD_WD@Z";
const SYM_RESETIOSFLAGS: &str = "?resetiosflags@std@@YA?AU?$_Smanip@H@1@H@Z";
const SYM_GDI_COMMENT: &str = "GdiComment";
const SYM_GET_OBJECT_TYPE: &str = "GetObjectType";
const SYM_GET_TEXT_FACE_A: &str = "GetTextFaceA";
const SYM_STROKE_AND_FILL_PATH: &str = "StrokeAndFillPath";
const SYM_ITOW_S: &str = "_itow_s";
const SYM_LTOW_S: &str = "_ltow_s";
const SYM_COPYSIGN: &str = "_copysign";
const SYM_COPYSIGNF: &str = "_copysignf";
const SYM_ISNANF: &str = "_isnanf";
const SYM_ISWASCII: &str = "iswascii";
const SYM_COPY_CONTEXT: &str = "CopyContext";
const SYM_GET_NUMA_PROCESSOR_NODE_EX: &str = "GetNumaProcessorNodeEx";
const SYM_GET_SYSTEM_DEFAULT_LCID: &str = "GetSystemDefaultLCID";
const SYM_GET_THREAD_IDEAL_PROCESSOR_EX: &str = "GetThreadIdealProcessorEx";
const SYM_SET_THREAD_IDEAL_PROCESSOR_EX: &str = "SetThreadIdealProcessorEx";
const SYM_RTL_INSTALL_FUNCTION_TABLE_CALLBACK: &str = "RtlInstallFunctionTableCallback";
const SYM_WER_REGISTER_RUNTIME_EXCEPTION_MODULE: &str = "WerRegisterRuntimeExceptionModule";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb58_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb58_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

/// MSVC x64 `std::_Smanip<int>` returned via hidden `sret` pointer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StdSmanipInt {
    pub pfun: usize,
    pub manarg: i32,
    pub _pad: i32,
}

/// Win32 `PROCESSOR_NUMBER` (`WORD Group; BYTE Number; BYTE Reserved;`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcessorNumber {
    pub group: u16,
    pub number: u8,
    pub reserved: u8,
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

// `LONG ChangeDisplaySettingsW(DEVMODEW* lpDevMode, DWORD dwFlags)`
// Headless sandbox contract: never alters host monitor resolution; reports success.
hcb58_abi_fn!(pub hle_change_display_settings_w(
    _lp_dev_mode: *mut c_void,
    _dw_flags: u32,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    DISP_CHANGE_SUCCESSFUL
});

// `MMRESULT joyGetDevCapsW(UINT_PTR uJoyID, LPJOYCAPSW pjc, UINT cbjc)`
// Matches `joyGetNumDevs() == 0` sandbox state: no legacy WinMM joystick driver attached.
hcb58_abi_fn!(pub hle_joy_get_dev_caps_w(
    u_joy_id: usize,
    pjc: *mut c_void,
    cbjc: u32,
) -> u32 {
    if !is_valid_mut_ptr(pjc) || cbjc == 0 {
        return MMSYSERR_INVALPARAM;
    }
    if u_joy_id >= 16 {
        return MMSYSERR_BADDEVICEID;
    }
    MMSYSERR_NODRIVER
});

// `PCCRL_CONTEXT CertEnumCRLsInStore(HCERTSTORE hCertStore, PCCRL_CONTEXT pPrevCrlContext)`
// Sandboxed cert stores carry no CRL entries; returns NULL with `CRYPT_E_NOT_FOUND`.
hcb58_abi_fn!(pub hle_cert_enum_crls_in_store(
    _h_cert_store: *mut c_void,
    _p_prev_crl_context: *const c_void,
) -> *const c_void {
    set_last_error(CRYPT_E_NOT_FOUND);
    ptr::null()
});

// `char std::ctype<wchar_t>::narrow(wchar_t ch, char dflt) const`
hcb58_abi_fn!(pub hle_ctype_w_narrow(
    _this: *const c_void,
    ch: u16,
    dflt: u8,
) -> u8 {
    if ch < 0x80 {
        ch as u8
    } else {
        dflt
    }
});

// Callback stored in `StdSmanipInt.pfun` for `std::resetiosflags`.
hcb58_abi_fn!(pub hle_resetiosflags_cb(
    ios: *mut u8,
    mask: i32,
) -> *mut u8 {
    if is_valid_mut_ptr(ios) {
        let fmt_ptr = ios.add(IOS_FMTFL_OFFSET).cast::<i32>();
        let cur = ptr::read_unaligned(fmt_ptr);
        ptr::write_unaligned(fmt_ptr, cur & !mask);
    }
    ios
});

// `std::_Smanip<int> std::resetiosflags(int mask)` (MSVC x64 hidden `sret` in RCX).
hcb58_abi_fn!(pub hle_resetiosflags(
    sret: *mut StdSmanipInt,
    mask: i32,
) -> *mut StdSmanipInt {
    if is_valid_mut_ptr(sret) {
        ptr::write_unaligned(
            sret,
            StdSmanipInt {
                pfun: hle_resetiosflags_cb as *const () as usize,
                manarg: mask,
                _pad: 0,
            },
        );
    }
    sret
});

// `BOOL GdiComment(HDC hdc, UINT nSize, const BYTE* lpData)`
hcb58_abi_fn!(pub hle_gdi_comment(
    hdc: *mut c_void,
    n_size: u32,
    lp_data: *const u8,
) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if n_size > 0 && !is_valid_ptr(lp_data) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `DWORD GetObjectType(HGDIOBJ h)`
hcb58_abi_fn!(pub hle_get_object_type(h: *mut c_void) -> u32 {
    if h.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    OBJ_DC
});

// `int GetTextFaceA(HDC hdc, int c, LPSTR lpName)`
hcb58_abi_fn!(pub hle_get_text_face_a(
    hdc: *mut c_void,
    c: i32,
    lp_name: *mut u8,
) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if lp_name.is_null() || c <= 0 {
        return (DEFAULT_TEXT_FACE.len() + 1) as i32;
    }
    if !is_valid_mut_ptr(lp_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let max_copy = (c as usize).saturating_sub(1);
    let copy_len = DEFAULT_TEXT_FACE.len().min(max_copy);
    ptr::copy_nonoverlapping(DEFAULT_TEXT_FACE.as_ptr(), lp_name, copy_len);
    ptr::write_unaligned(lp_name.add(copy_len), 0);
    set_last_error(ERROR_SUCCESS);
    (copy_len + 1) as i32
});

// `BOOL StrokeAndFillPath(HDC hdc)`
hcb58_abi_fn!(pub hle_stroke_and_fill_path(hdc: *mut c_void) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `errno_t _itow_s(int value, wchar_t* buffer, size_t sizeInWords, int radix)`
hcb58_abi_fn!(pub hle_crt_itow_s(
    value: i32,
    buffer: *mut u16,
    size_in_words: usize,
    radix: i32,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || size_in_words == 0 {
        return EINVAL_CRT;
    }
    if !(2..=36).contains(&radix) {
        ptr::write_unaligned(buffer, 0);
        return EINVAL_CRT;
    }
    let r = radix as u32;
    let negative = radix == 10 && value < 0;
    let mut mag: u32 = if negative {
        (value as i64).unsigned_abs() as u32
    } else {
        value as u32
    };
    let mut digits = [0u16; 34];
    let mut count = 0usize;
    if mag == 0 {
        digits[count] = u16::from(b'0');
        count += 1;
    } else {
        while mag > 0 {
            let d = (mag % r) as u8;
            digits[count] = if d < 10 {
                u16::from(b'0' + d)
            } else {
                u16::from(b'a' + (d - 10))
            };
            count += 1;
            mag /= r;
        }
    }
    let needed = count + usize::from(negative) + 1;
    if needed > size_in_words {
        ptr::write_unaligned(buffer, 0);
        return ERANGE_CRT;
    }
    let mut out_idx = 0usize;
    if negative {
        ptr::write_unaligned(buffer, u16::from(b'-'));
        out_idx += 1;
    }
    for i in (0..count).rev() {
        ptr::write_unaligned(buffer.add(out_idx), digits[i]);
        out_idx += 1;
    }
    ptr::write_unaligned(buffer.add(out_idx), 0);
    0
});

// `errno_t _ltow_s(long value, wchar_t* buffer, size_t sizeInWords, int radix)`
// On Win64 LLP64, `long` is 32-bit `i32`.
hcb58_abi_fn!(pub hle_crt_ltow_s(
    value: i32,
    buffer: *mut u16,
    size_in_words: usize,
    radix: i32,
) -> i32 {
    hle_crt_itow_s(value, buffer, size_in_words, radix)
});

// `double _copysign(double x, double y)` -> reuses `cli_batch8_ext::hle_crt_copysign`.
hcb58_abi_fn!(pub hle_crt_copysign_alias(x: f64, y: f64) -> f64 {
    super::cli_batch8_ext::hle_crt_copysign(x, y)
});

// `float _copysignf(float x, float y)` -> reuses `gui_apps_batch8::hle_copysignf`.
hcb58_abi_fn!(pub hle_crt_copysignf_alias(x: f32, y: f32) -> f32 {
    super::gui_apps_batch8::hle_copysignf(x, y)
});

// `int _isnanf(float x)`
hcb58_abi_fn!(pub hle_crt_isnanf(x: f32) -> i32 {
    i32::from(x.is_nan())
});

// `int iswascii(wint_t c)`
hcb58_abi_fn!(pub hle_crt_iswascii(c: u16) -> i32 {
    i32::from(c < 0x80)
});

// `BOOL CopyContext(PCONTEXT Destination, DWORD ContextFlags, PCONTEXT Source)`
hcb58_abi_fn!(pub hle_copy_context(
    destination: *mut u8,
    context_flags: u32,
    source: *const u8,
) -> i32 {
    if !is_valid_mut_ptr(destination) || !is_valid_ptr(source) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::copy_nonoverlapping(source, destination, X64_CONTEXT_SIZE);
    // Preserve requested ContextFlags in `CONTEXT.ContextFlags` (offset `0x30` on Win64).
    let flags_ptr = destination.add(0x30).cast::<u32>();
    ptr::write_unaligned(flags_ptr, context_flags);
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL GetNumaProcessorNodeEx(PPROCESSOR_NUMBER Processor, PUSHORT NodeNumber)`
hcb58_abi_fn!(pub hle_get_numa_processor_node_ex(
    processor: *const ProcessorNumber,
    node_number: *mut u16,
) -> i32 {
    if !is_valid_ptr(processor) || !is_valid_mut_ptr(node_number) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(node_number, 0);
    set_last_error(ERROR_SUCCESS);
    1
});

// `LCID GetSystemDefaultLCID(void)`
hcb58_abi_fn!(pub hle_get_system_default_lcid() -> u32 {
    DEFAULT_LCID_EN_US
});

// `BOOL GetThreadIdealProcessorEx(HANDLE hThread, PPROCESSOR_NUMBER lpIdealProcessor)`
hcb58_abi_fn!(pub hle_get_thread_ideal_processor_ex(
    h_thread: *mut c_void,
    lp_ideal_processor: *mut ProcessorNumber,
) -> i32 {
    if h_thread.is_null() || !is_valid_mut_ptr(lp_ideal_processor) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    ptr::write_unaligned(lp_ideal_processor, ProcessorNumber::default());
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOL SetThreadIdealProcessorEx(HANDLE hThread, PPROCESSOR_NUMBER lpIdealProcessor, PPROCESSOR_NUMBER lpPreviousIdealProcessor)`
hcb58_abi_fn!(pub hle_set_thread_ideal_processor_ex(
    h_thread: *mut c_void,
    lp_ideal_processor: *const ProcessorNumber,
    lp_previous_ideal_processor: *mut ProcessorNumber,
) -> i32 {
    if h_thread.is_null() || !is_valid_ptr(lp_ideal_processor) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !lp_previous_ideal_processor.is_null() {
        if !is_valid_mut_ptr(lp_previous_ideal_processor) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        ptr::write_unaligned(lp_previous_ideal_processor, ProcessorNumber::default());
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// `BOOLEAN RtlInstallFunctionTableCallback(DWORD64 TableIdentifier, DWORD64 BaseAddress, DWORD Length, PGET_RUNTIME_FUNCTION_CALLBACK Callback, PVOID Context, PCWSTR OutOfProcessCallbackDll)`
hcb58_abi_fn!(pub hle_rtl_install_function_table_callback(
    table_identifier: u64,
    _base_address: u64,
    _length: u32,
    callback: *const c_void,
    _context: *mut c_void,
    _out_of_process_callback_dll: *const u16,
) -> u8 {
    // Low 2 bits must be non-zero per Win64 unwind spec for callback table IDs; accept cleanly.
    if table_identifier == 0 || callback.is_null() {
        return 0;
    }
    1
});

// `HRESULT WerRegisterRuntimeExceptionModule(PCWSTR pwszOutOfProcessCallbackDll, PVOID pContext)`
hcb58_abi_fn!(pub hle_wer_register_runtime_exception_module(
    pwsz_dll: *const u16,
    _p_context: *mut c_void,
) -> i32 {
    if !is_valid_ptr(pwsz_dll) {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    S_OK
});

/// Resolves a `human_cpp_batch58` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (USER32_DLL, SYM_CHANGE_DISPLAY_SETTINGS_W) => {
            hle_change_display_settings_w as *const () as usize
        }
        (WINMM_DLL, SYM_JOY_GET_DEV_CAPS_W) => hle_joy_get_dev_caps_w as *const () as usize,
        (CRYPT32_DLL, SYM_CERT_ENUM_CRLS_IN_STORE) => {
            hle_cert_enum_crls_in_store as *const () as usize
        }
        (MSVCP140_DLL, SYM_CTYPE_W_NARROW) => hle_ctype_w_narrow as *const () as usize,
        (MSVCP140_DLL, SYM_RESETIOSFLAGS) => hle_resetiosflags as *const () as usize,
        (GDI32_DLL, SYM_GDI_COMMENT) => hle_gdi_comment as *const () as usize,
        (GDI32_DLL, SYM_GET_OBJECT_TYPE) => hle_get_object_type as *const () as usize,
        (GDI32_DLL, SYM_GET_TEXT_FACE_A) => hle_get_text_face_a as *const () as usize,
        (GDI32_DLL, SYM_STROKE_AND_FILL_PATH) => hle_stroke_and_fill_path as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_ITOW_S) => hle_crt_itow_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_LTOW_S) => hle_crt_ltow_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_COPYSIGN) => hle_crt_copysign_alias as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_COPYSIGNF) => hle_crt_copysignf_alias as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_ISNANF) => hle_crt_isnanf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_ISWASCII) => hle_crt_iswascii as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_COPY_CONTEXT) => hle_copy_context as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_GET_NUMA_PROCESSOR_NODE_EX) => {
            hle_get_numa_processor_node_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_GET_SYSTEM_DEFAULT_LCID) => {
            hle_get_system_default_lcid as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_GET_THREAD_IDEAL_PROCESSOR_EX) => {
            hle_get_thread_ideal_processor_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_SET_THREAD_IDEAL_PROCESSOR_EX) => {
            hle_set_thread_ideal_processor_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_RTL_INSTALL_FUNCTION_TABLE_CALLBACK) => {
            hle_rtl_install_function_table_callback as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_WER_REGISTER_RUNTIME_EXCEPTION_MODULE) => {
            hle_wer_register_runtime_exception_module as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch58` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (USER32_DLL, SYM_CHANGE_DISPLAY_SETTINGS_W),
        (WINMM_DLL, SYM_JOY_GET_DEV_CAPS_W),
        (CRYPT32_DLL, SYM_CERT_ENUM_CRLS_IN_STORE),
        (MSVCP140_DLL, SYM_CTYPE_W_NARROW),
        (MSVCP140_DLL, SYM_RESETIOSFLAGS),
        (GDI32_DLL, SYM_GDI_COMMENT),
        (GDI32_DLL, SYM_GET_OBJECT_TYPE),
        (GDI32_DLL, SYM_GET_TEXT_FACE_A),
        (GDI32_DLL, SYM_STROKE_AND_FILL_PATH),
        (UCRTBASE_DLL, SYM_ITOW_S),
        (UCRTBASE_DLL, SYM_LTOW_S),
        (UCRTBASE_DLL, SYM_COPYSIGN),
        (UCRTBASE_DLL, SYM_COPYSIGNF),
        (UCRTBASE_DLL, SYM_ISNANF),
        (UCRTBASE_DLL, SYM_ISWASCII),
        (KERNEL32_DLL, SYM_COPY_CONTEXT),
        (KERNEL32_DLL, SYM_GET_NUMA_PROCESSOR_NODE_EX),
        (KERNEL32_DLL, SYM_GET_SYSTEM_DEFAULT_LCID),
        (KERNEL32_DLL, SYM_GET_THREAD_IDEAL_PROCESSOR_EX),
        (KERNEL32_DLL, SYM_SET_THREAD_IDEAL_PROCESSOR_EX),
        (KERNEL32_DLL, SYM_RTL_INSTALL_FUNCTION_TABLE_CALLBACK),
        (KERNEL32_DLL, SYM_WER_REGISTER_RUNTIME_EXCEPTION_MODULE),
    ];

    #[test]
    fn batch58_exports_resolve_cleanly() {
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
        assert_eq!(classify_export(GDI32_DLL, SYM_ISWASCII), None);
        assert_eq!(classify_export(WINMM_DLL, SYM_GDI_COMMENT), None);
    }

    #[test]
    fn batch58_export_contracts() {
        unsafe {
            // ChangeDisplaySettingsW
            assert_eq!(
                hle_change_display_settings_w(ptr::null_mut(), 0),
                DISP_CHANGE_SUCCESSFUL
            );

            // joyGetDevCapsW
            let mut caps = [0u8; 64];
            assert_eq!(
                hle_joy_get_dev_caps_w(0, ptr::null_mut(), 64),
                MMSYSERR_INVALPARAM
            );
            assert_eq!(
                hle_joy_get_dev_caps_w(20, caps.as_mut_ptr().cast(), 64),
                MMSYSERR_BADDEVICEID
            );
            assert_eq!(
                hle_joy_get_dev_caps_w(0, caps.as_mut_ptr().cast(), 64),
                MMSYSERR_NODRIVER
            );

            // CertEnumCRLsInStore
            assert!(hle_cert_enum_crls_in_store(ptr::null_mut(), ptr::null()).is_null());

            // ctype<wchar_t>::narrow
            assert_eq!(hle_ctype_w_narrow(ptr::null(), u16::from(b'A'), b'?'), b'A');
            assert_eq!(hle_ctype_w_narrow(ptr::null(), 0x20AC, b'?'), b'?');

            // resetiosflags + callback
            let mut manip = StdSmanipInt {
                pfun: 0,
                manarg: 0,
                _pad: 0,
            };
            let ret = hle_resetiosflags(&mut manip, 0x0800);
            assert_eq!(ret, &mut manip as *mut _);
            assert_eq!(manip.manarg, 0x0800);
            assert_ne!(manip.pfun, 0);
            let mut fake_ios = [0u8; 64];
            ptr::write_unaligned(
                fake_ios.as_mut_ptr().add(IOS_FMTFL_OFFSET).cast::<i32>(),
                0x0A01,
            );
            hle_resetiosflags_cb(fake_ios.as_mut_ptr(), 0x0800);
            let updated =
                ptr::read_unaligned(fake_ios.as_ptr().add(IOS_FMTFL_OFFSET).cast::<i32>());
            assert_eq!(updated, 0x0201);

            // GDI32 exports
            let fake_hdc = 0x20_usize as *mut c_void;
            assert_eq!(hle_gdi_comment(ptr::null_mut(), 0, ptr::null()), 0);
            assert_eq!(hle_gdi_comment(fake_hdc, 0, ptr::null()), 1);
            assert_eq!(hle_get_object_type(ptr::null_mut()), 0);
            assert_eq!(hle_get_object_type(fake_hdc), OBJ_DC);
            assert_eq!(
                hle_get_text_face_a(fake_hdc, 0, ptr::null_mut()),
                (DEFAULT_TEXT_FACE.len() + 1) as i32
            );
            let mut face_buf = [0u8; 32];
            let face_n = hle_get_text_face_a(fake_hdc, 32, face_buf.as_mut_ptr());
            assert_eq!(face_n as usize, DEFAULT_TEXT_FACE.len() + 1);
            assert_eq!(&face_buf[..DEFAULT_TEXT_FACE.len()], DEFAULT_TEXT_FACE);
            assert_eq!(face_buf[DEFAULT_TEXT_FACE.len()], 0);
            assert_eq!(hle_stroke_and_fill_path(fake_hdc), 1);
            assert_eq!(hle_stroke_and_fill_path(ptr::null_mut()), 0);

            // CRT conversions and math predicates
            let mut wbuf = [0u16; 32];
            assert_eq!(hle_crt_itow_s(-42, wbuf.as_mut_ptr(), wbuf.len(), 10), 0);
            assert_eq!(&wbuf[..4], &[b'-' as u16, b'4' as u16, b'2' as u16, 0]);
            assert_eq!(hle_crt_ltow_s(255, wbuf.as_mut_ptr(), wbuf.len(), 16), 0);
            assert_eq!(&wbuf[..3], &[b'f' as u16, b'f' as u16, 0]);
            assert_eq!(hle_crt_itow_s(12345, wbuf.as_mut_ptr(), 3, 10), ERANGE_CRT);
            assert_eq!(
                hle_crt_itow_s(1, wbuf.as_mut_ptr(), wbuf.len(), 1),
                EINVAL_CRT
            );
            assert_eq!(hle_crt_copysign_alias(3.5, -1.0), -3.5);
            assert_eq!(hle_crt_copysignf_alias(-2.0, 5.0), 2.0);
            assert_eq!(hle_crt_isnanf(f32::NAN), 1);
            assert_eq!(hle_crt_isnanf(1.0), 0);
            assert_eq!(hle_crt_iswascii(0x7F), 1);
            assert_eq!(hle_crt_iswascii(0x80), 0);

            // Kernel32 CoreCLR exports
            let mut src_ctx = vec![0xABu8; X64_CONTEXT_SIZE];
            let mut dst_ctx = vec![0u8; X64_CONTEXT_SIZE];
            src_ctx[0] = 0x42;
            assert_eq!(
                hle_copy_context(dst_ctx.as_mut_ptr(), 0x0010_000F, src_ctx.as_ptr()),
                1
            );
            assert_eq!(dst_ctx[0], 0x42);
            assert_eq!(
                ptr::read_unaligned(dst_ctx.as_ptr().add(0x30).cast::<u32>()),
                0x0010_000F
            );
            let proc_num = ProcessorNumber {
                group: 0,
                number: 0,
                reserved: 0,
            };
            let mut node: u16 = 9;
            assert_eq!(hle_get_numa_processor_node_ex(&proc_num, &mut node), 1);
            assert_eq!(node, 0);
            assert_eq!(hle_get_system_default_lcid(), DEFAULT_LCID_EN_US);
            let fake_thr = 0x30_usize as *mut c_void;
            let mut out_proc = ProcessorNumber {
                group: 1,
                number: 2,
                reserved: 3,
            };
            assert_eq!(
                hle_get_thread_ideal_processor_ex(fake_thr, &mut out_proc),
                1
            );
            assert_eq!(out_proc, ProcessorNumber::default());
            out_proc.number = 5;
            assert_eq!(
                hle_set_thread_ideal_processor_ex(fake_thr, &proc_num, &mut out_proc),
                1
            );
            assert_eq!(out_proc, ProcessorNumber::default());
            let fake_cb = 0x40000_usize as *const c_void;
            assert_eq!(
                hle_rtl_install_function_table_callback(
                    3,
                    0x1000,
                    0x100,
                    fake_cb,
                    ptr::null_mut(),
                    ptr::null()
                ),
                1
            );
            assert_eq!(
                hle_rtl_install_function_table_callback(
                    0,
                    0x1000,
                    0x100,
                    fake_cb,
                    ptr::null_mut(),
                    ptr::null()
                ),
                0
            );
            let dll_w = [b'm' as u16, 0];
            assert_eq!(
                hle_wer_register_runtime_exception_module(dll_w.as_ptr(), ptr::null_mut()),
                S_OK
            );
            assert_ne!(
                hle_wer_register_runtime_exception_module(ptr::null(), ptr::null_mut()),
                S_OK
            );
        }
    }
}
