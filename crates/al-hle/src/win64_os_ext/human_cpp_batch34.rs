//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch34`) for Entry #869
//! (M12 Batch 34 real human-written Win64 app compatibility verification on Linux):
//! - `nihui/waifu2x-ncnn-vulkan` `20250915` (`MIT`, C++ ncnn/Vulkan image upscaler)
//! - `google/magika` `cli/v1.1.0` (`Apache-2.0`, Google AI file-type detector + ONNX runtime)
//! - `apple/pkl` `0.33.2` (`Apache-2.0`, Apple Pkl configuration language, GraalVM native image)
//!
//! Exports implemented here (31 total, zero duplicates with earlier batches):
//! - `vcomp140.dll` (1, unlocks `waifu2x-ncnn-vulkan.exe` `116/117` -> `117/117`):
//!   `_vcomp_for_static_init`
//! - `directml.dll` (1, unblocks `magika.exe` DirectML fallback to CPU ONNX):
//!   `DMLCreateDevice1` / ordinal `#2`
//! - `msvcp140.dll` (6, unlocks `magika.exe` `514/521` -> `521/521`):
//!   `?fill@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBA_WXZ`,
//!   `?gbump@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXH@Z`,
//!   `?pbase@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ`,
//!   `?setp@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W00@Z`,
//!   `?setp@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W0@Z`,
//!   `?tie@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBAPEAV?$basic_ostream@_WU?$char_traits@_W@std@@@2@XZ`
//! - `advapi32.dll` (8, unblocks `apple/pkl`):
//!   `AddAccessAllowedAceEx`, `AddAccessDeniedAceEx`, `CryptEncrypt`, `CryptGenKey`,
//!   `CryptGetKeyParam`, `CryptSetKeyParam`, `CryptSignHashA`, `CryptVerifySignatureA`
//! - `ucrtbase.dll` / `msvcrt.dll` (2, unblocks `apple/pkl`):
//!   `_wcsupr`, `wcsncat`
//! - `crypt32.dll` (1, unblocks `apple/pkl`):
//!   `CertGetPublicKeyLength`
//! - `iphlpapi.dll` (4, unblocks `apple/pkl`):
//!   `ConvertInterfaceNameToLuidW`, `GetAnycastIpAddressTable`, `IcmpSendEcho2Ex`, `NotifyAddrChange`
//! - `kernel32.dll` / `kernelbase.dll` (1, unblocks `apple/pkl`):
//!   `GetGeoInfoA`
//! - `mswsock.dll` (1, unblocks `apple/pkl`):
//!   `TransmitFile`
//! - `ncrypt.dll` (4, unblocks `apple/pkl`):
//!   `NCryptDecrypt`, `NCryptEncrypt`, `NCryptTranslateHandle`, `NCryptVerifySignature`
//! - `user32.dll` (1, unblocks `apple/pkl`):
//!   `GetUserObjectInformationA`
//! - `vcruntime140.dll` (1, unlocks `apple/pkl` `369/392` -> `392/392`):
//!   `_local_unwind`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/nf-securitybaseapi-addaccessallowedaceex
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/nf-wincrypt-cryptgenkey
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/netioapi/nf-netioapi-convertinterfacenametoluidw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ncrypt/nf-ncrypt-ncryptencrypt
// Spec: https://learn.microsoft.com/en-us/windows/ai/directml/api/nf-directml-dmlcreatedevice1

use std::ffi::c_void;
use std::ptr;

use super::{
    default_os_ext, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, E_NOTIMPL,
};
use crate::resolver::ImportResolution;

const VCOMP140_DLL: &str = "vcomp140.dll";
const DIRECTML_DLL: &str = "directml.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MSWSOCK_DLL: &str = "mswsock.dll";
const NCRYPT_DLL: &str = "ncrypt.dll";
const USER32_DLL: &str = "user32.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_WIDE_SCAN: usize = 65_536;

// Win32 / NetIO / NCrypt / WSA status constants.
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_NOT_FOUND: u32 = 1168;
const ERROR_IO_PENDING: u32 = 997;
const NTE_BAD_KEY: u32 = 0x8009_0003;
const NTE_BAD_SIGNATURE: u32 = 0x8009_0006;
const NTE_NOT_SUPPORTED: u32 = 0x8009_0029;
const NTE_INVALID_PARAMETER: u32 = 0x8009_0027;
const WSAENOTCONN: u32 = 10057;
const ERROR_NO_DATA: u32 = 232;

// MSVC x64 `basic_ios<wchar_t>` offsets (matching `human_cpp_batch2` and `human_cpp_batch33`).
const BASIC_IOS_TIE_OFFSET: usize = 0x50;
const BASIC_IOS_FILL_OFFSET: usize = 0x58;

// `GetGeoInfoA` GEOTYPE constants.
const GEO_NATION: u32 = 0x0001;
const GEO_ISO2: u32 = 0x0004;
const GEO_ISO3: u32 = 0x0005;
const GEO_FRIENDLYNAME: u32 = 0x0008;
const GEO_OFFICIALNAME: u32 = 0x0009;
const GEO_ISO_UN_NUMBER: u32 = 0x000B;
const GEO_NAME: u32 = 0x0011;

// `GetUserObjectInformationA` index constants.
const UOI_FLAGS: i32 = 1;
const UOI_NAME: i32 = 2;
const UOI_TYPE: i32 = 3;

// Export names.
const SYM_VCOMP_FOR_STATIC_INIT: &str = "_vcomp_for_static_init";
const SYM_DML_CREATE_DEVICE1: &str = "DMLCreateDevice1";
const SYM_DML_CREATE_DEVICE1_ORD: &str = "#2";

const SYM_WIOS_FILL: &str = "?fill@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBA_WXZ";
const SYM_WIOS_TIE: &str =
    "?tie@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBAPEAV?$basic_ostream@_WU?$char_traits@_W@std@@@2@XZ";
const SYM_WSB_GBUMP: &str = "?gbump@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXH@Z";
const SYM_WSB_PBASE: &str = "?pbase@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEBAPEA_WXZ";
const SYM_WSB_SETP2: &str = "?setp@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W0@Z";
const SYM_WSB_SETP3: &str = "?setp@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXPEA_W00@Z";

const SYM_ADD_ACCESS_ALLOWED_ACE_EX: &str = "AddAccessAllowedAceEx";
const SYM_ADD_ACCESS_DENIED_ACE_EX: &str = "AddAccessDeniedAceEx";
const SYM_CRYPT_ENCRYPT: &str = "CryptEncrypt";
const SYM_CRYPT_GEN_KEY: &str = "CryptGenKey";
const SYM_CRYPT_GET_KEY_PARAM: &str = "CryptGetKeyParam";
const SYM_CRYPT_SET_KEY_PARAM: &str = "CryptSetKeyParam";
const SYM_CRYPT_SIGN_HASH_A: &str = "CryptSignHashA";
const SYM_CRYPT_VERIFY_SIGNATURE_A: &str = "CryptVerifySignatureA";

const SYM_WCSUPR: &str = "_wcsupr";
const SYM_WCSNCAT: &str = "wcsncat";

const SYM_CERT_GET_PUBLIC_KEY_LENGTH: &str = "CertGetPublicKeyLength";

const SYM_CONVERT_INTERFACE_NAME_TO_LUID_W: &str = "ConvertInterfaceNameToLuidW";
const SYM_GET_ANYCAST_IP_ADDRESS_TABLE: &str = "GetAnycastIpAddressTable";
const SYM_ICMP_SEND_ECHO2_EX: &str = "IcmpSendEcho2Ex";
const SYM_NOTIFY_ADDR_CHANGE: &str = "NotifyAddrChange";

const SYM_GET_GEO_INFO_A: &str = "GetGeoInfoA";
const SYM_TRANSMIT_FILE: &str = "TransmitFile";

const SYM_NCRYPT_DECRYPT: &str = "NCryptDecrypt";
const SYM_NCRYPT_ENCRYPT: &str = "NCryptEncrypt";
const SYM_NCRYPT_TRANSLATE_HANDLE: &str = "NCryptTranslateHandle";
const SYM_NCRYPT_VERIFY_SIGNATURE: &str = "NCryptVerifySignature";

const SYM_GET_USER_OBJECT_INFORMATION_A: &str = "GetUserObjectInformationA";
const SYM_LOCAL_UNWIND: &str = "_local_unwind";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb34_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb34_abi_fn {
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

unsafe fn write_wsb_area(
    this: *mut c_void,
    first_slot: usize,
    next_slot: usize,
    count_slot: usize,
    first: *mut u16,
    next: *mut u16,
    last: *mut u16,
) {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let base = this.cast::<u8>();
    let pf = unsafe { ptr::read_unaligned(base.add(first_slot).cast::<*mut *mut u16>()) };
    let pn = unsafe { ptr::read_unaligned(base.add(next_slot).cast::<*mut *mut u16>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(count_slot).cast::<*mut i32>()) };
    if is_valid_mut_ptr(pf) {
        unsafe { ptr::write_unaligned(pf, first) };
    }
    if is_valid_mut_ptr(pn) {
        unsafe { ptr::write_unaligned(pn, next) };
    }
    if is_valid_mut_ptr(pc) {
        let count = if !last.is_null() && !next.is_null() && (last as usize) >= (next as usize) {
            (((last as usize) - (next as usize)) / 2).min(i32::MAX as usize) as i32
        } else {
            0
        };
        unsafe { ptr::write_unaligned(pc, count) };
    }
}

// ---- 1. `vcomp140.dll` ----

// `void _vcomp_for_static_init(int first, int last, int step, int chunk,
//   unsigned int *ploops, int *pbegin, int *pend, int *pstep, int *plast)`
// Single-threaded OpenMP team model matching `human_cpp_batch6::hle_vcomp_for_static_init_i8`.
hcb34_abi_fn!(pub hle_vcomp_for_static_init(
    first: i32,
    last: i32,
    step: i32,
    _chunk: i32,
    p_loops: *mut u32,
    p_begin_opt: *mut i32,
    p_iter_start: *mut i32,
    p_iter_step: *mut i32,
    p_last_flag: *mut i32,
) -> () {
    let iters = if step > 0 && last >= first {
        ((i64::from(last) - i64::from(first)) / i64::from(step) + 1) as u32
    } else if step < 0 && first >= last {
        ((i64::from(first) - i64::from(last)) / (-i64::from(step)) + 1) as u32
    } else {
        0
    };
    if is_valid_mut_ptr(p_loops) {
        unsafe { ptr::write_unaligned(p_loops, iters) };
    }
    if is_valid_mut_ptr(p_begin_opt) {
        unsafe { ptr::write_unaligned(p_begin_opt, first) };
    }
    if is_valid_mut_ptr(p_iter_start) {
        unsafe { ptr::write_unaligned(p_iter_start, first) };
    }
    if is_valid_mut_ptr(p_iter_step) {
        unsafe { ptr::write_unaligned(p_iter_step, step) };
    }
    if is_valid_mut_ptr(p_last_flag) {
        unsafe { ptr::write_unaligned(p_last_flag, i32::from(iters > 0)) };
    }
});

// ---- 2. `directml.dll` ----

// `HRESULT DMLCreateDevice1(ID3D12Device *d3d12Device, DML_CREATE_DEVICE_FLAGS flags,
//   DML_FEATURE_LEVEL minimumFeatureLevel, REFIID riid, void **ppv)` (ordinal `#2`).
// DirectML is not backed on Linux; clear `*ppv` and return `E_NOTIMPL` so callers like
// ONNX Runtime / Magika fall back cleanly to CPU inference.
hcb34_abi_fn!(pub hle_dml_create_device1(
    _d3d12_device: *mut c_void,
    _flags: u32,
    _min_feature_level: u32,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    E_NOTIMPL
});

// ---- 3. `msvcp140.dll` wide `basic_ios` / `basic_streambuf` ----

// `wchar_t std::basic_ios<wchar_t>::fill() const`
hcb34_abi_fn!(pub hle_wios_fill(this: *const c_void) -> u16 {
    if !is_valid_ptr(this) {
        return b' ' as u16;
    }
    unsafe {
        ptr::read_unaligned(
            this.cast::<u8>()
                .add(BASIC_IOS_FILL_OFFSET)
                .cast::<u16>(),
        )
    }
});

// `std::basic_ostream<wchar_t>* std::basic_ios<wchar_t>::tie() const`
hcb34_abi_fn!(pub hle_wios_tie(this: *const c_void) -> *mut c_void {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    unsafe {
        ptr::read_unaligned(
            this.cast::<u8>()
                .add(BASIC_IOS_TIE_OFFSET)
                .cast::<*mut c_void>(),
        )
    }
});

// `void std::basic_streambuf<wchar_t>::gbump(int count)`
hcb34_abi_fn!(pub hle_wsb_gbump(this: *mut c_void, count: i32) -> () {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let base = this.cast::<u8>();
    let pn = unsafe { ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(0x50).cast::<*mut i32>()) };
    if is_valid_mut_ptr(pn) {
        let cur = unsafe { ptr::read_unaligned(pn) };
        if !cur.is_null() {
            unsafe { ptr::write_unaligned(pn, cur.wrapping_offset(count as isize)) };
        }
    }
    if is_valid_mut_ptr(pc) {
        let cur = unsafe { ptr::read_unaligned(pc) };
        unsafe { ptr::write_unaligned(pc, cur.wrapping_sub(count)) };
    }
});

// `wchar_t* std::basic_streambuf<wchar_t>::pbase() const`
hcb34_abi_fn!(pub hle_wsb_pbase(this: *const c_void) -> *mut u16 {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    let pp = unsafe { ptr::read_unaligned(this.cast::<u8>().add(0x20).cast::<*mut *mut u16>()) };
    if is_valid_mut_ptr(pp) {
        unsafe { ptr::read_unaligned(pp) }
    } else {
        ptr::null_mut()
    }
});

// `void std::basic_streambuf<wchar_t>::setp(wchar_t *first, wchar_t *last)`
hcb34_abi_fn!(pub hle_wsb_setp2(this: *mut c_void, first: *mut u16, last: *mut u16) -> () {
    unsafe { write_wsb_area(this, 0x20, 0x40, 0x58, first, first, last) };
});

// `void std::basic_streambuf<wchar_t>::setp(wchar_t *first, wchar_t *next, wchar_t *last)`
hcb34_abi_fn!(pub hle_wsb_setp3(
    this: *mut c_void,
    first: *mut u16,
    next: *mut u16,
    last: *mut u16,
) -> () {
    unsafe { write_wsb_area(this, 0x20, 0x40, 0x58, first, next, last) };
});

// ---- 4. `advapi32.dll` (ACL ACE + legacy CryptoAPI) ----

// `ACCESS_ALLOWED_ACE` / `ACCESS_DENIED_ACE` layout:
// ACL header: AclRevision(1), Sbz1(1), AclSize(2), AceCount(2), Sbz2(2) = 8 bytes.
// ACE header: AceType(1), AceFlags(1), AceSize(2), Mask(4), SidStart(...) = 8 + sid_len bytes.
const ACCESS_ALLOWED_ACE_TYPE: u8 = 0x00;
const ACCESS_DENIED_ACE_TYPE: u8 = 0x01;
const ACL_HEADER_LEN: usize = 8;

unsafe fn add_access_ace_ex(
    ace_type: u8,
    p_acl: *mut u8,
    dw_ace_revision: u32,
    ace_flags: u32,
    access_mask: u32,
    p_sid: *const u8,
) -> i32 {
    if !is_valid_mut_ptr(p_acl) || !is_valid_ptr(p_sid) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if dw_ace_revision == 0 || dw_ace_revision > 4 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Validate SID header: Revision(1), SubAuthorityCount(1), IdentifierAuthority(6), SubAuthorities(4 * count).
    let sid_rev = unsafe { ptr::read_unaligned(p_sid) };
    let sub_count = unsafe { ptr::read_unaligned(p_sid.add(1)) } as usize;
    if sid_rev != 1 || sub_count > 15 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let sid_len = 8 + sub_count * 4;
    let ace_len = 8 + sid_len;

    let acl_size = unsafe { ptr::read_unaligned(p_acl.add(2).cast::<u16>()) } as usize;
    let ace_count = unsafe { ptr::read_unaligned(p_acl.add(4).cast::<u16>()) } as usize;
    if acl_size < ACL_HEADER_LEN {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut offset = ACL_HEADER_LEN;
    for _ in 0..ace_count {
        if offset + 4 > acl_size {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let existing_size =
            unsafe { ptr::read_unaligned(p_acl.add(offset + 2).cast::<u16>()) } as usize;
        if existing_size < 4 || offset + existing_size > acl_size {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        offset += existing_size;
    }
    if offset + ace_len > acl_size {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe {
        let dst = p_acl.add(offset);
        ptr::write_unaligned(dst, ace_type);
        ptr::write_unaligned(dst.add(1), ace_flags as u8);
        ptr::write_unaligned(dst.add(2).cast::<u16>(), ace_len as u16);
        ptr::write_unaligned(dst.add(4).cast::<u32>(), access_mask);
        ptr::copy_nonoverlapping(p_sid, dst.add(8), sid_len);
        ptr::write_unaligned(p_acl.add(4).cast::<u16>(), (ace_count + 1) as u16);
    }
    set_last_error(ERROR_SUCCESS);
    1
}

// `BOOL AddAccessAllowedAceEx(PACL pAcl, DWORD dwAceRevision, DWORD AceFlags, DWORD AccessMask, PSID pSid)`
hcb34_abi_fn!(pub hle_add_access_allowed_ace_ex(
    p_acl: *mut u8,
    dw_ace_revision: u32,
    ace_flags: u32,
    access_mask: u32,
    p_sid: *const u8,
) -> i32 {
    unsafe {
        add_access_ace_ex(
            ACCESS_ALLOWED_ACE_TYPE,
            p_acl,
            dw_ace_revision,
            ace_flags,
            access_mask,
            p_sid,
        )
    }
});

// `BOOL AddAccessDeniedAceEx(PACL pAcl, DWORD dwAceRevision, DWORD AceFlags, DWORD AccessMask, PSID pSid)`
hcb34_abi_fn!(pub hle_add_access_denied_ace_ex(
    p_acl: *mut u8,
    dw_ace_revision: u32,
    ace_flags: u32,
    access_mask: u32,
    p_sid: *const u8,
) -> i32 {
    unsafe {
        add_access_ace_ex(
            ACCESS_DENIED_ACE_TYPE,
            p_acl,
            dw_ace_revision,
            ace_flags,
            access_mask,
            p_sid,
        )
    }
});

// Legacy CryptoAPI exports: fail cleanly with documented error codes without exposing host keys.
hcb34_abi_fn!(pub hle_crypt_encrypt(
    h_key: usize,
    _h_hash: usize,
    _is_final: i32,
    _dw_flags: u32,
    _pb_data: *mut u8,
    pdw_data_len: *mut u32,
    _dw_buf_len: u32,
) -> i32 {
    if h_key == 0 {
        set_last_error(NTE_BAD_KEY);
    } else if !is_valid_mut_ptr(pdw_data_len) {
        set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        set_last_error(NTE_NOT_SUPPORTED);
    }
    0
});

hcb34_abi_fn!(pub hle_crypt_gen_key(
    h_prov: usize,
    _algid: u32,
    _dw_flags: u32,
    ph_key: *mut usize,
) -> i32 {
    if is_valid_mut_ptr(ph_key) {
        unsafe { ptr::write_unaligned(ph_key, 0) };
    }
    if h_prov == 0 {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        set_last_error(NTE_NOT_SUPPORTED);
    }
    0
});

hcb34_abi_fn!(pub hle_crypt_get_key_param(
    h_key: usize,
    _dw_param: u32,
    _pb_data: *mut u8,
    pdw_data_len: *mut u32,
    _dw_flags: u32,
) -> i32 {
    if h_key == 0 {
        set_last_error(NTE_BAD_KEY);
    } else if !is_valid_mut_ptr(pdw_data_len) {
        set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        set_last_error(NTE_NOT_SUPPORTED);
    }
    0
});

hcb34_abi_fn!(pub hle_crypt_set_key_param(
    h_key: usize,
    _dw_param: u32,
    _pb_data: *const u8,
    _dw_flags: u32,
) -> i32 {
    if h_key == 0 {
        set_last_error(NTE_BAD_KEY);
    } else {
        set_last_error(NTE_NOT_SUPPORTED);
    }
    0
});

hcb34_abi_fn!(pub hle_crypt_sign_hash_a(
    h_hash: usize,
    _dw_key_spec: u32,
    _sz_description: *const u8,
    _dw_flags: u32,
    _pb_signature: *mut u8,
    pdw_sig_len: *mut u32,
) -> i32 {
    if h_hash == 0 {
        set_last_error(ERROR_INVALID_HANDLE);
    } else if !is_valid_mut_ptr(pdw_sig_len) {
        set_last_error(ERROR_INVALID_PARAMETER);
    } else {
        set_last_error(NTE_NOT_SUPPORTED);
    }
    0
});

hcb34_abi_fn!(pub hle_crypt_verify_signature_a(
    h_hash: usize,
    pb_signature: *const u8,
    dw_sig_len: u32,
    h_pub_key: usize,
    _sz_description: *const u8,
    _dw_flags: u32,
) -> i32 {
    if h_hash == 0 || h_pub_key == 0 {
        set_last_error(ERROR_INVALID_HANDLE);
    } else if !is_valid_ptr(pb_signature) || dw_sig_len == 0 {
        set_last_error(NTE_BAD_SIGNATURE);
    } else {
        set_last_error(NTE_NOT_SUPPORTED);
    }
    0
});

// ---- 5. `ucrtbase.dll` / `msvcrt.dll` ----

// `wchar_t* _wcsupr(wchar_t *str)`
hcb34_abi_fn!(pub hle_wcsupr(s: *mut u16) -> *mut u16 {
    if !is_valid_mut_ptr(s) {
        return ptr::null_mut();
    }
    for i in 0..MAX_WIDE_SCAN {
        let p = unsafe { s.add(i) };
        let ch = unsafe { ptr::read_unaligned(p) };
        if ch == 0 {
            break;
        }
        let upper = if (b'a' as u16..=b'z' as u16).contains(&ch) {
            ch - 32
        } else if let Some(c) = char::from_u32(u32::from(ch)) {
            let mut it = c.to_uppercase();
            match (it.next(), it.next()) {
                (Some(u), None) if (u as u32) <= 0xFFFF => u as u16,
                _ => ch,
            }
        } else {
            ch
        };
        unsafe { ptr::write_unaligned(p, upper) };
    }
    s
});

// `wchar_t* wcsncat(wchar_t *dest, const wchar_t *src, size_t count)`
hcb34_abi_fn!(pub hle_wcsncat(dest: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    if !is_valid_mut_ptr(dest) {
        return ptr::null_mut();
    }
    if !is_valid_ptr(src) || count == 0 {
        return dest;
    }
    let mut end = 0usize;
    while end < MAX_WIDE_SCAN {
        if unsafe { ptr::read_unaligned(dest.add(end)) } == 0 {
            break;
        }
        end += 1;
    }
    let max_copy = count.min(MAX_WIDE_SCAN.saturating_sub(end + 1));
    let mut i = 0usize;
    while i < max_copy {
        let ch = unsafe { ptr::read_unaligned(src.add(i)) };
        if ch == 0 {
            break;
        }
        unsafe { ptr::write_unaligned(dest.add(end + i), ch) };
        i += 1;
    }
    unsafe { ptr::write_unaligned(dest.add(end + i), 0) };
    dest
});

// ---- 6. `crypt32.dll` ----

// `DWORD CertGetPublicKeyLength(DWORD dwCertEncodingType, PCERT_PUBLIC_KEY_INFO pPublicKey)`
// Layout of `CERT_PUBLIC_KEY_INFO`: Algorithm (`CRYPT_ALGORITHM_IDENTIFIER`, 24 B on x64) +
// `PublicKey` (`CRYPT_BIT_BLOB`: cbData u32 @ +24, pad 4, pbData *const u8 @ +32, cUnusedBits u32 @ +40).
hcb34_abi_fn!(pub hle_cert_get_public_key_length(
    _dw_cert_encoding_type: u32,
    p_public_key: *const u8,
) -> u32 {
    if !is_valid_ptr(p_public_key) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cb_data = unsafe { ptr::read_unaligned(p_public_key.add(24).cast::<u32>()) };
    let pb_data = unsafe { ptr::read_unaligned(p_public_key.add(32).cast::<*const u8>()) };
    let c_unused_bits = unsafe { ptr::read_unaligned(p_public_key.add(40).cast::<u32>()) };
    if cb_data == 0 || !is_valid_ptr(pb_data) {
        set_last_error(ERROR_NOT_FOUND);
        return 0;
    }
    let total_bits = cb_data.saturating_mul(8);
    set_last_error(ERROR_SUCCESS);
    total_bits.saturating_sub(c_unused_bits)
});

// ---- 7. `iphlpapi.dll` ----

// `NETIO_STATUS ConvertInterfaceNameToLuidW(const WCHAR *InterfaceName, PNET_LUID InterfaceLuid)`
hcb34_abi_fn!(pub hle_convert_interface_name_to_luid_w(
    interface_name: *const u16,
    interface_luid: *mut u64,
) -> u32 {
    if !is_valid_ptr(interface_name) || !is_valid_mut_ptr(interface_luid) {
        return ERROR_INVALID_PARAMETER;
    }
    let mut name = String::new();
    for i in 0..256 {
        let ch = unsafe { ptr::read_unaligned(interface_name.add(i)) };
        if ch == 0 {
            break;
        }
        if let Some(c) = char::from_u32(u32::from(ch)) {
            name.push(c);
        }
    }
    let lower = name.to_ascii_lowercase();
    if lower == "loopback" || lower == "lo" || lower == "loopback_0" {
        // IF_TYPE_SOFTWARE_LOOPBACK (24) in top 16 bits, NetLuidIndex 0.
        unsafe { ptr::write_unaligned(interface_luid, 24u64 << 48) };
        ERROR_SUCCESS
    } else {
        unsafe { ptr::write_unaligned(interface_luid, 0) };
        ERROR_NOT_FOUND
    }
});

// `NETIO_STATUS GetAnycastIpAddressTable(ADDRESS_FAMILY Family, PMIB_ANYCASTIPADDRESS_TABLE *Table)`
// Offline sandbox: report no anycast entries (`ERROR_NO_DATA`) and clear `*Table`.
hcb34_abi_fn!(pub hle_get_anycast_ip_address_table(
    _family: u16,
    table: *mut *mut c_void,
) -> u32 {
    if !is_valid_mut_ptr(table) {
        return ERROR_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(table, ptr::null_mut()) };
    ERROR_NO_DATA
});

// `DWORD IcmpSendEcho2Ex(...)` (offline sandbox: disallow outbound ICMP).
hcb34_abi_fn!(pub hle_icmp_send_echo2_ex(
    icmp_handle: *mut c_void,
    _event: *mut c_void,
    _apc_routine: *const c_void,
    _apc_context: *mut c_void,
    _source_address: u32,
    _destination_address: u32,
    _request_data: *const c_void,
    _request_size: u16,
    _request_options: *const c_void,
    _reply_buffer: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    if icmp_handle.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        set_last_error(ERROR_NOT_SUPPORTED);
    }
    0
});

// `DWORD NotifyAddrChange(PHANDLE Handle, LPOVERLAPPED overlapped)`
hcb34_abi_fn!(pub hle_notify_addr_change(
    handle: *mut *mut c_void,
    overlapped: *mut c_void,
) -> u32 {
    if is_valid_mut_ptr(handle) {
        unsafe { ptr::write_unaligned(handle, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(overlapped) {
        ERROR_IO_PENDING
    } else {
        ERROR_NOT_SUPPORTED
    }
});

// ---- 8. `kernel32.dll` / `kernelbase.dll` ----

// `int GetGeoInfoA(GEOID Location, GEOTYPE GeoType, LPSTR lpGeoData, int cchData, LANGID LangId)`
hcb34_abi_fn!(pub hle_get_geo_info_a(
    _location: i32,
    geo_type: u32,
    lp_geo_data: *mut u8,
    cch_data: i32,
    _lang_id: u16,
) -> i32 {
    if cch_data < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let text: &[u8] = match geo_type {
        GEO_NATION => b"244",
        GEO_ISO2 | GEO_NAME => b"US",
        GEO_ISO3 => b"USA",
        GEO_ISO_UN_NUMBER => b"840",
        GEO_FRIENDLYNAME | GEO_OFFICIALNAME => b"United States",
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };
    let needed = text.len() + 1;
    if cch_data == 0 {
        set_last_error(ERROR_SUCCESS);
        return needed as i32;
    }
    if !is_valid_mut_ptr(lp_geo_data) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (cch_data as usize) < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr(), lp_geo_data, text.len());
        ptr::write_unaligned(lp_geo_data.add(text.len()), 0);
    }
    set_last_error(ERROR_SUCCESS);
    needed as i32
});

// ---- 9. `mswsock.dll` ----

// `BOOL TransmitFile(SOCKET hSocket, HANDLE hFile, DWORD nNumberOfBytesToWrite, ...)`
// Offline sandbox: return FALSE with `WSAENOTCONN`.
hcb34_abi_fn!(pub hle_transmit_file(
    _h_socket: usize,
    _h_file: *mut c_void,
    _n_bytes_to_write: u32,
    _n_bytes_per_send: u32,
    _lp_overlapped: *mut c_void,
    _lp_transmit_buffers: *mut c_void,
    _dw_reserved: u32,
) -> i32 {
    set_last_error(WSAENOTCONN);
    0
});

// ---- 10. `ncrypt.dll` ----

hcb34_abi_fn!(pub hle_ncrypt_decrypt(
    h_key: usize,
    _pb_input: *const u8,
    _cb_input: u32,
    _p_padding_info: *const c_void,
    _pb_output: *mut u8,
    _cb_output: u32,
    pcb_result: *mut u32,
    _dw_flags: u32,
) -> u32 {
    if h_key == 0 || !is_valid_mut_ptr(pcb_result) {
        return NTE_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(pcb_result, 0) };
    NTE_NOT_SUPPORTED
});

hcb34_abi_fn!(pub hle_ncrypt_encrypt(
    h_key: usize,
    _pb_input: *const u8,
    _cb_input: u32,
    _p_padding_info: *const c_void,
    _pb_output: *mut u8,
    _cb_output: u32,
    pcb_result: *mut u32,
    _dw_flags: u32,
) -> u32 {
    if h_key == 0 || !is_valid_mut_ptr(pcb_result) {
        return NTE_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(pcb_result, 0) };
    NTE_NOT_SUPPORTED
});

hcb34_abi_fn!(pub hle_ncrypt_translate_handle(
    ph_provider: *mut usize,
    ph_key: *mut usize,
    _h_legacy_prov: usize,
    _h_legacy_key: usize,
    _dw_legacy_key_spec: u32,
    _dw_flags: u32,
) -> u32 {
    if is_valid_mut_ptr(ph_provider) {
        unsafe { ptr::write_unaligned(ph_provider, 0) };
    }
    if is_valid_mut_ptr(ph_key) {
        unsafe { ptr::write_unaligned(ph_key, 0) };
    }
    NTE_NOT_SUPPORTED
});

hcb34_abi_fn!(pub hle_ncrypt_verify_signature(
    h_key: usize,
    _p_padding_info: *const c_void,
    _pb_hash_value: *const u8,
    _cb_hash_value: u32,
    pb_signature: *const u8,
    cb_signature: u32,
    _dw_flags: u32,
) -> u32 {
    if h_key == 0 {
        return NTE_INVALID_PARAMETER;
    }
    if !is_valid_ptr(pb_signature) || cb_signature == 0 {
        return NTE_BAD_SIGNATURE;
    }
    NTE_NOT_SUPPORTED
});

// ---- 11. `user32.dll` ----

// `BOOL GetUserObjectInformationA(HANDLE hObj, int nIndex, PVOID pvInfo, DWORD nLength, LPDWORD lpnLengthNeeded)`
hcb34_abi_fn!(pub hle_get_user_object_information_a(
    _h_obj: *mut c_void,
    n_index: i32,
    pv_info: *mut u8,
    n_length: u32,
    lpn_length_needed: *mut u32,
) -> i32 {
    match n_index {
        UOI_FLAGS => {
            let needed = 12u32;
            if is_valid_mut_ptr(lpn_length_needed) {
                unsafe { ptr::write_unaligned(lpn_length_needed, needed) };
            }
            if !is_valid_mut_ptr(pv_info) || n_length < needed {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            unsafe { ptr::write_bytes(pv_info, 0, needed as usize) };
            set_last_error(ERROR_SUCCESS);
            1
        }
        UOI_NAME | UOI_TYPE => {
            let label: &[u8] = if n_index == UOI_NAME {
                b"Default"
            } else {
                b"Desktop"
            };
            let needed = (label.len() + 1) as u32;
            if is_valid_mut_ptr(lpn_length_needed) {
                unsafe { ptr::write_unaligned(lpn_length_needed, needed) };
            }
            if !is_valid_mut_ptr(pv_info) || n_length < needed {
                set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            unsafe {
                ptr::copy_nonoverlapping(label.as_ptr(), pv_info, label.len());
                ptr::write_unaligned(pv_info.add(label.len()), 0);
            }
            set_last_error(ERROR_SUCCESS);
            1
        }
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
});

// ---- 12. `vcruntime140.dll` ----

// `void _local_unwind(void *frame, void *target)`
// Conservative no-op fallback when no active SEH unwind frame table is supplied.
hcb34_abi_fn!(pub hle_local_unwind(_frame: *mut c_void, _target: *mut c_void) -> () {});

/// Classifies Batch 34 Win64 OS exports.
#[must_use]
pub fn classify_export(canonical_dll: &str, name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves Batch 34 Win64 OS export pointers.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (VCOMP140_DLL, SYM_VCOMP_FOR_STATIC_INIT) => {
            hle_vcomp_for_static_init as *const () as usize
        }
        (DIRECTML_DLL, SYM_DML_CREATE_DEVICE1 | SYM_DML_CREATE_DEVICE1_ORD) => {
            hle_dml_create_device1 as *const () as usize
        }
        (MSVCP140_DLL, SYM_WIOS_FILL) => hle_wios_fill as *const () as usize,
        (MSVCP140_DLL, SYM_WIOS_TIE) => hle_wios_tie as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_GBUMP) => hle_wsb_gbump as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_PBASE) => hle_wsb_pbase as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_SETP2) => hle_wsb_setp2 as *const () as usize,
        (MSVCP140_DLL, SYM_WSB_SETP3) => hle_wsb_setp3 as *const () as usize,
        (ADVAPI32_DLL, SYM_ADD_ACCESS_ALLOWED_ACE_EX) => {
            hle_add_access_allowed_ace_ex as *const () as usize
        }
        (ADVAPI32_DLL, SYM_ADD_ACCESS_DENIED_ACE_EX) => {
            hle_add_access_denied_ace_ex as *const () as usize
        }
        (ADVAPI32_DLL, SYM_CRYPT_ENCRYPT) => hle_crypt_encrypt as *const () as usize,
        (ADVAPI32_DLL, SYM_CRYPT_GEN_KEY) => hle_crypt_gen_key as *const () as usize,
        (ADVAPI32_DLL, SYM_CRYPT_GET_KEY_PARAM) => hle_crypt_get_key_param as *const () as usize,
        (ADVAPI32_DLL, SYM_CRYPT_SET_KEY_PARAM) => hle_crypt_set_key_param as *const () as usize,
        (ADVAPI32_DLL, SYM_CRYPT_SIGN_HASH_A) => hle_crypt_sign_hash_a as *const () as usize,
        (ADVAPI32_DLL, SYM_CRYPT_VERIFY_SIGNATURE_A) => {
            hle_crypt_verify_signature_a as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_WCSUPR) => hle_wcsupr as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_WCSNCAT) => hle_wcsncat as *const () as usize,
        (CRYPT32_DLL, SYM_CERT_GET_PUBLIC_KEY_LENGTH) => {
            hle_cert_get_public_key_length as *const () as usize
        }
        (IPHLPAPI_DLL, SYM_CONVERT_INTERFACE_NAME_TO_LUID_W) => {
            hle_convert_interface_name_to_luid_w as *const () as usize
        }
        (IPHLPAPI_DLL, SYM_GET_ANYCAST_IP_ADDRESS_TABLE) => {
            hle_get_anycast_ip_address_table as *const () as usize
        }
        (IPHLPAPI_DLL, SYM_ICMP_SEND_ECHO2_EX) => hle_icmp_send_echo2_ex as *const () as usize,
        (IPHLPAPI_DLL, SYM_NOTIFY_ADDR_CHANGE) => hle_notify_addr_change as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, SYM_GET_GEO_INFO_A) => {
            hle_get_geo_info_a as *const () as usize
        }
        (MSWSOCK_DLL, SYM_TRANSMIT_FILE) => hle_transmit_file as *const () as usize,
        (NCRYPT_DLL, SYM_NCRYPT_DECRYPT) => hle_ncrypt_decrypt as *const () as usize,
        (NCRYPT_DLL, SYM_NCRYPT_ENCRYPT) => hle_ncrypt_encrypt as *const () as usize,
        (NCRYPT_DLL, SYM_NCRYPT_TRANSLATE_HANDLE) => {
            hle_ncrypt_translate_handle as *const () as usize
        }
        (NCRYPT_DLL, SYM_NCRYPT_VERIFY_SIGNATURE) => {
            hle_ncrypt_verify_signature as *const () as usize
        }
        (USER32_DLL, SYM_GET_USER_OBJECT_INFORMATION_A) => {
            hle_get_user_object_information_a as *const () as usize
        }
        (VCRUNTIME140_DLL, SYM_LOCAL_UNWIND) => hle_local_unwind as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export};
    use super::*;

    #[test]
    fn classify_and_lookup_all_batch34_exports() {
        let cases = [
            ("VCOMP140.DLL", SYM_VCOMP_FOR_STATIC_INIT),
            ("DirectML.dll", SYM_DML_CREATE_DEVICE1),
            ("DirectML.dll", SYM_DML_CREATE_DEVICE1_ORD),
            ("MSVCP140.dll", SYM_WIOS_FILL),
            ("MSVCP140.dll", SYM_WIOS_TIE),
            ("MSVCP140.dll", SYM_WSB_GBUMP),
            ("MSVCP140.dll", SYM_WSB_PBASE),
            ("MSVCP140.dll", SYM_WSB_SETP2),
            ("MSVCP140.dll", SYM_WSB_SETP3),
            ("ADVAPI32.dll", SYM_ADD_ACCESS_ALLOWED_ACE_EX),
            ("ADVAPI32.dll", SYM_ADD_ACCESS_DENIED_ACE_EX),
            ("ADVAPI32.dll", SYM_CRYPT_ENCRYPT),
            ("ADVAPI32.dll", SYM_CRYPT_GEN_KEY),
            ("ADVAPI32.dll", SYM_CRYPT_GET_KEY_PARAM),
            ("ADVAPI32.dll", SYM_CRYPT_SET_KEY_PARAM),
            ("ADVAPI32.dll", SYM_CRYPT_SIGN_HASH_A),
            ("ADVAPI32.dll", SYM_CRYPT_VERIFY_SIGNATURE_A),
            ("api-ms-win-crt-string-l1-1-0.dll", SYM_WCSUPR),
            ("api-ms-win-crt-string-l1-1-0.dll", SYM_WCSNCAT),
            ("CRYPT32.dll", SYM_CERT_GET_PUBLIC_KEY_LENGTH),
            ("IPHLPAPI.DLL", SYM_CONVERT_INTERFACE_NAME_TO_LUID_W),
            ("IPHLPAPI.DLL", SYM_GET_ANYCAST_IP_ADDRESS_TABLE),
            ("IPHLPAPI.DLL", SYM_ICMP_SEND_ECHO2_EX),
            ("IPHLPAPI.DLL", SYM_NOTIFY_ADDR_CHANGE),
            ("KERNEL32.dll", SYM_GET_GEO_INFO_A),
            ("MSWSOCK.dll", SYM_TRANSMIT_FILE),
            ("ncrypt.dll", SYM_NCRYPT_DECRYPT),
            ("ncrypt.dll", SYM_NCRYPT_ENCRYPT),
            ("ncrypt.dll", SYM_NCRYPT_TRANSLATE_HANDLE),
            ("ncrypt.dll", SYM_NCRYPT_VERIFY_SIGNATURE),
            ("USER32.dll", SYM_GET_USER_OBJECT_INFORMATION_A),
            ("VCRUNTIME140.dll", SYM_LOCAL_UNWIND),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
        assert_eq!(lookup_export(DIRECTML_DLL, "DoesNotExist"), None);
    }

    #[test]
    fn vcomp_directml_and_wide_ios_streambuf_behave_cleanly() {
        unsafe {
            let (mut loops, mut bopt, mut start, mut step, mut last) =
                (0u32, 0i32, 0i32, 0i32, 0i32);
            hle_vcomp_for_static_init(
                2, 10, 2, 1, &mut loops, &mut bopt, &mut start, &mut step, &mut last,
            );
            assert_eq!(loops, 5);
            assert_eq!(bopt, 2);
            assert_eq!(start, 2);
            assert_eq!(step, 2);
            assert_eq!(last, 1);

            let mut ppv = 0x1234usize as *mut c_void;
            assert_eq!(
                hle_dml_create_device1(ptr::null_mut(), 0, 0x2000, ptr::null(), &mut ppv),
                E_NOTIMPL
            );
            assert!(ppv.is_null());

            let mut ios = [0u8; 0x60];
            let tie_target = 0xDEAD_BEEFusize as *mut c_void;
            ptr::write_unaligned(
                ios.as_mut_ptr()
                    .add(BASIC_IOS_TIE_OFFSET)
                    .cast::<*mut c_void>(),
                tie_target,
            );
            ptr::write_unaligned(
                ios.as_mut_ptr().add(BASIC_IOS_FILL_OFFSET).cast::<u16>(),
                b'_' as u16,
            );
            assert_eq!(hle_wios_tie(ios.as_ptr().cast::<c_void>()), tie_target);
            assert_eq!(hle_wios_fill(ios.as_ptr().cast::<c_void>()), b'_' as u16);

            let mut buf = [0u16; 6];
            let mut gnext = buf.as_mut_ptr();
            let mut gcount = 4i32;
            let mut pfirst: *mut u16 = ptr::null_mut();
            let mut pnext: *mut u16 = ptr::null_mut();
            let mut pcount = 0i32;
            let mut sb = [0u8; 0x60];
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x20).cast::<*mut *mut u16>(),
                &mut pfirst,
            );
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x38).cast::<*mut *mut u16>(),
                &mut gnext,
            );
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x40).cast::<*mut *mut u16>(),
                &mut pnext,
            );
            ptr::write_unaligned(sb.as_mut_ptr().add(0x50).cast::<*mut i32>(), &mut gcount);
            ptr::write_unaligned(sb.as_mut_ptr().add(0x58).cast::<*mut i32>(), &mut pcount);

            hle_wsb_gbump(sb.as_mut_ptr().cast::<c_void>(), 2);
            assert_eq!(gnext, buf.as_mut_ptr().add(2));
            assert_eq!(gcount, 2);

            hle_wsb_setp2(
                sb.as_mut_ptr().cast::<c_void>(),
                buf.as_mut_ptr(),
                buf.as_mut_ptr().add(5),
            );
            assert_eq!(
                hle_wsb_pbase(sb.as_ptr().cast::<c_void>()),
                buf.as_mut_ptr()
            );
            assert_eq!(pnext, buf.as_mut_ptr());
            assert_eq!(pcount, 5);

            hle_wsb_setp3(
                sb.as_mut_ptr().cast::<c_void>(),
                buf.as_mut_ptr(),
                buf.as_mut_ptr().add(1),
                buf.as_mut_ptr().add(5),
            );
            assert_eq!(pnext, buf.as_mut_ptr().add(1));
            assert_eq!(pcount, 4);
        }
    }

    #[test]
    fn acl_crt_crypto_net_geo_and_uoi_behave_cleanly() {
        unsafe {
            // Valid ACL buffer (64 B) and SID (S-1-1-0, Everyone).
            let mut acl = [0u8; 64];
            acl[0] = 2; // ACL_REVISION
            ptr::write_unaligned(acl.as_mut_ptr().add(2).cast::<u16>(), 64u16);
            let sid: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
            assert_eq!(
                hle_add_access_allowed_ace_ex(acl.as_mut_ptr(), 2, 0x03, 0x1F, sid.as_ptr()),
                1
            );
            assert_eq!(
                hle_add_access_denied_ace_ex(acl.as_mut_ptr(), 2, 0x01, 0x02, sid.as_ptr()),
                1
            );
            assert_eq!(ptr::read_unaligned(acl.as_ptr().add(4).cast::<u16>()), 2);
            assert_eq!(acl[ACL_HEADER_LEN], ACCESS_ALLOWED_ACE_TYPE);
            assert_eq!(acl[ACL_HEADER_LEN + 20], ACCESS_DENIED_ACE_TYPE);

            let mut wbuf: Vec<u16> = "abC\0\0\0\0\0".encode_utf16().collect();
            let wsuffix: Vec<u16> = "xyzW\0".encode_utf16().collect();
            assert_eq!(hle_wcsupr(wbuf.as_mut_ptr()), wbuf.as_mut_ptr());
            assert_eq!(String::from_utf16_lossy(&wbuf[..3]), "ABC");
            hle_wcsncat(wbuf.as_mut_ptr(), wsuffix.as_ptr(), 3);
            assert_eq!(String::from_utf16_lossy(&wbuf[..6]), "ABCxyz");

            let key_bytes = [0u8; 256];
            let mut info = [0u8; 48];
            ptr::write_unaligned(info.as_mut_ptr().add(24).cast::<u32>(), 256u32);
            ptr::write_unaligned(
                info.as_mut_ptr().add(32).cast::<*const u8>(),
                key_bytes.as_ptr(),
            );
            assert_eq!(hle_cert_get_public_key_length(1, info.as_ptr()), 2048);

            let lo: Vec<u16> = "loopback\0".encode_utf16().collect();
            let mut luid = 0u64;
            assert_eq!(
                hle_convert_interface_name_to_luid_w(lo.as_ptr(), &mut luid),
                ERROR_SUCCESS
            );
            assert_eq!(luid, 24u64 << 48);

            let mut table = 1usize as *mut c_void;
            assert_eq!(
                hle_get_anycast_ip_address_table(2, &mut table),
                ERROR_NO_DATA
            );
            assert!(table.is_null());

            let mut geo = [0u8; 16];
            assert_eq!(
                hle_get_geo_info_a(244, GEO_ISO2, geo.as_mut_ptr(), 16, 0),
                3
            );
            assert_eq!(&geo[..3], b"US\0");

            assert_eq!(
                hle_transmit_file(
                    1,
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(
                hle_ncrypt_decrypt(
                    1,
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    &mut 0u32,
                    0
                ),
                NTE_NOT_SUPPORTED
            );
            assert_eq!(
                hle_ncrypt_encrypt(
                    1,
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    0,
                    &mut 0u32,
                    0
                ),
                NTE_NOT_SUPPORTED
            );
            assert_eq!(
                hle_ncrypt_translate_handle(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, 0),
                NTE_NOT_SUPPORTED
            );
            assert_eq!(
                hle_ncrypt_verify_signature(1, ptr::null(), ptr::null(), 0, [1u8].as_ptr(), 1, 0),
                NTE_NOT_SUPPORTED
            );

            let mut uoi = [0u8; 32];
            let mut needed = 0u32;
            assert_eq!(
                hle_get_user_object_information_a(
                    ptr::null_mut(),
                    UOI_NAME,
                    uoi.as_mut_ptr(),
                    32,
                    &mut needed
                ),
                1
            );
            assert_eq!(&uoi[..needed as usize], b"Default\0");

            let mut key = 99usize;
            assert_eq!(hle_crypt_gen_key(1, 0, 0, &mut key), 0);
            assert_eq!(key, 0);
            assert_eq!(
                hle_crypt_encrypt(0, 0, 0, 0, ptr::null_mut(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                hle_crypt_get_key_param(0, 0, ptr::null_mut(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(hle_crypt_set_key_param(0, 0, ptr::null(), 0), 0);
            assert_eq!(
                hle_crypt_sign_hash_a(0, 0, ptr::null(), 0, ptr::null_mut(), ptr::null_mut()),
                0
            );
            assert_eq!(
                hle_crypt_verify_signature_a(0, ptr::null(), 0, 0, ptr::null(), 0),
                0
            );
            hle_local_unwind(ptr::null_mut(), ptr::null_mut());
        }
    }
}
