//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch9_ext`):
//! covers `biome.exe`, `lsd.exe`, `xh.exe`, and `curl.exe` imports across
//! `kernel32`, `advapi32`, `iphlpapi`, `secur32`, `crypt32`, `user32`,
//! `normaliz`, `wldap32`, and `ucrtbase`/`msvcrt`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment reads, and zero GPU dependencies.

use super::cli_batch6_ext::hle_wait_named_pipe_w;
use super::cli_batch8_ext::hle_crt_wopen;
use super::crt_gdi_ext::hle_crt_fopen_s;
use super::godot_msvcrt_gdi_final::hle_crt_remove;
use super::secur32_ext;
use super::{
    default_os_ext, read_cstr_bounded, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{fence, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::UNIX_EPOCH;

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const SECUR32_DLL: &str = "secur32.dll";
const SSPICLI_DLL: &str = "sspicli.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const USER32_DLL: &str = "user32.dll";
const NORMALIZ_DLL: &str = "normaliz.dll";
const WLDAP32_DLL: &str = "wldap32.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_NO_MORE_FILES: u32 = 18;
const SEC_E_OK: i32 = 0;
const SEC_E_INVALID_HANDLE: i32 = 0x8009_0301u32 as i32;
const SEC_E_UNSUPPORTED_FUNCTION: i32 = 0x8009_0302u32 as i32;
const LDAP_SERVER_DOWN: u32 = 0x51;
const LDAP_PARAM_ERROR: u32 = 0x59;

const ENOENT: i32 = 2;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

static LDAP_SANDBOX_ERR_STR: &[u8] = b"LDAP disabled in sandbox\0";

macro_rules! cli9_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch9_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch9_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch9_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
        /// Win64 ABI HLE export entrypoint (`cli_batch9_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[derive(Debug, Clone)]
struct FindEntry {
    attrib: u32,
    time_create: i64,
    time_access: i64,
    time_write: i64,
    size: u64,
    name: String,
}

/// Win64 `struct _wfinddata32_t` layout (540 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FindData32W {
    pub attrib: u32,
    pub time_create: i32,
    pub time_access: i32,
    pub time_write: i32,
    pub size: u32,
    pub name: [u16; 260],
}

const _: () = assert!(size_of::<FindData32W>() == 540);

/// Win64 `struct _wfinddata64_t` layout (560 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FindData64W {
    pub attrib: u32,
    pub _pad: u32,
    pub time_create: i64,
    pub time_access: i64,
    pub time_write: i64,
    pub size: i64,
    pub name: [u16; 260],
}

#[derive(Debug)]
struct FindSearchState {
    entries: Vec<FindEntry>,
    cursor: usize,
}

/// Thread-safe sandboxed state for `cli_batch9_ext` Win64 HLE exports.
#[derive(Debug)]
pub struct CliBatch9State {
    recorder: RwLock<Option<Arc<FlightRecorder>>>,
    vfs: RwLock<Option<Arc<VfsRouter>>>,
    last_error_setter: RwLock<Option<fn(u32)>>,
    next_find_handle: AtomicIsize,
    find_handles: Mutex<BTreeMap<isize, FindSearchState>>,
}

impl Default for CliBatch9State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch9State {
    /// Creates a new isolated `CliBatch9State`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            recorder: RwLock::new(None),
            vfs: RwLock::new(None),
            last_error_setter: RwLock::new(None),
            next_find_handle: AtomicIsize::new(0x9000),
            find_handles: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a sandboxed [`VfsRouter`] for `_findfirst64i32` / `_sopen_s`.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Attaches the runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped recorder and `SetLastError` hooks.
    pub fn detach_runtime_hooks(&self) {
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Resets transient search handles.
    pub fn reset(&self) {
        self.find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_find_handle.store(0x9000, Ordering::Release);
    }

    fn set_last_error(&self, code: u32) {
        if let Some(setter) = *self
            .last_error_setter
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(code);
        }
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        let rec = self
            .recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(r) = rec.as_deref() {
            r.record_hle_call(dll, sym, disp);
        }
    }
}

// ---- 1. kernel32.dll ----

/// Win64 `MODULEENTRY32` (`tlhelp32.h`, 568 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ModuleEntry32A {
    pub dw_size: u32,
    pub th32_module_id: u32,
    pub th32_process_id: u32,
    pub glblcnt_usage: u32,
    pub proccnt_usage: u32,
    pub mod_base_addr: *mut u8,
    pub mod_base_size: u32,
    pub h_module: *mut c_void,
    pub sz_module: [u8; 256],
    pub sz_exe_path: [u8; 260],
}

const _: () = assert!(size_of::<ModuleEntry32A>() == 568);

cli9_abi_fn!(pub hle_flush_process_write_buffers() {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(KERNEL32_DLL, "FlushProcessWriteBuffers", HleCallDisposition::Handled);
    fence(Ordering::SeqCst);
});

cli9_abi_fn!(pub hle_module32_first(
    h_snapshot: *mut c_void,
    lpme: *mut ModuleEntry32A,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(KERNEL32_DLL, "Module32First", HleCallDisposition::Handled);
    if h_snapshot.is_null() || h_snapshot == (-1isize as usize as *mut c_void) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lpme) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller verified `lpme` is writable for `ModuleEntry32A`.
    let dw_size = unsafe { ptr::read_unaligned(&raw const (*lpme).dw_size) };
    if (dw_size as usize) < size_of::<ModuleEntry32A>() {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let mut entry = ModuleEntry32A {
        dw_size,
        th32_module_id: 1,
        th32_process_id: 1,
        glblcnt_usage: 1,
        proccnt_usage: 1,
        mod_base_addr: 0x0001_4000_0000usize as *mut u8,
        mod_base_size: 0x10000,
        h_module: 0x0001_4000_0000usize as *mut c_void,
        sz_module: [0; 256],
        sz_exe_path: [0; 260],
    };
    let mod_name = b"module.exe";
    entry.sz_module[..mod_name.len()].copy_from_slice(mod_name);
    let exe_path = b"C:\\module.exe";
    entry.sz_exe_path[..exe_path.len()].copy_from_slice(exe_path);
    // SAFETY: `lpme` was validated writable above.
    unsafe { ptr::write_unaligned(lpme, entry) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli9_abi_fn!(pub hle_module32_next(
    _h_snapshot: *mut c_void,
    _lpme: *mut ModuleEntry32A,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(KERNEL32_DLL, "Module32Next", HleCallDisposition::Handled);
    st.set_last_error(ERROR_NO_MORE_FILES);
    0
});

cli9_abi_fn!(pub hle_wait_named_pipe_a(
    lp_named_pipe_name: *const u8,
    n_time_out: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(KERNEL32_DLL, "WaitNamedPipeA", HleCallDisposition::Handled);
    let Some(name) = (unsafe { read_cstr_bounded(lp_named_pipe_name, 512) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: `wide` is NUL-terminated UTF-16LE.
    unsafe { hle_wait_named_pipe_w(wide.as_ptr(), n_time_out) }
});

// ---- 2. advapi32.dll ----

/// Win64 `TRUSTEE_W` (`accctrl.h`, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TrusteeW {
    pub p_multiple_trustee: *mut c_void,
    pub multiple_trustee_operation: u32,
    pub trustee_form: u32,
    pub trustee_type: u32,
    pub ptstr_name: *mut c_void,
}

const _: () = assert!(size_of::<TrusteeW>() == 32);

cli9_abi_fn!(pub hle_build_trustee_with_sid_w(
    p_trustee: *mut TrusteeW,
    p_sid: *mut c_void,
) {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(ADVAPI32_DLL, "BuildTrusteeWithSidW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(p_trustee) {
        return;
    }
    let trustee = TrusteeW {
        p_multiple_trustee: ptr::null_mut(),
        multiple_trustee_operation: 0,
        trustee_form: 0, // TRUSTEE_IS_SID
        trustee_type: 0, // TRUSTEE_IS_UNKNOWN
        ptstr_name: p_sid,
    };
    // SAFETY: `p_trustee` was validated writable above.
    unsafe { ptr::write_unaligned(p_trustee, trustee) };
});

cli9_abi_fn!(pub hle_get_effective_rights_from_acl_w(
    _pacl: *mut c_void,
    _p_trustee: *mut c_void,
    p_access_rights: *mut u32,
) -> u32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(
        ADVAPI32_DLL,
        "GetEffectiveRightsFromAclW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(p_access_rights) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: `p_access_rights` was validated writable above.
    unsafe { ptr::write_unaligned(p_access_rights, 0x001F_01FF) }; // FILE_ALL_ACCESS
    ERROR_SUCCESS
});

// ---- 3. iphlpapi.dll ----

cli9_abi_fn!(pub hle_convert_length_to_ipv4_mask(
    mask_length: u32,
    mask: *mut u32,
) -> u32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "ConvertLengthToIpv4Mask",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(mask) {
        return ERROR_INVALID_PARAMETER;
    }
    if mask_length > 32 {
        // SAFETY: `mask` was validated writable above.
        unsafe { ptr::write_unaligned(mask, u32::MAX) };
        return ERROR_INVALID_PARAMETER;
    }
    let host_mask = if mask_length == 0 {
        0u32
    } else {
        !0u32 << (32 - mask_length)
    };
    // SAFETY: NetIO returns IPv4 masks in network byte order.
    unsafe { ptr::write_unaligned(mask, host_mask.to_be()) };
    ERROR_SUCCESS
});

cli9_abi_fn!(pub hle_convert_interface_luid_to_index(
    interface_luid: *const u64,
    interface_index: *mut u32,
) -> u32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(
        IPHLPAPI_DLL,
        "ConvertInterfaceLuidToIndex",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(interface_luid) || !is_valid_guest_mut_ptr(interface_index) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: `interface_index` was validated writable above.
    unsafe { ptr::write_unaligned(interface_index, 1) };
    ERROR_SUCCESS
});

// ---- 4. secur32.dll ----

cli9_abi_fn!(pub hle_apply_control_token(
    ph_context: *mut c_void,
    p_input: *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(SECUR32_DLL, "ApplyControlToken", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(ph_context) || !is_valid_guest_mut_ptr(p_input) {
        return SEC_E_INVALID_HANDLE;
    }
    SEC_E_OK
});

#[repr(C)]
struct SecurityFunctionTableA {
    dw_version: u32,
    _pad: u32,
    slots: [usize; 27],
}

const _: () = assert!(size_of::<SecurityFunctionTableA>() == 224);

cli9_abi_fn!(hle_sspi_a_unsupported() -> i32 {
    SEC_E_UNSUPPORTED_FUNCTION
});

cli9_abi_fn!(pub hle_init_security_interface_a() -> *mut c_void {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(
        SECUR32_DLL,
        "InitSecurityInterfaceA",
        HleCallDisposition::Handled,
    );
    static TABLE: OnceLock<SecurityFunctionTableA> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let sspi = |name: &str| -> usize {
            secur32_ext::lookup_export(name)
                .map_or(hle_sspi_a_unsupported as *const () as usize, |a| a as usize)
        };
        let stub = hle_sspi_a_unsupported as *const () as usize;
        let mut slots = [stub; 27];
        slots[0] = sspi("EnumerateSecurityPackagesA");
        slots[1] = sspi("QueryCredentialsAttributesA");
        slots[2] = sspi("AcquireCredentialsHandleA");
        slots[3] = sspi("FreeCredentialsHandle");
        slots[5] = sspi("InitializeSecurityContextA");
        slots[6] = sspi("AcceptSecurityContext");
        slots[7] = sspi("CompleteAuthToken");
        slots[8] = sspi("DeleteSecurityContext");
        slots[9] = hle_apply_control_token as *const () as usize;
        slots[10] = sspi("QueryContextAttributesA");
        slots[13] = sspi("QuerySecurityPackageInfoA");
        slots[16] = sspi("FreeContextBuffer");
        slots[24] = sspi("EncryptMessage");
        slots[25] = sspi("DecryptMessage");
        SecurityFunctionTableA {
            dw_version: 0x0001_0000,
            _pad: 0,
            slots,
        }
    });
    (table as *const SecurityFunctionTableA) as *mut c_void
});

// ---- 5. crypt32.dll & user32.dll ----

cli9_abi_fn!(pub hle_cert_get_intended_key_usage(
    _dw_cert_encoding_type: u32,
    p_cert_info: *const c_void,
    pb_key_usage: *mut u8,
    cb_key_usage: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(
        CRYPT32_DLL,
        "CertGetIntendedKeyUsage",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(p_cert_info)
        || !is_valid_guest_mut_ptr(pb_key_usage)
        || cb_key_usage == 0
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller verified `pb_key_usage` is writable for `cb_key_usage` bytes.
    unsafe { ptr::write_bytes(pb_key_usage, 0, (cb_key_usage as usize).min(64)) };
    // Per Windows SDK: FALSE with GetLastError() == 0 indicates no Key Usage extension present.
    st.set_last_error(ERROR_SUCCESS);
    0
});

cli9_abi_fn!(pub hle_find_window_a(
    _lp_class_name: *const u8,
    _lp_window_name: *const u8,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(USER32_DLL, "FindWindowA", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    ptr::null_mut()
});

// ---- 6. normaliz.dll (`IdnToAscii` / `IdnToUnicode`, RFC 3492 Punycode) ----

const PUNY_BASE: u32 = 36;
const PUNY_TMIN: u32 = 1;
const PUNY_TMAX: u32 = 26;
const PUNY_SKEW: u32 = 38;
const PUNY_DAMP: u32 = 700;
const PUNY_INITIAL_BIAS: u32 = 72;
const PUNY_INITIAL_N: u32 = 128;

fn punycode_adapt(mut delta: u32, num_points: u32, first_time: bool) -> u32 {
    delta = if first_time {
        delta / PUNY_DAMP
    } else {
        delta / 2
    };
    delta += delta / num_points;
    let mut k = 0u32;
    while delta > ((PUNY_BASE - PUNY_TMIN) * PUNY_TMAX) / 2 {
        delta /= PUNY_BASE - PUNY_TMIN;
        k += PUNY_BASE;
    }
    k + (((PUNY_BASE - PUNY_TMIN + 1) * delta) / (delta + PUNY_SKEW))
}

fn punycode_digit_to_ascii(d: u32) -> u8 {
    if d < 26 {
        b'a' + (d as u8)
    } else {
        b'0' + ((d - 26) as u8)
    }
}

fn punycode_ascii_to_digit(b: u8) -> Option<u32> {
    match b {
        b'a'..=b'z' => Some(u32::from(b - b'a')),
        b'A'..=b'Z' => Some(u32::from(b - b'A')),
        b'0'..=b'9' => Some(u32::from(b - b'0') + 26),
        _ => None,
    }
}

fn punycode_encode_label(label: &str) -> Result<String, ()> {
    if label.is_ascii() {
        return Ok(label.to_ascii_lowercase());
    }
    let input: Vec<u32> = label.chars().map(u32::from).collect();
    let mut out = String::from("xn--");
    let mut basic_len = 0usize;
    for &cp in &input {
        if cp < 128 {
            out.push((cp as u8 as char).to_ascii_lowercase());
            basic_len += 1;
        }
    }
    let mut h = basic_len;
    if basic_len > 0 {
        out.push('-');
    }
    let mut n = PUNY_INITIAL_N;
    let mut delta = 0u32;
    let mut bias = PUNY_INITIAL_BIAS;
    while h < input.len() {
        let m = input.iter().copied().filter(|&c| c >= n).min().ok_or(())?;
        delta = delta
            .checked_add((m - n).checked_mul((h + 1) as u32).ok_or(())?)
            .ok_or(())?;
        n = m;
        for &cp in &input {
            if cp < n {
                delta = delta.checked_add(1).ok_or(())?;
            } else if cp == n {
                let mut q = delta;
                let mut k = PUNY_BASE;
                loop {
                    let t = if k <= bias {
                        PUNY_TMIN
                    } else if k >= bias + PUNY_TMAX {
                        PUNY_TMAX
                    } else {
                        k - bias
                    };
                    if q < t {
                        break;
                    }
                    let digit = t + ((q - t) % (PUNY_BASE - t));
                    out.push(punycode_digit_to_ascii(digit) as char);
                    q = (q - t) / (PUNY_BASE - t);
                    k += PUNY_BASE;
                }
                out.push(punycode_digit_to_ascii(q) as char);
                bias = punycode_adapt(delta, (h + 1) as u32, h == basic_len);
                delta = 0;
                h += 1;
            }
        }
        delta += 1;
        n += 1;
    }
    Ok(out)
}

fn punycode_decode_label(label: &str) -> Result<String, ()> {
    let Some(rest) = label
        .strip_prefix("xn--")
        .or_else(|| label.strip_prefix("XN--"))
    else {
        return Ok(label.to_owned());
    };
    let rest_bytes = rest.as_bytes();
    let (basic_part, encoded) = match rest.rfind('-') {
        Some(pos) => (&rest[..pos], &rest_bytes[pos + 1..]),
        None => ("", rest_bytes),
    };
    let mut output: Vec<u32> = basic_part.chars().map(u32::from).collect();
    let mut n = PUNY_INITIAL_N;
    let mut i = 0u32;
    let mut bias = PUNY_INITIAL_BIAS;
    let mut idx = 0usize;
    while idx < encoded.len() {
        let old_i = i;
        let mut w = 1u32;
        let mut k = PUNY_BASE;
        loop {
            if idx >= encoded.len() {
                return Err(());
            }
            let digit = punycode_ascii_to_digit(encoded[idx]).ok_or(())?;
            idx += 1;
            i = i.checked_add(digit.checked_mul(w).ok_or(())?).ok_or(())?;
            let t = if k <= bias {
                PUNY_TMIN
            } else if k >= bias + PUNY_TMAX {
                PUNY_TMAX
            } else {
                k - bias
            };
            if digit < t {
                break;
            }
            w = w.checked_mul(PUNY_BASE - t).ok_or(())?;
            k += PUNY_BASE;
        }
        let next_len = (output.len() + 1) as u32;
        bias = punycode_adapt(i - old_i, next_len, old_i == 0);
        n = n.checked_add(i / next_len).ok_or(())?;
        i %= next_len;
        output.insert(i as usize, n);
        i += 1;
    }
    output
        .into_iter()
        .map(|cp| char::from_u32(cp).ok_or(()))
        .collect()
}

unsafe fn read_utf16_with_len(ptr: *const u16, cch: i32) -> Option<(Vec<u16>, bool)> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    if cch == -1 {
        let mut units = Vec::new();
        for i in 0..4096usize {
            // SAFETY: Caller provides NUL-terminated UTF-16 string.
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                return Some((units, true));
            }
            units.push(u);
        }
        return None;
    }
    if !(1..=4096).contains(&cch) {
        return None;
    }
    let mut units = Vec::with_capacity(cch as usize);
    for i in 0..(cch as usize) {
        // SAFETY: Caller provides `cch` UTF-16 units.
        units.push(unsafe { ptr::read_unaligned(ptr.add(i)) });
    }
    Some((units, false))
}

unsafe fn idn_transform_impl(
    st: &CliBatch9State,
    src_ptr: *const u16,
    cch_src: i32,
    dst_ptr: *mut u16,
    cch_dst: i32,
    to_ascii: bool,
) -> i32 {
    if cch_dst < 0 || (cch_dst > 0 && !is_valid_guest_mut_ptr(dst_ptr)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some((units, nul_terminated)) = (unsafe { read_utf16_with_len(src_ptr, cch_src) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(input) = String::from_utf16(&units) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let normalized = input.replace(['\u{3002}', '\u{FF0E}', '\u{FF61}'], ".");
    let mut converted_labels = Vec::new();
    for label in normalized.split('.') {
        let res = if to_ascii {
            punycode_encode_label(label)
        } else {
            punycode_decode_label(label)
        };
        let Ok(out_label) = res else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        converted_labels.push(out_label);
    }
    let out_str = converted_labels.join(".");
    let mut out_units: Vec<u16> = out_str.encode_utf16().collect();
    if nul_terminated {
        out_units.push(0);
    }
    if cch_dst == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return out_units.len() as i32;
    }
    if out_units.len() > (cch_dst as usize) {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `dst_ptr` was validated writable for `cch_dst` units above.
    unsafe { ptr::copy_nonoverlapping(out_units.as_ptr(), dst_ptr, out_units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    out_units.len() as i32
}

cli9_abi_fn!(pub hle_idn_to_ascii(
    _dw_flags: u32,
    lp_unicode_char_str: *const u16,
    cch_unicode_char: i32,
    lp_ascii_char_str: *mut u16,
    cch_ascii_char: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(NORMALIZ_DLL, "IdnToAscii", HleCallDisposition::Handled);
    unsafe {
        idn_transform_impl(
            st,
            lp_unicode_char_str,
            cch_unicode_char,
            lp_ascii_char_str,
            cch_ascii_char,
            true,
        )
    }
});

cli9_abi_fn!(pub hle_idn_to_unicode(
    _dw_flags: u32,
    lp_ascii_char_str: *const u16,
    cch_ascii_char: i32,
    lp_unicode_char_str: *mut u16,
    cch_unicode_char: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(NORMALIZ_DLL, "IdnToUnicode", HleCallDisposition::Handled);
    unsafe {
        idn_transform_impl(
            st,
            lp_ascii_char_str,
            cch_ascii_char,
            lp_unicode_char_str,
            cch_unicode_char,
            false,
        )
    }
});

// ---- 7. wldap32.dll (sandboxed LDAP stubs, zero network) ----

cli9_abi_fn!(pub hle_ber_free(_p_ber: *mut c_void, _fbuf: i32) {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ber_free", HleCallDisposition::Stubbed);
});

cli9_abi_fn!(pub hle_ldap_err2string(_err: u32) -> *const u8 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_err2string", HleCallDisposition::Stubbed);
    LDAP_SANDBOX_ERR_STR.as_ptr()
});

cli9_abi_fn!(pub hle_ldap_init(_host_name: *const u8, _port_number: u32) -> *mut c_void {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(WLDAP32_DLL, "ldap_init", HleCallDisposition::Stubbed);
    st.set_last_error(ERROR_FILE_NOT_FOUND);
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_sslinit(
    _host_name: *const u8,
    _port_number: u32,
    _secure: i32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(WLDAP32_DLL, "ldap_sslinit", HleCallDisposition::Stubbed);
    st.set_last_error(ERROR_FILE_NOT_FOUND);
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_bind_s(
    _ld: *mut c_void,
    _dn: *const u8,
    _cred: *const u8,
    _method: u32,
) -> u32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_bind_s", HleCallDisposition::Stubbed);
    LDAP_SERVER_DOWN
});

cli9_abi_fn!(pub hle_ldap_simple_bind_s(
    _ld: *mut c_void,
    _dn: *const u8,
    _passwd: *const u8,
) -> u32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_simple_bind_s", HleCallDisposition::Stubbed);
    LDAP_SERVER_DOWN
});

cli9_abi_fn!(pub hle_ldap_unbind_s(_ld: *mut c_void) -> u32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_unbind_s", HleCallDisposition::Stubbed);
    0
});

cli9_abi_fn!(pub hle_ldap_set_option(
    _ld: *mut c_void,
    _option: i32,
    _invalue: *const c_void,
) -> u32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_set_option", HleCallDisposition::Stubbed);
    LDAP_PARAM_ERROR
});

cli9_abi_fn!(pub hle_ldap_search_s(
    _ld: *mut c_void,
    _base: *const u8,
    _scope: u32,
    _filter: *const u8,
    _attrs: *mut *mut u8,
    _attrsonly: u32,
    res: *mut *mut c_void,
) -> u32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_search_s", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(res) {
        // SAFETY: `res` was validated writable above.
        unsafe { ptr::write_unaligned(res, ptr::null_mut()) };
    }
    LDAP_SERVER_DOWN
});

cli9_abi_fn!(pub hle_ldap_first_entry(_ld: *mut c_void, _res: *mut c_void) -> *mut c_void {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_first_entry", HleCallDisposition::Stubbed);
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_next_entry(_ld: *mut c_void, _entry: *mut c_void) -> *mut c_void {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_next_entry", HleCallDisposition::Stubbed);
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_first_attribute(
    _ld: *mut c_void,
    _entry: *mut c_void,
    ptr_out: *mut *mut c_void,
) -> *mut u8 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_first_attribute", HleCallDisposition::Stubbed);
    if is_valid_guest_mut_ptr(ptr_out) {
        // SAFETY: `ptr_out` was validated writable above.
        unsafe { ptr::write_unaligned(ptr_out, ptr::null_mut()) };
    }
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_next_attribute(
    _ld: *mut c_void,
    _entry: *mut c_void,
    _ptr_in: *mut c_void,
) -> *mut u8 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_next_attribute", HleCallDisposition::Stubbed);
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_get_dn(_ld: *mut c_void, _entry: *mut c_void) -> *mut u8 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_get_dn", HleCallDisposition::Stubbed);
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_get_values_len(
    _ld: *mut c_void,
    _entry: *mut c_void,
    _attr: *const u8,
) -> *mut *mut c_void {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_get_values_len", HleCallDisposition::Stubbed);
    ptr::null_mut()
});

cli9_abi_fn!(pub hle_ldap_memfree(_block: *mut c_void) {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_memfree", HleCallDisposition::Stubbed);
});

cli9_abi_fn!(pub hle_ldap_msgfree(_res: *mut c_void) -> u32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_msgfree", HleCallDisposition::Stubbed);
    0
});

cli9_abi_fn!(pub hle_ldap_value_free_len(_vals: *mut *mut c_void) -> u32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(WLDAP32_DLL, "ldap_value_free_len", HleCallDisposition::Stubbed);
    0
});

// ---- 8. ucrtbase.dll / msvcrt.dll ----

/// Win64 `_finddata64i32_t` (`corecrt_io.h`, 296 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FindData64i32 {
    pub attrib: u32,
    pub time_create: i64,
    pub time_access: i64,
    pub time_write: i64,
    pub size: u32,
    pub name: [u8; 260],
}

const _: () = assert!(size_of::<FindData64i32>() == 296);

cli9_abi_fn!(pub hle_crt_byteswap_ushort(val: u16) -> u16 {
    val.swap_bytes()
});

cli9_abi_fn!(pub hle_crt_byteswap_ulong(val: u32) -> u32 {
    val.swap_bytes()
});

cli9_abi_fn!(pub hle_crt_fsopen(
    filename: *const u8,
    mode: *const u8,
    _shflag: i32,
) -> *mut c_void {
    default_os_ext()
        .cli_batch9_ext
        .record_call(UCRTBASE_DLL, "_fsopen", HleCallDisposition::Handled);
    let mut fp: *mut c_void = ptr::null_mut();
    // SAFETY: Forwards guest pointers to `hle_crt_fopen_s`.
    let rc = unsafe { hle_crt_fopen_s(&raw mut fp, filename, mode) };
    if rc == 0 {
        fp
    } else {
        ptr::null_mut()
    }
});

cli9_abi_fn!(pub hle_crt_sopen_s(
    pfh: *mut i32,
    filename: *const u8,
    oflag: i32,
    _shflag: i32,
    pmode: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(UCRTBASE_DLL, "_sopen_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pfh) {
        return EINVAL;
    }
    // SAFETY: `pfh` was validated writable above.
    unsafe { ptr::write_unaligned(pfh, -1) };
    let Some(path) = (unsafe { read_cstr_bounded(filename, 4096) }) else {
        return EINVAL;
    };
    let wide: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
    // SAFETY: `wide` is NUL-terminated UTF-16LE.
    let fd = unsafe { hle_crt_wopen(wide.as_ptr(), oflag, pmode) };
    if fd < 0 {
        return ENOENT;
    }
    // SAFETY: `pfh` was validated writable above.
    unsafe { ptr::write_unaligned(pfh, fd) };
    0
});

cli9_abi_fn!(pub hle_crt_unlink(path: *const u8) -> i32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(UCRTBASE_DLL, "_unlink", HleCallDisposition::Handled);
    // SAFETY: Forwards to `godot_msvcrt_gdi_final::hle_crt_remove`.
    unsafe { hle_crt_remove(path) }
});

cli9_abi_fn!(pub hle_crt_strncpy_s(
    dst: *mut u8,
    dst_sz: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(UCRTBASE_DLL, "strncpy_s", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(dst) || dst_sz == 0 {
        return EINVAL;
    }
    if !is_valid_guest_ptr(src) {
        // SAFETY: `dst_sz > 0` and `dst` is writable.
        unsafe { ptr::write_unaligned(dst, 0) };
        return EINVAL;
    }
    let truncate = count == usize::MAX;
    let max_read = if truncate { dst_sz } else { count };
    let mut bytes = Vec::new();
    for i in 0..max_read {
        // SAFETY: Caller provides readable `src`.
        let b = unsafe { ptr::read_unaligned(src.add(i)) };
        if b == 0 {
            break;
        }
        if bytes.len() + 1 >= dst_sz {
            if truncate {
                // SAFETY: `bytes.len() < dst_sz`.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                    ptr::write_unaligned(dst.add(bytes.len()), 0);
                }
                return STRUNCATE;
            }
            // SAFETY: `dst_sz > 0`.
            unsafe { ptr::write_unaligned(dst, 0) };
            return ERANGE;
        }
        bytes.push(b);
    }
    // SAFETY: `bytes.len() + 1 <= dst_sz`.
    unsafe {
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        ptr::write_unaligned(dst.add(bytes.len()), 0);
    }
    0
});

cli9_abi_fn!(pub hle_crt_mbstowcs_s(
    p_converted: *mut usize,
    wcstr: *mut u16,
    size_in_words: usize,
    mbstr: *const u8,
    count: usize,
) -> i32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(UCRTBASE_DLL, "mbstowcs_s", HleCallDisposition::Handled);
    if !p_converted.is_null() && !is_valid_guest_mut_ptr(p_converted) {
        return EINVAL;
    }
    if !is_valid_guest_ptr(mbstr) {
        return EINVAL;
    }
    let Some(s) = (unsafe { read_cstr_bounded(mbstr, 65_536) }) else {
        return EINVAL;
    };
    let units: Vec<u16> = s.encode_utf16().collect();
    let truncate = count == usize::MAX;
    let src_len = if truncate {
        units.len()
    } else {
        units.len().min(count)
    };
    if wcstr.is_null() && size_in_words == 0 {
        if !p_converted.is_null() {
            // SAFETY: `p_converted` was validated writable above.
            unsafe { ptr::write_unaligned(p_converted, src_len + 1) };
        }
        return 0;
    }
    if !is_valid_guest_mut_ptr(wcstr) || size_in_words == 0 {
        return EINVAL;
    }
    if src_len >= size_in_words {
        if truncate {
            let copy_len = size_in_words - 1;
            // SAFETY: `wcstr` has capacity `size_in_words`.
            unsafe {
                ptr::copy_nonoverlapping(units.as_ptr(), wcstr, copy_len);
                ptr::write_unaligned(wcstr.add(copy_len), 0);
            }
            if !p_converted.is_null() {
                // SAFETY: `p_converted` was validated writable above.
                unsafe { ptr::write_unaligned(p_converted, size_in_words) };
            }
            return STRUNCATE;
        }
        // SAFETY: `size_in_words > 0`.
        unsafe { ptr::write_unaligned(wcstr, 0) };
        return ERANGE;
    }
    // SAFETY: `src_len + 1 <= size_in_words`.
    unsafe {
        if src_len > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), wcstr, src_len);
        }
        ptr::write_unaligned(wcstr.add(src_len), 0);
    }
    if !p_converted.is_null() {
        // SAFETY: `p_converted` was validated writable above.
        unsafe { ptr::write_unaligned(p_converted, src_len + 1) };
    }
    0
});

cli9_abi_fn!(pub hle_crt_wcstombs_s(
    p_converted: *mut usize,
    mbstr: *mut u8,
    size_in_bytes: usize,
    wcstr: *const u16,
    count: usize,
) -> i32 {
    default_os_ext()
        .cli_batch9_ext
        .record_call(UCRTBASE_DLL, "wcstombs_s", HleCallDisposition::Handled);
    if !p_converted.is_null() && !is_valid_guest_mut_ptr(p_converted) {
        return EINVAL;
    }
    if !is_valid_guest_ptr(wcstr) {
        return EINVAL;
    }
    let mut units = Vec::new();
    for i in 0..65_536usize {
        // SAFETY: Caller provides NUL-terminated UTF-16 string.
        let u = unsafe { ptr::read_unaligned(wcstr.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    let Ok(s) = String::from_utf16(&units) else {
        return EINVAL;
    };
    let bytes = s.as_bytes();
    let truncate = count == usize::MAX;
    let src_len = if truncate {
        bytes.len()
    } else {
        bytes.len().min(count)
    };
    if mbstr.is_null() && size_in_bytes == 0 {
        if !p_converted.is_null() {
            // SAFETY: `p_converted` was validated writable above.
            unsafe { ptr::write_unaligned(p_converted, src_len + 1) };
        }
        return 0;
    }
    if !is_valid_guest_mut_ptr(mbstr) || size_in_bytes == 0 {
        return EINVAL;
    }
    if src_len >= size_in_bytes {
        if truncate {
            let copy_len = size_in_bytes - 1;
            // SAFETY: `mbstr` has capacity `size_in_bytes`.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), mbstr, copy_len);
                ptr::write_unaligned(mbstr.add(copy_len), 0);
            }
            if !p_converted.is_null() {
                // SAFETY: `p_converted` was validated writable above.
                unsafe { ptr::write_unaligned(p_converted, size_in_bytes) };
            }
            return STRUNCATE;
        }
        // SAFETY: `size_in_bytes > 0`.
        unsafe { ptr::write_unaligned(mbstr, 0) };
        return ERANGE;
    }
    // SAFETY: `src_len + 1 <= size_in_bytes`.
    unsafe {
        if src_len > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), mbstr, src_len);
        }
        ptr::write_unaligned(mbstr.add(src_len), 0);
    }
    if !p_converted.is_null() {
        // SAFETY: `p_converted` was validated writable above.
        unsafe { ptr::write_unaligned(p_converted, src_len + 1) };
    }
    0
});

fn glob_match(pattern: &str, candidate: &str) -> bool {
    let p = pattern.as_bytes();
    let s = candidate.as_bytes();
    let (mut pi, mut si) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_si = 0usize;
    while si < s.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi].eq_ignore_ascii_case(&s[si])) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            star_si = si;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_si += 1;
            si = star_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn write_find_entry(dst: *mut FindData64i32, entry: &FindEntry) {
    let mut data = FindData64i32 {
        attrib: entry.attrib,
        time_create: entry.time_create,
        time_access: entry.time_access,
        time_write: entry.time_write,
        size: entry.size.min(u64::from(u32::MAX)) as u32,
        name: [0; 260],
    };
    let bytes = entry.name.as_bytes();
    let copy_len = bytes.len().min(259);
    data.name[..copy_len].copy_from_slice(&bytes[..copy_len]);
    // SAFETY: Caller verified `dst` is writable.
    unsafe { ptr::write_unaligned(dst, data) };
}

fn write_wfind32_entry(dst: *mut FindData32W, entry: &FindEntry) {
    let mut data = FindData32W {
        attrib: entry.attrib,
        time_create: entry
            .time_create
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        time_access: entry
            .time_access
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        time_write: entry
            .time_write
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        size: entry.size.min(u64::from(u32::MAX)) as u32,
        name: [0; 260],
    };
    let units: Vec<u16> = entry.name.encode_utf16().collect();
    let copy_len = units.len().min(259);
    data.name[..copy_len].copy_from_slice(&units[..copy_len]);
    // SAFETY: Caller verified `dst` is writable.
    unsafe { ptr::write_unaligned(dst, data) };
}

fn write_wfind_entry(dst: *mut FindData64W, entry: &FindEntry) {
    let mut data = FindData64W {
        attrib: entry.attrib,
        _pad: 0,
        time_create: entry.time_create,
        time_access: entry.time_access,
        time_write: entry.time_write,
        size: entry.size.min(i64::MAX as u64) as i64,
        name: [0; 260],
    };
    let units: Vec<u16> = entry.name.encode_utf16().collect();
    let copy_len = units.len().min(259);
    data.name[..copy_len].copy_from_slice(&units[..copy_len]);
    // SAFETY: Caller verified `dst` is writable.
    unsafe { ptr::write_unaligned(dst, data) };
}

fn read_wstr_bounded(ptr_w: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr_w) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller guarantees null-terminated UTF-16 string within `max_units`.
        let u = unsafe { ptr::read_unaligned(ptr_w.add(i)) };
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    None
}

fn collect_find_entries(st: &CliBatch9State, spec: &str) -> Option<Vec<FindEntry>> {
    let vfs = st.vfs()?;
    let norm = spec.replace('\\', "/");
    let (dir_guest, pat) = match norm.rsplit_once('/') {
        Some((d, f)) => (if d.is_empty() { "/" } else { d }, f),
        None => (".", norm.as_str()),
    };
    let (_, host_dir) = vfs.resolve_guest_path(dir_guest).ok()?;
    let rd = std::fs::read_dir(&host_dir).ok()?;
    let mut entries = Vec::new();
    for item in rd.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        if !glob_match(pat, &name) {
            continue;
        }
        let Ok(meta) = item.metadata() else {
            continue;
        };
        let attrib = if meta.is_dir() {
            FILE_ATTRIBUTE_DIRECTORY
        } else {
            FILE_ATTRIBUTE_NORMAL
        };
        entries.push(FindEntry {
            attrib,
            time_create: system_time_to_unix_i64(meta.created()),
            time_access: system_time_to_unix_i64(meta.accessed()),
            time_write: system_time_to_unix_i64(meta.modified()),
            size: meta.len(),
            name,
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    if entries.is_empty() {
        None
    } else {
        Some(entries)
    }
}

fn system_time_to_unix_i64(t: std::io::Result<std::time::SystemTime>) -> i64 {
    t.ok()
        .and_then(|st| st.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64)
}

cli9_abi_fn!(pub hle_crt_findfirst64i32(
    filespec: *const u8,
    fileinfo: *mut FindData64i32,
) -> isize {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(UCRTBASE_DLL, "_findfirst64i32", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(fileinfo) {
        return -1;
    }
    let Some(spec) = (unsafe { read_cstr_bounded(filespec, 4096) }) else {
        return -1;
    };
    let Some(entries) = collect_find_entries(st, &spec) else {
        return -1;
    };
    write_find_entry(fileinfo, &entries[0]);
    let handle = st.next_find_handle.fetch_add(1, Ordering::Relaxed);
    st.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            FindSearchState {
                entries,
                cursor: 1,
            },
        );
    handle
});

cli9_abi_fn!(pub hle_crt_wfindfirst(
    filespec: *const u16,
    fileinfo: *mut FindData32W,
) -> isize {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(MSVCRT_DLL, "_wfindfirst", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(fileinfo) {
        return -1;
    }
    let Some(spec) = read_wstr_bounded(filespec, 4096) else {
        return -1;
    };
    let Some(entries) = collect_find_entries(st, &spec) else {
        return -1;
    };
    write_wfind32_entry(fileinfo, &entries[0]);
    let handle = st.next_find_handle.fetch_add(1, Ordering::Relaxed);
    st.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            FindSearchState {
                entries,
                cursor: 1,
            },
        );
    handle
});

cli9_abi_fn!(pub hle_crt_wfindnext(
    handle: isize,
    fileinfo: *mut FindData32W,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(MSVCRT_DLL, "_wfindnext", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(fileinfo) || handle <= 0 {
        return -1;
    }
    let mut guard = st
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(search) = guard.get_mut(&handle) else {
        return -1;
    };
    if search.cursor >= search.entries.len() {
        return -1;
    }
    write_wfind32_entry(fileinfo, &search.entries[search.cursor]);
    search.cursor += 1;
    0
});

cli9_abi_fn!(pub hle_crt_wfindfirst64(
    filespec: *const u16,
    fileinfo: *mut FindData64W,
) -> isize {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(UCRTBASE_DLL, "_wfindfirst64", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(fileinfo) {
        return -1;
    }
    let Some(spec) = read_wstr_bounded(filespec, 4096) else {
        return -1;
    };
    let Some(entries) = collect_find_entries(st, &spec) else {
        return -1;
    };
    write_wfind_entry(fileinfo, &entries[0]);
    let handle = st.next_find_handle.fetch_add(1, Ordering::Relaxed);
    st.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            FindSearchState {
                entries,
                cursor: 1,
            },
        );
    handle
});

cli9_abi_fn!(pub hle_crt_wfindnext64(
    handle: isize,
    fileinfo: *mut FindData64W,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(UCRTBASE_DLL, "_wfindnext64", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(fileinfo) || handle <= 0 {
        return -1;
    }
    let mut guard = st
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(search) = guard.get_mut(&handle) else {
        return -1;
    };
    if search.cursor >= search.entries.len() {
        return -1;
    }
    write_wfind_entry(fileinfo, &search.entries[search.cursor]);
    search.cursor += 1;
    0
});

cli9_abi_fn!(pub hle_crt_findnext64i32(
    handle: isize,
    fileinfo: *mut FindData64i32,
) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(UCRTBASE_DLL, "_findnext64i32", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(fileinfo) || handle <= 0 {
        return -1;
    }
    let mut guard = st
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(search) = guard.get_mut(&handle) else {
        return -1;
    };
    if search.cursor >= search.entries.len() {
        return -1;
    }
    write_find_entry(fileinfo, &search.entries[search.cursor]);
    search.cursor += 1;
    0
});

cli9_abi_fn!(pub hle_crt_findclose(handle: isize) -> i32 {
    let st = &default_os_ext().cli_batch9_ext;
    st.record_call(UCRTBASE_DLL, "_findclose", HleCallDisposition::Handled);
    if handle <= 0 {
        return -1;
    }
    let removed = st
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&handle)
        .is_some();
    if removed {
        0
    } else {
        -1
    }
});

// ---- Classification & Export Lookup ----

/// Classifies `cli_batch9_ext` exports for PE64 import inspection.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "FlushProcessWriteBuffers" | "Module32First" | "Module32Next" | "WaitNamedPipeA",
        )
        | (ADVAPI32_DLL, "BuildTrusteeWithSidW" | "GetEffectiveRightsFromAclW")
        | (IPHLPAPI_DLL, "ConvertLengthToIpv4Mask" | "ConvertInterfaceLuidToIndex")
        | (SECUR32_DLL | SSPICLI_DLL, "ApplyControlToken" | "InitSecurityInterfaceA")
        | (CRYPT32_DLL, "CertGetIntendedKeyUsage")
        | (USER32_DLL, "FindWindowA")
        | (NORMALIZ_DLL, "IdnToAscii" | "IdnToUnicode")
        | (
            UCRTBASE_DLL | MSVCRT_DLL,
            "_fsopen" | "_sopen_s" | "strncpy_s" | "_findfirst64i32" | "_findnext64i32"
            | "_wfindfirst" | "_wfindnext" | "_wfindfirst64" | "_wfindnext64" | "_findclose"
            | "_unlink" | "_byteswap_ulong" | "_byteswap_ushort" | "mbstowcs_s" | "wcstombs_s",
        ) => Some(ImportResolution::HleImplemented),
        (
            WLDAP32_DLL,
            "ber_free"
            | "ldap_bind_s"
            | "ldap_err2string"
            | "ldap_first_attribute"
            | "ldap_first_entry"
            | "ldap_get_dn"
            | "ldap_get_values_len"
            | "ldap_init"
            | "ldap_memfree"
            | "ldap_msgfree"
            | "ldap_next_attribute"
            | "ldap_next_entry"
            | "ldap_search_s"
            | "ldap_set_option"
            | "ldap_simple_bind_s"
            | "ldap_sslinit"
            | "ldap_unbind_s"
            | "ldap_value_free_len",
        ) => Some(ImportResolution::HleStubbed),
        _ => None,
    }
}

/// Resolves a Win64 ABI export function pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, "FlushProcessWriteBuffers") => {
            hle_flush_process_write_buffers as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Module32First") => {
            hle_module32_first as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "Module32Next") => hle_module32_next as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "WaitNamedPipeA") => {
            hle_wait_named_pipe_a as *const () as usize
        }
        (ADVAPI32_DLL, "BuildTrusteeWithSidW") => {
            hle_build_trustee_with_sid_w as *const () as usize
        }
        (ADVAPI32_DLL, "GetEffectiveRightsFromAclW") => {
            hle_get_effective_rights_from_acl_w as *const () as usize
        }
        (IPHLPAPI_DLL, "ConvertLengthToIpv4Mask") => {
            hle_convert_length_to_ipv4_mask as *const () as usize
        }
        (IPHLPAPI_DLL, "ConvertInterfaceLuidToIndex") => {
            hle_convert_interface_luid_to_index as *const () as usize
        }
        (SECUR32_DLL | SSPICLI_DLL, "ApplyControlToken") => {
            hle_apply_control_token as *const () as usize
        }
        (SECUR32_DLL | SSPICLI_DLL, "InitSecurityInterfaceA") => {
            hle_init_security_interface_a as *const () as usize
        }
        (CRYPT32_DLL, "CertGetIntendedKeyUsage") => {
            hle_cert_get_intended_key_usage as *const () as usize
        }
        (USER32_DLL, "FindWindowA") => hle_find_window_a as *const () as usize,
        (NORMALIZ_DLL, "IdnToAscii") => hle_idn_to_ascii as *const () as usize,
        (NORMALIZ_DLL, "IdnToUnicode") => hle_idn_to_unicode as *const () as usize,
        (WLDAP32_DLL, "ber_free") => hle_ber_free as *const () as usize,
        (WLDAP32_DLL, "ldap_bind_s") => hle_ldap_bind_s as *const () as usize,
        (WLDAP32_DLL, "ldap_err2string") => hle_ldap_err2string as *const () as usize,
        (WLDAP32_DLL, "ldap_first_attribute") => hle_ldap_first_attribute as *const () as usize,
        (WLDAP32_DLL, "ldap_first_entry") => hle_ldap_first_entry as *const () as usize,
        (WLDAP32_DLL, "ldap_get_dn") => hle_ldap_get_dn as *const () as usize,
        (WLDAP32_DLL, "ldap_get_values_len") => hle_ldap_get_values_len as *const () as usize,
        (WLDAP32_DLL, "ldap_init") => hle_ldap_init as *const () as usize,
        (WLDAP32_DLL, "ldap_memfree") => hle_ldap_memfree as *const () as usize,
        (WLDAP32_DLL, "ldap_msgfree") => hle_ldap_msgfree as *const () as usize,
        (WLDAP32_DLL, "ldap_next_attribute") => hle_ldap_next_attribute as *const () as usize,
        (WLDAP32_DLL, "ldap_next_entry") => hle_ldap_next_entry as *const () as usize,
        (WLDAP32_DLL, "ldap_search_s") => hle_ldap_search_s as *const () as usize,
        (WLDAP32_DLL, "ldap_set_option") => hle_ldap_set_option as *const () as usize,
        (WLDAP32_DLL, "ldap_simple_bind_s") => hle_ldap_simple_bind_s as *const () as usize,
        (WLDAP32_DLL, "ldap_sslinit") => hle_ldap_sslinit as *const () as usize,
        (WLDAP32_DLL, "ldap_unbind_s") => hle_ldap_unbind_s as *const () as usize,
        (WLDAP32_DLL, "ldap_value_free_len") => hle_ldap_value_free_len as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_fsopen") => hle_crt_fsopen as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_sopen_s") => hle_crt_sopen_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "strncpy_s") => hle_crt_strncpy_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_findfirst64i32") => {
            hle_crt_findfirst64i32 as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_findnext64i32") => {
            hle_crt_findnext64i32 as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_wfindfirst") => hle_crt_wfindfirst as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wfindnext") => hle_crt_wfindnext as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wfindfirst64") => hle_crt_wfindfirst64 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wfindnext64") => hle_crt_wfindnext64 as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_findclose") => hle_crt_findclose as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_unlink") => hle_crt_unlink as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_byteswap_ulong") => {
            hle_crt_byteswap_ulong as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_byteswap_ushort") => {
            hle_crt_byteswap_ushort as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "mbstowcs_s") => hle_crt_mbstowcs_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "wcstombs_s") => hle_crt_wcstombs_s as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{lock_global_os_ext_for_test, lookup_win64_os_export};

    struct GlobalResetGuard;
    impl Drop for GlobalResetGuard {
        fn drop(&mut self) {
            default_os_ext().cli_batch9_ext.reset();
        }
    }

    #[test]
    fn cli_batch9_exports_classify_and_resolve_all_43_symbols() {
        let pairs = [
            ("kernel32.dll", "FlushProcessWriteBuffers"),
            ("kernel32.dll", "Module32First"),
            ("kernel32.dll", "Module32Next"),
            ("kernel32.dll", "WaitNamedPipeA"),
            ("advapi32.dll", "BuildTrusteeWithSidW"),
            ("advapi32.dll", "GetEffectiveRightsFromAclW"),
            ("iphlpapi.dll", "ConvertLengthToIpv4Mask"),
            ("iphlpapi.dll", "ConvertInterfaceLuidToIndex"),
            ("secur32.dll", "ApplyControlToken"),
            ("secur32.dll", "InitSecurityInterfaceA"),
            ("crypt32.dll", "CertGetIntendedKeyUsage"),
            ("user32.dll", "FindWindowA"),
            ("normaliz.dll", "IdnToAscii"),
            ("normaliz.dll", "IdnToUnicode"),
            ("wldap32.dll", "ber_free"),
            ("wldap32.dll", "ldap_bind_s"),
            ("wldap32.dll", "ldap_err2string"),
            ("wldap32.dll", "ldap_first_attribute"),
            ("wldap32.dll", "ldap_first_entry"),
            ("wldap32.dll", "ldap_get_dn"),
            ("wldap32.dll", "ldap_get_values_len"),
            ("wldap32.dll", "ldap_init"),
            ("wldap32.dll", "ldap_memfree"),
            ("wldap32.dll", "ldap_msgfree"),
            ("wldap32.dll", "ldap_next_attribute"),
            ("wldap32.dll", "ldap_next_entry"),
            ("wldap32.dll", "ldap_search_s"),
            ("wldap32.dll", "ldap_set_option"),
            ("wldap32.dll", "ldap_simple_bind_s"),
            ("wldap32.dll", "ldap_sslinit"),
            ("wldap32.dll", "ldap_unbind_s"),
            ("wldap32.dll", "ldap_value_free_len"),
            ("ucrtbase.dll", "_fsopen"),
            ("ucrtbase.dll", "_sopen_s"),
            ("ucrtbase.dll", "strncpy_s"),
            ("ucrtbase.dll", "_findfirst64i32"),
            ("ucrtbase.dll", "_findnext64i32"),
            ("ucrtbase.dll", "_findclose"),
            ("ucrtbase.dll", "_unlink"),
            ("ucrtbase.dll", "_byteswap_ulong"),
            ("ucrtbase.dll", "_byteswap_ushort"),
            ("ucrtbase.dll", "mbstowcs_s"),
            ("ucrtbase.dll", "wcstombs_s"),
        ];
        assert_eq!(pairs.len(), 43);
        for (dll, sym) in pairs {
            assert!(
                classify_export(dll, sym).is_some(),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn cli_batch9_runtime_helpers_and_punycode_work_cleanly() {
        let _guard = lock_global_os_ext_for_test();
        let _reset = GlobalResetGuard;

        unsafe {
            // 1. kernel32 Module32First/Next + FlushProcessWriteBuffers
            hle_flush_process_write_buffers();
            let mut me = ModuleEntry32A {
                dw_size: size_of::<ModuleEntry32A>() as u32,
                th32_module_id: 0,
                th32_process_id: 0,
                glblcnt_usage: 0,
                proccnt_usage: 0,
                mod_base_addr: ptr::null_mut(),
                mod_base_size: 0,
                h_module: ptr::null_mut(),
                sz_module: [0; 256],
                sz_exe_path: [0; 260],
            };
            assert_eq!(hle_module32_first(1usize as *mut c_void, &raw mut me), 1);
            assert_eq!(hle_module32_next(1usize as *mut c_void, &raw mut me), 0);

            // 2. advapi32 BuildTrusteeWithSidW + GetEffectiveRightsFromAclW
            let mut trustee = TrusteeW {
                p_multiple_trustee: ptr::null_mut(),
                multiple_trustee_operation: 9,
                trustee_form: 9,
                trustee_type: 9,
                ptstr_name: ptr::null_mut(),
            };
            let fake_sid = 0x1234_5678usize as *mut c_void;
            hle_build_trustee_with_sid_w(&raw mut trustee, fake_sid);
            assert_eq!(trustee.trustee_form, 0);
            assert_eq!(trustee.ptstr_name, fake_sid);
            let mut rights = 0u32;
            assert_eq!(
                hle_get_effective_rights_from_acl_w(
                    ptr::null_mut(),
                    (&raw mut trustee).cast(),
                    &raw mut rights
                ),
                ERROR_SUCCESS
            );
            assert_ne!(rights, 0);

            // 3. iphlpapi ConvertLengthToIpv4Mask + ConvertInterfaceLuidToIndex
            let mut mask = 0u32;
            assert_eq!(hle_convert_length_to_ipv4_mask(24, &raw mut mask), 0);
            assert_eq!(mask, 0xFFFF_FF00u32.to_be());
            assert_eq!(
                hle_convert_length_to_ipv4_mask(33, &raw mut mask),
                ERROR_INVALID_PARAMETER
            );
            let luid = 1u64;
            let mut if_idx = 0u32;
            assert_eq!(
                hle_convert_interface_luid_to_index(&raw const luid, &raw mut if_idx),
                0
            );
            assert_eq!(if_idx, 1);

            // 4. secur32 InitSecurityInterfaceA + ApplyControlToken
            let tbl = hle_init_security_interface_a();
            assert!(!tbl.is_null());
            assert_eq!(hle_apply_control_token(tbl, tbl), SEC_E_OK);

            // 5. normaliz IdnToAscii / IdnToUnicode (ASCII + Punycode RFC 3492)
            let uni: Vec<u16> = "münchen.example".encode_utf16().collect();
            let mut ascii_buf = [0u16; 64];
            let ascii_len = hle_idn_to_ascii(
                0,
                uni.as_ptr(),
                uni.len() as i32,
                ascii_buf.as_mut_ptr(),
                64,
            );
            assert!(ascii_len > 0);
            let ascii_str = String::from_utf16_lossy(&ascii_buf[..ascii_len as usize]);
            assert_eq!(ascii_str, "xn--mnchen-3ya.example");

            let mut back_buf = [0u16; 64];
            let back_len =
                hle_idn_to_unicode(0, ascii_buf.as_ptr(), ascii_len, back_buf.as_mut_ptr(), 64);
            assert!(back_len > 0);
            assert_eq!(
                String::from_utf16_lossy(&back_buf[..back_len as usize]),
                "münchen.example"
            );

            // 6. ucrtbase string/byteswap/conversion helpers
            assert_eq!(hle_crt_byteswap_ushort(0x1234), 0x3412);
            assert_eq!(hle_crt_byteswap_ulong(0x1234_5678), 0x7856_3412);
            let mut dst = [0u8; 8];
            assert_eq!(
                hle_crt_strncpy_s(dst.as_mut_ptr(), 8, c"hello".as_ptr().cast(), usize::MAX),
                0
            );
            assert_eq!(&dst[..6], b"hello\0");

            let mut conv = 0usize;
            let mut wdst = [0u16; 16];
            assert_eq!(
                hle_crt_mbstowcs_s(
                    &raw mut conv,
                    wdst.as_mut_ptr(),
                    16,
                    c"curl".as_ptr().cast(),
                    usize::MAX
                ),
                0
            );
            assert_eq!(conv, 5);
            let mut mdst = [0u8; 16];
            assert_eq!(
                hle_crt_wcstombs_s(&raw mut conv, mdst.as_mut_ptr(), 16, wdst.as_ptr(), 16),
                0
            );
            assert_eq!(&mdst[..5], b"curl\0");

            // 7. VFS-backed _findfirst64i32 / _findnext64i32 / _findclose
            let tmp_dir = std::env::temp_dir().join(format!(
                "al_cli9_find_{}",
                std::time::SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            std::fs::create_dir_all(&tmp_dir).expect("mkdir");
            std::fs::write(tmp_dir.join("a.txt"), b"one").expect("write a");
            std::fs::write(tmp_dir.join("b.txt"), b"two2").expect("write b");

            let vfs = Arc::new(VfsRouter::default());
            vfs.mount_root("T:\\", &tmp_dir).expect("mount");
            default_os_ext().cli_batch9_ext.attach_vfs(vfs);

            let mut fdata = FindData64i32 {
                attrib: 0,
                time_create: 0,
                time_access: 0,
                time_write: 0,
                size: 0,
                name: [0; 260],
            };
            let h = hle_crt_findfirst64i32(c"T:\\*.txt".as_ptr().cast(), &raw mut fdata);
            assert!(h > 0);
            assert_eq!(fdata.size, 3);
            assert_eq!(hle_crt_findnext64i32(h, &raw mut fdata), 0);
            assert_eq!(fdata.size, 4);
            assert_eq!(hle_crt_findnext64i32(h, &raw mut fdata), -1);
            assert_eq!(hle_crt_findclose(h), 0);

            // 8. VFS-backed _wfindfirst64 / _wfindnext64 / _findclose
            assert_eq!(std::mem::size_of::<FindData64W>(), 560);
            let spec_w: Vec<u16> = "T:\\*.txt\0".encode_utf16().collect();
            let mut wdata = FindData64W {
                attrib: 0,
                _pad: 0,
                time_create: 0,
                time_access: 0,
                time_write: 0,
                size: 0,
                name: [0; 260],
            };
            let wh = hle_crt_wfindfirst64(spec_w.as_ptr(), &raw mut wdata);
            assert!(wh > 0);
            assert_eq!(wdata.size, 3);
            let wname_len = wdata.name.iter().position(|&c| c == 0).unwrap_or(0);
            assert_eq!(String::from_utf16_lossy(&wdata.name[..wname_len]), "a.txt");
            assert_eq!(hle_crt_wfindnext64(wh, &raw mut wdata), 0);
            assert_eq!(wdata.size, 4);
            assert_eq!(hle_crt_wfindnext64(wh, &raw mut wdata), -1);
            assert_eq!(hle_crt_findclose(wh), 0);

            let _ = std::fs::remove_dir_all(&tmp_dir);
        }
    }

    #[test]
    fn cli_batch9_wfind32_exports_classify_resolve_and_iterate() {
        let _guard = lock_global_os_ext_for_test();
        let _reset = GlobalResetGuard;

        assert_eq!(std::mem::size_of::<FindData32W>(), 540);
        assert_eq!(std::mem::offset_of!(FindData32W, attrib), 0);
        assert_eq!(std::mem::offset_of!(FindData32W, time_create), 4);
        assert_eq!(std::mem::offset_of!(FindData32W, time_access), 8);
        assert_eq!(std::mem::offset_of!(FindData32W, time_write), 12);
        assert_eq!(std::mem::offset_of!(FindData32W, size), 16);
        assert_eq!(std::mem::offset_of!(FindData32W, name), 20);

        for (dll, sym) in [
            ("msvcrt.dll", "_wfindfirst"),
            ("ucrtbase.dll", "_wfindfirst"),
            ("msvcrt.dll", "_wfindnext"),
            ("ucrtbase.dll", "_wfindnext"),
        ] {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "al_cli9_wfind32_{}",
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let sub_dir = tmp_dir.join("sub");
        std::fs::create_dir_all(&sub_dir).expect("mkdir");
        std::fs::write(tmp_dir.join("alpha.cfg"), b"abc").expect("write alpha");
        std::fs::write(tmp_dir.join("caf\u{00E9}.cfg"), b"123456").expect("write cafe");
        std::fs::write(tmp_dir.join("other.log"), b"ignored").expect("write other");

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("W:\\", &tmp_dir).expect("mount");
        default_os_ext().cli_batch9_ext.attach_vfs(vfs);

        let mut data = FindData32W {
            attrib: 0,
            time_create: 0,
            time_access: 0,
            time_write: 0,
            size: 0,
            name: [0; 260],
        };
        let decode_name = |d: &FindData32W| -> String {
            let len = d.name.iter().position(|&c| c == 0).unwrap_or(d.name.len());
            String::from_utf16_lossy(&d.name[..len])
        };

        unsafe {
            assert_eq!(hle_crt_wfindfirst(ptr::null(), &raw mut data), -1);
            let spec_all: Vec<u16> = "W:\\*.cfg\0".encode_utf16().collect();
            assert_eq!(hle_crt_wfindfirst(spec_all.as_ptr(), ptr::null_mut()), -1);

            let spec_none: Vec<u16> = "W:\\*.missing\0".encode_utf16().collect();
            assert_eq!(hle_crt_wfindfirst(spec_none.as_ptr(), &raw mut data), -1);

            let h = hle_crt_wfindfirst(spec_all.as_ptr(), &raw mut data);
            assert!(h > 0);
            assert_eq!(data.attrib, FILE_ATTRIBUTE_NORMAL);
            assert_eq!(data.size, 3);
            assert!(data.time_write > 0);
            assert_eq!(decode_name(&data), "alpha.cfg");

            assert_eq!(hle_crt_wfindnext(h, &raw mut data), 0);
            assert_eq!(data.attrib, FILE_ATTRIBUTE_NORMAL);
            assert_eq!(data.size, 6);
            assert_eq!(decode_name(&data), "caf\u{00E9}.cfg");

            assert_eq!(hle_crt_wfindnext(h, &raw mut data), -1);
            assert_eq!(hle_crt_wfindnext(h, ptr::null_mut()), -1);
            assert_eq!(hle_crt_wfindnext(-1, &raw mut data), -1);
            assert_eq!(hle_crt_findclose(h), 0);
            assert_eq!(hle_crt_findclose(h), -1);

            let spec_sub: Vec<u16> = "W:\\sub\0".encode_utf16().collect();
            let hs = hle_crt_wfindfirst(spec_sub.as_ptr(), &raw mut data);
            assert!(hs > 0);
            assert_eq!(data.attrib, FILE_ATTRIBUTE_DIRECTORY);
            assert_eq!(decode_name(&data), "sub");
            assert_eq!(hle_crt_findclose(hs), 0);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
