//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch12`) closing focused Win32,
//! D3D11 interop, Advapi32/ETW, GDI32, Kernel32, User32, Winsock/MSWSOCK, WLAN, IPHLPAPI,
//! DNSAPI, and HTTPAPI exports surfaced while bringing up unmodified strictly permissive
//! Win64 desktop GUI applications on Linux Wayland for Entry #346.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::ptr;
use std::sync::{LazyLock, Mutex};

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NOT_FOUND: u32 = 1168;
const ERROR_INVALID_SID: u32 = 1337;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const WSAEINVAL: i32 = 10022;
const WSAEFAULT: i32 = 10014;
const WSAEAFNOSUPPORT: i32 = 10047;
const AF_INET: u16 = 2;
const AF_INET6: u16 = 23;
const INVALID_PROCESSTRACE_HANDLE: u64 = u64::MAX;
const SYNTHETIC_HKCU: usize = 0x8000_0001;
const SYNTHETIC_WLAN_HANDLE: usize = 0x5C20_0001;
const ATOM_BASE: u16 = 0xC000;

static ATOM_TABLE: LazyLock<Mutex<AtomTable>> = LazyLock::new(|| Mutex::new(AtomTable::default()));

#[derive(Default)]
struct AtomTable {
    next_atom: u16,
    by_name: BTreeMap<String, u16>,
    by_id: BTreeMap<u16, String>,
}

impl AtomTable {
    fn add(&mut self, name: &str) -> u16 {
        let key = name.to_ascii_lowercase();
        if let Some(&id) = self.by_name.get(&key) {
            return id;
        }
        let mut candidate = ATOM_BASE.wrapping_add(self.next_atom);
        for _ in 0..0x3FFF {
            self.next_atom = (self.next_atom + 1) % 0x3FFF;
            if candidate >= ATOM_BASE && !self.by_id.contains_key(&candidate) {
                self.by_name.insert(key, candidate);
                self.by_id.insert(candidate, name.to_owned());
                return candidate;
            }
            candidate = ATOM_BASE.wrapping_add(self.next_atom);
        }
        0
    }

    fn delete(&mut self, atom: u16) -> bool {
        if let Some(name) = self.by_id.remove(&atom) {
            self.by_name.remove(&name.to_ascii_lowercase());
            true
        } else {
            false
        }
    }
}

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

unsafe fn read_utf16_bounded(p: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller provides a valid guest UTF-16LE NUL-terminated string pointer.
        let u = unsafe { ptr::read_unaligned(p.add(i)) };
        if u == 0 {
            break;
        }
        out.push(u);
    }
    Some(String::from_utf16_lossy(&out))
}

#[cfg(target_arch = "x86_64")]
macro_rules! b12_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b12_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- 1. d3d11.dll!CreateDirect3D11SurfaceFromDXGISurface ----

b12_abi_fn!(pub hle_create_d3d11_surface_from_dxgi_surface(
    dxgi_surface: *mut c_void,
    graphics_surface: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(graphics_surface) {
        return E_INVALIDARG;
    }
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(graphics_surface, ptr::null_mut()) };
    if !is_valid_ptr(dxgi_surface.cast_const()) {
        return E_INVALIDARG;
    }
    E_NOINTERFACE
});

// ---- 2. advapi32.dll!ConvertStringSidToSidW ----

fn parse_sid_bytes(s: &str) -> Option<Vec<u8>> {
    let trimmed = s.trim();
    let canonical = match trimmed.to_ascii_uppercase().as_str() {
        "WD" => "S-1-1-0",
        "SY" => "S-1-5-18",
        "LS" => "S-1-5-19",
        "NS" => "S-1-5-20",
        "AU" => "S-1-5-11",
        "IU" => "S-1-5-4",
        "BA" => "S-1-5-32-544",
        "BU" => "S-1-5-32-545",
        _ => trimmed,
    };
    let rest = canonical
        .strip_prefix("S-")
        .or_else(|| canonical.strip_prefix("s-"))?;
    let mut parts = rest.split('-');
    let rev: u8 = parts.next()?.parse().ok()?;
    let auth_str = parts.next()?;
    let auth_u64: u64 = if let Some(hex) = auth_str
        .strip_prefix("0x")
        .or_else(|| auth_str.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()?
    } else {
        auth_str.parse().ok()?
    };
    if auth_u64 > 0x0000_FFFF_FFFF_FFFF {
        return None;
    }
    let mut sub_auths = Vec::new();
    for p in parts {
        let v: u32 = p.parse().ok()?;
        sub_auths.push(v);
        if sub_auths.len() > 15 {
            return None;
        }
    }
    let mut bytes = Vec::with_capacity(8 + sub_auths.len() * 4);
    bytes.push(rev);
    bytes.push(sub_auths.len() as u8);
    bytes.extend_from_slice(&auth_u64.to_be_bytes()[2..8]);
    for sa in sub_auths {
        bytes.extend_from_slice(&sa.to_le_bytes());
    }
    Some(bytes)
}

b12_abi_fn!(pub hle_convert_string_sid_to_sid_w(
    string_sid: *const u16,
    sid_out: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(sid_out) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(sid_out, ptr::null_mut()) };
    let Some(s) = (unsafe { read_utf16_bounded(string_sid, 256) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Some(bytes) = parse_sid_bytes(&s) else {
        set_last_error(ERROR_INVALID_SID);
        return 0;
    };
    let buf = super::default_os_ext().com.task_mem_alloc(bytes.len(), None);
    if buf.is_null() {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    // SAFETY: Allocated buffer has length `bytes.len()`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), bytes.len());
        ptr::write_unaligned(sid_out, buf);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 3. advapi32.dll!AddAccessAllowedAce / AddMandatoryAce ----

b12_abi_fn!(pub hle_add_access_allowed_ace(
    p_acl: *mut c_void,
    _dw_ace_revision: u32,
    _access_mask: u32,
    p_sid: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(p_acl) || !is_valid_ptr(p_sid.cast_const()) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

b12_abi_fn!(pub hle_add_mandatory_ace(
    p_acl: *mut c_void,
    _dw_ace_revision: u32,
    _dw_ace_flags: u32,
    _mandatory_policy: u32,
    p_label_sid: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(p_acl) || !is_valid_ptr(p_label_sid.cast_const()) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 4. advapi32.dll!RegOpenCurrentUser / EnumDependentServicesW ----

b12_abi_fn!(pub hle_reg_open_current_user(
    _sam_desired: u32,
    phk_result: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(phk_result, SYNTHETIC_HKCU as *mut c_void) };
    ERROR_SUCCESS as i32
});

b12_abi_fn!(pub hle_enum_dependent_services_w(
    h_service: *mut c_void,
    _dw_service_state: u32,
    _lp_services: *mut c_void,
    _cb_buf_size: u32,
    pcb_bytes_needed: *mut u32,
    lp_services_returned: *mut u32,
) -> i32 {
    if h_service.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(pcb_bytes_needed) || !is_valid_mut_ptr(lp_services_returned) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable output pointers.
    unsafe {
        ptr::write_unaligned(pcb_bytes_needed, 0);
        ptr::write_unaligned(lp_services_returned, 0);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 5. advapi32.dll ETW session APIs (sandboxed, zero host trace access) ----

b12_abi_fn!(pub hle_start_trace_w(
    _trace_handle: *mut u64,
    _instance_name: *const u16,
    _properties: *mut c_void,
) -> u32 {
    ERROR_ACCESS_DENIED
});

b12_abi_fn!(pub hle_control_trace_w(
    _trace_handle: u64,
    _instance_name: *const u16,
    _properties: *mut c_void,
    _control_code: u32,
) -> u32 {
    ERROR_ACCESS_DENIED
});

b12_abi_fn!(pub hle_enable_trace_ex2(
    _trace_handle: u64,
    _provider_id: *const c_void,
    _control_code: u32,
    _level: u8,
    _match_any_keyword: u64,
    _match_all_keyword: u64,
    _timeout: u32,
    _enable_parameters: *const c_void,
) -> u32 {
    ERROR_ACCESS_DENIED
});

b12_abi_fn!(pub hle_open_trace_w(_logfile: *mut c_void) -> u64 {
    set_last_error(ERROR_ACCESS_DENIED);
    INVALID_PROCESSTRACE_HANDLE
});

b12_abi_fn!(pub hle_process_trace(
    _handle_array: *const u64,
    _handle_count: u32,
    _start_time: *const c_void,
    _end_time: *const c_void,
) -> u32 {
    ERROR_INVALID_HANDLE
});

b12_abi_fn!(pub hle_close_trace(_trace_handle: u64) -> u32 {
    ERROR_SUCCESS
});

b12_abi_fn!(pub hle_start_trace_a(
    _trace_handle: *mut u64,
    _instance_name: *const u8,
    _properties: *mut c_void,
) -> u32 {
    ERROR_ACCESS_DENIED
});

b12_abi_fn!(pub hle_control_trace_a(
    _trace_handle: u64,
    _instance_name: *const u8,
    _properties: *mut c_void,
    _control_code: u32,
) -> u32 {
    ERROR_ACCESS_DENIED
});

b12_abi_fn!(pub hle_open_trace_a(_logfile: *mut c_void) -> u64 {
    set_last_error(ERROR_ACCESS_DENIED);
    INVALID_PROCESSTRACE_HANDLE
});

b12_abi_fn!(pub hle_trace_set_information(
    _session_handle: u64,
    _information_class: u32,
    _trace_information: *const c_void,
    _information_length: u32,
) -> u32 {
    ERROR_ACCESS_DENIED
});

b12_abi_fn!(pub hle_enumerate_trace_guids_ex(
    _trace_query_info_class: u32,
    _in_buffer: *const c_void,
    _in_buffer_size: u32,
    _out_buffer: *mut c_void,
    _out_buffer_size: u32,
    return_length: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(return_length) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(return_length, 0) };
    }
    ERROR_ACCESS_DENIED
});

// ---- 5b. kernel32.dll K32 PSAPI driver/process image helpers ----

const ERROR_INVALID_ADDRESS: u32 = 487;

b12_abi_fn!(pub hle_k32_enum_device_drivers(
    _lp_image_base: *mut *mut c_void,
    _cb: u32,
    lpcb_needed: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(lpcb_needed) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Sandboxed: report zero host kernel drivers.
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(lpcb_needed, 0) };
    set_last_error(ERROR_SUCCESS);
    1
});

b12_abi_fn!(pub hle_k32_get_device_driver_base_name_a(
    _image_base: *mut c_void,
    _lp_filename: *mut u8,
    _n_size: u32,
) -> u32 {
    set_last_error(ERROR_INVALID_ADDRESS);
    0
});

b12_abi_fn!(pub hle_k32_get_device_driver_file_name_a(
    _image_base: *mut c_void,
    _lp_filename: *mut u8,
    _n_size: u32,
) -> u32 {
    set_last_error(ERROR_INVALID_ADDRESS);
    0
});

b12_abi_fn!(pub hle_k32_get_process_image_file_name_a(
    h_process: *mut c_void,
    lp_image_file_name: *mut u8,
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
    let bytes = path.as_bytes();
    let max_copy = (n_size as usize).saturating_sub(1);
    let copy_len = bytes.len().min(max_copy);
    // SAFETY: Caller passed a writable buffer of at least `n_size` bytes.
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), lp_image_file_name, copy_len);
        }
        ptr::write_unaligned(lp_image_file_name.add(copy_len), 0);
    }
    if bytes.len() > max_copy {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    copy_len as u32
});

// ---- 6. gdi32.dll!SetViewportOrgEx ----

b12_abi_fn!(pub hle_set_viewport_org_ex(
    hdc: *mut c_void,
    _x: i32,
    _y: i32,
    lp_pt: *mut i32,
) -> i32 {
    if hdc.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !lp_pt.is_null() {
        if !is_valid_mut_ptr(lp_pt) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable POINT (2x i32) pointer.
        unsafe {
            ptr::write_unaligned(lp_pt, 0);
            ptr::write_unaligned(lp_pt.add(1), 0);
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 7. kernel32.dll!GlobalAddAtomW / GlobalDeleteAtom ----

b12_abi_fn!(pub hle_global_add_atom_w(lp_string: *const u16) -> u16 {
    if lp_string.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let addr = lp_string as usize;
    if addr < MIN_VALID_GUEST_PTR {
        // MAKEINTATOM integer atom.
        set_last_error(ERROR_SUCCESS);
        return (addr & 0xFFFF) as u16;
    }
    let Some(s) = (unsafe { read_utf16_bounded(lp_string, 256) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if s.is_empty() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let id = ATOM_TABLE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .add(&s);
    if id == 0 {
        set_last_error(ERROR_NOT_SUPPORTED);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    id
});

b12_abi_fn!(pub hle_global_delete_atom(n_atom: u16) -> u16 {
    if n_atom < ATOM_BASE {
        set_last_error(ERROR_SUCCESS);
        return 0;
    }
    let removed = ATOM_TABLE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .delete(n_atom);
    if removed {
        set_last_error(ERROR_SUCCESS);
        0
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        n_atom
    }
});

// ---- 8. user32.dll!GetKeyNameTextA / PrivateExtractIconsW ----

b12_abi_fn!(pub hle_get_key_name_text_a(
    l_param: i32,
    lp_string: *mut u8,
    cch_size: i32,
) -> i32 {
    if !is_valid_mut_ptr(lp_string) || cch_size <= 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let scan = ((l_param as u32) >> 16) & 0xFF;
    let label = format!("Key {scan}");
    let bytes = label.as_bytes();
    let max_copy = ((cch_size as usize) - 1).min(bytes.len());
    // SAFETY: Validated writable output buffer of at least `cch_size` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), lp_string, max_copy);
        ptr::write_unaligned(lp_string.add(max_copy), 0);
    }
    set_last_error(ERROR_SUCCESS);
    max_copy as i32
});

b12_abi_fn!(pub hle_private_extract_icons_w(
    _sz_file_name: *const u16,
    _n_icon_index: i32,
    _cx_icon: i32,
    _cy_icon: i32,
    phicon: *mut *mut c_void,
    piconid: *mut u32,
    n_icons: u32,
    _flags: u32,
) -> u32 {
    if !phicon.is_null() && is_valid_mut_ptr(phicon) && n_icons > 0 {
        // SAFETY: Caller requests `n_icons` slots; clear first slot safely.
        unsafe { ptr::write_unaligned(phicon, ptr::null_mut()) };
    }
    if !piconid.is_null() && is_valid_mut_ptr(piconid) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(piconid, 0) };
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

// ---- 9. mswsock.dll!AcceptEx / GetAcceptExSockaddrs ----

b12_abi_fn!(pub hle_accept_ex(
    _s_listen_socket: usize,
    _s_accept_socket: usize,
    _lp_output_buffer: *mut c_void,
    _dw_receive_data_length: u32,
    _dw_local_address_length: u32,
    _dw_remote_address_length: u32,
    _lpdw_bytes_received: *mut u32,
    _lp_overlapped: *mut c_void,
) -> i32 {
    set_last_error(WSAEINVAL as u32);
    0
});

b12_abi_fn!(pub hle_get_accept_ex_sockaddrs(
    _lp_output_buffer: *const c_void,
    _dw_receive_data_length: u32,
    _dw_local_address_length: u32,
    _dw_remote_address_length: u32,
    local_sockaddr: *mut *mut c_void,
    local_sockaddr_length: *mut i32,
    remote_sockaddr: *mut *mut c_void,
    remote_sockaddr_length: *mut i32,
) -> () {
    if is_valid_mut_ptr(local_sockaddr) {
        unsafe { ptr::write_unaligned(local_sockaddr, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(local_sockaddr_length) {
        unsafe { ptr::write_unaligned(local_sockaddr_length, 0) };
    }
    if is_valid_mut_ptr(remote_sockaddr) {
        unsafe { ptr::write_unaligned(remote_sockaddr, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(remote_sockaddr_length) {
        unsafe { ptr::write_unaligned(remote_sockaddr_length, 0) };
    }
});

// ---- 10. ws2_32.dll!WSAAddressToStringA / WSAAddressToStringW / WSAStringToAddressW ----

unsafe fn format_wsa_address(
    lpsa_address: *const u8,
    dw_address_length: u32,
) -> Result<String, u32> {
    if dw_address_length < 2 {
        return Err(WSAEINVAL as u32);
    }
    // SAFETY: Checked `dw_address_length >= 2`.
    let family = unsafe { u16::from_ne_bytes([*lpsa_address, *lpsa_address.add(1)]) };
    match family {
        AF_INET if dw_address_length >= 16 => {
            // SAFETY: Validated `dw_address_length >= 16`.
            let port = unsafe { u16::from_be_bytes([*lpsa_address.add(2), *lpsa_address.add(3)]) };
            let ip = unsafe {
                Ipv4Addr::new(
                    *lpsa_address.add(4),
                    *lpsa_address.add(5),
                    *lpsa_address.add(6),
                    *lpsa_address.add(7),
                )
            };
            if port != 0 {
                Ok(format!("{ip}:{port}"))
            } else {
                Ok(ip.to_string())
            }
        }
        AF_INET6 if dw_address_length >= 28 => {
            let port = unsafe { u16::from_be_bytes([*lpsa_address.add(2), *lpsa_address.add(3)]) };
            let mut octets = [0u8; 16];
            // SAFETY: Validated `dw_address_length >= 28`.
            unsafe { ptr::copy_nonoverlapping(lpsa_address.add(8), octets.as_mut_ptr(), 16) };
            let ip = Ipv6Addr::from(octets);
            if port != 0 {
                Ok(format!("[{ip}]:{port}"))
            } else {
                Ok(ip.to_string())
            }
        }
        _ => Err(WSAEAFNOSUPPORT as u32),
    }
}

b12_abi_fn!(pub hle_wsa_address_to_string_a(
    lpsa_address: *const u8,
    dw_address_length: u32,
    _lp_protocol_info: *const c_void,
    lpsz_address_string: *mut u8,
    lpdw_address_string_length: *mut u32,
) -> i32 {
    if !is_valid_ptr(lpsa_address) || !is_valid_mut_ptr(lpdw_address_string_length) {
        set_last_error(WSAEFAULT as u32);
        return -1;
    }
    let formatted = match unsafe { format_wsa_address(lpsa_address, dw_address_length) } {
        Ok(s) => s,
        Err(err) => {
            set_last_error(err);
            return -1;
        }
    };
    let bytes = formatted.as_bytes();
    let needed = bytes.len() + 1;
    // SAFETY: Validated writable length pointer.
    let cap = unsafe { ptr::read_unaligned(lpdw_address_string_length) } as usize;
    unsafe { ptr::write_unaligned(lpdw_address_string_length, needed as u32) };
    if lpsz_address_string.is_null() || cap < needed {
        set_last_error(WSAEFAULT as u32);
        return -1;
    }
    if !is_valid_mut_ptr(lpsz_address_string) {
        set_last_error(WSAEFAULT as u32);
        return -1;
    }
    // SAFETY: Validated writable buffer with capacity >= `needed`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), lpsz_address_string, bytes.len());
        *lpsz_address_string.add(bytes.len()) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    0
});

b12_abi_fn!(pub hle_wsa_address_to_string_w(
    lpsa_address: *const u8,
    dw_address_length: u32,
    _lp_protocol_info: *const c_void,
    lpsz_address_string: *mut u16,
    lpdw_address_string_length: *mut u32,
) -> i32 {
    if !is_valid_ptr(lpsa_address) || !is_valid_mut_ptr(lpdw_address_string_length) {
        set_last_error(WSAEFAULT as u32);
        return -1;
    }
    let formatted = match unsafe { format_wsa_address(lpsa_address, dw_address_length) } {
        Ok(s) => s,
        Err(err) => {
            set_last_error(err);
            return -1;
        }
    };
    let units: Vec<u16> = formatted.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: Validated writable length pointer.
    let cap = unsafe { ptr::read_unaligned(lpdw_address_string_length) } as usize;
    unsafe { ptr::write_unaligned(lpdw_address_string_length, units.len() as u32) };
    if lpsz_address_string.is_null() || cap < units.len() {
        set_last_error(WSAEFAULT as u32);
        return -1;
    }
    if !is_valid_mut_ptr(lpsz_address_string) {
        set_last_error(WSAEFAULT as u32);
        return -1;
    }
    // SAFETY: Validated writable buffer with capacity >= `units.len()`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), lpsz_address_string, units.len()) };
    set_last_error(ERROR_SUCCESS);
    0
});

b12_abi_fn!(pub hle_wsa_string_to_address_w(
    address_string: *const u16,
    address_family: i32,
    _lp_protocol_info: *const c_void,
    lp_address: *mut u8,
    lp_address_length: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(lp_address) || !is_valid_mut_ptr(lp_address_length) {
        set_last_error(WSAEFAULT as u32);
        return -1;
    }
    let Some(s) = (unsafe { read_utf16_bounded(address_string, 128) }) else {
        set_last_error(WSAEINVAL as u32);
        return -1;
    };
    let cap = unsafe { ptr::read_unaligned(lp_address_length) };
    let want_fam = address_family as u16;
    if want_fam == AF_INET || want_fam == 0 {
        let (ip_part, port) = if let Some((h, p)) = s.rsplit_once(':') {
            if let Ok(pv) = p.parse::<u16>() {
                (h, pv)
            } else {
                (s.as_str(), 0)
            }
        } else {
            (s.as_str(), 0)
        };
        if let Ok(ip) = ip_part.parse::<Ipv4Addr>() {
            if cap < 16 {
                unsafe { ptr::write_unaligned(lp_address_length, 16) };
                set_last_error(WSAEFAULT as u32);
                return -1;
            }
            let mut sa = [0u8; 16];
            sa[0..2].copy_from_slice(&AF_INET.to_ne_bytes());
            sa[2..4].copy_from_slice(&port.to_be_bytes());
            sa[4..8].copy_from_slice(&ip.octets());
            unsafe {
                ptr::copy_nonoverlapping(sa.as_ptr(), lp_address, 16);
                ptr::write_unaligned(lp_address_length, 16);
            }
            set_last_error(ERROR_SUCCESS);
            return 0;
        }
    }
    if want_fam == AF_INET6 || want_fam == 0 {
        let (ip_part, port) = if let Some(rest) = s.strip_prefix('[') {
            if let Some((h, p)) = rest.split_once("]:") {
                (h, p.parse::<u16>().unwrap_or(0))
            } else {
                (rest.trim_end_matches(']'), 0)
            }
        } else {
            (s.as_str(), 0)
        };
        if let Ok(ip) = ip_part.parse::<Ipv6Addr>() {
            if cap < 28 {
                unsafe { ptr::write_unaligned(lp_address_length, 28) };
                set_last_error(WSAEFAULT as u32);
                return -1;
            }
            let mut sa = [0u8; 28];
            sa[0..2].copy_from_slice(&AF_INET6.to_ne_bytes());
            sa[2..4].copy_from_slice(&port.to_be_bytes());
            sa[8..24].copy_from_slice(&ip.octets());
            unsafe {
                ptr::copy_nonoverlapping(sa.as_ptr(), lp_address, 28);
                ptr::write_unaligned(lp_address_length, 28);
            }
            set_last_error(ERROR_SUCCESS);
            return 0;
        }
    }
    set_last_error(WSAEINVAL as u32);
    -1
});

// ---- 11. wlanapi.dll (sandboxed zero-Wi-Fi-adapter responses) ----

b12_abi_fn!(pub hle_wlan_open_handle(
    dw_client_version: u32,
    _p_reserved: *mut c_void,
    pdw_negotiated_version: *mut u32,
    ph_client_handle: *mut *mut c_void,
) -> u32 {
    if !is_valid_mut_ptr(pdw_negotiated_version) || !is_valid_mut_ptr(ph_client_handle) {
        return ERROR_INVALID_PARAMETER;
    }
    unsafe {
        ptr::write_unaligned(pdw_negotiated_version, dw_client_version.clamp(1, 2));
        ptr::write_unaligned(ph_client_handle, SYNTHETIC_WLAN_HANDLE as *mut c_void);
    }
    ERROR_SUCCESS
});

b12_abi_fn!(pub hle_wlan_close_handle(h_client_handle: *mut c_void, _p_reserved: *mut c_void) -> u32 {
    if h_client_handle.is_null() {
        return ERROR_INVALID_HANDLE;
    }
    ERROR_SUCCESS
});

b12_abi_fn!(pub hle_wlan_enum_interfaces(
    h_client_handle: *mut c_void,
    _p_reserved: *mut c_void,
    pp_interface_list: *mut *mut c_void,
) -> u32 {
    if h_client_handle.is_null() || !is_valid_mut_ptr(pp_interface_list) {
        return ERROR_INVALID_PARAMETER;
    }
    // WLAN_INTERFACE_INFO_LIST header: dwNumberOfItems (u32), dwIndex (u32).
    let buf = super::default_os_ext().com.task_mem_alloc(8, None);
    if buf.is_null() {
        return ERROR_ACCESS_DENIED;
    }
    unsafe {
        ptr::write_bytes(buf.cast::<u8>(), 0, 8);
        ptr::write_unaligned(pp_interface_list, buf);
    }
    ERROR_SUCCESS
});

b12_abi_fn!(pub hle_wlan_free_memory(p_memory: *mut c_void) -> () {
    if !p_memory.is_null() {
        super::default_os_ext().com.task_mem_free(p_memory, None);
    }
});

b12_abi_fn!(pub hle_wlan_get_available_network_list(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _dw_flags: u32,
    _p_reserved: *mut c_void,
    pp_available_network_list: *mut *mut c_void,
) -> u32 {
    if is_valid_mut_ptr(pp_available_network_list) {
        unsafe { ptr::write_unaligned(pp_available_network_list, ptr::null_mut()) };
    }
    ERROR_NOT_FOUND
});

b12_abi_fn!(pub hle_wlan_get_network_bss_list(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _p_dot11_ssid: *const c_void,
    _dot11_bss_type: u32,
    _b_security_enabled: i32,
    _p_reserved: *mut c_void,
    pp_wlan_bss_list: *mut *mut c_void,
) -> u32 {
    if is_valid_mut_ptr(pp_wlan_bss_list) {
        unsafe { ptr::write_unaligned(pp_wlan_bss_list, ptr::null_mut()) };
    }
    ERROR_NOT_FOUND
});

b12_abi_fn!(pub hle_wlan_query_interface(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _op_code: u32,
    _p_reserved: *mut c_void,
    pdw_data_size: *mut u32,
    pp_data: *mut *mut c_void,
    _p_wlan_opcode_value_type: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(pdw_data_size) {
        unsafe { ptr::write_unaligned(pdw_data_size, 0) };
    }
    if is_valid_mut_ptr(pp_data) {
        unsafe { ptr::write_unaligned(pp_data, ptr::null_mut()) };
    }
    ERROR_NOT_SUPPORTED
});

b12_abi_fn!(pub hle_wlan_scan(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _p_dot11_ssid: *const c_void,
    _p_ie_data: *const c_void,
    _p_reserved: *mut c_void,
) -> u32 {
    ERROR_NOT_SUPPORTED
});

// ---- 12. iphlpapi.dll!GetIpNetTable2 / SetTcpEntry ----

b12_abi_fn!(pub hle_get_ip_net_table2(
    _family: u16,
    table: *mut *mut c_void,
) -> u32 {
    if !is_valid_mut_ptr(table) {
        return ERROR_INVALID_PARAMETER;
    }
    // MIB_IPNET_TABLE2 header: NumEntries (u32) + padding (u32).
    let buf = super::default_os_ext().com.task_mem_alloc(8, None);
    if buf.is_null() {
        return ERROR_ACCESS_DENIED;
    }
    unsafe {
        ptr::write_bytes(buf.cast::<u8>(), 0, 8);
        ptr::write_unaligned(table, buf);
    }
    ERROR_SUCCESS
});

b12_abi_fn!(pub hle_set_tcp_entry(_p_tcp_row: *const c_void) -> u32 {
    ERROR_ACCESS_DENIED
});

// ---- 13. dnsapi.dll!DnsGetCacheDataTable ----

b12_abi_fn!(pub hle_dns_get_cache_data_table(pp_entry: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(pp_entry) {
        unsafe { ptr::write_unaligned(pp_entry, ptr::null_mut()) };
    }
    0
});

// ---- 14. httpapi.dll!HttpInitialize / HttpQueryServiceConfiguration / HttpTerminate ----

b12_abi_fn!(pub hle_http_initialize(
    _version: u32,
    _flags: u32,
    _p_reserved: *mut c_void,
) -> u32 {
    ERROR_SUCCESS
});

b12_abi_fn!(pub hle_http_query_service_configuration(
    _service_handle: *mut c_void,
    _config_id: u32,
    _p_input_config_info: *const c_void,
    _input_config_info_length: u32,
    _p_output_config_info: *mut c_void,
    _output_config_info_length: u32,
    p_return_length: *mut u32,
    _p_overlapped: *mut c_void,
) -> u32 {
    if is_valid_mut_ptr(p_return_length) {
        unsafe { ptr::write_unaligned(p_return_length, 0) };
    }
    ERROR_FILE_NOT_FOUND
});

b12_abi_fn!(pub hle_http_terminate(_flags: u32, _p_reserved: *mut c_void) -> u32 {
    ERROR_SUCCESS
});

// ---- 15. coremessaging.dll!CreateDispatcherQueueController ----

b12_abi_fn!(pub hle_create_dispatcher_queue_controller(
    _options: *const c_void,
    dispatcher_queue_controller: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(dispatcher_queue_controller) {
        return E_INVALIDARG;
    }
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(dispatcher_queue_controller, ptr::null_mut()) };
    E_NOINTERFACE
});

// ---- 16. kernel32.dll!IsProcessCritical ----

b12_abi_fn!(pub hle_is_process_critical(
    h_process: *mut c_void,
    critical: *mut i32,
) -> i32 {
    if h_process.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_mut_ptr(critical) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(critical, 0) };
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 17. winmm.dll!waveOutPause / waveOutRestart / waveOutMessage ----

b12_abi_fn!(pub hle_wave_out_pause(hwo: *mut c_void) -> u32 {
    if hwo.is_null() {
        return 5; // MMSYSERR_INVALHANDLE
    }
    0 // MMSYSERR_NOERROR
});

b12_abi_fn!(pub hle_wave_out_restart(hwo: *mut c_void) -> u32 {
    if hwo.is_null() {
        return 5; // MMSYSERR_INVALHANDLE
    }
    0 // MMSYSERR_NOERROR
});

b12_abi_fn!(pub hle_wave_out_message(
    _hwo: *mut c_void,
    _u_msg: u32,
    _dw1: usize,
    _dw2: usize,
) -> u32 {
    8 // MMSYSERR_NOTSUPPORTED
});

// ---- 18. tdh.dll!TdhGetEventInformation / TdhGetProperty / TdhGetPropertySize ----

b12_abi_fn!(pub hle_tdh_get_event_information(
    _event: *const c_void,
    _tdh_context_count: u32,
    _tdh_context: *const c_void,
    _buffer: *mut c_void,
    buffer_size: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(buffer_size) {
        unsafe { ptr::write_unaligned(buffer_size, 0) };
    }
    ERROR_NOT_FOUND
});

b12_abi_fn!(pub hle_tdh_get_property_size(
    _event: *const c_void,
    _tdh_context_count: u32,
    _tdh_context: *const c_void,
    _property_data_count: u32,
    _property_data: *const c_void,
    property_size: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(property_size) {
        unsafe { ptr::write_unaligned(property_size, 0) };
    }
    ERROR_NOT_FOUND
});

b12_abi_fn!(pub hle_tdh_get_property(
    _event: *const c_void,
    _tdh_context_count: u32,
    _tdh_context: *const c_void,
    _property_data_count: u32,
    _property_data: *const c_void,
    _buffer_size: u32,
    _buffer: *mut u8,
) -> u32 {
    ERROR_NOT_FOUND
});

// ---- 19. user32.dll!ModifyMenuW ----

b12_abi_fn!(pub hle_modify_menu_w(
    h_menu: *mut c_void,
    _u_position: u32,
    _u_flags: u32,
    _u_id_new_item: usize,
    _lp_new_item: *const u16,
) -> i32 {
    if h_menu.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- 20. d2d1.dll!D2D1CreateDevice ----

b12_abi_fn!(pub hle_d2d1_create_device(
    dxgi_device: *mut c_void,
    _creation_properties: *const c_void,
    d2d_device: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(d2d_device) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(d2d_device, ptr::null_mut()) };
    if !is_valid_ptr(dxgi_device.cast_const()) {
        return E_INVALIDARG;
    }
    E_NOINTERFACE
});

// ---- Optional helper for insufficient buffer checks ----
#[allow(dead_code)]
const _UNUSED_INSUFFICIENT_BUFFER: u32 = ERROR_INSUFFICIENT_BUFFER;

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
        ("d3d11.dll", "CreateDirect3D11SurfaceFromDXGISurface") => {
            hle_create_d3d11_surface_from_dxgi_surface as *const () as usize
        }
        ("advapi32.dll", "ConvertStringSidToSidW") => {
            hle_convert_string_sid_to_sid_w as *const () as usize
        }
        ("advapi32.dll", "AddAccessAllowedAce") => hle_add_access_allowed_ace as *const () as usize,
        ("advapi32.dll", "AddMandatoryAce") => hle_add_mandatory_ace as *const () as usize,
        ("advapi32.dll", "RegOpenCurrentUser") => hle_reg_open_current_user as *const () as usize,
        ("advapi32.dll", "EnumDependentServicesW") => {
            hle_enum_dependent_services_w as *const () as usize
        }
        ("advapi32.dll", "StartTraceW") => hle_start_trace_w as *const () as usize,
        ("advapi32.dll", "ControlTraceW") => hle_control_trace_w as *const () as usize,
        ("advapi32.dll", "EnableTraceEx2") => hle_enable_trace_ex2 as *const () as usize,
        ("advapi32.dll", "OpenTraceW") => hle_open_trace_w as *const () as usize,
        ("advapi32.dll", "ProcessTrace") => hle_process_trace as *const () as usize,
        ("advapi32.dll", "CloseTrace") => hle_close_trace as *const () as usize,
        ("advapi32.dll", "StartTraceA") => hle_start_trace_a as *const () as usize,
        ("advapi32.dll", "ControlTraceA") => hle_control_trace_a as *const () as usize,
        ("advapi32.dll", "OpenTraceA") => hle_open_trace_a as *const () as usize,
        ("advapi32.dll", "TraceSetInformation") => hle_trace_set_information as *const () as usize,
        ("advapi32.dll", "EnumerateTraceGuidsEx") => {
            hle_enumerate_trace_guids_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "K32EnumDeviceDrivers") => {
            hle_k32_enum_device_drivers as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "K32GetDeviceDriverBaseNameA") => {
            hle_k32_get_device_driver_base_name_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "K32GetDeviceDriverFileNameA") => {
            hle_k32_get_device_driver_file_name_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "K32GetProcessImageFileNameA") => {
            hle_k32_get_process_image_file_name_a as *const () as usize
        }
        ("gdi32.dll", "SetViewportOrgEx") => hle_set_viewport_org_ex as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GlobalAddAtomW") => {
            hle_global_add_atom_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GlobalDeleteAtom") => {
            hle_global_delete_atom as *const () as usize
        }
        ("user32.dll", "GetKeyNameTextA") => hle_get_key_name_text_a as *const () as usize,
        ("user32.dll", "PrivateExtractIconsW") => hle_private_extract_icons_w as *const () as usize,
        ("mswsock.dll", "AcceptEx") => hle_accept_ex as *const () as usize,
        ("mswsock.dll", "GetAcceptExSockaddrs") => {
            hle_get_accept_ex_sockaddrs as *const () as usize
        }
        ("ws2_32.dll", "WSAAddressToStringA") => hle_wsa_address_to_string_a as *const () as usize,
        ("ws2_32.dll", "WSAAddressToStringW") => hle_wsa_address_to_string_w as *const () as usize,
        ("ws2_32.dll", "WSAStringToAddressW") => hle_wsa_string_to_address_w as *const () as usize,
        ("wlanapi.dll", "WlanOpenHandle") => hle_wlan_open_handle as *const () as usize,
        ("wlanapi.dll", "WlanCloseHandle") => hle_wlan_close_handle as *const () as usize,
        ("wlanapi.dll", "WlanEnumInterfaces") => hle_wlan_enum_interfaces as *const () as usize,
        ("wlanapi.dll", "WlanFreeMemory") => hle_wlan_free_memory as *const () as usize,
        ("wlanapi.dll", "WlanGetAvailableNetworkList") => {
            hle_wlan_get_available_network_list as *const () as usize
        }
        ("wlanapi.dll", "WlanGetNetworkBssList") => {
            hle_wlan_get_network_bss_list as *const () as usize
        }
        ("wlanapi.dll", "WlanQueryInterface") => hle_wlan_query_interface as *const () as usize,
        ("wlanapi.dll", "WlanScan") => hle_wlan_scan as *const () as usize,
        ("iphlpapi.dll", "GetIpNetTable2") => hle_get_ip_net_table2 as *const () as usize,
        ("iphlpapi.dll", "SetTcpEntry") => hle_set_tcp_entry as *const () as usize,
        ("dnsapi.dll", "DnsGetCacheDataTable") => {
            hle_dns_get_cache_data_table as *const () as usize
        }
        ("httpapi.dll", "HttpInitialize") => hle_http_initialize as *const () as usize,
        ("httpapi.dll", "HttpQueryServiceConfiguration") => {
            hle_http_query_service_configuration as *const () as usize
        }
        ("httpapi.dll", "HttpTerminate") => hle_http_terminate as *const () as usize,
        ("coremessaging.dll", "CreateDispatcherQueueController") => {
            hle_create_dispatcher_queue_controller as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsProcessCritical") => {
            hle_is_process_critical as *const () as usize
        }
        ("winmm.dll", "waveOutPause") => hle_wave_out_pause as *const () as usize,
        ("winmm.dll", "waveOutRestart") => hle_wave_out_restart as *const () as usize,
        ("winmm.dll", "waveOutMessage") => hle_wave_out_message as *const () as usize,
        ("comctl32.dll", "#410") => {
            return super::comctl_comdlg_imm_ext::lookup_export(
                "comctl32.dll",
                "SetWindowSubclass",
            );
        }
        ("comctl32.dll", "#412") => {
            return super::comctl_comdlg_imm_ext::lookup_export(
                "comctl32.dll",
                "RemoveWindowSubclass",
            );
        }
        ("comctl32.dll", "#413") => {
            return super::comctl_comdlg_imm_ext::lookup_export("comctl32.dll", "DefSubclassProc");
        }
        ("tdh.dll", "TdhGetEventInformation") => {
            hle_tdh_get_event_information as *const () as usize
        }
        ("tdh.dll", "TdhGetPropertySize") => hle_tdh_get_property_size as *const () as usize,
        ("tdh.dll", "TdhGetProperty") => hle_tdh_get_property as *const () as usize,
        ("user32.dll", "ModifyMenuW") => hle_modify_menu_w as *const () as usize,
        ("d2d1.dll", "D2D1CreateDevice") => hle_d2d1_create_device as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry346_lookup_covers_all_batch12_exports() {
        let cases = [
            ("d3d11.dll", "CreateDirect3D11SurfaceFromDXGISurface"),
            ("advapi32.dll", "ConvertStringSidToSidW"),
            ("advapi32.dll", "AddAccessAllowedAce"),
            ("advapi32.dll", "AddMandatoryAce"),
            ("advapi32.dll", "RegOpenCurrentUser"),
            ("advapi32.dll", "EnumDependentServicesW"),
            ("advapi32.dll", "StartTraceW"),
            ("advapi32.dll", "ControlTraceW"),
            ("advapi32.dll", "EnableTraceEx2"),
            ("advapi32.dll", "OpenTraceW"),
            ("advapi32.dll", "ProcessTrace"),
            ("advapi32.dll", "CloseTrace"),
            ("gdi32.dll", "SetViewportOrgEx"),
            ("kernel32.dll", "GlobalAddAtomW"),
            ("kernelbase.dll", "GlobalAddAtomW"),
            ("kernel32.dll", "GlobalDeleteAtom"),
            ("user32.dll", "GetKeyNameTextA"),
            ("user32.dll", "PrivateExtractIconsW"),
            ("mswsock.dll", "AcceptEx"),
            ("mswsock.dll", "GetAcceptExSockaddrs"),
            ("ws2_32.dll", "WSAAddressToStringA"),
            ("ws2_32.dll", "WSAAddressToStringW"),
            ("ws2_32.dll", "WSAStringToAddressW"),
            ("wlanapi.dll", "WlanOpenHandle"),
            ("wlanapi.dll", "WlanCloseHandle"),
            ("wlanapi.dll", "WlanEnumInterfaces"),
            ("wlanapi.dll", "WlanFreeMemory"),
            ("wlanapi.dll", "WlanGetAvailableNetworkList"),
            ("wlanapi.dll", "WlanGetNetworkBssList"),
            ("wlanapi.dll", "WlanQueryInterface"),
            ("wlanapi.dll", "WlanScan"),
            ("iphlpapi.dll", "GetIpNetTable2"),
            ("iphlpapi.dll", "SetTcpEntry"),
            ("dnsapi.dll", "DnsGetCacheDataTable"),
            ("httpapi.dll", "HttpInitialize"),
            ("httpapi.dll", "HttpQueryServiceConfiguration"),
            ("httpapi.dll", "HttpTerminate"),
            ("coremessaging.dll", "CreateDispatcherQueueController"),
            ("kernel32.dll", "IsProcessCritical"),
            ("winmm.dll", "waveOutPause"),
            ("winmm.dll", "waveOutRestart"),
            ("winmm.dll", "waveOutMessage"),
            ("comctl32.dll", "#410"),
            ("comctl32.dll", "#412"),
            ("comctl32.dll", "#413"),
            ("tdh.dll", "TdhGetEventInformation"),
            ("tdh.dll", "TdhGetPropertySize"),
            ("tdh.dll", "TdhGetProperty"),
            ("user32.dll", "ModifyMenuW"),
            ("d2d1.dll", "D2D1CreateDevice"),
        ];
        for (dll, sym) in cases {
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup_win64_os_export({dll}, {sym})"
            );
            assert_eq!(
                super::super::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify_win64_os_symbol({dll}, {sym})"
            );
        }
    }

    #[test]
    fn entry346_batch12_exports_behave_safely() {
        unsafe {
            // ConvertStringSidToSidW parses S-1-5-32-544 cleanly.
            let sid_str: Vec<u16> = "S-1-5-32-544\0".encode_utf16().collect();
            let mut sid_ptr = ptr::null_mut();
            assert_eq!(
                hle_convert_string_sid_to_sid_w(sid_str.as_ptr(), &mut sid_ptr),
                1
            );
            assert!(!sid_ptr.is_null());
            let sid_bytes = std::slice::from_raw_parts(sid_ptr.cast::<u8>(), 16);
            assert_eq!(sid_bytes[0], 1); // revision
            assert_eq!(sid_bytes[1], 2); // subauth count
            assert_eq!(sid_bytes[7], 5); // NT Authority
            assert_eq!(u32::from_le_bytes(sid_bytes[8..12].try_into().unwrap()), 32);
            assert_eq!(
                u32::from_le_bytes(sid_bytes[12..16].try_into().unwrap()),
                544
            );
            super::super::default_os_ext()
                .com
                .task_mem_free(sid_ptr, None);

            // GlobalAddAtomW / GlobalDeleteAtom roundtrip.
            let atom_name: Vec<u16> = "Entry346AtomTest\0".encode_utf16().collect();
            let atom = hle_global_add_atom_w(atom_name.as_ptr());
            assert!(atom >= ATOM_BASE);
            assert_eq!(hle_global_add_atom_w(atom_name.as_ptr()), atom);
            assert_eq!(hle_global_delete_atom(atom), 0);

            // WSAStringToAddressW + WSAAddressToStringW IPv4 roundtrip.
            let ip_w: Vec<u16> = "127.0.0.1:8080\0".encode_utf16().collect();
            let mut sa = [0u8; 32];
            let mut sa_len = 32i32;
            assert_eq!(
                hle_wsa_string_to_address_w(
                    ip_w.as_ptr(),
                    AF_INET as i32,
                    ptr::null(),
                    sa.as_mut_ptr(),
                    &mut sa_len
                ),
                0
            );
            assert_eq!(sa_len, 16);
            let mut out_w = [0u16; 64];
            let mut out_len = out_w.len() as u32;
            assert_eq!(
                hle_wsa_address_to_string_w(
                    sa.as_ptr(),
                    sa_len as u32,
                    ptr::null(),
                    out_w.as_mut_ptr(),
                    &mut out_len
                ),
                0
            );
            let rendered = String::from_utf16_lossy(&out_w[..(out_len as usize - 1)]);
            assert_eq!(rendered, "127.0.0.1:8080");
            // WSAAddressToStringA IPv4 + short-buffer sizing contract.
            let mut out_a = [0u8; 64];
            let mut out_a_len = 4u32;
            assert_eq!(
                hle_wsa_address_to_string_a(
                    sa.as_ptr(),
                    sa_len as u32,
                    ptr::null(),
                    out_a.as_mut_ptr(),
                    &mut out_a_len
                ),
                -1
            );
            assert_eq!(out_a_len, 15);
            assert_eq!(
                hle_wsa_address_to_string_a(
                    sa.as_ptr(),
                    sa_len as u32,
                    ptr::null(),
                    out_a.as_mut_ptr(),
                    &mut out_a_len
                ),
                0
            );
            assert_eq!(&out_a[..(out_a_len as usize - 1)], b"127.0.0.1:8080");
            assert_eq!(out_a[out_a_len as usize - 1], 0);

            // WlanOpenHandle / WlanEnumInterfaces / WlanFreeMemory / WlanCloseHandle.
            let mut neg = 0u32;
            let mut h_wlan = ptr::null_mut();
            assert_eq!(
                hle_wlan_open_handle(2, ptr::null_mut(), &mut neg, &mut h_wlan),
                ERROR_SUCCESS
            );
            assert_eq!(neg, 2);
            let mut list_ptr = ptr::null_mut();
            assert_eq!(
                hle_wlan_enum_interfaces(h_wlan, ptr::null_mut(), &mut list_ptr),
                ERROR_SUCCESS
            );
            assert!(!list_ptr.is_null());
            assert_eq!(ptr::read_unaligned(list_ptr.cast::<u32>()), 0);
            hle_wlan_free_memory(list_ptr);
            assert_eq!(
                hle_wlan_close_handle(h_wlan, ptr::null_mut()),
                ERROR_SUCCESS
            );

            // GetIpNetTable2 returns an empty table.
            let mut net_tbl = ptr::null_mut();
            assert_eq!(hle_get_ip_net_table2(AF_INET, &mut net_tbl), ERROR_SUCCESS);
            assert!(!net_tbl.is_null());
            assert_eq!(ptr::read_unaligned(net_tbl.cast::<u32>()), 0);
            super::super::default_os_ext()
                .com
                .task_mem_free(net_tbl, None);

            // ETW stubs deny host tracing safely.
            assert_eq!(
                hle_open_trace_w(ptr::null_mut()),
                INVALID_PROCESSTRACE_HANDLE
            );
            assert_eq!(hle_close_trace(0), ERROR_SUCCESS);
            assert_eq!(
                hle_start_trace_w(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                ERROR_ACCESS_DENIED
            );
        }
    }

    #[test]
    fn entry558_tracy_etw_ansi_and_k32_psapi_exports() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let cases = [
            ("advapi32.dll", "StartTraceA"),
            ("advapi32.dll", "ControlTraceA"),
            ("advapi32.dll", "OpenTraceA"),
            ("advapi32.dll", "TraceSetInformation"),
            ("advapi32.dll", "EnumerateTraceGuidsEx"),
            ("kernel32.dll", "K32EnumDeviceDrivers"),
            ("kernel32.dll", "K32GetDeviceDriverBaseNameA"),
            ("kernel32.dll", "K32GetDeviceDriverFileNameA"),
            ("kernel32.dll", "K32GetProcessImageFileNameA"),
            ("kernelbase.dll", "K32GetProcessImageFileNameA"),
        ];
        for (dll, sym) in cases {
            assert!(lookup_export(dll, sym).is_some(), "missing {dll}!{sym}");
        }

        // SAFETY: All pointers reference valid stack buffers.
        unsafe {
            assert_eq!(
                hle_start_trace_a(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                ERROR_ACCESS_DENIED
            );
            assert_eq!(
                hle_control_trace_a(0, ptr::null(), ptr::null_mut(), 0),
                ERROR_ACCESS_DENIED
            );
            assert_eq!(
                hle_open_trace_a(ptr::null_mut()),
                INVALID_PROCESSTRACE_HANDLE
            );
            assert_eq!(
                hle_trace_set_information(0, 0, ptr::null(), 0),
                ERROR_ACCESS_DENIED
            );
            let mut ret_len: u32 = 99;
            assert_eq!(
                hle_enumerate_trace_guids_ex(0, ptr::null(), 0, ptr::null_mut(), 0, &mut ret_len),
                ERROR_ACCESS_DENIED
            );
            assert_eq!(ret_len, 0);

            assert_eq!(
                hle_k32_enum_device_drivers(ptr::null_mut(), 0, ptr::null_mut()),
                0
            );
            let mut needed: u32 = 123;
            assert_eq!(
                hle_k32_enum_device_drivers(ptr::null_mut(), 0, &mut needed),
                1
            );
            assert_eq!(needed, 0);
            assert_eq!(
                hle_k32_get_device_driver_base_name_a(ptr::null_mut(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                hle_k32_get_device_driver_file_name_a(ptr::null_mut(), ptr::null_mut(), 0),
                0
            );

            assert_eq!(
                hle_k32_get_process_image_file_name_a(ptr::null_mut(), ptr::null_mut(), 0),
                0
            );
            let mut buf = [0u8; 512];
            let written = hle_k32_get_process_image_file_name_a(
                usize::MAX as *mut c_void,
                buf.as_mut_ptr(),
                buf.len() as u32,
            );
            assert!(written > 0);
            assert_eq!(buf[written as usize], 0);
        }
    }
}
