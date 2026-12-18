//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch11_ext`):
//! closes missing Win64 exports for `jj.exe`, `dprint.exe`, `atuin.exe`,
//! `eza.exe`, and `tree-sitter.exe` (alongside `zola.exe`, `zoxide.exe`,
//! `hexyl.exe`, `grex.exe`, `typos.exe`, `sd.exe`, `mlr.exe`, and
//! `ast-grep.exe`) across `kernel32`, `pdh`, `shlwapi`, `ws2_32`, `ntdll`,
//! `msvcrt`, and `ucrtbase`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! environment leaks, and zero GPU dependencies.

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_INVALIDARG,
};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const PDH_DLL: &str = "pdh.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const PDH_INVALID_ARGUMENT: i32 = 0xC000_0BBDu32 as i32;
const PDH_MORE_DATA: i32 = 0x8000_07D2u32 as i32;
const HRESULT_NO_ASSOCIATION: i32 = 0x8007_0483u32 as i32;
const AF_UNSPEC: i32 = 0;
const AF_INET: i32 = 2;
const AF_INET6: i32 = 23;
const SOCKET_ERROR: i32 = -1;
const WSAEFAULT: u32 = 10_014;
const WSAEINVAL: u32 = 10_022;
const MAX_WCSCAT_UNITS: usize = 65_536;

macro_rules! cli11_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch11_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch11_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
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

/// Win32 `SMALL_RECT` (`wincon.h`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmallRect {
    pub left: i16,
    pub top: i16,
    pub right: i16,
    pub bottom: i16,
}

const _: () = assert!(size_of::<SmallRect>() == 8);

/// Win32 `CHAR_INFO` (`wincon.h`, 4 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharInfo {
    pub unicode_char: u16,
    pub attributes: u16,
}

const _: () = assert!(size_of::<CharInfo>() == 4);

/// Thread-safe sandboxed state for `cli_batch11_ext` Win64 HLE exports.
#[derive(Debug)]
pub struct CliBatch11State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for CliBatch11State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch11State {
    /// Creates an isolated `CliBatch11State`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
        }
    }

    /// Resets per-execution state.
    pub fn reset(&self) {
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
    }

    /// Attaches a `FlightRecorder` for HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Installs or clears the runtime `SetLastError` hook.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime hooks.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(setter) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(err);
        }
    }

    /// Returns the fallback last error recorded when no runtime hook is attached.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }
}

fn clamp_console_region(
    dw_buffer_size: u32,
    dw_buffer_coord: u32,
    region: &mut SmallRect,
) -> Option<(usize, usize, usize, usize)> {
    let buf_cols = (dw_buffer_size & 0xFFFF) as u16 as i16;
    let buf_rows = ((dw_buffer_size >> 16) & 0xFFFF) as u16 as i16;
    let coord_x = (dw_buffer_coord & 0xFFFF) as u16 as i16;
    let coord_y = ((dw_buffer_coord >> 16) & 0xFFFF) as u16 as i16;
    if buf_cols <= 0 || buf_rows <= 0 || coord_x < 0 || coord_y < 0 {
        return None;
    }
    let max_cols = buf_cols.saturating_sub(coord_x);
    let max_rows = buf_rows.saturating_sub(coord_y);
    if max_cols <= 0 || max_rows <= 0 {
        return None;
    }
    if region.right >= region.left {
        let req_w = region.right.saturating_sub(region.left).saturating_add(1);
        if req_w > max_cols {
            region.right = region.left.saturating_add(max_cols).saturating_sub(1);
        }
    }
    if region.bottom >= region.top {
        let req_h = region.bottom.saturating_sub(region.top).saturating_add(1);
        if req_h > max_rows {
            region.bottom = region.top.saturating_add(max_rows).saturating_sub(1);
        }
    }
    let copy_w = if region.right >= region.left {
        usize::try_from(region.right.saturating_sub(region.left).saturating_add(1)).unwrap_or(0)
    } else {
        0
    };
    let copy_h = if region.bottom >= region.top {
        usize::try_from(region.bottom.saturating_sub(region.top).saturating_add(1)).unwrap_or(0)
    } else {
        0
    };
    Some((
        buf_cols as usize,
        coord_x as usize,
        coord_y as usize,
        copy_w.saturating_mul(copy_h),
    ))
}

// ---- 1. kernel32.dll Console Output/Input Exports ----

cli11_abi_fn!(pub hle_read_console_output_w(
    h_console_output: *mut c_void,
    lp_buffer: *mut CharInfo,
    dw_buffer_size: u32,
    dw_buffer_coord: u32,
    lp_read_region: *mut SmallRect,
) -> i32 {
    let st = &default_os_ext().cli_batch11_ext;
    st.record_call(KERNEL32_DLL, "ReadConsoleOutputW", HleCallDisposition::Handled);
    if !default_os_ext()
        .godot_kernel32_batch6
        .is_valid_console_output_handle(h_console_output)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) || !is_valid_guest_mut_ptr(lp_read_region) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_read_region` passed `is_valid_guest_mut_ptr`.
    let mut region = unsafe { ptr::read_unaligned(lp_read_region) };
    let Some((buf_cols, coord_x, coord_y, _total_cells)) =
        clamp_console_region(dw_buffer_size, dw_buffer_coord, &mut region)
    else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let copy_w = if region.right >= region.left {
        usize::try_from(region.right - region.left + 1).unwrap_or(0)
    } else {
        0
    };
    let copy_h = if region.bottom >= region.top {
        usize::try_from(region.bottom - region.top + 1).unwrap_or(0)
    } else {
        0
    };
    let blank = CharInfo {
        unicode_char: 0x0020,
        attributes: 0x0007,
    };
    for r in 0..copy_h {
        let row_base = (coord_y + r) * buf_cols + coord_x;
        for c in 0..copy_w {
            // SAFETY: `lp_buffer` covers `buf_cols * buf_rows` `CharInfo` entries per Win32 contract.
            unsafe { ptr::write_unaligned(lp_buffer.add(row_base + c), blank) };
        }
    }
    // SAFETY: `lp_read_region` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(lp_read_region, region) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli11_abi_fn!(pub hle_write_console_output_w(
    h_console_output: *mut c_void,
    lp_buffer: *const CharInfo,
    dw_buffer_size: u32,
    dw_buffer_coord: u32,
    lp_write_region: *mut SmallRect,
) -> i32 {
    let st = &default_os_ext().cli_batch11_ext;
    st.record_call(KERNEL32_DLL, "WriteConsoleOutputW", HleCallDisposition::Handled);
    if !default_os_ext()
        .godot_kernel32_batch6
        .is_valid_console_output_handle(h_console_output)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(lp_buffer) || !is_valid_guest_mut_ptr(lp_write_region) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_write_region` passed `is_valid_guest_mut_ptr`.
    let mut region = unsafe { ptr::read_unaligned(lp_write_region) };
    if clamp_console_region(dw_buffer_size, dw_buffer_coord, &mut region).is_none() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_write_region` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(lp_write_region, region) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli11_abi_fn!(pub hle_read_console_input_a(
    h_console_input: *mut c_void,
    lp_buffer: *mut c_void,
    n_length: u32,
    lp_number_of_events_read: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch11_ext;
    st.record_call(KERNEL32_DLL, "ReadConsoleInputA", HleCallDisposition::Handled);
    if !default_os_ext()
        .godot_kernel32_batch6
        .is_valid_console_input_handle(h_console_input)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_number_of_events_read)
        || (n_length > 0 && !is_valid_guest_mut_ptr(lp_buffer))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller supplies `n_length` `INPUT_RECORD` slots and a writable `u32` count.
    unsafe {
        let count = default_os_ext()
            .cli_batch6_ext
            .copy_console_input(lp_buffer.cast(), n_length, true);
        ptr::write_unaligned(lp_number_of_events_read, count);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. pdh.dll Exports ----

cli11_abi_fn!(pub hle_pdh_enum_objects_a(
    _sz_data_source: *const u8,
    _sz_machine_name: *const u8,
    msz_object_list: *mut u8,
    pcch_buffer_size: *mut u32,
    _dw_detail_level: u32,
    _b_refresh: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch11_ext;
    st.record_call(PDH_DLL, "PdhEnumObjectsA", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(pcch_buffer_size) {
        return PDH_INVALID_ARGUMENT;
    }
    // SAFETY: `pcch_buffer_size` passed `is_valid_guest_mut_ptr`.
    let cap = unsafe { ptr::read_unaligned(pcch_buffer_size) };
    if msz_object_list.is_null() || cap < 2 {
        // SAFETY: `pcch_buffer_size` passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(pcch_buffer_size, 2) };
        return PDH_MORE_DATA;
    }
    if !is_valid_guest_mut_ptr(msz_object_list) {
        return PDH_INVALID_ARGUMENT;
    }
    // SAFETY: Caller guarantees `msz_object_list` holds at least `cap >= 2` bytes.
    unsafe {
        ptr::write_unaligned(msz_object_list, 0);
        ptr::write_unaligned(msz_object_list.add(1), 0);
        ptr::write_unaligned(pcch_buffer_size, 2);
    }
    0
});

// ---- 3. ws2_32.dll Exports ----

fn parse_ipv4_str(s: &str) -> Option<[u8; 4]> {
    let mut octets = [0u8; 4];
    let mut count = 0usize;
    for part in s.split('.') {
        if count >= 4
            || part.is_empty()
            || part.len() > 3
            || !part.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        if part.len() > 1 && part.starts_with('0') {
            return None;
        }
        octets[count] = part.parse::<u8>().ok()?;
        count += 1;
    }
    if count == 4 {
        Some(octets)
    } else {
        None
    }
}

fn parse_ipv4_with_optional_port(s: &str) -> Option<([u8; 4], u16)> {
    if let Some((ip_part, port_part)) = s.rsplit_once(':') {
        let ip = parse_ipv4_str(ip_part)?;
        let port = port_part.parse::<u16>().ok()?;
        Some((ip, port))
    } else {
        let ip = parse_ipv4_str(s)?;
        Some((ip, 0))
    }
}

fn parse_ipv6_groups(s: &str) -> Option<[u8; 16]> {
    if s.is_empty() {
        return None;
    }
    let mut head = Vec::new();
    let mut tail = Vec::new();
    let has_double = if let Some((left, right)) = s.split_once("::") {
        if right.contains("::") {
            return None;
        }
        if !left.is_empty() {
            for part in left.split(':') {
                head.push(parse_hex_u16(part)?);
            }
        }
        if !right.is_empty() {
            let parts: Vec<&str> = right.split(':').collect();
            for (idx, part) in parts.iter().enumerate() {
                if idx + 1 == parts.len() && part.contains('.') {
                    let v4 = parse_ipv4_str(part)?;
                    tail.push(u16::from_be_bytes([v4[0], v4[1]]));
                    tail.push(u16::from_be_bytes([v4[2], v4[3]]));
                } else {
                    tail.push(parse_hex_u16(part)?);
                }
            }
        }
        true
    } else {
        let parts: Vec<&str> = s.split(':').collect();
        for (idx, part) in parts.iter().enumerate() {
            if idx + 1 == parts.len() && part.contains('.') {
                let v4 = parse_ipv4_str(part)?;
                head.push(u16::from_be_bytes([v4[0], v4[1]]));
                head.push(u16::from_be_bytes([v4[2], v4[3]]));
            } else {
                head.push(parse_hex_u16(part)?);
            }
        }
        false
    };

    let total = head.len() + tail.len();
    if has_double {
        if total >= 8 {
            return None;
        }
    } else if total != 8 {
        return None;
    }

    let mut groups = [0u16; 8];
    groups[..head.len()].copy_from_slice(&head);
    let tail_start = 8 - tail.len();
    groups[tail_start..].copy_from_slice(&tail);

    let mut out = [0u8; 16];
    for (i, g) in groups.iter().enumerate() {
        let be = g.to_be_bytes();
        out[i * 2] = be[0];
        out[i * 2 + 1] = be[1];
    }
    Some(out)
}

fn parse_hex_u16(part: &str) -> Option<u16> {
    if part.is_empty() || part.len() > 4 || !part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u16::from_str_radix(part, 16).ok()
}

fn parse_ipv6_with_optional_port_scope(s: &str) -> Option<([u8; 16], u16, u32)> {
    let (addr_and_scope, port) = if let Some(rest) = s.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        let port = if after.is_empty() {
            0
        } else {
            let p_str = after.strip_prefix(':')?;
            p_str.parse::<u16>().ok()?
        };
        (inside, port)
    } else {
        (s, 0)
    };
    let (ip_str, scope_id) = if let Some((ip_part, scope_part)) = addr_and_scope.split_once('%') {
        let scope = scope_part.parse::<u32>().unwrap_or(0);
        (ip_part, scope)
    } else {
        (addr_and_scope, 0)
    };
    let bytes = parse_ipv6_groups(ip_str)?;
    Some((bytes, port, scope_id))
}

cli11_abi_fn!(pub hle_wsa_string_to_address_a(
    address_string: *const u8,
    address_family: i32,
    _lp_protocol_info: *const c_void,
    lp_address: *mut u8,
    lp_address_length: *mut i32,
) -> i32 {
    let st = &default_os_ext().cli_batch11_ext;
    st.record_call(WS2_32_DLL, "WSAStringToAddressA", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(address_string) || !is_valid_guest_mut_ptr(lp_address_length) {
        st.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    }
    let Some(raw) = (unsafe { read_cstr_bounded(address_string, 256) }) else {
        st.set_last_error(WSAEINVAL);
        return SOCKET_ERROR;
    };
    let trimmed = raw.trim();
    // SAFETY: `lp_address_length` passed `is_valid_guest_mut_ptr`.
    let provided_len = unsafe { ptr::read_unaligned(lp_address_length) };

    if address_family == AF_INET || address_family == AF_UNSPEC {
        if let Some((ip, port)) = parse_ipv4_with_optional_port(trimmed) {
            let needed = 16i32;
            // SAFETY: `lp_address_length` passed `is_valid_guest_mut_ptr`.
            unsafe { ptr::write_unaligned(lp_address_length, needed) };
            if !is_valid_guest_mut_ptr(lp_address) || provided_len < needed {
                st.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            let mut sockaddr = [0u8; 16];
            sockaddr[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
            sockaddr[2..4].copy_from_slice(&port.to_be_bytes());
            sockaddr[4..8].copy_from_slice(&ip);
            // SAFETY: `lp_address` is valid and `provided_len >= 16`.
            unsafe { ptr::copy_nonoverlapping(sockaddr.as_ptr(), lp_address, 16) };
            st.set_last_error(ERROR_SUCCESS);
            return 0;
        }
    }

    if address_family == AF_INET6 || address_family == AF_UNSPEC {
        if let Some((ip6, port, scope_id)) = parse_ipv6_with_optional_port_scope(trimmed) {
            let needed = 28i32;
            // SAFETY: `lp_address_length` passed `is_valid_guest_mut_ptr`.
            unsafe { ptr::write_unaligned(lp_address_length, needed) };
            if !is_valid_guest_mut_ptr(lp_address) || provided_len < needed {
                st.set_last_error(WSAEFAULT);
                return SOCKET_ERROR;
            }
            let mut sockaddr6 = [0u8; 28];
            sockaddr6[0..2].copy_from_slice(&(AF_INET6 as u16).to_le_bytes());
            sockaddr6[2..4].copy_from_slice(&port.to_be_bytes());
            sockaddr6[8..24].copy_from_slice(&ip6);
            sockaddr6[24..28].copy_from_slice(&scope_id.to_le_bytes());
            // SAFETY: `lp_address` is valid and `provided_len >= 28`.
            unsafe { ptr::copy_nonoverlapping(sockaddr6.as_ptr(), lp_address, 28) };
            st.set_last_error(ERROR_SUCCESS);
            return 0;
        }
    }

    st.set_last_error(WSAEINVAL);
    SOCKET_ERROR
});

// ---- 4. ntdll.dll Exports ----

cli11_abi_fn!(pub hle_wcscat(dst: *mut u16, src: *const u16) -> *mut u16 {
    default_os_ext()
        .cli_batch11_ext
        .record_call(NTDLL_DLL, "wcscat", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(dst) || !is_valid_guest_ptr(src) {
        return dst;
    }
    let mut dst_len = 0usize;
    while dst_len < MAX_WCSCAT_UNITS {
        // SAFETY: Bounded scan inside guest string buffer `dst`.
        if unsafe { ptr::read_unaligned(dst.add(dst_len)) } == 0 {
            break;
        }
        dst_len += 1;
    }
    let mut i = 0usize;
    while dst_len + i + 1 < MAX_WCSCAT_UNITS {
        // SAFETY: Bounded copy from `src` into `dst + dst_len`.
        let ch = unsafe { ptr::read_unaligned(src.add(i)) };
        unsafe { ptr::write_unaligned(dst.add(dst_len + i), ch) };
        if ch == 0 {
            return dst;
        }
        i += 1;
    }
    // SAFETY: Ensure NUL termination on cap.
    unsafe { ptr::write_unaligned(dst.add(dst_len + i), 0) };
    dst
});

// ---- 5. msvcrt.dll / ucrtbase.dll Exports ----

cli11_abi_fn!(pub hle_lrint(x: f64) -> i32 {
    default_os_ext()
        .cli_batch11_ext
        .record_call(UCRTBASE_DLL, "lrint", HleCallDisposition::Handled);
    if x.is_nan() {
        return i32::MIN;
    }
    let rounded = x.round_ties_even();
    if rounded < f64::from(i32::MIN) || rounded > f64::from(i32::MAX) {
        i32::MIN
    } else {
        rounded as i32
    }
});

cli11_abi_fn!(pub hle_scalbn(x_in: f64, exp_in: i32) -> f64 {
    default_os_ext()
        .cli_batch11_ext
        .record_call(UCRTBASE_DLL, "scalbn", HleCallDisposition::Handled);
    let mut x = x_in;
    let mut exp = exp_in;
    if !x.is_finite() || x == 0.0 || exp == 0 {
        return x;
    }
    while exp > 1023 {
        x *= 2.0_f64.powi(1023);
        exp -= 1023;
        if !x.is_finite() {
            return x;
        }
    }
    while exp < -1022 {
        x *= 2.0_f64.powi(-1022);
        exp += 1022;
        if x == 0.0 {
            return x;
        }
    }
    x * 2.0_f64.powi(exp)
});

cli11_abi_fn!(pub hle_dllonexit(
    func: *mut c_void,
    _pbegin: *mut *mut *mut c_void,
    _pend: *mut *mut *mut c_void,
) -> *mut c_void {
    default_os_ext()
        .cli_batch11_ext
        .record_call(MSVCRT_DLL, "__dllonexit", HleCallDisposition::Handled);
    func
});

cli11_abi_fn!(pub hle_lconv_init() -> i32 {
    default_os_ext()
        .cli_batch11_ext
        .record_call(MSVCRT_DLL, "__lconv_init", HleCallDisposition::Handled);
    0
});

// ---- 6. shlwapi.dll Exports ----

cli11_abi_fn!(pub hle_assoc_query_string_w(
    _flags: u32,
    _str_kind: i32,
    psz_assoc: *const u16,
    _psz_extra: *const u16,
    _psz_out: *mut u16,
    pcch_out: *mut u32,
) -> i32 {
    default_os_ext().cli_batch11_ext.record_call(
        SHLWAPI_DLL,
        "AssocQueryStringW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(psz_assoc) || !is_valid_guest_mut_ptr(pcch_out) {
        return E_INVALIDARG;
    }
    let Some(assoc) = (unsafe { read_wstr_bounded(psz_assoc, 1024) }) else {
        return E_INVALIDARG;
    };
    if assoc.trim().is_empty() {
        return E_INVALIDARG;
    }
    // SAFETY: `pcch_out` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(pcch_out, 0) };
    HRESULT_NO_ASSOCIATION
});

// ---- Dispatch & Classification ----

/// Classifies `cli_batch11_ext` exports for PE64 import inspection.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves `cli_batch11_ext` `extern "win64"` entrypoint addresses.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadConsoleOutputW") => {
            hle_read_console_output_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WriteConsoleOutputW") => {
            hle_write_console_output_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "ReadConsoleInputA") => {
            hle_read_console_input_a as *const () as usize
        }
        (PDH_DLL, "PdhEnumObjectsA") => hle_pdh_enum_objects_a as *const () as usize,
        (SHLWAPI_DLL, "AssocQueryStringW") => hle_assoc_query_string_w as *const () as usize,
        (WS2_32_DLL, "WSAStringToAddressA") => hle_wsa_string_to_address_a as *const () as usize,
        (NTDLL_DLL, "wcscat") => hle_wcscat as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "lrint") => hle_lrint as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "scalbn") => hle_scalbn as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "__dllonexit") => hle_dllonexit as *const () as usize,
        (MSVCRT_DLL | UCRTBASE_DLL, "__lconv_init") => hle_lconv_init as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lock_global_os_ext_for_test;

    #[test]
    fn cli_batch11_all_exports_classify_and_resolve() {
        let exports = [
            (KERNEL32_DLL, "ReadConsoleOutputW"),
            (KERNEL32_DLL, "WriteConsoleOutputW"),
            (KERNEL32_DLL, "ReadConsoleInputA"),
            (PDH_DLL, "PdhEnumObjectsA"),
            (SHLWAPI_DLL, "AssocQueryStringW"),
            (WS2_32_DLL, "WSAStringToAddressA"),
            (NTDLL_DLL, "wcscat"),
            (UCRTBASE_DLL, "lrint"),
            (UCRTBASE_DLL, "scalbn"),
            (MSVCRT_DLL, "__dllonexit"),
            (MSVCRT_DLL, "__lconv_init"),
        ];
        for (dll, sym) in exports {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify_export({dll}, {sym})"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup_export({dll}, {sym})"
            );
        }
    }

    #[test]
    fn cli_batch11_functional_contracts() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch11_ext.reset();
        os.cli_batch6_ext.detach_runtime_hooks();

        unsafe {
            // ReadConsoleOutputW / WriteConsoleOutputW
            let stdout = 0x11usize as *mut c_void;
            let mut cells = [CharInfo {
                unicode_char: 0,
                attributes: 0,
            }; 4];
            let mut region = SmallRect {
                left: 0,
                top: 0,
                right: 1,
                bottom: 1,
            };
            let buf_sz = (2u32) | (2u32 << 16);
            assert_eq!(
                hle_read_console_output_w(stdout, cells.as_mut_ptr(), buf_sz, 0, &mut region),
                1
            );
            assert_eq!(cells[0].unicode_char, 0x0020);
            assert_eq!(cells[3].attributes, 0x0007);
            assert_eq!(
                hle_write_console_output_w(stdout, cells.as_ptr(), buf_sz, 0, &mut region),
                1
            );

            // ReadConsoleInputA with empty queue returns 1 and 0 events
            let stdin = 0x10usize as *mut c_void;
            let mut buf = [0u8; 20];
            let mut read_cnt = 99u32;
            assert_eq!(
                hle_read_console_input_a(stdin, buf.as_mut_ptr().cast(), 1, &mut read_cnt),
                1
            );
            assert_eq!(read_cnt, 0);

            // PdhEnumObjectsA
            let mut sz = 0u32;
            assert_eq!(
                hle_pdh_enum_objects_a(ptr::null(), ptr::null(), ptr::null_mut(), &mut sz, 0, 0),
                PDH_MORE_DATA
            );
            assert_eq!(sz, 2);
            let mut pdh_buf = [0xAAu8; 4];
            assert_eq!(
                hle_pdh_enum_objects_a(
                    ptr::null(),
                    ptr::null(),
                    pdh_buf.as_mut_ptr(),
                    &mut sz,
                    0,
                    0
                ),
                0
            );
            assert_eq!(&pdh_buf[..2], &[0, 0]);

            // WSAStringToAddressA IPv4 & IPv6
            let mut sa = [0u8; 32];
            let mut sa_len = 32i32;
            assert_eq!(
                hle_wsa_string_to_address_a(
                    c"127.0.0.1:8080".as_ptr().cast(),
                    AF_UNSPEC,
                    ptr::null(),
                    sa.as_mut_ptr(),
                    &mut sa_len
                ),
                0
            );
            assert_eq!(sa_len, 16);
            assert_eq!(&sa[0..8], &[2, 0, 0x1F, 0x90, 127, 0, 0, 1]);

            sa_len = 32;
            assert_eq!(
                hle_wsa_string_to_address_a(
                    c"[::1]:443".as_ptr().cast(),
                    AF_INET6,
                    ptr::null(),
                    sa.as_mut_ptr(),
                    &mut sa_len
                ),
                0
            );
            assert_eq!(sa_len, 28);
            assert_eq!(&sa[0..4], &[23, 0, 0x01, 0xBB]);
            assert_eq!(sa[23], 1);

            // wcscat
            let mut wdst = [b'a' as u16, b'b' as u16, 0, 0, 0, 0];
            let wsrc = [b'c' as u16, b'd' as u16, 0];
            assert_eq!(
                hle_wcscat(wdst.as_mut_ptr(), wsrc.as_ptr()),
                wdst.as_mut_ptr()
            );
            assert_eq!(
                wdst[..5],
                [b'a' as u16, b'b' as u16, b'c' as u16, b'd' as u16, 0]
            );

            // lrint, scalbn, __dllonexit, __lconv_init
            assert_eq!(hle_lrint(2.5), 2);
            assert_eq!(hle_lrint(3.5), 4);
            assert!((hle_scalbn(1.5, 3) - 12.0).abs() < 1e-12);
            assert_eq!(hle_scalbn(1.0e300, -2100), 0.0);
            let dummy_fn = 0x1234_5678usize as *mut c_void;
            assert_eq!(
                hle_dllonexit(dummy_fn, ptr::null_mut(), ptr::null_mut()),
                dummy_fn
            );
            assert_eq!(hle_lconv_init(), 0);

            // AssocQueryStringW
            let assoc_w: Vec<u16> = ".rs\0".encode_utf16().collect();
            let mut out_cch = 99u32;
            assert_eq!(
                hle_assoc_query_string_w(
                    0,
                    1,
                    assoc_w.as_ptr(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut out_cch,
                ),
                HRESULT_NO_ASSOCIATION
            );
            assert_eq!(out_cch, 0);
        }

        os.cli_batch11_ext.reset();
    }
}
