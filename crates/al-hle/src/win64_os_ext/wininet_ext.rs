//! Pure-Rust, strictly offline, sandboxed Win64 ABI HLE exports for `wininet.dll`
//! (`InternetGetConnectedState`, `InternetCheckConnectionA`/`W`, `InternetOpenA`/`W`,
//! `InternetConnectA`/`W`, `HttpOpenRequestA`/`W`, `InternetOpenUrlA`/`W`,
//! `HttpAddRequestHeadersA`/`W`, `HttpSendRequestA`/`W`, `HttpQueryInfoA`/`W`,
//! `InternetQueryDataAvailable`, `InternetReadFile`, `InternetSetOptionA`/`W`,
//! `InternetQueryOptionA`/`W`, `InternetCloseHandle`, `InternetCrackUrlA`/`W`),
//! built from public Windows SDK specs with zero external crates and zero host network access.
// Spec: https://learn.microsoft.com/en-us/windows/win32/wininet/portal

use super::{
    default_os_ext, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS,
};
use crate::tls13::{
    SchannelStepStatus, SchannelTlsBridge, Tls13ClientConfig, Tls13ClientState, Tls13Error,
    Tls13TrustStore, X509VerifyOptions,
};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::io::{BufRead, Cursor, Read, Write};
use std::mem::size_of;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

const WININET_DLL: &str = "wininet.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_GUEST_USER_ADDR: usize = 0x0000_7FFF_FFFF_FFFF;
const HINTERNET_HANDLE_BASE: usize = 0x5749_0001;
const MAX_HINTERNET_HANDLES: usize = 4096;
const MAX_REQUEST_HEADERS: usize = 512;
const MAX_HANDLE_OPTIONS: usize = 256;
const MAX_STRING_UNITS: usize = 16 * 1024;
const MAX_URL_UNITS: usize = 64 * 1024;
const MAX_ACCEPT_TYPES: usize = 64;
const MAX_OPTION_BYTES: u32 = 1024 * 1024;

/// WinINet access type: resolve via registry/preconfig settings (`0`).
pub const INTERNET_OPEN_TYPE_PRECONFIG: u32 = 0;
/// WinINet access type: direct connection without proxy (`1`).
pub const INTERNET_OPEN_TYPE_DIRECT: u32 = 1;
/// WinINet access type: explicit named proxy (`3`).
pub const INTERNET_OPEN_TYPE_PROXY: u32 = 3;
/// WinINet access type: preconfig without autoproxy (`4`).
pub const INTERNET_OPEN_TYPE_PRECONFIG_WITH_NO_AUTOPROXY: u32 = 4;

/// WinINet service type: FTP (`1`).
pub const INTERNET_SERVICE_FTP: u32 = 1;
/// WinINet service type: Gopher (`2`).
pub const INTERNET_SERVICE_GOPHER: u32 = 2;
/// WinINet service type: HTTP (`3`).
pub const INTERNET_SERVICE_HTTP: u32 = 3;

/// `INTERNET_SCHEME_HTTP` (`3` in `wininet.h`).
pub const INTERNET_SCHEME_HTTP: i32 = 3;
/// `INTERNET_SCHEME_HTTPS` (`4` in `wininet.h`).
pub const INTERNET_SCHEME_HTTPS: i32 = 4;

/// Default HTTP port (`80`).
pub const INTERNET_DEFAULT_HTTP_PORT: u16 = 80;
/// Default HTTPS port (`443`).
pub const INTERNET_DEFAULT_HTTPS_PORT: u16 = 443;

/// `ICU_REJECT_USERPWD` flag (`0x00000080`).
pub const ICU_REJECT_USERPWD: u32 = 0x0000_0080;

/// WinINet request flag: use TLS (`0x00800000`).
pub const INTERNET_FLAG_SECURE: u32 = 0x0080_0000;

/// WinINet security flag: ignore certificate revocation errors (`0x00000080`).
pub const SECURITY_FLAG_IGNORE_REVOCATION: u32 = 0x0000_0080;
/// WinINet security flag: ignore unknown/untrusted root CA (`0x00000100`).
pub const SECURITY_FLAG_IGNORE_UNKNOWN_CA: u32 = 0x0000_0100;
/// WinINet security flag: ignore wrong certificate usage (`0x00000200`).
pub const SECURITY_FLAG_IGNORE_CERT_WRONG_USAGE: u32 = 0x0000_0200;
/// WinINet security flag: ignore hostname / CN / SAN mismatch (`0x00001000`).
pub const SECURITY_FLAG_IGNORE_CERT_CN_INVALID: u32 = 0x0000_1000;
/// WinINet security flag: ignore expired or not-yet-valid certificate dates (`0x00002000`).
pub const SECURITY_FLAG_IGNORE_CERT_DATE_INVALID: u32 = 0x0000_2000;

/// WinINet HTTP query IDs (`wininet.h`).
pub const HTTP_QUERY_CONTENT_TYPE: u32 = 1;
pub const HTTP_QUERY_CONTENT_LENGTH: u32 = 5;
pub const HTTP_QUERY_VERSION: u32 = 18;
pub const HTTP_QUERY_STATUS_CODE: u32 = 19;
pub const HTTP_QUERY_STATUS_TEXT: u32 = 20;
pub const HTTP_QUERY_RAW_HEADERS: u32 = 21;
pub const HTTP_QUERY_RAW_HEADERS_CRLF: u32 = 22;
pub const HTTP_QUERY_CUSTOM: u32 = 65535;
/// Return numeric value as little-endian `u32` (`0x20000000`).
pub const HTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;

/// WinINet error: malformed URL (`12005`).
pub const ERROR_INTERNET_INVALID_URL: u32 = 12005;
/// WinINet error: unrecognized URL scheme (`12006`).
pub const ERROR_INTERNET_UNRECOGNIZED_SCHEME: u32 = 12006;
/// WinINet error: invalid option identifier (`12009`).
pub const ERROR_INTERNET_INVALID_OPTION: u32 = 12009;
/// WinINet error: operation invoked on wrong `HINTERNET` handle type (`12018`).
pub const ERROR_INTERNET_INCORRECT_HANDLE_TYPE: u32 = 12018;
/// WinINet error: operation invoked in wrong handle state (`12019`).
pub const ERROR_INTERNET_INCORRECT_HANDLE_STATE: u32 = 12019;
/// WinINet error: offline sandbox cannot connect (`12029`).
pub const ERROR_INTERNET_CANNOT_CONNECT: u32 = 12029;
/// WinINet error: SSL certificate date invalid (`12037`).
pub const ERROR_INTERNET_SEC_CERT_DATE_INVALID: u32 = 12037;
/// WinINet error: SSL certificate CN/hostname invalid (`12038`).
pub const ERROR_INTERNET_SEC_CERT_CN_INVALID: u32 = 12038;
/// WinINet error: SSL certificate authority unknown/untrusted (`12045`).
pub const ERROR_INTERNET_INVALID_CA: u32 = 12045;
/// WinINet error: requested HTTP header not found (`12150`).
pub const ERROR_HTTP_HEADER_NOT_FOUND: u32 = 12150;
/// WinINet error: generic Schannel / TLS channel error (`12157`).
pub const ERROR_INTERNET_SECURITY_CHANNEL_ERROR: u32 = 12157;

/// WinINet option: connect timeout (`2`).
pub const INTERNET_OPTION_CONNECT_TIMEOUT: u32 = 2;
/// WinINet option: send timeout (`5`).
pub const INTERNET_OPTION_SEND_TIMEOUT: u32 = 5;
/// WinINet option: receive timeout (`6`).
pub const INTERNET_OPTION_RECEIVE_TIMEOUT: u32 = 6;
/// WinINet option: security flags (`31`).
pub const INTERNET_OPTION_SECURITY_FLAGS: u32 = 31;
/// WinINet option: settings changed (`39`).
pub const INTERNET_OPTION_SETTINGS_CHANGED: u32 = 39;
/// WinINet option: user agent (`41`).
pub const INTERNET_OPTION_USER_AGENT: u32 = 41;
/// WinINet option: HTTP decoding (`65`).
pub const INTERNET_OPTION_HTTP_DECODING: u32 = 65;

/// C-ABI `URL_COMPONENTSA` layout matching Win64 `wininet.h` (`104` bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct URL_COMPONENTSA {
    pub dw_struct_size: u32,
    pub lpsz_scheme: *mut u8,
    pub dw_scheme_length: u32,
    pub n_scheme: i32,
    pub lpsz_host_name: *mut u8,
    pub dw_host_name_length: u32,
    pub n_port: u16,
    pub lpsz_user_name: *mut u8,
    pub dw_user_name_length: u32,
    pub lpsz_password: *mut u8,
    pub dw_password_length: u32,
    pub lpsz_url_path: *mut u8,
    pub dw_url_path_length: u32,
    pub lpsz_extra_info: *mut u8,
    pub dw_extra_info_length: u32,
}

impl Default for URL_COMPONENTSA {
    fn default() -> Self {
        Self {
            dw_struct_size: size_of::<Self>() as u32,
            lpsz_scheme: ptr::null_mut(),
            dw_scheme_length: 0,
            n_scheme: 0,
            lpsz_host_name: ptr::null_mut(),
            dw_host_name_length: 0,
            n_port: 0,
            lpsz_user_name: ptr::null_mut(),
            dw_user_name_length: 0,
            lpsz_password: ptr::null_mut(),
            dw_password_length: 0,
            lpsz_url_path: ptr::null_mut(),
            dw_url_path_length: 0,
            lpsz_extra_info: ptr::null_mut(),
            dw_extra_info_length: 0,
        }
    }
}

/// C-ABI `URL_COMPONENTSW` layout matching Win64 `wininet.h` (`104` bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct URL_COMPONENTSW {
    pub dw_struct_size: u32,
    pub lpsz_scheme: *mut u16,
    pub dw_scheme_length: u32,
    pub n_scheme: i32,
    pub lpsz_host_name: *mut u16,
    pub dw_host_name_length: u32,
    pub n_port: u16,
    pub lpsz_user_name: *mut u16,
    pub dw_user_name_length: u32,
    pub lpsz_password: *mut u16,
    pub dw_password_length: u32,
    pub lpsz_url_path: *mut u16,
    pub dw_url_path_length: u32,
    pub lpsz_extra_info: *mut u16,
    pub dw_extra_info_length: u32,
}

impl Default for URL_COMPONENTSW {
    fn default() -> Self {
        Self {
            dw_struct_size: size_of::<Self>() as u32,
            lpsz_scheme: ptr::null_mut(),
            dw_scheme_length: 0,
            n_scheme: 0,
            lpsz_host_name: ptr::null_mut(),
            dw_host_name_length: 0,
            n_port: 0,
            lpsz_user_name: ptr::null_mut(),
            dw_user_name_length: 0,
            lpsz_password: ptr::null_mut(),
            dw_password_length: 0,
            lpsz_url_path: ptr::null_mut(),
            dw_url_path_length: 0,
            lpsz_extra_info: ptr::null_mut(),
            dw_extra_info_length: 0,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct SessionHandle {
    user_agent: Option<String>,
    access_type: u32,
    proxy: Option<String>,
    proxy_bypass: Option<String>,
    flags: u32,
    options: BTreeMap<u32, Vec<u8>>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct ConnectHandle {
    session_handle: usize,
    server_name: String,
    server_port: u16,
    user_name: Option<String>,
    service: u32,
    flags: u32,
    context: usize,
    options: BTreeMap<u32, Vec<u8>>,
}

#[derive(Debug, Clone)]
struct HttpResponseData {
    version: String,
    status_code: u32,
    status_text: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    read_pos: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct RequestHandle {
    connect_handle: usize,
    verb: String,
    object_name: String,
    version: String,
    referrer: Option<String>,
    accept_types: Vec<String>,
    flags: u32,
    context: usize,
    headers: Vec<(u32, String)>,
    options: BTreeMap<u32, Vec<u8>>,
    response: Option<HttpResponseData>,
}

#[derive(Debug, Clone)]
enum HandleEntry {
    Session(SessionHandle),
    Connect(ConnectHandle),
    Request(RequestHandle),
}

impl HandleEntry {
    fn options_mut(&mut self) -> &mut BTreeMap<u32, Vec<u8>> {
        match self {
            Self::Session(s) => &mut s.options,
            Self::Connect(c) => &mut c.options,
            Self::Request(r) => &mut r.options,
        }
    }
}

#[derive(Debug)]
struct HandleTable {
    next_handle: usize,
    entries: BTreeMap<usize, HandleEntry>,
}

impl Default for HandleTable {
    fn default() -> Self {
        Self {
            next_handle: HINTERNET_HANDLE_BASE,
            entries: BTreeMap::new(),
        }
    }
}

impl HandleTable {
    fn allocate(&mut self, entry: HandleEntry) -> Option<usize> {
        if self.entries.len() >= MAX_HINTERNET_HANDLES {
            return None;
        }
        let handle = self.next_handle;
        self.next_handle = self.next_handle.checked_add(1)?;
        self.entries.insert(handle, entry);
        Some(handle)
    }

    fn reset(&mut self) {
        self.next_handle = HINTERNET_HANDLE_BASE;
        self.entries.clear();
    }
}

/// Thread-safe, strictly offline-by-default, sandboxed `wininet.dll` HLE state.
///
/// Tracks opaque `HINTERNET` handles (Session, Connect, Request) in memory without touching
/// external hosts or proxy registries. Opt-in loopback TLS 1.3 (`127.0.0.0/8`, `::1`,
/// `localhost`) routes through [`SchannelTlsBridge`] with strict default-deny X.509 checks.
#[derive(Debug)]
pub struct WinInetState {
    handles: Mutex<HandleTable>,
    loopback_tls_policy: RwLock<Option<Tls13TrustStore>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for WinInetState {
    fn default() -> Self {
        Self::new()
    }
}

impl WinInetState {
    /// Creates an isolated, offline `wininet.dll` HLE state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            handles: Mutex::new(HandleTable::default()),
            loopback_tls_policy: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
        }
    }

    /// Explicitly opts in to RFC 8446 TLS 1.3 HTTPS requests strictly on loopback hosts
    /// (`127.0.0.0/8`, `::1`, `localhost`), verified against `trust_store` via
    /// [`SchannelTlsBridge`].
    pub fn enable_loopback_tls(&self, trust_store: Tls13TrustStore) {
        *self
            .loopback_tls_policy
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(trust_store);
    }

    /// Disables loopback TLS 1.3, restoring strict offline rejection of `INTERNET_FLAG_SECURE`.
    pub fn disable_loopback_tls(&self) {
        *self
            .loopback_tls_policy
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn loopback_tls_trust_store(&self) -> Option<Tls13TrustStore> {
        self.loopback_tls_policy
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Attaches an optional [`FlightRecorder`] for Win64 ABI HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped [`FlightRecorder`] / `SetLastError` hooks and resets handles.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.reset();
    }

    /// Clears all open `HINTERNET` handles, disables loopback TLS, and resets error state.
    pub fn reset(&self) {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset();
        *self
            .loopback_tls_policy
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
    }

    /// Returns the number of currently open `HINTERNET` handles.
    #[must_use]
    pub fn open_handle_count(&self) -> usize {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    /// Returns the stored user-agent string for an open Session handle, if any.
    #[must_use]
    pub fn session_user_agent(&self, h_session: usize) -> Option<String> {
        let table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get(&h_session) {
            Some(HandleEntry::Session(sess)) => sess.user_agent.clone(),
            _ => None,
        }
    }

    /// Returns the stored headers for an open Request handle, if valid.
    #[must_use]
    pub fn request_headers(&self, h_request: usize) -> Option<Vec<(u32, String)>> {
        let table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get(&h_request) {
            Some(HandleEntry::Request(req)) => Some(req.headers.clone()),
            _ => None,
        }
    }

    /// Returns the most recent Win32 / WinINet error recorded by this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    fn fail_with<T>(&self, symbol: &str, code: u32, detail: String, ret: T) -> T {
        self.set_last_error(code);
        self.record_call(symbol, detail, code);
        ret
    }

    fn succeed_with<T>(&self, symbol: &str, detail: String, ret: T) -> T {
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(symbol, detail, ERROR_SUCCESS);
        ret
    }

    fn record_call(&self, symbol: &str, detail: String, error: u32) {
        let attached = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = attached.as_deref() {
            rec.record_hle_call(WININET_DLL, symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            fields.insert(
                "error_code".to_owned(),
                TelemetryValue::U64(u64::from(error)),
            );
            rec.emit_event(SubsystemDomain::Hle, "hle.wininet", None, detail, fields);
        }
    }

    /// `InternetGetConnectedState` -> writes `0` to `lpdw_flags` if non-null, returns `0` (offline).
    ///
    /// # Safety
    /// When non-null, `lpdw_flags` must point to a writable `u32`.
    pub unsafe fn get_connected_state(&self, lpdw_flags: *mut u32, _dw_reserved: u32) -> i32 {
        if !lpdw_flags.is_null() {
            if !is_valid_guest_ptr(lpdw_flags) {
                return self.fail_with(
                    "InternetGetConnectedState",
                    ERROR_INVALID_PARAMETER,
                    "InternetGetConnectedState invalid flags pointer".to_owned(),
                    0,
                );
            }
            // SAFETY: Non-null pointer validated by `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpdw_flags, 0) };
        }
        self.succeed_with(
            "InternetGetConnectedState",
            "InternetGetConnectedState() -> FALSE (offline)".to_owned(),
            0,
        )
    }

    /// `InternetCheckConnectionA` -> offline; sets `ERROR_INTERNET_CANNOT_CONNECT` (`12029`), returns `0`.
    ///
    /// # Safety
    /// When non-null, `lpsz_url` must point to a valid NUL-terminated ANSI/UTF-8 string.
    pub unsafe fn check_connection_a(
        &self,
        lpsz_url: *const u8,
        dw_flags: u32,
        dw_reserved: u32,
    ) -> i32 {
        // SAFETY: `check_connection_impl` checks null and `MIN_VALID_GUEST_PTR`.
        unsafe {
            self.check_connection_impl("InternetCheckConnectionA", lpsz_url, dw_flags, dw_reserved)
        }
    }

    /// `InternetCheckConnectionW` -> offline; sets `ERROR_INTERNET_CANNOT_CONNECT` (`12029`), returns `0`.
    ///
    /// # Safety
    /// When non-null, `lpsz_url` must point to a valid NUL-terminated UTF-16LE string.
    pub unsafe fn check_connection_w(
        &self,
        lpsz_url: *const u16,
        dw_flags: u32,
        dw_reserved: u32,
    ) -> i32 {
        // SAFETY: `check_connection_impl` checks null and `MIN_VALID_GUEST_PTR`.
        unsafe {
            self.check_connection_impl("InternetCheckConnectionW", lpsz_url, dw_flags, dw_reserved)
        }
    }

    unsafe fn check_connection_impl<T: CharUnit>(
        &self,
        symbol: &str,
        lpsz_url: *const T,
        _dw_flags: u32,
        _dw_reserved: u32,
    ) -> i32 {
        // SAFETY: Helper validates null and `MIN_VALID_GUEST_PTR`.
        let Ok(url) = (unsafe { read_optional_str(lpsz_url, MAX_URL_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid URL pointer"),
                0,
            );
        };
        let url_desc = url.as_deref().unwrap_or("<none>");
        self.fail_with(
            symbol,
            ERROR_INTERNET_CANNOT_CONNECT,
            format!("{symbol}({url_desc:?}) offline -> ERROR_INTERNET_CANNOT_CONNECT"),
            0,
        )
    }

    /// `InternetOpenA` -> allocates an offline Session `HINTERNET` handle.
    ///
    /// # Safety
    /// Any non-null string pointers must point to valid NUL-terminated ANSI/UTF-8 buffers.
    pub unsafe fn open_a(
        &self,
        lpsz_agent: *const u8,
        dw_access_type: u32,
        lpsz_proxy: *const u8,
        lpsz_proxy_bypass: *const u8,
        dw_flags: u32,
    ) -> usize {
        // SAFETY: `open_impl` checks null and `MIN_VALID_GUEST_PTR` before reading.
        unsafe {
            self.open_impl(
                "InternetOpenA",
                lpsz_agent,
                dw_access_type,
                lpsz_proxy,
                lpsz_proxy_bypass,
                dw_flags,
            )
        }
    }

    /// `InternetOpenW` -> allocates an offline Session `HINTERNET` handle.
    ///
    /// # Safety
    /// Any non-null wide string pointers must point to valid NUL-terminated UTF-16LE buffers.
    pub unsafe fn open_w(
        &self,
        lpsz_agent: *const u16,
        dw_access_type: u32,
        lpsz_proxy: *const u16,
        lpsz_proxy_bypass: *const u16,
        dw_flags: u32,
    ) -> usize {
        // SAFETY: `open_impl` checks null and `MIN_VALID_GUEST_PTR` before reading.
        unsafe {
            self.open_impl(
                "InternetOpenW",
                lpsz_agent,
                dw_access_type,
                lpsz_proxy,
                lpsz_proxy_bypass,
                dw_flags,
            )
        }
    }

    unsafe fn open_impl<T: CharUnit>(
        &self,
        symbol: &str,
        lpsz_agent: *const T,
        dw_access_type: u32,
        lpsz_proxy: *const T,
        lpsz_proxy_bypass: *const T,
        dw_flags: u32,
    ) -> usize {
        // SAFETY: Helpers check null and `MIN_VALID_GUEST_PTR` before reading.
        let Ok(user_agent) = (unsafe { read_optional_str(lpsz_agent, MAX_STRING_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid user-agent pointer"),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR`.
        let Ok(proxy) = (unsafe { read_optional_str(lpsz_proxy, MAX_STRING_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid proxy pointer"),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR`.
        let Ok(proxy_bypass) = (unsafe { read_optional_str(lpsz_proxy_bypass, MAX_STRING_UNITS) })
        else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid proxy-bypass pointer"),
                0,
            );
        };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(handle) = table.allocate(HandleEntry::Session(SessionHandle {
            user_agent: user_agent.clone(),
            access_type: dw_access_type,
            proxy,
            proxy_bypass,
            flags: dw_flags,
            options: BTreeMap::new(),
        })) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol} handle space exhausted"),
                0,
            );
        };
        drop(table);

        let agent_desc = user_agent.as_deref().unwrap_or("<none>");
        self.succeed_with(
            symbol,
            format!("{symbol}(agent={agent_desc:?}, access={dw_access_type}) -> 0x{handle:x}"),
            handle,
        )
    }

    /// `InternetConnectA` -> validates Session handle and server name, allocates a Connect handle.
    ///
    /// # Safety
    /// Non-null string pointers must point to valid NUL-terminated ANSI/UTF-8 strings.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn connect_a(
        &self,
        h_internet: usize,
        lpsz_server_name: *const u8,
        n_server_port: u16,
        lpsz_user_name: *const u8,
        lpsz_password: *const u8,
        dw_service: u32,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        // SAFETY: `connect_impl` validates all pointers before reading.
        unsafe {
            self.connect_impl(
                "InternetConnectA",
                h_internet,
                lpsz_server_name,
                n_server_port,
                lpsz_user_name,
                lpsz_password,
                dw_service,
                dw_flags,
                dw_context,
            )
        }
    }

    /// `InternetConnectW` -> validates Session handle and server name, allocates a Connect handle.
    ///
    /// # Safety
    /// Non-null wide string pointers must point to valid NUL-terminated UTF-16LE strings.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn connect_w(
        &self,
        h_internet: usize,
        lpsz_server_name: *const u16,
        n_server_port: u16,
        lpsz_user_name: *const u16,
        lpsz_password: *const u16,
        dw_service: u32,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        // SAFETY: `connect_impl` validates all pointers before reading.
        unsafe {
            self.connect_impl(
                "InternetConnectW",
                h_internet,
                lpsz_server_name,
                n_server_port,
                lpsz_user_name,
                lpsz_password,
                dw_service,
                dw_flags,
                dw_context,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn connect_impl<T: CharUnit>(
        &self,
        symbol: &str,
        h_internet: usize,
        lpsz_server_name: *const T,
        n_server_port: u16,
        lpsz_user_name: *const T,
        lpsz_password: *const T,
        dw_service: u32,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        if let Some(err) = self.validate_session_handle(h_internet) {
            return self.fail_with(
                symbol,
                err,
                format!("{symbol}(0x{h_internet:x}) -> {err}"),
                0,
            );
        }

        // SAFETY: Helper checks `MIN_VALID_GUEST_PTR` before reading.
        let Some(server_name) = (unsafe { read_required_str(lpsz_server_name, MAX_STRING_UNITS) })
        else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol}(0x{h_internet:x}) invalid server name pointer"),
                0,
            );
        };
        if server_name.is_empty() {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol}(0x{h_internet:x}, empty server) -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }

        // SAFETY: Helpers check null and `MIN_VALID_GUEST_PTR`.
        let Ok(user_name) = (unsafe { read_optional_str(lpsz_user_name, MAX_STRING_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid user-name pointer"),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR`.
        let Ok(_password) = (unsafe { read_optional_str(lpsz_password, MAX_STRING_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid password pointer"),
                0,
            );
        };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(
            table.entries.get(&h_internet),
            Some(HandleEntry::Session(_))
        ) {
            let code = match table.entries.get(&h_internet) {
                Some(_) => ERROR_INTERNET_INCORRECT_HANDLE_TYPE,
                None => ERROR_INVALID_HANDLE,
            };
            return self.fail_with(
                symbol,
                code,
                format!("{symbol}(0x{h_internet:x}) -> {code}"),
                0,
            );
        }
        let Some(handle) = table.allocate(HandleEntry::Connect(ConnectHandle {
            session_handle: h_internet,
            server_name: server_name.clone(),
            server_port: n_server_port,
            user_name,
            service: dw_service,
            flags: dw_flags,
            context: dw_context,
            options: BTreeMap::new(),
        })) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol} handle space exhausted"),
                0,
            );
        };
        drop(table);

        self.succeed_with(
            symbol,
            format!(
                "{symbol}(session=0x{h_internet:x}, server={server_name:?}, port={n_server_port}) -> 0x{handle:x}"
            ),
            handle,
        )
    }

    /// `HttpOpenRequestA` -> validates Connect handle and allocates a Request handle.
    ///
    /// # Safety
    /// Any non-null string / pointer-array parameters must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_request_a(
        &self,
        h_connect: usize,
        lpsz_verb: *const u8,
        lpsz_object_name: *const u8,
        lpsz_version: *const u8,
        lpsz_referrer: *const u8,
        lplpsz_accept_types: *const *const u8,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        // SAFETY: `open_request_impl` checks all pointers before reading.
        unsafe {
            self.open_request_impl(
                "HttpOpenRequestA",
                h_connect,
                lpsz_verb,
                lpsz_object_name,
                lpsz_version,
                lpsz_referrer,
                lplpsz_accept_types,
                dw_flags,
                dw_context,
            )
        }
    }

    /// `HttpOpenRequestW` -> validates Connect handle and allocates a Request handle.
    ///
    /// # Safety
    /// Any non-null wide string / pointer-array parameters must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_request_w(
        &self,
        h_connect: usize,
        lpsz_verb: *const u16,
        lpsz_object_name: *const u16,
        lpsz_version: *const u16,
        lpsz_referrer: *const u16,
        lplpsz_accept_types: *const *const u16,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        // SAFETY: `open_request_impl` checks all pointers before reading.
        unsafe {
            self.open_request_impl(
                "HttpOpenRequestW",
                h_connect,
                lpsz_verb,
                lpsz_object_name,
                lpsz_version,
                lpsz_referrer,
                lplpsz_accept_types,
                dw_flags,
                dw_context,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn open_request_impl<T: CharUnit>(
        &self,
        symbol: &str,
        h_connect: usize,
        lpsz_verb: *const T,
        lpsz_object_name: *const T,
        lpsz_version: *const T,
        lpsz_referrer: *const T,
        lplpsz_accept_types: *const *const T,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        if h_connect == 0 {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol}(NULL) -> ERROR_INVALID_HANDLE"),
                0,
            );
        }

        // SAFETY: All helpers check null and `MIN_VALID_GUEST_PTR` before reading.
        let Ok(verb_opt) = (unsafe { read_optional_str(lpsz_verb, MAX_STRING_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid verb pointer"),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR`.
        let Ok(object_opt) = (unsafe { read_optional_str(lpsz_object_name, MAX_STRING_UNITS) })
        else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid object name pointer"),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR`.
        let Ok(version_opt) = (unsafe { read_optional_str(lpsz_version, MAX_STRING_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid version pointer"),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR`.
        let Ok(referrer_opt) = (unsafe { read_optional_str(lpsz_referrer, MAX_STRING_UNITS) })
        else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid referrer pointer"),
                0,
            );
        };
        // SAFETY: Helper checks array and element pointers before reading.
        let Ok(accept_types) = (unsafe { read_optional_str_array(lplpsz_accept_types) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid accept-types pointer"),
                0,
            );
        };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get(&h_connect) {
            Some(HandleEntry::Connect(_)) => {}
            Some(_) => {
                return self.fail_with(
                    symbol,
                    ERROR_INTERNET_INCORRECT_HANDLE_TYPE,
                    format!("{symbol}(0x{h_connect:x}) wrong handle type"),
                    0,
                );
            }
            None => {
                return self.fail_with(
                    symbol,
                    ERROR_INVALID_HANDLE,
                    format!("{symbol}(0x{h_connect:x}) unknown handle"),
                    0,
                );
            }
        }

        let verb = match verb_opt {
            Some(v) if !v.is_empty() => v,
            _ => "GET".to_owned(),
        };
        let object_name = object_opt.unwrap_or_else(|| "/".to_owned());
        let version = match version_opt {
            Some(v) if !v.is_empty() => v,
            _ => "HTTP/1.1".to_owned(),
        };

        let Some(handle) = table.allocate(HandleEntry::Request(RequestHandle {
            connect_handle: h_connect,
            verb: verb.clone(),
            object_name: object_name.clone(),
            version,
            referrer: referrer_opt,
            accept_types,
            flags: dw_flags,
            context: dw_context,
            headers: Vec::new(),
            options: BTreeMap::new(),
            response: None,
        })) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol} handle space exhausted"),
                0,
            );
        };
        drop(table);

        self.succeed_with(
            symbol,
            format!("{symbol}(connect=0x{h_connect:x}, {verb} {object_name}) -> 0x{handle:x}"),
            handle,
        )
    }

    /// `InternetOpenUrlA` -> strictly offline; validates Session handle and fails with
    /// `ERROR_INTERNET_CANNOT_CONNECT` (`12029`).
    ///
    /// # Safety
    /// Non-null string pointers must reference valid guest memory.
    pub unsafe fn open_url_a(
        &self,
        h_internet: usize,
        lpsz_url: *const u8,
        lpsz_headers: *const u8,
        dw_headers_length: u32,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        // SAFETY: `open_url_impl` validates handle and pointers before reading.
        unsafe {
            self.open_url_impl(
                "InternetOpenUrlA",
                h_internet,
                lpsz_url,
                lpsz_headers,
                dw_headers_length,
                dw_flags,
                dw_context,
            )
        }
    }

    /// `InternetOpenUrlW` -> strictly offline; validates Session handle and fails with
    /// `ERROR_INTERNET_CANNOT_CONNECT` (`12029`).
    ///
    /// # Safety
    /// Non-null wide string pointers must reference valid guest memory.
    pub unsafe fn open_url_w(
        &self,
        h_internet: usize,
        lpsz_url: *const u16,
        lpsz_headers: *const u16,
        dw_headers_length: u32,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        // SAFETY: `open_url_impl` validates handle and pointers before reading.
        unsafe {
            self.open_url_impl(
                "InternetOpenUrlW",
                h_internet,
                lpsz_url,
                lpsz_headers,
                dw_headers_length,
                dw_flags,
                dw_context,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn open_url_impl<T: CharUnit>(
        &self,
        symbol: &str,
        h_internet: usize,
        lpsz_url: *const T,
        lpsz_headers: *const T,
        dw_headers_length: u32,
        dw_flags: u32,
        dw_context: usize,
    ) -> usize {
        if let Some(err) = self.validate_session_handle(h_internet) {
            return self.fail_with(
                symbol,
                err,
                format!("{symbol}(0x{h_internet:x}) -> {err}"),
                0,
            );
        }
        // SAFETY: Helper checks `MIN_VALID_GUEST_PTR` before reading.
        let Some(url) = (unsafe { read_required_str(lpsz_url, MAX_URL_UNITS) }) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol}(0x{h_internet:x}) invalid URL pointer"),
                0,
            );
        };
        if url.is_empty() {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol}(0x{h_internet:x}) empty URL"),
                0,
            );
        }
        let send_headers = if lpsz_headers.is_null() {
            None
        } else if !is_valid_guest_ptr(lpsz_headers) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol}(0x{h_internet:x}) invalid headers pointer"),
                0,
            );
        } else {
            // SAFETY: `lpsz_headers` passed `is_valid_guest_ptr`.
            Some(unsafe { read_len_or_nul_str(lpsz_headers, dw_headers_length) })
        };

        if (dw_flags & INTERNET_FLAG_SECURE) != 0 {
            if let Some(trust_store) = self.loopback_tls_trust_store() {
                if let Ok(units) = unsafe { read_url_units(lpsz_url, 0) } {
                    if let Ok(parsed) = parse_url_units(&units, 0) {
                        if parsed.n_scheme == INTERNET_SCHEME_HTTPS {
                            let host = T::decode_lossy(&units[parsed.host.clone()]);
                            if super::winhttp_ext::is_loopback_host(&host) {
                                let port = if parsed.n_port == 0 {
                                    INTERNET_DEFAULT_HTTPS_PORT
                                } else {
                                    parsed.n_port
                                };
                                let mut path = T::decode_lossy(&units[parsed.path.clone()]);
                                if path.is_empty() {
                                    path.push('/');
                                }
                                if !parsed.extra_info.is_empty() {
                                    path.push_str(&T::decode_lossy(
                                        &units[parsed.extra_info.clone()],
                                    ));
                                }
                                let (user_agent, timeouts, sec_flags) = {
                                    let table = self
                                        .handles
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    match table.entries.get(&h_internet) {
                                        Some(HandleEntry::Session(sess)) => (
                                            sess.user_agent.clone(),
                                            timeouts_from_options(&sess.options),
                                            security_flags_from_options(&sess.options),
                                        ),
                                        _ => (None, WinInetTimeouts::default(), 0),
                                    }
                                };
                                let req = RequestHandle {
                                    connect_handle: h_internet,
                                    verb: "GET".to_owned(),
                                    object_name: path,
                                    version: "HTTP/1.1".to_owned(),
                                    referrer: None,
                                    accept_types: Vec::new(),
                                    flags: dw_flags,
                                    context: dw_context,
                                    headers: Vec::new(),
                                    options: BTreeMap::new(),
                                    response: None,
                                };
                                let verify_opts = x509_verify_options_from_flags(sec_flags);
                                match perform_loopback_https_request(
                                    &host,
                                    port,
                                    user_agent.as_deref(),
                                    &req,
                                    send_headers.as_deref(),
                                    &[],
                                    trust_store,
                                    verify_opts,
                                    timeouts,
                                ) {
                                    Ok(resp) => {
                                        let mut table = self
                                            .handles
                                            .lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        let mut stored = req;
                                        let status = resp.status_code;
                                        stored.response = Some(resp);
                                        let Some(handle) =
                                            table.allocate(HandleEntry::Request(stored))
                                        else {
                                            return self.fail_with(
                                                symbol,
                                                ERROR_INVALID_HANDLE,
                                                format!("{symbol} handle space exhausted"),
                                                0,
                                            );
                                        };
                                        drop(table);
                                        return self.succeed_with(
                                            symbol,
                                            format!("{symbol}(0x{h_internet:x}, {url:?}) tls13 -> 0x{handle:x} (status={status})"),
                                            handle,
                                        );
                                    }
                                    Err((code, msg)) => {
                                        return self.fail_with(
                                            symbol,
                                            code,
                                            format!(
                                                "{symbol}(0x{h_internet:x}, {url:?}) tls13 err={code}: {msg}"
                                            ),
                                            0,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self.fail_with(
            symbol,
            ERROR_INTERNET_CANNOT_CONNECT,
            format!("{symbol}(0x{h_internet:x}, {url:?}) offline -> ERROR_INTERNET_CANNOT_CONNECT"),
            0,
        )
    }

    /// `HttpAddRequestHeadersA` -> validates Request handle, stores headers, returns `1`.
    ///
    /// # Safety
    /// `lpsz_headers` must reference readable data for `dw_headers_length` bytes (or NUL).
    pub unsafe fn add_request_headers_a(
        &self,
        h_request: usize,
        lpsz_headers: *const u8,
        dw_headers_length: u32,
        dw_modifiers: u32,
    ) -> i32 {
        // SAFETY: `add_request_headers_impl` validates handle and pointer before reading.
        unsafe {
            self.add_request_headers_impl(
                "HttpAddRequestHeadersA",
                h_request,
                lpsz_headers,
                dw_headers_length,
                dw_modifiers,
            )
        }
    }

    /// `HttpAddRequestHeadersW` -> validates Request handle, stores headers, returns `1`.
    ///
    /// # Safety
    /// `lpsz_headers` must reference readable UTF-16LE data for `dw_headers_length` units (or NUL).
    pub unsafe fn add_request_headers_w(
        &self,
        h_request: usize,
        lpsz_headers: *const u16,
        dw_headers_length: u32,
        dw_modifiers: u32,
    ) -> i32 {
        // SAFETY: `add_request_headers_impl` validates handle and pointer before reading.
        unsafe {
            self.add_request_headers_impl(
                "HttpAddRequestHeadersW",
                h_request,
                lpsz_headers,
                dw_headers_length,
                dw_modifiers,
            )
        }
    }

    unsafe fn add_request_headers_impl<T: CharUnit>(
        &self,
        symbol: &str,
        h_request: usize,
        lpsz_headers: *const T,
        dw_headers_length: u32,
        dw_modifiers: u32,
    ) -> i32 {
        if h_request == 0 {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol}(NULL) -> ERROR_INVALID_HANDLE"),
                0,
            );
        }
        if !is_valid_guest_ptr(lpsz_headers) {
            let code = self.request_handle_or_param_error(h_request, ERROR_INVALID_PARAMETER);
            return self.fail_with(
                symbol,
                code,
                format!("{symbol}(0x{h_request:x}) invalid headers pointer -> {code}"),
                0,
            );
        }

        // SAFETY: `lpsz_headers` passed `is_valid_guest_ptr`.
        let header_str = unsafe { read_len_or_nul_str(lpsz_headers, dw_headers_length) };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get_mut(&h_request) {
            Some(HandleEntry::Request(req)) => {
                if req.headers.len() >= MAX_REQUEST_HEADERS {
                    return self.fail_with(
                        symbol,
                        ERROR_INVALID_PARAMETER,
                        format!("{symbol}(0x{h_request:x}) header count limit reached"),
                        0,
                    );
                }
                req.headers.push((dw_modifiers, header_str));
            }
            Some(_) => {
                return self.fail_with(
                    symbol,
                    ERROR_INTERNET_INCORRECT_HANDLE_TYPE,
                    format!("{symbol}(0x{h_request:x}) wrong handle type"),
                    0,
                );
            }
            None => {
                return self.fail_with(
                    symbol,
                    ERROR_INVALID_HANDLE,
                    format!("{symbol}(0x{h_request:x}) unknown handle"),
                    0,
                );
            }
        }
        drop(table);

        self.succeed_with(
            symbol,
            format!("{symbol}(0x{h_request:x}, mod=0x{dw_modifiers:x}) -> TRUE"),
            1,
        )
    }

    /// `HttpSendRequestA` -> strictly offline; validates Request handle and fails with
    /// `ERROR_INTERNET_CANNOT_CONNECT` (`12029`).
    ///
    /// # Safety
    /// Any non-null `lpsz_headers` / `lp_optional` pointers must reference valid guest memory.
    pub unsafe fn send_request_a(
        &self,
        h_request: usize,
        lpsz_headers: *const u8,
        dw_headers_length: u32,
        lp_optional: *const c_void,
        dw_optional_length: u32,
    ) -> i32 {
        // SAFETY: `send_request_impl` validates handle and pointers.
        unsafe {
            self.send_request_impl(
                "HttpSendRequestA",
                h_request,
                lpsz_headers,
                dw_headers_length,
                lp_optional,
                dw_optional_length,
            )
        }
    }

    /// `HttpSendRequestW` -> strictly offline; validates Request handle and fails with
    /// `ERROR_INTERNET_CANNOT_CONNECT` (`12029`).
    ///
    /// # Safety
    /// Any non-null `lpsz_headers` / `lp_optional` pointers must reference valid guest memory.
    pub unsafe fn send_request_w(
        &self,
        h_request: usize,
        lpsz_headers: *const u16,
        dw_headers_length: u32,
        lp_optional: *const c_void,
        dw_optional_length: u32,
    ) -> i32 {
        // SAFETY: `send_request_impl` validates handle and pointers.
        unsafe {
            self.send_request_impl(
                "HttpSendRequestW",
                h_request,
                lpsz_headers,
                dw_headers_length,
                lp_optional,
                dw_optional_length,
            )
        }
    }

    unsafe fn send_request_impl<T: CharUnit>(
        &self,
        symbol: &str,
        h_request: usize,
        lpsz_headers: *const T,
        dw_headers_length: u32,
        lp_optional: *const c_void,
        dw_optional_length: u32,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                symbol,
                err,
                format!("{symbol}(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        let send_headers = if lpsz_headers.is_null() {
            None
        } else if !is_valid_guest_ptr(lpsz_headers) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid headers pointer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        } else {
            // SAFETY: `lpsz_headers` passed `is_valid_guest_ptr`.
            Some(unsafe { read_len_or_nul_str(lpsz_headers, dw_headers_length) })
        };
        if dw_optional_length > 0
            && !is_valid_guest_range(
                lp_optional.cast::<u8>(),
                (dw_optional_length as usize).min(16 * 1024 * 1024),
            )
        {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid optional body pointer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }
        if !lp_optional.is_null() && !is_valid_guest_ptr(lp_optional) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} low non-null optional body pointer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }

        let body_bytes = if dw_optional_length > 0 {
            let cap = (dw_optional_length as usize).min(16 * 1024 * 1024);
            let mut out = vec![0u8; cap];
            // SAFETY: `lp_optional` passed `is_valid_guest_ptr` and caller owns `dw_optional_length` bytes.
            unsafe { ptr::copy_nonoverlapping(lp_optional.cast::<u8>(), out.as_mut_ptr(), cap) };
            out
        } else {
            Vec::new()
        };

        let snapshot = {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(HandleEntry::Request(req)) = table.entries.get(&h_request) else {
                return self.fail_with(
                    symbol,
                    ERROR_INVALID_HANDLE,
                    format!("{symbol}(0x{h_request:x}) -> ERROR_INVALID_HANDLE"),
                    0,
                );
            };
            let Some(HandleEntry::Connect(conn)) = table.entries.get(&req.connect_handle) else {
                return self.fail_with(
                    symbol,
                    ERROR_INVALID_HANDLE,
                    format!("{symbol}(0x{h_request:x}) missing connect handle"),
                    0,
                );
            };
            let (ua, sess_opts) = match table.entries.get(&conn.session_handle) {
                Some(HandleEntry::Session(sess)) => (sess.user_agent.clone(), Some(&sess.options)),
                _ => (None, None),
            };
            let mut timeouts = WinInetTimeouts::default();
            if let Some(opts) = sess_opts {
                apply_timeouts_from_options(&mut timeouts, opts);
            }
            apply_timeouts_from_options(&mut timeouts, &conn.options);
            apply_timeouts_from_options(&mut timeouts, &req.options);
            let sec_flags = req
                .options
                .get(&INTERNET_OPTION_SECURITY_FLAGS)
                .map(|b| u32_from_opt_bytes(b))
                .or_else(|| {
                    conn.options
                        .get(&INTERNET_OPTION_SECURITY_FLAGS)
                        .map(|b| u32_from_opt_bytes(b))
                })
                .or_else(|| {
                    sess_opts
                        .and_then(|opts| opts.get(&INTERNET_OPTION_SECURITY_FLAGS))
                        .map(|b| u32_from_opt_bytes(b))
                })
                .unwrap_or(0);
            (
                req.clone(),
                conn.server_name.clone(),
                conn.server_port,
                ua,
                timeouts,
                sec_flags,
            )
        };

        let (req_snap, server_name, server_port, user_agent, timeouts, sec_flags) = snapshot;
        let is_secure = (req_snap.flags & INTERNET_FLAG_SECURE) != 0;
        if is_secure {
            if let Some(trust_store) = self.loopback_tls_trust_store() {
                if super::winhttp_ext::is_loopback_host(&server_name) {
                    let verify_opts = x509_verify_options_from_flags(sec_flags);
                    match perform_loopback_https_request(
                        &server_name,
                        server_port,
                        user_agent.as_deref(),
                        &req_snap,
                        send_headers.as_deref(),
                        &body_bytes,
                        trust_store,
                        verify_opts,
                        timeouts,
                    ) {
                        Ok(resp) => {
                            let status = resp.status_code;
                            let mut table = self
                                .handles
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if let Some(HandleEntry::Request(req)) =
                                table.entries.get_mut(&h_request)
                            {
                                req.response = Some(resp);
                            }
                            drop(table);
                            return self.succeed_with(
                                symbol,
                                format!("{symbol}(0x{h_request:x}, https://{server_name}:{server_port}) tls13 -> 200/status={status}"),
                                1,
                            );
                        }
                        Err((code, msg)) => {
                            return self.fail_with(
                                symbol,
                                code,
                                format!("{symbol}(0x{h_request:x}) tls13 err={code}: {msg}"),
                                0,
                            );
                        }
                    }
                }
            }
        }

        self.fail_with(
            symbol,
            ERROR_INTERNET_CANNOT_CONNECT,
            format!("{symbol}(0x{h_request:x}) offline -> ERROR_INTERNET_CANNOT_CONNECT"),
            0,
        )
    }

    /// `HttpQueryInfoA` -> queries received HTTP/HTTPS headers or returns
    /// `ERROR_HTTP_HEADER_NOT_FOUND` (`12150`) when no response is attached.
    ///
    /// # Safety
    /// Any non-null pointer arguments must reference valid guest memory.
    pub unsafe fn query_info_a(
        &self,
        h_request: usize,
        dw_info_level: u32,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
        lpdw_index: *mut u32,
    ) -> i32 {
        // SAFETY: `query_info_impl` validates all pointers.
        unsafe {
            self.query_info_impl(
                "HttpQueryInfoA",
                false,
                h_request,
                dw_info_level,
                lp_buffer,
                lpdw_buffer_length,
                lpdw_index,
            )
        }
    }

    /// `HttpQueryInfoW` -> queries received HTTP/HTTPS headers or returns
    /// `ERROR_HTTP_HEADER_NOT_FOUND` (`12150`) when no response is attached.
    ///
    /// # Safety
    /// Any non-null pointer arguments must reference valid guest memory.
    pub unsafe fn query_info_w(
        &self,
        h_request: usize,
        dw_info_level: u32,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
        lpdw_index: *mut u32,
    ) -> i32 {
        // SAFETY: `query_info_impl` validates all pointers.
        unsafe {
            self.query_info_impl(
                "HttpQueryInfoW",
                true,
                h_request,
                dw_info_level,
                lp_buffer,
                lpdw_buffer_length,
                lpdw_index,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn query_info_impl(
        &self,
        symbol: &str,
        is_wide: bool,
        h_request: usize,
        dw_info_level: u32,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
        lpdw_index: *mut u32,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                symbol,
                err,
                format!("{symbol}(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        if !is_valid_guest_ptr(lpdw_buffer_length) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid buffer length pointer"),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid output buffer pointer"),
                0,
            );
        }
        if !lpdw_index.is_null() && !is_valid_guest_ptr(lpdw_index) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid index pointer"),
                0,
            );
        }

        let response = {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match table.entries.get(&h_request) {
                Some(HandleEntry::Request(req)) => req.response.clone(),
                _ => None,
            }
        };
        let Some(response) = response else {
            return self.fail_with(
                symbol,
                ERROR_HTTP_HEADER_NOT_FOUND,
                format!("{symbol}(0x{h_request:x}) -> ERROR_HTTP_HEADER_NOT_FOUND"),
                0,
            );
        };

        let as_number = (dw_info_level & HTTP_QUERY_FLAG_NUMBER) != 0;
        let query_id = dw_info_level & 0xFFFF;
        // SAFETY: `lpdw_index` was validated when non-null.
        let start_idx = if !lpdw_index.is_null() {
            unsafe { ptr::read_unaligned(lpdw_index) as usize }
        } else {
            0
        };

        let find_header = |target: &str| -> Option<(String, usize)> {
            let mut match_count = 0usize;
            for (k, v) in &response.headers {
                if k.eq_ignore_ascii_case(target) {
                    if match_count == start_idx {
                        return Some((v.clone(), match_count + 1));
                    }
                    match_count += 1;
                }
            }
            None
        };

        let (value_str, next_idx) = match query_id {
            HTTP_QUERY_STATUS_CODE => (response.status_code.to_string(), start_idx),
            HTTP_QUERY_STATUS_TEXT => (response.status_text.clone(), start_idx),
            HTTP_QUERY_VERSION => (response.version.clone(), start_idx),
            HTTP_QUERY_CONTENT_TYPE => match find_header("content-type") {
                Some(pair) => pair,
                None => {
                    return self.fail_with(
                        symbol,
                        ERROR_HTTP_HEADER_NOT_FOUND,
                        format!("{symbol}(Content-Type) -> ERROR_HTTP_HEADER_NOT_FOUND"),
                        0,
                    );
                }
            },
            HTTP_QUERY_CONTENT_LENGTH => match find_header("content-length") {
                Some(pair) => pair,
                None => (response.body.len().to_string(), start_idx),
            },
            HTTP_QUERY_RAW_HEADERS => {
                let mut raw = format!(
                    "{} {} {}\0",
                    response.version, response.status_code, response.status_text
                );
                for (k, v) in &response.headers {
                    raw.push_str(k);
                    raw.push_str(": ");
                    raw.push_str(v);
                    raw.push('\0');
                }
                (raw, start_idx)
            }
            HTTP_QUERY_RAW_HEADERS_CRLF => {
                let mut raw = format!(
                    "{} {} {}\r\n",
                    response.version, response.status_code, response.status_text
                );
                for (k, v) in &response.headers {
                    raw.push_str(k);
                    raw.push_str(": ");
                    raw.push_str(v);
                    raw.push_str("\r\n");
                }
                raw.push_str("\r\n");
                (raw, start_idx)
            }
            HTTP_QUERY_CUSTOM => {
                if lp_buffer.is_null() {
                    return self.fail_with(
                        symbol,
                        ERROR_INVALID_PARAMETER,
                        format!("{symbol}(CUSTOM) null header name buffer"),
                        0,
                    );
                }
                let name = if is_wide {
                    // SAFETY: `lp_buffer` passed `is_valid_guest_ptr`.
                    unsafe { read_len_or_nul_str(lp_buffer.cast::<u16>(), u32::MAX) }
                } else {
                    // SAFETY: `lp_buffer` passed `is_valid_guest_ptr`.
                    unsafe { read_len_or_nul_str(lp_buffer.cast::<u8>(), u32::MAX) }
                };
                match find_header(&name) {
                    Some(pair) => pair,
                    None => {
                        return self.fail_with(
                            symbol,
                            ERROR_HTTP_HEADER_NOT_FOUND,
                            format!("{symbol}({name}) -> ERROR_HTTP_HEADER_NOT_FOUND"),
                            0,
                        );
                    }
                }
            }
            _ => {
                return self.fail_with(
                    symbol,
                    ERROR_HTTP_HEADER_NOT_FOUND,
                    format!("{symbol}(id={query_id}) -> ERROR_HTTP_HEADER_NOT_FOUND"),
                    0,
                );
            }
        };

        // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
        let avail = unsafe { ptr::read_unaligned(lpdw_buffer_length) };
        if as_number {
            let Ok(num) = value_str.trim().parse::<u32>() else {
                return self.fail_with(
                    symbol,
                    ERROR_INVALID_PARAMETER,
                    format!("{symbol} numeric parse failed for {value_str:?}"),
                    0,
                );
            };
            let need = size_of::<u32>() as u32;
            if lp_buffer.is_null() || avail < need {
                // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(lpdw_buffer_length, need) };
                return self.fail_with(
                    symbol,
                    ERROR_INSUFFICIENT_BUFFER,
                    format!("{symbol} numeric -> ERROR_INSUFFICIENT_BUFFER"),
                    0,
                );
            }
            // SAFETY: Validated non-null pointers and capacity.
            unsafe {
                ptr::write_unaligned(lp_buffer.cast::<u32>(), num);
                ptr::write_unaligned(lpdw_buffer_length, need);
                if !lpdw_index.is_null() {
                    ptr::write_unaligned(lpdw_index, next_idx as u32);
                }
            }
            return self.succeed_with(
                symbol,
                format!("{symbol}(0x{h_request:x}, id={query_id}, num={num}) -> TRUE"),
                1,
            );
        }

        if is_wide {
            let wide: Vec<u16> = value_str.encode_utf16().chain(std::iter::once(0)).collect();
            let need_bytes = (wide.len() * 2) as u32;
            if lp_buffer.is_null() || avail < need_bytes {
                // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(lpdw_buffer_length, need_bytes) };
                return self.fail_with(
                    symbol,
                    ERROR_INSUFFICIENT_BUFFER,
                    format!("{symbol} wide string -> ERROR_INSUFFICIENT_BUFFER"),
                    0,
                );
            }
            // SAFETY: Validated non-null pointers and capacity.
            unsafe {
                ptr::copy_nonoverlapping(
                    wide.as_ptr().cast::<u8>(),
                    lp_buffer.cast::<u8>(),
                    need_bytes as usize,
                );
                ptr::write_unaligned(lpdw_buffer_length, need_bytes.saturating_sub(2));
                if !lpdw_index.is_null() {
                    ptr::write_unaligned(lpdw_index, next_idx as u32);
                }
            }
        } else {
            let mut bytes = value_str.into_bytes();
            bytes.push(0);
            let need_bytes = bytes.len() as u32;
            if lp_buffer.is_null() || avail < need_bytes {
                // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(lpdw_buffer_length, need_bytes) };
                return self.fail_with(
                    symbol,
                    ERROR_INSUFFICIENT_BUFFER,
                    format!("{symbol} ansi string -> ERROR_INSUFFICIENT_BUFFER"),
                    0,
                );
            }
            // SAFETY: Validated non-null pointers and capacity.
            unsafe {
                ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    lp_buffer.cast::<u8>(),
                    need_bytes as usize,
                );
                ptr::write_unaligned(lpdw_buffer_length, need_bytes.saturating_sub(1));
                if !lpdw_index.is_null() {
                    ptr::write_unaligned(lpdw_index, next_idx as u32);
                }
            }
        }
        self.succeed_with(
            symbol,
            format!("{symbol}(0x{h_request:x}, id={query_id}) -> TRUE"),
            1,
        )
    }

    /// `InternetQueryDataAvailable` -> reports unread response bytes when a response is present,
    /// otherwise writes `0` and sets `ERROR_INTERNET_INCORRECT_HANDLE_STATE` (`12019`).
    ///
    /// # Safety
    /// When non-null, `lpdw_number_of_bytes_available` must point to a writable `u32`.
    pub unsafe fn query_data_available(
        &self,
        h_file: usize,
        lpdw_number_of_bytes_available: *mut u32,
        _dw_flags: u32,
        _dw_context: usize,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_file) {
            return self.fail_with(
                "InternetQueryDataAvailable",
                err,
                format!("InternetQueryDataAvailable(0x{h_file:x}) -> {err}"),
                0,
            );
        }
        if !lpdw_number_of_bytes_available.is_null()
            && !is_valid_guest_ptr(lpdw_number_of_bytes_available)
        {
            return self.fail_with(
                "InternetQueryDataAvailable",
                ERROR_INVALID_PARAMETER,
                "InternetQueryDataAvailable invalid out pointer".to_owned(),
                0,
            );
        }
        let avail_opt = {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match table.entries.get(&h_file) {
                Some(HandleEntry::Request(req)) => req
                    .response
                    .as_ref()
                    .map(|r| r.body.len().saturating_sub(r.read_pos) as u32),
                _ => None,
            }
        };
        if let Some(avail) = avail_opt {
            if !lpdw_number_of_bytes_available.is_null() {
                // SAFETY: Non-null pointer validated by `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(lpdw_number_of_bytes_available, avail) };
            }
            return self.succeed_with(
                "InternetQueryDataAvailable",
                format!("InternetQueryDataAvailable(0x{h_file:x}) -> {avail}"),
                1,
            );
        }
        if !lpdw_number_of_bytes_available.is_null() {
            // SAFETY: Non-null pointer validated by `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpdw_number_of_bytes_available, 0) };
        }
        self.fail_with(
            "InternetQueryDataAvailable",
            ERROR_INTERNET_INCORRECT_HANDLE_STATE,
            format!("InternetQueryDataAvailable(0x{h_file:x}) -> INCORRECT_HANDLE_STATE"),
            0,
        )
    }

    /// `InternetReadFile` -> reads unread HTTP/HTTPS response bytes into `lp_buffer`, or sets
    /// `ERROR_INTERNET_INCORRECT_HANDLE_STATE` (`12019`) when no response is attached.
    ///
    /// # Safety
    /// Non-null output pointers must reference writable guest memory.
    pub unsafe fn read_file(
        &self,
        h_file: usize,
        lp_buffer: *mut c_void,
        dw_number_of_bytes_to_read: u32,
        lpdw_number_of_bytes_read: *mut u32,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_file) {
            return self.fail_with(
                "InternetReadFile",
                err,
                format!("InternetReadFile(0x{h_file:x}) -> {err}"),
                0,
            );
        }
        if dw_number_of_bytes_to_read > 0
            && !is_valid_guest_range(lp_buffer.cast::<u8>(), dw_number_of_bytes_to_read as usize)
        {
            return self.fail_with(
                "InternetReadFile",
                ERROR_INVALID_PARAMETER,
                "InternetReadFile invalid buffer pointer".to_owned(),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "InternetReadFile",
                ERROR_INVALID_PARAMETER,
                "InternetReadFile low non-null buffer pointer".to_owned(),
                0,
            );
        }
        if !lpdw_number_of_bytes_read.is_null() && !is_valid_guest_ptr(lpdw_number_of_bytes_read) {
            return self.fail_with(
                "InternetReadFile",
                ERROR_INVALID_PARAMETER,
                "InternetReadFile invalid bytes-read pointer".to_owned(),
                0,
            );
        }

        let chunk_opt = {
            let mut table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match table.entries.get_mut(&h_file) {
                Some(HandleEntry::Request(req)) => {
                    if let Some(resp) = req.response.as_mut() {
                        let rem = resp.body.len().saturating_sub(resp.read_pos);
                        let take = rem.min(dw_number_of_bytes_to_read as usize);
                        let start = resp.read_pos;
                        resp.read_pos = resp.read_pos.saturating_add(take);
                        Some(resp.body[start..start + take].to_vec())
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        if let Some(chunk) = chunk_opt {
            if !chunk.is_empty() {
                // SAFETY: `lp_buffer` passed `is_valid_guest_ptr` and `chunk.len() <= dw_number_of_bytes_to_read`.
                unsafe {
                    ptr::copy_nonoverlapping(chunk.as_ptr(), lp_buffer.cast::<u8>(), chunk.len());
                }
            }
            if !lpdw_number_of_bytes_read.is_null() {
                // SAFETY: Non-null pointer validated by `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(lpdw_number_of_bytes_read, chunk.len() as u32) };
            }
            return self.succeed_with(
                "InternetReadFile",
                format!("InternetReadFile(0x{h_file:x}) -> {} bytes", chunk.len()),
                1,
            );
        }

        if !lpdw_number_of_bytes_read.is_null() {
            // SAFETY: Non-null pointer validated by `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpdw_number_of_bytes_read, 0) };
        }
        self.fail_with(
            "InternetReadFile",
            ERROR_INTERNET_INCORRECT_HANDLE_STATE,
            format!("InternetReadFile(0x{h_file:x}) -> INCORRECT_HANDLE_STATE"),
            0,
        )
    }

    /// `InternetSetOptionA` -> validates handle and option buffer, stores option bytes, returns `1`.
    ///
    /// # Safety
    /// When `dw_buffer_length > 0`, `lp_buffer` must point to `dw_buffer_length` readable bytes.
    pub unsafe fn set_option_a(
        &self,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *const c_void,
        dw_buffer_length: u32,
    ) -> i32 {
        // SAFETY: `set_option_impl` validates handle and buffer pointers before reading.
        unsafe {
            self.set_option_impl(
                "InternetSetOptionA",
                h_internet,
                dw_option,
                lp_buffer,
                dw_buffer_length,
            )
        }
    }

    /// `InternetSetOptionW` -> validates handle and option buffer, stores option bytes, returns `1`.
    ///
    /// # Safety
    /// When `dw_buffer_length > 0`, `lp_buffer` must point to `dw_buffer_length` readable bytes.
    pub unsafe fn set_option_w(
        &self,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *const c_void,
        dw_buffer_length: u32,
    ) -> i32 {
        // SAFETY: `set_option_impl` validates handle and buffer pointers before reading.
        unsafe {
            self.set_option_impl(
                "InternetSetOptionW",
                h_internet,
                dw_option,
                lp_buffer,
                dw_buffer_length,
            )
        }
    }

    unsafe fn set_option_impl(
        &self,
        symbol: &str,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *const c_void,
        dw_buffer_length: u32,
    ) -> i32 {
        if h_internet == 0 {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol}(NULL) -> ERROR_INVALID_HANDLE"),
                0,
            );
        }
        if dw_buffer_length > MAX_OPTION_BYTES {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} oversized buffer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }
        if dw_buffer_length > 0
            && !is_valid_guest_range(lp_buffer.cast::<u8>(), dw_buffer_length as usize)
        {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid buffer pointer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} low non-null buffer pointer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }

        let bytes = if dw_buffer_length == 0 {
            Vec::new()
        } else {
            let mut out = Vec::with_capacity(dw_buffer_length as usize);
            let byte_ptr = lp_buffer.cast::<u8>();
            for i in 0..(dw_buffer_length as usize) {
                // SAFETY: `lp_buffer` passed `is_valid_guest_ptr` and caller owns `dw_buffer_length` bytes.
                out.push(unsafe { ptr::read_unaligned(byte_ptr.add(i)) });
            }
            out
        };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = table.entries.get_mut(&h_internet) else {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol}(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
        };
        let opts = entry.options_mut();
        if !opts.contains_key(&dw_option) && opts.len() >= MAX_HANDLE_OPTIONS {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol}(0x{h_internet:x}) option limit reached"),
                0,
            );
        }
        opts.insert(dw_option, bytes);
        drop(table);

        self.succeed_with(
            symbol,
            format!("{symbol}(0x{h_internet:x}, opt={dw_option}) -> TRUE"),
            1,
        )
    }

    /// `InternetQueryOptionA` -> validates handle and buffer args, sets
    /// `ERROR_INTERNET_INVALID_OPTION` (`12009`), returns `0`.
    ///
    /// # Safety
    /// `lpdw_buffer_length` must point to a writable `u32` when non-null.
    pub unsafe fn query_option_a(
        &self,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
    ) -> i32 {
        // SAFETY: `query_option_impl` validates handle and pointers before reading.
        unsafe {
            self.query_option_impl(
                "InternetQueryOptionA",
                h_internet,
                dw_option,
                lp_buffer,
                lpdw_buffer_length,
            )
        }
    }

    /// `InternetQueryOptionW` -> validates handle and buffer args, sets
    /// `ERROR_INTERNET_INVALID_OPTION` (`12009`), returns `0`.
    ///
    /// # Safety
    /// `lpdw_buffer_length` must point to a writable `u32` when non-null.
    pub unsafe fn query_option_w(
        &self,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
    ) -> i32 {
        // SAFETY: `query_option_impl` validates handle and pointers before reading.
        unsafe {
            self.query_option_impl(
                "InternetQueryOptionW",
                h_internet,
                dw_option,
                lp_buffer,
                lpdw_buffer_length,
            )
        }
    }

    unsafe fn query_option_impl(
        &self,
        symbol: &str,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
    ) -> i32 {
        if h_internet == 0 {
            return self.fail_with(
                symbol,
                ERROR_INVALID_HANDLE,
                format!("{symbol}(NULL) -> ERROR_INVALID_HANDLE"),
                0,
            );
        }
        {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !table.entries.contains_key(&h_internet) {
                return self.fail_with(
                    symbol,
                    ERROR_INVALID_HANDLE,
                    format!("{symbol}(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                    0,
                );
            }
        }
        if !is_valid_guest_ptr(lpdw_buffer_length) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid length pointer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }
        // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
        let avail = unsafe { ptr::read_unaligned(lpdw_buffer_length) };
        if avail > 0 && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid output buffer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} low non-null output buffer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }

        self.fail_with(
            symbol,
            ERROR_INTERNET_INVALID_OPTION,
            format!("{symbol}(0x{h_internet:x}, opt={dw_option}) -> ERROR_INTERNET_INVALID_OPTION"),
            0,
        )
    }

    /// `InternetCloseHandle` -> closes any valid Session, Connect, or Request handle.
    pub fn close_handle(&self, h_internet: usize) -> i32 {
        if h_internet == 0 {
            return self.fail_with(
                "InternetCloseHandle",
                ERROR_INVALID_HANDLE,
                "InternetCloseHandle(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
                0,
            );
        }
        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let removed = table.entries.remove(&h_internet);
        drop(table);
        if removed.is_none() {
            return self.fail_with(
                "InternetCloseHandle",
                ERROR_INVALID_HANDLE,
                format!("InternetCloseHandle(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
        }
        self.succeed_with(
            "InternetCloseHandle",
            format!("InternetCloseHandle(0x{h_internet:x}) -> TRUE"),
            1,
        )
    }

    /// `InternetCrackUrlA` -> pure-Rust ASCII/UTF-8 URL parser populating `URL_COMPONENTSA`.
    ///
    /// # Safety
    /// `lpsz_url` and `lp_url_components` (and any non-null component output buffers) must point
    /// to valid guest memory.
    pub unsafe fn crack_url_a(
        &self,
        lpsz_url: *const u8,
        dw_url_length: u32,
        dw_flags: u32,
        lp_url_components: *mut URL_COMPONENTSA,
    ) -> i32 {
        // SAFETY: `crack_url_impl` validates all guest pointers and buffer capacities.
        unsafe {
            self.crack_url_impl(
                "InternetCrackUrlA",
                lpsz_url,
                dw_url_length,
                dw_flags,
                lp_url_components,
            )
        }
    }

    /// `InternetCrackUrlW` -> pure-Rust UTF-16 URL parser populating `URL_COMPONENTSW`.
    ///
    /// # Safety
    /// `lpsz_url` and `lp_url_components` (and any non-null component output buffers) must point
    /// to valid guest memory.
    pub unsafe fn crack_url_w(
        &self,
        lpsz_url: *const u16,
        dw_url_length: u32,
        dw_flags: u32,
        lp_url_components: *mut URL_COMPONENTSW,
    ) -> i32 {
        // SAFETY: `crack_url_impl` validates all guest pointers and buffer capacities.
        unsafe {
            self.crack_url_impl(
                "InternetCrackUrlW",
                lpsz_url,
                dw_url_length,
                dw_flags,
                lp_url_components,
            )
        }
    }

    unsafe fn crack_url_impl<T: CharUnit, C: UrlComponents<T>>(
        &self,
        symbol: &str,
        lpsz_url: *const T,
        dw_url_length: u32,
        dw_flags: u32,
        lp_url_components: *mut C,
    ) -> i32 {
        if !is_valid_guest_ptr(lpsz_url) || !is_valid_guest_ptr(lp_url_components) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid pointer"),
                0,
            );
        }

        // SAFETY: `lp_url_components` passed `is_valid_guest_ptr`.
        let mut comp = unsafe { ptr::read_unaligned(lp_url_components) };
        if comp.struct_size() != size_of::<C>() as u32 {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!(
                    "{symbol} bad dwStructSize={} (expected {})",
                    comp.struct_size(),
                    size_of::<C>()
                ),
                0,
            );
        }

        for ptr_val in comp.component_ptrs() {
            if !ptr_val.is_null() && !is_valid_guest_ptr(ptr_val) {
                return self.fail_with(
                    symbol,
                    ERROR_INVALID_PARAMETER,
                    format!("{symbol} low non-null component buffer pointer"),
                    0,
                );
            }
        }

        // SAFETY: `lpsz_url` passed `is_valid_guest_ptr`.
        let units = match unsafe { read_url_units(lpsz_url, dw_url_length) } {
            Ok(u) => u,
            Err(code) => {
                return self.fail_with(
                    symbol,
                    code,
                    format!("{symbol} unreadable URL -> {code}"),
                    0,
                );
            }
        };

        let parsed = match parse_url_units(&units, dw_flags) {
            Ok(p) => p,
            Err(code) => {
                return self.fail_with(symbol, code, format!("{symbol} parse failed -> {code}"), 0);
            }
        };

        // Pre-flight check copy-mode buffer lengths so partial writes are avoided.
        let insufficient = comp.check_copy_capacities(&parsed);
        if insufficient {
            // SAFETY: `lp_url_components` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lp_url_components, comp) };
            return self.fail_with(
                symbol,
                ERROR_INSUFFICIENT_BUFFER,
                format!("{symbol} buffer too small -> ERROR_INSUFFICIENT_BUFFER"),
                0,
            );
        }

        // SAFETY: Copy-mode buffers were validated and checked for `range.len() + 1` capacity.
        unsafe { comp.apply_parsed(lpsz_url, &units, &parsed) };

        // SAFETY: `lp_url_components` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(lp_url_components, comp) };
        self.succeed_with(
            symbol,
            format!(
                "{symbol}(scheme={}, port={}) -> TRUE",
                parsed.n_scheme, parsed.n_port
            ),
            1,
        )
    }

    fn validate_session_handle(&self, h_session: usize) -> Option<u32> {
        if h_session == 0 {
            return Some(ERROR_INVALID_HANDLE);
        }
        let table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get(&h_session) {
            Some(HandleEntry::Session(_)) => None,
            Some(_) => Some(ERROR_INTERNET_INCORRECT_HANDLE_TYPE),
            None => Some(ERROR_INVALID_HANDLE),
        }
    }

    fn validate_request_handle(&self, h_request: usize) -> Option<u32> {
        if h_request == 0 {
            return Some(ERROR_INVALID_HANDLE);
        }
        let table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get(&h_request) {
            Some(HandleEntry::Request(_)) => None,
            Some(_) => Some(ERROR_INTERNET_INCORRECT_HANDLE_TYPE),
            None => Some(ERROR_INVALID_HANDLE),
        }
    }

    fn request_handle_or_param_error(&self, h_request: usize, param_err: u32) -> u32 {
        let table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get(&h_request) {
            Some(HandleEntry::Request(_)) => param_err,
            Some(_) => ERROR_INTERNET_INCORRECT_HANDLE_TYPE,
            None => ERROR_INVALID_HANDLE,
        }
    }
}

trait CharUnit: Copy + Eq + 'static {
    const ZERO: Self;
    fn from_ascii(b: u8) -> Self;
    fn to_ascii(self) -> Option<u8>;
    fn is_ctrl_or_space(self) -> bool;
    fn decode_lossy(units: &[Self]) -> String;
}

impl CharUnit for u8 {
    const ZERO: Self = 0;

    fn from_ascii(b: u8) -> Self {
        b
    }

    fn to_ascii(self) -> Option<u8> {
        Some(self)
    }

    fn is_ctrl_or_space(self) -> bool {
        self <= 0x20
    }

    fn decode_lossy(units: &[Self]) -> String {
        String::from_utf8_lossy(units).into_owned()
    }
}

impl CharUnit for u16 {
    const ZERO: Self = 0;

    fn from_ascii(b: u8) -> Self {
        u16::from(b)
    }

    fn to_ascii(self) -> Option<u8> {
        u8::try_from(self).ok()
    }

    fn is_ctrl_or_space(self) -> bool {
        self <= 0x20
    }

    fn decode_lossy(units: &[Self]) -> String {
        String::from_utf16_lossy(units)
    }
}

trait UrlComponents<T: CharUnit>: Copy {
    fn struct_size(&self) -> u32;
    fn component_ptrs(&self) -> [*mut T; 6];
    fn check_copy_capacities(&mut self, parsed: &ParsedUrlRanges) -> bool;
    unsafe fn apply_parsed(&mut self, base_url: *const T, units: &[T], parsed: &ParsedUrlRanges);
}

macro_rules! impl_url_components {
    ($ty:ty, $unit:ty) => {
        impl UrlComponents<$unit> for $ty {
            fn struct_size(&self) -> u32 {
                self.dw_struct_size
            }

            fn component_ptrs(&self) -> [*mut $unit; 6] {
                [
                    self.lpsz_scheme,
                    self.lpsz_host_name,
                    self.lpsz_user_name,
                    self.lpsz_password,
                    self.lpsz_url_path,
                    self.lpsz_extra_info,
                ]
            }

            fn check_copy_capacities(&mut self, parsed: &ParsedUrlRanges) -> bool {
                let mut insufficient = false;
                let pairs = [
                    (self.lpsz_scheme, &mut self.dw_scheme_length, &parsed.scheme),
                    (
                        self.lpsz_host_name,
                        &mut self.dw_host_name_length,
                        &parsed.host,
                    ),
                    (
                        self.lpsz_user_name,
                        &mut self.dw_user_name_length,
                        &parsed.user,
                    ),
                    (
                        self.lpsz_password,
                        &mut self.dw_password_length,
                        &parsed.password,
                    ),
                    (
                        self.lpsz_url_path,
                        &mut self.dw_url_path_length,
                        &parsed.path,
                    ),
                    (
                        self.lpsz_extra_info,
                        &mut self.dw_extra_info_length,
                        &parsed.extra_info,
                    ),
                ];
                for (buf_ptr, len_field, range) in pairs {
                    if !buf_ptr.is_null() {
                        let needed = range.len() + 1;
                        if (*len_field as usize) < needed {
                            *len_field = needed as u32;
                            insufficient = true;
                        }
                    }
                }
                insufficient
            }

            unsafe fn apply_parsed(
                &mut self,
                base_url: *const $unit,
                units: &[$unit],
                parsed: &ParsedUrlRanges,
            ) {
                let fields = [
                    (
                        &mut self.lpsz_scheme,
                        &mut self.dw_scheme_length,
                        &parsed.scheme,
                    ),
                    (
                        &mut self.lpsz_host_name,
                        &mut self.dw_host_name_length,
                        &parsed.host,
                    ),
                    (
                        &mut self.lpsz_user_name,
                        &mut self.dw_user_name_length,
                        &parsed.user,
                    ),
                    (
                        &mut self.lpsz_password,
                        &mut self.dw_password_length,
                        &parsed.password,
                    ),
                    (
                        &mut self.lpsz_url_path,
                        &mut self.dw_url_path_length,
                        &parsed.path,
                    ),
                    (
                        &mut self.lpsz_extra_info,
                        &mut self.dw_extra_info_length,
                        &parsed.extra_info,
                    ),
                ];
                for (ptr_field, len_field, range) in fields {
                    // SAFETY: Caller pre-validated copy buffers and source URL bounds.
                    unsafe { apply_url_component(base_url, units, range, ptr_field, len_field) };
                }
                self.n_scheme = parsed.n_scheme;
                self.n_port = parsed.n_port;
            }
        }
    };
}

impl_url_components!(URL_COMPONENTSA, u8);
impl_url_components!(URL_COMPONENTSW, u16);

/// Component ranges parsed from a WinINet URL string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrlRanges {
    pub n_scheme: i32,
    pub n_port: u16,
    pub scheme: Range<usize>,
    pub host: Range<usize>,
    pub user: Range<usize>,
    pub password: Range<usize>,
    pub path: Range<usize>,
    pub extra_info: Range<usize>,
}

fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    let addr = ptr as usize;
    let size = size_of::<T>().max(1);
    addr >= MIN_VALID_GUEST_PTR
        && addr
            .checked_add(size)
            .is_some_and(|end| end <= MAX_GUEST_USER_ADDR)
}

fn is_valid_guest_range<T>(ptr: *const T, count: usize) -> bool {
    if !is_valid_guest_ptr(ptr) {
        return false;
    }
    let Some(byte_len) = count.checked_mul(size_of::<T>()) else {
        return false;
    };
    (ptr as usize)
        .checked_add(byte_len)
        .is_some_and(|end| end <= MAX_GUEST_USER_ADDR)
}

unsafe fn read_optional_str<T: CharUnit>(
    ptr: *const T,
    max_units: usize,
) -> Result<Option<String>, ()> {
    if ptr.is_null() {
        return Ok(None);
    }
    if !is_valid_guest_ptr(ptr) {
        return Err(());
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: `ptr` passed `is_valid_guest_ptr`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == T::ZERO {
            break;
        }
        units.push(u);
    }
    Ok(Some(T::decode_lossy(&units)))
}

unsafe fn read_required_str<T: CharUnit>(ptr: *const T, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: `ptr` passed `is_valid_guest_ptr`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == T::ZERO {
            break;
        }
        units.push(u);
    }
    Some(T::decode_lossy(&units))
}

unsafe fn read_len_or_nul_str<T: CharUnit>(ptr: *const T, len: u32) -> String {
    let mut units = Vec::new();
    if len == u32::MAX {
        for i in 0..MAX_STRING_UNITS {
            // SAFETY: Caller validated `ptr` with `is_valid_guest_ptr`.
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == T::ZERO {
                break;
            }
            units.push(u);
        }
    } else {
        let count = (len as usize).min(MAX_STRING_UNITS);
        for i in 0..count {
            // SAFETY: Caller validated `ptr` with `is_valid_guest_ptr`.
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == T::ZERO {
                break;
            }
            units.push(u);
        }
    }
    T::decode_lossy(&units)
}

unsafe fn read_optional_str_array<T: CharUnit>(arr: *const *const T) -> Result<Vec<String>, ()> {
    if arr.is_null() {
        return Ok(Vec::new());
    }
    if !is_valid_guest_ptr(arr) {
        return Err(());
    }
    let mut out = Vec::new();
    for i in 0..MAX_ACCEPT_TYPES {
        // SAFETY: `arr` passed `is_valid_guest_ptr`.
        let item_ptr = unsafe { ptr::read_unaligned(arr.add(i)) };
        if item_ptr.is_null() {
            break;
        }
        // SAFETY: `read_optional_str` checks `is_valid_guest_ptr`.
        let Some(item) = (unsafe { read_optional_str(item_ptr, MAX_STRING_UNITS)? }) else {
            break;
        };
        out.push(item);
    }
    Ok(out)
}

unsafe fn read_url_units<T: CharUnit>(
    lpsz_url: *const T,
    dw_url_length: u32,
) -> Result<Vec<T>, u32> {
    let mut units = Vec::new();
    if dw_url_length == 0 {
        for i in 0..MAX_URL_UNITS {
            // SAFETY: Caller validated `lpsz_url` with `is_valid_guest_ptr`.
            let u = unsafe { ptr::read_unaligned(lpsz_url.add(i)) };
            if u == T::ZERO {
                if units.is_empty() {
                    return Err(ERROR_INTERNET_INVALID_URL);
                }
                return Ok(units);
            }
            units.push(u);
        }
        return Err(ERROR_INTERNET_INVALID_URL);
    }
    if (dw_url_length as usize) > MAX_URL_UNITS
        || !is_valid_guest_range(lpsz_url, dw_url_length as usize)
    {
        return Err(ERROR_INTERNET_INVALID_URL);
    }
    units.reserve(dw_url_length as usize);
    for i in 0..(dw_url_length as usize) {
        // SAFETY: Caller validated `lpsz_url` with `is_valid_guest_ptr`.
        let u = unsafe { ptr::read_unaligned(lpsz_url.add(i)) };
        if u == T::ZERO {
            return Err(ERROR_INTERNET_INVALID_URL);
        }
        units.push(u);
    }
    Ok(units)
}

fn find_scheme_separator<T: CharUnit>(units: &[T]) -> Option<usize> {
    let colon = T::from_ascii(b':');
    let slash = T::from_ascii(b'/');
    units
        .windows(3)
        .position(|w| w[0] == colon && w[1] == slash && w[2] == slash)
}

fn is_valid_scheme_unit<T: CharUnit>(u: T) -> bool {
    let Some(b) = u.to_ascii() else {
        return false;
    };
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')
}

fn eq_ascii_ignore_case<T: CharUnit>(units: &[T], ascii: &[u8]) -> bool {
    if units.len() != ascii.len() {
        return false;
    }
    units
        .iter()
        .zip(ascii.iter())
        .all(|(&u, &a)| u.to_ascii().is_some_and(|b| b.eq_ignore_ascii_case(&a)))
}

fn parse_port_units<T: CharUnit>(units: &[T], default_port: u16) -> Result<u16, u32> {
    if units.is_empty() {
        return Ok(default_port);
    }
    let mut acc: u32 = 0;
    for &u in units {
        let Some(b) = u.to_ascii() else {
            return Err(ERROR_INTERNET_INVALID_URL);
        };
        if !b.is_ascii_digit() {
            return Err(ERROR_INTERNET_INVALID_URL);
        }
        acc = acc * 10 + u32::from(b - b'0');
        if acc > u32::from(u16::MAX) {
            return Err(ERROR_INTERNET_INVALID_URL);
        }
    }
    Ok(acc as u16)
}

fn is_valid_host_units<T: CharUnit>(units: &[T]) -> bool {
    if units.is_empty() {
        return false;
    }
    let slash = T::from_ascii(b'/');
    let backslash = T::from_ascii(b'\\');
    let del = T::from_ascii(0x7F);
    let question = T::from_ascii(b'?');
    let hash = T::from_ascii(b'#');
    let at = T::from_ascii(b'@');
    for &u in units {
        if u.is_ctrl_or_space() || u == del {
            return false;
        }
        if u == slash || u == backslash || u == question || u == hash || u == at {
            return false;
        }
    }
    true
}

/// Pure-Rust WinINet ASCII/UTF-8 URL parser (`InternetCrackUrlA`).
pub fn parse_url_a(bytes: &[u8], dw_flags: u32) -> Result<ParsedUrlRanges, u32> {
    parse_url_units(bytes, dw_flags)
}

/// Pure-Rust WinINet UTF-16 URL parser (`InternetCrackUrlW`).
pub fn parse_url_w(units: &[u16], dw_flags: u32) -> Result<ParsedUrlRanges, u32> {
    parse_url_units(units, dw_flags)
}

fn parse_url_units<T: CharUnit>(units: &[T], dw_flags: u32) -> Result<ParsedUrlRanges, u32> {
    let Some(sep_idx) = find_scheme_separator(units) else {
        return Err(ERROR_INTERNET_INVALID_URL);
    };
    if sep_idx == 0 || !units[..sep_idx].iter().copied().all(is_valid_scheme_unit) {
        return Err(ERROR_INTERNET_INVALID_URL);
    }
    let scheme = 0..sep_idx;
    let (n_scheme, default_port) = if eq_ascii_ignore_case(&units[scheme.clone()], b"http") {
        (INTERNET_SCHEME_HTTP, INTERNET_DEFAULT_HTTP_PORT)
    } else if eq_ascii_ignore_case(&units[scheme.clone()], b"https") {
        (INTERNET_SCHEME_HTTPS, INTERNET_DEFAULT_HTTPS_PORT)
    } else {
        return Err(ERROR_INTERNET_UNRECOGNIZED_SCHEME);
    };

    let slash = T::from_ascii(b'/');
    let question = T::from_ascii(b'?');
    let hash = T::from_ascii(b'#');
    let at = T::from_ascii(b'@');
    let colon = T::from_ascii(b':');
    let lbracket = T::from_ascii(b'[');
    let rbracket = T::from_ascii(b']');

    let auth_start = sep_idx + 3;
    let auth_end = units[auth_start..]
        .iter()
        .position(|&u| u == slash || u == question || u == hash)
        .map_or(units.len(), |rel| auth_start + rel);
    let authority = &units[auth_start..auth_end];
    if authority.is_empty() {
        return Err(ERROR_INTERNET_INVALID_URL);
    }

    let (user, password, hostport_start) =
        if let Some(at_rel) = authority.iter().rposition(|&u| u == at) {
            if (dw_flags & ICU_REJECT_USERPWD) != 0 {
                return Err(ERROR_INTERNET_INVALID_URL);
            }
            let userinfo = &authority[..at_rel];
            let (u_range, p_range) =
                if let Some(colon_rel) = userinfo.iter().position(|&u| u == colon) {
                    (
                        auth_start..(auth_start + colon_rel),
                        (auth_start + colon_rel + 1)..(auth_start + at_rel),
                    )
                } else {
                    (auth_start..(auth_start + at_rel), 0..0)
                };
            (u_range, p_range, auth_start + at_rel + 1)
        } else {
            (0..0, 0..0, auth_start)
        };

    let hostport = &units[hostport_start..auth_end];
    if hostport.is_empty() {
        return Err(ERROR_INTERNET_INVALID_URL);
    }

    let (host, n_port) = if hostport[0] == lbracket {
        let Some(close_rel) = hostport.iter().position(|&u| u == rbracket) else {
            return Err(ERROR_INTERNET_INVALID_URL);
        };
        if close_rel <= 1 {
            return Err(ERROR_INTERNET_INVALID_URL);
        }
        let host_range = hostport_start..(hostport_start + close_rel + 1);
        let tail = &hostport[(close_rel + 1)..];
        let port = if tail.is_empty() {
            default_port
        } else if tail[0] == colon {
            parse_port_units(&tail[1..], default_port)?
        } else {
            return Err(ERROR_INTERNET_INVALID_URL);
        };
        (host_range, port)
    } else if let Some(colon_rel) = hostport.iter().position(|&u| u == colon) {
        let host_range = hostport_start..(hostport_start + colon_rel);
        let port = parse_port_units(&hostport[(colon_rel + 1)..], default_port)?;
        (host_range, port)
    } else {
        (hostport_start..auth_end, default_port)
    };

    if !is_valid_host_units(&units[host.clone()]) {
        return Err(ERROR_INTERNET_INVALID_URL);
    }

    let (path, extra_info) = if let Some(extra_rel) = units[auth_end..]
        .iter()
        .position(|&u| u == question || u == hash)
    {
        let extra_start = auth_end + extra_rel;
        (auth_end..extra_start, extra_start..units.len())
    } else {
        (auth_end..units.len(), 0..0)
    };

    Ok(ParsedUrlRanges {
        n_scheme,
        n_port,
        scheme,
        host,
        user,
        password,
        path,
        extra_info,
    })
}

unsafe fn apply_url_component<T: CharUnit>(
    lpsz_url: *const T,
    units: &[T],
    range: &Range<usize>,
    ptr_field: &mut *mut T,
    len_field: &mut u32,
) {
    if ptr_field.is_null() {
        if *len_field == 0 {
            return;
        }
        if range.is_empty() {
            *ptr_field = ptr::null_mut();
            *len_field = 0;
        } else {
            // SAFETY: `range.start < units.len()` and `lpsz_url` spans `units.len()` units.
            *ptr_field = unsafe { lpsz_url.add(range.start).cast_mut() };
            *len_field = range.len() as u32;
        }
        return;
    }

    let dst = *ptr_field;
    for (i, &u) in units[range.clone()].iter().enumerate() {
        // SAFETY: Caller pre-checked `dst` has at least `range.len() + 1` units.
        unsafe { ptr::write_unaligned(dst.add(i), u) };
    }
    // SAFETY: Write trailing NUL terminator inside caller buffer.
    unsafe { ptr::write_unaligned(dst.add(range.len()), T::ZERO) };
    *len_field = range.len() as u32;
}

#[derive(Debug, Clone, Copy)]
struct WinInetTimeouts {
    connect_ms: u32,
    send_ms: u32,
    receive_ms: u32,
}

impl Default for WinInetTimeouts {
    fn default() -> Self {
        Self {
            connect_ms: 5_000,
            send_ms: 5_000,
            receive_ms: 5_000,
        }
    }
}

fn u32_from_opt_bytes(bytes: &[u8]) -> u32 {
    if bytes.len() >= 4 {
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    } else {
        0
    }
}

fn apply_timeouts_from_options(timeouts: &mut WinInetTimeouts, opts: &BTreeMap<u32, Vec<u8>>) {
    if let Some(b) = opts.get(&INTERNET_OPTION_CONNECT_TIMEOUT) {
        if b.len() >= 4 {
            timeouts.connect_ms = u32_from_opt_bytes(b);
        }
    }
    if let Some(b) = opts.get(&INTERNET_OPTION_SEND_TIMEOUT) {
        if b.len() >= 4 {
            timeouts.send_ms = u32_from_opt_bytes(b);
        }
    }
    if let Some(b) = opts.get(&INTERNET_OPTION_RECEIVE_TIMEOUT) {
        if b.len() >= 4 {
            timeouts.receive_ms = u32_from_opt_bytes(b);
        }
    }
}

fn timeouts_from_options(opts: &BTreeMap<u32, Vec<u8>>) -> WinInetTimeouts {
    let mut t = WinInetTimeouts::default();
    apply_timeouts_from_options(&mut t, opts);
    t
}

fn security_flags_from_options(opts: &BTreeMap<u32, Vec<u8>>) -> u32 {
    opts.get(&INTERNET_OPTION_SECURITY_FLAGS)
        .map(|b| u32_from_opt_bytes(b))
        .unwrap_or(0)
}

fn x509_verify_options_from_flags(sec_flags: u32) -> X509VerifyOptions {
    X509VerifyOptions {
        ignore_unknown_ca: (sec_flags & SECURITY_FLAG_IGNORE_UNKNOWN_CA) != 0,
        ignore_cn_invalid: (sec_flags & SECURITY_FLAG_IGNORE_CERT_CN_INVALID) != 0,
        ignore_date_invalid: (sec_flags & SECURITY_FLAG_IGNORE_CERT_DATE_INVALID) != 0,
    }
}

fn map_tls_error_to_wininet(err: &Tls13Error) -> (u32, String) {
    let msg = format!("{err:?}");
    let code = match err {
        Tls13Error::InvalidCertificate(reason) => {
            let lower = reason.to_ascii_lowercase();
            if lower.contains("expired") || lower.contains("not yet valid") {
                ERROR_INTERNET_SEC_CERT_DATE_INVALID
            } else if lower.contains("hostname")
                || lower.contains("san")
                || lower.contains("common name")
                || lower.contains("ip ")
                || lower.contains("mismatch")
            {
                ERROR_INTERNET_SEC_CERT_CN_INVALID
            } else if lower.contains("untrusted")
                || lower.contains("ca ")
                || lower.contains("issuer")
                || lower.contains("signature")
            {
                ERROR_INTERNET_INVALID_CA
            } else {
                ERROR_INTERNET_SECURITY_CHANNEL_ERROR
            }
        }
        _ => ERROR_INTERNET_SECURITY_CHANNEL_ERROR,
    };
    (code, msg)
}

fn resolve_loopback_addr(host: &str, port: u16) -> Option<SocketAddr> {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") {
        return Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port));
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let ip = unbracketed.parse::<IpAddr>().ok()?;
    if ip.is_loopback() {
        Some(SocketAddr::new(ip, port))
    } else {
        None
    }
}

fn connect_loopback_stream(
    server_name: &str,
    server_port: u16,
    timeouts: WinInetTimeouts,
) -> std::io::Result<TcpStream> {
    let addr = resolve_loopback_addr(server_name, server_port).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "non-loopback host")
    })?;
    let connect_timeout = Duration::from_millis(timeouts.connect_ms.clamp(100, 30_000) as u64);
    let stream = TcpStream::connect_timeout(&addr, connect_timeout).or_else(|e| {
        if server_name.eq_ignore_ascii_case("localhost") && addr.is_ipv4() {
            TcpStream::connect_timeout(
                &SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), server_port),
                connect_timeout,
            )
        } else {
            Err(e)
        }
    })?;
    if timeouts.receive_ms > 0 {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(
            timeouts.receive_ms.clamp(100, 30_000) as u64,
        )));
    }
    if timeouts.send_ms > 0 {
        let _ = stream.set_write_timeout(Some(Duration::from_millis(
            timeouts.send_ms.clamp(100, 30_000) as u64,
        )));
    }
    Ok(stream)
}

fn append_parsed_headers(out: &mut Vec<(String, String)>, raw: &str) {
    for line in raw.split(['\r', '\n']) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            out.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
}

fn format_http11_request(
    server_name: &str,
    server_port: u16,
    default_port: u16,
    user_agent: Option<&str>,
    req: &RequestHandle,
    send_headers: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let path = if req.object_name.is_empty() {
        "/"
    } else {
        req.object_name.as_str()
    };
    let host_header = if server_name.contains(':') && !server_name.starts_with('[') {
        format!("[{server_name}]:{server_port}")
    } else if server_port == default_port {
        server_name.to_owned()
    } else {
        format!("{server_name}:{server_port}")
    };

    let mut header_lines: Vec<(String, String)> = Vec::new();
    for (_, raw) in &req.headers {
        append_parsed_headers(&mut header_lines, raw);
    }
    if let Some(extra) = send_headers {
        append_parsed_headers(&mut header_lines, extra);
    }
    let has_header = |name: &str| {
        header_lines
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case(name))
    };

    let mut wire = Vec::with_capacity(256 + body.len());
    wire.extend_from_slice(format!("{} {} {}\r\n", req.verb, path, req.version).as_bytes());
    if !has_header("host") {
        wire.extend_from_slice(format!("Host: {host_header}\r\n").as_bytes());
    }
    if !has_header("user-agent") {
        if let Some(ua) = user_agent {
            if !ua.is_empty() {
                wire.extend_from_slice(format!("User-Agent: {ua}\r\n").as_bytes());
            }
        }
    }
    if !has_header("content-length") && !body.is_empty() {
        wire.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    if !has_header("connection") {
        wire.extend_from_slice(b"Connection: close\r\n");
    }
    for (k, v) in &header_lines {
        wire.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(body);
    wire
}

const MAX_WININET_HEADER_BYTES: usize = 64 * 1024;
const MAX_WININET_HEADERS: usize = 512;
const MAX_WININET_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_WININET_CHUNK_LINE_BYTES: usize = 64 * 1024;

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> std::io::Result<String> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes as u64).saturating_add(1))
        .read_until(b'\n', &mut buf)?;
    if n > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HTTP line exceeded size cap",
        ));
    }
    String::from_utf8(buf)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid UTF-8 in HTTP"))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut trailer_count = 0usize;
    loop {
        let size_line = read_bounded_line(reader, MAX_WININET_CHUNK_LINE_BYTES)?;
        if size_line.is_empty() {
            break;
        }
        let hex = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_size = usize::from_str_radix(hex, 16)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad chunk size"))?;
        if chunk_size == 0 {
            loop {
                let trailer = read_bounded_line(reader, MAX_WININET_CHUNK_LINE_BYTES)?;
                if trailer.is_empty() || trailer.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
                trailer_count += 1;
                if trailer_count > MAX_WININET_HEADERS {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "too many HTTP trailers",
                    ));
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > MAX_WININET_BODY_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "chunked body too large",
            ));
        }
        let start = out.len();
        reader
            .by_ref()
            .take(chunk_size as u64)
            .read_to_end(&mut out)?;
        if out.len().saturating_sub(start) != chunk_size {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated HTTP chunked body",
            ));
        }
        let _ = read_bounded_line(reader, MAX_WININET_CHUNK_LINE_BYTES)?;
    }
    Ok(out)
}

fn parse_http11_response<R: BufRead>(reader: &mut R) -> std::io::Result<HttpResponseData> {
    let status_line = read_bounded_line(reader, MAX_WININET_HEADER_BYTES)?;
    let mut header_bytes_used = status_line.len();
    let trimmed_status = status_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed_status.splitn(3, ' ');
    let version = parts.next().unwrap_or("HTTP/1.1").to_owned();
    let status_code = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad status code"))?;
    let status_text = parts.next().unwrap_or("").to_owned();

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let rem_budget = MAX_WININET_HEADER_BYTES.saturating_sub(header_bytes_used);
        if rem_budget == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HTTP response head too large",
            ));
        }
        let line = read_bounded_line(reader, rem_budget)?;
        if line.is_empty() {
            break;
        }
        header_bytes_used = header_bytes_used.saturating_add(line.len());
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if headers.len() >= MAX_WININET_HEADERS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "too many HTTP response headers",
            ));
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-length") {
                if !val.bytes().all(|b| b.is_ascii_digit()) || val.is_empty() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "invalid content-length header",
                    ));
                }
                let parsed = val.parse::<usize>().map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "invalid content-length header",
                    )
                })?;
                if content_length
                    .replace(parsed)
                    .is_some_and(|prev| prev != parsed)
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "conflicting content-length headers",
                    ));
                }
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.push((key, val));
        }
    }

    if is_chunked && content_length.is_some() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "response combines transfer encoding and content length",
        ));
    }

    let resp_body = if is_chunked {
        read_chunked_body(reader)?
    } else if let Some(len) = content_length {
        if len > MAX_WININET_BODY_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "response body too large",
            ));
        }
        let mut buf = Vec::with_capacity(len.min(64 * 1024));
        reader.by_ref().take(len as u64).read_to_end(&mut buf)?;
        if buf.len() != len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated HTTP response body",
            ));
        }
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take(MAX_WININET_BODY_BYTES as u64)
            .read_to_end(&mut buf)?;
        buf
    };

    Ok(HttpResponseData {
        version,
        status_code,
        status_text,
        headers,
        body: resp_body,
        read_pos: 0,
    })
}

/// Offline WinINet HTTP/1.1 response parser entry point returning `(status_code, header_count, body_len)`.
pub fn parse_http11_response_bytes(bytes: &[u8]) -> std::io::Result<(u32, usize, usize)> {
    let mut cursor = std::io::Cursor::new(bytes);
    let resp = parse_http11_response(&mut cursor)?;
    Ok((resp.status_code, resp.headers.len(), resp.body.len()))
}

#[allow(clippy::too_many_arguments)]
fn perform_loopback_https_request(
    server_name: &str,
    server_port: u16,
    user_agent: Option<&str>,
    req: &RequestHandle,
    send_headers: Option<&str>,
    body: &[u8],
    trust_store: Tls13TrustStore,
    verify_options: X509VerifyOptions,
    timeouts: WinInetTimeouts,
) -> Result<HttpResponseData, (u32, String)> {
    let mut stream = connect_loopback_stream(server_name, server_port, timeouts)
        .map_err(|e| (ERROR_INTERNET_CANNOT_CONNECT, e.to_string()))?;

    let mut tls_cfg = Tls13ClientConfig::new(server_name);
    tls_cfg.trust_store = trust_store;
    tls_cfg.verify_options = verify_options;
    tls_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let mut bridge = SchannelTlsBridge::new(tls_cfg);

    let step0 = bridge
        .initialize_step(&[])
        .map_err(|e| map_tls_error_to_wininet(&e))?;
    if !step0.output_token.is_empty() {
        stream
            .write_all(&step0.output_token)
            .and_then(|()| stream.flush())
            .map_err(|e| (ERROR_INTERNET_CANNOT_CONNECT, e.to_string()))?;
    }

    let mut io_buf = [0u8; 8192];
    let mut handshake_status = step0.status;
    while handshake_status != SchannelStepStatus::Complete {
        let n = stream
            .read(&mut io_buf)
            .map_err(|e| (ERROR_INTERNET_CANNOT_CONNECT, e.to_string()))?;
        if n == 0 {
            return Err((
                ERROR_INTERNET_SECURITY_CHANNEL_ERROR,
                "peer closed during TLS 1.3 handshake".to_owned(),
            ));
        }
        let step = bridge
            .initialize_step(&io_buf[..n])
            .map_err(|e| map_tls_error_to_wininet(&e))?;
        handshake_status = step.status;
        if !step.output_token.is_empty() {
            stream
                .write_all(&step.output_token)
                .and_then(|()| stream.flush())
                .map_err(|e| (ERROR_INTERNET_CANNOT_CONNECT, e.to_string()))?;
        }
    }

    let wire = format_http11_request(
        server_name,
        server_port,
        INTERNET_DEFAULT_HTTPS_PORT,
        user_agent,
        req,
        send_headers,
        body,
    );
    let enc_req = bridge
        .encrypt_message(&wire)
        .map_err(|e| map_tls_error_to_wininet(&e))?;
    stream
        .write_all(&enc_req)
        .and_then(|()| stream.flush())
        .map_err(|e| (ERROR_INTERNET_CANNOT_CONNECT, e.to_string()))?;

    let mut plaintext = Vec::new();
    const MAX_RESP_BYTES: usize = 64 * 1024 * 1024;
    loop {
        let n = stream
            .read(&mut io_buf)
            .map_err(|e| (ERROR_INTERNET_CANNOT_CONNECT, e.to_string()))?;
        if n == 0 {
            break;
        }
        let out = bridge
            .decrypt_record_detailed(&io_buf[..n])
            .map_err(|e| map_tls_error_to_wininet(&e))?;
        if !out.outbound_records.is_empty() {
            let _ = stream
                .write_all(&out.outbound_records)
                .and_then(|()| stream.flush());
        }
        if !out.app_data.is_empty() {
            if plaintext.len().saturating_add(out.app_data.len()) > MAX_RESP_BYTES {
                return Err((
                    ERROR_INTERNET_CANNOT_CONNECT,
                    "response exceeded size cap".to_owned(),
                ));
            }
            plaintext.extend_from_slice(&out.app_data);
        }
        if out.close_notify_received {
            break;
        }
    }

    if bridge.client().state() == Tls13ClientState::Connected {
        if let Ok(cn) = bridge.build_close_notify() {
            let _ = stream.write_all(&cn).and_then(|()| stream.flush());
        }
    }

    let mut cursor = Cursor::new(plaintext);
    parse_http11_response(&mut cursor).map_err(|e| (ERROR_INTERNET_CANNOT_CONNECT, e.to_string()))
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_internet_get_connected_state(
    lpdw_flags: *mut u32,
    dw_reserved: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `LPDWORD` / `DWORD` parameters per `InternetGetConnectedState`.
    unsafe {
        default_os_ext()
            .wininet_ext
            .get_connected_state(lpdw_flags, dw_reserved)
    }
});

win64_abi_fn!(hle_internet_check_connection_a(
    lpsz_url: *const u8,
    dw_flags: u32,
    dw_reserved: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `LPCSTR` / `DWORD` parameters per `InternetCheckConnectionA`.
    unsafe {
        default_os_ext()
            .wininet_ext
            .check_connection_a(lpsz_url, dw_flags, dw_reserved)
    }
});

win64_abi_fn!(hle_internet_check_connection_w(
    lpsz_url: *const u16,
    dw_flags: u32,
    dw_reserved: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `LPCWSTR` / `DWORD` parameters per `InternetCheckConnectionW`.
    unsafe {
        default_os_ext()
            .wininet_ext
            .check_connection_w(lpsz_url, dw_flags, dw_reserved)
    }
});

win64_abi_fn!(hle_internet_open_a(
    lpsz_agent: *const u8,
    dw_access_type: u32,
    lpsz_proxy: *const u8,
    lpsz_proxy_bypass: *const u8,
    dw_flags: u32,
) -> usize {
    // SAFETY: Caller passes Win64 `LPCSTR` / `DWORD` parameters per `InternetOpenA`.
    unsafe {
        default_os_ext().wininet_ext.open_a(
            lpsz_agent,
            dw_access_type,
            lpsz_proxy,
            lpsz_proxy_bypass,
            dw_flags,
        )
    }
});

win64_abi_fn!(hle_internet_open_w(
    lpsz_agent: *const u16,
    dw_access_type: u32,
    lpsz_proxy: *const u16,
    lpsz_proxy_bypass: *const u16,
    dw_flags: u32,
) -> usize {
    // SAFETY: Caller passes Win64 `LPCWSTR` / `DWORD` parameters per `InternetOpenW`.
    unsafe {
        default_os_ext().wininet_ext.open_w(
            lpsz_agent,
            dw_access_type,
            lpsz_proxy,
            lpsz_proxy_bypass,
            dw_flags,
        )
    }
});

win64_abi_fn!(hle_internet_connect_a(
    h_internet: usize,
    lpsz_server_name: *const u8,
    n_server_port: u16,
    lpsz_user_name: *const u8,
    lpsz_password: *const u8,
    dw_service: u32,
    dw_flags: u32,
    dw_context: usize,
) -> usize {
    // SAFETY: Caller passes Win64 `InternetConnectA` parameters.
    unsafe {
        default_os_ext().wininet_ext.connect_a(
            h_internet,
            lpsz_server_name,
            n_server_port,
            lpsz_user_name,
            lpsz_password,
            dw_service,
            dw_flags,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_internet_connect_w(
    h_internet: usize,
    lpsz_server_name: *const u16,
    n_server_port: u16,
    lpsz_user_name: *const u16,
    lpsz_password: *const u16,
    dw_service: u32,
    dw_flags: u32,
    dw_context: usize,
) -> usize {
    // SAFETY: Caller passes Win64 `InternetConnectW` parameters.
    unsafe {
        default_os_ext().wininet_ext.connect_w(
            h_internet,
            lpsz_server_name,
            n_server_port,
            lpsz_user_name,
            lpsz_password,
            dw_service,
            dw_flags,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_http_open_request_a(
    h_connect: usize,
    lpsz_verb: *const u8,
    lpsz_object_name: *const u8,
    lpsz_version: *const u8,
    lpsz_referrer: *const u8,
    lplpsz_accept_types: *const *const u8,
    dw_flags: u32,
    dw_context: usize,
) -> usize {
    // SAFETY: Caller passes Win64 `HttpOpenRequestA` parameters.
    unsafe {
        default_os_ext().wininet_ext.open_request_a(
            h_connect,
            lpsz_verb,
            lpsz_object_name,
            lpsz_version,
            lpsz_referrer,
            lplpsz_accept_types,
            dw_flags,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_http_open_request_w(
    h_connect: usize,
    lpsz_verb: *const u16,
    lpsz_object_name: *const u16,
    lpsz_version: *const u16,
    lpsz_referrer: *const u16,
    lplpsz_accept_types: *const *const u16,
    dw_flags: u32,
    dw_context: usize,
) -> usize {
    // SAFETY: Caller passes Win64 `HttpOpenRequestW` parameters.
    unsafe {
        default_os_ext().wininet_ext.open_request_w(
            h_connect,
            lpsz_verb,
            lpsz_object_name,
            lpsz_version,
            lpsz_referrer,
            lplpsz_accept_types,
            dw_flags,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_internet_open_url_a(
    h_internet: usize,
    lpsz_url: *const u8,
    lpsz_headers: *const u8,
    dw_headers_length: u32,
    dw_flags: u32,
    dw_context: usize,
) -> usize {
    // SAFETY: Caller passes Win64 `InternetOpenUrlA` parameters.
    unsafe {
        default_os_ext().wininet_ext.open_url_a(
            h_internet,
            lpsz_url,
            lpsz_headers,
            dw_headers_length,
            dw_flags,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_internet_open_url_w(
    h_internet: usize,
    lpsz_url: *const u16,
    lpsz_headers: *const u16,
    dw_headers_length: u32,
    dw_flags: u32,
    dw_context: usize,
) -> usize {
    // SAFETY: Caller passes Win64 `InternetOpenUrlW` parameters.
    unsafe {
        default_os_ext().wininet_ext.open_url_w(
            h_internet,
            lpsz_url,
            lpsz_headers,
            dw_headers_length,
            dw_flags,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_http_add_request_headers_a(
    h_request: usize,
    lpsz_headers: *const u8,
    dw_headers_length: u32,
    dw_modifiers: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HttpAddRequestHeadersA` parameters.
    unsafe {
        default_os_ext().wininet_ext.add_request_headers_a(
            h_request,
            lpsz_headers,
            dw_headers_length,
            dw_modifiers,
        )
    }
});

win64_abi_fn!(hle_http_add_request_headers_w(
    h_request: usize,
    lpsz_headers: *const u16,
    dw_headers_length: u32,
    dw_modifiers: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HttpAddRequestHeadersW` parameters.
    unsafe {
        default_os_ext().wininet_ext.add_request_headers_w(
            h_request,
            lpsz_headers,
            dw_headers_length,
            dw_modifiers,
        )
    }
});

win64_abi_fn!(hle_http_send_request_a(
    h_request: usize,
    lpsz_headers: *const u8,
    dw_headers_length: u32,
    lp_optional: *const c_void,
    dw_optional_length: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HttpSendRequestA` parameters.
    unsafe {
        default_os_ext().wininet_ext.send_request_a(
            h_request,
            lpsz_headers,
            dw_headers_length,
            lp_optional,
            dw_optional_length,
        )
    }
});

win64_abi_fn!(hle_http_send_request_w(
    h_request: usize,
    lpsz_headers: *const u16,
    dw_headers_length: u32,
    lp_optional: *const c_void,
    dw_optional_length: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HttpSendRequestW` parameters.
    unsafe {
        default_os_ext().wininet_ext.send_request_w(
            h_request,
            lpsz_headers,
            dw_headers_length,
            lp_optional,
            dw_optional_length,
        )
    }
});

win64_abi_fn!(hle_http_query_info_a(
    h_request: usize,
    dw_info_level: u32,
    lp_buffer: *mut c_void,
    lpdw_buffer_length: *mut u32,
    lpdw_index: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HttpQueryInfoA` parameters.
    unsafe {
        default_os_ext().wininet_ext.query_info_a(
            h_request,
            dw_info_level,
            lp_buffer,
            lpdw_buffer_length,
            lpdw_index,
        )
    }
});

win64_abi_fn!(hle_http_query_info_w(
    h_request: usize,
    dw_info_level: u32,
    lp_buffer: *mut c_void,
    lpdw_buffer_length: *mut u32,
    lpdw_index: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HttpQueryInfoW` parameters.
    unsafe {
        default_os_ext().wininet_ext.query_info_w(
            h_request,
            dw_info_level,
            lp_buffer,
            lpdw_buffer_length,
            lpdw_index,
        )
    }
});

win64_abi_fn!(hle_internet_query_data_available(
    h_file: usize,
    lpdw_number_of_bytes_available: *mut u32,
    dw_flags: u32,
    dw_context: usize,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetQueryDataAvailable` parameters.
    unsafe {
        default_os_ext().wininet_ext.query_data_available(
            h_file,
            lpdw_number_of_bytes_available,
            dw_flags,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_internet_read_file(
    h_file: usize,
    lp_buffer: *mut c_void,
    dw_number_of_bytes_to_read: u32,
    lpdw_number_of_bytes_read: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetReadFile` parameters.
    unsafe {
        default_os_ext().wininet_ext.read_file(
            h_file,
            lp_buffer,
            dw_number_of_bytes_to_read,
            lpdw_number_of_bytes_read,
        )
    }
});

win64_abi_fn!(hle_internet_set_option_a(
    h_internet: usize,
    dw_option: u32,
    lp_buffer: *const c_void,
    dw_buffer_length: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetSetOptionA` parameters.
    unsafe {
        default_os_ext().wininet_ext.set_option_a(
            h_internet,
            dw_option,
            lp_buffer,
            dw_buffer_length,
        )
    }
});

win64_abi_fn!(hle_internet_set_option_w(
    h_internet: usize,
    dw_option: u32,
    lp_buffer: *const c_void,
    dw_buffer_length: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetSetOptionW` parameters.
    unsafe {
        default_os_ext().wininet_ext.set_option_w(
            h_internet,
            dw_option,
            lp_buffer,
            dw_buffer_length,
        )
    }
});

win64_abi_fn!(hle_internet_query_option_a(
    h_internet: usize,
    dw_option: u32,
    lp_buffer: *mut c_void,
    lpdw_buffer_length: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetQueryOptionA` parameters.
    unsafe {
        default_os_ext().wininet_ext.query_option_a(
            h_internet,
            dw_option,
            lp_buffer,
            lpdw_buffer_length,
        )
    }
});

win64_abi_fn!(hle_internet_query_option_w(
    h_internet: usize,
    dw_option: u32,
    lp_buffer: *mut c_void,
    lpdw_buffer_length: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetQueryOptionW` parameters.
    unsafe {
        default_os_ext().wininet_ext.query_option_w(
            h_internet,
            dw_option,
            lp_buffer,
            lpdw_buffer_length,
        )
    }
});

win64_abi_fn!(hle_internet_close_handle(h_internet: usize) -> i32 {
    default_os_ext().wininet_ext.close_handle(h_internet)
});

win64_abi_fn!(hle_internet_crack_url_a(
    lpsz_url: *const u8,
    dw_url_length: u32,
    dw_flags: u32,
    lp_url_components: *mut URL_COMPONENTSA,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetCrackUrlA` parameters.
    unsafe {
        default_os_ext().wininet_ext.crack_url_a(
            lpsz_url,
            dw_url_length,
            dw_flags,
            lp_url_components,
        )
    }
});

win64_abi_fn!(hle_internet_crack_url_w(
    lpsz_url: *const u16,
    dw_url_length: u32,
    dw_flags: u32,
    lp_url_components: *mut URL_COMPONENTSW,
) -> i32 {
    // SAFETY: Caller passes Win64 `InternetCrackUrlW` parameters.
    unsafe {
        default_os_ext().wininet_ext.crack_url_w(
            lpsz_url,
            dw_url_length,
            dw_flags,
            lp_url_components,
        )
    }
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "InternetGetConnectedState" => hle_internet_get_connected_state as *const () as usize,
        "InternetCheckConnectionA" => hle_internet_check_connection_a as *const () as usize,
        "InternetCheckConnectionW" => hle_internet_check_connection_w as *const () as usize,
        "InternetOpenA" => hle_internet_open_a as *const () as usize,
        "InternetOpenW" => hle_internet_open_w as *const () as usize,
        "InternetConnectA" => hle_internet_connect_a as *const () as usize,
        "InternetConnectW" => hle_internet_connect_w as *const () as usize,
        "HttpOpenRequestA" => hle_http_open_request_a as *const () as usize,
        "HttpOpenRequestW" => hle_http_open_request_w as *const () as usize,
        "InternetOpenUrlA" => hle_internet_open_url_a as *const () as usize,
        "InternetOpenUrlW" => hle_internet_open_url_w as *const () as usize,
        "HttpAddRequestHeadersA" => hle_http_add_request_headers_a as *const () as usize,
        "HttpAddRequestHeadersW" => hle_http_add_request_headers_w as *const () as usize,
        "HttpSendRequestA" => hle_http_send_request_a as *const () as usize,
        "HttpSendRequestW" => hle_http_send_request_w as *const () as usize,
        "HttpQueryInfoA" => hle_http_query_info_a as *const () as usize,
        "HttpQueryInfoW" => hle_http_query_info_w as *const () as usize,
        "InternetQueryDataAvailable" => hle_internet_query_data_available as *const () as usize,
        "InternetReadFile" => hle_internet_read_file as *const () as usize,
        "InternetSetOptionA" => hle_internet_set_option_a as *const () as usize,
        "InternetSetOptionW" => hle_internet_set_option_w as *const () as usize,
        "InternetQueryOptionA" => hle_internet_query_option_a as *const () as usize,
        "InternetQueryOptionW" => hle_internet_query_option_w as *const () as usize,
        "InternetCloseHandle" => hle_internet_close_handle as *const () as usize,
        "InternetCrackUrlA" => hle_internet_crack_url_a as *const () as usize,
        "InternetCrackUrlW" => hle_internet_crack_url_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export, Win64OsExtContext};
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_loader::ImportSymbol;
    use std::mem::{align_of, offset_of};
    use std::sync::atomic::AtomicU32 as TestAtomicU32;
    use std::sync::MutexGuard;

    static WININET_ABI_TEST_LOCK: Mutex<()> = Mutex::new(());
    static HOOK_LAST_ERROR: TestAtomicU32 = TestAtomicU32::new(0);

    fn test_last_error_hook(code: u32) {
        HOOK_LAST_ERROR.store(code, Ordering::SeqCst);
    }

    struct ScopedDefaultWinInetGuard<'a> {
        _os_ext_lock: MutexGuard<'static, ()>,
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> ScopedDefaultWinInetGuard<'a> {
        fn acquire() -> Self {
            let os_ext_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
            let lock = WININET_ABI_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ext = &default_os_ext().wininet_ext;
            ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
            ext.attach_last_error_setter(Some(test_last_error_hook));
            Self {
                _os_ext_lock: os_ext_lock,
                _lock: lock,
            }
        }
    }

    impl Drop for ScopedDefaultWinInetGuard<'_> {
        fn drop(&mut self) {
            default_os_ext().wininet_ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
        }
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn utf16_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn utf16_raw(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    fn ansi_z(s: &str) -> Vec<u8> {
        s.as_bytes()
            .iter()
            .copied()
            .chain(std::iter::once(0))
            .collect()
    }

    fn ansi_raw(s: &str) -> Vec<u8> {
        s.as_bytes().to_vec()
    }

    unsafe fn decode_wstr_n(ptr: *const u16, len: u32) -> String {
        if ptr.is_null() || len == 0 {
            return String::new();
        }
        let mut units = Vec::with_capacity(len as usize);
        for i in 0..(len as usize) {
            units.push(unsafe { ptr::read_unaligned(ptr.add(i)) });
        }
        String::from_utf16_lossy(&units)
    }

    unsafe fn decode_wstr_z(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut units = Vec::new();
        let mut i = 0;
        loop {
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            units.push(u);
            i += 1;
        }
        String::from_utf16_lossy(&units)
    }

    unsafe fn decode_astr_n(ptr: *const u8, len: u32) -> String {
        if ptr.is_null() || len == 0 {
            return String::new();
        }
        let mut bytes = Vec::with_capacity(len as usize);
        for i in 0..(len as usize) {
            bytes.push(unsafe { ptr::read_unaligned(ptr.add(i)) });
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    unsafe fn decode_astr_z(ptr: *const u8) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut bytes = Vec::new();
        let mut i = 0;
        loop {
            let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if b == 0 {
                break;
            }
            bytes.push(b);
            i += 1;
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[test]
    fn win64_struct_sizes_and_offsets_match_windows_sdk() {
        assert_eq!(size_of::<URL_COMPONENTSA>(), 104);
        assert_eq!(align_of::<URL_COMPONENTSA>(), 8);
        assert_eq!(offset_of!(URL_COMPONENTSA, dw_struct_size), 0);
        assert_eq!(offset_of!(URL_COMPONENTSA, lpsz_scheme), 8);
        assert_eq!(offset_of!(URL_COMPONENTSA, dw_scheme_length), 16);
        assert_eq!(offset_of!(URL_COMPONENTSA, n_scheme), 20);
        assert_eq!(offset_of!(URL_COMPONENTSA, lpsz_host_name), 24);
        assert_eq!(offset_of!(URL_COMPONENTSA, dw_host_name_length), 32);
        assert_eq!(offset_of!(URL_COMPONENTSA, n_port), 36);
        assert_eq!(offset_of!(URL_COMPONENTSA, lpsz_user_name), 40);
        assert_eq!(offset_of!(URL_COMPONENTSA, dw_user_name_length), 48);
        assert_eq!(offset_of!(URL_COMPONENTSA, lpsz_password), 56);
        assert_eq!(offset_of!(URL_COMPONENTSA, dw_password_length), 64);
        assert_eq!(offset_of!(URL_COMPONENTSA, lpsz_url_path), 72);
        assert_eq!(offset_of!(URL_COMPONENTSA, dw_url_path_length), 80);
        assert_eq!(offset_of!(URL_COMPONENTSA, lpsz_extra_info), 88);
        assert_eq!(offset_of!(URL_COMPONENTSA, dw_extra_info_length), 96);

        assert_eq!(size_of::<URL_COMPONENTSW>(), 104);
        assert_eq!(align_of::<URL_COMPONENTSW>(), 8);
        assert_eq!(offset_of!(URL_COMPONENTSW, dw_struct_size), 0);
        assert_eq!(offset_of!(URL_COMPONENTSW, lpsz_scheme), 8);
        assert_eq!(offset_of!(URL_COMPONENTSW, dw_scheme_length), 16);
        assert_eq!(offset_of!(URL_COMPONENTSW, n_scheme), 20);
        assert_eq!(offset_of!(URL_COMPONENTSW, lpsz_host_name), 24);
        assert_eq!(offset_of!(URL_COMPONENTSW, dw_host_name_length), 32);
        assert_eq!(offset_of!(URL_COMPONENTSW, n_port), 36);
        assert_eq!(offset_of!(URL_COMPONENTSW, lpsz_user_name), 40);
        assert_eq!(offset_of!(URL_COMPONENTSW, dw_user_name_length), 48);
        assert_eq!(offset_of!(URL_COMPONENTSW, lpsz_password), 56);
        assert_eq!(offset_of!(URL_COMPONENTSW, dw_password_length), 64);
        assert_eq!(offset_of!(URL_COMPONENTSW, lpsz_url_path), 72);
        assert_eq!(offset_of!(URL_COMPONENTSW, dw_url_path_length), 80);
        assert_eq!(offset_of!(URL_COMPONENTSW, lpsz_extra_info), 88);
        assert_eq!(offset_of!(URL_COMPONENTSW, dw_extra_info_length), 96);
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_26_wininet_symbols() {
        let symbols = [
            "InternetGetConnectedState",
            "InternetCheckConnectionA",
            "InternetCheckConnectionW",
            "InternetOpenA",
            "InternetOpenW",
            "InternetConnectA",
            "InternetConnectW",
            "HttpOpenRequestA",
            "HttpOpenRequestW",
            "InternetOpenUrlA",
            "InternetOpenUrlW",
            "HttpAddRequestHeadersA",
            "HttpAddRequestHeadersW",
            "HttpSendRequestA",
            "HttpSendRequestW",
            "HttpQueryInfoA",
            "HttpQueryInfoW",
            "InternetQueryDataAvailable",
            "InternetReadFile",
            "InternetSetOptionA",
            "InternetSetOptionW",
            "InternetQueryOptionA",
            "InternetQueryOptionW",
            "InternetCloseHandle",
            "InternetCrackUrlA",
            "InternetCrackUrlW",
        ];
        assert_eq!(symbols.len(), 26);

        for sym in symbols {
            let import_sym = ImportSymbol::ByName {
                hint: 0,
                name: sym.to_owned(),
            };
            assert_eq!(
                classify_import("wininet.dll", &import_sym),
                ImportResolution::HleImplemented,
                "classify_import failed for {sym}"
            );
            assert_eq!(
                classify_win64_os_symbol("wininet", sym),
                Some(ImportResolution::HleImplemented),
                "classify_win64_os_symbol failed for {sym}"
            );
            assert!(
                lookup_win64_os_export("wininet.dll", sym).is_some(),
                "lookup_win64_os_export missing {sym}"
            );
        }
        assert_eq!(lookup_win64_os_export("wininet.dll", "InternetBogus"), None);
    }

    #[test]
    fn crack_url_w_pointer_slice_copy_and_errors() {
        let state = WinInetState::new();

        // Pointer-into-source mode (lpsz* == NULL, dw*Length != 0)
        let url_https = utf16_z("https://user:pass@api.example.com:8443/v1/items?page=2#top");
        let mut comp = URL_COMPONENTSW {
            dw_struct_size: size_of::<URL_COMPONENTSW>() as u32,
            dw_scheme_length: 1,
            dw_host_name_length: 1,
            dw_user_name_length: 1,
            dw_password_length: 1,
            dw_url_path_length: 1,
            dw_extra_info_length: 1,
            ..URL_COMPONENTSW::default()
        };
        let ok = unsafe { state.crack_url_w(url_https.as_ptr(), 0, 0, &mut comp) };
        assert_eq!(ok, 1);
        assert_eq!(state.last_error(), ERROR_SUCCESS);
        assert_eq!(comp.n_scheme, INTERNET_SCHEME_HTTPS);
        assert_eq!(comp.n_scheme, 4);
        assert_eq!(comp.n_port, 8443);
        unsafe {
            assert_eq!(
                decode_wstr_n(comp.lpsz_scheme, comp.dw_scheme_length),
                "https"
            );
            assert_eq!(
                decode_wstr_n(comp.lpsz_user_name, comp.dw_user_name_length),
                "user"
            );
            assert_eq!(
                decode_wstr_n(comp.lpsz_password, comp.dw_password_length),
                "pass"
            );
            assert_eq!(
                decode_wstr_n(comp.lpsz_host_name, comp.dw_host_name_length),
                "api.example.com"
            );
            assert_eq!(
                decode_wstr_n(comp.lpsz_url_path, comp.dw_url_path_length),
                "/v1/items"
            );
            assert_eq!(
                decode_wstr_n(comp.lpsz_extra_info, comp.dw_extra_info_length),
                "?page=2#top"
            );
        }

        // Copy mode with explicit URL length (not NUL-terminated) and default HTTP port 80
        let url_http = utf16_raw("HTTP://example.org:8080/hello?x=1");
        let mut scheme_buf = [0xFFFFu16; 16];
        let mut host_buf = [0xFFFFu16; 32];
        let mut path_buf = [0xFFFFu16; 32];
        let mut extra_buf = [0xFFFFu16; 32];
        let mut copy_comp = URL_COMPONENTSW {
            dw_struct_size: size_of::<URL_COMPONENTSW>() as u32,
            lpsz_scheme: scheme_buf.as_mut_ptr(),
            dw_scheme_length: scheme_buf.len() as u32,
            lpsz_host_name: host_buf.as_mut_ptr(),
            dw_host_name_length: host_buf.len() as u32,
            lpsz_url_path: path_buf.as_mut_ptr(),
            dw_url_path_length: path_buf.len() as u32,
            lpsz_extra_info: extra_buf.as_mut_ptr(),
            dw_extra_info_length: extra_buf.len() as u32,
            ..URL_COMPONENTSW::default()
        };
        let ok2 = unsafe {
            state.crack_url_w(url_http.as_ptr(), url_http.len() as u32, 0, &mut copy_comp)
        };
        assert_eq!(ok2, 1);
        assert_eq!(copy_comp.n_scheme, INTERNET_SCHEME_HTTP);
        assert_eq!(copy_comp.n_scheme, 3);
        assert_eq!(copy_comp.n_port, 8080);
        assert_eq!(copy_comp.dw_scheme_length, 4);
        assert_eq!(copy_comp.dw_host_name_length, 11);
        assert_eq!(copy_comp.dw_url_path_length, 6);
        assert_eq!(copy_comp.dw_extra_info_length, 4);
        unsafe {
            assert_eq!(decode_wstr_z(scheme_buf.as_ptr()), "HTTP");
            assert_eq!(decode_wstr_z(host_buf.as_ptr()), "example.org");
            assert_eq!(decode_wstr_z(path_buf.as_ptr()), "/hello");
            assert_eq!(decode_wstr_z(extra_buf.as_ptr()), "?x=1");
        }

        // Insufficient buffer in copy mode
        let url_small = utf16_z("http://example.com/path");
        let mut tiny_host = [0u16; 4];
        let mut small_comp = URL_COMPONENTSW {
            dw_struct_size: size_of::<URL_COMPONENTSW>() as u32,
            lpsz_host_name: tiny_host.as_mut_ptr(),
            dw_host_name_length: tiny_host.len() as u32,
            ..URL_COMPONENTSW::default()
        };
        assert_eq!(
            unsafe { state.crack_url_w(url_small.as_ptr(), 0, 0, &mut small_comp) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(small_comp.dw_host_name_length, 12);

        // Unrecognized scheme -> 12006
        let ftp_url = utf16_z("ftp://example.com/file");
        let mut ftp_comp = URL_COMPONENTSW::default();
        assert_eq!(
            unsafe { state.crack_url_w(ftp_url.as_ptr(), 0, 0, &mut ftp_comp) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INTERNET_UNRECOGNIZED_SCHEME);

        // Invalid URL -> 12005
        let bad_url = utf16_z("not_a_url");
        let mut bad_comp = URL_COMPONENTSW::default();
        assert_eq!(
            unsafe { state.crack_url_w(bad_url.as_ptr(), 0, 0, &mut bad_comp) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INTERNET_INVALID_URL);

        // Bad dwStructSize -> 87
        let mut bad_size = URL_COMPONENTSW {
            dw_struct_size: 16,
            ..URL_COMPONENTSW::default()
        };
        assert_eq!(
            unsafe { state.crack_url_w(url_small.as_ptr(), 0, 0, &mut bad_size) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn crack_url_a_pointer_slice_copy_and_errors() {
        let state = WinInetState::new();

        // Pointer-into-source mode
        let url_http = ansi_z("http://example.org/api/v2?token=abc&mode=fast");
        let mut comp = URL_COMPONENTSA {
            dw_struct_size: size_of::<URL_COMPONENTSA>() as u32,
            dw_scheme_length: 1,
            dw_host_name_length: 1,
            dw_url_path_length: 1,
            dw_extra_info_length: 1,
            ..URL_COMPONENTSA::default()
        };
        assert_eq!(
            unsafe { state.crack_url_a(url_http.as_ptr(), 0, 0, &mut comp) },
            1
        );
        assert_eq!(state.last_error(), ERROR_SUCCESS);
        assert_eq!(comp.n_scheme, INTERNET_SCHEME_HTTP);
        assert_eq!(comp.n_scheme, 3);
        assert_eq!(comp.n_port, INTERNET_DEFAULT_HTTP_PORT);
        unsafe {
            assert_eq!(
                decode_astr_n(comp.lpsz_scheme, comp.dw_scheme_length),
                "http"
            );
            assert_eq!(
                decode_astr_n(comp.lpsz_host_name, comp.dw_host_name_length),
                "example.org"
            );
            assert_eq!(
                decode_astr_n(comp.lpsz_url_path, comp.dw_url_path_length),
                "/api/v2"
            );
            assert_eq!(
                decode_astr_n(comp.lpsz_extra_info, comp.dw_extra_info_length),
                "?token=abc&mode=fast"
            );
        }

        // Copy mode with explicit length and custom HTTPS port
        let url_https = ansi_raw("HTTPS://cdn.example.net:9443/assets/manifest.json?v=4");
        let mut scheme_buf = [0xFFu8; 16];
        let mut host_buf = [0xFFu8; 32];
        let mut path_buf = [0xFFu8; 32];
        let mut extra_buf = [0xFFu8; 16];
        let mut copy_comp = URL_COMPONENTSA {
            dw_struct_size: size_of::<URL_COMPONENTSA>() as u32,
            lpsz_scheme: scheme_buf.as_mut_ptr(),
            dw_scheme_length: scheme_buf.len() as u32,
            lpsz_host_name: host_buf.as_mut_ptr(),
            dw_host_name_length: host_buf.len() as u32,
            lpsz_url_path: path_buf.as_mut_ptr(),
            dw_url_path_length: path_buf.len() as u32,
            lpsz_extra_info: extra_buf.as_mut_ptr(),
            dw_extra_info_length: extra_buf.len() as u32,
            ..URL_COMPONENTSA::default()
        };
        assert_eq!(
            unsafe {
                state.crack_url_a(
                    url_https.as_ptr(),
                    url_https.len() as u32,
                    0,
                    &mut copy_comp,
                )
            },
            1
        );
        assert_eq!(copy_comp.n_scheme, INTERNET_SCHEME_HTTPS);
        assert_eq!(copy_comp.n_scheme, 4);
        assert_eq!(copy_comp.n_port, 9443);
        unsafe {
            assert_eq!(decode_astr_z(scheme_buf.as_ptr()), "HTTPS");
            assert_eq!(decode_astr_z(host_buf.as_ptr()), "cdn.example.net");
            assert_eq!(decode_astr_z(path_buf.as_ptr()), "/assets/manifest.json");
            assert_eq!(decode_astr_z(extra_buf.as_ptr()), "?v=4");
        }

        // Insufficient buffer in copy mode
        let mut tiny_host = [0u8; 5];
        let mut small_comp = URL_COMPONENTSA {
            dw_struct_size: size_of::<URL_COMPONENTSA>() as u32,
            lpsz_host_name: tiny_host.as_mut_ptr(),
            dw_host_name_length: tiny_host.len() as u32,
            ..URL_COMPONENTSA::default()
        };
        assert_eq!(
            unsafe {
                state.crack_url_a(
                    url_https.as_ptr(),
                    url_https.len() as u32,
                    0,
                    &mut small_comp,
                )
            },
            0
        );
        assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(small_comp.dw_host_name_length, 16);
    }

    #[test]
    fn win64_abi_full_offline_lifecycle_and_error_checks() {
        let _guard = ScopedDefaultWinInetGuard::acquire();

        let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "wininet-abi-test",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        default_os_ext()
            .wininet_ext
            .attach_recorder(Arc::clone(&recorder));

        let get_connected: abi_fn!(fn(*mut u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetGetConnectedState").unwrap()
                    as usize,
            )
        };
        let check_conn_a: abi_fn!(fn(*const u8, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetCheckConnectionA").unwrap() as usize,
            )
        };
        let check_conn_w: abi_fn!(fn(*const u16, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetCheckConnectionW").unwrap() as usize,
            )
        };
        let open_a: abi_fn!(fn(*const u8, u32, *const u8, *const u8, u32) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetOpenA").unwrap() as usize,
            )
        };
        let open_w: abi_fn!(fn(*const u16, u32, *const u16, *const u16, u32) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetOpenW").unwrap() as usize,
            )
        };
        let connect_a: abi_fn!(
            fn(usize, *const u8, u16, *const u8, *const u8, u32, u32, usize) -> usize
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetConnectA").unwrap() as usize,
            )
        };
        let connect_w: abi_fn!(
            fn(usize, *const u16, u16, *const u16, *const u16, u32, u32, usize) -> usize
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetConnectW").unwrap() as usize,
            )
        };
        let open_request_a: abi_fn!(
            fn(
                usize,
                *const u8,
                *const u8,
                *const u8,
                *const u8,
                *const *const u8,
                u32,
                usize,
            ) -> usize
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpOpenRequestA").unwrap() as usize,
            )
        };
        let open_request_w: abi_fn!(
            fn(
                usize,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const *const u16,
                u32,
                usize,
            ) -> usize
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpOpenRequestW").unwrap() as usize,
            )
        };
        let open_url_a: abi_fn!(fn(usize, *const u8, *const u8, u32, u32, usize) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetOpenUrlA").unwrap() as usize,
            )
        };
        let open_url_w: abi_fn!(fn(usize, *const u16, *const u16, u32, u32, usize) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetOpenUrlW").unwrap() as usize,
            )
        };
        let add_headers_a: abi_fn!(fn(usize, *const u8, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpAddRequestHeadersA").unwrap() as usize,
            )
        };
        let add_headers_w: abi_fn!(fn(usize, *const u16, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpAddRequestHeadersW").unwrap() as usize,
            )
        };
        let send_request_a: abi_fn!(fn(usize, *const u8, u32, *const c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpSendRequestA").unwrap() as usize,
            )
        };
        let send_request_w: abi_fn!(fn(usize, *const u16, u32, *const c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpSendRequestW").unwrap() as usize,
            )
        };
        let query_info_a: abi_fn!(fn(usize, u32, *mut c_void, *mut u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpQueryInfoA").unwrap() as usize,
            )
        };
        let query_info_w: abi_fn!(fn(usize, u32, *mut c_void, *mut u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "HttpQueryInfoW").unwrap() as usize,
            )
        };
        let query_data_avail: abi_fn!(fn(usize, *mut u32, u32, usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetQueryDataAvailable").unwrap()
                    as usize,
            )
        };
        let read_file: abi_fn!(fn(usize, *mut c_void, u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetReadFile").unwrap() as usize,
            )
        };
        let set_option_a: abi_fn!(fn(usize, u32, *const c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetSetOptionA").unwrap() as usize,
            )
        };
        let set_option_w: abi_fn!(fn(usize, u32, *const c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetSetOptionW").unwrap() as usize,
            )
        };
        let query_option_a: abi_fn!(fn(usize, u32, *mut c_void, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetQueryOptionA").unwrap() as usize,
            )
        };
        let query_option_w: abi_fn!(fn(usize, u32, *mut c_void, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetQueryOptionW").unwrap() as usize,
            )
        };
        let close_handle: abi_fn!(fn(usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("wininet.dll", "InternetCloseHandle").unwrap() as usize,
            )
        };

        unsafe {
            // Connected state strictly offline (0)
            let mut conn_flags: u32 = 0xDEAD_BEEF;
            assert_eq!(get_connected(&mut conn_flags, 0), 0);
            assert_eq!(conn_flags, 0);
            assert_eq!(get_connected(ptr::null_mut(), 0), 0);

            let url_w = utf16_z("https://offline.invalid/ping");
            let url_a = ansi_z("https://offline.invalid/ping");
            assert_eq!(check_conn_w(url_w.as_ptr(), 1, 0), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_CANNOT_CONNECT
            );
            assert_eq!(check_conn_a(url_a.as_ptr(), 1, 0), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_CANNOT_CONNECT
            );

            // Wide lifecycle: InternetOpenW -> InternetConnectW -> HttpOpenRequestW -> HttpSendRequestW -> InternetCloseHandle
            let agent_w = utf16_z("AnotherLayer-WinINet-W/1.0");
            let session_w = open_w(
                agent_w.as_ptr(),
                INTERNET_OPEN_TYPE_DIRECT,
                ptr::null(),
                ptr::null(),
                0,
            );
            assert_ne!(session_w, 0);
            assert_eq!(
                default_os_ext()
                    .wininet_ext
                    .session_user_agent(session_w)
                    .as_deref(),
                Some("AnotherLayer-WinINet-W/1.0")
            );

            // InternetOpenUrlW fails offline with 12029
            assert_eq!(
                open_url_w(session_w, url_w.as_ptr(), ptr::null(), 0, 0, 0),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_CANNOT_CONNECT
            );

            let host_w = utf16_z("offline.invalid");
            let conn_w = connect_w(
                session_w,
                host_w.as_ptr(),
                INTERNET_DEFAULT_HTTPS_PORT,
                ptr::null(),
                ptr::null(),
                INTERNET_SERVICE_HTTP,
                0,
                0,
            );
            assert_ne!(conn_w, 0);

            let verb_w = utf16_z("POST");
            let path_w = utf16_z("/telemetry");
            let req_w = open_request_w(
                conn_w,
                verb_w.as_ptr(),
                path_w.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                0,
            );
            assert_ne!(req_w, 0);
            assert_eq!(default_os_ext().wininet_ext.open_handle_count(), 3);

            let timeout_ms: u32 = 5000;
            assert_eq!(
                set_option_w(
                    req_w,
                    INTERNET_OPTION_CONNECT_TIMEOUT,
                    (&raw const timeout_ms).cast(),
                    size_of::<u32>() as u32,
                ),
                1
            );

            let mut opt_len: u32 = 4;
            let mut opt_buf = [0u8; 4];
            assert_eq!(
                query_option_w(
                    req_w,
                    INTERNET_OPTION_CONNECT_TIMEOUT,
                    opt_buf.as_mut_ptr().cast(),
                    &mut opt_len,
                ),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_INVALID_OPTION
            );

            let hdr_w = utf16_z("Content-Type: application/json\r\n");
            assert_eq!(add_headers_w(req_w, hdr_w.as_ptr(), u32::MAX, 0), 1);
            assert_eq!(
                default_os_ext().wininet_ext.request_headers(req_w),
                Some(vec![(0, "Content-Type: application/json\r\n".to_owned())])
            );

            assert_eq!(send_request_w(req_w, ptr::null(), 0, ptr::null(), 0), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_CANNOT_CONNECT
            );

            let mut info_len: u32 = 64;
            let mut info_buf = [0u8; 64];
            assert_eq!(
                query_info_w(
                    req_w,
                    0,
                    info_buf.as_mut_ptr().cast(),
                    &mut info_len,
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_HTTP_HEADER_NOT_FOUND
            );

            let mut avail_bytes: u32 = 999;
            assert_eq!(query_data_avail(req_w, &mut avail_bytes, 0, 0), 0);
            assert_eq!(avail_bytes, 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_INCORRECT_HANDLE_STATE
            );

            let mut read_buf = [0u8; 16];
            let mut bytes_read: u32 = 777;
            assert_eq!(
                read_file(
                    req_w,
                    read_buf.as_mut_ptr().cast(),
                    read_buf.len() as u32,
                    &mut bytes_read,
                ),
                0
            );
            assert_eq!(bytes_read, 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_INCORRECT_HANDLE_STATE
            );

            assert_eq!(close_handle(req_w), 1);
            assert_eq!(close_handle(conn_w), 1);
            assert_eq!(close_handle(session_w), 1);
            assert_eq!(default_os_ext().wininet_ext.open_handle_count(), 0);

            // ANSI lifecycle coverage
            let agent_a = ansi_z("AnotherLayer-WinINet-A/1.0");
            let session_a = open_a(
                agent_a.as_ptr(),
                INTERNET_OPEN_TYPE_PRECONFIG,
                ptr::null(),
                ptr::null(),
                0,
            );
            assert_ne!(session_a, 0);
            assert_eq!(
                open_url_a(session_a, url_a.as_ptr(), ptr::null(), 0, 0, 0),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_CANNOT_CONNECT
            );

            let host_a = ansi_z("offline.invalid");
            let conn_a = connect_a(
                session_a,
                host_a.as_ptr(),
                INTERNET_DEFAULT_HTTP_PORT,
                ptr::null(),
                ptr::null(),
                INTERNET_SERVICE_HTTP,
                0,
                0,
            );
            assert_ne!(conn_a, 0);

            let verb_a = ansi_z("GET");
            let path_a = ansi_z("/status");
            let req_a = open_request_a(
                conn_a,
                verb_a.as_ptr(),
                path_a.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                0,
            );
            assert_ne!(req_a, 0);
            assert_eq!(
                set_option_a(
                    req_a,
                    INTERNET_OPTION_SECURITY_FLAGS,
                    (&raw const timeout_ms).cast(),
                    size_of::<u32>() as u32,
                ),
                1
            );
            assert_eq!(
                query_option_a(
                    req_a,
                    INTERNET_OPTION_SECURITY_FLAGS,
                    opt_buf.as_mut_ptr().cast(),
                    &mut opt_len,
                ),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_INVALID_OPTION
            );
            let hdr_a = ansi_z("Accept: application/json\r\n");
            assert_eq!(add_headers_a(req_a, hdr_a.as_ptr(), u32::MAX, 0), 1);
            assert_eq!(send_request_a(req_a, ptr::null(), 0, ptr::null(), 0), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INTERNET_CANNOT_CONNECT
            );
            assert_eq!(
                query_info_a(
                    req_a,
                    0,
                    info_buf.as_mut_ptr().cast(),
                    &mut info_len,
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_HTTP_HEADER_NOT_FOUND
            );

            assert_eq!(close_handle(req_a), 1);
            assert_eq!(close_handle(req_a), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(close_handle(conn_a), 1);
            assert_eq!(close_handle(session_a), 1);

            // Null / invalid handle & invalid parameter checks
            assert_eq!(close_handle(0), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(close_handle(0xDEAD_BEEF), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(
                connect_w(0, host_w.as_ptr(), 443, ptr::null(), ptr::null(), 3, 0, 0),
                0
            );
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(send_request_w(0, ptr::null(), 0, ptr::null(), 0), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(
                set_option_w(0, INTERNET_OPTION_CONNECT_TIMEOUT, ptr::null(), 0),
                0
            );
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(get_connected(0x100 as *mut u32, 0), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INVALID_PARAMETER
            );
        }

        let summary = recorder.snapshot(16).to_summary_json();
        assert!(summary.contains("wininet.dll"));
        assert!(!recorder.events().is_empty());
    }

    #[test]
    fn context_detach_runtime_hooks_resets_open_handles() {
        let ctx = Win64OsExtContext::new();
        let agent = utf16_z("Agent");
        let h = unsafe {
            ctx.wininet_ext
                .open_w(agent.as_ptr(), 1, ptr::null(), ptr::null(), 0)
        };
        assert_ne!(h, 0);
        assert_eq!(ctx.wininet_ext.open_handle_count(), 1);
        ctx.detach_runtime_hooks();
        assert_eq!(ctx.wininet_ext.open_handle_count(), 0);
        assert_eq!(ctx.wininet_ext.close_handle(h), 0);
        assert_eq!(ctx.wininet_ext.last_error(), ERROR_INVALID_HANDLE);
    }

    #[test]
    fn live_loopback_https_tls13_wininet_and_security_flags() {
        use crate::tls13::test_support::{LoopbackTlsServer, TestCaAndLeaf};
        use crate::win64_os_ext::lock_global_os_ext_for_test;
        use std::net::TcpListener;

        let _os_ext_guard = lock_global_os_ext_for_test();
        let chain = TestCaAndLeaf::new("localhost", &[IpAddr::V4(Ipv4Addr::LOCALHOST)], 0x71);
        let mismatched = TestCaAndLeaf::new("wrong.local", &[], 0x72);
        let state = WinInetState::new();

        let agent = utf16_z("AnotherLayer-WinINet-TLS13/1.0");
        let host = utf16_z("127.0.0.1");
        let verb = utf16_z("GET");
        let path = utf16_z("/wininet/secure");

        let session = unsafe {
            state.open_w(
                agent.as_ptr(),
                INTERNET_OPEN_TYPE_DIRECT,
                ptr::null(),
                ptr::null(),
                0,
            )
        };
        assert_ne!(session, 0);

        // 1. Default offline state rejects INTERNET_FLAG_SECURE with ERROR_INTERNET_CANNOT_CONNECT.
        let conn_off = unsafe {
            state.connect_w(
                session,
                host.as_ptr(),
                INTERNET_DEFAULT_HTTPS_PORT,
                ptr::null(),
                ptr::null(),
                INTERNET_SERVICE_HTTP,
                0,
                0,
            )
        };
        let req_off = unsafe {
            state.open_request_w(
                conn_off,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                INTERNET_FLAG_SECURE,
                0,
            )
        };
        assert_eq!(
            unsafe { state.send_request_w(req_off, ptr::null(), 0, ptr::null(), 0) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INTERNET_CANNOT_CONNECT);
        assert_eq!(state.close_handle(req_off), 1);
        assert_eq!(state.close_handle(conn_off), 1);

        // 2. Spin up loopback TLS 1.3 server serving 5 connections:
        //    (0) untrusted root (empty store) -> ERROR_INTERNET_INVALID_CA
        //    (1) mismatched cert hostname -> ERROR_INTERNET_SEC_CERT_CN_INVALID
        //    (2) valid cert with trusted store -> 200 OK + exact headers & body
        //    (3) untrusted root with explicit SECURITY_FLAG_IGNORE_UNKNOWN_CA -> 200 OK
        //    (4) InternetOpenUrlW over HTTPS loopback -> 200 OK
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind TLS loopback");
        let port = listener.local_addr().unwrap().port();
        let leaf_priv = chain.leaf_priv;
        let leaf_cert = chain.leaf_cert.clone();
        let root_cert = chain.root_cert.clone();
        let bad_priv = mismatched.leaf_priv;
        let bad_cert = mismatched.leaf_cert.clone();
        let bad_root = mismatched.root_cert.clone();

        let server_thread = std::thread::spawn(move || {
            for conn_idx in 0..5 {
                let (mut sock, _) = listener.accept().expect("accept TLS loopback");
                let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
                let mut srv = if conn_idx == 1 {
                    LoopbackTlsServer::new(bad_priv, bad_cert.clone(), vec![bad_root.clone()])
                } else {
                    LoopbackTlsServer::new(leaf_priv, leaf_cert.clone(), vec![root_cert.clone()])
                };
                let mut buf = [0u8; 8192];
                let mut req_bytes = Vec::new();
                loop {
                    let n = match sock.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => n,
                        Err(_) => break,
                    };
                    let (out, app) = srv.process_client_bytes(&buf[..n]);
                    if !out.is_empty() {
                        let _ = sock.write_all(&out).and_then(|()| sock.flush());
                    }
                    if matches!(conn_idx, 0 | 1) && !srv.connected {
                        continue;
                    }
                    if !app.is_empty() {
                        req_bytes.extend_from_slice(&app);
                        if req_bytes.windows(4).any(|w| w == b"\r\n\r\n") {
                            let body = b"wininet-tls13-ok-payload";
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nX-Test-Header: schannel-bridge\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let mut full = resp.into_bytes();
                            full.extend_from_slice(body);
                            let enc = srv.send_app_data(&full);
                            let cn = srv.send_close_notify();
                            sock.write_all(&enc).unwrap();
                            sock.write_all(&cn).unwrap();
                            sock.flush().unwrap();
                            break;
                        }
                    }
                }
                if conn_idx >= 2 {
                    let req_str = String::from_utf8_lossy(&req_bytes);
                    assert!(req_str.starts_with("GET /wininet/secure HTTP/1.1\r\n"));
                }
            }
        });

        let conn = unsafe {
            state.connect_w(
                session,
                host.as_ptr(),
                port,
                ptr::null(),
                ptr::null(),
                INTERNET_SERVICE_HTTP,
                0,
                0,
            )
        };
        assert_ne!(conn, 0);

        // (0) Empty trust store -> rejected with ERROR_INTERNET_INVALID_CA.
        state.enable_loopback_tls(Tls13TrustStore::empty());
        let req0 = unsafe {
            state.open_request_w(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                INTERNET_FLAG_SECURE,
                0,
            )
        };
        assert_eq!(
            unsafe { state.send_request_w(req0, ptr::null(), 0, ptr::null(), 0) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INTERNET_INVALID_CA);
        assert_eq!(state.close_handle(req0), 1);

        // (1) Mismatched hostname even with CA trusted -> ERROR_INTERNET_SEC_CERT_CN_INVALID.
        state.enable_loopback_tls(mismatched.trust_store);
        let req1 = unsafe {
            state.open_request_w(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                INTERNET_FLAG_SECURE,
                0,
            )
        };
        assert_eq!(
            unsafe { state.send_request_w(req1, ptr::null(), 0, ptr::null(), 0) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INTERNET_SEC_CERT_CN_INVALID);
        assert_eq!(state.close_handle(req1), 1);

        // (2) Valid trusted CA + matching IPv4 SAN -> full HTTPS round-trip.
        state.enable_loopback_tls(chain.trust_store.clone());
        let req2 = unsafe {
            state.open_request_w(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                INTERNET_FLAG_SECURE,
                0,
            )
        };
        assert_eq!(
            unsafe { state.send_request_w(req2, ptr::null(), 0, ptr::null(), 0) },
            1
        );

        let mut status = 0u32;
        let mut status_len = size_of::<u32>() as u32;
        assert_eq!(
            unsafe {
                state.query_info_w(
                    req2,
                    HTTP_QUERY_STATUS_CODE | HTTP_QUERY_FLAG_NUMBER,
                    (&mut status as *mut u32).cast(),
                    &mut status_len,
                    ptr::null_mut(),
                )
            },
            1
        );
        assert_eq!(status, 200);

        let mut ctype_buf = [0u16; 64];
        let mut ctype_len = (ctype_buf.len() * 2) as u32;
        assert_eq!(
            unsafe {
                state.query_info_w(
                    req2,
                    HTTP_QUERY_CONTENT_TYPE,
                    ctype_buf.as_mut_ptr().cast(),
                    &mut ctype_len,
                    ptr::null_mut(),
                )
            },
            1
        );
        let ctype = String::from_utf16_lossy(&ctype_buf[..(ctype_len as usize / 2)]);
        assert_eq!(ctype, "text/plain");

        let mut custom_hdr_a = [0u8; 64];
        let hdr_name = b"X-Test-Header\0";
        custom_hdr_a[..hdr_name.len()].copy_from_slice(hdr_name);
        let mut custom_len = custom_hdr_a.len() as u32;
        assert_eq!(
            unsafe {
                state.query_info_a(
                    req2,
                    HTTP_QUERY_CUSTOM,
                    custom_hdr_a.as_mut_ptr().cast(),
                    &mut custom_len,
                    ptr::null_mut(),
                )
            },
            1
        );
        assert_eq!(&custom_hdr_a[..custom_len as usize], b"schannel-bridge");

        let mut avail = 0u32;
        assert_eq!(
            unsafe { state.query_data_available(req2, &mut avail, 0, 0) },
            1
        );
        assert_eq!(avail as usize, b"wininet-tls13-ok-payload".len());

        let mut body = Vec::new();
        let mut chunk = [0u8; 10];
        loop {
            let mut n_read = 0u32;
            assert_eq!(
                unsafe {
                    state.read_file(
                        req2,
                        chunk.as_mut_ptr().cast(),
                        chunk.len() as u32,
                        &mut n_read,
                    )
                },
                1
            );
            if n_read == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..n_read as usize]);
        }
        assert_eq!(body, b"wininet-tls13-ok-payload");
        assert_eq!(state.close_handle(req2), 1);

        // (3) Untrusted root allowed ONLY when SECURITY_FLAG_IGNORE_UNKNOWN_CA is explicitly set.
        state.enable_loopback_tls(Tls13TrustStore::empty());
        let req3 = unsafe {
            state.open_request_w(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                INTERNET_FLAG_SECURE,
                0,
            )
        };
        let ignore_ca = SECURITY_FLAG_IGNORE_UNKNOWN_CA;
        assert_eq!(
            unsafe {
                state.set_option_w(
                    req3,
                    INTERNET_OPTION_SECURITY_FLAGS,
                    (&raw const ignore_ca).cast(),
                    size_of::<u32>() as u32,
                )
            },
            1
        );
        assert_eq!(
            unsafe { state.send_request_w(req3, ptr::null(), 0, ptr::null(), 0) },
            1
        );
        assert_eq!(state.close_handle(req3), 1);

        // (4) InternetOpenUrlW over HTTPS loopback.
        state.enable_loopback_tls(chain.trust_store);
        let url = utf16_z(&format!("https://127.0.0.1:{port}/wininet/secure"));
        let req4 = unsafe {
            state.open_url_w(
                session,
                url.as_ptr(),
                ptr::null(),
                0,
                INTERNET_FLAG_SECURE,
                0,
            )
        };
        assert_ne!(req4, 0);
        let mut url_body = [0u8; 64];
        let mut url_read = 0u32;
        assert_eq!(
            unsafe {
                state.read_file(
                    req4,
                    url_body.as_mut_ptr().cast(),
                    url_body.len() as u32,
                    &mut url_read,
                )
            },
            1
        );
        assert_eq!(&url_body[..url_read as usize], b"wininet-tls13-ok-payload");
        assert_eq!(state.close_handle(req4), 1);

        assert_eq!(state.close_handle(conn), 1);
        assert_eq!(state.close_handle(session), 1);
        assert_eq!(state.open_handle_count(), 0);
        state.disable_loopback_tls();
        server_thread.join().unwrap();
    }
}
