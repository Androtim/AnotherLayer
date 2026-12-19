//! Pure-Rust, strictly offline, sandboxed Win64 ABI HLE exports for `winhttp.dll`
//! (`WinHttpCheckPlatform`, `WinHttpOpen`, `WinHttpConnect`, `WinHttpOpenRequest`,
//! `WinHttpCloseHandle`, `WinHttpSetTimeouts`, `WinHttpSetOption`, `WinHttpQueryOption`,
//! `WinHttpAddRequestHeaders`, `WinHttpSendRequest`, `WinHttpReceiveResponse`,
//! `WinHttpQueryHeaders`, `WinHttpQueryDataAvailable`, `WinHttpReadData`,
//! `WinHttpCrackUrl`, `WinHttpGetIEProxyConfigForCurrentUser`,
//! `WinHttpGetDefaultProxyConfiguration`), built from public Windows SDK specs
//! with zero external crates and zero host network access.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/

use super::{
    default_os_ext, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS,
};
use crate::tls13::{Tls13Client, Tls13ClientConfig, Tls13ClientState, Tls13TrustStore};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::io::{BufRead, BufReader, Read, Write};
use std::mem::size_of;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

const WINHTTP_DLL: &str = "winhttp.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const HINTERNET_HANDLE_BASE: usize = 0x5748_0001;
const MAX_WSTRING_UNITS: usize = 16 * 1024;
const MAX_URL_UNITS: usize = 64 * 1024;
const MAX_ACCEPT_TYPES: usize = 64;
const MAX_OPTION_BYTES: u32 = 1024 * 1024;

/// WinHTTP access type: resolve via default proxy settings (`0`).
pub const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: u32 = 0;
/// WinHTTP access type: direct connection without proxy (`1`).
pub const WINHTTP_ACCESS_TYPE_NO_PROXY: u32 = 1;
/// WinHTTP access type: explicit named proxy (`3`).
pub const WINHTTP_ACCESS_TYPE_NAMED_PROXY: u32 = 3;
/// WinHTTP access type: automatic proxy resolution (`4`).
pub const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: u32 = 4;

/// `INTERNET_SCHEME_HTTP` (`1`).
pub const INTERNET_SCHEME_HTTP: i32 = 1;
/// `INTERNET_SCHEME_HTTPS` (`2`).
pub const INTERNET_SCHEME_HTTPS: i32 = 2;

/// Default HTTP port (`80`).
pub const INTERNET_DEFAULT_HTTP_PORT: u16 = 80;
/// Default HTTPS port (`443`).
pub const INTERNET_DEFAULT_HTTPS_PORT: u16 = 443;

/// `ICU_REJECT_USERPWD` flag for `WinHttpCrackUrl` (`0x00000080`).
pub const ICU_REJECT_USERPWD: u32 = 0x0000_0080;

/// WinHTTP error: malformed URL (`12005`).
pub const ERROR_WINHTTP_INVALID_URL: u32 = 12005;
/// WinHTTP error: unrecognized URL scheme (`12006`).
pub const ERROR_WINHTTP_UNRECOGNIZED_SCHEME: u32 = 12006;
/// WinHTTP error: invalid option identifier (`12009`).
pub const ERROR_WINHTTP_INVALID_OPTION: u32 = 12009;
/// WinHTTP error: operation invoked on wrong `HINTERNET` handle type (`12018`).
pub const ERROR_WINHTTP_INCORRECT_HANDLE_TYPE: u32 = 12018;
/// WinHTTP error: operation invoked in wrong handle state (`12019`).
pub const ERROR_WINHTTP_INCORRECT_HANDLE_STATE: u32 = 12019;
/// WinHTTP error: offline sandbox cannot connect (`12029`).
pub const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;
/// WinHTTP error: requested HTTP header not found (`12150`).
pub const ERROR_WINHTTP_HEADER_NOT_FOUND: u32 = 12150;
/// WinHTTP error: TLS handshake or certificate verification failed (`12175`).
pub const ERROR_WINHTTP_SECURE_FAILURE: u32 = 12175;

/// WinHTTP option: resolve timeout (`2`).
pub const WINHTTP_OPTION_RESOLVE_TIMEOUT: u32 = 2;
/// WinHTTP option: connect timeout (`3`).
pub const WINHTTP_OPTION_CONNECT_TIMEOUT: u32 = 3;
/// WinHTTP option: send timeout (`5`).
pub const WINHTTP_OPTION_SEND_TIMEOUT: u32 = 5;
/// WinHTTP option: receive timeout (`6`).
pub const WINHTTP_OPTION_RECEIVE_TIMEOUT: u32 = 6;
/// WinHTTP option: handle type (`9`).
pub const WINHTTP_OPTION_HANDLE_TYPE: u32 = 9;
/// WinHTTP option: security flags (`31`).
pub const WINHTTP_OPTION_SECURITY_FLAGS: u32 = 31;

/// WinHTTP handle types for `WINHTTP_OPTION_HANDLE_TYPE`.
pub const WINHTTP_TYPE_HTTP_SESSION: u32 = 1;
pub const WINHTTP_TYPE_HTTP_CONNECT: u32 = 2;
pub const WINHTTP_TYPE_HTTP_REQUEST: u32 = 3;

/// `WINHTTP_FLAG_SECURE` (`0x00800000`).
pub const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;

/// `WINHTTP_QUERY_*` header info levels (`winhttp.h`).
pub const WINHTTP_QUERY_CONTENT_TYPE: u32 = 1;
pub const WINHTTP_QUERY_CONTENT_LENGTH: u32 = 5;
pub const WINHTTP_QUERY_VERSION: u32 = 18;
pub const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
pub const WINHTTP_QUERY_STATUS_TEXT: u32 = 20;
pub const WINHTTP_QUERY_RAW_HEADERS: u32 = 21;
pub const WINHTTP_QUERY_RAW_HEADERS_CRLF: u32 = 22;
pub const WINHTTP_QUERY_CUSTOM: u32 = 65535;
pub const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;

/// `WINHTTP_ADDREQ_FLAG_*` modifiers.
pub const WINHTTP_ADDREQ_FLAG_ADD: u32 = 0x2000_0000;
pub const WINHTTP_ADDREQ_FLAG_REPLACE: u32 = 0x8000_0000;

/// `ICU_ESCAPE` flag for `WinHttpCreateUrl` (`0x80000000`).
pub const ICU_ESCAPE: u32 = 0x8000_0000;

/// C-ABI `URL_COMPONENTSW` layout matching Win64 `winhttp.h` (`104` bytes).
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

/// C-ABI `WINHTTP_CURRENT_USER_IE_PROXY_CONFIG` layout matching Win64 `winhttp.h` (`32` bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WINHTTP_CURRENT_USER_IE_PROXY_CONFIG {
    pub f_auto_detect: i32,
    pub lpsz_auto_config_url: *mut u16,
    pub lpsz_proxy: *mut u16,
    pub lpsz_proxy_bypass: *mut u16,
}

impl Default for WINHTTP_CURRENT_USER_IE_PROXY_CONFIG {
    fn default() -> Self {
        Self {
            f_auto_detect: 0,
            lpsz_auto_config_url: ptr::null_mut(),
            lpsz_proxy: ptr::null_mut(),
            lpsz_proxy_bypass: ptr::null_mut(),
        }
    }
}

/// C-ABI `WINHTTP_PROXY_INFO` layout matching Win64 `winhttp.h` (`24` bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WINHTTP_PROXY_INFO {
    pub dw_access_type: u32,
    pub lpsz_proxy: *mut u16,
    pub lpsz_proxy_bypass: *mut u16,
}

impl Default for WINHTTP_PROXY_INFO {
    fn default() -> Self {
        Self {
            dw_access_type: WINHTTP_ACCESS_TYPE_NO_PROXY,
            lpsz_proxy: ptr::null_mut(),
            lpsz_proxy_bypass: ptr::null_mut(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WinHttpTimeouts {
    resolve_ms: i32,
    connect_ms: i32,
    send_ms: i32,
    receive_ms: i32,
}

impl Default for WinHttpTimeouts {
    fn default() -> Self {
        Self {
            resolve_ms: 0,
            connect_ms: 60_000,
            send_ms: 30_000,
            receive_ms: 30_000,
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
    timeouts: WinHttpTimeouts,
    options: BTreeMap<u32, Vec<u8>>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct ConnectHandle {
    session_handle: usize,
    server_name: String,
    server_port: u16,
    timeouts: WinHttpTimeouts,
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

#[derive(Debug, Clone, Default)]
enum RequestState {
    #[default]
    Open,
    Writing {
        send_headers: Option<String>,
        body: Vec<u8>,
    },
    Sent {
        response: HttpResponseData,
    },
    Received {
        response: HttpResponseData,
    },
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
    timeouts: WinHttpTimeouts,
    headers: Vec<(u32, String)>,
    options: BTreeMap<u32, Vec<u8>>,
    state: RequestState,
}

#[derive(Debug, Clone)]
enum HandleEntry {
    Session(SessionHandle),
    Connect(ConnectHandle),
    Request(RequestHandle),
}

impl HandleEntry {
    fn timeouts_mut(&mut self) -> &mut WinHttpTimeouts {
        match self {
            Self::Session(s) => &mut s.timeouts,
            Self::Connect(c) => &mut c.timeouts,
            Self::Request(r) => &mut r.timeouts,
        }
    }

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

/// Thread-safe, strictly offline, sandboxed `winhttp.dll` HLE state.
///
/// Tracks opaque `HINTERNET` handles (Session, Connect, Request) in memory without touching
/// host sockets or proxy registries.
#[derive(Debug)]
pub struct WinHttpState {
    handles: Mutex<HandleTable>,
    loopback_tls_policy: RwLock<Option<Tls13TrustStore>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for WinHttpState {
    fn default() -> Self {
        Self::new()
    }
}

impl WinHttpState {
    /// Creates an isolated, offline `winhttp.dll` HLE state.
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

    /// Explicitly opts in to TLS 1.3 HTTPS requests strictly on loopback hosts
    /// (`127.0.0.0/8`, `::1`, `localhost`), verified against `trust_store`.
    pub fn enable_loopback_tls(&self, trust_store: Tls13TrustStore) {
        *self
            .loopback_tls_policy
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(trust_store);
    }

    /// Disables loopback TLS 1.3, restoring strict offline rejection of `WINHTTP_FLAG_SECURE`.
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
            .loopback_tls_policy
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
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

    /// Clears all open `HINTERNET` handles and resets the recorded error state.
    pub fn reset(&self) {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset();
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

    /// Returns the most recent Win32 / WinHTTP error recorded by this state.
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
            rec.record_hle_call(WINHTTP_DLL, symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            fields.insert(
                "error_code".to_owned(),
                TelemetryValue::U64(u64::from(error)),
            );
            rec.emit_event(SubsystemDomain::Hle, "hle.winhttp", None, detail, fields);
        }
    }

    /// `WinHttpCheckPlatform` -> `1` (`TRUE`).
    #[must_use]
    pub fn check_platform(&self) -> i32 {
        self.succeed_with(
            "WinHttpCheckPlatform",
            "WinHttpCheckPlatform() -> TRUE".to_owned(),
            1,
        )
    }

    /// `WinHttpOpen` -> allocates an offline Session `HINTERNET` handle.
    ///
    /// # Safety
    /// Any non-null wide string pointers must point to valid NUL-terminated UTF-16LE buffers.
    pub unsafe fn open(
        &self,
        psz_agent: *const u16,
        dw_access_type: u32,
        psz_proxy: *const u16,
        psz_proxy_bypass: *const u16,
        dw_flags: u32,
    ) -> usize {
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR` before reading UTF-16LE units.
        let Ok(user_agent) = (unsafe { read_optional_wstr(psz_agent, MAX_WSTRING_UNITS) }) else {
            return self.fail_with(
                "WinHttpOpen",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpen invalid user-agent pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR` before reading UTF-16LE units.
        let Ok(proxy) = (unsafe { read_optional_wstr(psz_proxy, MAX_WSTRING_UNITS) }) else {
            return self.fail_with(
                "WinHttpOpen",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpen invalid proxy pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR` before reading UTF-16LE units.
        let Ok(proxy_bypass) = (unsafe { read_optional_wstr(psz_proxy_bypass, MAX_WSTRING_UNITS) })
        else {
            return self.fail_with(
                "WinHttpOpen",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpen invalid proxy-bypass pointer".to_owned(),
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
            timeouts: WinHttpTimeouts::default(),
            options: BTreeMap::new(),
        })) else {
            return self.fail_with(
                "WinHttpOpen",
                ERROR_INVALID_HANDLE,
                "WinHttpOpen handle space exhausted".to_owned(),
                0,
            );
        };
        drop(table);

        let agent_desc = user_agent.as_deref().unwrap_or("<none>");
        self.succeed_with(
            "WinHttpOpen",
            format!("WinHttpOpen(agent={agent_desc:?}, access={dw_access_type}) -> 0x{handle:x}"),
            handle,
        )
    }

    /// `WinHttpConnect` -> validates Session handle and server name, allocates a Connect handle.
    ///
    /// # Safety
    /// `pswz_server_name` must point to a valid NUL-terminated UTF-16LE string when non-null.
    pub unsafe fn connect(
        &self,
        h_session: usize,
        pswz_server_name: *const u16,
        n_server_port: u16,
        _dw_reserved: u32,
    ) -> usize {
        if h_session == 0 {
            return self.fail_with(
                "WinHttpConnect",
                ERROR_INVALID_HANDLE,
                "WinHttpConnect(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
                0,
            );
        }

        // SAFETY: Helper validates `MIN_VALID_GUEST_PTR` before reading UTF-16LE units.
        let Some(server_name) =
            (unsafe { read_required_wstr(pswz_server_name, MAX_WSTRING_UNITS) })
        else {
            let mut table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let code = match table.entries.get(&h_session) {
                None => ERROR_INVALID_HANDLE,
                Some(HandleEntry::Session(_)) => ERROR_INVALID_PARAMETER,
                Some(_) => ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
            };
            let _ = &mut table;
            return self.fail_with(
                "WinHttpConnect",
                code,
                format!("WinHttpConnect(0x{h_session:x}) invalid server name -> {code}"),
                0,
            );
        };

        if server_name.is_empty() {
            return self.fail_with(
                "WinHttpConnect",
                ERROR_INVALID_PARAMETER,
                format!("WinHttpConnect(0x{h_session:x}, empty server) -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let session_timeouts = match table.entries.get(&h_session) {
            Some(HandleEntry::Session(sess)) => sess.timeouts,
            Some(_) => {
                return self.fail_with(
                    "WinHttpConnect",
                    ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
                    format!("WinHttpConnect(0x{h_session:x}) wrong handle type"),
                    0,
                );
            }
            None => {
                return self.fail_with(
                    "WinHttpConnect",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpConnect(0x{h_session:x}) unknown handle"),
                    0,
                );
            }
        };

        let Some(handle) = table.allocate(HandleEntry::Connect(ConnectHandle {
            session_handle: h_session,
            server_name: server_name.clone(),
            server_port: n_server_port,
            timeouts: session_timeouts,
            options: BTreeMap::new(),
        })) else {
            return self.fail_with(
                "WinHttpConnect",
                ERROR_INVALID_HANDLE,
                "WinHttpConnect handle space exhausted".to_owned(),
                0,
            );
        };
        drop(table);

        self.succeed_with(
            "WinHttpConnect",
            format!(
                "WinHttpConnect(session=0x{h_session:x}, server={server_name:?}, port={n_server_port}) -> 0x{handle:x}"
            ),
            handle,
        )
    }

    /// `WinHttpOpenRequest` -> validates Connect handle and allocates a Request handle.
    ///
    /// # Safety
    /// Any non-null wide string / pointer-array parameters must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_request(
        &self,
        h_connect: usize,
        pwsz_verb: *const u16,
        pwsz_object_name: *const u16,
        pwsz_version: *const u16,
        pwsz_referrer: *const u16,
        ppwsz_accept_types: *const *const u16,
        dw_flags: u32,
    ) -> usize {
        if h_connect == 0 {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_HANDLE,
                "WinHttpOpenRequest(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
                0,
            );
        }

        // SAFETY: All helpers check null and `MIN_VALID_GUEST_PTR` before reading.
        let Ok(verb_opt) = (unsafe { read_optional_wstr(pwsz_verb, MAX_WSTRING_UNITS) }) else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid verb pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper validates pointer before reading UTF-16LE units.
        let Ok(object_opt) = (unsafe { read_optional_wstr(pwsz_object_name, MAX_WSTRING_UNITS) })
        else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid object name pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper validates pointer before reading UTF-16LE units.
        let Ok(version_opt) = (unsafe { read_optional_wstr(pwsz_version, MAX_WSTRING_UNITS) })
        else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid version pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper validates pointer before reading UTF-16LE units.
        let Ok(referrer_opt) = (unsafe { read_optional_wstr(pwsz_referrer, MAX_WSTRING_UNITS) })
        else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid referrer pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper validates array and element pointers before reading.
        let Ok(accept_types) = (unsafe { read_optional_wstr_array(ppwsz_accept_types) }) else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid accept-types pointer".to_owned(),
                0,
            );
        };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let connect_timeouts = match table.entries.get(&h_connect) {
            Some(HandleEntry::Connect(conn)) => conn.timeouts,
            Some(_) => {
                return self.fail_with(
                    "WinHttpOpenRequest",
                    ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
                    format!("WinHttpOpenRequest(0x{h_connect:x}) wrong handle type"),
                    0,
                );
            }
            None => {
                return self.fail_with(
                    "WinHttpOpenRequest",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpOpenRequest(0x{h_connect:x}) unknown handle"),
                    0,
                );
            }
        };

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
            timeouts: connect_timeouts,
            headers: Vec::new(),
            options: BTreeMap::new(),
            state: RequestState::Open,
        })) else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_HANDLE,
                "WinHttpOpenRequest handle space exhausted".to_owned(),
                0,
            );
        };
        drop(table);

        self.succeed_with(
            "WinHttpOpenRequest",
            format!(
                "WinHttpOpenRequest(connect=0x{h_connect:x}, {verb} {object_name}) -> 0x{handle:x}"
            ),
            handle,
        )
    }

    /// `WinHttpCloseHandle` -> closes any valid Session, Connect, or Request handle.
    pub fn close_handle(&self, h_internet: usize) -> i32 {
        if h_internet == 0 {
            return self.fail_with(
                "WinHttpCloseHandle",
                ERROR_INVALID_HANDLE,
                "WinHttpCloseHandle(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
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
                "WinHttpCloseHandle",
                ERROR_INVALID_HANDLE,
                format!("WinHttpCloseHandle(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
        }
        self.succeed_with(
            "WinHttpCloseHandle",
            format!("WinHttpCloseHandle(0x{h_internet:x}) -> TRUE"),
            1,
        )
    }

    /// `WinHttpSetTimeouts` -> validates handle and timeout values, stores timeouts, returns `1`.
    pub fn set_timeouts(
        &self,
        h_internet: usize,
        n_resolve_timeout: i32,
        n_connect_timeout: i32,
        n_send_timeout: i32,
        n_receive_timeout: i32,
    ) -> i32 {
        if h_internet == 0 {
            return self.fail_with(
                "WinHttpSetTimeouts",
                ERROR_INVALID_HANDLE,
                "WinHttpSetTimeouts(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
                0,
            );
        }
        if n_resolve_timeout < -1
            || n_connect_timeout < -1
            || n_send_timeout < -1
            || n_receive_timeout < -1
        {
            return self.fail_with(
                "WinHttpSetTimeouts",
                ERROR_INVALID_PARAMETER,
                "WinHttpSetTimeouts negative timeout < -1 -> ERROR_INVALID_PARAMETER".to_owned(),
                0,
            );
        }
        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = table.entries.get_mut(&h_internet) else {
            return self.fail_with(
                "WinHttpSetTimeouts",
                ERROR_INVALID_HANDLE,
                format!("WinHttpSetTimeouts(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
        };
        *entry.timeouts_mut() = WinHttpTimeouts {
            resolve_ms: n_resolve_timeout,
            connect_ms: n_connect_timeout,
            send_ms: n_send_timeout,
            receive_ms: n_receive_timeout,
        };
        drop(table);

        self.succeed_with(
            "WinHttpSetTimeouts",
            format!("WinHttpSetTimeouts(0x{h_internet:x}) -> TRUE"),
            1,
        )
    }

    /// `WinHttpSetOption` -> validates handle and option buffer, stores option bytes, returns `1`.
    ///
    /// # Safety
    /// When `dw_buffer_length > 0`, `lp_buffer` must point to `dw_buffer_length` readable bytes.
    pub unsafe fn set_option(
        &self,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *const c_void,
        dw_buffer_length: u32,
    ) -> i32 {
        if h_internet == 0 {
            return self.fail_with(
                "WinHttpSetOption",
                ERROR_INVALID_HANDLE,
                "WinHttpSetOption(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
                0,
            );
        }
        if dw_buffer_length > MAX_OPTION_BYTES {
            return self.fail_with(
                "WinHttpSetOption",
                ERROR_INVALID_PARAMETER,
                "WinHttpSetOption oversized buffer -> ERROR_INVALID_PARAMETER".to_owned(),
                0,
            );
        }
        if dw_buffer_length > 0 && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpSetOption",
                ERROR_INVALID_PARAMETER,
                "WinHttpSetOption invalid buffer pointer -> ERROR_INVALID_PARAMETER".to_owned(),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpSetOption",
                ERROR_INVALID_PARAMETER,
                "WinHttpSetOption low non-null buffer pointer -> ERROR_INVALID_PARAMETER"
                    .to_owned(),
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
                "WinHttpSetOption",
                ERROR_INVALID_HANDLE,
                format!("WinHttpSetOption(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
        };
        entry.options_mut().insert(dw_option, bytes);
        drop(table);

        self.succeed_with(
            "WinHttpSetOption",
            format!("WinHttpSetOption(0x{h_internet:x}, opt={dw_option}) -> TRUE"),
            1,
        )
    }

    /// `WinHttpQueryOption` -> validates handle and buffer args, returning `0` with
    /// `ERROR_INSUFFICIENT_BUFFER` (`122`) or `ERROR_WINHTTP_INVALID_OPTION` (`12009`).
    ///
    /// # Safety
    /// `lpdw_buffer_length` must point to a writable `u32` when non-null.
    pub unsafe fn query_option(
        &self,
        h_internet: usize,
        dw_option: u32,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
    ) -> i32 {
        if h_internet == 0 {
            return self.fail_with(
                "WinHttpQueryOption",
                ERROR_INVALID_HANDLE,
                "WinHttpQueryOption(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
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
                    "WinHttpQueryOption",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpQueryOption(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                    0,
                );
            }
        }
        if !is_valid_guest_ptr(lpdw_buffer_length) {
            return self.fail_with(
                "WinHttpQueryOption",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryOption invalid length pointer -> ERROR_INVALID_PARAMETER".to_owned(),
                0,
            );
        }
        // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
        let avail = unsafe { ptr::read_unaligned(lpdw_buffer_length) };
        if avail > 0 && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpQueryOption",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryOption invalid output buffer -> ERROR_INVALID_PARAMETER".to_owned(),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpQueryOption",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryOption low non-null output buffer -> ERROR_INVALID_PARAMETER"
                    .to_owned(),
                0,
            );
        }
        if avail == 0 {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let need = table
                .entries
                .get(&h_internet)
                .and_then(|e| match e {
                    HandleEntry::Session(s) => s.options.get(&dw_option).map(Vec::len),
                    HandleEntry::Connect(c) => c.options.get(&dw_option).map(Vec::len),
                    HandleEntry::Request(r) => r.options.get(&dw_option).map(Vec::len),
                })
                .unwrap_or(size_of::<u32>()) as u32;
            drop(table);
            // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpdw_buffer_length, need) };
            return self.fail_with(
                "WinHttpQueryOption",
                ERROR_INSUFFICIENT_BUFFER,
                format!(
                    "WinHttpQueryOption(0x{h_internet:x}, opt={dw_option}) -> INSUFFICIENT_BUFFER"
                ),
                0,
            );
        }

        let value_bytes: Option<Vec<u8>> = {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = table.entries.get(&h_internet) else {
                return self.fail_with(
                    "WinHttpQueryOption",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpQueryOption(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                    0,
                );
            };
            let timeouts = match entry {
                HandleEntry::Session(s) => s.timeouts,
                HandleEntry::Connect(c) => c.timeouts,
                HandleEntry::Request(r) => r.timeouts,
            };
            let stored = match entry {
                HandleEntry::Session(s) => s.options.get(&dw_option),
                HandleEntry::Connect(c) => c.options.get(&dw_option),
                HandleEntry::Request(r) => r.options.get(&dw_option),
            };
            match dw_option {
                WINHTTP_OPTION_HANDLE_TYPE => {
                    let kind = match entry {
                        HandleEntry::Session(_) => WINHTTP_TYPE_HTTP_SESSION,
                        HandleEntry::Connect(_) => WINHTTP_TYPE_HTTP_CONNECT,
                        HandleEntry::Request(_) => WINHTTP_TYPE_HTTP_REQUEST,
                    };
                    Some(kind.to_le_bytes().to_vec())
                }
                WINHTTP_OPTION_RESOLVE_TIMEOUT => Some(timeouts.resolve_ms.to_le_bytes().to_vec()),
                WINHTTP_OPTION_CONNECT_TIMEOUT => Some(timeouts.connect_ms.to_le_bytes().to_vec()),
                WINHTTP_OPTION_SEND_TIMEOUT => Some(timeouts.send_ms.to_le_bytes().to_vec()),
                WINHTTP_OPTION_RECEIVE_TIMEOUT => Some(timeouts.receive_ms.to_le_bytes().to_vec()),
                _ => stored.cloned(),
            }
        };

        if let Some(bytes) = value_bytes {
            let need = bytes.len() as u32;
            if avail < need {
                unsafe { ptr::write_unaligned(lpdw_buffer_length, need) };
                return self.fail_with(
                    "WinHttpQueryOption",
                    ERROR_INSUFFICIENT_BUFFER,
                    format!(
                        "WinHttpQueryOption(0x{h_internet:x}, opt={dw_option}) -> INSUFFICIENT_BUFFER"
                    ),
                    0,
                );
            }
            if !bytes.is_empty() {
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buffer.cast::<u8>(), bytes.len());
                }
            }
            unsafe { ptr::write_unaligned(lpdw_buffer_length, need) };
            return self.succeed_with(
                "WinHttpQueryOption",
                format!("WinHttpQueryOption(0x{h_internet:x}, opt={dw_option}) -> TRUE"),
                1,
            );
        }

        self.fail_with(
            "WinHttpQueryOption",
            ERROR_WINHTTP_INVALID_OPTION,
            format!("WinHttpQueryOption(0x{h_internet:x}, opt={dw_option}) -> INVALID_OPTION"),
            0,
        )
    }

    /// `WinHttpAddRequestHeaders` -> validates Request handle, stores headers, returns `1`.
    ///
    /// # Safety
    /// `lpsz_headers` must reference readable UTF-16LE data for `dw_headers_length` units (or NUL).
    pub unsafe fn add_request_headers(
        &self,
        h_request: usize,
        lpsz_headers: *const u16,
        dw_headers_length: u32,
        dw_modifiers: u32,
    ) -> i32 {
        if h_request == 0 {
            return self.fail_with(
                "WinHttpAddRequestHeaders",
                ERROR_INVALID_HANDLE,
                "WinHttpAddRequestHeaders(NULL) -> ERROR_INVALID_HANDLE".to_owned(),
                0,
            );
        }
        if !is_valid_guest_ptr(lpsz_headers) {
            let code = self.request_handle_or_param_error(h_request, ERROR_INVALID_PARAMETER);
            return self.fail_with(
                "WinHttpAddRequestHeaders",
                code,
                format!(
                    "WinHttpAddRequestHeaders(0x{h_request:x}) invalid headers pointer -> {code}"
                ),
                0,
            );
        }

        // SAFETY: `lpsz_headers` passed `is_valid_guest_ptr`.
        let header_str = unsafe { read_len_or_nul_wstr(lpsz_headers, dw_headers_length) };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get_mut(&h_request) {
            Some(HandleEntry::Request(req)) => {
                req.headers.push((dw_modifiers, header_str));
            }
            Some(_) => {
                return self.fail_with(
                    "WinHttpAddRequestHeaders",
                    ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
                    format!("WinHttpAddRequestHeaders(0x{h_request:x}) wrong handle type"),
                    0,
                );
            }
            None => {
                return self.fail_with(
                    "WinHttpAddRequestHeaders",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpAddRequestHeaders(0x{h_request:x}) unknown handle"),
                    0,
                );
            }
        }
        drop(table);

        self.succeed_with(
            "WinHttpAddRequestHeaders",
            format!("WinHttpAddRequestHeaders(0x{h_request:x}, mod=0x{dw_modifiers:x}) -> TRUE"),
            1,
        )
    }

    /// `WinHttpSendRequest` -> enforces loopback-only sandbox policy (matching
    /// `winsock_sandbox.rs`): real HTTP/1.1 requests to `127.0.0.1` / `localhost` / `[::1]`
    /// run over real `std::net::TcpStream`, while any non-loopback host immediately fails
    /// with `ERROR_WINHTTP_CANNOT_CONNECT` (`12029`) and zero external sockets opened.
    ///
    /// # Safety
    /// Any non-null `lpsz_headers` / `lp_optional` pointers must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send_request(
        &self,
        h_request: usize,
        lpsz_headers: *const u16,
        dw_headers_length: u32,
        lp_optional: *const c_void,
        dw_optional_length: u32,
        dw_total_length: u32,
        _dw_context: usize,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                "WinHttpSendRequest",
                err,
                format!("WinHttpSendRequest(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        if !lpsz_headers.is_null() && !is_valid_guest_ptr(lpsz_headers) {
            return self.fail_with(
                "WinHttpSendRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpSendRequest invalid headers pointer -> ERROR_INVALID_PARAMETER".to_owned(),
                0,
            );
        }
        if dw_optional_length > 0 && !is_valid_guest_ptr(lp_optional) {
            return self.fail_with(
                "WinHttpSendRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpSendRequest invalid optional body pointer -> ERROR_INVALID_PARAMETER"
                    .to_owned(),
                0,
            );
        }
        if !lp_optional.is_null() && !is_valid_guest_ptr(lp_optional) {
            return self.fail_with(
                "WinHttpSendRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpSendRequest low non-null optional body pointer -> ERROR_INVALID_PARAMETER"
                    .to_owned(),
                0,
            );
        }

        let send_headers = if !lpsz_headers.is_null() && dw_headers_length != 0 {
            Some(unsafe { read_len_or_nul_wstr(lpsz_headers, dw_headers_length) })
        } else {
            None
        };
        let mut initial_body = Vec::with_capacity(dw_optional_length as usize);
        if dw_optional_length > 0 {
            initial_body.resize(dw_optional_length as usize, 0);
            unsafe {
                ptr::copy_nonoverlapping(
                    lp_optional.cast::<u8>(),
                    initial_body.as_mut_ptr(),
                    dw_optional_length as usize,
                );
            }
        }

        let (server_name, server_port, req_flags, user_agent, req_snapshot) = {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(HandleEntry::Request(req)) = table.entries.get(&h_request) else {
                return self.fail_with(
                    "WinHttpSendRequest",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpSendRequest(0x{h_request:x}) -> ERROR_INVALID_HANDLE"),
                    0,
                );
            };
            let Some(HandleEntry::Connect(conn)) = table.entries.get(&req.connect_handle) else {
                return self.fail_with(
                    "WinHttpSendRequest",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpSendRequest(0x{h_request:x}) orphaned connect handle"),
                    0,
                );
            };
            let ua = match table.entries.get(&conn.session_handle) {
                Some(HandleEntry::Session(s)) => s.user_agent.clone(),
                _ => None,
            };
            (
                conn.server_name.clone(),
                conn.server_port,
                req.flags,
                ua,
                req.clone(),
            )
        };

        // Strict offline-loopback sandbox check before opening any socket.
        let is_secure = (req_flags & WINHTTP_FLAG_SECURE) != 0;
        let tls_trust = if is_secure {
            self.loopback_tls_trust_store()
        } else {
            None
        };
        if !is_loopback_host(&server_name) || (is_secure && tls_trust.is_none()) {
            return self.fail_with(
                "WinHttpSendRequest",
                ERROR_WINHTTP_CANNOT_CONNECT,
                format!(
                    "WinHttpSendRequest(0x{h_request:x}, host={server_name:?}) offline -> ERROR_WINHTTP_CANNOT_CONNECT"
                ),
                0,
            );
        }

        // If caller declared a larger body than optional bytes, wait for WinHttpWriteData calls.
        if (dw_total_length as usize) > initial_body.len() {
            let mut table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) {
                req.state = RequestState::Writing {
                    send_headers,
                    body: initial_body,
                };
            }
            drop(table);
            return self.succeed_with(
                "WinHttpSendRequest",
                format!("WinHttpSendRequest(0x{h_request:x}) -> TRUE (awaiting WriteData)"),
                1,
            );
        }

        let res = if let Some(trust_store) = tls_trust {
            perform_loopback_https_request(
                &server_name,
                server_port,
                user_agent.as_deref(),
                &req_snapshot,
                send_headers.as_deref(),
                &initial_body,
                trust_store,
            )
        } else {
            perform_loopback_http_request(
                &server_name,
                server_port,
                user_agent.as_deref(),
                &req_snapshot,
                send_headers.as_deref(),
                &initial_body,
            )
            .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))
        };
        match res {
            Ok(response) => {
                let mut table = self
                    .handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) {
                    req.state = RequestState::Sent { response };
                }
                drop(table);
                self.succeed_with(
                    "WinHttpSendRequest",
                    format!(
                        "WinHttpSendRequest(0x{h_request:x}, loopback, secure={is_secure}) -> TRUE"
                    ),
                    1,
                )
            }
            Err((err_code, msg)) => self.fail_with(
                "WinHttpSendRequest",
                err_code,
                format!(
                    "WinHttpSendRequest(0x{h_request:x}, loopback failed: {msg}) -> {err_code}"
                ),
                0,
            ),
        }
    }

    /// `WinHttpWriteData` -> appends request body bytes during deferred-body send state.
    ///
    /// # Safety
    /// Non-null buffer / output pointers must reference valid guest memory.
    pub unsafe fn write_data(
        &self,
        h_request: usize,
        lp_buffer: *const c_void,
        dw_number_of_bytes_to_write: u32,
        lpdw_number_of_bytes_written: *mut u32,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                "WinHttpWriteData",
                err,
                format!("WinHttpWriteData(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        if dw_number_of_bytes_to_write > 0 && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpWriteData",
                ERROR_INVALID_PARAMETER,
                "WinHttpWriteData invalid buffer pointer".to_owned(),
                0,
            );
        }
        if !lpdw_number_of_bytes_written.is_null()
            && !is_valid_guest_ptr(lpdw_number_of_bytes_written)
        {
            return self.fail_with(
                "WinHttpWriteData",
                ERROR_INVALID_PARAMETER,
                "WinHttpWriteData invalid bytes-written pointer".to_owned(),
                0,
            );
        }

        let mut chunk = vec![0u8; dw_number_of_bytes_to_write as usize];
        if dw_number_of_bytes_to_write > 0 {
            unsafe {
                ptr::copy_nonoverlapping(
                    lp_buffer.cast::<u8>(),
                    chunk.as_mut_ptr(),
                    dw_number_of_bytes_to_write as usize,
                );
            }
        }

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) else {
            return self.fail_with(
                "WinHttpWriteData",
                ERROR_INVALID_HANDLE,
                format!("WinHttpWriteData(0x{h_request:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
        };
        let RequestState::Writing { body, .. } = &mut req.state else {
            return self.fail_with(
                "WinHttpWriteData",
                ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                format!("WinHttpWriteData(0x{h_request:x}) -> INCORRECT_HANDLE_STATE"),
                0,
            );
        };
        body.extend_from_slice(&chunk);
        drop(table);

        if !lpdw_number_of_bytes_written.is_null() {
            unsafe {
                ptr::write_unaligned(lpdw_number_of_bytes_written, dw_number_of_bytes_to_write)
            };
        }
        self.succeed_with(
            "WinHttpWriteData",
            format!("WinHttpWriteData(0x{h_request:x}, {dw_number_of_bytes_to_write}) -> TRUE"),
            1,
        )
    }

    /// `WinHttpReceiveResponse` -> flushes any pending `WinHttpWriteData` request body over
    /// loopback TCP and transitions the handle to `Received` so headers and body can be queried.
    pub fn receive_response(&self, h_request: usize, _lp_reserved: *mut c_void) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                "WinHttpReceiveResponse",
                err,
                format!("WinHttpReceiveResponse(0x{h_request:x}) -> {err}"),
                0,
            );
        }

        let pending_write = {
            let mut table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) else {
                return self.fail_with(
                    "WinHttpReceiveResponse",
                    ERROR_INVALID_HANDLE,
                    format!("WinHttpReceiveResponse(0x{h_request:x}) -> ERROR_INVALID_HANDLE"),
                    0,
                );
            };
            match std::mem::take(&mut req.state) {
                RequestState::Sent { response } => {
                    req.state = RequestState::Received { response };
                    return self.succeed_with(
                        "WinHttpReceiveResponse",
                        format!("WinHttpReceiveResponse(0x{h_request:x}) -> TRUE"),
                        1,
                    );
                }
                RequestState::Writing {
                    send_headers, body, ..
                } => {
                    let req_snap = req.clone();
                    let conn_handle = req.connect_handle;
                    let Some(HandleEntry::Connect(conn)) = table.entries.get(&conn_handle) else {
                        return self.fail_with(
                            "WinHttpReceiveResponse",
                            ERROR_INVALID_HANDLE,
                            format!("WinHttpReceiveResponse(0x{h_request:x}) orphaned connect"),
                            0,
                        );
                    };
                    let ua = match table.entries.get(&conn.session_handle) {
                        Some(HandleEntry::Session(s)) => s.user_agent.clone(),
                        _ => None,
                    };
                    (
                        conn.server_name.clone(),
                        conn.server_port,
                        ua,
                        req_snap,
                        send_headers,
                        body,
                    )
                }
                other => {
                    req.state = other;
                    return self.fail_with(
                        "WinHttpReceiveResponse",
                        ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                        format!(
                            "WinHttpReceiveResponse(0x{h_request:x}) -> INCORRECT_HANDLE_STATE"
                        ),
                        0,
                    );
                }
            }
        };

        let (server_name, server_port, user_agent, req_snap, send_headers, body) = pending_write;
        let is_secure = (req_snap.flags & WINHTTP_FLAG_SECURE) != 0;
        let tls_trust = if is_secure {
            self.loopback_tls_trust_store()
        } else {
            None
        };
        if !is_loopback_host(&server_name) || (is_secure && tls_trust.is_none()) {
            return self.fail_with(
                "WinHttpReceiveResponse",
                ERROR_WINHTTP_CANNOT_CONNECT,
                format!(
                    "WinHttpReceiveResponse(0x{h_request:x}) non-loopback or offline TLS rejected"
                ),
                0,
            );
        }
        let res = if let Some(trust_store) = tls_trust {
            perform_loopback_https_request(
                &server_name,
                server_port,
                user_agent.as_deref(),
                &req_snap,
                send_headers.as_deref(),
                &body,
                trust_store,
            )
        } else {
            perform_loopback_http_request(
                &server_name,
                server_port,
                user_agent.as_deref(),
                &req_snap,
                send_headers.as_deref(),
                &body,
            )
            .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))
        };
        match res {
            Ok(response) => {
                let mut table = self
                    .handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) {
                    req.state = RequestState::Received { response };
                }
                drop(table);
                self.succeed_with(
                    "WinHttpReceiveResponse",
                    format!("WinHttpReceiveResponse(0x{h_request:x}) -> TRUE"),
                    1,
                )
            }
            Err((err_code, msg)) => self.fail_with(
                "WinHttpReceiveResponse",
                err_code,
                format!("WinHttpReceiveResponse(0x{h_request:x}) loopback failed: {msg}"),
                0,
            ),
        }
    }

    /// `WinHttpQueryHeaders` -> queries received HTTP/1.1 response status and headers.
    ///
    /// # Safety
    /// Any non-null pointer arguments must reference valid guest memory.
    pub unsafe fn query_headers(
        &self,
        h_request: usize,
        dw_info_level: u32,
        pwsz_name: *const u16,
        lp_buffer: *mut c_void,
        lpdw_buffer_length: *mut u32,
        lpdw_index: *mut u32,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                "WinHttpQueryHeaders",
                err,
                format!("WinHttpQueryHeaders(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        if !is_valid_guest_ptr(lpdw_buffer_length) {
            return self.fail_with(
                "WinHttpQueryHeaders",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryHeaders invalid buffer length pointer".to_owned(),
                0,
            );
        }
        if !pwsz_name.is_null() && !is_valid_guest_ptr(pwsz_name) {
            return self.fail_with(
                "WinHttpQueryHeaders",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryHeaders invalid header name pointer".to_owned(),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpQueryHeaders",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryHeaders invalid output buffer pointer".to_owned(),
                0,
            );
        }
        if !lpdw_index.is_null() && !is_valid_guest_ptr(lpdw_index) {
            return self.fail_with(
                "WinHttpQueryHeaders",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryHeaders invalid index pointer".to_owned(),
                0,
            );
        }

        let response = {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match table.entries.get(&h_request) {
                Some(HandleEntry::Request(req)) => match &req.state {
                    RequestState::Received { response } => response.clone(),
                    _ => {
                        return self.fail_with(
                            "WinHttpQueryHeaders",
                            ERROR_WINHTTP_HEADER_NOT_FOUND,
                            format!("WinHttpQueryHeaders(0x{h_request:x}) -> HEADER_NOT_FOUND"),
                            0,
                        );
                    }
                },
                _ => {
                    return self.fail_with(
                        "WinHttpQueryHeaders",
                        ERROR_INVALID_HANDLE,
                        format!("WinHttpQueryHeaders(0x{h_request:x}) -> ERROR_INVALID_HANDLE"),
                        0,
                    );
                }
            }
        };

        let as_number = (dw_info_level & WINHTTP_QUERY_FLAG_NUMBER) != 0;
        let query_id = dw_info_level & 0xFFFF;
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
            WINHTTP_QUERY_STATUS_CODE => (response.status_code.to_string(), start_idx),
            WINHTTP_QUERY_STATUS_TEXT => (response.status_text.clone(), start_idx),
            WINHTTP_QUERY_VERSION => (response.version.clone(), start_idx),
            WINHTTP_QUERY_CONTENT_TYPE => match find_header("content-type") {
                Some(pair) => pair,
                None => {
                    return self.fail_with(
                        "WinHttpQueryHeaders",
                        ERROR_WINHTTP_HEADER_NOT_FOUND,
                        "WinHttpQueryHeaders(Content-Type) -> HEADER_NOT_FOUND".to_owned(),
                        0,
                    );
                }
            },
            WINHTTP_QUERY_CONTENT_LENGTH => match find_header("content-length") {
                Some(pair) => pair,
                None => (response.body.len().to_string(), start_idx),
            },
            WINHTTP_QUERY_RAW_HEADERS => {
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
            WINHTTP_QUERY_RAW_HEADERS_CRLF => {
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
            WINHTTP_QUERY_CUSTOM => {
                if pwsz_name.is_null() {
                    return self.fail_with(
                        "WinHttpQueryHeaders",
                        ERROR_INVALID_PARAMETER,
                        "WinHttpQueryHeaders(CUSTOM) null header name".to_owned(),
                        0,
                    );
                }
                let name = unsafe { read_len_or_nul_wstr(pwsz_name, u32::MAX) };
                match find_header(&name) {
                    Some(pair) => pair,
                    None => {
                        return self.fail_with(
                            "WinHttpQueryHeaders",
                            ERROR_WINHTTP_HEADER_NOT_FOUND,
                            format!("WinHttpQueryHeaders({name}) -> HEADER_NOT_FOUND"),
                            0,
                        );
                    }
                }
            }
            _ => {
                return self.fail_with(
                    "WinHttpQueryHeaders",
                    ERROR_WINHTTP_HEADER_NOT_FOUND,
                    format!("WinHttpQueryHeaders(id={query_id}) -> HEADER_NOT_FOUND"),
                    0,
                );
            }
        };

        let avail = unsafe { ptr::read_unaligned(lpdw_buffer_length) };
        if as_number {
            let Ok(num) = value_str.trim().parse::<u32>() else {
                return self.fail_with(
                    "WinHttpQueryHeaders",
                    ERROR_INVALID_PARAMETER,
                    format!("WinHttpQueryHeaders numeric parse failed for {value_str:?}"),
                    0,
                );
            };
            let need = size_of::<u32>() as u32;
            if lp_buffer.is_null() || avail < need {
                unsafe { ptr::write_unaligned(lpdw_buffer_length, need) };
                return self.fail_with(
                    "WinHttpQueryHeaders",
                    ERROR_INSUFFICIENT_BUFFER,
                    "WinHttpQueryHeaders numeric -> INSUFFICIENT_BUFFER".to_owned(),
                    0,
                );
            }
            unsafe {
                ptr::write_unaligned(lp_buffer.cast::<u32>(), num);
                ptr::write_unaligned(lpdw_buffer_length, need);
                if !lpdw_index.is_null() {
                    ptr::write_unaligned(lpdw_index, next_idx as u32);
                }
            }
            return self.succeed_with(
                "WinHttpQueryHeaders",
                format!("WinHttpQueryHeaders(0x{h_request:x}, id={query_id}, num={num}) -> TRUE"),
                1,
            );
        }

        let wide: Vec<u16> = value_str.encode_utf16().chain(std::iter::once(0)).collect();
        let need_bytes = (wide.len() * 2) as u32;
        if lp_buffer.is_null() || avail < need_bytes {
            unsafe { ptr::write_unaligned(lpdw_buffer_length, need_bytes) };
            return self.fail_with(
                "WinHttpQueryHeaders",
                ERROR_INSUFFICIENT_BUFFER,
                "WinHttpQueryHeaders string -> INSUFFICIENT_BUFFER".to_owned(),
                0,
            );
        }
        unsafe {
            ptr::copy_nonoverlapping(
                wide.as_ptr().cast::<u8>(),
                lp_buffer.cast::<u8>(),
                need_bytes as usize,
            );
            // Per WinHTTP docs, on success *lpdwBufferLength receives bytes written excluding trailing NUL.
            ptr::write_unaligned(lpdw_buffer_length, need_bytes.saturating_sub(2));
            if !lpdw_index.is_null() {
                ptr::write_unaligned(lpdw_index, next_idx as u32);
            }
        }
        self.succeed_with(
            "WinHttpQueryHeaders",
            format!("WinHttpQueryHeaders(0x{h_request:x}, id={query_id}) -> TRUE"),
            1,
        )
    }

    /// `WinHttpQueryDataAvailable` -> reports remaining unread response body bytes.
    ///
    /// # Safety
    /// When non-null, `lpdw_number_of_bytes_available` must point to a writable `u32`.
    pub unsafe fn query_data_available(
        &self,
        h_request: usize,
        lpdw_number_of_bytes_available: *mut u32,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                "WinHttpQueryDataAvailable",
                err,
                format!("WinHttpQueryDataAvailable(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        if !lpdw_number_of_bytes_available.is_null()
            && !is_valid_guest_ptr(lpdw_number_of_bytes_available)
        {
            return self.fail_with(
                "WinHttpQueryDataAvailable",
                ERROR_INVALID_PARAMETER,
                "WinHttpQueryDataAvailable invalid out pointer".to_owned(),
                0,
            );
        }

        let table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let avail_opt = match table.entries.get(&h_request) {
            Some(HandleEntry::Request(req)) => match &req.state {
                RequestState::Received { response } => {
                    Some(response.body.len().saturating_sub(response.read_pos) as u32)
                }
                _ => None,
            },
            _ => None,
        };
        drop(table);

        let Some(avail) = avail_opt else {
            if !lpdw_number_of_bytes_available.is_null() {
                unsafe { ptr::write_unaligned(lpdw_number_of_bytes_available, 0) };
            }
            return self.fail_with(
                "WinHttpQueryDataAvailable",
                ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                format!("WinHttpQueryDataAvailable(0x{h_request:x}) -> INCORRECT_HANDLE_STATE"),
                0,
            );
        };
        if !lpdw_number_of_bytes_available.is_null() {
            unsafe { ptr::write_unaligned(lpdw_number_of_bytes_available, avail) };
        }
        self.succeed_with(
            "WinHttpQueryDataAvailable",
            format!("WinHttpQueryDataAvailable(0x{h_request:x}) -> {avail}"),
            1,
        )
    }

    /// `WinHttpReadData` -> reads received HTTP/1.1 response body bytes into `lp_buffer`.
    ///
    /// # Safety
    /// Non-null output pointers must reference writable guest memory.
    pub unsafe fn read_data(
        &self,
        h_request: usize,
        lp_buffer: *mut c_void,
        dw_number_of_bytes_to_read: u32,
        lpdw_number_of_bytes_read: *mut u32,
    ) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                "WinHttpReadData",
                err,
                format!("WinHttpReadData(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        if dw_number_of_bytes_to_read > 0 && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpReadData",
                ERROR_INVALID_PARAMETER,
                "WinHttpReadData invalid buffer pointer".to_owned(),
                0,
            );
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return self.fail_with(
                "WinHttpReadData",
                ERROR_INVALID_PARAMETER,
                "WinHttpReadData low non-null buffer pointer".to_owned(),
                0,
            );
        }
        if !lpdw_number_of_bytes_read.is_null() && !is_valid_guest_ptr(lpdw_number_of_bytes_read) {
            return self.fail_with(
                "WinHttpReadData",
                ERROR_INVALID_PARAMETER,
                "WinHttpReadData invalid bytes-read pointer".to_owned(),
                0,
            );
        }

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let read_result = match table.entries.get_mut(&h_request) {
            Some(HandleEntry::Request(req)) => match &mut req.state {
                RequestState::Received { response } => {
                    let rem = response.body.len().saturating_sub(response.read_pos);
                    let to_read = (dw_number_of_bytes_to_read as usize).min(rem);
                    let chunk =
                        response.body[response.read_pos..response.read_pos + to_read].to_vec();
                    response.read_pos += to_read;
                    Some(chunk)
                }
                _ => None,
            },
            _ => None,
        };
        drop(table);

        let Some(chunk) = read_result else {
            if !lpdw_number_of_bytes_read.is_null() {
                unsafe { ptr::write_unaligned(lpdw_number_of_bytes_read, 0) };
            }
            return self.fail_with(
                "WinHttpReadData",
                ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                format!("WinHttpReadData(0x{h_request:x}) -> INCORRECT_HANDLE_STATE"),
                0,
            );
        };

        if !chunk.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(chunk.as_ptr(), lp_buffer.cast::<u8>(), chunk.len());
            }
        }
        if !lpdw_number_of_bytes_read.is_null() {
            unsafe { ptr::write_unaligned(lpdw_number_of_bytes_read, chunk.len() as u32) };
        }
        self.succeed_with(
            "WinHttpReadData",
            format!("WinHttpReadData(0x{h_request:x}) -> {} bytes", chunk.len()),
            1,
        )
    }

    /// `WinHttpCreateUrl` -> formats a `URL_COMPONENTSW` struct into a UTF-16LE URL string.
    ///
    /// # Safety
    /// Pointers inside `lp_url_components` and `pwsz_url` must reference valid guest memory.
    pub unsafe fn create_url(
        &self,
        lp_url_components: *const URL_COMPONENTSW,
        dw_flags: u32,
        pwsz_url: *mut u16,
        pdw_url_length: *mut u32,
    ) -> i32 {
        if !is_valid_guest_ptr(lp_url_components) || !is_valid_guest_ptr(pdw_url_length) {
            return self.fail_with(
                "WinHttpCreateUrl",
                ERROR_INVALID_PARAMETER,
                "WinHttpCreateUrl invalid pointer".to_owned(),
                0,
            );
        }
        let comp = unsafe { ptr::read_unaligned(lp_url_components) };
        if comp.dw_struct_size != size_of::<URL_COMPONENTSW>() as u32 {
            return self.fail_with(
                "WinHttpCreateUrl",
                ERROR_INVALID_PARAMETER,
                "WinHttpCreateUrl invalid dwStructSize".to_owned(),
                0,
            );
        }

        let read_comp = |p: *mut u16, len: u32| -> String {
            if p.is_null() || !is_valid_guest_ptr(p) {
                return String::new();
            }
            if len == 0 {
                unsafe { read_len_or_nul_wstr(p, u32::MAX) }
            } else {
                unsafe { read_len_or_nul_wstr(p, len) }
            }
        };

        let scheme_raw = read_comp(comp.lpsz_scheme, comp.dw_scheme_length);
        let scheme = if !scheme_raw.is_empty() {
            scheme_raw.to_ascii_lowercase()
        } else if comp.n_scheme == INTERNET_SCHEME_HTTPS {
            "https".to_owned()
        } else {
            "http".to_owned()
        };
        let host = read_comp(comp.lpsz_host_name, comp.dw_host_name_length);
        if host.is_empty() {
            return self.fail_with(
                "WinHttpCreateUrl",
                ERROR_WINHTTP_INVALID_URL,
                "WinHttpCreateUrl missing host".to_owned(),
                0,
            );
        }
        let user = read_comp(comp.lpsz_user_name, comp.dw_user_name_length);
        let pass = read_comp(comp.lpsz_password, comp.dw_password_length);
        let mut path = read_comp(comp.lpsz_url_path, comp.dw_url_path_length);
        let extra = read_comp(comp.lpsz_extra_info, comp.dw_extra_info_length);

        if (dw_flags & ICU_ESCAPE) != 0 {
            path = path.replace(' ', "%20");
        }

        let mut url = format!("{scheme}://");
        if !user.is_empty() {
            url.push_str(&user);
            if !pass.is_empty() {
                url.push(':');
                url.push_str(&pass);
            }
            url.push('@');
        }
        if host.contains(':') && !host.starts_with('[') {
            url.push('[');
            url.push_str(&host);
            url.push(']');
        } else {
            url.push_str(&host);
        }
        let default_port = if scheme == "https" {
            INTERNET_DEFAULT_HTTPS_PORT
        } else {
            INTERNET_DEFAULT_HTTP_PORT
        };
        if comp.n_port != 0 && comp.n_port != default_port {
            url.push(':');
            url.push_str(&comp.n_port.to_string());
        }
        if !path.is_empty() {
            if !path.starts_with('/') {
                url.push('/');
            }
            url.push_str(&path);
        }
        url.push_str(&extra);

        let wide: Vec<u16> = url.encode_utf16().collect();
        let cap = unsafe { ptr::read_unaligned(pdw_url_length) } as usize;
        if pwsz_url.is_null() || cap < wide.len() + 1 {
            unsafe { ptr::write_unaligned(pdw_url_length, (wide.len() + 1) as u32) };
            return self.fail_with(
                "WinHttpCreateUrl",
                ERROR_INSUFFICIENT_BUFFER,
                "WinHttpCreateUrl buffer too small -> ERROR_INSUFFICIENT_BUFFER".to_owned(),
                0,
            );
        }
        unsafe {
            if !wide.is_empty() {
                ptr::copy_nonoverlapping(wide.as_ptr(), pwsz_url, wide.len());
            }
            ptr::write_unaligned(pwsz_url.add(wide.len()), 0);
            ptr::write_unaligned(pdw_url_length, wide.len() as u32);
        }
        self.succeed_with(
            "WinHttpCreateUrl",
            format!("WinHttpCreateUrl -> {url:?}"),
            1,
        )
    }

    /// `WinHttpCrackUrl` -> pure-Rust UTF-16 URL parser populating `URL_COMPONENTSW`.
    ///
    /// # Safety
    /// `pwsz_url` and `lp_url_components` (and any non-null component output buffers) must point
    /// to valid guest memory.
    pub unsafe fn crack_url(
        &self,
        pwsz_url: *const u16,
        dw_url_length: u32,
        dw_flags: u32,
        lp_url_components: *mut URL_COMPONENTSW,
    ) -> i32 {
        if !is_valid_guest_ptr(pwsz_url) || !is_valid_guest_ptr(lp_url_components) {
            return self.fail_with(
                "WinHttpCrackUrl",
                ERROR_INVALID_PARAMETER,
                "WinHttpCrackUrl invalid pointer".to_owned(),
                0,
            );
        }

        // SAFETY: `lp_url_components` passed `is_valid_guest_ptr`.
        let mut comp = unsafe { ptr::read_unaligned(lp_url_components) };
        if comp.dw_struct_size != size_of::<URL_COMPONENTSW>() as u32 {
            return self.fail_with(
                "WinHttpCrackUrl",
                ERROR_INVALID_PARAMETER,
                format!(
                    "WinHttpCrackUrl bad dwStructSize={} (expected {})",
                    comp.dw_struct_size,
                    size_of::<URL_COMPONENTSW>()
                ),
                0,
            );
        }

        for ptr_val in [
            comp.lpsz_scheme,
            comp.lpsz_host_name,
            comp.lpsz_user_name,
            comp.lpsz_password,
            comp.lpsz_url_path,
            comp.lpsz_extra_info,
        ] {
            if !ptr_val.is_null() && !is_valid_guest_ptr(ptr_val) {
                return self.fail_with(
                    "WinHttpCrackUrl",
                    ERROR_INVALID_PARAMETER,
                    "WinHttpCrackUrl low non-null component buffer pointer".to_owned(),
                    0,
                );
            }
        }

        // SAFETY: `pwsz_url` passed `is_valid_guest_ptr`.
        let units = match unsafe { read_url_units(pwsz_url, dw_url_length) } {
            Ok(u) => u,
            Err(code) => {
                return self.fail_with(
                    "WinHttpCrackUrl",
                    code,
                    format!("WinHttpCrackUrl unreadable URL -> {code}"),
                    0,
                );
            }
        };

        let parsed = match parse_utf16_url(&units, dw_flags) {
            Ok(p) => p,
            Err(code) => {
                return self.fail_with(
                    "WinHttpCrackUrl",
                    code,
                    format!("WinHttpCrackUrl parse failed -> {code}"),
                    0,
                );
            }
        };

        // Pre-flight check copy-mode buffer lengths so partial writes are avoided.
        let mut insufficient = false;
        let check_pairs = [
            (comp.lpsz_scheme, &mut comp.dw_scheme_length, &parsed.scheme),
            (
                comp.lpsz_host_name,
                &mut comp.dw_host_name_length,
                &parsed.host,
            ),
            (
                comp.lpsz_user_name,
                &mut comp.dw_user_name_length,
                &parsed.user,
            ),
            (
                comp.lpsz_password,
                &mut comp.dw_password_length,
                &parsed.password,
            ),
            (
                comp.lpsz_url_path,
                &mut comp.dw_url_path_length,
                &parsed.path,
            ),
            (
                comp.lpsz_extra_info,
                &mut comp.dw_extra_info_length,
                &parsed.extra_info,
            ),
        ];
        for (buf_ptr, len_field, range) in check_pairs {
            if !buf_ptr.is_null() {
                let needed = range.len() + 1;
                if (*len_field as usize) < needed {
                    *len_field = needed as u32;
                    insufficient = true;
                }
            }
        }
        if insufficient {
            // SAFETY: `lp_url_components` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lp_url_components, comp) };
            return self.fail_with(
                "WinHttpCrackUrl",
                ERROR_INSUFFICIENT_BUFFER,
                "WinHttpCrackUrl buffer too small -> ERROR_INSUFFICIENT_BUFFER".to_owned(),
                0,
            );
        }

        let fields = [
            (
                &mut comp.lpsz_scheme,
                &mut comp.dw_scheme_length,
                &parsed.scheme,
            ),
            (
                &mut comp.lpsz_host_name,
                &mut comp.dw_host_name_length,
                &parsed.host,
            ),
            (
                &mut comp.lpsz_user_name,
                &mut comp.dw_user_name_length,
                &parsed.user,
            ),
            (
                &mut comp.lpsz_password,
                &mut comp.dw_password_length,
                &parsed.password,
            ),
            (
                &mut comp.lpsz_url_path,
                &mut comp.dw_url_path_length,
                &parsed.path,
            ),
            (
                &mut comp.lpsz_extra_info,
                &mut comp.dw_extra_info_length,
                &parsed.extra_info,
            ),
        ];
        for (ptr_field, len_field, range) in fields {
            // SAFETY: Copy-mode buffers were validated and checked for `range.len() + 1` capacity.
            unsafe { apply_url_component(pwsz_url, &units, range, ptr_field, len_field) };
        }
        comp.n_scheme = parsed.n_scheme;
        comp.n_port = parsed.n_port;

        // SAFETY: `lp_url_components` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(lp_url_components, comp) };
        self.succeed_with(
            "WinHttpCrackUrl",
            format!(
                "WinHttpCrackUrl(scheme={}, port={}) -> TRUE",
                parsed.n_scheme, parsed.n_port
            ),
            1,
        )
    }

    /// `WinHttpGetIEProxyConfigForCurrentUser` -> zeroes caller struct and returns `1`.
    ///
    /// # Safety
    /// `p_proxy_config` must point to a writable `WINHTTP_CURRENT_USER_IE_PROXY_CONFIG`.
    pub unsafe fn get_ie_proxy_config_for_current_user(
        &self,
        p_proxy_config: *mut WINHTTP_CURRENT_USER_IE_PROXY_CONFIG,
    ) -> i32 {
        if !is_valid_guest_ptr(p_proxy_config) {
            return self.fail_with(
                "WinHttpGetIEProxyConfigForCurrentUser",
                ERROR_INVALID_PARAMETER,
                "WinHttpGetIEProxyConfigForCurrentUser invalid pointer".to_owned(),
                0,
            );
        }
        // SAFETY: `p_proxy_config` passed `is_valid_guest_ptr`.
        unsafe {
            ptr::write_unaligned(
                p_proxy_config,
                WINHTTP_CURRENT_USER_IE_PROXY_CONFIG::default(),
            );
        }
        self.succeed_with(
            "WinHttpGetIEProxyConfigForCurrentUser",
            "WinHttpGetIEProxyConfigForCurrentUser() -> zeroed TRUE".to_owned(),
            1,
        )
    }

    /// `WinHttpGetDefaultProxyConfiguration` -> writes `WINHTTP_ACCESS_TYPE_NO_PROXY` (`1`), returns `1`.
    ///
    /// # Safety
    /// `p_proxy_info` must point to a writable `WINHTTP_PROXY_INFO`.
    pub unsafe fn get_default_proxy_configuration(
        &self,
        p_proxy_info: *mut WINHTTP_PROXY_INFO,
    ) -> i32 {
        if !is_valid_guest_ptr(p_proxy_info) {
            return self.fail_with(
                "WinHttpGetDefaultProxyConfiguration",
                ERROR_INVALID_PARAMETER,
                "WinHttpGetDefaultProxyConfiguration invalid pointer".to_owned(),
                0,
            );
        }
        // SAFETY: `p_proxy_info` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(p_proxy_info, WINHTTP_PROXY_INFO::default()) };
        self.succeed_with(
            "WinHttpGetDefaultProxyConfiguration",
            "WinHttpGetDefaultProxyConfiguration() -> NO_PROXY TRUE".to_owned(),
            1,
        )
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
            Some(_) => Some(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE),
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
            Some(_) => ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
            None => ERROR_INVALID_HANDLE,
        }
    }
}

/// Component ranges parsed from a WinHTTP UTF-16 URL string.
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
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_optional_wstr(ptr: *const u16, max_units: usize) -> Result<Option<String>, ()> {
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
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Ok(Some(String::from_utf16_lossy(&units)))
}

unsafe fn read_required_wstr(ptr: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: `ptr` passed `is_valid_guest_ptr`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

unsafe fn read_len_or_nul_wstr(ptr: *const u16, len: u32) -> String {
    let mut units = Vec::new();
    if len == u32::MAX {
        for i in 0..MAX_WSTRING_UNITS {
            // SAFETY: Caller validated `ptr` with `is_valid_guest_ptr`.
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            units.push(u);
        }
    } else {
        let count = (len as usize).min(MAX_WSTRING_UNITS);
        for i in 0..count {
            // SAFETY: Caller validated `ptr` with `is_valid_guest_ptr`.
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            units.push(u);
        }
    }
    String::from_utf16_lossy(&units)
}

unsafe fn read_optional_wstr_array(arr: *const *const u16) -> Result<Vec<String>, ()> {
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
        // SAFETY: `read_optional_wstr` checks `is_valid_guest_ptr`.
        let Some(item) = (unsafe { read_optional_wstr(item_ptr, MAX_WSTRING_UNITS)? }) else {
            break;
        };
        out.push(item);
    }
    Ok(out)
}

unsafe fn read_url_units(pwsz_url: *const u16, dw_url_length: u32) -> Result<Vec<u16>, u32> {
    let mut units = Vec::new();
    if dw_url_length == 0 {
        for i in 0..MAX_URL_UNITS {
            // SAFETY: Caller validated `pwsz_url` with `is_valid_guest_ptr`.
            let u = unsafe { ptr::read_unaligned(pwsz_url.add(i)) };
            if u == 0 {
                if units.is_empty() {
                    return Err(ERROR_WINHTTP_INVALID_URL);
                }
                return Ok(units);
            }
            units.push(u);
        }
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    if (dw_url_length as usize) > MAX_URL_UNITS {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    units.reserve(dw_url_length as usize);
    for i in 0..(dw_url_length as usize) {
        // SAFETY: Caller validated `pwsz_url` with `is_valid_guest_ptr`.
        let u = unsafe { ptr::read_unaligned(pwsz_url.add(i)) };
        if u == 0 {
            return Err(ERROR_WINHTTP_INVALID_URL);
        }
        units.push(u);
    }
    Ok(units)
}

fn find_scheme_separator(units: &[u16]) -> Option<usize> {
    let colon = b':' as u16;
    let slash = b'/' as u16;
    units
        .windows(3)
        .position(|w| w[0] == colon && w[1] == slash && w[2] == slash)
}

fn is_valid_scheme_unit(u: u16) -> bool {
    let Ok(b) = u8::try_from(u) else {
        return false;
    };
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')
}

fn eq_ascii_ignore_case(units: &[u16], ascii: &[u8]) -> bool {
    if units.len() != ascii.len() {
        return false;
    }
    units
        .iter()
        .zip(ascii.iter())
        .all(|(&u, &a)| u8::try_from(u).is_ok_and(|b| b.eq_ignore_ascii_case(&a)))
}

pub fn parse_port_units(units: &[u16], default_port: u16) -> Result<u16, u32> {
    if units.is_empty() {
        return Ok(default_port);
    }
    let mut acc: u32 = 0;
    for &u in units {
        let Ok(b) = u8::try_from(u) else {
            return Err(ERROR_WINHTTP_INVALID_URL);
        };
        if !b.is_ascii_digit() {
            return Err(ERROR_WINHTTP_INVALID_URL);
        }
        acc = acc * 10 + u32::from(b - b'0');
        if acc > u32::from(u16::MAX) {
            return Err(ERROR_WINHTTP_INVALID_URL);
        }
    }
    Ok(acc as u16)
}

#[must_use]
pub fn is_valid_host_units(units: &[u16]) -> bool {
    if units.is_empty() {
        return false;
    }
    for &u in units {
        if u <= 0x20 {
            return false;
        }
        if matches!(
            u,
            0x2F /* '/' */ | 0x3F /* '?' */ | 0x23 /* '#' */ | 0x40 /* '@' */
        ) {
            return false;
        }
    }
    true
}

pub fn parse_utf16_url(units: &[u16], dw_flags: u32) -> Result<ParsedUrlRanges, u32> {
    let Some(sep_idx) = find_scheme_separator(units) else {
        return Err(ERROR_WINHTTP_INVALID_URL);
    };
    if sep_idx == 0 || !units[..sep_idx].iter().copied().all(is_valid_scheme_unit) {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    let scheme = 0..sep_idx;
    let (n_scheme, default_port) = if eq_ascii_ignore_case(&units[scheme.clone()], b"http") {
        (INTERNET_SCHEME_HTTP, INTERNET_DEFAULT_HTTP_PORT)
    } else if eq_ascii_ignore_case(&units[scheme.clone()], b"https") {
        (INTERNET_SCHEME_HTTPS, INTERNET_DEFAULT_HTTPS_PORT)
    } else {
        return Err(ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
    };

    let auth_start = sep_idx + 3;
    let auth_end = units[auth_start..]
        .iter()
        .position(|&u| matches!(u, 0x2F /* '/' */ | 0x3F /* '?' */ | 0x23 /* '#' */))
        .map_or(units.len(), |rel| auth_start + rel);
    let authority = &units[auth_start..auth_end];
    if authority.is_empty() {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }

    let (user, password, hostport_start) =
        if let Some(at_rel) = authority.iter().rposition(|&u| u == (b'@' as u16)) {
            if (dw_flags & ICU_REJECT_USERPWD) != 0 {
                return Err(ERROR_WINHTTP_INVALID_URL);
            }
            let userinfo = &authority[..at_rel];
            let (u_range, p_range) =
                if let Some(colon_rel) = userinfo.iter().position(|&u| u == (b':' as u16)) {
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
        return Err(ERROR_WINHTTP_INVALID_URL);
    }

    let (host, n_port) = if hostport[0] == (b'[' as u16) {
        let Some(close_rel) = hostport.iter().position(|&u| u == (b']' as u16)) else {
            return Err(ERROR_WINHTTP_INVALID_URL);
        };
        if close_rel <= 1 {
            return Err(ERROR_WINHTTP_INVALID_URL);
        }
        let host_range = hostport_start..(hostport_start + close_rel + 1);
        let tail = &hostport[(close_rel + 1)..];
        let port = if tail.is_empty() {
            default_port
        } else if tail[0] == (b':' as u16) {
            parse_port_units(&tail[1..], default_port)?
        } else {
            return Err(ERROR_WINHTTP_INVALID_URL);
        };
        (host_range, port)
    } else if let Some(colon_rel) = hostport.iter().position(|&u| u == (b':' as u16)) {
        let host_range = hostport_start..(hostport_start + colon_rel);
        let port = parse_port_units(&hostport[(colon_rel + 1)..], default_port)?;
        (host_range, port)
    } else {
        (hostport_start..auth_end, default_port)
    };

    if !is_valid_host_units(&units[host.clone()]) {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }

    let (path, extra_info) = if let Some(extra_rel) = units[auth_end..]
        .iter()
        .position(|&u| matches!(u, 0x3F /* '?' */ | 0x23 /* '#' */))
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

unsafe fn apply_url_component(
    pwsz_url: *const u16,
    units: &[u16],
    range: &Range<usize>,
    ptr_field: &mut *mut u16,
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
            // SAFETY: `range.start < units.len()` and `pwsz_url` spans `units.len()` units.
            *ptr_field = unsafe { pwsz_url.add(range.start).cast_mut() };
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
    unsafe { ptr::write_unaligned(dst.add(range.len()), 0) };
    *len_field = range.len() as u32;
}

// ---- Win64 ABI Exports ----

/// Returns `true` strictly for loopback targets (`127.0.0.0/8`, `::1`, `[::1]`, `localhost`).
/// Never performs DNS lookups or permits external/LAN/unspecified hosts.
#[must_use]
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if let Ok(ip) = unbracketed.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    false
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
    timeouts: &WinHttpTimeouts,
) -> std::io::Result<TcpStream> {
    let addr = resolve_loopback_addr(server_name, server_port)
        .or_else(|| {
            if server_name.eq_ignore_ascii_case("localhost") {
                Some(SocketAddr::new(
                    IpAddr::V6(Ipv6Addr::LOCALHOST),
                    server_port,
                ))
            } else {
                None
            }
        })
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::PermissionDenied, "non-loopback"))?;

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
    if timeouts.read_timeout_valid() {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(
            timeouts.receive_ms.clamp(100, 30_000) as u64,
        )));
    }
    if timeouts.write_timeout_valid() {
        let _ = stream.set_write_timeout(Some(Duration::from_millis(
            timeouts.send_ms.clamp(100, 30_000) as u64,
        )));
    }
    Ok(stream)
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

fn parse_http11_response<R: BufRead>(reader: &mut R) -> std::io::Result<HttpResponseData> {
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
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
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse::<usize>().ok();
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.push((key, val));
        }
    }

    let resp_body = if is_chunked {
        read_chunked_body(reader)?
    } else if let Some(len) = content_length {
        let capped = len.min(64 * 1024 * 1024);
        let mut buf = vec![0u8; capped];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take(64 * 1024 * 1024)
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

fn perform_loopback_http_request(
    server_name: &str,
    server_port: u16,
    user_agent: Option<&str>,
    req: &RequestHandle,
    send_headers: Option<&str>,
    body: &[u8],
) -> std::io::Result<HttpResponseData> {
    let mut stream = connect_loopback_stream(server_name, server_port, &req.timeouts)?;
    let wire = format_http11_request(
        server_name,
        server_port,
        INTERNET_DEFAULT_HTTP_PORT,
        user_agent,
        req,
        send_headers,
        body,
    );
    stream.write_all(&wire)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    parse_http11_response(&mut reader)
}

fn perform_loopback_https_request(
    server_name: &str,
    server_port: u16,
    user_agent: Option<&str>,
    req: &RequestHandle,
    send_headers: Option<&str>,
    body: &[u8],
    trust_store: Tls13TrustStore,
) -> Result<HttpResponseData, (u32, String)> {
    let mut stream = connect_loopback_stream(server_name, server_port, &req.timeouts)
        .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))?;

    let mut tls_cfg = Tls13ClientConfig::new(server_name);
    tls_cfg.trust_store = trust_store;
    tls_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let mut tls = Tls13Client::new(tls_cfg);

    let ch = tls
        .build_client_hello()
        .map_err(|e| (ERROR_WINHTTP_SECURE_FAILURE, format!("{e:?}")))?;
    stream
        .write_all(&ch)
        .and_then(|()| stream.flush())
        .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))?;

    let mut io_buf = [0u8; 8192];
    while tls.state() != Tls13ClientState::Connected {
        let n = stream
            .read(&mut io_buf)
            .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))?;
        if n == 0 {
            return Err((
                ERROR_WINHTTP_SECURE_FAILURE,
                "peer closed during TLS 1.3 handshake".to_owned(),
            ));
        }
        let out = tls
            .process_incoming_bytes(&io_buf[..n])
            .map_err(|e| (ERROR_WINHTTP_SECURE_FAILURE, format!("{e:?}")))?;
        if !out.outbound_records.is_empty() {
            stream
                .write_all(&out.outbound_records)
                .and_then(|()| stream.flush())
                .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))?;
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
    let enc_req = tls
        .encrypt_app_data(&wire)
        .map_err(|e| (ERROR_WINHTTP_SECURE_FAILURE, format!("{e:?}")))?;
    stream
        .write_all(&enc_req)
        .and_then(|()| stream.flush())
        .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))?;

    let mut plaintext = Vec::new();
    const MAX_RESP_BYTES: usize = 64 * 1024 * 1024;
    loop {
        let n = stream
            .read(&mut io_buf)
            .map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))?;
        if n == 0 {
            break;
        }
        let out = tls
            .process_incoming_bytes(&io_buf[..n])
            .map_err(|e| (ERROR_WINHTTP_SECURE_FAILURE, format!("{e:?}")))?;
        if !out.outbound_records.is_empty() {
            let _ = stream
                .write_all(&out.outbound_records)
                .and_then(|()| stream.flush());
        }
        if !out.app_data.is_empty() {
            if plaintext.len().saturating_add(out.app_data.len()) > MAX_RESP_BYTES {
                return Err((
                    ERROR_WINHTTP_CANNOT_CONNECT,
                    "response exceeded size cap".to_owned(),
                ));
            }
            plaintext.extend_from_slice(&out.app_data);
        }
        if out.close_notify_received {
            break;
        }
    }

    if tls.state() == Tls13ClientState::Connected {
        if let Ok(cn) = tls.build_close_notify() {
            let _ = stream.write_all(&cn).and_then(|()| stream.flush());
        }
    }

    let mut cursor = std::io::Cursor::new(plaintext);
    parse_http11_response(&mut cursor).map_err(|e| (ERROR_WINHTTP_CANNOT_CONNECT, e.to_string()))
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

fn read_chunked_body<R: BufRead>(reader: &mut R) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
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
            // Drain trailing headers until empty line.
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 {
                    break;
                }
                if trailer.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > 64 * 1024 * 1024 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "chunked body too large",
            ));
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf)?;
    }
    Ok(out)
}

impl WinHttpTimeouts {
    fn read_timeout_valid(self) -> bool {
        self.receive_ms > 0
    }
    fn write_timeout_valid(self) -> bool {
        self.send_ms > 0
    }
}

win64_abi_fn!(hle_winhttp_check_platform() -> i32 {
    default_os_ext().winhttp_ext.check_platform()
});

win64_abi_fn!(hle_winhttp_open(
    psz_agent: *const u16,
    dw_access_type: u32,
    psz_proxy: *const u16,
    psz_proxy_bypass: *const u16,
    dw_flags: u32,
) -> usize {
    // SAFETY: Caller passes Win64 `LPCWSTR` / `DWORD` parameters per `WinHttpOpen`.
    unsafe {
        default_os_ext().winhttp_ext.open(
            psz_agent,
            dw_access_type,
            psz_proxy,
            psz_proxy_bypass,
            dw_flags,
        )
    }
});

win64_abi_fn!(hle_winhttp_connect(
    h_session: usize,
    pswz_server_name: *const u16,
    n_server_port: u16,
    dw_reserved: u32,
) -> usize {
    // SAFETY: Caller passes Win64 `HINTERNET`, `LPCWSTR`, `INTERNET_PORT`, `DWORD`.
    unsafe {
        default_os_ext().winhttp_ext.connect(
            h_session,
            pswz_server_name,
            n_server_port,
            dw_reserved,
        )
    }
});

win64_abi_fn!(hle_winhttp_open_request(
    h_connect: usize,
    pwsz_verb: *const u16,
    pwsz_object_name: *const u16,
    pwsz_version: *const u16,
    pwsz_referrer: *const u16,
    ppwsz_accept_types: *const *const u16,
    dw_flags: u32,
) -> usize {
    // SAFETY: Caller passes Win64 `HINTERNET` and wide string parameters per `WinHttpOpenRequest`.
    unsafe {
        default_os_ext().winhttp_ext.open_request(
            h_connect,
            pwsz_verb,
            pwsz_object_name,
            pwsz_version,
            pwsz_referrer,
            ppwsz_accept_types,
            dw_flags,
        )
    }
});

win64_abi_fn!(hle_winhttp_close_handle(h_internet: usize) -> i32 {
    default_os_ext().winhttp_ext.close_handle(h_internet)
});

win64_abi_fn!(hle_winhttp_set_timeouts(
    h_internet: usize,
    n_resolve_timeout: i32,
    n_connect_timeout: i32,
    n_send_timeout: i32,
    n_receive_timeout: i32,
) -> i32 {
    default_os_ext().winhttp_ext.set_timeouts(
        h_internet,
        n_resolve_timeout,
        n_connect_timeout,
        n_send_timeout,
        n_receive_timeout,
    )
});

win64_abi_fn!(hle_winhttp_set_option(
    h_internet: usize,
    dw_option: u32,
    lp_buffer: *const c_void,
    dw_buffer_length: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HINTERNET`, `DWORD`, `LPVOID`, `DWORD`.
    unsafe {
        default_os_ext().winhttp_ext.set_option(
            h_internet,
            dw_option,
            lp_buffer,
            dw_buffer_length,
        )
    }
});

win64_abi_fn!(hle_winhttp_query_option(
    h_internet: usize,
    dw_option: u32,
    lp_buffer: *mut c_void,
    lpdw_buffer_length: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HINTERNET`, `DWORD`, `LPVOID`, `LPDWORD`.
    unsafe {
        default_os_ext().winhttp_ext.query_option(
            h_internet,
            dw_option,
            lp_buffer,
            lpdw_buffer_length,
        )
    }
});

win64_abi_fn!(hle_winhttp_add_request_headers(
    h_request: usize,
    lpsz_headers: *const u16,
    dw_headers_length: u32,
    dw_modifiers: u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HINTERNET`, `LPCWSTR`, `DWORD`, `DWORD`.
    unsafe {
        default_os_ext().winhttp_ext.add_request_headers(
            h_request,
            lpsz_headers,
            dw_headers_length,
            dw_modifiers,
        )
    }
});

win64_abi_fn!(hle_winhttp_send_request(
    h_request: usize,
    lpsz_headers: *const u16,
    dw_headers_length: u32,
    lp_optional: *const c_void,
    dw_optional_length: u32,
    dw_total_length: u32,
    dw_context: usize,
) -> i32 {
    // SAFETY: Caller passes Win64 `WinHttpSendRequest` parameters.
    unsafe {
        default_os_ext().winhttp_ext.send_request(
            h_request,
            lpsz_headers,
            dw_headers_length,
            lp_optional,
            dw_optional_length,
            dw_total_length,
            dw_context,
        )
    }
});

win64_abi_fn!(hle_winhttp_receive_response(h_request: usize, lp_reserved: *mut c_void) -> i32 {
    default_os_ext()
        .winhttp_ext
        .receive_response(h_request, lp_reserved)
});

win64_abi_fn!(hle_winhttp_query_headers(
    h_request: usize,
    dw_info_level: u32,
    pwsz_name: *const u16,
    lp_buffer: *mut c_void,
    lpdw_buffer_length: *mut u32,
    lpdw_index: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `WinHttpQueryHeaders` parameters.
    unsafe {
        default_os_ext().winhttp_ext.query_headers(
            h_request,
            dw_info_level,
            pwsz_name,
            lp_buffer,
            lpdw_buffer_length,
            lpdw_index,
        )
    }
});

win64_abi_fn!(hle_winhttp_query_data_available(
    h_request: usize,
    lpdw_number_of_bytes_available: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `HINTERNET` and `LPDWORD`.
    unsafe {
        default_os_ext()
            .winhttp_ext
            .query_data_available(h_request, lpdw_number_of_bytes_available)
    }
});

win64_abi_fn!(hle_winhttp_read_data(
    h_request: usize,
    lp_buffer: *mut c_void,
    dw_number_of_bytes_to_read: u32,
    lpdw_number_of_bytes_read: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `WinHttpReadData` parameters.
    unsafe {
        default_os_ext().winhttp_ext.read_data(
            h_request,
            lp_buffer,
            dw_number_of_bytes_to_read,
            lpdw_number_of_bytes_read,
        )
    }
});

win64_abi_fn!(hle_winhttp_crack_url(
    pwsz_url: *const u16,
    dw_url_length: u32,
    dw_flags: u32,
    lp_url_components: *mut URL_COMPONENTSW,
) -> i32 {
    // SAFETY: Caller passes Win64 `WinHttpCrackUrl` parameters.
    unsafe {
        default_os_ext().winhttp_ext.crack_url(
            pwsz_url,
            dw_url_length,
            dw_flags,
            lp_url_components,
        )
    }
});

win64_abi_fn!(hle_winhttp_write_data(
    h_request: usize,
    lp_buffer: *const c_void,
    dw_number_of_bytes_to_write: u32,
    lpdw_number_of_bytes_written: *mut u32,
) -> i32 {
    unsafe {
        default_os_ext().winhttp_ext.write_data(
            h_request,
            lp_buffer,
            dw_number_of_bytes_to_write,
            lpdw_number_of_bytes_written,
        )
    }
});

win64_abi_fn!(hle_winhttp_create_url(
    lp_url_components: *const URL_COMPONENTSW,
    dw_flags: u32,
    pwsz_url: *mut u16,
    pdw_url_length: *mut u32,
) -> i32 {
    unsafe {
        default_os_ext().winhttp_ext.create_url(
            lp_url_components,
            dw_flags,
            pwsz_url,
            pdw_url_length,
        )
    }
});

win64_abi_fn!(hle_winhttp_get_ie_proxy_config_for_current_user(
    p_proxy_config: *mut WINHTTP_CURRENT_USER_IE_PROXY_CONFIG,
) -> i32 {
    // SAFETY: Caller passes Win64 `WINHTTP_CURRENT_USER_IE_PROXY_CONFIG*`.
    unsafe {
        default_os_ext()
            .winhttp_ext
            .get_ie_proxy_config_for_current_user(p_proxy_config)
    }
});

win64_abi_fn!(hle_winhttp_get_default_proxy_configuration(
    p_proxy_info: *mut WINHTTP_PROXY_INFO,
) -> i32 {
    // SAFETY: Caller passes Win64 `WINHTTP_PROXY_INFO*`.
    unsafe {
        default_os_ext()
            .winhttp_ext
            .get_default_proxy_configuration(p_proxy_info)
    }
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "WinHttpCheckPlatform" => hle_winhttp_check_platform as *const () as usize,
        "WinHttpOpen" => hle_winhttp_open as *const () as usize,
        "WinHttpConnect" => hle_winhttp_connect as *const () as usize,
        "WinHttpOpenRequest" => hle_winhttp_open_request as *const () as usize,
        "WinHttpCloseHandle" => hle_winhttp_close_handle as *const () as usize,
        "WinHttpSetTimeouts" => hle_winhttp_set_timeouts as *const () as usize,
        "WinHttpSetOption" => hle_winhttp_set_option as *const () as usize,
        "WinHttpQueryOption" => hle_winhttp_query_option as *const () as usize,
        "WinHttpAddRequestHeaders" => hle_winhttp_add_request_headers as *const () as usize,
        "WinHttpSendRequest" => hle_winhttp_send_request as *const () as usize,
        "WinHttpWriteData" => hle_winhttp_write_data as *const () as usize,
        "WinHttpReceiveResponse" => hle_winhttp_receive_response as *const () as usize,
        "WinHttpQueryHeaders" => hle_winhttp_query_headers as *const () as usize,
        "WinHttpQueryDataAvailable" => hle_winhttp_query_data_available as *const () as usize,
        "WinHttpReadData" => hle_winhttp_read_data as *const () as usize,
        "WinHttpCrackUrl" => hle_winhttp_crack_url as *const () as usize,
        "WinHttpCreateUrl" => hle_winhttp_create_url as *const () as usize,
        "WinHttpGetIEProxyConfigForCurrentUser" => {
            hle_winhttp_get_ie_proxy_config_for_current_user as *const () as usize
        }
        "WinHttpGetDefaultProxyConfiguration" => {
            hle_winhttp_get_default_proxy_configuration as *const () as usize
        }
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

    static WINHTTP_ABI_TEST_LOCK: Mutex<()> = Mutex::new(());
    static HOOK_LAST_ERROR: TestAtomicU32 = TestAtomicU32::new(0);

    fn test_last_error_hook(code: u32) {
        HOOK_LAST_ERROR.store(code, Ordering::SeqCst);
    }

    struct ScopedDefaultWinHttpGuard<'a> {
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> ScopedDefaultWinHttpGuard<'a> {
        fn acquire() -> Self {
            let lock = WINHTTP_ABI_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ext = &default_os_ext().winhttp_ext;
            ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
            ext.attach_last_error_setter(Some(test_last_error_hook));
            Self { _lock: lock }
        }
    }

    impl Drop for ScopedDefaultWinHttpGuard<'_> {
        fn drop(&mut self) {
            default_os_ext().winhttp_ext.detach_runtime_hooks();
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

    #[test]
    fn win64_struct_sizes_and_offsets_match_windows_sdk() {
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

        assert_eq!(size_of::<WINHTTP_CURRENT_USER_IE_PROXY_CONFIG>(), 32);
        assert_eq!(align_of::<WINHTTP_CURRENT_USER_IE_PROXY_CONFIG>(), 8);
        assert_eq!(
            offset_of!(WINHTTP_CURRENT_USER_IE_PROXY_CONFIG, f_auto_detect),
            0
        );
        assert_eq!(
            offset_of!(WINHTTP_CURRENT_USER_IE_PROXY_CONFIG, lpsz_auto_config_url),
            8
        );
        assert_eq!(
            offset_of!(WINHTTP_CURRENT_USER_IE_PROXY_CONFIG, lpsz_proxy),
            16
        );
        assert_eq!(
            offset_of!(WINHTTP_CURRENT_USER_IE_PROXY_CONFIG, lpsz_proxy_bypass),
            24
        );

        assert_eq!(size_of::<WINHTTP_PROXY_INFO>(), 24);
        assert_eq!(align_of::<WINHTTP_PROXY_INFO>(), 8);
        assert_eq!(offset_of!(WINHTTP_PROXY_INFO, dw_access_type), 0);
        assert_eq!(offset_of!(WINHTTP_PROXY_INFO, lpsz_proxy), 8);
        assert_eq!(offset_of!(WINHTTP_PROXY_INFO, lpsz_proxy_bypass), 16);
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_17_winhttp_symbols() {
        let symbols = [
            "WinHttpCheckPlatform",
            "WinHttpOpen",
            "WinHttpConnect",
            "WinHttpOpenRequest",
            "WinHttpCloseHandle",
            "WinHttpSetTimeouts",
            "WinHttpSetOption",
            "WinHttpQueryOption",
            "WinHttpAddRequestHeaders",
            "WinHttpSendRequest",
            "WinHttpReceiveResponse",
            "WinHttpQueryHeaders",
            "WinHttpQueryDataAvailable",
            "WinHttpReadData",
            "WinHttpCrackUrl",
            "WinHttpGetIEProxyConfigForCurrentUser",
            "WinHttpGetDefaultProxyConfiguration",
        ];
        assert_eq!(symbols.len(), 17);

        for sym in symbols {
            let import_sym = ImportSymbol::ByName {
                hint: 0,
                name: sym.to_owned(),
            };
            assert_eq!(
                classify_import("winhttp.dll", &import_sym),
                ImportResolution::HleImplemented,
                "classify_import failed for {sym}"
            );
            assert_eq!(
                classify_win64_os_symbol("winhttp", sym),
                Some(ImportResolution::HleImplemented),
                "classify_win64_os_symbol failed for {sym}"
            );
            assert!(
                lookup_win64_os_export("winhttp.dll", sym).is_some(),
                "lookup_win64_os_export missing {sym}"
            );
        }
        assert_eq!(lookup_win64_os_export("winhttp.dll", "WinHttpBogus"), None);
    }

    #[test]
    fn crack_url_pointer_slice_and_copy_modes() {
        let state = WinHttpState::new();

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
        let ok = unsafe { state.crack_url(url_https.as_ptr(), 0, 0, &mut comp) };
        assert_eq!(ok, 1);
        assert_eq!(state.last_error(), ERROR_SUCCESS);
        assert_eq!(comp.n_scheme, INTERNET_SCHEME_HTTPS);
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
        let url_http = utf16_raw("HTTP://example.org/hello?x=1");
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
        let ok2 =
            unsafe { state.crack_url(url_http.as_ptr(), url_http.len() as u32, 0, &mut copy_comp) };
        assert_eq!(ok2, 1);
        assert_eq!(copy_comp.n_scheme, INTERNET_SCHEME_HTTP);
        assert_eq!(copy_comp.n_port, 80);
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

        // Default HTTPS port 443 and IPv6 literal host with no path
        let url_v6 = utf16_z("https://[::1]/");
        let mut v6_comp = URL_COMPONENTSW {
            dw_struct_size: size_of::<URL_COMPONENTSW>() as u32,
            dw_host_name_length: 1,
            dw_url_path_length: 1,
            ..URL_COMPONENTSW::default()
        };
        assert_eq!(
            unsafe { state.crack_url(url_v6.as_ptr(), 0, 0, &mut v6_comp) },
            1
        );
        assert_eq!(v6_comp.n_scheme, INTERNET_SCHEME_HTTPS);
        assert_eq!(v6_comp.n_port, 443);
        unsafe {
            assert_eq!(
                decode_wstr_n(v6_comp.lpsz_host_name, v6_comp.dw_host_name_length),
                "[::1]"
            );
            assert_eq!(
                decode_wstr_n(v6_comp.lpsz_url_path, v6_comp.dw_url_path_length),
                "/"
            );
        }
    }

    #[test]
    fn crack_url_errors_insufficient_buffer_and_invalid_urls() {
        let state = WinHttpState::new();
        let url = utf16_z("https://example.com/path");

        // Insufficient buffer in copy mode
        let mut tiny_host = [0u16; 4];
        let mut comp = URL_COMPONENTSW {
            dw_struct_size: size_of::<URL_COMPONENTSW>() as u32,
            lpsz_host_name: tiny_host.as_mut_ptr(),
            dw_host_name_length: tiny_host.len() as u32,
            ..URL_COMPONENTSW::default()
        };
        assert_eq!(unsafe { state.crack_url(url.as_ptr(), 0, 0, &mut comp) }, 0);
        assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(comp.dw_host_name_length, 12); // "example.com" + NUL

        // Unrecognized scheme -> 12006
        let ftp_url = utf16_z("ftp://example.com/file");
        let mut ok_comp = URL_COMPONENTSW::default();
        assert_eq!(
            unsafe { state.crack_url(ftp_url.as_ptr(), 0, 0, &mut ok_comp) },
            0
        );
        assert_eq!(state.last_error(), ERROR_WINHTTP_UNRECOGNIZED_SCHEME);

        // Invalid URLs -> 12005
        for bad in [
            "not_a_url",
            "https://",
            "https:///path",
            "https://example.com:99999/path",
            "https://[::1",
            "",
        ] {
            let bad_u16 = utf16_z(bad);
            let mut c = URL_COMPONENTSW::default();
            assert_eq!(
                unsafe { state.crack_url(bad_u16.as_ptr(), 0, 0, &mut c) },
                0
            );
            assert_eq!(
                state.last_error(),
                ERROR_WINHTTP_INVALID_URL,
                "expected 12005 for {bad:?}"
            );
        }

        // Bad dwStructSize -> ERROR_INVALID_PARAMETER (87)
        let mut bad_size_comp = URL_COMPONENTSW {
            dw_struct_size: 16,
            ..URL_COMPONENTSW::default()
        };
        assert_eq!(
            unsafe { state.crack_url(url.as_ptr(), 0, 0, &mut bad_size_comp) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn win64_abi_full_offline_lifecycle_and_error_checks() {
        let _guard = ScopedDefaultWinHttpGuard::acquire();

        let recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "winhttp-abi-test",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        default_os_ext()
            .winhttp_ext
            .attach_recorder(Arc::clone(&recorder));

        let check_platform: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpCheckPlatform").unwrap() as usize,
            )
        };
        let open: abi_fn!(fn(*const u16, u32, *const u16, *const u16, u32) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpOpen").unwrap() as usize,
            )
        };
        let connect: abi_fn!(fn(usize, *const u16, u16, u32) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpConnect").unwrap() as usize,
            )
        };
        let open_request: abi_fn!(
            fn(
                usize,
                *const u16,
                *const u16,
                *const u16,
                *const u16,
                *const *const u16,
                u32,
            ) -> usize
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpOpenRequest").unwrap() as usize,
            )
        };
        let close_handle: abi_fn!(fn(usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpCloseHandle").unwrap() as usize,
            )
        };
        let set_timeouts: abi_fn!(fn(usize, i32, i32, i32, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpSetTimeouts").unwrap() as usize,
            )
        };
        let set_option: abi_fn!(fn(usize, u32, *const c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpSetOption").unwrap() as usize,
            )
        };
        let query_option: abi_fn!(fn(usize, u32, *mut c_void, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpQueryOption").unwrap() as usize,
            )
        };
        let add_headers: abi_fn!(fn(usize, *const u16, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpAddRequestHeaders").unwrap() as usize,
            )
        };
        let send_request: abi_fn!(
            fn(usize, *const u16, u32, *const c_void, u32, u32, usize) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpSendRequest").unwrap() as usize,
            )
        };
        let receive_response: abi_fn!(fn(usize, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpReceiveResponse").unwrap() as usize,
            )
        };
        let query_headers: abi_fn!(
            fn(usize, u32, *const u16, *mut c_void, *mut u32, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpQueryHeaders").unwrap() as usize,
            )
        };
        let query_data_avail: abi_fn!(fn(usize, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpQueryDataAvailable").unwrap()
                    as usize,
            )
        };
        let read_data: abi_fn!(fn(usize, *mut c_void, u32, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpReadData").unwrap() as usize,
            )
        };
        let get_ie_proxy: abi_fn!(fn(*mut WINHTTP_CURRENT_USER_IE_PROXY_CONFIG) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpGetIEProxyConfigForCurrentUser")
                    .unwrap() as usize,
            )
        };
        let get_def_proxy: abi_fn!(fn(*mut WINHTTP_PROXY_INFO) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winhttp.dll", "WinHttpGetDefaultProxyConfiguration")
                    .unwrap() as usize,
            )
        };

        unsafe {
            assert_eq!(check_platform(), 1);

            let agent = utf16_z("AnotherLayer-Test/1.0");
            let session = open(
                agent.as_ptr(),
                WINHTTP_ACCESS_TYPE_NO_PROXY,
                ptr::null(),
                ptr::null(),
                0,
            );
            assert_ne!(session, 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_SUCCESS);
            assert_eq!(
                default_os_ext()
                    .winhttp_ext
                    .session_user_agent(session)
                    .as_deref(),
                Some("AnotherLayer-Test/1.0")
            );

            let host = utf16_z("offline.invalid");
            let conn = connect(session, host.as_ptr(), INTERNET_DEFAULT_HTTPS_PORT, 0);
            assert_ne!(conn, 0);

            let verb = utf16_z("POST");
            let path = utf16_z("/telemetry");
            let req = open_request(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
            );
            assert_ne!(req, 0);
            assert_eq!(default_os_ext().winhttp_ext.open_handle_count(), 3);

            assert_eq!(set_timeouts(req, 1000, 2000, 3000, 4000), 1);

            let sec_flags: u32 = 0x3300;
            assert_eq!(
                set_option(
                    req,
                    WINHTTP_OPTION_SECURITY_FLAGS,
                    (&raw const sec_flags).cast(),
                    size_of::<u32>() as u32,
                ),
                1
            );

            let mut opt_len: u32 = 0;
            assert_eq!(
                query_option(
                    req,
                    WINHTTP_OPTION_SECURITY_FLAGS,
                    ptr::null_mut(),
                    &mut opt_len
                ),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INSUFFICIENT_BUFFER
            );
            assert_eq!(opt_len, 4);

            let mut opt_buf = [0u8; 4];
            assert_eq!(
                query_option(
                    req,
                    WINHTTP_OPTION_SECURITY_FLAGS,
                    opt_buf.as_mut_ptr().cast(),
                    &mut opt_len,
                ),
                1
            );
            assert_eq!(u32::from_le_bytes(opt_buf), sec_flags);
            let mut bogus_len: u32 = 4;
            assert_eq!(
                query_option(req, 99999, opt_buf.as_mut_ptr().cast(), &mut bogus_len),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_WINHTTP_INVALID_OPTION
            );

            let hdr = utf16_z("Content-Type: application/json\r\n");
            assert_eq!(add_headers(req, hdr.as_ptr(), u32::MAX, 0), 1);
            assert_eq!(
                default_os_ext().winhttp_ext.request_headers(req),
                Some(vec![(0, "Content-Type: application/json\r\n".to_owned())])
            );

            // Offline send fails cleanly without touching any host sockets
            assert_eq!(send_request(req, ptr::null(), 0, ptr::null(), 0, 0, 0), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_WINHTTP_CANNOT_CONNECT
            );

            assert_eq!(receive_response(req, ptr::null_mut()), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_WINHTTP_INCORRECT_HANDLE_STATE
            );

            let mut hdr_len: u32 = 64;
            let mut hdr_buf = [0u8; 64];
            assert_eq!(
                query_headers(
                    req,
                    0,
                    ptr::null(),
                    hdr_buf.as_mut_ptr().cast(),
                    &mut hdr_len,
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_WINHTTP_HEADER_NOT_FOUND
            );

            let mut avail_bytes: u32 = 999;
            assert_eq!(query_data_avail(req, &mut avail_bytes), 0);
            assert_eq!(avail_bytes, 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_WINHTTP_INCORRECT_HANDLE_STATE
            );

            let mut read_buf = [0u8; 16];
            let mut bytes_read: u32 = 777;
            assert_eq!(
                read_data(
                    req,
                    read_buf.as_mut_ptr().cast(),
                    read_buf.len() as u32,
                    &mut bytes_read,
                ),
                0
            );
            assert_eq!(bytes_read, 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_WINHTTP_INCORRECT_HANDLE_STATE
            );

            // Proxy queries
            let mut ie_cfg = WINHTTP_CURRENT_USER_IE_PROXY_CONFIG {
                f_auto_detect: 1,
                lpsz_auto_config_url: 0x20000 as *mut u16,
                lpsz_proxy: 0x20000 as *mut u16,
                lpsz_proxy_bypass: 0x20000 as *mut u16,
            };
            assert_eq!(get_ie_proxy(&mut ie_cfg), 1);
            assert_eq!(ie_cfg.f_auto_detect, 0);
            assert!(ie_cfg.lpsz_auto_config_url.is_null());
            assert!(ie_cfg.lpsz_proxy.is_null());
            assert!(ie_cfg.lpsz_proxy_bypass.is_null());

            let mut def_proxy = WINHTTP_PROXY_INFO {
                dw_access_type: 99,
                lpsz_proxy: 0x20000 as *mut u16,
                lpsz_proxy_bypass: 0x20000 as *mut u16,
            };
            assert_eq!(get_def_proxy(&mut def_proxy), 1);
            assert_eq!(def_proxy.dw_access_type, WINHTTP_ACCESS_TYPE_NO_PROXY);
            assert!(def_proxy.lpsz_proxy.is_null());
            assert!(def_proxy.lpsz_proxy_bypass.is_null());

            // Cleanup handles & verify double-close / invalid handles fail cleanly
            assert_eq!(close_handle(req), 1);
            assert_eq!(close_handle(req), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);

            assert_eq!(close_handle(conn), 1);
            assert_eq!(close_handle(session), 1);
            assert_eq!(default_os_ext().winhttp_ext.open_handle_count(), 0);

            assert_eq!(close_handle(0), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(close_handle(0xDEAD_BEEF), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);

            assert_eq!(connect(0, host.as_ptr(), 443, 0), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
            assert_eq!(send_request(0, ptr::null(), 0, ptr::null(), 0, 0, 0), 0);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_INVALID_HANDLE);
        }

        let summary = recorder.snapshot(16).to_summary_json();
        assert!(summary.contains("winhttp.dll"));
        assert!(!recorder.events().is_empty());
    }

    #[test]
    fn context_detach_runtime_hooks_resets_open_handles() {
        let ctx = Win64OsExtContext::new();
        let agent = utf16_z("Agent");
        let h = unsafe {
            ctx.winhttp_ext
                .open(agent.as_ptr(), 1, ptr::null(), ptr::null(), 0)
        };
        assert_ne!(h, 0);
        assert_eq!(ctx.winhttp_ext.open_handle_count(), 1);
        ctx.detach_runtime_hooks();
        assert_eq!(ctx.winhttp_ext.open_handle_count(), 0);
        assert_eq!(ctx.winhttp_ext.close_handle(h), 0);
        assert_eq!(ctx.winhttp_ext.last_error(), ERROR_INVALID_HANDLE);
    }

    #[test]
    fn loopback_sandbox_rejects_external_hosts() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.1.2.3"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("LOCALHOST"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));

        assert!(!is_loopback_host(""));
        assert!(!is_loopback_host("example.com"));
        assert!(!is_loopback_host("offline.invalid"));
        assert!(!is_loopback_host("1.1.1.1"));
        assert!(!is_loopback_host("192.168.1.10"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("::"));
    }

    #[test]
    fn live_loopback_http11_get_post_chunked_404_and_create_url() {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            for _ in 0..4 {
                let (mut sock, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(sock.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let mut content_len = 0usize;
                let mut custom_hdr = String::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let t = line.trim_end_matches(['\r', '\n']);
                    if t.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = t.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        } else if k.trim().eq_ignore_ascii_case("x-test-hdr") {
                            custom_hdr = v.trim().to_owned();
                        }
                    }
                }
                let mut req_body = vec![0u8; content_len];
                if content_len > 0 {
                    reader.read_exact(&mut req_body).unwrap();
                }

                if req_line.starts_with("GET /hello ") {
                    let body = format!("hi:{custom_hdr}");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nX-Echo: {custom_hdr}\r\n\r\n{body}",
                        body.len()
                    );
                    sock.write_all(resp.as_bytes()).unwrap();
                } else if req_line.starts_with("POST /echo ") {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                        req_body.len()
                    );
                    sock.write_all(resp.as_bytes()).unwrap();
                    sock.write_all(&req_body).unwrap();
                } else if req_line.starts_with("GET /chunked ") {
                    let resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/plain\r\n\r\n5\r\nchunk\r\n4\r\n-ok!\r\n0\r\n\r\n";
                    sock.write_all(resp.as_bytes()).unwrap();
                } else {
                    let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 4\r\n\r\nnope";
                    sock.write_all(resp.as_bytes()).unwrap();
                }
            }
        });

        let state = WinHttpState::new();
        let ua = utf16_z("AL-Test/1.0");
        let host = utf16_z("127.0.0.1");
        let session = unsafe {
            state.open(
                ua.as_ptr(),
                WINHTTP_ACCESS_TYPE_NO_PROXY,
                ptr::null(),
                ptr::null(),
                0,
            )
        };
        let conn = unsafe { state.connect(session, host.as_ptr(), port, 0) };
        assert_ne!(conn, 0);

        let do_req = |verb: &str, path: &str, hdr: Option<&str>, body: &[u8], deferred: bool| {
            let v = utf16_z(verb);
            let p = utf16_z(path);
            let req = unsafe {
                state.open_request(
                    conn,
                    v.as_ptr(),
                    p.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                )
            };
            if let Some(h) = hdr {
                let hw = utf16_z(h);
                assert_eq!(
                    unsafe {
                        state.add_request_headers(
                            req,
                            hw.as_ptr(),
                            u32::MAX,
                            WINHTTP_ADDREQ_FLAG_ADD,
                        )
                    },
                    1
                );
            }
            if deferred {
                assert_eq!(
                    unsafe {
                        state.send_request(
                            req,
                            ptr::null(),
                            0,
                            ptr::null(),
                            0,
                            body.len() as u32,
                            0,
                        )
                    },
                    1
                );
                let mut written = 0u32;
                assert_eq!(
                    unsafe {
                        state.write_data(req, body.as_ptr().cast(), body.len() as u32, &mut written)
                    },
                    1
                );
                assert_eq!(written as usize, body.len());
            } else {
                let body_ptr = if body.is_empty() {
                    ptr::null()
                } else {
                    body.as_ptr().cast()
                };
                assert_eq!(
                    unsafe {
                        state.send_request(
                            req,
                            ptr::null(),
                            0,
                            body_ptr,
                            body.len() as u32,
                            body.len() as u32,
                            0,
                        )
                    },
                    1
                );
            }
            assert_eq!(state.receive_response(req, ptr::null_mut()), 1);

            let mut status = 0u32;
            let mut slen = 4u32;
            assert_eq!(
                unsafe {
                    state.query_headers(
                        req,
                        WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        ptr::null(),
                        (&raw mut status).cast(),
                        &mut slen,
                        ptr::null_mut(),
                    )
                },
                1
            );

            let mut out = Vec::new();
            loop {
                let mut avail = 0u32;
                assert_eq!(unsafe { state.query_data_available(req, &mut avail) }, 1);
                if avail == 0 {
                    break;
                }
                let mut buf = vec![0u8; avail as usize];
                let mut got = 0u32;
                assert_eq!(
                    unsafe { state.read_data(req, buf.as_mut_ptr().cast(), avail, &mut got) },
                    1
                );
                if got == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..got as usize]);
            }
            (req, status, out)
        };

        // 1. GET with custom header
        let (r1, s1, b1) = do_req("GET", "/hello", Some("X-Test-Hdr: magic\r\n"), &[], false);
        assert_eq!(s1, 200);
        assert_eq!(b1, b"hi:magic");
        let mut echo_buf = [0u16; 32];
        let mut echo_len = 64u32;
        let echo_name = utf16_z("X-Echo");
        assert_eq!(
            unsafe {
                state.query_headers(
                    r1,
                    WINHTTP_QUERY_CUSTOM,
                    echo_name.as_ptr(),
                    echo_buf.as_mut_ptr().cast(),
                    &mut echo_len,
                    ptr::null_mut(),
                )
            },
            1
        );
        let echo_str = String::from_utf16_lossy(&echo_buf[..(echo_len as usize / 2)]);
        assert_eq!(echo_str, "magic");
        assert_eq!(state.close_handle(r1), 1);

        // 2. POST with deferred WinHttpWriteData body
        let (r2, s2, b2) = do_req("POST", "/echo", None, b"payload-123", true);
        assert_eq!(s2, 200);
        assert_eq!(b2, b"payload-123");
        assert_eq!(state.close_handle(r2), 1);

        // 3. Chunked Transfer-Encoding
        let (r3, s3, b3) = do_req("GET", "/chunked", None, &[], false);
        assert_eq!(s3, 200);
        assert_eq!(b3, b"chunk-ok!");
        assert_eq!(state.close_handle(r3), 1);

        // 4. 404 response
        let (r4, s4, b4) = do_req("GET", "/missing", None, &[], false);
        assert_eq!(s4, 404);
        assert_eq!(b4, b"nope");
        assert_eq!(state.close_handle(r4), 1);

        assert_eq!(state.close_handle(conn), 1);
        assert_eq!(state.close_handle(session), 1);
        server.join().unwrap();

        // WinHttpCreateUrl test
        let mut host_u = utf16_z("localhost");
        let mut path_u = utf16_z("/api/test");
        let mut extra_u = utf16_z("?a=1");
        let comp = URL_COMPONENTSW {
            dw_struct_size: size_of::<URL_COMPONENTSW>() as u32,
            n_scheme: INTERNET_SCHEME_HTTP,
            lpsz_host_name: host_u.as_mut_ptr(),
            dw_host_name_length: 9,
            n_port: 8080,
            lpsz_url_path: path_u.as_mut_ptr(),
            dw_url_path_length: 9,
            lpsz_extra_info: extra_u.as_mut_ptr(),
            dw_extra_info_length: 4,
            ..URL_COMPONENTSW::default()
        };
        let mut url_out = [0u16; 128];
        let mut url_len = url_out.len() as u32;
        assert_eq!(
            unsafe { state.create_url(&comp, 0, url_out.as_mut_ptr(), &mut url_len) },
            1
        );
        let built = String::from_utf16_lossy(&url_out[..url_len as usize]);
        assert_eq!(built, "http://localhost:8080/api/test?a=1");
    }

    #[test]
    fn live_loopback_https_tls13_get_and_rejects_untrusted_or_offline_default() {
        use crate::tls13::test_support::{LoopbackTlsServer, TestCaAndLeaf};
        use std::net::TcpListener;

        let chain = TestCaAndLeaf::new("localhost", &[IpAddr::V4(Ipv4Addr::LOCALHOST)], 0x67);
        let state = WinHttpState::new();
        let agent = utf16_z("AnotherLayer-TLS13-Test/1.0");
        let host = utf16_z("127.0.0.1");
        let verb = utf16_z("GET");
        let path = utf16_z("/secure/hello");

        let session = unsafe {
            state.open(
                agent.as_ptr(),
                WINHTTP_ACCESS_TYPE_NO_PROXY,
                ptr::null(),
                ptr::null(),
                0,
            )
        };
        assert_ne!(session, 0);

        // 1. Default offline state MUST reject WINHTTP_FLAG_SECURE with ERROR_WINHTTP_CANNOT_CONNECT.
        let conn_off = unsafe { state.connect(session, host.as_ptr(), 443, 0) };
        let req_off = unsafe {
            state.open_request(
                conn_off,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                WINHTTP_FLAG_SECURE,
            )
        };
        assert_eq!(
            unsafe { state.send_request(req_off, ptr::null(), 0, ptr::null(), 0, 0, 0) },
            0
        );
        assert_eq!(state.last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        assert_eq!(state.close_handle(req_off), 1);
        assert_eq!(state.close_handle(conn_off), 1);

        // 2. Spin up real in-process TcpListener TLS 1.3 loopback server (accepts 2 connections:
        //    first with empty trust store -> ERROR_WINHTTP_SECURE_FAILURE; second trusted -> 200 OK).
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind TLS loopback");
        let port = listener.local_addr().unwrap().port();
        let leaf_priv = chain.leaf_priv;
        let leaf_cert = chain.leaf_cert.clone();
        let root_cert = chain.root_cert.clone();
        let server_thread = std::thread::spawn(move || {
            for conn_idx in 0..2 {
                let (mut sock, _) = listener.accept().expect("accept TLS loopback");
                let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
                let mut srv =
                    LoopbackTlsServer::new(leaf_priv, leaf_cert.clone(), vec![root_cert.clone()]);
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
                    if conn_idx == 0 && !srv.connected {
                        // First client drops after rejecting untrusted root cert.
                        continue;
                    }
                    if !app.is_empty() {
                        req_bytes.extend_from_slice(&app);
                        if req_bytes.windows(4).any(|w| w == b"\r\n\r\n") {
                            let body = b"hello-over-tls13-loopback";
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
                if conn_idx == 1 {
                    let req_str = String::from_utf8_lossy(&req_bytes);
                    assert!(req_str.starts_with("GET /secure/hello HTTP/1.1\r\n"));
                }
            }
        });

        let conn = unsafe { state.connect(session, host.as_ptr(), port, 0) };

        // 2a. Opt in with EMPTY trust store -> strictly rejects cert with ERROR_WINHTTP_SECURE_FAILURE.
        state.enable_loopback_tls(Tls13TrustStore::empty());
        let req_bad = unsafe {
            state.open_request(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                WINHTTP_FLAG_SECURE,
            )
        };
        assert_eq!(
            unsafe { state.send_request(req_bad, ptr::null(), 0, ptr::null(), 0, 0, 0) },
            0
        );
        assert_eq!(state.last_error(), ERROR_WINHTTP_SECURE_FAILURE);
        assert_eq!(state.close_handle(req_bad), 1);

        // 2b. External host still rejected even when loopback TLS is enabled.
        let ext_host = utf16_z("example.invalid");
        let conn_ext = unsafe { state.connect(session, ext_host.as_ptr(), 443, 0) };
        let req_ext = unsafe {
            state.open_request(
                conn_ext,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                WINHTTP_FLAG_SECURE,
            )
        };
        assert_eq!(
            unsafe { state.send_request(req_ext, ptr::null(), 0, ptr::null(), 0, 0, 0) },
            0
        );
        assert_eq!(state.last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        assert_eq!(state.close_handle(req_ext), 1);
        assert_eq!(state.close_handle(conn_ext), 1);

        // 2c. Trusted root store + matching IPv4 SAN completes real HTTPS/1.1 over TLS 1.3 round-trip.
        state.enable_loopback_tls(chain.trust_store);
        let req = unsafe {
            state.open_request(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                WINHTTP_FLAG_SECURE,
            )
        };
        assert_eq!(
            unsafe { state.send_request(req, ptr::null(), 0, ptr::null(), 0, 0, 0) },
            1
        );
        assert_eq!(state.receive_response(req, ptr::null_mut()), 1);

        let mut status_code = 0u32;
        let mut status_len = size_of::<u32>() as u32;
        assert_eq!(
            unsafe {
                state.query_headers(
                    req,
                    WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    ptr::null(),
                    (&mut status_code as *mut u32).cast(),
                    &mut status_len,
                    ptr::null_mut(),
                )
            },
            1
        );
        assert_eq!(status_code, 200);

        let mut body = Vec::new();
        let mut chunk = [0u8; 64];
        loop {
            let mut read = 0u32;
            assert_eq!(
                unsafe {
                    state.read_data(
                        req,
                        chunk.as_mut_ptr().cast(),
                        chunk.len() as u32,
                        &mut read,
                    )
                },
                1
            );
            if read == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..read as usize]);
        }
        assert_eq!(body, b"hello-over-tls13-loopback");

        assert_eq!(state.close_handle(req), 1);
        assert_eq!(state.close_handle(conn), 1);
        assert_eq!(state.close_handle(session), 1);
        assert_eq!(state.open_handle_count(), 0);
        state.disable_loopback_tls();
        server_thread.join().unwrap();
    }
}
