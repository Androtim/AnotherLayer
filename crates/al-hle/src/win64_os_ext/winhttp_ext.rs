//! Pure-Rust Win64 ABI HLE exports for `winhttp.dll` with loopback-only sockets.
//! Includes session, connection and request handles, option and header APIs,
//! response and body I/O (including `WinHttpWriteData`), proxy queries and
//! URL helpers (`WinHttpCrackUrl` and `WinHttpCreateUrl`).
//! HTTPS and WebSocket over TLS require explicit trust configuration.
//! Synchronous WebSocket calls use the codec's [frame](crate::websocket::MAX_FRAME_LEN)
//! and [message](crate::websocket::MAX_MESSAGE_LEN) size limits.
//!
//! `WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT` limits the wait for the peer's
//! WebSocket Close frame. After the WebSocket close handshake, a WSS Close can
//! wait up to 100 ms for the peer's TLS `close_notify`. This also
//! applies at a zero WebSocket close timeout if the peer's Close frame was
//! already processed. Close accepts a missing peer TLS alert. Sending the
//! client's `close_notify` uses a separate send timeout.
//!
//! While a write is in progress, automatic control replies such as Pong and TLS
//! KeyUpdate wait in a per-connection transport queue. The queue holds at most
//! 16 waiting writes and 16 KiB of queued wire bytes in total, including TLS
//! overhead. Exceeding either queue limit closes the connection. In the absence
//! of cancellation, a Receive that encounters overflow returns
//! `ERROR_WINHTTP_CONNECTION_ERROR` (12030). The call trace identifies local
//! queue overflow with `transport_failure=control_queue_full`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/

use super::{
    default_os_ext, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS,
};
use crate::tls13::{Tls13TrustStore, X509VerifyOptions};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

mod transport;
mod websocket;
use transport::{Transport, UpgradeCancellation};
pub(super) use websocket::{hle_complete_upgrade, hle_receive, hle_send, hle_shutdown};
use websocket::{WebSocket, WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT};

const WINHTTP_DLL: &str = "winhttp.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;
const HINTERNET_HANDLE_BASE: usize = 0x5748_0001;
const MAX_WSTRING_UNITS: usize = 16 * 1024;
const MAX_URL_UNITS: usize = 64 * 1024;
const MAX_ACCEPT_TYPES: usize = 64;
const MAX_OPTION_BYTES: u32 = 1024 * 1024;
const MAX_WINHTTP_HANDLES: usize = 4_096;
const MAX_REQUEST_HEADER_BLOCKS: usize = 512;
const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

// Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/option-flags
// Microsoft names the option without its numeric value. 114 is an ABI assumption.
const WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET: u32 = 114;
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpopen
const WINHTTP_FLAG_ASYNC: u32 = 0x1000_0000;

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

/// WinHTTP error: an operation reached its timeout (`12002`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/winhttp/error-messages
const ERROR_WINHTTP_TIMEOUT: u32 = 12002;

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

/// Security flag: ignore unknown certificate authority (`0x00000100`).
pub const SECURITY_FLAG_IGNORE_UNKNOWN_CA: u32 = 0x0000_0100;
/// Security flag: ignore certificate wrong usage (`0x00000200`).
pub const SECURITY_FLAG_IGNORE_CERT_WRONG_USAGE: u32 = 0x0000_0200;
/// Security flag: ignore certificate hostname/CN mismatch (`0x00001000`).
pub const SECURITY_FLAG_IGNORE_CERT_CN_INVALID: u32 = 0x0000_1000;
/// Security flag: ignore certificate validity dates (`0x00002000`).
pub const SECURITY_FLAG_IGNORE_CERT_DATE_INVALID: u32 = 0x0000_2000;

/// WinHTTP handle types for `WINHTTP_OPTION_HANDLE_TYPE`.
pub const WINHTTP_TYPE_HTTP_SESSION: u32 = 1;
pub const WINHTTP_TYPE_HTTP_CONNECT: u32 = 2;
pub const WINHTTP_TYPE_HTTP_REQUEST: u32 = 3;

/// `WINHTTP_FLAG_SECURE` (`0x00800000`).
pub const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;

/// `WINHTTP_QUERY_*` header info levels (`winhttp.h`).
pub const WINHTTP_QUERY_CONTENT_TYPE: u32 = 1;
pub const WINHTTP_QUERY_CONTENT_LENGTH: u32 = 5;
pub const WINHTTP_QUERY_ALLOW: u32 = 7;
pub const WINHTTP_QUERY_DATE: u32 = 9;
pub const WINHTTP_QUERY_EXPIRES: u32 = 10;
pub const WINHTTP_QUERY_LAST_MODIFIED: u32 = 11;
pub const WINHTTP_QUERY_VERSION: u32 = 18;
pub const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
pub const WINHTTP_QUERY_STATUS_TEXT: u32 = 20;
pub const WINHTTP_QUERY_RAW_HEADERS: u32 = 21;
pub const WINHTTP_QUERY_RAW_HEADERS_CRLF: u32 = 22;
pub const WINHTTP_QUERY_CONNECTION: u32 = 23;
pub const WINHTTP_QUERY_ACCEPT: u32 = 24;
pub const WINHTTP_QUERY_LOCATION: u32 = 33;
pub const WINHTTP_QUERY_RETRY_AFTER: u32 = 36;
pub const WINHTTP_QUERY_SERVER: u32 = 37;
pub const WINHTTP_QUERY_WWW_AUTHENTICATE: u32 = 40;
pub const WINHTTP_QUERY_SET_COOKIE: u32 = 43;
pub const WINHTTP_QUERY_CACHE_CONTROL: u32 = 49;
pub const WINHTTP_QUERY_ETAG: u32 = 54;
pub const WINHTTP_QUERY_HOST: u32 = 55;
pub const WINHTTP_QUERY_TRANSFER_ENCODING: u32 = 63;
pub const WINHTTP_QUERY_CUSTOM: u32 = 65535;
pub const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpaddrequestheaders
// The reference names the modifiers without numeric values. The encodings are ABI assumptions.
const WINHTTP_ADDREQ_FLAG_ADD_IF_NEW: u32 = 0x1000_0000;
const WINHTTP_ADDREQ_FLAG_COALESCE_WITH_COMMA: u32 = 0x4000_0000;
const WINHTTP_ADDREQ_FLAG_COALESCE_WITH_SEMICOLON: u32 = 0x0100_0000;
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
    complete_user_agent: bool,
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
    session_flags: u32,
    server_name: String,
    complete_server_name: bool,
    server_port: u16,
    timeouts: WinHttpTimeouts,
    options: BTreeMap<u32, Vec<u8>>,
}

#[derive(Debug)]
struct HttpResponseData {
    version: String,
    status_code: u32,
    status_text: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    read_pos: usize,
}

#[derive(Debug)]
struct HttpExchange {
    response: HttpResponseData,
    upgrade: Option<Transport>,
    upgrade_rejection: Option<&'static str>,
}

impl HttpExchange {
    fn take_upgrade(&mut self) -> Option<Transport> {
        self.upgrade.take()
    }
}

#[derive(Debug, Default)]
enum RequestState {
    #[default]
    Open,
    Writing {
        send_headers: Option<String>,
        body: Vec<u8>,
    },
    Exchanging(Option<Arc<UpgradeCancellation>>),
    Sent(HttpExchange),
    Received(HttpExchange),
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct RequestMetadata {
    connect_handle: usize,
    verb: String,
    object_name: String,
    version: String,
    complete_request_line: bool,
    referrer: Option<String>,
    accept_types: Vec<String>,
    flags: u32,
    timeouts: WinHttpTimeouts,
    headers: Vec<(u32, String)>,
    upgrade: bool,
}

#[derive(Debug)]
struct RequestHandle {
    metadata: RequestMetadata,
    options: BTreeMap<u32, Vec<u8>>,
    state: RequestState,
}

fn read_security_flags(options: &BTreeMap<u32, Vec<u8>>) -> Option<u32> {
    options
        .get(&WINHTTP_OPTION_SECURITY_FLAGS)
        .and_then(|bytes| {
            if bytes.len() >= 4 {
                Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            } else {
                None
            }
        })
}

struct RequestExchange {
    server_name: String,
    server_port: u16,
    user_agent: Option<String>,
    security_flags: u32,
    metadata: RequestMetadata,
}

impl RequestExchange {
    fn from_table(
        table: &HandleTable,
        metadata: &RequestMetadata,
        request_options: &BTreeMap<u32, Vec<u8>>,
    ) -> Result<Self, (u32, String)> {
        let Some(HandleEntry::Connect(conn)) = table.entries.get(&metadata.connect_handle) else {
            return Err((ERROR_INVALID_HANDLE, "orphaned request".into()));
        };
        let session = match table.entries.get(&conn.session_handle) {
            Some(HandleEntry::Session(session)) => Some(session),
            _ => None,
        };
        if metadata.upgrade && conn.session_flags & WINHTTP_FLAG_ASYNC != 0 {
            // Spec: https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--0-499-
            const ERROR_NOT_SUPPORTED: u32 = 50;
            return Err((
                ERROR_NOT_SUPPORTED,
                "asynchronous WebSocket upgrade is unsupported".into(),
            ));
        }
        if metadata.upgrade
            && (!metadata.complete_request_line
                || !conn.complete_server_name
                || session.is_some_and(|session| !session.complete_user_agent))
        {
            return Err((
                ERROR_INVALID_PARAMETER,
                "incomplete WebSocket request strings".into(),
            ));
        }
        let user_agent = session.and_then(|session| session.user_agent.clone());
        let security_flags = read_security_flags(request_options)
            .or_else(|| read_security_flags(&conn.options))
            .or_else(|| session.and_then(|s| read_security_flags(&s.options)))
            .unwrap_or(0);
        Ok(Self {
            server_name: conn.server_name.clone(),
            server_port: conn.server_port,
            user_agent,
            security_flags,
            metadata: metadata.clone(),
        })
    }
}

#[derive(Debug)]
enum HandleEntry {
    Session(SessionHandle),
    Connect(ConnectHandle),
    Request(Box<RequestHandle>),
    WebSocket(Arc<WebSocket>),
}

impl HandleEntry {
    fn timeouts_mut(&mut self) -> Option<&mut WinHttpTimeouts> {
        Some(match self {
            Self::Session(s) => &mut s.timeouts,
            Self::Connect(c) => &mut c.timeouts,
            Self::Request(r) => &mut r.metadata.timeouts,
            Self::WebSocket(_) => return None,
        })
    }

    fn options_mut(&mut self) -> Option<&mut BTreeMap<u32, Vec<u8>>> {
        Some(match self {
            Self::Session(s) => &mut s.options,
            Self::Connect(c) => &mut c.options,
            Self::Request(r) => &mut r.options,
            Self::WebSocket(_) => return None,
        })
    }

    fn query_option(&self, option: u32, available: u32) -> Result<(u32, Vec<u8>), u32> {
        let (timeouts, options, kind) = match self {
            Self::Session(s) => (s.timeouts, &s.options, WINHTTP_TYPE_HTTP_SESSION),
            Self::Connect(c) => (c.timeouts, &c.options, WINHTTP_TYPE_HTTP_CONNECT),
            Self::Request(r) => (r.metadata.timeouts, &r.options, WINHTTP_TYPE_HTTP_REQUEST),
            Self::WebSocket(socket) => {
                return socket
                    .query_option(option)
                    .map(|bytes| (bytes.len() as u32, bytes))
                    .ok_or(ERROR_WINHTTP_INVALID_OPTION)
            }
        };
        if option == WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT {
            return Err(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        }
        let stored = options.get(&option);
        if available == 0 {
            // HTTP handles historically provide a size even for unknown options.
            return Ok((stored.map_or(size_of::<u32>(), Vec::len) as u32, Vec::new()));
        }
        let bytes = match option {
            WINHTTP_OPTION_HANDLE_TYPE => kind.to_le_bytes().to_vec(),
            WINHTTP_OPTION_RESOLVE_TIMEOUT => timeouts.resolve_ms.to_le_bytes().to_vec(),
            WINHTTP_OPTION_CONNECT_TIMEOUT => timeouts.connect_ms.to_le_bytes().to_vec(),
            WINHTTP_OPTION_SEND_TIMEOUT => timeouts.send_ms.to_le_bytes().to_vec(),
            WINHTTP_OPTION_RECEIVE_TIMEOUT => timeouts.receive_ms.to_le_bytes().to_vec(),
            _ => stored.cloned().ok_or(ERROR_WINHTTP_INVALID_OPTION)?,
        };
        Ok((bytes.len() as u32, bytes))
    }

    fn release(self) {
        match self {
            Self::WebSocket(socket) => socket.release(),
            Self::Request(req) => match req.state {
                RequestState::Exchanging(Some(cancel)) => cancel.cancel(),
                RequestState::Sent(mut exchange) | RequestState::Received(mut exchange) => {
                    if let Some(transport) = exchange.take_upgrade() {
                        let _ = transport.shutdown();
                    }
                }
                _ => {}
            },
            _ => {}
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
        if self.entries.len() >= MAX_WINHTTP_HANDLES {
            return None;
        }
        let handle = self.reserve_handle()?;
        self.entries.insert(handle, entry);
        Some(handle)
    }

    fn reserve_handle(&mut self) -> Option<usize> {
        let handle = self.next_handle;
        self.next_handle = handle.checked_add(1)?;
        Some(handle)
    }

    fn upgrade_request(&mut self, h_request: usize) -> Result<&mut HttpExchange, u32> {
        match self.entries.get_mut(&h_request) {
            Some(HandleEntry::Request(req)) => match &mut req.state {
                RequestState::Received(exchange) if exchange.upgrade.is_some() => Ok(exchange),
                _ => Err(ERROR_WINHTTP_INCORRECT_HANDLE_STATE),
            },
            Some(_) => Err(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE),
            None => Err(ERROR_INVALID_HANDLE),
        }
    }
}

/// Thread-safe `winhttp.dll` HLE state with loopback-only sockets.
///
/// Tracks opaque Session, Connect, Request and WebSocket handles. HTTPS requires an explicitly
/// configured trust store and checks the peer's certificate chain and host.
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
        // Preserve the allocator position so an in-flight exchange can never
        // publish its result to a request created after reset.
        let entries = std::mem::take(
            &mut self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entries,
        );
        entries.into_values().for_each(HandleEntry::release);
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
            Some(HandleEntry::Request(req)) => Some(req.metadata.headers.clone()),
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
        self.record_call(symbol, detail, code, None);
        ret
    }

    fn succeed_with<T>(&self, symbol: &str, detail: String, ret: T) -> T {
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(symbol, detail, ERROR_SUCCESS, None);
        ret
    }

    fn record_call(
        &self,
        symbol: &str,
        detail: String,
        error: u32,
        failure_field: Option<(&'static str, &'static str)>,
    ) {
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
            if let Some((field, category)) = failure_field {
                fields.insert(field.to_owned(), TelemetryValue::Str(category.to_owned()));
            }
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
        let Ok((user_agent, complete_user_agent)) =
            (unsafe { read_optional_wstr(psz_agent, true) })
        else {
            return self.fail_with(
                "WinHttpOpen",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpen invalid user-agent pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR` before reading UTF-16LE units.
        let Ok((proxy, _)) = (unsafe { read_optional_wstr(psz_proxy, false) }) else {
            return self.fail_with(
                "WinHttpOpen",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpen invalid proxy pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper checks null and `MIN_VALID_GUEST_PTR` before reading UTF-16LE units.
        let Ok((proxy_bypass, _)) = (unsafe { read_optional_wstr(psz_proxy_bypass, false) }) else {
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
            user_agent,
            complete_user_agent,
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

        self.succeed_with(
            "WinHttpOpen",
            format!("WinHttpOpen(access={dw_access_type}) -> 0x{handle:x}"),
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
        let Ok((Some(server_name), complete_server_name)) =
            (unsafe { read_optional_wstr(pswz_server_name, true) })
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
        let (session_timeouts, session_flags) = match table.entries.get(&h_session) {
            Some(HandleEntry::Session(sess)) => (sess.timeouts, sess.flags),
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
            session_flags,
            server_name: server_name.clone(),
            complete_server_name,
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
        let Ok((verb_opt, complete_verb)) = (unsafe { read_optional_wstr(pwsz_verb, true) }) else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid verb pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper validates pointer before reading UTF-16LE units.
        let Ok((object_opt, complete_object)) =
            (unsafe { read_optional_wstr(pwsz_object_name, true) })
        else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid object name pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper validates pointer before reading UTF-16LE units.
        let Ok((version_opt, complete_version)) =
            (unsafe { read_optional_wstr(pwsz_version, true) })
        else {
            return self.fail_with(
                "WinHttpOpenRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpOpenRequest invalid version pointer".to_owned(),
                0,
            );
        };
        // SAFETY: Helper validates pointer before reading UTF-16LE units.
        let Ok((referrer_opt, _)) = (unsafe { read_optional_wstr(pwsz_referrer, false) }) else {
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

        let Some(handle) = table.allocate(HandleEntry::Request(Box::new(RequestHandle {
            metadata: RequestMetadata {
                connect_handle: h_connect,
                verb,
                object_name,
                version,
                complete_request_line: complete_verb && complete_object && complete_version,
                referrer: referrer_opt,
                accept_types,
                flags: dw_flags,
                timeouts: connect_timeouts,
                headers: Vec::new(),
                upgrade: false,
            },
            options: BTreeMap::new(),
            state: RequestState::Open,
        }))) else {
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
            format!("WinHttpOpenRequest(connect=0x{h_connect:x}) -> 0x{handle:x}"),
            handle,
        )
    }

    /// `WinHttpCloseHandle` releases any valid WinHTTP handle.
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
        let Some(entry) = removed else {
            return self.fail_with(
                "WinHttpCloseHandle",
                ERROR_INVALID_HANDLE,
                format!("WinHttpCloseHandle(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
        };
        entry.release();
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
        let Some(timeouts) = entry.timeouts_mut() else {
            drop(table);
            return self.fail_with(
                "WinHttpSetTimeouts",
                ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
                "WinHttpSetTimeouts requires an HTTP handle".into(),
                0,
            );
        };
        *timeouts = WinHttpTimeouts {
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
        if dw_option == WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET {
            let code = if !lp_buffer.is_null() || dw_buffer_length != 0 {
                ERROR_INVALID_PARAMETER
            } else {
                let mut table = self
                    .handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match table.entries.get_mut(&h_internet) {
                    Some(HandleEntry::Request(req)) if matches!(req.state, RequestState::Open) => {
                        req.metadata.upgrade = true;
                        ERROR_SUCCESS
                    }
                    Some(HandleEntry::Request(_)) => ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
                    Some(_) => ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
                    None => ERROR_INVALID_HANDLE,
                }
            };
            if code == ERROR_SUCCESS {
                return self.succeed_with(
                    "WinHttpSetOption",
                    format!("WinHttpSetOption(0x{h_internet:x}, opt={dw_option}) -> TRUE"),
                    1,
                );
            }
            return self.fail_with(
                "WinHttpSetOption",
                code,
                format!("WinHttpSetOption(0x{h_internet:x}, opt={dw_option}) -> {code}"),
                0,
            );
        }
        if dw_option == WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT
            && dw_buffer_length != size_of::<u32>() as u32
        {
            return self.fail_with(
                "WinHttpSetOption",
                ERROR_INVALID_PARAMETER,
                "WinHttpSetOption requires a DWORD close timeout".into(),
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
        let result = match (entry, dw_option) {
            (HandleEntry::WebSocket(socket), _) => socket.set_option(dw_option, &bytes),
            (_, WINHTTP_OPTION_WEB_SOCKET_CLOSE_TIMEOUT) => {
                Err(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE)
            }
            (entry, _) => {
                entry
                    .options_mut()
                    .expect("HTTP options")
                    .insert(dw_option, bytes);
                Ok(())
            }
        };
        drop(table);
        if let Err(code) = result {
            return self.fail_with(
                "WinHttpSetOption",
                code,
                format!("WinHttpSetOption(0x{h_internet:x}, opt={dw_option}) -> {code}"),
                0,
            );
        }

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
        if !self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .contains_key(&h_internet)
        {
            return self.fail_with(
                "WinHttpQueryOption",
                ERROR_INVALID_HANDLE,
                format!("WinHttpQueryOption(0x{h_internet:x}) -> ERROR_INVALID_HANDLE"),
                0,
            );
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
        let value_bytes = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .get(&h_internet)
            .ok_or(ERROR_INVALID_HANDLE)
            .and_then(|entry| entry.query_option(dw_option, avail));
        let (need, bytes) = match value_bytes {
            Ok(value) => value,
            Err(code) => {
                return self.fail_with(
                    "WinHttpQueryOption",
                    code,
                    format!("WinHttpQueryOption(0x{h_internet:x}, opt={dw_option}) -> {code}"),
                    0,
                )
            }
        };
        if avail == 0 || avail < need {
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
        self.succeed_with(
            "WinHttpQueryOption",
            format!("WinHttpQueryOption(0x{h_internet:x}, opt={dw_option}) -> TRUE"),
            1,
        )
    }

    /// `WinHttpAddRequestHeaders` validates the request and stores header modifications.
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
        let (header_str, complete) =
            unsafe { read_len_or_nul_wstr_with_limit(lpsz_headers, dw_headers_length, true) };

        let mut table = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match table.entries.get_mut(&h_request) {
            Some(HandleEntry::Request(req)) => {
                // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpaddrequestheaders
                let validation = if complete {
                    transport::check_new_request_headers(
                        &req.metadata.headers,
                        dw_modifiers,
                        &header_str,
                    )
                } else {
                    Err((ERROR_INVALID_PARAMETER, "incomplete request headers".into()))
                };
                if let Err((code, detail)) = validation {
                    drop(table);
                    return self.fail_with(
                        "WinHttpAddRequestHeaders",
                        code,
                        format!("WinHttpAddRequestHeaders(0x{h_request:x}, mod=0x{dw_modifiers:x}) -> {code} ({detail})"),
                        0,
                    );
                }
                if req.metadata.headers.len() >= MAX_REQUEST_HEADER_BLOCKS {
                    drop(table);
                    return self.fail_with(
                        "WinHttpAddRequestHeaders",
                        ERROR_INVALID_PARAMETER,
                        format!("WinHttpAddRequestHeaders(0x{h_request:x}) header cap exceeded"),
                        0,
                    );
                }
                req.metadata.headers.push((dw_modifiers, header_str));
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
        if (dw_optional_length as usize) > MAX_REQUEST_BODY_BYTES {
            return self.fail_with(
                "WinHttpSendRequest",
                ERROR_INVALID_PARAMETER,
                "WinHttpSendRequest optional body exceeds safety cap -> ERROR_INVALID_PARAMETER"
                    .to_owned(),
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

        let (send_headers, complete) = if !lpsz_headers.is_null() && dw_headers_length != 0 {
            // SAFETY: the caller provides explicit-length or NUL-terminated guest headers.
            let (headers, complete) =
                unsafe { read_len_or_nul_wstr_with_limit(lpsz_headers, dw_headers_length, true) };
            (Some(headers), complete)
        } else {
            (None, true)
        };
        let result = (|| {
            let (request, old_state, cancellation) = {
                let mut table = self
                    .handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(HandleEntry::Request(req)) = table.entries.get(&h_request) else {
                    return Err((ERROR_INVALID_HANDLE, "request was closed".into()));
                };
                // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpsendrequest#remarks
                let retry_blocked = match (&req.state, req.metadata.upgrade) {
                    (RequestState::Exchanging(_), _) => Some("request exchange in progress"),
                    (RequestState::Writing { .. }, true) => Some("request body write in progress"),
                    (RequestState::Sent(_), true) => Some("receive response before retrying"),
                    (RequestState::Received(exchange), true)
                        if exchange.response.status_code == 101 =>
                    {
                        // Spec: https://www.rfc-editor.org/rfc/rfc6455.html#section-4.1
                        Some(if exchange.upgrade_rejection.is_some() {
                            "upgrade rejected after 101, open a new request"
                        } else {
                            "request already switched protocols"
                        })
                    }
                    (RequestState::Received(exchange), true)
                        if exchange.response.read_pos != exchange.response.body.len() =>
                    {
                        Some("read remaining response body before retrying")
                    }
                    _ => None,
                };
                if let Some(detail) = retry_blocked {
                    return Err((ERROR_WINHTTP_INCORRECT_HANDLE_STATE, detail.into()));
                }
                if req.metadata.upgrade
                    && (req.metadata.verb != "GET"
                        || req.metadata.version != "HTTP/1.1"
                        || dw_optional_length != 0
                        || dw_total_length != 0)
                {
                    return Err((
                        ERROR_INVALID_PARAMETER,
                        "upgrade requires GET HTTP/1.1 with no body".into(),
                    ));
                }
                if !complete {
                    let detail = if req.metadata.upgrade {
                        "incomplete WebSocket request headers"
                    } else {
                        "incomplete request headers"
                    };
                    return Err((ERROR_INVALID_PARAMETER, detail.into()));
                }
                if let Some(headers) = send_headers.as_deref() {
                    transport::validate_request_headers(headers)?;
                }
                let request = RequestExchange::from_table(&table, &req.metadata, &req.options)?;
                let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) else {
                    unreachable!("request was checked under the same lock");
                };
                let cancellation = req
                    .metadata
                    .upgrade
                    .then(|| Arc::new(UpgradeCancellation::default()));
                let old_state = std::mem::replace(
                    &mut req.state,
                    RequestState::Exchanging(cancellation.clone()),
                );
                (request, old_state, cancellation)
            };
            let result = self.exchange_trust(&request).and_then(|trust| {
                let mut body = vec![0u8; dw_optional_length as usize];
                if !body.is_empty() {
                    // SAFETY: the optional pointer was validated above and the caller provides these bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(lp_optional.cast(), body.as_mut_ptr(), body.len())
                    };
                }
                if (dw_total_length as usize) > body.len() {
                    return Ok(RequestState::Writing { send_headers, body });
                }
                transport::exchange(
                    &request,
                    send_headers.as_deref(),
                    &body,
                    trust,
                    cancellation.as_deref(),
                )
                .map(RequestState::Sent)
            });
            self.finish_exchange(h_request, old_state, result)
        })();
        self.report_exchange("WinHttpSendRequest", h_request, result)
    }

    fn exchange_trust(
        &self,
        request: &RequestExchange,
    ) -> Result<Option<(Tls13TrustStore, X509VerifyOptions)>, (u32, String)> {
        if !is_loopback_host(&request.server_name) {
            return Err((
                ERROR_WINHTTP_CANNOT_CONNECT,
                "non-loopback host rejected".into(),
            ));
        }
        let secure = request.metadata.flags & WINHTTP_FLAG_SECURE != 0;
        if !secure {
            return Ok(None);
        }
        let flags = request.security_flags;
        let verify_options = X509VerifyOptions {
            ignore_unknown_ca: (flags & SECURITY_FLAG_IGNORE_UNKNOWN_CA) != 0,
            ignore_cn_invalid: (flags & SECURITY_FLAG_IGNORE_CERT_CN_INVALID) != 0,
            ignore_date_invalid: (flags & SECURITY_FLAG_IGNORE_CERT_DATE_INVALID) != 0,
        };
        if let Some(trust) = self.loopback_tls_trust_store() {
            return Ok(Some((trust, verify_options)));
        }
        if verify_options.ignore_unknown_ca {
            return Ok(Some((Tls13TrustStore::empty(), verify_options)));
        }
        Err((
            ERROR_WINHTTP_CANNOT_CONNECT,
            "offline TLS rejected without trust store or SECURITY_FLAG_IGNORE_UNKNOWN_CA".into(),
        ))
    }

    fn finish_exchange(
        &self,
        h_request: usize,
        old_state: RequestState,
        result: Result<RequestState, (u32, String)>,
    ) -> Result<Option<&'static str>, (u32, String)> {
        let (next_state, error) = match result {
            Ok(state) => (state, None),
            Err(error) => (old_state, Some(error)),
        };
        let rejection = match &next_state {
            RequestState::Sent(exchange) | RequestState::Received(exchange) => {
                exchange.upgrade_rejection
            }
            _ => None,
        };
        {
            let mut table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) else {
                return Err((
                    ERROR_INVALID_HANDLE,
                    "request was closed during exchange".into(),
                ));
            };
            debug_assert!(matches!(req.state, RequestState::Exchanging(_)));
            req.state = next_state;
        }
        error.map_or(Ok(rejection), Err)
    }

    fn report_exchange(
        &self,
        symbol: &str,
        h_request: usize,
        result: Result<Option<&'static str>, (u32, String)>,
    ) -> i32 {
        match result {
            Ok(rejection) => {
                let mut detail = format!("{symbol}(0x{h_request:x}) -> TRUE");
                if let Some(rejection) = rejection {
                    detail.push_str(" - upgrade rejected: ");
                    detail.push_str(rejection);
                }
                self.succeed_with(symbol, detail, 1)
            }
            Err((code, message)) => self.fail_with(
                symbol,
                code,
                format!("{symbol}(0x{h_request:x}) -> {code} ({message})"),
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
        if (dw_number_of_bytes_to_write as usize) > MAX_REQUEST_BODY_BYTES {
            return self.fail_with(
                "WinHttpWriteData",
                ERROR_INVALID_PARAMETER,
                "WinHttpWriteData chunk exceeds safety cap".to_owned(),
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
        if body
            .len()
            .checked_add(chunk.len())
            .map_or(true, |total| total > MAX_REQUEST_BODY_BYTES)
        {
            drop(table);
            return self.fail_with(
                "WinHttpWriteData",
                ERROR_INVALID_PARAMETER,
                "WinHttpWriteData cumulative body exceeds safety cap".to_owned(),
                0,
            );
        }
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
        let result = (|| {
            let (request, send_headers, body) = {
                let mut table = self
                    .handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let req = match table.entries.get(&h_request) {
                    Some(HandleEntry::Request(req)) => req,
                    Some(_) => {
                        return Err((
                            ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
                            "expected a request handle".into(),
                        ))
                    }
                    None => return Err((ERROR_INVALID_HANDLE, "unknown request".into())),
                };
                let exchange = match req.state {
                    RequestState::Writing { .. } => Ok(Some(RequestExchange::from_table(
                        &table,
                        &req.metadata,
                        &req.options,
                    )?)),
                    RequestState::Sent(_) => Ok(None),
                    RequestState::Open => Err("request is not sent"),
                    RequestState::Exchanging(_) => Err("request exchange in progress"),
                    RequestState::Received(_) => Err("response already received"),
                }
                .map_err(|detail| (ERROR_WINHTTP_INCORRECT_HANDLE_STATE, detail.into()))?;
                let Some(HandleEntry::Request(req)) = table.entries.get_mut(&h_request) else {
                    unreachable!("request was checked under the same lock");
                };
                match std::mem::replace(&mut req.state, RequestState::Exchanging(None)) {
                    RequestState::Sent(response) => {
                        req.state = RequestState::Received(response);
                        return Ok(None);
                    }
                    RequestState::Writing { send_headers, body } => (
                        exchange.expect("writing request has an exchange snapshot"),
                        send_headers,
                        body,
                    ),
                    _ => unreachable!("request state was checked under the same lock"),
                }
            };
            let response = self.exchange_trust(&request).and_then(|trust| {
                transport::exchange(&request, send_headers.as_deref(), &body, trust, None)
                    .map(RequestState::Received)
            });
            self.finish_exchange(h_request, RequestState::Open, response)
        })();
        self.report_exchange("WinHttpReceiveResponse", h_request, result)
    }

    #[cfg(test)]
    fn take_upgrade(&self, h_request: usize) -> Result<Transport, u32> {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .upgrade_request(h_request)?
            .take_upgrade()
            .ok_or(ERROR_WINHTTP_INCORRECT_HANDLE_STATE)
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
        let query_id = dw_info_level & 0xFFFF;
        let fail_with_reason = |code, reason: Option<&str>| {
            let mut detail =
                format!("WinHttpQueryHeaders(0x{h_request:x}, id={query_id}) -> {code}");
            if let Some(reason) = reason {
                detail.push_str(" (");
                detail.push_str(reason);
                detail.push(')');
            }
            self.fail_with("WinHttpQueryHeaders", code, detail, 0)
        };
        let fail = |code| fail_with_reason(code, None);
        let succeed = || {
            self.succeed_with(
                "WinHttpQueryHeaders",
                format!("WinHttpQueryHeaders(0x{h_request:x}, id={query_id}) -> TRUE"),
                1,
            )
        };
        if let Some(err) = self.validate_request_handle(h_request) {
            return fail(err);
        }
        if !is_valid_guest_ptr(lpdw_buffer_length) {
            return fail(ERROR_INVALID_PARAMETER);
        }
        if !pwsz_name.is_null() && !is_valid_guest_ptr(pwsz_name) {
            return fail(ERROR_INVALID_PARAMETER);
        }
        if !lp_buffer.is_null() && !is_valid_guest_ptr(lp_buffer) {
            return fail(ERROR_INVALID_PARAMETER);
        }
        if !lpdw_index.is_null() && !is_valid_guest_ptr(lpdw_index) {
            return fail(ERROR_INVALID_PARAMETER);
        }

        let response = {
            let table = self
                .handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match table.entries.get(&h_request) {
                Some(HandleEntry::Request(req)) => match &req.state {
                    RequestState::Received(exchange) => {
                        let response = &exchange.response;
                        Ok((
                            response.version.clone(),
                            response.status_code,
                            response.status_text.clone(),
                            response.headers.clone(),
                            response.body.len(),
                        ))
                    }
                    RequestState::Exchanging(_) => Err((
                        ERROR_WINHTTP_HEADER_NOT_FOUND,
                        Some("request exchange in progress"),
                    )),
                    RequestState::Sent(_) => Err((
                        ERROR_WINHTTP_HEADER_NOT_FOUND,
                        Some("call ReceiveResponse before querying headers"),
                    )),
                    _ => Err((ERROR_WINHTTP_HEADER_NOT_FOUND, None)),
                },
                _ => Err((ERROR_INVALID_HANDLE, None)),
            }
        };
        let (version, status_code, status_text, headers, body_len) = match response {
            Ok(head) => head,
            Err((error, reason)) => return fail_with_reason(error, reason),
        };

        let as_number = (dw_info_level & WINHTTP_QUERY_FLAG_NUMBER) != 0;
        let start_idx = if !lpdw_index.is_null() {
            unsafe { ptr::read_unaligned(lpdw_index) as usize }
        } else {
            0
        };

        let find_header = |target: &str| -> Option<(String, usize)> {
            let mut match_count = 0usize;
            for (k, v) in &headers {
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
            WINHTTP_QUERY_STATUS_CODE => (status_code.to_string(), start_idx),
            WINHTTP_QUERY_STATUS_TEXT => (status_text, start_idx),
            WINHTTP_QUERY_VERSION => (version, start_idx),
            WINHTTP_QUERY_CONTENT_TYPE => match find_header("content-type") {
                Some(pair) => pair,
                None => {
                    return fail(ERROR_WINHTTP_HEADER_NOT_FOUND);
                }
            },
            // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpqueryheaders
            // Treat a synthesized body length as one occurrence if the field is absent.
            WINHTTP_QUERY_CONTENT_LENGTH => match find_header("content-length") {
                Some(pair) => pair,
                None if start_idx == 0 && status_code != 101 => (body_len.to_string(), 1),
                None => {
                    return fail(ERROR_WINHTTP_HEADER_NOT_FOUND);
                }
            },
            WINHTTP_QUERY_RAW_HEADERS => {
                let mut raw = format!("{version} {status_code} {status_text}\0");
                for (k, v) in &headers {
                    raw.push_str(k);
                    raw.push_str(": ");
                    raw.push_str(v);
                    raw.push('\0');
                }
                (raw, start_idx)
            }
            WINHTTP_QUERY_RAW_HEADERS_CRLF => {
                let mut raw = format!("{version} {status_code} {status_text}\r\n");
                for (k, v) in &headers {
                    raw.push_str(k);
                    raw.push_str(": ");
                    raw.push_str(v);
                    raw.push_str("\r\n");
                }
                raw.push_str("\r\n");
                (raw, start_idx)
            }
            WINHTTP_QUERY_ALLOW => match find_header("allow") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_DATE => match find_header("date") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_EXPIRES => match find_header("expires") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_LAST_MODIFIED => match find_header("last-modified") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_CONNECTION => match find_header("connection") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_ACCEPT => match find_header("accept") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_LOCATION => match find_header("location") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_RETRY_AFTER => match find_header("retry-after") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_SERVER => match find_header("server") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_WWW_AUTHENTICATE => match find_header("www-authenticate") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_SET_COOKIE => match find_header("set-cookie") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_CACHE_CONTROL => match find_header("cache-control") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_ETAG => match find_header("etag") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_HOST => match find_header("host") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_TRANSFER_ENCODING => match find_header("transfer-encoding") {
                Some(pair) => pair,
                None => return fail(ERROR_WINHTTP_HEADER_NOT_FOUND),
            },
            WINHTTP_QUERY_CUSTOM => {
                if pwsz_name.is_null() {
                    return fail(ERROR_INVALID_PARAMETER);
                }
                // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winhttp/nf-winhttp-winhttpqueryheaders
                // SAFETY: The caller supplies a readable, NUL-terminated field name.
                let (name, complete) =
                    unsafe { read_len_or_nul_wstr_with_limit(pwsz_name, u32::MAX, true) };
                if !complete {
                    return fail(ERROR_INVALID_PARAMETER);
                }
                match find_header(&name) {
                    Some(pair) => pair,
                    None => {
                        return fail(ERROR_WINHTTP_HEADER_NOT_FOUND);
                    }
                }
            }
            _ => {
                return fail(ERROR_WINHTTP_HEADER_NOT_FOUND);
            }
        };

        let avail = unsafe { ptr::read_unaligned(lpdw_buffer_length) };
        if as_number {
            // Use the agreed decimal length for a coalesced field. Keep the
            // original field available to string queries.
            let num = if query_id == WINHTTP_QUERY_CONTENT_LENGTH
                && status_code != 101
                && value_str.contains(',')
            {
                transport::agreed_content_length([value_str.as_str()])
                    .ok()
                    .flatten()
                    .and_then(|length| u32::try_from(length).ok())
            } else {
                value_str.trim().parse::<u32>().ok()
            };
            let Some(num) = num else {
                return fail(ERROR_INVALID_PARAMETER);
            };
            let need = size_of::<u32>() as u32;
            if lp_buffer.is_null() || avail < need {
                unsafe { ptr::write_unaligned(lpdw_buffer_length, need) };
                return fail(ERROR_INSUFFICIENT_BUFFER);
            }
            unsafe {
                ptr::write_unaligned(lp_buffer.cast::<u32>(), num);
                ptr::write_unaligned(lpdw_buffer_length, need);
                if !lpdw_index.is_null() {
                    ptr::write_unaligned(lpdw_index, next_idx as u32);
                }
            }
            return succeed();
        }

        let wide: Vec<u16> = value_str.encode_utf16().chain(std::iter::once(0)).collect();
        let need_bytes = (wide.len() * 2) as u32;
        if lp_buffer.is_null() || avail < need_bytes {
            unsafe { ptr::write_unaligned(lpdw_buffer_length, need_bytes) };
            return fail(ERROR_INSUFFICIENT_BUFFER);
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
        succeed()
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
                RequestState::Received(exchange) => {
                    let response = &exchange.response;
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
                RequestState::Received(exchange) => {
                    let response = &mut exchange.response;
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
        if !pwsz_url.is_null() && !is_valid_guest_ptr(pwsz_url) {
            return self.fail_with(
                "WinHttpCreateUrl",
                ERROR_INVALID_PARAMETER,
                "WinHttpCreateUrl invalid output buffer pointer".to_owned(),
                0,
            );
        }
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
    let addr = ptr as usize;
    if !(MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr) {
        return false;
    }
    let sz = size_of::<T>();
    if sz == 0 {
        return true;
    }
    addr.checked_add(sz - 1)
        .is_some_and(|last| last <= MAX_VALID_GUEST_PTR)
}

unsafe fn read_optional_wstr(
    ptr: *const u16,
    inspect_nul_at_limit: bool,
) -> Result<(Option<String>, bool), ()> {
    if ptr.is_null() {
        return Ok((None, true));
    }
    if !is_valid_guest_ptr(ptr) {
        return Err(());
    }
    // SAFETY: the caller provides a NUL-terminated buffer.
    let (value, complete) =
        unsafe { read_len_or_nul_wstr_with_limit(ptr, u32::MAX, inspect_nul_at_limit) };
    Ok((Some(value), complete))
}

unsafe fn read_len_or_nul_wstr(ptr: *const u16, len: u32) -> String {
    // SAFETY: forwards the caller's explicit-length or NUL-terminated buffer.
    unsafe { read_len_or_nul_wstr_with_limit(ptr, len, false) }.0
}

unsafe fn read_len_or_nul_wstr_with_limit(
    ptr: *const u16,
    len: u32,
    inspect_nul_at_limit: bool,
) -> (String, bool) {
    let len = (len != u32::MAX).then_some(len as usize);
    let count = len.unwrap_or(MAX_WSTRING_UNITS).min(MAX_WSTRING_UNITS);
    let mut units = Vec::new();
    for i in 0..count {
        // SAFETY: the caller provides the specified units or a NUL-terminated buffer.
        let unit = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if unit == 0 {
            return (
                String::from_utf16_lossy(&units),
                len.is_none() || len == Some(i + 1),
            );
        }
        units.push(unit);
    }
    let complete = match len {
        Some(len) => len <= MAX_WSTRING_UNITS,
        None if inspect_nul_at_limit => {
            // SAFETY: all preceding units were nonzero. A NUL-terminated input
            // contains at least one more unit, which may be the terminator.
            unsafe { ptr::read_unaligned(ptr.add(count)) == 0 }
        }
        None => false,
    };
    (String::from_utf16_lossy(&units), complete)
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
        let (Some(item), _) = (unsafe { read_optional_wstr(item_ptr, false)? }) else {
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
        if u <= 0x20 || u == 0x7F {
            return false;
        }
        if matches!(
            u,
            0x2F /* '/' */ | 0x3F /* '?' */ | 0x23 /* '#' */ | 0x40 /* '@' */ | 0x5C /* '\\' */
        ) {
            return false;
        }
    }
    true
}

/// Offline HTTP/1.1 response parser entry point returning `(status_code, header_count, body_len)`.
pub fn parse_http11_response_bytes(
    bytes: &[u8],
    head_request: bool,
) -> std::io::Result<(u32, usize, usize)> {
    transport::parse_http11_response_bytes(bytes, head_request)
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
        _ => return websocket::lookup_export(sym),
    };
    Some(addr as u64)
}

#[cfg(test)]
mod upgrade_tests;

#[cfg(test)]
mod websocket_tests;

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export, Win64OsExtContext};
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_loader::ImportSymbol;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::mem::{align_of, offset_of};
    use std::sync::atomic::AtomicU32 as TestAtomicU32;
    use std::sync::MutexGuard;
    use std::time::Duration;

    static HOOK_LAST_ERROR: TestAtomicU32 = TestAtomicU32::new(0);

    fn test_last_error_hook(code: u32) {
        HOOK_LAST_ERROR.store(code, Ordering::SeqCst);
    }

    struct ScopedDefaultWinHttpGuard<'a> {
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> ScopedDefaultWinHttpGuard<'a> {
        fn acquire() -> Self {
            let lock = super::super::lock_global_os_ext_for_test();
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
    fn winhttp_upgrade_option_rejects_session_handle() {
        let state = WinHttpState::new();
        // SAFETY: null optional strings and a null, zero-length option value.
        unsafe {
            let session = state.open(ptr::null(), 0, ptr::null(), ptr::null(), 0);
            assert_ne!(session, 0);
            assert_eq!(
                state.set_option(
                    session,
                    WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET,
                    ptr::null(),
                    0
                ),
                0
            );
        }
        assert_eq!(state.last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    }

    #[test]
    fn winhttp_stale_exchange_cannot_publish_after_reset() {
        let state = WinHttpState::new();
        let host = utf16_z("127.0.0.1");
        let open_request = || {
            // SAFETY: the host is NUL terminated and remaining pointers are optional.
            unsafe {
                let session = state.open(ptr::null(), 0, ptr::null(), ptr::null(), 0);
                assert_ne!(session, 0);
                let connect = state.connect(session, host.as_ptr(), 80, 0);
                assert_ne!(connect, 0);
                let request = state.open_request(
                    connect,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                );
                assert_ne!(request, 0);
                request
            }
        };

        let request = open_request();
        state.reset();
        let replacement = open_request();
        assert_ne!(request, replacement);
        let stale = RequestState::Sent(HttpExchange {
            response: HttpResponseData {
                version: "HTTP/1.1".into(),
                status_code: 101,
                status_text: "Switching Protocols".into(),
                headers: Vec::new(),
                body: Vec::new(),
                read_pos: 0,
            },
            upgrade: None,
            upgrade_rejection: None,
        });
        assert_eq!(
            state
                .finish_exchange(request, RequestState::Open, Ok(stale))
                .unwrap_err()
                .0,
            ERROR_INVALID_HANDLE
        );
        assert_eq!(state.receive_response(replacement, ptr::null_mut()), 0);
        assert_eq!(state.last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
        assert_eq!(state.open_handle_count(), 3);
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
    fn resolver_and_export_lookup_cover_all_winhttp_symbols() {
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
            "WinHttpWriteData",
            "WinHttpReceiveResponse",
            "WinHttpQueryHeaders",
            "WinHttpQueryDataAvailable",
            "WinHttpReadData",
            "WinHttpCrackUrl",
            "WinHttpCreateUrl",
            "WinHttpGetIEProxyConfigForCurrentUser",
            "WinHttpGetDefaultProxyConfiguration",
            "WinHttpWebSocketCompleteUpgrade",
            "WinHttpWebSocketSend",
            "WinHttpWebSocketReceive",
            "WinHttpWebSocketShutdown",
            "WinHttpWebSocketClose",
            "WinHttpWebSocketQueryCloseStatus",
        ];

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

    #[test]
    fn query_headers_supports_location_and_standard_rest_headers() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 2048];
            let _ = sock.read(&mut req_buf);
            let resp = concat!(
                "HTTP/1.1 302 Found\r\n",
                "Location: /api/next\r\n",
                "Server: AL-Test/24\r\n",
                "Cache-Control: no-store\r\n",
                "ETag: \"abc123\"\r\n",
                "Set-Cookie: sid=1; HttpOnly\r\n",
                "Content-Length: 4\r\n",
                "Connection: close\r\n\r\n",
                "move"
            );
            sock.write_all(resp.as_bytes()).unwrap();
        });

        let state = WinHttpState::new();
        let session = unsafe { state.open(ptr::null(), 1, ptr::null(), ptr::null(), 0) };
        let host = utf16_z("127.0.0.1");
        let conn = unsafe { state.connect(session, host.as_ptr(), port, 0) };
        let verb = utf16_z("GET");
        let path = utf16_z("/api/redirect");
        let req = unsafe {
            state.open_request(
                conn,
                verb.as_ptr(),
                path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
            )
        };
        assert_eq!(
            unsafe { state.send_request(req, ptr::null(), 0, ptr::null(), 0, 0, 0) },
            1
        );
        assert_eq!(state.receive_response(req, ptr::null_mut()), 1);

        let query_str = |id: u32| -> String {
            let mut buf = [0u16; 128];
            let mut len = (buf.len() * 2) as u32;
            let ok = unsafe {
                state.query_headers(
                    req,
                    id,
                    ptr::null(),
                    buf.as_mut_ptr().cast(),
                    &mut len,
                    ptr::null_mut(),
                )
            };
            assert_eq!(ok, 1, "query_headers id={id} failed");
            let n = len as usize / 2;
            String::from_utf16_lossy(&buf[..n])
        };

        assert_eq!(query_str(WINHTTP_QUERY_LOCATION), "/api/next");
        assert_eq!(query_str(WINHTTP_QUERY_SERVER), "AL-Test/24");
        assert_eq!(query_str(WINHTTP_QUERY_CACHE_CONTROL), "no-store");
        assert_eq!(query_str(WINHTTP_QUERY_ETAG), "\"abc123\"");
        assert_eq!(query_str(WINHTTP_QUERY_SET_COOKIE), "sid=1; HttpOnly");
        assert_eq!(query_str(WINHTTP_QUERY_CONNECTION), "close");

        assert_eq!(state.close_handle(req), 1);
        assert_eq!(state.close_handle(conn), 1);
        assert_eq!(state.close_handle(session), 1);
        server.join().unwrap();
    }
}
