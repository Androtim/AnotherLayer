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
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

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
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
        }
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
            // SAFETY: `lpdw_buffer_length` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpdw_buffer_length, size_of::<u32>() as u32) };
            return self.fail_with(
                "WinHttpQueryOption",
                ERROR_INSUFFICIENT_BUFFER,
                format!(
                    "WinHttpQueryOption(0x{h_internet:x}, opt={dw_option}) -> INSUFFICIENT_BUFFER"
                ),
                0,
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

    /// `WinHttpSendRequest` -> strictly offline; validates Request handle and fails with
    /// `ERROR_WINHTTP_CANNOT_CONNECT` (`12029`).
    ///
    /// # Safety
    /// Any non-null `lpsz_headers` / `lp_optional` pointers must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send_request(
        &self,
        h_request: usize,
        lpsz_headers: *const u16,
        _dw_headers_length: u32,
        lp_optional: *const c_void,
        dw_optional_length: u32,
        _dw_total_length: u32,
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

        self.fail_with(
            "WinHttpSendRequest",
            ERROR_WINHTTP_CANNOT_CONNECT,
            format!("WinHttpSendRequest(0x{h_request:x}) offline -> ERROR_WINHTTP_CANNOT_CONNECT"),
            0,
        )
    }

    /// `WinHttpReceiveResponse` -> validates Request handle, sets
    /// `ERROR_WINHTTP_INCORRECT_HANDLE_STATE` (`12019`), returns `0`.
    pub fn receive_response(&self, h_request: usize, _lp_reserved: *mut c_void) -> i32 {
        if let Some(err) = self.validate_request_handle(h_request) {
            return self.fail_with(
                "WinHttpReceiveResponse",
                err,
                format!("WinHttpReceiveResponse(0x{h_request:x}) -> {err}"),
                0,
            );
        }
        self.fail_with(
            "WinHttpReceiveResponse",
            ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
            format!("WinHttpReceiveResponse(0x{h_request:x}) -> INCORRECT_HANDLE_STATE"),
            0,
        )
    }

    /// `WinHttpQueryHeaders` -> validates Request handle, sets
    /// `ERROR_WINHTTP_HEADER_NOT_FOUND` (`12150`), returns `0`.
    ///
    /// # Safety
    /// Any non-null pointer arguments must reference valid guest memory.
    pub unsafe fn query_headers(
        &self,
        h_request: usize,
        _dw_info_level: u32,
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

        self.fail_with(
            "WinHttpQueryHeaders",
            ERROR_WINHTTP_HEADER_NOT_FOUND,
            format!("WinHttpQueryHeaders(0x{h_request:x}) -> HEADER_NOT_FOUND"),
            0,
        )
    }

    /// `WinHttpQueryDataAvailable` -> validates Request handle, writes `0` if out-ptr non-null,
    /// sets `ERROR_WINHTTP_INCORRECT_HANDLE_STATE` (`12019`), returns `0`.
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
        if !lpdw_number_of_bytes_available.is_null() {
            if !is_valid_guest_ptr(lpdw_number_of_bytes_available) {
                return self.fail_with(
                    "WinHttpQueryDataAvailable",
                    ERROR_INVALID_PARAMETER,
                    "WinHttpQueryDataAvailable invalid out pointer".to_owned(),
                    0,
                );
            }
            // SAFETY: Non-null pointer validated by `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpdw_number_of_bytes_available, 0) };
        }
        self.fail_with(
            "WinHttpQueryDataAvailable",
            ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
            format!("WinHttpQueryDataAvailable(0x{h_request:x}) -> INCORRECT_HANDLE_STATE"),
            0,
        )
    }

    /// `WinHttpReadData` -> validates Request handle, writes `0` bytes read if out-ptr non-null,
    /// sets `ERROR_WINHTTP_INCORRECT_HANDLE_STATE` (`12019`), returns `0`.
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
        if !lpdw_number_of_bytes_read.is_null() {
            if !is_valid_guest_ptr(lpdw_number_of_bytes_read) {
                return self.fail_with(
                    "WinHttpReadData",
                    ERROR_INVALID_PARAMETER,
                    "WinHttpReadData invalid bytes-read pointer".to_owned(),
                    0,
                );
            }
            // SAFETY: Non-null pointer validated by `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpdw_number_of_bytes_read, 0) };
        }
        self.fail_with(
            "WinHttpReadData",
            ERROR_WINHTTP_INCORRECT_HANDLE_STATE,
            format!("WinHttpReadData(0x{h_request:x}) -> INCORRECT_HANDLE_STATE"),
            0,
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
        "WinHttpReceiveResponse" => hle_winhttp_receive_response as *const () as usize,
        "WinHttpQueryHeaders" => hle_winhttp_query_headers as *const () as usize,
        "WinHttpQueryDataAvailable" => hle_winhttp_query_data_available as *const () as usize,
        "WinHttpReadData" => hle_winhttp_read_data as *const () as usize,
        "WinHttpCrackUrl" => hle_winhttp_crack_url as *const () as usize,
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
}
