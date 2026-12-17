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
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const WININET_DLL: &str = "wininet.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const HINTERNET_HANDLE_BASE: usize = 0x5749_0001;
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
/// WinINet error: requested HTTP header not found (`12150`).
pub const ERROR_HTTP_HEADER_NOT_FOUND: u32 = 12150;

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

/// Thread-safe, strictly offline, sandboxed `wininet.dll` HLE state.
///
/// Tracks opaque `HINTERNET` handles (Session, Connect, Request) in memory without touching
/// host sockets or proxy registries.
#[derive(Debug)]
pub struct WinInetState {
    handles: Mutex<HandleTable>,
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
        _dw_headers_length: u32,
        _dw_flags: u32,
        _dw_context: usize,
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
        if !lpsz_headers.is_null() && !is_valid_guest_ptr(lpsz_headers) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol}(0x{h_internet:x}) invalid headers pointer"),
                0,
            );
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
        _dw_headers_length: u32,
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
        if !lpsz_headers.is_null() && !is_valid_guest_ptr(lpsz_headers) {
            return self.fail_with(
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid headers pointer -> ERROR_INVALID_PARAMETER"),
                0,
            );
        }
        if dw_optional_length > 0 && !is_valid_guest_ptr(lp_optional) {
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

        self.fail_with(
            symbol,
            ERROR_INTERNET_CANNOT_CONNECT,
            format!("{symbol}(0x{h_request:x}) offline -> ERROR_INTERNET_CANNOT_CONNECT"),
            0,
        )
    }

    /// `HttpQueryInfoA` -> validates Request handle, sets `ERROR_HTTP_HEADER_NOT_FOUND` (`12150`), returns `0`.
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
                h_request,
                dw_info_level,
                lp_buffer,
                lpdw_buffer_length,
                lpdw_index,
            )
        }
    }

    /// `HttpQueryInfoW` -> validates Request handle, sets `ERROR_HTTP_HEADER_NOT_FOUND` (`12150`), returns `0`.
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
                h_request,
                dw_info_level,
                lp_buffer,
                lpdw_buffer_length,
                lpdw_index,
            )
        }
    }

    unsafe fn query_info_impl(
        &self,
        symbol: &str,
        h_request: usize,
        _dw_info_level: u32,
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

        self.fail_with(
            symbol,
            ERROR_HTTP_HEADER_NOT_FOUND,
            format!("{symbol}(0x{h_request:x}) -> ERROR_HTTP_HEADER_NOT_FOUND"),
            0,
        )
    }

    /// `InternetQueryDataAvailable` -> validates Request handle, writes `0` if out-ptr non-null,
    /// sets `ERROR_INTERNET_INCORRECT_HANDLE_STATE` (`12019`), returns `0`.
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
        if !lpdw_number_of_bytes_available.is_null() {
            if !is_valid_guest_ptr(lpdw_number_of_bytes_available) {
                return self.fail_with(
                    "InternetQueryDataAvailable",
                    ERROR_INVALID_PARAMETER,
                    "InternetQueryDataAvailable invalid out pointer".to_owned(),
                    0,
                );
            }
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

    /// `InternetReadFile` -> validates Request handle, writes `0` bytes read if out-ptr non-null,
    /// sets `ERROR_INTERNET_INCORRECT_HANDLE_STATE` (`12019`), returns `0`.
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
        if dw_number_of_bytes_to_read > 0 && !is_valid_guest_ptr(lp_buffer) {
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
        if !lpdw_number_of_bytes_read.is_null() {
            if !is_valid_guest_ptr(lpdw_number_of_bytes_read) {
                return self.fail_with(
                    "InternetReadFile",
                    ERROR_INVALID_PARAMETER,
                    "InternetReadFile invalid bytes-read pointer".to_owned(),
                    0,
                );
            }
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
        if dw_buffer_length > 0 && !is_valid_guest_ptr(lp_buffer) {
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
        entry.options_mut().insert(dw_option, bytes);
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
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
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
    if (dw_url_length as usize) > MAX_URL_UNITS {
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
    let question = T::from_ascii(b'?');
    let hash = T::from_ascii(b'#');
    let at = T::from_ascii(b'@');
    for &u in units {
        if u.is_ctrl_or_space() {
            return false;
        }
        if u == slash || u == question || u == hash || u == at {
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
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> ScopedDefaultWinInetGuard<'a> {
        fn acquire() -> Self {
            let lock = WININET_ABI_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ext = &default_os_ext().wininet_ext;
            ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
            ext.attach_last_error_setter(Some(test_last_error_hook));
            Self { _lock: lock }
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
}
