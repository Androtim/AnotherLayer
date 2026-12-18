//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch16_ext`):
//! closes missing Win64 Service Control Manager (`advapi32.dll`) and
//! Performance Data Helper (`pdh.dll`) exports discovered during CLI Batch 16
//! (`static-web-server.exe`, `nats.exe`).
//!
//! Built with Rust `std` only: zero external crates, zero host SCM/PDH leaks,
//! and zero GPU dependencies.

use super::cli_batch15_ext::hle_close_service_handle as hle_batch15_close_service_handle;
use super::cli_batch3_ext::{hle_pdh_add_english_counter_w, hle_pdh_open_query_w};
use super::{
    default_os_ext, read_wstr_bounded, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER,
};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const PDH_DLL: &str = "pdh.dll";
const NCRYPT_DLL: &str = "ncrypt.dll";

const NTE_NOT_SUPPORTED: u32 = 0x8009_0029;

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const SERVICE_HANDLE_BASE: usize = 0x0002_F000;
const SERVICE_STATUS_HANDLE_BASE: usize = 0x0003_F000;
const PDH_COUNTER_BASE: usize = 0xC610_0001;
const PDH_COUNTER_RANGE: usize = 0x0010_0000;

const ERROR_SERVICE_DOES_NOT_EXIST: u32 = 1060;
const ERROR_FAILED_SERVICE_CONTROLLER_CONNECT: u32 = 1063;
const ERROR_SERVICE_EXISTS: u32 = 1073;

const SERVICE_STOPPED: u32 = 1;
const SERVICE_RUNNING: u32 = 4;
const SERVICE_PAUSED: u32 = 7;
const SERVICE_CONTROL_STOP: u32 = 1;
const SERVICE_CONTROL_PAUSE: u32 = 2;
const SERVICE_CONTROL_CONTINUE: u32 = 3;
const SERVICE_CONTROL_INTERROGATE: u32 = 4;
const SERVICE_WIN32_OWN_PROCESS: u32 = 0x10;
const SERVICE_ACCEPT_STOP: u32 = 0x1;
const SC_STATUS_PROCESS_INFO: u32 = 0;

const SERVICE_STATUS_BYTES: usize = 28;
const SERVICE_STATUS_PROCESS_BYTES: usize = 36;

const PDH_INVALID_ARGUMENT: i32 = 0xC000_0BBBu32 as i32;
const PDH_INVALID_HANDLE: i32 = 0xC000_0BBCu32 as i32;

macro_rules! cli16_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch16_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch16_ext`).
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

#[derive(Clone, Debug)]
struct ServiceStatusSnapshot {
    service_type: u32,
    current_state: u32,
    controls_accepted: u32,
    win32_exit_code: u32,
    service_specific_exit_code: u32,
    check_point: u32,
    wait_hint: u32,
}

impl Default for ServiceStatusSnapshot {
    fn default() -> Self {
        Self {
            service_type: SERVICE_WIN32_OWN_PROCESS,
            current_state: SERVICE_STOPPED,
            controls_accepted: SERVICE_ACCEPT_STOP,
            win32_exit_code: 0,
            service_specific_exit_code: 0,
            check_point: 0,
            wait_hint: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct SandboxedService {
    name_key: String,
    display_name: String,
    binary_path: String,
    start_type: u32,
    status: ServiceStatusSnapshot,
    description: String,
}

#[derive(Clone, Debug)]
struct RegisteredCtrlHandler {
    service_name: String,
    handler_proc: usize,
    context: usize,
    status: ServiceStatusSnapshot,
}

/// Thread-safe sandboxed state for `cli_batch16_ext` Win64 HLE exports.
#[derive(Debug)]
pub struct CliBatch16State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    next_service_handle: AtomicUsize,
    next_status_handle: AtomicUsize,
    services_by_name: Mutex<BTreeMap<String, SandboxedService>>,
    open_service_handles: Mutex<BTreeMap<usize, String>>,
    status_handles: Mutex<BTreeMap<usize, RegisteredCtrlHandler>>,
}

impl Default for CliBatch16State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch16State {
    /// Creates an isolated `CliBatch16State`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            next_service_handle: AtomicUsize::new(SERVICE_HANDLE_BASE),
            next_status_handle: AtomicUsize::new(SERVICE_STATUS_HANDLE_BASE),
            services_by_name: Mutex::new(BTreeMap::new()),
            open_service_handles: Mutex::new(BTreeMap::new()),
            status_handles: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches a [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a runtime `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime hooks when tearing down a guest session.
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

    /// Resets tracked service handles, services, and error slots for a clean guest session.
    pub fn reset(&self) {
        self.last_error_fallback.store(0, Ordering::Release);
        self.next_service_handle
            .store(SERVICE_HANDLE_BASE, Ordering::Release);
        self.next_status_handle
            .store(SERVICE_STATUS_HANDLE_BASE, Ordering::Release);
        self.services_by_name
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.open_service_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.status_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns the most recent Win32 error recorded on this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Returns the count of currently open sandboxed service handles.
    #[must_use]
    pub fn active_service_handle_count(&self) -> usize {
        self.open_service_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of registered sandboxed services.
    #[must_use]
    pub fn registered_service_count(&self) -> usize {
        self.services_by_name
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of registered service control handler handles.
    #[must_use]
    pub fn status_handle_count(&self) -> usize {
        self.status_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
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

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }
}

unsafe fn write_service_status(dst: *mut u8, st: &ServiceStatusSnapshot) {
    let words = [
        st.service_type,
        st.current_state,
        st.controls_accepted,
        st.win32_exit_code,
        st.service_specific_exit_code,
        st.check_point,
        st.wait_hint,
    ];
    for (idx, word) in words.iter().enumerate() {
        // SAFETY: Caller verified `dst` is writable for `SERVICE_STATUS_BYTES` (28 bytes).
        unsafe { ptr::write_unaligned(dst.add(idx * 4).cast::<u32>(), *word) };
    }
}

unsafe fn read_service_status(src: *const u8) -> ServiceStatusSnapshot {
    let mut words = [0u32; 7];
    for (idx, slot) in words.iter_mut().enumerate() {
        // SAFETY: Caller verified `src` is readable for `SERVICE_STATUS_BYTES` (28 bytes).
        *slot = unsafe { ptr::read_unaligned(src.add(idx * 4).cast::<u32>()) };
    }
    ServiceStatusSnapshot {
        service_type: words[0],
        current_state: words[1],
        controls_accepted: words[2],
        win32_exit_code: words[3],
        service_specific_exit_code: words[4],
        check_point: words[5],
        wait_hint: words[6],
    }
}

unsafe fn write_service_status_process(dst: *mut u8, st: &ServiceStatusSnapshot) {
    // SAFETY: Caller verified `dst` is writable for `SERVICE_STATUS_PROCESS_BYTES` (36 bytes).
    unsafe {
        write_service_status(dst, st);
        ptr::write_unaligned(dst.add(28).cast::<u32>(), std::process::id());
        ptr::write_unaligned(dst.add(32).cast::<u32>(), 0);
    }
}

// ---- advapi32.dll sandboxed Service Control Manager ----

cli16_abi_fn!(pub hle_create_service_w(
    h_sc_manager: *mut c_void,
    lp_service_name: *const u16,
    lp_display_name: *const u16,
    _dw_desired_access: u32,
    dw_service_type: u32,
    dw_start_type: u32,
    _dw_error_control: u32,
    lp_binary_path_name: *const u16,
    _lp_load_order_group: *const u16,
    _lpdw_tag_id: *mut u32,
    _lp_dependencies: *const u16,
    _lp_service_start_name: *const u16,
    _lp_password: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(ADVAPI32_DLL, "CreateServiceW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(h_sc_manager) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    }
    // SAFETY: Bounded UTF-16 read of required service name.
    let Some(name) = (unsafe { read_wstr_bounded(lp_service_name, 256) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let trimmed = name.trim();
    if trimmed.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let display_name = if is_valid_guest_ptr(lp_display_name) {
        // SAFETY: Bounded UTF-16 read of optional display name.
        unsafe { read_wstr_bounded(lp_display_name, 512) }.unwrap_or_else(|| trimmed.to_string())
    } else {
        trimmed.to_string()
    };
    let binary_path = if is_valid_guest_ptr(lp_binary_path_name) {
        // SAFETY: Bounded UTF-16 read of optional binary path.
        unsafe { read_wstr_bounded(lp_binary_path_name, 4096) }.unwrap_or_default()
    } else {
        String::new()
    };
    let name_key = trimmed.to_ascii_lowercase();
    let mut services = st
        .services_by_name
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if services.contains_key(&name_key) {
        st.set_last_error(ERROR_SERVICE_EXISTS);
        return ptr::null_mut();
    }
    let svc_type = if dw_service_type == 0 {
        SERVICE_WIN32_OWN_PROCESS
    } else {
        dw_service_type
    };
    services.insert(
        name_key.clone(),
        SandboxedService {
            name_key: name_key.clone(),
            display_name,
            binary_path,
            start_type: dw_start_type,
            status: ServiceStatusSnapshot {
                service_type: svc_type,
                ..ServiceStatusSnapshot::default()
            },
            description: String::new(),
        },
    );
    drop(services);
    let handle = st.next_service_handle.fetch_add(1, Ordering::AcqRel);
    st.open_service_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, name_key);
    st.set_last_error(0);
    handle as *mut c_void
});

cli16_abi_fn!(pub hle_open_service_w(
    h_sc_manager: *mut c_void,
    lp_service_name: *const u16,
    _dw_desired_access: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(ADVAPI32_DLL, "OpenServiceW", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(h_sc_manager) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return ptr::null_mut();
    }
    // SAFETY: Bounded UTF-16 read of required service name.
    let Some(name) = (unsafe { read_wstr_bounded(lp_service_name, 256) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let trimmed = name.trim();
    if trimmed.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let name_key = trimmed.to_ascii_lowercase();
    let exists = st
        .services_by_name
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&name_key);
    if !exists {
        st.set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
        return ptr::null_mut();
    }
    let handle = st.next_service_handle.fetch_add(1, Ordering::AcqRel);
    st.open_service_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, name_key);
    st.set_last_error(0);
    handle as *mut c_void
});

cli16_abi_fn!(pub hle_delete_service(h_service: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(ADVAPI32_DLL, "DeleteService", HleCallDisposition::Handled);
    let key_opt = st
        .open_service_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_service as usize))
        .cloned();
    let Some(name_key) = key_opt else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    st.services_by_name
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&name_key);
    st.set_last_error(0);
    1
});

cli16_abi_fn!(pub hle_change_service_config2_w(
    h_service: *mut c_void,
    dw_info_level: u32,
    lp_info: *const u8,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(
        ADVAPI32_DLL,
        "ChangeServiceConfig2W",
        HleCallDisposition::Handled,
    );
    let key_opt = st
        .open_service_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_service as usize))
        .cloned();
    let Some(name_key) = key_opt else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if dw_info_level == 1 && is_valid_guest_ptr(lp_info) {
        // SERVICE_DESCRIPTIONW contains a single `LPWSTR lpDescription` field.
        // SAFETY: Validated non-null guest pointer to pointer-sized struct.
        let desc_ptr = unsafe { ptr::read_unaligned(lp_info.cast::<*const u16>()) };
        let desc = if is_valid_guest_ptr(desc_ptr) {
            // SAFETY: Bounded UTF-16 read of optional description string.
            unsafe { read_wstr_bounded(desc_ptr, 4096) }.unwrap_or_default()
        } else {
            String::new()
        };
        if let Some(svc) = st
            .services_by_name
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&name_key)
        {
            svc.description = desc;
        }
    }
    st.set_last_error(0);
    1
});

cli16_abi_fn!(pub hle_control_service(
    h_service: *mut c_void,
    dw_control: u32,
    lp_service_status: *mut u8,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(ADVAPI32_DLL, "ControlService", HleCallDisposition::Handled);
    let key_opt = st
        .open_service_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_service as usize))
        .cloned();
    let Some(name_key) = key_opt else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !is_valid_guest_mut_ptr(lp_service_status) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut services = st
        .services_by_name
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(svc) = services.get_mut(&name_key) else {
        st.set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
        return 0;
    };
    match dw_control {
        SERVICE_CONTROL_STOP => svc.status.current_state = SERVICE_STOPPED,
        SERVICE_CONTROL_PAUSE => svc.status.current_state = SERVICE_PAUSED,
        SERVICE_CONTROL_CONTINUE => svc.status.current_state = SERVICE_RUNNING,
        SERVICE_CONTROL_INTERROGATE => {}
        _ => {}
    }
    let snapshot = svc.status.clone();
    drop(services);
    // SAFETY: Caller verified writable `SERVICE_STATUS` output buffer.
    unsafe { write_service_status(lp_service_status, &snapshot) };
    let _ = (snapshot.service_type, SERVICE_STATUS_BYTES);
    st.set_last_error(0);
    1
});

cli16_abi_fn!(pub hle_query_service_status_ex(
    h_service: *mut c_void,
    info_level: u32,
    lp_buffer: *mut u8,
    cb_buf_size: u32,
    pcb_bytes_needed: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(
        ADVAPI32_DLL,
        "QueryServiceStatusEx",
        HleCallDisposition::Handled,
    );
    let key_opt = st
        .open_service_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_service as usize))
        .cloned();
    let Some(name_key) = key_opt else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if info_level != SC_STATUS_PROCESS_INFO || !is_valid_guest_mut_ptr(pcb_bytes_needed) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let needed = SERVICE_STATUS_PROCESS_BYTES as u32;
    // SAFETY: `pcb_bytes_needed` passed `is_valid_guest_mut_ptr`.
    unsafe { ptr::write_unaligned(pcb_bytes_needed, needed) };
    if !is_valid_guest_mut_ptr(lp_buffer) || cb_buf_size < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let snapshot = st
        .services_by_name
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&name_key)
        .map(|svc| {
            let _ = (&svc.name_key, &svc.display_name, &svc.binary_path, svc.start_type, &svc.description);
            svc.status.clone()
        })
        .unwrap_or_default();
    // SAFETY: Caller verified `lp_buffer` has at least `SERVICE_STATUS_PROCESS_BYTES` bytes.
    unsafe { write_service_status_process(lp_buffer, &snapshot) };
    st.set_last_error(0);
    1
});

cli16_abi_fn!(pub hle_register_service_ctrl_handler_ex_w(
    lp_service_name: *const u16,
    lp_handler_proc: usize,
    lp_context: usize,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(
        ADVAPI32_DLL,
        "RegisterServiceCtrlHandlerExW",
        HleCallDisposition::Handled,
    );
    // SAFETY: Bounded UTF-16 read of required service name.
    let Some(name) = (unsafe { read_wstr_bounded(lp_service_name, 256) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if name.trim().is_empty() || lp_handler_proc == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let handle = st.next_status_handle.fetch_add(1, Ordering::AcqRel);
    st.status_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            RegisteredCtrlHandler {
                service_name: name.trim().to_string(),
                handler_proc: lp_handler_proc,
                context: lp_context,
                status: ServiceStatusSnapshot::default(),
            },
        );
    st.set_last_error(0);
    handle as *mut c_void
});

cli16_abi_fn!(pub hle_set_service_status(
    h_service_status: *mut c_void,
    lp_service_status: *const u8,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(ADVAPI32_DLL, "SetServiceStatus", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_service_status) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated non-null guest pointer to 28-byte `SERVICE_STATUS`.
    let incoming = unsafe { read_service_status(lp_service_status) };
    let mut handlers = st
        .status_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = handlers.get_mut(&(h_service_status as usize)) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let _ = (&entry.service_name, entry.handler_proc, entry.context);
    entry.status = incoming;
    st.set_last_error(0);
    1
});

cli16_abi_fn!(pub hle_start_service_ctrl_dispatcher_w(
    lp_service_start_table: *const u8,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(
        ADVAPI32_DLL,
        "StartServiceCtrlDispatcherW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(lp_service_start_table) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Console/sandboxed runs are not launched by Windows SCM.
    st.set_last_error(ERROR_FAILED_SERVICE_CONTROLLER_CONNECT);
    0
});

cli16_abi_fn!(pub hle_close_service_handle(h_sc_object: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    let key = h_sc_object as usize;
    let removed = st
        .open_service_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key)
        .is_some();
    if removed {
        st.record_call(ADVAPI32_DLL, "CloseServiceHandle", HleCallDisposition::Handled);
        st.set_last_error(0);
        1
    } else {
        // SAFETY: Delegates SCM handles created by `cli_batch15_ext::OpenSCManagerW`.
        unsafe { hle_batch15_close_service_handle(h_sc_object) }
    }
});

// ---- pdh.dll exports (nats.exe / Go nats-server pse_windows.go) ----

cli16_abi_fn!(pub hle_pdh_open_query(
    sz_data_source: *const u16,
    dw_user_data: usize,
    ph_query: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(PDH_DLL, "PdhOpenQuery", HleCallDisposition::Handled);
    // SAFETY: Shares query handle table with `cli_batch3_ext::PdhOpenQueryW`.
    unsafe { hle_pdh_open_query_w(sz_data_source, dw_user_data, ph_query) }
});

cli16_abi_fn!(pub hle_pdh_add_counter_w(
    h_query: *mut c_void,
    sz_full_counter_path: *const u16,
    dw_user_data: usize,
    ph_counter: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(PDH_DLL, "PdhAddCounterW", HleCallDisposition::Handled);
    // SAFETY: Shares counter handle table with `cli_batch3_ext::PdhAddEnglishCounterW`.
    unsafe { hle_pdh_add_english_counter_w(h_query, sz_full_counter_path, dw_user_data, ph_counter) }
});

cli16_abi_fn!(pub hle_pdh_get_formatted_counter_array_w(
    h_counter: *mut c_void,
    _dw_format: u32,
    lpdw_buffer_size: *mut u32,
    lpdw_item_count: *mut u32,
    _item_buffer: *mut u8,
) -> i32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(
        PDH_DLL,
        "PdhGetFormattedCounterArrayW",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lpdw_buffer_size) || !is_valid_guest_mut_ptr(lpdw_item_count) {
        return PDH_INVALID_ARGUMENT;
    }
    let h = h_counter as usize;
    if !(PDH_COUNTER_BASE..PDH_COUNTER_BASE + PDH_COUNTER_RANGE).contains(&h) {
        return PDH_INVALID_HANDLE;
    }
    // SAFETY: Validated writable guest pointers; sandbox reports 0 wildcard instances.
    unsafe {
        ptr::write_unaligned(lpdw_buffer_size, 0);
        ptr::write_unaligned(lpdw_item_count, 0);
    }
    0
});

// ---- ncrypt.dll export (nats.exe / Go nats-server certstore_windows.go) ----

cli16_abi_fn!(pub hle_ncrypt_sign_hash(
    _h_key: usize,
    _p_padding_info: *const c_void,
    _pb_hash_value: *const u8,
    _cb_hash_value: u32,
    _pb_signature: *mut u8,
    _cb_signature: u32,
    pcb_result: *mut u32,
    _dw_flags: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch16_ext;
    st.record_call(NCRYPT_DLL, "NCryptSignHash", HleCallDisposition::Handled);
    if is_valid_guest_mut_ptr(pcb_result) {
        // SAFETY: Output pointer passed `is_valid_guest_mut_ptr`.
        unsafe { ptr::write_unaligned(pcb_result, 0) };
    }
    st.set_last_error(NTE_NOT_SUPPORTED);
    NTE_NOT_SUPPORTED
});

/// Classifies Win64 exports handled by `cli_batch16_ext`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an `extern "win64"` export pointer (`u64`) handled by `cli_batch16_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (ADVAPI32_DLL, "CreateServiceW") => hle_create_service_w as *const () as usize,
        (ADVAPI32_DLL, "OpenServiceW") => hle_open_service_w as *const () as usize,
        (ADVAPI32_DLL, "DeleteService") => hle_delete_service as *const () as usize,
        (ADVAPI32_DLL, "ChangeServiceConfig2W") => {
            hle_change_service_config2_w as *const () as usize
        }
        (ADVAPI32_DLL, "ControlService") => hle_control_service as *const () as usize,
        (ADVAPI32_DLL, "QueryServiceStatusEx") => hle_query_service_status_ex as *const () as usize,
        (ADVAPI32_DLL, "RegisterServiceCtrlHandlerExW") => {
            hle_register_service_ctrl_handler_ex_w as *const () as usize
        }
        (ADVAPI32_DLL, "SetServiceStatus") => hle_set_service_status as *const () as usize,
        (ADVAPI32_DLL, "StartServiceCtrlDispatcherW") => {
            hle_start_service_ctrl_dispatcher_w as *const () as usize
        }
        (ADVAPI32_DLL, "CloseServiceHandle") => hle_close_service_handle as *const () as usize,
        (PDH_DLL, "PdhOpenQuery") => hle_pdh_open_query as *const () as usize,
        (PDH_DLL, "PdhAddCounterW") => hle_pdh_add_counter_w as *const () as usize,
        (PDH_DLL, "PdhGetFormattedCounterArrayW") => {
            hle_pdh_get_formatted_counter_array_w as *const () as usize
        }
        (NCRYPT_DLL, "NCryptSignHash") => hle_ncrypt_sign_hash as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::cli_batch15_ext::hle_open_sc_manager_w;
    use crate::win64_os_ext::cli_batch3_ext::hle_pdh_close_query;

    fn wide_z(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    #[test]
    fn cli_batch16_exports_classify_and_resolve() {
        let expected = [
            ("advapi32.dll", "CreateServiceW"),
            ("advapi32.dll", "OpenServiceW"),
            ("advapi32.dll", "DeleteService"),
            ("advapi32.dll", "ChangeServiceConfig2W"),
            ("advapi32.dll", "ControlService"),
            ("advapi32.dll", "QueryServiceStatusEx"),
            ("advapi32.dll", "RegisterServiceCtrlHandlerExW"),
            ("advapi32.dll", "SetServiceStatus"),
            ("advapi32.dll", "StartServiceCtrlDispatcherW"),
            ("advapi32.dll", "CloseServiceHandle"),
            ("pdh.dll", "PdhOpenQuery"),
            ("pdh.dll", "PdhAddCounterW"),
            ("pdh.dll", "PdhGetFormattedCounterArrayW"),
            ("ncrypt.dll", "NCryptSignHash"),
        ];
        for (dll, sym) in expected {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify {dll}!{sym}"
            );
            assert!(lookup_export(dll, sym).is_some(), "lookup {dll}!{sym}");
        }
    }

    #[test]
    fn cli_batch16_scm_and_pdh_functional_contracts() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch15_ext.reset();
        os.cli_batch16_ext.reset();
        os.cli_batch3_ext.reset();

        unsafe {
            // 1. SCM create/open/config/control/query/delete + chained CloseServiceHandle
            let scm = hle_open_sc_manager_w(ptr::null(), ptr::null(), 0);
            assert!(!scm.is_null());

            let name = wide_z("AnotherLayerDemoSvc");
            let display = wide_z("AnotherLayer Demo Service");
            let bin_path = wide_z("C:\\tools\\sws.exe");
            let svc = hle_create_service_w(
                scm,
                name.as_ptr(),
                display.as_ptr(),
                0,
                SERVICE_WIN32_OWN_PROCESS,
                2,
                0,
                bin_path.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
            );
            assert!(!svc.is_null());
            assert_eq!(os.cli_batch16_ext.registered_service_count(), 1);
            assert_eq!(os.cli_batch16_ext.active_service_handle_count(), 1);

            // Duplicate creation returns ERROR_SERVICE_EXISTS
            assert!(hle_create_service_w(
                scm,
                name.as_ptr(),
                display.as_ptr(),
                0,
                SERVICE_WIN32_OWN_PROCESS,
                2,
                0,
                bin_path.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
            )
            .is_null());
            assert_eq!(os.cli_batch16_ext.last_error(), ERROR_SERVICE_EXISTS);

            // Description update
            let desc_text = wide_z("Static file server test");
            let desc_ptr = desc_text.as_ptr();
            assert_eq!(
                hle_change_service_config2_w(svc, 1, (&desc_ptr as *const *const u16).cast()),
                1
            );

            // Open existing + missing
            let svc2 = hle_open_service_w(scm, name.as_ptr(), 0);
            assert!(!svc2.is_null());
            let missing_name = wide_z("DoesNotExist");
            assert!(hle_open_service_w(scm, missing_name.as_ptr(), 0).is_null());
            assert_eq!(
                os.cli_batch16_ext.last_error(),
                ERROR_SERVICE_DOES_NOT_EXIST
            );

            // ControlService transitions state
            let mut status_buf = [0u8; SERVICE_STATUS_BYTES];
            assert_eq!(
                hle_control_service(svc, SERVICE_CONTROL_CONTINUE, status_buf.as_mut_ptr()),
                1
            );
            let cur_state = ptr::read_unaligned(status_buf.as_ptr().add(4).cast::<u32>());
            assert_eq!(cur_state, SERVICE_RUNNING);

            // QueryServiceStatusEx checks buffer size then writes SERVICE_STATUS_PROCESS
            let mut needed = 0u32;
            assert_eq!(
                hle_query_service_status_ex(
                    svc,
                    SC_STATUS_PROCESS_INFO,
                    ptr::null_mut(),
                    0,
                    &mut needed
                ),
                0
            );
            assert_eq!(needed, SERVICE_STATUS_PROCESS_BYTES as u32);
            assert_eq!(os.cli_batch16_ext.last_error(), ERROR_INSUFFICIENT_BUFFER);

            let mut proc_buf = [0u8; SERVICE_STATUS_PROCESS_BYTES];
            assert_eq!(
                hle_query_service_status_ex(
                    svc,
                    SC_STATUS_PROCESS_INFO,
                    proc_buf.as_mut_ptr(),
                    proc_buf.len() as u32,
                    &mut needed
                ),
                1
            );
            assert_eq!(
                ptr::read_unaligned(proc_buf.as_ptr().add(4).cast::<u32>()),
                SERVICE_RUNNING
            );

            // Control handler + SetServiceStatus
            let status_handle =
                hle_register_service_ctrl_handler_ex_w(name.as_ptr(), 0x1234_5678, 0xABCD);
            assert!(!status_handle.is_null());
            assert_eq!(os.cli_batch16_ext.status_handle_count(), 1);
            assert_eq!(
                hle_set_service_status(status_handle, status_buf.as_ptr()),
                1
            );

            // Console run returns ERROR_FAILED_SERVICE_CONTROLLER_CONNECT
            let dummy_table = [0u8; 32];
            assert_eq!(hle_start_service_ctrl_dispatcher_w(dummy_table.as_ptr()), 0);
            assert_eq!(
                os.cli_batch16_ext.last_error(),
                ERROR_FAILED_SERVICE_CONTROLLER_CONNECT
            );

            // Delete + close all handles (service + chained SCM handle)
            assert_eq!(hle_delete_service(svc), 1);
            assert_eq!(os.cli_batch16_ext.registered_service_count(), 0);
            assert_eq!(hle_close_service_handle(svc2), 1);
            assert_eq!(hle_close_service_handle(svc), 1);
            assert_eq!(os.cli_batch16_ext.active_service_handle_count(), 0);
            assert_eq!(hle_close_service_handle(scm), 1);
            assert_eq!(os.cli_batch15_ext.active_scm_handle_count(), 0);

            // 2. PDH unsuffixed query + AddCounterW + GetFormattedCounterArrayW
            let mut h_query: *mut c_void = ptr::null_mut();
            assert_eq!(hle_pdh_open_query(ptr::null(), 0, &mut h_query), 0);
            assert!(!h_query.is_null());
            let counter_path = wide_z("\\Processor(_Total)\\% Processor Time");
            let mut h_counter: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_pdh_add_counter_w(h_query, counter_path.as_ptr(), 0, &mut h_counter),
                0
            );
            assert!(!h_counter.is_null());
            let mut buf_sz = 99u32;
            let mut item_cnt = 99u32;
            assert_eq!(
                hle_pdh_get_formatted_counter_array_w(
                    h_counter,
                    0x200,
                    &mut buf_sz,
                    &mut item_cnt,
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!((buf_sz, item_cnt), (0, 0));
            assert_eq!(
                hle_pdh_get_formatted_counter_array_w(
                    ptr::null_mut(),
                    0x200,
                    &mut buf_sz,
                    &mut item_cnt,
                    ptr::null_mut(),
                ),
                PDH_INVALID_HANDLE
            );
            assert_eq!(hle_pdh_close_query(h_query), 0);

            // 3. NCryptSignHash sandboxed NTE_NOT_SUPPORTED
            let mut sig_len = 77u32;
            assert_eq!(
                hle_ncrypt_sign_hash(
                    0,
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &mut sig_len,
                    0,
                ),
                NTE_NOT_SUPPORTED
            );
            assert_eq!(sig_len, 0);
        }

        os.cli_batch3_ext.reset();
        os.cli_batch16_ext.reset();
        os.cli_batch15_ext.reset();
    }
}
