//! Sandboxed pure-Rust Win64 HLE extensions closing 8 additional DLLs imported by
//! Godot 4.8 and real 3D applications (`winmm`, `dbghelp`, `imm32`, `crypt32`, `hid`,
//! `avrt`, `iphlpapi`, and `uxtheme`), built from public Windows SDK specifications
//! with zero external crates and zero host network, certificate, secret, or device leakage.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/timeapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dbghelp/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/imm/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/
// Spec: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/hidsdi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/avrt/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/iphlpapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/uxtheme/

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, write_guid_unaligned,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_SUCCESS, S_OK,
};
use crate::d3d12_com::Guid;
use crate::loader_hle::ERROR_MOD_NOT_FOUND;
use al_core::{FlightRecorder, HleCallDisposition};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code set by `godot_batch2` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

const WINMM_DLL: &str = "winmm.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const IMM32_DLL: &str = "imm32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const HID_DLL: &str = "hid.dll";
const AVRT_DLL: &str = "avrt.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const UXTHEME_DLL: &str = "uxtheme.dll";

// ---- WinMM constants ----

/// `MMSYSERR_NOERROR` / `TIMERR_NOERROR` (`0`).
pub const TIMERR_NOERROR: u32 = 0;
/// `MMSYSERR_BADDEVICEID` (`2`).
pub const MMSYSERR_BADDEVICEID: u32 = 2;
/// `MMSYSERR_INVALHANDLE` (`5`).
pub const MMSYSERR_INVALHANDLE: u32 = 5;
/// `MMSYSERR_NODRIVER` (`6`).
pub const MMSYSERR_NODRIVER: u32 = 6;
/// `MMSYSERR_INVALPARAM` (`11`).
pub const MMSYSERR_INVALPARAM: u32 = 11;
/// `TIMERR_STRUCT` (`33`).
pub const TIMERR_STRUCT: u32 = 33;
/// `TIMERR_NOCANDO` (`97`).
pub const TIMERR_NOCANDO: u32 = 97;
/// `JOYERR_PARMS` (`165`).
pub const JOYERR_PARMS: u32 = 165;
/// `JOYERR_UNPLUGGED` (`167`).
pub const JOYERR_UNPLUGGED: u32 = 167;

const WINMM_MIN_PERIOD_MS: u32 = 1;
const WINMM_MAX_PERIOD_MS: u32 = 1_000_000;
const MIDIINCAPSA_MIN_BYTES: u32 = 44;
const JOYINFOEX_SIZE_BYTES: u32 = 52;

// ---- DbgHelp constants ----

const SYMOPT_UNDNAME: u32 = 0x0000_0002;
const SYMOPT_DEFERRED_LOADS: u32 = 0x0000_0004;
const ERROR_BAD_FORMAT: u32 = 11;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_CALL_NOT_IMPLEMENTED: u32 = 120;
const ERROR_NOT_FOUND: u32 = 1168;
const IMAGEHLP_MODULE64_MIN_SIZE: u32 = 584;

// ---- Imm32 constants ----

const DEFAULT_HIMC: usize = 0x494D_0001;
const IMM_ERROR_GENERAL: i32 = -2;

// ---- Crypt32 constants ----

/// `CRYPT_E_NOT_FOUND` (`0x80092004`).
pub const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;
const CERT_STORE_HANDLE_BASE: usize = 0x4352_0001;

const CRYPT_STRING_BASE64HEADER: u32 = 0x0000_0000;
const CRYPT_STRING_BASE64: u32 = 0x0000_0001;
const CRYPT_STRING_BINARY: u32 = 0x0000_0002;
const CRYPT_STRING_BASE64REQUESTHEADER: u32 = 0x0000_0003;
const CRYPT_STRING_HEX: u32 = 0x0000_0004;
const CRYPT_STRING_HEXASCII: u32 = 0x0000_0005;
const CRYPT_STRING_BASE64X509CRLHEADER: u32 = 0x0000_0009;
const CRYPT_STRING_HEXADDR: u32 = 0x0000_000A;
const CRYPT_STRING_HEXASCIIADDR: u32 = 0x0000_000B;
const CRYPT_STRING_NOCRLF: u32 = 0x4000_0000;
const CRYPT_STRING_NOCR: u32 = 0x8000_0000;

// ---- HID constants ----

/// Standard `GUID_DEVINTERFACE_HID` (`{4D1E55B2-F16F-11CF-88CB-001111000030}`).
pub const GUID_DEVINTERFACE_HID: Guid = Guid::new(
    0x4D1E_55B2,
    0xF16F,
    0x11CF,
    [0x88, 0xCB, 0x00, 0x11, 0x11, 0x00, 0x00, 0x30],
);
/// `HIDP_STATUS_INVALID_PREPARSED_DATA` (`0xC0110001`).
pub const HIDP_STATUS_INVALID_PREPARSED_DATA: i32 = 0xC011_0001u32 as i32;

// ---- AVRT constants ----

const AVRT_HANDLE_BASE: usize = 0x4156_0001;
const AVRT_PRIORITY_VERYLOW: i32 = -2;
const AVRT_PRIORITY_CRITICAL: i32 = 2;

// ---- IP Helper constants ----

/// `ERROR_BUFFER_OVERFLOW` (`111`).
pub const ERROR_BUFFER_OVERFLOW: u32 = 111;
/// `ERROR_NO_DATA` (`232`).
pub const ERROR_NO_DATA: u32 = 232;
/// `LOOPBACK_IF_INDEX` (`1`).
pub const SANDBOX_LOOPBACK_IF_INDEX: u32 = 1;

const AF_UNSPEC: u32 = 0;
const AF_INET: u32 = 2;
const AF_INET6: u32 = 23;
const GAA_FLAG_SKIP_UNICAST: u32 = 0x0001;
const IF_TYPE_SOFTWARE_LOOPBACK: u32 = 24;
const IF_OPER_STATUS_UP: u32 = 1;

const IP_ADAPTER_ADDRESSES_LH_SIZE: usize = 448;
const IP_ADAPTER_UNICAST_ADDRESS_LH_SIZE: usize = 64;
const SOCKADDR_IN_SIZE: usize = 16;
const SOCKADDR_IN6_SIZE: usize = 28;

// ---- UxTheme constants ----

const E_HANDLE: i32 = 0x8007_0006u32 as i32;
const THEME_HANDLE_BASE: usize = 0x5448_0001;

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[derive(Debug, Clone)]
struct LoadedSymModule {
    base: u64,
    size: u32,
    image_name: String,
    module_name: String,
}

#[derive(Debug, Clone)]
struct AvrtTaskEntry {
    task_name: String,
    task_index: u32,
    priority: i32,
}

/// Thread-safe state for Win64 `winmm`, `dbghelp`, `imm32`, `crypt32`, `hid`, `avrt`,
/// `iphlpapi`, and `uxtheme` HLE extensions.
#[derive(Debug)]
pub struct GodotBatch2State {
    boot_instant: Instant,
    period_counts: Mutex<BTreeMap<u32, u32>>,
    midi_handles: Mutex<BTreeSet<usize>>,
    sym_options: AtomicU32,
    sym_processes: Mutex<BTreeMap<usize, Vec<LoadedSymModule>>>,
    imm_hwnd_contexts: Mutex<BTreeMap<usize, usize>>,
    imm_comp_windows: Mutex<BTreeMap<usize, [u8; 32]>>,
    imm_cand_windows: Mutex<BTreeMap<usize, [u8; 32]>>,
    cert_stores: Mutex<BTreeMap<usize, String>>,
    next_cert_store: AtomicUsize,
    avrt_tasks: Mutex<BTreeMap<usize, AvrtTaskEntry>>,
    next_avrt_handle: AtomicUsize,
    theme_handles: Mutex<BTreeMap<usize, String>>,
    next_theme_handle: AtomicUsize,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for GodotBatch2State {
    fn default() -> Self {
        Self::new()
    }
}

impl GodotBatch2State {
    /// Creates an isolated, sandboxed state container for the 8 Win64 extension DLLs.
    #[must_use]
    pub fn new() -> Self {
        Self {
            boot_instant: Instant::now(),
            period_counts: Mutex::new(BTreeMap::new()),
            midi_handles: Mutex::new(BTreeSet::new()),
            sym_options: AtomicU32::new(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS),
            sym_processes: Mutex::new(BTreeMap::new()),
            imm_hwnd_contexts: Mutex::new(BTreeMap::new()),
            imm_comp_windows: Mutex::new(BTreeMap::new()),
            imm_cand_windows: Mutex::new(BTreeMap::new()),
            cert_stores: Mutex::new(BTreeMap::new()),
            next_cert_store: AtomicUsize::new(CERT_STORE_HANDLE_BASE),
            avrt_tasks: Mutex::new(BTreeMap::new()),
            next_avrt_handle: AtomicUsize::new(AVRT_HANDLE_BASE),
            theme_handles: Mutex::new(BTreeMap::new()),
            next_theme_handle: AtomicUsize::new(THEME_HANDLE_BASE),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback (PE64 TEB `LastError`).
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped recorder and error hooks when guest execution exits.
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

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        THREAD_LAST_ERROR.with(|c| c.set(code));
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    /// Returns the last Win32 error recorded on this state instance (when no external hook is set).
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn record_call(&self, dll: &str, symbol: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, symbol, disp);
        }
    }

    /// Returns current active timer-period count for a given period in milliseconds.
    #[must_use]
    pub fn active_period_refcount(&self, period_ms: u32) -> u32 {
        self.period_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&period_ms)
            .copied()
            .unwrap_or(0)
    }

    /// Returns the count of open sandboxed certificate stores.
    #[must_use]
    pub fn open_cert_store_count(&self) -> usize {
        self.cert_stores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of active AVRT multimedia thread handles.
    #[must_use]
    pub fn active_avrt_handle_count(&self) -> usize {
        self.avrt_tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the count of open theme handles.
    #[must_use]
    pub fn open_theme_handle_count(&self) -> usize {
        self.theme_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    // ---- 1. winmm.dll ----

    /// `winmm.dll!timeGetTime`: monotonic millisecond timer backed by `Instant`.
    #[must_use]
    pub fn time_get_time(&self) -> u32 {
        self.record_call(WINMM_DLL, "timeGetTime", HleCallDisposition::Handled);
        let elapsed_ms = self.boot_instant.elapsed().as_millis();
        (elapsed_ms as u32).wrapping_add(1)
    }

    /// `winmm.dll!timeBeginPeriod`.
    pub fn time_begin_period(&self, u_period: u32) -> u32 {
        self.record_call(WINMM_DLL, "timeBeginPeriod", HleCallDisposition::Handled);
        if !(WINMM_MIN_PERIOD_MS..=WINMM_MAX_PERIOD_MS).contains(&u_period) {
            return TIMERR_NOCANDO;
        }
        let mut counts = self
            .period_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = counts.entry(u_period).or_insert(0);
        *entry = entry.saturating_add(1);
        TIMERR_NOERROR
    }

    /// `winmm.dll!timeEndPeriod`.
    pub fn time_end_period(&self, u_period: u32) -> u32 {
        self.record_call(WINMM_DLL, "timeEndPeriod", HleCallDisposition::Handled);
        if !(WINMM_MIN_PERIOD_MS..=WINMM_MAX_PERIOD_MS).contains(&u_period) {
            return TIMERR_NOCANDO;
        }
        let mut counts = self
            .period_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match counts.get_mut(&u_period) {
            Some(c) if *c > 1 => {
                *c -= 1;
                TIMERR_NOERROR
            }
            Some(_) => {
                counts.remove(&u_period);
                TIMERR_NOERROR
            }
            None => TIMERR_NOCANDO,
        }
    }

    // ---- 2. dbghelp.dll ----

    /// `dbghelp.dll!SymInitialize`.
    pub fn sym_initialize(&self, h_process: *mut c_void) -> i32 {
        self.record_call(DBGHELP_DLL, "SymInitialize", HleCallDisposition::Handled);
        if h_process.is_null() {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut procs = self
            .sym_processes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        procs.entry(h_process as usize).or_default();
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `dbghelp.dll!SymCleanup`.
    pub fn sym_cleanup(&self, h_process: *mut c_void) -> i32 {
        self.record_call(DBGHELP_DLL, "SymCleanup", HleCallDisposition::Handled);
        if h_process.is_null() {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        let removed = self
            .sym_processes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(h_process as usize));
        if removed.is_some() {
            self.set_last_error(ERROR_SUCCESS);
            1
        } else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }

    /// `dbghelp.dll!SymGetOptions`.
    #[must_use]
    pub fn sym_get_options(&self) -> u32 {
        self.record_call(DBGHELP_DLL, "SymGetOptions", HleCallDisposition::Handled);
        self.sym_options.load(Ordering::Acquire)
    }

    /// `dbghelp.dll!SymSetOptions`.
    pub fn sym_set_options(&self, sym_options: u32) -> u32 {
        self.record_call(DBGHELP_DLL, "SymSetOptions", HleCallDisposition::Handled);
        self.sym_options.store(sym_options, Ordering::Release);
        sym_options
    }

    // ---- 3. imm32.dll ----

    /// `imm32.dll!ImmGetContext`.
    pub fn imm_get_context(&self, hwnd: *mut c_void) -> *mut c_void {
        self.record_call(IMM32_DLL, "ImmGetContext", HleCallDisposition::Stubbed);
        if hwnd.is_null() {
            return std::ptr::null_mut();
        }
        let contexts = self
            .imm_hwnd_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let himc = contexts
            .get(&(hwnd as usize))
            .copied()
            .unwrap_or(DEFAULT_HIMC);
        himc as *mut c_void
    }

    /// `imm32.dll!ImmAssociateContext`.
    pub fn imm_associate_context(&self, hwnd: *mut c_void, himc: *mut c_void) -> *mut c_void {
        self.record_call(
            IMM32_DLL,
            "ImmAssociateContext",
            HleCallDisposition::Stubbed,
        );
        if hwnd.is_null() {
            return std::ptr::null_mut();
        }
        let mut contexts = self
            .imm_hwnd_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = contexts
            .insert(hwnd as usize, himc as usize)
            .unwrap_or(DEFAULT_HIMC);
        prev as *mut c_void
    }

    // ---- 6. avrt.dll ----

    /// `avrt.dll!AvSetMmThreadCharacteristicsW` / `A` shared state helper.
    ///
    /// # Safety
    /// Caller must ensure `task_index`, if non-null, points to a readable/writable `u32`.
    pub unsafe fn av_set_mm_thread_characteristics(
        &self,
        task_name: &str,
        task_index: *mut u32,
        wide: bool,
    ) -> *mut c_void {
        self.record_call(
            AVRT_DLL,
            if wide {
                "AvSetMmThreadCharacteristicsW"
            } else {
                "AvSetMmThreadCharacteristicsA"
            },
            HleCallDisposition::Handled,
        );
        if task_name.is_empty() || !is_valid_guest_ptr(task_index) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        // SAFETY: Caller verified `task_index` is a valid non-null guest pointer.
        let mut idx = unsafe { std::ptr::read_unaligned(task_index) };
        if idx == 0 {
            idx = 1;
            // SAFETY: `task_index` is writable per Windows SDK `AvSetMmThreadCharacteristics` contract.
            unsafe { std::ptr::write_unaligned(task_index, idx) };
        }
        let handle = self.next_avrt_handle.fetch_add(1, Ordering::Relaxed);
        self.avrt_tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                AvrtTaskEntry {
                    task_name: task_name.to_owned(),
                    task_index: idx,
                    priority: 0,
                },
            );
        self.set_last_error(ERROR_SUCCESS);
        handle as *mut c_void
    }

    /// `avrt.dll!AvSetMmThreadPriority`.
    pub fn av_set_mm_thread_priority(&self, avrt_handle: *mut c_void, priority: i32) -> i32 {
        self.record_call(
            AVRT_DLL,
            "AvSetMmThreadPriority",
            HleCallDisposition::Handled,
        );
        if !(AVRT_PRIORITY_VERYLOW..=AVRT_PRIORITY_CRITICAL).contains(&priority) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let mut tasks = self
            .avrt_tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = tasks.get_mut(&(avrt_handle as usize)) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        entry.priority = priority;
        let _ = (entry.task_index, &entry.task_name);
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    /// `avrt.dll!AvRevertMmThreadCharacteristics`.
    pub fn av_revert_mm_thread_characteristics(&self, avrt_handle: *mut c_void) -> i32 {
        self.record_call(
            AVRT_DLL,
            "AvRevertMmThreadCharacteristics",
            HleCallDisposition::Handled,
        );
        let removed = self
            .avrt_tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(avrt_handle as usize));
        if removed.is_some() {
            self.set_last_error(ERROR_SUCCESS);
            1
        } else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

// ---- Win64 ABI Exports: 1. winmm.dll ----

win64_abi_fn!(hle_time_get_time() -> u32 {
    default_os_ext().godot_batch2.time_get_time()
});

win64_abi_fn!(hle_time_begin_period(u_period: u32) -> u32 {
    default_os_ext().godot_batch2.time_begin_period(u_period)
});

win64_abi_fn!(hle_time_end_period(u_period: u32) -> u32 {
    default_os_ext().godot_batch2.time_end_period(u_period)
});

win64_abi_fn!(hle_time_get_dev_caps(ptc: *mut c_void, cbtc: u32) -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "timeGetDevCaps", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(ptc) || (cbtc as usize) < 8 {
        return TIMERR_STRUCT;
    }
    // SAFETY: `ptc` validated non-null/high and `cbtc >= 8` covers `TIMECAPS { wPeriodMin, wPeriodMax }`.
    unsafe {
        std::ptr::write_unaligned(ptc.cast::<u32>(), WINMM_MIN_PERIOD_MS);
        std::ptr::write_unaligned(ptc.cast::<u32>().add(1), WINMM_MAX_PERIOD_MS);
    }
    TIMERR_NOERROR
});

win64_abi_fn!(hle_midi_in_get_num_devs() -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "midiInGetNumDevs", HleCallDisposition::Stubbed);
    0
});

win64_abi_fn!(hle_midi_in_get_dev_caps_a(
    _u_device_id: usize,
    pmic: *mut c_void,
    cbmic: u32,
) -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "midiInGetDevCapsA", HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(pmic) || cbmic < MIDIINCAPSA_MIN_BYTES {
        return MMSYSERR_INVALPARAM;
    }
    MMSYSERR_BADDEVICEID
});

win64_abi_fn!(hle_midi_in_get_error_text_a(
    mmr_error: u32,
    psz_text: *mut u8,
    cch_text: u32,
) -> u32 {
    default_os_ext().godot_batch2.record_call(
        WINMM_DLL,
        "midiInGetErrorTextA",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(psz_text) || cch_text == 0 {
        return MMSYSERR_INVALPARAM;
    }
    let msg = match mmr_error {
        TIMERR_NOERROR => "The specified command was carried out.",
        MMSYSERR_BADDEVICEID => "The specified device identifier is out of range.",
        MMSYSERR_INVALHANDLE => "The specified device handle is invalid.",
        MMSYSERR_NODRIVER => "No driver is installed for the specified device.",
        MMSYSERR_INVALPARAM => "An invalid parameter was passed to a system function.",
        _ => "Unspecified multimedia error.",
    };
    let cap = cch_text as usize;
    let copy_len = msg.len().min(cap - 1);
    // SAFETY: Caller supplies writable `psz_text` buffer of at least `cch_text` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(msg.as_ptr(), psz_text, copy_len);
        std::ptr::write_unaligned(psz_text.add(copy_len), 0);
    }
    TIMERR_NOERROR
});

win64_abi_fn!(hle_midi_in_open(
    phmi: *mut usize,
    _u_device_id: usize,
    _dw_callback: usize,
    _dw_instance: usize,
    _fdw_open: u32,
) -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "midiInOpen", HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(phmi) {
        return MMSYSERR_INVALPARAM;
    }
    // SAFETY: `phmi` validated as a writable `HMIDIIN*` out-pointer.
    unsafe { std::ptr::write_unaligned(phmi, 0) };
    MMSYSERR_BADDEVICEID
});

win64_abi_fn!(hle_midi_in_close(hmi: usize) -> u32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(WINMM_DLL, "midiInClose", HleCallDisposition::Stubbed);
    if hmi == 0 {
        return MMSYSERR_INVALHANDLE;
    }
    if st
        .midi_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hmi)
    {
        TIMERR_NOERROR
    } else {
        MMSYSERR_INVALHANDLE
    }
});

win64_abi_fn!(hle_midi_in_start(hmi: usize) -> u32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(WINMM_DLL, "midiInStart", HleCallDisposition::Stubbed);
    if hmi != 0
        && st
            .midi_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hmi)
    {
        TIMERR_NOERROR
    } else {
        MMSYSERR_INVALHANDLE
    }
});

win64_abi_fn!(hle_midi_in_stop(hmi: usize) -> u32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(WINMM_DLL, "midiInStop", HleCallDisposition::Stubbed);
    if hmi != 0
        && st
            .midi_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hmi)
    {
        TIMERR_NOERROR
    } else {
        MMSYSERR_INVALHANDLE
    }
});

win64_abi_fn!(hle_joy_get_num_devs() -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "joyGetNumDevs", HleCallDisposition::Stubbed);
    0
});

win64_abi_fn!(hle_joy_get_pos(u_joy_id: u32, pji: *mut c_void) -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "joyGetPos", HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(pji) || u_joy_id >= 16 {
        return JOYERR_PARMS;
    }
    JOYERR_UNPLUGGED
});

win64_abi_fn!(hle_joy_get_pos_ex(u_joy_id: u32, pji: *mut c_void) -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "joyGetPosEx", HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(pji) || u_joy_id >= 16 {
        return JOYERR_PARMS;
    }
    // SAFETY: Caller passes `LPJOYINFOEX` whose first `DWORD` field is `dwSize` (`52`).
    let dw_size = unsafe { std::ptr::read_unaligned(pji.cast::<u32>()) };
    if dw_size != JOYINFOEX_SIZE_BYTES {
        return JOYERR_PARMS;
    }
    JOYERR_UNPLUGGED
});

win64_abi_fn!(hle_joy_get_dev_caps_a(u_joy_id: usize, pjc: *mut c_void, cbjc: u32) -> u32 {
    default_os_ext()
        .godot_batch2
        .record_call(WINMM_DLL, "joyGetDevCapsA", HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(pjc) || cbjc == 0 || u_joy_id >= 16 {
        return JOYERR_PARMS;
    }
    MMSYSERR_NODRIVER
});

// ---- Win64 ABI Exports: 2. dbghelp.dll ----

unsafe fn parse_nt_sections(nt_ptr: *const u8) -> Option<(u16, u16, *const u8, *const u8, u32)> {
    if !is_valid_guest_ptr(nt_ptr) {
        return None;
    }
    // SAFETY: Caller checked `nt_ptr` is non-null guest memory.
    let sig = unsafe { std::ptr::read_unaligned(nt_ptr.cast::<u32>()) };
    if sig != 0x0000_4550 {
        return None;
    }
    // SAFETY: `IMAGE_NT_HEADERS` has `NumberOfSections` at `+6` and `SizeOfOptionalHeader` at `+20`.
    let num_sections = unsafe { std::ptr::read_unaligned(nt_ptr.add(6).cast::<u16>()) };
    let size_of_opt = unsafe { std::ptr::read_unaligned(nt_ptr.add(20).cast::<u16>()) };
    if num_sections > 96 || size_of_opt < 96 {
        return None;
    }
    let opt = unsafe { nt_ptr.add(24) };
    let magic = unsafe { std::ptr::read_unaligned(opt.cast::<u16>()) };
    if magic != 0x020B && magic != 0x010B {
        return None;
    }
    let sec_table = unsafe { opt.add(usize::from(size_of_opt)) };
    Some((magic, num_sections, opt, sec_table, u32::from(size_of_opt)))
}

unsafe fn find_section_for_rva(
    sec_table: *const u8,
    num_sections: u16,
    rva: u32,
) -> Option<(*const u8, u32, u32)> {
    for i in 0..usize::from(num_sections) {
        // SAFETY: Section headers are contiguous 40-byte entries starting at `sec_table`.
        let sec = unsafe { sec_table.add(i * 40) };
        let vsize = unsafe { std::ptr::read_unaligned(sec.add(8).cast::<u32>()) };
        let va = unsafe { std::ptr::read_unaligned(sec.add(12).cast::<u32>()) };
        let raw_size = unsafe { std::ptr::read_unaligned(sec.add(16).cast::<u32>()) };
        let raw_ptr = unsafe { std::ptr::read_unaligned(sec.add(20).cast::<u32>()) };
        let span = vsize.max(raw_size);
        if rva >= va && rva < va.saturating_add(span) {
            return Some((sec, va, raw_ptr));
        }
    }
    None
}

unsafe fn image_directory_entry_to_data_impl(
    base: *const c_void,
    mapped_as_image: u8,
    directory_entry: u16,
    size: *mut u32,
    found_header: *mut *const c_void,
) -> *const c_void {
    let st = &default_os_ext().godot_batch2;
    if is_valid_guest_ptr(size) {
        // SAFETY: Validated non-null `size` out-pointer.
        unsafe { std::ptr::write_unaligned(size, 0) };
    }
    if is_valid_guest_ptr(found_header) {
        // SAFETY: Validated non-null `found_header` out-pointer.
        unsafe { std::ptr::write_unaligned(found_header, std::ptr::null()) };
    }
    if !is_valid_guest_ptr(base) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null();
    }
    let base_u8 = base.cast::<u8>();
    // SAFETY: Caller passed a PE base pointer; check DOS header `e_magic` and `e_lfanew`.
    let e_magic = unsafe { std::ptr::read_unaligned(base_u8.cast::<u16>()) };
    if e_magic != 0x5A4D {
        st.set_last_error(ERROR_BAD_FORMAT);
        return std::ptr::null();
    }
    let e_lfanew = unsafe { std::ptr::read_unaligned(base_u8.add(0x3C).cast::<u32>()) };
    if !(0x40..=0x1_0000).contains(&e_lfanew) {
        st.set_last_error(ERROR_BAD_FORMAT);
        return std::ptr::null();
    }
    let nt_ptr = unsafe { base_u8.add(e_lfanew as usize) };
    let Some((magic, num_sections, opt, sec_table, _)) = (unsafe { parse_nt_sections(nt_ptr) })
    else {
        st.set_last_error(ERROR_BAD_FORMAT);
        return std::ptr::null();
    };
    let (num_dirs_off, dirs_off) = if magic == 0x020B {
        (108usize, 112usize)
    } else {
        (92usize, 96usize)
    };
    // SAFETY: Standard PE32/PE32+ optional header fields within validated `size_of_opt >= 96`.
    let size_of_headers = unsafe { std::ptr::read_unaligned(opt.add(60).cast::<u32>()) };
    let num_dirs = unsafe { std::ptr::read_unaligned(opt.add(num_dirs_off).cast::<u32>()) };
    if u32::from(directory_entry) >= num_dirs.min(16) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null();
    }
    let dir_ptr = unsafe { opt.add(dirs_off + usize::from(directory_entry) * 8) };
    let dir_rva = unsafe { std::ptr::read_unaligned(dir_ptr.cast::<u32>()) };
    let dir_size = unsafe { std::ptr::read_unaligned(dir_ptr.add(4).cast::<u32>()) };
    if dir_rva == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return std::ptr::null();
    }
    let sec_match = unsafe { find_section_for_rva(sec_table, num_sections, dir_rva) };
    if is_valid_guest_ptr(found_header) {
        let hdr = sec_match.map_or(std::ptr::null(), |(s, _, _)| s.cast::<c_void>());
        unsafe { std::ptr::write_unaligned(found_header, hdr) };
    }
    if is_valid_guest_ptr(size) {
        unsafe { std::ptr::write_unaligned(size, dir_size) };
    }
    st.set_last_error(ERROR_SUCCESS);
    if mapped_as_image != 0 {
        unsafe { base_u8.add(dir_rva as usize).cast::<c_void>() }
    } else if let Some((_, va, raw_ptr)) = sec_match {
        let file_off = raw_ptr.saturating_add(dir_rva.saturating_sub(va));
        unsafe { base_u8.add(file_off as usize).cast::<c_void>() }
    } else if dir_rva < size_of_headers {
        unsafe { base_u8.add(dir_rva as usize).cast::<c_void>() }
    } else {
        std::ptr::null()
    }
}

win64_abi_fn!(hle_image_directory_entry_to_data(
    base: *const c_void,
    mapped_as_image: u8,
    directory_entry: u16,
    size: *mut u32,
) -> *const c_void {
    default_os_ext().godot_batch2.record_call(
        DBGHELP_DLL,
        "ImageDirectoryEntryToData",
        HleCallDisposition::Handled,
    );
    unsafe {
        image_directory_entry_to_data_impl(
            base,
            mapped_as_image,
            directory_entry,
            size,
            std::ptr::null_mut(),
        )
    }
});

win64_abi_fn!(hle_image_directory_entry_to_data_ex(
    base: *const c_void,
    mapped_as_image: u8,
    directory_entry: u16,
    size: *mut u32,
    found_header: *mut *const c_void,
) -> *const c_void {
    default_os_ext().godot_batch2.record_call(
        DBGHELP_DLL,
        "ImageDirectoryEntryToDataEx",
        HleCallDisposition::Handled,
    );
    unsafe {
        image_directory_entry_to_data_impl(
            base,
            mapped_as_image,
            directory_entry,
            size,
            found_header,
        )
    }
});

win64_abi_fn!(hle_image_rva_to_va(
    nt_headers: *const c_void,
    base: *const c_void,
    rva: u32,
    last_rva_section: *mut *const c_void,
) -> *const c_void {
    let st = &default_os_ext().godot_batch2;
    st.record_call(DBGHELP_DLL, "ImageRvaToVa", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(nt_headers) || !is_valid_guest_ptr(base) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null();
    }
    let Some((_, num_sections, _, sec_table, _)) =
        (unsafe { parse_nt_sections(nt_headers.cast::<u8>()) })
    else {
        st.set_last_error(ERROR_BAD_FORMAT);
        return std::ptr::null();
    };
    let base_u8 = base.cast::<u8>();

    // Check caller's cached section hint first when it points into the section table.
    if is_valid_guest_ptr(last_rva_section) {
        let hint = unsafe { std::ptr::read_unaligned(last_rva_section) }.cast::<u8>();
        let sec_start = sec_table as usize;
        let sec_end = sec_start + usize::from(num_sections) * 40;
        let hint_addr = hint as usize;
        if hint_addr >= sec_start && hint_addr < sec_end && (hint_addr - sec_start) % 40 == 0 {
            let vsize = unsafe { std::ptr::read_unaligned(hint.add(8).cast::<u32>()) };
            let va = unsafe { std::ptr::read_unaligned(hint.add(12).cast::<u32>()) };
            let raw_size = unsafe { std::ptr::read_unaligned(hint.add(16).cast::<u32>()) };
            let raw_ptr = unsafe { std::ptr::read_unaligned(hint.add(20).cast::<u32>()) };
            let span = vsize.max(raw_size);
            if rva >= va && rva < va.saturating_add(span) {
                st.set_last_error(ERROR_SUCCESS);
                let file_off = raw_ptr.saturating_add(rva.saturating_sub(va));
                return unsafe { base_u8.add(file_off as usize).cast::<c_void>() };
            }
        }
    }

    if let Some((sec, va, raw_ptr)) = unsafe { find_section_for_rva(sec_table, num_sections, rva) }
    {
        if is_valid_guest_ptr(last_rva_section) {
            unsafe { std::ptr::write_unaligned(last_rva_section, sec.cast::<c_void>()) };
        }
        st.set_last_error(ERROR_SUCCESS);
        let file_off = raw_ptr.saturating_add(rva.saturating_sub(va));
        return unsafe { base_u8.add(file_off as usize).cast::<c_void>() };
    }
    st.set_last_error(ERROR_SUCCESS);
    std::ptr::null()
});

win64_abi_fn!(hle_sym_initialize(
    h_process: *mut c_void,
    _user_search_path: *const u8,
    _f_invade_process: i32,
) -> i32 {
    default_os_ext().godot_batch2.sym_initialize(h_process)
});

win64_abi_fn!(hle_sym_cleanup(h_process: *mut c_void) -> i32 {
    default_os_ext().godot_batch2.sym_cleanup(h_process)
});

win64_abi_fn!(hle_sym_get_options() -> u32 {
    default_os_ext().godot_batch2.sym_get_options()
});

win64_abi_fn!(hle_sym_set_options(sym_options: u32) -> u32 {
    default_os_ext().godot_batch2.sym_set_options(sym_options)
});

win64_abi_fn!(hle_sym_load_module_64(
    h_process: *mut c_void,
    _h_file: *mut c_void,
    image_name: *const u8,
    module_name: *const u8,
    base_of_dll: u64,
    size_of_dll: u32,
) -> u64 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(DBGHELP_DLL, "SymLoadModule64", HleCallDisposition::Handled);
    if h_process.is_null() || base_of_dll == 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let img = unsafe { read_cstr_bounded(image_name, 255) }.unwrap_or_default();
    let mod_n = unsafe { read_cstr_bounded(module_name, 31) }.unwrap_or_else(|| {
        img.rsplit(['\\', '/'])
            .next()
            .unwrap_or("module")
            .chars()
            .take(31)
            .collect()
    });
    let mut procs = st
        .sym_processes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(mods) = procs.get_mut(&(h_process as usize)) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    mods.retain(|m| m.base != base_of_dll);
    mods.push(LoadedSymModule {
        base: base_of_dll,
        size: size_of_dll.max(1),
        image_name: img,
        module_name: mod_n,
    });
    st.set_last_error(ERROR_SUCCESS);
    base_of_dll
});

fn write_fixed_cstr(dst: *mut u8, cap: usize, text: &str) {
    if cap == 0 {
        return;
    }
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(cap - 1);
    // SAFETY: Caller passes writable `IMAGEHLP_MODULE64` fixed-size `CHAR[cap]` field.
    unsafe {
        std::ptr::write_bytes(dst, 0, cap);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy_len);
    }
}

win64_abi_fn!(hle_sym_get_module_info_64(
    h_process: *mut c_void,
    qw_addr: u64,
    module_info: *mut c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        DBGHELP_DLL,
        "SymGetModuleInfo64",
        HleCallDisposition::Handled,
    );
    if h_process.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(module_info) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let base_u8 = module_info.cast::<u8>();
    // SAFETY: `SizeOfStruct` is the leading `u32` of `IMAGEHLP_MODULE64`.
    let size_of_struct = unsafe { std::ptr::read_unaligned(base_u8.cast::<u32>()) };
    if size_of_struct < IMAGEHLP_MODULE64_MIN_SIZE {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let found = {
        let procs = st
            .sym_processes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(mods) = procs.get(&(h_process as usize)) else {
            st.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        mods.iter()
            .find(|m| qw_addr >= m.base && qw_addr < m.base.saturating_add(u64::from(m.size)))
            .cloned()
    };
    let Some(m) = found else {
        st.set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    };
    // SAFETY: `size_of_struct >= 584` guarantees all standard x64 `IMAGEHLP_MODULE64` fields fit.
    unsafe {
        std::ptr::write_bytes(base_u8.add(4), 0, (size_of_struct as usize) - 4);
        std::ptr::write_unaligned(base_u8.add(8).cast::<u64>(), m.base);
        std::ptr::write_unaligned(base_u8.add(16).cast::<u32>(), m.size);
        write_fixed_cstr(base_u8.add(36), 32, &m.module_name);
        write_fixed_cstr(base_u8.add(68), 256, &m.image_name);
        write_fixed_cstr(base_u8.add(324), 256, &m.image_name);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_sym_from_addr(
    _h_process: *mut c_void,
    _address: u64,
    displacement: *mut u64,
    _symbol: *mut c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(DBGHELP_DLL, "SymFromAddr", HleCallDisposition::Stubbed);
    if is_valid_guest_ptr(displacement) {
        // SAFETY: Validated non-null `PDWORD64` displacement out-pointer.
        unsafe { std::ptr::write_unaligned(displacement, 0) };
    }
    st.set_last_error(ERROR_NOT_FOUND);
    0
});

win64_abi_fn!(hle_sym_get_line_from_addr_64(
    _h_process: *mut c_void,
    _qw_addr: u64,
    pdw_displacement: *mut u32,
    _line: *mut c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        DBGHELP_DLL,
        "SymGetLineFromAddr64",
        HleCallDisposition::Stubbed,
    );
    if is_valid_guest_ptr(pdw_displacement) {
        // SAFETY: Validated non-null `PDWORD` displacement out-pointer.
        unsafe { std::ptr::write_unaligned(pdw_displacement, 0) };
    }
    st.set_last_error(ERROR_NOT_FOUND);
    0
});

win64_abi_fn!(hle_stack_walk_64(
    _machine_type: u32,
    _h_process: *mut c_void,
    _h_thread: *mut c_void,
    _stack_frame: *mut c_void,
    _context_record: *mut c_void,
    _read_memory_routine: *const c_void,
    _function_table_access_routine: *const c_void,
    _get_module_base_routine: *const c_void,
    _translate_address: *const c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(DBGHELP_DLL, "StackWalk64", HleCallDisposition::Stubbed);
    st.set_last_error(ERROR_CALL_NOT_IMPLEMENTED);
    0
});

win64_abi_fn!(hle_mini_dump_write_dump(
    _h_process: *mut c_void,
    _process_id: u32,
    _h_file: *mut c_void,
    _dump_type: u32,
    _exception_param: *const c_void,
    _user_stream_param: *const c_void,
    _callback_param: *const c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(DBGHELP_DLL, "MiniDumpWriteDump", HleCallDisposition::Stubbed);
    st.set_last_error(ERROR_NOT_SUPPORTED);
    0
});

// ---- Win64 ABI Exports: 3. imm32.dll ----

win64_abi_fn!(hle_imm_get_context(hwnd: *mut c_void) -> *mut c_void {
    default_os_ext().godot_batch2.imm_get_context(hwnd)
});

win64_abi_fn!(hle_imm_release_context(hwnd: *mut c_void, himc: *mut c_void) -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(IMM32_DLL, "ImmReleaseContext", HleCallDisposition::Stubbed);
    i32::from(!hwnd.is_null() && !himc.is_null())
});

win64_abi_fn!(hle_imm_associate_context(hwnd: *mut c_void, himc: *mut c_void) -> *mut c_void {
    default_os_ext()
        .godot_batch2
        .imm_associate_context(hwnd, himc)
});

win64_abi_fn!(hle_imm_get_composition_string_w(
    himc: *mut c_void,
    _dw_index: u32,
    _lp_buf: *mut c_void,
    _dw_buf_len: u32,
) -> i32 {
    default_os_ext().godot_batch2.record_call(
        IMM32_DLL,
        "ImmGetCompositionStringW",
        HleCallDisposition::Stubbed,
    );
    if himc.is_null() {
        return IMM_ERROR_GENERAL;
    }
    0
});

win64_abi_fn!(hle_imm_set_composition_window(
    himc: *mut c_void,
    lp_comp_form: *const c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        IMM32_DLL,
        "ImmSetCompositionWindow",
        HleCallDisposition::Stubbed,
    );
    if himc.is_null() || !is_valid_guest_ptr(lp_comp_form) {
        return 0;
    }
    let mut form = [0u8; 32];
    // SAFETY: `COMPOSITIONFORM` is 28 bytes (32 with x64 tail padding); caller passes valid struct ptr.
    unsafe {
        std::ptr::copy_nonoverlapping(lp_comp_form.cast::<u8>(), form.as_mut_ptr(), 28);
    }
    st.imm_comp_windows
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(himc as usize, form);
    1
});

win64_abi_fn!(hle_imm_set_candidate_window(
    himc: *mut c_void,
    lp_candidate: *const c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        IMM32_DLL,
        "ImmSetCandidateWindow",
        HleCallDisposition::Stubbed,
    );
    if himc.is_null() || !is_valid_guest_ptr(lp_candidate) {
        return 0;
    }
    let mut cand = [0u8; 32];
    // SAFETY: `CANDIDATEFORM` is 32 bytes (`dwIndex`, `dwStyle`, `POINT`, `RECT`).
    unsafe {
        std::ptr::copy_nonoverlapping(lp_candidate.cast::<u8>(), cand.as_mut_ptr(), 32);
    }
    st.imm_cand_windows
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(himc as usize, cand);
    1
});

win64_abi_fn!(hle_imm_set_composition_font_a(
    himc: *mut c_void,
    lplf: *const c_void,
) -> i32 {
    default_os_ext().godot_batch2.record_call(
        IMM32_DLL,
        "ImmSetCompositionFontA",
        HleCallDisposition::Stubbed,
    );
    i32::from(!himc.is_null() && is_valid_guest_ptr(lplf))
});

win64_abi_fn!(hle_imm_set_composition_font_w(
    himc: *mut c_void,
    lplf: *const c_void,
) -> i32 {
    default_os_ext().godot_batch2.record_call(
        IMM32_DLL,
        "ImmSetCompositionFontW",
        HleCallDisposition::Stubbed,
    );
    i32::from(!himc.is_null() && is_valid_guest_ptr(lplf))
});

win64_abi_fn!(hle_imm_notify_ime(
    himc: *mut c_void,
    _dw_action: u32,
    _dw_index: u32,
    _dw_value: u32,
) -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(IMM32_DLL, "ImmNotifyIME", HleCallDisposition::Stubbed);
    i32::from(!himc.is_null())
});

// ---- Win64 ABI Exports: 4. crypt32.dll ----

fn open_sandbox_cert_store(st: &GodotBatch2State, store_name: Option<String>) -> *mut c_void {
    let Some(name) = store_name.filter(|s| !s.is_empty()) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let handle = st.next_cert_store.fetch_add(1, Ordering::Relaxed);
    st.cert_stores
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, name);
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
}

win64_abi_fn!(hle_cert_open_system_store_a(
    _h_prov: usize,
    sz_subsystem_protocol: *const u8,
) -> *mut c_void {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        CRYPT32_DLL,
        "CertOpenSystemStoreA",
        HleCallDisposition::Stubbed,
    );
    let name = unsafe { read_cstr_bounded(sz_subsystem_protocol, 256) };
    open_sandbox_cert_store(st, name)
});

win64_abi_fn!(hle_cert_open_system_store_w(
    _h_prov: usize,
    sz_subsystem_protocol: *const u16,
) -> *mut c_void {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        CRYPT32_DLL,
        "CertOpenSystemStoreW",
        HleCallDisposition::Stubbed,
    );
    let name = unsafe { read_wstr_bounded(sz_subsystem_protocol, 256) };
    open_sandbox_cert_store(st, name)
});

win64_abi_fn!(hle_cert_enum_certificates_in_store(
    h_cert_store: *mut c_void,
    _p_prev_cert_context: *const c_void,
) -> *const c_void {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        CRYPT32_DLL,
        "CertEnumCertificatesInStore",
        HleCallDisposition::Stubbed,
    );
    let valid = st
        .cert_stores
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(h_cert_store as usize));
    if !valid {
        st.set_last_error(ERROR_INVALID_HANDLE);
    } else {
        st.set_last_error(CRYPT_E_NOT_FOUND);
    }
    std::ptr::null()
});

win64_abi_fn!(hle_cert_get_certificate_context_property(
    p_cert_context: *const c_void,
    _dw_prop_id: u32,
    _pv_data: *mut c_void,
    pcb_data: *mut u32,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        CRYPT32_DLL,
        "CertGetCertificateContextProperty",
        HleCallDisposition::Stubbed,
    );
    if !is_valid_guest_ptr(p_cert_context) || !is_valid_guest_ptr(pcb_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(CRYPT_E_NOT_FOUND);
    0
});

win64_abi_fn!(hle_cert_close_store(h_cert_store: *mut c_void, _dw_flags: u32) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(CRYPT32_DLL, "CertCloseStore", HleCallDisposition::Stubbed);
    if h_cert_store.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    let removed = st
        .cert_stores
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(h_cert_store as usize));
    if removed.is_some() {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        0
    }
});

win64_abi_fn!(hle_cert_free_certificate_context(_p_cert_context: *const c_void) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        CRYPT32_DLL,
        "CertFreeCertificateContext",
        HleCallDisposition::Stubbed,
    );
    st.set_last_error(ERROR_SUCCESS);
    1
});

win64_abi_fn!(hle_crypt_protect_data(
    _p_data_in: *const c_void,
    _sz_data_descr: *const u16,
    _p_optional_entropy: *const c_void,
    _pv_reserved: *mut c_void,
    _p_prompt_struct: *const c_void,
    _dw_flags: u32,
    p_data_out: *mut c_void,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(CRYPT32_DLL, "CryptProtectData", HleCallDisposition::Stubbed);
    if is_valid_guest_ptr(p_data_out) {
        // SAFETY: Zero `DATA_BLOB` `{ cbData: u32, pbData: *mut u8 }` (16 bytes on x64).
        unsafe { std::ptr::write_bytes(p_data_out.cast::<u8>(), 0, 16) };
    }
    st.set_last_error(ERROR_NOT_SUPPORTED);
    0
});

fn encode_base64_bytes(bytes: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        let v = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TBL[((v >> 18) & 0x3F) as usize] as char);
        out.push(TBL[((v >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TBL[((v >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TBL[(v & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn format_crypt_binary(bytes: &[u8], dw_flags: u32) -> Option<Vec<u8>> {
    let eol = if (dw_flags & CRYPT_STRING_NOCRLF) != 0 {
        ""
    } else if (dw_flags & CRYPT_STRING_NOCR) != 0 {
        "\n"
    } else {
        "\r\n"
    };
    let mode = dw_flags & 0x0FFF_FFFF;
    let mut out = String::new();
    match mode {
        CRYPT_STRING_BASE64HEADER
        | CRYPT_STRING_BASE64
        | CRYPT_STRING_BASE64REQUESTHEADER
        | CRYPT_STRING_BASE64X509CRLHEADER => {
            let b64 = encode_base64_bytes(bytes);
            if mode == CRYPT_STRING_BASE64HEADER {
                out.push_str("-----BEGIN CERTIFICATE-----");
                out.push_str(if eol.is_empty() { "\r\n" } else { eol });
            } else if mode == CRYPT_STRING_BASE64REQUESTHEADER {
                out.push_str("-----BEGIN NEW CERTIFICATE REQUEST-----");
                out.push_str(if eol.is_empty() { "\r\n" } else { eol });
            } else if mode == CRYPT_STRING_BASE64X509CRLHEADER {
                out.push_str("-----BEGIN X509 CRL-----");
                out.push_str(if eol.is_empty() { "\r\n" } else { eol });
            }
            if eol.is_empty() {
                out.push_str(&b64);
            } else {
                for line in b64.as_bytes().chunks(64) {
                    out.push_str(std::str::from_utf8(line).unwrap_or_default());
                    out.push_str(eol);
                }
            }
            if mode == CRYPT_STRING_BASE64HEADER {
                out.push_str("-----END CERTIFICATE-----");
                out.push_str(eol);
            } else if mode == CRYPT_STRING_BASE64REQUESTHEADER {
                out.push_str("-----END NEW CERTIFICATE REQUEST-----");
                out.push_str(eol);
            } else if mode == CRYPT_STRING_BASE64X509CRLHEADER {
                out.push_str("-----END X509 CRL-----");
                out.push_str(eol);
            }
        }
        CRYPT_STRING_BINARY => {
            out.push_str(&String::from_utf8_lossy(bytes));
        }
        CRYPT_STRING_HEX
        | CRYPT_STRING_HEXASCII
        | CRYPT_STRING_HEXADDR
        | CRYPT_STRING_HEXASCIIADDR => {
            use std::fmt::Write;
            for (idx, chunk) in bytes.chunks(16).enumerate() {
                if matches!(mode, CRYPT_STRING_HEXADDR | CRYPT_STRING_HEXASCIIADDR) {
                    let _ = write!(out, "{:04x}  ", idx * 16);
                }
                for (i, b) in chunk.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{b:02x}");
                }
                if matches!(mode, CRYPT_STRING_HEXASCII | CRYPT_STRING_HEXASCIIADDR) {
                    out.push_str("  ");
                    for &b in chunk {
                        let ch = if b.is_ascii_graphic() || b == b' ' {
                            b as char
                        } else {
                            '.'
                        };
                        out.push(ch);
                    }
                }
                out.push_str(eol);
            }
        }
        _ => return None,
    }
    Some(out.into_bytes())
}

win64_abi_fn!(hle_crypt_binary_to_string_a(
    pb_binary: *const u8,
    cb_binary: u32,
    dw_flags: u32,
    psz_string: *mut u8,
    pcch_string: *mut u32,
) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        CRYPT32_DLL,
        "CryptBinaryToStringA",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(pcch_string) || (cb_binary > 0 && !is_valid_guest_ptr(pb_binary)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let slice = if cb_binary == 0 {
        &[]
    } else {
        // SAFETY: `pb_binary` validated non-null and `cb_binary > 0`.
        unsafe { std::slice::from_raw_parts(pb_binary, cb_binary as usize) }
    };
    let Some(formatted) = format_crypt_binary(slice, dw_flags) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let len_no_nul = formatted.len() as u32;
    let len_with_nul = len_no_nul.saturating_add(1);
    if psz_string.is_null() {
        // SAFETY: `pcch_string` validated non-null; returns required length including NUL.
        unsafe { std::ptr::write_unaligned(pcch_string, len_with_nul) };
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_guest_ptr(psz_string) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller provides capacity in `*pcch_string`.
    let cap = unsafe { std::ptr::read_unaligned(pcch_string) };
    if cap < len_with_nul {
        // SAFETY: Report required buffer capacity including NUL.
        unsafe { std::ptr::write_unaligned(pcch_string, len_with_nul) };
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    // SAFETY: `psz_string` has capacity `cap >= formatted.len() + 1`.
    unsafe {
        std::ptr::copy_nonoverlapping(formatted.as_ptr(), psz_string, formatted.len());
        std::ptr::write_unaligned(psz_string.add(formatted.len()), 0);
        std::ptr::write_unaligned(pcch_string, len_no_nul);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- Win64 ABI Exports: 5. hid.dll ----

win64_abi_fn!(hle_hidd_get_hid_guid(hid_guid: *mut Guid) -> () {
    default_os_ext()
        .godot_batch2
        .record_call(HID_DLL, "HidD_GetHidGuid", HleCallDisposition::Handled);
    if is_valid_guest_ptr(hid_guid) {
        // SAFETY: Caller passed a writable 16-byte `LPGUID`.
        unsafe { write_guid_unaligned(hid_guid, GUID_DEVINTERFACE_HID) };
    }
});

win64_abi_fn!(hle_hidd_get_attributes(_hid_device_object: *mut c_void, attributes: *mut c_void) -> u8 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(HID_DLL, "HidD_GetAttributes", HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(attributes) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_hidd_get_preparsed_data(
    _hid_device_object: *mut c_void,
    preparsed_data: *mut *mut c_void,
) -> u8 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        HID_DLL,
        "HidD_GetPreparsedData",
        HleCallDisposition::Stubbed,
    );
    if is_valid_guest_ptr(preparsed_data) {
        // SAFETY: Caller passed writable `PHIDP_PREPARSED_DATA`.
        unsafe { std::ptr::write_unaligned(preparsed_data, std::ptr::null_mut()) };
    }
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
});

win64_abi_fn!(hle_hidd_free_preparsed_data(preparsed_data: *mut c_void) -> u8 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(
        HID_DLL,
        "HidD_FreePreparsedData",
        HleCallDisposition::Stubbed,
    );
    if preparsed_data.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        0
    }
});

fn hidd_string_stub(sym: &str, buffer: *mut c_void, buffer_length: u32) -> u8 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(HID_DLL, sym, HleCallDisposition::Stubbed);
    if !is_valid_guest_ptr(buffer) || buffer_length < 2 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
}

win64_abi_fn!(hle_hidd_get_product_string(
    _hid_device_object: *mut c_void,
    buffer: *mut c_void,
    buffer_length: u32,
) -> u8 {
    hidd_string_stub("HidD_GetProductString", buffer, buffer_length)
});

win64_abi_fn!(hle_hidd_get_manufacturer_string(
    _hid_device_object: *mut c_void,
    buffer: *mut c_void,
    buffer_length: u32,
) -> u8 {
    hidd_string_stub("HidD_GetManufacturerString", buffer, buffer_length)
});

win64_abi_fn!(hle_hidd_get_serial_number_string(
    _hid_device_object: *mut c_void,
    buffer: *mut c_void,
    buffer_length: u32,
) -> u8 {
    hidd_string_stub("HidD_GetSerialNumberString", buffer, buffer_length)
});

win64_abi_fn!(hle_hidd_get_indexed_string(
    _hid_device_object: *mut c_void,
    _string_index: u32,
    buffer: *mut c_void,
    buffer_length: u32,
) -> u8 {
    hidd_string_stub("HidD_GetIndexedString", buffer, buffer_length)
});

fn hidd_io_stub(sym: &str) -> u8 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(HID_DLL, sym, HleCallDisposition::Stubbed);
    st.set_last_error(ERROR_INVALID_HANDLE);
    0
}

win64_abi_fn!(hle_hidd_get_feature(_dev: *mut c_void, _buf: *mut c_void, _len: u32) -> u8 {
    hidd_io_stub("HidD_GetFeature")
});

win64_abi_fn!(hle_hidd_set_feature(_dev: *mut c_void, _buf: *const c_void, _len: u32) -> u8 {
    hidd_io_stub("HidD_SetFeature")
});

win64_abi_fn!(hle_hidd_get_input_report(_dev: *mut c_void, _buf: *mut c_void, _len: u32) -> u8 {
    hidd_io_stub("HidD_GetInputReport")
});

win64_abi_fn!(hle_hidd_set_output_report(_dev: *mut c_void, _buf: *const c_void, _len: u32) -> u8 {
    hidd_io_stub("HidD_SetOutputReport")
});

win64_abi_fn!(hle_hidd_set_num_input_buffers(_dev: *mut c_void, _num_buffers: u32) -> u8 {
    hidd_io_stub("HidD_SetNumInputBuffers")
});

win64_abi_fn!(hle_hidp_get_caps(
    _preparsed_data: *mut c_void,
    capabilities: *mut c_void,
) -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(HID_DLL, "HidP_GetCaps", HleCallDisposition::Stubbed);
    if is_valid_guest_ptr(capabilities) {
        // SAFETY: Zero `HIDP_CAPS` (64 bytes).
        unsafe { std::ptr::write_bytes(capabilities.cast::<u8>(), 0, 64) };
    }
    HIDP_STATUS_INVALID_PREPARSED_DATA
});

win64_abi_fn!(hle_hidp_get_button_caps(
    _report_type: u32,
    _button_caps: *mut c_void,
    _button_caps_len: *mut u16,
    _preparsed_data: *mut c_void,
) -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(HID_DLL, "HidP_GetButtonCaps", HleCallDisposition::Stubbed);
    HIDP_STATUS_INVALID_PREPARSED_DATA
});

win64_abi_fn!(hle_hidp_get_value_caps(
    _report_type: u32,
    _value_caps: *mut c_void,
    _value_caps_len: *mut u16,
    _preparsed_data: *mut c_void,
) -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(HID_DLL, "HidP_GetValueCaps", HleCallDisposition::Stubbed);
    HIDP_STATUS_INVALID_PREPARSED_DATA
});

win64_abi_fn!(hle_hidp_max_data_list_length(
    _report_type: u32,
    _preparsed_data: *mut c_void,
) -> u32 {
    default_os_ext().godot_batch2.record_call(
        HID_DLL,
        "HidP_MaxDataListLength",
        HleCallDisposition::Stubbed,
    );
    0
});

win64_abi_fn!(hle_hidp_get_data(
    _report_type: u32,
    _data_list: *mut c_void,
    _data_length: *mut u32,
    _preparsed_data: *mut c_void,
    _report: *const u8,
    _report_length: u32,
) -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(HID_DLL, "HidP_GetData", HleCallDisposition::Stubbed);
    HIDP_STATUS_INVALID_PREPARSED_DATA
});

// ---- Win64 ABI Exports: 6. avrt.dll ----

win64_abi_fn!(hle_av_set_mm_thread_characteristics_w(
    task_name: *const u16,
    task_index: *mut u32,
) -> *mut c_void {
    let name = unsafe { read_wstr_bounded(task_name, 128) }.unwrap_or_default();
    unsafe {
        default_os_ext()
            .godot_batch2
            .av_set_mm_thread_characteristics(&name, task_index, true)
    }
});

win64_abi_fn!(hle_av_set_mm_thread_characteristics_a(
    task_name: *const u8,
    task_index: *mut u32,
) -> *mut c_void {
    let name = unsafe { read_cstr_bounded(task_name, 128) }.unwrap_or_default();
    unsafe {
        default_os_ext()
            .godot_batch2
            .av_set_mm_thread_characteristics(&name, task_index, false)
    }
});

win64_abi_fn!(hle_av_set_mm_thread_priority(avrt_handle: *mut c_void, priority: i32) -> i32 {
    default_os_ext()
        .godot_batch2
        .av_set_mm_thread_priority(avrt_handle, priority)
});

win64_abi_fn!(hle_av_revert_mm_thread_characteristics(avrt_handle: *mut c_void) -> i32 {
    default_os_ext()
        .godot_batch2
        .av_revert_mm_thread_characteristics(avrt_handle)
});

// ---- Win64 ABI Exports: 7. iphlpapi.dll ----

fn align_up_8(v: usize) -> usize {
    (v + 7) & !7
}

win64_abi_fn!(hle_get_adapters_addresses(
    family: u32,
    flags: u32,
    _reserved: *mut c_void,
    adapter_addresses: *mut c_void,
    size_pointer: *mut u32,
) -> u32 {
    default_os_ext().godot_batch2.record_call(
        IPHLPAPI_DLL,
        "GetAdaptersAddresses",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(size_pointer) {
        return ERROR_INVALID_PARAMETER;
    }
    if family != AF_UNSPEC && family != AF_INET && family != AF_INET6 {
        return ERROR_INVALID_PARAMETER;
    }
    let include_unicast = (flags & GAA_FLAG_SKIP_UNICAST) == 0;
    let want_v4 = include_unicast && (family == AF_UNSPEC || family == AF_INET);
    let want_v6 = include_unicast && (family == AF_UNSPEC || family == AF_INET6);

    const ADAPTER_NAME: &[u8] = b"{00000000-0000-0000-0000-000000000001}\0";
    const FRIENDLY_NAME_STR: &str = "Loopback Pseudo-Interface 1";
    let friendly_units: Vec<u16> = FRIENDLY_NAME_STR
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let friendly_bytes = friendly_units.len() * 2;

    let off_adapter_name = IP_ADAPTER_ADDRESSES_LH_SIZE;
    let off_dns_suffix = align_up_8(off_adapter_name + ADAPTER_NAME.len());
    let off_friendly = align_up_8(off_dns_suffix + 2);
    let mut cursor = align_up_8(off_friendly + friendly_bytes);

    let off_uc_v4 = if want_v4 {
        let p = cursor;
        cursor = align_up_8(p + IP_ADAPTER_UNICAST_ADDRESS_LH_SIZE + SOCKADDR_IN_SIZE);
        Some(p)
    } else {
        None
    };
    let off_uc_v6 = if want_v6 {
        let p = cursor;
        cursor = align_up_8(p + IP_ADAPTER_UNICAST_ADDRESS_LH_SIZE + SOCKADDR_IN6_SIZE);
        Some(p)
    } else {
        None
    };

    let needed = cursor as u32;
    // SAFETY: Caller passed a valid `PULONG SizePointer`.
    let avail = unsafe { std::ptr::read_unaligned(size_pointer) };
    if !is_valid_guest_ptr(adapter_addresses) || avail < needed {
        // SAFETY: Report required byte size for loopback-only `IP_ADAPTER_ADDRESSES_LH`.
        unsafe { std::ptr::write_unaligned(size_pointer, needed) };
        return ERROR_BUFFER_OVERFLOW;
    }

    let base_u8 = adapter_addresses.cast::<u8>();
    let base_addr = base_u8 as usize;
    // SAFETY: Caller's buffer is valid for at least `needed` bytes.
    unsafe {
        std::ptr::write_bytes(base_u8, 0, needed as usize);

        // Strings strictly inside caller's buffer (zero host leakage).
        std::ptr::copy_nonoverlapping(
            ADAPTER_NAME.as_ptr(),
            base_u8.add(off_adapter_name),
            ADAPTER_NAME.len(),
        );
        for (i, &u) in friendly_units.iter().enumerate() {
            std::ptr::write_unaligned(base_u8.add(off_friendly + i * 2).cast::<u16>(), u);
        }

        let first_unicast = off_uc_v4.or(off_uc_v6).map_or(0usize, |o| base_addr + o);

        // Populate `IP_ADAPTER_ADDRESSES_LH` (x64 offsets per `<iptypes.h>`).
        std::ptr::write_unaligned(base_u8.cast::<u32>(), IP_ADAPTER_ADDRESSES_LH_SIZE as u32);
        std::ptr::write_unaligned(base_u8.add(0x04).cast::<u32>(), SANDBOX_LOOPBACK_IF_INDEX);
        std::ptr::write_unaligned(base_u8.add(0x10).cast::<usize>(), base_addr + off_adapter_name);
        std::ptr::write_unaligned(base_u8.add(0x18).cast::<usize>(), first_unicast);
        std::ptr::write_unaligned(base_u8.add(0x38).cast::<usize>(), base_addr + off_dns_suffix);
        std::ptr::write_unaligned(base_u8.add(0x40).cast::<usize>(), base_addr + off_friendly);
        std::ptr::write_unaligned(base_u8.add(0x48).cast::<usize>(), base_addr + off_friendly);
        std::ptr::write_unaligned(base_u8.add(0x60).cast::<u32>(), 0xFFFF_FFFF);
        std::ptr::write_unaligned(base_u8.add(0x64).cast::<u32>(), IF_TYPE_SOFTWARE_LOOPBACK);
        std::ptr::write_unaligned(base_u8.add(0x68).cast::<u32>(), IF_OPER_STATUS_UP);
        std::ptr::write_unaligned(base_u8.add(0x6C).cast::<u32>(), SANDBOX_LOOPBACK_IF_INDEX);

        if let Some(uc_off) = off_uc_v4 {
            let uc_ptr = base_u8.add(uc_off);
            let sa_off = uc_off + IP_ADAPTER_UNICAST_ADDRESS_LH_SIZE;
            let sa_ptr = base_u8.add(sa_off);
            let next_uc = off_uc_v6.map_or(0usize, |o| base_addr + o);

            std::ptr::write_unaligned(uc_ptr.cast::<u32>(), IP_ADAPTER_UNICAST_ADDRESS_LH_SIZE as u32);
            std::ptr::write_unaligned(uc_ptr.add(0x08).cast::<usize>(), next_uc);
            std::ptr::write_unaligned(uc_ptr.add(0x10).cast::<usize>(), base_addr + sa_off);
            std::ptr::write_unaligned(uc_ptr.add(0x18).cast::<i32>(), SOCKADDR_IN_SIZE as i32);
            std::ptr::write_unaligned(uc_ptr.add(0x20).cast::<u32>(), 4); // IpPrefixOriginWellKnown
            std::ptr::write_unaligned(uc_ptr.add(0x24).cast::<u32>(), 4); // IpSuffixOriginWellKnown
            std::ptr::write_unaligned(uc_ptr.add(0x28).cast::<u32>(), 4); // IpDadStatePreferred
            std::ptr::write_unaligned(uc_ptr.add(0x2C).cast::<u32>(), 0xFFFF_FFFF);
            std::ptr::write_unaligned(uc_ptr.add(0x30).cast::<u32>(), 0xFFFF_FFFF);
            std::ptr::write_unaligned(uc_ptr.add(0x34).cast::<u32>(), 0xFFFF_FFFF);
            std::ptr::write_unaligned(uc_ptr.add(0x38), 8u8); // /8 loopback

            // `SOCKADDR_IN` (`127.0.0.1`)
            std::ptr::write_unaligned(sa_ptr.cast::<u16>(), AF_INET as u16);
            std::ptr::copy_nonoverlapping([127u8, 0, 0, 1].as_ptr(), sa_ptr.add(4), 4);
        }

        if let Some(uc_off) = off_uc_v6 {
            let uc_ptr = base_u8.add(uc_off);
            let sa_off = uc_off + IP_ADAPTER_UNICAST_ADDRESS_LH_SIZE;
            let sa_ptr = base_u8.add(sa_off);

            std::ptr::write_unaligned(uc_ptr.cast::<u32>(), IP_ADAPTER_UNICAST_ADDRESS_LH_SIZE as u32);
            std::ptr::write_unaligned(uc_ptr.add(0x10).cast::<usize>(), base_addr + sa_off);
            std::ptr::write_unaligned(uc_ptr.add(0x18).cast::<i32>(), SOCKADDR_IN6_SIZE as i32);
            std::ptr::write_unaligned(uc_ptr.add(0x20).cast::<u32>(), 4);
            std::ptr::write_unaligned(uc_ptr.add(0x24).cast::<u32>(), 4);
            std::ptr::write_unaligned(uc_ptr.add(0x28).cast::<u32>(), 4);
            std::ptr::write_unaligned(uc_ptr.add(0x2C).cast::<u32>(), 0xFFFF_FFFF);
            std::ptr::write_unaligned(uc_ptr.add(0x30).cast::<u32>(), 0xFFFF_FFFF);
            std::ptr::write_unaligned(uc_ptr.add(0x34).cast::<u32>(), 0xFFFF_FFFF);
            std::ptr::write_unaligned(uc_ptr.add(0x38), 128u8); // /128 loopback

            // `SOCKADDR_IN6` (`::1`)
            std::ptr::write_unaligned(sa_ptr.cast::<u16>(), AF_INET6 as u16);
            std::ptr::write_unaligned(sa_ptr.add(23), 1u8);
        }

        std::ptr::write_unaligned(size_pointer, needed);
    }
    ERROR_SUCCESS
});

win64_abi_fn!(hle_get_adapters_info(
    _adapter_info: *mut c_void,
    size_pointer: *mut u32,
) -> u32 {
    default_os_ext().godot_batch2.record_call(
        IPHLPAPI_DLL,
        "GetAdaptersInfo",
        HleCallDisposition::Stubbed,
    );
    if !is_valid_guest_ptr(size_pointer) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Validated non-null `PULONG` out-pointer; zero host network adapters leaked.
    unsafe { std::ptr::write_unaligned(size_pointer, 0) };
    ERROR_NO_DATA
});

win64_abi_fn!(hle_get_best_interface_ex(
    p_dest_addr: *const c_void,
    pdw_best_if_index: *mut u32,
) -> u32 {
    default_os_ext().godot_batch2.record_call(
        IPHLPAPI_DLL,
        "GetBestInterfaceEx",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(p_dest_addr) || !is_valid_guest_ptr(pdw_best_if_index) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Caller passed writable `PDWORD pdwBestIfIndex`.
    unsafe { std::ptr::write_unaligned(pdw_best_if_index, SANDBOX_LOOPBACK_IF_INDEX) };
    ERROR_SUCCESS
});

win64_abi_fn!(hle_get_best_interface(
    _dw_dest_addr: u32,
    pdw_best_if_index: *mut u32,
) -> u32 {
    default_os_ext().godot_batch2.record_call(
        IPHLPAPI_DLL,
        "GetBestInterface",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(pdw_best_if_index) {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: Caller passed writable `PDWORD pdwBestIfIndex`.
    unsafe { std::ptr::write_unaligned(pdw_best_if_index, SANDBOX_LOOPBACK_IF_INDEX) };
    ERROR_SUCCESS
});

// ---- Win64 ABI Exports: 8. uxtheme.dll ----

win64_abi_fn!(hle_set_window_theme(
    hwnd: *mut c_void,
    _psz_sub_app_name: *const u16,
    _psz_sub_id_list: *const u16,
) -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(UXTHEME_DLL, "SetWindowTheme", HleCallDisposition::Stubbed);
    if hwnd.is_null() {
        E_HANDLE
    } else {
        S_OK
    }
});

win64_abi_fn!(hle_should_apps_use_dark_mode() -> u8 {
    default_os_ext().godot_batch2.record_call(
        UXTHEME_DLL,
        "ShouldAppsUseDarkMode",
        HleCallDisposition::Stubbed,
    );
    0
});

win64_abi_fn!(hle_allow_dark_mode_for_window(_hwnd: *mut c_void, _allow: u8) -> u8 {
    default_os_ext().godot_batch2.record_call(
        UXTHEME_DLL,
        "AllowDarkModeForWindow",
        HleCallDisposition::Stubbed,
    );
    0
});

win64_abi_fn!(hle_set_preferred_app_mode(_app_mode: i32) -> i32 {
    default_os_ext().godot_batch2.record_call(
        UXTHEME_DLL,
        "SetPreferredAppMode",
        HleCallDisposition::Stubbed,
    );
    0
});

win64_abi_fn!(hle_refresh_immersive_color_policy_state() -> () {
    default_os_ext().godot_batch2.record_call(
        UXTHEME_DLL,
        "RefreshImmersiveColorPolicyState",
        HleCallDisposition::Stubbed,
    );
});

win64_abi_fn!(hle_flush_menu_themes() -> () {
    default_os_ext().godot_batch2.record_call(
        UXTHEME_DLL,
        "FlushMenuThemes",
        HleCallDisposition::Stubbed,
    );
});

win64_abi_fn!(hle_is_theme_active() -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(UXTHEME_DLL, "IsThemeActive", HleCallDisposition::Stubbed);
    0
});

win64_abi_fn!(hle_is_app_themed() -> i32 {
    default_os_ext()
        .godot_batch2
        .record_call(UXTHEME_DLL, "IsAppThemed", HleCallDisposition::Stubbed);
    0
});

win64_abi_fn!(hle_open_theme_data(_hwnd: *mut c_void, psz_class_list: *const u16) -> *mut c_void {
    let st = &default_os_ext().godot_batch2;
    st.record_call(UXTHEME_DLL, "OpenThemeData", HleCallDisposition::Stubbed);
    let Some(class_name) = (unsafe { read_wstr_bounded(psz_class_list, 128) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    if class_name.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    let handle = st.next_theme_handle.fetch_add(1, Ordering::Relaxed);
    st.theme_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, class_name);
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

win64_abi_fn!(hle_close_theme_data(h_theme: *mut c_void) -> i32 {
    let st = &default_os_ext().godot_batch2;
    st.record_call(UXTHEME_DLL, "CloseThemeData", HleCallDisposition::Stubbed);
    if h_theme.is_null() {
        return S_OK;
    }
    let removed = st
        .theme_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(h_theme as usize));
    if removed.is_some() {
        S_OK
    } else {
        E_HANDLE
    }
});

/// Resolves Win64 ABI export function addresses for the 8 batch-2 DLLs.
pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        // 1. winmm.dll
        (WINMM_DLL, "timeGetTime") => hle_time_get_time as *const () as usize,
        (WINMM_DLL, "timeBeginPeriod") => hle_time_begin_period as *const () as usize,
        (WINMM_DLL, "timeEndPeriod") => hle_time_end_period as *const () as usize,
        (WINMM_DLL, "timeGetDevCaps") => hle_time_get_dev_caps as *const () as usize,
        (WINMM_DLL, "midiInGetNumDevs") => hle_midi_in_get_num_devs as *const () as usize,
        (WINMM_DLL, "midiInGetDevCapsA") => hle_midi_in_get_dev_caps_a as *const () as usize,
        (WINMM_DLL, "midiInGetErrorTextA") => hle_midi_in_get_error_text_a as *const () as usize,
        (WINMM_DLL, "midiInOpen") => hle_midi_in_open as *const () as usize,
        (WINMM_DLL, "midiInClose") => hle_midi_in_close as *const () as usize,
        (WINMM_DLL, "midiInStart") => hle_midi_in_start as *const () as usize,
        (WINMM_DLL, "midiInStop") => hle_midi_in_stop as *const () as usize,
        (WINMM_DLL, "joyGetNumDevs") => hle_joy_get_num_devs as *const () as usize,
        (WINMM_DLL, "joyGetPos") => hle_joy_get_pos as *const () as usize,
        (WINMM_DLL, "joyGetPosEx") => hle_joy_get_pos_ex as *const () as usize,
        (WINMM_DLL, "joyGetDevCapsA") => hle_joy_get_dev_caps_a as *const () as usize,

        // 2. dbghelp.dll
        (DBGHELP_DLL, "ImageDirectoryEntryToData") => {
            hle_image_directory_entry_to_data as *const () as usize
        }
        (DBGHELP_DLL, "ImageDirectoryEntryToDataEx") => {
            hle_image_directory_entry_to_data_ex as *const () as usize
        }
        (DBGHELP_DLL, "ImageRvaToVa") => hle_image_rva_to_va as *const () as usize,
        (DBGHELP_DLL, "SymInitialize") => hle_sym_initialize as *const () as usize,
        (DBGHELP_DLL, "SymCleanup") => hle_sym_cleanup as *const () as usize,
        (DBGHELP_DLL, "SymGetOptions") => hle_sym_get_options as *const () as usize,
        (DBGHELP_DLL, "SymSetOptions") => hle_sym_set_options as *const () as usize,
        (DBGHELP_DLL, "SymLoadModule64") => hle_sym_load_module_64 as *const () as usize,
        (DBGHELP_DLL, "SymGetModuleInfo64") => hle_sym_get_module_info_64 as *const () as usize,
        (DBGHELP_DLL, "SymFromAddr") => hle_sym_from_addr as *const () as usize,
        (DBGHELP_DLL, "SymGetLineFromAddr64") => {
            hle_sym_get_line_from_addr_64 as *const () as usize
        }
        (DBGHELP_DLL, "StackWalk64") => hle_stack_walk_64 as *const () as usize,
        (DBGHELP_DLL, "MiniDumpWriteDump") => hle_mini_dump_write_dump as *const () as usize,

        // 3. imm32.dll
        (IMM32_DLL, "ImmGetContext") => hle_imm_get_context as *const () as usize,
        (IMM32_DLL, "ImmReleaseContext") => hle_imm_release_context as *const () as usize,
        (IMM32_DLL, "ImmAssociateContext") => hle_imm_associate_context as *const () as usize,
        (IMM32_DLL, "ImmGetCompositionStringW") => {
            hle_imm_get_composition_string_w as *const () as usize
        }
        (IMM32_DLL, "ImmSetCompositionWindow") => {
            hle_imm_set_composition_window as *const () as usize
        }
        (IMM32_DLL, "ImmSetCandidateWindow") => hle_imm_set_candidate_window as *const () as usize,
        (IMM32_DLL, "ImmSetCompositionFontA") => {
            hle_imm_set_composition_font_a as *const () as usize
        }
        (IMM32_DLL, "ImmSetCompositionFontW") => {
            hle_imm_set_composition_font_w as *const () as usize
        }
        (IMM32_DLL, "ImmNotifyIME") => hle_imm_notify_ime as *const () as usize,

        // 4. crypt32.dll
        (CRYPT32_DLL, "CertOpenSystemStoreA") => hle_cert_open_system_store_a as *const () as usize,
        (CRYPT32_DLL, "CertOpenSystemStoreW") => hle_cert_open_system_store_w as *const () as usize,
        (CRYPT32_DLL, "CertEnumCertificatesInStore") => {
            hle_cert_enum_certificates_in_store as *const () as usize
        }
        (CRYPT32_DLL, "CertGetCertificateContextProperty") => {
            hle_cert_get_certificate_context_property as *const () as usize
        }
        (CRYPT32_DLL, "CertCloseStore") => hle_cert_close_store as *const () as usize,
        (CRYPT32_DLL, "CertFreeCertificateContext") => {
            hle_cert_free_certificate_context as *const () as usize
        }
        (CRYPT32_DLL, "CryptProtectData") => hle_crypt_protect_data as *const () as usize,
        (CRYPT32_DLL, "CryptBinaryToStringA") => hle_crypt_binary_to_string_a as *const () as usize,

        // 5. hid.dll
        (HID_DLL, "HidD_GetHidGuid") => hle_hidd_get_hid_guid as *const () as usize,
        (HID_DLL, "HidD_GetAttributes") => hle_hidd_get_attributes as *const () as usize,
        (HID_DLL, "HidD_GetPreparsedData") => hle_hidd_get_preparsed_data as *const () as usize,
        (HID_DLL, "HidD_FreePreparsedData") => hle_hidd_free_preparsed_data as *const () as usize,
        (HID_DLL, "HidD_GetProductString") => hle_hidd_get_product_string as *const () as usize,
        (HID_DLL, "HidD_GetManufacturerString") => {
            hle_hidd_get_manufacturer_string as *const () as usize
        }
        (HID_DLL, "HidD_GetSerialNumberString") => {
            hle_hidd_get_serial_number_string as *const () as usize
        }
        (HID_DLL, "HidD_GetIndexedString") => hle_hidd_get_indexed_string as *const () as usize,
        (HID_DLL, "HidD_GetFeature") => hle_hidd_get_feature as *const () as usize,
        (HID_DLL, "HidD_SetFeature") => hle_hidd_set_feature as *const () as usize,
        (HID_DLL, "HidD_GetInputReport") => hle_hidd_get_input_report as *const () as usize,
        (HID_DLL, "HidD_SetOutputReport") => hle_hidd_set_output_report as *const () as usize,
        (HID_DLL, "HidD_SetNumInputBuffers") => {
            hle_hidd_set_num_input_buffers as *const () as usize
        }
        (HID_DLL, "HidP_GetCaps") => hle_hidp_get_caps as *const () as usize,
        (HID_DLL, "HidP_GetButtonCaps") => hle_hidp_get_button_caps as *const () as usize,
        (HID_DLL, "HidP_GetValueCaps") => hle_hidp_get_value_caps as *const () as usize,
        (HID_DLL, "HidP_MaxDataListLength") => hle_hidp_max_data_list_length as *const () as usize,
        (HID_DLL, "HidP_GetData") => hle_hidp_get_data as *const () as usize,

        // 6. avrt.dll
        (AVRT_DLL, "AvSetMmThreadCharacteristicsW") => {
            hle_av_set_mm_thread_characteristics_w as *const () as usize
        }
        (AVRT_DLL, "AvSetMmThreadCharacteristicsA") => {
            hle_av_set_mm_thread_characteristics_a as *const () as usize
        }
        (AVRT_DLL, "AvSetMmThreadPriority") => hle_av_set_mm_thread_priority as *const () as usize,
        (AVRT_DLL, "AvRevertMmThreadCharacteristics") => {
            hle_av_revert_mm_thread_characteristics as *const () as usize
        }

        // 7. iphlpapi.dll
        (IPHLPAPI_DLL, "GetAdaptersAddresses") => hle_get_adapters_addresses as *const () as usize,
        (IPHLPAPI_DLL, "GetAdaptersInfo") => hle_get_adapters_info as *const () as usize,
        (IPHLPAPI_DLL, "GetBestInterfaceEx") => hle_get_best_interface_ex as *const () as usize,
        (IPHLPAPI_DLL, "GetBestInterface") => hle_get_best_interface as *const () as usize,

        // 8. uxtheme.dll
        (UXTHEME_DLL, "SetWindowTheme") => hle_set_window_theme as *const () as usize,
        (UXTHEME_DLL, "ShouldAppsUseDarkMode") => {
            hle_should_apps_use_dark_mode as *const () as usize
        }
        (UXTHEME_DLL, "AllowDarkModeForWindow") => {
            hle_allow_dark_mode_for_window as *const () as usize
        }
        (UXTHEME_DLL, "OpenThemeData") => hle_open_theme_data as *const () as usize,
        (UXTHEME_DLL, "CloseThemeData") => hle_close_theme_data as *const () as usize,
        (UXTHEME_DLL, "SetPreferredAppMode") => hle_set_preferred_app_mode as *const () as usize,
        (UXTHEME_DLL, "RefreshImmersiveColorPolicyState") => {
            hle_refresh_immersive_color_policy_state as *const () as usize
        }
        (UXTHEME_DLL, "FlushMenuThemes") => hle_flush_menu_themes as *const () as usize,
        (UXTHEME_DLL, "IsThemeActive") => hle_is_theme_active as *const () as usize,
        (UXTHEME_DLL, "IsAppThemed") => hle_is_app_themed as *const () as usize,

        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "win64" fn($($t),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "system" fn($($t),*) };
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn godot_batch2_all_81_symbols_classify_and_resolve() {
        let cases: &[(&str, &str, ImportResolution)] = &[
            // 1. winmm.dll (15)
            ("winmm.dll", "timeGetTime", ImportResolution::HleImplemented),
            (
                "winmm.dll",
                "timeBeginPeriod",
                ImportResolution::HleImplemented,
            ),
            (
                "winmm.dll",
                "timeEndPeriod",
                ImportResolution::HleImplemented,
            ),
            (
                "winmm.dll",
                "timeGetDevCaps",
                ImportResolution::HleImplemented,
            ),
            (
                "winmm.dll",
                "midiInGetNumDevs",
                ImportResolution::HleStubbed,
            ),
            (
                "winmm.dll",
                "midiInGetDevCapsA",
                ImportResolution::HleStubbed,
            ),
            (
                "winmm.dll",
                "midiInGetErrorTextA",
                ImportResolution::HleImplemented,
            ),
            ("winmm.dll", "midiInOpen", ImportResolution::HleStubbed),
            ("winmm.dll", "midiInClose", ImportResolution::HleStubbed),
            ("winmm.dll", "midiInStart", ImportResolution::HleStubbed),
            ("winmm.dll", "midiInStop", ImportResolution::HleStubbed),
            ("winmm.dll", "joyGetNumDevs", ImportResolution::HleStubbed),
            ("winmm.dll", "joyGetPos", ImportResolution::HleStubbed),
            ("winmm.dll", "joyGetPosEx", ImportResolution::HleStubbed),
            ("winmm.dll", "joyGetDevCapsA", ImportResolution::HleStubbed),
            // 2. dbghelp.dll (13)
            (
                "dbghelp.dll",
                "ImageDirectoryEntryToData",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "ImageDirectoryEntryToDataEx",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "ImageRvaToVa",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "SymInitialize",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "SymCleanup",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "SymGetOptions",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "SymSetOptions",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "SymLoadModule64",
                ImportResolution::HleImplemented,
            ),
            (
                "dbghelp.dll",
                "SymGetModuleInfo64",
                ImportResolution::HleImplemented,
            ),
            ("dbghelp.dll", "SymFromAddr", ImportResolution::HleStubbed),
            (
                "dbghelp.dll",
                "SymGetLineFromAddr64",
                ImportResolution::HleStubbed,
            ),
            ("dbghelp.dll", "StackWalk64", ImportResolution::HleStubbed),
            (
                "dbghelp.dll",
                "MiniDumpWriteDump",
                ImportResolution::HleStubbed,
            ),
            // 3. imm32.dll (9)
            ("imm32.dll", "ImmGetContext", ImportResolution::HleStubbed),
            (
                "imm32.dll",
                "ImmReleaseContext",
                ImportResolution::HleStubbed,
            ),
            (
                "imm32.dll",
                "ImmAssociateContext",
                ImportResolution::HleStubbed,
            ),
            (
                "imm32.dll",
                "ImmGetCompositionStringW",
                ImportResolution::HleStubbed,
            ),
            (
                "imm32.dll",
                "ImmSetCompositionWindow",
                ImportResolution::HleStubbed,
            ),
            (
                "imm32.dll",
                "ImmSetCandidateWindow",
                ImportResolution::HleStubbed,
            ),
            (
                "imm32.dll",
                "ImmSetCompositionFontA",
                ImportResolution::HleStubbed,
            ),
            (
                "imm32.dll",
                "ImmSetCompositionFontW",
                ImportResolution::HleStubbed,
            ),
            ("imm32.dll", "ImmNotifyIME", ImportResolution::HleStubbed),
            // 4. crypt32.dll (8)
            (
                "crypt32.dll",
                "CertOpenSystemStoreA",
                ImportResolution::HleStubbed,
            ),
            (
                "crypt32.dll",
                "CertOpenSystemStoreW",
                ImportResolution::HleStubbed,
            ),
            (
                "crypt32.dll",
                "CertEnumCertificatesInStore",
                ImportResolution::HleStubbed,
            ),
            (
                "crypt32.dll",
                "CertGetCertificateContextProperty",
                ImportResolution::HleStubbed,
            ),
            (
                "crypt32.dll",
                "CertCloseStore",
                ImportResolution::HleStubbed,
            ),
            (
                "crypt32.dll",
                "CertFreeCertificateContext",
                ImportResolution::HleStubbed,
            ),
            (
                "crypt32.dll",
                "CryptProtectData",
                ImportResolution::HleStubbed,
            ),
            (
                "crypt32.dll",
                "CryptBinaryToStringA",
                ImportResolution::HleImplemented,
            ),
            // 5. hid.dll (18)
            (
                "hid.dll",
                "HidD_GetHidGuid",
                ImportResolution::HleImplemented,
            ),
            (
                "hid.dll",
                "HidD_GetAttributes",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_GetPreparsedData",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_FreePreparsedData",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_GetProductString",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_GetManufacturerString",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_GetSerialNumberString",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_GetIndexedString",
                ImportResolution::HleStubbed,
            ),
            ("hid.dll", "HidD_GetFeature", ImportResolution::HleStubbed),
            ("hid.dll", "HidD_SetFeature", ImportResolution::HleStubbed),
            (
                "hid.dll",
                "HidD_GetInputReport",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_SetOutputReport",
                ImportResolution::HleStubbed,
            ),
            (
                "hid.dll",
                "HidD_SetNumInputBuffers",
                ImportResolution::HleStubbed,
            ),
            ("hid.dll", "HidP_GetCaps", ImportResolution::HleStubbed),
            (
                "hid.dll",
                "HidP_GetButtonCaps",
                ImportResolution::HleStubbed,
            ),
            ("hid.dll", "HidP_GetValueCaps", ImportResolution::HleStubbed),
            (
                "hid.dll",
                "HidP_MaxDataListLength",
                ImportResolution::HleStubbed,
            ),
            ("hid.dll", "HidP_GetData", ImportResolution::HleStubbed),
            // 6. avrt.dll (4)
            (
                "avrt.dll",
                "AvSetMmThreadCharacteristicsW",
                ImportResolution::HleImplemented,
            ),
            (
                "avrt.dll",
                "AvSetMmThreadCharacteristicsA",
                ImportResolution::HleImplemented,
            ),
            (
                "avrt.dll",
                "AvSetMmThreadPriority",
                ImportResolution::HleImplemented,
            ),
            (
                "avrt.dll",
                "AvRevertMmThreadCharacteristics",
                ImportResolution::HleImplemented,
            ),
            // 7. iphlpapi.dll (4)
            (
                "iphlpapi.dll",
                "GetAdaptersAddresses",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "GetAdaptersInfo",
                ImportResolution::HleStubbed,
            ),
            (
                "iphlpapi.dll",
                "GetBestInterfaceEx",
                ImportResolution::HleImplemented,
            ),
            (
                "iphlpapi.dll",
                "GetBestInterface",
                ImportResolution::HleImplemented,
            ),
            // 8. uxtheme.dll (10)
            (
                "uxtheme.dll",
                "SetWindowTheme",
                ImportResolution::HleStubbed,
            ),
            (
                "uxtheme.dll",
                "ShouldAppsUseDarkMode",
                ImportResolution::HleStubbed,
            ),
            (
                "uxtheme.dll",
                "AllowDarkModeForWindow",
                ImportResolution::HleStubbed,
            ),
            ("uxtheme.dll", "OpenThemeData", ImportResolution::HleStubbed),
            (
                "uxtheme.dll",
                "CloseThemeData",
                ImportResolution::HleStubbed,
            ),
            (
                "uxtheme.dll",
                "SetPreferredAppMode",
                ImportResolution::HleStubbed,
            ),
            (
                "uxtheme.dll",
                "RefreshImmersiveColorPolicyState",
                ImportResolution::HleStubbed,
            ),
            (
                "uxtheme.dll",
                "FlushMenuThemes",
                ImportResolution::HleStubbed,
            ),
            ("uxtheme.dll", "IsThemeActive", ImportResolution::HleStubbed),
            ("uxtheme.dll", "IsAppThemed", ImportResolution::HleStubbed),
        ];
        assert_eq!(cases.len(), 81);
        for &(dll, sym, expected) in cases {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                expected,
                "{dll}!{sym} classification mismatch"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "{dll}!{sym} missing export"
            );
        }
        // Check uxtheme dark-mode ordinal lookups used dynamically by Win32 UI frameworks.
        for ord in [104u16, 132, 133, 135, 136] {
            assert_eq!(
                classify_import("uxtheme.dll", &ImportSymbol::ByOrdinal(ord)),
                ImportResolution::HleStubbed
            );
        }
    }

    #[test]
    fn godot_batch2_winmm_monotonic_timer_period_midi_and_joy() {
        let time_get_time: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("winmm.dll", "timeGetTime").unwrap() as usize)
        };
        let time_begin: abi_fn!(fn(u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "timeBeginPeriod").unwrap() as usize,
            )
        };
        let time_end: abi_fn!(fn(u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "timeEndPeriod").unwrap() as usize,
            )
        };
        let time_caps: abi_fn!(fn(*mut u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "timeGetDevCaps").unwrap() as usize,
            )
        };
        let midi_num: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "midiInGetNumDevs").unwrap() as usize,
            )
        };
        let midi_err: abi_fn!(fn(u32, *mut u8, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "midiInGetErrorTextA").unwrap() as usize,
            )
        };
        let midi_open: abi_fn!(fn(*mut usize, usize, usize, usize, u32) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("winmm.dll", "midiInOpen").unwrap() as usize)
        };
        let joy_pos_ex: abi_fn!(fn(u32, *mut u32) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("winmm.dll", "joyGetPosEx").unwrap() as usize)
        };

        let t0 = unsafe { time_get_time() };
        assert!(t0 >= 1);
        std::thread::sleep(std::time::Duration::from_millis(12));
        let t1 = unsafe { time_get_time() };
        assert!(t1 >= t0);
        assert!(t1.wrapping_sub(t0) >= 5);

        let mut caps = [0u32; 2];
        unsafe {
            assert_eq!(time_caps(caps.as_mut_ptr(), 8), TIMERR_NOERROR);
            assert_eq!(caps[0], 1);
            assert_eq!(caps[1], 1_000_000);
            assert_eq!(time_caps(caps.as_mut_ptr(), 4), TIMERR_STRUCT);

            assert_eq!(time_begin(0), TIMERR_NOCANDO);
            assert_eq!(time_begin(1), TIMERR_NOERROR);
            assert_eq!(time_begin(1), TIMERR_NOERROR);
            assert_eq!(time_end(1), TIMERR_NOERROR);
            assert_eq!(time_end(1), TIMERR_NOERROR);
            assert_eq!(time_end(1), TIMERR_NOCANDO);

            assert_eq!(midi_num(), 0);
            let mut hmi = 0x1234usize;
            assert_eq!(midi_open(&mut hmi, 0, 0, 0, 0), MMSYSERR_BADDEVICEID);
            assert_eq!(hmi, 0);

            let mut msg = [0u8; 64];
            assert_eq!(midi_err(MMSYSERR_BADDEVICEID, msg.as_mut_ptr(), 64), 0);
            let nul = msg.iter().position(|&b| b == 0).unwrap();
            assert!(!msg[..nul].is_empty());

            let mut joy_buf = [0u32; 13];
            joy_buf[0] = 52;
            assert_eq!(joy_pos_ex(0, joy_buf.as_mut_ptr()), JOYERR_UNPLUGGED);
            joy_buf[0] = 16;
            assert_eq!(joy_pos_ex(0, joy_buf.as_mut_ptr()), JOYERR_PARMS);
        }
    }

    #[test]
    fn godot_batch2_dbghelp_pe_helpers_and_symbol_stubs() {
        let sym_init: abi_fn!(fn(*mut c_void, *const u8, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymInitialize").unwrap() as usize,
            )
        };
        let sym_cleanup: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymCleanup").unwrap() as usize
            )
        };
        let sym_set_opts: abi_fn!(fn(u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymSetOptions").unwrap() as usize,
            )
        };
        let sym_get_opts: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymGetOptions").unwrap() as usize,
            )
        };
        let sym_load: abi_fn!(fn(*mut c_void, *mut c_void, *const u8, *const u8, u64, u32) -> u64) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymLoadModule64").unwrap() as usize,
            )
        };
        let sym_mod_info: abi_fn!(fn(*mut c_void, u64, *mut u8) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymGetModuleInfo64").unwrap() as usize,
            )
        };
        let sym_from_addr: abi_fn!(fn(*mut c_void, u64, *mut u64, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymFromAddr").unwrap() as usize,
            )
        };
        let sym_line: abi_fn!(fn(*mut c_void, u64, *mut u32, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "SymGetLineFromAddr64").unwrap() as usize,
            )
        };
        let stack_walk: abi_fn!(
            fn(
                u32,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *const c_void,
                *const c_void,
                *const c_void,
                *const c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "StackWalk64").unwrap() as usize,
            )
        };
        let minidump: abi_fn!(
            fn(
                *mut c_void,
                u32,
                *mut c_void,
                u32,
                *const c_void,
                *const c_void,
                *const c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "MiniDumpWriteDump").unwrap() as usize,
            )
        };
        let img_dir_ex: abi_fn!(
            fn(*const c_void, u8, u16, *mut u32, *mut *const c_void) -> *const c_void
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "ImageDirectoryEntryToDataEx").unwrap()
                    as usize,
            )
        };
        let img_rva: abi_fn!(
            fn(*const c_void, *const c_void, u32, *mut *const c_void) -> *const c_void
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "ImageRvaToVa").unwrap() as usize,
            )
        };

        // Construct minimal synthetic PE32+ image in a byte buffer (file-mapped layout).
        let mut pe = vec![0u8; 0x600];
        pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes()); // e_lfanew = 0x80
        let nt = 0x80usize;
        pe[nt..nt + 4].copy_from_slice(&0x0000_4550u32.to_le_bytes()); // PE\0\0
        pe[nt + 6..nt + 8].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
        pe[nt + 20..nt + 22].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
        let opt = nt + 24;
        pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
        pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
                                                                        // DataDirectory[6] (Debug) -> RVA 0x1040, Size 28
        let dd6 = opt + 112 + 6 * 8;
        pe[dd6..dd6 + 4].copy_from_slice(&0x1040u32.to_le_bytes());
        pe[dd6 + 4..dd6 + 8].copy_from_slice(&28u32.to_le_bytes());
        // Section[0]: VirtualSize=0x200, VirtualAddress=0x1000, RawSize=0x200, RawPtr=0x200
        let sec0 = opt + 240;
        pe[sec0..sec0 + 6].copy_from_slice(b".rdata");
        pe[sec0 + 8..sec0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec0 + 16..sec0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
        pe[0x240..0x244].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());

        unsafe {
            let mut dir_sz = 0u32;
            let mut found_sec: *const c_void = std::ptr::null();
            let dir_ptr = img_dir_ex(
                pe.as_ptr().cast::<c_void>(),
                0,
                6,
                &mut dir_sz,
                &mut found_sec,
            );
            assert_eq!(dir_sz, 28);
            assert_eq!(dir_ptr as usize, pe.as_ptr().add(0x240) as usize);
            assert_eq!(found_sec as usize, pe.as_ptr().add(sec0) as usize);
            assert_eq!(std::ptr::read_unaligned(dir_ptr.cast::<u32>()), 0xCAFE_BABE);

            let mut last_sec: *const c_void = std::ptr::null();
            let va_ptr = img_rva(
                pe.as_ptr().add(nt).cast::<c_void>(),
                pe.as_ptr().cast::<c_void>(),
                0x1040,
                &mut last_sec,
            );
            assert_eq!(va_ptr as usize, pe.as_ptr().add(0x240) as usize);
            assert_eq!(last_sec as usize, pe.as_ptr().add(sec0) as usize);

            let h_proc = 0x1000usize as *mut c_void;
            assert_eq!(sym_init(h_proc, std::ptr::null(), 0), 1);
            assert_eq!(sym_set_opts(0x12), 0x12);
            assert_eq!(sym_get_opts(), 0x12);
            assert_eq!(
                sym_load(
                    h_proc,
                    std::ptr::null_mut(),
                    c"C:\\app\\mod.dll".as_ptr().cast::<u8>(),
                    c"mod".as_ptr().cast::<u8>(),
                    0x7FF0_0000,
                    0x2000,
                ),
                0x7FF0_0000
            );
            let mut mod_info = vec![0u8; 584];
            mod_info[0..4].copy_from_slice(&584u32.to_le_bytes());
            assert_eq!(sym_mod_info(h_proc, 0x7FF0_0500, mod_info.as_mut_ptr()), 1);
            assert_eq!(
                u64::from_le_bytes(mod_info[8..16].try_into().unwrap()),
                0x7FF0_0000
            );
            let mut disp64 = 99u64;
            let mut disp32 = 99u32;
            assert_eq!(
                sym_from_addr(h_proc, 0x7FF0_0500, &mut disp64, std::ptr::null_mut()),
                0
            );
            assert_eq!(disp64, 0);
            assert_eq!(
                sym_line(h_proc, 0x7FF0_0500, &mut disp32, std::ptr::null_mut()),
                0
            );
            assert_eq!(disp32, 0);
            assert_eq!(
                stack_walk(
                    0x8664,
                    h_proc,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                ),
                0
            );
            assert_eq!(
                minidump(
                    h_proc,
                    1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                ),
                0
            );
            assert_eq!(sym_cleanup(h_proc), 1);
        }
    }

    #[test]
    fn godot_batch2_imm32_ime_and_uxtheme_light_mode() {
        let imm_get: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmGetContext").unwrap() as usize,
            )
        };
        let imm_assoc: abi_fn!(fn(*mut c_void, *mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmAssociateContext").unwrap() as usize,
            )
        };
        let imm_rel: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmReleaseContext").unwrap() as usize,
            )
        };
        let imm_comp_str: abi_fn!(fn(*mut c_void, u32, *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmGetCompositionStringW").unwrap() as usize,
            )
        };
        let imm_comp_win: abi_fn!(fn(*mut c_void, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmSetCompositionWindow").unwrap() as usize,
            )
        };
        let imm_cand_win: abi_fn!(fn(*mut c_void, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmSetCandidateWindow").unwrap() as usize,
            )
        };
        let imm_notify: abi_fn!(fn(*mut c_void, u32, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmNotifyIME").unwrap() as usize
            )
        };

        let hwnd = 0x1100_2200usize as *mut c_void;
        unsafe {
            assert!(imm_get(std::ptr::null_mut()).is_null());
            let himc = imm_get(hwnd);
            assert!(!himc.is_null());
            let comp = [0u8; 32];
            assert_eq!(imm_comp_win(himc, comp.as_ptr().cast::<c_void>()), 1);
            assert_eq!(imm_cand_win(himc, comp.as_ptr().cast::<c_void>()), 1);
            assert_eq!(imm_comp_str(himc, 8, std::ptr::null_mut(), 0), 0);
            assert_eq!(imm_notify(himc, 0x0015, 0, 0), 1);
            assert_eq!(imm_rel(hwnd, himc), 1);
            let prev = imm_assoc(hwnd, std::ptr::null_mut());
            assert_eq!(prev, himc);
            assert!(imm_get(hwnd).is_null());
            assert_eq!(imm_assoc(hwnd, himc), std::ptr::null_mut());
        }

        let set_theme: abi_fn!(fn(*mut c_void, *const u16, *const u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "SetWindowTheme").unwrap() as usize,
            )
        };
        let dark_mode: abi_fn!(fn() -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "ShouldAppsUseDarkMode").unwrap() as usize,
            )
        };
        let allow_dark: abi_fn!(fn(*mut c_void, u8) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "AllowDarkModeForWindow").unwrap() as usize,
            )
        };
        let open_theme: abi_fn!(fn(*mut c_void, *const u16) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "OpenThemeData").unwrap() as usize,
            )
        };
        let close_theme: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "CloseThemeData").unwrap() as usize,
            )
        };

        let cls = wide_z("Button");
        unsafe {
            assert_eq!(set_theme(hwnd, std::ptr::null(), std::ptr::null()), S_OK);
            assert_eq!(
                set_theme(std::ptr::null_mut(), std::ptr::null(), std::ptr::null()),
                E_HANDLE
            );
            assert_eq!(dark_mode(), 0);
            assert_eq!(allow_dark(hwnd, 1), 0);
            let h_theme = open_theme(hwnd, cls.as_ptr());
            assert!(!h_theme.is_null());
            assert_eq!(close_theme(h_theme), S_OK);
            assert_eq!(close_theme(h_theme), E_HANDLE);
            assert_eq!(close_theme(std::ptr::null_mut()), S_OK);
        }
    }

    #[test]
    fn godot_batch2_crypt32_sandbox_safety_and_base64() {
        let cert_open_w: abi_fn!(fn(usize, *const u16) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertOpenSystemStoreW").unwrap() as usize,
            )
        };
        let cert_enum: abi_fn!(fn(*mut c_void, *const c_void) -> *const c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertEnumCertificatesInStore").unwrap()
                    as usize,
            )
        };
        let cert_close: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertCloseStore").unwrap() as usize,
            )
        };
        let cert_free: abi_fn!(fn(*const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertFreeCertificateContext").unwrap()
                    as usize,
            )
        };
        let crypt_protect: abi_fn!(
            fn(
                *const c_void,
                *const u16,
                *const c_void,
                *mut c_void,
                *const c_void,
                u32,
                *mut c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptProtectData").unwrap() as usize,
            )
        };
        let crypt_b64: abi_fn!(fn(*const u8, u32, u32, *mut u8, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CryptBinaryToStringA").unwrap() as usize,
            )
        };

        let root_w = wide_z("ROOT");
        unsafe {
            let h_store = cert_open_w(0, root_w.as_ptr());
            assert!(!h_store.is_null());
            // Sandboxed empty store must NEVER yield host OS certificates.
            assert!(cert_enum(h_store, std::ptr::null()).is_null());
            assert_eq!(thread_last_error(), CRYPT_E_NOT_FOUND);
            assert_eq!(cert_free(std::ptr::null()), 1);
            assert_eq!(cert_close(h_store, 0), 1);

            let mut data_out = [0xAAu8; 16];
            assert_eq!(
                crypt_protect(
                    b"secret".as_ptr().cast::<c_void>(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    data_out.as_mut_ptr().cast::<c_void>(),
                ),
                0
            );
            assert_eq!(data_out, [0u8; 16]);
            assert_eq!(thread_last_error(), ERROR_NOT_SUPPORTED);

            let payload = b"Man";
            let mut needed = 0u32;
            assert_eq!(
                crypt_b64(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                    std::ptr::null_mut(),
                    &mut needed,
                ),
                1
            );
            assert_eq!(needed, 5);
            let mut out = vec![0u8; needed as usize];
            let mut cap = needed;
            assert_eq!(
                crypt_b64(
                    payload.as_ptr(),
                    payload.len() as u32,
                    CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF,
                    out.as_mut_ptr(),
                    &mut cap,
                ),
                1
            );
            assert_eq!(cap, 4);
            assert_eq!(&out[..4], b"TWFu");
        }
    }

    #[test]
    fn godot_batch2_hid_avrt_and_iphlpapi_loopback_no_leak() {
        let hid_guid: abi_fn!(fn(*mut Guid)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("hid.dll", "HidD_GetHidGuid").unwrap() as usize,
            )
        };
        let hid_preparsed: abi_fn!(fn(*mut c_void, *mut *mut c_void) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("hid.dll", "HidD_GetPreparsedData").unwrap() as usize,
            )
        };
        let hid_caps: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("hid.dll", "HidP_GetCaps").unwrap() as usize)
        };

        let mut g = Guid::new(0, 0, 0, [0; 8]);
        let mut pp = 0xDEADusize as *mut c_void;
        unsafe {
            hid_guid(&mut g);
            assert_eq!(g, GUID_DEVINTERFACE_HID);
            assert_eq!(hid_preparsed(0x1234usize as *mut c_void, &mut pp), 0);
            assert!(pp.is_null());
            assert_eq!(
                hid_caps(std::ptr::null_mut(), std::ptr::null_mut()),
                HIDP_STATUS_INVALID_PREPARSED_DATA
            );
        }

        let av_set: abi_fn!(fn(*const u16, *mut u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("avrt.dll", "AvSetMmThreadCharacteristicsW").unwrap()
                    as usize,
            )
        };
        let av_prio: abi_fn!(fn(*mut c_void, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("avrt.dll", "AvSetMmThreadPriority").unwrap() as usize,
            )
        };
        let av_revert: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("avrt.dll", "AvRevertMmThreadCharacteristics").unwrap()
                    as usize,
            )
        };

        let task = wide_z("Audio");
        let mut task_idx = 0u32;
        unsafe {
            let h_av = av_set(task.as_ptr(), &mut task_idx);
            assert!(!h_av.is_null());
            assert_ne!(task_idx, 0);
            assert_eq!(av_prio(h_av, 2), 1);
            assert_eq!(av_prio(h_av, 99), 0);
            assert_eq!(av_revert(h_av), 1);
            assert_eq!(av_revert(h_av), 0);
        }

        let get_adapters: abi_fn!(fn(u32, u32, *mut c_void, *mut c_void, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("iphlpapi.dll", "GetAdaptersAddresses").unwrap() as usize,
            )
        };
        let get_adapters_info: abi_fn!(fn(*mut c_void, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("iphlpapi.dll", "GetAdaptersInfo").unwrap() as usize,
            )
        };
        let get_best_if: abi_fn!(fn(u32, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("iphlpapi.dll", "GetBestInterface").unwrap() as usize,
            )
        };
        let get_best_if_ex: abi_fn!(fn(*const c_void, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("iphlpapi.dll", "GetBestInterfaceEx").unwrap() as usize,
            )
        };

        unsafe {
            let mut size = 0u32;
            assert_eq!(
                get_adapters(
                    AF_INET,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut size,
                ),
                ERROR_BUFFER_OVERFLOW
            );
            assert!(size as usize >= IP_ADAPTER_ADDRESSES_LH_SIZE);
            let mut buf = vec![0u8; size as usize];
            assert_eq!(
                get_adapters(
                    AF_INET,
                    0,
                    std::ptr::null_mut(),
                    buf.as_mut_ptr().cast::<c_void>(),
                    &mut size,
                ),
                ERROR_SUCCESS
            );
            // Verify single loopback adapter (`Next == NULL`, `IfType == 24`, `127.0.0.1`, zero MAC).
            assert_eq!(usize::from_le_bytes(buf[0x08..0x10].try_into().unwrap()), 0);
            assert_eq!(
                u32::from_le_bytes(buf[0x64..0x68].try_into().unwrap()),
                IF_TYPE_SOFTWARE_LOOPBACK
            );
            assert_eq!(u32::from_le_bytes(buf[0x58..0x5C].try_into().unwrap()), 0);
            let uc_ptr = usize::from_le_bytes(buf[0x18..0x20].try_into().unwrap()) as *const u8;
            assert!(!uc_ptr.is_null());
            let sa_ptr = std::ptr::read_unaligned(uc_ptr.add(0x10).cast::<*const u8>());
            assert_eq!(
                std::ptr::read_unaligned(sa_ptr.cast::<u16>()),
                AF_INET as u16
            );
            let ip = [
                std::ptr::read_unaligned(sa_ptr.add(4)),
                std::ptr::read_unaligned(sa_ptr.add(5)),
                std::ptr::read_unaligned(sa_ptr.add(6)),
                std::ptr::read_unaligned(sa_ptr.add(7)),
            ];
            assert_eq!(ip, [127, 0, 0, 1]);

            let mut info_sz = 1024u32;
            assert_eq!(
                get_adapters_info(std::ptr::null_mut(), &mut info_sz),
                ERROR_NO_DATA
            );

            let mut best_if = 0u32;
            assert_eq!(get_best_if(0x0100_007F, &mut best_if), ERROR_SUCCESS);
            assert_eq!(best_if, SANDBOX_LOOPBACK_IF_INDEX);
            best_if = 0;
            let sockaddr = [0u8; 16];
            assert_eq!(
                get_best_if_ex(sockaddr.as_ptr().cast::<c_void>(), &mut best_if),
                ERROR_SUCCESS
            );
            assert_eq!(best_if, SANDBOX_LOOPBACK_IF_INDEX);
        }
    }

    #[test]
    fn godot_batch2_godot_imports_and_remaining_abi_entries() {
        // Exact 39 static PE64 imports from Godot 4.8 across the 7 static DLLs.
        let godot_static: &[(&str, &str)] = &[
            ("winmm.dll", "midiInClose"),
            ("winmm.dll", "midiInGetDevCapsA"),
            ("winmm.dll", "midiInGetErrorTextA"),
            ("winmm.dll", "midiInGetNumDevs"),
            ("winmm.dll", "midiInOpen"),
            ("winmm.dll", "midiInStart"),
            ("winmm.dll", "midiInStop"),
            ("winmm.dll", "timeBeginPeriod"),
            ("winmm.dll", "timeEndPeriod"),
            ("winmm.dll", "timeGetDevCaps"),
            ("dbghelp.dll", "ImageDirectoryEntryToData"),
            ("dbghelp.dll", "ImageDirectoryEntryToDataEx"),
            ("dbghelp.dll", "ImageRvaToVa"),
            ("dbghelp.dll", "SymCleanup"),
            ("dbghelp.dll", "SymGetModuleInfo64"),
            ("dbghelp.dll", "SymGetOptions"),
            ("dbghelp.dll", "SymInitialize"),
            ("dbghelp.dll", "SymLoadModule64"),
            ("dbghelp.dll", "SymSetOptions"),
            ("imm32.dll", "ImmAssociateContext"),
            ("imm32.dll", "ImmGetCompositionStringW"),
            ("imm32.dll", "ImmGetContext"),
            ("imm32.dll", "ImmReleaseContext"),
            ("imm32.dll", "ImmSetCandidateWindow"),
            ("imm32.dll", "ImmSetCompositionFontA"),
            ("imm32.dll", "ImmSetCompositionWindow"),
            ("crypt32.dll", "CertCloseStore"),
            ("crypt32.dll", "CertEnumCertificatesInStore"),
            ("crypt32.dll", "CertGetCertificateContextProperty"),
            ("crypt32.dll", "CertOpenSystemStoreA"),
            ("crypt32.dll", "CryptBinaryToStringA"),
            ("hid.dll", "HidD_FreePreparsedData"),
            ("hid.dll", "HidD_GetPreparsedData"),
            ("hid.dll", "HidD_GetProductString"),
            ("hid.dll", "HidP_GetCaps"),
            ("avrt.dll", "AvSetMmThreadCharacteristicsW"),
            ("avrt.dll", "AvSetMmThreadPriority"),
            ("iphlpapi.dll", "GetAdaptersAddresses"),
            ("iphlpapi.dll", "GetBestInterfaceEx"),
        ];
        assert_eq!(godot_static.len(), 39);
        for &(dll, sym) in godot_static {
            let res = classify_import(
                dll,
                &ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                },
            );
            assert_ne!(res, ImportResolution::NativeHostForward);
            assert_ne!(res, ImportResolution::Unsupported);
            assert!(lookup_win64_os_export(dll, sym).is_some());
        }

        // Exercise remaining ABI exports across all 8 DLLs + AF_UNSPEC IPv4/IPv6 loopback chain.
        let midi_caps: abi_fn!(fn(usize, *mut c_void, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "midiInGetDevCapsA").unwrap() as usize,
            )
        };
        let midi_close: abi_fn!(fn(usize) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("winmm.dll", "midiInClose").unwrap() as usize)
        };
        let midi_start: abi_fn!(fn(usize) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("winmm.dll", "midiInStart").unwrap() as usize)
        };
        let midi_stop: abi_fn!(fn(usize) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("winmm.dll", "midiInStop").unwrap() as usize)
        };
        let joy_num: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "joyGetNumDevs").unwrap() as usize,
            )
        };
        let joy_pos: abi_fn!(fn(u32, *mut c_void) -> u32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("winmm.dll", "joyGetPos").unwrap() as usize)
        };
        let joy_caps: abi_fn!(fn(usize, *mut c_void, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("winmm.dll", "joyGetDevCapsA").unwrap() as usize,
            )
        };
        let img_dir: abi_fn!(fn(*const c_void, u8, u16, *mut u32) -> *const c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dbghelp.dll", "ImageDirectoryEntryToData").unwrap()
                    as usize,
            )
        };
        let imm_font_a: abi_fn!(fn(*mut c_void, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmSetCompositionFontA").unwrap() as usize,
            )
        };
        let imm_font_w: abi_fn!(fn(*mut c_void, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("imm32.dll", "ImmSetCompositionFontW").unwrap() as usize,
            )
        };
        let cert_open_a: abi_fn!(fn(usize, *const u8) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertOpenSystemStoreA").unwrap() as usize,
            )
        };
        let cert_prop: abi_fn!(fn(*const c_void, u32, *mut c_void, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertGetCertificateContextProperty").unwrap()
                    as usize,
            )
        };
        let cert_close: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertCloseStore").unwrap() as usize,
            )
        };
        let hid_attrs: abi_fn!(fn(*mut c_void, *mut c_void) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("hid.dll", "HidD_GetAttributes").unwrap() as usize,
            )
        };
        let hid_free: abi_fn!(fn(*mut c_void) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("hid.dll", "HidD_FreePreparsedData").unwrap() as usize,
            )
        };
        let hid_prod: abi_fn!(fn(*mut c_void, *mut c_void, u32) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("hid.dll", "HidD_GetProductString").unwrap() as usize,
            )
        };
        let av_set_a: abi_fn!(fn(*const u8, *mut u32) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("avrt.dll", "AvSetMmThreadCharacteristicsA").unwrap()
                    as usize,
            )
        };
        let av_revert: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("avrt.dll", "AvRevertMmThreadCharacteristics").unwrap()
                    as usize,
            )
        };
        let get_adapters: abi_fn!(fn(u32, u32, *mut c_void, *mut c_void, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("iphlpapi.dll", "GetAdaptersAddresses").unwrap() as usize,
            )
        };
        let pref_mode: abi_fn!(fn(i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "SetPreferredAppMode").unwrap() as usize,
            )
        };
        let refresh_theme: abi_fn!(fn()) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "RefreshImmersiveColorPolicyState").unwrap()
                    as usize,
            )
        };
        let flush_menu: abi_fn!(fn()) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "FlushMenuThemes").unwrap() as usize,
            )
        };
        let theme_active: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "IsThemeActive").unwrap() as usize,
            )
        };
        let app_themed: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("uxtheme.dll", "IsAppThemed").unwrap() as usize,
            )
        };

        unsafe {
            let mut midi_buf = [0u8; 64];
            assert_eq!(
                midi_caps(0, midi_buf.as_mut_ptr().cast::<c_void>(), 64),
                MMSYSERR_BADDEVICEID
            );
            assert_eq!(midi_close(0), MMSYSERR_INVALHANDLE);
            assert_eq!(midi_start(0), MMSYSERR_INVALHANDLE);
            assert_eq!(midi_stop(0), MMSYSERR_INVALHANDLE);
            assert_eq!(joy_num(), 0);
            let mut joy_buf = [0u8; 32];
            assert_eq!(
                joy_pos(0, joy_buf.as_mut_ptr().cast::<c_void>()),
                JOYERR_UNPLUGGED
            );
            assert_eq!(
                joy_caps(0, joy_buf.as_mut_ptr().cast::<c_void>(), 32),
                MMSYSERR_NODRIVER
            );

            let mut dir_sz = 0u32;
            assert!(img_dir(std::ptr::null(), 0, 0, &mut dir_sz).is_null());

            let logfont = [0u8; 64];
            let himc = DEFAULT_HIMC as *mut c_void;
            assert_eq!(imm_font_a(himc, logfont.as_ptr().cast::<c_void>()), 1);
            assert_eq!(imm_font_w(himc, logfont.as_ptr().cast::<c_void>()), 1);

            let h_store = cert_open_a(0, c"MY".as_ptr().cast::<u8>());
            assert!(!h_store.is_null());
            let mut prop_len = 0u32;
            assert_eq!(
                cert_prop(
                    0x1000usize as *const c_void,
                    1,
                    std::ptr::null_mut(),
                    &mut prop_len
                ),
                0
            );
            assert_eq!(cert_close(h_store, 0), 1);

            let mut attrs = [0u8; 16];
            let mut wbuf = [0u16; 16];
            assert_eq!(
                hid_attrs(
                    0x1000usize as *mut c_void,
                    attrs.as_mut_ptr().cast::<c_void>()
                ),
                0
            );
            assert_eq!(hid_free(std::ptr::null_mut()), 1);
            assert_eq!(
                hid_prod(
                    0x1000usize as *mut c_void,
                    wbuf.as_mut_ptr().cast::<c_void>(),
                    32
                ),
                0
            );

            let mut idx_a = 0u32;
            let h_av_a = av_set_a(c"Pro Audio".as_ptr().cast::<u8>(), &mut idx_a);
            assert!(!h_av_a.is_null());
            assert_eq!(av_revert(h_av_a), 1);

            let mut sz = 0u32;
            assert_eq!(
                get_adapters(
                    AF_UNSPEC,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut sz
                ),
                ERROR_BUFFER_OVERFLOW
            );
            let mut buf = vec![0u8; sz as usize];
            assert_eq!(
                get_adapters(
                    AF_UNSPEC,
                    0,
                    std::ptr::null_mut(),
                    buf.as_mut_ptr().cast::<c_void>(),
                    &mut sz
                ),
                ERROR_SUCCESS
            );
            let uc1 = usize::from_le_bytes(buf[0x18..0x20].try_into().unwrap()) as *const u8;
            let uc2 = std::ptr::read_unaligned(uc1.add(0x08).cast::<*const u8>());
            assert!(!uc2.is_null());
            let sa2 = std::ptr::read_unaligned(uc2.add(0x10).cast::<*const u8>());
            assert_eq!(std::ptr::read_unaligned(sa2.cast::<u16>()), AF_INET6 as u16);

            assert_eq!(pref_mode(0), 0);
            refresh_theme();
            flush_menu();
            assert_eq!(theme_active(), 0);
            assert_eq!(app_themed(), 0);
        }
    }
}
