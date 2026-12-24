//! Win64 / GDK high-resolution monotonic timers, kernel waitable sync forwarding,
//! local user identity, and strictly sandboxed persistent container storage shims.
// Spec: https://learn.microsoft.com/en-us/windows/win32/sysinfo/acquiring-high-resolution-time-stamps
// Spec: https://learn.microsoft.com/en-us/windows/win32/sync/synchronization-functions

use crate::threading::ThreadingRuntime;
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use al_loader::{lookup_runtime_function, normalize_runtime_functions, RuntimeFunction};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const KERNEL32_DLL: &str = "KERNEL32.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const XGAMERUNTIME_DLL: &str = "xgameruntime.dll";
/// Offset between Unix epoch (`1970-01-01`) and Windows FILETIME epoch (`1601-01-01`) in 100-ns units.
const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;
const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;

/// Standard Win64 hardware QPC tick frequency (`10 MHz` = 100 ns resolution).
pub const WIN32_QPC_FREQUENCY_HZ: u64 = 10_000_000;
/// Realistic 7-day OS boot uptime baseline so `Instant::now() - Duration` never underflows.
const QPC_BOOT_OFFSET_TICKS: u64 = 7 * 86_400 * WIN32_QPC_FREQUENCY_HZ;
/// Matching 7-day uptime baseline in milliseconds for `GetTickCount64` (fits in `i32` and `i64`).
const TICK_BOOT_OFFSET_MS: u64 = 7 * 86_400 * 1_000;
/// Default deterministic local user identifier returned by `XUserGetId`.
pub const DEFAULT_LOCAL_USER_ID: u64 = 0x0009_0000_1234_5678;

/// Opaque handle to a persistent storage provider (`XGameSaveInitializeProvider`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageProviderHandle(pub u64);

/// Opaque handle to a persistent storage container (`XGameSaveCreateContainer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageContainerHandle(pub u64);

/// High-resolution monotonic Win32 timer implementation backed by `std::time::Instant`.
#[derive(Debug)]
pub struct MonotonicClock {
    epoch: Instant,
    frequency_hz: u64,
    last_qpc: AtomicU64,
    last_tick_ms: AtomicU64,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClock {
    /// Creates a new monotonic clock anchored at the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            frequency_hz: WIN32_QPC_FREQUENCY_HZ,
            last_qpc: AtomicU64::new(QPC_BOOT_OFFSET_TICKS),
            last_tick_ms: AtomicU64::new(TICK_BOOT_OFFSET_MS),
        }
    }

    /// Returns the fixed QPC frequency in ticks per second (`QueryPerformanceFrequency`).
    #[must_use]
    pub const fn frequency_hz(&self) -> u64 {
        self.frequency_hz
    }

    /// Reads strictly monotonic 10 MHz ticks since epoch (`QueryPerformanceCounter`).
    #[must_use]
    pub fn sample_qpc(&self) -> u64 {
        let elapsed_ns = self.epoch.elapsed().as_nanos();
        // 10 MHz = 1 tick per 100 ns, offset by a realistic OS boot uptime.
        let raw_ticks = QPC_BOOT_OFFSET_TICKS.saturating_add((elapsed_ns / 100) as u64);
        let mut prev = self.last_qpc.load(Ordering::Relaxed);
        loop {
            let next = raw_ticks.max(prev.saturating_add(1));
            match self.last_qpc.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return next,
                Err(actual) => prev = actual,
            }
        }
    }

    /// Reads non-decreasing elapsed milliseconds since epoch (`GetTickCount64`).
    #[must_use]
    pub fn sample_tick_count64(&self) -> u64 {
        let raw_ms = TICK_BOOT_OFFSET_MS.saturating_add(self.epoch.elapsed().as_millis() as u64);
        let mut prev = self.last_tick_ms.load(Ordering::Relaxed);
        loop {
            let next = raw_ms.max(prev);
            match self.last_tick_ms.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return next,
                Err(actual) => prev = actual,
            }
        }
    }
}

#[derive(Debug, Clone)]
struct StorageProviderState {
    user_id: u64,
    scid: String,
    provider_dir: PathBuf,
}

#[derive(Debug, Clone)]
struct StorageContainerState {
    provider: StorageProviderHandle,
    name: String,
    container_dir: PathBuf,
}

/// Win64 `SYSTEM_INFO` snapshot returned by `GetSystemInfo` / `GetNativeSystemInfo`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-system_info
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestSystemInfo {
    pub processor_architecture: u16,
    pub page_size: u32,
    pub min_application_address: u64,
    pub max_application_address: u64,
    pub active_processor_mask: u64,
    pub number_of_processors: u32,
    pub processor_type: u32,
    pub allocation_granularity: u32,
    pub processor_level: u16,
    pub processor_revision: u16,
}

impl GuestSystemInfo {
    /// Builds a `SYSTEM_INFO` matching the live host logical CPU count for AMD64 guests.
    #[must_use]
    pub fn host_default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 64) as u32)
            .unwrap_or(4);
        let mask = if cpus >= 64 {
            u64::MAX
        } else {
            (1u64 << cpus) - 1
        };
        Self {
            processor_architecture: PROCESSOR_ARCHITECTURE_AMD64,
            page_size: 4096,
            min_application_address: 0x0000_0000_0001_0000,
            max_application_address: 0x0000_7FFF_FFFE_FFFF,
            active_processor_mask: mask,
            number_of_processors: cpus,
            processor_type: 8664,
            allocation_granularity: 65_536,
            processor_level: 6,
            processor_revision: 0x4601,
        }
    }

    /// Serializes into the exact 48-byte Win64 `SYSTEM_INFO` C struct layout.
    #[must_use]
    pub fn to_win64_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..2].copy_from_slice(&self.processor_architecture.to_le_bytes());
        out[4..8].copy_from_slice(&self.page_size.to_le_bytes());
        out[8..16].copy_from_slice(&self.min_application_address.to_le_bytes());
        out[16..24].copy_from_slice(&self.max_application_address.to_le_bytes());
        out[24..32].copy_from_slice(&self.active_processor_mask.to_le_bytes());
        out[32..36].copy_from_slice(&self.number_of_processors.to_le_bytes());
        out[36..40].copy_from_slice(&self.processor_type.to_le_bytes());
        out[40..44].copy_from_slice(&self.allocation_granularity.to_le_bytes());
        out[44..46].copy_from_slice(&self.processor_level.to_le_bytes());
        out[46..48].copy_from_slice(&self.processor_revision.to_le_bytes());
        out
    }
}

/// Win64 `PROCESSOR_NUMBER` structure (`GetCurrentProcessorNumberEx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessorNumber {
    pub group: u16,
    pub number: u8,
    pub reserved: u8,
}

impl ProcessorNumber {
    #[must_use]
    pub const fn to_win64_bytes(&self) -> [u8; 4] {
        let g = self.group.to_le_bytes();
        [g[0], g[1], self.number, self.reserved]
    }
}

/// CPU topology relationship reported by `GetLogicalProcessorInformationEx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalProcessorRelation {
    ProcessorCore = 0,
    NumaNode = 1,
    Cache = 2,
    ProcessorPackage = 3,
    Group = 4,
    All = 0xFFFF,
}

/// Cross-platform topology descriptor produced by `GetLogicalProcessorInformationEx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicalProcessorInfoEx {
    pub relation: LogicalProcessorRelation,
    pub logical_processors: u32,
    pub active_group_mask: u64,
    pub physical_cores: u32,
    pub numa_nodes: u32,
    pub packages: u32,
    pub l1_cache_bytes: u32,
    pub l2_cache_bytes: u32,
    pub l3_cache_bytes: u32,
}

impl LogicalProcessorInfoEx {
    fn encode_group_record(relation: u32, size: usize, active_mask: u64, flags: u8) -> Vec<u8> {
        let mut out = vec![0u8; size];
        out[0..4].copy_from_slice(&relation.to_le_bytes());
        out[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        if relation == 0 {
            // PROCESSOR_RELATIONSHIP: Flags(8), EfficiencyClass(9), Reserved[20](10..30), GroupCount(30..32)
            out[8] = flags;
            out[9] = 0;
            out[30..32].copy_from_slice(&1u16.to_le_bytes());
            out[32..40].copy_from_slice(&active_mask.to_le_bytes());
        } else if relation == 2 {
            // CACHE_RELATIONSHIP (Level 1, Associativity 8, LineSize 64, CacheSize, Type=Unified)
            out[8] = flags.max(1);
            out[9] = 8;
            out[10..12].copy_from_slice(&64u16.to_le_bytes());
            out[12..16].copy_from_slice(&65_536u32.to_le_bytes());
            out[16..20].copy_from_slice(&2u32.to_le_bytes()); // CacheUnified
            out[32..40].copy_from_slice(&active_mask.to_le_bytes());
        } else {
            out[32.min(size - 8)..40.min(size)].copy_from_slice(&active_mask.to_le_bytes());
        }
        out
    }

    /// Serializes Win64 `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` record(s).
    /// (`ProcessorCore` = 48-byte `Relationship(4) + Size(4) + GROUP_AFFINITY/Flags`).
    #[must_use]
    pub fn to_win64_bytes(&self) -> Vec<u8> {
        match self.relation {
            LogicalProcessorRelation::All => {
                let mut out = Self::encode_group_record(0, 48, self.active_group_mask, 1);
                out.extend(Self::encode_group_record(1, 40, self.active_group_mask, 0));
                out.extend(Self::encode_group_record(2, 48, self.active_group_mask, 1));
                out.extend(Self::encode_group_record(3, 48, self.active_group_mask, 0));
                out.extend(Self::encode_group_record(4, 48, self.active_group_mask, 0));
                out
            }
            LogicalProcessorRelation::NumaNode => {
                Self::encode_group_record(1, 40, self.active_group_mask, 0)
            }
            LogicalProcessorRelation::Cache => {
                let mut rec = Self::encode_group_record(2, 48, self.active_group_mask, 1);
                rec[12..16].copy_from_slice(&self.l1_cache_bytes.to_le_bytes());
                rec
            }
            LogicalProcessorRelation::ProcessorPackage => {
                Self::encode_group_record(3, 48, self.active_group_mask, 0)
            }
            LogicalProcessorRelation::Group => {
                Self::encode_group_record(4, 48, self.active_group_mask, 0)
            }
            LogicalProcessorRelation::ProcessorCore => {
                Self::encode_group_record(0, 48, self.active_group_mask, 1)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct RegisteredPdataModule {
    image_base: u64,
    image_end: u64,
    functions: Vec<RuntimeFunction>,
}

const MAX_DEBUG_STRING_LOG: usize = 256;
const MAX_DEBUG_STRING_BYTES: usize = 4_096;
const MAX_COMMAND_LINE_BYTES: usize = 32_768;
const MAX_SANDBOX_ENV_VARS: usize = 1_024;
const MAX_SANDBOX_ENV_KEY_BYTES: usize = 256;
const MAX_SANDBOX_ENV_VAL_BYTES: usize = 32_768;
const MAX_PDATA_MODULES: usize = 512;
const MAX_PDATA_FUNCTIONS_PER_MODULE: usize = 131_072;
const MAX_STORAGE_PROVIDERS: usize = 256;
const MAX_STORAGE_CONTAINERS: usize = 1_024;
const MAX_STORAGE_SEGMENT_LEN: usize = 128;
const MAX_STORAGE_BLOB_BYTES: usize = 16 * 1024 * 1024;
const MAX_STORAGE_BLOBS_PER_CONTAINER: usize = 4_096;

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Thread-safe system services runtime: monotonic high-res timers, kernel waitable
/// Event/Semaphore forwarding, local user profile ID, and sandboxed container storage.
#[derive(Debug)]
pub struct SysServicesRuntime {
    clock: MonotonicClock,
    threading: Arc<ThreadingRuntime>,
    next_handle: Arc<AtomicU64>,
    user_id: AtomicU64,
    storage_root: Mutex<Option<PathBuf>>,
    providers: Mutex<BTreeMap<u64, StorageProviderState>>,
    containers: Mutex<BTreeMap<u64, StorageContainerState>>,
    command_line: Mutex<String>,
    sandbox_env: Mutex<BTreeMap<String, String>>,
    pdata_modules: Mutex<Vec<RegisteredPdataModule>>,
    debug_strings: Mutex<VecDeque<String>>,
}

impl SysServicesRuntime {
    /// Creates a new `SysServicesRuntime` sharing the runtime's handle allocator and
    /// `ThreadingRuntime` waitable-object table.
    #[must_use]
    pub fn new(next_handle: Arc<AtomicU64>, threading: Arc<ThreadingRuntime>) -> Self {
        let sys_info = GuestSystemInfo::host_default();
        let mut env = BTreeMap::new();
        env.insert("WINDIR".to_owned(), "C:\\Windows".to_owned());
        env.insert("SYSTEMROOT".to_owned(), "C:\\Windows".to_owned());
        env.insert("TEMP".to_owned(), "C:\\Temp".to_owned());
        env.insert("TMP".to_owned(), "C:\\Temp".to_owned());
        env.insert(
            "NUMBER_OF_PROCESSORS".to_owned(),
            sys_info.number_of_processors.to_string(),
        );
        env.insert("PROCESSOR_ARCHITECTURE".to_owned(), "AMD64".to_owned());
        env.insert(
            "LOCALAPPDATA".to_owned(),
            "C:\\Users\\AnotherLayer\\AppData\\Local".to_owned(),
        );
        Self {
            clock: MonotonicClock::new(),
            threading,
            next_handle,
            user_id: AtomicU64::new(DEFAULT_LOCAL_USER_ID),
            storage_root: Mutex::new(None),
            providers: Mutex::new(BTreeMap::new()),
            containers: Mutex::new(BTreeMap::new()),
            command_line: Mutex::new("\"C:\\Program Files\\AnotherLayer\\guest.exe\"".to_owned()),
            sandbox_env: Mutex::new(env),
            pdata_modules: Mutex::new(Vec::new()),
            debug_strings: Mutex::new(VecDeque::new()),
        }
    }

    // ---- Win64 System Topology, Clocks, Process Environment & .pdata Unwind ----

    /// `GetSystemInfo` / `GetNativeSystemInfo` shim reporting live CPU topology.
    pub fn get_system_info(&self, recorder: &FlightRecorder) -> GuestSystemInfo {
        recorder.record_hle_call(KERNEL32_DLL, "GetSystemInfo", HleCallDisposition::Handled);
        GuestSystemInfo::host_default()
    }

    /// `GetLogicalProcessorInformationEx` shim returning logical/core/NUMA/cache topology.
    pub fn get_logical_processor_information_ex(
        &self,
        relation: LogicalProcessorRelation,
        recorder: &FlightRecorder,
    ) -> LogicalProcessorInfoEx {
        let sys = GuestSystemInfo::host_default();
        let logical = sys.number_of_processors;
        let physical = (logical / 2).max(1);
        recorder.record_hle_call(
            KERNEL32_DLL,
            "GetLogicalProcessorInformationEx",
            HleCallDisposition::Handled,
        );
        LogicalProcessorInfoEx {
            relation,
            logical_processors: logical,
            active_group_mask: sys.active_processor_mask,
            physical_cores: physical,
            numa_nodes: 1,
            packages: 1,
            l1_cache_bytes: 64 * 1024,
            l2_cache_bytes: 512 * 1024,
            l3_cache_bytes: 16 * 1024 * 1024,
        }
    }

    /// `GetCurrentProcessorNumberEx` shim returning Group 0 and a deterministic logical index.
    pub fn get_current_processor_number_ex(&self, recorder: &FlightRecorder) -> ProcessorNumber {
        let sys = GuestSystemInfo::host_default();
        let cpu_count = sys.number_of_processors.clamp(1, 64);
        let tid = self.threading.get_current_thread_id(recorder);
        let number = (tid.saturating_sub(1) % cpu_count) as u8;
        recorder.record_hle_call(
            KERNEL32_DLL,
            "GetCurrentProcessorNumberEx",
            HleCallDisposition::Handled,
        );
        ProcessorNumber {
            group: 0,
            number,
            reserved: 0,
        }
    }

    /// `GetSystemTimeAsFileTime` returning UTC 100-ns intervals since `1601-01-01`.
    pub fn get_system_time_as_file_time(&self, recorder: &FlightRecorder) -> u64 {
        let unix_100ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u64, |d| (d.as_nanos() / 100) as u64);
        recorder.record_hle_call(
            KERNEL32_DLL,
            "GetSystemTimeAsFileTime",
            HleCallDisposition::Handled,
        );
        WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add(unix_100ns)
    }

    /// `GetSystemTimePreciseAsFileTime` returning high-precision UTC 100-ns intervals since `1601-01-01`.
    pub fn get_system_time_precise_as_file_time(&self, recorder: &FlightRecorder) -> u64 {
        let unix_100ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u64, |d| (d.as_nanos() / 100) as u64);
        recorder.record_hle_call(
            KERNEL32_DLL,
            "GetSystemTimePreciseAsFileTime",
            HleCallDisposition::Handled,
        );
        WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add(unix_100ns)
    }

    /// `QueryThreadCycleTime` shim returning monotonic virtual CPU cycles (~3.0 GHz derived from QPC).
    pub fn query_thread_cycle_time(&self, _thread_handle: u64, recorder: &FlightRecorder) -> u64 {
        let cycles = self.clock.sample_qpc().saturating_mul(300);
        recorder.record_hle_call(
            KERNEL32_DLL,
            "QueryThreadCycleTime",
            HleCallDisposition::Handled,
        );
        cycles
    }

    /// `IsDebuggerPresent` shim — always returns `false` (`0`) under HLE execution.
    pub fn is_debugger_present(&self, recorder: &FlightRecorder) -> bool {
        recorder.record_hle_call(
            KERNEL32_DLL,
            "IsDebuggerPresent",
            HleCallDisposition::Handled,
        );
        false
    }

    /// `OutputDebugStringA` / `OutputDebugStringW` shim logging guest diagnostic strings into
    /// both `FlightRecorder` and a bounded ring buffer for inspection.
    pub fn output_debug_string(&self, wide: bool, message: &str, recorder: &FlightRecorder) {
        let api_name = if wide {
            "OutputDebugStringW"
        } else {
            "OutputDebugStringA"
        };
        let sanitized =
            truncate_utf8_bytes(message.trim_end_matches('\0'), MAX_DEBUG_STRING_BYTES).to_owned();
        {
            let mut log = self
                .debug_strings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if log.len() >= MAX_DEBUG_STRING_LOG {
                log.pop_front();
            }
            log.push_back(sanitized.clone());
        }
        let mut fields = BTreeMap::new();
        fields.insert("api".to_owned(), TelemetryValue::Str(api_name.to_owned()));
        fields.insert("message".to_owned(), TelemetryValue::Str(sanitized.clone()));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.output_debug_string",
            None,
            sanitized,
            fields,
        );
        recorder.record_hle_call(KERNEL32_DLL, api_name, HleCallDisposition::Handled);
    }

    /// Returns a snapshot of captured `OutputDebugStringA/W` messages in FIFO order.
    #[must_use]
    pub fn recent_debug_strings(&self) -> Vec<String> {
        self.debug_strings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Updates the sandboxed guest command line returned by `GetCommandLineA`/`W`.
    pub fn set_command_line(&self, cmd: impl Into<String>) {
        let raw = cmd.into();
        let bounded = truncate_utf8_bytes(&raw, MAX_COMMAND_LINE_BYTES).to_owned();
        *self
            .command_line
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = bounded;
    }

    /// `GetCommandLineA` / `GetCommandLineW` returning the sandboxed guest command line.
    pub fn get_command_line(&self, wide: bool, recorder: &FlightRecorder) -> String {
        let sym = if wide {
            "GetCommandLineW"
        } else {
            "GetCommandLineA"
        };
        recorder.record_hle_call(KERNEL32_DLL, sym, HleCallDisposition::Handled);
        self.command_line
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Inserts or overrides a variable inside the isolated guest environment map.
    pub fn set_sandbox_env_var(&self, name: impl AsRef<str>, value: impl Into<String>) {
        let key_trimmed = name.as_ref().trim();
        if key_trimmed.is_empty() || key_trimmed.len() > MAX_SANDBOX_ENV_KEY_BYTES {
            return;
        }
        let key = key_trimmed.to_ascii_uppercase();
        let raw_val = value.into();
        let val = truncate_utf8_bytes(&raw_val, MAX_SANDBOX_ENV_VAL_BYTES).to_owned();
        let mut env = self
            .sandbox_env
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if env.len() >= MAX_SANDBOX_ENV_VARS && !env.contains_key(&key) {
            return;
        }
        env.insert(key, val);
    }

    /// Reads an environment variable from the isolated guest environment map without
    /// recording a synthetic HLE call event.
    #[must_use]
    pub fn peek_sandbox_env_var(&self, name: &str) -> Option<String> {
        let key = name.trim().to_ascii_uppercase();
        self.sandbox_env
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned()
    }

    /// `GetEnvironmentVariableW` / `GetEnvironmentVariableA` from the sandboxed environment map.
    pub fn get_environment_variable(
        &self,
        name: &str,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Option<String> {
        let sym = if wide {
            "GetEnvironmentVariableW"
        } else {
            "GetEnvironmentVariableA"
        };
        recorder.record_hle_call(KERNEL32_DLL, sym, HleCallDisposition::Handled);
        let key = name.trim().to_ascii_uppercase();
        self.sandbox_env
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned()
    }

    /// `FlushInstructionCache` barrier ensuring mapped/rewritten code is visible before execution.
    pub fn flush_instruction_cache(
        &self,
        _process: u64,
        _base_address: u64,
        _size: usize,
        recorder: &FlightRecorder,
    ) -> bool {
        fence(Ordering::SeqCst);
        recorder.record_hle_call(
            KERNEL32_DLL,
            "FlushInstructionCache",
            HleCallDisposition::Handled,
        );
        true
    }

    /// Registers a PE64 module's `.pdata` `RUNTIME_FUNCTION` table for `RtlLookupFunctionEntry`.
    pub fn register_unwind_table(
        &self,
        image_base: u64,
        size_of_image: u64,
        mut functions: Vec<RuntimeFunction>,
    ) {
        if size_of_image == 0 {
            return;
        }
        if functions.len() > MAX_PDATA_FUNCTIONS_PER_MODULE {
            functions.truncate(MAX_PDATA_FUNCTIONS_PER_MODULE);
        }
        normalize_runtime_functions(&mut functions);
        let image_end = image_base.saturating_add(size_of_image);
        let mut guard = self
            .pdata_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|m| m.image_base != image_base);
        if guard.len() >= MAX_PDATA_MODULES {
            guard.remove(0);
        }
        guard.push(RegisteredPdataModule {
            image_base,
            image_end,
            functions,
        });
    }

    /// `RtlLookupFunctionEntry` returning `(module_image_base, RUNTIME_FUNCTION)` for `control_pc`.
    pub fn rtl_lookup_function_entry(
        &self,
        control_pc: u64,
        recorder: &FlightRecorder,
    ) -> Option<(u64, RuntimeFunction)> {
        recorder.record_hle_call(
            NTDLL_DLL,
            "RtlLookupFunctionEntry",
            HleCallDisposition::Handled,
        );
        let guard = self
            .pdata_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for module in guard.iter() {
            if control_pc >= module.image_base && control_pc < module.image_end {
                let rva = u32::try_from(control_pc - module.image_base).ok()?;
                if let Some(rf) = lookup_runtime_function(&module.functions, rva) {
                    return Some((module.image_base, rf));
                }
            }
        }
        None
    }

    // ---- High-Resolution Monotonic Timers ----

    /// `QueryPerformanceCounter` shim returning live monotonic 10 MHz ticks.
    pub fn query_performance_counter(&self, recorder: &FlightRecorder) -> u64 {
        let ticks = self.clock.sample_qpc();
        recorder.record_hle_call(
            KERNEL32_DLL,
            "QueryPerformanceCounter",
            HleCallDisposition::Handled,
        );
        ticks
    }

    /// `QueryPerformanceFrequency` shim returning `10_000_000` Hz.
    pub fn query_performance_frequency(&self, recorder: &FlightRecorder) -> u64 {
        recorder.record_hle_call(
            KERNEL32_DLL,
            "QueryPerformanceFrequency",
            HleCallDisposition::Handled,
        );
        self.clock.frequency_hz()
    }

    /// `GetTickCount64` shim returning live monotonic milliseconds since boot.
    pub fn get_tick_count64(&self, recorder: &FlightRecorder) -> u64 {
        let ms = self.clock.sample_tick_count64();
        recorder.record_hle_call(KERNEL32_DLL, "GetTickCount64", HleCallDisposition::Handled);
        ms
    }

    // ---- Kernel Waitable Sync Forwarding ----

    pub fn create_event(
        &self,
        manual_reset: bool,
        initial_state: bool,
        recorder: &FlightRecorder,
    ) -> u64 {
        self.threading
            .create_event(manual_reset, initial_state, recorder)
    }

    pub fn set_event(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        self.threading.set_event(handle, recorder)
    }

    pub fn reset_event(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        self.threading.reset_event(handle, recorder)
    }

    pub fn create_semaphore(
        &self,
        initial_count: i32,
        maximum_count: i32,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        self.threading
            .create_semaphore(initial_count, maximum_count, recorder)
    }

    pub fn release_semaphore(
        &self,
        handle: u64,
        release_count: i32,
        recorder: &FlightRecorder,
    ) -> Result<i32, AlError> {
        self.threading
            .release_semaphore(handle, release_count, recorder)
    }

    pub fn wait_for_single_object(
        &self,
        handle: u64,
        timeout_ms: u32,
        recorder: &FlightRecorder,
    ) -> u32 {
        self.threading
            .wait_for_single_object(handle, timeout_ms, recorder)
    }

    pub fn close_handle(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        self.threading.close_handle(handle, recorder)
    }

    // ---- Local User Profile & Sandboxed Container Storage ----

    /// Updates the local user ID returned by `XUserGetId` (must be non-zero).
    pub fn set_user_id(&self, user_id: u64) -> Result<(), AlError> {
        if user_id == 0 {
            return Err(AlError::invalid_input(
                "hle::sys_services",
                "user_id must be non-zero",
            ));
        }
        self.user_id.store(user_id, Ordering::Release);
        Ok(())
    }

    /// `XUserGetId` shim returning the configured local user identifier.
    pub fn xuser_get_id(&self, recorder: &FlightRecorder) -> u64 {
        let id = self.user_id.load(Ordering::Acquire);
        recorder.record_hle_call(XGAMERUNTIME_DLL, "XUserGetId", HleCallDisposition::Handled);
        id
    }

    /// Configures and canonicalizes the host directory jailing all persistent storage containers.
    pub fn set_storage_root(&self, root: impl AsRef<Path>) -> Result<PathBuf, AlError> {
        let canonical = fs::canonicalize(root.as_ref()).map_err(|err| {
            AlError::new(
                ErrorKind::InvalidInput,
                "hle::sys_services",
                format!(
                    "failed to canonicalize storage sandbox root `{}`: {err}",
                    root.as_ref().display()
                ),
            )
        })?;
        if !canonical.is_dir() {
            return Err(AlError::invalid_input(
                "hle::sys_services",
                format!(
                    "storage sandbox root `{}` is not a directory",
                    canonical.display()
                ),
            ));
        }
        *self
            .storage_root
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(canonical.clone());
        Ok(canonical)
    }

    /// Initializes a sandboxed storage provider (`XGameSaveInitializeProvider`) scoped to
    /// `(user_id, scid)` inside the configured sandbox root.
    pub fn initialize_storage_provider(
        &self,
        user_id: u64,
        scid: &str,
        recorder: &FlightRecorder,
    ) -> Result<StorageProviderHandle, AlError> {
        let root = self
            .storage_root
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| {
                AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    "storage sandbox root is not configured",
                )
            })?;
        let safe_scid = validate_safe_segment(scid, "scid")?;
        let user_seg = format!("user_{user_id:016x}");
        let provider_dir = ensure_jailed_subdir(&root, &[&user_seg, safe_scid])?;

        let id = {
            let mut providers = self
                .providers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if providers.len() >= MAX_STORAGE_PROVIDERS {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::sys_services",
                    "storage provider handle limit reached",
                ));
            }
            let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
            providers.insert(
                id,
                StorageProviderState {
                    user_id,
                    scid: safe_scid.to_owned(),
                    provider_dir,
                },
            );
            id
        };

        recorder.record_hle_call(
            XGAMERUNTIME_DLL,
            "XGameSaveInitializeProvider",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("provider_handle".to_owned(), TelemetryValue::U64(id));
        fields.insert("user_id".to_owned(), TelemetryValue::U64(user_id));
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.storage_provider_init",
            None,
            format!("Storage provider initialized handle=0x{id:x} scid={safe_scid}"),
            fields,
        );
        Ok(StorageProviderHandle(id))
    }

    /// Opens or creates a jailed container directory inside `provider` (`XGameSaveCreateContainer`).
    pub fn create_container(
        &self,
        provider: StorageProviderHandle,
        container_name: &str,
        recorder: &FlightRecorder,
    ) -> Result<StorageContainerHandle, AlError> {
        let root = self.require_storage_root()?;
        let prov_dir = {
            let guard = self
                .providers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let p = guard.get(&provider.0).ok_or_else(|| {
                AlError::invalid_input(
                    "hle::sys_services",
                    format!("unknown StorageProviderHandle 0x{:x}", provider.0),
                )
            })?;
            let _ = (p.user_id, &p.scid);
            p.provider_dir.clone()
        };

        let safe_container = validate_safe_segment(container_name, "container")?;
        let container_dir = ensure_jailed_subdir(&root, &[])
            .and_then(|_| ensure_jailed_child(&root, &prov_dir, safe_container))?;

        let id = {
            let mut containers = self
                .containers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if containers.len() >= MAX_STORAGE_CONTAINERS {
                return Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "hle::sys_services",
                    "storage container handle limit reached",
                ));
            }
            let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
            containers.insert(
                id,
                StorageContainerState {
                    provider,
                    name: safe_container.to_owned(),
                    container_dir,
                },
            );
            id
        };

        recorder.record_hle_call(
            XGAMERUNTIME_DLL,
            "XGameSaveCreateContainer",
            HleCallDisposition::Handled,
        );
        Ok(StorageContainerHandle(id))
    }

    /// Writes a binary blob strictly inside the container sandbox directory (`XGameSaveWriteBlobData`).
    pub fn write_blob(
        &self,
        container: StorageContainerHandle,
        blob_name: &str,
        data: &[u8],
        recorder: &FlightRecorder,
    ) -> Result<usize, AlError> {
        if data.len() > MAX_STORAGE_BLOB_BYTES {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::sys_services",
                format!(
                    "storage blob size {} exceeds limit {}",
                    data.len(),
                    MAX_STORAGE_BLOB_BYTES
                ),
            ));
        }
        let (root, c_dir) = self.resolve_container_dir(container)?;
        let safe_blob = validate_safe_segment(blob_name, "blob")?;
        let target = resolve_jailed_file_path(&root, &c_dir, safe_blob, false)?;
        fs::write(&target, data).map_err(|err| {
            AlError::new(
                ErrorKind::BackendFailure,
                "hle::sys_services",
                format!("failed to write storage blob `{safe_blob}`: {err}"),
            )
        })?;
        recorder.record_hle_call(
            XGAMERUNTIME_DLL,
            "XGameSaveWriteBlobData",
            HleCallDisposition::Handled,
        );
        Ok(data.len())
    }

    /// Reads a binary blob strictly inside the container sandbox directory (`XGameSaveReadBlobData`).
    pub fn read_blob(
        &self,
        container: StorageContainerHandle,
        blob_name: &str,
        recorder: &FlightRecorder,
    ) -> Result<Vec<u8>, AlError> {
        let (root, c_dir) = self.resolve_container_dir(container)?;
        let safe_blob = validate_safe_segment(blob_name, "blob")?;
        let target = resolve_jailed_file_path(&root, &c_dir, safe_blob, true)?;
        let meta = fs::metadata(&target).map_err(|err| {
            AlError::new(
                ErrorKind::InvalidInput,
                "hle::sys_services",
                format!("failed to inspect storage blob `{safe_blob}`: {err}"),
            )
        })?;
        if meta.len() > MAX_STORAGE_BLOB_BYTES as u64 {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::sys_services",
                format!("storage blob `{safe_blob}` exceeds maximum readable size"),
            ));
        }
        let bytes = fs::read(&target).map_err(|err| {
            AlError::new(
                ErrorKind::InvalidInput,
                "hle::sys_services",
                format!("failed to read storage blob `{safe_blob}`: {err}"),
            )
        })?;
        recorder.record_hle_call(
            XGAMERUNTIME_DLL,
            "XGameSaveReadBlobData",
            HleCallDisposition::Handled,
        );
        Ok(bytes)
    }

    /// Deletes a binary blob inside `container`, returning `true` if removed.
    pub fn delete_blob(
        &self,
        container: StorageContainerHandle,
        blob_name: &str,
        recorder: &FlightRecorder,
    ) -> Result<bool, AlError> {
        let (root, c_dir) = self.resolve_container_dir(container)?;
        let safe_blob = validate_safe_segment(blob_name, "blob")?;
        let target = resolve_jailed_file_path(&root, &c_dir, safe_blob, false)?;
        let removed = if target.exists() {
            let canonical_target = fs::canonicalize(&target).map_err(|err| {
                AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    format!("failed to canonicalize blob `{safe_blob}`: {err}"),
                )
            })?;
            if !canonical_target.starts_with(&root) {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    "symlink escape outside storage sandbox blocked",
                ));
            }
            fs::remove_file(&canonical_target).map_err(|err| {
                AlError::new(
                    ErrorKind::BackendFailure,
                    "hle::sys_services",
                    format!("failed to delete blob `{safe_blob}`: {err}"),
                )
            })?;
            true
        } else {
            false
        };
        recorder.record_hle_call(
            XGAMERUNTIME_DLL,
            "XGameSaveDeleteBlob",
            HleCallDisposition::Handled,
        );
        Ok(removed)
    }

    /// Lists all sorted blob filenames inside `container`.
    pub fn list_blobs(&self, container: StorageContainerHandle) -> Result<Vec<String>, AlError> {
        let (_root, c_dir) = self.resolve_container_dir(container)?;
        let entries = fs::read_dir(&c_dir).map_err(|err| {
            AlError::new(
                ErrorKind::BackendFailure,
                "hle::sys_services",
                format!("failed to list container `{}`: {err}", c_dir.display()),
            )
        })?;
        let mut names = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            if names.len() >= MAX_STORAGE_BLOBS_PER_CONTAINER {
                break;
            }
            if entry.file_type().is_ok_and(|ft| ft.is_file()) {
                if let Some(name) = entry.file_name().to_str() {
                    names.push(name.to_owned());
                }
            }
        }
        names.sort();
        Ok(names)
    }

    /// Closes an open container handle (`XGameSaveCloseContainer`).
    pub fn close_container(
        &self,
        container: StorageContainerHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let removed = self
            .containers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&container.0)
            .is_some();
        if !removed {
            return Err(AlError::invalid_input(
                "hle::sys_services",
                format!("unknown StorageContainerHandle 0x{:x}", container.0),
            ));
        }
        recorder.record_hle_call(
            XGAMERUNTIME_DLL,
            "XGameSaveCloseContainer",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    /// Closes an open provider handle (`XGameSaveCloseProvider`) and any child containers.
    pub fn close_provider(
        &self,
        provider: StorageProviderHandle,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let removed = self
            .providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&provider.0)
            .is_some();
        if !removed {
            return Err(AlError::invalid_input(
                "hle::sys_services",
                format!("unknown StorageProviderHandle 0x{:x}", provider.0),
            ));
        }
        self.containers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, c| c.provider != provider);
        recorder.record_hle_call(
            XGAMERUNTIME_DLL,
            "XGameSaveCloseProvider",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    fn require_storage_root(&self) -> Result<PathBuf, AlError> {
        self.storage_root
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| {
                AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    "storage sandbox root is not configured",
                )
            })
    }

    fn resolve_container_dir(
        &self,
        container: StorageContainerHandle,
    ) -> Result<(PathBuf, PathBuf), AlError> {
        let root = self.require_storage_root()?;
        let guard = self
            .containers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let c = guard.get(&container.0).ok_or_else(|| {
            AlError::invalid_input(
                "hle::sys_services",
                format!("unknown StorageContainerHandle 0x{:x}", container.0),
            )
        })?;
        let _ = &c.name;
        if !c.container_dir.starts_with(&root) {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::sys_services",
                "container path outside storage sandbox root",
            ));
        }
        Ok((root, c.container_dir.clone()))
    }
}

fn is_windows_reserved_device_name(segment: &str) -> bool {
    let stem = segment.split('.').next().unwrap_or(segment);
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn validate_safe_segment<'a>(segment: &'a str, label: &str) -> Result<&'a str, AlError> {
    if segment.is_empty()
        || segment.len() > MAX_STORAGE_SEGMENT_LEN
        || segment == "."
        || segment == ".."
        || segment.ends_with('.')
        || segment.ends_with(' ')
        || is_windows_reserved_device_name(segment)
    {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("invalid {label} name `{segment}` rejected by storage sandbox"),
        ));
    }
    if segment.contains("..")
        || segment.contains('/')
        || segment.contains('\\')
        || segment.contains(':')
        || segment.contains('\0')
        || segment.chars().any(char::is_control)
    {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("unsafe traversal/separator in {label} `{segment}` rejected"),
        ));
    }
    Ok(segment)
}

fn ensure_jailed_subdir(root: &Path, segments: &[&str]) -> Result<PathBuf, AlError> {
    let mut cur = root.to_path_buf();
    for seg in segments {
        cur = ensure_jailed_child(root, &cur, seg)?;
    }
    Ok(cur)
}

fn ensure_jailed_child(root: &Path, parent: &Path, child: &str) -> Result<PathBuf, AlError> {
    let candidate = parent.join(child);
    fs::create_dir_all(&candidate).map_err(|err| {
        AlError::new(
            ErrorKind::BackendFailure,
            "hle::sys_services",
            format!(
                "failed to create sandbox subdir `{}`: {err}",
                candidate.display()
            ),
        )
    })?;
    let canonical = fs::canonicalize(&candidate).map_err(|err| {
        AlError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("failed to canonicalize `{}`: {err}", candidate.display()),
        )
    })?;
    if !canonical.starts_with(root) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("sandbox escape blocked for `{}`", canonical.display()),
        ));
    }
    Ok(canonical)
}

fn resolve_jailed_file_path(
    root: &Path,
    container_dir: &Path,
    blob_name: &str,
    must_exist: bool,
) -> Result<PathBuf, AlError> {
    let canonical_parent = fs::canonicalize(container_dir).map_err(|err| {
        AlError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("container directory invalid: {err}"),
        )
    })?;
    if !canonical_parent.starts_with(root) {
        return Err(AlError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            "container directory outside sandbox root",
        ));
    }
    let target = canonical_parent.join(blob_name);
    if must_exist || target.exists() {
        let canonical_file = fs::canonicalize(&target).map_err(|err| {
            AlError::new(
                ErrorKind::InvalidInput,
                "hle::sys_services",
                format!("blob `{blob_name}` missing or inaccessible: {err}"),
            )
        })?;
        if !canonical_file.starts_with(root) {
            return Err(AlError::new(
                ErrorKind::PolicyViolation,
                "hle::sys_services",
                "symlink escape outside storage sandbox blocked",
            ));
        }
        return Ok(canonical_file);
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threading::{WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::sync::Barrier;
    use std::thread;
    use std::time::Duration;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-sys-services",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn make_services() -> (Arc<ThreadingRuntime>, Arc<SysServicesRuntime>) {
        let next_id = Arc::new(AtomicU64::new(0x1000));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        let sys = Arc::new(SysServicesRuntime::new(next_id, Arc::clone(&threading)));
        (threading, sys)
    }

    #[test]
    fn high_res_monotonic_timers_advance_real_wall_clock() {
        let rec = test_recorder();
        let (_th, sys) = make_services();

        let freq = sys.query_performance_frequency(&rec);
        assert_eq!(freq, 10_000_000);

        let q0 = sys.query_performance_counter(&rec);
        let t0 = sys.get_tick_count64(&rec);
        thread::sleep(Duration::from_millis(20));
        let q1 = sys.query_performance_counter(&rec);
        let t1 = sys.get_tick_count64(&rec);

        assert!(q1 > q0);
        // Realistic uptime baseline prevents `Instant::now() - Duration` underflow in guest runtimes.
        assert!(q0 >= QPC_BOOT_OFFSET_TICKS);
        assert!(t0 >= TICK_BOOT_OFFSET_MS);
        // At 10 MHz, >= 10 ms should produce >= 100_000 ticks (allow timer jitter >= 50_000).
        assert!(q1 - q0 >= 50_000, "delta ticks={} too small", q1 - q0);
        assert!(
            t1 >= t0 + 10,
            "GetTickCount64 delta={}ms too small",
            t1 - t0
        );
        assert_eq!(rec.snapshot(16).rows_lost, 0);
    }

    #[test]
    fn multi_thread_events_semaphores_and_timeouts_work_correctly() {
        let rec = test_recorder();
        let (_th, sys) = make_services();

        // Auto-reset event: wake exactly one waiter per SetEvent
        let auto_ev = sys.create_event(false, false, &rec);
        assert_eq!(sys.wait_for_single_object(auto_ev, 5, &rec), WAIT_TIMEOUT);
        assert!(sys.set_event(auto_ev, &rec));
        assert_eq!(sys.wait_for_single_object(auto_ev, 0, &rec), WAIT_OBJECT_0);
        assert_eq!(sys.wait_for_single_object(auto_ev, 0, &rec), WAIT_TIMEOUT);
        assert!(sys.set_event(auto_ev, &rec));
        assert!(sys.reset_event(auto_ev, &rec));
        assert_eq!(sys.wait_for_single_object(auto_ev, 0, &rec), WAIT_TIMEOUT);

        // Multi-thread counting semaphore (initial=0, max=4): 4 worker threads wait,
        // coordinator releases 2 + 2 and verifies exact count + timeout semantics.
        let sem = sys.create_semaphore(0, 4, &rec).expect("create semaphore");
        assert_eq!(sys.wait_for_single_object(sem, 5, &rec), WAIT_TIMEOUT);

        let barrier = Arc::new(Barrier::new(5));
        let completed = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let sys_c = Arc::clone(&sys);
            let rec_c = rec.clone();
            let bar_c = Arc::clone(&barrier);
            let done_c = Arc::clone(&completed);
            handles.push(thread::spawn(move || {
                bar_c.wait();
                let res = sys_c.wait_for_single_object(sem, 2_000, &rec_c);
                assert_eq!(res, WAIT_OBJECT_0);
                done_c.fetch_add(1, Ordering::AcqRel);
            }));
        }

        barrier.wait();
        assert_eq!(sys.release_semaphore(sem, 2, &rec).expect("rel 2"), 0);
        thread::sleep(Duration::from_millis(15));
        assert_eq!(sys.release_semaphore(sem, 2, &rec).expect("rel 2 more"), 0);

        for h in handles {
            h.join().expect("worker join");
        }
        assert_eq!(completed.load(Ordering::Acquire), 4);
        assert_eq!(sys.wait_for_single_object(sem, 0, &rec), WAIT_TIMEOUT);

        // Release beyond max_count rejected cleanly.
        assert_eq!(sys.release_semaphore(sem, 4, &rec).unwrap(), 0);
        assert!(sys.release_semaphore(sem, 1, &rec).is_err());

        // CloseHandle invalidates subsequent WaitForSingleObject -> WAIT_FAILED.
        assert!(sys.close_handle(sem, &rec));
        assert!(sys.close_handle(auto_ev, &rec));
        assert_eq!(sys.wait_for_single_object(sem, 0, &rec), WAIT_FAILED);
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn user_profile_and_sandboxed_storage_block_all_traversal_escapes() {
        let rec = test_recorder();
        let (_th, sys) = make_services();

        let root = std::env::temp_dir().join(format!(
            "al_sys_storage_test_{}_{}",
            std::process::id(),
            sys.query_performance_counter(&rec)
        ));
        fs::create_dir_all(&root).expect("create sandbox root");

        sys.set_storage_root(&root).expect("set root");
        let uid = sys.xuser_get_id(&rec);
        assert_eq!(uid, DEFAULT_LOCAL_USER_ID);

        let prov = sys
            .initialize_storage_provider(uid, "00000000-0000-0000-0000-000012345678", &rec)
            .expect("init provider");
        let cont = sys
            .create_container(prov, "slot0", &rec)
            .expect("create container");

        let payload = b"checkpoint-state-v1-bytes".to_vec();
        assert_eq!(
            sys.write_blob(cont, "profile.bin", &payload, &rec)
                .expect("write blob"),
            payload.len()
        );
        assert_eq!(
            sys.read_blob(cont, "profile.bin", &rec).expect("read blob"),
            payload
        );
        assert_eq!(
            sys.list_blobs(cont).expect("list blobs"),
            vec!["profile.bin".to_owned()]
        );

        // Traversal / absolute / separator escapes must all be denied cleanly.
        for bad in [
            "",
            ".",
            "..",
            "../outside.bin",
            "..\\outside.bin",
            "sub/file.bin",
            "sub\\file.bin",
            "/etc/passwd",
            "C:\\Windows\\win.ini",
            "\\\\server\\share\\x",
            "bad\0name",
        ] {
            assert!(
                sys.write_blob(cont, bad, b"x", &rec).is_err(),
                "must reject blob `{bad}`"
            );
            assert!(
                sys.create_container(prov, bad, &rec).is_err(),
                "must reject container `{bad}`"
            );
        }

        assert!(sys.delete_blob(cont, "profile.bin", &rec).expect("delete"));
        assert!(sys.list_blobs(cont).expect("list empty").is_empty());
        sys.close_container(cont, &rec).expect("close container");
        sys.close_provider(prov, &rec).expect("close provider");
        assert_eq!(rec.snapshot(32).rows_lost, 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn win64_boot_topology_env_command_line_and_rtl_lookup_function_entry() {
        let rec = test_recorder();
        let next_id = Arc::new(AtomicU64::new(100));
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        let sys = SysServicesRuntime::new(next_id, threading);

        let info = sys.get_system_info(&rec);
        assert_eq!(info.processor_architecture, PROCESSOR_ARCHITECTURE_AMD64);
        assert_eq!(info.page_size, 4096);
        assert_eq!(info.allocation_granularity, 65_536);
        assert!(info.number_of_processors >= 1);
        let raw_info = info.to_win64_bytes();
        assert_eq!(u32::from_le_bytes(raw_info[4..8].try_into().unwrap()), 4096);

        let topo =
            sys.get_logical_processor_information_ex(LogicalProcessorRelation::ProcessorCore, &rec);
        assert_eq!(topo.logical_processors, info.number_of_processors);
        let topo_bytes = topo.to_win64_bytes();
        assert_eq!(topo_bytes.len(), 48);
        assert_eq!(u16::from_le_bytes([topo_bytes[30], topo_bytes[31]]), 1);
        assert_eq!(
            u64::from_le_bytes(topo_bytes[32..40].try_into().unwrap()),
            info.active_processor_mask
        );
        let topo_all =
            sys.get_logical_processor_information_ex(LogicalProcessorRelation::All, &rec);
        assert!(topo_all.to_win64_bytes().len() > 48);
        let proc_num = sys.get_current_processor_number_ex(&rec);
        assert_eq!(proc_num.group, 0);
        assert!(u32::from(proc_num.number) < info.number_of_processors.max(1));

        let ft = sys.get_system_time_as_file_time(&rec);
        let ft_precise = sys.get_system_time_precise_as_file_time(&rec);
        assert!(ft > WINDOWS_TO_UNIX_EPOCH_100NS);
        assert!(ft_precise >= ft);
        let c0 = sys.query_thread_cycle_time(u64::MAX - 1, &rec);
        let c1 = sys.query_thread_cycle_time(u64::MAX - 1, &rec);
        assert!(c1 > c0);
        assert!(!sys.is_debugger_present(&rec));
        sys.output_debug_string(false, "[al] boot diag A", &rec);
        sys.output_debug_string(true, "[al] boot diag W", &rec);
        assert_eq!(
            sys.recent_debug_strings(),
            vec!["[al] boot diag A".to_owned(), "[al] boot diag W".to_owned()]
        );

        sys.set_command_line("\"T:\\bin\\guest.exe\" --profile=boot");
        assert!(sys.get_command_line(true, &rec).contains("--profile=boot"));
        sys.set_sandbox_env_var("AL_TEST_FLAG", "enabled");
        assert_eq!(
            sys.get_environment_variable("al_test_flag", true, &rec)
                .as_deref(),
            Some("enabled")
        );
        assert!(sys.flush_instruction_cache(u64::MAX, 0x1_4000_1000, 64, &rec));

        // Register .pdata functions out of order and verify binary-search lookup
        sys.register_unwind_table(
            0x1_4010_0000,
            0x10_000,
            vec![
                RuntimeFunction {
                    begin_rva: 0x2000,
                    end_rva: 0x2080,
                    unwind_info_rva: 0x4020,
                },
                RuntimeFunction {
                    begin_rva: 0x1000,
                    end_rva: 0x1040,
                    unwind_info_rva: 0x4000,
                },
            ],
        );
        let hit = sys
            .rtl_lookup_function_entry(0x1_4010_2030, &rec)
            .expect("pc inside registered function resolves");
        assert_eq!(hit.0, 0x1_4010_0000);
        assert_eq!(hit.1.begin_rva, 0x2000);
        assert!(sys.rtl_lookup_function_entry(0x1_4010_1800, &rec).is_none());
    }
}
