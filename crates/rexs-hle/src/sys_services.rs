//! Win64 / GDK high-resolution monotonic timers, kernel waitable sync forwarding,
//! local user identity, and strictly sandboxed persistent container storage shims.
// Spec: https://learn.microsoft.com/en-us/windows/win32/sysinfo/acquiring-high-resolution-time-stamps
// Spec: https://learn.microsoft.com/en-us/windows/win32/sync/synchronization-functions

use crate::threading::ThreadingRuntime;
use rexs_core::{
    ErrorKind, FlightRecorder, HleCallDisposition, RexsError, SubsystemDomain, TelemetryValue,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const KERNEL32_DLL: &str = "KERNEL32.dll";
const XGAMERUNTIME_DLL: &str = "xgameruntime.dll";

/// Standard Win64 hardware QPC tick frequency (`10 MHz` = 100 ns resolution).
pub const WIN32_QPC_FREQUENCY_HZ: u64 = 10_000_000;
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
            last_qpc: AtomicU64::new(1),
            last_tick_ms: AtomicU64::new(0),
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
        // 10 MHz = 1 tick per 100 ns; floor at 1 so counter is always non-zero.
        let raw_ticks = ((elapsed_ns / 100) as u64).max(1);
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
        let raw_ms = self.epoch.elapsed().as_millis() as u64;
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
}

impl SysServicesRuntime {
    /// Creates a new `SysServicesRuntime` sharing the runtime's handle allocator and
    /// `ThreadingRuntime` waitable-object table.
    #[must_use]
    pub fn new(next_handle: Arc<AtomicU64>, threading: Arc<ThreadingRuntime>) -> Self {
        Self {
            clock: MonotonicClock::new(),
            threading,
            next_handle,
            user_id: AtomicU64::new(DEFAULT_LOCAL_USER_ID),
            storage_root: Mutex::new(None),
            providers: Mutex::new(BTreeMap::new()),
            containers: Mutex::new(BTreeMap::new()),
        }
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
    ) -> Result<u64, RexsError> {
        self.threading
            .create_semaphore(initial_count, maximum_count, recorder)
    }

    pub fn release_semaphore(
        &self,
        handle: u64,
        release_count: i32,
        recorder: &FlightRecorder,
    ) -> Result<i32, RexsError> {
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
    pub fn set_user_id(&self, user_id: u64) -> Result<(), RexsError> {
        if user_id == 0 {
            return Err(RexsError::invalid_input(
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
    pub fn set_storage_root(&self, root: impl AsRef<Path>) -> Result<PathBuf, RexsError> {
        let canonical = fs::canonicalize(root.as_ref()).map_err(|err| {
            RexsError::new(
                ErrorKind::InvalidInput,
                "hle::sys_services",
                format!(
                    "failed to canonicalize storage sandbox root `{}`: {err}",
                    root.as_ref().display()
                ),
            )
        })?;
        if !canonical.is_dir() {
            return Err(RexsError::invalid_input(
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
    ) -> Result<StorageProviderHandle, RexsError> {
        let root = self
            .storage_root
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| {
                RexsError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    "storage sandbox root is not configured",
                )
            })?;
        let safe_scid = validate_safe_segment(scid, "scid")?;
        let user_seg = format!("user_{user_id:016x}");
        let provider_dir = ensure_jailed_subdir(&root, &[&user_seg, safe_scid])?;

        let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                id,
                StorageProviderState {
                    user_id,
                    scid: safe_scid.to_owned(),
                    provider_dir,
                },
            );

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
    ) -> Result<StorageContainerHandle, RexsError> {
        let root = self.require_storage_root()?;
        let prov_dir = {
            let guard = self
                .providers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let p = guard.get(&provider.0).ok_or_else(|| {
                RexsError::invalid_input(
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

        let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.containers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                id,
                StorageContainerState {
                    provider,
                    name: safe_container.to_owned(),
                    container_dir,
                },
            );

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
    ) -> Result<usize, RexsError> {
        let (root, c_dir) = self.resolve_container_dir(container)?;
        let safe_blob = validate_safe_segment(blob_name, "blob")?;
        let target = resolve_jailed_file_path(&root, &c_dir, safe_blob, false)?;
        fs::write(&target, data).map_err(|err| {
            RexsError::new(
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
    ) -> Result<Vec<u8>, RexsError> {
        let (root, c_dir) = self.resolve_container_dir(container)?;
        let safe_blob = validate_safe_segment(blob_name, "blob")?;
        let target = resolve_jailed_file_path(&root, &c_dir, safe_blob, true)?;
        let bytes = fs::read(&target).map_err(|err| {
            RexsError::new(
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
    ) -> Result<bool, RexsError> {
        let (root, c_dir) = self.resolve_container_dir(container)?;
        let safe_blob = validate_safe_segment(blob_name, "blob")?;
        let target = resolve_jailed_file_path(&root, &c_dir, safe_blob, false)?;
        let removed = if target.exists() {
            let canonical_target = fs::canonicalize(&target).map_err(|err| {
                RexsError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    format!("failed to canonicalize blob `{safe_blob}`: {err}"),
                )
            })?;
            if !canonical_target.starts_with(&root) {
                return Err(RexsError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    "symlink escape outside storage sandbox blocked",
                ));
            }
            fs::remove_file(&canonical_target).map_err(|err| {
                RexsError::new(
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
    pub fn list_blobs(&self, container: StorageContainerHandle) -> Result<Vec<String>, RexsError> {
        let (_root, c_dir) = self.resolve_container_dir(container)?;
        let entries = fs::read_dir(&c_dir).map_err(|err| {
            RexsError::new(
                ErrorKind::BackendFailure,
                "hle::sys_services",
                format!("failed to list container `{}`: {err}", c_dir.display()),
            )
        })?;
        let mut names = Vec::new();
        for entry in entries.filter_map(Result::ok) {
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
    ) -> Result<(), RexsError> {
        let removed = self
            .containers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&container.0)
            .is_some();
        if !removed {
            return Err(RexsError::invalid_input(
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
    ) -> Result<(), RexsError> {
        let removed = self
            .providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&provider.0)
            .is_some();
        if !removed {
            return Err(RexsError::invalid_input(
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

    fn require_storage_root(&self) -> Result<PathBuf, RexsError> {
        self.storage_root
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .ok_or_else(|| {
                RexsError::new(
                    ErrorKind::PolicyViolation,
                    "hle::sys_services",
                    "storage sandbox root is not configured",
                )
            })
    }

    fn resolve_container_dir(
        &self,
        container: StorageContainerHandle,
    ) -> Result<(PathBuf, PathBuf), RexsError> {
        let root = self.require_storage_root()?;
        let guard = self
            .containers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let c = guard.get(&container.0).ok_or_else(|| {
            RexsError::invalid_input(
                "hle::sys_services",
                format!("unknown StorageContainerHandle 0x{:x}", container.0),
            )
        })?;
        let _ = &c.name;
        if !c.container_dir.starts_with(&root) {
            return Err(RexsError::new(
                ErrorKind::PolicyViolation,
                "hle::sys_services",
                "container path outside storage sandbox root",
            ));
        }
        Ok((root, c.container_dir.clone()))
    }
}

fn validate_safe_segment<'a>(segment: &'a str, label: &str) -> Result<&'a str, RexsError> {
    if segment.is_empty() || segment == "." || segment == ".." {
        return Err(RexsError::new(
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
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("unsafe traversal/separator in {label} `{segment}` rejected"),
        ));
    }
    Ok(segment)
}

fn ensure_jailed_subdir(root: &Path, segments: &[&str]) -> Result<PathBuf, RexsError> {
    let mut cur = root.to_path_buf();
    for seg in segments {
        cur = ensure_jailed_child(root, &cur, seg)?;
    }
    Ok(cur)
}

fn ensure_jailed_child(root: &Path, parent: &Path, child: &str) -> Result<PathBuf, RexsError> {
    let candidate = parent.join(child);
    fs::create_dir_all(&candidate).map_err(|err| {
        RexsError::new(
            ErrorKind::BackendFailure,
            "hle::sys_services",
            format!(
                "failed to create sandbox subdir `{}`: {err}",
                candidate.display()
            ),
        )
    })?;
    let canonical = fs::canonicalize(&candidate).map_err(|err| {
        RexsError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("failed to canonicalize `{}`: {err}", candidate.display()),
        )
    })?;
    if !canonical.starts_with(root) {
        return Err(RexsError::new(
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
) -> Result<PathBuf, RexsError> {
    let canonical_parent = fs::canonicalize(container_dir).map_err(|err| {
        RexsError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            format!("container directory invalid: {err}"),
        )
    })?;
    if !canonical_parent.starts_with(root) {
        return Err(RexsError::new(
            ErrorKind::PolicyViolation,
            "hle::sys_services",
            "container directory outside sandbox root",
        ));
    }
    let target = canonical_parent.join(blob_name);
    if must_exist || target.exists() {
        let canonical_file = fs::canonicalize(&target).map_err(|err| {
            RexsError::new(
                ErrorKind::InvalidInput,
                "hle::sys_services",
                format!("blob `{blob_name}` missing or inaccessible: {err}"),
            )
        })?;
        if !canonical_file.starts_with(root) {
            return Err(RexsError::new(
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
    use rexs_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::sync::Barrier;
    use std::thread;
    use std::time::Duration;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "test-sys-services",
            "ReXS",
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
            "rexs_sys_storage_test_{}_{}",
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
}
