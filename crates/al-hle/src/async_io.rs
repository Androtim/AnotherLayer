//! Thread-pooled Win32 async overlapped file I/O and I/O Completion Port (IOCP) runtime.
//!
//! Implements `CreateIoCompletionPort`, `GetQueuedCompletionStatus`, `ReadFileOverlapped`,
//! `CancelIoEx`, and `GetOverlappedResult` layered strictly over [`VfsRouter`] so every
//! async read stays jailed inside explicitly mounted sandbox directories.
// Spec: https://learn.microsoft.com/en-us/windows/win32/fileio/i-o-completion-ports
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/ioapiset/nf-ioapiset-cancelioex

use crate::threading::{ThreadingRuntime, INFINITE};
use crate::vfs::{VfsHandle, VfsRouter};
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const ERROR_SUCCESS: u32 = 0;
pub const ERROR_INVALID_HANDLE: u32 = 6;
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_HANDLE_EOF: u32 = 38;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const WAIT_TIMEOUT: u32 = 258;
pub const ERROR_ABANDONED_WAIT_0: u32 = 735;
pub const ERROR_OPERATION_ABORTED: u32 = 995;
pub const ERROR_IO_INCOMPLETE: u32 = 996;
pub const ERROR_IO_PENDING: u32 = 997;
pub const ERROR_NOT_FOUND: u32 = 1168;
pub const INVALID_HANDLE_VALUE: u64 = u64::MAX;

const ASYNC_READ_CHUNK_BYTES: usize = 16 * 1024;
const DEFAULT_IO_WORKERS: usize = 4;
const MAX_IOCP_CONCURRENCY: usize = 64;
/// Maximum number of open IOCP handles permitted concurrently per manager.
pub const MAX_IOCP_PORTS: usize = 1_024;
/// Maximum queued completion packets retained per completion port.
pub const MAX_IOCP_QUEUE_LEN: usize = 8_192;
/// Maximum retained/pending overlapped I/O request records per manager.
pub const MAX_PENDING_IO_REQUESTS: usize = 4_096;
/// Maximum byte length allowed for a single overlapped read request (64 MiB).
pub const MAX_OVERLAPPED_READ_BYTES: usize = 64 * 1024 * 1024;

fn clamp_iocp_concurrency(requested: u32, fallback_workers: usize) -> u32 {
    if requested == 0 {
        u32::try_from(fallback_workers.clamp(1, MAX_IOCP_CONCURRENCY)).unwrap_or(1)
    } else {
        requested.min(MAX_IOCP_CONCURRENCY as u32)
    }
}

/// Opaque Win64-compatible I/O Completion Port handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IoCompletionPortHandle(pub u64);

/// Opaque identifier for an individual `ReadFileOverlapped` operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OverlappedRequestId(pub u64);

/// Lifecycle state of an overlapped I/O request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlappedIoStatus {
    Pending,
    Completed,
    Canceled,
    Failed,
}

/// Completion packet dequeued via `GetQueuedCompletionStatus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedCompletionStatus {
    pub completion_key: u64,
    pub overlapped_ptr: u64,
    pub request_id: OverlappedRequestId,
    pub bytes_transferred: u32,
    pub error_code: u32,
    pub data: Vec<u8>,
}

/// Status & payload returned by `GetOverlappedResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlappedResult {
    pub request_id: OverlappedRequestId,
    pub completed: bool,
    pub bytes_transferred: u32,
    pub error_code: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Default)]
struct IocpPortInner {
    closed: bool,
    queue: VecDeque<QueuedCompletionStatus>,
}

#[derive(Debug)]
struct IocpPortState {
    max_concurrent_threads: u32,
    inner: Mutex<IocpPortInner>,
    cv: Condvar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IocpPushResult {
    Pushed,
    Closed,
    QueueFull,
}

impl IocpPortState {
    fn new(max_concurrent_threads: u32) -> Self {
        Self {
            max_concurrent_threads,
            inner: Mutex::new(IocpPortInner::default()),
            cv: Condvar::new(),
        }
    }

    fn push(&self, pkt: QueuedCompletionStatus) -> IocpPushResult {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.closed {
            return IocpPushResult::Closed;
        }
        if guard.queue.len() >= MAX_IOCP_QUEUE_LEN {
            return IocpPushResult::QueueFull;
        }
        guard.queue.push_back(pkt);
        self.cv.notify_one();
        IocpPushResult::Pushed
    }

    fn close(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.closed = true;
        guard.queue.clear();
        self.cv.notify_all();
    }
}

#[derive(Debug)]
struct RequestInner {
    status: OverlappedIoStatus,
    bytes_transferred: u32,
    error_code: u32,
    data: Vec<u8>,
}

#[derive(Debug)]
struct OverlappedRequestState {
    id: OverlappedRequestId,
    file_handle: VfsHandle,
    issuer_thread_id: thread::ThreadId,
    overlapped_ptr: u64,
    event_handle: Option<u64>,
    canceled: AtomicBool,
    inner: Mutex<RequestInner>,
    cv: Condvar,
}

impl OverlappedRequestState {
    fn new(
        id: OverlappedRequestId,
        file_handle: VfsHandle,
        overlapped_ptr: u64,
        event_handle: Option<u64>,
    ) -> Self {
        Self {
            id,
            file_handle,
            issuer_thread_id: thread::current().id(),
            overlapped_ptr,
            event_handle,
            canceled: AtomicBool::new(false),
            inner: Mutex::new(RequestInner {
                status: OverlappedIoStatus::Pending,
                bytes_transferred: 0,
                error_code: ERROR_IO_PENDING,
                data: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }
}

struct AsyncReadTask {
    request: Arc<OverlappedRequestState>,
    host_path: PathBuf,
    file_size: u64,
    offset: u64,
    max_bytes: usize,
    port: Option<(Arc<IocpPortState>, u64)>,
    recorder: FlightRecorder,
}

#[derive(Default)]
struct WorkQueueInner {
    shutdown: bool,
    #[cfg(test)]
    paused: bool,
    tasks: VecDeque<AsyncReadTask>,
}

#[cfg(test)]
#[inline]
fn queue_is_paused(q: &WorkQueueInner) -> bool {
    q.paused
}

#[cfg(not(test))]
#[inline]
fn queue_is_paused(_q: &WorkQueueInner) -> bool {
    false
}

/// Thread-safe Win32 IOCP + Async Overlapped I/O runtime layered strictly over [`VfsRouter`].
pub struct AsyncIoManager {
    next_handle: Arc<AtomicU64>,
    ports: Mutex<BTreeMap<u64, Arc<IocpPortState>>>,
    file_ports: Mutex<BTreeMap<VfsHandle, (IoCompletionPortHandle, u64)>>,
    requests: Mutex<BTreeMap<u64, Arc<OverlappedRequestState>>>,
    active_requests: Arc<AtomicUsize>,
    live_worker_threads: Arc<AtomicUsize>,
    threading: Arc<ThreadingRuntime>,
    work_queue: Arc<(Mutex<WorkQueueInner>, Condvar)>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    exiting: AtomicBool,
}

impl std::fmt::Debug for AsyncIoManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncIoManager")
            .field("open_ports", &self.open_port_count())
            .field("active_requests", &self.active_request_count())
            .field("live_workers", &self.live_worker_count())
            .finish()
    }
}

impl AsyncIoManager {
    /// Creates an [`AsyncIoManager`] backed by `DEFAULT_IO_WORKERS` worker threads.
    #[must_use]
    pub fn new(next_handle: Arc<AtomicU64>, threading: Arc<ThreadingRuntime>) -> Self {
        Self::with_workers(next_handle, threading, DEFAULT_IO_WORKERS)
    }

    /// Creates an [`AsyncIoManager`] with an explicit worker thread count (`>= 1`).
    #[must_use]
    pub fn with_workers(
        next_handle: Arc<AtomicU64>,
        threading: Arc<ThreadingRuntime>,
        worker_count: usize,
    ) -> Self {
        let count = worker_count.clamp(1, MAX_IOCP_CONCURRENCY);
        let work_queue = Arc::new((Mutex::new(WorkQueueInner::default()), Condvar::new()));
        let active_requests = Arc::new(AtomicUsize::new(0));
        let live_worker_threads = Arc::new(AtomicUsize::new(0));
        let mut workers = Vec::with_capacity(count);

        for idx in 0..count {
            let q = Arc::clone(&work_queue);
            let th = Arc::clone(&threading);
            let active = Arc::clone(&active_requests);
            let live = Arc::clone(&live_worker_threads);
            live.fetch_add(1, Ordering::AcqRel);
            let handle = thread::Builder::new()
                .name(format!("al-hle-iocp-{idx}"))
                .spawn(move || worker_loop(q, th, active, live))
                .expect("spawn al-hle async I/O worker");
            workers.push(handle);
        }

        Self {
            next_handle,
            ports: Mutex::new(BTreeMap::new()),
            file_ports: Mutex::new(BTreeMap::new()),
            requests: Mutex::new(BTreeMap::new()),
            active_requests,
            live_worker_threads,
            threading,
            work_queue,
            workers: Mutex::new(workers),
            exiting: AtomicBool::new(false),
        }
    }

    /// Signals process-wide exit so any thread blocked in IOCP waits wakes immediately.
    pub fn signal_process_exit(&self) {
        self.exiting.store(true, Ordering::Release);
        let ports: Vec<Arc<IocpPortState>> = self
            .ports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for port in ports {
            let _g = port
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            port.cv.notify_all();
        }
        let reqs: Vec<Arc<OverlappedRequestState>> = self
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for req in reqs {
            let _g = req
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            req.cv.notify_all();
        }
    }

    /// Reports whether process-wide exit has been signaled.
    #[must_use]
    pub fn is_process_exiting(&self) -> bool {
        self.exiting.load(Ordering::Acquire)
    }

    /// Number of currently open IOCP handles.
    #[must_use]
    pub fn open_port_count(&self) -> usize {
        self.ports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of currently pending (in-flight or queued) overlapped requests.
    #[must_use]
    pub fn active_request_count(&self) -> usize {
        self.active_requests.load(Ordering::Acquire)
    }

    /// Number of tracked overlapped request records currently retained.
    #[must_use]
    pub fn retained_request_count(&self) -> usize {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of currently live worker threads owned by this manager.
    #[must_use]
    pub fn live_worker_count(&self) -> usize {
        self.live_worker_threads.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn set_workers_paused(&self, paused: bool) {
        let (lock, cv) = &*self.work_queue;
        let mut q = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.paused = paused;
        if !paused {
            cv.notify_all();
        }
    }

    /// Returns the clamped concurrency limit configured on an open completion port.
    pub fn port_concurrency(&self, port: IoCompletionPortHandle) -> Result<u32, AlError> {
        Ok(self.lookup_port(port)?.max_concurrent_threads)
    }

    /// Win32 `CreateIoCompletionPort` shim.
    ///
    /// - When `existing_port` is `None`, allocates a new completion port.
    /// - When `file_handle` is `Some(fh)`, validates `fh` inside `vfs` and associates it
    ///   with the completion port using `completion_key`.
    pub fn create_io_completion_port(
        &self,
        vfs: &VfsRouter,
        file_handle: Option<VfsHandle>,
        existing_port: Option<IoCompletionPortHandle>,
        completion_key: u64,
        number_of_concurrent_threads: u32,
        recorder: &FlightRecorder,
    ) -> Result<IoCompletionPortHandle, AlError> {
        let valid_fh = match file_handle {
            Some(fh) if fh.0 != INVALID_HANDLE_VALUE => {
                let _ = vfs.resolve_open_handle(fh)?;
                Some(fh)
            }
            _ => None,
        };

        // Per Win32 spec, an existing completion port cannot be passed with INVALID_HANDLE_VALUE.
        // Callers passing `file_handle: None` with `existing_port: Some(...)` have already
        // validated a non-VFS handle externally (e.g. Winsock socket or named pipe in al-runtime).
        if existing_port.is_some()
            && matches!(file_handle, Some(fh) if fh.0 == INVALID_HANDLE_VALUE)
        {
            return Err(AlError::invalid_input(
                "hle::async_io",
                format!(
                    "CreateIoCompletionPort requires a valid file handle when existing_port is specified (ERROR_INVALID_PARAMETER={ERROR_INVALID_PARAMETER})"
                ),
            ));
        }

        let concurrency = clamp_iocp_concurrency(
            number_of_concurrent_threads,
            self.live_worker_count().max(1),
        );

        let port_handle = {
            let mut ports = self
                .ports
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let port_h = match existing_port {
                Some(existing) => {
                    if existing.0 == 0
                        || existing.0 == INVALID_HANDLE_VALUE
                        || !ports.contains_key(&existing.0)
                    {
                        return Err(AlError::invalid_input(
                            "hle::async_io",
                            format!(
                                "unknown IoCompletionPortHandle {} (ERROR_INVALID_HANDLE={ERROR_INVALID_HANDLE})",
                                existing.0
                            ),
                        ));
                    }
                    existing
                }
                None => {
                    if ports.len() >= MAX_IOCP_PORTS {
                        return Err(AlError::new(
                            ErrorKind::PolicyViolation,
                            "hle::async_io",
                            format!(
                                "IOCP handle cap ({MAX_IOCP_PORTS}) reached (ERROR_NOT_ENOUGH_MEMORY={ERROR_NOT_ENOUGH_MEMORY})"
                            ),
                        ));
                    }
                    let id = loop {
                        let candidate = self.next_handle.fetch_add(1, Ordering::Relaxed);
                        if candidate != 0
                            && candidate != INVALID_HANDLE_VALUE
                            && !ports.contains_key(&candidate)
                        {
                            break candidate;
                        }
                    };
                    let port = IoCompletionPortHandle(id);
                    ports.insert(id, Arc::new(IocpPortState::new(concurrency)));
                    port
                }
            };

            // Lock order is strictly `ports` -> `file_ports` to prevent associate/close races.
            if let Some(fh) = valid_fh {
                let mut map = self
                    .file_ports
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some((prev_port, _)) = map.get(&fh) {
                    if *prev_port != port_h {
                        if existing_port.is_none() {
                            ports.remove(&port_h.0);
                        }
                        return Err(AlError::new(
                            ErrorKind::PolicyViolation,
                            "hle::async_io",
                            format!(
                                "VFS handle {} already associated with IOCP {}",
                                fh.0, prev_port.0
                            ),
                        ));
                    }
                }
                map.insert(fh, (port_h, completion_key));
            }
            port_h
        };

        recorder.record_hle_call(
            "KERNEL32.dll",
            "CreateIoCompletionPort",
            HleCallDisposition::Handled,
        );
        Ok(port_handle)
    }

    /// Posts a synthetic completion packet onto an open IOCP (`PostQueuedCompletionStatus`).
    pub fn post_queued_completion_status(
        &self,
        port: IoCompletionPortHandle,
        bytes_transferred: u32,
        completion_key: u64,
        overlapped_ptr: u64,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let port_state = self.lookup_port(port)?;
        match port_state.push(QueuedCompletionStatus {
            completion_key,
            overlapped_ptr,
            request_id: OverlappedRequestId(0),
            bytes_transferred,
            error_code: ERROR_SUCCESS,
            data: Vec::new(),
        }) {
            IocpPushResult::Pushed => {}
            IocpPushResult::Closed => {
                return Err(AlError::invalid_input(
                    "hle::async_io",
                    format!(
                        "IoCompletionPortHandle {} closed (ERROR_ABANDONED_WAIT_0={ERROR_ABANDONED_WAIT_0})",
                        port.0
                    ),
                ));
            }
            IocpPushResult::QueueFull => {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::async_io",
                    format!(
                        "IoCompletionPortHandle {} completion queue full (cap={MAX_IOCP_QUEUE_LEN}, ERROR_NOT_ENOUGH_MEMORY={ERROR_NOT_ENOUGH_MEMORY})",
                        port.0
                    ),
                ));
            }
        }
        recorder.record_hle_call(
            "KERNEL32.dll",
            "PostQueuedCompletionStatus",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    /// Queues an asynchronous overlapped read strictly over an open [`VfsHandle`].
    #[allow(clippy::too_many_arguments)]
    pub fn read_file_overlapped(
        &self,
        vfs: &VfsRouter,
        handle: VfsHandle,
        offset: u64,
        max_bytes: usize,
        overlapped_ptr: u64,
        event_handle: Option<u64>,
        recorder: &FlightRecorder,
    ) -> Result<OverlappedRequestId, AlError> {
        let start = Instant::now();
        if self.exiting.load(Ordering::Acquire) {
            return Err(AlError::new(
                ErrorKind::Io,
                "hle::async_io",
                "AsyncIoManager is exiting",
            ));
        }
        if max_bytes > MAX_OVERLAPPED_READ_BYTES {
            return Err(AlError::invalid_input(
                "hle::async_io",
                format!(
                    "ReadFileOverlapped max_bytes {max_bytes} exceeds cap {MAX_OVERLAPPED_READ_BYTES} (ERROR_INVALID_PARAMETER={ERROR_INVALID_PARAMETER})"
                ),
            ));
        }
        let max_bytes_u64 = u64::try_from(max_bytes).map_err(|_| {
            AlError::invalid_input(
                "hle::async_io",
                format!("ReadFileOverlapped max_bytes overflow (ERROR_INVALID_PARAMETER={ERROR_INVALID_PARAMETER})"),
            )
        })?;
        if offset.checked_add(max_bytes_u64).is_none() {
            return Err(AlError::invalid_input(
                "hle::async_io",
                format!(
                    "ReadFileOverlapped offset {offset} + max_bytes {max_bytes} overflows u64 (ERROR_INVALID_PARAMETER={ERROR_INVALID_PARAMETER})"
                ),
            ));
        }
        let (host_path, file_size) = vfs.resolve_open_handle(handle)?;

        let associated_port = {
            let map = self
                .file_ports
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.get(&handle).copied()
        };
        let port_state = if let Some((port_h, key)) = associated_port {
            self.ports
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&port_h.0)
                .cloned()
                .map(|p| (p, key))
        } else {
            None
        };

        let (req_id, req) = {
            let mut reqs = self
                .requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if reqs.len() >= MAX_PENDING_IO_REQUESTS {
                return Err(AlError::new(
                    ErrorKind::PolicyViolation,
                    "hle::async_io",
                    format!(
                        "retained overlapped request cap ({MAX_PENDING_IO_REQUESTS}) reached (ERROR_NOT_ENOUGH_MEMORY={ERROR_NOT_ENOUGH_MEMORY})"
                    ),
                ));
            }
            let id = loop {
                let candidate = self.next_handle.fetch_add(1, Ordering::Relaxed);
                if candidate != 0
                    && candidate != INVALID_HANDLE_VALUE
                    && !reqs.contains_key(&candidate)
                {
                    break candidate;
                }
            };
            let req_id = OverlappedRequestId(id);
            let req = Arc::new(OverlappedRequestState::new(
                req_id,
                handle,
                overlapped_ptr,
                event_handle,
            ));
            reqs.insert(req_id.0, Arc::clone(&req));
            (req_id, req)
        };
        self.active_requests.fetch_add(1, Ordering::AcqRel);

        {
            let (lock, cv) = &*self.work_queue;
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if q.shutdown || q.tasks.len() >= MAX_PENDING_IO_REQUESTS {
                let is_shutdown = q.shutdown;
                drop(q);
                self.active_requests.fetch_sub(1, Ordering::AcqRel);
                self.requests
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&req_id.0);
                return Err(if is_shutdown {
                    AlError::new(
                        ErrorKind::Io,
                        "hle::async_io",
                        "AsyncIoManager is shutting down",
                    )
                } else {
                    AlError::new(
                        ErrorKind::PolicyViolation,
                        "hle::async_io",
                        format!(
                            "async I/O work queue cap ({MAX_PENDING_IO_REQUESTS}) reached (ERROR_NOT_ENOUGH_MEMORY={ERROR_NOT_ENOUGH_MEMORY})"
                        ),
                    )
                });
            }
            q.tasks.push_back(AsyncReadTask {
                request: req,
                host_path,
                file_size,
                offset,
                max_bytes,
                port: port_state,
                recorder: recorder.clone(),
            });
            cv.notify_one();
        }

        recorder.record_hle_call(
            "KERNEL32.dll",
            "ReadFileOverlapped",
            HleCallDisposition::Handled,
        );
        let mut fields = BTreeMap::new();
        fields.insert("handle".to_owned(), TelemetryValue::U64(handle.0));
        fields.insert("request_id".to_owned(), TelemetryValue::U64(req_id.0));
        fields.insert("offset".to_owned(), TelemetryValue::U64(offset));
        fields.insert(
            "max_bytes".to_owned(),
            TelemetryValue::U64(max_bytes as u64),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.async_io_submit",
            Some(start.elapsed().as_micros() as u64),
            format!(
                "ReadFileOverlapped(handle={}, off={offset}, len={max_bytes}) -> id={}",
                handle.0, req_id.0
            ),
            fields,
        );
        Ok(req_id)
    }

    /// Dequeues a single completed packet from `port` (`GetQueuedCompletionStatus` shim).
    pub fn get_queued_completion_status(
        &self,
        port: IoCompletionPortHandle,
        timeout_ms: u32,
        recorder: &FlightRecorder,
    ) -> Result<Option<QueuedCompletionStatus>, AlError> {
        Ok(self
            .dequeue_completion_packets(port, 1, timeout_ms, "GetQueuedCompletionStatus", recorder)?
            .into_iter()
            .next())
    }

    /// Batch-dequeues up to `max_entries` completed packets from `port` (`GetQueuedCompletionStatusEx` shim).
    pub fn get_queued_completion_status_ex(
        &self,
        port: IoCompletionPortHandle,
        max_entries: usize,
        timeout_ms: u32,
        recorder: &FlightRecorder,
    ) -> Result<Vec<QueuedCompletionStatus>, AlError> {
        if max_entries == 0 {
            return Err(AlError::invalid_input(
                "hle::async_io",
                "GetQueuedCompletionStatusEx requires max_entries >= 1",
            ));
        }
        self.dequeue_completion_packets(
            port,
            max_entries.min(MAX_IOCP_QUEUE_LEN),
            timeout_ms,
            "GetQueuedCompletionStatusEx",
            recorder,
        )
    }

    fn dequeue_completion_packets(
        &self,
        port: IoCompletionPortHandle,
        max_entries: usize,
        timeout_ms: u32,
        api_name: &str,
        recorder: &FlightRecorder,
    ) -> Result<Vec<QueuedCompletionStatus>, AlError> {
        let port_state = self.lookup_port(port)?;
        let deadline = if timeout_ms == INFINITE {
            None
        } else {
            Instant::now().checked_add(Duration::from_millis(u64::from(timeout_ms)))
        };

        let mut guard = port_state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        loop {
            if self.exiting.load(Ordering::Acquire) {
                drop(guard);
                return Ok(Vec::new());
            }
            if !guard.queue.is_empty() {
                let take = guard.queue.len().min(max_entries);
                let out: Vec<QueuedCompletionStatus> = guard.queue.drain(..take).collect();
                drop(guard);
                recorder.record_hle_call("KERNEL32.dll", api_name, HleCallDisposition::Handled);
                return Ok(out);
            }
            if guard.closed {
                return Err(AlError::invalid_input(
                    "hle::async_io",
                    format!(
                        "IoCompletionPortHandle {} closed (ERROR_ABANDONED_WAIT_0={ERROR_ABANDONED_WAIT_0})",
                        port.0
                    ),
                ));
            }
            if timeout_ms == 0 {
                drop(guard);
                recorder.record_hle_call("KERNEL32.dll", api_name, HleCallDisposition::Handled);
                return Ok(Vec::new());
            }
            match deadline {
                None => {
                    guard = port_state
                        .cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        drop(guard);
                        recorder.record_hle_call(
                            "KERNEL32.dll",
                            api_name,
                            HleCallDisposition::Handled,
                        );
                        return Ok(Vec::new());
                    }
                    let (g, res) = port_state
                        .cv
                        .wait_timeout(guard, dl - now)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard = g;
                    if res.timed_out() && guard.queue.is_empty() {
                        drop(guard);
                        recorder.record_hle_call(
                            "KERNEL32.dll",
                            api_name,
                            HleCallDisposition::Handled,
                        );
                        return Ok(Vec::new());
                    }
                }
            }
        }
    }

    /// Cancels pending overlapped I/O issued by the calling thread on `handle` (`CancelIo` shim).
    pub fn cancel_io(&self, handle: VfsHandle, recorder: &FlightRecorder) -> Result<u32, AlError> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(AlError::invalid_input(
                "hle::async_io",
                format!(
                    "CancelIo invalid file handle {} (ERROR_INVALID_HANDLE={ERROR_INVALID_HANDLE})",
                    handle.0
                ),
            ));
        }
        let caller = thread::current().id();
        let port_state = self.lookup_file_port_state(handle);
        let matching: Vec<Arc<OverlappedRequestState>> = {
            let reqs = self
                .requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            reqs.values()
                .filter(|r| r.file_handle == handle && r.issuer_thread_id == caller)
                .cloned()
                .collect()
        };

        let mut canceled_count = 0u32;
        for req in matching {
            req.canceled.store(true, Ordering::Release);
            if finalize_request(
                &req,
                port_state.as_ref().map(|(p, k)| (p, *k)),
                &self.threading,
                &self.active_requests,
                OverlappedIoStatus::Canceled,
                ERROR_OPERATION_ABORTED,
                Vec::new(),
            ) {
                canceled_count += 1;
            }
        }

        recorder.record_hle_call("KERNEL32.dll", "CancelIo", HleCallDisposition::Handled);
        Ok(canceled_count)
    }

    fn lookup_file_port_state(&self, handle: VfsHandle) -> Option<(Arc<IocpPortState>, u64)> {
        let ports = self
            .ports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let associated = self
            .file_ports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .copied()?;
        ports
            .get(&associated.0 .0)
            .cloned()
            .map(|p| (p, associated.1))
    }

    /// Cancels pending overlapped I/O on `handle` (`CancelIoEx` shim).
    ///
    /// If `overlapped_ptr` is `Some(ptr)`, cancels matching pending requests for `ptr`;
    /// otherwise cancels all pending requests for `handle`. Returns the number of
    /// operations canceled.
    pub fn cancel_io_ex(
        &self,
        handle: VfsHandle,
        overlapped_ptr: Option<u64>,
        recorder: &FlightRecorder,
    ) -> Result<u32, AlError> {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return Err(AlError::invalid_input(
                "hle::async_io",
                format!(
                    "CancelIoEx invalid file handle {} (ERROR_INVALID_HANDLE={ERROR_INVALID_HANDLE})",
                    handle.0
                ),
            ));
        }
        let port_state = self.lookup_file_port_state(handle);

        let matching: Vec<Arc<OverlappedRequestState>> = {
            let reqs = self
                .requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            reqs.values()
                .filter(|r| {
                    r.file_handle == handle
                        && overlapped_ptr.map_or(true, |ptr| r.overlapped_ptr == ptr)
                })
                .cloned()
                .collect()
        };

        let mut canceled_count = 0u32;
        for req in matching {
            req.canceled.store(true, Ordering::Release);
            if finalize_request(
                &req,
                port_state.as_ref().map(|(p, k)| (p, *k)),
                &self.threading,
                &self.active_requests,
                OverlappedIoStatus::Canceled,
                ERROR_OPERATION_ABORTED,
                Vec::new(),
            ) {
                canceled_count += 1;
            }
        }

        recorder.record_hle_call("KERNEL32.dll", "CancelIoEx", HleCallDisposition::Handled);
        Ok(canceled_count)
    }

    /// Queries or waits on an overlapped I/O request with explicit millisecond timeout
    /// (`GetOverlappedResultEx` shim).
    pub fn get_overlapped_result_ex(
        &self,
        request_id: OverlappedRequestId,
        timeout_ms: u32,
        _alertable: bool,
        recorder: &FlightRecorder,
    ) -> Result<OverlappedResult, AlError> {
        let wait = timeout_ms != 0;
        let res = self.get_overlapped_result(request_id, wait, timeout_ms, recorder)?;
        recorder.record_hle_call(
            "KERNEL32.dll",
            "GetOverlappedResultEx",
            HleCallDisposition::Handled,
        );
        Ok(res)
    }

    /// Queries or waits on an overlapped I/O request (`GetOverlappedResult` shim).
    pub fn get_overlapped_result(
        &self,
        request_id: OverlappedRequestId,
        wait: bool,
        timeout_ms: u32,
        recorder: &FlightRecorder,
    ) -> Result<OverlappedResult, AlError> {
        let req = {
            self.requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&request_id.0)
                .cloned()
                .ok_or_else(|| {
                    AlError::invalid_input(
                        "hle::async_io",
                        format!("unknown OverlappedRequestId {}", request_id.0),
                    )
                })?
        };

        let deadline = if !wait || timeout_ms == 0 || timeout_ms == INFINITE {
            None
        } else {
            Instant::now().checked_add(Duration::from_millis(u64::from(timeout_ms)))
        };

        let mut guard = req
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if !matches!(guard.status, OverlappedIoStatus::Pending) {
                let res = OverlappedResult {
                    request_id,
                    completed: true,
                    bytes_transferred: guard.bytes_transferred,
                    error_code: guard.error_code,
                    data: guard.data.clone(),
                };
                drop(guard);
                recorder.record_hle_call(
                    "KERNEL32.dll",
                    "GetOverlappedResult",
                    HleCallDisposition::Handled,
                );
                return Ok(res);
            }

            if !wait || self.exiting.load(Ordering::Acquire) {
                drop(guard);
                recorder.record_hle_call(
                    "KERNEL32.dll",
                    "GetOverlappedResult",
                    HleCallDisposition::Handled,
                );
                return Ok(OverlappedResult {
                    request_id,
                    completed: false,
                    bytes_transferred: 0,
                    error_code: ERROR_IO_INCOMPLETE,
                    data: Vec::new(),
                });
            }

            match deadline {
                None if timeout_ms == INFINITE => {
                    guard = req
                        .cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                None => {
                    drop(guard);
                    recorder.record_hle_call(
                        "KERNEL32.dll",
                        "GetOverlappedResult",
                        HleCallDisposition::Handled,
                    );
                    return Ok(OverlappedResult {
                        request_id,
                        completed: false,
                        bytes_transferred: 0,
                        error_code: ERROR_IO_INCOMPLETE,
                        data: Vec::new(),
                    });
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        drop(guard);
                        recorder.record_hle_call(
                            "KERNEL32.dll",
                            "GetOverlappedResult",
                            HleCallDisposition::Handled,
                        );
                        return Ok(OverlappedResult {
                            request_id,
                            completed: false,
                            bytes_transferred: 0,
                            error_code: ERROR_IO_INCOMPLETE,
                            data: Vec::new(),
                        });
                    }
                    let (g, _) = req
                        .cv
                        .wait_timeout(guard, dl - now)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard = g;
                }
            }
        }
    }

    /// Releases a finished [`OverlappedRequestId`] record to keep retained tracking bounded.
    pub fn release_request(&self, request_id: OverlappedRequestId) -> bool {
        let is_pending = {
            let reqs = self
                .requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            reqs.get(&request_id.0).is_some_and(|r| {
                matches!(
                    r.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .status,
                    OverlappedIoStatus::Pending
                )
            })
        };
        if is_pending {
            return false;
        }
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&request_id.0)
            .is_some()
    }

    /// Detaches and cleans up any IOCP association and finished requests for a closed [`VfsHandle`].
    pub fn on_vfs_handle_closed(&self, handle: VfsHandle, recorder: &FlightRecorder) {
        if handle.0 == 0 || handle.0 == INVALID_HANDLE_VALUE {
            return;
        }
        let _ = self.cancel_io_ex(handle, None, recorder);
        self.file_ports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle);
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, req| {
                req.file_handle != handle
                    || matches!(
                        req.inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .status,
                        OverlappedIoStatus::Pending
                    )
            });
    }

    /// Closes an IOCP handle (`CloseHandle` on `IoCompletionPortHandle`).
    pub fn close_port(&self, port: IoCompletionPortHandle, recorder: &FlightRecorder) -> bool {
        let removed = {
            let mut ports = self
                .ports
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let r = ports.remove(&port.0);
            if r.is_some() {
                self.file_ports
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .retain(|_, (p_h, _)| *p_h != port);
            }
            r
        };
        if let Some(p) = removed {
            p.close();
            recorder.record_hle_call("KERNEL32.dll", "CloseHandle", HleCallDisposition::Handled);
            true
        } else {
            false
        }
    }

    fn lookup_port(&self, port: IoCompletionPortHandle) -> Result<Arc<IocpPortState>, AlError> {
        if port.0 == 0 || port.0 == INVALID_HANDLE_VALUE {
            return Err(AlError::invalid_input(
                "hle::async_io",
                format!(
                    "invalid IoCompletionPortHandle {} (ERROR_INVALID_HANDLE={ERROR_INVALID_HANDLE})",
                    port.0
                ),
            ));
        }
        self.ports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&port.0)
            .cloned()
            .ok_or_else(|| {
                AlError::invalid_input(
                    "hle::async_io",
                    format!(
                        "unknown IoCompletionPortHandle {} (ERROR_INVALID_HANDLE={ERROR_INVALID_HANDLE})",
                        port.0
                    ),
                )
            })
    }
}

impl Drop for AsyncIoManager {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.work_queue;
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.shutdown = true;
            cv.notify_all();
        }
        let ports: Vec<Arc<IocpPortState>> = self
            .ports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for p in ports {
            p.close();
        }
        let workers = std::mem::take(
            &mut *self
                .workers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for w in workers {
            let _ = w.join();
        }
    }
}

fn finalize_request(
    req: &Arc<OverlappedRequestState>,
    port: Option<(&Arc<IocpPortState>, u64)>,
    threading: &ThreadingRuntime,
    active_requests: &AtomicUsize,
    new_status: OverlappedIoStatus,
    error_code: u32,
    data: Vec<u8>,
) -> bool {
    let pkt = {
        let mut inner = req
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !matches!(inner.status, OverlappedIoStatus::Pending) {
            return false;
        }
        // Decrement active count BEFORE publishing terminal status, signaling the event,
        // or pushing the IOCP completion packet so callers woken by completion never see
        // a stale non-zero active_request_count.
        active_requests.fetch_sub(1, Ordering::AcqRel);
        let bytes_transferred = u32::try_from(data.len()).unwrap_or(u32::MAX);
        inner.status = new_status;
        inner.bytes_transferred = bytes_transferred;
        inner.error_code = error_code;
        inner.data = data.clone();
        req.cv.notify_all();
        QueuedCompletionStatus {
            completion_key: port.map_or(0, |(_, k)| k),
            overlapped_ptr: req.overlapped_ptr,
            request_id: req.id,
            bytes_transferred,
            error_code,
            data,
        }
    };

    if let Some(ev) = req.event_handle {
        let dummy = FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "async-io-signal",
            "AnotherLayer",
            "dev",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        let _ = threading.set_event(ev, &dummy);
    }

    if let Some((p, _)) = port {
        let _ = p.push(pkt);
    }
    true
}

fn execute_read_task(
    task: AsyncReadTask,
    threading: &ThreadingRuntime,
    active_requests: &AtomicUsize,
) {
    let start = Instant::now();
    if task.request.canceled.load(Ordering::Acquire) {
        let _ = finalize_request(
            &task.request,
            task.port.as_ref().map(|(p, k)| (p, *k)),
            threading,
            active_requests,
            OverlappedIoStatus::Canceled,
            ERROR_OPERATION_ABORTED,
            Vec::new(),
        );
        return;
    }

    let read_res = (|| -> Result<Vec<u8>, AlError> {
        let mut file = File::open(&task.host_path)?;
        file.seek(SeekFrom::Start(task.offset))?;
        let remaining_in_file =
            usize::try_from(task.file_size.saturating_sub(task.offset)).unwrap_or(usize::MAX);
        let initial_cap = task.max_bytes.min(remaining_in_file).min(1024 * 1024);
        let mut out = Vec::with_capacity(initial_cap);
        let mut scratch = vec![0u8; ASYNC_READ_CHUNK_BYTES.min(task.max_bytes.max(1))];
        let mut remaining = task.max_bytes;

        while remaining > 0 {
            if task.request.canceled.load(Ordering::Acquire) {
                return Err(AlError::new(
                    ErrorKind::Io,
                    "hle::async_io",
                    "overlapped read canceled",
                ));
            }
            let want = remaining.min(scratch.len());
            let n = file.read(&mut scratch[..want])?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&scratch[..n]);
            remaining -= n;
        }
        Ok(out)
    })();

    match read_res {
        Ok(bytes) => {
            let n = bytes.len();
            if task.request.canceled.load(Ordering::Acquire) {
                let _ = finalize_request(
                    &task.request,
                    task.port.as_ref().map(|(p, k)| (p, *k)),
                    threading,
                    active_requests,
                    OverlappedIoStatus::Canceled,
                    ERROR_OPERATION_ABORTED,
                    Vec::new(),
                );
            } else if finalize_request(
                &task.request,
                task.port.as_ref().map(|(p, k)| (p, *k)),
                threading,
                active_requests,
                OverlappedIoStatus::Completed,
                ERROR_SUCCESS,
                bytes,
            ) {
                let mut fields = BTreeMap::new();
                fields.insert(
                    "request_id".to_owned(),
                    TelemetryValue::U64(task.request.id.0),
                );
                fields.insert("bytes_read".to_owned(), TelemetryValue::U64(n as u64));
                task.recorder.emit_event(
                    SubsystemDomain::Hle,
                    "hle.async_io_complete",
                    Some(start.elapsed().as_micros() as u64),
                    format!("Overlapped id={} -> {} B", task.request.id.0, n),
                    fields,
                );
            }
        }
        Err(_) if task.request.canceled.load(Ordering::Acquire) => {
            let _ = finalize_request(
                &task.request,
                task.port.as_ref().map(|(p, k)| (p, *k)),
                threading,
                active_requests,
                OverlappedIoStatus::Canceled,
                ERROR_OPERATION_ABORTED,
                Vec::new(),
            );
        }
        Err(err) => {
            task.recorder
                .record_runtime_error(false, "hle::async_io_read", err.message());
            let _ = finalize_request(
                &task.request,
                task.port.as_ref().map(|(p, k)| (p, *k)),
                threading,
                active_requests,
                OverlappedIoStatus::Failed,
                ERROR_HANDLE_EOF,
                Vec::new(),
            );
        }
    }
}

fn worker_loop(
    work_queue: Arc<(Mutex<WorkQueueInner>, Condvar)>,
    threading: Arc<ThreadingRuntime>,
    active_requests: Arc<AtomicUsize>,
    live_workers: Arc<AtomicUsize>,
) {
    let (lock, cv) = &*work_queue;
    loop {
        let task = {
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !q.shutdown && (q.tasks.is_empty() || queue_is_paused(&q)) {
                q = cv
                    .wait(q)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if q.shutdown && (q.tasks.is_empty() || queue_is_paused(&q)) {
                break;
            }
            match q.tasks.pop_front() {
                Some(t) => t,
                None => continue,
            }
        };

        execute_read_task(task, &threading, &active_requests);
    }
    live_workers.fetch_sub(1, Ordering::AcqRel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{sha256_hex, HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "async-io-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn make_temp_sandbox(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "al_async_io_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn deterministic_asset_bytes(len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for (i, byte) in out.iter_mut().enumerate() {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let mixed = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            *byte = ((mixed >> 56) as u8) ^ ((i as u8).wrapping_mul(31));
        }
        out
    }

    #[test]
    fn iocp_64_concurrent_overlapped_reads_verify_exact_sha256_and_zero_leaks() {
        let sandbox = make_temp_sandbox("64_concurrent");
        let asset_bytes = deterministic_asset_bytes(1024 * 1024);
        let asset_path = sandbox.join("streaming_pack.bin");
        fs::write(&asset_path, &asset_bytes).unwrap();

        let next_id = Arc::new(AtomicU64::new(0x2000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
        vfs.mount_root("T:\\", &sandbox).unwrap();

        let rec = test_recorder();
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        let mgr = AsyncIoManager::with_workers(Arc::clone(&next_id), threading, 6);
        let live_workers_ref = Arc::clone(&mgr.live_worker_threads);
        assert_eq!(mgr.live_worker_count(), 6);

        let file_h = vfs
            .create_file("T:\\streaming_pack.bin", true, &rec)
            .unwrap();
        let port = mgr
            .create_io_completion_port(&vfs, Some(file_h), None, 0xCAFE_BEEF, 6, &rec)
            .unwrap();
        assert_eq!(mgr.open_port_count(), 1);

        // 64 overlapping reads at staggered offsets & lengths across the 1 MiB asset.
        let mut expected_by_ptr: BTreeMap<u64, (usize, String)> = BTreeMap::new();
        let mut req_ids = Vec::with_capacity(64);
        for idx in 0..64u64 {
            let offset = ((idx * 13_577) % (768 * 1024)) as usize;
            let len = 8_192 + ((idx as usize * 1_931) % 49_152);
            let ptr = 0x0001_0000_0000_0000 + idx * 64;
            let expected_hash = sha256_hex(&asset_bytes[offset..offset + len]);
            expected_by_ptr.insert(ptr, (len, expected_hash));

            let req_id = mgr
                .read_file_overlapped(&vfs, file_h, offset as u64, len, ptr, None, &rec)
                .unwrap();
            req_ids.push((req_id, ptr));
        }

        // Drain all 64 completions from the IOCP and check exact SHA-256 + completion key.
        let mut seen_ptrs = std::collections::BTreeSet::new();
        for _ in 0..64 {
            let pkt = mgr
                .get_queued_completion_status(port, 5_000, &rec)
                .unwrap()
                .expect("IOCP must deliver all 64 packets");
            assert_eq!(pkt.completion_key, 0xCAFE_BEEF);
            assert_eq!(pkt.error_code, ERROR_SUCCESS);
            let (exp_len, exp_hash) = expected_by_ptr.get(&pkt.overlapped_ptr).unwrap();
            assert_eq!(pkt.bytes_transferred as usize, *exp_len);
            assert_eq!(sha256_hex(&pkt.data), *exp_hash);
            assert!(seen_ptrs.insert(pkt.overlapped_ptr));
        }
        assert_eq!(seen_ptrs.len(), 64);
        assert!(mgr
            .get_queued_completion_status(port, 0, &rec)
            .unwrap()
            .is_none());

        // Also verify GetOverlappedResult + release_request cleanup.
        for (req_id, ptr) in req_ids {
            let ov = mgr.get_overlapped_result(req_id, false, 0, &rec).unwrap();
            assert!(ov.completed);
            assert_eq!(ov.error_code, ERROR_SUCCESS);
            let (exp_len, exp_hash) = expected_by_ptr.get(&ptr).unwrap();
            assert_eq!(ov.bytes_transferred as usize, *exp_len);
            assert_eq!(sha256_hex(&ov.data), *exp_hash);
            assert!(mgr.release_request(req_id));
        }

        assert!(vfs.close_handle(file_h, &rec));
        mgr.on_vfs_handle_closed(file_h, &rec);
        assert!(mgr.close_port(port, &rec));
        assert_eq!(mgr.open_port_count(), 0);
        assert_eq!(mgr.active_request_count(), 0);
        assert_eq!(mgr.retained_request_count(), 0);
        assert_eq!(vfs.open_handle_count(), 0);

        drop(mgr);
        assert_eq!(live_workers_ref.load(Ordering::Acquire), 0);

        let _ = fs::remove_dir_all(&sandbox);
        assert_eq!(rec.snapshot(256).rows_lost, 0);
    }

    #[test]
    fn cancel_io_ex_aborts_queued_overlapped_read_cleanly() {
        let sandbox = make_temp_sandbox("cancel");
        let large_bytes = deterministic_asset_bytes(4 * 1024 * 1024);
        fs::write(sandbox.join("big.bin"), &large_bytes).unwrap();

        let next_id = Arc::new(AtomicU64::new(0x3000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
        vfs.mount_root("T:\\", &sandbox).unwrap();

        let rec = test_recorder();
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        // Single worker paused while requests are queued so cancellation is 100% deterministic.
        let mgr = AsyncIoManager::with_workers(Arc::clone(&next_id), Arc::clone(&threading), 1);
        mgr.set_workers_paused(true);
        let live_workers_ref = Arc::clone(&mgr.live_worker_threads);

        let fh = vfs.create_file("T:\\big.bin", false, &rec).unwrap();
        let port = mgr
            .create_io_completion_port(&vfs, Some(fh), None, 0x1234, 1, &rec)
            .unwrap();
        let ev = threading.create_event(true, false, &rec);

        // Queue several large reads plus the trailing target request while the worker is paused.
        let mut filler_ids = Vec::new();
        for idx in 0..8u64 {
            let id = mgr
                .read_file_overlapped(
                    &vfs,
                    fh,
                    0,
                    2 * 1024 * 1024,
                    0x4000 + idx * 0x40,
                    None,
                    &rec,
                )
                .unwrap();
            filler_ids.push(id);
        }
        let target_ptr = 0x9000u64;
        let target_id = mgr
            .read_file_overlapped(&vfs, fh, 512, 1024 * 1024, target_ptr, Some(ev), &rec)
            .unwrap();

        let canceled = mgr.cancel_io_ex(fh, Some(target_ptr), &rec).unwrap();
        assert_eq!(canceled, 1);

        // Unpause the worker so it skips the canceled target and executes the 8 filler reads.
        mgr.set_workers_paused(false);

        let res = mgr
            .get_overlapped_result(target_id, true, INFINITE, &rec)
            .unwrap();
        assert!(res.completed);
        assert_eq!(res.error_code, ERROR_OPERATION_ABORTED);
        assert_eq!(res.bytes_transferred, 0);
        assert!(res.data.is_empty());
        assert_eq!(
            threading.wait_for_single_object(ev, 0, &rec),
            crate::threading::WAIT_OBJECT_0
        );

        // Drain all 9 IOCP packets (8 normal + 1 canceled) and ensure no double-posts.
        let mut aborted_seen = 0u32;
        let mut completed_seen = 0u32;
        for _ in 0..9 {
            let pkt = mgr
                .get_queued_completion_status(port, 5_000, &rec)
                .unwrap()
                .expect("expected IOCP packet");
            if pkt.overlapped_ptr == target_ptr {
                assert_eq!(pkt.error_code, ERROR_OPERATION_ABORTED);
                assert_eq!(pkt.bytes_transferred, 0);
                aborted_seen += 1;
            } else {
                assert_eq!(pkt.error_code, ERROR_SUCCESS);
                completed_seen += 1;
            }
        }
        assert_eq!(aborted_seen, 1);
        assert_eq!(completed_seen, 8);

        for id in filler_ids {
            assert!(mgr.release_request(id));
        }
        assert!(mgr.release_request(target_id));
        assert!(threading.close_handle(ev, &rec));
        assert!(vfs.close_handle(fh, &rec));
        mgr.on_vfs_handle_closed(fh, &rec);
        assert!(mgr.close_port(port, &rec));
        assert_eq!(mgr.open_port_count(), 0);
        assert_eq!(mgr.retained_request_count(), 0);

        drop(mgr);
        assert_eq!(live_workers_ref.load(Ordering::Acquire), 0);

        let _ = fs::remove_dir_all(&sandbox);
        assert_eq!(rec.snapshot(128).rows_lost, 0);
    }

    #[test]
    fn async_io_rejects_unknown_handles_and_unjailed_paths() {
        let sandbox = make_temp_sandbox("reject");
        fs::write(sandbox.join("ok.bin"), b"hello").unwrap();

        let next_id = Arc::new(AtomicU64::new(0x4000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
        vfs.mount_root("T:\\", &sandbox).unwrap();
        let rec = test_recorder();
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        let mgr = AsyncIoManager::new(Arc::clone(&next_id), threading);

        // Escape attempts cannot obtain a VfsHandle in the first place.
        let escape_err = vfs
            .create_file("T:\\..\\secret.txt", true, &rec)
            .unwrap_err();
        assert_eq!(escape_err.kind(), ErrorKind::PolicyViolation);

        // Bogus VfsHandle cannot be bound to IOCP or read overlapped.
        assert!(mgr
            .create_io_completion_port(&vfs, Some(VfsHandle(999_999)), None, 0, 1, &rec)
            .is_err());
        assert!(mgr
            .read_file_overlapped(&vfs, VfsHandle(999_999), 0, 16, 0x100, None, &rec)
            .is_err());

        let _ = fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn iocp_64_op_vfs_burst_and_multithread_post_dequeue_ex_complete_cleanly() {
        let sandbox = make_temp_sandbox("iocp_64_ex");
        let payload: Vec<u8> = (0..4096u32).map(|i| (i & 0xFF) as u8).collect();
        fs::write(sandbox.join("burst.bin"), &payload).unwrap();

        let next_id = Arc::new(AtomicU64::new(0x5000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
        vfs.mount_root("T:\\", &sandbox).unwrap();
        let rec = test_recorder();
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        let mgr = Arc::new(AsyncIoManager::new(Arc::clone(&next_id), threading));

        let port = mgr
            .create_io_completion_port(&vfs, None, None, 0, 4, &rec)
            .unwrap();
        let fh = vfs.create_file("T:\\burst.bin", true, &rec).unwrap();
        mgr.create_io_completion_port(&vfs, Some(fh), Some(port), 0xAB45, 4, &rec)
            .unwrap();

        let mut req_ids = Vec::with_capacity(64);
        for i in 0..64u64 {
            let rid = mgr
                .read_file_overlapped(&vfs, fh, i * 64, 64, 0x9000 + i * 32, None, &rec)
                .unwrap();
            req_ids.push(rid);
        }

        let mut drained = Vec::new();
        while drained.len() < 64 {
            let batch = mgr
                .get_queued_completion_status_ex(port, 16, 5_000, &rec)
                .unwrap();
            assert!(!batch.is_empty(), "IOCP burst batch must make progress");
            drained.extend(batch);
        }
        assert_eq!(drained.len(), 64);
        for pkt in &drained {
            assert_eq!(pkt.completion_key, 0xAB45);
            assert_eq!(pkt.error_code, ERROR_SUCCESS);
            assert_eq!(pkt.bytes_transferred, 64);
        }
        for rid in req_ids {
            assert!(mgr.release_request(rid));
        }

        // Concurrent PostQueuedCompletionStatus + GetQueuedCompletionStatusEx across 4 producer threads
        let mut producers = Vec::new();
        for t in 0..4u64 {
            let mgr_c = Arc::clone(&mgr);
            let rec_c = rec.clone();
            producers.push(std::thread::spawn(move || {
                for k in 0..16u64 {
                    mgr_c
                        .post_queued_completion_status(
                            port,
                            (t * 16 + k) as u32,
                            0xC000 + t,
                            0xD000 + k * 8,
                            &rec_c,
                        )
                        .unwrap();
                }
            }));
        }
        let mut posted = Vec::new();
        while posted.len() < 64 {
            let batch = mgr
                .get_queued_completion_status_ex(port, 8, 5_000, &rec)
                .unwrap();
            assert!(!batch.is_empty());
            posted.extend(batch);
        }
        for p in producers {
            p.join().unwrap();
        }
        assert_eq!(posted.len(), 64);

        assert!(vfs.close_handle(fh, &rec));
        mgr.on_vfs_handle_closed(fh, &rec);
        assert!(mgr.close_port(port, &rec));
        assert_eq!(mgr.open_port_count(), 0);
        let _ = fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn iocp_fifo_timeout_abandoned_wait_and_concurrency_clamping() {
        let sandbox = make_temp_sandbox("iocp_semantics");
        fs::write(sandbox.join("data.bin"), b"0123456789ABCDEF").unwrap();

        let next_id = Arc::new(AtomicU64::new(0x6000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
        vfs.mount_root("T:\\", &sandbox).unwrap();
        let rec = test_recorder();
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        let mgr = Arc::new(AsyncIoManager::with_workers(
            Arc::clone(&next_id),
            threading,
            3,
        ));

        // Concurrency value 0 defaults to live workers; huge values clamp to MAX_IOCP_CONCURRENCY
        let p_default = mgr
            .create_io_completion_port(&vfs, None, None, 0, 0, &rec)
            .unwrap();
        assert_eq!(mgr.port_concurrency(p_default).unwrap(), 3);
        let p_clamped = mgr
            .create_io_completion_port(&vfs, None, None, 0, u32::MAX, &rec)
            .unwrap();
        assert_eq!(
            mgr.port_concurrency(p_clamped).unwrap(),
            MAX_IOCP_CONCURRENCY as u32
        );

        // Passing existing_port with `file_handle: None` validates and reuses the open port
        // for externally-validated non-VFS handles (Winsock sockets / named pipes in al-runtime).
        let reused = mgr
            .create_io_completion_port(&vfs, None, Some(p_default), 0x1234, 0, &rec)
            .unwrap();
        assert_eq!(reused, p_default);
        // Passing existing_port with explicit INVALID_HANDLE_VALUE must fail with ERROR_INVALID_PARAMETER.
        let err2 = mgr
            .create_io_completion_port(
                &vfs,
                Some(VfsHandle(INVALID_HANDLE_VALUE)),
                Some(p_default),
                0,
                0,
                &rec,
            )
            .unwrap_err();
        assert!(err2
            .message()
            .contains(&ERROR_INVALID_PARAMETER.to_string()));

        // Strict FIFO delivery
        for seq in 1..=5u32 {
            mgr.post_queued_completion_status(
                p_default,
                seq,
                u64::from(seq) * 10,
                u64::from(seq),
                &rec,
            )
            .unwrap();
        }
        for seq in 1..=5u32 {
            let pkt = mgr
                .get_queued_completion_status(p_default, 0, &rec)
                .unwrap()
                .expect("FIFO packet");
            assert_eq!(pkt.bytes_transferred, seq);
            assert_eq!(pkt.completion_key, u64::from(seq) * 10);
            assert_eq!(pkt.overlapped_ptr, u64::from(seq));
        }

        // Zero and short timeout return None / empty Vec (WAIT_TIMEOUT)
        assert!(mgr
            .get_queued_completion_status(p_default, 0, &rec)
            .unwrap()
            .is_none());
        assert!(mgr
            .get_queued_completion_status_ex(p_default, 4, 15, &rec)
            .unwrap()
            .is_empty());

        // Closing port wakes blocked waiter with ERROR_ABANDONED_WAIT_0.
        // Hold a probe Arc clone so strong_count reaches >= 3 once the waiter passes lookup_port.
        let port_probe = mgr.lookup_port(p_default).unwrap();
        let mgr_w = Arc::clone(&mgr);
        let rec_w = rec.clone();
        let waiter =
            thread::spawn(move || mgr_w.get_queued_completion_status(p_default, INFINITE, &rec_w));
        for _ in 0..500 {
            if Arc::strong_count(&port_probe) >= 3 {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        drop(port_probe);
        assert!(mgr.close_port(p_default, &rec));
        let wait_err = waiter.join().unwrap().unwrap_err();
        assert!(wait_err
            .message()
            .contains(&ERROR_ABANDONED_WAIT_0.to_string()));

        // Closed/invalid port rejection
        assert!(mgr
            .post_queued_completion_status(p_default, 1, 2, 3, &rec)
            .is_err());
        assert!(mgr
            .get_queued_completion_status(IoCompletionPortHandle(0), 0, &rec)
            .is_err());
        assert!(mgr
            .get_queued_completion_status(IoCompletionPortHandle(INVALID_HANDLE_VALUE), 0, &rec)
            .is_err());
        assert!(!mgr.close_port(p_default, &rec));
        assert!(mgr.close_port(p_clamped, &rec));

        // CancelIo only cancels requests issued by the calling thread.
        // Pause the worker while queuing and checking thread ownership so fast runners
        // cannot drain the queue before cancel_io runs.
        let mgr_s = Arc::new(AsyncIoManager::with_workers(
            Arc::clone(&next_id),
            Arc::new(ThreadingRuntime::new(Arc::clone(&next_id))),
            1,
        ));
        mgr_s.set_workers_paused(true);
        let big_bytes = deterministic_asset_bytes(2 * 1024 * 1024);
        fs::write(sandbox.join("big_cancel.bin"), &big_bytes).unwrap();
        let fh = vfs.create_file("T:\\big_cancel.bin", false, &rec).unwrap();
        let mut rids = Vec::new();
        for i in 0..6u64 {
            rids.push(
                mgr_s
                    .read_file_overlapped(&vfs, fh, 0, 1024 * 1024, 0x100 + i, None, &rec)
                    .unwrap(),
            );
        }
        // Calling cancel_io from a different thread must cancel 0 requests
        let mgr_other = Arc::clone(&mgr_s);
        let rec_other = rec.clone();
        let canceled_other = thread::spawn(move || mgr_other.cancel_io(fh, &rec_other).unwrap())
            .join()
            .unwrap();
        assert_eq!(canceled_other, 0);
        let canceled_here = mgr_s.cancel_io(fh, &rec).unwrap();
        assert_eq!(canceled_here, rids.len() as u32);
        // Resume the worker so it drains the canceled entries cleanly.
        mgr_s.set_workers_paused(false);
        for rid in rids {
            let ov = mgr_s
                .get_overlapped_result_ex(rid, 5_000, false, &rec)
                .unwrap();
            assert!(ov.completed);
            assert_eq!(ov.error_code, ERROR_OPERATION_ABORTED);
            assert_eq!(ov.bytes_transferred, 0);
            assert!(mgr_s.release_request(rid));
        }
        assert!(vfs.close_handle(fh, &rec));
        mgr_s.on_vfs_handle_closed(fh, &rec);
        let _ = fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn iocp_fuzz_1000_stress_and_malformed_inputs_no_panics() {
        let sandbox = make_temp_sandbox("iocp_fuzz");
        fs::write(sandbox.join("fuzz.bin"), deterministic_asset_bytes(4096)).unwrap();

        let next_id = Arc::new(AtomicU64::new(0x7000));
        let vfs = Arc::new(VfsRouter::new(Arc::clone(&next_id)));
        vfs.mount_root("T:\\", &sandbox).unwrap();
        let rec = test_recorder();
        let threading = Arc::new(ThreadingRuntime::new(Arc::clone(&next_id)));
        let mgr = AsyncIoManager::with_workers(Arc::clone(&next_id), threading, 2);
        let fh = vfs.create_file("T:\\fuzz.bin", true, &rec).unwrap();

        let mut ports: Vec<IoCompletionPortHandle> = Vec::new();
        let mut reqs: Vec<OverlappedRequestId> = Vec::new();
        let mut rng = 0xd6e8_feb8_6659_fd93u64;
        let next = |s: &mut u64| -> u64 {
            *s ^= *s >> 12;
            *s ^= *s << 25;
            *s ^= *s >> 27;
            s.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        for _ in 0..1_000u32 {
            match next(&mut rng) % 9 {
                0 => {
                    let conc = (next(&mut rng) % 200) as u32;
                    if let Ok(p) = mgr.create_io_completion_port(&vfs, None, None, 0, conc, &rec) {
                        ports.push(p);
                    }
                }
                1 => {
                    let p = ports
                        .get((next(&mut rng) as usize) % ports.len().max(1))
                        .copied()
                        .unwrap_or(IoCompletionPortHandle(next(&mut rng)));
                    let _ = mgr.post_queued_completion_status(
                        p,
                        next(&mut rng) as u32,
                        next(&mut rng),
                        next(&mut rng),
                        &rec,
                    );
                }
                2 => {
                    let p = ports
                        .get((next(&mut rng) as usize) % ports.len().max(1))
                        .copied()
                        .unwrap_or(IoCompletionPortHandle(0));
                    let _ = mgr.get_queued_completion_status(p, 0, &rec);
                }
                3 => {
                    let p = ports
                        .get((next(&mut rng) as usize) % ports.len().max(1))
                        .copied()
                        .unwrap_or(IoCompletionPortHandle(INVALID_HANDLE_VALUE));
                    let max_entries = (next(&mut rng) % 16) as usize;
                    let _ = mgr.get_queued_completion_status_ex(p, max_entries, 0, &rec);
                }
                4 => {
                    let off = next(&mut rng) % 8192;
                    let len = (next(&mut rng) % 1024) as usize;
                    if let Ok(rid) =
                        mgr.read_file_overlapped(&vfs, fh, off, len, next(&mut rng), None, &rec)
                    {
                        reqs.push(rid);
                    }
                }
                5 => {
                    let ptr = if (next(&mut rng) & 1) == 0 {
                        Some(next(&mut rng))
                    } else {
                        None
                    };
                    let _ = mgr.cancel_io_ex(fh, ptr, &rec);
                }
                6 => {
                    if let Some(&rid) = reqs.get((next(&mut rng) as usize) % reqs.len().max(1)) {
                        let _ = mgr.get_overlapped_result_ex(rid, 0, false, &rec);
                    } else {
                        let _ = mgr.get_overlapped_result(
                            OverlappedRequestId(next(&mut rng)),
                            false,
                            0,
                            &rec,
                        );
                    }
                }
                7 => {
                    let bogus = VfsHandle(next(&mut rng));
                    let _ = mgr.read_file_overlapped(&vfs, bogus, 0, 16, 0, None, &rec);
                }
                _ => {
                    if !ports.is_empty() && (next(&mut rng) % 4) == 0 {
                        let idx = (next(&mut rng) as usize) % ports.len();
                        let p = ports.swap_remove(idx);
                        let _ = mgr.close_port(p, &rec);
                    } else if !reqs.is_empty() {
                        let idx = (next(&mut rng) as usize) % reqs.len();
                        let rid = reqs[idx];
                        if mgr.release_request(rid) {
                            reqs.swap_remove(idx);
                        }
                    }
                }
            }
        }

        for rid in reqs {
            let _ = mgr.get_overlapped_result(rid, true, 5_000, &rec);
            assert!(mgr.release_request(rid));
        }
        for p in ports {
            assert!(mgr.close_port(p, &rec));
        }
        assert!(vfs.close_handle(fh, &rec));
        mgr.on_vfs_handle_closed(fh, &rec);
        assert_eq!(mgr.open_port_count(), 0);
        assert_eq!(mgr.active_request_count(), 0);
        assert_eq!(mgr.retained_request_count(), 0);
        let _ = fs::remove_dir_all(&sandbox);
    }
}
