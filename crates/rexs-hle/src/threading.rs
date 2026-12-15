//! Win64 thread, synchronization, dynamic TLS, and concurrent worker-pool shims.
//!
//! Implements `CreateThread`, `WaitForSingleObject`, `WaitForMultipleObjects`,
//! `GetCurrentThreadId`, `TlsAlloc`/`TlsGetValue`/`TlsSetValue`/`TlsFree`,
//! `InitializeSRWLock`/`AcquireSRWLockExclusive`/`ReleaseSRWLockExclusive`,
//! `CreateEventW`/`SetEvent`/`ResetEvent`, and a pure-stdlib `AsyncWorkerPool`
//! for concurrent `XTaskQueue` / `XAsync` execution.
// Spec: https://learn.microsoft.com/en-us/windows/win32/procthread/processes-and-threads
// Spec: https://learn.microsoft.com/en-us/windows/win32/sync/slim-reader-writer--srw--locks

use rexs_core::{
    ErrorKind, FlightRecorder, HleCallDisposition, RexsError, SubsystemDomain, TelemetryValue,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
pub const INFINITE: u32 = 0xFFFF_FFFF;
pub const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
const MAX_TLS_SLOTS: u32 = 1088;

#[derive(Debug, Default)]
struct TlsTable {
    next_slot: u32,
    free_slots: Vec<u32>,
    active_slots: BTreeSet<u32>,
    values: HashMap<(ThreadId, u32), u64>,
}

#[derive(Debug)]
struct SrwLockState {
    locked: Mutex<bool>,
    cv: Condvar,
}

impl SrwLockState {
    fn new() -> Self {
        Self {
            locked: Mutex::new(false),
            cv: Condvar::new(),
        }
    }
}

#[derive(Debug)]
struct EventInner {
    manual_reset: bool,
    signaled: bool,
}

#[derive(Debug)]
struct EventState {
    inner: Mutex<EventInner>,
    cv: Condvar,
}

#[derive(Debug)]
struct ThreadInner {
    completed: bool,
    exit_code: u32,
    join_handle: Option<JoinHandle<()>>,
}

#[derive(Debug)]
struct ThreadState {
    win_tid: u32,
    inner: Mutex<ThreadInner>,
    cv: Condvar,
}

#[derive(Debug)]
struct SemaphoreInner {
    count: i32,
    max_count: i32,
}

#[derive(Debug)]
struct SemaphoreState {
    inner: Mutex<SemaphoreInner>,
    cv: Condvar,
}

#[derive(Debug, Clone)]
enum SyncObject {
    Event(Arc<EventState>),
    Semaphore(Arc<SemaphoreState>),
    Thread(Arc<ThreadState>),
}

/// Thread-safe Win64 thread, synchronization, and dynamic TLS runtime.
#[derive(Debug)]
pub struct ThreadingRuntime {
    next_handle: Arc<AtomicU64>,
    next_win_tid: AtomicU32,
    tid_map: Mutex<HashMap<ThreadId, u32>>,
    tls: Mutex<TlsTable>,
    srw_locks: Mutex<BTreeMap<u64, Arc<SrwLockState>>>,
    sync_objects: Mutex<BTreeMap<u64, SyncObject>>,
    any_signal: Arc<(Mutex<u64>, Condvar)>,
}

impl Default for ThreadingRuntime {
    fn default() -> Self {
        Self::new(Arc::new(AtomicU64::new(0x1000)))
    }
}

impl ThreadingRuntime {
    /// Creates a new `ThreadingRuntime` sharing the runtime's handle allocator.
    #[must_use]
    pub fn new(next_handle: Arc<AtomicU64>) -> Self {
        Self {
            next_handle,
            next_win_tid: AtomicU32::new(1),
            tid_map: Mutex::new(HashMap::new()),
            tls: Mutex::new(TlsTable {
                next_slot: 1,
                ..TlsTable::default()
            }),
            srw_locks: Mutex::new(BTreeMap::new()),
            sync_objects: Mutex::new(BTreeMap::new()),
            any_signal: Arc::new((Mutex::new(0), Condvar::new())),
        }
    }

    fn notify_any_signal(&self) {
        let (lock, cv) = &*self.any_signal;
        let mut gen = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *gen = gen.wrapping_add(1);
        cv.notify_all();
    }

    /// Returns a stable, non-zero Win32 `u32` thread ID for the calling OS thread.
    pub fn get_current_thread_id(&self, recorder: &FlightRecorder) -> u32 {
        let os_tid = thread::current().id();
        let tid = {
            let mut map = self
                .tid_map
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *map.entry(os_tid)
                .or_insert_with(|| self.next_win_tid.fetch_add(1, Ordering::Relaxed))
        };
        recorder.record_hle_call(
            "KERNEL32.dll",
            "GetCurrentThreadId",
            HleCallDisposition::Handled,
        );
        tid
    }

    /// Allocates a dynamic TLS index (`TlsAlloc`).
    pub fn tls_alloc(&self, recorder: &FlightRecorder) -> u32 {
        let slot = {
            let mut tbl = self
                .tls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(reused) = tbl.free_slots.pop() {
                tbl.active_slots.insert(reused);
                reused
            } else if tbl.next_slot < MAX_TLS_SLOTS {
                let s = tbl.next_slot;
                tbl.next_slot += 1;
                tbl.active_slots.insert(s);
                s
            } else {
                TLS_OUT_OF_INDEXES
            }
        };
        recorder.record_hle_call("KERNEL32.dll", "TlsAlloc", HleCallDisposition::Handled);
        slot
    }

    /// Sets the calling thread's value for `slot` (`TlsSetValue`).
    pub fn tls_set_value(&self, slot: u32, value: u64, recorder: &FlightRecorder) -> bool {
        let os_tid = thread::current().id();
        let ok = {
            let mut tbl = self
                .tls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if tbl.active_slots.contains(&slot) {
                tbl.values.insert((os_tid, slot), value);
                true
            } else {
                false
            }
        };
        recorder.record_hle_call("KERNEL32.dll", "TlsSetValue", HleCallDisposition::Handled);
        ok
    }

    /// Reads the calling thread's value for `slot` (`TlsGetValue`), defaulting to `0`.
    pub fn tls_get_value(&self, slot: u32, recorder: &FlightRecorder) -> u64 {
        let os_tid = thread::current().id();
        let val = {
            let tbl = self
                .tls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if tbl.active_slots.contains(&slot) {
                tbl.values.get(&(os_tid, slot)).copied().unwrap_or(0)
            } else {
                0
            }
        };
        recorder.record_hle_call("KERNEL32.dll", "TlsGetValue", HleCallDisposition::Handled);
        val
    }

    /// Releases a dynamic TLS slot across all threads (`TlsFree`).
    pub fn tls_free(&self, slot: u32, recorder: &FlightRecorder) -> bool {
        let ok = {
            let mut tbl = self
                .tls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if tbl.active_slots.remove(&slot) {
                tbl.values.retain(|&(_, s), _| s != slot);
                tbl.free_slots.push(slot);
                true
            } else {
                false
            }
        };
        recorder.record_hle_call("KERNEL32.dll", "TlsFree", HleCallDisposition::Handled);
        ok
    }

    fn get_or_create_srw(&self, lock_addr: u64) -> Arc<SrwLockState> {
        let mut map = self
            .srw_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.entry(lock_addr)
            .or_insert_with(|| Arc::new(SrwLockState::new()))
            .clone()
    }

    /// `InitializeSRWLock` shim.
    pub fn initialize_srw_lock(&self, lock_addr: u64, recorder: &FlightRecorder) {
        let _ = self.get_or_create_srw(lock_addr);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "InitializeSRWLock",
            HleCallDisposition::Handled,
        );
    }

    /// `AcquireSRWLockExclusive` shim — blocks without holding global HLE mutexes.
    pub fn acquire_srw_lock_exclusive(&self, lock_addr: u64, recorder: &FlightRecorder) {
        let srw = self.get_or_create_srw(lock_addr);
        let mut guard = srw
            .locked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *guard {
            guard = srw
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *guard = true;
        recorder.record_hle_call(
            "KERNEL32.dll",
            "AcquireSRWLockExclusive",
            HleCallDisposition::Handled,
        );
    }

    /// `ReleaseSRWLockExclusive` shim.
    pub fn release_srw_lock_exclusive(&self, lock_addr: u64, recorder: &FlightRecorder) {
        let srw = self.get_or_create_srw(lock_addr);
        let mut guard = srw
            .locked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = false;
        srw.cv.notify_one();
        recorder.record_hle_call(
            "KERNEL32.dll",
            "ReleaseSRWLockExclusive",
            HleCallDisposition::Handled,
        );
    }

    /// `CreateEventW` shim returning an opaque handle.
    pub fn create_event(
        &self,
        manual_reset: bool,
        initial_state: bool,
        recorder: &FlightRecorder,
    ) -> u64 {
        let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let ev = Arc::new(EventState {
            inner: Mutex::new(EventInner {
                manual_reset,
                signaled: initial_state,
            }),
            cv: Condvar::new(),
        });
        self.sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, SyncObject::Event(ev));
        recorder.record_hle_call("KERNEL32.dll", "CreateEventW", HleCallDisposition::Handled);
        id
    }

    /// `SetEvent` shim.
    pub fn set_event(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned();
        let ok = if let Some(SyncObject::Event(ev)) = obj {
            let mut g = ev
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.signaled = true;
            if g.manual_reset {
                ev.cv.notify_all();
            } else {
                ev.cv.notify_one();
            }
            drop(g);
            self.notify_any_signal();
            true
        } else {
            false
        };
        recorder.record_hle_call("KERNEL32.dll", "SetEvent", HleCallDisposition::Handled);
        ok
    }

    /// `ResetEvent` shim.
    pub fn reset_event(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned();
        let ok = if let Some(SyncObject::Event(ev)) = obj {
            let mut g = ev
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.signaled = false;
            true
        } else {
            false
        };
        recorder.record_hle_call("KERNEL32.dll", "ResetEvent", HleCallDisposition::Handled);
        ok
    }

    /// `CreateSemaphoreW` shim returning an opaque handle.
    pub fn create_semaphore(
        &self,
        initial_count: i32,
        maximum_count: i32,
        recorder: &FlightRecorder,
    ) -> Result<u64, RexsError> {
        if maximum_count <= 0 || initial_count < 0 || initial_count > maximum_count {
            return Err(RexsError::invalid_input(
                "hle::threading",
                format!(
                    "CreateSemaphoreW invalid counts initial={initial_count} max={maximum_count}"
                ),
            ));
        }
        let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let sem = Arc::new(SemaphoreState {
            inner: Mutex::new(SemaphoreInner {
                count: initial_count,
                max_count: maximum_count,
            }),
            cv: Condvar::new(),
        });
        self.sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, SyncObject::Semaphore(sem));
        recorder.record_hle_call(
            "KERNEL32.dll",
            "CreateSemaphoreW",
            HleCallDisposition::Handled,
        );
        Ok(id)
    }

    /// `ReleaseSemaphore` shim incrementing count up to `maximum_count` and returning
    /// the previous count.
    pub fn release_semaphore(
        &self,
        handle: u64,
        release_count: i32,
        recorder: &FlightRecorder,
    ) -> Result<i32, RexsError> {
        if release_count <= 0 {
            return Err(RexsError::invalid_input(
                "hle::threading",
                format!("ReleaseSemaphore requires release_count > 0, got {release_count}"),
            ));
        }
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned();
        let Some(SyncObject::Semaphore(sem)) = obj else {
            return Err(RexsError::invalid_input(
                "hle::threading",
                format!("ReleaseSemaphore: invalid semaphore handle 0x{handle:x}"),
            ));
        };
        let prev = {
            let mut g = sem
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(next) = g.count.checked_add(release_count) else {
                return Err(RexsError::invalid_input(
                    "hle::threading",
                    "ReleaseSemaphore count overflow",
                ));
            };
            if next > g.max_count {
                return Err(RexsError::invalid_input(
                    "hle::threading",
                    format!(
                        "ReleaseSemaphore count {next} exceeds max_count {}",
                        g.max_count
                    ),
                ));
            }
            let prev = g.count;
            g.count = next;
            for _ in 0..release_count {
                sem.cv.notify_one();
            }
            prev
        };
        self.notify_any_signal();
        recorder.record_hle_call(
            "KERNEL32.dll",
            "ReleaseSemaphore",
            HleCallDisposition::Handled,
        );
        Ok(prev)
    }

    /// Spawns a real OS thread (`CreateThread` shim), returning `(thread_handle, win_tid)`.
    pub fn spawn_thread(
        self: &Arc<Self>,
        name: &str,
        entry: Box<dyn FnOnce() -> u32 + Send>,
        recorder: &FlightRecorder,
    ) -> Result<(u64, u32), RexsError> {
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let win_tid = self.next_win_tid.fetch_add(1, Ordering::Relaxed);
        let state = Arc::new(ThreadState {
            win_tid,
            inner: Mutex::new(ThreadInner {
                completed: false,
                exit_code: 0,
                join_handle: None,
            }),
            cv: Condvar::new(),
        });

        let runtime_ref = Arc::clone(self);
        let state_ref = Arc::clone(&state);
        let join = thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                {
                    let mut map = runtime_ref
                        .tid_map
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    map.insert(thread::current().id(), win_tid);
                }
                let exit_code = entry();
                {
                    let mut g = state_ref
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    g.completed = true;
                    g.exit_code = exit_code;
                }
                state_ref.cv.notify_all();
                runtime_ref.notify_any_signal();
            })
            .map_err(|err| {
                RexsError::new(
                    ErrorKind::BackendFailure,
                    "hle::threading",
                    format!("CreateThread spawn failed: {err}"),
                )
            })?;

        state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .join_handle = Some(join);

        self.sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, SyncObject::Thread(state));

        recorder.record_hle_call("KERNEL32.dll", "CreateThread", HleCallDisposition::Handled);
        let mut fields = BTreeMap::new();
        fields.insert("thread_handle".to_owned(), TelemetryValue::U64(handle));
        fields.insert(
            "win_tid".to_owned(),
            TelemetryValue::U64(u64::from(win_tid)),
        );
        recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.create_thread",
            None,
            format!("CreateThread -> handle={handle}, tid={win_tid}"),
            fields,
        );

        Ok((handle, win_tid))
    }

    fn try_consume_signal(obj: &SyncObject) -> bool {
        match obj {
            SyncObject::Event(ev) => {
                let mut g = ev
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.signaled {
                    if !g.manual_reset {
                        g.signaled = false;
                    }
                    true
                } else {
                    false
                }
            }
            SyncObject::Semaphore(sem) => {
                let mut g = sem
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.count > 0 {
                    g.count -= 1;
                    true
                } else {
                    false
                }
            }
            SyncObject::Thread(th) => {
                th.inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .completed
            }
        }
    }

    /// `WaitForSingleObject` shim supporting both Event and Thread handles.
    pub fn wait_for_single_object(
        &self,
        handle: u64,
        timeout_ms: u32,
        recorder: &FlightRecorder,
    ) -> u32 {
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned();
        let Some(obj) = obj else {
            recorder.record_hle_call(
                "KERNEL32.dll",
                "WaitForSingleObject",
                HleCallDisposition::Handled,
            );
            return WAIT_FAILED;
        };

        let res = wait_single_obj(&obj, timeout_ms);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "WaitForSingleObject",
            HleCallDisposition::Handled,
        );
        res
    }

    /// `WaitForMultipleObjects` shim supporting `wait_all` and `wait_any` across Event/Thread handles.
    pub fn wait_for_multiple_objects(
        &self,
        handles: &[u64],
        wait_all: bool,
        timeout_ms: u32,
        recorder: &FlightRecorder,
    ) -> u32 {
        if handles.is_empty() {
            recorder.record_hle_call(
                "KERNEL32.dll",
                "WaitForMultipleObjects",
                HleCallDisposition::Handled,
            );
            return WAIT_FAILED;
        }
        let objs: Vec<SyncObject> = {
            let map = self
                .sync_objects
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                let Some(o) = map.get(h) else {
                    recorder.record_hle_call(
                        "KERNEL32.dll",
                        "WaitForMultipleObjects",
                        HleCallDisposition::Handled,
                    );
                    return WAIT_FAILED;
                };
                out.push(o.clone());
            }
            out
        };

        let deadline = if timeout_ms == INFINITE {
            None
        } else {
            Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
        };

        let res = if wait_all {
            let mut all_ok = true;
            for obj in &objs {
                let rem_ms = match deadline {
                    None => INFINITE,
                    Some(dl) => {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            0
                        } else {
                            rem.as_millis().min(u128::from(INFINITE - 1)) as u32
                        }
                    }
                };
                if wait_single_obj(obj, rem_ms) != WAIT_OBJECT_0 {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                WAIT_OBJECT_0
            } else {
                WAIT_TIMEOUT
            }
        } else {
            loop {
                let (lock, cv) = &*self.any_signal;
                let gen_val = *lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for (idx, obj) in objs.iter().enumerate() {
                    if Self::try_consume_signal(obj) {
                        recorder.record_hle_call(
                            "KERNEL32.dll",
                            "WaitForMultipleObjects",
                            HleCallDisposition::Handled,
                        );
                        return WAIT_OBJECT_0 + idx as u32;
                    }
                }
                if timeout_ms == 0 {
                    break WAIT_TIMEOUT;
                }
                let g = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if *g != gen_val {
                    continue;
                }
                match deadline {
                    None => {
                        drop(
                            cv.wait(g)
                                .unwrap_or_else(std::sync::PoisonError::into_inner),
                        );
                    }
                    Some(dl) => {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            break WAIT_TIMEOUT;
                        }
                        let (ng, timeout_res) = cv
                            .wait_timeout(g, rem)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        drop(ng);
                        if timeout_res.timed_out() {
                            // One final check before reporting timeout.
                            for (idx, obj) in objs.iter().enumerate() {
                                if Self::try_consume_signal(obj) {
                                    recorder.record_hle_call(
                                        "KERNEL32.dll",
                                        "WaitForMultipleObjects",
                                        HleCallDisposition::Handled,
                                    );
                                    return WAIT_OBJECT_0 + idx as u32;
                                }
                            }
                            break WAIT_TIMEOUT;
                        }
                    }
                }
            }
        };

        recorder.record_hle_call(
            "KERNEL32.dll",
            "WaitForMultipleObjects",
            HleCallDisposition::Handled,
        );
        res
    }

    /// Reads the exit code of a completed thread handle (`GetExitCodeThread`).
    pub fn thread_exit_code(&self, handle: u64) -> Option<u32> {
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned()?;
        if let SyncObject::Thread(th) = obj {
            let g = th
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.completed {
                Some(g.exit_code)
            } else {
                None
            }
        } else {
            None
        }
    }

    /// Returns the assigned Win32 thread ID for a thread handle.
    pub fn thread_win_tid(&self, handle: u64) -> Option<u32> {
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned()?;
        if let SyncObject::Thread(th) = obj {
            Some(th.win_tid)
        } else {
            None
        }
    }

    /// Closes an Event or Thread handle, joining completed/running thread handles cleanly.
    pub fn close_handle(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        let removed = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle);
        if let Some(obj) = removed {
            if let SyncObject::Thread(th) = obj {
                let join = th
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .join_handle
                    .take();
                if let Some(jh) = join {
                    let _ = jh.join();
                }
            }
            recorder.record_hle_call("KERNEL32.dll", "CloseHandle", HleCallDisposition::Handled);
            true
        } else {
            false
        }
    }
}

fn wait_single_obj(obj: &SyncObject, timeout_ms: u32) -> u32 {
    let deadline = if timeout_ms == INFINITE {
        None
    } else {
        Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
    };

    match obj {
        SyncObject::Event(ev) => {
            let mut g = ev
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !g.signaled {
                if timeout_ms == 0 {
                    return WAIT_TIMEOUT;
                }
                match deadline {
                    None => {
                        g = ev
                            .cv
                            .wait(g)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    Some(dl) => {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            return WAIT_TIMEOUT;
                        }
                        let (next_g, tr) = ev
                            .cv
                            .wait_timeout(g, rem)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g = next_g;
                        if tr.timed_out() && !g.signaled {
                            return WAIT_TIMEOUT;
                        }
                    }
                }
            }
            if !g.manual_reset {
                g.signaled = false;
            }
            WAIT_OBJECT_0
        }
        SyncObject::Semaphore(sem) => {
            let mut g = sem
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while g.count <= 0 {
                if timeout_ms == 0 {
                    return WAIT_TIMEOUT;
                }
                match deadline {
                    None => {
                        g = sem
                            .cv
                            .wait(g)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    Some(dl) => {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            return WAIT_TIMEOUT;
                        }
                        let (next_g, tr) = sem
                            .cv
                            .wait_timeout(g, rem)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g = next_g;
                        if tr.timed_out() && g.count <= 0 {
                            return WAIT_TIMEOUT;
                        }
                    }
                }
            }
            g.count -= 1;
            WAIT_OBJECT_0
        }
        SyncObject::Thread(th) => {
            let mut g = th
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !g.completed {
                if timeout_ms == 0 {
                    return WAIT_TIMEOUT;
                }
                match deadline {
                    None => {
                        g = th
                            .cv
                            .wait(g)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    Some(dl) => {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            return WAIT_TIMEOUT;
                        }
                        let (next_g, tr) = th
                            .cv
                            .wait_timeout(g, rem)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g = next_g;
                        if tr.timed_out() && !g.completed {
                            return WAIT_TIMEOUT;
                        }
                    }
                }
            }
            WAIT_OBJECT_0
        }
    }
}

struct WorkerPoolInner {
    queue: Mutex<VecDeque<Box<dyn FnOnce() + Send>>>,
    cv: Condvar,
    shutdown: Mutex<bool>,
}

/// Real pure-stdlib multi-threaded worker pool backing concurrent `XTaskQueue` and `XAsync` I/O.
pub struct AsyncWorkerPool {
    inner: Arc<WorkerPoolInner>,
    workers: Vec<JoinHandle<()>>,
}

impl AsyncWorkerPool {
    /// Spawns `worker_count` background OS worker threads (clamped to `1..=16`).
    #[must_use]
    pub fn new(worker_count: usize) -> Self {
        let count = worker_count.clamp(1, 16);
        let inner = Arc::new(WorkerPoolInner {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            shutdown: Mutex::new(false),
        });
        let mut workers = Vec::with_capacity(count);
        for idx in 0..count {
            let inner_ref = Arc::clone(&inner);
            let handle = thread::Builder::new()
                .name(format!("rexs-xasync-{idx}"))
                .spawn(move || loop {
                    let job = {
                        let mut q = inner_ref
                            .queue
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        while q.is_empty() {
                            if *inner_ref
                                .shutdown
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                            {
                                return;
                            }
                            q = inner_ref
                                .cv
                                .wait(q)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        q.pop_front()
                    };
                    if let Some(work) = job {
                        work();
                    }
                })
                .expect("spawn rexs-xasync worker thread");
            workers.push(handle);
        }
        Self { inner, workers }
    }

    /// Returns the number of background worker threads.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Submits a work item for immediate concurrent execution without blocking the caller.
    pub fn submit(&self, job: Box<dyn FnOnce() + Send>) {
        {
            let mut q = self
                .inner
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.push_back(job);
        }
        self.inner.cv.notify_one();
    }
}

impl Drop for AsyncWorkerPool {
    fn drop(&mut self) {
        {
            let mut shut = self
                .inner
                .shutdown
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *shut = true;
        }
        self.inner.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rexs_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::sync::atomic::AtomicUsize;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "threading-unit",
            "ReXS",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn tls_srwlock_events_and_threads_isolate_per_thread() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();

        let slot = rt.tls_alloc(&rec);
        assert_ne!(slot, TLS_OUT_OF_INDEXES);

        let gate = rt.create_event(true, false, &rec);
        let shared_counter = Arc::new(AtomicUsize::new(0));
        let lock_addr = 0x1000_2000u64;

        let mut handles = Vec::new();
        for idx in 0..4u64 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let ctr_c = Arc::clone(&shared_counter);
            let (h, _tid) = rt
                .spawn_thread(
                    &format!("worker-{idx}"),
                    Box::new(move || {
                        assert_eq!(
                            rt_c.wait_for_single_object(gate, INFINITE, &rec_c),
                            WAIT_OBJECT_0
                        );
                        let my_tid = rt_c.get_current_thread_id(&rec_c);
                        let expected = (u64::from(my_tid) << 16) | (idx + 1);
                        assert!(rt_c.tls_set_value(slot, expected, &rec_c));

                        rt_c.acquire_srw_lock_exclusive(lock_addr, &rec_c);
                        let cur = ctr_c.load(Ordering::Relaxed);
                        ctr_c.store(cur + 1, Ordering::Relaxed);
                        rt_c.release_srw_lock_exclusive(lock_addr, &rec_c);

                        assert_eq!(rt_c.tls_get_value(slot, &rec_c), expected);
                        my_tid
                    }),
                    &rec,
                )
                .unwrap();
            handles.push(h);
        }

        assert!(rt.set_event(gate, &rec));
        assert_eq!(
            rt.wait_for_multiple_objects(&handles, true, INFINITE, &rec),
            WAIT_OBJECT_0
        );
        assert_eq!(shared_counter.load(Ordering::Relaxed), 4);
        for h in handles {
            assert!(rt.thread_exit_code(h).is_some());
            assert!(rt.close_handle(h, &rec));
        }
        assert!(rt.tls_free(slot, &rec));
        assert!(rt.close_handle(gate, &rec));
        assert_eq!(rec.snapshot(64).rows_lost, 0);
    }
}
