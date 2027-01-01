//! Win64 thread, synchronization, dynamic TLS, and concurrent worker-pool shims.
//!
//! Implements `CreateThread`, `WaitForSingleObject`, `WaitForMultipleObjects`,
//! `GetCurrentThreadId`, `TlsAlloc`/`TlsGetValue`/`TlsSetValue`/`TlsFree`,
//! `FlsAlloc`/`FlsGetValue`/`FlsSetValue`/`FlsFree`,
//! `CreateWaitableTimerExW`/`SetWaitableTimer`/`CancelWaitableTimer`,
//! `InitializeSRWLock`/`AcquireSRWLockExclusive`/`ReleaseSRWLockExclusive`,
//! `CreateEventW`/`SetEvent`/`ResetEvent`, and a pure-stdlib `AsyncWorkerPool`
//! for concurrent `XTaskQueue` / `XAsync` execution.
// Spec: https://learn.microsoft.com/en-us/windows/win32/procthread/processes-and-threads
// Spec: https://learn.microsoft.com/en-us/windows/win32/sync/slim-reader-writer--srw--locks

use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
pub const WAIT_ABANDONED: u32 = 0x0000_0080;
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
pub const INFINITE: u32 = 0xFFFF_FFFF;
pub const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
pub const FLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
pub const CONDITION_VARIABLE_LOCKMODE_SHARED: u32 = 0x0000_0001;
pub const INIT_ONCE_CHECK_ONLY: u32 = 0x0000_0001;
pub const INIT_ONCE_ASYNC: u32 = 0x0000_0002;
pub const INIT_ONCE_INIT_FAILED: u32 = 0x0000_0004;
pub const INIT_ONCE_CTX_RESERVED_BITS: usize = 2;
pub const CREATE_WAITABLE_TIMER_MANUAL_RESET: u32 = 0x0000_0001;
pub const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
pub const MAX_TLS_SLOTS: u32 = 1088;
pub const MAX_FLS_SLOTS: u32 = 4096;
/// Win32 `MAXIMUM_WAIT_OBJECTS` limit for `WaitForMultipleObjects`.
pub const MAXIMUM_WAIT_OBJECTS: usize = 64;
/// Maximum simultaneous sync handles (events, semaphores, mutexes, timers, threads).
pub const MAX_SYNC_OBJECTS: usize = 65_536;
/// Maximum UTF-8 byte length stored for `SetThreadDescription`.
pub const MAX_THREAD_DESCRIPTION_BYTES: usize = 4_096;
/// Maximum UTF-8 byte length permitted for named mutex keys.
pub const MAX_MUTEX_NAME_BYTES: usize = 1_024;
/// Maximum queued entries retained in the waitable-timer scheduler heap before stale pruning.
const MAX_SCHEDULED_TIMER_QUEUE: usize = 4_096;
/// Safe upper horizon (10 years) used when clamping extreme `Instant` arithmetic.
const MAX_TIMER_HORIZON: Duration = Duration::from_secs(10 * 365 * 24 * 3600);
const ADDRESS_WAIT_SHARDS: usize = 64;
const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;

fn checked_instant_after(now: Instant, dur: Duration) -> Instant {
    now.checked_add(dur)
        .or_else(|| now.checked_add(MAX_TIMER_HORIZON))
        .unwrap_or(now)
}

fn sanitize_thread_name(name: &str) -> String {
    let before_nul = name.split('\0').next().unwrap_or("");
    let mut out = String::new();
    for ch in before_nul.chars() {
        if out.len() + ch.len_utf8() > 64 {
            break;
        }
        out.push(ch);
    }
    if out.is_empty() {
        "al-guest-thread".to_owned()
    } else {
        out
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut out = String::with_capacity(max_bytes);
    for ch in s.chars() {
        if out.len() + ch.len_utf8() > max_bytes {
            break;
        }
        out.push(ch);
    }
    out
}

/// Callback invoked when an FLS slot is freed or when a thread/fiber exits with a non-zero slot value.
pub type FlsCallback = Arc<dyn Fn(u64) + Send + Sync>;

/// First user-allocatable TLS index (slot `0` is reserved to match Windows `ntdll`/`kernel32`).
const FIRST_USER_TLS_SLOT: u32 = 1;
/// First user-allocatable FLS index (slot `0` is reserved to match Windows `ntdll`/`kernel32`).
const FIRST_USER_FLS_SLOT: u32 = 1;

#[derive(Debug)]
struct TlsTable {
    next_slot: u32,
    free_slots: Vec<u32>,
    active_slots: BTreeSet<u32>,
    values: HashMap<(ThreadId, u32), u64>,
}

impl Default for TlsTable {
    fn default() -> Self {
        Self {
            next_slot: FIRST_USER_TLS_SLOT,
            free_slots: Vec::new(),
            active_slots: BTreeSet::new(),
            values: HashMap::new(),
        }
    }
}

struct FlsTable {
    next_slot: u32,
    free_slots: Vec<u32>,
    callbacks: BTreeMap<u32, Option<FlsCallback>>,
    values: HashMap<(ThreadId, u32), u64>,
}

impl Default for FlsTable {
    fn default() -> Self {
        Self {
            next_slot: FIRST_USER_FLS_SLOT,
            free_slots: Vec::new(),
            callbacks: BTreeMap::new(),
            values: HashMap::new(),
        }
    }
}

impl std::fmt::Debug for FlsTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlsTable")
            .field("next_slot", &self.next_slot)
            .field("free_slots_len", &self.free_slots.len())
            .field("active_slots_len", &self.callbacks.len())
            .field("values_len", &self.values.len())
            .finish()
    }
}

struct ThreadExitCleanupEntry {
    tls: Weak<Mutex<TlsTable>>,
    fls: Weak<Mutex<FlsTable>>,
}

struct ThreadExitRegistry {
    tid: ThreadId,
    entries: Vec<ThreadExitCleanupEntry>,
}

impl Drop for ThreadExitRegistry {
    fn drop(&mut self) {
        for entry in &self.entries {
            if let (Some(tls), Some(fls)) = (entry.tls.upgrade(), entry.fls.upgrade()) {
                cleanup_thread_tls_fls(self.tid, &tls, &fls);
            }
        }
    }
}

thread_local! {
    static THREAD_EXIT_REGISTRY: RefCell<Option<ThreadExitRegistry>> = const { RefCell::new(None) };
}

fn register_current_thread_cleanup(tls: &Arc<Mutex<TlsTable>>, fls: &Arc<Mutex<FlsTable>>) {
    let tid = thread::current().id();
    let tls_ptr = Arc::as_ptr(tls) as usize;
    let _ = THREAD_EXIT_REGISTRY.try_with(|cell| {
        let mut guard = cell.borrow_mut();
        let reg = guard.get_or_insert_with(|| ThreadExitRegistry {
            tid,
            entries: Vec::new(),
        });
        let already = reg.entries.iter().any(|e| {
            e.tls
                .upgrade()
                .is_some_and(|arc| (Arc::as_ptr(&arc) as usize) == tls_ptr)
        });
        if !already {
            reg.entries.push(ThreadExitCleanupEntry {
                tls: Arc::downgrade(tls),
                fls: Arc::downgrade(fls),
            });
        }
    });
}

/// Runs and drains all registered TLS/FLS cleanup entries for the current thread
/// immediately while guest TEB, thunk arenas, and sidecar DLL mappings are still live.
///
/// Calling this before tearing down a guest main thread's TEB and thunk arenas prevents
/// glibc's `__call_tls_dtors()` from invoking guest FLS destructors (such as `msvcr120.dll`
/// `_freefls` -> `HeapFree`) after `ExecutableThunkArena` has already been unmapped.
pub fn cleanup_current_thread_tls_fls() {
    let reg = THREAD_EXIT_REGISTRY
        .try_with(|cell| cell.borrow_mut().take())
        .ok()
        .flatten();
    if let Some(reg) = reg {
        drop(reg);
    }
}

/// Drains registered TLS/FLS cleanup entries for the current thread without invoking
/// guest FLS callbacks (used on early loader/startup error paths where guest images
/// or thunk arenas are being torn down before normal guest execution).
pub fn disarm_current_thread_tls_fls_cleanup() {
    let reg = THREAD_EXIT_REGISTRY
        .try_with(|cell| cell.borrow_mut().take())
        .ok()
        .flatten();
    if let Some(mut reg) = reg {
        let tid = reg.tid;
        for entry in reg.entries.drain(..) {
            if let (Some(tls), Some(fls)) = (entry.tls.upgrade(), entry.fls.upgrade()) {
                {
                    let mut tbl = tls
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    tbl.values.retain(|&(t, _), _| t != tid);
                }
                {
                    let mut tbl = fls
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    tbl.values.retain(|&(t, _), _| t != tid);
                }
            }
        }
    }
}

fn cleanup_thread_tls_fls(tid: ThreadId, tls: &Mutex<TlsTable>, fls: &Mutex<FlsTable>) {
    {
        let mut tbl = tls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tbl.values.retain(|&(t, _), _| t != tid);
    }

    // Iterate up to 4 passes in case an FLS destructor stores into another FLS slot.
    for _ in 0..4 {
        let mut pending: Vec<(FlsCallback, u64)> = Vec::new();
        {
            let mut tbl = fls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let matching_slots: Vec<(u32, u64)> = tbl
                .values
                .iter()
                .filter_map(|(&(t, slot), &val)| if t == tid { Some((slot, val)) } else { None })
                .collect();
            if matching_slots.is_empty() {
                break;
            }
            for (slot, val) in matching_slots {
                tbl.values.remove(&(tid, slot));
                if val != 0 {
                    if let Some(Some(cb)) = tbl.callbacks.get(&slot) {
                        pending.push((Arc::clone(cb), val));
                    }
                }
            }
        }
        if pending.is_empty() {
            break;
        }
        for (cb, val) in pending {
            cb(val);
        }
    }
}

#[derive(Debug, Default)]
struct SrwInner {
    exclusive: bool,
    shared_readers: u32,
    waiting_writers: u32,
}

#[derive(Debug)]
struct SrwLockState {
    inner: Mutex<SrwInner>,
    readers_cv: Condvar,
    writers_cv: Condvar,
}

impl SrwLockState {
    fn new() -> Self {
        Self {
            inner: Mutex::new(SrwInner::default()),
            readers_cv: Condvar::new(),
            writers_cv: Condvar::new(),
        }
    }
}

#[derive(Debug, Default)]
struct WaiterNodeState {
    woken: bool,
    cancelled: bool,
}

#[derive(Debug)]
struct WaiterNode {
    state: Mutex<WaiterNodeState>,
    cv: Condvar,
}

impl WaiterNode {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(WaiterNodeState::default()),
            cv: Condvar::new(),
        })
    }

    fn try_wake(&self) -> bool {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.cancelled || st.woken {
            return false;
        }
        st.woken = true;
        self.cv.notify_one();
        true
    }
}

#[derive(Debug, Default)]
struct ConditionVariableState {
    waiters: Mutex<VecDeque<Arc<WaiterNode>>>,
}

#[inline]
fn addr_bucket_index(addr: u64, shards: usize) -> usize {
    // Mix high and low address bits across power-of-two shards.
    let mixed = addr ^ (addr >> 12) ^ (addr >> 24);
    (mixed as usize) & (shards - 1)
}

#[inline]
fn addr_wait_shard(addr: u64) -> usize {
    addr_bucket_index(addr, ADDRESS_WAIT_SHARDS)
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

#[derive(Debug, Default)]
struct WinMutexInner {
    owner_tid: Option<u32>,
    recursion: u32,
    abandoned: bool,
}

#[derive(Debug)]
struct WinMutexState {
    _name: Option<String>,
    inner: Mutex<WinMutexInner>,
    cv: Condvar,
}

#[derive(Debug)]
struct TimerInner {
    manual_reset: bool,
    high_resolution: bool,
    signaled: bool,
    generation: u64,
    period: Option<Duration>,
}

#[derive(Debug)]
struct TimerState {
    inner: Mutex<TimerInner>,
    cv: Condvar,
}

#[derive(Clone)]
struct ScheduledTimerEntry {
    due: Instant,
    seq: u64,
    generation: u64,
    timer: Weak<TimerState>,
    any_signal: Weak<(Mutex<u64>, Condvar)>,
}

impl PartialEq for ScheduledTimerEntry {
    fn eq(&self, other: &Self) -> bool {
        self.due == other.due && self.seq == other.seq
    }
}

impl Eq for ScheduledTimerEntry {}

impl PartialOrd for ScheduledTimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScheduledTimerEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.due
            .cmp(&other.due)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

#[derive(Default)]
struct TimerSchedulerQueue {
    shutdown: bool,
    next_seq: u64,
    heap: BinaryHeap<Reverse<ScheduledTimerEntry>>,
}

struct TimerScheduler {
    shared: Arc<(Mutex<TimerSchedulerQueue>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for TimerScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimerScheduler").finish()
    }
}

impl TimerScheduler {
    fn new() -> Self {
        Self {
            shared: Arc::new((Mutex::new(TimerSchedulerQueue::default()), Condvar::new())),
            worker: Mutex::new(None),
        }
    }

    fn ensure_started(&self) {
        let mut worker = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if worker.is_some() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let handle = thread::Builder::new()
            .name("al-waitable-timer".to_owned())
            .spawn(move || Self::worker_loop(shared))
            .expect("spawn al-waitable-timer thread");
        *worker = Some(handle);
    }

    fn worker_loop(shared: Arc<(Mutex<TimerSchedulerQueue>, Condvar)>) {
        let (lock, cv) = &*shared;
        loop {
            let mut due_entries = Vec::new();
            {
                let mut q = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    if q.shutdown {
                        return;
                    }
                    let now = Instant::now();
                    while let Some(Reverse(top)) = q.heap.peek() {
                        if top.due <= now {
                            if let Some(Reverse(entry)) = q.heap.pop() {
                                due_entries.push(entry);
                            }
                        } else {
                            break;
                        }
                    }
                    if !due_entries.is_empty() {
                        break;
                    }
                    match q.heap.peek() {
                        None => {
                            q = cv
                                .wait(q)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        Some(Reverse(top)) => {
                            let wait_dur = top.due.saturating_duration_since(Instant::now());
                            if wait_dur.is_zero() {
                                continue;
                            }
                            let (next_q, _) = cv
                                .wait_timeout(q, wait_dur)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            q = next_q;
                        }
                    }
                }
            }

            let mut rearm = Vec::new();
            for entry in due_entries {
                let Some(timer) = entry.timer.upgrade() else {
                    continue;
                };
                let fired = {
                    let mut g = timer
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if g.generation != entry.generation {
                        false
                    } else {
                        g.signaled = true;
                        if g.manual_reset {
                            timer.cv.notify_all();
                        } else {
                            timer.cv.notify_one();
                        }
                        if let Some(period) = g.period {
                            let now = Instant::now();
                            let next_due = checked_instant_after(entry.due, period).max(now);
                            rearm.push(ScheduledTimerEntry {
                                due: next_due,
                                seq: 0,
                                generation: entry.generation,
                                timer: entry.timer.clone(),
                                any_signal: entry.any_signal.clone(),
                            });
                        }
                        true
                    }
                };
                if fired {
                    if let Some(any_sig) = entry.any_signal.upgrade() {
                        let (alock, acv) = &*any_sig;
                        let mut gen = alock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        *gen = gen.wrapping_add(1);
                        acv.notify_all();
                    }
                }
            }

            if !rearm.is_empty() {
                let mut q = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !q.shutdown {
                    for mut item in rearm {
                        let seq = q.next_seq;
                        q.next_seq = q.next_seq.wrapping_add(1);
                        item.seq = seq;
                        q.heap.push(Reverse(item));
                    }
                }
            }
        }
    }

    fn schedule(
        &self,
        due: Instant,
        generation: u64,
        timer: &Arc<TimerState>,
        any_signal: &Arc<(Mutex<u64>, Condvar)>,
    ) {
        self.ensure_started();
        let (lock, cv) = &*self.shared;
        let mut q = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = q.next_seq;
        q.next_seq = q.next_seq.wrapping_add(1);
        if q.heap.len() >= MAX_SCHEDULED_TIMER_QUEUE {
            q.heap.retain(|Reverse(item)| {
                item.timer.upgrade().is_some_and(|t| {
                    t.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .generation
                        == item.generation
                })
            });
        }
        q.heap.push(Reverse(ScheduledTimerEntry {
            due,
            seq,
            generation,
            timer: Arc::downgrade(timer),
            any_signal: Arc::downgrade(any_signal),
        }));
        cv.notify_one();
    }
}

impl Drop for TimerScheduler {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.shutdown = true;
            cv.notify_all();
        }
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(jh) = handle {
            let _ = jh.join();
        }
    }
}

#[derive(Debug, Clone)]
enum SyncObject {
    Event(Arc<EventState>),
    Semaphore(Arc<SemaphoreState>),
    Mutex(Arc<WinMutexState>),
    Thread(Arc<ThreadState>),
    Timer(Arc<TimerState>),
}

#[derive(Debug, Clone)]
pub struct FiberRecord {
    pub fiber_id: u64,
    pub stack_commit: usize,
    pub stack_reserve: usize,
    pub flags: u32,
    pub start_address: u64,
    pub parameter: u64,
    pub owner_os_tid: Option<ThreadId>,
    pub is_thread_fiber: bool,
    pub switch_count: u64,
}

#[derive(Debug, Default)]
struct InitOnceInner {
    in_progress: bool,
    async_in_progress: bool,
    completed: bool,
    context: u64,
}

#[derive(Debug)]
struct InitOnceState {
    inner: Mutex<InitOnceInner>,
    cv: Condvar,
}

impl InitOnceState {
    fn new() -> Self {
        Self {
            inner: Mutex::new(InitOnceInner::default()),
            cv: Condvar::new(),
        }
    }
}

/// Result of calling [`ThreadingRuntime::init_once_begin_initialize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitOnceBeginResult {
    pub succeeded: bool,
    pub pending: bool,
    pub context: u64,
}

/// Thread-safe Win64 thread, synchronization, dynamic TLS/FLS, fiber state, and waitable timer runtime.
#[derive(Debug)]
pub struct ThreadingRuntime {
    next_handle: Arc<AtomicU64>,
    next_win_tid: AtomicU32,
    tid_map: Mutex<HashMap<ThreadId, u32>>,
    thread_descriptions: Mutex<BTreeMap<u32, String>>,
    next_fiber_id: AtomicU64,
    fibers: Mutex<BTreeMap<u64, FiberRecord>>,
    thread_current_fiber: Mutex<HashMap<ThreadId, u64>>,
    tls: Arc<Mutex<TlsTable>>,
    fls: Arc<Mutex<FlsTable>>,
    srw_locks: Vec<Mutex<BTreeMap<u64, Arc<SrwLockState>>>>,
    cond_vars: Mutex<BTreeMap<u64, Arc<ConditionVariableState>>>,
    init_onces: Mutex<BTreeMap<u64, Arc<InitOnceState>>>,
    addr_wait_shards: Vec<Mutex<BTreeMap<u64, VecDeque<Arc<WaiterNode>>>>>,
    sync_objects: Mutex<BTreeMap<u64, SyncObject>>,
    named_mutexes: Mutex<BTreeMap<String, Weak<WinMutexState>>>,
    all_mutexes: Mutex<Vec<Weak<WinMutexState>>>,
    any_signal: Arc<(Mutex<u64>, Condvar)>,
    timer_scheduler: TimerScheduler,
    exiting: AtomicBool,
    exit_cv: (Mutex<bool>, Condvar),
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
        let mut addr_wait_shards = Vec::with_capacity(ADDRESS_WAIT_SHARDS);
        let mut srw_locks = Vec::with_capacity(ADDRESS_WAIT_SHARDS);
        for _ in 0..ADDRESS_WAIT_SHARDS {
            addr_wait_shards.push(Mutex::new(BTreeMap::new()));
            srw_locks.push(Mutex::new(BTreeMap::new()));
        }
        Self {
            next_handle,
            next_win_tid: AtomicU32::new(1),
            tid_map: Mutex::new(HashMap::new()),
            thread_descriptions: Mutex::new(BTreeMap::new()),
            next_fiber_id: AtomicU64::new(0x0000_F1B0_0001_0000),
            fibers: Mutex::new(BTreeMap::new()),
            thread_current_fiber: Mutex::new(HashMap::new()),
            tls: Arc::new(Mutex::new(TlsTable::default())),
            fls: Arc::new(Mutex::new(FlsTable::default())),
            srw_locks,
            cond_vars: Mutex::new(BTreeMap::new()),
            init_onces: Mutex::new(BTreeMap::new()),
            addr_wait_shards,
            sync_objects: Mutex::new(BTreeMap::new()),
            named_mutexes: Mutex::new(BTreeMap::new()),
            all_mutexes: Mutex::new(Vec::new()),
            any_signal: Arc::new((Mutex::new(0), Condvar::new())),
            timer_scheduler: TimerScheduler::new(),
            exiting: AtomicBool::new(false),
            exit_cv: (Mutex::new(false), Condvar::new()),
        }
    }

    fn alloc_sync_handle(&self) -> u64 {
        loop {
            let id = self.next_handle.fetch_add(1, Ordering::Relaxed);
            if id != 0 && id != u64::MAX && id != u64::MAX - 1 {
                return id;
            }
        }
    }

    fn track_mutex_weak(&self, mtx: &Arc<WinMutexState>) {
        let mut all = self
            .all_mutexes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        all.retain(|w| w.strong_count() > 0);
        all.push(Arc::downgrade(mtx));
    }

    /// Signals process-wide exit so any guest thread parked in waits, sleeps,
    /// condition variables, SRW locks, or `WaitOnAddress` wakes immediately.
    pub fn signal_process_exit(&self) {
        self.exiting.store(true, Ordering::Release);
        {
            let mut flag = self
                .exit_cv
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *flag = true;
            self.exit_cv.1.notify_all();
        }
        let objs: Vec<SyncObject> = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for obj in objs {
            match obj {
                SyncObject::Event(ev) => {
                    let _g = ev
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    ev.cv.notify_all();
                }
                SyncObject::Semaphore(sem) => {
                    let _g = sem
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    sem.cv.notify_all();
                }
                SyncObject::Mutex(mtx) => {
                    let _g = mtx
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    mtx.cv.notify_all();
                }
                SyncObject::Thread(th) => {
                    let _g = th
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    th.cv.notify_all();
                }
                SyncObject::Timer(tm) => {
                    let _g = tm
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    tm.cv.notify_all();
                }
            }
        }
        self.notify_any_signal();
        let cvs: Vec<Arc<ConditionVariableState>> = self
            .cond_vars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for cv in cvs {
            let q = cv
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for w in q.iter() {
                let _g = w
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                w.cv.notify_all();
            }
        }
        for shard in &self.addr_wait_shards {
            let map = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for q in map.values() {
                for w in q.iter() {
                    let _g = w
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    w.cv.notify_all();
                }
            }
        }
        for shard in &self.srw_locks {
            let map = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for srw in map.values() {
                let _g = srw
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                srw.writers_cv.notify_all();
                srw.readers_cv.notify_all();
            }
        }
        let inits: Vec<Arc<InitOnceState>> = self
            .init_onces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for init in inits {
            let _g = init
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            init.cv.notify_all();
        }
    }

    /// Reports whether process-wide exit has been signaled.
    #[must_use]
    pub fn is_process_exiting(&self) -> bool {
        self.exiting.load(Ordering::Acquire)
    }

    /// Sleeps for up to `ms` milliseconds, waking early if [`Self::signal_process_exit`] is called.
    pub fn sleep_interruptible(&self, ms: u32) {
        if self.exiting.load(Ordering::Acquire) {
            return;
        }
        if ms == 0 {
            thread::yield_now();
            return;
        }
        let deadline = checked_instant_after(Instant::now(), Duration::from_millis(u64::from(ms)));
        let mut flag = self
            .exit_cv
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*flag && !self.exiting.load(Ordering::Acquire) {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let (next, tr) = self
                .exit_cv
                .1
                .wait_timeout(flag, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            flag = next;
            if tr.timed_out() {
                break;
            }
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

    fn current_win_tid_silent(&self) -> u32 {
        let os_tid = thread::current().id();
        let mut map = self
            .tid_map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *map.entry(os_tid)
            .or_insert_with(|| self.next_win_tid.fetch_add(1, Ordering::Relaxed))
    }

    fn resolve_thread_win_tid(&self, thread_handle: u64) -> Option<u32> {
        if thread_handle == 0
            || thread_handle == 0xFFFF_FFFF_FFFF_FFFEu64
            || thread_handle == u64::MAX - 1
        {
            return Some(self.current_win_tid_silent());
        }
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&thread_handle)
            .cloned();
        match obj {
            Some(SyncObject::Thread(st)) => Some(st.win_tid),
            _ => None,
        }
    }

    /// `SetThreadDescription` shim storing per-thread UTF-8 description names cleanly.
    pub fn set_thread_description(
        &self,
        thread_handle: u64,
        description: impl Into<String>,
        recorder: &FlightRecorder,
    ) -> Result<(), AlError> {
        let tid = self.resolve_thread_win_tid(thread_handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::threading",
                format!("SetThreadDescription unknown thread handle 0x{thread_handle:x}"),
            )
        })?;
        let clean_desc = truncate_utf8_bytes(&description.into(), MAX_THREAD_DESCRIPTION_BYTES);
        self.thread_descriptions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(tid, clean_desc);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "SetThreadDescription",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    /// `GetThreadDescription` shim retrieving the stored thread description.
    pub fn get_thread_description(
        &self,
        thread_handle: u64,
        recorder: &FlightRecorder,
    ) -> Result<String, AlError> {
        let tid = self.resolve_thread_win_tid(thread_handle).ok_or_else(|| {
            AlError::invalid_input(
                "hle::threading",
                format!("GetThreadDescription unknown thread handle 0x{thread_handle:x}"),
            )
        })?;
        let name = self
            .thread_descriptions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&tid)
            .cloned()
            .unwrap_or_default();
        recorder.record_hle_call(
            "KERNEL32.dll",
            "GetThreadDescription",
            HleCallDisposition::Handled,
        );
        Ok(name)
    }

    /// `SwitchToThread` shim yielding the calling OS thread slice.
    pub fn switch_to_thread(&self, recorder: &FlightRecorder) -> bool {
        thread::yield_now();
        recorder.record_hle_call(
            "KERNEL32.dll",
            "SwitchToThread",
            HleCallDisposition::Handled,
        );
        true
    }

    /// `ConvertThreadToFiberEx` / `ConvertThreadToFiber` pure-std fiber table entry.
    pub fn convert_thread_to_fiber_ex(
        &self,
        parameter: u64,
        flags: u32,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        let os_tid = thread::current().id();
        let mut active_map = self
            .thread_current_fiber
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&existing) = active_map.get(&os_tid) {
            return Err(AlError::invalid_input(
                "hle::threading",
                format!("thread already converted to fiber 0x{existing:x}"),
            ));
        }
        let fiber_id = self.next_fiber_id.fetch_add(16, Ordering::Relaxed);
        self.fibers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                fiber_id,
                FiberRecord {
                    fiber_id,
                    stack_commit: 0,
                    stack_reserve: 0,
                    flags,
                    start_address: 0,
                    parameter,
                    owner_os_tid: Some(os_tid),
                    is_thread_fiber: true,
                    switch_count: 1,
                },
            );
        active_map.insert(os_tid, fiber_id);
        let sym = if flags != 0 {
            "ConvertThreadToFiberEx"
        } else {
            "ConvertThreadToFiber"
        };
        recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
        Ok(fiber_id)
    }

    /// `CreateFiberEx` / `CreateFiber` creating a cooperative fiber descriptor in pure std.
    pub fn create_fiber_ex(
        &self,
        stack_commit: usize,
        stack_reserve: usize,
        flags: u32,
        start_address: u64,
        parameter: u64,
        recorder: &FlightRecorder,
    ) -> u64 {
        const MAX_FIBERS: usize = 4_096;
        let mut fibers = self
            .fibers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sym = if flags != 0 || stack_commit != stack_reserve {
            "CreateFiberEx"
        } else {
            "CreateFiber"
        };
        if fibers.len() >= MAX_FIBERS {
            drop(fibers);
            recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
            return 0;
        }
        let fiber_id = self.next_fiber_id.fetch_add(16, Ordering::Relaxed);
        fibers.insert(
            fiber_id,
            FiberRecord {
                fiber_id,
                stack_commit,
                stack_reserve: stack_reserve.max(stack_commit),
                flags,
                start_address,
                parameter,
                owner_os_tid: None,
                is_thread_fiber: false,
                switch_count: 0,
            },
        );
        drop(fibers);
        recorder.record_hle_call("KERNEL32.dll", sym, HleCallDisposition::Handled);
        fiber_id
    }

    /// `SwitchToFiber` updating active fiber ownership cleanly and returning `(prev_fiber, entry, param)`.
    pub fn switch_to_fiber(
        &self,
        target_fiber_id: u64,
        recorder: &FlightRecorder,
    ) -> Result<(u64, u64, u64), AlError> {
        let os_tid = thread::current().id();
        let mut active_map = self
            .thread_current_fiber
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev_fiber = active_map.get(&os_tid).copied().unwrap_or(0);
        let mut fibers = self
            .fibers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Validate target BEFORE mutating prev_fiber so failed switches never corrupt ownership.
        {
            let target = fibers.get(&target_fiber_id).ok_or_else(|| {
                AlError::invalid_input(
                    "hle::threading",
                    format!("SwitchToFiber unknown fiber 0x{target_fiber_id:x}"),
                )
            })?;
            if let Some(other_tid) = target.owner_os_tid {
                if other_tid != os_tid {
                    return Err(AlError::invalid_input(
                        "hle::threading",
                        format!("fiber 0x{target_fiber_id:x} is active on another OS thread"),
                    ));
                }
            }
        }
        if prev_fiber != target_fiber_id {
            if let Some(prev) = fibers.get_mut(&prev_fiber) {
                prev.owner_os_tid = None;
            }
        }
        let target = fibers.get_mut(&target_fiber_id).ok_or_else(|| {
            AlError::invalid_input(
                "hle::threading",
                format!("SwitchToFiber unknown fiber 0x{target_fiber_id:x}"),
            )
        })?;
        target.owner_os_tid = Some(os_tid);
        target.switch_count = target.switch_count.saturating_add(1);
        let ret = (prev_fiber, target.start_address, target.parameter);
        active_map.insert(os_tid, target_fiber_id);
        recorder.record_hle_call("KERNEL32.dll", "SwitchToFiber", HleCallDisposition::Handled);
        Ok(ret)
    }

    /// `DeleteFiber` destroying a fiber descriptor cleanly.
    pub fn delete_fiber(&self, fiber_id: u64, recorder: &FlightRecorder) -> bool {
        let mut active_map = self
            .thread_current_fiber
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        active_map.retain(|_, &mut active_id| active_id != fiber_id);
        let removed = self
            .fibers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&fiber_id)
            .is_some();
        recorder.record_hle_call("KERNEL32.dll", "DeleteFiber", HleCallDisposition::Handled);
        removed
    }

    /// `GetCurrentFiber` returning the calling thread's active fiber ID (0 if not converted).
    pub fn get_current_fiber(&self, recorder: &FlightRecorder) -> u64 {
        let id = self
            .thread_current_fiber
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&thread::current().id())
            .copied()
            .unwrap_or(0);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "GetCurrentFiber",
            HleCallDisposition::Handled,
        );
        id
    }

    /// `GetFiberData` returning the calling thread's active fiber parameter pointer.
    pub fn get_fiber_data(&self, recorder: &FlightRecorder) -> u64 {
        let cur = self
            .thread_current_fiber
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&thread::current().id())
            .copied()
            .unwrap_or(0);
        let param = self
            .fibers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&cur)
            .map_or(0, |f| f.parameter);
        recorder.record_hle_call("KERNEL32.dll", "GetFiberData", HleCallDisposition::Handled);
        param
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

    /// Allocates a dynamic TLS index (`TlsAlloc`), reserving slot `0` like Windows.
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
        register_current_thread_cleanup(&self.tls, &self.fls);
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

    /// Releases a dynamic TLS slot across all threads (`TlsFree`). Rejects reserved slot `0`.
    pub fn tls_free(&self, slot: u32, recorder: &FlightRecorder) -> bool {
        let ok = if slot == 0 {
            false
        } else {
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

    /// Allocates a Fiber Local Storage slot (`FlsAlloc`) with an optional exit destructor callback, reserving slot `0`.
    pub fn fls_alloc(&self, callback: Option<FlsCallback>, recorder: &FlightRecorder) -> u32 {
        let slot = {
            let mut tbl = self
                .fls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(reused) = tbl.free_slots.pop() {
                tbl.callbacks.insert(reused, callback);
                reused
            } else if tbl.next_slot < MAX_FLS_SLOTS {
                let s = tbl.next_slot;
                tbl.next_slot += 1;
                tbl.callbacks.insert(s, callback);
                s
            } else {
                FLS_OUT_OF_INDEXES
            }
        };
        recorder.record_hle_call("KERNEL32.dll", "FlsAlloc", HleCallDisposition::Handled);
        slot
    }

    /// Sets the calling thread/fiber's value for FLS `slot` (`FlsSetValue`).
    pub fn fls_set_value(&self, slot: u32, value: u64, recorder: &FlightRecorder) -> bool {
        register_current_thread_cleanup(&self.tls, &self.fls);
        let os_tid = thread::current().id();
        let ok = {
            let mut tbl = self
                .fls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if tbl.callbacks.contains_key(&slot) {
                if value == 0 {
                    tbl.values.remove(&(os_tid, slot));
                } else {
                    tbl.values.insert((os_tid, slot), value);
                }
                true
            } else {
                false
            }
        };
        recorder.record_hle_call("KERNEL32.dll", "FlsSetValue", HleCallDisposition::Handled);
        ok
    }

    /// Reads the calling thread/fiber's value for FLS `slot` (`FlsGetValue`), defaulting to `0`.
    pub fn fls_get_value(&self, slot: u32, recorder: &FlightRecorder) -> u64 {
        let os_tid = thread::current().id();
        let val = {
            let tbl = self
                .fls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if tbl.callbacks.contains_key(&slot) {
                tbl.values.get(&(os_tid, slot)).copied().unwrap_or(0)
            } else {
                0
            }
        };
        recorder.record_hle_call("KERNEL32.dll", "FlsGetValue", HleCallDisposition::Handled);
        val
    }

    /// Frees an FLS slot (`FlsFree`), invoking its destructor for every thread/fiber holding a non-zero value. Rejects reserved slot `0`.
    pub fn fls_free(&self, slot: u32, recorder: &FlightRecorder) -> bool {
        let (ok, callback, values_to_destroy) = if slot == 0 {
            (false, None, Vec::new())
        } else {
            let mut tbl = self
                .fls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cb_opt) = tbl.callbacks.remove(&slot) {
                let mut vals = Vec::new();
                tbl.values.retain(|&(_, s), &mut v| {
                    if s == slot {
                        if v != 0 {
                            vals.push(v);
                        }
                        false
                    } else {
                        true
                    }
                });
                tbl.free_slots.push(slot);
                (true, cb_opt, vals)
            } else {
                (false, None, Vec::new())
            }
        };
        if let Some(cb) = callback {
            for val in values_to_destroy {
                cb(val);
            }
        }
        recorder.record_hle_call("KERNEL32.dll", "FlsFree", HleCallDisposition::Handled);
        ok
    }

    /// Explicitly runs TLS cleanup and FLS destructors for the calling thread.
    pub fn notify_current_thread_exit(&self) {
        cleanup_thread_tls_fls(thread::current().id(), &self.tls, &self.fls);
    }

    /// Returns the number of currently allocated TLS slots.
    #[must_use]
    pub fn active_tls_slot_count(&self) -> usize {
        self.tls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active_slots
            .len()
    }

    /// Returns the number of live `(ThreadId, slot)` entries in the dynamic TLS value table.
    #[must_use]
    pub fn tls_value_entry_count(&self) -> usize {
        self.tls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values
            .len()
    }

    /// Returns the number of live `(ThreadId, slot)` entries in the FLS value table.
    #[must_use]
    pub fn fls_value_entry_count(&self) -> usize {
        self.fls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values
            .len()
    }

    fn get_or_create_srw(&self, lock_addr: u64) -> Arc<SrwLockState> {
        let shard = addr_bucket_index(lock_addr, self.srw_locks.len());
        let mut map = self.srw_locks[shard]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.entry(lock_addr)
            .or_insert_with(|| Arc::new(SrwLockState::new()))
            .clone()
    }

    fn get_or_create_cv(&self, cv_addr: u64) -> Arc<ConditionVariableState> {
        let mut map = self
            .cond_vars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.entry(cv_addr)
            .or_insert_with(|| Arc::new(ConditionVariableState::default()))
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

    /// `AcquireSRWLockExclusive` shim — writer-preferring exclusive lock without spinlocks.
    pub fn acquire_srw_lock_exclusive(&self, lock_addr: u64, recorder: &FlightRecorder) {
        let srw = self.get_or_create_srw(lock_addr);
        let mut guard = srw
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.waiting_writers = guard.waiting_writers.saturating_add(1);
        while guard.exclusive || guard.shared_readers > 0 {
            if self.exiting.load(Ordering::Acquire) {
                guard.waiting_writers = guard.waiting_writers.saturating_sub(1);
                return;
            }
            guard = srw
                .writers_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.waiting_writers = guard.waiting_writers.saturating_sub(1);
        guard.exclusive = true;
        drop(guard);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "AcquireSRWLockExclusive",
            HleCallDisposition::Handled,
        );
    }

    /// `TryAcquireSRWLockExclusive` shim.
    pub fn try_acquire_srw_lock_exclusive(
        &self,
        lock_addr: u64,
        recorder: &FlightRecorder,
    ) -> bool {
        let srw = self.get_or_create_srw(lock_addr);
        let mut guard = srw
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let acquired = if !guard.exclusive && guard.shared_readers == 0 {
            guard.exclusive = true;
            true
        } else {
            false
        };
        drop(guard);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "TryAcquireSRWLockExclusive",
            HleCallDisposition::Handled,
        );
        acquired
    }

    /// `ReleaseSRWLockExclusive` shim.
    pub fn release_srw_lock_exclusive(&self, lock_addr: u64, recorder: &FlightRecorder) {
        let srw_opt = {
            let shard = addr_bucket_index(lock_addr, self.srw_locks.len());
            self.srw_locks[shard]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&lock_addr)
                .cloned()
        };
        if let Some(srw) = srw_opt {
            let mut guard = srw
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.exclusive = false;
            if guard.waiting_writers > 0 {
                srw.writers_cv.notify_one();
            } else {
                srw.readers_cv.notify_all();
            }
        }
        recorder.record_hle_call(
            "KERNEL32.dll",
            "ReleaseSRWLockExclusive",
            HleCallDisposition::Handled,
        );
    }

    /// `AcquireSRWLockShared` shim — allows concurrent readers while yielding to waiting writers.
    pub fn acquire_srw_lock_shared(&self, lock_addr: u64, recorder: &FlightRecorder) {
        let srw = self.get_or_create_srw(lock_addr);
        let mut guard = srw
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.exclusive || guard.waiting_writers > 0 {
            if self.exiting.load(Ordering::Acquire) {
                return;
            }
            guard = srw
                .readers_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.shared_readers = guard.shared_readers.saturating_add(1);
        drop(guard);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "AcquireSRWLockShared",
            HleCallDisposition::Handled,
        );
    }

    /// `TryAcquireSRWLockShared` shim.
    pub fn try_acquire_srw_lock_shared(&self, lock_addr: u64, recorder: &FlightRecorder) -> bool {
        let srw = self.get_or_create_srw(lock_addr);
        let mut guard = srw
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let acquired = if !guard.exclusive && guard.waiting_writers == 0 {
            guard.shared_readers = guard.shared_readers.saturating_add(1);
            true
        } else {
            false
        };
        drop(guard);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "TryAcquireSRWLockShared",
            HleCallDisposition::Handled,
        );
        acquired
    }

    /// `ReleaseSRWLockShared` shim.
    pub fn release_srw_lock_shared(&self, lock_addr: u64, recorder: &FlightRecorder) {
        let srw_opt = {
            let shard = addr_bucket_index(lock_addr, self.srw_locks.len());
            self.srw_locks[shard]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&lock_addr)
                .cloned()
        };
        if let Some(srw) = srw_opt {
            let mut guard = srw
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.shared_readers = guard.shared_readers.saturating_sub(1);
            if guard.shared_readers == 0 && guard.waiting_writers > 0 {
                srw.writers_cv.notify_one();
            }
        }
        recorder.record_hle_call(
            "KERNEL32.dll",
            "ReleaseSRWLockShared",
            HleCallDisposition::Handled,
        );
    }

    /// `InitializeConditionVariable` shim.
    pub fn initialize_condition_variable(&self, cv_addr: u64, recorder: &FlightRecorder) {
        let _ = self.get_or_create_cv(cv_addr);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "InitializeConditionVariable",
            HleCallDisposition::Handled,
        );
    }

    /// `SleepConditionVariableSRW` shim supporting both exclusive (`flags == 0`) and
    /// shared (`CONDITION_VARIABLE_LOCKMODE_SHARED`) SRW lock modes and finite/infinite timeouts.
    ///
    /// Enqueues the waiter before releasing `lock_addr` so concurrent `WakeConditionVariable` /
    /// `WakeAllConditionVariable` calls never lose a wakeup.
    /// Enqueues a waiter on `cv_addr` BEFORE calling `unlock()`, then re-acquires via `relock()`.
    pub fn sleep_condition_variable_with_unlock<U, R>(
        &self,
        cv_addr: u64,
        timeout_ms: u32,
        unlock: U,
        relock: R,
        api_name: &str,
        recorder: &FlightRecorder,
    ) -> bool
    where
        U: FnOnce(),
        R: FnOnce(),
    {
        let cv_state = self.get_or_create_cv(cv_addr);
        let waiter = WaiterNode::new();

        // Enqueue BEFORE releasing the lock so any waker that acquires the lock
        // afterwards is guaranteed to observe this waiter.
        {
            let mut q = cv_state
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.push_back(Arc::clone(&waiter));
        }

        unlock();

        let woken = wait_on_node(&waiter, timeout_ms, &self.exiting, || {
            let mut q = cv_state
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.retain(|entry| !Arc::ptr_eq(entry, &waiter));
            let mut st = waiter
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.woken {
                true
            } else {
                st.cancelled = true;
                false
            }
        });

        relock();

        recorder.record_hle_call("KERNEL32.dll", api_name, HleCallDisposition::Handled);
        woken
    }

    /// `SleepConditionVariableSRW` shim — atomically sleeps and releases/re-acquires the SRW lock.
    pub fn sleep_condition_variable_srw(
        &self,
        cv_addr: u64,
        lock_addr: u64,
        timeout_ms: u32,
        flags: u32,
        recorder: &FlightRecorder,
    ) -> bool {
        let shared_mode = (flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
        self.sleep_condition_variable_with_unlock(
            cv_addr,
            timeout_ms,
            || {
                if shared_mode {
                    self.release_srw_lock_shared(lock_addr, recorder);
                } else {
                    self.release_srw_lock_exclusive(lock_addr, recorder);
                }
            },
            || {
                if shared_mode {
                    self.acquire_srw_lock_shared(lock_addr, recorder);
                } else {
                    self.acquire_srw_lock_exclusive(lock_addr, recorder);
                }
            },
            "SleepConditionVariableSRW",
            recorder,
        )
    }

    fn get_or_create_init_once(&self, addr: u64) -> Arc<InitOnceState> {
        let mut map = self
            .init_onces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            map.entry(addr)
                .or_insert_with(|| Arc::new(InitOnceState::new())),
        )
    }

    /// `InitOnceInitialize` shim — resets a one-time initialization structure at `init_once_addr`.
    pub fn init_once_initialize(&self, init_once_addr: u64, recorder: &FlightRecorder) {
        self.init_onces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(init_once_addr, Arc::new(InitOnceState::new()));
        recorder.record_hle_call(
            "KERNEL32.dll",
            "InitOnceInitialize",
            HleCallDisposition::Handled,
        );
    }

    /// `InitOnceBeginInitialize` shim following Win32 synchronous, async, and check-only rules.
    pub fn init_once_begin_initialize(
        &self,
        init_once_addr: u64,
        flags: u32,
        recorder: &FlightRecorder,
    ) -> Result<InitOnceBeginResult, AlError> {
        if (flags & INIT_ONCE_CHECK_ONLY) != 0 && (flags & INIT_ONCE_ASYNC) != 0 {
            return Err(AlError::invalid_input(
                "hle::threading",
                "InitOnceBeginInitialize rejects simultaneous INIT_ONCE_CHECK_ONLY and INIT_ONCE_ASYNC",
            ));
        }
        if (flags & INIT_ONCE_CHECK_ONLY) != 0 {
            let state_opt = self
                .init_onces
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&init_once_addr)
                .cloned();
            let result = match state_opt {
                Some(state) => {
                    let g = state
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if g.completed {
                        InitOnceBeginResult {
                            succeeded: true,
                            pending: false,
                            context: g.context,
                        }
                    } else {
                        InitOnceBeginResult {
                            succeeded: false,
                            pending: false,
                            context: 0,
                        }
                    }
                }
                None => InitOnceBeginResult {
                    succeeded: false,
                    pending: false,
                    context: 0,
                },
            };
            recorder.record_hle_call(
                "KERNEL32.dll",
                "InitOnceBeginInitialize",
                HleCallDisposition::Handled,
            );
            return Ok(result);
        }
        let state = self.get_or_create_init_once(init_once_addr);
        let mut guard = state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_async = (flags & INIT_ONCE_ASYNC) != 0;
        let result = loop {
            if guard.completed {
                break Ok(InitOnceBeginResult {
                    succeeded: true,
                    pending: false,
                    context: guard.context,
                });
            }
            if is_async {
                if guard.in_progress && !guard.async_in_progress {
                    break Err(AlError::invalid_input(
                        "hle::threading",
                        "InitOnceBeginInitialize cannot mix INIT_ONCE_ASYNC with synchronous initialization",
                    ));
                }
                guard.in_progress = true;
                guard.async_in_progress = true;
                break Ok(InitOnceBeginResult {
                    succeeded: true,
                    pending: true,
                    context: 0,
                });
            }
            if guard.async_in_progress {
                break Err(AlError::invalid_input(
                    "hle::threading",
                    "InitOnceBeginInitialize cannot mix synchronous init with pending INIT_ONCE_ASYNC",
                ));
            }
            if !guard.in_progress {
                guard.in_progress = true;
                break Ok(InitOnceBeginResult {
                    succeeded: true,
                    pending: true,
                    context: 0,
                });
            }
            if self.exiting.load(Ordering::Acquire) {
                break Ok(InitOnceBeginResult {
                    succeeded: false,
                    pending: false,
                    context: 0,
                });
            }
            guard = state
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        };
        drop(guard);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "InitOnceBeginInitialize",
            HleCallDisposition::Handled,
        );
        result
    }

    /// `InitOnceComplete` shim completing or failing a pending one-time initialization.
    pub fn init_once_complete(
        &self,
        init_once_addr: u64,
        flags: u32,
        context: u64,
        recorder: &FlightRecorder,
    ) -> bool {
        let state_opt = self
            .init_onces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&init_once_addr)
            .cloned();
        let Some(state) = state_opt else {
            recorder.record_hle_call(
                "KERNEL32.dll",
                "InitOnceComplete",
                HleCallDisposition::Handled,
            );
            return false;
        };
        let mut guard = state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ok = if (flags & INIT_ONCE_INIT_FAILED) != 0 {
            if (flags & INIT_ONCE_ASYNC) != 0
                || !guard.in_progress
                || guard.async_in_progress
                || guard.completed
            {
                false
            } else {
                guard.in_progress = false;
                state.cv.notify_one();
                true
            }
        } else if guard.completed || !guard.in_progress {
            false
        } else {
            guard.completed = true;
            guard.in_progress = false;
            guard.async_in_progress = false;
            guard.context = context;
            state.cv.notify_all();
            true
        };
        drop(guard);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "InitOnceComplete",
            HleCallDisposition::Handled,
        );
        ok
    }

    /// `InitOnceExecuteOnce` shim guaranteeing `init_fn` succeeds at most once across threads.
    pub fn init_once_execute_once<F>(
        &self,
        init_once_addr: u64,
        mut init_fn: F,
        context: &mut u64,
        recorder: &FlightRecorder,
    ) -> bool
    where
        F: FnMut(&mut u64) -> bool,
    {
        let Ok(begin) = self.init_once_begin_initialize(init_once_addr, 0, recorder) else {
            return false;
        };
        if !begin.pending {
            *context = begin.context;
            recorder.record_hle_call(
                "KERNEL32.dll",
                "InitOnceExecuteOnce",
                HleCallDisposition::Handled,
            );
            return begin.succeeded;
        }
        let mut local_ctx = *context;
        let ok = if init_fn(&mut local_ctx) {
            let completed = self.init_once_complete(init_once_addr, 0, local_ctx, recorder);
            if completed {
                *context = local_ctx;
            }
            completed
        } else {
            let _ = self.init_once_complete(init_once_addr, INIT_ONCE_INIT_FAILED, 0, recorder);
            false
        };
        recorder.record_hle_call(
            "KERNEL32.dll",
            "InitOnceExecuteOnce",
            HleCallDisposition::Handled,
        );
        ok
    }

    /// `WakeConditionVariable` shim — wakes at most one active waiter without losing signals.
    pub fn wake_condition_variable(&self, cv_addr: u64, recorder: &FlightRecorder) {
        let cv_opt = self
            .cond_vars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&cv_addr)
            .cloned();
        if let Some(cv_state) = cv_opt {
            let mut q = cv_state
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while let Some(node) = q.pop_front() {
                if node.try_wake() {
                    break;
                }
            }
        }
        recorder.record_hle_call(
            "KERNEL32.dll",
            "WakeConditionVariable",
            HleCallDisposition::Handled,
        );
    }

    /// `WakeAllConditionVariable` shim — wakes all currently queued waiters.
    pub fn wake_all_condition_variable(&self, cv_addr: u64, recorder: &FlightRecorder) {
        let cv_opt = self
            .cond_vars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&cv_addr)
            .cloned();
        if let Some(cv_state) = cv_opt {
            let mut q = cv_state
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while let Some(node) = q.pop_front() {
                let _ = node.try_wake();
            }
        }
        recorder.record_hle_call(
            "KERNEL32.dll",
            "WakeAllConditionVariable",
            HleCallDisposition::Handled,
        );
    }

    /// `WaitOnAddress` shim backed by a caller-supplied atomic/memory byte reader.
    ///
    /// Performs the value comparison and waiter insertion under the address shard mutex so
    /// concurrent `WakeByAddressSingle`/`WakeByAddressAll` calls cannot drop wakeups.
    pub fn wait_on_address_with_reader<F>(
        &self,
        addr: u64,
        compare_bytes: &[u8],
        timeout_ms: u32,
        mut read_current: F,
        recorder: &FlightRecorder,
    ) -> bool
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        let size = compare_bytes.len();
        if !matches!(size, 1 | 2 | 4 | 8) {
            recorder.record_hle_call(
                "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
                "WaitOnAddress",
                HleCallDisposition::Handled,
            );
            return false;
        }

        let shard = &self.addr_wait_shards[addr_wait_shard(addr)];
        let waiter = {
            let mut map = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut current = [0u8; 8];
            if !read_current(addr, &mut current[..size]) {
                recorder.record_hle_call(
                    "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
                    "WaitOnAddress",
                    HleCallDisposition::Handled,
                );
                return false;
            }
            if &current[..size] != compare_bytes {
                recorder.record_hle_call(
                    "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
                    "WaitOnAddress",
                    HleCallDisposition::Handled,
                );
                return true;
            }
            let node = WaiterNode::new();
            map.entry(addr).or_default().push_back(Arc::clone(&node));
            node
        };

        let woken = wait_on_node(&waiter, timeout_ms, &self.exiting, || {
            let mut map = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(q) = map.get_mut(&addr) {
                q.retain(|entry| !Arc::ptr_eq(entry, &waiter));
                if q.is_empty() {
                    map.remove(&addr);
                }
            }
            let mut st = waiter
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.woken {
                true
            } else {
                st.cancelled = true;
                false
            }
        });

        recorder.record_hle_call(
            "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
            "WaitOnAddress",
            HleCallDisposition::Handled,
        );
        woken
    }

    /// `WaitOnAddress` shim reading current bytes from [`crate::vmem::GuestVmemManager`].
    pub fn wait_on_address_vmem(
        &self,
        addr: u64,
        compare_bytes: &[u8],
        timeout_ms: u32,
        vmem: &crate::vmem::GuestVmemManager,
        recorder: &FlightRecorder,
    ) -> bool {
        self.wait_on_address_with_reader(
            addr,
            compare_bytes,
            timeout_ms,
            |guest_addr, dst| match vmem.read_guest_bytes(guest_addr, dst.len()) {
                Ok(bytes) if bytes.len() == dst.len() => {
                    dst.copy_from_slice(&bytes);
                    true
                }
                _ => false,
            },
            recorder,
        )
    }

    /// `WakeByAddressSingle` shim — wakes one waiter parked on `addr`.
    pub fn wake_by_address_single(&self, addr: u64, recorder: &FlightRecorder) {
        let shard = &self.addr_wait_shards[addr_wait_shard(addr)];
        {
            let mut map = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(q) = map.get_mut(&addr) {
                while let Some(node) = q.pop_front() {
                    if node.try_wake() {
                        break;
                    }
                }
                if q.is_empty() {
                    map.remove(&addr);
                }
            }
        }
        recorder.record_hle_call(
            "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
            "WakeByAddressSingle",
            HleCallDisposition::Handled,
        );
    }

    /// `WakeByAddressAll` shim — wakes all waiters parked on `addr`.
    pub fn wake_by_address_all(&self, addr: u64, recorder: &FlightRecorder) {
        let shard = &self.addr_wait_shards[addr_wait_shard(addr)];
        {
            let mut map = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(mut q) = map.remove(&addr) {
                while let Some(node) = q.pop_front() {
                    let _ = node.try_wake();
                }
            }
        }
        recorder.record_hle_call(
            "API-MS-WIN-CORE-SYNCH-L1-2-0.dll",
            "WakeByAddressAll",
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
        let mut map = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= MAX_SYNC_OBJECTS {
            drop(map);
            recorder.record_hle_call("KERNEL32.dll", "CreateEventW", HleCallDisposition::Handled);
            return 0;
        }
        let id = self.alloc_sync_handle();
        let ev = Arc::new(EventState {
            inner: Mutex::new(EventInner {
                manual_reset,
                signaled: initial_state,
            }),
            cv: Condvar::new(),
        });
        map.insert(id, SyncObject::Event(ev));
        drop(map);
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

    /// `CreateWaitableTimerExW` / `CreateWaitableTimerW` shim returning an opaque waitable timer handle.
    pub fn create_waitable_timer_ex(&self, flags: u32, recorder: &FlightRecorder) -> u64 {
        let mut map = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= MAX_SYNC_OBJECTS {
            drop(map);
            recorder.record_hle_call(
                "KERNEL32.dll",
                "CreateWaitableTimerExW",
                HleCallDisposition::Handled,
            );
            return 0;
        }
        let id = self.alloc_sync_handle();
        let manual_reset = (flags & CREATE_WAITABLE_TIMER_MANUAL_RESET) != 0;
        let high_resolution = (flags & CREATE_WAITABLE_TIMER_HIGH_RESOLUTION) != 0;
        let timer = Arc::new(TimerState {
            inner: Mutex::new(TimerInner {
                manual_reset,
                high_resolution,
                signaled: false,
                generation: 0,
                period: None,
            }),
            cv: Condvar::new(),
        });
        map.insert(id, SyncObject::Timer(timer));
        drop(map);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "CreateWaitableTimerExW",
            HleCallDisposition::Handled,
        );
        id
    }

    /// `SetWaitableTimer` shim supporting relative 100-ns due times (`< 0`), immediate (`0`),
    /// absolute Win32 FILETIME due times (`> 0`), and optional periodic firing (`period_ms > 0`).
    pub fn set_waitable_timer(
        &self,
        handle: u64,
        due_time_100ns: i64,
        period_ms: i32,
        recorder: &FlightRecorder,
    ) -> Result<bool, AlError> {
        if period_ms < 0 {
            return Err(AlError::invalid_input(
                "hle::threading",
                format!("SetWaitableTimer invalid negative period_ms={period_ms}"),
            ));
        }
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned();
        let Some(SyncObject::Timer(timer)) = obj else {
            recorder.record_hle_call(
                "KERNEL32.dll",
                "SetWaitableTimer",
                HleCallDisposition::Handled,
            );
            return Ok(false);
        };

        let now = Instant::now();
        let due = if due_time_100ns == 0 {
            now
        } else if due_time_100ns < 0 {
            let rel_ns = due_time_100ns.unsigned_abs().saturating_mul(100);
            checked_instant_after(now, Duration::from_nanos(rel_ns))
        } else {
            let target_ft = due_time_100ns as u64;
            let now_unix_100ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| (d.as_nanos() / 100) as u64)
                .unwrap_or(0);
            let now_ft = WINDOWS_TO_UNIX_EPOCH_100NS.saturating_add(now_unix_100ns);
            if target_ft <= now_ft {
                now
            } else {
                checked_instant_after(
                    now,
                    Duration::from_nanos((target_ft - now_ft).saturating_mul(100)),
                )
            }
        };

        let generation = {
            let mut g = timer
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.signaled = false;
            g.generation = g.generation.wrapping_add(1);
            g.period = if period_ms > 0 {
                Some(Duration::from_millis(period_ms as u64))
            } else {
                None
            };
            g.generation
        };
        let _high_res = timer
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .high_resolution;

        self.timer_scheduler
            .schedule(due, generation, &timer, &self.any_signal);

        recorder.record_hle_call(
            "KERNEL32.dll",
            "SetWaitableTimer",
            HleCallDisposition::Handled,
        );
        Ok(true)
    }

    /// `SetWaitableTimerEx` shim supporting extended `tolerable_delay_ms` & wake context.
    pub fn set_waitable_timer_ex(
        &self,
        handle: u64,
        due_time_100ns: i64,
        period_ms: i32,
        _wake_context: Option<u64>,
        _tolerable_delay_ms: u32,
        recorder: &FlightRecorder,
    ) -> Result<bool, AlError> {
        let ok = self.set_waitable_timer(handle, due_time_100ns, period_ms, recorder)?;
        recorder.record_hle_call(
            "KERNEL32.dll",
            "SetWaitableTimerEx",
            HleCallDisposition::Handled,
        );
        Ok(ok)
    }

    /// `CancelWaitableTimer` shim halting future expirations while leaving the current signaled state intact.
    pub fn cancel_waitable_timer(&self, handle: u64, recorder: &FlightRecorder) -> bool {
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned();
        let ok = if let Some(SyncObject::Timer(timer)) = obj {
            let mut g = timer
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.generation = g.generation.wrapping_add(1);
            g.period = None;
            true
        } else {
            false
        };
        recorder.record_hle_call(
            "KERNEL32.dll",
            "CancelWaitableTimer",
            HleCallDisposition::Handled,
        );
        ok
    }

    /// `CreateSemaphoreW` shim returning an opaque handle.
    pub fn create_semaphore(
        &self,
        initial_count: i32,
        maximum_count: i32,
        recorder: &FlightRecorder,
    ) -> Result<u64, AlError> {
        if maximum_count <= 0 || initial_count < 0 || initial_count > maximum_count {
            return Err(AlError::invalid_input(
                "hle::threading",
                format!(
                    "CreateSemaphoreW invalid counts initial={initial_count} max={maximum_count}"
                ),
            ));
        }
        let mut map = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= MAX_SYNC_OBJECTS {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::threading",
                format!("CreateSemaphoreW active handle limit ({MAX_SYNC_OBJECTS}) reached"),
            ));
        }
        let id = self.alloc_sync_handle();
        let sem = Arc::new(SemaphoreState {
            inner: Mutex::new(SemaphoreInner {
                count: initial_count,
                max_count: maximum_count,
            }),
            cv: Condvar::new(),
        });
        map.insert(id, SyncObject::Semaphore(sem));
        drop(map);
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
    ) -> Result<i32, AlError> {
        if release_count <= 0 {
            return Err(AlError::invalid_input(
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
            return Err(AlError::invalid_input(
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
                return Err(AlError::invalid_input(
                    "hle::threading",
                    "ReleaseSemaphore count overflow",
                ));
            };
            if next > g.max_count {
                return Err(AlError::invalid_input(
                    "hle::threading",
                    format!(
                        "ReleaseSemaphore count {next} exceeds max_count {}",
                        g.max_count
                    ),
                ));
            }
            let prev = g.count;
            g.count = next;
            if release_count == 1 {
                sem.cv.notify_one();
            } else {
                sem.cv.notify_all();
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

    /// `CreateMutexA`/`CreateMutexW` shim returning `(handle, already_exists)`.
    ///
    /// When a live named mutex already exists, a handle to the existing object is returned with
    /// `already_exists = true` and ownership is not transferred even if `initial_owner` is set.
    pub fn create_mutex(
        &self,
        initial_owner: bool,
        name: Option<&str>,
        recorder: &FlightRecorder,
    ) -> (u64, bool) {
        if self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
            >= MAX_SYNC_OBJECTS
        {
            recorder.record_hle_call("KERNEL32.dll", "CreateMutexW", HleCallDisposition::Handled);
            return (0, false);
        }
        let caller_tid = self.current_win_tid_silent();
        let clean_name = name
            .filter(|s| !s.is_empty())
            .map(|s| truncate_utf8_bytes(s, MAX_MUTEX_NAME_BYTES));
        let (mtx, already_exists) = if let Some(ref key) = clean_name {
            let mut named = self
                .named_mutexes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            named.retain(|_, weak| weak.strong_count() > 0);
            if let Some(existing) = named.get(key).and_then(Weak::upgrade) {
                (existing, true)
            } else {
                let created = Arc::new(WinMutexState {
                    _name: Some(key.clone()),
                    inner: Mutex::new(WinMutexInner {
                        owner_tid: initial_owner.then_some(caller_tid),
                        recursion: u32::from(initial_owner),
                        abandoned: false,
                    }),
                    cv: Condvar::new(),
                });
                named.insert(key.clone(), Arc::downgrade(&created));
                (created, false)
            }
        } else {
            let created = Arc::new(WinMutexState {
                _name: None,
                inner: Mutex::new(WinMutexInner {
                    owner_tid: initial_owner.then_some(caller_tid),
                    recursion: u32::from(initial_owner),
                    abandoned: false,
                }),
                cv: Condvar::new(),
            });
            (created, false)
        };

        if !already_exists {
            self.track_mutex_weak(&mtx);
        }
        let mut map = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= MAX_SYNC_OBJECTS {
            drop(map);
            recorder.record_hle_call("KERNEL32.dll", "CreateMutexW", HleCallDisposition::Handled);
            return (0, false);
        }
        let id = self.alloc_sync_handle();
        map.insert(id, SyncObject::Mutex(mtx));
        drop(map);
        recorder.record_hle_call("KERNEL32.dll", "CreateMutexW", HleCallDisposition::Handled);
        (id, already_exists)
    }

    /// `OpenMutexA`/`OpenMutexW` shim opening a new handle to an existing live named mutex.
    pub fn open_mutex(&self, name: &str, recorder: &FlightRecorder) -> Option<u64> {
        let existing = if name.is_empty() {
            None
        } else {
            let key = truncate_utf8_bytes(name, MAX_MUTEX_NAME_BYTES);
            let mut named = self
                .named_mutexes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            named.retain(|_, weak| weak.strong_count() > 0);
            named.get(&key).and_then(Weak::upgrade)
        };
        recorder.record_hle_call("KERNEL32.dll", "OpenMutexW", HleCallDisposition::Handled);
        let mtx = existing?;
        let mut map = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= MAX_SYNC_OBJECTS {
            return None;
        }
        let id = self.alloc_sync_handle();
        map.insert(id, SyncObject::Mutex(mtx));
        Some(id)
    }

    /// `ReleaseMutex` shim decrementing ownership count and waking one waiting thread when free.
    ///
    /// Returns `Err(6)` (`ERROR_INVALID_HANDLE`) for unknown handles and `Err(288)`
    /// (`ERROR_NOT_OWNER`) when called by a thread that does not own the mutex.
    pub fn release_mutex(&self, handle: u64, recorder: &FlightRecorder) -> Result<(), u32> {
        const ERROR_INVALID_HANDLE_CODE: u32 = 6;
        const ERROR_NOT_OWNER_CODE: u32 = 288;
        let caller_tid = self.current_win_tid_silent();
        let obj = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .cloned();
        let Some(SyncObject::Mutex(mtx)) = obj else {
            recorder.record_hle_call("KERNEL32.dll", "ReleaseMutex", HleCallDisposition::Handled);
            return Err(ERROR_INVALID_HANDLE_CODE);
        };
        let became_free = {
            let mut g = mtx
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.owner_tid != Some(caller_tid) || g.recursion == 0 {
                recorder.record_hle_call(
                    "KERNEL32.dll",
                    "ReleaseMutex",
                    HleCallDisposition::Handled,
                );
                return Err(ERROR_NOT_OWNER_CODE);
            }
            g.recursion -= 1;
            if g.recursion == 0 {
                g.owner_tid = None;
                mtx.cv.notify_one();
                true
            } else {
                false
            }
        };
        if became_free {
            self.notify_any_signal();
        }
        recorder.record_hle_call("KERNEL32.dll", "ReleaseMutex", HleCallDisposition::Handled);
        Ok(())
    }

    /// Spawns a real OS thread (`CreateThread` shim), returning `(thread_handle, win_tid)`.
    pub fn spawn_thread(
        self: &Arc<Self>,
        name: &str,
        entry: Box<dyn FnOnce() -> u32 + Send>,
        recorder: &FlightRecorder,
    ) -> Result<(u64, u32), AlError> {
        if self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
            >= MAX_SYNC_OBJECTS
        {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "hle::threading",
                format!("CreateThread active handle limit ({MAX_SYNC_OBJECTS}) reached"),
            ));
        }
        let handle = self.alloc_sync_handle();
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

        struct ThreadExitGuard {
            runtime: Arc<ThreadingRuntime>,
            state: Arc<ThreadState>,
            win_tid: u32,
            exit_code: u32,
        }

        impl Drop for ThreadExitGuard {
            fn drop(&mut self) {
                let os_tid = thread::current().id();
                cleanup_thread_tls_fls(os_tid, &self.runtime.tls, &self.runtime.fls);
                self.runtime
                    .tid_map
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&os_tid);
                self.runtime.abandon_owned_mutexes(self.win_tid);
                {
                    let mut g = self
                        .state
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    g.completed = true;
                    g.exit_code = self.exit_code;
                }
                self.state.cv.notify_all();
                self.runtime.notify_any_signal();
            }
        }

        let runtime_ref = Arc::clone(self);
        let state_ref = Arc::clone(&state);
        let safe_name = sanitize_thread_name(name);
        let join = thread::Builder::new()
            .name(safe_name)
            .spawn(move || {
                {
                    let mut map = runtime_ref
                        .tid_map
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    map.insert(thread::current().id(), win_tid);
                }
                let mut guard = ThreadExitGuard {
                    runtime: runtime_ref,
                    state: state_ref,
                    win_tid,
                    exit_code: 0xE000_0001,
                };
                guard.exit_code = entry();
            })
            .map_err(|err| {
                AlError::new(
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

    /// `OpenThread` shim returning a new waitable handle for an active thread ID.
    pub fn open_thread(&self, win_tid: u32, recorder: &FlightRecorder) -> Option<u64> {
        recorder.record_hle_call("KERNEL32.dll", "OpenThread", HleCallDisposition::Handled);
        if win_tid == 0 {
            return None;
        }
        let existing_state = {
            let map = self
                .sync_objects
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.values().find_map(|obj| match obj {
                SyncObject::Thread(state) if state.win_tid == win_tid => Some(Arc::clone(state)),
                _ => None,
            })
        };
        let state = if let Some(s) = existing_state {
            s
        } else {
            let known_tid = self
                .tid_map
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .values()
                .any(|&tid| tid == win_tid);
            if !known_tid {
                return None;
            }
            Arc::new(ThreadState {
                win_tid,
                inner: Mutex::new(ThreadInner {
                    completed: false,
                    exit_code: 0,
                    join_handle: None,
                }),
                cv: Condvar::new(),
            })
        };
        let mut map = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= MAX_SYNC_OBJECTS {
            return None;
        }
        let handle = self.alloc_sync_handle();
        map.insert(handle, SyncObject::Thread(state));
        Some(handle)
    }

    /// Spec: Win32 `CreateMutex` / `WaitForSingleObject` - when a thread terminates while
    /// owning a mutex, the mutex becomes abandoned and wakes waiters with `WAIT_ABANDONED`.
    fn abandon_owned_mutexes(&self, exiting_tid: u32) {
        let mutexes: Vec<Arc<WinMutexState>> = {
            let mut all = self
                .all_mutexes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            all.retain(|w| w.strong_count() > 0);
            all.iter().filter_map(Weak::upgrade).collect()
        };
        let mut any_abandoned = false;
        for mtx in mutexes {
            let mut g = mtx
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.owner_tid == Some(exiting_tid) {
                g.owner_tid = None;
                g.recursion = 0;
                g.abandoned = true;
                any_abandoned = true;
                drop(g);
                mtx.cv.notify_one();
            }
        }
        if any_abandoned {
            self.notify_any_signal();
        }
    }

    fn sync_obj_addr(obj: &SyncObject) -> usize {
        match obj {
            SyncObject::Event(a) => Arc::as_ptr(a) as usize,
            SyncObject::Semaphore(a) => Arc::as_ptr(a) as usize,
            SyncObject::Mutex(a) => Arc::as_ptr(a) as usize,
            SyncObject::Thread(a) => Arc::as_ptr(a) as usize,
            SyncObject::Timer(a) => Arc::as_ptr(a) as usize,
        }
    }

    /// Atomically checks whether all objects in `objs` are simultaneously signaled and, only
    /// when all are signaled, acquires/consumes them in canonical lock order to prevent AB-BA
    /// deadlocks and partial acquisition leaks on timeout.
    // Spec: Win32 `WaitForMultipleObjects` (`bWaitAll = TRUE`).
    fn try_consume_all_signals(objs: &[SyncObject], caller_tid: u32) -> Option<u32> {
        let mut ordered: Vec<(usize, &SyncObject)> =
            objs.iter().map(|o| (Self::sync_obj_addr(o), o)).collect();
        ordered.sort_by_key(|&(addr, _)| addr);
        ordered.dedup_by_key(|(addr, _)| *addr);

        enum LockedGuard<'a> {
            Event(std::sync::MutexGuard<'a, EventInner>),
            Semaphore(std::sync::MutexGuard<'a, SemaphoreInner>),
            Mutex(std::sync::MutexGuard<'a, WinMutexInner>),
            Thread(std::sync::MutexGuard<'a, ThreadInner>),
            Timer(std::sync::MutexGuard<'a, TimerInner>),
        }

        let mut guards: Vec<LockedGuard<'_>> = Vec::with_capacity(ordered.len());
        for (_, obj) in &ordered {
            let g = match obj {
                SyncObject::Event(ev) => LockedGuard::Event(
                    ev.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                ),
                SyncObject::Semaphore(sem) => LockedGuard::Semaphore(
                    sem.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                ),
                SyncObject::Mutex(mtx) => LockedGuard::Mutex(
                    mtx.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                ),
                SyncObject::Thread(th) => LockedGuard::Thread(
                    th.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                ),
                SyncObject::Timer(timer) => LockedGuard::Timer(
                    timer
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                ),
            };
            let ready = match &g {
                LockedGuard::Event(e) => e.signaled,
                LockedGuard::Semaphore(s) => s.count > 0,
                LockedGuard::Mutex(m) => m.owner_tid.is_none() || m.owner_tid == Some(caller_tid),
                LockedGuard::Thread(t) => t.completed,
                LockedGuard::Timer(t) => t.signaled,
            };
            if !ready {
                return None;
            }
            guards.push(g);
        }

        let mut any_abandoned = false;
        for g in &mut guards {
            match g {
                LockedGuard::Event(e) => {
                    if !e.manual_reset {
                        e.signaled = false;
                    }
                }
                LockedGuard::Semaphore(s) => {
                    s.count -= 1;
                }
                LockedGuard::Mutex(m) => {
                    if m.abandoned {
                        any_abandoned = true;
                        m.abandoned = false;
                    }
                    if m.owner_tid == Some(caller_tid) {
                        m.recursion = m.recursion.saturating_add(1);
                    } else {
                        m.owner_tid = Some(caller_tid);
                        m.recursion = 1;
                    }
                }
                LockedGuard::Thread(_) => {}
                LockedGuard::Timer(t) => {
                    if !t.manual_reset {
                        t.signaled = false;
                    }
                }
            }
        }
        Some(if any_abandoned {
            WAIT_ABANDONED
        } else {
            WAIT_OBJECT_0
        })
    }

    fn try_consume_signal(obj: &SyncObject, caller_tid: u32) -> Option<u32> {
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
                    Some(WAIT_OBJECT_0)
                } else {
                    None
                }
            }
            SyncObject::Semaphore(sem) => {
                let mut g = sem
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.count > 0 {
                    g.count -= 1;
                    Some(WAIT_OBJECT_0)
                } else {
                    None
                }
            }
            SyncObject::Mutex(mtx) => {
                let mut g = mtx
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.owner_tid.is_none() || g.owner_tid == Some(caller_tid) {
                    let was_abandoned = g.abandoned;
                    if g.owner_tid == Some(caller_tid) {
                        g.recursion = g.recursion.saturating_add(1);
                    } else {
                        g.owner_tid = Some(caller_tid);
                        g.recursion = 1;
                    }
                    g.abandoned = false;
                    Some(if was_abandoned {
                        WAIT_ABANDONED
                    } else {
                        WAIT_OBJECT_0
                    })
                } else {
                    None
                }
            }
            SyncObject::Thread(th) => {
                if th
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .completed
                {
                    Some(WAIT_OBJECT_0)
                } else {
                    None
                }
            }
            SyncObject::Timer(timer) => {
                let mut g = timer
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.signaled {
                    if !g.manual_reset {
                        g.signaled = false;
                    }
                    Some(WAIT_OBJECT_0)
                } else {
                    None
                }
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

        let caller_tid = self.current_win_tid_silent();
        let res = wait_single_obj(&obj, timeout_ms, caller_tid, &self.exiting);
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
        if handles.is_empty() || handles.len() > MAXIMUM_WAIT_OBJECTS {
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

        if wait_all {
            for i in 0..objs.len() {
                let addr_i = Self::sync_obj_addr(&objs[i]);
                for obj_j in &objs[(i + 1)..] {
                    if Self::sync_obj_addr(obj_j) == addr_i {
                        recorder.record_hle_call(
                            "KERNEL32.dll",
                            "WaitForMultipleObjects",
                            HleCallDisposition::Handled,
                        );
                        return WAIT_FAILED;
                    }
                }
            }
        }

        let caller_tid = self.current_win_tid_silent();
        let deadline = if timeout_ms == INFINITE {
            None
        } else {
            Some(checked_instant_after(
                Instant::now(),
                Duration::from_millis(u64::from(timeout_ms)),
            ))
        };

        let res = if wait_all {
            loop {
                if self.exiting.load(Ordering::Acquire) {
                    break WAIT_FAILED;
                }
                let (lock, cv) = &*self.any_signal;
                let gen_val = *lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(status) = Self::try_consume_all_signals(&objs, caller_tid) {
                    break status;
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
                            break Self::try_consume_all_signals(&objs, caller_tid)
                                .unwrap_or(WAIT_TIMEOUT);
                        }
                    }
                }
            }
        } else {
            loop {
                if self.exiting.load(Ordering::Acquire) {
                    break WAIT_FAILED;
                }
                let (lock, cv) = &*self.any_signal;
                let gen_val = *lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for (idx, obj) in objs.iter().enumerate() {
                    if let Some(base) = Self::try_consume_signal(obj, caller_tid) {
                        recorder.record_hle_call(
                            "KERNEL32.dll",
                            "WaitForMultipleObjects",
                            HleCallDisposition::Handled,
                        );
                        return base + idx as u32;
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
                                if let Some(base) = Self::try_consume_signal(obj, caller_tid) {
                                    recorder.record_hle_call(
                                        "KERNEL32.dll",
                                        "WaitForMultipleObjects",
                                        HleCallDisposition::Handled,
                                    );
                                    return base + idx as u32;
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

    /// Runs all pending FLS exit destructors and clears TLS/FLS slots for the calling thread
    /// immediately (before any enclosing guest TEB / `gs_base` teardown).
    pub fn cleanup_current_thread_tls_fls(&self) {
        cleanup_thread_tls_fls(thread::current().id(), &self.tls, &self.fls);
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

    /// Duplicates a tracked Event, Semaphore, Timer, or Thread handle (`DuplicateHandle`).
    pub fn duplicate_handle(&self, handle: u64, recorder: &FlightRecorder) -> Option<u64> {
        let mut map = self
            .sync_objects
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if map.len() >= MAX_SYNC_OBJECTS {
            return None;
        }
        let cloned = map.get(&handle).cloned()?;
        let dup = self.alloc_sync_handle();
        map.insert(dup, cloned);
        drop(map);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "DuplicateHandle",
            HleCallDisposition::Handled,
        );
        Some(dup)
    }

    /// Closes an Event, Timer, or Thread handle, detaching running thread handles without blocking.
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
                drop(join);
            } else if let SyncObject::Timer(timer) = obj {
                // Only cancel the timer when the last handle (no DuplicateHandle siblings) closes.
                if Arc::strong_count(&timer) == 1 {
                    let mut g = timer
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    g.generation = g.generation.wrapping_add(1);
                    g.period = None;
                }
            }
            recorder.record_hle_call("KERNEL32.dll", "CloseHandle", HleCallDisposition::Handled);
            true
        } else {
            false
        }
    }
}

fn wait_single_obj(
    obj: &SyncObject,
    timeout_ms: u32,
    caller_tid: u32,
    exiting: &AtomicBool,
) -> u32 {
    if exiting.load(Ordering::Acquire) {
        return WAIT_FAILED;
    }
    let deadline = if timeout_ms == INFINITE {
        None
    } else {
        Some(checked_instant_after(
            Instant::now(),
            Duration::from_millis(u64::from(timeout_ms)),
        ))
    };

    match obj {
        SyncObject::Event(ev) => {
            let mut g = ev
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !g.signaled {
                if exiting.load(Ordering::Acquire) {
                    return WAIT_FAILED;
                }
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
                if exiting.load(Ordering::Acquire) {
                    return WAIT_FAILED;
                }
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
        SyncObject::Mutex(mtx) => {
            let mut g = mtx
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while g.owner_tid.is_some() && g.owner_tid != Some(caller_tid) {
                if exiting.load(Ordering::Acquire) {
                    return WAIT_FAILED;
                }
                if timeout_ms == 0 {
                    return WAIT_TIMEOUT;
                }
                match deadline {
                    None => {
                        g = mtx
                            .cv
                            .wait(g)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    Some(dl) => {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            return WAIT_TIMEOUT;
                        }
                        let (next_g, tr) = mtx
                            .cv
                            .wait_timeout(g, rem)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g = next_g;
                        if tr.timed_out()
                            && g.owner_tid.is_some()
                            && g.owner_tid != Some(caller_tid)
                        {
                            return WAIT_TIMEOUT;
                        }
                    }
                }
            }
            let was_abandoned = g.abandoned;
            g.abandoned = false;
            if g.owner_tid == Some(caller_tid) {
                g.recursion = g.recursion.saturating_add(1);
            } else {
                g.owner_tid = Some(caller_tid);
                g.recursion = 1;
            }
            if was_abandoned {
                WAIT_ABANDONED
            } else {
                WAIT_OBJECT_0
            }
        }
        SyncObject::Thread(th) => {
            let mut g = th
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !g.completed {
                if exiting.load(Ordering::Acquire) {
                    return WAIT_FAILED;
                }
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
        SyncObject::Timer(timer) => {
            let mut g = timer
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !g.signaled {
                if exiting.load(Ordering::Acquire) {
                    return WAIT_FAILED;
                }
                if timeout_ms == 0 {
                    return WAIT_TIMEOUT;
                }
                match deadline {
                    None => {
                        g = timer
                            .cv
                            .wait(g)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    Some(dl) => {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            return WAIT_TIMEOUT;
                        }
                        let (next_g, tr) = timer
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
    }
}

fn wait_on_node<C>(node: &WaiterNode, timeout_ms: u32, exiting: &AtomicBool, on_timeout: C) -> bool
where
    C: FnOnce() -> bool,
{
    if exiting.load(Ordering::Acquire) {
        return on_timeout();
    }
    if timeout_ms == 0 {
        let st = node
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.woken {
            return true;
        }
        drop(st);
        return on_timeout();
    }

    let deadline = if timeout_ms == INFINITE {
        None
    } else {
        Some(checked_instant_after(
            Instant::now(),
            Duration::from_millis(u64::from(timeout_ms)),
        ))
    };

    let mut st = node
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    while !st.woken {
        if exiting.load(Ordering::Acquire) {
            drop(st);
            return on_timeout();
        }
        match deadline {
            None => {
                st = node
                    .cv
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            Some(dl) => {
                let rem = dl.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    drop(st);
                    return on_timeout();
                }
                let (next_st, tr) = node
                    .cv
                    .wait_timeout(st, rem)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st = next_st;
                if st.woken {
                    return true;
                }
                if tr.timed_out() {
                    drop(st);
                    return on_timeout();
                }
            }
        }
    }
    true
}

struct WorkerQueueState {
    jobs: VecDeque<Box<dyn FnOnce() + Send>>,
    shutdown: bool,
}

struct WorkerPoolInner {
    // Spec: Condvar predicate (`shutdown`) must live under the same Mutex as `wait(q)`
    // to prevent lost-wakeup deadlocks on `AsyncWorkerPool::drop`.
    state: Mutex<WorkerQueueState>,
    cv: Condvar,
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
            state: Mutex::new(WorkerQueueState {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(count);
        for idx in 0..count {
            let inner_ref = Arc::clone(&inner);
            let handle = thread::Builder::new()
                .name(format!("al-xasync-{idx}"))
                .spawn(move || loop {
                    let job = {
                        let mut st = inner_ref
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        while st.jobs.is_empty() {
                            if st.shutdown {
                                return;
                            }
                            st = inner_ref
                                .cv
                                .wait(st)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        st.jobs.pop_front()
                    };
                    if let Some(work) = job {
                        work();
                    }
                })
                .expect("spawn al-xasync worker thread");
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
            let mut st = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.jobs.push_back(job);
        }
        self.inner.cv.notify_one();
    }
}

impl Drop for AsyncWorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.shutdown = true;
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
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use std::sync::atomic::AtomicUsize;

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "threading-unit",
            "AnotherLayer",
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

    #[test]
    fn srwlock_shared_allows_concurrent_readers_and_excludes_writers() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();
        let lock_addr = 0x2000_1000u64;
        rt.initialize_srw_lock(lock_addr, &rec);

        let active_readers = Arc::new(AtomicU32::new(0));
        let max_concurrent_readers = Arc::new(AtomicU32::new(0));
        let all_readers_inside = Arc::new((Mutex::new(0u32), Condvar::new()));

        let mut reader_handles = Vec::new();
        for _ in 0..4 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let active_c = Arc::clone(&active_readers);
            let max_c = Arc::clone(&max_concurrent_readers);
            let barrier_c = Arc::clone(&all_readers_inside);
            reader_handles.push(thread::spawn(move || {
                rt_c.acquire_srw_lock_shared(lock_addr, &rec_c);
                let prev = active_c.fetch_add(1, Ordering::SeqCst);
                let cur = prev + 1;
                max_c.fetch_max(cur, Ordering::SeqCst);

                // Wait until all 4 readers concurrently hold the shared lock.
                let (mu, cv) = &*barrier_c;
                let mut arrived = mu.lock().unwrap();
                *arrived += 1;
                if *arrived == 4 {
                    cv.notify_all();
                } else {
                    while *arrived < 4 {
                        arrived = cv.wait(arrived).unwrap();
                    }
                }
                drop(arrived);

                // TryAcquireSRWLockExclusive must fail while shared readers hold the lock.
                assert!(!rt_c.try_acquire_srw_lock_exclusive(lock_addr, &rec_c));

                active_c.fetch_sub(1, Ordering::SeqCst);
                rt_c.release_srw_lock_shared(lock_addr, &rec_c);
            }));
        }

        for h in reader_handles {
            h.join().unwrap();
        }
        assert_eq!(max_concurrent_readers.load(Ordering::SeqCst), 4);
        assert!(rt.try_acquire_srw_lock_exclusive(lock_addr, &rec));
        assert!(!rt.try_acquire_srw_lock_shared(lock_addr, &rec));
        rt.release_srw_lock_exclusive(lock_addr, &rec);
        assert_eq!(rec.snapshot(128).rows_lost, 0);
    }

    #[test]
    fn condition_variable_srw_timeout_and_wake_all_semantics() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();
        let lock_addr = 0x2000_2000u64;
        let cv_addr = 0x2000_2010u64;
        rt.initialize_srw_lock(lock_addr, &rec);
        rt.initialize_condition_variable(cv_addr, &rec);

        // Timed wait with no signal must return false and re-acquire lock.
        rt.acquire_srw_lock_exclusive(lock_addr, &rec);
        let woken = rt.sleep_condition_variable_srw(cv_addr, lock_addr, 15, 0, &rec);
        assert!(!woken);
        assert!(!rt.try_acquire_srw_lock_exclusive(lock_addr, &rec));
        rt.release_srw_lock_exclusive(lock_addr, &rec);

        // WakeAllConditionVariable wakes multiple shared-mode sleepers.
        let ready = Arc::new(AtomicU32::new(0));
        let signaled = Arc::new(Mutex::new(false));
        let mut waiters = Vec::new();
        for _ in 0..4 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let ready_c = Arc::clone(&ready);
            let sig_c = Arc::clone(&signaled);
            waiters.push(thread::spawn(move || {
                rt_c.acquire_srw_lock_shared(lock_addr, &rec_c);
                ready_c.fetch_add(1, Ordering::SeqCst);
                while !*sig_c.lock().unwrap() {
                    assert!(rt_c.sleep_condition_variable_srw(
                        cv_addr,
                        lock_addr,
                        2_000,
                        CONDITION_VARIABLE_LOCKMODE_SHARED,
                        &rec_c,
                    ));
                }
                rt_c.release_srw_lock_shared(lock_addr, &rec_c);
            }));
        }

        while ready.load(Ordering::SeqCst) < 4 {
            thread::yield_now();
        }
        rt.acquire_srw_lock_exclusive(lock_addr, &rec);
        *signaled.lock().unwrap() = true;
        rt.release_srw_lock_exclusive(lock_addr, &rec);
        rt.wake_all_condition_variable(cv_addr, &rec);

        for w in waiters {
            w.join().unwrap();
        }
        assert_eq!(rec.snapshot(128).rows_lost, 0);
    }

    #[test]
    fn wait_on_address_mismatch_timeout_and_wake_single_all() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();
        let word = Arc::new(AtomicU32::new(7));
        let addr = 0x2000_3000u64;

        // Immediate mismatch returns true without sleeping.
        let cmp_other = 99u32.to_le_bytes();
        assert!(rt.wait_on_address_with_reader(
            addr,
            &cmp_other,
            5_000,
            |_, dst| {
                dst.copy_from_slice(&word.load(Ordering::SeqCst).to_le_bytes());
                true
            },
            &rec,
        ));

        // Matching value with short timeout returns false.
        let cmp_seven = 7u32.to_le_bytes();
        assert!(!rt.wait_on_address_with_reader(
            addr,
            &cmp_seven,
            15,
            |_, dst| {
                dst.copy_from_slice(&word.load(Ordering::SeqCst).to_le_bytes());
                true
            },
            &rec,
        ));

        // Concurrent WakeByAddressAll unblocks all waiters.
        let woken_count = Arc::new(AtomicU32::new(0));
        let mut threads = Vec::new();
        for _ in 0..3 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let word_c = Arc::clone(&word);
            let wc_c = Arc::clone(&woken_count);
            threads.push(thread::spawn(move || {
                while word_c.load(Ordering::SeqCst) == 7 {
                    assert!(rt_c.wait_on_address_with_reader(
                        addr,
                        &7u32.to_le_bytes(),
                        2_000,
                        |_, dst| {
                            dst.copy_from_slice(&word_c.load(Ordering::SeqCst).to_le_bytes());
                            true
                        },
                        &rec_c,
                    ));
                }
                wc_c.fetch_add(1, Ordering::SeqCst);
            }));
        }

        thread::sleep(Duration::from_millis(10));
        word.store(42, Ordering::SeqCst);
        rt.wake_by_address_all(addr, &rec);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(woken_count.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn eight_thread_sync_stress_4000_handoffs_zero_lost_wakeups() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();
        let lock_addr = 0x3000_1000u64;
        let cv_addr = 0x3000_1010u64;
        let addr_key = 0x3000_2000u64;
        rt.initialize_srw_lock(lock_addr, &rec);
        rt.initialize_condition_variable(cv_addr, &rec);

        // 8 threads total:
        // - 4 producer/consumer CV+SRWLock threads performing 2,400 exclusive/shared handoffs
        // - 4 WaitOnAddress/WakeByAddressSingle ping-pong threads performing 2,400 wake handoffs
        // Total >= 4,800 concurrent wait/wake & reader/writer handoffs.
        const CV_HANDOFFS: u64 = 2_400;
        const ADDR_HANDOFFS: u32 = 2_400;

        let start_t = Instant::now();
        let cv_turn = Arc::new(AtomicU64::new(0));
        struct SyncCell(std::cell::UnsafeCell<u64>);
        unsafe impl Sync for SyncCell {}
        let protected_cell = Arc::new(SyncCell(std::cell::UnsafeCell::new(0)));

        let addr_turn = Arc::new(AtomicU32::new(0));
        let completed_handoffs = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(8);

        // 4 threads (IDs 0..4) on SRWLock (shared reads + exclusive writes) + ConditionVariableSRW.
        for tid in 0..4u64 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let turn_c = Arc::clone(&cv_turn);
            let cell_c = Arc::clone(&protected_cell);
            let done_c = Arc::clone(&completed_handoffs);
            handles.push(thread::spawn(move || loop {
                rt_c.acquire_srw_lock_exclusive(lock_addr, &rec_c);
                loop {
                    let cur = turn_c.load(Ordering::SeqCst);
                    if cur >= CV_HANDOFFS {
                        rt_c.release_srw_lock_exclusive(lock_addr, &rec_c);
                        rt_c.wake_all_condition_variable(cv_addr, &rec_c);
                        return;
                    }
                    if cur % 4 == tid {
                        unsafe {
                            let p = cell_c.0.get();
                            assert_eq!(*p, cur);
                            *p = cur + 1;
                        }
                        turn_c.store(cur + 1, Ordering::SeqCst);
                        done_c.fetch_add(1, Ordering::Relaxed);
                        rt_c.release_srw_lock_exclusive(lock_addr, &rec_c);
                        rt_c.wake_all_condition_variable(cv_addr, &rec_c);
                        break;
                    }
                    assert!(
                        rt_c.sleep_condition_variable_srw(cv_addr, lock_addr, 5_000, 0, &rec_c),
                        "SRW/CV handoff timed out (lost wakeup or deadlock)"
                    );
                }
                // Also verify concurrent shared read path sees valid monotonic state.
                rt_c.acquire_srw_lock_shared(lock_addr, &rec_c);
                let observed = unsafe { *cell_c.0.get() };
                assert!(observed <= CV_HANDOFFS);
                rt_c.release_srw_lock_shared(lock_addr, &rec_c);
            }));
        }

        // 4 threads (IDs 0..4) on WaitOnAddress / WakeByAddressAll ring handoff.
        for tid in 0..4u32 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let turn_c = Arc::clone(&addr_turn);
            let done_c = Arc::clone(&completed_handoffs);
            handles.push(thread::spawn(move || loop {
                let cur = turn_c.load(Ordering::SeqCst);
                if cur >= ADDR_HANDOFFS {
                    rt_c.wake_by_address_all(addr_key, &rec_c);
                    return;
                }
                if cur % 4 == tid {
                    turn_c.store(cur + 1, Ordering::SeqCst);
                    done_c.fetch_add(1, Ordering::Relaxed);
                    rt_c.wake_by_address_all(addr_key, &rec_c);
                } else {
                    let cmp = cur.to_le_bytes();
                    assert!(
                        rt_c.wait_on_address_with_reader(
                            addr_key,
                            &cmp,
                            5_000,
                            |_, dst| {
                                dst.copy_from_slice(&turn_c.load(Ordering::SeqCst).to_le_bytes());
                                true
                            },
                            &rec_c,
                        ),
                        "WaitOnAddress handoff timed out (lost wakeup)"
                    );
                }
            }));
        }

        for h in handles {
            h.join().expect("worker thread panicked");
        }

        let elapsed = start_t.elapsed();
        assert_eq!(unsafe { *protected_cell.0.get() }, CV_HANDOFFS);
        assert_eq!(addr_turn.load(Ordering::SeqCst), ADDR_HANDOFFS);
        assert_eq!(
            completed_handoffs.load(Ordering::Relaxed),
            CV_HANDOFFS + u64::from(ADDR_HANDOFFS)
        );
        assert!(
            elapsed < Duration::from_secs(10),
            "8-thread 4,800-handoff stress exceeded bounded latency: {elapsed:?}"
        );
        assert_eq!(rec.snapshot(256).rows_lost, 0);
    }

    #[test]
    fn tls_1088_slot_limit_and_reuse_semantics() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();

        // Slot 0 is reserved (matches Windows ntdll/kernel32) and cannot be used or freed.
        assert!(!rt.tls_free(0, &rec));
        assert!(!rt.tls_set_value(0, 0xDEAD_BEEF, &rec));
        assert_eq!(rt.tls_get_value(0, &rec), 0);

        let usable_slots = MAX_TLS_SLOTS - FIRST_USER_TLS_SLOT;
        let mut slots = Vec::with_capacity(usable_slots as usize);
        for i in 0..usable_slots {
            let s = rt.tls_alloc(&rec);
            assert_ne!(s, TLS_OUT_OF_INDEXES, "slot {i} should succeed");
            assert!((FIRST_USER_TLS_SLOT..MAX_TLS_SLOTS).contains(&s));
            assert!(rt.tls_set_value(s, u64::from(i) + 1000, &rec));
            slots.push(s);
        }
        assert_eq!(rt.active_tls_slot_count(), usable_slots as usize);

        // Next allocation past the 1,087 usable slots (1..=1087) must fail with TLS_OUT_OF_INDEXES.
        assert_eq!(rt.tls_alloc(&rec), TLS_OUT_OF_INDEXES);

        // Free one slot and verify reuse initializes to 0.
        let freed = slots[42];
        assert!(rt.tls_free(freed, &rec));
        assert!(!rt.tls_free(freed, &rec));
        assert_eq!(rt.tls_get_value(freed, &rec), 0);

        let reused = rt.tls_alloc(&rec);
        assert_eq!(reused, freed);
        assert_eq!(rt.tls_get_value(reused, &rec), 0);
        assert_eq!(rt.tls_alloc(&rec), TLS_OUT_OF_INDEXES);

        for s in slots {
            assert!(rt.tls_free(s, &rec));
        }
        assert_eq!(rt.active_tls_slot_count(), 0);
        assert_eq!(rt.tls_value_entry_count(), 0);
        assert_eq!(rec.snapshot(4096).rows_lost, 0);
    }

    #[test]
    fn tls_and_fls_reserve_slot_zero_across_realloc_cycles() {
        let rt = ThreadingRuntime::default();
        let rec = test_recorder();

        assert!(!rt.tls_free(0, &rec));
        assert!(!rt.fls_free(0, &rec));
        assert!(!rt.tls_set_value(0, 123, &rec));
        assert!(!rt.fls_set_value(0, 456, &rec));
        assert_eq!(rt.tls_get_value(0, &rec), 0);
        assert_eq!(rt.fls_get_value(0, &rec), 0);

        for cycle in 0..8u64 {
            let t1 = rt.tls_alloc(&rec);
            let t2 = rt.tls_alloc(&rec);
            assert!((1..MAX_TLS_SLOTS).contains(&t1));
            assert!((1..MAX_TLS_SLOTS).contains(&t2));
            assert_ne!(t1, t2);
            assert!(rt.tls_set_value(t1, 0xA000 + cycle, &rec));
            assert_eq!(rt.tls_get_value(t1, &rec), 0xA000 + cycle);
            assert!(rt.tls_free(t1, &rec));
            assert!(rt.tls_free(t2, &rec));

            let f1 = rt.fls_alloc(None, &rec);
            let f2 = rt.fls_alloc(None, &rec);
            assert!((1..MAX_FLS_SLOTS).contains(&f1));
            assert!((1..MAX_FLS_SLOTS).contains(&f2));
            assert_ne!(f1, f2);
            assert!(rt.fls_set_value(f1, 0xB000 + cycle, &rec));
            assert_eq!(rt.fls_get_value(f1, &rec), 0xB000 + cycle);
            assert!(rt.fls_free(f1, &rec));
            assert!(rt.fls_free(f2, &rec));
        }

        // Out-of-bounds indices must also fail safely.
        assert!(!rt.tls_set_value(MAX_TLS_SLOTS, 1, &rec));
        assert_eq!(rt.tls_get_value(MAX_TLS_SLOTS, &rec), 0);
        assert!(!rt.tls_free(MAX_TLS_SLOTS, &rec));
        assert!(!rt.fls_set_value(MAX_FLS_SLOTS, 1, &rec));
        assert_eq!(rt.fls_get_value(MAX_FLS_SLOTS, &rec), 0);
        assert!(!rt.fls_free(MAX_FLS_SLOTS, &rec));

        assert_eq!(rt.active_tls_slot_count(), 0);
        assert_eq!(rt.tls_value_entry_count(), 0);
        assert_eq!(rt.fls_value_entry_count(), 0);
    }

    #[test]
    fn fls_destructors_fire_on_fls_free_and_thread_exit() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();

        let destroyed_free = Arc::new(Mutex::new(Vec::<u64>::new()));
        let df_c = Arc::clone(&destroyed_free);
        let slot_free = rt.fls_alloc(
            Some(Arc::new(move |val| {
                df_c.lock().unwrap().push(val);
            })),
            &rec,
        );
        assert_ne!(slot_free, FLS_OUT_OF_INDEXES);

        // Null values (0) must NOT trigger destructor on FlsFree.
        let slot_zero = rt.fls_alloc(
            Some(Arc::new(|val| {
                panic!("zero FLS slot should not invoke destructor, got {val}");
            })),
            &rec,
        );
        assert!(rt.fls_set_value(slot_zero, 0, &rec));
        assert!(rt.fls_free(slot_zero, &rec));

        // Non-zero value on main thread fires destructor during FlsFree.
        assert!(rt.fls_set_value(slot_free, 0xCAFE_BABE_0001, &rec));
        assert_eq!(rt.fls_get_value(slot_free, &rec), 0xCAFE_BABE_0001);
        assert!(rt.fls_free(slot_free, &rec));
        assert_eq!(*destroyed_free.lock().unwrap(), vec![0xCAFE_BABE_0001]);

        // Test destructor invocation on both CreateThread and raw std::thread::spawn exit.
        let destroyed_exit = Arc::new(Mutex::new(Vec::<u64>::new()));
        let de_c = Arc::clone(&destroyed_exit);
        let slot_exit = rt.fls_alloc(
            Some(Arc::new(move |val| {
                de_c.lock().unwrap().push(val);
            })),
            &rec,
        );

        let rt_c1 = Arc::clone(&rt);
        let rec_c1 = rec.clone();
        let (th, _) = rt
            .spawn_thread(
                "fls-createthread",
                Box::new(move || {
                    assert!(rt_c1.fls_set_value(slot_exit, 0x1111_2222, &rec_c1));
                    assert_eq!(rt_c1.fls_get_value(slot_exit, &rec_c1), 0x1111_2222);
                    0
                }),
                &rec,
            )
            .unwrap();
        assert_eq!(rt.wait_for_single_object(th, INFINITE, &rec), WAIT_OBJECT_0);
        assert!(rt.close_handle(th, &rec));

        let rt_c2 = Arc::clone(&rt);
        let rec_c2 = rec.clone();
        let raw_jh = thread::spawn(move || {
            assert!(rt_c2.fls_set_value(slot_exit, 0x3333_4444, &rec_c2));
            assert_eq!(rt_c2.fls_get_value(slot_exit, &rec_c2), 0x3333_4444);
        });
        raw_jh.join().unwrap();

        let mut got = destroyed_exit.lock().unwrap().clone();
        got.sort_unstable();
        assert_eq!(got, vec![0x1111_2222, 0x3333_4444]);
        assert!(rt.fls_free(slot_exit, &rec));
        assert_eq!(rt.fls_value_entry_count(), 0);
        assert_eq!(rec.snapshot(128).rows_lost, 0);
    }

    #[test]
    fn eight_thread_tls_fls_isolation_and_destructor_stress() {
        const THREADS: usize = 8;
        const SLOTS_PER_KIND: usize = 16;

        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();

        let mut tls_slots = Vec::with_capacity(SLOTS_PER_KIND);
        let mut fls_slots = Vec::with_capacity(SLOTS_PER_KIND);
        let dtor_calls = Arc::new(AtomicU64::new(0));
        let dtor_checksum = Arc::new(AtomicU64::new(0));

        for _ in 0..SLOTS_PER_KIND {
            let ts = rt.tls_alloc(&rec);
            assert_ne!(ts, TLS_OUT_OF_INDEXES);
            tls_slots.push(ts);

            let calls_c = Arc::clone(&dtor_calls);
            let sum_c = Arc::clone(&dtor_checksum);
            let fs = rt.fls_alloc(
                Some(Arc::new(move |v| {
                    calls_c.fetch_add(1, Ordering::Relaxed);
                    sum_c.fetch_add(v, Ordering::Relaxed);
                })),
                &rec,
            );
            assert_ne!(fs, FLS_OUT_OF_INDEXES);
            fls_slots.push(fs);
        }

        let start_gate = rt.create_event(true, false, &rec);
        let mut expected_sum = 0u64;
        let mut thread_handles = Vec::with_capacity(THREADS);

        for t_idx in 0..THREADS as u64 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let tls_c = tls_slots.clone();
            let fls_c = fls_slots.clone();
            for s_idx in 0..SLOTS_PER_KIND as u64 {
                expected_sum = expected_sum.wrapping_add((t_idx + 1) * 10_000 + s_idx + 1);
            }
            let (h, _) = rt
                .spawn_thread(
                    &format!("tls-fls-stress-{t_idx}"),
                    Box::new(move || {
                        assert_eq!(
                            rt_c.wait_for_single_object(start_gate, INFINITE, &rec_c),
                            WAIT_OBJECT_0
                        );
                        // Verify fresh thread sees 0 across all TLS & FLS slots (zero cross-thread leaks).
                        for &ts in &tls_c {
                            assert_eq!(rt_c.tls_get_value(ts, &rec_c), 0);
                        }
                        for &fs in &fls_c {
                            assert_eq!(rt_c.fls_get_value(fs, &rec_c), 0);
                        }

                        // Write unique per-(thread, slot) values across multiple rounds.
                        for round in 0..4u64 {
                            for (s_idx, (&ts, &fs)) in tls_c.iter().zip(fls_c.iter()).enumerate() {
                                let tval = ((t_idx + 1) << 32) | (round << 16) | (s_idx as u64 + 1);
                                let fval = if round == 3 {
                                    (t_idx + 1) * 10_000 + (s_idx as u64) + 1
                                } else {
                                    ((t_idx + 1) << 24) | (round << 8) | (s_idx as u64 + 1)
                                };
                                assert!(rt_c.tls_set_value(ts, tval, &rec_c));
                                assert!(rt_c.fls_set_value(fs, fval, &rec_c));
                            }
                            thread::yield_now();
                            for (s_idx, (&ts, &fs)) in tls_c.iter().zip(fls_c.iter()).enumerate() {
                                let tval = ((t_idx + 1) << 32) | (round << 16) | (s_idx as u64 + 1);
                                let fval = if round == 3 {
                                    (t_idx + 1) * 10_000 + (s_idx as u64) + 1
                                } else {
                                    ((t_idx + 1) << 24) | (round << 8) | (s_idx as u64 + 1)
                                };
                                assert_eq!(rt_c.tls_get_value(ts, &rec_c), tval);
                                assert_eq!(rt_c.fls_get_value(fs, &rec_c), fval);
                            }
                        }
                        0
                    }),
                    &rec,
                )
                .unwrap();
            thread_handles.push(h);
        }

        assert!(rt.set_event(start_gate, &rec));
        assert_eq!(
            rt.wait_for_multiple_objects(&thread_handles, true, INFINITE, &rec),
            WAIT_OBJECT_0
        );
        for h in thread_handles {
            assert!(rt.close_handle(h, &rec));
        }
        assert!(rt.close_handle(start_gate, &rec));

        // 100% destructor invocation on thread exit (8 threads * 16 slots = 128 calls).
        assert_eq!(
            dtor_calls.load(Ordering::SeqCst),
            (THREADS * SLOTS_PER_KIND) as u64
        );
        assert_eq!(dtor_checksum.load(Ordering::SeqCst), expected_sum);
        // Zero leaked per-thread values after threads exit.
        assert_eq!(rt.tls_value_entry_count(), 0);
        assert_eq!(rt.fls_value_entry_count(), 0);

        for ts in tls_slots {
            assert!(rt.tls_free(ts, &rec));
        }
        for fs in fls_slots {
            assert!(rt.fls_free(fs, &rec));
        }
        assert_eq!(rec.snapshot(4096).rows_lost, 0);
    }

    #[test]
    fn waitable_timer_oneshot_periodic_cancel_and_wait_multiple() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();

        // 1) High-res one-shot auto-reset timer (15 ms = -150_000 * 100ns).
        let t_oneshot = rt.create_waitable_timer_ex(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, &rec);
        assert_eq!(rt.wait_for_single_object(t_oneshot, 0, &rec), WAIT_TIMEOUT);
        assert!(rt.set_waitable_timer(t_oneshot, -150_000, 0, &rec).unwrap());
        assert_eq!(
            rt.wait_for_single_object(t_oneshot, 2_000, &rec),
            WAIT_OBJECT_0
        );
        // Auto-reset must consume signal after first WaitForSingleObject.
        assert_eq!(rt.wait_for_single_object(t_oneshot, 0, &rec), WAIT_TIMEOUT);

        // 2) Manual-reset periodic timer (immediate due = 0, period = 15 ms).
        let t_manual = rt.create_waitable_timer_ex(
            CREATE_WAITABLE_TIMER_MANUAL_RESET | CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            &rec,
        );
        assert!(rt.set_waitable_timer(t_manual, 0, 15, &rec).unwrap());
        assert_eq!(
            rt.wait_for_single_object(t_manual, 1_000, &rec),
            WAIT_OBJECT_0
        );
        // Manual-reset stays signaled across repeated waits until Cancel/Set.
        assert_eq!(rt.wait_for_single_object(t_manual, 0, &rec), WAIT_OBJECT_0);
        assert!(rt.cancel_waitable_timer(t_manual, &rec));

        // 3) Auto-reset periodic timer fires multiple ticks and WaitForMultipleObjects picks it up.
        let t_periodic = rt.create_waitable_timer_ex(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, &rec);
        let ev_never = rt.create_event(true, false, &rec);
        assert!(rt
            .set_waitable_timer(t_periodic, -100_000, 15, &rec)
            .unwrap());
        for _ in 0..3 {
            let w = rt.wait_for_multiple_objects(&[ev_never, t_periodic], false, 2_000, &rec);
            assert_eq!(w, WAIT_OBJECT_0 + 1);
        }
        assert!(rt.cancel_waitable_timer(t_periodic, &rec));

        // 4) Cancelled future timer does not fire.
        let t_cancel = rt.create_waitable_timer_ex(0, &rec);
        assert!(rt.set_waitable_timer(t_cancel, -300_000, 0, &rec).unwrap());
        assert!(rt.cancel_waitable_timer(t_cancel, &rec));
        assert_eq!(rt.wait_for_single_object(t_cancel, 45, &rec), WAIT_TIMEOUT);

        assert!(rt.close_handle(t_oneshot, &rec));
        assert!(rt.close_handle(t_manual, &rec));
        assert!(rt.close_handle(t_periodic, &rec));
        assert!(rt.close_handle(t_cancel, &rec));
        assert!(rt.close_handle(ev_never, &rec));
        assert_eq!(rec.snapshot(128).rows_lost, 0);
    }

    #[test]
    fn thread_descriptions_switch_to_thread_and_cooperative_fiber_table() {
        let rt = ThreadingRuntime::default();
        let rec = test_recorder();

        rt.set_thread_description(u64::MAX - 1, "MainRenderThread", &rec)
            .expect("SetThreadDescription current");
        assert_eq!(
            rt.get_thread_description(u64::MAX - 1, &rec)
                .expect("GetThreadDescription current"),
            "MainRenderThread"
        );
        assert!(rt.switch_to_thread(&rec));

        let main_fiber = rt
            .convert_thread_to_fiber_ex(0xDEAD_BEEF, 1, &rec)
            .expect("ConvertThreadToFiberEx");
        assert_eq!(rt.get_current_fiber(&rec), main_fiber);
        assert_eq!(rt.get_fiber_data(&rec), 0xDEAD_BEEF);
        // Converting same thread twice must fail
        assert!(rt.convert_thread_to_fiber_ex(0, 0, &rec).is_err());

        let worker_fiber =
            rt.create_fiber_ex(64 * 1024, 256 * 1024, 1, 0x1_4000_2000, 0xCAFE_BABE, &rec);
        let (prev, entry, param) = rt
            .switch_to_fiber(worker_fiber, &rec)
            .expect("SwitchToFiber to worker");
        assert_eq!(prev, main_fiber);
        assert_eq!(entry, 0x1_4000_2000);
        assert_eq!(param, 0xCAFE_BABE);
        assert_eq!(rt.get_current_fiber(&rec), worker_fiber);
        assert_eq!(rt.get_fiber_data(&rec), 0xCAFE_BABE);

        let (prev2, _, param2) = rt
            .switch_to_fiber(main_fiber, &rec)
            .expect("SwitchToFiber back to main");
        assert_eq!(prev2, worker_fiber);
        assert_eq!(param2, 0xDEAD_BEEF);

        assert!(rt.delete_fiber(worker_fiber, &rec));
        assert!(rt.delete_fiber(main_fiber, &rec));
        assert_eq!(rt.get_current_fiber(&rec), 0);
    }

    #[test]
    fn close_handle_detaches_running_thread_without_blocking() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();
        let gate = rt.create_event(true, false, &rec);
        let done = rt.create_event(true, false, &rec);

        let rt_worker = Arc::clone(&rt);
        let rec_worker = rec.clone();
        let (worker_handle, _tid) = rt
            .spawn_thread(
                "close-handle-detach-worker",
                Box::new(move || {
                    assert_eq!(
                        rt_worker.wait_for_single_object(gate, INFINITE, &rec_worker),
                        WAIT_OBJECT_0
                    );
                    assert!(rt_worker.set_event(done, &rec_worker));
                    0
                }),
                &rec,
            )
            .unwrap();

        // Closing the handle while the worker is blocked on `gate` must detach immediately.
        assert!(rt.close_handle(worker_handle, &rec));
        assert!(rt.set_event(gate, &rec));
        assert_eq!(rt.wait_for_single_object(done, 2_000, &rec), WAIT_OBJECT_0);
        assert!(rt.close_handle(gate, &rec));
        assert!(rt.close_handle(done, &rec));
    }

    #[test]
    fn init_once_execute_once_begin_complete_failure_retry_and_multithread_contention() {
        use std::sync::atomic::AtomicUsize;

        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();
        let once_addr = 0x1_0000_9000u64;

        rt.init_once_initialize(once_addr, &rec);
        let chk_before = rt
            .init_once_begin_initialize(once_addr, INIT_ONCE_CHECK_ONLY, &rec)
            .expect("check before init");
        assert!(!chk_before.succeeded);

        // First attempt fails -> releases waiter / next contender to retry
        let calls = Arc::new(AtomicUsize::new(0));
        let mut ctx_val = 0u64;
        assert!(!rt.init_once_execute_once(
            once_addr,
            |_c| {
                calls.fetch_add(1, Ordering::SeqCst);
                false
            },
            &mut ctx_val,
            &rec,
        ));

        // Second wave across 8 contending threads -> callback succeeds EXACTLY once!
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut joins = Vec::new();
        for _ in 0..8 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let calls_c = Arc::clone(&calls);
            let bar_c = Arc::clone(&barrier);
            joins.push(std::thread::spawn(move || {
                bar_c.wait();
                let mut local_ctx = 0u64;
                let ok = rt_c.init_once_execute_once(
                    once_addr,
                    |ctx_out| {
                        calls_c.fetch_add(1, Ordering::SeqCst);
                        *ctx_out = 0xDEAD_C0DE_0045u64;
                        true
                    },
                    &mut local_ctx,
                    &rec_c,
                );
                assert!(ok);
                assert_eq!(local_ctx, 0xDEAD_C0DE_0045u64);
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
        // 1 failed attempt + 1 successful init = 2 calls total across 9 attempts
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let chk_after = rt
            .init_once_begin_initialize(once_addr, INIT_ONCE_CHECK_ONLY, &rec)
            .expect("check after init");
        assert!(chk_after.succeeded);
        assert!(!chk_after.pending);
        assert_eq!(chk_after.context, 0xDEAD_C0DE_0045u64);

        // INIT_ONCE_ASYNC loser loses cleanly
        let async_addr = 0x1_0000_9100u64;
        let b1 = rt
            .init_once_begin_initialize(async_addr, INIT_ONCE_ASYNC, &rec)
            .unwrap();
        let b2 = rt
            .init_once_begin_initialize(async_addr, INIT_ONCE_ASYNC, &rec)
            .unwrap();
        assert!(b1.pending && b2.pending);
        assert!(rt.init_once_complete(async_addr, INIT_ONCE_ASYNC, 0x1110, &rec));
        assert!(!rt.init_once_complete(async_addr, INIT_ONCE_ASYNC, 0x2220, &rec));
        let final_async = rt
            .init_once_begin_initialize(async_addr, INIT_ONCE_CHECK_ONLY, &rec)
            .unwrap();
        assert_eq!(final_async.context, 0x1110);
    }

    #[test]
    fn multithread_srw_cv_and_wait_on_address_wake_all_race_free() {
        let rt = Arc::new(ThreadingRuntime::default());
        let rec = test_recorder();
        let lock_addr = 0x2_0000_1000u64;
        let cv_addr = 0x2_0000_1008u64;
        rt.initialize_srw_lock(lock_addr, &rec);
        rt.initialize_condition_variable(cv_addr, &rec);

        let shared_ready = Arc::new(AtomicU32::new(0));
        let wake_count = Arc::new(AtomicU32::new(0));
        let futex_word = Arc::new(AtomicU32::new(0));
        let futex_addr = 0x2_0000_2000u64;

        let mut joins = Vec::new();
        for _ in 0..4 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let ready_c = Arc::clone(&shared_ready);
            let woke_c = Arc::clone(&wake_count);
            joins.push(std::thread::spawn(move || {
                rt_c.acquire_srw_lock_exclusive(lock_addr, &rec_c);
                while ready_c.load(Ordering::Acquire) == 0 {
                    assert!(
                        rt_c.sleep_condition_variable_srw(cv_addr, lock_addr, INFINITE, 0, &rec_c)
                    );
                }
                woke_c.fetch_add(1, Ordering::AcqRel);
                rt_c.release_srw_lock_exclusive(lock_addr, &rec_c);
            }));
        }
        // Let CV waiters park, then wake all under lock
        std::thread::sleep(Duration::from_millis(25));
        rt.acquire_srw_lock_exclusive(lock_addr, &rec);
        shared_ready.store(1, Ordering::Release);
        rt.wake_all_condition_variable(cv_addr, &rec);
        rt.release_srw_lock_exclusive(lock_addr, &rec);
        for j in joins {
            j.join().unwrap();
        }
        assert_eq!(wake_count.load(Ordering::Acquire), 4);

        // WaitOnAddress / WakeByAddressAll across 4 waiters
        let mut addr_joins = Vec::new();
        let cmp = 0u32.to_le_bytes();
        let done_waiters = Arc::new(AtomicU32::new(0));
        for _ in 0..4 {
            let rt_c = Arc::clone(&rt);
            let rec_c = rec.clone();
            let word_c = Arc::clone(&futex_word);
            let done_c = Arc::clone(&done_waiters);
            addr_joins.push(std::thread::spawn(move || {
                while word_c.load(Ordering::Acquire) == 0 {
                    assert!(rt_c.wait_on_address_with_reader(
                        futex_addr,
                        &cmp,
                        2_000,
                        |_, dst| {
                            dst.copy_from_slice(&word_c.load(Ordering::Acquire).to_le_bytes());
                            true
                        },
                        &rec_c,
                    ));
                }
                done_c.fetch_add(1, Ordering::AcqRel);
            }));
        }
        std::thread::sleep(Duration::from_millis(25));
        futex_word.store(1, Ordering::Release);
        rt.wake_by_address_all(futex_addr, &rec);
        for j in addr_joins {
            j.join().unwrap();
        }
        assert_eq!(done_waiters.load(Ordering::Acquire), 4);
    }

    #[test]
    fn mutex_create_open_reentrant_wait_and_release_semantics() {
        let rec = test_recorder();
        let rt = Arc::new(ThreadingRuntime::default());

        // Named mutex creation + ERROR_ALREADY_EXISTS indicator + OpenMutex
        let (h1, exists1) = rt.create_mutex(true, Some("Global\\AnotherLayerTestMtx"), &rec);
        assert!(!exists1);
        let (h2, exists2) = rt.create_mutex(false, Some("Global\\AnotherLayerTestMtx"), &rec);
        assert!(exists2);
        let h_open = rt
            .open_mutex("Global\\AnotherLayerTestMtx", &rec)
            .expect("OpenMutex should find live named mutex");
        assert!(rt.open_mutex("NoSuchMutex", &rec).is_none());

        // Reentrant wait on the owning thread succeeds immediately and requires matching releases
        assert_eq!(rt.wait_for_single_object(h1, 0, &rec), WAIT_OBJECT_0);

        // Other thread times out while owned, then acquires once released twice.
        // Synchronize with a channel instead of a fixed sleep so slow CI VMs
        // cannot release the mutex before the worker thread finishes its timeout check.
        let (timed_out_tx, timed_out_rx) = std::sync::mpsc::channel();
        let rt_t = Arc::clone(&rt);
        let rec_t = rec.clone();
        let worker = std::thread::spawn(move || {
            assert_eq!(rt_t.release_mutex(h2, &rec_t), Err(288)); // ERROR_NOT_OWNER
            assert_eq!(rt_t.wait_for_single_object(h2, 10, &rec_t), WAIT_TIMEOUT);
            timed_out_tx.send(()).unwrap();
            assert_eq!(
                rt_t.wait_for_multiple_objects(&[h2], false, 5_000, &rec_t),
                WAIT_OBJECT_0
            );
            assert_eq!(rt_t.release_mutex(h2, &rec_t), Ok(()));
        });

        timed_out_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker thread should observe WAIT_TIMEOUT while mutex is owned");
        assert_eq!(rt.release_mutex(h1, &rec), Ok(()));
        assert_eq!(rt.release_mutex(h1, &rec), Ok(()));
        assert_eq!(rt.release_mutex(h1, &rec), Err(288));

        worker.join().unwrap();
        assert!(rt.close_handle(h1, &rec));
        assert!(rt.close_handle(h2, &rec));
        assert!(rt.close_handle(h_open, &rec));
        // Once all handles close, OpenMutex returns None cleanly
        assert!(rt.open_mutex("Global\\AnotherLayerTestMtx", &rec).is_none());
    }

    #[test]
    fn wait_all_is_atomic_on_timeout_and_mutex_abandonment_and_dup_timer_close_work() {
        let rt = Arc::new(ThreadingRuntime::new(Arc::new(AtomicU64::new(0x2000))));
        let rec = test_recorder();

        // 1. wait_all = true must NOT consume an auto-reset event when a second handle times out.
        let ev_sig = rt.create_event(false, true, &rec);
        let ev_unsig = rt.create_event(false, false, &rec);
        assert_eq!(
            rt.wait_for_multiple_objects(&[ev_sig, ev_unsig], true, 10, &rec),
            WAIT_TIMEOUT
        );
        // ev_sig must STILL be signaled!
        assert_eq!(rt.wait_for_single_object(ev_sig, 0, &rec), WAIT_OBJECT_0);
        assert!(rt.close_handle(ev_sig, &rec));
        assert!(rt.close_handle(ev_unsig, &rec));

        // 2. Thread exiting while owning a mutex must abandon it -> WAIT_ABANDONED.
        let (mtx, _) = rt.create_mutex(false, None, &rec);
        let rt_t = Arc::clone(&rt);
        let rec_t = rec.clone();
        let (th, _tid) = rt
            .spawn_thread(
                "abandon-mtx",
                Box::new(move || {
                    assert_eq!(
                        rt_t.wait_for_single_object(mtx, 1_000, &rec_t),
                        WAIT_OBJECT_0
                    );
                    // Exit without calling release_mutex!
                    0
                }),
                &rec,
            )
            .unwrap();
        assert_eq!(rt.wait_for_single_object(th, 5_000, &rec), WAIT_OBJECT_0);
        assert_eq!(rt.wait_for_single_object(mtx, 1_000, &rec), WAIT_ABANDONED);
        assert_eq!(rt.release_mutex(mtx, &rec), Ok(()));
        assert!(rt.close_handle(th, &rec));
        assert!(rt.close_handle(mtx, &rec));

        // 3. Closing one handle of a duplicated timer must not cancel the surviving duplicate.
        let t1 = rt.create_waitable_timer_ex(CREATE_WAITABLE_TIMER_MANUAL_RESET, &rec);
        let t2 = rt.duplicate_handle(t1, &rec).expect("dup timer");
        assert!(rt.set_waitable_timer(t1, -200_000, 0, &rec).unwrap()); // 20 ms
        assert!(rt.close_handle(t1, &rec));
        assert_eq!(rt.wait_for_single_object(t2, 2_000, &rec), WAIT_OBJECT_0);
        assert!(rt.close_handle(t2, &rec));
    }

    #[test]
    fn signal_process_exit_wakes_all_infinite_waiters_and_sleeps() {
        let rec = test_recorder();
        let rt = Arc::new(ThreadingRuntime::default());
        let ev = rt.create_event(true, false, &rec);
        let t_timer = rt.create_waitable_timer_ex(0, &rec);

        let rt1 = Arc::clone(&rt);
        let rec1 = rec.clone();
        let j1 = thread::spawn(move || rt1.wait_for_single_object(ev, INFINITE, &rec1));

        let rt2 = Arc::clone(&rt);
        let rec2 = rec.clone();
        let j2 = thread::spawn(move || {
            rt2.wait_for_multiple_objects(&[ev, t_timer], false, INFINITE, &rec2)
        });

        let rt3 = Arc::clone(&rt);
        let j3 = thread::spawn(move || {
            rt3.sleep_interruptible(60_000);
        });

        let rt4 = Arc::clone(&rt);
        let rec4 = rec.clone();
        let j4 = thread::spawn(move || {
            let val = 0x1234u32.to_le_bytes();
            rt4.wait_on_address_with_reader(
                0x5000,
                &val,
                INFINITE,
                |_a, dst| {
                    dst.copy_from_slice(&val);
                    true
                },
                &rec4,
            )
        });

        thread::sleep(Duration::from_millis(20));
        let start = Instant::now();
        rt.signal_process_exit();
        assert!(rt.is_process_exiting());

        assert_eq!(j1.join().unwrap(), WAIT_FAILED);
        assert_eq!(j2.join().unwrap(), WAIT_FAILED);
        j3.join().unwrap();
        assert!(!j4.join().unwrap());
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "process exit wakeup took too long"
        );
        assert!(rt.close_handle(ev, &rec));
        assert!(rt.close_handle(t_timer, &rec));
    }
}
