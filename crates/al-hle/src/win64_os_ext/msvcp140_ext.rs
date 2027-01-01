//! Sandboxed pure-Rust `msvcp140.dll` C++11/17 runtime exports (`msvcp140_ext`).
//!
//! Provides thread, mutex, condition-variable, monotonic/epoch timing, error
//! mapping, exception termination, `_Lockit`, `locale`/`codecvt`, and safe
//! `basic_streambuf`/`basic_ios`/`basic_istream`/`basic_ostream`/`basic_iostream`
//! ABI exports used by unmodified permissive MSVC-built Win64 desktop GUI apps.
//!
//! Pure Rust `std` only: zero external crates, zero host leaks, and zero GPU
//! dependencies. Authored from public Microsoft C++ Standard Library / MSVC
//! runtime documentation.

use super::cli_batch7_ext::active_hooks;
use super::{default_os_ext, read_cstr_bounded};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::ffi::c_void;
use std::hash::{BuildHasher, Hasher};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MSVCP140_DLL: &str = "msvcp140.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;

// MSVC `<xthreads.h>` `_Thrd_result` values.
const THRD_SUCCESS: i32 = 0;
const THRD_TIMEDOUT: i32 = 2;
const THRD_BUSY: i32 = 3;
const THRD_ERROR: i32 = 4;

// MSVC `_Mtx_init_in_situ` type flags.
const MTX_RECURSIVE: i32 = 2;

// MSVC `codecvt_base::result::noconv`.
const CODECVT_NOCONV: i32 = 3;

// MSVC `ios_base::eofbit | failbit | badbit`, format flags, and `_Fmtmask`.
const IOS_EOFBIT: i32 = 1;
const IOS_FAILBIT: i32 = 2;
const IOS_BADBIT: i32 = 4;
const IOS_SKIPWS: i32 = 0x0001;
const IOS_UPPERCASE: i32 = 0x0004;
const IOS_SHOWBASE: i32 = 0x0008;
const IOS_SHOWPOS: i32 = 0x0020;
const IOS_LEFT: i32 = 0x0040;
const IOS_DEC: i32 = 0x0200;
const IOS_OCT: i32 = 0x0400;
const IOS_HEX: i32 = 0x0800;
const IOS_BASEFIELD: i32 = IOS_DEC | IOS_OCT | IOS_HEX;
const IOS_SCIENTIFIC: i32 = 0x1000;
const IOS_FIXED: i32 = 0x2000;
const IOS_FLOATFIELD: i32 = IOS_SCIENTIFIC | IOS_FIXED;
const IOS_FMTMASK: i32 = 0xFFFF;

// Static C-locale wide day/month strings matching MSVC `_Locinfo::_W_Getdays` / `_W_Getmonths`.
const LOCINFO_W_DAYS_ASCII: &[u8] =
    b":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday\0";
const LOCINFO_W_MONTHS_ASCII: &[u8] =
    b":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December\0";
static LOCINFO_W_DAYS_UTF16: OnceLock<Vec<u16>> = OnceLock::new();
static LOCINFO_W_MONTHS_UTF16: OnceLock<Vec<u16>> = OnceLock::new();

fn ascii_bytes_to_utf16(cell: &'static OnceLock<Vec<u16>>, bytes: &[u8]) -> *const u16 {
    cell.get_or_init(|| bytes.iter().map(|&b| u16::from(b)).collect())
        .as_ptr()
}

// 100-nanosecond tick frequency matching Windows QPC / xtime scaling.
const TICKS_PER_SECOND: i64 = 10_000_000;

// Static data exports for MSVC locale/codecvt/numpunct facet identity and vbtable.
static LOCALE_ID_CNT: AtomicI32 = AtomicI32::new(10);
static CODECVT_CHAR_ID: AtomicUsize = AtomicUsize::new(2);
static NUMPUNCT_WCHAR_ID: AtomicUsize = AtomicUsize::new(3);
static NUMPUNCT_CHAR_ID: AtomicUsize = AtomicUsize::new(4);
// MSVC x64 virtual base table for `basic_ostream<char>`:
// slot 0 = 0 (self offset), slot 1 = 0x10 (offset to `basic_ios<char>` virtual base).
static OSTREAM_VBTABLE: [i32; 2] = [0, 0x10];

// Classic locale / `_Locimp` singleton storage (with non-null vtable slot so
// indirect calls through `_Incref`/`_Decref` stay safe).
static DUMMY_FACET_VTABLE: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CLASSIC_LOCIMP: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CLASSIC_LOCALE: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static CODECVT_FACET_OBJ: [AtomicUsize; 4] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static LOCALE_SINGLETON_INIT: OnceLock<()> = OnceLock::new();

static NEXT_THRD_ID: AtomicU32 = AtomicU32::new(1);
static PERF_EPOCH: OnceLock<Instant> = OnceLock::new();

thread_local! {
    static CURRENT_THRD_ID: u32 = NEXT_THRD_ID.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn current_thrd_id() -> u32 {
    CURRENT_THRD_ID.with(|id| *id)
}

#[inline]
fn perf_epoch() -> Instant {
    *PERF_EPOCH.get_or_init(Instant::now)
}

fn ensure_locale_singletons() {
    LOCALE_SINGLETON_INIT.get_or_init(|| {
        let noop_addr = hle_facet_noop as *const () as usize;
        let decref_addr = hle_facet_decref_noop as *const () as usize;
        DUMMY_FACET_VTABLE[0].store(noop_addr, Ordering::Release); // dtor
        DUMMY_FACET_VTABLE[1].store(noop_addr, Ordering::Release); // _Incref
        DUMMY_FACET_VTABLE[2].store(decref_addr, Ordering::Release); // _Decref
        for slot in &DUMMY_FACET_VTABLE[3..] {
            slot.store(noop_addr, Ordering::Release);
        }
        let vtbl_addr = DUMMY_FACET_VTABLE.as_ptr() as usize;
        CLASSIC_LOCIMP[0].store(vtbl_addr, Ordering::Release);
        CLASSIC_LOCIMP[1].store(1, Ordering::Release); // _Refs
        CLASSIC_LOCALE[0].store(CLASSIC_LOCIMP.as_ptr() as usize, Ordering::Release);
        CLASSIC_LOCALE[1].store(CLASSIC_LOCIMP.as_ptr() as usize, Ordering::Release);
        CODECVT_FACET_OBJ[0].store(vtbl_addr, Ordering::Release);
        CODECVT_FACET_OBJ[1].store(1, Ordering::Release); // _Refs
    });
}

#[cfg(target_arch = "x86_64")]
macro_rules! msvcp_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented MSVC C++ runtime signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented MSVC C++ runtime signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! msvcp_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented MSVC C++ runtime signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented MSVC C++ runtime signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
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

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MsvcpXtime {
    pub sec: i64,
    pub nsec: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MsvcpThrdT {
    pub hnd: *mut c_void,
    pub id: u32,
}

#[derive(Debug)]
struct MtxInner {
    owner: Option<u32>,
    depth: u32,
    recursive: bool,
}

#[derive(Debug)]
struct MtxSlot {
    lock: Mutex<MtxInner>,
    cv: Condvar,
}

impl MtxSlot {
    fn new(mtx_type: i32) -> Self {
        Self {
            lock: Mutex::new(MtxInner {
                owner: None,
                depth: 0,
                recursive: (mtx_type & MTX_RECURSIVE) != 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self, tid: u32) -> i32 {
        let mut inner = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match inner.owner {
                None => {
                    inner.owner = Some(tid);
                    inner.depth = 1;
                    return THRD_SUCCESS;
                }
                Some(owner) if owner == tid => {
                    if inner.recursive {
                        inner.depth = inner.depth.saturating_add(1);
                        return THRD_SUCCESS;
                    }
                    // Plain mutex re-lock from same thread returns error instead of deadlocking.
                    return THRD_ERROR;
                }
                Some(_) => {
                    inner = self
                        .cv
                        .wait(inner)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
    }

    fn try_acquire(&self, tid: u32) -> i32 {
        let mut inner = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match inner.owner {
            None => {
                inner.owner = Some(tid);
                inner.depth = 1;
                THRD_SUCCESS
            }
            Some(owner) if owner == tid => {
                if inner.recursive {
                    inner.depth = inner.depth.saturating_add(1);
                    THRD_SUCCESS
                } else {
                    THRD_BUSY
                }
            }
            Some(_) => THRD_BUSY,
        }
    }

    fn release(&self, tid: u32) -> i32 {
        let mut inner = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.owner != Some(tid) || inner.depth == 0 {
            return THRD_ERROR;
        }
        inner.depth -= 1;
        if inner.depth == 0 {
            inner.owner = None;
            self.cv.notify_one();
        }
        THRD_SUCCESS
    }

    fn release_all_for_wait(&self, tid: u32) -> u32 {
        let mut inner = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.owner != Some(tid) {
            return 0;
        }
        let saved = inner.depth;
        inner.owner = None;
        inner.depth = 0;
        self.cv.notify_one();
        saved
    }

    fn reacquire_after_wait(&self, tid: u32, saved_depth: u32) {
        if saved_depth == 0 {
            return;
        }
        let mut inner = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while inner.owner.is_some() {
            inner = self
                .cv
                .wait(inner)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        inner.owner = Some(tid);
        inner.depth = saved_depth;
    }

    fn is_owned_by(&self, tid: u32) -> bool {
        let inner = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.owner == Some(tid)
    }
}

#[derive(Debug)]
struct CndSlot {
    epoch: Mutex<u64>,
    cv: Condvar,
}

impl CndSlot {
    fn new() -> Self {
        Self {
            epoch: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn wait_with_timeout(&self, mtx: &MtxSlot, timeout: Option<Duration>) -> i32 {
        let tid = current_thrd_id();
        // Capture condition epoch before releasing the guest mutex to avoid missed wakeups.
        let guard = self
            .epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seen = *guard;
        let saved_depth = mtx.release_all_for_wait(tid);

        let mut timed_out = false;
        let mut g = guard;
        let start = Instant::now();
        while *g == seen {
            if let Some(total) = timeout {
                let elapsed = start.elapsed();
                if elapsed >= total {
                    timed_out = true;
                    break;
                }
                let rem = total - elapsed;
                let (next_g, wait_res) = self
                    .cv
                    .wait_timeout(g, rem)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                g = next_g;
                if wait_res.timed_out() && *g == seen {
                    timed_out = true;
                    break;
                }
            } else {
                g = self
                    .cv
                    .wait(g)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        drop(g);
        mtx.reacquire_after_wait(tid, saved_depth);
        if timed_out {
            THRD_TIMEDOUT
        } else {
            THRD_SUCCESS
        }
    }

    fn notify_one(&self) {
        let mut g = self
            .epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *g = g.wrapping_add(1);
        self.cv.notify_one();
    }

    fn notify_all(&self) {
        let mut g = self
            .epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *g = g.wrapping_add(1);
        self.cv.notify_all();
    }
}

/// Shared state for `msvcp140_ext`.
#[derive(Debug)]
pub struct Msvcp140State {
    mutexes: Mutex<HashMap<usize, Arc<MtxSlot>>>,
    condvars: Mutex<HashMap<usize, Arc<CndSlot>>>,
    lockits: [Arc<MtxSlot>; 4],
    thread_exit_cnds: Mutex<Vec<(u32, usize, usize)>>,
    recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_setter: RwLock<Option<fn(u32)>>,
}

impl Default for Msvcp140State {
    fn default() -> Self {
        Self::new()
    }
}

impl Msvcp140State {
    #[must_use]
    pub fn new() -> Self {
        Self {
            mutexes: Mutex::new(HashMap::new()),
            condvars: Mutex::new(HashMap::new()),
            lockits: [
                Arc::new(MtxSlot::new(MTX_RECURSIVE)),
                Arc::new(MtxSlot::new(MTX_RECURSIVE)),
                Arc::new(MtxSlot::new(MTX_RECURSIVE)),
                Arc::new(MtxSlot::new(MTX_RECURSIVE)),
            ],
            thread_exit_cnds: Mutex::new(Vec::new()),
            recorder: RwLock::new(None),
            last_error_setter: RwLock::new(None),
        }
    }

    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    pub fn detach_runtime_hooks(&self) {
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_setter
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    pub fn reset(&self) {
        self.mutexes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.condvars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.thread_exit_cnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn record_call(&self, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(MSVCP140_DLL, sym, disp);
        }
    }

    fn get_or_create_mtx(&self, key: usize, mtx_type: i32) -> Arc<MtxSlot> {
        let mut map = self
            .mutexes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            map.entry(key)
                .or_insert_with(|| Arc::new(MtxSlot::new(mtx_type))),
        )
    }

    fn get_or_create_cnd(&self, key: usize) -> Arc<CndSlot> {
        let mut map = self
            .condvars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(map.entry(key).or_insert_with(|| Arc::new(CndSlot::new())))
    }
}

fn xtime_to_remaining(xt: *const MsvcpXtime) -> Option<Duration> {
    if !is_valid_guest_ptr(xt) {
        return None;
    }
    // SAFETY: Caller passed a validated guest pointer to `MsvcpXtime`.
    let t = unsafe { ptr::read_unaligned(xt) };
    if t.sec < 0 {
        return Some(Duration::ZERO);
    }
    let nanos = (t.nsec.max(0) as u32).min(999_999_999);
    let target = UNIX_EPOCH.checked_add(Duration::new(t.sec as u64, nanos))?;
    match target.duration_since(SystemTime::now()) {
        Ok(d) => Some(d),
        Err(_) => Some(Duration::ZERO),
    }
}

fn terminate_std_error(sym: &str, msg: *const u8) -> ! {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(sym, HleCallDisposition::Handled);
    let _msg = unsafe { read_cstr_bounded(msg, 512) };
    if let Some(hooks) = active_hooks() {
        (hooks.exit_process)(3);
    }
    std::process::abort();
}

msvcp_abi_fn!(hle_facet_noop(_this: *mut c_void) {});

msvcp_abi_fn!(hle_facet_decref_noop(_this: *mut c_void) -> *mut c_void {
    ptr::null_mut()
});

// ---- 1. Mutex primitives ----

msvcp_abi_fn!(pub hle_mtx_init_in_situ(mtx: *mut c_void, mtx_type: i32) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Mtx_init_in_situ", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(mtx) {
        return;
    }
    let mut map = st
        .mutexes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.insert(mtx as usize, Arc::new(MtxSlot::new(mtx_type)));
});

msvcp_abi_fn!(pub hle_mtx_destroy_in_situ(mtx: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Mtx_destroy_in_situ", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(mtx) {
        return;
    }
    st.mutexes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(mtx as usize));
});

msvcp_abi_fn!(pub hle_mtx_lock(mtx: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Mtx_lock", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(mtx) {
        return THRD_ERROR;
    }
    // Lazily initialize constexpr zero-initialized `std::mutex` slots as recursive-safe?
    // Plain MSVC `std::mutex` defaults to plain, while `_Mtx_init_in_situ` sets recursive explicitly.
    let slot = st.get_or_create_mtx(mtx as usize, MTX_RECURSIVE);
    slot.acquire(current_thrd_id())
});

msvcp_abi_fn!(pub hle_mtx_trylock(mtx: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Mtx_trylock", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(mtx) {
        return THRD_ERROR;
    }
    let slot = st.get_or_create_mtx(mtx as usize, MTX_RECURSIVE);
    slot.try_acquire(current_thrd_id())
});

msvcp_abi_fn!(pub hle_mtx_unlock(mtx: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Mtx_unlock", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(mtx) {
        return THRD_ERROR;
    }
    let slot = st.get_or_create_mtx(mtx as usize, MTX_RECURSIVE);
    slot.release(current_thrd_id())
});

msvcp_abi_fn!(pub hle_mtx_current_owns(mtx: *const c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Mtx_current_owns", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(mtx) {
        return 0;
    }
    let slot_opt = st
        .mutexes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(mtx as usize))
        .cloned();
    match slot_opt {
        Some(slot) if slot.is_owned_by(current_thrd_id()) => 1,
        _ => 0,
    }
});

// ---- 2. Condition variable primitives ----

msvcp_abi_fn!(pub hle_cnd_init_in_situ(cnd: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_init_in_situ", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(cnd) {
        return;
    }
    st.condvars
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(cnd as usize, Arc::new(CndSlot::new()));
});

msvcp_abi_fn!(pub hle_cnd_destroy_in_situ(cnd: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_destroy_in_situ", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(cnd) {
        return;
    }
    st.condvars
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(cnd as usize));
});

msvcp_abi_fn!(pub hle_cnd_wait(cnd: *mut c_void, mtx: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_wait", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(cnd) || !is_valid_guest_mut_ptr(mtx) {
        return THRD_ERROR;
    }
    let cslot = st.get_or_create_cnd(cnd as usize);
    let mslot = st.get_or_create_mtx(mtx as usize, MTX_RECURSIVE);
    cslot.wait_with_timeout(&mslot, None)
});

msvcp_abi_fn!(pub hle_cnd_timedwait(
    cnd: *mut c_void,
    mtx: *mut c_void,
    target: *const MsvcpXtime,
) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_timedwait", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(cnd) || !is_valid_guest_mut_ptr(mtx) {
        return THRD_ERROR;
    }
    let timeout = xtime_to_remaining(target);
    let cslot = st.get_or_create_cnd(cnd as usize);
    let mslot = st.get_or_create_mtx(mtx as usize, MTX_RECURSIVE);
    cslot.wait_with_timeout(&mslot, timeout)
});

msvcp_abi_fn!(pub hle_cnd_signal(cnd: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_signal", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(cnd) {
        return THRD_ERROR;
    }
    let cslot = st.get_or_create_cnd(cnd as usize);
    cslot.notify_one();
    THRD_SUCCESS
});

msvcp_abi_fn!(pub hle_cnd_broadcast(cnd: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_broadcast", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(cnd) {
        return THRD_ERROR;
    }
    let cslot = st.get_or_create_cnd(cnd as usize);
    cslot.notify_all();
    THRD_SUCCESS
});

msvcp_abi_fn!(pub hle_cnd_register_at_thread_exit(
    cnd: *mut c_void,
    mtx: *mut c_void,
    _p: *mut i32,
) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_register_at_thread_exit", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(cnd) || !is_valid_guest_mut_ptr(mtx) {
        return;
    }
    st.thread_exit_cnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((current_thrd_id(), cnd as usize, mtx as usize));
});

msvcp_abi_fn!(pub hle_cnd_unregister_at_thread_exit(mtx: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_unregister_at_thread_exit", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(mtx) {
        return;
    }
    let mtx_key = mtx as usize;
    st.thread_exit_cnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&(_, _, m)| m != mtx_key);
});

msvcp_abi_fn!(pub hle_cnd_do_broadcast_at_thread_exit() {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Cnd_do_broadcast_at_thread_exit", HleCallDisposition::Handled);
    let tid = current_thrd_id();
    let entries: Vec<(usize, usize)> = {
        let mut list = st
            .thread_exit_cnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut mine = Vec::new();
        list.retain(|&(t, c, m)| {
            if t == tid {
                mine.push((c, m));
                false
            } else {
                true
            }
        });
        mine
    };
    for (cnd_key, mtx_key) in entries {
        let cslot = st
            .condvars
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&cnd_key)
            .cloned();
        let mslot = st
            .mutexes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&mtx_key)
            .cloned();
        if let Some(m) = mslot {
            let _ = m.release(tid);
        }
        if let Some(c) = cslot {
            c.notify_all();
        }
    }
});

// ---- 3. Thread & chrono primitives ----

msvcp_abi_fn!(pub hle_thrd_hardware_concurrency() -> u32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Thrd_hardware_concurrency", HleCallDisposition::Handled);
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1)
});

msvcp_abi_fn!(pub hle_thrd_id() -> u32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Thrd_id", HleCallDisposition::Handled);
    current_thrd_id()
});

msvcp_abi_fn!(pub hle_thrd_join(thr: *const MsvcpThrdT, code: *mut i32) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Thrd_join", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(thr) {
        return THRD_ERROR;
    }
    if is_valid_guest_mut_ptr(code) {
        unsafe { ptr::write_unaligned(code, 0) };
    }
    let val = unsafe { ptr::read_unaligned(thr) };
    if val.hnd.is_null() {
        return THRD_ERROR;
    }
    THRD_SUCCESS
});

msvcp_abi_fn!(pub hle_thrd_detach(thr: *const MsvcpThrdT) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Thrd_detach", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(thr) {
        return THRD_ERROR;
    }
    let val = unsafe { ptr::read_unaligned(thr) };
    if val.hnd.is_null() {
        return THRD_ERROR;
    }
    THRD_SUCCESS
});

msvcp_abi_fn!(pub hle_thrd_yield() {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Thrd_yield", HleCallDisposition::Handled);
    std::thread::yield_now();
});

msvcp_abi_fn!(pub hle_thrd_sleep(target: *const MsvcpXtime) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Thrd_sleep", HleCallDisposition::Handled);
    if let Some(dur) = xtime_to_remaining(target) {
        if !dur.is_zero() {
            std::thread::sleep(dur);
        }
    }
});

msvcp_abi_fn!(pub hle_xtime_get_ticks() -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Xtime_get_ticks", HleCallDisposition::Handled);
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs().min((i64::MAX / TICKS_PER_SECOND) as u64) as i64;
    secs.saturating_mul(TICKS_PER_SECOND)
        .saturating_add((dur.subsec_nanos() / 100) as i64)
});

msvcp_abi_fn!(pub hle_query_perf_counter() -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Query_perf_counter", HleCallDisposition::Handled);
    let elapsed = perf_epoch().elapsed();
    let secs = elapsed.as_secs().min((i64::MAX / TICKS_PER_SECOND) as u64) as i64;
    secs.saturating_mul(TICKS_PER_SECOND)
        .saturating_add((elapsed.subsec_nanos() / 100) as i64)
});

msvcp_abi_fn!(pub hle_query_perf_frequency() -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Query_perf_frequency", HleCallDisposition::Handled);
    TICKS_PER_SECOND
});

// ---- 4. Exceptions, error maps, and random device ----

msvcp_abi_fn!(pub hle_std_xbad_alloc() -> ! {
    terminate_std_error("?_Xbad_alloc@std@@YAXXZ", c"bad allocation".as_ptr().cast())
});

msvcp_abi_fn!(pub hle_std_xbad_function_call() -> ! {
    terminate_std_error(
        "?_Xbad_function_call@std@@YAXXZ",
        c"bad function call".as_ptr().cast(),
    )
});

msvcp_abi_fn!(pub hle_std_throw_cpp_error(_code: i32) -> ! {
    terminate_std_error(
        "?_Throw_Cpp_error@std@@YAXH@Z",
        c"C++ runtime error".as_ptr().cast(),
    )
});

msvcp_abi_fn!(pub hle_std_throw_c_error(_code: i32) -> ! {
    terminate_std_error(
        "?_Throw_C_error@std@@YAXH@Z",
        c"C thread runtime error".as_ptr().cast(),
    )
});

msvcp_abi_fn!(pub hle_std_syserror_map(err: i32) -> *const u8 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?_Syserror_map@std@@YAPEBDH@Z", HleCallDisposition::Handled);
    let msg: &[u8] = match err {
        0 => b"no error\0",
        1 => b"operation not permitted\0",
        2 => b"no such file or directory\0",
        5 => b"io error\0",
        9 => b"bad file descriptor\0",
        11 => b"resource unavailable try again\0",
        12 => b"not enough memory\0",
        13 => b"permission denied\0",
        14 => b"bad address\0",
        16 => b"device or resource busy\0",
        17 => b"file exists\0",
        20 => b"not a directory\0",
        21 => b"is a directory\0",
        22 => b"invalid argument\0",
        24 => b"too many files open\0",
        28 => b"no space on device\0",
        32 => b"broken pipe\0",
        34 => b"result out of range\0",
        35 | 140 => b"resource deadlock would occur\0",
        38 => b"function not supported\0",
        100 => b"address in use\0",
        101 => b"address not available\0",
        104 => b"connection aborted\0",
        105 => b"connection already in progress\0",
        107 => b"connection refused\0",
        108 => b"connection reset\0",
        110 => b"operation canceled\0",
        126 => b"not connected\0",
        138 => b"timed out\0",
        141 => b"would block\0",
        _ => b"unknown error\0",
    };
    msg.as_ptr()
});

msvcp_abi_fn!(pub hle_std_winerror_map(winerr: i32) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?_Winerror_map@std@@YAHH@Z", HleCallDisposition::Handled);
    match winerr {
        0 => 0,
        2 | 3 | 15 => 2,      // ERROR_FILE_NOT_FOUND / PATH_NOT_FOUND -> ENOENT
        4 => 24,              // ERROR_TOO_MANY_OPEN_FILES -> EMFILE
        5 | 19 | 65 => 13,    // ERROR_ACCESS_DENIED -> EACCES
        6 => 9,               // ERROR_INVALID_HANDLE -> EBADF
        8 | 14 => 12,         // ERROR_NOT_ENOUGH_MEMORY / OUTOFMEMORY -> ENOMEM
        12 | 87 => 22,        // ERROR_INVALID_PARAMETER -> EINVAL
        32 | 33 | 170 => 16,  // ERROR_SHARING_VIOLATION / BUSY -> EBUSY
        50 | 120 => 38,       // ERROR_NOT_SUPPORTED -> ENOSYS
        80 | 183 => 17,       // ERROR_FILE_EXISTS / ALREADY_EXISTS -> EEXIST
        112 => 28,            // ERROR_DISK_FULL -> ENOSPC
        109 | 232 => 32,      // ERROR_BROKEN_PIPE -> EPIPE
        145 => 41,            // ERROR_DIR_NOT_EMPTY -> ENOTEMPTY
        258 | 1460 => 138,    // WAIT_TIMEOUT / ERROR_TIMEOUT -> ETIMEDOUT
        995 => 110,           // ERROR_OPERATION_ABORTED -> ECANCELED
        10035 => 141,         // WSAEWOULDBLOCK
        10048 => 100,         // WSAEADDRINUSE
        10054 => 108,         // WSAECONNRESET
        10057 => 126,         // WSAENOTCONN
        10060 => 138,         // WSAETIMEDOUT
        10061 => 107,         // WSAECONNREFUSED
        _ => 0,
    }
});

msvcp_abi_fn!(pub hle_std_uncaught_exception() -> u8 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?uncaught_exception@std@@YA_NXZ", HleCallDisposition::Handled);
    0
});

msvcp_abi_fn!(pub hle_std_uncaught_exceptions() -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?uncaught_exceptions@std@@YAHXZ", HleCallDisposition::Handled);
    0
});

msvcp_abi_fn!(pub hle_std_random_device() -> u32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?_Random_device@std@@YAIXZ", HleCallDisposition::Handled);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(perf_epoch().elapsed().as_nanos() as u64);
    hasher.finish() as u32
});

// ---- 5. `_Lockit`, `locale`, and `codecvt` ----

msvcp_abi_fn!(pub hle_lockit_ctor(this: *mut i32, kind: i32) -> *mut i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("??0_Lockit@std@@QEAA@H@Z", HleCallDisposition::Handled);
    let slot = (kind as usize) & 3;
    if is_valid_guest_mut_ptr(this) {
        unsafe { ptr::write_unaligned(this, slot as i32) };
    }
    let _ = st.lockits[slot].acquire(current_thrd_id());
    this
});

msvcp_abi_fn!(pub hle_lockit_dtor(this: *mut i32) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("??1_Lockit@std@@QEAA@XZ", HleCallDisposition::Handled);
    let slot = if is_valid_guest_ptr(this) {
        (unsafe { ptr::read_unaligned(this) } as usize) & 3
    } else {
        0
    };
    let _ = st.lockits[slot].release(current_thrd_id());
});

msvcp_abi_fn!(pub hle_locale_getgloballocale() -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ",
        HleCallDisposition::Handled,
    );
    ensure_locale_singletons();
    CLASSIC_LOCIMP.as_ptr() as *mut c_void
});

msvcp_abi_fn!(pub hle_locale_classic() -> *const c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?classic@locale@std@@SAAEBV12@XZ", HleCallDisposition::Handled);
    ensure_locale_singletons();
    CLASSIC_LOCALE.as_ptr() as *const c_void
});

msvcp_abi_fn!(pub hle_codecvt_always_noconv(_this: *const c_void) -> u8 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?always_noconv@codecvt_base@std@@QEBA_NXZ",
        HleCallDisposition::Handled,
    );
    1
});

msvcp_abi_fn!(pub hle_codecvt_in_out(
    _this: *const c_void,
    _state: *mut c_void,
    from: *const u8,
    _from_end: *const u8,
    from_next: *mut *const u8,
    to: *mut u8,
    _to_end: *mut u8,
    to_next: *mut *mut u8,
) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?in/out@?$codecvt@DDU_Mbstatet@@@std@@",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(from_next) {
        unsafe { ptr::write_unaligned(from_next, from) };
    }
    if is_valid_guest_mut_ptr(to_next) {
        unsafe { ptr::write_unaligned(to_next, to) };
    }
    CODECVT_NOCONV
});

msvcp_abi_fn!(pub hle_codecvt_unshift(
    _this: *const c_void,
    _state: *mut c_void,
    to: *mut u8,
    _to_end: *mut u8,
    to_next: *mut *mut u8,
) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(to_next) {
        unsafe { ptr::write_unaligned(to_next, to) };
    }
    CODECVT_NOCONV
});

msvcp_abi_fn!(pub hle_codecvt_getcat(
    p_facet: *mut *const c_void,
    _loc: *const c_void,
) -> usize {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Getcat@?$codecvt@DDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
        HleCallDisposition::Handled,
    );
    ensure_locale_singletons();
    if is_valid_guest_mut_ptr(p_facet) {
        let cur = unsafe { ptr::read_unaligned(p_facet) };
        if cur.is_null() {
            unsafe { ptr::write_unaligned(p_facet, CODECVT_FACET_OBJ.as_ptr() as *const c_void) };
        }
    }
    2
});

// ---- 6. Safe `basic_streambuf`, `basic_ios`, `basic_istream`, `basic_ostream`, `basic_iostream`, `_Fiopen` ----

/// Initializes the MSVC x64 `std::basic_streambuf<char>` 104-byte (`0x68`) subobject layout:
/// - `+0x08`: `_Gfirst` (`char*`), `+0x10`: `_Pfirst` (`char*`)
/// - `+0x18`: `_IGfirst` (`&_Gfirst`), `+0x20`: `_IPfirst` (`&_Pfirst`)
/// - `+0x28`: `_Gnext` (`char*`), `+0x30`: `_Pnext` (`char*`)
/// - `+0x38`: `_IGnext` (`&_Gnext`), `+0x40`: `_IPnext` (`&_Pnext`)
/// - `+0x48`: `_Gcount` (`i32`), `+0x4C`: `_Pcount` (`i32`)
/// - `+0x50`: `_IGcount` (`&_Gcount`), `+0x58`: `_IPcount` (`&_Pcount`)
/// - `+0x60`: `_Plocale` (`locale*`)
///
/// Leaving `_IGfirst`/`_IPfirst`/`_IGnext`/`_IPnext`/`_IGcount`/`_IPcount` null causes
/// MSVC-inlined `basic_stringbuf::_Init` and `basic_filebuf::_Init` to null-dereference.
unsafe fn init_msvc_streambuf_layout(this: *mut c_void) {
    if !is_valid_guest_mut_ptr(this) {
        return;
    }
    ensure_locale_singletons();
    let base = this.cast::<u8>();
    let gfirst_ptr = base.add(0x08) as usize;
    let pfirst_ptr = base.add(0x10) as usize;
    let gnext_ptr = base.add(0x28) as usize;
    let pnext_ptr = base.add(0x30) as usize;
    let gcount_ptr = base.add(0x48) as usize;
    let pcount_ptr = base.add(0x4C) as usize;
    ptr::write_unaligned(base.add(0x08).cast::<usize>(), 0);
    ptr::write_unaligned(base.add(0x10).cast::<usize>(), 0);
    ptr::write_unaligned(base.add(0x18).cast::<usize>(), gfirst_ptr);
    ptr::write_unaligned(base.add(0x20).cast::<usize>(), pfirst_ptr);
    ptr::write_unaligned(base.add(0x28).cast::<usize>(), 0);
    ptr::write_unaligned(base.add(0x30).cast::<usize>(), 0);
    ptr::write_unaligned(base.add(0x38).cast::<usize>(), gnext_ptr);
    ptr::write_unaligned(base.add(0x40).cast::<usize>(), pnext_ptr);
    ptr::write_unaligned(base.add(0x48).cast::<i32>(), 0);
    ptr::write_unaligned(base.add(0x4C).cast::<i32>(), 0);
    ptr::write_unaligned(base.add(0x50).cast::<usize>(), gcount_ptr);
    ptr::write_unaligned(base.add(0x58).cast::<usize>(), pcount_ptr);
    ptr::write_unaligned(
        base.add(0x60).cast::<usize>(),
        CLASSIC_LOCALE.as_ptr() as usize,
    );
}

msvcp_abi_fn!(pub hle_streambuf_ctor(this: *mut c_void) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@XZ",
        HleCallDisposition::Handled,
    );
    unsafe { init_msvc_streambuf_layout(this) };
    this
});

msvcp_abi_fn!(pub hle_streambuf_dtor(_this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??1?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAA@XZ",
        HleCallDisposition::Handled,
    );
});

msvcp_abi_fn!(pub hle_streambuf_init(this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXXZ",
        HleCallDisposition::Handled,
    );
    unsafe { init_msvc_streambuf_layout(this) };
});

msvcp_abi_fn!(pub hle_streambuf_init_ptrs(
    this: *mut c_void,
    g_begin: *mut *mut u8,
    g_next: *mut *mut u8,
    g_count: *mut i32,
    p_begin: *mut *mut u8,
    p_next: *mut *mut u8,
    p_count: *mut i32,
) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAPEAD0PEAH001@Z",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) {
        return;
    }
    let base = this.cast::<u8>();
    unsafe {
        ptr::write_unaligned(base.add(0x18).cast::<usize>(), g_begin as usize);
        ptr::write_unaligned(base.add(0x20).cast::<usize>(), p_begin as usize);
        ptr::write_unaligned(base.add(0x38).cast::<usize>(), g_next as usize);
        ptr::write_unaligned(base.add(0x40).cast::<usize>(), p_next as usize);
        ptr::write_unaligned(base.add(0x50).cast::<usize>(), g_count as usize);
        ptr::write_unaligned(base.add(0x58).cast::<usize>(), p_count as usize);
    }
});

msvcp_abi_fn!(pub hle_streambuf_lock(this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Lock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(this) {
        let slot = st.get_or_create_mtx(this as usize, MTX_RECURSIVE);
        let _ = slot.acquire(current_thrd_id());
    }
});

msvcp_abi_fn!(pub hle_streambuf_unlock(this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Unlock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(this) {
        let slot = st.get_or_create_mtx(this as usize, MTX_RECURSIVE);
        let _ = slot.release(current_thrd_id());
    }
});

msvcp_abi_fn!(pub hle_streambuf_getloc(
    _this: *const c_void,
    ret_locale: *mut [usize; 2],
) -> *mut [usize; 2] {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?getloc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEBA?AVlocale@2@XZ",
        HleCallDisposition::Handled,
    );
    ensure_locale_singletons();
    if is_valid_guest_mut_ptr(ret_locale) {
        let locimp = CLASSIC_LOCIMP.as_ptr() as usize;
        unsafe {
            ptr::write_unaligned(ret_locale, [locimp, locimp]);
        }
    }
    ret_locale
});

msvcp_abi_fn!(pub hle_streambuf_imbue(_this: *mut c_void, _loc: *const c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?imbue@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAXAEBVlocale@2@@Z",
        HleCallDisposition::Handled,
    );
});

msvcp_abi_fn!(pub hle_streambuf_sync(_this: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?sync@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
        HleCallDisposition::Handled,
    );
    0
});

msvcp_abi_fn!(pub hle_streambuf_setbuf(
    this: *mut c_void,
    _buf: *mut u8,
    _count: i64,
) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?setbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAPEAV12@PEAD_J@Z",
        HleCallDisposition::Handled,
    );
    this
});

msvcp_abi_fn!(pub hle_streambuf_showmanyc(_this: *mut c_void) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?showmanyc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JXZ",
        HleCallDisposition::Handled,
    );
    0
});

msvcp_abi_fn!(pub hle_streambuf_uflow(_this: *mut c_void) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
        HleCallDisposition::Handled,
    );
    -1
});

msvcp_abi_fn!(pub hle_streambuf_xsgetn(_this: *mut c_void, _buf: *mut u8, _count: i64) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z",
        HleCallDisposition::Handled,
    );
    0
});

unsafe fn streambuf_call_overflow(this: *mut c_void, ch: i32) -> Option<i32> {
    if !is_valid_guest_mut_ptr(this) {
        return None;
    }
    let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
    if !is_valid_guest_ptr(vtbl) || vtbl == DUMMY_FACET_VTABLE.as_ptr().cast::<usize>() {
        return None;
    }
    let overflow_addr = ptr::read_unaligned(vtbl.add(3));
    if overflow_addr < MIN_VALID_GUEST_PTR {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        type OverflowFn = unsafe extern "win64" fn(*mut c_void, i32) -> i32;
        let func: OverflowFn = std::mem::transmute(overflow_addr);
        Some(func(this, ch))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (overflow_addr, ch);
        None
    }
}

msvcp_abi_fn!(pub hle_streambuf_xsputn(this: *mut c_void, buf: *const u8, count: i64) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?xsputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEBD_J@Z",
        HleCallDisposition::Handled,
    );
    if count <= 0 {
        return 0;
    }
    if unsafe { super::human_cpp_batch2::try_write_std_streambuf(this, buf, count) } {
        return count;
    }
    if !is_valid_guest_mut_ptr(this) || !is_valid_guest_ptr(buf) {
        return count;
    }
    let base = this.cast::<u8>();
    unsafe {
        let ig_pnext = ptr::read_unaligned(base.add(0x40).cast::<*mut *mut u8>());
        let ig_pcount = ptr::read_unaligned(base.add(0x58).cast::<*mut i32>());
        let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
        if !is_valid_guest_mut_ptr(ig_pnext)
            || !is_valid_guest_mut_ptr(ig_pcount)
            || !is_valid_guest_ptr(vtbl)
            || vtbl == DUMMY_FACET_VTABLE.as_ptr().cast::<usize>()
        {
            return count;
        }
        let total = count as usize;
        let mut written = 0usize;
        while written < total {
            let pcount = ptr::read_unaligned(ig_pcount);
            let pnext = ptr::read_unaligned(ig_pnext);
            if pcount > 0 && is_valid_guest_mut_ptr(pnext) {
                let chunk = (total - written).min(pcount as usize);
                ptr::copy_nonoverlapping(buf.add(written), pnext, chunk);
                ptr::write_unaligned(ig_pnext, pnext.wrapping_add(chunk));
                ptr::write_unaligned(ig_pcount, pcount - chunk as i32);
                written += chunk;
            } else {
                let ch = i32::from(ptr::read_unaligned(buf.add(written)));
                match streambuf_call_overflow(this, ch) {
                    Some(-1) => break,
                    Some(_) => written += 1,
                    None => return count,
                }
            }
        }
        written as i64
    }
});

msvcp_abi_fn!(pub hle_streambuf_sputn(this: *mut c_void, buf: *const u8, count: i64) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?sputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JPEBD_J@Z",
        HleCallDisposition::Handled,
    );
    if count <= 0 {
        return 0;
    }
    if unsafe { super::human_cpp_batch2::try_write_std_streambuf(this, buf, count) } {
        return count;
    }
    if is_valid_guest_mut_ptr(this) && is_valid_guest_ptr(buf) {
        let vtbl = unsafe { ptr::read_unaligned(this.cast::<*const usize>()) };
        if is_valid_guest_ptr(vtbl) && vtbl != DUMMY_FACET_VTABLE.as_ptr().cast::<usize>() {
            let xsputn_addr = unsafe { ptr::read_unaligned(vtbl.add(9)) };
            if xsputn_addr >= MIN_VALID_GUEST_PTR
                && xsputn_addr != hle_streambuf_xsputn as *const () as usize
            {
                #[cfg(target_arch = "x86_64")]
                {
                    type XsputnFn = unsafe extern "win64" fn(*mut c_void, *const u8, i64) -> i64;
                    let func: XsputnFn = unsafe { std::mem::transmute(xsputn_addr) };
                    return unsafe { func(this, buf, count) };
                }
            }
            return unsafe { hle_streambuf_xsputn(this, buf, count) };
        }
    }
    count
});

msvcp_abi_fn!(pub hle_streambuf_sputc(this: *mut c_void, ch: u8) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?sputc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHD@Z",
        HleCallDisposition::Handled,
    );
    if let Some(kind) = super::human_cpp_batch2::std_streambuf_kind(this) {
        super::human_cpp_batch2::write_std_stream_bytes(kind, &[ch]);
        return i32::from(ch);
    }
    if is_valid_guest_mut_ptr(this) {
        let base = this.cast::<u8>();
        unsafe {
            let ig_pnext = ptr::read_unaligned(base.add(0x40).cast::<*mut *mut u8>());
            let ig_pcount = ptr::read_unaligned(base.add(0x58).cast::<*mut i32>());
            if is_valid_guest_mut_ptr(ig_pnext) && is_valid_guest_mut_ptr(ig_pcount) {
                let pcount = ptr::read_unaligned(ig_pcount);
                let pnext = ptr::read_unaligned(ig_pnext);
                if pcount > 0 && is_valid_guest_mut_ptr(pnext) {
                    ptr::write_unaligned(pnext, ch);
                    ptr::write_unaligned(ig_pnext, pnext.wrapping_add(1));
                    ptr::write_unaligned(ig_pcount, pcount - 1);
                    return i32::from(ch);
                }
            }
            if let Some(res) = streambuf_call_overflow(this, i32::from(ch)) {
                return res;
            }
        }
    }
    i32::from(ch)
});

/// Initializes the MSVC x64 `std::basic_ios<char>` subobject fields:
/// - `+0x10`: `_Mystate`, `+0x14`: `_Except`, `+0x18`: `_Fmtfl`
/// - `+0x20`: `_Prec` (6), `+0x28`: `_Wide` (0)
/// - `+0x30`: `_Arr` (null), `+0x38`: `_Calls` (null)
/// - `+0x40`: `_Ploc` (`&CLASSIC_LOCALE`)
/// - `+0x48`: `_Mystrbuf` (`sb`), `+0x50`: `_Tiestr` (null), `+0x58`: `_Fillch` (`' '`)
unsafe fn init_msvc_basic_ios_layout(ios_ptr: *mut u8, sb: *mut c_void) {
    if !is_valid_guest_mut_ptr(ios_ptr) {
        return;
    }
    ensure_locale_singletons();
    let state = if sb.is_null() { IOS_BADBIT } else { 0 };
    ptr::write_unaligned(ios_ptr.add(0x10).cast::<i32>(), state);
    ptr::write_unaligned(ios_ptr.add(0x14).cast::<i32>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x18).cast::<i32>(), 0x201); // skipws | dec
    ptr::write_unaligned(ios_ptr.add(0x20).cast::<i64>(), 6);
    ptr::write_unaligned(ios_ptr.add(0x28).cast::<i64>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x30).cast::<usize>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x38).cast::<usize>(), 0);
    ptr::write_unaligned(
        ios_ptr.add(0x40).cast::<usize>(),
        CLASSIC_LOCALE.as_ptr() as usize,
    );
    ptr::write_unaligned(ios_ptr.add(0x48).cast::<*mut c_void>(), sb);
    ptr::write_unaligned(ios_ptr.add(0x50).cast::<usize>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x58), b' ');
}

/// Resolves the virtual-base `basic_ios` subobject from `this->vbtable[1]` and
/// initializes it with `sb`.
unsafe fn init_msvc_stream_vbase(this: *mut c_void, sb: *mut c_void) {
    if !is_valid_guest_mut_ptr(this) {
        return;
    }
    let vbtable = ptr::read_unaligned(this.cast::<*const i32>());
    if !is_valid_guest_ptr(vbtable) {
        return;
    }
    let ios_off = ptr::read_unaligned(vbtable.add(1));
    if (0..=4096).contains(&ios_off) {
        let ios_ptr = this.cast::<u8>().add(ios_off as usize);
        init_msvc_basic_ios_layout(ios_ptr, sb);
    }
}

msvcp_abi_fn!(pub hle_ios_ctor(this: *mut c_void) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??0?$basic_ios@DU?$char_traits@D@std@@@std@@IEAA@XZ",
        HleCallDisposition::Handled,
    );
    unsafe { init_msvc_basic_ios_layout(this.cast::<u8>(), ptr::null_mut()) };
    this
});

msvcp_abi_fn!(pub hle_ios_dtor(_this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ",
        HleCallDisposition::Handled,
    );
});

msvcp_abi_fn!(pub hle_ios_clear(this: *mut u8, state: i32, _reraise: u8) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?clear@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(this) {
        // MSVC `ios_base::_Mystate` sits at offset 16 in `ios_base`.
        unsafe { ptr::write_unaligned(this.add(16).cast::<i32>(), state & (IOS_FAILBIT | IOS_BADBIT | 1)) };
    }
});

msvcp_abi_fn!(pub hle_ios_setstate(this: *mut u8, state: i32, _reraise: u8) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?setstate@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(this) {
        unsafe {
            let p = this.add(16).cast::<i32>();
            let cur = ptr::read_unaligned(p);
            ptr::write_unaligned(p, cur | state);
        }
    }
});

msvcp_abi_fn!(pub hle_ios_imbue(
    _this: *mut c_void,
    ret_locale: *mut [usize; 2],
    _new_loc: *const [usize; 2],
) -> *mut [usize; 2] {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?imbue@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z",
        HleCallDisposition::Handled,
    );
    ensure_locale_singletons();
    if is_valid_guest_mut_ptr(ret_locale) {
        let locimp = CLASSIC_LOCIMP.as_ptr() as usize;
        unsafe {
            ptr::write_unaligned(ret_locale, [locimp, locimp]);
        }
    }
    ret_locale
});

msvcp_abi_fn!(pub hle_ostream_ctor(
    this: *mut c_void,
    sb: *mut c_void,
    _is_std: u8,
    init_vbtable: i32,
) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
        HleCallDisposition::Handled,
    );
    unsafe {
        if init_vbtable != 0 && is_valid_guest_mut_ptr(this) {
            // Microsoft x64 ABI virtual-base constructor: when `r9d != 0` (most-derived
            // `std::basic_ostream<char>`), initialize the vbtable slot (`+0x00`) before
            // initializing the virtual `basic_ios<char>` base at `vbtable[1]`.
            ptr::write_unaligned(this.cast::<*const i32>(), OSTREAM_VBTABLE.as_ptr());
        }
        init_msvc_stream_vbase(this, sb);
    }
    this
});

msvcp_abi_fn!(pub hle_ostream_dtor(_this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??1?$basic_ostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
        HleCallDisposition::Handled,
    );
});

msvcp_abi_fn!(pub hle_ostream_flush(this: *mut c_void) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?flush@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ",
        HleCallDisposition::Handled,
    );
    this
});

msvcp_abi_fn!(pub hle_ostream_osfx(_this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Osfx@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ",
        HleCallDisposition::Handled,
    );
});

msvcp_abi_fn!(pub hle_ostream_ins_u32(this: *mut c_void, val: u32) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@I@Z",
        HleCallDisposition::Handled,
    );
    unsafe { ostream_insert_uint(this, u64::from(val), false) };
    this
});

msvcp_abi_fn!(pub hle_istream_ctor(
    this: *mut c_void,
    sb: *mut c_void,
    _is_std: u8,
) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??0?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(this) {
        unsafe {
            // `basic_istream::_Chcount` sits at offset +0x08.
            ptr::write_unaligned(this.cast::<u8>().add(0x08).cast::<i64>(), 0);
            init_msvc_stream_vbase(this, sb);
        }
    }
    this
});

msvcp_abi_fn!(pub hle_istream_dtor(_this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??1?$basic_istream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
        HleCallDisposition::Handled,
    );
});

msvcp_abi_fn!(pub hle_istream_read(
    this: *mut c_void,
    _buf: *mut u8,
    _count: i64,
) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z",
        HleCallDisposition::Handled,
    );
    this
});

msvcp_abi_fn!(pub hle_istream_seekg(
    this: *mut c_void,
    _off: i64,
    _way: i32,
) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
        HleCallDisposition::Handled,
    );
    this
});

msvcp_abi_fn!(pub hle_istream_tellg(
    _this: *mut c_void,
    ret_fpos: *mut [i64; 3],
) -> *mut [i64; 3] {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(ret_fpos) {
        unsafe { ptr::write_unaligned(ret_fpos, [0, -1, 0]) };
    }
    ret_fpos
});

msvcp_abi_fn!(pub hle_istream_ext_f64(this: *mut c_void, out: *mut f64) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAN@Z",
        HleCallDisposition::Handled,
    );
    unsafe {
        if let Some(val) = istream_extract_f64(this) {
            if is_valid_guest_mut_ptr(out) {
                ptr::write_unaligned(out, val);
            }
        }
    }
    this
});

msvcp_abi_fn!(pub hle_iostream_ctor(this: *mut c_void, sb: *mut c_void) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??0?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(this) {
        unsafe {
            ptr::write_unaligned(this.cast::<u8>().add(0x08).cast::<i64>(), 0);
            init_msvc_stream_vbase(this, sb);
        }
    }
    this
});

msvcp_abi_fn!(pub hle_iostream_dtor(_this: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??1?$basic_iostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
        HleCallDisposition::Handled,
    );
});

/// Maps MSVC `std::ios_base::openmode` bits to the corresponding C `fopen` mode string
/// (matching MSVC `<fstream>` `_Fiopen`).
fn msvc_openmode_to_c_mode(mode: i32) -> Option<&'static [u8]> {
    const IOS_IN: i32 = 0x01;
    const IOS_OUT: i32 = 0x02;
    const IOS_ATE: i32 = 0x04;
    const IOS_APP: i32 = 0x08;
    const IOS_TRUNC: i32 = 0x10;
    const IOS_BINARY: i32 = 0x20;

    let binary = (mode & IOS_BINARY) != 0;
    // Note: `_Fiopen` masks off `ate` and `binary` when selecting the mode string.
    match mode & !(IOS_ATE | IOS_BINARY) {
        IOS_IN => Some(if binary { b"rb\0" } else { b"r\0" }),
        IOS_OUT | 0x12 /* IOS_OUT | IOS_TRUNC */ => Some(if binary { b"wb\0" } else { b"w\0" }),
        IOS_APP | 0x0A /* IOS_OUT | IOS_APP */ => Some(if binary { b"ab\0" } else { b"a\0" }),
        0x03 /* IOS_IN | IOS_OUT */ => Some(if binary { b"r+b\0" } else { b"r+\0" }),
        0x13 /* IOS_IN | IOS_OUT | IOS_TRUNC */ => Some(if binary { b"w+b\0" } else { b"w+\0" }),
        0x09 /* IOS_IN | IOS_APP */ | 0x0B /* IOS_IN | IOS_OUT | IOS_APP */ => {
            Some(if binary { b"a+b\0" } else { b"a+\0" })
        }
        _ => {
            // Also accept `IOS_TRUNC` alone as write-truncate only if combined with `IOS_OUT`.
            let _ = IOS_TRUNC;
            None
        }
    }
}

msvcp_abi_fn!(pub hle_std_fiopen(
    filename: *const u8,
    mode: i32,
    _prot: i32,
) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(filename) {
        return ptr::null_mut();
    }
    let Some(c_mode) = msvc_openmode_to_c_mode(mode) else {
        return ptr::null_mut();
    };
    let mut fp: *mut c_void = ptr::null_mut();
    let rc = unsafe { super::crt_gdi_ext::hle_crt_fopen_s(&raw mut fp, filename, c_mode.as_ptr()) };
    if rc == 0 {
        fp
    } else {
        ptr::null_mut()
    }
});

// MSVC x64 `_Cvtvec`: _Page (u32), _Mbcurmax (u32), _Isclocale (i32), _Isleadbyte ([u8; 32]).
const CVTVEC_BYTES: usize = 44;

msvcp_abi_fn!(pub hle_locinfo_getcvt(
    _this: *const c_void,
    ret_cvt: *mut [u8; CVTVEC_BYTES],
) -> *mut [u8; CVTVEC_BYTES] {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(ret_cvt) {
        let mut cvt = [0u8; CVTVEC_BYTES];
        // C locale: _Page = 0, _Mbcurmax = 1, _Isclocale = 1, leadbyte table zeroed.
        cvt[4..8].copy_from_slice(&1u32.to_le_bytes());
        cvt[8..12].copy_from_slice(&1i32.to_le_bytes());
        unsafe { ptr::write_unaligned(ret_cvt, cvt) };
    }
    ret_cvt
});

msvcp_abi_fn!(pub hle_ios_base_clear(this: *mut u8, state: i32) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?clear@ios_base@std@@QEAAXH@Z", HleCallDisposition::Handled);
    if is_valid_guest_mut_ptr(this) {
        // MSVC x64 `ios_base::_Mystate` sits at offset +16.
        unsafe {
            ptr::write_unaligned(
                this.add(16).cast::<i32>(),
                state & (IOS_FAILBIT | IOS_BADBIT | 1),
            );
        }
    }
});

msvcp_abi_fn!(pub hle_streambuf_pubseekoff(
    this: *mut c_void,
    ret_fpos: *mut [i64; 3],
    off: i64,
    way: i32,
    mode: i32,
) -> *mut [i64; 3] {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?pubseekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z",
        HleCallDisposition::Handled,
    );
    if is_valid_guest_mut_ptr(this) && is_valid_guest_mut_ptr(ret_fpos) {
        let vtbl = unsafe { ptr::read_unaligned(this.cast::<*const usize>()) };
        if is_valid_guest_ptr(vtbl) && vtbl != DUMMY_FACET_VTABLE.as_ptr().cast::<usize>() {
            let seekoff_addr = unsafe { ptr::read_unaligned(vtbl.add(10)) };
            if seekoff_addr >= MIN_VALID_GUEST_PTR {
                #[cfg(target_arch = "x86_64")]
                {
                    type SeekoffFn = unsafe extern "win64" fn(
                        *mut c_void,
                        *mut [i64; 3],
                        i64,
                        i32,
                        i32,
                    ) -> *mut [i64; 3];
                    let func: SeekoffFn = unsafe { std::mem::transmute(seekoff_addr) };
                    return unsafe { func(this, ret_fpos, off, way, mode) };
                }
            }
        }
    }
    let _ = (off, way, mode);
    if is_valid_guest_mut_ptr(ret_fpos) {
        unsafe { ptr::write_unaligned(ret_fpos, [0, -1, 0]) };
    }
    ret_fpos
});

msvcp_abi_fn!(pub hle_istream_swap(this: *mut c_void, other: *mut c_void) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?swap@?$basic_istream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) || !is_valid_guest_mut_ptr(other) || this == other {
        return;
    }
    unsafe {
        // Swap `basic_istream::_Chcount` at offset +0x08.
        let ch_a = this.cast::<u8>().add(0x08).cast::<i64>();
        let ch_b = other.cast::<u8>().add(0x08).cast::<i64>();
        let tmp = ptr::read_unaligned(ch_a);
        ptr::write_unaligned(ch_a, ptr::read_unaligned(ch_b));
        ptr::write_unaligned(ch_b, tmp);

        // Swap `basic_ios` fields (0x10..0x59) via each stream's vbtable[1].
        let vt_a = ptr::read_unaligned(this.cast::<*const i32>());
        let vt_b = ptr::read_unaligned(other.cast::<*const i32>());
        if is_valid_guest_ptr(vt_a) && is_valid_guest_ptr(vt_b) {
            let off_a = ptr::read_unaligned(vt_a.add(1));
            let off_b = ptr::read_unaligned(vt_b.add(1));
            if (0..=4096).contains(&off_a) && (0..=4096).contains(&off_b) {
                let ios_a = this.cast::<u8>().add(off_a as usize);
                let ios_b = other.cast::<u8>().add(off_b as usize);
                for off in 0x10..0x59usize {
                    let va = ptr::read_unaligned(ios_a.add(off));
                    let vb = ptr::read_unaligned(ios_b.add(off));
                    ptr::write_unaligned(ios_a.add(off), vb);
                    ptr::write_unaligned(ios_b.add(off), va);
                }
            }
        }
    }
});

msvcp_abi_fn!(pub hle_msvcp_mbrtowc(
    pwc: *mut u16,
    s: *const u8,
    n: usize,
    ps: *mut u64,
    _pcvt: *const c_void,
) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("_Mbrtowc", HleCallDisposition::Handled);
    unsafe { super::ucrt_cli_ext::hle_crt_mbrtowc(pwc, s, n, ps) as i32 }
});

msvcp_abi_fn!(pub hle_streambuf_gninc(this: *mut c_void) -> *mut u8 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) {
        return ptr::null_mut();
    }
    let base = this.cast::<u8>();
    unsafe {
        // MSVC x64 `basic_streambuf<char>`: `_IGnext` at +0x38, `_IGcount` at +0x50.
        let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
        let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
        if !is_valid_guest_mut_ptr(ig_next) || !is_valid_guest_mut_ptr(ig_count) {
            return ptr::null_mut();
        }
        let cur = ptr::read_unaligned(ig_next);
        if cur.is_null() {
            return ptr::null_mut();
        }
        let cnt = ptr::read_unaligned(ig_count);
        ptr::write_unaligned(ig_count, cnt.wrapping_sub(1));
        ptr::write_unaligned(ig_next, cur.wrapping_add(1));
        cur
    }
});

msvcp_abi_fn!(pub hle_ios_fill_set(this: *mut u8, ch: u8) -> u8 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?fill@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAADD@Z",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) {
        return b' ';
    }
    unsafe {
        // MSVC x64 `basic_ios<char>::_Fillch` sits at offset +0x58.
        let p = this.add(0x58);
        let old = ptr::read_unaligned(p);
        ptr::write_unaligned(p, ch);
        old
    }
});

msvcp_abi_fn!(pub hle_ios_base_flags_set(this: *mut u8, new_flags: i32) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?flags@ios_base@std@@QEAAHH@Z", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(this) {
        return 0;
    }
    unsafe {
        // MSVC x64 `ios_base::_Fmtfl` sits at offset +0x18.
        let p = this.add(0x18).cast::<i32>();
        let old = ptr::read_unaligned(p);
        ptr::write_unaligned(p, new_flags & IOS_FMTMASK);
        old
    }
});

msvcp_abi_fn!(pub hle_ios_base_precision_set(this: *mut u8, new_prec: i64) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?precision@ios_base@std@@QEAA_J_J@Z",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) {
        return 0;
    }
    unsafe {
        // MSVC x64 `ios_base::_Prec` sits at offset +0x20.
        let p = this.add(0x20).cast::<i64>();
        let old = ptr::read_unaligned(p);
        ptr::write_unaligned(p, new_prec);
        old
    }
});

msvcp_abi_fn!(pub hle_ios_base_precision_get(this: *const u8) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?precision@ios_base@std@@QEBA_JXZ",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(this) {
        return 0;
    }
    unsafe { ptr::read_unaligned(this.add(0x20).cast::<i64>()) }
});

msvcp_abi_fn!(pub hle_streambuf_gnavail(this: *const c_void) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Gnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(this) {
        return 0;
    }
    unsafe {
        // MSVC x64 `basic_streambuf<char>::_IGcount` sits at +0x50.
        let ig_count = ptr::read_unaligned(this.cast::<u8>().add(0x50).cast::<*const i32>());
        if !is_valid_guest_ptr(ig_count) {
            return 0;
        }
        i64::from(ptr::read_unaligned(ig_count))
    }
});

msvcp_abi_fn!(pub hle_streambuf_pnavail(this: *const c_void) -> i64 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Pnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(this) {
        return 0;
    }
    unsafe {
        // MSVC x64 `basic_streambuf<char>::_IPcount` sits at +0x58.
        let ip_count = ptr::read_unaligned(this.cast::<u8>().add(0x58).cast::<*const i32>());
        if !is_valid_guest_ptr(ip_count) {
            return 0;
        }
        i64::from(ptr::read_unaligned(ip_count))
    }
});

msvcp_abi_fn!(pub hle_streambuf_gndec(this: *mut c_void) -> *mut u8 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_Gndec@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) {
        return ptr::null_mut();
    }
    let base = this.cast::<u8>();
    unsafe {
        let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
        let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
        if !is_valid_guest_mut_ptr(ig_next) || !is_valid_guest_mut_ptr(ig_count) {
            return ptr::null_mut();
        }
        let cur = ptr::read_unaligned(ig_next);
        if cur.is_null() {
            return ptr::null_mut();
        }
        let cnt = ptr::read_unaligned(ig_count);
        ptr::write_unaligned(ig_count, cnt.wrapping_add(1));
        let prev = cur.wrapping_sub(1);
        ptr::write_unaligned(ig_next, prev);
        prev
    }
});

msvcp_abi_fn!(pub hle_streambuf_pbump(this: *mut c_void, count: i32) {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?pbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) {
        return;
    }
    let base = this.cast::<u8>();
    unsafe {
        let ip_next = ptr::read_unaligned(base.add(0x40).cast::<*mut *mut u8>());
        let ip_count = ptr::read_unaligned(base.add(0x58).cast::<*mut i32>());
        if is_valid_guest_mut_ptr(ip_next) {
            let cur = ptr::read_unaligned(ip_next);
            if !cur.is_null() {
                ptr::write_unaligned(ip_next, cur.wrapping_offset(count as isize));
            }
        }
        if is_valid_guest_mut_ptr(ip_count) {
            let cur = ptr::read_unaligned(ip_count);
            ptr::write_unaligned(ip_count, cur.wrapping_sub(count));
        }
    }
});

msvcp_abi_fn!(pub hle_ios_base_setf_1(this: *mut u8, newfmt: i32) -> i32 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call("?setf@ios_base@std@@QEAAHH@Z", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(this) {
        return 0;
    }
    unsafe {
        let p = this.add(0x18).cast::<i32>();
        let old = ptr::read_unaligned(p);
        ptr::write_unaligned(p, old | (newfmt & IOS_FMTMASK));
        old
    }
});

msvcp_abi_fn!(pub hle_locinfo_w_getdays(_this: *const c_void) -> *const u16 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ",
        HleCallDisposition::Handled,
    );
    ascii_bytes_to_utf16(&LOCINFO_W_DAYS_UTF16, LOCINFO_W_DAYS_ASCII)
});

msvcp_abi_fn!(pub hle_locinfo_w_getmonths(_this: *const c_void) -> *const u16 {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ",
        HleCallDisposition::Handled,
    );
    ascii_bytes_to_utf16(&LOCINFO_W_MONTHS_UTF16, LOCINFO_W_MONTHS_ASCII)
});

pub(super) unsafe fn resolve_ios_from_stream(stream: *mut c_void) -> *mut u8 {
    if !is_valid_guest_mut_ptr(stream) {
        return ptr::null_mut();
    }
    let vbtable = ptr::read_unaligned(stream.cast::<*const i32>());
    if !is_valid_guest_ptr(vbtable) {
        return ptr::null_mut();
    }
    let ios_off = ptr::read_unaligned(vbtable.add(1));
    if !(0..=4096).contains(&ios_off) {
        return ptr::null_mut();
    }
    stream.cast::<u8>().add(ios_off as usize)
}

unsafe fn streambuf_call_vfn_i32(sb: *mut c_void, slot: usize, arg: Option<i32>) -> Option<i32> {
    if !is_valid_guest_mut_ptr(sb) {
        return None;
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if !is_valid_guest_ptr(vtbl) || vtbl == DUMMY_FACET_VTABLE.as_ptr().cast::<usize>() {
        return None;
    }
    let addr = ptr::read_unaligned(vtbl.add(slot));
    if addr < MIN_VALID_GUEST_PTR {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(a) = arg {
            type Vfn1 = unsafe extern "win64" fn(*mut c_void, i32) -> i32;
            let f: Vfn1 = std::mem::transmute(addr);
            Some(f(sb, a))
        } else {
            type Vfn0 = unsafe extern "win64" fn(*mut c_void) -> i32;
            let f: Vfn0 = std::mem::transmute(addr);
            Some(f(sb))
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (addr, arg);
        None
    }
}

unsafe fn streambuf_sungetc(sb: *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(sb) {
        return -1;
    }
    let base = sb.cast::<u8>();
    let ig_first = ptr::read_unaligned(base.add(0x18).cast::<*mut *mut u8>());
    let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
    let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_guest_mut_ptr(ig_first)
        && is_valid_guest_mut_ptr(ig_next)
        && is_valid_guest_mut_ptr(ig_count)
    {
        let first = ptr::read_unaligned(ig_first);
        let cur = ptr::read_unaligned(ig_next);
        if !first.is_null() && !cur.is_null() && (cur as usize) > (first as usize) {
            let prev = cur.wrapping_sub(1);
            let cnt = ptr::read_unaligned(ig_count);
            ptr::write_unaligned(ig_next, prev);
            ptr::write_unaligned(ig_count, cnt.wrapping_add(1));
            return i32::from(ptr::read_unaligned(prev));
        }
    }
    // MSVC x64 `basic_streambuf<char>::pbackfail` sits at vtable slot 4.
    streambuf_call_vfn_i32(sb, 4, Some(-1)).unwrap_or(-1)
}

pub(super) unsafe fn streambuf_sgetc(sb: *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(sb) {
        return -1;
    }
    let base = sb.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
    let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_guest_mut_ptr(ig_next) && is_valid_guest_mut_ptr(ig_count) {
        let cur = ptr::read_unaligned(ig_next);
        let cnt = ptr::read_unaligned(ig_count);
        if cnt > 0 && is_valid_guest_ptr(cur) {
            return i32::from(ptr::read_unaligned(cur));
        }
    }
    // MSVC x64 `basic_streambuf<char>::underflow` sits at vtable slot 6.
    streambuf_call_vfn_i32(sb, 6, None).unwrap_or(-1)
}

pub(super) unsafe fn streambuf_sbumpc(sb: *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(sb) {
        return -1;
    }
    let base = sb.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
    let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_guest_mut_ptr(ig_next) && is_valid_guest_mut_ptr(ig_count) {
        let cur = ptr::read_unaligned(ig_next);
        let cnt = ptr::read_unaligned(ig_count);
        if cnt > 0 && is_valid_guest_ptr(cur) {
            let ch = i32::from(ptr::read_unaligned(cur));
            ptr::write_unaligned(ig_next, cur.wrapping_add(1));
            ptr::write_unaligned(ig_count, cnt - 1);
            return ch;
        }
    }
    // MSVC x64 `basic_streambuf<char>::uflow` sits at vtable slot 7.
    streambuf_call_vfn_i32(sb, 7, None).unwrap_or(-1)
}

pub(super) unsafe fn ostream_insert_bytes(this: *mut c_void, bytes: &[u8]) {
    if bytes.is_empty() || !is_valid_guest_mut_ptr(this) {
        return;
    }
    let mut padded = Vec::new();
    let ios = resolve_ios_from_stream(this);
    let out_slice = if is_valid_guest_mut_ptr(ios) {
        let width_p = ios.add(0x28).cast::<i64>();
        let width = ptr::read_unaligned(width_p);
        if width > 0 {
            ptr::write_unaligned(width_p, 0);
        }
        if width > 0 && (width as usize) > bytes.len() {
            let pad_len = (width as usize - bytes.len()).min(256);
            let fill = ptr::read_unaligned(ios.add(0x58));
            let fmtfl = ptr::read_unaligned(ios.add(0x18).cast::<i32>());
            padded.reserve(bytes.len() + pad_len);
            if (fmtfl & IOS_LEFT) != 0 {
                padded.extend_from_slice(bytes);
                padded.resize(bytes.len() + pad_len, fill);
            } else {
                padded.resize(pad_len, fill);
                padded.extend_from_slice(bytes);
            }
            padded.as_slice()
        } else {
            bytes
        }
    } else {
        bytes
    };
    if let Some(kind) = super::human_cpp_batch2::std_ostream_kind(this) {
        super::human_cpp_batch2::write_std_stream_bytes(kind, out_slice);
        return;
    }
    let ios = resolve_ios_from_stream(this);
    if is_valid_guest_mut_ptr(ios) {
        let sb = ptr::read_unaligned(ios.add(0x48).cast::<*mut c_void>());
        if is_valid_guest_mut_ptr(sb) {
            let _ = hle_streambuf_sputn(sb, out_slice.as_ptr(), out_slice.len() as i64);
        }
    }
}

pub(super) unsafe fn ostream_insert_uint(this: *mut c_void, val: u64, neg: bool) {
    let fmtfl = {
        let ios = resolve_ios_from_stream(this);
        if is_valid_guest_ptr(ios) {
            ptr::read_unaligned(ios.add(0x18).cast::<i32>())
        } else {
            IOS_DEC
        }
    };
    let upper = (fmtfl & IOS_UPPERCASE) != 0;
    let showbase = (fmtfl & IOS_SHOWBASE) != 0;
    let showpos = (fmtfl & IOS_SHOWPOS) != 0;
    let mut s = String::with_capacity(24);
    match fmtfl & IOS_BASEFIELD {
        IOS_OCT => {
            if showbase && val != 0 {
                s.push('0');
            }
            s.push_str(&format!("{val:o}"));
        }
        IOS_HEX => {
            if showbase && val != 0 {
                s.push_str(if upper { "0X" } else { "0x" });
            }
            if upper {
                s.push_str(&format!("{val:X}"));
            } else {
                s.push_str(&format!("{val:x}"));
            }
        }
        _ => {
            if neg {
                s.push('-');
            } else if showpos {
                s.push('+');
            }
            s.push_str(&format!("{val}"));
        }
    }
    ostream_insert_bytes(this, s.as_bytes());
}

pub(super) unsafe fn ostream_insert_i64(this: *mut c_void, val: i64) {
    let fmtfl = {
        let ios = resolve_ios_from_stream(this);
        if is_valid_guest_ptr(ios) {
            ptr::read_unaligned(ios.add(0x18).cast::<i32>())
        } else {
            IOS_DEC
        }
    };
    match fmtfl & IOS_BASEFIELD {
        IOS_OCT | IOS_HEX => ostream_insert_uint(this, val as u64, false),
        _ if val < 0 => ostream_insert_uint(this, val.unsigned_abs(), true),
        _ => ostream_insert_uint(this, val as u64, false),
    }
}

pub(super) unsafe fn ostream_insert_f64(this: *mut c_void, val: f64) {
    let (fmtfl, prec) = {
        let ios = resolve_ios_from_stream(this);
        if is_valid_guest_ptr(ios) {
            (
                ptr::read_unaligned(ios.add(0x18).cast::<i32>()),
                ptr::read_unaligned(ios.add(0x20).cast::<i64>()).clamp(0, 17) as usize,
            )
        } else {
            (0, 6)
        }
    };
    let s = match fmtfl & IOS_FLOATFIELD {
        IOS_FIXED => format!("{val:.prec$}"),
        IOS_SCIENTIFIC => {
            if (fmtfl & IOS_UPPERCASE) != 0 {
                format!("{val:.prec$E}")
            } else {
                format!("{val:.prec$e}")
            }
        }
        _ => format!("{val}"),
    };
    ostream_insert_bytes(this, s.as_bytes());
}

pub(super) unsafe fn istream_extract_f64(this: *mut c_void) -> Option<f64> {
    let ios = resolve_ios_from_stream(this);
    if !is_valid_guest_mut_ptr(ios) {
        return None;
    }
    let state_p = ios.add(0x10).cast::<i32>();
    let mut state = ptr::read_unaligned(state_p);
    let sb = ptr::read_unaligned(ios.add(0x48).cast::<*mut c_void>());
    if state != 0 || !is_valid_guest_mut_ptr(sb) {
        ptr::write_unaligned(state_p, state | IOS_FAILBIT);
        return None;
    }
    let fmtfl = ptr::read_unaligned(ios.add(0x18).cast::<i32>());
    if (fmtfl & IOS_SKIPWS) != 0 {
        loop {
            let c = streambuf_sgetc(sb);
            if c == -1 {
                state |= IOS_EOFBIT;
                break;
            }
            if (c as u8).is_ascii_whitespace() {
                let _ = streambuf_sbumpc(sb);
            } else {
                break;
            }
        }
    }
    let mut buf = Vec::with_capacity(32);
    let mut ch = streambuf_sgetc(sb);
    if ch == -1 {
        state |= IOS_EOFBIT | IOS_FAILBIT;
        ptr::write_unaligned(state_p, state);
        return None;
    }
    if ch == i32::from(b'+') || ch == i32::from(b'-') {
        buf.push(ch as u8);
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
    }
    let mut saw_digit = false;
    while ch != -1 && (ch as u8).is_ascii_digit() {
        saw_digit = true;
        buf.push(ch as u8);
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
    }
    if ch == i32::from(b'.') {
        buf.push(b'.');
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
        while ch != -1 && (ch as u8).is_ascii_digit() {
            saw_digit = true;
            buf.push(ch as u8);
            let _ = streambuf_sbumpc(sb);
            ch = streambuf_sgetc(sb);
        }
    }
    if saw_digit && (ch == i32::from(b'e') || ch == i32::from(b'E')) {
        buf.push(ch as u8);
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
        if ch == i32::from(b'+') || ch == i32::from(b'-') {
            buf.push(ch as u8);
            let _ = streambuf_sbumpc(sb);
            ch = streambuf_sgetc(sb);
        }
        let mut saw_exp = false;
        while ch != -1 && (ch as u8).is_ascii_digit() {
            saw_exp = true;
            buf.push(ch as u8);
            let _ = streambuf_sbumpc(sb);
            ch = streambuf_sgetc(sb);
        }
        if !saw_exp {
            if ch == -1 {
                state |= IOS_EOFBIT;
            }
            state |= IOS_FAILBIT;
            ptr::write_unaligned(state_p, state);
            return None;
        }
    }
    if ch == -1 {
        state |= IOS_EOFBIT;
    }
    if !saw_digit {
        state |= IOS_FAILBIT;
        ptr::write_unaligned(state_p, state);
        return None;
    }
    let parsed = std::str::from_utf8(&buf)
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    match parsed {
        Some(v) => {
            ptr::write_unaligned(state_p, state);
            Some(v)
        }
        None => {
            state |= IOS_FAILBIT;
            ptr::write_unaligned(state_p, state);
            None
        }
    }
}

/// Parses a signed or unsigned integer from a `basic_istream<char>` following
/// MSVC `num_get::do_get` base/sign/whitespace/overflow rules.
/// Returns `Some((magnitude, is_negative))` if at least one digit was parsed.
pub(super) unsafe fn istream_extract_uint_state(
    this: *mut c_void,
    max_val: u64,
    allow_signed: bool,
) -> (Option<i64>, Option<u64>, bool) {
    let ios = resolve_ios_from_stream(this);
    if !is_valid_guest_mut_ptr(ios) {
        return (None, None, false);
    }
    let state_p = ios.add(0x10).cast::<i32>();
    let mut state = ptr::read_unaligned(state_p);
    let sb = ptr::read_unaligned(ios.add(0x48).cast::<*mut c_void>());
    if state != 0 || !is_valid_guest_mut_ptr(sb) {
        ptr::write_unaligned(state_p, state | IOS_FAILBIT);
        return (None, None, false);
    }
    let fmtfl = ptr::read_unaligned(ios.add(0x18).cast::<i32>());
    if (fmtfl & IOS_SKIPWS) != 0 {
        loop {
            let c = streambuf_sgetc(sb);
            if c == -1 {
                state |= IOS_EOFBIT;
                break;
            }
            if (c as u8).is_ascii_whitespace() {
                let _ = streambuf_sbumpc(sb);
            } else {
                break;
            }
        }
    }
    let mut ch = streambuf_sgetc(sb);
    if ch == -1 {
        state |= IOS_EOFBIT | IOS_FAILBIT;
        ptr::write_unaligned(state_p, state);
        return (None, None, false);
    }
    let mut neg = false;
    if ch == i32::from(b'+') {
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
    } else if ch == i32::from(b'-') {
        neg = true;
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
    }
    let mut radix: u64 = match fmtfl & IOS_BASEFIELD {
        IOS_OCT => 8,
        IOS_HEX => 16,
        IOS_DEC => 10,
        _ => 0, // auto-detect
    };
    let mut saw_digit = false;
    if ch == i32::from(b'0') {
        saw_digit = true;
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
        if (radix == 0 || radix == 16) && (ch == i32::from(b'x') || ch == i32::from(b'X')) {
            radix = 16;
            saw_digit = false;
            let _ = streambuf_sbumpc(sb);
            ch = streambuf_sgetc(sb);
        } else if radix == 0 {
            radix = 8;
        }
    } else if radix == 0 {
        radix = 10;
    }
    let mut acc: u64 = 0;
    let mut overflow = false;
    while ch != -1 {
        let b = ch as u8;
        let digit = match b {
            b'0'..=b'9' => Some(u64::from(b - b'0')),
            b'a'..=b'f' if radix == 16 => Some(u64::from(b - b'a' + 10)),
            b'A'..=b'F' if radix == 16 => Some(u64::from(b - b'A' + 10)),
            _ => None,
        };
        let Some(d) = digit.filter(|&d| d < radix) else {
            break;
        };
        saw_digit = true;
        match acc.checked_mul(radix).and_then(|v| v.checked_add(d)) {
            Some(v) => acc = v,
            None => overflow = true,
        }
        let _ = streambuf_sbumpc(sb);
        ch = streambuf_sgetc(sb);
    }
    if ch == -1 {
        state |= IOS_EOFBIT;
    }
    if !saw_digit {
        state |= IOS_FAILBIT;
        ptr::write_unaligned(state_p, state);
        return (None, None, false);
    }
    if allow_signed {
        let pos_max = i64::MAX as u64;
        let neg_mag_max = (i64::MAX as u64) + 1;
        let signed = if neg {
            if overflow || acc > neg_mag_max {
                state |= IOS_FAILBIT;
                i64::MIN
            } else if acc == neg_mag_max {
                i64::MIN
            } else {
                -(acc as i64)
            }
        } else if overflow || acc > pos_max {
            state |= IOS_FAILBIT;
            i64::MAX
        } else {
            acc as i64
        };
        ptr::write_unaligned(state_p, state);
        (Some(signed), None, true)
    } else {
        let unsigned = if neg {
            if overflow || acc > max_val {
                state |= IOS_FAILBIT;
                max_val
            } else {
                (0u64.wrapping_sub(acc)) & max_val
            }
        } else if overflow || acc > max_val {
            state |= IOS_FAILBIT;
            max_val
        } else {
            acc
        };
        ptr::write_unaligned(state_p, state);
        (None, Some(unsigned), true)
    }
}

msvcp_abi_fn!(pub hle_istream_unget(this: *mut c_void) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "?unget@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(this) {
        return this;
    }
    unsafe {
        // Reset `basic_istream::_Chcount` at +0x08.
        ptr::write_unaligned(this.cast::<u8>().add(0x08).cast::<i64>(), 0);
        let ios = resolve_ios_from_stream(this);
        if is_valid_guest_mut_ptr(ios) {
            let state_p = ios.add(0x10).cast::<i32>();
            let mut state = ptr::read_unaligned(state_p) & !IOS_EOFBIT;
            let sb = ptr::read_unaligned(ios.add(0x48).cast::<*mut c_void>());
            if state == 0 && is_valid_guest_mut_ptr(sb) && streambuf_sungetc(sb) == -1 {
                state |= IOS_BADBIT;
            }
            ptr::write_unaligned(state_p, state);
        }
    }
    this
});

msvcp_abi_fn!(pub hle_istream_ext_i64(this: *mut c_void, out: *mut i64) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_J@Z",
        HleCallDisposition::Handled,
    );
    unsafe {
        if let (Some(val), _, true) = istream_extract_uint_state(this, u64::MAX, true) {
            if is_valid_guest_mut_ptr(out) {
                ptr::write_unaligned(out, val);
            }
        }
    }
    this
});

msvcp_abi_fn!(pub hle_istream_ext_u64(this: *mut c_void, out: *mut u64) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_K@Z",
        HleCallDisposition::Handled,
    );
    unsafe {
        if let (_, Some(val), true) = istream_extract_uint_state(this, u64::MAX, false) {
            if is_valid_guest_mut_ptr(out) {
                ptr::write_unaligned(out, val);
            }
        }
    }
    this
});

msvcp_abi_fn!(pub hle_istream_ext_u16(this: *mut c_void, out: *mut u16) -> *mut c_void {
    let st = &default_os_ext().msvcp140_ext;
    st.record_call(
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAG@Z",
        HleCallDisposition::Handled,
    );
    unsafe {
        if let (_, Some(val), true) = istream_extract_uint_state(this, u64::from(u16::MAX), false) {
            if is_valid_guest_mut_ptr(out) {
                ptr::write_unaligned(out, val as u16);
            }
        }
    }
    this
});

/// Classifies whether `(canonical_dll, sym_name)` is implemented by `msvcp140_ext`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if canonical_dll != MSVCP140_DLL {
        return None;
    }
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves a `msvcp140.dll` export pointer for `sym_name`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    if canonical_dll != MSVCP140_DLL {
        return None;
    }
    let addr = match sym_name {
        // Mutex primitives
        "_Mtx_init_in_situ" => hle_mtx_init_in_situ as *const () as usize,
        "_Mtx_destroy_in_situ" => hle_mtx_destroy_in_situ as *const () as usize,
        "_Mtx_lock" => hle_mtx_lock as *const () as usize,
        "_Mtx_trylock" => hle_mtx_trylock as *const () as usize,
        "_Mtx_unlock" => hle_mtx_unlock as *const () as usize,
        "_Mtx_current_owns" => hle_mtx_current_owns as *const () as usize,
        // Condition variable primitives
        "_Cnd_init_in_situ" => hle_cnd_init_in_situ as *const () as usize,
        "_Cnd_destroy_in_situ" => hle_cnd_destroy_in_situ as *const () as usize,
        "_Cnd_wait" => hle_cnd_wait as *const () as usize,
        "_Cnd_timedwait" => hle_cnd_timedwait as *const () as usize,
        "_Cnd_signal" => hle_cnd_signal as *const () as usize,
        "_Cnd_broadcast" => hle_cnd_broadcast as *const () as usize,
        "_Cnd_register_at_thread_exit" => hle_cnd_register_at_thread_exit as *const () as usize,
        "_Cnd_unregister_at_thread_exit" => {
            hle_cnd_unregister_at_thread_exit as *const () as usize
        }
        "_Cnd_do_broadcast_at_thread_exit" => {
            hle_cnd_do_broadcast_at_thread_exit as *const () as usize
        }
        // Thread & chrono primitives
        "_Thrd_hardware_concurrency" => hle_thrd_hardware_concurrency as *const () as usize,
        "_Thrd_id" => hle_thrd_id as *const () as usize,
        "_Thrd_join" => hle_thrd_join as *const () as usize,
        "_Thrd_detach" => hle_thrd_detach as *const () as usize,
        "_Thrd_yield" => hle_thrd_yield as *const () as usize,
        "_Thrd_sleep" => hle_thrd_sleep as *const () as usize,
        "_Xtime_get_ticks" => hle_xtime_get_ticks as *const () as usize,
        "_Query_perf_counter" => hle_query_perf_counter as *const () as usize,
        "_Query_perf_frequency" => hle_query_perf_frequency as *const () as usize,
        // Exceptions, error maps, random device
        "?_Xbad_alloc@std@@YAXXZ" => hle_std_xbad_alloc as *const () as usize,
        "?_Xbad_function_call@std@@YAXXZ" => hle_std_xbad_function_call as *const () as usize,
        "?_Throw_Cpp_error@std@@YAXH@Z" => hle_std_throw_cpp_error as *const () as usize,
        "?_Throw_C_error@std@@YAXH@Z" => hle_std_throw_c_error as *const () as usize,
        "?_Syserror_map@std@@YAPEBDH@Z" => hle_std_syserror_map as *const () as usize,
        "?_Winerror_map@std@@YAHH@Z" => hle_std_winerror_map as *const () as usize,
        "?uncaught_exception@std@@YA_NXZ" => hle_std_uncaught_exception as *const () as usize,
        "?uncaught_exceptions@std@@YAHXZ" => hle_std_uncaught_exceptions as *const () as usize,
        "?_Random_device@std@@YAIXZ" => hle_std_random_device as *const () as usize,
        // _Lockit, locale, codecvt
        "??0_Lockit@std@@QEAA@H@Z" => hle_lockit_ctor as *const () as usize,
        "??1_Lockit@std@@QEAA@XZ" => hle_lockit_dtor as *const () as usize,
        "?_Id_cnt@id@locale@std@@0HA" => (&raw const LOCALE_ID_CNT) as usize,
        "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A" => (&raw const CODECVT_CHAR_ID) as usize,
        "?id@?$numpunct@_W@std@@2V0locale@2@A" => (&raw const NUMPUNCT_WCHAR_ID) as usize,
        "?id@?$numpunct@D@std@@2V0locale@2@A" => (&raw const NUMPUNCT_CHAR_ID) as usize,
        "??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@" => {
            OSTREAM_VBTABLE.as_ptr() as usize
        }
        "?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ" => hle_locinfo_getcvt as *const () as usize,
        "?clear@ios_base@std@@QEAAXH@Z" => hle_ios_base_clear as *const () as usize,
        "?pubseekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z" => {
            hle_streambuf_pubseekoff as *const () as usize
        }
        "?swap@?$basic_istream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z" => {
            hle_istream_swap as *const () as usize
        }
        "_Mbrtowc" => hle_msvcp_mbrtowc as *const () as usize,
        "?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ" => {
            hle_streambuf_gninc as *const () as usize
        }
        "?fill@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAADD@Z" => {
            hle_ios_fill_set as *const () as usize
        }
        "?flags@ios_base@std@@QEAAHH@Z" => hle_ios_base_flags_set as *const () as usize,
        "?precision@ios_base@std@@QEAA_J_J@Z" => hle_ios_base_precision_set as *const () as usize,
        "?precision@ios_base@std@@QEBA_JXZ" => hle_ios_base_precision_get as *const () as usize,
        "?_Gnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ" => {
            hle_streambuf_gnavail as *const () as usize
        }
        "?_Pnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ" => {
            hle_streambuf_pnavail as *const () as usize
        }
        "?_Gndec@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ" => {
            hle_streambuf_gndec as *const () as usize
        }
        "?pbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z" => {
            hle_streambuf_pbump as *const () as usize
        }
        "?setf@ios_base@std@@QEAAHH@Z" => hle_ios_base_setf_1 as *const () as usize,
        "?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ" => hle_locinfo_w_getdays as *const () as usize,
        "?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ" => hle_locinfo_w_getmonths as *const () as usize,
        "?unget@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ" => {
            hle_istream_unget as *const () as usize
        }
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_J@Z" => {
            hle_istream_ext_i64 as *const () as usize
        }
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_K@Z" => {
            hle_istream_ext_u64 as *const () as usize
        }
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAG@Z" => {
            hle_istream_ext_u16 as *const () as usize
        }
        "?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ" => {
            hle_locale_getgloballocale as *const () as usize
        }
        "?classic@locale@std@@SAAEBV12@XZ" => hle_locale_classic as *const () as usize,
        "?always_noconv@codecvt_base@std@@QEBA_NXZ" => {
            hle_codecvt_always_noconv as *const () as usize
        }
        "?in@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z"
        | "?out@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z" => {
            hle_codecvt_in_out as *const () as usize
        }
        "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z" => {
            hle_codecvt_unshift as *const () as usize
        }
        "?_Getcat@?$codecvt@DDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z" => {
            hle_codecvt_getcat as *const () as usize
        }
        // basic_streambuf
        "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@XZ" => {
            hle_streambuf_ctor as *const () as usize
        }
        "??1?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            hle_streambuf_dtor as *const () as usize
        }
        "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXXZ" => {
            hle_streambuf_init as *const () as usize
        }
        "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAPEAD0PEAH001@Z" => {
            hle_streambuf_init_ptrs as *const () as usize
        }
        "?_Lock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ" => {
            hle_streambuf_lock as *const () as usize
        }
        "?_Unlock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ" => {
            hle_streambuf_unlock as *const () as usize
        }
        "?getloc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEBA?AVlocale@2@XZ" => {
            hle_streambuf_getloc as *const () as usize
        }
        "?imbue@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAXAEBVlocale@2@@Z" => {
            hle_streambuf_imbue as *const () as usize
        }
        "?sync@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ" => {
            hle_streambuf_sync as *const () as usize
        }
        "?setbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAPEAV12@PEAD_J@Z" => {
            hle_streambuf_setbuf as *const () as usize
        }
        "?showmanyc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JXZ" => {
            hle_streambuf_showmanyc as *const () as usize
        }
        "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ" => {
            hle_streambuf_uflow as *const () as usize
        }
        "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z" => {
            hle_streambuf_xsgetn as *const () as usize
        }
        "?xsputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEBD_J@Z" => {
            hle_streambuf_xsputn as *const () as usize
        }
        "?sputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JPEBD_J@Z" => {
            hle_streambuf_sputn as *const () as usize
        }
        "?sputc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHD@Z" => {
            hle_streambuf_sputc as *const () as usize
        }
        // basic_ios
        "??0?$basic_ios@DU?$char_traits@D@std@@@std@@IEAA@XZ" => {
            hle_ios_ctor as *const () as usize
        }
        "??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            hle_ios_dtor as *const () as usize
        }
        "?clear@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z" => {
            hle_ios_clear as *const () as usize
        }
        "?setstate@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z" => {
            hle_ios_setstate as *const () as usize
        }
        "?imbue@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z" => {
            hle_ios_imbue as *const () as usize
        }
        // basic_ostream
        "??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z" => {
            hle_ostream_ctor as *const () as usize
        }
        "??1?$basic_ostream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            hle_ostream_dtor as *const () as usize
        }
        "?flush@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ" => {
            hle_ostream_flush as *const () as usize
        }
        "?_Osfx@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ" => {
            hle_ostream_osfx as *const () as usize
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@I@Z" => {
            hle_ostream_ins_u32 as *const () as usize
        }
        // basic_istream
        "??0?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z" => {
            hle_istream_ctor as *const () as usize
        }
        "??1?$basic_istream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            hle_istream_dtor as *const () as usize
        }
        "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z" => {
            hle_istream_read as *const () as usize
        }
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z" => {
            hle_istream_seekg as *const () as usize
        }
        "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ" => {
            hle_istream_tellg as *const () as usize
        }
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAN@Z" => {
            hle_istream_ext_f64 as *const () as usize
        }
        // basic_iostream & _Fiopen
        "??0?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z" => {
            hle_iostream_ctor as *const () as usize
        }
        "??1?$basic_iostream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            hle_iostream_dtor as *const () as usize
        }
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z" => hle_std_fiopen as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            let os = default_os_ext();
            os.msvcp140_ext.reset();
            os.msvcp140_ext.detach_runtime_hooks();
        }
    }

    #[test]
    fn mutex_recursive_and_condvar_signal_roundtrip() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = ResetGuard;
        let mut mtx_buf = [0u8; 80];
        let mut cnd_buf = [0u8; 72];
        let mtx_ptr = mtx_buf.as_mut_ptr().cast::<c_void>();
        let cnd_ptr = cnd_buf.as_mut_ptr().cast::<c_void>();

        unsafe {
            hle_mtx_init_in_situ(mtx_ptr, MTX_RECURSIVE);
            hle_cnd_init_in_situ(cnd_ptr);
            assert_eq!(hle_mtx_lock(mtx_ptr), THRD_SUCCESS);
            assert_eq!(hle_mtx_lock(mtx_ptr), THRD_SUCCESS);
            assert_eq!(hle_mtx_current_owns(mtx_ptr), 1);
            assert_eq!(hle_mtx_unlock(mtx_ptr), THRD_SUCCESS);
            assert_eq!(hle_mtx_current_owns(mtx_ptr), 1);
            assert_eq!(hle_mtx_unlock(mtx_ptr), THRD_SUCCESS);
            assert_eq!(hle_mtx_current_owns(mtx_ptr), 0);

            let ready = Arc::new(AtomicBool::new(false));
            let ready2 = Arc::clone(&ready);
            let mtx_addr = mtx_ptr as usize;
            let cnd_addr = cnd_ptr as usize;
            let t = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                let mp = mtx_addr as *mut c_void;
                let cp = cnd_addr as *mut c_void;
                assert_eq!(hle_mtx_lock(mp), THRD_SUCCESS);
                ready2.store(true, Ordering::Release);
                assert_eq!(hle_cnd_signal(cp), THRD_SUCCESS);
                assert_eq!(hle_mtx_unlock(mp), THRD_SUCCESS);
            });

            assert_eq!(hle_mtx_lock(mtx_ptr), THRD_SUCCESS);
            while !ready.load(Ordering::Acquire) {
                assert_eq!(hle_cnd_wait(cnd_ptr, mtx_ptr), THRD_SUCCESS);
            }
            assert_eq!(hle_mtx_unlock(mtx_ptr), THRD_SUCCESS);
            t.join().expect("worker thread join");

            // Timed wait expires cleanly with THRD_TIMEDOUT.
            assert_eq!(hle_mtx_lock(mtx_ptr), THRD_SUCCESS);
            let past = MsvcpXtime { sec: 1, nsec: 0 };
            assert_eq!(hle_cnd_timedwait(cnd_ptr, mtx_ptr, &past), THRD_TIMEDOUT);
            assert_eq!(hle_mtx_current_owns(mtx_ptr), 1);
            assert_eq!(hle_mtx_unlock(mtx_ptr), THRD_SUCCESS);

            hle_cnd_destroy_in_situ(cnd_ptr);
            hle_mtx_destroy_in_situ(mtx_ptr);
        }
    }

    #[test]
    fn chrono_error_maps_and_locale_exports_work() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = ResetGuard;
        unsafe {
            assert!(hle_thrd_hardware_concurrency() >= 1);
            assert_ne!(hle_thrd_id(), 0);
            assert_eq!(hle_query_perf_frequency(), TICKS_PER_SECOND);
            let c1 = hle_query_perf_counter();
            let c2 = hle_query_perf_counter();
            assert!(c2 >= c1);
            assert!(hle_xtime_get_ticks() > 0);
            assert_eq!(hle_std_winerror_map(2), 2);
            assert_eq!(hle_std_winerror_map(5), 13);
            assert_eq!(hle_std_winerror_map(87), 22);
            assert_eq!(hle_std_winerror_map(99999), 0);
            let msg = hle_std_syserror_map(22);
            assert_eq!(
                read_cstr_bounded(msg, 64).as_deref(),
                Some("invalid argument")
            );
            assert_eq!(hle_std_uncaught_exception(), 0);
            assert_eq!(hle_std_uncaught_exceptions(), 0);
            let _ = hle_std_random_device();

            let mut lockit = -1i32;
            assert_eq!(hle_lockit_ctor(&mut lockit, 0), &raw mut lockit);
            hle_lockit_dtor(&mut lockit);

            let loc = hle_locale_getgloballocale();
            assert!(!loc.is_null());
            assert!(!hle_locale_classic().is_null());
            assert_eq!(hle_codecvt_always_noconv(ptr::null()), 1);

            let mut ret_loc = [0usize; 2];
            assert_eq!(
                hle_streambuf_getloc(ptr::null(), &mut ret_loc),
                &raw mut ret_loc
            );
            assert_ne!(ret_loc[0], 0);

            let mut fpos = [0i64; 3];
            assert_eq!(hle_istream_tellg(ptr::null_mut(), &mut fpos), &raw mut fpos);
            assert_eq!(fpos[1], -1);
            assert!(hle_std_fiopen(c"missing.txt".as_ptr().cast(), 1, 0).is_null());
        }
    }

    #[test]
    fn all_core_and_rio_symbols_classify_and_lookup() {
        for sym in [
            "_Mtx_init_in_situ",
            "_Mtx_destroy_in_situ",
            "_Mtx_lock",
            "_Mtx_trylock",
            "_Mtx_unlock",
            "_Mtx_current_owns",
            "_Cnd_init_in_situ",
            "_Cnd_destroy_in_situ",
            "_Cnd_wait",
            "_Cnd_timedwait",
            "_Cnd_signal",
            "_Cnd_broadcast",
            "_Cnd_register_at_thread_exit",
            "_Cnd_unregister_at_thread_exit",
            "_Cnd_do_broadcast_at_thread_exit",
            "_Thrd_hardware_concurrency",
            "_Thrd_id",
            "_Thrd_join",
            "_Thrd_detach",
            "_Thrd_yield",
            "_Thrd_sleep",
            "_Xtime_get_ticks",
            "_Query_perf_counter",
            "_Query_perf_frequency",
            "?_Xbad_alloc@std@@YAXXZ",
            "?_Xbad_function_call@std@@YAXXZ",
            "?_Throw_Cpp_error@std@@YAXH@Z",
            "?_Throw_C_error@std@@YAXH@Z",
            "?_Syserror_map@std@@YAPEBDH@Z",
            "?_Winerror_map@std@@YAHH@Z",
            "?uncaught_exception@std@@YA_NXZ",
            "?uncaught_exceptions@std@@YAHXZ",
            "?_Random_device@std@@YAIXZ",
            "??0_Lockit@std@@QEAA@H@Z",
            "??1_Lockit@std@@QEAA@XZ",
            "?_Id_cnt@id@locale@std@@0HA",
            "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A",
            "?id@?$numpunct@_W@std@@2V0locale@2@A",
            "?id@?$numpunct@D@std@@2V0locale@2@A",
            "??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@",
            "?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ",
            "?clear@ios_base@std@@QEAAXH@Z",
            "?pubseekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z",
            "?swap@?$basic_istream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z",
            "_Mbrtowc",
            "?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
            "?fill@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAADD@Z",
            "?flags@ios_base@std@@QEAAHH@Z",
            "?precision@ios_base@std@@QEAA_J_J@Z",
            "?precision@ios_base@std@@QEBA_JXZ",
            "?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ",
            "?classic@locale@std@@SAAEBV12@XZ",
            "?always_noconv@codecvt_base@std@@QEBA_NXZ",
            "?in@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
            "?out@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
            "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
            "?_Getcat@?$codecvt@DDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
            "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z",
        ] {
            assert_eq!(
                classify_export(MSVCP140_DLL, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {sym}"
            );
            assert!(
                lookup_export(MSVCP140_DLL, sym).is_some(),
                "missing lookup for {sym}"
            );
        }
    }

    #[test]
    fn streambuf_and_istream_vbase_and_locale_layouts_match_msvc_x64() {
        let mut sb = [0xAAu8; 0x70];
        let mut istream = [0xBBu8; 0x80];
        let vbtable: [i32; 2] = [0, 0x10];
        unsafe {
            hle_streambuf_ctor(sb.as_mut_ptr().cast());
            let sb_base = sb.as_ptr() as usize;
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x18).cast::<usize>()),
                sb_base + 0x08
            );
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x20).cast::<usize>()),
                sb_base + 0x10
            );
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x38).cast::<usize>()),
                sb_base + 0x28
            );
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x40).cast::<usize>()),
                sb_base + 0x30
            );
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x50).cast::<usize>()),
                sb_base + 0x48
            );
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x58).cast::<usize>()),
                sb_base + 0x4C
            );
            assert_ne!(
                ptr::read_unaligned(sb.as_ptr().add(0x60).cast::<usize>()),
                0
            );

            ptr::write_unaligned(istream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            hle_istream_ctor(istream.as_mut_ptr().cast(), sb.as_mut_ptr().cast(), 0);
            // `basic_ios` sits at `istream + 0x10`; `_Mystate` at +0x10, `_Mystrbuf` at +0x48.
            let ios = istream.as_ptr().add(0x10);
            assert_eq!(ptr::read_unaligned(ios.add(0x10).cast::<i32>()), 0);
            assert_eq!(
                ptr::read_unaligned(ios.add(0x48).cast::<usize>()),
                sb.as_ptr() as usize
            );

            let mut loc = [0usize; 2];
            hle_streambuf_getloc(sb.as_ptr().cast(), &mut loc);
            assert_ne!(loc[0], 0);
            assert_eq!(loc[0], loc[1]);
        }
    }

    #[test]
    fn streambuf_put_methods_skip_custom_buffers_and_guard_bounds() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = ResetGuard;
        let mut custom_sb = [0u8; 0x68];
        let custom_ptr = custom_sb.as_mut_ptr().cast::<c_void>();
        unsafe {
            hle_streambuf_ctor(custom_ptr);
            assert_eq!(hle_streambuf_xsputn(custom_ptr, b"abc".as_ptr(), 3), 3);
            assert_eq!(hle_streambuf_sputn(custom_ptr, b"xyz".as_ptr(), 3), 3);
            assert_eq!(hle_streambuf_sputc(custom_ptr, b'Q'), i32::from(b'Q'));
            assert_eq!(hle_streambuf_sputn(ptr::null_mut(), ptr::null(), 10), 10);
            assert_eq!(
                hle_streambuf_xsputn(ptr::null_mut(), b"neg".as_ptr(), -5),
                0
            );
        }
    }

    #[test]
    fn entry692_msvcp140_locale_and_stream_exports_behave_safely() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = ResetGuard;
        unsafe {
            // _Locinfo::_Getcvt
            let mut cvt = [0xAAu8; CVTVEC_BYTES];
            let ret = hle_locinfo_getcvt(ptr::null(), &raw mut cvt);
            assert_eq!(ret, &raw mut cvt);
            assert_eq!(u32::from_le_bytes(cvt[0..4].try_into().unwrap()), 0);
            assert_eq!(u32::from_le_bytes(cvt[4..8].try_into().unwrap()), 1);
            assert_eq!(i32::from_le_bytes(cvt[8..12].try_into().unwrap()), 1);
            assert!(cvt[12..].iter().all(|&b| b == 0));

            // ios_base::clear
            let mut ios = [0u8; 0x60];
            hle_ios_base_clear(ios.as_mut_ptr(), IOS_FAILBIT | IOS_BADBIT | 0x100);
            assert_eq!(
                ptr::read_unaligned(ios.as_ptr().add(16).cast::<i32>()),
                IOS_FAILBIT | IOS_BADBIT
            );
            hle_ios_base_clear(ios.as_mut_ptr(), 0);
            assert_eq!(ptr::read_unaligned(ios.as_ptr().add(16).cast::<i32>()), 0);

            // basic_ostream vbtable
            let vb_ptr = lookup_export(
                MSVCP140_DLL,
                "??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@",
            )
            .unwrap() as *const i32;
            assert_eq!(ptr::read_unaligned(vb_ptr), 0);
            assert_eq!(ptr::read_unaligned(vb_ptr.add(1)), 0x10);

            // basic_streambuf::pubseekoff fallback (no guest vtable)
            let mut sb = [0u8; 0x68];
            hle_streambuf_ctor(sb.as_mut_ptr().cast());
            let mut fpos = [0i64; 3];
            hle_streambuf_pubseekoff(sb.as_mut_ptr().cast(), &raw mut fpos, 12, 0, 1);
            assert_eq!(fpos, [0, -1, 0]);

            // basic_istream::swap
            let vbtable: [i32; 2] = [0, 0x10];
            let (mut s1, mut s2) = ([0u8; 0x80], [0u8; 0x80]);
            ptr::write_unaligned(s1.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            ptr::write_unaligned(s2.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            hle_istream_ctor(s1.as_mut_ptr().cast(), 0x11111usize as *mut c_void, 0);
            hle_istream_ctor(s2.as_mut_ptr().cast(), 0x22222usize as *mut c_void, 0);
            ptr::write_unaligned(s1.as_mut_ptr().add(0x08).cast::<i64>(), 42);
            ptr::write_unaligned(s2.as_mut_ptr().add(0x08).cast::<i64>(), 99);
            hle_istream_swap(s1.as_mut_ptr().cast(), s2.as_mut_ptr().cast());
            assert_eq!(ptr::read_unaligned(s1.as_ptr().add(0x08).cast::<i64>()), 99);
            assert_eq!(ptr::read_unaligned(s2.as_ptr().add(0x08).cast::<i64>()), 42);
            assert_eq!(
                ptr::read_unaligned(s1.as_ptr().add(0x10 + 0x48).cast::<usize>()),
                0x22222
            );
            assert_eq!(
                ptr::read_unaligned(s2.as_ptr().add(0x10 + 0x48).cast::<usize>()),
                0x11111
            );

            // _Mbrtowc
            let mut wc = 0u16;
            let mut st = 0u64;
            assert_eq!(
                hle_msvcp_mbrtowc(&raw mut wc, b"K".as_ptr(), 1, &raw mut st, ptr::null()),
                1
            );
            assert_eq!(wc, u16::from(b'K'));
        }
    }

    #[test]
    fn entry695_msvcp140_streambuf_and_ios_exports_behave_safely() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = ResetGuard;
        unsafe {
            // basic_streambuf::_Gninc
            let mut buf = *b"XYZ";
            let mut sb = [0u8; 0x68];
            hle_streambuf_ctor(sb.as_mut_ptr().cast());
            assert!(hle_streambuf_gninc(sb.as_mut_ptr().cast()).is_null());
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x28).cast::<*mut u8>(),
                buf.as_mut_ptr(),
            );
            ptr::write_unaligned(sb.as_mut_ptr().add(0x48).cast::<i32>(), 3);
            let p0 = hle_streambuf_gninc(sb.as_mut_ptr().cast());
            assert_eq!(p0, buf.as_mut_ptr());
            assert_eq!(*p0, b'X');
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x28).cast::<*mut u8>()),
                buf.as_mut_ptr().add(1)
            );
            assert_eq!(ptr::read_unaligned(sb.as_ptr().add(0x48).cast::<i32>()), 2);
            let p1 = hle_streambuf_gninc(sb.as_mut_ptr().cast());
            assert_eq!(*p1, b'Y');
            assert_eq!(ptr::read_unaligned(sb.as_ptr().add(0x48).cast::<i32>()), 1);
            assert!(hle_streambuf_gninc(ptr::null_mut()).is_null());

            // basic_ios::fill, ios_base::flags, ios_base::precision (get/set)
            let mut ios = [0u8; 0x60];
            hle_ios_ctor(ios.as_mut_ptr().cast());
            assert_eq!(hle_ios_fill_set(ios.as_mut_ptr(), b'0'), b' ');
            assert_eq!(hle_ios_fill_set(ios.as_mut_ptr(), b'.'), b'0');
            assert_eq!(ios[0x58], b'.');
            assert_eq!(hle_ios_fill_set(ptr::null_mut(), b'x'), b' ');

            assert_eq!(hle_ios_base_flags_set(ios.as_mut_ptr(), 0x0010_0804), 0x201);
            assert_eq!(
                ptr::read_unaligned(ios.as_ptr().add(0x18).cast::<i32>()),
                0x0804
            );
            assert_eq!(hle_ios_base_flags_set(ptr::null_mut(), 1), 0);

            assert_eq!(hle_ios_base_precision_get(ios.as_ptr()), 6);
            assert_eq!(hle_ios_base_precision_set(ios.as_mut_ptr(), 12), 6);
            assert_eq!(hle_ios_base_precision_get(ios.as_ptr()), 12);
            assert_eq!(hle_ios_base_precision_get(ptr::null()), 0);
            assert_eq!(hle_ios_base_precision_set(ptr::null_mut(), 3), 0);

            // _Fiopen openmode mapping & null/invalid guards
            assert_eq!(msvc_openmode_to_c_mode(0x01), Some(&b"r\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x21), Some(&b"rb\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x02), Some(&b"w\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x32), Some(&b"wb\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x0A), Some(&b"a\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x2A), Some(&b"ab\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x03), Some(&b"r+\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x33), Some(&b"w+b\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x2B), Some(&b"a+b\0"[..]));
            assert_eq!(msvc_openmode_to_c_mode(0x00), None);
            assert!(hle_std_fiopen(ptr::null(), 0x22, 0).is_null());
            assert!(hle_std_fiopen(c"missing.spv".as_ptr().cast(), 0x00, 0).is_null());

            // Buffered streambuf xsputn/sputc writes into _Pnext/_Pcount and dispatches overflow
            let mut put_buf = [0u8; 8];
            let mut sb_buf = [0u8; 0x68];
            static TEST_OVF_CALLS: AtomicU32 = AtomicU32::new(0);
            static TEST_OVF_LAST: AtomicI32 = AtomicI32::new(-1);
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn test_overflow(_sb: *mut c_void, ch: i32) -> i32 {
                TEST_OVF_CALLS.fetch_add(1, Ordering::Relaxed);
                TEST_OVF_LAST.store(ch, Ordering::Relaxed);
                ch
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn test_overflow(_sb: *mut c_void, ch: i32) -> i32 {
                TEST_OVF_CALLS.fetch_add(1, Ordering::Relaxed);
                TEST_OVF_LAST.store(ch, Ordering::Relaxed);
                ch
            }
            let mut fake_vtbl = [0usize; 16];
            fake_vtbl[3] = test_overflow as *const () as usize;
            hle_streambuf_ctor(sb_buf.as_mut_ptr().cast());
            ptr::write_unaligned(
                sb_buf.as_mut_ptr().cast::<*const usize>(),
                fake_vtbl.as_ptr(),
            );
            ptr::write_unaligned(
                sb_buf.as_mut_ptr().add(0x30).cast::<*mut u8>(),
                put_buf.as_mut_ptr(),
            );
            ptr::write_unaligned(sb_buf.as_mut_ptr().add(0x4C).cast::<i32>(), 4);
            assert_eq!(
                hle_streambuf_sputc(sb_buf.as_mut_ptr().cast(), b'A'),
                i32::from(b'A')
            );
            assert_eq!(
                hle_streambuf_xsputn(sb_buf.as_mut_ptr().cast(), b"BCDE".as_ptr(), 4),
                4
            );
            assert_eq!(&put_buf[..4], b"ABCD");
            assert_eq!(TEST_OVF_CALLS.load(Ordering::Relaxed), 1);
            assert_eq!(TEST_OVF_LAST.load(Ordering::Relaxed), i32::from(b'E'));
        }
    }

    #[test]
    fn entry701_msvcp140_spirv_tools_exports_behave_correctly() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _g = ResetGuard;
        unsafe {
            // Verify lookup table contains all 11 Entry #701 symbols
            for sym in [
                "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_J@Z",
                "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_K@Z",
                "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAG@Z",
                "?_Gnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ",
                "?_Gndec@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
                "?_Pnavail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBA_JXZ",
                "?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ",
                "?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ",
                "?pbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z",
                "?setf@ios_base@std@@QEAAHH@Z",
                "?unget@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ",
            ] {
                assert!(lookup_export(MSVCP140_DLL, sym).is_some(), "missing {sym}");
            }

            // _W_Getdays / _W_Getmonths C-locale UTF-16LE strings
            let days = hle_locinfo_w_getdays(ptr::null());
            assert_eq!(*days, u16::from(b':'));
            assert_eq!(*days.add(LOCINFO_W_DAYS_ASCII.len() - 1), 0);
            let months = hle_locinfo_w_getmonths(ptr::null());
            assert_eq!(*months, u16::from(b':'));
            assert_eq!(*months.add(1), u16::from(b'J'));
            assert_eq!(*months.add(LOCINFO_W_MONTHS_ASCII.len() - 1), 0);

            // _Gnavail, _Gndec, _Pnavail, pbump
            let mut gbuf = *b"abcd";
            let mut pbuf = [0u8; 8];
            let mut sb = [0u8; 0x68];
            hle_streambuf_ctor(sb.as_mut_ptr().cast());
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x08).cast::<*mut u8>(),
                gbuf.as_mut_ptr(),
            );
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x28).cast::<*mut u8>(),
                gbuf.as_mut_ptr().add(2),
            );
            ptr::write_unaligned(sb.as_mut_ptr().add(0x48).cast::<i32>(), 2);
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x30).cast::<*mut u8>(),
                pbuf.as_mut_ptr(),
            );
            ptr::write_unaligned(sb.as_mut_ptr().add(0x4C).cast::<i32>(), 8);

            assert_eq!(hle_streambuf_gnavail(sb.as_ptr().cast()), 2);
            assert_eq!(hle_streambuf_pnavail(sb.as_ptr().cast()), 8);
            let prev = hle_streambuf_gndec(sb.as_mut_ptr().cast());
            assert_eq!(prev, gbuf.as_mut_ptr().add(1));
            assert_eq!(*prev, b'b');
            assert_eq!(hle_streambuf_gnavail(sb.as_ptr().cast()), 3);

            hle_streambuf_pbump(sb.as_mut_ptr().cast(), 3);
            assert_eq!(hle_streambuf_pnavail(sb.as_ptr().cast()), 5);
            assert_eq!(
                ptr::read_unaligned(sb.as_ptr().add(0x30).cast::<*mut u8>()),
                pbuf.as_mut_ptr().add(3)
            );
            assert_eq!(hle_streambuf_gnavail(ptr::null()), 0);
            assert_eq!(hle_streambuf_pnavail(ptr::null()), 0);
            assert!(hle_streambuf_gndec(ptr::null_mut()).is_null());

            // ios_base::setf(1-arg)
            let mut ios = [0u8; 0x60];
            hle_ios_ctor(ios.as_mut_ptr().cast());
            assert_eq!(hle_ios_base_setf_1(ios.as_mut_ptr(), 0x0010_0800), 0x201);
            assert_eq!(
                ptr::read_unaligned(ios.as_ptr().add(0x18).cast::<i32>()),
                0x0A01
            );
            assert_eq!(hle_ios_base_setf_1(ptr::null_mut(), 1), 0);

            // basic_istream operator>>(i64, u64, u16) + unget
            let mut in_bytes = *b"  -42 0x1A 65535";
            let mut rsb = [0u8; 0x68];
            hle_streambuf_ctor(rsb.as_mut_ptr().cast());
            ptr::write_unaligned(
                rsb.as_mut_ptr().add(0x08).cast::<*mut u8>(),
                in_bytes.as_mut_ptr(),
            );
            ptr::write_unaligned(
                rsb.as_mut_ptr().add(0x28).cast::<*mut u8>(),
                in_bytes.as_mut_ptr(),
            );
            ptr::write_unaligned(
                rsb.as_mut_ptr().add(0x48).cast::<i32>(),
                in_bytes.len() as i32,
            );
            let vbtable: [i32; 2] = [0, 0x10];
            let mut stream = [0u8; 0x80];
            ptr::write_unaligned(stream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            hle_istream_ctor(stream.as_mut_ptr().cast(), rsb.as_mut_ptr().cast(), 0);
            // Enable auto-base detection for 0x1A check on the second read
            let mut v_i64 = 0i64;
            hle_istream_ext_i64(stream.as_mut_ptr().cast(), &raw mut v_i64);
            assert_eq!(v_i64, -42);
            assert_eq!(
                ptr::read_unaligned(stream.as_ptr().add(0x10 + 0x10).cast::<i32>()),
                0
            );
            // unget pushes back the stopping space character
            hle_istream_unget(stream.as_mut_ptr().cast());
            assert_eq!(
                *ptr::read_unaligned(rsb.as_ptr().add(0x28).cast::<*mut u8>()),
                b'2'
            );
            // Advance past '2' and switch to hex for 0x1A
            let _ = streambuf_sbumpc(rsb.as_mut_ptr().cast());
            hle_ios_base_flags_set(stream.as_mut_ptr().add(0x10), IOS_SKIPWS | IOS_HEX);
            let mut v_u64 = 0u64;
            hle_istream_ext_u64(stream.as_mut_ptr().cast(), &raw mut v_u64);
            assert_eq!(v_u64, 0x1A);
            hle_ios_base_flags_set(stream.as_mut_ptr().add(0x10), IOS_SKIPWS | IOS_DEC);
            let mut v_u16 = 0u16;
            hle_istream_ext_u16(stream.as_mut_ptr().cast(), &raw mut v_u16);
            assert_eq!(v_u16, 65535);
            assert_eq!(
                ptr::read_unaligned(stream.as_ptr().add(0x10 + 0x10).cast::<i32>()) & IOS_EOFBIT,
                IOS_EOFBIT
            );

            // basic_istream operator>>(f64) and basic_ostream operator<<(u32, i64, f64)
            let mut fbytes = *b"  -3.5e1 1.25";
            let mut fsb = [0u8; 0x68];
            hle_streambuf_ctor(fsb.as_mut_ptr().cast());
            ptr::write_unaligned(
                fsb.as_mut_ptr().add(0x08).cast::<*mut u8>(),
                fbytes.as_mut_ptr(),
            );
            ptr::write_unaligned(
                fsb.as_mut_ptr().add(0x28).cast::<*mut u8>(),
                fbytes.as_mut_ptr(),
            );
            ptr::write_unaligned(
                fsb.as_mut_ptr().add(0x48).cast::<i32>(),
                fbytes.len() as i32,
            );
            let mut fstream = [0u8; 0x80];
            ptr::write_unaligned(fstream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            hle_istream_ctor(fstream.as_mut_ptr().cast(), fsb.as_mut_ptr().cast(), 0);
            let mut v_f64 = 0.0f64;
            hle_istream_ext_f64(fstream.as_mut_ptr().cast(), &raw mut v_f64);
            assert!((v_f64 - (-35.0)).abs() < 1e-9);
            hle_istream_ext_f64(fstream.as_mut_ptr().cast(), &raw mut v_f64);
            assert!((v_f64 - 1.25).abs() < 1e-9);

            let mut obuf = [0u8; 64];
            let mut osb = [0u8; 0x68];
            let mut fake_vtbl = [0usize; 16];
            fake_vtbl[3] = hle_streambuf_dtor as *const () as usize;
            hle_streambuf_ctor(osb.as_mut_ptr().cast());
            ptr::write_unaligned(osb.as_mut_ptr().cast::<*const usize>(), fake_vtbl.as_ptr());
            ptr::write_unaligned(
                osb.as_mut_ptr().add(0x30).cast::<*mut u8>(),
                obuf.as_mut_ptr(),
            );
            ptr::write_unaligned(osb.as_mut_ptr().add(0x4C).cast::<i32>(), obuf.len() as i32);
            let mut ostream = [0u8; 0x80];
            ptr::write_unaligned(ostream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            hle_ostream_ctor(ostream.as_mut_ptr().cast(), osb.as_mut_ptr().cast(), 0, 0);
            hle_ostream_ins_u32(ostream.as_mut_ptr().cast(), 29);
            ostream_insert_bytes(ostream.as_mut_ptr().cast(), b":");
            ostream_insert_i64(ostream.as_mut_ptr().cast(), -7);
            ostream_insert_bytes(ostream.as_mut_ptr().cast(), b":");
            ostream_insert_f64(ostream.as_mut_ptr().cast(), 2.5);
            let written =
                obuf.len() - ptr::read_unaligned(osb.as_ptr().add(0x4C).cast::<i32>()) as usize;
            assert_eq!(&obuf[..written], b"29:-7:2.5");

            // Most-derived construction (`init_vbtable = 1`) must populate the vbtable pointer.
            let mut standalone = [0u8; 0x80];
            hle_ostream_ctor(
                standalone.as_mut_ptr().cast(),
                osb.as_mut_ptr().cast(),
                0,
                1,
            );
            let installed = ptr::read_unaligned(standalone.as_ptr().cast::<*const i32>());
            assert_eq!(installed, OSTREAM_VBTABLE.as_ptr());
            assert_eq!(ptr::read_unaligned(installed.add(1)), 0x10);
            assert_eq!(
                ptr::read_unaligned(standalone.as_ptr().add(0x10 + 0x48).cast::<*mut c_void>()),
                osb.as_mut_ptr().cast::<c_void>()
            );
        }
    }
}
