//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch6`) closing
//! `VCOMP140.DLL` (OpenMP runtime), `GDI32.dll`, `gdiplus.dll`, `ADVAPI32.dll`,
//! `USER32.dll`, and `urlmon.dll` gaps surfaced by official prebuilt
//! ImageMagick (`magick.exe` 7.1.2-38).
//!
//! Built from public Microsoft Win32 SDK / GDI+ / OpenMP ABI contracts with
//! zero external crates and zero host network or registry escapes.

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const ADVAPI32_DLL: &str = "advapi32.dll";
const GDI32_DLL: &str = "gdi32.dll";
const GDIPLUS_DLL: &str = "gdiplus.dll";
const URLMON_DLL: &str = "urlmon.dll";
const USER32_DLL: &str = "user32.dll";
const VCOMP140_DLL: &str = "vcomp140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const ERROR_FILE_NOT_FOUND: u32 = 2;

const GM_COMPATIBLE: i32 = 1;
const GM_ADVANCED: i32 = 2;
const MWT_IDENTITY: u32 = 1;
const MWT_LEFTMULTIPLY: u32 = 2;
const MWT_RIGHTMULTIPLY: u32 = 3;
const SIMPLEREGION: i32 = 2;
const GDI_ERROR: u32 = u32::MAX;

const GP_OK: i32 = 0;
const GP_GENERIC_ERROR: i32 = 1;
const GP_INVALID_PARAMETER: i32 = 2;

const INET_E_DOWNLOAD_FAILURE: i32 = 0x800C_0008u32 as i32;

const DISPLAY_DEVICE_A_BYTES: usize = 424;
const DISPLAY_DEVICE_ACTIVE: u32 = 0x0000_0001;
const DISPLAY_DEVICE_ATTACHED_TO_DESKTOP: u32 = 0x0000_0001;
const DISPLAY_DEVICE_PRIMARY_DEVICE: u32 = 0x0000_0004;
const DISPLAY_DEVICE_ATTACHED: u32 = 0x0000_0002;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb6_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch6`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb6_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch6`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb6_fn_ptr {
    (fn($($ty:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "win64" fn($($ty),*) -> $ret
    };
    (fn($($ty:ty),* $(,)?)) => {
        unsafe extern "win64" fn($($ty),*)
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb6_fn_ptr {
    (fn($($ty:ty),* $(,)?) -> $ret:ty) => {
        unsafe extern "system" fn($($ty),*) -> $ret
    };
    (fn($($ty:ty),* $(,)?)) => {
        unsafe extern "system" fn($($ty),*)
    };
}

fn is_valid_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn write_ascii_fixed(dst: *mut u8, cap: usize, s: &str) {
    if !is_valid_mut_ptr(dst) || cap == 0 {
        return;
    }
    ptr::write_bytes(dst, 0, cap);
    let bytes = s.as_bytes();
    let n = bytes.len().min(cap.saturating_sub(1));
    ptr::copy_nonoverlapping(bytes.as_ptr(), dst, n);
}

// =========================================================================
// Shared state for VCOMP140, GDI32 transforms/regions, ADVAPI32 event logs
// =========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xform {
    pub e_m11: f32,
    pub e_m12: f32,
    pub e_m21: f32,
    pub e_m22: f32,
    pub e_dx: f32,
    pub e_dy: f32,
}

impl Xform {
    const fn identity() -> Self {
        Self {
            e_m11: 1.0,
            e_m12: 0.0,
            e_m21: 0.0,
            e_m22: 1.0,
            e_dx: 0.0,
            e_dy: 0.0,
        }
    }

    fn mul(a: Self, b: Self) -> Self {
        Self {
            e_m11: a.e_m11 * b.e_m11 + a.e_m12 * b.e_m21,
            e_m12: a.e_m11 * b.e_m12 + a.e_m12 * b.e_m22,
            e_m21: a.e_m21 * b.e_m11 + a.e_m22 * b.e_m21,
            e_m22: a.e_m21 * b.e_m12 + a.e_m22 * b.e_m22,
            e_dx: a.e_dx * b.e_m11 + a.e_dy * b.e_m21 + b.e_dx,
            e_dy: a.e_dx * b.e_m12 + a.e_dy * b.e_m22 + b.e_dy,
        }
    }
}

#[derive(Default)]
struct GdiDcState {
    graphics_modes: BTreeMap<usize, i32>,
    world_transforms: BTreeMap<usize, Xform>,
    clip_boxes: BTreeMap<usize, [i32; 4]>,
    regions: BTreeSet<usize>,
}

static GDI_DC_STATE: OnceLock<Mutex<GdiDcState>> = OnceLock::new();
static NEXT_RGN_HANDLE: AtomicUsize = AtomicUsize::new(0x5247_0001);
static EVENT_LOGS_A: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
static NEXT_EVLOG_HANDLE: AtomicUsize = AtomicUsize::new(0x4556_A001);

fn gdi_state() -> &'static Mutex<GdiDcState> {
    GDI_DC_STATE.get_or_init(|| Mutex::new(GdiDcState::default()))
}

fn event_logs_a() -> &'static Mutex<BTreeSet<usize>> {
    EVENT_LOGS_A.get_or_init(|| Mutex::new(BTreeSet::new()))
}

// =========================================================================
// OpenMP (VCOMP140.DLL) single-threaded runtime
// =========================================================================

static OMP_NESTED: AtomicI32 = AtomicI32::new(0);
static OMP_REQUESTED_THREADS: AtomicI32 = AtomicI32::new(1);
static OMP_CRITSECTS: OnceLock<Mutex<BTreeMap<usize, Arc<Mutex<()>>>>> = OnceLock::new();
static OMP_LOCK_ID: AtomicUsize = AtomicUsize::new(0x4F4D_5001);
static OMP_LOCKS: OnceLock<Mutex<BTreeMap<usize, Arc<Mutex<()>>>>> = OnceLock::new();

fn omp_critsects() -> &'static Mutex<BTreeMap<usize, Arc<Mutex<()>>>> {
    OMP_CRITSECTS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn omp_locks() -> &'static Mutex<BTreeMap<usize, Arc<Mutex<()>>>> {
    OMP_LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[derive(Clone, Copy)]
struct DynLoopState32 {
    active: bool,
    begin: u32,
    end: u32,
}

#[derive(Clone, Copy)]
struct DynLoopState64 {
    active: bool,
    begin: i64,
    end: i64,
}

thread_local! {
    static DYN_LOOP_32: Cell<DynLoopState32> = const {
        Cell::new(DynLoopState32 {
            active: false,
            begin: 0,
            end: 0,
        })
    };
    static DYN_LOOP_64: Cell<DynLoopState64> = const {
        Cell::new(DynLoopState64 {
            active: false,
            begin: 0,
            end: 0,
        })
    };
}

hcb6_abi_fn!(pub hle_omp_get_max_threads() -> i32 {
    1
});

hcb6_abi_fn!(pub hle_omp_get_thread_num() -> i32 {
    0
});

hcb6_abi_fn!(pub hle_vcomp_set_num_threads(num_threads: i32) -> () {
    let n = num_threads.max(1);
    OMP_REQUESTED_THREADS.store(n, Ordering::Relaxed);
});

hcb6_abi_fn!(pub hle_omp_set_nested(nested: i32) -> () {
    OMP_NESTED.store(if nested != 0 { 1 } else { 0 }, Ordering::Relaxed);
});

hcb6_abi_fn!(pub hle_omp_init_lock(lock: *mut usize) -> () {
    if !is_valid_mut_ptr(lock) {
        return;
    }
    let id = OMP_LOCK_ID.fetch_add(1, Ordering::Relaxed);
    omp_locks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id, Arc::new(Mutex::new(())));
    ptr::write_unaligned(lock, id);
});

hcb6_abi_fn!(pub hle_omp_destroy_lock(lock: *mut usize) -> () {
    if !is_valid_mut_ptr(lock) {
        return;
    }
    let id = ptr::read_unaligned(lock);
    omp_locks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&id);
    ptr::write_unaligned(lock, 0);
});

hcb6_abi_fn!(pub hle_omp_set_lock(lock: *mut usize) -> () {
    if !is_valid_ptr(lock) {
        return;
    }
    let _id = ptr::read_unaligned(lock);
    // Single-threaded OpenMP team: lock acquisition succeeds immediately.
});

hcb6_abi_fn!(pub hle_omp_unset_lock(lock: *mut usize) -> () {
    if !is_valid_ptr(lock) {
        return;
    }
    let _id = ptr::read_unaligned(lock);
});

hcb6_abi_fn!(pub hle_vcomp_enter_critsect(cs_ptr: *mut *mut c_void) -> () {
    if !is_valid_ptr(cs_ptr) {
        return;
    }
    let key = cs_ptr as usize;
    let mut map = omp_critsects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.entry(key).or_insert_with(|| Arc::new(Mutex::new(())));
});

hcb6_abi_fn!(pub hle_vcomp_leave_critsect(cs_ptr: *mut *mut c_void) -> () {
    let _ = cs_ptr;
});

hcb6_abi_fn!(pub hle_vcomp_barrier() -> () {});

hcb6_abi_fn!(pub hle_vcomp_for_static_end() -> () {});

hcb6_abi_fn!(pub hle_vcomp_atomic_add_i4(dest: *mut i32, val: i32) -> () {
    if !is_valid_mut_ptr(dest) {
        return;
    }
    let atom = &*(dest.cast::<AtomicI32>());
    atom.fetch_add(val, Ordering::SeqCst);
});

hcb6_abi_fn!(pub hle_vcomp_atomic_add_i8(dest: *mut i64, val: i64) -> () {
    if !is_valid_mut_ptr(dest) {
        return;
    }
    let atom = &*(dest.cast::<AtomicI64>());
    atom.fetch_add(val, Ordering::SeqCst);
});

hcb6_abi_fn!(pub hle_vcomp_reduction_r8(op: u32, dest: *mut f64, val: f64) -> () {
    if !is_valid_mut_ptr(dest) {
        return;
    }
    let atom = &*(dest.cast::<AtomicU64>());
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let cur_f = f64::from_bits(cur);
        // MSVC OpenMP reduction flags: 0x48 = addition (0x40 + 8-byte double).
        let next_f = match op & 0xFF {
            0x2A | 0x50 | 0x58 => cur_f * val,
            0x2D | 0x60 | 0x68 => cur_f - val,
            _ => cur_f + val,
        };
        let next = next_f.to_bits();
        match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
});

hcb6_abi_fn!(pub hle_vcomp_for_static_simple_init(
    first: u32,
    last: u32,
    _step: i32,
    _increment: i32,
    p_begin: *mut u32,
    p_end: *mut u32,
) -> () {
    if is_valid_mut_ptr(p_begin) {
        ptr::write_unaligned(p_begin, first);
    }
    if is_valid_mut_ptr(p_end) {
        ptr::write_unaligned(p_end, last);
    }
});

hcb6_abi_fn!(pub hle_vcomp_for_static_simple_init_i8(
    first: i64,
    last: i64,
    _step: i64,
    _increment: i32,
    p_begin: *mut i64,
    p_end: *mut i64,
) -> () {
    if is_valid_mut_ptr(p_begin) {
        ptr::write_unaligned(p_begin, first);
    }
    if is_valid_mut_ptr(p_end) {
        ptr::write_unaligned(p_end, last);
    }
});

hcb6_abi_fn!(pub hle_vcomp_for_static_init_i8(
    first: i64,
    last: i64,
    step: i64,
    _chunk: i64,
    p_loops: *mut i64,
    p_begin_opt: *mut i64,
    p_iter_start: *mut i64,
    p_iter_step: *mut i64,
    p_last_flag: *mut i64,
) -> () {
    let iters = if step > 0 && last >= first {
        (last - first) / step + 1
    } else if step < 0 && first >= last {
        (first - last) / (-step) + 1
    } else {
        0
    };
    if is_valid_mut_ptr(p_loops) {
        ptr::write_unaligned(p_loops, iters);
    }
    if is_valid_mut_ptr(p_begin_opt) {
        ptr::write_unaligned(p_begin_opt, first);
    }
    if is_valid_mut_ptr(p_iter_start) {
        ptr::write_unaligned(p_iter_start, first);
    }
    if is_valid_mut_ptr(p_iter_step) {
        ptr::write_unaligned(p_iter_step, step);
    }
    if is_valid_mut_ptr(p_last_flag) {
        ptr::write_unaligned(p_last_flag, if iters > 0 { 1 } else { 0 });
    }
});

hcb6_abi_fn!(pub hle_vcomp_for_dynamic_init(
    _flags: u32,
    first: u32,
    last: u32,
    step: i32,
    _chunk: i32,
) -> () {
    let valid = if step > 0 {
        (first as i32) <= (last as i32)
    } else if step < 0 {
        (first as i32) >= (last as i32)
    } else {
        false
    };
    DYN_LOOP_32.set(DynLoopState32 {
        active: valid,
        begin: first,
        end: last,
    });
});

hcb6_abi_fn!(pub hle_vcomp_for_dynamic_next(
    p_begin: *mut u32,
    p_end: *mut u32,
) -> i32 {
    let st = DYN_LOOP_32.get();
    if !st.active {
        return 0;
    }
    DYN_LOOP_32.set(DynLoopState32 {
        active: false,
        begin: 0,
        end: 0,
    });
    if is_valid_mut_ptr(p_begin) {
        ptr::write_unaligned(p_begin, st.begin);
    }
    if is_valid_mut_ptr(p_end) {
        ptr::write_unaligned(p_end, st.end);
    }
    1
});

hcb6_abi_fn!(pub hle_vcomp_for_dynamic_init_i8(
    _flags: u32,
    first: i64,
    last: i64,
    step: i64,
    _chunk: i64,
) -> () {
    let valid = if step > 0 {
        first <= last
    } else if step < 0 {
        first >= last
    } else {
        false
    };
    DYN_LOOP_64.set(DynLoopState64 {
        active: valid,
        begin: first,
        end: last,
    });
});

hcb6_abi_fn!(pub hle_vcomp_for_dynamic_next_i8(
    p_begin: *mut i64,
    p_end: *mut i64,
) -> i32 {
    let st = DYN_LOOP_64.get();
    if !st.active {
        return 0;
    }
    DYN_LOOP_64.set(DynLoopState64 {
        active: false,
        begin: 0,
        end: 0,
    });
    if is_valid_mut_ptr(p_begin) {
        ptr::write_unaligned(p_begin, st.begin);
    }
    if is_valid_mut_ptr(p_end) {
        ptr::write_unaligned(p_end, st.end);
    }
    1
});

// MSVC x64 `_vcomp_fork(BOOL ifval, int nargs, void *fn, arg0..arg31)`.
// Dispatches the outlined parallel region directly on the calling thread (`tid=0`, `nthreads=1`).
// DirectXTex `texconv.exe` BC3/BC7 encoders pass 18+ arguments, so we forward up to 32.
macro_rules! vcomp_fork_arm {
    ($fn_ptr:expr; $($arg:expr),* $(; $($ty:ty),*)?) => {{
        let f: hcb6_fn_ptr!(fn($($($ty),*)?)) = std::mem::transmute($fn_ptr);
        f($($arg),*);
    }};
}

hcb6_abi_fn!(pub hle_vcomp_fork(
    _ifval: i32,
    nargs: i32,
    fn_ptr: usize,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
    a16: u64,
    a17: u64,
    a18: u64,
    a19: u64,
    a20: u64,
    a21: u64,
    a22: u64,
    a23: u64,
    a24: u64,
    a25: u64,
    a26: u64,
    a27: u64,
    a28: u64,
    a29: u64,
    a30: u64,
    a31: u64,
) -> () {
    if fn_ptr < MIN_VALID_GUEST_PTR || nargs < 0 {
        return;
    }
    match nargs {
        0 => vcomp_fork_arm!(fn_ptr; ;),
        1 => vcomp_fork_arm!(fn_ptr; a0; u64),
        2 => vcomp_fork_arm!(fn_ptr; a0, a1; u64, u64),
        3 => vcomp_fork_arm!(fn_ptr; a0, a1, a2; u64, u64, u64),
        4 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3; u64, u64, u64, u64),
        5 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4; u64, u64, u64, u64, u64),
        6 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5; u64, u64, u64, u64, u64, u64),
        7 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6; u64, u64, u64, u64, u64, u64, u64),
        8 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7; u64, u64, u64, u64, u64, u64, u64, u64),
        9 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8; u64, u64, u64, u64, u64, u64, u64, u64, u64),
        10 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        11 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        12 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        13 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        14 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        15 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        16 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        17 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        18 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        19 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        20 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        21 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        22 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        23 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        24 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        25 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        26 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        27 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        28 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        29 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        30 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        31 => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
        _ => vcomp_fork_arm!(fn_ptr; a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31; u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
    }
});

// =========================================================================
// ADVAPI32.dll (event log ANSI + RegLoadMUIStringW)
// =========================================================================

hcb6_abi_fn!(pub hle_register_event_source_a(
    _unc_server: *const u8,
    source_name: *const u8,
) -> *mut c_void {
    if !is_valid_ptr(source_name) {
        return ptr::null_mut();
    }
    let h = NEXT_EVLOG_HANDLE.fetch_add(1, Ordering::Relaxed);
    event_logs_a()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    h as *mut c_void
});

hcb6_abi_fn!(pub hle_report_event_a(
    h_event_log: *mut c_void,
    _event_type: u16,
    _category: u16,
    _event_id: u32,
    _user_sid: *const c_void,
    _num_strings: u16,
    _data_size: u32,
    _strings: *const *const u8,
    _raw_data: *const c_void,
) -> i32 {
    if h_event_log.is_null() {
        return 0;
    }
    1
});

hcb6_abi_fn!(pub hle_reg_load_mui_string_w(
    _hkey: usize,
    _value: *const u16,
    out_buf: *mut u16,
    out_buf_bytes: u32,
    cb_data: *mut u32,
    _flags: u32,
    _dir: *const u16,
) -> u32 {
    if is_valid_mut_ptr(cb_data) {
        ptr::write_unaligned(cb_data, 0);
    }
    if is_valid_mut_ptr(out_buf) && out_buf_bytes >= 2 {
        ptr::write_unaligned(out_buf, 0);
    }
    ERROR_FILE_NOT_FOUND
});

// =========================================================================
// USER32.dll (EnumDisplayDevicesA)
// =========================================================================

hcb6_abi_fn!(pub hle_enum_display_devices_a(
    lp_device: *const u8,
    i_dev_num: u32,
    lp_display_device: *mut u8,
    _dw_flags: u32,
) -> i32 {
    if !is_valid_mut_ptr(lp_display_device) {
        return 0;
    }
    let cb = ptr::read_unaligned(lp_display_device.cast::<u32>()) as usize;
    if cb < DISPLAY_DEVICE_A_BYTES {
        return 0;
    }
    if i_dev_num != 0 {
        return 0;
    }
    let filter = if is_valid_ptr(lp_device) {
        super::read_cstr_bounded(lp_device, 64)
    } else {
        None
    };
    let (name, desc, flags, dev_id, dev_key) = match filter {
        None => (
            "\\\\.\\DISPLAY1",
            "AnotherLayer Virtual Display",
            DISPLAY_DEVICE_ATTACHED_TO_DESKTOP | DISPLAY_DEVICE_PRIMARY_DEVICE,
            "PCI\\VEN_1414&DEV_0001",
            "\\Registry\\Machine\\System\\CurrentControlSet\\Control\\Video\\{00000000-0000-0000-0000-000000000000}\\0000",
        ),
        Some(ref s) if s.eq_ignore_ascii_case("\\\\.\\DISPLAY1") => (
            "\\\\.\\DISPLAY1\\Monitor0",
            "Generic PnP Monitor",
            DISPLAY_DEVICE_ACTIVE | DISPLAY_DEVICE_ATTACHED,
            "MONITOR\\Default_Monitor\\{4d36e96e-e325-11ce-bfc1-08002be10318}\\0000",
            "\\Registry\\Machine\\System\\CurrentControlSet\\Control\\Class\\{4d36e96e-e325-11ce-bfc1-08002be10318}\\0000",
        ),
        Some(_) => {
            return 0;
        }
    };
    // DISPLAY_DEVICEA layout: cb(0..4), DeviceName(4..36), DeviceString(36..164),
    // StateFlags(164..168), DeviceID(168..296), DeviceKey(296..424).
    write_ascii_fixed(lp_display_device.add(4), 32, name);
    write_ascii_fixed(lp_display_device.add(36), 128, desc);
    ptr::write_unaligned(lp_display_device.add(164).cast::<u32>(), flags);
    write_ascii_fixed(lp_display_device.add(168), 128, dev_id);
    write_ascii_fixed(lp_display_device.add(296), 128, dev_key);
    1
});

// =========================================================================
// urlmon.dll (sandboxed no-network policy)
// =========================================================================

hcb6_abi_fn!(pub hle_url_download_to_file_a(
    _caller: *mut c_void,
    _url: *const u8,
    _file_name: *const u8,
    _reserved: u32,
    _callback: *mut c_void,
) -> i32 {
    INET_E_DOWNLOAD_FAILURE
});

// =========================================================================
// gdiplus.dll (resolution, LoadImageFromFileICM, LockBits/UnlockBits)
// =========================================================================

hcb6_abi_fn!(pub hle_gdip_get_image_horizontal_resolution(
    image: *mut c_void,
    resolution: *mut f32,
) -> i32 {
    if !is_valid_ptr(image) || !is_valid_mut_ptr(resolution) {
        return GP_INVALID_PARAMETER;
    }
    ptr::write_unaligned(resolution, 96.0);
    GP_OK
});

hcb6_abi_fn!(pub hle_gdip_get_image_vertical_resolution(
    image: *mut c_void,
    resolution: *mut f32,
) -> i32 {
    if !is_valid_ptr(image) || !is_valid_mut_ptr(resolution) {
        return GP_INVALID_PARAMETER;
    }
    ptr::write_unaligned(resolution, 96.0);
    GP_OK
});

hcb6_abi_fn!(pub hle_gdip_load_image_from_file_icm(
    filename: *const u16,
    image: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(image) {
        return GP_INVALID_PARAMETER;
    }
    *image = ptr::null_mut();
    if let Some(addr) = super::gdiplus_vec::lookup_export(GDIPLUS_DLL, "GdipLoadImageFromFile") {
        let f: hcb6_fn_ptr!(fn(*const u16, *mut *mut c_void) -> i32) =
            std::mem::transmute(addr as usize);
        return f(filename, image);
    }
    GP_GENERIC_ERROR
});

hcb6_abi_fn!(pub hle_gdip_bitmap_lock_bits(
    bitmap: *mut c_void,
    _rect: *const c_void,
    _flags: u32,
    _format: i32,
    locked_bitmap_data: *mut c_void,
) -> i32 {
    if !is_valid_ptr(bitmap) || !is_valid_mut_ptr(locked_bitmap_data) {
        return GP_INVALID_PARAMETER;
    }
    GP_GENERIC_ERROR
});

hcb6_abi_fn!(pub hle_gdip_bitmap_unlock_bits(
    bitmap: *mut c_void,
    locked_bitmap_data: *mut c_void,
) -> i32 {
    if !is_valid_ptr(bitmap) || !is_valid_ptr(locked_bitmap_data) {
        return GP_INVALID_PARAMETER;
    }
    GP_OK
});

// =========================================================================
// GDI32.dll (CreateDCA, transforms, clipping, regions, glyph metrics)
// =========================================================================

hcb6_abi_fn!(pub hle_create_dc_a(
    _driver: *const u8,
    _device: *const u8,
    _port: *const u8,
    _dm: *const c_void,
) -> *mut c_void {
    if let Some(addr) = super::lookup_win64_os_export(GDI32_DLL, "CreateCompatibleDC") {
        let f: hcb6_fn_ptr!(fn(*mut c_void) -> *mut c_void) = std::mem::transmute(addr as usize);
        return f(ptr::null_mut());
    }
    ptr::null_mut()
});

hcb6_abi_fn!(pub hle_get_graphics_mode(hdc: *mut c_void) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    let st = gdi_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *st.graphics_modes.get(&(hdc as usize)).unwrap_or(&GM_COMPATIBLE)
});

hcb6_abi_fn!(pub hle_set_graphics_mode(hdc: *mut c_void, mode: i32) -> i32 {
    if hdc.is_null() || (mode != GM_COMPATIBLE && mode != GM_ADVANCED) {
        return 0;
    }
    let mut st = gdi_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.graphics_modes
        .insert(hdc as usize, mode)
        .unwrap_or(GM_COMPATIBLE)
});

hcb6_abi_fn!(pub hle_get_world_transform(hdc: *mut c_void, xform: *mut Xform) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(xform) {
        return 0;
    }
    let st = gdi_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let xf = st
        .world_transforms
        .get(&(hdc as usize))
        .copied()
        .unwrap_or_else(Xform::identity);
    ptr::write_unaligned(xform, xf);
    1
});

hcb6_abi_fn!(pub hle_set_world_transform(hdc: *mut c_void, xform: *const Xform) -> i32 {
    if hdc.is_null() || !is_valid_ptr(xform) {
        return 0;
    }
    let xf = ptr::read_unaligned(xform);
    let det = xf.e_m11 * xf.e_m22 - xf.e_m12 * xf.e_m21;
    if det.abs() < f32::EPSILON {
        return 0;
    }
    let mut st = gdi_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.world_transforms.insert(hdc as usize, xf);
    1
});

hcb6_abi_fn!(pub hle_modify_world_transform(
    hdc: *mut c_void,
    xform: *const Xform,
    mode: u32,
) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    let mut st = gdi_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cur = st
        .world_transforms
        .get(&(hdc as usize))
        .copied()
        .unwrap_or_else(Xform::identity);
    let next = match mode {
        MWT_IDENTITY => Xform::identity(),
        MWT_LEFTMULTIPLY => {
            if !is_valid_ptr(xform) {
                return 0;
            }
            Xform::mul(ptr::read_unaligned(xform), cur)
        }
        MWT_RIGHTMULTIPLY => {
            if !is_valid_ptr(xform) {
                return 0;
            }
            Xform::mul(cur, ptr::read_unaligned(xform))
        }
        _ => return 0,
    };
    st.world_transforms.insert(hdc as usize, next);
    1
});

hcb6_abi_fn!(pub hle_get_clip_box(hdc: *mut c_void, rect: *mut [i32; 4]) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(rect) {
        return 0;
    }
    let st = gdi_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let r = st
        .clip_boxes
        .get(&(hdc as usize))
        .copied()
        .unwrap_or([0, 0, 1920, 1080]);
    ptr::write_unaligned(rect, r);
    SIMPLEREGION
});

hcb6_abi_fn!(pub hle_ext_select_clip_rgn(
    hdc: *mut c_void,
    _hrgn: *mut c_void,
    _mode: i32,
) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    SIMPLEREGION
});

hcb6_abi_fn!(pub hle_ext_create_region(
    _xform: *const c_void,
    _count: u32,
    _rgn_data: *const c_void,
) -> *mut c_void {
    let h = NEXT_RGN_HANDLE.fetch_add(1, Ordering::Relaxed);
    gdi_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .regions
        .insert(h);
    h as *mut c_void
});

hcb6_abi_fn!(pub hle_get_font_unicode_ranges(
    hdc: *mut c_void,
    glyph_set: *mut u8,
) -> u32 {
    if hdc.is_null() {
        return 0;
    }
    // GLYPHSET header (16 bytes) + 1 WCRANGE (4 bytes) = 20 bytes covering 0x0020..=0x007E.
    const NEEDED: u32 = 20;
    if !is_valid_mut_ptr(glyph_set) {
        return NEEDED;
    }
    let cb = ptr::read_unaligned(glyph_set.cast::<u32>());
    if cb < NEEDED {
        return 0;
    }
    ptr::write_bytes(glyph_set, 0, NEEDED as usize);
    ptr::write_unaligned(glyph_set.cast::<u32>(), NEEDED);
    ptr::write_unaligned(glyph_set.add(4).cast::<u32>(), 0); // flAccel
    ptr::write_unaligned(glyph_set.add(8).cast::<u32>(), 95); // cGlyphsSupported
    ptr::write_unaligned(glyph_set.add(12).cast::<u32>(), 1); // cRanges
    ptr::write_unaligned(glyph_set.add(16).cast::<u16>(), 0x0020); // wcLow
    ptr::write_unaligned(glyph_set.add(18).cast::<u16>(), 95); // cGlyphs
    NEEDED
});

hcb6_abi_fn!(pub hle_get_glyph_indices_w(
    hdc: *mut c_void,
    text: *const u16,
    count: i32,
    glyph_indices: *mut u16,
    _flags: u32,
) -> u32 {
    if hdc.is_null() || !is_valid_ptr(text) || !is_valid_mut_ptr(glyph_indices) || count < 0 {
        return GDI_ERROR;
    }
    for i in 0..(count as usize) {
        let ch = ptr::read_unaligned(text.add(i));
        let idx = if (0x20..=0x7E).contains(&ch) {
            ch.saturating_sub(0x1D)
        } else {
            0x0001
        };
        ptr::write_unaligned(glyph_indices.add(i), idx);
    }
    count as u32
});

hcb6_abi_fn!(pub hle_get_glyph_outline_a(
    _hdc: *mut c_void,
    _ch: u32,
    _format: u32,
    _gm: *mut c_void,
    _cb_buf: u32,
    _buf: *mut c_void,
    _mat: *const c_void,
) -> u32 {
    GDI_ERROR
});

hcb6_abi_fn!(pub hle_get_glyph_outline_w(
    _hdc: *mut c_void,
    _ch: u32,
    _format: u32,
    _gm: *mut c_void,
    _cb_buf: u32,
    _buf: *mut c_void,
    _mat: *const c_void,
) -> u32 {
    GDI_ERROR
});

// =========================================================================
// Export classification & lookup
// =========================================================================

pub fn classify_export(dll: &str, sym: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(dll);
    lookup_export(&canonical, sym).map(|_| ImportResolution::HleImplemented)
}

pub fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let canonical = canonical_module_name(dll);
    let addr = match (canonical.as_str(), sym) {
        (ADVAPI32_DLL, "RegisterEventSourceA") => hle_register_event_source_a as *const () as usize,
        (ADVAPI32_DLL, "ReportEventA") => hle_report_event_a as *const () as usize,
        (ADVAPI32_DLL, "RegLoadMUIStringW") => hle_reg_load_mui_string_w as *const () as usize,
        (USER32_DLL, "EnumDisplayDevicesA") => hle_enum_display_devices_a as *const () as usize,
        (URLMON_DLL, "URLDownloadToFileA") => hle_url_download_to_file_a as *const () as usize,
        (GDIPLUS_DLL, "GdipGetImageHorizontalResolution") => {
            hle_gdip_get_image_horizontal_resolution as *const () as usize
        }
        (GDIPLUS_DLL, "GdipGetImageVerticalResolution") => {
            hle_gdip_get_image_vertical_resolution as *const () as usize
        }
        (GDIPLUS_DLL, "GdipLoadImageFromFileICM") => {
            hle_gdip_load_image_from_file_icm as *const () as usize
        }
        (GDIPLUS_DLL, "GdipBitmapLockBits") => hle_gdip_bitmap_lock_bits as *const () as usize,
        (GDIPLUS_DLL, "GdipBitmapUnlockBits") => hle_gdip_bitmap_unlock_bits as *const () as usize,
        (GDI32_DLL, "CreateDCA") => hle_create_dc_a as *const () as usize,
        (GDI32_DLL, "GetGraphicsMode") => hle_get_graphics_mode as *const () as usize,
        (GDI32_DLL, "SetGraphicsMode") => hle_set_graphics_mode as *const () as usize,
        (GDI32_DLL, "GetWorldTransform") => hle_get_world_transform as *const () as usize,
        (GDI32_DLL, "SetWorldTransform") => hle_set_world_transform as *const () as usize,
        (GDI32_DLL, "ModifyWorldTransform") => hle_modify_world_transform as *const () as usize,
        (GDI32_DLL, "GetClipBox") => hle_get_clip_box as *const () as usize,
        (GDI32_DLL, "ExtSelectClipRgn") => hle_ext_select_clip_rgn as *const () as usize,
        (GDI32_DLL, "ExtCreateRegion") => hle_ext_create_region as *const () as usize,
        (GDI32_DLL, "GetFontUnicodeRanges") => hle_get_font_unicode_ranges as *const () as usize,
        (GDI32_DLL, "GetGlyphIndicesW") => hle_get_glyph_indices_w as *const () as usize,
        (GDI32_DLL, "GetGlyphOutlineA") => hle_get_glyph_outline_a as *const () as usize,
        (GDI32_DLL, "GetGlyphOutlineW") => hle_get_glyph_outline_w as *const () as usize,
        (VCOMP140_DLL, "omp_get_max_threads") => hle_omp_get_max_threads as *const () as usize,
        (VCOMP140_DLL, "omp_get_thread_num") => hle_omp_get_thread_num as *const () as usize,
        (VCOMP140_DLL, "_vcomp_set_num_threads") => hle_vcomp_set_num_threads as *const () as usize,
        (VCOMP140_DLL, "omp_set_nested") => hle_omp_set_nested as *const () as usize,
        (VCOMP140_DLL, "omp_init_lock") => hle_omp_init_lock as *const () as usize,
        (VCOMP140_DLL, "omp_destroy_lock") => hle_omp_destroy_lock as *const () as usize,
        (VCOMP140_DLL, "omp_set_lock") => hle_omp_set_lock as *const () as usize,
        (VCOMP140_DLL, "omp_unset_lock") => hle_omp_unset_lock as *const () as usize,
        (VCOMP140_DLL, "_vcomp_enter_critsect") => hle_vcomp_enter_critsect as *const () as usize,
        (VCOMP140_DLL, "_vcomp_leave_critsect") => hle_vcomp_leave_critsect as *const () as usize,
        (VCOMP140_DLL, "_vcomp_barrier") => hle_vcomp_barrier as *const () as usize,
        (VCOMP140_DLL, "_vcomp_for_static_end") => hle_vcomp_for_static_end as *const () as usize,
        (VCOMP140_DLL, "_vcomp_atomic_add_i4") => hle_vcomp_atomic_add_i4 as *const () as usize,
        (VCOMP140_DLL, "_vcomp_atomic_add_i8") => hle_vcomp_atomic_add_i8 as *const () as usize,
        (VCOMP140_DLL, "_vcomp_reduction_r8") => hle_vcomp_reduction_r8 as *const () as usize,
        (VCOMP140_DLL, "_vcomp_for_static_simple_init") => {
            hle_vcomp_for_static_simple_init as *const () as usize
        }
        (VCOMP140_DLL, "_vcomp_for_static_simple_init_i8") => {
            hle_vcomp_for_static_simple_init_i8 as *const () as usize
        }
        (VCOMP140_DLL, "_vcomp_for_static_init_i8") => {
            hle_vcomp_for_static_init_i8 as *const () as usize
        }
        (VCOMP140_DLL, "_vcomp_for_dynamic_init") => {
            hle_vcomp_for_dynamic_init as *const () as usize
        }
        (VCOMP140_DLL, "_vcomp_for_dynamic_next") => {
            hle_vcomp_for_dynamic_next as *const () as usize
        }
        (VCOMP140_DLL, "_vcomp_for_dynamic_init_i8") => {
            hle_vcomp_for_dynamic_init_i8 as *const () as usize
        }
        (VCOMP140_DLL, "_vcomp_for_dynamic_next_i8") => {
            hle_vcomp_for_dynamic_next_i8 as *const () as usize
        }
        (VCOMP140_DLL, "_vcomp_fork") => hle_vcomp_fork as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcomp_loops_atomics_and_reductions_work() {
        unsafe {
            assert_eq!(hle_omp_get_max_threads(), 1);
            assert_eq!(hle_omp_get_thread_num(), 0);

            let mut acc32 = 10i32;
            hle_vcomp_atomic_add_i4(&mut acc32, 7);
            assert_eq!(acc32, 17);

            let mut acc64 = 100i64;
            hle_vcomp_atomic_add_i8(&mut acc64, -25);
            assert_eq!(acc64, 75);

            let mut sum = 1.5f64;
            hle_vcomp_reduction_r8(0x48, &mut sum, 2.25);
            assert!((sum - 3.75).abs() < 1e-12);

            let mut loops = 0i64;
            let mut begin = 0i64;
            let mut step = 0i64;
            hle_vcomp_for_static_init_i8(
                0,
                9,
                1,
                1,
                &mut loops,
                ptr::null_mut(),
                &mut begin,
                &mut step,
                ptr::null_mut(),
            );
            assert_eq!((loops, begin, step), (10, 0, 1));

            hle_vcomp_for_dynamic_init(0x62, 2, 8, 1, 1);
            let mut db = 0u32;
            let mut de = 0u32;
            assert_eq!(hle_vcomp_for_dynamic_next(&mut db, &mut de), 1);
            assert_eq!((db, de), (2, 8));
            assert_eq!(hle_vcomp_for_dynamic_next(&mut db, &mut de), 0);

            hle_vcomp_for_dynamic_init_i8(0x62, 0, 15, 1, 1);
            let mut qb = 0i64;
            let mut qe = 0i64;
            assert_eq!(hle_vcomp_for_dynamic_next_i8(&mut qb, &mut qe), 1);
            assert_eq!((qb, qe), (0, 15));
            assert_eq!(hle_vcomp_for_dynamic_next_i8(&mut qb, &mut qe), 0);

            static FORK_SUM: AtomicI64 = AtomicI64::new(0);
            FORK_SUM.store(0, Ordering::SeqCst);
            hcb6_abi_fn!(fork_cb(a: u64, b: u64, c: u64) -> () {
                FORK_SUM.store((a + b + c) as i64, Ordering::SeqCst);
            });
            hle_vcomp_fork(
                1,
                3,
                fork_cb as *const () as usize,
                11,
                22,
                33,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(FORK_SUM.load(Ordering::SeqCst), 66);
        }
    }

    #[test]
    fn gdi_transforms_display_and_exports_work() {
        let _guard = super::super::lock_global_os_ext_for_test();
        unsafe {
            let dc = 0x1234_0000usize as *mut c_void;
            assert_eq!(hle_get_graphics_mode(dc), GM_COMPATIBLE);
            assert_eq!(hle_set_graphics_mode(dc, GM_ADVANCED), GM_COMPATIBLE);
            assert_eq!(hle_get_graphics_mode(dc), GM_ADVANCED);

            let xf = Xform {
                e_m11: 2.0,
                e_m12: 0.0,
                e_m21: 0.0,
                e_m22: 3.0,
                e_dx: 10.0,
                e_dy: 20.0,
            };
            assert_eq!(hle_set_world_transform(dc, &xf), 1);
            let mut out = Xform::identity();
            assert_eq!(hle_get_world_transform(dc, &mut out), 1);
            assert_eq!(out, xf);
            assert_eq!(hle_modify_world_transform(dc, ptr::null(), MWT_IDENTITY), 1);
            assert_eq!(hle_get_world_transform(dc, &mut out), 1);
            assert_eq!(out, Xform::identity());

            let mut dev = [0u8; DISPLAY_DEVICE_A_BYTES];
            dev[0..4].copy_from_slice(&(DISPLAY_DEVICE_A_BYTES as u32).to_le_bytes());
            assert_eq!(
                hle_enum_display_devices_a(ptr::null(), 0, dev.as_mut_ptr(), 0),
                1
            );
            assert_eq!(&dev[4..16], b"\\\\.\\DISPLAY1");

            assert_eq!(hle_get_font_unicode_ranges(dc, ptr::null_mut()), 20);
            let mut gs = [0u8; 20];
            gs[0..4].copy_from_slice(&20u32.to_le_bytes());
            assert_eq!(hle_get_font_unicode_ranges(dc, gs.as_mut_ptr()), 20);

            assert_eq!(
                hle_url_download_to_file_a(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null_mut()
                ),
                INET_E_DOWNLOAD_FAILURE
            );

            assert_eq!(
                super::super::classify_win64_os_symbol("VCOMP140.DLL", "_vcomp_fork"),
                Some(ImportResolution::HleImplemented)
            );
            assert!(super::super::lookup_win64_os_export("VCOMP140.DLL", "_vcomp_fork").is_some());
            assert!(
                super::super::lookup_win64_os_export("urlmon.dll", "URLDownloadToFileA").is_some()
            );
        }
    }
}
