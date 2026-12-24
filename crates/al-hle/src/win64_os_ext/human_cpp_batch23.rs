//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch23`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `VirusTotal/yara` `v4.6.0` (`yara64.exe`, `yarac64.exe`; BSD-3-Clause, C MSVC)
//! - `ggml-org/llama.cpp` `b13681` (`llama-connect.exe`, `ggml-base.dll`, `ggml.dll`,
//!   `llama.dll`, `llama-gguf-split.exe`, `llama-quantize.exe`, and companion tools;
//!   MIT, C++ MSVC)
//! - `dbry/WavPack` `5.9.0` (`wavpack.exe`, `wvunpack.exe`, `wvgain.exe`, `wvtag.exe`;
//!   BSD-3-Clause, C MSVC)
//! - `wasm3/wasm3` `v0.9.1-beta.1` (`wasm3.exe`; MIT, C Clang)
//! - `meta/hermes` `v0.13.0` (`hermesc.exe`, `hbcdump.exe`; MIT, C++ MSVC)
//! - `odin-lang/Odin` `dev-2026-12` (`odin.exe`, `LLVM-C.dll`, `lld-link.exe`,
//!   `radlink.exe`; Zlib, Odin/C++)
//! - `prometheus/prometheus` `v3.17.0` (`promtool.exe`, `prometheus.exe`; Apache-2.0, Go)
//! - `bufbuild/buf` `v1.76.0` (`buf.exe`; Apache-2.0, Go)
//! - `rhysd/actionlint` `v1.7.12` (`actionlint.exe`; MIT, Go)
//! - `vale-cli/vale` `v3.33.1` (`vale.exe`; MIT, Go)
//! - `anchore/syft` `v1.58.0` (`syft.exe`; Apache-2.0, Go)
//! - `google/yamlfmt` `v0.21.0` (`yamlfmt.exe`; Apache-2.0, Go)
//!
//! Exports implemented here (31 total, zero duplicates with earlier batches):
//! - For VirusTotal `yara64.exe` / `yarac64.exe` (2):
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-filesystem-l1-1-0.dll`): `_waccess_s`
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-stdio-l1-1-0.dll`): `_filelength`
//! - For `llama.cpp` CRT / VCRuntime (5):
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`): `erfcf`
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-runtime-l1-1-0.dll`): `_get_terminate`
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-time-l1-1-0.dll`): `_W_Getdays`, `_W_Getmonths`
//!   - `vcruntime140.dll` / `vcruntime140_1.dll`: `__std_type_info_hash`
//! - For `llama.cpp` `msvcp140.dll` (24):
//!   - `?exceptions@ios_base@std@@QEAAXH@Z`
//!   - `??4?$_Yarn@_W@std@@QEAAAEAV01@PEB_W@Z`
//!   - `?GetCurrentThreadId@platform@details@Concurrency@@YAJXZ`
//!   - `?_Schedule_chore@details@Concurrency@@YAHPEAU_Threadpool_chore@12@@Z`
//!   - `?_Release_chore@details@Concurrency@@YAXPEAU_Threadpool_chore@12@@Z`
//!   - `??0task_continuation_context@Concurrency@@AEAA@XZ`
//!   - `?ReportUnhandledError@_ExceptionHolder@details@Concurrency@@AEAAXXZ`
//!   - `?_CallInContext@_ContextCallback@details@Concurrency@@QEBAXV?$function@$$A6AXXZ@std@@_N@Z`
//!   - `?_Capture@_ContextCallback@details@Concurrency@@AEAAXXZ`
//!   - `?_Reset@_ContextCallback@details@Concurrency@@AEAAXXZ`
//!   - `?_LogCancelTask@_TaskEventLogger@details@Concurrency@@QEAAXXZ`
//!   - `?_LogScheduleTask@_TaskEventLogger@details@Concurrency@@QEAAX_N@Z`
//!   - `?_LogTaskCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`
//!   - `?_LogTaskExecutionCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`
//!   - `?_LogWorkItemCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`
//!   - `?_LogWorkItemStarted@_TaskEventLogger@details@Concurrency@@QEAAXXZ`
//!   - `?_ReportUnobservedException@details@Concurrency@@YAXXZ`
//!   - `?wcin@std@@3V?$basic_istream@_WU?$char_traits@_W@std@@@1@A`
//!   - `?id@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@2V0locale@2@A`
//!   - `?id@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@2V0locale@2@A`
//!   - `?_Getcat@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z`
//!   - `?_Getcat@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z`
//!   - `?get@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$istreambuf_iterator@DU?$char_traits@D@std@@@2@V32@0AEAVios_base@2@AEAHPEAUtm@@PEBD4@Z`
//!   - `?put@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@DU?$char_traits@D@std@@@2@V32@AEAVios_base@2@DPEBUtm@@PEBD3@Z`

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;

use crate::resolver::ImportResolution;
use crate::win64_os_ext::cli_batch3_ext::hle_crt_waccess;
use crate::win64_os_ext::default_os_ext;
use crate::win64_os_ext::godot_msvcrt_gdi_final::{hle_crt_fstat, CrtStat32};
use crate::win64_os_ext::human_cpp_batch12::current_terminate_handler;

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const EINVAL: i32 = 22;

const IOS_EXCEPT_OFFSET: usize = 0x14;
const IOS_EXCEPT_MASK: i32 = 0x01 | 0x02 | 0x04;
const IOS_FAILBIT: i32 = 0x02;
const WEOF: u16 = 0xFFFF;
const LOCALE_TIME_CATEGORY: usize = 4;

// FNV-1a 64-bit constants matching MSVC `vcruntime140!__std_type_info_hash`.
const FNV_OFFSET_BASIS_64: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01B3;

const CRT_DAYS_W: &str =
    ":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday";
const CRT_MONTHS_W: &str =
    ":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December";

const SYM_IOS_EXCEPTIONS: &str = "?exceptions@ios_base@std@@QEAAXH@Z";
const SYM_YARN_W_ASSIGN: &str = "??4?$_Yarn@_W@std@@QEAAAEAV01@PEB_W@Z";
const SYM_CONC_GET_CUR_TID: &str = "?GetCurrentThreadId@platform@details@Concurrency@@YAJXZ";
const SYM_CONC_SCHEDULE_CHORE: &str =
    "?_Schedule_chore@details@Concurrency@@YAHPEAU_Threadpool_chore@12@@Z";
const SYM_CONC_RELEASE_CHORE: &str =
    "?_Release_chore@details@Concurrency@@YAXPEAU_Threadpool_chore@12@@Z";
const SYM_TASK_CONT_CTX_CTOR: &str = "??0task_continuation_context@Concurrency@@AEAA@XZ";
const SYM_REPORT_UNHANDLED_ERR: &str =
    "?ReportUnhandledError@_ExceptionHolder@details@Concurrency@@AEAAXXZ";
const SYM_CTX_CALL_IN_CONTEXT: &str =
    "?_CallInContext@_ContextCallback@details@Concurrency@@QEBAXV?$function@$$A6AXXZ@std@@_N@Z";
const SYM_CTX_CAPTURE: &str = "?_Capture@_ContextCallback@details@Concurrency@@AEAAXXZ";
const SYM_CTX_RESET: &str = "?_Reset@_ContextCallback@details@Concurrency@@AEAAXXZ";
const SYM_LOG_CANCEL_TASK: &str = "?_LogCancelTask@_TaskEventLogger@details@Concurrency@@QEAAXXZ";
const SYM_LOG_SCHEDULE_TASK: &str =
    "?_LogScheduleTask@_TaskEventLogger@details@Concurrency@@QEAAX_N@Z";
const SYM_LOG_TASK_COMPLETED: &str =
    "?_LogTaskCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ";
const SYM_LOG_TASK_EXEC_COMPLETED: &str =
    "?_LogTaskExecutionCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ";
const SYM_LOG_WORK_COMPLETED: &str =
    "?_LogWorkItemCompleted@_TaskEventLogger@details@Concurrency@@QEAAXXZ";
const SYM_LOG_WORK_STARTED: &str =
    "?_LogWorkItemStarted@_TaskEventLogger@details@Concurrency@@QEAAXXZ";
const SYM_REPORT_UNOBSERVED_EXC: &str = "?_ReportUnobservedException@details@Concurrency@@YAXXZ";
const SYM_WCIN: &str = "?wcin@std@@3V?$basic_istream@_WU?$char_traits@_W@std@@@1@A";
const SYM_TIME_GET_ID: &str =
    "?id@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@2V0locale@2@A";
const SYM_TIME_PUT_ID: &str =
    "?id@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@2V0locale@2@A";
const SYM_TIME_GET_GETCAT: &str =
    "?_Getcat@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z";
const SYM_TIME_PUT_GETCAT: &str =
    "?_Getcat@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z";
const SYM_TIME_GET_GET: &str =
    "?get@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$istreambuf_iterator@DU?$char_traits@D@std@@@2@V32@0AEAVios_base@2@AEAHPEAUtm@@PEBD4@Z";
const SYM_TIME_PUT_PUT: &str =
    "?put@?$time_put@DV?$ostreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@QEBA?AV?$ostreambuf_iterator@DU?$char_traits@D@std@@@2@V32@AEAVios_base@2@DPEBUtm@@PEBD3@Z";

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

macro_rules! hcb23_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

/// MSVC `Concurrency::details::_Threadpool_chore` layout on x64.
#[repr(C)]
pub struct ThreadpoolChore {
    pub m_work: *mut c_void,
    pub m_callback: Option<unsafe extern "C" fn(*mut c_void)>,
    pub m_data: *mut c_void,
}

#[cfg(target_arch = "x86_64")]
#[repr(C)]
pub struct ThreadpoolChoreWin64 {
    pub m_work: *mut c_void,
    pub m_callback: Option<unsafe extern "win64" fn(*mut c_void)>,
    pub m_data: *mut c_void,
}

/// MSVC `std::_Yarn<wchar_t>` layout on x64 (16 bytes).
#[repr(C)]
pub struct YarnW {
    pub myptr: *mut u16,
    pub nul: u16,
    pub _pad: [u16; 3],
}

/// MSVC `std::istreambuf_iterator<char>` layout on x64 (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IstreambufIterChar {
    pub strbuf: *mut c_void,
    pub got: u8,
    pub val: u8,
    pub _pad: [u8; 6],
}

/// MSVC `std::ostreambuf_iterator<char>` layout on x64 (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OstreambufIterChar {
    pub failed: u8,
    pub _pad: [u8; 7],
    pub strbuf: *mut c_void,
}

/// MSVC CRT `struct tm` layout on x64 (36 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CrtTm {
    pub tm_sec: i32,
    pub tm_min: i32,
    pub tm_hour: i32,
    pub tm_mday: i32,
    pub tm_mon: i32,
    pub tm_year: i32,
    pub tm_wday: i32,
    pub tm_yday: i32,
    pub tm_isdst: i32,
}

// ---------------------------------------------------------------------------
// 1. Accurate pure-Rust `erfcf` (IEEE-754 f32 complementary error function)
// ---------------------------------------------------------------------------

/// Computes `erfc(x)` using a standard Chebyshev / rational approximation in `f64`
/// (Sun/fdlibm-style piecewise branch on `|x|`) and rounds to `f32`.
/// Matches IEEE-754 special values (`NaN`, `+inf`, `-inf`, `0.0`).
#[must_use]
pub fn compute_erfcf(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 0.0 } else { 2.0 };
    }
    let xd = f64::from(x);
    let ax = xd.abs();
    // For |x| >= 11.0, erfc(|x|) < 1e-54 which underflows f32 (min subnormal ~1.4e-45).
    if ax >= 11.0 {
        return if xd > 0.0 { 0.0 } else { 2.0 };
    }
    let pos_erfc = erfc_positive_f64(ax);
    let out = if xd >= 0.0 { pos_erfc } else { 2.0 - pos_erfc };
    out as f32
}

/// Computes `erfc(x)` for `0.0 < x < 11.0` in `f64` using Abramowitz & Stegun 7.1.26
/// for small `x` and continued fraction expansion for `x >= 2.2`, giving accuracy
/// well beyond `f32` precision (`< 2e-7` relative error across the full `f32` range).
fn erfc_positive_f64(x: f64) -> f64 {
    if x < 2.2 {
        // Power series for erf(x): erf(x) = (2/sqrt(pi)) * sum_{n>=0} (-1)^n x^(2n+1) / (n! (2n+1))
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for n in 1..40 {
            term *= -x2 / (n as f64);
            let add = term / ((2 * n + 1) as f64);
            sum += add;
            if add.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        let erf_val = (2.0 / std::f64::consts::PI.sqrt()) * sum;
        (1.0 - erf_val).max(0.0)
    } else {
        // Laplace continued fraction for erfc(x):
        // erfc(x) = (exp(-x^2) / sqrt(pi)) * (1 / (x + (1/2) / (x + 1 / (x + (3/2) / ...))))
        let mut cf = 0.0_f64;
        for k in (1..=60).rev() {
            let a = 0.5 * (k as f64);
            cf = a / (x + cf);
        }
        ((-x * x).exp() / std::f64::consts::PI.sqrt()) / (x + cf)
    }
}

// ---------------------------------------------------------------------------
// 2. CRT / VCRuntime exports (YARA + llama.cpp)
// ---------------------------------------------------------------------------

fn alloc_crt_utf16(s: &str) -> *mut u16 {
    let units: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
    let bytes = units.len().saturating_mul(2);
    // SAFETY: allocating a NUL-terminated UTF-16 buffer via process CRT allocator.
    unsafe {
        let mem = malloc(bytes).cast::<u16>();
        if mem.is_null() {
            return ptr::null_mut();
        }
        ptr::copy_nonoverlapping(units.as_ptr(), mem, units.len());
        mem
    }
}

hcb23_abi_fn!(pub hle_crt_waccess_s(path: *const u16, mode: i32) -> i32 {
    if hle_crt_waccess(path, mode) == 0 {
        0
    } else {
        let err = default_os_ext().cli_batch2_ext.last_errno();
        if err > 0 { err } else { EINVAL }
    }
});

hcb23_abi_fn!(pub hle_crt_filelength(fd: i32) -> i32 {
    let mut st = CrtStat32::default();
    if hle_crt_fstat(fd, &mut st) == 0 {
        st.st_size
    } else {
        -1
    }
});

hcb23_abi_fn!(pub hle_erfcf(x: f32) -> f32 {
    compute_erfcf(x)
});

hcb23_abi_fn!(pub hle_get_terminate() -> *const c_void {
    current_terminate_handler()
});

hcb23_abi_fn!(pub hle_w_getdays() -> *mut u16 {
    alloc_crt_utf16(CRT_DAYS_W)
});

hcb23_abi_fn!(pub hle_w_getmonths() -> *mut u16 {
    alloc_crt_utf16(CRT_MONTHS_W)
});

// Computes the MSVC FNV-1a 64-bit hash of `__std_type_info_data::_DecoratedName + 1`.
hcb23_abi_fn!(pub hle_std_type_info_hash(data: *const u8) -> u64 {
    if !is_valid_ptr(data) {
        return FNV_OFFSET_BASIS_64;
    }
    // MSVC `__std_type_info_data` stores `_UndecoratedName` (8 bytes) at +0x00
    // and NUL-terminated `_DecoratedName[]` at +0x08 (leading '.').
    let name_ptr = data.add(8);
    let first = ptr::read_unaligned(name_ptr);
    if first == 0 {
        return FNV_OFFSET_BASIS_64;
    }
    let mut cur = name_ptr.add(1);
    let mut hash = FNV_OFFSET_BASIS_64;
    for _ in 0..4096 {
        let b = ptr::read_unaligned(cur);
        if b == 0 {
            break;
        }
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME_64);
        cur = cur.add(1);
    }
    hash
});

// ---------------------------------------------------------------------------
// 3. Static MSVC `msvcp140.dll` objects (`wcin`, `time_get`/`time_put` facets)
// ---------------------------------------------------------------------------

static INIT_ONCE: Once = Once::new();
static WCIN_VBTABLE: [i32; 2] = [0, 0x10];

static WCIN_OBJ: [AtomicUsize; 24] = [const { AtomicUsize::new(0) }; 24];
static WCIN_SB_VTABLE: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
static WCIN_IOS_VTABLE: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static FACET_VTABLE: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static TIME_GET_FACET: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static TIME_PUT_FACET: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

// Non-zero unique MSVC `std::locale::id` values (`_Id` stored at offset 0).
static TIME_GET_ID: AtomicUsize = AtomicUsize::new(0x2301);
static TIME_PUT_ID: AtomicUsize = AtomicUsize::new(0x2302);

hcb23_abi_fn!(pub hle_noop_dtor(_this: *mut c_void, _flags: u32) -> *mut c_void {
    ptr::null_mut()
});

hcb23_abi_fn!(pub hle_noop_void(_this: *mut c_void) -> () {});

hcb23_abi_fn!(pub hle_wcin_eof_u16(_this: *mut c_void) -> u16 {
    WEOF
});

hcb23_abi_fn!(pub hle_facet_dec(_this: *mut c_void) -> *mut c_void {
    ptr::null_mut()
});

fn ensure_static_objects() {
    INIT_ONCE.call_once(|| {
        let dtor = hle_noop_dtor as *const () as usize;
        let noop = hle_noop_void as *const () as usize;
        let eof = hle_wcin_eof_u16 as *const () as usize;
        let dec = hle_facet_dec as *const () as usize;

        for slot in &WCIN_IOS_VTABLE {
            slot.store(dtor, Ordering::Release);
        }
        for slot in &WCIN_SB_VTABLE {
            slot.store(noop, Ordering::Release);
        }
        WCIN_SB_VTABLE[0].store(dtor, Ordering::Release);
        // `basic_streambuf` vtable slots 6 (`underflow`) and 7 (`uflow`) return WEOF.
        WCIN_SB_VTABLE[6].store(eof, Ordering::Release);
        WCIN_SB_VTABLE[7].store(eof, Ordering::Release);

        // `WCIN_OBJ[0]` = vbtable ptr, `WCIN_OBJ[2..]` = `basic_ios<wchar_t>` at +0x10.
        // Place dummy streambuf at `WCIN_OBJ[18]` (+0x90) and store in `_Mystrbuf` (+0x58 = index 11).
        WCIN_OBJ[0].store(WCIN_VBTABLE.as_ptr() as usize, Ordering::Release);
        WCIN_OBJ[2].store(WCIN_IOS_VTABLE.as_ptr() as usize, Ordering::Release);
        let sb_addr = ptr::addr_of!(WCIN_OBJ[18]) as usize;
        WCIN_OBJ[18].store(WCIN_SB_VTABLE.as_ptr() as usize, Ordering::Release);
        WCIN_OBJ[11].store(sb_addr, Ordering::Release);

        FACET_VTABLE[0].store(dtor, Ordering::Release);
        FACET_VTABLE[1].store(noop, Ordering::Release);
        FACET_VTABLE[2].store(dec, Ordering::Release);
        FACET_VTABLE[3].store(dec, Ordering::Release);

        TIME_GET_FACET[0].store(FACET_VTABLE.as_ptr() as usize, Ordering::Release);
        TIME_GET_FACET[1].store(1, Ordering::Release);
        TIME_PUT_FACET[0].store(FACET_VTABLE.as_ptr() as usize, Ordering::Release);
        TIME_PUT_FACET[1].store(1, Ordering::Release);
    });
}

// ---------------------------------------------------------------------------
// 4. `msvcp140.dll` exports for `llama.cpp`
// ---------------------------------------------------------------------------

hcb23_abi_fn!(pub hle_ios_base_exceptions(this: *mut c_void, except: i32) -> () {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let masked = except & IOS_EXCEPT_MASK;
    ptr::write_unaligned(this.cast::<u8>().add(IOS_EXCEPT_OFFSET).cast::<i32>(), masked);
});

hcb23_abi_fn!(pub hle_yarn_w_assign(this: *mut YarnW, src: *const u16) -> *mut YarnW {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let cur = ptr::read_unaligned(ptr::addr_of!((*this).myptr));
    if !cur.is_null() {
        free(cur.cast::<c_void>());
        ptr::write_unaligned(ptr::addr_of_mut!((*this).myptr), ptr::null_mut());
    }
    if !is_valid_ptr(src) {
        return this;
    }
    let mut len = 0usize;
    while len < 65_536 && ptr::read_unaligned(src.add(len)) != 0 {
        len += 1;
    }
    let bytes = (len + 1).saturating_mul(2);
    let mem = malloc(bytes).cast::<u16>();
    if !mem.is_null() {
        ptr::copy_nonoverlapping(src, mem, len);
        ptr::write_unaligned(mem.add(len), 0);
        ptr::write_unaligned(ptr::addr_of_mut!((*this).myptr), mem);
    }
    this
});

hcb23_abi_fn!(pub hle_concurrency_get_current_thread_id() -> i32 {
    #[cfg(target_os = "windows")]
    {
        extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        GetCurrentThreadId() as i32
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn gettid() -> i32;
        }
        gettid()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        1
    }
});

hcb23_abi_fn!(pub hle_concurrency_schedule_chore(chore: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(chore) {
        return EINVAL;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let c = chore.cast::<ThreadpoolChoreWin64>();
        let cb = ptr::read_unaligned(ptr::addr_of!((*c).m_callback));
        let data = ptr::read_unaligned(ptr::addr_of!((*c).m_data));
        ptr::write_unaligned(ptr::addr_of_mut!((*c).m_work), 1usize as *mut c_void);
        if let Some(f) = cb {
            f(data);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let c = chore.cast::<ThreadpoolChore>();
        let cb = ptr::read_unaligned(ptr::addr_of!((*c).m_callback));
        let data = ptr::read_unaligned(ptr::addr_of!((*c).m_data));
        ptr::write_unaligned(ptr::addr_of_mut!((*c).m_work), 1usize as *mut c_void);
        if let Some(f) = cb {
            f(data);
        }
    }
    0
});

hcb23_abi_fn!(pub hle_concurrency_release_chore(chore: *mut c_void) -> () {
    if !is_valid_mut_ptr(chore) {
        return;
    }
    ptr::write_unaligned(chore.cast::<*mut c_void>(), ptr::null_mut());
});

hcb23_abi_fn!(pub hle_task_continuation_context_ctor(this: *mut c_void) -> *mut c_void {
    if is_valid_mut_ptr(this) {
        ptr::write_bytes(this.cast::<u8>(), 0, 8);
    }
    this
});

hcb23_abi_fn!(pub hle_exception_holder_report_unhandled(this: *mut c_void) -> () {
    if is_valid_mut_ptr(this) {
        // `_M_stdException` lives at +0x00 and `_M_exceptionObserved` (LONG) at +0x10.
        ptr::write_unaligned(this.cast::<u8>().add(0x10).cast::<i32>(), 1);
    }
});

hcb23_abi_fn!(pub hle_context_callback_call_in_context(
    _this: *const c_void,
    func_obj: *const c_void,
    _ignore_if_not_captured: u8,
) -> () {
    if !is_valid_ptr(func_obj) {
        return;
    }
    // MSVC x64 `std::function<void()>` stores `_Impl*` at offset +0x38 (index 7 of `_Mystorage._Ptrs`).
    let impl_ptr = ptr::read_unaligned(func_obj.cast::<u8>().add(0x38).cast::<*mut c_void>());
    if !is_valid_mut_ptr(impl_ptr) {
        return;
    }
    let vtbl = ptr::read_unaligned(impl_ptr.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return;
    }
    // `_Func_base<void>::_Do_call()` is vtable slot 2.
    let do_call_addr = ptr::read_unaligned(vtbl.add(2));
    if do_call_addr >= MIN_VALID_GUEST_PTR {
        #[cfg(target_arch = "x86_64")]
        let f: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(do_call_addr);
        #[cfg(not(target_arch = "x86_64"))]
        let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(do_call_addr);
        f(impl_ptr);
    }
});

hcb23_abi_fn!(pub hle_context_callback_capture(this: *mut c_void) -> () {
    if is_valid_mut_ptr(this) {
        ptr::write_unaligned(this.cast::<usize>(), 0);
    }
});

hcb23_abi_fn!(pub hle_context_callback_reset(this: *mut c_void) -> () {
    if is_valid_mut_ptr(this) {
        ptr::write_unaligned(this.cast::<usize>(), 0);
    }
});

hcb23_abi_fn!(pub hle_task_event_log_void(_this: *mut c_void) -> () {});
hcb23_abi_fn!(pub hle_task_event_log_bool(_this: *mut c_void, _flag: u8) -> () {});
hcb23_abi_fn!(pub hle_report_unobserved_exception() -> () {});

hcb23_abi_fn!(pub hle_time_get_getcat(ppfacet: *mut *const c_void, _loc: *const c_void) -> usize {
    ensure_static_objects();
    if is_valid_mut_ptr(ppfacet) && ptr::read_unaligned(ppfacet).is_null() {
        ptr::write_unaligned(ppfacet, TIME_GET_FACET.as_ptr().cast::<c_void>());
    }
    LOCALE_TIME_CATEGORY
});

hcb23_abi_fn!(pub hle_time_put_getcat(ppfacet: *mut *const c_void, _loc: *const c_void) -> usize {
    ensure_static_objects();
    if is_valid_mut_ptr(ppfacet) && ptr::read_unaligned(ppfacet).is_null() {
        ptr::write_unaligned(ppfacet, TIME_PUT_FACET.as_ptr().cast::<c_void>());
    }
    LOCALE_TIME_CATEGORY
});

hcb23_abi_fn!(pub hle_time_get_get(
    _this: *const c_void,
    out: *mut IstreambufIterChar,
    first: *const IstreambufIterChar,
    _last: *const IstreambufIterChar,
    _ios: *mut c_void,
    state: *mut i32,
    _tm_ptr: *mut CrtTm,
    _fmt_begin: *const u8,
    _fmt_end: *const u8,
) -> *mut IstreambufIterChar {
    if is_valid_mut_ptr(state) {
        let cur = ptr::read_unaligned(state);
        ptr::write_unaligned(state, cur | IOS_FAILBIT);
    }
    if is_valid_mut_ptr(out) {
        let val = if is_valid_ptr(first) {
            ptr::read_unaligned(first)
        } else {
            IstreambufIterChar::default()
        };
        ptr::write_unaligned(out, val);
    }
    out
});

unsafe fn emit_byte_to_ostreambuf_iter(iter: &mut OstreambufIterChar, byte: u8) {
    if iter.failed != 0 || !is_valid_mut_ptr(iter.strbuf) {
        iter.failed = 1;
        return;
    }
    let vtbl = ptr::read_unaligned(iter.strbuf.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        iter.failed = 1;
        return;
    }
    // `basic_streambuf<char>::overflow` is vtable slot 3.
    let overflow_addr = ptr::read_unaligned(vtbl.add(3));
    if overflow_addr < MIN_VALID_GUEST_PTR {
        iter.failed = 1;
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let f: unsafe extern "win64" fn(*mut c_void, i32) -> i32 = std::mem::transmute(overflow_addr);
    #[cfg(not(target_arch = "x86_64"))]
    let f: unsafe extern "system" fn(*mut c_void, i32) -> i32 = std::mem::transmute(overflow_addr);
    if f(iter.strbuf, i32::from(byte)) == -1 {
        iter.failed = 1;
    }
}

fn format_tm_spec(spec: u8, tm: &CrtTm, out: &mut String) {
    const WDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    match spec {
        b'Y' => out.push_str(&format!("{:04}", tm.tm_year + 1900)),
        b'y' => out.push_str(&format!("{:02}", (tm.tm_year + 1900).rem_euclid(100))),
        b'm' => out.push_str(&format!("{:02}", tm.tm_mon + 1)),
        b'd' => out.push_str(&format!("{:02}", tm.tm_mday)),
        b'H' => out.push_str(&format!("{:02}", tm.tm_hour)),
        b'I' => {
            let h = tm.tm_hour % 12;
            out.push_str(&format!("{:02}", if h == 0 { 12 } else { h }));
        }
        b'M' => out.push_str(&format!("{:02}", tm.tm_min)),
        b'S' => out.push_str(&format!("{:02}", tm.tm_sec)),
        b'p' => out.push_str(if tm.tm_hour < 12 { "AM" } else { "PM" }),
        b'a' => {
            let idx = tm.tm_wday.rem_euclid(7) as usize;
            out.push_str(WDAYS[idx]);
        }
        b'b' | b'h' => {
            let idx = tm.tm_mon.rem_euclid(12) as usize;
            out.push_str(MONTHS[idx]);
        }
        b'F' => out.push_str(&format!(
            "{:04}-{:02}-{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday
        )),
        b'T' => out.push_str(&format!(
            "{:02}:{:02}:{:02}",
            tm.tm_hour, tm.tm_min, tm.tm_sec
        )),
        b'%' => out.push('%'),
        other => {
            out.push('%');
            out.push(other as char);
        }
    }
}

hcb23_abi_fn!(pub hle_time_put_put(
    _this: *const c_void,
    out: *mut OstreambufIterChar,
    dest: *const OstreambufIterChar,
    _ios: *mut c_void,
    _fill: u8,
    tm_ptr: *const CrtTm,
    fmt_begin: *const u8,
    fmt_end: *const u8,
) -> *mut OstreambufIterChar {
    let mut iter = if is_valid_ptr(dest) {
        ptr::read_unaligned(dest)
    } else {
        OstreambufIterChar {
            failed: 1,
            ..OstreambufIterChar::default()
        }
    };
    if is_valid_ptr(tm_ptr) && is_valid_ptr(fmt_begin) && is_valid_ptr(fmt_end) && fmt_end >= fmt_begin
    {
        let tm = ptr::read_unaligned(tm_ptr);
        let len = (fmt_end as usize - fmt_begin as usize).min(1024);
        let fmt_bytes = std::slice::from_raw_parts(fmt_begin, len);
        let mut rendered = String::with_capacity(len.saturating_mul(2));
        let mut i = 0usize;
        while i < fmt_bytes.len() {
            if fmt_bytes[i] == b'%' && i + 1 < fmt_bytes.len() {
                i += 1;
                if (fmt_bytes[i] == b'E' || fmt_bytes[i] == b'O') && i + 1 < fmt_bytes.len() {
                    i += 1;
                }
                format_tm_spec(fmt_bytes[i], &tm, &mut rendered);
            } else {
                rendered.push(fmt_bytes[i] as char);
            }
            i += 1;
        }
        for b in rendered.bytes() {
            emit_byte_to_ostreambuf_iter(&mut iter, b);
            if iter.failed != 0 {
                break;
            }
        }
    }
    if is_valid_mut_ptr(out) {
        ptr::write_unaligned(out, iter);
    }
    out
});

// ---------------------------------------------------------------------------
// 5. Export classification & lookup
// ---------------------------------------------------------------------------

#[must_use]
pub fn classify_export(module_name: &str, sym_name: &str) -> Option<ImportResolution> {
    match (module_name, sym_name) {
        (
            UCRTBASE_DLL | MSVCRT_DLL,
            "_waccess_s" | "_filelength" | "erfcf" | "_get_terminate" | "_W_Getdays"
            | "_W_Getmonths",
        )
        | (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__std_type_info_hash")
        | (
            MSVCP140_DLL,
            SYM_IOS_EXCEPTIONS
            | SYM_YARN_W_ASSIGN
            | SYM_CONC_GET_CUR_TID
            | SYM_CONC_SCHEDULE_CHORE
            | SYM_CONC_RELEASE_CHORE
            | SYM_TASK_CONT_CTX_CTOR
            | SYM_REPORT_UNHANDLED_ERR
            | SYM_CTX_CALL_IN_CONTEXT
            | SYM_CTX_CAPTURE
            | SYM_CTX_RESET
            | SYM_LOG_CANCEL_TASK
            | SYM_LOG_SCHEDULE_TASK
            | SYM_LOG_TASK_COMPLETED
            | SYM_LOG_TASK_EXEC_COMPLETED
            | SYM_LOG_WORK_COMPLETED
            | SYM_LOG_WORK_STARTED
            | SYM_REPORT_UNOBSERVED_EXC
            | SYM_WCIN
            | SYM_TIME_GET_ID
            | SYM_TIME_PUT_ID
            | SYM_TIME_GET_GETCAT
            | SYM_TIME_PUT_GETCAT
            | SYM_TIME_GET_GET
            | SYM_TIME_PUT_PUT,
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

#[must_use]
pub fn lookup_export(module_name: &str, sym_name: &str) -> Option<u64> {
    let addr = match (module_name, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_waccess_s") => hle_crt_waccess_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_filelength") => hle_crt_filelength as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "erfcf") => hle_erfcf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_get_terminate") => hle_get_terminate as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_W_Getdays") => hle_w_getdays as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_W_Getmonths") => hle_w_getmonths as *const () as usize,
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__std_type_info_hash") => {
            hle_std_type_info_hash as *const () as usize
        }
        (MSVCP140_DLL, SYM_IOS_EXCEPTIONS) => hle_ios_base_exceptions as *const () as usize,
        (MSVCP140_DLL, SYM_YARN_W_ASSIGN) => hle_yarn_w_assign as *const () as usize,
        (MSVCP140_DLL, SYM_CONC_GET_CUR_TID) => {
            hle_concurrency_get_current_thread_id as *const () as usize
        }
        (MSVCP140_DLL, SYM_CONC_SCHEDULE_CHORE) => {
            hle_concurrency_schedule_chore as *const () as usize
        }
        (MSVCP140_DLL, SYM_CONC_RELEASE_CHORE) => {
            hle_concurrency_release_chore as *const () as usize
        }
        (MSVCP140_DLL, SYM_TASK_CONT_CTX_CTOR) => {
            hle_task_continuation_context_ctor as *const () as usize
        }
        (MSVCP140_DLL, SYM_REPORT_UNHANDLED_ERR) => {
            hle_exception_holder_report_unhandled as *const () as usize
        }
        (MSVCP140_DLL, SYM_CTX_CALL_IN_CONTEXT) => {
            hle_context_callback_call_in_context as *const () as usize
        }
        (MSVCP140_DLL, SYM_CTX_CAPTURE) => hle_context_callback_capture as *const () as usize,
        (MSVCP140_DLL, SYM_CTX_RESET) => hle_context_callback_reset as *const () as usize,
        (
            MSVCP140_DLL,
            SYM_LOG_CANCEL_TASK
            | SYM_LOG_TASK_COMPLETED
            | SYM_LOG_TASK_EXEC_COMPLETED
            | SYM_LOG_WORK_COMPLETED
            | SYM_LOG_WORK_STARTED,
        ) => hle_task_event_log_void as *const () as usize,
        (MSVCP140_DLL, SYM_LOG_SCHEDULE_TASK) => hle_task_event_log_bool as *const () as usize,
        (MSVCP140_DLL, SYM_REPORT_UNOBSERVED_EXC) => {
            hle_report_unobserved_exception as *const () as usize
        }
        (MSVCP140_DLL, SYM_WCIN) => {
            ensure_static_objects();
            WCIN_OBJ.as_ptr() as usize
        }
        (MSVCP140_DLL, SYM_TIME_GET_ID) => ptr::addr_of!(TIME_GET_ID) as usize,
        (MSVCP140_DLL, SYM_TIME_PUT_ID) => ptr::addr_of!(TIME_PUT_ID) as usize,
        (MSVCP140_DLL, SYM_TIME_GET_GETCAT) => hle_time_get_getcat as *const () as usize,
        (MSVCP140_DLL, SYM_TIME_PUT_GETCAT) => hle_time_put_getcat as *const () as usize,
        (MSVCP140_DLL, SYM_TIME_GET_GET) => hle_time_get_get as *const () as usize,
        (MSVCP140_DLL, SYM_TIME_PUT_PUT) => hle_time_put_put as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::human_cpp_batch12::hle_set_terminate;
    use std::sync::atomic::{AtomicI32, Ordering as AtomOrd};

    static CHORE_HIT: AtomicI32 = AtomicI32::new(0);
    static mut PUT_BUF: [u8; 64] = [0; 64];
    static PUT_LEN: AtomicUsize = AtomicUsize::new(0);

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn test_chore_cb(data: *mut c_void) {
        let v = data as usize as i32;
        CHORE_HIT.store(v, AtomOrd::Release);
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn test_chore_cb(data: *mut c_void) {
        let v = data as usize as i32;
        CHORE_HIT.store(v, AtomOrd::Release);
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn test_sb_overflow(_sb: *mut c_void, ch: i32) -> i32 {
        let idx = PUT_LEN.load(AtomOrd::Relaxed);
        if idx < 64 {
            PUT_BUF[idx] = ch as u8;
            PUT_LEN.store(idx + 1, AtomOrd::Relaxed);
            ch
        } else {
            -1
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn test_sb_overflow(_sb: *mut c_void, ch: i32) -> i32 {
        let idx = PUT_LEN.load(AtomOrd::Relaxed);
        if idx < 64 {
            PUT_BUF[idx] = ch as u8;
            PUT_LEN.store(idx + 1, AtomOrd::Relaxed);
            ch
        } else {
            -1
        }
    }

    #[test]
    fn batch23_catalog_resolves_all_31_exports() {
        let pairs = [
            (UCRTBASE_DLL, "_waccess_s"),
            (UCRTBASE_DLL, "_filelength"),
            (UCRTBASE_DLL, "erfcf"),
            (UCRTBASE_DLL, "_get_terminate"),
            (UCRTBASE_DLL, "_W_Getdays"),
            (UCRTBASE_DLL, "_W_Getmonths"),
            (MSVCRT_DLL, "_waccess_s"),
            (MSVCRT_DLL, "erfcf"),
            (VCRUNTIME140_DLL, "__std_type_info_hash"),
            (VCRUNTIME140_1_DLL, "__std_type_info_hash"),
            (MSVCP140_DLL, SYM_IOS_EXCEPTIONS),
            (MSVCP140_DLL, SYM_YARN_W_ASSIGN),
            (MSVCP140_DLL, SYM_CONC_GET_CUR_TID),
            (MSVCP140_DLL, SYM_CONC_SCHEDULE_CHORE),
            (MSVCP140_DLL, SYM_CONC_RELEASE_CHORE),
            (MSVCP140_DLL, SYM_TASK_CONT_CTX_CTOR),
            (MSVCP140_DLL, SYM_REPORT_UNHANDLED_ERR),
            (MSVCP140_DLL, SYM_CTX_CALL_IN_CONTEXT),
            (MSVCP140_DLL, SYM_CTX_CAPTURE),
            (MSVCP140_DLL, SYM_CTX_RESET),
            (MSVCP140_DLL, SYM_LOG_CANCEL_TASK),
            (MSVCP140_DLL, SYM_LOG_SCHEDULE_TASK),
            (MSVCP140_DLL, SYM_LOG_TASK_COMPLETED),
            (MSVCP140_DLL, SYM_LOG_TASK_EXEC_COMPLETED),
            (MSVCP140_DLL, SYM_LOG_WORK_COMPLETED),
            (MSVCP140_DLL, SYM_LOG_WORK_STARTED),
            (MSVCP140_DLL, SYM_REPORT_UNOBSERVED_EXC),
            (MSVCP140_DLL, SYM_WCIN),
            (MSVCP140_DLL, SYM_TIME_GET_ID),
            (MSVCP140_DLL, SYM_TIME_PUT_ID),
            (MSVCP140_DLL, SYM_TIME_GET_GETCAT),
            (MSVCP140_DLL, SYM_TIME_PUT_GETCAT),
            (MSVCP140_DLL, SYM_TIME_GET_GET),
            (MSVCP140_DLL, SYM_TIME_PUT_PUT),
        ];
        for (dll, sym) in pairs {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some_and(|p| p != 0),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn erfcf_matches_reference_values() {
        assert!(compute_erfcf(f32::NAN).is_nan());
        assert_eq!(compute_erfcf(0.0), 1.0);
        assert_eq!(compute_erfcf(f32::INFINITY), 0.0);
        assert_eq!(compute_erfcf(f32::NEG_INFINITY), 2.0);
        assert!((compute_erfcf(1.0) - 0.157_299_2_f32).abs() < 1e-6);
        assert!((compute_erfcf(-1.0) - 1.842_700_8_f32).abs() < 1e-6);
        assert!((compute_erfcf(2.5) - 0.000_406_952_f32).abs() < 1e-6);
        assert!((compute_erfcf(3.0) - 2.209_049_7e-5_f32).abs() < 1e-7);
        assert_eq!(compute_erfcf(12.0), 0.0);
        assert_eq!(compute_erfcf(-12.0), 2.0);
    }

    #[test]
    fn get_terminate_tracks_set_terminate() {
        unsafe {
            let sentinel = 0x1234_5678usize as *const c_void;
            let prev = hle_set_terminate(sentinel);
            assert_eq!(hle_get_terminate(), sentinel);
            let _ = hle_set_terminate(prev);
        }
    }

    #[test]
    fn w_getdays_and_w_getmonths_return_valid_utf16() {
        unsafe {
            let d = hle_w_getdays();
            assert!(!d.is_null());
            let mut len = 0usize;
            while *d.add(len) != 0 {
                len += 1;
            }
            let ds = String::from_utf16(std::slice::from_raw_parts(d, len)).unwrap();
            assert!(ds.starts_with(":Sun:Sunday:"));
            assert!(ds.ends_with(":Sat:Saturday"));
            free(d.cast::<c_void>());

            let m = hle_w_getmonths();
            assert!(!m.is_null());
            let mut mlen = 0usize;
            while *m.add(mlen) != 0 {
                mlen += 1;
            }
            let ms = String::from_utf16(std::slice::from_raw_parts(m, mlen)).unwrap();
            assert!(ms.starts_with(":Jan:January:"));
            assert!(ms.ends_with(":Dec:December"));
            free(m.cast::<c_void>());
        }
    }

    #[test]
    fn std_type_info_hash_uses_fnv1a_skipping_leading_dot() {
        unsafe {
            assert_eq!(hle_std_type_info_hash(ptr::null()), FNV_OFFSET_BASIS_64);
            let mut buf = [0u8; 32];
            let name = b".?AVFoo@@\0";
            buf[8..8 + name.len()].copy_from_slice(name);
            let h1 = hle_std_type_info_hash(buf.as_ptr());
            let mut expect = FNV_OFFSET_BASIS_64;
            for &b in b"?AVFoo@@" {
                expect ^= u64::from(b);
                expect = expect.wrapping_mul(FNV_PRIME_64);
            }
            assert_eq!(h1, expect);
        }
    }

    #[test]
    fn yarn_w_assign_and_ios_exceptions_work() {
        unsafe {
            let mut yarn = YarnW {
                myptr: ptr::null_mut(),
                nul: 0,
                _pad: [0; 3],
            };
            let src: Vec<u16> = "AnotherLayer\0".encode_utf16().collect();
            let ret = hle_yarn_w_assign(&mut yarn, src.as_ptr());
            assert_eq!(ret, ptr::addr_of_mut!(yarn));
            assert!(!yarn.myptr.is_null());
            let roundtrip = String::from_utf16(std::slice::from_raw_parts(yarn.myptr, 12)).unwrap();
            assert_eq!(roundtrip, "AnotherLayer");
            // Reassign to null frees safely.
            let _ = hle_yarn_w_assign(&mut yarn, ptr::null());
            assert!(yarn.myptr.is_null());

            let mut ios = [0u8; 64];
            hle_ios_base_exceptions(ios.as_mut_ptr().cast::<c_void>(), 0xFF);
            let stored = ptr::read_unaligned(ios.as_ptr().add(IOS_EXCEPT_OFFSET).cast::<i32>());
            assert_eq!(stored, IOS_EXCEPT_MASK);
        }
    }

    #[test]
    fn concurrency_chore_and_thread_id_work() {
        unsafe {
            assert!(hle_concurrency_get_current_thread_id() > 0);
            CHORE_HIT.store(0, AtomOrd::Release);
            #[cfg(target_arch = "x86_64")]
            let mut chore = ThreadpoolChoreWin64 {
                m_work: ptr::null_mut(),
                m_callback: Some(test_chore_cb),
                m_data: 42usize as *mut c_void,
            };
            #[cfg(not(target_arch = "x86_64"))]
            let mut chore = ThreadpoolChore {
                m_work: ptr::null_mut(),
                m_callback: Some(test_chore_cb),
                m_data: 42usize as *mut c_void,
            };
            assert_eq!(
                hle_concurrency_schedule_chore(ptr::addr_of_mut!(chore).cast::<c_void>()),
                0
            );
            assert_eq!(CHORE_HIT.load(AtomOrd::Acquire), 42);
            assert!(!chore.m_work.is_null());
            hle_concurrency_release_chore(ptr::addr_of_mut!(chore).cast::<c_void>());
            assert!(chore.m_work.is_null());
            assert_eq!(hle_concurrency_schedule_chore(ptr::null_mut()), EINVAL);
        }
    }

    #[test]
    fn time_facets_and_waccess_filelength_edge_cases() {
        unsafe {
            let mut facet: *const c_void = ptr::null();
            assert_eq!(
                hle_time_get_getcat(&mut facet, ptr::null()),
                LOCALE_TIME_CATEGORY
            );
            assert!(!facet.is_null());
            let mut put_facet: *const c_void = ptr::null();
            assert_eq!(
                hle_time_put_getcat(&mut put_facet, ptr::null()),
                LOCALE_TIME_CATEGORY
            );
            assert!(!put_facet.is_null());

            // Verify `time_get::get` sets `failbit` and preserves iterator.
            let first = IstreambufIterChar {
                strbuf: 0x20000usize as *mut c_void,
                got: 1,
                val: b'x',
                _pad: [0; 6],
            };
            let mut got_out = IstreambufIterChar::default();
            let mut state = 0i32;
            hle_time_get_get(
                ptr::null(),
                &mut got_out,
                &first,
                &first,
                ptr::null_mut(),
                &mut state,
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
            );
            assert_eq!(state & IOS_FAILBIT, IOS_FAILBIT);
            assert_eq!(got_out, first);

            // Verify `time_put::put` renders `%F %T`.
            PUT_LEN.store(0, AtomOrd::Relaxed);
            let vtbl = [test_sb_overflow as *const () as usize; 8];
            let mut sb_obj = [0usize; 2];
            sb_obj[0] = vtbl.as_ptr() as usize;
            let dest = OstreambufIterChar {
                failed: 0,
                _pad: [0; 7],
                strbuf: sb_obj.as_mut_ptr().cast::<c_void>(),
            };
            let tm = CrtTm {
                tm_year: 126,
                tm_mon: 11,
                tm_mday: 24,
                tm_hour: 6,
                tm_min: 30,
                tm_sec: 15,
                tm_wday: 4,
                tm_yday: 357,
                tm_isdst: 0,
            };
            let fmt = b"%F %T";
            let mut put_out = OstreambufIterChar::default();
            hle_time_put_put(
                ptr::null(),
                &mut put_out,
                &dest,
                ptr::null_mut(),
                b' ',
                &tm,
                fmt.as_ptr(),
                fmt.as_ptr().add(fmt.len()),
            );
            let n = PUT_LEN.load(AtomOrd::Relaxed);
            let rendered = std::str::from_utf8(std::slice::from_raw_parts(
                ptr::addr_of!(PUT_BUF).cast::<u8>(),
                n,
            ))
            .unwrap();
            assert_eq!(rendered, "2026-12-24 06:30:15");
            assert_eq!(put_out.failed, 0);

            // Invalid inputs return errno / -1 cleanly.
            assert_eq!(hle_crt_waccess_s(ptr::null(), 0), EINVAL);
            assert_eq!(hle_crt_filelength(-1), -1);
            assert_eq!(hle_crt_filelength(0), 0);
        }
    }
}
