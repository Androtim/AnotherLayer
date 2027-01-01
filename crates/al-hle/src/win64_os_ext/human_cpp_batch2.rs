//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch2`) closing MSVC C++ iostream/locale
//! ABI, WLDAP32 ordinal forwarding, timer-queue, string-copy, NUMA mask, and UNC-path gaps surfaced
//! while bringing up established human-written permissive C, C++, and 3D desktop applications on
//! Linux Wayland for Entry #369:
//! - `SHADERed.exe` v1.5.6 (MIT, C++ Dear ImGui/SDL2/OpenGL)
//! - `tracy-profiler.exe` v0.15.1 (BSD-3-Clause, C++ Dear ImGui/OpenGL)
//! - `love.exe` 11.5 (Zlib, C++ SDL2/OpenGL/OpenAL/LuaJIT)
//! - `rerun.exe` 0.22.1 (MIT/Apache-2.0, 3D multimodal viewer)
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK and MSVC C++ Standard Library ABI documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::cli_batch9_ext;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;

const IOS_EOFBIT: i32 = 1;
const IOS_FAILBIT: i32 = 2;
const IOS_BADBIT: i32 = 4;

// MSVC x64 `ios_base` / `basic_ios<char>` field offsets (from `ios_base` subobject base).
const IOS_STATE_OFFSET: usize = 0x10;
const IOS_FMTFL_OFFSET: usize = 0x18;
const IOS_PREC_OFFSET: usize = 0x20;
const IOS_WIDE_OFFSET: usize = 0x28;
const BASIC_IOS_RDBUF_OFFSET: usize = 0x48;
const BASIC_IOS_TIE_OFFSET: usize = 0x50;
const BASIC_IOS_FILL_OFFSET: usize = 0x58;
const ISTREAM_GCOUNT_OFFSET: usize = 0x08;

const IOS_DEC: i32 = 0x0200;
const IOS_OCT: i32 = 0x0400;
const IOS_HEX: i32 = 0x0800;
const IOS_BASEFIELD: i32 = IOS_DEC | IOS_OCT | IOS_HEX;

const TIMER_HANDLE_BASE: usize = 0x5452_0001;
static NEXT_TIMER_HANDLE: AtomicUsize = AtomicUsize::new(TIMER_HANDLE_BASE);
static TIMER_STATES: OnceLock<Mutex<BTreeMap<usize, (u32, u32)>>> = OnceLock::new();

fn timer_states() -> &'static Mutex<BTreeMap<usize, (u32, u32)>> {
    TIMER_STATES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

// Static MSVC `locale::id` counters for `ctype<char>`, `collate<char>`,
// `ctype<wchar_t>`, and `collate<wchar_t>`.
static CTYPE_CHAR_ID: AtomicUsize = AtomicUsize::new(3);
static COLLATE_CHAR_ID: AtomicUsize = AtomicUsize::new(4);
static CTYPE_WCHAR_ID: AtomicUsize = AtomicUsize::new(5);
static COLLATE_WCHAR_ID: AtomicUsize = AtomicUsize::new(6);
static NEXT_LOCALE_ID: AtomicUsize = AtomicUsize::new(16);
static STD_BADOFF: i64 = -1;

// Static ASCII `ctype<char>` table (256 entries, MSVC `<xlocinfo>` mask values).
// _DIGIT=0x04, _UPPER=0x01, _LOWER=0x02, _SPACE=0x08, _PUNCT=0x10, _CONTROL=0x20, _BLANK=0x40, _HEX=0x80.
const fn build_ascii_ctype_table() -> [i16; 256] {
    let mut t = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut m = 0i16;
        if b < 0x20 || b == 0x7F {
            m |= 0x20; // _CONTROL
        }
        if b == b' ' || b == b'\t' {
            m |= 0x40 | 0x08; // _BLANK | _SPACE
        } else if b == b'\n' || b == b'\r' || b == 0x0B || b == 0x0C {
            m |= 0x08; // _SPACE
        }
        if b >= b'0' && b <= b'9' {
            m |= 0x04 | 0x80; // _DIGIT | _HEX
        }
        if b >= b'A' && b <= b'Z' {
            m |= 0x01; // _UPPER
            if b <= b'F' {
                m |= 0x80; // _HEX
            }
        }
        if b >= b'a' && b <= b'z' {
            m |= 0x02; // _LOWER
            if b <= b'f' {
                m |= 0x80; // _HEX
            }
        }
        if (b >= 0x21 && b <= 0x2F)
            || (b >= 0x3A && b <= 0x40)
            || (b >= 0x5B && b <= 0x60)
            || (b >= 0x7B && b <= 0x7E)
        {
            m |= 0x10; // _PUNCT
        }
        t[i] = m;
        i += 1;
    }
    t
}

pub(super) static ASCII_CTYPE_TABLE: [i16; 256] = build_ascii_ctype_table();

// MSVC `locale` / `facet` / `ctype` / `basic_streambuf` / `basic_ostream` static singletons.
// Using aligned `[AtomicUsize; N]` keeps Rust `Sync` satisfied with zero UB.
static FACET_VTABLE: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static STREAMBUF_VTABLE: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static LOCIMP_SINGLETON: [AtomicUsize; 12] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static LOCALE_SINGLETON: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static CTYPE_FACET_OBJ: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CTYPE_WCHAR_FACET_OBJ: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static STD_STREAMBUF_OBJ: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CERR_STREAMBUF_OBJ: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CIN_STREAMBUF_OBJ: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
const MAX_STD_STREAM_WRITE_BYTES: usize = 16 * 1024 * 1024;

/// Standard output stream backed by the built-in `std::cout` / `std::cerr` singletons.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StdStreamKind {
    Stdout,
    Stderr,
}

/// Returns which standard stream a `basic_streambuf<char>` pointer refers to,
/// or `None` for custom buffers such as `std::stringstream` or `std::filebuf`.
#[inline]
pub fn std_streambuf_kind(sb: *const c_void) -> Option<StdStreamKind> {
    let addr = sb as usize;
    if addr == 0 {
        return None;
    }
    if addr == STD_STREAMBUF_OBJ.as_ptr() as usize {
        Some(StdStreamKind::Stdout)
    } else if addr == CERR_STREAMBUF_OBJ.as_ptr() as usize {
        Some(StdStreamKind::Stderr)
    } else {
        None
    }
}

/// Returns which standard stream a `basic_ostream<char>` pointer refers to,
/// or `None` for custom output streams.
#[inline]
pub fn std_ostream_kind(stream: *const c_void) -> Option<StdStreamKind> {
    let addr = stream as usize;
    if addr == 0 {
        return None;
    }
    if addr == COUT_OBJ.as_ptr() as usize {
        Some(StdStreamKind::Stdout)
    } else if addr == CERR_OBJ.as_ptr() as usize {
        Some(StdStreamKind::Stderr)
    } else {
        None
    }
}

/// Writes `bytes` to host stdout or stderr and flushes immediately.
pub fn write_std_stream_bytes(kind: StdStreamKind, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let bounded = &bytes[..bytes.len().min(MAX_STD_STREAM_WRITE_BYTES)];
    use std::io::Write;
    match kind {
        StdStreamKind::Stdout => {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(bounded);
            let _ = out.flush();
        }
        StdStreamKind::Stderr => {
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(bounded);
            let _ = err.flush();
        }
    }
}

/// Flushes host stdout or stderr for a standard stream singleton.
pub fn flush_std_stream(kind: StdStreamKind) {
    use std::io::Write;
    match kind {
        StdStreamKind::Stdout => {
            let _ = std::io::stdout().flush();
        }
        StdStreamKind::Stderr => {
            let _ = std::io::stderr().flush();
        }
    }
}

/// Writes up to `count` bytes from a guest pointer if `sb` is a standard stream buffer.
///
/// # Safety
/// If `count > 0`, `buf` must be valid to read for `min(count, MAX_STD_STREAM_WRITE_BYTES)` bytes.
pub unsafe fn try_write_std_streambuf(sb: *const c_void, buf: *const u8, count: i64) -> bool {
    let Some(kind) = std_streambuf_kind(sb) else {
        return false;
    };
    if count <= 0 || !is_valid_ptr(buf) {
        return true;
    }
    let len = (count as usize).min(MAX_STD_STREAM_WRITE_BYTES);
    let bytes = unsafe { std::slice::from_raw_parts(buf, len) };
    write_std_stream_bytes(kind, bytes);
    true
}
// MSVC x64 virtual base table for `basic_ostream<char>`:
// offset 0 = 0 (self), offset 4 = 0x10 (offset to `basic_ios<char>` subobject).
static OSTREAM_VBTABLE: [i32; 2] = [0, 0x10];
static COUT_OBJ: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CERR_OBJ: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CIN_OBJ: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static SINGLETON_INIT: OnceLock<()> = OnceLock::new();
static C_LOCALE_NAME: &[u8] = b"C\0";
static EMPTY_CSTR: &[u8] = b"\0";
static CONSOLE_TITLE_LEN: AtomicI32 = AtomicI32::new(0);

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn set_last_error(code: u32) {
    super::default_os_ext()
        .godot_user32_batch6
        .set_last_error(code);
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb2_abi_fn {
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC STL signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC STL signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb2_abi_fn {
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC STL signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $body:block) => {
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC STL signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) $body
    };
}

fn ensure_singletons() {
    SINGLETON_INIT.get_or_init(|| {
        let noop = hle_noop as *const () as usize;
        let decref = hle_facet_decref as *const () as usize;
        FACET_VTABLE[0].store(noop, Ordering::Release);
        FACET_VTABLE[1].store(noop, Ordering::Release);
        FACET_VTABLE[2].store(decref, Ordering::Release);
        for slot in &FACET_VTABLE[3..] {
            slot.store(noop, Ordering::Release);
        }

        let sb_noop = hle_noop as *const () as usize;
        for slot in &STREAMBUF_VTABLE {
            slot.store(sb_noop, Ordering::Release);
        }
        STREAMBUF_VTABLE[3].store(hle_sb_overflow as *const () as usize, Ordering::Release);
        STREAMBUF_VTABLE[4].store(hle_sb_pbackfail as *const () as usize, Ordering::Release);
        STREAMBUF_VTABLE[6].store(hle_sb_underflow as *const () as usize, Ordering::Release);
        STREAMBUF_VTABLE[9].store(hle_sb_xsputn as *const () as usize, Ordering::Release);
        STREAMBUF_VTABLE[12].store(hle_sb_sync as *const () as usize, Ordering::Release);

        let fvtbl = FACET_VTABLE.as_ptr() as usize;
        LOCIMP_SINGLETON[0].store(fvtbl, Ordering::Release);
        LOCIMP_SINGLETON[1].store(1, Ordering::Release); // _Refs
        LOCIMP_SINGLETON[5].store(C_LOCALE_NAME.as_ptr() as usize, Ordering::Release);

        LOCALE_SINGLETON[0].store(LOCIMP_SINGLETON.as_ptr() as usize, Ordering::Release);

        // `ctype<char>` layout: vftable, _Refs, _Ctype._Page, _Ctype._Table, _Ctype._Delfl
        CTYPE_FACET_OBJ[0].store(fvtbl, Ordering::Release);
        CTYPE_FACET_OBJ[1].store(1, Ordering::Release);
        CTYPE_FACET_OBJ[2].store(0, Ordering::Release);
        CTYPE_FACET_OBJ[3].store(ASCII_CTYPE_TABLE.as_ptr() as usize, Ordering::Release);
        CTYPE_FACET_OBJ[4].store(0, Ordering::Release);

        // `ctype<wchar_t>` layout: mirrors `ctype<char>` with the shared MSVC mask table.
        CTYPE_WCHAR_FACET_OBJ[0].store(fvtbl, Ordering::Release);
        CTYPE_WCHAR_FACET_OBJ[1].store(1, Ordering::Release);
        CTYPE_WCHAR_FACET_OBJ[2].store(0, Ordering::Release);
        CTYPE_WCHAR_FACET_OBJ[3].store(ASCII_CTYPE_TABLE.as_ptr() as usize, Ordering::Release);
        CTYPE_WCHAR_FACET_OBJ[4].store(0, Ordering::Release);

        STD_STREAMBUF_OBJ[0].store(STREAMBUF_VTABLE.as_ptr() as usize, Ordering::Release);
        STD_STREAMBUF_OBJ[13].store(LOCALE_SINGLETON.as_ptr() as usize, Ordering::Release);
        CERR_STREAMBUF_OBJ[0].store(STREAMBUF_VTABLE.as_ptr() as usize, Ordering::Release);
        CERR_STREAMBUF_OBJ[13].store(LOCALE_SINGLETON.as_ptr() as usize, Ordering::Release);
        CIN_STREAMBUF_OBJ[0].store(STREAMBUF_VTABLE.as_ptr() as usize, Ordering::Release);
        CIN_STREAMBUF_OBJ[13].store(LOCALE_SINGLETON.as_ptr() as usize, Ordering::Release);

        init_std_ostream(&COUT_OBJ, &STD_STREAMBUF_OBJ);
        init_std_ostream(&CERR_OBJ, &CERR_STREAMBUF_OBJ);
        init_std_ostream(&CIN_OBJ, &CIN_STREAMBUF_OBJ);
        CIN_OBJ[1].store(0, Ordering::Release); // `_Chcount`
        CIN_OBJ[12].store(COUT_OBJ.as_ptr() as usize, Ordering::Release); // tie `cin` -> `cout`
    });
}

fn init_std_ostream(obj: &[AtomicUsize; 16], sb: &[AtomicUsize; 16]) {
    // offset 0x00: vbptr -> [0, 0x10]
    obj[0].store(OSTREAM_VBTABLE.as_ptr() as usize, Ordering::Release);
    // offset 0x10 (slot 2): `ios_base` vftable
    obj[2].store(FACET_VTABLE.as_ptr() as usize, Ordering::Release);
    // offset 0x20 (slot 4): `_Mystate = 0` (goodbit), `_Except = 0`
    obj[4].store(0, Ordering::Release);
    // offset 0x28 (slot 5): `_Fmtfl = skipws | dec` (0x201)
    obj[5].store(0x201, Ordering::Release);
    // offset 0x30 (slot 6): `_Prec = 6`
    obj[6].store(6, Ordering::Release);
    // offset 0x38 (slot 7): `_Wide = 0`
    obj[7].store(0, Ordering::Release);
    // offset 0x50 (slot 10): `_Ploc`
    obj[10].store(LOCALE_SINGLETON.as_ptr() as usize, Ordering::Release);
    // offset 0x58 (slot 11): `_Mystrbuf`
    obj[11].store(sb.as_ptr() as usize, Ordering::Release);
    // offset 0x60 (slot 12): `_Tiestr = null`
    obj[12].store(0, Ordering::Release);
    // offset 0x68 (slot 13): `_Fillch = ' '`
    obj[13].store(b' ' as usize, Ordering::Release);
}

#[inline]
unsafe fn ios_base_from_stream(stream: *mut c_void) -> *mut u8 {
    if !is_valid_mut_ptr(stream) {
        return ptr::null_mut();
    }
    let vbptr = unsafe { ptr::read_unaligned(stream.cast::<*const i32>()) };
    if is_valid_ptr(vbptr) {
        let off = unsafe { ptr::read_unaligned(vbptr.add(1)) };
        if (0..=0x200).contains(&off) {
            return unsafe { stream.cast::<u8>().add(off as usize) };
        }
    }
    unsafe { stream.cast::<u8>().add(0x10) }
}

#[inline]
unsafe fn set_stream_state_bits(stream: *mut c_void, bits: i32) {
    let ios = unsafe { ios_base_from_stream(stream) };
    if is_valid_mut_ptr(ios) {
        let p = unsafe { ios.add(IOS_STATE_OFFSET).cast::<i32>() };
        let cur = unsafe { ptr::read_unaligned(p) };
        unsafe { ptr::write_unaligned(p, cur | bits) };
    }
}

#[inline]
pub(super) unsafe fn read_indirect_char_ptr(this: *const c_void, slot_offset: usize) -> *mut u8 {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    let pp =
        unsafe { ptr::read_unaligned(this.cast::<u8>().add(slot_offset).cast::<*mut *mut u8>()) };
    if is_valid_ptr(pp) {
        unsafe { ptr::read_unaligned(pp) }
    } else {
        ptr::null_mut()
    }
}

#[inline]
pub(super) unsafe fn read_indirect_end_ptr(
    this: *const c_void,
    ptr_slot_offset: usize,
    count_slot_offset: usize,
) -> *mut u8 {
    let next = unsafe { read_indirect_char_ptr(this, ptr_slot_offset) };
    if !is_valid_ptr(next) {
        return ptr::null_mut();
    }
    let pc = unsafe {
        ptr::read_unaligned(
            this.cast::<u8>()
                .add(count_slot_offset)
                .cast::<*const i32>(),
        )
    };
    if is_valid_ptr(pc) {
        let cnt = unsafe { ptr::read_unaligned(pc) };
        if cnt >= 0 {
            return unsafe { next.add(cnt as usize) };
        }
    }
    next
}

// ---- Generic safe callbacks ----

hcb2_abi_fn!(hle_noop() {});

hcb2_abi_fn!(hle_facet_decref(_this: *mut c_void) -> *mut c_void {
    ptr::null_mut()
});

hcb2_abi_fn!(hle_sb_overflow(this: *mut c_void, ch: i32) -> i32 {
    if let Some(kind) = std_streambuf_kind(this) {
        if (0..=255).contains(&ch) {
            write_std_stream_bytes(kind, &[ch as u8]);
        }
    }
    ch
});

hcb2_abi_fn!(hle_sb_pbackfail(_this: *mut c_void, _ch: i32) -> i32 {
    -1
});

hcb2_abi_fn!(hle_sb_underflow(_this: *mut c_void) -> i32 {
    -1
});

hcb2_abi_fn!(hle_sb_xsputn(this: *mut c_void, buf: *const u8, count: i64) -> i64 {
    let _ = unsafe { try_write_std_streambuf(this, buf, count) };
    count.max(0)
});

hcb2_abi_fn!(hle_sb_sync(this: *mut c_void) -> i32 {
    if let Some(kind) = std_streambuf_kind(this) {
        flush_std_stream(kind);
    }
    0
});

hcb2_abi_fn!(hle_smanip_setprec(ios: *mut u8, val: i64) {
    if is_valid_mut_ptr(ios) {
        unsafe { ptr::write_unaligned(ios.add(IOS_PREC_OFFSET).cast::<i64>(), val) };
    }
});

hcb2_abi_fn!(hle_smanip_setw(ios: *mut u8, val: i64) {
    if is_valid_mut_ptr(ios) {
        unsafe { ptr::write_unaligned(ios.add(IOS_WIDE_OFFSET).cast::<i64>(), val) };
    }
});

hcb2_abi_fn!(hle_smanip_setbase(ios: *mut u8, base: i32) {
    if is_valid_mut_ptr(ios) {
        let bits = match base {
            8 => IOS_OCT,
            10 => IOS_DEC,
            16 => IOS_HEX,
            _ => 0,
        };
        let p = unsafe { ios.add(IOS_FMTFL_OFFSET).cast::<i32>() };
        let old = unsafe { ptr::read_unaligned(p) };
        unsafe { ptr::write_unaligned(p, (old & !IOS_BASEFIELD) | bits) };
    }
});

// ---- 1. MSVC `msvcp140.dll` locale, `_Locinfo`, `_Yarn`, `ctype`, `collate` ----

hcb2_abi_fn!(pub hle_locinfo_ctor_cat(
    this: *mut u8,
    _cat: i32,
    _name: *const u8,
) -> *mut u8 {
    if is_valid_mut_ptr(this) {
        // MSVC x64 `std::_Locinfo` is 0x68 bytes; clearing 0x80 overwrites caller stack cookies.
        unsafe { ptr::write_bytes(this, 0, 0x68) };
    }
    this
});

hcb2_abi_fn!(pub hle_locinfo_ctor_name(
    this: *mut u8,
    _name: *const u8,
) -> *mut u8 {
    if is_valid_mut_ptr(this) {
        // MSVC x64 `std::_Locinfo` is 0x68 bytes; clearing 0x80 overwrites caller stack cookies.
        unsafe { ptr::write_bytes(this, 0, 0x68) };
    }
    this
});

hcb2_abi_fn!(pub hle_locinfo_dtor(_this: *mut c_void) {});

hcb2_abi_fn!(pub hle_locinfo_getcoll(
    _this: *const c_void,
    ret_collvec: *mut [usize; 2],
) -> *mut [usize; 2] {
    if is_valid_mut_ptr(ret_collvec) {
        unsafe { ptr::write_unaligned(ret_collvec, [0, 0]) };
    }
    ret_collvec
});

hcb2_abi_fn!(pub hle_locinfo_getname(_this: *const c_void) -> *const u8 {
    C_LOCALE_NAME.as_ptr()
});

hcb2_abi_fn!(pub hle_facet_ctor(this: *mut usize, refs: usize) -> *mut usize {
    ensure_singletons();
    if is_valid_mut_ptr(this) {
        unsafe {
            ptr::write_unaligned(this, FACET_VTABLE.as_ptr() as usize);
            ptr::write_unaligned(this.add(1), refs);
        }
    }
    this
});

hcb2_abi_fn!(pub hle_facet_dtor(_this: *mut c_void) {});

hcb2_abi_fn!(pub hle_facet_incref(this: *mut usize) {
    if is_valid_mut_ptr(this) {
        unsafe {
            let p = this.add(1);
            let cur = ptr::read_unaligned(p);
            ptr::write_unaligned(p, cur.saturating_add(1));
        }
    }
});

hcb2_abi_fn!(pub hle_facet_decref_obj(this: *mut usize) -> *mut c_void {
    if is_valid_mut_ptr(this) {
        unsafe {
            let p = this.add(1);
            let cur = ptr::read_unaligned(p);
            if cur > 1 {
                ptr::write_unaligned(p, cur - 1);
                return ptr::null_mut();
            }
            ptr::write_unaligned(p, 0);
        }
    }
    ptr::null_mut()
});

hcb2_abi_fn!(pub hle_locale_id_to_usize(this: *mut usize) -> usize {
    if is_valid_mut_ptr(this) {
        unsafe {
            let mut id = ptr::read_unaligned(this);
            if id == 0 {
                id = NEXT_LOCALE_ID.fetch_add(1, Ordering::Relaxed);
                ptr::write_unaligned(this, id);
            }
            return id;
        }
    }
    1
});

hcb2_abi_fn!(pub hle_locale_init(_do_global: u8) -> *mut c_void {
    ensure_singletons();
    LOCIMP_SINGLETON.as_ptr() as *mut c_void
});

hcb2_abi_fn!(pub hle_locimp_new(_transparent: u8) -> *mut c_void {
    ensure_singletons();
    LOCIMP_SINGLETON.as_ptr() as *mut c_void
});

hcb2_abi_fn!(pub hle_locimp_makeloc(
    _lobj: *const c_void,
    _cat: i32,
    ptrimp: *mut c_void,
    _ptrloc: *const c_void,
) -> *mut c_void {
    ensure_singletons();
    if is_valid_mut_ptr(ptrimp) {
        ptrimp
    } else {
        LOCIMP_SINGLETON.as_ptr() as *mut c_void
    }
});

hcb2_abi_fn!(pub hle_yarn_assign(this: *mut usize, s: *const u8) -> *mut usize {
    if is_valid_mut_ptr(this) {
        let val = if is_valid_ptr(s) {
            s as usize
        } else {
            EMPTY_CSTR.as_ptr() as usize
        };
        unsafe {
            ptr::write_unaligned(this, val);
            ptr::write_unaligned(this.add(1), 0);
        }
    }
    this
});

hcb2_abi_fn!(pub hle_yarn_c_str(this: *const usize) -> *const u8 {
    if is_valid_ptr(this) {
        let p = unsafe { ptr::read_unaligned(this) as *const u8 };
        if is_valid_ptr(p) {
            return p;
        }
    }
    EMPTY_CSTR.as_ptr()
});

hcb2_abi_fn!(pub hle_ctype_getcat(
    p_facet: *mut *const c_void,
    _loc: *const c_void,
) -> usize {
    ensure_singletons();
    if is_valid_mut_ptr(p_facet) {
        let cur = unsafe { ptr::read_unaligned(p_facet) };
        if cur.is_null() {
            unsafe { ptr::write_unaligned(p_facet, CTYPE_FACET_OBJ.as_ptr() as *const c_void) };
        }
    }
    CTYPE_CHAR_ID.load(Ordering::Acquire)
});

hcb2_abi_fn!(pub hle_ctype_tolower_ch(_this: *const c_void, ch: i8) -> i8 {
    (ch as u8).to_ascii_lowercase() as i8
});

hcb2_abi_fn!(pub hle_ctype_tolower_range(
    _this: *const c_void,
    first: *mut u8,
    last: *const u8,
) -> *const u8 {
    if is_valid_mut_ptr(first) && is_valid_ptr(last) && (last as usize) >= (first as usize) {
        let len = ((last as usize) - (first as usize)).min(65536);
        for i in 0..len {
            unsafe {
                let p = first.add(i);
                let b = ptr::read_unaligned(p);
                ptr::write_unaligned(p, b.to_ascii_lowercase());
            }
        }
    }
    last
});

hcb2_abi_fn!(pub hle_strcoll(
    first1: *const u8,
    last1: *const u8,
    first2: *const u8,
    last2: *const u8,
    _coll: *const c_void,
) -> i32 {
    if !is_valid_ptr(first1)
        || !is_valid_ptr(last1)
        || !is_valid_ptr(first2)
        || !is_valid_ptr(last2)
    {
        return 0;
    }
    let len1 = (last1 as usize).saturating_sub(first1 as usize).min(65536);
    let len2 = (last2 as usize).saturating_sub(first2 as usize).min(65536);
    let s1 = unsafe { std::slice::from_raw_parts(first1, len1) };
    let s2 = unsafe { std::slice::from_raw_parts(first2, len2) };
    match s1.cmp(s2) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
});

hcb2_abi_fn!(pub hle_strxfrm(
    dest_first: *mut u8,
    dest_last: *mut u8,
    src_first: *const u8,
    src_last: *const u8,
    _coll: *const c_void,
) -> usize {
    if !is_valid_ptr(src_first) || !is_valid_ptr(src_last) {
        return 0;
    }
    let src_len = (src_last as usize)
        .saturating_sub(src_first as usize)
        .min(65536);
    if is_valid_mut_ptr(dest_first) && is_valid_mut_ptr(dest_last) {
        let cap = (dest_last as usize).saturating_sub(dest_first as usize);
        let n = src_len.min(cap);
        unsafe { ptr::copy_nonoverlapping(src_first, dest_first, n) };
    }
    src_len
});

fn wchar_ctype_mask(ch: u16) -> i16 {
    if ch < 0x80 {
        return ASCII_CTYPE_TABLE[ch as usize];
    }
    let Some(c) = char::from_u32(ch as u32) else {
        return 0;
    };
    let mut mask = 0i16;
    if c.is_control() {
        mask |= 0x20;
    }
    if c.is_whitespace() {
        mask |= 0x08;
    }
    if c.is_uppercase() {
        mask |= 0x01;
    }
    if c.is_lowercase() {
        mask |= 0x02;
    }
    if c.is_ascii_digit() {
        mask |= 0x04;
    }
    mask
}

fn wchar_to_lower_bmp(ch: u16) -> u16 {
    if ch < 0x80 {
        return (ch as u8).to_ascii_lowercase() as u16;
    }
    let Some(c) = char::from_u32(ch as u32) else {
        return ch;
    };
    let mut iter = c.to_lowercase();
    match (iter.next(), iter.next()) {
        (Some(lc), None) if (lc as u32) <= u16::MAX as u32 => lc as u16,
        _ => ch,
    }
}

hcb2_abi_fn!(pub hle_ctype_w_getcat(
    p_facet: *mut *const c_void,
    _loc: *const c_void,
) -> usize {
    ensure_singletons();
    if is_valid_mut_ptr(p_facet) {
        let cur = unsafe { ptr::read_unaligned(p_facet) };
        if cur.is_null() {
            unsafe {
                ptr::write_unaligned(p_facet, CTYPE_WCHAR_FACET_OBJ.as_ptr() as *const c_void);
            }
        }
    }
    CTYPE_WCHAR_ID.load(Ordering::Acquire)
});

hcb2_abi_fn!(pub hle_ctype_w_is(_this: *const c_void, mask: i16, ch: u16) -> u8 {
    u8::from((wchar_ctype_mask(ch) & mask) != 0)
});

hcb2_abi_fn!(pub hle_ctype_w_tolower_ch(_this: *const c_void, ch: u16) -> u16 {
    wchar_to_lower_bmp(ch)
});

hcb2_abi_fn!(pub hle_ctype_w_tolower_range(
    _this: *const c_void,
    first: *mut u16,
    last: *const u16,
) -> *const u16 {
    if is_valid_mut_ptr(first) && is_valid_ptr(last) && (last as usize) >= (first as usize) {
        let byte_len = (last as usize).saturating_sub(first as usize);
        let len = (byte_len / std::mem::size_of::<u16>()).min(65536);
        for i in 0..len {
            unsafe {
                let p = first.add(i);
                let ch = ptr::read_unaligned(p);
                ptr::write_unaligned(p, wchar_to_lower_bmp(ch));
            }
        }
    }
    last
});

hcb2_abi_fn!(pub hle_wcscoll(
    first1: *const u16,
    last1: *const u16,
    first2: *const u16,
    last2: *const u16,
    _coll: *const c_void,
) -> i32 {
    if !is_valid_ptr(first1)
        || !is_valid_ptr(last1)
        || !is_valid_ptr(first2)
        || !is_valid_ptr(last2)
    {
        return 0;
    }
    let len1 = ((last1 as usize).saturating_sub(first1 as usize) / std::mem::size_of::<u16>())
        .min(65536);
    let len2 = ((last2 as usize).saturating_sub(first2 as usize) / std::mem::size_of::<u16>())
        .min(65536);
    for i in 0..len1.min(len2) {
        let a = unsafe { ptr::read_unaligned(first1.add(i)) };
        let b = unsafe { ptr::read_unaligned(first2.add(i)) };
        if a < b {
            return -1;
        }
        if a > b {
            return 1;
        }
    }
    match len1.cmp(&len2) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
});

hcb2_abi_fn!(pub hle_wcsxfrm(
    dest_first: *mut u16,
    dest_last: *mut u16,
    src_first: *const u16,
    src_last: *const u16,
    _coll: *const c_void,
) -> usize {
    if !is_valid_ptr(src_first) || !is_valid_ptr(src_last) {
        return 0;
    }
    let src_len = ((src_last as usize).saturating_sub(src_first as usize)
        / std::mem::size_of::<u16>())
    .min(65536);
    if is_valid_mut_ptr(dest_first) && is_valid_mut_ptr(dest_last) {
        let cap = (dest_last as usize).saturating_sub(dest_first as usize)
            / std::mem::size_of::<u16>();
        let n = src_len.min(cap);
        for i in 0..n {
            unsafe {
                let ch = ptr::read_unaligned(src_first.add(i));
                ptr::write_unaligned(dest_first.add(i), ch);
            }
        }
    }
    src_len
});

hcb2_abi_fn!(pub hle_crt_lc_map_string_a(
    _locale_name: *const u16,
    dw_map_flags: u32,
    src: *const u8,
    cch_src: i32,
    dest: *mut u8,
    cch_dest: i32,
    _code_page: u32,
    _b_error: i32,
) -> i32 {
    if !is_valid_ptr(src) {
        return 0;
    }
    let len = if cch_src < 0 {
        let mut n = 0usize;
        while n < 4096 {
            if unsafe { ptr::read_unaligned(src.add(n)) } == 0 {
                break;
            }
            n += 1;
        }
        n + 1
    } else {
        (cch_src as usize).min(65536)
    };
    if cch_dest == 0 || !is_valid_mut_ptr(dest) {
        return len as i32;
    }
    let n = len.min(cch_dest.max(0) as usize);
    let lower = (dw_map_flags & 0x0000_0100) != 0; // LCMAP_LOWERCASE
    let upper = (dw_map_flags & 0x0000_0200) != 0; // LCMAP_UPPERCASE
    for i in 0..n {
        let b = unsafe { ptr::read_unaligned(src.add(i)) };
        let mapped = if lower {
            b.to_ascii_lowercase()
        } else if upper {
            b.to_ascii_uppercase()
        } else {
            b
        };
        unsafe { ptr::write_unaligned(dest.add(i), mapped) };
    }
    n as i32
});

hcb2_abi_fn!(pub hle_fiopen_w(
    _filename: *const u16,
    _mode: i32,
    _prot: i32,
) -> *mut c_void {
    ptr::null_mut()
});

hcb2_abi_fn!(pub hle_xinvalid_argument(_msg: *const u8) {});
hcb2_abi_fn!(pub hle_xregex_error(_code: i32) {});
hcb2_abi_fn!(pub hle_xruntime_error(_msg: *const u8) {});

// ---- 2. `ios_base`, `basic_ios`, `basic_streambuf`, `basic_istream`, `basic_ostream` ----

hcb2_abi_fn!(pub hle_ios_base_operator_bool(this: *const u8) -> u8 {
    if !is_valid_ptr(this) {
        return 0;
    }
    let state = unsafe { ptr::read_unaligned(this.add(IOS_STATE_OFFSET).cast::<i32>()) };
    u8::from((state & (IOS_FAILBIT | IOS_BADBIT)) == 0)
});

hcb2_abi_fn!(pub hle_ios_base_eof(this: *const u8) -> u8 {
    if !is_valid_ptr(this) {
        return 1;
    }
    let state = unsafe { ptr::read_unaligned(this.add(IOS_STATE_OFFSET).cast::<i32>()) };
    u8::from((state & IOS_EOFBIT) != 0)
});

hcb2_abi_fn!(pub hle_ios_base_good(this: *const u8) -> u8 {
    if !is_valid_ptr(this) {
        return 0;
    }
    let state = unsafe { ptr::read_unaligned(this.add(IOS_STATE_OFFSET).cast::<i32>()) };
    u8::from(state == 0)
});

hcb2_abi_fn!(pub hle_ios_base_getloc(
    _this: *const c_void,
    ret_locale: *mut [usize; 2],
) -> *mut [usize; 2] {
    ensure_singletons();
    if is_valid_mut_ptr(ret_locale) {
        let locimp = LOCIMP_SINGLETON.as_ptr() as usize;
        unsafe { ptr::write_unaligned(ret_locale, [locimp, locimp]) };
    }
    ret_locale
});

hcb2_abi_fn!(pub hle_basic_ios_widen(this: *const u8, ch: i8) -> i8 {
    let _ = this;
    ch
});

hcb2_abi_fn!(pub hle_std_setprecision(
    ret_smanip: *mut [usize; 2],
    prec: i64,
) -> *mut [usize; 2] {
    if is_valid_mut_ptr(ret_smanip) {
        unsafe {
            ptr::write_unaligned(
                ret_smanip,
                [hle_smanip_setprec as *const () as usize, prec as usize],
            );
        }
    }
    ret_smanip
});

hcb2_abi_fn!(pub hle_std_setw(
    ret_smanip: *mut [usize; 2],
    width: i64,
) -> *mut [usize; 2] {
    if is_valid_mut_ptr(ret_smanip) {
        unsafe {
            ptr::write_unaligned(
                ret_smanip,
                [hle_smanip_setw as *const () as usize, width as usize],
            );
        }
    }
    ret_smanip
});

hcb2_abi_fn!(pub hle_std_setbase(
    ret_smanip: *mut [usize; 2],
    base: i32,
) -> *mut [usize; 2] {
    if is_valid_mut_ptr(ret_smanip) {
        unsafe {
            ptr::write_unaligned(
                ret_smanip,
                [
                    hle_smanip_setbase as *const () as usize,
                    (base as u32) as usize,
                ],
            );
        }
    }
    ret_smanip
});

hcb2_abi_fn!(pub hle_basic_ios_fill(this: *const u8) -> i8 {
    if !is_valid_ptr(this) {
        return b' ' as i8;
    }
    unsafe { ptr::read_unaligned(this.add(BASIC_IOS_FILL_OFFSET).cast::<i8>()) }
});

hcb2_abi_fn!(pub hle_basic_ios_rdbuf(this: *const u8) -> *mut c_void {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    unsafe { ptr::read_unaligned(this.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>()) }
});

hcb2_abi_fn!(pub hle_basic_ios_tie(this: *const u8) -> *mut c_void {
    if !is_valid_ptr(this) {
        return ptr::null_mut();
    }
    unsafe { ptr::read_unaligned(this.add(BASIC_IOS_TIE_OFFSET).cast::<*mut c_void>()) }
});

hcb2_abi_fn!(pub hle_ios_base_flags(this: *const u8) -> i32 {
    if !is_valid_ptr(this) {
        return 0;
    }
    unsafe { ptr::read_unaligned(this.add(IOS_FMTFL_OFFSET).cast::<i32>()) }
});

hcb2_abi_fn!(pub hle_ios_base_setf(this: *mut u8, newfmt: i32, mask: i32) -> i32 {
    if !is_valid_mut_ptr(this) {
        return 0;
    }
    let p = unsafe { this.add(IOS_FMTFL_OFFSET).cast::<i32>() };
    let old = unsafe { ptr::read_unaligned(p) };
    unsafe { ptr::write_unaligned(p, (old & !mask) | (newfmt & mask)) };
    old
});

hcb2_abi_fn!(pub hle_ios_base_unsetf(this: *mut u8, mask: i32) {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let p = unsafe { this.add(IOS_FMTFL_OFFSET).cast::<i32>() };
    let old = unsafe { ptr::read_unaligned(p) };
    unsafe { ptr::write_unaligned(p, old & !mask) };
});

hcb2_abi_fn!(pub hle_ios_base_width_get(this: *const u8) -> i64 {
    if !is_valid_ptr(this) {
        return 0;
    }
    unsafe { ptr::read_unaligned(this.add(IOS_WIDE_OFFSET).cast::<i64>()) }
});

hcb2_abi_fn!(pub hle_ios_base_width_set(this: *mut u8, new_width: i64) -> i64 {
    if !is_valid_mut_ptr(this) {
        return 0;
    }
    let p = unsafe { this.add(IOS_WIDE_OFFSET).cast::<i64>() };
    let old = unsafe { ptr::read_unaligned(p) };
    unsafe { ptr::write_unaligned(p, new_width) };
    old
});

#[inline]
unsafe fn write_sb_area(
    this: *mut c_void,
    ig_first_off: usize,
    ig_next_off: usize,
    ig_count_off: usize,
    first: *mut u8,
    next: *mut u8,
    last: *mut u8,
) {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let base = this.cast::<u8>();
    let pf = unsafe { ptr::read_unaligned(base.add(ig_first_off).cast::<*mut *mut u8>()) };
    let pn = unsafe { ptr::read_unaligned(base.add(ig_next_off).cast::<*mut *mut u8>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(ig_count_off).cast::<*mut i32>()) };
    if is_valid_mut_ptr(pf) {
        unsafe { ptr::write_unaligned(pf, first) };
    }
    if is_valid_mut_ptr(pn) {
        unsafe { ptr::write_unaligned(pn, next) };
    }
    if is_valid_mut_ptr(pc) {
        let count = if !last.is_null() && !next.is_null() && (last as usize) >= (next as usize) {
            ((last as usize) - (next as usize)).min(i32::MAX as usize) as i32
        } else {
            0
        };
        unsafe { ptr::write_unaligned(pc, count) };
    }
}

hcb2_abi_fn!(pub hle_sb_gbump(this: *mut c_void, count: i32) {
    if !is_valid_mut_ptr(this) {
        return;
    }
    let base = this.cast::<u8>();
    let pn = unsafe { ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>()) };
    let pc = unsafe { ptr::read_unaligned(base.add(0x50).cast::<*mut i32>()) };
    if is_valid_mut_ptr(pn) {
        let cur = unsafe { ptr::read_unaligned(pn) };
        if !cur.is_null() {
            unsafe { ptr::write_unaligned(pn, cur.wrapping_offset(count as isize)) };
        }
    }
    if is_valid_mut_ptr(pc) {
        let cur = unsafe { ptr::read_unaligned(pc) };
        unsafe { ptr::write_unaligned(pc, cur.wrapping_sub(count)) };
    }
});

hcb2_abi_fn!(pub hle_sb_setg(
    this: *mut c_void,
    first: *mut u8,
    next: *mut u8,
    last: *mut u8,
) {
    unsafe { write_sb_area(this, 0x18, 0x38, 0x50, first, next, last) };
});

hcb2_abi_fn!(pub hle_sb_setp2(this: *mut c_void, first: *mut u8, last: *mut u8) {
    unsafe { write_sb_area(this, 0x20, 0x40, 0x58, first, first, last) };
});

hcb2_abi_fn!(pub hle_sb_setp3(
    this: *mut c_void,
    first: *mut u8,
    next: *mut u8,
    last: *mut u8,
) {
    unsafe { write_sb_area(this, 0x20, 0x40, 0x58, first, next, last) };
});

hcb2_abi_fn!(pub hle_istream_get_char(this: *mut c_void, out_ch: *mut u8) -> *mut c_void {
    if is_valid_mut_ptr(this) {
        unsafe {
            ptr::write_unaligned(
                this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
                0,
            );
        }
        let ios = unsafe { ios_base_from_stream(this) };
        if is_valid_mut_ptr(ios) {
            let sb =
                unsafe { ptr::read_unaligned(ios.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut u8>()) };
            if is_valid_mut_ptr(sb) {
                let pn = unsafe { ptr::read_unaligned(sb.add(0x38).cast::<*mut *mut u8>()) };
                let pc = unsafe { ptr::read_unaligned(sb.add(0x50).cast::<*mut i32>()) };
                if is_valid_mut_ptr(pn) && is_valid_mut_ptr(pc) {
                    let cur = unsafe { ptr::read_unaligned(pn) };
                    let cnt = unsafe { ptr::read_unaligned(pc) };
                    if cnt > 0 && is_valid_mut_ptr(cur) {
                        let ch = unsafe { ptr::read_unaligned(cur) };
                        unsafe {
                            ptr::write_unaligned(pn, cur.add(1));
                            ptr::write_unaligned(pc, cnt - 1);
                            ptr::write_unaligned(
                                this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
                                1,
                            );
                        }
                        if is_valid_mut_ptr(out_ch) {
                            unsafe { ptr::write_unaligned(out_ch, ch) };
                        }
                        return this;
                    }
                }
            }
        }
    }
    unsafe { set_stream_state_bits(this, IOS_EOFBIT | IOS_FAILBIT) };
    this
});

hcb2_abi_fn!(pub hle_sb_eback(this: *const c_void) -> *mut u8 {
    unsafe { read_indirect_char_ptr(this, 0x18) }
});

hcb2_abi_fn!(pub hle_sb_gptr(this: *const c_void) -> *mut u8 {
    unsafe { read_indirect_char_ptr(this, 0x38) }
});

hcb2_abi_fn!(pub hle_sb_egptr(this: *const c_void) -> *mut u8 {
    unsafe { read_indirect_end_ptr(this, 0x38, 0x50) }
});

hcb2_abi_fn!(pub hle_sb_pbase(this: *const c_void) -> *mut u8 {
    unsafe { read_indirect_char_ptr(this, 0x20) }
});

hcb2_abi_fn!(pub hle_sb_pptr(this: *const c_void) -> *mut u8 {
    unsafe { read_indirect_char_ptr(this, 0x40) }
});

hcb2_abi_fn!(pub hle_sb_epptr(this: *const c_void) -> *mut u8 {
    unsafe { read_indirect_end_ptr(this, 0x40, 0x58) }
});

hcb2_abi_fn!(pub hle_sb_pninc(this: *mut c_void) -> *mut u8 {
    if !is_valid_mut_ptr(this) {
        return ptr::null_mut();
    }
    let pp = unsafe { ptr::read_unaligned(this.cast::<u8>().add(0x40).cast::<*mut *mut u8>()) };
    let pc = unsafe { ptr::read_unaligned(this.cast::<u8>().add(0x58).cast::<*mut i32>()) };
    if is_valid_mut_ptr(pp) && is_valid_mut_ptr(pc) {
        let cur = unsafe { ptr::read_unaligned(pp) };
        let cnt = unsafe { ptr::read_unaligned(pc) };
        if is_valid_mut_ptr(cur) && cnt > 0 {
            unsafe {
                ptr::write_unaligned(pp, cur.add(1));
                ptr::write_unaligned(pc, cnt - 1);
            }
            return cur;
        }
    }
    ptr::null_mut()
});

hcb2_abi_fn!(pub hle_sb_seekoff(
    _this: *mut c_void,
    ret_fpos: *mut [i64; 3],
    _off: i64,
    _way: i32,
    _mode: i32,
) -> *mut [i64; 3] {
    if is_valid_mut_ptr(ret_fpos) {
        unsafe { ptr::write_unaligned(ret_fpos, [0, -1, 0]) };
    }
    ret_fpos
});

hcb2_abi_fn!(pub hle_sb_seekpos(
    _this: *mut c_void,
    ret_fpos: *mut [i64; 3],
    _pos: *const [i64; 3],
    _mode: i32,
) -> *mut [i64; 3] {
    if is_valid_mut_ptr(ret_fpos) {
        unsafe { ptr::write_unaligned(ret_fpos, [0, -1, 0]) };
    }
    ret_fpos
});

hcb2_abi_fn!(pub hle_istream_vbase_dtor(_this: *mut c_void) {});
hcb2_abi_fn!(pub hle_ostream_vbase_dtor(_this: *mut c_void) {});

hcb2_abi_fn!(pub hle_istream_ext_i32(this: *mut c_void, out: *mut i32) -> *mut c_void {
    unsafe {
        if let (Some(val), _, true) =
            super::msvcp140_ext::istream_extract_uint_state(this, u64::MAX, true)
        {
            if is_valid_mut_ptr(out) {
                let clamped = if val < i64::from(i32::MIN) {
                    set_stream_state_bits(this, IOS_FAILBIT);
                    i32::MIN
                } else if val > i64::from(i32::MAX) {
                    set_stream_state_bits(this, IOS_FAILBIT);
                    i32::MAX
                } else {
                    val as i32
                };
                ptr::write_unaligned(out, clamped);
            }
        }
    }
    this
});

hcb2_abi_fn!(pub hle_istream_ext_u32(this: *mut c_void, out: *mut u32) -> *mut c_void {
    unsafe {
        if let (_, Some(val), true) =
            super::msvcp140_ext::istream_extract_uint_state(this, u64::from(u32::MAX), false)
        {
            if is_valid_mut_ptr(out) {
                ptr::write_unaligned(out, val as u32);
            }
        }
    }
    this
});

hcb2_abi_fn!(pub hle_istream_ext_f32(this: *mut c_void, out: *mut f32) -> *mut c_void {
    unsafe {
        if let Some(val) = super::msvcp140_ext::istream_extract_f64(this) {
            if is_valid_mut_ptr(out) {
                ptr::write_unaligned(out, val as f32);
            }
        }
    }
    this
});

hcb2_abi_fn!(pub hle_istream_get(this: *mut c_void) -> i32 {
    if is_valid_mut_ptr(this) {
        unsafe {
            ptr::write_unaligned(
                this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
                0,
            );
            let ios = super::msvcp140_ext::resolve_ios_from_stream(this);
            if is_valid_mut_ptr(ios) {
                let state_p = ios.add(0x10).cast::<i32>();
                let state = ptr::read_unaligned(state_p);
                let sb = ptr::read_unaligned(ios.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>());
                if state == 0 && is_valid_mut_ptr(sb) {
                    let ch = super::msvcp140_ext::streambuf_sbumpc(sb);
                    if ch != -1 {
                        ptr::write_unaligned(
                            this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
                            1,
                        );
                        return ch;
                    }
                }
            }
        }
    }
    unsafe { set_stream_state_bits(this, IOS_EOFBIT | IOS_FAILBIT) };
    -1
});

hcb2_abi_fn!(pub hle_istream_peek(this: *mut c_void) -> i32 {
    if is_valid_mut_ptr(this) {
        unsafe {
            ptr::write_unaligned(
                this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
                0,
            );
            let ios = super::msvcp140_ext::resolve_ios_from_stream(this);
            if is_valid_mut_ptr(ios) {
                let state_p = ios.add(0x10).cast::<i32>();
                let state = ptr::read_unaligned(state_p);
                let sb = ptr::read_unaligned(ios.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>());
                if state == 0 && is_valid_mut_ptr(sb) {
                    let ch = super::msvcp140_ext::streambuf_sgetc(sb);
                    if ch != -1 {
                        return ch;
                    }
                }
            }
        }
    }
    unsafe { set_stream_state_bits(this, IOS_EOFBIT) };
    -1
});

hcb2_abi_fn!(pub hle_istream_ignore(
    this: *mut c_void,
    _count: i64,
    _delim: i32,
) -> *mut c_void {
    this
});

hcb2_abi_fn!(pub hle_ostream_ins_i16(this: *mut c_void, v: i16) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_i64(this, i64::from(v)) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_u16(this: *mut c_void, v: u16) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_uint(this, u64::from(v), false) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_i32(this: *mut c_void, v: i32) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_i64(this, i64::from(v)) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_i64(this: *mut c_void, v: i64) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_i64(this, v) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_u64(this: *mut c_void, v: u64) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_uint(this, v, false) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_bool(this: *mut c_void, v: u8) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_uint(this, u64::from(v != 0), false) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_f32(this: *mut c_void, v: f32) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_f64(this, f64::from(v)) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_f64(this: *mut c_void, v: f64) -> *mut c_void {
    unsafe { super::msvcp140_ext::ostream_insert_f64(this, v) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_ptr(this: *mut c_void, v: *const c_void) -> *mut c_void {
    let s = format!("{:016X}", v as usize);
    unsafe { super::msvcp140_ext::ostream_insert_bytes(this, s.as_bytes()) };
    this
});
hcb2_abi_fn!(pub hle_ostream_ins_sb(this: *mut c_void, sb: *mut c_void) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    if !is_valid_mut_ptr(sb) {
        unsafe { set_stream_state_bits(this, IOS_BADBIT) };
        return this;
    }
    let std_kind = std_ostream_kind(this);
    let ios = unsafe { ios_base_from_stream(this) };
    if is_valid_mut_ptr(ios) {
        let state = unsafe { ptr::read_unaligned(ios.add(IOS_STATE_OFFSET).cast::<i32>()) };
        if state != 0 {
            return this;
        }
    }
    let dst_sb = if std_kind.is_some() {
        ptr::null_mut()
    } else if is_valid_mut_ptr(ios) {
        unsafe { ptr::read_unaligned(ios.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>()) }
    } else {
        ptr::null_mut()
    };
    if std_kind.is_none() && !is_valid_mut_ptr(dst_sb) {
        unsafe { set_stream_state_bits(this, IOS_BADBIT) };
        return this;
    }

    let mut inserted: usize = 0;
    let mut scratch = [0u8; 4096];
    let sb_base = sb.cast::<u8>();
    while inserted < MAX_STD_STREAM_WRITE_BYTES {
        let remaining = MAX_STD_STREAM_WRITE_BYTES - inserted;
        let ig_next = unsafe { ptr::read_unaligned(sb_base.add(0x38).cast::<*mut *mut u8>()) };
        let ig_count = unsafe { ptr::read_unaligned(sb_base.add(0x50).cast::<*mut i32>()) };
        if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
            let cur = unsafe { ptr::read_unaligned(ig_next) };
            let cnt = unsafe { ptr::read_unaligned(ig_count) };
            if cnt > 0 && is_valid_ptr(cur) {
                let chunk_len = (cnt as usize).min(scratch.len()).min(remaining);
                unsafe { ptr::copy_nonoverlapping(cur, scratch.as_mut_ptr(), chunk_len) };
                let written = if let Some(kind) = std_kind {
                    write_std_stream_bytes(kind, &scratch[..chunk_len]);
                    chunk_len
                } else {
                    let n = unsafe {
                        super::msvcp140_ext::hle_streambuf_sputn(
                            dst_sb,
                            scratch.as_ptr(),
                            chunk_len as i64,
                        )
                    };
                    if n <= 0 {
                        0
                    } else {
                        (n as usize).min(chunk_len)
                    }
                };
                if written > 0 {
                    // Re-read indirect slots in case dst_sb == sb triggered reallocation.
                    let ig_next_after =
                        unsafe { ptr::read_unaligned(sb_base.add(0x38).cast::<*mut *mut u8>()) };
                    let ig_count_after =
                        unsafe { ptr::read_unaligned(sb_base.add(0x50).cast::<*mut i32>()) };
                    if is_valid_mut_ptr(ig_next_after) && is_valid_mut_ptr(ig_count_after) {
                        let cur_after = unsafe { ptr::read_unaligned(ig_next_after) };
                        let cnt_after = unsafe { ptr::read_unaligned(ig_count_after) };
                        if is_valid_ptr(cur_after) && cnt_after >= written as i32 {
                            unsafe {
                                ptr::write_unaligned(ig_next_after, cur_after.add(written));
                                ptr::write_unaligned(ig_count_after, cnt_after - written as i32);
                            }
                        }
                    }
                    inserted += written;
                }
                if written < chunk_len {
                    unsafe { set_stream_state_bits(this, IOS_BADBIT) };
                    break;
                }
                continue;
            }
        }
        // Get area is empty: ask the source streambuf to refill via underflow().
        let peek = unsafe { super::msvcp140_ext::streambuf_sgetc(sb) };
        if peek == -1 {
            break;
        }
        if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
            let cnt_refilled = unsafe { ptr::read_unaligned(ig_count) };
            if cnt_refilled > 0 {
                continue;
            }
        }
        // Custom streambuf whose underflow() did not expose a contiguous get buffer.
        let ch = unsafe { super::msvcp140_ext::streambuf_sbumpc(sb) };
        if ch == -1 {
            break;
        }
        let byte = ch as u8;
        let written = if let Some(kind) = std_kind {
            write_std_stream_bytes(kind, &[byte]);
            1usize
        } else {
            let n = unsafe { super::msvcp140_ext::hle_streambuf_sputn(dst_sb, &byte, 1) };
            usize::from(n == 1)
        };
        if written == 0 {
            unsafe { set_stream_state_bits(this, IOS_BADBIT) };
            break;
        }
        inserted += 1;
    }
    if inserted == 0 {
        unsafe { set_stream_state_bits(this, IOS_FAILBIT) };
    }
    this
});

hcb2_abi_fn!(pub hle_ostream_ins_manip(
    this: *mut c_void,
    pf: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
) -> *mut c_void {
    if let Some(f) = pf {
        if (f as usize) >= MIN_VALID_GUEST_PTR {
            #[cfg(target_arch = "x86_64")]
            let typed: unsafe extern "win64" fn(*mut c_void) -> *mut c_void =
                unsafe { std::mem::transmute(f) };
            #[cfg(not(target_arch = "x86_64"))]
            let typed: unsafe extern "system" fn(*mut c_void) -> *mut c_void =
                unsafe { std::mem::transmute(f) };
            return unsafe { typed(this) };
        }
    }
    this
});

hcb2_abi_fn!(pub hle_ostream_ins_ios_manip(
    this: *mut c_void,
    pf: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
) -> *mut c_void {
    if let Some(f) = pf {
        if (f as usize) >= MIN_VALID_GUEST_PTR {
            let ios = unsafe { ios_base_from_stream(this).cast::<c_void>() };
            if is_valid_mut_ptr(ios) {
                #[cfg(target_arch = "x86_64")]
                let typed: unsafe extern "win64" fn(*mut c_void) -> *mut c_void =
                    unsafe { std::mem::transmute(f) };
                #[cfg(not(target_arch = "x86_64"))]
                let typed: unsafe extern "system" fn(*mut c_void) -> *mut c_void =
                    unsafe { std::mem::transmute(f) };
                let _ = unsafe { typed(ios) };
            }
        }
    }
    this
});

hcb2_abi_fn!(pub hle_ostream_put(this: *mut c_void, ch: i8) -> *mut c_void {
    if let Some(kind) = std_ostream_kind(this) {
        write_std_stream_bytes(kind, &[ch as u8]);
    }
    this
});

hcb2_abi_fn!(pub hle_ostream_tellp(
    _this: *mut c_void,
    ret_fpos: *mut [i64; 3],
) -> *mut [i64; 3] {
    if is_valid_mut_ptr(ret_fpos) {
        unsafe { ptr::write_unaligned(ret_fpos, [0, -1, 0]) };
    }
    ret_fpos
});

hcb2_abi_fn!(pub hle_ostream_write(
    this: *mut c_void,
    buf: *const u8,
    count: i64,
) -> *mut c_void {
    if count <= 0 || !is_valid_ptr(buf) {
        return this;
    }
    if let Some(kind) = std_ostream_kind(this) {
        let len = (count as usize).min(MAX_STD_STREAM_WRITE_BYTES);
        let bytes = unsafe { std::slice::from_raw_parts(buf, len) };
        write_std_stream_bytes(kind, bytes);
        return this;
    }
    if is_valid_mut_ptr(this) {
        unsafe {
            let vbtable = ptr::read_unaligned(this.cast::<*const i32>());
            if is_valid_ptr(vbtable) {
                let ios_off = ptr::read_unaligned(vbtable.add(1));
                if (0..=4096).contains(&ios_off) {
                    let ios_ptr = this.cast::<u8>().add(ios_off as usize);
                    let sb = ptr::read_unaligned(ios_ptr.add(0x48).cast::<*mut c_void>());
                    if is_valid_mut_ptr(sb) {
                        let _ = super::msvcp140_ext::hle_streambuf_sputn(sb, buf, count);
                    }
                }
            }
        }
    }
    this
});

hcb2_abi_fn!(pub hle_wostream_write(
    this: *mut c_void,
    _buf: *const u16,
    _count: i64,
) -> *mut c_void {
    this
});

// ---- 3. `kernel32.dll` timer queue, GlobalHandle, lstrcpy*, console title, NUMA ----

hcb2_abi_fn!(pub hle_create_timer_queue_timer(
    ph_new_timer: *mut *mut c_void,
    _timer_queue: *mut c_void,
    _callback: *const c_void,
    _parameter: *mut c_void,
    due_time: u32,
    period: u32,
    _flags: u32,
) -> i32 {
    if !is_valid_mut_ptr(ph_new_timer) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let handle = NEXT_TIMER_HANDLE.fetch_add(1, Ordering::Relaxed);
    timer_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, (due_time, period));
    unsafe { ptr::write_unaligned(ph_new_timer, handle as *mut c_void) };
    set_last_error(ERROR_SUCCESS);
    1
});

hcb2_abi_fn!(pub hle_change_timer_queue_timer(
    _timer_queue: *mut c_void,
    timer: *mut c_void,
    due_time: u32,
    period: u32,
) -> i32 {
    if timer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    timer_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(timer as usize, (due_time, period));
    set_last_error(ERROR_SUCCESS);
    1
});

hcb2_abi_fn!(pub hle_delete_timer_queue_timer(
    _timer_queue: *mut c_void,
    timer: *mut c_void,
    _completion_event: *mut c_void,
) -> i32 {
    if !timer.is_null() {
        timer_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(timer as usize));
    }
    set_last_error(ERROR_SUCCESS);
    1
});

hcb2_abi_fn!(pub hle_global_handle(p_mem: *const c_void) -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    p_mem as *mut c_void
});

hcb2_abi_fn!(pub hle_lstrcpy_a(dst: *mut u8, src: *const u8) -> *mut u8 {
    if !is_valid_mut_ptr(dst) || !is_valid_ptr(src) {
        return ptr::null_mut();
    }
    let mut i = 0usize;
    while i < 65535 {
        let b = unsafe { ptr::read_unaligned(src.add(i)) };
        unsafe { ptr::write_unaligned(dst.add(i), b) };
        if b == 0 {
            break;
        }
        i += 1;
    }
    dst
});

hcb2_abi_fn!(pub hle_lstrcpyn_a(dst: *mut u8, src: *const u8, max_len: i32) -> *mut u8 {
    if !is_valid_mut_ptr(dst) || max_len <= 0 {
        return ptr::null_mut();
    }
    let limit = max_len as usize;
    if !is_valid_ptr(src) {
        unsafe { ptr::write_unaligned(dst, 0) };
        return dst;
    }
    let mut i = 0usize;
    while i + 1 < limit {
        let b = unsafe { ptr::read_unaligned(src.add(i)) };
        unsafe { ptr::write_unaligned(dst.add(i), b) };
        if b == 0 {
            return dst;
        }
        i += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(limit - 1), 0) };
    dst
});

hcb2_abi_fn!(pub hle_set_console_title_a(title: *const u8) -> i32 {
    if is_valid_ptr(title) {
        let mut n = 0i32;
        while n < 1024 {
            if unsafe { ptr::read_unaligned(title.add(n as usize)) } == 0 {
                break;
            }
            n += 1;
        }
        CONSOLE_TITLE_LEN.store(n, Ordering::Relaxed);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

hcb2_abi_fn!(pub hle_get_numa_node_processor_mask(
    node: u8,
    processor_mask: *mut u64,
) -> i32 {
    if !is_valid_mut_ptr(processor_mask) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if node != 0 {
        unsafe { ptr::write_unaligned(processor_mask, 0) };
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ncpu = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(64);
    let mask = if ncpu >= 64 {
        u64::MAX
    } else {
        (1u64 << ncpu) - 1
    };
    unsafe { ptr::write_unaligned(processor_mask, mask) };
    set_last_error(ERROR_SUCCESS);
    1
});

hcb2_abi_fn!(pub hle_get_private_profile_string_w(
    app_name: *const u16,
    key_name: *const u16,
    default_val: *const u16,
    returned_str: *mut u16,
    size: u32,
    file_name: *const u16,
) -> u32 {
    if !is_valid_mut_ptr(returned_str) || size == 0 {
        return 0;
    }
    if is_valid_ptr(file_name) {
        if let Some(result) =
            super::gui_apps_batch8::read_ini_profile_string_w(app_name, key_name, file_name)
        {
            return match result {
                super::gui_apps_batch8::IniReadResult::Value(val) => unsafe {
                    super::gui_apps_batch8::write_ini_single_wstr(returned_str, size, &val)
                },
                super::gui_apps_batch8::IniReadResult::List(items) => unsafe {
                    super::gui_apps_batch8::write_ini_double_null_wstr(returned_str, size, &items)
                },
            };
        }
        // When enumerating sections/keys and the file does not exist, Win32 writes empty double-NUL.
        if !is_valid_ptr(app_name) || !is_valid_ptr(key_name) {
            return unsafe {
                super::gui_apps_batch8::write_ini_double_null_wstr(returned_str, size, &[])
            };
        }
    }
    let cap = size as usize;
    if !is_valid_ptr(default_val) {
        unsafe { ptr::write_unaligned(returned_str, 0) };
        return 0;
    }
    let mut i = 0usize;
    while i + 1 < cap {
        let ch = unsafe { ptr::read_unaligned(default_val.add(i)) };
        unsafe { ptr::write_unaligned(returned_str.add(i), ch) };
        if ch == 0 {
            return i as u32;
        }
        i += 1;
    }
    unsafe { ptr::write_unaligned(returned_str.add(cap - 1), 0) };
    (cap - 1) as u32
});

hcb2_abi_fn!(pub hle_i64tow_s(
    value: i64,
    buffer: *mut u16,
    size_in_words: usize,
    radix: i32,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || size_in_words == 0 || !(2..=36).contains(&radix) {
        return 22; // EINVAL
    }
    let base = radix as u64;
    let neg = radix == 10 && value < 0;
    let mut mag = if neg {
        value.wrapping_neg() as u64
    } else {
        value as u64
    };
    let mut tmp = [0u8; 66];
    let mut pos = 0usize;
    if mag == 0 {
        tmp[pos] = b'0';
        pos += 1;
    } else {
        while mag > 0 && pos < tmp.len() - 1 {
            let d = (mag % base) as u8;
            tmp[pos] = if d < 10 { b'0' + d } else { b'a' + (d - 10) };
            pos += 1;
            mag /= base;
        }
    }
    if neg && pos < tmp.len() {
        tmp[pos] = b'-';
        pos += 1;
    }
    if pos + 1 > size_in_words {
        unsafe { ptr::write_unaligned(buffer, 0) };
        return 34; // ERANGE
    }
    for i in 0..pos {
        unsafe { ptr::write_unaligned(buffer.add(i), u16::from(tmp[pos - 1 - i])) };
    }
    unsafe { ptr::write_unaligned(buffer.add(pos), 0) };
    0
});

// ---- 4. `shlwapi.dll` ----

hcb2_abi_fn!(pub hle_path_is_unc_w(path: *const u16) -> i32 {
    if !is_valid_ptr(path) {
        return 0;
    }
    let c0 = unsafe { ptr::read_unaligned(path) };
    let c1 = unsafe { ptr::read_unaligned(path.add(1)) };
    i32::from(c0 == b'\\' as u16 && c1 == b'\\' as u16)
});

// ---- 5. `wldap32.dll` ordinal -> `cli_batch9_ext` named stub mapping ----

fn wldap32_ordinal_name(ordinal: &str) -> Option<&'static str> {
    match ordinal {
        "#22" => Some("ldap_err2string"),
        "#26" => Some("ldap_first_entry"),
        "#27" => Some("ldap_next_entry"),
        "#30" => Some("ldap_get_dn"),
        "#32" => Some("ldap_first_attribute"),
        "#33" => Some("ldap_next_attribute"),
        "#35" => Some("ldap_get_values_len"),
        "#41" => Some("ldap_msgfree"),
        "#46" => Some("ldap_unbind_s"),
        "#50" => Some("ldap_search_s"),
        "#60" => Some("ldap_simple_bind_s"),
        "#79" => Some("ldap_value_free_len"),
        "#143" => Some("ldap_init"),
        "#200" => Some("ldap_memfree"),
        "#211" => Some("ldap_set_option"),
        "#217" => Some("ldap_sslinit"),
        "#301" => Some("ber_free"),
        _ => None,
    }
}

/// Classifies symbols implemented or aliased by `human_cpp_batch2`.
#[must_use]
pub fn classify_export(module_stem: &str, name: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(module_stem);
    if canonical == "wldap32.dll" && wldap32_ordinal_name(name).is_some() {
        return Some(ImportResolution::HleStubbed);
    }
    if lookup_export(&canonical, name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves a Win64 ABI export function or data pointer (`u64`) for `(module_stem, sym_name)`.
#[must_use]
pub fn lookup_export(module_stem: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(module_stem);
    if canonical == "wldap32.dll" {
        if let Some(named) = wldap32_ordinal_name(sym_name) {
            return cli_batch9_ext::lookup_export("wldap32.dll", named);
        }
        return None;
    }
    let addr: usize = match (canonical.as_str(), sym_name) {
        // msvcp140.dll locale / _Locinfo / facet / _Yarn / ctype / collate
        ("msvcp140.dll", "??0_Locinfo@std@@QEAA@HPEBD@Z") => {
            hle_locinfo_ctor_cat as *const () as usize
        }
        ("msvcp140.dll", "??0_Locinfo@std@@QEAA@PEBD@Z") => {
            hle_locinfo_ctor_name as *const () as usize
        }
        ("msvcp140.dll", "??1_Locinfo@std@@QEAA@XZ") => hle_locinfo_dtor as *const () as usize,
        ("msvcp140.dll", "?_Getcoll@_Locinfo@std@@QEBA?AU_Collvec@@XZ") => {
            hle_locinfo_getcoll as *const () as usize
        }
        ("msvcp140.dll", "?_Getname@_Locinfo@std@@QEBAPEBDXZ") => {
            hle_locinfo_getname as *const () as usize
        }
        ("msvcp140.dll", "??0facet@locale@std@@IEAA@_K@Z") => hle_facet_ctor as *const () as usize,
        ("msvcp140.dll", "??1facet@locale@std@@MEAA@XZ") => hle_facet_dtor as *const () as usize,
        ("msvcp140.dll", "?_Incref@facet@locale@std@@UEAAXXZ") => {
            hle_facet_incref as *const () as usize
        }
        ("msvcp140.dll", "?_Decref@facet@locale@std@@UEAAPEAV_Facet_base@3@XZ") => {
            hle_facet_decref_obj as *const () as usize
        }
        ("msvcp140.dll", "??Bid@locale@std@@QEAA_KXZ") => {
            hle_locale_id_to_usize as *const () as usize
        }
        ("msvcp140.dll", "?_Init@locale@std@@CAPEAV_Locimp@12@_N@Z") => {
            hle_locale_init as *const () as usize
        }
        ("msvcp140.dll", "?_New_Locimp@_Locimp@locale@std@@CAPEAV123@_N@Z") => {
            hle_locimp_new as *const () as usize
        }
        (
            "msvcp140.dll",
            "?_Makeloc@_Locimp@locale@std@@CAPEAV123@AEBV_Locinfo@3@HPEAV123@PEBV23@@Z",
        ) => hle_locimp_makeloc as *const () as usize,
        ("msvcp140.dll", "??4?$_Yarn@D@std@@QEAAAEAV01@PEBD@Z") => {
            hle_yarn_assign as *const () as usize
        }
        ("msvcp140.dll", "?c_str@?$_Yarn@D@std@@QEBAPEBDXZ") => {
            hle_yarn_c_str as *const () as usize
        }
        (
            "msvcp140.dll",
            "?_Getcat@?$ctype@D@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
        ) => hle_ctype_getcat as *const () as usize,
        ("msvcp140.dll", "?id@?$ctype@D@std@@2V0locale@2@A") => {
            CTYPE_CHAR_ID.as_ptr() as usize
        }
        ("msvcp140.dll", "?id@?$collate@D@std@@2V0locale@2@A") => {
            COLLATE_CHAR_ID.as_ptr() as usize
        }
        ("msvcp140.dll", "?tolower@?$ctype@D@std@@QEBADD@Z") => {
            hle_ctype_tolower_ch as *const () as usize
        }
        ("msvcp140.dll", "?tolower@?$ctype@D@std@@QEBAPEBDPEADPEBD@Z") => {
            hle_ctype_tolower_range as *const () as usize
        }
        ("msvcp140.dll", "_Strcoll") => hle_strcoll as *const () as usize,
        ("msvcp140.dll", "_Strxfrm") => hle_strxfrm as *const () as usize,
        (
            "msvcp140.dll",
            "?_Getcat@?$ctype@_W@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
        ) => hle_ctype_w_getcat as *const () as usize,
        ("msvcp140.dll", "?id@?$ctype@_W@std@@2V0locale@2@A") => {
            CTYPE_WCHAR_ID.as_ptr() as usize
        }
        ("msvcp140.dll", "?id@?$collate@_W@std@@2V0locale@2@A") => {
            COLLATE_WCHAR_ID.as_ptr() as usize
        }
        ("msvcp140.dll", "?is@?$ctype@_W@std@@QEBA_NF_W@Z") => {
            hle_ctype_w_is as *const () as usize
        }
        ("msvcp140.dll", "?tolower@?$ctype@_W@std@@QEBA_W_W@Z") => {
            hle_ctype_w_tolower_ch as *const () as usize
        }
        ("msvcp140.dll", "?tolower@?$ctype@_W@std@@QEBAPEB_WPEA_WPEB_W@Z") => {
            hle_ctype_w_tolower_range as *const () as usize
        }
        ("msvcp140.dll", "_Wcscoll") => hle_wcscoll as *const () as usize,
        ("msvcp140.dll", "_Wcsxfrm") => hle_wcsxfrm as *const () as usize,
        ("msvcp140.dll", "__crtLCMapStringA") => hle_crt_lc_map_string_a as *const () as usize,
        ("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z") => {
            hle_fiopen_w as *const () as usize
        }
        ("msvcp140.dll", "?_Xinvalid_argument@std@@YAXPEBD@Z") => {
            hle_xinvalid_argument as *const () as usize
        }
        ("msvcp140.dll", "?_Xregex_error@std@@YAXW4error_type@regex_constants@1@@Z") => {
            hle_xregex_error as *const () as usize
        }
        ("msvcp140.dll", "?_Xruntime_error@std@@YAXPEBD@Z") => {
            hle_xruntime_error as *const () as usize
        }
        // msvcp140.dll ios_base / basic_ios / std::cout / std::cerr
        ("msvcp140.dll", "??Bios_base@std@@QEBA_NXZ") => {
            hle_ios_base_operator_bool as *const () as usize
        }
        ("msvcp140.dll", "?eof@ios_base@std@@QEBA_NXZ") => hle_ios_base_eof as *const () as usize,
        ("msvcp140.dll", "?good@ios_base@std@@QEBA_NXZ") => {
            hle_ios_base_good as *const () as usize
        }
        ("msvcp140.dll", "?getloc@ios_base@std@@QEBA?AVlocale@2@XZ") => {
            hle_ios_base_getloc as *const () as usize
        }
        ("msvcp140.dll", "?widen@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBADD@Z") => {
            hle_basic_ios_widen as *const () as usize
        }
        ("msvcp140.dll", "?setprecision@std@@YA?AU?$_Smanip@_J@1@_J@Z") => {
            hle_std_setprecision as *const () as usize
        }
        ("msvcp140.dll", "?setw@std@@YA?AU?$_Smanip@_J@1@_J@Z") => {
            hle_std_setw as *const () as usize
        }
        ("msvcp140.dll", "?setbase@std@@YA?AU?$_Smanip@H@1@H@Z") => {
            hle_std_setbase as *const () as usize
        }
        ("msvcp140.dll", "?fill@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBADXZ") => {
            hle_basic_ios_fill as *const () as usize
        }
        ("msvcp140.dll", "?rdbuf@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBAPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@XZ") => {
            hle_basic_ios_rdbuf as *const () as usize
        }
        ("msvcp140.dll", "?tie@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBAPEAV?$basic_ostream@DU?$char_traits@D@std@@@2@XZ") => {
            hle_basic_ios_tie as *const () as usize
        }
        ("msvcp140.dll", "?flags@ios_base@std@@QEBAHXZ") => {
            hle_ios_base_flags as *const () as usize
        }
        ("msvcp140.dll", "?setf@ios_base@std@@QEAAHHH@Z") => {
            hle_ios_base_setf as *const () as usize
        }
        ("msvcp140.dll", "?unsetf@ios_base@std@@QEAAXH@Z") => {
            hle_ios_base_unsetf as *const () as usize
        }
        ("msvcp140.dll", "?width@ios_base@std@@QEBA_JXZ") => {
            hle_ios_base_width_get as *const () as usize
        }
        ("msvcp140.dll", "?width@ios_base@std@@QEAA_J_J@Z") => {
            hle_ios_base_width_set as *const () as usize
        }
        ("msvcp140.dll", "?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z") => {
            hle_sb_gbump as *const () as usize
        }
        ("msvcp140.dll", "?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z") => {
            hle_sb_setg as *const () as usize
        }
        ("msvcp140.dll", "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z") => {
            hle_sb_setp2 as *const () as usize
        }
        ("msvcp140.dll", "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z") => {
            hle_sb_setp3 as *const () as usize
        }
        ("msvcp140.dll", "?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@AEAD@Z") => {
            hle_istream_get_char as *const () as usize
        }
        ("msvcp140.dll", "?cin@std@@3V?$basic_istream@DU?$char_traits@D@std@@@1@A") => {
            ensure_singletons();
            CIN_OBJ.as_ptr() as usize
        }
        ("msvcp140.dll", "?cout@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A") => {
            ensure_singletons();
            COUT_OBJ.as_ptr() as usize
        }
        ("msvcp140.dll", "?cerr@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A") => {
            ensure_singletons();
            CERR_OBJ.as_ptr() as usize
        }
        // msvcp140.dll basic_streambuf
        ("msvcp140.dll", "?eback@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ") => {
            hle_sb_eback as *const () as usize
        }
        ("msvcp140.dll", "?gptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ") => {
            hle_sb_gptr as *const () as usize
        }
        ("msvcp140.dll", "?egptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ") => {
            hle_sb_egptr as *const () as usize
        }
        ("msvcp140.dll", "?pbase@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ") => {
            hle_sb_pbase as *const () as usize
        }
        ("msvcp140.dll", "?pptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ") => {
            hle_sb_pptr as *const () as usize
        }
        ("msvcp140.dll", "?epptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ") => {
            hle_sb_epptr as *const () as usize
        }
        ("msvcp140.dll", "?_Pninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ") => {
            hle_sb_pninc as *const () as usize
        }
        ("msvcp140.dll", "?overflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHH@Z") => {
            hle_sb_overflow as *const () as usize
        }
        ("msvcp140.dll", "?pbackfail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHH@Z") => {
            hle_sb_pbackfail as *const () as usize
        }
        ("msvcp140.dll", "?underflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ") => {
            hle_sb_underflow as *const () as usize
        }
        (
            "msvcp140.dll",
            "?seekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z",
        ) => hle_sb_seekoff as *const () as usize,
        (
            "msvcp140.dll",
            "?seekpos@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA?AV?$fpos@U_Mbstatet@@@2@V32@H@Z",
        ) => hle_sb_seekpos as *const () as usize,
        // msvcp140.dll basic_istream / basic_ostream
        ("msvcp140.dll", "??_D?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAXXZ") => {
            hle_istream_vbase_dtor as *const () as usize
        }
        ("msvcp140.dll", "??_D?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ") => {
            hle_ostream_vbase_dtor as *const () as usize
        }
        ("msvcp140.dll", "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAH@Z") => {
            hle_istream_ext_i32 as *const () as usize
        }
        ("msvcp140.dll", "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAI@Z") => {
            hle_istream_ext_u32 as *const () as usize
        }
        ("msvcp140.dll", "?_BADOFF@std@@3_JB") => (&raw const STD_BADOFF) as usize,
        ("msvcp140.dll", "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAM@Z") => {
            hle_istream_ext_f32 as *const () as usize
        }
        ("msvcp140.dll", "?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAHXZ") => {
            hle_istream_get as *const () as usize
        }
        ("msvcp140.dll", "?peek@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAHXZ") => {
            hle_istream_peek as *const () as usize
        }
        ("msvcp140.dll", "?ignore@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z") => {
            hle_istream_ignore as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@F@Z") => {
            hle_ostream_ins_i16 as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@G@Z") => {
            hle_ostream_ins_u16 as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@H@Z") => {
            hle_ostream_ins_i32 as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_J@Z") => {
            hle_ostream_ins_i64 as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_K@Z") => {
            hle_ostream_ins_u64 as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_N@Z") => {
            hle_ostream_ins_bool as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@M@Z") => {
            hle_ostream_ins_f32 as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@N@Z") => {
            hle_ostream_ins_f64 as *const () as usize
        }
        ("msvcp140.dll", "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEBX@Z") => {
            hle_ostream_ins_ptr as *const () as usize
        }
        (
            "msvcp140.dll",
            "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z",
        ) => hle_ostream_ins_sb as *const () as usize,
        (
            "msvcp140.dll",
            "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAV01@AEAV01@@Z@Z",
        ) => hle_ostream_ins_manip as *const () as usize,
        (
            "msvcp140.dll",
            "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAVios_base@1@AEAV21@@Z@Z",
        ) => hle_ostream_ins_ios_manip as *const () as usize,
        ("msvcp140.dll", "?put@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@D@Z") => {
            hle_ostream_put as *const () as usize
        }
        (
            "msvcp140.dll",
            "?tellp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
        ) => hle_ostream_tellp as *const () as usize,
        (
            "msvcp140.dll",
            "?write@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEBD_J@Z",
        ) => hle_ostream_write as *const () as usize,
        (
            "msvcp140.dll",
            "?write@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@PEB_W_J@Z",
        ) => hle_wostream_write as *const () as usize,
        // kernel32.dll
        ("kernel32.dll", "CreateTimerQueueTimer") => {
            hle_create_timer_queue_timer as *const () as usize
        }
        ("kernel32.dll", "ChangeTimerQueueTimer") => {
            hle_change_timer_queue_timer as *const () as usize
        }
        ("kernel32.dll", "DeleteTimerQueueTimer") => {
            hle_delete_timer_queue_timer as *const () as usize
        }
        ("kernel32.dll", "GlobalHandle") => hle_global_handle as *const () as usize,
        ("kernel32.dll", "lstrcpyA") => hle_lstrcpy_a as *const () as usize,
        ("kernel32.dll", "lstrcpynA") => hle_lstrcpyn_a as *const () as usize,
        ("kernel32.dll", "SetConsoleTitleA") => hle_set_console_title_a as *const () as usize,
        ("kernel32.dll", "GetNumaNodeProcessorMask") => {
            hle_get_numa_node_processor_mask as *const () as usize
        }
        ("kernel32.dll", "GetPrivateProfileStringW") => {
            hle_get_private_profile_string_w as *const () as usize
        }
        // ucrtbase.dll / msvcrt.dll
        ("ucrtbase.dll" | "msvcrt.dll", "_i64tow_s") => hle_i64tow_s as *const () as usize,
        // shlwapi.dll
        ("shlwapi.dll", "PathIsUNCW") => hle_path_is_unc_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_and_lookup_cover_expected_wave2_exports() {
        let impl_samples = [
            ("msvcp140.dll", "??0_Locinfo@std@@QEAA@PEBD@Z"),
            (
                "msvcp140.dll",
                "?cin@std@@3V?$basic_istream@DU?$char_traits@D@std@@@1@A",
            ),
            (
                "msvcp140.dll",
                "?cout@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A",
            ),
            (
                "msvcp140.dll",
                "?cerr@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A",
            ),
            ("msvcp140.dll", "?id@?$ctype@D@std@@2V0locale@2@A"),
            ("msvcp140.dll", "?id@?$collate@D@std@@2V0locale@2@A"),
            (
                "msvcp140.dll",
                "?_Getcat@?$ctype@_W@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
            ),
            ("msvcp140.dll", "?id@?$ctype@_W@std@@2V0locale@2@A"),
            ("msvcp140.dll", "?id@?$collate@_W@std@@2V0locale@2@A"),
            ("msvcp140.dll", "?is@?$ctype@_W@std@@QEBA_NF_W@Z"),
            ("msvcp140.dll", "?tolower@?$ctype@_W@std@@QEBA_W_W@Z"),
            (
                "msvcp140.dll",
                "?tolower@?$ctype@_W@std@@QEBAPEB_WPEA_WPEB_W@Z",
            ),
            ("msvcp140.dll", "_Wcscoll"),
            ("msvcp140.dll", "_Wcsxfrm"),
            ("msvcp140.dll", "?good@ios_base@std@@QEBA_NXZ"),
            ("msvcp140.dll", "__crtLCMapStringA"),
            ("kernel32.dll", "CreateTimerQueueTimer"),
            ("kernel32.dll", "ChangeTimerQueueTimer"),
            ("kernel32.dll", "DeleteTimerQueueTimer"),
            ("kernel32.dll", "GlobalHandle"),
            ("kernel32.dll", "lstrcpyA"),
            ("kernel32.dll", "lstrcpynA"),
            ("kernel32.dll", "SetConsoleTitleA"),
            ("kernel32.dll", "GetNumaNodeProcessorMask"),
            ("shlwapi.dll", "PathIsUNCW"),
        ];
        for (dll, sym) in impl_samples {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(lookup_export(dll, sym).is_some());
        }
        for ord in [
            "#22", "#26", "#27", "#30", "#32", "#33", "#35", "#41", "#46", "#50", "#60", "#79",
            "#143", "#200", "#211", "#217", "#301",
        ] {
            assert_eq!(
                classify_export("wldap32.dll", ord),
                Some(ImportResolution::HleStubbed),
                "missing wldap32 ordinal classify {ord}"
            );
            assert!(lookup_export("wldap32.dll", ord).is_some());
        }
        assert!(lookup_export("kernel32.dll", "DefinitelyMissingWave2").is_none());
    }

    #[test]
    fn iostream_ios_streambuf_and_cin_exports_work() {
        let extra = [
            "?fill@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBADXZ",
            "?flags@ios_base@std@@QEBAHXZ",
            "?setf@ios_base@std@@QEAAHHH@Z",
            "?unsetf@ios_base@std@@QEAAXH@Z",
            "?width@ios_base@std@@QEBA_JXZ",
            "?width@ios_base@std@@QEAA_J_J@Z",
            "?rdbuf@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBAPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@XZ",
            "?tie@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBAPEAV?$basic_ostream@DU?$char_traits@D@std@@@2@XZ",
            "?setbase@std@@YA?AU?$_Smanip@H@1@H@Z",
            "?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z",
            "?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z",
            "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z",
            "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z",
            "?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@AEAD@Z",
            "?cin@std@@3V?$basic_istream@DU?$char_traits@D@std@@@1@A",
        ];
        for sym in extra {
            assert_eq!(
                classify_export("msvcp140.dll", sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for msvcp140.dll!{sym}"
            );
            assert!(lookup_export("msvcp140.dll", sym).is_some());
        }

        ensure_singletons();
        let cin_ptr = CIN_OBJ.as_ptr() as *mut u8;
        let cin_ios = unsafe { ios_base_from_stream(cin_ptr.cast()) };
        unsafe {
            assert_eq!(hle_basic_ios_fill(cin_ios), b' ' as i8);
            assert_eq!(
                hle_basic_ios_rdbuf(cin_ios),
                CIN_STREAMBUF_OBJ.as_ptr() as *mut c_void
            );
            assert_eq!(hle_basic_ios_tie(cin_ios), COUT_OBJ.as_ptr() as *mut c_void);
            assert_eq!(hle_ios_base_flags(cin_ios), 0x201);
            assert_eq!(hle_ios_base_setf(cin_ios, IOS_HEX, IOS_BASEFIELD), 0x201);
            assert_eq!(hle_ios_base_flags(cin_ios), IOS_HEX | 1);
            hle_ios_base_unsetf(cin_ios, IOS_HEX);
            assert_eq!(hle_ios_base_flags(cin_ios), 1);

            let mut manip = [0usize; 2];
            hle_std_setbase(&mut manip, 16);
            assert_eq!(manip[1], 16);
            hle_smanip_setbase(cin_ios, 16);
            assert_eq!(hle_ios_base_flags(cin_ios), IOS_HEX | 1);
            hle_smanip_setbase(cin_ios, 10);
            assert_eq!(hle_ios_base_flags(cin_ios), IOS_DEC | 1);

            assert_eq!(hle_ios_base_width_get(cin_ios), 0);
            assert_eq!(hle_ios_base_width_set(cin_ios, 12), 0);
            assert_eq!(hle_ios_base_width_get(cin_ios), 12);
            hle_ios_base_width_set(cin_ios, 0);

            let mut data = *b"abc";
            let mut gfirst: *mut u8 = ptr::null_mut();
            let mut gnext: *mut u8 = ptr::null_mut();
            let mut gcount: i32 = 0;
            let mut pfirst: *mut u8 = ptr::null_mut();
            let mut pnext: *mut u8 = ptr::null_mut();
            let mut pcount: i32 = 0;
            let mut sb = [0usize; 16];
            sb[3] = (&raw mut gfirst) as usize;
            sb[4] = (&raw mut pfirst) as usize;
            sb[7] = (&raw mut gnext) as usize;
            sb[8] = (&raw mut pnext) as usize;
            sb[10] = (&raw mut gcount) as usize;
            sb[11] = (&raw mut pcount) as usize;
            let sb_ptr = sb.as_mut_ptr().cast::<c_void>();
            hle_sb_setg(
                sb_ptr,
                data.as_mut_ptr(),
                data.as_mut_ptr(),
                data.as_mut_ptr().add(3),
            );
            assert_eq!(gcount, 3);
            hle_sb_gbump(sb_ptr, 1);
            assert_eq!(gnext, data.as_mut_ptr().add(1));
            assert_eq!(gcount, 2);

            hle_sb_setp2(sb_ptr, data.as_mut_ptr(), data.as_mut_ptr().add(3));
            assert_eq!(pcount, 3);
            hle_sb_setp3(
                sb_ptr,
                data.as_mut_ptr(),
                data.as_mut_ptr().add(1),
                data.as_mut_ptr().add(3),
            );
            assert_eq!(pnext, data.as_mut_ptr().add(1));
            assert_eq!(pcount, 2);

            let vb: [i32; 2] = [0, 0x10];
            let mut is_obj = [0usize; 16];
            is_obj[0] = vb.as_ptr() as usize;
            is_obj[11] = sb_ptr as usize;
            let mut ch = 0u8;
            hle_istream_get_char(is_obj.as_mut_ptr().cast(), &mut ch);
            assert_eq!(ch, b'b');
            assert_eq!(is_obj[1], 1);
            hle_istream_get_char(is_obj.as_mut_ptr().cast(), &mut ch);
            assert_eq!(ch, b'c');
            hle_istream_get_char(is_obj.as_mut_ptr().cast(), &mut ch);
            assert_eq!(is_obj[1], 0);
            assert_ne!((is_obj[4] as i32) & (IOS_EOFBIT | IOS_FAILBIT), 0);
        }
    }

    #[test]
    fn ostream_singletons_and_ios_state_behave_per_msvc_abi() {
        ensure_singletons();
        unsafe {
            let cout_ptr = COUT_OBJ.as_ptr() as *mut c_void;
            let ios = ios_base_from_stream(cout_ptr);
            assert_eq!(ios, cout_ptr.cast::<u8>().add(0x10));
            assert_eq!(hle_ios_base_good(ios), 1);
            assert_eq!(hle_ios_base_operator_bool(ios), 1);
            assert_eq!(hle_ios_base_eof(ios), 0);

            let mut manip = [0usize; 2];
            hle_std_setprecision(&mut manip, 4);
            assert_ne!(manip[0], 0);
            assert_eq!(manip[1], 4);
            hle_smanip_setprec(ios, 4);
            assert_eq!(
                ptr::read_unaligned(ios.add(IOS_PREC_OFFSET).cast::<i64>()),
                4
            );
            hle_smanip_setprec(ios, 6);
        }
    }

    #[test]
    fn streambuf_indirect_pointers_and_pninc_work() {
        let mut backing = *b"abc";
        let mut pfirst = backing.as_mut_ptr();
        let mut pnext = backing.as_mut_ptr();
        let mut pcount = 3i32;
        let mut sb = [0usize; 14];
        sb[4] = (&raw mut pfirst) as usize; // 0x20 _IPfirst
        sb[8] = (&raw mut pnext) as usize; // 0x40 _IPnext
        sb[11] = (&raw mut pcount) as usize; // 0x58 _IPcount
        let sb_ptr = sb.as_mut_ptr().cast::<c_void>();
        unsafe {
            assert_eq!(hle_sb_pbase(sb_ptr), backing.as_mut_ptr());
            assert_eq!(hle_sb_pptr(sb_ptr), backing.as_mut_ptr());
            assert_eq!(hle_sb_epptr(sb_ptr), backing.as_mut_ptr().add(3));
            let slot = hle_sb_pninc(sb_ptr);
            assert_eq!(slot, backing.as_mut_ptr());
            assert_eq!(pnext, backing.as_mut_ptr().add(1));
            assert_eq!(pcount, 2);
        }
    }

    #[test]
    fn timer_queue_strings_numa_and_unc_work() {
        let mut th: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                hle_create_timer_queue_timer(
                    &mut th,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    10,
                    20,
                    0
                ),
                1
            );
            assert!(!th.is_null());
            assert_eq!(hle_change_timer_queue_timer(ptr::null_mut(), th, 5, 15), 1);
            assert_eq!(
                hle_delete_timer_queue_timer(ptr::null_mut(), th, ptr::null_mut()),
                1
            );

            let mut buf = [0u8; 8];
            hle_lstrcpy_a(buf.as_mut_ptr(), c"hello".as_ptr().cast());
            assert_eq!(&buf[..6], b"hello\0");
            hle_lstrcpyn_a(buf.as_mut_ptr(), c"abcdefghijk".as_ptr().cast(), 5);
            assert_eq!(&buf[..5], b"abcd\0");

            let mut mask = 0u64;
            assert_eq!(hle_get_numa_node_processor_mask(0, &mut mask), 1);
            assert_ne!(mask, 0);
            assert_eq!(hle_get_numa_node_processor_mask(9, &mut mask), 0);
            assert_eq!(mask, 0);

            let unc: Vec<u16> = "\\\\server\\share\0".encode_utf16().collect();
            let local: Vec<u16> = "C:\\local\0".encode_utf16().collect();
            assert_eq!(hle_path_is_unc_w(unc.as_ptr()), 1);
            assert_eq!(hle_path_is_unc_w(local.as_ptr()), 0);

            let def: Vec<u16> = "fallback\0".encode_utf16().collect();
            let mut prof = [0u16; 16];
            let pn = hle_get_private_profile_string_w(
                ptr::null(),
                ptr::null(),
                def.as_ptr(),
                prof.as_mut_ptr(),
                prof.len() as u32,
                ptr::null(),
            );
            assert_eq!(pn, 8);
            assert_eq!(&prof[..9], def.as_slice());

            let mut wnum = [0u16; 16];
            assert_eq!(hle_i64tow_s(-42, wnum.as_mut_ptr(), wnum.len(), 10), 0);
            let exp_num: Vec<u16> = "-42\0".encode_utf16().collect();
            assert_eq!(&wnum[..4], exp_num.as_slice());
            assert!(lookup_export("msvcp140.dll", "?_BADOFF@std@@3_JB").is_some());
        }
    }

    #[test]
    fn ctype_and_strcoll_and_lcmap_work() {
        let mut word = *b"Hello!";
        let len = word.len();
        unsafe {
            assert_eq!(hle_ctype_tolower_ch(ptr::null(), b'Z' as i8), b'z' as i8);
            hle_ctype_tolower_range(ptr::null(), word.as_mut_ptr(), word.as_ptr().add(len));
            assert_eq!(&word, b"hello!");
            let a = b"abc";
            let b = b"abd";
            assert_eq!(
                hle_strcoll(
                    a.as_ptr(),
                    a.as_ptr().add(3),
                    b.as_ptr(),
                    b.as_ptr().add(3),
                    ptr::null()
                ),
                -1
            );
            let mut out = [0u8; 8];
            let n = hle_crt_lc_map_string_a(
                ptr::null(),
                0x0000_0200,
                c"abc".as_ptr().cast(),
                -1,
                out.as_mut_ptr(),
                out.len() as i32,
                0,
                0,
            );
            assert_eq!(n, 4);
            assert_eq!(&out[..4], b"ABC\0");
        }
    }

    #[test]
    fn wide_ctype_and_wcscoll_and_wcsxfrm_work() {
        unsafe {
            let mut facet_ptr: *const c_void = ptr::null();
            let id = hle_ctype_w_getcat(&mut facet_ptr, ptr::null());
            assert_eq!(id, CTYPE_WCHAR_ID.load(Ordering::Acquire));
            assert!(!facet_ptr.is_null());

            // _UPPER = 0x01, _LOWER = 0x02, _DIGIT = 0x04, _SPACE = 0x08
            assert_eq!(hle_ctype_w_is(facet_ptr, 0x01, b'A' as u16), 1);
            assert_eq!(hle_ctype_w_is(facet_ptr, 0x02, b'A' as u16), 0);
            assert_eq!(hle_ctype_w_is(facet_ptr, 0x04, b'7' as u16), 1);
            assert_eq!(hle_ctype_w_is(facet_ptr, 0x08, b' ' as u16), 1);
            assert_eq!(hle_ctype_w_is(facet_ptr, 0x01, 'É' as u16), 1);

            assert_eq!(hle_ctype_w_tolower_ch(facet_ptr, b'Z' as u16), b'z' as u16);
            assert_eq!(hle_ctype_w_tolower_ch(facet_ptr, 'É' as u16), 'é' as u16);

            let mut wbuf: Vec<u16> = "HeLLo É!".encode_utf16().collect();
            let wend = wbuf.as_ptr().add(wbuf.len());
            let ret = hle_ctype_w_tolower_range(facet_ptr, wbuf.as_mut_ptr(), wend);
            assert_eq!(ret, wend);
            assert_eq!(String::from_utf16_lossy(&wbuf), "hello é!");

            let wa: Vec<u16> = "alpha".encode_utf16().collect();
            let wb: Vec<u16> = "alphabet".encode_utf16().collect();
            assert_eq!(
                hle_wcscoll(
                    wa.as_ptr(),
                    wa.as_ptr().add(wa.len()),
                    wb.as_ptr(),
                    wb.as_ptr().add(wb.len()),
                    ptr::null()
                ),
                -1
            );
            assert_eq!(
                hle_wcscoll(
                    wa.as_ptr(),
                    wa.as_ptr().add(wa.len()),
                    wa.as_ptr(),
                    wa.as_ptr().add(wa.len()),
                    ptr::null()
                ),
                0
            );
            assert_eq!(
                hle_wcscoll(
                    wb.as_ptr(),
                    wb.as_ptr().add(wb.len()),
                    wa.as_ptr(),
                    wa.as_ptr().add(wa.len()),
                    ptr::null()
                ),
                1
            );

            let mut dst = [0u16; 8];
            let copied = hle_wcsxfrm(
                dst.as_mut_ptr(),
                dst.as_mut_ptr().add(4),
                wb.as_ptr(),
                wb.as_ptr().add(wb.len()),
                ptr::null(),
            );
            assert_eq!(copied, wb.len());
            assert_eq!(&dst[..4], &wb[..4]);
        }
    }

    #[test]
    fn std_stream_singletons_distinguish_cout_cerr_and_custom_buffers() {
        ensure_singletons();
        let cout_ptr = COUT_OBJ.as_ptr().cast::<c_void>();
        let cerr_ptr = CERR_OBJ.as_ptr().cast::<c_void>();
        let cout_sb = STD_STREAMBUF_OBJ.as_ptr().cast::<c_void>();
        let cerr_sb = CERR_STREAMBUF_OBJ.as_ptr().cast::<c_void>();
        let mut custom_sb = [0usize; 16];
        let custom_ptr = custom_sb.as_mut_ptr().cast::<c_void>();

        assert_eq!(std_ostream_kind(cout_ptr), Some(StdStreamKind::Stdout));
        assert_eq!(std_ostream_kind(cerr_ptr), Some(StdStreamKind::Stderr));
        assert_eq!(std_ostream_kind(custom_ptr), None);
        assert_eq!(std_streambuf_kind(cout_sb), Some(StdStreamKind::Stdout));
        assert_eq!(std_streambuf_kind(cerr_sb), Some(StdStreamKind::Stderr));
        assert_eq!(std_streambuf_kind(custom_ptr), None);
        assert_eq!(std_streambuf_kind(ptr::null()), None);

        // Distinct streambuf pointers are wired into COUT_OBJ and CERR_OBJ.
        assert_ne!(cout_sb, cerr_sb);
        assert_eq!(COUT_OBJ[11].load(Ordering::Acquire), cout_sb as usize);
        assert_eq!(CERR_OBJ[11].load(Ordering::Acquire), cerr_sb as usize);

        unsafe {
            assert_eq!(hle_sb_xsputn(custom_ptr, b"skip".as_ptr(), 4), 4);
            assert_eq!(hle_sb_xsputn(cout_sb as *mut c_void, ptr::null(), 5), 5);
            assert_eq!(
                hle_sb_xsputn(cout_sb as *mut c_void, b"bad".as_ptr(), -3),
                0
            );
            assert_eq!(hle_sb_sync(custom_ptr), 0);
        }
    }
}
