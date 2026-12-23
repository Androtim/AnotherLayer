//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch11`) closing
//! the missing exports surfaced by official prebuilt Windows x64 releases of
//! Microsoft DirectXMesh (`meshconvert.exe`, MIT) and Premake5 (`premake5.exe`,
//! BSD-3):
//! - `ucrtbase.dll` / `msvcrt.dll` (api-ms-win-crt-filesystem / string / stdio):
//!   `_makepath_s`, `_wmakepath_s`, `iswprint`, `_mktemp`, `_wtmpnam`
//! - `msvcp140.dll`: wide-char `basic_ostream<wchar_t>`, `basic_istream<wchar_t>`,
//!   `basic_ios<wchar_t>::clear`, and `basic_streambuf<wchar_t>` methods
//!   (24 exports total)
//!
//! Built strictly from public Microsoft Win32 / MSVC C++ runtime specifications
//! with zero external crates and zero host sandbox escapes.

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};

const MSVCP140_DLL: &str = "msvcp140.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_PATH_BUF: usize = 32768;

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

// MSVC `ios_base` offsets inside `basic_ios<wchar_t>` (matching `human_cpp_batch10`).
const IOS_STATE_OFFSET: usize = 0x10;
const IOS_FMTFL_OFFSET: usize = 0x18;
const IOS_RDBUF_OFFSET: usize = 0x48;
const ISTREAM_GCOUNT_OFFSET: usize = 0x08;

const IOS_EOFBIT: i32 = 1;
const IOS_FAILBIT: i32 = 2;
const IOS_BADBIT: i32 = 4;

const IOS_SKIPWS: i32 = 0x0001;
const IOS_OCT: i32 = 0x0400;
const IOS_DEC: i32 = 0x0200;
const IOS_HEX: i32 = 0x0800;
const IOS_BASEFIELD: i32 = IOS_OCT | IOS_DEC | IOS_HEX;

const WEOF: u16 = 0xFFFF;

macro_rules! hcb11_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(target_arch = "x86_64")]
        pub unsafe extern "win64" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(not(target_arch = "x86_64"))]
        pub unsafe extern "C" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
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

// ---- 1. CRT filesystem / string / stdio exports ----

static MKTEMP_SEQ: AtomicU64 = AtomicU64::new(1);
static WTMPNAM_SEQ: AtomicU64 = AtomicU64::new(1);
const WTMPNAM_CAP: usize = 64;
#[allow(clippy::declare_interior_mutable_const)]
const ZERO_U16: AtomicU16 = AtomicU16::new(0);
static WTMPNAM_BUF: [AtomicU16; WTMPNAM_CAP] = [ZERO_U16; WTMPNAM_CAP];

unsafe fn read_cstr_units(p: *const u8) -> Vec<u8> {
    if !is_valid_ptr(p) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..MAX_PATH_BUF {
        let b = ptr::read_unaligned(p.add(i));
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}

unsafe fn read_wstr_units(p: *const u16) -> Vec<u16> {
    if !is_valid_ptr(p) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..MAX_PATH_BUF {
        let w = ptr::read_unaligned(p.add(i));
        if w == 0 {
            break;
        }
        out.push(w);
    }
    out
}

hcb11_abi_fn!(pub hle_makepath_s(
    path: *mut u8,
    size_in_bytes: usize,
    drive: *const u8,
    dir: *const u8,
    fname: *const u8,
    ext: *const u8,
) -> i32 {
    if !is_valid_mut_ptr(path) || size_in_bytes == 0 {
        return EINVAL;
    }
    let mut out = Vec::new();
    let d = unsafe { read_cstr_units(drive) };
    if !d.is_empty() {
        out.extend_from_slice(&d);
        if *out.last().unwrap_or(&0) != b':' {
            out.push(b':');
        }
    }
    let dir_s = unsafe { read_cstr_units(dir) };
    if !dir_s.is_empty() {
        out.extend_from_slice(&dir_s);
        let last = *out.last().unwrap_or(&0);
        if last != b'\\' && last != b'/' {
            out.push(b'\\');
        }
    }
    let f = unsafe { read_cstr_units(fname) };
    out.extend_from_slice(&f);
    let e = unsafe { read_cstr_units(ext) };
    if !e.is_empty() {
        if e[0] != b'.' {
            out.push(b'.');
        }
        out.extend_from_slice(&e);
    }
    if out.len() + 1 > size_in_bytes {
        unsafe { ptr::write_unaligned(path, 0) };
        return ERANGE;
    }
    unsafe {
        if !out.is_empty() {
            ptr::copy_nonoverlapping(out.as_ptr(), path, out.len());
        }
        ptr::write_unaligned(path.add(out.len()), 0);
    }
    0
});

hcb11_abi_fn!(pub hle_wmakepath_s(
    path: *mut u16,
    size_in_words: usize,
    drive: *const u16,
    dir: *const u16,
    fname: *const u16,
    ext: *const u16,
) -> i32 {
    if !is_valid_mut_ptr(path) || size_in_words == 0 {
        return EINVAL;
    }
    let mut out = Vec::new();
    let d = unsafe { read_wstr_units(drive) };
    if !d.is_empty() {
        out.extend_from_slice(&d);
        if *out.last().unwrap_or(&0) != u16::from(b':') {
            out.push(u16::from(b':'));
        }
    }
    let dir_s = unsafe { read_wstr_units(dir) };
    if !dir_s.is_empty() {
        out.extend_from_slice(&dir_s);
        let last = *out.last().unwrap_or(&0);
        if last != u16::from(b'\\') && last != u16::from(b'/') {
            out.push(u16::from(b'\\'));
        }
    }
    let f = unsafe { read_wstr_units(fname) };
    out.extend_from_slice(&f);
    let e = unsafe { read_wstr_units(ext) };
    if !e.is_empty() {
        if e[0] != u16::from(b'.') {
            out.push(u16::from(b'.'));
        }
        out.extend_from_slice(&e);
    }
    if out.len() + 1 > size_in_words {
        unsafe { ptr::write_unaligned(path, 0) };
        return ERANGE;
    }
    unsafe {
        if !out.is_empty() {
            ptr::copy_nonoverlapping(out.as_ptr(), path, out.len());
        }
        ptr::write_unaligned(path.add(out.len()), 0);
    }
    0
});

hcb11_abi_fn!(pub hle_iswprint(wc: u16) -> i32 {
    unsafe { super::cli_batch7_ext::hle_crt_iswprint_l(wc, ptr::null_mut()) }
});

hcb11_abi_fn!(pub hle_mktemp(template: *mut u8) -> *mut u8 {
    if !is_valid_mut_ptr(template) {
        return ptr::null_mut();
    }
    let mut len = None;
    for i in 0..MAX_PATH_BUF {
        if unsafe { ptr::read_unaligned(template.add(i)) } == 0 {
            len = Some(i);
            break;
        }
    }
    let Some(n) = len else {
        return ptr::null_mut();
    };
    if n < 6 {
        return ptr::null_mut();
    }
    let suffix_start = n - 6;
    for i in suffix_start..n {
        if unsafe { ptr::read_unaligned(template.add(i)) } != b'X' {
            return ptr::null_mut();
        }
    }
    let seq = MKTEMP_SEQ.fetch_add(1, Ordering::Relaxed) % 1_000_000;
    let digits = format!("a{seq:05}");
    for (i, b) in digits.bytes().enumerate() {
        unsafe { ptr::write_unaligned(template.add(suffix_start + i), b) };
    }
    template
});

hcb11_abi_fn!(pub hle_wtmpnam(buffer: *mut u16) -> *mut u16 {
    let seq = WTMPNAM_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = format!("al_tmp_{seq:06}");
    let units: Vec<u16> = name.encode_utf16().collect();
    if is_valid_mut_ptr(buffer) {
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
            ptr::write_unaligned(buffer.add(units.len()), 0);
        }
        return buffer;
    }
    let copy_len = units.len().min(WTMPNAM_CAP - 1);
    for (i, &u) in units.iter().take(copy_len).enumerate() {
        WTMPNAM_BUF[i].store(u, Ordering::Release);
    }
    WTMPNAM_BUF[copy_len].store(0, Ordering::Release);
    WTMPNAM_BUF.as_ptr().cast_mut().cast::<u16>()
});

// ---- 2. MSVC wide-char iostream / streambuf helpers ----

unsafe fn resolve_ios_vbase(this: *mut c_void) -> Option<*mut u8> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let vbtable = ptr::read_unaligned(this.cast::<*const i32>());
    if !is_valid_ptr(vbtable) {
        return None;
    }
    let ios_off = ptr::read_unaligned(vbtable.add(1));
    if (0..=4096).contains(&ios_off) {
        Some(this.cast::<u8>().add(ios_off as usize))
    } else {
        None
    }
}

unsafe fn ios_rdbuf(ios_ptr: *mut u8) -> *mut c_void {
    if !is_valid_mut_ptr(ios_ptr) {
        return ptr::null_mut();
    }
    ptr::read_unaligned(ios_ptr.add(IOS_RDBUF_OFFSET).cast::<*mut c_void>())
}

unsafe fn ios_state(ios_ptr: *mut u8) -> i32 {
    if !is_valid_mut_ptr(ios_ptr) {
        return IOS_BADBIT;
    }
    ptr::read_unaligned(ios_ptr.add(IOS_STATE_OFFSET).cast::<i32>())
}

unsafe fn ios_setstate(ios_ptr: *mut u8, bits: i32) {
    if is_valid_mut_ptr(ios_ptr) {
        let p = ios_ptr.add(IOS_STATE_OFFSET).cast::<i32>();
        let cur = ptr::read_unaligned(p);
        ptr::write_unaligned(p, cur | bits);
    }
}

unsafe fn ios_fmtfl(ios_ptr: *mut u8) -> i32 {
    if !is_valid_mut_ptr(ios_ptr) {
        return IOS_SKIPWS | IOS_DEC;
    }
    ptr::read_unaligned(ios_ptr.add(IOS_FMTFL_OFFSET).cast::<i32>())
}

unsafe fn wsb_call_u16_0(this: *mut c_void, slot: usize, self_fn: usize) -> Option<u16> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return None;
    }
    let fn_addr = ptr::read_unaligned(vtbl.add(slot));
    if fn_addr < MIN_VALID_GUEST_PTR || fn_addr == self_fn {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        type VFn = unsafe extern "win64" fn(*mut c_void) -> u16;
        let func: VFn = std::mem::transmute(fn_addr);
        Some(func(this))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (fn_addr, slot);
        None
    }
}

unsafe fn wsb_call_u16_1(this: *mut c_void, slot: usize, arg: u16, self_fn: usize) -> Option<u16> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return None;
    }
    let fn_addr = ptr::read_unaligned(vtbl.add(slot));
    if fn_addr < MIN_VALID_GUEST_PTR || fn_addr == self_fn {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        type VFn = unsafe extern "win64" fn(*mut c_void, u16) -> u16;
        let func: VFn = std::mem::transmute(fn_addr);
        Some(func(this, arg))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (fn_addr, slot, arg);
        None
    }
}

unsafe fn wsb_call_i32_0(this: *mut c_void, slot: usize, self_fn: usize) -> Option<i32> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return None;
    }
    let fn_addr = ptr::read_unaligned(vtbl.add(slot));
    if fn_addr < MIN_VALID_GUEST_PTR || fn_addr == self_fn {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        type VFn = unsafe extern "win64" fn(*mut c_void) -> i32;
        let func: VFn = std::mem::transmute(fn_addr);
        Some(func(this))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (fn_addr, slot);
        None
    }
}

unsafe fn wsb_peek(sb: *mut c_void) -> u16 {
    if !is_valid_mut_ptr(sb) {
        return WEOF;
    }
    let base = sb.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>());
    let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
        let cnt = ptr::read_unaligned(ig_count);
        let cur = ptr::read_unaligned(ig_next);
        if cnt > 0 && is_valid_mut_ptr(cur) {
            return ptr::read_unaligned(cur);
        }
    }
    wsb_call_u16_0(sb, 6, 0).unwrap_or(WEOF)
}

unsafe fn wsb_bump(sb: *mut c_void) -> u16 {
    if !is_valid_mut_ptr(sb) {
        return WEOF;
    }
    let base = sb.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>());
    let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
        let cnt = ptr::read_unaligned(ig_count);
        let cur = ptr::read_unaligned(ig_next);
        if cnt > 0 && is_valid_mut_ptr(cur) {
            let ch = ptr::read_unaligned(cur);
            ptr::write_unaligned(ig_next, cur.add(1));
            ptr::write_unaligned(ig_count, cnt - 1);
            return ch;
        }
    }
    wsb_call_u16_0(sb, 7, hle_wstreambuf_uflow as *const () as usize).unwrap_or(WEOF)
}

unsafe fn wsb_putback(sb: *mut c_void, ch: u16) -> u16 {
    if !is_valid_mut_ptr(sb) {
        return WEOF;
    }
    let base = sb.cast::<u8>();
    let ig_first = ptr::read_unaligned(base.add(0x18).cast::<*mut *mut u16>());
    let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>());
    let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_mut_ptr(ig_first) && is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
        let first = ptr::read_unaligned(ig_first);
        let cur = ptr::read_unaligned(ig_next);
        if is_valid_mut_ptr(first) && is_valid_mut_ptr(cur) && cur > first {
            let prev = cur.sub(1);
            ptr::write_unaligned(ig_next, prev);
            let cnt = ptr::read_unaligned(ig_count);
            ptr::write_unaligned(ig_count, cnt + 1);
            return ptr::read_unaligned(prev);
        }
    }
    // MSVC x64 `basic_streambuf::pbackfail` sits at vtable slot 4.
    wsb_call_u16_1(sb, 4, ch, 0).unwrap_or(WEOF)
}

unsafe fn wsb_sputc(sb: *mut c_void, ch: u16) -> u16 {
    if !is_valid_mut_ptr(sb) {
        return WEOF;
    }
    let base = sb.cast::<u8>();
    let ig_pnext = ptr::read_unaligned(base.add(0x40).cast::<*mut *mut u16>());
    let ig_pcount = ptr::read_unaligned(base.add(0x58).cast::<*mut i32>());
    if is_valid_mut_ptr(ig_pnext) && is_valid_mut_ptr(ig_pcount) {
        let pcount = ptr::read_unaligned(ig_pcount);
        let pnext = ptr::read_unaligned(ig_pnext);
        if pcount > 0 && is_valid_mut_ptr(pnext) {
            ptr::write_unaligned(pnext, ch);
            ptr::write_unaligned(ig_pnext, pnext.add(1));
            ptr::write_unaligned(ig_pcount, pcount - 1);
            return ch;
        }
    }
    wsb_call_u16_1(sb, 3, ch, 0).unwrap_or(WEOF)
}

unsafe fn wsb_sputn(sb: *mut c_void, buf: *const u16, count: i64) -> i64 {
    if count <= 0 || !is_valid_mut_ptr(sb) || !is_valid_ptr(buf) {
        return 0;
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if is_valid_ptr(vtbl) {
        let fn_addr = ptr::read_unaligned(vtbl.add(9));
        let self_fn = hle_wstreambuf_sputn as *const () as usize;
        if fn_addr >= MIN_VALID_GUEST_PTR && fn_addr != self_fn {
            #[cfg(target_arch = "x86_64")]
            {
                type XsputnFn = unsafe extern "win64" fn(*mut c_void, *const u16, i64) -> i64;
                let func: XsputnFn = std::mem::transmute(fn_addr);
                return func(sb, buf, count);
            }
        }
    }
    super::human_cpp_batch10::hle_wstreambuf_xsputn(sb, buf, count)
}

#[inline]
fn is_wspace(ch: u16) -> bool {
    matches!(ch, 0x09..=0x0D | 0x20 | 0xA0)
}

unsafe fn skip_wspace(sb: *mut c_void, ios_ptr: *mut u8) -> bool {
    if (ios_fmtfl(ios_ptr) & IOS_SKIPWS) == 0 {
        return true;
    }
    loop {
        let ch = wsb_peek(sb);
        if ch == WEOF {
            ios_setstate(ios_ptr, IOS_EOFBIT);
            return false;
        }
        if !is_wspace(ch) {
            return true;
        }
        let _ = wsb_bump(sb);
    }
}

unsafe fn init_wios_for_ostream(ios_ptr: *mut u8, sb: *mut c_void) {
    if !is_valid_mut_ptr(ios_ptr) {
        return;
    }
    let state = if sb.is_null() { IOS_BADBIT } else { 0 };
    ptr::write_unaligned(ios_ptr.add(IOS_STATE_OFFSET).cast::<i32>(), state);
    ptr::write_unaligned(ios_ptr.add(0x14).cast::<i32>(), 0);
    ptr::write_unaligned(
        ios_ptr.add(IOS_FMTFL_OFFSET).cast::<i32>(),
        IOS_SKIPWS | IOS_DEC,
    );
    ptr::write_unaligned(ios_ptr.add(0x20).cast::<i64>(), 6);
    ptr::write_unaligned(ios_ptr.add(0x28).cast::<i64>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x30).cast::<usize>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x38).cast::<usize>(), 0);
    ptr::write_unaligned(ios_ptr.add(IOS_RDBUF_OFFSET).cast::<*mut c_void>(), sb);
    ptr::write_unaligned(ios_ptr.add(0x50).cast::<usize>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x58).cast::<u16>(), u16::from(b' '));
}

// ---- 3. `msvcp140.dll` wide-char exports ----

hcb11_abi_fn!(pub hle_wostream_ctor(
    this: *mut c_void,
    sb: *mut c_void,
    _is_std: u8,
) -> *mut c_void {
    if is_valid_mut_ptr(this) {
        unsafe {
            if let Some(ios_ptr) = resolve_ios_vbase(this) {
                init_wios_for_ostream(ios_ptr, sb);
            }
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wostream_dtor(_this: *mut c_void) {});

hcb11_abi_fn!(pub hle_wostream_osfx(_this: *mut c_void) {});

hcb11_abi_fn!(pub hle_wostream_flush(this: *mut c_void) -> *mut c_void {
    if let Some(ios_ptr) = unsafe { resolve_ios_vbase(this) } {
        let sb = unsafe { ios_rdbuf(ios_ptr) };
        if is_valid_mut_ptr(sb) {
            // MSVC x64 `basic_streambuf::sync` sits at vtable slot 13.
            if let Some(res) =
                unsafe { wsb_call_i32_0(sb, 13, hle_wstreambuf_sync as *const () as usize) }
            {
                if res == -1 {
                    unsafe { ios_setstate(ios_ptr, IOS_BADBIT) };
                }
            }
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wostream_put(this: *mut c_void, ch: u16) -> *mut c_void {
    if let Some(ios_ptr) = unsafe { resolve_ios_vbase(this) } {
        if unsafe { ios_state(ios_ptr) } == 0 {
            let sb = unsafe { ios_rdbuf(ios_ptr) };
            if unsafe { wsb_sputc(sb, ch) } == WEOF {
                unsafe { ios_setstate(ios_ptr, IOS_BADBIT) };
            }
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wostream_op_shl_u32(this: *mut c_void, val: u32) -> *mut c_void {
    if let Some(ios_ptr) = unsafe { resolve_ios_vbase(this) } {
        if unsafe { ios_state(ios_ptr) } == 0 {
            let sb = unsafe { ios_rdbuf(ios_ptr) };
            let flags = unsafe { ios_fmtfl(ios_ptr) };
            let text = match flags & IOS_BASEFIELD {
                IOS_HEX => format!("{val:x}"),
                IOS_OCT => format!("{val:o}"),
                _ => format!("{val}"),
            };
            let units: Vec<u16> = text.encode_utf16().collect();
            let wrote = unsafe { wsb_sputn(sb, units.as_ptr(), units.len() as i64) };
            if wrote != units.len() as i64 {
                unsafe { ios_setstate(ios_ptr, IOS_BADBIT) };
            }
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wostream_op_shl_f32(this: *mut c_void, val: f32) -> *mut c_void {
    if let Some(ios_ptr) = unsafe { resolve_ios_vbase(this) } {
        if unsafe { ios_state(ios_ptr) } == 0 {
            let sb = unsafe { ios_rdbuf(ios_ptr) };
            let text = format!("{val}");
            let units: Vec<u16> = text.encode_utf16().collect();
            let wrote = unsafe { wsb_sputn(sb, units.as_ptr(), units.len() as i64) };
            if wrote != units.len() as i64 {
                unsafe { ios_setstate(ios_ptr, IOS_BADBIT) };
            }
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wostream_op_shl_manip(
    this: *mut c_void,
    pfn: *const c_void,
) -> *mut c_void {
    if !pfn.is_null() && (pfn as usize) >= MIN_VALID_GUEST_PTR {
        #[cfg(target_arch = "x86_64")]
        {
            type ManipFn = unsafe extern "win64" fn(*mut c_void) -> *mut c_void;
            let func: ManipFn = unsafe { std::mem::transmute(pfn) };
            return unsafe { func(this) };
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wios_clear(this: *mut u8, state: i32, _reraise: u8) {
    if is_valid_mut_ptr(this) {
        let sb = unsafe { ios_rdbuf(this) };
        let new_state = if sb.is_null() {
            state | IOS_BADBIT
        } else {
            state
        };
        unsafe { ptr::write_unaligned(this.add(IOS_STATE_OFFSET).cast::<i32>(), new_state) };
    }
});

hcb11_abi_fn!(pub hle_wstreambuf_lock(_this: *mut c_void) {});
hcb11_abi_fn!(pub hle_wstreambuf_unlock(_this: *mut c_void) {});
hcb11_abi_fn!(pub hle_wstreambuf_imbue(_this: *mut c_void, _loc: *const c_void) {});
hcb11_abi_fn!(pub hle_wstreambuf_setbuf(
    this: *mut c_void,
    _buf: *mut u16,
    _count: i64,
) -> *mut c_void {
    this
});
hcb11_abi_fn!(pub hle_wstreambuf_sync(_this: *mut c_void) -> i32 {
    0
});

hcb11_abi_fn!(pub hle_wstreambuf_sputc(this: *mut c_void, ch: u16) -> u16 {
    unsafe { wsb_sputc(this, ch) }
});

hcb11_abi_fn!(pub hle_wstreambuf_sputn(
    this: *mut c_void,
    buf: *const u16,
    count: i64,
) -> i64 {
    unsafe { wsb_sputn(this, buf, count) }
});

hcb11_abi_fn!(pub hle_wstreambuf_uflow(this: *mut c_void) -> u16 {
    if !is_valid_mut_ptr(this) {
        return WEOF;
    }
    let ch = unsafe { wsb_call_u16_0(this, 6, 0) }.unwrap_or(WEOF);
    if ch == WEOF {
        return WEOF;
    }
    unsafe {
        let base = this.cast::<u8>();
        let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>());
        let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
        if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
            let cnt = ptr::read_unaligned(ig_count);
            let cur = ptr::read_unaligned(ig_next);
            if cnt > 0 && is_valid_mut_ptr(cur) {
                ptr::write_unaligned(ig_next, cur.add(1));
                ptr::write_unaligned(ig_count, cnt - 1);
            }
        }
    }
    ch
});

hcb11_abi_fn!(pub hle_wistream_peek(this: *mut c_void) -> u16 {
    if !is_valid_mut_ptr(this) {
        return WEOF;
    }
    unsafe { ptr::write_unaligned(this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(), 0) };
    let Some(ios_ptr) = (unsafe { resolve_ios_vbase(this) }) else {
        return WEOF;
    };
    if unsafe { ios_state(ios_ptr) } != 0 {
        return WEOF;
    }
    let sb = unsafe { ios_rdbuf(ios_ptr) };
    let ch = unsafe { wsb_peek(sb) };
    if ch == WEOF {
        unsafe { ios_setstate(ios_ptr, IOS_EOFBIT) };
    }
    ch
});

hcb11_abi_fn!(pub hle_wistream_putback(this: *mut c_void, ch: u16) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    unsafe { ptr::write_unaligned(this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(), 0) };
    if let Some(ios_ptr) = unsafe { resolve_ios_vbase(this) } {
        let cur_state = unsafe { ios_state(ios_ptr) };
        let cleared = cur_state & !IOS_EOFBIT;
        unsafe { ptr::write_unaligned(ios_ptr.add(IOS_STATE_OFFSET).cast::<i32>(), cleared) };
        if cleared == 0 {
            let sb = unsafe { ios_rdbuf(ios_ptr) };
            if unsafe { wsb_putback(sb, ch) } == WEOF {
                unsafe { ios_setstate(ios_ptr, IOS_BADBIT) };
            }
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wistream_getline(
    this: *mut c_void,
    buf: *mut u16,
    count: i64,
    delim: u16,
) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let mut extracted = 0i64;
    let mut state_add = 0i32;
    let Some(ios_ptr) = (unsafe { resolve_ios_vbase(this) }) else {
        return this;
    };
    if unsafe { ios_state(ios_ptr) } == 0 && count > 0 && is_valid_mut_ptr(buf) {
        let sb = unsafe { ios_rdbuf(ios_ptr) };
        let max_chars = (count - 1) as usize;
        let mut stored = 0usize;
        let mut hit_delim = false;
        loop {
            let ch = unsafe { wsb_peek(sb) };
            if ch == WEOF {
                state_add |= IOS_EOFBIT;
                break;
            }
            if ch == delim {
                let _ = unsafe { wsb_bump(sb) };
                extracted += 1;
                hit_delim = true;
                break;
            }
            if stored >= max_chars {
                break;
            }
            let c = unsafe { wsb_bump(sb) };
            unsafe { ptr::write_unaligned(buf.add(stored), c) };
            stored += 1;
            extracted += 1;
        }
        unsafe { ptr::write_unaligned(buf.add(stored), 0) };
        if (!hit_delim && stored == max_chars && max_chars > 0) || extracted == 0 {
            state_add |= IOS_FAILBIT;
        }
    } else if count <= 0 {
        state_add |= IOS_FAILBIT;
    }
    unsafe {
        ptr::write_unaligned(
            this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
            extracted,
        );
        if state_add != 0 {
            ios_setstate(ios_ptr, state_add);
        }
    }
    this
});

hcb11_abi_fn!(pub hle_wistream_ignore(
    this: *mut c_void,
    count: i64,
    delim: u16,
) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let mut extracted = 0i64;
    if let Some(ios_ptr) = unsafe { resolve_ios_vbase(this) } {
        if unsafe { ios_state(ios_ptr) } == 0 && count > 0 {
            let sb = unsafe { ios_rdbuf(ios_ptr) };
            let unlimited = count == i64::MAX;
            while unlimited || extracted < count {
                let ch = unsafe { wsb_bump(sb) };
                if ch == WEOF {
                    unsafe { ios_setstate(ios_ptr, IOS_EOFBIT) };
                    break;
                }
                extracted += 1;
                if delim != WEOF && ch == delim {
                    break;
                }
            }
        }
    }
    unsafe {
        ptr::write_unaligned(
            this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
            extracted,
        );
    }
    this
});

hcb11_abi_fn!(pub hle_wistream_op_shr_i32(this: *mut c_void, out: *mut i32) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let Some(ios_ptr) = (unsafe { resolve_ios_vbase(this) }) else {
        return this;
    };
    if unsafe { ios_state(ios_ptr) } != 0 || !is_valid_mut_ptr(out) {
        return this;
    }
    let sb = unsafe { ios_rdbuf(ios_ptr) };
    if !unsafe { skip_wspace(sb, ios_ptr) } {
        unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) };
        return this;
    }
    let flags = unsafe { ios_fmtfl(ios_ptr) };
    let mut radix: u32 = match flags & IOS_BASEFIELD {
        IOS_HEX => 16,
        IOS_OCT => 8,
        IOS_DEC => 10,
        _ => 0,
    };
    let mut text = String::new();
    let ch0 = unsafe { wsb_peek(sb) };
    if ch0 == u16::from(b'+') || ch0 == u16::from(b'-') {
        text.push(ch0 as u8 as char);
        let _ = unsafe { wsb_bump(sb) };
    }
    if radix == 0 {
        let c = unsafe { wsb_peek(sb) };
        if c == u16::from(b'0') {
            text.push('0');
            let _ = unsafe { wsb_bump(sb) };
            let c2 = unsafe { wsb_peek(sb) };
            if c2 == u16::from(b'x') || c2 == u16::from(b'X') {
                radix = 16;
                let _ = unsafe { wsb_bump(sb) };
            } else {
                radix = 8;
            }
        } else {
            radix = 10;
        }
    }
    let mut saw_digit = text.ends_with('0');
    if radix == 16 && saw_digit {
        saw_digit = false;
    }
    loop {
        let ch = unsafe { wsb_peek(sb) };
        if ch == WEOF {
            unsafe { ios_setstate(ios_ptr, IOS_EOFBIT) };
            break;
        }
        let Ok(c) = u8::try_from(ch).map(char::from) else {
            break;
        };
        if c.is_digit(radix) {
            text.push(c);
            saw_digit = true;
            let _ = unsafe { wsb_bump(sb) };
        } else {
            break;
        }
    }
    if !saw_digit {
        unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) };
        return this;
    }
    let clean = text.trim_start_matches('+');
    let parsed = if radix == 10 {
        clean.parse::<i32>()
    } else if let Some(rest) = clean.strip_prefix('-') {
        i64::from_str_radix(rest, radix)
            .ok()
            .and_then(|v| i32::try_from(-v).ok())
            .ok_or_else(|| "0".parse::<i32>().unwrap_err())
    } else {
        i32::from_str_radix(clean, radix)
    };
    match parsed {
        Ok(v) => unsafe { ptr::write_unaligned(out, v) },
        Err(_) => unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) },
    }
    this
});

hcb11_abi_fn!(pub hle_wistream_op_shr_f32(this: *mut c_void, out: *mut f32) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let Some(ios_ptr) = (unsafe { resolve_ios_vbase(this) }) else {
        return this;
    };
    if unsafe { ios_state(ios_ptr) } != 0 || !is_valid_mut_ptr(out) {
        return this;
    }
    let sb = unsafe { ios_rdbuf(ios_ptr) };
    if !unsafe { skip_wspace(sb, ios_ptr) } {
        unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) };
        return this;
    }
    let mut text = String::new();
    let ch0 = unsafe { wsb_peek(sb) };
    if ch0 == u16::from(b'+') || ch0 == u16::from(b'-') {
        text.push(ch0 as u8 as char);
        let _ = unsafe { wsb_bump(sb) };
    }
    let mut saw_digit = false;
    while matches!(unsafe { wsb_peek(sb) }, c if (u16::from(b'0')..=u16::from(b'9')).contains(&c)) {
        text.push(unsafe { wsb_bump(sb) } as u8 as char);
        saw_digit = true;
    }
    if unsafe { wsb_peek(sb) } == u16::from(b'.') {
        text.push('.');
        let _ = unsafe { wsb_bump(sb) };
        while matches!(unsafe { wsb_peek(sb) }, c if (u16::from(b'0')..=u16::from(b'9')).contains(&c))
        {
            text.push(unsafe { wsb_bump(sb) } as u8 as char);
            saw_digit = true;
        }
    }
    if saw_digit && matches!(unsafe { wsb_peek(sb) }, c if c == u16::from(b'e') || c == u16::from(b'E'))
    {
        text.push(unsafe { wsb_bump(sb) } as u8 as char);
        let cs = unsafe { wsb_peek(sb) };
        if cs == u16::from(b'+') || cs == u16::from(b'-') {
            text.push(unsafe { wsb_bump(sb) } as u8 as char);
        }
        while matches!(unsafe { wsb_peek(sb) }, c if (u16::from(b'0')..=u16::from(b'9')).contains(&c))
        {
            text.push(unsafe { wsb_bump(sb) } as u8 as char);
        }
    }
    if unsafe { wsb_peek(sb) } == WEOF {
        unsafe { ios_setstate(ios_ptr, IOS_EOFBIT) };
    }
    if !saw_digit {
        unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) };
        return this;
    }
    match text.parse::<f32>() {
        Ok(v) => unsafe { ptr::write_unaligned(out, v) },
        Err(_) => unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) },
    }
    this
});

hcb11_abi_fn!(pub hle_wistream_seekg_fpos(
    this: *mut c_void,
    pos: *const [i64; 3],
) -> *mut c_void {
    if !is_valid_mut_ptr(this) || !is_valid_ptr(pos) {
        return this;
    }
    if let Some(ios_ptr) = unsafe { resolve_ios_vbase(this) } {
        let sb = unsafe { ios_rdbuf(ios_ptr) };
        if is_valid_mut_ptr(sb) {
            let vtbl = unsafe { ptr::read_unaligned(sb.cast::<*const usize>()) };
            if is_valid_ptr(vtbl) {
                let fn_addr = unsafe { ptr::read_unaligned(vtbl.add(11)) };
                if fn_addr >= MIN_VALID_GUEST_PTR {
                    #[cfg(target_arch = "x86_64")]
                    {
                        type SeekposFn = unsafe extern "win64" fn(
                            *mut c_void,
                            *mut [i64; 3],
                            *const [i64; 3],
                            i32,
                        )
                            -> *mut [i64; 3];
                        let func: SeekposFn = unsafe { std::mem::transmute(fn_addr) };
                        let mut ret = [0i64; 3];
                        unsafe {
                            let _ = func(sb, &mut ret, pos, 1 /* ios_base::in */);
                            let st = ios_state(ios_ptr) & !IOS_EOFBIT;
                            ptr::write_unaligned(ios_ptr.add(IOS_STATE_OFFSET).cast::<i32>(), st);
                        }
                    }
                }
            }
        }
    }
    this
});

// ---- 4. Dispatch tables ----

/// Classifies exports owned by `human_cpp_batch11`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves an `extern "win64"` export pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match (canonical.as_str(), sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_makepath_s") => hle_makepath_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wmakepath_s") => hle_wmakepath_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "iswprint") => hle_iswprint as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_mktemp") => hle_mktemp as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wtmpnam") => hle_wtmpnam as *const () as usize,
        (
            MSVCP140_DLL,
            "??0?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@_N@Z",
        ) => hle_wostream_ctor as *const () as usize,
        (MSVCP140_DLL, "??1?$basic_ostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ") => {
            hle_wostream_dtor as *const () as usize
        }
        (MSVCP140_DLL, "??5?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@AEAH@Z") => {
            hle_wistream_op_shr_i32 as *const () as usize
        }
        (MSVCP140_DLL, "??5?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@AEAM@Z") => {
            hle_wistream_op_shr_f32 as *const () as usize
        }
        (MSVCP140_DLL, "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@I@Z") => {
            hle_wostream_op_shl_u32 as *const () as usize
        }
        (MSVCP140_DLL, "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@M@Z") => {
            hle_wostream_op_shl_f32 as *const () as usize
        }
        (
            MSVCP140_DLL,
            "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@P6AAEAV01@AEAV01@@Z@Z",
        ) => hle_wostream_op_shl_manip as *const () as usize,
        (MSVCP140_DLL, "?_Lock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ") => {
            hle_wstreambuf_lock as *const () as usize
        }
        (MSVCP140_DLL, "?_Osfx@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAXXZ") => {
            hle_wostream_osfx as *const () as usize
        }
        (MSVCP140_DLL, "?_Unlock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ") => {
            hle_wstreambuf_unlock as *const () as usize
        }
        (MSVCP140_DLL, "?clear@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z") => {
            hle_wios_clear as *const () as usize
        }
        (MSVCP140_DLL, "?flush@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@XZ") => {
            hle_wostream_flush as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?getline@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@PEA_W_J_W@Z",
        ) => hle_wistream_getline as *const () as usize,
        (
            MSVCP140_DLL,
            "?ignore@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_JG@Z",
        ) => hle_wistream_ignore as *const () as usize,
        (
            MSVCP140_DLL,
            "?imbue@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAXAEBVlocale@2@@Z",
        ) => hle_wstreambuf_imbue as *const () as usize,
        (MSVCP140_DLL, "?peek@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAGXZ") => {
            hle_wistream_peek as *const () as usize
        }
        (MSVCP140_DLL, "?put@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_W@Z") => {
            hle_wostream_put as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?putback@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_W@Z",
        ) => hle_wistream_putback as *const () as usize,
        (
            MSVCP140_DLL,
            "?seekg@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z",
        ) => hle_wistream_seekg_fpos as *const () as usize,
        (
            MSVCP140_DLL,
            "?setbuf@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAPEAV12@PEA_W_J@Z",
        ) => hle_wstreambuf_setbuf as *const () as usize,
        (MSVCP140_DLL, "?sputc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAG_W@Z") => {
            hle_wstreambuf_sputc as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?sputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAA_JPEB_W_J@Z",
        ) => hle_wstreambuf_sputn as *const () as usize,
        (MSVCP140_DLL, "?sync@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAHXZ") => {
            hle_wstreambuf_sync as *const () as usize
        }
        (MSVCP140_DLL, "?uflow@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAGXZ") => {
            hle_wstreambuf_uflow as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    fn read_cstr(buf: &[u8]) -> String {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }

    fn read_wstr(buf: &[u16]) -> String {
        let end = buf.iter().position(|&w| w == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end])
    }

    unsafe fn setup_fake_wstream(
        sb: &mut [usize; 16],
        stream: &mut [u8; 0x80],
        vbtable: &mut [i32; 2],
        get_buf: &mut [u16],
        put_buf: &mut [u16],
    ) {
        let sb_base = sb.as_mut_ptr().cast::<u8>();
        ptr::write_unaligned(sb_base.add(0x08).cast::<usize>(), get_buf.as_ptr() as usize);
        ptr::write_unaligned(
            sb_base.add(0x10).cast::<usize>(),
            put_buf.as_mut_ptr() as usize,
        );
        ptr::write_unaligned(
            sb_base.add(0x18).cast::<usize>(),
            sb_base.add(0x08) as usize,
        );
        ptr::write_unaligned(
            sb_base.add(0x20).cast::<usize>(),
            sb_base.add(0x10) as usize,
        );
        ptr::write_unaligned(sb_base.add(0x28).cast::<usize>(), get_buf.as_ptr() as usize);
        ptr::write_unaligned(
            sb_base.add(0x30).cast::<usize>(),
            put_buf.as_mut_ptr() as usize,
        );
        ptr::write_unaligned(
            sb_base.add(0x38).cast::<usize>(),
            sb_base.add(0x28) as usize,
        );
        ptr::write_unaligned(
            sb_base.add(0x40).cast::<usize>(),
            sb_base.add(0x30) as usize,
        );
        ptr::write_unaligned(sb_base.add(0x48).cast::<i32>(), get_buf.len() as i32);
        ptr::write_unaligned(sb_base.add(0x4C).cast::<i32>(), put_buf.len() as i32);
        ptr::write_unaligned(
            sb_base.add(0x50).cast::<usize>(),
            sb_base.add(0x48) as usize,
        );
        ptr::write_unaligned(
            sb_base.add(0x58).cast::<usize>(),
            sb_base.add(0x4C) as usize,
        );

        vbtable[0] = 0;
        vbtable[1] = 0x10;
        ptr::write_unaligned(stream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
        init_wios_for_ostream(stream.as_mut_ptr().add(0x10), sb_base.cast());
    }

    #[test]
    fn all_29_batch11_symbols_resolve_and_classify() {
        let cases = [
            (UCRTBASE_DLL, "_makepath_s"),
            (UCRTBASE_DLL, "_wmakepath_s"),
            (UCRTBASE_DLL, "iswprint"),
            (UCRTBASE_DLL, "_mktemp"),
            (UCRTBASE_DLL, "_wtmpnam"),
            (
                MSVCP140_DLL,
                "??0?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@_N@Z",
            ),
            (MSVCP140_DLL, "??1?$basic_ostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ"),
            (MSVCP140_DLL, "??5?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@AEAH@Z"),
            (MSVCP140_DLL, "??5?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@AEAM@Z"),
            (MSVCP140_DLL, "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@I@Z"),
            (MSVCP140_DLL, "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@M@Z"),
            (
                MSVCP140_DLL,
                "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@P6AAEAV01@AEAV01@@Z@Z",
            ),
            (MSVCP140_DLL, "?_Lock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ"),
            (MSVCP140_DLL, "?_Osfx@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAXXZ"),
            (MSVCP140_DLL, "?_Unlock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ"),
            (MSVCP140_DLL, "?clear@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z"),
            (MSVCP140_DLL, "?flush@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@XZ"),
            (
                MSVCP140_DLL,
                "?getline@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@PEA_W_J_W@Z",
            ),
            (
                MSVCP140_DLL,
                "?ignore@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_JG@Z",
            ),
            (
                MSVCP140_DLL,
                "?imbue@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAXAEBVlocale@2@@Z",
            ),
            (MSVCP140_DLL, "?peek@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAGXZ"),
            (MSVCP140_DLL, "?put@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_W@Z"),
            (
                MSVCP140_DLL,
                "?putback@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_W@Z",
            ),
            (
                MSVCP140_DLL,
                "?seekg@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z",
            ),
            (
                MSVCP140_DLL,
                "?setbuf@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAPEAV12@PEA_W_J@Z",
            ),
            (MSVCP140_DLL, "?sputc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAG_W@Z"),
            (
                MSVCP140_DLL,
                "?sputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAA_JPEB_W_J@Z",
            ),
            (MSVCP140_DLL, "?sync@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAHXZ"),
            (MSVCP140_DLL, "?uflow@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAGXZ"),
        ];
        assert_eq!(cases.len(), 29);
        for (dll, sym) in cases {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn crt_makepath_mktemp_wtmpnam_and_iswprint() {
        unsafe {
            let mut out = [0u8; 128];
            assert_eq!(
                hle_makepath_s(
                    out.as_mut_ptr(),
                    out.len(),
                    c"C".as_ptr().cast(),
                    c"\\tmp\\mesh".as_ptr().cast(),
                    c"cube".as_ptr().cast(),
                    c"obj".as_ptr().cast(),
                ),
                0
            );
            assert_eq!(read_cstr(&out), "C:\\tmp\\mesh\\cube.obj");

            let mut tiny = [0u8; 4];
            assert_eq!(
                hle_makepath_s(
                    tiny.as_mut_ptr(),
                    tiny.len(),
                    c"C".as_ptr().cast(),
                    c"\\dir".as_ptr().cast(),
                    c"name".as_ptr().cast(),
                    c"ext".as_ptr().cast(),
                ),
                ERANGE
            );
            assert_eq!(tiny[0], 0);

            let mut wout = [0u16; 128];
            let drive: Vec<u16> = "D:\0".encode_utf16().collect();
            let dir: Vec<u16> = "\\a/\0".encode_utf16().collect();
            let fname: Vec<u16> = "mesh\0".encode_utf16().collect();
            let ext: Vec<u16> = ".vbo\0".encode_utf16().collect();
            assert_eq!(
                hle_wmakepath_s(
                    wout.as_mut_ptr(),
                    wout.len(),
                    drive.as_ptr(),
                    dir.as_ptr(),
                    fname.as_ptr(),
                    ext.as_ptr(),
                ),
                0
            );
            assert_eq!(read_wstr(&wout), "D:\\a/mesh.vbo");

            assert_ne!(hle_iswprint(u16::from(b'A')), 0);
            assert_eq!(hle_iswprint(0x0007), 0);

            let mut tmpl = *b"premake_XXXXXX\0";
            let ret = hle_mktemp(tmpl.as_mut_ptr());
            assert_eq!(ret, tmpl.as_mut_ptr());
            let s = read_cstr(&tmpl);
            assert!(s.starts_with("premake_a") && s.len() == 14);

            let p1 = hle_wtmpnam(ptr::null_mut());
            assert!(!p1.is_null());
            let mut ubuf = [0u16; 64];
            let p2 = hle_wtmpnam(ubuf.as_mut_ptr());
            assert_eq!(p2, ubuf.as_mut_ptr());
            assert!(read_wstr(&ubuf).starts_with("al_tmp_"));
        }
    }

    #[test]
    fn wide_istream_and_ostream_parse_and_format_obj_tokens() {
        unsafe {
            let mut input: Vec<u16> = "v -1.25 42\n#comment\n".encode_utf16().collect();
            let mut output = [0u16; 64];
            let mut sb = [0usize; 16];
            let mut stream = [0u8; 0x80];
            let mut vbt = [0i32; 2];
            setup_fake_wstream(&mut sb, &mut stream, &mut vbt, &mut input, &mut output);
            let st_ptr = stream.as_mut_ptr().cast::<c_void>();

            assert_eq!(hle_wistream_peek(st_ptr), u16::from(b'v'));
            let mut line_buf = [0u16; 4];
            hle_wistream_getline(st_ptr, line_buf.as_mut_ptr(), 2, u16::from(b' '));
            assert_eq!(read_wstr(&line_buf), "v");

            hle_wios_clear(stream.as_mut_ptr().add(0x10), 0, 0);
            let mut fv = 0.0f32;
            hle_wistream_op_shr_f32(st_ptr, &mut fv);
            assert!((fv + 1.25).abs() < 1e-6);

            let mut iv = 0i32;
            hle_wistream_op_shr_i32(st_ptr, &mut iv);
            assert_eq!(iv, 42);

            hle_wistream_ignore(st_ptr, 32, u16::from(b'\n'));
            assert_eq!(hle_wistream_peek(st_ptr), u16::from(b'#'));

            let mut out_line = [0u16; 32];
            hle_wistream_getline(st_ptr, out_line.as_mut_ptr(), 32, u16::from(b'\n'));
            assert_eq!(read_wstr(&out_line), "#comment");

            hle_wostream_op_shl_u32(st_ptr, 7);
            hle_wostream_put(st_ptr, u16::from(b' '));
            hle_wostream_op_shl_f32(st_ptr, 2.5);
            assert_eq!(read_wstr(&output), "7 2.5");
        }
    }
}
