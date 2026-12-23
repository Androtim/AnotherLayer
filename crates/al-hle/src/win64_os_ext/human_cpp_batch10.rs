//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch10`) closing
//! the missing exports surfaced by official prebuilt Windows x64 releases of
//! Microsoft DirectXTex (`texconv.exe`, MIT) and Neovim (`nvim.exe` + `lua51.dll`,
//! Apache-2.0):
//! - `msvcp140.dll`: wide-char `basic_ios<wchar_t>`, `basic_streambuf<wchar_t>`,
//!   `basic_istream<wchar_t>`, `ios_base::operator!`, `locale::global`, and
//!   `codecvt<wchar_t, char, _Mbstatet>` (`in`/`out`/`unshift`/`_Getcat`/`id`)
//! - `vcomp140.dll`: `_vcomp_flush`
//! - `ucrtbase.dll` (`api-ms-win-crt-convert-l1-1-0.dll` / `api-ms-win-crt-stdio-l1-1-0.dll`):
//!   `strtoimax`, `__stdio_common_vsprintf_p`, `__stdio_common_vfprintf_p`,
//!   `__stdio_common_vfprintf_s`, `__stdio_common_vswprintf_p`,
//!   `__stdio_common_vfwprintf_p`, `__stdio_common_vfwscanf`
//! - `kernel32.dll` / `kernelbase.dll`: `GetConsoleTitleA`
//! - `vcruntime140.dll` / `vcruntime140_1.dll`: `__DestructExceptionObject`
//! - `ws2_32.dll` / `wsock32.dll`: `getprotobyname`, `getprotobynumber`
//!
//! Built strictly from public Microsoft Win32 / MSVC C++ runtime specifications
//! with zero external crates and zero host sandbox escapes.

use super::{default_os_ext, read_cstr_bounded, ERROR_INVALID_PARAMETER, ERROR_SUCCESS};
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::OnceLock;

const MSVCP140_DLL: &str = "msvcp140.dll";
const VCOMP140_DLL: &str = "vcomp140.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";
const VCRUNTIME140_1_DLL: &str = "vcruntime140_1.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const IOS_STATE_OFFSET: usize = 0x10;
const IOS_BADBIT: i32 = 4;
const IOS_FAILBIT: i32 = 2;
const WEOF: u16 = 0xFFFF;
const WSANO_DATA: i32 = 11004;

// MSVC `codecvt_base::result` values.
const CODECVT_OK: i32 = 0;
const CODECVT_PARTIAL: i32 = 1;
const CODECVT_ERROR: i32 = 2;
const CODECVT_NOCONV: i32 = 3;

macro_rules! hcb10_abi_fn {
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

// ---- 1. Static MSVC locale / codecvt<wchar_t, char, _Mbstatet> singletons ----

static CODECVT_WCHAR_ID: AtomicUsize = AtomicUsize::new(5);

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
static GLOBAL_LOCIMP: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static CODECVT_WCHAR_FACET_OBJ: [AtomicUsize; 4] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static SINGLETON_INIT: OnceLock<()> = OnceLock::new();

hcb10_abi_fn!(pub hle_facet_dtor(this: *mut c_void, _flags: u32) -> *mut c_void {
    this
});

hcb10_abi_fn!(pub hle_facet_incref(_this: *mut c_void) {});

hcb10_abi_fn!(pub hle_facet_decref(_this: *mut c_void) -> *mut c_void {
    // Returning null prevents MSVC `std::locale` teardown from deleting our static singleton.
    ptr::null_mut()
});

fn ensure_singletons() {
    SINGLETON_INIT.get_or_init(|| {
        let vtbl_addr = FACET_VTABLE.as_ptr() as usize;
        FACET_VTABLE[0].store(hle_facet_dtor as *const () as usize, Ordering::Release);
        FACET_VTABLE[1].store(hle_facet_incref as *const () as usize, Ordering::Release);
        FACET_VTABLE[2].store(hle_facet_decref as *const () as usize, Ordering::Release);
        for slot in &FACET_VTABLE[3..] {
            slot.store(hle_facet_decref as *const () as usize, Ordering::Release);
        }
        GLOBAL_LOCIMP[0].store(vtbl_addr, Ordering::Release);
        GLOBAL_LOCIMP[1].store(1, Ordering::Release); // non-zero refcount
        CODECVT_WCHAR_FACET_OBJ[0].store(vtbl_addr, Ordering::Release);
        CODECVT_WCHAR_FACET_OBJ[1].store(1, Ordering::Release);
    });
}

#[inline]
unsafe fn write_global_locale(ret_locale: *mut [usize; 2]) -> *mut [usize; 2] {
    ensure_singletons();
    if is_valid_mut_ptr(ret_locale) {
        let locimp = GLOBAL_LOCIMP.as_ptr() as usize;
        ptr::write_unaligned(ret_locale, [locimp, locimp]);
    }
    ret_locale
}

// ---- 2. MSVC wide-char `basic_ios<wchar_t>` / `basic_streambuf<wchar_t>` / `basic_istream<wchar_t>` ----

unsafe fn init_wbasic_ios_layout(ios_ptr: *mut u8, sb: *mut c_void) {
    if !is_valid_mut_ptr(ios_ptr) {
        return;
    }
    ensure_singletons();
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
        GLOBAL_LOCIMP.as_ptr() as usize,
    );
    ptr::write_unaligned(ios_ptr.add(0x48).cast::<*mut c_void>(), sb);
    ptr::write_unaligned(ios_ptr.add(0x50).cast::<usize>(), 0);
    ptr::write_unaligned(ios_ptr.add(0x58).cast::<u16>(), u16::from(b' '));
}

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

unsafe fn init_wstreambuf_layout(this: *mut c_void) {
    if !is_valid_mut_ptr(this) {
        return;
    }
    ensure_singletons();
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
        GLOBAL_LOCIMP.as_ptr() as usize,
    );
}

unsafe fn wstreambuf_call_vslot_u16(this: *mut c_void, slot: usize) -> Option<u16> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
    if !is_valid_ptr(vtbl) || vtbl == FACET_VTABLE.as_ptr().cast::<usize>() {
        return None;
    }
    let fn_addr = ptr::read_unaligned(vtbl.add(slot));
    if fn_addr < MIN_VALID_GUEST_PTR {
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

unsafe fn wstreambuf_call_overflow(this: *mut c_void, ch: u16) -> Option<u16> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
    if !is_valid_ptr(vtbl) || vtbl == FACET_VTABLE.as_ptr().cast::<usize>() {
        return None;
    }
    let fn_addr = ptr::read_unaligned(vtbl.add(3));
    if fn_addr < MIN_VALID_GUEST_PTR {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        type OverflowFn = unsafe extern "win64" fn(*mut c_void, u16) -> u16;
        let func: OverflowFn = std::mem::transmute(fn_addr);
        Some(func(this, ch))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (fn_addr, ch);
        None
    }
}

unsafe fn wstreambuf_peek(this: *mut c_void) -> u16 {
    if !is_valid_mut_ptr(this) {
        return WEOF;
    }
    let base = this.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>());
    let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
        let cnt = ptr::read_unaligned(ig_count);
        let cur = ptr::read_unaligned(ig_next);
        if cnt > 0 && is_valid_mut_ptr(cur) {
            return ptr::read_unaligned(cur);
        }
    }
    // MSVC x64 `basic_streambuf::underflow` sits at vtable slot 6.
    wstreambuf_call_vslot_u16(this, 6).unwrap_or(WEOF)
}

unsafe fn wstreambuf_bump(this: *mut c_void) -> u16 {
    if !is_valid_mut_ptr(this) {
        return WEOF;
    }
    let base = this.cast::<u8>();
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
    // MSVC x64 `basic_streambuf::uflow` sits at vtable slot 7.
    wstreambuf_call_vslot_u16(this, 7).unwrap_or(WEOF)
}

hcb10_abi_fn!(pub hle_ios_base_not(this: *const u8) -> u8 {
    if !is_valid_ptr(this) {
        return 1;
    }
    let state = unsafe { ptr::read_unaligned(this.add(IOS_STATE_OFFSET).cast::<i32>()) };
    u8::from((state & (IOS_FAILBIT | IOS_BADBIT)) != 0)
});

hcb10_abi_fn!(pub hle_wios_ctor(this: *mut c_void) -> *mut c_void {
    unsafe { init_wbasic_ios_layout(this.cast::<u8>(), ptr::null_mut()) };
    this
});

hcb10_abi_fn!(pub hle_wios_dtor(_this: *mut c_void) {});

hcb10_abi_fn!(pub hle_wios_setstate(this: *mut u8, state: i32, _reraise: u8) {
    if is_valid_mut_ptr(this) {
        unsafe {
            let p = this.add(IOS_STATE_OFFSET).cast::<i32>();
            let cur = ptr::read_unaligned(p);
            ptr::write_unaligned(p, cur | state);
        }
    }
});

hcb10_abi_fn!(pub hle_wios_widen(_this: *const u8, ch: i8) -> u16 {
    u16::from(ch as u8)
});

hcb10_abi_fn!(pub hle_wios_imbue(
    _this: *mut c_void,
    ret_locale: *mut [usize; 2],
    _new_loc: *const [usize; 2],
) -> *mut [usize; 2] {
    unsafe { write_global_locale(ret_locale) }
});

hcb10_abi_fn!(pub hle_wstreambuf_ctor(this: *mut c_void) -> *mut c_void {
    unsafe { init_wstreambuf_layout(this) };
    this
});

hcb10_abi_fn!(pub hle_wstreambuf_dtor(_this: *mut c_void) {});

hcb10_abi_fn!(pub hle_wstreambuf_init(this: *mut c_void) {
    unsafe { init_wstreambuf_layout(this) };
});

hcb10_abi_fn!(pub hle_wstreambuf_getloc(
    _this: *const c_void,
    ret_locale: *mut [usize; 2],
) -> *mut [usize; 2] {
    unsafe { write_global_locale(ret_locale) }
});

hcb10_abi_fn!(pub hle_wstreambuf_sbumpc(this: *mut c_void) -> u16 {
    unsafe { wstreambuf_bump(this) }
});

hcb10_abi_fn!(pub hle_wstreambuf_sgetc(this: *mut c_void) -> u16 {
    unsafe { wstreambuf_peek(this) }
});

hcb10_abi_fn!(pub hle_wstreambuf_snextc(this: *mut c_void) -> u16 {
    if unsafe { wstreambuf_bump(this) } == WEOF {
        return WEOF;
    }
    unsafe { wstreambuf_peek(this) }
});

hcb10_abi_fn!(pub hle_wstreambuf_showmanyc(_this: *mut c_void) -> i64 {
    0
});

hcb10_abi_fn!(pub hle_wstreambuf_xsgetn(this: *mut c_void, buf: *mut u16, count: i64) -> i64 {
    if count <= 0 || !is_valid_mut_ptr(this) || !is_valid_mut_ptr(buf) {
        return 0;
    }
    let total = count as usize;
    let mut copied = 0usize;
    let base = this.cast::<u8>();
    unsafe {
        let ig_next = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u16>());
        let ig_count = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
        while copied < total {
            if is_valid_mut_ptr(ig_next) && is_valid_mut_ptr(ig_count) {
                let cnt = ptr::read_unaligned(ig_count);
                let cur = ptr::read_unaligned(ig_next);
                if cnt > 0 && is_valid_mut_ptr(cur) {
                    let chunk = (total - copied).min(cnt as usize);
                    ptr::copy_nonoverlapping(cur, buf.add(copied), chunk);
                    ptr::write_unaligned(ig_next, cur.add(chunk));
                    ptr::write_unaligned(ig_count, cnt - chunk as i32);
                    copied += chunk;
                    continue;
                }
            }
            let ch = wstreambuf_call_vslot_u16(this, 7).unwrap_or(WEOF);
            if ch == WEOF {
                break;
            }
            ptr::write_unaligned(buf.add(copied), ch);
            copied += 1;
        }
    }
    copied as i64
});

hcb10_abi_fn!(pub hle_wstreambuf_xsputn(this: *mut c_void, buf: *const u16, count: i64) -> i64 {
    if count <= 0 || !is_valid_mut_ptr(this) || !is_valid_ptr(buf) {
        return 0;
    }
    let total = count as usize;
    let mut written = 0usize;
    let base = this.cast::<u8>();
    unsafe {
        let ig_pnext = ptr::read_unaligned(base.add(0x40).cast::<*mut *mut u16>());
        let ig_pcount = ptr::read_unaligned(base.add(0x58).cast::<*mut i32>());
        while written < total {
            if is_valid_mut_ptr(ig_pnext) && is_valid_mut_ptr(ig_pcount) {
                let pcount = ptr::read_unaligned(ig_pcount);
                let pnext = ptr::read_unaligned(ig_pnext);
                if pcount > 0 && is_valid_mut_ptr(pnext) {
                    let chunk = (total - written).min(pcount as usize);
                    ptr::copy_nonoverlapping(buf.add(written), pnext, chunk);
                    ptr::write_unaligned(ig_pnext, pnext.add(chunk));
                    ptr::write_unaligned(ig_pcount, pcount - chunk as i32);
                    written += chunk;
                    continue;
                }
            }
            let ch = ptr::read_unaligned(buf.add(written));
            match wstreambuf_call_overflow(this, ch) {
                Some(res) if res != WEOF => written += 1,
                _ => break,
            }
        }
    }
    written as i64
});

hcb10_abi_fn!(pub hle_wistream_ctor(
    this: *mut c_void,
    sb: *mut c_void,
    _is_std: u8,
) -> *mut c_void {
    if is_valid_mut_ptr(this) {
        unsafe {
            ptr::write_unaligned(this.cast::<u8>().add(0x08).cast::<i64>(), 0);
            if let Some(ios_ptr) = resolve_ios_vbase(this) {
                init_wbasic_ios_layout(ios_ptr, sb);
            }
        }
    }
    this
});

hcb10_abi_fn!(pub hle_wistream_dtor(_this: *mut c_void) {});

hcb10_abi_fn!(pub hle_wistream_ipfx(this: *mut c_void, _noskip: u8) -> u8 {
    if is_valid_mut_ptr(this) {
        let ios_ptr = unsafe { resolve_ios_vbase(this) }.unwrap_or(this.cast::<u8>());
        let state = unsafe { ptr::read_unaligned(ios_ptr.add(IOS_STATE_OFFSET).cast::<i32>()) };
        if state == 0 {
            return 1;
        }
    }
    0
});

// ---- 3. `locale::global` and `codecvt<wchar_t, char, _Mbstatet>` ----

hcb10_abi_fn!(pub hle_locale_global(
    ret_locale: *mut [usize; 2],
    _new_loc: *const [usize; 2],
) -> *mut [usize; 2] {
    unsafe { write_global_locale(ret_locale) }
});

hcb10_abi_fn!(pub hle_codecvt_wchar_getcat(
    p_facet: *mut *const c_void,
    _loc: *const c_void,
) -> usize {
    ensure_singletons();
    if is_valid_mut_ptr(p_facet) {
        let cur = unsafe { ptr::read_unaligned(p_facet) };
        if cur.is_null() {
            unsafe {
                ptr::write_unaligned(p_facet, CODECVT_WCHAR_FACET_OBJ.as_ptr() as *const c_void);
            }
        }
    }
    2 // std::locale::ctype
});

hcb10_abi_fn!(pub hle_codecvt_wchar_in(
    _this: *const c_void,
    _state: *mut c_void,
    from: *const u8,
    from_end: *const u8,
    from_next: *mut *const u8,
    to: *mut u16,
    to_end: *mut u16,
    to_next: *mut *mut u16,
) -> i32 {
    let mut fi = from;
    let mut ti = to;
    let mut result = CODECVT_OK;

    if is_valid_ptr(from) && is_valid_ptr(from_end) && from_end >= from && is_valid_mut_ptr(to) && is_valid_mut_ptr(to_end) && to_end >= to {
        let in_len = (from_end as usize) - (from as usize);
        let out_cap = ((to_end as usize) - (to as usize)) / 2;
        let in_slice = unsafe { std::slice::from_raw_parts(from, in_len) };
        let mut src = 0usize;
        let mut dst = 0usize;

        while src < in_slice.len() {
            if dst >= out_cap {
                result = CODECVT_PARTIAL;
                break;
            }
            let b0 = in_slice[src];
            if b0 < 0x80 {
                unsafe { ptr::write_unaligned(to.add(dst), u16::from(b0)) };
                src += 1;
                dst += 1;
                continue;
            }
            let rem = &in_slice[src..];
            match std::str::from_utf8(rem) {
                Ok(s) => {
                    let Some(ch) = s.chars().next() else { break };
                    let mut buf = [0u16; 2];
                    let enc = ch.encode_utf16(&mut buf);
                    if dst + enc.len() > out_cap {
                        result = CODECVT_PARTIAL;
                        break;
                    }
                    for &u in enc.iter() {
                        unsafe { ptr::write_unaligned(to.add(dst), u) };
                        dst += 1;
                    }
                    src += ch.len_utf8();
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        let s = unsafe { std::str::from_utf8_unchecked(&rem[..valid]) };
                        let mut stopped = false;
                        for ch in s.chars() {
                            let mut buf = [0u16; 2];
                            let enc = ch.encode_utf16(&mut buf);
                            if dst + enc.len() > out_cap {
                                result = CODECVT_PARTIAL;
                                stopped = true;
                                break;
                            }
                            for &u in enc.iter() {
                                unsafe { ptr::write_unaligned(to.add(dst), u) };
                                dst += 1;
                            }
                            src += ch.len_utf8();
                        }
                        if stopped {
                            break;
                        }
                    } else if e.error_len().is_none() {
                        result = CODECVT_PARTIAL;
                        break;
                    } else {
                        result = CODECVT_ERROR;
                        break;
                    }
                }
            }
        }
        fi = unsafe { from.add(src) };
        ti = unsafe { to.add(dst) };
    }

    if is_valid_mut_ptr(from_next) {
        unsafe { ptr::write_unaligned(from_next, fi) };
    }
    if is_valid_mut_ptr(to_next) {
        unsafe { ptr::write_unaligned(to_next, ti) };
    }
    result
});

hcb10_abi_fn!(pub hle_codecvt_wchar_out(
    _this: *const c_void,
    _state: *mut c_void,
    from: *const u16,
    from_end: *const u16,
    from_next: *mut *const u16,
    to: *mut u8,
    to_end: *mut u8,
    to_next: *mut *mut u8,
) -> i32 {
    let mut fi = from;
    let mut ti = to;
    let mut result = CODECVT_OK;

    if is_valid_ptr(from) && is_valid_ptr(from_end) && from_end >= from && is_valid_mut_ptr(to) && is_valid_mut_ptr(to_end) && to_end >= to {
        let in_len = ((from_end as usize) - (from as usize)) / 2;
        let out_cap = (to_end as usize) - (to as usize);
        let mut src = 0usize;
        let mut dst = 0usize;

        while src < in_len {
            let u0 = unsafe { ptr::read_unaligned(from.add(src)) };
            let (ch, units) = if (0xD800..=0xDBFF).contains(&u0) {
                if src + 1 >= in_len {
                    result = CODECVT_PARTIAL;
                    break;
                }
                let u1 = unsafe { ptr::read_unaligned(from.add(src + 1)) };
                if !(0xDC00..=0xDFFF).contains(&u1) {
                    result = CODECVT_ERROR;
                    break;
                }
                let cp = 0x10000 + (((u0 as u32 - 0xD800) << 10) | (u1 as u32 - 0xDC00));
                match char::from_u32(cp) {
                    Some(c) => (c, 2usize),
                    None => {
                        result = CODECVT_ERROR;
                        break;
                    }
                }
            } else if (0xDC00..=0xDFFF).contains(&u0) {
                result = CODECVT_ERROR;
                break;
            } else {
                match char::from_u32(u32::from(u0)) {
                    Some(c) => (c, 1usize),
                    None => {
                        result = CODECVT_ERROR;
                        break;
                    }
                }
            };
            let mut utf8 = [0u8; 4];
            let enc = ch.encode_utf8(&mut utf8).as_bytes();
            if dst + enc.len() > out_cap {
                result = CODECVT_PARTIAL;
                break;
            }
            unsafe {
                ptr::copy_nonoverlapping(enc.as_ptr(), to.add(dst), enc.len());
            }
            src += units;
            dst += enc.len();
        }
        fi = unsafe { from.add(src) };
        ti = unsafe { to.add(dst) };
    }

    if is_valid_mut_ptr(from_next) {
        unsafe { ptr::write_unaligned(from_next, fi) };
    }
    if is_valid_mut_ptr(to_next) {
        unsafe { ptr::write_unaligned(to_next, ti) };
    }
    result
});

hcb10_abi_fn!(pub hle_codecvt_wchar_unshift(
    _this: *const c_void,
    _state: *mut c_void,
    to: *mut u8,
    _to_end: *mut u8,
    to_next: *mut *mut u8,
) -> i32 {
    if is_valid_mut_ptr(to_next) {
        unsafe { ptr::write_unaligned(to_next, to) };
    }
    CODECVT_NOCONV
});

// ---- 4. `vcomp140.dll!_vcomp_flush` ----

hcb10_abi_fn!(pub hle_vcomp_flush() {
    fence(Ordering::SeqCst);
});

// ---- 5. `ucrtbase.dll!strtoimax` ----

hcb10_abi_fn!(pub hle_crt_strtoimax(
    nptr: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> i64 {
    // SAFETY: Identical Win64 ABI contract to `godot_batch4::hle_crt_strtoll`.
    unsafe { super::godot_batch4::hle_crt_strtoll(nptr, endptr, base) }
});

// ---- 6. `kernel32.dll!GetConsoleTitleA` ----

hcb10_abi_fn!(pub hle_get_console_title_a(
    lp_console_title: *mut u8,
    n_size: u32,
) -> u32 {
    if !is_valid_mut_ptr(lp_console_title) || n_size == 0 {
        default_os_ext()
            .godot_batch2
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let title = default_os_ext().cli_batch6_ext.get_console_title();
    let bytes = title.as_bytes();
    let max_bytes = (n_size as usize).saturating_sub(1);
    let copy_len = bytes.len().min(max_bytes);
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), lp_console_title, copy_len);
        }
        ptr::write_unaligned(lp_console_title.add(copy_len), 0);
    }
    default_os_ext().godot_batch2.set_last_error(ERROR_SUCCESS);
    copy_len as u32
});

// ---- 7. `vcruntime140.dll!__DestructExceptionObject` ----

hcb10_abi_fn!(pub hle_destruct_exception_object(
    _p_except: *mut c_void,
    _throw_not_allowed: u8,
) {});

// ---- 8. `ws2_32.dll!getprotobyname` & `getprotobynumber` ----

#[repr(C)]
struct ProtoentStorage {
    p_name: *const u8,
    p_aliases: *const *const u8,
    p_proto: i16,
}

#[repr(transparent)]
struct SyncProtoCell(std::cell::UnsafeCell<ProtoentStorage>);

// SAFETY: Fixed-layout static Winsock protocol descriptors exposed read-only via ABI pointers.
unsafe impl Sync for SyncProtoCell {}

impl SyncProtoCell {
    const fn new(val: ProtoentStorage) -> Self {
        Self(std::cell::UnsafeCell::new(val))
    }

    fn as_mut_ptr(&self) -> *mut c_void {
        self.0.get().cast::<c_void>()
    }
}

static PROTO_ALIASES_EMPTY: [usize; 1] = [0];

static PROTO_IP: SyncProtoCell = SyncProtoCell::new(ProtoentStorage {
    p_name: c"ip".as_ptr().cast(),
    p_aliases: (&raw const PROTO_ALIASES_EMPTY).cast(),
    p_proto: 0,
});
static PROTO_ICMP: SyncProtoCell = SyncProtoCell::new(ProtoentStorage {
    p_name: c"icmp".as_ptr().cast(),
    p_aliases: (&raw const PROTO_ALIASES_EMPTY).cast(),
    p_proto: 1,
});
static PROTO_IGMP: SyncProtoCell = SyncProtoCell::new(ProtoentStorage {
    p_name: c"igmp".as_ptr().cast(),
    p_aliases: (&raw const PROTO_ALIASES_EMPTY).cast(),
    p_proto: 2,
});
static PROTO_TCP: SyncProtoCell = SyncProtoCell::new(ProtoentStorage {
    p_name: c"tcp".as_ptr().cast(),
    p_aliases: (&raw const PROTO_ALIASES_EMPTY).cast(),
    p_proto: 6,
});
static PROTO_UDP: SyncProtoCell = SyncProtoCell::new(ProtoentStorage {
    p_name: c"udp".as_ptr().cast(),
    p_aliases: (&raw const PROTO_ALIASES_EMPTY).cast(),
    p_proto: 17,
});
static PROTO_IPV6: SyncProtoCell = SyncProtoCell::new(ProtoentStorage {
    p_name: c"ipv6".as_ptr().cast(),
    p_aliases: (&raw const PROTO_ALIASES_EMPTY).cast(),
    p_proto: 41,
});
static PROTO_ICMPV6: SyncProtoCell = SyncProtoCell::new(ProtoentStorage {
    p_name: c"icmpv6".as_ptr().cast(),
    p_aliases: (&raw const PROTO_ALIASES_EMPTY).cast(),
    p_proto: 58,
});

hcb10_abi_fn!(pub hle_getprotobyname(name: *const u8) -> *mut c_void {
    let Some(s) = (unsafe { read_cstr_bounded(name, 128) }) else {
        default_os_ext()
            .godot_batch2
            .set_last_error(WSANO_DATA as u32);
        return ptr::null_mut();
    };
    let res = match s.to_ascii_lowercase().as_str() {
        "ip" | "hopopt" => Some(PROTO_IP.as_mut_ptr()),
        "icmp" => Some(PROTO_ICMP.as_mut_ptr()),
        "igmp" => Some(PROTO_IGMP.as_mut_ptr()),
        "tcp" => Some(PROTO_TCP.as_mut_ptr()),
        "udp" => Some(PROTO_UDP.as_mut_ptr()),
        "ipv6" => Some(PROTO_IPV6.as_mut_ptr()),
        "icmpv6" | "ipv6-icmp" => Some(PROTO_ICMPV6.as_mut_ptr()),
        _ => None,
    };
    match res {
        Some(p) => {
            default_os_ext().godot_batch2.set_last_error(ERROR_SUCCESS);
            p
        }
        None => {
            default_os_ext()
                .godot_batch2
                .set_last_error(WSANO_DATA as u32);
            ptr::null_mut()
        }
    }
});

hcb10_abi_fn!(pub hle_getprotobynumber(number: i32) -> *mut c_void {
    let res = match number {
        0 => Some(PROTO_IP.as_mut_ptr()),
        1 => Some(PROTO_ICMP.as_mut_ptr()),
        2 => Some(PROTO_IGMP.as_mut_ptr()),
        6 => Some(PROTO_TCP.as_mut_ptr()),
        17 => Some(PROTO_UDP.as_mut_ptr()),
        41 => Some(PROTO_IPV6.as_mut_ptr()),
        58 => Some(PROTO_ICMPV6.as_mut_ptr()),
        _ => None,
    };
    match res {
        Some(p) => {
            default_os_ext().godot_batch2.set_last_error(ERROR_SUCCESS);
            p
        }
        None => {
            default_os_ext()
                .godot_batch2
                .set_last_error(WSANO_DATA as u32);
            ptr::null_mut()
        }
    }
});

// ---- 9. Dispatch tables ----

/// Classifies exports owned by `human_cpp_batch10`.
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
        (MSVCP140_DLL, "??7ios_base@std@@QEBA_NXZ") => hle_ios_base_not as *const () as usize,
        (MSVCP140_DLL, "??0?$basic_ios@_WU?$char_traits@_W@std@@@std@@IEAA@XZ") => {
            hle_wios_ctor as *const () as usize
        }
        (MSVCP140_DLL, "??1?$basic_ios@_WU?$char_traits@_W@std@@@std@@UEAA@XZ") => {
            hle_wios_dtor as *const () as usize
        }
        (MSVCP140_DLL, "?setstate@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z") => {
            hle_wios_setstate as *const () as usize
        }
        (MSVCP140_DLL, "?widen@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBA_WD@Z") => {
            hle_wios_widen as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?imbue@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z",
        ) => hle_wios_imbue as *const () as usize,
        (MSVCP140_DLL, "??0?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAA@XZ") => {
            hle_wstreambuf_ctor as *const () as usize
        }
        (MSVCP140_DLL, "??1?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAA@XZ") => {
            hle_wstreambuf_dtor as *const () as usize
        }
        (MSVCP140_DLL, "?_Init@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXXZ") => {
            hle_wstreambuf_init as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?getloc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEBA?AVlocale@2@XZ",
        ) => hle_wstreambuf_getloc as *const () as usize,
        (MSVCP140_DLL, "?sbumpc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAGXZ") => {
            hle_wstreambuf_sbumpc as *const () as usize
        }
        (MSVCP140_DLL, "?sgetc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAGXZ") => {
            hle_wstreambuf_sgetc as *const () as usize
        }
        (MSVCP140_DLL, "?snextc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAGXZ") => {
            hle_wstreambuf_snextc as *const () as usize
        }
        (MSVCP140_DLL, "?showmanyc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JXZ") => {
            hle_wstreambuf_showmanyc as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?xsgetn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEA_W_J@Z",
        ) => hle_wstreambuf_xsgetn as *const () as usize,
        (
            MSVCP140_DLL,
            "?xsputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEB_W_J@Z",
        ) => hle_wstreambuf_xsputn as *const () as usize,
        (
            MSVCP140_DLL,
            "??0?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@_N@Z",
        ) => hle_wistream_ctor as *const () as usize,
        (MSVCP140_DLL, "??1?$basic_istream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ") => {
            hle_wistream_dtor as *const () as usize
        }
        (MSVCP140_DLL, "?_Ipfx@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAA_N_N@Z") => {
            hle_wistream_ipfx as *const () as usize
        }
        (MSVCP140_DLL, "?global@locale@std@@SA?AV12@AEBV12@@Z") => {
            hle_locale_global as *const () as usize
        }
        (MSVCP140_DLL, "?id@?$codecvt@_WDU_Mbstatet@@@std@@2V0locale@2@A") => {
            (&raw const CODECVT_WCHAR_ID) as usize
        }
        (
            MSVCP140_DLL,
            "?_Getcat@?$codecvt@_WDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
        ) => hle_codecvt_wchar_getcat as *const () as usize,
        (
            MSVCP140_DLL,
            "?in@?$codecvt@_WDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEA_W3AEAPEA_W@Z",
        ) => hle_codecvt_wchar_in as *const () as usize,
        (
            MSVCP140_DLL,
            "?out@?$codecvt@_WDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEB_W1AEAPEB_WPEAD3AEAPEAD@Z",
        ) => hle_codecvt_wchar_out as *const () as usize,
        (
            MSVCP140_DLL,
            "?unshift@?$codecvt@_WDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
        ) => hle_codecvt_wchar_unshift as *const () as usize,
        (VCOMP140_DLL, "_vcomp_flush") => hle_vcomp_flush as *const () as usize,
        (UCRTBASE_DLL, "strtoimax") => hle_crt_strtoimax as *const () as usize,
        (UCRTBASE_DLL, "__stdio_common_vsprintf_p") => {
            super::ucrt_cli_ext::hle_crt_stdio_common_vsprintf as *const () as usize
        }
        (UCRTBASE_DLL, "__stdio_common_vfprintf_p" | "__stdio_common_vfprintf_s") => {
            super::ucrt_cli_ext::hle_crt_stdio_common_vfprintf as *const () as usize
        }
        (UCRTBASE_DLL, "__stdio_common_vswprintf_p") => {
            super::cli_batch8_ext::hle_crt_stdio_common_vswprintf as *const () as usize
        }
        (UCRTBASE_DLL, "__stdio_common_vfwprintf_p") => {
            super::cli_batch18_ext::hle_crt_stdio_common_vfwprintf as *const () as usize
        }
        (UCRTBASE_DLL, "__stdio_common_vfwscanf") => {
            super::gui_apps_batch8::hle_stdio_common_vfscanf as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetConsoleTitleA") => {
            hle_get_console_title_a as *const () as usize
        }
        (VCRUNTIME140_DLL | VCRUNTIME140_1_DLL, "__DestructExceptionObject") => {
            hle_destruct_exception_object as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "getprotobyname" | "#53") => {
            hle_getprotobyname as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "getprotobynumber" | "#54") => {
            hle_getprotobynumber as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;
    use std::ffi::CStr;

    #[test]
    fn all_37_batch10_symbols_resolve_and_classify() {
        let cases = [
            (MSVCP140_DLL, "??7ios_base@std@@QEBA_NXZ"),
            (
                MSVCP140_DLL,
                "??0?$basic_ios@_WU?$char_traits@_W@std@@@std@@IEAA@XZ",
            ),
            (
                MSVCP140_DLL,
                "??1?$basic_ios@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
            ),
            (
                MSVCP140_DLL,
                "?setstate@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z",
            ),
            (
                MSVCP140_DLL,
                "?widen@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEBA_WD@Z",
            ),
            (
                MSVCP140_DLL,
                "?imbue@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z",
            ),
            (
                MSVCP140_DLL,
                "??0?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAA@XZ",
            ),
            (
                MSVCP140_DLL,
                "??1?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
            ),
            (
                MSVCP140_DLL,
                "?_Init@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAXXZ",
            ),
            (
                MSVCP140_DLL,
                "?getloc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEBA?AVlocale@2@XZ",
            ),
            (
                MSVCP140_DLL,
                "?sbumpc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAGXZ",
            ),
            (
                MSVCP140_DLL,
                "?sgetc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAGXZ",
            ),
            (
                MSVCP140_DLL,
                "?snextc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAGXZ",
            ),
            (
                MSVCP140_DLL,
                "?showmanyc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JXZ",
            ),
            (
                MSVCP140_DLL,
                "?xsgetn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEA_W_J@Z",
            ),
            (
                MSVCP140_DLL,
                "?xsputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEB_W_J@Z",
            ),
            (
                MSVCP140_DLL,
                "??0?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@_N@Z",
            ),
            (
                MSVCP140_DLL,
                "??1?$basic_istream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
            ),
            (
                MSVCP140_DLL,
                "?_Ipfx@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAA_N_N@Z",
            ),
            (MSVCP140_DLL, "?global@locale@std@@SA?AV12@AEBV12@@Z"),
            (
                MSVCP140_DLL,
                "?id@?$codecvt@_WDU_Mbstatet@@@std@@2V0locale@2@A",
            ),
            (
                MSVCP140_DLL,
                "?_Getcat@?$codecvt@_WDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
            ),
            (
                MSVCP140_DLL,
                "?in@?$codecvt@_WDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEA_W3AEAPEA_W@Z",
            ),
            (
                MSVCP140_DLL,
                "?out@?$codecvt@_WDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEB_W1AEAPEB_WPEAD3AEAPEAD@Z",
            ),
            (
                MSVCP140_DLL,
                "?unshift@?$codecvt@_WDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
            ),
            (VCOMP140_DLL, "_vcomp_flush"),
            ("api-ms-win-crt-convert-l1-1-0.dll", "strtoimax"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vsprintf_p"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vfprintf_p"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vfprintf_s"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vswprintf_p"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vfwprintf_p"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vfwscanf"),
            (KERNEL32_DLL, "GetConsoleTitleA"),
            (VCRUNTIME140_DLL, "__DestructExceptionObject"),
            (WS2_32_DLL, "getprotobyname"),
            (WS2_32_DLL, "getprotobynumber"),
        ];
        for (dll, sym) in cases {
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing export {dll}!{sym}"
            );
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "wrong classification for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn wide_streambuf_and_codecvt_roundtrip() {
        unsafe {
            let mut sb = [0u8; 0x80];
            hle_wstreambuf_ctor(sb.as_mut_ptr().cast());
            let mut data: [u16; 4] = [b'A' as u16, b'B' as u16, b'C' as u16, b'D' as u16];
            let mut gnext = data.as_mut_ptr();
            let mut gcount: i32 = 4;
            ptr::write_unaligned(
                sb.as_mut_ptr().add(0x38).cast::<*mut *mut u16>(),
                &mut gnext,
            );
            ptr::write_unaligned(sb.as_mut_ptr().add(0x50).cast::<*mut i32>(), &mut gcount);

            assert_eq!(hle_wstreambuf_sgetc(sb.as_mut_ptr().cast()), b'A' as u16);
            assert_eq!(hle_wstreambuf_sbumpc(sb.as_mut_ptr().cast()), b'A' as u16);
            assert_eq!(hle_wstreambuf_snextc(sb.as_mut_ptr().cast()), b'C' as u16);
            let mut out = [0u16; 4];
            assert_eq!(
                hle_wstreambuf_xsgetn(sb.as_mut_ptr().cast(), out.as_mut_ptr(), 4),
                2
            );
            assert_eq!(&out[..2], &[b'C' as u16, b'D' as u16]);

            // Roundtrip UTF-8 <-> UTF-16 including BMP and astral code point.
            let sample = "Hi café 🚀";
            let src = sample.as_bytes();
            let mut wide = [0u16; 32];
            let mut src_next = ptr::null();
            let mut wide_next = ptr::null_mut();
            let mut mbstate = [0u8; 8];
            let rc_in = hle_codecvt_wchar_in(
                ptr::null(),
                mbstate.as_mut_ptr().cast(),
                src.as_ptr(),
                src.as_ptr().add(src.len()),
                &mut src_next,
                wide.as_mut_ptr(),
                wide.as_mut_ptr().add(wide.len()),
                &mut wide_next,
            );
            assert_eq!(rc_in, CODECVT_OK);
            let wlen = wide_next.offset_from(wide.as_mut_ptr()) as usize;

            let mut utf8_out = [0u8; 64];
            let mut wsrc_next = ptr::null();
            let mut uout_next = ptr::null_mut();
            let rc_out = hle_codecvt_wchar_out(
                ptr::null(),
                mbstate.as_mut_ptr().cast(),
                wide.as_ptr(),
                wide.as_ptr().add(wlen),
                &mut wsrc_next,
                utf8_out.as_mut_ptr(),
                utf8_out.as_mut_ptr().add(utf8_out.len()),
                &mut uout_next,
            );
            assert_eq!(rc_out, CODECVT_OK);
            let ulen = uout_next.offset_from(utf8_out.as_mut_ptr()) as usize;
            assert_eq!(std::str::from_utf8(&utf8_out[..ulen]).unwrap(), sample);

            let mut unshift_next = ptr::null_mut();
            assert_eq!(
                hle_codecvt_wchar_unshift(
                    ptr::null(),
                    mbstate.as_mut_ptr().cast(),
                    utf8_out.as_mut_ptr(),
                    utf8_out.as_mut_ptr().add(utf8_out.len()),
                    &mut unshift_next,
                ),
                CODECVT_NOCONV
            );
            assert_eq!(unshift_next, utf8_out.as_mut_ptr());
        }
    }

    #[test]
    fn wide_ios_and_istream_state_transitions() {
        unsafe {
            let vbtable: [i32; 2] = [0, 0x10];
            let mut stream = [0u8; 0x80];
            ptr::write_unaligned(stream.as_mut_ptr().cast::<*const i32>(), vbtable.as_ptr());
            let mut sb = [0u8; 0x80];
            hle_wstreambuf_ctor(sb.as_mut_ptr().cast());
            hle_wistream_ctor(stream.as_mut_ptr().cast(), sb.as_mut_ptr().cast(), 0);
            let ios = stream.as_mut_ptr().add(0x10);
            assert_eq!(hle_ios_base_not(ios), 0);
            assert_eq!(hle_wistream_ipfx(stream.as_mut_ptr().cast(), 0), 1);
            assert_eq!(hle_wios_widen(ios, b'Z' as i8), b'Z' as u16);
            hle_wios_setstate(ios, IOS_FAILBIT, 0);
            assert_eq!(hle_ios_base_not(ios), 1);
            assert_eq!(hle_wistream_ipfx(stream.as_mut_ptr().cast(), 0), 0);

            let mut loc = [0usize; 2];
            let ret = hle_locale_global(&mut loc, ptr::null());
            assert_eq!(ret, &raw mut loc);
            assert_ne!(loc[0], 0);
            let mut facet = ptr::null();
            assert_eq!(hle_codecvt_wchar_getcat(&mut facet, ptr::null()), 2);
            assert!(!facet.is_null());
        }
    }

    #[test]
    fn crt_console_vcomp_and_protoent_contracts() {
        unsafe {
            let mut end = ptr::null();
            assert_eq!(
                hle_crt_strtoimax(c"-42xyz".as_ptr().cast(), &mut end, 10),
                -42
            );
            assert_eq!(CStr::from_ptr(end.cast()).to_str().unwrap(), "xyz");

            hle_vcomp_flush();
            hle_destruct_exception_object(ptr::null_mut(), 0);

            let mut title_buf = [0u8; 64];
            let len = hle_get_console_title_a(title_buf.as_mut_ptr(), title_buf.len() as u32);
            assert_eq!(title_buf[len as usize], 0);

            let tcp = hle_getprotobyname(c"TCP".as_ptr().cast()).cast::<ProtoentStorage>();
            assert!(!tcp.is_null());
            assert_eq!((*tcp).p_proto, 6);
            assert_eq!(
                CStr::from_ptr((*tcp).p_name.cast()).to_str().unwrap(),
                "tcp"
            );

            let udp = hle_getprotobynumber(17).cast::<ProtoentStorage>();
            assert!(!udp.is_null());
            assert_eq!((*udp).p_proto, 17);
            assert_eq!(
                CStr::from_ptr((*udp).p_name.cast()).to_str().unwrap(),
                "udp"
            );

            assert!(hle_getprotobyname(c"no_such_proto".as_ptr().cast()).is_null());
            assert!(hle_getprotobynumber(254).is_null());

            // Regression check: MSVC x64 `std::_Locinfo` ctor must not clobber stack cookie past +0x68.
            let mut locinfo_frame = [0xA5u8; 0x90];
            super::super::human_cpp_batch2::hle_locinfo_ctor_cat(
                locinfo_frame.as_mut_ptr(),
                0x3F,
                c"C".as_ptr().cast(),
            );
            assert!(locinfo_frame[..0x68].iter().all(|&b| b == 0));
            assert!(locinfo_frame[0x68..].iter().all(|&b| b == 0xA5));
        }
    }
}
