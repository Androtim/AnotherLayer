//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch14`) closing
//! the missing MSVC `MSVCP140.dll` iostream exports surfaced by official prebuilt
//! Windows x64 `assimp/assimp` `v6.0.6` (`assimp-vc145-mt.dll`, BSD-3-Clause),
//! alongside M12 live verification of `jqlang/jq` `v1.8.2` (MIT),
//! `lz4/lz4` `v1.11.1` (BSD-2-Clause), `nasm` / `ndisasm` `3.02` (BSD-2-Clause),
//! `ARM-software/astc-encoder` `5.7.1` (Apache-2.0), and `microsoft/DirectXTex`
//! `dec2026` (`texconv.exe`, MIT).
//!
//! Built strictly from public MSVC x64 STL ABI contracts with zero external
//! crates and zero host sandbox escapes.

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;

const MSVCP140_DLL: &str = "msvcp140.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;

// MSVC x64 `basic_ios` / `ios_base` field offsets.
const IOS_STATE_OFFSET: usize = 0x10;
const IOS_EXCEPT_OFFSET: usize = 0x14;
const IOS_FMTFL_OFFSET: usize = 0x18;
const IOS_PREC_OFFSET: usize = 0x20;
const IOS_WIDE_OFFSET: usize = 0x28;
const IOS_LOCALE_OFFSET: usize = 0x40;
const IOS_RDBUF_OFFSET: usize = 0x48;
const IOS_TIE_OFFSET: usize = 0x50;
const IOS_FILL_OFFSET: usize = 0x58;

// MSVC x64 `basic_istream::_Chcount` offset.
const ISTREAM_GCOUNT_OFFSET: usize = 0x08;

// MSVC x64 `basic_streambuf` indirection pointer / locale offsets.
const SB_IGFIRST_OFFSET: usize = 0x18;
const SB_IPFIRST_OFFSET: usize = 0x20;
const SB_IGNEXT_OFFSET: usize = 0x38;
const SB_IPNEXT_OFFSET: usize = 0x40;
const SB_IGCOUNT_OFFSET: usize = 0x50;
const SB_IPCOUNT_OFFSET: usize = 0x58;
const SB_LOCALE_OFFSET: usize = 0x60;

// MSVC x64 `basic_streambuf` vtable slot indices.
const SB_VSLOT_UNDERFLOW: usize = 6;
const SB_VSLOT_UFLOW: usize = 7;
const SB_VSLOT_SEEKOFF: usize = 10;

// `std::ios_base` constants.
const IOS_IN: i32 = 0x01;
const IOS_EOFBIT: i32 = 0x01;
const IOS_FAILBIT: i32 = 0x02;
const IOS_BADBIT: i32 = 0x04;
const IOS_CUR: i32 = 1;
const WEOF: u16 = 0xFFFF;

const SYM_WISTREAM_GCOUNT: &str = "?gcount@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEBA_JXZ";
const SYM_WISTREAM_READ: &str =
    "?read@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@PEA_W_J@Z";
const SYM_WISTREAM_SEEKG_OFF: &str =
    "?seekg@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@_JH@Z";
const SYM_WISTREAM_TELLG: &str =
    "?tellg@?$basic_istream@_WU?$char_traits@_W@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ";
const SYM_OSTREAM_SWAP: &str = "?swap@?$basic_ostream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z";
const SYM_STREAMBUF_SWAP: &str =
    "?swap@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z";

macro_rules! hcb14_abi_fn {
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

unsafe fn ios_write_state(ios_ptr: *mut u8, state: i32) {
    if is_valid_mut_ptr(ios_ptr) {
        ptr::write_unaligned(ios_ptr.add(IOS_STATE_OFFSET).cast::<i32>(), state);
    }
}

unsafe fn ios_setstate(ios_ptr: *mut u8, bits: i32) {
    if is_valid_mut_ptr(ios_ptr) {
        let cur = ios_state(ios_ptr);
        ios_write_state(ios_ptr, cur | bits);
    }
}

unsafe fn wsb_call_u16_0(sb: *mut c_void, slot: usize) -> Option<u16> {
    if !is_valid_mut_ptr(sb) {
        return None;
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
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
        Some(func(sb))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        type VFn = unsafe extern "system" fn(*mut c_void) -> u16;
        let func: VFn = std::mem::transmute(fn_addr);
        Some(func(sb))
    }
}

unsafe fn wsb_bump(sb: *mut c_void) -> u16 {
    if !is_valid_mut_ptr(sb) {
        return WEOF;
    }
    let base = sb.cast::<u8>();
    let ig_next = ptr::read_unaligned(base.add(SB_IGNEXT_OFFSET).cast::<*mut *mut u16>());
    let ig_count = ptr::read_unaligned(base.add(SB_IGCOUNT_OFFSET).cast::<*mut i32>());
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
    if let Some(ch) = wsb_call_u16_0(sb, SB_VSLOT_UFLOW) {
        return ch;
    }
    wsb_call_u16_0(sb, SB_VSLOT_UNDERFLOW).unwrap_or(WEOF)
}

unsafe fn wsb_seekoff(sb: *mut c_void, ret_fpos: *mut [i64; 3], off: i64, way: i32, which: i32) {
    if is_valid_mut_ptr(ret_fpos) {
        ptr::write_unaligned(ret_fpos, [0, -1, 0]);
    }
    if !is_valid_mut_ptr(sb) || !is_valid_mut_ptr(ret_fpos) {
        return;
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return;
    }
    let fn_addr = ptr::read_unaligned(vtbl.add(SB_VSLOT_SEEKOFF));
    if fn_addr < MIN_VALID_GUEST_PTR {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        type SeekoffFn =
            unsafe extern "win64" fn(*mut c_void, *mut [i64; 3], i64, i32, i32) -> *mut [i64; 3];
        let func: SeekoffFn = std::mem::transmute(fn_addr);
        let _ = func(sb, ret_fpos, off, way, which);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        type SeekoffFn =
            unsafe extern "system" fn(*mut c_void, *mut [i64; 3], i64, i32, i32) -> *mut [i64; 3];
        let func: SeekoffFn = std::mem::transmute(fn_addr);
        let _ = func(sb, ret_fpos, off, way, which);
    }
}

unsafe fn swap_indirect_ptr<T: Copy>(a_base: *mut u8, b_base: *mut u8, ind_offset: usize) {
    let pa = ptr::read_unaligned(a_base.add(ind_offset).cast::<*mut T>());
    let pb = ptr::read_unaligned(b_base.add(ind_offset).cast::<*mut T>());
    if is_valid_mut_ptr(pa) && is_valid_mut_ptr(pb) {
        let va = ptr::read_unaligned(pa);
        let vb = ptr::read_unaligned(pb);
        ptr::write_unaligned(pa, vb);
        ptr::write_unaligned(pb, va);
    }
}

unsafe fn swap_field<T: Copy>(a_base: *mut u8, b_base: *mut u8, offset: usize) {
    let pa = a_base.add(offset).cast::<T>();
    let pb = b_base.add(offset).cast::<T>();
    let va = ptr::read_unaligned(pa);
    let vb = ptr::read_unaligned(pb);
    ptr::write_unaligned(pa, vb);
    ptr::write_unaligned(pb, va);
}

// ---- MSVCP140.dll exports ----

hcb14_abi_fn!(pub hle_wistream_gcount(this: *const c_void) -> i64 {
    if !is_valid_ptr(this) {
        return 0;
    }
    unsafe { ptr::read_unaligned(this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>()) }
});

hcb14_abi_fn!(pub hle_wistream_read(
    this: *mut c_void,
    buf: *mut u16,
    count: i64,
) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    unsafe {
        ptr::write_unaligned(this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(), 0);
    }
    if count <= 0 {
        return this;
    }
    let Some(ios_ptr) = (unsafe { resolve_ios_vbase(this) }) else {
        return this;
    };
    if unsafe { ios_state(ios_ptr) } != 0 {
        unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) };
        return this;
    }
    if !is_valid_mut_ptr(buf) {
        unsafe { ios_setstate(ios_ptr, IOS_BADBIT | IOS_FAILBIT) };
        return this;
    }
    let sb = unsafe { ios_rdbuf(ios_ptr) };
    if !is_valid_mut_ptr(sb) {
        unsafe { ios_setstate(ios_ptr, IOS_BADBIT | IOS_FAILBIT) };
        return this;
    }
    let mut read_count = 0i64;
    while read_count < count {
        let ch = unsafe { wsb_bump(sb) };
        if ch == WEOF {
            unsafe { ios_setstate(ios_ptr, IOS_EOFBIT | IOS_FAILBIT) };
            break;
        }
        unsafe { ptr::write_unaligned(buf.add(read_count as usize), ch) };
        read_count += 1;
    }
    unsafe {
        ptr::write_unaligned(
            this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
            read_count,
        );
    }
    this
});

hcb14_abi_fn!(pub hle_wistream_seekg_off(
    this: *mut c_void,
    off: i64,
    way: i32,
) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    let Some(ios_ptr) = (unsafe { resolve_ios_vbase(this) }) else {
        return this;
    };
    let st = unsafe { ios_state(ios_ptr) };
    if (st & (IOS_FAILBIT | IOS_BADBIT)) != 0 {
        return this;
    }
    let sb = unsafe { ios_rdbuf(ios_ptr) };
    let mut ret = [0i64, -1, 0];
    unsafe { wsb_seekoff(sb, &mut ret, off, way, IOS_IN) };
    if ret[0].saturating_add(ret[1]) == -1 {
        unsafe { ios_setstate(ios_ptr, IOS_FAILBIT) };
    } else {
        unsafe { ios_write_state(ios_ptr, st & !IOS_EOFBIT) };
    }
    this
});

hcb14_abi_fn!(pub hle_wistream_tellg(
    this: *mut c_void,
    ret_fpos: *mut [i64; 3],
) -> *mut [i64; 3] {
    if is_valid_mut_ptr(ret_fpos) {
        unsafe { ptr::write_unaligned(ret_fpos, [0, -1, 0]) };
    }
    if !is_valid_mut_ptr(this) || !is_valid_mut_ptr(ret_fpos) {
        return ret_fpos;
    }
    let Some(ios_ptr) = (unsafe { resolve_ios_vbase(this) }) else {
        return ret_fpos;
    };
    if (unsafe { ios_state(ios_ptr) } & (IOS_FAILBIT | IOS_BADBIT)) != 0 {
        return ret_fpos;
    }
    let sb = unsafe { ios_rdbuf(ios_ptr) };
    if is_valid_mut_ptr(sb) {
        unsafe { wsb_seekoff(sb, ret_fpos, 0, IOS_CUR, IOS_IN) };
    }
    ret_fpos
});

hcb14_abi_fn!(pub hle_streambuf_swap(this: *mut c_void, other: *mut c_void) {
    if !is_valid_mut_ptr(this) || !is_valid_mut_ptr(other) || this == other {
        return;
    }
    let a = this.cast::<u8>();
    let b = other.cast::<u8>();
    unsafe {
        swap_indirect_ptr::<usize>(a, b, SB_IGFIRST_OFFSET);
        swap_indirect_ptr::<usize>(a, b, SB_IPFIRST_OFFSET);
        swap_indirect_ptr::<usize>(a, b, SB_IGNEXT_OFFSET);
        swap_indirect_ptr::<usize>(a, b, SB_IPNEXT_OFFSET);
        swap_indirect_ptr::<i32>(a, b, SB_IGCOUNT_OFFSET);
        swap_indirect_ptr::<i32>(a, b, SB_IPCOUNT_OFFSET);
        swap_field::<usize>(a, b, SB_LOCALE_OFFSET);
    }
});

hcb14_abi_fn!(pub hle_ostream_swap(this: *mut c_void, other: *mut c_void) {
    if !is_valid_mut_ptr(this) || !is_valid_mut_ptr(other) || this == other {
        return;
    }
    let (Some(a_ios), Some(b_ios)) = (unsafe { resolve_ios_vbase(this) }, unsafe {
        resolve_ios_vbase(other)
    }) else {
        return;
    };
    // Per C++ standard `basic_ios::swap`, swap formatting/state/locale/tie/fill
    // while leaving `_Mystrbuf` (`+0x48`), `_Arr`, and `_Calls` intact.
    unsafe {
        swap_field::<i32>(a_ios, b_ios, IOS_STATE_OFFSET);
        swap_field::<i32>(a_ios, b_ios, IOS_EXCEPT_OFFSET);
        swap_field::<i32>(a_ios, b_ios, IOS_FMTFL_OFFSET);
        swap_field::<i64>(a_ios, b_ios, IOS_PREC_OFFSET);
        swap_field::<i64>(a_ios, b_ios, IOS_WIDE_OFFSET);
        swap_field::<usize>(a_ios, b_ios, IOS_LOCALE_OFFSET);
        swap_field::<usize>(a_ios, b_ios, IOS_TIE_OFFSET);
        swap_field::<u8>(a_ios, b_ios, IOS_FILL_OFFSET);
    }
});

/// Classifies all Win64 exports owned by `human_cpp_batch14`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves Win64 ABI function pointers owned by `human_cpp_batch14`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    if canonical != MSVCP140_DLL {
        return None;
    }
    let addr = match sym_name {
        SYM_WISTREAM_GCOUNT => hle_wistream_gcount as *const () as usize,
        SYM_WISTREAM_READ => hle_wistream_read as *const () as usize,
        SYM_WISTREAM_SEEKG_OFF => hle_wistream_seekg_off as *const () as usize,
        SYM_WISTREAM_TELLG => hle_wistream_tellg as *const () as usize,
        SYM_OSTREAM_SWAP => hle_ostream_swap as *const () as usize,
        SYM_STREAMBUF_SWAP => hle_streambuf_swap as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (MSVCP140_DLL, SYM_WISTREAM_GCOUNT),
        (MSVCP140_DLL, SYM_WISTREAM_READ),
        (MSVCP140_DLL, SYM_WISTREAM_SEEKG_OFF),
        (MSVCP140_DLL, SYM_WISTREAM_TELLG),
        (MSVCP140_DLL, SYM_OSTREAM_SWAP),
        (MSVCP140_DLL, SYM_STREAMBUF_SWAP),
    ];

    #[repr(C)]
    struct MockStreambuf {
        vtbl: *const usize,
        gfirst: usize,
        pfirst: usize,
        igfirst: *mut usize,
        ipfirst: *mut usize,
        gnext: usize,
        pnext: usize,
        ignext: *mut usize,
        ipnext: *mut usize,
        gcount: i32,
        pcount: i32,
        igcount: *mut i32,
        ipcount: *mut i32,
        locale: usize,
    }

    impl MockStreambuf {
        fn new(vtbl: *const usize) -> Box<Self> {
            let mut b = Box::new(Self {
                vtbl,
                gfirst: 0,
                pfirst: 0,
                igfirst: ptr::null_mut(),
                ipfirst: ptr::null_mut(),
                gnext: 0,
                pnext: 0,
                ignext: ptr::null_mut(),
                ipnext: ptr::null_mut(),
                gcount: 0,
                pcount: 0,
                igcount: ptr::null_mut(),
                ipcount: ptr::null_mut(),
                locale: 0,
            });
            b.igfirst = ptr::addr_of_mut!(b.gfirst);
            b.ipfirst = ptr::addr_of_mut!(b.pfirst);
            b.ignext = ptr::addr_of_mut!(b.gnext);
            b.ipnext = ptr::addr_of_mut!(b.pnext);
            b.igcount = ptr::addr_of_mut!(b.gcount);
            b.ipcount = ptr::addr_of_mut!(b.pcount);
            b
        }
    }

    thread_local! {
        static MOCK_POS: Cell<i64> = const { Cell::new(0) };
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "win64" fn mock_seekoff(
        _sb: *mut c_void,
        ret_fpos: *mut [i64; 3],
        off: i64,
        way: i32,
        _which: i32,
    ) -> *mut [i64; 3] {
        let base = match way {
            0 => 0,
            1 => MOCK_POS.get(),
            2 => 64,
            _ => -1,
        };
        let next = base + off;
        if next < 0 {
            ptr::write_unaligned(ret_fpos, [0, -1, 0]);
        } else {
            MOCK_POS.set(next);
            ptr::write_unaligned(ret_fpos, [next, 0, 0]);
        }
        ret_fpos
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "system" fn mock_seekoff(
        _sb: *mut c_void,
        ret_fpos: *mut [i64; 3],
        off: i64,
        way: i32,
        _which: i32,
    ) -> *mut [i64; 3] {
        let base = match way {
            0 => 0,
            1 => MOCK_POS.get(),
            2 => 64,
            _ => -1,
        };
        let next = base + off;
        if next < 0 {
            ptr::write_unaligned(ret_fpos, [0, -1, 0]);
        } else {
            MOCK_POS.set(next);
            ptr::write_unaligned(ret_fpos, [next, 0, 0]);
        }
        ret_fpos
    }

    #[test]
    fn all_batch14_exports_classify_and_resolve() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
            assert_eq!(
                crate::win64_os_ext::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "root classify failed for {dll}!{sym}"
            );
            assert!(
                crate::win64_os_ext::lookup_win64_os_export(dll, sym).is_some(),
                "root lookup failed for {dll}!{sym}"
            );
        }
        assert_eq!(
            classify_export(MSVCP140_DLL, "?does_not_exist@std@@YAXXZ"),
            None
        );
        assert_eq!(classify_export("kernel32.dll", SYM_WISTREAM_GCOUNT), None);
    }

    #[test]
    fn wistream_read_gcount_seekg_tellg_contracts() {
        let mut vtbl = [0usize; 16];
        vtbl[SB_VSLOT_SEEKOFF] = mock_seekoff as *const () as usize;
        let mut sb = MockStreambuf::new(vtbl.as_ptr());

        let data: [u16; 4] = [b'A' as u16, b'L' as u16, b'7' as u16, b'2' as u16];
        sb.gfirst = data.as_ptr() as usize;
        sb.gnext = data.as_ptr() as usize;
        sb.gcount = data.len() as i32;

        // Stream layout: [0x00] vbtable*, [0x08] _Chcount, [0x10..0x70] basic_ios
        let vbtable: [i32; 2] = [0, 0x10];
        let mut stream = [0u8; 0x80];
        unsafe {
            ptr::write_unaligned(
                stream.as_mut_ptr().cast::<usize>(),
                vbtable.as_ptr() as usize,
            );
            ptr::write_unaligned(
                stream
                    .as_mut_ptr()
                    .add(0x10 + IOS_RDBUF_OFFSET)
                    .cast::<usize>(),
                ptr::addr_of_mut!(*sb) as usize,
            );
            let sptr = stream.as_mut_ptr().cast::<c_void>();

            // Read 3 wide chars, leaving 1.
            let mut out = [0u16; 5];
            assert_eq!(hle_wistream_read(sptr, out.as_mut_ptr(), 3), sptr);
            assert_eq!(hle_wistream_gcount(sptr), 3);
            assert_eq!(&out[..3], &data[..3]);
            assert_eq!(
                ptr::read_unaligned(stream.as_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>()),
                0
            );

            // Reading 2 more hits EOF after 1 char.
            assert_eq!(hle_wistream_read(sptr, out.as_mut_ptr(), 2), sptr);
            assert_eq!(hle_wistream_gcount(sptr), 1);
            assert_eq!(out[0], b'2' as u16);
            assert_eq!(
                ptr::read_unaligned(stream.as_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>()),
                IOS_EOFBIT | IOS_FAILBIT
            );

            // Clear failbit, verify seekg clears eofbit and tellg reports updated pos.
            ptr::write_unaligned(
                stream
                    .as_mut_ptr()
                    .add(0x10 + IOS_STATE_OFFSET)
                    .cast::<i32>(),
                IOS_EOFBIT,
            );
            MOCK_POS.set(0);
            assert_eq!(hle_wistream_seekg_off(sptr, 12, 0), sptr);
            assert_eq!(
                ptr::read_unaligned(stream.as_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>()),
                0
            );
            let mut fpos = [0i64; 3];
            assert_eq!(hle_wistream_tellg(sptr, &mut fpos), &raw mut fpos);
            assert_eq!(fpos, [12, 0, 0]);

            // Negative seek sets failbit and tellg returns -1.
            assert_eq!(hle_wistream_seekg_off(sptr, -5, 0), sptr);
            assert_eq!(
                ptr::read_unaligned(stream.as_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>()),
                IOS_FAILBIT
            );
            assert_eq!(hle_wistream_tellg(sptr, &mut fpos), &raw mut fpos);
            assert_eq!(fpos, [0, -1, 0]);

            // Null safety.
            assert_eq!(hle_wistream_gcount(ptr::null()), 0);
            assert!(hle_wistream_read(ptr::null_mut(), out.as_mut_ptr(), 2).is_null());
            assert!(hle_wistream_seekg_off(ptr::null_mut(), 0, 0).is_null());
            assert_eq!(
                hle_wistream_tellg(ptr::null_mut(), &mut fpos),
                &raw mut fpos
            );
            assert_eq!(fpos, [0, -1, 0]);
        }
    }

    #[test]
    fn streambuf_and_ostream_swap_contracts() {
        let vtbl = [0usize; 16];
        let mut a = MockStreambuf::new(vtbl.as_ptr());
        let mut b = MockStreambuf::new(vtbl.as_ptr());
        a.gfirst = 0x1000;
        a.pfirst = 0x2000;
        a.gnext = 0x1010;
        a.pnext = 0x2010;
        a.gcount = 11;
        a.pcount = 22;
        a.locale = 0xAAAA;
        b.gfirst = 0x3000;
        b.pfirst = 0x4000;
        b.gnext = 0x3020;
        b.pnext = 0x4020;
        b.gcount = 33;
        b.pcount = 44;
        b.locale = 0xBBBB;

        unsafe {
            let a_ig = a.igfirst;
            let b_ig = b.igfirst;
            hle_streambuf_swap(ptr::addr_of_mut!(*a).cast(), ptr::addr_of_mut!(*b).cast());
            assert_eq!(a.igfirst, a_ig);
            assert_eq!(b.igfirst, b_ig);
            assert_eq!(a.gfirst, 0x3000);
            assert_eq!(b.gfirst, 0x1000);
            assert_eq!(a.pnext, 0x4020);
            assert_eq!(b.pnext, 0x2010);
            assert_eq!(a.gcount, 33);
            assert_eq!(b.gcount, 11);
            assert_eq!(a.locale, 0xBBBB);
            assert_eq!(b.locale, 0xAAAA);

            // ostream::swap preserves rdbuf while swapping state/fmtfl/prec/wide/locale/tie/fill.
            let vbtable: [i32; 2] = [0, 0x10];
            let mut s1 = [0u8; 0x80];
            let mut s2 = [0u8; 0x80];
            ptr::write_unaligned(s1.as_mut_ptr().cast::<usize>(), vbtable.as_ptr() as usize);
            ptr::write_unaligned(s2.as_mut_ptr().cast::<usize>(), vbtable.as_ptr() as usize);
            ptr::write_unaligned(
                s1.as_mut_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>(),
                1,
            );
            ptr::write_unaligned(
                s2.as_mut_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>(),
                2,
            );
            ptr::write_unaligned(
                s1.as_mut_ptr().add(0x10 + IOS_FMTFL_OFFSET).cast::<i32>(),
                0x200,
            );
            ptr::write_unaligned(
                s2.as_mut_ptr().add(0x10 + IOS_FMTFL_OFFSET).cast::<i32>(),
                0x800,
            );
            ptr::write_unaligned(s1.as_mut_ptr().add(0x10 + IOS_PREC_OFFSET).cast::<i64>(), 6);
            ptr::write_unaligned(
                s2.as_mut_ptr().add(0x10 + IOS_PREC_OFFSET).cast::<i64>(),
                12,
            );
            ptr::write_unaligned(s1.as_mut_ptr().add(0x10 + IOS_WIDE_OFFSET).cast::<i64>(), 4);
            ptr::write_unaligned(
                s2.as_mut_ptr().add(0x10 + IOS_WIDE_OFFSET).cast::<i64>(),
                16,
            );
            ptr::write_unaligned(
                s1.as_mut_ptr().add(0x10 + IOS_RDBUF_OFFSET).cast::<usize>(),
                0x11111,
            );
            ptr::write_unaligned(
                s2.as_mut_ptr().add(0x10 + IOS_RDBUF_OFFSET).cast::<usize>(),
                0x22222,
            );
            ptr::write_unaligned(
                s1.as_mut_ptr().add(0x10 + IOS_TIE_OFFSET).cast::<usize>(),
                0x33333,
            );
            ptr::write_unaligned(
                s2.as_mut_ptr().add(0x10 + IOS_TIE_OFFSET).cast::<usize>(),
                0x44444,
            );
            s1[0x10 + IOS_FILL_OFFSET] = b' ';
            s2[0x10 + IOS_FILL_OFFSET] = b'0';

            hle_ostream_swap(s1.as_mut_ptr().cast(), s2.as_mut_ptr().cast());
            assert_eq!(
                ptr::read_unaligned(s1.as_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>()),
                2
            );
            assert_eq!(
                ptr::read_unaligned(s2.as_ptr().add(0x10 + IOS_STATE_OFFSET).cast::<i32>()),
                1
            );
            assert_eq!(
                ptr::read_unaligned(s1.as_ptr().add(0x10 + IOS_FMTFL_OFFSET).cast::<i32>()),
                0x800
            );
            assert_eq!(
                ptr::read_unaligned(s2.as_ptr().add(0x10 + IOS_FMTFL_OFFSET).cast::<i32>()),
                0x200
            );
            assert_eq!(
                ptr::read_unaligned(s1.as_ptr().add(0x10 + IOS_PREC_OFFSET).cast::<i64>()),
                12
            );
            assert_eq!(
                ptr::read_unaligned(s1.as_ptr().add(0x10 + IOS_WIDE_OFFSET).cast::<i64>()),
                16
            );
            assert_eq!(
                ptr::read_unaligned(s1.as_ptr().add(0x10 + IOS_TIE_OFFSET).cast::<usize>()),
                0x44444
            );
            assert_eq!(s1[0x10 + IOS_FILL_OFFSET], b'0');
            assert_eq!(s2[0x10 + IOS_FILL_OFFSET], b' ');
            // rdbuf must remain unswapped.
            assert_eq!(
                ptr::read_unaligned(s1.as_ptr().add(0x10 + IOS_RDBUF_OFFSET).cast::<usize>()),
                0x11111
            );
            assert_eq!(
                ptr::read_unaligned(s2.as_ptr().add(0x10 + IOS_RDBUF_OFFSET).cast::<usize>()),
                0x22222
            );

            // Null safety.
            hle_streambuf_swap(ptr::null_mut(), ptr::addr_of_mut!(*a).cast());
            hle_ostream_swap(ptr::null_mut(), s1.as_mut_ptr().cast());
        }
    }

    #[test]
    fn vcomp_fork_forwards_18_args() {
        static OBSERVED_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static OBSERVED_A16: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static OBSERVED_A17: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn target18(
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
        ) {
            OBSERVED_A16.store(a16, std::sync::atomic::Ordering::Relaxed);
            OBSERVED_A17.store(a17, std::sync::atomic::Ordering::Relaxed);
            OBSERVED_SUM.store(
                a0 + a1
                    + a2
                    + a3
                    + a4
                    + a5
                    + a6
                    + a7
                    + a8
                    + a9
                    + a10
                    + a11
                    + a12
                    + a13
                    + a14
                    + a15
                    + a16
                    + a17,
                std::sync::atomic::Ordering::Relaxed,
            );
        }

        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn target18(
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
        ) {
            OBSERVED_A16.store(a16, std::sync::atomic::Ordering::Relaxed);
            OBSERVED_A17.store(a17, std::sync::atomic::Ordering::Relaxed);
            OBSERVED_SUM.store(
                a0 + a1
                    + a2
                    + a3
                    + a4
                    + a5
                    + a6
                    + a7
                    + a8
                    + a9
                    + a10
                    + a11
                    + a12
                    + a13
                    + a14
                    + a15
                    + a16
                    + a17,
                std::sync::atomic::Ordering::Relaxed,
            );
        }

        unsafe {
            crate::win64_os_ext::human_cpp_batch6::hle_vcomp_fork(
                1,
                18,
                target18 as *const () as usize,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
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
        }
        assert_eq!(OBSERVED_A16.load(std::sync::atomic::Ordering::Relaxed), 17);
        assert_eq!(OBSERVED_A17.load(std::sync::atomic::Ordering::Relaxed), 18);
        assert_eq!(
            OBSERVED_SUM.load(std::sync::atomic::Ordering::Relaxed),
            (1..=18).sum::<u64>()
        );
    }
}
