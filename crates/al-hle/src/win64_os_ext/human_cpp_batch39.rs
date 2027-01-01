//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch39`) for Entry #887
//! (M12 Batch 39 real human-written Win64 app compatibility verification on Linux):
//! - `kuzudb/kuzu` `v0.11.3` (`MIT`, C++ embedded graph database with Cypher engine)
//! - `cloudflare/workerd` `v1.20261229.1` (`Apache-2.0`, C++/V8 Cloudflare Workers runtime)
//!
//! Exports implemented here (10 total, zero duplicates with earlier batches):
//! - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`) (1):
//!   `lgamma`
//! - `msvcp140.dll` (7):
//!   `?in_avail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JXZ`,
//!   `?_Locinfo_ctor@_Locinfo@std@@SAXPEAV12@PEBD@Z`,
//!   `?_Locinfo_dtor@_Locinfo@std@@SAXPEAV12@@Z`,
//!   `_Getcoll`,
//!   `_Getctype`,
//!   `_Tolower`,
//!   `_Toupper`
//! - `vcruntime140.dll` (2):
//!   `_set_se_translator`,
//!   `__RTCastToVoid`
//!
//! Zero external crates, pure Rust `std` only.
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/lgamma-lgammaf-lgammal
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/basic-streambuf-class#in_avail
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/set-se-translator
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/locale-class

use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;

use super::{human_cpp_batch2, human_cpp_batch32};
use crate::resolver::ImportResolution;

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const VCRUNTIME140_DLL: &str = "vcruntime140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const LOCINFO_SIZE_BYTES: usize = 0x68;
const SB_GPTR_SLOT_OFFSET: usize = 0x38;
const SB_EGPTR_COUNT_SLOT_OFFSET: usize = 0x50;
const COL_SIG_REV1: u32 = 1;
const MAX_RTTI_OFFSET: usize = 0x0010_0000;

const SYM_LGAMMA: &str = "lgamma";
const SYM_SB_IN_AVAIL: &str = "?in_avail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JXZ";
const SYM_LOCINFO_CTOR_STATIC: &str = "?_Locinfo_ctor@_Locinfo@std@@SAXPEAV12@PEBD@Z";
const SYM_LOCINFO_DTOR_STATIC: &str = "?_Locinfo_dtor@_Locinfo@std@@SAXPEAV12@@Z";
const SYM_GETCOLL: &str = "_Getcoll";
const SYM_GETCTYPE: &str = "_Getctype";
const SYM_TOLOWER: &str = "_Tolower";
const SYM_TOUPPER: &str = "_Toupper";
const SYM_SET_SE_TRANSLATOR: &str = "_set_se_translator";
const SYM_RT_CAST_TO_VOID: &str = "__RTCastToVoid";

thread_local! {
    static SE_TRANSLATOR_FN: Cell<usize> = const { Cell::new(0) };
}

/// MSVC x64 `<xlocinfo.h>` `_Collvec` (16 bytes, returned via hidden sret pointer in `RCX`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Collvec {
    pub page: u32,
    pub locale_name: *mut u16,
}

/// MSVC x64 `<xlocinfo.h>` `_Ctypevec` (32 bytes, returned via hidden sret pointer in `RCX`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Ctypevec {
    pub page: u32,
    pub table: *const i16,
    pub delfl: i32,
    pub locale_name: *mut u16,
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb39_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb39_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / MSVC ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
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

// ---- 1. `ucrtbase.dll` / `msvcrt.dll` ----

// `double lgamma(double x)`
hcb39_abi_fn!(pub hle_lgamma(x: f64) -> f64 {
    human_cpp_batch32::lgamma_f64(x)
});

// ---- 2. `msvcp140.dll` ----

// `streamsize std::basic_streambuf<char>::in_avail()`
// Returns `egptr() - gptr()` when buffered bytes remain in the get area, otherwise `0`.
hcb39_abi_fn!(pub hle_sb_in_avail(this: *const c_void) -> i64 {
    if !is_valid_ptr(this) {
        return 0;
    }
    let gptr = unsafe { human_cpp_batch2::read_indirect_char_ptr(this, SB_GPTR_SLOT_OFFSET) };
    let egptr = unsafe {
        human_cpp_batch2::read_indirect_end_ptr(
            this,
            SB_GPTR_SLOT_OFFSET,
            SB_EGPTR_COUNT_SLOT_OFFSET,
        )
    };
    if is_valid_ptr(gptr) && is_valid_ptr(egptr) && (egptr as usize) > (gptr as usize) {
        ((egptr as usize) - (gptr as usize)).min(i64::MAX as usize) as i64
    } else {
        0
    }
});

// `static void std::_Locinfo::_Locinfo_ctor(std::_Locinfo *ploc, const char *name)`
hcb39_abi_fn!(pub hle_locinfo_ctor_static(ploc: *mut u8, _name: *const u8) -> () {
    if is_valid_mut_ptr(ploc) {
        unsafe { ptr::write_bytes(ploc, 0, LOCINFO_SIZE_BYTES) };
    }
});

// `static void std::_Locinfo::_Locinfo_dtor(std::_Locinfo *ploc)`
hcb39_abi_fn!(pub hle_locinfo_dtor_static(_ploc: *mut c_void) -> () {});

// `_Collvec _Getcoll(void)` (hidden sret pointer in `RCX`, returns `ret_ptr` in `RAX`).
hcb39_abi_fn!(pub hle_getcoll(ret_ptr: *mut Collvec) -> *mut Collvec {
    if is_valid_mut_ptr(ret_ptr) {
        unsafe {
            ptr::write_unaligned(
                ret_ptr,
                Collvec {
                    page: 0,
                    locale_name: ptr::null_mut(),
                },
            );
        }
    }
    ret_ptr
});

// `_Ctypevec _Getctype(void)` (hidden sret pointer in `RCX`, returns `ret_ptr` in `RAX`).
hcb39_abi_fn!(pub hle_getctype(ret_ptr: *mut Ctypevec) -> *mut Ctypevec {
    if is_valid_mut_ptr(ret_ptr) {
        unsafe {
            ptr::write_unaligned(
                ret_ptr,
                Ctypevec {
                    page: 0,
                    table: human_cpp_batch2::ASCII_CTYPE_TABLE.as_ptr(),
                    delfl: 0,
                    locale_name: ptr::null_mut(),
                },
            );
        }
    }
    ret_ptr
});

// `int _Tolower(int c, const _Ctypevec *ploc)`
hcb39_abi_fn!(pub hle_tolower_vec(c: i32, _ploc: *const Ctypevec) -> i32 {
    if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c + 32
    } else {
        c
    }
});

// `int _Toupper(int c, const _Ctypevec *ploc)`
hcb39_abi_fn!(pub hle_toupper_vec(c: i32, _ploc: *const Ctypevec) -> i32 {
    if (b'a' as i32..=b'z' as i32).contains(&c) {
        c - 32
    } else {
        c
    }
});

// ---- 3. `vcruntime140.dll` ----

// `_se_translator_function _set_se_translator(_se_translator_function se_trans_func)`
// Stored per-thread per Microsoft CRT contract; returns the previous translator pointer.
hcb39_abi_fn!(pub hle_set_se_translator(se_trans_func: *const c_void) -> *const c_void {
    let prev = SE_TRANSLATOR_FN.with(|slot| {
        let old = slot.get();
        slot.set(se_trans_func as usize);
        old
    });
    prev as *const c_void
});

// `void *__RTCastToVoid(void *inptr)`
// Implements MSVC x64 `dynamic_cast<void*>(inptr)` using `RTTICompleteObjectLocator` at `vptr[-1]`.
hcb39_abi_fn!(pub hle_rt_cast_to_void(inptr: *mut c_void) -> *mut c_void {
    if !is_valid_mut_ptr(inptr) {
        return ptr::null_mut();
    }
    let vptr = unsafe { ptr::read_unaligned(inptr.cast::<*const u8>()) };
    if is_valid_ptr(vptr) && (vptr as usize) >= MIN_VALID_GUEST_PTR + 8 {
        let col = unsafe { ptr::read_unaligned(vptr.sub(8).cast::<*const u8>()) };
        if is_valid_ptr(col) {
            let sig = unsafe { ptr::read_unaligned(col.cast::<u32>()) };
            let offset = unsafe { ptr::read_unaligned(col.add(4).cast::<u32>()) } as usize;
            let cd_offset = unsafe { ptr::read_unaligned(col.add(8).cast::<u32>()) };
            if sig == COL_SIG_REV1
                && cd_offset == 0
                && offset <= MAX_RTTI_OFFSET
                && (inptr as usize) > offset + MIN_VALID_GUEST_PTR
            {
                return (inptr as usize - offset) as *mut c_void;
            }
        }
    }
    inptr
});

/// Resolves a `human_cpp_batch39` export pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, SYM_LGAMMA) => hle_lgamma as *const () as usize,
        (MSVCP140_DLL, SYM_SB_IN_AVAIL) => hle_sb_in_avail as *const () as usize,
        (MSVCP140_DLL, SYM_LOCINFO_CTOR_STATIC) => hle_locinfo_ctor_static as *const () as usize,
        (MSVCP140_DLL, SYM_LOCINFO_DTOR_STATIC) => hle_locinfo_dtor_static as *const () as usize,
        (MSVCP140_DLL, SYM_GETCOLL) => hle_getcoll as *const () as usize,
        (MSVCP140_DLL, SYM_GETCTYPE) => hle_getctype as *const () as usize,
        (MSVCP140_DLL, SYM_TOLOWER) => hle_tolower_vec as *const () as usize,
        (MSVCP140_DLL, SYM_TOUPPER) => hle_toupper_vec as *const () as usize,
        (VCRUNTIME140_DLL, SYM_SET_SE_TRANSLATOR) => hle_set_se_translator as *const () as usize,
        (VCRUNTIME140_DLL, SYM_RT_CAST_TO_VOID) => hle_rt_cast_to_void as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch39` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch39_exports_classify_and_lookup() {
        let expected = [
            (UCRTBASE_DLL, SYM_LGAMMA),
            (MSVCRT_DLL, SYM_LGAMMA),
            (MSVCP140_DLL, SYM_SB_IN_AVAIL),
            (MSVCP140_DLL, SYM_LOCINFO_CTOR_STATIC),
            (MSVCP140_DLL, SYM_LOCINFO_DTOR_STATIC),
            (MSVCP140_DLL, SYM_GETCOLL),
            (MSVCP140_DLL, SYM_GETCTYPE),
            (MSVCP140_DLL, SYM_TOLOWER),
            (MSVCP140_DLL, SYM_TOUPPER),
            (VCRUNTIME140_DLL, SYM_SET_SE_TRANSLATOR),
            (VCRUNTIME140_DLL, SYM_RT_CAST_TO_VOID),
        ];
        for (dll, sym) in expected {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
        assert!(lookup_export(MSVCP140_DLL, SYM_LGAMMA).is_none());
        assert!(lookup_export(UCRTBASE_DLL, SYM_GETCTYPE).is_none());
        assert_eq!(std::mem::size_of::<Collvec>(), 16);
        assert_eq!(std::mem::size_of::<Ctypevec>(), 32);
    }

    #[test]
    fn lgamma_matches_known_values() {
        unsafe {
            assert!(hle_lgamma(1.0).abs() < 1e-12);
            assert!(hle_lgamma(2.0).abs() < 1e-12);
            // lgamma(5) = ln(4!) = ln(24)
            assert!((hle_lgamma(5.0) - 24.0f64.ln()).abs() < 1e-12);
            assert!(hle_lgamma(0.0).is_infinite());
            assert!(hle_lgamma(f64::NAN).is_nan());
        }
    }

    #[test]
    fn locale_vectors_and_case_conversion_work() {
        let mut locinfo = [0xAAu8; LOCINFO_SIZE_BYTES];
        let mut coll = Collvec {
            page: 99,
            locale_name: 1 as *mut u16,
        };
        let mut ctype = Ctypevec {
            page: 99,
            table: ptr::null(),
            delfl: 7,
            locale_name: 1 as *mut u16,
        };
        unsafe {
            hle_locinfo_ctor_static(locinfo.as_mut_ptr(), c"C".as_ptr().cast());
            assert!(locinfo.iter().all(|&b| b == 0));
            hle_locinfo_dtor_static(locinfo.as_mut_ptr().cast());

            let rc = hle_getcoll(&mut coll);
            assert_eq!(rc, &mut coll as *mut Collvec);
            assert_eq!(coll.page, 0);
            assert!(coll.locale_name.is_null());

            let rt = hle_getctype(&mut ctype);
            assert_eq!(rt, &mut ctype as *mut Ctypevec);
            assert_eq!(ctype.page, 0);
            assert_eq!(ctype.delfl, 0);
            assert!(ctype.locale_name.is_null());
            assert_ne!(*ctype.table.add(b'A' as usize) & 0x01, 0);
            assert_ne!(*ctype.table.add(b'a' as usize) & 0x02, 0);
            assert_ne!(*ctype.table.add(b'7' as usize) & 0x04, 0);

            assert_eq!(hle_tolower_vec(i32::from(b'Z'), &ctype), i32::from(b'z'));
            assert_eq!(hle_tolower_vec(-1, &ctype), -1);
            assert_eq!(hle_toupper_vec(i32::from(b'a'), &ctype), i32::from(b'A'));
            assert_eq!(hle_toupper_vec(i32::from(b'9'), &ctype), i32::from(b'9'));
        }
    }

    #[test]
    fn streambuf_in_avail_reads_buffered_count() {
        let mut data = *b"hello";
        let mut cur: *mut u8 = data.as_mut_ptr();
        let mut count: i32 = 5;
        let mut sb = [0u8; 0x68];
        unsafe {
            ptr::write_unaligned(
                sb.as_mut_ptr()
                    .add(SB_GPTR_SLOT_OFFSET)
                    .cast::<*mut *mut u8>(),
                &mut cur,
            );
            ptr::write_unaligned(
                sb.as_mut_ptr()
                    .add(SB_EGPTR_COUNT_SLOT_OFFSET)
                    .cast::<*mut i32>(),
                &mut count,
            );
            assert_eq!(hle_sb_in_avail(sb.as_ptr().cast()), 5);
            ptr::write_unaligned(&mut count, 0);
            assert_eq!(hle_sb_in_avail(sb.as_ptr().cast()), 0);
            assert_eq!(hle_sb_in_avail(ptr::null()), 0);
        }
    }

    #[test]
    fn se_translator_and_rt_cast_to_void_behave_per_msvc_abi() {
        let cb1 = 0x1400_1000usize as *const c_void;
        let cb2 = 0x1400_2000usize as *const c_void;
        unsafe {
            let old0 = hle_set_se_translator(cb1);
            let old1 = hle_set_se_translator(cb2);
            let old2 = hle_set_se_translator(old0);
            assert_eq!(old1, cb1);
            assert_eq!(old2, cb2);

            assert!(hle_rt_cast_to_void(ptr::null_mut()).is_null());

            // Construct a synthetic MSVC x64 RTTICompleteObjectLocator with offset=16.
            #[repr(C)]
            struct Col {
                signature: u32,
                offset: u32,
                cd_offset: u32,
            }
            let col = Col {
                signature: COL_SIG_REV1,
                offset: 16,
                cd_offset: 0,
            };
            let vtable = [&col as *const Col as usize, 0usize];
            let vptr = vtable.as_ptr().add(1);
            let mut obj = [0u8; 32];
            ptr::write_unaligned(obj.as_mut_ptr().add(16).cast::<*const usize>(), vptr);
            let subobj = obj.as_mut_ptr().add(16).cast::<c_void>();
            assert_eq!(
                hle_rt_cast_to_void(subobj),
                obj.as_mut_ptr().cast::<c_void>()
            );
        }
    }
}
