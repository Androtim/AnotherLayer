//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch24`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `Z3Prover/z3` `z3-5.5.0` (`z3.exe`; MIT, C++ MSVC)
//! - `ggml-org/whisper.cpp` `v1.8.2` (`whisper-cli.exe` + `ggml-cpu.dll` +
//!   `whisper.dll`; MIT, C/C++ MSVC)
//! - `leejet/stable-diffusion.cpp` `master-1300-43c763e` (`sd-cli.exe` +
//!   `ggml-base.dll` + `stable-diffusion.dll`; MIT, C/C++ MSVC)
//! - `microsoft/vcpkg-tool` `2026-11-30` (`vcpkg.exe`; MIT, C++ MSVC)
//! - `c3lang/c3c` `v0.8.7` (`c3c.exe`, `c3fmt.exe`; MIT, C/C++ + LLVM 23.1.6)
//! - `google/go-containerregistry` `v0.22.1` (`crane.exe`; Apache-2.0, Go)
//! - `tsenart/vegeta` `v12.13.0` (`vegeta.exe`; MIT, Go)
//! - `oras-project/oras` `v1.5.0` (`oras.exe`; Apache-2.0, Go)
//! - `bazelbuild/buildtools` `v10.3.0` (`buildifier.exe`, `buildozer.exe`;
//!   Apache-2.0, Go)
//! - `fullstorydev/grpcurl` `v1.9.4` (`grpcurl.exe`; MIT, Go)
//! - `regclient/regclient` `v0.12.0` (`regctl.exe`; Apache-2.0, Go)
//!
//! Exports implemented here (8 total, zero duplicates with earlier batches):
//! - `vcomp140.dll` (4, unlocking `whisper-cli.exe`, `whisper-bench.exe`, and `sd-cli.exe`):
//!   - `_vcomp_single_begin`
//!   - `_vcomp_single_end`
//!   - `_vcomp_reduction_i4`
//!   - `omp_get_num_threads`
//! - `msvcp140.dll` (4, unlocking `z3.exe`):
//!   - `??0?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z`
//!   - `?_Getfalse@_Locinfo@std@@QEBAPEBDXZ`
//!   - `?_Gettrue@_Locinfo@std@@QEBAPEBDXZ`
//!   - `?copyfmt@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAAEAV12@AEBV12@@Z`

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};

use crate::resolver::ImportResolution;
use crate::win64_os_ext::msvcp140_ext::hle_ios_ctor;

const VCOMP140_DLL: &str = "vcomp140.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;

// MSVC x64 `ios_base` / `basic_ios<char>` offsets (matching `msvcp140_ext`).
const IOS_STATE_OFFSET: usize = 0x10;
const IOS_EXCEPT_OFFSET: usize = 0x14;
const IOS_FMTFL_OFFSET: usize = 0x18;
const IOS_PREC_OFFSET: usize = 0x20;
const IOS_WIDE_OFFSET: usize = 0x28;
const IOS_LOC_OFFSET: usize = 0x40;
const IOS_RDBUF_OFFSET: usize = 0x48;
const IOS_TIESTR_OFFSET: usize = 0x50;
const IOS_FILLCH_OFFSET: usize = 0x58;
const IOS_BADBIT: i32 = 0x04;

static LOCINFO_FALSE: &[u8] = b"false\0";
static LOCINFO_TRUE: &[u8] = b"true\0";

const SYM_BASIC_IOS_CTOR_SB: &str =
    "??0?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z";
const SYM_LOCINFO_GETFALSE: &str = "?_Getfalse@_Locinfo@std@@QEBAPEBDXZ";
const SYM_LOCINFO_GETTRUE: &str = "?_Gettrue@_Locinfo@std@@QEBAPEBDXZ";
const SYM_BASIC_IOS_COPYFMT: &str =
    "?copyfmt@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAAEAV12@AEBV12@@Z";

macro_rules! hcb24_abi_fn {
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

// ---- 1. `vcomp140.dll` OpenMP helpers (single-threaded team model matching batch 6) ----

// Enters an OpenMP `#pragma omp single` region.
//
// In AnotherLayer's single-threaded `vcomp140.dll` team (`omp_get_num_threads() == 1`),
// the calling thread always owns the single region and receives `1`.
hcb24_abi_fn!(pub hle_vcomp_single_begin(_flags: i32) -> i32 {
    1
});

// Exits an OpenMP `#pragma omp single` region paired with `_vcomp_single_begin`.
hcb24_abi_fn!(pub hle_vcomp_single_end() -> () {});

// Returns the active OpenMP team thread count (`1` in the single-threaded runtime model).
hcb24_abi_fn!(pub hle_omp_get_num_threads() -> i32 {
    1
});

// Applies a 32-bit signed integer OpenMP reduction atomically to `*dest`.
//
// Matches the MSVC OpenMP operator encoding used in `human_cpp_batch6::hle_vcomp_reduction_r8`
// (`0x40..` add, `0x50..` mul, `0x60..` sub, `0x70..` bit-and, `0x80..` bit-or,
// `0x90..` bit-xor, `0xA0..` logical-and, `0xB0..` logical-or) as well as ASCII operator
// tags (`+`, `*`, `-`, `&`, `|`, `^`).
hcb24_abi_fn!(pub hle_vcomp_reduction_i4(op: u32, dest: *mut i32, val: i32) -> () {
    if !is_valid_mut_ptr(dest) {
        return;
    }
    let atom = &*(dest.cast::<AtomicI32>());
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let next = match op & 0xFF {
            0x2A | 0x50 | 0x54 => cur.wrapping_mul(val),
            0x2D | 0x60 | 0x64 => cur.wrapping_sub(val),
            0x26 | 0x70 | 0x74 => cur & val,
            0x7C | 0x80 | 0x84 => cur | val,
            0x5E | 0x90 | 0x94 => cur ^ val,
            0xA0 | 0xA4 => i32::from(cur != 0 && val != 0),
            0xB0 | 0xB4 => i32::from(cur != 0 || val != 0),
            _ => cur.wrapping_add(val),
        };
        match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
});

// ---- 2. `msvcp140.dll` helpers for `Z3Prover/z3` (`z3.exe`) ----

// `std::basic_ios<char>::basic_ios(std::basic_streambuf<char> *sb)`.
//
// Reuses `msvcp140_ext::hle_ios_ctor` to initialize `ios_base` and `_Ploc` to the shared
// classic locale singleton, then records `sb` at `+0x48` and sets `_Mystate` (`+0x10`)
// to `ios_base::badbit` when `sb` is null (or `goodbit` otherwise).
hcb24_abi_fn!(pub hle_basic_ios_ctor_sb(this: *mut c_void, sb: *mut c_void) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return this;
    }
    hle_ios_ctor(this);
    let base = this.cast::<u8>();
    let state = if sb.is_null() { IOS_BADBIT } else { 0 };
    ptr::write_unaligned(base.add(IOS_STATE_OFFSET).cast::<i32>(), state);
    ptr::write_unaligned(base.add(IOS_RDBUF_OFFSET).cast::<*mut c_void>(), sb);
    this
});

// `std::_Locinfo::_Getfalse() const`.
hcb24_abi_fn!(pub hle_locinfo_getfalse(_this: *const c_void) -> *const u8 {
    LOCINFO_FALSE.as_ptr()
});

// `std::_Locinfo::_Gettrue() const`.
hcb24_abi_fn!(pub hle_locinfo_gettrue(_this: *const c_void) -> *const u8 {
    LOCINFO_TRUE.as_ptr()
});

// `std::basic_ios<char>::copyfmt(const std::basic_ios<char> &rhs)`.
//
// Copies formatting flags, precision, width, exception mask, locale pointer, tied
// stream pointer, and fill character from `rhs` into `this` when `this != rhs`,
// leaving `this->_Mystate` and `this->_Mystrbuf` unchanged per C++ standard rules.
hcb24_abi_fn!(pub hle_basic_ios_copyfmt(this: *mut c_void, rhs: *const c_void) -> *mut c_void {
    if !is_valid_mut_ptr(this) || !is_valid_ptr(rhs) || ptr::eq(this.cast_const(), rhs) {
        return this;
    }
    let dst = this.cast::<u8>();
    let src = rhs.cast::<u8>();
    ptr::write_unaligned(
        dst.add(IOS_EXCEPT_OFFSET).cast::<i32>(),
        ptr::read_unaligned(src.add(IOS_EXCEPT_OFFSET).cast::<i32>()),
    );
    ptr::write_unaligned(
        dst.add(IOS_FMTFL_OFFSET).cast::<i32>(),
        ptr::read_unaligned(src.add(IOS_FMTFL_OFFSET).cast::<i32>()),
    );
    ptr::write_unaligned(
        dst.add(IOS_PREC_OFFSET).cast::<i64>(),
        ptr::read_unaligned(src.add(IOS_PREC_OFFSET).cast::<i64>()),
    );
    ptr::write_unaligned(
        dst.add(IOS_WIDE_OFFSET).cast::<i64>(),
        ptr::read_unaligned(src.add(IOS_WIDE_OFFSET).cast::<i64>()),
    );
    ptr::write_unaligned(
        dst.add(IOS_LOC_OFFSET).cast::<usize>(),
        ptr::read_unaligned(src.add(IOS_LOC_OFFSET).cast::<usize>()),
    );
    ptr::write_unaligned(
        dst.add(IOS_TIESTR_OFFSET).cast::<usize>(),
        ptr::read_unaligned(src.add(IOS_TIESTR_OFFSET).cast::<usize>()),
    );
    ptr::write_unaligned(
        dst.add(IOS_FILLCH_OFFSET),
        ptr::read_unaligned(src.add(IOS_FILLCH_OFFSET)),
    );
    this
});

// ---- Dispatch tables ----

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (VCOMP140_DLL, "_vcomp_single_begin")
        | (VCOMP140_DLL, "_vcomp_single_end")
        | (VCOMP140_DLL, "_vcomp_reduction_i4")
        | (VCOMP140_DLL, "omp_get_num_threads")
        | (MSVCP140_DLL, SYM_BASIC_IOS_CTOR_SB)
        | (MSVCP140_DLL, SYM_LOCINFO_GETFALSE)
        | (MSVCP140_DLL, SYM_LOCINFO_GETTRUE)
        | (MSVCP140_DLL, SYM_BASIC_IOS_COPYFMT) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (VCOMP140_DLL, "_vcomp_single_begin") => hle_vcomp_single_begin as *const () as usize,
        (VCOMP140_DLL, "_vcomp_single_end") => hle_vcomp_single_end as *const () as usize,
        (VCOMP140_DLL, "_vcomp_reduction_i4") => hle_vcomp_reduction_i4 as *const () as usize,
        (VCOMP140_DLL, "omp_get_num_threads") => hle_omp_get_num_threads as *const () as usize,
        (MSVCP140_DLL, SYM_BASIC_IOS_CTOR_SB) => hle_basic_ios_ctor_sb as *const () as usize,
        (MSVCP140_DLL, SYM_LOCINFO_GETFALSE) => hle_locinfo_getfalse as *const () as usize,
        (MSVCP140_DLL, SYM_LOCINFO_GETTRUE) => hle_locinfo_gettrue as *const () as usize,
        (MSVCP140_DLL, SYM_BASIC_IOS_COPYFMT) => hle_basic_ios_copyfmt as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn all_batch24_exports_are_classified_and_registered() {
        let pairs = [
            (VCOMP140_DLL, "_vcomp_single_begin"),
            (VCOMP140_DLL, "_vcomp_single_end"),
            (VCOMP140_DLL, "_vcomp_reduction_i4"),
            (VCOMP140_DLL, "omp_get_num_threads"),
            (MSVCP140_DLL, SYM_BASIC_IOS_CTOR_SB),
            (MSVCP140_DLL, SYM_LOCINFO_GETFALSE),
            (MSVCP140_DLL, SYM_LOCINFO_GETTRUE),
            (MSVCP140_DLL, SYM_BASIC_IOS_COPYFMT),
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
        assert_eq!(classify_export("kernel32.dll", "_vcomp_single_begin"), None);
        assert_eq!(lookup_export("kernel32.dll", SYM_LOCINFO_GETFALSE), None);
    }

    #[test]
    fn vcomp_single_executes_once() {
        unsafe {
            assert_eq!(hle_omp_get_num_threads(), 1);
            assert_eq!(hle_vcomp_single_begin(0), 1);
            assert_eq!(hle_vcomp_single_begin(1), 1);
            hle_vcomp_single_end();
        }
    }

    #[test]
    fn vcomp_reduction_i4_handles_all_ops() {
        unsafe {
            let mut acc = 10i32;
            hle_vcomp_reduction_i4(0x44, &mut acc, 5);
            assert_eq!(acc, 15);
            hle_vcomp_reduction_i4(0x64, &mut acc, 3);
            assert_eq!(acc, 12);
            hle_vcomp_reduction_i4(0x54, &mut acc, 2);
            assert_eq!(acc, 24);
            hle_vcomp_reduction_i4(0x74, &mut acc, 0x1C);
            assert_eq!(acc, 24 & 0x1C);
            hle_vcomp_reduction_i4(0x84, &mut acc, 0x03);
            assert_eq!(acc, (24 & 0x1C) | 0x03);
            hle_vcomp_reduction_i4(0x94, &mut acc, 0x0F);
            assert_eq!(acc, ((24 & 0x1C) | 0x03) ^ 0x0F);
            hle_vcomp_reduction_i4(0xA4, &mut acc, 0);
            assert_eq!(acc, 0);
            hle_vcomp_reduction_i4(0xB4, &mut acc, 7);
            assert_eq!(acc, 1);
            hle_vcomp_reduction_i4(0x44, ptr::null_mut(), 42);
        }
    }

    #[test]
    fn locinfo_bool_names_return_expected_cstrs() {
        unsafe {
            let f = CStr::from_ptr(hle_locinfo_getfalse(ptr::null()).cast());
            let t = CStr::from_ptr(hle_locinfo_gettrue(ptr::null()).cast());
            assert_eq!(f.to_str().unwrap(), "false");
            assert_eq!(t.to_str().unwrap(), "true");
        }
    }

    #[test]
    fn basic_ios_ctor_sb_and_copyfmt_preserve_state_and_rdbuf() {
        #[repr(align(16))]
        struct FakeIos([u8; 0x80]);

        unsafe {
            let mut dst = FakeIos([0xAAu8; 0x80]);
            let mut rhs = FakeIos([0u8; 0x80]);
            let mut sb_marker = 0x1234u64;
            let sb_ptr = (&mut sb_marker as *mut u64).cast::<c_void>();

            let ret_null = hle_basic_ios_ctor_sb(dst.0.as_mut_ptr().cast(), ptr::null_mut());
            assert_eq!(ret_null, dst.0.as_mut_ptr().cast());
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_STATE_OFFSET).cast::<i32>()),
                IOS_BADBIT
            );
            assert!(ptr::read_unaligned(
                dst.0.as_ptr().add(IOS_RDBUF_OFFSET).cast::<*mut c_void>()
            )
            .is_null());

            let ret_sb = hle_basic_ios_ctor_sb(dst.0.as_mut_ptr().cast(), sb_ptr);
            assert_eq!(ret_sb, dst.0.as_mut_ptr().cast());
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_STATE_OFFSET).cast::<i32>()),
                0
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_RDBUF_OFFSET).cast::<*mut c_void>()),
                sb_ptr
            );
            assert_eq!(dst.0[IOS_FILLCH_OFFSET], b' ');

            ptr::write_unaligned(rhs.0.as_mut_ptr().add(IOS_STATE_OFFSET).cast::<i32>(), 7);
            ptr::write_unaligned(rhs.0.as_mut_ptr().add(IOS_EXCEPT_OFFSET).cast::<i32>(), 2);
            ptr::write_unaligned(
                rhs.0.as_mut_ptr().add(IOS_FMTFL_OFFSET).cast::<i32>(),
                0x801,
            );
            ptr::write_unaligned(rhs.0.as_mut_ptr().add(IOS_PREC_OFFSET).cast::<i64>(), 12);
            ptr::write_unaligned(rhs.0.as_mut_ptr().add(IOS_WIDE_OFFSET).cast::<i64>(), 8);
            ptr::write_unaligned(
                rhs.0.as_mut_ptr().add(IOS_LOC_OFFSET).cast::<usize>(),
                0xCAFE,
            );
            ptr::write_unaligned(
                rhs.0.as_mut_ptr().add(IOS_RDBUF_OFFSET).cast::<usize>(),
                0xBEEF,
            );
            ptr::write_unaligned(
                rhs.0.as_mut_ptr().add(IOS_TIESTR_OFFSET).cast::<usize>(),
                0xFEED,
            );
            rhs.0[IOS_FILLCH_OFFSET] = b'0';

            let ret = hle_basic_ios_copyfmt(dst.0.as_mut_ptr().cast(), rhs.0.as_ptr().cast());
            assert_eq!(ret, dst.0.as_mut_ptr().cast());
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_STATE_OFFSET).cast::<i32>()),
                0
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_RDBUF_OFFSET).cast::<*mut c_void>()),
                sb_ptr
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_EXCEPT_OFFSET).cast::<i32>()),
                2
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_FMTFL_OFFSET).cast::<i32>()),
                0x801
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_PREC_OFFSET).cast::<i64>()),
                12
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_WIDE_OFFSET).cast::<i64>()),
                8
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_LOC_OFFSET).cast::<usize>()),
                0xCAFE
            );
            assert_eq!(
                ptr::read_unaligned(dst.0.as_ptr().add(IOS_TIESTR_OFFSET).cast::<usize>()),
                0xFEED
            );
            assert_eq!(dst.0[IOS_FILLCH_OFFSET], b'0');
        }
    }
}
