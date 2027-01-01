//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch51`) for Entry #927
//! (M12 Batch 51 real human-written Win64 app compatibility verification on Linux):
//! - `RenderKit/ospray` `v3.2.0` (`Apache-2.0`, Intel C++ 3D CPU/SIMD ray tracing engine
//!   suite: `ospTestSuite.exe`, `ospMPIDistribTestSuite.exe`, `ospBenchmark.exe`,
//!   `ospConvertRawToAMR.exe`, `ospTutorial*.exe`, `sycl7.dll`, `pi_win_proxy_loader.dll`)
//! - Plus out-of-the-box verified PE64 suites: `elm/compiler` `0.19.3` (`BSD-3-Clause`,
//!   Haskell/GHC Elm compiler `elm.exe`), `docker/compose` `v5.8.1` (`Apache-2.0`, Go CLI),
//!   `nats-io/nsc` `v2.16.0` (`Apache-2.0`, Go CLI), `seaweedfs/seaweedfs` `4.60`
//!   (`Apache-2.0`, Go distributed filesystem `weed.exe`), `jaegertracing/jaeger` `v2.23.0`
//!   (`Apache-2.0`, Go distributed tracing suite), and `oauth2-proxy/oauth2-proxy` `v7.15.6`
//!   (`MIT`, Go reverse proxy), plus `HaxeFoundation/neko` `v2-4-1` (`MIT`, C VM suite
//!   probed with follow-up Boehm GC stack-boundary finding).
//!
//! Exports implemented here (14 unique exports across 2 DLL groups, zero duplicates
//! with earlier batches):
//! - `msvcp140.dll` (10):
//!   - `std::codecvt<wchar_t, char, _Mbstatet>`: `do_always_noconv`, `do_encoding`,
//!     `do_in`, `do_length`, `do_max_length`, `do_out`, `do_unshift`
//!   - `std::_Locinfo`: `_Getdays`, `_Getmonths`
//!   - `std::ctype<char>`: `widen`
//! - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`) (4):
//!   - `_fdpcomp`, `fdimf`, `lgammaf`, `tgammaf`
//!
//! Zero external crates, pure Rust `std` only. Zero host filesystem, registry, or
//! process escapes.
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/codecvt-class
// Spec: https://learn.microsoft.com/en-us/cpp/standard-library/ctype-class
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/fdpcomp
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/fdim-fdimf-fdiml
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/lgamma-lgammaf-lgammal
// Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/tgamma-tgammaf-tgammal

use std::f64::consts::PI;
use std::ffi::c_void;

use crate::resolver::ImportResolution;

const MSVCP140_DLL: &str = "msvcp140.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;

// `std::codecvt_base::result` values per Microsoft STL / ISO C++.
const CODECVT_OK: i32 = 0;
const CODECVT_PARTIAL: i32 = 1;
const CODECVT_ERROR: i32 = 2;
const CODECVT_NOCONV: i32 = 3;

// `_fdpcomp` return bits per Microsoft UCRT `<math.h>`.
const FP_LT: i16 = 1;
const FP_EQ: i16 = 2;
const FP_GT: i16 = 4;

// Default "C" locale day/month tables matching MSVC `std::_Locinfo::_Getdays/_Getmonths`.
const LOCINFO_DAYS_C: &[u8] =
    b":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday\0";
const LOCINFO_MONTHS_C: &[u8] =
    b":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December\0";

// Lanczos approximation (g = 7, n = 9) for `lgammaf` / `tgammaf`.
const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

#[cfg(target_arch = "x86_64")]
macro_rules! hcb51_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb51_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

enum Utf8DecodeStep {
    Char(char, usize),
    Incomplete,
    Invalid,
}

#[inline]
fn decode_one_utf8(bytes: &[u8]) -> Utf8DecodeStep {
    let b0 = bytes[0];
    if b0 < 0x80 {
        return Utf8DecodeStep::Char(b0 as char, 1);
    }
    if (0xC2..=0xDF).contains(&b0) {
        if bytes.len() < 2 {
            return Utf8DecodeStep::Incomplete;
        }
        let b1 = bytes[1];
        if (b1 & 0xC0) != 0x80 {
            return Utf8DecodeStep::Invalid;
        }
        let cp = ((u32::from(b0 & 0x1F)) << 6) | u32::from(b1 & 0x3F);
        return match char::from_u32(cp) {
            Some(c) => Utf8DecodeStep::Char(c, 2),
            None => Utf8DecodeStep::Invalid,
        };
    }
    if (0xE0..=0xEF).contains(&b0) {
        if bytes.len() < 3 {
            // Reject an obviously invalid second byte before declaring incomplete.
            if bytes.len() >= 2 && ((bytes[1] & 0xC0) != 0x80) {
                return Utf8DecodeStep::Invalid;
            }
            return Utf8DecodeStep::Incomplete;
        }
        let b1 = bytes[1];
        let b2 = bytes[2];
        if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
            return Utf8DecodeStep::Invalid;
        }
        let cp = (u32::from(b0 & 0x0F) << 12) | (u32::from(b1 & 0x3F) << 6) | u32::from(b2 & 0x3F);
        if cp < 0x800 {
            return Utf8DecodeStep::Invalid;
        }
        return match char::from_u32(cp) {
            Some(c) => Utf8DecodeStep::Char(c, 3),
            None => Utf8DecodeStep::Invalid,
        };
    }
    if (0xF0..=0xF4).contains(&b0) {
        if bytes.len() < 4 {
            if bytes.len() >= 2 && ((bytes[1] & 0xC0) != 0x80) {
                return Utf8DecodeStep::Invalid;
            }
            if bytes.len() >= 3 && ((bytes[2] & 0xC0) != 0x80) {
                return Utf8DecodeStep::Invalid;
            }
            return Utf8DecodeStep::Incomplete;
        }
        let b1 = bytes[1];
        let b2 = bytes[2];
        let b3 = bytes[3];
        if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
            return Utf8DecodeStep::Invalid;
        }
        let cp = (u32::from(b0 & 0x07) << 18)
            | (u32::from(b1 & 0x3F) << 12)
            | (u32::from(b2 & 0x3F) << 6)
            | u32::from(b3 & 0x3F);
        if cp < 0x10000 {
            return Utf8DecodeStep::Invalid;
        }
        return match char::from_u32(cp) {
            Some(c) => Utf8DecodeStep::Char(c, 4),
            None => Utf8DecodeStep::Invalid,
        };
    }
    Utf8DecodeStep::Invalid
}

// ---- 1. `msvcp140.dll` (`std::codecvt<wchar_t, char, _Mbstatet>`) ----

hcb51_abi_fn!(pub hle_codecvt_wd_do_always_noconv(_this: *const c_void) -> u8 {
    0
});

hcb51_abi_fn!(pub hle_codecvt_wd_do_encoding(_this: *const c_void) -> i32 {
    0
});

hcb51_abi_fn!(pub hle_codecvt_wd_do_max_length(_this: *const c_void) -> i32 {
    4
});

hcb51_abi_fn!(pub hle_codecvt_wd_do_unshift(
    _this: *const c_void,
    _state: *mut c_void,
    to: *mut u8,
    _to_end: *mut u8,
    to_next: *mut *mut u8,
) -> i32 {
    if is_valid_ptr(to_next) {
        *to_next = to;
    }
    CODECVT_NOCONV
});

hcb51_abi_fn!(pub hle_codecvt_wd_do_in(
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
    let valid_ptrs = is_valid_ptr(from)
        && is_valid_ptr(from_end)
        && is_valid_ptr(to)
        && is_valid_ptr(to_end)
        && (from as usize) <= (from_end as usize)
        && (to as usize) <= (to_end as usize);

    let result = if !valid_ptrs {
        CODECVT_ERROR
    } else {
        let mut status = CODECVT_OK;
        while (fi as usize) < (from_end as usize) {
            let rem_in = (from_end as usize) - (fi as usize);
            let rem_out = ((to_end as usize) - (ti as usize)) / std::mem::size_of::<u16>();
            if rem_out == 0 {
                status = CODECVT_PARTIAL;
                break;
            }
            let src = std::slice::from_raw_parts(fi, rem_in);
            match decode_one_utf8(src) {
                Utf8DecodeStep::Char(ch, consumed) => {
                    let mut u16_buf = [0u16; 2];
                    let encoded = ch.encode_utf16(&mut u16_buf);
                    if encoded.len() > rem_out {
                        status = CODECVT_PARTIAL;
                        break;
                    }
                    for &unit in encoded.iter() {
                        *ti = unit;
                        ti = ti.add(1);
                    }
                    fi = fi.add(consumed);
                }
                Utf8DecodeStep::Incomplete => {
                    status = CODECVT_PARTIAL;
                    break;
                }
                Utf8DecodeStep::Invalid => {
                    status = CODECVT_ERROR;
                    break;
                }
            }
        }
        status
    };

    if is_valid_ptr(from_next) {
        *from_next = fi;
    }
    if is_valid_ptr(to_next) {
        *to_next = ti;
    }
    result
});

hcb51_abi_fn!(pub hle_codecvt_wd_do_out(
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
    let valid_ptrs = is_valid_ptr(from)
        && is_valid_ptr(from_end)
        && is_valid_ptr(to)
        && is_valid_ptr(to_end)
        && (from as usize) <= (from_end as usize)
        && (to as usize) <= (to_end as usize);

    let result = if !valid_ptrs {
        CODECVT_ERROR
    } else {
        let mut status = CODECVT_OK;
        while (fi as usize) < (from_end as usize) {
            let rem_in = ((from_end as usize) - (fi as usize)) / std::mem::size_of::<u16>();
            let rem_out = (to_end as usize) - (ti as usize);
            if rem_out == 0 {
                status = CODECVT_PARTIAL;
                break;
            }
            let unit = *fi;
            let (ch, consumed_units) = if (0xD800..=0xDBFF).contains(&unit) {
                if rem_in < 2 {
                    status = CODECVT_PARTIAL;
                    break;
                }
                let low = *fi.add(1);
                if !(0xDC00..=0xDFFF).contains(&low) {
                    status = CODECVT_ERROR;
                    break;
                }
                let cp = 0x10000 + ((u32::from(unit - 0xD800) << 10) | u32::from(low - 0xDC00));
                match char::from_u32(cp) {
                    Some(c) => (c, 2),
                    None => {
                        status = CODECVT_ERROR;
                        break;
                    }
                }
            } else if (0xDC00..=0xDFFF).contains(&unit) {
                status = CODECVT_ERROR;
                break;
            } else {
                match char::from_u32(u32::from(unit)) {
                    Some(c) => (c, 1),
                    None => {
                        status = CODECVT_ERROR;
                        break;
                    }
                }
            };

            let mut utf8_buf = [0u8; 4];
            let encoded = ch.encode_utf8(&mut utf8_buf).as_bytes();
            if encoded.len() > rem_out {
                status = CODECVT_PARTIAL;
                break;
            }
            std::ptr::copy_nonoverlapping(encoded.as_ptr(), ti, encoded.len());
            ti = ti.add(encoded.len());
            fi = fi.add(consumed_units);
        }
        status
    };

    if is_valid_ptr(from_next) {
        *from_next = fi;
    }
    if is_valid_ptr(to_next) {
        *to_next = ti;
    }
    result
});

hcb51_abi_fn!(pub hle_codecvt_wd_do_length(
    _this: *const c_void,
    _state: *mut c_void,
    from: *const u8,
    from_end: *const u8,
    count: usize,
) -> i32 {
    if !is_valid_ptr(from) || !is_valid_ptr(from_end) || (from as usize) >= (from_end as usize) {
        return 0;
    }
    let total = (from_end as usize) - (from as usize);
    let src = std::slice::from_raw_parts(from, total);
    let mut byte_idx = 0usize;
    let mut out_units = 0usize;
    while byte_idx < src.len() && out_units < count {
        match decode_one_utf8(&src[byte_idx..]) {
            Utf8DecodeStep::Char(ch, consumed) => {
                let needed = ch.len_utf16();
                if out_units + needed > count {
                    break;
                }
                byte_idx += consumed;
                out_units += needed;
            }
            Utf8DecodeStep::Incomplete | Utf8DecodeStep::Invalid => break,
        }
    }
    byte_idx.min(i32::MAX as usize) as i32
});

// ---- 2. `msvcp140.dll` (`std::_Locinfo` narrow day/month tables + `std::ctype<char>::widen`) ----

hcb51_abi_fn!(pub hle_locinfo_getdays(_this: *const c_void) -> *const i8 {
    LOCINFO_DAYS_C.as_ptr().cast::<i8>()
});

hcb51_abi_fn!(pub hle_locinfo_getmonths(_this: *const c_void) -> *const i8 {
    LOCINFO_MONTHS_C.as_ptr().cast::<i8>()
});

hcb51_abi_fn!(pub hle_ctype_char_widen(_this: *const c_void, ch: i8) -> i8 {
    ch
});

// ---- 3. `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`) ----

#[inline]
fn lanczos_ln_gamma(x: f64) -> f64 {
    let z = x - 1.0;
    let mut sum = LANCZOS_COEFFS[0];
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + LANCZOS_G + 0.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

#[inline]
fn gamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if x < 0.5 {
        if x.floor() == x {
            return f64::NAN;
        }
        let s = (PI * x).sin();
        if s == 0.0 {
            return f64::NAN;
        }
        PI / (s * lanczos_ln_gamma(1.0 - x).exp())
    } else {
        lanczos_ln_gamma(x).exp()
    }
}

#[inline]
fn lgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() || x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.5 {
        if x.floor() == x {
            return f64::INFINITY;
        }
        let s = (PI * x).sin().abs();
        if s == 0.0 {
            return f64::INFINITY;
        }
        PI.ln() - s.ln() - lanczos_ln_gamma(1.0 - x)
    } else {
        lanczos_ln_gamma(x)
    }
}

hcb51_abi_fn!(pub hle_crt_fdpcomp(x: f32, y: f32) -> i16 {
    if x.is_nan() || y.is_nan() {
        0
    } else if x < y {
        FP_LT
    } else if x > y {
        FP_GT
    } else {
        FP_EQ
    }
});

hcb51_abi_fn!(pub hle_crt_fdimf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        f32::NAN
    } else if x > y {
        x - y
    } else {
        0.0
    }
});

hcb51_abi_fn!(pub hle_crt_lgammaf(x: f32) -> f32 {
    lgamma_f64(f64::from(x)) as f32
});

hcb51_abi_fn!(pub hle_crt_tgammaf(x: f32) -> f32 {
    gamma_f64(f64::from(x)) as f32
});

/// Resolves a `human_cpp_batch51` export address (`u64`).
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (MSVCP140_DLL, "?do_always_noconv@?$codecvt@_WDU_Mbstatet@@@std@@MEBA_NXZ") => {
            hle_codecvt_wd_do_always_noconv as *const () as usize
        }
        (MSVCP140_DLL, "?do_encoding@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHXZ") => {
            hle_codecvt_wd_do_encoding as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?do_in@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEA_W3AEAPEA_W@Z",
        ) => hle_codecvt_wd_do_in as *const () as usize,
        (
            MSVCP140_DLL,
            "?do_length@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEBD1_K@Z",
        ) => hle_codecvt_wd_do_length as *const () as usize,
        (MSVCP140_DLL, "?do_max_length@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHXZ") => {
            hle_codecvt_wd_do_max_length as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?do_out@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEB_W1AEAPEB_WPEAD3AEAPEAD@Z",
        ) => hle_codecvt_wd_do_out as *const () as usize,
        (
            MSVCP140_DLL,
            "?do_unshift@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
        ) => hle_codecvt_wd_do_unshift as *const () as usize,
        (MSVCP140_DLL, "?_Getdays@_Locinfo@std@@QEBAPEBDXZ") => {
            hle_locinfo_getdays as *const () as usize
        }
        (MSVCP140_DLL, "?_Getmonths@_Locinfo@std@@QEBAPEBDXZ") => {
            hle_locinfo_getmonths as *const () as usize
        }
        (MSVCP140_DLL, "?widen@?$ctype@D@std@@QEBADD@Z") => {
            hle_ctype_char_widen as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_fdpcomp") => hle_crt_fdpcomp as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "fdimf") => hle_crt_fdimf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "lgammaf") => hle_crt_lgammaf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "tgammaf") => hle_crt_tgammaf as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch51` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::ptr;

    #[test]
    fn batch51_exports_resolve_cleanly() {
        let expected = [
            (
                MSVCP140_DLL,
                "?do_always_noconv@?$codecvt@_WDU_Mbstatet@@@std@@MEBA_NXZ",
            ),
            (
                MSVCP140_DLL,
                "?do_encoding@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHXZ",
            ),
            (
                MSVCP140_DLL,
                "?do_in@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEA_W3AEAPEA_W@Z",
            ),
            (
                MSVCP140_DLL,
                "?do_length@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEBD1_K@Z",
            ),
            (
                MSVCP140_DLL,
                "?do_max_length@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHXZ",
            ),
            (
                MSVCP140_DLL,
                "?do_out@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEB_W1AEAPEB_WPEAD3AEAPEAD@Z",
            ),
            (
                MSVCP140_DLL,
                "?do_unshift@?$codecvt@_WDU_Mbstatet@@@std@@MEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
            ),
            (MSVCP140_DLL, "?_Getdays@_Locinfo@std@@QEBAPEBDXZ"),
            (MSVCP140_DLL, "?_Getmonths@_Locinfo@std@@QEBAPEBDXZ"),
            (MSVCP140_DLL, "?widen@?$ctype@D@std@@QEBADD@Z"),
            (UCRTBASE_DLL, "_fdpcomp"),
            (UCRTBASE_DLL, "fdimf"),
            (UCRTBASE_DLL, "lgammaf"),
            (UCRTBASE_DLL, "tgammaf"),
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
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export wiring for {dll}!{sym}"
            );
        }
        assert!(
            super::super::lookup_win64_os_export("api-ms-win-crt-math-l1-1-0.dll", "tgammaf")
                .is_some()
        );
    }

    #[test]
    fn batch51_codecvt_locinfo_and_math_contracts() {
        let mut mbstate = 0u64;
        let sample = "Hi \u{00E9} \u{1F600}";
        let src_bytes = sample.as_bytes();
        let mut wide_out = [0u16; 16];
        let mut utf8_out = [0u8; 32];
        let mut from_next: *const u8 = ptr::null();
        let mut to_next_w: *mut u16 = ptr::null_mut();
        let mut from_next_w: *const u16 = ptr::null();
        let mut to_next_b: *mut u8 = ptr::null_mut();

        unsafe {
            assert_eq!(hle_codecvt_wd_do_always_noconv(ptr::null()), 0);
            assert_eq!(hle_codecvt_wd_do_encoding(ptr::null()), 0);
            assert_eq!(hle_codecvt_wd_do_max_length(ptr::null()), 4);
            assert_eq!(
                hle_codecvt_wd_do_unshift(
                    ptr::null(),
                    (&mut mbstate as *mut u64).cast(),
                    utf8_out.as_mut_ptr(),
                    utf8_out.as_mut_ptr().add(utf8_out.len()),
                    &mut to_next_b,
                ),
                CODECVT_NOCONV
            );
            assert_eq!(to_next_b, utf8_out.as_mut_ptr());

            let rc_in = hle_codecvt_wd_do_in(
                ptr::null(),
                (&mut mbstate as *mut u64).cast(),
                src_bytes.as_ptr(),
                src_bytes.as_ptr().add(src_bytes.len()),
                &mut from_next,
                wide_out.as_mut_ptr(),
                wide_out.as_mut_ptr().add(wide_out.len()),
                &mut to_next_w,
            );
            assert_eq!(rc_in, CODECVT_OK);
            let wide_len = to_next_w.offset_from(wide_out.as_mut_ptr()) as usize;
            let expected_wide: Vec<u16> = sample.encode_utf16().collect();
            assert_eq!(&wide_out[..wide_len], expected_wide.as_slice());

            assert_eq!(
                hle_codecvt_wd_do_length(
                    ptr::null(),
                    (&mut mbstate as *mut u64).cast(),
                    src_bytes.as_ptr(),
                    src_bytes.as_ptr().add(src_bytes.len()),
                    expected_wide.len(),
                ),
                src_bytes.len() as i32
            );
            // Surrogate pair requires 2 UTF-16 units; requesting 6 stops before the emoji.
            assert_eq!(
                hle_codecvt_wd_do_length(
                    ptr::null(),
                    (&mut mbstate as *mut u64).cast(),
                    src_bytes.as_ptr(),
                    src_bytes.as_ptr().add(src_bytes.len()),
                    6,
                ),
                "Hi \u{00E9} ".len() as i32
            );

            let rc_out = hle_codecvt_wd_do_out(
                ptr::null(),
                (&mut mbstate as *mut u64).cast(),
                wide_out.as_ptr(),
                wide_out.as_ptr().add(wide_len),
                &mut from_next_w,
                utf8_out.as_mut_ptr(),
                utf8_out.as_mut_ptr().add(utf8_out.len()),
                &mut to_next_b,
            );
            assert_eq!(rc_out, CODECVT_OK);
            let utf8_len = to_next_b.offset_from(utf8_out.as_mut_ptr()) as usize;
            assert_eq!(&utf8_out[..utf8_len], src_bytes);

            let days = CStr::from_ptr(hle_locinfo_getdays(ptr::null()))
                .to_str()
                .unwrap();
            let months = CStr::from_ptr(hle_locinfo_getmonths(ptr::null()))
                .to_str()
                .unwrap();
            assert!(days.starts_with(":Sun:Sunday:") && days.ends_with(":Sat:Saturday"));
            assert!(months.starts_with(":Jan:January:") && months.ends_with(":Dec:December"));
            assert_eq!(hle_ctype_char_widen(ptr::null(), b'A' as i8), b'A' as i8);

            assert_eq!(hle_crt_fdpcomp(1.0, 2.0), FP_LT);
            assert_eq!(hle_crt_fdpcomp(2.0, 2.0), FP_EQ);
            assert_eq!(hle_crt_fdpcomp(3.0, 2.0), FP_GT);
            assert_eq!(hle_crt_fdpcomp(f32::NAN, 1.0), 0);

            assert_eq!(hle_crt_fdimf(5.0, 2.0), 3.0);
            assert_eq!(hle_crt_fdimf(2.0, 5.0), 0.0);
            assert!(hle_crt_fdimf(f32::NAN, 1.0).is_nan());

            assert!((hle_crt_tgammaf(5.0) - 24.0).abs() < 1e-4);
            assert!((hle_crt_tgammaf(0.5) - (PI.sqrt() as f32)).abs() < 1e-5);
            assert!((hle_crt_tgammaf(-0.5) - (-2.0 * PI.sqrt() as f32)).abs() < 1e-5);
            assert!(hle_crt_tgammaf(-1.0).is_nan());
            assert_eq!(hle_crt_tgammaf(0.0), f32::INFINITY);
            assert_eq!(hle_crt_tgammaf(-0.0), f32::NEG_INFINITY);

            assert!(hle_crt_lgammaf(1.0).abs() < 1e-5);
            assert!(hle_crt_lgammaf(2.0).abs() < 1e-5);
            assert!((hle_crt_lgammaf(5.0) - 24.0_f32.ln()).abs() < 1e-5);
            assert_eq!(hle_crt_lgammaf(0.0), f32::INFINITY);
            assert_eq!(hle_crt_lgammaf(-2.0), f32::INFINITY);
        }
    }
}
