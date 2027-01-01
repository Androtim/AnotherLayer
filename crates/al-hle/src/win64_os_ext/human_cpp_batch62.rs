//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch62`) for Entry #960
//! (M12 Batch 62 real human-written Win64 app compatibility verification on Linux):
//! - `IlyaGrebnov/libbsc` `v3.4.1` (`Apache-2.0`, C++ MSVC + OpenMP block-sorting compressor):
//!   unlocks `bsc.exe` from 133/137 (4 unresolved `VCOMP140.DLL` imports) to 137/137 (100.0%).
//!
//! Exports implemented here (4 total, zero duplicates with earlier batches):
//! - `vcomp140.dll` (4): `_vcomp_ordered_begin`, `_vcomp_ordered_end`,
//!   `_vcomp_ordered_loop_end`, `omp_set_dynamic`
// Spec: https://learn.microsoft.com/en-us/cpp/parallel/openmp/reference/openmp-functions#omp-set-dynamic
// Spec: https://learn.microsoft.com/en-us/cpp/parallel/openmp/reference/openmp-directives#ordered

use std::sync::atomic::{AtomicBool, Ordering};

use crate::resolver::ImportResolution;

const VCOMP140_DLL: &str = "vcomp140.dll";

const SYM_VCOMP_ORDERED_BEGIN: &str = "_vcomp_ordered_begin";
const SYM_VCOMP_ORDERED_END: &str = "_vcomp_ordered_end";
const SYM_VCOMP_ORDERED_LOOP_END: &str = "_vcomp_ordered_loop_end";
const SYM_OMP_SET_DYNAMIC: &str = "omp_set_dynamic";

/// Records the last caller preference passed to `omp_set_dynamic`.
/// AnotherLayer's single-threaded `vcomp140.dll` team model keeps `omp_get_dynamic()` at `0`
/// (dynamic thread adjustment disabled), which is explicitly permitted by OpenMP.
static OMP_DYNAMIC_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(target_arch = "x86_64")]
macro_rules! hcb62_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract matching the documented MSVC OpenMP signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb62_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract matching the documented MSVC OpenMP signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- vcomp140.dll OpenMP helpers (single-threaded team model matching batches 6, 24, 52, 56) ----

// `void __cdecl _vcomp_ordered_begin(void)`
// Enters a `#pragma omp ordered` block in iteration order.
// In the single-threaded team model, loop iterations already run strictly sequentially in order.
hcb62_abi_fn!(pub hle_vcomp_ordered_begin() -> () {});

// `void __cdecl _vcomp_ordered_end(void)`
// Exits a `#pragma omp ordered` block paired with `_vcomp_ordered_begin`.
hcb62_abi_fn!(pub hle_vcomp_ordered_end() -> () {});

// `void __cdecl _vcomp_ordered_loop_end(void)`
// Finalizes an `#pragma omp for ordered` loop region.
hcb62_abi_fn!(pub hle_vcomp_ordered_loop_end() -> () {});

// `void __cdecl omp_set_dynamic(int dynamic_threads)`
// Configures whether the OpenMP runtime may dynamically adjust team size.
hcb62_abi_fn!(pub hle_omp_set_dynamic(dynamic_threads: i32) -> () {
    OMP_DYNAMIC_REQUESTED.store(dynamic_threads != 0, Ordering::Release);
});

/// Resolves a `human_cpp_batch62` export function address for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (VCOMP140_DLL, SYM_VCOMP_ORDERED_BEGIN) => hle_vcomp_ordered_begin as *const () as usize,
        (VCOMP140_DLL, SYM_VCOMP_ORDERED_END) => hle_vcomp_ordered_end as *const () as usize,
        (VCOMP140_DLL, SYM_VCOMP_ORDERED_LOOP_END) => {
            hle_vcomp_ordered_loop_end as *const () as usize
        }
        (VCOMP140_DLL, SYM_OMP_SET_DYNAMIC) => hle_omp_set_dynamic as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch62` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (VCOMP140_DLL, SYM_VCOMP_ORDERED_BEGIN),
        (VCOMP140_DLL, SYM_VCOMP_ORDERED_END),
        (VCOMP140_DLL, SYM_VCOMP_ORDERED_LOOP_END),
        (VCOMP140_DLL, SYM_OMP_SET_DYNAMIC),
    ];

    #[test]
    fn batch62_exports_resolve_through_mod_rs() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert_eq!(
                super::super::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing mod.rs classify_win64_os_symbol for {dll}!{sym}"
            );
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export for {dll}!{sym}"
            );
        }
        assert!(classify_export("kernel32.dll", SYM_VCOMP_ORDERED_BEGIN).is_none());
        assert!(lookup_export(VCOMP140_DLL, "_vcomp_nonexistent").is_none());
    }

    #[test]
    fn batch62_openmp_ordered_and_dynamic_helpers() {
        unsafe {
            hle_vcomp_ordered_begin();
            hle_vcomp_ordered_end();
            hle_vcomp_ordered_loop_end();
            hle_omp_set_dynamic(1);
            assert!(OMP_DYNAMIC_REQUESTED.load(Ordering::Acquire));
            hle_omp_set_dynamic(0);
            assert!(!OMP_DYNAMIC_REQUESTED.load(Ordering::Acquire));
        }
    }
}
