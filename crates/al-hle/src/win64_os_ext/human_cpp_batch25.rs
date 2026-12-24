//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch25`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `castano/nvidia-texture-tools` `2.1.2` (`nvcompress.exe`, `nvdecompress.exe`,
//!   `nvtt.dll`; MIT, C++ MSVC)
//! - `uclouvain/openjpeg` `v2.5.4` (`opj_compress.exe`, `opj_decompress.exe`,
//!   `opj_dump.exe`, `openjp2.dll`; BSD-2-Clause, C MSVC)
//! - `ebiggers/libdeflate` `v1.27` (`gzip.exe`, `gunzip.exe`, `checksum.exe`,
//!   `benchmark.exe`, `libdeflate.dll`; MIT, C MinGW)
//! - `etcd-io/etcd` `v3.7.5` (`etcdctl.exe`, `etcdutl.exe`, `etcd.exe`;
//!   Apache-2.0, Go)
//! - `aquasecurity/trivy` `v0.77.0` (`trivy.exe`; Apache-2.0, Go)
//! - `anchore/grype` `v0.124.0` (`grype.exe`; Apache-2.0, Go)
//! - `charmbracelet/glow` `v3.1.0` (`glow.exe`; MIT, Go)
//! - `charmbracelet/gum` `v2.0.2` (`gum.exe`; MIT, Go)
//! - `schollz/croc` `v11.7.5` (`croc.exe`; MIT, Go)
//! - `pocketbase/pocketbase` `v0.40.6` (`pocketbase.exe`; MIT, Go)
//! - `ko-build/ko` `v0.19.2` (`ko.exe`; Apache-2.0, Go)
//! - `jesseduffield/lazydocker` `v0.25.2` (`lazydocker.exe`; MIT, Go)
//!
//! Exports implemented here (6 total, zero duplicates with earlier batches):
//! - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-stdio-l1-1-0.dll`, 5):
//!   - `_fclose_nolock`
//!   - `_fread_nolock`
//!   - `_fseek_nolock`
//!   - `_ftell_nolock`
//!   - `_fwrite_nolock`
//! - `dbghelp.dll` (1):
//!   - `SymGetSymFromAddr64`

use std::ffi::c_void;
use std::ptr;

use crate::resolver::ImportResolution;
use crate::win64_os_ext::crt_gdi_ext::{self, hle_crt_fseek, hle_crt_ftell, CrtReadByte};
use crate::win64_os_ext::default_os_ext;
use crate::win64_os_ext::godot_msvcrt_gdi_final;

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const EBADF: i32 = 9;
const EINVAL: i32 = 22;
const ERROR_NOT_FOUND: u32 = 1168;
const IMAGEHLP_SYMBOL64_MIN_SIZE: u32 = 0x20;
const IMAGEHLP_SYM64_ADDR_OFFSET: usize = 0x08;
const IMAGEHLP_SYM64_SIZE_OFFSET: usize = 0x10;
const IMAGEHLP_SYM64_FLAGS_OFFSET: usize = 0x14;
const IMAGEHLP_SYM64_MAX_NAME_OFFSET: usize = 0x18;
const IMAGEHLP_SYM64_NAME_OFFSET: usize = 0x1C;

macro_rules! hcb25_abi_fn {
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

// ---- 1. `ucrtbase.dll` / `msvcrt.dll` unlocked CRT stdio helpers ----

// `_fseek_nolock(FILE *stream, long offset, int origin)`.
//
// Delegates to `crt_gdi_ext::hle_crt_fseek`, sharing the active `FILE*` table
// and runtime hooks (Win64 LLP64 `long` is 32-bit signed).
hcb25_abi_fn!(pub hle_fseek_nolock(stream: *mut c_void, offset: i32, origin: i32) -> i32 {
    hle_crt_fseek(stream, offset, origin)
});

// `_ftell_nolock(FILE *stream)`.
//
// Delegates to `crt_gdi_ext::hle_crt_ftell`, sharing the active `FILE*` table
// and runtime hooks (Win64 LLP64 `long` is 32-bit signed).
hcb25_abi_fn!(pub hle_ftell_nolock(stream: *mut c_void) -> i32 {
    hle_crt_ftell(stream)
});

// `_fread_nolock(void *buffer, size_t size, size_t count, FILE *stream)`.
//
// Reads up to `size * count` bytes from either the active runtime CRT stream
// hooks or the standalone `crt_gdi` stream table, returning the count of whole
// `size`-byte elements successfully copied.
hcb25_abi_fn!(pub hle_fread_nolock(
    buffer: *mut u8,
    size: usize,
    count: usize,
    stream: *mut c_void,
) -> usize {
    let ctx = default_os_ext();
    if size == 0 || count == 0 {
        return 0;
    }
    if !is_valid_mut_ptr(buffer) || !is_valid_mut_ptr(stream) {
        ctx.crt_gdi.set_local_errno(EINVAL);
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        ctx.crt_gdi.set_local_errno(EINVAL);
        return 0;
    };
    let dst = std::slice::from_raw_parts_mut(buffer, total);
    if let Some(hooks) = crt_gdi_ext::active_hooks() {
        let mut read_bytes = 0usize;
        let mut known = true;
        while read_bytes < total {
            match (hooks.stream_read_byte)(stream) {
                CrtReadByte::Byte(b) => {
                    dst[read_bytes] = b;
                    read_bytes += 1;
                }
                CrtReadByte::Eof | CrtReadByte::Error => break,
                CrtReadByte::UnknownStream => {
                    known = false;
                    break;
                }
            }
        }
        if known {
            return read_bytes / size;
        }
    }
    match ctx.crt_gdi.read_local_stream(stream, dst) {
        Some(n) => n / size,
        None => {
            ctx.crt_gdi.set_local_errno(EBADF);
            0
        }
    }
});

// `_fwrite_nolock(const void *buffer, size_t size, size_t count, FILE *stream)`.
//
// Writes `size * count` bytes to either the active runtime CRT write hook
// (synchronous unbuffered write) or the standalone `crt_gdi` stream table,
// returning the count of whole `size`-byte elements successfully written.
hcb25_abi_fn!(pub hle_fwrite_nolock(
    buffer: *const u8,
    size: usize,
    count: usize,
    stream: *mut c_void,
) -> usize {
    let ctx = default_os_ext();
    if size == 0 || count == 0 {
        return 0;
    }
    if !is_valid_ptr(buffer) || !is_valid_mut_ptr(stream) {
        ctx.crt_gdi.set_local_errno(EINVAL);
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        ctx.crt_gdi.set_local_errno(EINVAL);
        return 0;
    };
    let src = std::slice::from_raw_parts(buffer, total);
    if let Some(hooks) = godot_msvcrt_gdi_final::active_hooks() {
        if (hooks.stream_exists)(stream) {
            return if (hooks.stream_write)(stream, src) {
                count
            } else {
                0
            };
        }
    }
    match ctx.crt_gdi.write_local_stream(stream, src) {
        Some(n) => n / size,
        None => {
            ctx.crt_gdi.set_local_errno(EBADF);
            0
        }
    }
});

// `_fclose_nolock(FILE *stream)`.
//
// Removes standalone `crt_gdi` streams directly. For active runtime-hooked
// streams (whose writes are synchronous), validates stream membership and
// returns `0` on known streams or `EOF` (`-1`) with `EBADF` otherwise.
hcb25_abi_fn!(pub hle_fclose_nolock(stream: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    if !is_valid_mut_ptr(stream) {
        ctx.crt_gdi.set_local_errno(EINVAL);
        return -1;
    }
    if let Some(rc) = ctx.crt_gdi.close_local_stream(stream) {
        ctx.crt_gdi.set_local_errno(0);
        return rc;
    }
    if let Some(hooks) = godot_msvcrt_gdi_final::active_hooks() {
        if (hooks.stream_exists)(stream) {
            ctx.crt_gdi.set_local_errno(0);
            return 0;
        }
    }
    ctx.crt_gdi.set_local_errno(EBADF);
    -1
});

// ---- 2. `dbghelp.dll` symbol lookup helper ----

// `SymGetSymFromAddr64(HANDLE hProcess, DWORD64 qwAddr, PDWORD64 pdwDisplacement, PIMAGEHLP_SYMBOL64 Symbol)`.
//
// Matches `godot_batch2::hle_sym_from_addr`: zeroes `*pdwDisplacement`, clears
// caller-owned `IMAGEHLP_SYMBOL64` fields when `SizeOfStruct >= 0x20`, sets
// `ERROR_NOT_FOUND`, and returns `FALSE` (`0`) because no PDB symbol store is loaded.
hcb25_abi_fn!(pub hle_sym_get_sym_from_addr_64(
    _h_process: *mut c_void,
    _qw_addr: u64,
    pdw_displacement: *mut u64,
    symbol: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pdw_displacement) {
        ptr::write_unaligned(pdw_displacement, 0);
    }
    if is_valid_mut_ptr(symbol) {
        let base = symbol.cast::<u8>();
        let size_of_struct = ptr::read_unaligned(base.cast::<u32>());
        if size_of_struct >= IMAGEHLP_SYMBOL64_MIN_SIZE {
            ptr::write_unaligned(base.add(IMAGEHLP_SYM64_ADDR_OFFSET).cast::<u64>(), 0);
            ptr::write_unaligned(base.add(IMAGEHLP_SYM64_SIZE_OFFSET).cast::<u32>(), 0);
            ptr::write_unaligned(base.add(IMAGEHLP_SYM64_FLAGS_OFFSET).cast::<u32>(), 0);
            let max_name =
                ptr::read_unaligned(base.add(IMAGEHLP_SYM64_MAX_NAME_OFFSET).cast::<u32>());
            if max_name >= 1 {
                ptr::write_unaligned(base.add(IMAGEHLP_SYM64_NAME_OFFSET), 0u8);
            }
        }
    }
    default_os_ext().godot_batch2.set_last_error(ERROR_NOT_FOUND);
    0
});

// ---- Dispatch tables ----

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_fclose_nolock")
        | (UCRTBASE_DLL | MSVCRT_DLL, "_fread_nolock")
        | (UCRTBASE_DLL | MSVCRT_DLL, "_fseek_nolock")
        | (UCRTBASE_DLL | MSVCRT_DLL, "_ftell_nolock")
        | (UCRTBASE_DLL | MSVCRT_DLL, "_fwrite_nolock") => Some(ImportResolution::HleImplemented),
        (DBGHELP_DLL, "SymGetSymFromAddr64") => Some(ImportResolution::HleStubbed),
        _ => None,
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (UCRTBASE_DLL | MSVCRT_DLL, "_fclose_nolock") => hle_fclose_nolock as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_fread_nolock") => hle_fread_nolock as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_fseek_nolock") => hle_fseek_nolock as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_ftell_nolock") => hle_ftell_nolock as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_fwrite_nolock") => hle_fwrite_nolock as *const () as usize,
        (DBGHELP_DLL, "SymGetSymFromAddr64") => hle_sym_get_sym_from_addr_64 as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::crt_gdi_ext::hle_crt_fopen_s;
    use std::ffi::CString;

    #[test]
    fn all_batch25_exports_are_classified_and_registered() {
        let impl_pairs = [
            (UCRTBASE_DLL, "_fclose_nolock"),
            (UCRTBASE_DLL, "_fread_nolock"),
            (UCRTBASE_DLL, "_fseek_nolock"),
            (UCRTBASE_DLL, "_ftell_nolock"),
            (UCRTBASE_DLL, "_fwrite_nolock"),
            (MSVCRT_DLL, "_fclose_nolock"),
            (MSVCRT_DLL, "_fread_nolock"),
            (MSVCRT_DLL, "_fseek_nolock"),
            (MSVCRT_DLL, "_ftell_nolock"),
            (MSVCRT_DLL, "_fwrite_nolock"),
        ];
        for (dll, sym) in impl_pairs {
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
        assert_eq!(
            classify_export(DBGHELP_DLL, "SymGetSymFromAddr64"),
            Some(ImportResolution::HleStubbed)
        );
        assert!(lookup_export(DBGHELP_DLL, "SymGetSymFromAddr64").is_some_and(|p| p != 0));
        assert_eq!(classify_export("kernel32.dll", "_fclose_nolock"), None);
        assert_eq!(lookup_export(UCRTBASE_DLL, "SymGetSymFromAddr64"), None);
    }

    #[test]
    fn nolock_stdio_round_trip_and_double_close() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "al_batch25_nolock_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let file_path = tmp_dir.join("sample.bin");

        let ctx = default_os_ext();
        let vfs = std::sync::Arc::new(crate::vfs::VfsRouter::new(std::sync::Arc::new(
            std::sync::atomic::AtomicU64::new(0x1000),
        )));
        vfs.mount_root("T:\\", &tmp_dir).unwrap();
        ctx.crt_gdi.attach_vfs(vfs);

        let path_c = CString::new("T:\\sample.bin").unwrap();
        let mode_wb = CString::new("wb+").unwrap();
        let mut stream: *mut c_void = ptr::null_mut();

        unsafe {
            let rc = hle_crt_fopen_s(
                &mut stream,
                path_c.as_ptr().cast::<u8>(),
                mode_wb.as_ptr().cast::<u8>(),
            );
            assert_eq!(rc, 0);
            assert!(!stream.is_null());

            let payload = b"AnotherLayerBatch25\x00\x01\x02\xFF";
            let written = hle_fwrite_nolock(payload.as_ptr(), 1, payload.len(), stream);
            assert_eq!(written, payload.len());
            assert_eq!(hle_ftell_nolock(stream), payload.len() as i32);

            assert_eq!(hle_fseek_nolock(stream, 0, 0), 0);
            assert_eq!(hle_ftell_nolock(stream), 0);

            let mut read_buf = vec![0u8; payload.len()];
            let read_n = hle_fread_nolock(read_buf.as_mut_ptr(), 1, read_buf.len(), stream);
            assert_eq!(read_n, payload.len());
            assert_eq!(&read_buf, payload);

            // SEEK_END confirms exact file size.
            assert_eq!(hle_fseek_nolock(stream, 0, 2), 0);
            assert_eq!(hle_ftell_nolock(stream), payload.len() as i32);

            // Close and verify double close returns EOF (-1).
            assert_eq!(hle_fclose_nolock(stream), 0);
            assert_eq!(hle_fclose_nolock(stream), -1);
        }

        assert_eq!(
            std::fs::read(&file_path).unwrap(),
            b"AnotherLayerBatch25\x00\x01\x02\xFF"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn nolock_stdio_rejects_invalid_and_overflow_args() {
        let mut buf = [0u8; 8];
        unsafe {
            assert_eq!(hle_fclose_nolock(ptr::null_mut()), -1);
            assert_eq!(hle_fseek_nolock(ptr::null_mut(), 0, 0), -1);
            assert_eq!(hle_ftell_nolock(ptr::null_mut()), -1);
            assert_eq!(hle_fread_nolock(buf.as_mut_ptr(), 0, 4, ptr::null_mut()), 0);
            assert_eq!(hle_fread_nolock(buf.as_mut_ptr(), 4, 0, ptr::null_mut()), 0);
            assert_eq!(
                hle_fread_nolock(buf.as_mut_ptr(), usize::MAX, 2, 0x20000 as *mut c_void),
                0
            );
            assert_eq!(hle_fwrite_nolock(buf.as_ptr(), 0, 4, ptr::null_mut()), 0);
            assert_eq!(
                hle_fwrite_nolock(buf.as_ptr(), usize::MAX, 2, 0x20000 as *mut c_void),
                0
            );
        }
    }

    #[test]
    fn sym_get_sym_from_addr_64_clears_output_and_returns_false() {
        let mut disp = 0xDEAD_BEEFu64;
        let mut sym = [0xAAu8; 0x40];
        unsafe {
            ptr::write_unaligned(sym.as_mut_ptr().cast::<u32>(), 0x20);
            ptr::write_unaligned(
                sym.as_mut_ptr()
                    .add(IMAGEHLP_SYM64_MAX_NAME_OFFSET)
                    .cast::<u32>(),
                16,
            );
            let ok = hle_sym_get_sym_from_addr_64(
                ptr::null_mut(),
                0x0001_4000_1000,
                &mut disp,
                sym.as_mut_ptr().cast(),
            );
            assert_eq!(ok, 0);
            assert_eq!(disp, 0);
            assert_eq!(
                ptr::read_unaligned(sym.as_ptr().add(IMAGEHLP_SYM64_ADDR_OFFSET).cast::<u64>()),
                0
            );
            assert_eq!(sym[IMAGEHLP_SYM64_NAME_OFFSET], 0);
            assert_eq!(
                hle_sym_get_sym_from_addr_64(ptr::null_mut(), 0, ptr::null_mut(), ptr::null_mut()),
                0
            );
        }
    }
}
