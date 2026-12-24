//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch19`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `duckdb/duckdb` `v2.0.1` (`duckdb.exe`; MIT, C++ MSVC)
//! - `WebAssembly/binaryen` `version_134.a` (`wasm-as.exe`, `wasm-opt.exe`,
//!   `wasm-dis.exe`, `wasm2js.exe`, `wasm-metadce.exe`, `wasm-merge.exe`,
//!   `wasm-shell.exe`; Apache-2.0, C++ MSVC)
//! - `microsoft/DirectXTex` `dec2026` (`texconv.exe`, `texdiag.exe`,
//!   `texassemble.exe`; MIT, C++ MSVC)
//! - `rclone/rclone` `v1.76.1` (`rclone.exe`; MIT, Go)
//! - `caddyserver/caddy` `v2.11.9` (`caddy.exe`; Apache-2.0, Go)
//! - `AOMediaCodec/libavif` `v1.4.2` (`avifenc.exe`, `avifdec.exe`,
//!   `avifgainmaputil.exe`; BSD-2-Clause, C)
//!
//! Every verified executable achieved 100% static PE64 import coverage
//! (`unresolved=0`) on Linux with zero missing Win64 exports, so no duplicate
//! symbol names are added. During the follow-up audit of Win32 extended-length
//! and device path helpers inside `win64_os_ext`, we found three remaining
//! sites that diverged from the shared local-path validator in
//! `human_cpp_batch18`:
//! - `godot_batch5::sanitize_dos_device_prefix` (`SHCreateItemFromParsingName`,
//!   `SHFileOperationW`) rejected valid `//?/C:/...` paths (emitted directly by
//!   Go tools such as `rclone.exe`) while allowing `\??\...` NT object paths
//!   and `..` traversal segments.
//! - `cli_batch4_ext::hle_get_volume_path_name_w` (`GetVolumePathNameW`)
//!   stripped only `\\?\` and `\\.\`, missing `//?/` and `//./`, and failed to
//!   reject extended UNC (`\\?\UNC\...`, `//?/UNC/...`, `\\.\UNC\...`), plain
//!   UNC, `\??\...`, and `..` traversal segments.
//! - `cli_batch7_ext::hle_nt_query_object` (`ObjectNameInformation`) used
//!   `trim_start_matches(r"\\?\")`, leaving `//?/` unstripped and allowing
//!   repeated prefix stripping.
//!
//! This module adds two small allocation-free/minimal helpers built on top of
//! [`super::human_cpp_batch18::unwrap_local_path_or_none`] so all three sites
//! apply identical local-path acceptance and sandbox rejection rules.

use crate::resolver::ImportResolution;

/// Default NT volume device name returned when `NtQueryObject` cannot safely
/// unwrap a handle's local path.
pub(crate) const FALLBACK_NT_VOLUME_NAME: &str = r"\Device\HarddiskVolume1";

/// Validates and unwraps a Win32 path passed to `GetVolumePathNameW`.
///
/// Accepts:
/// - local DOS/POSIX paths (`C:\work\file`, `subdir/file`)
/// - extended-length local paths (`\\?\C:\work`, `//?/C:/work`)
/// - Win32 device-namespace local paths (`\\.\C:\`, `//./C:/`) when the suffix
///   itself is a valid non-UNC, non-NT, non-traversal local path
///
/// Rejects empty/whitespace/NUL inputs, `\\?\UNC\...` / `//?/UNC/...` /
/// `\\.\UNC\...` / `//./UNC/...`, triple-slash paths, plain UNC paths,
/// `\??\...` NT object paths, and `..` traversal segments.
#[must_use]
pub(crate) fn unwrap_volume_query_path(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed
        .strip_prefix(r"\\.\")
        .or_else(|| trimmed.strip_prefix("//./"))
    {
        if rest.starts_with(r"\\?\")
            || rest.starts_with("//?/")
            || rest.starts_with(r"\\.\")
            || rest.starts_with("//./")
            || (rest.len() >= 4
                && rest.as_bytes()[..3].eq_ignore_ascii_case(b"UNC")
                && matches!(rest.as_bytes()[3], b'\\' | b'/'))
        {
            return None;
        }
        return super::human_cpp_batch18::unwrap_local_path_or_none(rest);
    }
    super::human_cpp_batch18::unwrap_local_path_or_none(trimmed)
}

/// Formats a Win32 handle path into an NT `ObjectNameInformation` string
/// (`\??\<local>`) after unwrapping a single valid local extended-length prefix
/// (`\\?\` or `//?/`).
///
/// Returns [`FALLBACK_NT_VOLUME_NAME`] if `raw_path` fails sandbox validation.
#[must_use]
pub(crate) fn format_nt_object_name(raw_path: &str) -> String {
    match super::human_cpp_batch18::unwrap_local_path_or_none(raw_path) {
        Some(body) => format!(r"\??\{body}"),
        None => FALLBACK_NT_VOLUME_NAME.to_owned(),
    }
}

/// Classifies any new Win64 OS exports added in batch 19.
///
/// Batch 19 unified Win32 extended-length, device-namespace, and NT object
/// path validation across existing `win64_os_ext` modules without introducing
/// duplicate export names.
pub fn classify_export(_module_name: &str, _sym_name: &str) -> Option<ImportResolution> {
    None
}

/// Resolves any new Win64 OS exports added in batch 19.
pub fn lookup_export(_module_name: &str, _sym_name: &str) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::VfsRouter;
    use crate::win64_os_ext::{
        cli_batch4_ext, default_os_ext, godot_batch5, lock_global_os_ext_for_test,
        HRESULT_FILE_NOT_FOUND, S_OK,
    };
    const ERROR_ACCESS_DENIED: u32 = 5;
    use std::ffi::c_void;
    use std::fs;
    use std::ptr;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn double_wide_nul(paths: &[&str]) -> Vec<u16> {
        let mut out = Vec::new();
        for p in paths {
            out.extend(p.encode_utf16());
            out.push(0);
        }
        out.push(0);
        out
    }

    fn wide_to_string(buf: &[u16]) -> String {
        let end = buf.iter().position(|&u| u == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end])
    }

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("al_hcb19_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    struct DetachOsExtGuard;

    impl Drop for DetachOsExtGuard {
        fn drop(&mut self) {
            default_os_ext().detach_runtime_hooks();
        }
    }

    #[test]
    fn batch19_exports_no_duplicates() {
        assert!(classify_export("kernel32.dll", "GetVolumePathNameW").is_none());
        assert!(lookup_export("kernel32.dll", "GetVolumePathNameW").is_none());
        assert!(classify_export("shell32.dll", "SHCreateItemFromParsingName").is_none());
        assert!(lookup_export("shell32.dll", "SHFileOperationW").is_none());
        assert!(classify_export("ntdll.dll", "NtQueryObject").is_none());
    }

    #[test]
    fn unwrap_volume_query_path_accepts_local_and_device_paths() {
        assert_eq!(
            unwrap_volume_query_path(r"C:\work\batch19.duckdb"),
            Some(r"C:\work\batch19.duckdb")
        );
        assert_eq!(
            unwrap_volume_query_path(r"\\?\C:\work\opt.wasm"),
            Some(r"C:\work\opt.wasm")
        );
        assert_eq!(
            unwrap_volume_query_path("//?/D:/rc_dst/alpha.txt"),
            Some("D:/rc_dst/alpha.txt")
        );
        assert_eq!(unwrap_volume_query_path(r"\\.\C:\"), Some(r"C:\"));
        assert_eq!(unwrap_volume_query_path("//./E:/assets"), Some("E:/assets"));
        assert_eq!(
            unwrap_volume_query_path("subdir/file..name.dds"),
            Some("subdir/file..name.dds")
        );
    }

    #[test]
    fn unwrap_volume_query_path_rejects_unc_nt_empty_and_traversal() {
        for bad in [
            "",
            "   ",
            "a\0b",
            r"\\?\",
            "//?/",
            r"\\.\ ",
            r"\\.\",
            "//./",
            r"\\?\UNC\server\share\file",
            r"//?/unc/server/share/file",
            r"\\.\UNC\server\share\file",
            r"//./unc/server/share/file",
            r"\\.\C:\sub\..\secret",
            r"\\.\\\server\share",
            r"\\.\//?/C:/nested",
            r"\\?\\\server\share\file",
            r"//?///server/share/file",
            r"\\server\share\file",
            "//server/share/file",
            r"\??\C:\Windows\System32",
            r"\??\UNC\server\share",
            r"\\?\C:\work\..\secret",
            "//?/C:/work/../secret",
            r"..\escape",
        ] {
            assert_eq!(
                unwrap_volume_query_path(bad),
                None,
                "expected None for `{bad}`"
            );
        }
    }

    #[test]
    fn format_nt_object_name_handles_extended_and_rejects_unsafe() {
        assert_eq!(
            format_nt_object_name(r"\\?\C:\work\tex_a.dds"),
            r"\??\C:\work\tex_a.dds"
        );
        assert_eq!(
            format_nt_object_name("//?/C:/work/tex_a.dds"),
            r"\??\C:/work/tex_a.dds"
        );
        assert_eq!(
            format_nt_object_name(r"C:\work\duck_agg.csv"),
            r"\??\C:\work\duck_agg.csv"
        );
        for bad in [
            "",
            r"\\?\UNC\evil\share\file",
            "//?/unc/evil/share/file",
            r"\??\C:\work\file",
            r"\\?\C:\work\..\secret",
            r"\\server\share\file",
        ] {
            assert_eq!(
                format_nt_object_name(bad),
                FALLBACK_NT_VOLUME_NAME,
                "expected fallback NT name for `{bad}`"
            );
        }
    }

    #[test]
    fn integrated_batch19_path_guards_enforce_sandbox() {
        let _guard = lock_global_os_ext_for_test();
        let dir = make_temp_dir("path_guards");
        let target = dir.join("batch19.txt");
        fs::write(&target, b"entry793").expect("write target");

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("C:\\", &dir).expect("mount temp dir");
        let os_ext = default_os_ext();
        os_ext.attach_vfs(Arc::clone(&vfs));
        let _detach = DetachOsExtGuard;

        // 1. `cli_batch4_ext::hle_get_volume_path_name_w`
        let mut out = [0u16; 64];
        for (input, expected) in [
            (r"\\?\C:\batch19.txt", r"C:\"),
            ("//?/C:/batch19.txt", r"C:\"),
            (r"\\.\C:\batch19.txt", r"C:\"),
            ("//./d:/work/opt.wasm", r"D:\"),
        ] {
            out.fill(0);
            let w_in = to_wide_nul(input);
            let ok = unsafe {
                cli_batch4_ext::hle_get_volume_path_name_w(
                    w_in.as_ptr(),
                    out.as_mut_ptr(),
                    out.len() as u32,
                )
            };
            assert_eq!(ok, 1, "GetVolumePathNameW should accept `{input}`");
            assert_eq!(wide_to_string(&out), expected);
        }

        let bad_paths = [
            r"\\?\UNC\evil\share\batch19.txt",
            "//?/unc/evil/share/batch19.txt",
            r"\\.\UNC\evil\share\batch19.txt",
            r"\\.\C:\sub\..\batch19.txt",
            r"\??\C:\batch19.txt",
            r"\\?\C:\sub\..\batch19.txt",
            r"\\evil\share\batch19.txt",
        ];
        for bad in bad_paths {
            out.fill(0);
            let w_bad = to_wide_nul(bad);
            let ok = unsafe {
                cli_batch4_ext::hle_get_volume_path_name_w(
                    w_bad.as_ptr(),
                    out.as_mut_ptr(),
                    out.len() as u32,
                )
            };
            assert_eq!(ok, 0, "GetVolumePathNameW must reject `{bad}`");
            assert_eq!(
                os_ext.cli_batch4_ext.last_error_value(),
                ERROR_ACCESS_DENIED
            );
        }

        // 2. `godot_batch5::sh_create_item_from_parsing_name` accepts `//?/C:/...`
        //    and rejects `\??\...` and traversal paths.
        let mut item: *mut c_void = ptr::null_mut();
        let fwd_w = to_wide_nul("//?/C:/batch19.txt");
        let hr = unsafe {
            os_ext.godot_batch5.sh_create_item_from_parsing_name(
                fwd_w.as_ptr(),
                ptr::null_mut(),
                &godot_batch5::IID_ISHELL_ITEM,
                &mut item,
                &os_ext.shell,
            )
        };
        assert_eq!(
            hr, S_OK,
            "SHCreateItemFromParsingName should accept //?/C:/"
        );
        assert!(!item.is_null());
        unsafe {
            let vtbl = *(item as *const *const *const ());
            let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            assert_eq!(release(item), 0);
        }

        for bad in [
            r"\??\C:\batch19.txt",
            r"\\?\C:\sub\..\batch19.txt",
            r"\\?\UNC\evil\share\batch19.txt",
            "//?/unc/evil/share/batch19.txt",
        ] {
            item = ptr::null_mut();
            let w_bad = to_wide_nul(bad);
            let hr_bad = unsafe {
                os_ext.godot_batch5.sh_create_item_from_parsing_name(
                    w_bad.as_ptr(),
                    ptr::null_mut(),
                    &godot_batch5::IID_ISHELL_ITEM,
                    &mut item,
                    &os_ext.shell,
                )
            };
            assert_eq!(
                hr_bad, HRESULT_FILE_NOT_FOUND,
                "SHCreateItemFromParsingName must reject `{bad}`"
            );
            assert!(item.is_null());
        }

        // 3. `godot_batch5::sh_file_operation_w` rejects unsafe paths and deletes via `//?/C:/...`.
        for bad in [r"\??\C:\batch19.txt", r"C:\sub\..\batch19.txt"] {
            let bad_from = double_wide_nul(&[bad]);
            let mut op = godot_batch5::ShFileOpStructW {
                hwnd: ptr::null_mut(),
                w_func: godot_batch5::FO_DELETE,
                p_from: bad_from.as_ptr(),
                p_to: ptr::null(),
                f_flags: 0,
                f_any_operations_aborted: 0,
                h_name_mappings: ptr::null_mut(),
                lpsz_progress_title: ptr::null(),
            };
            assert_eq!(
                unsafe { os_ext.godot_batch5.sh_file_operation_w(&mut op) },
                ERROR_ACCESS_DENIED as i32,
                "SHFileOperationW must reject `{bad}`"
            );
        }
        let ok_from = double_wide_nul(&["//?/C:/batch19.txt"]);
        let mut op_del = godot_batch5::ShFileOpStructW {
            hwnd: ptr::null_mut(),
            w_func: godot_batch5::FO_DELETE,
            p_from: ok_from.as_ptr(),
            p_to: ptr::null(),
            f_flags: 0,
            f_any_operations_aborted: 0,
            h_name_mappings: ptr::null_mut(),
            lpsz_progress_title: ptr::null(),
        };
        assert_eq!(
            unsafe { os_ext.godot_batch5.sh_file_operation_w(&mut op_del) },
            0
        );
        assert!(!target.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
