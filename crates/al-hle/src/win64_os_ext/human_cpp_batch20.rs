//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch20`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `ziglang/zig` `0.17.1` (`zig.exe`; MIT, Zig compiler)
//! - `RenderDoc` `v1.47` (`renderdoccmd.exe`, `renderdoc.dll`, and bundled
//!   `glslangValidator.exe`, `spirv-as.exe`, `spirv-dis.exe`, `spirv-cross.exe`;
//!   MIT / Apache-2.0 / BSD-3-Clause, C++ MSVC)
//! - `wolfpld/tracy` `v0.15.1` (`tracy-import-chrome.exe`, `tracy-csvexport.exe`,
//!   `tracy-update.exe`, `tracy-merge.exe`; BSD-3-Clause, C++ MSVC)
//! - `microsoft/DirectXMesh` `dec2026` (`meshconvert.exe`; MIT, C++ MSVC)
//! - `floooh/sokol-tools-bin` (`sokol-shdc.exe`; Zlib, C++)
//! - `go-task/task` `v3.55.0` (`task.exe`; MIT, Go)
//! - `gitleaks/gitleaks` `v8.30.1` (`gitleaks.exe`; MIT, Go)
//! - `cli/cli` `v2.108.0` (`gh.exe`; MIT, Go)
//!
//! All verified CLI binaries resolved 100% of their Win64 imports on Linux
//! (`unresolved=0`) with zero missing exports, so no duplicate symbol names are
//! added. During live testing and the follow-up path audit inside
//! `win64_os_ext`, we tightened three Win32/NT path helpers:
//! - `cli_batch10_ext::hle_rtl_dos_path_name_to_nt_path_name_u_with_status`
//!   (`RtlDosPathNameToNtPathName_U_WithStatus`) previously converted `\??\...`,
//!   `\\?\UNC\...`, `//?/UNC/...`, `\\.\UNC\...`, plain UNC paths, and `..`
//!   traversal segments straight into `\??\...` NT object paths without sandbox
//!   validation.
//! - `godot_kernel32_batch6::build_short_path` (`GetShortPathNameW`) stripped
//!   only `\\?\`, leaving forward-slash `//?/` extended-length prefixes unsplit.
//! - `godot_batch3::format_final_path_for_win32` stripped only `\\?\` and
//!   `\??\`, leaving `//?/` extended-length prefixes attached.
//!
//! This module shares two small helpers built directly on top of
//! [`super::human_cpp_batch19::unwrap_volume_query_path`] so all three sites
//! apply consistent local-path acceptance and sandbox rejection rules.

use crate::resolver::ImportResolution;

/// Validates and converts a DOS or POSIX local path into an NT `\??\...` path
/// string for `RtlDosPathNameToNtPathName_U_WithStatus`.
///
/// Accepts local drive/relative paths, `\\?\` / `//?/` extended-length local
/// paths, and `\\.\` / `//./` device-namespace local paths. Rejects empty,
/// whitespace, NUL-containing, UNC (plain or extended), `\??\`, and `..`
/// traversal paths by returning `None`.
#[must_use]
pub(crate) fn dos_to_nt_local_path(raw: &str, guest_cwd: Option<&str>) -> Option<String> {
    let body = super::human_cpp_batch19::unwrap_volume_query_path(raw)?;
    let normalized = body.replace('/', "\\");
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Some(format!(r"\??\{normalized}"));
    }
    if let Some(cwd) = guest_cwd {
        let full = super::ucrt_cli_ext::normalize_win_or_posix_fullpath(cwd, &normalized);
        let safe_full = super::human_cpp_batch19::unwrap_volume_query_path(&full)?;
        return Some(format!(r"\??\{}", safe_full.replace('/', "\\")));
    }
    let trimmed = normalized.trim_start_matches('\\');
    if trimmed.is_empty() {
        return Some(r"\??\C:\".to_owned());
    }
    Some(format!(r"\??\C:\{trimmed}"))
}

/// Splits an extended-length local path prefix (`\\?\` or `//?/`) from the
/// remaining path body for `GetShortPathNameW` 8.3 alias generation.
#[must_use]
pub(crate) fn split_extended_prefix(norm_long: &str) -> (&str, &str) {
    if let Some(rest) = norm_long.strip_prefix(r"\\?\") {
        (r"\\?\", rest)
    } else if let Some(rest) = norm_long.strip_prefix("//?/") {
        ("//?/", rest)
    } else {
        ("", norm_long)
    }
}

/// Strips a single leading extended-length (`\\?\` or `//?/`) or NT (`\??\`)
/// prefix from a host path string before Win32 final-path formatting.
#[must_use]
pub(crate) fn strip_final_path_prefix(raw: &str) -> &str {
    raw.strip_prefix(r"\\?\")
        .or_else(|| raw.strip_prefix("//?/"))
        .or_else(|| raw.strip_prefix(r"\??\"))
        .unwrap_or(raw)
}

/// Classifies any new Win64 OS exports added in batch 20.
///
/// Batch 20 tightened existing Win32/NT path helpers without introducing
/// duplicate export names.
pub fn classify_export(_module_name: &str, _sym_name: &str) -> Option<ImportResolution> {
    None
}

/// Resolves any new Win64 OS exports added in batch 20.
pub fn lookup_export(_module_name: &str, _sym_name: &str) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::cli_batch10_ext::{
        hle_rtl_dos_path_name_to_nt_path_name_u_with_status, hle_rtl_free_unicode_string,
        RtlRelativeNameU,
    };
    use crate::win64_os_ext::uv_ext::UnicodeString;
    use crate::win64_os_ext::{default_os_ext, godot_kernel32_batch6, lock_global_os_ext_for_test};
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::ptr;

    const NTSTATUS_SUCCESS: i32 = 0;
    const STATUS_OBJECT_NAME_INVALID: i32 = 0xC000_0033u32 as i32;

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn batch20_exports_no_duplicates() {
        assert!(classify_export("ntdll.dll", "RtlDosPathNameToNtPathName_U_WithStatus").is_none());
        assert!(lookup_export("ntdll.dll", "RtlDosPathNameToNtPathName_U_WithStatus").is_none());
        assert!(classify_export("kernel32.dll", "GetShortPathNameW").is_none());
        assert!(lookup_export("kernel32.dll", "GetShortPathNameW").is_none());
        assert!(classify_export("kernel32.dll", "GetFinalPathNameByHandleW").is_none());
    }

    #[test]
    fn dos_to_nt_local_path_accepts_valid_local_and_extended_paths() {
        assert_eq!(
            dos_to_nt_local_path("C:/work/hello.zig", None).as_deref(),
            Some(r"\??\C:\work\hello.zig")
        );
        assert_eq!(
            dos_to_nt_local_path(r"\\?\C:\work\Taskfile.yml", None).as_deref(),
            Some(r"\??\C:\work\Taskfile.yml")
        );
        assert_eq!(
            dos_to_nt_local_path("//?/D:/work/trace.tracy", None).as_deref(),
            Some(r"\??\D:\work\trace.tracy")
        );
        assert_eq!(
            dos_to_nt_local_path("//./E:/shaders/quad.glsl", None).as_deref(),
            Some(r"\??\E:\shaders\quad.glsl")
        );
        assert_eq!(
            dos_to_nt_local_path("sub/simple.spv", Some(r"D:\batch20")).as_deref(),
            Some(r"\??\D:\batch20\sub\simple.spv")
        );
        assert_eq!(
            dos_to_nt_local_path("sub/file.obj", None).as_deref(),
            Some(r"\??\C:\sub\file.obj")
        );
    }

    #[test]
    fn dos_to_nt_local_path_rejects_unc_nt_empty_and_traversal() {
        for bad in [
            "",
            "   ",
            "a\0b",
            r"\\?\",
            "//?/",
            r"\\.\",
            "//./",
            r"\??\C:\Windows\System32",
            r"\??\UNC\server\share\file",
            r"\\?\UNC\server\share\file",
            "//?/unc/server/share/file",
            r"\\.\UNC\server\share\file",
            "//./unc/server/share/file",
            r"\\server\share\file",
            "//server/share/file",
            r"\\?\C:\work\..\secret",
            "//?/C:/work/../secret",
            r"..\escape",
            r"C:\work\..\escape",
        ] {
            assert_eq!(
                dos_to_nt_local_path(bad, Some(r"C:\work")),
                None,
                "expected None for `{bad}`"
            );
        }
    }

    #[test]
    fn split_and_strip_extended_prefixes_handle_both_slashes() {
        assert_eq!(
            split_extended_prefix(r"\\?\C:\Long Folder Name\file.zig"),
            (r"\\?\", r"C:\Long Folder Name\file.zig")
        );
        assert_eq!(
            split_extended_prefix("//?/C:/Long Folder Name/file.zig"),
            ("//?/", "C:/Long Folder Name/file.zig")
        );
        assert_eq!(
            split_extended_prefix(r"C:\Normal\file.zig"),
            ("", r"C:\Normal\file.zig")
        );

        assert_eq!(
            strip_final_path_prefix(r"\\?\C:\work\quad.sdkmesh"),
            r"C:\work\quad.sdkmesh"
        );
        assert_eq!(
            strip_final_path_prefix("//?/C:/work/quad.sdkmesh"),
            "C:/work/quad.sdkmesh"
        );
        assert_eq!(
            strip_final_path_prefix(r"\??\C:\work\quad.sdkmesh"),
            r"C:\work\quad.sdkmesh"
        );
        assert_eq!(
            strip_final_path_prefix(r"\\?\\\?\C:\nested"),
            r"\\?\C:\nested"
        );

        let mut used = BTreeMap::new();
        let short_fwd = godot_kernel32_batch6::build_short_path(
            "//?/C:\\My Long Folder\\hello world.zig",
            &mut used,
        );
        assert!(short_fwd.starts_with(r"//?/C:\MYLONG~1\HELLOW~1.ZIG"));
    }

    #[test]
    fn integrated_rtl_dos_path_name_to_nt_rejects_unsafe_and_accepts_fwd_extended() {
        let _guard = lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch10_ext.reset();

        // Forward-slash extended-length local path (as emitted by Go tools).
        let ok_in = to_wide_nul("//?/D:/batch20/Taskfile.yml");
        let mut nt_us = UnicodeString {
            length: 0,
            maximum_length: 0,
            buffer: ptr::null_mut(),
        };
        let mut file_part: *mut u16 = ptr::null_mut();
        let mut rel_name = RtlRelativeNameU {
            relative_name: nt_us,
            containing_directory: ptr::null_mut(),
            cur_dir_ref: ptr::null_mut(),
        };
        let st_ok = unsafe {
            hle_rtl_dos_path_name_to_nt_path_name_u_with_status(
                ok_in.as_ptr(),
                &raw mut nt_us,
                &raw mut file_part,
                &raw mut rel_name,
            )
        };
        assert_eq!(st_ok, NTSTATUS_SUCCESS);
        assert_eq!(
            unsafe { super::super::uv_ext::read_unicode_string(&raw const nt_us) }.as_deref(),
            Some(r"\??\D:\batch20\Taskfile.yml")
        );
        unsafe { hle_rtl_free_unicode_string(&raw mut nt_us) };
        assert_eq!(os.cli_batch10_ext.live_rtl_alloc_count(), 0);

        for bad in [
            r"\??\C:\Windows\System32",
            r"\\?\UNC\evil\share\secret",
            "//?/unc/evil/share/secret",
            r"\\.\UNC\evil\share\secret",
            r"\\evil\share\secret",
            r"C:\work\..\secret",
        ] {
            let bad_in = to_wide_nul(bad);
            let mut out_us = UnicodeString {
                length: 0,
                maximum_length: 0,
                buffer: ptr::null_mut(),
            };
            let mut out_part: *mut u16 = ptr::null_mut();
            let mut out_rel = RtlRelativeNameU {
                relative_name: out_us,
                containing_directory: 1usize as *mut c_void,
                cur_dir_ref: 1usize as *mut c_void,
            };
            let st_bad = unsafe {
                hle_rtl_dos_path_name_to_nt_path_name_u_with_status(
                    bad_in.as_ptr(),
                    &raw mut out_us,
                    &raw mut out_part,
                    &raw mut out_rel,
                )
            };
            assert_eq!(
                st_bad, STATUS_OBJECT_NAME_INVALID,
                "RtlDosPathNameToNtPathName_U_WithStatus must reject `{bad}`"
            );
            assert!(out_us.buffer.is_null());
        }
        assert_eq!(os.cli_batch10_ext.live_rtl_alloc_count(), 0);
        os.cli_batch10_ext.reset();
    }
}
