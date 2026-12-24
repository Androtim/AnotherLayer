//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch18`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `ninja-build/ninja` `v1.13.2` (`ninja.exe`; Apache-2.0, C++ MSVC)
//! - `SQLite` `3.55.0` (`sqlite3.exe`, `sqldiff.exe`, `sqlite3_rsync.exe`;
//!   Public Domain, C MSVC)
//! - `zeux/meshoptimizer` `v1.3` (`gltfpack.exe`; MIT, C++ MSVC)
//! - `FiloSottile/age` `v1.4.0` (`age.exe`, companion key-generation CLI,
//!   `age-inspect.exe`, `age-plugin-pq.exe`; BSD-3-Clause, Go)
//! - `junegunn/fzf` `v0.76.0` (`fzf.exe`; MIT, Go)
//! - `gohugoio/hugo` `v0.173.0` (`hugo.exe`; Apache-2.0, Go)
//! - `Kitware/CMake` `v4.5.2` (`cmake.exe`, `ctest.exe`, companion packaging CLI;
//!   BSD-3-Clause, C++ MSVC, 14-15 DLLs, 369-376 imports)
//! - `KhronosGroup/glslang` `16.7.0` (`glslang.exe`; BSD-3-Clause / Apache-2.0,
//!   C++ MSVC, 12 DLLs, 242 imports)
//!
//! All verified suites achieved 100% static PE64 import coverage
//! (`unresolved=0`) on Linux, so no duplicate export names are added. During
//! the follow-up audit of Win32 path helpers used by these tools inside
//! `win64_os_ext`, we found four remaining sites that bypassed extended-length
//! UNC checks or inconsistently stripped DOS/NT prefixes:
//! - `godot_batch3::has_unsafe_path_escape` (`AddDllDirectory`) allowed
//!   `\\?\UNC\...`, `//?/UNC/...`, `\\?\\\...`, `//?///...`, empty `\\?\`,
//!   and `\??\UNC\...` because `after.starts_with("?/")` returned early.
//! - `godot_batch3::GodotBatch3State::move_file_ex_w` unwrapped prefixes
//!   without rejecting UNC, NT object paths `\??\`, or `..` traversal before
//!   resolving in `VfsRouter`.
//! - `godot_kernel32_batch6::has_traversal_or_unc` (`GetVolumeInformationW`,
//!   `GetLongPathNameW`, `SetFileAttributesW`, `parse_sandbox_drive_root`) had
//!   the same `"?/"` early-return bypass, and its `strip_dos_device_prefix`
//!   stripped `\??\`.
//! - `godot_kernel32_final::strip_dos_device_prefix` ignored `//?/` local paths
//!   while stripping `\??\`.
//! - `cli_batch14_ext::CliBatch14State::resolve_vfs_host_path` used
//!   `trim_start_matches(r"\\?\")` without checking `//?/`, `UNC`, `\??\`, or
//!   `..`.
//!
//! This module shares two allocation-free helpers built on top of
//! [`super::human_cpp_batch17::unwrap_extended_local_path`] so all four sites
//! enforce identical local-path acceptance and sandbox rejection rules.

use crate::resolver::ImportResolution;

/// Returns `true` when `raw` fails Win32 sandbox path validation (NUL byte,
/// empty `\\?\` / `//?/` suffix, extended `UNC` in any case, triple-slash UNC,
/// plain `\\server\share` / `//server/share`, NT object prefix `\??\`, or any
/// `..` traversal segment).
///
/// Empty and whitespace-only inputs return `false` so existing callers keep
/// their own `ERROR_INVALID_PARAMETER` / `ERROR_PATH_NOT_FOUND` error codes.
#[must_use]
pub(crate) fn is_unsafe_win32_path(raw: &str) -> bool {
    if raw.trim().is_empty() {
        return false;
    }
    super::human_cpp_batch17::unwrap_extended_local_path(raw).is_err()
}

/// Validates and unwraps a local Win32 extended-length path (`\\?\` or `//?/`)
/// while rejecting empty/NUL strings, UNC paths, NT object paths (`\??\`), and
/// `..` traversal segments.
#[must_use]
pub(crate) fn unwrap_local_path_or_none(raw: &str) -> Option<&str> {
    super::human_cpp_batch17::unwrap_extended_local_path(raw).ok()
}

/// Classifies any new Win64 OS exports added in batch 18.
///
/// Batch 18 unified Win32 extended-length and UNC path checks across existing
/// `win64_os_ext` modules without introducing duplicate export names.
pub fn classify_export(_module_name: &str, _sym_name: &str) -> Option<ImportResolution> {
    None
}

/// Resolves any new Win64 OS exports added in batch 18.
pub fn lookup_export(_module_name: &str, _sym_name: &str) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::VfsRouter;
    use crate::win64_os_ext::{
        default_os_ext, godot_kernel32_batch6, godot_kernel32_final, lock_global_os_ext_for_test,
    };
    use std::fs;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    const ERROR_ACCESS_DENIED: u32 = 5;

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("al_hcb18_{tag}_{}_{nanos}", std::process::id()));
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
    fn batch18_exports_no_duplicates() {
        assert!(classify_export("kernel32.dll", "CreateProcessA").is_none());
        assert!(lookup_export("kernel32.dll", "SetFileAttributesW").is_none());
        assert!(classify_export("kernel32.dll", "MoveFileExW").is_none());
        assert!(lookup_export("shell32.dll", "SHGetKnownFolderPath").is_none());
    }

    #[test]
    fn is_unsafe_win32_path_accepts_local_and_posix_and_preserves_empty() {
        for ok in [
            "",
            "   ",
            r"C:\work\build.ninja",
            r"\\?\C:\work\build.ninja",
            "//?/C:/work/build.ninja",
            r"\\?\/tmp/sphere.glb",
            "//?//tmp/sphere.glb",
            "subdir/file..name.db",
        ] {
            assert!(!is_unsafe_win32_path(ok), "expected safe path for `{ok}`");
        }
    }

    #[test]
    fn is_unsafe_win32_path_rejects_extended_unc_triple_slash_nt_and_traversal() {
        for bad in [
            "a\0b",
            r"\\?\",
            "//?/",
            r"\\?\UNC\server\share\file",
            r"\\?\unc\server\share\file",
            "//?/UNC/server/share/file",
            "//?/unc/server/share/file",
            r"\\?\\\server\share\file",
            "//?///server/share/file",
            r"\\server\share\file",
            "//server/share/file",
            r"\??\C:\Windows\System32",
            r"\??\UNC\server\share",
            r"\\?\C:\work\..\secret",
            "//?/C:/work/../secret",
            r"..\escape",
        ] {
            assert!(
                is_unsafe_win32_path(bad),
                "expected unsafe path for `{bad}`"
            );
            assert_eq!(
                unwrap_local_path_or_none(bad),
                None,
                "expected None for `{bad}`"
            );
        }
    }

    #[test]
    fn unwrap_local_path_or_none_handles_valid_and_invalid_paths() {
        assert_eq!(
            unwrap_local_path_or_none(r"\\?\C:\work\cmake_out.json"),
            Some(r"C:\work\cmake_out.json")
        );
        assert_eq!(
            unwrap_local_path_or_none("//?/C:/work/cmake_out.json"),
            Some("C:/work/cmake_out.json")
        );
        assert_eq!(unwrap_local_path_or_none(""), None);
        assert_eq!(unwrap_local_path_or_none("   "), None);
    }

    #[test]
    fn win32_resolvers_share_extended_prefix_and_unc_rejections() {
        let _guard = lock_global_os_ext_for_test();
        let dir = make_temp_dir("win32_paths");
        let src_path = dir.join("batch18_src.txt");
        let dst_path = dir.join("batch18_dst.txt");
        fs::write(&src_path, b"entry789").expect("write src");

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("C:\\", &dir).expect("mount temp dir");
        let os_ext = default_os_ext();
        os_ext.attach_vfs(Arc::clone(&vfs));
        let _detach = DetachOsExtGuard;

        let bad_paths = [
            r"\\?\UNC\evil\share\file.txt",
            "//?/unc/evil/share/file.txt",
            r"\\?\\\evil\share\file.txt",
            "//?///evil/share/file.txt",
            r"\??\C:\batch18_src.txt",
            r"\\?\C:\sub\..\batch18_src.txt",
        ];

        // 1. `godot_kernel32_batch6::has_traversal_or_unc` & `parse_sandbox_drive_root`
        assert!(!godot_kernel32_batch6::has_traversal_or_unc(
            r"\\?\C:\batch18_src.txt"
        ));
        assert!(!godot_kernel32_batch6::has_traversal_or_unc(
            "//?/C:/batch18_src.txt"
        ));
        assert_eq!(
            godot_kernel32_batch6::parse_sandbox_drive_root("//?/C:/", 1 << 2),
            Some(b'C')
        );
        for bad in bad_paths {
            assert!(
                godot_kernel32_batch6::has_traversal_or_unc(bad),
                "has_traversal_or_unc must reject `{bad}`"
            );
            assert_eq!(
                godot_kernel32_batch6::parse_sandbox_drive_root(bad, 1 << 2),
                None
            );
        }

        // 2. `godot_kernel32_final::strip_dos_device_prefix`
        assert_eq!(
            godot_kernel32_final::strip_dos_device_prefix(r"\\?\C:\a.txt"),
            r"C:\a.txt"
        );
        assert_eq!(
            godot_kernel32_final::strip_dos_device_prefix("//?/C:/a.txt"),
            "C:/a.txt"
        );
        assert_eq!(
            godot_kernel32_final::strip_dos_device_prefix(r"\??\C:\a.txt"),
            r"\??\C:\a.txt"
        );
        assert_eq!(
            godot_kernel32_final::strip_dos_device_prefix(r"\\?\UNC\srv\sh\a.txt"),
            r"\\?\UNC\srv\sh\a.txt"
        );

        // 3. `godot_kernel32_batch6::set_file_attributes_w`
        for ok in [r"\\?\C:\batch18_src.txt", "//?/C:/batch18_src.txt"] {
            let w = to_wide_nul(ok);
            assert_eq!(
                unsafe {
                    os_ext
                        .godot_kernel32_batch6
                        .set_file_attributes_w(w.as_ptr(), 0x80)
                },
                1,
                "SetFileAttributesW should accept `{ok}`"
            );
        }
        for bad in bad_paths {
            let w = to_wide_nul(bad);
            assert_eq!(
                unsafe {
                    os_ext
                        .godot_kernel32_batch6
                        .set_file_attributes_w(w.as_ptr(), 0x80)
                },
                0,
                "SetFileAttributesW must reject `{bad}`"
            );
            assert_eq!(
                godot_kernel32_batch6::thread_last_error(),
                ERROR_ACCESS_DENIED
            );
        }

        // 4. `godot_batch3::add_dll_directory`
        let ok_dir = to_wide_nul("//?/C:/");
        let cookie = unsafe { os_ext.godot_batch3.add_dll_directory(ok_dir.as_ptr()) };
        assert!(!cookie.is_null());
        assert_eq!(os_ext.godot_batch3.remove_dll_directory(cookie), 1);
        for bad in bad_paths {
            let w = to_wide_nul(bad);
            assert!(
                unsafe { os_ext.godot_batch3.add_dll_directory(w.as_ptr()) }.is_null(),
                "AddDllDirectory must reject `{bad}`"
            );
            assert_eq!(os_ext.godot_batch3.last_error(), ERROR_ACCESS_DENIED);
        }

        // 5. `godot_batch3::move_file_ex_w`
        let src_ok = to_wide_nul("//?/C:/batch18_src.txt");
        let dst_ok = to_wide_nul(r"\\?\C:\batch18_dst.txt");
        assert_eq!(
            unsafe {
                os_ext
                    .godot_batch3
                    .move_file_ex_w(src_ok.as_ptr(), dst_ok.as_ptr(), 0)
            },
            1
        );
        assert!(dst_path.exists() && !src_path.exists());
        for bad in bad_paths {
            let w_bad = to_wide_nul(bad);
            assert_eq!(
                unsafe {
                    os_ext
                        .godot_batch3
                        .move_file_ex_w(w_bad.as_ptr(), src_ok.as_ptr(), 0)
                },
                0,
                "MoveFileExW must reject source `{bad}`"
            );
            assert_eq!(os_ext.godot_batch3.last_error(), ERROR_ACCESS_DENIED);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
