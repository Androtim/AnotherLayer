//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch21`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `libjxl/libjxl` `v0.13.0` (`cjxl.exe`, `djxl.exe`, `jxlinfo.exe`,
//!   `butteraugli_main.exe`, `ssimulacra2.exe`; BSD-3-Clause, C++ static)
//! - `wren-lang/wren-cli` `0.4.0` (`wren_cli.exe`; MIT, C MSVC)
//! - `quickjs-ng/quickjs` `v0.19.0` (`qjs-windows-x86_64.exe`; MIT, C UCRT)
//! - `helm/helm` `v4.3.3` (`helm.exe`; Apache-2.0, Go)
//! - `kubernetes/kubectl` `v1.34.0` (`kubectl.exe`; Apache-2.0, Go)
//! - `itchyny/gojq` `v0.12.21` (`gojq.exe`; MIT, Go)
//! - `restic/restic` `v0.20.0` (`restic_0.20.0_windows_amd64.exe`; BSD-2-Clause, Go)
//! - `mvdan/sh` `v3.15.0` (`shfmt_v3.15.0_windows_amd64.exe`; BSD-3-Clause, Go)
//! - `wagoodman/dive` `v0.13.1` (`dive.exe`; MIT, Go)
//! - `nektos/act` `v0.2.99` (`act.exe`; MIT, Go)
//! - `FiloSottile/mkcert` `v1.4.4` (`mkcert-v1.4.4-windows-amd64.exe`; BSD-3-Clause, Go)
//!
//! All verified binaries resolved 100% of their static PE64 imports on Linux
//! (`unresolved=0`) with zero missing exports, so no duplicate symbol names are
//! added. During the follow-up audit of Win32/NT prefix and UNC handling inside
//! `win64_os_ext`, we tightened three remaining helpers:
//! - `cli_batch3_ext::hle_path_is_network_path_w` (`shlwapi.dll!PathIsNetworkPathW`)
//!   previously detected only plain backslash `\\server\share` UNC paths and
//!   missed forward-slash `//server/share`, extended-length `\\?\UNC\...`,
//!   `//?/UNC/...`, `\\.\UNC\...`, `//./UNC/...`, `\??\UNC\...`, and
//!   `\DosDevices\UNC\...` network paths.
//! - `uv_ext::strip_nt_or_dos_prefix` stripped only backslash `\??\`, `\\?\`,
//!   `\\.\`, and `\DosDevices\` prefixes (plus `unc\`), missing forward-slash
//!   `//?/`, `//./`, and `unc/` prefixes emitted by Go and cross-platform tools.
//! - `alacritty_ext::nt_path_to_win32` matched only case-sensitive `\??\`,
//!   `\DosDevices\`, and `\Device\NamedPipe\`, leaving `//?/`, `\\?\`, and
//!   mixed-case NT prefixes unnormalized.

use crate::resolver::ImportResolution;

fn strip_ascii_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len()
        && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
    {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Returns `true` when `raw` represents a UNC network path in any common Win32
/// or NT spelling (`\\srv\share`, `//srv/share`, `\\?\UNC\...`, `//?/UNC/...`,
/// `\\.\UNC\...`, `//./UNC/...`, `\??\UNC\...`, or `\DosDevices\UNC\...`).
///
/// Local drive/relative paths, extended-length local paths (`\\?\C:\...`,
/// `//?/C:/...`), device-namespace local paths (`\\.\pipe\...`, `//./C:/...`),
/// empty strings, and bare prefixes return `false`.
#[must_use]
pub(crate) fn is_network_unc_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    for prefix in [r"\\?\", "//?/", r"\\.\", "//./", r"\??\", r"\dosdevices\"] {
        if let Some(rest) = strip_ascii_prefix_ci(trimmed, prefix) {
            return strip_ascii_prefix_ci(rest, r"unc\").is_some()
                || strip_ascii_prefix_ci(rest, "unc/").is_some();
        }
    }
    trimmed.starts_with(r"\\") || trimmed.starts_with("//")
}

/// Strips a single leading NT or DOS extended-length/device prefix (`\??\`,
/// `\\?\`, `//?/`, `\\.\`, `//./`, or `\DosDevices\`, case-insensitive) plus an
/// optional following `UNC\` or `UNC/` segment so callers pass a clean path
/// into the sandboxed `VfsRouter`.
#[must_use]
pub(crate) fn strip_nt_or_dos_local_prefix(raw: &str) -> &str {
    for prefix in [r"\??\", r"\\?\", "//?/", r"\\.\", "//./", r"\dosdevices\"] {
        if let Some(rest) = strip_ascii_prefix_ci(raw, prefix) {
            return strip_ascii_prefix_ci(rest, r"unc\")
                .or_else(|| strip_ascii_prefix_ci(rest, "unc/"))
                .unwrap_or(rest);
        }
    }
    raw
}

/// Normalizes an NT object path or extended-length local prefix into a Win32
/// path string for `alacritty_ext` file/pipe helpers.
#[must_use]
pub(crate) fn normalize_nt_object_path(nt_path: &str) -> String {
    for prefix in [r"\??\", r"\dosdevices\", r"\\?\", "//?/"] {
        if let Some(rest) = strip_ascii_prefix_ci(nt_path, prefix) {
            return rest.to_owned();
        }
    }
    if let Some(rest) = strip_ascii_prefix_ci(nt_path, r"\device\namedpipe\") {
        return format!(r"\\.\pipe\{rest}");
    }
    nt_path.to_owned()
}

/// Classifies any new Win64 OS exports added in batch 21.
///
/// Batch 21 tightened existing Win32/NT path helpers without introducing
/// duplicate export names.
pub fn classify_export(_module_name: &str, _sym_name: &str) -> Option<ImportResolution> {
    None
}

/// Resolves any new Win64 OS exports added in batch 21.
pub fn lookup_export(_module_name: &str, _sym_name: &str) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::cli_batch3_ext::hle_path_is_network_path_w;

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn batch21_exports_no_duplicates() {
        assert!(classify_export("shlwapi.dll", "PathIsNetworkPathW").is_none());
        assert!(lookup_export("shlwapi.dll", "PathIsNetworkPathW").is_none());
        assert!(classify_export("ntdll.dll", "NtCreateFile").is_none());
        assert!(lookup_export("ntdll.dll", "NtCreateFile").is_none());
    }

    #[test]
    fn is_network_unc_path_covers_all_unc_spellings() {
        for unc in [
            r"\\server\share\file.jxl",
            "//server/share/file.jxl",
            r"\\?\UNC\server\share\file.jxl",
            "//?/unc/server/share/file.jxl",
            r"\\.\UNC\server\share\file.jxl",
            "//./Unc/server/share/file.jxl",
            r"\??\UNC\server\share\file.jxl",
            r"\DosDevices\UNC\server\share\file.jxl",
            r"\dosdevices\unc/server/share/file.jxl",
        ] {
            assert!(is_network_unc_path(unc), "expected UNC for `{unc}`");
        }
        for local in [
            "",
            "   ",
            r"C:\work\lossy.jxl",
            "C:/work/lossy.jxl",
            "relative/file.wren",
            r"\\?\C:\work\Chart.yaml",
            "//?/D:/work/Chart.yaml",
            r"\\.\pipe\anotherlayer",
            "//./C:/work/data.json",
            r"\??\C:\work\data.json",
            r"\DosDevices\C:\work\data.json",
            r"\\?\",
            "//?/",
        ] {
            assert!(!is_network_unc_path(local), "expected local for `{local}`");
        }
    }

    #[test]
    fn strip_nt_or_dos_local_prefix_handles_both_slashes_and_case() {
        assert_eq!(strip_nt_or_dos_local_prefix(r"\??\D:\a.jxl"), r"D:\a.jxl");
        assert_eq!(strip_nt_or_dos_local_prefix(r"\\?\D:\a.jxl"), r"D:\a.jxl");
        assert_eq!(strip_nt_or_dos_local_prefix("//?/D:/a.jxl"), "D:/a.jxl");
        assert_eq!(strip_nt_or_dos_local_prefix(r"\\.\D:\a.jxl"), r"D:\a.jxl");
        assert_eq!(strip_nt_or_dos_local_prefix("//./D:/a.jxl"), "D:/a.jxl");
        assert_eq!(
            strip_nt_or_dos_local_prefix(r"\DosDevices\C:\b.json"),
            r"C:\b.json"
        );
        assert_eq!(
            strip_nt_or_dos_local_prefix(r"\dosdevices\UNC\srv\sh\f"),
            r"srv\sh\f"
        );
        assert_eq!(strip_nt_or_dos_local_prefix("//?/unc/srv/sh/f"), "srv/sh/f");
        assert_eq!(
            strip_nt_or_dos_local_prefix(r"\\.\UNC\srv\sh\f"),
            r"srv\sh\f"
        );
        // Single-prefix rule: do not recursively peel nested prefixes.
        assert_eq!(
            strip_nt_or_dos_local_prefix(r"\\?\\\?\C:\nested"),
            r"\\?\C:\nested"
        );
        assert_eq!(strip_nt_or_dos_local_prefix("sub/file.js"), "sub/file.js");
    }

    #[test]
    fn normalize_nt_object_path_handles_case_and_forward_slashes() {
        assert_eq!(
            normalize_nt_object_path(r"\??\C:\work\hello.wren"),
            r"C:\work\hello.wren"
        );
        assert_eq!(
            normalize_nt_object_path(r"\dosdevices\D:\work\apps.json"),
            r"D:\work\apps.json"
        );
        assert_eq!(
            normalize_nt_object_path(r"\\?\D:\work\lossless.jxl"),
            r"D:\work\lossless.jxl"
        );
        assert_eq!(
            normalize_nt_object_path("//?/D:/work/lossless.jxl"),
            "D:/work/lossless.jxl"
        );
        assert_eq!(
            normalize_nt_object_path(r"\device\namedpipe\my_pipe"),
            r"\\.\pipe\my_pipe"
        );
        assert_eq!(
            normalize_nt_object_path(r"C:\plain\file.sh"),
            r"C:\plain\file.sh"
        );
    }

    #[test]
    fn integrated_path_is_network_path_w_handles_extended_and_fwd_unc() {
        for unc in [
            r"\\server\share\file",
            "//server/share/file",
            r"\\?\UNC\server\share\file",
            "//?/unc/server/share/file",
            r"\\.\UNC\server\share\file",
            r"\??\UNC\server\share\file",
        ] {
            let wide = to_wide_nul(unc);
            assert_eq!(
                unsafe { hle_path_is_network_path_w(wide.as_ptr()) },
                1,
                "PathIsNetworkPathW must return 1 for `{unc}`"
            );
        }
        for local in [
            r"C:\work\file.jxl",
            r"\\?\C:\work\file.jxl",
            "//?/D:/work/file.jxl",
            r"\\.\pipe\test",
        ] {
            let wide = to_wide_nul(local);
            assert_eq!(
                unsafe { hle_path_is_network_path_w(wide.as_ptr()) },
                0,
                "PathIsNetworkPathW must return 0 for `{local}`"
            );
        }
    }
}
