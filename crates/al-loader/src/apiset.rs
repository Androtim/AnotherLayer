//! Windows API-Set schema resolution for real PE64 binaries.
//!
//! Modern MSVC/Clang and Windows SDK binaries import virtual DLL names such as
//! `api-ms-win-core-processthreads-l1-1-0.dll` or `api-ms-win-crt-runtime-l1-1-0.dll`
//! instead of linking directly against `kernel32.dll` or `ucrtbase.dll`.
//! This module resolves those API-Set names cleanly to canonical host HLE modules.

use std::collections::BTreeMap;

/// Canonical resolution result for a DLL import or dynamic module lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiSetResolution {
    /// Original requested DLL name (trimmed).
    pub requested: String,
    /// Lowercased, `.dll`-normalized module name.
    pub normalized: String,
    /// Canonical host HLE module filename (e.g. `kernel32.dll`, `ucrtbase.dll`).
    pub canonical_module: String,
    /// Whether the input matched the `api-ms-win-*` or `ext-ms-win-*` namespace.
    pub is_api_set: bool,
    /// Trailing API-Set contract version suffix (e.g. `l1-1-0`), if present.
    pub version_tag: Option<String>,
}

/// Extensible Windows API-Set schema resolver.
///
/// Ships with the built-in Win10/Win11 contract prefix mappings and supports
/// optional exact-match overrides for specialized runtime environments.
#[derive(Debug, Clone, Default)]
pub struct ApiSetResolver {
    overrides: BTreeMap<String, String>,
}

impl ApiSetResolver {
    /// Creates a new API-Set resolver using the built-in Windows schema table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            overrides: BTreeMap::new(),
        }
    }

    /// Registers a custom normalized override (for example mapping a specific
    /// `api-ms-win-*` contract to a dedicated host DLL).
    pub fn insert_override(&mut self, api_set_name: impl AsRef<str>, host_dll: impl AsRef<str>) {
        let key = normalize_dll_name(api_set_name.as_ref());
        let val = normalize_dll_name(host_dll.as_ref());
        self.overrides.insert(key, val);
    }

    /// Resolves any DLL name, applying overrides first, then the built-in
    /// API-Set schema table, falling back to the normalized DLL name itself.
    #[must_use]
    pub fn resolve(&self, dll_name: &str) -> ApiSetResolution {
        let requested = dll_name.trim().to_string();
        let normalized = normalize_dll_name(&requested);
        let is_api_set = is_api_set_name(&normalized);
        let version_tag = extract_version_tag(&normalized);

        if let Some(custom_target) = self.overrides.get(&normalized).or_else(|| {
            if is_api_set {
                let req_stem = strip_api_set_patch_revision(&normalized)?;
                self.overrides
                    .iter()
                    .find(|(k, _)| {
                        strip_api_set_patch_revision(k).as_deref() == Some(req_stem.as_str())
                    })
                    .map(|(_, v)| v)
            } else {
                None
            }
        }) {
            return ApiSetResolution {
                requested,
                normalized,
                canonical_module: custom_target.clone(),
                is_api_set,
                version_tag,
            };
        }

        let canonical_module = if is_api_set {
            map_api_set_to_host(&normalized).to_string()
        } else {
            normalized.clone()
        };

        ApiSetResolution {
            requested,
            normalized,
            canonical_module,
            is_api_set,
            version_tag,
        }
    }
}

/// Returns `true` when `dll_name` belongs to a Windows API-Set virtual DLL namespace.
// Spec: Microsoft API Set Schema v6 (`api-` and `ext-` virtual DLL prefixes).
#[must_use]
pub fn is_api_set_name(dll_name: &str) -> bool {
    let trimmed = dll_name.trim().as_bytes();
    trimmed.get(..4).is_some_and(|prefix| {
        prefix.eq_ignore_ascii_case(b"api-") || prefix.eq_ignore_ascii_case(b"ext-")
    })
}

/// Resolves a DLL import name through the built-in Windows API-Set schema table.
///
/// Returns `Some(ApiSetResolution)` when `dll_name` is an `api-ms-win-*` or
/// `ext-ms-win-*` contract, or `None` for concrete non-API-Set DLL names.
#[must_use]
pub fn resolve_api_set(dll_name: &str) -> Option<ApiSetResolution> {
    if !is_api_set_name(dll_name) {
        return None;
    }
    Some(ApiSetResolver::new().resolve(dll_name))
}

/// Normalizes a DLL name to lowercase and guarantees a `.dll` suffix when non-empty.
///
/// Honors the Windows trailing-dot convention (`"MyLib."` suppresses implicit `.dll`
/// appending and normalizes to `"mylib"` rather than `"mylib..dll"`).
#[must_use]
pub fn normalize_dll_name(dll_name: &str) -> String {
    let trimmed = dll_name.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed.ends_with(".dll") {
        trimmed
    } else if let Some(no_dot) = trimmed.strip_suffix('.') {
        no_dot.to_owned()
    } else {
        format!("{trimmed}.dll")
    }
}

/// Canonicalizes a DLL name via API-Set resolution if applicable, or returns
/// its normalized concrete module name otherwise.
#[must_use]
pub fn canonical_module_name(dll_name: &str) -> String {
    ApiSetResolver::new().resolve(dll_name).canonical_module
}

fn extract_version_tag(normalized_dll: &str) -> Option<String> {
    let stem = normalized_dll
        .strip_suffix(".dll")
        .unwrap_or(normalized_dll);
    let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
    if parts.len() == 4
        && parts[2].starts_with('l')
        && !parts[2][1..].is_empty()
        && parts[2][1..].bytes().all(|b| b.is_ascii_digit())
        && !parts[1].is_empty()
        && parts[1].bytes().all(|b| b.is_ascii_digit())
        && !parts[0].is_empty()
        && parts[0].bytes().all(|b| b.is_ascii_digit())
    {
        return Some(format!("{}-{}-{}", parts[2], parts[1], parts[0]));
    }
    None
}

/// Strips the trailing `-<patch>` revision and `.dll` suffix per API Set v6 lookup rules.
fn strip_api_set_patch_revision(normalized_dll: &str) -> Option<String> {
    let stem = normalized_dll
        .strip_suffix(".dll")
        .unwrap_or(normalized_dll);
    let (prefix, last) = stem.rsplit_once('-')?;
    if !last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()) {
        Some(prefix.to_string())
    } else {
        None
    }
}

/// Ordered prefix rules from most-specific to most-general.
const APISET_PREFIX_TABLE: &[(&str, &str)] = &[
    // Universal C Runtime contracts
    ("api-ms-win-crt-", "ucrtbase.dll"),
    // Specific core contracts routed outside kernel32
    ("api-ms-win-core-apiquery-", "ntdll.dll"),
    ("api-ms-win-core-rtl", "ntdll.dll"),
    ("api-ms-win-core-com-", "combase.dll"),
    ("api-ms-win-core-winrt-", "combase.dll"),
    ("api-ms-win-core-registry-", "advapi32.dll"),
    ("api-ms-win-core-perfcounters-", "advapi32.dll"),
    ("api-ms-win-core-version", "version.dll"),
    ("api-ms-win-core-winsock-", "ws2_32.dll"),
    ("api-ms-win-core-ws2-", "ws2_32.dll"),
    ("api-ms-win-core-bcrypt-", "bcrypt.dll"),
    ("api-ms-win-core-kernel32-legacy-", "kernel32.dll"),
    ("api-ms-win-core-kernel32-private-", "kernel32.dll"),
    ("api-ms-win-core-", "kernel32.dll"),
    // Security, eventing, service control
    ("api-ms-win-security-cryptoapi-", "advapi32.dll"),
    ("api-ms-win-security-", "advapi32.dll"),
    ("api-ms-win-eventing-", "advapi32.dll"),
    ("api-ms-win-service-", "advapi32.dll"),
    // Networking, UI, multimedia, shell
    ("api-ms-win-networking-", "ws2_32.dll"),
    ("api-ms-win-ntuser-", "user32.dll"),
    ("api-ms-win-gdi-", "gdi32.dll"),
    ("api-ms-win-mm-", "winmm.dll"),
    ("api-ms-win-shcore-", "shcore.dll"),
    ("api-ms-win-shell-", "shell32.dll"),
    // Extension API-Set contracts
    ("ext-ms-win-rtcore-ntuser-", "user32.dll"),
    ("ext-ms-win-ntuser-", "user32.dll"),
    ("ext-ms-win-rtcore-gdi-", "gdi32.dll"),
    ("ext-ms-win-gdi-", "gdi32.dll"),
    ("ext-ms-win-com-", "combase.dll"),
    ("ext-ms-win-networking-", "ws2_32.dll"),
    ("ext-ms-win-ws2-", "ws2_32.dll"),
    ("ext-ms-win-advapi32-", "advapi32.dll"),
    ("ext-ms-win-bcrypt-", "bcrypt.dll"),
    ("ext-ms-win-ntdll-", "ntdll.dll"),
    ("ext-ms-win-mm-", "winmm.dll"),
    ("ext-ms-win-shell-", "shell32.dll"),
    ("ext-ms-win-kernel32-", "kernel32.dll"),
];

fn map_api_set_to_host(normalized: &str) -> &'static str {
    for &(prefix, canonical) in APISET_PREFIX_TABLE {
        if normalized.starts_with(prefix) {
            return canonical;
        }
    }
    if normalized.starts_with("ext-ms-win-") {
        // Remaining Win extension contracts default to kernel32 or user32 based on domain.
        if normalized.contains("ui-") || normalized.contains("window") {
            return "user32.dll";
        }
    }
    "kernel32.dll"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_core_and_crt_and_extension_apisets() {
        let kernel = resolve_api_set("api-ms-win-core-processthreads-l1-1-0.dll")
            .expect("core processthreads should resolve");
        assert_eq!(kernel.canonical_module, "kernel32.dll");
        assert!(kernel.is_api_set);
        assert_eq!(kernel.version_tag.as_deref(), Some("l1-1-0"));

        let crt = resolve_api_set("API-MS-WIN-CRT-RUNTIME-L1-1-0.DLL")
            .expect("crt runtime should resolve case-insensitively");
        assert_eq!(crt.canonical_module, "ucrtbase.dll");
        assert_eq!(crt.version_tag.as_deref(), Some("l1-1-0"));

        let user = resolve_api_set("ext-ms-win-ntuser-window-l1-1-0.dll")
            .expect("ntuser extension should resolve");
        assert_eq!(user.canonical_module, "user32.dll");

        let advapi = resolve_api_set("api-ms-win-security-base-l1-2-0.dll")
            .expect("security base should resolve");
        assert_eq!(advapi.canonical_module, "advapi32.dll");

        let ws2 = resolve_api_set("api-ms-win-networking-wcmapi-l1-1-0.dll")
            .expect("networking should resolve");
        assert_eq!(ws2.canonical_module, "ws2_32.dll");

        let bcrypt = resolve_api_set("api-ms-win-core-bcrypt-l1-1-0.dll")
            .expect("core bcrypt should resolve");
        assert_eq!(bcrypt.canonical_module, "bcrypt.dll");

        let combase =
            resolve_api_set("api-ms-win-core-com-l1-1-1.dll").expect("core com should resolve");
        assert_eq!(combase.canonical_module, "combase.dll");

        let ntdll = resolve_api_set("api-ms-win-core-apiquery-l1-1-0.dll")
            .expect("apiquery should resolve to ntdll");
        assert_eq!(ntdll.canonical_module, "ntdll.dll");
    }

    #[test]
    fn leaves_concrete_dlls_unchanged_and_supports_overrides() {
        assert!(resolve_api_set("kernel32.dll").is_none());
        assert_eq!(canonical_module_name("  D3D12  "), "d3d12.dll");

        let mut resolver = ApiSetResolver::new();
        resolver.insert_override("api-ms-win-core-localization-l1-2-0.dll", "kernelbase.dll");
        let res = resolver.resolve("API-MS-WIN-CORE-LOCALIZATION-L1-2-0.DLL");
        assert_eq!(res.canonical_module, "kernelbase.dll");
        assert!(res.is_api_set);

        // Patch-revision-insensitive override matching per API Set v6 schema
        let res_patch = resolver.resolve("api-ms-win-core-localization-l1-2-1.dll");
        assert_eq!(res_patch.canonical_module, "kernelbase.dll");

        // Broad `api-`/`ext-` namespaces, `shcore.dll` routing, and strict version-tag digits
        assert!(is_api_set_name("api-ms-onecoreuap-test-l1-1-0.dll"));
        assert!(is_api_set_name("ext-ms-onecore-test-l1-1-0.dll"));
        assert_eq!(
            canonical_module_name("api-ms-win-shcore-scaling-l1-1-1.dll"),
            "shcore.dll"
        );
        let bad_ver = resolve_api_set("api-ms-win-core-test-l--0.dll").unwrap();
        assert_eq!(bad_ver.version_tag, None);
    }
}
