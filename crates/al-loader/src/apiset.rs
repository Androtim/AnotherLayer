//! Windows API-Set schema resolution for real PE64 binaries.
//!
//! Modern MSVC/Clang and Windows SDK binaries import virtual DLL names such as
//! `api-ms-win-core-processthreads-l1-1-0.dll` or `api-ms-win-crt-runtime-l1-1-0.dll`
//! instead of linking directly against `kernel32.dll` or `ucrtbase.dll`.
//! This module resolves those API-Set names cleanly to canonical host HLE modules.

use crate::read_u32;
use al_core::AlError;
use std::collections::{BTreeMap, BTreeSet};

/// Maximum override hops followed by [`ApiSetResolver::resolve`] before stopping
/// to guard against cyclic or deeply nested overrides.
pub const MAX_APISET_OVERRIDE_HOPS: usize = 8;

/// Windows 10/11 binary API-Set schema namespace version (`API_SET_NAMESPACE.Version == 6`).
pub const API_SET_SCHEMA_VERSION_V6: u32 = 6;
/// Byte size of the binary `API_SET_NAMESPACE` v6 header (28 bytes).
pub const API_SET_V6_HEADER_SIZE: usize = 28;
/// Byte size of one `API_SET_NAMESPACE_ENTRY` v6 record (24 bytes).
pub const API_SET_V6_ENTRY_SIZE: usize = 24;
/// Byte size of one `API_SET_VALUE_ENTRY` v6 record (20 bytes).
pub const API_SET_V6_VALUE_SIZE: usize = 20;
/// Safety cap on namespace entries accepted from a binary API-Set v6 schema.
pub const MAX_APISET_V6_ENTRIES: usize = 8192;
/// Safety cap on value entries accepted per API-Set v6 namespace entry.
pub const MAX_APISET_V6_VALUES_PER_ENTRY: usize = 64;
/// Safety cap on total value entries accepted across an entire binary API-Set v6 schema.
pub const MAX_APISET_V6_TOTAL_VALUES: usize = 16_384;
/// Safety cap on byte length of any UTF-16LE contract or host name inside an API-Set v6 schema.
pub const MAX_APISET_V6_NAME_BYTES: usize = 512;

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

    /// Resolves any DLL name, applying overrides first (with cycle-safe chaining up to
    /// [`MAX_APISET_OVERRIDE_HOPS`]), then the built-in API-Set schema table, falling back
    /// to the normalized DLL name itself.
    #[must_use]
    pub fn resolve(&self, dll_name: &str) -> ApiSetResolution {
        let requested = dll_name.trim().to_string();
        let normalized = normalize_dll_name(&requested);
        let is_api_set = is_api_set_name(&normalized);
        let version_tag = extract_version_tag(&normalized);

        if let Some(custom_target) = self.resolve_override_chain(&normalized) {
            let canonical_module = if is_api_set_name(&custom_target) {
                map_api_set_to_host(&custom_target).to_string()
            } else {
                custom_target
            };
            return ApiSetResolution {
                requested,
                normalized,
                canonical_module,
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

    fn lookup_single_override(&self, key: &str) -> Option<&str> {
        if let Some(exact) = self.overrides.get(key) {
            return Some(exact.as_str());
        }
        if is_api_set_name(key) {
            let req_stem = strip_api_set_patch_revision(key)?;
            return self
                .overrides
                .iter()
                .find(|(k, _)| {
                    strip_api_set_patch_revision(k).as_deref() == Some(req_stem.as_str())
                })
                .map(|(_, v)| v.as_str());
        }
        None
    }

    fn resolve_override_chain(&self, start_normalized: &str) -> Option<String> {
        let mut current = self.lookup_single_override(start_normalized)?.to_owned();
        let mut visited = BTreeSet::new();
        visited.insert(start_normalized.to_owned());

        for _ in 0..MAX_APISET_OVERRIDE_HOPS {
            if !visited.insert(current.clone()) {
                // Cycle detected: break cleanly and fall back to built-in schema mapping.
                return None;
            }
            match self.lookup_single_override(&current) {
                Some(next) => current = next.to_owned(),
                None => return Some(current),
            }
        }

        // Depth limit reached without settling on a terminal host module.
        None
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
        && !parts[3].is_empty()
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

/// Single host-redirection target (`API_SET_VALUE_ENTRY`) inside a binary API-Set v6 schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiSetV6Value {
    pub flags: u32,
    /// Optional importing module name for host-specific overrides (empty for default target).
    pub alias_name: String,
    /// Resolved host DLL filename (e.g. `kernelbase.dll`).
    pub host_dll: String,
}

/// Single virtual contract entry (`API_SET_NAMESPACE_ENTRY`) inside a binary API-Set v6 schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiSetV6Entry {
    pub flags: u32,
    /// Full UTF-16LE decoded API-Set contract name (typically without `.dll`).
    pub name: String,
    /// Prefix length (in UTF-16LE bytes) used for Windows API-Set v6 hash lookup.
    pub hashed_length: u32,
    /// Host redirection entries (`values[0]` is normally the default target).
    pub values: Vec<ApiSetV6Value>,
}

/// Parsed binary Windows 10/11 API-Set v6 schema (`API_SET_NAMESPACE`, `.apiset` section).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiSetV6Schema {
    pub version: u32,
    pub size: u32,
    pub flags: u32,
    pub hash_factor: u32,
    pub entries: Vec<ApiSetV6Entry>,
}

impl ApiSetV6Schema {
    /// Resolves `dll_name` against this parsed binary API-Set v6 schema, optionally applying
    /// per-host overrides when `importing_module` matches an entry's `alias_name`.
    #[must_use]
    pub fn resolve(&self, dll_name: &str, importing_module: Option<&str>) -> Option<String> {
        let normalized = normalize_dll_name(dll_name);
        if !is_api_set_name(&normalized) {
            return None;
        }
        let stem = normalized.strip_suffix(".dll").unwrap_or(&normalized);
        let req_prefix = strip_api_set_patch_revision(&normalized);
        let host_norm = importing_module.map(normalize_dll_name);

        let entry = self.entries.iter().find(|e| {
            let e_norm = normalize_dll_name(&e.name);
            let e_stem = e_norm.strip_suffix(".dll").unwrap_or(&e_norm);
            if e_stem == stem {
                return true;
            }
            if let Some(ref req) = req_prefix {
                if strip_api_set_patch_revision(&e_norm).as_deref() == Some(req.as_str()) {
                    return true;
                }
            }
            false
        })?;

        if let Some(ref importer) = host_norm {
            if let Some(host_match) = entry.values.iter().find(|v| {
                !v.alias_name.is_empty()
                    && !v.host_dll.is_empty()
                    && normalize_dll_name(&v.alias_name) == *importer
            }) {
                return Some(normalize_dll_name(&host_match.host_dll));
            }
        }

        entry
            .values
            .iter()
            .find(|v| v.alias_name.is_empty() && !v.host_dll.is_empty())
            .or_else(|| entry.values.iter().find(|v| !v.host_dll.is_empty()))
            .map(|v| normalize_dll_name(&v.host_dll))
    }

    /// Converts all default mappings in this binary schema into an [`ApiSetResolver`].
    #[must_use]
    pub fn into_resolver(&self) -> ApiSetResolver {
        let mut resolver = ApiSetResolver::new();
        for entry in &self.entries {
            if let Some(default_val) = entry
                .values
                .iter()
                .find(|v| v.alias_name.is_empty() && !v.host_dll.is_empty())
            {
                resolver.insert_override(&entry.name, &default_val.host_dll);
            }
        }
        resolver
    }
}

/// Parses a binary Windows 10/11 API-Set v6 `.apiset` schema (`API_SET_NAMESPACE` v6)
/// with strict bounds, alignment, UTF-16LE, and allocation safety checks.
pub fn parse_apiset_v6_schema(bytes: &[u8]) -> Result<ApiSetV6Schema, AlError> {
    if bytes.len() < API_SET_V6_HEADER_SIZE {
        return Err(AlError::parse(
            "pe64::apiset",
            format!(
                "API-Set v6 buffer smaller than {API_SET_V6_HEADER_SIZE}-byte API_SET_NAMESPACE header"
            ),
        ));
    }

    let version = read_u32(bytes, 0)?;
    if version != API_SET_SCHEMA_VERSION_V6 {
        return Err(AlError::parse(
            "pe64::apiset",
            format!(
                "unsupported API-Set schema version {version} (expected {API_SET_SCHEMA_VERSION_V6})"
            ),
        ));
    }

    let size = read_u32(bytes, 4)?;
    let flags = read_u32(bytes, 8)?;
    let count = read_u32(bytes, 12)? as usize;
    let entry_offset = read_u32(bytes, 16)? as usize;
    let hash_offset = read_u32(bytes, 20)? as usize;
    let hash_factor = read_u32(bytes, 24)?;

    let schema_size = size as usize;
    if schema_size < API_SET_V6_HEADER_SIZE || schema_size > bytes.len() {
        return Err(AlError::parse(
            "pe64::apiset",
            format!(
                "API-Set v6 declared size {schema_size} invalid for {}-byte buffer",
                bytes.len()
            ),
        ));
    }
    let schema = &bytes[..schema_size];

    if count > MAX_APISET_V6_ENTRIES {
        return Err(AlError::parse(
            "pe64::apiset",
            format!("API-Set v6 entry count {count} exceeds cap ({MAX_APISET_V6_ENTRIES})"),
        ));
    }

    if count > 0 && entry_offset < API_SET_V6_HEADER_SIZE {
        return Err(AlError::parse(
            "pe64::apiset",
            "API-Set v6 entry table overlaps header",
        ));
    }
    let entry_table_bytes = count
        .checked_mul(API_SET_V6_ENTRY_SIZE)
        .ok_or_else(|| AlError::parse("pe64::apiset", "API-Set v6 entry table size overflow"))?;
    let entry_table_end = entry_offset
        .checked_add(entry_table_bytes)
        .ok_or_else(|| AlError::parse("pe64::apiset", "API-Set v6 entry table offset overflow"))?;
    if entry_table_end > schema.len() {
        return Err(AlError::parse(
            "pe64::apiset",
            "API-Set v6 entry table extends past schema bounds",
        ));
    }

    // Validate optional hash table bounds when hash_offset is non-zero.
    if hash_offset != 0 {
        if count > 0 && hash_offset < API_SET_V6_HEADER_SIZE {
            return Err(AlError::parse(
                "pe64::apiset",
                "API-Set v6 hash table overlaps header",
            ));
        }
        let hash_bytes = count
            .checked_mul(8)
            .ok_or_else(|| AlError::parse("pe64::apiset", "API-Set v6 hash table size overflow"))?;
        let hash_end = hash_offset.checked_add(hash_bytes).ok_or_else(|| {
            AlError::parse("pe64::apiset", "API-Set v6 hash table offset overflow")
        })?;
        if hash_end > schema.len() {
            return Err(AlError::parse(
                "pe64::apiset",
                "API-Set v6 hash table extends past schema bounds",
            ));
        }
    }

    let mut entries = Vec::new();
    entries.try_reserve_exact(count).map_err(|_| {
        AlError::parse(
            "pe64::apiset",
            format!("failed to reserve {count} API-Set v6 entries"),
        )
    })?;
    let mut total_values = 0usize;

    for idx in 0..count {
        let off = entry_offset + idx * API_SET_V6_ENTRY_SIZE;
        let entry_flags = read_u32(schema, off)?;
        let name_offset = read_u32(schema, off + 4)? as usize;
        let name_length = read_u32(schema, off + 8)? as usize;
        let hashed_length = read_u32(schema, off + 12)?;
        let value_offset = read_u32(schema, off + 16)? as usize;
        let value_count = read_u32(schema, off + 20)? as usize;

        if name_length == 0 {
            return Err(AlError::parse(
                "pe64::apiset",
                format!("API-Set v6 entry #{idx} has empty contract name"),
            ));
        }
        if (hashed_length as usize) > name_length || (hashed_length & 1) != 0 {
            return Err(AlError::parse(
                "pe64::apiset",
                format!("API-Set v6 entry #{idx} has invalid hashed_length {hashed_length}"),
            ));
        }
        let name = read_apiset_utf16le(schema, name_offset, name_length, "contract name")?;

        if value_count > MAX_APISET_V6_VALUES_PER_ENTRY {
            return Err(AlError::parse(
                "pe64::apiset",
                format!(
                    "API-Set v6 entry #{idx} value count {value_count} exceeds cap ({MAX_APISET_V6_VALUES_PER_ENTRY})"
                ),
            ));
        }
        total_values = total_values
            .checked_add(value_count)
            .ok_or_else(|| AlError::parse("pe64::apiset", "API-Set v6 total value overflow"))?;
        if total_values > MAX_APISET_V6_TOTAL_VALUES {
            return Err(AlError::parse(
                "pe64::apiset",
                format!(
                    "API-Set v6 total value count {total_values} exceeds cap ({MAX_APISET_V6_TOTAL_VALUES})"
                ),
            ));
        }

        if value_count > 0 && value_offset < API_SET_V6_HEADER_SIZE {
            return Err(AlError::parse(
                "pe64::apiset",
                format!("API-Set v6 entry #{idx} value table overlaps header"),
            ));
        }
        let val_table_bytes = value_count
            .checked_mul(API_SET_V6_VALUE_SIZE)
            .ok_or_else(|| {
                AlError::parse("pe64::apiset", "API-Set v6 value table size overflow")
            })?;
        let val_table_end = value_offset.checked_add(val_table_bytes).ok_or_else(|| {
            AlError::parse("pe64::apiset", "API-Set v6 value table offset overflow")
        })?;
        if val_table_end > schema.len() {
            return Err(AlError::parse(
                "pe64::apiset",
                format!("API-Set v6 entry #{idx} value table extends past schema bounds"),
            ));
        }

        let mut values = Vec::new();
        values.try_reserve_exact(value_count).map_err(|_| {
            AlError::parse(
                "pe64::apiset",
                format!("failed to reserve {value_count} API-Set v6 values"),
            )
        })?;
        for v_idx in 0..value_count {
            let v_off = value_offset + v_idx * API_SET_V6_VALUE_SIZE;
            let val_flags = read_u32(schema, v_off)?;
            let alias_offset = read_u32(schema, v_off + 4)? as usize;
            let alias_length = read_u32(schema, v_off + 8)? as usize;
            let host_offset = read_u32(schema, v_off + 12)? as usize;
            let host_length = read_u32(schema, v_off + 16)? as usize;

            let alias_name = if alias_length == 0 {
                String::new()
            } else {
                read_apiset_utf16le(schema, alias_offset, alias_length, "alias name")?
            };
            let host_dll = if host_length == 0 {
                String::new()
            } else {
                read_apiset_utf16le(schema, host_offset, host_length, "host DLL name")?
            };

            values.push(ApiSetV6Value {
                flags: val_flags,
                alias_name,
                host_dll,
            });
        }

        entries.push(ApiSetV6Entry {
            flags: entry_flags,
            name,
            hashed_length,
            values,
        });
    }

    Ok(ApiSetV6Schema {
        version,
        size,
        flags,
        hash_factor,
        entries,
    })
}

fn read_apiset_utf16le(
    schema: &[u8],
    offset: usize,
    byte_len: usize,
    what: &str,
) -> Result<String, AlError> {
    if byte_len > MAX_APISET_V6_NAME_BYTES {
        return Err(AlError::parse(
            "pe64::apiset",
            format!(
                "API-Set v6 {what} byte length {byte_len} exceeds cap ({MAX_APISET_V6_NAME_BYTES})"
            ),
        ));
    }
    if (byte_len & 1) != 0 {
        return Err(AlError::parse(
            "pe64::apiset",
            format!("API-Set v6 {what} has odd UTF-16LE byte length {byte_len}"),
        ));
    }
    let end = offset.checked_add(byte_len).ok_or_else(|| {
        AlError::parse("pe64::apiset", format!("API-Set v6 {what} offset overflow"))
    })?;
    let raw = schema.get(offset..end).ok_or_else(|| {
        AlError::parse(
            "pe64::apiset",
            format!("API-Set v6 {what} span 0x{offset:x}..0x{end:x} out of schema bounds"),
        )
    })?;
    let mut units = Vec::with_capacity(byte_len / 2);
    for chunk in raw.chunks_exact(2) {
        let unit = u16::from_le_bytes([chunk[0], chunk[1]]);
        if unit == 0 {
            return Err(AlError::parse(
                "pe64::apiset",
                format!("API-Set v6 {what} contains interior NUL code unit"),
            ));
        }
        units.push(unit);
    }
    String::from_utf16(&units).map_err(|_| {
        AlError::parse(
            "pe64::apiset",
            format!("invalid UTF-16LE in API-Set v6 {what}"),
        )
    })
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
