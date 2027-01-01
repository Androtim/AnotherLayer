//! Cross-platform forwarded-export chain resolution and privacy-safe debug identity helpers.
//!
//! Wires [`al_loader::debug_exports`] (`TargetDll.TargetSym`, `TargetDll.#Ordinal`,
//! cycle detection, and the [`MAX_EXPORT_FORWARD_DEPTH`] = 16 hop cap) together with
//! runtime guest PE64 modules and synthetic HLE / `win64_os_ext` export tables.

use al_hle::resolve_ordinal_symbol;
use al_loader::debug_exports::{
    debug_directory, extract_codeview_rsds, parse_debug_directory_from_mapped,
    parse_forwarder_string, strip_pdb_directory_prefix, CodeViewRsds, ExportDirectory, ExportEntry,
    ExportTarget, ForwardedSymbol, MAX_EXPORT_FORWARD_DEPTH,
};
use al_loader::{canonical_module_name, is_api_set_name, normalize_dll_name, Pe64Image};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Privacy-safe PE64 CodeView debug identity suitable for crash and telemetry diagnostics.
///
/// Always strips directory prefixes and drive letters via
/// [`al_loader::debug_exports::strip_pdb_directory_prefix`] so host usernames and
/// workspace paths are never exposed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleDebugId {
    pub guid_string: String,
    pub symbol_server_key: String,
    pub age: u32,
    pub pdb_basename: String,
}

impl ModuleDebugId {
    /// Converts a decoded [`CodeViewRsds`] record into a privacy-safe [`ModuleDebugId`].
    #[must_use]
    pub fn from_codeview(cv: &CodeViewRsds) -> Self {
        Self {
            guid_string: cv.guid_string.clone(),
            symbol_server_key: cv.symbol_server_key.clone(),
            age: cv.age,
            pdb_basename: strip_pdb_directory_prefix(cv.telemetry_pdb_name()).to_owned(),
        }
    }
}

/// Extracts the privacy-safe CodeView [`ModuleDebugId`] (PDB basename only) from raw PE64 bytes.
#[must_use]
pub fn get_module_debug_id(pe_bytes: &[u8], pe: &Pe64Image) -> Option<ModuleDebugId> {
    let cv = extract_codeview_rsds(pe_bytes, pe).ok().flatten()?;
    Some(ModuleDebugId::from_codeview(&cv))
}

/// Extracts the privacy-safe CodeView [`ModuleDebugId`] (PDB basename only) from a mapped PE64 buffer.
#[must_use]
pub fn get_module_debug_id_from_mapped(
    image_bytes: &[u8],
    pe: &Pe64Image,
) -> Option<ModuleDebugId> {
    let dir = debug_directory(pe)?;
    let entries =
        parse_debug_directory_from_mapped(image_bytes, dir.virtual_address, dir.size).ok()?;
    entries
        .into_iter()
        .find_map(|entry| entry.codeview)
        .map(|cv| ModuleDebugId::from_codeview(&cv))
}

/// Lightweight export snapshot for a loaded guest PE64 module (executable or DLL).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestModuleExportRecord {
    pub base_addr: u64,
    pub image_size: u64,
    pub module_name: String,
    pub exports: Option<ExportDirectory>,
}

/// Starting module context for runtime `GetProcAddress` / forwarder resolution.
#[derive(Debug, Clone, Copy)]
pub enum ExportLookupStart<'a> {
    Guest(&'a GuestModuleExportRecord),
    SyntheticHle(&'a str),
}

/// Successful runtime export resolution across guest PE64 and synthetic HLE modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedRuntimeExport {
    Guest {
        module_name: String,
        base_addr: u64,
        rva: u32,
        address: u64,
        hops: usize,
        chain: Vec<(String, ForwardedSymbol)>,
    },
    SyntheticHle {
        canonical_dll: String,
        symbol_name: String,
        address: u64,
        hops: usize,
        chain: Vec<(String, ForwardedSymbol)>,
    },
}

impl ResolvedRuntimeExport {
    /// Final resolved runtime address (guest VA or HLE entrypoint/thunk address).
    #[must_use]
    pub const fn address(&self) -> u64 {
        match self {
            Self::Guest { address, .. } | Self::SyntheticHle { address, .. } => *address,
        }
    }

    /// Number of forwarder hops traversed (`0` for a direct local export).
    #[must_use]
    pub const fn hops(&self) -> usize {
        match self {
            Self::Guest { hops, .. } | Self::SyntheticHle { hops, .. } => *hops,
        }
    }
}

/// Failure reason returned by [`resolve_runtime_export`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportResolveFailure {
    NotFound,
    ModuleNotFound,
    CycleDetected,
    DepthExceeded,
    InvalidRva,
}

/// Detailed failure returned by [`resolve_runtime_export_detailed`], preserving the
/// missing target DLL name so runtime loaders can lazily load side-by-side modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportResolveError {
    NotFound,
    ModuleNotFound { target_dll: String },
    CycleDetected,
    DepthExceeded,
    InvalidRva,
}

impl ExportResolveError {
    /// Converts this detailed error into the compact [`ExportResolveFailure`] enum.
    #[must_use]
    pub const fn failure(&self) -> ExportResolveFailure {
        match self {
            Self::NotFound => ExportResolveFailure::NotFound,
            Self::ModuleNotFound { .. } => ExportResolveFailure::ModuleNotFound,
            Self::CycleDetected => ExportResolveFailure::CycleDetected,
            Self::DepthExceeded => ExportResolveFailure::DepthExceeded,
            Self::InvalidRva => ExportResolveFailure::InvalidRva,
        }
    }
}

/// Callback adapter supplying synthetic HLE symbol addresses during forwarder resolution.
pub trait HleExportLookup {
    /// Returns `true` if `canonical_dll` is a recognized synthetic HLE module.
    fn has_synthetic_dll(&self, canonical_dll: &str) -> bool;

    /// Looks up a pre-emitted thunk (e.g., `PRE_EMIT_HLE_CATALOG` RX counter thunk) on the
    /// exact `canonical_dll` without applying parent-DLL fallback aliases.
    fn lookup_pre_emitted_thunk(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64>;

    /// Looks up a direct HLE export address (e.g., runtime `hle_*` handler or
    /// `al_hle::win64_os_ext::lookup_win64_os_export`) for `(canonical_dll, symbol_name)`.
    fn lookup_direct_export(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64>;

    /// Optional high-priority override lookup for opt-in ABI v2 `IMPORT_OVERRIDE` plugins.
    ///
    /// Queried before built-in pre-emitted thunks, forwarders, and direct HLE exports when
    /// `allow_import_override` is explicitly enabled.
    fn lookup_plugin_override(
        &self,
        _canonical_dll: &str,
        _symbol_name: Option<&str>,
        _ordinal: u16,
    ) -> Option<u64> {
        None
    }

    /// Optional fallback lookup for ABI v2 `IMPORT_PROVIDER` plugins.
    fn lookup_plugin_export(
        &self,
        _canonical_dll: &str,
        _symbol_name: Option<&str>,
        _ordinal: u16,
    ) -> Option<u64> {
        None
    }
}

const KERNEL_NTDLL_FORWARDERS: &[(&str, &str)] = &[
    ("EnterCriticalSection", "NTDLL.RtlEnterCriticalSection"),
    (
        "TryEnterCriticalSection",
        "NTDLL.RtlTryEnterCriticalSection",
    ),
    ("LeaveCriticalSection", "NTDLL.RtlLeaveCriticalSection"),
    ("DeleteCriticalSection", "NTDLL.RtlDeleteCriticalSection"),
    (
        "InitializeCriticalSection",
        "NTDLL.RtlInitializeCriticalSection",
    ),
    ("InitializeSListHead", "NTDLL.RtlInitializeSListHead"),
    (
        "InterlockedPushEntrySList",
        "NTDLL.RtlInterlockedPushEntrySList",
    ),
    (
        "InterlockedPopEntrySList",
        "NTDLL.RtlInterlockedPopEntrySList",
    ),
    ("InterlockedFlushSList", "NTDLL.RtlInterlockedFlushSList"),
    ("QueryDepthSList", "NTDLL.RtlQueryDepthSList"),
    ("InitializeSRWLock", "NTDLL.RtlInitializeSRWLock"),
    (
        "AcquireSRWLockExclusive",
        "NTDLL.RtlAcquireSRWLockExclusive",
    ),
    (
        "TryAcquireSRWLockExclusive",
        "NTDLL.RtlTryAcquireSRWLockExclusive",
    ),
    (
        "ReleaseSRWLockExclusive",
        "NTDLL.RtlReleaseSRWLockExclusive",
    ),
    ("AcquireSRWLockShared", "NTDLL.RtlAcquireSRWLockShared"),
    (
        "TryAcquireSRWLockShared",
        "NTDLL.RtlTryAcquireSRWLockShared",
    ),
    ("ReleaseSRWLockShared", "NTDLL.RtlReleaseSRWLockShared"),
    (
        "InitializeConditionVariable",
        "NTDLL.RtlInitializeConditionVariable",
    ),
    (
        "SleepConditionVariableSRW",
        "NTDLL.RtlSleepConditionVariableSRW",
    ),
    ("WakeConditionVariable", "NTDLL.RtlWakeConditionVariable"),
    (
        "WakeAllConditionVariable",
        "NTDLL.RtlWakeAllConditionVariable",
    ),
    ("HeapAlloc", "NTDLL.RtlAllocateHeap"),
    ("HeapReAlloc", "NTDLL.RtlReAllocateHeap"),
    ("HeapFree", "NTDLL.RtlFreeHeap"),
    ("HeapSize", "NTDLL.RtlSizeHeap"),
    ("EncodePointer", "NTDLL.RtlEncodePointer"),
    ("EncodeSystemPointer", "NTDLL.RtlEncodePointer"),
    ("DecodePointer", "NTDLL.RtlDecodePointer"),
    ("DecodeSystemPointer", "NTDLL.RtlDecodePointer"),
    (
        "AddVectoredExceptionHandler",
        "NTDLL.RtlAddVectoredExceptionHandler",
    ),
    (
        "RemoveVectoredExceptionHandler",
        "NTDLL.RtlRemoveVectoredExceptionHandler",
    ),
    ("RestoreLastError", "NTDLL.RtlSetLastWin32Error"),
    ("RtlCaptureContext", "NTDLL.RtlCaptureContext"),
    ("RtlUnwind", "NTDLL.RtlUnwind"),
    ("RtlUnwindEx", "NTDLL.RtlUnwindEx"),
    ("RtlLookupFunctionEntry", "NTDLL.RtlLookupFunctionEntry"),
    ("RtlAddFunctionTable", "NTDLL.RtlAddFunctionTable"),
    ("RtlDeleteFunctionTable", "NTDLL.RtlDeleteFunctionTable"),
    ("RtlVirtualUnwind", "NTDLL.RtlVirtualUnwind"),
    ("RtlRestoreContext", "NTDLL.RtlRestoreContext"),
];

/// Builds synthetic [`ExportDirectory`] forwarder tables for Windows system HLE DLLs
/// (such as `kernel32.dll` -> `NTDLL.RtlEnterCriticalSection`).
#[must_use]
pub fn build_synthetic_hle_forward_dirs() -> BTreeMap<String, ExportDirectory> {
    let mut dirs = BTreeMap::new();
    for dll in ["kernel32.dll", "kernelbase.dll"] {
        let mut entries = Vec::with_capacity(KERNEL_NTDLL_FORWARDERS.len());
        for (idx, &(sym_name, fwd_raw)) in KERNEL_NTDLL_FORWARDERS.iter().enumerate() {
            if let Ok((target_dll, target_sym)) = parse_forwarder_string(fwd_raw) {
                entries.push(ExportEntry {
                    ordinal: (idx as u32) + 1,
                    name: Some(sym_name.to_owned()),
                    aliases: Vec::new(),
                    target: ExportTarget::Forwarded {
                        dll: target_dll,
                        symbol: target_sym,
                    },
                });
            }
        }
        dirs.insert(
            dll.to_owned(),
            ExportDirectory {
                characteristics: 0,
                time_date_stamp: 0,
                major_version: 0,
                minor_version: 0,
                dll_name: dll.to_owned(),
                ordinal_base: 1,
                number_of_functions: entries.len() as u32,
                number_of_names: entries.len() as u32,
                entries,
            },
        );
    }
    dirs
}

/// Parent DLL fallback forwarding for companion synthetic HLE modules.
#[must_use]
pub fn synthetic_parent_dll_fallback(canonical_dll: &str) -> Option<&'static str> {
    match canonical_dll {
        "kernelbase.dll" => Some("kernel32.dll"),
        "wsock32.dll" => Some("ws2_32.dll"),
        "vcruntime140_1.dll" => Some("vcruntime140.dll"),
        "d3d12core.dll" => Some("d3d12.dll"),
        _ => None,
    }
}

/// Finds a loaded guest module matching `dll_name` by raw name, `.dll`-normalized name,
/// path basename (with trailing-dot normalization), embedded PE export `dll_name`, or
/// canonical API-Set target.
#[must_use]
pub fn find_guest_module<'a>(
    guest_modules: &'a [Arc<GuestModuleExportRecord>],
    dll_name: &str,
) -> Option<&'a GuestModuleExportRecord> {
    let trimmed = dll_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let basename = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed).trim();
    let basename_lower = basename.to_ascii_lowercase();
    let normalized = normalize_dll_name(trimmed);
    let basename_norm = normalize_dll_name(basename);
    let api_canon = is_api_set_name(basename).then(|| canonical_module_name(basename));

    let match_rec = |needle: &str| -> Option<&'a GuestModuleExportRecord> {
        if needle.is_empty() {
            return None;
        }
        guest_modules.iter().map(Arc::as_ref).find(|rec| {
            let rec_lower = rec.module_name.to_ascii_lowercase();
            let rec_base = rec_lower
                .rsplit(['\\', '/'])
                .next()
                .unwrap_or(&rec_lower)
                .trim();
            if rec_lower == needle
                || normalize_dll_name(&rec_lower) == needle
                || rec_base == needle
                || normalize_dll_name(rec_base) == needle
            {
                return true;
            }
            rec.exports.as_ref().is_some_and(|dir| {
                !dir.dll_name.is_empty()
                    && (dir.dll_name.to_ascii_lowercase() == needle
                        || normalize_dll_name(&dir.dll_name) == needle)
            })
        })
    };

    match_rec(&lower)
        .or_else(|| {
            if normalized != lower {
                match_rec(&normalized)
            } else {
                None
            }
        })
        .or_else(|| {
            if basename_lower != lower && basename_lower != normalized {
                match_rec(&basename_lower)
            } else {
                None
            }
        })
        .or_else(|| {
            if basename_norm != lower
                && basename_norm != normalized
                && basename_norm != basename_lower
            {
                match_rec(&basename_norm)
            } else {
                None
            }
        })
        .or_else(|| {
            api_canon.as_deref().and_then(|canon| {
                if canon != normalized && canon != basename_norm {
                    match_rec(canon)
                } else {
                    None
                }
            })
        })
}

enum ActiveNode<'a> {
    Guest(&'a GuestModuleExportRecord),
    SyntheticHle(String),
}

fn resolve_target_node<'a, H: HleExportLookup + ?Sized>(
    target_dll: &str,
    guest_modules: &'a [Arc<GuestModuleExportRecord>],
    hle_lookup: &H,
) -> Option<ActiveNode<'a>> {
    if let Some(rec) = find_guest_module(guest_modules, target_dll) {
        return Some(ActiveNode::Guest(rec));
    }
    let canonical = canonical_module_name(target_dll);
    if hle_lookup.has_synthetic_dll(&canonical) {
        return Some(ActiveNode::SyntheticHle(canonical));
    }
    let normalized = normalize_dll_name(target_dll);
    if normalized != canonical && hle_lookup.has_synthetic_dll(&normalized) {
        return Some(ActiveNode::SyntheticHle(normalized));
    }
    None
}

fn resolve_hle_symbol_name(canonical_dll: &str, symbol: &ForwardedSymbol) -> Option<String> {
    match symbol {
        ForwardedSymbol::Name(name) => Some(name.clone()),
        ForwardedSymbol::Ordinal(ord) => {
            resolve_ordinal_symbol(canonical_dll, *ord).map(str::to_owned)
        }
    }
}

fn lookup_direct_hle_address<H: HleExportLookup + ?Sized>(
    hle_lookup: &H,
    canonical_dll: &str,
    symbol: &ForwardedSymbol,
) -> Option<(String, u64)> {
    if let ForwardedSymbol::Ordinal(ord) = symbol {
        let ord_label = format!("#{ord}");
        if let Some(addr) = hle_lookup.lookup_pre_emitted_thunk(canonical_dll, &ord_label) {
            let resolved =
                resolve_ordinal_symbol(canonical_dll, *ord).map_or(ord_label, str::to_owned);
            return Some((resolved, addr));
        }
    }
    let resolved_name = resolve_hle_symbol_name(canonical_dll, symbol)?;
    if let Some(addr) = hle_lookup.lookup_pre_emitted_thunk(canonical_dll, &resolved_name) {
        return Some((resolved_name, addr));
    }
    if let Some(addr) = hle_lookup.lookup_direct_export(canonical_dll, &resolved_name) {
        return Some((resolved_name, addr));
    }
    None
}

/// Resolves an exported symbol across loaded guest PE64 modules and synthetic HLE DLLs,
/// following `TargetDll.TargetSym` and `TargetDll.#Ordinal` forwarder chains up to
/// [`MAX_EXPORT_FORWARD_DEPTH`] (16) hops while rejecting cycles and missing targets.
pub fn resolve_runtime_export<'a, H: HleExportLookup + ?Sized>(
    start: ExportLookupStart<'a>,
    symbol: &ForwardedSymbol,
    guest_modules: &'a [Arc<GuestModuleExportRecord>],
    synthetic_forwarders: &BTreeMap<String, ExportDirectory>,
    hle_lookup: &H,
) -> Result<ResolvedRuntimeExport, ExportResolveFailure> {
    resolve_runtime_export_detailed(
        start,
        symbol,
        guest_modules,
        synthetic_forwarders,
        hle_lookup,
    )
    .map_err(|err| err.failure())
}

/// Same as [`resolve_runtime_export`], but returns [`ExportResolveError`] containing
/// the missing forwarder target DLL name so callers can load side-by-side DLLs on demand.
pub fn resolve_runtime_export_detailed<'a, H: HleExportLookup + ?Sized>(
    start: ExportLookupStart<'a>,
    symbol: &ForwardedSymbol,
    guest_modules: &'a [Arc<GuestModuleExportRecord>],
    synthetic_forwarders: &BTreeMap<String, ExportDirectory>,
    hle_lookup: &H,
) -> Result<ResolvedRuntimeExport, ExportResolveError> {
    let mut current = match start {
        ExportLookupStart::Guest(rec) => ActiveNode::Guest(rec),
        ExportLookupStart::SyntheticHle(dll) => {
            ActiveNode::SyntheticHle(canonical_module_name(dll))
        }
    };
    let mut current_symbol = symbol.clone();
    let mut visited_guest_slots: BTreeSet<(u64, u32)> = BTreeSet::new();
    let mut visited_hle_nodes: BTreeSet<(String, ForwardedSymbol)> = BTreeSet::new();
    let mut chain = Vec::new();

    for hops in 0..=MAX_EXPORT_FORWARD_DEPTH {
        match current {
            ActiveNode::Guest(guest_rec) => {
                let label = if guest_rec.module_name.is_empty() {
                    guest_rec
                        .exports
                        .as_ref()
                        .map(|d| d.dll_name.clone())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "<guest>".to_owned())
                } else {
                    guest_rec.module_name.clone()
                };
                chain.push((label.clone(), current_symbol.clone()));

                let Some(dir) = guest_rec.exports.as_ref() else {
                    return Err(ExportResolveError::NotFound);
                };
                let entry = dir
                    .find_symbol(&current_symbol)
                    .ok_or(ExportResolveError::NotFound)?;

                if !visited_guest_slots.insert((guest_rec.base_addr, entry.ordinal)) {
                    return Err(ExportResolveError::CycleDetected);
                }

                match &entry.target {
                    ExportTarget::LocalRva(rva) => {
                        if *rva == 0 || u64::from(*rva) >= guest_rec.image_size {
                            return Err(ExportResolveError::InvalidRva);
                        }
                        let addr = guest_rec
                            .base_addr
                            .checked_add(u64::from(*rva))
                            .ok_or(ExportResolveError::InvalidRva)?;
                        let resolved_mod = if dir.dll_name.is_empty() {
                            label
                        } else {
                            dir.dll_name.clone()
                        };
                        return Ok(ResolvedRuntimeExport::Guest {
                            module_name: resolved_mod,
                            base_addr: guest_rec.base_addr,
                            rva: *rva,
                            address: addr,
                            hops,
                            chain,
                        });
                    }
                    ExportTarget::Forwarded { dll, symbol: next } => {
                        if hops >= MAX_EXPORT_FORWARD_DEPTH {
                            return Err(ExportResolveError::DepthExceeded);
                        }
                        let next_node = resolve_target_node(dll, guest_modules, hle_lookup)
                            .ok_or_else(|| ExportResolveError::ModuleNotFound {
                                target_dll: dll.clone(),
                            })?;
                        current = next_node;
                        current_symbol = next.clone();
                    }
                }
            }
            ActiveNode::SyntheticHle(canon_dll) => {
                chain.push((canon_dll.clone(), current_symbol.clone()));
                if !visited_hle_nodes.insert((canon_dll.clone(), current_symbol.clone())) {
                    return Err(ExportResolveError::CycleDetected);
                }

                // 0. Opt-in ABI v2 `IMPORT_OVERRIDE` plugin lookup takes priority over built-in HLE.
                let (override_sym, override_ord, override_label) = match &current_symbol {
                    ForwardedSymbol::Name(name) => (Some(name.as_str()), 0u16, name.clone()),
                    ForwardedSymbol::Ordinal(ord) => (None, *ord, format!("#{ord}")),
                };
                if let Some(addr) =
                    hle_lookup.lookup_plugin_override(&canon_dll, override_sym, override_ord)
                {
                    return Ok(ResolvedRuntimeExport::SyntheticHle {
                        canonical_dll: canon_dll,
                        symbol_name: override_label,
                        address: addr,
                        hops,
                        chain,
                    });
                }

                // 1. Pre-emitted counter thunks on the exact synthetic DLL preserve telemetry.
                if let Some(sym_name) = resolve_hle_symbol_name(&canon_dll, &current_symbol) {
                    if let Some(addr) = hle_lookup.lookup_pre_emitted_thunk(&canon_dll, &sym_name) {
                        return Ok(ResolvedRuntimeExport::SyntheticHle {
                            canonical_dll: canon_dll,
                            symbol_name: sym_name,
                            address: addr,
                            hops,
                            chain,
                        });
                    }
                }

                // 2. Explicit forwarded exports modeled as ExportDirectory entries (e.g. kernel32 -> ntdll).
                if let Some(fwd_dir) = synthetic_forwarders.get(&canon_dll) {
                    if let Some(entry) = fwd_dir.find_symbol(&current_symbol) {
                        if let ExportTarget::Forwarded { dll, symbol: next } = &entry.target {
                            if hops >= MAX_EXPORT_FORWARD_DEPTH {
                                return Err(ExportResolveError::DepthExceeded);
                            }
                            let next_node = resolve_target_node(dll, guest_modules, hle_lookup)
                                .ok_or_else(|| ExportResolveError::ModuleNotFound {
                                    target_dll: dll.clone(),
                                })?;
                            current = next_node;
                            current_symbol = next.clone();
                            continue;
                        }
                    }
                }

                // 3. Direct runtime HLE or win64_os_ext symbol lookup.
                if let Some((resolved_name, addr)) =
                    lookup_direct_hle_address(hle_lookup, &canon_dll, &current_symbol)
                {
                    return Ok(ResolvedRuntimeExport::SyntheticHle {
                        canonical_dll: canon_dll,
                        symbol_name: resolved_name,
                        address: addr,
                        hops,
                        chain,
                    });
                }

                // 3b. Opt-in ABI v2 `IMPORT_PROVIDER` plugin lookup.
                let (plugin_sym, plugin_ord, plugin_label) = match &current_symbol {
                    ForwardedSymbol::Name(name) => (Some(name.as_str()), 0u16, name.clone()),
                    ForwardedSymbol::Ordinal(ord) => (None, *ord, format!("#{ord}")),
                };
                if let Some(addr) =
                    hle_lookup.lookup_plugin_export(&canon_dll, plugin_sym, plugin_ord)
                {
                    return Ok(ResolvedRuntimeExport::SyntheticHle {
                        canonical_dll: canon_dll,
                        symbol_name: plugin_label,
                        address: addr,
                        hops,
                        chain,
                    });
                }

                // 4. Companion synthetic parent DLL fallback (e.g. kernelbase -> kernel32).
                if let Some(parent_dll) = synthetic_parent_dll_fallback(&canon_dll) {
                    if hops >= MAX_EXPORT_FORWARD_DEPTH {
                        return Err(ExportResolveError::DepthExceeded);
                    }
                    let next_node = resolve_target_node(parent_dll, guest_modules, hle_lookup)
                        .ok_or_else(|| ExportResolveError::ModuleNotFound {
                            target_dll: parent_dll.to_owned(),
                        })?;
                    current = next_node;
                    continue;
                }

                return Err(ExportResolveError::NotFound);
            }
        }
    }

    Err(ExportResolveError::DepthExceeded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_loader::debug_exports::{
        resolve_export_chain, CODEVIEW_RSDS_SIGNATURE, IMAGE_DEBUG_DIRECTORY_SIZE,
        IMAGE_DEBUG_TYPE_CODEVIEW, IMAGE_EXPORT_DIRECTORY_SIZE,
    };
    use al_loader::{
        DataDirectory, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64,
        IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_NT_SIGNATURE,
    };

    const DOS_LFANEW_OFF: usize = 0x3C;
    const COFF_SIZE: usize = 20;
    const OPT_MIN_SIZE: usize = 112;
    const SEC_SIZE: usize = 40;

    fn write_u16(buf: &mut [u8], off: usize, val: u16) {
        buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    fn align_up(value: usize, align: usize) -> usize {
        if value == 0 {
            align
        } else {
            value.div_ceil(align) * align
        }
    }

    struct RdataBuilder {
        base_va: u32,
        base_file: u32,
        buf: Vec<u8>,
    }

    impl RdataBuilder {
        fn new(base_va: u32, base_file: u32) -> Self {
            Self {
                base_va,
                base_file,
                buf: Vec::new(),
            }
        }

        fn cur_va(&self) -> u32 {
            self.base_va + (self.buf.len() as u32)
        }

        fn cur_file(&self) -> u32 {
            self.base_file + (self.buf.len() as u32)
        }

        fn align4(&mut self) {
            while !self.buf.len().is_multiple_of(4) {
                self.buf.push(0);
            }
        }

        fn push_bytes(&mut self, data: &[u8]) -> (u32, u32) {
            let va = self.cur_va();
            let file_off = self.cur_file();
            self.buf.extend_from_slice(data);
            (va, file_off)
        }

        fn push_c_str(&mut self, text: &str) -> u32 {
            let va = self.cur_va();
            self.buf.extend_from_slice(text.as_bytes());
            self.buf.push(0);
            va
        }

        fn push_zeroed(&mut self, len: usize) -> (usize, u32) {
            let off = self.buf.len();
            let va = self.cur_va();
            self.buf.resize(off + len, 0);
            (off, va)
        }
    }

    #[derive(Clone, Copy)]
    enum SpecTarget<'a> {
        Gap,
        Rva(u32),
        Forward(&'a str),
    }

    #[derive(Clone, Copy)]
    struct SpecExport<'a> {
        name: Option<&'a str>,
        target: SpecTarget<'a>,
    }

    fn build_pe64_with_rdata(
        rdata: &[u8],
        export_dd: Option<DataDirectory>,
        debug_dd: Option<DataDirectory>,
    ) -> Vec<u8> {
        let pe_off = 0x80usize;
        let num_dirs = 16usize;
        let opt_size = OPT_MIN_SIZE + num_dirs * 8;
        let num_sections = 2usize;
        let headers_raw_end = pe_off + 4 + COFF_SIZE + opt_size + num_sections * SEC_SIZE;
        let size_of_headers = align_up(headers_raw_end, 0x200).max(0x400);
        let text_file_off = size_of_headers;
        let text_raw_size = 0x200usize;
        let rdata_file_off = text_file_off + text_raw_size;
        let rdata_raw_size = align_up(rdata.len().max(1), 0x200);
        let rdata_va = 0x2000usize;
        let size_of_image = align_up(rdata_va + rdata.len().max(0x200), 0x1000);

        let mut buf = vec![0u8; rdata_file_off + rdata_raw_size];
        write_u16(&mut buf, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut buf, DOS_LFANEW_OFF, pe_off as u32);
        write_u32(&mut buf, pe_off, IMAGE_NT_SIGNATURE);

        let coff_off = pe_off + 4;
        write_u16(&mut buf, coff_off, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut buf, coff_off + 2, num_sections as u16);
        write_u16(&mut buf, coff_off + 16, opt_size as u16);
        write_u16(&mut buf, coff_off + 18, 0x2022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL

        let opt_off = coff_off + COFF_SIZE;
        write_u16(&mut buf, opt_off, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u32(&mut buf, opt_off + 4, text_raw_size as u32);
        write_u32(&mut buf, opt_off + 16, 0);
        write_u64(&mut buf, opt_off + 24, 0x0001_8000_0000);
        write_u32(&mut buf, opt_off + 32, 0x1000);
        write_u32(&mut buf, opt_off + 36, 0x200);
        write_u32(&mut buf, opt_off + 56, size_of_image as u32);
        write_u32(&mut buf, opt_off + 60, size_of_headers as u32);
        write_u16(&mut buf, opt_off + 68, 3);
        write_u16(&mut buf, opt_off + 70, 0x0140);
        write_u32(&mut buf, opt_off + 108, num_dirs as u32);

        let dd_off = opt_off + OPT_MIN_SIZE;
        if let Some(dd) = export_dd {
            write_u32(&mut buf, dd_off, dd.virtual_address);
            write_u32(&mut buf, dd_off + 4, dd.size);
        }
        if let Some(dd) = debug_dd {
            let dbg_off = dd_off + 6 * 8;
            write_u32(&mut buf, dbg_off, dd.virtual_address);
            write_u32(&mut buf, dbg_off + 4, dd.size);
        }

        let sec0 = opt_off + opt_size;
        buf[sec0..sec0 + 5].copy_from_slice(b".text");
        write_u32(&mut buf, sec0 + 8, 0x200);
        write_u32(&mut buf, sec0 + 12, 0x1000);
        write_u32(&mut buf, sec0 + 16, text_raw_size as u32);
        write_u32(&mut buf, sec0 + 20, text_file_off as u32);
        write_u32(&mut buf, sec0 + 36, 0x6000_0020);
        buf[text_file_off] = 0xC3;

        let sec1 = sec0 + SEC_SIZE;
        buf[sec1..sec1 + 6].copy_from_slice(b".rdata");
        write_u32(&mut buf, sec1 + 8, rdata.len().max(0x200) as u32);
        write_u32(&mut buf, sec1 + 12, rdata_va as u32);
        write_u32(&mut buf, sec1 + 16, rdata_raw_size as u32);
        write_u32(&mut buf, sec1 + 20, rdata_file_off as u32);
        write_u32(&mut buf, sec1 + 36, 0x4000_0040);

        buf[rdata_file_off..rdata_file_off + rdata.len()].copy_from_slice(rdata);
        buf
    }

    fn build_export_pe(dll_name: &str, ordinal_base: u32, specs: &[SpecExport<'_>]) -> Vec<u8> {
        let mut b = RdataBuilder::new(0x2000, 0x600);
        let (dir_off, dir_va) = b.push_zeroed(IMAGE_EXPORT_DIRECTORY_SIZE);
        let dll_name_va = b.push_c_str(dll_name);
        b.align4();

        let (eat_off, eat_va) = b.push_zeroed(specs.len() * 4);
        let mut named_pairs: Vec<(u32, u16)> = Vec::new();
        for (idx, spec) in specs.iter().enumerate() {
            let rva = match spec.target {
                SpecTarget::Gap => 0,
                SpecTarget::Rva(addr) => addr,
                SpecTarget::Forward(fwd) => b.push_c_str(fwd),
            };
            write_u32(&mut b.buf, eat_off + idx * 4, rva);
            if let Some(name) = spec.name {
                let sym_va = b.push_c_str(name);
                named_pairs.push((sym_va, idx as u16));
            }
        }
        b.align4();
        let dir_end_va = b.cur_va();

        let (enpt_off, enpt_va) = b.push_zeroed(named_pairs.len() * 4);
        let (eot_off, eot_va) = b.push_zeroed(named_pairs.len() * 2);
        for (pos, (sym_va, eat_idx)) in named_pairs.iter().enumerate() {
            write_u32(&mut b.buf, enpt_off + pos * 4, *sym_va);
            write_u16(&mut b.buf, eot_off + pos * 2, *eat_idx);
        }
        b.align4();

        write_u32(&mut b.buf, dir_off + 12, dll_name_va);
        write_u32(&mut b.buf, dir_off + 16, ordinal_base);
        write_u32(&mut b.buf, dir_off + 20, specs.len() as u32);
        write_u32(&mut b.buf, dir_off + 24, named_pairs.len() as u32);
        write_u32(&mut b.buf, dir_off + 28, eat_va);
        write_u32(&mut b.buf, dir_off + 32, enpt_va);
        write_u32(&mut b.buf, dir_off + 36, eot_va);

        build_pe64_with_rdata(
            &b.buf,
            Some(DataDirectory {
                virtual_address: dir_va,
                size: dir_end_va - dir_va,
            }),
            None,
        )
    }

    fn make_guest_record(
        base_addr: u64,
        module_name: &str,
        pe_bytes: &[u8],
    ) -> Arc<GuestModuleExportRecord> {
        let pe = Pe64Image::parse(pe_bytes).expect("valid synthetic PE64");
        let exports = al_loader::debug_exports::parse_export_directory(pe_bytes, &pe)
            .expect("valid export directory");
        Arc::new(GuestModuleExportRecord {
            base_addr,
            image_size: u64::from(pe.optional.size_of_image),
            module_name: module_name.to_owned(),
            exports,
        })
    }

    struct MockHleLookup {
        synthetic_dlls: BTreeSet<String>,
        pre_emitted: BTreeMap<(String, String), u64>,
        direct: BTreeMap<(String, String), u64>,
    }

    impl MockHleLookup {
        fn new() -> Self {
            let mut synthetic_dlls = BTreeSet::new();
            for dll in [
                "kernel32.dll",
                "kernelbase.dll",
                "ntdll.dll",
                "ws2_32.dll",
                "wsock32.dll",
                "shell32.dll",
            ] {
                synthetic_dlls.insert(dll.to_owned());
            }
            let mut pre_emitted = BTreeMap::new();
            pre_emitted.insert(
                ("kernel32.dll".to_owned(), "VirtualAlloc".to_owned()),
                0x7FFF_1000,
            );
            pre_emitted.insert(
                ("ws2_32.dll".to_owned(), "WSAStartup".to_owned()),
                0x7FFF_2000,
            );

            let mut direct = BTreeMap::new();
            direct.insert(
                ("ntdll.dll".to_owned(), "RtlEnterCriticalSection".to_owned()),
                0x7FFF_3000,
            );
            direct.insert(
                ("ntdll.dll".to_owned(), "RtlSetLastWin32Error".to_owned()),
                0x7FFF_3040,
            );

            Self {
                synthetic_dlls,
                pre_emitted,
                direct,
            }
        }
    }

    impl HleExportLookup for MockHleLookup {
        fn has_synthetic_dll(&self, canonical_dll: &str) -> bool {
            self.synthetic_dlls.contains(canonical_dll)
        }

        fn lookup_pre_emitted_thunk(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
            self.pre_emitted
                .get(&(canonical_dll.to_owned(), symbol_name.to_owned()))
                .copied()
        }

        fn lookup_direct_export(&self, canonical_dll: &str, symbol_name: &str) -> Option<u64> {
            if let Some(&addr) = self
                .direct
                .get(&(canonical_dll.to_owned(), symbol_name.to_owned()))
            {
                return Some(addr);
            }
            al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, symbol_name)
        }
    }

    #[test]
    fn forwarder_local_single_multi_hop_ordinal_hle_missing_and_cycle_resolution() {
        let pe_a = build_export_pe(
            "mod_a.dll",
            1,
            &[
                SpecExport {
                    name: Some("LocalFn"),
                    target: SpecTarget::Rva(0x1010),
                },
                SpecExport {
                    name: Some("SingleToB"),
                    target: SpecTarget::Forward("mod_b.DirectInB"),
                },
                SpecExport {
                    name: Some("MultiHopToC"),
                    target: SpecTarget::Forward("mod_b.BounceToC"),
                },
                SpecExport {
                    name: Some("ToPreEmitHle"),
                    target: SpecTarget::Forward("api-ms-win-core-memory-l1-1-0.VirtualAlloc"),
                },
                SpecExport {
                    name: Some("ToWin64OsExt"),
                    target: SpecTarget::Forward("SHELL32.SHGetKnownFolderPath"),
                },
                SpecExport {
                    name: Some("ToHleOrdinal"),
                    target: SpecTarget::Forward("WS2_32.#115"),
                },
                SpecExport {
                    name: Some("ToK32ForwardedCritSec"),
                    target: SpecTarget::Forward("KERNEL32.EnterCriticalSection"),
                },
                SpecExport {
                    name: Some("MissingDllFwd"),
                    target: SpecTarget::Forward("absent_mod.NoSuchFn"),
                },
                SpecExport {
                    name: Some("MissingSymFwd"),
                    target: SpecTarget::Forward("mod_b.NoSuchExport"),
                },
                SpecExport {
                    name: Some("MissingHleSymFwd"),
                    target: SpecTarget::Forward("KERNEL32.NoSuchWin32Api"),
                },
                SpecExport {
                    name: Some("SelfCycle"),
                    target: SpecTarget::Forward("MOD_A.SelfCycle"),
                },
                SpecExport {
                    name: Some("TwoHopCycle"),
                    target: SpecTarget::Forward("mod_b.BackToA"),
                },
            ],
        );
        let pe_b = build_export_pe(
            "mod_b.dll",
            10,
            &[
                SpecExport {
                    name: Some("DirectInB"),
                    target: SpecTarget::Rva(0x1050),
                },
                SpecExport {
                    name: Some("BounceToC"),
                    target: SpecTarget::Forward("mod_c.#22"),
                },
                SpecExport {
                    name: Some("BackToA"),
                    target: SpecTarget::Forward("mod_a.TwoHopCycle"),
                },
            ],
        );
        let pe_c = build_export_pe(
            "mod_c.dll",
            20,
            &[
                SpecExport {
                    name: None,
                    target: SpecTarget::Gap,
                },
                SpecExport {
                    name: None,
                    target: SpecTarget::Gap,
                },
                SpecExport {
                    name: Some("LeafC"),
                    target: SpecTarget::Rva(0x1090),
                },
            ],
        );

        let rec_a = make_guest_record(0x0000_7000_1000_0000, "mod_a.dll", &pe_a);
        let rec_b = make_guest_record(0x0000_7000_2000_0000, "mod_b.dll", &pe_b);
        let rec_c = make_guest_record(0x0000_7000_3000_0000, "mod_c.dll", &pe_c);
        let guests = vec![Arc::clone(&rec_a), Arc::clone(&rec_b), Arc::clone(&rec_c)];
        let forwarders = build_synthetic_hle_forward_dirs();
        let hle = MockHleLookup::new();

        // 1. Local export lookup (0 hops)
        let local = resolve_runtime_export(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name("LocalFn".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("local export resolves");
        assert_eq!(local.address(), 0x0000_7000_1000_1010);
        assert_eq!(local.hops(), 0);

        // 2. Single-hop guest -> guest forwarder
        let single = resolve_runtime_export(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name("SingleToB".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("single-hop guest forwarder resolves");
        assert_eq!(single.address(), 0x0000_7000_2000_1050);
        assert_eq!(single.hops(), 1);

        // 3. Multi-hop guest -> guest -> guest (#Ordinal) + parity check with resolve_export_chain
        let multi = resolve_runtime_export(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name("MultiHopToC".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("multi-hop ordinal chain resolves");
        assert_eq!(multi.address(), 0x0000_7000_3000_1090);
        assert_eq!(multi.hops(), 2);

        let loader_ref = resolve_export_chain(
            rec_a.exports.as_ref().unwrap(),
            &ForwardedSymbol::Name("MultiHopToC".to_owned()),
            |dll| find_guest_module(&guests, dll).and_then(|r| r.exports.as_ref()),
        )
        .expect("al_loader::debug_exports::resolve_export_chain parity");
        assert_eq!(rec_c.base_addr + u64::from(loader_ref.rva), multi.address());
        assert_eq!(loader_ref.hops, multi.hops());

        // 4. Guest -> API-Set -> PRE_EMIT_HLE_CATALOG thunk
        let hle_pre = resolve_runtime_export(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name("ToPreEmitHle".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("API-Set HLE forwarder resolves");
        assert_eq!(hle_pre.address(), 0x7FFF_1000);
        assert_eq!(hle_pre.hops(), 1);

        // 5. Guest -> win64_os_ext export
        let os_ext = resolve_runtime_export(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name("ToWin64OsExt".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("win64_os_ext forwarder resolves");
        assert_eq!(
            os_ext.address(),
            al_hle::win64_os_ext::lookup_win64_os_export("shell32.dll", "SHGetKnownFolderPath")
                .unwrap()
        );
        assert_eq!(os_ext.hops(), 1);

        // 6. Guest -> HLE ordinal forwarder (WS2_32.#115 -> WSAStartup)
        let hle_ord = resolve_runtime_export(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name("ToHleOrdinal".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("WS2_32.#115 forwarder resolves");
        assert_eq!(hle_ord.address(), 0x7FFF_2000);

        // 7. Synthetic HLE -> HLE forwarder (kernel32.dll -> NTDLL.RtlEnterCriticalSection)
        let k32_direct = resolve_runtime_export(
            ExportLookupStart::SyntheticHle("kernel32.dll"),
            &ForwardedSymbol::Name("EnterCriticalSection".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("kernel32.dll -> NTDLL.RtlEnterCriticalSection resolves");
        assert_eq!(k32_direct.address(), 0x7FFF_3000);
        assert_eq!(k32_direct.hops(), 1);

        let guest_to_k32_to_ntdll = resolve_runtime_export(
            ExportLookupStart::Guest(&rec_a),
            &ForwardedSymbol::Name("ToK32ForwardedCritSec".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("guest -> kernel32 -> ntdll chain resolves");
        assert_eq!(guest_to_k32_to_ntdll.address(), 0x7FFF_3000);
        assert_eq!(guest_to_k32_to_ntdll.hops(), 2);

        // 8. Missing target DLL, missing guest symbol, missing HLE symbol
        assert_eq!(
            resolve_runtime_export(
                ExportLookupStart::Guest(&rec_a),
                &ForwardedSymbol::Name("MissingDllFwd".to_owned()),
                &guests,
                &forwarders,
                &hle,
            ),
            Err(ExportResolveFailure::ModuleNotFound)
        );
        assert_eq!(
            resolve_runtime_export(
                ExportLookupStart::Guest(&rec_a),
                &ForwardedSymbol::Name("MissingSymFwd".to_owned()),
                &guests,
                &forwarders,
                &hle,
            ),
            Err(ExportResolveFailure::NotFound)
        );
        assert_eq!(
            resolve_runtime_export(
                ExportLookupStart::Guest(&rec_a),
                &ForwardedSymbol::Name("MissingHleSymFwd".to_owned()),
                &guests,
                &forwarders,
                &hle,
            ),
            Err(ExportResolveFailure::NotFound)
        );

        // 9. Self-cycle and 2-hop cycle rejection
        assert_eq!(
            resolve_runtime_export(
                ExportLookupStart::Guest(&rec_a),
                &ForwardedSymbol::Name("SelfCycle".to_owned()),
                &guests,
                &forwarders,
                &hle,
            ),
            Err(ExportResolveFailure::CycleDetected)
        );
        assert_eq!(
            resolve_runtime_export(
                ExportLookupStart::Guest(&rec_a),
                &ForwardedSymbol::Name("TwoHopCycle".to_owned()),
                &guests,
                &forwarders,
                &hle,
            ),
            Err(ExportResolveFailure::CycleDetected)
        );
    }

    #[test]
    fn forwarder_depth_cap_16_allows_16_hops_and_rejects_17() {
        let mut guests = Vec::new();
        for idx in 0..=17usize {
            let target = if idx == 17 {
                ExportTarget::LocalRva(0x1444)
            } else {
                ExportTarget::Forwarded {
                    dll: format!("hop{}.dll", idx + 1),
                    symbol: ForwardedSymbol::Name("Step".to_owned()),
                }
            };
            guests.push(Arc::new(GuestModuleExportRecord {
                base_addr: 0x7000_0000 + (idx as u64) * 0x10_0000,
                image_size: 0x10_000,
                module_name: format!("hop{idx}.dll"),
                exports: Some(ExportDirectory {
                    characteristics: 0,
                    time_date_stamp: 0,
                    major_version: 0,
                    minor_version: 0,
                    dll_name: format!("hop{idx}.dll"),
                    ordinal_base: 1,
                    number_of_functions: 1,
                    number_of_names: 1,
                    entries: vec![ExportEntry {
                        ordinal: 1,
                        name: Some("Step".to_owned()),
                        aliases: Vec::new(),
                        target,
                    }],
                }),
            }));
        }

        let forwarders = BTreeMap::new();
        let hle = MockHleLookup::new();

        let ok_16 = resolve_runtime_export(
            ExportLookupStart::Guest(&guests[1]),
            &ForwardedSymbol::Name("Step".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect("16 forwarder hops must succeed");
        assert_eq!(ok_16.hops(), MAX_EXPORT_FORWARD_DEPTH);
        assert_eq!(ok_16.address(), guests[17].base_addr + 0x1444);

        let err_17 = resolve_runtime_export(
            ExportLookupStart::Guest(&guests[0]),
            &ForwardedSymbol::Name("Step".to_owned()),
            &guests,
            &forwarders,
            &hle,
        )
        .expect_err("17 forwarder hops must fail depth cap");
        assert_eq!(err_17, ExportResolveFailure::DepthExceeded);

        // Mixed boundary: 15 guest hops + 1 HLE forwarder hop (kernel32 -> ntdll) = 16 succeeds;
        // 16 guest hops + 1 HLE forwarder hop = 17 fails DepthExceeded.
        let synthetic_fwds = build_synthetic_hle_forward_dirs();
        let mut mixed_guests = Vec::new();
        for idx in 0..=16usize {
            let target = if idx == 16 {
                ExportTarget::Forwarded {
                    dll: "KERNEL32".to_owned(),
                    symbol: ForwardedSymbol::Name("EnterCriticalSection".to_owned()),
                }
            } else {
                ExportTarget::Forwarded {
                    dll: format!("mix{}.dll", idx + 1),
                    symbol: ForwardedSymbol::Name("Go".to_owned()),
                }
            };
            mixed_guests.push(Arc::new(GuestModuleExportRecord {
                base_addr: 0x7100_0000 + (idx as u64) * 0x10_0000,
                image_size: 0x10_000,
                module_name: format!("mix{idx}.dll"),
                exports: Some(ExportDirectory {
                    characteristics: 0,
                    time_date_stamp: 0,
                    major_version: 0,
                    minor_version: 0,
                    dll_name: format!("mix{idx}.dll"),
                    ordinal_base: 1,
                    number_of_functions: 1,
                    number_of_names: 1,
                    entries: vec![ExportEntry {
                        ordinal: 1,
                        name: Some("Go".to_owned()),
                        aliases: Vec::new(),
                        target,
                    }],
                }),
            }));
        }
        let mixed_ok_16 = resolve_runtime_export(
            ExportLookupStart::Guest(&mixed_guests[2]),
            &ForwardedSymbol::Name("Go".to_owned()),
            &mixed_guests,
            &synthetic_fwds,
            &hle,
        )
        .expect("14 guest + 2 HLE hops (= 16) must succeed");
        assert_eq!(mixed_ok_16.hops(), MAX_EXPORT_FORWARD_DEPTH);
        assert_eq!(mixed_ok_16.address(), 0x7FFF_3000);

        let mixed_err_17 = resolve_runtime_export(
            ExportLookupStart::Guest(&mixed_guests[1]),
            &ForwardedSymbol::Name("Go".to_owned()),
            &mixed_guests,
            &synthetic_fwds,
            &hle,
        )
        .expect_err("15 guest + 2 HLE hops (= 17) must exceed depth cap");
        assert_eq!(mixed_err_17, ExportResolveFailure::DepthExceeded);
    }

    #[test]
    fn get_module_debug_id_strips_pdb_directory_prefix_and_preserves_guid_key() {
        let mut b = RdataBuilder::new(0x2000, 0x600);
        let guid = [
            0x81, 0x0F, 0x95, 0x63, 0xB0, 0x9A, 0x4D, 0x40, 0x85, 0xC9, 0xB5, 0xF1, 0x7E, 0x1E,
            0xB5, 0x4E,
        ];
        let mut rsds = Vec::new();
        rsds.extend_from_slice(&CODEVIEW_RSDS_SIGNATURE);
        rsds.extend_from_slice(&guid);
        rsds.extend_from_slice(&7u32.to_le_bytes());
        rsds.extend_from_slice(br"C:\Users\SecretUser\private_repo\target\release\plugin_core.pdb");
        rsds.push(0);
        let (rsds_va, rsds_file) = b.push_bytes(&rsds);
        b.align4();

        let (dir_off, dir_va) = b.push_zeroed(IMAGE_DEBUG_DIRECTORY_SIZE);
        write_u32(&mut b.buf, dir_off + 12, IMAGE_DEBUG_TYPE_CODEVIEW);
        write_u32(&mut b.buf, dir_off + 16, rsds.len() as u32);
        write_u32(&mut b.buf, dir_off + 20, rsds_va);
        write_u32(&mut b.buf, dir_off + 24, rsds_file);

        let pe_bytes = build_pe64_with_rdata(
            &b.buf,
            None,
            Some(DataDirectory {
                virtual_address: dir_va,
                size: IMAGE_DEBUG_DIRECTORY_SIZE as u32,
            }),
        );
        let pe = Pe64Image::parse(&pe_bytes).unwrap();

        let id_raw = get_module_debug_id(&pe_bytes, &pe).expect("debug id present");
        assert_eq!(id_raw.pdb_basename, "plugin_core.pdb");
        assert!(!id_raw.pdb_basename.contains("SecretUser"));
        assert!(!id_raw.pdb_basename.contains('\\'));
        assert!(!id_raw.pdb_basename.contains('/'));
        assert_eq!(id_raw.guid_string, "{63950F81-9AB0-404D-85C9-B5F17E1EB54E}");
        assert_eq!(
            id_raw.symbol_server_key,
            "63950F819AB0404D85C9B5F17E1EB54E7"
        );
        assert_eq!(id_raw.age, 7);

        let mapped = pe.map_image_buffer(&pe_bytes, None).unwrap();
        let id_mapped = get_module_debug_id_from_mapped(&mapped, &pe).expect("mapped debug id");
        assert_eq!(id_mapped, id_raw);
    }

    #[test]
    fn resolve_runtime_export_covers_xinput_d3dcompiler_version_and_bcrypt_os_ext() {
        let forwarders = build_synthetic_hle_forward_dirs();
        let guests = Vec::new();
        let mut hle = MockHleLookup::new();
        for dll in [
            "xinput1_4.dll",
            "xinput1_3.dll",
            "xinput9_1_0.dll",
            "d3dcompiler_47.dll",
            "d3dcompiler_46.dll",
            "d3dcompiler_43.dll",
            "version.dll",
            "bcrypt.dll",
            "bcryptprimitives.dll",
            "crypt32.dll",
            "shlwapi.dll",
            "shell32.dll",
            "dwmapi.dll",
            "uxtheme.dll",
            "winhttp.dll",
            "comctl32.dll",
            "comdlg32.dll",
            "imm32.dll",
            "user32.dll",
            "dcomp.dll",
            "ntdll.dll",
            "gdi32.dll",
            "msvcrt.dll",
            "setupapi.dll",
            "winmm.dll",
        ] {
            hle.synthetic_dlls.insert(dll.to_owned());
        }

        let cases = [
            ("xinput1_4.dll", "XInputGetState"),
            ("xinput1_3.dll", "XInputEnable"),
            ("xinput9_1_0.dll", "XInputGetBatteryInformation"),
            ("d3dcompiler_47.dll", "D3DReflect"),
            ("d3dcompiler_46.dll", "D3DStripShader"),
            ("d3dcompiler_43.dll", "D3DCreateBlob"),
            ("version.dll", "GetFileVersionInfoSizeW"),
            ("version.dll", "GetFileVersionInfoW"),
            ("version.dll", "VerQueryValueW"),
            ("bcrypt.dll", "BCryptOpenAlgorithmProvider"),
            ("bcrypt.dll", "BCryptHashData"),
            ("bcrypt.dll", "BCryptDuplicateHash"),
            ("bcrypt.dll", "BCryptHash"),
            ("bcrypt.dll", "BCryptExportKey"),
            ("bcrypt.dll", "BCryptImportKey"),
            ("bcrypt.dll", "BCryptGenerateKeyPair"),
            ("bcrypt.dll", "BCryptFinalizeKeyPair"),
            ("bcrypt.dll", "BCryptImportKeyPair"),
            ("bcrypt.dll", "BCryptSignHash"),
            ("bcrypt.dll", "BCryptVerifySignature"),
            ("bcrypt.dll", "BCryptSecretAgreement"),
            ("bcrypt.dll", "BCryptDeriveKey"),
            ("bcrypt.dll", "BCryptDestroySecret"),
            ("bcrypt.dll", "BCryptKeyDerivation"),
            ("bcrypt.dll", "BCryptDeriveKeyCapi"),
            ("bcrypt.dll", "BCryptCloseAlgorithmProvider"),
            ("bcryptprimitives.dll", "ProcessPrng"),
            ("crypt32.dll", "CryptProtectData"),
            ("crypt32.dll", "CryptUnprotectData"),
            ("crypt32.dll", "CryptHashPublicKeyInfo"),
            ("crypt32.dll", "CertEnumCertificatesInStore"),
            ("shlwapi.dll", "PathCanonicalizeW"),
            ("shlwapi.dll", "PathMatchSpecW"),
            ("shlwapi.dll", "StrCmpLogicalW"),
            ("shlwapi.dll", "UrlCombineW"),
            ("shlwapi.dll", "SHCreateMemStream"),
            ("shell32.dll", "SHGetKnownFolderPath"),
            ("shell32.dll", "SHGetFolderPathA"),
            ("shell32.dll", "SHGetSpecialFolderPathW"),
            ("shell32.dll", "CommandLineToArgvW"),
            ("shell32.dll", "SHGetFileInfoW"),
            ("shell32.dll", "ShellExecuteExW"),
            ("dwmapi.dll", "DwmIsCompositionEnabled"),
            ("dwmapi.dll", "DwmGetWindowAttribute"),
            ("dwmapi.dll", "DwmExtendFrameIntoClientArea"),
            ("dwmapi.dll", "DwmFlush"),
            ("dwmapi.dll", "DwmGetColorizationColor"),
            ("uxtheme.dll", "OpenThemeDataForDpi"),
            ("uxtheme.dll", "GetThemePartSize"),
            ("uxtheme.dll", "GetThemeColor"),
            ("uxtheme.dll", "GetThemeSysColor"),
            ("uxtheme.dll", "SetPreferredAppMode"),
            ("winhttp.dll", "WinHttpCreateUrl"),
            ("winhttp.dll", "WinHttpWriteData"),
            ("winhttp.dll", "WinHttpSendRequest"),
            ("winhttp.dll", "WinHttpReceiveResponse"),
            ("winhttp.dll", "WinHttpQueryHeaders"),
            ("comctl32.dll", "InitCommonControlsEx"),
            ("comctl32.dll", "SetWindowSubclass"),
            ("comctl32.dll", "ImageList_Create"),
            ("comctl32.dll", "TaskDialogIndirect"),
            ("comctl32.dll", "DllGetVersion"),
            ("comdlg32.dll", "GetOpenFileNameW"),
            ("comdlg32.dll", "ChooseColorW"),
            ("comdlg32.dll", "PrintDlgExW"),
            ("comdlg32.dll", "CommDlgExtendedError"),
            ("imm32.dll", "ImmCreateContext"),
            ("imm32.dll", "ImmGetCompositionStringA"),
            ("imm32.dll", "ImmGetDefaultIMEWnd"),
            ("imm32.dll", "ImmIsIME"),
            ("user32.dll", "GetClipboardOwner"),
            ("user32.dll", "GetClipboardFormatNameW"),
            ("user32.dll", "CountClipboardFormats"),
            ("user32.dll", "GetPriorityClipboardFormat"),
            ("user32.dll", "AddClipboardFormatListener"),
            ("ntdll.dll", "RtlVerifyVersionInfo"),
            ("user32.dll", "CreateIcon"),
            ("user32.dll", "InvalidateRect"),
            ("user32.dll", "AdjustWindowRectExForDpi"),
            ("user32.dll", "EnableNonClientDpiScaling"),
            ("dwmapi.dll", "DwmGetCompositionTimingInfo"),
            ("dcomp.dll", "DCompositionCreateDevice2"),
            ("gdi32.dll", "CreateFontW"),
            ("msvcrt.dll", "_itoa"),
            ("msvcrt.dll", "_wstat"),
            ("winmm.dll", "waveOutOpen"),
            ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailA"),
        ];

        for (dll, sym) in cases {
            let resolved = resolve_runtime_export(
                ExportLookupStart::SyntheticHle(dll),
                &ForwardedSymbol::Name(sym.to_owned()),
                &guests,
                &forwarders,
                &hle,
            )
            .unwrap_or_else(|e| panic!("resolve_runtime_export({dll}!{sym}) failed: {e:?}"));
            let expected = al_hle::win64_os_ext::lookup_win64_os_export(dll, sym)
                .unwrap_or_else(|| panic!("lookup_win64_os_export({dll}!{sym}) returned None"));
            assert_eq!(resolved.address(), expected);
            assert_ne!(resolved.address(), 0);
            assert_eq!(resolved.hops(), 0);
        }
    }
}
