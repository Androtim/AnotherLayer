//! Cross-platform dynamic multi-DLL lifecycle registry (`LoadLibrary`,
//! `FreeLibrary`, `GetModuleHandle`, `GetProcAddress`, API-Set normalization,
//! cycle-safe dependency graph loading, `DLL_PROCESS_ATTACH`/`DETACH` ordering,
//! and `.pdata` unwind-table cleanup).
//!
//! Pure safe Rust (`unsafe`-free) so every edge case (diamond graphs, circular
//! imports, mixed-case/trailing-dot/path lookups, failed `DllMain` rollback,
//! refcount underflow, and dangling `.pdata` entries after `FreeLibrary`) can be
//! verified deterministically across Windows, Linux, and macOS.

use crate::export_forwarder::{
    resolve_runtime_export_detailed, ExportLookupStart, ExportResolveError,
    GuestModuleExportRecord, HleExportLookup, ResolvedRuntimeExport,
};
use crate::seh_unwind::SharedFunctionTableRegistry;
use al_loader::debug_exports::{ExportDirectory, ForwardedSymbol};
use al_loader::{canonical_module_name, is_api_set_name, normalize_dll_name, RuntimeFunction};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// `DllMain` reason code passed when a DLL is first attached to the process.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DllMain` reason code passed when a DLL is detached on `FreeLibrary` or process exit.
pub const DLL_PROCESS_DETACH: u32 = 0;

/// Metadata describing a guest PE64 module to be loaded into [`ModuleLifecycleRegistry`].
#[derive(Debug, Clone)]
pub struct ModuleImageSpec {
    pub base_addr: u64,
    pub image_size: u64,
    pub module_name: String,
    pub guest_path: String,
    pub is_primary_exe: bool,
    pub is_dll: bool,
    pub dont_resolve: bool,
    /// Names of eager import DLLs required before this module finishes attaching.
    pub imports: Vec<String>,
    /// Optional PE64 export directory (used by `get_proc_address` / forwarders).
    pub exports: Option<ExportDirectory>,
    /// `.pdata` `RUNTIME_FUNCTION` records registered while this module is loaded.
    pub pdata: Vec<RuntimeFunction>,
}

/// Lifecycle notification emitted during load/unload transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifecycleCallbackEvent {
    pub base_addr: u64,
    pub module_name: String,
    /// `DLL_PROCESS_ATTACH` (`1`) or `DLL_PROCESS_DETACH` (`0`).
    pub reason: u32,
}

/// Structured error returned by [`ModuleLifecycleRegistry`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModuleLifecycleError {
    EmptyName,
    InvalidHandle,
    ModuleNotFound { name: String },
    DllInitFailed { module_name: String },
    BaseAddressConflict { base_addr: u64 },
}

/// Live record owned by [`ModuleLifecycleRegistry`].
#[derive(Debug, Clone)]
struct LoadedModuleEntry {
    base_addr: u64,
    module_name: String,
    normalized_name: String,
    normalized_guest_path: String,
    export_dll_norm: Option<String>,
    is_primary_exe: bool,
    is_dll: bool,
    dont_resolve: bool,
    ref_count: u32,
    /// Direct dependency module bases acquired while loading this module.
    dependencies: Vec<u64>,
    /// Monotonic sequence number assigned when `DLL_PROCESS_ATTACH` runs.
    attach_seq: u64,
    attached: bool,
    export_record: Arc<GuestModuleExportRecord>,
}

/// Normalizes a Win32/POSIX module path or filename for case-insensitive lookup.
///
/// - Collapses `.` and `..` path segments.
/// - Converts `/` to `\`.
/// - Strips trailing spaces and lowercases ASCII characters.
/// - Returns `(normalized_full_path, normalized_basename, has_dir_prefix, is_system_dir)`.
#[must_use]
pub fn normalize_module_query(raw_name: &str) -> (String, String, bool, bool) {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return (String::new(), String::new(), false, false);
    }
    let slashed = trimmed.replace('/', "\\");
    let has_dir = slashed.contains('\\')
        || (slashed.len() >= 2
            && slashed.as_bytes()[0].is_ascii_alphabetic()
            && slashed.as_bytes()[1] == b':');

    let (drive_prefix, rest) = if slashed.len() >= 2
        && slashed.as_bytes()[0].is_ascii_alphabetic()
        && slashed.as_bytes()[1] == b':'
    {
        (slashed[..2].to_ascii_lowercase(), &slashed[2..])
    } else {
        (String::new(), slashed.as_str())
    };
    let leading_sep = rest.starts_with('\\');
    let mut parts: Vec<String> = Vec::new();
    for seg in rest.split('\\') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            let _ = parts.pop();
            continue;
        }
        parts.push(seg.to_ascii_lowercase());
    }

    let raw_base = parts.last().cloned().unwrap_or_default();
    let norm_base = normalize_dll_name(&raw_base);

    let full = if !parts.is_empty() {
        let mut out_parts = parts;
        if let Some(last) = out_parts.last_mut() {
            *last = norm_base.clone();
        }
        let joined = out_parts.join("\\");
        if !drive_prefix.is_empty() {
            if leading_sep {
                format!("{drive_prefix}\\{joined}")
            } else {
                format!("{drive_prefix}{joined}")
            }
        } else if leading_sep {
            format!("\\{joined}")
        } else {
            joined
        }
    } else if !drive_prefix.is_empty() {
        if leading_sep {
            format!("{drive_prefix}\\")
        } else {
            drive_prefix
        }
    } else {
        String::new()
    };

    let full_lower = full.to_ascii_lowercase();
    let is_sys_dir = full_lower.starts_with("c:\\windows\\system32\\")
        || full_lower.starts_with("c:\\windows\\syswow64\\")
        || full_lower.starts_with("\\windows\\system32\\")
        || full_lower.starts_with("windows\\system32\\");

    (full, norm_base, has_dir, is_sys_dir)
}

/// Maximum nested eager import depth permitted by [`ModuleLifecycleRegistry::load_library`].
pub const MAX_MODULE_IMPORT_DEPTH: usize = 128;

/// Deterministic, cycle-safe multi-DLL lifecycle manager integrated with
/// [`SharedFunctionTableRegistry`] for automatic `.pdata` registration and cleanup.
#[derive(Debug)]
pub struct ModuleLifecycleRegistry {
    modules: BTreeMap<u64, LoadedModuleEntry>,
    /// Modules currently mid-load (allocated and resolving imports) to break import cycles safely.
    in_progress: BTreeMap<String, u64>,
    next_attach_seq: u64,
    pdata_registry: SharedFunctionTableRegistry,
    events: Vec<LifecycleCallbackEvent>,
}

impl Default for ModuleLifecycleRegistry {
    fn default() -> Self {
        Self::with_pdata_registry(SharedFunctionTableRegistry::new())
    }
}

impl ModuleLifecycleRegistry {
    /// Creates an empty registry with its own [`SharedFunctionTableRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty registry wired to an existing [`SharedFunctionTableRegistry`].
    #[must_use]
    pub fn with_pdata_registry(pdata_registry: SharedFunctionTableRegistry) -> Self {
        Self {
            modules: BTreeMap::new(),
            in_progress: BTreeMap::new(),
            next_attach_seq: 1,
            pdata_registry,
            events: Vec::new(),
        }
    }

    /// Borrows the backing `.pdata` unwind-table registry.
    #[must_use]
    pub const fn pdata_registry(&self) -> &SharedFunctionTableRegistry {
        &self.pdata_registry
    }

    /// Returns all recorded `DLL_PROCESS_ATTACH` / `DLL_PROCESS_DETACH` lifecycle events.
    #[must_use]
    pub fn events(&self) -> &[LifecycleCallbackEvent] {
        &self.events
    }

    /// Clears recorded lifecycle events.
    pub fn clear_events(&mut self) {
        self.events.clear();
    }

    /// Number of currently loaded modules.
    #[must_use]
    pub fn loaded_count(&self) -> usize {
        self.modules.len()
    }

    /// Returns the current reference count of a loaded module, if present.
    #[must_use]
    pub fn ref_count(&self, base_addr: u64) -> Option<u32> {
        self.modules.get(&base_addr).map(|m| m.ref_count)
    }

    /// Returns the module bases currently held as direct dependencies by `base_addr`.
    #[must_use]
    pub fn dependencies_of(&self, base_addr: u64) -> Option<&[u64]> {
        self.modules
            .get(&base_addr)
            .map(|m| m.dependencies.as_slice())
    }

    /// Looks up a loaded module by name without bumping its reference count.
    #[must_use]
    pub fn get_module_handle(&self, raw_name: &str) -> Option<u64> {
        self.find_module_base(raw_name)
    }

    /// Snapshots export records for all currently loaded modules.
    #[must_use]
    pub fn snapshot_export_records(&self) -> Vec<Arc<GuestModuleExportRecord>> {
        self.modules
            .values()
            .map(|m| Arc::clone(&m.export_record))
            .collect()
    }

    /// Loads `raw_name` (or bumps its reference count if already loaded), recursively
    /// resolving eager imports with cycle safety and invoking `on_dll_main(spec, reason)`
    /// in dependency-first `DLL_PROCESS_ATTACH` order.
    ///
    /// Returns the loaded module's `base_addr` on success. On `DllMain(ATTACH)` returning
    /// `false`, cleanly unregisters `.pdata`, decrements acquired dependencies in reverse
    /// order, and removes the module entry.
    pub fn load_library<L, D>(
        &mut self,
        raw_name: &str,
        mut resolve_image: L,
        mut on_dll_main: D,
    ) -> Result<u64, ModuleLifecycleError>
    where
        L: FnMut(&str) -> Option<ModuleImageSpec>,
        D: FnMut(u64, &str, u32) -> bool,
    {
        self.load_library_inner(raw_name, &mut resolve_image, &mut on_dll_main, false, 0)
            .map(|(base, _)| base)
    }

    fn load_library_inner<L, D>(
        &mut self,
        raw_name: &str,
        resolve_image: &mut L,
        on_dll_main: &mut D,
        is_dep_edge: bool,
        depth: usize,
    ) -> Result<(u64, bool), ModuleLifecycleError>
    where
        L: FnMut(&str) -> Option<ModuleImageSpec>,
        D: FnMut(u64, &str, u32) -> bool,
    {
        let (norm_full, norm_base, _has_dir, _is_sys_dir) = normalize_module_query(raw_name);
        if norm_base.is_empty() {
            return Err(ModuleLifecycleError::EmptyName);
        }
        if depth > MAX_MODULE_IMPORT_DEPTH {
            return Err(ModuleLifecycleError::DllInitFailed {
                module_name: raw_name.trim().to_owned(),
            });
        }

        // Fast path: already loaded.
        if let Some(existing) = self.find_module_base(raw_name) {
            let mut bumped = false;
            let is_active_cycle = self.in_progress.values().any(|&b| b == existing);
            if let Some(entry) = self.modules.get_mut(&existing) {
                if !entry.is_primary_exe && !(is_dep_edge && is_active_cycle) {
                    entry.ref_count = entry.ref_count.saturating_add(1);
                    bumped = true;
                }
            }
            return Ok((existing, bumped));
        }

        // Cycle path: module is already mid-load in the active DFS chain.
        // Return its base address so circular imports (A <-> B) resolve cleanly without
        // deadlocking or duplicating the image, matching Windows loader behavior.
        let canonical_key = if is_api_set_name(&norm_base) {
            canonical_module_name(&norm_base)
        } else {
            norm_base.clone()
        };
        if let Some(&active_base) = self
            .in_progress
            .get(&norm_full)
            .or_else(|| self.in_progress.get(&norm_base))
            .or_else(|| self.in_progress.get(&canonical_key))
        {
            let mut bumped = false;
            if let Some(entry) = self.modules.get_mut(&active_base) {
                if !entry.is_primary_exe && !is_dep_edge {
                    entry.ref_count = entry.ref_count.saturating_add(1);
                    bumped = true;
                }
            }
            return Ok((active_base, bumped));
        }

        let spec = resolve_image(raw_name)
            .or_else(|| resolve_image(&norm_base))
            .or_else(|| {
                if canonical_key != norm_base {
                    resolve_image(&canonical_key)
                } else {
                    None
                }
            })
            .ok_or_else(|| ModuleLifecycleError::ModuleNotFound {
                name: raw_name.trim().to_owned(),
            })?;

        if spec.base_addr == 0 {
            return Err(ModuleLifecycleError::InvalidHandle);
        }
        if self.modules.contains_key(&spec.base_addr) {
            return Err(ModuleLifecycleError::BaseAddressConflict {
                base_addr: spec.base_addr,
            });
        }

        let (spec_full, spec_base_norm, _, _) = normalize_module_query(&spec.guest_path);
        let mod_name_norm = normalize_module_query(&spec.module_name).1;
        let resolved_norm_name = if !mod_name_norm.is_empty() {
            mod_name_norm
        } else if !spec_base_norm.is_empty() {
            spec_base_norm
        } else {
            norm_base.clone()
        };
        let export_dll_norm = spec
            .exports
            .as_ref()
            .map(|e| e.dll_name.trim())
            .filter(|s| !s.is_empty())
            .map(normalize_dll_name);

        let base_addr = spec.base_addr;
        let export_record = Arc::new(GuestModuleExportRecord {
            base_addr,
            image_size: spec.image_size,
            module_name: spec.module_name.clone(),
            exports: spec.exports.clone(),
        });

        // Register `.pdata` immediately before resolving imports/running DllMain so exceptions
        // thrown during initialization can unwind cleanly.
        if !spec.pdata.is_empty() {
            self.pdata_registry
                .register_image_table(base_addr, spec.image_size, &spec.pdata);
        }

        self.modules.insert(
            base_addr,
            LoadedModuleEntry {
                base_addr,
                module_name: spec.module_name.clone(),
                normalized_name: resolved_norm_name.clone(),
                normalized_guest_path: spec_full.clone(),
                export_dll_norm: export_dll_norm.clone(),
                is_primary_exe: spec.is_primary_exe,
                is_dll: spec.is_dll,
                dont_resolve: spec.dont_resolve,
                ref_count: 1,
                dependencies: Vec::new(),
                attach_seq: 0,
                attached: false,
                export_record,
            },
        );

        let mut guard_keys = vec![norm_base.clone(), resolved_norm_name.clone()];
        if !norm_full.is_empty() && !guard_keys.contains(&norm_full) {
            guard_keys.push(norm_full);
        }
        if !spec_full.is_empty() && !guard_keys.contains(&spec_full) {
            guard_keys.push(spec_full);
        }
        if canonical_key != norm_base && !guard_keys.contains(&canonical_key) {
            guard_keys.push(canonical_key);
        }
        if let Some(ref exp_norm) = export_dll_norm {
            if !guard_keys.contains(exp_norm) {
                guard_keys.push(exp_norm.clone());
            }
        }
        for key in &guard_keys {
            self.in_progress.entry(key.clone()).or_insert(base_addr);
        }

        // Resolve and attach dependencies first (post-order DFS = dependency-first attach).
        let mut acquired_deps: Vec<u64> = Vec::new();
        if !spec.dont_resolve {
            for imp in &spec.imports {
                let dep_res =
                    self.load_library_inner(imp, resolve_image, on_dll_main, true, depth + 1);
                match dep_res {
                    Ok((dep_base, ref_acquired)) => {
                        if dep_base != base_addr && !acquired_deps.contains(&dep_base) {
                            if ref_acquired {
                                acquired_deps.push(dep_base);
                            }
                        } else if dep_base != base_addr && ref_acquired {
                            // Deduplicate repeated imports of the same dependency from one DLL.
                            if let Some(dep_entry) = self.modules.get_mut(&dep_base) {
                                if !dep_entry.is_primary_exe && dep_entry.ref_count > 1 {
                                    dep_entry.ref_count -= 1;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        // Roll back acquired deps and remove this partially initialized module.
                        self.rollback_failed_load(
                            base_addr,
                            &guard_keys,
                            &acquired_deps,
                            on_dll_main,
                        );
                        return Err(err);
                    }
                }
            }
        }

        if let Some(entry) = self.modules.get_mut(&base_addr) {
            entry.dependencies = acquired_deps.clone();
        }

        // Remove in-progress guards now that the dependency graph for this module is bound.
        for key in &guard_keys {
            if self.in_progress.get(key) == Some(&base_addr) {
                self.in_progress.remove(key);
            }
        }

        // Run DllMain(DLL_PROCESS_ATTACH) only after dependencies have finished attaching.
        if spec.is_dll && !spec.dont_resolve {
            let ok = on_dll_main(base_addr, &spec.module_name, DLL_PROCESS_ATTACH);
            self.events.push(LifecycleCallbackEvent {
                base_addr,
                module_name: spec.module_name.clone(),
                reason: DLL_PROCESS_ATTACH,
            });
            if !ok {
                self.rollback_failed_load(base_addr, &[], &acquired_deps, on_dll_main);
                return Err(ModuleLifecycleError::DllInitFailed {
                    module_name: spec.module_name,
                });
            }
            if let Some(entry) = self.modules.get_mut(&base_addr) {
                entry.attached = true;
                entry.attach_seq = self.next_attach_seq;
                self.next_attach_seq = self.next_attach_seq.saturating_add(1);
            }
        } else if let Some(entry) = self.modules.get_mut(&base_addr) {
            entry.attach_seq = self.next_attach_seq;
            self.next_attach_seq = self.next_attach_seq.saturating_add(1);
        }

        Ok((base_addr, true))
    }

    fn rollback_failed_load<D>(
        &mut self,
        base_addr: u64,
        guard_keys: &[String],
        acquired_deps: &[u64],
        on_dll_main: &mut D,
    ) where
        D: FnMut(u64, &str, u32) -> bool,
    {
        for key in guard_keys {
            if self.in_progress.get(key) == Some(&base_addr) {
                self.in_progress.remove(key);
            }
        }
        let _ = self.pdata_registry.unregister_image_table(base_addr);
        self.modules.remove(&base_addr);

        for &dep_base in acquired_deps.iter().rev() {
            if self.in_progress.values().any(|&b| b == dep_base) {
                continue;
            }
            let _ = self.free_library(dep_base, |b, n, r| {
                let _ = on_dll_main(b, n, r);
            });
        }
    }

    /// Decrements a module's reference count; when it reaches `0`, invokes
    /// `DLL_PROCESS_DETACH`, unregisters `.pdata` entries, unmaps the module, and
    /// recursively releases its dependencies in reverse order.
    ///
    /// Returns `Ok(true)` if the module was actually unloaded, `Ok(false)` if it remained
    /// resident (refcount > 0 or primary EXE), or an error for null/unknown handles.
    pub fn free_library<D>(
        &mut self,
        base_addr: u64,
        mut on_dll_detach: D,
    ) -> Result<bool, ModuleLifecycleError>
    where
        D: FnMut(u64, &str, u32),
    {
        if base_addr == 0 {
            return Err(ModuleLifecycleError::InvalidHandle);
        }
        let mut unloaded_target = false;
        let mut worklist = vec![(base_addr, true)];
        let mut detached_bases = BTreeSet::new();

        while let Some((cur_base, is_root)) = worklist.pop() {
            let action = {
                let Some(entry) = self.modules.get_mut(&cur_base) else {
                    if is_root {
                        return Err(ModuleLifecycleError::ModuleNotFound {
                            name: format!("0x{cur_base:016x}"),
                        });
                    }
                    continue;
                };
                if entry.is_primary_exe {
                    if is_root {
                        return Ok(false);
                    }
                    continue;
                }
                if entry.ref_count > 1 {
                    entry.ref_count -= 1;
                    None
                } else {
                    entry.ref_count = 0;
                    Some(())
                }
            };

            if action.is_none() {
                continue;
            }

            if !detached_bases.insert(cur_base) {
                continue;
            }

            let removed = self.modules.remove(&cur_base);
            if let Some(entry) = removed {
                if is_root {
                    unloaded_target = true;
                }
                if entry.is_dll && !entry.dont_resolve && entry.attached {
                    on_dll_detach(entry.base_addr, &entry.module_name, DLL_PROCESS_DETACH);
                    self.events.push(LifecycleCallbackEvent {
                        base_addr: entry.base_addr,
                        module_name: entry.module_name.clone(),
                        reason: DLL_PROCESS_DETACH,
                    });
                }
                let _ = self.pdata_registry.unregister_image_table(entry.base_addr);

                // Push dependencies in forward order onto the LIFO worklist so they pop in
                // reverse dependency order.
                for dep_base in entry.dependencies {
                    if dep_base != cur_base && self.modules.contains_key(&dep_base) {
                        worklist.push((dep_base, false));
                    }
                }
            }
        }

        Ok(unloaded_target)
    }

    /// Detaches and unloads all non-primary DLLs in exact reverse `DLL_PROCESS_ATTACH`
    /// order, unregistering every `.pdata` table cleanly.
    pub fn detach_all<D>(&mut self, mut on_dll_detach: D)
    where
        D: FnMut(u64, &str, u32),
    {
        let mut order: Vec<(u64, u64)> = self
            .modules
            .values()
            .filter(|m| !m.is_primary_exe)
            .map(|m| (m.attach_seq, m.base_addr))
            .collect();
        order.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        for (_, base_addr) in order {
            if let Some(entry) = self.modules.remove(&base_addr) {
                if entry.is_dll && !entry.dont_resolve && entry.attached {
                    on_dll_detach(entry.base_addr, &entry.module_name, DLL_PROCESS_DETACH);
                    self.events.push(LifecycleCallbackEvent {
                        base_addr: entry.base_addr,
                        module_name: entry.module_name.clone(),
                        reason: DLL_PROCESS_DETACH,
                    });
                }
                let _ = self.pdata_registry.unregister_image_table(entry.base_addr);
            }
        }
    }

    /// Resolves an export by symbol name or ordinal across loaded modules, following
    /// forwarder chains with cycle and depth protection.
    pub fn get_proc_address<H: HleExportLookup + ?Sized>(
        &self,
        base_addr: u64,
        symbol: &ForwardedSymbol,
        synthetic_forwarders: &BTreeMap<String, ExportDirectory>,
        hle_lookup: &H,
    ) -> Result<ResolvedRuntimeExport, ExportResolveError> {
        let records = self.snapshot_export_records();
        let start_rec = records
            .iter()
            .map(Arc::as_ref)
            .find(|r| r.base_addr == base_addr)
            .ok_or(ExportResolveError::NotFound)?;
        resolve_runtime_export_detailed(
            ExportLookupStart::Guest(start_rec),
            symbol,
            &records,
            synthetic_forwarders,
            hle_lookup,
        )
    }

    fn find_module_base(&self, raw_name: &str) -> Option<u64> {
        let (norm_full, norm_base, has_dir, is_sys_dir) = normalize_module_query(raw_name);
        if norm_base.is_empty() {
            return None;
        }
        let api_canon = is_api_set_name(&norm_base).then(|| canonical_module_name(&norm_base));

        // 1. Exact normalized full path match.
        if let Some((&base, _)) = self.modules.iter().find(|(_, m)| {
            !m.normalized_guest_path.is_empty() && m.normalized_guest_path == norm_full
        }) {
            return Some(base);
        }

        // 2. Basename / export name / API-Set match when unqualified or targeting System32/SysWOW64.
        if !has_dir || is_sys_dir {
            if let Some((&base, _)) = self.modules.iter().find(|(_, m)| {
                m.normalized_name == norm_base
                    || m.export_dll_norm.as_deref() == Some(norm_base.as_str())
            }) {
                return Some(base);
            }
            if let Some(ref canon) = api_canon {
                if let Some((&base, _)) = self.modules.iter().find(|(_, m)| {
                    m.normalized_name == *canon
                        || m.export_dll_norm.as_deref() == Some(canon.as_str())
                }) {
                    return Some(base);
                }
            }
        }

        None
    }
}
