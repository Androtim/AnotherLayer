//! Pure-Rust Win64 ABI HLE exports for `kernel32.dll` / `kernelbase.dll` PE64 `.rsrc`
//! resource loading (`FindResourceA`, `FindResourceW`, `FindResourceExA`, `FindResourceExW`,
//! `LoadResource`, `SizeofResource`, `LockResource`, `FreeResource`, `EnumResourceNamesW`),
//! backed by [`al_loader::resources`] and per-module `.rsrc` registries.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/

use super::{default_os_ext, ERROR_INVALID_PARAMETER, ERROR_SUCCESS};
use al_core::{AlError, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_loader::resource_decoders::{
    decode_accelerator_table, decode_bitmap, parse_dialog_template, parse_group_icon,
    parse_icon_image_info, parse_menu_template, parse_string_table_entry, parse_version_info,
    string_table_location, DecodedAccelerator, DecodedBitmap, DialogTemplate, GroupIconDirectory,
    IconImageInfo, MenuTemplate, VersionInfo,
};
use al_loader::resources::{
    list_resources, list_resources_in_pe, read_resource_data, read_resource_data_in_pe,
    resource_directory as pe_resource_directory, ResourceId, LANG_EN_US, LANG_NEUTRAL,
    RT_ACCELERATOR, RT_BITMAP, RT_DIALOG, RT_GROUP_ICON, RT_ICON, RT_MENU, RT_STRING, RT_VERSION,
};
use al_loader::Pe64Image;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_RESOURCE_STR_LEN: usize = 1024;
const HRSRC_HANDLE_BASE: usize = 0x5253_0001;
const HGLOBAL_HANDLE_BASE: usize = 0x474C_0001;

/// Win32 error code when a module has no resource data or an invalid handle (`1812`).
pub const ERROR_RESOURCE_DATA_NOT_FOUND: u32 = 1812;
/// Win32 error code when the requested resource type is absent (`1813`).
pub const ERROR_RESOURCE_TYPE_NOT_FOUND: u32 = 1813;
/// Win32 error code when the requested resource name is absent (`1814`).
pub const ERROR_RESOURCE_NAME_NOT_FOUND: u32 = 1814;
/// Win32 error code when the requested resource language is absent (`1815`).
pub const ERROR_RESOURCE_LANG_NOT_FOUND: u32 = 1815;

static EMPTY_RESOURCE_SENTINEL: [u8; 1] = [0];

#[cfg(target_arch = "x86_64")]
type EnumResNameProcW = unsafe extern "win64" fn(usize, *const u16, *mut u16, isize) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type EnumResNameProcW = unsafe extern "system" fn(usize, *const u16, *mut u16, isize) -> i32;

/// Pre-parsed resource item used to construct or populate a [`ResourceDirectory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceDirectoryItem {
    pub res_type: ResourceId,
    pub res_name: ResourceId,
    pub language: u16,
    pub code_page: u32,
    pub data: Vec<u8>,
}

/// Pre-parsed `.rsrc` resource directory for a loaded PE64 module.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResourceDirectory {
    pub has_rsrc: bool,
    pub entries: Vec<ResourceDirectoryItem>,
}

impl ResourceDirectory {
    /// Parses a [`ResourceDirectory`] from raw on-disk PE64 file bytes via [`al_loader::resources`].
    pub fn from_pe_bytes(pe_bytes: &[u8]) -> Result<Self, AlError> {
        let pe = Pe64Image::parse(pe_bytes)?;
        let has_rsrc = pe_resource_directory(&pe).is_some();
        if !has_rsrc {
            return Ok(Self {
                has_rsrc: false,
                entries: Vec::new(),
            });
        }
        let listed = list_resources_in_pe(pe_bytes, &pe)?;
        let mut entries = Vec::with_capacity(listed.len());
        for entry in listed {
            let payload = read_resource_data_in_pe(pe_bytes, &pe, &entry.data)?;
            entries.push(ResourceDirectoryItem {
                res_type: entry.res_type,
                res_name: entry.res_name,
                language: entry.data.language,
                code_page: entry.data.code_page,
                data: payload.to_vec(),
            });
        }
        Ok(Self {
            has_rsrc: true,
            entries,
        })
    }

    /// Parses a [`ResourceDirectory`] from a flat mapped PE64 buffer via [`al_loader::resources`].
    pub fn from_mapped_image(
        image_bytes: &[u8],
        rsrc_rva: u32,
        rsrc_size: u32,
    ) -> Result<Self, AlError> {
        if rsrc_size == 0 {
            return Ok(Self {
                has_rsrc: false,
                entries: Vec::new(),
            });
        }
        let listed = list_resources(image_bytes, rsrc_rva, rsrc_size)?;
        let mut entries = Vec::with_capacity(listed.len());
        for entry in listed {
            let payload = read_resource_data(image_bytes, &entry.data)?;
            entries.push(ResourceDirectoryItem {
                res_type: entry.res_type,
                res_name: entry.res_name,
                language: entry.data.language,
                code_page: entry.data.code_page,
                data: payload.to_vec(),
            });
        }
        Ok(Self {
            has_rsrc: true,
            entries,
        })
    }

    /// Builds a [`ResourceDirectory`] directly from pre-parsed resource entries.
    #[must_use]
    pub fn from_entries(entries: Vec<ResourceDirectoryItem>) -> Self {
        Self {
            has_rsrc: true,
            entries,
        }
    }
}

#[derive(Debug)]
struct StoredResource {
    res_type: ResourceId,
    res_name: ResourceId,
    language: u16,
    #[allow(dead_code)]
    code_page: u32,
    payload: Box<[u8]>,
}

impl StoredResource {
    fn stable_ptr(&self) -> usize {
        if self.payload.is_empty() {
            EMPTY_RESOURCE_SENTINEL.as_ptr() as usize
        } else {
            self.payload.as_ptr() as usize
        }
    }

    fn byte_len(&self) -> u32 {
        u32::try_from(self.payload.len()).unwrap_or(u32::MAX)
    }
}

#[derive(Debug)]
struct ModuleRsrcTable {
    generation: u64,
    has_rsrc: bool,
    entries: Vec<StoredResource>,
}

#[derive(Debug, Clone, Copy)]
struct ResourceHandleEntry {
    module_key: usize,
    module_gen: u64,
    entry_index: usize,
    data_ptr: usize,
    data_len: u32,
}

#[derive(Debug)]
struct RsrcRegistry {
    next_generation: u64,
    next_hrsrc: usize,
    next_hglobal: usize,
    primary_hmodule: Option<usize>,
    modules: BTreeMap<usize, Arc<ModuleRsrcTable>>,
    hrsrc_map: BTreeMap<usize, ResourceHandleEntry>,
    hglobal_map: BTreeMap<usize, ResourceHandleEntry>,
    hrsrc_cache: BTreeMap<(u64, usize), usize>,
    hglobal_cache: BTreeMap<(u64, usize), usize>,
}

impl Default for RsrcRegistry {
    fn default() -> Self {
        Self {
            next_generation: 1,
            next_hrsrc: HRSRC_HANDLE_BASE,
            next_hglobal: HGLOBAL_HANDLE_BASE,
            primary_hmodule: None,
            modules: BTreeMap::new(),
            hrsrc_map: BTreeMap::new(),
            hglobal_map: BTreeMap::new(),
            hrsrc_cache: BTreeMap::new(),
            hglobal_cache: BTreeMap::new(),
        }
    }
}

impl RsrcRegistry {
    fn resolve_module(&self, h_module: usize) -> Option<(usize, &Arc<ModuleRsrcTable>)> {
        if h_module == 0 {
            if let Some(table) = self.modules.get(&0) {
                return Some((0, table));
            }
            if let Some(primary) = self.primary_hmodule {
                return self.modules.get(&primary).map(|t| (primary, t));
            }
            return None;
        }
        self.modules.get(&h_module).map(|t| (h_module, t))
    }

    fn prune_generation(&mut self, generation: u64) {
        self.hrsrc_map.retain(|_, v| v.module_gen != generation);
        self.hglobal_map.retain(|_, v| v.module_gen != generation);
        self.hrsrc_cache.retain(|&(g, _), _| g != generation);
        self.hglobal_cache.retain(|&(g, _), _| g != generation);
    }

    fn is_live_handle(&self, entry: &ResourceHandleEntry) -> bool {
        self.modules
            .get(&entry.module_key)
            .is_some_and(|m| m.generation == entry.module_gen)
    }

    fn alloc_hrsrc(&mut self, module_key: usize, entry_index: usize) -> Option<usize> {
        let table = self.modules.get(&module_key)?;
        let res = table.entries.get(entry_index)?;
        let key = (table.generation, entry_index);
        if let Some(&existing) = self.hrsrc_cache.get(&key) {
            return Some(existing);
        }
        let handle = self.next_hrsrc;
        self.next_hrsrc = self.next_hrsrc.checked_add(1)?;
        self.hrsrc_map.insert(
            handle,
            ResourceHandleEntry {
                module_key,
                module_gen: table.generation,
                entry_index,
                data_ptr: res.stable_ptr(),
                data_len: res.byte_len(),
            },
        );
        self.hrsrc_cache.insert(key, handle);
        Some(handle)
    }

    fn alloc_hglobal(&mut self, entry: ResourceHandleEntry) -> Option<usize> {
        let key = (entry.module_gen, entry.entry_index);
        if let Some(&existing) = self.hglobal_cache.get(&key) {
            return Some(existing);
        }
        let handle = self.next_hglobal;
        self.next_hglobal = self.next_hglobal.checked_add(1)?;
        self.hglobal_map.insert(handle, entry);
        self.hglobal_cache.insert(key, handle);
        Some(handle)
    }
}

/// Thread-safe per-instance state backing `kernel32.dll` / `kernelbase.dll` resource exports.
#[derive(Debug)]
pub struct Kernel32RsrcState {
    registry: RwLock<RsrcRegistry>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for Kernel32RsrcState {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernel32RsrcState {
    /// Creates an isolated `kernel32_rsrc` state with no registered module `.rsrc` tables.
    #[must_use]
    pub fn new() -> Self {
        Self {
            registry: RwLock::new(RsrcRegistry::default()),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(ERROR_SUCCESS),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for Win64 ABI HLE telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped [`FlightRecorder`] and `SetLastError` hooks.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Returns the most recent Win32 error recorded by this `kernel32_rsrc` state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(code);
        }
    }

    fn record_call(&self, symbol: &str, detail: String, error: u32) {
        let attached = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = attached.as_deref() {
            rec.record_hle_call(KERNEL32_DLL, symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            fields.insert(
                "error_code".to_owned(),
                TelemetryValue::U64(u64::from(error)),
            );
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.kernel32_rsrc",
                None,
                detail,
                fields,
            );
        }
    }

    /// Registers a pre-parsed [`ResourceDirectory`] under `hmodule` (`0` for primary image).
    pub fn register_directory(&self, hmodule: usize, dir: ResourceDirectory) -> usize {
        let stored: Vec<StoredResource> = dir
            .entries
            .into_iter()
            .map(|item| StoredResource {
                res_type: item.res_type,
                res_name: item.res_name,
                language: item.language,
                code_page: item.code_page,
                payload: item.data.into_boxed_slice(),
            })
            .collect();
        let count = stored.len();

        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let generation = reg.next_generation;
        reg.next_generation = reg.next_generation.wrapping_add(1).max(1);
        let table = Arc::new(ModuleRsrcTable {
            generation,
            has_rsrc: dir.has_rsrc,
            entries: stored,
        });
        if let Some(old) = reg.modules.insert(hmodule, table) {
            reg.prune_generation(old.generation);
        }
        count
    }

    /// Parses raw on-disk PE64 bytes via [`al_loader::resources`] and registers them under `hmodule`.
    pub fn register_pe_bytes(&self, hmodule: usize, pe_bytes: &[u8]) -> Result<usize, AlError> {
        let dir = ResourceDirectory::from_pe_bytes(pe_bytes)?;
        Ok(self.register_directory(hmodule, dir))
    }

    /// Parses a mapped PE64 `.rsrc` region via [`al_loader::resources`] and registers it under `hmodule`.
    pub fn register_mapped_image(
        &self,
        hmodule: usize,
        image_bytes: &[u8],
        rsrc_rva: u32,
        rsrc_size: u32,
    ) -> Result<usize, AlError> {
        let dir = ResourceDirectory::from_mapped_image(image_bytes, rsrc_rva, rsrc_size)?;
        Ok(self.register_directory(hmodule, dir))
    }

    /// Designates `hmodule` as the fallback target when `FindResource*` / `LoadResource` /
    /// `EnumResourceNamesW` is called with `hModule = 0`.
    pub fn set_primary_module(&self, hmodule: usize) {
        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.primary_hmodule = Some(hmodule);
    }

    /// Unregisters `hmodule` and invalidates its issued `HRSRC` / `HGLOBAL` handles.
    pub fn unregister_module(&self, hmodule: usize) -> bool {
        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if reg.primary_hmodule == Some(hmodule) {
            reg.primary_hmodule = None;
        }
        if let Some(old) = reg.modules.remove(&hmodule) {
            reg.prune_generation(old.generation);
            true
        } else {
            false
        }
    }

    /// Removes all registered modules and outstanding resource handles.
    pub fn clear(&self) {
        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *reg = RsrcRegistry::default();
    }

    /// `FindResourceExA(hModule, lpType, lpName, wLanguage)` implementation.
    ///
    /// # Safety
    /// `lp_type` and `lp_name` must be `INTRESOURCE` IDs (`1..=0xFFFF`) or readable
    /// NUL-terminated ANSI/UTF-8 strings.
    pub unsafe fn find_resource_ex_a(
        &self,
        h_module: usize,
        lp_type: *const u8,
        lp_name: *const u8,
        w_language: u16,
    ) -> usize {
        let res_type = match unsafe { parse_resource_id_a(lp_type) } {
            Ok(id) => id,
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    "FindResourceExA",
                    format!("FindResourceExA(hMod=0x{h_module:x}, invalid lpType) -> 0"),
                    err,
                );
                return 0;
            }
        };
        let res_name = match unsafe { parse_resource_id_a(lp_name) } {
            Ok(id) => id,
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    "FindResourceExA",
                    format!("FindResourceExA(hMod=0x{h_module:x}, invalid lpName) -> 0"),
                    err,
                );
                return 0;
            }
        };
        self.find_resource_common(
            "FindResourceExA",
            h_module,
            &res_type,
            &res_name,
            w_language,
        )
    }

    /// `FindResourceExW(hModule, lpType, lpName, wLanguage)` implementation.
    ///
    /// # Safety
    /// `lp_type` and `lp_name` must be `INTRESOURCE` IDs (`1..=0xFFFF`) or readable
    /// NUL-terminated UTF-16LE strings.
    pub unsafe fn find_resource_ex_w(
        &self,
        h_module: usize,
        lp_type: *const u16,
        lp_name: *const u16,
        w_language: u16,
    ) -> usize {
        let res_type = match unsafe { parse_resource_id_w(lp_type) } {
            Ok(id) => id,
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    "FindResourceExW",
                    format!("FindResourceExW(hMod=0x{h_module:x}, invalid lpType) -> 0"),
                    err,
                );
                return 0;
            }
        };
        let res_name = match unsafe { parse_resource_id_w(lp_name) } {
            Ok(id) => id,
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    "FindResourceExW",
                    format!("FindResourceExW(hMod=0x{h_module:x}, invalid lpName) -> 0"),
                    err,
                );
                return 0;
            }
        };
        self.find_resource_common(
            "FindResourceExW",
            h_module,
            &res_type,
            &res_name,
            w_language,
        )
    }

    fn find_resource_common(
        &self,
        symbol: &str,
        h_module: usize,
        res_type: &ResourceId,
        res_name: &ResourceId,
        w_language: u16,
    ) -> usize {
        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((module_key, table)) = reg.resolve_module(h_module) else {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                symbol,
                format!("{symbol}(hMod=0x{h_module:x}, type={res_type}, name={res_name}) -> 0 (no module)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return 0;
        };
        if !table.has_rsrc {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                symbol,
                format!("{symbol}(hMod=0x{h_module:x}, type={res_type}, name={res_name}) -> 0 (no .rsrc)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return 0;
        }

        let matched_idx = match select_entry_index(&table.entries, res_type, res_name, w_language) {
            Ok(idx) => idx,
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    symbol,
                    format!(
                        "{symbol}(hMod=0x{h_module:x}, type={res_type}, name={res_name}, lang=0x{w_language:04x}) -> 0 (err={err})"
                    ),
                    err,
                );
                return 0;
            }
        };

        let Some(hrsrc) = reg.alloc_hrsrc(module_key, matched_idx) else {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            return 0;
        };

        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            symbol,
            format!(
                "{symbol}(hMod=0x{h_module:x}, type={res_type}, name={res_name}, lang=0x{w_language:04x}) -> 0x{hrsrc:x}"
            ),
            ERROR_SUCCESS,
        );
        hrsrc
    }

    /// `LoadResource(hModule, hResInfo)` implementation.
    pub fn load_resource(&self, h_module: usize, h_res_info: usize) -> usize {
        if h_res_info == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "LoadResource",
                format!("LoadResource(hMod=0x{h_module:x}, hResInfo=0) -> 0"),
                ERROR_INVALID_PARAMETER,
            );
            return 0;
        }

        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = reg.hrsrc_map.get(&h_res_info).copied() else {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                "LoadResource",
                format!("LoadResource(hMod=0x{h_module:x}, hResInfo=0x{h_res_info:x}) -> 0 (invalid handle)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return 0;
        };
        let module_matches = reg
            .resolve_module(h_module)
            .is_some_and(|(resolved_key, _)| resolved_key == entry.module_key);
        if !module_matches || !reg.is_live_handle(&entry) {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                "LoadResource",
                format!("LoadResource(hMod=0x{h_module:x}, hResInfo=0x{h_res_info:x}) -> 0 (stale/mismatch)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return 0;
        }

        let Some(hglobal) = reg.alloc_hglobal(entry) else {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            return 0;
        };

        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "LoadResource",
            format!(
                "LoadResource(hMod=0x{h_module:x}, hResInfo=0x{h_res_info:x}) -> 0x{hglobal:x}"
            ),
            ERROR_SUCCESS,
        );
        hglobal
    }

    /// `SizeofResource(hModule, hResInfo)` implementation.
    pub fn sizeof_resource(&self, h_module: usize, h_res_info: usize) -> u32 {
        if h_res_info == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "SizeofResource",
                format!("SizeofResource(hMod=0x{h_module:x}, hResInfo=0) -> 0"),
                ERROR_INVALID_PARAMETER,
            );
            return 0;
        }

        let reg = self
            .registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = reg.hrsrc_map.get(&h_res_info).copied() else {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                "SizeofResource",
                format!("SizeofResource(hMod=0x{h_module:x}, hResInfo=0x{h_res_info:x}) -> 0 (invalid handle)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return 0;
        };
        let module_matches = reg
            .resolve_module(h_module)
            .is_some_and(|(resolved_key, _)| resolved_key == entry.module_key);
        if !module_matches || !reg.is_live_handle(&entry) {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                "SizeofResource",
                format!("SizeofResource(hMod=0x{h_module:x}, hResInfo=0x{h_res_info:x}) -> 0 (stale/mismatch)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return 0;
        }

        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "SizeofResource",
            format!(
                "SizeofResource(hMod=0x{h_module:x}, hResInfo=0x{h_res_info:x}) -> {}",
                entry.data_len
            ),
            ERROR_SUCCESS,
        );
        entry.data_len
    }

    /// `LockResource(hResData)` implementation.
    pub fn lock_resource(&self, h_res_data: usize) -> *mut c_void {
        if h_res_data == 0 {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "LockResource",
                "LockResource(hResData=0) -> 0".to_owned(),
                ERROR_INVALID_PARAMETER,
            );
            return ptr::null_mut();
        }

        let reg = self
            .registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = reg.hglobal_map.get(&h_res_data).copied() else {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                "LockResource",
                format!("LockResource(hResData=0x{h_res_data:x}) -> 0 (invalid handle)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return ptr::null_mut();
        };
        if !reg.is_live_handle(&entry) {
            self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
            self.record_call(
                "LockResource",
                format!("LockResource(hResData=0x{h_res_data:x}) -> 0 (unregistered module)"),
                ERROR_RESOURCE_DATA_NOT_FOUND,
            );
            return ptr::null_mut();
        }

        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "LockResource",
            format!(
                "LockResource(hResData=0x{h_res_data:x}) -> 0x{:x} ({} bytes)",
                entry.data_ptr, entry.data_len
            ),
            ERROR_SUCCESS,
        );
        entry.data_ptr as *mut c_void
    }

    /// `FreeResource(hResData)` implementation (returns `0` on success per Win32 docs).
    pub fn free_resource(&self, h_res_data: usize) -> i32 {
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "FreeResource",
            format!("FreeResource(hResData=0x{h_res_data:x}) -> 0"),
            ERROR_SUCCESS,
        );
        0
    }

    /// `EnumResourceNamesW(hModule, lpType, lpEnumFunc, lParam)` implementation.
    ///
    /// # Safety
    /// `lp_type` must be an `INTRESOURCE` ID (`1..=0xFFFF`) or readable NUL-terminated UTF-16LE
    /// string, and `lp_enum_func` must be a valid Win64 `ENUMRESNAMEPROCW` callback pointer.
    pub unsafe fn enum_resource_names_w(
        &self,
        h_module: usize,
        lp_type: *const u16,
        lp_enum_func: usize,
        l_param: isize,
    ) -> i32 {
        if lp_enum_func < MIN_VALID_GUEST_PTR {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            self.record_call(
                "EnumResourceNamesW",
                format!("EnumResourceNamesW(hMod=0x{h_module:x}, invalid lpEnumFunc=0x{lp_enum_func:x}) -> FALSE"),
                ERROR_INVALID_PARAMETER,
            );
            return 0;
        }
        let res_type = match unsafe { parse_resource_id_w(lp_type) } {
            Ok(id) => id,
            Err(err) => {
                self.set_last_error(err);
                self.record_call(
                    "EnumResourceNamesW",
                    format!("EnumResourceNamesW(hMod=0x{h_module:x}, invalid lpType) -> FALSE"),
                    err,
                );
                return 0;
            }
        };

        let names: Vec<ResourceId> = {
            let reg = self
                .registry
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some((_, table)) = reg.resolve_module(h_module) else {
                self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
                self.record_call(
                    "EnumResourceNamesW",
                    format!("EnumResourceNamesW(hMod=0x{h_module:x}, type={res_type}) -> FALSE (no module)"),
                    ERROR_RESOURCE_DATA_NOT_FOUND,
                );
                return 0;
            };
            if !table.has_rsrc {
                self.set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
                self.record_call(
                    "EnumResourceNamesW",
                    format!("EnumResourceNamesW(hMod=0x{h_module:x}, type={res_type}) -> FALSE (no .rsrc)"),
                    ERROR_RESOURCE_DATA_NOT_FOUND,
                );
                return 0;
            }

            let mut seen = BTreeSet::new();
            let mut collected = Vec::new();
            for entry in &table.entries {
                if !entry.res_type.matches(&res_type) {
                    continue;
                }
                let canonical = match &entry.res_name {
                    ResourceId::Id(id) => ResourceId::Id(*id),
                    ResourceId::Name(name) => ResourceId::Name(name.to_uppercase()),
                };
                if seen.insert(canonical) {
                    collected.push(entry.res_name.clone());
                }
            }
            if collected.is_empty() {
                self.set_last_error(ERROR_RESOURCE_TYPE_NOT_FOUND);
                self.record_call(
                    "EnumResourceNamesW",
                    format!("EnumResourceNamesW(hMod=0x{h_module:x}, type={res_type}) -> FALSE (type not found)"),
                    ERROR_RESOURCE_TYPE_NOT_FOUND,
                );
                return 0;
            }
            collected
        };

        let type_wide_buf: Option<Vec<u16>> = match &res_type {
            ResourceId::Id(_) => None,
            ResourceId::Name(s) => Some(encode_wide_z(s)),
        };
        let type_arg: *const u16 = match (&res_type, type_wide_buf.as_ref()) {
            (ResourceId::Id(id), _) => (*id as usize) as *const u16,
            (ResourceId::Name(_), Some(buf)) => buf.as_ptr(),
            (ResourceId::Name(_), None) => return 0,
        };

        // SAFETY: `lp_enum_func` passed `MIN_VALID_GUEST_PTR` validation and matches Win64 `ENUMRESNAMEPROCW`.
        let callback: EnumResNameProcW = unsafe { std::mem::transmute(lp_enum_func) };

        let mut visited = 0usize;
        for name in &names {
            visited += 1;
            let cont = match name {
                ResourceId::Id(id) => {
                    let name_arg = (*id as usize) as *mut u16;
                    // SAFETY: Guest callback conforms to `ENUMRESNAMEPROCW`.
                    unsafe { callback(h_module, type_arg, name_arg, l_param) }
                }
                ResourceId::Name(s) => {
                    let mut name_buf = encode_wide_z(s);
                    // SAFETY: Guest callback receives a valid NUL-terminated UTF-16LE buffer.
                    unsafe { callback(h_module, type_arg, name_buf.as_mut_ptr(), l_param) }
                }
            };
            if cont == 0 {
                self.set_last_error(ERROR_SUCCESS);
                self.record_call(
                    "EnumResourceNamesW",
                    format!(
                        "EnumResourceNamesW(hMod=0x{h_module:x}, type={res_type}, visited={visited}) -> FALSE (stopped by callback)"
                    ),
                    ERROR_SUCCESS,
                );
                return 0;
            }
        }

        self.set_last_error(ERROR_SUCCESS);
        self.record_call(
            "EnumResourceNamesW",
            format!(
                "EnumResourceNamesW(hMod=0x{h_module:x}, type={res_type}, count={visited}) -> TRUE"
            ),
            ERROR_SUCCESS,
        );
        1
    }

    /// Reads raw resource bytes for `(h_module, res_type, res_name, w_language)` without
    /// modifying guest last-error state or allocating Win32 handles.
    #[must_use]
    pub fn read_resource_bytes(
        &self,
        h_module: usize,
        res_type: &ResourceId,
        res_name: &ResourceId,
        w_language: u16,
    ) -> Option<Vec<u8>> {
        let reg = self
            .registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (_, table) = reg.resolve_module(h_module)?;
        if !table.has_rsrc {
            return None;
        }
        let idx = select_entry_index(&table.entries, res_type, res_name, w_language).ok()?;
        Some(table.entries.get(idx)?.payload.to_vec())
    }

    /// Reads raw resource bytes using standard neutral -> en-US -> first-match language fallback.
    #[must_use]
    pub fn read_resource_bytes_fallback(
        &self,
        h_module: usize,
        res_type: &ResourceId,
        res_name: &ResourceId,
    ) -> Option<Vec<u8>> {
        self.read_resource_bytes(h_module, res_type, res_name, LANG_NEUTRAL)
    }

    /// Decodes an `RT_STRING` entry by numeric string ID via `al_loader::resource_decoders`.
    #[must_use]
    pub fn load_string_resource(&self, h_module: usize, u_id: u32) -> Option<String> {
        let id16 = u16::try_from(u_id).ok()?;
        let (block_id, index) = string_table_location(id16);
        let block = self
            .read_resource_bytes_fallback(
                h_module,
                &ResourceId::Id(RT_STRING),
                &ResourceId::Id(block_id),
            )
            .or_else(|| {
                if h_module != 0 {
                    self.read_resource_bytes_fallback(
                        0,
                        &ResourceId::Id(RT_STRING),
                        &ResourceId::Id(block_id),
                    )
                } else {
                    None
                }
            })?;
        parse_string_table_entry(&block, index).ok()
    }

    /// Decodes an `RT_DIALOG` template (`DLGTEMPLATE`/`DLGTEMPLATEEX`) from `h_module`.
    #[must_use]
    pub fn load_dialog_template(
        &self,
        h_module: usize,
        res_name: &ResourceId,
    ) -> Option<DialogTemplate> {
        let data = self
            .read_resource_bytes_fallback(h_module, &ResourceId::Id(RT_DIALOG), res_name)
            .or_else(|| {
                if h_module != 0 {
                    self.read_resource_bytes_fallback(0, &ResourceId::Id(RT_DIALOG), res_name)
                } else {
                    None
                }
            })?;
        parse_dialog_template(&data).ok()
    }

    /// Decodes an `RT_MENU` template (`MENUITEMTEMPLATE`/`MENUEX_TEMPLATE_ITEM`) from `h_module`.
    #[must_use]
    pub fn load_menu_template(
        &self,
        h_module: usize,
        res_name: &ResourceId,
    ) -> Option<MenuTemplate> {
        let data = self
            .read_resource_bytes_fallback(h_module, &ResourceId::Id(RT_MENU), res_name)
            .or_else(|| {
                if h_module != 0 {
                    self.read_resource_bytes_fallback(0, &ResourceId::Id(RT_MENU), res_name)
                } else {
                    None
                }
            })?;
        parse_menu_template(&data).ok()
    }

    /// Decodes an `RT_BITMAP` DIB resource from `h_module` into top-down RGBA8 pixels.
    #[must_use]
    pub fn load_bitmap_resource(
        &self,
        h_module: usize,
        res_name: &ResourceId,
    ) -> Option<DecodedBitmap> {
        let data = self
            .read_resource_bytes_fallback(h_module, &ResourceId::Id(RT_BITMAP), res_name)
            .or_else(|| {
                if h_module != 0 {
                    self.read_resource_bytes_fallback(0, &ResourceId::Id(RT_BITMAP), res_name)
                } else {
                    None
                }
            })?;
        decode_bitmap(&data).ok()
    }

    /// Decodes an `RT_ACCELERATOR` table (`ACCELTABLEENTRY` records) from `h_module`.
    #[must_use]
    pub fn load_accelerator_table(
        &self,
        h_module: usize,
        res_name: &ResourceId,
    ) -> Option<Vec<DecodedAccelerator>> {
        let data = self
            .read_resource_bytes_fallback(h_module, &ResourceId::Id(RT_ACCELERATOR), res_name)
            .or_else(|| {
                if h_module != 0 {
                    self.read_resource_bytes_fallback(0, &ResourceId::Id(RT_ACCELERATOR), res_name)
                } else {
                    None
                }
            })?;
        decode_accelerator_table(&data).ok()
    }

    /// Decodes an `RT_GROUP_ICON` directory from `h_module`.
    #[must_use]
    pub fn load_group_icon(
        &self,
        h_module: usize,
        res_name: &ResourceId,
    ) -> Option<GroupIconDirectory> {
        let data = self
            .read_resource_bytes_fallback(h_module, &ResourceId::Id(RT_GROUP_ICON), res_name)
            .or_else(|| {
                if h_module != 0 {
                    self.read_resource_bytes_fallback(0, &ResourceId::Id(RT_GROUP_ICON), res_name)
                } else {
                    None
                }
            })?;
        parse_group_icon(&data).ok()
    }

    /// Decodes an `RT_ICON` image descriptor and returns `(info, raw_bytes)`.
    #[must_use]
    pub fn load_icon_image_info(
        &self,
        h_module: usize,
        icon_id: u16,
    ) -> Option<(IconImageInfo, Vec<u8>)> {
        let res_name = ResourceId::Id(u32::from(icon_id));
        let data = self
            .read_resource_bytes_fallback(h_module, &ResourceId::Id(RT_ICON), &res_name)
            .or_else(|| {
                if h_module != 0 {
                    self.read_resource_bytes_fallback(0, &ResourceId::Id(RT_ICON), &res_name)
                } else {
                    None
                }
            })?;
        let info = parse_icon_image_info(&data).ok()?;
        Some((info, data))
    }

    /// Reads and decodes the `RT_VERSION` (`VS_VERSIONINFO`) block from `h_module`.
    #[must_use]
    pub fn load_version_info_bytes(&self, h_module: usize) -> Option<(Vec<u8>, VersionInfo)> {
        let reg = self
            .registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (_, table) = reg.resolve_module(h_module)?;
        if !table.has_rsrc {
            return None;
        }
        let target = table
            .entries
            .iter()
            .find(|e| e.res_type == ResourceId::Id(RT_VERSION) && e.res_name == ResourceId::Id(1))
            .or_else(|| {
                table
                    .entries
                    .iter()
                    .find(|e| e.res_type == ResourceId::Id(RT_VERSION))
            })?;
        let info = parse_version_info(&target.payload).ok()?;
        if target.payload.len() < 2 {
            return None;
        }
        let w_len = usize::from(u16::from_le_bytes([target.payload[0], target.payload[1]]));
        if w_len < 6 || w_len > target.payload.len() {
            return None;
        }
        Some((target.payload[..w_len].to_vec(), info))
    }
}

fn select_entry_index(
    entries: &[StoredResource],
    res_type: &ResourceId,
    res_name: &ResourceId,
    w_language: u16,
) -> Result<usize, u32> {
    let mut any_type = false;
    let mut name_matches: Vec<usize> = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        if !entry.res_type.matches(res_type) {
            continue;
        }
        any_type = true;
        if entry.res_name.matches(res_name) {
            name_matches.push(idx);
        }
    }

    if !any_type {
        return Err(ERROR_RESOURCE_TYPE_NOT_FOUND);
    }
    if name_matches.is_empty() {
        return Err(ERROR_RESOURCE_NAME_NOT_FOUND);
    }

    if w_language == LANG_NEUTRAL {
        if let Some(&neutral_idx) = name_matches
            .iter()
            .find(|&&i| entries[i].language == LANG_NEUTRAL)
        {
            return Ok(neutral_idx);
        }
        if let Some(&en_us_idx) = name_matches
            .iter()
            .find(|&&i| entries[i].language == LANG_EN_US)
        {
            return Ok(en_us_idx);
        }
        return Ok(name_matches[0]);
    }

    name_matches
        .into_iter()
        .find(|&i| entries[i].language == w_language)
        .ok_or(ERROR_RESOURCE_LANG_NOT_FOUND)
}

unsafe fn parse_resource_id_a(ptr: *const u8) -> Result<ResourceId, u32> {
    let raw = ptr as usize;
    if raw == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if raw <= 0xFFFF {
        return Ok(ResourceId::Id(raw as u32));
    }
    let text =
        unsafe { read_guest_cstr_z(ptr, MAX_RESOURCE_STR_LEN) }.ok_or(ERROR_INVALID_PARAMETER)?;
    parse_resource_str_or_hash_id(&text)
}

unsafe fn parse_resource_id_w(ptr: *const u16) -> Result<ResourceId, u32> {
    let raw = ptr as usize;
    if raw == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if raw <= 0xFFFF {
        return Ok(ResourceId::Id(raw as u32));
    }
    let text =
        unsafe { read_guest_wstr_z(ptr, MAX_RESOURCE_STR_LEN) }.ok_or(ERROR_INVALID_PARAMETER)?;
    parse_resource_str_or_hash_id(&text)
}

/// Parses a Win32 resource identifier string (including `#<decimal>` integer IDs).
pub fn parse_resource_str_or_hash_id(text: &str) -> Result<ResourceId, u32> {
    if text.is_empty() {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if let Some(rest) = text.strip_prefix('#') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            let id = rest.parse::<u32>().map_err(|_| ERROR_INVALID_PARAMETER)?;
            if id == 0 {
                return Err(ERROR_INVALID_PARAMETER);
            }
            return Ok(ResourceId::Id(id));
        }
    }
    Ok(ResourceId::Name(text.to_owned()))
}

unsafe fn read_guest_cstr_z(ptr: *const u8, max_bytes: usize) -> Option<String> {
    if ptr.is_null() || (ptr as usize) < MIN_VALID_GUEST_PTR {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        // SAFETY: Caller supplies a guest pointer above `MIN_VALID_GUEST_PTR`.
        let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    None
}

unsafe fn read_guest_wstr_z(ptr: *const u16, max_units: usize) -> Option<String> {
    if ptr.is_null() || (ptr as usize) < MIN_VALID_GUEST_PTR {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller supplies a guest UTF-16LE pointer above `MIN_VALID_GUEST_PTR`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == 0 {
            return String::from_utf16(&units).ok();
        }
        units.push(u);
    }
    None
}

fn encode_wide_z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_find_resource_a(
    h_module: usize,
    lp_name: *const u8,
    lp_type: *const u8,
) -> usize {
    // SAFETY: Caller passes Win64 `HMODULE`, `LPCSTR lpName`, and `LPCSTR lpType`.
    unsafe {
        default_os_ext()
            .kernel32_rsrc
            .find_resource_ex_a(h_module, lp_type, lp_name, 0)
    }
});

win64_abi_fn!(hle_find_resource_w(
    h_module: usize,
    lp_name: *const u16,
    lp_type: *const u16,
) -> usize {
    // SAFETY: Caller passes Win64 `HMODULE`, `LPCWSTR lpName`, and `LPCWSTR lpType`.
    unsafe {
        default_os_ext()
            .kernel32_rsrc
            .find_resource_ex_w(h_module, lp_type, lp_name, 0)
    }
});

win64_abi_fn!(hle_find_resource_ex_a(
    h_module: usize,
    lp_type: *const u8,
    lp_name: *const u8,
    w_language: u16,
) -> usize {
    // SAFETY: Caller passes Win64 `HMODULE`, `LPCSTR lpType`, `LPCSTR lpName`, and `WORD wLanguage`.
    unsafe {
        default_os_ext()
            .kernel32_rsrc
            .find_resource_ex_a(h_module, lp_type, lp_name, w_language)
    }
});

win64_abi_fn!(hle_find_resource_ex_w(
    h_module: usize,
    lp_type: *const u16,
    lp_name: *const u16,
    w_language: u16,
) -> usize {
    // SAFETY: Caller passes Win64 `HMODULE`, `LPCWSTR lpType`, `LPCWSTR lpName`, and `WORD wLanguage`.
    unsafe {
        default_os_ext()
            .kernel32_rsrc
            .find_resource_ex_w(h_module, lp_type, lp_name, w_language)
    }
});

win64_abi_fn!(hle_load_resource(h_module: usize, h_res_info: usize) -> usize {
    default_os_ext().kernel32_rsrc.load_resource(h_module, h_res_info)
});

win64_abi_fn!(hle_sizeof_resource(h_module: usize, h_res_info: usize) -> u32 {
    default_os_ext().kernel32_rsrc.sizeof_resource(h_module, h_res_info)
});

win64_abi_fn!(hle_lock_resource(h_res_data: usize) -> *mut c_void {
    default_os_ext().kernel32_rsrc.lock_resource(h_res_data)
});

win64_abi_fn!(hle_free_resource(h_res_data: usize) -> i32 {
    default_os_ext().kernel32_rsrc.free_resource(h_res_data)
});

win64_abi_fn!(hle_enum_resource_names_w(
    h_module: usize,
    lp_type: *const u16,
    lp_enum_func: usize,
    l_param: isize,
) -> i32 {
    // SAFETY: Caller passes Win64 `HMODULE`, `LPCWSTR lpType`, `ENUMRESNAMEPROCW`, and `LONG_PTR`.
    unsafe {
        default_os_ext()
            .kernel32_rsrc
            .enum_resource_names_w(h_module, lp_type, lp_enum_func, l_param)
    }
});

pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    if canonical_dll != KERNEL32_DLL && canonical_dll != KERNELBASE_DLL {
        return None;
    }
    let addr: usize = match sym {
        "FindResourceA" => hle_find_resource_a as *const () as usize,
        "FindResourceW" => hle_find_resource_w as *const () as usize,
        "FindResourceExA" => hle_find_resource_ex_a as *const () as usize,
        "FindResourceExW" => hle_find_resource_ex_w as *const () as usize,
        "LoadResource" => hle_load_resource as *const () as usize,
        "SizeofResource" => hle_sizeof_resource as *const () as usize,
        "LockResource" => hle_lock_resource as *const () as usize,
        "FreeResource" => hle_free_resource as *const () as usize,
        "EnumResourceNamesW" => hle_enum_resource_names_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export};
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use al_loader::resources::{
        IMAGE_DIRECTORY_ENTRY_RESOURCE, IMAGE_RESOURCE_DATA_IS_DIRECTORY,
        IMAGE_RESOURCE_NAME_IS_STRING, RT_BITMAP, RT_MANIFEST, RT_RCDATA,
    };
    use al_loader::{
        ImportSymbol, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
        IMAGE_NT_SIGNATURE,
    };
    use std::sync::atomic::AtomicU32 as TestAtomicU32;
    use std::sync::Mutex;

    static ABI_RSRC_TEST_LOCK: Mutex<()> = Mutex::new(());
    static HOOK_LAST_ERROR: TestAtomicU32 = TestAtomicU32::new(0);

    fn test_last_error_hook(code: u32) {
        HOOK_LAST_ERROR.store(code, Ordering::SeqCst);
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    struct ScopedDefaultRsrcReset;
    impl Drop for ScopedDefaultRsrcReset {
        fn drop(&mut self) {
            let state = &default_os_ext().kernel32_rsrc;
            state.clear();
            state.detach_runtime_hooks();
        }
    }

    fn write_u16(buf: &mut [u8], off: usize, v: u16) {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    struct SyntheticRsrcBuilder {
        buf: Vec<u8>,
    }

    impl SyntheticRsrcBuilder {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }

        fn alloc_zeroed(&mut self, len: usize) -> usize {
            let off = self.buf.len();
            self.buf.resize(off + len, 0);
            off
        }

        fn align4(&mut self) {
            let rem = self.buf.len() % 4;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (4 - rem), 0);
            }
        }

        fn write_dir_header(&mut self, off: usize, num_named: u16, num_id: u16) {
            write_u16(&mut self.buf, off + 12, num_named);
            write_u16(&mut self.buf, off + 14, num_id);
        }

        fn write_dir_entry(&mut self, off: usize, name_or_id: u32, data_or_dir: u32) {
            write_u32(&mut self.buf, off, name_or_id);
            write_u32(&mut self.buf, off + 4, data_or_dir);
        }

        fn push_dir_string(&mut self, s: &str) -> u32 {
            self.align4();
            let off = self.buf.len();
            let units: Vec<u16> = s.encode_utf16().collect();
            self.buf
                .extend_from_slice(&(units.len() as u16).to_le_bytes());
            for u in units {
                self.buf.extend_from_slice(&u.to_le_bytes());
            }
            IMAGE_RESOURCE_NAME_IS_STRING | (off as u32)
        }

        fn push_data_entry(&mut self, rsrc_rva: u32, payload: &[u8], code_page: u32) -> u32 {
            self.align4();
            let data_off = self.buf.len();
            self.buf.extend_from_slice(payload);
            self.align4();
            let entry_off = self.buf.len();
            self.buf
                .extend_from_slice(&(rsrc_rva + data_off as u32).to_le_bytes());
            self.buf
                .extend_from_slice(&(payload.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(&code_page.to_le_bytes());
            self.buf.extend_from_slice(&0u32.to_le_bytes());
            entry_off as u32
        }
    }

    fn build_synthetic_pe64_multi_rsrc() -> Vec<u8> {
        let rsrc_rva = 0x2000u32;
        let mut b = SyntheticRsrcBuilder::new();

        // Root directory: 1 named ("SHADER") + 2 IDs (RT_RCDATA=10, RT_MANIFEST=24)
        let root_off = b.alloc_zeroed(16 + 3 * 8);
        b.write_dir_header(root_off, 1, 2);

        // Name directory for "SHADER" (1 named entry "PixelCore")
        let shader_name_dir = b.alloc_zeroed(16 + 8);
        b.write_dir_header(shader_name_dir, 1, 0);
        let shader_lang_dir = b.alloc_zeroed(16 + 8);
        b.write_dir_header(shader_lang_dir, 0, 1);

        // Name directory for RT_RCDATA: 1 named ("ConfigBlob") + 2 IDs (101, 202)
        let rcdata_name_dir = b.alloc_zeroed(16 + 3 * 8);
        b.write_dir_header(rcdata_name_dir, 1, 2);
        let cfg_lang_dir = b.alloc_zeroed(16 + 8);
        b.write_dir_header(cfg_lang_dir, 0, 1);
        let id101_lang_dir = b.alloc_zeroed(16 + 2 * 8);
        b.write_dir_header(id101_lang_dir, 0, 2);
        let id202_lang_dir = b.alloc_zeroed(16 + 8);
        b.write_dir_header(id202_lang_dir, 0, 1);

        // Name directory for RT_MANIFEST: 1 ID (1)
        let manifest_name_dir = b.alloc_zeroed(16 + 8);
        b.write_dir_header(manifest_name_dir, 0, 1);
        let manifest_lang_dir = b.alloc_zeroed(16 + 8);
        b.write_dir_header(manifest_lang_dir, 0, 1);

        // Directory strings & leaf data entries
        let s_shader = b.push_dir_string("SHADER");
        let s_pixel = b.push_dir_string("PixelCore");
        let s_config = b.push_dir_string("ConfigBlob");

        let d_shader = b.push_data_entry(rsrc_rva, b"DXBC_SHADER_PAYLOAD", 65001);
        let d_cfg = b.push_data_entry(rsrc_rva, b"{\"mode\":\"fast\"}", 65001);
        let d_101_en = b.push_data_entry(rsrc_rva, b"PAYLOAD_101_EN", 1252);
        let d_101_de = b.push_data_entry(rsrc_rva, b"PAYLOAD_101_DE", 1252);
        let d_202_empty = b.push_data_entry(rsrc_rva, b"", 1252);
        let d_manifest = b.push_data_entry(rsrc_rva, b"<assembly/>", 65001);

        // Wire Root
        b.write_dir_entry(
            root_off + 16,
            s_shader,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (shader_name_dir as u32),
        );
        b.write_dir_entry(
            root_off + 24,
            RT_RCDATA,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (rcdata_name_dir as u32),
        );
        b.write_dir_entry(
            root_off + 32,
            RT_MANIFEST,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (manifest_name_dir as u32),
        );

        // Wire SHADER
        b.write_dir_entry(
            shader_name_dir + 16,
            s_pixel,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (shader_lang_dir as u32),
        );
        b.write_dir_entry(shader_lang_dir + 16, u32::from(LANG_EN_US), d_shader);

        // Wire RT_RCDATA
        b.write_dir_entry(
            rcdata_name_dir + 16,
            s_config,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (cfg_lang_dir as u32),
        );
        b.write_dir_entry(
            rcdata_name_dir + 24,
            101,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (id101_lang_dir as u32),
        );
        b.write_dir_entry(
            rcdata_name_dir + 32,
            202,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (id202_lang_dir as u32),
        );
        b.write_dir_entry(cfg_lang_dir + 16, u32::from(LANG_EN_US), d_cfg);
        b.write_dir_entry(id101_lang_dir + 16, u32::from(LANG_EN_US), d_101_en);
        b.write_dir_entry(id101_lang_dir + 24, 0x0407, d_101_de);
        b.write_dir_entry(id202_lang_dir + 16, 0x040C, d_202_empty);

        // Wire RT_MANIFEST
        b.write_dir_entry(
            manifest_name_dir + 16,
            1,
            IMAGE_RESOURCE_DATA_IS_DIRECTORY | (manifest_lang_dir as u32),
        );
        b.write_dir_entry(manifest_lang_dir + 16, u32::from(LANG_EN_US), d_manifest);

        wrap_rsrc_in_pe64(Some(&b.buf), rsrc_rva)
    }

    fn wrap_rsrc_in_pe64(rsrc: Option<&[u8]>, rsrc_rva: u32) -> Vec<u8> {
        let rsrc_bytes = rsrc.unwrap_or(&[]);
        let has_rsrc = !rsrc_bytes.is_empty();
        let raw_len = if has_rsrc {
            rsrc_bytes.len().div_ceil(0x200) * 0x200
        } else {
            0x200
        };
        let mut pe_bytes = vec![0u8; 0x400 + raw_len];
        write_u16(&mut pe_bytes, 0, IMAGE_DOS_SIGNATURE);
        write_u32(&mut pe_bytes, 0x3C, 0x80);
        write_u32(&mut pe_bytes, 0x80, IMAGE_NT_SIGNATURE);

        let coff = 0x84usize;
        write_u16(&mut pe_bytes, coff, IMAGE_FILE_MACHINE_AMD64);
        write_u16(&mut pe_bytes, coff + 2, 1);
        write_u16(&mut pe_bytes, coff + 16, 240);
        write_u16(&mut pe_bytes, coff + 18, 0x2022);

        let opt = coff + 20;
        write_u16(&mut pe_bytes, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        write_u64(&mut pe_bytes, opt + 24, 0x1_4000_0000);
        write_u32(&mut pe_bytes, opt + 32, 0x1000);
        write_u32(&mut pe_bytes, opt + 36, 0x200);
        write_u32(&mut pe_bytes, opt + 56, 0x3000);
        write_u32(&mut pe_bytes, opt + 60, 0x400);
        write_u32(&mut pe_bytes, opt + 108, 16);

        if has_rsrc {
            let dd_rsrc = opt + 112 + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8;
            write_u32(&mut pe_bytes, dd_rsrc, rsrc_rva);
            write_u32(&mut pe_bytes, dd_rsrc + 4, rsrc_bytes.len() as u32);
        }

        let sec = opt + 240;
        pe_bytes[sec..sec + 5].copy_from_slice(b".rsrc");
        write_u32(
            &mut pe_bytes,
            sec + 8,
            if has_rsrc {
                rsrc_bytes.len() as u32
            } else {
                0x10
            },
        );
        write_u32(&mut pe_bytes, sec + 12, rsrc_rva);
        write_u32(&mut pe_bytes, sec + 16, raw_len as u32);
        write_u32(&mut pe_bytes, sec + 20, 0x400);
        write_u32(&mut pe_bytes, sec + 36, 0x4000_0040);

        if has_rsrc {
            pe_bytes[0x400..0x400 + rsrc_bytes.len()].copy_from_slice(rsrc_bytes);
        }
        pe_bytes
    }

    #[test]
    fn resolver_and_export_lookup_cover_all_9_kernel32_rsrc_symbols() {
        let syms = [
            "FindResourceA",
            "FindResourceW",
            "FindResourceExA",
            "FindResourceExW",
            "LoadResource",
            "SizeofResource",
            "LockResource",
            "FreeResource",
            "EnumResourceNamesW",
        ];
        for dll in [
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-libraryloader-l1-2-0.dll",
        ] {
            for sym in syms {
                assert_eq!(
                    classify_win64_os_symbol(dll, sym),
                    Some(ImportResolution::HleImplemented),
                    "classify_win64_os_symbol mismatch for {dll}!{sym}"
                );
                assert_eq!(
                    classify_import(
                        dll,
                        &ImportSymbol::ByName {
                            hint: 0,
                            name: sym.to_owned(),
                        },
                    ),
                    ImportResolution::HleImplemented,
                    "classify_import mismatch for {dll}!{sym}"
                );
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing lookup_win64_os_export for {dll}!{sym}"
                );
            }
        }
        assert!(lookup_win64_os_export("user32.dll", "FindResourceW").is_none());
        assert!(lookup_win64_os_export("kernel32.dll", "FindResourceExNonExistent").is_none());
    }

    #[test]
    fn kernel32_rsrc_abi_lookup_load_lock_free_and_errors() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_RSRC_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _reset = ScopedDefaultRsrcReset;

        let state = &default_os_ext().kernel32_rsrc;
        HOOK_LAST_ERROR.store(0, Ordering::SeqCst);
        state.attach_last_error_setter(Some(test_last_error_hook));

        let pe_bytes = build_synthetic_pe64_multi_rsrc();
        let count = state
            .register_pe_bytes(0, &pe_bytes)
            .expect("register primary PE64 .rsrc");
        assert_eq!(count, 6);

        let pe_no_rsrc = wrap_rsrc_in_pe64(None, 0x2000);
        let mod_no_rsrc = 0x1_8000_0000usize;
        assert_eq!(
            state.register_pe_bytes(mod_no_rsrc, &pe_no_rsrc).unwrap(),
            0
        );

        let fn_find_a: abi_fn!(fn(usize, *const u8, *const u8) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "FindResourceA").unwrap() as usize,
            )
        };
        let fn_find_w: abi_fn!(fn(usize, *const u16, *const u16) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "FindResourceW").unwrap() as usize,
            )
        };
        let fn_find_ex_a: abi_fn!(fn(usize, *const u8, *const u8, u16) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernelbase.dll", "FindResourceExA").unwrap() as usize,
            )
        };
        let fn_find_ex_w: abi_fn!(fn(usize, *const u16, *const u16, u16) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernelbase.dll", "FindResourceExW").unwrap() as usize,
            )
        };
        let fn_load: abi_fn!(fn(usize, usize) -> usize) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "LoadResource").unwrap() as usize,
            )
        };
        let fn_sizeof: abi_fn!(fn(usize, usize) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SizeofResource").unwrap() as usize,
            )
        };
        let fn_lock: abi_fn!(fn(usize) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "LockResource").unwrap() as usize,
            )
        };
        let fn_free: abi_fn!(fn(usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "FreeResource").unwrap() as usize,
            )
        };

        unsafe {
            // 1. INTRESOURCE lookup (FindResourceA/W, FindResourceExA/W) + Load/Sizeof/Lock/Free
            let hr_101_a = fn_find_a(0, 101usize as *const u8, RT_RCDATA as usize as *const u8);
            assert_ne!(hr_101_a, 0);
            assert_eq!(state.last_error(), ERROR_SUCCESS);
            assert_eq!(HOOK_LAST_ERROR.load(Ordering::SeqCst), ERROR_SUCCESS);

            let hr_101_w = fn_find_w(0, 101usize as *const u16, RT_RCDATA as usize as *const u16);
            assert_eq!(hr_101_w, hr_101_a);

            let hg_101 = fn_load(0, hr_101_w);
            assert_ne!(hg_101, 0);
            let sz_101 = fn_sizeof(0, hr_101_w);
            assert_eq!(sz_101 as usize, b"PAYLOAD_101_EN".len());
            let ptr_101 = fn_lock(hg_101);
            assert!(!ptr_101.is_null());
            let slice_101 = std::slice::from_raw_parts(ptr_101.cast::<u8>(), sz_101 as usize);
            assert_eq!(slice_101, b"PAYLOAD_101_EN");

            // Explicit German language (0x0407) via FindResourceExW and "#101" string ID form
            let w_hash_101 = encode_wide_z("#101");
            let hr_101_de = fn_find_ex_w(
                0,
                RT_RCDATA as usize as *const u16,
                w_hash_101.as_ptr(),
                0x0407,
            );
            assert_ne!(hr_101_de, 0);
            assert_ne!(hr_101_de, hr_101_w);
            let hg_101_de = fn_load(0, hr_101_de);
            let sz_101_de = fn_sizeof(0, hr_101_de);
            let ptr_101_de = fn_lock(hg_101_de);
            assert_eq!(
                std::slice::from_raw_parts(ptr_101_de.cast::<u8>(), sz_101_de as usize),
                b"PAYLOAD_101_DE"
            );

            // wLanguage == 0 falls back to first available when neither 0 nor 0x0409 exists
            let hr_202 = fn_find_ex_a(0, RT_RCDATA as usize as *const u8, 202usize as *const u8, 0);
            assert_ne!(hr_202, 0);
            assert_eq!(fn_sizeof(0, hr_202), 0);
            let hg_202 = fn_load(0, hr_202);
            let ptr_202 = fn_lock(hg_202);
            assert!(!ptr_202.is_null());

            // 2. Named resources (ANSI & UTF-16, case-insensitive)
            let a_cfg = b"configblob\0";
            let hr_cfg_a = fn_find_a(0, a_cfg.as_ptr(), RT_RCDATA as usize as *const u8);
            assert_ne!(hr_cfg_a, 0);
            let hg_cfg = fn_load(0, hr_cfg_a);
            let sz_cfg = fn_sizeof(0, hr_cfg_a);
            let ptr_cfg = fn_lock(hg_cfg);
            assert_eq!(
                std::slice::from_raw_parts(ptr_cfg.cast::<u8>(), sz_cfg as usize),
                b"{\"mode\":\"fast\"}"
            );

            let w_shader_type = encode_wide_z("shader");
            let w_pixel_name = encode_wide_z("PIXELCORE");
            let hr_shader =
                fn_find_ex_w(0, w_shader_type.as_ptr(), w_pixel_name.as_ptr(), LANG_EN_US);
            assert_ne!(hr_shader, 0);
            let hg_shader = fn_load(0, hr_shader);
            let ptr_shader = fn_lock(hg_shader);
            assert_eq!(
                std::slice::from_raw_parts(
                    ptr_shader.cast::<u8>(),
                    fn_sizeof(0, hr_shader) as usize
                ),
                b"DXBC_SHADER_PAYLOAD"
            );

            // FreeResource returns 0 per Win32 docs; LockResource pointer stays stable
            assert_eq!(fn_free(hg_101), 0);
            assert_eq!(fn_free(0), 0);
            assert_eq!(fn_lock(hg_101), ptr_101);

            // Registering another module does not invalidate or move prior module pointers
            let extra_dir = ResourceDirectory::from_entries(vec![ResourceDirectoryItem {
                res_type: ResourceId::Id(RT_RCDATA),
                res_name: ResourceId::Id(999),
                language: LANG_EN_US,
                code_page: 65001,
                data: b"EXTRA_MOD".to_vec(),
            }]);
            assert_eq!(state.register_directory(0x2_0000_0000, extra_dir), 1);
            assert_eq!(fn_lock(hg_101), ptr_101);
            assert_eq!(
                std::slice::from_raw_parts(ptr_101.cast::<u8>(), sz_101 as usize),
                b"PAYLOAD_101_EN"
            );

            // 3. Specific missing-resource Win32 error codes
            assert_eq!(
                fn_find_w(
                    0x9_9999_0000,
                    1usize as *const u16,
                    RT_RCDATA as usize as *const u16
                ),
                0
            );
            assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);

            assert_eq!(
                fn_find_w(
                    mod_no_rsrc,
                    1usize as *const u16,
                    RT_RCDATA as usize as *const u16
                ),
                0
            );
            assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);

            assert_eq!(
                fn_find_w(0, 1usize as *const u16, RT_BITMAP as usize as *const u16),
                0
            );
            assert_eq!(state.last_error(), ERROR_RESOURCE_TYPE_NOT_FOUND);

            assert_eq!(
                fn_find_w(0, 777usize as *const u16, RT_RCDATA as usize as *const u16),
                0
            );
            assert_eq!(state.last_error(), ERROR_RESOURCE_NAME_NOT_FOUND);

            assert_eq!(
                fn_find_ex_w(
                    0,
                    RT_RCDATA as usize as *const u16,
                    101usize as *const u16,
                    0x0411
                ),
                0
            );
            assert_eq!(state.last_error(), ERROR_RESOURCE_LANG_NOT_FOUND);

            // 4. Null / low-address / empty string / invalid handle checks
            assert_eq!(
                fn_find_a(0, ptr::null(), RT_RCDATA as usize as *const u8),
                0
            );
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(fn_find_w(0, 101usize as *const u16, ptr::null()), 0);
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

            let empty_a = b"\0";
            assert_eq!(
                fn_find_a(0, empty_a.as_ptr(), RT_RCDATA as usize as *const u8),
                0
            );
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

            let empty_w = encode_wide_z("");
            assert_eq!(
                fn_find_w(0, empty_w.as_ptr(), RT_RCDATA as usize as *const u16),
                0
            );
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(fn_load(0, 0), 0);
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(fn_load(0, 0x1234), 0);
            assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);
            assert_eq!(fn_load(0x2_0000_0000, hr_101_w), 0);
            assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);

            assert_eq!(fn_sizeof(0, 0), 0);
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
            assert_eq!(fn_sizeof(0, 0x1234), 0);
            assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);

            assert!(fn_lock(0).is_null());
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
            assert!(fn_lock(0x1234).is_null());
            assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);
        }
    }

    #[test]
    fn enum_resource_names_w_visits_distinct_names_supports_reentrancy_and_early_stop() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let _guard = ABI_RSRC_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _reset = ScopedDefaultRsrcReset;

        let state = &default_os_ext().kernel32_rsrc;
        let pe_bytes = build_synthetic_pe64_multi_rsrc();
        let primary_hmod = 0x1_4000_0000usize;
        state
            .register_pe_bytes(primary_hmod, &pe_bytes)
            .expect("register PE64");
        state.set_primary_module(primary_hmod);

        let fn_enum_w: abi_fn!(fn(usize, *const u16, usize, isize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "EnumResourceNamesW").unwrap() as usize,
            )
        };

        struct CollectCtx {
            expected_hmod: usize,
            names: Vec<ResourceId>,
            stop_after: Option<usize>,
            reentrant_size: Option<u32>,
        }

        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn enum_cb(
            h_mod: usize,
            _lp_type: *const u16,
            lp_name: *mut u16,
            l_param: isize,
        ) -> i32 {
            enum_cb_impl(h_mod, lp_name, l_param)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn enum_cb(
            h_mod: usize,
            _lp_type: *const u16,
            lp_name: *mut u16,
            l_param: isize,
        ) -> i32 {
            enum_cb_impl(h_mod, lp_name, l_param)
        }

        unsafe fn enum_cb_impl(h_mod: usize, lp_name: *mut u16, l_param: isize) -> i32 {
            let ctx = unsafe { &mut *(l_param as *mut CollectCtx) };
            assert_eq!(h_mod, ctx.expected_hmod);
            let raw = lp_name as usize;
            let id = if raw <= 0xFFFF {
                ResourceId::Id(raw as u32)
            } else {
                let s = unsafe { read_guest_wstr_z(lp_name, 256) }.expect("valid UTF-16 name");
                ResourceId::Name(s)
            };
            if id == ResourceId::Id(101) {
                let hr = unsafe {
                    default_os_ext().kernel32_rsrc.find_resource_ex_w(
                        h_mod,
                        RT_RCDATA as usize as *const u16,
                        lp_name,
                        LANG_EN_US,
                    )
                };
                ctx.reentrant_size =
                    Some(default_os_ext().kernel32_rsrc.sizeof_resource(h_mod, hr));
            }
            ctx.names.push(id);
            if ctx.stop_after.is_some_and(|n| ctx.names.len() >= n) {
                0
            } else {
                1
            }
        }

        unsafe {
            // Full enumeration via hModule = 0 fallback to primary_hmod
            let mut full_ctx = CollectCtx {
                expected_hmod: 0,
                names: Vec::new(),
                stop_after: None,
                reentrant_size: None,
            };
            let ok = fn_enum_w(
                0,
                RT_RCDATA as usize as *const u16,
                enum_cb as *const () as usize,
                (&mut full_ctx as *mut CollectCtx) as isize,
            );
            assert_eq!(ok, 1);
            assert_eq!(state.last_error(), ERROR_SUCCESS);
            // Distinct names under RT_RCDATA: "ConfigBlob", #101 (two langs deduplicated), #202
            assert_eq!(
                full_ctx.names,
                vec![
                    ResourceId::Name("ConfigBlob".to_owned()),
                    ResourceId::Id(101),
                    ResourceId::Id(202),
                ]
            );
            assert_eq!(
                full_ctx.reentrant_size,
                Some(b"PAYLOAD_101_EN".len() as u32)
            );

            // Early stop when callback returns 0
            let mut stop_ctx = CollectCtx {
                expected_hmod: primary_hmod,
                names: Vec::new(),
                stop_after: Some(2),
                reentrant_size: None,
            };
            let stopped = fn_enum_w(
                primary_hmod,
                RT_RCDATA as usize as *const u16,
                enum_cb as *const () as usize,
                (&mut stop_ctx as *mut CollectCtx) as isize,
            );
            assert_eq!(stopped, 0);
            assert_eq!(stop_ctx.names.len(), 2);

            // Null / low-address callback or missing type
            assert_eq!(fn_enum_w(0, RT_RCDATA as usize as *const u16, 0, 0), 0);
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(fn_enum_w(0, RT_RCDATA as usize as *const u16, 0x1234, 0), 0);
            assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);

            assert_eq!(
                fn_enum_w(
                    0,
                    RT_BITMAP as usize as *const u16,
                    enum_cb as *const () as usize,
                    0
                ),
                0
            );
            assert_eq!(state.last_error(), ERROR_RESOURCE_TYPE_NOT_FOUND);
        }

        // Unregistering module invalidates previously issued handles cleanly
        let hr = unsafe {
            state.find_resource_ex_w(
                primary_hmod,
                RT_MANIFEST as usize as *const u16,
                1usize as *const u16,
                0,
            )
        };
        assert_ne!(hr, 0);
        let hg = state.load_resource(primary_hmod, hr);
        assert_ne!(hg, 0);
        assert!(state.unregister_module(primary_hmod));
        assert_eq!(state.load_resource(primary_hmod, hr), 0);
        assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);
        assert!(state.lock_resource(hg).is_null());
        assert_eq!(state.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);
    }

    #[test]
    fn register_mapped_image_and_standalone_state_isolation() {
        let pe_bytes = build_synthetic_pe64_multi_rsrc();
        let pe = Pe64Image::parse(&pe_bytes).expect("parse synthetic PE");
        let dir = pe_resource_directory(&pe).expect(".rsrc present");
        let rsrc_sec = pe
            .sections
            .iter()
            .find(|s| s.virtual_address == dir.virtual_address)
            .expect(".rsrc section present");
        let raw_off = rsrc_sec.pointer_to_raw_data as usize;
        let rsrc_slice = &pe_bytes[raw_off..raw_off + dir.size as usize];

        let mut mapped = vec![0u8; dir.virtual_address as usize + rsrc_slice.len()];
        mapped[dir.virtual_address as usize..].copy_from_slice(rsrc_slice);

        let isolated_a = Kernel32RsrcState::new();
        let isolated_b = Kernel32RsrcState::new();
        let count = isolated_a
            .register_mapped_image(0, &mapped, dir.virtual_address, dir.size)
            .expect("register mapped image");
        assert_eq!(count, 6);

        let hr_a = unsafe {
            isolated_a.find_resource_ex_w(
                0,
                RT_MANIFEST as usize as *const u16,
                1usize as *const u16,
                0,
            )
        };
        assert_ne!(hr_a, 0);
        assert_eq!(isolated_a.sizeof_resource(0, hr_a), 11);

        // Second isolated state sees no modules
        let hr_b = unsafe {
            isolated_b.find_resource_ex_w(
                0,
                RT_MANIFEST as usize as *const u16,
                1usize as *const u16,
                0,
            )
        };
        assert_eq!(hr_b, 0);
        assert_eq!(isolated_b.last_error(), ERROR_RESOURCE_DATA_NOT_FOUND);
    }
}
