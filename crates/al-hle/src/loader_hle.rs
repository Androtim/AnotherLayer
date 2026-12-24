//! Dynamic module loader (`LoadLibrary*`, `GetModuleHandle*`, `GetProcAddress`,
//! `FreeLibrary`, `GetModuleFileName*`) wired to API-Set resolution, plus
//! pure-std OS-backed `BCryptGenRandom` CSPRNG (zero external crates).

use crate::resolver::{classify_import, resolve_ordinal_symbol, ImportResolution};
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use al_loader::{canonical_module_name, normalize_dll_name, ApiSetResolver, ImportSymbol};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

/// Standard Win32 error codes used by module loader shims.
pub const ERROR_SUCCESS: u32 = 0;
pub const ERROR_INVALID_HANDLE: u32 = 6;
pub const ERROR_MOD_NOT_FOUND: u32 = 126;
pub const ERROR_PROC_NOT_FOUND: u32 = 127;

/// NTSTATUS success code returned by `BCryptGenRandom`.
pub const NTSTATUS_SUCCESS: u32 = 0;
/// NTSTATUS invalid parameter code for bad `BCryptGenRandom` requests.
pub const NTSTATUS_INVALID_PARAMETER: u32 = 0xC000_000D;

const DEFAULT_GUEST_PATH: &str = "C:\\Program Files\\AnotherLayer\\guest.exe";
const DEFAULT_GUEST_MODULE_NAME: &str = "guest.exe";
const BASE_HMODULE_ADDR: u64 = 0x0000_7FFE_4000_0000;
const HMODULE_STEP: u64 = 0x0001_0000;
const SYNTHETIC_PROC_BASE: u64 = 0x0000_7FFD_8000_0000;
const MAX_BCRYPT_RANDOM_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of modules tracked in [`DynamicModuleRegistry`].
pub const MAX_REGISTERED_MODULES: usize = 1024;
/// Maximum number of named exports cached per module.
pub const MAX_EXPORTS_PER_MODULE: usize = 8192;
/// Maximum accepted module name byte length.
pub const MAX_MODULE_NAME_BYTES: usize = 512;
/// Maximum accepted export symbol name byte length.
pub const MAX_SYMBOL_NAME_BYTES: usize = 512;
/// Maximum accepted module path byte length.
pub const MAX_MODULE_PATH_BYTES: usize = 4096;

fn is_valid_bounded_str(s: &str, max_bytes: usize) -> bool {
    !s.is_empty() && s.len() <= max_bytes && !s.contains('\0')
}

const BUILTIN_SYSTEM_MODULES: &[&str] = &[
    "kernel32.dll",
    "kernelbase.dll",
    "ntdll.dll",
    "ucrtbase.dll",
    "user32.dll",
    "gdi32.dll",
    "bcrypt.dll",
    "advapi32.dll",
    "ws2_32.dll",
    "combase.dll",
    "ole32.dll",
    "shell32.dll",
    "version.dll",
    "winmm.dll",
    "d3d12.dll",
    "dxgi.dll",
    "d3dcompiler_47.dll",
    "d3dcompiler_46.dll",
    "d3dcompiler_43.dll",
    "xaudio2_9.dll",
    "gameinput.dll",
    "xinput1_4.dll",
    "xgameruntime.dll",
];

/// Lookup selector passed to [`DynamicModuleRegistry::get_proc_address`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcLookup<'a> {
    Name(&'a str),
    Ordinal(u16),
}

#[derive(Debug, Clone)]
struct ModuleEntry {
    hmodule: u64,
    full_path: String,
    ref_count: u32,
    pinned: bool,
    exports_by_name: BTreeMap<String, u64>,
    ordinal_to_name: BTreeMap<u16, String>,
}

#[derive(Debug)]
struct RegistryState {
    resolver: ApiSetResolver,
    guest_hmodule: u64,
    next_hmodule: u64,
    next_synthetic_proc: u64,
    modules_by_name: BTreeMap<String, ModuleEntry>,
    hmodule_to_name: BTreeMap<u64, String>,
}

impl RegistryState {
    fn new() -> Self {
        let mut state = Self {
            resolver: ApiSetResolver::new(),
            guest_hmodule: 0x0000_0001_4000_0000,
            next_hmodule: BASE_HMODULE_ADDR,
            next_synthetic_proc: SYNTHETIC_PROC_BASE,
            modules_by_name: BTreeMap::new(),
            hmodule_to_name: BTreeMap::new(),
        };
        state.register_entry(
            DEFAULT_GUEST_MODULE_NAME,
            state.guest_hmodule,
            DEFAULT_GUEST_PATH,
            true,
        );
        for &builtin in BUILTIN_SYSTEM_MODULES {
            let hmod = state.alloc_hmodule();
            let path = format!("C:\\Windows\\System32\\{builtin}");
            state.register_entry(builtin, hmod, &path, true);
        }
        state
    }

    fn alloc_hmodule(&mut self) -> u64 {
        let h = self.next_hmodule;
        self.next_hmodule = self.next_hmodule.saturating_add(HMODULE_STEP);
        h
    }

    fn register_entry(
        &mut self,
        canonical_name: &str,
        hmodule: u64,
        full_path: &str,
        pinned: bool,
    ) {
        let key = canonical_name.to_ascii_lowercase();
        let entry = ModuleEntry {
            hmodule,
            full_path: full_path.to_owned(),
            ref_count: 1,
            pinned,
            exports_by_name: BTreeMap::new(),
            ordinal_to_name: BTreeMap::new(),
        };
        self.hmodule_to_name.insert(hmodule, key.clone());
        self.modules_by_name.insert(key, entry);
    }

    fn alloc_synthetic_proc(&mut self) -> u64 {
        let addr = self.next_synthetic_proc;
        self.next_synthetic_proc = self.next_synthetic_proc.saturating_add(16);
        addr
    }
}

/// Thread-safe dynamic module table (`LoadLibrary*`, `GetModuleHandle*`, `GetProcAddress`,
/// `FreeLibrary`, `GetModuleFileName*`) integrated with Windows API-Set canonicalization.
#[derive(Debug)]
pub struct DynamicModuleRegistry {
    state: Mutex<RegistryState>,
    last_error: AtomicU32,
}

impl Default for DynamicModuleRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicModuleRegistry {
    /// Creates a module registry pre-populated with canonical Win64 HLE system DLLs.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(RegistryState::new()),
            last_error: AtomicU32::new(ERROR_SUCCESS),
        }
    }

    /// Registers or updates the primary guest executable (`GetModuleHandleW(NULL)`).
    pub fn register_guest_image(&self, module_name: &str, image_base: u64, full_path: &str) {
        let trimmed_name = module_name.trim();
        let trimmed_path = full_path.trim();
        if image_base == 0
            || !is_valid_bounded_str(trimmed_name, MAX_MODULE_NAME_BYTES)
            || !is_valid_bounded_str(trimmed_path, MAX_MODULE_PATH_BYTES)
        {
            return;
        }
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old_guest = st.guest_hmodule;
        st.hmodule_to_name.remove(&old_guest);
        st.modules_by_name.retain(|_, v| v.hmodule != old_guest);
        st.guest_hmodule = image_base;
        let key = trimmed_name.to_ascii_lowercase();
        st.register_entry(&key, image_base, trimmed_path, true);
    }

    /// Registers a concrete export address (for example an executable Win64 HLE thunk)
    /// and optional ordinal alias on `dll_name`.
    pub fn register_export(
        &self,
        dll_name: &str,
        symbol_name: &str,
        addr: u64,
        ordinal: Option<u16>,
    ) {
        let trimmed_dll = dll_name.trim();
        if !is_valid_bounded_str(trimmed_dll, MAX_MODULE_NAME_BYTES)
            || !is_valid_bounded_str(symbol_name, MAX_SYMBOL_NAME_BYTES)
        {
            return;
        }
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let canonical = st.resolver.resolve(trimmed_dll).canonical_module;
        if !is_valid_bounded_str(&canonical, MAX_MODULE_NAME_BYTES) {
            return;
        }
        if !st.modules_by_name.contains_key(&canonical) {
            if st.modules_by_name.len() >= MAX_REGISTERED_MODULES {
                return;
            }
            let hmod = st.alloc_hmodule();
            let path = format!("C:\\Windows\\System32\\{canonical}");
            st.register_entry(&canonical, hmod, &path, false);
        }
        if let Some(entry) = st.modules_by_name.get_mut(&canonical) {
            if !entry.exports_by_name.contains_key(symbol_name)
                && entry.exports_by_name.len() >= MAX_EXPORTS_PER_MODULE
            {
                return;
            }
            entry.exports_by_name.insert(symbol_name.to_owned(), addr);
            if let Some(ord) = ordinal {
                entry.ordinal_to_name.insert(ord, symbol_name.to_owned());
            }
        }
    }

    /// Registers an additional loadable module and optional synthetic HLE path.
    pub fn register_custom_module(&self, dll_name: &str, full_path: &str, pinned: bool) -> u64 {
        let trimmed_dll = dll_name.trim();
        let trimmed_path = full_path.trim();
        if !is_valid_bounded_str(trimmed_dll, MAX_MODULE_NAME_BYTES)
            || !is_valid_bounded_str(trimmed_path, MAX_MODULE_PATH_BYTES)
        {
            self.set_last_error(ERROR_MOD_NOT_FOUND);
            return 0;
        }
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let normalized = normalize_dll_name(trimmed_dll);
        if !is_valid_bounded_str(&normalized, MAX_MODULE_NAME_BYTES) {
            self.set_last_error(ERROR_MOD_NOT_FOUND);
            return 0;
        }
        if let Some(existing) = st.modules_by_name.get(&normalized) {
            return existing.hmodule;
        }
        if st.modules_by_name.len() >= MAX_REGISTERED_MODULES {
            self.set_last_error(ERROR_MOD_NOT_FOUND);
            return 0;
        }
        let hmod = st.alloc_hmodule();
        st.register_entry(&normalized, hmod, trimmed_path, pinned);
        hmod
    }

    /// Returns the most recent Win32 loader error code (`GetLastError`).
    #[must_use]
    pub fn get_last_error(&self) -> u32 {
        self.last_error.load(Ordering::Acquire)
    }

    /// Sets the Win32 last-error code (`SetLastError`).
    pub fn set_last_error(&self, err: u32) {
        self.last_error.store(err, Ordering::Release);
    }

    /// `LoadLibraryA` / `LoadLibraryW` shim.
    pub fn load_library(
        &self,
        dll_name: &str,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Result<u64, u32> {
        let api_sym = if wide { "LoadLibraryW" } else { "LoadLibraryA" };
        let trimmed = dll_name.trim();
        if !is_valid_bounded_str(trimmed, MAX_MODULE_NAME_BYTES) {
            self.set_last_error(ERROR_MOD_NOT_FOUND);
            recorder.record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
            return Err(ERROR_MOD_NOT_FOUND);
        }

        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let res = st.resolver.resolve(trimmed);
        let canonical = res.canonical_module.clone();
        if let Some(entry) = st.modules_by_name.get_mut(&canonical) {
            entry.ref_count = entry.ref_count.saturating_add(1);
            let hmod = entry.hmodule;
            self.set_last_error(ERROR_SUCCESS);
            recorder.record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert(
                "requested".to_owned(),
                TelemetryValue::Str(trimmed.to_owned()),
            );
            fields.insert("canonical".to_owned(), TelemetryValue::Str(canonical));
            fields.insert("hmodule".to_owned(), TelemetryValue::U64(hmod));
            recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.load_library",
                None,
                format!("{api_sym}({trimmed}) -> 0x{hmod:016x}"),
                fields,
            );
            return Ok(hmod);
        }

        self.set_last_error(ERROR_MOD_NOT_FOUND);
        recorder.record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
        Err(ERROR_MOD_NOT_FOUND)
    }

    /// `GetModuleHandleA` / `GetModuleHandleW` shim (`None` returns the primary guest image).
    pub fn get_module_handle(
        &self,
        module_name: Option<&str>,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Result<u64, u32> {
        let api_sym = if wide {
            "GetModuleHandleW"
        } else {
            "GetModuleHandleA"
        };
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = match module_name.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(st.guest_hmodule),
            Some(name) => {
                if !is_valid_bounded_str(name, MAX_MODULE_NAME_BYTES) {
                    Err(ERROR_MOD_NOT_FOUND)
                } else {
                    let lower = name.to_ascii_lowercase();
                    if let Some(entry) = st.modules_by_name.get(&lower) {
                        Ok(entry.hmodule)
                    } else {
                        let canonical = st.resolver.resolve(name).canonical_module;
                        st.modules_by_name
                            .get(&canonical)
                            .map(|e| e.hmodule)
                            .ok_or(ERROR_MOD_NOT_FOUND)
                    }
                }
            }
        };
        recorder.record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
        match result {
            Ok(hmod) => {
                self.set_last_error(ERROR_SUCCESS);
                Ok(hmod)
            }
            Err(err) => {
                self.set_last_error(err);
                Err(err)
            }
        }
    }

    /// `GetProcAddress` shim supporting symbol name and ordinal (`#ord`) lookups.
    pub fn get_proc_address(
        &self,
        hmodule: u64,
        lookup: ProcLookup<'_>,
        recorder: &FlightRecorder,
    ) -> Result<u64, u32> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(canonical_name) = st.hmodule_to_name.get(&hmodule).cloned() else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            recorder.record_hle_call(
                "KERNEL32.dll",
                "GetProcAddress",
                HleCallDisposition::Handled,
            );
            return Err(ERROR_INVALID_HANDLE);
        };

        let resolved_name = match lookup {
            ProcLookup::Name(sym) => {
                if !is_valid_bounded_str(sym, MAX_SYMBOL_NAME_BYTES) {
                    self.set_last_error(ERROR_PROC_NOT_FOUND);
                    recorder.record_hle_call(
                        "KERNEL32.dll",
                        "GetProcAddress",
                        HleCallDisposition::Handled,
                    );
                    return Err(ERROR_PROC_NOT_FOUND);
                }
                sym.to_owned()
            }
            ProcLookup::Ordinal(ord) => {
                let custom = st
                    .modules_by_name
                    .get(&canonical_name)
                    .and_then(|e| e.ordinal_to_name.get(&ord).cloned());
                if let Some(name) = custom {
                    name
                } else if let Some(known) = resolve_ordinal_symbol(&canonical_name, ord) {
                    known.to_owned()
                } else {
                    self.set_last_error(ERROR_PROC_NOT_FOUND);
                    recorder.record_hle_call(
                        "KERNEL32.dll",
                        "GetProcAddress",
                        HleCallDisposition::Handled,
                    );
                    return Err(ERROR_PROC_NOT_FOUND);
                }
            }
        };

        if let Some(addr) = st
            .modules_by_name
            .get(&canonical_name)
            .and_then(|e| e.exports_by_name.get(&resolved_name).copied())
        {
            self.set_last_error(ERROR_SUCCESS);
            recorder.record_hle_call(
                "KERNEL32.dll",
                "GetProcAddress",
                HleCallDisposition::Handled,
            );
            return Ok(addr);
        }

        // Fall back to known HLE / stubbed / forwarded symbol table and assign a stable token address.
        let sym_meta = ImportSymbol::ByName {
            hint: 0,
            name: resolved_name.clone(),
        };
        let classification = classify_import(&canonical_name, &sym_meta);
        if matches!(
            classification,
            ImportResolution::HleImplemented
                | ImportResolution::HleStubbed
                | ImportResolution::NativeHostForward
        ) {
            let synthetic = st.alloc_synthetic_proc();
            if let Some(entry) = st.modules_by_name.get_mut(&canonical_name) {
                if entry.exports_by_name.len() < MAX_EXPORTS_PER_MODULE {
                    entry.exports_by_name.insert(resolved_name, synthetic);
                }
            }
            self.set_last_error(ERROR_SUCCESS);
            recorder.record_hle_call(
                "KERNEL32.dll",
                "GetProcAddress",
                HleCallDisposition::Handled,
            );
            return Ok(synthetic);
        }

        self.set_last_error(ERROR_PROC_NOT_FOUND);
        recorder.record_hle_call(
            "KERNEL32.dll",
            "GetProcAddress",
            HleCallDisposition::Handled,
        );
        Err(ERROR_PROC_NOT_FOUND)
    }

    /// Looks up a canonical DLL name and export symbol directly (for binder / delay-import resolution).
    #[must_use]
    pub fn resolve_export_for_module(
        &self,
        dll_name: &str,
        symbol: &ImportSymbol,
    ) -> Option<(u64, u64)> {
        if !is_valid_bounded_str(dll_name.trim(), MAX_MODULE_NAME_BYTES) {
            return None;
        }
        let canonical = canonical_module_name(dll_name);
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = st.modules_by_name.get(&canonical)?;
        let sym_name = match symbol {
            ImportSymbol::ByName { name, .. } => {
                if !is_valid_bounded_str(name, MAX_SYMBOL_NAME_BYTES) {
                    return None;
                }
                name.as_str()
            }
            ImportSymbol::ByOrdinal(ord) => entry
                .ordinal_to_name
                .get(ord)
                .map(String::as_str)
                .or_else(|| resolve_ordinal_symbol(&canonical, *ord))?,
        };
        entry
            .exports_by_name
            .get(sym_name)
            .copied()
            .map(|addr| (entry.hmodule, addr))
    }

    /// `FreeLibrary` shim decrementing refcount and unloading unpinned dynamic modules at zero.
    pub fn free_library(&self, hmodule: u64, recorder: &FlightRecorder) -> bool {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        recorder.record_hle_call("KERNEL32.dll", "FreeLibrary", HleCallDisposition::Handled);

        let Some(name) = st.hmodule_to_name.get(&hmodule).cloned() else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return false;
        };
        let mut remove_module = false;
        if let Some(entry) = st.modules_by_name.get_mut(&name) {
            if entry.ref_count > 1 {
                entry.ref_count -= 1;
            } else if !entry.pinned {
                remove_module = true;
            }
        }
        if remove_module {
            st.modules_by_name.remove(&name);
            st.hmodule_to_name.remove(&hmodule);
        }
        self.set_last_error(ERROR_SUCCESS);
        true
    }

    /// `GetModuleFileNameW` / `GetModuleFileNameA` shim (`0` / `None` resolves primary guest exe).
    pub fn get_module_file_name(
        &self,
        hmodule: Option<u64>,
        wide: bool,
        recorder: &FlightRecorder,
    ) -> Result<String, u32> {
        let api_sym = if wide {
            "GetModuleFileNameW"
        } else {
            "GetModuleFileNameA"
        };
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target_hmod = match hmodule {
            None | Some(0) => st.guest_hmodule,
            Some(h) => h,
        };
        let found = st
            .hmodule_to_name
            .get(&target_hmod)
            .and_then(|name| st.modules_by_name.get(name))
            .map(|e| e.full_path.clone());
        recorder.record_hle_call("KERNEL32.dll", api_sym, HleCallDisposition::Handled);
        match found {
            Some(path) => {
                self.set_last_error(ERROR_SUCCESS);
                Ok(path)
            }
            None => {
                self.set_last_error(ERROR_MOD_NOT_FOUND);
                Err(ERROR_MOD_NOT_FOUND)
            }
        }
    }
}

/// Generates cryptographically strong OS-backed random bytes (`BCryptGenRandom`)
/// using pure `std` + OS entropy (Windows CNG `BCryptGenRandom` / Unix `/dev/urandom`),
/// with zero third-party crates.
pub fn bcrypt_gen_random(buf: &mut [u8], recorder: &FlightRecorder) -> Result<u32, AlError> {
    if buf.len() > MAX_BCRYPT_RANDOM_BYTES {
        return Err(AlError::invalid_input(
            "hle::bcrypt_gen_random",
            format!("requested byte length {} exceeds max", buf.len()),
        ));
    }

    let source = fill_os_csprng(buf)?;
    recorder.record_hle_call("bcrypt.dll", "BCryptGenRandom", HleCallDisposition::Handled);
    let mut fields = BTreeMap::new();
    fields.insert(
        "len_bytes".to_owned(),
        TelemetryValue::U64(buf.len() as u64),
    );
    fields.insert("source".to_owned(), TelemetryValue::Str(source.to_owned()));
    recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.bcrypt_gen_random",
        None,
        format!("BCryptGenRandom({} B) via {source}", buf.len()),
        fields,
    );
    Ok(NTSTATUS_SUCCESS)
}

/// Allocates and fills `len` cryptographically strong random bytes (`BCryptGenRandom`).
pub fn bcrypt_gen_random_vec(len: usize, recorder: &FlightRecorder) -> Result<Vec<u8>, AlError> {
    if len > MAX_BCRYPT_RANDOM_BYTES {
        return Err(AlError::invalid_input(
            "hle::bcrypt_gen_random",
            format!("requested byte length {len} exceeds max"),
        ));
    }
    let mut out = vec![0u8; len];
    let _ = bcrypt_gen_random(&mut out, recorder)?;
    Ok(out)
}

fn fill_os_csprng(buf: &mut [u8]) -> Result<&'static str, AlError> {
    if buf.is_empty() {
        return Ok("empty");
    }

    #[cfg(target_os = "windows")]
    {
        if try_windows_bcrypt_gen_random(buf) {
            return Ok("windows_bcrypt");
        }
    }

    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            if f.read_exact(buf).is_ok() {
                return Ok("unix_urandom");
            }
        }
    }

    fill_std_entropy_fallback(buf)?;
    Ok("std_random_state")
}

#[cfg(target_os = "windows")]
fn try_windows_bcrypt_gen_random(buf: &mut [u8]) -> bool {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    use core::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }

    let Ok(len_u32) = u32::try_from(buf.len()) else {
        return false;
    };
    unsafe {
        let bcrypt_mod = LoadLibraryA(c"bcrypt.dll".as_ptr().cast::<u8>());
        if !bcrypt_mod.is_null() {
            let fn_addr = GetProcAddress(bcrypt_mod, c"BCryptGenRandom".as_ptr().cast::<u8>());
            if !fn_addr.is_null() {
                let func: extern "system" fn(*mut c_void, *mut u8, u32, u32) -> i32 =
                    std::mem::transmute(fn_addr);
                if func(
                    core::ptr::null_mut(),
                    buf.as_mut_ptr(),
                    len_u32,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                ) == 0
                {
                    return true;
                }
            }
        }
    }
    false
}

fn fill_std_entropy_fallback(buf: &mut [u8]) -> Result<(), AlError> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    static COUNTER: AtomicU64 = AtomicU64::new(1);
    for chunk in buf.chunks_mut(8) {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
        let word = hasher.finish().to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
    if buf.is_empty() {
        return Err(AlError::new(
            ErrorKind::InvalidInput,
            "hle::bcrypt_gen_random",
            "unreachable empty slice",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "loader-hle-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn resolves_apiset_load_library_get_proc_address_by_name_and_ordinal() {
        let rec = test_recorder();
        let reg = DynamicModuleRegistry::new();
        reg.register_guest_image("boot.exe", 0x0000_0001_4200_0000, "T:\\bin\\boot.exe");

        assert_eq!(
            reg.get_module_handle(None, true, &rec).unwrap(),
            0x0000_0001_4200_0000
        );
        assert_eq!(
            reg.get_module_file_name(None, true, &rec).unwrap(),
            "T:\\bin\\boot.exe"
        );

        let h_api = reg
            .load_library("api-ms-win-core-processthreads-l1-1-0.dll", true, &rec)
            .expect("API-Set LoadLibraryW resolves");
        let h_k32 = reg
            .get_module_handle(Some("KERNEL32.DLL"), false, &rec)
            .expect("kernel32 lookup succeeds");
        assert_eq!(h_api, h_k32);

        reg.register_export("kernel32.dll", "GetSystemInfo", 0x0000_7FFE_1111_2222, None);
        assert_eq!(
            reg.get_proc_address(h_api, ProcLookup::Name("GetSystemInfo"), &rec)
                .unwrap(),
            0x0000_7FFE_1111_2222
        );

        // Ordinal lookup on gameinput.dll#1 -> GameInputCreate
        let h_gi = reg
            .load_library("gameinput.dll", true, &rec)
            .expect("gameinput loads");
        reg.register_export(
            "gameinput.dll",
            "GameInputCreate",
            0x0000_7FFE_3333_4444,
            None,
        );
        assert_eq!(
            reg.get_proc_address(h_gi, ProcLookup::Ordinal(1), &rec)
                .unwrap(),
            0x0000_7FFE_3333_4444
        );

        assert!(reg.free_library(h_gi, &rec));
        assert!(reg
            .load_library("nonexistent_vendor_plugin.dll", false, &rec)
            .is_err());
        assert_eq!(reg.get_last_error(), ERROR_MOD_NOT_FOUND);
    }

    #[test]
    fn bcrypt_gen_random_produces_non_zero_unique_csprng_blocks() {
        let rec = test_recorder();
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        assert_eq!(bcrypt_gen_random(&mut a, &rec).unwrap(), NTSTATUS_SUCCESS);
        assert_eq!(bcrypt_gen_random(&mut b, &rec).unwrap(), NTSTATUS_SUCCESS);
        assert!(a.iter().any(|&x| x != 0));
        assert_ne!(a, b);
        assert_eq!(rec.snapshot(16).rows_lost, 0);
    }
}
