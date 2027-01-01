//! Pure-Rust sandboxed in-memory Windows Registry, ETW no-ops, and CryptoAPI CSPRNG
//! shims for `advapi32.dll`. Never touches the host Windows registry.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/evntprov/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wincrypt/

use super::bcrypt::fill_os_csprng;
use super::{
    default_os_ext, is_canonical_user_ptr, read_cstr_bounded, read_wstr_bounded,
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_MORE_DATA, ERROR_NO_MORE_ITEMS, ERROR_SUCCESS, ERROR_UNSUPPORTED_TYPE,
};
use crate::d3d12_com::Guid;
use al_core::{FlightRecorder, HleCallDisposition};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const ADVAPI32_DLL: &str = "advapi32.dll";
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const MAX_REG_OPEN_HANDLES: usize = 4_096;
const MAX_REG_KEY_DEPTH: usize = 64;
const MAX_REG_KEY_NAME_LEN: usize = 255;
const MAX_REG_VALUE_NAME_LEN: usize = 16_383;
const MAX_REG_SUBKEYS_PER_NODE: usize = 4_096;
const MAX_REG_VALUES_PER_NODE: usize = 4_096;
const MAX_REG_VALUE_BYTES: usize = 1024 * 1024;
const MAX_CRYPT_PROVIDERS: usize = 4_096;

#[inline]
fn is_valid_reg_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && is_canonical_user_ptr(ptr as usize)
}

#[inline]
fn is_valid_reg_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && is_canonical_user_ptr(ptr as usize)
}

/// Predefined Win64 `HKEY` root constants (sign-extended `(ULONG_PTR)(LONG)0x8000_000x`).
pub const HKEY_CLASSES_ROOT: usize = 0xFFFF_FFFF_8000_0000usize;
pub const HKEY_CURRENT_USER: usize = 0xFFFF_FFFF_8000_0001usize;
pub const HKEY_LOCAL_MACHINE: usize = 0xFFFF_FFFF_8000_0002usize;
pub const HKEY_USERS: usize = 0xFFFF_FFFF_8000_0003usize;
pub const HKEY_PERFORMANCE_DATA: usize = 0xFFFF_FFFF_8000_0004usize;
pub const HKEY_CURRENT_CONFIG: usize = 0xFFFF_FFFF_8000_0005usize;

/// Registry value data types (`winnt.h`).
pub const REG_NONE: u32 = 0;
pub const REG_SZ: u32 = 1;
pub const REG_EXPAND_SZ: u32 = 2;
pub const REG_BINARY: u32 = 3;
pub const REG_DWORD: u32 = 4;
pub const REG_MULTI_SZ: u32 = 7;
pub const REG_QWORD: u32 = 11;

/// `RegCreateKeyEx` disposition values.
pub const REG_CREATED_NEW_KEY: u32 = 1;
pub const REG_OPENED_EXISTING_KEY: u32 = 2;

/// `RegGetValueW` type filter flags (`RRF_*`).
pub const RRF_RT_REG_NONE: u32 = 0x0000_0001;
pub const RRF_RT_REG_SZ: u32 = 0x0000_0002;
pub const RRF_RT_REG_EXPAND_SZ: u32 = 0x0000_0004;
pub const RRF_RT_REG_BINARY: u32 = 0x0000_0008;
pub const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
pub const RRF_RT_REG_MULTI_SZ: u32 = 0x0000_0020;
pub const RRF_RT_REG_QWORD: u32 = 0x0000_0040;
pub const RRF_RT_ANY: u32 = 0x0000_FFFF;
pub const RRF_NOEXPAND: u32 = 0x1000_0000;
pub const RRF_ZEROONFAILURE: u32 = 0x2000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RootHive {
    ClassesRoot,
    CurrentUser,
    LocalMachine,
    Users,
    PerformanceData,
    CurrentConfig,
}

impl RootHive {
    const fn from_hkey(raw: usize) -> Option<Self> {
        let low = raw as u32;
        let is_predef = raw == (low as i32 as isize as usize) || raw == (low as usize);
        if !is_predef {
            return None;
        }
        match low {
            0x8000_0000 => Some(Self::ClassesRoot),
            0x8000_0001 => Some(Self::CurrentUser),
            0x8000_0002 => Some(Self::LocalMachine),
            0x8000_0003 => Some(Self::Users),
            0x8000_0004 => Some(Self::PerformanceData),
            0x8000_0005 => Some(Self::CurrentConfig),
            _ => None,
        }
    }
}

/// Stored registry value entry (wide UTF-16LE canonical storage for string types).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryValue {
    pub name: String,
    pub reg_type: u32,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
struct RegistryNode {
    original_name: String,
    read_only: bool,
    subkeys: BTreeMap<String, RegistryNode>,
    values: BTreeMap<String, RegistryValue>,
}

impl RegistryNode {
    fn new(original_name: &str, read_only: bool) -> Self {
        Self {
            original_name: original_name.to_owned(),
            read_only,
            subkeys: BTreeMap::new(),
            values: BTreeMap::new(),
        }
    }

    fn set_str(&mut self, name: &str, reg_type: u32, text: &str) {
        let mut bytes = Vec::with_capacity((text.len() + 1) * 2);
        for unit in text.encode_utf16().chain(std::iter::once(0)) {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        self.values.insert(
            name.to_ascii_lowercase(),
            RegistryValue {
                name: name.to_owned(),
                reg_type,
                data: bytes,
            },
        );
    }

    fn set_dword(&mut self, name: &str, val: u32) {
        self.values.insert(
            name.to_ascii_lowercase(),
            RegistryValue {
                name: name.to_owned(),
                reg_type: REG_DWORD,
                data: val.to_le_bytes().to_vec(),
            },
        );
    }
}

#[derive(Debug)]
struct RegistryInner {
    roots: BTreeMap<RootHive, RegistryNode>,
    open_handles: BTreeMap<u64, (RootHive, Vec<String>)>,
}

impl RegistryInner {
    fn new_seeded() -> Self {
        let mut roots = BTreeMap::new();
        roots.insert(
            RootHive::ClassesRoot,
            RegistryNode::new("HKEY_CLASSES_ROOT", false),
        );
        roots.insert(
            RootHive::CurrentUser,
            RegistryNode::new("HKEY_CURRENT_USER", false),
        );
        roots.insert(
            RootHive::LocalMachine,
            RegistryNode::new("HKEY_LOCAL_MACHINE", false),
        );
        roots.insert(RootHive::Users, RegistryNode::new("HKEY_USERS", false));
        roots.insert(
            RootHive::PerformanceData,
            RegistryNode::new("HKEY_PERFORMANCE_DATA", true),
        );
        roots.insert(
            RootHive::CurrentConfig,
            RegistryNode::new("HKEY_CURRENT_CONFIG", false),
        );

        let mut inner = Self {
            roots,
            open_handles: BTreeMap::new(),
        };
        inner.seed_safe_os_hardware_keys();
        inner
    }

    fn seed_path(
        &mut self,
        hive: RootHive,
        segments: &[&str],
        read_only: bool,
    ) -> &mut RegistryNode {
        let mut cur = self.roots.get_mut(&hive).expect("root hive exists");
        for &seg in segments {
            let key = seg.to_ascii_lowercase();
            cur = cur
                .subkeys
                .entry(key)
                .or_insert_with(|| RegistryNode::new(seg, false));
        }
        cur.read_only = read_only;
        cur
    }

    fn seed_safe_os_hardware_keys(&mut self) {
        let win_nt = self.seed_path(
            RootHive::LocalMachine,
            &["SOFTWARE", "Microsoft", "Windows NT", "CurrentVersion"],
            true,
        );
        win_nt.set_str("ProductName", REG_SZ, "Windows 10 Pro");
        win_nt.set_str("CurrentVersion", REG_SZ, "6.3");
        win_nt.set_str("CurrentBuild", REG_SZ, "19045");
        win_nt.set_str("CurrentBuildNumber", REG_SZ, "19045");
        win_nt.set_str("DisplayVersion", REG_SZ, "22H2");
        win_nt.set_str("EditionID", REG_SZ, "Professional");
        win_nt.set_str("SystemRoot", REG_SZ, "C:\\Windows");
        win_nt.set_dword("CurrentMajorVersionNumber", 10);
        win_nt.set_dword("CurrentMinorVersionNumber", 0);
        win_nt.set_dword("UBR", 3803);

        let cpu0 = self.seed_path(
            RootHive::LocalMachine,
            &["HARDWARE", "DESCRIPTION", "System", "CentralProcessor", "0"],
            true,
        );
        cpu0.set_str(
            "ProcessorNameString",
            REG_SZ,
            "AnotherLayer Virtual x86_64 Processor",
        );
        cpu0.set_str(
            "Identifier",
            REG_SZ,
            "Intel64 Family 6 Model 158 Stepping 10",
        );
        cpu0.set_str("VendorIdentifier", REG_SZ, "GenuineIntel");
        cpu0.set_dword("~MHz", 3600);

        let bios = self.seed_path(
            RootHive::LocalMachine,
            &["HARDWARE", "DESCRIPTION", "System", "BIOS"],
            true,
        );
        bios.set_str("SystemManufacturer", REG_SZ, "AnotherLayer");
        bios.set_str("SystemProductName", REG_SZ, "AnotherLayer Win64 Sandbox");

        let dx = self.seed_path(
            RootHive::LocalMachine,
            &["SOFTWARE", "Microsoft", "DirectX"],
            true,
        );
        dx.set_str("Version", REG_SZ, "4.09.00.0904");

        // Seed standard Windows NT Fonts registry entries pointing to real
        // read-only system TrueType fonts when present on Linux hosts so Win32
        // apps that look up Segoe UI / Arial via the registry do not fail.
        let fonts = self.seed_path(
            RootHive::LocalMachine,
            &[
                "SOFTWARE",
                "Microsoft",
                "Windows NT",
                "CurrentVersion",
                "Fonts",
            ],
            true,
        );
        let sans_font = first_existing_font(&[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ])
        .unwrap_or("segoeui.ttf");
        let sans_bold_font = first_existing_font(&[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        ])
        .unwrap_or(sans_font);
        let mono_font = first_existing_font(&[
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
        ])
        .unwrap_or(sans_font);
        let serif_font = first_existing_font(&[
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        ])
        .unwrap_or(sans_font);
        fonts.set_str("Segoe UI (TrueType)", REG_SZ, sans_font);
        fonts.set_str("Segoe UI Bold (TrueType)", REG_SZ, sans_bold_font);
        fonts.set_str("Arial (TrueType)", REG_SZ, sans_font);
        fonts.set_str("Arial Bold (TrueType)", REG_SZ, sans_bold_font);
        fonts.set_str("Calibri (TrueType)", REG_SZ, sans_font);
        fonts.set_str("Tahoma (TrueType)", REG_SZ, sans_font);
        fonts.set_str("Verdana (TrueType)", REG_SZ, sans_font);
        fonts.set_str("Consolas (TrueType)", REG_SZ, mono_font);
        fonts.set_str("Courier New (TrueType)", REG_SZ, mono_font);
        fonts.set_str("Times New Roman (TrueType)", REG_SZ, serif_font);

        let _ = self.seed_path(
            RootHive::LocalMachine,
            &["SOFTWARE", "Khronos", "Vulkan", "Drivers"],
            true,
        );

        let mm = self.seed_path(
            RootHive::LocalMachine,
            &[
                "SYSTEM",
                "CurrentControlSet",
                "Control",
                "Session Manager",
                "Memory Management",
            ],
            true,
        );
        mm.set_dword("FeatureSettings", 0);

        let user_env = self.seed_path(RootHive::CurrentUser, &["Environment"], false);
        user_env.set_str(
            "TEMP",
            REG_EXPAND_SZ,
            "C:\\Users\\AnotherLayer\\AppData\\Local\\Temp",
        );
        user_env.set_str(
            "TMP",
            REG_EXPAND_SZ,
            "C:\\Users\\AnotherLayer\\AppData\\Local\\Temp",
        );
    }

    fn resolve_handle(&self, hkey: usize) -> Option<(RootHive, Vec<String>)> {
        if let Some(root) = RootHive::from_hkey(hkey) {
            return Some((root, Vec::new()));
        }
        self.open_handles.get(&(hkey as u64)).cloned()
    }

    fn get_node(&self, hive: RootHive, path: &[String]) -> Option<&RegistryNode> {
        let mut cur = self.roots.get(&hive)?;
        for seg in path {
            cur = cur.subkeys.get(&seg.to_ascii_lowercase())?;
        }
        Some(cur)
    }

    fn get_node_mut(&mut self, hive: RootHive, path: &[String]) -> Option<&mut RegistryNode> {
        let mut cur = self.roots.get_mut(&hive)?;
        for seg in path {
            cur = cur.subkeys.get_mut(&seg.to_ascii_lowercase())?;
        }
        Some(cur)
    }
}

#[must_use]
pub fn first_existing_font<'a>(candidates: &[&'a str]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|p| std::path::Path::new(p).is_file())
}

pub fn split_subkey_path(subkey: Option<&str>) -> Vec<String> {
    let Some(raw) = subkey else {
        return Vec::new();
    };
    raw.split('\\')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

#[must_use]
pub fn encode_wide_bytes(raw_bytes: &[u8], wide_input: bool, reg_type: u32) -> Vec<u8> {
    if !matches!(reg_type, REG_SZ | REG_EXPAND_SZ | REG_MULTI_SZ) {
        return raw_bytes.to_vec();
    }
    if wide_input {
        let mut out = raw_bytes.to_vec();
        if out.len() % 2 != 0 {
            out.push(0);
        }
        if reg_type == REG_MULTI_SZ {
            while out.len() < 4 || out[out.len() - 4..] != [0, 0, 0, 0] {
                out.extend_from_slice(&[0, 0]);
                if out.len() >= 4 && out[out.len() - 4..] == [0, 0, 0, 0] {
                    break;
                }
            }
        } else if out.len() < 2 || out[out.len() - 2..] != [0, 0] {
            out.extend_from_slice(&[0, 0]);
        }
        return out;
    }

    // ANSI input -> canonical UTF-16LE storage
    if reg_type == REG_MULTI_SZ {
        let mut units: Vec<u16> = String::from_utf8_lossy(raw_bytes).encode_utf16().collect();
        while units.len() < 2 || units[units.len() - 2..] != [0, 0] {
            units.push(0);
        }
        let mut out = Vec::with_capacity(units.len() * 2);
        for u in units {
            out.extend_from_slice(&u.to_le_bytes());
        }
        return out;
    }

    let trimmed = raw_bytes
        .iter()
        .position(|&b| b == 0)
        .map_or(raw_bytes, |idx| &raw_bytes[..idx]);
    let text = String::from_utf8_lossy(trimmed);
    let mut out = Vec::with_capacity((text.len() + 1) * 2);
    for u in text.encode_utf16().chain(std::iter::once(0)) {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

#[must_use]
pub fn decode_value_bytes(entry: &RegistryValue, wide_output: bool) -> Vec<u8> {
    if wide_output || !matches!(entry.reg_type, REG_SZ | REG_EXPAND_SZ | REG_MULTI_SZ) {
        return entry.data.clone();
    }
    let units: Vec<u16> = entry
        .data
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    if entry.reg_type == REG_MULTI_SZ {
        let mut bytes = String::from_utf16_lossy(&units).into_bytes();
        while bytes.len() < 2 || bytes[bytes.len() - 2..] != [0, 0] {
            bytes.push(0);
        }
        return bytes;
    }
    let trimmed = units
        .iter()
        .position(|&u| u == 0)
        .map_or(units.as_slice(), |idx| &units[..idx]);
    let mut bytes = String::from_utf16_lossy(trimmed).into_bytes();
    bytes.push(0);
    bytes
}

/// Thread-safe, per-instance sandboxed Windows Registry, ETW stub, and CryptoAPI CSPRNG state.
#[derive(Debug)]
pub struct Advapi32State {
    next_reg_handle: AtomicU64,
    next_etw_handle: AtomicU64,
    next_crypt_handle: AtomicU64,
    registry: Mutex<RegistryInner>,
    crypt_providers: Mutex<BTreeSet<u64>>,
}

impl Default for Advapi32State {
    fn default() -> Self {
        Self::new()
    }
}

impl Advapi32State {
    /// Creates an isolated registry sandbox pre-seeded with safe OS & hardware keys.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_reg_handle: AtomicU64::new(0x5245_4700_0000_0001),
            next_etw_handle: AtomicU64::new(0x4554_5700_0000_0001),
            next_crypt_handle: AtomicU64::new(0x4352_5950_0000_0001),
            registry: Mutex::new(RegistryInner::new_seeded()),
            crypt_providers: Mutex::new(BTreeSet::new()),
        }
    }

    /// Number of currently open synthetic registry handles (excluding predefined root keys).
    #[must_use]
    pub fn open_registry_handle_count(&self) -> usize {
        self.registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .open_handles
            .len()
    }

    /// `RegOpenKeyExW` / `RegOpenKeyExA`.
    pub fn reg_open_key(
        &self,
        hkey: usize,
        subkey: Option<&str>,
        wide: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<usize, u32> {
        let mut guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, mut path)) = guard.resolve_handle(hkey) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        if guard.open_handles.len() >= MAX_REG_OPEN_HANDLES {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        path.extend(split_subkey_path(subkey));
        if path.len() > MAX_REG_KEY_DEPTH {
            return Err(ERROR_INVALID_PARAMETER);
        }
        if guard.get_node(hive, &path).is_none() {
            return Err(ERROR_FILE_NOT_FOUND);
        }
        let handle = self.next_reg_handle.fetch_add(1, Ordering::Relaxed);
        guard.open_handles.insert(handle, (hive, path));
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                if wide {
                    "RegOpenKeyExW"
                } else {
                    "RegOpenKeyExA"
                },
                HleCallDisposition::Handled,
            );
        }
        Ok(handle as usize)
    }

    /// `RegCreateKeyExW` / `RegCreateKeyExA`. Returns `(hkey, disposition)`.
    pub fn reg_create_key(
        &self,
        hkey: usize,
        subkey: &str,
        wide: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(usize, u32), u32> {
        let mut guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, base_path)) = guard.resolve_handle(hkey) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        if guard.open_handles.len() >= MAX_REG_OPEN_HANDLES {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        let extra = split_subkey_path(Some(subkey));
        if extra.iter().any(|seg| seg.len() > MAX_REG_KEY_NAME_LEN) {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let mut full_path = base_path.clone();
        full_path.extend(extra.iter().cloned());
        if full_path.len() > MAX_REG_KEY_DEPTH {
            return Err(ERROR_INVALID_PARAMETER);
        }

        let existed = guard.get_node(hive, &full_path).is_some();
        if !existed {
            let mut cur = guard.roots.get_mut(&hive).ok_or(ERROR_INVALID_HANDLE)?;
            for seg in &base_path {
                cur = cur
                    .subkeys
                    .get_mut(&seg.to_ascii_lowercase())
                    .ok_or(ERROR_INVALID_HANDLE)?;
            }
            for seg in &extra {
                let lower = seg.to_ascii_lowercase();
                if !cur.subkeys.contains_key(&lower) {
                    if cur.read_only {
                        return Err(ERROR_ACCESS_DENIED);
                    }
                    if cur.subkeys.len() >= MAX_REG_SUBKEYS_PER_NODE {
                        return Err(ERROR_NOT_ENOUGH_MEMORY);
                    }
                    cur.subkeys
                        .insert(lower.clone(), RegistryNode::new(seg, false));
                }
                cur = cur.subkeys.get_mut(&lower).expect("just inserted");
            }
        }

        let handle = self.next_reg_handle.fetch_add(1, Ordering::Relaxed);
        guard.open_handles.insert(handle, (hive, full_path));
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                if wide {
                    "RegCreateKeyExW"
                } else {
                    "RegCreateKeyExA"
                },
                HleCallDisposition::Handled,
            );
        }
        let disp = if existed {
            REG_OPENED_EXISTING_KEY
        } else {
            REG_CREATED_NEW_KEY
        };
        Ok((handle as usize, disp))
    }

    /// `RegQueryValueExW` / `RegQueryValueExA`.
    pub fn reg_query_value(
        &self,
        hkey: usize,
        value_name: Option<&str>,
        wide: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(u32, Vec<u8>), u32> {
        let guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, path)) = guard.resolve_handle(hkey) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        let node = guard.get_node(hive, &path).ok_or(ERROR_INVALID_HANDLE)?;
        let key = value_name.unwrap_or("").to_ascii_lowercase();
        let val = node.values.get(&key).ok_or(ERROR_FILE_NOT_FOUND)?;
        let out_bytes = decode_value_bytes(val, wide);
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                if wide {
                    "RegQueryValueExW"
                } else {
                    "RegQueryValueExA"
                },
                HleCallDisposition::Handled,
            );
        }
        Ok((val.reg_type, out_bytes))
    }

    /// `RegSetValueExW` / `RegSetValueExA`.
    pub fn reg_set_value(
        &self,
        hkey: usize,
        value_name: Option<&str>,
        reg_type: u32,
        data: &[u8],
        wide: bool,
        recorder: Option<&FlightRecorder>,
    ) -> u32 {
        let mut guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, path)) = guard.resolve_handle(hkey) else {
            return ERROR_INVALID_HANDLE;
        };
        let Some(node) = guard.get_node_mut(hive, &path) else {
            return ERROR_INVALID_HANDLE;
        };
        if node.read_only {
            return ERROR_ACCESS_DENIED;
        }
        if data.len() > MAX_REG_VALUE_BYTES {
            return ERROR_INVALID_PARAMETER;
        }
        let name = value_name.unwrap_or("");
        if name.len() > MAX_REG_VALUE_NAME_LEN {
            return ERROR_INVALID_PARAMETER;
        }
        let lower_name = name.to_ascii_lowercase();
        if node.values.len() >= MAX_REG_VALUES_PER_NODE && !node.values.contains_key(&lower_name) {
            return ERROR_NOT_ENOUGH_MEMORY;
        }
        let canonical_data = encode_wide_bytes(data, wide, reg_type);
        node.values.insert(
            lower_name,
            RegistryValue {
                name: name.to_owned(),
                reg_type,
                data: canonical_data,
            },
        );
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                if wide {
                    "RegSetValueExW"
                } else {
                    "RegSetValueExA"
                },
                HleCallDisposition::Handled,
            );
        }
        ERROR_SUCCESS
    }

    /// `RegCloseKey`.
    pub fn reg_close_key(&self, hkey: usize, recorder: Option<&FlightRecorder>) -> u32 {
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "RegCloseKey", HleCallDisposition::Handled);
        }
        if RootHive::from_hkey(hkey).is_some() {
            return ERROR_SUCCESS;
        }
        let removed = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .open_handles
            .remove(&(hkey as u64))
            .is_some();
        if removed {
            ERROR_SUCCESS
        } else {
            ERROR_INVALID_HANDLE
        }
    }

    /// `RegEnumKeyExW`.
    pub fn reg_enum_key(
        &self,
        hkey: usize,
        index: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<String, u32> {
        let guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, path)) = guard.resolve_handle(hkey) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        let node = guard.get_node(hive, &path).ok_or(ERROR_INVALID_HANDLE)?;
        let entry = node
            .subkeys
            .values()
            .nth(index as usize)
            .ok_or(ERROR_NO_MORE_ITEMS)?;
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "RegEnumKeyExW", HleCallDisposition::Handled);
        }
        Ok(entry.original_name.clone())
    }

    /// `RegEnumValueW`.
    pub fn reg_enum_value(
        &self,
        hkey: usize,
        index: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<RegistryValue, u32> {
        let guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, path)) = guard.resolve_handle(hkey) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        let node = guard.get_node(hive, &path).ok_or(ERROR_INVALID_HANDLE)?;
        let entry = node
            .values
            .values()
            .nth(index as usize)
            .ok_or(ERROR_NO_MORE_ITEMS)?;
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "RegEnumValueW", HleCallDisposition::Handled);
        }
        Ok(entry.clone())
    }

    /// `RegDeleteValueW`.
    pub fn reg_delete_value(
        &self,
        hkey: usize,
        value_name: Option<&str>,
        recorder: Option<&FlightRecorder>,
    ) -> u32 {
        let mut guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, path)) = guard.resolve_handle(hkey) else {
            return ERROR_INVALID_HANDLE;
        };
        let Some(node) = guard.get_node_mut(hive, &path) else {
            return ERROR_INVALID_HANDLE;
        };
        if node.read_only {
            return ERROR_ACCESS_DENIED;
        }
        let key = value_name.unwrap_or("").to_ascii_lowercase();
        let existed = node.values.remove(&key).is_some();
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "RegDeleteValueW", HleCallDisposition::Handled);
        }
        if existed {
            ERROR_SUCCESS
        } else {
            ERROR_FILE_NOT_FOUND
        }
    }

    /// `RegDeleteKeyW` / `RegDeleteKeyExW` removing an empty leaf subkey.
    pub fn reg_delete_key(
        &self,
        hkey: usize,
        subkey: Option<&str>,
        recorder: Option<&FlightRecorder>,
    ) -> u32 {
        let Some(sub) = subkey.filter(|s| !s.is_empty()) else {
            return ERROR_INVALID_PARAMETER;
        };
        let mut guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, mut path)) = guard.resolve_handle(hkey) else {
            return ERROR_INVALID_HANDLE;
        };
        path.extend(split_subkey_path(Some(sub)));
        if path.len() > MAX_REG_KEY_DEPTH {
            return ERROR_INVALID_PARAMETER;
        }
        let Some((leaf, parent_path)) = path.split_last() else {
            return ERROR_INVALID_PARAMETER;
        };
        let Some(parent) = guard.get_node_mut(hive, parent_path) else {
            return ERROR_FILE_NOT_FOUND;
        };
        let leaf_key = leaf.to_ascii_lowercase();
        let Some(target) = parent.subkeys.get(&leaf_key) else {
            return ERROR_FILE_NOT_FOUND;
        };
        if parent.read_only || target.read_only || !target.subkeys.is_empty() {
            return ERROR_ACCESS_DENIED;
        }
        parent.subkeys.remove(&leaf_key);
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "RegDeleteKeyW", HleCallDisposition::Handled);
        }
        ERROR_SUCCESS
    }

    /// `RegDeleteTreeW` removing all subkeys and values of `hkey` (or `subkey` under `hkey`).
    pub fn reg_delete_tree(
        &self,
        hkey: usize,
        subkey: Option<&str>,
        recorder: Option<&FlightRecorder>,
    ) -> u32 {
        let mut guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, mut path)) = guard.resolve_handle(hkey) else {
            return ERROR_INVALID_HANDLE;
        };
        let extra = split_subkey_path(subkey);
        if extra.is_empty() {
            let Some(node) = guard.get_node_mut(hive, &path) else {
                return ERROR_INVALID_HANDLE;
            };
            if node.read_only {
                return ERROR_ACCESS_DENIED;
            }
            node.subkeys.clear();
            node.values.clear();
        } else {
            path.extend(extra);
            if path.len() > MAX_REG_KEY_DEPTH {
                return ERROR_INVALID_PARAMETER;
            }
            let Some((leaf, parent_path)) = path.split_last() else {
                return ERROR_INVALID_HANDLE;
            };
            let Some(parent) = guard.get_node_mut(hive, parent_path) else {
                return ERROR_FILE_NOT_FOUND;
            };
            let leaf_key = leaf.to_ascii_lowercase();
            let Some(target) = parent.subkeys.get(&leaf_key) else {
                return ERROR_FILE_NOT_FOUND;
            };
            if parent.read_only || target.read_only {
                return ERROR_ACCESS_DENIED;
            }
            parent.subkeys.remove(&leaf_key);
        }
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "RegDeleteTreeW", HleCallDisposition::Handled);
        }
        ERROR_SUCCESS
    }

    /// `RegGetValueW` combining subkey traversal and `RRF_RT_*` type validation.
    pub fn reg_get_value(
        &self,
        hkey: usize,
        subkey: Option<&str>,
        value_name: Option<&str>,
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(u32, Vec<u8>), u32> {
        self.reg_get_value_ex(hkey, subkey, value_name, flags, true, recorder)
    }

    /// `RegGetValueW` / `RegGetValueA` combining subkey traversal and `RRF_RT_*` validation.
    pub fn reg_get_value_ex(
        &self,
        hkey: usize,
        subkey: Option<&str>,
        value_name: Option<&str>,
        flags: u32,
        wide: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(u32, Vec<u8>), u32> {
        let guard = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((hive, mut path)) = guard.resolve_handle(hkey) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        path.extend(split_subkey_path(subkey));
        if path.len() > MAX_REG_KEY_DEPTH {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let node = guard.get_node(hive, &path).ok_or(ERROR_FILE_NOT_FOUND)?;
        let key = value_name.unwrap_or("").to_ascii_lowercase();
        let val = node.values.get(&key).ok_or(ERROR_FILE_NOT_FOUND)?;

        let mut reported_type = val.reg_type;
        let type_mask = flags & 0xFFFF;
        if type_mask != 0 && type_mask != RRF_RT_ANY {
            let allowed = match val.reg_type {
                REG_NONE => (type_mask & RRF_RT_REG_NONE) != 0,
                REG_SZ => (type_mask & RRF_RT_REG_SZ) != 0,
                REG_EXPAND_SZ => {
                    if (type_mask & RRF_RT_REG_EXPAND_SZ) != 0 {
                        true
                    } else if (type_mask & RRF_RT_REG_SZ) != 0 && (flags & RRF_NOEXPAND) == 0 {
                        reported_type = REG_SZ;
                        true
                    } else {
                        false
                    }
                }
                REG_BINARY => (type_mask & RRF_RT_REG_BINARY) != 0,
                REG_DWORD => (type_mask & RRF_RT_REG_DWORD) != 0,
                REG_MULTI_SZ => (type_mask & RRF_RT_REG_MULTI_SZ) != 0,
                REG_QWORD => (type_mask & RRF_RT_REG_QWORD) != 0,
                _ => false,
            };
            if !allowed {
                return Err(ERROR_UNSUPPORTED_TYPE);
            }
        }

        let out_bytes = decode_value_bytes(val, wide);
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                if wide { "RegGetValueW" } else { "RegGetValueA" },
                HleCallDisposition::Handled,
            );
        }
        Ok((reported_type, out_bytes))
    }

    /// `EventRegister` no-op ETW registration.
    pub fn event_register(&self, recorder: Option<&FlightRecorder>) -> u64 {
        let h = self.next_etw_handle.fetch_add(1, Ordering::Relaxed);
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "EventRegister", HleCallDisposition::Stubbed);
        }
        h
    }

    /// `EventUnregister` no-op ETW cleanup.
    pub fn event_unregister(&self, _reg_handle: u64, recorder: Option<&FlightRecorder>) -> u32 {
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "EventUnregister", HleCallDisposition::Stubbed);
        }
        ERROR_SUCCESS
    }

    /// `EventWrite` no-op ETW trace emission.
    pub fn event_write(&self, _reg_handle: u64, recorder: Option<&FlightRecorder>) -> u32 {
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "EventWrite", HleCallDisposition::Stubbed);
        }
        ERROR_SUCCESS
    }

    /// `CryptAcquireContextW` opening a tracked CryptoAPI provider handle.
    pub fn crypt_acquire_context(&self, recorder: Option<&FlightRecorder>) -> usize {
        let mut providers = self
            .crypt_providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if providers.len() >= MAX_CRYPT_PROVIDERS {
            return 0;
        }
        let h = self.next_crypt_handle.fetch_add(1, Ordering::Relaxed);
        providers.insert(h);
        drop(providers);
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                "CryptAcquireContextW",
                HleCallDisposition::Handled,
            );
        }
        h as usize
    }

    /// `CryptGenRandom` backed by OS CSPRNG.
    pub fn crypt_gen_random(
        &self,
        hprov: usize,
        buf: &mut [u8],
        recorder: Option<&FlightRecorder>,
    ) -> bool {
        let valid = self
            .crypt_providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&(hprov as u64));
        if !valid {
            return false;
        }
        if fill_os_csprng(buf).is_err() {
            return false;
        }
        if let Some(rec) = recorder {
            rec.record_hle_call(ADVAPI32_DLL, "CryptGenRandom", HleCallDisposition::Handled);
        }
        true
    }

    /// `CryptReleaseContext`.
    pub fn crypt_release_context(&self, hprov: usize, recorder: Option<&FlightRecorder>) -> bool {
        let removed = self
            .crypt_providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(hprov as u64));
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                "CryptReleaseContext",
                HleCallDisposition::Handled,
            );
        }
        removed
    }

    /// Returns whether `hprov` is an active CryptoAPI provider handle.
    pub(super) fn is_valid_crypt_provider(&self, hprov: usize) -> bool {
        self.crypt_providers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&(hprov as u64))
    }

    /// `SystemFunction036` (`RtlGenRandom`) backed by host OS CSPRNG.
    pub fn system_function_036(&self, buf: &mut [u8], recorder: Option<&FlightRecorder>) -> bool {
        if fill_os_csprng(buf).is_err() {
            return false;
        }
        if let Some(rec) = recorder {
            rec.record_hle_call(
                ADVAPI32_DLL,
                "SystemFunction036",
                HleCallDisposition::Handled,
            );
        }
        true
    }
}

unsafe fn write_query_result(
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
    reg_type: u32,
    bytes: &[u8],
    zero_on_failure: bool,
) -> i32 {
    if !lp_type.is_null() && !is_valid_reg_mut_ptr(lp_type) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    if !lpcb_data.is_null() && !is_valid_reg_mut_ptr(lpcb_data) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    if !lp_data.is_null() && (!is_valid_reg_mut_ptr(lp_data) || lpcb_data.is_null()) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    if !lp_type.is_null() {
        unsafe { *lp_type = reg_type };
    }
    if lpcb_data.is_null() {
        return ERROR_SUCCESS as i32;
    }
    let needed = bytes.len() as u32;
    let capacity = unsafe { *lpcb_data };
    unsafe { *lpcb_data = needed };
    if lp_data.is_null() {
        return ERROR_SUCCESS as i32;
    }
    if capacity < needed {
        if zero_on_failure && capacity > 0 {
            unsafe { std::ptr::write_bytes(lp_data, 0, capacity as usize) };
        }
        return ERROR_MORE_DATA as i32;
    }
    if !bytes.is_empty() {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), lp_data, bytes.len()) };
    }
    ERROR_SUCCESS as i32
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_reg_open_key_ex_w(
    h_key: usize,
    lp_sub_key: *const u16,
    _ul_options: u32,
    _sam_desired: u32,
    phk_result: *mut usize,
) -> i32 {
    if !is_valid_reg_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe { *phk_result = 0 };
    let subkey = unsafe { read_wstr_bounded(lp_sub_key, 4096) };
    let ctx = default_os_ext();
    match ctx
        .advapi32
        .reg_open_key(h_key, subkey.as_deref(), true, ctx.recorder())
    {
        Ok(h) => {
            unsafe { *phk_result = h };
            ERROR_SUCCESS as i32
        }
        Err(e) => e as i32,
    }
});

win64_abi_fn!(hle_reg_open_key_ex_a(
    h_key: usize,
    lp_sub_key: *const u8,
    _ul_options: u32,
    _sam_desired: u32,
    phk_result: *mut usize,
) -> i32 {
    if !is_valid_reg_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe { *phk_result = 0 };
    let subkey = unsafe { read_cstr_bounded(lp_sub_key, 4096) };
    let ctx = default_os_ext();
    match ctx
        .advapi32
        .reg_open_key(h_key, subkey.as_deref(), false, ctx.recorder())
    {
        Ok(h) => {
            unsafe { *phk_result = h };
            ERROR_SUCCESS as i32
        }
        Err(e) => e as i32,
    }
});

win64_abi_fn!(hle_reg_create_key_ex_w(
    h_key: usize,
    lp_sub_key: *const u16,
    _reserved: u32,
    _lp_class: *mut u16,
    _dw_options: u32,
    _sam_desired: u32,
    _lp_security_attributes: *const c_void,
    phk_result: *mut usize,
    lpdw_disposition: *mut u32,
) -> i32 {
    if !is_valid_reg_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe { *phk_result = 0 };
    let Some(subkey) = (unsafe { read_wstr_bounded(lp_sub_key, 4096) }) else {
        return ERROR_INVALID_PARAMETER as i32;
    };
    let ctx = default_os_ext();
    match ctx
        .advapi32
        .reg_create_key(h_key, &subkey, true, ctx.recorder())
    {
        Ok((h, disp)) => {
            unsafe { *phk_result = h };
            if is_valid_reg_mut_ptr(lpdw_disposition) {
                unsafe { *lpdw_disposition = disp };
            }
            ERROR_SUCCESS as i32
        }
        Err(e) => e as i32,
    }
});

win64_abi_fn!(hle_reg_create_key_ex_a(
    h_key: usize,
    lp_sub_key: *const u8,
    _reserved: u32,
    _lp_class: *mut u8,
    _dw_options: u32,
    _sam_desired: u32,
    _lp_security_attributes: *const c_void,
    phk_result: *mut usize,
    lpdw_disposition: *mut u32,
) -> i32 {
    if !is_valid_reg_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    unsafe { *phk_result = 0 };
    let Some(subkey) = (unsafe { read_cstr_bounded(lp_sub_key, 4096) }) else {
        return ERROR_INVALID_PARAMETER as i32;
    };
    let ctx = default_os_ext();
    match ctx
        .advapi32
        .reg_create_key(h_key, &subkey, false, ctx.recorder())
    {
        Ok((h, disp)) => {
            unsafe { *phk_result = h };
            if is_valid_reg_mut_ptr(lpdw_disposition) {
                unsafe { *lpdw_disposition = disp };
            }
            ERROR_SUCCESS as i32
        }
        Err(e) => e as i32,
    }
});

win64_abi_fn!(hle_reg_query_value_ex_w(
    h_key: usize,
    lp_value_name: *const u16,
    _lp_reserved: *mut u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> i32 {
    let name = unsafe { read_wstr_bounded(lp_value_name, 4096) };
    let ctx = default_os_ext();
    match ctx
        .advapi32
        .reg_query_value(h_key, name.as_deref(), true, ctx.recorder())
    {
        Ok((ty, bytes)) => unsafe {
            write_query_result(lp_type, lp_data, lpcb_data, ty, &bytes, false)
        },
        Err(e) => e as i32,
    }
});

win64_abi_fn!(hle_reg_query_value_ex_a(
    h_key: usize,
    lp_value_name: *const u8,
    _lp_reserved: *mut u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> i32 {
    let name = unsafe { read_cstr_bounded(lp_value_name, 4096) };
    let ctx = default_os_ext();
    match ctx
        .advapi32
        .reg_query_value(h_key, name.as_deref(), false, ctx.recorder())
    {
        Ok((ty, bytes)) => unsafe {
            write_query_result(lp_type, lp_data, lpcb_data, ty, &bytes, false)
        },
        Err(e) => e as i32,
    }
});

win64_abi_fn!(hle_reg_set_value_ex_w(
    h_key: usize,
    lp_value_name: *const u16,
    _reserved: u32,
    dw_type: u32,
    lp_data: *const u8,
    cb_data: u32,
) -> i32 {
    if (cb_data as usize) > MAX_REG_VALUE_BYTES
        || (cb_data > 0 && !is_valid_reg_ptr(lp_data))
    {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let name = unsafe { read_wstr_bounded(lp_value_name, 4096) };
    let slice = if cb_data == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(lp_data, cb_data as usize) }
    };
    let ctx = default_os_ext();
    ctx.advapi32
        .reg_set_value(h_key, name.as_deref(), dw_type, slice, true, ctx.recorder()) as i32
});

win64_abi_fn!(hle_reg_set_value_ex_a(
    h_key: usize,
    lp_value_name: *const u8,
    _reserved: u32,
    dw_type: u32,
    lp_data: *const u8,
    cb_data: u32,
) -> i32 {
    if (cb_data as usize) > MAX_REG_VALUE_BYTES
        || (cb_data > 0 && !is_valid_reg_ptr(lp_data))
    {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let name = unsafe { read_cstr_bounded(lp_value_name, 4096) };
    let slice = if cb_data == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(lp_data, cb_data as usize) }
    };
    let ctx = default_os_ext();
    ctx.advapi32
        .reg_set_value(h_key, name.as_deref(), dw_type, slice, false, ctx.recorder()) as i32
});

win64_abi_fn!(hle_reg_close_key(h_key: usize) -> i32 {
    let ctx = default_os_ext();
    ctx.advapi32.reg_close_key(h_key, ctx.recorder()) as i32
});

win64_abi_fn!(hle_reg_enum_key_ex_w(
    h_key: usize,
    dw_index: u32,
    lp_name: *mut u16,
    lpcch_name: *mut u32,
    _lp_reserved: *mut u32,
    lp_class: *mut u16,
    lpcch_class: *mut u32,
    lpft_last_write_time: *mut u64,
) -> i32 {
    if lp_name.is_null()
        || (lp_name as usize) < 0x10000
        || lpcch_name.is_null()
        || (lpcch_name as usize) < 0x10000
    {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let ctx = default_os_ext();
    let name = match ctx.advapi32.reg_enum_key(h_key, dw_index, ctx.recorder()) {
        Ok(n) => n,
        Err(e) => return e as i32,
    };
    let units: Vec<u16> = name.encode_utf16().collect();
    let cap = unsafe { *lpcch_name } as usize;
    if cap < units.len() + 1 {
        return ERROR_MORE_DATA as i32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_name, units.len());
        *lp_name.add(units.len()) = 0;
        *lpcch_name = units.len() as u32;
    }
    if (!lp_class.is_null() && (lp_class as usize) < 0x10000)
        || (!lpcch_class.is_null() && (lpcch_class as usize) < 0x10000)
    {
        return ERROR_INVALID_PARAMETER as i32;
    }
    if !lp_class.is_null() && !lpcch_class.is_null() {
        let class_cap = unsafe { std::ptr::read_unaligned(lpcch_class) };
        if class_cap > 0 {
            unsafe {
                std::ptr::write_unaligned(lp_class, 0);
                std::ptr::write_unaligned(lpcch_class, 0);
            }
        }
    }
    if !lpft_last_write_time.is_null() && (lpft_last_write_time as usize) >= 0x10000 {
        unsafe { *lpft_last_write_time = 0 };
    }
    ERROR_SUCCESS as i32
});

win64_abi_fn!(hle_reg_enum_value_w(
    h_key: usize,
    dw_index: u32,
    lp_value_name: *mut u16,
    lpcch_value_name: *mut u32,
    _lp_reserved: *mut u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> i32 {
    if lp_value_name.is_null()
        || (lp_value_name as usize) < 0x10000
        || lpcch_value_name.is_null()
        || (lpcch_value_name as usize) < 0x10000
    {
        return ERROR_INVALID_PARAMETER as i32;
    }
    if !lp_data.is_null()
        && ((lp_data as usize) < 0x10000 || lpcb_data.is_null() || (lpcb_data as usize) < 0x10000)
    {
        return ERROR_INVALID_PARAMETER as i32;
    }
    if !lpcb_data.is_null() && (lpcb_data as usize) < 0x10000 {
        return ERROR_INVALID_PARAMETER as i32;
    }
    if !lp_type.is_null() && (lp_type as usize) < 0x10000 {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let ctx = default_os_ext();
    let entry = match ctx.advapi32.reg_enum_value(h_key, dw_index, ctx.recorder()) {
        Ok(v) => v,
        Err(e) => return e as i32,
    };
    let name_units: Vec<u16> = entry.name.encode_utf16().collect();
    let name_cap = unsafe { *lpcch_value_name } as usize;
    if name_cap < name_units.len() + 1 {
        if !lpcb_data.is_null() && (lpcb_data as usize) >= 0x10000 {
            unsafe { *lpcb_data = entry.data.len() as u32 };
        }
        return ERROR_MORE_DATA as i32;
    }
    if !lp_data.is_null() {
        let data_cap = unsafe { *lpcb_data } as usize;
        if data_cap < entry.data.len() {
            unsafe { *lpcb_data = entry.data.len() as u32 };
            return ERROR_MORE_DATA as i32;
        }
        if !entry.data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(entry.data.as_ptr(), lp_data, entry.data.len());
            }
        }
    }
    if !lpcb_data.is_null() && (lpcb_data as usize) >= 0x10000 {
        unsafe { *lpcb_data = entry.data.len() as u32 };
    }
    if !lp_type.is_null() && (lp_type as usize) >= 0x10000 {
        unsafe { *lp_type = entry.reg_type };
    }
    unsafe {
        std::ptr::copy_nonoverlapping(name_units.as_ptr(), lp_value_name, name_units.len());
        *lp_value_name.add(name_units.len()) = 0;
        *lpcch_value_name = name_units.len() as u32;
    }
    ERROR_SUCCESS as i32
});

win64_abi_fn!(hle_reg_delete_value_w(h_key: usize, lp_value_name: *const u16) -> i32 {
    let name = unsafe { read_wstr_bounded(lp_value_name, 4096) };
    let ctx = default_os_ext();
    ctx.advapi32
        .reg_delete_value(h_key, name.as_deref(), ctx.recorder()) as i32
});

#[allow(clippy::too_many_arguments)]
unsafe fn reg_get_value_common(
    h_key: usize,
    subkey: Option<&str>,
    value: Option<&str>,
    dw_flags: u32,
    pdw_type: *mut u32,
    pv_data: *mut c_void,
    pcb_data: *mut u32,
    wide: bool,
) -> i32 {
    let zero_on_fail = (dw_flags & RRF_ZEROONFAILURE) != 0;
    let ctx = default_os_ext();
    match ctx
        .advapi32
        .reg_get_value_ex(h_key, subkey, value, dw_flags, wide, ctx.recorder())
    {
        Ok((ty, bytes)) => unsafe {
            write_query_result(
                pdw_type,
                pv_data.cast::<u8>(),
                pcb_data,
                ty,
                &bytes,
                zero_on_fail,
            )
        },
        Err(e) => {
            if zero_on_fail
                && !pv_data.is_null()
                && (pv_data as usize) >= 0x10000
                && !pcb_data.is_null()
                && (pcb_data as usize) >= 0x10000
            {
                let cap = (unsafe { std::ptr::read_unaligned(pcb_data) } as usize)
                    .min(MAX_REG_VALUE_BYTES);
                if cap > 0 {
                    unsafe { std::ptr::write_bytes(pv_data.cast::<u8>(), 0, cap) };
                }
            }
            e as i32
        }
    }
}

win64_abi_fn!(hle_reg_get_value_w(
    h_key: usize,
    lp_sub_key: *const u16,
    lp_value: *const u16,
    dw_flags: u32,
    pdw_type: *mut u32,
    pv_data: *mut c_void,
    pcb_data: *mut u32,
) -> i32 {
    let subkey = unsafe { read_wstr_bounded(lp_sub_key, 4096) };
    let value = unsafe { read_wstr_bounded(lp_value, 4096) };
    unsafe {
        reg_get_value_common(
            h_key,
            subkey.as_deref(),
            value.as_deref(),
            dw_flags,
            pdw_type,
            pv_data,
            pcb_data,
            true,
        )
    }
});

win64_abi_fn!(hle_reg_get_value_a(
    h_key: usize,
    lp_sub_key: *const u8,
    lp_value: *const u8,
    dw_flags: u32,
    pdw_type: *mut u32,
    pv_data: *mut c_void,
    pcb_data: *mut u32,
) -> i32 {
    let subkey = unsafe { read_cstr_bounded(lp_sub_key, 4096) };
    let value = unsafe { read_cstr_bounded(lp_value, 4096) };
    unsafe {
        reg_get_value_common(
            h_key,
            subkey.as_deref(),
            value.as_deref(),
            dw_flags,
            pdw_type,
            pv_data,
            pcb_data,
            false,
        )
    }
});

win64_abi_fn!(hle_reg_delete_tree_w(h_key: usize, lp_sub_key: *const u16) -> i32 {
    let subkey = unsafe { read_wstr_bounded(lp_sub_key, 4096) };
    let ctx = default_os_ext();
    ctx.advapi32
        .reg_delete_tree(h_key, subkey.as_deref(), ctx.recorder()) as i32
});

win64_abi_fn!(hle_reg_open_key_transacted_w(
    h_key: usize,
    lp_sub_key: *const u16,
    ul_options: u32,
    sam_desired: u32,
    phk_result: *mut usize,
    _h_transaction: *mut c_void,
    _p_extended_parameter: *mut c_void,
) -> i32 {
    unsafe { hle_reg_open_key_ex_w(h_key, lp_sub_key, ul_options, sam_desired, phk_result) }
});

win64_abi_fn!(hle_reg_create_key_transacted_w(
    h_key: usize,
    lp_sub_key: *const u16,
    reserved: u32,
    lp_class: *mut u16,
    dw_options: u32,
    sam_desired: u32,
    lp_security_attributes: *const c_void,
    phk_result: *mut usize,
    lpdw_disposition: *mut u32,
    _h_transaction: *mut c_void,
    _p_extended_parameter: *mut c_void,
) -> i32 {
    unsafe {
        hle_reg_create_key_ex_w(
            h_key,
            lp_sub_key,
            reserved,
            lp_class,
            dw_options,
            sam_desired,
            lp_security_attributes,
            phk_result,
            lpdw_disposition,
        )
    }
});

win64_abi_fn!(hle_event_register(
    _provider_id: *const Guid,
    _enable_callback: *const c_void,
    _callback_context: *const c_void,
    reg_handle: *mut u64,
) -> u32 {
    if reg_handle.is_null() || (reg_handle as usize) < 0x10000 {
        return ERROR_INVALID_PARAMETER;
    }
    let ctx = default_os_ext();
    let h = ctx.advapi32.event_register(ctx.recorder());
    unsafe { *reg_handle = h };
    ERROR_SUCCESS
});

win64_abi_fn!(hle_event_unregister(reg_handle: u64) -> u32 {
    let ctx = default_os_ext();
    ctx.advapi32.event_unregister(reg_handle, ctx.recorder())
});

win64_abi_fn!(hle_event_write(
    reg_handle: u64,
    _event_descriptor: *const c_void,
    _user_data_count: u32,
    _user_data: *const c_void,
) -> u32 {
    let ctx = default_os_ext();
    ctx.advapi32.event_write(reg_handle, ctx.recorder())
});

win64_abi_fn!(hle_crypt_acquire_context_w(
    ph_prov: *mut usize,
    _sz_container: *const u16,
    _sz_provider: *const u16,
    _dw_prov_type: u32,
    _dw_flags: u32,
) -> i32 {
    if ph_prov.is_null() || (ph_prov as usize) < 0x10000 {
        return 0;
    }
    let ctx = default_os_ext();
    let h = ctx.advapi32.crypt_acquire_context(ctx.recorder());
    unsafe { *ph_prov = h };
    1
});

win64_abi_fn!(hle_crypt_acquire_context_a(
    ph_prov: *mut usize,
    _sz_container: *const u8,
    _sz_provider: *const u8,
    _dw_prov_type: u32,
    _dw_flags: u32,
) -> i32 {
    if ph_prov.is_null() || (ph_prov as usize) < 0x10000 {
        return 0;
    }
    let ctx = default_os_ext();
    let h = ctx.advapi32.crypt_acquire_context(ctx.recorder());
    unsafe { *ph_prov = h };
    1
});

win64_abi_fn!(hle_crypt_gen_random(
    h_prov: usize,
    dw_len: u32,
    pb_buffer: *mut u8,
) -> i32 {
    if dw_len > 0 && (pb_buffer.is_null() || (pb_buffer as usize) < 0x10000) {
        return 0;
    }
    let slice = if dw_len == 0 {
        &mut [][..]
    } else {
        unsafe { std::slice::from_raw_parts_mut(pb_buffer, dw_len as usize) }
    };
    let ctx = default_os_ext();
    i32::from(ctx.advapi32.crypt_gen_random(h_prov, slice, ctx.recorder()))
});

win64_abi_fn!(hle_crypt_release_context(h_prov: usize, _dw_flags: u32) -> i32 {
    let ctx = default_os_ext();
    i32::from(ctx.advapi32.crypt_release_context(h_prov, ctx.recorder()))
});

win64_abi_fn!(hle_system_function_036(random_buffer: *mut u8, random_buffer_len: u32) -> u8 {
    if random_buffer_len > 0 && (random_buffer.is_null() || (random_buffer as usize) < 0x10000) {
        return 0;
    }
    let slice = if random_buffer_len == 0 {
        &mut [][..]
    } else {
        // SAFETY: caller guarantees `random_buffer` is valid for `random_buffer_len` writable bytes.
        unsafe { std::slice::from_raw_parts_mut(random_buffer, random_buffer_len as usize) }
    };
    let ctx = default_os_ext();
    u8::from(ctx.advapi32.system_function_036(slice, ctx.recorder()))
});

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "RegOpenKeyExW" => hle_reg_open_key_ex_w as *const () as usize,
        "RegOpenKeyExA" => hle_reg_open_key_ex_a as *const () as usize,
        "RegCreateKeyExW" => hle_reg_create_key_ex_w as *const () as usize,
        "RegCreateKeyExA" => hle_reg_create_key_ex_a as *const () as usize,
        "RegQueryValueExW" => hle_reg_query_value_ex_w as *const () as usize,
        "RegQueryValueExA" => hle_reg_query_value_ex_a as *const () as usize,
        "RegSetValueExW" => hle_reg_set_value_ex_w as *const () as usize,
        "RegSetValueExA" => hle_reg_set_value_ex_a as *const () as usize,
        "RegCloseKey" => hle_reg_close_key as *const () as usize,
        "RegEnumKeyExW" => hle_reg_enum_key_ex_w as *const () as usize,
        "RegEnumValueW" => hle_reg_enum_value_w as *const () as usize,
        "RegDeleteValueW" => hle_reg_delete_value_w as *const () as usize,
        "RegDeleteTreeW" => hle_reg_delete_tree_w as *const () as usize,
        "RegGetValueW" => hle_reg_get_value_w as *const () as usize,
        "RegGetValueA" => hle_reg_get_value_a as *const () as usize,
        "RegCreateKeyTransactedW" => hle_reg_create_key_transacted_w as *const () as usize,
        "RegOpenKeyTransactedW" => hle_reg_open_key_transacted_w as *const () as usize,
        "EventRegister" => hle_event_register as *const () as usize,
        "EventUnregister" => hle_event_unregister as *const () as usize,
        "EventWrite" => hle_event_write as *const () as usize,
        "CryptAcquireContextW" => hle_crypt_acquire_context_w as *const () as usize,
        "CryptAcquireContextA" => hle_crypt_acquire_context_a as *const () as usize,
        "CryptGenRandom" => hle_crypt_gen_random as *const () as usize,
        "CryptReleaseContext" => hle_crypt_release_context as *const () as usize,
        "SystemFunction036" => hle_system_function_036 as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}
