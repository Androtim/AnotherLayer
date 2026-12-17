//! Pure-Rust sandboxed Known Folders, `CommandLineToArgvW`, and `shlwapi.dll` path helpers
//! (`shell32.dll` / `shlwapi.dll`). Never queries host user profiles or host files directly.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlobj_core/nf-shlobj_core-shgetknownfolderpath
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shellapi/nf-shellapi-commandlinetoargvw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/

use super::ole32::ComRuntimeState;
use super::{
    default_os_ext, read_guid_unaligned, read_wstr_bounded, E_FAIL, E_INVALIDARG,
    HRESULT_FILE_NOT_FOUND, S_OK,
};
use crate::d3d12_com::Guid;
use crate::vfs::VfsRouter;
use al_core::{FlightRecorder, HleCallDisposition};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, RwLock};

const SHELL32_DLL: &str = "shell32.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const MAX_PATH_UNITS: usize = 260;

// ---- Standard Windows Known Folder GUIDs (KnownFolders.h) ----

/// `FOLDERID_RoamingAppData` (`{3EB685DB-65F9-4CF6-A03A-E3EF65729F3D}`).
pub const FOLDERID_ROAMING_APPDATA: Guid = Guid::new(
    0x3EB6_85DB,
    0x65F9,
    0x4CF6,
    [0xA0, 0x3A, 0xE3, 0xEF, 0x65, 0x72, 0x9F, 0x3D],
);
/// `FOLDERID_LocalAppData` (`{F1B32785-6FBA-4FCF-9D55-7B8E7F157091}`).
pub const FOLDERID_LOCAL_APPDATA: Guid = Guid::new(
    0xF1B3_2785,
    0x6FBA,
    0x4FCF,
    [0x9D, 0x55, 0x7B, 0x8E, 0x7F, 0x15, 0x70, 0x91],
);
/// `FOLDERID_LocalAppDataLow` (`{A520A1A4-1780-4FF6-BD18-167343C5AF16}`).
pub const FOLDERID_LOCAL_APPDATA_LOW: Guid = Guid::new(
    0xA520_A1A4,
    0x1780,
    0x4FF6,
    [0xBD, 0x18, 0x16, 0x73, 0x43, 0xC5, 0xAF, 0x16],
);
/// `FOLDERID_Documents` (`{FDD39AD0-238F-46AF-ADB4-6C85480369C7}`).
pub const FOLDERID_DOCUMENTS: Guid = Guid::new(
    0xFDD3_9AD0,
    0x238F,
    0x46AF,
    [0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7],
);
/// `FOLDERID_ProgramData` (`{62AB5D82-FDC1-4DC3-A9DD-070D1D495D97}`).
pub const FOLDERID_PROGRAM_DATA: Guid = Guid::new(
    0x62AB_5D82,
    0xFDC1,
    0x4DC3,
    [0xA9, 0xDD, 0x07, 0x0D, 0x1D, 0x49, 0x5D, 0x97],
);
/// `FOLDERID_Profile` (`{5E6C858F-0E22-4760-9AFE-EA3317B67173}`).
pub const FOLDERID_PROFILE: Guid = Guid::new(
    0x5E6C_858F,
    0x0E22,
    0x4760,
    [0x9A, 0xFE, 0xEA, 0x33, 0x17, 0xB6, 0x71, 0x73],
);
/// `FOLDERID_PublicDocuments` (`{ED4824AF-DCE4-45A8-81E2-FC7965083634}`).
pub const FOLDERID_PUBLIC_DOCUMENTS: Guid = Guid::new(
    0xED48_24AF,
    0xDCE4,
    0x45A8,
    [0x81, 0xE2, 0xFC, 0x79, 0x65, 0x08, 0x36, 0x34],
);
/// Standard user save-data folder GUID (`{4C5C32FF-BB9D-43B0-B5B4-2D72E54EAAA4}`).
pub const FOLDERID_USER_SAVES: Guid = Guid::new(
    0x4C5C_32FF,
    0xBB9D,
    0x43B0,
    [0xB5, 0xB4, 0x2D, 0x72, 0xE5, 0x4E, 0xAA, 0xA4],
);
/// `FOLDERID_Desktop` (`{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}`).
pub const FOLDERID_DESKTOP: Guid = Guid::new(
    0xB4BF_CC3A,
    0xDB2C,
    0x424C,
    [0xB0, 0x29, 0x7F, 0xE9, 0x9A, 0x87, 0xC6, 0x41],
);
/// `FOLDERID_ProgramFiles` (`{905E63B6-C1BF-494E-B29C-65B732D3D21A}`).
pub const FOLDERID_PROGRAM_FILES: Guid = Guid::new(
    0x905E_63B6,
    0xC1BF,
    0x494E,
    [0xB2, 0x9C, 0x65, 0xB7, 0x32, 0xD3, 0xD2, 0x1A],
);
/// `FOLDERID_System` (`{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}`).
pub const FOLDERID_SYSTEM: Guid = Guid::new(
    0x1AC1_4E77,
    0x02E7,
    0x4E5D,
    [0xB7, 0x44, 0x2E, 0xB1, 0xAE, 0x51, 0x98, 0xB7],
);
/// `FOLDERID_Windows` (`{F38BF404-1D43-42F2-9305-67DE0B28FC23}`).
pub const FOLDERID_WINDOWS: Guid = Guid::new(
    0xF38B_F404,
    0x1D43,
    0x42F2,
    [0x93, 0x05, 0x67, 0xDE, 0x0B, 0x28, 0xFC, 0x23],
);

/// Standard `CSIDL_*` constants for `SHGetFolderPathW`.
pub const CSIDL_DESKTOP: i32 = 0x0000;
pub const CSIDL_PERSONAL: i32 = 0x0005;
pub const CSIDL_APPDATA: i32 = 0x001A;
pub const CSIDL_LOCAL_APPDATA: i32 = 0x001C;
pub const CSIDL_COMMON_APPDATA: i32 = 0x0023;
pub const CSIDL_WINDOWS: i32 = 0x0024;
pub const CSIDL_SYSTEM: i32 = 0x0025;
pub const CSIDL_PROGRAM_FILES: i32 = 0x0026;
pub const CSIDL_PROFILE: i32 = 0x0028;
pub const CSIDL_COMMON_DOCUMENTS: i32 = 0x002E;

const SANDBOX_ROAMING_APPDATA: &str = "C:\\Users\\AnotherLayer\\AppData\\Roaming";
const SANDBOX_LOCAL_APPDATA: &str = "C:\\Users\\AnotherLayer\\AppData\\Local";
const SANDBOX_LOCAL_APPDATA_LOW: &str = "C:\\Users\\AnotherLayer\\AppData\\LocalLow";
const SANDBOX_DOCUMENTS: &str = "C:\\Users\\AnotherLayer\\Documents";
const SANDBOX_PROGRAM_DATA: &str = "C:\\ProgramData";
const SANDBOX_PROFILE: &str = "C:\\Users\\AnotherLayer";
const SANDBOX_PUBLIC_DOCUMENTS: &str = "C:\\Users\\Public\\Documents";
const SANDBOX_USER_SAVES: &str = "C:\\Users\\AnotherLayer\\SavedData";
const SANDBOX_DESKTOP: &str = "C:\\Users\\AnotherLayer\\Desktop";
const SANDBOX_PROGRAM_FILES: &str = "C:\\Program Files";
const SANDBOX_SYSTEM: &str = "C:\\Windows\\System32";
const SANDBOX_WINDOWS: &str = "C:\\Windows";

#[derive(Debug, Clone, Copy)]
struct LocalArgvAlloc {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: Managed exclusively behind `Mutex` and freed on explicit `free_argv_w` or drop.
unsafe impl Send for LocalArgvAlloc {}

/// Thread-safe sandboxed Shell & Shlwapi state.
#[derive(Debug)]
pub struct ShellSandboxState {
    vfs: RwLock<Option<Arc<VfsRouter>>>,
    virtual_existing_paths: RwLock<BTreeSet<String>>,
    argv_allocs: Mutex<BTreeMap<usize, LocalArgvAlloc>>,
}

impl Default for ShellSandboxState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ShellSandboxState {
    fn drop(&mut self) {
        let map = std::mem::take(
            &mut *self
                .argv_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, entry) in map {
            // SAFETY: Allocated with `alloc_zeroed(entry.layout)` and not yet freed.
            unsafe {
                dealloc(entry.ptr.as_ptr(), entry.layout);
            }
        }
    }
}

impl ShellSandboxState {
    /// Creates a sandboxed shell path resolver with virtual known-folder directories pre-seeded.
    #[must_use]
    pub fn new() -> Self {
        let mut virtual_paths = BTreeSet::new();
        for dir in [
            SANDBOX_ROAMING_APPDATA,
            SANDBOX_LOCAL_APPDATA,
            SANDBOX_LOCAL_APPDATA_LOW,
            SANDBOX_DOCUMENTS,
            SANDBOX_PROGRAM_DATA,
            SANDBOX_PROFILE,
            SANDBOX_PUBLIC_DOCUMENTS,
            SANDBOX_USER_SAVES,
            SANDBOX_DESKTOP,
            SANDBOX_PROGRAM_FILES,
            SANDBOX_SYSTEM,
            SANDBOX_WINDOWS,
        ] {
            virtual_paths.insert(normalize_sandbox_key(dir));
        }
        Self {
            vfs: RwLock::new(None),
            virtual_existing_paths: RwLock::new(virtual_paths),
            argv_allocs: Mutex::new(BTreeMap::new()),
        }
    }

    /// Attaches a sandboxed [`VfsRouter`] so `PathFileExistsW` resolves mounted sandbox files.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Registers a synthetic sandbox file or directory path for `PathFileExistsW`.
    pub fn register_virtual_path(&self, guest_path: &str) {
        self.virtual_existing_paths
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(normalize_sandbox_key(guest_path));
    }

    /// Number of active `CommandLineToArgvW` buffers awaiting `LocalFree` / `free_argv_w`.
    #[must_use]
    pub fn active_argv_alloc_count(&self) -> usize {
        self.argv_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Resolves a `KNOWNFOLDERID` GUID to its sandboxed Windows path string.
    #[must_use]
    pub fn resolve_known_folder_guid(rfid: &Guid) -> Option<&'static str> {
        if *rfid == FOLDERID_ROAMING_APPDATA {
            Some(SANDBOX_ROAMING_APPDATA)
        } else if *rfid == FOLDERID_LOCAL_APPDATA {
            Some(SANDBOX_LOCAL_APPDATA)
        } else if *rfid == FOLDERID_LOCAL_APPDATA_LOW {
            Some(SANDBOX_LOCAL_APPDATA_LOW)
        } else if *rfid == FOLDERID_DOCUMENTS {
            Some(SANDBOX_DOCUMENTS)
        } else if *rfid == FOLDERID_PROGRAM_DATA {
            Some(SANDBOX_PROGRAM_DATA)
        } else if *rfid == FOLDERID_PROFILE {
            Some(SANDBOX_PROFILE)
        } else if *rfid == FOLDERID_PUBLIC_DOCUMENTS {
            Some(SANDBOX_PUBLIC_DOCUMENTS)
        } else if *rfid == FOLDERID_USER_SAVES {
            Some(SANDBOX_USER_SAVES)
        } else if *rfid == FOLDERID_DESKTOP {
            Some(SANDBOX_DESKTOP)
        } else if *rfid == FOLDERID_PROGRAM_FILES {
            Some(SANDBOX_PROGRAM_FILES)
        } else if *rfid == FOLDERID_SYSTEM {
            Some(SANDBOX_SYSTEM)
        } else if *rfid == FOLDERID_WINDOWS {
            Some(SANDBOX_WINDOWS)
        } else {
            None
        }
    }

    /// Resolves a `CSIDL_*` value to its sandboxed Windows path string.
    #[must_use]
    pub fn resolve_csidl(csidl: i32) -> Option<&'static str> {
        match csidl & 0x00FF {
            CSIDL_DESKTOP => Some(SANDBOX_DESKTOP),
            CSIDL_PERSONAL => Some(SANDBOX_DOCUMENTS),
            CSIDL_APPDATA => Some(SANDBOX_ROAMING_APPDATA),
            CSIDL_LOCAL_APPDATA => Some(SANDBOX_LOCAL_APPDATA),
            CSIDL_COMMON_APPDATA => Some(SANDBOX_PROGRAM_DATA),
            CSIDL_WINDOWS => Some(SANDBOX_WINDOWS),
            CSIDL_SYSTEM => Some(SANDBOX_SYSTEM),
            CSIDL_PROGRAM_FILES => Some(SANDBOX_PROGRAM_FILES),
            CSIDL_PROFILE => Some(SANDBOX_PROFILE),
            CSIDL_COMMON_DOCUMENTS => Some(SANDBOX_PUBLIC_DOCUMENTS),
            _ => None,
        }
    }

    /// `SHGetKnownFolderPath` allocating the result via [`ComRuntimeState`]'s `CoTaskMemAlloc`.
    pub fn get_known_folder_path(
        &self,
        rfid: &Guid,
        com: &ComRuntimeState,
        recorder: Option<&FlightRecorder>,
    ) -> Result<*mut u16, i32> {
        if let Some(rec) = recorder {
            rec.record_hle_call(
                SHELL32_DLL,
                "SHGetKnownFolderPath",
                HleCallDisposition::Handled,
            );
        }
        let Some(path) = Self::resolve_known_folder_guid(rfid) else {
            return Err(HRESULT_FILE_NOT_FOUND);
        };
        let ptr = com.alloc_wide_string(path, None);
        if ptr.is_null() {
            return Err(E_FAIL);
        }
        Ok(ptr)
    }

    /// `PathFileExistsW` checked strictly against mounted `VfsRouter` and virtual sandbox paths.
    #[must_use]
    pub fn path_file_exists(&self, raw_path: &str, recorder: Option<&FlightRecorder>) -> bool {
        if let Some(rec) = recorder {
            rec.record_hle_call(SHLWAPI_DLL, "PathFileExistsW", HleCallDisposition::Handled);
        }
        if raw_path.is_empty() || raw_path.contains('\0') || raw_path.starts_with("\\\\") {
            return false;
        }
        if let Some(vfs) = self
            .vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned()
        {
            if let Ok((_, host_path)) = vfs.resolve_guest_path(raw_path) {
                if host_path.exists() {
                    return true;
                }
            }
        }
        let norm = normalize_sandbox_key(raw_path);
        if norm.split('\\').any(|seg| seg == "..") {
            return false;
        }
        self.virtual_existing_paths
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&norm)
    }

    /// Parses a Windows command line per Win32 `CommandLineToArgvW` rules and allocates
    /// a contiguous tracked pointer-table + UTF-16LE block.
    pub fn command_line_to_argv_w(
        &self,
        cmdline: &str,
        recorder: Option<&FlightRecorder>,
    ) -> (*mut *mut u16, i32) {
        if let Some(rec) = recorder {
            rec.record_hle_call(
                SHELL32_DLL,
                "CommandLineToArgvW",
                HleCallDisposition::Handled,
            );
        }
        let parsed = parse_command_line_w(cmdline);
        let wide_args: Vec<Vec<u16>> = if parsed.is_empty() {
            vec!["guest.exe"
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect()]
        } else {
            parsed
                .into_iter()
                .map(|s| s.encode_utf16().chain(std::iter::once(0)).collect())
                .collect()
        };
        let count = wide_args.len();
        let ptr_table_bytes = (count + 1) * std::mem::size_of::<*mut u16>();
        let str_units: usize = wide_args.iter().map(Vec::len).sum();
        let total_bytes = ptr_table_bytes + str_units * 2;
        let Ok(layout) = Layout::from_size_align(total_bytes.max(16), 16) else {
            return (std::ptr::null_mut(), 0);
        };
        // SAFETY: `layout` has non-zero size and power-of-two alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(nn) = NonNull::new(raw) else {
            return (std::ptr::null_mut(), 0);
        };
        self.argv_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(raw as usize, LocalArgvAlloc { ptr: nn, layout });

        let ptr_table = raw.cast::<*mut u16>();
        // SAFETY: `raw` has space for `(count + 1)` pointers followed by `str_units` `u16`s.
        unsafe {
            let mut str_cur = raw.add(ptr_table_bytes).cast::<u16>();
            for (idx, w) in wide_args.iter().enumerate() {
                std::ptr::copy_nonoverlapping(w.as_ptr(), str_cur, w.len());
                *ptr_table.add(idx) = str_cur;
                str_cur = str_cur.add(w.len());
            }
            *ptr_table.add(count) = std::ptr::null_mut();
        }
        (ptr_table, count as i32)
    }

    /// Frees a buffer previously allocated by [`ShellSandboxState::command_line_to_argv_w`].
    pub fn free_argv_w(&self, argv: *mut *mut u16) -> bool {
        if argv.is_null() {
            return true;
        }
        let removed = self
            .argv_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(argv as usize));
        if let Some(entry) = removed {
            // SAFETY: `entry.ptr` was allocated via `alloc_zeroed(entry.layout)` and just removed.
            unsafe {
                dealloc(entry.ptr.as_ptr(), entry.layout);
            }
            true
        } else {
            false
        }
    }
}

#[must_use]
pub fn normalize_sandbox_key(path: &str) -> String {
    let mut s = path.trim().replace('/', "\\").to_ascii_lowercase();
    while s.ends_with('\\') && !(s.len() == 3 && s.as_bytes()[1] == b':') && s.len() > 1 {
        s.pop();
    }
    s
}

/// Parses a Windows command line string according to Win32 `CommandLineToArgvW` quoting and
/// backslash-escaping rules.
#[must_use]
pub fn parse_command_line_w(cmdline: &str) -> Vec<String> {
    let chars: Vec<char> = cmdline.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut args = Vec::new();

    // Skip any leading spaces/tabs before argv[0].
    while i < n && (chars[i] == ' ' || chars[i] == '\t') {
        i += 1;
    }
    if i >= n {
        return args;
    }

    // Argv[0] follows special Win32 rules: quotes delimit literally without backslash escaping.
    let mut arg0 = String::new();
    if chars[i] == '"' {
        i += 1;
        while i < n && chars[i] != '"' {
            arg0.push(chars[i]);
            i += 1;
        }
        if i < n && chars[i] == '"' {
            i += 1;
        }
    } else {
        while i < n && chars[i] != ' ' && chars[i] != '\t' {
            arg0.push(chars[i]);
            i += 1;
        }
    }
    args.push(arg0);

    // Remaining arguments follow standard VC++ / CommandLineToArgvW backslash/quote rules.
    while i < n {
        while i < n && (chars[i] == ' ' || chars[i] == '\t') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let mut cur = String::new();
        let mut in_quotes = false;
        while i < n {
            if !in_quotes && (chars[i] == ' ' || chars[i] == '\t') {
                break;
            }
            if chars[i] == '\\' {
                let mut slashes = 0usize;
                while i < n && chars[i] == '\\' {
                    slashes += 1;
                    i += 1;
                }
                if i < n && chars[i] == '"' {
                    for _ in 0..(slashes / 2) {
                        cur.push('\\');
                    }
                    if slashes % 2 == 1 {
                        cur.push('"');
                        i += 1;
                    } else if in_quotes && i + 1 < n && chars[i + 1] == '"' {
                        cur.push('"');
                        i += 2;
                    } else {
                        in_quotes = !in_quotes;
                        i += 1;
                    }
                } else {
                    for _ in 0..slashes {
                        cur.push('\\');
                    }
                }
            } else if chars[i] == '"' {
                if in_quotes && i + 1 < n && chars[i + 1] == '"' {
                    cur.push('"');
                    i += 2;
                } else {
                    in_quotes = !in_quotes;
                    i += 1;
                }
            } else {
                cur.push(chars[i]);
                i += 1;
            }
        }
        args.push(cur);
    }

    args
}

/// Pure-Rust Win32 `PathRemoveFileSpecW` transform on UTF-16 code units.
/// Returns `true` if the path was modified.
pub fn path_remove_file_spec_units(units: &mut Vec<u16>) -> bool {
    if units.is_empty() {
        return false;
    }
    let len = units.len();
    // Drive root like `C:\` or single `\` cannot be shortened further.
    if len == 1 && (units[0] == b'\\' as u16 || units[0] == b'/' as u16) {
        return false;
    }
    if len == 3 && units[1] == b':' as u16 && (units[2] == b'\\' as u16 || units[2] == b'/' as u16)
    {
        return false;
    }
    // Trailing backslash (outside root): remove just the trailing separator.
    if units[len - 1] == b'\\' as u16 || units[len - 1] == b'/' as u16 {
        units.pop();
        return true;
    }
    if let Some(last_sep) = units
        .iter()
        .rposition(|&c| c == b'\\' as u16 || c == b'/' as u16)
    {
        if last_sep == 0 {
            units.truncate(1);
        } else if last_sep == 2 && units[1] == b':' as u16 {
            units.truncate(3);
        } else {
            units.truncate(last_sep);
        }
        return true;
    }
    units.clear();
    true
}

/// Computes the byte/element offset of the file extension (including `.`) inside UTF-16 `units`,
/// or `units.len()` (pointing to the NUL terminator) if none exists.
#[must_use]
pub fn path_find_extension_offset(units: &[u16]) -> usize {
    let mut dot_pos: Option<usize> = None;
    for (idx, &ch) in units.iter().enumerate() {
        if ch == b'\\' as u16 || ch == b'/' as u16 || ch == b':' as u16 {
            dot_pos = None;
        } else if ch == b'.' as u16 {
            dot_pos = Some(idx);
        }
    }
    dot_pos.unwrap_or(units.len())
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_sh_get_known_folder_path(
    rfid: *const Guid,
    _dw_flags: u32,
    _h_token: *mut c_void,
    ppsz_path: *mut *mut u16,
) -> i32 {
    if ppsz_path.is_null() || (ppsz_path as usize) < 0x10000 {
        return E_INVALIDARG;
    }
    unsafe { *ppsz_path = std::ptr::null_mut() };
    let Some(guid) = (unsafe { read_guid_unaligned(rfid) }) else {
        return E_INVALIDARG;
    };
    let ctx = default_os_ext();
    match ctx
        .shell
        .get_known_folder_path(&guid, &ctx.com, ctx.recorder())
    {
        Ok(ptr) => {
            unsafe { *ppsz_path = ptr };
            S_OK
        }
        Err(hr) => hr,
    }
});

win64_abi_fn!(hle_sh_get_folder_path_w(
    _hwnd: *mut c_void,
    csidl: i32,
    _h_token: *mut c_void,
    _dw_flags: u32,
    psz_path: *mut u16,
) -> i32 {
    if psz_path.is_null() || (psz_path as usize) < 0x10000 {
        return E_INVALIDARG;
    }
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(SHELL32_DLL, "SHGetFolderPathW", HleCallDisposition::Handled);
    }
    let Some(path) = ShellSandboxState::resolve_csidl(csidl) else {
        unsafe { *psz_path = 0 };
        return E_INVALIDARG;
    };
    let units: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    if units.len() > MAX_PATH_UNITS {
        unsafe { *psz_path = 0 };
        return E_FAIL;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), psz_path, units.len());
    }
    S_OK
});

win64_abi_fn!(hle_command_line_to_argv_w(
    lp_cmd_line: *const u16,
    p_num_args: *mut i32,
) -> *mut *mut u16 {
    if p_num_args.is_null() || (p_num_args as usize) < 0x10000 {
        return std::ptr::null_mut();
    }
    let cmd = unsafe { read_wstr_bounded(lp_cmd_line, 32768) }.unwrap_or_default();
    let ctx = default_os_ext();
    let (ptr_table, count) = ctx.shell.command_line_to_argv_w(&cmd, ctx.recorder());
    unsafe { *p_num_args = count };
    ptr_table
});

win64_abi_fn!(hle_path_file_exists_w(psz_path: *const u16) -> i32 {
    let Some(path) = (unsafe { read_wstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    let ctx = default_os_ext();
    i32::from(ctx.shell.path_file_exists(&path, ctx.recorder()))
});

win64_abi_fn!(hle_path_remove_file_spec_w(psz_path: *mut u16) -> i32 {
    if psz_path.is_null() || (psz_path as usize) < 0x10000 {
        return 0;
    }
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(
            SHLWAPI_DLL,
            "PathRemoveFileSpecW",
            HleCallDisposition::Handled,
        );
    }
    let mut units = Vec::new();
    for i in 0..4096 {
        let ch = unsafe { *psz_path.add(i) };
        if ch == 0 {
            break;
        }
        units.push(ch);
    }
    let changed = path_remove_file_spec_units(&mut units);
    if changed {
        unsafe {
            if !units.is_empty() {
                std::ptr::copy_nonoverlapping(units.as_ptr(), psz_path, units.len());
            }
            *psz_path.add(units.len()) = 0;
        }
    }
    i32::from(changed)
});

win64_abi_fn!(hle_path_find_extension_w(psz_path: *const u16) -> *const u16 {
    if psz_path.is_null() || (psz_path as usize) < 0x10000 {
        return std::ptr::null();
    }
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(
            SHLWAPI_DLL,
            "PathFindExtensionW",
            HleCallDisposition::Handled,
        );
    }
    let mut units = Vec::new();
    for i in 0..4096 {
        let ch = unsafe { *psz_path.add(i) };
        if ch == 0 {
            break;
        }
        units.push(ch);
    }
    let off = path_find_extension_offset(&units);
    unsafe { psz_path.add(off) }
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        ("shell32.dll", "SHGetKnownFolderPath") => {
            hle_sh_get_known_folder_path as *const () as usize
        }
        ("shell32.dll", "SHGetFolderPathW") => hle_sh_get_folder_path_w as *const () as usize,
        ("shell32.dll", "CommandLineToArgvW") => hle_command_line_to_argv_w as *const () as usize,
        ("shlwapi.dll", "PathFileExistsW") => hle_path_file_exists_w as *const () as usize,
        ("shlwapi.dll", "PathRemoveFileSpecW") => hle_path_remove_file_spec_w as *const () as usize,
        ("shlwapi.dll", "PathFindExtensionW") => hle_path_find_extension_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}
