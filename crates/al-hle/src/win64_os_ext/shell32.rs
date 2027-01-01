//! Pure-Rust sandboxed Known Folders, `CommandLineToArgvW`, and `shlwapi.dll` path helpers
//! (`shell32.dll` / `shlwapi.dll`). Never queries host user profiles or host files directly.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlobj_core/nf-shlobj_core-shgetknownfolderpath
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shellapi/nf-shellapi-commandlinetoargvw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlwapi/

use super::ole32::ComRuntimeState;
use super::{
    default_os_ext, is_canonical_user_ptr, read_guid_unaligned, read_wstr_bounded, E_FAIL,
    E_INVALIDARG, HRESULT_FILE_NOT_FOUND, S_OK,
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
const MAX_ARGV_ALLOCS: usize = 4_096;
/// Maximum number of characters scanned by [`parse_command_line_w`].
pub const MAX_CMDLINE_CHARS: usize = 32_768;
/// Maximum number of parsed tokens returned by [`parse_command_line_w`].
pub const MAX_CMDLINE_ARGV_COUNT: usize = 4_096;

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
/// `FOLDERID_Downloads` (`{374DE290-123F-4565-9164-39C4925E467B}`).
pub const FOLDERID_DOWNLOADS: Guid = Guid::new(
    0x374D_E290,
    0x123F,
    0x4565,
    [0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B],
);
/// `FOLDERID_Public` (`{DFDF76A2-C82A-4D63-906A-5644AC457385}`).
pub const FOLDERID_PUBLIC: Guid = Guid::new(
    0xDFDF_76A2,
    0xC82A,
    0x4D63,
    [0x90, 0x6A, 0x56, 0x44, 0xAC, 0x45, 0x73, 0x85],
);
/// `FOLDERID_Fonts` (`{FD228CB7-AE11-4AE3-864C-16F3910AB8FE}`).
pub const FOLDERID_FONTS: Guid = Guid::new(
    0xFD22_8CB7,
    0xAE11,
    0x4AE3,
    [0x86, 0x4C, 0x16, 0xF3, 0x91, 0x0A, 0xB8, 0xFE],
);

/// Standard `CSIDL_*` constants for `SHGetFolderPathA/W` and `SHGetSpecialFolderPathA/W`.
pub const CSIDL_DESKTOP: i32 = 0x0000;
pub const CSIDL_PERSONAL: i32 = 0x0005;
pub const CSIDL_FONTS: i32 = 0x0014;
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
const SANDBOX_DOWNLOADS: &str = "C:\\Users\\AnotherLayer\\Downloads";
const SANDBOX_PROGRAM_DATA: &str = "C:\\ProgramData";
const SANDBOX_PROFILE: &str = "C:\\Users\\AnotherLayer";
const SANDBOX_PUBLIC: &str = "C:\\Users\\Public";
const SANDBOX_PUBLIC_DOCUMENTS: &str = "C:\\Users\\Public\\Documents";
const SANDBOX_USER_SAVES: &str = "C:\\Users\\AnotherLayer\\SavedData";
const SANDBOX_DESKTOP: &str = "C:\\Users\\AnotherLayer\\Desktop";
const SANDBOX_PROGRAM_FILES: &str = "C:\\Program Files";
const SANDBOX_FONTS: &str = "C:\\Windows\\Fonts";
const SANDBOX_SYSTEM: &str = "C:\\Windows\\System32";
const SANDBOX_WINDOWS: &str = "C:\\Windows";

const SE_ERR_ACCESSDENIED_PTR: usize = 5;
const SHGFI_ATTRIBUTES: u32 = 0x0000_0800;
const SHGFI_DISPLAYNAME: u32 = 0x0000_0200;
const SHGFI_TYPENAME: u32 = 0x0000_0400;
const SHGFI_USEFILEATTRIBUTES: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

/// Win64 `SHFILEINFOW` layout (`shellapi.h`, 696 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShFileInfoW {
    pub h_icon: *mut c_void,
    pub i_icon: i32,
    pub dw_attributes: u32,
    pub sz_display_name: [u16; MAX_PATH_UNITS],
    pub sz_type_name: [u16; 80],
}

/// Win64 `SHELLEXECUTEINFOW` layout (`shellapi.h`, 112 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShellExecuteInfoW {
    pub cb_size: u32,
    pub f_mask: u32,
    pub hwnd: *mut c_void,
    pub lp_verb: *const u16,
    pub lp_file: *const u16,
    pub lp_parameters: *const u16,
    pub lp_directory: *const u16,
    pub n_show: i32,
    pub h_inst_app: *mut c_void,
    pub lp_id_list: *mut c_void,
    pub lp_class: *const u16,
    pub hkey_class: *mut c_void,
    pub dw_hot_key: u32,
    pub h_icon_or_monitor: *mut c_void,
    pub h_process: *mut c_void,
}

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
    virtual_dirs: RwLock<BTreeSet<String>>,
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
        let mut virtual_dirs = BTreeSet::new();
        for dir in [
            SANDBOX_ROAMING_APPDATA,
            SANDBOX_LOCAL_APPDATA,
            SANDBOX_LOCAL_APPDATA_LOW,
            SANDBOX_DOCUMENTS,
            SANDBOX_DOWNLOADS,
            SANDBOX_PROGRAM_DATA,
            SANDBOX_PROFILE,
            SANDBOX_PUBLIC,
            SANDBOX_PUBLIC_DOCUMENTS,
            SANDBOX_USER_SAVES,
            SANDBOX_DESKTOP,
            SANDBOX_PROGRAM_FILES,
            SANDBOX_FONTS,
            SANDBOX_SYSTEM,
            SANDBOX_WINDOWS,
            "C:\\Users",
            "C:\\Users\\AnotherLayer\\AppData",
            "C:\\",
        ] {
            let key = normalize_sandbox_key(dir);
            virtual_paths.insert(key.clone());
            virtual_dirs.insert(key);
        }
        Self {
            vfs: RwLock::new(None),
            virtual_existing_paths: RwLock::new(virtual_paths),
            virtual_dirs: RwLock::new(virtual_dirs),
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

    /// Returns a cloned handle to the currently attached [`VfsRouter`], if any.
    #[must_use]
    pub(crate) fn attached_vfs(&self) -> Option<Arc<VfsRouter>> {
        self.vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned()
    }

    /// Registers a synthetic sandbox file path for `PathFileExistsA/W`.
    pub fn register_virtual_path(&self, guest_path: &str) {
        self.virtual_existing_paths
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(normalize_sandbox_key(guest_path));
    }

    /// Registers a synthetic sandbox directory path for `PathFileExistsA/W` and `PathIsDirectoryA/W`.
    pub fn register_virtual_dir(&self, guest_path: &str) {
        let key = normalize_sandbox_key(guest_path);
        self.virtual_existing_paths
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.clone());
        self.virtual_dirs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key);
    }

    /// Checks whether a sandboxed path is an existing directory (VFS-aware).
    #[must_use]
    pub fn path_is_directory(&self, raw_path: &str) -> bool {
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
                if host_path.is_dir() {
                    return true;
                }
            }
        }
        let norm = normalize_sandbox_key(raw_path);
        if norm.split('\\').any(|seg| seg == "..") {
            return false;
        }
        self.virtual_dirs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&norm)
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
        } else if *rfid == FOLDERID_DOWNLOADS {
            Some(SANDBOX_DOWNLOADS)
        } else if *rfid == FOLDERID_PROGRAM_DATA {
            Some(SANDBOX_PROGRAM_DATA)
        } else if *rfid == FOLDERID_PROFILE {
            Some(SANDBOX_PROFILE)
        } else if *rfid == FOLDERID_PUBLIC {
            Some(SANDBOX_PUBLIC)
        } else if *rfid == FOLDERID_PUBLIC_DOCUMENTS {
            Some(SANDBOX_PUBLIC_DOCUMENTS)
        } else if *rfid == FOLDERID_USER_SAVES {
            Some(SANDBOX_USER_SAVES)
        } else if *rfid == FOLDERID_DESKTOP {
            Some(SANDBOX_DESKTOP)
        } else if *rfid == FOLDERID_PROGRAM_FILES {
            Some(SANDBOX_PROGRAM_FILES)
        } else if *rfid == FOLDERID_FONTS {
            Some(SANDBOX_FONTS)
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
            CSIDL_FONTS => Some(SANDBOX_FONTS),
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
        let Some(ptr_table_bytes) = count
            .checked_add(1)
            .and_then(|n| n.checked_mul(std::mem::size_of::<*mut u16>()))
        else {
            return (std::ptr::null_mut(), 0);
        };
        let Some(str_bytes) = wide_args
            .iter()
            .try_fold(0usize, |acc, v| acc.checked_add(v.len()))
            .and_then(|u| u.checked_mul(2))
        else {
            return (std::ptr::null_mut(), 0);
        };
        let Some(total_bytes) = ptr_table_bytes.checked_add(str_bytes) else {
            return (std::ptr::null_mut(), 0);
        };
        {
            let allocs = self
                .argv_allocs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if allocs.len() >= MAX_ARGV_ALLOCS {
                return (std::ptr::null_mut(), 0);
            }
        }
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
    let chars: Vec<char> = cmdline.chars().take(MAX_CMDLINE_CHARS).collect();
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
    while i < n && args.len() < MAX_CMDLINE_ARGV_COUNT {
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
    if !is_canonical_user_ptr(ppsz_path as usize) {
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
    if !is_canonical_user_ptr(psz_path as usize) {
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
    if !is_canonical_user_ptr(p_num_args as usize) {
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
    if !is_canonical_user_ptr(psz_path as usize) {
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
        let ch = unsafe { std::ptr::read_unaligned(psz_path.add(i)) };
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
            std::ptr::write_unaligned(psz_path.add(units.len()), 0);
        }
    }
    i32::from(changed)
});

win64_abi_fn!(hle_path_find_extension_w(psz_path: *const u16) -> *const u16 {
    if !is_canonical_user_ptr(psz_path as usize) {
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
        let ch = unsafe { std::ptr::read_unaligned(psz_path.add(i)) };
        if ch == 0 {
            break;
        }
        units.push(ch);
    }
    let off = path_find_extension_offset(&units);
    unsafe { psz_path.add(off) }
});

win64_abi_fn!(hle_sh_get_folder_path_a(
    _hwnd: *mut c_void,
    csidl: i32,
    _h_token: *mut c_void,
    _dw_flags: u32,
    psz_path: *mut u8,
) -> i32 {
    if !is_canonical_user_ptr(psz_path as usize) {
        return E_INVALIDARG;
    }
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(SHELL32_DLL, "SHGetFolderPathA", HleCallDisposition::Handled);
    }
    let Some(path) = ShellSandboxState::resolve_csidl(csidl) else {
        unsafe { *psz_path = 0 };
        return E_INVALIDARG;
    };
    let bytes = path.as_bytes();
    if bytes.len() + 1 > MAX_PATH_UNITS {
        unsafe { *psz_path = 0 };
        return E_FAIL;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), psz_path, bytes.len());
        *psz_path.add(bytes.len()) = 0;
    }
    S_OK
});

win64_abi_fn!(hle_sh_get_special_folder_path_a(
    _hwnd: *mut c_void,
    psz_path: *mut u8,
    csidl: i32,
    _f_create: i32,
) -> i32 {
    if !is_canonical_user_ptr(psz_path as usize) {
        return 0;
    }
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(
            SHELL32_DLL,
            "SHGetSpecialFolderPathA",
            HleCallDisposition::Handled,
        );
    }
    let Some(path) = ShellSandboxState::resolve_csidl(csidl) else {
        unsafe { *psz_path = 0 };
        return 0;
    };
    let bytes = path.as_bytes();
    if bytes.len() + 1 > MAX_PATH_UNITS {
        unsafe { *psz_path = 0 };
        return 0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), psz_path, bytes.len());
        *psz_path.add(bytes.len()) = 0;
    }
    1
});

win64_abi_fn!(hle_sh_get_special_folder_path_w(
    _hwnd: *mut c_void,
    psz_path: *mut u16,
    csidl: i32,
    _f_create: i32,
) -> i32 {
    if !is_canonical_user_ptr(psz_path as usize) {
        return 0;
    }
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(
            SHELL32_DLL,
            "SHGetSpecialFolderPathW",
            HleCallDisposition::Handled,
        );
    }
    let Some(path) = ShellSandboxState::resolve_csidl(csidl) else {
        unsafe { *psz_path = 0 };
        return 0;
    };
    let units: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    if units.len() > MAX_PATH_UNITS {
        unsafe { *psz_path = 0 };
        return 0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), psz_path, units.len());
    }
    1
});

win64_abi_fn!(hle_drag_query_file_a(
    _h_drop: *mut c_void,
    i_file: u32,
    lpsz_file: *mut u8,
    cch: u32,
) -> u32 {
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(SHELL32_DLL, "DragQueryFileA", HleCallDisposition::Handled);
    }
    if i_file != u32::MAX && is_canonical_user_ptr(lpsz_file as usize) && cch > 0 {
        unsafe { *lpsz_file = 0 };
    }
    0
});

win64_abi_fn!(hle_extract_icon_ex_w(
    _lpsz_file: *const u16,
    n_icon_index: i32,
    phicon_large: *mut *mut c_void,
    phicon_small: *mut *mut c_void,
    n_icons: u32,
) -> u32 {
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(SHELL32_DLL, "ExtractIconExW", HleCallDisposition::Handled);
    }
    if n_icon_index != -1 {
        let count = n_icons.min(256) as usize;
        if is_canonical_user_ptr(phicon_large as usize) {
            for i in 0..count {
                unsafe { *phicon_large.add(i) = std::ptr::null_mut() };
            }
        }
        if is_canonical_user_ptr(phicon_small as usize) {
            for i in 0..count {
                unsafe { *phicon_small.add(i) = std::ptr::null_mut() };
            }
        }
    }
    0
});

win64_abi_fn!(hle_sh_get_file_info_w(
    psz_path: *const u16,
    dw_file_attributes: u32,
    psfi: *mut ShFileInfoW,
    cb_file_info: u32,
    u_flags: u32,
) -> usize {
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(SHELL32_DLL, "SHGetFileInfoW", HleCallDisposition::Handled);
    }
    if !is_canonical_user_ptr(psfi as usize)
        || (cb_file_info as usize) < std::mem::size_of::<ShFileInfoW>()
    {
        return 0;
    }
    let Some(path) = (unsafe { read_wstr_bounded(psz_path, 4096) }) else {
        return 0;
    };
    let use_attrs = (u_flags & SHGFI_USEFILEATTRIBUTES) != 0;
    let is_dir = if use_attrs {
        (dw_file_attributes & FILE_ATTRIBUTE_DIRECTORY) != 0
    } else {
        if !ctx.shell.path_file_exists(&path, None) {
            return 0;
        }
        ctx.shell.path_is_directory(&path)
    };
    let mut info = ShFileInfoW {
        h_icon: std::ptr::null_mut(),
        i_icon: 0,
        dw_attributes: 0,
        sz_display_name: [0u16; MAX_PATH_UNITS],
        sz_type_name: [0u16; 80],
    };
    if (u_flags & SHGFI_ATTRIBUTES) != 0 {
        info.dw_attributes = if is_dir {
            FILE_ATTRIBUTE_DIRECTORY
        } else {
            FILE_ATTRIBUTE_NORMAL
        };
    }
    if (u_flags & SHGFI_DISPLAYNAME) != 0 {
        let base = path
            .rsplit(['\\', '/'])
            .find(|s| !s.is_empty())
            .unwrap_or(path.as_str());
        let units: Vec<u16> = base.encode_utf16().take(MAX_PATH_UNITS - 1).collect();
        info.sz_display_name[..units.len()].copy_from_slice(&units);
    }
    if (u_flags & SHGFI_TYPENAME) != 0 {
        let type_name = if is_dir { "File folder" } else { "File" };
        let units: Vec<u16> = type_name.encode_utf16().take(79).collect();
        info.sz_type_name[..units.len()].copy_from_slice(&units);
    }
    unsafe { std::ptr::write_unaligned(psfi, info) };
    1
});

win64_abi_fn!(hle_shell_execute_ex_w(p_exec_info: *mut ShellExecuteInfoW) -> i32 {
    let ctx = default_os_ext();
    if let Some(rec) = ctx.recorder() {
        rec.record_hle_call(SHELL32_DLL, "ShellExecuteExW", HleCallDisposition::Handled);
    }
    if !is_canonical_user_ptr(p_exec_info as usize) {
        return 0;
    }
    let mut info = unsafe { std::ptr::read_unaligned(p_exec_info) };
    if (info.cb_size as usize) < std::mem::size_of::<ShellExecuteInfoW>() {
        return 0;
    }
    // Sandboxed: reject host command execution cleanly without leaking or spawning processes.
    info.h_inst_app = SE_ERR_ACCESSDENIED_PTR as *mut c_void;
    info.h_process = std::ptr::null_mut();
    unsafe { std::ptr::write_unaligned(p_exec_info, info) };
    0
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        ("shell32.dll", "SHGetKnownFolderPath") => {
            hle_sh_get_known_folder_path as *const () as usize
        }
        ("shell32.dll", "SHGetFolderPathA") => hle_sh_get_folder_path_a as *const () as usize,
        ("shell32.dll", "SHGetFolderPathW") => hle_sh_get_folder_path_w as *const () as usize,
        ("shell32.dll", "SHGetSpecialFolderPathA") => {
            hle_sh_get_special_folder_path_a as *const () as usize
        }
        ("shell32.dll", "SHGetSpecialFolderPathW") => {
            hle_sh_get_special_folder_path_w as *const () as usize
        }
        ("shell32.dll", "CommandLineToArgvW") => hle_command_line_to_argv_w as *const () as usize,
        ("shell32.dll", "DragQueryFileA") => hle_drag_query_file_a as *const () as usize,
        ("shell32.dll", "ExtractIconExW") => hle_extract_icon_ex_w as *const () as usize,
        ("shell32.dll", "SHGetFileInfoW") => hle_sh_get_file_info_w as *const () as usize,
        ("shell32.dll", "ShellExecuteExW") => hle_shell_execute_ex_w as *const () as usize,
        ("shlwapi.dll", "PathFileExistsW") => hle_path_file_exists_w as *const () as usize,
        ("shlwapi.dll", "PathRemoveFileSpecW") => hle_path_remove_file_spec_w as *const () as usize,
        ("shlwapi.dll", "PathFindExtensionW") => hle_path_find_extension_w as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn known_folders_downloads_public_fonts_and_csidl() {
        assert_eq!(
            ShellSandboxState::resolve_known_folder_guid(&FOLDERID_DOWNLOADS),
            Some("C:\\Users\\AnotherLayer\\Downloads")
        );
        assert_eq!(
            ShellSandboxState::resolve_known_folder_guid(&FOLDERID_PUBLIC),
            Some("C:\\Users\\Public")
        );
        assert_eq!(
            ShellSandboxState::resolve_known_folder_guid(&FOLDERID_FONTS),
            Some("C:\\Windows\\Fonts")
        );
        assert_eq!(
            ShellSandboxState::resolve_csidl(CSIDL_FONTS),
            Some("C:\\Windows\\Fonts")
        );
        let state = ShellSandboxState::new();
        assert!(state.path_is_directory("C:\\Users\\AnotherLayer\\Downloads"));
        assert!(state.path_is_directory("C:\\Windows\\Fonts"));
        assert!(state.path_is_directory("C:\\Users\\Public"));
        assert!(!state.path_is_directory("C:\\Windows\\..\\System32"));
    }

    #[test]
    fn command_line_to_argv_microsoft_edge_cases() {
        assert_eq!(
            parse_command_line_w(r#""C:\Program Files\App\app.exe" "a\\b" c\"d "e\" f" "g\\""#),
            vec![
                r"C:\Program Files\App\app.exe",
                r"a\\b",
                r#"c"d"#,
                r#"e" f"#,
                r"g\",
            ]
        );
        assert_eq!(
            parse_command_line_w(r#"app.exe "a""b" c"#),
            vec!["app.exe", r#"a"b"#, "c"]
        );
        assert_eq!(parse_command_line_w(""), Vec::<String>::new());
    }

    #[test]
    fn shell_folder_a_special_folder_file_info_and_shellexecuteex_sandbox() {
        let mut buf_a = [0u8; MAX_PATH_UNITS];
        assert_eq!(
            unsafe {
                hle_sh_get_folder_path_a(
                    std::ptr::null_mut(),
                    CSIDL_FONTS,
                    std::ptr::null_mut(),
                    0,
                    buf_a.as_mut_ptr(),
                )
            },
            S_OK
        );
        let len_a = buf_a.iter().position(|&b| b == 0).unwrap();
        assert_eq!(
            std::str::from_utf8(&buf_a[..len_a]).unwrap(),
            "C:\\Windows\\Fonts"
        );

        let mut buf_w = [0u16; MAX_PATH_UNITS];
        assert_eq!(
            unsafe {
                hle_sh_get_special_folder_path_w(
                    std::ptr::null_mut(),
                    buf_w.as_mut_ptr(),
                    CSIDL_LOCAL_APPDATA,
                    0,
                )
            },
            1
        );
        let len_w = buf_w.iter().position(|&c| c == 0).unwrap();
        assert_eq!(
            String::from_utf16_lossy(&buf_w[..len_w]),
            "C:\\Users\\AnotherLayer\\AppData\\Local"
        );

        let dir_w = wide_z("C:\\Users\\AnotherLayer\\Downloads");
        let mut sfi = ShFileInfoW {
            h_icon: std::ptr::null_mut(),
            i_icon: 0,
            dw_attributes: 0,
            sz_display_name: [0u16; MAX_PATH_UNITS],
            sz_type_name: [0u16; 80],
        };
        assert_eq!(
            unsafe {
                hle_sh_get_file_info_w(
                    dir_w.as_ptr(),
                    0,
                    &mut sfi,
                    std::mem::size_of::<ShFileInfoW>() as u32,
                    SHGFI_DISPLAYNAME | SHGFI_TYPENAME | SHGFI_ATTRIBUTES,
                )
            },
            1
        );
        let disp_len = sfi.sz_display_name.iter().position(|&c| c == 0).unwrap();
        assert_eq!(
            String::from_utf16_lossy(&sfi.sz_display_name[..disp_len]),
            "Downloads"
        );
        assert_eq!(sfi.dw_attributes, FILE_ATTRIBUTE_DIRECTORY);

        let mut sei = ShellExecuteInfoW {
            cb_size: std::mem::size_of::<ShellExecuteInfoW>() as u32,
            f_mask: 0,
            hwnd: std::ptr::null_mut(),
            lp_verb: std::ptr::null(),
            lp_file: dir_w.as_ptr(),
            lp_parameters: std::ptr::null(),
            lp_directory: std::ptr::null(),
            n_show: 1,
            h_inst_app: std::ptr::null_mut(),
            lp_id_list: std::ptr::null_mut(),
            lp_class: std::ptr::null(),
            hkey_class: std::ptr::null_mut(),
            dw_hot_key: 0,
            h_icon_or_monitor: std::ptr::null_mut(),
            h_process: std::ptr::null_mut(),
        };
        assert_eq!(unsafe { hle_shell_execute_ex_w(&mut sei) }, 0);
        assert_eq!(sei.h_inst_app as usize, SE_ERR_ACCESSDENIED_PTR);

        let mut large = [0x1usize as *mut c_void; 2];
        assert_eq!(
            unsafe {
                hle_extract_icon_ex_w(
                    dir_w.as_ptr(),
                    0,
                    large.as_mut_ptr(),
                    std::ptr::null_mut(),
                    2,
                )
            },
            0
        );
        assert!(large[0].is_null() && large[1].is_null());
    }
}
