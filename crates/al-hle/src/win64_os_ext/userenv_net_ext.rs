//! Pure-Rust, strictly offline, sandboxed Win64 ABI HLE exports for `userenv.dll`,
//! `netapi32.dll`, and `dnsapi.dll` (`GetUserProfileDirectoryA`/`W`,
//! `GetDefaultUserProfileDirectoryA`/`W`, `GetProfilesDirectoryA`/`W`,
//! `GetAllUsersProfileDirectoryA`/`W`, `CreateEnvironmentBlock`,
//! `DestroyEnvironmentBlock`, `NetApiBufferAllocate`, `NetApiBufferFree`,
//! `NetGetJoinInformation`, `NetWkstaGetInfo`, `NetUserGetInfo`,
//! `DnsQuery_A`/`W`/`_UTF8`, `DnsRecordListFree`, `DnsFree`,
//! `DnsFlushResolverCache`), built from public Windows SDK specs with zero
//! external crates, zero host environment/username/hostname access, and zero host
//! network/DNS access.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/userenv/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/lmapibuf/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/lmjoin/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/lmwksta/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/lmaccess/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/windns/

use super::{default_os_ext, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, ERROR_SUCCESS};
use al_core::{FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const USERENV_DLL: &str = "userenv.dll";
const NETAPI32_DLL: &str = "netapi32.dll";
const DNSAPI_DLL: &str = "dnsapi.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_NET_BUFFER_BYTES: usize = 64 * 1024 * 1024;
const MAX_DNS_NAME_UNITS: usize = 512;

/// NetAPI status: success (`0`).
pub const NERR_SUCCESS: u32 = 0;
/// Win32 error: not enough memory (`8`).
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// Win32 error: request not supported (`50`).
pub const ERROR_NOT_SUPPORTED: u32 = 50;
/// NetAPI status: user name could not be found (`2221`).
pub const NERR_USER_NOT_FOUND: u32 = 2221;

/// `NETSETUP_JOIN_STATUS`: joined to a workgroup (`2`).
pub const NET_SETUP_WORKGROUP_NAME: u32 = 2;
/// `WKSTA_INFO_100` platform identifier for Windows NT (`500`).
pub const PLATFORM_ID_NT: u32 = 500;

/// DNS status: DNS name does not exist (`9003`).
pub const DNS_ERROR_RCODE_NAME_ERROR: i32 = 9003;
/// Winsock/DNS status: host not found (`11001`).
pub const WSAHOST_NOT_FOUND: i32 = 11001;

/// Deterministic privacy-safe sandbox user profile directory.
pub const SANDBOX_USER_PROFILE_DIR: &str = "C:\\Users\\AnotherLayerUser";
/// Deterministic privacy-safe sandbox default user profile directory.
pub const SANDBOX_DEFAULT_USER_PROFILE_DIR: &str = "C:\\Users\\Default";
/// Deterministic privacy-safe sandbox profiles root directory.
pub const SANDBOX_PROFILES_DIR: &str = "C:\\Users";
/// Deterministic privacy-safe sandbox all-users profile directory.
pub const SANDBOX_ALL_USERS_PROFILE_DIR: &str = "C:\\ProgramData";
/// Deterministic privacy-safe sandbox computer name.
pub const SANDBOX_COMPUTER_NAME: &str = "ANOTHERLAYER";
/// Deterministic privacy-safe sandbox workgroup name.
pub const SANDBOX_WORKGROUP_NAME: &str = "WORKGROUP";
/// Deterministic privacy-safe sandbox user account name.
pub const SANDBOX_USERNAME: &str = "AnotherLayerUser";

pub(super) const SANDBOX_ENV_VARS: &[(&str, &str)] = &[
    ("ALLUSERSPROFILE", SANDBOX_ALL_USERS_PROFILE_DIR),
    ("APPDATA", "C:\\Users\\AnotherLayerUser\\AppData\\Roaming"),
    ("COMPUTERNAME", SANDBOX_COMPUTER_NAME),
    ("HOMEDRIVE", "C:"),
    ("HOMEPATH", "\\Users\\AnotherLayerUser"),
    (
        "LOCALAPPDATA",
        "C:\\Users\\AnotherLayerUser\\AppData\\Local",
    ),
    ("OS", "Windows_NT"),
    ("PUBLIC", "C:\\Users\\Public"),
    ("SystemDrive", "C:"),
    ("SystemRoot", "C:\\Windows"),
    ("TEMP", "C:\\Users\\AnotherLayerUser\\AppData\\Local\\Temp"),
    ("TMP", "C:\\Users\\AnotherLayerUser\\AppData\\Local\\Temp"),
    ("USERDOMAIN", SANDBOX_COMPUTER_NAME),
    ("USERNAME", SANDBOX_USERNAME),
    ("USERPROFILE", SANDBOX_USER_PROFILE_DIR),
    ("windir", "C:\\Windows"),
];

/// C-ABI `WKSTA_INFO_100` layout matching Win64 `lmwksta.h` (`32` bytes).
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WKSTA_INFO_100 {
    pub wki100_platform_id: u32,
    pub wki100_computername: *mut u16,
    pub wki100_langroup: *mut u16,
    pub wki100_ver_major: u32,
    pub wki100_ver_minor: u32,
}

#[derive(Debug, Default)]
struct UserEnvNetTable {
    env_blocks: BTreeMap<usize, Box<[u16]>>,
    net_buffers: BTreeMap<usize, Box<[u64]>>,
    dns_buffers: BTreeMap<usize, Box<[u64]>>,
}

impl UserEnvNetTable {
    fn reset(&mut self) {
        self.env_blocks.clear();
        self.net_buffers.clear();
        self.dns_buffers.clear();
    }
}

/// Thread-safe, strictly offline, privacy-safe `userenv.dll`, `netapi32.dll`, and
/// `dnsapi.dll` HLE state.
///
/// Tracks `CreateEnvironmentBlock`, `NetApiBufferAllocate`, and DNS record/buffer
/// allocations in memory so they can be freed safely and reset deterministically
/// without accessing host environment variables, credentials, usernames, or sockets.
#[derive(Debug)]
pub struct UserEnvNetState {
    table: Mutex<UserEnvNetTable>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
}

impl Default for UserEnvNetState {
    fn default() -> Self {
        Self::new()
    }
}

impl UserEnvNetState {
    /// Creates an isolated, offline `userenv.dll` / `netapi32.dll` / `dnsapi.dll` HLE state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            table: Mutex::new(UserEnvNetTable::default()),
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

    /// Detaches runtime-scoped hooks and frees all tracked guest allocations.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.reset();
    }

    /// Frees all tracked environment blocks, NetAPI buffers, and DNS buffers.
    pub fn reset(&self) {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reset();
        self.last_error_fallback
            .store(ERROR_SUCCESS, Ordering::Release);
    }

    /// Returns the number of currently live `CreateEnvironmentBlock` allocations.
    #[must_use]
    pub fn tracked_env_block_count(&self) -> usize {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .env_blocks
            .len()
    }

    /// Returns the number of currently live `NetApiBufferAllocate` allocations.
    #[must_use]
    pub fn tracked_net_buffer_count(&self) -> usize {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .net_buffers
            .len()
    }

    /// Returns the number of currently live tracked DNS allocations.
    #[must_use]
    pub fn tracked_dns_buffer_count(&self) -> usize {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .dns_buffers
            .len()
    }

    /// Returns the most recent Win32 error recorded by this state.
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

    fn record_call(&self, dll: &str, symbol: &str, detail: String, status_code: i64) {
        let attached = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = attached.as_deref() {
            rec.record_hle_call(dll, symbol, HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert("symbol".to_owned(), TelemetryValue::Str(symbol.to_owned()));
            fields.insert("status_code".to_owned(), TelemetryValue::I64(status_code));
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.userenv_net",
                None,
                detail,
                fields,
            );
        }
    }

    fn fail_win32(&self, dll: &str, symbol: &str, err: u32, detail: String) -> i32 {
        self.set_last_error(err);
        self.record_call(dll, symbol, detail, i64::from(err));
        0
    }

    fn succeed_win32(&self, dll: &str, symbol: &str, detail: String) -> i32 {
        self.set_last_error(ERROR_SUCCESS);
        self.record_call(dll, symbol, detail, i64::from(ERROR_SUCCESS));
        1
    }

    fn alloc_net_buffer_bytes(&self, byte_count: usize) -> Result<*mut u8, u32> {
        if byte_count > MAX_NET_BUFFER_BYTES {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        // Back allocations with 8-byte aligned zeroed `u64` slices so 0-byte requests
        // still receive a unique non-dangling address and struct casts stay aligned.
        let qwords = byte_count.max(1).div_ceil(size_of::<u64>());
        let mut boxed = vec![0u64; qwords].into_boxed_slice();
        let addr = boxed.as_mut_ptr() as usize;
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .net_buffers
            .insert(addr, boxed);
        Ok(addr as *mut u8)
    }

    #[cfg(test)]
    fn alloc_tracked_dns_buffer(&self, byte_count: usize) -> *mut c_void {
        let qwords = byte_count.max(1).div_ceil(size_of::<u64>());
        let mut boxed = vec![0u64; qwords].into_boxed_slice();
        let addr = boxed.as_mut_ptr() as usize;
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .dns_buffers
            .insert(addr, boxed);
        addr as *mut c_void
    }

    // ---- userenv.dll ----

    unsafe fn write_dir_a(
        &self,
        symbol: &str,
        value: &str,
        lp_profile_dir: *mut u8,
        lpcch_size: *mut u32,
    ) -> i32 {
        if !is_valid_guest_ptr(lpcch_size) {
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid lpcchSize pointer"),
            );
        }
        let bytes = value.as_bytes();
        let required = (bytes.len() + 1) as u32;
        // SAFETY: `lpcch_size` passed `is_valid_guest_ptr`.
        let capacity = unsafe { ptr::read_unaligned(lpcch_size) };

        if lp_profile_dir.is_null() {
            // SAFETY: `lpcch_size` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpcch_size, required) };
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INSUFFICIENT_BUFFER,
                format!("{symbol} size query -> ERROR_INSUFFICIENT_BUFFER({required})"),
            );
        }
        if !is_valid_guest_ptr(lp_profile_dir) {
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid lpProfileDir pointer"),
            );
        }
        if capacity < required {
            // SAFETY: `lpcch_size` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpcch_size, required) };
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INSUFFICIENT_BUFFER,
                format!("{symbol} buffer too small ({capacity} < {required})"),
            );
        }

        // SAFETY: `lp_profile_dir` passed `is_valid_guest_ptr` and `capacity >= required`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), lp_profile_dir, bytes.len());
            ptr::write_unaligned(lp_profile_dir.add(bytes.len()), 0);
            ptr::write_unaligned(lpcch_size, required);
        }
        self.succeed_win32(
            USERENV_DLL,
            symbol,
            format!("{symbol} -> {value:?} (cch={required})"),
        )
    }

    unsafe fn write_dir_w(
        &self,
        symbol: &str,
        value: &str,
        lp_profile_dir: *mut u16,
        lpcch_size: *mut u32,
    ) -> i32 {
        if !is_valid_guest_ptr(lpcch_size) {
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid lpcchSize pointer"),
            );
        }
        let units: Vec<u16> = value.encode_utf16().collect();
        let required = (units.len() + 1) as u32;
        // SAFETY: `lpcch_size` passed `is_valid_guest_ptr`.
        let capacity = unsafe { ptr::read_unaligned(lpcch_size) };

        if lp_profile_dir.is_null() {
            // SAFETY: `lpcch_size` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpcch_size, required) };
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INSUFFICIENT_BUFFER,
                format!("{symbol} size query -> ERROR_INSUFFICIENT_BUFFER({required})"),
            );
        }
        if !is_valid_guest_ptr(lp_profile_dir) {
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INVALID_PARAMETER,
                format!("{symbol} invalid lpProfileDir pointer"),
            );
        }
        if capacity < required {
            // SAFETY: `lpcch_size` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lpcch_size, required) };
            return self.fail_win32(
                USERENV_DLL,
                symbol,
                ERROR_INSUFFICIENT_BUFFER,
                format!("{symbol} buffer too small ({capacity} < {required})"),
            );
        }

        for (i, &u) in units.iter().enumerate() {
            // SAFETY: `lp_profile_dir` passed `is_valid_guest_ptr` and `capacity >= required`.
            unsafe { ptr::write_unaligned(lp_profile_dir.add(i), u) };
        }
        // SAFETY: Write trailing NUL unit and required character count including NUL.
        unsafe {
            ptr::write_unaligned(lp_profile_dir.add(units.len()), 0);
            ptr::write_unaligned(lpcch_size, required);
        }
        self.succeed_win32(
            USERENV_DLL,
            symbol,
            format!("{symbol} -> {value:?} (cch={required})"),
        )
    }

    /// `GetUserProfileDirectoryA` -> deterministic sandbox user profile directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable bytes.
    pub unsafe fn get_user_profile_directory_a(
        &self,
        _h_token: usize,
        lp_profile_dir: *mut u8,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_a(
                "GetUserProfileDirectoryA",
                SANDBOX_USER_PROFILE_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `GetUserProfileDirectoryW` -> deterministic sandbox user profile directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable `u16` units.
    pub unsafe fn get_user_profile_directory_w(
        &self,
        _h_token: usize,
        lp_profile_dir: *mut u16,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_w(
                "GetUserProfileDirectoryW",
                SANDBOX_USER_PROFILE_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `GetDefaultUserProfileDirectoryA` -> deterministic sandbox default user profile directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable bytes.
    pub unsafe fn get_default_user_profile_directory_a(
        &self,
        lp_profile_dir: *mut u8,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_a(
                "GetDefaultUserProfileDirectoryA",
                SANDBOX_DEFAULT_USER_PROFILE_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `GetDefaultUserProfileDirectoryW` -> deterministic sandbox default user profile directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable `u16` units.
    pub unsafe fn get_default_user_profile_directory_w(
        &self,
        lp_profile_dir: *mut u16,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_w(
                "GetDefaultUserProfileDirectoryW",
                SANDBOX_DEFAULT_USER_PROFILE_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `GetProfilesDirectoryA` -> deterministic sandbox profiles root directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable bytes.
    pub unsafe fn get_profiles_directory_a(
        &self,
        lp_profile_dir: *mut u8,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_a(
                "GetProfilesDirectoryA",
                SANDBOX_PROFILES_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `GetProfilesDirectoryW` -> deterministic sandbox profiles root directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable `u16` units.
    pub unsafe fn get_profiles_directory_w(
        &self,
        lp_profile_dir: *mut u16,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_w(
                "GetProfilesDirectoryW",
                SANDBOX_PROFILES_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `GetAllUsersProfileDirectoryA` -> deterministic sandbox all-users profile directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable bytes.
    pub unsafe fn get_all_users_profile_directory_a(
        &self,
        lp_profile_dir: *mut u8,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_a(
                "GetAllUsersProfileDirectoryA",
                SANDBOX_ALL_USERS_PROFILE_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `GetAllUsersProfileDirectoryW` -> deterministic sandbox all-users profile directory.
    ///
    /// # Safety
    /// `lpcch_size` must be a valid writable `u32` pointer, and when `lp_profile_dir` is non-null
    /// it must reference at least `*lpcch_size` writable `u16` units.
    pub unsafe fn get_all_users_profile_directory_w(
        &self,
        lp_profile_dir: *mut u16,
        lpcch_size: *mut u32,
    ) -> i32 {
        // SAFETY: Helper validates `lpcch_size` and `lp_profile_dir`.
        unsafe {
            self.write_dir_w(
                "GetAllUsersProfileDirectoryW",
                SANDBOX_ALL_USERS_PROFILE_DIR,
                lp_profile_dir,
                lpcch_size,
            )
        }
    }

    /// `CreateEnvironmentBlock` -> allocates a double-NUL-terminated UTF-16 sandboxed
    /// environment block without reading host environment variables.
    ///
    /// # Safety
    /// `lp_environment` must be a valid writable pointer to a guest pointer slot.
    pub unsafe fn create_environment_block(
        &self,
        lp_environment: *mut *mut c_void,
        _h_token: usize,
        b_inherit: i32,
    ) -> i32 {
        if !is_valid_guest_ptr(lp_environment) {
            return self.fail_win32(
                USERENV_DLL,
                "CreateEnvironmentBlock",
                ERROR_INVALID_PARAMETER,
                "CreateEnvironmentBlock invalid lpEnvironment pointer".to_owned(),
            );
        }

        let mut units = Vec::new();
        for &(key, val) in SANDBOX_ENV_VARS {
            units.extend(key.encode_utf16());
            units.push(u16::from(b'='));
            units.extend(val.encode_utf16());
            units.push(0);
        }
        // Double-NUL termination per Windows environment block specification.
        units.push(0);

        let mut boxed = units.into_boxed_slice();
        let addr = boxed.as_mut_ptr() as usize;
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .env_blocks
            .insert(addr, boxed);

        // SAFETY: `lp_environment` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(lp_environment, addr as *mut c_void) };
        self.succeed_win32(
            USERENV_DLL,
            "CreateEnvironmentBlock",
            format!("CreateEnvironmentBlock(bInherit={b_inherit}) -> 0x{addr:x}"),
        )
    }

    /// `DestroyEnvironmentBlock` -> frees a tracked sandbox environment block.
    pub fn destroy_environment_block(&self, lp_environment: *mut c_void) -> i32 {
        if lp_environment.is_null() {
            return self.fail_win32(
                USERENV_DLL,
                "DestroyEnvironmentBlock",
                ERROR_INVALID_PARAMETER,
                "DestroyEnvironmentBlock(NULL) -> ERROR_INVALID_PARAMETER".to_owned(),
            );
        }
        let addr = lp_environment as usize;
        let removed = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .env_blocks
            .remove(&addr)
            .is_some();
        if removed {
            self.succeed_win32(
                USERENV_DLL,
                "DestroyEnvironmentBlock",
                format!("DestroyEnvironmentBlock(0x{addr:x}) -> TRUE"),
            )
        } else {
            self.fail_win32(
                USERENV_DLL,
                "DestroyEnvironmentBlock",
                ERROR_INVALID_PARAMETER,
                format!("DestroyEnvironmentBlock(0x{addr:x}) unknown block"),
            )
        }
    }

    // ---- netapi32.dll ----

    /// `NetApiBufferAllocate` -> allocates `byte_count` zeroed bytes tracked by `UserEnvNetState`.
    ///
    /// # Safety
    /// `buffer` must be a valid writable pointer to a guest pointer slot.
    pub unsafe fn net_api_buffer_allocate(&self, byte_count: u32, buffer: *mut *mut c_void) -> u32 {
        if !is_valid_guest_ptr(buffer) {
            self.record_call(
                NETAPI32_DLL,
                "NetApiBufferAllocate",
                "NetApiBufferAllocate invalid Buffer pointer".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ERROR_INVALID_PARAMETER;
        }
        match self.alloc_net_buffer_bytes(byte_count as usize) {
            Ok(ptr_out) => {
                // SAFETY: `buffer` passed `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(buffer, ptr_out.cast::<c_void>()) };
                self.record_call(
                    NETAPI32_DLL,
                    "NetApiBufferAllocate",
                    format!(
                        "NetApiBufferAllocate({byte_count}) -> 0x{:x}",
                        ptr_out as usize
                    ),
                    i64::from(NERR_SUCCESS),
                );
                NERR_SUCCESS
            }
            Err(err) => {
                // SAFETY: `buffer` passed `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(buffer, ptr::null_mut()) };
                self.record_call(
                    NETAPI32_DLL,
                    "NetApiBufferAllocate",
                    format!("NetApiBufferAllocate({byte_count}) failed ({err})"),
                    i64::from(err),
                );
                err
            }
        }
    }

    /// `NetApiBufferFree` -> frees a tracked NetAPI buffer (null is a valid no-op).
    pub fn net_api_buffer_free(&self, buffer: *mut c_void) -> u32 {
        if buffer.is_null() {
            self.record_call(
                NETAPI32_DLL,
                "NetApiBufferFree",
                "NetApiBufferFree(NULL) -> NERR_Success".to_owned(),
                i64::from(NERR_SUCCESS),
            );
            return NERR_SUCCESS;
        }
        let addr = buffer as usize;
        let removed = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .net_buffers
            .remove(&addr)
            .is_some();
        let status = if removed {
            NERR_SUCCESS
        } else {
            ERROR_INVALID_PARAMETER
        };
        self.record_call(
            NETAPI32_DLL,
            "NetApiBufferFree",
            format!("NetApiBufferFree(0x{addr:x}) -> {status}"),
            i64::from(status),
        );
        status
    }

    /// `NetGetJoinInformation` -> returns sandboxed `"WORKGROUP"` join status offline.
    ///
    /// # Safety
    /// Non-null `lp_server`, `lp_name_buffer`, and `buffer_type` pointers must reference
    /// valid guest memory matching `NetGetJoinInformation`.
    pub unsafe fn net_get_join_information(
        &self,
        lp_server: *const u16,
        lp_name_buffer: *mut *mut u16,
        buffer_type: *mut u32,
    ) -> u32 {
        if (!lp_server.is_null() && !is_valid_guest_ptr(lp_server))
            || (!lp_name_buffer.is_null() && !is_valid_guest_ptr(lp_name_buffer))
            || (!buffer_type.is_null() && !is_valid_guest_ptr(buffer_type))
        {
            self.record_call(
                NETAPI32_DLL,
                "NetGetJoinInformation",
                "NetGetJoinInformation invalid pointer argument".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ERROR_INVALID_PARAMETER;
        }

        if !lp_name_buffer.is_null() {
            let units: Vec<u16> = SANDBOX_WORKGROUP_NAME
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let byte_len = units.len() * size_of::<u16>();
            let Ok(raw_ptr) = self.alloc_net_buffer_bytes(byte_len) else {
                self.record_call(
                    NETAPI32_DLL,
                    "NetGetJoinInformation",
                    "NetGetJoinInformation allocation failed".to_owned(),
                    i64::from(ERROR_NOT_ENOUGH_MEMORY),
                );
                return ERROR_NOT_ENOUGH_MEMORY;
            };
            let w_ptr = raw_ptr.cast::<u16>();
            for (i, &u) in units.iter().enumerate() {
                // SAFETY: `raw_ptr` is 8-byte aligned with at least `byte_len` writable bytes.
                unsafe { ptr::write_unaligned(w_ptr.add(i), u) };
            }
            // SAFETY: `lp_name_buffer` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(lp_name_buffer, w_ptr) };
        }

        if !buffer_type.is_null() {
            // SAFETY: `buffer_type` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(buffer_type, NET_SETUP_WORKGROUP_NAME) };
        }

        self.record_call(
            NETAPI32_DLL,
            "NetGetJoinInformation",
            format!("NetGetJoinInformation -> {SANDBOX_WORKGROUP_NAME} (NetSetupWorkgroupName=2)"),
            i64::from(NERR_SUCCESS),
        );
        NERR_SUCCESS
    }

    /// `NetWkstaGetInfo` -> populates level `100` (`WKSTA_INFO_100`) with sandboxed names
    /// in a single `NetApiBufferFree`-compatible allocation, or returns `ERROR_NOT_SUPPORTED` (`50`).
    ///
    /// # Safety
    /// `bufptr` must be a valid writable pointer to a guest pointer slot, and non-null
    /// `servername` must reference a valid NUL-terminated UTF-16 string.
    pub unsafe fn net_wksta_get_info(
        &self,
        servername: *const u16,
        level: u32,
        bufptr: *mut *mut u8,
    ) -> u32 {
        if !is_valid_guest_ptr(bufptr) || (!servername.is_null() && !is_valid_guest_ptr(servername))
        {
            self.record_call(
                NETAPI32_DLL,
                "NetWkstaGetInfo",
                "NetWkstaGetInfo invalid pointer argument".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: `bufptr` passed `is_valid_guest_ptr`.
        unsafe { ptr::write_unaligned(bufptr, ptr::null_mut()) };

        if level != 100 {
            self.record_call(
                NETAPI32_DLL,
                "NetWkstaGetInfo",
                format!("NetWkstaGetInfo(level={level}) -> ERROR_NOT_SUPPORTED"),
                i64::from(ERROR_NOT_SUPPORTED),
            );
            return ERROR_NOT_SUPPORTED;
        }

        let comp_units: Vec<u16> = SANDBOX_COMPUTER_NAME
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let group_units: Vec<u16> = SANDBOX_WORKGROUP_NAME
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        let header_bytes = size_of::<WKSTA_INFO_100>();
        let comp_offset = header_bytes;
        let group_offset = comp_offset + comp_units.len() * size_of::<u16>();
        let total_bytes = group_offset + group_units.len() * size_of::<u16>();

        let Ok(base) = self.alloc_net_buffer_bytes(total_bytes) else {
            return ERROR_NOT_ENOUGH_MEMORY;
        };

        // SAFETY: `base` is 8-byte aligned and holds `total_bytes` writable bytes.
        unsafe {
            let comp_ptr = base.add(comp_offset).cast::<u16>();
            for (i, &u) in comp_units.iter().enumerate() {
                ptr::write_unaligned(comp_ptr.add(i), u);
            }
            let group_ptr = base.add(group_offset).cast::<u16>();
            for (i, &u) in group_units.iter().enumerate() {
                ptr::write_unaligned(group_ptr.add(i), u);
            }
            let info = WKSTA_INFO_100 {
                wki100_platform_id: PLATFORM_ID_NT,
                wki100_computername: comp_ptr,
                wki100_langroup: group_ptr,
                wki100_ver_major: 10,
                wki100_ver_minor: 0,
            };
            ptr::write_unaligned(base.cast::<WKSTA_INFO_100>(), info);
            ptr::write_unaligned(bufptr, base);
        }

        self.record_call(
            NETAPI32_DLL,
            "NetWkstaGetInfo",
            format!(
                "NetWkstaGetInfo(level=100) -> computer={SANDBOX_COMPUTER_NAME}, group={SANDBOX_WORKGROUP_NAME}"
            ),
            i64::from(NERR_SUCCESS),
        );
        NERR_SUCCESS
    }

    /// `NetUserGetInfo` -> offline sandbox returns `NERR_UserNotFound` (`2221`).
    ///
    /// # Safety
    /// Non-null `servername`, `username`, and `bufptr` must reference valid guest memory.
    pub unsafe fn net_user_get_info(
        &self,
        servername: *const u16,
        username: *const u16,
        level: u32,
        bufptr: *mut *mut u8,
    ) -> u32 {
        if is_valid_guest_ptr(bufptr) {
            // SAFETY: `bufptr` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(bufptr, ptr::null_mut()) };
        }
        if (!servername.is_null() && !is_valid_guest_ptr(servername))
            || (!username.is_null() && !is_valid_guest_ptr(username))
            || (!bufptr.is_null() && !is_valid_guest_ptr(bufptr))
        {
            self.record_call(
                NETAPI32_DLL,
                "NetUserGetInfo",
                "NetUserGetInfo invalid pointer argument".to_owned(),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: `username` is null or passed `is_valid_guest_ptr`.
        let user_str = unsafe { read_optional_wstr(username, MAX_DNS_NAME_UNITS) };
        self.record_call(
            NETAPI32_DLL,
            "NetUserGetInfo",
            format!("NetUserGetInfo(user={user_str:?}, level={level}) -> NERR_UserNotFound"),
            i64::from(NERR_USER_NOT_FOUND),
        );
        NERR_USER_NOT_FOUND
    }

    /// `NetUserEnum` -> offline sandbox returns 0 entries (`NERR_Success`).
    ///
    /// # Safety
    /// Non-null output pointers must reference writable guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn net_user_enum(
        &self,
        servername: *const u16,
        level: u32,
        _filter: u32,
        bufptr: *mut *mut u8,
        _prefmaxlen: u32,
        entriesread: *mut u32,
        totalentries: *mut u32,
        resume_handle: *mut u32,
    ) -> u32 {
        if !servername.is_null() && !is_valid_guest_ptr(servername) {
            return ERROR_INVALID_PARAMETER;
        }
        if !is_valid_guest_ptr(bufptr)
            || !is_valid_guest_ptr(entriesread)
            || !is_valid_guest_ptr(totalentries)
        {
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: Output pointers passed `is_valid_guest_ptr`.
        unsafe {
            ptr::write_unaligned(bufptr, ptr::null_mut());
            ptr::write_unaligned(entriesread, 0);
            ptr::write_unaligned(totalentries, 0);
            if is_valid_guest_ptr(resume_handle) {
                ptr::write_unaligned(resume_handle, 0);
            }
        }
        self.record_call(
            NETAPI32_DLL,
            "NetUserEnum",
            format!("NetUserEnum(level={level}) -> 0 entries (offline)"),
            i64::from(NERR_SUCCESS),
        );
        NERR_SUCCESS
    }

    /// `NetUserGetLocalGroups` -> offline sandbox returns 0 entries (`NERR_Success`).
    ///
    /// # Safety
    /// Non-null input/output pointers must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn net_user_get_local_groups(
        &self,
        servername: *const u16,
        username: *const u16,
        level: u32,
        _flags: u32,
        bufptr: *mut *mut u8,
        _prefmaxlen: u32,
        entriesread: *mut u32,
        totalentries: *mut u32,
    ) -> u32 {
        if (!servername.is_null() && !is_valid_guest_ptr(servername))
            || (!username.is_null() && !is_valid_guest_ptr(username))
            || !is_valid_guest_ptr(bufptr)
            || !is_valid_guest_ptr(entriesread)
            || !is_valid_guest_ptr(totalentries)
        {
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: Output pointers passed `is_valid_guest_ptr`.
        unsafe {
            ptr::write_unaligned(bufptr, ptr::null_mut());
            ptr::write_unaligned(entriesread, 0);
            ptr::write_unaligned(totalentries, 0);
        }
        self.record_call(
            NETAPI32_DLL,
            "NetUserGetLocalGroups",
            format!("NetUserGetLocalGroups(level={level}) -> 0 entries (offline)"),
            i64::from(NERR_SUCCESS),
        );
        NERR_SUCCESS
    }

    // ---- dnsapi.dll ----

    unsafe fn dns_query_common<T: CharUnit>(
        &self,
        symbol: &str,
        psz_name: *const T,
        w_type: u16,
        options: u32,
        pp_query_results: *mut *mut c_void,
    ) -> i32 {
        if !pp_query_results.is_null() {
            if !is_valid_guest_ptr(pp_query_results) {
                self.record_call(
                    DNSAPI_DLL,
                    symbol,
                    format!("{symbol} invalid ppQueryResults pointer"),
                    i64::from(ERROR_INVALID_PARAMETER),
                );
                return ERROR_INVALID_PARAMETER as i32;
            }
            // SAFETY: `pp_query_results` passed `is_valid_guest_ptr`.
            unsafe { ptr::write_unaligned(pp_query_results, ptr::null_mut()) };
        }
        if !is_valid_guest_ptr(psz_name) {
            self.record_call(
                DNSAPI_DLL,
                symbol,
                format!("{symbol} invalid pszName pointer"),
                i64::from(ERROR_INVALID_PARAMETER),
            );
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: `psz_name` passed `is_valid_guest_ptr`.
        let name = unsafe { read_bounded_str(psz_name, MAX_DNS_NAME_UNITS) };
        self.record_call(
            DNSAPI_DLL,
            symbol,
            format!(
                "{symbol}(name={name:?}, type={w_type}, options=0x{options:x}) -> DNS_ERROR_RCODE_NAME_ERROR"
            ),
            i64::from(DNS_ERROR_RCODE_NAME_ERROR),
        );
        DNS_ERROR_RCODE_NAME_ERROR
    }

    /// `DnsQuery_A` -> strictly offline: zeroes `*pp_query_results` if non-null and returns
    /// `DNS_ERROR_RCODE_NAME_ERROR` (`9003`).
    ///
    /// # Safety
    /// Non-null `psz_name` and `pp_query_results` must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dns_query_a(
        &self,
        psz_name: *const u8,
        w_type: u16,
        options: u32,
        _p_extra: *mut c_void,
        pp_query_results: *mut *mut c_void,
        _p_reserved: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Helper validates `pp_query_results` and `psz_name`.
        unsafe { self.dns_query_common("DnsQuery_A", psz_name, w_type, options, pp_query_results) }
    }

    /// `DnsQuery_W` -> strictly offline: zeroes `*pp_query_results` if non-null and returns
    /// `DNS_ERROR_RCODE_NAME_ERROR` (`9003`).
    ///
    /// # Safety
    /// Non-null `psz_name` and `pp_query_results` must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dns_query_w(
        &self,
        psz_name: *const u16,
        w_type: u16,
        options: u32,
        _p_extra: *mut c_void,
        pp_query_results: *mut *mut c_void,
        _p_reserved: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Helper validates `pp_query_results` and `psz_name`.
        unsafe { self.dns_query_common("DnsQuery_W", psz_name, w_type, options, pp_query_results) }
    }

    /// `DnsQuery_UTF8` -> strictly offline: zeroes `*pp_query_results` if non-null and returns
    /// `DNS_ERROR_RCODE_NAME_ERROR` (`9003`).
    ///
    /// # Safety
    /// Non-null `psz_name` and `pp_query_results` must reference valid guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dns_query_utf8(
        &self,
        psz_name: *const u8,
        w_type: u16,
        options: u32,
        _p_extra: *mut c_void,
        pp_query_results: *mut *mut c_void,
        _p_reserved: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: Helper validates `pp_query_results` and `psz_name`.
        unsafe {
            self.dns_query_common("DnsQuery_UTF8", psz_name, w_type, options, pp_query_results)
        }
    }

    fn free_dns_ptr(&self, symbol: &str, ptr_val: *mut c_void, free_type: u32) -> i32 {
        let removed = if ptr_val.is_null() {
            false
        } else {
            self.table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .dns_buffers
                .remove(&(ptr_val as usize))
                .is_some()
        };
        self.record_call(
            DNSAPI_DLL,
            symbol,
            format!(
                "{symbol}(ptr=0x{:x}, free_type={free_type}, freed={removed}) -> 0",
                ptr_val as usize
            ),
            0,
        );
        0
    }

    /// `DnsRecordListFree` -> frees tracked DNS record list if present, or safe no-op.
    pub fn dns_record_list_free(&self, p_record_list: *mut c_void, free_type: u32) -> i32 {
        self.free_dns_ptr("DnsRecordListFree", p_record_list, free_type)
    }

    /// `DnsFree` -> frees tracked DNS buffer if present, or safe no-op.
    pub fn dns_free(&self, p_data: *mut c_void, free_type: u32) -> i32 {
        self.free_dns_ptr("DnsFree", p_data, free_type)
    }

    /// `DnsFlushResolverCache` -> offline no-op returning `1` (`TRUE`).
    pub fn dns_flush_resolver_cache(&self) -> i32 {
        self.record_call(
            DNSAPI_DLL,
            "DnsFlushResolverCache",
            "DnsFlushResolverCache() -> TRUE".to_owned(),
            1,
        );
        1
    }
}

trait CharUnit: Copy + PartialEq {
    const ZERO: Self;
    fn decode_lossy(units: &[Self]) -> String;
}

impl CharUnit for u8 {
    const ZERO: Self = 0;

    fn decode_lossy(units: &[Self]) -> String {
        String::from_utf8_lossy(units).into_owned()
    }
}

impl CharUnit for u16 {
    const ZERO: Self = 0;

    fn decode_lossy(units: &[Self]) -> String {
        String::from_utf16_lossy(units)
    }
}

fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_bounded_str<T: CharUnit>(ptr: *const T, max_units: usize) -> String {
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller verified `is_valid_guest_ptr(ptr)`.
        let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if u == T::ZERO {
            break;
        }
        units.push(u);
    }
    T::decode_lossy(&units)
}

unsafe fn read_optional_wstr(ptr: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    // SAFETY: `ptr` passed `is_valid_guest_ptr`.
    Some(unsafe { read_bounded_str(ptr, max_units) })
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_get_user_profile_directory_a(
    h_token: usize,
    lp_profile_dir: *mut u8,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetUserProfileDirectoryA` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_user_profile_directory_a(h_token, lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_get_user_profile_directory_w(
    h_token: usize,
    lp_profile_dir: *mut u16,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetUserProfileDirectoryW` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_user_profile_directory_w(h_token, lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_get_default_user_profile_directory_a(
    lp_profile_dir: *mut u8,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetDefaultUserProfileDirectoryA` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_default_user_profile_directory_a(lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_get_default_user_profile_directory_w(
    lp_profile_dir: *mut u16,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetDefaultUserProfileDirectoryW` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_default_user_profile_directory_w(lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_get_profiles_directory_a(
    lp_profile_dir: *mut u8,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetProfilesDirectoryA` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_profiles_directory_a(lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_get_profiles_directory_w(
    lp_profile_dir: *mut u16,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetProfilesDirectoryW` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_profiles_directory_w(lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_get_all_users_profile_directory_a(
    lp_profile_dir: *mut u8,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetAllUsersProfileDirectoryA` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_all_users_profile_directory_a(lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_get_all_users_profile_directory_w(
    lp_profile_dir: *mut u16,
    lpcch_size: *mut u32,
) -> i32 {
    // SAFETY: Caller passes Win64 `GetAllUsersProfileDirectoryW` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .get_all_users_profile_directory_w(lp_profile_dir, lpcch_size)
    }
});

win64_abi_fn!(hle_create_environment_block(
    lp_environment: *mut *mut c_void,
    h_token: usize,
    b_inherit: i32,
) -> i32 {
    // SAFETY: Caller passes Win64 `CreateEnvironmentBlock` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .create_environment_block(lp_environment, h_token, b_inherit)
    }
});

win64_abi_fn!(hle_destroy_environment_block(lp_environment: *mut c_void) -> i32 {
    default_os_ext()
        .userenv_net_ext
        .destroy_environment_block(lp_environment)
});

win64_abi_fn!(hle_net_api_buffer_allocate(
    byte_count: u32,
    buffer: *mut *mut c_void,
) -> u32 {
    // SAFETY: Caller passes Win64 `NetApiBufferAllocate` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .net_api_buffer_allocate(byte_count, buffer)
    }
});

win64_abi_fn!(hle_net_api_buffer_free(buffer: *mut c_void) -> u32 {
    default_os_ext()
        .userenv_net_ext
        .net_api_buffer_free(buffer)
});

win64_abi_fn!(hle_net_get_join_information(
    lp_server: *const u16,
    lp_name_buffer: *mut *mut u16,
    buffer_type: *mut u32,
) -> u32 {
    // SAFETY: Caller passes Win64 `NetGetJoinInformation` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .net_get_join_information(lp_server, lp_name_buffer, buffer_type)
    }
});

win64_abi_fn!(hle_net_wksta_get_info(
    servername: *const u16,
    level: u32,
    bufptr: *mut *mut u8,
) -> u32 {
    // SAFETY: Caller passes Win64 `NetWkstaGetInfo` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .net_wksta_get_info(servername, level, bufptr)
    }
});

win64_abi_fn!(hle_net_user_get_info(
    servername: *const u16,
    username: *const u16,
    level: u32,
    bufptr: *mut *mut u8,
) -> u32 {
    // SAFETY: Caller passes Win64 `NetUserGetInfo` parameters.
    unsafe {
        default_os_ext()
            .userenv_net_ext
            .net_user_get_info(servername, username, level, bufptr)
    }
});

win64_abi_fn!(hle_net_user_enum(
    servername: *const u16,
    level: u32,
    filter: u32,
    bufptr: *mut *mut u8,
    prefmaxlen: u32,
    entriesread: *mut u32,
    totalentries: *mut u32,
    resume_handle: *mut u32,
) -> u32 {
    // SAFETY: Caller passes Win64 `NetUserEnum` parameters.
    unsafe {
        default_os_ext().userenv_net_ext.net_user_enum(
            servername,
            level,
            filter,
            bufptr,
            prefmaxlen,
            entriesread,
            totalentries,
            resume_handle,
        )
    }
});

win64_abi_fn!(hle_net_user_get_local_groups(
    servername: *const u16,
    username: *const u16,
    level: u32,
    flags: u32,
    bufptr: *mut *mut u8,
    prefmaxlen: u32,
    entriesread: *mut u32,
    totalentries: *mut u32,
) -> u32 {
    // SAFETY: Caller passes Win64 `NetUserGetLocalGroups` parameters.
    unsafe {
        default_os_ext().userenv_net_ext.net_user_get_local_groups(
            servername,
            username,
            level,
            flags,
            bufptr,
            prefmaxlen,
            entriesread,
            totalentries,
        )
    }
});

win64_abi_fn!(hle_dns_query_a(
    psz_name: *const u8,
    w_type: u16,
    options: u32,
    p_extra: *mut c_void,
    pp_query_results: *mut *mut c_void,
    p_reserved: *mut *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `DnsQuery_A` parameters.
    unsafe {
        default_os_ext().userenv_net_ext.dns_query_a(
            psz_name,
            w_type,
            options,
            p_extra,
            pp_query_results,
            p_reserved,
        )
    }
});

win64_abi_fn!(hle_dns_query_w(
    psz_name: *const u16,
    w_type: u16,
    options: u32,
    p_extra: *mut c_void,
    pp_query_results: *mut *mut c_void,
    p_reserved: *mut *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `DnsQuery_W` parameters.
    unsafe {
        default_os_ext().userenv_net_ext.dns_query_w(
            psz_name,
            w_type,
            options,
            p_extra,
            pp_query_results,
            p_reserved,
        )
    }
});

win64_abi_fn!(hle_dns_query_utf8(
    psz_name: *const u8,
    w_type: u16,
    options: u32,
    p_extra: *mut c_void,
    pp_query_results: *mut *mut c_void,
    p_reserved: *mut *mut c_void,
) -> i32 {
    // SAFETY: Caller passes Win64 `DnsQuery_UTF8` parameters.
    unsafe {
        default_os_ext().userenv_net_ext.dns_query_utf8(
            psz_name,
            w_type,
            options,
            p_extra,
            pp_query_results,
            p_reserved,
        )
    }
});

win64_abi_fn!(hle_dns_record_list_free(
    p_record_list: *mut c_void,
    free_type: u32,
) -> i32 {
    default_os_ext()
        .userenv_net_ext
        .dns_record_list_free(p_record_list, free_type)
});

win64_abi_fn!(hle_dns_free(p_data: *mut c_void, free_type: u32) -> i32 {
    default_os_ext()
        .userenv_net_ext
        .dns_free(p_data, free_type)
});

win64_abi_fn!(hle_dns_flush_resolver_cache() -> i32 {
    default_os_ext()
        .userenv_net_ext
        .dns_flush_resolver_cache()
});

pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        ("userenv.dll", "GetUserProfileDirectoryA") => {
            hle_get_user_profile_directory_a as *const () as usize
        }
        ("userenv.dll", "GetUserProfileDirectoryW") => {
            hle_get_user_profile_directory_w as *const () as usize
        }
        ("userenv.dll", "GetDefaultUserProfileDirectoryA") => {
            hle_get_default_user_profile_directory_a as *const () as usize
        }
        ("userenv.dll", "GetDefaultUserProfileDirectoryW") => {
            hle_get_default_user_profile_directory_w as *const () as usize
        }
        ("userenv.dll", "GetProfilesDirectoryA") => {
            hle_get_profiles_directory_a as *const () as usize
        }
        ("userenv.dll", "GetProfilesDirectoryW") => {
            hle_get_profiles_directory_w as *const () as usize
        }
        ("userenv.dll", "GetAllUsersProfileDirectoryA") => {
            hle_get_all_users_profile_directory_a as *const () as usize
        }
        ("userenv.dll", "GetAllUsersProfileDirectoryW") => {
            hle_get_all_users_profile_directory_w as *const () as usize
        }
        ("userenv.dll", "CreateEnvironmentBlock") => {
            hle_create_environment_block as *const () as usize
        }
        ("userenv.dll", "DestroyEnvironmentBlock") => {
            hle_destroy_environment_block as *const () as usize
        }
        ("netapi32.dll", "NetApiBufferAllocate") => {
            hle_net_api_buffer_allocate as *const () as usize
        }
        ("netapi32.dll", "NetApiBufferFree") => hle_net_api_buffer_free as *const () as usize,
        ("netapi32.dll", "NetGetJoinInformation") => {
            hle_net_get_join_information as *const () as usize
        }
        ("netapi32.dll", "NetWkstaGetInfo") => hle_net_wksta_get_info as *const () as usize,
        ("netapi32.dll", "NetUserGetInfo") => hle_net_user_get_info as *const () as usize,
        ("netapi32.dll", "NetUserEnum") => hle_net_user_enum as *const () as usize,
        ("netapi32.dll", "NetUserGetLocalGroups") => {
            hle_net_user_get_local_groups as *const () as usize
        }
        ("dnsapi.dll", "DnsQuery_A") => hle_dns_query_a as *const () as usize,
        ("dnsapi.dll", "DnsQuery_W") => hle_dns_query_w as *const () as usize,
        ("dnsapi.dll", "DnsQuery_UTF8") => hle_dns_query_utf8 as *const () as usize,
        ("dnsapi.dll", "DnsRecordListFree") => hle_dns_record_list_free as *const () as usize,
        ("dnsapi.dll", "DnsFree") => hle_dns_free as *const () as usize,
        ("dnsapi.dll", "DnsFlushResolverCache") => {
            hle_dns_flush_resolver_cache as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::{classify_win64_os_symbol, lookup_win64_os_export, Win64OsExtContext};
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_loader::ImportSymbol;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::atomic::AtomicU32 as TestAtomicU32;
    use std::sync::MutexGuard;

    static USERENV_NET_ABI_TEST_LOCK: Mutex<()> = Mutex::new(());
    static HOOK_LAST_ERROR: TestAtomicU32 = TestAtomicU32::new(0);

    fn test_last_error_hook(code: u32) {
        HOOK_LAST_ERROR.store(code, Ordering::SeqCst);
    }

    struct ScopedDefaultGuard<'a> {
        _os_ext_lock: MutexGuard<'static, ()>,
        _lock: MutexGuard<'a, ()>,
    }

    impl<'a> ScopedDefaultGuard<'a> {
        fn acquire() -> Self {
            let os_ext_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
            let lock = USERENV_NET_ABI_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ext = &default_os_ext().userenv_net_ext;
            ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
            ext.attach_last_error_setter(Some(test_last_error_hook));
            Self {
                _os_ext_lock: os_ext_lock,
                _lock: lock,
            }
        }
    }

    impl Drop for ScopedDefaultGuard<'_> {
        fn drop(&mut self) {
            default_os_ext().userenv_net_ext.detach_runtime_hooks();
            HOOK_LAST_ERROR.store(ERROR_SUCCESS, Ordering::SeqCst);
        }
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn utf16_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn ansi_z(s: &str) -> Vec<u8> {
        s.as_bytes()
            .iter()
            .copied()
            .chain(std::iter::once(0))
            .collect()
    }

    unsafe fn decode_wstr_z(ptr: *const u16) -> String {
        let mut units = Vec::new();
        let mut i = 0;
        loop {
            let u = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if u == 0 {
                break;
            }
            units.push(u);
            i += 1;
        }
        String::from_utf16_lossy(&units)
    }

    unsafe fn decode_astr_z(ptr: *const u8) -> String {
        let mut bytes = Vec::new();
        let mut i = 0;
        loop {
            let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
            if b == 0 {
                break;
            }
            bytes.push(b);
            i += 1;
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[test]
    fn wksta_info_100_layout_matches_win64_sdk() {
        assert_eq!(size_of::<WKSTA_INFO_100>(), 32);
        assert_eq!(align_of::<WKSTA_INFO_100>(), 8);
        assert_eq!(offset_of!(WKSTA_INFO_100, wki100_platform_id), 0);
        assert_eq!(offset_of!(WKSTA_INFO_100, wki100_computername), 8);
        assert_eq!(offset_of!(WKSTA_INFO_100, wki100_langroup), 16);
        assert_eq!(offset_of!(WKSTA_INFO_100, wki100_ver_major), 24);
        assert_eq!(offset_of!(WKSTA_INFO_100, wki100_ver_minor), 28);
    }

    #[test]
    fn resolver_and_export_lookup_cover_userenv_netapi_dnsapi() {
        let cases: &[(&str, &[&str])] = &[
            (
                "userenv.dll",
                &[
                    "GetUserProfileDirectoryA",
                    "GetUserProfileDirectoryW",
                    "GetDefaultUserProfileDirectoryA",
                    "GetDefaultUserProfileDirectoryW",
                    "GetProfilesDirectoryA",
                    "GetProfilesDirectoryW",
                    "GetAllUsersProfileDirectoryA",
                    "GetAllUsersProfileDirectoryW",
                    "CreateEnvironmentBlock",
                    "DestroyEnvironmentBlock",
                ],
            ),
            (
                "netapi32.dll",
                &[
                    "NetApiBufferAllocate",
                    "NetApiBufferFree",
                    "NetGetJoinInformation",
                    "NetWkstaGetInfo",
                    "NetUserGetInfo",
                ],
            ),
            (
                "dnsapi.dll",
                &[
                    "DnsQuery_A",
                    "DnsQuery_W",
                    "DnsQuery_UTF8",
                    "DnsRecordListFree",
                    "DnsFree",
                    "DnsFlushResolverCache",
                ],
            ),
        ];

        for &(dll, syms) in cases {
            let stem = dll.strip_suffix(".dll").unwrap();
            for &sym in syms {
                let import_sym = ImportSymbol::ByName {
                    hint: 0,
                    name: sym.to_owned(),
                };
                assert_eq!(
                    classify_import(dll, &import_sym),
                    ImportResolution::HleImplemented,
                    "classify_import failed for {dll}!{sym}"
                );
                assert_eq!(
                    classify_win64_os_symbol(stem, sym),
                    Some(ImportResolution::HleImplemented),
                    "classify_win64_os_symbol failed for {dll}!{sym}"
                );
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "lookup_win64_os_export missing {dll}!{sym}"
                );
            }
            assert_eq!(lookup_win64_os_export(dll, "BogusMissingFn"), None);
        }
    }

    #[test]
    fn userenv_directory_queries_honor_size_and_insufficient_buffer() {
        let state = UserEnvNetState::new();

        // Check all 4 directory pairs (A and W) for size query, ERROR_INSUFFICIENT_BUFFER,
        // and exact string + NUL outputs.
        let dir_cases: Vec<(&str, &str, bool)> = vec![
            ("user_profile", SANDBOX_USER_PROFILE_DIR, true),
            ("default_user", SANDBOX_DEFAULT_USER_PROFILE_DIR, false),
            ("profiles", SANDBOX_PROFILES_DIR, false),
            ("all_users", SANDBOX_ALL_USERS_PROFILE_DIR, false),
        ];

        for (kind, expected, has_token) in dir_cases {
            let expected_cch = (expected.len() + 1) as u32;

            // 1. ANSI NULL buffer query -> returns 0, sets ERROR_INSUFFICIENT_BUFFER (122), writes required size.
            let mut size_a: u32 = 260;
            let res_null_a = unsafe {
                match kind {
                    "user_profile" => {
                        state.get_user_profile_directory_a(1, ptr::null_mut(), &mut size_a)
                    }
                    "default_user" => {
                        state.get_default_user_profile_directory_a(ptr::null_mut(), &mut size_a)
                    }
                    "profiles" => state.get_profiles_directory_a(ptr::null_mut(), &mut size_a),
                    _ => state.get_all_users_profile_directory_a(ptr::null_mut(), &mut size_a),
                }
            };
            assert_eq!(res_null_a, 0);
            assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(size_a, expected_cch);

            // 2. ANSI short buffer -> returns 0, sets ERROR_INSUFFICIENT_BUFFER (122), writes required size.
            let mut short_a = [0xAAu8; 4];
            let mut short_size_a = 4u32;
            let res_short_a = unsafe {
                match kind {
                    "user_profile" => state.get_user_profile_directory_a(
                        0,
                        short_a.as_mut_ptr(),
                        &mut short_size_a,
                    ),
                    "default_user" => state.get_default_user_profile_directory_a(
                        short_a.as_mut_ptr(),
                        &mut short_size_a,
                    ),
                    "profiles" => {
                        state.get_profiles_directory_a(short_a.as_mut_ptr(), &mut short_size_a)
                    }
                    _ => state
                        .get_all_users_profile_directory_a(short_a.as_mut_ptr(), &mut short_size_a),
                }
            };
            assert_eq!(res_short_a, 0);
            assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(short_size_a, expected_cch);

            // 3. ANSI exact buffer -> returns 1, sets ERROR_SUCCESS, writes string + NUL and size including NUL.
            let mut buf_a = vec![0xCCu8; expected_cch as usize];
            let mut cap_a = expected_cch;
            let res_ok_a = unsafe {
                match kind {
                    "user_profile" => {
                        state.get_user_profile_directory_a(0x1234, buf_a.as_mut_ptr(), &mut cap_a)
                    }
                    "default_user" => {
                        state.get_default_user_profile_directory_a(buf_a.as_mut_ptr(), &mut cap_a)
                    }
                    "profiles" => state.get_profiles_directory_a(buf_a.as_mut_ptr(), &mut cap_a),
                    _ => state.get_all_users_profile_directory_a(buf_a.as_mut_ptr(), &mut cap_a),
                }
            };
            assert_eq!(res_ok_a, 1);
            assert_eq!(state.last_error(), ERROR_SUCCESS);
            assert_eq!(cap_a, expected_cch);
            assert_eq!(buf_a.last(), Some(&0));
            assert_eq!(unsafe { decode_astr_z(buf_a.as_ptr()) }, expected);

            // 4. Wide NULL buffer query -> returns 0, ERROR_INSUFFICIENT_BUFFER, required UTF-16 units + NUL.
            let expected_w_cch = (expected.encode_utf16().count() + 1) as u32;
            let mut size_w: u32 = 0;
            let res_null_w = unsafe {
                match kind {
                    "user_profile" => {
                        state.get_user_profile_directory_w(1, ptr::null_mut(), &mut size_w)
                    }
                    "default_user" => {
                        state.get_default_user_profile_directory_w(ptr::null_mut(), &mut size_w)
                    }
                    "profiles" => state.get_profiles_directory_w(ptr::null_mut(), &mut size_w),
                    _ => state.get_all_users_profile_directory_w(ptr::null_mut(), &mut size_w),
                }
            };
            assert_eq!(res_null_w, 0);
            assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(size_w, expected_w_cch);

            // 5. Wide short buffer -> returns 0, ERROR_INSUFFICIENT_BUFFER.
            let mut short_w = [0xBEEFu16; 3];
            let mut short_size_w = 3u32;
            let res_short_w = unsafe {
                match kind {
                    "user_profile" => state.get_user_profile_directory_w(
                        0,
                        short_w.as_mut_ptr(),
                        &mut short_size_w,
                    ),
                    "default_user" => state.get_default_user_profile_directory_w(
                        short_w.as_mut_ptr(),
                        &mut short_size_w,
                    ),
                    "profiles" => {
                        state.get_profiles_directory_w(short_w.as_mut_ptr(), &mut short_size_w)
                    }
                    _ => state
                        .get_all_users_profile_directory_w(short_w.as_mut_ptr(), &mut short_size_w),
                }
            };
            assert_eq!(res_short_w, 0);
            assert_eq!(state.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(short_size_w, expected_w_cch);

            // 6. Wide exact buffer -> returns 1, ERROR_SUCCESS, exact UTF-16 output + NUL.
            let mut buf_w = vec![0xDEADu16; expected_w_cch as usize];
            let mut cap_w = expected_w_cch;
            let res_ok_w = unsafe {
                match kind {
                    "user_profile" => {
                        state.get_user_profile_directory_w(0x5678, buf_w.as_mut_ptr(), &mut cap_w)
                    }
                    "default_user" => {
                        state.get_default_user_profile_directory_w(buf_w.as_mut_ptr(), &mut cap_w)
                    }
                    "profiles" => state.get_profiles_directory_w(buf_w.as_mut_ptr(), &mut cap_w),
                    _ => state.get_all_users_profile_directory_w(buf_w.as_mut_ptr(), &mut cap_w),
                }
            };
            assert_eq!(res_ok_w, 1);
            assert_eq!(state.last_error(), ERROR_SUCCESS);
            assert_eq!(cap_w, expected_w_cch);
            assert_eq!(buf_w.last(), Some(&0));
            assert_eq!(unsafe { decode_wstr_z(buf_w.as_ptr()) }, expected);

            // 7. Invalid lpcchSize pointer fails cleanly.
            if has_token {
                assert_eq!(
                    unsafe {
                        state.get_user_profile_directory_a(0, buf_a.as_mut_ptr(), ptr::null_mut())
                    },
                    0
                );
                assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
            }
        }
    }

    #[test]
    fn create_and_destroy_environment_block_double_nul_utf16() {
        let state = UserEnvNetState::new();

        // Invalid out pointer fails cleanly.
        assert_eq!(
            unsafe { state.create_environment_block(ptr::null_mut(), 0, 1) },
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(state.tracked_env_block_count(), 0);

        // Allocate sandbox environment block even when bInherit == 1 (must not leak host env).
        let mut env_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { state.create_environment_block(&mut env_ptr, 0, 1) },
            1
        );
        assert_eq!(state.last_error(), ERROR_SUCCESS);
        assert!(!env_ptr.is_null());
        assert_eq!(state.tracked_env_block_count(), 1);

        // Walk double-NUL-terminated UTF-16 entries.
        let mut entries = Vec::new();
        let mut cursor = env_ptr.cast::<u16>();
        loop {
            // SAFETY: Block is double-NUL-terminated UTF-16 allocated by `CreateEnvironmentBlock`.
            let first = unsafe { ptr::read_unaligned(cursor) };
            if first == 0 {
                break;
            }
            let entry = unsafe { decode_wstr_z(cursor) };
            let step = entry.encode_utf16().count() + 1;
            entries.push(entry);
            cursor = unsafe { cursor.add(step) };
        }
        assert!(entries.contains(&"USERNAME=AnotherLayerUser".to_owned()));
        assert!(entries.contains(&"COMPUTERNAME=ANOTHERLAYER".to_owned()));
        assert!(entries.contains(&"USERPROFILE=C:\\Users\\AnotherLayerUser".to_owned()));
        assert!(entries.contains(&"ALLUSERSPROFILE=C:\\ProgramData".to_owned()));

        // DestroyEnvironmentBlock rejects NULL and unknown pointers.
        assert_eq!(state.destroy_environment_block(ptr::null_mut()), 0);
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(
            state.destroy_environment_block(0x1234_5678usize as *mut c_void),
            0
        );
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
        assert_eq!(state.tracked_env_block_count(), 1);

        // Valid destroy succeeds and double-destroy fails.
        assert_eq!(state.destroy_environment_block(env_ptr), 1);
        assert_eq!(state.last_error(), ERROR_SUCCESS);
        assert_eq!(state.tracked_env_block_count(), 0);
        assert_eq!(state.destroy_environment_block(env_ptr), 0);
        assert_eq!(state.last_error(), ERROR_INVALID_PARAMETER);
    }

    #[test]
    fn netapi_buffer_join_info_wksta_and_user_info_work_offline() {
        let state = UserEnvNetState::new();

        // NetApiBufferAllocate / Free
        let mut buf: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { state.net_api_buffer_allocate(64, &mut buf) },
            NERR_SUCCESS
        );
        assert!(!buf.is_null());
        assert_eq!(state.tracked_net_buffer_count(), 1);
        let slice = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), 64) };
        assert!(slice.iter().all(|&b| b == 0));

        assert_eq!(state.net_api_buffer_free(ptr::null_mut()), NERR_SUCCESS);
        assert_eq!(
            state.net_api_buffer_free(0x1234_5678usize as *mut c_void),
            ERROR_INVALID_PARAMETER
        );
        assert_eq!(state.net_api_buffer_free(buf), NERR_SUCCESS);
        assert_eq!(state.tracked_net_buffer_count(), 0);
        assert_eq!(state.net_api_buffer_free(buf), ERROR_INVALID_PARAMETER);

        // NetGetJoinInformation -> "WORKGROUP" + NetSetupWorkgroupName (2)
        let mut name_buf: *mut u16 = ptr::null_mut();
        let mut join_type = 0u32;
        assert_eq!(
            unsafe { state.net_get_join_information(ptr::null(), &mut name_buf, &mut join_type) },
            NERR_SUCCESS
        );
        assert!(!name_buf.is_null());
        assert_eq!(join_type, NET_SETUP_WORKGROUP_NAME);
        assert_eq!(unsafe { decode_wstr_z(name_buf) }, "WORKGROUP");
        assert_eq!(state.tracked_net_buffer_count(), 1);
        assert_eq!(
            state.net_api_buffer_free(name_buf.cast::<c_void>()),
            NERR_SUCCESS
        );
        assert_eq!(state.tracked_net_buffer_count(), 0);

        // NetWkstaGetInfo level 100 -> WKSTA_INFO_100, unsupported level -> ERROR_NOT_SUPPORTED (50)
        let mut wksta_buf: *mut u8 = ptr::null_mut();
        assert_eq!(
            unsafe { state.net_wksta_get_info(ptr::null(), 100, &mut wksta_buf) },
            NERR_SUCCESS
        );
        assert!(!wksta_buf.is_null());
        let info = unsafe { ptr::read_unaligned(wksta_buf.cast::<WKSTA_INFO_100>()) };
        assert_eq!(info.wki100_platform_id, PLATFORM_ID_NT);
        assert_eq!(
            unsafe { decode_wstr_z(info.wki100_computername) },
            "ANOTHERLAYER"
        );
        assert_eq!(unsafe { decode_wstr_z(info.wki100_langroup) }, "WORKGROUP");
        assert_eq!(info.wki100_ver_major, 10);
        assert_eq!(info.wki100_ver_minor, 0);
        assert_eq!(
            state.net_api_buffer_free(wksta_buf.cast::<c_void>()),
            NERR_SUCCESS
        );
        assert_eq!(state.tracked_net_buffer_count(), 0);

        assert_eq!(
            unsafe { state.net_wksta_get_info(ptr::null(), 102, &mut wksta_buf) },
            ERROR_NOT_SUPPORTED
        );
        assert!(wksta_buf.is_null());

        // NetUserGetInfo -> NERR_UserNotFound (2221)
        let user_w = utf16_z("AnotherLayerUser");
        let mut user_buf: *mut u8 = 1usize as *mut u8;
        assert_eq!(
            unsafe { state.net_user_get_info(ptr::null(), user_w.as_ptr(), 0, &mut user_buf) },
            NERR_USER_NOT_FOUND
        );
        assert!(user_buf.is_null());
    }

    #[test]
    fn dnsapi_queries_stay_strictly_offline_and_free_safely() {
        let state = UserEnvNetState::new();
        let host_a = ansi_z("example.invalid");
        let host_w = utf16_z("example.invalid");

        // With non-null ppQueryResults -> writes NULL and returns DNS_ERROR_RCODE_NAME_ERROR (9003).
        let mut res_a = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                state.dns_query_a(
                    host_a.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    &mut res_a,
                    ptr::null_mut(),
                )
            },
            DNS_ERROR_RCODE_NAME_ERROR
        );
        assert!(res_a.is_null());

        let mut res_w = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                state.dns_query_w(
                    host_w.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    &mut res_w,
                    ptr::null_mut(),
                )
            },
            DNS_ERROR_RCODE_NAME_ERROR
        );
        assert!(res_w.is_null());

        let mut res_u8 = 0xDEAD_BEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                state.dns_query_utf8(
                    host_a.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    &mut res_u8,
                    ptr::null_mut(),
                )
            },
            DNS_ERROR_RCODE_NAME_ERROR
        );
        assert!(res_u8.is_null());

        // With NULL ppQueryResults -> returns DNS_ERROR_RCODE_NAME_ERROR cleanly without faulting.
        assert_eq!(
            unsafe {
                state.dns_query_a(
                    host_a.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            DNS_ERROR_RCODE_NAME_ERROR
        );
        assert_eq!(
            unsafe {
                state.dns_query_w(
                    host_w.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            DNS_ERROR_RCODE_NAME_ERROR
        );
        assert_eq!(
            unsafe {
                state.dns_query_utf8(
                    host_a.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            DNS_ERROR_RCODE_NAME_ERROR
        );

        // DnsRecordListFree and DnsFree handle null, untracked, and tracked buffers cleanly.
        assert_eq!(state.dns_record_list_free(ptr::null_mut(), 1), 0);
        assert_eq!(state.dns_free(ptr::null_mut(), 0), 0);
        let tracked_rec = state.alloc_tracked_dns_buffer(64);
        let tracked_flat = state.alloc_tracked_dns_buffer(32);
        assert_eq!(state.tracked_dns_buffer_count(), 2);
        assert_eq!(state.dns_record_list_free(tracked_rec, 1), 0);
        assert_eq!(state.dns_free(tracked_flat, 0), 0);
        assert_eq!(state.tracked_dns_buffer_count(), 0);

        // DnsFlushResolverCache -> TRUE (1)
        assert_eq!(state.dns_flush_resolver_cache(), 1);
    }

    #[test]
    fn state_reset_clears_all_tracked_allocations_and_telemetry_records_calls() {
        let state = UserEnvNetState::new();
        let rec = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "userenv-net-test",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        state.attach_recorder(Arc::clone(&rec));

        let mut env_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { state.create_environment_block(&mut env_ptr, 0, 0) },
            1
        );
        let mut net_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { state.net_api_buffer_allocate(32, &mut net_ptr) },
            NERR_SUCCESS
        );
        let _ = state.alloc_tracked_dns_buffer(16);
        assert_eq!(state.dns_flush_resolver_cache(), 1);

        assert_eq!(state.tracked_env_block_count(), 1);
        assert_eq!(state.tracked_net_buffer_count(), 1);
        assert_eq!(state.tracked_dns_buffer_count(), 1);

        state.reset();
        assert_eq!(state.tracked_env_block_count(), 0);
        assert_eq!(state.tracked_net_buffer_count(), 0);
        assert_eq!(state.tracked_dns_buffer_count(), 0);

        let summary = rec.snapshot(16).to_summary_json();
        assert!(summary.contains(USERENV_DLL));
        assert!(summary.contains("CreateEnvironmentBlock"));
        assert!(summary.contains(NETAPI32_DLL));
        assert!(summary.contains("NetApiBufferAllocate"));
        assert!(summary.contains(DNSAPI_DLL));
        assert!(summary.contains("DnsFlushResolverCache"));
    }

    #[test]
    fn win64_abi_exports_roundtrip_via_default_os_ext() {
        let _guard = ScopedDefaultGuard::acquire();

        let get_user_prof_w: abi_fn!(fn(usize, *mut u16, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("userenv.dll", "GetUserProfileDirectoryW").unwrap() as usize,
            )
        };
        let get_def_prof_a: abi_fn!(fn(*mut u8, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("userenv.dll", "GetDefaultUserProfileDirectoryA").unwrap()
                    as usize,
            )
        };
        let get_profiles_w: abi_fn!(fn(*mut u16, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("userenv.dll", "GetProfilesDirectoryW").unwrap() as usize,
            )
        };
        let get_all_users_a: abi_fn!(fn(*mut u8, *mut u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("userenv.dll", "GetAllUsersProfileDirectoryA").unwrap()
                    as usize,
            )
        };
        let create_env: abi_fn!(fn(*mut *mut c_void, usize, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("userenv.dll", "CreateEnvironmentBlock").unwrap() as usize,
            )
        };
        let destroy_env: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("userenv.dll", "DestroyEnvironmentBlock").unwrap() as usize,
            )
        };
        let net_alloc: abi_fn!(fn(u32, *mut *mut c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("netapi32.dll", "NetApiBufferAllocate").unwrap() as usize,
            )
        };
        let net_free: abi_fn!(fn(*mut c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("netapi32.dll", "NetApiBufferFree").unwrap() as usize,
            )
        };
        let net_join: abi_fn!(fn(*const u16, *mut *mut u16, *mut u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("netapi32.dll", "NetGetJoinInformation").unwrap() as usize,
            )
        };
        let net_user: abi_fn!(fn(*const u16, *const u16, u32, *mut *mut u8) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("netapi32.dll", "NetUserGetInfo").unwrap() as usize,
            )
        };
        let dns_query_utf8: abi_fn!(
            fn(*const u8, u16, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dnsapi.dll", "DnsQuery_UTF8").unwrap() as usize,
            )
        };
        let dns_list_free: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dnsapi.dll", "DnsRecordListFree").unwrap() as usize,
            )
        };
        let dns_flush: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("dnsapi.dll", "DnsFlushResolverCache").unwrap() as usize,
            )
        };

        unsafe {
            let mut cch = 0u32;
            assert_eq!(get_user_prof_w(0, ptr::null_mut(), &mut cch), 0);
            assert_eq!(
                HOOK_LAST_ERROR.load(Ordering::SeqCst),
                ERROR_INSUFFICIENT_BUFFER
            );
            let mut prof_w = vec![0u16; cch as usize];
            assert_eq!(get_user_prof_w(0, prof_w.as_mut_ptr(), &mut cch), 1);
            assert_eq!(decode_wstr_z(prof_w.as_ptr()), SANDBOX_USER_PROFILE_DIR);

            let mut def_buf = [0u8; 64];
            let mut def_cch = 64u32;
            assert_eq!(get_def_prof_a(def_buf.as_mut_ptr(), &mut def_cch), 1);
            assert_eq!(
                decode_astr_z(def_buf.as_ptr()),
                SANDBOX_DEFAULT_USER_PROFILE_DIR
            );

            let mut profs_buf = [0u16; 64];
            let mut profs_cch = 64u32;
            assert_eq!(get_profiles_w(profs_buf.as_mut_ptr(), &mut profs_cch), 1);
            assert_eq!(decode_wstr_z(profs_buf.as_ptr()), SANDBOX_PROFILES_DIR);

            let mut all_buf = [0u8; 64];
            let mut all_cch = 64u32;
            assert_eq!(get_all_users_a(all_buf.as_mut_ptr(), &mut all_cch), 1);
            assert_eq!(
                decode_astr_z(all_buf.as_ptr()),
                SANDBOX_ALL_USERS_PROFILE_DIR
            );

            let mut env_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(create_env(&mut env_ptr, 0, 0), 1);
            assert!(!env_ptr.is_null());
            assert_eq!(destroy_env(env_ptr), 1);

            let mut net_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(net_alloc(128, &mut net_ptr), NERR_SUCCESS);
            assert_eq!(net_free(net_ptr), NERR_SUCCESS);

            let mut join_name: *mut u16 = ptr::null_mut();
            let mut join_status = 0u32;
            assert_eq!(
                net_join(ptr::null(), &mut join_name, &mut join_status),
                NERR_SUCCESS
            );
            assert_eq!(join_status, NET_SETUP_WORKGROUP_NAME);
            assert_eq!(decode_wstr_z(join_name), "WORKGROUP");
            assert_eq!(net_free(join_name.cast()), NERR_SUCCESS);

            let u_name = utf16_z("Guest");
            let mut u_out: *mut u8 = ptr::null_mut();
            assert_eq!(
                net_user(ptr::null(), u_name.as_ptr(), 0, &mut u_out),
                NERR_USER_NOT_FOUND
            );

            let host = ansi_z("offline.invalid");
            let mut q_res: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                dns_query_utf8(
                    host.as_ptr(),
                    1,
                    0,
                    ptr::null_mut(),
                    &mut q_res,
                    ptr::null_mut(),
                ),
                DNS_ERROR_RCODE_NAME_ERROR
            );
            assert!(q_res.is_null());
            assert_eq!(dns_list_free(ptr::null_mut(), 1), 0);
            assert_eq!(dns_flush(), 1);
        }

        // Also ensure Win64OsExtContext exposes `userenv_net_ext`.
        let ctx = Win64OsExtContext::new();
        assert_eq!(ctx.userenv_net_ext.tracked_net_buffer_count(), 0);
    }
}
