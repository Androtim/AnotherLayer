//! Sandboxed pure-Rust WinRT `HSTRING`, security token/SID/privilege stubs,
//! `combase` free-threaded marshaler stub, `RegQueryInfoKeyW`/`RegOpenKeyW`,
//! `OpenProcessToken`, and `opengl32` WGL null-returning stubs.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winstring/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_ACCESS_DENIED,
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA,
    ERROR_NO_MORE_ITEMS, ERROR_SUCCESS, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER,
    S_OK,
};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

thread_local! {
    static THREAD_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

/// Returns the most recent Win32 error code recorded by `api_set_ext` on the calling thread.
#[must_use]
pub fn thread_last_error() -> u32 {
    THREAD_LAST_ERROR.with(Cell::get)
}

const COMBASE_DLL: &str = "combase.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const OPENGL32_DLL: &str = "opengl32.dll";

const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_PROC_NOT_FOUND: u32 = 127;
const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;
const ERROR_NO_SUCH_LOGON_SESSION: u32 = 1312;
const ERROR_NO_SUCH_PRIVILEGE: u32 = 1313;
const ERROR_INVALID_SID: u32 = 1337;

const MAX_HSTRING_UNITS: u32 = 64 * 1024 * 1024;
const FAST_PASS_HSTRING_MAGIC: u64 = 0x414C_4853_5245_4631; // "ALHSREF1"

#[cfg(target_pointer_width = "64")]
const HSTRING_HANDLE_BASE: usize = 0x0000_4853_0000_0001;
#[cfg(target_pointer_width = "32")]
const HSTRING_HANDLE_BASE: usize = 0x4853_0001;

const TOKEN_HANDLE_BASE: usize = 0x544F_0001;
const CURRENT_PROCESS_TOKEN_PSEUDO: usize = usize::MAX - 3;
const CURRENT_THREAD_TOKEN_PSEUDO: usize = usize::MAX - 4;
const CURRENT_THREAD_EFFECTIVE_TOKEN_PSEUDO: usize = usize::MAX - 5;

const TOKEN_USER: u32 = 1;
const TOKEN_GROUPS: u32 = 2;
const TOKEN_PRIVILEGES: u32 = 3;
const TOKEN_OWNER: u32 = 4;
const TOKEN_PRIMARY_GROUP: u32 = 5;
const TOKEN_TYPE: u32 = 8;
const TOKEN_IMPERSONATION_LEVEL: u32 = 9;
const TOKEN_ELEVATION_TYPE: u32 = 18;
const TOKEN_LINKED_TOKEN: u32 = 19;
const TOKEN_ELEVATION: u32 = 20;
const TOKEN_INTEGRITY_LEVEL: u32 = 25;
const TOKEN_IS_APP_CONTAINER: u32 = 29;

const TOKEN_PRIMARY: u32 = 1;
const SECURITY_IDENTIFICATION: u32 = 1;
const TOKEN_ELEVATION_TYPE_LIMITED: u32 = 3;

const SE_GROUP_MANDATORY: u32 = 0x0000_0001;
const SE_GROUP_ENABLED_BY_DEFAULT: u32 = 0x0000_0002;
const SE_GROUP_ENABLED: u32 = 0x0000_0004;
const SE_GROUP_INTEGRITY: u32 = 0x0000_0020;
const SE_GROUP_INTEGRITY_ENABLED: u32 = 0x0000_0040;

const DOCKINFO_DOCKED: u32 = 0x0000_0002;
const HW_PROFILE_INFOA_BYTES: usize = 124;

static EMPTY_WIDE_Z: [u16; 1] = [0];

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct FastPassHstringHeader {
    magic: u64,
    source_ptr: u64,
    length: u32,
    flags: u32,
}

const _: () = assert!(std::mem::size_of::<FastPassHstringHeader>() == 24);

#[derive(Debug)]
struct HeapHstringEntry {
    ref_count: u32,
    len: u32,
    buf: Pin<Box<[u16]>>,
}

#[derive(Debug)]
struct WinrtStringPool {
    next_handle: usize,
    entries: BTreeMap<usize, HeapHstringEntry>,
}

impl Default for WinrtStringPool {
    fn default() -> Self {
        Self {
            next_handle: HSTRING_HANDLE_BASE,
            entries: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TokenEntry {
    desired_access: u32,
}

#[derive(Debug, Clone, Copy)]
struct SidAlloc {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: SID blocks are allocated on the Rust heap and accessed exclusively under `Mutex`.
unsafe impl Send for SidAlloc {}

pub(crate) fn build_sid_bytes(authority: [u8; 6], sub_authorities: &[u32]) -> Vec<u8> {
    let count = sub_authorities.len().min(15);
    let mut out = Vec::with_capacity(8 + count * 4);
    out.push(1);
    out.push(count as u8);
    out.extend_from_slice(&authority);
    for &sub in &sub_authorities[..count] {
        out.extend_from_slice(&sub.to_le_bytes());
    }
    out
}

pub(crate) fn synthetic_user_sid() -> Vec<u8> {
    build_sid_bytes(
        [0, 0, 0, 0, 0, 5],
        &[21, 0x414C_0001, 0x414C_0002, 0x414C_0003, 1001],
    )
}

pub(crate) fn synthetic_primary_group_sid() -> Vec<u8> {
    build_sid_bytes(
        [0, 0, 0, 0, 0, 5],
        &[21, 0x414C_0001, 0x414C_0002, 0x414C_0003, 513],
    )
}

pub(crate) fn synthetic_everyone_sid() -> Vec<u8> {
    build_sid_bytes([0, 0, 0, 0, 0, 1], &[0])
}

fn synthetic_users_group_sid() -> Vec<u8> {
    build_sid_bytes([0, 0, 0, 0, 0, 5], &[32, 545])
}

fn synthetic_authenticated_users_sid() -> Vec<u8> {
    build_sid_bytes([0, 0, 0, 0, 0, 5], &[11])
}

fn synthetic_medium_integrity_sid() -> Vec<u8> {
    build_sid_bytes([0, 0, 0, 0, 0, 16], &[0x2000])
}

pub(crate) unsafe fn parse_guest_sid(p_sid: *const c_void) -> Option<([u8; 6], Vec<u32>)> {
    if !is_valid_guest_ptr(p_sid) {
        return None;
    }
    let bytes = p_sid.cast::<u8>();
    // SAFETY: Caller passed a non-null guest SID header pointer of at least 8 bytes.
    let revision = unsafe { ptr::read_unaligned(bytes) };
    // SAFETY: Byte offset 1 holds `SubAuthorityCount`.
    let sub_count = unsafe { ptr::read_unaligned(bytes.add(1)) };
    if revision != 1 || sub_count > 15 {
        return None;
    }
    let mut auth = [0u8; 6];
    for (i, slot) in auth.iter_mut().enumerate() {
        // SAFETY: Byte offsets 2..8 hold `IdentifierAuthority`.
        *slot = unsafe { ptr::read_unaligned(bytes.add(2 + i)) };
    }
    let mut subs = Vec::with_capacity(usize::from(sub_count));
    for i in 0..usize::from(sub_count) {
        let mut raw = [0u8; 4];
        for (j, b) in raw.iter_mut().enumerate() {
            // SAFETY: SubAuthority[i] occupies bytes `8 + 4*i .. 12 + 4*i`.
            *b = unsafe { ptr::read_unaligned(bytes.add(8 + i * 4 + j)) };
        }
        subs.push(u32::from_le_bytes(raw));
    }
    Some((auth, subs))
}

fn sid_matches(auth: [u8; 6], subs: &[u32], expected_bytes: &[u8]) -> bool {
    if expected_bytes.len() < 8 {
        return false;
    }
    let exp_count = usize::from(expected_bytes[1]);
    if subs.len() != exp_count || expected_bytes.len() != 8 + exp_count * 4 {
        return false;
    }
    if auth != expected_bytes[2..8] {
        return false;
    }
    for (idx, &sub) in subs.iter().enumerate() {
        let off = 8 + idx * 4;
        let exp = u32::from_le_bytes([
            expected_bytes[off],
            expected_bytes[off + 1],
            expected_bytes[off + 2],
            expected_bytes[off + 3],
        ]);
        if sub != exp {
            return false;
        }
    }
    true
}

fn privilege_luid_for_name(name: &str) -> Option<u64> {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() || !lower.starts_with("se") {
        return None;
    }
    let known_low = match lower.as_str() {
        "seassignprimarytokenprivilege" => Some(3),
        "selockmemoryprivilege" => Some(4),
        "seincreasequotaprivilege" => Some(5),
        "sesecurityprivilege" => Some(8),
        "setakeownershipprivilege" => Some(9),
        "seloaddriverprivilege" => Some(10),
        "sesystemprofileprivilege" => Some(11),
        "sesystemtimeprivilege" => Some(12),
        "sebackupprivilege" => Some(17),
        "serestoreprivilege" => Some(18),
        "seshutdownprivilege" => Some(19),
        "sedebugprivilege" => Some(20),
        "sesystemenvironmentprivilege" => Some(22),
        "sechangenotifyprivilege" => Some(23),
        "semanagevolumeprivilege" => Some(28),
        "seimpersonateprivilege" => Some(29),
        "secreateglobalprivilege" => Some(30),
        "setimezoneprivilege" => Some(34),
        "secreatesymboliclinkprivilege" => Some(35),
        _ => None,
    };
    let low = known_low.unwrap_or_else(|| {
        let mut h: u32 = 0x811C_9DC5;
        for &b in lower.as_bytes() {
            h ^= u32::from(b);
            h = h.wrapping_mul(0x0100_0193);
        }
        (h & 0x0FFF_FFFF) | 0x100
    });
    Some(u64::from(low))
}

unsafe fn read_fast_pass_header(handle: *mut c_void) -> Option<FastPassHstringHeader> {
    if !is_valid_guest_ptr(handle) {
        return None;
    }
    // SAFETY: Caller passes a WinRT `HSTRING` candidate pointer; `read_unaligned` inspects
    // a 24-byte `HSTRING_HEADER` magic before accepting it as a string reference.
    let hdr = unsafe { ptr::read_unaligned(handle.cast::<FastPassHstringHeader>()) };
    if hdr.magic == FAST_PASS_HSTRING_MAGIC && hdr.flags == 1 && hdr.source_ptr >= 0x10000 {
        Some(hdr)
    } else {
        None
    }
}

/// Thread-safe state for WinRT `HSTRING` pool, sandboxed non-admin tokens/SIDs,
/// `combase` marshaling stub, and `opengl32` WGL stubs.
#[derive(Debug)]
pub struct ApiSetExtState {
    hstrings: Mutex<WinrtStringPool>,
    next_token_handle: AtomicUsize,
    tokens: Mutex<BTreeMap<usize, TokenEntry>>,
    allocated_sids: Mutex<BTreeMap<usize, SidAlloc>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    fallback_recorder: FlightRecorder,
}

impl Default for ApiSetExtState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ApiSetExtState {
    fn drop(&mut self) {
        let sids = std::mem::take(
            &mut *self
                .allocated_sids
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, alloc) in sids {
            // SAFETY: Each entry in `allocated_sids` was allocated via `alloc_zeroed(alloc.layout)`.
            unsafe {
                dealloc(alloc.ptr.as_ptr(), alloc.layout);
            }
        }
    }
}

impl ApiSetExtState {
    /// Creates an isolated sandboxed API-Set extension state instance.
    #[must_use]
    pub fn new() -> Self {
        let fallback_recorder = FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-api-set-ext",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        Self {
            hstrings: Mutex::new(WinrtStringPool::default()),
            next_token_handle: AtomicUsize::new(TOKEN_HANDLE_BASE),
            tokens: Mutex::new(BTreeMap::new()),
            allocated_sids: Mutex::new(BTreeMap::new()),
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            fallback_recorder,
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches an optional guest `SetLastError` callback (for PE64 TEB `LastError`).
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime-scoped recorder and error hooks when guest execution ends.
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

    /// Returns the most recent Win32 error set through this state instance.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Number of currently live heap-allocated `HSTRING` entries in the pool.
    #[must_use]
    pub fn active_hstring_count(&self) -> usize {
        self.hstrings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    /// Total reference count across all currently live heap-allocated `HSTRING` entries.
    #[must_use]
    pub fn total_hstring_ref_count(&self) -> u64 {
        self.hstrings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .values()
            .map(|e| u64::from(e.ref_count))
            .sum()
    }

    /// Number of currently open synthetic process token handles.
    #[must_use]
    pub fn open_token_count(&self) -> usize {
        self.tokens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of currently live SIDs allocated via `AllocateAndInitializeSid`.
    #[must_use]
    pub fn active_sid_count(&self) -> usize {
        self.allocated_sids
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Closes a synthetic token handle created by `OpenProcessToken`, returning `true` if owned.
    pub fn close_token_handle(&self, handle: u64) -> bool {
        let Ok(key) = usize::try_from(handle) else {
            return false;
        };
        let removed = self
            .tokens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
            .is_some();
        if removed {
            self.record(KERNEL32_DLL, "CloseHandle", HleCallDisposition::Handled);
        }
        removed
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        THREAD_LAST_ERROR.with(|cell| cell.set(err));
        if let Some(hook) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            hook(err);
        }
    }

    fn record(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        let guard = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(rec) = guard.as_ref() {
            rec.record_hle_call(dll, sym, disp);
        } else {
            self.fallback_recorder.record_hle_call(dll, sym, disp);
        }
    }

    fn token_access(&self, token_handle: *mut c_void) -> Option<u32> {
        let raw = token_handle as usize;
        if matches!(
            raw,
            CURRENT_PROCESS_TOKEN_PSEUDO
                | CURRENT_THREAD_TOKEN_PSEUDO
                | CURRENT_THREAD_EFFECTIVE_TOKEN_PSEUDO
        ) {
            return Some(0x0008 | 0x0020);
        }
        self.tokens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&raw)
            .map(|entry| entry.desired_access)
    }

    fn alloc_heap_hstring(&self, units: &[u16]) -> Result<*mut c_void, i32> {
        let len_u32 = u32::try_from(units.len()).map_err(|_| E_OUTOFMEMORY)?;
        let mut buf_vec = Vec::with_capacity(units.len() + 1);
        buf_vec.extend_from_slice(units);
        buf_vec.push(0);
        let pinned = Pin::new(buf_vec.into_boxed_slice());

        let mut pool = self
            .hstrings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let handle = pool.next_handle;
        pool.next_handle = pool.next_handle.wrapping_add(1).max(HSTRING_HANDLE_BASE);
        pool.entries.insert(
            handle,
            HeapHstringEntry {
                ref_count: 1,
                len: len_u32,
                buf: pinned,
            },
        );
        Ok(handle as *mut c_void)
    }

    /// `WindowsCreateString`.
    ///
    /// # Safety
    /// If `length > 0`, `source_string` must point to `length` readable `u16` units.
    /// `string` must be a writable guest `HSTRING*`.
    pub unsafe fn windows_create_string(
        &self,
        source_string: *const u16,
        length: u32,
        string: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(string) {
            return E_POINTER;
        }
        // SAFETY: Validated non-null writable output pointer.
        unsafe { *string = ptr::null_mut() };
        if length == 0 {
            self.record(
                COMBASE_DLL,
                "WindowsCreateString",
                HleCallDisposition::Handled,
            );
            return S_OK;
        }
        if !is_valid_guest_ptr(source_string) {
            return E_POINTER;
        }
        if length > MAX_HSTRING_UNITS {
            return E_OUTOFMEMORY;
        }
        // SAFETY: Caller guarantees `length` readable UTF-16LE code units at `source_string`.
        let units = unsafe { std::slice::from_raw_parts(source_string, length as usize) };
        match self.alloc_heap_hstring(units) {
            Ok(h) => {
                // SAFETY: Validated writable `string` pointer above.
                unsafe { *string = h };
                self.record(
                    COMBASE_DLL,
                    "WindowsCreateString",
                    HleCallDisposition::Handled,
                );
                S_OK
            }
            Err(hr) => hr,
        }
    }

    /// `WindowsCreateStringReference`.
    ///
    /// # Safety
    /// `source_string` must point to `length + 1` readable `u16` units ending in `0`,
    /// `hstring_header` must point to 24 writable bytes, and `string` must be writable.
    pub unsafe fn windows_create_string_reference(
        &self,
        source_string: *const u16,
        length: u32,
        hstring_header: *mut c_void,
        string: *mut *mut c_void,
    ) -> i32 {
        if is_valid_guest_ptr(string) {
            // SAFETY: Validated writable output pointer.
            unsafe { *string = ptr::null_mut() };
        }
        if !is_valid_guest_ptr(string)
            || !is_valid_guest_ptr(hstring_header)
            || !is_valid_guest_ptr(source_string)
        {
            return E_POINTER;
        }
        if length > MAX_HSTRING_UNITS {
            return E_INVALIDARG;
        }
        // SAFETY: WinRT requires `source_string[length] == 0`.
        let terminator = unsafe { ptr::read_unaligned(source_string.add(length as usize)) };
        if terminator != 0 {
            return E_INVALIDARG;
        }
        if length == 0 {
            // SAFETY: Zero out the 24-byte caller `HSTRING_HEADER` so no stale state remains.
            unsafe { ptr::write_bytes(hstring_header.cast::<u8>(), 0, 24) };
            self.record(
                COMBASE_DLL,
                "WindowsCreateStringReference",
                HleCallDisposition::Handled,
            );
            return S_OK;
        }
        let hdr = FastPassHstringHeader {
            magic: FAST_PASS_HSTRING_MAGIC,
            source_ptr: source_string as usize as u64,
            length,
            flags: 1,
        };
        // SAFETY: Caller supplies a 24-byte `HSTRING_HEADER` slot.
        unsafe { ptr::write_unaligned(hstring_header.cast::<FastPassHstringHeader>(), hdr) };
        // SAFETY: Validated writable `string` pointer above.
        unsafe { *string = hstring_header };
        self.record(
            COMBASE_DLL,
            "WindowsCreateStringReference",
            HleCallDisposition::Handled,
        );
        S_OK
    }

    /// `WindowsDeleteString`.
    ///
    /// # Safety
    /// `string` must be null, a pool-created `HSTRING`, or a fast-pass `HSTRING_HEADER`.
    pub unsafe fn windows_delete_string(&self, string: *mut c_void) -> i32 {
        if string.is_null() {
            self.record(
                COMBASE_DLL,
                "WindowsDeleteString",
                HleCallDisposition::Handled,
            );
            return S_OK;
        }
        let key = string as usize;
        {
            let mut pool = self
                .hstrings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = pool.entries.get_mut(&key) {
                if entry.ref_count > 1 {
                    entry.ref_count -= 1;
                } else {
                    pool.entries.remove(&key);
                }
                self.record(
                    COMBASE_DLL,
                    "WindowsDeleteString",
                    HleCallDisposition::Handled,
                );
                return S_OK;
            }
        }
        // Fast-pass string reference deletion is a documented no-op.
        // SAFETY: Helper validates pointer range and magic header before trusting.
        let _ = unsafe { read_fast_pass_header(string) };
        self.record(
            COMBASE_DLL,
            "WindowsDeleteString",
            HleCallDisposition::Handled,
        );
        S_OK
    }

    /// `WindowsDuplicateString`.
    ///
    /// # Safety
    /// `new_string` must be a writable guest `HSTRING*`. If `string` is a fast-pass
    /// reference, its `source_ptr` must still point to `length` readable `u16` units.
    pub unsafe fn windows_duplicate_string(
        &self,
        string: *mut c_void,
        new_string: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(new_string) {
            return E_POINTER;
        }
        // SAFETY: Validated writable output pointer.
        unsafe { *new_string = ptr::null_mut() };
        if string.is_null() {
            self.record(
                COMBASE_DLL,
                "WindowsDuplicateString",
                HleCallDisposition::Handled,
            );
            return S_OK;
        }
        let key = string as usize;
        {
            let mut pool = self
                .hstrings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = pool.entries.get_mut(&key) {
                let Some(next_rc) = entry.ref_count.checked_add(1) else {
                    return E_OUTOFMEMORY;
                };
                entry.ref_count = next_rc;
                // SAFETY: Validated writable output pointer above.
                unsafe { *new_string = string };
                self.record(
                    COMBASE_DLL,
                    "WindowsDuplicateString",
                    HleCallDisposition::Handled,
                );
                return S_OK;
            }
        }
        // SAFETY: Helper checks range and magic before reading fast-pass header.
        if let Some(hdr) = unsafe { read_fast_pass_header(string) } {
            if hdr.length > MAX_HSTRING_UNITS {
                return E_OUTOFMEMORY;
            }
            let src = (hdr.source_ptr as usize) as *const u16;
            // SAFETY: Valid fast-pass header holds a caller-backed string of `hdr.length` units.
            let units = unsafe { std::slice::from_raw_parts(src, hdr.length as usize) };
            return match self.alloc_heap_hstring(units) {
                Ok(h) => {
                    // SAFETY: Validated writable output pointer above.
                    unsafe { *new_string = h };
                    self.record(
                        COMBASE_DLL,
                        "WindowsDuplicateString",
                        HleCallDisposition::Handled,
                    );
                    S_OK
                }
                Err(hr) => hr,
            };
        }
        E_INVALIDARG
    }

    /// `WindowsGetStringRawBuffer`.
    ///
    /// # Safety
    /// If non-null, `length` must point to a writable `u32`.
    pub unsafe fn windows_get_string_raw_buffer(
        &self,
        string: *mut c_void,
        length: *mut u32,
    ) -> *const u16 {
        let mut out_len = 0u32;
        let mut out_ptr = EMPTY_WIDE_Z.as_ptr();
        if !string.is_null() {
            let key = string as usize;
            let found_heap = {
                let pool = self
                    .hstrings
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pool.entries.get(&key).map(|e| (e.len, e.buf.as_ptr()))
            };
            if let Some((len, ptr)) = found_heap {
                out_len = len;
                out_ptr = ptr;
            } else {
                // SAFETY: Helper checks range and magic before trusting fast-pass header.
                if let Some(hdr) = unsafe { read_fast_pass_header(string) } {
                    out_len = hdr.length;
                    out_ptr = (hdr.source_ptr as usize) as *const u16;
                }
            }
        }
        if is_valid_guest_ptr(length) {
            // SAFETY: `length` is a valid non-null writable `u32` pointer.
            unsafe { ptr::write_unaligned(length, out_len) };
        }
        self.record(
            COMBASE_DLL,
            "WindowsGetStringRawBuffer",
            HleCallDisposition::Handled,
        );
        out_ptr
    }

    /// `WindowsGetStringLen`.
    ///
    /// # Safety
    /// `string` must be null, a pool-created `HSTRING`, or a fast-pass `HSTRING_HEADER`.
    pub unsafe fn windows_get_string_len(&self, string: *mut c_void) -> u32 {
        let len = if string.is_null() {
            0
        } else {
            let key = string as usize;
            let heap_len = self
                .hstrings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entries
                .get(&key)
                .map(|e| e.len);
            if let Some(l) = heap_len {
                l
            } else {
                // SAFETY: Helper validates pointer range and magic.
                unsafe { read_fast_pass_header(string) }.map_or(0, |h| h.length)
            }
        };
        self.record(
            COMBASE_DLL,
            "WindowsGetStringLen",
            HleCallDisposition::Handled,
        );
        len
    }

    /// `CoCreateFreeThreadedMarshaler`.
    ///
    /// # Safety
    /// `ppunk_marshal` must be a writable guest pointer.
    pub unsafe fn co_create_free_threaded_marshaler(
        &self,
        _punk_outer: *mut c_void,
        ppunk_marshal: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(ppunk_marshal) {
            return E_POINTER;
        }
        // SAFETY: Validated writable output pointer.
        unsafe { *ppunk_marshal = ptr::null_mut() };
        self.record(
            COMBASE_DLL,
            "CoCreateFreeThreadedMarshaler",
            HleCallDisposition::Stubbed,
        );
        E_NOINTERFACE
    }

    /// Allocates a synthetic token handle tracked alongside `OpenProcessToken` handles.
    pub(crate) fn alloc_synthetic_token(&self, desired_access: u32) -> *mut c_void {
        let handle = self
            .next_token_handle
            .fetch_add(1, Ordering::Relaxed)
            .max(TOKEN_HANDLE_BASE);
        self.tokens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, TokenEntry { desired_access });
        handle as *mut c_void
    }

    /// `OpenProcessToken`.
    ///
    /// # Safety
    /// `token_handle` must point to a writable `HANDLE` slot.
    pub unsafe fn open_process_token(
        &self,
        process_handle: *mut c_void,
        desired_access: u32,
        token_handle: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(token_handle) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable output pointer.
        unsafe { *token_handle = ptr::null_mut() };
        if process_handle.is_null() {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if desired_access == 0 {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        let handle = self
            .next_token_handle
            .fetch_add(1, Ordering::Relaxed)
            .max(TOKEN_HANDLE_BASE);
        self.tokens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, TokenEntry { desired_access });
        // SAFETY: Validated writable output pointer above.
        unsafe { *token_handle = handle as *mut c_void };
        self.set_last_error(ERROR_SUCCESS);
        self.record(
            KERNEL32_DLL,
            "OpenProcessToken",
            HleCallDisposition::Handled,
        );
        1
    }

    /// `GetTokenInformation` returning sandboxed non-admin standard user information.
    ///
    /// # Safety
    /// `return_length` must be writable, and if `token_information_length > 0`,
    /// `token_information` must be writable for at least `token_information_length` bytes.
    pub unsafe fn get_token_information(
        &self,
        token_handle: *mut c_void,
        info_class: u32,
        token_information: *mut c_void,
        token_information_length: u32,
        return_length: *mut u32,
    ) -> i32 {
        let Some(access) = self.token_access(token_handle) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        if (access & 0x9200_0008) == 0 {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        if !is_valid_guest_ptr(return_length) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if info_class == TOKEN_LINKED_TOKEN {
            // Standard non-admin sandboxed user has no linked elevated token.
            // SAFETY: Validated writable `return_length`.
            unsafe { ptr::write_unaligned(return_length, 0) };
            self.set_last_error(ERROR_NO_SUCH_LOGON_SESSION);
            return 0;
        }

        let needed: u32 = match info_class {
            TOKEN_USER => 16 + 28,
            TOKEN_GROUPS => 40 + 12 + 16,
            TOKEN_PRIVILEGES => 4,
            TOKEN_OWNER | TOKEN_PRIMARY_GROUP => 8 + 28,
            TOKEN_TYPE
            | TOKEN_IMPERSONATION_LEVEL
            | TOKEN_ELEVATION_TYPE
            | TOKEN_ELEVATION
            | TOKEN_IS_APP_CONTAINER => 4,
            TOKEN_INTEGRITY_LEVEL => 16 + 12,
            _ => {
                // SAFETY: Validated writable `return_length`.
                unsafe { ptr::write_unaligned(return_length, 0) };
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
        };

        // SAFETY: Validated writable `return_length`.
        unsafe { ptr::write_unaligned(return_length, needed) };
        if token_information.is_null() || token_information_length < needed {
            self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        if !is_valid_guest_ptr(token_information) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let base = token_information as usize;
        let out = token_information.cast::<u8>();
        // SAFETY: `token_information` is non-null and at least `needed` bytes long.
        unsafe { ptr::write_bytes(out, 0, needed as usize) };

        match info_class {
            TOKEN_USER => {
                let sid = synthetic_user_sid();
                // SAFETY: `needed == 44` covers 16-byte `SID_AND_ATTRIBUTES` + 28-byte SID.
                unsafe {
                    ptr::write_unaligned(out.cast::<u64>(), (base + 16) as u64);
                    ptr::copy_nonoverlapping(sid.as_ptr(), out.add(16), sid.len());
                }
            }
            TOKEN_GROUPS => {
                let everyone = synthetic_everyone_sid();
                let users = synthetic_users_group_sid();
                let attrs = SE_GROUP_MANDATORY | SE_GROUP_ENABLED_BY_DEFAULT | SE_GROUP_ENABLED;
                // SAFETY: `needed == 68` covers header (40) + `Everyone` (12) + `Users` (16).
                unsafe {
                    ptr::write_unaligned(out.cast::<u32>(), 2u32);
                    ptr::write_unaligned(out.add(8).cast::<u64>(), (base + 40) as u64);
                    ptr::write_unaligned(out.add(16).cast::<u32>(), attrs);
                    ptr::write_unaligned(out.add(24).cast::<u64>(), (base + 52) as u64);
                    ptr::write_unaligned(out.add(32).cast::<u32>(), attrs);
                    ptr::copy_nonoverlapping(everyone.as_ptr(), out.add(40), everyone.len());
                    ptr::copy_nonoverlapping(users.as_ptr(), out.add(52), users.len());
                }
            }
            TOKEN_PRIVILEGES => {
                // PrivilegeCount = 0 (already zeroed).
            }
            TOKEN_OWNER => {
                let sid = synthetic_user_sid();
                // SAFETY: `needed == 36` covers 8-byte `PSID` + 28-byte SID.
                unsafe {
                    ptr::write_unaligned(out.cast::<u64>(), (base + 8) as u64);
                    ptr::copy_nonoverlapping(sid.as_ptr(), out.add(8), sid.len());
                }
            }
            TOKEN_PRIMARY_GROUP => {
                let sid = synthetic_primary_group_sid();
                // SAFETY: `needed == 36` covers 8-byte `PSID` + 28-byte SID.
                unsafe {
                    ptr::write_unaligned(out.cast::<u64>(), (base + 8) as u64);
                    ptr::copy_nonoverlapping(sid.as_ptr(), out.add(8), sid.len());
                }
            }
            TOKEN_TYPE => {
                // SAFETY: `needed == 4`.
                unsafe { ptr::write_unaligned(out.cast::<u32>(), TOKEN_PRIMARY) };
            }
            TOKEN_IMPERSONATION_LEVEL => {
                // SAFETY: `needed == 4`.
                unsafe { ptr::write_unaligned(out.cast::<u32>(), SECURITY_IDENTIFICATION) };
            }
            TOKEN_ELEVATION_TYPE => {
                // SAFETY: `needed == 4`.
                unsafe { ptr::write_unaligned(out.cast::<u32>(), TOKEN_ELEVATION_TYPE_LIMITED) };
            }
            TOKEN_ELEVATION | TOKEN_IS_APP_CONTAINER => {
                // `TokenIsElevated = 0` and `TokenIsAppContainer = 0` (already zeroed).
            }
            TOKEN_INTEGRITY_LEVEL => {
                let sid = synthetic_medium_integrity_sid();
                let attrs = SE_GROUP_INTEGRITY | SE_GROUP_INTEGRITY_ENABLED;
                // SAFETY: `needed == 28` covers 16-byte `SID_AND_ATTRIBUTES` + 12-byte SID.
                unsafe {
                    ptr::write_unaligned(out.cast::<u64>(), (base + 16) as u64);
                    ptr::write_unaligned(out.add(8).cast::<u32>(), attrs);
                    ptr::copy_nonoverlapping(sid.as_ptr(), out.add(16), sid.len());
                }
            }
            _ => unreachable!(),
        }

        self.set_last_error(ERROR_SUCCESS);
        self.record(
            ADVAPI32_DLL,
            "GetTokenInformation",
            HleCallDisposition::Handled,
        );
        1
    }

    /// `AdjustTokenPrivileges` refusing elevated privilege grants in the non-admin sandbox.
    ///
    /// # Safety
    /// Pointers, when non-null, must match Windows SDK `AdjustTokenPrivileges` contracts.
    pub unsafe fn adjust_token_privileges(
        &self,
        token_handle: *mut c_void,
        disable_all_privileges: i32,
        new_state: *const c_void,
        buffer_length: u32,
        previous_state: *mut c_void,
        return_length: *mut u32,
    ) -> i32 {
        let Some(access) = self.token_access(token_handle) else {
            self.set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        if (access & 0x5200_0020) == 0 {
            self.set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
        if !previous_state.is_null() {
            if !is_valid_guest_ptr(previous_state) {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if is_valid_guest_ptr(return_length) {
                // SAFETY: Validated writable `return_length`.
                unsafe { ptr::write_unaligned(return_length, 4u32) };
            }
            if buffer_length < 4 {
                self.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: `previous_state` has at least 4 writable bytes.
            unsafe { ptr::write_unaligned(previous_state.cast::<u32>(), 0u32) };
        } else if is_valid_guest_ptr(return_length) {
            // SAFETY: Validated writable `return_length`.
            unsafe { ptr::write_unaligned(return_length, 4u32) };
        }

        if disable_all_privileges != 0 {
            self.set_last_error(ERROR_SUCCESS);
            self.record(
                ADVAPI32_DLL,
                "AdjustTokenPrivileges",
                HleCallDisposition::Stubbed,
            );
            return 1;
        }

        if !is_valid_guest_ptr(new_state) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `new_state` points to `TOKEN_PRIVILEGES` whose first `u32` is `PrivilegeCount`.
        let count = unsafe { ptr::read_unaligned(new_state.cast::<u32>()) };
        self.set_last_error(if count == 0 {
            ERROR_SUCCESS
        } else {
            ERROR_NOT_ALL_ASSIGNED
        });
        self.record(
            ADVAPI32_DLL,
            "AdjustTokenPrivileges",
            HleCallDisposition::Stubbed,
        );
        1
    }

    /// `GetSidSubAuthorityCount`.
    ///
    /// # Safety
    /// `p_sid` must point to a valid Windows `SID` buffer.
    pub unsafe fn get_sid_sub_authority_count(&self, p_sid: *mut c_void) -> *mut u8 {
        if !is_valid_guest_ptr(p_sid) {
            self.set_last_error(ERROR_INVALID_SID);
            return ptr::null_mut();
        }
        let bytes = p_sid.cast::<u8>();
        // SAFETY: `SID` header begins with `Revision` (`u8`) and `SubAuthorityCount` (`u8`).
        let rev = unsafe { ptr::read_unaligned(bytes) };
        // SAFETY: Byte offset 1 holds `SubAuthorityCount`.
        let count = unsafe { ptr::read_unaligned(bytes.add(1)) };
        if rev != 1 || count > 15 {
            self.set_last_error(ERROR_INVALID_SID);
            return ptr::null_mut();
        }
        self.record(
            ADVAPI32_DLL,
            "GetSidSubAuthorityCount",
            HleCallDisposition::Handled,
        );
        // SAFETY: Byte offset 1 is `SID.SubAuthorityCount` within the caller's SID.
        unsafe { bytes.add(1) }
    }

    /// `GetSidSubAuthority`.
    ///
    /// # Safety
    /// `p_sid` must point to a valid Windows `SID` buffer with more than `n_sub_authority` entries.
    pub unsafe fn get_sid_sub_authority(
        &self,
        p_sid: *mut c_void,
        n_sub_authority: u32,
    ) -> *mut u32 {
        if !is_valid_guest_ptr(p_sid) {
            self.set_last_error(ERROR_INVALID_SID);
            return ptr::null_mut();
        }
        let bytes = p_sid.cast::<u8>();
        // SAFETY: `SID` header starts with `Revision` and `SubAuthorityCount`.
        let rev = unsafe { ptr::read_unaligned(bytes) };
        // SAFETY: Byte offset 1 holds `SubAuthorityCount`.
        let count = unsafe { ptr::read_unaligned(bytes.add(1)) };
        if rev != 1 || count > 15 || n_sub_authority >= u32::from(count) {
            self.set_last_error(ERROR_INVALID_SID);
            return ptr::null_mut();
        }
        self.record(
            ADVAPI32_DLL,
            "GetSidSubAuthority",
            HleCallDisposition::Handled,
        );
        // SAFETY: `SubAuthority[n]` starts at byte offset `8 + 4 * n`.
        unsafe { bytes.add(8 + (n_sub_authority as usize) * 4).cast::<u32>() }
    }

    /// `AllocateAndInitializeSid`.
    ///
    /// # Safety
    /// `p_identifier_authority` must point to 6 readable bytes and `p_sid` must be writable.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn allocate_and_initialize_sid(
        &self,
        p_identifier_authority: *const [u8; 6],
        n_sub_authority_count: u8,
        subs: [u32; 8],
        p_sid: *mut *mut c_void,
    ) -> i32 {
        if is_valid_guest_ptr(p_sid) {
            // SAFETY: Validated writable output pointer.
            unsafe { *p_sid = ptr::null_mut() };
        }
        if !is_valid_guest_ptr(p_sid)
            || !is_valid_guest_ptr(p_identifier_authority)
            || n_sub_authority_count > 8
        {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated readable 6-byte `SID_IDENTIFIER_AUTHORITY`.
        let auth = unsafe { ptr::read_unaligned(p_identifier_authority) };
        let count = usize::from(n_sub_authority_count);
        let bytes = build_sid_bytes(auth, &subs[..count]);
        let Ok(layout) = Layout::from_size_align(bytes.len().max(8), 8) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: `layout` has non-zero size and alignment 8.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(non_null) = NonNull::new(raw) else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: `raw` is writable for `bytes.len()` bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len()) };
        self.allocated_sids
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                raw as usize,
                SidAlloc {
                    ptr: non_null,
                    layout,
                },
            );
        // SAFETY: Validated writable `p_sid` above.
        unsafe { *p_sid = raw.cast::<c_void>() };
        self.set_last_error(ERROR_SUCCESS);
        self.record(
            ADVAPI32_DLL,
            "AllocateAndInitializeSid",
            HleCallDisposition::Handled,
        );
        1
    }

    /// `FreeSid`. Returns `NULL` on success or `p_sid` if not owned.
    ///
    /// # Safety
    /// `p_sid` must be null or previously returned by `AllocateAndInitializeSid`.
    pub unsafe fn free_sid(&self, p_sid: *mut c_void) -> *mut c_void {
        if p_sid.is_null() {
            self.record(ADVAPI32_DLL, "FreeSid", HleCallDisposition::Handled);
            return ptr::null_mut();
        }
        let removed = self
            .allocated_sids
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(p_sid as usize));
        self.record(ADVAPI32_DLL, "FreeSid", HleCallDisposition::Handled);
        if let Some(entry) = removed {
            // SAFETY: Allocated with `alloc_zeroed(entry.layout)` in `allocate_and_initialize_sid`.
            unsafe { dealloc(entry.ptr.as_ptr(), entry.layout) };
            ptr::null_mut()
        } else {
            p_sid
        }
    }

    /// `CheckTokenMembership` reporting a non-admin standard user.
    ///
    /// # Safety
    /// `sid_to_check` must point to a valid `SID` and `is_member` must be writable.
    pub unsafe fn check_token_membership(
        &self,
        token_handle: *mut c_void,
        sid_to_check: *mut c_void,
        is_member: *mut i32,
    ) -> i32 {
        if !is_valid_guest_ptr(is_member) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated writable `is_member`.
        unsafe { ptr::write_unaligned(is_member, 0) };
        if !token_handle.is_null() {
            let Some(access) = self.token_access(token_handle) else {
                self.set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            };
            if (access & 0x9200_0008) == 0 {
                self.set_last_error(ERROR_ACCESS_DENIED);
                return 0;
            }
        }
        // SAFETY: `parse_guest_sid` validates pointer bounds, revision, and subauthority count.
        let Some((auth, subs)) = (unsafe { parse_guest_sid(sid_to_check) }) else {
            self.set_last_error(ERROR_INVALID_SID);
            return 0;
        };
        let member = [
            synthetic_user_sid(),
            synthetic_primary_group_sid(),
            synthetic_everyone_sid(),
            synthetic_users_group_sid(),
            synthetic_authenticated_users_sid(),
        ]
        .iter()
        .any(|expected| sid_matches(auth, &subs, expected));

        // SAFETY: Validated writable `is_member` above.
        unsafe { ptr::write_unaligned(is_member, i32::from(member)) };
        self.set_last_error(ERROR_SUCCESS);
        self.record(
            ADVAPI32_DLL,
            "CheckTokenMembership",
            HleCallDisposition::Handled,
        );
        1
    }

    unsafe fn lookup_privilege_value_common(
        &self,
        sys_name: Option<String>,
        sys_name_nonnull: bool,
        name: Option<String>,
        lp_luid: *mut u64,
        symbol: &str,
    ) -> i32 {
        if !is_valid_guest_ptr(lp_luid) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if sys_name_nonnull {
            let Some(sys_name) = sys_name else {
                self.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            let trimmed = sys_name.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("localhost") {
                self.set_last_error(ERROR_ACCESS_DENIED);
                return 0;
            }
        }
        let Some(name) = name else {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let Some(luid) = privilege_luid_for_name(&name) else {
            self.set_last_error(ERROR_NO_SUCH_PRIVILEGE);
            return 0;
        };
        // SAFETY: Validated writable `lp_luid` above.
        unsafe { ptr::write_unaligned(lp_luid, luid) };
        self.set_last_error(ERROR_SUCCESS);
        self.record(ADVAPI32_DLL, symbol, HleCallDisposition::Handled);
        1
    }

    /// `LookupPrivilegeValueW`.
    ///
    /// # Safety
    /// `lp_name` must be a readable NUL-terminated UTF-16 string and `lp_luid` must be writable.
    pub unsafe fn lookup_privilege_value_w(
        &self,
        lp_system_name: *const u16,
        lp_name: *const u16,
        lp_luid: *mut u64,
    ) -> i32 {
        let sys_name = if lp_system_name.is_null() {
            None
        } else {
            unsafe { read_wstr_bounded(lp_system_name, 256) }
        };
        let name = unsafe { read_wstr_bounded(lp_name, 256) };
        unsafe {
            self.lookup_privilege_value_common(
                sys_name,
                !lp_system_name.is_null(),
                name,
                lp_luid,
                "LookupPrivilegeValueW",
            )
        }
    }

    /// `LookupPrivilegeValueA`.
    ///
    /// # Safety
    /// `lp_name` must be a readable NUL-terminated ANSI string and `lp_luid` must be writable.
    pub unsafe fn lookup_privilege_value_a(
        &self,
        lp_system_name: *const u8,
        lp_name: *const u8,
        lp_luid: *mut u64,
    ) -> i32 {
        let sys_name = if lp_system_name.is_null() {
            None
        } else {
            unsafe { read_cstr_bounded(lp_system_name, 256) }
        };
        let name = unsafe { read_cstr_bounded(lp_name, 256) };
        unsafe {
            self.lookup_privilege_value_common(
                sys_name,
                !lp_system_name.is_null(),
                name,
                lp_luid,
                "LookupPrivilegeValueA",
            )
        }
    }

    /// `RegQueryInfoKeyW` against the sandboxed `Advapi32State`.
    ///
    /// # Safety
    /// Non-null output pointers must reference writable guest memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reg_query_info_key_w(
        &self,
        h_key: usize,
        lp_class: *mut u16,
        lpcch_class: *mut u32,
        lp_reserved: *mut u32,
        lpc_sub_keys: *mut u32,
        lpcb_max_sub_key_len: *mut u32,
        lpcb_max_class_len: *mut u32,
        lpc_values: *mut u32,
        lpcb_max_value_name_len: *mut u32,
        lpcb_max_value_len: *mut u32,
        lpcb_security_descriptor: *mut u32,
        lpft_last_write_time: *mut u64,
    ) -> i32 {
        if !lp_reserved.is_null() || (!lp_class.is_null() && lpcch_class.is_null()) {
            return ERROR_INVALID_PARAMETER as i32;
        }
        let non_null_ptrs_valid = (lp_class.is_null() || is_valid_guest_ptr(lp_class))
            && (lpcch_class.is_null() || is_valid_guest_ptr(lpcch_class))
            && (lpc_sub_keys.is_null() || is_valid_guest_ptr(lpc_sub_keys))
            && (lpcb_max_sub_key_len.is_null() || is_valid_guest_ptr(lpcb_max_sub_key_len))
            && (lpcb_max_class_len.is_null() || is_valid_guest_ptr(lpcb_max_class_len))
            && (lpc_values.is_null() || is_valid_guest_ptr(lpc_values))
            && (lpcb_max_value_name_len.is_null() || is_valid_guest_ptr(lpcb_max_value_name_len))
            && (lpcb_max_value_len.is_null() || is_valid_guest_ptr(lpcb_max_value_len))
            && (lpcb_security_descriptor.is_null() || is_valid_guest_ptr(lpcb_security_descriptor))
            && (lpft_last_write_time.is_null() || is_valid_guest_ptr(lpft_last_write_time));
        if !non_null_ptrs_valid {
            return ERROR_INVALID_PARAMETER as i32;
        }

        let advapi = &default_os_ext().advapi32;
        let mut subkey_count = 0u32;
        let mut max_subkey_len = 0u32;
        loop {
            match advapi.reg_enum_key(h_key, subkey_count, None) {
                Ok(name) => {
                    let units = u32::try_from(name.encode_utf16().count()).unwrap_or(u32::MAX);
                    max_subkey_len = max_subkey_len.max(units);
                    subkey_count = subkey_count.saturating_add(1);
                }
                Err(ERROR_NO_MORE_ITEMS) => break,
                Err(err) => return err as i32,
            }
        }

        let mut value_count = 0u32;
        let mut max_value_name_len = 0u32;
        let mut max_value_len = 0u32;
        loop {
            match advapi.reg_enum_value(h_key, value_count, None) {
                Ok(entry) => {
                    let name_units =
                        u32::try_from(entry.name.encode_utf16().count()).unwrap_or(u32::MAX);
                    let data_bytes = u32::try_from(entry.data.len()).unwrap_or(u32::MAX);
                    max_value_name_len = max_value_name_len.max(name_units);
                    max_value_len = max_value_len.max(data_bytes);
                    value_count = value_count.saturating_add(1);
                }
                Err(ERROR_NO_MORE_ITEMS) => break,
                Err(err) => return err as i32,
            }
        }

        if !lp_class.is_null() {
            // SAFETY: Validated `lpcch_class` is non-null and valid when `lp_class` is non-null.
            let cap = unsafe { ptr::read_unaligned(lpcch_class) };
            if cap == 0 {
                // SAFETY: Validated `lpcch_class` writable above.
                unsafe { ptr::write_unaligned(lpcch_class, 0) };
                return ERROR_MORE_DATA as i32;
            }
            // SAFETY: `cap >= 1` guarantees space for the trailing NUL of the empty class string.
            unsafe {
                ptr::write_unaligned(lp_class, 0);
                ptr::write_unaligned(lpcch_class, 0);
            }
        } else if !lpcch_class.is_null() {
            // SAFETY: Validated writable `lpcch_class`.
            unsafe { ptr::write_unaligned(lpcch_class, 0) };
        }

        for (slot, val) in [
            (lpc_sub_keys, subkey_count),
            (lpcb_max_sub_key_len, max_subkey_len),
            (lpcb_max_class_len, 0),
            (lpc_values, value_count),
            (lpcb_max_value_name_len, max_value_name_len),
            (lpcb_max_value_len, max_value_len),
            (lpcb_security_descriptor, 0),
        ] {
            if !slot.is_null() {
                // SAFETY: Each non-null slot was validated via `is_valid_guest_ptr`.
                unsafe { ptr::write_unaligned(slot, val) };
            }
        }
        if !lpft_last_write_time.is_null() {
            // SAFETY: Validated writable `lpft_last_write_time`.
            unsafe { ptr::write_unaligned(lpft_last_write_time, 0u64) };
        }

        self.record(
            ADVAPI32_DLL,
            "RegQueryInfoKeyW",
            HleCallDisposition::Handled,
        );
        ERROR_SUCCESS as i32
    }

    /// `RegOpenKeyW` delegating to the sandboxed registry tree.
    ///
    /// # Safety
    /// `phk_result` must be a writable `HKEY*`.
    pub unsafe fn reg_open_key_w(
        &self,
        h_key: usize,
        lp_sub_key: *const u16,
        phk_result: *mut usize,
    ) -> i32 {
        if !is_valid_guest_ptr(phk_result) {
            return ERROR_INVALID_PARAMETER as i32;
        }
        // SAFETY: Validated writable `phk_result`.
        unsafe { *phk_result = 0 };
        // SAFETY: `read_wstr_bounded` handles null and bounded UTF-16LE pointers safely.
        let subkey = unsafe { read_wstr_bounded(lp_sub_key, 4096) };
        match default_os_ext()
            .advapi32
            .reg_open_key(h_key, subkey.as_deref(), true, None)
        {
            Ok(opened) => {
                // SAFETY: Validated writable `phk_result`.
                unsafe { *phk_result = opened };
                self.record(ADVAPI32_DLL, "RegOpenKeyW", HleCallDisposition::Handled);
                ERROR_SUCCESS as i32
            }
            Err(err) => err as i32,
        }
    }

    /// `GetCurrentHwProfileA` returning a deterministic sandboxed hardware profile.
    ///
    /// # Safety
    /// `lp_hw_profile_info` must point to 124 writable bytes (`HW_PROFILE_INFOA`).
    pub unsafe fn get_current_hw_profile_a(&self, lp_hw_profile_info: *mut c_void) -> i32 {
        if !is_valid_guest_ptr(lp_hw_profile_info) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let out = lp_hw_profile_info.cast::<u8>();
        // SAFETY: Caller provides a 124-byte `HW_PROFILE_INFOA` buffer.
        unsafe {
            ptr::write_bytes(out, 0, HW_PROFILE_INFOA_BYTES);
            ptr::write_unaligned(out.cast::<u32>(), DOCKINFO_DOCKED);
            let guid = b"{00000000-0000-0000-0000-000000000001}\0";
            ptr::copy_nonoverlapping(guid.as_ptr(), out.add(4), guid.len());
            let name = b"AnotherLayer\0";
            ptr::copy_nonoverlapping(name.as_ptr(), out.add(43), name.len());
        }
        self.set_last_error(ERROR_SUCCESS);
        self.record(
            ADVAPI32_DLL,
            "GetCurrentHwProfileA",
            HleCallDisposition::Stubbed,
        );
        1
    }
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_windows_create_string(
    source_string: *const u16,
    length: u32,
    string: *mut *mut c_void,
) -> i32 {
    // SAFETY: Guest ABI pointer validation is enforced inside `windows_create_string`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .windows_create_string(source_string, length, string)
    }
});

win64_abi_fn!(hle_windows_create_string_reference(
    source_string: *const u16,
    length: u32,
    hstring_header: *mut c_void,
    string: *mut *mut c_void,
) -> i32 {
    // SAFETY: Guest ABI pointer validation is enforced inside `windows_create_string_reference`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .windows_create_string_reference(source_string, length, hstring_header, string)
    }
});

win64_abi_fn!(hle_windows_delete_string(string: *mut c_void) -> i32 {
    // SAFETY: Handle lookup validates pool ownership or fast-pass magic header.
    unsafe { default_os_ext().api_set_ext.windows_delete_string(string) }
});

win64_abi_fn!(hle_windows_duplicate_string(
    string: *mut c_void,
    new_string: *mut *mut c_void,
) -> i32 {
    // SAFETY: Output pointer and source handle validation run inside `windows_duplicate_string`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .windows_duplicate_string(string, new_string)
    }
});

win64_abi_fn!(hle_windows_get_string_raw_buffer(
    string: *mut c_void,
    length: *mut u32,
) -> *const u16 {
    // SAFETY: Nullable `length` and handle validation run inside `windows_get_string_raw_buffer`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .windows_get_string_raw_buffer(string, length)
    }
});

win64_abi_fn!(hle_windows_get_string_len(string: *mut c_void) -> u32 {
    // SAFETY: Handle validation runs inside `windows_get_string_len`.
    unsafe { default_os_ext().api_set_ext.windows_get_string_len(string) }
});

win64_abi_fn!(hle_co_create_free_threaded_marshaler(
    punk_outer: *mut c_void,
    ppunk_marshal: *mut *mut c_void,
) -> i32 {
    // SAFETY: Output pointer validation runs inside `co_create_free_threaded_marshaler`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .co_create_free_threaded_marshaler(punk_outer, ppunk_marshal)
    }
});

win64_abi_fn!(hle_open_process_token(
    process_handle: *mut c_void,
    desired_access: u32,
    token_handle: *mut *mut c_void,
) -> i32 {
    // SAFETY: Pointer validation runs inside `open_process_token`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .open_process_token(process_handle, desired_access, token_handle)
    }
});

win64_abi_fn!(hle_get_token_information(
    token_handle: *mut c_void,
    token_information_class: u32,
    token_information: *mut c_void,
    token_information_length: u32,
    return_length: *mut u32,
) -> i32 {
    // SAFETY: Pointer and length checks run inside `get_token_information`.
    unsafe {
        default_os_ext().api_set_ext.get_token_information(
            token_handle,
            token_information_class,
            token_information,
            token_information_length,
            return_length,
        )
    }
});

win64_abi_fn!(hle_adjust_token_privileges(
    token_handle: *mut c_void,
    disable_all_privileges: i32,
    new_state: *const c_void,
    buffer_length: u32,
    previous_state: *mut c_void,
    return_length: *mut u32,
) -> i32 {
    // SAFETY: Pointer and length checks run inside `adjust_token_privileges`.
    unsafe {
        default_os_ext().api_set_ext.adjust_token_privileges(
            token_handle,
            disable_all_privileges,
            new_state,
            buffer_length,
            previous_state,
            return_length,
        )
    }
});

win64_abi_fn!(hle_get_sid_sub_authority_count(p_sid: *mut c_void) -> *mut u8 {
    // SAFETY: SID header validation runs inside `get_sid_sub_authority_count`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .get_sid_sub_authority_count(p_sid)
    }
});

win64_abi_fn!(hle_get_sid_sub_authority(
    p_sid: *mut c_void,
    n_sub_authority: u32,
) -> *mut u32 {
    // SAFETY: SID header and bounds validation run inside `get_sid_sub_authority`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .get_sid_sub_authority(p_sid, n_sub_authority)
    }
});

win64_abi_fn!(hle_allocate_and_initialize_sid(
    p_identifier_authority: *const [u8; 6],
    n_sub_authority_count: u8,
    sub0: u32,
    sub1: u32,
    sub2: u32,
    sub3: u32,
    sub4: u32,
    sub5: u32,
    sub6: u32,
    sub7: u32,
    p_sid: *mut *mut c_void,
) -> i32 {
    // SAFETY: Pointer and count validation run inside `allocate_and_initialize_sid`.
    unsafe {
        default_os_ext().api_set_ext.allocate_and_initialize_sid(
            p_identifier_authority,
            n_sub_authority_count,
            [sub0, sub1, sub2, sub3, sub4, sub5, sub6, sub7],
            p_sid,
        )
    }
});

win64_abi_fn!(hle_free_sid(p_sid: *mut c_void) -> *mut c_void {
    // SAFETY: Map lookup verifies ownership before deallocating.
    unsafe { default_os_ext().api_set_ext.free_sid(p_sid) }
});

win64_abi_fn!(hle_check_token_membership(
    token_handle: *mut c_void,
    sid_to_check: *mut c_void,
    is_member: *mut i32,
) -> i32 {
    // SAFETY: SID and output pointer checks run inside `check_token_membership`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .check_token_membership(token_handle, sid_to_check, is_member)
    }
});

win64_abi_fn!(hle_lookup_privilege_value_w(
    lp_system_name: *const u16,
    lp_name: *const u16,
    lp_luid: *mut u64,
) -> i32 {
    // SAFETY: String and output pointer checks run inside `lookup_privilege_value_w`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .lookup_privilege_value_w(lp_system_name, lp_name, lp_luid)
    }
});

win64_abi_fn!(hle_lookup_privilege_value_a(
    lp_system_name: *const u8,
    lp_name: *const u8,
    lp_luid: *mut u64,
) -> i32 {
    // SAFETY: String and output pointer checks run inside `lookup_privilege_value_a`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .lookup_privilege_value_a(lp_system_name, lp_name, lp_luid)
    }
});

win64_abi_fn!(hle_reg_query_info_key_w(
    h_key: usize,
    lp_class: *mut u16,
    lpcch_class: *mut u32,
    lp_reserved: *mut u32,
    lpc_sub_keys: *mut u32,
    lpcb_max_sub_key_len: *mut u32,
    lpcb_max_class_len: *mut u32,
    lpc_values: *mut u32,
    lpcb_max_value_name_len: *mut u32,
    lpcb_max_value_len: *mut u32,
    lpcb_security_descriptor: *mut u32,
    lpft_last_write_time: *mut u64,
) -> i32 {
    // SAFETY: Out pointer checks run inside `reg_query_info_key_w`.
    unsafe {
        default_os_ext().api_set_ext.reg_query_info_key_w(
            h_key,
            lp_class,
            lpcch_class,
            lp_reserved,
            lpc_sub_keys,
            lpcb_max_sub_key_len,
            lpcb_max_class_len,
            lpc_values,
            lpcb_max_value_name_len,
            lpcb_max_value_len,
            lpcb_security_descriptor,
            lpft_last_write_time,
        )
    }
});

win64_abi_fn!(hle_reg_open_key_w(
    h_key: usize,
    lp_sub_key: *const u16,
    phk_result: *mut usize,
) -> i32 {
    // SAFETY: Output pointer validation runs inside `reg_open_key_w`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .reg_open_key_w(h_key, lp_sub_key, phk_result)
    }
});

win64_abi_fn!(hle_get_current_hw_profile_a(lp_hw_profile_info: *mut c_void) -> i32 {
    // SAFETY: Output buffer validation runs inside `get_current_hw_profile_a`.
    unsafe {
        default_os_ext()
            .api_set_ext
            .get_current_hw_profile_a(lp_hw_profile_info)
    }
});

win64_abi_fn!(hle_wgl_create_context(_hdc: *mut c_void) -> *mut c_void {
    let st = &default_os_ext().api_set_ext;
    st.set_last_error(ERROR_NOT_SUPPORTED);
    st.record(OPENGL32_DLL, "wglCreateContext", HleCallDisposition::Stubbed);
    ptr::null_mut()
});

win64_abi_fn!(hle_wgl_delete_context(_hglrc: *mut c_void) -> i32 {
    let st = &default_os_ext().api_set_ext;
    st.set_last_error(ERROR_INVALID_HANDLE);
    st.record(OPENGL32_DLL, "wglDeleteContext", HleCallDisposition::Stubbed);
    0
});

win64_abi_fn!(hle_wgl_get_current_context() -> *mut c_void {
    let st = &default_os_ext().api_set_ext;
    st.set_last_error(ERROR_SUCCESS);
    st.record(
        OPENGL32_DLL,
        "wglGetCurrentContext",
        HleCallDisposition::Stubbed,
    );
    ptr::null_mut()
});

win64_abi_fn!(hle_wgl_get_proc_address(_lpsz_proc: *const u8) -> *mut c_void {
    let st = &default_os_ext().api_set_ext;
    st.set_last_error(ERROR_PROC_NOT_FOUND);
    st.record(
        OPENGL32_DLL,
        "wglGetProcAddress",
        HleCallDisposition::Stubbed,
    );
    ptr::null_mut()
});

win64_abi_fn!(hle_wgl_make_current(hdc: *mut c_void, hglrc: *mut c_void) -> i32 {
    let st = &default_os_ext().api_set_ext;
    st.record(OPENGL32_DLL, "wglMakeCurrent", HleCallDisposition::Stubbed);
    if hdc.is_null() && hglrc.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        0
    }
});

pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        ("combase.dll", "WindowsCreateString") => hle_windows_create_string as *const () as usize,
        ("combase.dll", "WindowsCreateStringReference") => {
            hle_windows_create_string_reference as *const () as usize
        }
        ("combase.dll", "WindowsDeleteString") => hle_windows_delete_string as *const () as usize,
        ("combase.dll", "WindowsDuplicateString") => {
            hle_windows_duplicate_string as *const () as usize
        }
        ("combase.dll", "WindowsGetStringRawBuffer") => {
            hle_windows_get_string_raw_buffer as *const () as usize
        }
        ("combase.dll", "WindowsGetStringLen") => hle_windows_get_string_len as *const () as usize,
        ("combase.dll" | "ole32.dll", "CoCreateFreeThreadedMarshaler") => {
            hle_co_create_free_threaded_marshaler as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "advapi32.dll", "OpenProcessToken") => {
            hle_open_process_token as *const () as usize
        }
        ("advapi32.dll", "GetTokenInformation") => hle_get_token_information as *const () as usize,
        ("advapi32.dll", "AdjustTokenPrivileges") => {
            hle_adjust_token_privileges as *const () as usize
        }
        ("advapi32.dll", "GetSidSubAuthorityCount") => {
            hle_get_sid_sub_authority_count as *const () as usize
        }
        ("advapi32.dll", "GetSidSubAuthority") => hle_get_sid_sub_authority as *const () as usize,
        ("advapi32.dll", "AllocateAndInitializeSid") => {
            hle_allocate_and_initialize_sid as *const () as usize
        }
        ("advapi32.dll", "FreeSid") => hle_free_sid as *const () as usize,
        ("advapi32.dll", "CheckTokenMembership") => {
            hle_check_token_membership as *const () as usize
        }
        ("advapi32.dll", "LookupPrivilegeValueW") => {
            hle_lookup_privilege_value_w as *const () as usize
        }
        ("advapi32.dll", "LookupPrivilegeValueA") => {
            hle_lookup_privilege_value_a as *const () as usize
        }
        ("advapi32.dll", "RegQueryInfoKeyW") => hle_reg_query_info_key_w as *const () as usize,
        ("advapi32.dll", "RegOpenKeyW") => hle_reg_open_key_w as *const () as usize,
        ("advapi32.dll", "GetCurrentHwProfileA") => {
            hle_get_current_hw_profile_a as *const () as usize
        }
        ("opengl32.dll", "wglCreateContext") => hle_wgl_create_context as *const () as usize,
        ("opengl32.dll", "wglDeleteContext") => hle_wgl_delete_context as *const () as usize,
        ("opengl32.dll", "wglGetCurrentContext") => {
            hle_wgl_get_current_context as *const () as usize
        }
        ("opengl32.dll", "wglGetProcAddress") => hle_wgl_get_proc_address as *const () as usize,
        ("opengl32.dll", "wglMakeCurrent") => hle_wgl_make_current as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, ImportResolution};
    use crate::win64_os_ext::{advapi32, lookup_win64_os_export};
    use al_loader::ImportSymbol;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn hstring_create_ref_dup_len_buffer_delete_and_zero_leaks() {
        let st = ApiSetExtState::new();
        assert_eq!(st.active_hstring_count(), 0);

        // Empty string produces NULL HSTRING and S_OK.
        let mut h_empty: *mut c_void = 1usize as *mut c_void;
        unsafe {
            assert_eq!(st.windows_create_string(ptr::null(), 0, &mut h_empty), S_OK);
            assert!(h_empty.is_null());
            assert_eq!(st.windows_get_string_len(h_empty), 0);
            let mut empty_len = 99u32;
            let raw_empty = st.windows_get_string_raw_buffer(h_empty, &mut empty_len);
            assert_eq!(empty_len, 0);
            assert_eq!(*raw_empty, 0);
            assert_eq!(st.windows_delete_string(h_empty), S_OK);
        }

        // Null source with non-zero length returns E_POINTER.
        let mut h_bad: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                st.windows_create_string(ptr::null(), 4, &mut h_bad),
                E_POINTER
            );
            assert_eq!(
                st.windows_create_string(ptr::null(), 0, ptr::null_mut()),
                E_POINTER
            );
        }

        // Heap string with embedded NUL preserves length, trailing NUL, and refcounting.
        let units: Vec<u16> = vec![b'A' as u16, 0, b'B' as u16, b'C' as u16];
        let mut h1: *mut c_void = ptr::null_mut();
        let mut h2: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                st.windows_create_string(units.as_ptr(), units.len() as u32, &mut h1),
                S_OK
            );
            assert!(!h1.is_null());
            assert_eq!(st.active_hstring_count(), 1);
            assert_eq!(st.total_hstring_ref_count(), 1);
            assert_eq!(st.windows_get_string_len(h1), 4);

            assert_eq!(st.windows_duplicate_string(h1, &mut h2), S_OK);
            assert_eq!(h2, h1);
            assert_eq!(st.total_hstring_ref_count(), 2);

            let mut out_len = 0u32;
            let raw1 = st.windows_get_string_raw_buffer(h1, &mut out_len);
            assert_eq!(out_len, 4);
            assert_eq!(
                std::slice::from_raw_parts(raw1, 5),
                &[b'A' as u16, 0, b'B' as u16, b'C' as u16, 0]
            );

            // Deleting first ref keeps buffer alive for duplicate.
            assert_eq!(st.windows_delete_string(h1), S_OK);
            assert_eq!(st.active_hstring_count(), 1);
            assert_eq!(st.total_hstring_ref_count(), 1);
            let raw2 = st.windows_get_string_raw_buffer(h2, ptr::null_mut());
            assert_eq!(raw2, raw1);
            assert_eq!(st.windows_get_string_len(h2), 4);

            assert_eq!(st.windows_delete_string(h2), S_OK);
            assert_eq!(st.active_hstring_count(), 0);
            assert_eq!(st.total_hstring_ref_count(), 0);
        }

        // Fast-pass string reference checks NUL termination, promotes on duplicate, and never leaks.
        let src_ok = wide_z("AnotherLayerWinRT");
        let src_no_nul: Vec<u16> = "NoNull".encode_utf16().collect();
        let mut hdr = [0u8; 24];
        let mut href: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(
                st.windows_create_string_reference(
                    src_no_nul.as_ptr(),
                    (src_no_nul.len() - 1) as u32,
                    hdr.as_mut_ptr().cast(),
                    &mut href,
                ),
                E_INVALIDARG
            );
            assert_eq!(
                st.windows_create_string_reference(
                    src_ok.as_ptr(),
                    (src_ok.len() - 1) as u32,
                    hdr.as_mut_ptr().cast(),
                    &mut href,
                ),
                S_OK
            );
            assert_eq!(st.active_hstring_count(), 0);
            assert_eq!(st.windows_get_string_len(href), 17);
            let mut ref_len = 0u32;
            let ref_buf = st.windows_get_string_raw_buffer(href, &mut ref_len);
            assert_eq!(ref_len, 17);
            assert_eq!(ref_buf, src_ok.as_ptr());

            let mut promoted: *mut c_void = ptr::null_mut();
            assert_eq!(st.windows_duplicate_string(href, &mut promoted), S_OK);
            assert_ne!(promoted, href);
            assert_eq!(st.active_hstring_count(), 1);
            assert_eq!(st.windows_delete_string(href), S_OK);
            assert_eq!(st.active_hstring_count(), 1);

            let mut plen = 0u32;
            let pbuf = st.windows_get_string_raw_buffer(promoted, &mut plen);
            assert_eq!(plen, 17);
            assert_eq!(
                String::from_utf16_lossy(std::slice::from_raw_parts(pbuf, plen as usize)),
                "AnotherLayerWinRT"
            );
            assert_eq!(st.windows_delete_string(promoted), S_OK);
            assert_eq!(st.active_hstring_count(), 0);
        }

        // ABI dispatch verification via combase.dll / api-ms-win-core-winrt-string-l1-1-0.dll.
        let abi_create: abi_fn!(fn(*const u16, u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export(
                    "api-ms-win-core-winrt-string-l1-1-0.dll",
                    "WindowsCreateString",
                )
                .unwrap() as usize,
            )
        };
        let abi_raw: abi_fn!(fn(*mut c_void, *mut u32) -> *const u16) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export(
                    "api-ms-win-core-winrt-string-l1-1-0.dll",
                    "WindowsGetStringRawBuffer",
                )
                .unwrap() as usize,
            )
        };
        let abi_del: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export(
                    "api-ms-win-core-winrt-string-l1-1-0.dll",
                    "WindowsDeleteString",
                )
                .unwrap() as usize,
            )
        };
        let abi_ftm: abi_fn!(fn(*mut c_void, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("combase.dll", "CoCreateFreeThreadedMarshaler").unwrap()
                    as usize,
            )
        };

        let base_hstrings = default_os_ext().api_set_ext.active_hstring_count();
        let w = wide_z("Godot48");
        let mut h_abi: *mut c_void = ptr::null_mut();
        unsafe {
            assert_eq!(abi_create(w.as_ptr(), 7, &mut h_abi), S_OK);
            let mut l = 0u32;
            let p = abi_raw(h_abi, &mut l);
            assert_eq!(l, 7);
            assert_eq!(
                String::from_utf16_lossy(std::slice::from_raw_parts(p, 7)),
                "Godot48"
            );
            assert_eq!(abi_del(h_abi), S_OK);

            let mut punk = 1usize as *mut c_void;
            assert_eq!(abi_ftm(ptr::null_mut(), &mut punk), E_NOINTERFACE);
            assert!(punk.is_null());
            assert_eq!(abi_ftm(ptr::null_mut(), ptr::null_mut()), E_POINTER);
        }
        assert_eq!(
            default_os_ext().api_set_ext.active_hstring_count(),
            base_hstrings
        );
    }

    #[test]
    fn reg_query_info_key_w_and_advapi32_legacy_profile() {
        let adv = &default_os_ext().advapi32;
        let (h_parent, _) = adv
            .reg_create_key(
                advapi32::HKEY_CURRENT_USER,
                "Software\\ApiSetExtRegTest",
                true,
                None,
            )
            .unwrap();
        let (h_child_a, _) = adv.reg_create_key(h_parent, "Alpha", true, None).unwrap();
        let (h_child_b, _) = adv
            .reg_create_key(h_parent, "LongerSubkeyName", true, None)
            .unwrap();
        assert_eq!(adv.reg_close_key(h_child_a, None), ERROR_SUCCESS);
        assert_eq!(adv.reg_close_key(h_child_b, None), ERROR_SUCCESS);

        assert_eq!(
            adv.reg_set_value(
                h_parent,
                Some("Mode"),
                advapi32::REG_DWORD,
                &42u32.to_le_bytes(),
                true,
                None,
            ),
            ERROR_SUCCESS
        );
        let wide_val: Vec<u8> = "VulkanRender"
            .encode_utf16()
            .chain(std::iter::once(0))
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            adv.reg_set_value(
                h_parent,
                Some("DriverPreference"),
                advapi32::REG_SZ,
                &wide_val,
                true,
                None,
            ),
            ERROR_SUCCESS
        );

        let reg_query_info: abi_fn!(
            fn(
                usize,
                *mut u16,
                *mut u32,
                *mut u32,
                *mut u32,
                *mut u32,
                *mut u32,
                *mut u32,
                *mut u32,
                *mut u32,
                *mut u32,
                *mut u64,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("api-ms-win-core-registry-l1-1-0.dll", "RegQueryInfoKeyW")
                    .unwrap() as usize,
            )
        };
        let reg_open_legacy: abi_fn!(fn(usize, *const u16, *mut usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegOpenKeyW").unwrap() as usize,
            )
        };
        let hw_profile: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "GetCurrentHwProfileA").unwrap() as usize,
            )
        };

        let mut class_buf = [0xFFFFu16; 8];
        let mut class_cch = 8u32;
        let mut sub_keys = 0u32;
        let mut max_sub_len = 0u32;
        let mut max_class_len = 99u32;
        let mut values = 0u32;
        let mut max_val_name = 0u32;
        let mut max_val_bytes = 0u32;
        let mut sd_bytes = 99u32;
        let mut last_write = 99u64;

        unsafe {
            assert_eq!(
                reg_query_info(
                    h_parent,
                    class_buf.as_mut_ptr(),
                    &mut class_cch,
                    ptr::null_mut(),
                    &mut sub_keys,
                    &mut max_sub_len,
                    &mut max_class_len,
                    &mut values,
                    &mut max_val_name,
                    &mut max_val_bytes,
                    &mut sd_bytes,
                    &mut last_write,
                ),
                ERROR_SUCCESS as i32
            );
            assert_eq!(class_buf[0], 0);
            assert_eq!(class_cch, 0);
            assert_eq!(sub_keys, 2);
            assert_eq!(max_sub_len, "LongerSubkeyName".len() as u32);
            assert_eq!(max_class_len, 0);
            assert_eq!(values, 2);
            assert_eq!(max_val_name, "DriverPreference".len() as u32);
            assert_eq!(max_val_bytes, wide_val.len() as u32);
            assert_eq!(sd_bytes, 0);
            assert_eq!(last_write, 0);

            // Invalid HKEY and non-null reserved fail cleanly.
            assert_eq!(
                reg_query_info(
                    0x1234,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut sub_keys,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ERROR_INVALID_HANDLE as i32
            );
            let mut bad_res = 0u32;
            assert_eq!(
                reg_query_info(
                    h_parent,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut bad_res,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ERROR_INVALID_PARAMETER as i32
            );

            // RegOpenKeyW opens the seeded read-only HKLM node.
            let sub_w = wide_z("SOFTWARE\\Microsoft\\DirectX");
            let mut opened = 0usize;
            assert_eq!(
                reg_open_legacy(advapi32::HKEY_LOCAL_MACHINE, sub_w.as_ptr(), &mut opened),
                ERROR_SUCCESS as i32
            );
            assert_ne!(opened, 0);
            assert_eq!(adv.reg_close_key(opened, None), ERROR_SUCCESS);

            let mut prof = [0u8; HW_PROFILE_INFOA_BYTES];
            assert_eq!(hw_profile(prof.as_mut_ptr().cast()), 1);
            assert_eq!(
                u32::from_le_bytes(prof[0..4].try_into().unwrap()),
                DOCKINFO_DOCKED
            );
            assert!(prof[4..43].starts_with(b"{00000000-0000-0000-0000-000000000001}\0"));
            assert!(prof[43..123].starts_with(b"AnotherLayer\0"));
        }

        assert_eq!(adv.reg_close_key(h_parent, None), ERROR_SUCCESS);
    }

    #[test]
    fn security_sandbox_tokens_sids_privileges_and_wgl_stubs() {
        let st = ApiSetExtState::new();
        let mut htok: *mut c_void = ptr::null_mut();

        unsafe {
            // Invalid process handle fails cleanly.
            assert_eq!(st.open_process_token(ptr::null_mut(), 0x0008, &mut htok), 0);
            assert_eq!(st.last_error(), ERROR_INVALID_HANDLE);

            // Current process pseudo-handle (-1) opens a synthetic non-admin token.
            assert_eq!(
                st.open_process_token(usize::MAX as *mut c_void, 0x0028, &mut htok),
                1
            );
            assert!(!htok.is_null());
            assert_eq!(st.open_token_count(), 1);

            // TokenElevation: two-step length probe + TokenIsElevated == 0.
            let mut needed = 0u32;
            assert_eq!(
                st.get_token_information(htok, TOKEN_ELEVATION, ptr::null_mut(), 0, &mut needed),
                0
            );
            assert_eq!(st.last_error(), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(needed, 4);
            let mut elev_buf = [0xFFu8; 4];
            assert_eq!(
                st.get_token_information(
                    htok,
                    TOKEN_ELEVATION,
                    elev_buf.as_mut_ptr().cast(),
                    4,
                    &mut needed,
                ),
                1
            );
            assert_eq!(u32::from_le_bytes(elev_buf), 0);

            // TokenUser + GetSidSubAuthorityCount + GetSidSubAuthority.
            let mut user_need = 0u32;
            assert_eq!(
                st.get_token_information(htok, TOKEN_USER, ptr::null_mut(), 0, &mut user_need),
                0
            );
            assert_eq!(user_need, 44);
            let mut user_buf = [0u64; 6];
            assert_eq!(
                st.get_token_information(
                    htok,
                    TOKEN_USER,
                    user_buf.as_mut_ptr().cast(),
                    user_need,
                    &mut user_need,
                ),
                1
            );
            let user_sid = user_buf[0] as usize as *mut c_void;
            let count_ptr = st.get_sid_sub_authority_count(user_sid);
            assert!(!count_ptr.is_null());
            assert_eq!(*count_ptr, 5);
            assert_eq!(*st.get_sid_sub_authority(user_sid, 4), 1001);
            assert!(st.get_sid_sub_authority(user_sid, 5).is_null());

            // TokenIntegrityLevel == Medium (0x2000).
            let mut il_buf = [0u64; 4];
            let mut il_need = 0u32;
            assert_eq!(
                st.get_token_information(
                    htok,
                    TOKEN_INTEGRITY_LEVEL,
                    il_buf.as_mut_ptr().cast(),
                    32,
                    &mut il_need,
                ),
                1
            );
            assert_eq!(il_need, 28);
            let il_sid = il_buf[0] as usize as *mut c_void;
            assert_eq!(*st.get_sid_sub_authority_count(il_sid), 1);
            assert_eq!(*st.get_sid_sub_authority(il_sid, 0), 0x2000);

            // TokenGroups returns Everyone + BUILTIN\Users (no Administrators).
            let mut grp_buf = [0u64; 10];
            let mut grp_need = 0u32;
            assert_eq!(
                st.get_token_information(
                    htok,
                    TOKEN_GROUPS,
                    grp_buf.as_mut_ptr().cast(),
                    80,
                    &mut grp_need,
                ),
                1
            );
            assert_eq!(grp_need, 68);
            assert_eq!(grp_buf[0] as u32, 2);

            // TokenLinkedToken fails cleanly for standard non-elevated user.
            let mut linked_need = 99u32;
            assert_eq!(
                st.get_token_information(
                    htok,
                    TOKEN_LINKED_TOKEN,
                    ptr::null_mut(),
                    0,
                    &mut linked_need,
                ),
                0
            );
            assert_eq!(st.last_error(), ERROR_NO_SUCH_LOGON_SESSION);

            // Query-only token refuses AdjustTokenPrivileges with ERROR_ACCESS_DENIED.
            let mut htok_ro: *mut c_void = ptr::null_mut();
            assert_eq!(
                st.open_process_token(usize::MAX as *mut c_void, 0x0008, &mut htok_ro),
                1
            );
            assert_eq!(
                st.adjust_token_privileges(
                    htok_ro,
                    1,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(st.last_error(), ERROR_ACCESS_DENIED);
            assert!(st.close_token_handle(htok_ro as usize as u64));

            // AllocateAndInitializeSid(BUILTIN\Administrators) -> CheckTokenMembership == FALSE.
            let nt_auth: [u8; 6] = [0, 0, 0, 0, 0, 5];
            let mut admin_sid: *mut c_void = ptr::null_mut();
            assert_eq!(
                st.allocate_and_initialize_sid(
                    &nt_auth,
                    2,
                    [32, 544, 0, 0, 0, 0, 0, 0],
                    &mut admin_sid,
                ),
                1
            );
            assert_eq!(st.active_sid_count(), 1);
            let mut is_admin = 99i32;
            assert_eq!(st.check_token_membership(htok, admin_sid, &mut is_admin), 1);
            assert_eq!(is_admin, 0);
            assert!(st.free_sid(admin_sid).is_null());
            assert_eq!(st.active_sid_count(), 0);

            // Everyone (S-1-1-0) -> CheckTokenMembership(NULL, ...) == TRUE.
            let world_auth: [u8; 6] = [0, 0, 0, 0, 0, 1];
            let mut world_sid: *mut c_void = ptr::null_mut();
            assert_eq!(
                st.allocate_and_initialize_sid(
                    &world_auth,
                    1,
                    [0, 0, 0, 0, 0, 0, 0, 0],
                    &mut world_sid,
                ),
                1
            );
            let mut is_world = 0i32;
            assert_eq!(
                st.check_token_membership(ptr::null_mut(), world_sid, &mut is_world),
                1
            );
            assert_eq!(is_world, 1);
            assert!(st.free_sid(world_sid).is_null());
            assert_eq!(st.active_sid_count(), 0);

            // LookupPrivilegeValueW + AdjustTokenPrivileges reports ERROR_NOT_ALL_ASSIGNED.
            let priv_w = wide_z("SeCreateSymbolicLinkPrivilege");
            let bad_priv_w = wide_z("NotAPrivilege");
            let mut luid = 0u64;
            assert_eq!(
                st.lookup_privilege_value_w(ptr::null(), priv_w.as_ptr(), &mut luid),
                1
            );
            assert_ne!(luid, 0);
            assert_eq!(
                st.lookup_privilege_value_w(ptr::null(), bad_priv_w.as_ptr(), &mut luid),
                0
            );
            assert_eq!(st.last_error(), ERROR_NO_SUCH_PRIVILEGE);

            let mut tp_buf = [0u8; 16];
            tp_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
            tp_buf[4..12].copy_from_slice(&luid.to_le_bytes());
            tp_buf[12..16].copy_from_slice(&2u32.to_le_bytes()); // SE_PRIVILEGE_ENABLED
            assert_eq!(
                st.adjust_token_privileges(
                    htok,
                    0,
                    tp_buf.as_ptr().cast(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                1
            );
            assert_eq!(st.last_error(), ERROR_NOT_ALL_ASSIGNED);

            // CloseHandle parity removes token handle cleanly.
            assert!(st.close_token_handle(htok as usize as u64));
            assert_eq!(st.open_token_count(), 0);
            assert_eq!(
                st.get_token_information(htok, TOKEN_ELEVATION, ptr::null_mut(), 0, &mut needed),
                0
            );
            assert_eq!(st.last_error(), ERROR_INVALID_HANDLE);
        }

        // Verify all 24 symbols resolve via lookup_win64_os_export and classify cleanly.
        let checks: &[(&str, &str, ImportResolution)] = &[
            (
                "api-ms-win-core-winrt-string-l1-1-0.dll",
                "WindowsCreateString",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-winrt-string-l1-1-0.dll",
                "WindowsCreateStringReference",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-winrt-string-l1-1-0.dll",
                "WindowsDeleteString",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-winrt-string-l1-1-0.dll",
                "WindowsDuplicateString",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-winrt-string-l1-1-0.dll",
                "WindowsGetStringRawBuffer",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-winrt-string-l1-1-0.dll",
                "WindowsGetStringLen",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "CoCreateFreeThreadedMarshaler",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-core-processthreads-l1-1-0.dll",
                "OpenProcessToken",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-security-base-l1-1-0.dll",
                "GetTokenInformation",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-security-base-l1-1-0.dll",
                "AdjustTokenPrivileges",
                ImportResolution::HleStubbed,
            ),
            (
                "api-ms-win-security-base-l1-1-0.dll",
                "GetSidSubAuthority",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-security-base-l1-1-0.dll",
                "GetSidSubAuthorityCount",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-security-base-l1-1-0.dll",
                "AllocateAndInitializeSid",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-security-base-l1-1-0.dll",
                "CheckTokenMembership",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-security-base-l1-1-0.dll",
                "FreeSid",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-security-lsalookup-l2-1-0.dll",
                "LookupPrivilegeValueW",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-registry-l1-1-0.dll",
                "RegQueryInfoKeyW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "RegOpenKeyW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "GetCurrentHwProfileA",
                ImportResolution::HleStubbed,
            ),
            (
                "opengl32.dll",
                "wglCreateContext",
                ImportResolution::HleStubbed,
            ),
            (
                "opengl32.dll",
                "wglDeleteContext",
                ImportResolution::HleStubbed,
            ),
            (
                "opengl32.dll",
                "wglGetCurrentContext",
                ImportResolution::HleStubbed,
            ),
            (
                "opengl32.dll",
                "wglGetProcAddress",
                ImportResolution::HleStubbed,
            ),
            (
                "opengl32.dll",
                "wglMakeCurrent",
                ImportResolution::HleStubbed,
            ),
        ];

        for &(dll, sym, expected_res) in checks {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    }
                ),
                expected_res,
                "classification mismatch for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup_win64_os_export for {dll}!{sym}"
            );
        }

        // Verify WGL ABI stubs return null / failure cleanly.
        let wgl_create: abi_fn!(fn(*mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("opengl32.dll", "wglCreateContext").unwrap() as usize,
            )
        };
        let wgl_del: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("opengl32.dll", "wglDeleteContext").unwrap() as usize,
            )
        };
        let wgl_cur: abi_fn!(fn() -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("opengl32.dll", "wglGetCurrentContext").unwrap() as usize,
            )
        };
        let wgl_gpa: abi_fn!(fn(*const u8) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("opengl32.dll", "wglGetProcAddress").unwrap() as usize,
            )
        };
        let wgl_make: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("opengl32.dll", "wglMakeCurrent").unwrap() as usize,
            )
        };
        unsafe {
            assert!(wgl_create(ptr::null_mut()).is_null());
            assert_eq!(wgl_del(ptr::null_mut()), 0);
            assert!(wgl_cur().is_null());
            assert!(wgl_gpa(c"glCreateProgram".as_ptr().cast()).is_null());
            assert_eq!(wgl_make(ptr::null_mut(), ptr::null_mut()), 1);
            assert_eq!(
                wgl_make(0x1001usize as *mut c_void, 0x2001usize as *mut c_void),
                0
            );
        }
    }
}
