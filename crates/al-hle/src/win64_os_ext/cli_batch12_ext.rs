//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch12_ext`):
//! closes missing Win64 exports for `gping.exe` and `dua.exe` (alongside
//! `difft.exe`, `oha.exe`, `dasel.exe`, `gitleaks.exe`, `mkcert.exe`,
//! `restic.exe`, `freeze.exe`, `bacon.exe`, `pueue.exe`, `trip.exe`,
//! `taplo.exe`, and `sk.exe`) across `kernel32`, `shell32`, and `iphlpapi`.
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! environment leaks, and zero GPU dependencies.

use super::shell32::ShellSandboxState;
use super::{
    default_os_ext, read_guid_unaligned, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER,
    HRESULT_FILE_NOT_FOUND, S_OK,
};
use crate::d3d12_com::{Guid, IID_IUNKNOWN};
use crate::resolver::ImportResolution;
use al_core::{FlightRecorder, HleCallDisposition};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const SHELL32_DLL: &str = "shell32.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;
const ICMP_HANDLE_BASE: usize = 0x0001_C000;
const IP_REQ_TIMED_OUT: u32 = 11_010;
const IP_BUF_TOO_SMALL: u32 = 11_001;
const SHELL_ITEM_MAGIC: u64 = 0x414C_5348_4954_4D01;

/// `IID_IShellItem` (`43826d1e-e718-42ee-bc55-a1e261c37bfe`).
pub const IID_ISHELL_ITEM: Guid = Guid::new(
    0x4382_6d1e,
    0xe718,
    0x42ee,
    [0xbc, 0x55, 0xa1, 0xe2, 0x61, 0xc3, 0x7b, 0xfe],
);

macro_rules! cli12_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`cli_batch12_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint (`cli_batch12_ext`).
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

/// Win64 `IP_OPTION_INFORMATION` (`ipexport.h`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpOptionInformation {
    pub ttl: u8,
    pub tos: u8,
    pub flags: u8,
    pub options_size: u8,
    pub options_data: *mut u8,
}

const _: () = assert!(size_of::<IpOptionInformation>() == 16);

/// Win64 `ICMP_ECHO_REPLY` (`ipexport.h`, 40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IcmpEchoReply {
    pub address: u32,
    pub status: u32,
    pub round_trip_time: u32,
    pub data_size: u16,
    pub reserved: u16,
    pub data: *mut c_void,
    pub options: IpOptionInformation,
}

const _: () = assert!(size_of::<IcmpEchoReply>() == 40);

/// Win64 `IPV6_ADDRESS_EX` (`ipexport.h`, packed 26 bytes represented as raw bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv6AddressExBytes {
    pub raw: [u8; 26],
}

/// Win64 `ICMPV6_ECHO_REPLY` (`ipexport.h`, 36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Icmpv6EchoReply {
    pub address: Ipv6AddressExBytes,
    pub status: u32,
    pub round_trip_time: u32,
}

const _: () = assert!(size_of::<Icmpv6EchoReply>() == 36);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IcmpKind {
    V4,
    V6,
}

/// Thread-safe sandboxed state for `cli_batch12_ext` Win64 HLE exports.
#[derive(Debug)]
pub struct CliBatch12State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    next_icmp_handle: AtomicUsize,
    icmp_handles: Mutex<std::collections::BTreeMap<usize, IcmpKind>>,
    live_shell_items: Mutex<BTreeSet<usize>>,
}

impl Default for CliBatch12State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch12State {
    /// Creates an isolated `CliBatch12State`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_recorder: RwLock::new(None),
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            next_icmp_handle: AtomicUsize::new(ICMP_HANDLE_BASE),
            icmp_handles: Mutex::new(std::collections::BTreeMap::new()),
            live_shell_items: Mutex::new(BTreeSet::new()),
        }
    }

    /// Attaches a [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches the runtime `SetLastError` callback hook.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    /// Detaches runtime hooks when tearing down a guest session.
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

    /// Resets tracked ICMP handles and shell item allocations for a clean guest session.
    pub fn reset(&self) {
        self.last_error_fallback.store(0, Ordering::Release);
        self.next_icmp_handle
            .store(ICMP_HANDLE_BASE, Ordering::Release);
        self.icmp_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let leaked: Vec<usize> = self
            .live_shell_items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .copied()
            .collect();
        for addr in leaked {
            // SAFETY: Every pointer in `live_shell_items` was allocated via `Box::into_raw`.
            unsafe { drop(Box::from_raw(addr as *mut ShellItemComObject)) };
        }
        self.live_shell_items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns the most recent Win32 error recorded on this state.
    #[must_use]
    pub fn last_error(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }

    /// Number of currently open ICMP handles.
    #[must_use]
    pub fn active_icmp_handle_count(&self) -> usize {
        self.icmp_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of live `IShellItem` COM objects allocated by `SHGetKnownFolderItem`.
    #[must_use]
    pub fn live_shell_item_count(&self) -> usize {
        self.live_shell_items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn set_last_error(&self, err: u32) {
        self.last_error_fallback.store(err, Ordering::Release);
        if let Some(setter) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(err);
        }
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .cloned()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    fn open_icmp(&self, kind: IcmpKind) -> usize {
        let handle = self.next_icmp_handle.fetch_add(1, Ordering::AcqRel);
        self.icmp_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, kind);
        handle
    }

    fn close_icmp(&self, handle: usize) -> bool {
        self.icmp_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle)
            .is_some()
    }

    fn has_icmp(&self, handle: usize, expected: IcmpKind) -> bool {
        self.icmp_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .copied()
            == Some(expected)
    }
}

// ---- `IShellItem` COM Object for `SHGetKnownFolderItem` ----

#[repr(C)]
pub(super) struct ShellItemComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    path: Cow<'static, str>,
}

impl Drop for ShellItemComObject {
    fn drop(&mut self) {
        self.magic = 0;
        let addr = self as *const Self as usize;
        default_os_ext()
            .cli_batch12_ext
            .live_shell_items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&addr);
    }
}

struct ShellItemVtable([*const c_void; 8]);
// SAFETY: Static COM vtable contains only immutable function pointers.
unsafe impl Sync for ShellItemVtable {}

static VTBL_ISHELL_ITEM: ShellItemVtable = ShellItemVtable([
    shell_item_qi as *const c_void,
    shell_item_add_ref as *const c_void,
    shell_item_release as *const c_void,
    shell_item_bind_to_handler as *const c_void,
    shell_item_get_parent as *const c_void,
    shell_item_get_display_name as *const c_void,
    shell_item_get_attributes as *const c_void,
    shell_item_compare as *const c_void,
]);

pub(super) unsafe fn valid_shell_item<'a>(this: *mut ShellItemComObject) -> Option<&'a str> {
    if !is_valid_guest_mut_ptr(this)
        || (this as usize) % std::mem::align_of::<ShellItemComObject>() != 0
    {
        return None;
    }
    // SAFETY: Caller verified non-null aligned address above minimum guard page.
    let obj = unsafe { &*this };
    (obj.magic == SHELL_ITEM_MAGIC).then_some(obj.path.as_ref())
}

unsafe fn valid_shell_item_obj<'a>(
    this: *mut ShellItemComObject,
) -> Option<&'a ShellItemComObject> {
    if !is_valid_guest_mut_ptr(this)
        || (this as usize) % std::mem::align_of::<ShellItemComObject>() != 0
    {
        return None;
    }
    // SAFETY: Caller verified non-null aligned address above minimum guard page.
    let obj = unsafe { &*this };
    (obj.magic == SHELL_ITEM_MAGIC).then_some(obj)
}

cli12_abi_fn!(shell_item_qi(
    this: *mut ShellItemComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppv) {
        return E_POINTER;
    }
    // SAFETY: `ppv` validated writable.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_shell_item_obj(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || iid == IID_ISHELL_ITEM {
        obj.ref_count.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `ppv` validated writable.
        unsafe { ptr::write_unaligned(ppv, this.cast()) };
        return S_OK;
    }
    E_NOINTERFACE
});

cli12_abi_fn!(shell_item_add_ref(this: *mut ShellItemComObject) -> u32 {
    let Some(obj) = (unsafe { valid_shell_item_obj(this) }) else {
        return 0;
    };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
});

cli12_abi_fn!(shell_item_release(this: *mut ShellItemComObject) -> u32 {
    let Some(obj) = (unsafe { valid_shell_item_obj(this) }) else {
        return 0;
    };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: Refcount reached zero; allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(this)) };
        return 0;
    }
    prev.saturating_sub(1)
});

cli12_abi_fn!(shell_item_bind_to_handler(
    _this: *mut ShellItemComObject,
    _pbc: *mut c_void,
    _bhid: *const Guid,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_guest_mut_ptr(ppv) {
        // SAFETY: `ppv` validated writable.
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    E_NOTIMPL
});

cli12_abi_fn!(shell_item_get_parent(
    _this: *mut ShellItemComObject,
    ppsi: *mut *mut c_void,
) -> i32 {
    if is_valid_guest_mut_ptr(ppsi) {
        // SAFETY: `ppsi` validated writable.
        unsafe { ptr::write_unaligned(ppsi, ptr::null_mut()) };
    }
    E_NOTIMPL
});

cli12_abi_fn!(shell_item_get_display_name(
    this: *mut ShellItemComObject,
    _sigdn_name: u32,
    ppsz_name: *mut *mut u16,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppsz_name) {
        return E_POINTER;
    }
    // SAFETY: `ppsz_name` validated writable.
    unsafe { ptr::write_unaligned(ppsz_name, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_shell_item_obj(this) }) else {
        return E_INVALIDARG;
    };
    let wide = default_os_ext()
        .com
        .alloc_wide_string(obj.path.as_ref(), None);
    if wide.is_null() {
        return E_FAIL;
    }
    // SAFETY: `ppsz_name` validated writable.
    unsafe { ptr::write_unaligned(ppsz_name, wide) };
    S_OK
});

cli12_abi_fn!(shell_item_get_attributes(
    _this: *mut ShellItemComObject,
    _sfgao_mask: u32,
    psfgao_attribs: *mut u32,
) -> i32 {
    if is_valid_guest_mut_ptr(psfgao_attribs) {
        // SAFETY: `psfgao_attribs` validated writable.
        unsafe { ptr::write_unaligned(psfgao_attribs, 0) };
    }
    E_NOTIMPL
});

cli12_abi_fn!(shell_item_compare(
    _this: *mut ShellItemComObject,
    _psi: *mut c_void,
    _hint: u32,
    pi_order: *mut i32,
) -> i32 {
    if is_valid_guest_mut_ptr(pi_order) {
        // SAFETY: `pi_order` validated writable.
        unsafe { ptr::write_unaligned(pi_order, 0) };
    }
    E_NOTIMPL
});

// ---- 1. kernel32.dll Console Window & Buffer Exports ----

cli12_abi_fn!(pub hle_get_largest_console_window_size(h_console_output: *mut c_void) -> u32 {
    let os = default_os_ext();
    let st = &os.cli_batch12_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetLargestConsoleWindowSize",
        HleCallDisposition::Handled,
    );
    if !os.cli_batch_ext.is_console_output_handle(h_console_output) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    // Pack COORD { X: 120, Y: 30 } into little-endian u32 (X in low 16 bits, Y in high 16 bits).
    (30u32 << 16) | 120u32
});

cli12_abi_fn!(pub hle_set_console_screen_buffer_size(
    h_console_output: *mut c_void,
    dw_size: u32,
) -> i32 {
    let os = default_os_ext();
    let st = &os.cli_batch12_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetConsoleScreenBufferSize",
        HleCallDisposition::Handled,
    );
    let x = (dw_size & 0xFFFF) as i16;
    let y = ((dw_size >> 16) & 0xFFFF) as i16;
    if x <= 0 || y <= 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !os.cli_batch_ext.set_console_buffer_size(h_console_output, x, y) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 2. shell32.dll Known Folder Item ----

pub(super) unsafe fn alloc_shell_item_com(
    path: Cow<'static, str>,
    req_iid: &Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppv) {
        return E_POINTER;
    }
    // SAFETY: `ppv` validated writable above.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if *req_iid != IID_IUNKNOWN && *req_iid != IID_ISHELL_ITEM {
        return E_NOINTERFACE;
    }
    let raw = Box::into_raw(Box::new(ShellItemComObject {
        lp_vtbl: VTBL_ISHELL_ITEM.0.as_ptr(),
        magic: SHELL_ITEM_MAGIC,
        ref_count: AtomicU32::new(1),
        path,
    }));
    default_os_ext()
        .cli_batch12_ext
        .live_shell_items
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(raw as usize);
    // SAFETY: `ppv` validated writable above.
    unsafe { ptr::write_unaligned(ppv, raw.cast()) };
    S_OK
}

cli12_abi_fn!(pub hle_sh_get_known_folder_item(
    rfid: *const Guid,
    _dw_flags: u32,
    _h_token: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch12_ext;
    st.record_call(
        SHELL32_DLL,
        "SHGetKnownFolderItem",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(ppv) {
        return E_POINTER;
    }
    // SAFETY: `ppv` validated writable above.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(folder_guid) = (unsafe { read_guid_unaligned(rfid) }) else {
        return E_INVALIDARG;
    };
    let Some(req_iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if req_iid != IID_IUNKNOWN && req_iid != IID_ISHELL_ITEM {
        return E_NOINTERFACE;
    }
    let Some(path) = ShellSandboxState::resolve_known_folder_guid(&folder_guid) else {
        return HRESULT_FILE_NOT_FOUND;
    };
    unsafe { alloc_shell_item_com(Cow::Borrowed(path), &req_iid, ppv) }
});

// ---- 3. iphlpapi.dll Sandboxed ICMP Exports ----

cli12_abi_fn!(pub hle_icmp_create_file() -> usize {
    let st = &default_os_ext().cli_batch12_ext;
    st.record_call(IPHLPAPI_DLL, "IcmpCreateFile", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    st.open_icmp(IcmpKind::V4)
});

cli12_abi_fn!(pub hle_icmp6_create_file() -> usize {
    let st = &default_os_ext().cli_batch12_ext;
    st.record_call(IPHLPAPI_DLL, "Icmp6CreateFile", HleCallDisposition::Handled);
    st.set_last_error(ERROR_SUCCESS);
    st.open_icmp(IcmpKind::V6)
});

cli12_abi_fn!(pub hle_icmp_close_handle(icmp_handle: usize) -> i32 {
    let st = &default_os_ext().cli_batch12_ext;
    st.record_call(IPHLPAPI_DLL, "IcmpCloseHandle", HleCallDisposition::Handled);
    if !st.close_icmp(icmp_handle) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli12_abi_fn!(pub hle_icmp_send_echo(
    icmp_handle: usize,
    destination_address: u32,
    request_data: *const u8,
    request_size: u16,
    _request_options: *const c_void,
    reply_buffer: *mut u8,
    reply_size: u32,
    _timeout: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch12_ext;
    st.record_call(IPHLPAPI_DLL, "IcmpSendEcho", HleCallDisposition::Handled);
    if icmp_handle == INVALID_HANDLE_VAL || !st.has_icmp(icmp_handle, IcmpKind::V4) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(reply_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let req_len = usize::from(request_size);
    let min_reply = size_of::<IcmpEchoReply>().saturating_add(req_len);
    if (reply_size as usize) < min_reply {
        st.set_last_error(IP_BUF_TOO_SMALL);
        return 0;
    }
    if req_len > 0 && !is_valid_guest_ptr(request_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Offline sandbox: synthesize loopback echo reply for 127.0.0.1 (0x0100_007F LE); time out others.
    if destination_address != 0x0100_007F {
        st.set_last_error(IP_REQ_TIMED_OUT);
        return 0;
    }
    // SAFETY: Caller verified `reply_buffer` writable for at least `min_reply` bytes.
    let data_dst = unsafe { reply_buffer.add(size_of::<IcmpEchoReply>()) };
    if req_len > 0 {
        // SAFETY: `request_data` and `data_dst` are valid non-overlapping guest buffers of `req_len` bytes.
        unsafe { ptr::copy_nonoverlapping(request_data, data_dst, req_len) };
    }
    let reply = IcmpEchoReply {
        address: destination_address,
        status: 0,
        round_trip_time: 0,
        data_size: request_size,
        reserved: 0,
        data: if req_len > 0 {
            data_dst.cast()
        } else {
            ptr::null_mut()
        },
        options: IpOptionInformation {
            ttl: 128,
            tos: 0,
            flags: 0,
            options_size: 0,
            options_data: ptr::null_mut(),
        },
    };
    // SAFETY: `reply_buffer` validated writable for `size_of::<IcmpEchoReply>()`.
    unsafe { ptr::write_unaligned(reply_buffer.cast::<IcmpEchoReply>(), reply) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli12_abi_fn!(pub hle_icmp6_send_echo2(
    icmp_handle: usize,
    _event: usize,
    _apc_routine: usize,
    _apc_context: usize,
    _source_address: *const u8,
    destination_address: *const u8,
    request_data: *const u8,
    request_size: u16,
    _request_options: *const c_void,
    reply_buffer: *mut u8,
    reply_size: u32,
    _timeout: u32,
) -> u32 {
    let st = &default_os_ext().cli_batch12_ext;
    st.record_call(IPHLPAPI_DLL, "Icmp6SendEcho2", HleCallDisposition::Handled);
    if icmp_handle == INVALID_HANDLE_VAL || !st.has_icmp(icmp_handle, IcmpKind::V6) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(destination_address) || !is_valid_guest_mut_ptr(reply_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let req_len = usize::from(request_size);
    if req_len > 0 && !is_valid_guest_ptr(request_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let min_reply = size_of::<Icmpv6EchoReply>().saturating_add(req_len);
    if (reply_size as usize) < min_reply {
        st.set_last_error(IP_BUF_TOO_SMALL);
        return 0;
    }
    // `sockaddr_in6`: sin6_family (2) + sin6_port (2) + sin6_flowinfo (4) + sin6_addr (16) = 24+ bytes.
    // SAFETY: Caller passed a valid `sockaddr_in6` destination address buffer.
    let sin6_addr = unsafe { ptr::read_unaligned(destination_address.add(8).cast::<[u8; 16]>()) };
    let is_loopback_v6 = sin6_addr == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    if !is_loopback_v6 {
        st.set_last_error(IP_REQ_TIMED_OUT);
        return 0;
    }
    let mut addr_ex = [0u8; 26];
    addr_ex[6..22].copy_from_slice(&sin6_addr);
    let reply = Icmpv6EchoReply {
        address: Ipv6AddressExBytes { raw: addr_ex },
        status: 0,
        round_trip_time: 0,
    };
    // SAFETY: `reply_buffer` validated writable for `size_of::<Icmpv6EchoReply>()`.
    unsafe { ptr::write_unaligned(reply_buffer.cast::<Icmpv6EchoReply>(), reply) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- Classifier & Export Lookup ----

/// Classifies `cli_batch12_ext` exports for PE64 import inspection.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves `cli_batch12_ext` `extern "win64"` entrypoint addresses.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, "GetLargestConsoleWindowSize") => {
            hle_get_largest_console_window_size as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetConsoleScreenBufferSize") => {
            hle_set_console_screen_buffer_size as *const () as usize
        }
        (SHELL32_DLL, "SHGetKnownFolderItem") => hle_sh_get_known_folder_item as *const () as usize,
        (IPHLPAPI_DLL, "IcmpCreateFile") => hle_icmp_create_file as *const () as usize,
        (IPHLPAPI_DLL, "Icmp6CreateFile") => hle_icmp6_create_file as *const () as usize,
        (IPHLPAPI_DLL, "IcmpCloseHandle") => hle_icmp_close_handle as *const () as usize,
        (IPHLPAPI_DLL, "IcmpSendEcho") => hle_icmp_send_echo as *const () as usize,
        (IPHLPAPI_DLL, "Icmp6SendEcho2") => hle_icmp6_send_echo2 as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::shell32::FOLDERID_ROAMING_APPDATA;

    #[cfg(target_arch = "x86_64")]
    type FnGetDisplayName = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u16) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnGetDisplayName = unsafe extern "system" fn(*mut c_void, u32, *mut *mut u16) -> i32;

    #[cfg(target_arch = "x86_64")]
    type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;

    #[test]
    fn cli_batch12_all_8_exports_classify_and_resolve() {
        let cases = [
            ("kernel32.dll", "GetLargestConsoleWindowSize"),
            ("kernel32.dll", "SetConsoleScreenBufferSize"),
            ("shell32.dll", "SHGetKnownFolderItem"),
            ("iphlpapi.dll", "IcmpCreateFile"),
            ("iphlpapi.dll", "Icmp6CreateFile"),
            ("iphlpapi.dll", "IcmpCloseHandle"),
            ("iphlpapi.dll", "IcmpSendEcho"),
            ("iphlpapi.dll", "Icmp6SendEcho2"),
        ];
        for (dll, sym) in cases {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn cli_batch12_console_shell_item_and_icmp_contracts() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let os = default_os_ext();
        os.cli_batch12_ext.reset();
        os.cli_batch_ext.reset();

        unsafe {
            // 1. Console window size & buffer resize
            let stdout_h = 0x11usize as *mut c_void;
            let sz = hle_get_largest_console_window_size(stdout_h);
            assert_eq!(sz & 0xFFFF, 120);
            assert_eq!((sz >> 16) & 0xFFFF, 30);
            assert_eq!(
                hle_set_console_screen_buffer_size(stdout_h, (50u32 << 16) | 132u32),
                1
            );
            assert_eq!(hle_set_console_screen_buffer_size(stdout_h, 0), 0);
            assert_eq!(os.cli_batch12_ext.last_error(), ERROR_INVALID_PARAMETER);

            // 2. SHGetKnownFolderItem + IShellItem::GetDisplayName + Release
            let mut item: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_sh_get_known_folder_item(
                    &FOLDERID_ROAMING_APPDATA,
                    0,
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut item
                ),
                S_OK
            );
            assert!(!item.is_null());
            assert_eq!(os.cli_batch12_ext.live_shell_item_count(), 1);
            let vtbl = *(item as *const *const *const c_void);
            let get_name: FnGetDisplayName = std::mem::transmute(*vtbl.add(5));
            let release: FnRelease = std::mem::transmute(*vtbl.add(2));
            let mut name_ptr: *mut u16 = ptr::null_mut();
            assert_eq!(get_name(item, 0x8005_8000, &mut name_ptr), S_OK);
            assert!(!name_ptr.is_null());
            let mut units = Vec::new();
            let mut idx = 0usize;
            loop {
                let u = *name_ptr.add(idx);
                if u == 0 {
                    break;
                }
                units.push(u);
                idx += 1;
            }
            assert_eq!(
                String::from_utf16_lossy(&units),
                ShellSandboxState::resolve_known_folder_guid(&FOLDERID_ROAMING_APPDATA).unwrap()
            );
            os.com.task_mem_free(name_ptr.cast(), None);
            assert_eq!(release(item), 0);
            assert_eq!(os.cli_batch12_ext.live_shell_item_count(), 0);

            // 3. ICMPv4 & ICMPv6 loopback echo + offline timeout
            let h4 = hle_icmp_create_file();
            let h6 = hle_icmp6_create_file();
            assert_eq!(os.cli_batch12_ext.active_icmp_handle_count(), 2);
            let payload = *b"ping";
            let mut reply4 = [0u8; size_of::<IcmpEchoReply>() + 8];
            let count = hle_icmp_send_echo(
                h4,
                0x0100_007F,
                payload.as_ptr(),
                4,
                ptr::null(),
                reply4.as_mut_ptr(),
                reply4.len() as u32,
                100,
            );
            assert_eq!(count, 1);
            let parsed4 = ptr::read_unaligned(reply4.as_ptr().cast::<IcmpEchoReply>());
            assert_eq!(parsed4.status, 0);
            assert_eq!(parsed4.data_size, 4);

            // Non-loopback times out cleanly in sandbox
            assert_eq!(
                hle_icmp_send_echo(
                    h4,
                    0x0808_0808,
                    payload.as_ptr(),
                    4,
                    ptr::null(),
                    reply4.as_mut_ptr(),
                    reply4.len() as u32,
                    100,
                ),
                0
            );
            assert_eq!(os.cli_batch12_ext.last_error(), IP_REQ_TIMED_OUT);

            let mut dst6 = [0u8; 28];
            dst6[0] = 23; // AF_INET6
            dst6[23] = 1; // ::1
            let mut reply6 = [0u8; size_of::<Icmpv6EchoReply>() + 8];
            assert_eq!(
                hle_icmp6_send_echo2(
                    h6,
                    0,
                    0,
                    0,
                    dst6.as_ptr(),
                    dst6.as_ptr(),
                    payload.as_ptr(),
                    4,
                    ptr::null(),
                    reply6.as_mut_ptr(),
                    reply6.len() as u32,
                    100,
                ),
                1
            );
            assert_eq!(hle_icmp_close_handle(h4), 1);
            assert_eq!(hle_icmp_close_handle(h6), 1);
            assert_eq!(os.cli_batch12_ext.active_icmp_handle_count(), 0);
        }

        os.cli_batch12_ext.reset();
        os.cli_batch_ext.reset();
    }
}
