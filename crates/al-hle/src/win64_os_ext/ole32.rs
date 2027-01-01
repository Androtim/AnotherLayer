//! Pure-Rust COM / WinRT lifecycle, tracked `CoTaskMem*`, GUID formatting,
//! `PropVariantClear`, and `CoCreateInstance` shims (`ole32.dll` / `combase.dll`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/

use super::bcrypt::fill_os_csprng;
use super::{
    default_os_ext, is_canonical_user_ptr, read_guid_unaligned, write_guid_unaligned,
    CLASS_E_NOAGGREGATION, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER,
    REGDB_E_CLASSNOTREG, RPC_E_CHANGED_MODE, S_FALSE, S_OK,
};
use crate::d3d12_com::Guid;
use al_core::{FlightRecorder, HleCallDisposition};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const OLE32_DLL: &str = "ole32.dll";
const COMBASE_DLL: &str = "combase.dll";

/// `COINIT_MULTITHREADED` (`0x0`).
pub const COINIT_MULTITHREADED: u32 = 0x0;
/// `COINIT_APARTMENTTHREADED` (`0x2`).
pub const COINIT_APARTMENTTHREADED: u32 = 0x2;
/// `COINIT_DISABLE_OLE1DDE` (`0x4`).
pub const COINIT_DISABLE_OLE1DDE: u32 = 0x4;
/// `COINIT_SPEED_OVER_MEMORY` (`0x8`).
pub const COINIT_SPEED_OVER_MEMORY: u32 = 0x8;

/// `RO_INIT_SINGLETHREADED` (`0`).
pub const RO_INIT_SINGLETHREADED: u32 = 0;
/// `RO_INIT_MULTITHREADED` (`1`).
pub const RO_INIT_MULTITHREADED: u32 = 1;

/// Well-known `CLSID_GlobalOptions` (`{0000034B-0000-0000-C000-000000000046}`).
pub const CLSID_GLOBAL_OPTIONS: Guid =
    Guid::new(0x0000_034B, 0x0000, 0x0000, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);

const VT_LPSTR: u16 = 30;
const VT_LPWSTR: u16 = 31;
const VT_BLOB: u16 = 65;
const VT_VECTOR_LPWSTR: u16 = 0x101F;

const TASK_MEM_ALIGN: usize = 16;

/// Hard upper bound on a single `CoTaskMemAlloc` / `CoTaskMemRealloc` request (64 MiB).
pub const MAX_TASK_MEM_ALLOC_BYTES: usize = 64 * 1024 * 1024;
/// Hard upper bound on simultaneous live `CoTaskMem` allocations.
pub const MAX_TASK_MEM_ALLOCS: usize = 65_536;
/// Hard upper bound on simultaneous `CoIncrementMTAUsage` cookies.
pub const MAX_MTA_COOKIES: usize = 65_536;

#[derive(Debug, Clone, Copy)]
struct TaskMemAlloc {
    ptr: NonNull<u8>,
    layout: Layout,
    requested_size: usize,
}

// SAFETY: Allocations are heap-owned raw byte blocks protected behind `Mutex` and
// never aliased across threads without caller synchronization.
unsafe impl Send for TaskMemAlloc {}

#[derive(Debug, Default, Clone, Copy)]
struct ThreadApartmentState {
    com_depth: u32,
    com_is_sta: Option<bool>,
    ro_depth: u32,
    ro_is_sta: Option<bool>,
}

thread_local! {
    static TLS_APARTMENT: RefCell<ThreadApartmentState> = const {
        RefCell::new(ThreadApartmentState {
            com_depth: 0,
            com_is_sta: None,
            ro_depth: 0,
            ro_is_sta: None,
        })
    };
}

/// Thread-safe COM / WinRT runtime state and tracked `CoTaskMem` heap allocator.
#[derive(Debug)]
pub struct ComRuntimeState {
    allocations: Mutex<BTreeMap<usize, TaskMemAlloc>>,
    mta_cookies: Mutex<BTreeSet<usize>>,
    next_mta_cookie: AtomicU64,
    total_allocated_bytes: AtomicU64,
    init_calls: AtomicU64,
    uninit_calls: AtomicU64,
}

impl Default for ComRuntimeState {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ComRuntimeState {
    fn drop(&mut self) {
        let map = std::mem::take(
            &mut *self
                .allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (_, entry) in map {
            // SAFETY: Each entry was allocated with `alloc_zeroed(entry.layout)` and not yet freed.
            unsafe {
                dealloc(entry.ptr.as_ptr(), entry.layout);
            }
        }
    }
}

impl ComRuntimeState {
    /// Creates an isolated COM runtime state with an empty `CoTaskMem` table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            allocations: Mutex::new(BTreeMap::new()),
            mta_cookies: Mutex::new(BTreeSet::new()),
            next_mta_cookie: AtomicU64::new(0x4D54_0001),
            total_allocated_bytes: AtomicU64::new(0),
            init_calls: AtomicU64::new(0),
            uninit_calls: AtomicU64::new(0),
        }
    }

    /// Number of currently live `CoTaskMemAlloc` blocks.
    #[must_use]
    pub fn active_alloc_count(&self) -> usize {
        self.allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Total requested bytes across currently live `CoTaskMemAlloc` blocks.
    #[must_use]
    pub fn active_alloc_bytes(&self) -> u64 {
        self.total_allocated_bytes.load(Ordering::Acquire)
    }

    /// Checks whether `ptr` is currently tracked in the `CoTaskMem` allocation table.
    #[must_use]
    pub fn is_tracked_ptr(&self, ptr: *const c_void) -> bool {
        if ptr.is_null() {
            return false;
        }
        self.allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(ptr as usize))
    }

    /// Returns the requested size of a tracked `CoTaskMem` allocation, or `None` if unknown.
    #[must_use]
    pub fn task_mem_size(&self, ptr: *const c_void) -> Option<usize> {
        if ptr.is_null() {
            return None;
        }
        self.allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(ptr as usize))
            .map(|entry| entry.requested_size)
    }

    /// Initializes COM on the current thread (`CoInitializeEx`).
    pub fn co_initialize_ex(
        &self,
        pv_reserved: *mut c_void,
        dw_co_init: u32,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if !pv_reserved.is_null() || (dw_co_init & !0xF) != 0 {
            return E_INVALIDARG;
        }
        let want_sta = (dw_co_init & COINIT_APARTMENTTHREADED) != 0;
        let hr = TLS_APARTMENT.with(|cell| {
            let mut st = cell.borrow_mut();
            match st.com_is_sta {
                None => {
                    st.com_is_sta = Some(want_sta);
                    st.com_depth = 1;
                    S_OK
                }
                Some(cur_sta) if cur_sta == want_sta => {
                    st.com_depth = st.com_depth.saturating_add(1);
                    S_FALSE
                }
                Some(_) => RPC_E_CHANGED_MODE,
            }
        });
        self.init_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "CoInitializeEx", HleCallDisposition::Handled);
        }
        hr
    }

    /// Uninitializes COM on the current thread (`CoUninitialize`).
    pub fn co_uninitialize(&self, recorder: Option<&FlightRecorder>) {
        TLS_APARTMENT.with(|cell| {
            let mut st = cell.borrow_mut();
            if st.com_depth > 1 {
                st.com_depth -= 1;
            } else {
                st.com_depth = 0;
                st.com_is_sta = None;
            }
        });
        self.uninit_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "CoUninitialize", HleCallDisposition::Handled);
        }
    }

    /// Initializes the Windows Runtime on the current thread (`RoInitialize`).
    pub fn ro_initialize(&self, init_type: u32, recorder: Option<&FlightRecorder>) -> i32 {
        let want_sta = match init_type {
            RO_INIT_SINGLETHREADED => true,
            RO_INIT_MULTITHREADED => false,
            _ => return E_INVALIDARG,
        };
        let hr = TLS_APARTMENT.with(|cell| {
            let mut st = cell.borrow_mut();
            if let Some(com_sta) = st.com_is_sta {
                if com_sta != want_sta {
                    return RPC_E_CHANGED_MODE;
                }
            }
            match st.ro_is_sta {
                None => {
                    st.ro_is_sta = Some(want_sta);
                    st.ro_depth = 1;
                    S_OK
                }
                Some(cur_sta) if cur_sta == want_sta => {
                    st.ro_depth = st.ro_depth.saturating_add(1);
                    S_FALSE
                }
                Some(_) => RPC_E_CHANGED_MODE,
            }
        });
        if let Some(rec) = recorder {
            rec.record_hle_call(COMBASE_DLL, "RoInitialize", HleCallDisposition::Handled);
        }
        hr
    }

    /// Uninitializes the Windows Runtime on the current thread (`RoUninitialize`).
    pub fn ro_uninitialize(&self, recorder: Option<&FlightRecorder>) {
        TLS_APARTMENT.with(|cell| {
            let mut st = cell.borrow_mut();
            if st.ro_depth > 1 {
                st.ro_depth -= 1;
            } else {
                st.ro_depth = 0;
                st.ro_is_sta = None;
            }
        });
        if let Some(rec) = recorder {
            rec.record_hle_call(COMBASE_DLL, "RoUninitialize", HleCallDisposition::Handled);
        }
    }

    /// Allocates `cb` bytes via the tracked 16-byte aligned COM task allocator.
    pub fn task_mem_alloc(&self, cb: usize, recorder: Option<&FlightRecorder>) -> *mut c_void {
        if cb > MAX_TASK_MEM_ALLOC_BYTES {
            return std::ptr::null_mut();
        }
        {
            let allocs = self
                .allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if allocs.len() >= MAX_TASK_MEM_ALLOCS {
                return std::ptr::null_mut();
            }
        }
        let alloc_bytes = cb.max(1);
        let Ok(layout) = Layout::from_size_align(alloc_bytes, TASK_MEM_ALIGN) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `layout.size() >= 1` and alignment is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return std::ptr::null_mut();
        };
        self.allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                raw as usize,
                TaskMemAlloc {
                    ptr,
                    layout,
                    requested_size: cb,
                },
            );
        self.total_allocated_bytes
            .fetch_add(cb as u64, Ordering::AcqRel);
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "CoTaskMemAlloc", HleCallDisposition::Handled);
        }
        raw.cast::<c_void>()
    }

    /// Reallocates an existing `CoTaskMem` block cleanly per Win32 `CoTaskMemRealloc` semantics.
    pub fn task_mem_realloc(
        &self,
        pv: *mut c_void,
        cb: usize,
        recorder: Option<&FlightRecorder>,
    ) -> *mut c_void {
        if pv.is_null() {
            return self.task_mem_alloc(cb, recorder);
        }
        if cb == 0 {
            self.task_mem_free(pv, recorder);
            return std::ptr::null_mut();
        }
        if cb > MAX_TASK_MEM_ALLOC_BYTES {
            return std::ptr::null_mut();
        }
        let old = self
            .allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(pv as usize));
        let Some(old) = old else {
            return std::ptr::null_mut();
        };
        let Ok(new_layout) = Layout::from_size_align(cb.max(1), TASK_MEM_ALIGN) else {
            self.allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(old.ptr.as_ptr() as usize, old);
            return std::ptr::null_mut();
        };
        // SAFETY: `new_layout` is valid and non-zero.
        let new_raw = unsafe { alloc_zeroed(new_layout) };
        let Some(new_ptr) = NonNull::new(new_raw) else {
            self.allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(old.ptr.as_ptr() as usize, old);
            return std::ptr::null_mut();
        };
        let copy_len = old.requested_size.min(cb);
        if copy_len > 0 {
            // SAFETY: Both `old.ptr` and `new_raw` are distinct valid allocations of at least `copy_len`.
            unsafe {
                std::ptr::copy_nonoverlapping(old.ptr.as_ptr(), new_raw, copy_len);
            }
        }
        // SAFETY: `old.ptr` was allocated with `old.layout`.
        unsafe {
            dealloc(old.ptr.as_ptr(), old.layout);
        }
        self.total_allocated_bytes
            .fetch_sub(old.requested_size as u64, Ordering::AcqRel);
        self.total_allocated_bytes
            .fetch_add(cb as u64, Ordering::AcqRel);
        self.allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                new_raw as usize,
                TaskMemAlloc {
                    ptr: new_ptr,
                    layout: new_layout,
                    requested_size: cb,
                },
            );
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "CoTaskMemRealloc", HleCallDisposition::Handled);
        }
        new_raw.cast::<c_void>()
    }

    /// Frees a `CoTaskMem` block if non-null and tracked.
    pub fn task_mem_free(&self, pv: *mut c_void, recorder: Option<&FlightRecorder>) {
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "CoTaskMemFree", HleCallDisposition::Handled);
        }
        if pv.is_null() {
            return;
        }
        let removed = self
            .allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(pv as usize));
        if let Some(entry) = removed {
            self.total_allocated_bytes
                .fetch_sub(entry.requested_size as u64, Ordering::AcqRel);
            // SAFETY: `entry.ptr` was allocated with `entry.layout` and just removed from map.
            unsafe {
                dealloc(entry.ptr.as_ptr(), entry.layout);
            }
        }
    }

    /// Allocates a NUL-terminated UTF-16LE string inside the tracked `CoTaskMem` heap.
    pub fn alloc_wide_string(&self, s: &str, recorder: Option<&FlightRecorder>) -> *mut u16 {
        let units: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
        let byte_len = units.len() * 2;
        let ptr = self.task_mem_alloc(byte_len, recorder).cast::<u16>();
        if !ptr.is_null() {
            // SAFETY: `ptr` points to `byte_len` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len());
            }
        }
        ptr
    }

    /// Generates an RFC 4122 Version 4 GUID using the OS CSPRNG (`CoCreateGuid`).
    pub fn create_guid(&self, recorder: Option<&FlightRecorder>) -> Result<Guid, i32> {
        let mut raw = [0u8; 16];
        if fill_os_csprng(&mut raw).is_err() {
            return Err(super::E_FAIL);
        }
        raw[7] = (raw[7] & 0x0F) | 0x40; // Version 4 (high nibble of little-endian data3)
        raw[8] = (raw[8] & 0x3F) | 0x80; // RFC 4122 variant
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "CoCreateGuid", HleCallDisposition::Handled);
        }
        Ok(Guid::new(
            u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            u16::from_le_bytes([raw[4], raw[5]]),
            u16::from_le_bytes([raw[6], raw[7]]),
            [
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ],
        ))
    }

    /// Formats `guid` into `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}` (`StringFromGUID2`).
    #[must_use]
    pub fn format_guid(guid: &Guid) -> String {
        format!(
            "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
            guid.data1,
            guid.data2,
            guid.data3,
            guid.data4[0],
            guid.data4[1],
            guid.data4[2],
            guid.data4[3],
            guid.data4[4],
            guid.data4[5],
            guid.data4[6],
            guid.data4[7],
        )
    }

    /// Clears a 24-byte Win64 `PROPVARIANT`, freeing tracked `CoTaskMem` payloads if applicable.
    ///
    /// # Safety
    /// If non-null, `pvar` must point to 24 readable/writable bytes of `PROPVARIANT`.
    pub unsafe fn prop_variant_clear(
        &self,
        pvar: *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "PropVariantClear", HleCallDisposition::Handled);
        }
        if pvar.is_null() {
            return S_OK;
        }
        if !is_canonical_user_ptr(pvar as usize) {
            return E_INVALIDARG;
        }
        let base = pvar.cast::<u8>();
        let vt = unsafe { u16::from_le_bytes([*base, *base.add(1)]) };
        match vt {
            VT_LPSTR | VT_LPWSTR => {
                let ptr_val = unsafe { std::ptr::read_unaligned(base.add(8).cast::<usize>()) };
                if ptr_val != 0 {
                    self.task_mem_free(ptr_val as *mut c_void, None);
                }
            }
            VT_BLOB => {
                let ptr_val = unsafe { std::ptr::read_unaligned(base.add(16).cast::<usize>()) };
                if ptr_val != 0 {
                    self.task_mem_free(ptr_val as *mut c_void, None);
                }
            }
            VT_VECTOR_LPWSTR => {
                let c_elems =
                    unsafe { std::ptr::read_unaligned(base.add(8).cast::<u32>()) } as usize;
                let p_elems = unsafe { std::ptr::read_unaligned(base.add(16).cast::<usize>()) };
                if is_canonical_user_ptr(p_elems) {
                    let max_elems = self
                        .task_mem_size(p_elems as *const c_void)
                        .map_or(65_536, |bytes| bytes / std::mem::size_of::<*mut c_void>());
                    let bounded = c_elems.min(max_elems).min(65_536);
                    let elem_ptrs = p_elems as *const *mut c_void;
                    for i in 0..bounded {
                        let s_ptr = unsafe { std::ptr::read_unaligned(elem_ptrs.add(i)) };
                        if !s_ptr.is_null() {
                            self.task_mem_free(s_ptr, None);
                        }
                    }
                    self.task_mem_free(p_elems as *mut c_void, None);
                }
            }
            _ => {}
        }
        unsafe {
            std::ptr::write_bytes(base, 0, 24);
        }
        S_OK
    }

    /// Handles `CoCreateInstance`, returning `REGDB_E_CLASSNOTREG` for unknown CLSIDs or
    /// `E_NOINTERFACE` for known system CLSIDs without the requested interface.
    pub fn co_create_instance(
        &self,
        clsid: &Guid,
        p_unk_outer: *mut c_void,
        _riid: &Guid,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if let Some(rec) = recorder {
            rec.record_hle_call(OLE32_DLL, "CoCreateInstance", HleCallDisposition::Handled);
        }
        if !p_unk_outer.is_null() {
            return CLASS_E_NOAGGREGATION;
        }
        if *clsid == CLSID_GLOBAL_OPTIONS {
            return E_NOINTERFACE;
        }
        REGDB_E_CLASSNOTREG
    }

    /// Handles WinRT `RoGetActivationFactory`.
    ///
    /// # Safety
    /// If non-null and in user address space (`>= 0x10000`), `factory` must be writable and `riid`
    /// must point to 16 readable GUID bytes.
    pub unsafe fn ro_get_activation_factory(
        &self,
        activatable_class_id: *mut c_void,
        riid: *const Guid,
        factory: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if is_canonical_user_ptr(factory as usize) {
            // SAFETY: Validated non-null writable guest pointer above.
            unsafe { *factory = std::ptr::null_mut() };
        }
        if let Some(rec) = recorder {
            rec.record_hle_call(
                COMBASE_DLL,
                "RoGetActivationFactory",
                HleCallDisposition::Handled,
            );
        }
        if !is_canonical_user_ptr(factory as usize) {
            return E_POINTER;
        }
        if !is_canonical_user_ptr(activatable_class_id as usize)
            || !is_canonical_user_ptr(riid as usize)
        {
            return E_INVALIDARG;
        }
        // SAFETY: Caller supplies a valid guest `IID` pointer checked above.
        if unsafe { read_guid_unaligned(riid) }.is_none() {
            return E_INVALIDARG;
        }
        REGDB_E_CLASSNOTREG
    }

    /// Handles `CoIncrementMTAUsage`.
    ///
    /// # Safety
    /// If non-null and in user address space (`>= 0x10000`), `p_cookie` must be writable.
    pub unsafe fn co_increment_mta_usage(
        &self,
        p_cookie: *mut *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if let Some(rec) = recorder {
            rec.record_hle_call(
                COMBASE_DLL,
                "CoIncrementMTAUsage",
                HleCallDisposition::Handled,
            );
        }
        if !is_canonical_user_ptr(p_cookie as usize) {
            return E_INVALIDARG;
        }
        let mut cookies = self
            .mta_cookies
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cookies.len() >= MAX_MTA_COOKIES {
            return E_OUTOFMEMORY;
        }
        let cookie = self.next_mta_cookie.fetch_add(1, Ordering::Relaxed) as usize;
        cookies.insert(cookie);
        drop(cookies);
        // SAFETY: Validated non-null writable guest pointer above.
        unsafe { *p_cookie = cookie as *mut c_void };
        S_OK
    }

    /// Handles `CoDecrementMTAUsage`.
    pub fn co_decrement_mta_usage(
        &self,
        cookie: *mut c_void,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if let Some(rec) = recorder {
            rec.record_hle_call(
                COMBASE_DLL,
                "CoDecrementMTAUsage",
                HleCallDisposition::Handled,
            );
        }
        if cookie.is_null() {
            return E_INVALIDARG;
        }
        let removed = self
            .mta_cookies
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(cookie as usize));
        if removed {
            S_OK
        } else {
            E_INVALIDARG
        }
    }
}

// ---- Win64 ABI Exports ----

win64_abi_fn!(hle_co_initialize(pv_reserved: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    ctx.com
        .co_initialize_ex(pv_reserved, COINIT_APARTMENTTHREADED, ctx.recorder())
});

win64_abi_fn!(hle_co_initialize_ex(pv_reserved: *mut c_void, dw_co_init: u32) -> i32 {
    let ctx = default_os_ext();
    ctx.com.co_initialize_ex(pv_reserved, dw_co_init, ctx.recorder())
});

win64_abi_fn!(hle_co_uninitialize() -> () {
    let ctx = default_os_ext();
    ctx.com.co_uninitialize(ctx.recorder());
});

win64_abi_fn!(hle_ro_initialize(init_type: u32) -> i32 {
    let ctx = default_os_ext();
    ctx.com.ro_initialize(init_type, ctx.recorder())
});

win64_abi_fn!(hle_ro_uninitialize() -> () {
    let ctx = default_os_ext();
    ctx.com.ro_uninitialize(ctx.recorder());
});

win64_abi_fn!(hle_ro_get_activation_factory(
    activatable_class_id: *mut c_void,
    riid: *const Guid,
    factory: *mut *mut c_void,
) -> i32 {
    let ctx = default_os_ext();
    unsafe {
        ctx.com
            .ro_get_activation_factory(activatable_class_id, riid, factory, ctx.recorder())
    }
});

win64_abi_fn!(hle_co_increment_mta_usage(p_cookie: *mut *mut c_void) -> i32 {
    let ctx = default_os_ext();
    unsafe { ctx.com.co_increment_mta_usage(p_cookie, ctx.recorder()) }
});

win64_abi_fn!(hle_co_decrement_mta_usage(cookie: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    ctx.com.co_decrement_mta_usage(cookie, ctx.recorder())
});

win64_abi_fn!(hle_co_task_mem_alloc(cb: usize) -> *mut c_void {
    let ctx = default_os_ext();
    ctx.com.task_mem_alloc(cb, ctx.recorder())
});

win64_abi_fn!(hle_co_task_mem_realloc(pv: *mut c_void, cb: usize) -> *mut c_void {
    let ctx = default_os_ext();
    ctx.com.task_mem_realloc(pv, cb, ctx.recorder())
});

win64_abi_fn!(hle_co_task_mem_free(pv: *mut c_void) -> () {
    let ctx = default_os_ext();
    ctx.com.task_mem_free(pv, ctx.recorder());
});

win64_abi_fn!(hle_co_create_guid(pguid: *mut Guid) -> i32 {
    if !is_canonical_user_ptr(pguid as usize) {
        return E_INVALIDARG;
    }
    let ctx = default_os_ext();
    match ctx.com.create_guid(ctx.recorder()) {
        Ok(g) => {
            unsafe { write_guid_unaligned(pguid, g) };
            S_OK
        }
        Err(hr) => hr,
    }
});

win64_abi_fn!(hle_string_from_guid2(
    rguid: *const Guid,
    lpsz: *mut u16,
    cch_max: i32,
) -> i32 {
    if !is_canonical_user_ptr(rguid as usize)
        || !is_canonical_user_ptr(lpsz as usize)
        || cch_max < 39
    {
        return 0;
    }
    let Some(guid) = (unsafe { read_guid_unaligned(rguid) }) else {
        return 0;
    };
    let formatted = ComRuntimeState::format_guid(&guid);
    let units: Vec<u16> = formatted.encode_utf16().chain(std::iter::once(0)).collect();
    if units.len() > cch_max as usize {
        return 0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lpsz, units.len());
    }
    units.len() as i32
});

win64_abi_fn!(hle_prop_variant_clear(pvar: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    unsafe { ctx.com.prop_variant_clear(pvar, ctx.recorder()) }
});

win64_abi_fn!(hle_co_create_instance(
    rclsid: *const Guid,
    p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_canonical_user_ptr(ppv as usize) {
        return E_POINTER;
    }
    unsafe { *ppv = std::ptr::null_mut() };
    let Some(clsid) = (unsafe { read_guid_unaligned(rclsid) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if let Some(hr) =
        unsafe { crate::wic_com::try_co_create_wic_factory(&clsid, p_unk_outer, &iid, ppv) }
    {
        return hr;
    }
    if let Some(hr) = unsafe {
        crate::audio_wasapi::try_co_create_mmdevice_enumerator(&clsid, p_unk_outer, &iid, ppv)
    } {
        return hr;
    }
    if let Some(hr) = unsafe {
        super::gui_apps_batch7::try_co_create_drop_target_helper(&clsid, p_unk_outer, &iid, ppv)
    } {
        return hr;
    }
    if let Some(hr) = unsafe {
        super::dmanip_com::try_co_create_direct_manipulation(&clsid, p_unk_outer, &iid, ppv)
    } {
        return hr;
    }
    let ctx = default_os_ext();
    ctx.com
        .co_create_instance(&clsid, p_unk_outer, &iid, ctx.recorder())
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        ("ole32.dll" | "combase.dll", "CoInitialize") => hle_co_initialize as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoInitializeEx") => {
            hle_co_initialize_ex as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoUninitialize") => {
            hle_co_uninitialize as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "RoInitialize") => hle_ro_initialize as *const () as usize,
        ("ole32.dll" | "combase.dll", "RoUninitialize") => {
            hle_ro_uninitialize as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "RoGetActivationFactory") => {
            hle_ro_get_activation_factory as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoIncrementMTAUsage") => {
            hle_co_increment_mta_usage as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoDecrementMTAUsage") => {
            hle_co_decrement_mta_usage as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoTaskMemAlloc") => {
            hle_co_task_mem_alloc as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoTaskMemRealloc") => {
            hle_co_task_mem_realloc as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoTaskMemFree") => {
            hle_co_task_mem_free as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoCreateGuid") => hle_co_create_guid as *const () as usize,
        ("ole32.dll" | "combase.dll", "StringFromGUID2") => {
            hle_string_from_guid2 as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "PropVariantClear") => {
            hle_prop_variant_clear as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoCreateInstance") => {
            hle_co_create_instance as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}
