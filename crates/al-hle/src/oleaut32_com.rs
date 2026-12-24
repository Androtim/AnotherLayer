//! Built-from-scratch, sandboxed OLE Automation (`oleaut32.dll`) implementation
//! covering:
//! - `BSTR` allocator with exact Win64 4-byte byte-length prefix immediately before
//!   the UTF-16 pointer plus trailing NUL code unit and safe ownership tracking
//! - `SAFEARRAY` (1D and multi-dimensional, exact Win64 `SAFEARRAY` /
//!   `SAFEARRAYBOUND` ABI layout, lock counting, anti-OOM caps, element cleanup,
//!   deep copy, and rightmost-dimension `SafeArrayRedim`)
//! - `VARIANT` (exact 24-byte Win64 ABI layout, `VariantInit`, `VariantClear`,
//!   `VariantCopy`, `VariantCopyInd`, `VariantChangeType`, `VariantChangeTypeEx`,
//!   and `VariantCompare`)
//! - OLE Automation `DATE` helpers (`SystemTimeToVariantTime`,
//!   `VariantTimeToSystemTime`, `DosDateTimeToVariantTime`,
//!   `VariantTimeToDosDateTime`) including leap years and negative pre-1899 dates
//! - Thread-local COM `IErrorInfo` / `ICreateErrorInfo` helpers
//!   (`CreateErrorInfo`, `SetErrorInfo`, `GetErrorInfo`)
//!
//! Written from public Microsoft `oaidl.h` / `oleauto.h` / `wtypes.h` specifications
//! using Rust `std` only and zero external crates.

use crate::d3d12_com::{
    Guid, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK,
};
use crate::win64_os_ext::read_guid_unaligned;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_pointer_width = "64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_pointer_width = "64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX - 0x1000;
const OLEAUT32_ERRINFO_MAGIC: u64 = 0x414C_4F4C_4545_5252;

/// Maximum accepted `BSTR` payload size in bytes (64 MiB).
pub const MAX_BSTR_BYTES: usize = 64 * 1024 * 1024;
/// Maximum accepted `SAFEARRAY` dimension count.
pub const MAX_SAFEARRAY_DIMS: usize = 64;
/// Maximum accepted total element count per `SAFEARRAY`.
pub const MAX_SAFEARRAY_ELEMENTS: usize = 16 * 1024 * 1024;
/// Maximum accepted data buffer size per `SAFEARRAY` (128 MiB).
pub const MAX_SAFEARRAY_BYTES: usize = 128 * 1024 * 1024;
/// Maximum accepted single-element byte size on untracked `SAFEARRAY`s (64 KiB).
const MAX_SAFEARRAY_ELEMENT_BYTES: usize = 64 * 1024;
/// Maximum `VT_BYREF` indirection hops allowed in `VariantCopyInd` / conversions.
const MAX_BYREF_DEPTH: usize = 16;
/// Maximum nesting depth for recursive `SAFEARRAY(VT_VARIANT)` / `VARIANT(VT_ARRAY)` graphs.
const MAX_VARIANT_NEST_DEPTH: usize = 16;

// ---- HRESULT & Comparison Constants (`winerror.h` / `oleauto.h`) ----

pub const S_FALSE: i32 = 1;
pub const E_UNEXPECTED: i32 = 0x8000_FFFFu32 as i32;
pub const DISP_E_TYPEMISMATCH: i32 = 0x8002_0005u32 as i32;
pub const DISP_E_BADVARTYPE: i32 = 0x8002_0008u32 as i32;
pub const DISP_E_OVERFLOW: i32 = 0x8002_000Au32 as i32;
pub const DISP_E_BADINDEX: i32 = 0x8002_000Bu32 as i32;
pub const DISP_E_ARRAYISLOCKED: i32 = 0x8002_000Du32 as i32;

pub const VARCMP_LT: i32 = 0;
pub const VARCMP_EQ: i32 = 1;
pub const VARCMP_GT: i32 = 2;
pub const VARCMP_NULL: i32 = 3;

pub const VARIANT_ALPHABOOL: u16 = 0x0002;
pub const NORM_IGNORECASE: u32 = 0x0000_0001;
pub const LOCALE_USER_DEFAULT: u32 = 0x0400;

pub const VARIANT_TRUE: i16 = -1;
pub const VARIANT_FALSE: i16 = 0;

// ---- VARTYPE Constants (`wtypes.h`) ----

pub const VT_EMPTY: u16 = 0;
pub const VT_NULL: u16 = 1;
pub const VT_I2: u16 = 2;
pub const VT_I4: u16 = 3;
pub const VT_R4: u16 = 4;
pub const VT_R8: u16 = 5;
pub const VT_CY: u16 = 6;
pub const VT_DATE: u16 = 7;
pub const VT_BSTR: u16 = 8;
pub const VT_DISPATCH: u16 = 9;
pub const VT_ERROR: u16 = 10;
pub const VT_BOOL: u16 = 11;
pub const VT_VARIANT: u16 = 12;
pub const VT_UNKNOWN: u16 = 13;
pub const VT_DECIMAL: u16 = 14;
pub const VT_I1: u16 = 16;
pub const VT_UI1: u16 = 17;
pub const VT_UI2: u16 = 18;
pub const VT_UI4: u16 = 19;
pub const VT_I8: u16 = 20;
pub const VT_UI8: u16 = 21;
pub const VT_INT: u16 = 22;
pub const VT_UINT: u16 = 23;
pub const VT_ARRAY: u16 = 0x2000;
pub const VT_BYREF: u16 = 0x4000;
pub const VT_TYPEMASK: u16 = 0x0FFF;

// ---- SAFEARRAY Feature Flags (`oaidl.h`) ----

pub const FADF_AUTO: u16 = 0x0001;
pub const FADF_STATIC: u16 = 0x0002;
pub const FADF_EMBEDDED: u16 = 0x0004;
pub const FADF_FIXEDSIZE: u16 = 0x0010;
pub const FADF_RECORD: u16 = 0x0020;
pub const FADF_HAVEIID: u16 = 0x0040;
pub const FADF_HAVEVARTYPE: u16 = 0x0080;
pub const FADF_BSTR: u16 = 0x0100;
pub const FADF_UNKNOWN: u16 = 0x0200;
pub const FADF_DISPATCH: u16 = 0x0400;
pub const FADF_VARIANT: u16 = 0x0800;

// ---- COM IIDs (`oaidl.h`) ----

/// `IID_IErrorInfo` (`1cf2b120-547d-101b-8e65-08002b2bd119`).
pub const IID_IERROR_INFO: Guid = Guid::new(
    0x1cf2_b120,
    0x547d,
    0x101b,
    [0x8e, 0x65, 0x08, 0x00, 0x2b, 0x2b, 0xd1, 0x19],
);

/// `IID_ICreateErrorInfo` (`22f03340-547d-101b-8e65-08002b2bd119`).
pub const IID_ICREATE_ERROR_INFO: Guid = Guid::new(
    0x22f0_3340,
    0x547d,
    0x101b,
    [0x8e, 0x65, 0x08, 0x00, 0x2b, 0x2b, 0xd1, 0x19],
);

/// `IID_IDispatch` (`00020400-0000-0000-c000-000000000046`).
pub const IID_IDISPATCH: Guid = Guid::new(
    0x0002_0400,
    0x0000,
    0x0000,
    [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);

const ZERO_GUID: Guid = Guid::new(0, 0, 0, [0; 8]);

fn guid_to_le_bytes(g: Guid) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&g.data1.to_le_bytes());
    out[4..6].copy_from_slice(&g.data2.to_le_bytes());
    out[6..8].copy_from_slice(&g.data3.to_le_bytes());
    out[8..16].copy_from_slice(&g.data4);
    out
}

// ---- Win64 ABI Structures ----

/// Win64 `SAFEARRAYBOUND` (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SafeArrayBound {
    pub c_elements: u32,
    pub l_lbound: i32,
}

const _: () = assert!(std::mem::size_of::<SafeArrayBound>() == 8);

/// Win64 `SAFEARRAY` header (32 bytes for 1D; additional bounds follow contiguously).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SafeArray {
    pub c_dims: u16,
    pub f_features: u16,
    pub cb_elements: u32,
    pub c_locks: u32,
    pub pv_data: *mut c_void,
    pub rgsabound: [SafeArrayBound; 1],
}

const _: () = assert!(std::mem::size_of::<SafeArray>() == 32);

/// Win64 `VARIANT` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Variant {
    pub vt: u16,
    pub w_reserved1: u16,
    pub w_reserved2: u16,
    pub w_reserved3: u16,
    pub data: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<Variant>() == 24);

/// Win32 `SYSTEMTIME` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemTime {
    pub w_year: u16,
    pub w_month: u16,
    pub w_day_of_week: u16,
    pub w_day: u16,
    pub w_hour: u16,
    pub w_minute: u16,
    pub w_second: u16,
    pub w_milliseconds: u16,
}

const _: () = assert!(std::mem::size_of::<SystemTime>() == 16);

// ---- Pointer & COM Helpers ----

#[inline]
fn is_valid_guest_ptr<T>(p: *const T) -> bool {
    let addr = p as usize;
    !p.is_null() && (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_guest_mut_ptr<T>(p: *mut T) -> bool {
    let addr = p as usize;
    !p.is_null() && (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

/// Invokes `IUnknown::AddRef` through a valid COM vtable pointer.
///
/// # Safety
/// `obj` must point to a valid COM object whose first field points to an
/// `IUnknown` vtable containing at least 3 Win64 function pointers.
unsafe fn com_add_ref(obj: *mut c_void) -> u32 {
    if !is_valid_guest_ptr(obj) {
        return 0;
    }
    let vtbl = unsafe { ptr::read_unaligned(obj.cast::<*const *const c_void>()) };
    if !is_valid_guest_ptr(vtbl) {
        return 0;
    }
    let add_ref_raw = unsafe { ptr::read_unaligned(vtbl.add(1)) };
    if !is_valid_guest_ptr(add_ref_raw) {
        return 0;
    }
    let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(add_ref_raw) };
    unsafe { add_ref(obj) }
}

/// Invokes `IUnknown::Release` through a valid COM vtable pointer.
///
/// # Safety
/// `obj` must point to a valid COM object whose first field points to an
/// `IUnknown` vtable containing at least 3 Win64 function pointers.
unsafe fn com_release(obj: *mut c_void) -> u32 {
    if !is_valid_guest_ptr(obj) {
        return 0;
    }
    let vtbl = unsafe { ptr::read_unaligned(obj.cast::<*const *const c_void>()) };
    if !is_valid_guest_ptr(vtbl) {
        return 0;
    }
    let release_raw = unsafe { ptr::read_unaligned(vtbl.add(2)) };
    if !is_valid_guest_ptr(release_raw) {
        return 0;
    }
    let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(release_raw) };
    unsafe { release(obj) }
}

// ---- Tracked State ----

#[derive(Debug, Clone, Copy)]
struct BstrRecord {
    base_ptr: NonNull<u8>,
    layout: Layout,
    byte_len: u32,
}

// SAFETY: Tracked raw pointers own exclusive heap allocations protected by a `Mutex`.
unsafe impl Send for BstrRecord {}

#[derive(Debug, Clone, Copy)]
struct SafeArrayRecord {
    header_base: NonNull<u8>,
    header_layout: Layout,
    data_alloc: Option<(NonNull<u8>, Layout)>,
    vt: u16,
    c_dims: u16,
    cb_elements: u32,
    total_elements: usize,
    has_iid: bool,
    iid: Guid,
}

// SAFETY: Tracked raw pointers own exclusive heap allocations protected by a `Mutex`.
unsafe impl Send for SafeArrayRecord {}

/// Self-contained state tracker for `oleaut32.dll` `BSTR` and `SAFEARRAY` allocations.
#[derive(Debug, Default)]
pub struct OleAut32State {
    bstrs: Mutex<HashMap<usize, BstrRecord>>,
    safe_arrays: Mutex<HashMap<usize, SafeArrayRecord>>,
}

static GLOBAL_STATE: OnceLock<OleAut32State> = OnceLock::new();

thread_local! {
    static TLS_ERROR_INFO: Cell<usize> = const { Cell::new(0) };
}

/// Returns the global `oleaut32_com` allocation tracker.
#[must_use]
pub fn global_state() -> &'static OleAut32State {
    GLOBAL_STATE.get_or_init(OleAut32State::default)
}

impl OleAut32State {
    /// Creates an empty isolated `OleAut32State` for deterministic unit tests.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of currently live tracked `BSTR` allocations.
    #[must_use]
    pub fn active_bstr_count(&self) -> usize {
        self.bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of currently live tracked `SAFEARRAY` allocations.
    #[must_use]
    pub fn active_safe_array_count(&self) -> usize {
        self.safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    // ---- BSTR Implementation ----

    /// Allocates a `BSTR` from raw byte slice with exact `byte_len` prefix and trailing `0x0000`.
    pub fn alloc_bstr_bytes(&self, bytes: &[u8]) -> *mut u16 {
        let len = bytes.len();
        if len > MAX_BSTR_BYTES {
            return ptr::null_mut();
        }
        let Ok(len_u32) = u32::try_from(len) else {
            return ptr::null_mut();
        };
        // Reserve 8-byte header (`[0..4] = 0, [4..8] = byte_len LE`) so returned pointer
        // is 8-byte aligned and `((u32*)bstr)[-1]` holds the exact Win32 byte length.
        let Some(total) = 8usize.checked_add(len).and_then(|v| v.checked_add(2)) else {
            return ptr::null_mut();
        };
        let Ok(layout) = Layout::from_size_align(total, 8) else {
            return ptr::null_mut();
        };
        // SAFETY: `layout.size() >= 10` and non-zero.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(base_ptr) = NonNull::new(raw) else {
            return ptr::null_mut();
        };
        // SAFETY: `raw` covers `total` zeroed writable bytes.
        let bstr = unsafe {
            ptr::copy_nonoverlapping(len_u32.to_le_bytes().as_ptr(), raw.add(4), 4);
            let dst = raw.add(8);
            if !bytes.is_empty() {
                ptr::copy_nonoverlapping(bytes.as_ptr(), dst, len);
            }
            *dst.add(len) = 0;
            *dst.add(len + 1) = 0;
            dst.cast::<u16>()
        };
        self.bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                bstr as usize,
                BstrRecord {
                    base_ptr,
                    layout,
                    byte_len: len_u32,
                },
            );
        bstr
    }

    /// Allocates a `BSTR` from UTF-16LE code units.
    pub fn alloc_bstr_utf16(&self, units: &[u16]) -> *mut u16 {
        let Some(byte_len) = units.len().checked_mul(2) else {
            return ptr::null_mut();
        };
        if byte_len > MAX_BSTR_BYTES {
            return ptr::null_mut();
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for &u in units {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        self.alloc_bstr_bytes(&bytes)
    }

    /// Allocates a `BSTR` from a Rust UTF-8 string slice.
    pub fn alloc_bstr_str(&self, s: &str) -> *mut u16 {
        let units: Vec<u16> = s.encode_utf16().collect();
        self.alloc_bstr_utf16(&units)
    }

    /// `SysAllocString`: allocates a `BSTR` from a NUL-terminated UTF-16LE string.
    ///
    /// # Safety
    /// If non-null, `psz` must point to a readable NUL-terminated UTF-16LE string.
    pub unsafe fn sys_alloc_string(&self, psz: *const u16) -> *mut u16 {
        if !is_valid_guest_ptr(psz) {
            return ptr::null_mut();
        }
        let max_units = MAX_BSTR_BYTES / 2;
        let mut units = Vec::new();
        for i in 0..max_units {
            // SAFETY: Caller supplies a NUL-terminated UTF-16LE buffer.
            let ch = unsafe { ptr::read_unaligned(psz.add(i)) };
            if ch == 0 {
                break;
            }
            units.push(ch);
        }
        self.alloc_bstr_utf16(&units)
    }

    /// `SysAllocStringLen`: allocates a `BSTR` of `ui` UTF-16 code units (preserving embedded NULs).
    ///
    /// # Safety
    /// If `str_in` is non-null and `ui > 0`, it must be readable for at least `ui` UTF-16 units.
    pub unsafe fn sys_alloc_string_len(&self, str_in: *const u16, ui: u32) -> *mut u16 {
        if !str_in.is_null() && !is_valid_guest_ptr(str_in) {
            return ptr::null_mut();
        }
        let count = ui as usize;
        let Some(byte_len) = count.checked_mul(2) else {
            return ptr::null_mut();
        };
        if byte_len > MAX_BSTR_BYTES {
            return ptr::null_mut();
        }
        let Some(total) = 8usize.checked_add(byte_len).and_then(|v| v.checked_add(2)) else {
            return ptr::null_mut();
        };
        let Ok(layout) = Layout::from_size_align(total, 8) else {
            return ptr::null_mut();
        };
        // SAFETY: `total >= 10`.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(base_ptr) = NonNull::new(raw) else {
            return ptr::null_mut();
        };
        let len_u32 = byte_len as u32;
        // SAFETY: `raw` points to `total` zeroed writable bytes.
        let bstr = unsafe {
            ptr::copy_nonoverlapping(len_u32.to_le_bytes().as_ptr(), raw.add(4), 4);
            let dst = raw.add(8).cast::<u16>();
            if count > 0 && is_valid_guest_ptr(str_in) {
                ptr::copy_nonoverlapping(str_in.cast::<u8>(), dst.cast::<u8>(), byte_len);
            }
            *dst.add(count) = 0;
            dst
        };
        self.bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                bstr as usize,
                BstrRecord {
                    base_ptr,
                    layout,
                    byte_len: len_u32,
                },
            );
        bstr
    }

    /// `SysAllocStringByteLen`: allocates a `BSTR` of `len` raw bytes plus 2 trailing NUL bytes.
    ///
    /// # Safety
    /// If `psz` is non-null and `len > 0`, it must be readable for at least `len` bytes.
    pub unsafe fn sys_alloc_string_byte_len(&self, psz: *const u8, len: u32) -> *mut u16 {
        if !psz.is_null() && !is_valid_guest_ptr(psz) {
            return ptr::null_mut();
        }
        let count = len as usize;
        if count > MAX_BSTR_BYTES {
            return ptr::null_mut();
        }
        let Some(total) = 8usize.checked_add(count).and_then(|v| v.checked_add(2)) else {
            return ptr::null_mut();
        };
        let Ok(layout) = Layout::from_size_align(total, 8) else {
            return ptr::null_mut();
        };
        // SAFETY: `total >= 10`.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(base_ptr) = NonNull::new(raw) else {
            return ptr::null_mut();
        };
        // SAFETY: `raw` points to `total` zeroed writable bytes.
        let bstr = unsafe {
            ptr::copy_nonoverlapping(len.to_le_bytes().as_ptr(), raw.add(4), 4);
            let dst = raw.add(8);
            if count > 0 && is_valid_guest_ptr(psz) {
                ptr::copy_nonoverlapping(psz, dst, count);
            }
            *dst.add(count) = 0;
            *dst.add(count + 1) = 0;
            dst.cast::<u16>()
        };
        self.bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                bstr as usize,
                BstrRecord {
                    base_ptr,
                    layout,
                    byte_len: len,
                },
            );
        bstr
    }

    /// `SysFreeString`: safely frees a tracked `BSTR`; ignores null, double-free, or unknown pointers.
    pub fn sys_free_string(&self, bstr: *mut u16) {
        if bstr.is_null() {
            return;
        }
        let removed = self
            .bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(bstr as usize));
        if let Some(rec) = removed {
            // SAFETY: `rec.base_ptr` was allocated with `alloc_zeroed(rec.layout)` and removed once.
            unsafe { dealloc(rec.base_ptr.as_ptr(), rec.layout) };
        }
    }

    /// `SysStringByteLen`: returns the exact byte length of a tracked `BSTR`.
    #[must_use]
    pub fn sys_string_byte_len(&self, bstr: *const u16) -> u32 {
        if !is_valid_guest_ptr(bstr) {
            return 0;
        }
        self.bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(bstr as usize))
            .map_or(0, |r| r.byte_len)
    }

    /// `SysStringLen`: returns the UTF-16 code unit count of a tracked `BSTR`.
    #[must_use]
    pub fn sys_string_len(&self, bstr: *const u16) -> u32 {
        self.sys_string_byte_len(bstr) / 2
    }

    /// Duplicates a `BSTR` preserving its exact byte length and embedded NUL bytes.
    ///
    /// # Safety
    /// If non-null, `bstr` must be a valid `BSTR` (either tracked here or carrying a valid
    /// NUL-terminated UTF-16LE buffer).
    pub unsafe fn dup_bstr(&self, bstr: *const u16) -> *mut u16 {
        if bstr.is_null() {
            return ptr::null_mut();
        }
        if !is_valid_guest_ptr(bstr) {
            return ptr::null_mut();
        }
        let tracked_len = self
            .bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(bstr as usize))
            .map(|r| r.byte_len);
        if let Some(byte_len) = tracked_len {
            // SAFETY: Tracked allocation is readable for `byte_len` bytes.
            return unsafe { self.sys_alloc_string_byte_len(bstr.cast::<u8>(), byte_len) };
        }
        unsafe { self.sys_alloc_string(bstr) }
    }

    /// Reads a `BSTR` into a Rust `String` (lossy UTF-16 decoding).
    ///
    /// # Safety
    /// If non-null, `bstr` must be readable.
    unsafe fn read_bstr_string(&self, bstr: *const u16) -> String {
        if !is_valid_guest_ptr(bstr) {
            return String::new();
        }
        let tracked_len = self
            .bstrs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(bstr as usize))
            .map(|r| r.byte_len);
        let units = if let Some(byte_len) = tracked_len {
            let count = (byte_len / 2) as usize;
            let mut buf = Vec::with_capacity(count);
            for i in 0..count {
                buf.push(unsafe { ptr::read_unaligned(bstr.add(i)) });
            }
            buf
        } else {
            let mut buf = Vec::new();
            for i in 0..(MAX_BSTR_BYTES / 2) {
                let ch = unsafe { ptr::read_unaligned(bstr.add(i)) };
                if ch == 0 {
                    break;
                }
                buf.push(ch);
            }
            buf
        };
        String::from_utf16_lossy(&units)
    }

    /// `SysReAllocString`: replaces `*pbstr` with a copy of `psz` (or clears if `psz` is null).
    ///
    /// # Safety
    /// `pbstr` must be writable for one pointer; `psz`, if non-null, must be a readable
    /// NUL-terminated UTF-16LE string.
    pub unsafe fn sys_realloc_string(&self, pbstr: *mut *mut u16, psz: *const u16) -> i32 {
        if !is_valid_guest_mut_ptr(pbstr) {
            return 0;
        }
        if !psz.is_null() && !is_valid_guest_ptr(psz) {
            return 0;
        }
        let old = unsafe { ptr::read_unaligned(pbstr) };
        if psz.is_null() {
            self.sys_free_string(old);
            unsafe { ptr::write_unaligned(pbstr, ptr::null_mut()) };
            return 1;
        }
        if !is_valid_guest_ptr(psz) {
            return 0;
        }
        // Copy source before freeing old so aliasing `psz == old` is safe.
        let new_bstr = unsafe { self.sys_alloc_string(psz) };
        if new_bstr.is_null() {
            return 0;
        }
        self.sys_free_string(old);
        unsafe { ptr::write_unaligned(pbstr, new_bstr) };
        1
    }

    /// `SysReAllocStringLen`: resizes/replaces `*pbstr` to `cch` UTF-16 code units.
    ///
    /// # Safety
    /// `pbstr` must be writable for one pointer; if `psz` is non-null and `cch > 0`, it must
    /// be readable for at least `min(cch, old_len)` units when aliasing `*pbstr`, or `cch` units.
    pub unsafe fn sys_realloc_string_len(
        &self,
        pbstr: *mut *mut u16,
        psz: *const u16,
        cch: u32,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(pbstr) {
            return 0;
        }
        if !psz.is_null() && !is_valid_guest_ptr(psz) {
            return 0;
        }
        let old = unsafe { ptr::read_unaligned(pbstr) };
        let count = cch as usize;
        let Some(byte_len) = count.checked_mul(2) else {
            return 0;
        };
        if byte_len > MAX_BSTR_BYTES {
            return 0;
        }
        let new_bstr = if !psz.is_null() && ptr::eq(psz, old) {
            // In-place resize: copy only `min(old_units, count)` so we never read past old buffer.
            let old_units = self.sys_string_len(old) as usize;
            let copy_units = old_units.min(count);
            let allocated = unsafe { self.sys_alloc_string_len(ptr::null(), cch) };
            if allocated.is_null() {
                return 0;
            }
            if copy_units > 0 {
                unsafe {
                    ptr::copy_nonoverlapping(old, allocated, copy_units);
                }
            }
            allocated
        } else {
            unsafe { self.sys_alloc_string_len(psz, cch) }
        };
        if new_bstr.is_null() {
            return 0;
        }
        self.sys_free_string(old);
        unsafe { ptr::write_unaligned(pbstr, new_bstr) };
        1
    }

    // ---- SAFEARRAY Implementation ----

    /// `SafeArrayCreate`: creates a 1D or multi-dimensional `SAFEARRAY`.
    ///
    /// Per Microsoft `SafeArrayCreate` specification, the caller passes `rgsabound` with
    /// the leftmost dimension at index `0` and the rightmost dimension at `c_dims - 1`.
    /// Inside `psa->rgsabound`, they are stored reversed (`psa->rgsabound[0]` = rightmost).
    ///
    /// # Safety
    /// If `c_dims > 0`, `rgsabound` must be readable for `c_dims` `SafeArrayBound` structs.
    pub unsafe fn safe_array_create(
        &self,
        vt: u16,
        c_dims: u32,
        rgsabound: *const SafeArrayBound,
    ) -> *mut SafeArray {
        unsafe { self.safe_array_create_ex(vt, c_dims, rgsabound, ptr::null()) }
    }

    /// `SafeArrayCreateVector`: creates a 1D `SAFEARRAY` starting at `l_lbound`.
    pub fn safe_array_create_vector(
        &self,
        vt: u16,
        l_lbound: i32,
        c_elements: u32,
    ) -> *mut SafeArray {
        let bound = SafeArrayBound {
            c_elements,
            l_lbound,
        };
        unsafe { self.safe_array_create_ex(vt, 1, &bound, ptr::null()) }
    }

    /// `SafeArrayCreateEx`: creates a `SAFEARRAY` with optional `IID` in `pv_extra`.
    ///
    /// # Safety
    /// If `c_dims > 0`, `rgsabound` must be readable for `c_dims` entries. If `vt` is
    /// `VT_UNKNOWN` or `VT_DISPATCH` and `pv_extra` is non-null, it must point to a 16-byte `GUID`.
    pub unsafe fn safe_array_create_ex(
        &self,
        vt: u16,
        c_dims: u32,
        rgsabound: *const SafeArrayBound,
        pv_extra: *const c_void,
    ) -> *mut SafeArray {
        let dims = c_dims as usize;
        if dims == 0 || dims > MAX_SAFEARRAY_DIMS || !is_valid_guest_ptr(rgsabound) {
            return ptr::null_mut();
        }
        let Some((cb_elements, mut f_features)) = safe_array_vt_layout(vt) else {
            return ptr::null_mut();
        };

        // Read caller bounds (leftmost at 0, rightmost at dims - 1) and reverse into Win64 order.
        let mut stored_bounds = Vec::with_capacity(dims);
        for i in 0..dims {
            stored_bounds.push(unsafe { ptr::read_unaligned(rgsabound.add(dims - 1 - i)) });
        }

        let mut total_elements: usize = 1;
        for b in &stored_bounds {
            if (b.c_elements as usize) > MAX_SAFEARRAY_ELEMENTS {
                return ptr::null_mut();
            }
            let Some(prod) = total_elements.checked_mul(b.c_elements as usize) else {
                return ptr::null_mut();
            };
            if prod > MAX_SAFEARRAY_ELEMENTS {
                return ptr::null_mut();
            }
            total_elements = prod;
        }
        let Some(total_bytes) = total_elements.checked_mul(cb_elements as usize) else {
            return ptr::null_mut();
        };
        if total_bytes > MAX_SAFEARRAY_BYTES {
            return ptr::null_mut();
        }

        let mut has_iid = false;
        let mut iid = ZERO_GUID;
        if matches!(vt, VT_UNKNOWN | VT_DISPATCH) && is_valid_guest_ptr(pv_extra) {
            if let Some(parsed) = unsafe { read_guid_unaligned(pv_extra.cast::<Guid>()) } {
                iid = parsed;
                has_iid = true;
                f_features |= FADF_HAVEIID;
            } else {
                f_features |= FADF_HAVEVARTYPE;
            }
        } else {
            f_features |= FADF_HAVEVARTYPE;
        }

        let data_alloc = if total_bytes > 0 {
            let Ok(dl) = Layout::from_size_align(total_bytes, 8) else {
                return ptr::null_mut();
            };
            let dp = unsafe { alloc_zeroed(dl) };
            let Some(nn) = NonNull::new(dp) else {
                return ptr::null_mut();
            };
            Some((nn, dl))
        } else {
            None
        };

        // Reserve 16-byte prefix right before `psa` for optional `IID` or `VARTYPE` (`psa - 4`).
        let header_size = 16usize + 24usize + dims * std::mem::size_of::<SafeArrayBound>();
        let Ok(header_layout) = Layout::from_size_align(header_size, 8) else {
            if let Some((dp, dl)) = data_alloc {
                unsafe { dealloc(dp.as_ptr(), dl) };
            }
            return ptr::null_mut();
        };
        let header_raw = unsafe { alloc_zeroed(header_layout) };
        let Some(header_base) = NonNull::new(header_raw) else {
            if let Some((dp, dl)) = data_alloc {
                unsafe { dealloc(dp.as_ptr(), dl) };
            }
            return ptr::null_mut();
        };

        let pv_data = data_alloc.map_or(ptr::null_mut(), |(p, _)| p.as_ptr().cast::<c_void>());
        // SAFETY: `header_raw` holds `16 + 24 + dims * 8` zeroed writable bytes.
        let psa = unsafe {
            if has_iid {
                let iid_bytes = guid_to_le_bytes(iid);
                ptr::copy_nonoverlapping(iid_bytes.as_ptr(), header_raw, 16);
            } else {
                ptr::copy_nonoverlapping(
                    u32::from(vt).to_le_bytes().as_ptr(),
                    header_raw.add(12),
                    4,
                );
            }
            let sa_ptr = header_raw.add(16).cast::<SafeArray>();
            ptr::write(
                sa_ptr,
                SafeArray {
                    c_dims: dims as u16,
                    f_features,
                    cb_elements,
                    c_locks: 0,
                    pv_data,
                    rgsabound: [stored_bounds[0]],
                },
            );
            let bounds_dst = header_raw.add(16 + 24).cast::<SafeArrayBound>();
            for (i, b) in stored_bounds.iter().enumerate() {
                ptr::write_unaligned(bounds_dst.add(i), *b);
            }
            sa_ptr
        };

        self.safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                psa as usize,
                SafeArrayRecord {
                    header_base,
                    header_layout,
                    data_alloc,
                    vt,
                    c_dims: dims as u16,
                    cb_elements,
                    total_elements,
                    has_iid,
                    iid,
                },
            );
        psa
    }

    /// `SafeArrayDestroy`: releases elements and frees a `SAFEARRAY`, refusing if locked.
    ///
    /// # Safety
    /// `psa` must be null or a valid `SAFEARRAY` created by this state.
    pub unsafe fn safe_array_destroy(&self, psa: *mut SafeArray) -> i32 {
        unsafe { self.safe_array_destroy_depth(psa, 0) }
    }

    unsafe fn safe_array_destroy_depth(&self, psa: *mut SafeArray, depth: usize) -> i32 {
        if psa.is_null() {
            return S_OK;
        }
        if !is_valid_guest_mut_ptr(psa) {
            return E_INVALIDARG;
        }
        if depth > MAX_VARIANT_NEST_DEPTH {
            return E_INVALIDARG;
        }
        let rec = {
            let mut map = self
                .safe_arrays
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !map.contains_key(&(psa as usize)) {
                return E_INVALIDARG;
            }
            let c_locks = unsafe { ptr::read_unaligned(&raw const (*psa).c_locks) };
            if c_locks > 0 {
                return DISP_E_ARRAYISLOCKED;
            }
            let Some(r) = map.remove(&(psa as usize)) else {
                return E_INVALIDARG;
            };
            r
        };

        if let Some((dp, dl)) = rec.data_alloc {
            unsafe {
                self.cleanup_safe_array_elements_depth(
                    dp.as_ptr(),
                    rec.vt,
                    0,
                    rec.total_elements,
                    depth,
                )
            };
            unsafe { dealloc(dp.as_ptr(), dl) };
        }
        unsafe { dealloc(rec.header_base.as_ptr(), rec.header_layout) };
        S_OK
    }

    unsafe fn cleanup_safe_array_elements(&self, base: *mut u8, vt: u16, start: usize, end: usize) {
        unsafe { self.cleanup_safe_array_elements_depth(base, vt, start, end, 0) };
    }

    unsafe fn cleanup_safe_array_elements_depth(
        &self,
        base: *mut u8,
        vt: u16,
        start: usize,
        end: usize,
        depth: usize,
    ) {
        match vt {
            VT_BSTR => {
                for i in start..end {
                    let b = unsafe { ptr::read_unaligned(base.cast::<usize>().add(i)) } as *mut u16;
                    if !b.is_null() {
                        self.sys_free_string(b);
                    }
                }
            }
            VT_UNKNOWN | VT_DISPATCH => {
                for i in start..end {
                    let p = unsafe { ptr::read_unaligned(base.cast::<*mut c_void>().add(i)) };
                    if !p.is_null() {
                        unsafe { com_release(p) };
                    }
                }
            }
            VT_VARIANT => {
                for i in start..end {
                    let vp = base.wrapping_add(i * 24).cast::<Variant>();
                    let _ = unsafe { self.variant_clear_depth(vp, depth.saturating_add(1)) };
                }
            }
            _ => {}
        }
    }

    /// `SafeArrayCopy`: deep-copies a `SAFEARRAY` (duplicating `BSTR`s, `AddRef`ing interfaces,
    /// and recursively copying `VARIANT`s).
    ///
    /// # Safety
    /// `ppsa_out` must be writable; `psa`, if non-null, must point to a valid `SAFEARRAY`.
    pub unsafe fn safe_array_copy(
        &self,
        psa: *const SafeArray,
        ppsa_out: *mut *mut SafeArray,
    ) -> i32 {
        unsafe { self.safe_array_copy_depth(psa, ppsa_out, 0) }
    }

    unsafe fn safe_array_copy_depth(
        &self,
        psa: *const SafeArray,
        ppsa_out: *mut *mut SafeArray,
        depth: usize,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(ppsa_out) {
            return E_INVALIDARG;
        }
        unsafe { ptr::write_unaligned(ppsa_out, ptr::null_mut()) };
        if psa.is_null() {
            return S_OK;
        }
        if !is_valid_guest_ptr(psa) || depth > MAX_VARIANT_NEST_DEPTH {
            return E_INVALIDARG;
        }
        let hdr = unsafe { ptr::read_unaligned(psa) };
        let dims = hdr.c_dims as usize;
        if dims == 0 || dims > MAX_SAFEARRAY_DIMS || hdr.cb_elements == 0 {
            return E_INVALIDARG;
        }

        let rec_opt = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(psa as usize))
            .copied();

        if let Some(rec) = rec_opt {
            if hdr.c_dims != rec.c_dims || hdr.cb_elements != rec.cb_elements {
                return E_INVALIDARG;
            }
        }

        let vt = rec_opt
            .map(|r| r.vt)
            .or_else(|| unsafe { infer_safe_array_vartype(psa) })
            .unwrap_or(VT_UI1);

        // Read stored bounds (rightmost first) and convert to `SafeArrayCreateEx` input order (leftmost first).
        let bounds_src = (psa as *const u8).wrapping_add(24).cast::<SafeArrayBound>();
        let mut create_bounds = Vec::with_capacity(dims);
        for i in 0..dims {
            create_bounds.push(unsafe { ptr::read_unaligned(bounds_src.add(dims - 1 - i)) });
        }

        let iid_storage = rec_opt.filter(|r| r.has_iid).map(|r| r.iid);
        let pv_extra = iid_storage
            .as_ref()
            .map_or(ptr::null(), |g| (g as *const Guid).cast::<c_void>());

        let copy =
            unsafe { self.safe_array_create_ex(vt, dims as u32, create_bounds.as_ptr(), pv_extra) };
        if copy.is_null() {
            return E_OUTOFMEMORY;
        }

        let Some(new_rec) = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(copy as usize))
            .copied()
        else {
            return E_OUTOFMEMORY;
        };

        if let Some(rec) = rec_opt {
            if new_rec.total_elements != rec.total_elements {
                let _ = unsafe { self.safe_array_destroy(copy) };
                return E_INVALIDARG;
            }
        }
        if hdr.cb_elements != new_rec.cb_elements {
            let _ = unsafe { self.safe_array_destroy(copy) };
            return E_INVALIDARG;
        }

        if let Some((dst_nn, _)) = new_rec.data_alloc {
            let src_data = hdr.pv_data.cast::<u8>();
            let dst_data = dst_nn.as_ptr();
            if !is_valid_guest_ptr(src_data) {
                let _ = unsafe { self.safe_array_destroy(copy) };
                return E_INVALIDARG;
            }
            match vt {
                VT_BSTR => {
                    for i in 0..new_rec.total_elements {
                        let s = unsafe { ptr::read_unaligned(src_data.cast::<usize>().add(i)) }
                            as *const u16;
                        if !s.is_null() {
                            let dup = unsafe { self.dup_bstr(s) };
                            if dup.is_null() {
                                let _ = unsafe { self.safe_array_destroy(copy) };
                                return E_OUTOFMEMORY;
                            }
                            unsafe {
                                ptr::write_unaligned(dst_data.cast::<usize>().add(i), dup as usize)
                            };
                        }
                    }
                }
                VT_UNKNOWN | VT_DISPATCH => {
                    for i in 0..new_rec.total_elements {
                        let p =
                            unsafe { ptr::read_unaligned(src_data.cast::<*mut c_void>().add(i)) };
                        if !p.is_null() {
                            unsafe { com_add_ref(p) };
                            unsafe {
                                ptr::write_unaligned(dst_data.cast::<*mut c_void>().add(i), p)
                            };
                        }
                    }
                }
                VT_VARIANT => {
                    for i in 0..new_rec.total_elements {
                        let sv = src_data.wrapping_add(i * 24).cast::<Variant>();
                        let dv = dst_data.wrapping_add(i * 24).cast::<Variant>();
                        let hr =
                            unsafe { self.variant_copy_depth(dv, sv, depth.saturating_add(1)) };
                        if hr != S_OK {
                            let _ = unsafe { self.safe_array_destroy(copy) };
                            return hr;
                        }
                    }
                }
                _ => {
                    let Some(bytes) = new_rec
                        .total_elements
                        .checked_mul(new_rec.cb_elements as usize)
                    else {
                        let _ = unsafe { self.safe_array_destroy(copy) };
                        return DISP_E_OVERFLOW;
                    };
                    if bytes > MAX_SAFEARRAY_BYTES {
                        let _ = unsafe { self.safe_array_destroy(copy) };
                        return E_INVALIDARG;
                    }
                    unsafe { ptr::copy_nonoverlapping(src_data, dst_data, bytes) };
                }
            }
        }

        unsafe { ptr::write_unaligned(ppsa_out, copy) };
        S_OK
    }

    /// `SafeArrayGetDim`: returns the number of dimensions (`0` for null).
    ///
    /// # Safety
    /// If non-null, `psa` must point to a readable `SAFEARRAY`.
    #[must_use]
    pub unsafe fn safe_array_get_dim(&self, psa: *const SafeArray) -> u32 {
        if !is_valid_guest_ptr(psa) {
            return 0;
        }
        u32::from(unsafe { ptr::read_unaligned(&raw const (*psa).c_dims) })
    }

    /// `SafeArrayGetElemsize`: returns element byte size (`0` for null).
    ///
    /// # Safety
    /// If non-null, `psa` must point to a readable `SAFEARRAY`.
    #[must_use]
    pub unsafe fn safe_array_get_elemsize(&self, psa: *const SafeArray) -> u32 {
        if !is_valid_guest_ptr(psa) {
            return 0;
        }
        unsafe { ptr::read_unaligned(&raw const (*psa).cb_elements) }
    }

    /// `SafeArrayGetLBound`: returns lower bound for 1-based dimension `n_dim`.
    ///
    /// # Safety
    /// `psa` and `pl_lbound` must be valid pointers.
    pub unsafe fn safe_array_get_lbound(
        &self,
        psa: *const SafeArray,
        n_dim: u32,
        pl_lbound: *mut i32,
    ) -> i32 {
        if !is_valid_guest_ptr(psa) || !is_valid_guest_mut_ptr(pl_lbound) {
            return E_INVALIDARG;
        }
        let c_dims = u32::from(unsafe { ptr::read_unaligned(&raw const (*psa).c_dims) });
        if c_dims == 0 || c_dims as usize > MAX_SAFEARRAY_DIMS {
            return E_INVALIDARG;
        }
        if let Some(rec_dims) = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(psa as usize))
            .map(|r| u32::from(r.c_dims))
        {
            if c_dims != rec_dims {
                return E_INVALIDARG;
            }
        }
        if n_dim == 0 || n_dim > c_dims {
            return DISP_E_BADINDEX;
        }
        let bound_idx = (c_dims - n_dim) as usize;
        let bounds_ptr = (psa as *const u8).wrapping_add(24).cast::<SafeArrayBound>();
        let bound = unsafe { ptr::read_unaligned(bounds_ptr.add(bound_idx)) };
        unsafe { ptr::write_unaligned(pl_lbound, bound.l_lbound) };
        S_OK
    }

    /// `SafeArrayGetUBound`: returns upper bound for 1-based dimension `n_dim`.
    ///
    /// # Safety
    /// `psa` and `pl_ubound` must be valid pointers.
    pub unsafe fn safe_array_get_ubound(
        &self,
        psa: *const SafeArray,
        n_dim: u32,
        pl_ubound: *mut i32,
    ) -> i32 {
        if !is_valid_guest_ptr(psa) || !is_valid_guest_mut_ptr(pl_ubound) {
            return E_INVALIDARG;
        }
        let c_dims = u32::from(unsafe { ptr::read_unaligned(&raw const (*psa).c_dims) });
        if c_dims == 0 || c_dims as usize > MAX_SAFEARRAY_DIMS {
            return E_INVALIDARG;
        }
        if let Some(rec_dims) = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(psa as usize))
            .map(|r| u32::from(r.c_dims))
        {
            if c_dims != rec_dims {
                return E_INVALIDARG;
            }
        }
        if n_dim == 0 || n_dim > c_dims {
            return DISP_E_BADINDEX;
        }
        let bound_idx = (c_dims - n_dim) as usize;
        let bounds_ptr = (psa as *const u8).wrapping_add(24).cast::<SafeArrayBound>();
        let bound = unsafe { ptr::read_unaligned(bounds_ptr.add(bound_idx)) };
        let ub = i64::from(bound.l_lbound) + i64::from(bound.c_elements) - 1;
        let Ok(ub_i32) = i32::try_from(ub) else {
            return DISP_E_OVERFLOW;
        };
        unsafe { ptr::write_unaligned(pl_ubound, ub_i32) };
        S_OK
    }

    /// `SafeArrayLock`: increments lock count.
    ///
    /// # Safety
    /// `psa` must be a valid writable `SAFEARRAY`.
    pub unsafe fn safe_array_lock(&self, psa: *mut SafeArray) -> i32 {
        if !is_valid_guest_mut_ptr(psa) {
            return E_INVALIDARG;
        }
        let locks = unsafe { ptr::read_unaligned(&raw const (*psa).c_locks) };
        let Some(next) = locks.checked_add(1) else {
            return E_UNEXPECTED;
        };
        unsafe { ptr::write_unaligned(&raw mut (*psa).c_locks, next) };
        S_OK
    }

    /// `SafeArrayUnlock`: decrements lock count.
    ///
    /// # Safety
    /// `psa` must be a valid writable `SAFEARRAY`.
    pub unsafe fn safe_array_unlock(&self, psa: *mut SafeArray) -> i32 {
        if !is_valid_guest_mut_ptr(psa) {
            return E_INVALIDARG;
        }
        let locks = unsafe { ptr::read_unaligned(&raw const (*psa).c_locks) };
        if locks == 0 {
            return E_UNEXPECTED;
        }
        unsafe { ptr::write_unaligned(&raw mut (*psa).c_locks, locks - 1) };
        S_OK
    }

    /// `SafeArrayAccessData`: locks the array and returns `pv_data`.
    ///
    /// # Safety
    /// `psa` and `ppv_data` must be valid pointers.
    pub unsafe fn safe_array_access_data(
        &self,
        psa: *mut SafeArray,
        ppv_data: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(psa) || !is_valid_guest_mut_ptr(ppv_data) {
            return E_INVALIDARG;
        }
        let hr = unsafe { self.safe_array_lock(psa) };
        if hr != S_OK {
            return hr;
        }
        let data = unsafe { ptr::read_unaligned(&raw const (*psa).pv_data) };
        unsafe { ptr::write_unaligned(ppv_data, data) };
        S_OK
    }

    /// `SafeArrayUnaccessData`: unlocks an array previously locked by `SafeArrayAccessData`.
    ///
    /// # Safety
    /// `psa` must be a valid writable `SAFEARRAY`.
    pub unsafe fn safe_array_unaccess_data(&self, psa: *mut SafeArray) -> i32 {
        unsafe { self.safe_array_unlock(psa) }
    }

    /// `SafeArrayGetVartype`: reads the `VARTYPE` of a `SAFEARRAY`.
    ///
    /// # Safety
    /// `psa` and `pvt` must be valid pointers.
    pub unsafe fn safe_array_get_vartype(&self, psa: *const SafeArray, pvt: *mut u16) -> i32 {
        if !is_valid_guest_ptr(psa) || !is_valid_guest_mut_ptr(pvt) {
            return E_INVALIDARG;
        }
        let tracked = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(psa as usize))
            .map(|r| r.vt);
        let vt_opt = tracked.or_else(|| unsafe { infer_safe_array_vartype(psa) });
        let Some(vt) = vt_opt else {
            return E_INVALIDARG;
        };
        unsafe { ptr::write_unaligned(pvt, vt) };
        S_OK
    }

    /// Computes linear element offset from `rg_indices` (`rg_indices[0]` = rightmost / stride 1,
    /// matching Microsoft `SafeArrayGetElement` / `SafeArrayPutElement` documentation).
    unsafe fn compute_linear_index(
        &self,
        psa: *const SafeArray,
        rg_indices: *const i32,
    ) -> Result<(usize, u32, u16, *mut u8), i32> {
        let hdr = unsafe { ptr::read_unaligned(psa) };
        let c_dims = hdr.c_dims as usize;
        if c_dims == 0
            || c_dims > MAX_SAFEARRAY_DIMS
            || hdr.cb_elements == 0
            || (hdr.cb_elements as usize) > MAX_SAFEARRAY_ELEMENT_BYTES
        {
            return Err(E_INVALIDARG);
        }
        let bounds_ptr = (psa as *const u8).wrapping_add(24).cast::<SafeArrayBound>();
        let mut linear_idx: usize = 0;
        let mut stride: usize = 1;
        for i in 0..c_dims {
            let idx = unsafe { ptr::read_unaligned(rg_indices.add(i)) };
            let bound = unsafe { ptr::read_unaligned(bounds_ptr.add(i)) };
            let delta = i64::from(idx) - i64::from(bound.l_lbound);
            if delta < 0 || delta >= i64::from(bound.c_elements) {
                return Err(DISP_E_BADINDEX);
            }
            let step = (delta as usize)
                .checked_mul(stride)
                .ok_or(DISP_E_BADINDEX)?;
            linear_idx = linear_idx.checked_add(step).ok_or(DISP_E_BADINDEX)?;
            stride = stride
                .checked_mul(bound.c_elements as usize)
                .ok_or(DISP_E_BADINDEX)?;
        }
        let tracked = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(psa as usize))
            .map(|r| (r.vt, r.total_elements, r.c_dims, r.cb_elements));
        if let Some((_, total, rec_dims, rec_cb)) = tracked {
            if hdr.c_dims != rec_dims || hdr.cb_elements != rec_cb {
                return Err(E_INVALIDARG);
            }
            if linear_idx >= total {
                return Err(DISP_E_BADINDEX);
            }
        }
        if !is_valid_guest_mut_ptr(hdr.pv_data) {
            return Err(E_INVALIDARG);
        }
        let byte_off = linear_idx
            .checked_mul(hdr.cb_elements as usize)
            .ok_or(DISP_E_BADINDEX)?;
        let byte_end = byte_off
            .checked_add(hdr.cb_elements as usize)
            .ok_or(DISP_E_BADINDEX)?;
        if byte_end > MAX_SAFEARRAY_BYTES {
            return Err(DISP_E_BADINDEX);
        }
        let vt = tracked
            .map(|(v, _, _, _)| v)
            .or_else(|| unsafe { infer_safe_array_vartype(psa) })
            .unwrap_or(VT_UI1);
        Ok((
            linear_idx,
            hdr.cb_elements,
            vt,
            hdr.pv_data.cast::<u8>().wrapping_add(byte_off),
        ))
    }

    /// `SafeArrayGetElement`: reads a single element with deep-copy / `AddRef` semantics.
    ///
    /// # Safety
    /// `psa`, `rg_indices`, and `pv` must satisfy Win64 `SafeArrayGetElement` contracts.
    pub unsafe fn safe_array_get_element(
        &self,
        psa: *const SafeArray,
        rg_indices: *const i32,
        pv: *mut c_void,
    ) -> i32 {
        if !is_valid_guest_ptr(psa)
            || !is_valid_guest_ptr(rg_indices)
            || !is_valid_guest_mut_ptr(pv)
        {
            return E_INVALIDARG;
        }
        let (_, cb_elements, vt, slot_ptr) =
            match unsafe { self.compute_linear_index(psa, rg_indices) } {
                Ok(v) => v,
                Err(hr) => return hr,
            };
        let f_features = unsafe { ptr::read_unaligned(&raw const (*psa).f_features) };
        let is_bstr = (f_features & FADF_BSTR) != 0 || vt == VT_BSTR;
        let is_iface = (f_features & (FADF_UNKNOWN | FADF_DISPATCH)) != 0
            || matches!(vt, VT_UNKNOWN | VT_DISPATCH);
        let is_variant = (f_features & FADF_VARIANT) != 0 || vt == VT_VARIANT;

        if is_bstr {
            if cb_elements as usize != std::mem::size_of::<usize>() {
                return E_INVALIDARG;
            }
            let src = unsafe { ptr::read_unaligned(slot_ptr.cast::<usize>()) } as *const u16;
            let dup = if src.is_null() {
                ptr::null_mut()
            } else {
                let d = unsafe { self.dup_bstr(src) };
                if d.is_null() {
                    return E_OUTOFMEMORY;
                }
                d
            };
            unsafe { ptr::write_unaligned(pv.cast::<*mut u16>(), dup) };
            return S_OK;
        }
        if is_iface {
            if cb_elements as usize != std::mem::size_of::<usize>() {
                return E_INVALIDARG;
            }
            let p = unsafe { ptr::read_unaligned(slot_ptr.cast::<*mut c_void>()) };
            if !p.is_null() {
                unsafe { com_add_ref(p) };
            }
            unsafe { ptr::write_unaligned(pv.cast::<*mut c_void>(), p) };
            return S_OK;
        }
        if is_variant {
            if cb_elements != 24 {
                return E_INVALIDARG;
            }
            let dst = pv.cast::<Variant>();
            unsafe { ptr::write_bytes(dst.cast::<u8>(), 0, 24) };
            return unsafe { self.variant_copy(dst, slot_ptr.cast::<Variant>()) };
        }
        unsafe { ptr::copy_nonoverlapping(slot_ptr, pv.cast::<u8>(), cb_elements as usize) };
        S_OK
    }

    /// `SafeArrayPutElement`: writes a single element with deep-copy / `AddRef` semantics.
    ///
    /// # Safety
    /// `psa`, `rg_indices`, and `pv` must satisfy Win64 `SafeArrayPutElement` contracts.
    pub unsafe fn safe_array_put_element(
        &self,
        psa: *mut SafeArray,
        rg_indices: *const i32,
        pv: *const c_void,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(psa) || !is_valid_guest_ptr(rg_indices) {
            return E_INVALIDARG;
        }
        let (_, cb_elements, vt, slot_ptr) =
            match unsafe { self.compute_linear_index(psa, rg_indices) } {
                Ok(v) => v,
                Err(hr) => return hr,
            };
        let f_features = unsafe { ptr::read_unaligned(&raw const (*psa).f_features) };
        let is_bstr = (f_features & FADF_BSTR) != 0 || vt == VT_BSTR;
        let is_iface = (f_features & (FADF_UNKNOWN | FADF_DISPATCH)) != 0
            || matches!(vt, VT_UNKNOWN | VT_DISPATCH);
        let is_variant = (f_features & FADF_VARIANT) != 0 || vt == VT_VARIANT;

        if is_bstr {
            if cb_elements as usize != std::mem::size_of::<usize>() {
                return E_INVALIDARG;
            }
            if !pv.is_null() && !is_valid_guest_ptr(pv) {
                return E_INVALIDARG;
            }
            let new_bstr = if pv.is_null() {
                ptr::null_mut()
            } else {
                let d = unsafe { self.dup_bstr(pv.cast::<u16>()) };
                if d.is_null() {
                    return E_OUTOFMEMORY;
                }
                d
            };
            let old = unsafe { ptr::read_unaligned(slot_ptr.cast::<usize>()) } as *mut u16;
            if !old.is_null() {
                self.sys_free_string(old);
            }
            unsafe { ptr::write_unaligned(slot_ptr.cast::<usize>(), new_bstr as usize) };
            return S_OK;
        }
        if is_iface {
            if cb_elements as usize != std::mem::size_of::<usize>() {
                return E_INVALIDARG;
            }
            if !pv.is_null() && !is_valid_guest_ptr(pv) {
                return E_INVALIDARG;
            }
            let new_p = pv.cast_mut();
            if !new_p.is_null() {
                unsafe { com_add_ref(new_p) };
            }
            let old_p = unsafe { ptr::read_unaligned(slot_ptr.cast::<*mut c_void>()) };
            if !old_p.is_null() {
                unsafe { com_release(old_p) };
            }
            unsafe { ptr::write_unaligned(slot_ptr.cast::<*mut c_void>(), new_p) };
            return S_OK;
        }
        if !is_valid_guest_ptr(pv) {
            return E_INVALIDARG;
        }
        if is_variant {
            if cb_elements != 24 {
                return E_INVALIDARG;
            }
            return unsafe { self.variant_copy(slot_ptr.cast::<Variant>(), pv.cast::<Variant>()) };
        }
        unsafe { ptr::copy_nonoverlapping(pv.cast::<u8>(), slot_ptr, cb_elements as usize) };
        S_OK
    }

    /// `SafeArrayRedim`: resizes the rightmost (least significant) dimension of a `SAFEARRAY`.
    ///
    /// # Safety
    /// `psa` and `psabound_new` must be valid pointers.
    pub unsafe fn safe_array_redim(
        &self,
        psa: *mut SafeArray,
        psabound_new: *const SafeArrayBound,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(psa) || !is_valid_guest_ptr(psabound_new) {
            return E_INVALIDARG;
        }
        let hdr = unsafe { ptr::read_unaligned(psa) };
        if hdr.c_locks > 0 {
            return DISP_E_ARRAYISLOCKED;
        }
        if (hdr.f_features & (FADF_FIXEDSIZE | FADF_AUTO | FADF_STATIC | FADF_EMBEDDED)) != 0 {
            return E_INVALIDARG;
        }
        let new_bound = unsafe { ptr::read_unaligned(psabound_new) };

        let rec = {
            let map = self
                .safe_arrays
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(r) = map.get(&(psa as usize)).copied() else {
                return E_INVALIDARG;
            };
            r
        };

        let dims = rec.c_dims as usize;
        if dims == 0 || hdr.c_dims != rec.c_dims || hdr.cb_elements != rec.cb_elements {
            return E_INVALIDARG;
        }
        let bounds_ptr = (psa as *mut u8).wrapping_add(24).cast::<SafeArrayBound>();
        let old_right = unsafe { ptr::read_unaligned(bounds_ptr) };

        // Product of outer dimensions (`bounds[1..dims]`).
        let mut outer_elems: usize = 1;
        for i in 1..dims {
            let b = unsafe { ptr::read_unaligned(bounds_ptr.add(i)) };
            if (b.c_elements as usize) > MAX_SAFEARRAY_ELEMENTS {
                return E_INVALIDARG;
            }
            let Some(p) = outer_elems.checked_mul(b.c_elements as usize) else {
                return E_OUTOFMEMORY;
            };
            if p > MAX_SAFEARRAY_ELEMENTS {
                return E_OUTOFMEMORY;
            }
            outer_elems = p;
        }

        let old_right_elems = old_right.c_elements as usize;
        if outer_elems.checked_mul(old_right_elems) != Some(rec.total_elements) {
            return E_INVALIDARG;
        }
        let new_right_elems = new_bound.c_elements as usize;
        if new_right_elems > MAX_SAFEARRAY_ELEMENTS {
            return E_OUTOFMEMORY;
        }
        let Some(new_total_elems) = outer_elems.checked_mul(new_right_elems) else {
            return E_OUTOFMEMORY;
        };
        if new_total_elems > MAX_SAFEARRAY_ELEMENTS {
            return E_OUTOFMEMORY;
        }
        let Some(new_bytes) = new_total_elems.checked_mul(rec.cb_elements as usize) else {
            return E_OUTOFMEMORY;
        };
        if new_bytes > MAX_SAFEARRAY_BYTES {
            return E_OUTOFMEMORY;
        }

        let new_alloc = if new_bytes > 0 {
            let Ok(dl) = Layout::from_size_align(new_bytes, 8) else {
                return E_OUTOFMEMORY;
            };
            let dp = unsafe { alloc_zeroed(dl) };
            let Some(nn) = NonNull::new(dp) else {
                return E_OUTOFMEMORY;
            };
            Some((nn, dl))
        } else {
            None
        };

        let elem_size = rec.cb_elements as usize;
        let keep_per_row = old_right_elems.min(new_right_elems);
        // Move preserved elements and clean up dropped tail elements cleanly.
        if let Some((old_nn, old_dl)) = rec.data_alloc {
            let old_base = old_nn.as_ptr();
            if outer_elems == 1 {
                if let Some((new_nn, _)) = new_alloc {
                    if keep_per_row > 0 {
                        unsafe {
                            ptr::copy_nonoverlapping(
                                old_base,
                                new_nn.as_ptr(),
                                keep_per_row * elem_size,
                            );
                        }
                    }
                }
                if old_right_elems > keep_per_row {
                    unsafe {
                        self.cleanup_safe_array_elements(
                            old_base,
                            rec.vt,
                            keep_per_row,
                            old_right_elems,
                        );
                    }
                }
            } else {
                // Multi-dimensional: for `rgsabound[0]` as stride-1 dimension, each slice is contiguous?
                // Wait: `rgsabound[0]` varies fastest in memory, so shrinking/growing `rgsabound[0]`
                // resizes each contiguous row of length `old_right_elems` into `new_right_elems`.
                for row in 0..outer_elems {
                    let old_row_off = row * old_right_elems * elem_size;
                    if let Some((new_nn, _)) = new_alloc {
                        if keep_per_row > 0 {
                            let new_row_off = row * new_right_elems * elem_size;
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    old_base.wrapping_add(old_row_off),
                                    new_nn.as_ptr().wrapping_add(new_row_off),
                                    keep_per_row * elem_size,
                                );
                            }
                        }
                    }
                    if old_right_elems > keep_per_row {
                        let start = row * old_right_elems + keep_per_row;
                        let end = (row + 1) * old_right_elems;
                        unsafe {
                            self.cleanup_safe_array_elements(old_base, rec.vt, start, end);
                        }
                    }
                }
            }
            unsafe { dealloc(old_base, old_dl) };
        }

        let new_pv_data = new_alloc.map_or(ptr::null_mut(), |(p, _)| p.as_ptr().cast::<c_void>());
        unsafe {
            ptr::write_unaligned(&raw mut (*psa).pv_data, new_pv_data);
            ptr::write_unaligned(bounds_ptr, new_bound);
        }
        if let Some(entry) = self
            .safe_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&(psa as usize))
        {
            entry.data_alloc = new_alloc;
            entry.total_elements = new_total_elems;
        }
        S_OK
    }

    // ---- VARIANT Implementation ----

    /// `VariantInit`: zeroes a 24-byte Win64 `VARIANT` (`vt = VT_EMPTY`).
    ///
    /// # Safety
    /// If non-null, `pvarg` must point to 24 writable bytes.
    pub unsafe fn variant_init(&self, pvarg: *mut Variant) {
        if !is_valid_guest_mut_ptr(pvarg) {
            return;
        }
        unsafe { ptr::write_bytes(pvarg.cast::<u8>(), 0, 24) };
    }

    /// `VariantClear`: releases owned `BSTR`, `SAFEARRAY`, or COM interface, then sets `VT_EMPTY`.
    ///
    /// # Safety
    /// `pvarg` must point to a readable/writable 24-byte Win64 `VARIANT`.
    pub unsafe fn variant_clear(&self, pvarg: *mut Variant) -> i32 {
        unsafe { self.variant_clear_depth(pvarg, 0) }
    }

    unsafe fn variant_clear_depth(&self, pvarg: *mut Variant, depth: usize) -> i32 {
        if !is_valid_guest_mut_ptr(pvarg) || depth > MAX_VARIANT_NEST_DEPTH {
            return E_INVALIDARG;
        }
        let raw = pvarg.cast::<u8>();
        let vt = unsafe { ptr::read_unaligned(raw.cast::<u16>()) };
        if !is_valid_variant_vartype(vt) {
            return DISP_E_BADVARTYPE;
        }
        if (vt & VT_BYREF) == 0 {
            if (vt & VT_ARRAY) != 0 {
                let psa =
                    unsafe { ptr::read_unaligned(raw.add(8).cast::<usize>()) } as *mut SafeArray;
                if !psa.is_null() {
                    let hr = unsafe { self.safe_array_destroy_depth(psa, depth.saturating_add(1)) };
                    if hr != S_OK {
                        return hr;
                    }
                }
            } else {
                match vt {
                    VT_BSTR => {
                        let b =
                            unsafe { ptr::read_unaligned(raw.add(8).cast::<usize>()) } as *mut u16;
                        if !b.is_null() {
                            self.sys_free_string(b);
                        }
                    }
                    VT_UNKNOWN | VT_DISPATCH => {
                        let p = unsafe { ptr::read_unaligned(raw.add(8).cast::<*mut c_void>()) };
                        if !p.is_null() {
                            unsafe { com_release(p) };
                        }
                    }
                    _ => {}
                }
            }
        }
        unsafe { ptr::write_bytes(raw, 0, 24) };
        S_OK
    }

    /// Copies a `VARIANT` into an uninitialized local 24-byte buffer (deep copy / `AddRef`).
    unsafe fn clone_variant_value(&self, src: *const Variant) -> Result<Variant, i32> {
        unsafe { self.clone_variant_value_depth(src, 0) }
    }

    unsafe fn clone_variant_value_depth(
        &self,
        src: *const Variant,
        depth: usize,
    ) -> Result<Variant, i32> {
        if depth > MAX_VARIANT_NEST_DEPTH {
            return Err(E_INVALIDARG);
        }
        let mut out = Variant::default();
        unsafe {
            ptr::copy_nonoverlapping(src.cast::<u8>(), (&raw mut out).cast::<u8>(), 24);
        }
        let vt = out.vt;
        if !is_valid_variant_vartype(vt) {
            return Err(DISP_E_BADVARTYPE);
        }
        if (vt & VT_BYREF) != 0 {
            return Ok(out);
        }
        if (vt & VT_ARRAY) != 0 {
            let src_psa = u64_from_data(&out.data, 0) as *const SafeArray;
            if !src_psa.is_null() {
                let mut copied: *mut SafeArray = ptr::null_mut();
                let hr = unsafe {
                    self.safe_array_copy_depth(src_psa, &mut copied, depth.saturating_add(1))
                };
                if hr != S_OK {
                    return Err(hr);
                }
                write_u64_data(&mut out.data, 0, copied as usize as u64);
            }
            return Ok(out);
        }
        match vt {
            VT_BSTR => {
                let src_bstr = u64_from_data(&out.data, 0) as *const u16;
                if !src_bstr.is_null() {
                    let dup = unsafe { self.dup_bstr(src_bstr) };
                    if dup.is_null() {
                        return Err(E_OUTOFMEMORY);
                    }
                    write_u64_data(&mut out.data, 0, dup as usize as u64);
                }
            }
            VT_UNKNOWN | VT_DISPATCH => {
                let p = u64_from_data(&out.data, 0) as *mut c_void;
                if !p.is_null() {
                    unsafe { com_add_ref(p) };
                }
            }
            _ => {}
        }
        Ok(out)
    }

    /// Releases any owned resources inside a local `Variant` value.
    unsafe fn drop_variant_value(&self, v: &mut Variant) {
        let _ = unsafe { self.variant_clear(v) };
    }

    /// `VariantCopy`: clears `dest` and deep-copies `src` into `dest`.
    ///
    /// # Safety
    /// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
    pub unsafe fn variant_copy(&self, dest: *mut Variant, src: *const Variant) -> i32 {
        unsafe { self.variant_copy_depth(dest, src, 0) }
    }

    unsafe fn variant_copy_depth(
        &self,
        dest: *mut Variant,
        src: *const Variant,
        depth: usize,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(dest)
            || !is_valid_guest_ptr(src)
            || depth > MAX_VARIANT_NEST_DEPTH
        {
            return E_INVALIDARG;
        }
        if ptr::eq(dest, src) {
            let vt = unsafe { ptr::read_unaligned(src.cast::<u16>()) };
            return if is_valid_variant_vartype(vt) {
                S_OK
            } else {
                DISP_E_BADVARTYPE
            };
        }
        let mut cloned = match unsafe { self.clone_variant_value_depth(src, depth) } {
            Ok(v) => v,
            Err(hr) => return hr,
        };
        let hr = unsafe { self.variant_clear_depth(dest, depth) };
        if hr != S_OK {
            unsafe { self.drop_variant_value(&mut cloned) };
            return hr;
        }
        unsafe {
            ptr::copy_nonoverlapping((&raw const cloned).cast::<u8>(), dest.cast::<u8>(), 24)
        };
        S_OK
    }

    /// Dereferences `VT_BYREF` (including nested `VT_BYREF | VT_VARIANT`) into an owned `Variant`.
    unsafe fn deref_variant_value(&self, src: *const Variant) -> Result<Variant, i32> {
        let mut cur = unsafe { ptr::read_unaligned(src) };
        for _ in 0..MAX_BYREF_DEPTH {
            if (cur.vt & VT_BYREF) == 0 {
                return unsafe { self.clone_variant_value(&cur) };
            }
            let byref_ptr = u64_from_data(&cur.data, 0) as *const u8;
            if !is_valid_guest_ptr(byref_ptr) {
                return Err(E_INVALIDARG);
            }
            let base_vt = cur.vt & !VT_BYREF;
            if base_vt == VT_VARIANT {
                cur = unsafe { ptr::read_unaligned(byref_ptr.cast::<Variant>()) };
                continue;
            }
            let mut out = Variant {
                vt: base_vt,
                ..Variant::default()
            };
            if (base_vt & VT_ARRAY) != 0 {
                let psa = unsafe { ptr::read_unaligned(byref_ptr.cast::<*const SafeArray>()) };
                if !psa.is_null() {
                    let mut copied: *mut SafeArray = ptr::null_mut();
                    let hr = unsafe { self.safe_array_copy(psa, &mut copied) };
                    if hr != S_OK {
                        return Err(hr);
                    }
                    write_u64_data(&mut out.data, 0, copied as usize as u64);
                }
                return Ok(out);
            }
            match base_vt {
                VT_I1 | VT_UI1 => {
                    out.data[0] = unsafe { ptr::read_unaligned(byref_ptr) };
                }
                VT_I2 | VT_UI2 | VT_BOOL => {
                    let bytes = unsafe { ptr::read_unaligned(byref_ptr.cast::<[u8; 2]>()) };
                    out.data[0..2].copy_from_slice(&bytes);
                }
                VT_I4 | VT_UI4 | VT_INT | VT_UINT | VT_R4 | VT_ERROR => {
                    let bytes = unsafe { ptr::read_unaligned(byref_ptr.cast::<[u8; 4]>()) };
                    out.data[0..4].copy_from_slice(&bytes);
                }
                VT_I8 | VT_UI8 | VT_R8 | VT_CY | VT_DATE => {
                    let bytes = unsafe { ptr::read_unaligned(byref_ptr.cast::<[u8; 8]>()) };
                    out.data[0..8].copy_from_slice(&bytes);
                }
                VT_BSTR => {
                    let b = unsafe { ptr::read_unaligned(byref_ptr.cast::<*const u16>()) };
                    if !b.is_null() {
                        if !is_valid_guest_ptr(b) {
                            return Err(E_INVALIDARG);
                        }
                        let dup = unsafe { self.dup_bstr(b) };
                        if dup.is_null() {
                            return Err(E_OUTOFMEMORY);
                        }
                        write_u64_data(&mut out.data, 0, dup as usize as u64);
                    }
                }
                VT_UNKNOWN | VT_DISPATCH => {
                    let p = unsafe { ptr::read_unaligned(byref_ptr.cast::<*mut c_void>()) };
                    if !p.is_null() {
                        unsafe { com_add_ref(p) };
                        write_u64_data(&mut out.data, 0, p as usize as u64);
                    }
                }
                VT_DECIMAL => {
                    // `DECIMAL` occupies the full 16-byte prefix starting at offset 0 of `VARIANT`.
                    let bytes = unsafe { ptr::read_unaligned(byref_ptr.cast::<[u8; 16]>()) };
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), (&raw mut out).cast::<u8>(), 16);
                    }
                    out.vt = VT_DECIMAL;
                }
                _ => return Err(DISP_E_BADVARTYPE),
            }
            return Ok(out);
        }
        Err(E_INVALIDARG)
    }

    /// `VariantCopyInd`: copies `src` to `dest`, dereferencing any `VT_BYREF` indirection.
    ///
    /// # Safety
    /// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
    pub unsafe fn variant_copy_ind(&self, dest: *mut Variant, src: *const Variant) -> i32 {
        if !is_valid_guest_mut_ptr(dest) || !is_valid_guest_ptr(src) {
            return E_INVALIDARG;
        }
        let mut owned = match unsafe { self.deref_variant_value(src) } {
            Ok(v) => v,
            Err(hr) => return hr,
        };
        let hr = unsafe { self.variant_clear(dest) };
        if hr != S_OK {
            unsafe { self.drop_variant_value(&mut owned) };
            return hr;
        }
        unsafe { ptr::copy_nonoverlapping((&raw const owned).cast::<u8>(), dest.cast::<u8>(), 24) };
        S_OK
    }

    /// `VariantChangeType`: converts `src` to target `VARTYPE` `vt` into `dest`.
    ///
    /// # Safety
    /// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
    pub unsafe fn variant_change_type(
        &self,
        dest: *mut Variant,
        src: *const Variant,
        w_flags: u16,
        vt: u16,
    ) -> i32 {
        unsafe { self.variant_change_type_ex(dest, src, LOCALE_USER_DEFAULT, w_flags, vt) }
    }

    /// `VariantChangeTypeEx`: locale-aware conversion across standard Automation `VARTYPE`s.
    ///
    /// # Safety
    /// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
    pub unsafe fn variant_change_type_ex(
        &self,
        dest: *mut Variant,
        src: *const Variant,
        _lcid: u32,
        w_flags: u16,
        vt: u16,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(dest) || !is_valid_guest_ptr(src) {
            return E_INVALIDARG;
        }
        if (vt & VT_BYREF) != 0 {
            return DISP_E_BADVARTYPE;
        }
        let mut owned_src = match unsafe { self.deref_variant_value(src) } {
            Ok(v) => v,
            Err(hr) => return hr,
        };
        let converted = unsafe { self.convert_variant_value(&owned_src, w_flags, vt) };
        unsafe { self.drop_variant_value(&mut owned_src) };
        let mut new_val = match converted {
            Ok(v) => v,
            Err(hr) => return hr,
        };
        let hr = unsafe { self.variant_clear(dest) };
        if hr != S_OK {
            unsafe { self.drop_variant_value(&mut new_val) };
            return hr;
        }
        unsafe {
            ptr::copy_nonoverlapping((&raw const new_val).cast::<u8>(), dest.cast::<u8>(), 24)
        };
        S_OK
    }

    unsafe fn convert_variant_value(
        &self,
        src: &Variant,
        w_flags: u16,
        target_vt: u16,
    ) -> Result<Variant, i32> {
        let src_vt = src.vt;
        if target_vt == VT_VARIANT {
            return unsafe { self.clone_variant_value(src) };
        }
        if src_vt == target_vt {
            return unsafe { self.clone_variant_value(src) };
        }
        if target_vt == VT_EMPTY {
            return Ok(Variant::default());
        }
        if target_vt == VT_NULL {
            return if src_vt == VT_EMPTY {
                Ok(Variant {
                    vt: VT_NULL,
                    ..Variant::default()
                })
            } else {
                Err(DISP_E_TYPEMISMATCH)
            };
        }
        if src_vt == VT_NULL {
            return Err(DISP_E_TYPEMISMATCH);
        }
        if (src_vt & VT_ARRAY) != 0 || (target_vt & VT_ARRAY) != 0 {
            return Err(DISP_E_TYPEMISMATCH);
        }

        // Handle VT_EMPTY defaults.
        if src_vt == VT_EMPTY {
            return match target_vt {
                VT_BOOL | VT_I1 | VT_UI1 | VT_I2 | VT_UI2 | VT_I4 | VT_UI4 | VT_I8 | VT_UI8
                | VT_INT | VT_UINT | VT_R4 | VT_R8 | VT_DATE | VT_CY => Ok(Variant {
                    vt: target_vt,
                    ..Variant::default()
                }),
                VT_BSTR => {
                    let b = self.alloc_bstr_bytes(&[]);
                    if b.is_null() {
                        return Err(E_OUTOFMEMORY);
                    }
                    let mut out = Variant {
                        vt: VT_BSTR,
                        ..Variant::default()
                    };
                    write_u64_data(&mut out.data, 0, b as usize as u64);
                    Ok(out)
                }
                _ => Err(DISP_E_BADVARTYPE),
            };
        }

        // Convert to VT_BSTR.
        if target_vt == VT_BSTR {
            let text = unsafe { self.variant_to_string(src, w_flags)? };
            let b = self.alloc_bstr_str(&text);
            if b.is_null() {
                return Err(E_OUTOFMEMORY);
            }
            let mut out = Variant {
                vt: VT_BSTR,
                ..Variant::default()
            };
            write_u64_data(&mut out.data, 0, b as usize as u64);
            return Ok(out);
        }

        // Convert to VT_BOOL.
        if target_vt == VT_BOOL {
            let flag = match src_vt {
                VT_BSTR => {
                    let s =
                        unsafe { self.read_bstr_string(u64_from_data(&src.data, 0) as *const u16) };
                    parse_bstr_bool(&s)?
                }
                VT_I1 => (src.data[0] as i8) != 0,
                VT_UI1 => src.data[0] != 0,
                VT_I2 => i16_from_data(&src.data) != 0,
                VT_UI2 => u16_from_data(&src.data) != 0,
                VT_I4 | VT_INT => i32_from_data(&src.data) != 0,
                VT_UI4 | VT_UINT => u32_from_data(&src.data) != 0,
                VT_I8 | VT_CY => i64_from_data(&src.data) != 0,
                VT_UI8 => u64_from_data(&src.data, 0) != 0,
                VT_R4 => {
                    let v = f32_from_data(&src.data);
                    v != 0.0 && !v.is_nan()
                }
                VT_R8 | VT_DATE => {
                    let v = f64_from_data(&src.data);
                    v != 0.0 && !v.is_nan()
                }
                VT_UNKNOWN | VT_DISPATCH => return Err(DISP_E_TYPEMISMATCH),
                _ => return Err(DISP_E_BADVARTYPE),
            };
            let mut out = Variant {
                vt: VT_BOOL,
                ..Variant::default()
            };
            let bv = if flag { VARIANT_TRUE } else { VARIANT_FALSE };
            out.data[0..2].copy_from_slice(&bv.to_le_bytes());
            return Ok(out);
        }

        // Convert to VT_DATE.
        if target_vt == VT_DATE {
            let d = match src_vt {
                VT_BSTR => {
                    let s =
                        unsafe { self.read_bstr_string(u64_from_data(&src.data, 0) as *const u16) };
                    parse_bstr_date(&s)?
                }
                _ => self.variant_to_f64(src)?,
            };
            if !d.is_finite() || d < MIN_VARIANT_DATE || d >= MAX_VARIANT_DATE_EXCL {
                return Err(DISP_E_OVERFLOW);
            }
            let mut out = Variant {
                vt: VT_DATE,
                ..Variant::default()
            };
            out.data[0..8].copy_from_slice(&d.to_le_bytes());
            return Ok(out);
        }

        // Convert to VT_CY (signed i64 scaled by 10,000).
        if target_vt == VT_CY {
            let cy = match src_vt {
                VT_BSTR => {
                    let s =
                        unsafe { self.read_bstr_string(u64_from_data(&src.data, 0) as *const u16) };
                    parse_bstr_currency(&s)?
                }
                _ => {
                    let num = unsafe { self.variant_to_exact_num(src)? };
                    num.to_currency()?
                }
            };
            let mut out = Variant {
                vt: VT_CY,
                ..Variant::default()
            };
            out.data[0..8].copy_from_slice(&cy.to_le_bytes());
            return Ok(out);
        }

        // Convert to floating-point targets.
        if matches!(target_vt, VT_R4 | VT_R8) {
            let f = unsafe { self.variant_to_f64_or_parse(src)? };
            let mut out = Variant {
                vt: target_vt,
                ..Variant::default()
            };
            if target_vt == VT_R4 {
                if !f.is_finite() || f.abs() > f32::MAX as f64 {
                    return Err(DISP_E_OVERFLOW);
                }
                out.data[0..4].copy_from_slice(&(f as f32).to_le_bytes());
            } else {
                out.data[0..8].copy_from_slice(&f.to_le_bytes());
            }
            return Ok(out);
        }

        // Convert to integer targets (with exact signed/unsigned bounds and banker's rounding).
        let num = unsafe { self.variant_to_exact_num(src)? };
        let mut out = Variant {
            vt: target_vt,
            ..Variant::default()
        };
        match target_vt {
            VT_I1 => {
                let v: i8 = num.to_i64(i8::MIN as i64, i8::MAX as i64)? as i8;
                out.data[0] = v as u8;
            }
            VT_UI1 => {
                let v: u8 = num.to_u64(u8::MAX as u64)? as u8;
                out.data[0] = v;
            }
            VT_I2 => {
                let v: i16 = num.to_i64(i16::MIN as i64, i16::MAX as i64)? as i16;
                out.data[0..2].copy_from_slice(&v.to_le_bytes());
            }
            VT_UI2 => {
                let v: u16 = num.to_u64(u16::MAX as u64)? as u16;
                out.data[0..2].copy_from_slice(&v.to_le_bytes());
            }
            VT_I4 | VT_INT => {
                let v: i32 = num.to_i64(i32::MIN as i64, i32::MAX as i64)? as i32;
                out.data[0..4].copy_from_slice(&v.to_le_bytes());
            }
            VT_UI4 | VT_UINT => {
                let v: u32 = num.to_u64(u32::MAX as u64)? as u32;
                out.data[0..4].copy_from_slice(&v.to_le_bytes());
            }
            VT_I8 => {
                let v: i64 = num.to_i64(i64::MIN, i64::MAX)?;
                out.data[0..8].copy_from_slice(&v.to_le_bytes());
            }
            VT_UI8 => {
                let v: u64 = num.to_u64(u64::MAX)?;
                out.data[0..8].copy_from_slice(&v.to_le_bytes());
            }
            _ => return Err(DISP_E_BADVARTYPE),
        }
        Ok(out)
    }

    fn variant_to_f64(&self, src: &Variant) -> Result<f64, i32> {
        match src.vt {
            VT_I1 => Ok(f64::from(src.data[0] as i8)),
            VT_UI1 => Ok(f64::from(src.data[0])),
            VT_I2 => Ok(f64::from(i16_from_data(&src.data))),
            VT_UI2 => Ok(f64::from(u16_from_data(&src.data))),
            VT_I4 | VT_INT => Ok(f64::from(i32_from_data(&src.data))),
            VT_UI4 | VT_UINT => Ok(f64::from(u32_from_data(&src.data))),
            VT_I8 => Ok(i64_from_data(&src.data) as f64),
            VT_UI8 => Ok(u64_from_data(&src.data, 0) as f64),
            VT_CY => Ok((i64_from_data(&src.data) as f64) / 10_000.0),
            VT_BOOL => Ok(f64::from(i16_from_data(&src.data))),
            VT_R4 => Ok(f64::from(f32_from_data(&src.data))),
            VT_R8 | VT_DATE => Ok(f64_from_data(&src.data)),
            VT_UNKNOWN | VT_DISPATCH => Err(DISP_E_TYPEMISMATCH),
            _ => Err(DISP_E_BADVARTYPE),
        }
    }

    unsafe fn variant_to_f64_or_parse(&self, src: &Variant) -> Result<f64, i32> {
        if src.vt == VT_BSTR {
            let s = unsafe { self.read_bstr_string(u64_from_data(&src.data, 0) as *const u16) };
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(DISP_E_TYPEMISMATCH);
            }
            let val: f64 = trimmed.parse().map_err(|_| DISP_E_TYPEMISMATCH)?;
            if !val.is_finite() {
                return Err(DISP_E_OVERFLOW);
            }
            return Ok(val);
        }
        self.variant_to_f64(src)
    }

    unsafe fn variant_to_exact_num(&self, src: &Variant) -> Result<ExactNum, i32> {
        match src.vt {
            VT_I1 => Ok(ExactNum::Signed(i64::from(src.data[0] as i8))),
            VT_UI1 => Ok(ExactNum::Unsigned(u64::from(src.data[0]))),
            VT_I2 => Ok(ExactNum::Signed(i64::from(i16_from_data(&src.data)))),
            VT_UI2 => Ok(ExactNum::Unsigned(u64::from(u16_from_data(&src.data)))),
            VT_I4 | VT_INT => Ok(ExactNum::Signed(i64::from(i32_from_data(&src.data)))),
            VT_UI4 | VT_UINT => Ok(ExactNum::Unsigned(u64::from(u32_from_data(&src.data)))),
            VT_I8 => Ok(ExactNum::Signed(i64_from_data(&src.data))),
            VT_UI8 => Ok(ExactNum::Unsigned(u64_from_data(&src.data, 0))),
            VT_CY => Ok(ExactNum::Currency(i64_from_data(&src.data))),
            VT_BOOL => Ok(ExactNum::Signed(i64::from(i16_from_data(&src.data)))),
            VT_R4 => Ok(ExactNum::Float(f64::from(f32_from_data(&src.data)))),
            VT_R8 | VT_DATE => Ok(ExactNum::Float(f64_from_data(&src.data))),
            VT_BSTR => {
                let s = unsafe { self.read_bstr_string(u64_from_data(&src.data, 0) as *const u16) };
                parse_bstr_exact_num(&s)
            }
            VT_UNKNOWN | VT_DISPATCH => Err(DISP_E_TYPEMISMATCH),
            _ => Err(DISP_E_BADVARTYPE),
        }
    }

    unsafe fn variant_to_string(&self, src: &Variant, w_flags: u16) -> Result<String, i32> {
        match src.vt {
            VT_BSTR => {
                Ok(unsafe { self.read_bstr_string(u64_from_data(&src.data, 0) as *const u16) })
            }
            VT_I1 => Ok((src.data[0] as i8).to_string()),
            VT_UI1 => Ok(src.data[0].to_string()),
            VT_I2 => Ok(i16_from_data(&src.data).to_string()),
            VT_UI2 => Ok(u16_from_data(&src.data).to_string()),
            VT_I4 | VT_INT => Ok(i32_from_data(&src.data).to_string()),
            VT_UI4 | VT_UINT => Ok(u32_from_data(&src.data).to_string()),
            VT_I8 => Ok(i64_from_data(&src.data).to_string()),
            VT_UI8 => Ok(u64_from_data(&src.data, 0).to_string()),
            VT_CY => Ok(format_currency(i64_from_data(&src.data))),
            VT_R4 => Ok(format!("{}", f32_from_data(&src.data))),
            VT_R8 => Ok(format!("{}", f64_from_data(&src.data))),
            VT_BOOL => {
                let v = i16_from_data(&src.data) != 0;
                if (w_flags & VARIANT_ALPHABOOL) != 0 {
                    Ok(if v { "True" } else { "False" }.to_string())
                } else {
                    Ok(if v { "-1" } else { "0" }.to_string())
                }
            }
            VT_DATE => {
                let d = f64_from_data(&src.data);
                let mut st = SystemTime::default();
                if variant_time_to_system_time_impl(d, &mut st) == 0 {
                    return Err(DISP_E_OVERFLOW);
                }
                if st.w_hour == 0 && st.w_minute == 0 && st.w_second == 0 {
                    Ok(format!(
                        "{:04}-{:02}-{:02}",
                        st.w_year, st.w_month, st.w_day
                    ))
                } else {
                    Ok(format!(
                        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
                        st.w_year, st.w_month, st.w_day, st.w_hour, st.w_minute, st.w_second
                    ))
                }
            }
            VT_UNKNOWN | VT_DISPATCH => Err(DISP_E_TYPEMISMATCH),
            _ => Err(DISP_E_BADVARTYPE),
        }
    }

    /// `VariantCompare` / `VarCmp`: compares two `VARIANT`s returning `VARCMP_*`.
    ///
    /// # Safety
    /// `left` and `right` must point to valid 24-byte Win64 `VARIANT`s.
    pub unsafe fn variant_compare(
        &self,
        left: *const Variant,
        right: *const Variant,
        _lcid: u32,
        dw_flags: u32,
    ) -> i32 {
        if !is_valid_guest_ptr(left) || !is_valid_guest_ptr(right) {
            return E_INVALIDARG;
        }
        let mut l = match unsafe { self.deref_variant_value(left) } {
            Ok(v) => v,
            Err(hr) => return hr,
        };
        let mut r = match unsafe { self.deref_variant_value(right) } {
            Ok(v) => v,
            Err(hr) => {
                unsafe { self.drop_variant_value(&mut l) };
                return hr;
            }
        };
        let res = unsafe { self.compare_variant_values(&l, &r, dw_flags) };
        unsafe {
            self.drop_variant_value(&mut l);
            self.drop_variant_value(&mut r);
        }
        res
    }

    unsafe fn compare_variant_values(&self, l: &Variant, r: &Variant, dw_flags: u32) -> i32 {
        if l.vt == VT_NULL || r.vt == VT_NULL {
            return VARCMP_NULL;
        }
        if l.vt == VT_EMPTY && r.vt == VT_EMPTY {
            return VARCMP_EQ;
        }
        if l.vt == VT_BSTR && r.vt == VT_BSTR {
            let ls = unsafe { self.read_bstr_string(u64_from_data(&l.data, 0) as *const u16) };
            let rs = unsafe { self.read_bstr_string(u64_from_data(&r.data, 0) as *const u16) };
            let ord = if (dw_flags & NORM_IGNORECASE) != 0 {
                ls.to_ascii_lowercase().cmp(&rs.to_ascii_lowercase())
            } else {
                ls.cmp(&rs)
            };
            return ord_to_varcmp(ord);
        }
        if l.vt == VT_EMPTY {
            return if r.vt == VT_BSTR {
                let rs = unsafe { self.read_bstr_string(u64_from_data(&r.data, 0) as *const u16) };
                ord_to_varcmp("".cmp(&rs))
            } else {
                match self.variant_to_f64(r) {
                    Ok(rf) => f64_cmp_to_varcmp(0.0, rf),
                    Err(hr) => hr,
                }
            };
        }
        if r.vt == VT_EMPTY {
            return if l.vt == VT_BSTR {
                let ls = unsafe { self.read_bstr_string(u64_from_data(&l.data, 0) as *const u16) };
                ord_to_varcmp(ls.as_str().cmp(""))
            } else {
                match self.variant_to_f64(l) {
                    Ok(lf) => f64_cmp_to_varcmp(lf, 0.0),
                    Err(hr) => hr,
                }
            };
        }
        if let (Ok(ln), Ok(rn)) = (unsafe { self.variant_to_exact_num(l) }, unsafe {
            self.variant_to_exact_num(r)
        }) {
            return match (ln, rn) {
                (ExactNum::Signed(a), ExactNum::Signed(b)) => ord_to_varcmp(a.cmp(&b)),
                (ExactNum::Unsigned(a), ExactNum::Unsigned(b)) => ord_to_varcmp(a.cmp(&b)),
                (ExactNum::Currency(a), ExactNum::Currency(b)) => ord_to_varcmp(a.cmp(&b)),
                (ExactNum::Signed(a), ExactNum::Unsigned(b)) => {
                    if a < 0 {
                        VARCMP_LT
                    } else {
                        ord_to_varcmp((a as u64).cmp(&b))
                    }
                }
                (ExactNum::Unsigned(a), ExactNum::Signed(b)) => {
                    if b < 0 {
                        VARCMP_GT
                    } else {
                        ord_to_varcmp(a.cmp(&(b as u64)))
                    }
                }
                (ExactNum::Currency(c), ExactNum::Signed(s)) => {
                    ord_to_varcmp(i128::from(c).cmp(&(i128::from(s) * 10_000)))
                }
                (ExactNum::Signed(s), ExactNum::Currency(c)) => {
                    ord_to_varcmp((i128::from(s) * 10_000).cmp(&i128::from(c)))
                }
                (ExactNum::Currency(c), ExactNum::Unsigned(u)) => {
                    ord_to_varcmp(i128::from(c).cmp(&(i128::from(u) * 10_000)))
                }
                (ExactNum::Unsigned(u), ExactNum::Currency(c)) => {
                    ord_to_varcmp((i128::from(u) * 10_000).cmp(&i128::from(c)))
                }
                (a, b) => f64_cmp_to_varcmp(a.as_f64(), b.as_f64()),
            };
        }
        DISP_E_TYPEMISMATCH
    }
}

// ---- Exact Numeric & Parsing Helpers ----

#[derive(Debug, Clone, Copy)]
enum ExactNum {
    Signed(i64),
    Unsigned(u64),
    Currency(i64),
    Float(f64),
}

impl ExactNum {
    fn as_f64(self) -> f64 {
        match self {
            Self::Signed(v) => v as f64,
            Self::Unsigned(v) => v as f64,
            Self::Currency(v) => (v as f64) / 10_000.0,
            Self::Float(v) => v,
        }
    }

    fn to_currency(self) -> Result<i64, i32> {
        match self {
            Self::Currency(v) => Ok(v),
            Self::Signed(v) => i128::from(v)
                .checked_mul(10_000)
                .and_then(|s| i64::try_from(s).ok())
                .ok_or(DISP_E_OVERFLOW),
            Self::Unsigned(v) => i128::from(v)
                .checked_mul(10_000)
                .and_then(|s| i64::try_from(s).ok())
                .ok_or(DISP_E_OVERFLOW),
            Self::Float(f) => {
                if !f.is_finite() {
                    return Err(DISP_E_OVERFLOW);
                }
                let scaled = bankers_round(f * 10_000.0);
                if !scaled.is_finite()
                    || scaled < -9_223_372_036_854_775_808.0
                    || scaled >= 9_223_372_036_854_775_808.0
                {
                    return Err(DISP_E_OVERFLOW);
                }
                Ok(scaled as i64)
            }
        }
    }

    fn currency_round_to_i128(v: i64) -> i128 {
        let wide = i128::from(v);
        let q = wide / 10_000;
        let r = wide % 10_000;
        let abs_r = r.abs();
        if abs_r > 5_000 || (abs_r == 5_000 && (q.abs() % 2 == 1)) {
            if r > 0 {
                q + 1
            } else {
                q - 1
            }
        } else {
            q
        }
    }

    fn to_i64(self, min: i64, max: i64) -> Result<i64, i32> {
        match self {
            Self::Signed(v) => {
                if !(min..=max).contains(&v) {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(v)
                }
            }
            Self::Currency(v) => {
                let rounded = Self::currency_round_to_i128(v);
                if rounded < i128::from(min) || rounded > i128::from(max) {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(rounded as i64)
                }
            }
            Self::Unsigned(v) => {
                if max < 0 || v > max as u64 {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(v as i64)
                }
            }
            Self::Float(f) => {
                if !f.is_finite() {
                    return Err(DISP_E_OVERFLOW);
                }
                let r = bankers_round(f);
                // Check strict range in f64/i128 to avoid precision loss at i64 boundaries.
                if r < -9_223_372_036_854_775_808.0 || r >= 9_223_372_036_854_775_808.0 {
                    return Err(DISP_E_OVERFLOW);
                }
                let iv = r as i64;
                if !(min..=max).contains(&iv) {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(iv)
                }
            }
        }
    }

    fn to_u64(self, max: u64) -> Result<u64, i32> {
        match self {
            Self::Signed(v) => {
                if v < 0 || (v as u64) > max {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(v as u64)
                }
            }
            Self::Currency(v) => {
                let rounded = Self::currency_round_to_i128(v);
                if rounded < 0 || rounded > i128::from(max) {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(rounded as u64)
                }
            }
            Self::Unsigned(v) => {
                if v > max {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(v)
                }
            }
            Self::Float(f) => {
                if !f.is_finite() {
                    return Err(DISP_E_OVERFLOW);
                }
                let r = bankers_round(f);
                if r < 0.0 || r >= 18_446_744_073_709_551_616.0 {
                    return Err(DISP_E_OVERFLOW);
                }
                let uv = r as u64;
                if uv > max {
                    Err(DISP_E_OVERFLOW)
                } else {
                    Ok(uv)
                }
            }
        }
    }
}

/// Round half to nearest even integer (OLE Automation specification).
#[inline]
fn bankers_round(x: f64) -> f64 {
    x.round_ties_even()
}

fn format_currency(cy: i64) -> String {
    let neg = cy < 0;
    let abs = cy.unsigned_abs();
    let whole = abs / 10_000;
    let frac = abs % 10_000;
    if frac == 0 {
        if neg {
            format!("-{whole}")
        } else {
            format!("{whole}")
        }
    } else {
        let mut frac_str = format!("{frac:04}");
        while frac_str.ends_with('0') {
            frac_str.pop();
        }
        if neg {
            format!("-{whole}.{frac_str}")
        } else {
            format!("{whole}.{frac_str}")
        }
    }
}

fn parse_bstr_currency(s: &str) -> Result<i64, i32> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    if trimmed.contains(['e', 'E']) {
        let f: f64 = trimmed.parse().map_err(|_| DISP_E_TYPEMISMATCH)?;
        return ExactNum::Float(f).to_currency();
    }
    let (neg, body) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    if body.is_empty() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    let (int_part, frac_part) = match body.split_once('.') {
        Some((i, f)) => {
            if f.contains('.') {
                return Err(DISP_E_TYPEMISMATCH);
            }
            (i, f)
        }
        None => (body, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    if !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(DISP_E_TYPEMISMATCH);
    }
    let whole: i128 = if int_part.is_empty() {
        0
    } else {
        int_part.parse().map_err(|_| DISP_E_OVERFLOW)?
    };
    let mut scaled: i128 = whole.checked_mul(10_000).ok_or(DISP_E_OVERFLOW)?;
    let fb = frac_part.as_bytes();
    let mut mult = 1_000i128;
    for &b in fb.iter().take(4) {
        scaled = scaled
            .checked_add(i128::from(b - b'0') * mult)
            .ok_or(DISP_E_OVERFLOW)?;
        mult /= 10;
    }
    if fb.len() > 4 {
        let fifth = fb[4] - b'0';
        let any_rest = fb[5..].iter().any(|&b| b != b'0');
        let round_up = fifth > 5 || (fifth == 5 && (any_rest || (scaled % 2 != 0)));
        if round_up {
            scaled = scaled.checked_add(1).ok_or(DISP_E_OVERFLOW)?;
        }
    }
    if neg {
        scaled = -scaled;
    }
    i64::try_from(scaled).map_err(|_| DISP_E_OVERFLOW)
}

fn parse_bstr_bool(s: &str) -> Result<bool, i32> {
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("true") {
        return Ok(true);
    }
    if trimmed.eq_ignore_ascii_case("false") {
        return Ok(false);
    }
    if trimmed.is_empty() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    let val: f64 = trimmed.parse().map_err(|_| DISP_E_TYPEMISMATCH)?;
    if !val.is_finite() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    Ok(val != 0.0)
}

fn parse_bstr_exact_num(s: &str) -> Result<ExactNum, i32> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    if !trimmed.contains(['.', 'e', 'E']) {
        if let Ok(v) = trimmed.parse::<i64>() {
            return Ok(ExactNum::Signed(v));
        }
        if let Ok(v) = trimmed.parse::<u64>() {
            return Ok(ExactNum::Unsigned(v));
        }
        // Valid digits that exceed i64/u64 -> DISP_E_OVERFLOW, otherwise DISP_E_TYPEMISMATCH.
        let body = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
        if !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()) {
            return Err(DISP_E_OVERFLOW);
        }
        return Err(DISP_E_TYPEMISMATCH);
    }
    let f: f64 = trimmed.parse().map_err(|_| DISP_E_TYPEMISMATCH)?;
    if !f.is_finite() {
        return Err(DISP_E_OVERFLOW);
    }
    Ok(ExactNum::Float(f))
}

fn parse_bstr_date(s: &str) -> Result<f64, i32> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    let mut parts = trimmed.split([' ', 'T']);
    let first = parts.next().ok_or(DISP_E_TYPEMISMATCH)?;
    let second = parts.next();
    if parts.next().is_some() {
        return Err(DISP_E_TYPEMISMATCH);
    }
    let (mut st, has_date) = if first.contains('-') {
        let mut d = first.split('-');
        let y: u16 = d
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        let m: u16 = d
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        let day: u16 = d
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        if d.next().is_some() {
            return Err(DISP_E_TYPEMISMATCH);
        }
        (
            SystemTime {
                w_year: y,
                w_month: m,
                w_day: day,
                ..SystemTime::default()
            },
            true,
        )
    } else if first.contains('/') {
        let mut d = first.split('/');
        let m: u16 = d
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        let day: u16 = d
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        let y: u16 = d
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        if d.next().is_some() {
            return Err(DISP_E_TYPEMISMATCH);
        }
        (
            SystemTime {
                w_year: y,
                w_month: m,
                w_day: day,
                ..SystemTime::default()
            },
            true,
        )
    } else if first.contains(':') && second.is_none() {
        (
            SystemTime {
                w_year: 1899,
                w_month: 12,
                w_day: 30,
                ..SystemTime::default()
            },
            false,
        )
    } else {
        return Err(DISP_E_TYPEMISMATCH);
    };

    let time_part = if has_date { second } else { Some(first) };
    if let Some(tp) = time_part {
        let mut t = tp.split(':');
        st.w_hour = t
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        st.w_minute = t
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or(DISP_E_TYPEMISMATCH)?;
        st.w_second = match t.next() {
            Some(sec) => sec.parse().map_err(|_| DISP_E_TYPEMISMATCH)?,
            None => 0,
        };
        if t.next().is_some() {
            return Err(DISP_E_TYPEMISMATCH);
        }
    }

    let mut out = 0.0f64;
    if system_time_to_variant_time_impl(&st, &mut out) == 0 {
        return Err(DISP_E_TYPEMISMATCH);
    }
    Ok(out)
}

#[inline]
fn ord_to_varcmp(o: std::cmp::Ordering) -> i32 {
    match o {
        std::cmp::Ordering::Less => VARCMP_LT,
        std::cmp::Ordering::Equal => VARCMP_EQ,
        std::cmp::Ordering::Greater => VARCMP_GT,
    }
}

#[inline]
fn f64_cmp_to_varcmp(a: f64, b: f64) -> i32 {
    match a.partial_cmp(&b) {
        Some(o) => ord_to_varcmp(o),
        None => DISP_E_TYPEMISMATCH,
    }
}

// ---- Variant Field Access Helpers ----

#[inline]
fn i16_from_data(d: &[u8; 16]) -> i16 {
    i16::from_le_bytes([d[0], d[1]])
}
#[inline]
fn u16_from_data(d: &[u8; 16]) -> u16 {
    u16::from_le_bytes([d[0], d[1]])
}
#[inline]
fn i32_from_data(d: &[u8; 16]) -> i32 {
    i32::from_le_bytes([d[0], d[1], d[2], d[3]])
}
#[inline]
fn u32_from_data(d: &[u8; 16]) -> u32 {
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}
#[inline]
fn i64_from_data(d: &[u8; 16]) -> i64 {
    i64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}
#[inline]
fn u64_from_data(d: &[u8; 16], off: usize) -> u64 {
    u64::from_le_bytes([
        d[off],
        d[off + 1],
        d[off + 2],
        d[off + 3],
        d[off + 4],
        d[off + 5],
        d[off + 6],
        d[off + 7],
    ])
}
#[inline]
fn write_u64_data(d: &mut [u8; 16], off: usize, v: u64) {
    d[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
#[inline]
fn f32_from_data(d: &[u8; 16]) -> f32 {
    f32::from_le_bytes([d[0], d[1], d[2], d[3]])
}
#[inline]
fn f64_from_data(d: &[u8; 16]) -> f64 {
    f64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

// ---- SAFEARRAY Helpers ----

fn safe_array_vt_layout(vt: u16) -> Option<(u32, u16)> {
    match vt {
        VT_I1 | VT_UI1 => Some((1, 0)),
        VT_I2 | VT_UI2 | VT_BOOL => Some((2, 0)),
        VT_I4 | VT_UI4 | VT_INT | VT_UINT | VT_R4 | VT_ERROR => Some((4, 0)),
        VT_I8 | VT_UI8 | VT_R8 | VT_CY | VT_DATE => Some((8, 0)),
        VT_BSTR => Some((std::mem::size_of::<usize>() as u32, FADF_BSTR)),
        VT_UNKNOWN => Some((std::mem::size_of::<usize>() as u32, FADF_UNKNOWN)),
        VT_DISPATCH => Some((std::mem::size_of::<usize>() as u32, FADF_DISPATCH)),
        VT_VARIANT => Some((24, FADF_VARIANT)),
        VT_DECIMAL => Some((16, 0)),
        _ => None,
    }
}

/// Validates whether `vt` is a supported Win64 OLE Automation `VARTYPE` combination.
fn is_valid_variant_vartype(vt: u16) -> bool {
    let flags = vt & !VT_TYPEMASK;
    if (flags & !(VT_ARRAY | VT_BYREF)) != 0 {
        return false;
    }
    let base = vt & VT_TYPEMASK;
    let is_array = (flags & VT_ARRAY) != 0;
    let is_byref = (flags & VT_BYREF) != 0;
    if is_array {
        return safe_array_vt_layout(base).is_some();
    }
    match base {
        VT_EMPTY | VT_NULL => !is_byref,
        VT_VARIANT => is_byref,
        VT_I1 | VT_UI1 | VT_I2 | VT_UI2 | VT_BOOL | VT_I4 | VT_UI4 | VT_INT | VT_UINT | VT_R4
        | VT_ERROR | VT_I8 | VT_UI8 | VT_R8 | VT_CY | VT_DATE | VT_BSTR | VT_UNKNOWN
        | VT_DISPATCH | VT_DECIMAL => true,
        _ => false,
    }
}

unsafe fn infer_safe_array_vartype(psa: *const SafeArray) -> Option<u16> {
    let f = unsafe { ptr::read_unaligned(&raw const (*psa).f_features) };
    // Never read `psa - 4` on untracked caller-allocated SAFEARRAY structs because
    // they may not have a 16-byte private prefix preceding the struct.
    if (f & FADF_BSTR) != 0 {
        Some(VT_BSTR)
    } else if (f & FADF_UNKNOWN) != 0 {
        Some(VT_UNKNOWN)
    } else if (f & FADF_DISPATCH) != 0 {
        Some(VT_DISPATCH)
    } else if (f & FADF_VARIANT) != 0 {
        Some(VT_VARIANT)
    } else {
        None
    }
}

// ---- OLE Automation Date/Time Helpers ----

// OLE Automation epoch: 1899-12-30 relative to 1970-01-01 Unix epoch.
const OLE_EPOCH_UNIX_DAYS: i64 = -25_569;
// 0100-01-01 relative to 1899-12-30.
const MIN_VARIANT_DATE: f64 = -657_434.0;
// 10000-01-01 relative to 1899-12-30 (exclusive upper bound).
const MAX_VARIANT_DATE_EXCL: f64 = 2_958_466.0;

#[inline]
const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

#[inline]
const fn days_in_month(year: i32, month: u16) -> u16 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Converts proleptic Gregorian calendar date `(y, m, d)` to days since 1970-01-01.
/// Howard Hinnant's exact civil-to-days algorithm.
const fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = y as i64 - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = m as u64;
    let d = d as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// Converts days since 1970-01-01 back to proleptic Gregorian `(year, month, day)`.
/// Howard Hinnant's exact days-to-civil algorithm.
const fn civil_from_days(z: i64) -> (i32, u16, u16) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    (y as i32, m as u16, d as u16)
}

/// Converts `SystemTime` to an OLE Automation `DATE` (days since 1899-12-30).
/// For negative dates (before 1899-12-30), the fractional day magnitude is subtracted
/// from the truncated negative day count (e.g. `1899-12-29 06:00:00 == -1.25`).
pub fn system_time_to_variant_time_impl(st: &SystemTime, out: &mut f64) -> i32 {
    if !(100..=9999).contains(&st.w_year) {
        return 0;
    }
    if !(1..=12).contains(&st.w_month) {
        return 0;
    }
    let dim = days_in_month(i32::from(st.w_year), st.w_month);
    if !(1..=dim).contains(&st.w_day) {
        return 0;
    }
    if st.w_hour > 23 || st.w_minute > 59 || st.w_second > 59 {
        return 0;
    }
    let ole_days = days_from_civil(
        i32::from(st.w_year),
        u32::from(st.w_month),
        u32::from(st.w_day),
    ) - OLE_EPOCH_UNIX_DAYS;
    let ms = i64::from(st.w_hour) * 3_600_000
        + i64::from(st.w_minute) * 60_000
        + i64::from(st.w_second) * 1_000
        + i64::from(st.w_milliseconds.min(999));
    let frac = (ms as f64) / 86_400_000.0;
    // Per MS OLE Automation spec, fractional magnitude always adds forward inside the day.
    *out = if ole_days >= 0 {
        ole_days as f64 + frac
    } else {
        ole_days as f64 - frac
    };
    1
}

/// Converts an OLE Automation `DATE` back to `SystemTime` (rounded to the nearest second).
pub fn variant_time_to_system_time_impl(vtime: f64, st: &mut SystemTime) -> i32 {
    if !vtime.is_finite() || vtime < MIN_VARIANT_DATE || vtime >= MAX_VARIANT_DATE_EXCL {
        return 0;
    }
    let mut whole_days = vtime.trunc() as i64;
    let frac = (vtime - vtime.trunc()).abs();
    let mut total_secs = (frac * 86_400.0 + 0.5).floor() as i64;
    if total_secs >= 86_400 {
        total_secs -= 86_400;
        whole_days += if vtime < 0.0 { -1 } else { 1 };
    }
    let unix_days = whole_days + OLE_EPOCH_UNIX_DAYS;
    let (year, month, day) = civil_from_days(unix_days);
    if !(100..=9999).contains(&year) {
        return 0;
    }
    let hour = (total_secs / 3600) as u16;
    let minute = ((total_secs % 3600) / 60) as u16;
    let second = (total_secs % 60) as u16;
    // 1899-12-30 was Saturday (6); Windows wDayOfWeek: 0=Sunday..6=Saturday.
    let dow = (whole_days + 6).rem_euclid(7) as u16;
    *st = SystemTime {
        w_year: year as u16,
        w_month: month,
        w_day_of_week: dow,
        w_day: day,
        w_hour: hour,
        w_minute: minute,
        w_second: second,
        w_milliseconds: 0,
    };
    1
}

/// Converts MS-DOS packed date and time words to an OLE Automation `DATE`.
pub fn dos_date_time_to_variant_time_impl(w_dos_date: u16, w_dos_time: u16, out: &mut f64) -> i32 {
    let day = w_dos_date & 0x001F;
    let month = (w_dos_date >> 5) & 0x000F;
    let year = 1980u16.saturating_add((w_dos_date >> 9) & 0x007F);
    let sec_half = w_dos_time & 0x001F;
    let minute = (w_dos_time >> 5) & 0x003F;
    let hour = (w_dos_time >> 11) & 0x001F;
    if sec_half > 29 {
        return 0;
    }
    let st = SystemTime {
        w_year: year,
        w_month: month,
        w_day: day,
        w_hour: hour,
        w_minute: minute,
        w_second: sec_half * 2,
        w_day_of_week: 0,
        w_milliseconds: 0,
    };
    system_time_to_variant_time_impl(&st, out)
}

/// Converts an OLE Automation `DATE` to MS-DOS packed date and time words (`1980..=2107`).
pub fn variant_time_to_dos_date_time_impl(
    vtime: f64,
    w_dos_date: &mut u16,
    w_dos_time: &mut u16,
) -> i32 {
    let mut st = SystemTime::default();
    if variant_time_to_system_time_impl(vtime, &mut st) == 0 {
        return 0;
    }
    if !(1980..=2107).contains(&st.w_year) {
        return 0;
    }
    *w_dos_date = (st.w_day & 0x1F) | ((st.w_month & 0x0F) << 5) | ((st.w_year - 1980) << 9);
    *w_dos_time =
        ((st.w_second / 2) & 0x1F) | ((st.w_minute & 0x3F) << 5) | ((st.w_hour & 0x1F) << 11);
    1
}

// ---- IErrorInfo / ICreateErrorInfo Dual COM Object ----

#[derive(Debug)]
struct ErrorInfoFields {
    guid: Guid,
    source: Vec<u16>,
    description: Vec<u16>,
    help_file: Vec<u16>,
    help_context: u32,
}

impl Default for ErrorInfoFields {
    fn default() -> Self {
        Self {
            guid: ZERO_GUID,
            source: Vec::new(),
            description: Vec::new(),
            help_file: Vec::new(),
            help_context: 0,
        }
    }
}

#[repr(C)]
struct ComErrorInfo {
    vtbl_err: *const *const c_void,
    vtbl_create: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    fields: Mutex<ErrorInfoFields>,
}

impl ComErrorInfo {
    fn new_create_ptr() -> *mut c_void {
        let obj = Box::new(Self {
            vtbl_err: IERROR_INFO_VTBL.0.as_ptr(),
            vtbl_create: ICREATE_ERROR_INFO_VTBL.0.as_ptr(),
            magic: OLEAUT32_ERRINFO_MAGIC,
            ref_count: AtomicU32::new(1),
            fields: Mutex::new(ErrorInfoFields::default()),
        });
        let raw = Box::into_raw(obj);
        // Return the `ICreateErrorInfo*` sub-object pointer (offset 8).
        unsafe { (&raw mut (*raw).vtbl_create).cast::<c_void>() }
    }

    unsafe fn from_err_ptr(this: *mut c_void) -> Option<*mut Self> {
        if !is_valid_guest_mut_ptr(this) {
            return None;
        }
        let obj = this.cast::<Self>();
        if unsafe { ptr::read_unaligned(&raw const (*obj).magic) } != OLEAUT32_ERRINFO_MAGIC {
            return None;
        }
        Some(obj)
    }

    unsafe fn from_create_ptr(this: *mut c_void) -> Option<*mut Self> {
        let off = std::mem::offset_of!(Self, vtbl_create);
        if !is_valid_guest_mut_ptr(this) || (this as usize) < MIN_VALID_GUEST_PTR + off {
            return None;
        }
        let obj = this.cast::<u8>().wrapping_sub(off).cast::<Self>();
        if unsafe { ptr::read_unaligned(&raw const (*obj).magic) } != OLEAUT32_ERRINFO_MAGIC {
            return None;
        }
        Some(obj)
    }

    unsafe fn query_interface(obj: *mut Self, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
        if !is_valid_guest_mut_ptr(ppv) {
            return E_POINTER;
        }
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
        if !is_valid_guest_ptr(riid) {
            return E_POINTER;
        }
        let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
            return E_POINTER;
        };
        if iid == IID_IUNKNOWN || iid == IID_IERROR_INFO {
            unsafe {
                (*obj).ref_count.fetch_add(1, Ordering::Relaxed);
                ptr::write_unaligned(ppv, obj.cast::<c_void>());
            }
            return S_OK;
        }
        if iid == IID_ICREATE_ERROR_INFO {
            unsafe {
                (*obj).ref_count.fetch_add(1, Ordering::Relaxed);
                let cp = (&raw mut (*obj).vtbl_create).cast::<c_void>();
                ptr::write_unaligned(ppv, cp);
            }
            return S_OK;
        }
        E_NOINTERFACE
    }

    unsafe fn add_ref(obj: *mut Self) -> u32 {
        let counter = unsafe { &(*obj).ref_count };
        let mut cur = counter.load(Ordering::Relaxed);
        loop {
            if cur == u32::MAX {
                return u32::MAX;
            }
            match counter.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return cur + 1,
                Err(next) => cur = next,
            }
        }
    }

    unsafe fn release(obj: *mut Self) -> u32 {
        let mut cur = unsafe { (*obj).ref_count.load(Ordering::Acquire) };
        loop {
            if cur == 0 {
                return 0;
            }
            match unsafe {
                (*obj).ref_count.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
            } {
                Ok(1) => {
                    unsafe {
                        ptr::write_unaligned(&raw mut (*obj).magic, 0);
                        drop(Box::from_raw(obj));
                    }
                    return 0;
                }
                Ok(prev) => return prev - 1,
                Err(actual) => cur = actual,
            }
        }
    }
}

unsafe fn read_wstr_vec(p: *const u16) -> Vec<u16> {
    if !is_valid_guest_ptr(p) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..65_536usize {
        let ch = unsafe { ptr::read_unaligned(p.add(i)) };
        if ch == 0 {
            break;
        }
        out.push(ch);
    }
    out
}

// IErrorInfo vtable thunks
unsafe extern "win64" fn err_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return E_INVALIDARG;
    };
    unsafe { ComErrorInfo::query_interface(obj, riid, ppv) }
}
unsafe extern "win64" fn err_add_ref(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return 0;
    };
    unsafe { ComErrorInfo::add_ref(obj) }
}
unsafe extern "win64" fn err_release(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return 0;
    };
    unsafe { ComErrorInfo::release(obj) }
}
unsafe extern "win64" fn err_get_guid(this: *mut c_void, pguid: *mut Guid) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(pguid) {
        return E_POINTER;
    }
    let g = unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .guid
    };
    unsafe { ptr::write_unaligned(pguid, g) };
    S_OK
}
unsafe extern "win64" fn err_get_source(this: *mut c_void, pbstr: *mut *mut u16) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(pbstr) {
        return E_POINTER;
    }
    let s = unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .source
            .clone()
    };
    let b = global_state().alloc_bstr_utf16(&s);
    if b.is_null() {
        return E_OUTOFMEMORY;
    }
    unsafe { ptr::write_unaligned(pbstr, b) };
    S_OK
}
unsafe extern "win64" fn err_get_description(this: *mut c_void, pbstr: *mut *mut u16) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(pbstr) {
        return E_POINTER;
    }
    let s = unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .description
            .clone()
    };
    let b = global_state().alloc_bstr_utf16(&s);
    if b.is_null() {
        return E_OUTOFMEMORY;
    }
    unsafe { ptr::write_unaligned(pbstr, b) };
    S_OK
}
unsafe extern "win64" fn err_get_help_file(this: *mut c_void, pbstr: *mut *mut u16) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(pbstr) {
        return E_POINTER;
    }
    let s = unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .help_file
            .clone()
    };
    let b = global_state().alloc_bstr_utf16(&s);
    if b.is_null() {
        return E_OUTOFMEMORY;
    }
    unsafe { ptr::write_unaligned(pbstr, b) };
    S_OK
}
unsafe extern "win64" fn err_get_help_context(this: *mut c_void, pdw: *mut u32) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_err_ptr(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(pdw) {
        return E_POINTER;
    }
    let ctx = unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .help_context
    };
    unsafe { ptr::write_unaligned(pdw, ctx) };
    S_OK
}

// ICreateErrorInfo vtable thunks
unsafe extern "win64" fn cerr_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return E_INVALIDARG;
    };
    unsafe { ComErrorInfo::query_interface(obj, riid, ppv) }
}
unsafe extern "win64" fn cerr_add_ref(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return 0;
    };
    unsafe { ComErrorInfo::add_ref(obj) }
}
unsafe extern "win64" fn cerr_release(this: *mut c_void) -> u32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return 0;
    };
    unsafe { ComErrorInfo::release(obj) }
}
unsafe extern "win64" fn cerr_set_guid(this: *mut c_void, rguid: *const Guid) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_ptr(rguid) {
        return E_INVALIDARG;
    }
    let Some(g) = (unsafe { read_guid_unaligned(rguid) }) else {
        return E_INVALIDARG;
    };
    unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .guid = g;
    }
    S_OK
}
unsafe extern "win64" fn cerr_set_source(this: *mut c_void, sz: *const u16) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return E_INVALIDARG;
    };
    let v = unsafe { read_wstr_vec(sz) };
    unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .source = v;
    }
    S_OK
}
unsafe extern "win64" fn cerr_set_description(this: *mut c_void, sz: *const u16) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return E_INVALIDARG;
    };
    let v = unsafe { read_wstr_vec(sz) };
    unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .description = v;
    }
    S_OK
}
unsafe extern "win64" fn cerr_set_help_file(this: *mut c_void, sz: *const u16) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return E_INVALIDARG;
    };
    let v = unsafe { read_wstr_vec(sz) };
    unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .help_file = v;
    }
    S_OK
}
unsafe extern "win64" fn cerr_set_help_context(this: *mut c_void, dw: u32) -> i32 {
    let Some(obj) = (unsafe { ComErrorInfo::from_create_ptr(this) }) else {
        return E_INVALIDARG;
    };
    unsafe {
        (*obj)
            .fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .help_context = dw;
    }
    S_OK
}

#[repr(transparent)]
struct SyncVtbl([*const c_void; 8]);

// SAFETY: Static COM vtables contain only immutable function pointers.
unsafe impl Sync for SyncVtbl {}

static IERROR_INFO_VTBL: SyncVtbl = SyncVtbl([
    err_qi as *const c_void,
    err_add_ref as *const c_void,
    err_release as *const c_void,
    err_get_guid as *const c_void,
    err_get_source as *const c_void,
    err_get_description as *const c_void,
    err_get_help_file as *const c_void,
    err_get_help_context as *const c_void,
]);

static ICREATE_ERROR_INFO_VTBL: SyncVtbl = SyncVtbl([
    cerr_qi as *const c_void,
    cerr_add_ref as *const c_void,
    cerr_release as *const c_void,
    cerr_set_guid as *const c_void,
    cerr_set_source as *const c_void,
    cerr_set_description as *const c_void,
    cerr_set_help_file as *const c_void,
    cerr_set_help_context as *const c_void,
]);

// ---- Win64 ABI Exports (`oleaut32.dll`) ----

// BSTR exports (8)

/// Win64 ABI export for `oleaut32.dll!SysAllocString`.
///
/// # Safety
/// If non-null, `psz` must point to a readable NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn hle_sys_alloc_string(psz: *const u16) -> *mut u16 {
    unsafe { global_state().sys_alloc_string(psz) }
}
/// Win64 ABI export for `oleaut32.dll!SysAllocStringLen`.
///
/// # Safety
/// If `str_in` is non-null and `ui > 0`, it must be readable for `ui` UTF-16 units.
pub unsafe extern "win64" fn hle_sys_alloc_string_len(str_in: *const u16, ui: u32) -> *mut u16 {
    unsafe { global_state().sys_alloc_string_len(str_in, ui) }
}
/// Win64 ABI export for `oleaut32.dll!SysAllocStringByteLen`.
///
/// # Safety
/// If `psz` is non-null and `len > 0`, it must be readable for `len` bytes.
pub unsafe extern "win64" fn hle_sys_alloc_string_byte_len(psz: *const u8, len: u32) -> *mut u16 {
    unsafe { global_state().sys_alloc_string_byte_len(psz, len) }
}
/// Win64 ABI export for `oleaut32.dll!SysReAllocString`.
///
/// # Safety
/// `pbstr` must be writable; `psz`, if non-null, must be a readable NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn hle_sys_realloc_string(pbstr: *mut *mut u16, psz: *const u16) -> i32 {
    unsafe { global_state().sys_realloc_string(pbstr, psz) }
}
/// Win64 ABI export for `oleaut32.dll!SysReAllocStringLen`.
///
/// # Safety
/// `pbstr` must be writable; `psz`, if non-null, must satisfy `SysReAllocStringLen` readability contracts.
pub unsafe extern "win64" fn hle_sys_realloc_string_len(
    pbstr: *mut *mut u16,
    psz: *const u16,
    cch: u32,
) -> i32 {
    unsafe { global_state().sys_realloc_string_len(pbstr, psz, cch) }
}
/// Win64 ABI export for `oleaut32.dll!SysFreeString`.
///
/// # Safety
/// `bstr` must be null or a pointer returned by this `BSTR` allocator (unknown pointers are ignored).
pub unsafe extern "win64" fn hle_sys_free_string(bstr: *mut u16) {
    global_state().sys_free_string(bstr);
}
/// Win64 ABI export for `oleaut32.dll!SysStringLen`.
///
/// # Safety
/// `bstr` must be null or a valid `BSTR` pointer.
pub unsafe extern "win64" fn hle_sys_string_len(bstr: *const u16) -> u32 {
    global_state().sys_string_len(bstr)
}
/// Win64 ABI export for `oleaut32.dll!SysStringByteLen`.
///
/// # Safety
/// `bstr` must be null or a valid `BSTR` pointer.
pub unsafe extern "win64" fn hle_sys_string_byte_len(bstr: *const u16) -> u32 {
    global_state().sys_string_byte_len(bstr)
}

// SAFEARRAY exports (17)

/// Win64 ABI export for `oleaut32.dll!SafeArrayCreate`.
///
/// # Safety
/// `rgsabound` must be readable for `c_dims` entries.
pub unsafe extern "win64" fn hle_safe_array_create(
    vt: u16,
    c_dims: u32,
    rgsabound: *const SafeArrayBound,
) -> *mut SafeArray {
    unsafe { global_state().safe_array_create(vt, c_dims, rgsabound) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayCreateVector`.
///
/// # Safety
/// Caller must eventually destroy any non-null returned `SAFEARRAY` with `SafeArrayDestroy`.
pub unsafe extern "win64" fn hle_safe_array_create_vector(
    vt: u16,
    l_lbound: i32,
    c_elements: u32,
) -> *mut SafeArray {
    global_state().safe_array_create_vector(vt, l_lbound, c_elements)
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayCreateEx`.
///
/// # Safety
/// `rgsabound` must be readable for `c_dims` entries; `pv_extra`, if non-null for interface arrays, must point to a `Guid`.
pub unsafe extern "win64" fn hle_safe_array_create_ex(
    vt: u16,
    c_dims: u32,
    rgsabound: *const SafeArrayBound,
    pv_extra: *const c_void,
) -> *mut SafeArray {
    unsafe { global_state().safe_array_create_ex(vt, c_dims, rgsabound, pv_extra) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayDestroy`.
///
/// # Safety
/// `psa` must be null or a valid tracked `SAFEARRAY` pointer.
pub unsafe extern "win64" fn hle_safe_array_destroy(psa: *mut SafeArray) -> i32 {
    unsafe { global_state().safe_array_destroy(psa) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayCopy`.
///
/// # Safety
/// `psa` must be null or a valid `SAFEARRAY`; `ppsa_out` must be writable.
pub unsafe extern "win64" fn hle_safe_array_copy(
    psa: *const SafeArray,
    ppsa_out: *mut *mut SafeArray,
) -> i32 {
    unsafe { global_state().safe_array_copy(psa, ppsa_out) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayGetDim`.
///
/// # Safety
/// `psa` must be null or a readable `SAFEARRAY`.
pub unsafe extern "win64" fn hle_safe_array_get_dim(psa: *const SafeArray) -> u32 {
    unsafe { global_state().safe_array_get_dim(psa) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayGetElemsize`.
///
/// # Safety
/// `psa` must be null or a readable `SAFEARRAY`.
pub unsafe extern "win64" fn hle_safe_array_get_elemsize(psa: *const SafeArray) -> u32 {
    unsafe { global_state().safe_array_get_elemsize(psa) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayGetLBound`.
///
/// # Safety
/// `psa` must be readable and `pl_lbound` must be writable.
pub unsafe extern "win64" fn hle_safe_array_get_lbound(
    psa: *const SafeArray,
    n_dim: u32,
    pl_lbound: *mut i32,
) -> i32 {
    unsafe { global_state().safe_array_get_lbound(psa, n_dim, pl_lbound) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayGetUBound`.
///
/// # Safety
/// `psa` must be readable and `pl_ubound` must be writable.
pub unsafe extern "win64" fn hle_safe_array_get_ubound(
    psa: *const SafeArray,
    n_dim: u32,
    pl_ubound: *mut i32,
) -> i32 {
    unsafe { global_state().safe_array_get_ubound(psa, n_dim, pl_ubound) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayLock`.
///
/// # Safety
/// `psa` must be a valid writable `SAFEARRAY`.
pub unsafe extern "win64" fn hle_safe_array_lock(psa: *mut SafeArray) -> i32 {
    unsafe { global_state().safe_array_lock(psa) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayUnlock`.
///
/// # Safety
/// `psa` must be a valid writable `SAFEARRAY`.
pub unsafe extern "win64" fn hle_safe_array_unlock(psa: *mut SafeArray) -> i32 {
    unsafe { global_state().safe_array_unlock(psa) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayAccessData`.
///
/// # Safety
/// `psa` and `ppv_data` must be valid writable pointers.
pub unsafe extern "win64" fn hle_safe_array_access_data(
    psa: *mut SafeArray,
    ppv_data: *mut *mut c_void,
) -> i32 {
    unsafe { global_state().safe_array_access_data(psa, ppv_data) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayUnaccessData`.
///
/// # Safety
/// `psa` must be a valid writable `SAFEARRAY`.
pub unsafe extern "win64" fn hle_safe_array_unaccess_data(psa: *mut SafeArray) -> i32 {
    unsafe { global_state().safe_array_unaccess_data(psa) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayGetElement`.
///
/// # Safety
/// `psa`, `rg_indices`, and `pv` must satisfy Win64 `SafeArrayGetElement` contracts.
pub unsafe extern "win64" fn hle_safe_array_get_element(
    psa: *const SafeArray,
    rg_indices: *const i32,
    pv: *mut c_void,
) -> i32 {
    unsafe { global_state().safe_array_get_element(psa, rg_indices, pv) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayPutElement`.
///
/// # Safety
/// `psa`, `rg_indices`, and `pv` must satisfy Win64 `SafeArrayPutElement` contracts.
pub unsafe extern "win64" fn hle_safe_array_put_element(
    psa: *mut SafeArray,
    rg_indices: *const i32,
    pv: *const c_void,
) -> i32 {
    unsafe { global_state().safe_array_put_element(psa, rg_indices, pv) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayRedim`.
///
/// # Safety
/// `psa` must be a valid tracked writable `SAFEARRAY` and `psabound_new` must be readable.
pub unsafe extern "win64" fn hle_safe_array_redim(
    psa: *mut SafeArray,
    psabound_new: *const SafeArrayBound,
) -> i32 {
    unsafe { global_state().safe_array_redim(psa, psabound_new) }
}
/// Win64 ABI export for `oleaut32.dll!SafeArrayGetVartype`.
///
/// # Safety
/// `psa` must be readable and `pvt` must be writable.
pub unsafe extern "win64" fn hle_safe_array_get_vartype(
    psa: *const SafeArray,
    pvt: *mut u16,
) -> i32 {
    unsafe { global_state().safe_array_get_vartype(psa, pvt) }
}

// VARIANT exports (7)

/// Win64 ABI export for `oleaut32.dll!VariantInit`.
///
/// # Safety
/// If non-null, `pvarg` must point to 24 writable bytes.
pub unsafe extern "win64" fn hle_variant_init(pvarg: *mut Variant) {
    unsafe { global_state().variant_init(pvarg) };
}
/// Win64 ABI export for `oleaut32.dll!VariantClear`.
///
/// # Safety
/// `pvarg` must point to a valid 24-byte Win64 `VARIANT`.
pub unsafe extern "win64" fn hle_variant_clear(pvarg: *mut Variant) -> i32 {
    unsafe { global_state().variant_clear(pvarg) }
}
/// Win64 ABI export for `oleaut32.dll!VariantCopy`.
///
/// # Safety
/// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
pub unsafe extern "win64" fn hle_variant_copy(dest: *mut Variant, src: *const Variant) -> i32 {
    unsafe { global_state().variant_copy(dest, src) }
}
/// Win64 ABI export for `oleaut32.dll!VariantCopyInd`.
///
/// # Safety
/// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
pub unsafe extern "win64" fn hle_variant_copy_ind(dest: *mut Variant, src: *const Variant) -> i32 {
    unsafe { global_state().variant_copy_ind(dest, src) }
}
/// Win64 ABI export for `oleaut32.dll!VariantChangeType`.
///
/// # Safety
/// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
pub unsafe extern "win64" fn hle_variant_change_type(
    dest: *mut Variant,
    src: *const Variant,
    w_flags: u16,
    vt: u16,
) -> i32 {
    unsafe { global_state().variant_change_type(dest, src, w_flags, vt) }
}
/// Win64 ABI export for `oleaut32.dll!VariantChangeTypeEx`.
///
/// # Safety
/// `dest` and `src` must point to valid 24-byte Win64 `VARIANT`s.
pub unsafe extern "win64" fn hle_variant_change_type_ex(
    dest: *mut Variant,
    src: *const Variant,
    lcid: u32,
    w_flags: u16,
    vt: u16,
) -> i32 {
    unsafe { global_state().variant_change_type_ex(dest, src, lcid, w_flags, vt) }
}
/// Win64 ABI export for `oleaut32.dll!VariantCompare`.
///
/// # Safety
/// `left` and `right` must point to valid 24-byte Win64 `VARIANT`s.
pub unsafe extern "win64" fn hle_variant_compare(
    left: *const Variant,
    right: *const Variant,
    lcid: u32,
    dw_flags: u32,
) -> i32 {
    unsafe { global_state().variant_compare(left, right, lcid, dw_flags) }
}

// Date/Time exports (4)

/// Win64 ABI export for `oleaut32.dll!SystemTimeToVariantTime`.
///
/// # Safety
/// `lp_system_time` must be readable and `pvtime` must be writable.
pub unsafe extern "win64" fn hle_system_time_to_variant_time(
    lp_system_time: *const SystemTime,
    pvtime: *mut f64,
) -> i32 {
    if !is_valid_guest_ptr(lp_system_time) || !is_valid_guest_mut_ptr(pvtime) {
        return 0;
    }
    let st = unsafe { ptr::read_unaligned(lp_system_time) };
    let mut val = 0.0f64;
    let ok = system_time_to_variant_time_impl(&st, &mut val);
    if ok != 0 {
        unsafe { ptr::write_unaligned(pvtime, val) };
    }
    ok
}
/// Win64 ABI export for `oleaut32.dll!VariantTimeToSystemTime`.
///
/// # Safety
/// `lp_system_time` must be writable.
pub unsafe extern "win64" fn hle_variant_time_to_system_time(
    vtime: f64,
    lp_system_time: *mut SystemTime,
) -> i32 {
    if !is_valid_guest_mut_ptr(lp_system_time) {
        return 0;
    }
    let mut st = SystemTime::default();
    let ok = variant_time_to_system_time_impl(vtime, &mut st);
    if ok != 0 {
        unsafe { ptr::write_unaligned(lp_system_time, st) };
    }
    ok
}
/// Win64 ABI export for `oleaut32.dll!DosDateTimeToVariantTime`.
///
/// # Safety
/// `pvtime` must be writable.
pub unsafe extern "win64" fn hle_dos_date_time_to_variant_time(
    w_dos_date: u16,
    w_dos_time: u16,
    pvtime: *mut f64,
) -> i32 {
    if !is_valid_guest_mut_ptr(pvtime) {
        return 0;
    }
    let mut val = 0.0f64;
    let ok = dos_date_time_to_variant_time_impl(w_dos_date, w_dos_time, &mut val);
    if ok != 0 {
        unsafe { ptr::write_unaligned(pvtime, val) };
    }
    ok
}
/// Win64 ABI export for `oleaut32.dll!VariantTimeToDosDateTime`.
///
/// # Safety
/// `pw_dos_date` and `pw_dos_time` must be writable.
pub unsafe extern "win64" fn hle_variant_time_to_dos_date_time(
    vtime: f64,
    pw_dos_date: *mut u16,
    pw_dos_time: *mut u16,
) -> i32 {
    if !is_valid_guest_mut_ptr(pw_dos_date) || !is_valid_guest_mut_ptr(pw_dos_time) {
        return 0;
    }
    let (mut d, mut t) = (0u16, 0u16);
    let ok = variant_time_to_dos_date_time_impl(vtime, &mut d, &mut t);
    if ok != 0 {
        unsafe {
            ptr::write_unaligned(pw_dos_date, d);
            ptr::write_unaligned(pw_dos_time, t);
        }
    }
    ok
}

// ErrorInfo exports (3)

/// Win64 ABI export for `oleaut32.dll!CreateErrorInfo`.
///
/// # Safety
/// `pperrinfo` must be writable for one pointer.
pub unsafe extern "win64" fn hle_create_error_info(pperrinfo: *mut *mut c_void) -> i32 {
    if !is_valid_guest_mut_ptr(pperrinfo) {
        return E_INVALIDARG;
    }
    let ptr = ComErrorInfo::new_create_ptr();
    unsafe { ptr::write_unaligned(pperrinfo, ptr) };
    S_OK
}
/// Win64 ABI export for `oleaut32.dll!SetErrorInfo`.
///
/// # Safety
/// If non-null, `p_errinfo` must point to a valid COM `IErrorInfo` object.
pub unsafe extern "win64" fn hle_set_error_info(dw_reserved: u32, p_errinfo: *mut c_void) -> i32 {
    if dw_reserved != 0 {
        return E_INVALIDARG;
    }
    if !p_errinfo.is_null() && !is_valid_guest_ptr(p_errinfo) {
        return E_INVALIDARG;
    }
    if !p_errinfo.is_null() {
        unsafe { com_add_ref(p_errinfo) };
    }
    let prev = TLS_ERROR_INFO.with(|c| c.replace(p_errinfo as usize));
    if prev != 0 {
        unsafe { com_release(prev as *mut c_void) };
    }
    S_OK
}
/// Win64 ABI export for `oleaut32.dll!GetErrorInfo`.
///
/// # Safety
/// `pp_errinfo` must be writable for one pointer.
pub unsafe extern "win64" fn hle_get_error_info(
    dw_reserved: u32,
    pp_errinfo: *mut *mut c_void,
) -> i32 {
    if dw_reserved != 0 || pp_errinfo.is_null() {
        if is_valid_guest_mut_ptr(pp_errinfo) {
            unsafe { ptr::write_unaligned(pp_errinfo, ptr::null_mut()) };
        }
        return E_INVALIDARG;
    }
    if !is_valid_guest_mut_ptr(pp_errinfo) {
        return E_POINTER;
    }
    let prev = TLS_ERROR_INFO.with(|c| c.replace(0));
    unsafe { ptr::write_unaligned(pp_errinfo, prev as *mut c_void) };
    if prev == 0 {
        S_FALSE
    } else {
        S_OK
    }
}

/// Resolves an `oleaut32.dll` export name to its Win64 ABI handler address.
#[must_use]
pub fn lookup_export(sym: &str) -> Option<u64> {
    let addr = match sym {
        "SysAllocString" => hle_sys_alloc_string as *const () as usize,
        "SysAllocStringLen" => hle_sys_alloc_string_len as *const () as usize,
        "SysAllocStringByteLen" => hle_sys_alloc_string_byte_len as *const () as usize,
        "SysReAllocString" => hle_sys_realloc_string as *const () as usize,
        "SysReAllocStringLen" => hle_sys_realloc_string_len as *const () as usize,
        "SysFreeString" => hle_sys_free_string as *const () as usize,
        "SysStringLen" => hle_sys_string_len as *const () as usize,
        "SysStringByteLen" => hle_sys_string_byte_len as *const () as usize,
        "SafeArrayCreate" => hle_safe_array_create as *const () as usize,
        "SafeArrayCreateVector" => hle_safe_array_create_vector as *const () as usize,
        "SafeArrayCreateEx" => hle_safe_array_create_ex as *const () as usize,
        "SafeArrayDestroy" => hle_safe_array_destroy as *const () as usize,
        "SafeArrayCopy" => hle_safe_array_copy as *const () as usize,
        "SafeArrayGetDim" => hle_safe_array_get_dim as *const () as usize,
        "SafeArrayGetElemsize" => hle_safe_array_get_elemsize as *const () as usize,
        "SafeArrayGetLBound" => hle_safe_array_get_lbound as *const () as usize,
        "SafeArrayGetUBound" => hle_safe_array_get_ubound as *const () as usize,
        "SafeArrayLock" => hle_safe_array_lock as *const () as usize,
        "SafeArrayUnlock" => hle_safe_array_unlock as *const () as usize,
        "SafeArrayAccessData" => hle_safe_array_access_data as *const () as usize,
        "SafeArrayUnaccessData" => hle_safe_array_unaccess_data as *const () as usize,
        "SafeArrayGetElement" => hle_safe_array_get_element as *const () as usize,
        "SafeArrayPutElement" => hle_safe_array_put_element as *const () as usize,
        "SafeArrayRedim" => hle_safe_array_redim as *const () as usize,
        "SafeArrayGetVartype" => hle_safe_array_get_vartype as *const () as usize,
        "VariantInit" => hle_variant_init as *const () as usize,
        "VariantClear" => hle_variant_clear as *const () as usize,
        "VariantCopy" => hle_variant_copy as *const () as usize,
        "VariantCopyInd" => hle_variant_copy_ind as *const () as usize,
        "VariantChangeType" => hle_variant_change_type as *const () as usize,
        "VariantChangeTypeEx" => hle_variant_change_type_ex as *const () as usize,
        "VariantCompare" => hle_variant_compare as *const () as usize,
        "SystemTimeToVariantTime" => hle_system_time_to_variant_time as *const () as usize,
        "VariantTimeToSystemTime" => hle_variant_time_to_system_time as *const () as usize,
        "DosDateTimeToVariantTime" => hle_dos_date_time_to_variant_time as *const () as usize,
        "VariantTimeToDosDateTime" => hle_variant_time_to_dos_date_time as *const () as usize,
        "CreateErrorInfo" => hle_create_error_info as *const () as usize,
        "SetErrorInfo" => hle_set_error_info as *const () as usize,
        "GetErrorInfo" => hle_get_error_info as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Returns `true` if `sym` is handled by `oleaut32_com`.
#[must_use]
pub fn has_export(sym: &str) -> bool {
    lookup_export(sym).is_some()
}

// ---- Unit Tests ----

#[cfg(test)]
mod tests {
    use super::*;

    fn wide_z(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn var_i4(v: i32) -> Variant {
        let mut out = Variant {
            vt: VT_I4,
            ..Variant::default()
        };
        out.data[0..4].copy_from_slice(&v.to_le_bytes());
        out
    }

    fn var_f64(v: f64) -> Variant {
        let mut out = Variant {
            vt: VT_R8,
            ..Variant::default()
        };
        out.data[0..8].copy_from_slice(&v.to_le_bytes());
        out
    }

    fn var_bool(v: bool) -> Variant {
        let mut out = Variant {
            vt: VT_BOOL,
            ..Variant::default()
        };
        let b = if v { VARIANT_TRUE } else { VARIANT_FALSE };
        out.data[0..2].copy_from_slice(&b.to_le_bytes());
        out
    }

    #[test]
    fn bstr_prefix_layout_embedded_nul_realloc_and_double_free_safety() {
        let st = OleAut32State::new();
        let src = wide_z("Hello OLE!");
        let b = unsafe { st.sys_alloc_string(src.as_ptr()) };
        assert!(!b.is_null());
        assert_eq!(st.active_bstr_count(), 1);
        assert_eq!(st.sys_string_len(b), 10);
        assert_eq!(st.sys_string_byte_len(b), 20);
        // Exact Win64 prefix immediately before UTF-16 pointer: ((uint32_t*)bstr)[-1].
        let prefix = unsafe { ptr::read_unaligned(b.cast::<u32>().sub(1)) };
        assert_eq!(prefix, 20);
        let units = unsafe { std::slice::from_raw_parts(b, 11) };
        assert_eq!(units, src.as_slice());

        // Odd byte length via SysAllocStringByteLen + trailing double NUL.
        let raw_bytes = b"abc";
        let bb = unsafe { st.sys_alloc_string_byte_len(raw_bytes.as_ptr(), 3) };
        assert_eq!(st.sys_string_byte_len(bb), 3);
        assert_eq!(st.sys_string_len(bb), 1);
        assert_eq!(unsafe { ptr::read_unaligned(bb.cast::<u32>().sub(1)) }, 3);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(bb.cast::<u8>(), 5) },
            &[b'a', b'b', b'c', 0, 0]
        );
        st.sys_free_string(bb);

        // Embedded NUL preservation with SysAllocStringLen.
        let emb: [u16; 4] = [b'X' as u16, 0, b'Y' as u16, b'Z' as u16];
        let mut be = unsafe { st.sys_alloc_string_len(emb.as_ptr(), 4) };
        assert_eq!(st.sys_string_len(be), 4);
        assert_eq!(st.sys_string_byte_len(be), 8);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(be, 5) },
            &[b'X' as u16, 0, b'Y' as u16, b'Z' as u16, 0]
        );

        // In-place resize via SysReAllocStringLen (grow then shrink).
        assert_eq!(unsafe { st.sys_realloc_string_len(&mut be, be, 6) }, 1);
        assert_eq!(st.sys_string_len(be), 6);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(be, 7) },
            &[b'X' as u16, 0, b'Y' as u16, b'Z' as u16, 0, 0, 0]
        );
        assert_eq!(unsafe { st.sys_realloc_string_len(&mut be, be, 2) }, 1);
        assert_eq!(st.sys_string_len(be), 2);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(be, 3) },
            &[b'X' as u16, 0, 0]
        );

        // SysReAllocString replace and clear-on-null.
        let rep = wide_z("Updated");
        assert_eq!(unsafe { st.sys_realloc_string(&mut be, rep.as_ptr()) }, 1);
        assert_eq!(st.sys_string_len(be), 7);
        assert_eq!(unsafe { st.sys_realloc_string(&mut be, ptr::null()) }, 1);
        assert!(be.is_null());

        // Double-free and bogus pointer safety.
        st.sys_free_string(b);
        st.sys_free_string(b);
        st.sys_free_string(0x1234_5678usize as *mut u16);
        assert_eq!(st.sys_string_len(b), 0);
        assert_eq!(st.sys_string_byte_len(ptr::null()), 0);
        assert!(unsafe { st.sys_alloc_string(ptr::null()) }.is_null());
        assert_eq!(st.active_bstr_count(), 0);
    }

    #[test]
    fn safearray_1d_2d_lock_access_redim_copy_and_destroy() {
        let st = OleAut32State::new();

        // 2D array: caller passes [leftmost (rows=2, lbound=1), rightmost (cols=3, lbound=10)].
        let bounds = [
            SafeArrayBound {
                c_elements: 2,
                l_lbound: 1,
            },
            SafeArrayBound {
                c_elements: 3,
                l_lbound: 10,
            },
        ];
        let sa = unsafe { st.safe_array_create(VT_I4, 2, bounds.as_ptr()) };
        assert!(!sa.is_null());
        assert_eq!(st.active_safe_array_count(), 1);
        assert_eq!(unsafe { st.safe_array_get_dim(sa) }, 2);
        assert_eq!(unsafe { st.safe_array_get_elemsize(sa) }, 4);

        let mut vt = 0u16;
        assert_eq!(unsafe { st.safe_array_get_vartype(sa, &mut vt) }, S_OK);
        assert_eq!(vt, VT_I4);

        // 1-based dimension bounds: dim 1 is leftmost (1..=2), dim 2 is rightmost (10..=12).
        let (mut lb, mut ub) = (0i32, 0i32);
        assert_eq!(unsafe { st.safe_array_get_lbound(sa, 1, &mut lb) }, S_OK);
        assert_eq!(unsafe { st.safe_array_get_ubound(sa, 1, &mut ub) }, S_OK);
        assert_eq!((lb, ub), (1, 2));
        assert_eq!(unsafe { st.safe_array_get_lbound(sa, 2, &mut lb) }, S_OK);
        assert_eq!(unsafe { st.safe_array_get_ubound(sa, 2, &mut ub) }, S_OK);
        assert_eq!((lb, ub), (10, 12));
        assert_eq!(
            unsafe { st.safe_array_get_lbound(sa, 3, &mut lb) },
            DISP_E_BADINDEX
        );

        // Put & Get using MS rgIndices order: [rightmost, leftmost].
        let idx = [12i32, 2i32];
        let val = 9876i32;
        assert_eq!(
            unsafe { st.safe_array_put_element(sa, idx.as_ptr(), (&raw const val).cast()) },
            S_OK
        );
        let mut read_val = 0i32;
        assert_eq!(
            unsafe { st.safe_array_get_element(sa, idx.as_ptr(), (&raw mut read_val).cast()) },
            S_OK
        );
        assert_eq!(read_val, 9876);
        let bad_idx = [13i32, 2i32];
        assert_eq!(
            unsafe { st.safe_array_get_element(sa, bad_idx.as_ptr(), (&raw mut read_val).cast()) },
            DISP_E_BADINDEX
        );

        // Lock / AccessData / locked Destroy & Redim rejection.
        let mut data_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { st.safe_array_access_data(sa, &mut data_ptr) },
            S_OK
        );
        assert!(!data_ptr.is_null());
        assert_eq!(unsafe { st.safe_array_destroy(sa) }, DISP_E_ARRAYISLOCKED);
        let new_b = SafeArrayBound {
            c_elements: 4,
            l_lbound: 10,
        };
        assert_eq!(
            unsafe { st.safe_array_redim(sa, &new_b) },
            DISP_E_ARRAYISLOCKED
        );
        assert_eq!(unsafe { st.safe_array_unaccess_data(sa) }, S_OK);
        assert_eq!(unsafe { st.safe_array_unlock(sa) }, E_UNEXPECTED);

        // Redim rightmost dim 3 -> 4 preserves existing values.
        assert_eq!(unsafe { st.safe_array_redim(sa, &new_b) }, S_OK);
        let mut after_redim = 0i32;
        assert_eq!(
            unsafe { st.safe_array_get_element(sa, idx.as_ptr(), (&raw mut after_redim).cast()) },
            S_OK
        );
        assert_eq!(after_redim, 9876);
        let new_idx = [13i32, 2i32];
        assert_eq!(
            unsafe {
                st.safe_array_get_element(sa, new_idx.as_ptr(), (&raw mut after_redim).cast())
            },
            S_OK
        );
        assert_eq!(after_redim, 0);

        // Deep copy and destroy both.
        let mut sa_copy: *mut SafeArray = ptr::null_mut();
        assert_eq!(unsafe { st.safe_array_copy(sa, &mut sa_copy) }, S_OK);
        assert!(!sa_copy.is_null());
        let mut copy_val = 0i32;
        assert_eq!(
            unsafe { st.safe_array_get_element(sa_copy, idx.as_ptr(), (&raw mut copy_val).cast()) },
            S_OK
        );
        assert_eq!(copy_val, 9876);

        assert_eq!(unsafe { st.safe_array_destroy(sa) }, S_OK);
        assert_eq!(unsafe { st.safe_array_destroy(sa_copy) }, S_OK);
        assert_eq!(st.active_safe_array_count(), 0);
        assert_eq!(st.active_bstr_count(), 0);
    }

    #[test]
    fn safearray_bstr_and_variant_cleanup_plus_anti_oom() {
        let st = OleAut32State::new();
        let sa = st.safe_array_create_vector(VT_BSTR, 0, 3);
        assert!(!sa.is_null());
        let b0 = st.alloc_bstr_str("Alpha");
        let b1 = st.alloc_bstr_str("Beta");
        let b2 = st.alloc_bstr_str("Gamma");
        assert_eq!(
            unsafe { st.safe_array_put_element(sa, &0, b0.cast()) },
            S_OK
        );
        assert_eq!(
            unsafe { st.safe_array_put_element(sa, &1, b1.cast()) },
            S_OK
        );
        assert_eq!(
            unsafe { st.safe_array_put_element(sa, &2, b2.cast()) },
            S_OK
        );
        st.sys_free_string(b0);
        st.sys_free_string(b1);
        st.sys_free_string(b2);
        assert_eq!(st.active_bstr_count(), 3);

        // Shrink from 3 to 1 frees elements 1 and 2.
        let shrink = SafeArrayBound {
            c_elements: 1,
            l_lbound: 0,
        };
        assert_eq!(unsafe { st.safe_array_redim(sa, &shrink) }, S_OK);
        assert_eq!(st.active_bstr_count(), 1);

        let mut got: *mut u16 = ptr::null_mut();
        assert_eq!(
            unsafe { st.safe_array_get_element(sa, &0, (&raw mut got).cast()) },
            S_OK
        );
        assert_eq!(unsafe { st.read_bstr_string(got) }, "Alpha");
        st.sys_free_string(got);

        assert_eq!(unsafe { st.safe_array_destroy(sa) }, S_OK);
        assert_eq!(st.active_bstr_count(), 0);

        // Anti-OOM cap rejects absurd allocation.
        assert!(st.safe_array_create_vector(VT_R8, 0, u32::MAX).is_null());
    }

    #[test]
    fn variant_copy_copy_ind_clear_and_change_type_matrix() {
        let st = OleAut32State::new();
        let mut v = Variant::default();
        unsafe { st.variant_init(&mut v) };
        assert_eq!(v.vt, VT_EMPTY);

        // BSTR VariantCopy + VariantClear.
        let b = st.alloc_bstr_str("42");
        v.vt = VT_BSTR;
        write_u64_data(&mut v.data, 0, b as usize as u64);
        assert_eq!(st.active_bstr_count(), 1);

        let mut vc = Variant::default();
        assert_eq!(unsafe { st.variant_copy(&mut vc, &v) }, S_OK);
        assert_eq!(st.active_bstr_count(), 2);

        // BSTR -> I4 -> R8 -> BOOL -> BSTR (alpha bool).
        let mut vi = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut vi, &vc, 0, VT_I4) },
            S_OK
        );
        assert_eq!(vi.vt, VT_I4);
        assert_eq!(i32_from_data(&vi.data), 42);

        let mut vr = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut vr, &vi, 0, VT_R8) },
            S_OK
        );
        assert_eq!(vr.vt, VT_R8);
        assert_eq!(f64_from_data(&vr.data), 42.0);

        let mut vb = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut vb, &vr, 0, VT_BOOL) },
            S_OK
        );
        assert_eq!(vb.vt, VT_BOOL);
        assert_eq!(i16_from_data(&vb.data), VARIANT_TRUE);

        let mut vs = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut vs, &vb, VARIANT_ALPHABOOL, VT_BSTR) },
            S_OK
        );
        assert_eq!(
            unsafe { st.read_bstr_string(u64_from_data(&vs.data, 0) as *const u16) },
            "True"
        );

        // Banker's rounding: 2.5 -> 2, 3.5 -> 4.
        let mut r1 = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut r1, &var_f64(2.5), 0, VT_I4) },
            S_OK
        );
        assert_eq!(i32_from_data(&r1.data), 2);
        assert_eq!(
            unsafe { st.variant_change_type(&mut r1, &var_f64(3.5), 0, VT_I4) },
            S_OK
        );
        assert_eq!(i32_from_data(&r1.data), 4);

        // Overflow and type mismatch.
        let big = var_i4(1000);
        assert_eq!(
            unsafe { st.variant_change_type(&mut r1, &big, 0, VT_UI1) },
            DISP_E_OVERFLOW
        );
        let neg = var_i4(-5);
        assert_eq!(
            unsafe { st.variant_change_type(&mut r1, &neg, 0, VT_UI4) },
            DISP_E_OVERFLOW
        );
        let bad_b = st.alloc_bstr_str("not-a-number");
        let mut bad_v = Variant {
            vt: VT_BSTR,
            ..Variant::default()
        };
        write_u64_data(&mut bad_v.data, 0, bad_b as usize as u64);
        assert_eq!(
            unsafe { st.variant_change_type(&mut r1, &bad_v, 0, VT_I4) },
            DISP_E_TYPEMISMATCH
        );

        // VT_BYREF dereference via VariantCopyInd.
        let mut target_i4 = 777i32;
        let mut byref_v = Variant {
            vt: VT_BYREF | VT_I4,
            ..Variant::default()
        };
        write_u64_data(&mut byref_v.data, 0, (&raw mut target_i4) as usize as u64);
        let mut deref = Variant::default();
        assert_eq!(unsafe { st.variant_copy_ind(&mut deref, &byref_v) }, S_OK);
        assert_eq!(deref.vt, VT_I4);
        assert_eq!(i32_from_data(&deref.data), 777);

        // VariantCopy / VariantClear with VT_ARRAY.
        let sa = st.safe_array_create_vector(VT_I4, 0, 2);
        let mut var_arr = Variant {
            vt: VT_ARRAY | VT_I4,
            ..Variant::default()
        };
        write_u64_data(&mut var_arr.data, 0, sa as usize as u64);
        let mut var_arr2 = Variant::default();
        assert_eq!(unsafe { st.variant_copy(&mut var_arr2, &var_arr) }, S_OK);
        assert_eq!(st.active_safe_array_count(), 2);

        // VariantCompare.
        assert_eq!(
            unsafe { st.variant_compare(&var_i4(10), &var_f64(10.0), 0, 0) },
            VARCMP_EQ
        );
        assert_eq!(
            unsafe { st.variant_compare(&var_i4(9), &var_i4(10), 0, 0) },
            VARCMP_LT
        );
        assert_eq!(
            unsafe { st.variant_compare(&var_bool(true), &var_i4(-1), 0, 0) },
            VARCMP_EQ
        );

        // Clean up all variants and assert zero leaks.
        for item in [
            &mut v,
            &mut vc,
            &mut vs,
            &mut bad_v,
            &mut var_arr,
            &mut var_arr2,
        ] {
            assert_eq!(unsafe { st.variant_clear(item) }, S_OK);
            assert_eq!(item.vt, VT_EMPTY);
        }
        assert_eq!(st.active_bstr_count(), 0);
        assert_eq!(st.active_safe_array_count(), 0);
    }

    #[test]
    fn variant_date_time_round_trips_leap_years_negative_dates_and_dos() {
        let epoch = SystemTime {
            w_year: 1899,
            w_month: 12,
            w_day: 30,
            ..SystemTime::default()
        };
        let mut d = 1.0f64;
        assert_eq!(system_time_to_variant_time_impl(&epoch, &mut d), 1);
        assert_eq!(d, 0.0);

        // Negative pre-1899 date rule: 1899-12-29 06:00:00 == -1.25.
        let neg_st = SystemTime {
            w_year: 1899,
            w_month: 12,
            w_day: 29,
            w_hour: 6,
            ..SystemTime::default()
        };
        assert_eq!(system_time_to_variant_time_impl(&neg_st, &mut d), 1);
        assert!((d - (-1.25)).abs() < 1e-12);
        let mut back = SystemTime::default();
        assert_eq!(variant_time_to_system_time_impl(-1.25, &mut back), 1);
        assert_eq!(
            (back.w_year, back.w_month, back.w_day, back.w_hour),
            (1899, 12, 29, 6)
        );

        // Leap years: 2000-02-29 valid, 1900-02-29 invalid, 2024-02-29 round-trip.
        let leap_2000 = SystemTime {
            w_year: 2000,
            w_month: 2,
            w_day: 29,
            w_hour: 12,
            w_minute: 30,
            w_second: 45,
            ..SystemTime::default()
        };
        assert_eq!(system_time_to_variant_time_impl(&leap_2000, &mut d), 1);
        assert_eq!(variant_time_to_system_time_impl(d, &mut back), 1);
        assert_eq!(
            (
                back.w_year,
                back.w_month,
                back.w_day,
                back.w_hour,
                back.w_minute,
                back.w_second
            ),
            (2000, 2, 29, 12, 30, 45)
        );
        let non_leap_1900 = SystemTime {
            w_year: 1900,
            w_month: 2,
            w_day: 29,
            ..SystemTime::default()
        };
        assert_eq!(system_time_to_variant_time_impl(&non_leap_1900, &mut d), 0);

        // Near-midnight rounding carries to next day cleanly.
        assert_eq!(variant_time_to_system_time_impl(1.999_999, &mut back), 1);
        assert_eq!(
            (
                back.w_year,
                back.w_month,
                back.w_day,
                back.w_hour,
                back.w_minute,
                back.w_second
            ),
            (1900, 1, 1, 0, 0, 0)
        );

        // DOS date/time round-trip (2-second resolution).
        let modern = SystemTime {
            w_year: 2026,
            w_month: 12,
            w_day: 18,
            w_hour: 14,
            w_minute: 35,
            w_second: 48,
            ..SystemTime::default()
        };
        assert_eq!(system_time_to_variant_time_impl(&modern, &mut d), 1);
        let (mut dos_d, mut dos_t) = (0u16, 0u16);
        assert_eq!(
            variant_time_to_dos_date_time_impl(d, &mut dos_d, &mut dos_t),
            1
        );
        let mut d2 = 0.0f64;
        assert_eq!(dos_date_time_to_variant_time_impl(dos_d, dos_t, &mut d2), 1);
        assert_eq!(variant_time_to_system_time_impl(d2, &mut back), 1);
        assert_eq!(
            (
                back.w_year,
                back.w_month,
                back.w_day,
                back.w_hour,
                back.w_minute,
                back.w_second
            ),
            (2026, 12, 18, 14, 35, 48)
        );
    }

    #[test]
    fn create_set_get_error_info_com_round_trip() {
        let mut create_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { hle_create_error_info(&mut create_ptr) }, S_OK);
        assert!(!create_ptr.is_null());

        let vtbl = unsafe { ptr::read_unaligned(create_ptr.cast::<*const *const c_void>()) };
        let set_guid: unsafe extern "win64" fn(*mut c_void, *const Guid) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(vtbl.add(3))) };
        let set_src: unsafe extern "win64" fn(*mut c_void, *const u16) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(vtbl.add(4))) };
        let set_desc: unsafe extern "win64" fn(*mut c_void, *const u16) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(vtbl.add(5))) };
        let set_help: unsafe extern "win64" fn(*mut c_void, *const u16) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(vtbl.add(6))) };
        let set_ctx: unsafe extern "win64" fn(*mut c_void, u32) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(vtbl.add(7))) };
        let qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(vtbl)) };

        let src_w = wide_z("AnotherLayer.OleAut");
        let desc_w = wide_z("Overflow during conversion");
        let help_w = wide_z("oleaut.chm");
        assert_eq!(unsafe { set_guid(create_ptr, &IID_IDISPATCH) }, S_OK);
        assert_eq!(unsafe { set_src(create_ptr, src_w.as_ptr()) }, S_OK);
        assert_eq!(unsafe { set_desc(create_ptr, desc_w.as_ptr()) }, S_OK);
        assert_eq!(unsafe { set_help(create_ptr, help_w.as_ptr()) }, S_OK);
        assert_eq!(unsafe { set_ctx(create_ptr, 42) }, S_OK);

        let mut err_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { qi(create_ptr, &IID_IERROR_INFO, &mut err_ptr) },
            S_OK
        );
        assert!(!err_ptr.is_null());

        assert_eq!(unsafe { hle_set_error_info(0, err_ptr) }, S_OK);
        unsafe { com_release(err_ptr) };
        unsafe { com_release(create_ptr) };

        let mut fetched: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { hle_get_error_info(0, &mut fetched) }, S_OK);
        assert_eq!(fetched, err_ptr);

        let ev = unsafe { ptr::read_unaligned(fetched.cast::<*const *const c_void>()) };
        let get_guid: unsafe extern "win64" fn(*mut c_void, *mut Guid) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(ev.add(3))) };
        let get_src: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(ev.add(4))) };
        let get_desc: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(ev.add(5))) };
        let get_help: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(ev.add(6))) };
        let get_ctx: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32 =
            unsafe { std::mem::transmute(ptr::read_unaligned(ev.add(7))) };

        let mut g = ZERO_GUID;
        let (mut bs, mut bd, mut bh) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        let mut ctx = 0u32;
        assert_eq!(unsafe { get_guid(fetched, &mut g) }, S_OK);
        assert_eq!(g, IID_IDISPATCH);
        assert_eq!(unsafe { get_src(fetched, &mut bs) }, S_OK);
        assert_eq!(unsafe { get_desc(fetched, &mut bd) }, S_OK);
        assert_eq!(unsafe { get_help(fetched, &mut bh) }, S_OK);
        assert_eq!(unsafe { get_ctx(fetched, &mut ctx) }, S_OK);
        assert_eq!(
            unsafe { global_state().read_bstr_string(bs) },
            "AnotherLayer.OleAut"
        );
        assert_eq!(
            unsafe { global_state().read_bstr_string(bd) },
            "Overflow during conversion"
        );
        assert_eq!(unsafe { global_state().read_bstr_string(bh) }, "oleaut.chm");
        assert_eq!(ctx, 42);

        global_state().sys_free_string(bs);
        global_state().sys_free_string(bd);
        global_state().sys_free_string(bh);
        unsafe { com_release(fetched) };

        // Second GetErrorInfo returns S_FALSE.
        let mut empty: *mut c_void = 1usize as *mut c_void;
        assert_eq!(unsafe { hle_get_error_info(0, &mut empty) }, S_FALSE);
        assert!(empty.is_null());
    }

    #[test]
    fn oleaut32_cy_currency_conversions_and_overflow() {
        let st = OleAut32State::new();
        let make_cy = |scaled: i64| {
            let mut v = Variant {
                vt: VT_CY,
                ..Variant::default()
            };
            v.data[0..8].copy_from_slice(&scaled.to_le_bytes());
            v
        };

        // VT_EMPTY -> VT_CY == 0.
        let mut dst = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut dst, &Variant::default(), 0, VT_CY) },
            S_OK
        );
        assert_eq!(dst.vt, VT_CY);
        assert_eq!(i64_from_data(&dst.data), 0);

        // VT_BSTR -> VT_CY exact decimal parsing + banker's rounding at 5th decimal.
        let cases = [
            ("123.45", 1_234_500i64),
            ("-0.0001", -1),
            ("42", 420_000),
            ("+7.5", 75_000),
            ("0.00005", 0),
            ("0.00015", 2),
        ];
        for (text, expected) in cases {
            let b = st.alloc_bstr_str(text);
            let mut src = Variant {
                vt: VT_BSTR,
                ..Variant::default()
            };
            write_u64_data(&mut src.data, 0, b as usize as u64);
            assert_eq!(
                unsafe { st.variant_change_type(&mut dst, &src, 0, VT_CY) },
                S_OK
            );
            assert_eq!(dst.vt, VT_CY);
            assert_eq!(i64_from_data(&dst.data), expected, "input={text}");
            assert_eq!(unsafe { st.variant_clear(&mut src) }, S_OK);
        }

        // VT_CY -> VT_BSTR formatting.
        let mut bs = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut bs, &make_cy(1_234_500), 0, VT_BSTR) },
            S_OK
        );
        assert_eq!(
            unsafe { st.read_bstr_string(u64_from_data(&bs.data, 0) as *const u16) },
            "123.45"
        );
        assert_eq!(unsafe { st.variant_clear(&mut bs) }, S_OK);
        assert_eq!(
            unsafe { st.variant_change_type(&mut bs, &make_cy(-50_000), 0, VT_BSTR) },
            S_OK
        );
        assert_eq!(
            unsafe { st.read_bstr_string(u64_from_data(&bs.data, 0) as *const u16) },
            "-5"
        );
        assert_eq!(unsafe { st.variant_clear(&mut bs) }, S_OK);

        // VT_CY -> VT_I4 banker's rounding (2.5 -> 2, 3.5 -> 4, -2.5 -> -2).
        let mut vi = Variant::default();
        for (cy, want) in [(25_000i64, 2i32), (35_000, 4), (-25_000, -2)] {
            assert_eq!(
                unsafe { st.variant_change_type(&mut vi, &make_cy(cy), 0, VT_I4) },
                S_OK
            );
            assert_eq!(i32_from_data(&vi.data), want);
        }

        // VT_CY -> VT_BOOL / VT_R8 / VariantCompare.
        let mut vb = Variant::default();
        assert_eq!(
            unsafe { st.variant_change_type(&mut vb, &make_cy(1), 0, VT_BOOL) },
            S_OK
        );
        assert_eq!(i16_from_data(&vb.data), VARIANT_TRUE);
        assert_eq!(
            unsafe { st.variant_change_type(&mut vb, &make_cy(0), 0, VT_BOOL) },
            S_OK
        );
        assert_eq!(i16_from_data(&vb.data), VARIANT_FALSE);
        assert_eq!(
            unsafe { st.variant_compare(&make_cy(100_000), &var_i4(10), 0, 0) },
            VARCMP_EQ
        );
        assert_eq!(
            unsafe { st.variant_compare(&make_cy(-1), &var_i4(0), 0, 0) },
            VARCMP_LT
        );

        // VT_NULL -> VT_CY returns DISP_E_TYPEMISMATCH; overflow returns DISP_E_OVERFLOW.
        let vnull = Variant {
            vt: VT_NULL,
            ..Variant::default()
        };
        assert_eq!(
            unsafe { st.variant_change_type(&mut dst, &vnull, 0, VT_CY) },
            DISP_E_TYPEMISMATCH
        );
        let mut huge_i8 = Variant {
            vt: VT_I8,
            ..Variant::default()
        };
        huge_i8.data[0..8].copy_from_slice(&i64::MAX.to_le_bytes());
        assert_eq!(
            unsafe { st.variant_change_type(&mut dst, &huge_i8, 0, VT_CY) },
            DISP_E_OVERFLOW
        );
        let mut neg_cy = make_cy(-10_000);
        assert_eq!(
            unsafe { st.variant_change_type(&mut dst, &neg_cy, 0, VT_UI4) },
            DISP_E_OVERFLOW
        );
        assert_eq!(unsafe { st.variant_clear(&mut neg_cy) }, S_OK);
        assert_eq!(st.active_bstr_count(), 0);
    }

    #[test]
    fn oleaut32_bstr_safearray_edge_cases_and_bounds() {
        let st = OleAut32State::new();

        // Null BSTR handling.
        assert!(unsafe { st.dup_bstr(ptr::null()) }.is_null());
        assert_eq!(st.sys_string_len(ptr::null()), 0);
        assert_eq!(st.sys_string_byte_len(ptr::null()), 0);
        st.sys_free_string(ptr::null_mut());

        // SysAllocStringLen with null input produces zeroed BSTR of requested length.
        let zeroed = unsafe { st.sys_alloc_string_len(ptr::null(), 5) };
        assert!(!zeroed.is_null());
        assert_eq!(st.sys_string_len(zeroed), 5);
        assert_eq!(st.sys_string_byte_len(zeroed), 10);
        assert_eq!(unsafe { std::slice::from_raw_parts(zeroed, 6) }, &[0u16; 6]);
        st.sys_free_string(zeroed);

        // Overflowing SysAllocStringLen / SysReAllocStringLen rejected.
        assert!(unsafe { st.sys_alloc_string_len(ptr::null(), u32::MAX) }.is_null());
        let mut p: *mut u16 = ptr::null_mut();
        assert_eq!(
            unsafe { st.sys_realloc_string_len(&mut p, ptr::null(), u32::MAX) },
            0
        );

        // 3D SafeArray bounds, Put/Get, lock/unlock underflow, and corrupt header guard.
        let bounds = [
            SafeArrayBound {
                c_elements: 2,
                l_lbound: -1,
            },
            SafeArrayBound {
                c_elements: 3,
                l_lbound: 0,
            },
            SafeArrayBound {
                c_elements: 4,
                l_lbound: 10,
            },
        ];
        let sa = unsafe { st.safe_array_create(VT_I2, 3, bounds.as_ptr()) };
        assert!(!sa.is_null());
        let idx_ok = [13i32, 2i32, 0i32];
        let val_ok = -1234i16;
        assert_eq!(
            unsafe { st.safe_array_put_element(sa, idx_ok.as_ptr(), (&raw const val_ok).cast()) },
            S_OK
        );
        let mut out_ok = 0i16;
        assert_eq!(
            unsafe { st.safe_array_get_element(sa, idx_ok.as_ptr(), (&raw mut out_ok).cast()) },
            S_OK
        );
        assert_eq!(out_ok, -1234);

        let idx_oob = [14i32, 2i32, 0i32];
        assert_eq!(
            unsafe { st.safe_array_get_element(sa, idx_oob.as_ptr(), (&raw mut out_ok).cast()) },
            DISP_E_BADINDEX
        );

        // Corrupt cb_elements mismatch is rejected cleanly by Copy and GetElement.
        let orig_cb = unsafe { ptr::read_unaligned(&raw const (*sa).cb_elements) };
        unsafe { ptr::write_unaligned(&raw mut (*sa).cb_elements, 64) };
        let mut sa_copy: *mut SafeArray = ptr::null_mut();
        assert_eq!(
            unsafe { st.safe_array_copy(sa, &mut sa_copy) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { st.safe_array_get_element(sa, idx_ok.as_ptr(), (&raw mut out_ok).cast()) },
            E_INVALIDARG
        );
        unsafe { ptr::write_unaligned(&raw mut (*sa).cb_elements, orig_cb) };

        // Lock/unlock refcounting.
        assert_eq!(unsafe { st.safe_array_lock(sa) }, S_OK);
        assert_eq!(unsafe { st.safe_array_lock(sa) }, S_OK);
        assert_eq!(unsafe { st.safe_array_destroy(sa) }, DISP_E_ARRAYISLOCKED);
        assert_eq!(unsafe { st.safe_array_unlock(sa) }, S_OK);
        assert_eq!(unsafe { st.safe_array_destroy(sa) }, DISP_E_ARRAYISLOCKED);
        assert_eq!(unsafe { st.safe_array_unlock(sa) }, S_OK);
        assert_eq!(unsafe { st.safe_array_unlock(sa) }, E_UNEXPECTED);
        assert_eq!(unsafe { st.safe_array_destroy(sa) }, S_OK);

        // Overflowing dimension product rejected.
        let huge_bounds = [
            SafeArrayBound {
                c_elements: 100_000,
                l_lbound: 0,
            },
            SafeArrayBound {
                c_elements: 100_000,
                l_lbound: 0,
            },
        ];
        assert!(unsafe { st.safe_array_create(VT_R8, 2, huge_bounds.as_ptr()) }.is_null());
        assert_eq!(st.active_safe_array_count(), 0);
        assert_eq!(st.active_bstr_count(), 0);
    }

    #[test]
    fn oleaut32_fuzz_1000_malformed_variant_safearray_bstr_no_panics() {
        let st = OleAut32State::new();
        let mut seed: u64 = 0x5EED_0686_0001_u64;
        let next = |s: &mut u64| -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let vts = [
            VT_EMPTY,
            VT_NULL,
            VT_I1,
            VT_UI1,
            VT_I2,
            VT_UI2,
            VT_I4,
            VT_UI4,
            VT_I8,
            VT_UI8,
            VT_R4,
            VT_R8,
            VT_BOOL,
            VT_CY,
            VT_DATE,
            VT_BSTR,
            VT_ARRAY | VT_I4,
            VT_BYREF | VT_I4,
            VT_BYREF | VT_EMPTY,
            0x0FFF,
            0xFFFF,
        ];

        for i in 0..1000u32 {
            let r = next(&mut seed);
            let src_vt = vts[(r as usize) % vts.len()];
            let dst_vt = vts[((r >> 8) as usize) % vts.len()];

            let mut src = Variant {
                vt: src_vt,
                ..Variant::default()
            };
            let mut owned_bstr: *mut u16 = ptr::null_mut();
            let mut owned_sa: *mut SafeArray = ptr::null_mut();
            let mut bytes = [0u8; 16];
            bytes[0..8].copy_from_slice(&next(&mut seed).to_le_bytes());
            bytes[8..16].copy_from_slice(&next(&mut seed).to_le_bytes());

            match src_vt {
                VT_BSTR => {
                    if i % 3 == 0 {
                        // Null BSTR pointer.
                        src.data = [0; 16];
                    } else if i % 3 == 1 {
                        // Bogus untracked pointer.
                        write_u64_data(&mut src.data, 0, 0x1000 + u64::from(i));
                    } else {
                        let raw = format!(
                            "{}-{}",
                            (r as i32) % 999,
                            if i % 2 == 0 { ".5" } else { "x" }
                        );
                        owned_bstr = st.alloc_bstr_str(&raw);
                        write_u64_data(&mut src.data, 0, owned_bstr as usize as u64);
                    }
                }
                t if t == (VT_ARRAY | VT_I4) => {
                    if i % 2 == 0 {
                        owned_sa = st.safe_array_create_vector(VT_I4, -2, (r % 4) as u32);
                        write_u64_data(&mut src.data, 0, owned_sa as usize as u64);
                    } else {
                        write_u64_data(&mut src.data, 0, 0x2000 + u64::from(i));
                    }
                }
                t if (t & VT_BYREF) != 0 => {
                    write_u64_data(&mut src.data, 0, if i % 2 == 0 { 0 } else { 0x400 });
                }
                _ => {
                    src.data = bytes;
                }
            }

            let mut dst = Variant::default();
            unsafe { st.variant_init(&mut dst) };
            let _ = unsafe { st.variant_change_type(&mut dst, &src, VARIANT_ALPHABOOL, dst_vt) };
            let _ = unsafe { st.variant_clear(&mut dst) };

            let mut ind = Variant::default();
            let _ = unsafe { st.variant_copy_ind(&mut ind, &src) };
            let _ = unsafe { st.variant_clear(&mut ind) };

            let mut cmp_rhs = Variant {
                vt: dst_vt,
                data: bytes,
                ..Variant::default()
            };
            if dst_vt == VT_BSTR || (dst_vt & VT_ARRAY) != 0 || (dst_vt & VT_BYREF) != 0 {
                cmp_rhs.data = [0; 16];
            }
            let _ =
                unsafe { st.variant_compare(&src, &cmp_rhs, LOCALE_USER_DEFAULT, NORM_IGNORECASE) };

            if !owned_bstr.is_null() {
                st.sys_free_string(owned_bstr);
            }
            if !owned_sa.is_null() {
                let _ = unsafe { st.safe_array_destroy(owned_sa) };
            }

            // Exercise malformed SafeArray / BSTR bounds.
            let bad_len = match i % 5 {
                0 => 0,
                1 => 3,
                2 => u32::MAX,
                3 => (MAX_BSTR_BYTES as u32).saturating_add(1),
                _ => (r % 16) as u32,
            };
            let b = unsafe { st.sys_alloc_string_byte_len(ptr::null(), bad_len) };
            if !b.is_null() {
                let _ = st.sys_string_byte_len(b);
                let _ = st.sys_string_len(b);
                st.sys_free_string(b);
            }
            let _ = unsafe { st.safe_array_get_dim(ptr::null()) };
            let _ = unsafe { st.safe_array_get_elemsize(ptr::null()) };
            let mut lb = 0i32;
            let _ = unsafe { st.safe_array_get_lbound(ptr::null(), r as u32, &mut lb) };
            let _ = unsafe { st.safe_array_get_ubound(ptr::null(), r as u32, &mut lb) };
        }

        assert_eq!(st.active_bstr_count(), 0);
        assert_eq!(st.active_safe_array_count(), 0);
    }
}
